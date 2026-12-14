(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* An actor-critic on procedural mazes behind a pool, with a level
   generator in OCaml bound as simulators, a policy and learner on a device
   set, and levels it has never seen.

   Each level is an 8 × 8 grid of random walls with an entrance and a
   goal, generated in OCaml from its lane's seed and drawn again until a
   breadth-first search finds a path, a loop of unbounded length that a
   traced step cannot run. A Fehu.Pool steps 16 such simulators on the
   host, with a limit of 64 steps; the policy and the learner run on a
   device set, CPU by default ([--device CUDA] or [--device METAL] for a
   GPU). The policy sees the 5 × 5 cells around it and the direction of
   the goal, so it must find the goal in levels it has never seen. A step
   costs 0.01 and the goal pays 1.

   An update collects 32 steps of the pool. Observations and keys move to
   the device and actions back to the host; the rows, stacked, move to the
   device with Fehu.Transition.walk. One Adam step then fits the policy to
   the advantages and the value to the λ-returns (γ = 0.99, λ = 0.95).

   Each level is a function of its lane's seed (the Bindings section of
   Fehu.Pool), each episode a function of its level and the actions, and
   the binding restarts only the lanes the pool masks, so a lane's rows are
   a function of its key and its actions, whatever the number of
   simulators and the order in which the binding steps them
   (Fehu.Pool.step). Each row's next value is the value of its own
   [next_observation], so a row the limit cut bootstraps from the cell it
   was cut in. Every measurement starts a new pool of 64 mazes and reads
   first episodes (Fehu.Lane.first_episodes), and Fun.protect closes each
   pool however its loop ends.

   It succeeds when the mean first-episode score on new mazes reaches 0.7
   within 2,000 updates, measured every 100, from key 0, and exits 1
   otherwise. *)

open Kaun

(* Levels *)

let size = 8
let view = 2 (* cells seen on each side *)
let features = ((2 * view) + 1) * ((2 * view) + 1) + 2
let limit = 64

type level = { wall : bool array; mutable at : int; goal : int }

let reachable wall entrance goal =
  let seen = Array.make (size * size) false in
  let queue = Queue.create () in
  Queue.add entrance queue;
  seen.(entrance) <- true;
  let rec search () =
    match Queue.take_opt queue with
    | None -> false
    | Some c when c = goal -> true
    | Some c ->
        let r = c / size and k = c mod size in
        List.iter
          (fun (r, k) ->
            if r >= 0 && r < size && k >= 0 && k < size then
              let n = (r * size) + k in
              if (not wall.(n)) && not seen.(n) then begin
                seen.(n) <- true;
                Queue.add n queue
              end)
          [ (r - 1, k); (r + 1, k); (r, k - 1); (r, k + 1) ];
        search ()
  in
  search ()

let rec generate rng =
  let wall = Array.init (size * size) (fun _ -> Random.State.float rng 1. < 0.3) in
  let cell () = Random.State.int rng (size * size) in
  let entrance = cell () and goal = cell () in
  if
    entrance <> goal
    && (not wall.(entrance))
    && (not wall.(goal))
    && reachable wall entrance goal
  then { wall; at = entrance; goal }
  else generate rng

let seeded seed = Random.State.make [| Int64.to_int (Int64.shift_right_logical seed 32); Int64.to_int seed |]

let blocked l r k = r < 0 || r >= size || k < 0 || k >= size || l.wall.((r * size) + k)

let observe l out i =
  let r = l.at / size and k = l.at mod size in
  let j = ref (i * features) in
  for dr = -view to view do
    for dk = -view to view do
      out.(!j) <- (if blocked l (r + dr) (k + dk) then 1. else 0.);
      incr j
    done
  done;
  out.(!j) <- Float.of_int ((l.goal / size) - r) /. Float.of_int size;
  out.(!j + 1) <- Float.of_int ((l.goal mod size) - k) /. Float.of_int size

let observations levels =
  let n = Array.length levels in
  let out = Array.make (n * features) 0. in
  Array.iteri (fun i l -> observe l out i) levels;
  Nx.create Nx.float32 [| n; features |] out

(* The binding: [lanes] levels, moved by actions up, down, left, right. *)
let mazes lanes : (Nx.host Nx.float32_t, Nx.host Nx.int64_t) Fehu.Pool.binding =
  let levels = Array.make lanes { wall = [||]; at = 0; goal = 0 } in
  {
    lanes;
    walk_observation = Nx.Ptree.Walk.tensor;
    reset =
      (fun mask seeds ->
        let mask = Nx.to_array mask and seeds = Nx.to_array seeds in
        Array.iteri (fun i m -> if m then levels.(i) <- generate (seeded seeds.(i))) mask;
        observations levels);
    step =
      (fun a ->
        let a = Nx.to_array a in
        let reward = Array.make lanes 0. and reached = Array.make lanes false in
        Array.iteri
          (fun i l ->
            let r = l.at / size and k = l.at mod size in
            let r, k =
              match a.(i) with
              | 0L -> (r - 1, k) | 1L -> (r + 1, k) | 2L -> (r, k - 1) | _ -> (r, k + 1)
            in
            if not (blocked l r k) then l.at <- (r * size) + k;
            reached.(i) <- l.at = l.goal;
            reward.(i) <- (if reached.(i) then 1. else -0.01))
          levels;
        ( ~observation:(observations levels),
          ~reward:(Nx.create Nx.float32 [| lanes |] reward),
          ~terminated:(Nx.create Nx.bool [| lanes |] reached),
          ~truncated:(Nx.zeros Nx.bool [| lanes |]) ));
    close = (fun () -> ());
  }

(* The device set the policy and learner run on. *)

let device =
  let device = ref "CPU" in
  Arg.parse
    [ ("--device", Arg.Set_string device, "CPU|CUDA|METAL (default CPU)") ]
    (fun _ -> raise (Arg.Bad "no positional argument"))
    "07-pool [--device CPU|CUDA|METAL]";
  Result.error_to_failure (Rig_gpus.open_ !device)

module Set = (val Nx.devices [ device ] : Nx.Devices)

(* The agent *)

module Agent = struct
  type ('a, 'd) t = {
    pi1 : ('a, 'd) Linear.t;
    pi2 : ('a, 'd) Linear.t;
    v1 : ('a, 'd) Linear.t;
    v2 : ('a, 'd) Linear.t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let pi1 = field c "pi1" Linear.walk t.pi1 in
    let pi2 = field c "pi2" Linear.walk t.pi2 in
    let v1 = field c "v1" Linear.walk t.v1 in
    let v2 = field c "v2" Linear.walk t.v2 in
    { pi1; pi2; v1; v2 }

  let init key =
    let k i = Nx.Rng.fold_in key i in
    let pi2 = Linear.init ~key:(k 1) ~inputs:64 ~outputs:4 in
    {
      pi1 = Linear.init ~key:(k 0) ~inputs:features ~outputs:64;
      pi2 = { pi2 with w = Nx.mul_s pi2.w 0.01 };
      v1 = Linear.init ~key:(k 2) ~inputs:features ~outputs:64;
      v2 = Linear.init ~key:(k 3) ~inputs:64 ~outputs:1;
    }

  let logits p o = Linear.apply p.pi2 (Nx.tanh (Linear.apply p.pi1 o))

  let value p o =
    Nx.squeeze ~axes:[ -1 ] (Linear.apply p.v2 (Nx.tanh (Linear.apply p.v1 o)))
end

let agent = Nx.Ptree.instantiate (module Agent)
let opt = Vega.adam_ptree agent
(* Rows on the host, as the pool makes them, and on the device. *)
let host_rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let gamma = 0.99
let lanes = 16
let horizon = 32

(* The next values and the advantages pass through Rune.detach, as
   Fehu.Return's preamble and Fehu.Return.lambda require, so the value
   moves toward the λ-returns and the policy's gradient flows through
   log π and the entropy alone. *)
let loss p (t : (_, _, _) Fehu.Transition.t) =
  let logits = Agent.logits p t.observation in
  let value = Agent.value p t.observation in
  let g =
    Fehu.Return.lambda ~gamma ~lambda:0.95 ~reward:t.reward ~discount:t.discount
      ~last:t.last
      ~next_value:(Rune.detach (Agent.value p t.next_observation))
  in
  let adv = Rune.detach (Nx.sub g value) in
  let log_pi = Norn.Dist.factors (Norn.Dist.categorical ~logits) t.action in
  let logp = Nx.log_softmax logits in
  let entropy = Nx.neg (Nx.mean (Nx.sum ~axes:[ -1 ] (Nx.mul (Nx.exp logp) logp))) in
  Nx.sum
    (Nx.stack
       [
         Nx.neg (Nx.mean (Nx.mul log_pi adv));
         Nx.mul_s (Nx.mean (Nx.square (Nx.sub value g))) 0.5;
         Nx.mul_s entropy (-0.01);
       ])

let to_device c t = Fehu.Transition.walk Nx.Ptree.Walk.tensor Nx.Ptree.Walk.tensor c t

let act =
  Rune.jit
    Nx.Ptree.(agent @-> Nx.Rng.ptree @-> tensor @-> returns tensor)
    (fun p keys o ->
      (* One key per row of the [[lanes; 4]] logits. *)
      let keys = Nx.Rng.reshape [| Nx.dim 0 o; 1 |] keys in
      Norn.Dist.sample keys (Norn.Dist.categorical ~logits:(Agent.logits p o)))

let update =
  Rune.jit
    Nx.Ptree.(agent @-> opt @-> rows @-> returns (pair agent opt))
    (fun p o t ->
      let grads = Rune.grad agent (fun p -> loss p t) p in
      Vega.adam_step agent ~lr:(Vega.rate 1e-3) o ~params:p ~grads)

(* One step of the pool, the policy acting on the device. *)
let step pool p =
  let o = Nx.place Set.on (Fehu.Pool.observation pool) in
  let keys = Nx.Rng.place Set.on (Fehu.Pool.policy_keys pool) in
  Fehu.Pool.step pool (Nx.place Nx.Host.on (act p keys o))

(* [n] steps' rows, [[n; lanes; …]], on the device. *)
let collect pool p n =
  Nx.Ptree.place_fixed to_device Set.on
    (Nx.Ptree.stack host_rows (List.init n (fun _ -> step pool p)))

(* The mean first-episode score of rows, compiled, since a device set
   computes only what a compiler stages. *)
let mean_first =
  Rune.jit
    Nx.Ptree.(rows @-> returns tensor)
    (fun (t : (_, _, _) Fehu.Transition.t) ->
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let evaluate p key =
  let pool = Fehu.Pool.start ~limit (mazes 64) key in
  Fun.protect ~finally:(fun () -> Fehu.Pool.close pool) @@ fun () ->
  Nx.item [] (Nx.place Nx.Host.on (mean_first (collect pool p limit)))

let () =
  let key = Nx.Rng.key 0 in
  let p = Nx.Ptree.place (module Agent) Set.on (Agent.init (Nx.Rng.fold_in key 0)) in
  let pool = Fehu.Pool.start ~limit (mazes lanes) (Nx.Rng.fold_in key 1) in
  Fun.protect ~finally:(fun () -> Fehu.Pool.close pool) @@ fun () ->
  let rec go i p o =
    if i > 2000 then begin
      prerr_endline "07-pool: no mean score of 0.7 in 2000 updates";
      exit 1
    end
    else
      let p, o = update p o (collect pool p horizon) in
      if i mod 100 <> 0 then go (i + 1) p o
      else
        let score = evaluate p (Nx.Rng.fold_in key (2 + i)) in
        Printf.printf "update %4d: mean score %.3f\n%!" i score;
        if score < 0.7 then go (i + 1) p o
  in
  go 1 p (Vega.adam_init agent p)
