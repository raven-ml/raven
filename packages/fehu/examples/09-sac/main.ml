(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Soft actor-critic on Pendulum, with a bounded action by tanh squashing,
   windows of one row, a task that ends only by cuts, Polyak targets and a
   tuned temperature.

   The actor draws u from a normal and acts with a = 2 tanh u, a torque in
   (-2, 2). Its log-density is log π(a) = log N(u) − log |da/du|, computed
   from u, where log |da/du| = log 2 + 2(log 2 − u − softplus(−2u)).

   One compiled call runs 64 ticks. A tick steps 4 lanes, adds their rows
   to a ring of 16,384 slots, and makes one update on 256 windows of one
   row drawn uniformly. Twin critics move toward
   r + γ · discount · (min Q′(s′, a′) − α log π(a′)), γ = 0.99, where the
   target critics Q′ trail the critics by Polyak averaging (τ = 0.005);
   the actor maximises min Q(s, a) − α log π(a); and α is tuned so that
   the policy's entropy stays near −1. 1,024 ticks of uniform random
   torques fill the ring first.

   Pendulum never terminates, so [discount] is 1 on every row and every
   target bootstraps from the row's own [next_observation], which for a
   row the limit of 200 cut is the state it was cut in (Fehu.Transition).
   Each tick adds one row of every lane, so rows continue lane by lane
   (Fehu.Replay.add), and a window of one row reads that row alone. The
   critics' target, the critics in the actor's loss, and α outside its own
   loss pass through Rune.detach, so each loss moves only its own
   parameters. log π is computed from the pre-squash draw u, so it is
   finite for every finite u, even where tanh u rounds to ±1.

   Haarnoja et al., 2018.

   It succeeds when the mean first-episode score of the actor's mean
   action, on 32 lanes just started, reaches -250 within 200 calls (12,800
   ticks), measured every 10, from key 0, and exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Pendulum.env
let max_torque = Fehu_envs.Pendulum.max_torque
let gamma = 0.99
let lanes = 4
let capacity = 16384
let batch = 256
let ticks = 64
let limit = 200
let tau = 0.005
let target_entropy = -1.
let calls = 200

module Actor = struct
  type ('a, 'd) t = {
    l1 : ('a, 'd) Linear.t;
    l2 : ('a, 'd) Linear.t;
    mean : ('a, 'd) Linear.t;
    log_std : ('a, 'd) Linear.t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk t.l1 in
    let l2 = field c "l2" Linear.walk t.l2 in
    let mean = field c "mean" Linear.walk t.mean in
    let log_std = field c "log_std" Linear.walk t.log_std in
    { l1; l2; mean; log_std }

  let init key =
    let k i = Nx.Rng.fold_in key i in
    {
      l1 = Linear.init ~key:(k 0) ~inputs:3 ~outputs:64;
      l2 = Linear.init ~key:(k 1) ~inputs:64 ~outputs:64;
      mean = Linear.init ~key:(k 2) ~inputs:64 ~outputs:1;
      log_std = Linear.init ~key:(k 3) ~inputs:64 ~outputs:1;
    }

  (* The normal's mean and spread at [o]. *)
  let apply p o =
    let h = Fn.relu (Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 o))) in
    let log_std = Nx.clamp ~min:(-5.) ~max:2. (Linear.apply p.log_std h) in
    (Linear.apply p.mean h, Nx.exp log_std)
end

module Critic = struct
  type ('a, 'd) t = {
    l1 : ('a, 'd) Linear.t;
    l2 : ('a, 'd) Linear.t;
    l3 : ('a, 'd) Linear.t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk t.l1 in
    let l2 = field c "l2" Linear.walk t.l2 in
    let l3 = field c "l3" Linear.walk t.l3 in
    { l1; l2; l3 }

  let init key =
    let k i = Nx.Rng.fold_in key i in
    {
      l1 = Linear.init ~key:(k 0) ~inputs:4 ~outputs:64;
      l2 = Linear.init ~key:(k 1) ~inputs:64 ~outputs:64;
      l3 = Linear.init ~key:(k 2) ~inputs:64 ~outputs:1;
    }

  let apply p o a =
    let x = Nx.concatenate ~axis:(-1) [ o; a ] in
    Nx.squeeze ~axes:[ -1 ]
      (Linear.apply p.l3 (Fn.relu (Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 x)))))
end

module Critics = struct
  type ('a, 'd) t = { q1 : ('a, 'd) Critic.t; q2 : ('a, 'd) Critic.t }

  let walk c t =
    let open Nx.Ptree.Walk in
    let q1 = field c "q1" Critic.walk t.q1 in
    let q2 = field c "q2" Critic.walk t.q2 in
    { q1; q2 }

  let init key =
    { q1 = Critic.init (Nx.Rng.fold_in key 0); q2 = Critic.init (Nx.Rng.fold_in key 1) }

  let apply p o a = Nx.minimum (Critic.apply p.q1 o a) (Critic.apply p.q2 o a)
end

module Agent = struct
  type ('a, 'd) t = {
    actor : ('a, 'd) Actor.t;
    critics : ('a, 'd) Critics.t;
    log_alpha : 'a;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let actor = field c "actor" Actor.walk t.actor in
    let critics = field c "critics" Critics.walk t.critics in
    let log_alpha = field c "log_alpha" leaf t.log_alpha in
    { actor; critics; log_alpha }

  let init key =
    {
      actor = Actor.init (Nx.Rng.fold_in key 0);
      critics = Critics.init (Nx.Rng.fold_in key 1);
      log_alpha = Nx.scalar Nx.float32 0.;
    }
end

let agent = Nx.Ptree.instantiate (module Agent)
let critics = Nx.Ptree.instantiate (module Critics)
let opt = Vega.adam_ptree agent
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let ring = Fehu.Replay.ptree tr

(* An action drawn at [o] and its log-density, from u. *)
let draw key p o =
  let mean, std = Actor.apply p o in
  let d = Norn.Dist.normal ~loc:mean ~scale:std in
  let u = Norn.Dist.sample key d in
  let log_slope =
    Nx.add_s
      (Nx.mul_s (Nx.sub (Nx.neg (Nx.add_s u (-.Float.log 2.))) (Nx.softplus (Nx.mul_s u (-2.)))) 2.)
      (Float.log max_torque)
  in
  ( Nx.mul_s (Nx.tanh u) max_torque,
    Nx.sum ~axes:[ -1 ] (Nx.sub (Norn.Dist.factors d u) log_slope) )

(* The actor's mean action, which draws nothing. *)
let mean_action p o = Nx.mul_s (Nx.tanh (fst (Actor.apply p o))) max_torque

let random l =
  let key = Fehu.Lane.policy_key l in
  let u = Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float32 [| 1 |] in
  Fehu.Lane.step env l (Nx.mul_s (Nx.sub_s u 0.5) (2. *. max_torque))

let sampled (p : _ Agent.t) l =
  let a, _ = draw (Fehu.Lane.policy_key l) p.actor (Fehu.Lane.observation l) in
  Fehu.Lane.step env l a

(* One step of every lane, its rows added to the ring. *)
let collect act (ls, r) =
  let ls, t = Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) act ls in
  let row = Nx.Ptree.map tr (fun _ x -> Nx.reshape (Array.append [| 1 |] (Nx.shape x)) x) t in
  (ls, fst (Fehu.Replay.add tr row r))

let loss key (target : _ Critics.t) (p : _ Agent.t) (w : (_, _, _) Fehu.Transition.t) =
  let row x = Nx.get [ 0 ] x in
  let o = row w.observation and a = row w.action in
  let alpha = Nx.exp (Rune.detach p.log_alpha) in
  let y =
    let a', logp' = draw (Nx.Rng.fold_in key 0) p.actor (row w.next_observation) in
    let soft = Nx.sub (Critics.apply target (row w.next_observation) a') (Nx.mul alpha logp') in
    Rune.detach (Nx.add (row w.reward) (Nx.mul (Nx.mul_s (row w.discount) gamma) soft))
  in
  let fit q = Nx.mean (Nx.square (Nx.sub (Critic.apply q o a) y)) in
  let critic = Nx.add (fit p.critics.q1) (fit p.critics.q2) in
  let a_pi, logp = draw (Nx.Rng.fold_in key 1) p.actor o in
  let held = Nx.Ptree.map critics (fun _ x -> Rune.detach x) p.critics in
  let actor = Nx.mean (Nx.sub (Nx.mul alpha logp) (Critics.apply held o a_pi)) in
  let temperature =
    Nx.mean (Nx.mul (Nx.neg p.log_alpha) (Rune.detach (Nx.add_s logp target_entropy)))
  in
  Nx.add (Nx.add critic actor) temperature

let learn key target (p : _ Agent.t) o r =
  let starts = Fehu.Replay.uniform (Nx.Rng.fold_in key 0) ~window:1 ~n:batch r in
  let w = Fehu.Replay.take tr ~window:1 starts r in
  let grads = Rune.grad agent (fun p -> loss (Nx.Rng.fold_in key 1) target p w) p in
  let p, o = Vega.adam_step agent ~lr:(Vega.rate 3e-4) o ~params:p ~grads in
  let target =
    Nx.Ptree.axpy critics (Nx.scalar Nx.float32 tau) p.critics
      (Nx.Ptree.scale critics (Nx.scalar Nx.float32 (1. -. tau)) target)
  in
  (target, p, o)

let ticks_of = Nx.zeros Nx.float32 [| ticks; 0 |]
let world = Nx.Ptree.pair lane ring

(* [ticks] ticks of uniform random torques, which fill the ring before
   learning. *)
let fill =
  Rune.jit
    Nx.Ptree.(world @-> returns world)
    (fun lr ->
      fst
        (Rune.scan world Nx.Ptree.tensor Nx.Ptree.unit
           (fun lr _ -> (collect random lr, ()))
           ~init:lr ticks_of))

let learner = Nx.Ptree.(triple critics agent opt)

let train =
  Rune.jit
    Nx.Ptree.(Nx.Rng.ptree @-> learner @-> world @-> returns (pair learner world))
    (fun key l lr ->
      let i = Nx.arange Nx.int64 0 ticks 1 in
      fst
        (Rune.scan (Nx.Ptree.pair learner world) Nx.Ptree.tensor Nx.Ptree.unit
           (fun ((target, p, o), lr) i ->
             let ls, r = collect (sampled p) lr in
             let target, p, o = learn (Nx.Rng.fold_in_tensor key i) target p o r in
             (((target, p, o), (ls, r)), ()))
           ~init:(l, lr) i))

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

let evaluate =
  Rune.jit
    Nx.Ptree.(agent @-> Nx.Rng.ptree @-> returns tensor)
    (fun (p : _ Agent.t) key ->
      let act l = Fehu.Lane.step env l (mean_action p.actor (Fehu.Lane.observation l)) in
      let _, t =
        Rune.scan lane Nx.Ptree.tensor tr
          (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) act ls)
          ~init:(start 32 key)
          (Nx.zeros Nx.float32 [| limit; 0 |])
      in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Agent.init (Nx.Rng.fold_in key 0) in
  let ls = start lanes (Nx.Rng.fold_in key 1) in
  (* A row of the lanes, which shapes the ring's slots. *)
  let _, like = Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) random ls in
  let lr = ref (ls, Fehu.Replay.empty tr ~capacity ~like) in
  for _ = 1 to 16 do lr := fill !lr done;
  let rec go call l lr =
    if call > calls then begin
      Printf.eprintf "09-sac: no mean score of -250 in %d ticks\n" (calls * ticks);
      exit 1
    end
    else
      let l, lr = train (Nx.Rng.fold_in key (1000 + call)) l lr in
      if call mod 10 <> 0 then go (call + 1) l lr
      else
        let _, p, _ = l in
        let score = Nx.item [] (evaluate p (Nx.Rng.fold_in key (2000 + call))) in
        Printf.printf "tick %5d: mean score %7.1f\n%!" (call * ticks) score;
        if score < -250. then go (call + 1) l lr
  in
  go 1 (p.critics, p, Vega.adam_init agent p) !lr
