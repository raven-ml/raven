(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* PPO on Pendulum with a Gaussian policy over a continuous action,
   observation statistics kept as model state, and scaled rewards.

   The action is a torque of shape [1], drawn from a normal whose mean a
   network computes from the observation and whose spread is a learned
   parameter. One compiled call is an iteration. 64 lanes roll out 64
   steps, and each row's λ-return (γ = 0.9, λ = 0.95) is computed from its
   own next value over rewards multiplied by 0.1, which keeps the value's
   targets small. The policy and value are then fit for 10 epochs of 16
   shuffled minibatches of 256 rows, 160 updates in all, with gradients
   clipped to a norm of 0.5 and the step size annealed linearly to 0 over
   the run.

   The networks read observations normalised by a running mean and
   variance. The rollout and the fit use the same statistics, which take
   in the rollout's observations only after the fit, so π_old and π read
   the same inputs. The row holds the drawn torque, which Pendulum clips
   (Fehu_envs.Pendulum), so log π is of the action the row holds. Pendulum
   never terminates, so the limit of 200 cuts every episode, and the cut
   row bootstraps from its own next value (Fehu.Return's preamble).

   Schulman et al., 2017.

   It succeeds when the mean first-episode score of 32 lanes just started,
   with rewards unscaled, reaches -300 within 150 iterations, measured
   every 5, from key 0, and exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Pendulum.env
let gamma = 0.9
let lambda = 0.95
let lanes = 64
let horizon = 64
let limit = 200
let epochs = 10
let minibatches = 16
let clip = 0.2
let iterations = 150
let reward_scale = 0.1

let lr =
  Vega.Schedule.linear ~init_value:1e-3 ~end_value:0.
    ~steps:(iterations * epochs * minibatches)

(* Observation statistics *)

module Stats = struct
  type 'd t = {
    mean : 'd Nx.float32_t;
    var : 'd Nx.float32_t;
    count : 'd Nx.float32_t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let mean = field c "mean" tensor t.mean in
    let var = field c "var" tensor t.var in
    let count = field c "count" tensor t.count in
    { mean; var; count }

  let ptree () = Nx.Ptree.v walk

  let init n =
    {
      mean = Nx.zeros Nx.float32 [| n |];
      var = Nx.ones Nx.float32 [| n |];
      count = Nx.scalar Nx.float32 1e-4;
    }

  let normalize s o =
    Nx.clamp ~min:(-10.) ~max:10.
      (Nx.div (Nx.sub o s.mean) (Nx.sqrt (Nx.add_s s.var 1e-8)))

  (* [s] merged with the rows of [x], [[n; …]], by Chan et al.'s rule. *)
  let merge s x =
    let n = Float.of_int (Nx.dim 0 x) in
    let mean_x = Nx.mean ~axes:[ 0 ] x and var_x = Nx.var ~axes:[ 0 ] x in
    let count = Nx.add_s s.count n in
    let delta = Nx.sub mean_x s.mean in
    let mean = Nx.add s.mean (Nx.div (Nx.mul_s delta n) count) in
    let m2 =
      Nx.add
        (Nx.add (Nx.mul s.var s.count) (Nx.mul_s var_x n))
        (Nx.div (Nx.mul_s (Nx.mul (Nx.square delta) s.count) n) count)
    in
    { mean; var = Nx.div m2 count; count }
end

(* The agent *)

module Agent = struct
  type ('a, 'd) t = {
    pi1 : ('a, 'd) Linear.t;
    pi2 : ('a, 'd) Linear.t;
    pi3 : ('a, 'd) Linear.t;
    log_std : 'a;
    v1 : ('a, 'd) Linear.t;
    v2 : ('a, 'd) Linear.t;
    v3 : ('a, 'd) Linear.t;
  }

  let walk c t =
    let open Nx.Ptree.Walk in
    let pi1 = field c "pi1" Linear.walk t.pi1 in
    let pi2 = field c "pi2" Linear.walk t.pi2 in
    let pi3 = field c "pi3" Linear.walk t.pi3 in
    let log_std = field c "log_std" leaf t.log_std in
    let v1 = field c "v1" Linear.walk t.v1 in
    let v2 = field c "v2" Linear.walk t.v2 in
    let v3 = field c "v3" Linear.walk t.v3 in
    { pi1; pi2; pi3; log_std; v1; v2; v3 }

  let init key =
    let k i = Nx.Rng.fold_in key i in
    let pi3 = Linear.init ~key:(k 2) ~inputs:64 ~outputs:1 in
    {
      pi1 = Linear.init ~key:(k 0) ~inputs:3 ~outputs:64;
      pi2 = Linear.init ~key:(k 1) ~inputs:64 ~outputs:64;
      pi3 = { pi3 with w = Nx.mul_s pi3.w 0.01 };
      log_std = Nx.zeros Nx.float32 [| 1 |];
      v1 = Linear.init ~key:(k 3) ~inputs:3 ~outputs:64;
      v2 = Linear.init ~key:(k 4) ~inputs:64 ~outputs:64;
      v3 = Linear.init ~key:(k 5) ~inputs:64 ~outputs:1;
    }

  let mlp l1 l2 l3 x =
    Linear.apply l3 (Nx.tanh (Linear.apply l2 (Nx.tanh (Linear.apply l1 x))))

  let dist p o =
    Norn.Dist.normal ~loc:(mlp p.pi1 p.pi2 p.pi3 o)
      ~scale:(Nx.broadcast_to [| 1 |] (Nx.exp p.log_std))

  let value p o = Nx.squeeze ~axes:[ -1 ] (mlp p.v1 p.v2 p.v3 o)
end

let agent = Nx.Ptree.instantiate (module Agent)
let opt = Vega.adam_ptree agent
let stats = Stats.ptree ()
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let out = Nx.Ptree.(pair tr (triple tensor tensor tensor))

(* A step and what the update needs of it: log π(a), v(s), v(s'). *)
let act s p l =
  let d = Agent.dist p (Stats.normalize s (Fehu.Lane.observation l)) in
  let a = Norn.Dist.sample (Fehu.Lane.policy_key l) d in
  let l, t = Fehu.Lane.step env l a in
  ( l,
    ( t,
      ( Norn.Dist.log_density d a,
        Agent.value p (Stats.normalize s t.observation),
        Agent.value p (Stats.normalize s t.next_observation) ) ) )

let rollout s p ls steps =
  Rune.scan lane Nx.Ptree.tensor out
    (fun ls _ ->
      Rune.vmap Nx.Ptree.(lane @-> returns (pair lane out)) (act s p) ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| steps; 0 |])

(* The fit's rows, flat: observation, action, log π_old, advantage, return. *)
let batch = Nx.Ptree.(pair (pair tensor tensor) (triple tensor tensor tensor))

let loss p ((o, a), (logp_old, adv, ret)) =
  let adv = Nx.div (Nx.sub adv (Nx.mean adv)) (Nx.add_s (Nx.std adv) 1e-8) in
  let logp = Nx.sum ~axes:[ -1 ] (Norn.Dist.factors (Agent.dist p o) a) in
  let ratio = Nx.exp (Nx.sub logp logp_old) in
  let surrogate =
    Nx.minimum (Nx.mul ratio adv)
      (Nx.mul (Nx.clamp ~min:(1. -. clip) ~max:(1. +. clip) ratio) adv)
  in
  let value = Nx.mean (Nx.square (Nx.sub (Agent.value p o) ret)) in
  Nx.add (Nx.neg (Nx.mean surrogate)) (Nx.mul_s value 0.5)

let fit key p o rows =
  let n = lanes * horizon in
  let size = n / minibatches in
  let shuffled i =
    let perm =
      Nx.Rng.permutation_at (Nx.Rng.placement key) ~key:(Nx.Rng.fold_in key i) n
    in
    Nx.reshape [| minibatches; size |] perm
  in
  let order = Nx.concatenate ~axis:0 (List.init epochs shuffled) in
  fst
    (Rune.scan (Nx.Ptree.pair agent opt) Nx.Ptree.tensor Nx.Ptree.unit
       (fun (p, o) idx ->
         let mb = Nx.Ptree.map batch (fun _ x -> Nx.take ~axis:0 idx x) rows in
         let grads = Rune.grad agent (fun p -> loss p mb) p in
         let grads = Vega.clip_by_global_norm agent ~max_norm:0.5 grads in
         (Vega.adam_step agent ~lr o ~params:p ~grads, ()))
       ~init:(p, o) order)

let flat x =
  Nx.reshape
    (Array.append [| lanes * horizon |] (Array.sub (Nx.shape x) 2 (Nx.ndim x - 2)))
    x

let iteration =
  Rune.jit
    Nx.Ptree.(
      Nx.Rng.ptree @-> stats @-> agent @-> opt @-> lane
      @-> returns (pair (pair stats agent) (pair opt lane)))
    (fun key s p o ls ->
      let ls, (t, (logp, value, next_value)) = rollout s p ls horizon in
      let g =
        Fehu.Return.lambda ~gamma ~lambda
          ~reward:(Nx.mul_s t.reward reward_scale)
          ~discount:t.discount ~last:t.last ~next_value
      in
      let o_t = flat t.observation in
      let rows =
        ( (Stats.normalize s o_t, flat t.action),
          (flat logp, flat (Nx.sub g value), flat g) )
      in
      let p, o = fit key p o rows in
      ((Stats.merge s o_t, p), (o, ls)))

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

let evaluate =
  Rune.jit
    Nx.Ptree.(stats @-> agent @-> Nx.Rng.ptree @-> returns tensor)
    (fun s p key ->
      let _, (t, _) = rollout s p (start 32 key) limit in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score
          ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Agent.init (Nx.Rng.fold_in key 0) in
  let rec go i s p o ls =
    if i > iterations then begin
      Printf.eprintf "08-continuous: no mean score of -300 in %d iterations\n"
        iterations;
      exit 1
    end
    else
      let (s, p), (o, ls) =
        iteration (Nx.Rng.fold_in key (1000 + i)) s p o ls
      in
      if i mod 5 <> 0 then go (i + 1) s p o ls
      else
        let score = Nx.item [] (evaluate s p (Nx.Rng.fold_in key (2000 + i))) in
        Printf.printf "iteration %3d: mean score %7.1f\n%!" i score;
        if score < -300. then go (i + 1) s p o ls
  in
  go 1 (Stats.init 3) p (Vega.adam_init agent p)
    (start lanes (Nx.Rng.fold_in key 1))
