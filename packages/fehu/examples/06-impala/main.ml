(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* IMPALA's V-trace on CartPole, with off-policy targets under a lagged
   behaviour policy and their inputs held fixed.

   In IMPALA the policy that acts, μ, trails the learner's policy π. Here
   μ's parameters are π's of two updates before. One compiled call is an
   update, in which 64 lanes roll out 32 steps under μ and one Adam step
   fits π and the value to the rows' V-trace advantages and targets
   (γ = 0.99). Fehu.Return.vtrace weighs each row's correction by
   ρ = min(1, π/μ) and carries later corrections back to it by
   c = min(1, π/μ). The lanes carry over to the next update.

   [value], [next_value] and [log_ratio] pass through Rune.detach before
   Fehu.Return.vtrace, as Fehu.Return's preamble requires, so its targets
   and advantages are constants of the loss. The advantages are divided by
   their spread and keep their mean, since subtracting a constant from
   them adds a term whose mean under μ is not 0 when μ ≠ π.

   Espeholt et al., 2018.

   It succeeds when π's mean first-episode score on 32 lanes just started
   reaches 475 within 5,000 updates, measured every 100, from key 0, and
   exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Cart_pole.env
let gamma = 0.99
let lanes = 64
let horizon = 32
let limit = 500
let lag = 2
let updates = 5000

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
    let pi2 = Linear.init ~key:(k 1) ~inputs:64 ~outputs:2 in
    {
      pi1 = Linear.init ~key:(k 0) ~inputs:4 ~outputs:64;
      pi2 = { pi2 with w = Nx.mul_s pi2.w 0.01 };
      v1 = Linear.init ~key:(k 2) ~inputs:4 ~outputs:64;
      v2 = Linear.init ~key:(k 3) ~inputs:64 ~outputs:1;
    }

  let logits p o = Linear.apply p.pi2 (Nx.tanh (Linear.apply p.pi1 o))
  let dist p o = Norn.Dist.categorical ~logits:(logits p o)

  let value p o =
    Nx.squeeze ~axes:[ -1 ] (Linear.apply p.v2 (Nx.tanh (Linear.apply p.v1 o)))
end

let agent = Nx.Ptree.instantiate (module Agent)
let opt = Vega.adam_ptree agent
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let out = Nx.Ptree.(pair tr tensor)

(* A step of the behaviour policy, and log μ(a). *)
let act mu l =
  let d = Agent.dist mu (Fehu.Lane.observation l) in
  let a = Norn.Dist.sample (Fehu.Lane.policy_key l) d in
  let l, t = Fehu.Lane.step env l a in
  (l, (t, Norn.Dist.factors d a))

let rollout mu ls steps =
  Rune.scan lane Nx.Ptree.tensor out
    (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane out)) (act mu) ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| steps; 0 |])

let loss p ((t : (_, _, _) Fehu.Transition.t), log_mu) =
  let logits = Agent.logits p t.observation in
  let log_pi = Norn.Dist.factors (Norn.Dist.categorical ~logits) t.action in
  let value = Agent.value p t.observation in
  (* The inputs pass through Rune.detach, as Fehu.Return's preamble
     requires, so the targets and advantages are constants and the loss's
     gradient flows only through log π, the value and the entropy. *)
  let ~targets, ~advantages =
    Fehu.Return.vtrace ~gamma ~reward:t.reward ~discount:t.discount ~last:t.last
      ~value:(Rune.detach value)
      ~next_value:(Rune.detach (Agent.value p t.next_observation))
      (Rune.detach (Nx.sub log_pi log_mu))
  in
  (* Divided by their spread, with their mean kept. A constant taken off
     every advantage would add a term of mean E_μ[∇log π], which is not 0
     when μ ≠ π, and so bias the gradient. *)
  let adv = Nx.div advantages (Nx.add_s (Nx.std advantages) 1e-8) in
  let policy = Nx.neg (Nx.mean (Nx.mul log_pi adv)) in
  let fit = Nx.mean (Nx.square (Nx.sub value targets)) in
  let logp = Nx.log_softmax logits in
  let entropy = Nx.neg (Nx.mean (Nx.sum ~axes:[ -1 ] (Nx.mul (Nx.exp logp) logp))) in
  Nx.sub (Nx.add policy (Nx.mul_s fit 0.5)) (Nx.mul_s entropy 0.01)

let update =
  Rune.jit
    Nx.Ptree.(agent @-> agent @-> opt @-> lane @-> returns (triple agent opt lane))
    (fun mu p o ls ->
      let ls, rows = rollout mu ls horizon in
      let grads = Rune.grad agent (fun p -> loss p rows) p in
      let p, o = Vega.adam_step agent ~lr:(Vega.rate 1e-3) o ~params:p ~grads in
      (p, o, ls))

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

let evaluate =
  Rune.jit
    Nx.Ptree.(agent @-> Nx.Rng.ptree @-> returns tensor)
    (fun p key ->
      let _, (t, _) = rollout p (start 32 key) limit in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Agent.init (Nx.Rng.fold_in key 0) in
  (* [past] holds π's last [lag] parameters, oldest first. Its head is μ. *)
  let rec go i past p o ls =
    if i > updates then begin
      Printf.eprintf "06-impala: no mean score of 475 in %d updates\n" updates;
      exit 1
    end
    else
      let mu = List.hd past in
      let p', o, ls = update mu p o ls in
      let past = List.tl past @ [ p ] in
      if i mod 100 <> 0 then go (i + 1) past p' o ls
      else
        let score = Nx.item [] (evaluate p' (Nx.Rng.fold_in key (1 + i))) in
        Printf.printf "update %4d: mean score %5.1f\n%!" i score;
        if score < 475. then go (i + 1) past p' o ls
  in
  go 1 (List.init lag (fun _ -> p)) p (Vega.adam_init agent p)
    (start lanes (Nx.Rng.fold_in key 1))
