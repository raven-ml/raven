(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* REINFORCE on CartPole, the smallest compiled learning loop, with Monte
   Carlo returns over the rows whose episode ends inside the rollout.

   One compiled call is an update, in which 16 lanes roll out 256 steps
   and one Adam step raises the log-probability of each action in
   proportion to its row's return, normalised over the rows that carry
   weight. The lanes carry over to the next update, so its rollout
   continues their episodes.

   The objective is an episode's score within the limit of 500, which
   Fehu.Lane.first_episodes measures. For that objective an episode ends at
   its termination or at its cut, so a row's return is the sum of its
   episode's rewards from that row to the end, discounted by γ = 0.99,
   which Fehu.Return.lambda computes at λ = 1 with next values 0. Rows
   whose episode outlives the rollout have no such return and carry no
   weight; the next rollout, which continues their lanes, weighs the rest
   of those episodes.

   The discount weighs near rewards more than the score does. On CartPole,
   where every step pays 1, a longer remaining episode still has the
   larger return. A method that learns a value bootstraps a cut row from
   its next value instead, as 05-ppo does, and takes 05-ppo as its
   template.

   Williams, 1992.

   It succeeds when the mean first-episode score of 32 lanes just started
   reaches 195 within 300 updates, measured every 10, from key 0, and
   exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Cart_pole.env
let gamma = 0.99
let lanes = 16
let horizon = 256
let limit = 500

module Policy = struct
  type ('a, 'd) t = { l1 : ('a, 'd) Linear.t; l2 : ('a, 'd) Linear.t }

  let walk c { l1; l2 } =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk l1 in
    let l2 = field c "l2" Linear.walk l2 in
    { l1; l2 }

  let init key =
    {
      l1 = Linear.init ~key:(Nx.Rng.fold_in key 0) ~inputs:4 ~outputs:64;
      l2 = Linear.init ~key:(Nx.Rng.fold_in key 1) ~inputs:64 ~outputs:2;
    }

  let dist p o =
    Norn.Dist.categorical ~logits:(Linear.apply p.l2 (Nx.tanh (Linear.apply p.l1 o)))
end

let policy = Nx.Ptree.instantiate (module Policy)
let opt = Vega.adam_ptree policy
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor

let act p l =
  let a = Norn.Dist.sample (Fehu.Lane.policy_key l) (Policy.dist p (Fehu.Lane.observation l)) in
  Fehu.Lane.step env l a

let rollout p ls steps =
  Rune.scan lane Nx.Ptree.tensor tr
    (fun ls _ -> Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) (act p) ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| steps; 0 |])

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

(* [true] at each row whose episode ends within the rows, at a [last] row at
   or after it. *)
let ended (t : (_, _, _) Fehu.Transition.t) =
  let flip = Nx.flip ~axes:[ 0 ] in
  Nx.greater_s (flip (Nx.cummax ~axis:0 (flip (Nx.cast Nx.float32 t.last)))) 0.

let loss p (t : (_, _, _) Fehu.Transition.t) =
  let g =
    Fehu.Return.lambda ~gamma ~lambda:1. ~reward:t.reward ~discount:t.discount
      ~last:t.last ~next_value:(Nx.zeros_like t.reward)
  in
  let w = Nx.cast Nx.float32 (ended t) in
  let n = Nx.add_s (Nx.sum w) 1e-8 in
  let mean = Nx.div (Nx.sum (Nx.mul w g)) n in
  let var = Nx.div (Nx.sum (Nx.mul w (Nx.square (Nx.sub g mean)))) n in
  let adv = Nx.div (Nx.sub g mean) (Nx.add_s (Nx.sqrt var) 1e-8) in
  let logp = Norn.Dist.factors (Policy.dist p t.observation) t.action in
  Nx.neg (Nx.div (Nx.sum (Nx.mul w (Nx.mul logp adv))) n)

let iteration =
  Rune.jit
    Nx.Ptree.(policy @-> opt @-> lane @-> returns (triple policy opt lane))
    (fun p o ls ->
      let ls, t = rollout p ls horizon in
      let grads = Rune.grad policy (fun p -> loss p t) p in
      let p, o = Vega.adam_step policy ~lr:(Vega.rate 1e-2) o ~params:p ~grads in
      (p, o, ls))

let evaluate =
  Rune.jit
    Nx.Ptree.(policy @-> Nx.Rng.ptree @-> returns tensor)
    (fun p key ->
      let _, t = rollout p (start 32 key) limit in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Policy.init (Nx.Rng.fold_in key 0) in
  let rec go i p o ls =
    if i > 300 then begin
      prerr_endline "03-reinforce: no mean score of 195 in 300 updates";
      exit 1
    end
    else
      let p, o, ls = iteration p o ls in
      if i mod 10 <> 0 then go (i + 1) p o ls
      else
        let score = Nx.item [] (evaluate p (Nx.Rng.fold_in key (1 + i))) in
        Printf.printf "update %3d: mean score %5.1f\n%!" i score;
        if score < 195. then go (i + 1) p o ls
  in
  go 1 p (Vega.adam_init policy p) (start lanes (Nx.Rng.fold_in key 1))
