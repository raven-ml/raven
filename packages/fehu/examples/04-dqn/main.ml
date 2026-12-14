(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* DQN on CartPole, with a ring carried through a compiled call, 3-step
   targets from its windows, prioritised draws and a target network.

   One compiled call runs 64 ticks. A tick steps 8 lanes ε-greedily, adds
   their rows to a ring of 8,192 slots, draws 128 windows of 3 rows by
   priority, and makes one update that moves Q(s₀, a₀) toward each
   window's 3-step target under a Huber loss. 1,024 ticks of uniform random
   actions fill the ring first; ε then falls linearly from 1, by 10⁻⁴ a
   tick, to 0.05, which it reaches at tick 9,500. The target network takes
   the learner's parameters every 512 ticks.

   Each tick adds one row of every lane, so rows continue lane by lane as
   Fehu.Replay.add requires. A start not valid for a window of 3
   (Fehu.Replay.valid) has weight 0, so no draw selects it. A window's
   target is row 0 of Fehu.Return.lambda at λ = 1 over its rows, which
   stops at a termination and bootstraps at a cut, or at the window's last
   row, from the target network's greatest action value at that row's
   [next_observation].

   Draws follow prioritized experience replay (Schaul et al., 2016). Start
   j is drawn with probability P_j ∝ p_j^α, α = 0.6, where its priority
   p_j is its last TD error's magnitude, |Q(s₀, a₀) − target|, or the
   greatest yet for a new row. The draw is stratified, one point in each
   of 128 equal parts of [0, 1), and each window's loss is weighted by
   (P_min / P_j)^β, β rising from 0.4 to 1.

   Mnih et al., 2015.

   It succeeds when the greedy policy's mean first-episode score on 32
   lanes just started reaches 195 within 800 calls (51,200 ticks),
   measured every 40, from key 0, and exits 1 otherwise. *)

open Kaun

let env = Fehu_envs.Cart_pole.env
let gamma = 0.99
let lanes = 8
let capacity = 8192
let window = 3
let batch = 128
let ticks = 64
let limit = 500
let alpha = 0.6
let calls = 800

module Q = struct
  type ('a, 'd) t = { l1 : ('a, 'd) Linear.t; l2 : ('a, 'd) Linear.t; l3 : ('a, 'd) Linear.t }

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
      l3 = Linear.init ~key:(k 2) ~inputs:64 ~outputs:2;
    }

  let apply p o =
    Linear.apply p.l3 (Fn.relu (Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 o))))
end

let q = Nx.Ptree.instantiate (module Q)
let opt = Vega.adam_ptree q
let lane = Fehu.Lane.ptree env
let tr = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let ring = Fehu.Replay.ptree tr

(* ε-greedy, ε = max(1 − tick / 10⁴, 0.05), which reaches 0.05 at tick
   9,500. *)
let act ~epsilon p l =
  let key = Fehu.Lane.policy_key l in
  let at = Nx.Rng.placement key in
  let greedy = Nx.argmax ~axis:(-1) (Q.apply p (Fehu.Lane.observation l)) in
  let explore =
    Nx.less (Nx.Rng.uniform_at at ~key:(Nx.Rng.fold_in key 0) Nx.float32 [||]) epsilon
  in
  let random =
    Nx.Rng.randint ~key:(Nx.Rng.fold_in key 1) (Nx.scalar_at at Nx.int64 2L)
  in
  Fehu.Lane.step env l (Nx.where explore random greedy)

let epsilon tick = Nx.maximum_s (Nx.sub_s (Nx.neg (Nx.div_s tick 1e4)) (-1.)) 0.05

(* One step of every lane, its rows added to the ring. *)
let collect ~epsilon p (ls, r) : _ * _ Nx.int64_t =
  let ls, t =
    Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr)) (act ~epsilon p) ls
  in
  let row = Nx.Ptree.map tr (fun _ x -> Nx.reshape (Array.append [| 1 |] (Nx.shape x)) x) t in
  let r, wrote = Fehu.Replay.add tr row r in
  ((ls, r), wrote)

let huber x =
  let a = Nx.abs x in
  Nx.where (Nx.less_s a 1.) (Nx.mul_s (Nx.square x) 0.5) (Nx.sub_s a 0.5)

(* [batch] starts drawn ∝ prio^α, stratified, and their importance weights. *)
let draw key ~beta prio r =
  let at = Nx.placement prio in
  let ok = Fehu.Replay.valid ~window r in
  let w = Nx.where ok (Nx.pow_s prio alpha) (Nx.zeros_like prio) in
  let n = Float.of_int batch in
  let strata = Nx.arange_at at Nx.float64 0 batch 1 in
  let u = Nx.div_s (Nx.add strata (Nx.Rng.uniform_at at ~key Nx.float64 [| batch |])) n in
  let starts = Nx.inverse_cdf w u in
  let w_min = Nx.min (Nx.where (Nx.greater_s w 0.) w (Nx.full_like w Float.infinity)) in
  (starts, Nx.cast Nx.float32 (Nx.pow (Nx.div w_min (Nx.take starts w)) beta))

let learn key ~target ~beta p o (r, prio) =
  let starts, weight = draw key ~beta prio r in
  let win = Fehu.Replay.take tr ~window starts r in
  let { Fehu.Transition.reward; discount; last; _ } = win in
  let next_value = Nx.max ~axes:[ -1 ] (Q.apply target win.next_observation) in
  let g =
    Nx.get [ 0 ]
      (Fehu.Return.lambda ~gamma ~lambda:1. ~reward ~discount ~last ~next_value)
  in
  let td p =
    let qs = Q.apply p (Nx.get [ 0 ] win.observation) in
    let a = Nx.reshape [| batch; 1 |] (Nx.get [ 0 ] win.action) in
    Nx.sub (Nx.squeeze ~axes:[ 1 ] (Nx.take_along_axis ~axis:1 a qs)) g
  in
  let grads = Rune.grad q (fun p -> Nx.mean (Nx.mul weight (huber (td p)))) p in
  let p', o = Vega.adam_step q ~lr:(Vega.rate 5e-4) o ~params:p ~grads in
  let priority = Nx.add_s (Nx.cast Nx.float64 (Nx.abs (td p))) 1e-6 in
  (p', o, Nx.scatter ~axis:0 starts priority prio, Nx.max priority)

(* The learner, the lanes and ring, and the priorities with their maximum. *)
let carry = Nx.Ptree.(triple (pair q opt) (pair lane ring) (pair tensor tensor))
let ticks_of = Nx.zeros Nx.float32 [| ticks; 0 |]

(* [ticks] ticks of uniform random actions, which fill the ring before
   learning. *)
let fill =
  Rune.jit
    Nx.Ptree.(q @-> pair lane ring @-> returns (pair lane ring))
    (fun p lr ->
      fst
        (Rune.scan (Nx.Ptree.pair lane ring) Nx.Ptree.tensor Nx.Ptree.unit
           (fun lr _ -> (fst (collect ~epsilon:(Nx.scalar Nx.float32 1.) p lr), ()))
           ~init:lr ticks_of))

let train =
  Rune.jit
    Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> q @-> carry @-> returns carry)
    (fun key tick target c ->
      let state = Nx.Ptree.(pair carry tensor) in
      let budget = Float.of_int (calls * ticks) in
      fst
        (fst
           (Rune.scan state Nx.Ptree.tensor Nx.Ptree.unit
              (fun (((p, o), lr, (prio, p_max)), tick) _ ->
                let (ls, r), wrote = collect ~epsilon:(epsilon tick) p lr in
                let prio =
                  Nx.scatter ~axis:0 wrote (Nx.broadcast_to (Nx.shape wrote) p_max) prio
                in
                let beta = Nx.cast Nx.float64 (Nx.minimum_s (Nx.add_s (Nx.mul_s (Nx.div_s tick budget) 0.6) 0.4) 1.) in
                let k = Nx.Rng.fold_in_tensor key (Nx.cast Nx.int64 tick) in
                let p, o, prio, top = learn k ~target ~beta p o (r, prio) in
                ( (((p, o), (ls, r), (prio, Nx.maximum p_max top)), Nx.add_s tick 1.),
                  () ))
              ~init:(c, tick) ticks_of)))

let start n key =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n key)

let evaluate =
  Rune.jit
    Nx.Ptree.(q @-> Nx.Rng.ptree @-> returns tensor)
    (fun p key ->
      let _, t =
        Rune.scan lane Nx.Ptree.tensor tr
          (fun ls _ ->
            Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr))
              (act ~epsilon:(Nx.scalar Nx.float32 0.) p) ls)
          ~init:(start 32 key)
          (Nx.zeros Nx.float32 [| limit; 0 |])
      in
      let score, _ =
        Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score ~length:t.length
      in
      Nx.mean score)

let () =
  let key = Nx.Rng.key 0 in
  let p = Q.init (Nx.Rng.fold_in key 0) in
  let ls = start lanes (Nx.Rng.fold_in key 1) in
  (* A row of the lanes, which shapes the ring's slots. *)
  let _, like =
    Rune.vmap Nx.Ptree.(lane @-> returns (pair lane tr))
      (act ~epsilon:(Nx.scalar Nx.float32 1.) p) ls
  in
  let r = Fehu.Replay.empty tr ~capacity ~like in
  let lr = ref (ls, r) in
  for _ = 1 to 16 do lr := fill p !lr done;
  (* Every row filled so far enters at priority 1. *)
  let prio = Nx.ones Nx.float64 [| capacity * lanes |] in
  let rec go call p target o lr pr =
    let tick = Float.of_int (call * ticks) in
    if call >= calls then begin
      Printf.eprintf "04-dqn: no mean score of 195 in %d ticks\n" (calls * ticks);
      exit 1
    end
    else
      let (p, o), lr, pr =
        train (Nx.Rng.fold_in key 2) (Nx.scalar Nx.float32 tick) target ((p, o), lr, pr)
      in
      let target = if (call + 1) mod 8 = 0 then p else target in
      if (call + 1) mod 40 <> 0 then go (call + 1) p target o lr pr
      else
        let score = Nx.item [] (evaluate p (Nx.Rng.fold_in key (3 + call))) in
        Printf.printf "tick %5d: mean score %5.1f\n%!" (int_of_float tick + ticks) score;
        if score < 195. then go (call + 1) p target o lr pr
  in
  go 0 p p (Vega.adam_init q p) !lr (prio, Nx.scalar Nx.float64 1.)
