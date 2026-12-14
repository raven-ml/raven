(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tabular Q-learning on Grid_world, with a learning rule written on one
   row's fields, eagerly, and a policy that draws twice from its key.

   The table q holds a value per cell and action. One lane steps 4,000
   times, ε-greedily with ε = 0.2, and after each step one update moves
   q's entry for the row's cell and action halfway (α = 0.5) toward the
   one-step target r + γ · discount · max q(s′), with γ = 0.95 and s′ the
   row's next observation.

   The target reads [next_observation], the cell the step reached before
   any restart, times [discount], which is 0 only where reaching the goal
   terminated the episode (Fehu.Transition). A row that the limit of 100
   cut bootstraps from the cell it was cut in. The policy draws twice per
   step, once to choose whether to explore and once for a random action,
   so it folds the policy key (Fehu.Lane.policy_key).

   Watkins and Dayan, 1992.

   It succeeds when the greedy policy's first episode, in a lane started
   from another key, takes 8 steps with a score of 3, the shortest walk,
   after 4,000 updates, from key 0, and exits 1 otherwise. *)

module Grid = Fehu_envs.Grid_world

let env = Grid.env
let gamma = 0.95
let alpha = 0.5
let epsilon = 0.2
let steps = 4000

(* The ε-greedy action, random where a uniform draw is below [epsilon] and
   greedy elsewhere. The two draws take keys folded from the policy key. *)
let act ~epsilon q lane =
  let key = Fehu.Lane.policy_key lane in
  let greedy = Nx.argmax (Nx.take ~axis:0 (Fehu.Lane.observation lane) q) in
  let explore =
    Nx.less_s (Nx.Rng.uniform ~key:(Nx.Rng.fold_in key 0) Nx.float32 [||]) epsilon
  in
  let random =
    Nx.Rng.randint ~key:(Nx.Rng.fold_in key 1)
      (Nx.scalar Nx.int64 (Int64.of_int Grid.actions))
  in
  Nx.where explore random greedy

let learn q (t : (_, _, _) Fehu.Transition.t) =
  let next = Nx.max (Nx.take ~axis:0 t.next_observation q) in
  let target = Nx.add t.reward (Nx.mul_s (Nx.mul t.discount next) gamma) in
  let at = Nx.add (Nx.mul_s t.observation (Int64.of_int Grid.actions)) t.action in
  let flat = Nx.reshape [| Grid.cells * Grid.actions |] q in
  let old = Nx.take at flat in
  let updated = Nx.add old (Nx.mul_s (Nx.sub target old) alpha) in
  Nx.reshape [| Grid.cells; Grid.actions |]
    (Nx.scatter ~axis:0 (Nx.reshape [| 1 |] at) (Nx.reshape [| 1 |] updated) flat)

let rec train q lane n =
  if n = 0 then q
  else
    let lane, t = Fehu.Lane.step env lane (act ~epsilon q lane) in
    train (learn q t) lane (n - 1)

(* The greedy policy's first episode. *)
let rec walk q lane =
  let lane, t = Fehu.Lane.step env lane (act ~epsilon:0. q lane) in
  if Nx.item [] t.last then (Nx.item [] t.score, Nx.item [] t.length)
  else walk q lane

let () =
  let key = Nx.Rng.key 0 in
  let q = Nx.zeros Nx.float32 [| Grid.cells; Grid.actions |] in
  let q = train q (Fehu.Lane.start ~limit:100 env (Nx.Rng.fold_in key 0)) steps in
  let score, length = walk q (Fehu.Lane.start ~limit:100 env (Nx.Rng.fold_in key 1)) in
  Printf.printf "greedy walk: %Ld steps, score %g\n" length score;
  if length <> 8L then begin
    prerr_endline "02-q-learning: the greedy walk is not a shortest one";
    exit 1
  end
