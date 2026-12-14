(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A uniform random policy on CartPole, one lane stepped eagerly, which
   shows the lane loop and how each episode ended.

   One step draws an action from the lane's policy key and steps the lane,
   which returns the next lane and the step's row. When the row ends its
   episode, the program prints the episode's score and length, and
   "terminated" or "cut". It stops after 5 episodes.

   Each line is printed from a row whose [last] holds. Its [discount] is 0
   exactly where CartPole terminated and 1 where the limit of 20 cut the
   episode, and the lane the step returned has already restarted
   (Fehu.Lane's preamble), so no ended episode is stepped.

   Its output is main.expected, which the test suite checks. *)

let env = Fehu_envs.Cart_pole.env
let limit = 20
let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Cart_pole.actions)

let rec run lane episodes =
  if episodes > 0 then begin
    let key = Fehu.Lane.policy_key lane in
    let a = Nx.Rng.randint ~key actions in
    let lane, t = Fehu.Lane.step env lane a in
    if Nx.item [] t.last then begin
      let ending = if Nx.item [] t.discount = 0. then "terminated" else "cut" in
      Printf.printf "score %g, length %Ld, %s\n" (Nx.item [] t.score)
        (Nx.item [] t.length) ending;
      run lane (episodes - 1)
    end
    else run lane episodes
  end

let () = run (Fehu.Lane.start ~limit env (Nx.Rng.key 0)) 5
