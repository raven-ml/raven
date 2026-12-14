(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd state = { position : 'd Nx.float32_t; velocity : 'd Nx.float32_t }

let walk_state c s =
  let open Nx.Ptree.Walk in
  let position = field c "position" tensor s.position in
  let velocity = field c "velocity" tensor s.velocity in
  { position; velocity }

let actions = 3

(* Gymnasium's MountainCar-v0. *)
let min_position = -1.2
let max_position = 0.6
let max_speed = 0.07
let goal_position = 0.5
let force = 0.001
let gravity = 0.0025
let observe s = Nx.stack [ s.position; s.velocity ]

let reset key =
  let u = Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float32 [||] in
  let state =
    { position = Nx.sub_s (Nx.mul_s u 0.2) 0.6; velocity = Nx.zeros_like u }
  in
  (~state, ~observation:(observe state))

let clamp lo hi x = Nx.minimum_s (Nx.maximum_s x lo) hi

let step _key s a =
  Discrete.check ~env:"Mountain_car" ~actions a;
  let push = Nx.mul_s (Nx.cast Nx.float32 (Nx.sub_s a 1L)) force in
  let velocity =
    Nx.sub (Nx.add s.velocity push)
      (Nx.mul_s (Nx.cos (Nx.mul_s s.position 3.)) gravity)
    |> clamp (-.max_speed) max_speed
  in
  let position = clamp min_position max_position (Nx.add s.position velocity) in
  let stopped =
    Nx.logical_and
      (Nx.less_equal_s position min_position)
      (Nx.less_s velocity 0.)
  in
  let velocity = Nx.where stopped (Nx.zeros_like velocity) velocity in
  let state = { position; velocity } in
  let terminated =
    Nx.logical_and
      (Nx.greater_equal_s position goal_position)
      (Nx.greater_equal_s velocity 0.)
  in
  ( ~state,
    ~observation:(observe state),
    ~reward:(Nx.full_like position (-1.)),
    ~terminated )

let env =
  {
    Fehu.Env.reset;
    step;
    walk_state;
    walk_observation = Nx.Ptree.Walk.tensor;
  }
