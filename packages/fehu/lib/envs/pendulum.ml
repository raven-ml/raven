(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd state = { angle : 'd Nx.float32_t; speed : 'd Nx.float32_t }

let walk_state c s =
  let open Nx.Ptree.Walk in
  let angle = field c "angle" tensor s.angle in
  let speed = field c "speed" tensor s.speed in
  { angle; speed }

(* Gymnasium's Pendulum-v1. *)
let max_torque = 2.
let max_speed = 8.
let dt = 0.05
let g = 10.
let observe s = Nx.stack [ Nx.cos s.angle; Nx.sin s.angle; s.speed ]

let reset key =
  (* Uniform in [-1, 1) for each of the angle, in units of π, and speed. *)
  let u =
    Nx.sub_s
      (Nx.mul_s (Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float32 [| 2 |]) 2.)
      1.
  in
  let state =
    { angle = Nx.mul_s (Nx.get [ 0 ] u) Float.pi; speed = Nx.get [ 1 ] u }
  in
  (~state, ~observation:(observe state))

(* The angle in [-π, π). *)
let normalize x =
  let turn = 2. *. Float.pi in
  Nx.sub x (Nx.mul_s (Nx.floor (Nx.div_s (Nx.add_s x Float.pi) turn)) turn)

let clamp m x = Nx.minimum_s (Nx.maximum_s x (-.m)) m

let step _key s a =
  if Nx.shape a <> [| 1 |] then
    invalid_arg
      (Printf.sprintf "Fehu_envs.Pendulum: an action of %d elements, not [1]"
         (Nx.numel a));
  Nx.check Nx.Ptree.tensor (Nx.isfinite a) a (fun _ a ->
      Invalid_argument
        (Printf.sprintf "Fehu_envs.Pendulum: action %g, not a finite torque"
           (Nx.item [] a)));
  let u = clamp max_torque (Nx.get [ 0 ] a) in
  let cost =
    Nx.add
      (Nx.add (Nx.square (normalize s.angle)) (Nx.mul_s (Nx.square s.speed) 0.1))
      (Nx.mul_s (Nx.square u) 0.001)
  in
  let accel = Nx.add (Nx.mul_s (Nx.sin s.angle) (3. *. g /. 2.)) (Nx.mul_s u 3.) in
  let speed = clamp max_speed (Nx.add s.speed (Nx.mul_s accel dt)) in
  let angle = Nx.add s.angle (Nx.mul_s speed dt) in
  let state = { angle; speed } in
  ( ~state,
    ~observation:(observe state),
    ~reward:(Nx.neg cost),
    ~terminated:(Nx.zeros_like (Nx.cast Nx.bool cost)) )

let env =
  {
    Fehu.Env.reset;
    step;
    walk_state;
    walk_observation = Nx.Ptree.Walk.tensor;
  }
