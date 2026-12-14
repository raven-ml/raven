(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd state = {
  x : 'd Nx.float32_t;
  dx : 'd Nx.float32_t;
  th : 'd Nx.float32_t;
  dth : 'd Nx.float32_t;
}

let walk_state c s =
  let open Nx.Ptree.Walk in
  let x = field c "x" tensor s.x in
  let dx = field c "dx" tensor s.dx in
  let th = field c "th" tensor s.th in
  let dth = field c "dth" tensor s.dth in
  { x; dx; th; dth }

let actions = 2

(* Gymnasium's CartPole-v1. *)
let gravity = 9.8
let masscart = 1.0
let masspole = 0.1
let total_mass = masscart +. masspole
let half_length = 0.5
let polemass_length = masspole *. half_length
let force_mag = 10.0
let tau = 0.02
let x_threshold = 2.4
let th_threshold = 12. *. 2. *. Float.pi /. 360.
let observe s = Nx.stack [ s.x; s.dx; s.th; s.dth ]

let reset key =
  let u = Nx.Rng.uniform_at (Nx.Rng.placement key) ~key Nx.float32 [| 4 |] in
  let u = Nx.sub_s (Nx.mul_s u 0.1) 0.05 in
  let state =
    {
      x = Nx.get [ 0 ] u;
      dx = Nx.get [ 1 ] u;
      th = Nx.get [ 2 ] u;
      dth = Nx.get [ 3 ] u;
    }
  in
  (~state, ~observation:(observe state))

let euler s a =
  let force = Nx.sub_s (Nx.mul_s (Nx.cast Nx.float32 a) (2. *. force_mag)) force_mag in
  let cos = Nx.cos s.th and sin = Nx.sin s.th in
  let temp =
    Nx.div_s
      (Nx.add force (Nx.mul_s (Nx.mul (Nx.square s.dth) sin) polemass_length))
      total_mass
  in
  let thacc =
    Nx.div
      (Nx.sub (Nx.mul_s sin gravity) (Nx.mul cos temp))
      (Nx.mul_s
         (Nx.sub (Nx.full_like cos (4. /. 3.))
            (Nx.mul_s (Nx.square cos) (masspole /. total_mass)))
         half_length)
  in
  let xacc =
    Nx.sub temp (Nx.mul_s (Nx.mul thacc cos) (polemass_length /. total_mass))
  in
  {
    x = Nx.add s.x (Nx.mul_s s.dx tau);
    dx = Nx.add s.dx (Nx.mul_s xacc tau);
    th = Nx.add s.th (Nx.mul_s s.dth tau);
    dth = Nx.add s.dth (Nx.mul_s thacc tau);
  }

let step _key s a =
  Discrete.check ~env:"Cart_pole" ~actions a;
  let state = euler s a in
  let fell =
    Nx.logical_or
      (Nx.greater_s (Nx.abs state.x) x_threshold)
      (Nx.greater_s (Nx.abs state.th) th_threshold)
  in
  ( ~state,
    ~observation:(observe state),
    ~reward:(Nx.full_like state.x 1.),
    ~terminated:fell )

let env =
  {
    Fehu.Env.reset;
    step;
    walk_state;
    walk_observation = Nx.Ptree.Walk.tensor;
  }
