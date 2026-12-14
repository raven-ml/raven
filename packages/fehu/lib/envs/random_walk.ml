(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd state = 'd Nx.float32_t

let walk_state c s = Nx.Ptree.Walk.tensor c s
let actions = 2
let bound = 10.

let reset key =
  let state = Nx.scalar_at (Nx.Rng.placement key) Nx.float32 0. in
  (~state, ~observation:(Nx.reshape [| 1 |] state))

let step _key x a =
  Discrete.check ~env:"Random_walk" ~actions a;
  let move = Nx.sub_s (Nx.mul_s (Nx.cast Nx.float32 a) 2.) 1. in
  let state = Nx.minimum_s (Nx.maximum_s (Nx.add x move) (-.bound)) bound in
  ( ~state,
    ~observation:(Nx.reshape [| 1 |] state),
    ~reward:(Nx.neg (Nx.abs state)),
    ~terminated:(Nx.greater_equal_s (Nx.abs state) bound) )

let env =
  {
    Fehu.Env.reset;
    step;
    walk_state;
    walk_observation = Nx.Ptree.Walk.tensor;
  }
