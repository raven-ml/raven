(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'd state = 'd Nx.int64_t

let walk_state c s = Nx.Ptree.Walk.tensor c s
let size = 5
let cells = size * size
let actions = 4
let goal = Int64.of_int (cells - 1)
let wall = Int64.of_int ((2 * size) + 2)

let reset key =
  let state = Nx.scalar_at (Nx.Rng.placement key) Nx.int64 0L in
  (~state, ~observation:state)

let step _key cell a =
  Discrete.check ~env:"Grid_world" ~actions a;
  let n = Int64.of_int size in
  let is k = Nx.cast Nx.int64 (Nx.equal_s a k) in
  let row = Nx.add (Nx.div_s cell n) (Nx.sub (is 1L) (is 0L)) in
  let col = Nx.add (Nx.mod_s cell n) (Nx.sub (is 3L) (is 2L)) in
  let inside x = Nx.logical_and (Nx.greater_equal_s x 0L) (Nx.less_s x n) in
  let next = Nx.add (Nx.mul_s row n) col in
  let free =
    Nx.logical_and
      (Nx.logical_and (inside row) (inside col))
      (Nx.not_equal_s next wall)
  in
  let state = Nx.where free next cell in
  let terminated = Nx.equal_s state goal in
  let reward = Nx.sub_s (Nx.mul_s (Nx.cast Nx.float32 terminated) 11.) 1. in
  (~state, ~observation:state, ~reward, ~terminated)

let env =
  {
    Fehu.Env.reset;
    step;
    walk_state;
    walk_observation = walk_state;
  }
