(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let lane root ~lanes i = (Nx.Rng.split ~n:lanes root).(i)
let draw l ~episode n = Nx.Rng.fold_in (Nx.Rng.fold_in l episode) n
let reset l ~episode = Nx.Rng.fold_in (draw l ~episode 0) 1
let env l ~episode ~n = Nx.Rng.fold_in (draw l ~episode n) 1
let policy l ~episode ~n = Nx.Rng.fold_in (draw l ~episode n) 0
let words k = Nx.to_array (Nx.Rng.to_tensor k)

let seed l ~episode =
  let w = words (reset l ~episode) in
  let unsigned x = Int64.logand (Int64.of_int32 x) 0xFFFF_FFFFL in
  Int64.logor (Int64.shift_left (unsigned w.(0)) 32) (unsigned w.(1))
