(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let f32 x = Int32.float_of_bits (Int32.bits_of_float x)

type t = {
  episode : int;
  length : int;
  score : float;
  compensation : float;
  naive : float;
}

let start =
  { episode = 0; length = 0; score = 0.; compensation = 0.; naive = 0. }

type row = {
  discount : float;
  last : bool;
  cut : bool;
  length : int;
  score : float;
  naive : float;
}

let step ~limit (t : t) ~reward ~terminated ~truncated =
  let length = t.length + 1 in
  let y = f32 (reward -. t.compensation) in
  let score = f32 (t.score +. y) in
  let compensation = f32 (f32 (score -. t.score) -. y) in
  let naive = f32 (t.naive +. reward) in
  let cut =
    truncated || match limit with Some l -> length >= l | None -> false
  in
  let last = terminated || cut in
  let discount = if terminated then 0. else 1. in
  let next =
    if last then { start with episode = t.episode + 1 }
    else { t with length; score; compensation; naive }
  in
  ({ discount; last; cut; length; score; naive }, next)
