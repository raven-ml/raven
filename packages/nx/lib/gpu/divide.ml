(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* m's quotient is taken 16 bits at a time, since (2^s - d) 2^32 passes 63
   bits. *)
let word d =
  if d < 1 || d >= 1 lsl 32 then 0
  else
    let rec log2_up s = if 1 lsl s >= d then s else log2_up (s + 1) in
    let s = log2_up 0 in
    let a = ((1 lsl s) - d) lsl 16 in
    let r = (a mod d) lsl 16 in
    let m = ((a / d) lsl 16) + (r / d) + 1 in
    m lor (s lsl 32)
