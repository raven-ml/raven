(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

type t = {
  pre_isel_matcher : (unit -> int, Ops.t) Pattern_matcher.t;
  isel_matcher : (unit, Ops.t) Pattern_matcher.t;
  asm : Ops.t -> Ops.t -> string;
}
