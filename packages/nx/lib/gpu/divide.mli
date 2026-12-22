(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Division by an invariant integer on a GPU.

    A GPU divides integers in software. A kernel that divides many indices below
    [2{^32}] by one [d] reads [d]'s word instead, which the host makes once:
    divide.h's [NX_DIVIDE(n, w)] is [n / d] by it, a product's high half, an add
    and a shift. *)

val word : int -> int
(** [word d] is [d]'s word where [1 <= d < 2{^32}]: [s = ⌈log₂ d⌉] from bit 32
    and [m = ⌊2{^32} (2{^s} - d) / d⌋ + 1], below [2{^32}], beneath it. It is
    [0] for any other [d], which a kernel never divides by. *)
