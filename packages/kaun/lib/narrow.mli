(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Floats narrower than [float32], computed at [float32].

    Each Nx operation rounds its result to its dtype, so a composition of
    several at [bfloat16] rounds at every step, its constants before the first.
    A function that composes them computes such a float at [float32] and rounds
    its result once. *)

type 'd at = { f : 'c. (float, 'c) Nx.dtype -> (float, 'c, 'd) Nx.t }
(** The type for a computation at the float dtype it is given, which casts its
    operands there with {!Nx.cast}. *)

val wide : (float, 'b) Nx.dtype -> 'd at -> (float, 'b, 'd) Nx.t
(** [wide dt c] is [c.f float32] rounded once to [dt] where [dt] is narrower
    than [float32], and [c.f dt] otherwise. *)
