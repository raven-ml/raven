(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Attention's plans (nx_metal.mli's Attention). *)

val bound_offsets : int -> unit
(** [bound_offsets n] is nx_metal.mli's [bound_offsets]. *)

val plan :
  gpu:Plan.gpu ->
  Nx_kernel.Prog.t ->
  scale:float ->
  table:int option ->
  rows:int option ->
  lengths:int option ->
  starts:int option ->
  Operands.t ->
  (Plan.t option, Nx_array.answer) result
(** [plan ~gpu p ~scale ~table ~rows ~lengths ~starts xs] plans attention by [p]
    over [xs]. The destinations are [o] and [lse]. Loads start with [q], [k] and
    [v]. Each of [table], [rows], [lengths] and [starts] gives its load index
    when present. [p]'s loads come last. The plan is [Ok None] for a call of no
    row and [Error Declined] where a unit's estimate exceeds {!Plan.allowed} or
    Loop declines a temporary of [p]'s.

    nx.metal has checked the call: its dtypes, [p] and its shapes fit, and its
    accumulator is [float32]. *)
