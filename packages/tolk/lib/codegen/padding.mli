(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Trips that do nothing.

    A loop is padded with trips past its own where its size does not divide as a
    device wants it. Whatever the loop's range feeds has to leave those trips
    out, whoever pads it. *)

val idle :
  ?unwritten:(Ops.t -> Ops.t option) ->
  Ops.t ->
  Ops.t ->
  inside:Ops.t ->
  (Ops.t, Ops.t) result
(** [idle sink x ~inside] is [Ok sink'], the kernel [sink] whose trips of the
    range [x] where [inside] is false have nothing to do:

    - an index that reads [x] is gated by [inside], so that a load of it is [0];
    - a store that reads [x], be it in the value alone, has its index gated;
    - a loop over trips of [x] that repeats while a condition holds stops;
    - each reduction over [x] takes in the identity of its operation.

    It is [Error u] if an effect [u] of [sink] that reads [x] takes no gate, as
    a call takes none.

    [unwritten i] is what replaces an index [i] that reads [x] and that no store
    writes, and [None], the default, where [i] is gated as the others are. *)
