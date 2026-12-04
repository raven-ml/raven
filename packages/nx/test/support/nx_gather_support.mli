(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** {!Nx.take} and the scatter that is its transpose on a set's values, for the
    suites of nx's GPU kernel libraries.

    At every dtype, a take is nx.mli's definition: the operand's axis, or its
    flattening, replaced by the positions' axes, each position's element read
    there and zero outside the axis. Positions have zero to three axes, several
    most often, positions outside the axis and int64's extremes among them, and
    extents of zero and one; operands and positions lie on the set's devices in
    C order, reversed, transposed, and positions broadcast along their first
    axis. A take and a scatter [Add] of small integers, at positions of two axes
    in C order and as transposes, give the host's values. *)

val tests : (unit -> (module Nx.Devices)) -> Windtrap.test list
(** [tests set] is the tests above on [set ()], which each test calls and which
    skips it ({!Windtrap.skip}) where the set does not open. *)
