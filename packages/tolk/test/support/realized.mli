(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The schedule of a graph that names its own storage. *)

open Tolk

val create_linear_with_vars :
  ?plan:bool ->
  cores:(Ops.device * Heuristic.cores) list ->
  Ops.t ->
  Ops.t * (string * int) list
(** [create_linear_with_vars ~plan ~cores big_sink] is the schedule that
    realizes the values of [big_sink], whose results are stored into buffers,
    with the {!Schedule.bindings} of its variables: [big_sink] is
    {!Schedule.export}ed, scheduled ({!Schedule.create_linear}) and bound again
    ({!Schedule.bind_externs}). Raises as {!Schedule.create_linear} does. *)
