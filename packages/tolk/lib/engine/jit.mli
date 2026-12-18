(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Captured schedules.

    A captured schedule is every call a function makes, in order, over what a
    caller gives it: parameters, which each run binds, for its inputs, buffers
    or externs for the storage it holds, and {!Op.Alloc}s for its intermediates.
    Lowering it once gives a schedule that runs again on other inputs: its
    intermediates share a few arenas and its kernels are compiled. The engine
    links the result once and runs it on each call. *)

val width : ?beam:int -> unit -> int
(** [width ~beam ()] is the width {!jit_lower} [~beam] searches at: [beam], or
    else the setting [JITBEAM]'s, or else [BEAM]'s. *)

val shaping : ?beam:int -> unit -> (string * string) list
(** [shaping ~beam ()] is {!Setting.shaping} as {!jit_lower} [~beam] compiles
    under it: with [BEAM] at the width the lowering searches, and [JITBEAM],
    which the lowering has read by then, unset ({!Setting.shaping_under}). Two
    lowerings whose [shaping] is equal compile alike, whatever [BEAM] and
    [JITBEAM] were. It binds no setting. *)

val jit_lower :
  ?beam:int ->
  ?search:
    (samples:Search.samples ->
    int ->
    Postrange.Scheduler.t ->
    Postrange.Scheduler.t) ->
  targets:(string -> Helpers.Target.t) ->
  Ops.t ->
  Ops.t
(** [jit_lower ~beam ~search ~targets linear] is the captured schedule [linear],
    an {!Op.Linear} of calls, ready to run: the storage it allocates
    ({!Op.Alloc}) is placed in arenas ({!Memory.memory_plan_rewrite}), and it is
    compiled ({!Compile.compile_linear}, with [search] and [targets]) with the
    beam width [beam], or else {!Setting.jitbeam}'s, or else {!Setting.beam}'s,
    as [BEAM], and [JITBEAM] unset.

    Raises as {!Compile.compile_linear} does. *)

val source_digest : string
(** [source_digest] is the digest of this library's sources, which a key of what
    they make depends on. *)
