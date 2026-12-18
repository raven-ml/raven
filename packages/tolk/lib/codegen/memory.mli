(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Memory planning: the storage of a schedule at shared addresses.

    A schedule ({!Op.Linear}) is a list of {e entries} run in order: calls, and
    loops around calls ({!Op.End}, {!Op.Backedge}). It allocates a buffer
    ({!Op.Alloc}) for each intermediate value, though most are needed by a few
    of its calls only. Planning places the buffers whose {e lives} do not
    overlap at shared addresses of one large buffer per device, the device's
    {e arena}, so the schedule needs less memory.

    {b Lives.} A buffer lives from the first call that takes it to the last, the
    calls of a loop in the order of one trip. A buffer that one loop alone
    takes, as call-local storage of the loop's call is, lives within a trip, and
    the loop holds its trip's peak for its whole run. Such a buffer must hold
    nothing that a trip reads and an earlier trip left; the plan does not check
    it. A loop's state passes between trips in buffers that an entry beside the
    loop takes too. Such a buffer lives as if the loop were one call, and so
    does a back edge's flag. Two lives meet where each starts no later than the
    other ends.

    A buffer's bytes are free from the call after its last. An arena is one
    allocation, and the executor runs the work that writes an allocation after
    every earlier use of it, a copy's included.

    {b Arenas.} Each device has one arena, which its copies and its kernels
    share. The executor orders the work of several devices by allocation. Where
    a device whose work the host runs reuses bytes a GPU's copy touched, its
    work, and the run that submits it, wait for the GPU's earlier work.

    {b Places.} An arena's buffers are placed largest first, ties in the order
    they first appear. Between the start of the arena and the buffers already
    placed whose lives meet its, each takes the start of the smallest gap that
    holds it, the lowest of equal gaps, or else the first place past them.
    Placing [b] buffers costs [O(b²)]. *)

(** {1:storage Storage} *)

val taken : Ops.t -> Ops.t list
(** [taken e] is the storage that the entry [e] takes, each once, in the order
    its calls take it: the buffer, allocation, extern or parameter
    ({!Op.Buffer}, {!Op.Alloc}, {!Op.Extern}, {!Op.Param}) that each argument of
    its calls is or views ({!Ops.storage_base}). A loop takes the storage of
    each of its calls, and a back edge its flag first. *)

val bytes : Ops.t -> int
(** [bytes b] is the bytes the buffer [b] takes of its arena once planned: its
    phase ({!Ops.type-param_arg}) and size, rounded up to 256. *)

(** {1:planning Planning} *)

val memory_plan_rewrite : Ops.t -> Ops.t
(** [memory_plan_rewrite linear] is the schedule [linear] with the buffers it
    allocates placed in arenas. It plans each allocation that its entries take
    ({!taken}) on a device that is no disk. Any other storage is held by whoever
    made it, and stays.

    Each arena is a new allocation ({!Shape.alloc}) of {!Dtype.Int8} that ends
    with the last of its buffers' bytes ({!bytes}). Each planned buffer is
    replaced wherever [linear] reaches it outside call bodies by a view of its
    type ({!Ops.bitcast}) of the arena's bytes from its phase past its place, so
    it keeps its phase.

    [linear] is itself if {!Setting.no_memory_planner} is set or it has no
    buffer to plan. With {!Setting.debug} at [1] or more, the memory saved is
    printed on standard output. *)
