(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Schedules: from tensor graphs to the calls that realize them.

    A schedule is an {!Op.Linear} of calls, run in order: kernels, copies
    between devices and functions compiled on their own. The sink of the values
    to realize is first {!export}ed: the function it computes, apart from the
    buffers and the values of variables it was built over. {!create_linear}
    lowers the function to kernels ({!Prepare.prepare_rangeify},
    {!Rangeify.get_kernel_graph}) and orders them, and {!bind_externs} gives the
    schedule the buffers and values back. *)

(** {1:exports Exported functions} *)

val export : Ops.t -> Ops.t * Ops.t array
(** [export big_sink] is the function [big_sink] computes and its externs, what
    the function is given. The function is [big_sink] with each buffer
    ({!Op.Buffer}) in global memory and each bound variable, the bodies of calls
    included, replaced by the {!Op.Extern} ({!Shape.as_extern}) whose slot is
    its index in the array, in the order the rewrite meets them. So sinks that
    compute alike over other buffers and other values of their variables export
    one function, up to the numbers of their ranges, which order a kernel's
    loops ({!numbered}):
    - the storage a body makes ({!Op.Alloc}) is numbered by its order in the
      body, from [-1] down;
    - a call passes what its body names from around it, an extern or a free
      variable, as arguments past its own, unless its body is compiled already;
    - {!Op.Detach} and {!Op.Contiguous_backward}, which mark a value for its
      gradient alone, are the value. *)

val bind_externs : Ops.t array -> Ops.t -> Ops.t
(** [bind_externs externs linear] is [linear] with each {!Op.Extern} outside the
    bodies of its calls replaced by the element of [externs] at its slot: what
    {!export} gives back its buffers and bound variables, and any other nodes of
    their types and sizes give another program's. Raises [Invalid_argument] if
    [externs] has no such element. *)

val bindings : Ops.t array -> (string * int) list
(** [bindings externs] is the value of each bound variable of [externs], by name
    in increasing order. A name bound to several values is left out: the calls
    that read it pass each its own. *)

(** {1:ordering Ordering kernels}

    A kernel graph ({!Rangeify.get_kernel_graph}) states what its kernels read
    and write, and {!create_schedule} puts them in order.

    {2:states States}

    Each storage's {e states} form a chain. The storage is the first, and an
    {!Op.After} of a state lists the kernels of the one {e write} over it, which
    make the next. A kernel that an {!Op.After} of a later state of the same
    storage lists again is no part of that write.

    A kernel reads the states its arguments name: a join ({!Ops.is_join}) names
    the state under it, and a view of a storage ({!Ops.whole}) that storage's
    state. Through an argument it writes, a kernel reads the state its write is
    over, and a view it stores through names the storage and no state. A call
    that writes a state through one argument ({!Shape.written_params}) and reads
    it through another reads it as it was before the call.

    A kernel runs after the kernels that write the states it reads, those that
    the joins it reads through wait for, and those of the write that made the
    state it writes over. It runs before every other kernel of each write over a
    state it reads, whichever elements each touches. The kernels of a write
    marked disjoint ({!Ops.after_disjoint}) run in any order, whichever
    {!Op.After}s list each: reading the state they write orders none before
    another.

    {2:copies Copies}

    Those orders may form a cycle, as [b + a * 3] does where [b] read [a] before
    [a] was assigned, or as two buffers swapped through values computed from
    each do. The reads by which one kernel on the cycle must run before the next
    then read copies of their whole states, or of its own run for a view of a
    state, in call-local storage ({!Op.Alloc}): the reads between the two
    kernels whose states, but for those copied already, have the fewest bytes. A
    kernel of its own makes each copy once, before the overwrite and any loop. A
    loop whose call writes a state through one argument and reads it through
    another copies it in the loop, as each trip starts.

    A copy starts where its state's storage does. Where that is off the start of
    the parameter that reads it, for storage the call writes, the copy is made
    whether or not there is a cycle, and starts where new storage does
    ({!Shape.allocated_start}). A copy of storage of no device, a function's
    parameter, has none either, and is placed with the call's arguments.

    {2:picking Picking}

    A kernel's number is its place in the order {!Ops.toposort} of the graph
    meets it. The first kernel that takes a buffer some kernel writes {e makes}
    all of it, and the last {e frees} it, through whichever views
    ({!Memory.taken}), bytes unrounded. No kernel makes or frees storage that
    the schedule is given ({!scope}). Of the kernels ready to run, the lowest
    numbered runs of the first of these kinds that has one:
    + in the schedule's [Own] graph, those that make no storage, so that an
      update written over its own arguments runs as soon as its gradient is
      made;
    + those that free storage and make none;
    + those that free storage and on no device make more than they free;
    + the others.

    So the order depends on the graph, the order of each node's sources
    included, and on the scope, and on nothing the process built before. It is
    no promise of the least storage.

    {2:calls Calls}

    Each call's arguments are the storage of its reads and writes, or the views
    of it that move with the loops the call runs in, and the scalar arguments of
    a precompiled call, such as an expression of a loop's trip. A bound variable
    leaves its call. A loop of a call, an {!Op.End} of the call over
    {!Ops.Axis_type.Loop} ranges, stays such an end around the call, or around
    an {!Op.Linear} of the copies it makes as each trip starts and the call. A
    back edge of a call ({!Ops.backedge}) stays a back edge, its condition the
    storage it reads. *)

(** The type for where a graph of kernels is scheduled, which decides the
    storage its schedule is given: storage that outlives the schedule, which no
    kernel of it makes or frees and its order counts at no step. *)
type scope =
  | Own
      (** The schedule's own graph, the body of no loop and of no other call: it
          is given its externs and the parameters that view them ({!Ops.whole}).
      *)
  | Loop_body
      (** The body of a call that an {!Op.End} over {!Ops.Axis_type.Loop} ranges
          holds, one of one trip included, which then folds and inlines the
          call: it is given every parameter, its caller's storage for every
          trip. *)
  | Call_body
      (** The body of any other call, one a back edge holds among them: it is
          given no parameter, whatever its caller is given. *)

val create_schedule : scope -> Ops.t -> Ops.t
(** [create_schedule scope sched_sink] is the {!Op.Linear} of the kernel calls
    of the kernel graph [sched_sink], in order for [scope], with the kernels
    that make its copies ({{!section-copies}Copies}), each call on its storage
    ({{!section-calls}Calls}).

    Raises [Invalid_argument] if two {!Op.After}s of one state list different
    kernels, if a call whose body does not show its writes takes one state at
    two arguments and writes it, if a cycle is left that no copy cuts, if an
    effect is not a call, a loop of a call, a store or an {!Op.After}, or if a
    kernel's argument, scalars and bound variables aside, leads through its
    first sources to a leaf other than storage, such as a constant. *)

(** {1:linear Linearizing}

    {!create_linear} schedules a function and the bodies of the calls in it that
    are compiled on their own, each in its {!scope}: the function as the
    schedule's own, a call that an {!Op.End} over loop ranges holds as a loop's,
    any other as a call's.

    {2:steps Steps}

    + The stores of the function, their effects sequenced ({!Prepare.sequence}),
      become the body of a call compiled on its own. It takes as parameters the
      contiguous views of storage that copies read and stores store into, so
      that a kernel does not depend on where a view starts, and reads every
      extern as it is.
    + Each body is scheduled, and its schedule's parameters bound to its call's
      arguments. A call makes its call-local storage anew, on its device or else
      the first device its arguments are on. A kernel takes each variable it
      reads as a nameless parameter, and its call passes the variable, whose
      value a run that binds its name replaces: kernels that differ in that
      value alone are one program. A call's other scalars, such as an expression
      of a loop's trip, reach its kernels the same way.
    + A kernel that only copies a buffer between devices, or to or from a disk,
      becomes a call of a store, between views of its arguments where it copies
      a run of one into a run of the other.
    + The calls that can run in parallel become launches ({!Launches.group}),
      the schedule being given the externs.
    + If {!create_linear}'s [plan] is [true], the storage the schedule allocates
      is placed in arenas ({!Memory.memory_plan_rewrite}).

    {2:kept Kept schedules}

    A body is scheduled once per scope when the setting {!Setting.scache} is [1]
    or more: a call that asks for a body another domain is scheduling waits for
    it. From [2], the default, schedules are also kept on disk
    ({!Helpers.Diskcache}, table ["schedule_cache"]) for later processes.

    A kept schedule serves the same body, up to its numbers of ranges and
    storage ({!numbered}): each call gets it back in its own. It serves the same
    scope, the same values of the settings and variables that shape what
    compilation makes ({!Setting.shaping}), the same cores of each device, and
    the same sources of this library. An entry that does not read as a schedule
    is made anew and replaced. *)

type numbering = {
  key : string;  (** The graph's key under that numbering. *)
  place : Ops.t -> Ops.t;
      (** Each node of the graph's in another graph replaced by its placeholder.
      *)
  restore : Ops.t -> Ops.t;  (** The inverse of [place]. *)
}
(** The type for a graph numbered by its own order: a process names each range
    and each piece of storage from counters that depend on what it did before,
    so a key or a kept graph names them by their order instead. *)

val numbered : Ops.t -> numbering
(** [numbered g] numbers the ranges and the storage [g] reaches, that of its
    calls' bodies too, by their order in [g]. Two graphs equal up to renaming of
    those numbers have the same [key], except where a range's bound or a piece
    of storage's size reads another that is numbered: such graphs may key apart,
    which costs a miss. Storage at a negative slot, which {!export} numbered, is
    left as it is. *)

val create_linear :
  ?plan:bool -> cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t
(** [create_linear ~plan ~cores fn] is the schedule that runs the function [fn]
    ({!export}), whose results are stored into its externs: calls whose
    arguments are the externs, views of them and storage the schedule allocates
    ({!Op.Alloc}). [cores] tell each device's kernels: their tensor cores, and
    whether they run their points in parallel ({!Rangeify.get_kernel_graph}). A
    device it does not list takes no core and runs them in turn.

    The schedule is made by the steps above ({{!section-steps}Steps}), the last
    if [plan] (default [true]). A jit that joins schedules, or binds their
    externs to storage of its own, plans it after ({!Jit.jit_lower}).

    With the setting {!Setting.spec} at [1] or more, [fn] and each body are
    checked against {!Spec.tensor}. With {!Setting.debug} at [1] or more, each
    schedule of more than one call prints its size and time on standard output.

    Raises [Invalid_argument] as {!create_schedule}, {!Prepare.sequence},
    {!Prepare.prepare_rangeify} and {!Rangeify.get_kernel_graph} do, if a kernel
    that is not a copy accesses buffers on several devices, or if storage that
    [fn] makes outside the calls compiled on their own names no device. *)

(**/**)

(* For the suites and benches of tolk and rune. *)

val create_linear_with_vars :
  ?plan:bool ->
  cores:(Ops.device * Heuristic.cores) list ->
  Ops.t ->
  Ops.t * (string * int) list
(** [create_linear_with_vars ~plan ~cores big_sink] is the schedule that
    realizes the values of [big_sink], whose results are stored into buffers,
    with the {!bindings} of its variables: [big_sink] is {!export}ed, scheduled
    ({!create_linear}) and bound again ({!bind_externs}). Raises as
    {!create_linear} does. *)

val contiguous_mops_to_view : Ops.t -> Ops.t -> Ops.t option
(** [contiguous_mops_to_view c src] is, for the copy, stage or store [c] of the
    movements and bitcasts [src] of a buffer, [c] of a view of the buffer's
    elements ({!Prepare.contiguous_view}) when they are contiguous, and that
    view for any other [c]; [None] when they are not contiguous or [src]'s shape
    is symbolic, for a copy or a stage when the elements start at bound
    variables, and for a store of a value that reads the buffer short of the
    stored states of other storage, which the kernel split then stages. A
    store's [src] views the buffer through whichever of its states it names: the
    states order the store, and the store writes the buffer as it runs. The view
    is the buffer shrunk to the elements and bitcast to [src]'s type, reshaped
    to [c]'s shape. A stage's view lies at an alignment at least the stage's
    ({!Shape.storage_phase}), at the stage's phase modulo that alignment. *)

val is_store_after : Ops.t -> bool
(** [is_store_after u] is [true] iff [u] is an {!Op.After} that orders a store
    into storage: storage other than call-local storage ({!Op.Alloc}), or any
    storage whose first effect is a store. *)

val copies : unit -> int
(** [copies ()] is the number of copies of states {!create_schedule} has made,
    in every domain, since the program started. *)

val schedules : unit -> int
(** [schedules ()] is the number of bodies {!create_linear} has scheduled anew,
    in every domain, since the program started. A body it finds kept in memory
    or on disk adds none. *)
