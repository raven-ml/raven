(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Preparing a tensor graph for ranges.

    A function's tensor graph states what to compute: values, movements of
    values, copies between devices and stores into storage. Before ranges index
    it ({!Rangeify.get_kernel_graph}), it is brought to a normal form: each
    output is stored into its storage, inline calls are inlined, copies and
    materialisations store into new storage, and the operations that the later
    passes cannot express are rewritten into ones they can. *)

val mop_index : ?memo:Indexing.memo -> Ops.t -> Ops.t option
(** [mop_index ~memo u], [u] an {!Op.Index} of a movement, is [u] as an index of
    the movement's source, at the indices the movement maps [u]'s to
    ({!Indexing.apply_movement_op}, which takes [memo]). A condition that [u]'s
    indices are valid under and that the moved indices no longer hold masks the
    result, [0] where it does not hold: a pad's condition, say, lost to a
    reshape that makes the index constant.

    An index with fewer indices than a reshape has axes indexes its source where
    the reshape leaves the trailing axes alone. It is [None] for any other
    movement so indexed.

    A load from a storage state in the indices is kept as it is. *)

val pm_views : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_views] moves the views over stores and effects towards storage:

    - a store through a selection of an index and of [0], as a padded view
      makes, stores through the index made valid ({!Shape.valid}) only where the
      selection's conditions hold: a selection of such a selection and of
      [`Invalid] gates on both conditions;
    - a movement or an index of storage ordered after effects ({!Op.After}) is
      the movement or index of its source ordered after them, and an index of a
      value ordered after effects is the index of the value ordered after them.
*)

val pm_mops : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_mops] is {!pm_views}, and an {!Op.Index} of a movement indexes the
    movement's source ({!mop_index}). *)

val pm_mops_in : ('ctx -> Indexing.memo) -> ('ctx, Ops.t) Ops.Pattern_matcher.t
(** [pm_mops_in memo_of] is {!pm_mops}, each index moved through a movement with
    the memo [memo_of ctx] of the rewrite's context [ctx] ({!mop_index}). *)

val expand_bitcast : Ops.t -> Ops.t option
(** [expand_bitcast bc] is the {!Op.Bitcast} [bc] of a value to a type of
    another size as shifts and casts of unsigned integers, lane by lane along
    its last axis: to a wider type, each group of narrow lanes is shifted into
    place and summed; to a narrower one, each wide lane is shifted and cast into
    each of its narrow lanes, the least significant first. [None] where the
    sizes are equal or the value is on a disk. *)

val prepare_rangeify :
  cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t
(** [prepare_rangeify ~cores sink] is the tensor graph of the function [sink] in
    the form {!Rangeify.get_kernel_graph} indexes. Running it leaves in the
    function's parameters and buffers what running [sink] leaves there, up to
    the rounding of the reductions it splits. Call-local storage ({!Op.Alloc})
    holds scratch values, which it may add or remove. In that form:

    - a value made in storage of its own for an output is computed into the
      output, unless it reads the output's storage;
    - an inline call ({!Ops.is_inline_call}) is its body on its arguments,
      except one a loop runs, which is compiled on its own;
    - effects are in one chain per storage ({!sequence});
    - a loop of lanes ({!loop_of_lanes}) is one kernel over its lanes, its
      call's body inlined ({!Ops.end_}), its carries in registers while they fit
      the private memory [cores] states of a thread ({!Heuristic.cores});
    - a call compiled on its own takes a run of storage's elements
      ({!contiguous_view}) as one shrink of the storage
      ({!Shape.run_of_storage}), or as the storage where the run is its leading
      elements. Outside loops, a run it only reads that starts elsewhere than
      its parameter assumes ({!Shape.storage_phase}) is stored into new storage,
      where new storage starts as the parameter assumes, unless the call also
      writes it ({!Shape.reads_storage_written});
    - a copy across devices is a store, of the whole value, into storage on its
      device: the one it is stored into, where that is a run of it, or new
      storage;
    - a store through bitcasts stores the value's bits into the storage, and no
      other bitcast changes the size of elements, except on a disk;
    - no value has an empty axis;
    - a large reduction over few outputs is two, the first materialised, as
      {!Setting.split_reduceop}, {!Setting.reduceop_split_size} and
      {!Setting.reduceop_split_threshold} say.

    Raises [Invalid_argument] if an inline call's argument does not fit its
    parameter: a storage parameter's size, a scalar's shape, or the data type.
    Raises [Invalid_argument] if a store's destination, inline calls inlined, is
    a broadcast: an {!Op.Expand} that stretches an axis of one element to more,
    a symbolic size included, or a movement, index, bitcast or {!Op.After} of
    one, even a view of it whose elements share no cell. Raises
    [Invalid_argument] on a store through a bitcast to a type of another size as
    {!Ops.store} says, and as {!sequence} does. *)

val contiguous_view : Ops.t -> (Ops.t * Ops.sint) option
(** [contiguous_view u] is [Some (b, offset)] if the elements of [u], in
    row-major order, are the elements of [b] from [offset] on, in order, where
    [u] is [b] viewed through movements and bitcasts that neither reorder nor
    skip elements. [b] is the node the view reads, simplified: storage, storage
    ordered after effects, a constant, a computed value, or a bitcast whose view
    does not start and end on whole elements of its source at a constant offset.
    [offset] counts elements of [b]'s type: a constant, or an expression of
    constants and bound variables, at every value of which the elements are that
    run, and through a bitcast only where it starts and ends on whole elements
    of its source at each. A scalar parameter, in a call's body, counts as a
    bound variable. It is [None] otherwise: when the movements reorder, skip,
    repeat or pad elements, when the offset reads a range or an unbound
    variable, and when [u] is empty. A run of symbolic size is found along one
    axis, and may not be along several.

    A run is found when [u] is shrinks and permutes of a reshape of [b]. Other
    runs are found where the simplified index of [u]'s elements is the range
    plus a constant, and some are not: 27 elements viewed as [[3; 3; 3]], shrunk
    to the first two along axis 0, reshaped to [[18]] and shrunk to elements 6
    to 9, whose index keeps divisions the simplifier does not recombine; flips
    that cancel across a reshape; and a read within one copy of an expanded
    value. A caller then treats [u] as a value of its own. *)

val loop_of_lanes : Ops.t -> bool
(** [loop_of_lanes e] is [true] iff [e] is a loop of lanes ({!Ops.end_}): an
    {!Op.End} over weak ranges, or the [0] a range of one point simplifies to,
    of a back edge of a call. *)

val check_lane_writes : Ops.t -> unit
(** [check_lane_writes e] checks that the step of the loop of lanes [e] writes
    none of the buffers it names. {!Schedule.export} makes this check, before it
    passes the step those buffers as arguments, which a step may write.

    Raises [Invalid_argument] if it does. *)

val lane_steps : Ops.t list -> Ops.t list
(** [lane_steps nodes] is the back edges of the loops of lanes among [nodes],
    each lane's step. *)

val sequence : Ops.t -> Ops.t
(** [sequence sink] is [sink] with each storage's states one chain, which holds
    what {!Ops.after} says the graph means. Each effect writes the states of its
    destinations, or, where its body shows none, of the {!Op.After}s that list
    it; it runs after the state of each {!Op.After} listing it whose storage it
    writes, and the effects listed before its first place there. A write is over
    the state {!Ops.after} says. Each state of the chain lists the one effect,
    or the stores of one disjoint write ({!Ops.after_disjoint}), that makes it,
    over the state before; every read names the state of the chain it reads, a
    join or a value ordered after effects the value under it; a destination, and
    an argument a call writes, names the state its write is over; a store
    through a bitcast of one element size stores the value's bits into the
    state. [sink] lists each chain's last state, the effects that write no
    storage, and its items that are no effect and no state. Effects whose order
    no state decides keep the order a walk from [sink] reaches them: two writes
    over one state are refused, so that order writes nothing another order would
    not.

    Raises [Invalid_argument] on two writes over one state, neither reading what
    the other left nor ordered after it, naming both, if an effect is listed
    over a state that needs it, and on a loop that runs anything but one call,
    or a call over a range that is no {!Ops.Axis_type.Loop} ({!Ops.end_},
    {!Ops.backedge}). On a loop of lanes it raises as {!Ops.end_} lists: a step
    holding a loop or code, carries whose lanes overlap, a row written twice, or
    a flag that is no carry of one boolean. It does not refuse a write to
    storage the step is not passed: {!Schedule.export} does
    ({!check_lane_writes}). *)

val trip_reads : Ops.t -> Ops.t
(** [trip_reads sink] is [sink], a sequenced graph ({!sequence}), with each
    loop's call reading, each trip, the values it computes from the state the
    loop writes, in every scope: [sink] and each body it calls, at any depth, a
    body that changes being sequenced first. A loop's call, the call of an
    {!Op.End} over {!Ops.Axis_type.Loop} ranges or of a back edge
    ({!Ops.backedge}) outside a loop of lanes, reads the state its write is
    over, the state its written arguments name, as each trip starts. An argument
    that reads that state as the state itself, as a reshape of it, or as a row
    the loop moves along is read when the call runs. Any other argument reading
    it is a value the call computes: the call becomes one of a body that
    computes each such value from its parameters and calls the original body on
    them, taking the state whole, and taking as they are the storage, rows,
    variables and values of other states the values read. A body that is no
    kernel is inlined there ({!Ops.is_inline_call}).

    Raises [Invalid_argument] if such a value reads a value that moves with the
    loop and is no row of storage, or if an argument stores a value that moves
    with the loop. *)
