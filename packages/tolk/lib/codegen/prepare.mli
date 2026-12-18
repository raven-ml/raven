(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Preparing a tensor graph for ranges.

    A function's tensor graph states what to compute: values, movements of
    values, copies between devices and stores into storage. Before ranges index
    it ({!Indexing.run_rangeify}), it is brought to a normal form: each output
    is stored into its storage, inline calls are inlined, copies and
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

val pm_mops : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_mops] moves movements towards the storage they view:

    - an {!Op.Index} of a movement indexes the movement's source ({!mop_index});
    - a store through a selection of an index and of [0], as a padded view
      makes, stores through the index made valid ({!Shape.valid}) only where the
      selection's conditions hold: a selection of such a selection and of
      [`Invalid] gates on both conditions;
    - a movement or an index of storage ordered after effects ({!Op.After}) is
      the movement or index of its source ordered after them, and an index of a
      value ordered after effects is the index of the value ordered after them.
*)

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
(** [prepare_rangeify ~cores sink] is the tensor graph of the function [sink]
    in the form ranges index. Running it leaves in the function's
    parameters and buffers what running [sink] leaves there, up to the
    rounding of the reductions it splits. Call-local storage ({!Op.Alloc})
    holds scratch values, which it may add or remove. In turn:

    {ol
     {- each output that stores a value into storage stores it in place: a value
        computed into new storage ({!Op.Alloc}) of the output's size is computed
        into the output's storage directly, and every other use of it reads the
        output. So is a value materialised by an {!Op.Stage}, when the output is
        the store itself rather than storage ordered after it. A value that
        reads the output's storage keeps storage of its own. A value stored into
        several outputs is placed in the first output the sink lists that takes
        it, and the others store that output;
     }
     {- movements and indices of storage ordered after effects are ordered after
        them as {!pm_mops} orders them, no index moving through a movement; each
        call to a function without its own compilation ({!Ops.is_inline_call})
        is replaced by its body, its parameters bound to its arguments viewed as
        flat storage and its local storage renamed, except a call a loop runs
        ({!Op.End}, {!Op.Backedge}), which is compiled on its own, since its
        body's stores would otherwise each run once over all the trips; an
        {!Op.End} of an {!Op.End} of a call is one end over the outer end's
        ranges followed by the inner's; and the movements and bitcasts of a copy
        from a disk move to the copy's result;
     }
     {- the graph's effects are sequenced ({!sequence}); }
     {- each loop of lanes ({!loop_of_lanes}) is one kernel over its lanes, its
        call's body inlined ({!Ops.end_}), with the bytes a thread of each device
        holds that [cores] states ({!Heuristic.private_bytes});
     }
     {- from the leaves up, with {!Shape.mop_cleanup}:
        - a large reduction over few outputs is split in two, when the setting
          {!Setting.split_reduceop} is on: the reduced axis of the input is
          split by the largest divisor from [256] down to [8] that keeps the
          first reduction's output within [2]{^ n} elements, [n] the setting
          {!Setting.reduceop_split_size}, and the first reduction is
          materialised. Where no such divisor divides a reduced axis, the
          longest reduced axis of at least eight times the largest split those
          bounds allow is padded at its end with the reduction's identity
          ({!Ops.identity_element}) to a multiple of that split, and split by
          it. It applies when the input's shape is known and the input has at
          least {!Setting.reduceop_split_threshold} times as many elements as
          the output, and only to an axis the input is not broadcast along;
        - a call compiled on its own, a kernel given as code or a precompiled
          call, takes an argument that is a run of storage's elements, or of a
          state of it, of the storage's type, through any movements
          ({!contiguous_view}), as one shrink of the storage
          ({!Shape.run_of_storage}), or as the storage where the run is its
          leading elements, which the call reads and writes in place; storage, a
          state of it or a run that the call only reads, outside loops, that
          starts elsewhere than its parameter assumes ({!Shape.storage_phase}),
          and that the call does not write through another argument
          ({!Shape.reads_storage_written}), is stored into new storage, where
          new storage starts as the parameter assumes;
        - a copy to the device the value is on is the value; a store of a copy
          into storage on the copy's device, or into a run of its elements from
          a constant start ({!contiguous_view}), stores the value, the store
          being the copy; any other copy stores the value, padded to its
          greatest shape, into new storage on the copy's device;
        - a materialisation ({!Op.Stage}) of storage or of a copy is its source;
          any other in global memory stores its source into new storage on its
          device, each slice at the coordinates of the stage's ranges;
        - a store of a reshape into a reshape of the same shape stores the
          sources; a store across devices first materialises its value on its
          own device; a store of a storage's contents into itself is dropped,
          while a store of the value the store before it stored stays, a state
          of its own; a store into a bitcast of storage stores the value bitcast
          to the storage's type, and one into a reshape over a bitcast stores
          the value, reshaped, into the bitcast; any other store through
          movements and bitcasts whose elements are a run of whole elements of
          storage or of a state of it ({!contiguous_view}) stores the value's
          bits into that run; one whose elements are a run from a constant start
          that begins or ends inside an element of the storage stores the
          elements it touches, its bytes from the value and their others as they
          were; and any other through a bitcast to a type of another size is
          refused;
        - a bitcast between types of different sizes is shifts and masks on
          unsigned integers, except on a disk;
        - a reduction of an empty axis to a non-empty result is the operation's
          identity ({!Ops.identity_element}), and any other value with an empty
          axis is [0];
        - the items a sink lists, and the effects an {!Op.After} lists, lose the
          movements, indices and bitcasts around them and around the storage of
          each {!Op.After} among them, and {!Op.Noop}s among them are dropped.
     }
    }

    Raises [Invalid_argument] if an inline call's argument does not fit its
    parameter: a storage parameter's size, a scalar's shape, or the data type.
    Raises [Invalid_argument] if a store's destination, inline calls inlined, is
    a broadcast: an {!Op.Expand} that stretches an axis of one element to more,
    a symbolic size included, or a movement, index, bitcast or {!Op.After} of
    one. Several of its elements are one cell, which the store would write once
    per element, in no order; a view of the broadcast whose elements share no
    cell, such as one row of it, is refused too. An expand that only adds axes
    of one, or empties an axis, stretches none. *)

val contiguous_view : Ops.t -> (Ops.t * Ops.sint) option
(** [contiguous_view u] is [Some (b, offset)] if the elements of [u], in
    row-major order, are the elements of [b] from [offset] on, in order, where
    [u] is [b] viewed through movements and bitcasts that neither reorder nor
    skip elements. [b] is the node the view reads, simplified: storage, storage
    ordered after effects, a constant, a computed value, or a bitcast whose view
    does not start and end on whole elements of its source at a constant offset.
    [offset] counts elements of [b]'s type: a constant, or an expression of
    constants and bound variables, through a bitcast only where the view starts
    and ends on whole elements of its source at every value of the variables. A
    scalar parameter, in a call's body, counts as a bound variable at its least
    value. It is [None] otherwise: when the movements reorder, skip, repeat or
    pad elements, when the offset reads a range or an unbound variable, and when
    [u] is empty. A run of symbolic size is found along one axis, and may not be
    along several.

    A run is found when [u] is shrinks and permutes of a reshape of [b]. Other
    runs are found where the simplified index of [u]'s elements is the range
    plus a constant, and some are not: 27 elements viewed as [[3; 3; 3]], shrunk
    to the first two along axis 0, reshaped to [[18]] and shrunk to elements 6
    to 9, whose index keeps divisions the simplifier does not recombine; flips
    that cancel across a reshape; and a read within one copy of an expanded
    value. A caller then treats [u] as a value of its own. *)

val loop_of_lanes : Ops.t -> bool
(** [loop_of_lanes e] is [true] iff [e] is a loop of lanes ({!Ops.end_}): an
    {!Op.End} over weak ranges, or the [0] a range of one point simplifies
    to, of a back edge of a call. *)

val lane_steps : Ops.t list -> Ops.t list
(** [lane_steps nodes] is the back edges of the loops of lanes among
    [nodes], each lane's step. *)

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
    {!Ops.backedge}). On a loop of lanes it raises as {!Ops.end_} lists: a
    step holding a loop or code, a write to storage the step is not passed,
    carries whose lanes overlap, a row written twice, or a flag that is no carry
    of one boolean. *)
