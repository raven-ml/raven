(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Reads of values by index.

    A movement places each element of its source somewhere in its result, so an
    index of the result is an index of the source: {!apply_movement_op}.

    A {e stage} is a value that may be stored before the kernels that read it. A
    stage in global memory is {e kept}, stored before them, or {e removable}: a
    pass may compute it where it is read. The passes of {!Rangeify} share here
    what they ask of stages and how they compute one in place. *)

val is_gather : Ops.t -> bool
(** [is_gather u] is whether [u] is a gather: an {!Op.Index} of a tensor by a
    value with axes, which reads the tensor at the row each element of the value
    names. *)

type memo
(** The type for memos of {!apply_movement_op}. A memo keeps each index it was
    given and each result alive until the memo itself is dropped. *)

val memo : unit -> memo
(** [memo ()] is an empty memo. *)

val apply_movement_op :
  ?memo:memo -> Ops.sint list -> Ops.movement -> Ops.t list -> Ops.t list
(** [apply_movement_op ~memo in_shape m idxs] is the index, into a source of
    shape [in_shape], of the element that the movement [m] of that source places
    at the index [idxs]: one node per axis of the source, from one per axis of
    the result.

    - [Shrink] adds each axis' start;
    - [Permute] puts each index back on its source axis;
    - [Expand] drops the indices of the axes it adds in front;
    - [Pad] subtracts each padded axis' start, and the index is valid
      ({!Shape.valid}) only where it falls within the source;
    - [Reshape] flattens the index in row-major order and splits it along
      [in_shape], simplified with the symbolic rules and the validity rules
      ({!Shape.val-symbolic}, {!Symbolic.pm_simplify_valid}).

    The validity a [Pad] gives an index lasts only as long as the index
    expression carries it. A later movement whose simplification makes the index
    constant on an axis drops it: a [Reshape] to an axis of one element, an
    [Expand] that drops the leading index, a [Shrink] onto an axis of one
    element. A caller that reads through the index masks the padded values
    itself: {!Prepare.mop_index} with the conditions dropped,
    {!Rangeify.get_kernel_graph} by turning each [Pad] into a selection.

    With [memo], a result is computed once for each [in_shape], [m] and [idxs],
    compared node by node, and read from [memo] after that. The result is the
    same, since it depends on nothing else. *)

val hold_reads : Ops.t list -> Ops.t list * (Ops.t list -> Ops.t list)
(** [hold_reads idxs] is [(held, restored)], [held] being [idxs] with each
    scalar read in it, as a gather's of its positions, held as a parameter of
    the read's bounds, and [restored us] being [us] with the reads back in place
    of the parameters. A movement of an index simplifies it. Simplified in
    place, a read would have the stores its state is ordered after rebuilt, a
    second definition of the storage, or its value, read at one element, reduced
    to a value of other axes. *)

val stack_select : Ops.t -> Ops.t list -> Ops.t
(** [stack_select i lanes] is the lane of [lanes] at the index [i], a tree of
    selections on the bits of [i], the most significant first: of two lanes,
    [where (i mod 2 < 1) l0 l1]. An [i] outside the lanes selects one of them.

    Raises [Invalid_argument] if [lanes] is empty. *)

(** {1:ranges Ranges} *)

type fresh
(** The type for sources of new ranges. Their numbers count down from [-1], so
    that a range tells whether it was made here, and when. *)

val fresh : unit -> fresh
(** [fresh ()] is a source that has made no range. *)

val new_ranges : fresh -> Ops.sint list -> Ops.t list
(** [new_ranges fresh sizes] is one new {!Ops.Axis_type.Weak} range for each
    size of [sizes]. *)

val with_ranges : Ops.t -> (Ops.t * Ops.t) list -> Ops.t
(** [with_ranges u subs] is [u] with each range that [subs] lists replaced. The
    nodes of [u] that no such range reaches are shared with the result. *)

val extent : Ops.t list -> float
(** [extent rs] is the product of the largest sizes of the ranges among [rs], a
    float since it can pass [max_int]. *)

val moves_with_loop : Ops.t -> bool
(** [moves_with_loop u] is whether [u] moves along a loop around a call: a range
    it varies with is an {!Ops.Axis_type.Loop}. *)

val digit : Ops.t -> Ops.t option
(** [digit x] is the range [x] is, or reads through floor divisions and
    remainders by positive constants alone, each dividing the size of what it is
    applied to: [(r / 16) mod 4] of a range [r] of 1024. Such an [x] takes each
    of its values as often as any other. *)

val gated : Ops.t list -> Ops.t -> Ops.t
(** [gated idx x] is [x] where every index of [idx] is valid, and [0] elsewhere.
*)

(** {1:stages Stages} *)

val is_kept : Ops.t -> bool
(** [is_kept u] is whether [u] is a kept stage. *)

val is_removable : Ops.t -> bool
(** [is_removable u] is whether [u] is a removable stage. *)

val kernel_boundary : Ops.t -> bool
(** [kernel_boundary u] is whether a kernel reads [u] as storage computed before
    it: storage, a kept stage, or a state or a reshape of either. *)

val run_of_stored : Ops.t -> bool
(** [run_of_stored u] is whether [u] is a run ({!Shape.is_run}) of what
    {!kernel_boundary} holds of: {!Shape.run_of_storage} once stages are stored.
*)

val region : Ops.t -> Ops.t list
(** [region v] is the nodes the value [v] computes before it reads storage or a
    stage in global memory, sources first. A stage in a kernel's own memory is
    computed with [v]. *)

val inline : Ops.t -> Ops.t list -> Ops.t
(** [inline stage idx] is the element of [stage] at [idx], computed there. *)

val stage_apart :
  ?keep:Ops.keep -> ?device:Ops.device -> fresh -> Ops.t -> Ops.t
(** [stage_apart ~keep ~device fresh u] is [u] read back from a stage over
    ranges of its own, one per range [u] is computed over. The stage is on [u]'s
    device, or on [device] where [u] has none. [keep] defaults to {!Ops.Whole}.
*)

val stored_value : Ops.t -> Ops.t
(** [stored_value stage] is the value [stage]'s storage holds: [stage]'s own,
    or, for a removable stage of a widening cast ({!Ops.widens}), the narrow
    value under it, which each read widens. *)

(** {1:graphs Graphs} *)

val compiled_on_its_own : Ops.t -> bool
(** [compiled_on_its_own c] is whether [c] is a call compiled on its own: of a
    kernel given as code, or of a precompiled body. *)

val readers : Ops.t list -> Ops.t -> Ops.t list
(** [readers nodes u] is the nodes of [nodes] that have [u] among their sources,
    each once, the last of [nodes] first. The body of a call is none of its
    sources. Partially applied to [nodes], it reads them once. *)

val rebuild :
  ?gate:(Ops.t -> bool) -> (Ops.t -> Ops.t -> Ops.t) -> Ops.t -> Ops.t
(** [rebuild ~gate f root] is [root] with each of its nodes [u], sources first
    and outside the bodies of calls, replaced by [f u u'], [u'] being [u] on its
    sources' replacements. The nodes [gate] refuses, and those only they reach,
    are kept. *)
