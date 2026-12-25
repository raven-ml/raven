(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Reads of values by index, and the stages they read.

    An {e index} names an element of a value by one integer node per axis, often
    a range ({!Op.Range}). A movement places each element of its source
    somewhere in its result, so an index of the result gives one of the source
    ({!apply_movement_op}). An index is {e valid} where its element exists
    ({!Shape.valid}).

    A {e stage} ({!Op.Stage}) is a value that may be stored before the kernels
    that read it. A stage in global memory is {e removable} if a pass may
    compute it where it is read because that costs less, and {e kept} if not. *)

(** {1:indices Indices} *)

val is_gather : Ops.t -> bool
(** [is_gather u] is whether [u] is a gather: an {!Op.Index} of a tensor by a
    value with axes, which reads the tensor at the row each element of the value
    names. *)

val gated : Ops.t list -> Ops.t -> Ops.t
(** [gated idx x] is [x] where every index of [idx] is valid, and [0] elsewhere.
*)

val stack_select : Ops.t -> Ops.t list -> Ops.t
(** [stack_select i lanes] is the lane of [lanes] at the index [i], a tree of
    selections on the bits of [i], the most significant first: of two lanes,
    [where (i mod 2 < 1) l0 l1]. An [i] outside the lanes selects one of them.

    Raises [Invalid_argument] if [lanes] is empty. *)

(** {1:movements Movements}

    The validity a pad gives an index lasts only as long as the index expression
    carries it. A later movement that makes the index constant on an axis drops
    it: a [Reshape] to an axis of one element, an [Expand] that drops the
    leading index, a [Shrink] onto an axis of one element. A caller that reads
    through the index must mask the padded elements itself, as
    {!Prepare.mop_index} does with the conditions dropped, and
    {!Rangeify.get_kernel_graph} by making each [Pad] a selection. *)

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
    - [Pad] subtracts each padded axis' start, and the index is valid only where
      it falls within the source;
    - [Reshape] flattens the index in row-major order and splits it along
      [in_shape], simplified with the symbolic rules and the validity rules
      ({!Shape.val-symbolic}, {!Symbolic.pm_simplify_valid}). An index that lies
      outside the result where it is not valid may lie outside the source there.

    The ranges the result reads are ranges [idxs], [m] and [in_shape] read, each
    whole ({!Shape.simplify}).

    With [memo], the result for each [in_shape], [m] and [idxs], compared node
    by node, is computed once and read from [memo] after that. *)

val hold_reads : Ops.t list -> Ops.t list * (Ops.t list -> Ops.t list)
(** [hold_reads idxs] is [(held, restored)]. [held] is [idxs] with a parameter
    in place of each scalar read in it, such as a gather's of its positions, of
    the read's type and bounds. [restored us] is [us] with the reads back in
    place of their parameters.

    An index with reads must be held while a movement is applied to it, since a
    movement simplifies its index. Simplifying a read could rebuild the stores
    its state is ordered after, a second definition of the storage, or reduce
    its value, read at one element, to a value of other axes. *)

(** {1:ranges Ranges} *)

type fresh
(** The type for sources of new ranges. Their numbers count down from [-1], so a
    range's number tells whether it was made here, and when. *)

val fresh : unit -> fresh
(** [fresh ()] is a source that has made no range. *)

val new_ranges : fresh -> Ops.sint list -> Ops.t list
(** [new_ranges fresh sizes] is one new {!Ops.Axis_type.Weak} range for each
    size of [sizes]. *)

val with_ranges : Ops.t -> (Ops.t * Ops.t) list -> Ops.t
(** [with_ranges u subs] is [u] with each range that [subs] lists replaced by
    its pair. The nodes of [u] that no such range reaches are shared with the
    result. *)

val extent : Ops.t list -> float
(** [extent rs] is the product of the largest sizes of the ranges among [rs], a
    float since it can pass [max_int]. *)

val moves_with_loop : Ops.t -> bool
(** [moves_with_loop u] is whether [u] moves along a loop around a call, in the
    sense that a range it varies with is an {!Ops.Axis_type.Loop}. *)

val in_backedge : Ops.t -> bool
(** [in_backedge u] is whether [u] runs in a loop that a back edge repeats
    inside a kernel. A store of it outside the kernel would split the loop into
    a kernel a trip. *)

val digit : Ops.t -> Ops.t option
(** [digit x] is the range [x] is, or reads through floor divisions and
    remainders by positive constants alone, each dividing the size of what it is
    applied to: [(r / 16) mod 4] of a range [r] of 1024. Such an [x] takes each
    of its values as often as any other. *)

(** {1:stages Stages} *)

val is_kept : Ops.t -> bool
(** [is_kept u] is whether [u] is a kept stage. *)

val is_removable : Ops.t -> bool
(** [is_removable u] is whether [u] is a removable stage. *)

val kernel_boundary : Ops.t -> bool
(** [kernel_boundary u] is whether a kernel reads [u] as storage computed before
    it: storage, a kept stage, or a state or a reshape of either. *)

val is_register : Ops.t -> bool
(** [is_register u] is whether [u] is storage in a thread's registers, or a view
    or a state of it. No kernel is passed it as a buffer. *)

val runs_inside : Ops.t -> bool
(** [runs_inside u] is whether [u] is a part of the kernel that reads it: a
    range, a store or an end under a range it leaves open, which no kernel of
    its own could run, a state that waits for one of these, or a state of a
    thread's registers. *)

val run_of_stored : Ops.t -> bool
(** [run_of_stored u] is whether [u] is a run ({!Shape.is_run}) of what
    {!kernel_boundary} holds of. It is {!Shape.run_of_storage} of the graph once
    its kept stages are stored. *)

val region : Ops.t -> Ops.t list
(** [region v] is the nodes the value [v] computes before it reads storage or a
    stage in global memory, sources first. A stage in a kernel's own memory is
    computed with [v]. *)

val inline : Ops.t -> Ops.t list -> Ops.t
(** [inline stage idx] is the element of [stage] at [idx], computed there. *)

val stage_apart :
  ?device:Ops.device -> ?closed:Ops.t list -> fresh -> Ops.t -> Ops.t
(** [stage_apart ~device ~closed fresh u] is [u] read back from a kept stage
    over ranges of its own, one per range [u] is computed over, or per range of
    these in [closed], if given. The stage is on [u]'s device, or on [device]
    where [u] has none. *)

val stored_value : Ops.t -> Ops.t
(** [stored_value stage] is the value [stage]'s storage holds. It is [stage]'s
    own or, for a removable stage of a widening cast ({!Ops.widens}), the narrow
    value under the cast, which each read widens. *)

(** {1:graphs Graphs} *)

val compiled_on_its_own : Ops.t -> bool
(** [compiled_on_its_own c] is whether [c] is a call compiled on its own: of a
    kernel given as code, or of a precompiled body. *)

val readers : Ops.t list -> Ops.t -> Ops.t list
(** [readers nodes u] is the nodes of [nodes] that have [u] among their sources,
    each once, the last of [nodes] first. A call reads its arguments, its body
    left out. Partially applied to [nodes], [readers] walks them once. *)

val rebuild :
  ?gate:(Ops.t -> bool) -> (Ops.t -> Ops.t -> Ops.t) -> Ops.t -> Ops.t
(** [rebuild ~gate f root] is [root] with each of its nodes [u], sources first
    and outside the bodies of calls, replaced by [f u u'], [u'] being [u] on its
    sources' replacements. The nodes [gate] refuses, and those only they reach,
    are kept. *)
