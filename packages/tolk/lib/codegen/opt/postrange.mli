(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Applying kernel optimisations.

    A kernel's axes are its ranges ({!Op.Range}) with a positive count, except
    serial loops, listed by argument ({!Ops.compare_range_arg}), the weak and
    upcast ranges that a reduction closes last. A range's role in a reduction is
    that a reduction ({!Op.Reduce}) closes it: its axis is a reduce axis, and an
    upcast of it unrolls the reduction into the thread's lanes. An optimisation
    ({!Opt.t}) names an axis by its position in that list, and rewrites the
    kernel: a split replaces an axis [r] of size [n] by [r'] of size [n / a] and
    a new axis [s] of size [a], and every use of [r] by [r' * a + s], or
    [s * (n / a) + r'] from the top; a pad grows an axis to a multiple and makes
    the steps it adds no-ops, guarding each access whose index reads the axis
    and each store and loop back edge ({!Op.Backedge}) that runs along it; a
    swap exchanges two global axes' identities; a tensor core replaces a
    reduction of products by a matrix multiply-accumulate ({!Op.Wmma}).

    On the [CPU] device, a pad of an axis that no reduction closes and no loop's
    bound reads guards a load only at an index a store writes or ordered after
    an effect: any other load reads a padded step at the axis's last real index,
    a value that reaches only the guarded stores of padded steps. *)

(** {1:schedulers Schedulers} *)

(** Schedulers.

    A scheduler holds a kernel and the optimisations applied to it so far. It is
    mutable: applying an optimisation rewrites its kernel in place. *)
module Scheduler : sig
  type t
  (** The type for schedulers. *)

  val v : Ops.t -> Renderer.t -> t
  (** [v ast ren] schedules the kernel [ast], the sink of a kernel
      ({!Ops.type-kernel_info}), for [ren], with the ranges its reductions and
      ends close flattened ({!Simplify.pm_flatten_range}). A sink without a
      kernel's argument takes the default one ({!Ops.val-kernel_info}). *)

  val copy : t -> t
  (** [copy k] is a scheduler of [k]'s kernel and optimisations, which applying
      an optimisation to either does not change in the other. *)

  val ast : t -> Ops.t
  (** [ast k] is [k]'s kernel. *)

  val ren : t -> Renderer.t
  (** [ren k] is the renderer [k] optimises for. *)

  val applied_opts : t -> Opt.t list
  (** [applied_opts k] is the optimisations applied to [k], in order: those
      [ast k]'s argument lists. *)

  (** {1:axes Axes} *)

  val rngs : t -> Ops.t list
  (** [rngs k] is [k]'s axes. *)

  val shape_len : t -> int
  (** [shape_len k] is the number of [k]'s axes. *)

  val full_shape : t -> Ops.sint list
  (** [full_shape k] is the size of each of [k]'s axes, simplified. *)

  val axis_types : t -> Ops.Axis_type.t list
  (** [axis_types k] is the role of each of [k]'s axes. *)

  val reduce_ranges : t -> Ops.t list
  (** [reduce_ranges k] is the ranges [k]'s reductions close, each once. *)

  val axes_of : ?reduce:bool -> t -> Ops.Axis_type.t list -> int list
  (** [axes_of ~reduce k types] is the positions of [k]'s axes of a role in
      [types], or of any role if [types] is [[]], that are reduce axes if
      [reduce] is [true] and are not if it is [false]. Without [reduce], any. *)

  val upcast_size : t -> Ops.sint
  (** [upcast_size k] is the product of the sizes of [k]'s
      {!Ops.Axis_type.Upcast} axes. *)

  val read_by_bounds : t -> Ops.t list
  (** [read_by_bounds k] is the ranges that the bound of one of [k]'s ranges
      reads, as [i] in a loop [j < x[i]]. A loop has one count of trips, so none
      of them can become a thread's lanes. *)

  val opaque : t -> Ops.t list
  (** [opaque k] is [k]'s opaque operations, but those of the bodies it calls:
      its calls ({!Ops.call}), of code in the target's language among them
      ({!Ops.type-native}). Each runs once for each point of the ranges its
      sources read, and takes one pointer or value for each source. *)

  val read_by_opaque : t -> Ops.t list
  (** [read_by_opaque k] is the ranges that a source of one of [k]'s {!opaque}
      operations reads, as [i] in [f(&x[i])] or [popcount(x[i])]. Each takes one
      pointer or value for each source, so none of them can become a thread's
      lanes, which would pass it a vector. *)

  val unread_by_opaque : t -> Ops.t list
  (** [unread_by_opaque k] is [k]'s ranges that the sources of one of its
      {!opaque} operations do not read, as [j] for [f(&x[i])] beside a loop over
      [j]. Every thread of a launch runs each such operation, so none of them
      can take threads, which would run it once in each. *)

  val threadless : t -> Ops.t list
  (** [threadless k] is [k]'s ranges that take no threads: those
      {!unread_by_opaque}, those inside a loop a back edge repeats, and the weak
      ranges whose steps share storage with the code outside them
      ({!section-rewriting}). *)

  val upcastable_dims : ?reduce:bool -> t -> int list
  (** [upcastable_dims ~reduce k] is the positions of [k]'s global, local and
      weak axes of a known size that no range's bound reads ({!read_by_bounds}),
      no opaque operation reads ({!read_by_opaque}) and no register store or
      loop's condition depends on ({!section-rewriting}), that are reduce axes
      if [reduce] is [true] and are not if it is [false] (default). *)

  val group_for_reduces : t -> int
  (** [group_for_reduces k] is the number of [k]'s reduce axes that are warp or
      local axes. *)

  val reduceops : t -> Ops.t list
  (** [reduceops k] is [k]'s reductions, in {!Ops.backward_slice}'s order. *)

  val reduceop : t -> Ops.t option
  (** [reduceop k] is the first of [reduceops k]. *)

  val bufs : t -> Ops.t list
  (** [bufs k] is [k]'s indexed accesses ({!Op.Index}), in the reverse of
      {!Ops.backward_slice}'s order. *)

  val colored_shape : t -> string
  (** [colored_shape k] is the size of each of [k]'s axes, right-aligned in four
      columns and coloured by its role ({!Ops.Axis_type.color}). *)

  (** {1:rewriting Rewriting}

      A split into lanes ({!Opt.Upcast}) runs points of an axis in one thread,
      which holds one copy of each register: points that write a register cell
      different values leave one of them. A step of a weak axis reads a register
      cell only after writing it, or one no step writes ({!Ops.Axis_type.Weak}),
      so an axis takes lanes unless a register store's cells, value or gate, or
      the condition that repeats a loop ({!Op.Backedge}), depends on it in data:
      a value depends on what its sources depend on, a register load on its
      offsets and gate alone, since its cell holds what the same step stored, an
      {!Op.After} on its first source, and a reduction on its value but the axes
      it closes.

      Threads have their own registers, but run unordered with the code outside
      their axis, and an effect that does not depend on a thread axis runs in
      one of its threads ({!Ops.Axis_type}). So a weak axis takes no threads,
      global or local, when an effect that depends on it and one that does not
      access one storage of global or shared memory and one of them writes it,
      or when one that does not depend on it reads a register one depending on
      it writes, which holds the last step's value. The effects are stores,
      calls and code in the target's language: each reads what its data loads
      and the pointers it passes, and writes what it stores into, a call the
      arguments its body writes ({!Shape.written_params}) and code every pointer
      it is passed.

      A range inside a loop that a back edge repeats ({!Op.Backedge}), one an
      operation running in the loop ends, takes no threads either: the loop's
      condition decides each trip for all of the range's steps, and threads
      would run them apart, around a condition one of them writes and none waits
      for. A tensor core's instruction runs across its warp's threads together,
      so no core takes a reduction inside a loop a back edge repeats: the warp's
      threads may leave the loop at different trips. *)

  val convert_weak_to_global : t -> unit
  (** [convert_weak_to_global k] makes global each weak range that an end of
      [k]'s sink closes and no reduction does, whose bound a launch computes
      ({!Ops.known_at_launch}), that every buffered value ({!Op.Stage}) runs
      inside and that take threads ({!threadless}), if [k]'s renderer has local
      indices. *)

  val shift_to :
    ?top:bool ->
    ?new_rng:Ops.t ->
    t ->
    Ops.t ->
    int ->
    Opt.target ->
    Ops.t * Ops.t
  (** [shift_to k r amount target] splits the axis [r] into [(r', s)]: [r'] of
      [r]'s size divided by [amount], and [s], of size [amount] and [target]'s
      role, a new range numbered after every range of [k]'s kernel unless
      [new_rng] is given. [r] becomes [r' * amount + s], or [s * size r' + r']
      if [top] (default [false]), and the ranges reductions and ends close stay
      flat.

      Raises [Invalid_argument] if [amount] is not greater than [1], if [r]'s
      role is not among [split_targets target], if [r]'s trips are not known at
      launch ({!Ops.known_at_launch}), if [target] is {!Opt.Upcast} and [r]
      takes no lanes ({!read_by_bounds}, {!read_by_opaque},
      {!section-rewriting}), or {!Opt.Local} and [r] takes no threads
      ({!threadless}), or if [amount] does not divide [r]'s size. *)

  val cut : t -> Ops.t -> lanes:int -> vectors:int -> unit
  (** [cut k r ~lanes ~vectors] runs the output axis [r] of [k], of a constant
      size, in blocks of [vectors] vectors of [lanes] lanes: a block is a loop
      of its vectors, the last block's followed by a vector of the lanes left
      over, which loads and stores after them. [k] must reduce nothing, [lanes]
      must not divide [r]'s size, and [vectors] must be [2] or more. No {!Opt.t}
      states it, so {!applied_opts} leaves it out. *)

  val upcast_max : int
  (** [upcast_max] is the most values an upcast of an axis that no reduction
      closes takes: {!apply_opt} refuses more. *)

  val unroll_max : int
  (** [unroll_max] is the most values an upcast of a reduce axis, an unroll,
      takes: {!apply_opt} refuses more. *)

  val apply_opt : t -> Opt.t -> (Ops.t list, string Lazy.t) result
  (** [apply_opt k opt] applies [opt] to [k], records it among [k]'s applied
      optimisations, and is [Ok] the axes it made: a split's [[r'; s]]
      ({!shift_to}), a pad's grown axis, a tensor core's three axes [N], [M] and
      [K], and [[]] for a swap.

      A group, a local split of a reduce axis whose reductions no reduce axis
      encloses, also splits by its amount, into the same new axis, an axis of
      each sibling: each other reduction no reduce axis encloses, whether or not
      it reads a grouped reduction or a grouped reduction reads it. The axis is
      the sibling's first weak reduce axis that can take threads, of trips known
      at launch ({!threadless}, {!Ops.known_at_launch}), that the amount divides
      and that only such reductions close, while the group's buffers fit in
      shared memory. The group's threads then share each sibling, which each
      thread would otherwise run whole. The group then splits, last, the first
      global or weak output axis of the split axis's size, of a known size, that
      no reduction reads and that can take threads ({!threadless}), as a norm's
      output along the row it reduces: its points read what each thread of the
      group combined. A reduction that reads another reads the other's final
      value: the reductions that combine the threads' partials run one after
      another, each after those it reads. The shared memory a group's buffers
      take is checked whenever a kernel holding a group splits an axis: a buffer
      holds a value for each thread and lane of the warp, local and upcast axes
      its reduction reads, but not of an unrolled axis its reduction closes,
      whose lanes it combines first.

      It is [Error] with the reason if [opt] does not apply, leaving [k] as it
      was. It does not apply when its axis is out of range, a split's target
      cannot come from its axis's role or its axis's trips are not known at
      launch ({!Ops.known_at_launch}), as [j < 4 (i + 1)]'s, its axis takes no
      lanes for an upcast or no threads for a local split
      ({!section-rewriting}), a split exceeds what the renderer allows
      ({!unroll_max} lanes of a reduce axis or {!upcast_max} of another, locals
      only with local indices, the workgroup's shared memory), a local split, a
      pad of a local axis or a tensor core makes a workgroup of more threads
      than {!Renderer.t.local_threads_max}, the product of its warp and local
      axes, each counted at its bound, a local split or a pad of a local axis
      makes a group add more than {!Chains.chain} threads' partials of a float
      sum, its own or a sibling's, into one running sum, a pad of a local axis
      grows the workgroup's shared memory past the renderer's, an upcast of an
      axis a range's bound reads ({!read_by_bounds}) or an opaque operation
      reads ({!read_by_opaque}), a local split of an axis an opaque operation
      does not read ({!unread_by_opaque}), a local split of a reduce axis where
      a range's bound reads an axis or whose reduction runs inside an unrolled
      reduce axis, a pad's axis is not of a constant size, would more than
      quadruple, or holds an effect a guard cannot make a no-op: a call or a
      store not through an {!Op.Index}; or no tensor core fits, as none does a
      kernel where a range's bound reads an axis, one with an opaque operation,
      one whose reduction runs inside a loop a back edge repeats, or one whose K
      axis several reductions close. Raises [Invalid_argument] if the shared
      memory a split needs depends on a symbolic size and cannot be decided. *)

  val get_optimized_ast : ?name_override:string -> t -> Ops.t
  (** [get_optimized_ast ~name_override k] is [k]'s kernel with its argument
      listing the applied optimisations and marking it optimised ([optimized]).
      It is named [name_override], or else ["r"] for a kernel that reduces and
      ["E"] otherwise, followed by the sizes of its hardware indices and axes,
      each after an underscore. The name holds no colour. *)
end

(** {1:opts Optimising} *)

val split_targets : Opt.target -> Ops.Axis_type.t list
(** [split_targets target] is the roles of the axes a split can move to
    [target]: global, local and weak axes to {!Opt.Upcast}, global and weak axes
    to {!Opt.Local}, and global axes to {!Opt.Global}. *)

val fixes_threads : Ops.t -> bool
(** [fixes_threads u] is [true] iff the node [u] is made for the threads and
    lanes its builder chose: shared memory ({!Dtype.Local}), a barrier, a matrix
    multiply-accumulate, or a call of code in the target's language. Register
    storage ({!Dtype.Reg}) is each thread's own at any split. *)

val threads_fixed : Ops.t -> bool
(** [threads_fixed ast] is [true] iff the builder of the kernel [ast], or of a
    body it calls, fixed its threads: one of its nodes does ({!fixes_threads}).
*)

val in_backedges : Ops.t list -> Ops.t list
(** [in_backedges slice] is the ranges inside a loop a back edge repeats
    ({!Op.Backedge}): those an operation of [slice] running in the loop ends.
    They take no threads ({!Scheduler.threadless}), and the host runs none of
    them over several cores. *)

val misses : Ops.t -> Ops.t -> bool
(** [misses r e] is [true] iff the effect [e] does not depend on the range [r]:
    [r] is none of the ranges ({!Ops.val-ranges}) of [e]'s index, its validity
    included, if [e] is a store, or of [e]'s sources, but a call's body, if [e]
    is a call ({!Ops.call}). Such an effect runs once for all of [r]'s steps. *)

val apply_opts :
  ?beam:(Scheduler.t -> Scheduler.t) ->
  hand_coded:(Scheduler.t -> Scheduler.t) ->
  Ops.t ->
  Renderer.t ->
  Ops.t
(** [apply_opts ~beam ~hand_coded ast ren] is the kernel [ast] optimised for
    [ren] ({!Scheduler.get_optimized_ast}), named by its argument unless that is
    ["test"]. After making weak output axes global
    ({!Scheduler.convert_weak_to_global}), it applies the optimisations that
    [ast]'s argument asks for, or else searches with [beam] if given, or else,
    unless the setting {!Setting.noopt} is set, [ast] already had optimisations
    applied, or it stages values in shared memory ({!Op.Stage}), applies
    [hand_coded]. A kernel one of whose loops, or of the loops of a body it
    calls, has a bound that reads memory ({!Ops.bound_loads}) is not searched:
    its time depends on what memory holds, which a search's samples do not, so
    it takes [hand_coded] as without [beam]. A kernel whose builder fixed its
    threads ({!threads_fixed}) is neither searched nor given [hand_coded], since
    splitting its axes would change the threads and lanes its nodes are made
    for; the optimisations it asks for still apply. A kernel marked a row kernel
    ({!Ops.kernel_info}'s [row]) that asks for none takes [hand_coded] in every
    case, [beam] given or not: its rows are computed where they are read for
    that layout, which a search would not keep. A kernel [ast] already optimised
    ([optimized]) is returned as it is.

    Each role an axis takes keeps every effect, a store, a call or code in the
    target's language, running once for each step of the ranges it depends on
    ({!misses}). Lanes run an effect that depends on their axis once for each
    group of lanes: a call or code takes one value for each source, so an axis
    one reads takes no lanes ({!Scheduler.read_by_opaque}). Threads run every
    effect in each thread: a store to global memory that misses a thread axis
    runs where that axis is [0] ({!Gpudims.group_gpudims}), and an axis that a
    call or code misses takes no threads ({!Scheduler.unread_by_opaque}). A pad
    makes the steps it adds no-ops: a store and a loop's back edge that run
    along its axis are guarded, and a call or code cannot be, so an axis one
    runs along takes no pad. The blocks of a host program each run every effect,
    so a loop splits into blocks ({!Ops.type-split}) only when no store to
    memory, call or code misses it.

    Before any optimisation, it refuses a kernel whose store breaks a weak
    range's promise visibly ({!Ops.Axis_type.Weak}): a store to global or shared
    memory that names fewer cells than it has points along one of its weak
    ranges, or along all of them together, where neither its validity nor its
    gate reads them, as [C[r // 8] += 1] over a weak [r < 16] or [C[r + s] += 1]
    over weak [r] and [s]. An offset's cells are counted as the multiples of the
    greatest common divisor of the constant factors of its terms that read the
    ranges, between those terms' least and greatest sums, over every value of
    the kernel's variables. Only a range whose bound is a constant or a variable
    is counted, its points at the bound's greatest value; a store inside a range
    of no trip is not counted, and a kernel already optimised is not checked.

    Raises [Invalid_argument] if a store breaks a weak range's promise visibly,
    naming the store and the ranges, or if an optimisation asked for does not
    apply, with the reason {!Scheduler.apply_opt} gives. *)
