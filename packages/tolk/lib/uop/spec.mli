(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Specifications: the nodes each stage of compilation may hold.

    A specification is a matcher from nodes to verdicts. A node passes when the
    first rule that decides it gives [true]: a rule decides with [Some b] and
    declines with [None], and a node that no rule decides fails. A specification
    judges one node at a time, from its operation, type, argument and sources;
    {!type_verify} judges a graph.

    {!shared} holds at every stage. {!tensor} and {!program} add the operations
    of tensor graphs and of programs. {!full} accepts the nodes of every stage
    and of the forms passes produce in between. {!kernel_graph} judges the graph
    of kernel calls that scheduling produces. *)

type t = (unit, bool) Ops.Pattern_matcher.t
(** The type for specifications. *)

(** {1:specs Specifications}

    {!tensor} and {!program} include {!shared}'s rules, so these hold in all
    three.

    A weak type ({!Dtype.weaks}) matches any type of its kind ({!Dtype.weak}),
    and {!Ops.invalid} any type.

    When {!Setting.check_oob} holds, a load or store through an index into
    storage must be proved in bounds: the bounds of the index ({!Ops.vmin},
    {!Ops.vmax}) must lie within the storage's {!Shape.max_numel}. A load or
    store through a shrink of a start and a size must be proved within the
    storage the same way: the start's least value at least [0], and its greatest
    value and the size's together at most the storage's {!Shape.max_numel}. This
    proves a shrink of one axis. A shrink of several axes is checked with the
    least and greatest of its starts and sizes over all axes, which does not
    prove its run within the storage. An access they do not prove fails,
    whatever its gate, and its bounds, its index or start, and the gate are
    printed on standard output, saying that the bound cannot be proven without a
    solver. An access through an index of more than one integer, or at
    {!Ops.invalid}, is not checked: the first is checked once lowered to one
    index, and the second touches no memory. *)

val shared : t
(** [shared] accepts the operations of every stage:
    - sinks, no-ops, constants, and stacks of values of one shape and of the
      stack's type;
    - arithmetic whose operands have its type: a {!Op.Where}'s condition is
      boolean and comparisons compare operands of one type; a shift's count may
      also be [uint32]; bitwise operations take no floats, and divisions and
      remainders only integers;
    - casts, ranges, indexes with integer indexes, ends of ranges, each listed
      once, and loop back-edges on a scalar boolean condition;
    - parameters, local and register buffers, each stating no bounds but those
      its type holds, binaries, groups of effects ({!Ops.group}), orderings of
      storage and of scalars after effects, native code ({!Op.Native}) of at
      most one source, calls of opaque bodies whose arguments start where their
      parameters assume ({!Shape.storage_phase}), and barriers;
    - loads and stores through an index or a shrink, a gated load's alternative
      being of the load's type and a store's value of its target's type, and
      stores into storage;
    - matrix multiply-accumulates. *)

val tensor : t
(** [tensor] is {!shared} with the operations of tensor graphs: float-only unary
    math; global buffers with a size and a device, and storage declared without
    a buffer ({!Op.Alloc}); storage and variables from outside a function
    ({!Op.Extern}), no value bound to them; variables without a device;
    unlowered {!Op.Special}s; movement, the shape of a reshape or an expand
    being integers; reductions over ranges, each listed once; copies to a device
    other than a disk; {!Op.Stage}; programs as compilation fills them in: a
    sink, then its linear form, its source and its binary; and calls of opaque
    bodies wherever their arguments start, since scheduling decides what each
    becomes. *)

val program : t
(** [program] is {!shared} as programs restrict it: every width is stated, so a
    constant appears only under the cast that types it and nothing else is weak;
    there is no movement but a shrink of storage by a constant length, no global
    buffer, no parameter that names a device, since a program runs on the
    devices of its call's arguments, no storage of booleans, which hold any byte
    and are stored as [uint8]s, and no {!Ops.invalid}. Its local and register
    storage is a {!Op.Buffer}. It adds conditionals ({!Op.If}, {!Op.Endif}) and
    lowered, [int32] {!Op.Special}s. *)

val full : t
(** [full] is the rules of the forms between stages (ends of loops over any
    integers, any ordering, any load or store) and of the markers of a gradient
    ({!Op.Detach}, {!Op.Contiguous_backward}), then {!tensor}'s and {!program}'s
    rules, in that order. *)

val kernel_graph : t
(** [kernel_graph] accepts the graph of kernel calls: a sink of calls of opaque
    bodies over storage and parameters, with the constants, stacks, casts and
    bitcasts that make their arguments, and orderings of storage. A call may run
    in a loop, an {!Op.End} of {!Ops.Axis_type.Loop} ranges around it, and read
    views of storage ({!Op.Shrink}) that move with those ranges. The ranges'
    bounds and the views' bounds are constants, loop ranges, and weak integer
    sums and products of them. A call's arguments start where its parameters
    assume, as {!shared}'s calls do, but for storage it reads and also writes
    through another ({!Shape.reads_storage_written}): scheduling copies it to
    where the parameter starts. *)

(** {1:verify Verifying} *)

val type_verify : calls:Ops.calls -> t -> Ops.t -> unit
(** [type_verify ~calls spec u] checks every node of [u]'s graph against [spec],
    sources first ({!Ops.toposort}[ ~calls u]). When {!Setting.debug} is 3 or
    more, a failure first prints [u]'s graph, its calls' bodies included, on
    standard output ({!Uir.render}).

    Raises [Invalid_argument] on the first node that fails, naming its position
    in that order, its operation, type and number of sources, each source's
    operation, type and argument, and its own argument. The printed graph has no
    line for a constant and numbers the bodies' nodes too, so the node is found
    in it by what the message names beside the position. *)

val verify_starts : Ops.t list -> unit
(** [verify_starts calls] checks that each storage argument of each of [calls],
    calls of kernels, starts where its parameter assumes, as {!shared}'s calls
    do. It walks a kernel that several call once.

    Raises [Invalid_argument] on the first that does not, naming the kernel, the
    argument and both starts. *)
