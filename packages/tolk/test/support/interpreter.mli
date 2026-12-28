(** Values of scalar graphs, and what kernels write.

    A scalar graph is a node over constants, scalar parameters and leaves of
    index arithmetic (variables, ranges and hardware indices), built with the
    arithmetic operations, casts and bit reinterpretations, reductions over
    ranges, and reads of storage. Its value is computed node by node, each
    operation rounding its result to its type ({!Tolk.Ops.exec_alu}), so that it
    is the value compiled code computes, rounding included.

    A reduction ({!Tolk.Op.Reduce}) of a kernel is its operation folded, from
    its identity ({!Tolk.Ops.identity_element}), over the value of its first
    source at each value of the ranges it reduces over: each range counts from
    [0] below its end, evaluated where the ranges before it are bound, and the
    last range varies fastest. An index ({!Tolk.Op.Index}) of storage by one
    integer reads that element of the storage, and a load ({!Tolk.Op.Load}) is
    the value of what it loads. A gated load [Load (index, alternative, gate)]
    is the value of what it loads where [gate] holds, and [alternative]
    elsewhere, where [index] is not read. A vector of storage is a
    {!Tolk.Op.Shrink} of the storage, an offset and a length: an index by [k] of
    a load of the vector reads the element [k] past the offset, which is its
    lane [k]. An index by [k] of a stack ({!Tolk.Op.Stack}) is its lane [k], and
    of an elementwise operation, a cast or a bit reinterpretation of stacks,
    that operation of their lanes [k].

    The value of an index where its gate fails ({!Tolk.Shape.valid}) is
    [`Invalid], which poisons what computes with it: an operation of an
    [`Invalid] operand, a reduction of an [`Invalid] value, and a selection by
    an [`Invalid] condition, is [`Invalid]. A selection picks its branch,
    [`Invalid] included. A read of storage at an [`Invalid] index, or a lane of
    a vector load at an [`Invalid] offset, is zero of its type, as compiled code
    gates the read.

    A kernel is denoted by the set of its writes ({!writes}): which element of
    which storage takes which value. It has no memory state and no order: a
    rewrite of its loops keeps the kernel iff it keeps that set, and storage
    read after other nodes ({!Tolk.Op.After}) is that storage. *)

open Tolk

val name : Ops.t -> string option
(** [name u] is the name that binds [u] in {!eval}: a variable's name, a
    hardware index's name, and [r] and the identity of a range
    ({!Tolk.Ops.range_str}), as [r0] or [r1_2]. It is [None] for any other node.
*)

val eval :
  ?vars:(string * Dtype.value) list ->
  ?params:(int * Dtype.value) list ->
  ?buffers:(int * Dtype.value array) list ->
  Ops.t ->
  Dtype.const
(** [eval ~vars ~params ~buffers u] is the value of [u], each variable, range
    and hardware index replaced by the value that [vars] binds to its {!name}, a
    variable [vars] does not bind by the value it is bound to, each other scalar
    parameter of slot [s] by the value that [params] gives [s], and the element
    [i] of storage of slot [s] by the element [i] of the array that [buffers]
    gives [s] (all default [[]]). A reduction binds the ranges it reduces over,
    whatever [vars] binds them to. A weak integer operand of an operation on a
    committed integer type takes that type and wraps, as compiled code commits
    it; the count of a {!Tolk.Op.Shl} or {!Tolk.Op.Shr} and the exponent of a
    {!Tolk.Op.Pow} are numbers and read at no width. A cast converts as
    {!Dtype.const} then wraps to the target type ({!Dtype.truncate}), and a cast
    to its operand's own type is the operand; a bit reinterpretation is
    {!Dtype.bitcast}. A selection of committed operands is the operand it
    selects, bits included. A NaN that a cast gives a float type keeps its sign,
    and its payload as far as {!Dtype.truncate} keeps it, as compiled code
    converts it. An operation's value, a NaN included, is the one
    {!Tolk.Ops.exec_alu} gives. A multiply-add ({!Tolk.Op.Mulacc}) of floats
    rounds once to its type, and a negation or a selection keeps a NaN's bits, a
    signalling NaN's included. Both branches of a selection are evaluated.

    Raises [Invalid_argument] if [u] reads an unbound variable, a range or a
    hardware index that [vars] does not bind, a parameter that [params] does not
    give, storage that [buffers] does not give or outside its array, a lane
    outside its vector or stack, or holds an operation other than a constant, a
    scalar leaf, an arithmetic operation, a cast, a bit reinterpretation, a
    reduction over ranges, an index of storage, of a vector load, or of stacks
    by one integer, or a load, or an operation {!Tolk.Ops.exec_alu} refuses, as
    a shift by a negative count. *)

val eval_over :
  buffers:(int * Dtype.value array) list ->
  Ops.t list ->
  Ops.t ->
  Dtype.const list
(** [eval_over ~buffers ranges u] gives the values of [u] as in {!eval} at every
    binding of [ranges], including ranges [u] ignores. Ranges count as in a
    reduction, the last varying fastest. An empty range gives no values and no
    ranges give one value.

    Raises [Invalid_argument] as {!eval} does, or if a node reached in [ranges]
    is not a range with an integer end. *)

val overflows :
  ?vars:(string * Dtype.value) list ->
  ?params:(int * Dtype.value) list ->
  ?buffers:(int * Dtype.value array) list ->
  Ops.t ->
  bool
(** [overflows ~vars ~params ~buffers u] is [true] iff an arithmetic operation,
    a cast, a step of a reduction or the commitment of a weak integer operand in
    [u], its leaves, parameters and storage bound as {!eval} binds them, gives a
    committed integer type a value outside that type, which {!eval} then wraps,
    or casts a NaN or an infinity to such a type, which has no value there, as
    for a float past the type: "If the value of the integral part cannot be
    represented by the integer type, the behavior is undefined" (C11 6.3.1.4p1).
    A left shift by a count of its type's width or more does not overflow, since
    its value, [0] ({!Tolk.Ops.exec_alu}), is defined. Where it is [false],
    {!eval} computes what exact integer arithmetic does, except that a left
    shift by its type's width or more is [0].

    Raises [Invalid_argument] as {!eval} does. *)

(** {1:kernels Kernels} *)

val writes :
  ?vars:(string * Dtype.value) list ->
  ?params:(int * Dtype.value) list ->
  ?buffers:(int * Dtype.value array) list ->
  Ops.t ->
  (int * int * Dtype.value) list
(** [writes ~vars ~params ~buffers u] is the set of writes of the stores
    ({!Tolk.Op.Store}) under [u], each [(slot, i, v)]: element [i] of the
    storage of slot [slot] takes the value [v]. The list is sorted by slot, then
    index, then value ({!Dtype.Value.compare}), [-0.] before [0.], and holds
    each write once. [-0.] and [0.] are different writes; every NaN is one
    value, since the bits of a NaN an operation computes depend on the host.

    A store [Store (Index (storage, index), value)], or
    [Store (Index (storage, index), value, gate)], writes once for each binding
    of the ranges it runs inside ({!Tolk.Ops.val-ranges}): the ranges are taken
    in the order of the store's {!Tolk.Ops.toposort}, each counting from [0]
    below its end, evaluated where the ranges before it are bound, and are bound
    on top of [vars], each apart from any other of its {!name}. At a binding,
    [index], [value] and [gate] are evaluated as {!eval} evaluates them, and the
    store writes [(slot, index, value)] where [index] is an integer, [value] is
    not [`Invalid] and [gate] is [true]; an [`Invalid] index or value, or a gate
    that fails, writes nothing. Ranges a store does not run inside, such as
    those only an {!Tolk.Op.End} lists, add no binding.

    A store through a vector of [n] elements stores a {!Tolk.Op.Stack} of [n]
    lanes, and writes its lane [k] at the element [k] past the offset, each lane
    where it is not [`Invalid]; an [`Invalid] offset writes nothing.

    Raises [Invalid_argument] as {!eval} does, or if a store's destination is
    neither an index of storage by one integer nor a vector of storage, it
    stores through a vector a value that is not a stack of the vector's length,
    or it writes a value outside the bounds that its storage states
    ({!Tolk.Ops.type-param_arg}). *)

val run :
  buffers:(int * Dtype.value array) list ->
  Ops.t ->
  (int * Dtype.value array) list
(** [run ~buffers u] is what [buffers] hold once the effects under [u] have run
    in order, unlike the set {!writes} gives: the effects of a sink or a group
    each in turn, and the trips of an {!Tolk.Op.End}'s ranges in theirs, the
    range greatest by {!Tolk.Ops.compare_range_arg} innermost. A trip reads what
    the trips before it wrote where what it reads names the loop's range
    ({!Tolk.Ops.val-ranges}). A read that names no range of a loop runs before
    the loop, once, as a program's does, unless an {!Tolk.Op.After} orders it.
    Lanes ({!Tolk.Ops.Axis_type.Upcast}) are one trip: each store reads for all
    of them, then writes them. What a store waits for ({!Tolk.Op.After}) runs
    before it, once.

    Raises [Invalid_argument] as {!writes} does, or if [u] holds an effect other
    than those or a loop whose end reads storage or a range. *)
