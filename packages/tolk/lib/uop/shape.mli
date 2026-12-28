(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Shapes, simplification and the nodes built on shapes.

    Shapes ({!shape}), the movements that change them and {!simplify}, which
    call each other: a symbolic size is compared, bounded and computed by
    simplifying the node that holds it, and the rules of simplification
    ({!val-symbolic}) fold constants into the shapes of the nodes they replace
    and shorten chains of movements. Divisibility and the evaluation of symbolic
    integers are here too, since the rules read them.

    Storage, variables and calls read shapes, so they are here too: storage of a
    shape ({!param}, {!alloc}, {!placeholder}), variables bound to values
    ({!bind}), what a call's body writes ({!written_params}) and the launch
    information of a program ({!program_info_of_sink}).

    {b Errors.} A broken precondition raises [Invalid_argument]. *)

(** {1:shapes Shapes} *)

val shape_opt : Ops.t -> Ops.sint list option
(** [shape_opt u] is [u]'s shape, or [None] for nodes that have none, such as
    effects, program structure and {!Op.Noop}. Movements check their argument
    against their source's shape, and accept a reshape whose element counts are
    symbolic unless simplification shows them different; broadcastable
    operations broadcast their sources' shapes ({!Ops.broadcast_shape}).
    {!Op.Stack} prepends its number of sources to theirs; {!Op.Index} has its
    indices' shape, then its first source's axes past the indices; {!Op.Bitcast}
    scales its last axis by the ratio of the item sizes; {!Op.Reduce} drops its
    first [num_axes] axes; {!Op.Stage} puts its ranges' sizes in front;
    {!Op.Call} has its body's shape; {!Op.Native} has its first source's, or is
    a scalar without sources; {!Op.Binary} is a vector of its bytes; {!Op.Wmma}
    has the broadcast of its sources' shapes without their last axes, then its
    accumulator's last axis; {!Op.Load}, {!Op.Store}, {!Op.End}, {!Op.After},
    {!Op.Copy}, {!Op.Detach} and {!Op.Contiguous_backward} keep their first
    source's. What an {!Op.After} waits for is not read: it may hold nodes that
    [shape_opt] raises for. Its stack use does not grow with the graph's depth.

    Raises [Invalid_argument] if a movement does not fit its source's shape, if
    a bitcast's ratio does not divide its last axis, if a bitcast changes a
    scalar's item size, if a reduction has more axes than its source, or if
    sources cannot be broadcast. *)

val shape : Ops.t -> Ops.sint list
(** [shape u] is [u]'s shape.

    Raises [Invalid_argument] if [u] has none. *)

val ndim : Ops.t -> int
(** [ndim u] is the length of [u]'s shape. *)

val numel : Ops.t -> Ops.sint
(** [numel u] is the product of [u]'s shape. *)

val max_shape : Ops.t -> int list
(** [max_shape u] is [u]'s shape with each symbolic size replaced by its
    greatest value ({!Ops.to_max_shape}). *)

val all_known : Ops.sint list -> bool
(** [all_known sizes] is [true] iff none of [sizes] is symbolic. *)

val pp_shape : Format.formatter -> Ops.sint list -> unit
(** [pp_shape] formats a shape as Python prints a tuple. *)

val max_numel : Ops.t -> int
(** [max_numel u] is the product of [max_shape u]. *)

val broadcast_axes : Ops.sint list -> Ops.sint list -> int list
(** [broadcast_axes src out] is the axes of [out] that broadcasting [src] to
    [out] adds or expands.

    Raises [Invalid_argument] if [src] has more axes than [out]. *)

(** {1:resolve Resolving} *)

val resolve : ?default:bool -> Ops.t -> bool
(** [resolve ~default u] is the value of the boolean node [u] if its
    simplification ({!simplify}) has one possible value, and [default] (default
    [true]) otherwise.

    Raises [Invalid_argument] if [u] is not boolean. *)

val simplify : ?rules:(unit, Ops.t) Ops.Pattern_matcher.t -> Ops.t -> Ops.t
(** [simplify ~rules u] is the expression [u] rewritten with [rules] (default
    {!val-symbolic}) to a fixed point, its ranges left whole, their bounds
    included, since others read them. A pass over a whole graph rewrites with
    {!val-symbolic} itself, since every reader changes with it. A range of the
    constant bound 1 is 0. [rules] must build no range from one in [u].

    A constant is itself, and so is a sink of constants and stacks of constants,
    which the rules leave as they are. *)

val ssimplify : Ops.t -> Ops.sint
(** [ssimplify u] is [simplify u] as an [Int] if it is an integer constant, a
    [Sym] otherwise. *)

val unwrapped : ?dtype:Dtype.t -> Ops.t -> Ops.t
(** [unwrapped ~dtype u] is [u] cast to [dtype], by default {!Dtype.Weak_int},
    if [u] is of an integer type of 8 or 16 bits, and [u] otherwise. An offset
    of such a type may lie in an axis its type does not count to the end of, and
    wraps beside a constant: [3 + 254] is [1] in 8 bits. One of 32 bits counts
    every axis of less than 2{^ 31} elements. *)

val smax : Ops.sint list -> Ops.sint
(** [smax ss] is the greatest of [ss], a {!Op.Max} node if some are symbolic,
    simplified.

    Raises [Invalid_argument] if [ss] is empty. *)

val smin : Ops.sint list -> Ops.sint
(** [smin ss] is the least of [ss], as {!smax}. *)

val to_bool : Ops.t -> bool
(** [to_bool u] is the value of the boolean node [u].

    Raises [Invalid_argument] if [u] is not boolean or its simplification has
    more than one possible value. *)

val to_z : Ops.t -> Bigint.t
(** [to_z u] is the value of the integer node [u], as {!to_bool}. *)

(** Symbolic integers.

    Arithmetic computes on integers, and builds nodes as soon as an operand is
    symbolic. It is exact: a result that does not fit an [int] raises
    [Invalid_argument], and a quotient or remainder of integers by [0] raises
    [Division_by_zero]. A divisor [0] with a symbolic operand builds the node,
    as any divisor does. A symbolic operand computes {!unwrapped}. *)
module Sint : sig
  type node := Ops.t
  type t = Ops.sint

  val ( + ) : t -> t -> t
  val ( - ) : t -> t -> t
  val ( * ) : t -> t -> t

  val ( // ) : t -> t -> t
  (** Division rounding towards negative infinity. *)

  val ( % ) : t -> t -> t
  (** The remainder of [//], with the sign of the divisor. *)

  val prod : t list -> t
  (** [prod ss] is the product of [ss], [Int 1] if empty. *)

  (** The type for conditions on symbolic integers: known, or a boolean node. *)
  type cond = Known of bool | Cond of node

  val ( < ) : t -> t -> cond
  val ( <= ) : t -> t -> cond
  val ( > ) : t -> t -> cond
  val ( >= ) : t -> t -> cond
  val ( <> ) : t -> t -> cond

  val resolve : ?default:bool -> cond -> bool
  (** [resolve ~default c] is [c]'s value if known, and {!Shape.val-resolve}'s
      otherwise. *)

  val truth : cond -> bool
  (** [truth c] is [c]'s value if known, and {!Shape.to_bool}'s otherwise. *)

  val equal : t -> t -> bool
  (** [equal s0 s1] is [true] iff both are the same integer or the same node. It
      does not decide whether two nodes have the same value. *)

  val pp : Format.formatter -> t -> unit
  (** [pp] formats an integer in decimal, and a node as {!Ops.pp} does. *)
end

(** {1:eval Evaluating} *)

val sym_infer : Ops.sint -> (string * int) list -> int
(** [sym_infer s vars] is the value of [s] with each variable named in [vars]
    bound to its value. Each node's value is the one a kernel holds in its type:
    an integer of a committed width wraps at it, as [x + 1] in {!Dtype.Int32}
    does at [x = 2{^31} - 1], while a {!Dtype.Weak_int} is exact and a float is
    a double; divisions round as their operations say. [s] is simplified first,
    which keeps its value wherever no divisor is [0] ({!section-rules}): a
    division by a divisor that is [0] at [vars] has no promised value, and may
    raise [Division_by_zero].

    Raises [Invalid_argument] if [s] reads a variable [vars] lacks, if it
    bitcasts to a boolean a byte neither [0] nor [1], whose bits no boolean
    value holds, or if its value does not fit an [int], as a {!Dtype.Uint64}
    past [max_int] or a {!Dtype.Weak_int} may not. *)

val sym_compile : Ops.sint -> (Ops.t -> 'env -> int) -> 'env -> int
(** [sym_compile s var] is the function computing [s] in an environment, each
    variable [v] of [s] read by [var v]: [sym_compile s var env] is
    [sym_infer s vars] for [vars] binding each variable [v] to [var v env]. [s]
    is simplified once, and integer arithmetic that fits an [int] is computed on
    [int]s, so that a call costs a few operations: a value that a schedule
    computes on each run, such as the offset of a view that moves with a range.

    The function raises as {!sym_infer} does, and as [var] does. *)

val sym_compile_z : Ops.sint -> (Ops.t -> 'env -> int) -> 'env -> Bigint.t
(** [sym_compile_z s var] is {!sym_compile}'s function for a count, such as a
    kernel's estimated operations over a loop bounded by a value loaded from
    memory ({!Ops.type-estimates}): [sym_compile_z s var env] is the value of
    [s] with every integer exact, whatever its type, an integer whether or not
    it fits an [int], and each bitcast reading the bits that its operand's type
    holds of the operand. A count is in the kernel's types but is not one of its
    values, and may pass their width. It costs what {!sym_compile} does where
    values fit an [int].

    The function raises as {!sym_compile}'s does, but never for a value past an
    [int]. *)

(** {1:syntax Construction} *)

val consts : ?dtype:Dtype.t -> Dtype.const list -> Ops.t
(** [consts ~dtype cs] is the {!stack} of [const ~dtype c] for each [c] of [cs].
    [dtype] defaults to the committed type of the literals [cs]
    ({!Dtype.of_consts}). *)

val const_like : ?dtype:Dtype.t -> Ops.t -> Dtype.const -> Ops.t
(** [const_like ~dtype u c] is the constant [c] of type [dtype] (default [u]'s),
    expanded to [u]'s shape. *)

val vconst_like : Ops.t -> Dtype.const -> Ops.t
(** [vconst_like u c] is the constant [c] of [u]'s type repeated [max_numel u]
    times. *)

val stack : ?axis:int -> Ops.t list -> Ops.t
(** [stack ~axis us] is the {!Op.Stack} of [us], each converted to their common
    type ({!Ops.ccast}) except [`Invalid] constants, with the new axis moved to
    [axis] (default [0]).

    Raises [Invalid_argument] if [us] is empty or its nodes differ in shape. *)

val rop : Ops.t -> Op.t -> int list -> Ops.t
(** [rop u op axes] reduces the axes [axes] of [u] with [op]: axes of size [1]
    are reshaped away, and the others are permuted to the front and reduced by
    one {!Op.Reduce}.

    Raises [Invalid_argument] if an axis is given twice. *)

val valid : Ops.t -> Ops.t -> Ops.t
(** [valid u cond] is [u] where [cond] holds and [`Invalid] elsewhere. *)

(** {1:movement Movement}

    Each movement node is built by {!mop}: one that changes nothing is its
    source. *)

val marg : Ops.t -> Ops.movement
(** [marg u] is the argument of the movement [u].

    Raises [Invalid_argument] if [u] is not a movement. *)

val as_shape : Ops.t -> Ops.sint list
(** [as_shape u] is the shape the node [u] denotes: its constant, its stack's
    sources, or [u] itself, each simplified ({!ssimplify}).

    Raises [Invalid_argument] if a constant it reads is neither a boolean nor an
    integer that fits an [int]. *)

val mop : Ops.t -> Ops.movement -> Ops.t
(** [mop u m] applies the movement [m] to [u] as one node, its shape arguments
    stored as simplified sources. A movement that changes nothing is [u]: the
    identity permutation, a reshape or expand to [u]'s shape, a pad or shrink
    that keeps [u]'s shape at offsets that simplify to [0], and an empty pad or
    shrink of a scalar. An offset that stays symbolic, as one ordered after
    effects, keeps its movement and the effects.

    Raises [Invalid_argument] on an empty pad or shrink of a node that is not a
    scalar, or where {!shape_opt} does. *)

val reshape : Ops.t -> Ops.sint list -> Ops.t
(** [reshape u shape] is [u] with shape [shape]; a size of [-1] is inferred.

    Raises [Invalid_argument] if the element counts differ or [-1] appears
    twice. *)

val expand : Ops.t -> Ops.sint list -> Ops.t
(** [expand u shape] broadcasts [u] to [shape]; a size of [-1] keeps [u]'s. *)

val in_shape_of : Ops.t -> Ops.t -> Ops.t
(** [in_shape_of w u] is [u], the value a rewrite gives [w], in the shape of
    [w]: [u] itself where their shapes are equal, and [u] expanded to [w]'s
    elsewhere. Before the operands of an operation are broadcast, one may have
    lanes that the value it gives lacks, as [x land false] of a vector [x] is a
    scalar [false]. *)

val permute : Ops.t -> int list -> Ops.t
(** [permute u order] is [u] with its axes in [order]; negative axes count from
    the end.

    Raises [Invalid_argument] if [order] is not a permutation. *)

val flip : Ops.t -> int list -> Ops.t
(** [flip u axes] reverses [axes] of [u], negative axes counting from the end.

    It is [u] for no axes.

    Raises [Invalid_argument] if an axis is out of range or given twice, or if
    [u] is a scalar and [axes] is not empty. *)

val shrink : Ops.t -> (Ops.sint * Ops.sint) option list -> Ops.t
(** [shrink u bounds] keeps, on each axis, the elements from its start to its
    end, excluded; [None] keeps the axis whole.

    Raises [Invalid_argument] if [bounds] does not have one entry per axis of
    [u]. *)

val shrink_to : Ops.t -> Ops.sint option list -> Ops.t
(** [shrink_to u shape] keeps the first elements of each axis.

    Raises [Invalid_argument] if [shape] does not have one entry per axis of
    [u]. *)

val pad :
  ?value:Dtype.const -> Ops.t -> (Ops.sint * Ops.sint) option list -> Ops.t
(** [pad ~value u padding] adds, on each axis, the given numbers of elements of
    [value] (default [0]) before and after it; a negative number removes
    elements.

    Raises [Invalid_argument] if [padding] does not have one entry per axis of
    [u]. *)

val pad_to : ?value:Dtype.const -> Ops.t -> Ops.sint option list -> Ops.t
(** [pad_to ~value u shape] pads the end of each axis to [shape], or is [u],
    whatever [value], if [shape] is [u]'s.

    Raises [Invalid_argument] if [shape] does not have one entry per axis of
    [u]. *)

val flatten : ?start:int -> ?stop:int -> Ops.t -> Ops.t
(** [flatten ~start ~stop u] merges the axes from [start] (default [0]) to
    [stop] (default [-1]), included.

    Raises [Invalid_argument] if [start] or [stop] is out of range. *)

val unflatten : Ops.t -> int -> Ops.sint list -> Ops.t
(** [unflatten u axis sizes] splits [axis] into [sizes]. *)

val squeeze : ?axis:int -> Ops.t -> Ops.t
(** [squeeze ~axis u] removes [axis] if its size is [1], or every axis of size
    [1].

    Raises [Invalid_argument] if [axis] is out of range. *)

val unsqueeze : Ops.t -> int -> Ops.t
(** [unsqueeze u axis] is [u] with an axis of size [1] inserted at [axis], which
    counts from the end of the new shape when negative.

    Raises [Invalid_argument] if [axis] is out of range. *)

val transpose : Ops.t -> int -> int -> Ops.t
(** [transpose u a b] exchanges the axes [a] and [b] of [u].

    Raises [Invalid_argument] if an axis is out of range. *)

val split : ?axis:int -> Ops.t -> int list -> Ops.t list
(** [split ~axis u sizes] is the consecutive slices of [u] along [axis] (default
    [0]) of [sizes] elements.

    Raises [Invalid_argument] if [axis] is out of range or of symbolic size, or
    if [sizes] does not sum to its size. *)

val repeat : Ops.t -> int list -> Ops.t
(** [repeat u repeats] tiles [u] [repeats] times along each axis, the axes
    aligned to the right: a [repeats] longer than [u]'s shape adds leading axes.

    Raises [Invalid_argument] if a repeat is negative, or if a movement does. *)

val pool : ?stride:int list -> ?dilation:int list -> Ops.t -> int list -> Ops.t
(** [pool ~stride ~dilation u kernel] is the windows of [kernel] over the last
    axes of [u], each [stride] apart (default [1]) and [dilation] between its
    elements (default [1]): [u]'s leading axes, then the number of windows along
    each pooled axis, then the kernel's axes. Only movements build it: [u] is
    repeated and read back in rows one element longer, so that windows overlap
    without padding.

    Raises [Invalid_argument] if [u] has fewer axes than [kernel], if [stride]
    or [dilation] do not have one entry per kernel axis or have one below [1],
    or if a dilated kernel is longer than its axis. *)

val cat : ?axis:int -> Ops.t -> Ops.t list -> Ops.t
(** [cat ~axis u rest] concatenates [u :: rest] along [axis] (default [0]).

    Raises [Invalid_argument] if the nodes' shapes differ off [axis]. *)

val cumalu : Ops.t -> int -> Op.t -> Ops.t
(** [cumalu u axis op] is the inclusive running [op] ({!Op.Add}, {!Op.Mul} or
    {!Op.Max}) of [u] along [axis], at [u]'s type: each element reduces the
    window of the elements up to it. Past 16 elements it runs within chunks of
    16 from the axis's first element, then along the chunks' last elements the
    same way, and combines each chunk with the result before it: an axis of [n]
    elements takes [O(n)] operations in about [log₁₆ n] stages. An element's
    operations and their order depend on its index alone, but for operations
    with [op]'s identity: the running [op] of a prefix of the axis is the prefix
    of its running [op], bit for bit, but for a zero sum's sign, a NaN's payload
    and a float maximum's result at a NaN, which {!Op.Max} gives in its
    operands' order. It is [u] if an axis of [u] is empty.

    Raises [Invalid_argument] if [axis] has a symbolic size. *)

val arange : ?start:int -> ?step:int -> ?dtype:Dtype.t -> int -> Ops.t
(** [arange ~start ~step ~dtype stop] is the vector of the integers from [start]
    (default [0]) up to [stop], excluded, by [step] (default [1]), down to it
    for a negative [step], of type [dtype] (default the first of {!Dtype.Int32},
    {!Dtype.Int64} and {!Dtype.Uint64} that holds them). It is empty if [stop]
    is not beyond [start]. Element [i] is the integer [start + i * step], exact
    in an integer type. In a float type it is computed in that type, or
    {!Dtype.Float32} if narrower, up to [1518500249] elements, and past that it
    is the integer rounded once.

    Raises [Invalid_argument] if [step] is [0], [dtype] does not hold the
    integers, or there are more than [max_int - 2^30] of them. *)

val nbytes : Ops.t -> int
(** [nbytes u] is the number of bytes of [u]'s elements. *)

(** {1:storage Storage}

    Sizes of storage are [int]s: a shape of more than [max_int] elements raises
    [Invalid_argument]. *)

val store : ?gate:Ops.t -> Ops.t -> Ops.t -> Ops.t
(** [store ~gate p x] is {!Ops.store} of [x], broadcast to [p]'s shape: shapes
    align at their last axis, an axis of [1] or one that [x] lacks takes [p]'s
    size, and leading axes of [1] past [p]'s rank drop. A value without a shape,
    a linear or a program, is stored as it is.

    Raises [Invalid_argument] if [x] has a shape and [p] has none, or [x]'s does
    not broadcast to [p]'s. *)

val alloc :
  ?slot:int ->
  ?addrspace:Dtype.addr_space ->
  ?device:Ops.device ->
  ?vmin_vmax:Dtype.value * Dtype.value ->
  Ops.sint list ->
  Dtype.t ->
  Ops.t
(** [alloc ~slot ~vmin_vmax shape dt] is call-local storage of [shape], in
    [slot] (default {!Ops.unique_num}). A given [slot] is taken
    ({!Ops.take_unique}), so {!Ops.unique_num} returns a greater number
    afterwards. [slot] must not be a number {!Ops.unique_num} returned for other
    storage: allocs equal in slot, size, type and device are one node and one
    storage. [vmin_vmax] bounds every value stored in it
    ({!Ops.type-param_arg}).

    Raises [Invalid_argument] if [dt] is weak ({!Ops.commit_dtype}) or [slot] is
    [max_int]. *)

val alloc_like :
  ?slot:int ->
  ?addrspace:Dtype.addr_space ->
  ?vmin_vmax:Dtype.value * Dtype.value ->
  Ops.t ->
  Ops.t
(** [alloc_like ~slot u] is {!alloc} of [u]'s greatest shape and the type it is
    stored as ({!Ops.commit_dtype}). *)

val placeholder :
  ?slot:int ->
  ?addrspace:Dtype.addr_space ->
  ?phase:int ->
  ?align:int ->
  int list ->
  Dtype.t ->
  Ops.t
(** [placeholder ~slot shape dt] is a parameter of [shape] and [dt], or a
    workgroup's, a thread's or register storage for those address spaces, in
    [slot] (default {!Ops.unique_num}), whose first element lies [phase] bytes
    past a multiple of [align] (defaults [0] and [16]; see
    {!Ops.type-param_arg}). A given [slot] is taken ({!Ops.take_unique}), so
    {!Ops.unique_num} returns a greater number afterwards.

    Raises [Invalid_argument] if [dt] is weak ({!Ops.commit_dtype}), the address
    space is the ALU's, [slot] is [max_int], or [phase] and [align] are not as
    {!Ops.val-param_arg} takes them. *)

val placeholder_like : ?phase:int -> ?align:int -> Ops.t -> int -> Ops.t
(** [placeholder_like ~phase ~align u slot] is a {!placeholder} in [slot] of
    [u]'s greatest shape and the type it is stored as ({!Ops.commit_dtype}), at
    [phase] and [align].

    Raises [Invalid_argument] if [u]'s shape has a symbolic size, [slot] is
    [max_int], or [phase] and [align] are not as {!Ops.val-param_arg} takes them
    for [u]'s type. *)

val param :
  ?shape:Ops.sint list ->
  ?device:Ops.device ->
  ?vmin_vmax:Dtype.value * Dtype.value ->
  ?name:string ->
  ?addrspace:Dtype.addr_space ->
  ?volatile:bool ->
  ?phase:int ->
  ?align:int ->
  int ->
  Dtype.t ->
  Ops.t
(** [param ~shape slot dt] is the parameter [slot] of type [dt]: a scalar
    without [shape], flat storage of its greatest size viewed as [shape]
    otherwise, whose first element lies [phase] bytes past a multiple of [align]
    (defaults [0] and [16]; see {!Ops.type-param_arg}).

    Raises [Invalid_argument] if [dt] is weak, or [phase] and [align] are not as
    {!Ops.val-param_arg} takes them. *)

val param_like : Ops.t -> int -> Ops.t
(** [param_like u slot] is an unnamed parameter in [slot] that [u] can be passed
    to: a scalar variable or extern without its value, or storage of [u]'s
    shape. Storage has the phase and alignment of the storage [u] views
    ({!storage_phase}).

    Raises [Invalid_argument] if the phase does not fit [u]'s type. *)

val as_extern : Ops.t -> int -> Ops.t
(** [as_extern u slot] is the {!Op.Extern} in [slot] that stands for [u],
    storage or a variable, in a function that does not know which it is given:
    of [u]'s size, type, device, phase, alignment and bounds, without its name
    or its value. *)

val is_run : Ops.t -> bool
(** [is_run s] is whether [s] is an {!Op.Shrink} to a run of its source's
    elements, in row-major order, wherever it starts: its axes of one element
    come first, its one partial axis next and whole axes after. *)

val run_of_storage : Ops.t -> bool
(** [run_of_storage s] is whether [s] is a run ({!is_run}) of storage, or of a
    state of it. A reshape of storage counts as storage, its axes the reshape's;
    a reshape of a run is no run. Where loops move it along, it is such a run on
    each trip. A call compiled on its own takes such an argument as it is,
    written or read ({!Rangeify.get_kernel_graph}), and the kernel graph keeps
    it as the call's argument. *)

val storage_phase : Ops.t -> int * int
(** [storage_phase u] is the alignment and phase [(align, phase)]
    ({!Ops.type-param_arg}) of the storage [u] views: its storage's, moved by
    the bytes a shrink skips when it shrinks the storage seen whole, a buffer or
    a stage the schedule allocates, or a run of either, as a planned buffer is
    of its arena, in row-major order. A shrink by a symbolic start known only to
    multiples of fewer bytes than the storage's alignment, such as a window that
    moves with a range, lowers the alignment to the largest power of two those
    bytes are a multiple of. A shrink past the first element of any other view,
    such as one that reorders or pads the storage or has a symbolic size, keeps
    only the element's size. Any other view keeps its storage's: a reordering, a
    bitcast or an ordering. A stage of a view of a buffer through movements and
    bitcasts is the view when scheduling finds it contiguous, and storage of its
    own on a 16-byte boundary otherwise, so it has what both hold: phase [0] and
    the largest power of two up to the buffer's alignment that the view's first
    byte is a multiple of; [(1, 0)] when a size is symbolic. A view whose first
    or last element is padding, or whose last element does not lie as many
    elements past its first as a run of its size, is no run, and its stage has
    [(16, 0)]. Storage on a disk, which no vector access reads, and anything
    else that is not storage or a view of it have [(16, 0)]. *)

val fits_start : param:int * int -> int * int -> bool
(** [fits_start ~param start] is [true] iff storage that starts at [start]
    ({!storage_phase}) starts where a parameter that assumes [param] takes it:
    known modulo at least the parameter's alignment, at its phase. *)

val allocated_start : int * int
(** [allocated_start] is [(16, 0)], the start of storage that scheduling
    allocates: on a 16-byte boundary. *)

val pp_start : Format.formatter -> int * int -> unit
(** [pp_start] formats a start [(align, phase)] in words, as
    [4 bytes past a 16-byte boundary]. *)

val param_start : Ops.t -> int -> (int * int) option
(** [param_start body slot] is the start [(align, phase)] that the storage
    parameter in [slot] of the call body [body] assumes ({!Ops.type-param_arg}),
    or [None] if [body] takes no storage there. *)

val param_starts : Ops.t -> (int * (int * int)) list
(** [param_starts body] is the slot of each storage parameter of the call body
    [body] with the start it assumes, from one walk of [body]:
    [param_start body slot] is [List.assoc_opt slot (param_starts body)]. *)

val view_as : Ops.t -> Ops.sint list -> Ops.t
(** [view_as u shape] views the flat storage [u] as [shape]. *)

(** {1:variables Variables} *)

val is_variable : Ops.t -> bool
(** [is_variable u] is [true] iff [u] is a scalar variable with a range: an
    {!Op.Param} or an {!Op.Extern} of the ALU address space. *)

val is_bound_var : Ops.t -> bool
(** [is_bound_var u] is [true] iff [u] is a variable bound to a value. *)

val bind : Ops.t -> Dtype.value -> Ops.t
(** [bind v x] is [v] bound to [x].

    Raises [Invalid_argument] if [v] is an extern, whose call binds its value,
    is bound or is not a variable, or if [x] is out of [v]'s range. *)

val unbound : Ops.t -> Ops.t
(** [unbound v] is [v] without its value and tag.

    Raises [Invalid_argument] if [v] is not a variable. *)

val unbind : Ops.t -> Ops.t * Dtype.value
(** [unbind v] is [(unbound v, x)] for [v] bound to [x].

    Raises [Invalid_argument] if [v] is not bound. *)

val variables : Ops.t -> Ops.t list
(** [variables u] is the unbound scalar parameters and externs [u] reads, with
    or without a range, sorted by name and slot. *)

val known_size : Ops.sint -> Bigint.t option
(** [known_size s] is [s]'s value when it is an integer: an {!Ops.Int} or a
    literal constant, which may lie past an [int]. *)

(** {1:symbolic Divisibility} *)

val divides : Ops.t -> Bigint.t -> Ops.t option
(** [divides u n] is [u / n] if [u] is known to be a multiple of [n]. *)

val gcd : Ops.t list -> Ops.t
(** [gcd us] is a common divisor of [us]: their common factors times the
    greatest common divisor of their constant coefficients, a scalar constant
    whatever the shape of [us].

    Raises [Invalid_argument] if [us] is empty. *)

val divide_exact : Ops.t -> Ops.t -> Ops.t option
(** [divide_exact u d] is [u / d] if it divides exactly. *)

(** {1:calls Calls} *)

val pm_resolve_params : (Ops.t option array, Ops.t) Ops.Pattern_matcher.t
(** [pm_resolve_params] replaces each parameter by the element of the context at
    its slot, if any: a call's arguments, for the parameters of its body. A free
    variable, at slot [-1], stays. *)

val written_params : Ops.t -> int list option
(** [written_params body] is the slots of the storage parameters the call body
    [body] writes, in increasing order: those a store of a {!Op.Sink} or an
    {!Op.Store} stores into, through indices, movements and {!Op.After}s, and,
    for a call the body makes, the parameters it passes where that call's body
    writes, at any depth; a call whose body does not show its writes writes
    every parameter it is passed. A body of an {!Op.Linear}, a schedule's calls
    or the lines a body inside a kernel is lowered to, writes what its calls and
    stores write, in loops too. [None] when [body] does not show what it writes:
    a {!Op.Program}, or a {!Op.Native} that does not state it, the body of a
    call of code in the target's language among them. *)

val reads_storage_written : Ops.t -> int -> bool
(** [reads_storage_written c i] is [true] iff the call [c], whose body shows its
    writes ({!written_params}), only reads its argument [i] and writes the
    storage it holds ({!Ops.storage_base}, {!Ops.whole}) through another. *)

val custom_kernel : Ops.t list -> (Ops.t list -> Ops.t) -> Ops.t list
(** [custom_kernel args f] calls the kernel [f] builds on placeholders of
    [args], and is [args], each that the kernel writes ({!written_params})
    ordered after it: an argument it only reads is itself. The placeholder of
    the [i]th argument takes slot [i]: a variable's is the variable, unbound,
    and any other's is a buffer of its shape ({!placeholder_like}). It starts
    where the argument does ({!storage_phase}) for storage, a state of it or a
    run of its elements ({!run_of_storage}); for another view, which scheduling
    may store whole on a 16-byte boundary first, at the start the view and that
    copy share; and on a 16-byte boundary where the placeholder's type cannot
    take its start. An argument the kernel writes is storage or a run of its
    elements, a row a loop moves along among them, and so is one a loop moves
    along that it reads: scheduling refuses any other, which the kernel would
    write a copy of or access off its start ({!Rangeify.get_kernel_graph}). *)

(** {1:launches Launches} *)

val is_kernel_sink : Ops.t -> bool
(** [is_kernel_sink u] is [true] iff [u] is a kernel: an {!Op.Sink} with
    {!Ops.type-kernel_info}. *)

val is_kernel_call : precompile:bool -> Ops.t -> bool
(** [is_kernel_call ~precompile u] is [true] iff [u] is a call of a kernel
    ({!is_kernel_sink}) that is compiled on its own iff [precompile]
    ({!Ops.type-call_info}): the calls {!launch} takes are not, and a launch's
    members are. *)

val is_launch : Ops.t -> bool
(** [is_launch u] is [true] iff [u] is a launch: a kernel's {!Op.Sink} whose
    sources are calls of kernels compiled on their own ({!Ops.type-call_info}),
    its members. A launch runs its members at once, each lowered as a kernel of
    its own ({!Codegen.to_program}), so a member must touch no element that
    another writes. *)

val launch : Ops.t list -> Ops.t
(** [launch calls] is the call of the launch of the kernel calls [calls]: its
    arguments are those of [calls], each once, storage first, and each member
    calls its kernel, compiled on its own, on the launch's parameters at those
    arguments, a variable its kernel holds in an argument's slot becoming a
    nameless parameter of that slot. A storage parameter of the launch starts
    where its argument does ({!storage_phase}). A scalar parameter has its
    argument's bounds, narrowed to those of each member's parameter it is passed
    to. The launch's kernel information is named ["launch"] and [optimized],
    since each member keeps its own optimisations.

    Raises [Invalid_argument] if a call is not of a kernel's sink, or is
    compiled on its own, or if no value of an argument lies in the bounds of
    every parameter it is passed to. *)

val launch_members : Ops.t -> Ops.t list
(** [launch_members c] is the calls of the members of the launch [c] calls, each
    on [c]'s arguments: [launch_members (launch cs)] is [cs].

    Raises [Invalid_argument] if [c] is not a call of a launch. *)

(** {1:programs Programs} *)

val program_info_of_sink : ?target:Helpers.Target.t -> Ops.t -> Ops.program_info
(** [program_info_of_sink ~target sink] reads the program's launch dimensions
    from its {!Op.Special} nodes, each named variable they read at slot [-1], as
    a launch binds it by name; its parameters and buffers from its {!Op.Param}
    nodes; and which buffers it reads and writes from its loads and stores
    through a view of a buffer parameter, and those of the bodies of the calls
    it makes at the arguments they pass. When none is found reading or writing,
    every buffer is taken to do both. [target] defaults to the empty target.

    Raises [Invalid_argument] if an {!Op.Special} node has no name, or one that
    does not end in its axis, [0] to [2]. *)

val kernel_params : Ops.t -> Ops.t list
(** [kernel_params prg] is the parameters of the linearized {!Op.Program} [prg]
    in the order its kernel takes them, as parameters or packed into one: those
    of {!Ops.program_info.params}, in its order, but for each that its linear
    order does not hold and whose slot one that it holds takes.

    Raises [Invalid_argument] if [prg] is not a linearized program. *)

(** {1:rules Simplification rules}

    The rewrites of {!simplify}: they replace a graph by a simpler one with the
    same values, by constant folding, algebraic identities, reasoning on the
    bounds of integers ({!Ops.vmin}, {!Ops.vmax}) and on the conditions that
    guard them. {!symbolic_simple} folds one node at a time and {!val-symbolic}
    matches deeper and canonicalises index arithmetic; {!Symbolic.sym} adds the
    rewrites code generation relies on.

    {b Values.} Every rewrite keeps each value bit for bit, IEEE's signed zeros,
    infinities, NaN and subnormals included, and wraps integers at their type,
    as compiled code computes them. The exception is the rounding of powers: a
    constant power is computed by products and square roots, and [c ** x] for a
    positive finite constant [c] and a float [x] as [exp2 (x * log2 c)]. So the
    rewrites that reassociate or distribute arithmetic, or rely on it never
    overflowing, apply to integers only, and to a committed integer only where
    no value it computes wraps ({!Ops.exact}); a weak integer, such as an index,
    never wraps.

    {b Division by zero.} A weak integer's quotient or remainder by [0] is
    unspecified ({!Op.Div}): a rewrite may assume every weak divisor is not [0],
    and a weak expression divided by [0] has no value it must keep, as
    {!symbolic_simple} and {!div_and_mod_symbolic} make [x // x] [1] whatever
    [x]'s bounds. A committed integer's quotient by [0] is [0] and its remainder
    the dividend, and {!symbolic_simple} makes its [x // x] [1] only where [x]'s
    bounds hold no [0].

    {b Invalid values.} An index that is {!Ops.invalid} where a condition fails,
    [where cond x invalid], is a {e gated} value ({!invalid_gate}). The rewrites
    keep the gate outermost, so that it reaches the load or store that reads the
    index, which then does nothing where the gate fails. *)

val invalid_pat : Ops.Upat.t
(** [invalid_pat] matches the constant [`Invalid], named ["i"]. *)

val invalid_gate : Ops.Upat.t
(** [invalid_gate] matches [where cond x i] with [i] the constant
    {!Ops.invalid}, naming its sources ["cond"], ["x"] and ["i"]. *)

val idle : Ops.t list -> Ops.t
(** [idle srcs] is what is left of a store from [srcs] that writes nothing: a
    no-op where the store stood, after what it ran after and in the trips it ran
    in, without what it read for its place, its value and its gate. What follows
    the store in a loop's trip so still reads what that trip finds.

    Of the effects it ran after, the last of each chain is there, and one that
    made a state of storage that [srcs] read is there as the state. After the
    loops that the store ran in, an {!Op.After} of other storage is then a join
    ({!Ops.is_join}), as a schedule reads it. *)

val pm_data_invalid : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_data_invalid] keeps each gate outermost: an operation on a gated value
    moves inside its gate, an operation other than a comparison on
    {!Ops.invalid} is invalid, a load through an index or a shrink at an invalid
    place reads its alternative, or 0, and a store through one, or of
    {!Ops.invalid}, is {!idle}. The {!Op.End} of a no-op, or of a group of them,
    is {!idle} too, ended over those of its ranges that an effect it waits for
    runs in, and an {!Op.After} drops a no-op that waits for nothing.
    {!symbolic_simple} runs it before its other rules. *)

val fits : Ops.t -> Dtype.value -> bool
(** [fits x v] is [true] unless [x] is of a signed integer type that does not
    hold [v]: the rules that make a constant from others make it only where it
    fits ({!symbolic_simple}, {!val-symbolic}). *)

val symbolic_simple : (unit, Ops.t) Ops.Pattern_matcher.t
(** [symbolic_simple] folds nodes whose value follows from their operation and
    their sources alone:

    - {b invalid values}: an operation on a gated value moves inside the gate;
      an operation on {!Ops.invalid} is invalid, but a comparison of it with a
      node that is not constant, which is left as it is; a gate moves out of a
      selection's condition and branches, and invalid in the true branch moves
      to the false one under the negated condition, so that the gate is
      outermost; a gate on a reduction's operand that does not depend on its
      ranges moves out of the reduction, and one that does selects the
      reduction's identity where it fails; a store to an invalid index does
      nothing, and a load from one is its alternative value, or [0];
    - {b identities}: [x + 0], [x lxor 0], [x lor 0], [x lsl 0], [x lsr 0],
      [x * 1] is [x], and so is [x // 1], rounded down or towards zero; a float
      [x + 0] is [x] only for [-0.]; [x // -1] is [-x] for a signed or weak [x];
      [x // x] is [1] for a weak [x], and for a committed [x] where its bounds
      hold no [0]; [(x lxor y) lxor y] is [x] for a weak [y]; [(x % y) % y] is
      [x % y]; a boolean [x land c] and [x lor c] with [c] constant are [x] or
      [c]; [x = true], [x <> false], a double negation, [where x true false] and
      an idempotent operation of [x] with itself are [x]; [where x false true]
      is the negation of [x]; a boolean cast to an integer and equal to [0] or
      [1] is the boolean's negation or the boolean, and to any other integer
      [false], and unequal the negation of that; the truncation of an integer or
      a boolean is itself;
    - {b recombination}: in a weak integer sum, [(b % d) * m] and a term
      [q * (d * m)], where [q] is [b' // d] for some [b'] congruent to [b]
      modulo [d] up to constants, recombine into [b' * m]; where [q] is
      [(b' // d) % k] with [k] positive, into [(b' % (d * k)) * m];
    - {b zeros}: [x < x] is [false], [x = x] is [true] and [x <> x] [false] for
      integers and booleans, [x % x], [x lxor x] and [x land 0] are [0], and so
      is [x * 0] for integers and booleans; a mask that clears only bits that a
      right shift drops is removed;
    - {b constants}: an arithmetic operation on constants is its value
      ({!Ops.exec_alu}), except {!Op.Threefry}, and stays where it has none: a
      shift by a negative count, and a cast of an infinity or a NaN to an
      integer; weak constants keep their mathematical value, a committed integer
      holds its type's value (a weak operand of an operation on one is read, and
      the result written, at its width, but a shift's count and a power's
      exponent, numbers, are read as they are), and an operation mixing weak and
      committed constants commits the weak ones to the promoted type; a cast of
      a constant is the constant of the cast's type; [0 / 0] is NaN; two
      applications of an associative operation to constants fold the constants
      together, sums, products and maxima for integers only, a signed result
      only where it {!fits}, and a weak result on an unsigned integer wrapped to
      its width, as [(x * 65536) * 65536] on uint32 is [x * 0];
    - {b booleans}: a boolean [*] is [land], and a boolean [+] or maximum is
      [lor];
    - {b casts}: a cast or bitcast to its operand's type is its operand; a
      bitcast of a constant to a type of its width is the constant with the same
      bits, but to a boolean from a byte neither [0] nor [1], which no boolean
      constant holds; a cast through a type that holds every value of the
      result's type, back to that type, is its operand; two bitcasts are one; a
      cast to a boolean is [x <> 0];
    - {b powers}: [x ** c], for a float [x] and a constant [c] that is an
      integer or a half integer, [0] or at least [1] in magnitude, is a product
      of powers of [x], its reciprocal and its square root, a float half-integer
      power being [+0.] at [-0.] and [+inf] at [-inf]; [c ** x] is [1] of the
      power's type if [c = 1], and [exp2 (x * log2 c)] for positive finite [c]
      and a float [x], [log2 c] correctly rounded ({!Ops.exec_alu}); a 64-bit
      integer packed from two 32-bit halves and unpacked again is the half read;
    - {b selections}: a selection between equal values is that value, and a
      selection by a constant is the branch it picks, each keeping the
      selection's type and shape;
    - {b bounds}: a less-than or equality comparison, a division or remainder of
      either rounding, a variable or {!Op.Special} whose bounds are equal is
      that constant, and so is a range with a constant end and one value; an
      {!Op.End} or {!Op.Reduce} drops the ranges that became constants;
    - {b ordering}: an arithmetic operation or cast of scalar values ordered
      after effects ({!Op.After}), whose last source is not {!Ops.invalid}, is
      computed from the values and ordered after the effects, so that folding it
      keeps them;

    then cleans up movements ({!mop_cleanup}). *)

val commutative : (unit, Ops.t) Ops.Pattern_matcher.t
(** [commutative] orders the two operands of each commutative weak integer
    operation by {!Ops.compare_structure}, least first, so that two sums of the
    same terms become the same node. *)

val symbolic : (unit, Ops.t) Ops.Pattern_matcher.t
(** [symbolic] is {!symbolic_simple} and {!commutative}, followed by rewrites
    that match deeper:

    - {b terms}: [x lor not x] is [true], and [(not x lor y) land x] is
      [y land x]; [x + x] is [x * 2]; for integers, like terms combine where the
      factor they make {!fits}, [x * c0 + x * c1] into [x * (c0 + c1)] and
      [y + x + x] into [y + x * 2], also as the last two terms of a longer sum;
      [c * (x + c')] is [c * x + c * c'] for a weak integer [x];
    - {b selections}: a selection by a negation swaps its branches, unless its
      false branch is {!Ops.invalid}; within [where c t f], [c] is [true] in [t]
      and [false] in [f], unless [c] is a constant through movements, which is
      one node for every use of that constant, [c], [t] or [f] reaches an
      {!Op.Index} or an {!Op.Load}, or [c] reaches the operand of a conversion
      of a float to an integer in a branch, where it may be the guard of a value
      that conversion is undefined for; where [c] is no such constant, a [t] or
      [f] that is itself a selection by [c] is the branch [c] picks, whatever is
      read, in that selection's type and shape; a range's bound keeps [c]
      whatever the branch, since a loop is one loop wherever it is read;
      [where g x 0 <> 0] is [g land (x <> 0)]; nested selections sharing a
      branch merge their conditions with [land] or [lor], or with [land] of the
      inner one's negation where the outer's other branch is the inner's first;
      an operation on two selections by the same condition, one of whose branch
      pairs is constant, selects between the operations on the branches, taken
      at the selections' types, also as the last two terms of an integer sum;
      for integers, [where c t 0 + where c 0 f] is [where c t f];
    - {b bounds}: an integer maximum of two operands whose bounds, as it reads
      them ({!Ops.operand_bounds}), do not overlap is the greater, committed to
      its type; an integer selection that computes a maximum is {!Ops.maximum}:
      [where (a < b) b a] with [a] or [b] a constant, and
      [where (a < b) c (a + (c - b))] for a signed [a] and constants [b] and
      [c], where [a + (c - b)] does not wrap;
    - {b constants}: [(x // c1) // c2] is [x // (c1 * c2)] for positive [c2]
      where [c1 * c2] does not wrap ({!Ops.exact}); constants move to the end of
      integer sums and products, and a factor [-1] to the end of float products;
    - {b comparisons}: for a signed or weak integer [x], [c0 + x < c1] is
      [x < c1 - c0] where neither side wraps; for a weak integer [x],
      [x // d < c] is [x < c * d] for positive [d], and for [x] = [d * y + p],
      with [d > 1] the greatest common divisor of its coefficients other than
      [1] and [p] the sum of its terms of coefficient [1], [x < c] is
      [y < ⌈(c - p) / d⌉] where that bound is the same at the sum of [p]'s
      terms' least values and at the sum of their greatest values; for a signed
      or weak integer [x], [-x < -y] is [y < x] and [-x < c] is [-c < x] where
      no negation wraps; [not (x < 1)] with [x] a weak sum of non-negative terms
      with positive coefficients drops the coefficients;
    - {b ranges}: a range modulo its end is the range, and divided by its end is
      [0];
    - {b casts}: a cast through a type that holds every value of the operand is
      one cast; a cast of an integer that fits the intermediate integer type is
      one cast; a binary operation on two {!Dtype.Int64} operands, or one
      {!Dtype.Int64} and one weak, whose values fit 32 bits computes in
      {!Dtype.Int32} and casts back, but for a right shift whose count can reach
      32 and a remainder of a dividend that can be the least {!Dtype.Int32} by a
      divisor that can be [-1], which have no value there; a cast of [x + c] to
      a signed integer, for a weak integer [x], is the cast of [x] plus [c];
    - {b ordering}: an {!Op.After} waits only on effects ({!Op.Set.effectful}),
      ranges, ends, backedges, linear programs, stages, loads and {!Op.After}s
      of global storage, on a reduction's source with the reduction's ranges
      ended, and on the sources of any other node it names; an {!Op.End} of an
      {!Op.After} of a no-op, when nothing that after waits on uses a range the
      end closes, is that after without its ranges; an {!Op.After} or {!Op.End}
      of nothing is its value, and an {!Op.End} of a no-op is the no-op;

    then simplifies division and remainder ({!div_and_mod_symbolic}), and
    restores bare constant operands ({!pm_uncast_const}). *)

(** {2:divmod Division and remainder} *)

val pm_multiples : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_multiples] rewrites a test that a constant divides an index, [x % c < 1]
    or [x % c = 0], as one that two parts of the index are equal, where an
    expression with [x]'s remainder reaches one multiple of [c]: for [i] and [j]
    in \[0;15\], 17 divides [16 * i + j] where [j = i]. *)

val div_and_mod_symbolic : (unit, Ops.t) Ops.Pattern_matcher.t
(** [div_and_mod_symbolic] rewrites divisions and remainders. With [x] and [y]
    nodes and [a], [c] and [d] constants:

    - for a weak integer [x] and a positive [d], [(x // c + a) // d] is
      [(x + a * c) // (c * d)];
    - for a weak integer [x] and [c % d] other than [c], [(x + c) // d] is
      [(x + c % d) // d + c // d], and [(x + c) % d] is [(x + c % d) % d].

    Any other weak integer [x // y] or [x % y] takes the first of the following
    forms that applies. When the quotient has one possible value [q], [x // y]
    is [q] and [x % y] is [x - q * y].

    When [y] is a positive constant [c], with [x] a sum of terms and a constant:

    - [(z % (k * c)) // c] is [(z // c) % k] for a positive [k];
    - in [x % c], a term [z % m], with [m] a multiple of [c], is [z];
    - when replacing each term's factor by one of its residues modulo [c] leaves
      a sum within one period of [c], that sum gives the remainder, and the
      factors less their residues give the quotient;
    - a divisor common to [c] and every term's factor is divided out of both,
      when the quotient stays non-negative;
    - for each factor [f] of a term that divides [c], [x // c] is
      [(x // f) // (c / f)], and [x % c] its reconstruction, keeping the
      smallest result.

    Otherwise:

    - a common divisor of [y] and of the terms of [x] is divided out of both;
    - for [x] and [y] non-negative, the terms of [x] that are multiples of [y]
      leave the division.

    Raises [Division_by_zero] if a weak integer division or remainder has a
    divisor that is always [0], or a positive constant divisor and a dividend
    with a term that is the constant [0] or a product by it. The symbolic rules
    fold such a term away before these rules see it. *)

(** {2:vocabulary Rule vocabulary}

    The rules here and those of {!Symbolic} are built from these values. A rule
    reads each constant with {!number}, which raises {!Not_a_number} on
    {!Ops.invalid}, and declines there through {!rule}. *)

exception Not_a_number
(** The exception {!number} raises on [`Invalid]. *)

val number : Dtype.const -> Dtype.value
(** [number c] is the value of [c].

    Raises {!Not_a_number} if [c] is [`Invalid]. *)

val rule :
  Ops.Upat.t ->
  ((string -> Ops.t) -> Ops.t option) ->
  ('ctx, Ops.t) Ops.Pattern_matcher.rule
(** [rule p f] is [Ops.Pattern_matcher.rule p f], which declines where [f]
    raises {!Not_a_number}. *)

val equals : Ops.t -> Dtype.value -> bool
(** [equals u v] is [true] iff the constant [u] holds the number [v].

    Raises [Invalid_argument] if [u] is neither a constant nor a cast of one. *)

val const_v : Ops.t -> Dtype.value -> Ops.t
(** [const_v u v] is [v] as a constant of [u]'s type ({!const_like}). *)

val conj : Ops.t list -> Ops.t
(** [conj us] is the conjunction of [us].

    Raises [Invalid_argument] on the empty list. *)

val rule_ctx :
  Ops.Upat.t ->
  ('ctx -> (string -> Ops.t) -> 'r option) ->
  ('ctx, 'r) Ops.Pattern_matcher.rule
(** [rule_ctx p f] is [Ops.Pattern_matcher.rule_ctx p f]. Unlike {!rule}, it
    lets {!Not_a_number} through. *)

val with_ctx :
  (unit, 'r) Ops.Pattern_matcher.t -> ('ctx, 'r) Ops.Pattern_matcher.t
(** [with_ctx m] is [Ops.Pattern_matcher.with_ctx m]. *)

(** {2:movements Movements} *)

val permute_arg : Ops.t -> int list
(** [permute_arg u] is the source axis of each axis of the permutation [u].

    Raises [Invalid_argument] if [u] is not an {!Op.Permute}. *)

val mop_cleanup : (unit, Ops.t) Ops.Pattern_matcher.t
(** [mop_cleanup] merges and removes movements and indexing:

    - a shrink of a shrink is one shrink of the inner one's source, starting at
      the sum of their starts, of the outer one's sizes;
    - a reshape of a reshape is one reshape of the inner one's source, and a
      reshape to its source's shape is its source;
    - a permutation of a permutation is their composition;
    - a stack of the elements [0], [1], ... of a node [x], in order and of [x]'s
      shape, is [x];
    - indexing a stack by a constant [i] and further indices is its [i]th source
      indexed by those indices;
    - indexing an index, when every index of both is a scalar, is one index by
      the inner indices followed by the outer ones;
    - indexing the storage [b] indexed by [i], with an index for each axis of
      [i] and any more, is indexing [b] by the element of [i] the first select,
      then by the others. *)

(** {2:weak Weak constants} *)

val is_weak : Dtype.t -> bool
(** [is_weak dt] is [true] iff [dt] is one of {!Dtype.weaks}. *)

val weak : Ops.t -> bool
(** [weak u] is [is_weak (Ops.dtype u)]. *)

val is_const : Ops.t -> bool
(** [is_const u] is [true] iff [u] is a constant node. *)

val unchanged : Ops.t list -> Ops.t -> bool
(** [unchanged src u] is [true] iff [src] is [u]'s sources, node for node. *)

val derived_dtype : Ops.t -> Ops.t list -> Dtype.t option
(** [derived_dtype u src] is the operands' meet, the type [u] commits its
    sources [src] at, when [u] is broadcastable and neither the meet nor the
    type [u] derives from [src] is weak. *)

val pm_uncast_const : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_uncast_const] removes the cast from each committed constant source of a
    broadcastable node, leaving the bare weak literal, when the node's sources
    still derive the same least upper type, and with it the node's own type.
    Rules keyed on constant values then match the literal. *)
