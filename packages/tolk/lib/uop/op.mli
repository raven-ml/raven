(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Operations of the intermediate representation.

    An operation names what a node does. One vocabulary serves every stage:
    tensor graphs, kernels and programs.

    Operations are totally ordered by their declaration order in {!t}. Graph
    orderings and canonical operand orders derive from that order, so it is part
    of the contract.

    The arithmetic operations name their sources [x], [y] and [z], in order. An
    integer quotient by [0] ({!Truncdiv}, {!Div}) is [0] and the remainder
    ({!Truncmod}, {!Mod}) is [x] when the integer is committed. When it is weak
    ({!Dtype.Weak_int}), both are unspecified. *)

(** {1:ops Operations} *)

type t =
  (* Definitions *)
  | Special
      (** A hardware index, such as a workgroup or thread id. Its source bounds
          it and its argument names it. *)
  | Buffer
      (** Storage bound to a runtime buffer, or storage private to a program:
          registers and workgroup memory. *)
  | Alloc
      (** Storage declared without a runtime buffer. The call that owns it binds
          one. *)
  | Extern
      (** Storage or a variable from outside an exported function, which its
          caller binds. Its first source is its size, as for {!Param}. *)
  (* Structure *)
  | Noop  (** Computes nothing. *)
  | Param
      (** A parameter of a function: a buffer or a scalar variable. Its first
          source is its size. A view of storage has the storage's parameter as a
          second source ({!Ops.whole}). *)
  | Refparam
      (** A buffer parameter passed by its address. Its first source is its
          size, as for {!Param}, and its second is the address, a
          {!Dtype.Uint64}. *)
  | Call
      (** An invocation of the body in its first source on the remaining
          sources. A call that produces a value writes it into {!Alloc}
          arguments. *)
  | Program
      (** A program in compilation. Its sources accumulate, in order: the
          kernel's {!Sink}, its {!Linear} order, its {!Source} and its
          {!Binary}. Where tolk writes the instructions, the sink has no
          sources. *)
  | Linear  (** Operations in execution order. *)
  | Source  (** The rendered source text of a program. *)
  | Binary
      (** A constant string of bytes: the machine code of a program, or a table
          that a kernel made by hand loads from. A graph that is scheduled reads
          its constant bytes from a {!Buffer}. *)
  | Sink  (** A root gathering what a graph must compute. *)
  | After
      (** Its first source. Every consumer of the [After] runs after its
          remaining sources. *)
  | Stack  (** A vector of its sources. *)
  | Getaddr  (** The device address of a buffer, a {!Dtype.Uint64}. *)
  (* Memory *)
  | Index  (** A pointer into its first source, offset by the others. *)
  | Shrink
      (** Restricts each axis of its first source to the range between its
          second and third sources. In a program, a window of a buffer. In a
          list of instructions, [n] units of the register of [u] from the unit
          [k] on, of the sources [u], [k] and [n], or the register that the
          instruction [u] defines after its first [k], of [u] and [k]. *)
  | Load  (** Reads through a pointer. *)
  | Store  (** Writes its second source through its first. *)
  (* Arithmetic *)
  | Wmma  (** A matrix multiply-accumulate on matrix units. *)
  | Cast  (** Converts the value of its source to another type. *)
  | Bitcast  (** Reinterprets the bits as another type of the same width. *)
  | Exp2  (** [2]{^ [x]}. *)
  | Log2  (** The base-2 logarithm. *)
  | Sin  (** The sine. *)
  | Sqrt  (** The square root. *)
  | Recip  (** [1 / x]. *)
  | Neg  (** [-x]. *)
  | Trunc  (** Rounds toward zero. *)
  | Add  (** [x + y]. *)
  | Mul  (** [x * y]. *)
  | Shl  (** Shifts [x] left by [y] bits. *)
  | Shr  (** Shifts [x] right by [y] bits. *)
  | Truncdiv  (** Integer division rounding toward zero. *)
  | Max
      (** The greater of [x] and [y]. Where neither is less than the other, as
          for a NaN against any value or [-0.] against [0.], it is either of the
          two ({!Set.commutative}), and a signalling NaN may come out quiet. A
          caller that needs IEEE 754's maximum or maximumNumber tests for NaN
          and for zeros of opposite sign. *)
  | Truncmod  (** The remainder of {!Truncdiv}, with the sign of [x]. *)
  | Cmplt  (** [x < y]. *)
  | Cmpne  (** [x <> y]. *)
  | Cmpeq  (** [x = y]. *)
  | Xor  (** Bitwise exclusive or. *)
  | Or  (** Bitwise or. *)
  | And  (** Bitwise and. *)
  | Threefry
      (** The Threefry-2x32 bijection of the counter [x] under the key [y]. *)
  | Sub  (** [x - y]. *)
  | Fdiv  (** Floating-point division. *)
  | Pow  (** [x]{^ [y]}. *)
  | Div  (** Integer division rounding toward negative infinity. *)
  | Mod  (** The remainder of {!Div}, with the sign of [y]. *)
  | Where  (** [y] where [x] holds, [z] otherwise. *)
  | Mulacc  (** [x * y + z]. *)
  (* Control flow, constants and target code *)
  | Barrier  (** Synchronises the threads of a workgroup. *)
  | Range
      (** A loop variable counting from 0 to its source, exclusive, or an
          unbounded loop when its type is void. A range of at most one trip acts
          as a conditional. A node runs inside such a range only when the node
          depends on the range ({!Ops.val-ranges}) or reads through an {!After}
          of it. *)
  | If  (** Runs the operations it guards only when its condition holds. *)
  | End  (** Closes the loops of its range sources around an effect. *)
  | Endif  (** Closes an {!If}. *)
  | Backedge
      (** Runs its body, then repeats its unbounded {!Range} while its condition
          holds. *)
  | Const
      (** A constant. An integer literal that an operation reads is wrapped to
          the integer type that operation fixes for it ({!Ops.v}). *)
  (* Tensor graph *)
  | Contiguous_backward  (** Its source, whose gradient is made contiguous. *)
  | Detach  (** Its source, through which no gradient flows. *)
  | Stage  (** Realizes its source into a new buffer. *)
  | Copy  (** Copies its source to another device. *)
  | Native
      (** Code implemented outside the graph, which a {!Call} runs: an external
          symbol, or code in the target's language ({!Ops.type-native}). Its one
          source, if any, gives the type and shape of the value it returns;
          without one it returns nothing. *)
  | Reshape  (** Gives its source a new shape with the same element count. *)
  | Permute  (** Permutes the axes of its source. *)
  | Expand  (** Broadcasts axes of size one of its source. *)
  | Pad  (** Pads each axis of its source. *)
  | Reduce
      (** Reduces axes of its source with {!Add}, {!Mul} or {!Max}, in an order
          the compiler chooses; over no element it is the operation's identity.
          Whether a float sum starts from that identity is the compiler's choice
          too, so a sum of [-0.] terms alone is [-0.] or [0.]: a caller that
          needs [0.] adds [0.] to it. Since {!Max} gives either operand for a
          NaN, a maximum over elements one of which is NaN is NaN, the identity
          or one of the elements. *)

val equal : t -> t -> bool
(** [equal o0 o1] is [true] iff [o0] and [o1] are the same operation. *)

val compare : t -> t -> int
(** [compare o0 o1] orders [o0] and [o1] by their declaration order in {!t}. *)

external to_int : t -> int = "%identity"
(** [to_int o] is the position of [o] in the declaration order of {!t}, counting
    from [0]. *)

val name : t -> string
(** [name o] is the name of [o] in upper case, words separated by underscores:
    ["ADD"], ["CONTIGUOUS_BACKWARD"]. *)

val of_string : string -> (t, string) result
(** [of_string s] is the operation whose {!name} is [s], case included:
    [of_string "ADD"] is [Ok Add], and [of_string "add"] and
    [of_string "Ops.ADD"] are errors. The error names [s]. *)

val pp : Format.formatter -> t -> unit
(** [pp] formats an operation as ["Ops."] followed by its {!name}: [Ops.ADD]. *)

(** {1:sets Sets} *)

(** Sets of operations.

    The named sets are the families that rewrites and checks match on, such as
    {!Set.alu} or {!Set.movement}; the set operations combine them into new
    sets. In the laws of the named sets, a NaN equals every NaN, whatever its
    bits. *)
module Set : sig
  type op := t

  type t
  (** The type for sets of operations. *)

  val of_list : op list -> t
  (** [of_list ops] is the set of the operations in [ops]. *)

  val mem : op -> t -> bool
  (** [mem o s] is [true] iff [o] is in [s]. *)

  val union : t -> t -> t
  (** [union s0 s1] is the set of the operations in [s0] or in [s1]. *)

  val diff : t -> t -> t
  (** [diff s0 s1] is the set of the operations in [s0] and not in [s1]. *)

  val to_list : t -> op list
  (** [to_list s] is the operations of [s] in declaration order. *)

  val equal : t -> t -> bool
  (** [equal s0 s1] is [true] iff [s0] and [s1] have the same operations. *)

  val pp : Format.formatter -> t -> unit
  (** [pp] formats a set as its operations in declaration order, between braces
      and separated by commas and break hints: [{Ops.ADD, Ops.MUL}] on one line,
      and a set wider than the margin breaks lines only after a comma. The empty
      set is [{}]. *)

  (** {1:named Named sets} *)

  val unary : t
  (** [unary] is the operations of one operand: {!Exp2}, {!Log2}, {!Sin},
      {!Sqrt}, {!Recip}, {!Neg} and {!Trunc}. *)

  val binary : t
  (** [binary] is the operations of two operands: {!Add}, {!Mul}, {!Truncdiv},
      {!Max}, {!Truncmod}, {!Cmplt}, {!Cmpne}, {!Cmpeq}, {!Xor}, {!Shl}, {!Shr},
      {!Or}, {!And}, {!Threefry}, {!Sub}, {!Fdiv}, {!Pow}, {!Div} and {!Mod}. *)

  val ternary : t
  (** [ternary] is the operations of three operands: {!Where} and {!Mulacc}. *)

  val alu : t
  (** [alu] is the arithmetic and logic operations: {!unary}, {!binary} and
      {!ternary}. *)

  val broadcastable : t
  (** [broadcastable] is {!binary} and {!ternary}: the operations whose operands
      are brought to a common shape and type. *)

  val elementwise : t
  (** [elementwise] is {!alu}, {!Cast} and {!Bitcast}: the operations applied
      element by element. *)

  val defines : t
  (** [defines] is the operations that declare storage or variables, and
      constant bytes: {!Param}, {!Refparam}, {!Buffer}, {!Alloc}, {!Extern} and
      {!Binary}. *)

  val irreducible : t
  (** [irreducible] is the operations that index arithmetic treats as atoms:
      {!Const}, {!Special}, {!Range}, {!Param} and {!Getaddr}. *)

  val movement : t
  (** [movement] is the operations that move elements without computing:
      {!Reshape}, {!Expand}, {!Permute}, {!Pad} and {!Shrink}. *)

  val effectful : t
  (** [effectful] is the operations that may act beyond their value each time
      they run: {!Store}, {!Call} and {!Barrier}. A rewrite that changes how
      often one runs, or whether it runs, changes what the kernel does. *)

  val commutative : t
  (** [commutative] is the binary operations [f] with [f x y = f y x], whose
      operands rewrites may swap: {!Add}, {!Mul}, {!Max}, {!Cmpne}, {!Cmpeq},
      {!Xor}, {!And} and {!Or}. For {!Max}, the two sides may differ where
      neither operand is less than the other. *)

  val associative : t
  (** [associative] is the binary operations that rewrites may regroup: {!Add},
      {!Mul}, {!And}, {!Or}, {!Max} and {!Xor}. Each satisfies
      [f (f x y) z = f x (f y z)] on integers and booleans. On floats, {!Add}
      and {!Mul} round at each step, so regrouping can change the value, and
      {!Max} can give either of two operands neither less than the other. *)

  val idempotent : t
  (** [idempotent] is the binary operations [f] with [f x x = x]: {!Or}, {!And}
      and {!Max}. *)

  val reduce : t
  (** [reduce] is the operations a {!Reduce} can reduce with: {!Add}, {!Mul} and
      {!Max}. Each is in {!commutative} and {!associative}. *)

  val comparison : t
  (** [comparison] is the operations whose result is a boolean whatever the type
      of their operands: {!Cmplt}, {!Cmpne} and {!Cmpeq}. *)

  val all : t
  (** [all] is every operation. *)
end
