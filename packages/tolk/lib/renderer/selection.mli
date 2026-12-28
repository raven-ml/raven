(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What selecting a kernel's instructions asks of its nodes, whatever the
    instruction set ({!Isa.selection.isel_matcher}).

    A {e vector} is a value of several lanes. It is in a vector register from
    its first lane on, and the rest of the register is unspecified. Lanes of
    booleans are {e masks} there: all ones or all zeros, but on riscv64, where
    each is one bit. *)

(**/**)

(** {1:values Values} *)

val lanes : Ops.t -> int
(** [lanes u] is the number of [u]'s elements. *)

val bits : Dtype.t -> int
(** [bits dt] is the width of [dt] in memory. A boolean's is 8. *)

val signed : Dtype.t -> bool
(** [signed dt] is [true] iff [dt] is a signed integer's. *)

val uint_of : int -> Dtype.t
(** [uint_of w] is the unsigned integer of [w] bits. *)

val sint_of : int -> Dtype.t
(** [sint_of w] is the signed integer of [w] bits. *)

val is_bool : Ops.t -> bool
(** [is_bool u] is [true] iff [u] is a boolean or lanes of them. *)

val is_register : Ops.t -> bool
(** [is_register at] is [true] iff the address [at] reaches a register
    ({!Isa.register_of}). *)

val literal : Ops.t -> int64 option
(** [literal u] is the bits of the constant [u], or of the one [u] is a stack
    of, extended by their highest, and [None] if [u] is no constant
    ({!Ops.is_literal}) or [`Invalid]. *)

val integer : Ops.t -> int64
(** [integer u] is the operand [u] of an instruction that takes it as an
    integer.

    Raises [Invalid_argument] if [u] is no constant. *)

val imm64 : int64 -> Ops.t
(** [imm64 v] is [v] as an instruction's operand. *)

val imm : int -> Ops.t
(** [imm n] is [imm64 (Int64.of_int n)]. *)

val fits : int -> Ops.t -> bool
(** [fits w x] is [true] iff the integer [x] has no bits but its low [w]. *)

val fits_signed : int -> Ops.t -> bool
(** [fits_signed w x] is [true] iff [x] is a signed integer of [w] bits. *)

(** {1:addresses Addresses} *)

val in_memory : Ops.t -> bool
(** [in_memory u] is [true] iff [u] is memory or an address there. *)

val wide : Ops.t -> Ops.t
(** [wide x] is the integer [x] in 32 bits at least, those above its own as its
    value has them. *)

val extended : Ops.t -> Ops.t
(** [extended i] is the integer [i] in 64 bits: the one it was cut from, where
    the cut {{!Ops.uncast_int}kept its value}, and else [i] extended. *)

(** {2:upper_cleared Machines that clear the upper half}

    An instruction of x86-64 or arm64 on 32 bits clears the 32 bits above them
    in its register, so an integer of 32 bits that one computes is its own
    extension to 64 bits without sign. riscv64's instructions extend their
    result by its sign: neither fact below holds there, and only a set of the
    first kind names {!Upper_cleared}. *)

module Upper_cleared : sig
  val fills_register : Ops.t -> bool
  (** [fills_register x] is [true] only if the instruction that computes the
      integer [x], of 32 bits, clears those above in its register. *)

  val extended_index : Ops.t -> Ops.t
  (** [extended_index i] is the index [i] as 64 bits: [i] itself where its
      bounds show that its 32 are never negative, and those above are
      {{!fills_register}cleared}, and else {!extended}[ i]. *)
end

val ordered : Ops.t -> Ops.t list -> Ops.t
(** [ordered x deps] is [x] read after [deps]. *)

(** {1:comparisons Comparisons} *)

val compares : Ops.t -> bool
(** [compares u] is [true] iff [u] is a comparison. *)

val compared : Ops.t -> Dtype.t
(** [compared u] is the type the comparison [u] reads its operands at. *)

val at_most : Ops.t -> (Ops.t * Ops.t) option
(** [at_most c] is [Some (a, b)] if the boolean [c] is that the float [a] is
    less than [b] or equal to it, or each of its lanes is, and [None] otherwise:
    a kernel has no one comparison for it, where a machine does. *)

val inverted : Ops.t -> Ops.t option
(** [inverted u] is [Some x] if [u] is the opposite of the booleans [x], being
    equal to [false] or unlike [true], and [None] otherwise. *)

type comparison = {
  dt : Dtype.t;  (** The type of the values it compares. *)
  a : Ops.t;
  b : Ops.t;
  holds : int;
      (** The outcomes, of [a] beside [b], for which it holds: a sum of {!less},
          {!equal}, {!greater} and {!unordered}, which are the numbers that
          NVIDIA and AMD give them. *)
}
(** The type for comparisons of two values. *)

val less : int
(** [less] is the outcome where the first value is less than the second. *)

val equal : int
(** [equal] is the outcome where they are equal, as [-0.] and [0.] are. *)

val greater : int
(** [greater] is the outcome where the first value is greater. *)

val unordered : int
(** [unordered] is the outcome where either float is a NaN. *)

val comparison : Ops.t -> comparison
(** [comparison u] is the one comparison that the boolean [u] is, be it
    {!at_most}, or the {!complement} of that of the boolean it {!inverted}. A
    boolean that compares nothing is compared with [false]. So [dt] may be
    {!Dtype.Bool}, which a set whose compares take only numbers handles itself.
*)

val complement : comparison -> comparison
(** [complement c] holds where [c] does not. *)

val readers : Ops.t -> Ops.t -> int
(** [readers sink x] is the number of nodes of the kernel [sink] that read [x],
    each counted once, in however many of its sources. What the body of a call
    reads does not count, and nothing reads a node that [sink] does not hold.
    The readers are counted once for [readers sink], when it is first asked. *)

val in_turn :
  by_flags:(Ops.t -> Ops.t -> bool) -> Ops.t -> Ops.t -> Ops.t option
(** [in_turn ~by_flags sink u] is the selection [u] of the kernel [sink] by
    several comparisons, joined by [and] or [or], as one by the first of them,
    one of whose sides selects by the others in its turn. Each then reads the
    flags that its comparison sets, where joined each would be put in a
    register. [by_flags u c] is whether [u] reads the flags of one comparison
    for [c], and is [false] of a [u] that is lanes or in a vector register.

    It is [None] elsewhere, where the selection made would read no flags itself,
    as one that its new sides put in a vector register, where another node reads
    the condition too, which they share better joined than each compares again,
    and where a loop holds the condition, which is better computed whole before
    it. *)

(** {1:lanes Lanes} *)

val below : int -> int
(** [below n] is the greatest power of two less than [n], and [1] if there is
    none. *)

val uniform : Ops.t -> Ops.t
(** [uniform x] is the scalar that each lane of [x] is, if [x] is a stack of
    one, and [x] otherwise. *)

(** The type for what a selection by [<] gives of its two operands. *)
type extremum =
  | Least  (** [x] where [x < y], and [y] elsewhere. *)
  | Greatest  (** [x] where [y < x], and [y] elsewhere. *)

val extremum : Ops.t -> extremum option
(** [extremum u] is the one that the {!Op.Where} [u] gives of its second and
    third sources, [x] and [y], if it gives one. *)

val rotation : Ops.t -> (Ops.t * int) option
(** [rotation u] is [Some (x, k)] if [u] is the unsigned integer [x], of 32 bits
    or 64, rotated right by the constant [k], at least 1 and less than its bits:
    the bits that a shift moves out at one end come in at the other by another,
    joined by a sum or by bits. *)

val lane : int -> Ops.t -> Ops.t
(** [lane k x] is the lane [k] of [x], and [x] if it is a scalar. *)

val indexed : (int -> Ops.t) -> int -> Ops.t -> Ops.t
(** [indexed lane n k] is the one of the [n] scalars [lane 0] to [lane (n - 1)]
    that [k] numbers, a place known as the kernel runs. *)

(** The type for where a lane of a vector to make comes from. *)
type lane =
  | Lane of Ops.t * int  (** The lane of that place of a vector. *)
  | Scalar of Ops.t  (** A value alone. *)
  | Bits of int64  (** A constant, by its bits. *)

val same : lane -> lane -> bool
(** [same l l'] is [true] iff [l] and [l'] are one lane, one value or the same
    bits. *)

val narrowed_from : int -> Ops.t -> int -> Ops.t * int
(** [narrowed_from w v k] is [(x, k')] where the low [w] bits of the lane [k] of
    [v] are the lane [k'] of [x], counted in [w] bits. Where [v] is an integer
    cast to a narrower type, [x] is what it is cast from, and where that is
    shifted right by a constant multiple of [w], what is shifted: the high half
    of a lane is read where it is. *)

val paired : int -> lane list -> lane list option
(** [paired w lanes] is [lanes], of [w] bits each and the first lowest, as half
    as many of twice the width, where they go by pairs: two neighbours of one
    vector, the first at an even place, or two constants. *)

(** {1:accesses Accesses of vectors}

    A machine moves a power of two of bits to and from memory. A vector of
    another number, as of 3 lanes, moves in parts: the greatest power of two
    first, then those of the rest. *)

type memory = {
  base : Ops.t;
  index : Ops.t option;
  scale : int;
  disp : int64;  (** In bytes. *)
}
(** The type for addresses: [base + scale * index + disp], added at 64 bits. An
    [index] of [None] is zero. *)

val on_bare : (memory -> Ops.t) -> memory -> Ops.t
(** [on_bare f m] is [f m'] after the effects that the base of [m] runs after,
    where [m'] is [m] without them. An effect orders an access and not its
    address: what [f] computes stays out of a loop that it reads nothing of. *)

val address : pointer:(memory -> Ops.t) -> Ops.t -> memory
(** [address ~pointer at] is the address [at] where that is in its storage, and
    otherwise any. Its base is that storage. For a constant table
    ({!Op.Binary}), or where [at] indexes a place in its storage, it is the one
    value that [pointer] gives for the table or the place, whose base there runs
    after no effect. The effects that [at] runs after are its base's. *)

val load_parts :
  load:(int -> memory -> Ops.t) ->
  join:(int -> Ops.t -> Ops.t -> Ops.t) ->
  int ->
  memory ->
  Ops.t
(** [load_parts ~load ~join b m] is the vector of the [b] bits at [m], each part
    of [b'] bits being [load b' m']. [join w low high] is the vector whose first
    [w] bits are [low]'s and whose next are [high]'s. A reader of any lane waits
    for every part. *)

val store_parts :
  store:(int -> memory -> Ops.t -> Ops.t) ->
  drop:(int -> Ops.t -> Ops.t) ->
  int ->
  memory ->
  Ops.t ->
  Ops.t
(** [store_parts ~store ~drop b m x] stores the first [b] bits of the vector [x]
    at [m], each part of [b'] bits by [store b' m' x'], where [x'] starts with
    it. [drop w x] is [x] from its bit [w] on. Every part waits for the whole of
    [x]. *)

(** {1:masks Masks} *)

val mask_width : in_vector:(Ops.t -> bool) -> int -> Ops.t -> int
(** [mask_width ~in_vector register u] is the bits of each lane of the masks
    that the booleans [u] are computed as: those of the values they are compared
    from, or 8 if they are from memory, but no more than lets [u], and each
    vector that a stack takes lanes of, fit a register of [register] bits.
    [in_vector x] is whether [x] is computed in a vector register. *)

(** {1:legalization Legalization} *)

val negate_bits : Ops.t -> Ops.t
(** [negate_bits u] is the negation [u] of a float as the change of its sign bit
    alone, so that a NaN keeps the others. *)

val negation_of_bits : Ops.t -> Ops.t option
(** [negation_of_bits u] is the negation that the bitcast [u] writes as
    {!negate_bits} does, if it does. A renderer that negates the floats of [u]'s
    type rewrites it so: its instructions read an operand's opposite. *)

val multiply_add : Ops.t -> (bool * bool) * (Ops.t * Ops.t * Ops.t)
(** [multiply_add u] is [((p, s), (a, b, c))] where the multiply-add [u] is
    [a * b + c], with the opposite of the product if [p] and of [c] if [s]. No
    operand of floats is then a negation: an instruction negates as it
    multiplies. *)

val in_registers :
  in_vector:(Ops.t -> bool) -> joins_masks:bool -> int -> Ops.t -> Ops.t option
(** [in_registers ~in_vector ~joins_masks register u] is the operation [u] in as
    many lanes as a register of [register] bits holds of the widest type it
    reads or returns, booleans being as wide as what they compare. Where
    [joins_masks], an instruction narrows two vectors of masks into one, and the
    width of booleans is left out where [u] casts them or chooses numbers by
    them. It is [None] if [u] fits one, or has a weak type: that of its reader,
    at which its constants are read, is still to come. *)

val pm_stacked_lanes : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_stacked_lanes] makes a lane of a stack, at a constant place, the scalar
    it is. *)
