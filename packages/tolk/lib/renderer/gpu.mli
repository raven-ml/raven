(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the instruction sets of GPUs share.

    A GPU's kernel is run by the threads of many blocks. It finds its arguments
    in memory or among constants, packed as on every target
    ({!Renderer.Tiny_elf}), and its thread's place in registers of the
    machine's. *)

(**/**)

(** The type for a thread's place along an axis, from [0] to [2]: that of the
    thread in its block, or of its block in the launch. *)
type index = Thread of int | Block of int

val index : Ops.t -> index
(** [index u] is what the {!Op.Special} [u] is.

    Raises [Invalid_argument] if its name is none that {!Gpudims} gives. *)

val indices : Ops.t -> (index * int) list
(** [indices prg] is the indices that the {!Op.Program} [prg] may read, each
    with its size, those of size 1 left out. A launch passes them in this order.

    Raises [Invalid_argument] if a size is symbolic. *)

val threads : Ops.t -> int
(** [threads prg] is the threads of a block of the {!Op.Program} [prg].

    Raises [Invalid_argument] if a size is symbolic. *)

val past : from:int -> until:int -> Ops.t -> int
(** [past ~from ~until prg] is the first of the registers from [from] up to
    [until] that is past all of those that the instructions of the {!Op.Program}
    [prg] write. *)

val may_have : is_barrier:(Ops.t -> bool) -> Ops.t -> threads:int -> bool
(** [may_have ~is_barrier prg ~threads] is whether a launch whose blocks have
    [threads] threads can run the {!Op.Program} [prg] in some: they are as many
    as its own, or none of its instructions is a barrier, at which the others
    would not come. *)

val places : Ops.t -> Ops.t -> int
(** [places sink] is [place], such that the argument of the parameter [p] of the
    kernel [sink] starts at the byte [place p] of its arguments. *)

val argument_sizes : Ops.t -> int list
(** [argument_sizes prg] is the bytes of each argument of the {!Op.Program}
    [prg], in their order. *)

val reserve : Isa.linear_ctx -> int -> int
(** [reserve ctx bytes] makes room for [bytes] more in the frame, which grows
    from [0], and is their place, a multiple of the least power of two that
    holds them, or of 16. *)

val operations : Op.Set.t
(** [operations] is {!Lines.operations} without quotients, remainders and square
    roots, for which tolk uses no instruction of a GPU. *)

(** {1:seeds Seeds} *)

(** The type for the estimates that a kernel's quotients, of floats and of
    integers, and square roots are computed from. *)
type seed = Reciprocal | Reciprocal_sqrt

val seeds : Renderer.seeds
(** [seeds] names each estimate, until selection gives it an instruction. It has
    none of a power of two. *)

val seed : Ops.t -> (seed * Ops.t) option
(** [seed u] is [Some (s, x)] iff [u] is what {!seeds} makes of [x] for [s]. *)

(** {1:memories Memories of threads}

    A workgroup's threads share one, and each has a frame of its own. A list
    names what it takes of each by its buffers there. *)

val is_shared : Ops.t -> bool
(** [is_shared u] is [true] iff [u] is a buffer in the shared memory of a
    workgroup. *)

type shared = {
  place : Ops.t -> int;
      (** [place b] is the byte that the shared buffer [b] starts at, a multiple
          of 16. *)
  segment : Ops.t;
      (** All of the memory, one buffer. Selection puts it in the place of each
          that [place] is of, so that a list which reads any takes the bytes of
          all. *)
}
(** The type for the shared memory of a kernel. *)

val shared : Ops.t -> shared
(** [shared sink] is the shared memory of the kernel [sink]. *)

val frame : Isa.linear_ctx -> Ops.t list
(** [frame ctx] is the line that says how many bytes the frame of [ctx] has, a
    buffer of them ([Dtype.Private]), or none if it has none. It is no
    instruction. *)

val bytes : Dtype.addr_space -> Ops.t list -> int
(** [bytes space lines] is the bytes that the buffers in [space] among [lines]
    take, each rounded up to a multiple of 16, and the most that a program
    called there takes. *)

(** {1:narrow Integers of fewer than 32 bits} *)

val is_extended : Ops.t -> bool
(** [is_extended x] is whether the register of the integer [x], of one lane,
    holds its value in all of its 32 bits, where [x] may be of fewer. A load
    from memory extends what it reads, but for a gated one. A right shift's is,
    as each set of instructions extends the operand it shifts, and so is a
    boolean's, which is 0 or 1. A choice between two that are is one too, and an
    unsigned mask clears the bits that either side has clear. *)

(** {1:lanes Lanes} *)

val place : Ops.t -> Ops.t * int
(** [place x] is the register that holds the scalar [x], and the byte of it
    where [x] starts. A lane of fewer than 32 bits is found in its vector's
    register; any other scalar is its own, at [0]. *)

val ones : int -> int64
(** [ones n] has its [n] lowest bits set, for [n] below 64. *)

type field = {
  word : Ops.t;  (** The register that holds the bits. *)
  left : int;  (** How far left they move, or right where it is below 0. *)
  mask : int64;  (** Which bits of the moved register are kept, of its 32. *)
}
(** The type for bits of a register, moved and masked. *)

val field : opens:(Ops.t -> bool) -> Ops.t -> field
(** [field ~opens x] is the integer [x], of 32 bits or fewer, as bits of a
    register: the bits past [x]'s own are clear. Masks and shifts by constants,
    lanes, and conversions that keep the value's bits are all one shift and one
    mask, however many they are. An operand that [opens] refuses is a register
    of its own, as is what is none of these. *)

val words :
  pick:('a -> int list -> 'a -> 'a) -> int -> ('a * int) list -> 'a list
(** [words ~pick w xs] is the lanes [xs], of [w] bits, side by side in registers
    of 32, the first lowest, and the registers of [xs] from 32 bits on. A lane
    is the register that holds it and the byte where it starts ({!place}).
    [pick low places high] is a register of the bytes [places], the lowest
    first: [0] to [3] are [low]'s, [4] to [7] [high]'s, and bits past the last
    are unspecified. Lanes that lie in two registers take one [pick], and lanes
    in their places already take none.

    Raises [Invalid_argument] on an odd number of lanes below 32 bits. *)

(** {1:held Floats that no instruction computes} *)

val pm_held_floats : Dtype.t list -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_held_floats dts] computes in float32 the operations on floats of [dts]
    ({!Decomp_dtype.create_non_native_float_pats}), but for a negation, which
    flips the sign alone, of a NaN too. It narrows a float32 to one of [dts] of
    8 bits by its bits ({!Decomp_dtype.f2f}). Widening one of [dts] to a
    float32, and narrowing a float32 to a {!Dtype.Bfloat16}, are the target's.
*)

(** {1:wide Integers of 64 bits}

    What a machine whose registers have 32 bits asks of them. *)

val narrower : Ops.t -> Ops.t option
(** [narrower x] is the integer of 32 bits or fewer that [x], of 64, is a cast
    of, if it is one. *)

val decided : Op.t -> int64 -> constant:'a -> other:'a -> 'a option
(** [decided op v ~constant ~other] is what the conjunction, disjunction or
    exclusive or [op] of [other] and [constant], whose value is [v], is without
    being computed: [other] or [constant], or [None] if [v] has both zeros and
    ones or [op] is the exclusive or with ones. [v] is extended by its sign, so
    ones are [-1L] at any width. A constant of 64 bits often has such a half, as
    that of a float64's sign does. *)

val factors : Ops.t -> Ops.t -> (bool * Ops.t * Ops.t) option
(** [factors a b] is [Some (is_signed, a', b')] if [a'] and [b'], of 32 bits at
    most, have the values of [a] and [b], read with a sign iff [is_signed]. The
    product of [a] and [b] is then that of [a'] and [b'], extended to 32 bits
    each by its own type. *)
