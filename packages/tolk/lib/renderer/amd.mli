(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** AMD's machine instructions, for RDNA4.

    The instructions that kernels are written with, what each waits for, their
    words and their text. They are those of [gfx1200] and [gfx1201], in waves of
    32 threads.

    A scalar is one value for the wave. A vector is one for each thread, and the
    mask says which threads compute. Products of matrices compute in every
    thread, and what moves one thread's value moves it, whatever the mask says.
*)

(**/**)

(** {1:rows Rows}

    An instruction is a word of 4, 8 or 12 bytes, in which each operand has bits
    of its own ({!Word}), and 4 more for a literal.

    A float of 16 bits is computed into the low half of a register, whose high
    half stays as it was.

    A product of matrices adds its terms to an integer exactly. The manual does
    not say how it rounds a float. The one GPU measured, a gfx1201, adds the
    terms four at a time, in order, and rounds after each four, a bfloat16
    toward zero. Tolk counts on less, with a margin over what was measured: an
    entry is off by less than [21 * 2^-23] of the sum of its terms' magnitudes
    if it is a float32, [5 * 2^-10] if a float16 and [5 * 2^-7] if a bfloat16,
    where a factor or a sum below its type's least normal number counts as that
    number.

    An access to a thread's frame may start at any of its elements, however many
    it takes. The manual asks for an offset that is a multiple of the access's
    size. LLVM 22 does not keep to that, and a gfx1201 ran such accesses of 4, 8
    and 16 bytes. *)

(** The type for operands. Those with a count are that many registers of 32 bits
    in a row. Scalars start at a multiple of their count, or of 4 for more. *)
type kind =
  | Vd of int  (** The vectors written. *)
  | Vsum of int
      (** The sum that a product of matrices is added to and written over. *)
  | V of int  (** Vectors read. *)
  | Sd of int  (** The scalars written. *)
  | S of int  (** Scalars read. *)
  | Maskd  (** The mask written: a scalar, or {!null}. *)
  | Mask  (** A mask read. *)
  | Src of int
      (** A source of a vector line: vectors, scalars, or a constant. An
          instruction reads no more than two scalars and literals. *)
  | Negated of int
      (** The same, of a float whose opposite the instruction takes. *)
  | Ssrc of int  (** Scalars, or a constant. *)
  | Base
      (** The address in two scalars that a scalar load starts from. The load
          ignores its two low bits, or the lowest alone if it reads 16 bits, and
          none if 8; and those of its offset alike. *)
  | Literal of int
      (** An integer of that many bits. One of 32 may be given as negative. *)
  | High_half
      (** The high 32 bits of a float64 whose low ones are zeros. From 1 to 64
          they have no text. *)
  | Displacement  (** A number of bytes, from 0. *)
  | Offset of { signed : bool; after : string }
      (** The same beside an address, with the text before it. It may be
          negative if [signed]. *)
  | Factor of int  (** The vectors of a factor of a product of matrices. *)
  | Signed_factors
      (** Which factors of 8-bit integers are signed: 1 for the first, and 2 for
          the second. *)
  | Count  (** How many a wait leaves unfinished. *)
  | Waited
      (** The results that an [s_wait_alu] waits for: the fields of them that
          are zeros. *)
  | Target  (** A label to jump to. *)

(** The type for what the time of an instruction depends on: what of the
    processor runs it, or what it does there. *)
type time =
  | Scalar
  | Vector
  | Product  (** Of matrices. *)
  | Scalar_load
  | Load  (** Of global memory or the frame. *)
  | Store
  | Shared  (** A load or a store of shared memory. *)
  | Barrier
  | Jump
  | Wait  (** Waits for other instructions, and {!val-settle} writes it. *)
  | Control

type row = (kind, time) Word.row
(** The type for rows. *)

val rows : unit -> row list
(** [rows ()] is every row. *)

(** {1:listings Listings} *)

(** The type for arguments. *)
type arg =
  | Register of int
      (** A register, or the first of some, by the number that a source names it
          by. The scalars are 0 to 105. *)
  | Immediate of int  (** A source that is an integer is one from -16 to 64. *)
  | Real of float
      (** 0.5, 1, 2, 4 and their negations, of the source's type. *)
  | Label of int

val vector : int -> int
(** [vector n] is the vector [n], from 0 to 255. *)

val vcc : int
(** [vcc] is two scalars past the others. The first may be a mask, and the
    second may not. *)

val ttmp : int -> int
(** [ttmp n] is the scalar [n], from 0 to 15, of those that the system sets
    before a kernel starts. A kernel only reads them. *)

val null : int
(** [null] is the scalar that is zero, and that forgets what is written to it.
*)

val m0 : int
(** [m0] is one more scalar, for scalar lines to write. *)

val exec : int
(** [exec] is the mask of the threads that compute. *)

type line = (kind Word.operand, time Word.code, arg) Listing.line
(** The type for the lines of a listing. *)

val vectors : line list -> int
(** [vectors lines] is one more than the highest vector that [lines] name, and
    [0] if they name none. *)

(** {1:settling Settling}

    The processor does not see every register that an instruction needs and an
    earlier one has yet to write:
    - {b Loads.} What a load writes is there once a counter of unfinished loads
      is down. Global memory and the frame have one, shared memory another and
      the scalar loads a third, whose loads may end in any order.
    - {b Scalars.} Once a vector line has read a scalar, what is then written to
      it, or to the other of its even pair, may not be seen: by vector and
      scalar lines if a scalar line writes it, and by vector lines if a vector
      line does.
    - {b Sums.} A product of matrices that takes the last one's sum as a factor
      starts too soon, unless another vector line comes between. *)

type settled =
  | Settled of line list
      (** The type for listings whose lines wait for those before them, by lines
          that do nothing else. *)

val settle : line list -> settled
(** [settle lines] is [lines] with the instructions that wait between them, so
    that no line reads or writes a register too soon, whichever way the kernel
    came to a label.

    A barrier waits for every load and store before it. A thread's own accesses
    to one address keep their order, in global memory, in the frame and in
    shared memory. Scalar loads keep none: nothing waits for a store to memory
    that one reads.

    A jump reaches 2{^ 15} words either way. One to a label farther goes to a
    jump that [settle] adds on its way, which no other line runs into.

    Raises [Invalid_argument] if a line waits already. *)

(** {1:words Words} *)

val assemble : settled -> string
(** [assemble (Settled lines)] is the machine code of [lines], and each label is
    that of the instruction after it.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds or have no encoding: registers that do not start where as
    many may, a constant, an offset or a label out of range, more scalars than a
    vector line reads, or a product of matrices written over what it reads, but
    for the whole of the sum it adds to. Raises [Invalid_argument], naming the
    label, if one that an instruction names is not placed, or is placed twice.
*)

val print : line list -> string
(** [print lines] is the text of [lines], a line each. LLVM's assembler reads it
    as the words of {!assemble}, but for a literal that a source could name as a
    constant, which it makes that constant.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds. *)

val reader : row list -> string -> int -> (row * arg list) option
(** [reader rows code at] is the instruction at the byte [at] of [code] and its
    arguments, if it is of one of [rows]. A label is the byte of [code] it
    stands at.

    [reader rows] does once the work that does not depend on the code. *)

(** {1:renderer The renderer} *)

val renderer : Helpers.Target.t -> Renderer.t
(** [renderer target] writes the kernels of an AMD GPU in these instructions.
    They are planned as those that comgr compiles ({!Amd_plan}), in the lanes
    whose values fit a thread's 256 registers ({!Renderer.t.thread_registers}):
    a sum that comgr's unrolls past them adds its terms in another order.

    A value that every thread of a workgroup computes alike ({!Uniform}) is in
    scalars where scalar instructions compute it, and any other in vectors.

    Raises [Failure] if [target] is neither a [gfx1200] nor a [gfx1201]: its
    vendor's compiler can still compute what this renderer can't. *)
