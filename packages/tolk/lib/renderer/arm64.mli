(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** arm64 machine code: the instructions host kernels use, their encoding and
    their text.

    The instructions are those of every arm64 processor, and those of four
    features: the ones on floats of 16 bits but loads, stores and conversions to
    other floats ([fp16]), [sdot] and [udot] ([dotprod]), [usdot] and [smmla]
    ([i8mm]), and Apple's matrix unit ([amx]). *)

(**/**)

(** {1:rows Rows}

    An instruction is a word of 32 bits, in which each operand has bits of its
    own. Operands hold the place of their lowest bit. *)

(** The type for where the number of a vector's element stands. *)
type index =
  | Imm5  (** From bit 16, above a one that tells the element's width. *)
  | Imm4  (** From bit 11. *)
  | Hlm
      (** At bits 11, 21 and 20. The register of an element of 16 bits is one of
          the first sixteen. *)

(** The type for immediates. *)
type immediate =
  | Uint of int * int  (** An integer of that many bits, and its place. *)
  | Arith  (** 12 bits, or 12 bits times 4096. *)
  | Logical of int
      (** An integer of 32 or 64 bits made of one run of ones, rotated, in each
          of its elements of 2, 4, 8, 16, 32 or 64 bits. *)
  | Halfword of int
      (** The bits under a constant's 16, for a register of that width: 0, 16,
          32 or 48. *)
  | Scale  (** The left shift of an index. *)
  | Lsl of int  (** The count of a left shift of a register of that width. *)
  | Shl of int  (** The same for a vector's elements. *)
  | Shr of int  (** Of a right shift of them, from 1. *)
  | Byte  (** 8 bits. *)
  | Cond
      (** A condition by its number: [eq] is 0, [ne] 1, [hs] 2, [lo] 3, [mi] 4,
          [pl] 5, [ge] 10 and [lt] 11. *)
  | Cond_not  (** The same, in whose place the inverse stands. *)

(** The type for the distance to a label, in instructions. *)
type distance =
  | Imm26  (** 26 bits from bit 0, which reach 128 MiB. *)
  | Imm19  (** 19 bits from bit 5, which reach 1 MiB. *)

(** The type for operands. *)
type operand =
  | R of int * int
      (** A general register of 32 or 64 bits, and its place. Writing 32 zeroes
          the upper half. *)
  | Sp of int  (** The same of 64 bits, or the stack pointer. *)
  | V of (int * int) * int
      (** A vector register, and its place: the bits of its elements, then those
          of all it holds. Where the two are equal it is one float, or bits. *)
  | Lane of int * int * index
      (** An element of a vector register: its bits, the register's place and
          the element's. *)
  | M of int
      (** Memory of that many bits, at a base and a displacement or an index. *)
  | Imm of immediate
  | Target of distance  (** The label a jump goes to. *)

type row = (operand, int) Listing.row
(** The type for rows. A row's code is its word without its operands. *)

val rows : row list
(** [rows] is every row. *)

(** {1:listings Listings}

    A conditional jump reaches 1 MiB. In a listing of 2{^ 18} lines or more,
    each becomes the inverse jump over a [b], to a new label after it. *)

(** The type for what an address adds to its base. *)
type offset =
  | Disp of int  (** Bytes. *)
  | Index of int * int
      (** A general register, times 1 or the bytes of the access. *)

type address = { base : int; offset : offset }
(** The type for addresses. The base may be the stack pointer. *)

(** The type for arguments. A general register is its number, from 0 to 30; the
    stack pointer is 31, and a vector register is 32 more than its own. *)
type arg =
  | Register of int
  | Element of int * int  (** A vector register and the number of a lane. *)
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, int, arg) Listing.line
(** The type for the lines of a listing. *)

val assemble : line list -> string
(** [assemble lines] is the machine code of [lines]: the bytes LLVM's assembler
    gives {!print}'s text.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds or have no encoding: the register x18, which the system
    may change, a lane, an immediate, a scale or a displacement out of range, or
    a jump past 128 MiB. Raises [Invalid_argument], naming the label, if a label
    a jump goes to is not placed, or is placed twice. *)

val print : line list -> string
(** [print lines] is the text of [lines], in the syntax LLVM's assembler reads,
    a line each. It names the matrix unit's operations [amx.fma32] and the like,
    which that assembler does not read.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds. *)
