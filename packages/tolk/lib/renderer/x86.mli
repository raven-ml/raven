(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Host kernels as x86-64 machine code.

    {!val-renderer} writes a kernel in the instructions of x86-64-v3, without a
    compiler. *)

val renderer : Helpers.Target.t -> Renderer.t
(** [renderer target] selects a kernel's instructions, encodes them as an ELF
    object of one function, {!Codegen.symbol}, and lists them, in Intel syntax,
    as its source.

    The function is the entry of rig's host kernels, by the calling convention
    of System V on every system: the address of the arguments' bytes, then the
    first iteration to run and the one after the last, which a kernel that does
    not {{!Ops.type-split}run in blocks} ignores. It calls nothing but
    functions at an address ({!Ops.Address}), leaves the control and the status
    of floating point but for its exception flags, writes no memory below the
    stack pointer, and clears the upper halves of the vector registers it used.

    An operation gives the bits {!Ops.exec_alu} does, but for the payload and
    the sign of a NaN that arithmetic or a conversion makes. A selection, a
    negation and a move keep a NaN's bits. A vector holds at most 32 bytes, and
    an operation that has no instruction on vectors runs lane by lane. A table
    of constants stands after the code.

    The renderer raises [Invalid_argument] on a kernel with an operation it has
    no instruction for, naming the operation and its type: custom code, a call
    of a symbol, a call of an address that returns a value, takes a float or
    takes more than six arguments, or a gate around several effects. A kernel
    that calls a body is refused before it ({!Codegen.linearize}).

    Raises [Invalid_argument] if [target]'s architecture ({!Cpu_arch}) is not
    [x86_64]'s of level [x86-64-v3] or more, or disables a feature. *)

(**/**)

(** {1:rows Rows}

    A {e row} is an instruction for one choice of its operands' kinds: what it
    takes, and where each operand stands in its bytes. *)

(** The type for the places of registers in an instruction's bytes. *)
type place =
  | Reg  (** ModRM's [reg]. *)
  | Rm  (** ModRM's [rm]. *)
  | Vvvv  (** VEX's [vvvv]. *)
  | Low  (** The low bits of the opcode. *)
  | Is4  (** The high bits of a last byte. *)
  | Rax  (** None: the operand is [rax]. *)

(** The type for the sizes of immediates. *)
type size =
  | Whole  (** Its width. *)
  | Short  (** One byte where it fits one. *)
  | Arith
      (** One byte where it fits one, and where it does not, an opcode of its
          own beside [rax]. *)
  | Count  (** A shift's count, which has no byte where it is 1. *)

(** The type for operands: their kind, their width in bits and where they stand.
*)
type operand =
  | R of int * place
      (** A general register, of 8, 16, 32 or 64 bits. Writing 32 zeroes the
          upper half of the register, and writing fewer keeps its other bits. *)
  | V of int * place
      (** A vector register, of 128 or 256 bits. Writing 128 zeroes the rest. *)
  | M of int
      (** Memory: ModRM's [rm], with a SIB byte and a displacement. Of 0 bits,
          its address alone, or a label's, by its distance in four bytes. *)
  | Imm of int * size  (** An integer, after the address. *)
  | Target  (** The label a jump goes to: its distance, in four bytes. *)

(** The type for what stands before an opcode. *)
type prefix =
  | Legacy of int
      (** A prefix for operands of 16 bits, REX for those of 64 and for the
          registers it reaches. The integer is their width. *)
  | Vex of { pp : int; map : int; w : bool; l : bool }
      (** VEX, with its fields of these names; [map] is its [mmmmm]. *)

type source = {
  bits : int;
  commutes : bool;
      (** Whether the operand before it may change places with it. *)
}
(** The type for a register operand in ModRM's [rm] that [bits] of memory may
    stand in place of. *)

type row = private {
  name : string;
      (** The mnemonic and the kinds of the operands: ["vaddps ymm, ymm, ymm"].
      *)
  mnemonic : string;
  operands : operand list;  (** In the order of the text. *)
  tied : bool;
      (** Whether the instruction reads its first operand, which it writes. *)
  prefix : prefix;
  opcode : int;  (** Its bytes, the first one highest. *)
  digit : int;  (** ModRM's [reg] where no operand stands there. *)
  reads : source option;
      (** The register that memory may replace ({!on_memory}), if it has one. *)
}
(** The type for rows, one for each instruction and kinds of operands. *)

val rows : row list
(** [rows] is every row on registers, and those that only read or write memory.
*)

val on_memory : row -> row option
(** [on_memory row] is [row] with memory in place of the register that {!row}'s
    [reads] names, if it names one. *)

(** {1:listings Listings}

    A {e listing} is a kernel's instructions, each a row applied to an argument
    for each operand, and the labels its jumps go to. {!assemble} gives its
    bytes and {!print} its text, from the same rows. *)

type address = {
  base : int;
  index : (int * int) option;  (** A register and its scale: 1, 2, 4 or 8. *)
  disp : int;
}
(** The type for addresses: [base + scale * index + disp]. *)

(** The type for arguments. A general register is its number in the instruction
    set, from 0 ([rax]) to 15 ([r15]); a vector register is 16 more than its
    own. *)
type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

(** The type for the lines of a listing. *)
type line =
  | Ins of row * arg list
  | Mark of int  (** The place of a label. *)
  | Data of string  (** Bytes, which no path runs into. *)

val assemble : line list -> string
(** [assemble lines] is the machine code of [lines]. An instruction that has
    several encodings takes the one LLVM's assembler does, with two exceptions.
    A jump always holds its distance in four bytes. An instruction with a VEX
    prefix keeps its row's opcode and the order of its operands, where the
    assembler may change either to shorten the prefix.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds or have no encoding: an index [rsp], a scale or a
    displacement out of range, an immediate that does not fit its width, signed
    or not, or that does not fit it signed where the instruction extends it to
    64 bits. Raises [Invalid_argument], naming the label, if a label a jump goes
    to is not placed, or is placed twice. *)

val print : line list -> string
(** [print lines] is the text of [lines], in the Intel syntax LLVM's assembler
    reads, a line each.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds. *)
