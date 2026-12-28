(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** riscv64 machine code: the instructions host kernels use, their encoding and
    their text.

    The instructions are those of every processor that runs a Linux
    distribution, RV64GC, and those of seven extensions:
    - [Zba]: an index times 2, 4 or 8 added to a base;
    - [Zbb]: integers of 8 and 16 bits extended, the least and the greatest of
      two, and a rotation by a constant;
    - [Zfhmin]: floats of 16 bits loaded, stored, moved and converted, and
      [Zfh]: computed;
    - [V]: vector registers, whose lanes [Zvfhmin] converts to and from floats
      of 16 bits and [Zvfh] computes in them.

    None is a compressed one. *)

(**/**)

(** {1:rows Rows}

    An instruction is a word of 32 bits, but [lla], which is two. Each operand
    has bits of its own in it. Operands hold the place of their lowest bit. *)

(** The type for what an access adds to its base. *)
type access =
  | Load  (** A displacement from -2048 to 2047. *)
  | Store  (** The same, in two parts. *)
  | Unit_stride  (** Nothing: lanes are in turn from the base. *)

(** The type for immediates. *)
type immediate =
  | Uint of int * int  (** An integer of that many bits, and its place. *)
  | Sint of int * int  (** The same, signed. *)
  | Rounding  (** How to round: [1], toward zero ([rtz]). *)
  | Vtype
      (** What the instructions on vectors that follow take their registers for:
          in bits 0 to 2, [0] for lanes in a whole register and [7] for lanes of
          32 bits at most in half of one; in bits 3 to 5 the base-2 logarithm of
          a lane's bytes; in bits 6 and 7 ones: the lanes past the last, and
          those a mask leaves out, are left to chance. *)

(** The type for the distance to a label. *)
type distance = Branch  (** 4 KiB. *) | Pcrel  (** 2 GiB. *)

(** The type for operands. *)
type operand =
  | X of int  (** A general register, of 64 bits, and its place. *)
  | F of int  (** A register of floats. *)
  | V of int  (** A vector register. *)
  | V0  (** The vector register [v0], a mask. *)
  | M of access  (** Memory. *)
  | Imm of immediate
  | Target of distance  (** A label, to jump to or whose address to take. *)

type row = (operand, int) Listing.row
(** The type for rows. A row's code is its word without its operands. *)

val rows : unit -> row list
(** [rows ()] is every row. *)

(** {1:listings Listings}

    A conditional jump reaches 4 KiB. One whose label would be that far or
    farther, were every conditional jump written so, becomes the inverse jump to
    a new label after it, over a jump to the address of its own, which it writes
    into [t6]. Bytes right after a label start at a multiple of 8 from the first
    instruction, after zeros if need be. *)

type address = { base : int; disp : int }
(** The type for addresses: a general register, and bytes from it. *)

(** The type for arguments. A general register is its number, from 0, which is
    zero, to 31; a register of floats is 32 more than its own, and a vector
    register 64 more. *)
type arg =
  | Register of int
  | Memory of address
  | Immediate of int64
  | Label of int

type line = (operand, int, arg) Listing.line
(** The type for the lines of a listing. *)

val assemble : line list -> string
(** [assemble lines] is the machine code of [lines]: the bytes LLVM's assembler
    gives {!print}'s text, with neither relaxation nor compression.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds or have no encoding: the registers [gp] and [tp], which
    the system reads, an immediate or a displacement out of range, a vector
    register written over one it must be apart from, the mask [v0] as another
    operand of what reads it, or a jump to an odd distance. Raises
    [Invalid_argument], naming the label, if a label an instruction names is not
    placed, or is placed twice. *)

val print : line list -> string
(** [print lines] is the text of [lines], in the syntax LLVM's assembler reads,
    a line each, with the registers' names in the calling convention.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds. *)

(** {1:lanes Lanes} *)

val lanes_read : Ops.t -> (int * int) option
(** [lanes_read u] is how many lanes the instruction [u] of a kernel computes or
    reads, and what they are to be taken for ({!Vtype}), or 0 if it does the
    same for every type. It is [None] if [u] is on no lanes, as a move of a
    whole register, which needs some type to be set all the same.

    Raises [Invalid_argument], naming the instruction, if it is on lanes and
    does not say how many. *)

(** {1:renderer Renderer} *)

val renderer : Helpers.Target.t -> Renderer.t
(** [renderer target] is the renderer of kernels for a riscv64 host in these
    instructions ({!Lines.renderer}). Those of an extension are selected where
    the target has it ({!Cpu_arch.has_feature}). A vector holds as many bytes as
    the target's registers ({!Cpu_arch}), and never takes a group of them; a
    kernel without [V] computes every lane alone. No kernel writes [gp] or [tp],
    which are the system's.

    Raises [Invalid_argument] if [target] is another machine's, and
    {!Renderer.Uncomputable} if its processor lacks [m], [a], [f] or [d]. *)
