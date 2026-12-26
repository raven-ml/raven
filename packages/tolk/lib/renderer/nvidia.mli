(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** NVIDIA machine code: the instructions kernels use, how long they take, their
    encoding and their text.

    The instructions and their times are those of the compute capabilities 8.0,
    8.6, 8.7 and 8.9 ([sm_80] to [sm_89]).

    NVIDIA does not say how a tensor core rounds. What follows is tolk's own,
    from measurements on an RTX 5000 Ada. One instruction adds [k] products, 8
    or 16, to an entry. Let [u] be [2^-24] if the sum is a float32, and [2^-14]
    if it is a float16. Where the entry is the greatest number added, the core
    drops of each product what is below about [u] times the entry. The core of
    float32 first cuts its factors to 10 bits of fraction.

    A test holds each core to a bound: the result is off by less than [2 k u]
    times the magnitudes of the entry and of the products, those of the cut
    factors for float32, added up. An entry below its type's least normal number
    counts as that number.

    A longer sum goes through one instruction after another, and their losses
    add up: of terms of one sign, it loses more the longer it is. *)

(**/**)

(** {1:rows Rows}

    An instruction is a word of 16 bytes, in which each operand has bits of its
    own ({!Word}). *)

(** The type for operands.

    A source that is not in a register is one of the kernel's constants or an
    immediate. *)
type kind =
  | Rd of int
      (** The general registers written: that many of 32 bits in a row, which
          start at a multiple of it. *)
  | R of int * int
      (** Those read: that many, and the slot that an instruction which computes
          reads them by, from 0 to 2. *)
  | Pd  (** The predicate written. *)
  | P  (** One read. *)
  | Bd  (** The convergence register written. *)
  | B  (** One read, for which threads that parted wait. *)
  | Constant
      (** Bytes of the kernel's first bank of constants, from a multiple of 4.
      *)
  | Bits of int
      (** An integer of that many bits. One of 32 may be given as negative. *)
  | Halves  (** 16 bits, for both halves of a register. *)
  | In_order of string
      (** Which of the sources that the letters name give each of two lanes its
          own half, a bit each. The others give both their low half. *)
  | Signed of int  (** A signed integer of that many bits. *)
  | Signs of string
      (** The sources to negate, a bit each, the lowest first, named as the
          row's documentation names them. *)
  | Sum_signs of string
      (** The same of a sum of integers, where the first two sources cannot both
          be negated. *)
  | Compare
      (** A comparison: [lt] is 1, [eq] 2, [le] 3, [gt] 4, [ne] 5 and [ge] 6. A
          NaN makes these of floats false, and true with 8 more. *)
  | Special  (** A special register, as {!tid}. *)
  | When
      (** 0 for an instruction that runs where the predicate after it holds, and
          1 for one that runs elsewhere. *)
  | Target  (** A label to jump to. *)

(** The type for what an instruction's time depends on: the part of the
    processor that runs it, and how it ends. *)
type time =
  | Alu
  | Fma
  | Wide  (** A product of 32 bits by 32 into 64. *)
  | Half
  | Half_alu
  | Half_f32
  | Product of int
      (** Of a tensor core that reads that many registers of its first factor.
      *)
  | Double
  | Late  (** Takes no fixed time. *)
  | Memory  (** The same, on memory. *)
  | Commit  (** The end of a group of asynchronous copies. *)
  | Barrier
  | Jump
  | Control  (** May stop a thread. *)
  | Sync  (** Names where threads meet. *)

type row = (kind, time) Word.row
(** The type for rows. *)

val rows : unit -> row list
(** [rows ()] is every row. *)

(** {1:listings Listings} *)

(** The type for arguments. The general registers are 0 to 254, and the others
    follow. *)
type arg = Register of int | Immediate of int | Label of int

val zero : int
(** [zero] is the general register that is zero, and that forgets what is
    written to it. *)

val predicate : int -> int
(** [predicate n] is the predicate [n], from 0 to 6. *)

val always : int
(** [always] is the predicate that holds, and that forgets what is written to
    it. *)

val convergence : int -> int
(** [convergence n] is the convergence register [n], from 0 to 15. *)

val tid : int
(** [tid] is the special register of a thread's first index in its block. Those
    of the second and the third follow it. *)

val ctaid : int
(** [ctaid] is that of its block's first index in the grid, and the others
    follow. *)

type line = (kind Word.operand, time Word.code, arg) Listing.line
(** The type for the lines of a listing. *)

(** The type for how an instruction uses a register: the part of the processor
    that reads or writes it, and when. *)
type use =
  | Plain of time  (** A general register of an instruction of that time. *)
  | Flag of time  (** A predicate. *)
  | Guard  (** One that says whether an instruction runs. *)

val touches : line -> use Settle.touched
(** [touches line] is the registers [line] reads and writes, by their numbers,
    and a unit past them for the copies a barrier waits for. A label and a jump
    close ({!Settle.touched}). *)

val need : Settle.dependence -> use -> use option -> Settle.need
(** [need] is the table of times, as {!Settle.settle} takes it.

    Raises [Invalid_argument] on two uses that have no time between them. *)

val raised : int
(** [raised] is the cycles after which a counter is up, from the start of the
    instruction that raises it. *)

val least : time -> int
(** [least time] is the least cycles between an instruction of [time] and the
    one after it, whatever that is. *)

val registers : line list -> int
(** [registers lines] is one more than the highest general register that [lines]
    name, and [0] if they name none. *)

(** {1:settled Settled listings}

    The processor does not see that an instruction needs what an earlier one has
    not done. Each word says which counters it waits for and raises, and how
    long the next one waits after it. *)

type control = {
  cycles : int;  (** From its start to the next word's, at most 15. *)
  yields : bool;
      (** Whether another thread may run in them. In 12 cycles or more none may:
          the next word would start sooner than they say. *)
  waits : int list;
      (** The counters that are to be down before it starts, in order, of a
          thread's six. *)
  written : int option;  (** The one it raises until its result is written. *)
  read : int option;  (** The one it raises until its sources are read. *)
  kept : int list;
      (** The slots whose sources it keeps for the next word, in order. The next
          word must take them, as {!val-kept} says: a source it does not take
          stays, and a later word that names the register by that slot reads
          that old value. *)
}
(** The type for how a word is scheduled. *)

type word = { row : row; args : arg list; control : control }
(** The type for instructions as they are scheduled. *)

(** The type for a kernel's words and the places of its labels. *)
type item = At of int | Word of word

val settle : line list -> item list
(** [settle lines] is [lines] with each word scheduled to wait for those before
    it. A delay past 15 cycles goes on in words that do nothing.

    An instruction that does not take a fixed time raises a counter where a line
    waits for it. Where more than six would be raised, instructions share one,
    and what waits for either waits for both.

    A thread makes its accesses of memory in their order, whatever waits.
    Asynchronous copies are the exception. A barrier waits for those that a
    [ldgdepbar] closes, and the first copy after a barrier, a jump or a label
    follows three loads that no thread makes, as NVIDIA's compiler has it.

    Raises [Invalid_argument] on data, and on two instructions that share a
    register and have no time between them. *)

val delay : int -> control
(** [delay n] is that of a word that waits for nothing, and after which the next
    one starts [n] cycles later. *)

val count : Settle.wait list -> control list
(** [count waits] is, for each line of a settled list, the counters it waits for
    and raises, as {!val-settle} has them. The other fields of each are those of
    [delay 1]. *)

val kept : line -> line -> int list
(** [kept line next] is the slots whose sources [line] keeps for [next], the
    instruction after it, in order: those by which [next] reads the same
    registers and takes what is kept, and which [line] does not write. *)

val assemble : item list -> string
(** [assemble items] is the machine code of [items], a word each, and each label
    that of the word after it.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds or have no encoding: a register that does not start a row
    of as many, an immediate or an offset out of range, or a label too far.
    Raises [Invalid_argument] on a control that has no encoding, and, naming the
    label, if one that an instruction names is not placed, or is placed twice.
*)

val print : item list -> string
(** [print items] is the text of [items], a line each: the instruction, then
    what it waits for, raises and keeps, and its cycles if they are more than
    one. No assembler reads it: NVIDIA has published none for these
    instructions.

    Raises [Invalid_argument], naming the instruction, if its arguments are not
    of its row's kinds. *)

(** {1:reading Reading} *)

val control : string -> int -> control
(** [control code at] is how the word at the byte [at] of [code] is scheduled.
*)

val reschedule : bytes -> int -> control -> unit
(** [reschedule code at c] has the word at the byte [at] of [code] scheduled as
    [c], whatever the word is.

    Raises [Invalid_argument] if [c] has no encoding. *)

val reader : row list -> string -> int -> word option
(** [reader rows code at] is the word at the byte [at] of [code], if it is of
    one of [rows]. A label is the byte of [code] it stands at.

    [reader rows] does once the work that does not depend on the word. *)

(** {1:renderer The renderer} *)

val renderer : Helpers.Target.t -> Renderer.t
(** [renderer target] writes the kernels of an NVIDIA GPU in these instructions.
    They are planned as those that NVIDIA compiles ({!Cuda_plan}), so that a sum
    has the same bits.

    Raises [Failure] if [target] is of another compute capability than those
    above, and [Invalid_argument] if it names none. *)
