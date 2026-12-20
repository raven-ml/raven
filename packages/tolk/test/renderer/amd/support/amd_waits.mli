(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What a listing of AMD's instructions must wait for, on RDNA4.

    It reads the assembler's text, which LLVM writes as {!Tolk.Amd.print} does,
    so LLVM's kernels hold the rules and tolk's are held to them. It shares no
    table and no code with {!Tolk.Amd}.

    The rules, by every path through the listing and round each loop until
    nothing changes:
    - {b Loads.} No instruction reads or writes a register that a load has yet
      to write. A load is over once a wait leaves no more in its counter than
      were counted after it, or none where they end in any order: the scalar
      loads'.
    - {b Scalars.} Once a vector instruction has read a scalar, or the other of
      its even pair, what a scalar instruction then writes to it is read only
      after [sa_sdst], and what a vector one writes is read by a vector one only
      after [va_sdst], or [va_vcc] for [vcc]. A scalar one that writes over it
      has waited itself.
    - {b Products.} No product of matrices takes as a factor the sum of the last
      one, unless a vector instruction came between.
    - {b Barriers.} No load or store of global or shared memory is unfinished at
      a barrier. *)

open Tolk

exception Broken of string
(** Raised on a listing that breaks a rule, naming the two instructions by their
    places, from [0], and their text. *)

type instruction
(** The type for instructions, and for the labels before each. *)

val read : string -> instruction list
(** [read text] is the instructions of [text], which is one of a line each and
    labels.

    Raises [Failure] on a jump to no label. *)

val is_wait : instruction -> bool
(** [is_wait i] is [true] iff [i] does nothing but wait, as [v_nop] does for a
    product. *)

val text : instruction -> string
(** [text i] is the line of [i]. *)

val check : instruction list -> unit
(** [check l] checks [l]. *)

val without : instruction list -> int -> instruction list
(** [without l n] is [l] without the instruction [n]. *)

val bare : instruction list -> instruction list
(** [bare l] is [l] without the instructions that only wait. *)

val lines : instruction list -> Amd.line list
(** [lines l] is [l] as tolk settles it: its labels and its instructions, of
    rows that name the registers each reads and writes. The rows have no words.
*)

val settled : instruction list -> Amd.settled -> instruction list
(** [settled l s] is [l], whose instructions are those of [s] that do not wait,
    with the waits of [s]. *)
