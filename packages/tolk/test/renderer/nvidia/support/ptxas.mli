(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The instructions NVIDIA's compiler writes, as {!Tolk.Settle} takes them.

    Those of {!Tolk.Nvidia.rows} are read by its rows. The others have rows
    here, which name the registers of an instruction and no more of it. Their
    times are the table's where tolk has the same part of the processor. Those
    of the registers a warp shares are stated here, as Mesa's compiler has them.
*)

open Tolk

type use
(** The type for how an instruction uses a register. *)

val need : Settle.dependence -> use -> use option -> Settle.need
(** [need] is the table of times. *)

val all_touched : use Settle.touched list
(** [all_touched] is what an instruction of each row here touches. *)

(** The type for what runs after a word. *)
type flow =
  | Goes_on
  | Ends
  | Jumps of int  (** To the word at that byte. *)
  | Calls of int
  | Returns
  | Pads
      (** The word does nothing, and the next one runs. The compiler has
          instructions that never run for it too. *)

type word = {
  text : string;
  own : Nvidia.word option;
      (** The word, where tolk has a row for its instruction. *)
  touched : use Settle.touched;
  is_guarded : bool;  (** Whether a predicate may keep it from running. *)
  flow : flow;
  least : int;  (** The least cycles to the next word. *)
  control : Nvidia.control;
}
(** The type for words. *)

val use_name : use -> string
(** [use_name use] names [use] in a message. *)

val bytes : int
(** [bytes] is the length of a word. *)

val reader : unit -> string -> int -> word option
(** [reader () code at] is the word at the byte [at] of [code], and [None] if it
    is of no row. [reader ()] does once the work that does not depend on the
    word. *)
