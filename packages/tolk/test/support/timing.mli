(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What a settled kernel must keep.

    The checks read the words of a kernel, by every path through it and round
    each loop until nothing changes. They share the set's table of times with
    {!Tolk.Settle}, and no code:
    - {b Times.} An instruction starts after each earlier one that shares a unit
      with it by the cycles the table says and, where the table says so, after
      that one is done: after it waits for a counter that one raises.
    - {b Counters.} A counter is up some cycles after the instruction that
      raises it starts. One that waits for it sooner does not wait for that
      instruction.
    - {b Least cycles.} Some instructions take some, whatever follows. *)

open Tolk

exception Broken of string
(** Raised on a kernel that breaks one of these, naming the two words, counted
    from [0], and their text. *)

type 'use word = {
  text : string;
  touched : 'use Settle.touched;
  least : int;  (** The least cycles that it may take. *)
  cycles : int;  (** From its start to the next word's. *)
  waits : int list;  (** The counters it waits for. *)
  written : int option;  (** The one it raises until its result is written. *)
  read : int option;  (** The one it raises until its sources are read. *)
  next : int list;  (** The words that may run after it. *)
}
(** The type for words as they are scheduled. *)

val check :
  raised:int ->
  need:(Settle.dependence -> 'use -> 'use option -> Settle.need) ->
  'use word array ->
  unit
(** [check ~raised ~need words] checks [words], of which the first runs first. A
    counter is up [raised] cycles after its instruction starts. *)

(** {1:nvidia NVIDIA} *)

val text : Nvidia.word -> string
(** [text w] is the instruction of [w], but for how it is scheduled. *)

val check_controls : (Nvidia.word option * Nvidia.control) array -> unit
(** [check_controls words] checks what the words of a kernel, in order, say of
    themselves beside their waits: that no other thread may run in a delay of 12
    cycles or more, and that a word keeps no source that it writes or that the
    next word does not take. A word that is [None] keeps and takes none. *)

val nvidia : ?rows:Nvidia.row list -> registers:int -> string -> unit
(** [nvidia ~registers code] checks the words of [code], of the instructions
    [rows], which default to {!Nvidia.rows}, with {!check_controls}, and that
    they name no more than [registers] general registers.

    Raises [Failure] on a word of no row. *)
