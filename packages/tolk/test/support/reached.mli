(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the threads of a GPU's program reach, without a GPU.

    A wrong address may stop a GPU, so a law on where a program's threads load
    and store is to be checked first. A module for each set of instructions runs
    the words that the GPU would: what they compute on integers and booleans, by
    which a thread finds its addresses and its way. This one holds what those
    share.

    Barriers are not seen. That a program whose threads meet at one runs only
    where all of a workgroup's enter it rests on {!Tolk.Isa.t.joins} alone. *)

open Tolk

(** The type for the memories that threads share: the GPU's, and a workgroup's.
*)
type space = Global | Shared

type access = {
  space : space;
  writes : bool;
  at : int;  (** The address of its first byte. *)
  bytes : int;
}
(** The type for a load or a store. *)

val refuse : ('a, unit, string, 'b) format4 -> 'a
(** [refuse fmt ...] raises [Failure] with the message. *)

val low : int -> int
(** [low x] is the low 32 bits of [x]. *)

val signed : int -> int
(** [signed x] is the low 32 bits of [x] as a signed integer. *)

(** {1:programs Programs} *)

val binary : Ops.t -> string
(** [binary prg] is the object of the {!Op.Program} [prg]. *)

val arguments :
  argument:(Ops.t -> int) -> bytes:int -> Ops.t -> int -> int option
(** [arguments ~argument ~bytes prg at] is the 4 bytes at [at] of the arguments
    of [prg], which take [bytes], each parameter [p] being [argument p], laid as
    {!Tolk.Renderer.Tiny_elf.layout} says. It is [None] past them. *)

val indices : Ops.t -> int array list * int array list
(** [indices prg] is the indices of the workgroups of [prg], and those of the
    threads of one, along three axes, the first fastest. *)

val follow : (int -> int option) -> unit
(** [follow step] runs the word at the byte [0], then the one at [step at] after
    the one at [at], until that is [None].

    Raises [Failure] past a million words. *)
