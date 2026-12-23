(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The memory that a kernel's threads reach, read from its machine code.

    A launch at a wrong address may stop the GPU. This runs, without one, the
    words that the GPU would: what they compute on integers and predicates, by
    which a thread finds its addresses and its way.

    It takes each row to do what its name says. That the words are those rows
    rests on [encodings.txt], and what a row does on [test_rows], which runs it
    on a GPU. Threads run one by one: whether one waits for another's store, or
    a word for the one before it, is not seen here ({!Tolk.Nvidia.val-settle}).
*)

open Tolk

type space =
  | Global
  | Shared  (** A block's memory, whose addresses start at [0]. *)

type access = {
  space : space;
  writes : bool;
  at : int;  (** The address of its first byte. *)
  bytes : int;
}
(** The type for a load or a store. *)

val threads : argument:(Ops.t -> int) -> Ops.t -> access list list
(** [threads ~argument prg] is what each thread of a launch of [prg], a program
    in {!Tolk.Nvidia}'s instructions, loads and stores, in its order. [argument]
    is the value of each of [prg]'s parameters: a buffer's address, or a
    scalar's integer.

    Raises [Failure], naming the word, if an address, a jump or a guard depends
    on what is not known: a float, or what the kernel loads from global or
    shared memory. Raises it too on what the object does not allow for: a
    register or shared memory past those it states. And it raises where threads
    would wait for one that never comes: a convergence register taken while it
    keeps a meeting, or a thread that ends before one it is to come to, or that
    runs a million words. *)
