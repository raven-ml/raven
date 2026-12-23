(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The memory that the threads of a program in AMD's instructions reach
    ({!Reached}).

    A word is run by a wave: 32 threads at most, which share the scalars, and of
    which those run whose bit of [exec] is set.

    It takes each row to do what its name says. That the words are those rows
    rests on [encodings.txt], and what a row does on [test_rows], which runs it
    on a GPU. Waves run one by one: whether one waits for another's store, or a
    word for the one before it, is not seen here ({!Amd_waits}). *)

open Tolk

val threads : argument:(Ops.t -> int) -> Ops.t -> Reached.access list list
(** [threads ~argument prg] is what each thread of a launch of [prg], a program
    in {!Tolk.Amd}'s instructions, loads and stores, in its order. [argument] is
    the value of each of [prg]'s parameters: a buffer's address, or a scalar's
    integer. A load to scalars is of each thread that runs then, or of the
    wave's first if none does.

    A wave starts with what {!Rig_amd_abi.Code_object.of_code} says, and nothing
    else is known in its registers.

    Raises [Failure], naming the word, if an address, a jump or the threads that
    run depend on what is not known: a float, what the kernel loads from global
    or shared memory, or a register that nothing wrote. Raises it too on what
    the object does not allow for: a vector register, shared memory or a
    thread's own past those it states, more threads than its registers leave
    room for, or a bit of [exec] past the threads that started. And it raises if
    a wave runs a million words. *)
