(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Runs on a GPU that a kernel may stop. *)

val file : string
(** [file] is [on_card.txt] in {!Tolk.Helpers.cache_dir}, the same for every
    suite of this user and outside the build directory, where dune would delete
    it. It holds the listing of the kernel that runs, and is empty after a run
    unless its kernel hung or reset the GPU. *)

val run : listing:string -> (unit -> 'a) -> 'a
(** [run ~listing f] is [f ()], a run of the kernel [listing] on a GPU, once no
    other process has one.

    If an earlier run left its listing in {!file}, that kernel never ended, and
    no other is sent to the GPU until someone has seen to it and deleted the
    file. The first test of a process to find one fails, naming the file, and
    those after it skip ({!Windtrap.skip}). The kernel of a run still alive is
    waited for.

    If [f] raises {!Rig.Lost}, it ends the process, and windtrap fails the test
    by its name and runs the next in a new process, which opens the GPU anew. On
    Windows, where windtrap runs every test in one process, the run ends there.
    The listing stays unless the loss was a bad address. It stays too where [f]
    passes the test's time limit, or the process ends in [f].

    [f] calls no [run], and one domain at a time does. *)

val between : (unit -> 'a) -> 'a
(** [between f] is [f ()], work on a GPU outside a {!run}, such as making a
    buffer. If [f] raises {!Rig.Lost}, it ends the process as {!run} does, and
    says that the kernel launched before is the suspect: a GPU may report a
    fault after the launch that made it. *)
