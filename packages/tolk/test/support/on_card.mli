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

    Skips the running test ({!Windtrap.skip}), naming {!file}, if an earlier run
    left its listing there: that kernel stopped the GPU, and no other is sent to
    it until someone has seen to it and deleted the file.

    If [f] raises {!Rig.Lost}, it ends the process, and windtrap fails the test
    by its name and runs the next in a new process, which opens the GPU anew.
    The listing stays unless the loss was a bad address. It stays too where [f]
    passes the test's time limit, or the process ends in [f]. *)
