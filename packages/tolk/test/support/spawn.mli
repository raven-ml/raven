(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Child processes in the compiler suites. *)

val children : unit -> int list
(** [children ()] lists this process's children in PID order. Skips the test if
    [pgrep] cannot list them. *)

val idle_workers : unit -> int list
(** [idle_workers ()] is [children ()] after a compile. Fails the test if there
    is no worker to reuse or kill. *)

val kill_children : unit -> unit
(** [kill_children ()] kills and waits for each child of this process. Call it
    where every child is an idle compiler worker. *)

val forbid : unit -> unit
(** [forbid ()] forbids this process to start any other, for the rest of its
    life: on Windows by a job that holds one active process, this one; elsewhere
    by a limit of one process for its user, which already runs more. A suite
    calls it in a process of its own.

    Raises [Failure] if the system refuses the limit. *)

val openat_number : unit -> int option
(** [openat_number ()] is the number of [openat] in Linux's [/proc/PID/syscall],
    or [None] where the system headers give none. *)

val parent_death :
  start:(unit -> unit) ->
  compile:(unit -> unit) ->
  (parent:int ->
  workers:int list ->
  temps:string list ->
  (unit -> unit) ->
  unit) ->
  unit
(** [parent_death ~start ~compile during] forks a parent that starts its workers
    with [start ()], forks a process that keeps their input open, then calls
    [compile ()]. [during ~parent ~workers ~temps check] must call [check ()]
    while the compile is blocked. It kills the parent and checks that the
    workers exit and remove their temporary directories [temps] while the forked
    process lives. *)
