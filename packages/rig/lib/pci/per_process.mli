(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Values of the process.

    A child of [fork] inherits every value as its parent had it at the fork: a
    lock that another thread of the parent held stays held, and a table that one
    was changing stays half changed. A per-process value is made anew in the
    child, from what of the parent's crosses a fork, which its maker states. *)

type 'a t
(** The type for values of which each process has its own. *)

val make : ('a option -> 'a) -> 'a t
(** [make f] is a value that each process makes at its first {!get}: with
    [f None], or [f (Some v)] in a child of [fork], [v] the value of the nearest
    ancestor that made one.

    [f] takes no lock of [v], and reads of [v] only what one store changes. Two
    threads may each call [f] at once, and one result is dropped, so [f] takes
    nothing that must be given back. *)

val get : 'a t -> 'a
(** [get x] is this process's value of [x]. It takes no lock.

    A process is known by its pid, which names it only while it lives: in a fork
    tree whose pids wrap, a descendant given the pid of an ancestor that died
    takes the ancestor's value. *)
