(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The directives [#install_observer], [#install_instances] and
    [#install_wait], and what they installed.

    Initializing this module adds the directives to the toplevel, so that they
    exist before a [LIB.top] linked after this library initializes and calls
    them. A directive resolves its path and checks the value's type when it
    runs, and installs the value once it has read it: a value whose reading
    raises is not installed. Until {!start}, a failure is kept for {!start} to
    report and the value is read later, since it may belong to a module still
    initializing. From {!start} on, the value is read at once and a failure
    raises [Location.Error], which fails the cell that ran the directive. *)

val start : unit -> string list
(** [start ()] reads and installs the values the directives named so far, and is
    the failure of each directive that ran before, in order. Call it once, after
    every library linked into the runner has initialized. *)

(** {1:state State} *)

type state
(** The type for the observers, instances and waits installed. *)

val save : unit -> state
(** [save ()] is what is installed now. *)

val restore : state -> unit
(** [restore s] makes [s] what is installed. *)

val waits : state -> Path.t list
(** [waits s] are the paths of the functions of [s]'s waits. *)

val wait : unit -> (unit -> unit) list
(** [wait ()] are the functions of the waits installed, in the order they were.
*)
