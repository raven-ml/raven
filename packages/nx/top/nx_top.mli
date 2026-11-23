(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arrays in the toplevel.

    Linking [nx.top], or [#require "nx.top"] in a toplevel, installs {!Nx.pp} as
    the printer of arrays, so that answers show their values. Where the toplevel
    has the directives [#install_observer] and [#install_wait], as a notebook's
    runner does, it also installs {!observe} and {!wait} with them. *)

val observe : ('v, 's, 'd) Nx.t -> int
(** [observe x] is [1] once [x] has ended and [0] while it lives
    ({!Nx.Prim.dead}). A value's elements never change, so its end is the one
    change a later use of it can see: [observe x] changes exactly when what a
    use of [x] does changes. It reads nothing of [x]'s devices. *)

val wait : unit -> unit
(** [wait ()] is {!Nx.wait_checks}: it raises the oldest failure of the checks
    issued before the call, and returns once each of their failures has raised
    at some wait. Called until it returns after a piece of code, it raises there
    every failure of that code's checks. *)
