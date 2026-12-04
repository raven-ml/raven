(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arrays in the toplevel.

    Linking [nx.top], or [#require "nx.top"] in a toplevel, installs {!Nx.pp} as
    the printer of arrays, so that answers show their values. Where the toplevel
    has the directives [#install_observer] and [#install_wait], as a notebook's
    runner does, it also installs {!observe}, {!observe_devices} and {!wait}
    with them, and links [rig.top], which installs {!Rig_top.observe}. *)

val observe : ('v, 's, 'd) Nx.t -> int
(** [observe x] is [1] once [x] has ended and [0] while it lives
    ({!Nx.Prim.dead}). A value's elements never change, so its end is the one
    change a later use of it can see: [observe x] changes exactly when what a
    use of [x] does changes. It reads nothing of [x]'s devices. *)

val observe_devices : 'd Nx.Devices.t -> int
(** [observe_devices s] is the number of changes of [s]'s devices
    ({!Nx.module-Devices.to_list}) that {!Rig_top.observe} sees: the times each
    one's budget changed, and one for each that is lost. A set's devices and
    kernels are fixed when {!Nx.val-devices} mints it, so its devices' state is
    its own. The number grows whenever a device's budget or loss changes, and a
    budget set back to an earlier value counts as a change. It reads nothing of
    the devices' memory. *)

val wait : unit -> unit
(** [wait ()] is {!Nx.wait_checks}: it raises the oldest failure of the checks
    issued before the call, and returns once each of their failures has raised
    at some wait. Called until it returns after a piece of code, it raises there
    every failure of that code's checks. *)
