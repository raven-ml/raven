(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Device memory held during and after a call. *)

val device : Rig.t
(** [device] is the software device the counts read. Its bytes are counted as
    differences across a call, so values other suites place there do not count.
*)

module On : Nx.Devices
(** [On] is the set of {!device} alone. *)

val settled : Rig.t -> int
(** [settled d] is the bytes [d] holds after four rounds of collection, each
    waiting for submitted work and returning cached memory. A chain of
    finalisers can release a buffer one round late. *)

val settled_all : Rig.t list -> int list
(** [settled_all ds] measures {!settled} on each device in [ds], in order,
    sharing the four collections. *)

val with_budget : Rig.t list -> extra:(Rig.t -> int) -> (unit -> 'a) -> 'a
(** [with_budget ds ~extra f] calls [f ()] with each device [d] in [ds] allowed
    [extra d] bytes above its {!settled_all} count. It restores the previous
    budgets even if setting a budget or calling [f] raises. *)

val held : (unit -> 'a) -> int
(** [held f] calls [f ()] twice. It is the increase in {!settled} bytes on
    {!device} from the first return to the second. It keeps [f] and both results
    live through the last count. *)

val peak : Rig.t -> (unit -> 'a) -> 'a * int * Rig.Profile.event list
(** [peak d f] is the result of [f ()], the largest increase in [d]'s recorded
    allocations over its {!settled} count beforehand, and the events
    {!Rig.Profile.take} recorded.

    Raises [Invalid_argument] for {!Rig.host}, whose heap allocations have no
    such events. *)
