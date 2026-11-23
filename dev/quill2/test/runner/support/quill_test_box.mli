(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A mutable integer that the walk cannot read, and work in flight.

    A box reaches a weak array, so only {!observe} tells whether it changed. *)

type t
(** The type for boxes. *)

val make : int -> t
(** [make n] is a box holding [n]. *)

val get : t -> int
(** [get b] is what [b] holds. *)

val set : t -> int -> unit
(** [set b n] makes [b] hold [n]. *)

val observe : t -> int
(** [observe b] is the number of {!set}s [b] has had.

    Raises [Invalid_argument] if [b] is not a value {!make} returned, which only
    a caller that breaks the type system can give it. *)

val local : unit -> int
(** [local ()] reads a domain-local value whose key this library made when it
    initialized, after a number of others. *)

val later : (unit -> unit) -> unit
(** [later f] runs [f] at the next {!wait}. *)

val wait : unit -> unit
(** [wait ()] runs the functions given to {!later} since the last wait, in
    order, and raises the first exception one raised, once all ran. *)
