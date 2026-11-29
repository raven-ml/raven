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

val all : unit -> t list
(** [all ()] are the boxes {!make} returned, the latest first. *)

val local : unit -> int
(** [local ()] reads a domain-local value whose key this library made when it
    initialized, after a number of others. *)

val later : (unit -> unit) -> unit
(** [later f] runs [f] at a later {!wait}. *)

val wait : unit -> unit
(** [wait ()] runs the functions given to {!later} and not yet run, in order,
    until one raises, and raises its exception: the functions after it run at
    the next wait. Each failure raises at one wait, oldest first. *)

val hold : signal:string -> until:string -> unit
(** [hold ~signal ~until] makes the next {!held} write a byte to the file
    [signal], then read one from the file [until]. *)

val held : unit -> unit
(** [held ()] does what the last {!hold} asked for, once, and nothing otherwise.
    The runner calls it before each phrase is typed. *)

type sealed = Secret.t
(** The type for values of the library's private module [Secret], which code
    outside the library cannot name or see through. *)

val seal : int -> sealed
(** [seal n] is a value of {!sealed}. *)

type inner = Quill_test_inner.t
(** The type for values of the private module of quill_test_inner, a library
    that code linking this one reaches only through it. *)

val inner : int -> inner
(** [inner n] is a value of {!type-inner}. *)
