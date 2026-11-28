(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Values installed as observers and waits that are not.

    Initializing this module installs each with [#install_observer] or
    [#install_wait] when the toplevel has those directives, in the order below.
*)

type 'a box
(** The type for boxes. *)

val of_int : int -> int
(** [of_int n] is [n]. Its argument is not of an abstract type. *)

val of_int_box : int box -> int
(** [of_int_box b] is [0]. It takes boxes of [int] alone. *)

val count : int
(** [count] is [0], which is no function. *)

val first : 'a box -> int
(** [first b] is [0], an observer of boxes. *)

val second : 'a box -> int
(** [second b] is [0], another observer of boxes. *)

val until : int -> unit
(** [until n] does nothing. It takes an [int]. *)
