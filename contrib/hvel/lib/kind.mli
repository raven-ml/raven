(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The kinds of objects: the blades their numbers belong to, the arguments that
    functions take, and what the kinds share.

    Below, [by] and [f] name the public function on whose behalf a value here
    runs. [f] is its path in {!Hvel}, as ["Line.move"], and its messages start
    with ["Hvel.Line.move: "]. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val invalid_argf : ('a, Format.formatter, unit, 'b) format4 -> 'a
(** [invalid_argf fmt …] raises [Invalid_argument] with the message. *)

(** {1:kinds Kinds} *)

type t
(** The type for kinds: a name for messages, and the blade of each place of the
    last axis. *)

val number : t
(** A number has no axis of its own. *)

val point : t
val vector : t
val line : t
val plane : t
val sphere : t
val circle : t
val quaternion : t
val motion : t
val twist : t

val turn : t
(** Three numbers read as an angular velocity, or as the direction of a line
    through the origin. *)

val shift : t
(** Three numbers read as a velocity. *)

val axes : Algebra.basis
(** The blades of a vector's numbers. *)

(** {1:arguments Arguments}

    Each function checks that every argument has the last axis of its kind and
    that their batches broadcast, and raises [Invalid_argument] in the name of
    [f] otherwise. The results are the arguments, which may then be read any
    number of times: a donated argument is lent until the call ends. *)

val one : string -> t * ('b, 'd) x -> ('b, 'd) x
val two : string -> t * ('b, 'd) x -> t * ('b, 'd) x -> ('b, 'd) x * ('b, 'd) x

val three :
  string ->
  t * ('b, 'd) x ->
  t * ('b, 'd) x ->
  t * ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x * ('b, 'd) x

val four :
  string ->
  t * ('b, 'd) x ->
  t * ('b, 'd) x ->
  t * ('b, 'd) x ->
  t * ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x * ('b, 'd) x * ('b, 'd) x

val several : string -> (t * ('b, 'd) x) list -> ('b, 'd) x list

(** {1:numbers Numbers} *)

val part : int -> int -> ('b, 'd) x -> ('b, 'd) x
(** [part i j x] is the places from [i] to [j - 1] of [x]'s last axis. *)

val item : int -> ('b, 'd) x -> ('b, 'd) x
(** [item i x] is the place [i] of [x]'s last axis, without the axis. *)

(** {1:elements Elements} *)

val read : t -> ('b, 'd) x -> ('b, 'd) Algebra.t
(** [read kind x] is {!Algebra.read} on the blades of [kind]. *)

val write : t -> ('b, 'd) Algebra.t -> ('b, 'd) x
(** [write kind a] is {!Algebra.write} on the blades of [kind]. *)

val carrier : ('b, 'd) Algebra.t -> ('b, 'd) Algebra.t
(** [carrier c] is the plane that holds the circle [c]. Its normal has length 1
    where [c] has the scale its type states. *)

val carried : ('b, 'd) Algebra.t -> ('b, 'd) Algebra.t -> ('b, 'd) x
(** [carried m x] is the point to which the motion [m] takes the end of the
    vector [x] from the origin. *)

(** The conversions of {!Hvel.Algebra}. *)
module Conversions : sig
  val of_motion : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_motion : ('b, 'd) Algebra.t -> ('b, 'd) x
  val of_point : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_point : ('b, 'd) Algebra.t -> ('b, 'd) x
  val of_line : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_line : ('b, 'd) Algebra.t -> ('b, 'd) x
  val of_plane : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_plane : ('b, 'd) Algebra.t -> ('b, 'd) x
  val of_sphere : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_sphere : ('b, 'd) Algebra.t -> ('b, 'd) x
  val of_circle : ('b, 'd) x -> ('b, 'd) Algebra.t
  val to_circle : ('b, 'd) Algebra.t -> ('b, 'd) x
end

(** {1:shared What kinds share} *)

val move : string -> t -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [move f kind m x] is [x] moved by the motion [m]. It is of degree 2 in the
    numbers of [m] and 1 in those of [x], and divides by nothing. *)

val normalize : string -> t -> ('b, 'd) x -> ('b, 'd) x
(** [normalize f kind x] is the motion, the line or the plane that the free
    numbers [x] stand for. *)
