(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The kinds of objects: the blades their numbers belong to, the arguments that
    functions take, and what the kinds share.

    Below, [f] names the public function on whose behalf a value here runs. It
    is its path in {!Hvel}, as ["Line.move"], and its messages start with
    ["Hvel.Line.move: "]. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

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

val blades : t -> Algebra.basis
(** [blades kind] is the blades of [kind]'s numbers, in order. *)

(** {1:arguments Arguments}

    Each function checks that every argument has the last axis of its kind and
    that their batches broadcast, and raises [Invalid_argument] in the name of
    [f] otherwise. The results are the arguments, which may then be read any
    number of times: a donated argument is lent until the call ends. *)

val one : string -> t -> ('b, 'd) x -> ('b, 'd) x

val two :
  string -> t -> ('b, 'd) x -> t -> ('b, 'd) x -> ('b, 'd) x * ('b, 'd) x

val three :
  string ->
  t ->
  ('b, 'd) x ->
  t ->
  ('b, 'd) x ->
  t ->
  ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x * ('b, 'd) x

val four :
  string ->
  t ->
  ('b, 'd) x ->
  t ->
  ('b, 'd) x ->
  t ->
  ('b, 'd) x ->
  t ->
  ('b, 'd) x ->
  ('b, 'd) x * ('b, 'd) x * ('b, 'd) x * ('b, 'd) x

val several : string -> t -> ('b, 'd) x list -> ('b, 'd) x list

(** {1:elements Elements} *)

val read : t -> ('b, 'd) x -> ('b, 'd) Algebra.t
(** [read kind x] is {!Algebra.read} on the blades of [kind]. *)

val write : t -> ('b, 'd) Algebra.t -> ('b, 'd) x
(** [write kind a] is {!Algebra.write} on the blades of [kind]. *)

val write_by : string -> t -> ('b, 'd) Algebra.t -> ('b, 'd) x
(** [write_by f kind a] is [write kind a], and raises in the name of [f]. *)

(** {1:shared What kinds share} *)

val move : string -> t -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [move f kind m x] is [x] moved by the motion [m]. It is of degree 2 in the
    numbers of [m] and 1 in those of [x], and divides by nothing. *)

val scale : string -> t -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
(** [scale f kind x c] is [x] scaled from the origin by the number [c]. A
    product of elements scaled alike is their product scaled, so an inner
    product does not change. *)

val normalize : string -> t -> ('b, 'd) x -> ('b, 'd) x
(** [normalize f kind x] is the motion, the line, the plane or the sphere that
    the free numbers [x] stand for. *)
