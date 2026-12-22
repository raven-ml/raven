(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Geometry on OCaml floats, written from the definitions of vectors, for the
    suites to compare the library with. *)

(** {1:tensors Tensors} *)

val f64 : (float, Nx.float64_elt) Nx.dtype
val tensor : float list -> (float, Nx.float64_elt, Nx.host) Nx.t
val scalar : float -> (float, Nx.float64_elt, Nx.host) Nx.t
val floats : ('v, 's, 'd) Nx.t -> float array

val check : ?msg:string -> float -> float array -> ('v, 's, 'd) Nx.t -> unit
(** [check eps xs x] asserts that [x]'s elements are [xs], each within [eps]. An
    [eps] of [0.] asks for equal numbers, where [0.] is [-0.]. *)

val same :
  ?msg:string -> float -> ('w, 'r, 'e) Nx.t -> ('v, 's, 'd) Nx.t -> unit
(** [same eps y x] is [check eps (floats y) x]. *)

val finite : string -> ('v, 's, 'd) Nx.t -> unit
(** [finite msg x] asserts that [x] holds no NaN and no infinity. *)

val nan_all : ('v, 's, 'd) Nx.t -> unit
(** [nan_all x] asserts that every element of [x] is NaN. *)

val finite_derivatives :
  string ->
  (('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t ->
  unit
(** [finite_derivatives msg f x y] asserts that the Jacobians of [f x y] by [x]
    and by [y] are {!finite}, and so are the second derivatives of its sum. *)

val is_hit : ?msg:string -> bool -> 'd Nx.bool_t -> unit
(** [is_hit expected hit] asserts the one truth value of a meeting. *)

(** {1:vectors Vectors} *)

type v = float * float * float

val list : v -> float list
val of_v : v -> (float, Nx.float64_elt, Nx.host) Nx.t
val ( +: ) : v -> v -> v
val ( -: ) : v -> v -> v
val ( *: ) : float -> v -> v
val dot : v -> v -> float
val cross : v -> v -> v
val length : v -> float
val unit : v -> v

(** {1:motions Rigid motions} *)

type rigid = { axis : v; angle : float; shift : v }
(** A turn by [angle] around [axis] through the origin, then a shift. *)

val turn : rigid -> v -> v
(** [turn m x] is [x] turned, by Rodrigues' formula. *)

val apply : rigid -> v -> v

(** {1:numbers The numbers of each kind}

    As the types of [Hvel] state them. *)

val line_numbers : v -> v -> float list
(** [line_numbers p d] is through [p] along [d]. *)

val plane_numbers : v -> v -> float list
(** [plane_numbers p n] is through [p] across [n]. *)

val sphere_numbers : v -> float -> float list
(** [sphere_numbers c r] is of center [c] and radius [r]. *)

val circle_numbers : v -> v -> float -> float list
(** [circle_numbers c n r] is of center [c], normal [n] and radius [r]. *)

val motion_numbers : rigid -> float list
(** [motion_numbers m] is the rotation's quaternion, then [(0, t) q / 2] for the
    shift [t]. *)

(** The same numbers as tensors. *)

val line : v -> v -> (float, Nx.float64_elt, Nx.host) Nx.t
val plane : v -> v -> (float, Nx.float64_elt, Nx.host) Nx.t
val sphere : v -> float -> (float, Nx.float64_elt, Nx.host) Nx.t
val circle : v -> v -> float -> (float, Nx.float64_elt, Nx.host) Nx.t
val motion : rigid -> (float, Nx.float64_elt, Nx.host) Nx.t

(** {1:drawn Drawn values} *)

val place : v Windtrap.Gen.t
val direction : v Windtrap.Gen.t
val size : float Windtrap.Gen.t
val rigid : rigid Windtrap.Gen.t

(** {1:rounding Rounding far from the origin} *)

val far_scene :
  int ->
  float ->
  (uniform:(float -> float -> float) ->
  direction:(unit -> v) ->
  v ->
  float list list) ->
  (float, Nx.float64_elt, Nx.host) Nx.t
(** [far_scene n distance row] is [n] rows of numbers that float32 holds. [row]
    makes one from a place at [distance] from the origin, uniform numbers and
    directions, the same on every run. *)

val columns : int list -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t list
(** [columns widths x] is [x]'s last axis cut into parts of [widths]. *)

val median_error : ('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t -> float
(** [median_error x y] is the median over the first axis of the distances
    between the rows of [x] and [y]. *)

type rounds = {
  center : (float, Nx.float64_elt, Nx.host) Nx.t;
  radius : (float, Nx.float64_elt, Nx.host) Nx.t;  (** Between 1 and 1.1. *)
  beside : (float, Nx.float64_elt, Nx.host) Nx.t;
      (** A center from 0.5 to 1 away. A sphere around it whose radius is
          between 1 and 1.1 crosses the first. *)
  apart : (float, Nx.float64_elt, Nx.host) Nx.t;
      (** A center from 3 to 6 away. Such a sphere around it is outside. *)
  other : (float, Nx.float64_elt, Nx.host) Nx.t;
      (** The radius of the spheres around [beside] and [apart]. *)
  normal : (float, Nx.float64_elt, Nx.host) Nx.t;  (** Of length 1. *)
}
(** Spheres and circles on the first axis, in numbers that float32 holds. *)

val rounds : float -> rounds
(** [rounds distance] is 1000 of them at [distance] from the origin. *)

val crossing : rounds -> rounds
(** [crossing s] is the circles where the spheres of [center] and [beside]
    cross, as [center], [radius] and [normal], computed on vectors relative to
    [beside]. The normal points to [center]. *)

val far : string -> (float -> rounds -> unit) -> Windtrap.test
(** [far name f] is a test of [f distance (rounds distance)] at a distance of
    10, of 100 and of 1000. *)

type map = { f : 'b. (float, 'b, Nx.host) Nx.t -> (float, 'b, Nx.host) Nx.t }

val holds_in_float32 :
  string ->
  map ->
  sizes:(float, Nx.float64_elt, Nx.host) Nx.t ->
  (float, Nx.float64_elt, Nx.host) Nx.t ->
  unit
(** [holds_in_float32 msg f ~sizes x] asserts that [f] and its derivatives at
    [x] are the same in float32 as in float64, to 1e-4 of the greatest. A
    derivative by a number of [x] is taken times its size in [sizes]. *)

val corners : string -> (size:float -> factor:float -> unit) -> Windtrap.test
(** [corners name f] is a test of [f] at the ends of the range of a length and
    of a factor on an object's numbers. *)

val close :
  ?msg:string ->
  float ->
  (float, Nx.float32_elt, Nx.host) Nx.t ->
  (float, Nx.float64_elt, Nx.host) Nx.t ->
  unit
(** [close n x y] asserts that the median error of [x], which should be [y], is
    at most [n] times the epsilon of float32. *)
