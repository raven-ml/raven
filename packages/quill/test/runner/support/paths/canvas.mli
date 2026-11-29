(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The areas of another module's shapes. *)

val area : Shape.t -> float
(** [area s] is the area of [s] of unit size. *)

val first : Shape.t
(** [first] is [Square]. *)

val unit : Shape.size
(** [unit] is the size of side [1]. *)

val secret : Hidden.t -> int
(** [secret h] is [0]. [Hidden] is a private module. *)

val token : Hidden.t
(** [token] is [Hidden.Token]. *)

exception Bad of Shape.t
(** The exception for a shape that has no area. *)

type Shape.ext += Triangle  (** A shape that {!Shape} does not list. *)
