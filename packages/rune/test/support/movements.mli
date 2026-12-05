(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Movements and bitcasts to a square [m; m], for the laws of what reverse mode
    keeps of a value a construct reads moved. *)

(** The type for a movement or bitcast to [m; m]. *)
type t =
  | Transpose
  | Reshape  (** From [m * m]. *)
  | Slice  (** Of [m + 1; m + 2], from row 1 and column 2. *)
  | Flip  (** Along axis 0. *)
  | Broadcast  (** Of [m]. *)
  | Chained  (** A reshape of [m] to [m; 1], a broadcast, then a transpose. *)
  | Bitcast  (** To the integers of the float's width and back, of [m; m]. *)

val all : t list
(** [all] is every movement. *)

val pp : Format.formatter -> t -> unit
(** [pp] formats a movement as words. *)

val source : int -> t -> int array
(** [source m mv] is the shape of the value [mv] moves to [m; m]. *)

val apply : int -> t -> (float, 's, 'd) Nx.t -> (float, 's, 'd) Nx.t
(** [apply m mv v] is [v], of shape [source m mv], moved by [mv] to [m; m].

    Raises [Invalid_argument] on a {!Bitcast} of a float other than [float32] or
    [float64]. *)

val elements : float list
(** [elements] are dyadic floats of few bits, [±0.], the infinities and NaN, so
    that every product and sum of a few of them is exact or not a number. *)
