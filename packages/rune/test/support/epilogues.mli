(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Products whose parts are read apart, each through a map of its own: the rows
    of [d = w · x] cut into runs, each read raw or through a map. Products and
    sums of the operands' few bits are exact, and so is each map, so a compiled
    call gives eager's bits, wherever the compiler computes a map. *)

(** The type for maps of a part. *)
type map =
  | Raw  (** The part itself. *)
  | Halve  (** [x * 0.5]. *)
  | Negate
  | Shift  (** [x + 1.]. *)
  | Chain  (** [-(x * 0.5) + 1.]. *)
  | Square  (** [x * x], whose gradient reads the part. *)

(** The type for what else reads the product. *)
type extra =
  | Nothing
  | Raw_too  (** The first part is also returned raw. *)
  | Other_input  (** The first part's map is multiplied by another input. *)
  | Returned  (** [d] is also returned whole. *)
  | Summed  (** The first part's map is read by a product with another input. *)
  | Gradient
      (** The call is the gradient, at [x], of the sum of every part's map. *)

type t = {
  rows : int;  (** [d]'s length. *)
  parts : (int * int * map) list;
      (** Runs of rows, start and end, disjoint, each through its map. *)
  extra : extra;
  pattern : float array;  (** The operands repeat it. *)
}
(** The type for cases. [w] is [[rows; 3]], [x] is [[3]]. *)

val pp : Format.formatter -> t -> unit

val gen : t Windtrap.Gen.t
(** [gen] draws [rows] from 1 to 9, up to three parts of each map, empty ones
    among them, gaps between them, each [extra], and patterns mostly of dyadic
    floats, with [±0.], the infinities and NaN. *)

val examples : t list
(** [examples] holds, for each [extra], two cases of 8 rows over NaN, an
    infinity and [-0.]: three parts through maps, one of them empty; and two
    parts through maps, one of them [Square], beside one read raw. *)

val law : (module Nx.Devices) -> t -> unit
(** [law s c] checks that [c]'s call, compiled on [s]'s first device, gives
    eager's bits on the host. It covers each map, each [extra], a gradient that
    reads a part, an empty part, two mapped parts, a NaN and an infinity. *)

val divided : (module Nx.Devices) -> unit
(** [divided s] checks that an int32 product whose first rows, among them
    [Int32.min_int], are read through [100 / d], and whose other rows, zeros,
    through [d / -1], compiled on [s]'s first device, gives eager's values.
    Where the product is stored mapped, each map, computed at the other's rows,
    divides by zero or [Int32.min_int] by [-1] there. *)
