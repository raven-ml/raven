(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Facts about float dtypes and the checks every module shares. *)

val eps : (float, 'b) Nx.dtype -> float
(** [eps dtype] is the distance from [1] to the next float of [dtype]. *)

val tiny : (float, 'b) Nx.dtype -> float
(** [tiny dtype] is the smallest positive normal float of [dtype]. *)

val huge : (float, 'b) Nx.dtype -> float
(** [huge dtype] is the largest finite float of [dtype]. *)

val precision : (float, 'b) Nx.dtype -> int
(** [precision dtype] is the number of bits of [dtype]'s significand, the hidden
    bit included: [53] for float64. *)

val bits : (float, 'b) Nx.dtype -> int
(** [bits dtype] is the width of [dtype]'s floats in bits, which bounds the
    bisections of their ordered-integer images. *)

val constant :
  'd Nx.Placement.t ->
  (float, 'b) Nx.dtype ->
  float array ->
  (float, 'b, 'd) Nx.t
(** [constant at dtype a] is [a] as a 1-D tensor of [dtype] at [at], each
    element computed on the host in float64 and rounded once. *)

val on_float :
  string ->
  ((float, 'c, 'd) Nx.t -> (float, 'c, 'd) Nx.t) ->
  ('a, 'c, 'd) Nx.t ->
  ('a, 'c, 'd) Nx.t
(** [on_float fn f x] is [f x] for a float [x].

    Raises [Invalid_argument] naming [fn] if [x] is not a float tensor. *)

val shape : int array -> string
(** [shape s] formats [s] as ["[2,3]"]. *)

val text : float -> string
(** [text x] is the shortest decimal that reads as [x], as
    {!Nx.Dtype.pp_value} writes a [float64]: [1000000], [4.58e-72]. It is the
    same on every system, where [Printf]'s [%g] writes the C library's
    exponent, of three digits under mingw-w64. *)

val item : (float, 'b, 'd) Nx.t -> string
(** [item x] is the element of the 0-d [x] as {!text} writes it, the shortest
    decimal that reads as it in [x]'s dtype. *)

val broadcast_pair :
  string ->
  string * ('a, 'b, 'd) Nx.t ->
  string * ('a, 'b, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t * ('a, 'b, 'd) Nx.t
(** [broadcast_pair fn (na, a) (nb, b)] is [a] and [b] broadcast to one shape.

    Raises [Invalid_argument] naming [fn], [na], [nb] and their shapes if they
    do not broadcast. *)

val check_increasing : string -> string -> (float, 'b, 'd) Nx.t -> unit
(** [check_increasing fn what x] checks that the 1-D [x] is strictly increasing,
    raising [Invalid_argument] through {!Nx.check} naming [fn], [what], the
    first index that is not above its predecessor and both values. *)

val ordered_midpoint :
  (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [ordered_midpoint a b] is the float halfway between [a <= b] in the order of
    the floats themselves: the midpoint of their ordered-integer images, so a
    bisection by it ends within the dtype's width of steps. *)

val adjacent : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> 'd Nx.bool_t
(** [adjacent a b] is [true] where no float lies strictly between [a <= b]. *)

val sum_rows : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [sum_rows r] is the sum of each row of [r], of shape [[k; n]], added
    pairwise in a fixed order so that eager and compiled calls round alike: of
    shape [[k]]. A row of no element is [0]. *)

val matvec :
  (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [matvec a v] is [a]'s product with [v] over [a]'s last axis, [a] of shape
    [lead @ [k; n]] and [v] of shape [lead @ [n]] or [[n]]: of shape
    [lead @ [k]], each sum added as {!sum_rows} adds, so that eager and compiled
    calls round alike. *)

val gram : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [gram a b] is the matrix of the inner products of [a]'s rows, of shape
    [[p; n]], with [b]'s, of shape [[q; n]], [a bᵀ], each added as {!sum_rows}
    adds: of shape [[p; q]]. *)

val rms_rows : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [rms_rows r] is the root mean square of each row of [r], of shape [[k; n]],
    summed pairwise in a fixed order so that eager and compiled calls round
    alike: of shape [[k]]. A row of no element is [0]. *)

(** {1:lanes Vectors over lanes}

    A vector over lanes is a tensor of shape [lanes @ [n]]: one vector of [n]
    components for each index of [lanes], which is [[||]] for one vector. *)

val lanes : ('a, 'b, 'd) Nx.t -> int array
(** [lanes v] is the lanes' shape: [v]'s without its last axis. *)

val rows : ('a, 'b, 'd) Nx.t -> ('a, 'b, 'd) Nx.t
(** [rows v] is [v] with its lanes flattened to one axis. *)

val dot : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [dot u v] is each lane's inner product, of the lanes' shape. *)

val top : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [top v] is each lane's largest magnitude, of the lanes' shape and an axis of
    one: [0] for a vector of no component. *)

val largest : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [largest v] is each lane's largest magnitude, of the lanes' shape and an
    axis of one, clamped to the dtype's normal floats: the vector divided by it
    has a largest magnitude of one, so its squares neither underflow nor
    overflow. *)

val norm : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [norm v] is each lane's Euclidean norm, of the lanes' shape. Its sum of
    squares is taken on the vector scaled to a largest magnitude of one, so the
    sum neither underflows nor overflows; the norm itself overflows past the
    largest float. A lane with an infinite component and no NaN has an infinite
    norm, and one with a NaN a NaN norm. *)

val power : (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [power v] is, per lane, a power of two within a factor of 2 of {!largest},
    of its shape, and [1] for a vector of zeros: dividing by it is exact while
    the result is normal, and leaves a largest magnitude near 1. *)
