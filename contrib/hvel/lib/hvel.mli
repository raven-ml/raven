(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Geometry on tensors.

    An object such as a point, a plane or a line is held in an {!Nx} tensor
    whose last axis holds its numbers. A point is the three numbers [x], [y] and
    [z]. The axes before the last are the {e batch}. A tensor of shape [[32; 3]]
    is 32 points, and one of shape [[3]] is one point. A quantity such as a
    distance is one {!number} per object, and its shape is the batch alone.
    Batches broadcast by {!Nx}'s rule, which aligns them on their last axis.

    {!Algebra} computes with such objects by formulas. *)

type ('b, 'd) number = (float, 'b, 'd) Nx.t
(** The type for one number per object. Its shape is the batch. *)

(** Formulas of geometric algebra.

    Geometric algebra computes with planes, lines and other objects of space by
    adding and multiplying them. It starts from vectors and their
    {e geometric product} [u * v], which is associative and distributes over
    sums. The square [u * u] is the number [|u|²]. Two vectors at a right angle
    anticommute, [u * v = -(v * u)], because the square of [u + v] is then
    [|u|² + |v|²]. If both have length 1, [u * (u * v)] is [v], so [u * v]
    stands for a quarter turn from [u] to [v]. The {e inner product} of any two
    vectors is the number [(u * v + v * u) / 2], and their {e outer product} is
    the rest of [u * v].

    Every vector is a sum of {e basis vectors}, each times a number. [E 1],
    [E 2] and [E 3] have length 1 and lie along the x, y and z axes. Two more,
    [Infinity] and [Origin], give objects a place. The algebra sets their
    squares to 0, and the square of [E i] to -1 for a negative [i]. A {e blade}
    is a product of different basis vectors, with a correction where it holds
    both [Infinity] and [Origin] ({!Algebra.blade}). The number of its vectors
    is its {e grade}. An {e element} is a sum of {e parts}, each a blade times
    its {e coefficient}, which is a float or one {!number} per object.

    The plane of the points [x] with [n · x = k] is [n + k Infinity], and a
    point [x] is [x + |x|² / 2 Infinity + Origin], both of grade 1. The line of
    direction [d] through a point [p] has grade 2. The numbers of [d] are on
    [E 2 * E 3], [E 3 * E 1] and [E 1 * E 2], and those of the cross product
    [p × d] on [E 1 * Infinity], [E 2 * Infinity] and [E 3 * Infinity]. A
    {!Algebra.type-basis} lists the blades that a tensor's numbers belong to,
    for {!Algebra.read} and {!Algebra.write}.

    A product from both sides by a vector [n] of length 1 mirrors. For a vector
    [v] along [n], [n * v * n] is [v]. For a [v] across [n] it is [-v], since
    the two anticommute. The image of [v] in the mirror through the origin
    across [n] is the opposite, [-(n * v * n)]. The plane [p = n + k Infinity]
    puts the mirror where the plane is. The image of [Origin] in it,
    [-(p * Origin * p)], is the point [2 k n], as far behind the plane as the
    origin is before it. In the image of a product [u * v] the two signs cancel,
    so an element [l] of grade 2 has the image [p * l * p], which
    {!Algebra.sandwich} computes. This mirrors lines in planes whose normals
    have length 1:

    {[
    let plane = Algebra.[ [ E 1 ]; [ E 2 ]; [ E 3 ]; [ Infinity ] ]

    let line =
      Algebra.
        [
          [ E 2; E 3 ];
          [ E 3; E 1 ];
          [ E 1; E 2 ];
          [ E 1; Infinity ];
          [ E 2; Infinity ];
          [ E 3; Infinity ];
        ]

    let mirror p l =
      let p = Algebra.read plane p and l = Algebra.read line l in
      Algebra.(write line (-sandwich p l))
    ]}

    The minus sign keeps the line's direction. The element of a line is a turn
    about it, counterclockwise seen from the tip of [d], and a mirror reverses
    turns.

    The product [q * p] of two such planes is the {e motion} that mirrors in [p]
    and then in [q]. Products of motions compose in the same order.

    Unless a value's doc says otherwise:
    - The blades of a result depend on the formula and its bases alone. A part
      whose coefficient is the float zero is dropped at no cost, even where it
      multiplies a NaN or an infinity. A part whose tensors cancel stays, with
      numbers that are zero up to rounding.
    - Floats are computed at float64. The terms of a part are added in an
      unspecified order. A result is exact where the dtype holds each product
      and sum exactly.
    - A result has the dtype, the devices and the broadcast batch of the
      formula's tensors. An operation on batches that do not broadcast raises
      [Invalid_argument].
    - An operation reads no number on the host, so a formula can be
      differentiated, mapped and compiled.

    Inside [Algebra.( … )], [+], [-], [*], [read], [write] and [exp] are this
    module's. *)
module Algebra : sig
  (** {1:bases Basis vectors and bases} *)

  (** The type for basis vectors. The inner product of [Infinity] with [Origin]
      is -1, so [Origin * Infinity + Infinity * Origin] is -2. Every other pair
      of different basis vectors anticommutes. *)
  type basis_vector =
    | E of int
        (** [E i] has square 1 for [i > 0] and square -1 for [i < 0]. [i] must
            not be 0. *)
    | Infinity  (** The point at infinity, a vector of square 0. *)
    | Origin  (** The point at the origin, a vector of square 0. *)

  type basis = basis_vector list list
  (** The type for bases. A basis is a list of blades, and gives the coefficient
      of its [i]th blade the [i]th place of a tensor's last axis. A blade is the
      list of its vectors, and stands for what {!blade} makes of the list.

      {!read} and {!write} raise [Invalid_argument] if a basis is empty, if
      {!blade} raises on one of its blades, or if two of its blades are equal up
      to sign, as [[E 1; E 2]] and [[E 2; E 1]] are. The message names the
      blades. *)

  val blades : basis_vector list -> basis
  (** [blades vs] is every blade of the basis vectors [vs], by grade and then in
      the order of [vs]. [blades [E 1; E 2]] is
      [[[]; [E 1]; [E 2]; [E 1; E 2]]], and [n] vectors have [2ⁿ] blades.

      Raises [Invalid_argument] if [vs] holds a vector twice or holds [E 0]. *)

  (** {1:elements Elements} *)

  type ('b, +'d) t
  (** The type for elements whose tensors have the element format ['b] and lie
      on the devices ['d].

      Make a constant element, such as [blade [E 1; E 2]], inside the function
      that uses it. Bound at the top level of a module it has one element
      format, that of its first use. A {!type-basis} bound there serves every
      format. *)

  val read : basis -> (float, 'b, 'd) Nx.t -> ('b, 'd) t
  (** [read basis x] is the sum of the blades of [basis], each times the number
      at its place in [x]'s last axis.

      Raises [Invalid_argument] if [x]'s last axis is not as long as [basis]. *)

  val write : basis -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
  (** [write basis a] is the tensor that [read basis] takes to [a]. Its last
      axis is as long as [basis], and holds zero for a blade that [a] lacks.

      Raises [Invalid_argument] if [a] has a part on a blade that is not in
      [basis], and names the blade. Raises [Invalid_argument] if [a] is made of
      floats alone, which give the result no dtype. *)

  val of_number : ('b, 'd) number -> ('b, 'd) t
  (** [of_number x] is [x] on the blade [[]]. *)

  val to_number : ('b, 'd) t -> ('b, 'd) number
  (** [to_number a] is the number that {!of_number} takes to [a]. The inner
      product of two elements [u] and [v] of grade 1 is
      [to_number (grade 0 (u * v))]. For a point and a plane whose normal has
      length 1, it is the distance from the plane, positive on the side that the
      normal points to.

      Raises [Invalid_argument] if [a] has a part of another grade than 0, or if
      it is made of floats alone. *)

  val of_float : float -> ('b, 'd) t
  (** [of_float c] is [c] on the blade [[]]. A constant that rounding keeps from
      zero, as [cos (Float.pi /. 2.)], keeps its part. *)

  val blade : basis_vector list -> ('b, 'd) t
  (** [blade vs] is the outer product ({!wedge}) of the basis vectors [vs], in
      order, with coefficient 1. [blade []] is the number 1. Exchanging two
      vectors changes the sign, so [blade [E 2; E 1]] is [-blade [E 1; E 2]].

      It is also the geometric product of [vs], unless [vs] holds both
      [Infinity] and [Origin]. [blade [Infinity; Origin]] is
      [blade [Infinity] * blade [Origin] + of_float 1.].

      Raises [Invalid_argument] if [vs] holds a vector twice, since the outer
      product is then zero, or if it holds [E 0]. *)

  val pp : Format.formatter -> ('b, 'd) t -> unit
  (** [pp ppf a] prints [a] as a sum, such as [1 + 2 e1^e2 - e3^infinity]. A
      tensor that holds one number prints as the number, which is read from its
      device, and any other, a traced one included, as its shape. *)

  (** {1:operations Operations} *)

  val ( + ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [a + b] is the sum of [a] and [b]. *)

  val ( - ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [a - b] is the difference of [a] and [b]. *)

  val ( ~- ) : ('b, 'd) t -> ('b, 'd) t
  (** [-a] is the opposite of [a]. *)

  val ( * ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [a * b] is the geometric product of [a] and [b]. *)

  val wedge : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [wedge a b] is the outer product of [a] and [b]. The outer product of two
      blades is the blade of the vectors of both, in order, and zero where they
      share one.

      For two planes whose normals have length 1, the numbers of [wedge p q] are
      those of the line in which they meet, times the sine of their angle. Where
      the normals are equal, the numbers of the direction are zero, and the
      other three are the normal times the distance from [p] to [q]. *)

  val reverse : ('b, 'd) t -> ('b, 'd) t
  (** [reverse a] is [a] with the vectors of each blade in the opposite order.
      [reverse (a * b)] is [reverse b * reverse a]. *)

  val grade : int -> ('b, 'd) t -> ('b, 'd) t
  (** [grade k a] is the parts of [a] on the blades of [k] vectors. The parts
      that it leaves out have been computed. *)

  val sandwich : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [sandwich m x] is the parts of [m * x * reverse m] of the grades that [x]
      has.

      Where [m] is a motion with [m * reverse m] equal to 1, it is [x] moved.
      Where [m] is a plane whose normal has length 1, its opposite
      [-sandwich m x] is the mirror image of a point, a plane or a line [x]. The
      image of a line runs along the image of its direction. In both cases the
      parts of other grades, which are dropped, are zero up to rounding.

      Twice an [m] gives four times the result. *)

  val exp : ('b, 'd) t -> ('b, 'd) t
  (** [exp a] is the exponential [1 + a + a * a / 2 + …] of an [a] whose parts
      are on blades [[E i; E j]] and [[E i; Infinity]].

      For a {e twist} [v], [exp (of_float (-0.5) * v)] is the motion after
      following [v] for one unit of time. A part of [v] on [[E i; E j]] is an
      angular velocity, in radians, that turns [E i] towards [E j]. A part on
      [[E i; Infinity]] is the velocity along [E i] of the point at the origin.
      The element of a line is the twist that turns about it by one radian. The
      half is there since {!sandwich} multiplies by the motion twice, and
      without the minus sign the motion is the inverse.

      The derivatives of [exp] are finite at zero too.

      Raises [Invalid_argument] if [a] has a part on any other blade or on one
      that holds an [E i] of square -1. Raises [Invalid_argument] if [a] turns
      in two planes that share no vector, as [[E 1; E 2]] and [[E 3; E 4]] do,
      which takes four dimensions. Raises [Invalid_argument] if [a] is made of
      floats alone. {!of_number} takes a constant angle at a dtype. *)
end
