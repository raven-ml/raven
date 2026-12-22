(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Geometry of space on tensors.

    A point, a line, a sphere or a rigid motion is an {!Nx} tensor whose last
    axis holds its numbers. What an object is, a point or a line, is its
    {e kind}, and the type of each kind says what its numbers are
    ({!section-kinds}). The axes before the last are the {e batch}. A tensor of
    shape [[32; 6]] is 32 lines, and [[3]] is one point. A distance, an angle or
    a truth value is one element per object, and its shape is the batch alone,
    [[32]] for 32 lines.

    Each kind has a module, which names the kind at every call. {!Point.move}
    and {!Vector.move} both take three numbers. The first turns and shifts them,
    and the second turns them.

    A {e motion} turns and shifts space. The function [move] of a kind applies
    one. The motion [world_of_tool] takes an object given in the tool's
    coordinates to the same object in the world's, as [string_of_int] takes an
    int to a string. {!Motion.chain} composes motions. Where two names meet in a
    chain, the frame that ends the first begins the second:

    {[
      let world_of_tool = Motion.chain [ world_of_base; base_of_tool ] in
      let tip = Point.move world_of_tool tip_in_tool in
      let rail_in_tool = Line.move (Motion.inverse world_of_tool) rail
    ]}

    No function checks frames, so a program must name its motions this way to
    show a wrong order.

    Unless a function's doc says otherwise:

    - Batches broadcast by {!Nx}'s rule, which aligns them on their last axis.
      One motion moves any batch of points. To move 100 points by each of 32
      motions, the motions must have shape [[32; 1; 8]].
    - A vector labelled [~axis], [~normal] or [~direction] is used for its
      direction alone. It may have any length but zero, which gives NaN. A
      normal or a direction that a function returns has length 1.
    - The numbers of a motion, a line, a plane or a circle must satisfy what its
      type states. Every function here returns such numbers, up to rounding.
      Free numbers, such as a network's output, a mean or an optimiser's step,
      must go through the kind's [normalize] first. No function checks that they
      did. Free numbers used as a motion move a point off a line that goes
      through it, so a loss can be small at a wrong pose. Any six numbers are a
      twist. Five numbers whose last is positive are a sphere, which may have no
      points ({!Sphere}).
    - In float32 a length must be between 1e-6 and 1e6. So must the factor on
      numbers that allow one, such as a sphere's. Beyond, a function may return
      0, an infinity, NaN or a miss.
    - Angles are in radians and turn counterclockwise seen from the tip of the
      axis. Frames are right-handed.
    - Every function can be differentiated, mapped and compiled, and reads no
      number on the host. {!Vector.length}, each [distance] and each [radius]
      have a zero gradient where they are zero.
    - A result has its arguments' dtype and placement.
    - A function raises [Invalid_argument] if a last axis has the wrong size or
      if batches do not broadcast. The message names the function, the kind it
      expects and the shape it got. The caller tells apart two kinds of the same
      size, such as a point and a vector.

    {!Algebra} is for the formulas this library lacks. A program that writes
    none can ignore it. *)

(** {1:kinds Kinds}

    Each type below is a plain tensor. Its name says what the last axis holds.
*)

type ('b, 'd) number = (float, 'b, 'd) Nx.t
(** One number per object. Its shape is the batch, [[32]] for 32 objects. No
    function can tell a tensor of shape [[32; 1]] from a batch of two axes, and
    it then broadcasts against the 32 objects. *)

type ('b, 'd) point = (float, 'b, 'd) Nx.t
(** 3 numbers, the coordinates. *)

type ('b, 'd) vector = (float, 'b, 'd) Nx.t
(** 3 numbers, the components of a displacement, a velocity, a force or a
    normal. A motion turns a vector and does not shift it. *)

type ('b, 'd) line = (float, 'b, 'd) Nx.t
(** 6 numbers, a direction [d] of length 1, then the moment [p × d] of any point
    [p] of the line. A line is infinite and oriented by [d]. The moment depends
    on the origin, and so does the difference between two lines' numbers. A loss
    must therefore compare lines by {!Line.distance}, from points of one to the
    other. *)

type ('b, 'd) plane = (float, 'b, 'd) Nx.t
(** 4 numbers, a normal [n] of length 1, then the offset [k]. The plane is the
    points [x] with [n · x = k]. *)

type ('b, 'd) sphere = (float, 'b, 'd) Nx.t
(** 5 numbers, a vector [v], then [k] and [w]. The sphere is the points [x] with
    [v · x = k + w |x|² / 2]. A sphere of center [c] and radius [r] is
    [(c, (|c|² - r²) / 2, 1)]. A point is a sphere of radius 0. A plane is
    [(-n, -k, 0)], the limit of spheres whose centers go to infinity on the side
    opposite its normal.

    A positive multiple of the five numbers is the same sphere. A negative
    multiple has the same points, with its inside and outside exchanged, so
    {!Sphere.signed_distance} and {!Sphere.inner_product} change sign. *)

type ('b, 'd) circle = (float, 'b, 'd) Nx.t
(** 10 numbers, the products [u_i v_j - u_j v_i], where [u] is [(n, k, 0)] for
    the plane that holds the circle, and [v] any sphere [(c, h, 1)] that cuts
    the plane in it. The pairs [(i, j)] are [(1, 2)], [(1, 3)], [(1, 4)],
    [(1, 5)], [(2, 3)], [(2, 4)], [(2, 5)], [(3, 4)], [(3, 5)] and [(4, 5)]. The
    numbers depend on the origin as a line's do. They are read with
    {!Circle.center}, {!Circle.normal} and {!Circle.radius}. *)

type ('b, 'd) motion = (float, 'b, 'd) Nx.t
(** 8 numbers, two quaternions. The first is the rotation's quaternion [q], as
    [(w, x, y, z)] of length 1. The second is the product [(0, t) q / 2], with
    [t] the translation, and is orthogonal to [q]. [m] and [-m] are the same
    motion, and a function may return either. A mean of motions must first give
    them signs that agree, since [m] and [-m] cancel. *)

type ('b, 'd) twist = (float, 'b, 'd) Nx.t
(** 6 numbers, an angular velocity, then the linear velocity of the body's point
    at the origin. The six numbers of a line are the twist that turns around it
    by one radian per unit of time. Twists given in one frame add. That of an
    arm's tool is the sum of its joints' lines, each times its rate. *)

(** {1:motions Motions} *)

(** Rigid motions. *)
module Motion : sig
  (** {1:building Building} *)

  val of_translation : ('b, 'd) vector -> ('b, 'd) motion
  (** [of_translation v] shifts by [v]. That of zeros is the motion that moves
      nothing. *)

  val of_axis_angle :
    axis:('b, 'd) vector -> angle:('b, 'd) number -> ('b, 'd) motion
  (** [of_axis_angle ~axis ~angle] turns around the line through the origin
      along [axis]. *)

  val around : ('b, 'd) line -> angle:('b, 'd) number -> ('b, 'd) motion
  (** [around line ~angle] turns around [line], which stays in place. It is the
      motion of a revolute joint. *)

  val of_quaternion_wxyz : (float, 'b, 'd) Nx.t -> ('b, 'd) motion
  (** [of_quaternion_wxyz q] is the rotation of [q], whose last axis holds
      [(w, x, y, z)]. [q] has any length but zero. The pose at the position [p]
      turned by [q] is [chain [ of_translation p; of_quaternion_wxyz q ]]. *)

  val of_matrix : (float, 'b, 'd) Nx.t -> ('b, 'd) motion
  (** [of_matrix a] is the motion of the matrices [a], whose last two axes are 3
      by 4 or 4 by 4. [a] multiplies columns [(x, y, z, 1)], so its last column
      holds the translation. Its first 3 by 3 block must be a rotation, which is
      not checked. A fourth row is not read. *)

  (** {1:composing Composing} *)

  val chain : ('b, 'd) motion list -> ('b, 'd) motion
  (** [chain [ a; b ]] moves an object by [b], then by [a]:
      [Point.move (chain [ a; b ]) p] is [Point.move a (Point.move b p)]. The
      chain of [world_of_base] and [base_of_tool] is [world_of_tool].

      A step in the tool's own frame is therefore added at the end, and a step
      in the world's at the start. A fold over motions starts with
      {!of_translation} of zeros.

      Raises [Invalid_argument] on the empty list. *)

  val inverse : ('b, 'd) motion -> ('b, 'd) motion
  (** [inverse m] undoes [m]. The inverse of [world_of_tool] is [tool_of_world].
  *)

  val interpolate :
    ('b, 'd) motion -> ('b, 'd) motion -> ('b, 'd) number -> ('b, 'd) motion
  (** [interpolate a b t] is [a] at [t = 0] and [b] at [t = 1]. Between them it
      turns around and slides along one line at a constant rate, the short way
      around. Where [a] and [b] are half a turn apart, it takes one of the two
      ways. *)

  val exp : ('b, 'd) twist -> ('b, 'd) motion
  (** [exp v] is the motion after following [v] for one unit of time. The zero
      twist gives the motion that moves nothing. The six numbers of a twist are
      free, so an optimiser over poses can work on them. *)

  val log : ('b, 'd) motion -> ('b, 'd) twist
  (** [log m] is the twist that [exp] takes to [m], turning by at most π. At
      half a turn there are two, and it is one of them. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) motion
  (** [normalize m] is the motion that the eight numbers [m] stand for, such as
      a network's output or a long chain that rounding has moved away from a
      motion. It is [m] where [m] is a motion, and any multiple of [m] but zero
      gives the same motion. It commutes with {!chain}, and so does not depend
      on the frame. It is NaN where the first four numbers are zero. *)

  (** {1:reading Reading} *)

  val translation : ('b, 'd) motion -> ('b, 'd) point
  (** [translation m] is where [m] takes the origin. For [world_of_tool], it is
      the tool's position in the world. *)

  val to_quaternion_wxyz : ('b, 'd) motion -> (float, 'b, 'd) Nx.t
  (** [to_quaternion_wxyz m] is the rotation of [m], as {!of_quaternion_wxyz}
      takes it. *)

  val to_matrix : ('b, 'd) motion -> (float, 'b, 'd) Nx.t
  (** [to_matrix m] is the 4 by 4 matrices of [m], as {!of_matrix} takes them.
  *)
end

(** Velocities of rigid motions. *)
module Twist : sig
  val make : angular:('b, 'd) vector -> linear:('b, 'd) vector -> ('b, 'd) twist
  (** [make ~angular ~linear] is the twist of angular velocity [angular] whose
      velocity at the origin is [linear]. For a body whose point [c] has the
      velocity [u], [linear] is [u + c × angular]. *)

  val angular : ('b, 'd) twist -> ('b, 'd) vector
  (** [angular v] is the angular velocity. *)

  val linear : ('b, 'd) twist -> ('b, 'd) vector
  (** [linear v] is the velocity at the origin. *)

  val velocity : ('b, 'd) twist -> ('b, 'd) point -> ('b, 'd) vector
  (** [velocity v p] is the velocity at [p], given in the frame of [v], of a
      body that moves with [v]. *)

  val move : ('b, 'd) motion -> ('b, 'd) twist -> ('b, 'd) twist
  (** [move world_of_tool v] is [v] in the world's coordinates, where [v] is
      given in the tool's. A force and its torque about the origin, as six
      numbers [(force, torque)], move alike. *)
end

(** {1:objects Objects}

    In every module, [move m x] is [x] moved by [m]. A motion keeps lengths and
    angles. A mirror reverses turns, so no motion gives a mirror image.
    {!Algebra} has its formula.

    A function that measures to a point is in the module of the other object,
    and takes the point last. A meeting is in the module of the object whose
    section comes first below. It is named [meet] between two objects of one
    kind, and for the second kind otherwise, as {!Line.meet_plane}.

    {2:meetings Meetings}

    Two objects may miss each other. A meeting returns [~hit], which is [false]
    where they do. Two directions are parallel where the sine of their angle is
    at most 8 times the epsilon of the dtype. Rounding adds up over many moves,
    and can turn parallel objects further than that. Where two objects touch,
    [~hit] depends on rounding. A NaN in the numbers that decide counts as a
    hit, so that the NaN of the result is kept.

    On a miss, what a meeting returns beside [~hit] is a finite placeholder of
    its kind, and its gradient is finite. A program must select with [~hit],
    which has no axis for the object's numbers:

    {[
      let ~point, ~hit = Line.meet_plane line floor in
      let point = Nx.where (Nx.unsqueeze ~axes:[ -1 ] hit) point start
    ]}

    where [start] is the point to keep on a miss. A program that computes with
    the result of a meeting must select with its [~hit] there too. *)

(** Points. *)
module Point : sig
  val move : ('b, 'd) motion -> ('b, 'd) point -> ('b, 'd) point
  (** [move m p] is [p] turned and shifted. *)

  val distance : ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) number
  (** [distance p q] is the distance between [p] and [q]. *)
end

(** Vectors, such as normals and forces. *)
module Vector : sig
  val move : ('b, 'd) motion -> ('b, 'd) vector -> ('b, 'd) vector
  (** [move m v] is [v] turned. The shift of [m] has no effect. *)

  val length : ('b, 'd) vector -> ('b, 'd) number
  (** [length v] is the length of [v]. *)
end

(** Lines. *)
module Line : sig
  val make : point:('b, 'd) point -> direction:('b, 'd) vector -> ('b, 'd) line
  (** [make ~point ~direction] is the line through [point] along [direction]. *)

  val through : ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) line
  (** [through p q] is the line from [p] towards [q]. It is NaN where they are
      equal. *)

  val move : ('b, 'd) motion -> ('b, 'd) line -> ('b, 'd) line
  (** [move m l] is [l] moved by [m]. *)

  val distance : ('b, 'd) line -> ('b, 'd) point -> ('b, 'd) number
  (** [distance l p] is the distance from [p] to [l]. *)

  val closest : ('b, 'd) line -> ('b, 'd) point -> ('b, 'd) point
  (** [closest l p] is the point of [l] nearest to [p]. *)

  val closest_points :
    ('b, 'd) line ->
    ('b, 'd) line ->
    (first:('b, 'd) point * second:('b, 'd) point)
  (** [closest_points l k] is the point of [l] nearest to [k], then the point of
      [k] nearest to [l]. The distance between them is the distance between the
      lines. Where [l] and [k] are parallel ({!section-meetings}), it is one
      pair among those at that distance. *)

  val direction : ('b, 'd) line -> ('b, 'd) vector
  (** [direction l] is the direction of [l]. *)

  val meet_plane :
    ('b, 'd) line -> ('b, 'd) plane -> (point:('b, 'd) point * hit:'d Nx.bool_t)
  (** [meet_plane l p] is the point where [l] crosses [p]. It misses where they
      are parallel, and so where [l] lies in [p]. *)

  val meet_sphere :
    ('b, 'd) line ->
    ('b, 'd) sphere ->
    (enter:('b, 'd) point * leave:('b, 'd) point * hit:'d Nx.bool_t)
  (** [meet_sphere l s] is the points where [l] enters and leaves [s], along
      [l]'s direction. Where it misses, both are the point of [l] nearest to the
      center. Their gradient grows without bound as [l] nears a tangent. It
      misses where [s] is a plane, which {!meet_plane} takes.

      A line extends both ways. A ray from [a] towards [b] meets [s] where [hit]
      holds and [leave] is ahead of [a], in the sense that the dot product of
      [leave - a] and [b - a] is positive. If [enter] is not ahead of [a] too,
      the ray starts inside [s]. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) line
  (** [normalize l] is the line that the six numbers [l] stand for, such as a
      mean of lines. It is the axis of the twist [l], and commutes with {!move}.
      It is NaN where the first three numbers are zero. *)
end

(** Planes. *)
module Plane : sig
  val make : point:('b, 'd) point -> normal:('b, 'd) vector -> ('b, 'd) plane
  (** [make ~point ~normal] is the plane through [point] across [normal]. *)

  val through :
    ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) plane
  (** [through p q r] is the plane of three points. They turn counterclockwise
      seen from the side its normal points to. They must not be on one line,
      where the normal is NaN or, by rounding, any direction. *)

  val move : ('b, 'd) motion -> ('b, 'd) plane -> ('b, 'd) plane
  (** [move m p] is [p] moved by [m]. *)

  val signed_distance : ('b, 'd) plane -> ('b, 'd) point -> ('b, 'd) number
  (** [signed_distance p x] is the distance from [x] to [p], positive on the
      side [p]'s normal points to and negative on the other. *)

  val normal : ('b, 'd) plane -> ('b, 'd) vector
  (** [normal p] is the normal of [p]. *)

  val meet :
    ('b, 'd) plane -> ('b, 'd) plane -> (line:('b, 'd) line * hit:'d Nx.bool_t)
  (** [meet p q] is the line where [p] and [q] cross, along the cross product of
      their normals. It misses where they are parallel, and so where they are
      equal. *)

  val meet_sphere :
    ('b, 'd) plane ->
    ('b, 'd) sphere ->
    (circle:('b, 'd) circle * hit:'d Nx.bool_t)
  (** [meet_sphere p s] is the circle that [p] cuts in [s], with [p]'s normal.
      It misses where [s] is a plane, which {!meet} takes. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) plane
  (** [normalize p] is the plane of the four numbers [p], such as a mean of
      planes, scaled to a normal of length 1. It is NaN where the first three
      numbers are zero. *)
end

(** Spheres, and points and planes among them.

    Spheres may be added and averaged, and {!Sphere.inner_product} is linear in
    each argument. A mean has the mean of the centers, and its squared radius is
    the mean of the squared radii less the centers' mean squared distance to
    their mean. That can be negative, as for the mean of two points, and no
    point satisfies the five numbers then. {!Sphere.signed_distance} is then the
    distance to the center.

    The five numbers hold a squared distance to the origin. With [d] the
    greatest distance of the centers to the origin and [ε] the dtype's epsilon,
    an inner product has an error of about [d² ε], a radius [r] of about
    [d² ε / r], and the radius of a point, which should be 0, of about [d √ε].
    {!Sphere.signed_distance} has the radius's error, so for a point it is
    coarser than {!Point.distance}. The gradient by the five numbers of a point
    is large for the same reason. Where that matters, a program must work in a
    frame near the spheres, or keep centers and radii and measure with
    {!Point.distance}. *)
module Sphere : sig
  val make : center:('b, 'd) point -> radius:('b, 'd) number -> ('b, 'd) sphere
  (** [make ~center ~radius] is the sphere of center [center] and radius
      [radius], whose sign is dropped. *)

  val through :
    ('b, 'd) point ->
    ('b, 'd) point ->
    ('b, 'd) point ->
    ('b, 'd) point ->
    ('b, 'd) sphere
  (** [through p q r s] is the sphere of four points. They must not be on one
      plane, where it is not finite or, by rounding, any large sphere. In
      float32 its gradient may not be finite for points closer than 1e-5. *)

  val of_point : ('b, 'd) point -> ('b, 'd) sphere
  (** [of_point p] is [p] as a sphere of radius 0. *)

  val of_plane : ('b, 'd) plane -> ('b, 'd) sphere
  (** [of_plane p] is [p] among the spheres. Its outside is the side its normal
      points to. *)

  val move : ('b, 'd) motion -> ('b, 'd) sphere -> ('b, 'd) sphere
  (** [move m s] is [s] moved by [m]. *)

  val center : ('b, 'd) sphere -> ('b, 'd) point
  (** [center s] is the center of [s]. It is not finite for a plane. *)

  val radius : ('b, 'd) sphere -> ('b, 'd) number
  (** [radius s] is the radius of [s], and infinite for a plane. Its gradient is
      NaN for a plane. It is 0 for five numbers that no point satisfies, as
      rounding may leave those of a point. [inner_product s s] is negative
      there. *)

  val signed_distance : ('b, 'd) sphere -> ('b, 'd) point -> ('b, 'd) number
  (** [signed_distance s p] is the distance from [p] to the surface of [s],
      negative inside. For a point it is the distance, and for a plane
      {!Plane.signed_distance}, so that one call measures a set that mixes them.
  *)

  val inner_product : ('b, 'd) sphere -> ('b, 'd) sphere -> ('b, 'd) number
  (** [inner_product s t] compares two spheres, points or planes. With [d] the
      distance between centers, it is:

      - [-d² / 2] for two points;
      - [(r² - d²) / 2] for a point and a sphere of radius [r], which is zero on
        the sphere and positive inside, where {!signed_distance} is negative;
      - [(r² + q² - d²) / 2] for two spheres of radii [r] and [q], which is zero
        where they cross at a right angle, and [r²] for a sphere and itself;
      - minus the signed distance from the center to the plane, for a plane and
        a point or a sphere;
      - the cosine of the angle between the normals, for two planes, whatever
        their distance.

      A multiple of [s] multiplies it alike. *)

  val meet :
    ('b, 'd) sphere ->
    ('b, 'd) sphere ->
    (circle:('b, 'd) circle * hit:'d Nx.bool_t)
  (** [meet s t] is the circle where [s] and [t] cross. Its normal points from
      [t]'s center to [s]'s, and a negative multiple of one of the two turns it
      around. It misses where the centers are equal up to rounding, and where
      both are planes, which {!Plane.meet} takes. *)
end

(** Circles. *)
module Circle : sig
  val make :
    center:('b, 'd) point ->
    normal:('b, 'd) vector ->
    radius:('b, 'd) number ->
    ('b, 'd) circle
  (** [make ~center ~normal ~radius] is the circle of center [center] and radius
      [radius], whose sign is dropped, in the plane across [normal]. *)

  val through :
    ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) circle
  (** [through p q r] is the circle of three points. They turn counterclockwise
      seen from the tip of its normal. They must not be on one line, where it is
      not finite or, by rounding, any large circle. In float32 its gradient may
      not be finite for points closer than 1e-4. *)

  val move : ('b, 'd) motion -> ('b, 'd) circle -> ('b, 'd) circle
  (** [move m c] is [c] moved by [m]. *)

  val center : ('b, 'd) circle -> ('b, 'd) point
  (** [center c] is the center of [c]. *)

  val normal : ('b, 'd) circle -> ('b, 'd) vector
  (** [normal c] is the normal of the plane of [c]. *)

  val radius : ('b, 'd) circle -> ('b, 'd) number
  (** [radius c] is the radius of [c], with {!Sphere}'s rounding. *)

  val distance : ('b, 'd) circle -> ('b, 'd) point -> ('b, 'd) number
  (** [distance c p] is the distance from [p] to the curve [c]. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) circle
  (** [normalize c] is the circle with the center and the normal of the ten
      numbers [c], such as a mean of circles or a filter's estimate. Its radius
      is that of [c] scaled to a normal of length 1, and 0 where no point
      satisfies [c], as {!Sphere.radius}. It is [c] where [c] is a circle, and
      commutes with {!move}. It is NaN where the normal is zero, as for the mean
      of a circle and its opposite. *)
end

(** {1:formulas Formulas} *)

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
    squares to 0. The kinds use [E 1] to [E 3]. Other indices serve formulas of
    other spaces, and [E i] has square -1 for a negative [i]. A {e blade} is a
    product of different basis vectors, with a correction where it holds both
    [Infinity] and [Origin] ({!Algebra.blade}). The number of its vectors is its
    {e grade}. An {e element} is a sum of {e parts}, each a blade times its
    {e coefficient}, which is a float or one {!number} per object.

    An object of space is an element. The plane of the points [x] with
    [n · x = k] is [n + k Infinity], and a point [x] is
    [x + |x|² / 2 Infinity + Origin], both of grade 1. A line has grade 2.
    {!Algebra.of_plane}, {!Algebra.of_line} and their like take the tensor of a
    kind to its element, and {!Algebra.to_plane} and {!Algebra.to_line} take it
    back. For numbers of another meaning, a {!Algebra.type-basis} lists the
    blades that they belong to, for {!Algebra.read} and {!Algebra.write}.

    A product from both sides by a vector [n] of length 1 mirrors. For a vector
    [v] along [n], [n * v * n] is [v]. For a [v] across [n] it is [-v], since
    the two anticommute. The image of [v] in the mirror through the origin
    across [n] is the opposite, [-(n * v * n)]. The plane [p = n + k Infinity]
    puts the mirror where the plane is. The image of [Origin] in it,
    [-(p * Origin * p)], is the point [2 k n], as far behind the plane as the
    origin is before it. In the image of a product [u * v] the two signs cancel,
    so an element [l] of grade 2 has the image [p * l * p], which
    {!Algebra.sandwich} computes. This mirrors lines in planes:

    {[
    let mirror p l = Algebra.(to_line (-sandwich (of_plane p) (of_line l)))
    ]}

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
      differentiated, mapped and compiled. *)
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
  (** The type for lists of blades, each given as the list of its vectors that
      {!blade} takes. The coefficient of the [i]th blade has the [i]th place of
      a tensor's last axis.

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
      [-sandwich m x] is the mirror image of a point, a plane, a line or a
      sphere [x]. The image of a line runs along the image of its direction. The
      minus sign keeps that direction, and the inside of a sphere. In both cases
      the parts of other grades, which are dropped, are zero up to rounding.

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

  (** {1:conversions Conversions}

      [of_k x] is the element of a tensor [x] of kind [k]. It raises
      [Invalid_argument] if [x]'s last axis has the wrong size.

      [to_k a] is the tensor of kind [k] whose element is a multiple of [a].
      Where the type fixes a length, as a line's direction, or a point's weight,
      [to_k] divides by a number to reach it. It is not finite where that number
      is zero. It does nothing else for free numbers, so a sum of two lines must
      still go through {!Line.normalize}. It raises [Invalid_argument] if [a]
      has a part on a blade that the kind lacks, or if [a] is made of floats
      alone.

      For any of these kinds, [sandwich (of_motion m) (of_k x)] is [x] moved by
      [m]. *)

  val of_motion : ('b, 'd) motion -> ('b, 'd) t
  (** [of_motion m] is [m] as a product of planes. That of
      [Motion.chain [ a; b ]] is [of_motion a * of_motion b], and that of
      [Motion.exp v] is [exp (of_float (-0.5) * of_line v)]. *)

  val to_motion : ('b, 'd) t -> ('b, 'd) motion
  (** [to_motion a] is [a] over the root of its [a * reverse a]. *)

  val of_point : ('b, 'd) point -> ('b, 'd) t
  (** [of_point x] is [x + |x|² / 2 Infinity + Origin], the element of
      [Sphere.of_point x]. *)

  val to_point : ('b, 'd) t -> ('b, 'd) point
  (** [to_point a] is the numbers of [a] on [E 1], [E 2] and [E 3] over its
      number on [Origin]. For a sphere it is the center. *)

  val of_line : ('b, 'd) line -> ('b, 'd) t
  (** [of_line l] has the numbers of [l]'s direction on [E 2 * E 3], [E 3 * E 1]
      and [E 1 * E 2], and those of its moment on [E 1 * Infinity],
      [E 2 * Infinity] and [E 3 * Infinity]. The numbers of a twist are read
      alike. *)

  val to_line : ('b, 'd) t -> ('b, 'd) line
  (** [to_line a] is [a] with a direction of length 1. The line of {!Plane.meet}
      is [to_line (wedge (of_plane p) (of_plane q))]. *)

  val of_plane : ('b, 'd) plane -> ('b, 'd) t
  (** [of_plane p] is [n + k Infinity]. *)

  val to_plane : ('b, 'd) t -> ('b, 'd) plane
  (** [to_plane a] is [a] with a normal of length 1. *)

  val of_sphere : ('b, 'd) sphere -> ('b, 'd) t
  (** [of_sphere s] is [v + k Infinity + w Origin]. For the sphere
      [Sphere.of_plane p] it is therefore the opposite of [of_plane p]. *)

  val to_sphere : ('b, 'd) t -> ('b, 'd) sphere
  (** [to_sphere a] is the numbers of [a], undivided, with their sign. *)

  val of_circle : ('b, 'd) circle -> ('b, 'd) t
  (** [of_circle c] is the outer product of the plane that holds [c] and a
      sphere that cuts the plane in [c]. *)

  val to_circle : ('b, 'd) t -> ('b, 'd) circle
  (** [to_circle a] is [a] with a plane whose normal has length 1. Near the
      origin the circle of {!Sphere.meet} is
      [to_circle (wedge (of_sphere s) (of_sphere t))]. This formula multiplies
      two positions before it subtracts them, so away from the origin it loses
      digits that {!Sphere.meet} keeps. *)

  (** {1:recipes Other products and maps}

      A program writes these from the operations above. [i] is
      [blade [E 1; E 2; E 3; Infinity; Origin]], whose square is -1. All but the
      rate of change multiply positions, so they lose digits away from the
      origin.

      - The {e dual} of [a] is [a * -i], and [a * i] undoes it. The circle
        through three points is the dual of their outer product.
      - The {e inner product} of an [a] of grade [r] and a [b] of grade [s],
        with [r <= s], is [grade (s - r) (a * b)]. That of a point and an object
        is zero where the point is on the object. That of a plane or a sphere
        and an object is zero where the two are at a right angle, as a plane and
        a line along its normal are. Their outer product is zero where a line or
        a circle lies on the plane or the sphere.
      - The rate of change of an [x] of grade [k] that moves with the twist [v]
        is [grade k (x * of_line v)].
      - A {e scaling} by [s > 0] from the origin is the {!sandwich} by
        [s + of_float 1. - (s - of_float 1.) * blade [Infinity; Origin]], where
        [s] is the {!of_number} of the factor. A scaling [d] from another point
        is [m * d * reverse m], where the motion [m] shifts the origin there.
      - The {e transversion} by the vector [a] inverts a point [x] to
        [x / |x|²], adds [a] and inverts the sum. It is the {!sandwich} by
        [of_float 1. - read [ [E 1]; [E 2]; [E 3] ] a * blade [Origin]]. It
        takes spheres and planes to spheres, and circles and lines to circles.
        The point [-a / |a|²] goes to infinity. What goes through it has a plane
        or a line for image, and {!to_circle} is not finite on a line.
      - The {e point pair} of two points [p] and [q] is their outer product [a].
        The outer product of [a] and a point is zero where the point is [p] or
        [q]. With [e] the vector [grade 1 (blade [Infinity] * a)] and [h] the
        {!of_number} of the root of [to_number (grade 0 (a * a))], [p] is
        [to_point (grade 1 ((a - h) * e))] and [q] is
        [to_point (grade 1 ((a + h) * e))]. *)
end
