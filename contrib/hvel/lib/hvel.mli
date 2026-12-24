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
    one. Coordinates are given in a {e frame}, an origin and three axes. The
    motion [world_of_tool] takes an object given in the tool's frame to the same
    object in the world's, as [string_of_int] takes an int to a string.
    {!Motion.chain} composes motions. In a chain, the frame that ends one name
    begins the next:

    {[
      let world_of_tool = Motion.chain [ world_of_base; base_of_tool ] in
      let tip = Point.move world_of_tool tip_in_tool in
      let rail_in_tool = Line.move (Motion.inverse world_of_tool) rail
    ]}

    No function checks frames, so a program must name its motions this way to
    show a wrong order.

    Unless a function's doc says otherwise:

    - Batches broadcast by {!Nx}'s rule. The last axis of one batch, the one
      before the numbers, meets the last axis of the other. One motion moves any
      batch of points. To move 100 points by each of 32 motions, the motions
      must have shape [[32; 1; 8]].
    - A vector labelled [~axis], [~normal] or [~direction] is used for its
      direction alone. It may have any length but zero, which gives NaN. A
      normal or a direction that a function returns has length 1.
    - The numbers of a motion, a line, a plane or a circle must satisfy what its
      type states. Every function here returns such numbers, up to rounding.
      Free numbers, such as a network's output, a mean or an optimiser's step,
      must go through the kind's [normalize] first. No function checks that they
      did. Free numbers used as a motion move a point off a line that goes
      through it, so a loss can be small at a wrong pose. Any six numbers are a
      twist, the velocity of a body ({!type-twist}). Five numbers whose last is
      positive are a sphere, which may have no points ({!Sphere}).
    - In float32 a length must be between 1e-6 and 1e6. So must the factor on
      numbers that allow one, such as a sphere's. Beyond, a function may return
      0, an infinity, NaN or a miss.
    - Angles are in radians and turn counterclockwise seen from the tip of the
      axis. Frames are right-handed.
    - Every function can be differentiated, mapped and compiled, and reads no
      number on the host. {!Vector.length}, each [distance] and each [radius]
      have a zero gradient where they are zero. Elsewhere the gradient of a
      distance by the point has length 1 and points where the distance grows,
      but for the center of a sphere and the axis of a circle.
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
(** One number per object. No function can tell a shape [[32; 1]] from a batch
    of two axes, which broadcasts against 32 objects. *)

type ('b, 'd) point = (float, 'b, 'd) Nx.t
(** 3 numbers, the coordinates. *)

type ('b, 'd) vector = (float, 'b, 'd) Nx.t
(** 3 numbers, the components of a displacement, a velocity, a force or a
    normal. *)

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
    numbers depend on the origin as a line's do. *)

type ('b, 'd) motion = (float, 'b, 'd) Nx.t
(** 8 numbers, two quaternions. The first is the rotation's quaternion [q], as
    [(w, x, y, z)] of length 1. The second is the product [(0, t) q / 2], with
    [t] the translation, and is orthogonal to [q]. [m] and [-m] are the same
    motion, and a function may return either. A mean of motions must first give
    them signs that agree, since [m] and [-m] cancel. *)

type ('b, 'd) twist = (float, 'b, 'd) Nx.t
(** 6 numbers, an angular velocity, then the linear velocity of the body's point
    at the origin. The six numbers of a line are the twist that turns around it
    by one radian per unit of time. Twists given in one frame add. The twist of
    an arm's tool is the sum of its joints' lines, where the arm holds them now,
    each times its rate. *)

(** {1:motions Motions} *)

(** Rigid motions. *)
module Motion : sig
  (** {1:building Building} *)

  val of_translation : ('b, 'd) vector -> ('b, 'd) motion
  (** [of_translation v] shifts by [v]. Where [v] is zero it is the
      {e identity}, the motion that moves nothing. *)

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
      [Point.move (chain [ a; b ]) p] is [Point.move a (Point.move b p)].

      A step in the tool's own frame is therefore added at the end, and a step
      in the world's at the start. A fold over motions starts with the identity
      ({!of_translation}).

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
      twist gives the identity. The six numbers of a twist are free, so an
      optimiser over poses can work on them. *)

  val log : ('b, 'd) motion -> ('b, 'd) twist
  (** [log m] is the twist that [exp] takes to [m], turning by at most π. At
      half a turn there are two, and it is one of them. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) motion
  (** [normalize m] is the motion that the eight numbers [m] stand for, such as
      a network's output or a long chain that rounding has moved away from a
      motion. It is [m] where [m] is a motion, and any multiple of [m] but zero
      gives the same motion. [normalize (chain [ a; m ])] is
      [chain [ a; normalize m ]] for a motion [a], so the result does not depend
      on the frame.

      It is NaN where the first four numbers are zero, as they are for a network
      whose last layer starts at zero. With 1 added to the first number, that
      network starts at the identity. *)

  val scale_translation : ('b, 'd) motion -> ('b, 'd) number -> ('b, 'd) motion
  (** [scale_translation m factor] is [m] with its translation times [factor].
      It moves an object scaled by [factor] as [m] moves the object. The chain
      of two such motions is that of the chain of the two. *)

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

  val rate_vector : ('b, 'd) twist -> ('b, 'd) vector -> ('b, 'd) vector
  (** [rate_vector v u] is the rate of change of a vector [u] that turns with
      [v]. {!velocity} is that of a point. *)

  val rate_sphere : ('b, 'd) twist -> ('b, 'd) sphere -> ('b, 'd) sphere
  (** [rate_sphere v s] is the rate of change of the five numbers of a sphere
      [s] that moves with [v]. They are no sphere, but may be added to one. *)

  val scale_linear : ('b, 'd) twist -> ('b, 'd) number -> ('b, 'd) twist
  (** [scale_linear v factor] is [v] with its linear velocity times [factor].
      Its {!Motion.exp} is that of [v] under {!Motion.scale_translation}. *)

  val move : ('b, 'd) motion -> ('b, 'd) twist -> ('b, 'd) twist
  (** [move world_of_tool v] is [v] in the world's frame, where [v] is given in
      the tool's.

      A force and its torque move as [make ~angular:force ~linear:torque]. The
      force must come first, in the place of the angular velocity. The torque is
      about the origin of the frame, the tool's in [v] and the world's in the
      result. *)
end

(** {1:meetings Meetings}

    A function that meets two objects, such as {!Line.meet_plane}, returns
    [~hit], which is [false] where they miss each other. What it returns beside
    [~hit] is then a finite placeholder of its kind, with a finite gradient, so
    a program must select with [~hit].

    A line extends both ways, and [~hit] is [true] for what is behind the start
    of a ray too. A ray from [start] along [direction] meets a plane where
    [~hit] holds and the dot product of [direction] and [point - start] is
    positive:

    {[
      let ray = Line.make ~point:start ~direction in
      let ~point, ~hit = Line.meet_plane ray floor in
      let ahead = Nx.greater_s (Nx.vecdot (Nx.sub point start) direction) 0. in
      let hit = Nx.logical_and hit ahead in
      let point = Nx.where (Nx.unsqueeze ~axes:[ -1 ] hit) point start
    ]}

    The [unsqueeze] gives [hit] the axis of the object's numbers. What a program
    computes from the result of a meeting must be selected with the same [hit].

    Two directions are parallel where the sine of their angle is at most 8 times
    the epsilon of the dtype. Rounding adds up over many moves, and can turn
    parallel objects further than that. Where two objects touch, [~hit] depends
    on rounding. A NaN in the numbers that decide counts as a hit, so that the
    NaN of the result is kept. *)

(** {1:objects Objects}

    In every module, [move m x] is [x] moved by [m]. A motion keeps lengths and
    angles. A mirror reverses turns, so no motion gives a mirror image.
    {!Algebra} has its formula.

    A function that measures to a point is in the module of the other object,
    and takes the point last. A meeting is in the module of the object whose
    section comes first below. It is named [meet] between two objects of one
    kind, and for the second kind otherwise. *)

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

  val scale : ('b, 'd) line -> ('b, 'd) number -> ('b, 'd) line
  (** [scale l factor] is [l] scaled from the origin by [factor], which must be
      positive. *)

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
  (** [meet_plane l p] is the point where [l] crosses [p], which may be behind
      the start of a ray along [l] ({!section-meetings}). It misses where they
      are parallel, and so where [l] lies in [p]. *)

  val meet_sphere :
    ('b, 'd) line ->
    ('b, 'd) sphere ->
    (enter:('b, 'd) point * leave:('b, 'd) point * hit:'d Nx.bool_t)
  (** [meet_sphere l s] is the points where [l] enters and leaves [s], along
      [l]'s direction. Where it misses, both are the point of [l] nearest to the
      center. Their gradient grows without bound as [l] nears a tangent. It
      misses where [s] is a plane, which {!meet_plane} takes.

      A ray along [l] meets [s] where [hit] holds and [leave] is ahead of its
      start ({!section-meetings}). If [enter] is not ahead too, the ray starts
      inside [s]. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) line
  (** [normalize l] is the line that the six numbers [l] stand for, such as a
      mean of lines. It is the axis of the twist [l], and commutes with {!move}.
      It is NaN where the first three numbers are zero. *)
end

(** Planes. *)
module Plane : sig
  val make : point:('b, 'd) point -> normal:('b, 'd) vector -> ('b, 'd) plane
  (** [make ~point ~normal] is the plane through [point] at a right angle to
      [normal]. *)

  val through :
    ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) plane
  (** [through p q r] is the plane of three points. They turn counterclockwise
      seen from the side its normal points to. They must not be on one line,
      where the normal is NaN or, by rounding, any direction. *)

  val move : ('b, 'd) motion -> ('b, 'd) plane -> ('b, 'd) plane
  (** [move m p] is [p] moved by [m]. *)

  val scale : ('b, 'd) plane -> ('b, 'd) number -> ('b, 'd) plane
  (** [scale p factor] is [p] scaled from the origin by [factor], which must be
      positive. *)

  val signed_distance : ('b, 'd) plane -> ('b, 'd) point -> ('b, 'd) number
  (** [signed_distance p x] is the distance from [x] to [p], positive on the
      side [p]'s normal points to. *)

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
  (** [meet_sphere p s] is the circle that [p] cuts in [s]. Its normal is [p]'s,
      turned around for a negative multiple of a sphere. It misses where [s] is
      a plane, which {!meet} takes. *)

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) plane
  (** [normalize p] is the plane of the four numbers [p], such as a mean of
      planes, scaled to a normal of length 1. It is NaN where the first three
      numbers are zero. *)
end

(** Spheres, and points and planes among them.

    {!Sphere.inner_product} is linear in each argument, and spheres whose last
    number is 1 may be averaged. {!Sphere.make}, {!Sphere.through} and
    {!Sphere.of_point} return such spheres. Their mean has the mean of the
    centers, and its squared radius is the mean of the squared radii less the
    centers' mean squared distance to their mean. Where that is negative, as for
    the mean of two points, no point satisfies the five numbers, and
    {!Sphere.signed_distance} is the distance to the center.

    {!Sphere.of_surface}, {!Sphere.normalize} and {!Sphere.scale} return another
    last number. In a mean each center counts in proportion to it.

    The five numbers hold a squared distance to the origin. With [d] the
    greatest distance of the centers to the origin and [ε] the dtype's epsilon,
    an inner product has an error of about [d² ε] times the last numbers of both
    spheres, a radius [r] of about [d² ε / r], and the radius of a point, which
    should be 0, of about [d √ε]. {!Sphere.signed_distance} has the radius's
    error, so for a point it is coarser than {!Point.distance}. The gradient by
    the five numbers of a point is large for the same reason. Where that
    matters, a program must work in a frame near the spheres, or keep centers
    and radii and measure with {!Point.distance}. *)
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

  val of_surface :
    point:('b, 'd) point ->
    normal:('b, 'd) vector ->
    curvature:('b, 'd) number ->
    ('b, 'd) sphere
  (** [of_surface ~point ~normal ~curvature] is the sphere through [point] that
      has there the normal [normal], of any length but 0, and the curvature
      [curvature], the inverse of its radius. Its outside is the side [normal]
      points to. Where [curvature] is negative the normal points to the center,
      and where it is 0 the sphere is a plane.

      Its {!inner_product} with itself is 1 up to rounding, so {!normalize}
      leaves it as it is. It has finite derivatives at every curvature. A
      program that fits a sphere or a plane, whichever is closer, can descend on
      these seven numbers. *)

  val move : ('b, 'd) motion -> ('b, 'd) sphere -> ('b, 'd) sphere
  (** [move m s] is [s] moved by [m]. *)

  val scale : ('b, 'd) sphere -> ('b, 'd) number -> ('b, 'd) sphere
  (** [scale s factor] is [s] scaled from the origin by [factor], which must be
      positive. It divides the last of the five numbers by [factor], so that the
      {!inner_product} of two spheres scaled alike does not change. On the
      scaled radii and distances the formulas of {!inner_product} give [factor²]
      times that. *)

  val center : ('b, 'd) sphere -> ('b, 'd) point
  (** [center s] is the center of [s]. It is not finite for a plane. *)

  val radius : ('b, 'd) sphere -> ('b, 'd) number
  (** [radius s] is the radius of [s], and infinite for a plane. Its gradient is
      NaN for a plane. It is 0 for five numbers that no point satisfies, as
      rounding may leave those of a point. [inner_product s s] is negative
      there. *)

  val curvature : ('b, 'd) sphere -> ('b, 'd) number
  (** [curvature s] is the inverse of the {!radius} of [s]. It is 0 for a plane
      and negative for a negative multiple of a sphere. It is 0 with a zero
      gradient where [inner_product s s] is not positive, so for a point it is 0
      or, by rounding, any great number. *)

  val normal_at : ('b, 'd) sphere -> ('b, 'd) point -> ('b, 'd) vector
  (** [normal_at s p] is the vector of length 1 along which {!signed_distance}
      grows at [p], which need not be on [s]. It is [(0, 0, 1)] at the center of
      [s]. *)

  val signed_distance : ('b, 'd) sphere -> ('b, 'd) point -> ('b, 'd) number
  (** [signed_distance s p] is the distance from [p] to the surface of [s],
      negative inside. For a point it is the distance, and for a plane
      {!Plane.signed_distance}, so that one call measures a set that mixes them.
  *)

  val closest : ('b, 'd) sphere -> ('b, 'd) point -> ('b, 'd) point
  (** [closest s p] is the point of [s] closest to [p], [p] less its
      {!signed_distance} along {!normal_at}. From the center of a sphere it is
      the point whose z is greatest, or least for a negative multiple. At the
      center its derivative is that of a shift of [p]. It is the center where no
      point satisfies [s]. *)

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

  val normalize : (float, 'b, 'd) Nx.t -> ('b, 'd) sphere
  (** [normalize s] is the positive multiple of the five numbers [s], such as a
      mean of spheres, whose {!inner_product} with itself is 1. The product of
      two of them that cross is the cosine of the angle between their normals.

      It is NaN where no point satisfies [s]. For a point it is not finite or,
      by rounding, holds great numbers. A network should put out the arguments
      of {!of_surface}, which make a sphere or a plane for any normal but 0,
      within this module's rounding. *)
end

(** Circles. *)
module Circle : sig
  val make :
    center:('b, 'd) point ->
    normal:('b, 'd) vector ->
    radius:('b, 'd) number ->
    ('b, 'd) circle
  (** [make ~center ~normal ~radius] is the circle of center [center] and radius
      [radius], whose sign is dropped, in the plane at a right angle to
      [normal]. *)

  val through :
    ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) point -> ('b, 'd) circle
  (** [through p q r] is the circle of three points. They turn counterclockwise
      seen from the tip of its normal. They must not be on one line, where it is
      not finite or, by rounding, any large circle. In float32 its gradient may
      not be finite for points closer than 1e-4. *)

  val move : ('b, 'd) motion -> ('b, 'd) circle -> ('b, 'd) circle
  (** [move m c] is [c] moved by [m]. *)

  val scale : ('b, 'd) circle -> ('b, 'd) number -> ('b, 'd) circle
  (** [scale c factor] is [c] scaled from the origin by [factor], which must be
      positive. *)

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
      numbers [c], such as a mean of circles. Its radius is that of [c] scaled
      to a normal of length 1, and 0 where no point satisfies [c], as
      {!Sphere.radius}. It is [c] where [c] is a circle, and commutes with
      {!move}. It is NaN where the normal is zero, as for the mean of a circle
      and its opposite. *)
end

(** {1:formulas Formulas} *)

(** Formulas of geometric algebra.

    Geometric algebra computes with planes, lines and other objects of space by
    adding and multiplying them. It starts from vectors and their
    {e geometric product} [u * v], which is associative and distributes over
    sums. The square [u * u] is the number [|u|²]. Two vectors at a right angle
    anticommute, [u * v = -(v * u)], because the square of [u + v] is then
    [|u|² + |v|²]. The {e inner product} of two vectors is the number
    [(u * v + v * u) / 2], and their {e outer product} is the rest of [u * v].

    Every vector is a sum of {e basis vectors}, each times a number. [E 1],
    [E 2] and [E 3] have length 1 and lie along the x, y and z axes. Two more,
    [Infinity] and [Origin], of square 0 and inner product -1, give objects a
    place. A {e blade} is a product of different basis vectors, with a
    correction where it holds both [Infinity] and [Origin] ({!Algebra.blade}).
    The number of its vectors is its {e grade}. An {e element} is a sum of
    {e parts}, each a blade times its {e coefficient}, which is a float or one
    {!number} per object.

    The element of the plane of the points [x] with [n · x = k] is
    [n + k Infinity], and that of a point [x] is
    [x + |x|² / 2 Infinity + Origin], both of grade 1. The inner product of two
    points is minus half the square of their distance. A line has grade 2.
    {!Algebra.of_line} and its like take the tensor of a kind to its element,
    and {!Algebra.to_line} and its like take it back. {!Algebra.read} and
    {!Algebra.write} do so for any numbers, on the blades that a
    {!Algebra.type-basis} lists.

    A product from both sides by a vector [n] of length 1 mirrors. For a vector
    [v] along [n], [n * v * n] is [v]. For a [v] at a right angle to [n] it is
    [-v], since the two anticommute. The image of [v] in a mirror through the
    origin whose normal is [n] is the opposite, [-(n * v * n)]. The plane
    [p = n + k Infinity] puts the mirror where the plane is.

    In the image of a product of two vectors the two signs cancel, so the image
    of an element [l] of grade 2 is [p * l * p]. The element of a line is the
    {!type-twist} that turns around it. A mirror reverses turns, so the image of
    that twist turns around the mirrored line the other way. It is the element
    of the mirrored line with its direction reversed, and a minus sign restores
    the direction:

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
    - A result has the broadcast batch of the formula's tensors, those of parts
      that vanish included. *)
module Algebra : sig
  (** {1:bases Basis vectors and bases} *)

  (** The type for basis vectors. The inner product of [Infinity] with [Origin]
      is -1, so [Origin * Infinity + Infinity * Origin] is -2. Every other pair
      of different basis vectors anticommutes. *)
  type basis_vector =
    | E of int
        (** [E i] has square 1 for [i > 0] and square -1 for [i < 0]. [i] must
            not be 0. The kinds use [E 1], [E 2] and [E 3]. *)
    | Infinity  (** The point at infinity, of square 0. *)
    | Origin  (** The point at the origin, of square 0. *)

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
      [[[]; [E 1]; [E 2]; [E 1; E 2]]].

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
      at its place in [x]'s last axis. *)

  val write : basis -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
  (** [write basis a] is the tensor that [read basis] takes to [a]. It holds
      zero for a blade that [a] lacks.

      Raises [Invalid_argument] if [a] has a part on a blade that is not in
      [basis], and names the blade, or if [a] is made of floats alone, which
      give the result no dtype. *)

  val of_number : ('b, 'd) number -> ('b, 'd) t
  (** [of_number x] is [x] on the blade [[]]. *)

  val to_number : ('b, 'd) t -> ('b, 'd) number
  (** [to_number a] is the number that {!of_number} takes to [a]. The inner
      product of two elements [u] and [v] of grade 1 is
      [to_number (grade 0 (u * v))], or {!inner}[ u v]. For a point and a plane
      [p] whose normal has length 1, it is their {!Plane.signed_distance}.
      {!Sphere.inner_product} gives the opposite, since the element of
      [Sphere.of_plane p] is [-of_plane p].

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

  (** {1:operations Operations}

      Inside [Algebra.( … )] these operators hide those on integers, and [read],
      [write], [grade] and [exp] a program's own. *)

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
      the normals are equal, the direction is zero, and the moment is the normal
      times the distance from [p] to [q]. *)

  val reverse : ('b, 'd) t -> ('b, 'd) t
  (** [reverse a] is [a] with the vectors of each blade in the opposite order.
      [reverse (a * b)] is [reverse b * reverse a]. *)

  val grade : int -> ('b, 'd) t -> ('b, 'd) t
  (** [grade k a] is the parts of [a] on the blades of [k] vectors. The parts
      that it leaves out have been computed. *)

  val inner : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) number
  (** [inner a b] is [to_number (grade 0 (a * b))], and computes no other part.

      Raises [Invalid_argument] if [a] and [b] are made of floats alone. *)

  val norm2 : ('b, 'd) t -> ('b, 'd) number
  (** [norm2 a] is [inner a (reverse a)], the sum of the squares of [a]'s
      numbers where its blades hold only [E i] of square 1.

      Raises [Invalid_argument] if [a] is made of floats alone. *)

  val coefficient : basis_vector list -> ('b, 'd) t -> ('b, 'd) number
  (** [coefficient b a] is the number of [a] on [blade b], zero if it has none.

      Raises [Invalid_argument] if {!blade} raises on [b], or if [a] is made of
      floats alone. *)

  val without : basis -> ('b, 'd) t -> ('b, 'd) t
  (** [without basis a] is [a] less its parts on the blades of [basis].

      Raises [Invalid_argument] where {!read} raises on [basis]. *)

  val where : 'd Nx.bool_t -> ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [where c a b] is [a] where [c] holds and [b] elsewhere. It has the parts
      of both. The shape of [c] broadcasts with their batch.

      Raises [Invalid_argument] if the shapes do not broadcast, or if [a] and
      [b] are both made of floats alone. *)

  val matrix : basis -> (('b, 'd) t -> ('b, 'd) t) -> (float, 'b, 'd) Nx.t
  (** [matrix basis f] is the matrix of the linear map [f], whose column [i] is
      [f] of the [i]th blade as {!write} gives it. Its product with the column
      [x] is [write basis (f (read basis x))].

      [f] is given blades whose coefficients are floats, so a function that
      refuses an element made of floats alone, such as {!coefficient}, raises on
      its argument. {!inner} with an element that holds a tensor does not.

      Raises [Invalid_argument] if [f] of a blade has a part on a blade that is
      not in [basis], or if [f] of every blade is made of floats alone. *)

  val sandwich : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
  (** [sandwich m x] is the parts of [m * x * reverse m] of the grades that [x]
      has. For a motion or a plane [m] the others are zero up to rounding, and
      {!to_line} and its like refuse them.

      Where [m] is a motion with [m * reverse m] equal to 1, it is [x] moved.
      Where [m] is a plane whose normal has length 1, its opposite
      [-sandwich m x] is the mirror image of a point, a plane, a line or a
      sphere [x]. Without the minus sign, which {!Algebra} explains, a line and
      a plane's normal are reversed, and a sphere's inside is its outside. A
      circle with the image of its normal is [sandwich m x].

      Twice an [m] gives four times the result. *)

  val exp : ('b, 'd) t -> ('b, 'd) t
  (** [exp a] is the exponential [1 + a + a * a / 2 + …] of an [a] whose parts
      are on blades [[E i; E j]] and [[E i; Infinity]].

      The element of [Motion.exp v] is [exp (of_float (-0.5) * of_line v)].
      {!sandwich} multiplies by it twice, hence the half. Without the minus sign
      it is the inverse. A part of a twist on [[E i; E j]] turns [E i] towards
      [E j], and one on [[E i; Infinity]] is a velocity along [E i]. The
      derivatives of [exp] are finite at zero too.

      Raises [Invalid_argument] if [a] has a part on any other blade or on one
      that holds an [E i] of square -1, if [a] turns in two planes that share no
      vector, as [[E 1; E 2]] and [[E 3; E 4]] do, or if [a] is made of floats
      alone. {!of_number} takes a constant angle at a dtype. *)

  (** {1:conversions Conversions}

      [of_k x] is the element of a tensor [x] of kind [k].

      [to_k a] is the tensor of kind [k] whose element is a multiple of [a].
      Where the type fixes a length, as a line's direction, or a point's weight,
      [to_k] divides by a number to reach it. It is not finite where that number
      is zero. It does nothing else for free numbers, so a sum of two lines must
      still go through {!Line.normalize}. It raises [Invalid_argument] if [a]
      has a part on a blade that the kind lacks, or if [a] is made of floats
      alone. *)

  val vector_basis : basis
  (** [vector_basis] and the bases below are the blades of each kind's numbers,
      in order, for {!read}, {!write} and {!matrix}. [vector_basis] is [E 1],
      [E 2] and [E 3]. The {!sandwich} of a vector by a motion also has a part
      on [Infinity], and {!without} it is the turned vector.

      A point has no such basis, since its element also has parts that its three
      numbers do not hold. {!of_point} computes them. *)

  val line_basis : basis
  (** The blades of a line and of a twist. *)

  val plane_basis : basis
  val sphere_basis : basis

  val circle_basis : basis
  (** The blades of a circle. They hold a line too:
      [write circle_basis (of_line l)] is the limit of circles whose radii grow
      without end. {!Circle.move} moves it as {!Line.move} moves [l], and the
      functions that read a circle are not for it. *)

  val motion_basis : basis

  val of_motion : ('b, 'd) motion -> ('b, 'd) t
  (** [of_motion m] is [m] as a product of planes. The element of
      [Motion.chain [ a; b ]] is [of_motion a * of_motion b]. *)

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
  (** [to_line a] is [a] with a direction of length 1. *)

  val of_plane : ('b, 'd) plane -> ('b, 'd) t
  (** [of_plane p] is [n + k Infinity]. *)

  val to_plane : ('b, 'd) t -> ('b, 'd) plane
  (** [to_plane a] is [a] with a normal of length 1. *)

  val of_sphere : ('b, 'd) sphere -> ('b, 'd) t
  (** [of_sphere s] is [v + k Infinity + w Origin]. *)

  val to_sphere : ('b, 'd) t -> ('b, 'd) sphere
  (** [to_sphere a] is the numbers of [a], undivided, with their sign. The
      element of a plane must be negated first, [to_sphere (-of_plane p)].
      Without the minus sign its outside is the side opposite its normal. *)

  val of_circle : ('b, 'd) circle -> ('b, 'd) t
  (** [of_circle c] is the outer product of the plane that holds [c] and a
      sphere that cuts the plane in [c]. *)

  val to_circle : ('b, 'd) t -> ('b, 'd) circle
  (** [to_circle a] is [a] with a plane whose normal has length 1. The circle of
      {!Sphere.meet} is [to_circle (wedge (of_sphere s) (of_sphere t))], a
      formula that loses digits away from the origin. *)

  (** {1:recipes Other products and maps}

      Below, [i] is [blade [E 1; E 2; E 3; Infinity; Origin]], whose square is
      -1. All but the rate of change lose digits away from the origin.

      - The {e dual} of [a] is [a * -i], and [a * i] undoes it. The circle
        through three points is the dual of their outer product.
      - The {e inner product} of an [a] of grade [r] and a [b] of grade [s],
        with [r <= s], is [grade (s - r) (a * b)]. It is zero where a point [a]
        is on [b], and where a plane or a sphere [a] is at a right angle to [b],
        as a plane is to a line along its normal. The outer product is zero
        where a line or a circle [b] lies on the plane or the sphere.
      - The rate of change of an [x] of grade [k] that moves with the twist [v]
        is [grade k (x * of_line v)]. It must be read with {!write}, since
        {!to_line} and its like would scale it. {!Twist.rate_sphere} is that of
        a sphere.
      - A {e scaling} by [s > 0] from the origin is the {!sandwich} by
        [d = s + of_float 1. - (s - of_float 1.) * blade [Infinity; Origin]],
        where [s] is the {!of_number} of the factor. From the point to which a
        motion [m] shifts the origin, it is
        [sandwich m (sandwich d (sandwich (reverse m) x))]. {!Sphere.scale} and
        its like scale the kinds from the origin.
      - The {e transversion} by the vector [a] inverts a point [x] to
        [x / |x|²], adds [a] and inverts the sum. It is the {!sandwich} by
        [of_float 1. - read vector_basis a * blade [Origin]]. It takes spheres
        and planes to spheres, and circles and lines to circles. What goes
        through [-a / |a|²] has a plane or a line for image, where {!to_circle}
        is not finite or, by rounding, any large circle.
      - The {e point pair} of two points [p] and [q] is their outer product [a].
        Its outer product with a point is zero where the point is [p] or [q].
        With [e] the vector [grade 1 (blade [Infinity] * a)] and [h] the
        {!of_number} of the root of [to_number (grade 0 (a * a))], [p] is
        [to_point (grade 1 ((a - h) * e))] and [q] is
        [to_point (grade 1 ((a + h) * e))]. *)
end
