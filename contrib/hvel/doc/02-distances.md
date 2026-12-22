# What it is near

A drone flies in a hall. Before each move it needs its distance to the floor, a
cable and a lamp, and the way that leads away from the nearest.

```ocaml {.run}
#require "hvel"
#require "nx"
#require "rune"
```

```ocaml {.run}
open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let number x = Nx.scalar Nx.float32 x

(* Prints [x] to three decimals. *)
let show x =
  Nx.print (Nx.add_s (Nx.div_s (Nx.round (Nx.mul_s x 1000.)) 1000.) 0.)
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val number : float -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
```

## One function for each kind

The function that measures to a point is in the module of the other object, and
takes the point last:

```ocaml {.run}
let drone = vec [ 2.; 1.; 3. ]
let floor = Plane.make ~point:(vec [ 0.; 0.; 0. ]) ~normal:(vec [ 0.; 0.; 1. ])
let cable = Line.through (vec [ 0.; 2.; 3. ]) (vec [ 5.; 2.; 3. ])
let lamp = Sphere.make ~center:(vec [ 2.; 1.; 5. ]) ~radius:(number 0.5)

let () =
  show (Plane.signed_distance floor drone);
  show (Line.distance cable drone);
  show (Sphere.signed_distance lamp drone);
  show (Point.distance (vec [ 2.; 1.; 5. ]) drone)
```

```output
val drone : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [2, 1, 3]
val floor : (Nx.Dtype.float32_elt, Nx.host) Hvel.plane =
  float32 [4] [0, 0, 1, 0]
val cable : (Nx.Dtype.float32_elt, Nx.host) Hvel.line =
  float32 [6] [1, 0, 0, 0, 3, -2]
val lamp : (Nx.Dtype.float32_elt, Nx.host) Hvel.sphere =
  float32 [5] [2, 1, 5, 14.875, 1]
float32 [] 3
float32 [] 1
float32 [] 1.5
float32 [] 2
```

The drone is 3 m above the floor, 1 m from the cable and 1.5 m from the lamp,
whose center is 2 m away.

A distance to a plane or a sphere has a sign. It is negative behind the plane,
where its normal does not point, and inside the sphere. A test such as
`distance < 0.2` then also finds a drone that is already under the floor. A line
is infinite, so the distance to the cable holds past its two ends too.

## The nearest point

`Line.closest` is the point of a line nearest to another point. The nearest
points of a plane and a sphere lie along the normal and along the ray from the
center, at the signed distance:

```ocaml {.run}
let () =
  show (Line.closest cable drone);
  let along n d = Nx.sub drone (Nx.mul (Nx.unsqueeze ~axes:[ -1 ] d) n) in
  show (along (Plane.normal floor) (Plane.signed_distance floor drone));
  let outward = Line.direction (Line.through (Sphere.center lamp) drone) in
  show (along outward (Sphere.signed_distance lamp drone))
```

```output
float32 [3] [2, 2, 3]
float32 [3] [2, 1, 0]
float32 [3] [2, 1, 4.5]
```

A distance has one element for one object, with no axis for its numbers.
`Nx.unsqueeze ~axes:[ -1 ]` gives it that axis, so that it multiplies a vector.

`Line.closest_points` measures between two lines. A second cable crosses the hall
under the first:

```ocaml {.run}
let () =
  let other = Line.through (vec [ 3.; 0.; 2.2 ]) (vec [ 3.; 5.; 2.2 ]) in
  let ~first, ~second = Line.closest_points cable other in
  show first;
  show second;
  show (Point.distance first second)
```

```output
float32 [3] [3, 2, 3]
float32 [3] [3, 2, 2.2]
float32 [] 0.8
```

The two pass 80 cm from one another, 3 m along the first.

## Away from it

A distance differentiates, and its gradient by the point has length 1 and points
away from the object:

```ocaml {.run}
let () =
  show (Rune.grad' (Line.distance cable) drone);
  show (Rune.grad' (Sphere.signed_distance lamp) drone)
```

```output
float32 [3] [0, -1, 0]
float32 [3] [0, 0, -1]
```

A step against the first gradient brings the drone to the cable. On the cable
itself every way leads away, and the gradient there is zero (the preamble of
[`hvel.mli`](../lib/hvel.mli)). A solver that needs to know which way it missed
takes the vector `Nx.sub drone (Line.closest cable drone)`.

## A room of planes, balls and points

A point, a plane and a sphere can all be written as five numbers, those of the
kind `sphere`. One tensor then holds a scene, and one call measures all of it:

```ocaml {.run}
let scene =
  Nx.stack [ Sphere.of_plane floor; Sphere.of_point (vec [ 4.; 1.; 3. ]); lamp ]

let () =
  let gaps = Sphere.signed_distance scene drone in
  show gaps;
  Nx.print (Nx.argmin ~axis:0 gaps)
```

```output
val scene : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3; 5]
  [[-0, -0, -1, -0, 0],
   [4, 1, 3, 13, 1],
   [2, 1, 5, 14.875, 1]]
float32 [3] [3, 2, 1.5]
int64 [] 2
```

`Sphere.of_plane` keeps the plane's outside on the side of its normal. The nearest
is the lamp, at index 2.

The five numbers hold the square of the distance to the origin, so they lose
digits far from it, as the preamble of `Sphere` in
[`hvel.mli`](../lib/hvel.mli) states. In float32 a
point 3 m from the origin measures as a sphere with a radius of about a
millimetre, and one 3 km away as a sphere with a radius of about a metre. On a
large map, move the scene to a frame near the drone, or measure with
`Point.distance`.

<!-- quill efdcc6ac4feafed9c262d833d36520ca -->
