# An object of many points

A scan of a chair is a cloud of points. Three chairs of that shape stand in a
room, each at its own pose. Where are all their points?

```ocaml {.run}
#require "hvel"
#require "nx"
#require "rune"
```

```ocaml {.run}
open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let rows xs = Nx.stack (List.map vec xs)

(* Prints [x] to three decimals. *)
let show x =
  Nx.print (Nx.add_s (Nx.div_s (Nx.round (Nx.mul_s x 1000.)) 1000.) 0.)
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val rows : float list list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
```

```ocaml {.run}
let shape x = Format.printf "%a@." Nx.pp_shape (Nx.shape x)

let chair =
  rows [ [ 0.2; 0.2; 0. ]; [ -0.2; 0.2; 0. ]; [ 0.; -0.2; 0. ]; [ 0.; 0.; 1. ] ]

let room_of_chair =
  Motion.of_translation (rows [ [ 1.; 0.; 0. ]; [ 2.; 0.; 0. ]; [ 3.; 0.; 0. ] ])
```

```output
val shape : ('a, 'b, 'c) Nx.t -> unit = <fun>
val chair : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [4; 3]
  [[0.2, 0.2, 0],
   [-0.2, 0.2, 0],
   [0, -0.2, 0],
   [0, 0, 1]]
val room_of_chair : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [3; 8]
  [[1, 0, 0, 0, 0, 0.5, 0, 0],
   [1, 0, 0, 0, 0, 1, 0, 0],
   [1, 0, 0, 0, 0, 1.5, 0, 0]]
```

Four points are enough to see the shapes. `chair` is `[4; 3]` and `room_of_chair`
is `[3; 8]`. The last axis holds the numbers of one object and the axes before it
are the batch, 4 points and 3 motions.

## One motion, many points

A motion of shape `[8]` has no batch, and moves any batch of points:

```ocaml {.run}
let () = shape (Point.move (Nx.get [ 0 ] room_of_chair) chair)
```

```output
[4; 3]
```

## Many motions, many points

The last axis of one batch, the one before the numbers, meets the last axis of the
other. Here 3 motions meet 4 points, and the call raises:

```ocaml {.run}
let () =
  try shape (Point.move room_of_chair chair)
  with Invalid_argument message -> print_endline message
```

```output
Hvel.Point.move: a motion of shape [3; 8] and a point of shape [4; 3] do not broadcast
```

Each motion has to meet every point, so the motions need an axis of extent 1 where
the points have theirs:

```ocaml {.run}
let every_chair = Point.move (Nx.unsqueeze ~axes:[ 1 ] room_of_chair) chair
let () = shape every_chair
```

```output
val every_chair : (Nx.Dtype.float32_elt, Nx.host) Hvel.point =
  float32 [3; 4; 3]
  [[[1.2, 0.2, 0],
    [0.8, 0.2, 0],
    [1, -0.2, 0],
    [1, 0, 1]],
   [[2.2, 0.2, 0],
    [1.8, 0.2, 0],
    [2, -0.2, 0],
    [2, 0, 1]],
   [[3.2, 0.2, 0],
    [2.8, 0.2, 0],
    [3, -0.2, 0],
    [3, 0, 1]]]
[3; 4; 3]
```

The motions are now `[3; 1; 8]`, and the result has the 4 points of each of the 3
chairs.

## When the numbers agree

With as many motions as points, nothing raises:

```ocaml {.run}
let () =
  let four = Motion.of_translation chair in
  shape (Point.move four chair);
  shape (Point.move (Nx.unsqueeze ~axes:[ 1 ] four) chair)
```

```output
[4; 3]
[4; 4; 3]
```

The first call moved point `i` by motion `i`. That is right for a list of poses
with one point for each, and wrong for four chairs. A program that worked with 32
motions and 100 points can be wrong from the day it gets 32 points, so write the
`Nx.unsqueeze` even where the program runs without it.

## Every point and every object

The same rule compares a cloud with many planes, or a camera's rays with many
balls. Give each its own axis:

```ocaml {.run}
let walls =
  Plane.make
    ~point:(rows [ [ 0.; 0.; 0. ]; [ 3.1; 0.; 0. ] ])
    ~normal:(rows [ [ 1.; 0.; 0. ]; [ -1.; 0.; 0. ] ])

let () =
  let gaps = Plane.signed_distance walls (Nx.unsqueeze ~axes:[ 2 ] every_chair) in
  shape gaps;
  show (Nx.min ~axes:[ 1 ] gaps)
```

```output
val walls : (Nx.Dtype.float32_elt, Nx.host) Hvel.plane =
  float32 [2; 4]
  [[1, 0, 0, 0],
   [-1, 0, 0, -3.1]]
[3; 4; 2]
float32 [3; 2]
[[0.8, 1.9],
 [1.8, 0.9],
 [2.8, -0.1]]
```

The points are `[3; 4; 1; 3]` and the walls `[2; 4]`, so the gaps are
`[3; 4; 2]`: chairs, points, walls. A distance is one number and has no axis of its
own. The least over the points says how far each chair is from each wall, and the
third is 10 cm through the second wall.

## One number for each object

An angle, a radius or a distance has the shape of the batch alone. Three angles
are `[3]`. A file or a layer often gives `[3; 1]`, and hvel reads that as a batch
of two axes:

```ocaml {.run}
let () =
  let axis = rows [ [ 0.; 0.; 1. ]; [ 0.; 0.; 1. ]; [ 0.; 0.; 1. ] ] in
  let angle = rows [ [ 0.1 ]; [ 0.2 ]; [ 0.3 ] ] in
  shape (Motion.of_axis_angle ~axis ~angle);
  shape (Motion.of_axis_angle ~axis ~angle:(Nx.squeeze ~axes:[ 1 ] angle))
```

```output
[3; 3; 8]
[3; 8]
```

The first is nine motions, every angle about every axis.

## One at a time

A longer function is easier to write for one object. `Rune.vmap'` then applies it
to a batch, and no axis has to be placed:

```ocaml {.run}
let () =
  let top room_of_chair = Nx.max ~axes:[ 0 ] (Point.move room_of_chair chair) in
  show (Rune.vmap' top room_of_chair)
```

```output
float32 [3; 3]
[[1.2, 0.2, 1],
 [2.2, 0.2, 1],
 [3.2, 0.2, 1]]
```

[`05-bin`](../examples/05-bin/README.md) finds which of four parts stick through a
side of a bin.

<!-- quill 9999dabb7a0516edec65d4269027f8ed -->
