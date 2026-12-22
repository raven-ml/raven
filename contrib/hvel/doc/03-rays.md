# What a ray hits

A lamp hangs over a table. Which point of the table does its beam light, and is
there a ball in the way?

```ocaml {.run}
#require "hvel"
#require "nx"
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

## A plane

A beam is a `Line`, and it meets the table in a point:

```ocaml {.run}
let table = Plane.make ~point:(vec [ 0.; 0.; 1. ]) ~normal:(vec [ 0.; 0.; 1. ])
let lamp = vec [ 0.; 0.; 3. ]

let () =
  let beam = Line.through lamp (vec [ 0.5; 0.; 2. ]) in
  let ~point, ~hit = Line.meet_plane beam table in
  show point;
  Nx.print hit
```

```output
val table : (Nx.Dtype.float32_elt, Nx.host) Hvel.plane =
  float32 [4] [0, 0, 1, 1]
val lamp : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [0, 0, 3]
float32 [3] [1, 0, 1]
bool [] true
```

The beam falls 2 m and lights the table 1 m to the side.

## A miss

Two more beams leave the lamp, one level and one that points up:

```ocaml {.run}
let level = vec [ 1.; 0.; 3. ] and up = vec [ 0.5; 0.; 4. ]

let () =
  let look towards =
    let ~point, ~hit = Line.meet_plane (Line.through lamp towards) table in
    show point;
    Nx.print hit
  in
  look level;
  look up
```

```output
val level : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [1, 0, 3]
val up : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [0.5, 0, 4]
float32 [3] [0, 0, 0]
bool [] false
float32 [3] [-1, 0, 1]
bool [] true
```

The level beam never meets the table, and `~hit` is `false`. The function still
returns a point, a placeholder. A program that ignores `~hit` computes with it,
without an error. OCaml has the program write `~hit:_` or `..` to leave it out.

The beam that points up doesn't light the table either, yet its `~hit` is `true`
and its point is on the table. A line extends both ways, and this one goes
through the table behind the lamp. A ray meets the table where `~hit` holds and
the point is ahead of the ray's start (the section Meetings of
[`hvel.mli`](../lib/hvel.mli)):

```ocaml {.run}
let ahead start towards point =
  let along = Nx.vecdot (Nx.sub point start) (Nx.sub towards start) in
  Nx.greater_s along 0.

let () =
  let ends = Nx.stack [ vec [ 0.5; 0.; 2. ]; level; up ] in
  let ~point, ~hit = Line.meet_plane (Line.through lamp ends) table in
  let lit = Nx.logical_and hit (ahead lamp ends point) in
  let nowhere = Nx.full_like point Float.nan in
  show (Nx.where (Nx.unsqueeze ~axes:[ -1 ] lit) point nowhere)
```

```output
val ahead :
  (float, 'a, 'b) Nx.t ->
  (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t -> 'b Nx.bool_t = <fun>
float32 [3; 3]
[[1, 0, 1],
 [nan, nan, nan],
 [nan, nan, nan]]
```

In a batch some rays hit and others miss, so a function cannot raise or return an
option for the whole. It returns the truth value of each, and the program chooses
what a miss gives. `lit` has one element for each beam and `point` has three,
hence the `Nx.unsqueeze`.

A gradient passes through the choice too. On a miss it is finite, so one miss in a
batch does not spoil the gradient of the others.

## A sphere

A line enters a sphere and leaves it:

```ocaml {.run}
let ball = Sphere.make ~center:(vec [ 0.5; 0.; 2. ]) ~radius:(number 0.3)

let () =
  let beam = Line.through lamp (vec [ 0.5; 0.; 2. ]) in
  let ~enter, ~leave, ~hit = Line.meet_sphere beam ball in
  show enter;
  show leave;
  Nx.print hit
```

```output
val ball : (Nx.Dtype.float32_elt, Nx.host) Hvel.sphere =
  float32 [5] [0.5, 0, 2, 2.08, 1]
float32 [3] [0.366, 0, 2.268]
float32 [3] [0.634, 0, 1.732]
bool [] true
```

The beam enters the ball 2.27 m up, above the table, so the ball is in the way.

A ray may start inside the ball, with the entry behind it and the exit ahead. Its
test is therefore on the exit (`Line.meet_sphere` in
[`hvel.mli`](../lib/hvel.mli)):

```ocaml {.run}
let ray_meets start towards sphere =
  let ray = Line.through start towards in
  let ~enter:_, ~leave, ~hit = Line.meet_sphere ray sphere in
  Nx.logical_and hit (ahead start towards leave)

let () =
  Nx.print (ray_meets lamp (vec [ 0.5; 0.; 2. ]) ball);
  Nx.print (ray_meets lamp up ball)
```

```output
val ray_meets :
  ('a, 'b) Hvel.point ->
  ('a, 'b) Hvel.point ->
  ('a, 'b) Hvel.sphere -> (bool, Nx.Dtype.bool_elt, 'b) Nx.t = <fun>
bool [] true
bool [] false
```

Two planes meet in a line, and a plane or a sphere cuts a sphere in a circle. They
are `Plane.meet`, `Plane.meet_sphere` and `Sphere.meet`, with the same `~hit`.

[`02-depth-image`](../examples/02-depth-image/README.md) sends a ray through each
pixel of a camera and keeps the nearest of four objects.

<!-- quill 819b0879eb615e787e57915cc3a0d337 -->
