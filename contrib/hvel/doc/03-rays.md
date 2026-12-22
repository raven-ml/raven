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

A level beam never meets the table. The function still returns a point:

```ocaml {.run}
let level = Line.through lamp (vec [ 1.; 0.; 3. ])

let () =
  let ~point, ~hit = Line.meet_plane level table in
  show point;
  Nx.print hit
```

```output
val level : (Nx.Dtype.float32_elt, Nx.host) Hvel.line =
  float32 [6] [1, 0, 0, 0, 3, 0]
float32 [3] [0, 0, 0]
bool [] false
```

These three numbers stand for nothing. A program that ignores `~hit` goes on with
them, and nothing fails. OCaml has the program write `~hit:_` or `..` to leave it
out.

In a batch some lines hit and others miss, so a function cannot raise or return an
option for the whole. It returns the truth value of each, and the program chooses
what a miss gives:

```ocaml {.run}
let () =
  let ends = Nx.stack [ vec [ 0.5; 0.; 2. ]; vec [ 1.; 0.; 3. ] ] in
  let ~point, ~hit = Line.meet_plane (Line.through lamp ends) table in
  let nowhere = Nx.full_like point Float.nan in
  show (Nx.where (Nx.unsqueeze ~axes:[ -1 ] hit) point nowhere)
```

```output
float32 [2; 3]
[[1, 0, 1],
 [nan, nan, nan]]
```

`hit` has one element for each beam and `point` has three, hence the
`Nx.unsqueeze`. The section Meetings of [`hvel.mli`](../lib/hvel.mli) states when
two objects miss.

A gradient passes through the choice too. On a miss it is finite, so one miss in a
batch does not spoil the gradient of the others.

## A sphere, and what is ahead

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

A line extends both ways. The beam that points up from the lamp lies on a line
that goes through the ball as well, and `~hit` is `true`. A ray meets the ball where
the exit is ahead of its start:

```ocaml {.run}
let ray_meets start towards sphere =
  let ray = Line.through start towards in
  let ~enter:_, ~leave, ~hit = Line.meet_sphere ray sphere in
  let along = Nx.vecdot (Nx.sub leave start) (Line.direction ray) in
  Nx.logical_and hit (Nx.greater_s along 0.)

let () =
  let down = vec [ 0.5; 0.; 2. ] and up = vec [ -0.5; 0.; 4. ] in
  Nx.print (ray_meets lamp down ball);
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

The test is on the exit because a ray may start inside the ball, with the entry
behind it and the exit ahead (`Line.meet_sphere` in
[`hvel.mli`](../lib/hvel.mli)).

Two planes meet in a line, and a plane or a sphere cuts a sphere in a circle. They
are `Plane.meet`, `Plane.meet_sphere` and `Sphere.meet`, with the same `~hit`.

[`02-depth-image`](../examples/02-depth-image/README.md) sends a ray through each
pixel of a camera and keeps the nearest of four objects.

<!-- quill 51b93d14fc78aca31e25f47677bc3289 -->
