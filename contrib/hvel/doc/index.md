# Hvel

Hvel computes with the geometry of space on
[Nx](../../../packages/nx/doc/index.md) tensors. It finds where a tool is, how
far it is from a table, and where a ray enters a sphere. A point, a line or a
rigid motion is a tensor whose last axis holds its numbers, and the axes before
it are a batch. [Rune](../../../packages/rune/doc/index.md) differentiates,
batches and compiles every function.

The guide is for a reader who knows vectors and matrices.
[`hvel.mli`](../lib/hvel.mli) states every rule, and the pages link to it.

## Install

In the raven repository, add `hvel` to an executable's `libraries`, with `nx`,
and `rune` to differentiate or compile:

```dune
(executable
 (name main)
 (libraries hvel nx rune))
```

Outside it, opam pins raven's packages at `main`, and hvel from its directory:

```sh
$ opam pin add -n git+https://github.com/raven-ml/raven.git#main
$ opam pin add -n hvel git+https://github.com/raven-ml/raven.git#main --subpath contrib/hvel
$ opam install hvel rune
```

## A first program

A robot's hand holds a probe. The hand is 40 cm ahead of the robot and 50 cm
above its base, tilted forward by 30 degrees, and the probe's tip is 20 cm from
the hand. A table is 30 cm above the base. How far is the tip from the table?

The pages of this guide are
[notebooks](../../../packages/quill/doc/index.md), which load their libraries
with `#require`. Leave these lines out of `main.ml`. The block under a listing
holds what a toplevel answers, and an executable prints only what the program
shows, here the last two lines.

```ocaml {.run}
#require "hvel"
#require "nx"
#require "rune"
```

```ocaml {.run}
open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)

(* Prints [x] to three decimals. Adding 0. makes 0. of a rounded -0. *)
let show x =
  Nx.print (Nx.add_s (Nx.div_s (Nx.round (Nx.mul_s x 1000.)) 1000.) 0.)

let world_of_hand =
  let tilt = Nx.scalar Nx.float32 (Float.pi /. 6.) in
  Motion.chain
    [
      Motion.of_translation (vec [ 0.4; 0.; 0.5 ]);
      Motion.of_axis_angle ~axis:(vec [ 0.; 1.; 0. ]) ~angle:tilt;
    ]

let tip_in_hand = vec [ 0.; 0.; 0.2 ]
let table = Plane.make ~point:(vec [ 0.; 0.; 0.3 ]) ~normal:(vec [ 0.; 0.; 1. ])

let () =
  let tip = Point.move world_of_hand tip_in_hand in
  show tip;
  show (Plane.signed_distance table tip)
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
val world_of_hand : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8] [0.9659258, -0, 0.25881904, -0, -0, 0.1284804, -0, 0.29324526]
val tip_in_hand : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [0, 0, 0.2]
val table : (Nx.Dtype.float32_elt, Nx.host) Hvel.plane =
  float32 [4] [0, 0, 1, 0.3]
float32 [3] [0.5, 0, 0.673]
float32 [] 0.373
```

The world's frame has its origin at the robot's base, x ahead, y to the left and
z up. Lengths are in metres. The tip is 50 cm ahead and 67.3 cm up, so it is
37.3 cm above the table. Each call, in order:

- `Nx.create Nx.float32 [| 3 |] [| … |]` is a tensor of three numbers, and `vec`
  shortens it. hvel takes any float dtype, and a result has the dtype of the
  arguments.
- `Motion.of_translation v` shifts by `v`. `Motion.of_axis_angle ~axis ~angle`
  turns about the line through the origin along `axis`. The angle is in radians
  and counterclockwise seen from the tip of the axis, so a positive turn about y
  takes z towards x. `~angle` is a tensor without axes, since one motion has one
  angle.
- `Motion.chain [ a; b ]` moves by `b` first and then by `a`. Here the hand turns
  where it is and is then put in its place. In the other order it would swing
  around the robot's base.
- `world_of_hand` is named for what it does. It takes a point given in the hand's
  frame to the same point in the world's, as `string_of_int` takes an int to a
  string.
- `Point.move world_of_hand tip_in_hand` is that point, the tip in the world.
- `Plane.make ~point ~normal` is the plane through `point` at a right angle to
  `normal`, whose length has no effect.
- `Plane.signed_distance table tip` is positive on the side that the normal
  points to. A tip under the table would give a negative number.

## Kinds

The type of a value names its kind, such as `point` or `motion`, and the Kinds
section of [`hvel.mli`](../lib/hvel.mli) says what its numbers are. A type is a
name for a plain tensor. OCaml therefore accepts a point where a vector is meant,
and the module at the call says what the program means:

```ocaml {.run}
let () =
  let up_in_hand = vec [ 0.; 0.; 1. ] in
  show (Vector.move world_of_hand up_in_hand);
  show (Point.move world_of_hand up_in_hand)
```

```output
float32 [3] [0.5, 0, 0.866]
float32 [3] [0.9, 0, 1.366]
```

`Vector.move` turns a direction. `Point.move` turns the same three numbers and
shifts them to a place 1 m from the hand.

## Compile what runs often

Called alone, a function of hvel runs one operation of nx for each term of its
formula, and a chain of motions has many. `Rune.jit'` compiles them together at
the first call, and the calls after it run what it compiled:

```ocaml {.run}
let height =
  Rune.jit' (fun world_of_hand ->
      Plane.signed_distance table (Point.move world_of_hand tip_in_hand))

let () = show (height world_of_hand)
```

```output
val height :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
float32 [] 0.373
```

Compile the largest function that the program calls again and again, such as the
whole step of a loop. Rune's guide says when a call
[compiles anew](../../../packages/rune/doc/06-compilation.md#keys).

## Pages

1. [Where a tool is](01-poses.md): chains of motions, their order, and steps in
   the tool's frame.
2. [What it is near](02-distances.md): distances to points, lines, planes and
   spheres, and the nearest point.
3. [What a ray hits](03-rays.md): meetings, the objects that miss, and what is
   behind the ray.
4. [An arm of hinges](04-arms.md): joints as lines, the tool's velocity, a force
   and its torque, and any object as a target.
5. [Fitting a pose](05-fitting.md): eight free numbers, six free numbers, and
   gradients.
6. [An object of many points](06-batches.md): how batches of motions and points
   meet.
7. [A formula of your own](07-formulas.md): `Hvel.Algebra`, for what the library
   lacks.

The [examples](../examples/README.md) are complete programs on the same
problems.

<!-- quill 184c4cf2b77452797ed5a45064399aa1 -->
