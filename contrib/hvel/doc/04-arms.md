# An arm of hinges

An arm has three hinges. Given their angles, where is its tool? How fast does the
tool move? What does a weight in the tool do at the base? Which angles bring the
tool to a table?

```ocaml {.run}
#require "hvel"
#require "nx"
#require "rune"
```

```ocaml {.run}
open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)

(* Prints [x] to three decimals. *)
let show x =
  Nx.print (Nx.add_s (Nx.div_s (Nx.round (Nx.mul_s x 1000.)) 1000.) 0.)
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
```

## The arm

A hinge is a line, and a joint is a turn about it:

```ocaml {.run}
let hinges =
  Line.make
    ~point:
      (Nx.stack [ vec [ 0.; 0.; 0. ]; vec [ 0.; 0.; 0.3 ]; vec [ 0.; 0.; 0.7 ] ])
    ~direction:
      (Nx.stack [ vec [ 0.; 0.; 1. ]; vec [ 0.; 1.; 0. ]; vec [ 0.; 1.; 0. ] ])

let tool_at_rest = Motion.of_translation (vec [ 0.; 0.; 1.1 ])

let tool angles =
  let turn i =
    Motion.around (Nx.get [ i ] hinges) ~angle:(Nx.get [ i ] angles)
  in
  Motion.chain [ turn 0; turn 1; turn 2; tool_at_rest ]

let tip angles = Motion.translation (tool angles)

let () =
  show (tip (vec [ 0.; 0.; 0. ]));
  show (tip (vec [ 0.; Float.pi /. 2.; 0. ]))
```

```output
val hinges : (Nx.Dtype.float32_elt, Nx.host) Hvel.line =
  float32 [3; 6]
  [[0, 0, 1, 0, 0, 0],
   [0, 1, 0, -0.3, 0, 0],
   [0, 1, 0, -0.7, 0, 0]]
val tool_at_rest : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8] [1, 0, 0, 0, 0, 0, 0, 0.55]
val tool :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.motion = <fun>
val tip :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.point = <fun>
float32 [3] [0, 0, 1.1]
float32 [3] [0.8, 0, 0.3]
```

Every line is given where it lies when all angles are zero and the arm stands
straight up, 1.1 m high. In the second posture the second hinge, 30 cm high, has
turned the rest of the arm level.

The lines stay those of the arm at rest, though the arm moves. The last motion of
a chain applies first, so the third hinge turns the tool while everything before
it is at rest, then the second turns both, and the first turns all. The turns are
therefore listed from the base to the tool.

## How fast the tool moves

`Rune.jacfwd'` differentiates the tip by the angles:

```ocaml {.run}
let angles = vec [ 0.4; 0.9; 0.7 ]
let () = show (Rune.jacfwd' tip angles)
```

```output
val angles : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [0.4, 0.9, 0.7]
float32 [3; 3]
[[-0.278, 0.218, -0.011],
 [0.657, 0.092, -0.005],
 [0, -0.713, -0.4]]
```

Column `i` is the velocity of the tip in metres per second when hinge `i` turns by
one radian per second.

The same velocity comes from geometry. A twist is the velocity of a whole body, in
six numbers. The first three are its angular velocity. The last three are the
velocity of the point of the body that is now at the origin of the frame, which is
seldom the tool. `Twist.velocity` gives the velocity of any point of the body. The
six numbers of a line are the twist that turns about it by one radian per second:

```ocaml {.run}
let () =
  let before = Motion.around (Nx.get [ 0 ] hinges) ~angle:(Nx.get [ 0 ] angles) in
  let second_hinge = Line.move before (Nx.get [ 1 ] hinges) in
  show (Twist.velocity second_hinge (tip angles))
```

```output
float32 [3] [0.218, 0.092, -0.713]
```

It is the second column. The line is the hinge where the arm holds it now, moved
by the turn before it. The hinge at rest would give a wrong velocity, without an
error.

## A weight in the tool

The tool holds a weight of 10 N. A force and its torque go from one frame to
another as a twist does, by `Twist.move`. The force must come first, in the place
of the angular velocity:

```ocaml {.run}
let () =
  let base_of_tool = tool (vec [ 0.; Float.pi /. 2.; 0. ]) in
  let force = vec [ 10.; 0.; 0. ] and torque = vec [ 0.; 0.; 0. ] in
  let load =
    Twist.move base_of_tool (Twist.make ~angular:force ~linear:torque)
  in
  show (Twist.angular load);
  show (Twist.linear load)
```

```output
float32 [3] [0, 0, -10]
float32 [3] [0, 8, 0]
```

In this posture the arm is level from the second hinge on, and the tool's own x
axis points down. The weight pulls at the tool's origin, so it has no torque about
it. In the base's frame the force points down, and the torque is about the base's
origin. The tool is 0.8 m ahead of the base, and 10 N times 0.8 m is 8 N m about
the y axis, which tips the arm forward.

With the force and the torque exchanged the program runs too, and the torque at
the base is zero.

## Any object as a target

Which angles put the tip on a table, on a rail or at a mark? Each kind has a
function that says how far a point is from an object. A task takes that function
as its argument:

```ocaml {.run}
let reach gap angles = gap (tip angles)

let table = Plane.make ~point:(vec [ 0.; 0.; 0.4 ]) ~normal:(vec [ 0.; 0.; 1. ])
let rail = Line.through (vec [ 0.6; -1.; 0.5 ]) (vec [ 0.6; 1.; 0.5 ])
let mark = vec [ 0.3; 0.5; 0.6 ]

let on_table = reach (Plane.signed_distance table)
let on_rail = reach (Line.distance rail)
let on_mark = reach (Point.distance mark)

let () =
  show (on_table angles);
  show (on_rail angles);
  show (on_mark angles)
```

```output
val reach :
  ((Nx.Dtype.float32_elt, Nx.host) Hvel.point -> 'a) ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t -> 'a = <fun>
val table : (Nx.Dtype.float32_elt, Nx.host) Hvel.plane =
  float32 [4] [0, 0, 1, 0.4]
val rail : (Nx.Dtype.float32_elt, Nx.host) Hvel.line =
  float32 [6] [0, 1, 0, -0.5, 0, 0.6]
val mark : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [3] [0.3, 0.5, 0.6]
val on_table :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.number = <fun>
val on_rail :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.number = <fun>
val on_mark :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.number = <fun>
float32 [] 0.137
float32 [] 0.068
float32 [] 0.425
```

One solver then serves every target. The gradient descent below makes the square
of the gap small:

```ocaml {.run}
let solve task =
  let step =
    Rune.jit' (fun angles ->
        let loss angles = Nx.square (task angles) in
        Nx.sub angles (Rune.grad' loss angles))
  in
  let angles = ref angles in
  for _ = 1 to 200 do
    angles := step !angles
  done;
  tip !angles

let () =
  show (solve on_table);
  show (solve on_rail);
  show (solve on_mark)
```

```output
val solve :
  ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t -> ('a, 'b, Nx.host) Nx.t) ->
  (Nx.Dtype.float32_elt, Nx.host) Hvel.point = <fun>
float32 [3] [0.675, 0.285, 0.4]
float32 [3] [0.6, 0.385, 0.5]
float32 [3] [0.3, 0.5, 0.6]
```

The first tip is 40 cm high, the second is on the rail at x = 0.6 and z = 0.5, and
the third is at the mark. The step is compiled, since the loop runs it 200 times
([Compile what runs often](index.md#compile-what-runs-often)).

The function may measure anything. A distance to a box or to a scanned surface
takes the place of `Plane.signed_distance` without a change to the arm or to the
solver. A program that reads its targets from a file declares a type for the kinds
it reads, and OCaml then finds each match that forgets one:

```ocaml {.run}
type ('b, 'd) target =
  | Plane of ('b, 'd) plane
  | Line of ('b, 'd) line
  | Point of ('b, 'd) point

let gap = function
  | Plane p -> Plane.signed_distance p
  | Line l -> Line.distance l
  | Point p -> Point.distance p

let () =
  let targets = [ Plane table; Line rail; Point mark ] in
  List.iter (fun target -> show (reach (gap target) angles)) targets
```

```output
type ('b, 'd) target =
    Plane of ('b, 'd) Hvel.plane
  | Line of ('b, 'd) Hvel.line
  | Point of ('b, 'd) Hvel.point
val gap : ('a, 'b) target -> ('a, 'b) Hvel.point -> ('a, 'b) Hvel.number =
  <fun>
float32 [] 0.137
float32 [] 0.068
float32 [] 0.425
```

## The hinge of a door

The arm has to open a door, and the program doesn't know where the hinge is. It
has the places of the handle at three angles of the door. The handle goes along a
circle around the hinge, and three points give the circle:

```ocaml {.run}
let () =
  let closed = vec [ 0.4; 0.2; 0.5 ] in
  let path =
    Circle.through closed (vec [ 0.1; 0.1; 0.5 ]) (vec [ -0.1; -0.3; 0.5 ])
  in
  let hinge =
    Line.make ~point:(Circle.center path) ~direction:(Circle.normal path)
  in
  let quarter = Nx.scalar Nx.float32 (Float.pi /. 2.) in
  show (Circle.center path);
  show (Circle.radius path);
  show (Point.move (Motion.around hinge ~angle:quarter) closed)
```

```output
float32 [3] [0.4, -0.3, 0.5]
float32 [] 0.5
float32 [3] [-0.1, -0.3, 0.5]
```

The handle is 50 cm from the hinge, and a quarter turn takes it to the third
place. The normal points to the side from which the three places turn
counterclockwise, here up, so a positive angle opens the door. The path is a
target like the others, with `Circle.distance path` as its gap.

[`03-arm`](../examples/03-arm/README.md) finds the joint rates that give the tool
a velocity. [`07-shelf`](../examples/07-shelf/README.md) has seven hinges, limits
on the angles, and a shelf to stay clear of.
[`08-fast-arm`](../examples/08-fast-arm/README.md) writes the arm of this page
with fewer operations, for one robot in a tight loop.

<!-- quill 75edaea5bed7b6de10da0d722c18eaed -->
