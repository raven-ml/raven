# A formula of your own

A beam of light falls on a mirror. Where does it go? hvel has no function for a
mirror image. `Hvel.Algebra` is for such formulas. It adds and multiplies planes,
lines and points as one does numbers, and here the image is a product of three.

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

let print a = Format.printf "%a@." Algebra.pp a
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
val print : ('a, 'b) Hvel.Algebra.t -> unit = <fun>
```

## A vector in a mirror

`E 1`, `E 2` and `E 3` are the directions x, y and z, and `blade [ E 3 ]` is the
vector of length 1 along z. Vectors multiply. A vector of length 1 times itself is
1, and two vectors at a right angle change sign when they are exchanged:

```ocaml {.run}
let () =
  let open Algebra in
  let x = blade [ E 1 ] and z = blade [ E 3 ] in
  print (z * z);
  print (x * z);
  print (z * x)
```

```output
1
e1^e3
-e1^e3
```

These two rules make a mirror. Multiply a vector `v` by `z` on both sides. The part
of `v` along `z` meets it and gives `z * z * z`, which is `z`. The part across `z`
has to pass it once and changes sign. A mirror on the floor does the opposite,
since it turns the part along `z` and keeps the rest. The image is
`-(z * v * z)`:

```ocaml {.run}
let () =
  let open Algebra in
  let z = blade [ E 3 ] in
  let v = blade [ E 1 ] - (of_float 2. * blade [ E 3 ]) in
  print v;
  print (-(z * v * z))
```

```output
e1 - 2 e3
e1 + 2 e3
```

## A line in a mirror

A mirror has a place, and a beam is a line. The algebra has two more vectors,
`Infinity` and `Origin`, that hold places, and the product stays the same. The
preamble of `Algebra` in [`hvel.mli`](../lib/hvel.mli) says how. `of_plane` and
`of_line` read the tensors of the kinds, `sandwich p l` is `p * l * p` for a plane
`p`, and `to_line` writes a tensor of six numbers:

```ocaml {.run}
let reflect mirror beam =
  Algebra.(to_line (-sandwich (of_plane mirror) (of_line beam)))

let () =
  let mirror =
    Plane.make ~point:(vec [ 0.; 0.; 1. ]) ~normal:(vec [ 0.; 0.; 1. ])
  in
  let beam = Line.through (vec [ 0.; 0.; 3. ]) (vec [ 1.; 0.; 1. ]) in
  let image = reflect mirror beam in
  show (Line.direction beam);
  show (Line.direction image);
  show (Line.distance image (vec [ 1.; 0.; 1. ]))
```

```output
val reflect : ('a, 'b) Hvel.plane -> ('a, 'b) Hvel.line -> ('a, 'b) Hvel.line =
  <fun>
float32 [3] [0.447, 0, -0.894]
float32 [3] [0.447, 0, 0.894]
float32 [] 0
```

The beam falls on a mirror 1 m high and rises again from the same point of it.
The function is like any other of the library. It takes batches, it
differentiates, and a program compiles it with the step that calls it.

The sign is for the direction. Without the minus the image is the same line the
other way.

## Numbers with another meaning

`read` and `write` take a list of blades, one for each number of the last axis. The
area of a triangle is half the outer product of two of its sides, and its three
numbers are the normal times that area:

```ocaml {.run}
let vector = Algebra.[ [ E 1 ]; [ E 2 ]; [ E 3 ] ]

let area p q r =
  let u = Nx.sub q p and v = Nx.sub r p in
  let open Algebra in
  let across = [ [ E 2; E 3 ]; [ E 3; E 1 ]; [ E 1; E 2 ] ] in
  write across (of_float 0.5 * wedge (read vector u) (read vector v))

let () = show (area (vec [ 0.; 0.; 0. ]) (vec [ 2.; 0.; 0. ]) (vec [ 0.; 1.; 0. ]))
```

```output
val vector : Hvel.Algebra.basis_vector list list =
  [[Algebra.E 1]; [Algebra.E 2]; [Algebra.E 3]]
val area :
  (float, 'a, 'b) Nx.t ->
  (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t =
  <fun>
float32 [3] [0, 0, 1]
```

The order of a blade gives its sign, and `[ E 3; E 1 ]` is the opposite of
`[ E 1; E 3 ]`. The three blades above go from y to z, from z to x and from x to y,
the counterclockwise turns about x, y and z.

A part that no blade of the list takes is an error, so `write` drops nothing in
silence:

```ocaml {.run}
let () =
  let u = vec [ 1.; 2.; 3. ] and v = vec [ 0.; 1.; 0. ] in
  try show Algebra.(write vector (read vector u * read vector v))
  with Invalid_argument message -> print_endline message
```

```output
Hvel.Algebra.write: the basis lacks 1, e1^e2, e1^e3, e2^e3
```

The product of two vectors is a number and three areas. `grade 0` keeps the
number, their inner product, and `grade 2` the areas.

`Algebra.( … )` brings `read`, `write`, `grade`, `exp` and the operators into
scope, and they hide a program's own functions of these names. Inside it `+`, `-`
and `*` no longer work on integers, so compute an index before it.

## Formulas to start from

The section Other products and maps of `Algebra` in
[`hvel.mli`](../lib/hvel.mli) gives the formulas that programs most often need
next: the dual, the inner product of any two objects, the rate of a moving object,
a scaling, a transversion and a pair of points.

## Any object as a target

In [An arm of hinges](04-arms.md#any-object-as-a-target) a target is a function,
since the program knows its kind. A program that reads its targets from a file does
not. It can declare a type for the kinds it reads, and give each its element:

```ocaml {.run}
type ('b, 'd) target =
  | Plane of ('b, 'd) plane
  | Sphere of ('b, 'd) sphere
  | Line of ('b, 'd) line
  | Circle of ('b, 'd) circle

(* The grade of a target, and its element. *)
let element = function
  | Plane p -> (1, Algebra.of_plane p)
  | Sphere s -> (1, Algebra.of_sphere s)
  | Line l -> (2, Algebra.of_line l)
  | Circle c -> (2, Algebra.of_circle c)
```

```output
type ('b, 'd) target =
    Plane of ('b, 'd) Hvel.plane
  | Sphere of ('b, 'd) Hvel.sphere
  | Line of ('b, 'd) Hvel.line
  | Circle of ('b, 'd) Hvel.circle
val element : ('a, 'b) target -> int * ('a, 'b) Hvel.Algebra.t = <fun>
```

The inner product of a point and an object is zero where the point is on the
object. For an object of grade `k` it is the part of grade `k - 1` of their
product, so one formula serves every case:

```ocaml {.run}
let of_grade k =
  let all = Algebra.(blades [ E 1; E 2; E 3; Infinity; Origin ]) in
  List.filter (fun blade -> List.length blade = k) all

let miss tip target =
  let k, target = element target in
  let left = k - 1 in
  Algebra.(write (of_grade left) (grade left (of_point tip * target)))

let () =
  let table =
    Plane.make ~point:(vec [ 0.; 0.; 2. ]) ~normal:(vec [ 0.; 0.; 1. ])
  in
  let rail = Line.through (vec [ 1.; 0.; 0. ]) (vec [ 1.; 0.; 1. ]) in
  let targets = [ Plane table; Line rail ] in
  let on_both = vec [ 1.; 0.; 2. ] and beside = vec [ 1.; 0.5; 2.1 ] in
  List.iter (fun target -> show (miss on_both target)) targets;
  List.iter (fun target -> show (miss beside target)) targets
```

```output
val of_grade : int -> Hvel.Algebra.basis_vector list list = <fun>
val miss : ('a, 'b) Hvel.point -> ('a, 'b) target -> (float, 'a, 'b) Nx.t =
  <fun>
float32 [1] [0]
float32 [5] [0, 0, 0, 0, 0]
float32 [1] [0.1]
float32 [5] [-0.5, 0, 0, -0.5, 0]
```

A solver brings these numbers to zero as it does a distance. For a plane the
number is the signed distance. For a sphere of radius `r` it is `(r² - d²) / 2`,
with `d` the distance to the center. The five numbers of a line and a circle also
depend on the origin. Where the kind is known, the distance of its module is
therefore the better measure.

The type has no point, since the inner product of two points is `-d² / 2`, whose
gradient is zero at the target. A program subtracts the two points there.

A tool can be a line too, such as a drill. The inner product of a plane and a line
is zero where the line runs along the normal, so it stands the drill upright on the
table. Their outer product is zero where the line lies in the plane.

The type belongs to the program. It lists the kinds that the program reads, and
the compiler then finds each place that forgets one.

## An arm for a tight loop

`Motion.around` turns about any line, wherever it lies. A robot's axes often lie
along x, y or z when it is at rest, and its lengths are known when the program is
written. A formula that says so has less to compute. `Algebra` drops a part whose
coefficient is the float zero and multiplies floats before it calls nx, so these
products run no operation.

The arm is the one of [An arm of hinges](04-arms.md). Three vectors `x`, `y` and
`z` turn with it, and `z` runs along the links:

```ocaml {.run}
let tip_and_rates angles =
  let open Algebra in
  let cosine i = of_number (Nx.cos (Nx.get [ i ] angles)) in
  let sine i = of_number (Nx.sin (Nx.get [ i ] angles)) in
  (* [turn i a b] turns [a] towards [b], and [b] away from [a]. *)
  let turn i a b =
    ((cosine i * a) + (sine i * b), (cosine i * b) - (sine i * a))
  in
  let x = blade [ E 1 ] and y = blade [ E 2 ] and z = blade [ E 3 ] in
  let x, y = turn 0 x y in
  let shoulder = of_float 0.3 * z in
  let up = z in
  let z, x = turn 1 z x in
  let elbow = shoulder + (of_float 0.4 * z) in
  let z, _ = turn 2 z x in
  let tip = elbow + (of_float 0.4 * z) in
  (* The cross product of the hinge's axis and the way from it to the tip. *)
  let rate axis hinge =
    wedge axis (tip - hinge) * reverse (blade [ E 1; E 2; E 3 ])
  in
  let vector = write [ [ E 1 ]; [ E 2 ]; [ E 3 ] ] in
  ( vector tip,
    Nx.stack ~axis:1
      [ vector (rate up shoulder); vector (rate y shoulder); vector (rate y elbow) ]
  )

let () =
  let tip, jacobian = tip_and_rates (vec [ 0.4; 0.9; 0.7 ]) in
  show tip;
  show jacobian
```

```output
val tip_and_rates :
  (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t * (float, 'a, 'b) Nx.t = <fun>
float32 [3] [0.657, 0.278, 0.537]
float32 [3; 3]
[[-0.278, 0.218, -0.011],
 [0.657, 0.092, -0.005],
 [0, -0.713, -0.4]]
```

These are the numbers of the plain arm. The hinges must be written in the order of
the arm and each turn in the plane of its axis, so the function serves one robot.
Begin with `Motion.around`, and write this where a program computes many postures
at each step.

[`06-mirrors`](../examples/06-mirrors/README.md) sends a beam through two mirrors.

<!-- quill 7c75afa1a6dd797101330b17308a1e2d -->
