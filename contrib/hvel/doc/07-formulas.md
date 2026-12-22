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

These two rules make a mirror. Multiply a vector `v` by `z` on both sides. For the
part along `z`, `z * z * z` is `z`, since `z * z` is 1. For the part along `x`,
`z * x * z` is `-(x * z * z)`, which is `-x`. A mirror on the floor does the
opposite, since it reverses the part along `z` and keeps the rest. The image is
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
`of_line` read the tensors of the kinds, and `to_line` writes six numbers.
`sandwich p l` is `p * l * p` for a plane `p`, without the parts that are zero up
to rounding, which `to_line` would refuse:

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

The minus sign is for the direction. In the algebra a line is the twist that turns
about it, and a mirror reverses turns, as the preamble of `Algebra` explains.
Without the minus sign the image is the same line, run the other way, and nothing
raises.

## A ball in a mirror

A ball has an inside to keep, and there the minus sign is that of the vectors
above:

```ocaml {.run}
let () =
  let mirror =
    Plane.make ~point:(vec [ 0.; 0.; 1. ]) ~normal:(vec [ 0.; 0.; 1. ])
  in
  let radius = Nx.scalar Nx.float32 0.5 in
  let ball = Sphere.make ~center:(vec [ 0.; 0.; 3. ]) ~radius in
  let bare = Algebra.(sandwich (of_plane mirror) (of_sphere ball)) in
  let image = Algebra.(to_sphere (-bare)) in
  let center = Sphere.center image in
  show center;
  show (Sphere.signed_distance image center);
  show (Sphere.signed_distance (Algebra.to_sphere bare) center)
```

```output
float32 [3] [0, 0, -1]
float32 [] -0.5
float32 [] 0.5
```

The center is as far under the mirror as the ball is over it, and 50 cm inside the
image. Without the minus sign the surface is the same, and the center is 50 cm
outside.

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

Inside `Algebra.( … )`, `+`, `-` and `*` are those of `Algebra` and no longer work
on integers, so compute an index before it (the section Operations of
[`hvel.mli`](../lib/hvel.mli)).

## The inner product of two objects

The inner product of a point and an object is zero where the point is on the
object, so a solver can bring it to zero as it does a distance. For a plane it is
the signed distance. A tool can also be a line, such as a drill. The inner product
of a plane and a line is zero where the line runs along the normal, so it stands
the drill upright on a table.

For a sphere of radius `r` it is `(r² - d²) / 2`, with `d` the distance to the
center. It is positive inside, where `Sphere.signed_distance` is negative, and it
needs no square root:

```ocaml {.run}
let () =
  let inner a b = Algebra.(to_number (grade 0 (a * b))) in
  let tip = Algebra.of_point (vec [ 0.; 0.; 1.5 ]) in
  let table =
    Plane.make ~point:(vec [ 0.; 0.; 1. ]) ~normal:(vec [ 0.; 0.; 1. ])
  in
  let radius = Nx.scalar Nx.float32 2. in
  let ball = Sphere.make ~center:(vec [ 0.; 0.; 0.5 ]) ~radius in
  show (inner tip (Algebra.of_plane table));
  show (inner tip (Algebra.of_sphere ball))
```

```output
float32 [] 0.5
float32 [] 1.5
```

The tip is 50 cm over the table, and 1 m from the center of a ball of radius 2 m,
where the product is `(4 - 1) / 2`.

## Formulas to start from

The section Other products and maps of `Algebra` in
[`hvel.mli`](../lib/hvel.mli) gives the formulas that programs most often need
next: the dual, the inner product of any two objects, the rate of a moving object,
a scaling, a transversion and a pair of points.

[`06-mirrors`](../examples/06-mirrors/README.md) sends a beam through two mirrors.

<!-- quill 2973598251af3a682f0a3e2a9f71b17c -->
