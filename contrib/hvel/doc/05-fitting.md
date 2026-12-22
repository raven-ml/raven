# Fitting a pose

A drawing of a machine says where four marks are on it. A scanner measures the
same marks in a hall. Where does the machine stand?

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

The program makes its own measurements from a pose that it then has to find:

```ocaml {.run}
let marks =
  rows [ [ 0.; 0.; 0. ]; [ 1.; 0.; 0. ]; [ 0.; 1.; 0. ]; [ 0.; 0.; 1. ] ]

let truth =
  let position = vec [ 2.; 1.; 0.5 ] and wxyz = vec [ 0.9; 0.1; -0.2; 0.4 ] in
  Motion.(chain [ of_translation position; of_quaternion_wxyz wxyz ])

let measured = Point.move truth marks
```

```output
val marks : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [4; 3]
  [[0, 0, 0],
   [1, 0, 0],
   [0, 1, 0],
   [0, 0, 1]]
val truth : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8]
  [0.8911328, 0.09901475, -0.1980295, 0.396059, -0.09901475, 1.1386696,
   0.07426107, -0.02475369]
val measured : (Nx.Dtype.float32_elt, Nx.host) Hvel.point =
  float32 [4; 3]
  [[1.9999999, 1, 0.49999997],
   [2.607843, 1.6666665, 0.9313725],
   [1.2549018, 1.6666667, 0.5196078],
   [1.72549, 0.6666666, 1.4019606]]
```

## Eight free numbers

A motion is eight numbers, and gradient descent changes each of them alone. What
it reaches is no longer a motion. `Motion.normalize` gives the motion that eight
free numbers stand for, so the loss begins with it:

```ocaml {.run}
let loss numbers =
  let hall_of_machine = Motion.normalize numbers in
  let distances = Point.distance measured (Point.move hall_of_machine marks) in
  Nx.mean (Nx.square distances)

let descend =
  Rune.jit' (fun numbers ->
      Nx.sub numbers (Nx.mul_s (Rune.grad' loss numbers) 0.1))

let () =
  let numbers = ref (Motion.of_translation (vec [ 0.; 0.; 0. ])) in
  for _ = 1 to 500 do
    numbers := descend !numbers
  done;
  show (loss !numbers);
  show (Motion.translation (Motion.normalize !numbers))
```

```output
val loss :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val descend :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
float32 [] 0
float32 [3] [2, 1, 0.5]
```

The descent starts from the identity, the motion that moves nothing, and finds the
machine at (2, 1, 0.5).

A network that predicts a pose is trained in the same way. Its last layer gives
eight numbers, and the loss normalizes them. Where the weights of that layer start
at zero, so do the eight numbers, and `Motion.normalize` of zeros is NaN. Add 1 to
the first number in the network, so that it starts from the identity
(`Motion.normalize` in [`hvel.mli`](../lib/hvel.mli)).

## Without `normalize`

No function checks that its eight numbers are a motion. Here the identity is
multiplied by 1.1:

```ocaml {.run}
let () =
  let numbers = Nx.mul_s (Motion.of_translation (vec [ 0.; 0.; 0. ])) 1.1 in
  show (Point.move numbers (vec [ 1.; 0.; 0. ]));
  show (Point.move (Motion.normalize numbers) (vec [ 1.; 0.; 0. ]))
```

```output
float32 [3] [1.21, 0, 0]
float32 [3] [1, 0, 0]
```

The machine has grown by a fifth. Real measurements have errors, and a loss
without `normalize` lets the descent stretch the machine to come closer to them.
It can then end with a small loss at a wrong pose. The same holds for the six
numbers of a line and the four of a plane, which have their own `normalize` (the
preamble of [`hvel.mli`](../lib/hvel.mli)).

An average of motions needs one more step. `m` and `-m` are the same motion, and
their mean is zero. Give the motions signs that agree, take the mean, then
normalize it.

## Six free numbers

A twist, the [velocity of a body](04-arms.md#how-fast-the-tool-moves), has six
numbers and all are free. `Motion.exp` is the motion after following it for one
unit of time, and the zero twist gives the identity. A solver that already has a
pose can look for the small step that improves it:

```ocaml {.run}
let gaps hall_of_machine =
  Nx.flatten (Nx.sub (Point.move hall_of_machine marks) measured)

let step =
  Rune.jit' (fun hall_of_machine ->
      let after twist = Motion.(chain [ hall_of_machine; exp twist ]) in
      let still = Nx.zeros Nx.float32 [| 6 |] in
      let j = Rune.jacfwd' (fun twist -> gaps (after twist)) still in
      let jt = Nx.matrix_transpose j in
      let twist =
        Nx.solve (Nx.matmul jt j) (Nx.matmul jt (gaps hall_of_machine))
      in
      Motion.normalize (after (Nx.neg twist)))

let () =
  let pose = ref (Motion.of_translation (vec [ 0.; 0.; 0. ])) in
  for _ = 1 to 5 do
    pose := step !pose;
    show (Nx.max (Nx.abs (gaps !pose)))
  done
```

```output
val gaps :
  (Nx.Dtype.float32_elt, Nx.host) Hvel.motion ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val step :
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
float32 [] 0.655
float32 [] 0.045
float32 [] 0
float32 [] 0
float32 [] 0
```

This is the method of Gauss and Newton, with `j` the Jacobian of the gaps by the
twist. It treats the gaps as linear in the twist and solves for the twist that
closes them, which takes a few steps where the descent takes hundreds. The step
stands at the end of the chain, so it is in the machine's own frame. The new pose
becomes the start of the next step, and each twist stays small.

`gaps` keeps the three differences of each mark. The solver needs to know which
way each mark is off, and a distance says only how far.

[`04-camera-pose`](../examples/04-camera-pose/README.md) finds a camera from one
picture with the same step.

<!-- quill 04a24f38d29235d0a62db95d77782f4f -->
