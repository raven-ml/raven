# Where a tool is

A camera on a robot's hand sees a part. The robot knows where its hand is, the
hand knows where its camera is bolted, and the camera measures where the part is.
None of them knows where the part is in the room. A chain of the three motions
gives it.

```ocaml {.run}
#require "hvel"
#require "nx"
```

```ocaml {.run}
open Hvel

let vec xs = Nx.create Nx.float32 [| List.length xs |] (Array.of_list xs)
let shift x y z = Motion.of_translation (vec [ x; y; z ])

let turn axis degrees =
  let angle = Nx.scalar Nx.float32 (degrees *. Float.pi /. 180.) in
  Motion.of_axis_angle ~axis:(vec axis) ~angle

(* Prints [x] to three decimals. *)
let show x =
  Nx.print (Nx.add_s (Nx.div_s (Nx.round (Nx.mul_s x 1000.)) 1000.) 0.)
```

```output
val vec : float list -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val shift :
  float -> float -> float -> (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  <fun>
val turn : float list -> float -> (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  <fun>
val show : (float, 'a, 'b) Nx.t -> unit = <fun>
```

## A chain

```ocaml {.run}
let room_of_hand = Motion.chain [ shift 1. 0. 0.5; turn [ 0.; 0.; 1. ] 90. ]
let hand_of_camera = shift 0.1 0. 0.
let camera_of_part = Motion.chain [ shift 0. 0. 0.4; turn [ 1.; 0.; 0. ] 90. ]
let room_of_part = Motion.chain [ room_of_hand; hand_of_camera; camera_of_part ]
let () = show (Motion.translation room_of_part)
```

```output
val room_of_hand : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8]
  [0.70710677, -0, 0, 0.70710677, -0.17677669, 0.35355338, -0.35355338,
   0.17677669]
val hand_of_camera : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8] [1, 0, 0, 0, 0, 0.05, 0, 0]
val camera_of_part : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8] [0.70710677, 0.70710677, 0, -0, -0, -0, 0.14142136, 0.14142136]
val room_of_part : (Nx.Dtype.float32_elt, Nx.host) Hvel.motion =
  float32 [8]
  [0.49999997, 0.49999997, 0.49999997, 0.49999997, -0.49999997, 0.049999975,
   -0, 0.45]
float32 [3] [1, 0.1, 0.9]
```

`Motion.translation` is where a motion takes the origin. For `room_of_part` it is
the part's place in the room, in metres. The camera is 10 cm along the hand's x
axis, and the hand is turned by 90 degrees about z, so the part is 10 cm from
the hand along the room's y axis.

Read the chain by its names. `room_of_hand` ends with the hand and
`hand_of_camera` begins with it, so they meet, and the chain goes from the room to
the part. The last motion applies first, since it takes the part's own
coordinates.

## A wrong order

No function checks frames (the preamble of [`hvel.mli`](../lib/hvel.mli)). With
two motions exchanged, the program runs and prints a place:

```ocaml {.run}
let () =
  let wrong = Motion.chain [ hand_of_camera; room_of_hand; camera_of_part ] in
  show (Motion.translation wrong)
```

```output
float32 [3] [1.1, 0, 0.9]
```

The place is 14 cm away from the part. The names show the mistake, since
`hand_of_camera` followed by `room_of_hand` puts the camera next to the room. A
program that calls its motions `m1` and `t` hides it, so name each motion for the
two frames that it joins.

## The other way

The inverse of `room_of_hand` is `hand_of_room`. It takes what is known in the
room to the hand:

```ocaml {.run}
let () =
  let lamp_in_room = vec [ 1.; 2.; 0.5 ] in
  let hand_of_room = Motion.inverse room_of_hand in
  show (Point.move hand_of_room lamp_in_room);
  let hand_of_part = Motion.chain [ hand_of_room; room_of_part ] in
  show (Motion.translation hand_of_part)
```

```output
float32 [3] [2, 0, 0]
float32 [3] [0.1, 0, 0.4]
```

The lamp is 2 m along the hand's x axis.

## A step

The hand moves by 5 cm along x, which may be its own x axis or the room's. A step
in the hand's own frame goes at the end of the chain, and a step in the room's at
the start:

```ocaml {.run}
let () =
  let step = shift 0.05 0. 0. in
  show (Motion.translation (Motion.chain [ room_of_hand; step ]));
  show (Motion.translation (Motion.chain [ step; room_of_hand ]))
```

```output
float32 [3] [1, 0.05, 0.5]
float32 [3] [1.05, 0, 0.5]
```

The first moves the hand along the room's y axis, where its own x axis points.

A program that adds steps in a loop starts from the identity, the motion that
moves nothing, which is `Motion.of_translation` of zeros. Rounding moves a long
chain away from a motion little by little, and `Motion.normalize` brings it back.

## Quaternions and matrices

Other programs give a pose as a position and a quaternion, or as a matrix.
`Motion.of_quaternion_wxyz` takes the real part first. Many files store it last,
and the four numbers then make another turn, without an error. The functions carry
the order in their names for this reason.

```ocaml {.run}
let () =
  let position = vec [ 1.; 0.; 0.5 ] and wxyz = vec [ 1.; 0.; 0.; 1. ] in
  let pose =
    Motion.(chain [ of_translation position; of_quaternion_wxyz wxyz ])
  in
  show (Motion.to_matrix pose)
```

```output
float32 [4; 4]
[[0, -1, 0, 1],
 [1, 0, 0, 0],
 [0, 0, 1, 0.5],
 [0, 0, 0, 1]]
```

The quaternion may have any length but zero, and `(1, 0, 0, 1)` is a quarter turn
about z. The matrix multiplies columns `(x, y, z, 1)`, so its last column is the
position. `Motion.of_matrix` reads the same matrix back.

## Between two poses

`Motion.interpolate a b t` goes from `a` to `b` as a screw does, turning around
one line and sliding along it. A hand that turns by 90 degrees while it goes 1 m
along x is half way here:

```ocaml {.run}
let () =
  let a = shift 0. 0. 0. in
  let b = Motion.chain [ shift 1. 0. 0.; turn [ 0.; 0.; 1. ] 90. ] in
  show (Motion.translation (Motion.interpolate a b (Nx.scalar Nx.float32 0.5)))
```

```output
float32 [3] [0.5, -0.207, 0]
```

The hand is 20.7 cm beside the straight way. To follow the straight way, a
program interpolates the positions with `Nx.lerp`, and takes the rotation that
`Motion.to_quaternion_wxyz` reads from the interpolated motion.

[`01-hand-camera`](../examples/01-hand-camera/README.md) uses these functions to
bring a hand in front of a part.

<!-- quill f67144657122f949613ba07eb4855d71 -->
