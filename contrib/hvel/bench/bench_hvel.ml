(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* hvel's costs, each row a call a user makes, which waits for what it computes.
   A compiled row runs a [Rune.jit] of its function, compiled in the worker
   before the first measured call. The rows' names end in the size of their
   batch. *)

open Hvel

let f32 = Nx.float32
let t = Nx.Ptree.tensor

(* Inputs *)

let between k lo hi shape =
  let x = Nx.Rng.uniform ~key:(Nx.Rng.key k) f32 shape in
  Nx.add_s (Nx.mul_s x (hi -. lo)) lo

let points k n = between k (-1.) 1. [| n; 3 |]
let twists k n = between k (-1.) 1. [| n; 6 |]
let motions k n = Motion.exp (twists k n)
let lines k n = Line.through (points k n) (points (k + 1) n)

(* Some pairs of these spheres meet and some miss. *)
let spheres k n =
  Sphere.make ~center:(points k n) ~radius:(between (k + 1) 0.2 1. [| n |])

(* Calls *)

(* A call made at a placement of any set, which waits for what it computes. *)
type call = { at : 'd. 'd Nx.Placement.t -> unit -> unit }

(* [compiled1 f x] and [compiled2 f x y] are calls of the compiled [f]. *)
let compiled1 (f : 'd. 'd Nx.float32_t -> 'd Nx.float32_t) x =
  {
    at =
      (fun on ->
        let f = Rune.jit' f and x = Nx.place on x in
        fun () -> Nx.sync (f x));
  }

let compiled2 (f : 'd. 'd Nx.float32_t -> 'd Nx.float32_t -> 'd Nx.float32_t) x
    y =
  {
    at =
      (fun on ->
        let f = Rune.jit Nx.Ptree.(t @-> t @-> returns t) f in
        let x = Nx.place on x and y = Nx.place on y in
        fun () -> Nx.sync (f x y));
  }

(* Moves *)

let move_points n = compiled2 Point.move (motions 1 n) (points 2 n)

let move_by_one n =
  compiled2 Point.move (Nx.get [ 0 ] (motions 1 1)) (points 2 n)

(* The gradient of a sum of squares by the motions and the points. *)
let move_grad n =
  let m = motions 1 n and p = points 2 n in
  let loss (m, p) = Nx.sum (Nx.square (Point.move m p)) in
  {
    at =
      (fun on ->
        let both = Nx.Ptree.pair t t in
        let f =
          Rune.jit Nx.Ptree.(both @-> returns both) (Rune.grad both loss)
        in
        let x = (Nx.place on m, Nx.place on p) in
        fun () ->
          let m, p = f x in
          Nx.sync m;
          Nx.sync p);
  }

(* A circle has the most numbers of all kinds, and its move the most terms. *)
let move_circles n =
  let ~circle, .. = Sphere.meet (spheres 3 n) (spheres 5 n) in
  compiled2 Circle.move (motions 1 n) circle

(* Motions *)

let links = 8

let chain n =
  let ms = List.init links (fun i -> motions (10 + i) n) in
  {
    at =
      (fun on ->
        let f = Rune.jit Nx.Ptree.(list t @-> returns t) Motion.chain in
        let ms = List.map (Nx.place on) ms in
        fun () -> Nx.sync (f ms));
  }

let exp n = compiled1 Motion.exp (twists 1 n)
let log n = compiled1 Motion.log (motions 1 n)

(* Meetings *)

let meet_sphere n =
  let l = lines 20 n and s = spheres 3 n in
  {
    at =
      (fun on ->
        let f =
          Rune.jit
            Nx.Ptree.(t @-> t @-> returns (triple t t t))
            (fun l s ->
              let ~enter, ~leave, ~hit = Line.meet_sphere l s in
              (enter, leave, hit))
        in
        let l = Nx.place on l and s = Nx.place on s in
        fun () ->
          let enter, leave, hit = f l s in
          Nx.sync enter;
          Nx.sync leave;
          Nx.sync hit);
  }

let meet_spheres n =
  let a = spheres 3 n and b = spheres 5 n in
  {
    at =
      (fun on ->
        let f =
          Rune.jit
            Nx.Ptree.(t @-> t @-> returns (pair t t))
            (fun a b ->
              let ~circle, ~hit = Sphere.meet a b in
              (circle, hit))
        in
        let a = Nx.place on a and b = Nx.place on b in
        fun () ->
          let circle, hit = f a b in
          Nx.sync circle;
          Nx.sync hit);
  }

(* An arm of six joints, which turn about z and y in turn, half a unit apart
   along z at rest. *)

let joints = 6
let link = 0.5

(* The gradient by the angles of the squared distance of the tool from a rail,
   the arm's lines and home given as tensors. *)
let arm_grad n =
  let row i =
    let z = link *. Float.of_int i in
    if i mod 2 = 0 then [| 0.; 0.; 1.; 0.; 0.; 0. |]
    else [| 0.; 1.; 0.; -.z; 0.; 0. |]
  in
  let axes =
    Nx.create f32 [| joints; 6 |] (Array.concat (List.init joints row))
  in
  let home =
    Motion.of_translation
      (Nx.create f32 [| 3 |] [| 0.; 0.; link *. Float.of_int joints |])
  in
  let rail = Nx.get [ 0 ] (lines 20 1)
  and angles = between 30 (-1.) 1. [| n; joints |] in
  {
    at =
      (fun on ->
        let axes = Nx.place on axes and home = Nx.place on home in
        let rail = Nx.place on rail and angles = Nx.place on angles in
        let loss angles =
          let joint i =
            let angle = Nx.slice Nx.[ A; I i ] angles in
            Motion.around (Nx.get [ i ] axes) ~angle
          in
          let tool = Motion.chain (List.init joints joint @ [ home ]) in
          Nx.sum (Nx.square (Line.distance rail (Motion.translation tool)))
        in
        let f = Rune.jit' (Rune.grad' loss) in
        fun () -> Nx.sync (f angles));
  }

(* The derivatives by the angles of the height of the same tool over a plane, as
   one formula whose constants are floats: a product with a zero or a one that
   is computed shows here. *)
let height_jacobian angles =
  let open Algebra in
  let axis i = blade (if i mod 2 = 0 then [ E 1; E 2 ] else [ E 3; E 1 ]) in
  let shift = of_float 1. - (of_float (link /. 2.) * blade [ E 3; Infinity ]) in
  let joint i =
    let half = Nx.mul_s (Nx.slice Nx.[ A; I i ] angles) 0.5 in
    of_number (Nx.cos half) - (of_number (Nx.sin half) * axis i)
  in
  let step (m, lines) i =
    let lines = sandwich m (axis i) :: lines in
    (m * joint i * shift, lines)
  in
  let m, lines =
    List.fold_left step (of_float 1., []) (List.init joints Fun.id)
  in
  let tool = sandwich m (blade [ Origin ]) in
  let plane = (of_float 0.6 * blade [ E 1 ]) + (of_float 0.8 * blade [ E 3 ]) in
  let slope l =
    let velocity = of_float 0.5 * ((tool * l) - (l * tool)) in
    to_number (grade 0 (velocity * plane))
  in
  Nx.stack ~axis:(-1) (List.rev_map slope lines)

let formula n = compiled1 height_jacobian (between 30 (-1.) 1. [| n; joints |])

(* Rows *)

let compiled name call on =
  Thumper.bench_with_setup name
    ~setup:(fun () ->
      let run = on (call ()) in
      run ();
      run)
    (fun run -> run ())

let cpu name call n =
  compiled
    (Printf.sprintf "%s-%d" name n)
    (fun () -> call n)
    (fun c -> c.at Nx.Host.on)

let cuda name call n =
  let open_device c =
    match Rig_gpus.open_ "CUDA" with
    | Error e -> failwith e
    | Ok gpu ->
        let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
        c.at D.on
  in
  compiled (Printf.sprintf "%s-%d" name n) (fun () -> call n) open_device

(* The one eager row holds the cost of building a formula, which a compiled call
   pays once. Its inputs are made in the worker: a tensor's first operation
   starts domains, after which thumper cannot fork. *)
let eager_move n =
  let host x = Nx.place Nx.Host.on x in
  Thumper.bench_with_setup
    (Printf.sprintf "move-points-%d" n)
    ~setup:(fun () -> (host (motions 1 n), host (points 2 n)))
    (fun (m, p) -> Nx.sync (Point.move m p))

let cpu_rows =
  [
    cpu "move-points" move_points 1024;
    cpu "move-points-by-one" move_by_one 1024;
    cpu "move-points-grad" move_grad 1024;
    cpu "move-circles" move_circles 1024;
    cpu "chain-8" chain 1024;
    cpu "exp" exp 1024;
    cpu "log" log 1024;
    cpu "line-meets-sphere" meet_sphere 1024;
    cpu "sphere-meets-sphere" meet_spheres 1024;
    cpu "arm-grad" arm_grad 1024;
    cpu "arm-formula" formula 1024;
  ]

(* A call on a GPU has a cost of its own, which hides what a small batch
   computes. These batches take several times as long. *)
let cuda_rows () =
  if Result.is_error (Rig_gpus.opens "CUDA") then []
  else
    [
      Thumper.group
        ~metrics:[ Thumper.Metric.wall_time ]
        "Cuda"
        [
          cuda "move-points" move_points 1048576;
          cuda "move-points-grad" move_grad 1048576;
          cuda "move-circles" move_circles 1048576;
          cuda "chain-8" chain 262144;
          cuda "arm-grad" arm_grad 65536;
          cuda "arm-formula" formula 262144;
        ];
    ]

(* A trial's setup compiles its program, which takes seconds where tolk's disk
   cache is cold. *)
let config = Thumper.Config.(default |> deadline 60.)

let () =
  exit
    (Thumper.run "hvel" ~config
       ([
          Thumper.group "Eager" [ eager_move 1024 ];
          Thumper.group "Cpu" cpu_rows;
        ]
       @ cuda_rows ()))
