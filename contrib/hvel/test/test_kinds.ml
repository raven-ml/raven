(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What every function of the kinds promises, checked on a table of them. *)

open Windtrap
open Hvel
open Space

(* The functions *)

(* [Radius] is a number that makes the spheres and circles drawn here meet. *)
type kind =
  | Number
  | Radius
  | Hit
  | Point
  | Vector
  | Line
  | Plane
  | Sphere
  | Circle
  | Motion
  | Twist
  | Quaternion
  | Matrix

type ('b, 'd) x = (float, 'b, 'd) Nx.t

type call =
  | One of { f : 'b 'd. ('b, 'd) x -> ('b, 'd) x list }
  | Two of { f : 'b 'd. ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x list }
  | Three of {
      f : 'b 'd. ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x list;
    }
  | Four of {
      f :
        'b 'd.
        ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x list;
    }

(* [free] functions give moved objects moved results. The others read numbers
   that depend on the frame. *)
type op = {
  name : string;
  args : kind list;
  results : kind list;
  free : bool;
  call : call;
}

let apply { call; _ } args =
  match (call, args) with
  | One { f }, [ a ] -> f a
  | Two { f }, [ a; b ] -> f a b
  | Three { f }, [ a; b; c ] -> f a b c
  | Four { f }, [ a; b; c; d ] -> f a b c d
  | _ -> invalid_arg "apply: a wrong number of arguments"

let one ?(free = true) name args results f =
  { name; args; results; free; call = f }

let hit_as like hit =
  let shape = Nx.shape hit in
  let ones = Nx.broadcast_to shape (Nx.ones_like (Nx.sum like)) in
  Nx.where hit ones (Nx.zeros_like ones)

let motions =
  let op = one in
  [
    op ~free:false "Motion.of_translation" [ Vector ] [ Motion ]
      (One { f = (fun v -> [ Motion.of_translation v ]) });
    op ~free:false "Motion.of_axis_angle" [ Vector; Number ] [ Motion ]
      (Two { f = (fun axis angle -> [ Motion.of_axis_angle ~axis ~angle ]) });
    op "Motion.around" [ Line; Number ] [ Motion ]
      (Two { f = (fun l angle -> [ Motion.around l ~angle ]) });
    op ~free:false "Motion.of_quaternion_wxyz" [ Quaternion ] [ Motion ]
      (One { f = (fun q -> [ Motion.of_quaternion_wxyz q ]) });
    op ~free:false "Motion.of_matrix" [ Matrix ] [ Motion ]
      (One { f = (fun a -> [ Motion.of_matrix a ]) });
    op "Motion.chain" [ Motion; Motion; Motion ] [ Motion ]
      (Three { f = (fun a b c -> [ Motion.chain [ a; b; c ] ]) });
    op "Motion.inverse" [ Motion ] [ Motion ]
      (One { f = (fun m -> [ Motion.inverse m ]) });
    op "Motion.interpolate" [ Motion; Motion; Number ] [ Motion ]
      (Three { f = (fun a b t -> [ Motion.interpolate a b t ]) });
    op "Motion.exp" [ Twist ] [ Motion ]
      (One { f = (fun v -> [ Motion.exp v ]) });
    op "Motion.log" [ Motion ] [ Twist ]
      (One { f = (fun m -> [ Motion.log m ]) });
    op "Motion.normalize" [ Motion ] [ Motion ]
      (One { f = (fun m -> [ Motion.normalize m ]) });
    op ~free:false "Motion.scale_translation" [ Motion; Number ] [ Motion ]
      (Two { f = (fun m s -> [ Motion.scale_translation m s ]) });
    op ~free:false "Motion.translation" [ Motion ] [ Point ]
      (One { f = (fun m -> [ Motion.translation m ]) });
    op ~free:false "Motion.to_quaternion_wxyz" [ Motion ] [ Quaternion ]
      (One { f = (fun m -> [ Motion.to_quaternion_wxyz m ]) });
    op ~free:false "Motion.to_matrix" [ Motion ] [ Matrix ]
      (One { f = (fun m -> [ Motion.to_matrix m ]) });
    op ~free:false "Twist.make" [ Vector; Vector ] [ Twist ]
      (Two { f = (fun angular linear -> [ Twist.make ~angular ~linear ]) });
    op "Twist.angular" [ Twist ] [ Vector ]
      (One { f = (fun v -> [ Twist.angular v ]) });
    op ~free:false "Twist.linear" [ Twist ] [ Vector ]
      (One { f = (fun v -> [ Twist.linear v ]) });
    op "Twist.velocity" [ Twist; Point ] [ Vector ]
      (Two { f = (fun v p -> [ Twist.velocity v p ]) });
    op "Twist.rate_vector" [ Twist; Vector ] [ Vector ]
      (Two { f = (fun v u -> [ Twist.rate_vector v u ]) });
    op "Twist.rate_sphere" [ Twist; Sphere ] [ Sphere ]
      (Two { f = (fun v s -> [ Twist.rate_sphere v s ]) });
    op ~free:false "Twist.scale_linear" [ Twist; Number ] [ Twist ]
      (Two { f = (fun v s -> [ Twist.scale_linear v s ]) });
    op "Twist.move" [ Motion; Twist ] [ Twist ]
      (Two { f = (fun m v -> [ Twist.move m v ]) });
    op "Point.move" [ Motion; Point ] [ Point ]
      (Two { f = (fun m p -> [ Point.move m p ]) });
    op "Point.distance" [ Point; Point ] [ Number ]
      (Two { f = (fun p q -> [ Point.distance p q ]) });
    op "Vector.move" [ Motion; Vector ] [ Vector ]
      (Two { f = (fun m v -> [ Vector.move m v ]) });
    op "Vector.length" [ Vector ] [ Number ]
      (One { f = (fun v -> [ Vector.length v ]) });
  ]

let flats =
  let op = one in
  [
    op "Line.make" [ Point; Vector ] [ Line ]
      (Two { f = (fun point direction -> [ Line.make ~point ~direction ]) });
    op "Line.through" [ Point; Point ] [ Line ]
      (Two { f = (fun p q -> [ Line.through p q ]) });
    op "Line.move" [ Motion; Line ] [ Line ]
      (Two { f = (fun m l -> [ Line.move m l ]) });
    op ~free:false "Line.scale" [ Line; Number ] [ Line ]
      (Two { f = (fun l s -> [ Line.scale l s ]) });
    op "Line.distance" [ Line; Point ] [ Number ]
      (Two { f = (fun l p -> [ Line.distance l p ]) });
    op "Line.closest" [ Line; Point ] [ Point ]
      (Two { f = (fun l p -> [ Line.closest l p ]) });
    op "Line.closest_points" [ Line; Line ] [ Point; Point ]
      (Two
         {
           f =
             (fun l k ->
               let ~first, ~second = Line.closest_points l k in
               [ first; second ]);
         });
    op "Line.direction" [ Line ] [ Vector ]
      (One { f = (fun l -> [ Line.direction l ]) });
    op "Line.meet_plane" [ Line; Plane ] [ Point; Hit ]
      (Two
         {
           f =
             (fun l p ->
               let ~point, ~hit = Line.meet_plane l p in
               [ point; hit_as l hit ]);
         });
    op "Line.meet_sphere" [ Line; Sphere ] [ Point; Point; Hit ]
      (Two
         {
           f =
             (fun l s ->
               let ~enter, ~leave, ~hit = Line.meet_sphere l s in
               [ enter; leave; hit_as l hit ]);
         });
    op "Line.normalize" [ Line ] [ Line ]
      (One { f = (fun l -> [ Line.normalize l ]) });
    op "Plane.make" [ Point; Vector ] [ Plane ]
      (Two { f = (fun point normal -> [ Plane.make ~point ~normal ]) });
    op "Plane.through" [ Point; Point; Point ] [ Plane ]
      (Three { f = (fun p q r -> [ Plane.through p q r ]) });
    op "Plane.move" [ Motion; Plane ] [ Plane ]
      (Two { f = (fun m p -> [ Plane.move m p ]) });
    op ~free:false "Plane.scale" [ Plane; Number ] [ Plane ]
      (Two { f = (fun p s -> [ Plane.scale p s ]) });
    op "Plane.signed_distance" [ Plane; Point ] [ Number ]
      (Two { f = (fun p x -> [ Plane.signed_distance p x ]) });
    op "Plane.normal" [ Plane ] [ Vector ]
      (One { f = (fun p -> [ Plane.normal p ]) });
    op "Plane.meet" [ Plane; Plane ] [ Line; Hit ]
      (Two
         {
           f =
             (fun p q ->
               let ~line, ~hit = Plane.meet p q in
               [ line; hit_as p hit ]);
         });
    op "Plane.normalize" [ Plane ] [ Plane ]
      (One { f = (fun p -> [ Plane.normalize p ]) });
  ]

let rounds =
  let op = one in
  [
    op "Plane.meet_sphere" [ Plane; Sphere ] [ Circle; Hit ]
      (Two
         {
           f =
             (fun p s ->
               let ~circle, ~hit = Plane.meet_sphere p s in
               [ circle; hit_as p hit ]);
         });
    op "Sphere.make" [ Point; Radius ] [ Sphere ]
      (Two { f = (fun center radius -> [ Sphere.make ~center ~radius ]) });
    op "Sphere.through"
      [ Point; Point; Point; Point ]
      [ Sphere ]
      (Four { f = (fun p q r s -> [ Sphere.through p q r s ]) });
    op "Sphere.of_point" [ Point ] [ Sphere ]
      (One { f = (fun p -> [ Sphere.of_point p ]) });
    op "Sphere.of_plane" [ Plane ] [ Sphere ]
      (One { f = (fun p -> [ Sphere.of_plane p ]) });
    op "Sphere.of_surface" [ Point; Vector; Number ] [ Sphere ]
      (Three
         {
           f =
             (fun point normal curvature ->
               [ Sphere.of_surface ~point ~normal ~curvature ]);
         });
    op "Sphere.move" [ Motion; Sphere ] [ Sphere ]
      (Two { f = (fun m s -> [ Sphere.move m s ]) });
    op ~free:false "Sphere.scale" [ Sphere; Number ] [ Sphere ]
      (Two { f = (fun s k -> [ Sphere.scale s k ]) });
    op "Sphere.normalize" [ Sphere ] [ Sphere ]
      (One { f = (fun s -> [ Sphere.normalize s ]) });
    op "Sphere.center" [ Sphere ] [ Point ]
      (One { f = (fun s -> [ Sphere.center s ]) });
    op "Sphere.radius" [ Sphere ] [ Number ]
      (One { f = (fun s -> [ Sphere.radius s ]) });
    op "Sphere.curvature" [ Sphere ] [ Number ]
      (One { f = (fun s -> [ Sphere.curvature s ]) });
    op "Sphere.normal_at" [ Sphere; Point ] [ Vector ]
      (Two { f = (fun s p -> [ Sphere.normal_at s p ]) });
    op "Sphere.closest" [ Sphere; Point ] [ Point ]
      (Two { f = (fun s p -> [ Sphere.closest s p ]) });
    op "Sphere.signed_distance" [ Sphere; Point ] [ Number ]
      (Two { f = (fun s p -> [ Sphere.signed_distance s p ]) });
    op "Sphere.inner_product" [ Sphere; Sphere ] [ Number ]
      (Two { f = (fun s t -> [ Sphere.inner_product s t ]) });
    op "Sphere.meet" [ Sphere; Sphere ] [ Circle; Hit ]
      (Two
         {
           f =
             (fun s t ->
               let ~circle, ~hit = Sphere.meet s t in
               [ circle; hit_as s hit ]);
         });
    op "Circle.make" [ Point; Vector; Radius ] [ Circle ]
      (Three
         {
           f =
             (fun center normal radius ->
               [ Circle.make ~center ~normal ~radius ]);
         });
    op "Circle.through" [ Point; Point; Point ] [ Circle ]
      (Three { f = (fun p q r -> [ Circle.through p q r ]) });
    op "Circle.move" [ Motion; Circle ] [ Circle ]
      (Two { f = (fun m c -> [ Circle.move m c ]) });
    op ~free:false "Circle.scale" [ Circle; Number ] [ Circle ]
      (Two { f = (fun c s -> [ Circle.scale c s ]) });
    op "Circle.center" [ Circle ] [ Point ]
      (One { f = (fun c -> [ Circle.center c ]) });
    op "Circle.normal" [ Circle ] [ Vector ]
      (One { f = (fun c -> [ Circle.normal c ]) });
    op "Circle.radius" [ Circle ] [ Number ]
      (One { f = (fun c -> [ Circle.radius c ]) });
    op "Circle.distance" [ Circle; Point ] [ Number ]
      (Two { f = (fun c p -> [ Circle.distance c p ]) });
    op "Circle.normalize" [ Circle ] [ Circle ]
      (One { f = (fun c -> [ Circle.normalize c ]) });
  ]

let ops = motions @ flats @ rounds
let each name f = cases name ~id:(fun op -> op.name) ops f

(* Arguments *)

let width = function
  | Number | Radius | Hit -> 1
  | Point | Vector -> 3
  | Plane | Quaternion -> 4
  | Sphere -> 5
  | Line | Twist -> 6
  | Motion -> 8
  | Circle -> 10
  | Matrix -> 16

let name_of = function
  | Number | Radius | Hit | Matrix -> None
  | Point -> Some "a point"
  | Vector -> Some "a vector"
  | Plane -> Some "a plane"
  | Quaternion -> Some "a quaternion"
  | Sphere -> Some "a sphere"
  | Line -> Some "a line"
  | Twist -> Some "a twist"
  | Motion -> Some "a motion"
  | Circle -> Some "a circle"

(* The axes of one object. *)
let axes_of = function
  | Number | Radius | Hit -> [||]
  | Matrix -> [| 4; 4 |]
  | kind -> [| width kind |]

(* One object, near the origin and large enough to meet the others. *)
let numbers state kind =
  let uniform a b = a +. Random.State.float state (b -. a) in
  let place () =
    let x = uniform (-0.8) 0.8 in
    let y = uniform (-0.8) 0.8 in
    (x, y, uniform (-0.8) 0.8)
  in
  let rec direction () =
    let v = place () in
    if length v < 0.4 then direction () else v
  in
  let rigid () =
    { axis = direction (); angle = uniform 0.5 2.5; shift = place () }
  in
  match kind with
  | Number -> [ uniform 0.3 1.2 ]
  | Radius -> [ uniform 1.5 1.7 ]
  | Hit -> [ 1. ]
  | Point -> list (place ())
  | Vector -> list (direction ())
  | Line -> line_numbers (place ()) (direction ())
  | Plane -> plane_numbers (place ()) (direction ())
  | Sphere -> sphere_numbers (place ()) (uniform 1.5 1.7)
  | Circle -> circle_numbers (place ()) (direction ()) (uniform 1.5 1.7)
  | Motion -> motion_numbers (rigid ())
  | Twist -> list (direction ()) @ list (place ())
  | Quaternion -> List.init 4 (fun _ -> uniform 0.2 1.)
  | Matrix ->
      let m = rigid () in
      let x = turn m (1., 0., 0.) and y = turn m (0., 1., 0.) in
      let z = turn m (0., 0., 1.) in
      let row f = [ f x; f y; f z; f m.shift ] in
      row (fun (a, _, _) -> a)
      @ row (fun (_, a, _) -> a)
      @ row (fun (_, _, a) -> a)
      @ [ 0.; 0.; 0.; 1. ]

let draw seed kind batch =
  let state = Random.State.make [| seed; width kind |] in
  let n = Array.fold_left ( * ) 1 batch in
  let numbers = List.concat (List.init n (fun _ -> numbers state kind)) in
  Nx.create f64 (Array.append batch (axes_of kind)) (Array.of_list numbers)

let arguments op batch = List.mapi (fun i k -> draw i k batch) op.args

(* The functions on one axis. The arguments' numbers follow each other on the
   last axis of [x], and so do the results'. *)

let flatten kind x =
  let batch = Nx.ndim x - Array.length (axes_of kind) in
  let shape = Array.sub (Nx.shape x) 0 batch in
  Nx.reshape (Array.append shape [| width kind |]) x

let pack kinds xs = Nx.concatenate ~axis:(-1) (List.map2 flatten kinds xs)

let unpack kinds x =
  let batch = Array.sub (Nx.shape x) 0 (Nx.ndim x - 1) in
  let part kind x = Nx.reshape (Array.append batch (axes_of kind)) x in
  List.map2 part kinds (columns (List.map width kinds) x)

let flat op x = pack op.results (apply op (unpack op.args x))

let some op =
  let x = pack op.args (arguments op [| 6 |]) in
  let hits = List.nth (List.rev (unpack op.results (flat op x))) 0 in
  if List.mem Hit op.results then check ~msg:"hits" 0. (Array.make 6 1.) hits;
  x

(* Shapes *)

let shapes =
  let expected op batch =
    List.map (fun k -> Array.append batch (axes_of k)) op.results
  in
  let shapes_are op batch args =
    equal
      (Windtrap.list (array int))
      (expected op batch)
      (List.map Nx.shape (apply op args))
  in
  [
    each "a batch is computed object by object" (fun op ->
        let args = arguments op [| 2; 3 |] in
        shapes_are op [| 2; 3 |] args;
        shapes_are op [||] (arguments op [||]);
        let together = pack op.results (apply op args) in
        for i = 0 to 1 do
          for j = 0 to 2 do
            let one = List.map (Nx.get [ i; j ]) args in
            same 1e-13
              (pack op.results (apply op one))
              (Nx.get [ i; j ] together)
          done
        done);
    each "a batch may be empty" (fun op ->
        shapes_are op [| 0 |] (arguments op [| 0 |]);
        shapes_are op [| 2; 0 |] (arguments op [| 2; 0 |]));
    each "batches broadcast" (fun op ->
        if List.length op.args < 2 then skip ~reason:"it takes one argument" ();
        let batch i = if i = 0 then [| 4; 1 |] else [| 3 |] in
        let args = List.mapi (fun i k -> draw i k (batch i)) op.args in
        shapes_are op [| 4; 3 |] args;
        let wide =
          List.map2
            (fun k x -> Nx.broadcast_to (Array.append [| 4; 3 |] (axes_of k)) x)
            op.args args
        in
        same 1e-13
          (pack op.results (apply op wide))
          (pack op.results (apply op args)));
    each "a wrong last axis raises" (fun op ->
        List.iteri
          (fun i kind ->
            match name_of kind with
            | None -> ()
            | Some name ->
                let wrong shape =
                  let args = arguments op [| 2 |] in
                  let bad = Nx.ones f64 shape in
                  List.mapi (fun j x -> if i = j then bad else x) args
                in
                let refuses shape text =
                  let sub =
                    Printf.sprintf
                      "Hvel.%s: %s has %d numbers on its last axis, got %s"
                      op.name name (width kind) text
                  in
                  raises_match (Exn.invalid_arg ~sub) (fun () ->
                      apply op (wrong shape))
                in
                refuses [| 2; 7 |] "[2; 7]";
                refuses [||] "[]")
          op.args);
    each "batches that do not broadcast raise" (fun op ->
        if List.length op.args < 2 then skip ~reason:"it takes one argument" ();
        (* Each argument in turn is the one that differs. *)
        List.iteri
          (fun i _ ->
            let batch j = if i = j then [| 3 |] else [| 2 |] in
            let args = List.mapi (fun j k -> draw j k (batch j)) op.args in
            raises_match
              (Exn.invalid_arg ~sub:("Hvel." ^ op.name ^ ": "))
              (fun () -> apply op args);
            raises_match (Exn.invalid_arg ~sub:"do not broadcast") (fun () ->
                apply op args))
          op.args);
    test "a refusal names both kinds and both shapes" (fun () ->
        raises
          (Invalid_argument
             "Hvel.Line.move: a motion of shape [2; 8] and a line of shape [3; \
              6] do not broadcast") (fun () ->
            Line.move (Nx.ones f64 [| 2; 8 |]) (Nx.ones f64 [| 3; 6 |])));
    test "of_matrix takes the first three rows" (fun () ->
        let a = draw 0 Matrix [| 2; 5 |] in
        let rows = Nx.slice [ Nx.A; Nx.A; Nx.R (0, 3) ] a in
        same 0. (Motion.of_matrix a) (Motion.of_matrix rows));
    test "of_matrix refuses other shapes" (fun () ->
        List.iter
          (fun (shape, text) ->
            raises
              (Invalid_argument
                 ("Hvel.Motion.of_matrix: a matrix has 3 by 4 or 4 by 4 \
                   numbers on its last axes, got " ^ text))
              (fun () -> Motion.of_matrix (Nx.ones f64 shape)))
          [ ([| 4 |], "[4]"); ([| 2; 4 |], "[2; 4]"); ([| 4; 3 |], "[4; 3]") ]);
  ]

(* Transformations *)

let transformations =
  [
    each "the derivative is the limit of differences" (fun op ->
        let x = some op in
        let v = Nx.sin (Nx.mul_s (Nx.add_s x 1.) 7.) in
        let _, dy = Rune.jvp' (flat op) x v in
        (* Central differences, of which two steps cancel the third order. *)
        let slope h =
          let at h = flat op (Nx.add x (Nx.mul_s v h)) in
          Nx.div_s (Nx.sub (at h) (at (-.h))) (2. *. h)
        in
        let dy' =
          let wide = slope 2e-4 and narrow = slope 1e-4 in
          Nx.div_s (Nx.sub (Nx.mul_s narrow 4.) wide) 3.
        in
        let scale = Nx.item [] (Nx.max (Nx.abs dy')) +. 1. in
        same 1e-7 (Nx.div_s dy' scale) (Nx.div_s dy scale);
        (* Backward, against forward. *)
        let w = Nx.cos (Nx.mul_s dy' 3.) in
        let g = Rune.grad' (fun x -> Nx.sum (Nx.mul w (flat op x))) x in
        let forward = Nx.item [] (Nx.sum (Nx.mul w dy)) in
        let scale = 1. +. Float.abs forward in
        check 1e-11
          [| forward /. scale |]
          (Nx.div_s (Nx.sum (Nx.mul g v)) scale));
    each "the second derivative is the limit of differences" (fun op ->
        let x = some op in
        let v = Nx.sin (Nx.mul_s (Nx.add_s x 1.) 7.) in
        let first x = snd (Rune.jvp' (flat op) x v) in
        let at h = first (Nx.add x (Nx.mul_s v h)) in
        let h = 1e-5 in
        let d = Nx.div_s (Nx.sub (at h) (at (-.h))) (2. *. h) in
        let scale = Nx.item [] (Nx.max (Nx.abs d)) +. 1. in
        same 1e-6 (Nx.div_s d scale)
          (Nx.div_s (snd (Rune.jvp' first x v)) scale));
    each "vmap is the batch" (fun op ->
        let x = some op in
        same 1e-13 (flat op x) (Rune.vmap' (flat op) x));
    cases "a compiled call gives the same numbers" ~id:fst
      [ ("motions", motions); ("flats", flats); ("rounds", rounds) ]
      (fun (_, ops) ->
        Compiled.here ();
        let widths op = List.fold_left (fun n k -> n + width k) 0 op.args in
        let every x =
          Nx.concatenate ~axis:(-1)
            (List.map2 flat ops (columns (List.map widths ops) x))
        in
        let x = Nx.concatenate ~axis:(-1) (List.map some ops) in
        same 1e-12 (every x) (Rune.jit' every x));
    each "float32 gives float64's numbers, to its rounding" (fun op ->
        let x = Nx.cast Nx.float32 (some op) in
        let y = flat op x in
        let y' = flat op (Nx.cast f64 x) in
        let scale = 1. +. Nx.item [] (Nx.max (Nx.abs y')) in
        same 1e-5 (Nx.div_s y' scale) (Nx.div_s y scale));
    each "donated arguments are read whole" (fun op ->
        let args = arguments op [| 3 |] in
        let y = pack op.results (apply op args) in
        let args = List.map (fun x -> Nx.donate (Nx.copy x)) args in
        same 0. y (pack op.results (apply op args)));
  ]

(* Meetings *)

let meetings =
  let meetings = List.filter (fun op -> List.mem Hit op.results) ops in
  [
    cases "a NaN counts as a hit and stays in the result"
      ~id:(fun op -> op.name)
      meetings
      (fun op ->
        let args = arguments op [||] in
        List.iteri
          (fun i _ ->
            let nan x = Nx.full_like x Float.nan in
            let args = List.mapi (fun j x -> if i = j then nan x else x) args in
            match List.rev (apply op args) with
            | hit :: results ->
                check ~msg:"hit" 0. [| 1. |] hit;
                List.iter nan_all results
            | [] -> fail "no result")
          args);
  ]

(* Devices *)

(* Two devices whose work this process computes. *)
module Two =
  (val Nx.devices
         (List.map
            (fun name -> Result.get_ok (Rig.software name))
            [ "hvel-0"; "hvel-1" ]))

let devices =
  let text p = Format.asprintf "%a" Nx.Placement.pp p in
  let places = [ Two.on; Two.split ~axis:0 ] in
  [
    each "a result lies where its arguments do" (fun op ->
        let args = arguments op [| 4 |] in
        let y = pack op.results (apply op args) in
        List.iter
          (fun at ->
            let results = apply op (List.map (Nx.place at) args) in
            List.iter
              (fun r -> equal string (text at) (text (Nx.placement r)))
              results;
            same 1e-13 y (pack op.results results))
          places);
  ]

(* Motions *)

(* One motion of space, on an object of each kind. *)
let moved g kind x =
  match kind with
  | Number | Radius | Hit -> x
  | Point -> Point.move g x
  | Vector -> Vector.move g x
  | Line -> Line.move g x
  | Plane -> Plane.move g x
  | Sphere -> Sphere.move g x
  | Circle -> Circle.move g x
  | Twist -> Twist.move g x
  | Motion -> Motion.chain [ g; x; Motion.inverse g ]
  | Quaternion | Matrix -> invalid_arg "moved: numbers of one frame"

let g =
  tensor
    (motion_numbers { axis = (1., -2., 3.); angle = 2.; shift = (3., -1., 2.) })

let g' =
  tensor
    (motion_numbers { axis = (0., 2., 1.); angle = -1.; shift = (1., 5., 0.) })

let geometric =
  [
    ("point", Point);
    ("vector", Vector);
    ("line", Line);
    ("plane", Plane);
    ("sphere", Sphere);
    ("circle", Circle);
    ("twist", Twist);
  ]

let laws =
  [
    each "moved objects have moved results and the same measures" (fun op ->
        if not op.free then
          skip ~reason:"it reads numbers that depend on the frame" ();
        let args = unpack op.args (some op) in
        same 1e-10
          (pack op.results (List.map2 (moved g) op.results (apply op args)))
          (pack op.results (apply op (List.map2 (moved g) op.args args))));
    cases "move is an action of chain" ~id:fst geometric (fun (_, kind) ->
        let x = draw 0 kind [| 5 |] in
        let nothing = Motion.exp (Nx.zeros f64 [| 6 |]) in
        same 0. x (moved nothing kind x);
        same 1e-10
          (moved g kind (moved g' kind x))
          (moved (Motion.chain [ g; g' ]) kind x);
        same 1e-10 x (moved (Motion.inverse g) kind (moved g kind x)));
  ]

(* Every coefficient of the kinds' [move] *)

let conformal = Algebra.[ E 1; E 2; E 3; Infinity; Origin ]

(* The blades of each kind, up to a sign and to what [Algebra] says. *)
let vector_blades = Algebra.[ [ E 1 ]; [ E 2 ]; [ E 3 ] ]
let turn_blades = Algebra.[ [ E 2; E 3 ]; [ E 3; E 1 ]; [ E 1; E 2 ] ]
let plane_blades = vector_blades @ Algebra.[ [ Infinity ] ]
let sphere_blades = plane_blades @ Algebra.[ [ Origin ] ]

let line_blades =
  turn_blades
  @ Algebra.[ [ E 1; Infinity ]; [ E 2; Infinity ]; [ E 3; Infinity ] ]

let circle_blades =
  List.filter (fun b -> List.length b = 2) (Algebra.blades conformal)

let motion_blades =
  Algebra.
    [
      [];
      [ E 3; E 2 ];
      [ E 1; E 3 ];
      [ E 2; E 1 ];
      [ Infinity; E 1; E 2; E 3 ];
      [ Infinity; E 1 ];
      [ Infinity; E 2 ];
      [ Infinity; E 3 ];
    ]

(* [move] is of degree 2 in the motion's numbers and 1 in the object's, so its
   values on these determine it. *)
let exact =
  let motions =
    let e i = List.init 8 (fun j -> if i = j then 1. else 0.) in
    let pair i j = if i = j then e i else List.map2 ( +. ) (e i) (e j) in
    let pairs i = List.init (8 - i) (fun j -> tensor (pair i (i + j))) in
    Nx.stack (List.concat (List.init 8 pairs))
  in
  let expected ?(objects = Fun.id) blades =
    let reversed = List.map List.rev motion_blades in
    let m = Dense.of_numbers conformal motion_blades motions in
    let m' = Dense.of_numbers conformal reversed motions in
    let across = Nx.unsqueeze ~axes:[ 1 ] in
    let x =
      Dense.of_numbers conformal blades (Nx.eye f64 (List.length blades))
    in
    Dense.to_numbers conformal blades
      (Nx.matmul (Nx.matmul (across m) (objects x)) (across m'))
  in
  let motions = Nx.unsqueeze ~axes:[ 1 ] motions in
  [
    cases "move is m * x * reverse m, coefficient by coefficient" ~id:fst
      [
        ("line", (Line, line_blades));
        ("twist", (Twist, line_blades));
        ("plane", (Plane, plane_blades));
        ("sphere", (Sphere, sphere_blades));
        ("circle", (Circle, circle_blades));
      ]
      (fun (_, (kind, blades)) ->
        let objects = Nx.eye f64 (List.length blades) in
        same 1e-12 (expected blades) (moved motions kind objects));
    test "a vector turns by the first quaternion alone" (fun () ->
        let turned = expected vector_blades in
        let numbers = moved motions Vector (Nx.eye f64 3) in
        (* A shift maps no vector to a vector. *)
        same 1e-12 turned numbers);
    test "a point is the end of a vector from the origin" (fun () ->
        let origin = Dense.blade conformal [ Algebra.Origin ] in
        let ends = Nx.add origin in
        same 1e-12
          (expected ~objects:ends vector_blades)
          (moved motions Point (Nx.eye f64 3)));
  ]

(* The gradient of each distance by the point *)

let gradients =
  [
    prop "a distance's gradient by the point has length 1"
      (Gen.quad place direction size place) (fun (c, n, r, x) ->
        let gap = x -: c in
        assume (length gap > 0.1);
        assume (length (cross (unit n) gap) > 0.1);
        let has_length_1 name distance =
          let gradient = Rune.grad' distance (of_v x) in
          check ~msg:name 1e-6 [| 1. |] (Vector.length gradient)
        in
        has_length_1 "a point" (Point.distance (of_v c));
        has_length_1 "a line" (Line.distance (line c n));
        has_length_1 "a plane" (Plane.signed_distance (plane c n));
        has_length_1 "a sphere" (Sphere.signed_distance (sphere c r));
        has_length_1 "a circle" (Circle.distance (circle c n r)));
    test "it is zero at the center of a sphere" (fun () ->
        let c = (1., 2., 3.) in
        let distance = Sphere.signed_distance (sphere c 2.) in
        check 0. [| 0.; 0.; 0. |] (Rune.grad' distance (of_v c)));
  ]

let () =
  exit
    (run "hvel kinds"
       [
         group "shapes" shapes;
         group "transformations" transformations;
         group "meetings" meetings;
         group "devices" devices;
         group "laws" laws;
         group "move" exact;
         group "gradients" gradients;
       ])
