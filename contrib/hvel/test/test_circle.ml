(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hvel
open Space

let z = (0., 0., 1.)
let ring = circle (0., 0., 1.) z 2.

let building =
  [
    test "make" (fun () ->
        (* The products of (0, 0, 1, 1, 0) and (0, 0, 1, -1.5, 1). *)
        let c =
          Circle.make
            ~center:(tensor [ 0.; 0.; 1. ])
            ~normal:(tensor [ 0.; 0.; 3. ])
            ~radius:(scalar 2.)
        in
        check 0. [| 0.; 0.; 0.; 0.; 0.; 0.; 0.; -2.5; 1.; 1. |] c;
        check 0. [| 0.; 0.; 1. |] (Circle.center c);
        check 0. [| 0.; 0.; 1. |] (Circle.normal c);
        check 0. [| 2. |] (Circle.radius c));
    prop "center, normal and radius read what make was given"
      (Gen.triple place direction size) (fun (p, n, r) ->
        let c =
          Circle.make ~center:(of_v p) ~normal:(of_v n) ~radius:(scalar r)
        in
        same 1e-13 (circle p n r) c;
        same 1e-13 (of_v p) (Circle.center c);
        same 1e-14 (of_v (unit n)) (Circle.normal c);
        check 1e-11 [| r |] (Circle.radius c));
    prop "any sphere that cuts the plane in the circle gives its numbers"
      (Gen.quad place direction size size) (fun (p, n, r, height) ->
        let up = height *: unit n in
        let r' = Float.sqrt ((r *. r) +. (height *. height)) in
        let ~circle:c, ~hit =
          Plane.meet_sphere (plane p n) (sphere (p +: up) r')
        in
        is_hit true hit;
        same 1e-11 (circle p n r) c);
    test "through turns counterclockwise seen from its normal" (fun () ->
        let p = tensor [ 2.; 0.; 1. ] and q = tensor [ 0.; 2.; 1. ] in
        let r = tensor [ -2.; 0.; 1. ] in
        same 1e-15 ring (Circle.through p q r);
        same 1e-15 (circle (0., 0., 1.) (0., 0., -1.) 2.) (Circle.through p r q));
    prop "a circle through three points holds them"
      (Gen.triple place place place) (fun (p, q, r) ->
        assume (length (cross (q -: p) (r -: p)) > 0.5);
        let c = Circle.through (of_v p) (of_v q) (of_v r) in
        List.iter
          (fun x -> check 1e-7 [| 0. |] (Circle.distance c (of_v x)))
          [ p; q; r ];
        same 1e-10 (Circle.normal c) (of_v (unit (cross (q -: p) (r -: p)))));
    prop "a moved circle is around the moved center"
      (Gen.quad rigid place direction size) (fun (m, p, n, r) ->
        same 1e-11
          (circle (apply m p) (turn m n) r)
          (Circle.move (motion m) (circle p n r)));
  ]

let distances =
  [
    test "distance is to the curve" (fun () ->
        (* 4 over the plane, and 3 outside the circle within it. *)
        check 0. [| 5. |] (Circle.distance ring (tensor [ 5.; 0.; 5. ]));
        check 0. [| 1. |] (Circle.distance ring (tensor [ 0.; -1.; 1. ])));
    prop "it is the least over the points of the circle"
      (Gen.quad place direction size place) (fun (p, n, r, x) ->
        let n = unit n in
        let y = x -: p in
        let flat = y -: (dot n y *: n) in
        assume (length flat > 0.1);
        let nearest = p +: (r *: unit flat) in
        check 1e-11
          [| length (x -: nearest) |]
          (Circle.distance (circle p n r) (of_v x)));
    test "its gradient on the axis and on the curve" (fun () ->
        let gradient x = Rune.grad' (Circle.distance ring) (tensor x) in
        check 0. [| 2. |] (Circle.distance ring (tensor [ 0.; 0.; 1. ]));
        check 0. [| 0.; 0.; 0. |] (gradient [ 0.; 0.; 1. ]);
        check 0. [| 0. |] (Circle.distance ring (tensor [ 0.; 2.; 1. ]));
        check 0. [| 0.; 0.; 0. |] (gradient [ 0.; 2.; 1. ]);
        finite "by the circle"
          (Rune.grad' (fun c -> Circle.distance c (tensor [ 0.; 2.; 1. ])) ring));
  ]

(* Ten numbers of size 1. *)
let noise = Gen.array ~size:(Gen.constant 10) (Gen.float_range (-1.) 1.)
let perturbed c eps xs = Nx.add c (Nx.mul_s (Nx.create f64 [| 10 |] xs) eps)

(* Whether ten numbers are those of the circle they are read as. *)
let is_circle eps c =
  same eps c
    (Circle.make ~center:(Circle.center c) ~normal:(Circle.normal c)
       ~radius:(Circle.radius c))

let normalizing =
  [
    prop "normalize leaves a circle" (Gen.triple place direction size)
      (fun (p, n, r) ->
        let c = circle p n r in
        same 1e-10 c (Circle.normalize c);
        let tripled = Circle.normalize (Nx.mul_s c 3.) in
        same 1e-10 c tripled;
        check 1e-10 [| r |] (Circle.radius tripled));
    prop "it makes a circle of numbers close to one"
      (Gen.quad place direction size noise) (fun (p, n, r, xs) ->
        assume (r > 0.5);
        let c = circle p n r in
        let raw = perturbed c 1e-3 xs in
        let d = Circle.normalize raw in
        is_circle 1e-9 d;
        same 1e-9 d (Circle.normalize d);
        same 0.5 c d;
        let n = Circle.normal raw in
        let length = Vector.length n in
        same ~msg:"center" 1e-11 (Circle.center raw) (Circle.center d);
        same ~msg:"normal" 1e-11 (Nx.div n length) (Circle.normal d);
        same ~msg:"radius" 1e-9
          (Nx.div (Circle.radius raw) length)
          (Circle.radius d));
    test "numbers that no point satisfies give radius 0" (fun () ->
        (* The plane z = 0 and the sphere [(0, 0, 0, 2, 1)], of square -4. *)
        let raw = tensor [ 0.; 0.; 0.; 0.; 0.; 0.; 0.; 2.; 1.; 0. ] in
        same 0. (circle (0., 0., 0.) z 0.) (Circle.normalize raw);
        finite "gradient"
          (Rune.grad' (fun c -> Nx.sum (Circle.normalize c)) raw));
    prop "it commutes with move"
      (Gen.quad rigid (Gen.pair place direction) size noise)
      (fun (m, (p, n), r, xs) ->
        assume (r > 0.5);
        let raw = perturbed (circle p n r) 1e-3 xs and m = motion m in
        same 1e-8
          (Circle.move m (Circle.normalize raw))
          (Circle.normalize (Circle.move m raw)));
    test "a mean of circles" (fun () ->
        (* Two rings of one axis, 2 apart. *)
        let mean =
          Nx.mul_s
            (Nx.add (circle (0., 0., 0.) z 2.) (circle (0., 0., 2.) z 2.))
            0.5
        in
        let c = Circle.normalize mean in
        is_circle 1e-14 c;
        check 1e-14 [| 0.; 0.; 1. |] (Circle.center c);
        check 1e-14 [| 0.; 0.; 1. |] (Circle.normal c));
  ]

(* Rounding *)

let single x = Nx.cast Nx.float32 x

let ring_of s =
  Circle.make ~center:(single s.center) ~normal:(single s.normal)
    ~radius:(single s.radius)

let ball center radius =
  Sphere.make ~center:(single center) ~radius:(single radius)

let hits hit = Nx.item [] (Nx.sum (Nx.cast Nx.int64 hit))

(* That what [f] makes of a scene has the center, the normal and the radius of
   what [expected] does. The bounds are in epsilons, for a distance [d] to the
   origin. *)
let circle_far name ?(center = fun d -> 3. *. d) ?(normal = fun _ -> 1.) f
    expected =
  far name (fun d s ->
      let c = f s and e = expected s in
      close ~msg:"center" (center d) (Circle.center c) e.center;
      close ~msg:"normal" (normal d) (Circle.normal c) e.normal;
      close ~msg:"radius" (d *. d) (Circle.radius c) e.radius)

(* The plane through [beside] across [normal]. *)
let wall s = Plane.make ~point:(single s.beside) ~normal:(single s.normal)

(* The circle where it cuts the sphere around [center], on vectors. *)
let cut s =
  let height = Nx.vecdot s.normal (Nx.sub s.center s.beside) in
  let step = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] height) s.normal in
  let radius = Nx.sqrt (Nx.sub (Nx.square s.radius) (Nx.square height)) in
  { s with center = Nx.sub s.center step; radius }

let rounding =
  let turned = { axis = (1., -2., 3.); angle = 2.; shift = (0., 0., 0.) } in
  [
    circle_far "make" ring_of Fun.id;
    circle_far "normalize" (fun s -> Circle.normalize (ring_of s)) Fun.id;
    circle_far "through"
      ~normal:(fun d -> d /. 2.)
      (fun s ->
        let a = Nx.cross s.normal (crossing s).normal in
        let a = Nx.div a (Nx.unsqueeze ~axes:[ -1 ] (Vector.length a)) in
        let at a =
          let step = Nx.mul (Nx.unsqueeze ~axes:[ -1 ] s.radius) a in
          single (Nx.add s.center step)
        in
        Circle.through (at a) (at (Nx.cross s.normal a)) (at (Nx.neg a)))
      Fun.id;
    circle_far "move"
      ~normal:(fun _ -> 3.)
      (fun s -> Circle.move (single (motion turned)) (ring_of s))
      (fun s ->
        let m = motion turned in
        {
          s with
          center = Point.move m s.center;
          normal = Vector.move m s.normal;
        });
    circle_far "Sphere.meet"
      ~center:(fun d -> d *. d)
      (fun s ->
        let ~circle, ~hit:_ =
          Sphere.meet (ball s.center s.radius) (ball s.beside s.other)
        in
        circle)
      crossing;
    circle_far "Plane.meet_sphere"
      (fun s ->
        let ~circle, ~hit:_ =
          Plane.meet_sphere (wall s) (ball s.center s.radius)
        in
        circle)
      cut;
    far "distance" (fun d s ->
        let x = Nx.sub s.apart s.center in
        let height = Nx.vecdot s.normal x in
        let along = Vector.length (Nx.cross s.normal x) in
        close
          (d *. d /. 2.)
          (Circle.distance (ring_of s) (single s.apart))
          (Vector.length
             (Nx.stack ~axis:(-1)
                [ height; Nx.sub along s.radius; Nx.zeros_like height ])));
    far "spheres that cross and spheres apart" (fun _ s ->
        let x = ball s.center s.radius in
        let ~hit, .. = Sphere.meet x (ball s.beside s.other) in
        equal ~msg:"crossing" int64 1000L (hits hit);
        let ~hit, .. = Sphere.meet x (ball s.apart s.other) in
        equal ~msg:"apart" int64 0L (hits hit));
    far "planes that cut a sphere and planes apart" (fun _ s ->
        let x = ball s.center s.radius in
        let meets center =
          let normal = single (crossing s).normal in
          let p = Plane.make ~point:(single center) ~normal in
          let ~hit, .. = Plane.meet_sphere p x in
          let ~hit:hit', .. = Sphere.meet (Sphere.of_plane p) x in
          (hits hit, hits hit')
        in
        equal ~msg:"cutting" (pair int64 int64) (1000L, 1000L) (meets s.beside);
        equal ~msg:"apart" (pair int64 int64) (0L, 0L) (meets s.apart));
  ]

(* At the ends of float32's range *)

let range =
  let read part { f } =
    corners ("normalize keeps the " ^ part) (fun ~size ~factor ->
        let c = circle (size *: (0.1, 0.2, -0.3)) (1., 2., 2.) size in
        (* What the ten numbers grow as. *)
        let l = size and l2 = size *. size in
        let sizes = tensor [ l; l; l2; 1.; l; l2; 1.; l2; 1.; l ] in
        let f x = f (Circle.normalize x) in
        holds_in_float32 part { f } ~sizes:(Nx.mul_s sizes factor)
          (Nx.mul_s c factor))
  in
  [
    read "center" { f = Circle.center };
    read "normal" { f = Circle.normal };
    read "radius" { f = Circle.radius };
  ]

let extra =
  [
    prop "of_line embeds a line on circle blades" (Gen.pair place direction)
      (fun (p, d) ->
        let l = line p d in
        let c = Circle.of_line l in
        let expected = Algebra.(write circle_basis (of_line l)) in
        same 1e-14 expected c;
        let origin_blades =
          Algebra.
            [
              [ E 1; Origin ];
              [ E 2; Origin ];
              [ E 3; Origin ];
              [ Infinity; Origin ];
            ]
        in
        let el = Algebra.of_circle c in
        List.iter
          (fun b -> check 0. [| 0. |] (Algebra.coefficient b el))
          origin_blades;
        let round = Algebra.(to_line (without origin_blades el)) in
        same 1e-14 l round);
    prop "scale matches Circle.make on scaled center and radius"
      (Gen.quad place direction size (Gen.float_range 0.2 5.))
      (fun (c, n, r, f) ->
        let scaled = Circle.scale (circle c n r) (scalar f) in
        let expected =
          Circle.make ~center:(of_v (f *: c)) ~normal:(of_v n)
            ~radius:(scalar (f *. r))
        in
        same 1e-10 expected scaled;
        same 1e-10 (of_v (f *: c)) (Circle.center scaled);
        same 1e-12 (of_v (unit n)) (Circle.normal scaled);
        check 1e-10 [| f *. r |] (Circle.radius scaled));
  ]

let () =
  exit
    (run "hvel circle"
       [
         group "building" building;
         group "distance" distances;
         group "normalize" normalizing;
         group "rounding" rounding;
         group "range of float32" range;
         group "extra" extra;
       ])
