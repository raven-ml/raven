(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Regions: weights are exact fractions that agree with photutils, sum to the
   shape's area, lie in [0, 1], ignore windows, and differentiate in the centre
   and the size. *)

open Windtrap
open Ymir
module Reference = Ymir_test.Grids_reference

let f64 = Nx.float64
let one x = Quantity.v Unit.one x
let counts = Unit.(symbol "electron" / Grid.cell)
let pi = Float.pi

(* A grid whose world is its own pixel coordinates. *)
let plane_at dtype shape = Grid.pixels ~at:Nx.Host.on ~shape dtype Transform.id
let plane shape = plane_at f64 shape
let at (row, col) = Transform.shift (one (Nx.create f64 [| 2 |] [| row; col |]))

let circle_at dtype centre r =
  Region.circle (at centre) ~radius:(one (Nx.scalar dtype r))

let circle centre r = circle_at f64 centre r

let annulus centre inner outer =
  Region.annulus (at centre)
    ~inner:(one (Nx.scalar f64 inner))
    ~outer:(one (Nx.scalar f64 outer))

let total w = Nx.item [] (Nx.sum w)

let image shape seed =
  Nx.init f64 shape (fun i ->
      let i, j = (i.(0), i.(1)) in
      float_of_int (((7919 * i) + (104729 * j) + (13 * i * j) + seed) mod 1009)
      /. 64.)

(* photutils *)

let photutils =
  let shape = Reference.image_shape in
  let obs = Observation.v (plane shape) (Quantity.v counts (image shape 0)) in
  let sum r =
    Nx.item []
      (Quantity.value
         Unit.(symbol "electron")
         (Observation.integrate r obs).value)
  in
  let near sum reference =
    (* Relative to the sum of |data · w|, all positive here. *)
    equal (float_rel ~rel:1e-12 ~abs:0.) reference sum
  in
  group "photutils"
    [
      cases
        "exact circles" ~id:(fun (row, col, r, _) ->
          Printf.sprintf "circle (%g, %g) r=%g" row col r) Reference.pixel_circles
        (fun (row, col, r, s) -> near (sum (circle (row, col) r)) s);
      cases
        "exact annuli" ~id:(fun (row, col, i, o, _) ->
          Printf.sprintf "annulus (%g, %g) %g-%g" row col i o) Reference.pixel_annuli
        (fun (row, col, i, o, s) -> near (sum (annulus (row, col) i o)) s);
    ]

let ellipse_at (row, col) a b angle =
  Region.ellipse (at (row, col))
    ~a:(one (Nx.scalar f64 a))
    ~b:(one (Nx.scalar f64 b))
    ~angle:(Quantity.v Unit.degree (Nx.scalar f64 angle))

(* [polygon_of vs] is the polygon of [(row, column)] vertices [vs] in pixel
   coordinates. *)
let polygon_of vs =
  Region.polygon f64 Transform.id
    (one (Nx.create f64 [| Array.length vs / 2; 2 |] vs))

let shapes =
  let shape = Reference.image_shape in
  let obs = Observation.v (plane shape) (Quantity.v counts (image shape 0)) in
  let sum r =
    Nx.item []
      (Quantity.value
         Unit.(symbol "electron")
         (Observation.integrate r obs).value)
  in
  let near sum reference = equal (float_rel ~rel:1e-12 ~abs:0.) reference sum in
  group "photutils and regions"
    [
      cases
        "exact ellipses" ~id:(fun (row, col, a, b, angle, _) ->
          Printf.sprintf "ellipse (%g, %g) %g×%g at %g" row col a b angle) Reference.pixel_ellipses
        (fun (row, col, a, b, angle, s) ->
          near (sum (ellipse_at (row, col) a b angle)) s);
      cases
        "exact polygons" ~id:(fun (vs, _) -> Printf.sprintf "%d vertices from (%g, %g)"
                                (Array.length vs / 2) vs.(0) vs.(1)) Reference.pixel_polygons
        (fun (vs, s) -> near (sum (polygon_of vs)) s);
    ]

(* Laws *)

let centres = Gen.(pair (float_range 14. 26.) (float_range 14. 26.))

let radii =
  Gen.one_of
    [
      Gen.float_range 1e-6 12.;
      Gen.of_list
        [ 0.5; 1.; Float.sqrt 2. /. 2.; Float.sqrt 0.5; 1e-12; 11.999 ];
    ]

let laws =
  group "Laws"
    [
      prop "weights sum to the disc's area and lie in [0, 1]"
        (* A quarter of the centres sit on a cell's row and a quarter of the
           radii below 1e-3, so each cover misses 100 cases with probability at
           most 0.75^100 = 3e-13. *)
        Gen.(
          let row =
            with_pp (Testable.pp float_exact)
              (map float_of_int (int_range 14 26))
          in
          pair
            (frequency [ (3, centres); (1, pair row (float_range 14. 26.)) ])
            (frequency [ (3, radii); (1, float_range 1e-9 1e-3) ]))
        (fun (c, r) ->
          cover "cell-aligned centre" (fst c = Float.round (fst c));
          cover "tiny" (r < 1e-3);
          let w = Region.weights (circle c r) (plane [| 40; 40 |]) in
          (* Each cell the boundary crosses adds a few roundings of its area,
             one square pixel: 16 ε for the four cells about a tiny disc. *)
          equal (float_rel ~rel:1e-13 ~abs:4e-15) (pi *. r *. r) (total w);
          let a = Nx.to_array w in
          at_least float_exact ~than:0. (Array.fold_left min 1. a);
          at_most float_exact ~than:1. (Array.fold_left max 0. a));
      prop "cell-aligned and corner-aligned centres"
        Gen.(pair (int_range 15 25) (int_range 15 25))
        (fun (i, j) ->
          List.iter
            (fun (c, r) ->
              let w = Region.weights (circle c r) (plane [| 40; 40 |]) in
              equal (float_rel ~rel:1e-13 ~abs:0.) (pi *. r *. r) (total w))
            [
              ((float_of_int i, float_of_int j), 0.5);
              ((float_of_int i +. 0.5, float_of_int j +. 0.5), 0.5);
              ((float_of_int i +. 0.5, float_of_int j +. 0.5), Float.sqrt 0.5);
              ((float_of_int i, float_of_int j), 3.);
            ]);
      prop "an annulus weighs the outer disc's area minus the inner's"
        Gen.(triple centres (float_range 0. 6.) (float_range 0. 6.))
        (fun (c, a, b) ->
          let inner = Float.min a b and outer = Float.max a b in
          let w = Region.weights (annulus c inner outer) (plane [| 40; 40 |]) in
          equal
            (float_rel ~rel:1e-12 ~abs:1e-14)
            (pi *. ((outer *. outer) -. (inner *. inner)))
            (total w));
      test "cells wholly inside weigh exactly 1, wholly outside exactly 0"
        (fun () ->
          let w = Region.weights (circle (20., 20.) 5.) (plane [| 40; 40 |]) in
          equal float_exact 1. (Nx.item [ 20; 20 ] w);
          equal float_exact 1. (Nx.item [ 23; 23 ] w);
          equal float_exact 0. (Nx.item [ 26; 20 ] w);
          equal float_exact 0. (Nx.item [ 0; 0 ] w));
      test "a small disc near a long cell edge weighs its exact fraction"
        (fun () ->
          (* Cells 1 by 1e-8: the disc's radius, 3.7e-9, is below the rounding
             of the squared distance to a corner, and the edges 5.3e-9 away
             pass outside it. *)
          let k = 1.0536e-8 and r = 3.7253595981663415e-09 in
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 40; 40 |] f64
              (Transform.linear
                 (one (Nx.create f64 [| 2; 2 |] [| 1.; 0.; 0.; k |])))
          in
          let disc =
            Region.circle
              (Transform.shift (one (Nx.create f64 [| 2 |] [| 14.; 14. *. k |])))
              ~radius:(one (Nx.scalar f64 r))
          in
          equal (float_rel ~rel:1e-6 ~abs:0.) (pi *. r *. r /. k)
            (Nx.item [ 14; 14 ] (Region.weights disc g)));
      test "a zero radius weighs 0" (fun () ->
          equal float_exact 0.
            (total
               (Region.weights (circle (20.3, 20.1) 0.) (plane [| 40; 40 |]))));
      prop "a window's weights are the base's at the same cells"
        Gen.(
          triple centres radii (pair (int_range (-10) 35) (int_range (-10) 35)))
        (fun (c, r, (i, j)) ->
          let g = plane [| 40; 40 |] in
          let start =
            Nx.create Nx.int64 [| 2 |] [| Int64.of_int i; Int64.of_int j |]
          in
          let w =
            Region.weights (circle c r)
              (Grid.window ~start ~shape:[| 12; 9 |] g)
          in
          let base = Region.weights (circle c r) g in
          cover "beyond the base" (i < 0 || j < 0 || i > 28 || j > 31);
          for a = 0 to 11 do
            for b = 0 to 8 do
              let k = i + a and l = j + b in
              if k >= 0 && l >= 0 && k < 40 && l < 40 then
                equal float_exact (Nx.item [ k; l ] base) (Nx.item [ a; b ] w)
            done
          done);
      test "a linear map's either orientation weighs the same" (fun () ->
          let flip =
            Transform.linear
              (one (Nx.create f64 [| 2; 2 |] [| 0.; 1.; 1.; 0. |]))
          in
          let g = plane [| 40; 40 |]
          and g' = Grid.pixels ~at:Nx.Host.on ~shape:[| 40; 40 |] f64 flip in
          let w = Region.weights (circle (20.2, 17.7) 6.3) g in
          let w' = Region.weights (circle (17.7, 20.2) 6.3) g' in
          equal (array (float 1e-14)) (Nx.to_array w) (Nx.to_array w'));
      test "float32 weights match float64 within float32's rounding" (fun () ->
          let g32 = plane_at Nx.float32 [| 40; 40 |] in
          let w32 =
            Region.weights (circle_at Nx.float32 (20.2, 17.7) 6.3) g32
          in
          let w =
            Region.weights (circle (20.2, 17.7) 6.3) (plane [| 40; 40 |])
          in
          equal
            (array (float 2e-6))
            (Nx.to_array w)
            (Array.map Fun.id (Nx.to_array (Nx.cast f64 w32))));
    ]

(* A star-shaped polygon about [c]: [k] vertices at increasing angles and
   radii in [[1, 9]]. *)
let stars =
  Gen.(
    map
      (fun ((c, k), (phase, radii)) ->
        let k = 3 + (k mod 6) in
        Array.concat
          (List.init k (fun j ->
               let a =
                 phase +. (2. *. Float.pi *. float_of_int j /. float_of_int k)
               in
               (* Shrinking may shorten the list. *)
               let r =
                 match radii with
                 | [] -> 5.
                 | _ -> List.nth radii (j mod List.length radii)
               in
               [| fst c +. (r *. Float.cos a); snd c +. (r *. Float.sin a) |])))
      (pair (pair centres (int_range 0 5))
         (pair (float_range 0. 6.3) (list ~size:(constant 8) (float_range 1. 9.)))))

let polygon_area vs =
  let n = Array.length vs / 2 in
  let acc = ref 0. in
  for j = 0 to n - 1 do
    let k = (j + 1) mod n in
    acc := !acc +. ((vs.(2 * j) *. vs.((2 * k) + 1)) -. (vs.(2 * k) *. vs.((2 * j) + 1)))
  done;
  Float.abs !acc /. 2.

let reverse vs =
  let n = Array.length vs / 2 in
  Array.init (2 * n) (fun i -> vs.((2 * (n - 1 - (i / 2))) + (i mod 2)))

let shape_laws =
  group "Shape laws"
    [
      prop "an ellipse's weights sum to π a b and lie in [0, 1]"
        Gen.(
          pair centres
            (triple (float_range 0.1 10.) (float_range 0.1 10.)
               (float_range (-180.) 180.)))
        (fun (c, (a, b, angle)) ->
          cover "thin" (Float.min a b < 0.5 *. Float.max a b);
          let w = Region.weights (ellipse_at c a b angle) (plane [| 40; 40 |]) in
          (* Axis ratios up to 100, where the rounding stays below 1e-13 of
             the area; a few roundings of a square pixel in each of the up to
             80 cells the boundary crosses. *)
          equal (float_rel ~rel:1e-13 ~abs:1e-13) (pi *. a *. b) (total w);
          let v = Nx.to_array w in
          at_least float_exact ~than:0. (Array.fold_left min 1. v);
          at_most float_exact ~than:1. (Array.fold_left max 0. v));
      prop "an ellipse with equal axes is the circle" Gen.(pair centres (pair radii (float_range (-180.) 180.)))
        (fun (c, (r, angle)) ->
          let g = plane [| 40; 40 |] in
          let r = Float.min r 11. in
          equal (array (float 1e-12))
            (Nx.to_array (Region.weights (circle c r) g))
            (Nx.to_array (Region.weights (ellipse_at c r r angle) g)));
      prop "a polygon's weights sum to its area and lie in [0, 1]" stars
        (fun vs ->
          let w = Region.weights (polygon_of vs) (plane [| 40; 40 |]) in
          equal (float_rel ~rel:1e-13 ~abs:1e-13) (polygon_area vs) (total w);
          let v = Nx.to_array w in
          at_least float_exact ~than:0. (Array.fold_left min 1. v);
          at_most float_exact ~than:1. (Array.fold_left max 0. v));
      prop "either orientation weighs the same" stars (fun vs ->
          let g = plane [| 40; 40 |] in
          equal (array (float 1e-14))
            (Nx.to_array (Region.weights (polygon_of vs) g))
            (Nx.to_array (Region.weights (polygon_of (reverse vs)) g)));
      prop "two halves of a polygon add to it"
        Gen.(pair centres (pair (float_range 1. 9.) (float_range (-1.) 1.)))
        (fun ((r0, c0), (s, t)) ->
          (* A square of side 2s about (r0, c0) cut by a line through its
             centre at slope t. *)
          let a = (r0 -. s, c0 -. s) and b = (r0 -. s, c0 +. s)
          and c = (r0 +. s, c0 +. s) and d = (r0 +. s, c0 -. s) in
          let left = (r0 -. (s *. t), c0 -. s) and right = (r0 +. (s *. t), c0 +. s) in
          let flat ps = Array.concat (List.map (fun (x, y) -> [| x; y |]) ps) in
          let g = plane [| 40; 40 |] in
          let w ps = Nx.to_array (Region.weights (polygon_of (flat ps)) g) in
          let whole = w [ a; b; c; d ] in
          let one_half = w [ a; b; right; left ] and other = w [ left; right; c; d ] in
          equal (array (float 1e-13)) whole (Array.map2 ( +. ) one_half other));
      test "a polygon on cell edges weighs its cells exactly 1, the rest 0"
        (fun () ->
          let w =
            Region.weights
              (polygon_of [| 9.5; 9.5; 9.5; 19.5; 19.5; 19.5; 19.5; 9.5 |])
              (plane [| 40; 40 |])
          in
          equal float_exact 1. (Nx.item [ 10; 10 ] w);
          equal float_exact 1. (Nx.item [ 19; 19 ] w);
          equal float_exact 0. (Nx.item [ 9; 10 ] w);
          equal float_exact 0. (Nx.item [ 20; 15 ] w);
          equal float_exact 100. (total w));
      test "a gnomonic polygon on a TAN cell's corners weighs that cell 1"
        (fun () ->
          let centre =
            Direction.lonlat Frame.icrs
              ~lon:(Quantity.v Unit.degree (Nx.scalar f64 30.))
              ~lat:(Quantity.v Unit.degree (Nx.scalar f64 (-50.)))
          in
          let pixel = 1. /. 3600. in
          let wcs =
            Transform.(
              shift (one (Nx.create f64 [| 2 |] [| 10.; 10. |]))
              >> linear
                   (Quantity.v Unit.degree
                      (Nx.create f64 [| 2; 2 |] [| 0.; pixel; pixel; 0. |]))
              >> inverse (gnomonic centre))
          in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 20; 20 |] f64 wcs in
          let corners = Grid.corners (Grid.window ~start:(Nx.create Nx.int64 [| 2 |] [| 7L; 12L |]) ~shape:[| 1; 1 |] g) in
          let vertices =
            Direction.of_xyz Frame.icrs
              (Nx.reshape [| 4; 3 |] (Direction.xyz corners))
          in
          let w = Region.weights (Region.polygon f64 (Transform.gnomonic centre) vertices) g in
          equal (float 1e-9) 1. (Nx.item [ 7; 12 ] w);
          equal (float 1e-9) 1. (total w));
      test "a batch of polygons weighs each" (fun () ->
          let a = [| 10.; 10.; 10.; 20.; 20.; 20.; 20.; 10. |]
          and b = [| 12.2; 11.; 25.7; 12.1; 18.4; 27.9 |] in
          let b4 = Array.append b [| 18.4; 27.9 |] in
          (* A repeated vertex adds an empty edge. *)
          let batch =
            Region.polygon f64 Transform.id
              (one (Nx.create f64 [| 2; 4; 2 |] (Array.append a b4)))
          in
          let g = plane [| 40; 40 |] in
          let w = Region.weights batch g in
          equal (array (float 1e-14))
            (Nx.to_array (Region.weights (polygon_of a) g))
            (Nx.to_array (Nx.slice [ Nx.I 0 ] w));
          equal (array (float 1e-13))
            (Nx.to_array (Region.weights (polygon_of b) g))
            (Nx.to_array (Nx.slice [ Nx.I 1 ] w)));
      test "integrate covers a polygon's own area" (fun () ->
          let g = plane [| 40; 40 |] in
          let obs = Observation.v g (Quantity.v counts (Nx.ones f64 [| 40; 40 |])) in
          let vs = [| 30.; 30.; 30.; 45.; 45.; 45.; 45.; 30. |] in
          let i = Observation.integrate (polygon_of vs) obs in
          (* A quarter of the square lies on the image: 9.5 × 9.5 of 15 × 15. *)
          equal (float 1e-12) (9.5 *. 9.5 /. 225.) (Nx.item [] i.coverage));
      test "crossing edges raise" (fun () ->
          raises
            (Invalid_argument "Region.weights: the polygon's edges 0 and 2 cross")
            (fun () ->
              Region.weights
                (polygon_of [| 10.; 10.; 20.; 20.; 10.; 20.; 20.; 10. |])
                (plane [| 40; 40 |])));
      test "the area differentiates in a, and in a vertex" (fun () ->
          let g = plane [| 40; 40 |] in
          let area a =
            Nx.sum
              (Region.weights
                 (Region.ellipse (at (20.2, 19.1)) ~a:(one a)
                    ~b:(one (Nx.scalar f64 3.))
                    ~angle:(Quantity.v Unit.degree (Nx.scalar f64 25.)))
                 g)
          in
          equal (float 1e-10) (pi *. 3.)
            (Nx.item [] (Rune.grad' area (Nx.scalar f64 5.)));
          let tri v =
            Nx.sum
              (Region.weights
                 (Region.polygon f64 Transform.id
                    (one
                       (Nx.concatenate ~axis:0
                          [
                            Nx.create f64 [| 2; 2 |] [| 10.2; 11.3; 25.7; 12.1 |];
                            Nx.reshape [| 1; 2 |] v;
                          ])))
                 g)
          in
          (* The area of (p, q, v) moves with v by half of (q - p) rotated. *)
          equal (array (float 1e-10))
            [| (12.1 -. 11.3) /. -2.; (25.7 -. 10.2) /. 2. |]
            (Nx.to_array (Rune.grad' tri (Nx.create f64 [| 2 |] [| 18.4; 27.9 |]))));
    ]

(* Errors *)

(* Narrow floats *)

(* [narrow_agrees dt half (c, r, (angle, shear))] states that a circle at
   [dt] on a rotated and sheared grid weighs as the float64 circle of [r]
   rounded to [dt], within [half], half [dt]'s spacing below 1, and that its
   derivative in the radius is the float64 one within [2 half] relative. *)
let narrow_agrees (type e) (dt : (float, e) Nx.dtype) half
    ((row, col), r, (angle, shear)) =
  let m =
    let c = Float.cos angle and s = Float.sin angle in
    [| c; shear -. s; s; c |]
  in
  let linear dtype =
    Grid.pixels ~at:Nx.Host.on ~shape:[| 40; 40 |] dtype
      (Transform.linear (one (Nx.create f64 [| 2; 2 |] m)))
  in
  let centre = (m.(0) *. row +. m.(1) *. col, m.(2) *. row +. m.(3) *. col) in
  let r_dt = Nx.item [] (Nx.cast f64 (Nx.scalar dt r)) in
  let w dtype r =
    Region.weights (Region.circle (at centre) ~radius:(one r)) (linear dtype)
  in
  let expected = Nx.to_array (w f64 (Nx.scalar f64 r_dt)) in
  let got = Nx.to_array (Nx.cast f64 (w dt (Nx.scalar dt r))) in
  equal (array (float (half +. 1e-5))) expected got;
  let d dtype r =
    Nx.item []
      (Nx.cast f64
         (Rune.grad'
            (fun r ->
              Nx.sum
                (Region.weights
                   (Region.circle (at centre) ~radius:(one r))
                   (linear dtype)))
            r))
  in
  equal
    (float_rel ~rel:(2. *. half) ~abs:1e-5)
    (d f64 (Nx.scalar f64 r_dt))
    (d dt (Nx.scalar dt r))

(* [shapes_agree dt half] states that an annulus, an ellipse and a polygon at
   [dt] on a rotated and sheared grid weigh as at float64 with their sizes
   rounded to [dt], within [half]. *)
let shapes_agree (type e) (dt : (float, e) Nx.dtype) half =
  let m = [| 0.76; 0.2 -. 0.64; 0.64; 0.76 |] in
  let linear dtype =
    Grid.pixels ~at:Nx.Host.on ~shape:[| 40; 40 |] dtype
      (Transform.linear (one (Nx.create f64 [| 2; 2 |] m)))
  in
  let place (row, col) =
    at ((m.(0) *. row) +. (m.(1) *. col), (m.(2) *. row) +. (m.(3) *. col))
  in
  let rounded x = Nx.item [] (Nx.cast f64 (Nx.scalar dt x)) in
  let agree name w64 w =
    equal ~msg:name
      (array (float (half +. 1e-5)))
      (Nx.to_array w64)
      (Nx.to_array (Nx.cast f64 w))
  in
  let annulus dtype inner outer =
    Region.annulus (place (20.2, 17.7))
      ~inner:(one (Nx.scalar dtype inner))
      ~outer:(one (Nx.scalar dtype outer))
  in
  agree "annulus"
    (Region.weights (annulus f64 (rounded 3.3) (rounded 7.1)) (linear f64))
    (Region.weights (annulus dt 3.3 7.1) (linear dt));
  let ellipse dtype a b angle =
    Region.ellipse (place (19.6, 21.3))
      ~a:(one (Nx.scalar dtype a))
      ~b:(one (Nx.scalar dtype b))
      ~angle:(Quantity.v Unit.degree (Nx.scalar dtype angle))
  in
  agree "ellipse"
    (Region.weights
       (ellipse f64 (rounded 8.2) (rounded 3.1) (rounded 30.))
       (linear f64))
    (Region.weights (ellipse dt 8.2 3.1 30.) (linear dt));
  let polygon dtype =
    let vs = [| 12.; 15.; 26.5; 13.; 24.; 27.; 16.; 23.5 |] in
    let world = Array.make 8 0. in
    for j = 0 to 3 do
      let row = vs.(2 * j) and col = vs.((2 * j) + 1) in
      world.(2 * j) <- (m.(0) *. row) +. (m.(1) *. col);
      world.((2 * j) + 1) <- (m.(2) *. row) +. (m.(3) *. col)
    done;
    Region.polygon dtype Transform.id (one (Nx.create f64 [| 4; 2 |] world))
  in
  agree "polygon"
    (Region.weights (polygon f64) (linear f64))
    (Region.weights (polygon dt) (linear dt))

let narrow =
  group "Narrow floats"
    [
      test "each shape at a narrow float weighs as at float64" (fun () ->
          shapes_agree Nx.float16 0x1p-12;
          shapes_agree Nx.bfloat16 0x1p-9;
          shapes_agree Nx.float8_e4m3fn 0x1p-5;
          shapes_agree Nx.float8_e5m2 0x1p-4);
      prop "a narrow float weighs at float32, rounded once"
        ~examples:
          [
            (* The corner at row 12.5, column 18.5 lies 4e-7 inside the circle,
               within float32's rounding of it. *)
            ( 0,
              ( (14., 14.),
                4.393039517993924,
                (0.0782641452147077, 0.3052783566061823) ) );
          ]
        Gen.(
          pair (int_range 0 3)
            (triple centres (float_range 0.5 12.)
               (pair (float_range (-3.2) 3.2) (float_range (-0.5) 0.5))))
        (fun (k, x) ->
          (* Half the spacing of weights in [0.5, 1): 2^-(m + 2) for m
             mantissa bits. *)
          match k with
          | 0 ->
              cover "float16" true;
              narrow_agrees Nx.float16 0x1p-12 x
          | 1 ->
              cover "bfloat16" true;
              narrow_agrees Nx.bfloat16 0x1p-9 x
          | 2 ->
              cover "float8 e4m3" true;
              narrow_agrees Nx.float8_e4m3fn 0x1p-5 x
          | _ ->
              cover "float8 e5m2" true;
              narrow_agrees Nx.float8_e5m2 0x1p-4 x);
      test "float16 offsets past its range weigh 0, not NaN" (fun () ->
          (* 70000 cells is past float16's 65504. *)
          let f16 = Nx.float16 in
          let g = plane_at f16 [| 4; 4 |] in
          let area r =
            Nx.sum
              (Region.weights
                 (Region.circle (at (70000., 0.)) ~radius:(one r))
                 g)
          in
          equal float_exact 0.
            (Nx.item [] (Nx.cast f64 (area (Nx.scalar f16 3.))));
          equal float_exact 0.
            (Nx.item [] (Nx.cast f64 (Rune.grad' area (Nx.scalar f16 3.)))));
    ]

let errors =
  group "Errors"
    [
      test "a negative radius raises" (fun () ->
          raises
            (Invalid_argument "Region.weights: the radius is -1, not a size")
            (fun () ->
              Region.weights (circle (20., 20.) (-1.)) (plane [| 40; 40 |])));
      test "a batch names the radius's index" (fun () ->
          let r =
            Region.circle
              (at (20., 20.))
              ~radius:(one (Nx.create f64 [| 3 |] [| 1.; 2.; -3. |]))
          in
          raises
            (Invalid_argument
               "Region.weights: the radius at [2] is -3, not a size") (fun () ->
              Region.weights r (plane [| 40; 40 |])));
      test "a NaN radius raises" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"the radius is nan")
            (fun () ->
              Region.weights (circle (20., 20.) Float.nan) (plane [| 40; 40 |])));
      test "an inner radius above the outer raises" (fun () ->
          raises
            (Invalid_argument
               "Region.weights: the inner radius is above the outer one")
            (fun () ->
              Region.weights (annulus (20., 20.) 3. 2.) (plane [| 40; 40 |])));
      test "a transform that folds the grid raises, at every float" (fun () ->
          (* A rank-one map sends every cell to a segment. *)
          let fold dtype =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 4; 4 |] dtype
              (Transform.linear
                 (one (Nx.create f64 [| 2; 2 |] [| 1.; 1.; 1.; 1. |])))
          in
          let raises_fold f =
            raises_match
              (Exn.invalid_arg ~sub:"the transforms fold the grid")
              f
          in
          raises_fold (fun () ->
              Region.weights (circle (2., 2.) 1.) (fold f64));
          raises_fold (fun () ->
              Region.weights
                (circle_at Nx.float8_e4m3fn (2., 2.) 1.)
                (fold Nx.float8_e4m3fn)));
    ]

(* Derivatives *)

let derivatives =
  let g = plane [| 40; 40 |] in
  let area r c =
    total (Region.weights (Region.circle (at c) ~radius:(one r)) g)
  in
  group "Derivatives"
    [
      prop "the area's derivative in the radius is the circumference"
        (Gen.pair centres (Gen.float_range 0.05 11.))
        (fun (c, r) ->
          let d =
            Rune.grad'
              (fun r ->
                Nx.sum (Region.weights (Region.circle (at c) ~radius:(one r)) g))
              (Nx.scalar f64 r)
          in
          ignore area;
          equal (float_rel ~rel:1e-10 ~abs:1e-12) (2. *. pi *. r) (Nx.item [] d));
      prop "the gradient in the centre matches central differences"
        (Gen.pair centres (Gen.float_range 0.05 10.))
        (fun ((row, col), r) ->
          let image = image [| 40; 40 |] 0 in
          let f c =
            let w =
              Region.weights
                (Region.circle
                   (Transform.shift (one c))
                   ~radius:(one (Nx.scalar f64 r)))
                g
            in
            Nx.sum (Nx.mul w image)
          in
          let at p = Nx.item [] (f (Nx.create f64 [| 2 |] p)) in
          (* Central differences at step e and e/2, combined by Richardson's
             extrapolation; the change of that estimate when e halves bounds
             its error. Near a cell edge the circle nearly touches, the sum's
             higher derivatives grow as (r - d)^(-3/2), and the differences
             do not converge at any step a float64 sum resolves: such a centre
             holds no reference. *)
          let central i =
            let d e =
              let up = [| row; col |] and down = [| row; col |] in
              up.(i) <- up.(i) +. e;
              down.(i) <- down.(i) -. e;
              (at up -. at down) /. (2. *. e)
            in
            let richardson e = ((4. *. d (e /. 2.)) -. d e) /. 3. in
            let fine = richardson 5e-7 in
            (fine, Float.abs (fine -. richardson 1e-6))
          in
          let fd = Array.init 2 central in
          (* A reference holds when its error is a tenth of the tolerance. *)
          Array.iter
            (fun (fd, error) ->
              assume (error <= 0.1 *. (1e-6 +. (1e-6 *. Float.abs fd))))
            fd;
          let d =
            Nx.to_array (Rune.grad' f (Nx.create f64 [| 2 |] [| row; col |]))
          in
          equal (array (float_rel ~rel:1e-6 ~abs:1e-6)) (Array.map fst fd) d);
      test "a zero radius has zero gradient" (fun () ->
          let d =
            Rune.grad'
              (fun r ->
                Nx.sum
                  (Region.weights
                     (Region.circle (at (20.3, 20.1)) ~radius:(one r))
                     g))
              (Nx.scalar f64 0.)
          in
          equal float_exact 0. (Nx.item [] d));
      test "a sliver whose area rounds to 0 keeps its arc in the derivative"
        (fun () ->
          (* The circle about (15, 20.3) of radius 3.5 + 4.7e-12 crosses the
             edge at row 18.5 over a chord of 1.1e-5: the area beyond, in cell
             (19, 20), is 5e-17 and rounds to 0, but its derivative in the
             radius is the arc's length, 2 r asin (w / r) for the chord's half
             w. Its terms' derivatives grow as 1 / w, 2e5, and cancel to it, so
             rounding leaves it within 1e-4. *)
          let r = 3.5 +. 4.687612152969837e-12 in
          let d =
            Rune.grad'
              (fun r ->
                Nx.get [ 19; 20 ]
                  (Region.weights
                     (Region.circle (at (15., 20.3)) ~radius:(one r))
                     g))
              (Nx.scalar f64 r)
          in
          let w = Float.sqrt ((r -. 3.5) *. (r +. 3.5)) in
          equal
            (float_rel ~rel:1e-4 ~abs:0.)
            (2. *. r *. Float.asin (w /. r))
            (Nx.item [] d));
      cases "a circle through cell corners has the circumference as derivative"
        ~id:(fun (name, _, _, _) -> name)
        [
          (* Cell corners lie at half-integers. About a corner, those at offsets
             (±3, ±4), (±4, ±3), (±5, 0) and (0, ±5) are on the circle of radius
             5, and twelve at offsets from (5, 12) to (13, 0) on that of radius
             13. *)
          ("radius 5 at float64", `F64, (20.5, 20.5), 5.);
          ("radius 13 at float64", `F64, (20.5, 20.5), 13.);
          ("radius 5 at float32", `F32, (20.5, 20.5), 5.);
          (* The eight corners at offsets (±1.5, ±4.5) and (±4.5, ±1.5) from a
             cell's centre are within float32's rounding of the circle of radius
             √22.5 rounded to float32. *)
          ("radius √22.5 at float32", `F32, (20., 20.), Float.sqrt 22.5);
        ]
        (fun (_, dtype, c, r) ->
          let d (type e) (dt : (float, e) Nx.dtype) =
            let g = plane_at dt [| 40; 40 |] in
            let r = Nx.scalar dt r in
            Nx.item []
              (Nx.cast f64
                 (Rune.grad'
                    (fun r ->
                      Nx.sum
                        (Region.weights
                           (Region.circle (at c) ~radius:(one r))
                           g))
                    r))
          in
          match dtype with
          | `F64 ->
              equal (float_rel ~rel:1e-10 ~abs:0.) (2. *. pi *. r) (d f64)
          | `F32 ->
              (* About forty cells each round some twenty terms of the cell's
                 size, at float32's 6e-8: within 1e-5 of the 30. *)
              let r = Nx.item [] (Nx.cast f64 (Nx.scalar Nx.float32 r)) in
              equal (float_rel ~rel:1e-5 ~abs:0.) (2. *. pi *. r) (d Nx.float32));
      cases "a circle through a cell corner has no derivative in its centre"
        ~id:fst
        [
          (* The disc about (20.3, 20.1) of radius 5 passes through the corner
             at offset (-4.8, 1.4) within rounding; inside the grid, its area
             does not change as it moves. Forty cells each round some twenty
             terms of the cell's size: within 1e-12 at float64 and 5e-5 at
             float32. *)
          ("float64", `F64);
          ("float32", `F32);
        ]
        (fun (_, dtype) ->
          let d (type e) (dt : (float, e) Nx.dtype) =
            let g = plane_at dt [| 40; 40 |] in
            Nx.to_array
              (Rune.grad'
                 (fun c ->
                   Nx.cast f64
                     (Nx.sum
                        (Region.weights
                           (Region.circle
                              (Transform.shift (one c))
                              ~radius:(one (Nx.scalar dt 5.)))
                           g)))
                 (Nx.create f64 [| 2 |] [| 20.3; 20.1 |]))
          in
          match dtype with
          | `F64 -> equal (array (float 1e-12)) [| 0.; 0. |] (d f64)
          | `F32 -> equal (array (float 5e-5)) [| 0.; 0. |] (d Nx.float32));
      prop "a circle tangent to a cell edge has a finite, exact derivative"
        Gen.(
          pair (int_range 15 25)
            (one_of [ constant 0.; float_range (-1e-9) 1e-9 ]))
        (fun (i, eps) ->
          (* The circle about (i, 20.3) of radius 3.5 + eps touches the edge at
             row i + 3.5. *)
          cover "exactly tangent" (eps = 0.);
          let d =
            Rune.grad'
              (fun r ->
                Nx.sum
                  (Region.weights
                     (Region.circle (at (float_of_int i, 20.3)) ~radius:(one r))
                     g))
              (Nx.scalar f64 (3.5 +. eps))
          in
          equal
            (float_rel ~rel:1e-6 ~abs:0.)
            (2. *. pi *. (3.5 +. eps))
            (Nx.item [] d));
    ]

(* One axis *)

let line n = Grid.pixels ~at:Nx.Host.on ~shape:[| n |] f64 Transform.id
let at1 c = Transform.shift (one (Nx.create f64 [| 1 |] [| c |]))
let interval c r = Region.circle (at1 c) ~radius:(one (Nx.scalar f64 r))

let one_axis =
  group "One axis"
    [
      test "a cell weighs its length inside the interval over its own" (fun () ->
          (* [4.3 - 1.5, 4.3 + 1.5] = [2.8, 5.8] over cells [i - 0.5, i + 0.5]. *)
          equal
            (array (float 1e-15))
            [| 0.; 0.; 0.; 0.7; 1.; 1.; 0.3; 0. |]
            (Nx.to_array (Region.weights (interval 4.3 1.5) (line 8))));
      prop "the weights of the cells add to the interval's length"
        Gen.(pair (float_range 3. 17.) (float_range 0. 2.5))
        (fun (c, r) ->
          cover "within one cell" (Float.round (c -. r) = Float.round (c +. r));
          cover "across cells" (Float.round (c -. r) < Float.round (c +. r) -. 1.);
          equal (float 1e-12) (2. *. r) (total (Region.weights (interval c r) (line 20))));
      test "an annulus weighs the two intervals between its radii" (fun () ->
          let r =
            Region.annulus (at1 4.) ~inner:(one (Nx.scalar f64 1.))
              ~outer:(one (Nx.scalar f64 2.5))
          in
          equal
            (array (float 1e-15))
            [| 0.; 0.; 1.; 0.5; 0.; 0.5; 1.; 0.; 0. |]
            (Nx.to_array (Region.weights r (line 9))));
      test "a cell with a NaN corner weighs NaN" (fun () ->
          let t = Transform.shift (one (Nx.create f64 [| 1 |] [| Float.nan |])) in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 3 |] f64 t in
          equal (array float_exact) [| Float.nan; Float.nan; Float.nan |]
            (Nx.to_array (Region.weights (interval 0. 1.) g)));
      test "an ellipse on one axis raises" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"needs a plane of two components")
            (fun () ->
              Region.weights
                (Region.ellipse (at1 4.) ~a:(one (Nx.scalar f64 1.))
                   ~b:(one (Nx.scalar f64 1.))
                   ~angle:(Quantity.v Unit.degree (Nx.scalar f64 0.)))
                (line 8)));
      test "a grid of three axes is weighed one side at a time" (fun () ->
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 3; 4 |] f64 Transform.id in
          raises_match (Exn.invalid_arg ~sub:"a grid of 3 axes is weighed one side at a time")
            (fun () ->
              Region.weights
                (Region.circle (Transform.shift (one (Nx.create f64 [| 3 |] [| 1.; 1.; 1. |])))
                   ~radius:(one (Nx.scalar f64 1.)))
                g));
    ]

let () =
  exit
    (run "Region"
       [ photutils; shapes; laws; shape_laws; narrow; errors; derivatives; one_axis ])
