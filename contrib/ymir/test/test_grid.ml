(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Pixel grids: centres and corners where the convention puts them, windows that
   keep their base's cells bit for bit, measures that are each cell's solid
   angle or area, and windows placed around points. *)

open Windtrap
open Ymir
open Ymir_test.Frames

let f64 = Nx.float64

(* [others first n] is the components below [n] that [first] does not list. *)
let others first n =
  Array.of_list (List.filter (fun k -> not (Array.mem k first)) (List.init n Fun.id))
let tensor shape xs = Nx.create f64 shape xs
let one x = Quantity.v Unit.one x
let deg x = Quantity.v Unit.degree x

let starts xs =
  Nx.create Nx.int64 [| Array.length xs / 2; 2 |] (Array.map Int64.of_int xs)

let start i j = Nx.create Nx.int64 [| 2 |] [| Int64.of_int i; Int64.of_int j |]
let plane shape = Grid.pixels ~at:Nx.Host.on ~shape f64 Transform.id
let values u q = Nx.to_array (Quantity.value u q)

(* A TAN image whose pixels are [scale] degrees on a side, axes along north and
   west, CRVAL [(lon, lat)] at pixel [crpix]. *)
let tan ?(crpix = [| 0.; 0. |]) ~scale (lon, lat) =
  let cd = deg (tensor [| 2; 2 |] [| -.scale; 0.; 0.; scale |]) in
  Transform.(
    axes [| 1; 0 |] ~origin:1
    >> shift (one (tensor [| 2 |] (Array.map (fun x -> x +. 1.) crpix)))
    >> linear cd
    >> celestial Tan Frame.icrs ~pv:(Nx.zeros f64 [| 0 |])
         ~native:(deg (tensor [| 2 |] [| 0.; 90. |]))
         ~crval:(deg (tensor [| 2 |] [| lon; lat |]))
         ~lonpole:(deg (scalar 180.))
         ~latpole:(deg (scalar 90.)))

(* The solid angle of the tangent-plane rectangle [x1, x2] × [y1, y2] in
   radians, [∫∫ dx dy / (1 + x² + y²)^(3/2)], by three-point Gauss–Legendre on
   each axis. Its error is of order the side to the sixth power, and it adds
   positive terms, so it keeps 1e-15 relative far from the tangent point, where
   the closed form's four arctangents cancel to 1e-8. *)
let rectangle x1 x2 y1 y2 =
  let r = Float.sqrt 0.6 in
  let nodes = [ (-.r, 5. /. 9.); (0., 8. /. 9.); (r, 5. /. 9.) ] in
  let hx = (x2 -. x1) /. 2. and hy = (y2 -. y1) /. 2. in
  let cx = (x1 +. x2) /. 2. and cy = (y1 +. y2) /. 2. in
  let density x y =
    let q = 1. +. (x *. x) +. (y *. y) in
    1. /. (q *. Float.sqrt q)
  in
  let sum =
    List.fold_left
      (fun acc (u, wu) ->
        List.fold_left
          (fun acc (v, wv) ->
            acc +. (wu *. wv *. density (cx +. (hx *. u)) (cy +. (hy *. v))))
          acc nodes)
      0. nodes
  in
  sum *. hx *. hy

let cells =
  group "Cells"
    [
      test "centres are the cells' indices" (fun () ->
          let g = plane [| 2; 3 |] in
          equal (array float_exact)
            [| 0.; 0.; 0.; 1.; 0.; 2.; 1.; 0.; 1.; 1.; 1.; 2. |]
            (values Unit.one (Grid.centres g)));
      test "corners are half a cell away, counter-clockwise" (fun () ->
          let g =
            Grid.window ~start:(start 4 7) ~shape:[| 1; 1 |]
              (plane [| 10; 10 |])
          in
          equal (array float_exact)
            [| 3.5; 6.5; 4.5; 6.5; 4.5; 7.5; 3.5; 7.5 |]
            (values Unit.one (Grid.corners g)));
      test "shapes" (fun () ->
          let g =
            Grid.window
              ~start:(starts [| 0; 0; 3; 4; 5; 6 |])
              ~shape:[| 4; 2 |]
              (plane [| 10; 10 |])
          in
          equal (array int) [| 4; 2 |] (Grid.shape g);
          equal (array int) [| 3; 4; 2; 2 |]
            (Nx.shape (Quantity.value Unit.one (Grid.centres g)));
          equal (array int) [| 3; 4; 2; 4; 2 |]
            (Nx.shape (Quantity.value Unit.one (Grid.corners g)));
          equal (array int) [| 3; 4; 2 |]
            (Nx.shape (Quantity.value Unit.one (Grid.measure g))));
      test "pixels refuses a shape of no axis" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Grid.pixels") (fun () ->
              Grid.pixels ~at:Nx.Host.on ~shape:[||] f64 Transform.id));
      prop "a window's centres are its base's at the same cells, bit for bit"
        Gen.(pair (int_range (-20) 120) (int_range (-20) 120))
        (fun (i, j) ->
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 100; 100 |] f64
              (tan ~crpix:[| 50.; 50. |] ~scale:1e-3 (30., -20.))
          in
          let w = Grid.window ~start:(start i j) ~shape:[| 3; 4 |] g in
          let big =
            Grid.window ~start:(start (-20) (-20)) ~shape:[| 150; 150 |] g
          in
          let x = Direction.xyz (Grid.centres w)
          and y = Direction.xyz (Grid.centres big) in
          cover "beyond the base" (i < 0 || j < 0 || i > 96 || j > 95);
          let expected =
            Nx.slice [ Nx.R (i + 20, i + 23); Nx.R (j + 20, j + 24) ] y
          in
          equal (array float_exact) (Nx.to_array expected) (Nx.to_array x));
    ]

(* A sky measure is within about 1e-9 of a 0.031″ TAN pixel's solid angle. The
   error comes from the corners' rounding, the same angle at any pixel size, so
   a larger pixel's relative error is smaller and 1e-9 bounds both sizes drawn.
   The small pixel tests the precision, the large one the formula. *)
let measure_rel = 1e-9

let measures =
  group "Measures"
    [
      prop "a TAN pixel's measure is its solid angle"
        (Gen.with_pp
           (fun ppf (i, j, scale) ->
             Format.fprintf ppf "row %d, column %d, %g°" i j scale)
           Gen.(
             triple (int_range (-3000) 3000) (int_range (-3000) 3000)
               (of_list [ 0.031 /. 3600.; 0.5 ])))
        (fun (i, j, scale) ->
          let i, j = if scale > 0.1 then (i / 30, j / 30) else (i, j) in
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 1; 1 |] f64 (tan ~scale (110.8, -73.4))
          in
          let g = Grid.window ~start:(start i j) ~shape:[| 1; 1 |] g in
          let s = scale *. Float.pi /. 180. in
          (* Column j runs west, -x; row i north, +y. *)
          let x1 = -.(float_of_int j +. 0.5) *. s
          and x2 = -.(float_of_int j -. 0.5) *. s in
          let y1 = (float_of_int i -. 0.5) *. s
          and y2 = (float_of_int i +. 0.5) *. s in
          equal
            (float_rel ~rel:measure_rel ~abs:0.)
            (rectangle x1 x2 y1 y2)
            (values Unit.steradian (Grid.measure g)).(0));
      test "a TAN image's measures differ from the reference pixel's by cos³θ"
        (fun () ->
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 1; 1 |] f64 (tan ~scale:(1. /. 60.) (0., 0.))
          in
          let at i =
            (values Unit.steradian
               (Grid.measure
                  (Grid.window ~start:(start i 0) ~shape:[| 1; 1 |] g))).(0)
          in
          (* One degree north: cos³ of 1° is 1 - 4.6e-4. *)
          equal (float 1e-6)
            (Float.pow (Float.cos (Float.pi /. 180.)) 3.)
            (at 60 /. at 0));
      test "a plane grid's measure is the matrix's determinant" (fun () ->
          let t =
            Transform.(linear (deg (tensor [| 2; 2 |] [| 2.; 0.5; -1.; 3. |])))
          in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 2 |] f64 t in
          equal
            (array (float 1e-14))
            [| 6.5; 6.5; 6.5; 6.5 |]
            (values Unit.(degree ** 2) (Grid.measure g)));
      test "a float32 grid's geometry is its float64 grid's" (fun () ->
          (* CRPIX from a NIRCam header, 2e-4 pixel from its nearest float32. *)
          let t =
            tan
              ~crpix:[| 5098.44382803652; 2372.7753424908956 |]
              ~scale:8.67445987394292e-06
              (110.75544256521349, -73.46776600616062)
          in
          let g64 = Grid.pixels ~at:Nx.Host.on ~shape:[| 3; 4 |] f64 t
          and g32 = Grid.pixels ~at:Nx.Host.on ~shape:[| 3; 4 |] Nx.float32 t in
          let xyz g = Nx.to_array (Direction.xyz (Grid.centres g)) in
          equal (array float_exact) (xyz g64) (xyz g32);
          equal (array float_exact)
            (Nx.to_array
               (Nx.cast Nx.float32
                  (Quantity.value Unit.steradian (Grid.measure g64))))
            (Nx.to_array (Quantity.value Unit.steradian (Grid.measure g32))));
      test "a float32 grid's measures are float32" (fun () ->
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 2 |] Nx.float32 Transform.id in
          equal int 4
            (Array.length
               (Nx.to_array (Quantity.value Unit.one (Grid.measure g)))));
    ]

let around =
  group "around"
    [
      test "an odd window is centred on the cell holding the point" (fun () ->
          let g = plane [| 100; 100 |] in
          let w =
            Grid.around
              (one (tensor [| 2 |] [| 40.4; 60.6 |]))
              ~shape:[| 5; 5 |] g
          in
          let (Grid.Pixels { start; _ }) = Grid.kind w in
          equal (array int64) [| 38L; 59L |] (Nx.to_array start));
      test "an even window puts its extra cell on the high side" (fun () ->
          let g = plane [| 100; 100 |] in
          let w =
            Grid.around
              (one (tensor [| 2 |] [| 40.4; 60.6 |]))
              ~shape:[| 4; 4 |] g
          in
          let (Grid.Pixels { start; _ }) = Grid.kind w in
          equal (array int64) [| 39L; 60L |] (Nx.to_array start));
      test "starts clamp to [-shape, base], and NaN goes beyond the base"
        (fun () ->
          let g = plane [| 100; 80 |] in
          let x =
            one (tensor [| 3; 2 |] [| -1e30; 1e30; 1e300; -5.; Float.nan; 3. |])
          in
          let (Grid.Pixels { start; _ }) =
            Grid.kind (Grid.around x ~shape:[| 5; 6 |] g)
          in
          equal (array int64)
            [| -5L; 80L; 100L; -6L; 100L; 80L |]
            (Nx.to_array start));
      test "a direction outside TAN's domain gets a window beyond the base"
        (fun () ->
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 100; 100 |] f64
              (tan ~crpix:[| 50.; 50. |] ~scale:1e-3 (0., 0.))
          in
          let x =
            Direction.lonlat Frame.icrs
              ~lon:(deg (tensor [| 2 |] [| 0.01; 180. |]))
              ~lat:(deg (tensor [| 2 |] [| 0.; 0. |]))
          in
          let (Grid.Pixels { start; _ }) =
            Grid.kind (Grid.around x ~shape:[| 4; 4 |] g)
          in
          equal (array int64) [| 49L; 39L; 100L; 100L |] (Nx.to_array start));
      test "a direction's window holds its cell" (fun () ->
          let g =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 100; 100 |] f64
              (tan ~crpix:[| 50.; 50. |] ~scale:1e-3 (30., -20.))
          in
          let x =
            Grid.centres (Grid.window ~start:(start 17 81) ~shape:[| 1; 1 |] g)
          in
          let x =
            Nx.Ptree.map (Nx.Ptree.v Direction.walk)
              (fun _ v -> Nx.reshape [| 3 |] v)
              x
          in
          let (Grid.Pixels { start; _ }) =
            Grid.kind (Grid.around x ~shape:[| 7; 7 |] g)
          in
          equal (array int64) [| 14L; 78L |] (Nx.to_array start));
    ]

(* Worlds and agreement *)

let worlds =
  let g () = Grid.pixels ~at:Nx.Host.on ~shape:[| 6; 5 |] f64 (tan ~scale:0.01 (30., 20.)) in
  let to_galactic = Transform.rotation Frame.icrs Frame.galactic in
  group "Worlds"
    [
      test "map_world moves the centres and keeps the measures" (fun () ->
          let g = g () in
          let m = Grid.map_world to_galactic g in
          equal (array float_exact)
            (Nx.to_array
               (Direction.xyz
                  (Direction.rotate Frame.galactic (Grid.centres g))))
            (Nx.to_array (Direction.xyz (Grid.centres m)));
          equal (array float_exact)
            (values Unit.steradian (Grid.measure g))
            (values Unit.steradian (Grid.measure m)));
      test "a grid in a plane keeps its sky measures" (fun () ->
          let g = g () in
          let c =
            Direction.lonlat Frame.icrs ~lon:(deg (scalar 30.))
              ~lat:(deg (scalar 20.))
          in
          let m = Grid.map_world (Transform.about c) g in
          equal (array float_exact)
            (values Unit.steradian (Grid.measure g))
            (values Unit.steradian (Grid.measure m)));
      test "a grid agrees with itself, and NaN with NaN" (fun () ->
          equal (array bool) [| true |]
            (Nx.to_array (Nx.reshape [| 1 |] (Grid.agree (g ()) (g ()))));
          let nan = Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 2 |] f64
              (Transform.shift (one (tensor [| 2 |] [| Float.nan; 1. |]))) in
          equal (array bool) [| true |]
            (Nx.to_array (Nx.reshape [| 1 |] (Grid.agree nan nan))));
      test "a different number or static datum does not agree" (fun () ->
          let other =
            Grid.pixels ~at:Nx.Host.on ~shape:[| 6; 5 |] f64 (tan ~scale:0.0100001 (30., 20.))
          in
          equal bool false (Nx.item [] (Grid.agree (g ()) other));
          equal bool false
            (Nx.item []
               (Grid.agree (g ())
                  (Grid.pixels ~at:Nx.Host.on ~shape:[| 6; 4 |] f64 (tan ~scale:0.01 (30., 20.)))));
          equal bool false
            (Nx.item []
               (Grid.agree (g ())
                  (Grid.map_world (Transform.rotation Frame.icrs Frame.icrs) (g ()))));
          equal bool false
            (Nx.item []
               (Grid.agree
                  (Grid.window ~start:(start 1 1) ~shape:[| 2; 2 |] (g ()))
                  (Grid.window ~start:(start 1 2) ~shape:[| 2; 2 |] (g ())))));
      test "batched windows agree element by element" (fun () ->
          let a = Grid.window ~start:(starts [| 0; 0; 1; 1; 2; 2 |]) ~shape:[| 2; 2 |] (g ())
          and b = Grid.window ~start:(starts [| 0; 0; 1; 2; 2; 2 |]) ~shape:[| 2; 2 |] (g ()) in
          equal (array bool) [| true; false; true |]
            (Nx.to_array (Grid.agree a b)));
    ]

let structure =
  group "Structure"
    [
      test "a grid's visits" (fun () ->
          let g =
            Grid.window ~start:(start 1 2) ~shape:[| 3; 3 |]
              (plane [| 10; 10 |])
          in
          expect
            (String.concat "\n"
               (List.map
                  (Format.asprintf "%a" Nx.Ptree.pp_visit)
                  (Nx.Ptree.visits (Nx.Ptree.v Grid.walk) g)))
          @@ __POS_OF__
               {|
            the root: case "pixels"
            base: int 2
            base: int 10
            base: int 10
            shape: int 2
            shape: int 3
            shape: int 3
            the root: case "float64"
            measured: int 0
            start: a leaf
            transform: int 0
            |});
    ]

(* N axes and products *)

(* [indices shape] is each cell's index, row-major, as floats. *)
let indices shape =
  let n = Array.length shape in
  let count = Array.fold_left ( * ) 1 shape in
  Array.concat
    (List.init count (fun c ->
         let rest = ref c in
         let idx = Array.make n 0. in
         for k = n - 1 downto 0 do
           idx.(k) <- float_of_int (!rest mod shape.(k));
           rest := !rest / shape.(k)
         done;
         idx))

let gray k = k lxor (k lsr 1)

(* A spectral axis: CRVAL + CDELT · (p + 1 - CRPIX), in metres. *)
let spectral ?(cdelt = 1.25e-10) () =
  let m x = Quantity.v Unit.metre (tensor [| 1 |] [| x |]) in
  Transform.(
    axes [| 0 |] ~origin:1
    >> shift (one (tensor [| 1 |] [| 1. |]))
    >> scale (m cdelt)
    >> inverse (shift (m 4.75e-7)))

let n_axes =
  group "N axes"
    [
      prop "centres are the cells' indices and corners lie half a cell away in Gray-code order"
        Gen.(pair (int_range 1 4) (int_range 1 3))
        (fun (n, size) ->
          cover "one axis" (n = 1);
          cover "three axes" (n = 3);
          cover "four axes" (n = 4);
          let shape = Array.init n (fun k -> size + (k mod 2)) in
          let g = Grid.pixels ~at:Nx.Host.on ~shape f64 Transform.id in
          let centres = indices shape in
          equal (array float_exact) centres (values Unit.one (Grid.centres g));
          let corners =
            Array.concat
              (List.init (Array.fold_left ( * ) 1 shape) (fun c ->
                   Array.concat
                     (List.init (1 lsl n) (fun k ->
                          Array.init n (fun a ->
                              let o = if (gray k lsr a) land 1 = 1 then 0.5 else -0.5 in
                              centres.((c * n) + a) +. o)))))
          in
          equal (array float_exact) corners (values Unit.one (Grid.corners g)));
      prop "a window's centres on three axes are its base's at the same cells, bit for bit"
        Gen.(triple (int_range (-3) 8) (int_range (-3) 8) (int_range (-3) 8))
        (fun (i, j, k) ->
          cover "beyond the base" (i < 0 || j < 0 || k < 0 || i > 3 || j > 4 || k > 5);
          let t = Transform.(split [| 1; 2 |] >> both (tan ~crpix:[| 3.; 2. |] ~scale:1e-3 (30., -20.)) (spectral ())) in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 6; 7; 8 |] f64 t in
          let start = Nx.create Nx.int64 [| 3 |] (Array.map Int64.of_int [| i; j; k |]) in
          let w = Grid.window ~start ~shape:[| 2; 2; 3 |] g in
          let big = Grid.window ~start:(Nx.create Nx.int64 [| 3 |] [| -3L; -3L; -3L |]) ~shape:[| 14; 14; 14 |] g in
          let d, l = Grid.centres w and d', l' = Grid.centres big in
          let block x = Nx.slice [ Nx.R (i + 3, i + 5); Nx.R (j + 3, j + 5); Nx.R (k + 3, k + 6) ] x in
          equal (array float_exact) (Nx.to_array (block (Direction.xyz d'))) (Nx.to_array (Direction.xyz d));
          equal (array float_exact)
            (Nx.to_array (block (Quantity.value Unit.metre l')))
            (Nx.to_array (Quantity.value Unit.metre l)));
      test "a cell of one axis measures the length between its corners" (fun () ->
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 3 |] f64 (spectral ~cdelt:(-2.5e-10) ()) in
          equal
            (array (float_rel ~rel:1e-9 ~abs:0.))
            [| 2.5e-10; 2.5e-10; 2.5e-10 |]
            (values Unit.metre (Grid.measure g)));
      prop "a product cell measures its sides' product, its sides on any of its axes"
        Gen.(of_list [ [| 1; 2 |]; [| 0; 2 |]; [| 0; 1 |] ])
        (fun first ->
          cover "the sides' axes interleaved" (first = [| 0; 2 |]);
          let sky = tan ~scale:0.01 (30., 20.) in
          let t = Transform.(split first >> both sky (spectral ())) in
          let shape = [| 3; 4; 5 |] in
          let g = Grid.pixels ~at:Nx.Host.on ~shape f64 t in
          let side ks = Array.map (fun k -> shape.(k)) ks in
          let a = values Unit.steradian (Grid.measure (Grid.pixels ~at:Nx.Host.on ~shape:(side first) f64 sky)) in
          let b = values Unit.metre (Grid.measure (Grid.pixels ~at:Nx.Host.on ~shape:(side (others first 3)) f64 (spectral ()))) in
          let m = values Unit.(steradian * metre) (Grid.measure g) in
          let expected =
            Array.init 60 (fun c ->
                let idx = [| c / 20; c / 5 mod 4; c mod 5 |] in
                let pos ks = Array.fold_left (fun acc k -> (acc * shape.(k)) + idx.(k)) 0 ks in
                a.(pos first) *. b.(pos (others first 3)))
          in
          equal (array float_exact) expected m);
      test "a side of a product agrees with the side's own grid, bit for bit" (fun () ->
          let sky = tan ~crpix:[| 1.; 2. |] ~scale:0.01 (30., 20.) in
          let t = Transform.(split [| 0; 2 |] >> both sky (spectral ())) in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 3; 4; 5 |] f64 t in
          let own = Grid.pixels ~at:Nx.Host.on ~shape:[| 3; 5 |] f64 sky in
          equal (array bool) [| true |] (Nx.to_array (Nx.reshape [| 1 |] (Grid.agree (Grid.first g) own)));
          equal (array float_exact)
            (Nx.to_array (Direction.xyz (Grid.centres own)))
            (Nx.to_array (Direction.xyz (Grid.centres (Grid.first g))));
          equal (array int) [| 4 |] (Grid.shape (Grid.second g)));
      test "coupled cells have no measure and no sides, naming the stage" (fun () ->
          let m = one (tensor [| 3; 3 |] [| 1.; 0.; 0.01; 0.; 1.; 0.; 0.; 0.; 1. |]) in
          let t =
            Transform.(linear m >> split [| 1; 2 |] >> both (tan ~scale:0.01 (30., 20.)) (spectral ()))
          in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 2; 2 |] f64 t in
          raises_match
            (Exn.invalid_arg
               ~sub:"Grid.measure: the cells are not products: stage 0, linear, maps every axis before stage 1 splits them")
            (fun () -> Grid.measure g);
          raises_match (Exn.invalid_arg ~sub:"Grid.first: the cells are not products") (fun () -> Grid.first g));
      test "a product of no cells has no centres and no measures" (fun () ->
          let t = Transform.(split [| 1; 2 |] >> both (tan ~scale:0.01 (30., 20.)) (spectral ())) in
          let g = Grid.pixels ~at:Nx.Host.on ~shape:[| 0; 3; 2 |] f64 t in
          let d, l = Grid.centres g in
          equal (array int) [| 0; 3; 2; 3 |] (Nx.shape (Direction.xyz d));
          equal (array int) [| 0; 3; 2; 1 |] (Nx.shape (Quantity.value Unit.metre l));
          equal (array int) [| 0; 3; 2 |]
            (Nx.shape (Quantity.value Unit.(steradian * metre) (Grid.measure g))));
      test "cells of three axes in one plane have no measure" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Grid.measure: a cell of 3 axes")
            (fun () -> Grid.measure (Grid.pixels ~at:Nx.Host.on ~shape:[| 2; 2; 2 |] f64 Transform.id)));
    ]

let () = exit (run "Grid" [ cells; measures; around; worlds; structure; n_axes ])
