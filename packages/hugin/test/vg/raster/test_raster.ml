(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hugin_gg
open Hugin_font
open Hugin_vg

let render ?(density = 1.) w h p =
  Hugin_vg_raster.render ~density (Renderable.v w h p)

let rgba img y x =
  ( Nx.item [ y; x; 0 ] img,
    Nx.item [ y; x; 1 ] img,
    Nx.item [ y; x; 2 ] img,
    Nx.item [ y; x; 3 ] img )

let alpha img y x = Nx.item [ y; x; 3 ] img
let color = quad int int int int
let picture = Testable.make ~pp:Picture.pp ~equal:Picture.equal

(* The sum of the alphas of [img], in pixels. *)
let coverage img =
  let a = Nx.to_array img in
  let s = ref 0 in
  Array.iteri (fun i v -> if i mod 4 = 3 then s := !s + v) a;
  Float.of_int !s /. 255.

(* [levels a b] is the largest difference between the bytes of [a] and [b]. *)
let levels a b =
  let a = Nx.to_array a and b = Nx.to_array b in
  let d = ref 0 in
  Array.iteri (fun i v -> d := Int.max !d (abs (v - b.(i)))) a;
  !d

let same_image ?(within = 0) a b =
  equal (array int) (Nx.shape a) (Nx.shape b);
  at_most ~msg:"largest difference in levels" int ~than:within (levels a b)

(* Images compare level by level, and print as their size and the pixels that
   hold ink. *)
let raster =
  let pp ppf img =
    let s = Nx.shape img and a = Nx.to_array img in
    Format.fprintf ppf "@[<v>%d by %d pixels" s.(1) s.(0);
    Array.iteri
      (fun k v ->
        if k mod 4 = 3 && v > 0 then
          Format.fprintf ppf "@,(%d, %d) %d %d %d %d"
            (k / 4 / s.(1))
            (k / 4 mod s.(1))
            a.(k - 3)
            a.(k - 2)
            a.(k - 1)
            v)
      a;
    Format.fprintf ppf "@]"
  in
  Testable.make ~pp ~equal:(fun a b ->
      Nx.shape a = Nx.shape b && levels a b = 0)

(* [area ?arc ?drift ?pieces ~box exact got] asserts that the coverage [got] is
   the area [exact] of [pieces] shapes, each within a box [box] pixels wide and
   high and crossing each row and column of pixels in one segment, whose round
   parts, [arc] long, are flattened, and whose edges may lie off by [drift]
   square pixels in all. Each such outline crosses each grid line through its
   box at most twice, so it enters at most 2 (w + h) + 4 pixels, each rounded to
   its nearest level, by half a level at most; the pixels within are whole.
   Flattening to within a tenth of a pixel loses at most a tenth of the arc's
   length. *)
let area ?(arc = 0.) ?(drift = 0.) ?(pieces = 1) ~box:(w, h) exact got =
  let rounding =
    (Float.of_int pieces *. ((2. *. (w +. h)) +. 4.) *. 0.5 /. 255.) +. drift
  in
  at_most ~msg:"no more than the shape" float_exact ~than:(exact +. rounding)
    got;
  at_least ~msg:"no less than its chords" float_exact
    ~than:(exact -. (0.1 *. arc) -. rounding)
    got

(* [near name exact got] asserts that the level [got] is the level nearest the
   value [exact] in [0;1], up to the drift of compositing in single precision,
   about a thousandth of a level over a thousand blends. *)
let near name exact got =
  at_most ~msg:name float_exact ~than:(0.5 +. 1e-3)
    (Float.abs (Float.of_int got -. (255. *. exact)))

let red = Color.red
let blue = Color.blue
let rect x y w h = Path.rect (Box2.v x y w h)
let solid w h = Picture.fill red (rect 0. 0. w h)
let segment x0 y0 x1 y1 = Path.polyline [| x0; x1 |] [| y0; y1 |]

(* Generators *)

let gen_color = Gen.with_pp Color.pp Vg_corpus.gen_color

let pp_rule ppf r =
  Format.pp_print_string ppf
    (match r with `Nonzero -> "nonzero" | `Even_odd -> "even-odd")

let gen_rule = Gen.of_list ~pp:pp_rule [ `Nonzero; `Even_odd ]
let gen_in lo hi = Gen.float_range lo hi
let gen_points n lo hi = Gen.array ~size:(Gen.constant n) (gen_in lo hi)

(* Closed paths that bound areas of the page [0;30] with straight edges:
   triangles, rectangles and quadrilaterals that may cross themselves. *)
let polygons =
  let open Gen in
  let coord = gen_in 0. 30. in
  let points n = pair (gen_points n 0. 30.) (gen_points n 0. 30.) in
  [
    map (fun (xs, ys) -> Path.polygon xs ys) (points 3);
    map (fun (xs, ys) -> Path.polygon xs ys) (points 4);
    map
      (fun ((x, y), (w, h)) -> rect x y w h)
      (pair (pair coord coord) (pair (gen_in 0. 20.) (gen_in 0. 20.)));
  ]

let gen_polygon = Gen.with_pp Path.pp (Gen.one_of polygons)

(* The paths of [gen_polygon], open triangles, circles and rings. *)
let gen_area =
  let open Gen in
  let centre = pair (gen_in 0. 30.) (gen_in 0. 30.) and r = gen_in 0. 15. in
  let circle ((x, y), r) = Path.circle (P2.v x y) r in
  with_pp Path.pp
    (one_of
       (map
          (fun (xs, ys) -> Path.polyline xs ys)
          (pair (gen_points 3 0. 30.) (gen_points 3 0. 30.))
       :: map circle (pair centre r)
       :: map
            (fun (c, (r, r')) -> Path.append (circle (c, r)) (circle (c, r')))
            (pair centre (pair r r))
       :: polygons))

(* Boxes with whole coordinates, on pixel boundaries. *)
let gen_cell_box =
  let open Gen in
  let+ x = int_range (-2) 30
  and+ y = int_range (-2) 30
  and+ w = int_range 0 20
  and+ h = int_range 0 20 in
  Box2.v (Float.of_int x) (Float.of_int y) (Float.of_int w) (Float.of_int h)

let gen_cell_box = Gen.with_pp Box2.pp gen_cell_box

(* Fills *)

let rect_area (x, y, w, h) =
  let img = render 30. 30. (Picture.fill red (rect x y w h)) in
  area ~box:(w, h) (w *. h) (coverage img)

let gen_rect =
  let open Gen in
  let+ x = gen_in 0. 15.
  and+ y = gen_in 0. 15.
  and+ w = gen_in 0. 14.
  and+ h = gen_in 0. 14. in
  (x, y, w, h)

(* A triangle, an open subpath half of the time, covers its area under either
   rule, whichever way it turns. *)
let triangle_area ((xs, ys), closed, rule) =
  let q = if closed then Path.polygon xs ys else Path.polyline xs ys in
  let twice =
    ((xs.(1) -. xs.(0)) *. (ys.(2) -. ys.(0)))
    -. ((xs.(2) -. xs.(0)) *. (ys.(1) -. ys.(0)))
  in
  cover "clockwise" (twice > 0.);
  cover "counter-clockwise" (twice < 0.);
  cover "open" (not closed);
  let extent a =
    Array.fold_left Float.max a.(0) a -. Array.fold_left Float.min a.(0) a
  in
  area
    ~box:(extent xs, extent ys)
    (Float.abs twice /. 2.)
    (coverage (render 30. 30. (Picture.fill ~rule red q)))

let fills =
  group "fills"
    [
      cases "row 0 shows the top of the page" ~id:Float.to_string [ 1.; 2. ]
        (fun density ->
          (* A square at the upper left corner of a page 10 by 20 points. *)
          let img =
            render ~density 10. 20. (Picture.fill red (rect 0. 10. 10. 10.))
          and side = int_of_float (10. *. density) in
          equal (list color)
            [ (255, 0, 0, 255); (255, 0, 0, 255); (0, 0, 0, 0) ]
            [ rgba img 0 0; rgba img (side - 1) 0; rgba img side 0 ]);
      prop "a filled rectangle covers its area" gen_rect rect_area;
      prop "a filled triangle covers its area"
        (Gen.triple
           (Gen.pair (gen_points 3 0. 30.) (gen_points 3 0. 30.))
           Gen.bool gen_rule)
        triangle_area;
      test "a pixel takes the fraction of its square that a fill covers"
        (fun () ->
          let img = render 1. 1. (Picture.fill red (rect 0.25 0. 0.75 1.)) in
          equal color (255, 0, 0, 191) (rgba img 0 0));
      test "even-odd leaves a hole where nonzero fills" (fun () ->
          (* Squares on whole pixels: 100 of them, and 84 around the hole of
             16. *)
          let both = Path.append (rect 3. 3. 4. 4.) (rect 0. 0. 10. 10.) in
          equal float_exact 100.
            (coverage (render 10. 10. (Picture.fill red both)));
          equal float_exact 84.
            (coverage (render 10. 10. (Picture.fill ~rule:`Even_odd red both))));
      test "a circle covers its area, its chords within a tenth of a pixel"
        (fun () ->
          area
            ~arc:(2. *. Float.pi *. 15.)
            ~box:(30., 30.)
            (Float.pi *. 15. *. 15.)
            (coverage
               (render 40. 40.
                  (Picture.fill red (Path.circle (P2.v 20. 20.) 15.)))));
    ]

(* Glyphs *)

let glyphs =
  group "glyphs"
    [
      test "glyphs are their outlines, each at its origin" (fun () ->
          let font = Font.regular in
          let typeset = Vg_corpus.typeset "Hug" 16. in
          let r =
            Run.v ~ys:[| 0.; 6.; -3. |] ~font ~size:16. ~text:"Hug"
              ~glyphs:(Array.init 3 (Run.glyph typeset))
              ~xs:(Array.init 3 (Run.x typeset))
              ()
          in
          let outline i =
            Picture.transform
              Affine.(
                translate (4. +. Run.x r i) (20. +. Run.y r i) * scale 16. 16.)
              (Picture.fill red (Font.outline font (Run.glyph r i)))
          in
          same_image ~within:1
            (render 60. 30. (Picture.group (List.init 3 outline)))
            (render 60. 30. (Picture.glyphs red (P2.v 4. 20.) r)));
      test "overlapping translucent glyphs composite twice" (fun () ->
          let g = Font.glyph Font.regular (Uchar.of_char 'I') in
          let r =
            Run.v ~font:Font.regular ~size:20. ~text:"II" ~glyphs:[| g; g |]
              ~xs:[| 0.; 0. |] ()
          in
          let img =
            render 20. 30.
              (Picture.glyphs (Color.with_alpha 0.5 red) (P2.v 5. 25.) r)
          in
          equal ~msg:"the most opaque pixel, 0.75 rounded once" int 191
            (Nx.item [] (Nx.max (Nx.slice [ A; A; I 3 ] img))));
    ]

(* Clips *)

(* Clips of axis-aligned sides around no area, in each order of their turns. *)
let flat_clips =
  List.map
    (fun (xs, ys) -> (`Nonzero, Path.polygon xs ys))
    [
      ([| 0.; 4.; 0.; 0. |], [| 0.; 0.; 0.; 4. |]);
      ([| 0.; 0.; 4.; 0. |], [| 0.; 4.; 4.; 4. |]);
      ([| 0.; 0.; 0.; 4. |], [| 0.; 4.; 0.; 0. |]);
      ([| 0.; 4.; 4.; 4. |], [| 0.; 0.; 4.; 0. |]);
    ]

(* Boxes on pixel boundaries beside and within circles. *)
let boxed_circles =
  let circle x y r = (`Nonzero, Path.circle (P2.v x y) r) in
  let box x y w h = (`Nonzero, rect x y w h) in
  [
    (box 6. 0. 2. 10., circle 3. 5. 2.);
    (box 8. 0. 2. 10., circle 3. 5. 2.);
    (box 2. 3. 6. 5., circle 5. 5. 4.);
  ]

(* A fill under a clip whose box misses its own: they meet the same row of
   pixels, but share no area. *)
let apart =
  Picture.clip (rect 2. 10.6 6. 0.4) (Picture.fill red (rect 2. 10. 6. 0.5))

let clips =
  group "clips"
    [
      prop "a clip lets through the area of its path"
        ~examples:
          ((`Nonzero, rect 40. 40. 5. 5.)
          :: ( `Nonzero,
               Path.polygon [| 0.; 10.; 10.; 0. |] [| 0.; 10.; 0.; 10. |] )
          :: (`Even_odd, Path.append (rect 3. 3. 4. 4.) (rect 0. 0. 10. 10.))
          :: flat_clips)
        (Gen.pair gen_rule gen_area)
        (fun (rule, q) ->
          same_image ~within:1
            (render 30. 30. (Picture.fill ~rule red q))
            (render 30. 30. (Picture.clip ~rule q (solid 30. 30.))));
      prop "a clip to a box draws what cropping to it draws"
        ~examples:
          [
            (* Its first edge is a subnormal long. *)
            ( Box2.v 0. 0. 1. 1.,
              ( `Nonzero,
                Path.polygon
                  [| 0.; Float.min_float *. Float.epsilon; 0.; 2. |]
                  [| 10.9798; 10.9798; 0.; 0. |] ) );
            (* A vertex far beyond the box. *)
            ( Box2.v 0. 0. 1. 1.,
              ( `Nonzero,
                Path.polygon [| 1e17; 0.; -1.; 0. |] [| 1e17; 0.; 0.5; 1. |] )
            );
          ]
        (Gen.pair gen_cell_box (Gen.pair gen_rule gen_polygon))
        (fun (b, (rule, q)) ->
          same_image ~within:1
            (render 30. 30. (Picture.fill ~rule red (Path.crop b q)))
            (render 30. 30.
               (Picture.clip (Path.rect b) (Picture.fill ~rule red q))));
      prop "nested clips commute" ~examples:boxed_circles
        (Gen.pair (Gen.pair gen_rule gen_area) (Gen.pair gen_rule gen_area))
        (fun ((r, a), (r', b)) ->
          let page = solid 30. 30. in
          same_image ~within:1
            (render 30. 30.
               (Picture.clip ~rule:r a (Picture.clip ~rule:r' b page)))
            (render 30. 30.
               (Picture.clip ~rule:r' b (Picture.clip ~rule:r a page))));
      test "nested clips let through the intersection of their areas" (fun () ->
          let p =
            Picture.clip (rect 0. 0. 6. 10.)
              (Picture.clip (rect 3. 0. 7. 10.) (solid 10. 10.))
          in
          equal float_exact 30. (coverage (render 10. 10. p)));
      cases "a box beside a curved clip shows nothing" ~id:fst
        [ ("next to its pixels", 6.); ("apart from its pixels", 8.) ]
        (fun (_, x) ->
          let circle = Path.circle (P2.v 3. 5.) 2. in
          let p =
            Picture.clip circle
              (Picture.clip (rect x 0. 2. 10.) (solid 10. 10.))
          in
          equal float_exact 0. (coverage (render 10. 10. p)));
      test "a fill beside its clip shows nothing" (fun () ->
          equal float_exact 0. (coverage (render 20. 20. apart)));
      test "a fill whose box only touches its clip's shows nothing" (fun () ->
          (* Both cover half of each pixel of row 10, which their product would
             paint a quarter. *)
          let p =
            Picture.clip (rect 2. 10.5 6. 0.5)
              (Picture.fill red (rect 2. 10. 6. 0.5))
          in
          equal float_exact 0. (coverage (render 20. 20. p)));
      test "a clipped fill takes the product of its coverage and the clip's"
        (fun () ->
          (* Each covers the left half of the pixel: a product of 0.25, where
             their intersection would be 0.5. *)
          equal color (255, 0, 0, 64)
            (rgba
               (render 1. 1.
                  (Picture.clip (rect 0. 0. 0.5 1.)
                     (Picture.fill red (rect 0. 0. 0.5 1.))))
               0 0));
    ]

(* Strokes *)

(* The shapes below put the edges where a stroke's pieces meet on pixel
   boundaries, where the sum of their coverages is that of their union. *)

let line = segment 5. 10. 15. 10.
let stroked s = coverage (render 20. 20. (Picture.stroke s red line))

let caps =
  [
    ("butt caps end at the ends", `Butt, 40., 0., 10.);
    ("square caps add half a square at each end", `Square, 56., 0., 14.);
    ( "round caps add half a disc at each end",
      `Round,
      40. +. (Float.pi *. 4.),
      Float.pi *. 4.,
      14. );
  ]

(* A right-angle corner at (10, 10), drawn 4 wide with butt caps: two bodies of
   32 sharing a square of 4, and the join in the outer corner's square, all
   within a box of 10 by 10. *)
let corner = Path.polyline [| 2.; 10.; 10. |] [| 10.; 10.; 2. |]

let joins =
  [
    ("a miter fills the outer square", (`Miter, 4.), 64., 0.);
    ("a bevel fills half of it", (`Bevel, 4.), 62., 0.);
    ( "a round join fills a quarter disc",
      (`Round, 4.),
      60. +. Float.pi,
      Float.pi );
    ("a miter beyond the limit is bevelled", (`Miter, 1.2), 62., 0.);
  ]

(* Subpaths that turn straight back, drawn 4 wide with butt caps. A corner's
   outer side is either side there, and its join is one piece: a round one is
   the half disc of 2 pi beyond the turn, and a miter, bevelled at a reversal
   under any limit, and a bevel add nothing. One goes from (2, 10) to (10, 10)
   and back to (6, 10), a body of 32 that the way back lies within; a closed one
   from (2, 10) to (10, 10) is that body with a join at each end. *)
let reversals =
  let back = Path.polyline [| 2.; 10.; 6. |] [| 10.; 10.; 10. |] in
  let closed =
    Path.(empty |> move_to (P2.v 2. 10.) |> line_to (P2.v 10. 10.) |> close)
  in
  let disc = 2. *. Float.pi in
  [
    ("a round join is a half disc", (`Round, back), (10., 4.), 32. +. disc, disc);
    ("a miter is bevelled", (`Miter, back), (10., 4.), 32., 0.);
    ("a bevel adds nothing", (`Bevel, back), (10., 4.), 32., 0.);
    ( "a closed subpath has a half disc at each end",
      (`Round, closed),
      (12., 4.),
      32. +. (2. *. disc),
      2. *. disc );
  ]

let slanted_reversal () =
  (* From (2, 2) along (0.6, 0.8) to (8, 10) and back to (5, 6): its turn, from
     products of 0.6 and 0.8, may round to either sign, and draws as turns short
     of straight back by 1e-10 radians, to either side, whose sign no rounding
     changes. *)
  let draw y =
    render 20. 20.
      (Picture.stroke
         (Stroke.v ~cap:`Butt ~join:`Round 4.)
         red
         (Path.polyline [| 2.; 8.; 5. |] [| 2.; 10.; y |]))
  in
  same_image ~within:1 (draw (6. +. 1e-9)) (draw 6.);
  same_image ~within:1 (draw (6. -. 1e-9)) (draw 6.)

(* Dashes of a line 2 wide along y = 5, on whole pixels. *)
let dashes =
  [
    ("dashes and gaps", ([ 4.; 2. ], 0.), 28.);
    ("an offset into the pattern", ([ 4.; 2. ], 1.), 28.);
    ("an odd pattern, repeated", ([ 3. ], 0.), 22.);
    ("a negative offset", ([ 4.; 2. ], -5.), 28.);
  ]

let dashed (pattern, dash_offset) =
  let s = Stroke.v ~cap:`Butt ~dash:pattern ~dash_offset 2. in
  coverage (render 20. 10. (Picture.stroke s red (segment 0. 5. 20. 5.)))

let point =
  Path.empty |> Path.move_to (P2.v 10. 10.) |> Path.line_to (P2.v 10. 10.)

(* Dashes of zero length every 4 along a line 8 long: three dots, each within a
   box of 2 by 2. *)
let zero_dashes =
  [
    ( "squares along a line with square caps",
      `Square,
      segment 2. 5. 10. 5.,
      (12., 0., 3) );
    ( "squares along a vertical line",
      `Square,
      segment 5. 2. 5. 10.,
      (12., 0., 3) );
    ( "discs with round caps",
      `Round,
      segment 2. 5. 10. 5.,
      (3. *. Float.pi, 6. *. Float.pi, 3) );
    ("nothing with butt caps", `Butt, segment 2. 5. 10. 5., (0., 0., 0));
  ]

(* [shrunk join r] is the ink of a circle of radius [r] stroked 4 wide. *)
let shrunk join r =
  coverage
    (render 20. 20.
       (Picture.stroke (Stroke.v ~join 4.) red (Path.circle (P2.v 10. 10.) r)))

(* A pen 0.09 wide turning by 168 degrees: the ends of its join lie 0.0895
   apart, and its miter, within the limit of 10, reaches 0.43 beyond the line
   between them, a spike of 0.019 square pixels. *)
let thin_miter () =
  let a = 168. *. Float.pi /. 180. in
  let q =
    Path.polyline
      [| 2.; 12.; 12. +. (10. *. cos a) |]
      [| 10.; 10.; 10. +. (10. *. sin a) |]
  in
  let draw join =
    coverage
      (render 30. 20.
         (Picture.stroke
            (Stroke.v ~cap:`Butt ~join ~miter_limit:10. 0.09)
            red q))
  in
  let hw = 0.045 and half = a /. 2. in
  let gap = 2. *. hw *. sin half in
  let spike = 0.5 *. gap *. (0.5 *. gap *. tan half) in
  (* Each of the three pixels the spike crosses rounds by up to a level. *)
  equal (float (3. /. 255.)) spike (draw `Miter -. draw `Bevel)

(* Dashes of 3 every 4 along a segment ending 0.03 before the next would start,
   or halfway through the gap: both draw the same two dashes. *)
let gap_at_the_end () =
  let draw x1 =
    render 30. 20.
      (Picture.stroke
         (Stroke.v ~dash:[ 3.; 1. ] 4.)
         red (segment 10. 10. x1 10.))
  in
  same_image (draw 17.97) (draw 17.5)

let sharp_corner () =
  (* Turning by 160 degrees, a miter would reach 5.8 widths out. *)
  let a = 160. *. Float.pi /. 180. in
  let q =
    Path.polyline
      [| 2.; 12.; 12. +. (10. *. cos a) |]
      [| 10.; 10.; 10. +. (10. *. sin a) |]
  in
  let draw join =
    render 30. 20.
      (Picture.stroke (Stroke.v ~cap:`Butt ~join ~miter_limit:4. 2.) red q)
  in
  same_image (draw `Bevel) (draw `Miter)

let turned_dash () =
  (* A square turned by 45 degrees about (5, 5), within a box 2 sqrt 2 wide,
     covers part of the pixel at its centre's lower right, which an upright one
     covers whole. *)
  let s = Stroke.v ~cap:`Square ~dash:[ 0.; 100. ] 2. in
  let img =
    render 20. 20.
      (Picture.transform (Affine.translate 5. 5.)
         (Picture.stroke s red (segment 0. 0. 10. 10.)))
  in
  let side = 2. *. Float.sqrt 2. in
  area ~box:(side, side) 4. (coverage img);
  less ~msg:"alpha of pixel (5, 5)" int ~than:255 (alpha img 5 5)

let short_dash_turned () =
  (* Dashes of 0 and 1e-10 a million points out, where a point the walk places
     from an origin along the line rounds by about 1e-10, the dash's length, in
     no direction of the line's: both are squares turned along the line. *)
  let at = 1e6 in
  let dashed d =
    render 40. 40.
      (Picture.transform
         (Affine.translate (10.5 -. at) (10.5 -. at))
         (Picture.stroke
            (Stroke.v ~cap:`Square ~dash:[ d; 100. ] 2.)
            red
            (segment at at (at +. 50.) (at +. 20.))))
  in
  same_image ~within:1 (dashed 0.) (dashed 1e-10)

let turned_zigzag () =
  (* Its segments run along the diagonals, which a turn by 45 degrees lays along
     the axes. Butt caps and bevels have no round part to flatten, so the turned
     pieces are the pieces of the turned path. *)
  let zig =
    Path.polyline [| 0.; 3.; 6.; 9.; 12. |] [| 0.; -3.; 0.; -3.; 0. |]
  in
  let s = Stroke.v ~cap:`Butt ~join:`Bevel 1. in
  let m = Affine.(translate 14. 20. * rotate (Float.pi /. 4.)) in
  same_image ~within:1
    (render 40. 40. (Picture.stroke s red (Path.transform m zig)))
    (render 40. 40. (Picture.transform m (Picture.stroke s red zig)))

let repeated_point (s, xs, again) =
  let draw xs =
    render 20. 10.
      (Picture.stroke s red
         (Path.polyline xs (Array.make (Array.length xs) 5.)))
  in
  let repeated =
    Array.concat
      (Array.to_list
         (Array.map (fun x -> if x = again then [| x; x |] else [| x |]) xs))
  in
  same_image (draw xs) (draw repeated)

(* The map stretches by 3 along the diagonal the line follows, so a period of
   [p] is [3 p] pixels there. *)
let fine_dash dash =
  let m = { Affine.xx = 1.; yx = 2.; xy = 2.; yy = 1.; x0 = 5.; y0 = 5. } in
  render 30. 30.
    (Picture.transform m
       (Picture.stroke (Stroke.v ~cap:`Butt ~dash 1.) red (segment 0. 0. 4. 4.)))

let tiny_polygons join =
  let draw xs ys =
    render 20. 20. (Picture.stroke (Stroke.v ~join 4.) red (Path.polygon xs ys))
  in
  let triangle = draw [| 10.; 10.01; 10. |] [| 10.; 10.; 10.01 |] in
  same_image triangle
    (draw [| 10.; 10.; 10.01; 10. |] [| 10.; 10.; 10.; 10.01 |]);
  same_image triangle
    (draw [| 10.; 10.01; 10.01; 10. |] [| 10.; 10.; 10.; 10.01 |])

let growing join =
  ignore
    (List.fold_left
       (fun before r ->
         let after = shrunk join r in
         at_least
           ~msg:(Printf.sprintf "radius %g" r)
           float_exact ~than:before after;
         after)
       (shrunk join 0.005) [ 0.01; 0.03; 0.06; 0.12 ])

let small_joins =
  [ ("miter joins", `Miter); ("round joins", `Round); ("bevels", `Bevel) ]

let strokes =
  group "strokes"
    [
      cases "a line 4 wide:"
        ~id:(fun (n, _, _, _, _) -> n)
        caps
        (fun (_, cap, a, arc, w) ->
          area ~arc ~box:(w, 4.) a (stroked (Stroke.v ~cap 4.)));
      cases "at a right-angle corner,"
        ~id:(fun (n, _, _, _) -> n)
        joins
        (fun (_, (join, miter_limit), a, arc) ->
          let s = Stroke.v ~cap:`Butt ~join ~miter_limit 4. in
          let p = Picture.stroke s red corner in
          area ~arc ~box:(10., 10.) a (coverage (render 20. 20. p)));
      test "a corner sharper than the miter limit is bevelled" sharp_corner;
      test "a thin pen's miter that reaches past a tenth of a pixel is drawn"
        thin_miter;
      cases "where a subpath turns straight back,"
        ~id:(fun (n, _, _, _, _) -> n)
        reversals
        (fun (_, (join, q), box, a, arc) ->
          let p = Picture.stroke (Stroke.v ~cap:`Butt ~join 4.) red q in
          area ~arc ~box a (coverage (render 20. 20. p)));
      test "a slanted turn straight back draws as turns just short of it"
        slanted_reversal;
      test "a closed subpath joins at its start" (fun () ->
          (* An 8 by 8 square stroked 2 wide with mitred corners is a 10 by 10
             frame around a 6 by 6 hole, on whole pixels. *)
          let p =
            Picture.stroke (Stroke.v ~join:`Miter 2.) red (rect 4. 4. 8. 8.)
          in
          equal float_exact 64. (coverage (render 20. 20. p)));
      cases "a dashed line 20 long and 2 wide, with"
        ~id:(fun (n, _, _) -> n)
        dashes
        (fun (_, d, a) -> equal float_exact a (dashed d));
      test "a subpath that ends in a gap draws no dash past its end"
        gap_at_the_end;
      test "a dashed closed subpath dashes its closing side" (fun () ->
          (* Each side of 10 holds two dashes of 3 on whole points, 1 wide
             across a pixel boundary: 8 dashes of 6 half pixels, each rounded to
             128 of 255. *)
          let s = Stroke.v ~cap:`Butt ~dash:[ 3.; 2. ] 1. in
          equal float_exact
            (Float.of_int (8 * 6 * 128) /. 255.)
            (coverage
               (render 20. 20. (Picture.stroke s red (rect 5. 5. 10. 10.)))));
      test "a dash pattern of a thousandth of a pixel or more is dashed"
        (fun () ->
          let solid = coverage (fine_dash []) in
          greater ~msg:"solid" float_exact ~than:10. solid;
          at_most ~msg:"dashed" float_exact ~than:(0.5 *. solid)
            (coverage (fine_dash [ 0.0002; 0.0002 ])));
      test "a dash pattern of period below a thousandth of a pixel is solid"
        (fun () -> same_image (fine_dash []) (fine_dash [ 0.0001; 0.0001 ]));
      test "a subpath of zero length is a disc with round caps" (fun () ->
          area ~arc:(4. *. Float.pi) ~box:(4., 4.) (4. *. Float.pi)
            (coverage
               (render 20. 20.
                  (Picture.stroke (Stroke.v ~cap:`Round 4.) red point))));
      cases "a subpath of zero length is nothing with" ~id:fst
        [ ("butt caps", `Butt); ("square caps, having no direction", `Square) ]
        (fun (_, cap) ->
          equal float_exact 0.
            (coverage
               (render 20. 20. (Picture.stroke (Stroke.v ~cap 4.) red point))));
      test "a disc of a subpath of zero length adds to the other subpaths"
        (fun () ->
          (* A line 12 long and 4 wide holds the disc of the point at its
             middle, so that the union is the line. *)
          let q =
            Path.(
              empty
              |> move_to (P2.v 4. 10.)
              |> line_to (P2.v 16. 10.)
              |> move_to (P2.v 10. 10.)
              |> line_to (P2.v 10. 10.))
          in
          let p = Picture.stroke (Stroke.v ~cap:`Round 4.) red q in
          area ~arc:(4. *. Float.pi) ~box:(16., 4.)
            (48. +. (4. *. Float.pi))
            (coverage (render 20. 20. p)));
      test "a dashed subpath of a start alone is a disc with round caps"
        (fun () ->
          let lone = Path.empty |> Path.move_to (P2.v 10. 10.) in
          let p =
            Picture.stroke (Stroke.v ~cap:`Round ~dash:[ 2.; 2. ] 4.) red lone
          in
          area ~arc:(4. *. Float.pi) ~box:(4., 4.) (4. *. Float.pi)
            (coverage (render 20. 20. p)));
      cases "dashes of zero length are"
        ~id:(fun (n, _, _, _) -> n)
        zero_dashes
        (fun (_, cap, q, (a, arc, pieces)) ->
          let p = Picture.stroke (Stroke.v ~cap ~dash:[ 0.; 4. ] 2.) red q in
          area ~arc ~pieces ~box:(2., 2.) a (coverage (render 20. 20. p)));
      test "a dash of zero length takes the direction of its line" turned_dash;
      test "a dash too short to see takes the direction of its line"
        short_dash_turned;
      cases "a line too short to see is a square with square caps" ~id:fst
        [ ("vertical", (0., 0.01)); ("horizontal", (0.01, 0.)) ]
        (fun (_, (dx, dy)) ->
          (* Its end, within a twentieth of a pixel, is dropped: its caps alone
             make a square of 2 on whole pixels. *)
          let p =
            Picture.stroke (Stroke.v ~cap:`Square 2.) red
              (segment 10. 10. (10. +. dx) (10. +. dy))
          in
          equal float_exact 4. (coverage (render 20. 20. p)));
      cases "a line the least subnormal long is a square with square caps"
        ~id:fst
        [
          ("along x", (Float.succ 0., 0.));
          ("along y", (0., Float.succ 0.));
          ("across both", (Float.succ 0., Float.succ 0.));
        ]
        (fun (_, (dx, dy)) ->
          (* Its caps alone make a square of 2 along it, turned an eighth of a
             turn across both axes. *)
          let p =
            Picture.transform (Affine.translate 10. 10.)
              (Picture.stroke (Stroke.v ~cap:`Square 2.) red
                 (segment 0. 0. dx dy))
          in
          let side = if dx = 0. || dy = 0. then 2. else 2. *. Float.sqrt 2. in
          area ~box:(side, side) 4. (coverage (render 20. 20. p)));
      test "a closed line the least subnormal long is a disc with round joins"
        (fun () ->
          (* It keeps both its points, and its joins at both ends make a disc of
             radius 1. *)
          let e = Float.succ 0. in
          let p =
            Picture.transform (Affine.translate 10. 10.)
              (Picture.stroke (Stroke.v ~join:`Round 2.) red
                 (Path.close (segment 0. 0. e e)))
          in
          area ~arc:(2. *. Float.pi) ~box:(2., 2.) Float.pi
            (coverage (render 20. 20. p)));
      cases "a repeated point leaves a dashed line as it is" ~id:fst
        [
          ( "within it",
            (Stroke.v ~cap:`Butt ~dash:[ 4.; 2. ] 2., [| 0.; 10.; 20. |], 10.)
          );
          (* A dash starts at its end, where its square caps make a square. *)
          ( "at its end",
            (Stroke.v ~cap:`Square ~dash:[ 0.01; 4.99 ] 2., [| 2.; 12. |], 12.)
          );
        ]
        (fun (_, c) -> repeated_point c);
      test "a closed subpath smaller than a pixel keeps its pen" (fun () ->
          (* Stroked 8 wide with mitred corners, a square of side 0.004 is a
             square of side 8.004, without a hole. *)
          let s = Stroke.v ~cap:`Butt ~join:`Miter 8. in
          let p = Picture.stroke s red (rect 9.998 9.998 0.004 0.004) in
          area ~box:(8.004, 8.004) (8.004 *. 8.004)
            (coverage (render 20. 20. p)));
      cases "a closed subpath smaller than a pixel ignores a repeated vertex,"
        ~id:fst small_joins (fun (_, join) -> tiny_polygons join);
      cases "a closed subpath smaller than a pixel draws more ink as it grows,"
        ~id:fst small_joins (fun (_, join) -> growing join);
      cases "a mitred circle smaller than a pixel covers at least its pen"
        ~id:(Printf.sprintf "radius %g") [ 0.001; 0.01; 0.03; 0.06 ] (fun r ->
          at_least float_exact ~than:(4. *. Float.pi) (shrunk `Miter r));
      test "a transform maps the pen" (fun () ->
          let p =
            Picture.transform (Affine.scale 1. 4.)
              (Picture.stroke (Stroke.v ~cap:`Butt 1.) red line)
          in
          (* A rectangle of 10 by 4 on whole pixels. *)
          equal float_exact 40. (coverage (render 20. 60. p)));
      test "a pen under a shear covers the area the map gives it" (fun () ->
          (* A ring of radius 5 and width 1 has area 10 pi, which the map
             multiplies by its determinant, 4: its outlines turn into ellipses
             within boxes of 11 by 44 and 9 by 36, at most 110 and 90 pixels
             around. Flattened to within a tenth of a pixel, the outer one loses
             at most a tenth of its length and the inner one gains as much.
             Where the pieces of two segments overlap, inside their join, a
             pixel both their edges cross counts the overlap twice: (1/2)^2 tan
             (t/2) for a turn of t, pi / 4 over the whole turn, mapped to pi. *)
          let p =
            Picture.transform
              Affine.(translate 20. 30. * scale 1. 4. * rotate (Float.pi /. 6.))
              (Picture.stroke (Stroke.v 1.) red (Path.circle (P2.v 0. 0.) 5.))
          in
          let got = coverage (render 40. 60. p) in
          let rounding =
            ((2. *. (11. +. 44.)) +. (2. *. (9. +. 36.)) +. 8.) *. 0.5 /. 255.
          in
          let ring = 40. *. Float.pi in
          at_least ~msg:"the outer chords" float_exact
            ~than:(ring -. 11. -. rounding)
            got;
          at_most ~msg:"the inner chords and the joins" float_exact
            ~than:(ring +. 9. +. Float.pi +. rounding)
            got);
      test "a turn draws a stroke as the stroke of the turned path"
        turned_zigzag;
    ]

(* Compositing *)

(* [over_formula (c, c')] checks a pixel painted [c'] then [c] against the
   formula of source-over, in premultiplied components: each component is the
   level nearest the exact colour, straight. *)
let over_formula (c, c') =
  let img =
    render 1. 1.
      (Picture.group
         [
           Picture.fill c' (rect 0. 0. 1. 1.); Picture.fill c (rect 0. 0. 1. 1.);
         ])
  in
  let a = Color.alpha c and a' = Color.alpha c' in
  let alpha = a +. (a' *. (1. -. a)) in
  let straight k =
    (* A pixel whose alpha rounds to zero is (0, 0, 0, 0). *)
    if 255. *. alpha < 0.5 then 0.
    else ((a *. k c) +. (a' *. (1. -. a) *. k c')) /. alpha
  in
  let r, g, b, alpha' = rgba img 0 0 in
  near "alpha" alpha alpha';
  near "red" (straight Color.r) r;
  near "green" (straight Color.g) g;
  near "blue" (straight Color.b) b

(* A page painted with a backdrop, if any, then with [count] fills of the whole
   page, each a colour of [palette] in turn faded by [opacity], as the alpha of
   its colour or as a group opacity. *)
type dense = {
  backdrop : Color.t option;
  palette : Color.t list;
  opacity : float;
  count : int;
  as_group : bool;
}

let pp_dense ppf d =
  Format.fprintf ppf
    "@[<v>backdrop %a@,palette %a@,opacity %g@,count %d@,as group %b@]"
    (Format.pp_print_option
       ~none:(fun ppf () -> Format.pp_print_string ppf "none")
       Color.pp)
    d.backdrop
    (Format.pp_print_list ~pp_sep:Format.pp_print_space Color.pp)
    d.palette d.opacity d.count d.as_group

let gen_dense =
  let open Gen in
  let opaque =
    map
      (fun (r, g, b) -> Color.v r g b)
      (triple (gen_in 0. 1.) (gen_in 0. 1.) (gen_in 0. 1.))
  in
  let opacity =
    frequency
      [
        (1, of_list ~pp:Format.pp_print_float [ 0.02; 1. ]); (4, gen_in 0.02 1.);
      ]
  in
  let count = frequency [ (1, int_range 1 4); (3, int_range 1 1000) ] in
  with_pp pp_dense
    (map
       (fun ((backdrop, palette), (opacity, count, as_group)) ->
         { backdrop; palette; opacity; count; as_group })
       (pair
          (pair (option opaque) (list ~size:(int_range 1 3) opaque))
          (triple opacity count bool)))

(* The ends of [gen_dense]'s range, which it draws too rarely to reach on every
   run: a thousand of the lightest fills over nothing, and opaque groups over a
   backdrop. *)
let dense_ends =
  [
    {
      backdrop = None;
      palette = [ Color.v 0.9 0.3 0.1; Color.v 0.2 0.6 0.8 ];
      opacity = 0.02;
      count = 1000;
      as_group = false;
    };
    {
      backdrop = Some (Color.v 0.1 0.2 0.3);
      palette = [ Color.v 0.7 0.5 0.2 ];
      opacity = 1.;
      count = 3;
      as_group = true;
    };
  ]

(* [dense_within_a_level d] checks the page of [d] against source-over in exact
   arithmetic: each component of the pixel is the level nearest the exact
   colour, straight. *)
let dense_within_a_level d =
  cover "the lightest opacity" (d.opacity = 0.02);
  cover "an opaque opacity" (d.opacity = 1.);
  cover "a transparent backdrop" (d.backdrop = None);
  cover "an opaque backdrop" (d.backdrop <> None);
  cover "group opacities" d.as_group;
  cover "hundreds of light fills" (d.opacity < 0.05 && d.count > 200);
  let whole = rect 0. 0. 1. 1. in
  let palette = Array.of_list d.palette in
  let colour i = palette.(i mod Array.length palette) in
  let shape i =
    if d.as_group then Picture.opacity d.opacity (Picture.fill (colour i) whole)
    else Picture.fill (Color.with_alpha d.opacity (colour i)) whole
  in
  let backdrop =
    match d.backdrop with None -> [] | Some c -> [ Picture.fill c whole ]
  in
  let img = render 1. 1. (Picture.group (backdrop @ List.init d.count shape)) in
  (* Premultiplied, in [0;1]. *)
  let over (r, g, b, a) c =
    let k = d.opacity and k' = 1. -. d.opacity in
    ( (k *. Color.r c) +. (k' *. r),
      (k *. Color.g c) +. (k' *. g),
      (k *. Color.b c) +. (k' *. b),
      k +. (k' *. a) )
  in
  let start =
    match d.backdrop with
    | None -> (0., 0., 0., 0.)
    | Some c -> (Color.r c, Color.g c, Color.b c, 1.)
  in
  let r, g, b, a = List.fold_left over start (List.init d.count colour) in
  let r', g', b', a' = rgba img 0 0 in
  near "alpha" a a';
  near "red" (r /. a) r';
  near "green" (g /. a) g';
  near "blue" (b /. a) b'

(* [pixel x p] is pixel [x] of the page 3 wide and 1 high that [p] draws. *)
let pixel x p = rgba (render 3. 1. p) 0 x
let px x c = Picture.fill c (rect x 0. 1. 1.)
let bar x c = Picture.fill c (rect x 0. 2. 1.)
let half = Color.with_alpha 0.5

(* Levels of one pixel that [render] states: (name, colour drawn, level). *)
let nearest_levels =
  let grey g a = Color.v ~alpha:a g g g in
  [
    ("with straight alpha", half red, (255, 0, 0, 128));
    ( "the level nearest each component",
      grey (200.7 /. 255.) (100.8 /. 255.),
      (201, 201, 201, 101) );
    (* Premultiplied by an alpha of 153 levels, a grey of 31/153 is 31 levels
       exactly; straight, it is 51.67 levels. *)
    ( "the nearest level of a translucent colour, straight",
      grey (31. /. 153.) 0.6,
      (52, 52, 52, 153) );
  ]

(* Opacities over pixels: (name, picture, pixel column, colour). *)
let layers =
  [
    ( "a translucent fill fades by it",
      Picture.opacity 0.5 (px 0. (half red)),
      0,
      (255, 0, 0, 64) );
    ( "the overlap of a group shows its later part only",
      Picture.opacity 0.5 (Picture.group [ bar 0. red; bar 1. blue ]),
      1,
      (0, 0, 255, 128) );
    ( "each part of a group fades alike",
      Picture.opacity 0.5 (Picture.group [ bar 0. red; bar 1. blue ]),
      0,
      (255, 0, 0, 128) );
    ( "an opacity on each part lets the earlier show through",
      Picture.group
        [ Picture.opacity 0.5 (bar 0. red); Picture.opacity 0.5 (bar 1. blue) ],
      1,
      (85, 0, 170, 191) );
    ( "an opacity of 0 paints nothing",
      Picture.opacity 0. (px 0. red),
      0,
      (0, 0, 0, 0) );
  ]

(* Areas of the given widths side by side on a page one pixel high, each
   reaching under the given number of areas after it. *)
let gen_touching =
  let open Gen in
  let* n = int_range 1 6 and+ one_alpha = bool in
  let size = constant n in
  let+ widths = array ~size (float_range 2. 5.)
  and+ colors = array ~size gen_color
  and+ alphas = array ~size (float_range 0.1 1.)
  and+ under = array ~size (int_range 1 n) in
  let alpha k = if one_alpha then alphas.(0) else alphas.(k) in
  (widths, Array.mapi (fun k c -> Color.with_alpha (alpha k) c) colors, under)

(* Law: a pixel inside one area shows the area's colour alone. If the colours
   share one alpha, a pixel that two areas share has it too, so nothing of the
   backdrop shows through. *)
let touching_law (widths, colors, under) =
  let n = Array.length widths in
  let ends = Array.make (n + 1) 0. in
  Array.iteri (fun k w -> ends.(k + 1) <- ends.(k) +. w) widths;
  let span a b = rect ends.(a) 0. (ends.(b) -. ends.(a)) 1. in
  let page = Float.of_int (Float.to_int ends.(n)) in
  let img =
    render page 1.
      (Picture.touching colors
         ~alone:(fun k -> span k (k + 1))
         ~over:(fun k -> span k (Int.min n (k + 1 + under.(k)))))
  in
  let level v = Float.to_int (Float.round (255. *. v)) in
  let one_alpha =
    Array.for_all
      (fun c -> Float.equal (Color.alpha c) (Color.alpha colors.(0)))
      colors
  in
  cover "colours of one alpha" (n > 1 && one_alpha);
  cover "colours of several alphas" (not one_alpha);
  for x = 0 to Float.to_int page - 1 do
    let x0 = Float.of_int x in
    let inside k = ends.(k) <= x0 && x0 +. 1. <= ends.(k + 1) in
    let msg = Printf.sprintf "pixel %d" x in
    let r, g, b, a = rgba img 0 x in
    match List.find_opt inside (List.init n Fun.id) with
    | Some k ->
        let c = colors.(k) in
        let near m v v' = at_most ~msg:(msg ^ m) int ~than:1 (abs (v - v')) in
        near ", alpha" (level (Color.alpha c)) a;
        near ", red" (level (Color.r c)) r;
        near ", green" (level (Color.g c)) g;
        near ", blue" (level (Color.b c)) b
    | None ->
        if one_alpha then
          at_most ~msg:(msg ^ ", shared, alpha") int ~than:1
            (abs (a - level (Color.alpha colors.(0))))
  done

let compositing =
  group "compositing"
    [
      prop "areas that touch show their own colours, and no backdrop between"
        gen_touching touching_law;
      prop "fills composite source-over on encoded components"
        (Gen.pair gen_color gen_color)
        over_formula;
      prop "many translucent fills composite to within a level"
        ~examples:dense_ends gen_dense dense_within_a_level;
      test "source-over composites encoded components" (fun () ->
          equal color (128, 0, 128, 255)
            (pixel 0 (Picture.group [ px 0. blue; px 0. (half red) ])));
      test "shapes abutting across a pixel let a little of the backdrop through"
        (fun () ->
          (* Each covers half the pixel: the second takes half of what the first
             left, 1 - 0.5 * 0.5 of the colour. *)
          equal color (255, 0, 0, 191)
            (pixel 0
               (Picture.group
                  [
                    Picture.fill red (rect 0. 0. 0.5 1.);
                    Picture.fill red (rect 0.5 0. 0.5 1.);
                  ])));
      cases "an opacity composites its layer as one primitive:"
        ~id:(fun (n, _, _, _) -> n)
        layers
        (fun (_, p, x, c) -> equal color c (pixel x p));
    ]

(* Images *)

let image ?(box = Box2.v 0. 0. 1. 1.) shape values =
  Picture.image box (Nx.create Nx.uint8 shape values)

let images =
  group "images"
    [
      test "an image's first row lies along the top of its box" (fun () ->
          (* A red row over a blue one, on the upper half of a page 8 points
             high. *)
          let img =
            render 4. 8.
              (image ~box:(Box2.v 0. 4. 4. 4.) [| 2; 1; 3 |]
                 [| 255; 0; 0; 0; 0; 255 |])
          in
          equal (list color)
            [ (255, 0, 0, 255); (0, 0, 255, 255); (0, 0, 0, 0) ]
            [ rgba img 0 0; rgba img 3 0; rgba img 4 0 ]);
      test "an image of no width paints nothing" (fun () ->
          let flat =
            image ~box:(Box2.v 10.5 0. 0. 20.) [| 1; 1; 3 |] [| 255; 0; 0 |]
          in
          equal float_exact 0. (coverage (render 20. 20. flat)));
      test "a clip around a thin image leaves it as it is" (fun () ->
          (* The image is 5e-10 wide, on the centres of column 10, and lies
             inside the clip's box. *)
          let thin =
            image ~box:(Box2.v 10.5 0. 5e-10 20.) [| 1; 1; 3 |] [| 255; 0; 0 |]
          in
          same_image (render 20. 20. thin)
            (render 20. 20. (Picture.clip (rect 0. 0. 20. 20.) thin)));
      cases "an image shown huge turns colour at its pixels' boundary"
        ~id:Float.to_string [ 1e3; 2e9; 1e10 ] (fun w ->
          (* The boundary between the two columns lands on x = 10. *)
          let p = image ~box:(Box2.v 0. 0. 1. 1.) [| 1; 2; 1 |] [| 10; 200 |] in
          let img =
            render 20. 20.
              (Picture.transform
                 Affine.(translate (10. -. (w /. 2.)) 0. * scale w 20.)
                 p)
          in
          equal (array int)
            (Array.init 20 (fun x -> if x < 10 then 10 else 200))
            (Array.init 20 (fun x -> Nx.item [ 10; x; 0 ] img)));
      test "each cell takes its pixel, without interpolation" (fun () ->
          let p =
            image ~box:(Box2.v 0. 0. 4. 4.) [| 2; 2; 3 |]
              [| 255; 0; 0; 0; 255; 0; 0; 0; 255; 10; 20; 30 |]
          in
          let img = render 4. 4. p in
          equal (list color)
            [
              (255, 0, 0, 255);
              (0, 255, 0, 255);
              (0, 0, 255, 255);
              (10, 20, 30, 255);
            ]
            [ rgba img 1 1; rgba img 0 3; rgba img 3 0; rgba img 2 2 ]);
      test "grey images are grey and opaque" (fun () ->
          equal color (77, 77, 77, 255)
            (rgba (render 1. 1. (image [| 1; 1; 1 |] [| 77 |])) 0 0));
      test "RGBA images keep their straight alpha" (fun () ->
          equal color (200, 100, 50, 128)
            (rgba
               (render 1. 1. (image [| 1; 1; 4 |] [| 200; 100; 50; 128 |]))
               0 0));
      test "a cell holds its left and top edges" (fun () ->
          (* Two cells over 3 pixels meet at 1.5, the centre of pixel 1. *)
          let across =
            render 3. 1.
              (image ~box:(Box2.v 0. 0. 3. 1.) [| 1; 2; 1 |] [| 0; 255 |])
          and down =
            render 1. 3.
              (image ~box:(Box2.v 0. 0. 1. 3.) [| 2; 1; 1 |] [| 0; 255 |])
          in
          equal (pair color color)
            ((255, 255, 255, 255), (255, 255, 255, 255))
            (rgba across 0 1, rgba down 1 0));
      test "the last row and column hold their bottom and right edges"
        (fun () ->
          (* The box ends at the centre of pixel (1, 1). *)
          let img =
            render 3. 3.
              (image ~box:(Box2.v 0. 1.5 1.5 1.5) [| 1; 1; 1 |] [| 255 |])
          in
          equal (pair color color)
            ((255, 255, 255, 255), (0, 0, 0, 0))
            (rgba img 1 1, rgba img 2 2));
      test "an image paints only the pixels whose centres it covers" (fun () ->
          (* Centres 0.5 and 1.5 from the top left corner lie within 0.25 to
             2.25 of it, those 2.5 from it do not. *)
          let img =
            render 10. 10.
              (image ~box:(Box2.v 0.25 7.75 2. 2.) [| 1; 1; 3 |]
                 [| 255; 255; 255 |])
          in
          equal (list int) [ 255; 255; 0; 0; 0 ]
            (List.map
               (fun (y, x) -> alpha img y x)
               [ (0, 0); (1, 1); (2, 1); (1, 2); (2, 2) ]));
      test "an image shown smaller than its pixels averages them" (fun () ->
          (* Its 16 samples fall on 8 black and 8 white pixels: the mean, 127.5,
             lies halfway between two levels. *)
          let px =
            Nx.init Nx.uint8 [| 4; 4; 1 |] (fun i ->
                if (i.(0) + i.(1)) mod 2 = 0 then 0 else 255)
          in
          let r, _, _, _ =
            rgba (render 1. 1. (Picture.image (Box2.v 0. 0. 1. 1.) px)) 0 0
          in
          mem int r [ 127; 128 ]);
      test "a pixel averages at most 4 by 4 image pixels" (fun () ->
          (* Eight columns in one pixel: 4 samples a row, at columns 1, 3, 5 and
             7, all white, where all eight average to grey. *)
          let px =
            Nx.init Nx.uint8 [| 8; 8; 1 |] (fun i ->
                if i.(1) mod 2 = 1 then 255 else 0)
          in
          equal color (255, 255, 255, 255)
            (rgba (render 1. 1. (Picture.image (Box2.v 0. 0. 1. 1.) px)) 0 0));
      cases "a centre on a line between pixels takes the later on any page"
        ~id:fst
        [
          ( "1.3e8 from the image's origin",
            ( Picture.transform
                (Affine.translate 134217727.83333333 0.)
                (image
                   ~box:(Box2.v (-134217728.) 0. 2. 1.)
                   [| 1; 6; 1 |]
                   [| 0; 40; 80; 120; 160; 200 |]),
              0 ) );
          ( "8.4e6 out and back",
            ( Picture.transform
                (Affine.translate 8388605.2102011601 0.)
                (Picture.transform
                   (Affine.translate (-8388603.3768678261) 0.)
                   (image ~box:(Box2.v (-1.) 0. 2. 1.) [| 1; 6; 1 |]
                      [| 0; 40; 80; 120; 160; 200 |])),
              1 ) );
        ]
        (fun (_, (p, x)) ->
          (* Six columns over 2 pixels take 3 samples a pixel, at sixths of it,
             and the lines between columns lie on the three samples of pixel
             [x], to within the rounding of their position. Each sample takes
             the later column, so the pixel averages columns 1, 2 and 3, 80; the
             earlier ones would give 40. Moved by 8 pixels the lines round
             apart, and land alike. The image lies along the page's bottom
             row. *)
          let moved =
            render 36. 36. (Picture.transform (Affine.translate 8. 8.) p)
          in
          equal (pair color color)
            ((80, 80, 80, 255), (80, 80, 80, 255))
            (rgba (render 20. 20. p) 19 x, rgba moved 27 (x + 8)));
      cases "a centre just off a line between pixels falls on its own side"
        ~id:fst
        [
          ( "of a boundary between two image pixels",
            ( image
                ~box:(Box2.v (-0.5 +. 1e-12) 0. 2. 1.)
                [| 1; 2; 1 |] [| 10; 200 |],
              (10, 10, 10, 255) ) );
          ( "of the edge of the image",
            ( image ~box:(Box2.v (0.5 +. 1e-12) 0. 1. 1.) [| 1; 1; 1 |] [| 10 |],
              (0, 0, 0, 0) ) );
        ]
        (fun (_, (p, expected)) ->
          (* The centre 0.5 lies 1e-12 before the line, twenty times the
             rounding [2^-46 r] that the interface allows: [r] is about 3.5 on a
             page 1 pixel wide. *)
          equal color expected (rgba (render 1. 1. p) 0 0));
      test "an image wider than the floats shows each pixel over its share"
        (fun () ->
          (* A box 2e308 wide, mapped onto the 20 pixels of the page: each of
             its 4 pixels covers 5 of them. *)
          let px = Nx.init Nx.uint8 [| 1; 4; 1 |] (fun i -> 60 * i.(1)) in
          let box = Box2.of_pts (P2.v (-1e308) 0.) (P2.v 1e308 1.) in
          let img =
            render 20. 1.
              (Picture.transform
                 Affine.(translate 10. 0. * scale 1e-307 1.)
                 (Picture.image box px))
          in
          equal (array int)
            (Array.init 20 (fun j -> 60 * (j / 5)))
            (Array.init 20 (fun j ->
                 let r, _, _, _ = rgba img 0 j in
                 r)));
      test "a turned image wider than the floats paints its band" (fun () ->
          (* The band of y in [0, 1], 10 pixels wide, through (50, 50) at 45
             degrees. Pixel (37, 51) has its centre at (0.99, 0.78) in the
             image, under the middle of its 3 columns, in row 0, the upper; the
             upper left and lower right corners of the page are off the band. *)
          let box = Box2.of_pts (P2.v (-1e308) 0.) (P2.v 1e308 1.) in
          let img =
            render 100. 100.
              (Picture.transform
                 Affine.(
                   translate 50. 50. * rotate (Float.pi /. 4.) * scale 10. 10.)
                 (Picture.image box Vg_corpus.tensor))
          in
          equal color (40, 60, 80, 100) (rgba img 37 51);
          equal (pair int int) (0, 0) (alpha img 0 0, alpha img 99 99));
      test "a view of a tensor is read as its elements" (fun () ->
          let px =
            Nx.init Nx.uint8 [| 3; 2; 3 |] (fun i ->
                (i.(0) * 70) + (i.(1) * 30) + (i.(2) * 9))
          in
          let view = Nx.transpose ~axes:[ 1; 0; 2 ] px in
          let draw px = render 6. 4. (Picture.image (Box2.v 0. 0. 6. 4.) px) in
          same_image (draw (Nx.copy view)) (draw view));
    ]

(* Stamps *)

(* [restyle ?fill ?stroke k p] is [p] with the colours of its fills and glyphs
   replaced by [fill], those of its strokes by [stroke], and its pens divided by
   [k]: what a stamp draws for an instance of scale [k]. *)
let rec restyle ?fill ?stroke k (p : Picture.t) =
  let go = restyle ?fill ?stroke k in
  let pick c = Option.value ~default:c in
  match p with
  | Empty | Image _ -> p
  | Fill { rule; color; path } -> Picture.fill ~rule (pick color fill) path
  | Glyphs { color; at; run } -> Picture.glyphs (pick color fill) at run
  | Stroke { stroke = s; color; path } ->
      let pen =
        Stroke.v ~cap:(Stroke.cap s) ~join:(Stroke.join s)
          ~miter_limit:(Stroke.miter_limit s)
          ~dash:(List.map (fun d -> d /. k) (Stroke.dash s))
          ~dash_offset:(Stroke.dash_offset s /. k)
          (Stroke.width s /. k)
      in
      Picture.stroke pen (pick color stroke) path
  | Group ps -> Picture.group (List.map go ps)
  | Clip { rule; path; picture } -> Picture.clip ~rule path (go picture)
  | Transform { m; picture } -> Picture.transform m (go picture)
  | Opacity { opacity; picture } -> Picture.opacity opacity (go picture)
  | Tag { picture; _ } -> go picture
  | Stamp { picture; xs; ys; scales; fills; strokes } ->
      Picture.stamp ?fills ?strokes ?scales xs ys (go picture)

(* [instances s] is the group of the instances of the stamp [s], each built with
   [restyle] and placed by a transform. *)
let instances (s : Picture.t) =
  match s with
  | Stamp { picture; xs; ys; scales; fills; strokes } ->
      let at a i = Option.map (fun a -> a.(i)) a in
      Picture.group
        (List.init (Array.length xs) (fun i ->
             let k = Option.value ~default:1. (at scales i) in
             Picture.transform
               Affine.(translate xs.(i) ys.(i) * scale k k)
               (restyle ?fill:(at fills i) ?stroke:(at strokes i) k picture)))
  | Empty -> Picture.empty
  | p -> failf "not a stamp: %a" Picture.pp p

(* Lines between image pixels *)

(* A pixel centre off a line between two of an image's pixels by less than the
   interface's bound may fall on either side of it, which side changing with the
   picture's place on the page (Hugin_vg_raster's accuracy). [near_lines] finds
   such centres, and those near an image's edge, by mapping each back through
   its image's inverse in floats, within [line_slack r], [2^6] times that
   bound. *)
let line_slack = 0x1p-40

(* [holds_stamp p] is [true] iff a stamp is within [p]. *)
let rec holds_stamp (p : Picture.t) =
  match p with
  | Stamp _ -> true
  | Group ps -> List.exists holds_stamp ps
  | Clip { picture; _ }
  | Transform { picture; _ }
  | Opacity { picture; _ }
  | Tag { picture; _ } ->
      holds_stamp picture
  | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ -> false

(* [near_lines ~w ~h p] is the pixels of a page [w] by [h] pixels at density 1,
   by row, with a centre near a line of an image of [p], and for each image's
   tensor met, its lines that a centre is near: [cols.(j)] and [rows.(i)] for
   the line before column [j] and row [i]. Instances of stamps are placed as the
   interface says: at their positions rounded to a quarter pixel if the stamp's
   picture holds no stamp, and at their positions otherwise. *)
let near_lines ~w ~h p =
  let exempt = Array.make (w * h) false in
  let found = ref [] in
  let lines pixels =
    match List.find_opt (fun (q, _, _) -> q == pixels) !found with
    | Some (_, cols, rows) -> (cols, rows)
    | None ->
        let s = Nx.shape pixels in
        let cols = Array.make (s.(1) + 1) false
        and rows = Array.make (s.(0) + 1) false in
        found := (pixels, cols, rows) :: !found;
        (cols, rows)
  in
  let reach a b = Float.max (Float.abs a) (Float.abs b) in
  (* The interface's [T]: the terms the translation of [m * m'] sums. *)
  let terms (m : Affine.t) (m' : Affine.t) =
    Float.max
      (Float.abs (m.xx *. m'.x0) +. Float.abs (m.xy *. m'.y0) +. Float.abs m.x0)
      (Float.abs (m.yx *. m'.x0) +. Float.abs (m.yy *. m'.y0) +. Float.abs m.y0)
  in
  let image (m : Affine.t) ~far ~wide box pixels =
    match Affine.invert m with
    | None -> ()
    | Some n ->
        let s = Nx.shape pixels in
        let rows = s.(0) and cols = s.(1) in
        let near_cols, near_rows = lines pixels in
        let k = Float.max (reach m.xx m.yx) (reach m.xy m.yy) in
        let ad = m.xx /. k *. (m.yy /. k) and bc = m.xy /. k *. (m.yx /. k) in
        let c = (Float.abs ad +. Float.abs bc) /. Float.abs (ad -. bc) in
        let x0 = Box2.minx box and x1 = Box2.maxx box in
        let y0 = Box2.miny box and y1 = Box2.maxy box in
        let bx =
          line_slack
          *. (((Float.abs n.xx +. Float.abs n.xy) *. (wide +. far))
             +. (c *. reach x0 x1))
        and by =
          line_slack
          *. (((Float.abs n.yx +. Float.abs n.yy) *. (wide +. far))
             +. (c *. reach y0 y1))
        in
        let corners =
          List.map
            (fun (x, y) -> P2.transform m (P2.v x y))
            [ (x0, y0); (x1, y0); (x1, y1); (x0, y1) ]
        in
        let lo f =
          List.fold_left (fun a q -> Float.min a (f q)) infinity corners
        and hi f =
          List.fold_left (fun a q -> Float.max a (f q)) neg_infinity corners
        in
        let clamp n v =
          Float.to_int (Float.max 0. (Float.min (Float.of_int n) v))
        in
        let px0 = clamp w (Float.floor (lo P2.x) -. 1.)
        and px1 = clamp w (Float.ceil (hi P2.x) +. 1.) in
        let py0 = clamp h (Float.floor (lo P2.y) -. 1.)
        and py1 = clamp h (Float.ceil (hi P2.y) +. 1.) in
        (* The samples per axis, as the interface says. *)
        let bw = x1 -. x0 and bh = y1 -. y0 in
        let ratio =
          Float.max
            (Float.of_int cols
            /. Float.max 1. (Float.hypot (m.xx *. bw) (m.yx *. bw)))
            (Float.of_int rows
            /. Float.max 1. (Float.hypot (m.xy *. bh) (m.yy *. bh)))
        in
        let ks =
          Int.max 1
            (Int.min Hugin_vg_raster.image_samples
               (Float.to_int (Float.ceil ratio)))
        in
        (* [mark marks u lo side n b] marks the lines of [n] cells over [side]
           from [lo] within [b] of [u], and is [true] iff there is one. *)
        let mark marks u lo side n b =
          let per = side /. Float.of_int n in
          let first = Float.ceil ((u -. b -. lo) /. per)
          and last = Float.floor ((u +. b -. lo) /. per) in
          (* Ends past the floats are kept: a pixel thinner than the floats can
             measure has every line within [b]. *)
          let first = Float.max 0. first
          and last = Float.min (Float.of_int n) last in
          if Float.is_nan first || Float.is_nan last || first > last then false
          else begin
            for l = Float.to_int first to Float.to_int last do
              marks.(l) <- true
            done;
            true
          end
        in
        for py = py0 to py1 - 1 do
          for px = px0 to px1 - 1 do
            for j = 0 to ks - 1 do
              for i = 0 to ks - 1 do
                let dx =
                  Float.of_int px +. ((Float.of_int i +. 0.5) /. Float.of_int ks)
                in
                let dy =
                  Float.of_int py +. ((Float.of_int j +. 0.5) /. Float.of_int ks)
                in
                let ux = (n.xx *. dx) +. (n.xy *. dy) +. n.x0 in
                let uy = (n.yx *. dx) +. (n.yy *. dy) +. n.y0 in
                let on_x = ux >= x0 -. bx && ux <= x1 +. bx in
                let on_y = uy >= y0 -. by && uy <= y1 +. by in
                let near_x = on_y && mark near_cols ux x0 bw cols bx in
                let near_y = on_x && mark near_rows uy y0 bh rows by in
                if near_x || near_y then exempt.((py * w) + px) <- true
              done
            done
          done
        done
  in
  let rec go m ~far ~wide (p : Picture.t) =
    match p with
    | Empty | Fill _ | Stroke _ | Glyphs _ -> ()
    | Image { box; pixels } -> image m ~far ~wide box pixels
    | Group ps -> List.iter (go m ~far ~wide) ps
    | Clip { picture; _ } | Opacity { picture; _ } | Tag { picture; _ } ->
        go m ~far ~wide picture
    | Transform { m = m'; picture } ->
        go Affine.(m * m') ~far:(Float.max far (terms m m')) ~wide picture
    | Stamp { picture; xs; ys; scales; _ } ->
        let lin = Affine.linear m in
        let q v =
          if holds_stamp picture then v else Float.round (v *. 4.) /. 4.
        in
        Array.iteri
          (fun i x ->
            let y = ys.(i) in
            let s = match scales with None -> 1. | Some a -> a.(i) in
            let dx = (m.xx *. x) +. (m.xy *. y) +. m.x0 in
            let dy = (m.yx *. x) +. (m.yy *. y) +. m.y0 in
            if
              s > 0. && Float.is_finite s
              && Float.abs dx < 1e15
              && Float.abs dy < 1e15
            then
              let at = Affine.translate (q dx) (q dy) in
              let inner = Affine.(lin * scale s s) in
              let extent =
                match Picture.bounds (Picture.transform inner picture) with
                | None -> 0.
                | Some b ->
                    Float.max
                      (reach (Box2.minx b) (Box2.maxx b))
                      (reach (Box2.miny b) (Box2.maxy b))
              in
              go
                Affine.(at * inner)
                ~far:(Float.max far (terms at inner))
                ~wide:(wide +. 0x1p18 +. (2. *. extent))
                picture)
          xs
  in
  go Affine.id ~far:0. ~wide:(2. *. Float.of_int (Int.max w h)) p;
  (exempt, !found)

(* [joined found p] is [p] with the pixels on either side of each line that
   [near_lines] found given one colour, the first's: which of them a centre near
   the line takes then does not show. *)
let joined found p =
  let first marks n =
    let r = Array.make n 0 in
    for i = 1 to n - 1 do
      r.(i) <- (if marks.(i) then r.(i - 1) else i)
    done;
    r
  in
  let join pixels cols rows =
    let s = Nx.shape pixels in
    let c = first cols s.(1) and r = first rows s.(0) in
    Nx.init Nx.uint8 s (fun i -> Nx.item [ r.(i.(0)); c.(i.(1)); i.(2) ] pixels)
  in
  let rec go (p : Picture.t) =
    match p with
    | Empty | Fill _ | Stroke _ | Glyphs _ -> p
    | Image { box; pixels } -> (
        match List.find_opt (fun (q, _, _) -> q == pixels) found with
        | Some (_, cols, rows) -> Picture.image box (join pixels cols rows)
        | None -> p)
    | Group ps -> Picture.group (List.map go ps)
    | Clip { rule; path; picture } -> Picture.clip ~rule path (go picture)
    | Transform { m; picture } -> Picture.transform m (go picture)
    | Opacity { opacity; picture } -> Picture.opacity opacity (go picture)
    | Stamp { picture; xs; ys; scales; fills; strokes } ->
        Picture.stamp ?fills ?strokes ?scales xs ys (go picture)
    | Tag { tag; picture } -> Picture.tag tag (go picture)
  in
  go p

(* [differing keep a b] is the pixels that [keep] selects, by row and column,
   where [a] and [b] differ by more than a level, with their colours. *)
let differing keep a b =
  let s = Nx.shape a in
  let pa = Nx.to_array a and pb = Nx.to_array b in
  let color p o = (p.(o), p.(o + 1), p.(o + 2), p.(o + 3)) in
  let out = ref [] in
  for y = s.(0) - 1 downto 0 do
    for x = s.(1) - 1 downto 0 do
      let o = ((y * s.(1)) + x) * 4 in
      let d = ref 0 in
      for c = 0 to 3 do
        d := Int.max !d (abs (pa.(o + c) - pb.(o + c)))
      done;
      if !d > 1 && keep y x then
        out := ((y, x), (color pa o, color pb o)) :: !out
    done
  done;
  !out

let pixel_diffs = list (pair (pair int int) (pair color color))

(* [agree_off_lines ~w ~h p draw] checks that the two images [draw q] gives
   agree within a level for [q] being [p], at every pixel without a centre near
   a line between an image's pixels, and for [q] being [p] with the pixels on
   either side of such lines joined, at the others. *)
let agree_off_lines ~w ~h p draw =
  let exempt, found = near_lines ~w ~h p in
  cover "a centre near a line of an image" (Array.exists Fun.id exempt);
  let a, b = draw p in
  equal (array int) (Nx.shape a) (Nx.shape b);
  equal pixel_diffs [] (differing (fun y x -> not exempt.((y * w) + x)) a b);
  if Array.exists Fun.id exempt then begin
    let a, b = draw (joined found p) in
    equal pixel_diffs [] (differing (fun y x -> exempt.((y * w) + x)) a b)
  end

(* Stamps of up to four instances of a generated picture on the quarter-pixel
   grid, where [instances] places them as the stamp does. A stamp nested in the
   picture stays one in [instances], and rounds its positions alike. *)
let gen_stamp =
  let open Gen in
  let quarter = map (fun k -> Float.of_int k /. 4.) (int_range 0 240) in
  let stamp =
    let* n = int_range 1 4 in
    let each g = array ~size:(constant n) g in
    let+ xs = each quarter
    and+ ys = each quarter
    and+ fills = option (each gen_color)
    and+ strokes = option (each gen_color)
    and+ scales = option (each (of_list [ 0.5; 1.; 2.; 3. ]))
    and+ p = Vg_corpus.gen_picture in
    Picture.stamp ?fills ?strokes ?scales xs ys p
  in
  with_pp Picture.pp stamp

(* Shrunk instances of an opacity, whose pens their transforms grow. *)
let shrunk_opacities =
  let ring w r = Picture.stroke (Stroke.v w) red (Path.circle (P2.v 0. 0.) r) in
  let dot = Picture.fill blue (Path.circle (P2.v 0. 0.) 3.) in
  List.map
    (fun p ->
      Picture.stamp ~scales:[| 0.1 |] [| 10. |] [| 10. |]
        (Picture.opacity 0.5 p))
    [
      ring 4. 5.;
      Picture.transform (Affine.scale 10. 10.) (ring 0.4 0.5);
      Picture.group [ dot; ring 4. 5. ];
      Picture.group [ ring 4. 5.; dot ];
    ]

let marker =
  let disc = Path.circle (P2.v 0. 0.) 3. in
  Picture.group
    [
      Picture.fill (Color.v 0.2 0.4 0.8) disc;
      Picture.stroke (Stroke.v 1.) (Color.v ~alpha:0.8 0.9 0.1 0.1) disc;
    ]

let quarter v = Float.round (v *. 4.) /. 4.
let ring w = Picture.stroke (Stroke.v w) red (Path.circle (P2.v 0. 0.) 5.)

(* Factors of scales each with an inverse, two of which compose to a map without
   one, under which a picture paints nothing. *)
let lost_maps = [ ("an underflow to zero", 1e-200); ("an overflow", 1e200) ]

(* Instances of a fill whose whole-pixel coverage a clip cuts to a sliver: a
   product of coverage and clip below a two-thousandth, which adds up to a level
   over the instances. *)
let sliver =
  let n = 8 in
  let origin = Array.make n 0. in
  Picture.stamp origin origin
    (Picture.clip (rect 1.98 9.98 1. 1.) (solid 3. 12.))

(* A stroked circle of the smallest normal radius, at a scale that rounds the
   coordinates of its path: its stroke is that of the group's instance. *)
let tiny_circle =
  Picture.stamp ~scales:[| 0.5 |] [| 0. |] [| 0. |]
    (Picture.stroke
       (Stroke.v ~cap:`Butt ~join:`Miter 1.)
       red
       (Path.circle (P2.v 0. 0.) Float.min_float))

(* An image turned half a turn whose edge lies on a row of pixel centres:
   rounding in the composed maps must not decide whether that row is painted. *)
let image_on_centres =
  let pixels =
    Nx.init Nx.uint8 [| 2; 3; 4 |] (fun i ->
        (40 * i.(1)) + (90 * i.(0)) + (20 * i.(2)))
  in
  Picture.stamp [| 13.75 |] [| 19.5 |]
    (Picture.transform
       Affine.(translate 0. (-5.) * rotate Float.pi)
       (Picture.image (Box2.v (-9.) (-5.) 14. 16.) pixels))

(* Fills that overlap within an opacity within a clip whose edge crosses pixels:
   the layer is clipped once, as one primitive. *)
let clipped_opacity =
  Picture.stamp [| 0. |] [| 0. |]
    (Picture.clip
       (Path.circle (P2.v 2. 2.) 1.5)
       (Picture.opacity 0.5 (Picture.group [ solid 4. 4.; solid 4. 4. ])))

(* A clip whose box a stroke meets at the instance's scale, with the pen the
   stamp keeps, and misses at scale 1. *)
let pen_meets_clip =
  Picture.stamp ~scales:[| 0.5 |] [| 0. |] [| 0. |]
    (Picture.clip (rect 0. 0. 1. 1.)
       (Picture.stroke (Stroke.v ~cap:`Butt 2.) red
          (Path.close (segment 0. 2.5 0. 3.5))))

(* A dash whose run of points closer than a twentieth of a pixel starts inside
   the pen's reach of the page, and which ends with a short turn: the page cuts
   the dash where a tile does not, and which points survive must not depend on
   the cut. *)
let dash_points_survive =
  let n = 701 in
  let x i = -10.96 +. (0.04 *. Float.of_int i) in
  let xs =
    Array.concat [ [| -30. |]; Array.init n x; [| x (n - 1) +. 0.02 |] ]
  in
  let ys = Array.make (n + 2) 30. in
  ys.(n + 1) <- 30.04;
  Picture.stamp [| 0. |] [| 0. |]
    (Picture.stroke
       (Stroke.v ~cap:`Butt ~join:`Round ~dash:[ 1000.; 1. ] 20.)
       red (Path.polyline xs ys))

(* An image narrower than a pixel, turned half a turn. *)
let thin_image =
  let pixels =
    Nx.init Nx.uint8 [| 2; 3; 4 |] (fun i ->
        (40 * i.(1)) + (90 * i.(0)) + (20 * i.(2)))
  in
  Picture.stamp ~scales:[| 0.5 |] [| 2.5 |] [| 8.25 |]
    (Picture.transform (Affine.rotate Float.pi)
       (Picture.stamp [| 0. |] [| 0. |]
          (Picture.image (Box2.v 0. 0. 1.90735e-06 16.) pixels)))

(* An opacity over a clip whose box a turned fill's box touches along a side. *)
let touching_clip =
  Picture.stamp ~scales:[| 0.5; 0.5; 0.5 |] [| 0.; 2.25; 0. |] [| 0.; 0.; 0. |]
    (Picture.opacity 0.5
       (Picture.clip (rect 0. 0. 1. 1.)
          (Picture.transform
             Affine.(translate 0. 2.78947 * rotate Float.pi)
             (Picture.fill red (rect 0. 1.9443 1. 1.)))))

(* The same stroke under an opacity, whose layer must hold what it paints. *)
let opacity_pen_meets_clip =
  match pen_meets_clip with
  | Stamp { picture; xs; ys; scales; _ } ->
      Picture.stamp ?scales xs ys (Picture.opacity 0.5 picture)
  | p -> p

(* A nested stamp whose fill ends above the page at its position, and reaches
   the first row of pixels at that position rounded to a quarter pixel. *)
let rounded_onto_page =
  Picture.stamp [| 0. |] [| 0. |]
    (Picture.stamp [| 0. |] [| -0.1 |]
       (Picture.fill red (rect 0. (-1.) 5. 1.05)))

(* Dashes whose square caps reach the page from just past where the walk of
   their segment on the page stops, a pixel past the page's projection, and
   within a twentieth of a pixel of it: they start or end there on the page as
   on a tile, though the walk stops at no point of the path. *)
let dashes_past_the_walk =
  let dashed w = Stroke.v ~cap:`Square ~join:`Miter ~dash:[ 3.; 1. ] w in
  let black = Array.make 4 Color.black in
  [
    Picture.stamp ~strokes:black [| 0.; 0.; 13.5; 0. |] [| 0.; 0.; 1.5; 0. |]
      (Picture.stroke (dashed 4.) Color.black
         (Path.circle (P2.v 56.1682 0.) 18.0767));
    Picture.stamp ~fills:black [| 0.; 0.; 0.; 0. |] [| 0.; 0.; 0.; 0. |]
      (Picture.stroke (dashed 2.) Color.black
         (Path.close
            (Path.polyline
               [| -17.8478; 3.9758; 3.9758; -17.8478 |]
               [| 0.; 0.; 17.2422; 17.2422 |])));
  ]

let stamps =
  group "stamps"
    [
      prop "a stamp draws the group of its instances"
        ~examples:
          (Picture.stamp [| 0. |] [| 0. |] apart
          :: sliver :: tiny_circle :: image_on_centres :: pen_meets_clip
          :: rounded_onto_page :: clipped_opacity :: opacity_pen_meets_clip
          :: dash_points_survive :: thin_image :: touching_clip
          :: (shrunk_opacities @ dashes_past_the_walk)) gen_stamp (fun s ->
          (* Instances and the group map their images through maps that round
             apart. *)
          agree_off_lines ~w:60 ~h:60 s (fun s ->
              (render 60. 60. (instances s), render 60. 60. s)));
      test "a stamp within a stamp is clipped at its own scale" (fun () ->
          (* At scale 1 the ink of the line spans 10 to 38 and misses the clip,
             which ends at 8. At a quarter, with the same pen, it spans -8 to 20
             and covers the clip, which spans -2 to 2. *)
          let line =
            Picture.stroke (Stroke.v 28.) red
              (Path.polyline [| 24.; 24. |] [| -80.; 80. |])
          in
          let p = Picture.clip (rect (-8.) (-8.) 16. 16.) line in
          let inner = Picture.stamp ~scales:[| 0.25 |] [| 0. |] [| 0. |] p in
          same_image
            (render 60. 60. (Picture.fill red (rect 28. 28. 4. 4.)))
            (render 60. 60. (Picture.stamp [| 30. |] [| 30. |] inner)));
      test "a stamp under a clip draws the group of its instances under it"
        (fun () ->
          (* The second fill of the instance at (5, 5) misses the clip's box,
             and the first meets it. *)
          let s =
            Picture.stamp [| 5.; 12. |] [| 5.; 1. |]
              (Picture.group
                 [ solid 2. 2.; Picture.fill blue (rect 0. 2.6 2. 0.4) ])
          in
          let under p = render 20. 20. (Picture.clip (rect 0. 0. 20. 7.5) p) in
          same_image ~within:1 (under (instances s)) (under s));
      prop "an instance is drawn at its position rounded to a quarter pixel"
        (Gen.pair (gen_in 5. 15.) (gen_in 5. 15.))
        (fun (x, y) ->
          same_image ~within:1
            (render 20. 20.
               (Picture.transform
                  (Affine.translate (quarter x) (quarter y))
                  marker))
            (render 20. 20. (Picture.stamp [| x |] [| y |] marker)));
      prop
        "a nested instance is drawn at its position rounded to a quarter pixel"
        Gen.(
          pair
            (pair (gen_in 2. 8.) (gen_in 2. 8.))
            (pair (gen_in 2. 7.) (gen_in 2. 7.)))
        (fun ((x, y), (x', y')) ->
          same_image ~within:1
            (render 20. 20.
               (Picture.transform
                  (Affine.translate (quarter (x +. x')) (quarter (y +. y')))
                  marker))
            (render 20. 20.
               (Picture.stamp [| x |] [| y |]
                  (Picture.stamp [| x' |] [| y' |] marker))));
      test "instances at non-finite or far positions are skipped" (fun () ->
          let p =
            Picture.stamp
              [| Float.nan; 1e300; infinity; 10. |]
              [| 0.; 0.; 0.; 10. |] marker
          in
          same_image
            (render 20. 20.
               (Picture.transform (Affine.translate 10. 10.) marker))
            (render 20. 20. p));
      test "an instance scaled to a point keeps its pen" (fun () ->
          let img =
            render 20. 20.
              (Picture.stamp ~scales:[| 1e-305 |] [| 10. |] [| 10. |] (ring 4.))
          in
          area ~arc:(4. *. Float.pi) ~box:(4., 4.) (4. *. Float.pi)
            (coverage img));
      test "an instance whose map has no inverse paints nothing" (fun () ->
          let p =
            Picture.stamp ~scales:[| 1e-310 |] [| 10. |] [| 10. |] (ring 4.)
          in
          equal float_exact 0. (coverage (render 20. 20. p)));
      test "an outlined square shrunk below a pixel keeps its outline"
        (fun () ->
          let square =
            Picture.stroke
              (Stroke.v ~cap:`Butt ~join:`Miter 2.)
              red (rect (-5.) (-5.) 10. 10.)
          in
          let img =
            render 20. 20.
              (Picture.stamp ~scales:[| 0.001 |] [| 10. |] [| 10. |] square)
          in
          (* A square of side 0.01 stroked 2 wide with mitred corners. *)
          area ~box:(2.01, 2.01) (2.01 *. 2.01) (coverage img));
      test "a shrunk instance whose pen alone reaches the page is drawn"
        (fun () ->
          (* A ring of radius 0.25 half a pixel left of the page, whose pen
             reaches 0.25 into it. *)
          let p =
            Picture.stamp ~scales:[| 0.1 |] [| -0.5 |] [| 10. |]
              (Picture.stroke (Stroke.v 1.) red (Path.circle (P2.v 0. 0.) 2.5))
          in
          greater float_exact ~than:0. (coverage (render 20. 20. p)));
      cases "an instance holding a stroke that paints nothing is drawn" ~id:fst
        lost_maps (fun (_, k) ->
          let lost = Picture.transform (Affine.scale k k) in
          let s =
            Picture.stamp ~scales:[| 1.; 2. |] [| 5.; 12. |] [| 5.; 12. |]
              (Picture.group [ solid 2. 2.; lost (lost (ring 1.)) ])
          in
          same_image ~within:1 (render 20. 20. (instances s)) (render 20. 20. s));
    ]

(* Transforms *)

let gen_map =
  let open Gen in
  let k = gen_in (-1.5) 1.5 in
  with_pp Affine.pp
    (let+ xx = k and+ yx = k and+ xy = k and+ yy = k in
     { Affine.xx; yx; xy; yy; x0 = 15.; y0 = 15. })

let transforms =
  group "transforms"
    [
      prop "a transform draws a fill as the fill of the mapped path"
        (Gen.pair gen_map (Gen.pair gen_rule gen_area))
        (fun (m, (rule, q)) ->
          let q = Path.transform (Affine.translate (-15.) (-15.)) q in
          same_image ~within:1
            (render 30. 30. (Picture.fill ~rule red (Path.transform m q)))
            (render 30. 30. (Picture.transform m (Picture.fill ~rule red q))));
      test "an image under a translation is drawn where it puts it" (fun () ->
          let px =
            Nx.init Nx.uint8 [| 2; 2; 3 |] (fun i ->
                (i.(0) * 100) + (i.(1) * 50) + (i.(2) * 30))
          in
          same_image
            (render 20. 20. (Picture.image (Box2.v 4.5 3.25 8. 8.) px))
            (render 20. 20.
               (Picture.transform
                  (Affine.translate 3.5 2.25)
                  (Picture.image (Box2.v 1. 1. 8. 8.) px))));
      cases "transforms whose composition overflows or underflows paint nothing"
        ~id:fst
        [ ("overflows", 1e200); ("underflows", 1e-200) ]
        (fun (_, k) ->
          let twice p =
            Picture.transform (Affine.scale k k)
              (Picture.transform (Affine.scale k k) p)
          in
          equal float_exact 0.
            (coverage
               (render 20. 20.
                  (twice (Picture.fill red (rect 0. 0. 1e300 1e300))))));
      cases "a picture beyond the range of floats paints nothing"
        ~id:(Format.asprintf "%a" Picture.pp) Vg_corpus.extremes (fun p ->
          equal float_exact 0. (coverage (render 20. 20. p)));
      cases "a pen beyond the range of floats paints nothing" ~id:fst
        (let disc = Path.circle (P2.v 0. 0.) 2. in
         [
           ( "a width magnified past the range",
             Picture.transform (Affine.scale 1e300 1e300)
               (Picture.stroke (Stroke.v 1e300) red disc) );
           ( "dashes an instance's scale lengthens past the range",
             Picture.stamp ~scales:[| 1e-307 |] [| 10. |] [| 10. |]
               (Picture.stroke (Stroke.v ~dash:[ 1e3; 1. ] 1.) red disc) );
         ])
        (fun (_, p) -> equal float_exact 0. (coverage (render 20. 20. p)));
      cases "a pen keeps its width" ~id:(Printf.sprintf "under a scale of %g")
        [ 1e-170; 1e170 ] (fun k ->
          (* A line 10 wide across the page, drawn in units of [1 /. k]. *)
          let line u =
            Picture.stroke
              (Stroke.v ~cap:`Butt (10. *. u))
              red
              (segment 0. (10. *. u) (20. *. u) (10. *. u))
          in
          same_image
            (render 20. 20. (line 1.))
            (render 20. 20.
               (Picture.transform (Affine.scale k k) (line (1. /. k)))));
      cases "dashes keep their lengths"
        ~id:(Printf.sprintf "under a scale of 2^%d") [ -1020; -170; 170; 1023 ]
        (fun e ->
          (* Two dashes of a sixteenth of a pixel, in units of [2^-e]. *)
          let line u =
            Picture.stroke
              (Stroke.v ~cap:`Butt
                 ~dash:[ Float.ldexp 1. (u - 4); Float.ldexp 1. (u - 4) ]
                 (Float.ldexp 1. (u - 2)))
              red
              (segment 0. 0. (Float.ldexp 1. (u - 2)) 0.)
          in
          let k = Float.ldexp 1. e in
          let drawn p =
            render 20. 20. (Picture.transform (Affine.translate 10. 10.5) p)
          in
          equal ~msg:"half of a quarter of a pixel, squared" float_exact
            (8. /. 255.)
            (coverage (drawn (line 0)));
          same_image
            (drawn (line 0))
            (drawn (Picture.transform (Affine.scale k k) (line (-e)))));
      prop
        ~examples:
          ((* A pen 1e40 pixels wide about a circle of radius 1e21, whose reach
              holds the whole circle. *)
           Picture.transform (Affine.scale 1e20 1e20)
             (Picture.stroke (Stroke.v 1e20) red (Path.circle (P2.v 0. 0.) 10.))
          :: Vg_corpus.extremes)
        "any scale draws without failing" Vg_corpus.gen_extreme
        (fun p ->
          equal (array int) [| 20; 20; 4 |] (Nx.shape (render 20. 20. p)));
    ]

(* Tags *)

let tags =
  group "tags"
    [
      prop "are ignored" Vg_corpus.gen_picture (fun p ->
          let cells =
            Picture.Cells { box = Box2.v 0. 0. 1. 1.; width = 1; height = 1 }
          in
          let t =
            { Picture.id = Nx.Ptree.Path.v [ Field "a" ]; rows = cells }
          in
          Law.ignores picture raster (render 100. 100.) (Picture.tag t) p);
    ]

(* Render *)

(* [windowed (side, p)] checks that the page shows what it cuts from a larger
   one: [p] moved by [margin] points on a page [2 margin] points larger shows
   the pixels of the page [side] points wide, [margin] pixels in, but that a
   centre near a line between an image's pixels may take either. A centre on an
   image's edge, to within the rounding of its position, is under the image on
   both pages; one off it by more than that but less than the interface's bound
   may fall either way, which pictures drawn at random reach with no measurable
   chance. A join whose ends lie a tenth of a pixel apart, to within rounding,
   may be drawn on one page and left out on the other: that takes a pen of a
   width that a corner's angle sets, which pictures drawn at random reach with
   the same chance. A pen whose half width spans more than a period of its
   pattern may also differ where caps beside the smaller page reach onto it, and
   none drawn here does. *)
let margin = 8

(* [cut_and_page side p] is the [side] by [side] pixels, [margin] in, of [p]
   moved by [margin] on a page [2 margin] larger, and [p] on its own page. *)
let cut_and_page side p =
  let n = Float.to_int side and m = Float.of_int margin in
  let big =
    render
      (side +. (2. *. m))
      (side +. (2. *. m))
      (Picture.transform (Affine.translate m m) p)
  in
  ( Nx.slice [ R (margin, margin + n); R (margin, margin + n); A ] big,
    render side side p )

let windowed (side, p) =
  let n = Float.to_int side in
  agree_off_lines ~w:n ~h:n p (cut_and_page side)

(* A rectangle 2 high traced by a dashed pen 0.18 wide, whose dash turns its
   corner at x 24.27 and ends 0.07 short of the next. The walk places the dash's
   points from origins that differ between pages, so its turn rounds to either
   side of a right angle. *)
let thin_dashed_corner (y0, y1) =
  let x1 = 8.0696145363299117 in
  let s =
    Stroke.v ~cap:`Butt ~join:`Miter ~miter_limit:4. ~dash:[ 3.; 1. ]
      0.18283566155724315
  in
  Picture.transform
    {
      Affine.xx = -1.;
      yx = 0.;
      xy = 0.;
      yy = 1.;
      x0 = 32.343773271048725;
      y0 = 0.;
    }
    (Picture.stroke s red
       (Path.polygon [| -13.; x1; x1; -13. |] [| y0; y0; y1; y1 |]))

(* A closed subpath 18 long each way, turned a half turn and stretched 3 times
   along its line, whose pattern of period 4 starts a dash where it ends, 36
   along. The walk's rounding starts that dash at the end on one page and just
   past it on the other. *)
let dash_at_the_end =
  let s = Stroke.v ~cap:`Round ~dash:[ 3.; 1. ] 1. in
  Picture.transform
    Affine.(translate 0. 52.10626220703125 * rotate Float.pi * scale 1. 3.)
    (Picture.stroke s red (Path.polygon [| 0.; 0. |] [| 0.; 18. |]))

(* A rectangle whose round caps reach 2 along its sides, past the next dash of
   its pattern, stretched 3 times along them. Below the page the caps of two
   dashes reach onto it, and where the edges of both cross a pixel their
   coverages add. *)
let caps_beside_the_page =
  let s = Stroke.v ~cap:`Round ~join:`Miter ~dash:[ 0.; 2.; 1. ] 4. in
  Picture.transform
    Affine.(translate 3. 42.5 * rotate Float.pi * scale 0.5 3.)
    (Picture.stroke s red
       (Path.polygon [| 0.; 3.25; 3.25; 0. |] [| -2.; -2.; 19.; 19. |]))

(* Pictures whose ink the edges of a page of 20 cut. *)
let cut_by_the_page =
  let butt ?(w = 2.) dash = Stroke.v ~cap:`Butt ~dash w in
  let stroke s q = Picture.stroke s red q in
  List.map
    (fun p -> (20., p))
    [
      Picture.fill red (Path.polygon [| -10.; 10.; -10. |] [| 0.; 0.; 20. |]);
      stroke (Stroke.v 2.) (segment (-1e9) 5. 1e9 5.);
      stroke (butt [ 2.; 2. ]) (segment (-1e9) 5. 1e9 5.);
      stroke (butt [ 2.; 2. ]) (segment (-7.5) 5. 20. 5.);
      stroke (butt [ 2.; 2. ]) (segment 27.5 5. 0. 5.);
      stroke (butt [ 2.; 2. ]) (segment 5. (-7.5) 5. 20.);
      stroke (butt [ 2.; 2. ]) (segment 5. 27.5 5. 0.);
      stroke
        (butt [ 2.; 2. ])
        (Path.polyline [| 2.; 34.; 34.; 2. |] [| 5.; 5.; 15.; 15. |]);
      (* A dash that turns back 1e-231 off the top edge: the page of 20 places
         its points on the line, so the turn is straight back, the larger one
         just off it. *)
      stroke
        (Stroke.v ~cap:`Butt ~join:`Round ~dash:[ 3.; 1. ] 1.)
        (Path.polyline [| 0.; 10.5; 0. |] [| 0.; 1e-231; 0. |]);
      (* A dash from 20.97, whose round cap reaches back onto the page, starts
         within a twentieth of a pixel of 21, which is no point of its path: the
         page of 20 walks its dashes only that far, a pixel past its edge. *)
      stroke
        (Stroke.v ~cap:`Round ~dash:[ 3.; 3. ] ~dash_offset:3.03 2.2)
        (segment 0. 5. 30. 5.);
      stroke (butt ~w:0.4 [ 2.; 2. ]) (segment 0.3 0. 0.3 20.);
      stroke (butt ~w:0.4 [ 2.; 2. ]) (segment 19.7 0. 19.7 20.);
      stroke (butt ~w:0.4 [ 2.; 2. ]) (segment 0. 19.7 20. 19.7);
      (* A pen stretched 4 times reaching the page from 6 above it. *)
      Picture.transform (Affine.scale 1. 4.)
        (stroke (butt ~w:4. [ 2.; 2. ]) (segment (-10.) (-1.5) 30. (-1.5)));
      (* A sheared pen reaching the page from 6 above it. *)
      Picture.transform
        { Affine.xx = 1.; yx = 4.; xy = 0.; yy = 1.; x0 = 0.; y0 = 0. }
        (stroke (butt ~w:4. [ 2.; 2. ]) (segment (-10.) 34. 30. (-126.)));
      (* An image 6e-320 high whose edge lies on the row of sample points 5/6
         down pixel row 1, to within rounding that differs between pages. *)
      Picture.transform
        (Affine.translate 0. (11. /. 6.))
        (Picture.image (Box2.v 0. 0. 1. 6e-320) Vg_corpus.tensor);
      (* An image whose edge lies on that row 1.3e8 points from its own origin,
         where rounding moves it by about 1e-8 pixels. *)
      Picture.transform
        (Affine.translate 0. 134217727.83333333)
        (Picture.image (Box2.v 0. (-134217727.) 1. 1.) Vg_corpus.tensor);
      (* An image under a sheared map of determinant 1e-5, whose inverse
         magnifies rounding, with a corner on a sample point. *)
      Picture.transform
        {
          Affine.xx = 1.2345402806933874;
          yx = 0.5652309355347911;
          xy = 0.5443624459503607;
          yy = 0.24923521986662164;
          x0 = 5.833333333333333;
          y0 = 5.833333333333333;
        }
        (Picture.image (Box2.v 0. 0. 1. 1.) Vg_corpus.tensor);
      (* An image whose rows, 1.5e-13 high, are thinner than the rounding of its
         coordinates, which differs between the pages. *)
      Picture.transform
        (Affine.translate 0. (11. /. 6.))
        (Picture.image (Box2.v 0. 0. 1. 3e-13) Vg_corpus.tensor);
      (* A near-singular map, whose inverse magnifies rounding, with a corner on
         a sample point. *)
      Picture.transform
        {
          Affine.xx = 0.5351640293326584;
          yx = 0.6011998805255969;
          xy = 0.6728346193719151;
          yy = 0.7558581492958403;
          x0 = 5.166666666666667;
          y0 = 5.5;
        }
        (Picture.image (Box2.v 0. 0. 1. 1.) Vg_corpus.tensor);
      (* A translation 8.4e6 out and back, which rounds the image's edge at the
         far point, 6e-10 pixels off a sample point. *)
      Picture.transform
        (Affine.translate 8388605.2102011601 5.)
        (Picture.transform
           (Affine.translate (-8388603.3768678261) 0.)
           (Picture.image (Box2.v 0. 0. 1. 1.) Vg_corpus.tensor));
    ]
  @ [
      (* An opacity's layer 1018 pixels in, whose own corner is near the image:
         the image's edge, 6e-16 pixels off a sample point, was rounded on the
         page. *)
      ( 1030.,
        Picture.transform
          (Affine.translate 1018.1832332711416 5.)
          (Picture.opacity 0.5
             (Picture.transform
                (Affine.translate 1.9834333955250643 0.)
                (Picture.image (Box2.v 0. 0. 1. 1.) Vg_corpus.tensor))) );
      (* A dash that starts 0.04 before where the walk of its segment on the
         page of 100 stops, a pixel past the page's projection, and whose square
         cap's corner reaches pixel (94, 99): the dash starts there on both
         pages, though the walk stops at no point of the path. *)
      ( 100.,
        Picture.stroke
          (Stroke.v ~cap:`Square ~join:`Miter ~dash:[ 3.; 1. ] 4.)
          Color.black
          (segment (-16.2056) 73.0283 102.5 92.5426) );
      (* Dashes in progress where the walk of their segment enters the grown
         page, which end 0.03 after where the walk resumes, and whose square
         caps reach the page: the first where the segment crosses the page, a
         pixel before the page's projection, the second where it ends before it,
         a pixel before its end. *)
      ( 100.,
        Picture.stroke
          (Stroke.v ~cap:`Square ~join:`Bevel ~dash:[ 3.; 8. ] ~dash_offset:2.97
             4.)
          Color.black
          (segment (-100.) 50. 200. 50.) );
      ( 100.,
        Picture.stroke
          (Stroke.v ~cap:`Square ~join:`Bevel ~dash:[ 4.; 10. ]
             ~dash_offset:5.47 8.)
          Color.black
          (segment (-100.) 50. (-2.5) 50.) );
      (* A closed subpath one period of its pattern long, up the page's left
         edge and back, whose last dash, of zero length, is a square at its
         start: the page of 116 places that dash's two points the least
         subnormal apart, a difference that gives no direction once halved. *)
      ( 100.,
        let e = Float.succ 0. in
        Picture.stroke
          (Stroke.v ~cap:`Square ~join:`Miter ~dash:[ 3.; 1. ] 1.)
          Color.black
          (Path.close (Path.polyline [| e; e; e; e |] [| 0.; 0.; 2.; 2. |])) );
    ]

(* A stroked circle in a stamp nested in another, each position about 0.1 past
   a quarter of a pixel. Its outline's top is 1.1254 down, and rounding each
   position apart would move it 0.2 up, into the first row of pixels. *)
let nested_rounding =
  Picture.stamp [| 0. |] [| 1.85045 |]
    (Picture.stamp [| 0.; 0. |] [| 1.84544; 2. |]
       (Picture.stroke
          (Stroke.v ~cap:`Butt 1.95191)
          Color.black
          (Path.circle (P2.v 0. 0.) 1.59453)))

(* [ink_outside p] is the pixels of [p] drawn on a page of 100 whose alpha is
   not zero and whose square does not meet [Picture.bounds p], grown by the
   eighth of a pixel by which stamps move their instances. *)
let ink_outside p =
  let n = 100 in
  let px = Nx.to_array (render (Float.of_int n) (Float.of_int n) p) in
  let bounds = Picture.bounds p in
  let meets i j =
    match bounds with
    | None -> false
    | Some b ->
        let e = 0.125 +. 1e-9 in
        Float.of_int j <= Box2.maxx b +. e
        && Box2.minx b -. e <= Float.of_int (j + 1)
        && Float.of_int (n - i - 1) <= Box2.maxy b +. e
        && Box2.miny b -. e <= Float.of_int (n - i)
  in
  let outside = ref [] in
  for i = n - 1 downto 0 do
    for j = n - 1 downto 0 do
      let alpha = px.((((i * n) + j) * 4) + 3) in
      if alpha > 0 && not (meets i j) then outside := (i, j) :: !outside
    done
  done;
  !outside

(* Wedges and rays: a corner [p] on a page 10 points wide, drawn at density 2,
   and the directions of two sides, apart by at least 0.3 radians and at most pi
   - 0.3. *)
let gen_wedge =
  let open Gen in
  let pp ppf ((x, y), (a, b), k) =
    Format.fprintf ppf "corner (%g, %g), angles %g and %g, %s" x y a b
      (match k with
      | `Fill -> "filled"
      | `Solid -> "stroked"
      | `Dashed -> "dashed")
  in
  with_pp pp
    (triple
       (pair (gen_in 1. 9.) (gen_in 1. 9.))
       (map
          (fun (a, d) -> (a, a +. d))
          (pair (gen_in 0. (2. *. Float.pi)) (gen_in 0.3 (Float.pi -. 0.3))))
       (of_list [ `Fill; `Solid; `Dashed ]))

(* [wedge_alike w] states that the wedge or ray [w] draws the same image, within
   a level, with its far points 1e4 out, where they map within the floats, and
   1e308 out, where the density maps them beyond. *)
let wedge_alike ((x, y), (a, b), kind) =
  cover "filled" (kind = `Fill);
  cover "dashed" (kind = `Dashed);
  let drawn l =
    let ux = x +. (l *. Float.cos a) and uy = y +. (l *. Float.sin a) in
    let vx = x +. (l *. Float.cos b) and vy = y +. (l *. Float.sin b) in
    let p =
      match kind with
      | `Fill -> Picture.fill red (Path.polygon [| x; ux; vx |] [| y; uy; vy |])
      | `Solid -> Picture.stroke (Stroke.v 0.5) red (segment x y ux uy)
      | `Dashed ->
          Picture.stroke
            (Stroke.v ~dash:[ 1.; 0.7 ] 0.5)
            red (segment x y ux uy)
    in
    render ~density:2. 10. 10. p
  in
  same_image ~within:1 (drawn 1e4) (drawn 1e308)

let render_group =
  group "render"
    [
      cases "the pixel grid of"
        ~id:(fun (n, _, _) -> n)
        [
          ("whole points", (10., 5., 1.), [| 5; 10; 4 |]);
          ("fractions rounded to the nearest", (10.4, 5.6, 1.), [| 6; 10; 4 |]);
          ("a density of two", (360., 240., 2.), [| 480; 720; 4 |]);
          ( "a product a hair above an integer",
            (100.00000000000001, 1., 2.),
            [| 2; 200; 4 |] );
        ]
        (fun (_, (w, h, density), shape) ->
          equal (array int) shape (Nx.shape (render ~density w h Picture.empty)));
      test "pixel (i, j) shows the square whose top left is (j / d, h - i / d)"
        (fun () ->
          let img =
            render ~density:2. 3. 2. (Picture.fill red (rect 1.5 1. 0.5 0.5))
          in
          equal color (255, 0, 0, 255) (rgba img 1 3);
          equal float_exact 1. (coverage img));
      prop "a page shows what it cuts from a larger page"
        ~examples:cut_by_the_page
        (Gen.with_pp
           (fun ppf (_, p) -> Picture.pp ppf p)
           (Gen.map (fun p -> (100., p)) Vg_corpus.gen_picture))
        windowed;
      cases "a page shows what it cuts from a larger page with" ~id:fst
        [
          ("a thin dashed corner traced up", thin_dashed_corner (0., 2.));
          ("a thin dashed corner traced down", thin_dashed_corner (2., 0.));
          ("a dash that starts where its subpath ends", dash_at_the_end);
          ("the caps of dashes beside it", caps_beside_the_page);
        ]
        (fun (_, p) ->
          let cut, page = cut_and_page 100. p in
          same_image ~within:1 cut page);
      test "a line far beyond the page is drawn across it" (fun () ->
          (* A band 2 high on whole pixels, 20 long. *)
          let far = segment (-1e9) 5. 1e9 5. in
          equal float_exact 40.
            (coverage (render 20. 10. (Picture.stroke (Stroke.v 2.) red far))));
      test "a dashed line far beyond the page keeps its phase across it"
        (fun () ->
          (* 1e9 is a whole number of periods of 4: dashes from 0 to 2, 4 to 6,
             and so on, ten of them 2 by 2 on whole pixels. *)
          let far = segment (-1e9) 5. 1e9 5. in
          let dashed = Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] 2. in
          equal float_exact 40.
            (coverage (render 40. 10. (Picture.stroke dashed red far))));
      cases "a dashed line that starts far before the page dashes all across it"
        ~id:(fun (e, o) -> Printf.sprintf "from %g, offset %g" (-.e) o)
        [ (1e17, 0.); (1e17, 1.3); (1e20, 0.5); (1e300, 3.); (1e300, 0.) ]
        (fun (e, dash_offset) ->
          (* So far from its start, the precision promised leaves the phase
             free, but not the extent: 40 pixels hold ten periods of 4, so
             whatever the phase, 20 pixels of dash, 2 high, in at most 11
             pieces. *)
          let far = segment (-.e) 5. e 5. in
          let dashed = Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] ~dash_offset 2. in
          area ~pieces:11 ~box:(2., 2.) 40.
            (coverage (render 40. 10. (Picture.stroke dashed red far))));
      test "a butt-capped dashed stroke far wider than its pattern is drawn"
        (fun () ->
          (* A pen 1e17 wide covers every row of the page along its dashes,
             which cover half of the 40 columns whatever their phase, ten
             periods of 4: 200 pixels. Its butt caps reach nowhere along it, so
             only the dashes across the page are walked. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] 1e17)
              red
              (segment (-1e20) 5. 1e20 5.)
          in
          area ~pieces:11 ~box:(2., 10.) 200. (coverage (render 40. 10. p)));
      cases "a dashed stroke whose caps reach past the page covers it"
        ~id:(fun (n, _) -> n)
        [ ("round", `Round); ("square", `Square) ]
        (fun (_, cap) ->
          (* Caps 5e16 long along the line: the caps of the dashes nearest the
             page reach across it, so every pixel is covered. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap ~dash:[ 2.; 2. ] 1e17)
              red
              (segment (-1e20) 5. 1e20 5.)
          in
          equal float_exact 400. (coverage (render 40. 10. p)));
      test
        "a dash pattern finer than a thousandth of a pixel along its segment \
         is drawn solid" (fun () ->
          (* The map squeezes y by 1e-20: along the vertical line the period of
             2 is 2e-20 pixels, though the map stretches x by 1. Solid, the line
             covers the pixel column 5 down the 10 of the page. *)
          let p =
            Picture.transform (Affine.scale 1. 1e-20)
              (Picture.stroke
                 (Stroke.v ~cap:`Butt ~dash:[ 1.; 1. ] 1.)
                 red
                 (segment 5.5 (-1e22) 5.5 1e22))
          in
          equal float_exact 10. (coverage (render 10. 10. p)));
      cases "a cap of a dash off the page reaches onto it"
        ~id:(fun (n, _) -> n)
        [ ("ahead of it", 7.); ("behind it", 961.) ]
        (fun (_, dash_offset) ->
          (* A dash of 2 every 1002 points, from (-5, 5) to (-3, 5) or from (43,
             5) to (45, 5), and a round cap of radius 5: on the page, the part
             of a disc 3 beyond its centre, 25 acos 0.6 - 12. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap:`Round ~dash:[ 2.; 1000. ] ~dash_offset 10.)
              red
              (segment (-1000.) 5. 1000. 5.)
          in
          area ~arc:16. ~box:(5., 10.)
            ((25. *. Float.acos 0.6) -. 12.)
            (coverage (render 40. 10. p)));
      test "a cap of a dash through a segment's start covers the page once"
        (fun () ->
          (* The dash from -4 runs to -2.9, the next one starts 100 on; its
             round cap of radius 5 reaches 2.1 onto the page: a disc's part 2.9
             beyond its centre. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap:`Round ~dash:[ 6.; 100. ] ~dash_offset:4.9 10.)
              red (segment (-4.) 5. 100. 5.)
          in
          let cut = 2.9 in
          let part =
            (25. *. Float.acos (cut /. 5.))
            -. (cut *. Float.sqrt (25. -. (cut *. cut)))
          in
          area ~arc:12. ~box:(3., 10.) part (coverage (render 40. 10. p)));
      test "a dash that ends where a skip ends leaves its gap empty" (fun () ->
          (* Dashes of 2 every 4 from x = -3: x in [1, 3] is dashed, [-1, 1] is
             not, across a band 4 high. *)
          let img =
            render 40. 10.
              (Picture.stroke
                 (Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] 4.)
                 red (segment (-3.) 5. 100. 5.))
          in
          equal (pair int int) (0, 255) (alpha img 4 0, alpha img 4 1));
      test "a dash that ends where a skip ends shows its start cap" (fun () ->
          (* From x = 30, 89 into a pattern of 1 on and 100 off: a dash over x
             in [42, 43], whose round cap of radius 5 reaches back onto the
             page: a disc's part 2 beyond its centre. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap:`Round ~dash:[ 1.; 100. ] ~dash_offset:89. 10.)
              red (segment 30. 5. 44. 5.)
          in
          area ~arc:16. ~box:(3., 10.)
            ((25. *. Float.acos 0.4) -. (2. *. Float.sqrt 21.))
            (coverage (render 40. 10. p)));
      cases
        "a dash within a twentieth of a pixel of a pixel into its line keeps"
        ~id:(fun (n, _, _, _) -> n)
        [
          (* From 5.97 to 8.97 and from 5 to 6.03: 6 is no point of the path. *)
          ("its start", [ 3.; 100. ], 102.03, (5.97, 8.97));
          ("its end", [ 1.03; 100. ], 0., (5., 6.03));
        ]
        (fun (_, dash, dash_offset, (a, b)) ->
          let dashed = Stroke.v ~cap:`Round ~dash ~dash_offset 2.2 in
          same_image ~within:1
            (render 20. 10.
               (Picture.stroke (Stroke.v ~cap:`Round 2.2) red
                  (segment a 5. b 5.)))
            (render 20. 10. (Picture.stroke dashed red (segment 5. 5. 15. 5.))));
      test "a segment back across the page keeps the phase of its path"
        (fun () ->
          (* From (40.5, 5) out and back along y = 3, a butt line 1 wide with
             dashes of 2 every 4: along y = 3 a point x is 41.5 + 80 - x into
             the pattern, so the dashes cover x in [39.5, 41.5] and every 4 to
             the left; row 6 holds half the line's width. *)
          let p =
            Picture.stroke
              (Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] 1.)
              red
              (Path.polyline [| 40.5; 80.; 80.; -20. |] [| 5.; 5.; 3.; 3. |])
          in
          let img = render 40. 10. p in
          List.iteri
            (fun i o ->
              let level = Float.of_int (alpha img 6 (30 + i)) in
              at_most
                ~msg:(Printf.sprintf "column %d" (30 + i))
                float_exact ~than:1.
                (Float.abs (level -. (127.5 *. o))))
            [ 0.; 0.5; 1.; 0.5; 0.; 0.5; 1.; 0.5; 0.; 0.5 ]);
      prop "a butt-capped dashed stroke draws as a narrower one across the page"
        (Gen.float_range 0. 4.) (fun dash_offset ->
          (* The page lies within 100 of the line, so a pen 200 wide and one
             1e17 wide put the same ink on it: their dashes across it. The
             segment starts on the page, so the phase is known. *)
          let stroked w =
            render 40. 10.
              (Picture.stroke
                 (Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] ~dash_offset w)
                 red (segment 0.5 5. 1e6 5.))
          in
          same_image ~within:1 (stroked 200.) (stroked 1e17));
      cases "a round dot far wider than the page covers it"
        ~id:(Printf.sprintf "radius %g") [ 1e20; 1e31; 1e100 ] (fun r ->
          (* A disc about the page's middle, or, past 2^53 chords a turn, with
             its left edge on the page's. *)
          let at = if r > 1e30 then r else 20. in
          let dot =
            Picture.stroke
              (Stroke.v ~cap:`Round (2. *. r))
              red (segment at 5. at 5.)
          in
          equal float_exact 400. (coverage (render 40. 10. dot)));
      test "a round dot far wider than the page has its edge where it should"
        (fun () ->
          (* About (2^66, 5), radius 2^66 - 2^14, both exact: its left edge
             crosses the page at x = 16384, straight to within 1e-16 of a pixel
             over its 10 pixels, so it covers the 16 columns past it. *)
          let c = Float.ldexp 1. 66 in
          let dot =
            Picture.stroke
              (Stroke.v ~cap:`Round (2. *. (c -. 16384.)))
              red (segment c 5. c 5.)
          in
          area ~box:(1., 10.) 160. (coverage (render 16400. 10. dot)));
      test "a circle far wider than the page fills it where it lies inside"
        (fun () ->
          (* Radius 2^66, its rightmost point 5.59e9 right of the page and 9e14
             above it: at the page's height the circle runs 1e8 right of it, and
             the cubic that draws it 1.2e8 further out, so the page lies inside,
             while the first of 65536 chords of its quarter would run about 5e9
             left of it. *)
          let r = Float.ldexp 1. 66 in
          let disc = Path.circle (P2.v (5.59e9 -. r) (-9e14)) r in
          equal float_exact 400.
            (coverage (render 40. 10. (Picture.fill red disc))));
      test "a stroked circle far wider than the page is drawn where it lies"
        (fun () ->
          (* Radius 2^33, centred 108700 above the page's middle row, so that
             the page sees the circle midway along what would be the first of
             65536 chords of its quarter, 0.7 pixels inside it. The circle runs
             down the page at x = c, straight to 1e-4 of a pixel, and the cubics
             that draw it lie within 0.015 of a pixel of the circle there; the
             line 4 wide covers [c - 2, c + 2] in every row, its edges within
             that, the tenth of a pixel of flattening and half a level of
             rounding. *)
          let r = Float.ldexp 1. 33 and h = 108700. in
          let cx = 20. -. r in
          let c =
            cx +. r -. (h *. h /. (r +. Float.sqrt ((r *. r) -. (h *. h))))
          in
          let img =
            render 40. 10.
              (Picture.stroke (Stroke.v 4.) red
                 (Path.circle (P2.v cx (5. -. h)) r))
          in
          for x = 14 to 24 do
            let fx = Float.of_int x in
            let o =
              Float.max 0.
                (Float.min (fx +. 1.) (c +. 2.) -. Float.max fx (c -. 2.))
            in
            at_most
              ~msg:(Printf.sprintf "column %d" x)
              float_exact
              ~than:((0.115 *. 255.) +. 0.5)
              (Float.abs (Float.of_int (alpha img 5 x) -. (255. *. o)))
          done);
      test "a straight cubic squeezed onto the page is stroked once" (fun () ->
          (* A vertical cubic from y = a to b at x = 20, with its control points
             at thirds, that the map squeezes by 1e-24 onto [6.21, 7.31]: its
             halves soon differ only in their last bits, which no halving
             removes. A line 1 wide, whose end may move back the twentieth of a
             pixel within which a point is dropped. *)
          let a = 6.212743781782104e24 and b = 7.309786809084105e24 in
          let third = (b -. a) /. 3. in
          let p =
            Path.empty
            |> Path.move_to (P2.v 20. a)
            |> Path.cubic_to
                 (P2.v 20. (a +. third))
                 (P2.v 20. (b -. third))
                 (P2.v 20. b)
          in
          let img =
            render 40. 10.
              (Picture.transform (Affine.scale 1. 1e-24)
                 (Picture.stroke (Stroke.v ~cap:`Butt 1.) red p))
          in
          area ~drift:0.05 ~box:(1., 2.) ((b -. a) *. 1e-24) (coverage img));
      test "a cubic bowed by less than its ends' rounding keeps its bow"
        (fun () ->
          (* x = 1e15 (2t - 1)^3, y = 5 + 2.7 t (1 - t): it crosses the page at
             y = 5.675, below which the shape is filled. *)
          let a = 1e15 in
          let p =
            Path.empty
            |> Path.move_to (P2.v (-.a) 5.)
            |> Path.cubic_to (P2.v a 5.9) (P2.v (-.a) 5.9) (P2.v a 5.)
            |> Path.line_to (P2.v a 20.)
            |> Path.line_to (P2.v (-.a) 20.)
            |> Path.close
          in
          area ~box:(40., 1.) (40. *. 4.325)
            (coverage (render 40. 10. (Picture.fill red p))));
      test "a circle of radius 1e100 about the page fills it" (fun () ->
          let disc = Path.circle (P2.v 20. 5.) 1e100 in
          equal float_exact 400.
            (coverage (render 40. 10. (Picture.fill red disc))));
      test "a line to near max_float is drawn up to the page's edge" (fun () ->
          (* Its far end, at density 2, is beyond [max_float], held at 1e15
             along x: a band 2 pixels high across the 20 of the page. *)
          let p =
            Picture.stroke (Stroke.v ~cap:`Butt 1.) red (segment 0. 5. 1e308 5.)
          in
          equal float_exact 40. (coverage (render ~density:2. 10. 10. p)));
      cases "a fill with a vertex far beyond the page covers its area on it"
        ~id:(fun (k, d) -> Printf.sprintf "%g at density %g" k d)
        [ (1e16, 1.); (1e300, 1.); (5e307, 2.) ]
        (fun (k, density) ->
          (* On the page, 20 pixels a side, the triangle is the band between x =
             y / 3 and x = 20. The edges have an end on the page, so they lie
             where they should to within rounding, also where the density maps
             the far vertex beyond the floats. *)
          let side = 20. /. density in
          let far = Path.polygon [| 0.; side; k |] [| 0.; 0.; 3. *. k |] in
          area ~box:(20., 20.)
            (400. -. (200. /. 3.))
            (coverage (render ~density side side (Picture.fill red far))));
      cases "a turned line far beyond the page crosses it within the precision"
        ~id:(Printf.sprintf "%g") [ 1e12; 1e14 ] (fun e ->
          (* The line through the page's centre leans 0.3 from a diagonal, so
             each side crosses the page, 20 pixels wide at density 2, over 20 /
             cos (pi / 4 - 0.3) pixels, and they are 2 pixels apart. The ends of
             its sides lie within 2 sqrt 2 e pixels of the origin, so each side
             may lie 2^-50 of that off along its length. *)
          let p =
            Picture.transform
              Affine.(translate 5. 5. * rotate 0.3)
              (Picture.stroke (Stroke.v 1.) red (segment (-.e) (-.e) e e))
          in
          let side = 20. /. Float.cos ((Float.pi /. 4.) -. 0.3) in
          let off = Float.ldexp (2. *. Float.sqrt 2. *. e) (-50) in
          area ~box:(20., 20.)
            ~drift:(2. *. side *. off)
            (2. *. side)
            (coverage (render ~density:2. 10. 10. p)));
      test "an edge cancelled by a translation keeps the rounding of its terms"
        (fun () ->
          (* The left and right sides of a rect 10 wide, 1e15 out and brought
             back by the translation: each side, 20 pixels long, may lie 2^-50
             of the largest term, about 1.1e15, off. *)
          let p =
            Picture.transform
              Affine.(translate (-1.1e15) 0. * scale 1.1 1.)
              (Picture.fill red (rect (1e15 +. 5.) 0. 10. 20.))
          in
          let off = Float.ldexp 1.1e15 (-50) in
          area ~box:(11., 20.)
            ~drift:(2. *. 20. *. off)
            (11. *. 20.)
            (coverage (render 20. 20. p)));
      test "a slanted stroke between ends beyond the floats draws" (fun () ->
          (* Both ends map beyond max_float at density 2. Where both ends of a
             segment lie that far, the precision promised is no bound: only the
             drawing is stated. *)
          let far = segment (-1e308) (-1e308) 1e308 1e308 in
          let p =
            Picture.transform
              Affine.(translate 5. 5. * rotate 0.3)
              (Picture.stroke (Stroke.v 1.) red far)
          in
          equal (array int) [| 20; 20; 4 |]
            (Nx.shape (render ~density:2. 10. 10. p)));
      test "a closed dashed subpath keeps its start's phase past the floats"
        (fun () ->
          (* A rectangle open far above the page, from (5, 5) right along y = 5:
             its dashes there are measured from its start, 10 points at most,
             whether its far side lies 1e4 or 1e305 out. *)
          let open_box l =
            Picture.stroke
              (Stroke.v ~cap:`Butt ~dash:[ 2.; 2. ] 1.)
              red
              (Path.polygon [| 5.; 15.; 15.; 5. |]
                 [| 5.; 5.; 5. +. l; 5. +. l |])
          in
          let near = render 20. 20. (open_box 1e4)
          and far = render 20. 20. (open_box 1e305) in
          for y = 3 to 7 do
            for x = 7 to 13 do
              equal color (rgba near y x) (rgba far y x)
            done
          done);
      prop "a wedge or a ray draws alike however far its far points lie"
        gen_wedge wedge_alike;
      test "a dashed stroke of points whose differences overflow is dashed"
        (fun () ->
          (* As below, with dashes of 1e307 on and off, 1 pixel each: from the
             page's left edge, where it starts, 10 dashes 1 by 2. *)
          let p =
            Picture.transform
              Affine.(translate 10. 5. * scale 1e-307 1e-307)
              (Picture.stroke
                 (Stroke.v ~cap:`Butt ~dash:[ 1e307; 1e307 ] 2e307)
                 red
                 (segment (-1e308) 0. 1e308 0.))
          in
          equal float_exact 20. (coverage (render 20. 10. p)));
      test "a stroke of points whose differences overflow crosses the page"
        (fun () ->
          (* The map brings ±1e308 to ±10 about the page's middle: a band 2 high
             across the 20 pixels of the page. *)
          let p =
            Picture.transform
              Affine.(translate 10. 5. * scale 1e-307 1e-307)
              (Picture.stroke
                 (Stroke.v ~cap:`Butt 2e307)
                 red
                 (segment (-1e308) 0. 1e308 0.))
          in
          equal float_exact 40. (coverage (render 20. 10. p)));
      test "an image to near max_float covers the page" (fun () ->
          let p =
            image ~box:(Box2.v 0. 0. 1e308 1e308) [| 1; 1; 1 |] [| 255 |]
          in
          equal float_exact 400. (coverage (render ~density:2. 10. 10. p)));
      cases "a pixel shows its colour"
        ~id:(fun (n, _, _) -> n)
        nearest_levels
        (fun (_, c, level) -> equal color level (pixel 0 (px 0. c)));
      test "pixels painted nothing are transparent black" (fun () ->
          equal (array int) (Array.make 84 0)
            (Nx.to_array (render 7. 3. Picture.empty)));
      test "a pixel whose alpha rounds to 0 is transparent black" (fun () ->
          (* An alpha of 0.001 is a quarter of a level. *)
          equal color (0, 0, 0, 0)
            (rgba
               (render 1. 1.
                  (Picture.fill (Color.with_alpha 0.001 red) (rect 0. 0. 1. 1.)))
               0 0));
      prop "a picture paints within its bounds" ~examples:[ nested_rounding ]
        Vg_corpus.gen_picture (fun p ->
          equal (list (pair int int)) [] (ink_outside p));
      prop "equal renderables give equal pixels" Vg_corpus.gen_picture (fun p ->
          Law.ignores picture raster (render 100. 100.) Vg_corpus.respell p);
      (* The PNGs are written by gen/gen.exe. A level of difference is allowed:
         the arcs go through libm, whose last bits differ between platforms. *)
      cases "draws each page of the corpus as its golden PNG" ~id:fst
        Vg_corpus.pages (fun (name, r) ->
          same_image ~within:1
            (Nx_io_unix.load
               (Filename.concat "golden" (name ^ ".png"))
               Nx_io.Image.decode
            |> Result.error_to_failure)
            (Hugin_vg_raster.render ~density:2. r));
      cases "render raises on the density" ~id:(Format.asprintf "%g")
        [ 0.; -1.; Float.nan; infinity ] (fun density ->
          raises_match (Exn.invalid_arg ~sub:"density") (fun () ->
              render ~density 10. 10. Picture.empty));
      cases "render raises on a page of" ~id:fst
        [
          ("no pixel wide", (0.4, 10.));
          ("no pixel high", (10., 0.4));
          ("more than 2^31 - 1 pixels", (3e9, 1.));
        ]
        (fun (_, (w, h)) ->
          raises_match (Exn.invalid_arg ~sub:"pixels") (fun () ->
              render w h Picture.empty));
    ]

(* PNG *)

let chunk ty png =
  let rec find i =
    if i >= String.length png then None
    else
      let n = Int32.to_int (String.get_int32_be png i) in
      if String.sub png (i + 4) 4 = ty then Some (String.sub png (i + 8) n)
      else find (i + 12 + n)
  in
  find 8

let be32 n = String.init 4 (fun i -> Char.chr ((n lsr (8 * (3 - i))) land 0xff))

(* The [pHYs] chunk of [n] pixels per metre in both directions. *)
let per_metre n = Some (be32 n ^ be32 n ^ "\001")

let png_group =
  let page =
    Renderable.v 20. 10. (Picture.fill red (Path.circle (P2.v 10. 5.) 4.))
  in
  group "png"
    [
      test "png holds the pixels of render" (fun () ->
          same_image
            (Hugin_vg_raster.render ~density:2. page)
            (Vg_corpus.load_png (Hugin_vg_raster.png ~density:2. page)));
      test "png records the density in pixels per metre" (fun () ->
          (* 144 dpi is 5669.29 pixels per metre. *)
          equal (option string) (per_metre 5669)
            (chunk "pHYs" (Hugin_vg_raster.png ~density:2. page)));
      test "png records sRGB with the perceptual rendering intent" (fun () ->
          equal (option string) (Some "\000")
            (chunk "sRGB" (Hugin_vg_raster.png ~density:2. page)));
      cases "png raises on the density as render does"
        ~id:(Format.asprintf "%g") [ 0.; -1.; Float.nan; infinity ]
        (fun density ->
          raises_match (Exn.invalid_arg ~sub:"density") (fun () ->
              Hugin_vg_raster.png ~density page));
      cases "png raises on a density beyond a PNG's resolution, unrendered"
        ~id:(Format.asprintf "%g") [ 1e6; 1e-4 ] (fun density ->
          (* A page of 1e10 by 1e10 pixels at either density, which render would
             refuse for its size. *)
          let side = 1e10 /. density in
          raises_match (Exn.invalid_arg ~sub:"resolution") (fun () ->
              Hugin_vg_raster.png ~density
                (Renderable.v side side Picture.empty)));
      cases "png accepts the ends of a PNG's resolution" ~id:fst
        [
          ("1 pixel per metre", (0.0254 /. 72., 3000., 1));
          ( "2^31 - 1 pixels per metre",
            (2147483647. *. 0.0254 /. 72., 1e-6, 2147483647) );
        ]
        (fun (_, (density, side, n)) ->
          let png =
            Hugin_vg_raster.png ~density (Renderable.v side side Picture.empty)
          in
          equal (option string) (per_metre n) (chunk "pHYs" png));
    ]

let () =
  exit
    (run "hugin.vg raster"
       [
         fills;
         glyphs;
         clips;
         strokes;
         compositing;
         images;
         stamps;
         transforms;
         tags;
         render_group;
         png_group;
       ])
