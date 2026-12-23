(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin
open Windtrap
module Raster = Hugin_vg_raster
module Svg = Hugin_vg_svg

(* Data *)

let f64 a = Nx.create Nx.float64 [| Array.length a |] a
let i32 a = Nx.create Nx.int32 [| Array.length a |] (Array.map Int32.of_int a)
let i64 a = Nx.create Nx.int64 [| Array.length a |] a
let bools a = Nx.create Nx.bool [| Array.length a |] a
let nan = Float.nan
let path segs = Nx.Ptree.Path.v segs
let numel s = Array.fold_left ( * ) 1 s
let xs n = Nx.linspace Nx.float64 0. 1000. n
let ys n = Nx.Rng.normal ~key:(Nx.Rng.key 3) Nx.float64 [| n |]
let other () = line ~y:(num (f64 [| 3.; 1.; 2. |])) ()

(* Drawing *)

let drawn ?view ?theme ?(density = 1.) ?(size = Size.panels 100. 100.) f =
  draw ~density (layout ?theme size (resolve ?view f))

(* [panel ~size f] is the one panel of [f] laid out at [size]. *)
let panel ?(size = Size.panels 100. 100.) f =
  match Layout.panels (layout size (resolve f)) with
  | [ p ] -> p
  | ps -> failf "%d panels" (List.length ps)

(* [in_domain p u v] is the point of the page where the panel [p] puts the
   normalised values [u] and [v] of the scales its axes show: their domains map
   onto its domain, x rightward and y upward. *)
let in_domain (p : Layout.panel) u v =
  let d = p.domain in
  P2.v (Box2.minx d +. (u *. Box2.w d)) (Box2.miny d +. (v *. Box2.h d))

let panel_boxes size f =
  List.map
    (fun (p : Layout.panel) -> p.box)
    (Layout.panels (layout size (resolve f)))

let transparent = Theme.v ~paper:Color.transparent ()

(* [page ~theme f] is [f] drawn and rendered at density 1. *)
let page ?theme f =
  Raster.render ~density:1. (Drawing.renderable (drawn ?theme f))

let page_of ?theme size f =
  Raster.render ~density:1. (Drawing.renderable (drawn ?theme ~size f))

(* [levels_at img p] is the RGBA levels of the pixel of [img], rendered at
   density 1, that holds the point [p] of the page: row [0] is its top. *)
let levels_at img p =
  let h = Float.of_int (Nx.shape img).(0) in
  let i = Float.to_int (h -. P2.y p) and j = Float.to_int (P2.x p) in
  Array.init 4 (fun c -> Nx.item [ i; j; c ] img)

(* [probe ~reduce bindings read] is a mark whose draw function records [read
   rows] for each panel it draws, and the records, latest first. Its legend
   swatches draw nothing. *)
let probe ?reduce ?shape ?reach bindings read =
  let seen = ref [] in
  let m =
    Mark.v ~name:"probe" ?reduce ?shape ?reach
      ~swatch:(fun _ -> Picture.empty)
      bindings
      (fun rows ->
        seen := read rows :: !seen;
        Picture.empty)
  in
  (m, seen)

let only seen =
  match !seen with [ x ] -> x | l -> failf "drawn %d times" (List.length l)

(* [seen_rows bindings read] is [read] of each panel a mark of [bindings] is
   drawn in, in no panel if its every row is dropped. *)
let seen_rows ?(size = Size.panels 100. 100.) ?shape ?reach bindings read =
  let m, seen = probe ?shape ?reach bindings read in
  ignore (drawn ~size m);
  List.rev !seen

(* [rows_of bindings read] is [read] of the one panel of a mark of
   [bindings]. *)
let rows_of ?size ?shape ?reach bindings read =
  match seen_rows ?size ?shape ?reach bindings read with
  | [ x ] -> x
  | l -> failf "drawn %d times" (List.length l)

(* Walking pictures *)

let rec fold f acc (p : Picture.t) =
  let acc = f acc p in
  match p with
  | Group ps -> List.fold_left (fold f) acc ps
  | Clip { picture; _ }
  | Transform { picture; _ }
  | Opacity { picture; _ }
  | Stamp { picture; _ }
  | Tag { picture; _ } ->
      fold f acc picture
  | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ -> acc

let picture d = Renderable.picture (Drawing.renderable d)

let collect f d =
  List.rev
    (fold
       (fun acc p -> match f p with Some x -> x :: acc | None -> acc)
       [] (picture d))

(* The id of the first child of a layer, and of its second. *)
let mark_id = path [ Index 0 ]
let second_id = path [ Index 1 ]

(* [tags id d] is the rows and picture of each tag of [id] in [d]. *)
let tags id d =
  collect
    (function
      | Picture.Tag { tag; picture } when Nx.Ptree.Path.equal tag.id id ->
          Some (tag.rows, picture)
      | _ -> None)
    d

(* [outermost id d] is the picture of each tag of [id] in [d] that no tag of
   [id] holds. *)
let outermost id d =
  let rec go acc (p : Picture.t) =
    match p with
    | Tag { tag; picture } when Nx.Ptree.Path.equal tag.id id -> picture :: acc
    | Group ps -> List.fold_left go acc ps
    | Clip { picture; _ }
    | Transform { picture; _ }
    | Opacity { picture; _ }
    | Stamp { picture; _ }
    | Tag { picture; _ } ->
        go acc picture
    | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ -> acc
  in
  List.rev (go [] (picture d))

(* [under id f d] is [f] of each picture under the outermost tags of [id] in [d]
   where it is [Some], in drawing order. *)
let under id f d =
  List.concat_map
    (fun p ->
      List.rev
        (fold
           (fun acc p -> match f p with Some x -> x :: acc | None -> acc)
           [] p))
    (outermost id d)

let strokes id d =
  under id
    (function
      | Picture.Stroke s -> Some (s.stroke, s.color, s.path) | _ -> None)
    d

let stroke_colors id d = List.map (fun (_, c, _) -> c) (strokes id d)

let fills id d =
  under id
    (function Picture.Fill f -> Some (f.rule, f.color, f.path) | _ -> None)
    d

let images d =
  collect (function Picture.Image i -> Some (i.box, i.pixels) | _ -> None) d

let stamps d = collect (function Picture.Stamp s -> Some s.xs | _ -> None) d

let clips d =
  List.length (collect (function Picture.Clip _ -> Some () | _ -> None) d)

let subpaths p =
  Path.fold
    ~move:(fun n _ _ -> n + 1)
    ~line:(fun n _ _ -> n)
    ~cubic:(fun n _ _ _ _ _ _ -> n)
    ~close:Fun.id 0 p

let closes p =
  Path.fold
    ~move:(fun n _ _ -> n)
    ~line:(fun n _ _ -> n)
    ~cubic:(fun n _ _ _ _ _ _ -> n)
    ~close:succ 0 p

let points_of p =
  List.rev
    (Path.fold
       ~move:(fun acc x y -> (x, y) :: acc)
       ~line:(fun acc x y -> (x, y) :: acc)
       ~cubic:(fun acc _ _ _ _ x y -> (x, y) :: acc)
       ~close:Fun.id [] p)

let warned d = List.map fst (Drawing.warnings d)

(* [legends d] is the id of each legend drawn in [d], once. *)
let legends d =
  let is_legend id =
    List.mem (Nx.Ptree.Path.Field "legend") (Nx.Ptree.Path.segments id)
  in
  List.sort_uniq
    (fun a b ->
      String.compare (Nx.Ptree.Path.to_string a) (Nx.Ptree.Path.to_string b))
    (collect
       (function
         | Picture.Tag { tag; _ } when is_legend tag.id -> Some tag.id
         | _ -> None)
       d)

(* Leaves on the page *)

(* A leaf a picture paints: the row its innermost tag gives it, if one does,
   whether it fills, its colour, and the points of its path on the page, control
   points included. *)
type leaf = {
  row : int option;
  filled : bool;
  colour : Color.t;
  pts : float list;
}

let pp_leaf ppf l =
  Format.fprintf ppf "{row %a; %s; %a; %a}"
    Format.(pp_print_option pp_print_int)
    l.row
    (if l.filled then "fill" else "stroke")
    Color.pp l.colour
    Format.(pp_print_list ~pp_sep:pp_print_space (fun ppf -> fprintf ppf "%h"))
    l.pts

(* [leaf ~tol] compares leaves, points within [tol]. *)
let leaf ~tol =
  Testable.make ~pp:pp_leaf ~equal:(fun a b ->
      a.row = b.row && a.filled = b.filled
      && Color.equal a.colour b.colour
      && List.equal (fun u v -> Float.abs (u -. v) <= tol) a.pts b.pts)

let page_points m path =
  let pt x y acc =
    let q = P2.transform m (P2.v x y) in
    P2.y q :: P2.x q :: acc
  in
  List.rev
    (Path.fold
       ~move:(fun acc x y -> pt x y acc)
       ~line:(fun acc x y -> pt x y acc)
       ~cubic:(fun acc a b c d x y -> pt x y (pt c d (pt a b acc)))
       ~close:Fun.id [] path)

(* [leaves p] is the leaves [p] paints, in order: an instance of a stamp is its
   picture moved, with the stamp's colours. *)
let leaves p =
  let rec go row m fill stroke acc (p : Picture.t) =
    let leaf filled own c path =
      let colour = Option.value c ~default:own in
      { row; filled; colour; pts = page_points m path } :: acc
    in
    match p with
    | Fill f -> leaf true f.color fill f.path
    | Stroke s -> leaf false s.color stroke s.path
    | Group ps -> List.fold_left (go row m fill stroke) acc ps
    | Transform t -> go row Affine.(m * t.m) fill stroke acc t.picture
    | Tag { tag = { rows = Rows a; _ }; picture = Stamp s } ->
        stamp
          (fun i -> Some a.(i))
          m fill stroke acc
          (s.xs, s.ys, s.scales, s.fills, s.strokes, s.picture)
    | Tag { tag = { rows = Rows [| r |]; _ }; picture } ->
        go (Some r) m fill stroke acc picture
    | Stamp s ->
        stamp
          (fun _ -> row)
          m fill stroke acc
          (s.xs, s.ys, s.scales, s.fills, s.strokes, s.picture)
    | Tag { picture; _ } | Clip { picture; _ } | Opacity { picture; _ } ->
        go row m fill stroke acc picture
    | Empty | Glyphs _ | Image _ -> acc
  and stamp row m fill stroke acc (xs, ys, scales, fills, strokes, p) =
    let acc = ref acc in
    Array.iteri
      (fun i x ->
        let k = match scales with Some a -> a.(i) | None -> 1. in
        let m = Affine.(m * translate x ys.(i) * scale k k) in
        let pick cs own =
          match cs with Some cs -> Some cs.(i) | None -> own
        in
        acc := go (row i) m (pick fills fill) (pick strokes stroke) !acc p)
      xs;
    !acc
  in
  List.rev (go None Affine.id None None [] p)

(* [mark_leaves d] is the leaves the mark [mark_id] paints in [d]. *)
let mark_leaves d = List.concat_map leaves (outermost mark_id d)

(* [turned_about p a l] is [l] turned by the angle [a] of the page about [p]. *)
let turned_about p a l =
  let x = P2.x p and y = P2.y p in
  let m = Affine.(translate x y * rotate a * translate (-.x) (-.y)) in
  let rec map = function
    | u :: v :: rest ->
        let q = P2.transform m (P2.v u v) in
        P2.x q :: P2.y q :: map rest
    | _ -> []
  in
  { l with pts = map l.pts }

(* Witnesses *)

let color = Testable.make ~pp:Color.pp ~equal:Color.equal
let dash = Testable.make ~pp:Dash.pp ~equal:Dash.equal
let text_t = Testable.make ~pp:Text.pp ~equal:Text.equal
let drawing = Testable.make ~pp:Drawing.pp ~equal:Drawing.equal
let picture_t = Testable.make ~pp:Picture.pp ~equal:Picture.equal
let id = Testable.make ~pp:Nx.Ptree.Path.pp ~equal:Nx.Ptree.Path.equal
let fscale = Testable.make ~pp:Scale.pp ~equal:Scale.equal
let stroke_t = Testable.make ~pp:Stroke.pp ~equal:Stroke.equal
let floats = array float_exact

let fill_rule =
  Testable.make
    ~pp:(fun ppf r ->
      Format.pp_print_string ppf
        (match r with `Nonzero -> "nonzero" | `Even_odd -> "even-odd"))
    ~equal:( = )

(* Page coordinates here are below 1000 points and each comes from a few
   operations, whose rounding errors stay below 1e-12 points: [near] tells a
   misplaced point from them. *)
let near = float 1e-9

(* [corners b] is the extremes of [b], to compare with [near]. *)
let corners b = [ Box2.minx b; Box2.miny b; Box2.maxx b; Box2.maxy b ]

(* A colour level of raster output. Anti-aliasing and compositing round coverage
   to a level, so a raster is stated within one level. *)
let level =
  Testable.make ~pp:Format.pp_print_int ~equal:(fun a b -> abs (a - b) <= 1)

(* [within_one a b] states that two images have one shape and differ by at most
   one colour level in each channel, alpha included. *)
let within_one ~msg a b =
  equal ~msg (array int) (Nx.shape a) (Nx.shape b);
  let a = Nx.to_array a and b = Nx.to_array b in
  let worst = ref 0 in
  Array.iteri (fun i v -> worst := Int.max !worst (abs (v - b.(i)))) a;
  at_most ~msg int ~than:1 !worst

(* The colour a pixel of raster output holds for [c]. *)
let byte v = Float.to_int (Float.round (255. *. v))

let rgba c =
  [|
    byte (Color.r c); byte (Color.g c); byte (Color.b c); byte (Color.alpha c);
  |]

(* Missing values *)

let unit_scale = Scale.linear ~domain:(0., 1.) ()

(* Each kind of missing value as the middle of three ys, and the ys of the two
   other rows alone. *)
let missing_kinds =
  let log = Scale.log () and kept = num (f64 [| 1.; 2. |]) in
  [
    ("nan", num (f64 [| 1.; nan; 2. |]), kept);
    ("infinity", num (f64 [| 1.; Float.infinity; 2. |]), kept);
    ("negative infinity", num (f64 [| 1.; Float.neg_infinity; 2. |]), kept);
    ( "a mask",
      num ~valid:(bools [| true; false; true |]) (f64 [| 1.; 5.; 2. |]),
      kept );
    ( "zero on a log scale",
      num ~scale:log (f64 [| 1.; 0.; 2. |]),
      num ~scale:log (f64 [| 1.; 2. |]) );
    ( "a negative value on a log scale",
      num ~scale:log (f64 [| 1.; -1.; 2. |]),
      num ~scale:log (f64 [| 1.; 2. |]) );
  ]

(* Values outside the range of their role that data gives: each mark, given the
   channel of that role for its two rows, and the second row's value. *)
let outside_ranges =
  (* Clear of the panel's edges, whose rooms the rows still ask for. *)
  let two = num ~scale:unit_scale (f64 [| 0.3; 0.7 |]) in
  let names = strings [| "a"; "b" |] in
  let dots opacity = dot ~x:two ~y:two ~opacity () in
  let sized size = dot ~x:two ~y:two ~size () in
  let bars opacity = rect ~x:names ~y:two ~opacity () in
  let cells opacity = rect ~x:names ~y:(strings [| "p"; "p" |]) ~opacity () in
  let rules width = rule ~x:two ~width () in
  [
    ("dots of opacity 2", dots, 2.);
    ("dots of opacity nan", dots, nan);
    ("bars of opacity 2", bars, 2.);
    ("bars of opacity nan", bars, nan);
    ("cells of opacity 2", cells, 2.);
    ("cells of opacity nan", cells, nan);
    ("cells of a negative opacity", cells, -0.5);
    ("dots of a negative size", sized, -1.);
    ("rules of infinite width", rules, Float.infinity);
  ]

(* A row whose value lies outside its role's range is drawn as if that value
   were missing, and warns. *)
let outside_range (_, mark, v) =
  let draw valid =
    let z = num ~scale:unit_scale ~valid:(bools valid) (f64 [| 0.; 1. |]) in
    drawn (layer [ mark (map_range (fun u -> if u > 0.5 then v else 0.25) z) ])
  in
  let outside = draw [| true; true |] and missing = draw [| true; false |] in
  equal (list id) [ mark_id ] (warned outside);
  equal (list id) [] (warned missing);
  equal picture_t (picture missing) (picture outside)

(* Marks of three categories, each keyed in a legend by the channel of a role
   that takes the last one's value outside its range. *)
let outside_keys =
  let x () = num ~scale:unit_scale (f64 [| 0.2; 0.5; 0.8 |]) in
  let g () = strings ~scale:(Scale.band ~name:"g" ()) [| "a"; "b"; "c" |] in
  let past limit v u = if u > limit then v else 0.5 in
  [
    ( "a dot's opacity",
      dot ~x:(x ()) ~y:(x ()) ~fill:(g ())
        ~opacity:(map_range (past 0.7 2.) (g ()))
        () );
    ( "a rect's opacity",
      rect ~x:(x ()) ~fill:(g ())
        ~opacity:(map_range (past 0.7 (-1.)) (g ()))
        () );
    ( "a rule's width",
      rule ~x:(x ()) ~stroke:(g ()) ~width:(map_range (past 4. (-1.)) (g ())) ()
    );
  ]

let outside_key (_, mark) =
  let d = drawn (layer [ mark ]) in
  let legend = path [ Field "legend"; Field "g"; Field "cat" ] in
  equal (list id) [ mark_id; legend ] (warned d);
  equal
    (list (array int))
    [ [| 0 |]; [| 1 |] ]
    (List.filter_map
       (function Picture.Rows ([| _ |] as entry), _ -> Some entry | _ -> None)
       (tags legend d))

(* A dropped row is drawn nowhere and fits no scale, so the other rows are where
   they are without it. *)
let missing_drops (_, y, kept) =
  let points x y =
    rows_of [ Mark.bind Role.x (num (f64 x)); Mark.bind Role.y y ] Mark.points
  in
  let xs, ys = points [| 0.; 1.; 2. |] y
  and xs', ys' = points [| 0.; 2. |] kept in
  equal (pair floats floats) (xs', ys') (xs, ys)

let missing_values =
  group "missing values"
    [
      cases "a missing value drops its row"
        ~id:(fun (n, _, _) -> n)
        missing_kinds missing_drops;
      cases "a value outside its role's range warns, and its row is not drawn"
        ~id:(fun (n, _, _) -> n)
        outside_ranges outside_range;
      cases "a key outside its role's range warns and is not drawn" ~id:fst
        outside_keys outside_key;
      test "a size below its scale's stated domain warns" (fun () ->
          let scale = Scale.linear ~domain:(1., 2.) () in
          let z = f64 [| 0.; 1. |] in
          let d =
            drawn
              (layer
                 [
                   dot ~x:(num z) ~y:(num z)
                     ~size:(num ~scale (f64 [| 2.; 0. |]))
                     ();
                 ])
          in
          equal (list id) [ mark_id ] (warned d));
      test "a line is cut at the domain's edge, its stroke drawn whole"
        (fun () ->
          let f =
            layer
              [
                line
                  ~x:(num ~scale:unit_scale (f64 [| 0.; 2. |]))
                  ~y:(num ~scale:unit_scale (f64 [| 0.5; 0.5 |]))
                  ();
              ]
          in
          let at = in_domain (panel f) and d = drawn f in
          equal int 0 (clips d);
          equal
            (list (list near))
            [ corners (Box2.of_pts (at 0. 0.5) (at 1. 0.5)) ]
            (List.map
               (fun (_, _, p) -> corners (Option.get (Path.bounds p)))
               (strokes mark_id d)));
      test "a dot at the domain's corner is drawn whole, one outside not at all"
        (fun () ->
          let f =
            layer
              [
                dot
                  ~x:(num ~scale:unit_scale (f64 [| 1.; 1.5 |]))
                  ~y:(num ~scale:unit_scale (f64 [| 1.; 0.5 |]))
                  ();
              ]
          in
          let corner = in_domain (panel f) 1. 1. and d = drawn f in
          equal int 0 (clips d);
          equal (list floats) [ [| P2.x corner; nan |] ] (stamps d));
      test "a text anchored at the domain's corner is drawn whole" (fun () ->
          let d =
            drawn
              (layer
                 [
                   Hugin.text ~dy:(const 5.)
                     ~x:(num ~scale:unit_scale (f64 [| 1. |]))
                     ~y:(num ~scale:unit_scale (f64 [| 1. |]))
                     ~text:(strings [| "0.851" |]) ();
                 ])
          in
          equal int 0 (clips d);
          greater int ~than:0
            (List.length
               (under mark_id
                  (function Picture.Glyphs _ -> Some () | _ -> None)
                  d)));
      test "an image beyond its domain keeps its pixels, clipped to the panel"
        (fun () ->
          let zoom =
            dot
              ~x:(num ~scale:(Scale.linear ~domain:(1., 3.) ()) (f64 [| 2. |]))
              ~y:(num (f64 [| 2. |]))
              ()
          in
          let f = layer [ image (Nx.ones Nx.float32 [| 4; 4 |]); zoom ] in
          let box = (panel f).box and d = drawn f in
          equal int 1 (clips d);
          equal (list near)
            [ 2. *. Box2.w box ]
            (List.map (fun (b, _) -> Box2.w b) (images d)));
    ]

(* Roles *)

(* [written c] is what the text role writes for each value of [c]. *)
let written c =
  rows_of [ Mark.bind Role.text c ] (fun r -> Option.get (Mark.get r Role.text))

let texts l = Array.of_list (List.map Text.v l)

let roles =
  group "roles"
    [
      cases
        "the text role writes a quantity with the decimals its most demanding \
         value needs"
        ~id:(fun (n, _, _) -> n)
        [
          ( "float32 0.9234",
            num (Nx.create Nx.float32 [| 1 |] [| 0.9234 |]),
            [ "0.9234" ] );
          ("float64 1.5 and 0.25", num (f64 [| 1.5; 0.25 |]), [ "1.50"; "0.25" ]);
          ("int32 3 and 12", num (i32 [| 3; 12 |]), [ "3"; "12" ]);
        ]
        (fun (_, c, expected) ->
          equal (array text_t) (texts expected) (written c));
      test "the text role writes an instant at UTC in RFC 3339" (fun () ->
          equal (array text_t)
            (texts [ "1970-01-01T00:00:00Z"; "1970-01-01T00:00:01.25Z" ])
            (written (time Ms (i64 [| 0L; 1_250L |]))));
      test "the text role writes a year before 0 signed, with four digits"
        (fun () ->
          (* -0001-01-01 is 365 days before 0000-01-01, which is 719,528 days
             before the epoch in the proleptic Gregorian calendar. *)
          let s = Int64.mul (-719_893L) 86_400L in
          equal (array text_t)
            (texts [ "-0001-01-01T00:00:00Z" ])
            (written (time S (i64 [| s |]))));
    ]

(* time *)

(* Law: a row of instants is at its instant normalised by the fitted temporal
   scale, and a masked row is dropped. *)
let time_positions (counts, valid) =
  cover "a masked row" (Array.exists not valid);
  let kept =
    List.filteri (fun i _ -> valid.(i)) (Array.to_list counts) |> Array.of_list
  in
  match
    seen_rows
      [ Mark.bind Role.x (time ~valid:(bools valid) Us (i64 counts)) ]
      (fun r -> (Mark.positions r, Option.get (Mark.scale r `X Scale.Temporal)))
  with
  | [] -> equal int 0 (Array.length kept)
  | [ ((us, _), s) ] ->
      equal floats
        (Array.map (fun n -> Scale.normalize s (Time.v Us n)) kept)
        us
  | l -> failf "drawn %d times" (List.length l)

let gen_time_rows =
  let open Gen in
  let* n = int_range 1 6 in
  pair
    (array ~size:(constant n)
       (map Int64.of_int (int_range (-1_000_000_000) 1_000_000_000)))
    (array ~size:(constant n)
       (frequency [ (4, constant true); (1, constant false) ]))

(* Law: [instants] gives its rows the extents, and the texts, that [time] gives
   the same instants counted in nanoseconds. *)
let instants_law a =
  let counted = i64 (Array.map (fun t -> Option.get (Time.to_int64 Ns t)) a) in
  let whole r = Array.for_all (fun t -> Time.(equal (v S t.sec) t)) r in
  cover "whole seconds" (whole a);
  cover "parts of a second" (not (whole a));
  let texts c =
    rows_of
      [ Mark.bind Role.text c ]
      (fun r -> Option.get (Mark.get r Role.text))
  in
  equal (array text_t) (texts (time Ns counted)) (texts (instants a));
  (* [centers] refuses equal neighbours. *)
  let apart =
    let next i t = i = 0 || not (Time.equal a.(i - 1) t) in
    Array.for_all Fun.id (Array.mapi next a)
  in
  cover "neighbours apart" apart;
  List.iter
    (fun cells ->
      let extents c =
        rows_of [ Mark.bind Role.x (cells c) ] (fun r -> Mark.extent r `X)
      in
      equal (pair floats floats)
        (extents (time Ns counted))
        (extents (instants a)))
    ([ Fun.id; edges ~axis:(-1) ] @ if apart then [ centers ] else [])

let gen_instants =
  let open Gen in
  let count = map Int64.of_int (int_range (-1_000_000) 1_000_000) in
  let* resolutions = of_list Time.[ [ S ]; [ S; Ms ]; [ S; Ms; Us; Ns ] ] in
  with_pp
    Format.(pp_print_array ~pp_sep:pp_print_space Time.pp)
    (array ~size:(int_range 2 6)
       (map (fun (r, n) -> Time.v r n) (pair (of_list resolutions) count)))

let times =
  group "time"
    [
      prop "instants are read as the counts of time are" gen_instants
        instants_law;
      prop "instants are at their normalised values" gen_time_rows
        time_positions;
      cases "instants at the ends of int64 keep apart"
        ~id:(fun c -> Printf.sprintf "%Ld and %Ld" c.(0) c.(1))
        [
          [| Int64.min_int; Int64.succ Int64.min_int |];
          [| Int64.pred Int64.max_int; Int64.max_int |];
          [| Int64.min_int; Int64.max_int |];
        ]
        (fun counts ->
          equal floats [| 0.; 1. |]
            (rows_of
               [
                 Mark.bind Role.x
                   (time ~scale:(Scale.time ~nice:false ()) Ns (i64 counts));
               ]
               (fun r -> fst (Mark.positions r))));
    ]

(* index *)

let value_role = Role.value ~name:"v"

let gen_axis =
  let open Gen in
  let* shape = array ~size:(int_range 1 3) (int_range 1 3) in
  let rank = Array.length shape in
  let+ k = int_range (-rank) (rank - 1) in
  (shape, k)

let index_law (shape, k) =
  cover "an axis counted from the last" (k < 0);
  let rank = Array.length shape in
  let a = if k < 0 then rank + k else k in
  let stride = numel (Array.sub shape (a + 1) (rank - a - 1)) in
  let expected =
    Array.init (numel shape) (fun i -> Float.of_int (i / stride mod shape.(a)))
  in
  equal floats expected
    (rows_of ~shape
       [ Mark.bind value_role (index k) ]
       (fun r -> Option.get (Mark.get r value_role)))

(* map_range *)

let map_ranges =
  group "map_range"
    [
      test "a missing value is not given to the function" (fun () ->
          let fill =
            map_range
              (fun _ -> Color.red)
              (num
                 ~scale:(Scale.linear ~unknown:Color.blue ())
                 (f64 [| 1.; nan |]))
          in
          equal (array color)
            [| Color.red; Color.blue |]
            (rows_of
               [ Mark.bind Role.fill fill ]
               (fun r -> Option.get (Mark.get r Role.fill))));
      test "a scale read only through map_range has no legend" (fun () ->
          let z = f64 [| 1.; 2. |] in
          let d =
            drawn
              (dot ~x:(num z) ~y:(num z)
                 ~fill:(map_range Color.contrast (num z))
                 ())
          in
          equal (list id) [] (legends d));
      test "the bar of a legend written for it shows the mapped colours"
        (fun () ->
          let z = f64 [| 1.; 2. |]
          and invert c = Color.(v (1. -. r c) (1. -. g c) (1. -. b c)) in
          let bar fill =
            let f = dot ~x:(num z) ~y:(num z) ~fill () in
            match images (drawn (layer [ f; legend "color" ])) with
            | [ (_, px) ] -> Nx.slice [ A; A; R (0, 3) ] px
            | l -> failf "%d images" (List.length l)
          in
          let plain = bar (num z) and mapped = bar (map_range invert (num z)) in
          within_one ~msg:"mapped"
            (Nx.sub (Nx.full_like plain 255) plain)
            mapped;
          within_one ~msg:"unkeyed" plain (bar (unkeyed (num z))));
      (let z = f64 [| 1.; 2. |]
       and invert c = Color.(v (1. -. r c) (1. -. g c) (1. -. b c)) in
       let dots f = dot ~x:(num z) ~y:(num z) ~fill:(map_range f (num z)) ()
       and bare = dot ~x:(num z) ~y:(num z) () in
       let bar f =
         match images (drawn (layer [ f; legend "color" ])) with
         | [ (_, px) ] -> Nx.slice [ A; A; R (0, 3) ] px
         | l -> failf "%d images" (List.length l)
       in
       (* In the grid, the cells' marks come before the mark layered over them
          in the figure, though its first cell reads first. *)
       cases "the bar of unkeyed channels shows the function of the first"
         ~id:(fun (name, _, _) -> name)
         [
           ("of a layer", layer [ dots invert; dots Fun.id ], invert);
           ("of a layer, swapped", layer [ dots Fun.id; dots invert ], Fun.id);
           ( "of a grid and a mark over it",
             layer [ grid [ [ bare; dots invert ] ]; dots Fun.id ],
             invert );
         ]
         (fun (_, f, first) -> within_one ~msg:"bar" (bar (dots first)) (bar f)));
    ]

let unkeyed_group =
  let run () = strings [| "a"; "b" |] in
  let x = num (f64 [| 1.; 2. |]) in
  let keyed name bindings keys =
    Mark.v ~name
      ~swatch:(fun r ->
        keys := ((Mark.index r).(0), name) :: !keys;
        Picture.empty)
      (Mark.bind Role.x x :: bindings)
      (fun _ -> Picture.empty)
  in
  let keys marks guides =
    let keys = ref [] in
    ignore (drawn (layer (List.map (fun m -> m keys) marks @ guides)));
    List.rev !keys
  in
  let line = keyed "line" [ Mark.bind Role.stroke (run ()) ]
  and dots = keyed "dots" [ Mark.bind Role.fill (unkeyed (run ())) ] in
  group "unkeyed"
    [
      cases "the keys of a legend are drawn by"
        ~id:(fun (name, _, _, _) -> name)
        [
          ( "the keyed mark beside an unkeyed one",
            [ line; dots ],
            [],
            [ (0, "line"); (1, "line") ] );
          ("no mark if all are unkeyed", [ dots ], [], []);
          ( "the unkeyed marks of a written legend",
            [ dots ],
            [ legend "color" ],
            [ (0, "dots"); (1, "dots") ] );
        ]
        (fun (_, marks, guides, expected) ->
          equal (list (pair int string)) expected (keys marks guides));
      test "an unkeyed channel draws and fits as the channel does" (fun () ->
          let f fill =
            layer [ dot ~x ~y:x ~fill (); legend ~show:false "color" ]
          in
          equal drawing (drawn (f (run ()))) (drawn (f (unkeyed (run ())))));
      test "an unkeyed outline leaves the keys of a fill square" (fun () ->
          let widths stroke =
            let seen = ref [] in
            let m =
              Mark.v ~name:"dots"
                ~swatch:(fun r ->
                  let p = Mark.projection r in
                  seen :=
                    (P2.x (Coord.point p 1. 0.) -. P2.x (Coord.point p 0. 0.))
                    :: !seen;
                  Picture.empty)
                [
                  Mark.bind Role.x x;
                  Mark.bind Role.fill (run ());
                  Mark.bind Role.stroke stroke;
                ]
                (fun _ -> Picture.empty)
            in
            ignore (drawn m);
            !seen
          in
          equal (list near) [ 15.; 15. ] (widths (run ()));
          equal (list near) [ 8.; 8. ] (widths (unkeyed (run ()))));
    ]

(* varies *)

(* A channel of distinct values, described for printing. *)
type spec =
  | Tensor of int array
  | Codes of int array
  | Strings_of of int
  | Floats_of of int
  | Instants_of of int
  | Index_of of int
  | Dim_of of int
  | Constant

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

let pp_spec ppf = function
  | Tensor s -> Format.fprintf ppf "num %a" pp_shape s
  | Codes s -> Format.fprintf ppf "cat %a" pp_shape s
  | Strings_of n -> Format.fprintf ppf "strings %d" n
  | Floats_of n -> Format.fprintf ppf "floats %d" n
  | Instants_of n -> Format.fprintf ppf "instants %d" n
  | Index_of k -> Format.fprintf ppf "index %d" k
  | Dim_of k -> Format.fprintf ppf "dim %d" k
  | Constant -> Format.fprintf ppf "const"

let distinct s =
  Nx.reshape s (Nx.arange_f Nx.float64 0. (Float.of_int (numel s)) 1.)

let codes s = Nx.reshape s (Nx.arange Nx.int32 0 (numel s) 1)
let labels n = Array.init n (Printf.sprintf "s%d")
let values n = Array.init n Float.of_int
let seconds n = Array.init n (fun i -> Time.v S (Int64.of_int i))

(* [bound spec] binds the channel [spec] describes to the text role, whose
   values tell distinct data apart. *)
let bound = function
  | Tensor s -> Mark.bind Role.text (num (distinct s))
  | Codes s -> Mark.bind Role.text (cat (codes s))
  | Strings_of n -> Mark.bind Role.text (strings (labels n))
  | Floats_of n -> Mark.bind Role.text (Hugin.floats (values n))
  | Instants_of n -> Mark.bind Role.text (instants (seconds n))
  | Index_of k -> Mark.bind Role.text (index k)
  | Dim_of k -> Mark.bind Role.text (dim k)
  | Constant -> Mark.bind Role.text (const (Text.v "c"))

(* [varies_of shape spec a] is [varies] of the channel [spec] describes. *)
let varies_of shape spec a =
  match spec with
  | Tensor s -> Mark.varies shape (num (distinct s)) a
  | Codes s -> Mark.varies shape (cat (codes s)) a
  | Strings_of n -> Mark.varies shape (strings (labels n)) a
  | Floats_of n -> Mark.varies shape (Hugin.floats (values n)) a
  | Instants_of n -> Mark.varies shape (instants (seconds n)) a
  | Index_of k -> Mark.varies shape (index k) a
  | Dim_of k -> Mark.varies shape (dim k) a
  | Constant -> Mark.varies shape (const (Text.v "c")) a

(* A mark's shape and a channel that broadcasts to it without growing it. *)
let gen_channel =
  let open Gen in
  let pp ppf (shape, spec) =
    Format.fprintf ppf "shape %a, %a" pp_shape shape pp_spec spec
  in
  with_pp pp
    (let* shape = array ~size:(int_range 1 3) (int_range 1 3) in
     let rank = Array.length shape in
     let last = shape.(rank - 1) in
     let suffix =
       let* k = int_range 0 rank in
       let+ ones = array ~size:(constant k) bool in
       Array.mapi (fun i one -> if one then 1 else shape.(rank - k + i)) ones
     in
     let+ spec =
       one_of
         [
           map (fun s -> Tensor s) suffix;
           map (fun s -> Codes s) suffix;
           map
             (fun n -> Strings_of n)
             (of_list ~pp:Format.pp_print_int [ 1; last ]);
           map
             (fun n -> Floats_of n)
             (of_list ~pp:Format.pp_print_int [ 1; last ]);
           map
             (fun n -> Instants_of n)
             (of_list ~pp:Format.pp_print_int [ 1; last ]);
           map (fun k -> Index_of k) (int_range (-rank) (rank - 1));
           map (fun k -> Dim_of k) (int_range (-rank) (rank - 1));
           constant Constant;
         ]
     in
     (shape, spec))

(* The law: [varies] holds of an axis iff two rows a step apart along it hold
   different values. *)
let varies_law (shape, spec) =
  let texts =
    rows_of ~shape [ bound spec ] (fun r -> Option.get (Mark.get r Role.text))
  in
  let rank = Array.length shape in
  let stride a = numel (Array.sub shape (a + 1) (rank - a - 1)) in
  for a = 0 to rank - 1 do
    let s = stride a in
    let differs = ref false in
    Array.iteri
      (fun k t ->
        if k / s mod shape.(a) > 0 && not (Text.equal t texts.(k - s)) then
          differs := true)
      texts;
    cover "an axis it varies along" !differs;
    cover "an axis it does not vary along" (not !differs);
    equal
      ~msg:(Printf.sprintf "axis %d" a)
      bool !differs (varies_of shape spec a);
    equal
      ~msg:(Printf.sprintf "axis %d" (a - rank))
      bool !differs
      (varies_of shape spec (a - rank))
  done;
  equal ~msg:"an axis past the shape" bool false (varies_of shape spec rank)

let channels =
  [
    times;
    group "index"
      [
        prop "index k is the float of each row's index along k" gen_axis
          index_law;
      ];
    map_ranges;
    unkeyed_group;
    group "varies"
      [
        prop "varies is whether rows differ along an axis" gen_channel
          varies_law;
      ];
  ]

(* dot *)

let dot_at ?stroke () = layer [ dot ?stroke ~x:(const 0.5) ~y:(const 0.5) () ]

(* [painted f] is [f] rendered on transparent paper and the point of the page at
   the middle of its panel. *)
let painted f =
  (page ~theme:transparent f, Coord.point (panel f).projection 0.5 0.5)

(* Symbols that cover the middle of their point, filled at [stacked_size]. *)
let covering =
  Symbol.
    [
      circle;
      square;
      diamond;
      triangle;
      triangle_down;
      triangle_left;
      triangle_right;
      cross;
      star;
      wye;
    ]

let stacked_size = 400.

(* [stacked rows] is the pixel at the middle of the panel of dots of the
   [(symbol, angle)] [rows], filled with a colour each, all at that point, and
   the pixel there of the dot of the last row alone. Their scales hold every
   row's category, so that both figures have one layout and paint the last row
   alike. *)
let stacked rows =
  let n = List.length rows in
  let labels = Array.init n (Printf.sprintf "r%d") in
  let domain = Scale.Labels labels in
  let colour = Scale.band ~domain ()
  and shape =
    Scale.band ~domain ~symbols:(Array.of_list (List.map fst rows)) ()
  in
  let angles = Array.of_list (List.map snd rows) in
  let dots ks =
    let ls = Array.map (fun k -> labels.(k)) ks in
    dot ~size:(const stacked_size) ~fill:(strings ~scale:colour ls)
      ~symbol:(strings ~scale:shape ls)
      ~angle:(num (f64 (Array.map (fun k -> angles.(k)) ks)))
      ~x:(const 0.5) ~y:(const 0.5) ()
  in
  let at f =
    let img, mid = painted f in
    levels_at img mid
  in
  (at (dots (Array.init n Fun.id)), at (dots [| n - 1 |]))

(* [returns a] is [true] iff a symbol of [a] comes back after another. *)
let returns a =
  let n = Array.length a in
  let back i =
    i + 1 < n
    && (not (Symbol.equal a.(i) a.(i + 1)))
    && Array.exists (Symbol.equal a.(i)) (Array.sub a (i + 2) (n - i - 2))
  in
  List.exists back (List.init n Fun.id)

let row_order rows =
  let angles = List.map snd rows in
  cover "a symbol comes back after another"
    (returns (Array.of_list (List.map fst rows)));
  cover "the rows share an angle"
    (List.for_all (Float.equal (List.hd angles)) angles);
  cover "the rows' angles differ"
    (List.exists (fun a -> not (Float.equal (List.hd angles) a)) angles);
  let all, last = stacked rows in
  equal (array int) last all

(* Turned dots *)

let every_symbol =
  Symbol.
    [
      circle;
      square;
      diamond;
      triangle;
      triangle_down;
      triangle_left;
      triangle_right;
      cross;
      star;
      wye;
      plus;
      times;
      asterisk;
    ]

let tol = 1e-9

(* [turned_dots ?stroke ?angle rows] is dots of the [(symbol, x, y)] [rows], x
   and y on the unit domain, each symbol a category of its own. *)
let turned_dots ?stroke ?angle ?(varied = false) rows =
  let labels =
    Array.of_list (List.mapi (fun i _ -> Printf.sprintf "r%d" i) rows)
  in
  let symbols = Array.of_list (List.map (fun (s, _, _) -> s) rows) in
  let shape = Scale.band ~domain:(Labels labels) ~symbols () in
  let at f = num ~scale:unit_scale (f64 (Array.of_list (List.map f rows))) in
  (* Varied rows each take their own colour and size. *)
  let fill, size =
    if not varied then (None, None)
    else
      ( Some (strings labels),
        Some
          (num
             (f64
                (Array.of_list
                   (List.mapi (fun i _ -> Float.of_int (i + 1)) rows)))) )
  in
  layer
    [
      dot ?stroke ?angle ?fill ?size
        ~symbol:(strings ~scale:shape labels)
        ~x:(at (fun (_, x, _) -> x))
        ~y:(at (fun (_, _, y) -> y))
        ();
    ]

(* [turned_about_rows f rows angle l] is the leaf [l] of the dots [f] of [rows],
   drawn at angle 0, turned by its row's angle about its row's point. *)
let turned_about_rows f rows angle l =
  let r = Option.get l.row in
  let _, x, y = List.nth rows r in
  turned_about (in_domain (panel f) x y) (angle r) l

let gen_turned =
  let row =
    Gen.triple
      (Gen.of_list ~pp:Symbol.pp every_symbol)
      (Gen.float_range 0. 1.) (Gen.float_range 0. 1.)
  in
  Gen.pair
    (Gen.triple
       (Gen.list ~size:(Gen.int_range 1 4)
          (Gen.pair row (Gen.float_range (-7.) 7.)))
       Gen.bool Gen.bool)
    Gen.bool

let one_figure ((rows, constant, stroked), varied) =
  cover "rows of their own colour and size" (varied && List.length rows > 1);
  cover "rows of one colour and size" (not varied);
  let angles = Array.of_list (List.map snd rows) and rows = List.map fst rows in
  let stroke = if stroked then Some (const Color.red) else None in
  let angle r = if constant then angles.(0) else angles.(r) in
  let channel =
    if constant then const angles.(0)
    else num (f64 (Array.of_list (List.mapi (fun i _ -> angle i) rows)))
  in
  let upright = turned_dots ?stroke ~varied rows in
  let expected =
    List.map
      (turned_about_rows upright rows angle)
      (mark_leaves (drawn upright))
  in
  (* A stroke alone outlines; a fill with a stroke paints both. *)
  let per_row = if stroked && varied then 2 else 1 in
  equal ~msg:"leaves per row" int
    (per_row * List.length rows)
    (List.length expected);
  equal
    (list (leaf ~tol))
    expected
    (mark_leaves (drawn (turned_dots ?stroke ~varied ~angle:channel rows)))

let dots =
  group "dot"
    [
      prop "a row's picture is its picture at angle 0 turned about its point"
        ~examples:
          [
            ( ([ ((Symbol.triangle, 0.5, 0.5), Float.pi /. 2.) ], true, false),
              false );
            ( ( [
                  ((Symbol.square, 0.2, 0.3), 1.); ((Symbol.plus, 0.6, 0.4), -2.);
                ],
                false,
                true ),
              true );
          ]
        gen_turned one_figure;
      cases "an angle of 0. draws what no angle draws"
        ~id:(fun (s, _) -> s)
        [ ("circles", None); ("symbols", Some (strings [| "a"; "b"; "a" |])) ]
        (fun (_, symbol) ->
          let dots ?angle () =
            drawn
              (dot ?symbol ?angle
                 ~x:(num (f64 [| 1.; 2.; 3. |]))
                 ~y:(num (f64 [| 1.; 2.; 3. |]))
                 ())
          in
          equal drawing (dots ()) (dots ~angle:(const 0.) ());
          equal drawing (dots ()) (dots ~angle:(num (f64 [| 0.; 0.; 0. |])) ()));
      test "triangle turned by a quarter turn clockwise paints triangle_right"
        (fun () ->
          let at ?angle s =
            mark_leaves
              (drawn
                 (layer
                    [
                      dot ?angle ~symbol:(const s)
                        ~x:(num (f64 [| 1.; 2. |]))
                        ~y:(num (f64 [| 1.; 2. |]))
                        ();
                    ]))
          in
          equal
            (list (leaf ~tol))
            (at Symbol.triangle_right)
            (at ~angle:(const (-.Float.pi /. 2.)) Symbol.triangle));
      cases "an angle is of the page, whatever the scales"
        ~id:(fun (s, _) -> s)
        [
          ( "reversed x",
            ( Scale.linear ~domain:(0., 10.) ~reverse:true (),
              fun v -> 1. -. (v /. 10.) ) );
          ("log x", (Scale.log ~domain:(1., 10.) (), Float.log10));
        ]
        (fun (_, (scale, normalise)) ->
          let v = [| 1.; 3.; 9. |] in
          let ten = Scale.linear ~domain:(0., 10.) () in
          (* Each leaf's points less its row's point. *)
          let relative scale normalise =
            let f =
              layer
                [
                  dot
                    ~angle:(num (f64 [| 0.5; 1.; 2. |]))
                    ~symbol:(const Symbol.triangle)
                    ~x:(num ~scale (f64 v))
                    ~y:(num ~scale:ten (f64 v))
                    ();
                ]
            in
            let point r =
              in_domain (panel f) (normalise v.(r)) (v.(r) /. 10.)
            in
            List.map
              (fun l ->
                let p = point (Option.get l.row) in
                let rec less = function
                  | u :: w :: rest ->
                      (u -. P2.x p) :: (w -. P2.y p) :: less rest
                  | _ -> []
                in
                { l with pts = less l.pts })
              (mark_leaves (drawn f))
          in
          equal
            (list (leaf ~tol))
            (relative ten (fun v -> v /. 10.))
            (relative scale normalise));
      test "a row whose angle is missing is dropped" (fun () ->
          let rows a =
            List.filter_map
              (fun l -> l.row)
              (mark_leaves
                 (drawn
                    (layer
                       [
                         dot
                           ~angle:(num (f64 a))
                           ~x:(num (f64 [| 1.; 2.; 3. |]))
                           ~y:(num (f64 [| 1.; 2.; 3. |]))
                           ();
                       ])))
          in
          equal (list int) [ 0; 2 ] (rows [| 1.; nan; 2. |]));
      test "an angle with a title raises" (fun () ->
          raises_match Exn.invalid_arg (fun () ->
              dot
                ~angle:(num ~title:"a" (f64 [| 1. |]))
                ~x:(const 0.5) ~y:(const 0.5) ()));
      cases "a swatch keeps a constant angle and unbinds one bound to data"
        ~id:fst
        [
          ("constant", (const (-.Float.pi /. 2.), Symbol.triangle_right));
          ("data", (num (f64 [| 1.; 2. |]), Symbol.triangle));
        ]
        (fun (_, (angle, shown)) ->
          let swatches ?angle s =
            let is_legend (t : Picture.tag) =
              List.mem (Nx.Ptree.Path.Field "legend")
                (Nx.Ptree.Path.segments t.id)
            in
            List.concat
              (collect
                 (function
                   | Picture.Tag { tag; picture } when is_legend tag ->
                       Some (leaves picture)
                   | _ -> None)
                 (drawn
                    (dot ?angle ~symbol:(const s)
                       ~fill:(strings [| "a"; "b" |])
                       ~x:(num (f64 [| 1.; 2. |]))
                       ~y:(num (f64 [| 1.; 2. |]))
                       ())))
          in
          let unrow l = { l with row = None } in
          equal
            (list (leaf ~tol))
            (List.map unrow (swatches shown))
            (List.map unrow (swatches ~angle Symbol.triangle)));
      prop
        "the last row is painted over the others, whatever its symbol and angle"
        ~examples:[ Symbol.[ (square, 0.); (circle, 0.); (square, 0.) ] ]
        (Gen.list ~size:(Gen.int_range 1 6)
           (Gen.pair
              (Gen.of_list ~pp:Symbol.pp covering)
              (Gen.of_list [ 0.; 0.5; 1. ])))
        row_order;
      test "a dot is a circle 0.6 em across" (fun () ->
          match tags mark_id (drawn (dot_at ())) with
          | [ (_, p) ] ->
              let b = Option.get (Picture.bounds p) in
              let across = 0.6 *. Theme.size Theme.default in
              equal (pair near near) (across, across) (Box2.w b, Box2.h b)
          | l -> failf "%d tags" (List.length l));
      test "a dot without a colour channel is filled with the accent" (fun () ->
          let img, mid = painted (dot_at ()) in
          equal (array level)
            (rgba (Theme.accent Theme.default))
            (levels_at img mid));
      test "a dot with a stroke alone is outlined only" (fun () ->
          let img, mid = painted (dot_at ~stroke:(const Color.red) ()) in
          (* The circle's radius is 3 points, its outline 0.8 wide. *)
          let rim = P2.v (P2.x mid +. 3.) (P2.y mid) in
          equal ~msg:"middle" int 0 (levels_at img mid).(3);
          greater ~msg:"rim" int ~than:0 (levels_at img rim).(3));
      test "a constant size is the dot's area in square points" (fun () ->
          let f =
            layer [ dot ~size:(const 50.) ~x:(const 0.5) ~y:(const 0.5) () ]
          in
          match tags mark_id (drawn f) with
          | [ (_, p) ] ->
              let b = Option.get (Picture.bounds p) in
              let across = 2. *. Float.sqrt (50. /. Float.pi) in
              equal (pair near near) (across, across) (Box2.w b, Box2.h b)
          | l -> failf "%d tags" (List.length l));
      cases
        "symbol categories take Symbol.filled or, outlined only, Symbol.stroked"
        ~id:fst
        [
          ("filled", (None, Symbol.filled));
          ("outlined", (Some (const Color.red), Symbol.stroked));
        ]
        (fun (_, (stroke, defaults)) ->
          let z = f64 [| 1.; 2.; 3. |] and ks = [| "a"; "b"; "c" |] in
          let symbols =
            Array.of_list (List.filteri (fun i _ -> i < 3) defaults)
          in
          let dots symbol =
            drawn (dot ?stroke ~symbol ~x:(num z) ~y:(num z) ())
          in
          let squares = Array.make 3 Symbol.square in
          equal drawing
            (dots (strings ~scale:(Scale.band ~symbols ()) ks))
            (dots (strings ks));
          (* Dots that ignored their symbols would draw these alike. *)
          not_equal drawing
            (dots (strings ~scale:(Scale.band ~symbols:squares ()) ks))
            (dots (strings ks)));
      cases "dots are reduced by raster past more rows than device pixels"
        ~id:(fun (n, _) -> Printf.sprintf "%d dots on 100 pixels" n)
        [ (100, false); (101, true) ]
        (fun (n, image) ->
          let u = Nx.Rng.uniform ~key:(Nx.Rng.key 8) Nx.float64 [| n; 2 |] in
          let d =
            drawn ~size:(Size.panels 10. 10.)
              (dot
                 ~x:(num Nx.(slice [ A; I 0 ] u))
                 ~y:(num Nx.(slice [ A; I 1 ] u))
                 ())
          in
          equal (pair int int)
            (if image then (1, 0) else (0, 1))
            (List.length (images d), List.length (stamps d)));
    ]

(* line *)

(* [line_rows f] is the number of rows the mark [f] draws in a layer of its
   own. *)
let line_rows f =
  List.fold_left
    (fun acc -> function
      | Picture.Rows rows, _ -> acc + Array.length rows | _ -> acc)
    0
    (tags mark_id (drawn ~size:(Size.panels 50. 50.) (layer [ f ])))

let gen_column =
  Gen.array ~size:(Gen.int_range 1 6)
    (Gen.frequency
       [
         (4, Gen.float_range (-5.) 5.);
         (1, Gen.of_list ~pp:Format.pp_print_float [ nan; Float.infinity ]);
       ])

(* [solid_law mark ys] states that [mark ys] with a constant solid dash draws
   what it draws without one. *)
let solid_law mark ys =
  let d dash = drawn (layer [ mark dash (f64 ys) ]) in
  equal drawing (d None) (d (Some (const Dash.solid)))

let pattern_cases =
  List.concat_map
    (fun d -> List.map (fun w -> (d, w)) [ 0.5; 2. ])
    [ Dash.dashed; Dash.dotted; Dash.dash_dot; Dash.v [ 3. ] ]

let pattern_id (d, w) = Format.asprintf "%a at %g" Dash.pp d w

(* [pattern_case mark (d, w)] states that each stroke of [mark d w] has [d]'s
   lengths times [w] and the width [w]. *)
let pattern_case mark (d, w) =
  let ss = strokes mark_id (drawn (layer [ mark d w ])) in
  greater int ~than:0 (List.length ss);
  let expected = List.map (fun l -> l *. w) (Dash.lengths d) in
  List.iter
    (fun (s, _, _) ->
      equal
        (pair (list float_exact) float_exact)
        (expected, w)
        (Stroke.dash s, Stroke.width s))
    ss

let lines =
  let y = num (f64 [| 1.; 2.; 3. |]) in
  group "line"
    [
      test "a line breaks at a dropped row" (fun () ->
          let d =
            drawn
              (layer [ line ~y:(num (f64 [| 1.; 2.; nan; 2.; 1.; 3. |])) () ])
          in
          equal (list int) [ 2 ]
            (List.map (fun (_, _, p) -> subpaths p) (strokes mark_id d)));
      test "a row alone in its run is a dot of the line's width at its point"
        (fun () ->
          let x = f64 [| 0.; 1.; 2.; 3.; 4.; 5.; 6. |]
          and y = f64 [| 1.; nan; 2.; 3.; nan; 9.; nan |] in
          let scale = Scale.linear ~domain:(0., 4.) () in
          let m =
            layer
              [
                line ~x:(num x) ~y:(num ~scale y) ~stroke:(const Color.red)
                  ~width:(const 6.) ~dash:(const Dash.dashed) ();
              ]
          in
          let p = panel m and d = drawn m in
          (* The point at 9 lies beyond the domain. *)
          let at = in_domain p 0. 0.25 in
          let sides (_, c, path) =
            let b = Option.get (Path.bounds path) in
            (c, Box2.[ minx b; maxx b; miny b; maxy b ])
          in
          let x = P2.x at and y = P2.y at in
          equal
            (list (pair color (list near)))
            [ (Color.red, [ x -. 3.; x +. 3.; y -. 3.; y +. 3. ]) ]
            (List.map sides (fills mark_id d)));
      test "a line of one row is a dot, and a filled one nothing" (fun () ->
          let one = num (f64 [| 1. |]) in
          let count f = List.length (fills mark_id (drawn (layer [ f ]))) in
          equal (pair int int) (1, 0)
            ( count (line ~y:one ()),
              count (line ~fill:(const Color.red) ~y:one ()) ));
      test "a filled line fills each series closed under even-odd, unstroked"
        (fun () ->
          let d = drawn (layer [ line ~fill:(const Color.red) ~y () ]) in
          equal
            (pair (list (triple fill_rule int int)) int)
            ([ (`Even_odd, 1, 1) ], 0)
            ( List.map
                (fun (r, _, p) -> (r, subpaths p, closes p))
                (fills mark_id d),
              List.length (strokes mark_id d) ));
      test "a filled line is outlined if a stroke is given" (fun () ->
          let d =
            drawn
              (layer
                 [
                   line ~fill:(const Color.red) ~stroke:(const Color.blue) ~y ();
                 ])
          in
          equal (list color) [ Color.blue ] (stroke_colors mark_id d));
      test "a series takes its stroke from its first row that is not dropped"
        (fun () ->
          let stroke =
            num ~scale:(Scale.linear ~domain:(1., 3.) ()) (f64 [| 5.; 1.; 3. |])
          in
          let d =
            drawn (layer [ line ~y:(num (f64 [| nan; 1.; 2. |])) ~stroke () ])
          in
          equal (list color)
            [ Scheme.color (Theme.scheme Theme.default) 0. ]
            (stroke_colors mark_id d));
      test "a series whose stroke varies along it warns, naming rule" (fun () ->
          let d =
            drawn (layer [ line ~y ~stroke:(num (f64 [| 1.; 2.; 3. |])) () ])
          in
          match Drawing.warnings d with
          | [ (at, msg) ] ->
              equal id mark_id at;
              contains ~sub:"the stroke varies" msg;
              contains ~sub:"rule" msg
          | ws -> failf "%d warnings" (List.length ws));
      test "each series is broken by the pattern of its category" (fun () ->
          let y =
            num (Nx.create Nx.float64 [| 2; 3 |] [| 1.; 2.; 3.; 3.; 2.; 1. |])
          in
          let scale = Scale.band ~dashes:[| Dash.dotted; Dash.dashed |] () in
          let d = drawn (layer [ line ~y ~dash:(dim ~scale 0) () ]) in
          let w = 0.15 *. Theme.size Theme.default in
          let times d = List.map (fun l -> l *. w) (Dash.lengths d) in
          equal
            (list (list float_exact))
            [ times Dash.dotted; times Dash.dashed ]
            (List.map (fun (s, _, _) -> Stroke.dash s) (strokes mark_id d)));
      test "a scale read by stroke and dash has one legend of both" (fun () ->
          let run = Scale.band ~name:"run" () in
          let y =
            num (Nx.create Nx.float64 [| 2; 3 |] [| 1.; 2.; 3.; 3.; 2.; 1. |])
          in
          let d =
            drawn
              (layer
                 [
                   line ~y ~stroke:(dim ~scale:run 0) ~dash:(dim ~scale:run 0)
                     ();
                 ])
          in
          let legend = path [ Field "legend"; Field "run"; Field "cat" ] in
          equal (list id) [ legend ] (legends d);
          let w = 0.15 *. Theme.size Theme.default in
          let times d = List.map (fun l -> l *. w) (Dash.lengths d) in
          equal
            (list (list float_exact))
            [ times Dash.solid; times Dash.dashed ]
            (List.map (fun (s, _, _) -> Stroke.dash s) (strokes legend d)));
      prop "a constant solid dash draws what no dash draws" gen_column
        (solid_law (fun dash y -> line ?dash ~y:(num y) ()));
      cases "a stroke's dash is the pattern's lengths times its width"
        ~id:pattern_id pattern_cases
        (pattern_case (fun d w ->
             line ~dash:(const d) ~width:(const w)
               ~y:(num (f64 [| 1.; 2.; 3. |]))
               ()));
      cases "a solid line drawn with linear or a step is reduced by m4" ~id:fst
        [
          ("linear", fun y -> line ~y ());
          ("step_mid", fun y -> line ~curve:Curve.step_mid ~y ());
          ("a constant solid dash", fun y -> line ~dash:(const Dash.solid) ~y ());
        ]
        (fun (_, f) -> less int ~than:2000 (line_rows (f (num (ys 2000)))));
      cases "a line with another curve, a fill or a dash draws every row"
        ~id:fst
        [
          ("monotone_x", fun y -> line ~curve:Curve.monotone_x ~y ());
          ("natural", fun y -> line ~curve:Curve.natural ~y ());
          ("catmull_rom", fun y -> line ~curve:Curve.catmull_rom ~y ());
          ("basis", fun y -> line ~curve:Curve.basis ~y ());
          ("filled", fun y -> line ~fill:(const Color.red) ~y ());
          ("dashed", fun y -> line ~dash:(const Dash.dashed) ~y ());
        ]
        (fun (_, f) -> equal int 2000 (line_rows (f (num (ys 2000)))));
    ]

(* area *)

let areas =
  group "area"
    [
      test "each series is filled alone" (fun () ->
          let y =
            Nx.create Nx.float64 [| 2; 3 |] [| 1.; 2.; 1.; 2.; 3.; 2. |]
          in
          let d = drawn (layer [ area ~y:(num y) ~fill:(dim 0) () ]) in
          equal (list int) [ 1; 1 ]
            (List.map (fun (_, _, p) -> subpaths p) (fills mark_id d)));
      test "an area alone fills down to zero" (fun () ->
          let ys = f64 [| 1.; 3.; 2. |] in
          within_one ~msg:"pixels"
            (page (area ~y:(num ys) ~y2:(num (f64 [| 0.; 0.; 0. |])) ()))
            (page (area ~y:(num ys) ())));
      test "swapping y and y2 fills the same pixels" (fun () ->
          let a = num (f64 [| 0.; 3.; 1.; 2. |])
          and b = num (f64 [| 2.; 1.; 3.; 0. |]) in
          within_one ~msg:"pixels"
            (page (area ~y:a ~y2:b ()))
            (page (area ~y:b ~y2:a ())));
      test "a stacked area fills between cumulative sums" (fun () ->
          let m a = Nx.create Nx.float64 [| 2; 3 |] a in
          let v = m [| 1.; 2.; 1.; 2.; 1.; 3. |] in
          let lo = m [| 0.; 0.; 0.; 1.; 2.; 1. |]
          and hi = m [| 1.; 2.; 1.; 3.; 3.; 4. |] in
          let scale = Scale.linear ~domain:(0., 4.) () in
          within_one ~msg:"pixels"
            (page
               (area ~y:(num ~scale hi) ~y2:(num ~scale lo) ~fill:(dim 0) ()))
            (page (area ~y:(num ~scale v) ~fill:(dim 0) ~stack:`Zero ())));
      test "a dropped row splits the region" (fun () ->
          let d =
            drawn
              (layer [ area ~y:(num (f64 [| 1.; 2.; nan; 2.; 1.; 3. |])) () ])
          in
          equal (list int) [ 2 ]
            (List.map (fun (_, _, p) -> subpaths p) (fills mark_id d)));
      test "a row alone in its run is the rule from its baseline to its point"
        (fun () ->
          (* Clear of the panel's edges, where a rule asks for room. *)
          let x = Scale.linear ~domain:(-1., 7.) ()
          and y = Scale.linear ~domain:(-1., 5.) () in
          let red = const Color.red in
          let area hi lo =
            area ~x:(index ~scale:x 0)
              ~y:(num ~scale:y (f64 hi))
              ~y2:(num ~scale:y (f64 lo))
              ~fill:red ()
          and rule hi lo =
            rule ~x:(index ~scale:x 0)
              ~y:(num ~scale:y (f64 hi))
              ~y2:(num ~scale:y (f64 lo))
              ~stroke:red ()
          in
          (* The rows 0 and 5 are alone, and 2 and 3 a run. *)
          within_one ~msg:"pixels"
            (page
               (layer
                  [
                    area [| nan; nan; 2.; 3. |] [| 0.; 0.; 0.; 1. |];
                    rule
                      [| 1.; nan; nan; nan; nan; 4. |]
                      [| 0.; 0.; 0.; 0.; 0.; 2. |];
                  ]))
            (page
               (area
                  [| 1.; nan; 2.; 3.; nan; 4. |]
                  [| 0.; 0.; 0.; 1.; 0.; 2. |])));
      test "a series whose fill varies along it warns" (fun () ->
          let y = num (f64 [| 1.; 2.; 3. |]) in
          let d =
            drawn (layer [ area ~y ~fill:(num (f64 [| 1.; 2.; 3. |])) () ])
          in
          equal (list id) [ mark_id ] (warned d));
    ]

(* rect *)

(* [no_area_within (x0, x1) (y0, y1)] is whether the rectangle with these
   normalised extents has an area and meets the domain in none. *)
let no_area_within (x0, x1) (y0, y1) =
  let across a b =
    Float.min 1. (Float.max a b) -. Float.max 0. (Float.min a b)
  in
  x0 <> x1 && y0 <> y1 && (across x0 x1 <= 0. || across y0 y1 <= 0.)

(* [sides_within (x0, x1) (y0, y1)] is each side of the rectangle with these
   normalised extents that lies within the domain, edges included, cut to it, as
   its two ends. A side of zero length after the cut is left out, and every side
   of a rectangle that has an area and meets the domain in none. *)
let sides_within (x0, x1) (y0, y1) =
  let within v = 0. <= v && v <= 1. in
  let along a b ~at =
    let lo = Float.max 0. (Float.min a b)
    and hi = Float.min 1. (Float.max a b) in
    if within at && lo < hi then [ (lo, hi) ] else []
  in
  if no_area_within (x0, x1) (y0, y1) then []
  else
    List.concat
      [
        List.map (fun (a, b) -> ((a, y0), (b, y0))) (along x0 x1 ~at:y0);
        List.map (fun (a, b) -> ((a, y1), (b, y1))) (along x0 x1 ~at:y1);
        List.map (fun (a, b) -> ((x0, a), (x0, b))) (along y0 y1 ~at:x0);
        List.map (fun (a, b) -> ((x1, a), (x1, b))) (along y0 y1 ~at:x1);
      ]

(* [canonical segs] is [segs], each as its ends' coordinates, its lesser end
   first, sorted. Coordinates within a millionth of a point are ordered as
   equal, so that rounding errors order no two segments. *)
let canonical segs =
  let near a b = if Float.abs (a -. b) < 1e-6 then 0 else Float.compare a b in
  let rec order a b =
    match (a, b) with
    | x :: a, y :: b -> ( match near x y with 0 -> order a b | c -> c)
    | [], [] -> 0
    | [], _ -> -1
    | _, [] -> 1
  in
  let ends ((ax, ay), (bx, by)) =
    if order [ ax; ay ] [ bx; by ] <= 0 then [ ax; ay; bx; by ]
    else [ bx; by; ax; ay ]
  in
  List.sort order (List.map ends segs)

(* [segments_of ps] is the segments the paths [ps] stroke, a closed subpath's
   close being the segment back to its start, those of zero length left out. *)
let segments_of ps =
  let seg a b segs = if a = b then segs else (a, b) :: segs in
  let one segs p =
    let _, _, segs =
      Path.fold
        ~move:(fun (_, _, segs) x y -> ((x, y), (x, y), segs))
        ~line:(fun (s, c, segs) x y -> (s, (x, y), seg c (x, y) segs))
        ~cubic:(fun _ _ _ _ _ _ _ -> failf "a cubic in an outline")
        ~close:(fun (s, c, segs) -> (s, s, seg c s segs))
        ((nan, nan), (nan, nan), segs)
        p
    in
    segs
  in
  List.fold_left one [] ps

(* [outline f] is the paths the one mark of [f] strokes. *)
let outline f = List.map (fun (_, _, p) -> p) (strokes mark_id (drawn f))

(* [outlined f extents] states that the one mark of [f] strokes the sides of the
   rectangles of normalised [extents] that lie within the domain, and nothing
   else. *)
let outlined f extents =
  let at (u, v) =
    let p = in_domain (panel f) u v in
    (P2.x p, P2.y p)
  in
  let sides (xe, ye) =
    List.map (fun (a, b) -> (at a, at b)) (sides_within xe ye)
  in
  equal
    (list (list near))
    (canonical (List.concat_map sides extents))
    (canonical (segments_of (outline f)))

let red = const Color.red

(* A rect from [x0] to [x1] and [y0] to [y1] on scales of domain (0, 1), that on
   y reversed if [reverse]. *)
let unit_rect ~reverse (x0, x1) (y0, y1) =
  let sx = Scale.linear ~domain:(0., 1.) () in
  let sy = Scale.linear ~domain:(0., 1.) ~reverse () in
  let v a = f64 [| a |] in
  layer
    [
      rect
        ~x:(num ~scale:sx (v x0))
        ~x2:(num ~scale:sx (v x1))
        ~y:(num ~scale:sy (v y0))
        ~y2:(num ~scale:sy (v y1))
        ~stroke:red ();
    ]

(* Rectangles by their extents, whether y is reversed, their normalised extent
   on y, and the number of subpaths that stroke them: one per run of sides
   joined at corners within the domain. *)
let cut_rects =
  [
    ("within the domain", (0.2, 0.6), (0.2, 0.6), false, (0.2, 0.6), 1);
    ("on the domain's edges", (0., 1.), (0., 1.), false, (0., 1.), 1);
    ("leaving one side", (0.2, 0.6), (0.2, 1.5), false, (0.2, 1.5), 1);
    ("leaving two adjacent sides", (0.2, 1.5), (0.2, 1.5), false, (0.2, 1.5), 1);
    ( "leaving two opposite sides",
      (0.2, 0.6),
      (-0.5, 1.5),
      false,
      (-0.5, 1.5),
      2 );
    ("leaving all four sides", (-0.5, 1.5), (-0.5, 1.5), false, (-0.5, 1.5), 0);
    ("outside, touching a corner", (1., 1.5), (1., 1.5), false, (1., 1.5), 0);
    ("outside, along an edge", (1., 1.5), (0.2, 0.6), false, (0.2, 0.6), 0);
    ( "of zero width, leaving one side",
      (0.4, 0.4),
      (0.2, 1.5),
      false,
      (0.2, 1.5),
      1 );
    ( "of zero width, from an edge outward",
      (0.4, 0.4),
      (1., 1.5),
      false,
      (1., 1.5),
      0 );
    ( "of zero height, from an edge outward",
      (1., 1.5),
      (0.4, 0.4),
      false,
      (0.4, 0.4),
      0 );
    ( "leaving one side, y reversed",
      (0.2, 0.6),
      (0.2, 1.5),
      true,
      (0.8, -0.5),
      1 );
  ]

(* A filled and stroked rect from [x0] to [x1] and [y0] to [y1] on scales of
   domain (0, 3). *)
let rect_to_3 (x0, x1) (y0, y1) =
  let s = Scale.linear ~domain:(0., 3.) () in
  let v a = num ~scale:s (f64 [| a |]) in
  layer
    [ rect ~x:(v x0) ~x2:(v x1) ~y:(v y0) ~y2:(v y1) ~fill:red ~stroke:red () ]

(* Bars of [vs], on bands without padding along x and on a domain of (0, 6)
   along y, reversed if [reverse]. *)
let bars ~reverse vs =
  let y = num ~scale:(Scale.linear ~domain:(0., 6.) ~reverse ()) (f64 vs) in
  let x =
    strings
      ~scale:(Scale.band ~padding:0. ())
      (Array.mapi (fun i _ -> string_of_int i) vs)
  in
  layer [ rect ~x ~y ~stroke:red () ]

(* The normalised extents of bar [i] of [n], from [lo] to [hi] along y. *)
let bar_extents ?(reverse = false) n i lo hi =
  let u v = if reverse then 1. -. (v /. 6.) else v /. 6. in
  let n = Float.of_int n and i = Float.of_int i in
  ((i /. n, (i +. 1.) /. n), (u lo, u hi))

(* [lengths p] is the length each subpath of [p] strokes, a closed subpath's
   close included. *)
let lengths p =
  let step (x0, y0) (x1, y1) = Float.hypot (x1 -. x0) (y1 -. y0) in
  (* The lengths of the subpaths done, and the length, start and current point
     of the one being drawn. *)
  let finish (runs, cur) =
    match cur with Some (l, _, _) -> l :: runs | None -> runs
  in
  List.rev
    (finish
       (Path.fold
          ~move:(fun acc x y -> (finish acc, Some (0., (x, y), (x, y))))
          ~line:(fun (runs, cur) x y ->
            match cur with
            | Some (l, s, c) -> (runs, Some (l +. step c (x, y), s, (x, y)))
            | None -> (runs, None))
          ~cubic:(fun _ _ _ _ _ _ _ -> failf "a cubic in an outline")
          ~close:(fun (runs, cur) ->
            match cur with
            | Some (l, s, c) -> ((l +. step c s) :: runs, None)
            | None -> (runs, None))
          ([], None) p))

(* Law: a rect strokes the parts of its rectangle's sides within the domain and
   nothing else, none if it has an area and meets the domain in none, and a
   rectangle that leaves the domain strokes no subpath that draws no length,
   which a round cap would draw as a dot. *)
let outline_law ((x0, x1), (y0, y1), reverse) =
  let u v = if reverse then 1. -. v else v in
  let ye = (u y0, u y1) in
  let within (a, b) = 0. <= a && a <= 1. && 0. <= b && b <= 1. in
  let inside = within (x0, x1) && within ye in
  cover ~share:0.1 "within the domain" inside;
  cover ~share:0.1 "leaving it, with sides within it"
    ((not inside) && sides_within (x0, x1) ye <> []);
  cover ~share:0.1 "of zero width or height" (x0 = x1 || y0 = y1);
  cover ~share:0.1 "with an area, meeting the domain in none"
    (no_area_within (x0, x1) ye);
  let f = unit_rect ~reverse (x0, x1) (y0, y1) in
  outlined f [ ((x0, x1), ye) ];
  if not inside then
    equal ~msg:"subpaths that draw no length" int 0
      (List.length
         (List.filter (fun l -> l = 0.) (List.concat_map lengths (outline f))))

let gen_outline =
  let open Gen in
  let ends = one_of (List.map constant [ -0.5; 0.; 0.2; 0.6; 1.; 1.5 ]) in
  with_pp
    (fun ppf ((x0, x1), (y0, y1), reverse) ->
      Format.fprintf ppf "x %g to %g, y %g to %g%s" x0 x1 y0 y1
        (if reverse then ", reversed" else ""))
    (triple (pair ends ends) (pair ends ends) bool)

let rects =
  group "rect"
    [
      prop "an outline strokes the sides within the domain" gen_outline
        ~examples:
          [
            ((0.4, 0.4), (1., 1.5), false);
            ((1., 1.5), (0.4, 0.4), false);
            ((0.6, 0.6), (0., -0.5), true);
          ]
        outline_law;
      cases "an outline is one subpath per run of sides"
        ~id:(fun (n, _, _, _, _, _) -> n)
        cut_rects
        (fun (_, xe, ye, reverse, ye_normalised, runs) ->
          let f = unit_rect ~reverse xe ye in
          outlined f [ (xe, ye_normalised) ];
          equal ~msg:"runs" int runs
            (List.fold_left (fun n p -> n + subpaths p) 0 (outline f)));
      cases "a bar cut at the domain's edge is open there" ~id:fst
        [ ("upright", false); ("y reversed", true) ]
        (fun (_, reverse) ->
          let vs = [| 3.; 9.; 5.; 12.; 6.; 0. |] in
          let n = Array.length vs in
          outlined (bars ~reverse vs)
            (List.init n (fun i -> bar_extents ~reverse n i 0. vs.(i))));
      test "a stack cut at the domain's edge is open there" (fun () ->
          let v = Nx.create Nx.float64 [| 2; 2 |] [| 2.; 4.; 3.; 4. |] in
          let x = dim ~scale:(Scale.band ~padding:0. ()) 1 in
          let y = num ~scale:(Scale.linear ~domain:(0., 6.) ()) v in
          outlined
            (layer [ rect ~x ~y ~stack:`Zero ~stroke:red () ])
            [
              bar_extents 2 0 0. 2.;
              bar_extents 2 1 0. 4.;
              bar_extents 2 0 2. 5.;
              bar_extents 2 1 4. 8.;
            ]);
      cases "a rectangle meeting the domain in no area draws nothing" ~id:fst
        [
          ("right of it", ((3., 4.), (1., 2.)));
          ("left of it", ((-1., 0.), (1., 2.)));
          ("above it", ((1., 2.), (3., 4.)));
          ("below it", ((1., 2.), (-1., 0.)));
          ("at its corner", ((3., 4.), (3., 4.)));
        ]
        (fun (_, (xe, ye)) ->
          let d = drawn (rect_to_3 xe ye) in
          let counts l = List.map (fun (_, _, p) -> subpaths p) l in
          equal ~msg:"subpaths filled and stroked"
            (pair (list int) (list int))
            ([], [])
            (counts (fills mark_id d), counts (strokes mark_id d)));
      test "a dropped row draws no rectangle" (fun () ->
          let y = num ~scale:(Scale.linear ~domain:(0., 6.) ()) in
          let x = strings ~scale:(Scale.band ~padding:0. ()) in
          outlined
            (layer
               [
                 rect
                   ~x:(x [| "0"; "1"; "2" |])
                   ~y:(y (f64 [| 3.; nan; 6. |]))
                   ~stroke:red ();
               ])
            [ bar_extents 3 0 0. 3.; bar_extents 3 2 0. 6. ]);
      test "a rectangle of zero width on the domain's edge outlines it"
        (fun () ->
          outlined
            (rect_to_3 (3., 3.) (1., 2.))
            [ ((1., 1.), (1. /. 3., 2. /. 3.)) ]);
      test "stacked bars draw the bars of their cumulative sums" (fun () ->
          let m a = Nx.create Nx.float64 [| 2; 3 |] a in
          let v = m [| 1.; -2.; 3.; 2.; 1.; -1. |] in
          let lo = m [| 0.; 0.; 0.; 1.; 0.; 0. |]
          and hi = m [| 1.; -2.; 3.; 3.; 1.; -1. |] in
          within_one ~msg:"pixels"
            (page (rect ~x:(dim 1) ~y:(num hi) ~y2:(num lo) ~fill:(dim 0) ()))
            (page (rect ~x:(dim 1) ~y:(num v) ~fill:(dim 0) ~stack:`Zero ())));
      test "a stack over instants stacks the quantities of each instant"
        (fun () ->
          let x = time S (i64 [| 0L; 0L; 60L |])
          and x2 = time S (i64 [| 30L; 30L; 90L |]) in
          within_one ~msg:"pixels"
            (page
               (rect ~x ~x2
                  ~y:(num (f64 [| 1.; 3.; 3. |]))
                  ~y2:(num (f64 [| 0.; 1.; 0. |]))
                  ()))
            (page (rect ~x ~x2 ~y:(num (f64 [| 1.; 2.; 3. |])) ~stack:`Zero ())));
      test "a rect with a stroke alone is outlined only" (fun () ->
          let d =
            drawn
              (layer
                 [
                   rect ~x:(strings [| "a" |])
                     ~y:(num (f64 [| 1. |]))
                     ~stroke:(const Color.red) ();
                 ])
          in
          equal
            (pair int (list color))
            (0, [ Color.red ])
            (List.length (fills mark_id d), stroke_colors mark_id d));
    ]

(* frame *)

let framed_dots = dot ~x:(num (f64 [| 1.; 4. |])) ~y:(num (f64 [| 2.; 3. |])) ()

(* [path_segments p] is the straight segments of the path [p]. *)
let path_segments p =
  let _, segs =
    Path.fold
      ~move:(fun (_, segs) x y -> (Some (x, y), segs))
      ~line:(fun (c, segs) x y ->
        match c with
        | Some a -> (Some (x, y), (a, (x, y)) :: segs)
        | None -> (Some (x, y), segs))
      ~cubic:(fun (_, segs) _ _ _ _ x y -> (Some (x, y), segs))
      ~close:Fun.id (None, []) p
  in
  List.rev segs

(* [strokes_on_page d] is each stroke [d] paints, with its pen, its colour as
   the groups around it fade it, and the segments of its path, in drawing
   order. *)
let strokes_on_page d =
  let rec go fade acc (p : Picture.t) =
    match p with
    | Stroke s ->
        let c = Color.with_alpha (fade *. Color.alpha s.color) s.color in
        (s.stroke, c, path_segments s.path) :: acc
    | Group ps -> List.fold_left (go fade) acc ps
    | Opacity { opacity; picture } -> go (fade *. opacity) acc picture
    | Tag { picture; _ } | Clip { picture; _ } | Transform { picture; _ } ->
        go fade acc picture
    | Stamp _ | Glyphs _ | Fill _ | Image _ | Empty -> acc
  in
  List.rev (go 1. [] (Renderable.picture (Drawing.renderable d)))

(* [on_side box side seg] is [true] iff [seg] runs along the whole of [side] of
   [box], within a millionth of a point. *)
let on_side box side ((ax, ay), (bx, by)) =
  let near a b = Float.abs (a -. b) <= 1e-6 in
  let x0 = Box2.minx box and x1 = Box2.maxx box in
  let y0 = Box2.miny box and y1 = Box2.maxy box in
  let across a b u0 u1 = near (Float.min a b) u0 && near (Float.max a b) u1 in
  match side with
  | `Left -> near ax x0 && near bx x0 && across ay by y0 y1
  | `Right -> near ax x1 && near bx x1 && across ay by y0 y1
  | `Bottom -> near ay y0 && near by y0 && across ax bx x0 x1
  | `Top -> near ay y1 && near by y1 && across ax bx x0 x1

let box_sides = [ `Left; `Right; `Bottom; `Top ]

(* [lines_along d box side] is the width and colour of each line that [d] draws
   along the whole of [side] of [box]. *)
let lines_along d box side =
  List.concat_map
    (fun (pen, colour, segs) ->
      List.filter_map
        (fun seg ->
          if on_side box side seg then Some (Stroke.width pen, colour) else None)
        segs)
    (strokes_on_page d)

(* [side_lines ~theme size f] is, for each panel of [f] and each of its sides,
   the width and colour of each line drawn along the whole side. *)
let side_lines ?theme size f =
  let l = layout ?theme size (resolve f) in
  let d = draw ~density:1. l in
  List.concat_map
    (fun (p : Layout.panel) -> List.map (lines_along d p.box) box_sides)
    (Layout.panels l)

let width_colour = pair float_exact color

(* Axis lines are [0.08] em wide, in the ink at [0.6] of its opacity. *)
let axis_line theme =
  let ink = Theme.ink theme in
  (0.08 *. Theme.size theme, Color.with_alpha (0.6 *. Color.alpha ink) ink)

(* [ticks_of size id f] is the length of each tick of the guide [id] of [f] and
   how far along the guide it stands, from the first tick, increasing. *)
let ticks_of size guide f =
  let segs =
    under guide
      (function Picture.Stroke s -> Some (path_segments s.path) | _ -> None)
      (drawn ~size f)
    |> List.concat
  in
  let length ((ax, ay), (bx, by)) = Float.hypot (bx -. ax) (by -. ay) in
  let ticks = List.filter (fun s -> length s < 10.) segs in
  (* The side of a tick's guide is across it. *)
  let place ((ax, ay), (bx, _)) = if Float.equal ax bx then ax else ay in
  match List.sort (fun a b -> compare (place a) (place b)) ticks with
  | [] -> []
  | first :: _ as ticks ->
      List.map (fun s -> (place s -. place first, length s)) ticks

let unlabelled =
  let size = Size.panels 100. 100. in
  let x_axis = path [ Field "axis"; Field "x" ]
  and bar = path [ Field "legend"; Field "color"; Field "num" ] in
  let at scale v = dot ~x:(num ~scale (f64 v)) ~y:(num (f64 v)) () in
  let coloured scale v =
    layer [ rule ~x:(num (f64 v)) ~stroke:(num ~scale (f64 v)) () ]
  in
  let log ?steps () = Scale.log ~domain:(1., 100.) ?steps () in
  let ends = [| 1.; 100. |] in
  group "ticks without labels"
    [
      cases "every multiple of a power has a tick on" ~id:fst
        [
          ("a log axis", (x_axis, at (log ()) ends));
          ("a log colour bar", (bar, coloured (log ()) ends));
        ]
        (fun (_, (guide, f)) ->
          let ticks = ticks_of size guide f in
          let expected =
            List.init 9 (fun k -> Float.log10 (Float.of_int (k + 1)))
            @ List.init 10 (fun k -> 1. +. Float.log10 (Float.of_int (k + 1)))
          in
          let last = fst (List.nth ticks (List.length ticks - 1)) in
          equal (list near) expected
            (List.map (fun (p, _) -> 2. *. p /. last) ticks);
          let long, short = List.partition (fun (_, l) -> l > 2.75) ticks in
          List.iter (fun (_, l) -> equal near 3.5 l) long;
          List.iter (fun (_, l) -> equal near 2. l) short;
          greater int ~than:1 (List.length long);
          greater int ~than:1 (List.length short));
      cases "no tick is without a label on" ~id:fst
        [
          ("a linear axis", (x_axis, at (Scale.linear ()) ends));
          ("a stepped log bar", (bar, coloured (log ~steps:`Ticks ()) ends));
          ( "a log axis of written ticks",
            (x_axis, at (Scale.log ~ticks:[| 1.; 10.; 100. |] ()) ends) );
        ]
        (fun (_, (guide, f)) ->
          let ticks = ticks_of size guide f in
          greater int ~than:1 (List.length ticks);
          List.iter (fun (_, l) -> equal near 3.5 l) ticks);
    ]

let framed f = layer [ f; frame () ]

let frames =
  let size = Size.panels 100. 80. in
  group "frame"
    [
      cases
        "each side of a framed panel draws one line, in the axis line's tone"
        ~id:(fun (name, _, _) -> name)
        [
          ("dots", 1, framed framed_dots);
          ("the frame written first", 1, layer [ frame (); framed_dots ]);
          ("two frames", 1, layer [ framed_dots; frame (); frame () ]);
          ( "x on the top",
            1,
            framed (layer [ framed_dots; axis ~side:`Top "x" ]) );
          ( "y on the right",
            1,
            framed (layer [ framed_dots; axis ~side:`Right "y" ]) );
          ( "axes hidden",
            1,
            framed
              (layer
                 [ framed_dots; axis ~show:false "x"; axis ~show:false "y" ]) );
          ( "facets",
            2,
            framed
              (dot
                 ~x:(num (f64 [| 1.; 4.; 2. |]))
                 ~y:(num (f64 [| 2.; 3.; 1. |]))
                 ~fx:(strings [| "p"; "q"; "q" |])
                 ()) );
          ( "a grid of framed cells",
            2,
            grid [ [ framed framed_dots; framed (other ()) ] ] );
          ( "a frame over a grid",
            2,
            framed (grid [ [ framed_dots ]; [ other () ] ]) );
          ("an image", 1, framed (image (Nx.ones Nx.float32 [| 4; 4 |])));
          ("under clip", 1, clip (framed framed_dots));
          ( "a clipped grid of framed cells",
            2,
            clip (grid [ [ framed framed_dots; framed (other ()) ] ]) );
        ]
        (fun (_, panels, f) ->
          let lines = side_lines size f in
          equal ~msg:"sides" int (4 * panels) (List.length lines);
          List.iter
            (equal (list width_colour) [ axis_line Theme.default ])
            lines);
      cases "two lines of a panel meet in a whole corner of one tone" ~id:fst
        [
          ("a frame", (framed framed_dots, [ (0, 0); (0, 1); (1, 0); (1, 1) ]));
          ("two axes", (framed_dots, [ (0, 0) ]));
        ]
        (fun (_, (f, corners)) ->
          (* At 100 pixels a point, the line of 0.8 points covers 80. *)
          let density = 100. and size = Size.panels 12. 10. in
          let d = drawn ~density ~size f in
          let px = Raster.render ~density (Drawing.renderable d) in
          let h = Nx.dim 0 px and box = (panel ~size f).box in
          let at (x, y) =
            let row = h - 1 - Float.to_int (y *. density) in
            Nx.to_array (Nx.get [ row; Float.to_int (x *. density) ] px)
          in
          let x i = if i = 0 then Box2.minx box else Box2.maxx box
          and y j = if j = 0 then Box2.miny box else Box2.maxy box in
          let tone = at (Box2.minx box, (y 0 +. y 1) /. 2.) in
          List.iter
            (fun (i, j) ->
              List.iter
                (fun (dx, dy) ->
                  equal (array int) tone (at (x i +. dx, y j +. dy)))
                [
                  (0., 0.);
                  (0.35, 0.35);
                  (0.35, -0.35);
                  (-0.35, 0.35);
                  (-0.35, -0.35);
                ])
            corners);
      test "a frame takes the theme's ink" (fun () ->
          List.iter
            (equal (list width_colour) [ axis_line Theme.dark ])
            (side_lines ~theme:Theme.dark size (framed framed_dots)));
      test "a frame paints with the axes, over the marks" (fun () ->
          let f = layer [ frame (); rect ~fill:(const Color.red) () ] in
          let box = (panel ~size f).box in
          let along seg =
            List.exists (fun side -> on_side box side seg) box_sides
          in
          let painted =
            collect
              (function
                | Picture.Fill { color; _ } when Color.equal color Color.red ->
                    Some "mark"
                | Picture.Stroke s when List.exists along (path_segments s.path)
                  ->
                    Some "line"
                | _ -> None)
              (drawn ~size f)
          in
          equal (list string) [ "mark"; "line"; "line"; "line"; "line" ] painted);
    ]

(* rule *)

let span = Scale.linear ~domain:(0., 4.) ()
let on_span a = num ~scale:span (f64 a)

(* [segment_boxes r] is the box of each stroke of the rule [r], and the box of
   each pair of normalised positions of [expected] in its panel. *)
let segment_boxes r expected =
  let f = layer [ r ] in
  let at = in_domain (panel f) in
  ( List.map
      (fun ((u0, v0), (u1, v1)) -> corners (Box2.of_pts (at u0 v0) (at u1 v1)))
      expected,
    List.map
      (fun (_, _, p) -> corners (Option.get (Path.bounds p)))
      (strokes mark_id (drawn f)) )

let rules =
  group "rule"
    [
      cases "a rule draws the segment its positions give"
        ~id:(fun (n, _, _) -> n)
        [
          ( "x alone crosses the panel",
            rule ~x:(on_span [| 1. |]) (),
            [ ((0.25, 0.), (0.25, 1.)) ] );
          ( "x and y make a stem from zero to y",
            rule ~x:(on_span [| 1. |]) ~y:(on_span [| 3. |]) (),
            [ ((0.25, 0.), (0.25, 0.75)) ] );
          ( "y alone crosses the panel",
            rule ~y:(on_span [| 3. |]) (),
            [ ((0., 0.75), (1., 0.75)) ] );
          ( "x given by edges and y are a step a cell",
            rule
              ~x:(edges (on_span [| 0.; 1.; 3. |]))
              ~y:(on_span [| 3.; 2. |])
              (),
            [ ((0., 0.75), (0.25, 0.75)); ((0.25, 0.5), (0.75, 0.5)) ] );
          ( "a position on a band scale is its band's centre",
            rule ~x:(strings [| "a"; "b" |]) (),
            [ ((0.25, 0.), (0.25, 1.)); ((0.75, 0.), (0.75, 1.)) ] );
        ]
        (fun (_, r, expected) ->
          let expected, got = segment_boxes r expected in
          equal (list (list near)) expected got);
      test "x, x2, y and y2 draw the segment from (x, y) to (x2, y2)" (fun () ->
          let f =
            layer
              [
                rule ~x:(on_span [| 1. |]) ~x2:(on_span [| 2. |])
                  ~y:(on_span [| 3. |]) ~y2:(on_span [| 1. |]) ();
              ]
          in
          let at u v =
            let p = in_domain (panel f) u v in
            (P2.x p, P2.y p)
          in
          equal
            (list (pair near near))
            [ at 0.25 0.75; at 0.5 0.25 ]
            (List.concat_map
               (fun (_, _, p) -> points_of p)
               (strokes mark_id (drawn f))));
      test "a rule is stroked in the ink at the line width with butt caps"
        (fun () ->
          let th = Theme.default in
          let d = drawn (layer [ rule ~y:(Hugin.floats [| 0.5 |]) () ]) in
          equal
            (list (pair stroke_t color))
            [ (Stroke.v ~cap:`Butt (0.15 *. Theme.size th), Theme.ink th) ]
            (List.map (fun (s, c, _) -> (s, c)) (strokes mark_id d)));
      prop "a constant solid dash draws what no dash draws" gen_column
        (solid_law (fun dash y -> rule ?dash ~y:(num y) ()));
      cases "a stroke's dash is the pattern's lengths times its width"
        ~id:pattern_id pattern_cases
        (pattern_case (fun d w ->
             rule ~dash:(const d) ~width:(const w)
               ~y:(num (f64 [| 1.; 2.; 3. |]))
               ()));
    ]

(* abline *)

(* Position scales of each transform, a line [y = m x + 1] over data from [(1,
   3)] to [(100, 201)], whether it is a segment, and whether it spans the x
   domain or leaves through the top of the y domain. A log y over a linear x
   states its domain, from [1] to [1000], which holds the line's start where x
   is zero. *)
let transforms =
  let lin name = Scale.linear ~name () and log name = Scale.log ~name () in
  let decades = (1., 1000.) in
  [
    ("linear", (lin "x", lin "y", 2., `Segment, `Across));
    ("log x", (log "x", lin "y", 2., `Curve, `Across));
    ( "log y",
      (lin "x", Scale.log ~name:"y" ~domain:decades (), 2., `Curve, `Across) );
    ("log x and y", (log "x", log "y", 2., `Curve, `Across));
    ("linear, cut at the top", (lin "x", lin "y", 20., `Segment, `Top));
    ( "clamped y",
      (lin "x", Scale.linear ~name:"y" ~clamp:true (), 20., `Segment, `Top) );
    ( "clamped log y",
      ( lin "x",
        Scale.log ~name:"y" ~domain:decades ~clamp:true (),
        20.,
        `Curve,
        `Top ) );
  ]

(* The points are inverted through the panel's domain and the scales, logarithms
   included, whose rounding errors are a few ulps relative: 1e-9 tells a point
   off the line from them. *)
let equation_case (_, (sx, sy, m, shape, exit)) =
  let f =
    layer
      [
        dot
          ~x:(num ~scale:sx (f64 [| 1.; 100. |]))
          ~y:(num ~scale:sy (f64 [| 3.; 201. |]))
          ();
        abline ~slope:(const m) ~intercept:(const 1.) ();
      ]
  in
  let r = resolve f in
  let l = layout (Size.panels 100. 100.) r in
  let d = (List.hd (Layout.panels l)).domain in
  let fx = Resolved.scale r sx and fy = Resolved.scale r sy in
  let pts =
    List.concat_map
      (fun (_, _, p) -> points_of p)
      (strokes second_id (draw ~density:1. l))
  in
  let n = List.length pts in
  (match shape with
  | `Segment -> equal ~msg:"a segment" int 2 n
  | `Curve -> greater ~msg:"a curve" int ~than:20 n);
  let uvs =
    List.map
      (fun (px, py) ->
        let u = (px -. Box2.minx d) /. Box2.w d
        and v = (py -. Box2.miny d) /. Box2.h d in
        let x = Option.get (Scale.invert fx u)
        and y = Option.get (Scale.invert fy v) in
        equal
          ~msg:(Printf.sprintf "(%g, %g)" px py)
          (float_rel ~rel:1e-9 ~abs:0.)
          ((m *. x) +. 1.)
          y;
        (u, v))
      pts
  in
  let most f = List.fold_left (fun a uv -> Float.max a (f uv)) 0. uvs in
  equal ~msg:"from the domain's start" near 0.
    (List.fold_left (fun a (u, _) -> Float.min a u) 1. uvs);
  match exit with
  | `Across -> equal ~msg:"to its end" near 1. (most fst)
  | `Top -> equal ~msg:"to its top" near 1. (most snd)

let gen_coefficient =
  Gen.frequency
    [
      (4, Gen.float_range (-10.) 10.);
      ( 1,
        Gen.of_list ~pp:Format.pp_print_float
          [ 0.; nan; Float.infinity; 1e300; -1e300 ] );
    ]

let unchanged_law (m, c) =
  let dots = dot ~x:(num (f64 [| 1.; 4. |])) ~y:(num (f64 [| -2.; 7. |])) () in
  let scales f =
    let r = resolve f in
    ( Resolved.scale r (Scale.linear ~name:"x" ()),
      Resolved.scale r (Scale.linear ~name:"y" ()) )
  in
  equal (pair fscale fscale)
    (scales (layer [ dots ]))
    (scales
       (layer
          [
            dots; abline ~slope:(const m) ~intercept:(num (f64 [| c; 0. |])) ();
          ]))

let ablines =
  group "abline"
    [
      cases "the points of an abline satisfy its equation" ~id:fst transforms
        equation_case;
      prop "an abline leaves every fitted scale as it was"
        (Gen.pair gen_coefficient gen_coefficient)
        unchanged_law;
      cases "an abline of slope 0 draws a segment across the x domain"
        ~id:string_of_float [ 1.5; 2.; 3.25 ] (fun c ->
          (* The dots fit both domains to (1, 4). *)
          let dots =
            dot ~x:(num (f64 [| 1.; 4. |])) ~y:(num (f64 [| 1.; 4. |])) ()
          in
          let f =
            layer [ dots; abline ~slope:(const 0.) ~intercept:(const c) () ]
          in
          let at u =
            let p = in_domain (panel f) u ((c -. 1.) /. 3.) in
            (P2.x p, P2.y p)
          in
          equal
            (list (pair near near))
            [ at 0.; at 1. ]
            (List.concat_map
               (fun (_, _, p) -> points_of p)
               (strokes second_id (drawn f))));
      test "an abline over a band x draws nothing, with a warning" (fun () ->
          let d =
            drawn
              (layer
                 [
                   dot
                     ~x:(strings [| "a"; "b" |])
                     ~y:(num (f64 [| 1.; 4. |]))
                     ();
                   abline ~slope:(const 1.) ~intercept:(const 0.) ();
                 ])
          in
          equal
            (pair int (list id))
            (0, [ second_id ])
            (List.length (strokes second_id d), warned d));
    ]

(* text *)

let label ?dx ?dy () =
  layer
    [
      Hugin.text ?dx ?dy ~x:(const 0.5) ~y:(const 0.5)
        ~text:(strings [| "Hi" |]) ();
    ]

let text_box f =
  match tags mark_id (drawn f) with
  | [ (_, p) ] -> Option.get (Picture.bounds p)
  | l -> failf "%d tags" (List.length l)

(* [runs_of p] is each glyph run [p] paints, as glyphs at the origin, with the
   map from its coordinates to the page. *)
let runs_of p =
  let rec go m acc (p : Picture.t) =
    match p with
    | Glyphs g ->
        ( Affine.(m * translate (P2.x g.at) (P2.y g.at)),
          Picture.glyphs g.color (P2.v 0. 0.) g.run )
        :: acc
    | Group ps -> List.fold_left (go m) acc ps
    | Transform t -> go Affine.(m * t.m) acc t.picture
    | Tag { picture; _ } | Clip { picture; _ } | Opacity { picture; _ } ->
        go m acc picture
    | Empty | Fill _ | Stroke _ | Image _ | Stamp _ -> acc
  in
  List.rev (go Affine.id [] p)

(* Runs compare by their glyphs and colours, maps within [tol]. *)
let placed_run =
  let pp ppf ((m : Affine.t), g) =
    Format.fprintf ppf "%a under %a" Picture.pp g Affine.pp m
  in
  let coefficients (m : Affine.t) = [ m.xx; m.yx; m.xy; m.yy; m.x0; m.y0 ] in
  Testable.make ~pp ~equal:(fun (m, g) (n, g') ->
      Picture.equal g g'
      && List.for_all2
           (fun u v -> Float.abs (u -. v) <= tol)
           (coefficients m) (coefficients n))

let halign_of = function
  | `Left -> "`Left"
  | `Center -> "`Center"
  | `Right -> "`Right"

let valign_of = function
  | `Top -> "`Top"
  | `Cap -> "`Cap"
  | `Middle -> "`Middle"
  | `Baseline -> "`Baseline"
  | `Bottom -> "`Bottom"

let haligns = [ `Left; `Center; `Right ]
let valigns = [ `Top; `Cap; `Middle; `Baseline; `Bottom ]

(* [labels ?angle ~halign ~valign rows] is a text mark of the [(x, y, s)]
   [rows], x and y on the unit domain. *)
let labels ?angle ?dx ?dy ?halign ?valign rows =
  let at f = num ~scale:unit_scale (f64 (Array.of_list (List.map f rows))) in
  layer
    [
      Hugin.text ?angle ?dx ?dy ?halign ?valign
        ~x:(at (fun (x, _, _) -> x))
        ~y:(at (fun (_, y, _) -> y))
        ~text:(strings (Array.of_list (List.map (fun (_, _, s) -> s) rows)))
        ();
    ]

let mark_runs d = List.concat_map runs_of (outermost mark_id d)

let gen_labels =
  let row =
    Gen.pair
      (Gen.triple (Gen.float_range 0. 1.) (Gen.float_range 0. 1.)
         (Gen.of_list [ "Hi"; "x"; "A b" ]))
      (Gen.triple (Gen.float_range (-7.) 7.)
         (Gen.float_range (-10.) 10.)
         (Gen.float_range (-10.) 10.))
  in
  let pp ppf (rows, (halign, valign), constant) =
    let row ppf ((x, y, s), (a, dx, dy)) =
      Format.fprintf ppf "%S at (%h, %h) turned %h, off (%h, %h)" s x y a dx dy
    in
    Format.fprintf ppf "@[<v>%s %s%s@ %a@]" (halign_of halign)
      (valign_of valign)
      (if constant then ", the first angle" else "")
      (Format.pp_print_list row) rows
  in
  Gen.with_pp pp
  @@ Gen.triple
    (Gen.list ~size:(Gen.int_range 1 3) row)
    (Gen.pair
       (Gen.of_list
          ~pp:(fun ppf a -> Format.pp_print_string ppf (halign_of a))
          haligns)
       (Gen.of_list
          ~pp:(fun ppf a -> Format.pp_print_string ppf (valign_of a))
          valigns))
    Gen.bool

(* A row of one line of one face draws one run, so the runs of [labels] are its
   rows in order. *)
let turned_labels (rows, (halign, valign), constant) =
  let column f = Array.of_list (List.map f rows) in
  let angles = column (fun (_, (a, _, _)) -> a) in
  let angle r = if constant then angles.(0) else angles.(r) in
  let channel = if constant then const angles.(0) else num (f64 angles) in
  let dx = num (f64 (column (fun (_, (_, dx, _)) -> dx)))
  and dy = num (f64 (column (fun (_, (_, _, dy)) -> dy))) in
  let places = List.map fst rows in
  let upright = labels ~dx ~dy ~halign ~valign places
  and turned = labels ~angle:channel ~dx ~dy ~halign ~valign places in
  (* Each figure keeps room for its own texts, so a point moves between them. *)
  let point f r =
    let x, y, _ = List.nth places r in
    let d = (panel f).domain in
    (Box2.minx d +. (x *. Box2.w d), Box2.miny d +. (y *. Box2.h d))
  in
  let turn r ((m : Affine.t), g) =
    let x, y = point upright r and x', y' = point turned r in
    (Affine.(translate x' y' * rotate (angle r) * translate (-.x) (-.y) * m), g)
  in
  let expected = List.mapi turn (mark_runs (drawn upright)) in
  equal ~msg:"a run per row" int (List.length rows) (List.length expected);
  equal (list placed_run) expected (mark_runs (drawn turned))

let texts_marks =
  group "text"
    [
      cases
        "the anchor, dx right and dy above the point, is where the text aligns"
        ~id:(fun (h, v) -> halign_of h ^ " " ^ valign_of v)
        (List.concat_map (fun h -> List.map (fun v -> (h, v)) valigns) haligns)
        (fun (halign, valign) ->
          (* Placed by Mark.text, on the scales of [labels]. *)
          let half = num ~scale:unit_scale (f64 [| 0.5 |]) in
          let set =
            Mark.v ~name:"set"
              [ Mark.bind Role.x half; Mark.bind Role.y half ]
              (fun r ->
                let xs, ys = Mark.points r in
                Mark.text ~halign ~valign r (Theme.ink Theme.default)
                  (P2.v (xs.(0) +. 3.) (ys.(0) +. 2.))
                  (Text.v "Hi"))
          in
          equal (list placed_run)
            (mark_runs (drawn (layer [ set ])))
            (mark_runs
               (drawn
                  (labels ~halign ~valign ~dx:(const 3.) ~dy:(const 2.)
                     [ (0.5, 0.5, "Hi") ]))));
      prop "a row's text is its text at angle 0 turned about its point"
        ~examples:
          [
            ( [ ((0.5, 0.5, "Hi"), (Float.pi /. 2., 4., 0.)) ],
              (`Left, `Middle),
              true );
            ( [
                ((0.2, 0.3, "x"), (1., 3., -2.));
                ((0.7, 0.6, "A b"), (-2., -5., 6.));
              ],
              (`Right, `Top),
              false );
          ]
        gen_labels turned_labels;
      cases "a label starting 4 points after its point stands beside it"
        ~id:(fun (s, _) -> s)
        [
          ("at 0, right of it", (0., `Right));
          ("at a quarter turn, above it", (Float.pi /. 2., `Above));
          ("at a half turn, left of it", (Float.pi, `Left));
          ("at three quarters, below it", (-.Float.pi /. 2., `Below));
        ]
        (fun (_, (a, side)) ->
          let f =
            labels ~angle:(const a) ~halign:`Left ~dx:(const 4.)
              [ (0.5, 0.5, "Hi") ]
          in
          let p = Coord.point (panel f).projection 0.5 0.5 in
          let b = text_box f in
          let across lo hi v =
            less ~msg:"from" float_exact ~than:v lo;
            less ~msg:"to" float_exact ~than:hi v
          in
          match side with
          | `Right ->
              greater ~msg:"left edge" float_exact
                ~than:(P2.x p +. 4.)
                (Box2.minx b +. 0.5);
              across (Box2.miny b) (Box2.maxy b) (P2.y p)
          | `Above ->
              greater ~msg:"bottom" float_exact
                ~than:(P2.y p +. 4. -. 0.5)
                (Box2.miny b);
              across (Box2.minx b) (Box2.maxx b) (P2.x p)
          | `Left ->
              less ~msg:"right edge" float_exact
                ~than:(P2.x p -. 4. +. 0.5)
                (Box2.maxx b);
              across (Box2.miny b) (Box2.maxy b) (P2.y p)
          | `Below ->
              less ~msg:"top" float_exact
                ~than:(P2.y p -. 4. +. 0.5)
                (Box2.maxy b);
              across (Box2.minx b) (Box2.maxx b) (P2.x p));
      test "a text of several lines turns as one block" (fun () ->
          let f a = labels ?angle:a ~dx:(const 3.) [ (0.5, 0.5, "1\n23") ] in
          let p = Coord.point (panel (f None)).projection 0.5 0.5 in
          let a = 0.7 in
          let x = P2.x p and y = P2.y p in
          let turn (m, g) =
            (Affine.(translate x y * rotate a * translate (-.x) (-.y) * m), g)
          in
          let upright = mark_runs (drawn (f None)) in
          equal ~msg:"two lines" int 2 (List.length upright);
          equal (list placed_run) (List.map turn upright)
            (mark_runs (drawn (f (Some (const a))))));
      test "an angle of 0. draws what no angle draws" (fun () ->
          let f ?angle () =
            drawn (labels ?angle ~dx:(const 2.) [ (0.5, 0.5, "Hi") ])
          in
          equal drawing (f ()) (f ~angle:(const 0.) ()));
      test "a row whose dx is missing is dropped" (fun () ->
          equal int 1
            (List.length
               (mark_runs
                  (drawn
                     (labels
                        ~dx:(num (f64 [| nan; 1. |]))
                        [ (0.2, 0.2, "Hi"); (0.6, 0.6, "Hi") ])))));
      cases "an angle, dx or dy with a title raises" ~id:Fun.id
        [ "angle"; "dx"; "dy" ] (fun role ->
          let c = num ~title:"a" (f64 [| 1. |]) in
          let angle, dx, dy =
            match role with
            | "angle" -> (Some c, None, None)
            | "dx" -> (None, Some c, None)
            | _ -> (None, None, Some c)
          in
          raises_match Exn.invalid_arg (fun () ->
              Hugin.text ?angle ?dx ?dy ~x:(const 0.5) ~y:(const 0.5)
                ~text:(strings [| "a" |]) ()));
      test
        "a swatch is its letter centred and upright, however texts are placed"
        (fun () ->
          let swatches ?angle ?halign ?valign ?dx ?dy () =
            let is_legend (t : Picture.tag) =
              List.mem (Nx.Ptree.Path.Field "legend")
                (Nx.Ptree.Path.segments t.id)
            in
            List.concat
              (collect
                 (function
                   | Picture.Tag { tag; picture } when is_legend tag ->
                       Some (runs_of picture)
                   | _ -> None)
                 (drawn
                    (Hugin.text ?angle ?halign ?valign ?dx ?dy
                       ~fill:(strings [| "a"; "b" |])
                       ~x:(num (f64 [| 1.; 2. |]))
                       ~y:(num (f64 [| 1.; 2. |]))
                       ~text:(strings [| "a"; "b" |])
                       ())))
          in
          equal (list placed_run) (swatches ())
            (swatches ~angle:(const 1.) ~halign:`Left ~valign:`Top
               ~dx:(const 4.) ~dy:(const (-4.)) ()));
      test "texts of one alignment are equal, of two are not" (fun () ->
          let t ?halign () =
            Hugin.text ?halign ~x:(const 0.5) ~y:(const 0.5)
              ~text:(strings [| "a" |]) ()
          in
          let figure = Testable.of_equal Hugin.equal in
          equal figure (t ~halign:`Left ()) (t ~halign:`Left ());
          not_equal figure (t ~halign:`Left ()) (t ()));
      test "dx and dy move a text right and up, in points" (fun () ->
          let b = text_box (label ())
          and b' = text_box (label ~dx:(const 3.) ~dy:(const 2.) ()) in
          equal (pair near near)
            (Box2.minx b +. 3., Box2.miny b +. 2.)
            (Box2.minx b', Box2.miny b'));
      test "a text is painted in the ink by default" (fun () ->
          equal (list color)
            [ Theme.ink Theme.default ]
            (under mark_id
               (function Picture.Glyphs g -> Some g.color | _ -> None)
               (drawn (label ()))));
      test "a text is set as Mark.text centres it on its point" (fun () ->
          let at f =
            under mark_id
              (function
                | Picture.Glyphs g -> Some (P2.x g.at, P2.y g.at) | _ -> None)
              (drawn f)
          in
          let centred =
            Mark.v ~name:"centred" [] (fun r ->
                let p = Coord.point (Mark.projection r) 0.5 0.5 in
                Mark.text r Color.black p (Text.v "Hi"))
          in
          equal (list (pair near near)) (at (layer [ centred ])) (at (label ())));
      test "a text whose script needs shaping warns" (fun () ->
          (* Beh and alef, which the default faces have. *)
          let word = "\u{0628}\u{0627}" in
          let mark =
            Hugin.text ~x:(const 0.5) ~y:(const 0.5) ~text:(strings [| word |])
              ()
          in
          match Drawing.warnings (drawn (layer [ mark ])) with
          | [ (at, msg) ] ->
              equal id mark_id at;
              contains ~sub:word msg;
              contains ~sub:"right to left" msg
          | ws -> failf "%d warnings" (List.length ws));
      test "a character no face has warns" (fun () ->
          let d =
            drawn
              (layer
                 [
                   Hugin.text ~x:(const 0.5) ~y:(const 0.5)
                     ~text:(strings [| "\u{10FFFD}" |])
                     ();
                 ])
          in
          equal (list id) [ mark_id ] (warned d));
    ]

(* image *)

let image_pixels px =
  match images (drawn (image px)) with
  | [ (_, got) ] -> Nx.to_array got
  | l -> failf "%d images" (List.length l)

let images_marks =
  group "image"
    [
      test
        "a float component is clamped and paints the level nearest 255 times \
         it, halves rounding up" (fun () ->
          (* 255 times the float32 nearest 2.5 / 255 is 2.5 in float32, and 255
             times 0.5039215683937073 is 128.5 in float32 and 128.49999994 in
             float64. *)
          let vs =
            [|
              2.;
              Float.infinity;
              -0.5;
              -0.;
              0.5;
              0.009803921915590763;
              0.5039215683937073;
            |]
          in
          let px = Nx.create Nx.float32 [| 1; Array.length vs; 1 |] vs in
          let grey l = [ l; l; l; 255 ] in
          equal (array int)
            (Array.of_list
               (List.concat_map grey [ 255; 255; 0; 0; 128; 3; 129 ]))
            (image_pixels px));
      test "a uint8 component paints its own level" (fun () ->
          let px = Nx.create Nx.uint8 [| 1; 1; 4 |] [| 0; 7; 128; 255 |] in
          equal (array int) [| 0; 7; 128; 255 |] (image_pixels px));
      test "an image covers 0 to w on x and 0 to h on y, unrounded" (fun () ->
          let r = resolve (image (Nx.zeros Nx.uint8 [| 7; 13 |])) in
          let domain name =
            let (Scale.Floats (a, b)) =
              Scale.domain (Resolved.scale r (Scale.linear ~name ()))
            in
            (a, b)
          in
          equal
            (pair (pair float_exact float_exact) (pair float_exact float_exact))
            ((0., 13.), (0., 7.))
            (domain "x", domain "y"));
      test "an image's row 0 is at the top" (fun () ->
          let r = resolve (image (Nx.zeros Nx.uint8 [| 7; 13 |])) in
          let y = Resolved.scale r (Scale.linear ~name:"y" ()) in
          equal
            (pair float_exact float_exact)
            (1., 0.)
            (Scale.normalize y 0., Scale.normalize y 7.));
      test "an image has no axis" (fun () ->
          let d = drawn (image (Nx.zeros Nx.uint8 [| 7; 13 |])) in
          equal (list id) []
            (collect
               (function
                 | Picture.Tag { tag; _ }
                   when List.mem (Nx.Ptree.Path.Field "axis")
                          (Nx.Ptree.Path.segments tag.id) ->
                     Some tag.id
                 | _ -> None)
               d));
      test "a pixel with a NaN component paints nothing" (fun () ->
          let px =
            Nx.create Nx.float32 [| 1; 2; 3 |] [| nan; 0.; 0.; 0.; 0.; 1. |]
          in
          equal (array int) [| 0; 0; 0; 0; 0; 0; 255; 255 |] (image_pixels px));
    ]

(* contour *)

let grid34 =
  Nx.init Nx.float64 [| 3; 4 |] (fun i -> Float.of_int (i.(0) * i.(1)))

(* How a contour's steps are faded: not at all, by its opacity, or by a scheme
   whose colours share one alpha or differ in alpha. *)
type paint = Opaque | Opacity of float | One_alpha of float | Mixed_alphas

let pp_paint ppf = function
  | Opaque -> Format.fprintf ppf "opaque"
  | Opacity a -> Format.fprintf ppf "opacity %g" a
  | One_alpha a -> Format.fprintf ppf "colours of alpha %g" a
  | Mixed_alphas -> Format.fprintf ppf "colours of mixed alphas"

let hues = Scheme.colors 5 Scheme.okabe_ito

let paint_scheme = function
  | Opaque | Opacity _ -> Theme.scheme Theme.default
  | One_alpha a -> Scheme.ramp (Array.map (Color.with_alpha a) hues)
  | Mixed_alphas ->
      Scheme.palette
        (Array.mapi
           (fun i c -> Color.with_alpha (0.5 +. (0.1 *. Float.of_int i)) c)
           hues)

let paint_opacity = function Opacity a -> Some (const a) | _ -> None

(* [stepped_fill paint bands] is the fill scale of domain 0 to 1 stepping at
   [bands] equal steps, coloured as [paint] says. *)
let stepped_fill paint bands =
  let at =
    Array.init (bands - 1) (fun k -> Float.of_int (k + 1) /. Float.of_int bands)
  in
  Scale.linear ~domain:(0., 1.) ~steps:(`At at) ~scheme:(paint_scheme paint) ()

(* [bare m] is [m] without axes, so that only [m] paints in its panel. *)
let bare m = layer [ m; axis ~show:false "x"; axis ~show:false "y" ]
let bump_n = 60

(* [bump ~k ~cx ~cy] samples [exp (-k ((x - cx)² + (y - cy)²))] at 60 × 60
   points of the unit square. *)
let bump ~k ~cx ~cy =
  let at i = Float.of_int i /. Float.of_int (bump_n - 1) in
  Nx.init Nx.float64 [| bump_n; bump_n |] (fun i ->
      let x = at i.(1) -. cx and y = at i.(0) -. cy in
      Float.exp (-.k *. ((x *. x) +. (y *. y))))

let seam_size = Size.figure 300. 240.

(* [domain_px ~density ~size f] is the width and height, in device pixels at
   [density], of the domain of the one panel of [f] laid out at [size]. *)
let domain_px ~density ~size f =
  let projection = (panel ~size f).projection in
  let a = Coord.point projection 0. 0. and b = Coord.point projection 1. 1. in
  ( Float.abs (P2.x b -. P2.x a) *. density,
    Float.abs (P2.y b -. P2.y a) *. density )

(* [paper ~density ~size f alpha] renders [f], laid out at [size], on
   transparent paper at [density], and is the number of pixels that the domain
   of its one panel covers whole, and the number of those whose alpha is more
   than 2 levels from [alpha]: the pixels through which the paper shows. *)
let paper ~density ~size f alpha =
  let img =
    Raster.render ~density
      (Drawing.renderable (drawn ~theme:transparent ~density ~size f))
  in
  let projection = (panel ~size f).projection in
  let a = Coord.point projection 0. 0. and b = Coord.point projection 1. 1. in
  let x0 = Float.min (P2.x a) (P2.x b) and x1 = Float.max (P2.x a) (P2.x b) in
  (* Rows count from the page's top, at y = h. *)
  let h = Float.of_int (Nx.shape img).(0) /. density in
  let y0 = h -. Float.max (P2.y a) (P2.y b)
  and y1 = h -. Float.min (P2.y a) (P2.y b) in
  let w = (Nx.shape img).(1) and px = Nx.to_array img in
  let first v = Float.to_int (Float.ceil (v *. density))
  and last v = Float.to_int (Float.floor (v *. density)) - 1 in
  let inner = ref 0 and off = ref 0 in
  for i = first y0 to last y1 do
    for j = first x0 to last x1 do
      incr inner;
      if abs (px.((((i * w) + j) * 4) + 3) - alpha) > 2 then incr off
    done
  done;
  (!inner, !off)

(* The alpha of a paint of one alpha, as a level. *)
let paint_alpha = function
  | Opaque -> 255
  | Opacity a | One_alpha a -> byte a
  | Mixed_alphas -> invalid_arg "paint_alpha: mixed alphas"

(* [seams (paint, bands, density, (k, cx, cy))] draws a bump as a contour of
   [bands] steps on a page of 300 × 240 points, renders it on transparent paper
   at [density], and counts the pixels that the field's domain, the panel,
   covers whole and whose alpha is more than 2 levels from the steps' alpha: the
   pixels through which the paper shows. Their alpha would be the steps' alpha
   if the steps were one fill. *)
let seams (paint, bands, density, (k, cx, cy)) =
  let scale = stepped_fill paint bands in
  let f =
    bare
      (contour ?opacity:(paint_opacity paint)
         ~fill:(num ~scale (bump ~k ~cx ~cy))
         ())
  in
  let alpha = paint_alpha paint in
  let inner, off = paper ~density ~size:seam_size f alpha in
  let w, _ = domain_px ~density ~size:seam_size f in
  let cell = w /. Float.of_int (bump_n - 1) in
  cover "cells under a device pixel" (cell < 1.);
  cover "cells of several device pixels" (cell > 2.);
  cover "translucent steps" (alpha < 255);
  cover "opaque steps" (alpha = 255);
  greater ~msg:"inner pixels" int ~than:0 inner;
  equal ~msg:"inner pixels showing paper" int 0 off

(* A density at which each of a bump's 59 cells is under a device pixel,
   whatever its legend: the panel, which the legend's labels narrow, is at most
   270 points wide, 54 pixels. *)
let fine_density = 0.2

let gen_seams =
  let paint =
    Gen.frequency
      [
        (1, Gen.of_list ~pp:pp_paint [ Opaque ]);
        (1, Gen.map (fun a -> Opacity a) (Gen.float_range 0.2 0.9));
        (1, Gen.map (fun a -> One_alpha a) (Gen.float_range 0.2 0.9));
      ]
  in
  let pp ppf (paint, bands, density, (k, cx, cy)) =
    Format.fprintf ppf "%a, %d steps, density %g, k %g, centre (%g, %g)"
      pp_paint paint bands density k cx cy
  in
  Gen.with_pp pp
    (Gen.quad paint (Gen.int_range 1 40)
       (Gen.of_list ~pp:Format.pp_print_float [ fine_density; 1.; 2. ])
       (Gen.triple (Gen.float_range 1. 8.) (Gen.float_range 0. 1.)
          (Gen.float_range 0. 1.)))

(* A bump of 40 steps at 600 × 480 pixels, opaque and translucent, and at 60 ×
   48 pixels, where its cells are under a pixel. *)
let report_seams =
  List.concat_map
    (fun density ->
      List.map
        (fun paint -> (paint, 40, density, (4., 0., 0.)))
        [ Opaque; Opacity 0.5; One_alpha 0.5 ])
    [ 2.; fine_density ]

(* [over_white ~o c] is the red, green and blue levels of [c], faded by [o],
   over white paper. *)
let over_white ?(o = 1.) c =
  let a = Color.alpha c *. o in
  let on v = byte ((a *. v) +. (1. -. a)) in
  [| on (Color.r c); on (Color.g c); on (Color.b c) |]

(* [stripes (paint, bands)] draws a field equal to its x, from -0.5 to 1.5, on a
   fill scale of domain 0 to 1 stepping at [bands] equal steps, and states that
   the middle of each step's stripe, and each stripe beyond the domain, shows
   the step's colour over the white paper: the colour of the middle of the step,
   faded by the contour's opacity. *)
let stripes (paint, bands) =
  let scale = stepped_fill paint bands in
  let xs = Nx.linspace Nx.float64 (-0.5) 1.5 9 in
  let z = Nx.broadcast_to [| 2; 9 |] xs in
  let f =
    bare
      (contour ?opacity:(paint_opacity paint) ~x:(num xs) ~fill:(num ~scale z)
         ())
  in
  let size = Size.panels 200. 50. in
  let img =
    Raster.render ~density:1.
      (Drawing.renderable
         (drawn ~theme:(Theme.v ~paper:Color.white ()) ~size f))
  in
  let projection = (panel ~size f).projection in
  let scheme = paint_scheme paint in
  let o = match paint with Opacity a -> a | _ -> 1. in
  let edge k = Float.of_int k /. Float.of_int bands in
  let mid k = (edge k +. edge (k + 1)) /. 2. in
  let alphas =
    List.sort_uniq Float.compare
      (List.init bands (fun k -> Color.alpha (Scheme.color scheme (mid k))))
  in
  cover "steps of mixed alphas" (List.length alphas > 1);
  let check ~msg x k =
    let p = Coord.point projection ((x +. 0.5) /. 2.) 0.5 in
    let c = Scheme.color scheme (mid k) in
    equal ~msg (array level) (over_white ~o c) (Array.sub (levels_at img p) 0 3)
  in
  for k = 0 to bands - 1 do
    check ~msg:(Printf.sprintf "step %d" k) (mid k) k
  done;
  check ~msg:"below the domain" (-0.25) 0;
  check ~msg:"above the domain" 1.25 (bands - 1)

(* [legend_shows paint] draws a contour of four steps along x with its legend,
   and states that the middle of each step, on the map and in the colour bar,
   shows the step's colour over the white paper. *)
let legend_shows paint =
  let bands = 4 in
  let scale = stepped_fill paint bands in
  let z = Nx.broadcast_to [| 2; 9 |] (Nx.linspace Nx.float64 0. 1. 9) in
  let f = layer [ contour ~fill:(num ~scale z) () ] in
  let d =
    drawn ~theme:(Theme.v ~paper:Color.white ()) ~size:(Size.panels 200. 100.) f
  in
  let img = Raster.render ~density:1. (Drawing.renderable d) in
  let bar = path [ Field "legend"; Field "color"; Field "num" ] in
  let box =
    List.map (fun (_, _, p) -> Option.get (Path.bounds p)) (fills bar d)
    |> List.fold_left
         (fun acc b -> Some (Option.fold ~none:b ~some:(Box2.union b) acc))
         None
    |> Option.get
  in
  let projection = (panel ~size:(Size.panels 200. 100.) f).projection in
  for k = 0 to bands - 1 do
    let u = (Float.of_int k +. 0.5) /. Float.of_int bands in
    let shown p = Array.sub (levels_at img p) 0 3 in
    let expected = over_white (Scheme.color (paint_scheme paint) u) in
    let msg = Printf.sprintf "step %d" k in
    equal ~msg:(msg ^ " on the map") (array level) expected
      (shown (Coord.point projection u 0.5));
    equal ~msg:(msg ^ " in the legend") (array level) expected
      (shown (P2.v (P2.x (Box2.mid box)) (Box2.miny box +. (u *. Box2.h box))))
  done

(* Isolines *)

(* [ramp] runs from 1 to 100 along its 9 columns, evenly in logarithm, and
   [hill] is a cone of height 10 on the middle of a grid of 9 by 9. *)
let ramp =
  Nx.init Nx.float64 [| 3; 9 |] (fun i -> 100. ** (Float.of_int i.(1) /. 8.))

let hill =
  Nx.init Nx.float64 [| 9; 9 |] (fun i ->
      10. -. Float.hypot (Float.of_int (i.(0) - 4)) (Float.of_int (i.(1) - 4)))

(* A peak from 1 at the corners to 100, whose logarithm is a cone. *)
let peak = Nx.map_item (fun v -> 100. ** (1. -. ((10. -. v) /. 5.7))) hill
let points_drawn l = List.concat_map (fun (_, _, p) -> points_of p) l

(* [columns id f] is where the vertical lines that the mark [id] of [f] draws
   cross its panel, as fractions of its domain. *)
let columns id f =
  let p = panel f in
  let u (x, _) = (x -. Box2.minx p.domain) /. Box2.w p.domain in
  let near a b = if Float.abs (a -. b) < 1e-9 then 0 else Float.compare a b in
  List.sort_uniq near (List.map u (points_drawn (strokes id (drawn f))))

let color_scale f = Resolved.scale (resolve f) (Scale.linear ~name:"color" ())

(* Scales that read [peak]. *)
let level_scales =
  Gen.of_list
    ~pp:(fun ppf (n, _) -> Format.pp_print_string ppf n)
    [
      ("linear", fun steps -> Scale.linear ~steps ());
      ("reversed", fun steps -> Scale.linear ~reverse:true ~steps ());
      ("log", fun steps -> Scale.log ~steps ());
      ("pow", fun steps -> Scale.pow ~exponent:0.5 ~steps ());
      ("zoomed", fun steps -> Scale.log ~domain:(3., 30.) ~steps ());
    ]

let isolines =
  group "isoline"
    [
      prop "lines lie on the edges of the steps of a contour at their levels"
        (Gen.pair level_scales
           (Gen.array ~size:(Gen.int_range 1 5) (Gen.float_range 3.1 29.)))
        (fun ((name, scale), levels) ->
          let z = num ~scale:(scale (`At levels)) peak in
          let d = drawn (layer [ contour ~fill:z (); isoline ~levels ~z () ]) in
          cover "a log scale" (name = "log");
          cover "several levels" (Array.length levels > 2);
          let edges = points_drawn (fills mark_id d) in
          let lines = points_drawn (strokes second_id d) in
          greater int ~than:0 (List.length lines);
          let off (x, y) =
            not
              (List.exists
                 (fun (x', y') -> Float.hypot (x -. x') (y -. y') < 1e-9)
                 edges)
          in
          equal (list (pair float_exact float_exact)) [] (List.filter off lines));
      cases "levels are in the field's units over fills on a log scale" ~id:fst
        [
          ("z on the scale of the fills", num ~scale:(Scale.log ()) ramp);
          ("z without its transform", num ramp);
        ]
        (fun (_, z) ->
          let fill = num ~scale:(Scale.log ()) ramp in
          let levels = [| 10.; 100. ** 0.3 |] in
          equal (list near) [ 0.3; 0.5 ]
            (columns second_id
               (layer [ contour ~fill (); isoline ~levels ~z () ])));
      test "without levels, lines lie at the steps of the scale" (fun () ->
          let scale =
            Scale.log ~ticks:[| 1.; 100. |] ~steps:(`At [| 10. |]) ()
          in
          equal (list near) [ 0.5 ]
            (columns mark_id (layer [ isoline ~z:(num ~scale ramp) () ])));
      test "without levels or steps, lines lie at the ticks of the scale"
        (fun () ->
          let m, ticks =
            probe
              [ Mark.bind Role.fill (unkeyed (num hill)) ]
              (fun rows -> Option.get (Mark.ticks rows Role.fill))
          in
          let lines f = points_drawn (strokes mark_id (drawn f)) in
          let alone = lines (layer [ isoline ~z:(num hill) (); m ]) in
          greater int ~than:1 (Array.length (only ticks));
          let (Scale.Floats (a, b)) =
            Scale.domain (color_scale (isoline ~z:(num hill) ()))
          in
          let levels = Array.map (fun u -> a +. (u *. (b -. a))) (only ticks) in
          let written = lines (layer [ isoline ~levels ~z:(num hill) (); m ]) in
          equal (list (pair near near)) alone written);
      test "lines at a field's own levels leave its colours and bar alone"
        (fun () ->
          let c = contour ~fill:(num hill) () in
          let both = layer [ c; isoline ~z:(num hill) ~levels:[| 7. |] () ] in
          equal fscale (color_scale c) (color_scale both);
          equal (list id) (legends (drawn (layer [ c ]))) (legends (drawn both)));
      test "a field in lines alone has no legend and contributes to the scale"
        (fun () ->
          let f =
            isoline ~z:(num (f64 [| 3.; 8. |] |> Nx.reshape [| 2; 1 |]))
          in
          let f = f ~levels:[||] () in
          equal (list id) [] (legends (drawn (layer [ f ])));
          let (Scale.Floats (a, b)) = Scale.domain (color_scale f) in
          at_most float_exact ~than:3. a;
          at_least float_exact ~than:8. b);
      test "lines named by their dash are keyed by lines" (fun () ->
          let lines name level =
            isoline ~dash:(strings [| name |]) ~levels:[| level |] ~z:(num hill)
              ()
          in
          let d = drawn (layer [ lines "68 %" 8.; lines "95 %" 6. ]) in
          let legend = path [ Field "legend"; Field "dash"; Field "cat" ] in
          equal int 2 (List.length (strokes legend d));
          equal int 0 (List.length (fills legend d)));
      test "each field has its own stroke" (fun () ->
          let z = num (Nx.broadcast_to [| 2; 9; 9 |] hill) in
          let colours = [| Color.red; Color.blue |] in
          let stroke =
            map_range Fun.id
              (num
                 ~scale:
                   (Scale.linear ~name:"which" ~domain:(0., 1.)
                      ~scheme:(Scheme.ramp colours) ())
                 (Nx.create Nx.float64 [| 2; 1; 1 |] [| 0.; 1. |]))
          in
          let d = drawn (layer [ isoline ~stroke ~levels:[| 7. |] ~z () ]) in
          equal (list color) (Array.to_list colours)
            (List.map (fun (_, c, _) -> c) (strokes mark_id d)));
      test "a closed line that the domain cuts does not follow its edge"
        (fun () ->
          let x =
            num
              ~scale:(Scale.linear ~domain:(4., 8.) ())
              (f64 (Array.init 9 Float.of_int))
          in
          let f = layer [ isoline ~x ~z:(num hill) ~levels:[| 7.5 |] () ] in
          let left = P2.x (in_domain (panel f) 0. 0.) in
          let lines = strokes mark_id (drawn f) in
          equal (list int) [ 0 ] (List.map (fun (_, _, p) -> closes p) lines);
          let on_edge (x, _) = Float.abs (x -. left) < 1e-9 in
          equal int 2 (List.length (List.filter on_edge (points_drawn lines))));
      test "a closed line inside the domain is closed" (fun () ->
          let f = layer [ isoline ~z:(num hill) ~levels:[| 7.5 |] () ] in
          equal (list int) [ 1 ]
            (List.map (fun (_, _, p) -> closes p) (strokes mark_id (drawn f))));
      test "a closed line inside the domain stays closed beside one it cuts"
        (fun () ->
          let x =
            num
              ~scale:(Scale.linear ~domain:(1., 8.) ())
              (f64 (Array.init 9 Float.of_int))
          in
          (* Rings of radius 3.5, from x 0.5, and 1, about the hill's top. *)
          let f = layer [ isoline ~x ~z:(num hill) ~levels:[| 6.5; 9. |] () ] in
          equal (list int) [ 1 ]
            (List.map (fun (_, _, p) -> closes p) (strokes mark_id (drawn f))));
      test "missing samples cut holes in the lines" (fun () ->
          (* The hill without its middle row: its rings split into arcs above
             and below it, none crossing the cells beside the row. *)
          let holed =
            Nx.init Nx.float64 [| 9; 9 |] (fun i ->
                if i.(0) = 4 then Float.nan
                else
                  10.
                  -. Float.hypot
                       (Float.of_int (i.(0) - 4))
                       (Float.of_int (i.(1) - 4)))
          in
          let f = layer [ isoline ~z:(num holed) ~levels:[| 7.5 |] () ] in
          let p = panel f in
          let row r = P2.y (in_domain p 0. (Float.of_int r /. 8.)) in
          let lo = Float.min (row 3) (row 5)
          and hi = Float.max (row 3) (row 5) in
          let ys = List.map snd (points_drawn (strokes mark_id (drawn f))) in
          let count test = List.length (List.filter test ys) in
          equal ~msg:"across the missing row" int 0
            (count (fun y -> y > lo +. 1e-9 && y < hi -. 1e-9));
          greater ~msg:"on one side" int ~than:0 (count (fun y -> y <= lo));
          greater ~msg:"on the other" int ~than:0 (count (fun y -> y >= hi)));
      prop "a scale that clamps draws the lines it draws without clamp"
        (Gen.quad Gen.bool (Gen.float_range 4.5 7.) (Gen.float_range 7.5 9.5)
           (Gen.array ~size:(Gen.int_range 1 4) (Gen.float_range 4.4 9.99)))
        (fun (log, a, b, levels) ->
          let lines clamp =
            let scale =
              if log then Scale.log ~domain:(a, b) ~clamp ()
              else Scale.linear ~domain:(a, b) ~clamp ()
            in
            let z = num ~scale hill in
            points_drawn
              (strokes mark_id (drawn (layer [ isoline ~levels ~z () ])))
          in
          let beyond l = l < a || l > b in
          cover "a level beyond the domain" (Array.exists beyond levels);
          cover "a level inside the domain"
            (Array.exists (fun l -> not (beyond l)) levels);
          cover "a log scale" log;
          equal (list (pair near near)) (lines false) (lines true));
      cases "a level the scale cannot place draws nothing, and warns" ~id:fst
        [ ("0 on a log scale", (0., 1)); ("infinity", (Float.infinity, 0)) ]
        (fun (_, (level, warnings)) ->
          let z = num ~scale:(Scale.log ()) ramp in
          let d = drawn (layer [ isoline ~z ~levels:[| level |] () ]) in
          equal int 0 (List.length (points_drawn (strokes mark_id d)));
          equal int warnings (List.length (warned d)));
      test "levels are copied" (fun () ->
          let levels = [| 10. |] in
          let f = isoline ~z:(num ~scale:(Scale.log ()) ramp) ~levels () in
          levels.(0) <- 50.;
          equal (list near) [ 0.5 ] (columns mark_id (layer [ f ])));
    ]

let contours =
  group "contour"
    [
      test
        "each region is filled with the range at the middle of its step, from \
         the lowest" (fun () ->
          let z = grid34 in
          let scale = Scale.linear ~domain:(0., 6.) ~ticks:[| 2.; 4. |] () in
          let f = layer [ contour ~fill:(num ~scale z) () ] in
          let n =
            Scale.normalize
              (Resolved.scale (resolve f) (Scale.linear ~name:"color" ()))
          in
          let levels = [| 0.; n 2.; n 4.; 1. |] in
          let scheme = Theme.scheme Theme.default in
          equal (list color)
            (List.init 3 (fun k ->
                 Scheme.color scheme ((levels.(k) +. levels.(k + 1)) /. 2.)))
            (List.map (fun (_, c, _) -> c) (fills mark_id (drawn f))));
      test "contour implies steps at the ticks, and explicit steps beat them"
        (fun () ->
          let fill steps = Scale.linear ~name:"z" ?steps () in
          let fitted s =
            Resolved.scale
              (resolve (contour ~fill:(num ~scale:(fill s) grid34) ()))
              (fill None)
          in
          let steps at s = Scale.steps s = Some at in
          satisfies ~claim:"steps at its ticks" fscale (steps `Ticks)
            (fitted None);
          satisfies ~claim:"steps at 2" fscale
            (steps (`At [| 2. |]))
            (fitted (Some (`At [| 2. |]))));
      test "a contour that no guide shows steps as one with a bar does"
        (fun () ->
          let colours ch =
            List.map
              (fun (_, c, _) -> c)
              (fills mark_id (drawn (layer [ contour ~fill:ch () ])))
          in
          let shown = colours (num grid34) in
          greater int ~than:1 (List.length shown);
          equal (list color) shown (colours (unkeyed (num grid34))));
      test
        "a contour steps at the values its scale steps at, and so does its bar"
        (fun () ->
          let scale =
            Scale.linear ~domain:(0., 5.) ~steps:(`At [| 1.; 1.5; 4. |]) ()
          in
          let d = drawn (layer [ contour ~fill:(num ~scale grid34) () ]) in
          let scheme = Theme.scheme Theme.default in
          let expected =
            List.map (Scheme.color scheme) [ 0.1; 0.25; 0.55; 0.9 ]
          in
          let colours at = List.map (fun (_, c, _) -> c) (fills at d) in
          equal (list color) expected (colours mark_id);
          equal (list color) expected
            (colours (path [ Field "legend"; Field "color"; Field "num" ])));
      cases "a contour's legend shows the colours its steps show"
        ~id:(Format.asprintf "%a" pp_paint)
        [ Opaque; One_alpha 0.5; Mixed_alphas ]
        legend_shows;
      test "each field is faded by its own opacity" (fun () ->
          let scale = Scale.linear ~scheme:(paint_scheme Mixed_alphas) () in
          let colours opacity shape =
            let fill = num ~scale (Nx.broadcast_to shape grid34) in
            List.map
              (fun (_, c, _) -> c)
              (fills mark_id (drawn (layer [ contour ~opacity ~fill () ])))
          in
          let opacity =
            num
              ~scale:(Scale.linear ~domain:(0., 1.) ())
              (Nx.create Nx.float64 [| 2; 1; 1 |] [| 0.2; 0.8 |])
          in
          let alone o = colours (const o) [| 3; 4 |] in
          equal (list color)
            (alone 0.2 @ alone 0.8)
            (colours opacity [| 2; 3; 4 |]));
      test "a missing sample cuts a hole" (fun () ->
          let field hole =
            Nx.init Nx.float64 [| 5; 5 |] (fun i ->
                if hole && i.(0) = 2 && i.(1) = 2 then nan
                else Float.of_int (i.(0) + i.(1)))
          in
          let alpha hole =
            let img, mid =
              painted (layer [ contour ~fill:(num (field hole)) () ])
            in
            (levels_at img mid).(3)
          in
          equal (pair level level) (255, 0) (alpha false, alpha true));
      prop ~count:20 ~examples:report_seams
        "the steps of one alpha show no paper between them" gen_seams seams;
      prop
        "a point inside a step, or beyond the domain at a step's end, has the \
         step's colour"
        (Gen.pair
           (Gen.of_list ~pp:pp_paint
              [ Opaque; Opacity 0.5; One_alpha 0.6; Mixed_alphas ])
           (Gen.int_range 1 8))
        stripes;
      prop "a scale that clamps fills the steps it fills without clamp"
        (Gen.triple (Gen.float_range 4.5 7.) (Gen.float_range 7.5 9.5)
           (Gen.float_range 0.1 0.9))
        (fun (a, b, u) ->
          let steps clamp =
            let steps = `At [| a +. (u *. (b -. a)) |] in
            let scale = Scale.linear ~domain:(a, b) ~steps ~clamp () in
            let d = drawn (layer [ contour ~fill:(num ~scale hill) () ]) in
            List.map (fun (_, c, p) -> (c, points_of p)) (fills mark_id d)
          in
          let without = steps false in
          equal ~msg:"steps filled" int 2 (List.length without);
          equal (list (pair color (list (pair near near)))) without (steps true));
      cases "draws nothing, with a warning, of a field without a grid" ~id:fst
        (let ones shape = num (Nx.ones Nx.float64 shape) in
         [
           ( "x not strictly monotone",
             contour ~x:(num (f64 [| 0.; 2.; 1. |])) ~fill:(ones [| 2; 3 |]) ()
           );
           ("one row", contour ~fill:(ones [| 1; 3 |]) ());
           ("one column", contour ~fill:(ones [| 3; 1 |]) ());
         ])
        (fun (_, c) ->
          let d = drawn (layer [ c ]) in
          equal
            (pair int (list id))
            (0, [ mark_id ])
            (List.length (fills mark_id d), warned d));
    ]

(* Cells given by edges *)

(* A case of cells: the [n + 1] edges, the length [k] of the mark's other axis,
   whether the edges run along its first axis rather than its last, whether x
   reads a log scale, and whether y is stacked. *)
type cells = {
  values : float array;
  k : int;
  first : bool;
  log : bool;
  stack : bool;
}

let pp_cells ppf c =
  Format.fprintf ppf "edges %a along the %s axis of %d%s%s"
    Format.(
      pp_print_array
        ~pp_sep:(fun ppf () -> pp_print_string ppf "; ")
        pp_print_float)
    c.values
    (if c.first then "first" else "last")
    c.k
    (if c.log then ", log" else "")
    (if c.stack then ", stacked" else "")

let gen_cells =
  let open Gen in
  let edge =
    frequency
      [
        (8, float_range 0.5 100.);
        (1, of_list ~pp:Format.pp_print_float [ nan; 0.; -1. ]);
      ]
  in
  with_pp pp_cells
    (let* n = int_range 1 6 in
     let* values = array ~size:(constant (n + 1)) edge in
     let* order = of_list [ `Up; `Down; `As_drawn ] in
     let* k, first, log = triple (int_range 1 3) bool bool in
     let+ stack = bool in
     let values =
       match order with
       | `As_drawn -> values
       | `Up -> Array.of_list (List.sort Float.compare (Array.to_list values))
       | `Down ->
           Array.of_list
             (List.rev (List.sort Float.compare (Array.to_list values)))
     in
     { values; k; first; log; stack })

(* [cells_bindings c ~edges] binds x to the edges of [c] if [edges], and
   otherwise x and x2 to their first and last [n] laid along the axis, as a user
   binds them by hand, beside a y of the mark's shape. *)
let cells_bindings c ~edges:by_edges =
  let n = Array.length c.values - 1 in
  let scale = if c.log then Scale.log () else Scale.linear () in
  let e = f64 c.values in
  let shape = if c.first then [| n; c.k |] else [| c.k; n |] in
  let ys =
    Nx.init Nx.float64 shape (fun i -> Float.of_int (1 + i.(0) + i.(1)))
  in
  let y =
    Mark.bind ?stack:(if c.stack then Some `Zero else None) Role.y (num ys)
  in
  if by_edges then
    [
      Mark.bind Role.x (edges ~axis:(if c.first then 0 else -1) (num ~scale e));
      y;
    ]
  else
    let lay t = if c.first then Nx.reshape [| n; 1 |] t else t in
    [
      Mark.bind Role.x (num ~scale (lay (Nx.slice [ R (0, n) ] e)));
      Mark.bind Role.x2 (num ~scale (lay (Nx.slice [ R (1, n + 1) ] e)));
      y;
    ]

let read_cells r =
  ( Mark.edges r `X,
    Mark.index r,
    (Mark.get r Role.x, Mark.get r Role.x2),
    (Mark.extent r `X, Mark.extent r `Y),
    Mark.positions r,
    Mark.scale r `X Scale.Quantitative )

(* [cells_agree c rows ~along ~cell by_edges by_hand] states the law below for
   the rows [rows] of [c] that are not dropped, [cell f] being the cell of the
   datum [f], and [f + along] the datum of the next one. *)
let cells_agree c rows ~along ~cell
    (edged, index, (x, x2), (xe, ye), (us, vs), sx)
    (plain, index', (x', x2'), (xe', ye'), (_, vs'), sx') =
  let n = Array.length c.values - 1 in
  equal ~msg:"Mark.edges"
    (pair (option int) (option int))
    (Some (if c.first then 0 else 1), None)
    (edged, plain);
  equal ~msg:"index" (list int) rows (Array.to_list index);
  equal ~msg:"index by hand" (array int) index' index;
  let x = Option.get x and x2 = Option.get x2 in
  equal ~msg:"x" floats (Option.get x') x;
  equal ~msg:"x2" floats (Option.get x2') x2;
  equal ~msg:"extent along x" (pair floats floats) xe' xe;
  equal ~msg:"extent along y" (pair floats floats) ye' ye;
  equal ~msg:"y positions" floats vs' vs;
  equal ~msg:"x scale" (option fscale) sx' sx;
  Array.iteri
    (fun i f ->
      let msg = Printf.sprintf "row %d" f in
      equal ~msg:(msg ^ ", middle") near ((x.(i) +. x2.(i)) /. 2.) us.(i);
      if cell f + 1 < n then
        Option.iter
          (fun j ->
            equal
              ~msg:(msg ^ ", its x2 and the next x")
              float_exact x2.(i) x.(j))
          (Array.find_index (Int.equal (f + along)) index))
    index

(* Law: a mark whose x is given by edges reads as the mark given the two ends by
   hand, but for [Mark.edges] and its positions: its rows tile, row [i]'s x2
   being the next row's x along the axis, and each is at the middle of its cell.
   A missing edge drops both cells it bounds. *)
let cells_law c =
  let n = Array.length c.values - 1 in
  let missing v = not (Float.is_finite v && ((not c.log) || v > 0.)) in
  cover "a missing edge" (Array.exists missing c.values);
  cover "a log scale" c.log;
  cover "along the first axis" c.first;
  cover "stacked" c.stack;
  cover "one cell" (n = 1);
  let along = if c.first then c.k else 1 in
  let cell f = if c.first then f / c.k else f mod n in
  let kept f =
    not (missing c.values.(cell f) || missing c.values.(cell f + 1))
  in
  let rows = List.filter kept (List.init (n * c.k) Fun.id) in
  let read edges = seen_rows (cells_bindings c ~edges) read_cells in
  match (read true, read false) with
  | [], [] -> equal (list int) [] rows
  | [ by_edges ], [ by_hand ] ->
      cells_agree c rows ~along ~cell by_edges by_hand
  | l, l' -> failf "drawn %d and %d times" (List.length l) (List.length l')

(* Centres in increasing or decreasing order, and the name of the scale that
   spaces them. They stand apart, since the rounding of an edge is read against
   the length of the domain, which one cell can fill. *)
let gen_centers =
  let open Gen in
  let pp ppf (values, transform) =
    Format.fprintf ppf "%s" transform;
    Array.iter (Format.fprintf ppf " %.17g") values
  in
  with_pp pp
    (let* n = int_range 2 6 in
     let+ first = float_range 0.5 100.
     and+ gaps = array ~size:(constant (n - 1)) (float_range 0.5 20.)
     and+ missing =
       frequency
         [ (3, constant None); (1, map Option.some (int_range 0 (n - 1))) ]
     and+ down = bool
     and+ transform = of_list [ "linear"; "log"; "sqrt" ] in
     let up = Array.append [| first |] gaps in
     for i = 1 to n - 1 do
       up.(i) <- up.(i - 1) +. up.(i)
     done;
     let values = if down then Array.init n (fun i -> up.(n - 1 - i)) else up in
     Option.iter (fun i -> values.(i) <- nan) missing;
     (values, transform))

(* Law: a mark given the centres of cells reads as the mark given their edges,
   each halfway between two centres once transformed, and an outer one as far
   past its centre as the other edge of its cell lies before it. *)
let centers_law (cs, transform) =
  cover "a missing centre" (Array.exists Float.is_nan cs);
  cover "on a log scale" (transform = "log");
  cover "on a power scale" (transform = "sqrt");
  cover "two centres" (Array.length cs = 2);
  let scale, forward, inverse =
    match transform with
    | "log" -> (Scale.log (), Float.log, Float.exp)
    | "sqrt" ->
        ( Scale.pow ~exponent:0.5 (),
          (fun x -> Float.copy_sign (Float.sqrt (Float.abs x)) x),
          fun x -> Float.copy_sign (x *. x) x )
    | _ -> (Scale.linear (), Fun.id, Fun.id)
  in
  let n = Array.length cs in
  let ts = Array.map forward cs in
  let half i = (ts.(i + 1) -. ts.(i)) /. 2. in
  let es =
    Array.init (n + 1) (fun e ->
        inverse
          (if e = 0 then ts.(0) -. half 0
           else if e = n then ts.(n - 1) +. half (n - 2)
           else ts.(e - 1) +. half (e - 1)))
  in
  let read x =
    seen_rows
      [
        Mark.bind Role.x x; Mark.bind Role.y (num (Nx.ones Nx.float64 [| n |]));
      ]
      (fun r ->
        let a, b = Mark.extent r `X in
        ((Mark.edges r `X, Mark.index r), (a, b)))
  in
  let near = float 1e-9 in
  equal
    (list
       (pair (pair (option int) (array int)) (pair (array near) (array near))))
    (read (edges (num ~scale (f64 es))))
    (read (centers (num ~scale (f64 cs))))

let f64_2x2 () = Nx.create Nx.float64 [| 2; 2 |] [| 1.; 2.; 3.; 4. |]

(* Rows of codes of three inner and two outer bands, [-1] for none, on scales
   padded by [pads], along [axis]. *)
type nested = {
  codes : int array;
  outer : int array;
  pads : float * float;
  axis : [ `X | `Y ];
}

let pp_nested ppf c =
  let ints ppf a = Array.iter (fun i -> Format.fprintf ppf " %d" i) a in
  Format.fprintf ppf "inner%a, outer%a, paddings %g and %g along %s" ints
    c.codes ints c.outer (fst c.pads) (snd c.pads)
    (match c.axis with `X -> "x" | `Y -> "y")

let gen_nested =
  let open Gen in
  let gen =
    let* n = int_range 1 8 in
    let size = constant n in
    let pad = of_list [ 0.; 0.2; 1. ] in
    let+ codes = array ~size (int_range (-1) 2)
    and+ outer = array ~size (int_range (-1) 1)
    and+ pads = pair pad pad
    and+ axis = of_list [ `X; `Y ] in
    { codes; outer; pads; axis }
  in
  with_pp pp_nested gen

(* Law: a row of a position within another covers of its outer band what the
   inner position alone covers of the axis, and a row missing either category is
   dropped. *)
let nested_law c =
  let missing i = c.codes.(i) < 0 || c.outer.(i) < 0 in
  let all = List.init (Array.length c.codes) Fun.id in
  cover "a row of no category" (List.exists missing all);
  cover "along y" (c.axis = `Y);
  let position labels pad codes =
    cat ~scale:(Scale.band ~padding:pad ()) ~labels (i32 codes)
  in
  let inner () = position [| "a"; "b"; "c" |] (fst c.pads) c.codes
  and outer () = position [| "g"; "h" |] (snd c.pads) c.outer in
  let role = match c.axis with `X -> Role.x | `Y -> Role.y in
  let read ch =
    let rows r =
      let lo, hi = Mark.extent r c.axis in
      let us, vs = Mark.positions r in
      let mid = match c.axis with `X -> us | `Y -> vs in
      List.mapi
        (fun k i -> (i, (lo.(k), mid.(k), hi.(k))))
        (Array.to_list (Mark.index r))
    in
    List.concat (seen_rows [ Mark.bind role ch ] rows)
  in
  let alone = read (inner ()) and around = read (outer ()) in
  let expected i =
    let lo, _, hi = List.assoc i around and a, m, b = List.assoc i alone in
    let at u = lo +. (u *. (hi -. lo)) in
    (i, (at a, at m, at b))
  in
  let near = float 1e-9 in
  equal
    (list (pair int (triple near near near)))
    (List.map expected (List.filter (fun i -> not (missing i)) all))
    (read (within (inner ()) (outer ())))

(* The extents along x, on a scale of a stated domain, of cells given by
   centres, from the definition of [centers]. *)
let centered =
  let days = Scale.time ~domain:(Time.v S 0L, Time.v S 345_600L) () in
  let second = Scale.time ~domain:(Time.v S 0L, Time.v S 4L) () in
  let times scale r ts = Mark.bind Role.x (centers (time ~scale r (i64 ts))) in
  let before_masked n =
    let valid = bools [| true; true; true; false |] in
    Mark.bind Role.x
      (centers (time ~scale:second ~valid S (i64 [| 0L; 1L; 2L; n |])))
  in
  [
    ( "days, cut at noon",
      times days S [| 86_400L; 172_800L; 259_200L |],
      [| 0.125; 0.375; 0.625 |],
      [| 0.375; 0.625; 0.875 |] );
    ( "seconds, cut at half ones",
      times second S [| 1L; 2L; 3L |],
      [| 0.125; 0.375; 0.625 |],
      [| 0.375; 0.625; 0.875 |] );
    ( "nanoseconds, cut at half ones rounded down",
      times
        (Scale.time ~domain:(Time.v Ns 0L, Time.v Ns 4L) ())
        Ns [| 1L; 2L; 3L |],
      [| 0.; 0.25; 0.5 |],
      [| 0.25; 0.5; 0.75 |] );
    ( "centuries in nanoseconds",
      times
        (Scale.time
           ~domain:(Time.v S (-4_000_000_000L), Time.v S 4_000_000_000L)
           ())
        Ns
        [| -3_200_000_000_000_000_000L; 0L; 3_200_000_000_000_000_000L |],
      [| -0.1; 0.3; 0.7 |],
      [| 0.3; 0.7; 1.1 |] );
    ( "instants whose middle one is masked",
      Mark.bind Role.x
        (centers
           (time ~scale:second
              ~valid:(bools [| true; true; false; true |])
              S
              (i64 [| 0L; 1L; 2L; 3L |]))),
      [| -0.125 |],
      [| 0.125 |] );
    (* A count of a missing instant says nothing of what the others need. *)
    ( "seconds beside a masked least count, as NumPy's missing date",
      before_masked Int64.min_int,
      [| -0.125; 0.125 |],
      [| 0.125; 0.375 |] );
    ( "seconds beside a masked greatest count",
      before_masked Int64.max_int,
      [| -0.125; 0.125 |],
      [| 0.125; 0.375 |] );
    ( "the least count, not masked",
      times second S [| Int64.min_int; 0L; 2L |],
      [| -0x1p61; -0x1p60; 0.25 |],
      [| -0x1p60; 0.25; 0.75 |] );
    ( "seconds beside an unsigned count beyond int64, which is missing",
      Mark.bind Role.x
        (centers
           (time ~scale:second S
              (Nx.create Nx.uint64 [| 4 |] [| 0L; 1L; 2L; Int64.min_int |]))),
      [| -0.125; 0.125 |],
      [| 0.125; 0.375 |] );
  ]

(* [edges_of ws] is the edges of cells of widths [ws], from [0.]. *)
let edges_of ws =
  let e = Array.make (Array.length ws + 1) 0. in
  Array.iteri (fun i w -> e.(i + 1) <- e.(i) +. w) ws;
  e

(* A case of cells drawn: their paint, the density, the widths of the cells
   along x and, for a lattice of two axes, along y, and whether their colours
   vary from cell to cell. *)
let pp_drawn_cells ppf (paint, density, wx, wy, varied) =
  Format.fprintf ppf "%a, density %g, %d%s cells%s" pp_paint paint density
    (Array.length wx)
    (match wy with
    | Some w -> Printf.sprintf " × %d" (Array.length w)
    | None -> "")
    (if varied then ", colours varied" else "")

(* [cells_figure (paint, _, wx, wy, varied)] is the cells of widths [wx] along x
   and [wy] along y, or the panel's height, filling the domain, painted
   [paint]. *)
let cells_figure (paint, _, wx, wy, varied) =
  let ex = edges_of wx in
  let on e = Scale.linear ~nice:false ~domain:(0., e.(Array.length e - 1)) () in
  let fill shape =
    if varied then
      let values = Nx.Rng.uniform ~key:(Nx.Rng.key 7) Nx.float64 shape in
      num
        ~scale:(Scale.linear ~domain:(0., 1.) ~scheme:(paint_scheme paint) ())
        values
    else
      match paint with
      | One_alpha a -> const (Color.with_alpha a Color.red)
      | Opaque | Opacity _ | Mixed_alphas -> const Color.red
  in
  let opacity = paint_opacity paint in
  match wy with
  | None ->
      layer
        [
          rect
            ~x:(edges (num ~scale:(on ex) (f64 ex)))
            ~fill:(fill [| Array.length wx |])
            ?opacity ();
          axis ~show:false "x";
        ]
  | Some wy ->
      let ey = edges_of wy in
      bare
        (rect
           ~x:(edges ~axis:1 (num ~scale:(on ex) (f64 ex)))
           ~y:(edges ~axis:0 (num ~scale:(on ey) (f64 ey)))
           ~fill:(fill [| Array.length wy; Array.length wx |])
           ?opacity ())

(* Law: no paper shows between cells given by edges that share one alpha: along
   one axis, at any size if they share one paint, and between cells of different
   paints each at least a device pixel across. *)
let cells_seams ((paint, density, wx, wy, varied) as c) =
  let f = cells_figure c in
  let w, h = domain_px ~density ~size:seam_size f in
  let least ws total =
    Array.fold_left Float.min infinity ws
    /. Array.fold_left ( +. ) 0. ws
    *. total
  in
  let smallest =
    Float.min (least wx w)
      (match wy with Some wy -> least wy h | None -> infinity)
  in
  let one_paint = Option.is_none wy && not varied in
  cover "one paint, cells under a device pixel" (one_paint && smallest < 1.);
  cover "colours varied along one axis" (varied && Option.is_none wy);
  cover "a lattice of two axes" (Option.is_some wy);
  cover "translucent" (paint_alpha paint < 255);
  if not one_paint then
    at_least ~msg:"the least cell, in device pixels" float_exact ~than:1.
      smallest;
  let inner, off = paper ~density ~size:seam_size f (paint_alpha paint) in
  greater ~msg:"inner pixels" int ~than:0 inner;
  equal ~msg:"inner pixels showing paper" int 0 off

let gen_drawn_cells =
  let open Gen in
  let paint =
    frequency
      [
        (1, of_list ~pp:pp_paint [ Opaque ]);
        (1, map (fun a -> Opacity a) (float_range 0.2 0.9));
        (1, map (fun a -> One_alpha a) (float_range 0.2 0.9));
      ]
  in
  let widths ~most lo =
    let* n = int_range 1 most in
    array ~size:(constant n) (float_range lo 3.)
  in
  with_pp pp_drawn_cells
    (let* paint, shape = pair paint (int_range 0 2) in
     match shape with
     | 0 ->
         let+ density = of_list [ 0.25; 1.; 2. ]
         and+ wx = widths ~most:400 0.1 in
         (paint, density, wx, None, false)
     | 1 ->
         let+ density = of_list [ 1.; 2. ] and+ wx = widths ~most:60 1. in
         (paint, density, wx, None, true)
     | _ ->
         let+ density = of_list [ 1.; 2. ]
         and+ wx = widths ~most:60 1.
         and+ wy = widths ~most:60 1. in
         (paint, density, wx, Some wy, true))

(* The fills a rect paints, as the number of subpaths of each. *)
let fill_subpaths f =
  List.map (fun (_, _, p) -> subpaths p) (fills mark_id (drawn (layer [ f ])))

let e4 = f64 [| 0.; 1.; 2.; 3. |]
let three = f64 [| 1.; 2.; 3. |]

let edges_cells =
  group "edges"
    [
      prop "read as the two ends of their cells, which tile, at their middles"
        ~examples:
          [
            {
              values = [| 1.; 2.; nan; 4.; 5. |];
              k = 2;
              first = false;
              log = false;
              stack = false;
            };
            {
              values = [| 0.; 1.; 10.; 100. |];
              k = 1;
              first = true;
              log = true;
              stack = true;
            };
          ]
        gen_cells cells_law;
      cases "every bar on a log scale has a length unless it declines zero"
        ~id:(fun (n, _, _) -> n)
        [
          ("unset", Scale.log (), [| 0.25; 0.5; 1. |]);
          ("declined", Scale.log ~zero:false (), [| 0.; 1. /. 3.; 1. |]);
        ]
        (fun (_, scale, expected) ->
          let v = f64 [| 1.; 10.; 1000. |] in
          let lo, hi =
            rows_of
              [
                Mark.bind Role.x (strings [| "a"; "b"; "c" |]);
                Mark.bind
                  ~imply:(Scale.linear ~zero:true ())
                  Role.y (num ~scale v);
              ]
              (fun r -> Mark.extent r `Y)
          in
          equal floats [| 0.; 0.; 0. |] lo;
          equal (array near) expected hi);
      prop "a band within a band is that part of it"
        ~examples:
          [
            {
              codes = [| 0; 1; 2; 0 |];
              outer = [| 1; 1; 0; -1 |];
              pads = (0.2, 0.);
              axis = `Y;
            };
          ]
        gen_nested nested_law;
      test "a mark over bands within bands is not drawn as cells" (fun () ->
          let bars reduce =
            let m, seen =
              probe ?reduce
                [
                  Mark.bind Role.x (within (dim 0) (dim 1));
                  Mark.bind Role.y (strings [| "a" |]);
                  Mark.bind Role.fill (num (f64_2x2 ()));
                ]
                (fun r -> Mark.extent r `X)
            in
            ignore (drawn m);
            only seen
          in
          equal (pair floats floats) (bars None) (bars (Some Mark.cells)));
      test "rows of two bands within a band are not stacked together" (fun () ->
          let extents stack =
            rows_of
              [
                Mark.bind Role.x (within (dim 0) (dim 1));
                Mark.bind ?stack
                  ~imply:(Scale.linear ~domain:(0., 4.) ())
                  Role.y
                  (num (f64_2x2 ()));
              ]
              (fun r -> Mark.extent r `Y)
          in
          equal (pair floats floats) (extents None) (extents (Some `Zero)));
      test "a line runs through the bands within a band" (fun () ->
          equal
            (list (list (array int)))
            [ [ [| 0; 1; 2; 3 |] ] ]
            (rows_of
               [
                 Mark.bind Role.x
                   (within
                      (strings [| "a"; "b"; "a"; "b" |])
                      (strings [| "g"; "g"; "h"; "h" |]));
                 Mark.bind Role.y (num (f64 [| 1.; 2.; 3.; 4. |]));
               ]
               (fun r -> List.map (List.map Mark.index) (Mark.series r))));
      prop "centers read as the edges halfway between them"
        ~examples:[ ([| 1.; 10.; nan; 1000. |], "log"); ([| 4.; 1. |], "sqrt") ]
        gen_centers centers_law;
      cases "cells given by centres reach halfway to the next"
        ~id:(fun (n, _, _, _) -> n)
        centered
        (fun (_, x, a, b) ->
          equal (pair floats floats) (a, b)
            (rows_of [ x ] (fun r -> Mark.extent r `X)));
      test "the centres of an index are its integers" (fun () ->
          let unit4 = Scale.linear ~domain:(-0.5, 3.5) () in
          let (a, b), (c, d) =
            rows_of
              [
                Mark.bind Role.x (centers (index ~scale:unit4 1));
                Mark.bind Role.y (centers (index ~scale:unit4 0));
                Mark.bind Role.fill (num (Nx.zeros Nx.float64 [| 1; 4 |]));
              ]
              (fun r -> (Mark.extent r `X, Mark.extent r `Y))
          in
          equal (list floats)
            [
              [| 0.; 0.25; 0.5; 0.75 |];
              [| 0.25; 0.5; 0.75; 1. |];
              Array.make 4 0.;
              Array.make 4 0.25;
            ]
            [ a; b; c; d ]);
      prop ~count:20 "show no paper between neighbours"
        ~examples:
          [
            (Opacity 0.5, 0.25, Array.make 400 1., None, false);
            ( One_alpha 0.5,
              1.,
              Array.init 40 (fun i -> 1. +. Float.of_int (i mod 3)),
              None,
              true );
            (Opaque, 2., Array.make 30 1., Some (Array.make 30 1.), true);
          ]
        gen_drawn_cells cells_seams;
      cases "a rect fills each run of cells of one paint once"
        ~id:(fun (n, _, _) -> n)
        [
          ( "rows given by x and x2, each alone",
            [ 1; 1; 1 ],
            fun () ->
              rect
                ~x:(num (f64 [| 0.; 1.; 2. |]))
                ~x2:(num (f64 [| 1.; 2.; 3. |]))
                ~y:(num three) () );
          ( "one paint, one fill",
            [ 3 ],
            fun () -> rect ~x:(edges (num e4)) ~y:(num three) () );
          ( "a fill per histogram",
            [ 3; 3 ],
            fun () ->
              rect
                ~x:(edges (num e4))
                ~y:(num (Nx.ones Nx.float64 [| 2; 3 |]))
                ~fill:(dim 0) () );
          ( "each run under the next run's first cell",
            [ 2; 2; 1 ],
            fun () -> rect ~x:(edges (num e4)) ~y:(num three) ~fill:(dim 0) ()
          );
          ( "a dropped cell, which no neighbour reaches into",
            [ 1; 1 ],
            fun () ->
              rect
                ~x:(edges (num e4))
                ~y:(num (f64 [| 1.; nan; 3. |]))
                ~fill:(dim 0) () );
          ( "a missing edge drops its two cells, and the others tile",
            [ 2; 2 ],
            fun () ->
              rect
                ~x:(edges (num (f64 [| 0.; 1.; 2.; nan; 4.; 5.; 6. |])))
                ~y:(num (Nx.ones Nx.float64 [| 6 |]))
                () );
          ( "a transparent cell between runs",
            [ 1; 3 ],
            fun () ->
              rect
                ~x:(edges (num (f64 [| 0.; 1.; 2.; 3.; 4.; 5. |])))
                ~y:(num (f64 [| 1.; 2.; 3.; 4.; 5. |]))
                ~opacity:
                  (num
                     ~scale:(Scale.linear ~domain:(0., 1.) ())
                     (f64 [| 1.; 0.; 1.; 1.; 1. |]))
                () );
          ( "y given by y and y2 running both ways",
            [ 3 ],
            fun () ->
              rect
                ~x:(edges (num e4))
                ~y:(num (f64 [| 0.; 2.; 1. |]))
                ~y2:(num (f64 [| 1.; 1.; 2. |]))
                () );
          ( "colours of different alphas, each alone",
            [ 1; 1; 1 ],
            fun () ->
              rect
                ~x:(edges (num e4))
                ~y:(num three)
                ~opacity:(num ~scale:(Scale.linear ~domain:(0., 4.) ()) three)
                () );
          ( "each panel of a facet along the cells apart",
            [ 1; 1; 1 ],
            fun () -> rect ~x:(edges (num e4)) ~y:(num three) ~fx:(dim 0) () );
          ( "x and y along one axis, a run",
            [ 3 ],
            fun () -> rect ~x:(edges (num e4)) ~y:(edges (num e4)) () );
          ( "a lattice of two axes, each cell over its next ones",
            [ 4; 2; 2; 1 ],
            fun () ->
              rect
                ~x:(edges ~axis:1 (num (f64 [| 0.; 1.; 2. |])))
                ~y:(edges ~axis:0 (num (f64 [| 0.; 1.; 2. |])))
                ~fill:(num (f64 [| 1.; 2.; 3.; 4. |] |> Nx.reshape [| 2; 2 |]))
                () );
        ]
        (fun (_, expected, f) ->
          equal (list int) expected (fill_subpaths (f ())));
      test "a run reaches under its next cell only where both lie" (fun () ->
          let f =
            bare
              (rect
                 ~x:
                   (edges
                      (num
                         ~scale:(Scale.linear ~domain:(0., 2.) ())
                         (f64 [| 0.; 1.; 2. |])))
                 ~y:(num ~scale:unit_scale (f64 [| 1.; 0.5 |]))
                 ~fill:(dim 0) ())
          in
          let img = page ~theme:transparent f in
          let alpha u v =
            (levels_at img (Coord.point (panel f).projection u v)).(3)
          in
          equal (pair int int) (0, 255) (alpha 0.75 0.75, alpha 0.75 0.25));
      test "outlines come after every fill" (fun () ->
          let d =
            drawn
              (layer
                 [
                   rect
                     ~x:(edges (num e4))
                     ~y:(num three) ~fill:(dim 0) ~stroke:(const Color.black) ();
                 ])
          in
          equal (list string)
            [ "fill"; "fill"; "fill"; "stroke"; "stroke"; "stroke" ]
            (under mark_id
               (function
                 | Picture.Fill _ -> Some "fill"
                 | Stroke _ -> Some "stroke"
                 | _ -> None)
               d));
      test "edges not monotone warn, and each cell is filled alone" (fun () ->
          let f =
            rect ~x:(edges (num (f64 [| 0.; 2.; 1.; 3. |]))) ~y:(num three) ()
          in
          let d = drawn (layer [ f ]) in
          equal
            (pair (list int) (list id))
            ([ 1; 1; 1 ], [ mark_id ])
            (List.map (fun (_, _, p) -> subpaths p) (fills mark_id d), warned d));
      test "edges that decrease tile, without a warning" (fun () ->
          let d =
            drawn
              (layer
                 [
                   rect
                     ~x:(edges (num (f64 [| 3.; 2.; 1.; 0. |])))
                     ~y:(num three) ();
                 ])
          in
          equal
            (pair (list int) (list id))
            ([ 3 ], [])
            (List.map (fun (_, _, p) -> subpaths p) (fills mark_id d), warned d));
      test "instants tile" (fun () ->
          let x, x2 =
            rows_of
              [
                Mark.bind Role.x (edges (time Time.S (i64 [| 0L; 60L; 180L |])));
              ]
              (fun r -> (Mark.get r Role.x, Mark.get r Role.x2))
          in
          equal float_exact (Option.get x2).(0) (Option.get x).(1));
      test "a swatch has no edges" (fun () ->
          let seen = ref [] in
          let m =
            Mark.v ~name:"probe"
              ~swatch:(fun r ->
                seen := (Mark.edges r `X, Mark.edges r `Y) :: !seen;
                Picture.empty)
              [
                Mark.bind Role.x (edges (num e4));
                Mark.bind Role.y (num (Nx.ones Nx.float64 [| 2; 3 |]));
                Mark.bind Role.fill (dim 0);
              ]
              (fun _ -> Picture.empty)
          in
          ignore (drawn m);
          equal
            (list (pair (option int) (option int)))
            [ (None, None); (None, None) ]
            !seen);
    ]

(* Scales *)

let stepped = Scale.linear ~steps:`Ticks ~domain:(0., 10.) ()

(* [mid_step levels u] is the middle of the interval of [levels] holding [u],
   searched in order: the last interval holds its upper level, and a value
   beyond the levels takes the interval at its nearer end. *)
let mid_step levels u =
  let n = Array.length levels in
  let k = ref 0 in
  for i = 1 to n - 2 do
    if levels.(i) <= u then k := i
  done;
  (levels.(!k) +. levels.(!k + 1)) /. 2.

(* A stepped scale exported from a figure of other data, whose ticks a figure of
   another size chooses afresh. *)
let exported =
  lazy
    (let z = Scale.linear ~name:"z" ~steps:`Ticks () in
     let f =
       dot ~x:(const 0.5) ~y:(const 0.5)
         ~fill:(num ~scale:z (f64 [| 0.3; 7.1 |]))
         ()
     in
     Resolved.scale (resolve f) z)

let steppings =
  Gen.of_list
    ~pp:(fun ppf (n, _, _) -> Format.pp_print_string ppf n)
    [
      ("a stepped scale", Lazy.from_val stepped, Size.panels 100. 100.);
      ("an exported stepped scale", exported, Size.panels 30. 230.);
      ( "a scale that steps at values",
        Lazy.from_val
          (Scale.linear ~steps:(`At [| 5.; 2.; 3.3 |]) ~domain:(0., 10.) ()),
        Size.panels 100. 100. );
    ]

let reads_steps ((_, scale, size), values) =
  let read rows =
    let get r = Option.get (r rows Role.fill) in
    (get Mark.normalized, get Mark.get, get Mark.levels)
  in
  let norm, colours, levels =
    rows_of ~size
      [ Mark.bind Role.fill (num ~scale:(Lazy.force scale) (f64 values)) ]
      read
  in
  cover "a value on a level" (Array.exists (fun u -> Array.mem u levels) norm);
  cover "a value beyond the domain"
    (Array.exists (fun u -> u < 0. || u > 1.) norm);
  let scheme = Theme.scheme Theme.default in
  Array.iteri
    (fun i u ->
      let msg = Printf.sprintf "row %d at %g" i u in
      equal ~msg color (Scheme.color scheme (mid_step levels u)) colours.(i))
    norm

let scales =
  group "scales"
    [
      prop
        "a reader of a stepped scale takes the range at the middle of its step"
        (Gen.pair steppings
           (Gen.array ~size:(Gen.int_range 1 8)
              (Gen.frequency
                 [
                   (4, Gen.float_range (-2.) 12.);
                   (1, Gen.of_list ~pp:Format.pp_print_float [ 0.; 2.; 5.; 10. ]);
                 ])))
        reads_steps;
      cases "the levels of a scale are the ends of its domain and its steps"
        ~id:(fun (n, _, _) -> n)
        [
          ("a scale without steps", Scale.linear ~domain:(0., 1.) (), None);
          ( "its ticks",
            Scale.linear ~domain:(0., 1.) ~steps:`Ticks ~ticks:[| 0.5; 0.25 |]
              (),
            Some [| 0.; 0.25; 0.5; 1. |] );
          ( "values in any order, repeated and beyond the domain",
            Scale.linear ~domain:(0., 10.)
              ~steps:(`At [| 5.; 2.; 5.; -1.; 12.; 10. |])
              (),
            Some [| 0.; 0.2; 0.5; 1. |] );
          ( "no values",
            Scale.linear ~domain:(0., 10.) ~steps:(`At [||]) (),
            Some [| 0.; 1. |] );
          ( "values on a log scale, 0 having no place on it",
            Scale.log ~domain:(1., 100.) ~steps:(`At [| 0.; 10. |]) (),
            Some [| 0.; 0.5; 1. |] );
          ( "values on a reversed scale",
            Scale.linear ~domain:(0., 10.) ~reverse:true ~steps:(`At [| 2. |])
              (),
            Some [| 0.; 0.8; 1. |] );
        ]
        (fun (_, scale, expected) ->
          equal (option floats) expected
            (rows_of
               [ Mark.bind Role.fill (num ~scale (f64 [| 1. |])) ]
               (fun rows -> Mark.levels rows Role.fill)));
      test "steps at values leave the ticks of the scale alone" (fun () ->
          let ticks steps =
            let fill = num ~scale:(Scale.linear ?steps ()) grid34 in
            rows_of
              [ Mark.bind Role.fill fill ]
              (fun rows -> Option.get (Mark.ticks rows Role.fill))
          in
          equal floats (ticks None) (ticks (Some (`At [| 1.; 1.7 |]))));
      test "a constant has no levels and normalises nothing" (fun () ->
          rows_of
            [ Mark.bind Role.fill (const Color.red) ]
            (fun rows ->
              equal (option floats) None (Mark.levels rows Role.fill);
              equal bool true (Option.is_none (Mark.normalize rows Role.fill))));
      prop "normalize gives a value what normalized gives its row"
        (Gen.pair Gen.bool
           (Gen.array ~size:(Gen.int_range 1 8) (Gen.float_range (-5.) 50.)))
        (fun (clamp, vs) ->
          cover "a value a scale clamps" (clamp && Array.exists (( < ) 20.) vs);
          let scale = Scale.log ~domain:(1., 20.) ~clamp () in
          rows_of
            [ Mark.bind Role.fill (num ~scale (f64 vs)) ]
            (fun rows ->
              let normalize = Option.get (Mark.normalize rows Role.fill) in
              equal (option floats)
                (Mark.normalized rows Role.fill)
                (Some (Array.map normalize vs))));
      test "a scale that clamps clamps the range, not the normalised values"
        (fun () ->
          let scale = Scale.linear ~domain:(0., 10.) ~clamp:true () in
          let us, vs =
            rows_of
              [ Mark.bind Role.opacity (num ~scale (f64 [| -5.; 5.; 20. |])) ]
              (fun r ->
                (Mark.normalized r Role.opacity, Mark.get r Role.opacity))
          in
          let low, high =
            rows_of
              [ Mark.bind Role.opacity (num ~scale (f64 [| 0.; 10. |])) ]
              (fun r ->
                match Mark.get r Role.opacity with
                | Some [| low; high |] -> (low, high)
                | _ -> fail "not two rows")
          in
          equal (option floats) (Some [| -0.5; 0.5; 2. |]) us;
          match vs with
          | Some [| below; _; above |] ->
              equal (pair near near) (low, high) (below, above)
          | _ -> fail "not three rows");
      test "a scale of categories normalises no quantity" (fun () ->
          rows_of
            [ Mark.bind Role.fill (strings [| "a" |]) ]
            (fun rows ->
              equal bool true (Option.is_none (Mark.normalize rows Role.fill))));
      test "a stepped scale steps at its explicit ticks" (fun () ->
          let scale =
            Scale.linear ~domain:(0., 1.) ~steps:`Ticks ~ticks:[| 0.5; 0.25 |]
              ()
          in
          let f =
            rows_of
              [ Mark.bind Role.fill (num ~scale (f64 [| 0.; 1. |])) ]
              (fun r -> Option.get (Mark.range r Role.fill))
          in
          let scheme = Theme.scheme Theme.default in
          let at = [ (0.1, 0.125); (0.3, 0.375); (0.9, 0.75) ] in
          equal (list color)
            (List.map (fun (_, mid) -> Scheme.color scheme mid) at)
            (List.map (fun (u, _) -> f u) at));
    ]

(* Guides *)

let guides =
  group "guides"
    [
      test
        "a stepped colour bar paints each step from its level to the end of \
         the next" (fun () ->
          let m, seen =
            probe
              [ Mark.bind Role.fill (num ~scale:stepped (f64 [| 5. |])) ]
              (fun rows -> Option.get (Mark.levels rows Role.fill))
          in
          let dots =
            dot ~x:(const 0.5) ~y:(const 0.5)
              ~fill:(num ~scale:stepped (f64 [| 0.; 10. |]))
              ()
          in
          let bar = path [ Field "legend"; Field "color"; Field "num" ] in
          let fills =
            List.map
              (fun (_, c, p) -> (c, Option.get (Path.bounds p)))
              (fills bar (drawn (layer [ dots; m ])))
          in
          let levels = only seen in
          let n = Array.length levels - 1 in
          let scheme = Theme.scheme Theme.default in
          equal (list color)
            (List.init n (fun k ->
                 Scheme.color scheme ((levels.(k) +. levels.(k + 1)) /. 2.)))
            (List.map fst fills);
          match List.map snd fills with
          | first :: _ as boxes ->
              let bar = List.fold_left Box2.union first boxes in
              equal
                (list (pair near near))
                (List.init n (fun k ->
                     let a = levels.(k) and b = levels.(Int.min n (k + 2)) in
                     (Box2.miny bar +. (a *. Box2.h bar), (b -. a) *. Box2.h bar)))
                (List.map (fun b -> (Box2.miny b, Box2.h b)) boxes)
          | [] -> fail "no steps");
    ]

(* Facets *)

(* [panel_rows ~around bindings] is the rows a probe of [bindings] draws in each
   panel of [around probe]. *)
let panel_rows ?(around = Fun.id) bindings () =
  let m, seen = probe bindings Mark.index in
  ignore (drawn (around m));
  !seen

let facets =
  let y shape = Mark.bind Role.y (num (Nx.zeros Nx.float64 shape)) in
  let beside ?fx ?fy m =
    layer [ dot ~x:(const 0.5) ~y:(const 0.5) ?fx ?fy (); m ]
  in
  group "facets"
    [
      cases "a mark's rows are drawn in their facet panels"
        ~id:(fun (n, _, _) -> n)
        [
          ( "a facet channel puts each row in its panel",
            panel_rows [ y [| 2; 3 |]; Mark.bind Role.fx (dim 0) ],
            [ [| 0; 1; 2 |]; [| 3; 4; 5 |] ] );
          ( "a facet on a middle axis puts each block of rows in its panel",
            panel_rows [ y [| 2; 3; 2 |]; Mark.bind Role.fx (dim 1) ],
            [ [| 0; 1; 6; 7 |]; [| 2; 3; 8; 9 |]; [| 4; 5; 10; 11 |] ] );
          ( "a facet a mark leaves unbound puts its rows in every panel",
            panel_rows
              ~around:(beside ~fy:(strings [| "p"; "q" |]))
              [ Mark.bind Role.fx (strings [| "a"; "b"; "a" |]) ],
            [ [| 0; 2 |]; [| 0; 2 |]; [| 1 |]; [| 1 |] ] );
          ( "a row whose facet value is missing is in no panel",
            panel_rows
              [
                y [| 3 |];
                Mark.bind Role.fx (dim ~valid:(bools [| true; false; true |]) 0);
              ],
            [ [| 0 |]; [| 2 |] ] );
          ( "a facet constant draws in its panel only",
            panel_rows
              ~around:(beside ~fx:(strings [| "a"; "b" |]))
              [ Mark.bind Role.fx (const "b") ],
            [ [| 0 |] ] );
        ]
        (fun (_, f, expected) ->
          equal (slist (array int) compare) expected (f ()));
    ]

(* axis *)

let all_strokes d =
  collect
    (function
      | Picture.Stroke s -> Some (s.stroke, s.color, s.path) | _ -> None)
    d

let axes =
  group "axis"
    [
      test "a grid draws a line 0.06 em wide at each tick, in the ink at 0.2"
        (fun () ->
          let m, seen =
            probe
              [ Mark.bind Role.y (num (f64 [| 0.; 10. |])) ]
              (fun r -> Option.get (Mark.ticks r Role.y))
          in
          let plain = all_strokes (drawn (layer [ m ])) in
          let gridded =
            all_strokes (drawn (layer [ m; axis ~grid:true "y" ]))
          in
          let same (s, c, p) (s', c', p') =
            Stroke.equal s s' && Color.equal c c' && Path.equal p p'
          in
          let lines =
            List.filter (fun s -> not (List.exists (same s) plain)) gridded
          in
          let th = Theme.default in
          let ink = Theme.ink th in
          let pen =
            ( 0.06 *. Theme.size th,
              Color.with_alpha (0.2 *. Color.alpha ink) ink )
          in
          greater int ~than:0 (List.length lines);
          equal
            (list (pair near color))
            (List.map (fun _ -> pen) lines)
            (List.map (fun (s, c, _) -> (Stroke.width s, c)) lines);
          equal int
            (Array.length (List.hd !seen))
            (List.fold_left (fun n (_, _, p) -> n + subpaths p) 0 lines));
    ]

(* legend *)

(* [first_tag id d] is the place of the first tag of [id] in the drawing order
   of [d]. *)
let first_tag id d =
  let order =
    collect (function Picture.Tag { tag; _ } -> Some tag.id | _ -> None) d
  in
  let rec find i = function
    | [] -> failf "no tag %s" (Nx.Ptree.Path.to_string id)
    | x :: rest -> if Nx.Ptree.Path.equal x id then i else find (i + 1) rest
  in
  find 0 order

let inside_legend side =
  let f =
    layer
      [
        dot
          ~x:(num (f64 [| 1.; 2. |]))
          ~y:(num (f64 [| 1.; 2. |]))
          ~fill:(strings [| "a"; "b" |])
          ();
        legend ~side "color";
      ]
  in
  let d = drawn ~size:(Size.panels 150. 100.) f in
  let legend = path [ Field "legend"; Field "color"; Field "cat" ] in
  (first_tag legend d, first_tag mark_id d)

(* [swatch_boxes ?size side ?ncol f n] is the box on the page of each of the [n]
   entries of the legend of the categorical colour scale that a probe mark of
   [n] categories layered under [legend ~side ~ncol "color"] draws, in entry
   order, and the panels' boxes. *)
let swatch_boxes ?(size = Size.panels 150. 120.) ?ncol side n =
  let boxes = Array.make n None in
  let m =
    Mark.v ~name:"probe"
      ~swatch:(fun rows ->
        let p = Mark.projection rows in
        let a = Coord.point p 0. 1. and b = Coord.point p 1. 0. in
        boxes.((Mark.index rows).(0)) <- Some (Box2.of_pts a b);
        Picture.empty)
      [ Mark.bind Role.fill (strings (Array.init n string_of_int)) ]
      (fun _ -> Picture.empty)
  in
  let f = layer [ m; legend ~side ?ncol "color" ] in
  ignore (drawn ~size f);
  (Array.map Option.get boxes, panel_boxes size f)

let gen_columns =
  let open Gen in
  let side =
    of_list
      ~pp:(fun ppf _ -> Format.pp_print_string ppf "side")
      [ `Right; `Left; `Bottom; `Top; `Inside `Center; `Inside `Bottom_left ]
  in
  triple (int_range 1 9) (int_range 1 4) side

(* [rank vs v] is the place of [v] among the distinct values of [vs], in
   increasing order. *)
let rank vs v =
  List.length
    (List.filter
       (fun w -> w < v)
       (List.sort_uniq Float.compare (Array.to_list vs)))

(* Law: entry [e] lies in row [e / ncol] and column [e mod ncol], rows going
   down and columns right, on every side and inside. *)
let columns_law (n, k, side) =
  cover "a short last row" (n mod k <> 0 && n > k);
  cover "several rows" (n > k);
  let boxes, _ = swatch_boxes ~ncol:k side n in
  let per = Int.min n k in
  let down b = -.Box2.maxy b in
  let xs = Array.map Box2.minx boxes and ys = Array.map down boxes in
  equal
    (array (pair int int))
    (Array.init n (fun e -> (e / per, e mod per)))
    (Array.map (fun b -> (rank ys (down b), rank xs (Box2.minx b))) boxes)

(* Marks of one categorical colour scale, each with the codes its rows hold and
   whether its x keeps them, given by labels, or by codes or the index along an
   axis: of the labels [a] to [d], or of the integers [0] to [3]. *)
type held = {
  by_array : bool; (* By [strings], or by [dim] if the scale is indexed. *)
  rows : (int * bool) list;
}

let gen_held =
  let open Gen in
  let mark =
    let+ by_array = bool
    and+ rows = list ~size:(int_range 0 4) (pair (int_range 0 3) bool) in
    { by_array; rows }
  in
  let pp_mark ppf m =
    Format.fprintf ppf "%s [%s]"
      (if m.by_array then "array" else "codes")
      (String.concat "; "
         (List.map
            (fun (c, kept) ->
              Printf.sprintf "%d%s" c (if kept then "" else "x"))
            m.rows))
  in
  with_pp
    (fun ppf (labelled, ms) ->
      Format.fprintf ppf "%s: %a"
        (if labelled then "labelled" else "indexed")
        Format.(pp_print_list ~pp_sep:(fun ppf () -> fprintf ppf ", ") pp_mark)
        ms)
    (pair bool (list ~size:(int_range 1 3) mark))

let held_labels = [| "a"; "b"; "c"; "d" |]

(* Law: the key of a category is drawn by the marks with a row of it that is not
   dropped, in the order of the figure, or by every mark if none has one. *)
let held_law (labelled, marks) =
  let codes m =
    if labelled || not m.by_array then List.map fst m.rows
    else List.mapi (fun i _ -> i) m.rows
  in
  let kept m =
    List.concat
      (List.map2
         (fun c (_, kept) -> if kept then [ c ] else [])
         (codes m) m.rows)
  in
  (* The categories in the order of the domain: every label given, or the codes
     of the rows kept and of the axes. *)
  let domain =
    if labelled then
      List.fold_left
        (fun acc c -> if List.mem c acc then acc else acc @ [ c ])
        []
        (List.concat_map
           (fun m -> if m.by_array then codes m else [ 0; 1; 2; 3 ])
           marks)
    else
      List.sort_uniq Int.compare
        (List.concat_map
           (fun m -> if m.by_array then codes m else kept m)
           marks)
  in
  let keys = ref [] in
  let mark k m =
    let n = List.length m.rows in
    let valid = bools (Array.of_list (List.map snd m.rows)) in
    let codes = Array.of_list (codes m) in
    let fill =
      match (labelled, m.by_array) with
      | true, true -> strings (Array.map (Array.get held_labels) codes)
      | true, false -> cat ~labels:held_labels (i32 codes)
      | false, true -> dim 0
      | false, false -> cat (i32 codes)
    in
    Mark.v ~name:"held"
      ~swatch:(fun r ->
        keys := ((Mark.index r).(0), k) :: !keys;
        Picture.empty)
      [ Mark.bind Role.x (num ~valid (xs n)); Mark.bind Role.fill fill ]
      (fun _ -> Picture.empty)
  in
  ignore (drawn (layer (List.mapi mark marks)));
  let expected entry category =
    let all = List.mapi (fun k m -> (k, List.mem category (kept m))) marks in
    let drawers = if List.exists snd all then List.filter snd all else all in
    List.map (fun (k, _) -> (entry, k)) drawers
  in
  let of_rows m = List.exists snd m.rows in
  cover "a mark without rows beside one with some"
    (List.exists (fun m -> m.rows = []) marks && List.exists of_rows marks);
  cover "a mark whose every row is dropped"
    (List.exists (fun m -> m.rows <> [] && not (of_rows m)) marks);
  cover "a category no mark has a row of"
    (List.exists
       (fun c -> not (List.exists (fun m -> List.mem c (kept m)) marks))
       domain);
  cover "a category that some marks have a row of"
    (List.exists
       (fun c ->
         let has m = List.mem c (kept m) in
         List.exists has marks && not (List.for_all has marks))
       domain);
  cover "labels given by arrays"
    (labelled && List.exists (fun m -> m.by_array && of_rows m) marks);
  cover "categories given by an axis"
    ((not labelled) && List.exists (fun m -> m.by_array && of_rows m) marks);
  equal
    (list (pair int int))
    (List.concat (List.mapi expected domain))
    (List.rev !keys)

let legends_figures =
  let place p = Box2.minx (fst (swatch_boxes (`Inside p) 3)).(0) in
  let down p = Box2.miny (fst (swatch_boxes (`Inside p) 3)).(0) in
  group "legend"
    [
      prop "ncol sets rows of ncol entries filled from the left" gen_columns
        columns_law;
      prop "a category is keyed by the marks that have a row of it" gen_held
        held_law;
      cases "a key of areas is drawn by"
        ~id:(fun (name, _, _) -> name)
        [
          ("the marks with a row", [ [| 1.; 4. |]; [||] ], [ 0 ]);
          ( "the marks whose rows are not all dropped",
            [ [| nan |]; [| 1.; 4. |] ],
            [ 1 ] );
          ("every mark with a row", [ [| 1. |]; [| 4. |] ], [ 0; 1 ]);
        ]
        (fun (_, sizes, expected) ->
          let keys = ref [] in
          let mark k a =
            Mark.v ~name:"sized"
              ~swatch:(fun _ ->
                keys := k :: !keys;
                Picture.empty)
              [ Mark.bind Role.size (num (f64 a)) ]
              (fun _ -> Picture.empty)
          in
          ignore (drawn (layer (List.mapi mark sizes)));
          equal (list int) expected (List.sort_uniq Int.compare !keys));
      test "a legend of some categories keys each by its own marks" (fun () ->
          let keys = ref [] in
          let mark name cats =
            let scale =
              Scale.band ~domain:(Scale.Labels held_labels)
                ~ticks:[| "c"; "d" |] ()
            in
            Mark.v ~name
              ~swatch:(fun r ->
                keys := ((Mark.index r).(0), name) :: !keys;
                Picture.empty)
              [ Mark.bind Role.fill (strings ~scale cats) ]
              (fun _ -> Picture.empty)
          in
          ignore
            (drawn
               (layer [ mark "abc" [| "a"; "b"; "c" |]; mark "d" [| "d" |] ]));
          equal
            (list (pair int string))
            [ (0, "abc"); (1, "d") ]
            (List.rev !keys));
      cases "two keys that look the same warn:"
        ~id:(fun (name, _, _) -> name)
        (let names n = Array.init n (Printf.sprintf "c%d") in
         let color ?scheme ?ticks n =
           Scale.band ~name:"color" ?scheme ?ticks
             ~domain:(Scale.Labels (names n))
             ()
         in
         let dots ?symbol channel n =
           let symbol =
             Option.map (fun s -> strings ~scale:s (names n)) symbol
           in
           let fill = channel (names n) in
           dot ~x:(num (xs n)) ~y:(num (xs n)) ~fill ?symbol ()
         in
         let on ?scheme ?ticks n = strings ~scale:(color ?scheme ?ticks n) in
         let greys = Scheme.palette Color.[| black; gray 0.5 |] in
         let grey _ = Color.gray 0.5 in
         [
           ("ten colours for ten", dots (on 10) 10, None);
           ("ten colours for eleven", dots (on 11) 11, Some ("c10", "c0"));
           ( "the first pair of the keys shown",
             dots (on ~ticks:[| "c1"; "c2"; "c11"; "c12" |] 13) 13,
             Some ("c11", "c1") );
           ( "three of twelve shown",
             dots (on ~ticks:[| "c0"; "c1"; "c2" |] 12) 12,
             None );
           ( "ten colours and as many symbols for eleven",
             dots ~symbol:(color 11) (on 11) 11,
             None );
           ( "a dot and a line of one colour",
             layer
               [
                 dots (on 11) 10;
                 line
                   ~x:(num (xs 2))
                   ~y:(num (xs 2))
                   ~stroke:(on 11 [| "c10"; "c10" |])
                   ();
               ],
             None );
           ("a scheme of the scale", dots (on ~scheme:greys 3) 3, None);
           ( "one colour by map_range",
             layer [ dots (fun a -> map_range grey (on 3 a)) 3; legend "color" ],
             None );
           ( "no legend shown",
             layer [ dots (on 11) 11; legend ~show:false "color" ],
             None );
         ])
        (fun (_, f, pair) ->
          match (Drawing.warnings (drawn f), pair) with
          | [], None -> ()
          | [ (at, msg) ], Some (later, first) ->
              equal (list id) (legends (drawn f)) [ at ];
              contains ~sub:(later ^ "\" has the key of \"" ^ first) msg
          | ws, _ -> equal (list string) [] (List.map snd ws));
      test "an inside legend lies midway between the edges' places" (fun () ->
          equal (list near)
            [
              (place `Left +. place `Right) /. 2.;
              (place `Top_left +. place `Top_right) /. 2.;
              (down `Top +. down `Bottom) /. 2.;
              (down `Top_left +. down `Bottom_left) /. 2.;
            ]
            [ place `Center; place `Top; down `Center; down `Left ]);
      test "an inside legend at a left place is 0.25 em from the left edge"
        (fun () ->
          let boxes, panels = swatch_boxes (`Inside `Left) 3 in
          let pad = 0.25 *. Theme.size Theme.default in
          equal near (Box2.minx (List.hd panels) +. pad) (Box2.minx boxes.(0)));
      test "an inside legend is drawn under the marks" (fun () ->
          let l, m = inside_legend (`Inside `Top_right) in
          less int ~than:m l);
      test "a legend on a side is drawn over the marks" (fun () ->
          let l, m = inside_legend `Right in
          greater int ~than:m l);
    ]

(* Theme *)

(* Dots fill and draw no text, so every stroke is an axis line or tick and every
   run of glyphs a title or label: the figure's, the axes' and the legend's
   titles are four runs. *)
let inked () =
  let ink = Color.v ~alpha:0.8 0.2 0.1 0.3 in
  let part a = Color.with_alpha (0.8 *. a) ink in
  let f =
    dot
      ~x:(num ~title:"x" (f64 [| 0.; 1.; 2. |]))
      ~y:(num ~title:"y" (f64 [| 0.; 1.; 2. |]))
      ~fill:(strings ~title:"kind" [| "a"; "b"; "a" |])
      ()
    |> Hugin.title "T"
  in
  let d = drawn ~theme:(Theme.v ~ink ()) f in
  let strokes = List.map (fun (_, c, _) -> c) (strokes_on_page d) in
  let titles, labels =
    List.partition (Color.equal ink)
      (collect (function Picture.Glyphs g -> Some g.color | _ -> None) d)
  in
  at_least int ~than:2 (List.length strokes);
  List.iter (equal color (part 0.6)) strokes;
  equal int 4 (List.length titles);
  at_least int ~than:2 (List.length labels);
  List.iter (equal color (part 0.75)) labels

let themes =
  group "Theme"
    [
      test "titles take the ink, labels and axes a part of its opacity" inked;
      test "dash categories take their scale's patterns, cycling" (fun () ->
          let ds = [| Dash.dashed; Dash.dotted |] in
          let scale = Scale.band ~dashes:ds () in
          let got =
            rows_of ~shape:[| 5; 2 |]
              [ Mark.bind Role.dash (dim ~scale 0) ]
              (fun r -> Option.get (Mark.get r Role.dash))
          in
          equal (array dash) (Array.init 10 (fun k -> ds.(k / 2 mod 2))) got);
      test "dash categories take Dash.all by default, cycling" (fun () ->
          let all = Array.of_list Dash.all in
          let got =
            rows_of ~shape:[| 6 |]
              [ Mark.bind Role.dash (dim 0) ]
              (fun r -> Option.get (Mark.get r Role.dash))
          in
          equal (array dash) (Array.init 6 (fun k -> all.(k mod 4))) got);
      test "the paper is painted first" (fun () ->
          match
            picture (drawn ~theme:(Theme.v ~paper:Color.blue ()) (other ()))
          with
          | Group (Fill { color = c; _ } :: _) | Fill { color = c; _ } ->
              equal color Color.blue c
          | _ -> fail "no paper first");
      test "a transparent paper paints nothing" (fun () ->
          let img = page ~theme:transparent (other ()) in
          equal (array int) [| 0; 0; 0; 0 |] (levels_at img (P2.v 0.5 0.5)));
    ]

(* Mark.bind *)

(* [reference offset columns lengths] is each row's interval, stacked by the
   definition of [Stack.intervals]: within a column, in row order, the lengths
   that are not negative upward from [0.] and the negative ones downward, then
   moved by [offset]. A missing length covers [(nan, nan)]. *)
let reference offset columns lengths =
  let n = Array.length lengths in
  let starts = Array.make n nan and ends = Array.make n nan in
  let up = Hashtbl.create 8 and down = Hashtbl.create 8 in
  let get t c = Option.value ~default:0. (Hashtbl.find_opt t c) in
  Array.iteri
    (fun r l ->
      if Float.is_finite l then begin
        let c = columns.(r) in
        let t = if l >= 0. then up else down in
        starts.(r) <- get t c;
        ends.(r) <- get t c +. l;
        Hashtbl.replace t c ends.(r)
      end)
    lengths;
  let move r =
    let c = columns.(r) in
    let lo = get down c and hi = get up c in
    match offset with
    | `Zero -> ()
    | `Center ->
        let d = -.(lo +. hi) /. 2. in
        starts.(r) <- starts.(r) +. d;
        ends.(r) <- ends.(r) +. d
    | `Expand ->
        if hi -. lo > 0. then begin
          starts.(r) <- (starts.(r) -. lo) /. (hi -. lo);
          ends.(r) <- (ends.(r) -. lo) /. (hi -. lo)
        end
  in
  for r = 0 to n - 1 do
    if Float.is_finite lengths.(r) then move r
  done;
  (starts, ends)

let pp_offset ppf (o : Stack.offset) =
  Format.pp_print_string ppf
    (match o with
    | `Zero -> "`Zero"
    | `Expand -> "`Expand"
    | `Center -> "`Center")

(* Long-form rows: each row's x category of three, its panel of two, whether
   both are given by name, and its length, some negative, zero or missing; none
   at all. *)
let gen_stacks =
  let open Gen in
  let length =
    frequency
      [
        (6, float_range (-3.) 3.);
        (1, of_list ~pp:Format.pp_print_float [ 0.; -0.; nan; Float.infinity ]);
      ]
  in
  let* n = int_range 0 9 in
  (* A code of [-1] is missing: an x drops its row, a fill keeps it. *)
  let code k = frequency [ (6, int_range 0 k); (1, constant (-1)) ] in
  let opacity = frequency [ (6, float_range 0. 1.); (1, constant nan) ] in
  let+ xs = array ~size:(constant n) (code 2)
  and+ panels = array ~size:(constant n) (int_range 0 1)
  and+ named = bool
  and+ lengths = array ~size:(constant n) length
  and+ opacities = array ~size:(constant n) opacity
  and+ fills = array ~size:(constant n) (code 1)
  and+ offset = of_list ~pp:pp_offset [ `Zero; `Expand; `Center ] in
  (xs, (panels, named), lengths, (opacities, fills), offset)

(* Law: a stacked y gives each row the interval its column's stack gives it,
   columns being told apart by x and by panel, however their categories are
   given, a row that another binding drops stacking nothing and a missing colour
   dropping nothing, and its scale is fitted to the hull of the intervals.

   Intervals are sums of at most nine lengths below 3, so below 54 apart.
   Normalising one and inverting it costs a few rounding errors of 54, about
   7e-15 each: 1e-12 holds them. *)
let stack_law (xs, (panels, named), lengths, (opacities, fills), offset) =
  let n = Array.length xs in
  let rows = Array.init n Fun.id in
  let columns = Array.init n (fun r -> (3 * panels.(r)) + xs.(r)) in
  let dropped r = xs.(r) < 0 || Float.is_nan opacities.(r) in
  let stacked = Array.mapi (fun r l -> if dropped r then nan else l) lengths in
  let starts, ends = reference offset columns stacked in
  let finite r = Float.is_finite lengths.(r) in
  cover "a row dropped by its opacity"
    (Array.exists (fun r -> finite r && Float.is_nan opacities.(r)) rows);
  cover "a row dropped by its x"
    (Array.exists (fun r -> finite r && xs.(r) < 0) rows);
  cover "a row kept with a missing colour"
    (Array.exists
       (fun r -> finite r && (not (dropped r)) && fills.(r) < 0)
       rows);
  cover "a negative length" (Array.exists (fun l -> l < 0.) lengths);
  cover "a dropped row" (Array.exists Float.is_nan starts);
  let piled =
    Array.exists
      (fun r ->
        Array.exists (fun r' -> r' <> r && columns.(r') = columns.(r)) rows)
      rows
  in
  cover "a column of two rows" (piled && not named);
  cover "a column of two rows given by name" (piled && named);
  let x, fx =
    let xl = [| "a"; "b"; "c" |] and pl = [| "p"; "q" |] in
    if named then
      let scale = Scale.band ~domain:(Labels xl) () in
      let name k = if k < 0 then "d" else xl.(k) in
      ( strings ~scale (Array.map name xs),
        strings (Array.map (Array.get pl) panels) )
    else (cat ~labels:xl (i32 xs), cat ~labels:pl (i32 panels))
  in
  let m, seen =
    probe
      [
        Mark.bind Role.x x;
        Mark.bind ~stack:offset Role.y
          (num ~scale:(Scale.linear ~nice:false ()) (f64 lengths));
        Mark.bind Role.fx fx;
        Mark.bind Role.opacity (num (f64 opacities));
        Mark.bind Role.fill (cat ~labels:[| "u"; "v" |] (i32 fills));
      ]
      (fun r ->
        let s = Option.get (Mark.scale r `Y Scale.Quantitative) in
        (Mark.index r, Mark.extent r `Y, s))
  in
  ignore (drawn m);
  let value s u =
    if Float.is_nan u then nan else Option.get (Scale.invert s u)
  in
  let close = float 1e-12 in
  let lo = ref infinity and hi = ref neg_infinity in
  List.iter
    (fun (index, (a, b), s) ->
      Array.iteri
        (fun k r ->
          let msg = Printf.sprintf "row %d" r in
          if Float.is_nan starts.(r) then
            equal ~msg floats [| nan; nan |] [| a.(k); b.(k) |]
          else
            equal ~msg (pair close close)
              (starts.(r), ends.(r))
              (value s a.(k), value s b.(k));
          if not (Float.is_nan a.(k)) then begin
            lo := Float.min !lo (Float.min a.(k) b.(k));
            hi := Float.max !hi (Float.max a.(k) b.(k))
          end)
        index)
    !seen;
  (* A domain of one value normalises it to [0.5]. *)
  let fitted = !lo < !hi in
  cover "a domain fitted to the intervals" fitted;
  if fitted then equal (pair close close) (0., 1.) (!lo, !hi)

let binds =
  group "Mark.bind"
    [
      prop "stacked intervals follow Stack.intervals by column and panel"
        ~examples:[ ([||], ([||], false), [||], ([||], [||]), `Zero) ]
        gen_stacks stack_law;
      test "a pile on a log scale starts at the domain's lower end" (fun () ->
          let v = Nx.create Nx.float64 [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
          let (a, b), s =
            rows_of
              [
                Mark.bind Role.x (dim 1);
                Mark.bind ~stack:`Zero Role.y
                  (num ~scale:(Scale.log ~nice:false ()) v);
              ]
              (fun r ->
                ( Mark.extent r `Y,
                  Option.get (Mark.scale r `Y Scale.Quantitative) ))
          in
          (* Piles of 1 then 3, and of 2 then 4: ends 1, 2, 4 and 6, and starts
             1 and 2 that the scale places. *)
          let n = Scale.normalize s in
          let (Scale.Floats (lo, hi)) = Scale.domain s in
          equal
            (triple (pair float_exact float_exact) floats floats)
            ((1., 6.), [| 0.; 0.; n 1.; n 2. |], [| n 1.; n 2.; n 4.; n 6. |])
            ((lo, hi), a, b));
      test "a stack over instants stacks the quantities of each instant"
        (fun () ->
          let t = Nx.create Nx.int64 [| 3 |] [| 0L; 0L; 60L |] in
          let e =
            rows_of
              [
                Mark.bind Role.x (time S t);
                Mark.bind ~stack:`Zero Role.y
                  (num
                     ~scale:(Scale.linear ~domain:(0., 4.) ())
                     (f64 [| 1.; 2.; 3. |]));
              ]
              (fun r -> Mark.extent r `Y)
          in
          equal (pair floats floats)
            ([| 0.; 0.25; 0. |], [| 0.25; 0.75; 0.75 |])
            e);
    ]

(* Mark rows *)

(* A user's mark, which says nothing of missing rows: a disc of each row's area
   at its point. [Path.circle] raises on a [nan] radius. *)
let discs ~x ~y ~size =
  Mark.v ~name:"discs"
    [ Mark.bind Role.x x; Mark.bind Role.y y; Mark.bind Role.size size ]
    (fun rows ->
      let xs, ys = Mark.points rows in
      let areas = Option.get (Mark.get rows Role.size) in
      let disc i =
        let r = Float.sqrt (areas.(i) /. Float.pi) in
        Picture.fill Color.black (Path.circle (P2.v xs.(i) ys.(i)) r)
      in
      Picture.group (List.init (Mark.length rows) disc))

(* The marks that read a channel besides their positions, each given an opacity
   for its two data: lines of equations, or fields. *)
let of_two_data =
  let field = Nx.init Nx.float64 [| 2; 3; 3 |] (fun i -> Float.of_int i.(1)) in
  let per_field o = Nx.reshape [| 2; 1; 1 |] o in
  let frame = dot ~x:(num (f64 [| 0.; 1. |])) ~y:(num (f64 [| 0.; 1. |])) () in
  [
    ( "abline",
      second_id,
      fun opacity ->
        layer
          [
            frame;
            abline
              ~slope:(num (f64 [| 1.; 0.5 |]))
              ~intercept:(const 0.) ~opacity:(opacity Fun.id) ();
          ] );
    ( "contour",
      mark_id,
      fun opacity ->
        layer [ contour ~fill:(num field) ~opacity:(opacity per_field) () ] );
    ( "isoline",
      mark_id,
      fun opacity ->
        layer [ isoline ~z:(num field) ~opacity:(opacity per_field) () ] );
  ]

(* A mark one of whose two data is missing draws half the leaves it draws whole,
   with no warning. *)
let drops_datum (_, mark, figure) =
  let count os =
    let d =
      drawn (figure (fun shape -> num ~scale:unit_scale (shape (f64 os))))
    in
    equal (list id) [] (warned d);
    List.length (List.concat_map leaves (outermost mark d))
  in
  let whole = count [| 0.5; 1. |] in
  greater int ~than:0 whole;
  equal int (whole / 2) (count [| nan; 1. |]);
  equal int (whole / 2) (count [| 0.5; nan |])

(* A mark of fields that misses positions, and whether another of its fields has
   them all. *)
let unplaced_fields =
  let field shape = num (Nx.init Nx.float64 shape (fun i -> Float.of_int i.(0)))
  and none = [| nan; nan; nan |] in
  [
    ( "a contour without one x",
      contour ~x:(num (f64 [| 0.; nan; 2. |])) ~fill:(field [| 3; 3 |]) (),
      false );
    ( "a contour without x",
      contour ~x:(num (f64 none)) ~fill:(field [| 3; 3 |]) (),
      false );
    ( "isolines without y",
      isoline
        ~y:(num (Nx.reshape [| 3; 1 |] (f64 none)))
        ~z:(field [| 3; 3 |])
        (),
      false );
    ( "two contours, the first without x",
      contour
        ~x:
          (num
             (Nx.create Nx.float64 [| 2; 1; 3 |]
                (Array.append none [| 0.; 1.; 2. |])))
        ~fill:
          (num (Nx.init Nx.float64 [| 2; 3; 3 |] (fun i -> Float.of_int i.(1))))
        (),
      true );
  ]

let mark_rows =
  group "Mark rows"
    [
      test "a draw function sees no dropped row" (fun () ->
          let index, xs, ys =
            rows_of
              [
                Mark.bind Role.x (num (f64 [| 0.; 1.; 2.; 3. |]));
                Mark.bind Role.y (num (f64 [| 0.; nan; 2.; 3. |]));
              ]
              (fun r ->
                (Mark.index r, Mark.get r Role.x, Mark.normalized r Role.y))
          in
          (* The domains are [0, 3], fitted to the rows kept. *)
          let kept = Some [| 0.; 2. /. 3.; 1. |] in
          equal
            (triple (array int) (option floats) (option floats))
            ([| 0; 2; 3 |], kept, kept)
            (index, xs, ys));
      test "a mark whose every row is dropped is not drawn" (fun () ->
          equal int 0
            (List.length
               (seen_rows [ Mark.bind Role.x (num (f64 [| nan |])) ] ignore)));
      test "a user's mark needs no word about missing rows" (fun () ->
          let d =
            drawn
              (layer
                 [
                   discs
                     ~x:(num (f64 [| 1.; 2.; 3. |]))
                     ~y:(num (f64 [| 1.; 2.; 3. |]))
                     ~size:(num (f64 [| 1.; nan; 2. |]));
                 ])
          in
          equal int 2 (List.length (fills mark_id d)));
      cases "a missing opacity drops its line or its field"
        ~id:(fun (n, _, _) -> n)
        of_two_data drops_datum;
      cases "a field that misses a position warns and is not drawn"
        ~id:(fun (n, _, _) -> n)
        unplaced_fields
        (fun (_, mark, some) ->
          let d = drawn (layer [ mark ]) in
          equal (list id) [ mark_id ] (warned d);
          equal bool some (List.concat_map leaves (outermost mark_id d) <> []));
    ]

(* Mark.get, Mark.range *)

(* [get] is [range] applied to [normalized], on any data. *)
let get_is_range_of_normalized fill =
  let got, f, us =
    rows_of
      [ Mark.bind Role.fill fill ]
      (fun r ->
        ( Mark.get r Role.fill,
          Mark.range r Role.fill,
          Mark.normalized r Role.fill ))
  in
  let f = require_some f and us = require_some us in
  equal (option (array color)) (Some (Array.map f us)) got

let continuous_fill (clamp, values, mapped) =
  cover "a missing value"
    (List.exists (fun v -> not (Float.is_finite v)) values);
  cover "mapped" mapped;
  cover "a scale that clamps" clamp;
  let scale = Scale.linear ~domain:(-1., 1.) ~clamp () in
  let fill = num ~scale (f64 (Array.of_list values)) in
  get_is_range_of_normalized
    (if mapped then map_range Color.contrast fill else fill)

let band_fill (codes, mapped) =
  cover "a code outside the labels"
    (List.exists (fun c -> c < 0 || c > 2) codes);
  cover "mapped" mapped;
  let fill = cat ~labels:[| "a"; "b"; "c" |] (i32 (Array.of_list codes)) in
  get_is_range_of_normalized
    (if mapped then map_range Color.contrast fill else fill)

let value_gen =
  Gen.frequency
    [
      (8, Gen.float_range (-10.) 10.);
      (1, Gen.of_list ~pp:Format.pp_print_float [ nan; Float.infinity ]);
    ]

let gets =
  group "Mark.get"
    [
      test "a missing colour is its scale's unknown colour" (fun () ->
          let c =
            rows_of
              [
                Mark.bind Role.fill
                  (num
                     ~scale:(Scale.linear ~unknown:Color.red ())
                     (f64 [| 1.; nan |]));
              ]
              (fun r -> Mark.get r Role.fill)
          in
          equal color Color.red (Option.get c).(1));
      test "a symbol's range is its scale's first at nan" (fun () ->
          let symbols = [| Symbol.square; Symbol.circle |] in
          let s =
            rows_of
              [
                Mark.bind Role.symbol
                  (cat ~scale:(Scale.band ~symbols ()) ~labels:[| "a"; "b" |]
                     (i32 [| 1; 9 |]));
              ]
              (fun r -> Mark.range r Role.symbol)
          in
          equal
            (Testable.make ~pp:Symbol.pp ~equal:Symbol.equal)
            Symbol.square
            ((Option.get s) nan));
      test "a parameter's constant is given per row, under its role only"
        (fun () ->
          let k = Role.param ~name:"k" ~equal:Int.equal in
          let k' = Role.param ~name:"k" ~equal:Int.equal in
          let got =
            rows_of
              [
                Mark.bind Role.x (num (f64 [| 0.; 1. |])); Mark.bind k (const 7);
              ]
              (fun r -> (Mark.get r k, Mark.get r k'))
          in
          equal
            (pair (option (array int)) (option (array int)))
            (Some [| 7; 7 |], None)
            got);
    ]

let ranges =
  group "Mark.range"
    [
      test "band padding has a position and no category colour" (fun () ->
          let band () =
            strings
              ~scale:(Scale.band ~padding:0.5 ~unknown:Color.red ())
              [| "a"; "b" |]
          in
          let x, fill =
            rows_of
              [ Mark.bind Role.x (band ()); Mark.bind Role.fill (band ()) ]
              (fun r -> (Mark.range r Role.x, Mark.range r Role.fill))
          in
          equal near 0.01 ((Option.get x) 0.01);
          equal color Color.red ((Option.get fill) 0.01));
      prop "get is the range of normalized on a continuous scale"
        (Gen.triple Gen.bool
           (Gen.list ~size:(Gen.int_range 1 6) value_gen)
           Gen.bool)
        continuous_fill;
      prop "get is the range of normalized on a band scale"
        (Gen.pair
           (Gen.list ~size:(Gen.int_range 1 6) (Gen.int_range (-1) 4))
           Gen.bool)
        band_fill;
    ]

(* Mark.scale *)

let mark_scales =
  group "Mark.scale"
    [
      test "Mark.scale is the panel's fitted position scale of its kind"
        (fun () ->
          let x = Scale.log ~name:"x" () in
          let m, seen =
            probe
              [ Mark.bind Role.fill (num (f64 [| 1. |])) ]
              (fun rows ->
                ( Mark.scale rows `X Scale.Quantitative,
                  Mark.scale rows `X Scale.Categorical,
                  Mark.scale rows `Y Scale.Quantitative ))
          in
          let dots =
            dot
              ~x:(num ~scale:x (f64 [| 1.; 50. |]))
              ~y:(num (f64 [| 1.; 2. |]))
              ()
          in
          let f = layer [ dots; m ] in
          ignore (drawn f);
          let qx, cx, qy = only seen in
          let r = resolve f in
          equal
            (triple (option fscale) (option int) (option fscale))
            ( Some (Resolved.scale r x),
              None,
              Some (Resolved.scale r (Scale.linear ~name:"y" ())) )
            (qx, Option.map (fun _ -> 0) cx, qy));
    ]

(* Mark.ticks *)

let gen_ticks =
  Gen.array ~size:(Gen.int_range 0 8)
    (Gen.frequency
       [
         (4, Gen.float_range (-2.) 12.);
         ( 2,
           Gen.of_list ~pp:Format.pp_print_float
             [ 0.; -0.; 10.; 5.; 5.; nan; Float.infinity; Float.neg_infinity ]
         );
         (1, Gen.any_float);
       ])

(* [-0.] and [0.] are one tick. *)
let unsigned_zero = Array.map (fun u -> u +. 0.)

let ticks_law vs =
  let scale = Scale.linear ~domain:(0., 10.) ~ticks:vs () in
  let inside v = Float.is_finite v && 0. <= v && v <= 10. in
  cover "a value outside the domain" (Array.exists (fun v -> not (inside v)) vs);
  cover "a repeated value"
    (Array.exists
       (fun v -> List.length (List.filter (( = ) v) (Array.to_list vs)) > 1)
       vs);
  let expected =
    Array.to_list vs |> List.filter inside
    |> List.sort_uniq Float.compare
    |> List.map (fun v -> v /. 10.)
    |> Array.of_list
  in
  let ticks =
    rows_of
      [ Mark.bind Role.x (num ~scale (f64 [| 1. |])) ]
      (fun r -> Option.get (Mark.ticks r Role.x))
  in
  equal floats (unsigned_zero expected) (unsigned_zero ticks)

let mark_ticks =
  group "Mark.ticks"
    [
      test "the ticks of a reversed scale increase" (fun () ->
          let t =
            rows_of
              [
                Mark.bind Role.y
                  (num
                     ~scale:(Scale.linear ~reverse:true ())
                     (f64 [| 0.; 10. |]));
              ]
              (fun r -> Option.get (Mark.ticks r Role.y))
          in
          greater int ~than:1 (Array.length t);
          equal floats
            (Array.of_list (List.sort_uniq Float.compare (Array.to_list t)))
            t);
      prop "explicit ticks are their increasing distinct values in the domain"
        ~examples:[ [| 0.; -0.; 5.; 5. |] ]
        gen_ticks ticks_law;
    ]

(* Mark.positions, Mark.extent *)

let gen_positions =
  let value =
    Gen.frequency
      [
        (4, Gen.float_range (-2.) 6.);
        ( 1,
          Gen.of_list ~pp:Format.pp_print_float [ 0.; 4.; nan; Float.infinity ]
        );
      ]
  in
  Gen.(
    let* n = int_range 1 6 in
    triple
      (array ~size:(constant n) value)
      (array ~size:(constant n) value)
      (of_list ~pp:Format.pp_print_float [ 0.; 8. ]))

(* Law: positions are normalised and kept outside the domain, points are their
   projection inside it and [nan] elsewhere, and the extent of an x alone runs
   from zero to it. On the domain [0, 4] normalising is a division by 4, so
   [near] compares. *)
let positions_law (xs, ys, reach) =
  let rows = List.init (Array.length xs) Fun.id in
  let dropped i = not (Float.is_finite xs.(i) && Float.is_finite ys.(i)) in
  let inside i =
    let u = xs.(i) /. 4. and v = ys.(i) /. 4. in
    0. <= u && u <= 1. && 0. <= v && v <= 1.
  in
  let unit4 = Scale.linear ~domain:(0., 4.) () in
  let kept = List.filter (fun i -> not (dropped i)) rows in
  cover "a dropped row" (List.exists dropped rows);
  let read r =
    ( Mark.positions r,
      Mark.points r,
      Mark.extent r `X,
      Mark.projection r,
      Mark.panel_domain r )
  in
  let seen =
    seen_rows
      ~reach:(Mark.past (fun _ -> reach))
      [
        Mark.bind Role.x (num ~scale:unit4 (f64 xs));
        Mark.bind Role.y (num ~scale:unit4 (f64 ys));
      ]
      read
  in
  equal ~msg:"panels drawn" int (if kept = [] then 0 else 1) (List.length seen);
  let check ((us, vs), (px, py), (a, b), proj, d) =
    (* The scale's normalised positions, mapped onto the panel's domain. *)
    let on_x u = Box2.minx d +. (u *. Box2.w d)
    and on_y v = Box2.miny d +. (v *. Box2.h d) in
    let in_room i =
      let u = on_x (xs.(i) /. 4.) and v = on_y (ys.(i) /. 4.) in
      (not (inside i)) && 0. <= u && u <= 1. && 0. <= v && v <= 1.
    in
    cover "a row in the domain" (List.exists inside kept);
    cover "a row outside the domain"
      (List.exists (fun i -> not (inside i)) kept);
    cover "a row in a room" (List.exists in_room kept);
    equal int (List.length kept) (Array.length us);
    List.iteri
      (fun k i ->
        let msg = Printf.sprintf "row %d" i in
        let u = on_x (xs.(i) /. 4.) and v = on_y (ys.(i) /. 4.) in
        equal ~msg (pair near near) (u, v) (us.(k), vs.(k));
        equal ~msg (pair near near) (on_x 0., u) (a.(k), b.(k));
        if inside i then
          let p = Coord.point proj u v in
          equal ~msg (pair near near) (P2.x p, P2.y p) (px.(k), py.(k))
        else equal ~msg floats [| nan; nan |] [| px.(k); py.(k) |])
      kept
  in
  List.iter check seen

(* Extents, from the spec of [Mark.extent]. *)
let extents =
  let domain = Scale.linear ~domain:(-2., 4.) () in
  let abc = Scale.band ~domain:(Scale.Labels [| "a"; "b"; "c" |]) () in
  [
    ( "a continuous x alone runs from zero",
      [ Mark.bind Role.x (num ~scale:domain (f64 [| 1.; 4. |])) ],
      ([| 1. /. 3.; 1. /. 3. |], [| 0.5; 1. |]) );
    ( "on a log scale a length starts at the domain's lower end",
      [
        Mark.bind Role.x
          (num ~scale:(Scale.log ~domain:(1., 100.) ()) (f64 [| 10. |]));
      ],
      ([| 0. |], [| 0.5 |]) );
    ( "a band x alone covers its band",
      [ Mark.bind Role.x (strings [| "a"; "b" |]) ],
      ([| 0.; 0.5 |], [| 0.5; 1. |]) );
    ( "x and x2 cover their hull",
      [
        Mark.bind Role.x
          (num ~scale:(Scale.linear ~domain:(0., 4.) ()) (f64 [| 3. |]));
        Mark.bind Role.x2 (num (f64 [| 1. |]));
      ],
      ([| 0.25 |], [| 0.75 |]) );
    ( "band ends cover the hull of their bands",
      [
        Mark.bind Role.x (strings ~scale:abc [| "a" |]);
        Mark.bind Role.x2 (strings [| "c" |]);
      ],
      ([| 0. |], [| 1. |]) );
    ( "a constant x covers its value",
      [ Mark.bind Role.x (const 0.3) ],
      ([| 0.3 |], [| 0.3 |]) );
    ("without x a row covers the panel", [], ([| 0. |], [| 1. |]));
    ( "an end beyond the domain is kept",
      [
        Mark.bind Role.x
          (num ~scale:(Scale.linear ~domain:(0., 4.) ()) (f64 [| 2. |]));
        Mark.bind Role.x2 (num (f64 [| 6. |]));
      ],
      ([| 0.5 |], [| 1.5 |]) );
    ( "a length beyond the domain is kept",
      [
        Mark.bind Role.x
          (num ~scale:(Scale.linear ~domain:(-4., 4.) ()) (f64 [| -6. |]));
      ],
      ([| 0.5 |], [| -0.25 |]) );
    ( "an extent wholly beyond the domain is kept",
      [
        Mark.bind Role.x
          (num ~scale:(Scale.linear ~domain:(0., 4.) ()) (f64 [| 5. |]));
        Mark.bind Role.x2 (num (f64 [| 6. |]));
      ],
      ([| 1.25 |], [| 1.5 |]) );
  ]

let positions =
  group "Mark.positions"
    [
      prop "positions, points and extents agree"
        ~examples:
          [
            ([| 0.; 1.; 2.; 3. |], [| 0.; nan; 2.; 3. |], 0.);
            ([| -0.1; 4.1; 2. |], [| 2.; 2.; 2. |], 8.);
          ]
        gen_positions positions_law;
      test "an unbound position is at 0.5" (fun () ->
          equal floats [| 0.5; 0.5 |]
            (snd
               (rows_of
                  [ Mark.bind Role.x (num (f64 [| 0.; 1. |])) ]
                  Mark.positions)));
      test "a position on a band scale is the centre of its band" (fun () ->
          equal floats [| 0.25; 0.75 |]
            (fst
               (rows_of
                  [ Mark.bind Role.x (strings [| "a"; "b" |]) ]
                  Mark.positions)));
    ]

let mark_extents =
  group "Mark.extent"
    [
      cases "an extent covers what its bindings give"
        ~id:(fun (n, _, _) -> n)
        extents
        (fun (_, bindings, expected) ->
          equal
            (pair (array near) (array near))
            expected
            (rows_of bindings (fun r -> Mark.extent r `X)));
    ]

(* Mark.project *)

let page_box =
  Testable.make
    ~pp:(Format.pp_print_option Box2.pp)
    ~equal:
      (Option.equal (fun a b ->
           List.for_all2
             (fun x y -> Float.abs (x -. y) <= 1e-9)
             (corners a) (corners b)))

(* [signed_area p] is the shoelace sum of the closed subpaths of [p], its curves
   flattened: positive for a path that turns counter-clockwise, from the
   positive x axis towards the positive y axis. *)
let signed_area p =
  let cross (px, py) (x, y) = ((px *. y) -. (x *. py)) /. 2. in
  let a, _, _ =
    Path.flatten ~tolerance:1e-3 Affine.id
      ~move:(fun (a, _, _) x y -> (a, (x, y), (x, y)))
      ~line:(fun (a, s, p) x y -> (a +. cross p (x, y), s, (x, y)))
      ~close:(fun (a, s, p) -> (a +. cross p s, s, s))
      (0., (0., 0.), (0., 0.))
      p
  in
  a

(* Law: under a cartesian projection a path keeps its sense. Here a wedge about
   the panel's middle, swept counter-clockwise, in panels of several sizes. *)
let gen_wedge =
  Gen.triple (Gen.float_range 0. 6.3) (Gen.float_range 0.1 3.)
    (Gen.pair (Gen.float_range 20. 300.) (Gen.float_range 20. 300.))

let wedge c r start sweep =
  Path.empty |> Path.move_to c |> Path.arc c r ~start ~sweep |> Path.close

let keeps_sense (start, sweep, (w, h)) =
  let path = wedge (P2.v 0.5 0.5) 0.4 start sweep in
  let projected =
    rows_of ~size:(Size.panels w h) [] (fun r ->
        signed_area (Mark.project r path))
  in
  greater ~msg:"in normalised positions" float_exact ~than:0. (signed_area path);
  greater ~msg:"projected" float_exact ~than:0. projected

let projects =
  group "Mark.project"
    [
      test "normalised y grows up the page" (fun () ->
          let bottom, top =
            rows_of [] (fun r ->
                let at = Coord.point (Mark.projection r) in
                (at 0.5 0., at 0.5 1.))
          in
          less float_exact ~than:(P2.y top) (P2.y bottom));
      prop "a path keeps its sense" gen_wedge keeps_sense;
      test "a box wholly beyond the domain is dropped" (fun () ->
          let got =
            rows_of [] (fun r ->
                Path.bounds
                  (Mark.project r (Path.rect (Box2.v 1.25 0.25 0.25 0.5))))
          in
          equal page_box None got);
      test "a box is cut at the domain's edge" (fun () ->
          let got, corner, edge =
            rows_of [] (fun r ->
                let at = Coord.point (Mark.projection r) in
                ( Path.bounds
                    (Mark.project r (Path.rect (Box2.v 0.5 0.25 1. 0.5))),
                  at 0.5 0.25,
                  at 1. 0.75 ))
          in
          equal page_box (Some (Box2.of_pts corner edge)) got);
      test "a path is cut at the domain's edges" (fun () ->
          let got, edge, start =
            rows_of [] (fun r ->
                let p = Path.polyline [| 0.5; 2. |] [| 0.5; 0.5 |] in
                ( Path.bounds (Mark.project r p),
                  Coord.point (Mark.projection r) 1. 0.5,
                  Coord.point (Mark.projection r) 0.5 0.5 ))
          in
          equal page_box (Some (Box2.of_pts start edge)) got);
    ]

(* Mark.series *)

(* Law: [series] splits the rows of a line by their index along the leading axes
   and their category in every channel on a band scale other than the positions,
   a missing category being one of its own, in order of first rows, and each
   series where a row of its own is dropped. Here [m] series of [n] rows each,
   coloured by codes of two labels, some outside them, beside a categorical
   x. *)
let gen_series =
  let open Gen in
  let* m = int_range 1 3 and+ n = int_range 1 6 in
  let size = constant (m * n) in
  let+ codes = array ~size (int_range (-1) 2)
  and+ dropped =
    array ~size (frequency [ (3, constant false); (1, constant true) ])
  in
  (n, codes, dropped)

let series_law (n, codes, dropped) =
  let rows = List.init (Array.length codes) Fun.id in
  let kept = List.filter (fun k -> not dropped.(k)) rows in
  let category k = if codes.(k) = 0 || codes.(k) = 1 then codes.(k) else -1 in
  let key k = (k / n, category k) in
  let keys =
    List.fold_left
      (fun keys k -> if List.mem (key k) keys then keys else keys @ [ key k ])
      [] kept
  in
  (* Two kept rows of a series are in one run iff no dropped one lies
     between. *)
  let runs of_key =
    let own = List.filter (fun k -> key k = of_key) rows in
    let gaps k =
      List.length (List.filter (fun j -> j < k && dropped.(j)) own)
    in
    let own = List.filter (fun k -> not dropped.(k)) own in
    List.map
      (fun g -> Array.of_list (List.filter (fun k -> gaps k = g) own))
      (List.sort_uniq Int.compare (List.map gaps own))
  in
  let expected = List.map runs keys in
  cover "a missing category" (List.exists (fun k -> category k < 0) kept);
  cover "a series split by its stroke"
    (List.length keys
    > List.length (List.sort_uniq Int.compare (List.map (fun k -> k / n) kept))
    );
  cover "a series of two runs"
    (List.exists (fun runs -> List.length runs > 1) expected);
  let shape = [| Array.length codes / n; n |] in
  let y = Array.map (fun d -> if d then nan else 0.) dropped in
  let got =
    seen_rows
      [
        Mark.bind Role.x (strings (Array.init n string_of_int));
        Mark.bind Role.y (num (Nx.create Nx.float64 shape y));
        Mark.bind Role.stroke
          (cat ~labels:[| "p"; "q" |]
             (Nx.create Nx.int32 shape (Array.map Int32.of_int codes)));
      ]
      (fun r -> List.map (List.map Mark.index) (Mark.series r))
  in
  equal (list (list (array int))) expected (List.concat got)

let mark_series =
  group "Mark.series"
    [
      prop "series split rows by leading axes, categories and gaps" gen_series
        series_law;
    ]

let warns =
  group "Mark.warn"
    [
      test "a warning is given under the mark's id" (fun () ->
          let m =
            Mark.v ~name:"probe" [] (fun r ->
                Mark.warn r "no luck";
                Picture.empty)
          in
          equal
            (list (pair id string))
            [ (mark_id, "no luck") ]
            (Drawing.warnings (drawn (layer [ m ]))));
    ]

(* Reducers *)

(* [same_raster page a b] states that the pictures [a] and [b] draw the same
   pixels on [page]. *)
let same_raster (w, h) a b =
  let r p = Raster.render ~density:1. (Renderable.v w h p) in
  equal (array int) (Nx.to_array (r a)) (Nx.to_array (r b))

(* [wrapped_image wrap] is the pixels drawn of a transparent 200 by 300 image
   filling a panel of 20 by 20 points under [wrap]. *)
let wrapped_image wrap =
  let px = Nx.zeros Nx.uint8 [| 200; 300; 4 |] in
  let f =
    Mark.v ~name:"picture" [] (fun r ->
        let at = Coord.point (Mark.projection r) in
        let box = Box2.of_pts (at 0. 1.) (at 1. 0.) in
        wrap box (Picture.image box px))
  in
  match images (drawn ~size:(Size.panels 20. 20.) f) with
  | [ (_, got) ] -> got
  | l -> failf "%d images" (List.length l)

let gathering =
  group "Mark reducers"
    [
      test "a large image is gathered, drawing what the whole image draws"
        (fun () ->
          let px =
            Nx.init Nx.uint8 [| 256; 256; 3 |] (fun i ->
                ((i.(0) * 3) + (i.(1) * 5) + (i.(2) * 70)) mod 256)
          in
          let f = image px in
          let size = Size.panels 20. 20. in
          let l = layout size (resolve f) in
          let box = (List.hd (Layout.panels l)).box in
          match images (drawn ~size f) with
          | [ (window, gathered) ] ->
              less int ~than:(256 * 256) (Nx.numel gathered / 4);
              same_raster (Layout.size l) (Picture.image box px)
                (Picture.image window gathered)
          | l -> failf "%d images" (List.length l));
      cases "the large image of any mark is gathered, drawing what it draws"
        ~id:fst
        [ ("grey", 1); ("RGB", 3); ("RGBA", 4) ]
        (fun (_, c) ->
          let px =
            Nx.init Nx.uint8 [| 200; 300; c |] (fun i ->
                ((i.(0) * 3) + (i.(1) * 5) + (i.(2) * 70)) mod 256)
          in
          (* A box off the device pixels, so the gather has samples outside. *)
          let placed r =
            let at = Coord.point (Mark.projection r) in
            Box2.of_pts (at 0.13 0.87) (at 0.71 0.21)
          in
          let box = ref None in
          let f =
            Mark.v ~name:"picture" [] (fun r ->
                box := Some (placed r);
                Picture.image (placed r) px)
          in
          let size = Size.panels 20. 20. in
          let d = drawn ~size f in
          let l = layout size (resolve f) in
          match images d with
          | [ (window, gathered) ] ->
              let s = Nx.shape gathered in
              less int ~than:(200 * 300) (s.(0) * s.(1));
              same_raster (Layout.size l)
                (Picture.image (Option.get !box) px)
                (Picture.image window gathered)
          | l -> failf "%d images" (List.length l));
      cases "an image under a clip, an opacity or a tag is gathered" ~id:fst
        [
          ("clip", fun box p -> Picture.clip (Path.rect box) p);
          ("opacity", fun _ p -> Picture.opacity 0.5 p);
          ( "tag",
            fun _ p ->
              Picture.tag
                { Picture.id = Nx.Ptree.Path.root; rows = Picture.Rows [||] }
                p );
        ]
        (fun (_, wrap) ->
          let s = Nx.shape (wrapped_image wrap) in
          less int ~than:(200 * 300) (s.(0) * s.(1)));
      cases "an image under a transform or a stamp is left whole" ~id:fst
        [
          ( "transform",
            fun _ p -> Picture.transform (Affine.translate 0.5 0.5) p );
          ("stamp", fun _ p -> Picture.stamp [| 0.5 |] [| 0.5 |] p);
        ]
        (fun (_, wrap) ->
          equal (array int) [| 200; 300; 4 |] (Nx.shape (wrapped_image wrap)));
    ]

(* Mark.m4 *)

(* [m4_reference column ys rows] is what M4 keeps of the rows [rows] of one
   series in one panel, given in order: of each run of consecutive rows in one
   column, [column i], its first and last rows and the first rows of its lowest
   and highest values. A run of rows dropped, where [ys] is [nan], ends one. *)
let m4_reference column ys rows =
  let gap = -1 in
  let kept = ref [] and bin = ref None in
  let flush () =
    match !bin with
    | None -> ()
    | Some (key, _, _, _, _) when key = gap -> ()
    | Some (_, first, final, lo, hi) ->
        kept := first :: final :: lo :: hi :: !kept
  in
  List.iter
    (fun i ->
      let key = if Float.is_nan ys.(i) then gap else column i in
      match !bin with
      | Some (k, first, _, lo, hi) when k = key ->
          let lo = if ys.(i) < ys.(lo) then i else lo
          and hi = if ys.(i) > ys.(hi) then i else hi in
          bin := Some (k, first, i, lo, hi)
      | _ ->
          flush ();
          bin := Some (key, i, i, i, i))
    rows;
  flush ();
  Array.of_list (List.sort_uniq Int.compare !kept)

(* [columns ~density box domain] maps a quantity on a linear x scale of [domain]
   to its column in a panel of [box]: the device pixel it lies in, all those
   beyond the panel's device pixels on one side being one, cut at the domain's
   ends. The domain's ends lie in it, and a quantity on another edge lies after
   it. *)
let columns ~density box (a, b) v =
  let x = Box2.minx box +. ((v -. a) /. (b -. a) *. Box2.w box) in
  let first = Float.floor (Box2.minx box *. density)
  and last = Float.ceil (Box2.maxx box *. density) in
  let pixel = Float.floor (x *. density) in
  let pixel = Float.min last (Float.max (first -. 1.) pixel) in
  let side = if v < a then 0 else if v <= b then 1 else 2 in
  (3 * Float.to_int pixel) + side

(* [m4_kept ~size ~facets x ys] is the box of each panel of a mark of [x], [ys]
   and [facets] reduced by M4, and the rows its draw function reads in each, in
   the panels' order. The x scale's domain is [(0, 1000)]. *)
let m4_kept ?(size = Size.panels 50. 50.) ?(facets = []) x ys =
  let x = num ~scale:(Scale.linear ~domain:(0., 1000.) ()) x in
  let m, seen =
    probe ~reduce:Mark.m4
      ([ Mark.bind Role.x x; Mark.bind Role.y (num ys) ] @ facets)
      Mark.index
  in
  ignore (drawn ~size m);
  (panel_boxes size m, List.rev !seen)

(* [with_gaps y] is [y] with dropped runs of 1 to 5 rows, one of them first and
   one last. *)
let with_gaps y =
  let a = Nx.to_array y in
  let n = Array.length a in
  List.iter
    (fun (at, len) ->
      for i = at to Int.min (n - 1) (at + len - 1) do
        a.(i) <- nan
      done)
    [ (0, 2); (97, 1); (250, 5); (251 + (n / 3), 3); (n - 1, 1) ];
  f64 a

(* [m4_series (_, data)] states that M4 keeps of the one series [data ()] what
   the reference keeps, on the x domain [0, 1000] at density 1. *)
let m4_series (_, data) =
  let x, y = data () in
  let n = (Nx.shape x).(0) in
  match m4_kept x y with
  | [ box ], [ kept ] ->
      let x = Nx.to_array x in
      equal (array int)
        (m4_reference
           (fun i -> columns ~density:1. box (0., 1000.) x.(i))
           (Nx.to_array y) (List.init n Fun.id))
        kept
  | boxes, kept ->
      failf "%d panels, %d draws" (List.length boxes) (List.length kept)

let m4_inputs =
  let n = 1001 in
  let turning () =
    Nx.init Nx.float64 [| n |] (fun i ->
        Float.of_int (Int.min i.(0) (n - 1 - i.(0))) *. 2.)
  in
  [
    ("x rising", fun () -> (xs n, ys n));
    ( "x beyond the domain's ends",
      fun () -> (Nx.linspace Nx.float64 (-300.) 1300. 2001, ys 2001) );
    ("dropped runs", fun () -> (xs n, with_gaps (ys n)));
    ("x turning back", fun () -> (turning (), ys n));
  ]

(* Two facet panels of three series each, on the middle axis, so that a panel's
   series are not consecutive. *)
let m4_facets () =
  let n = 1001 and per = 3 in
  let x = Nx.broadcast_to [| per; 2; n |] (xs n) in
  let y = Nx.reshape [| per; 2; n |] (ys (2 * per * n)) in
  let boxes, kept = m4_kept x y ~facets:[ Mark.bind Role.fx (dim 1) ] in
  let x = Nx.to_array (xs n) and y = Nx.to_array y in
  let expected =
    List.mapi
      (fun p box ->
        Array.concat
          (List.init per (fun j ->
               let s = (j * 2) + p in
               m4_reference
                 (fun i -> columns ~density:1. box (0., 1000.) x.(i mod n))
                 y
                 (List.init n (fun i -> (s * n) + i)))))
      boxes
  in
  equal int 2 (List.length boxes);
  equal (list (array int)) expected kept

(* One series whose rows alternate between two facet panels by blocks of 100,
   with a dropped run in each panel. *)
let m4_split_facets () =
  let n = 2000 and block = 100 in
  let panel i = i / block mod 2 in
  let x = xs n and y = Nx.to_array (ys n) in
  List.iter (fun i -> y.(i) <- nan) [ 150; 151; 260 ];
  let side =
    Nx.create Nx.int32 [| n |] (Array.init n (fun i -> Int32.of_int (panel i)))
  in
  let boxes, kept =
    m4_kept x (f64 y) ~facets:[ Mark.bind Role.fx (cat side) ]
  in
  let x = Nx.to_array x in
  let expected =
    List.mapi
      (fun k box ->
        m4_reference
          (fun i -> columns ~density:1. box (0., 1000.) x.(i))
          y
          (List.filter (fun i -> panel i = k) (List.init n Fun.id)))
      boxes
  in
  equal int 2 (List.length boxes);
  equal (list (array int)) expected kept

(* Inked pixels *)

(* [stray a b] is the pixels that one of the raster images [a] and [b] inks with
   no pixel the other inks among the 3 by 3 they centre. A pixel is inked if its
   alpha is not [0]. *)
let stray a b =
  let s = Nx.shape a in
  let h = s.(0) and w = s.(1) in
  let a = Nx.to_array a and b = Nx.to_array b in
  let inked t i j = t.((((i * w) + j) * 4) + 3) > 0 in
  let near t i j =
    let found = ref false in
    for i' = Int.max 0 (i - 1) to Int.min (h - 1) (i + 1) do
      for j' = Int.max 0 (j - 1) to Int.min (w - 1) (j + 1) do
        if inked t i' j' then found := true
      done
    done;
    !found
  in
  let acc = ref [] in
  for i = h - 1 downto 0 do
    for j = w - 1 downto 0 do
      if (inked a i j && not (near b i j)) || (inked b i j && not (near a i j))
      then acc := (i, j) :: !acc
    done
  done;
  !acc

(* A trace: [n] rows over a panel [width] points wide drawn at [density] with a
   pen [pen] points wide along [curve]; [along] says whether x rises, turns back
   halfway or goes back and forth 7 times, [zoom] that the x domain holds the
   middle 80% of the data, and [facets] that the trace is two facet panels of
   two series each. *)
type trace = {
  n : int;
  width : float;
  density : float;
  pen : float;
  curve : Curve.t;
  signal : [ `Noise | `Walk | `Sine ];
  gaps : bool;
  along : [ `Rising | `Turning | `Waving ];
  zoom : bool;
  facets : bool;
}

let pp_trace ppf t =
  Format.fprintf ppf
    "{ n = %d; width = %g; density = %g; pen = %g; curve = %a; signal = %s; \
     gaps = %b; along = %s; zoom = %b; facets = %b }"
    t.n t.width t.density t.pen Curve.pp t.curve
    (match t.signal with
    | `Noise -> "noise"
    | `Walk -> "walk"
    | `Sine -> "sine")
    t.gaps
    (match t.along with
    | `Rising -> "rising"
    | `Turning -> "turning"
    | `Waving -> "waving")
    t.zoom t.facets

let gen_trace =
  let open Gen in
  with_pp pp_trace
    (map
       (fun ( (n, width, density),
              (pen, curve, signal),
              (gaps, along, zoom, facets) ) ->
         { n; width; density; pen; curve; signal; gaps; along; zoom; facets })
       (triple
          (triple (int_range 600 3_000)
             (of_list [ 50.; 50.37; 33.3 ])
             (of_list [ 1.; 1.3; 2. ]))
          (triple
             (of_list [ 0.5; 2.; 7. ])
             (of_list Curve.[ linear; step_after; step_before; step_mid ])
             (of_list [ `Noise; `Walk; `Sine ]))
          (quad bool (of_list [ `Rising; `Turning; `Waving ]) bool bool)))

(* Two traces that meet every cover: a thin pen over dropped rows waving, the
   largest trace, and a wide pen zoomed over facets. *)
let trace_examples =
  [
    {
      n = 6_000;
      width = 33.3;
      density = 1.3;
      pen = 0.5;
      curve = Curve.step_mid;
      signal = `Walk;
      gaps = true;
      along = `Waving;
      zoom = false;
      facets = false;
    };
    {
      n = 3_000;
      width = 50.37;
      density = 2.;
      pen = 7.;
      curve = Curve.linear;
      signal = `Noise;
      gaps = false;
      along = `Turning;
      zoom = true;
      facets = true;
    };
  ]

(* [line_at ~pen ~curve ~whole x y] is a line of [x] and [y] stroked at [pen]
   along [curve]. When [whole], its stroke is bound to one category per row, a
   channel that varies along the series, so that the line is not reduced, yet
   draws one series in one colour. *)
let line_at ?fx ~pen ~curve ~whole x y =
  let shape = if whole then Nx.shape y else [| 1 |] in
  let stroke = cat (Nx.zeros Nx.int32 shape) in
  line ?fx ~x ~y:(num y) ~stroke ~width:(const pen) ~curve ()

let inks_alike t =
  cover "a line thinner than a column" (t.pen *. t.density < 1.);
  cover "a line wider than four device pixels" (t.pen *. t.density > 4.);
  cover "dropped rows" t.gaps;
  cover "x going back and forth" (t.along = `Waving);
  cover "x beyond the domain" t.zoom;
  cover "facet panels" t.facets;
  let y =
    match t.signal with
    | `Noise -> ys t.n
    | `Walk -> Nx.cumsum (ys t.n)
    | `Sine -> Nx.sin (Nx.linspace Nx.float64 0. 6. t.n)
  in
  let y = if t.gaps then with_gaps y else y in
  let x =
    let at f = Nx.init Nx.float64 [| t.n |] (fun i -> f i.(0)) in
    match t.along with
    | `Rising -> xs t.n
    | `Turning -> at (fun i -> Float.of_int (Int.min i (t.n - i)))
    | `Waving ->
        let period = t.n / 7 in
        at (fun i ->
            let k = i mod period in
            Float.of_int (Int.min k (period - k)))
  in
  let hi = Nx.item [] (Nx.max x) in
  let x, y, fx =
    if not t.facets then (x, y, None)
    else
      let shape = [| 2; 2; t.n |] in
      let ys = [ y; Nx.neg y; Nx.mul_s y 0.5; Nx.add_s y 1. ] in
      ( Nx.broadcast_to shape x,
        Nx.reshape shape (Nx.stack ~axis:0 ys),
        Some (dim 0) )
  in
  let x =
    if t.zoom then num ~scale:(Scale.linear ~domain:(0.1 *. hi, 0.9 *. hi) ()) x
    else num x
  in
  let page ~whole =
    let f =
      layer
        [
          line_at ?fx ~pen:t.pen ~curve:t.curve ~whole x y;
          axis ~show:false "x";
          axis ~show:false "y";
        ]
    in
    let d =
      drawn ~theme:transparent ~density:t.density
        ~size:(Size.panels t.width 50.) f
    in
    (* The whole line's stroke varies along it by shape, so m4 leaves it whole:
       its reference draws every row. *)
    if whole then
      equal ~msg:"rows of the whole line" int
        (Array.fold_left
           (fun n v -> if Float.is_nan v then n else n + 1)
           0 (Nx.to_array y))
        (List.fold_left
           (fun acc -> function
             | Picture.Rows rows, _ -> acc + Array.length rows | _ -> acc)
           0 (tags mark_id d));
    let r = Drawing.renderable d in
    (* Two device pixels of margin on every side, so that no ink is cut by the
       page's edge. *)
    let m = 2. /. t.density in
    Raster.render ~density:t.density
      (Renderable.v
         (Renderable.w r +. (2. *. m))
         (Renderable.h r +. (2. *. m))
         (Picture.transform (Affine.translate m m) (Renderable.picture r)))
  in
  equal (list (pair int int)) [] (stray (page ~whole:true) (page ~whole:false))

let square u = u *. u
let folded v = map_range (fun u -> Float.abs (u -. 0.5) *. 2.) (num v)
let x_of c = Mark.bind Role.x c
let y_of n = Mark.bind Role.y (num (ys n))

let m4s =
  group "Mark.m4"
    [
      test "m4 keeps every row at four rows per column" (fun () ->
          let _, kept = m4_kept (xs 200) (ys 200) in
          equal (list int) [ 200 ] (List.map Array.length kept));
      cases
        "m4 keeps the first, last, lowest and highest rows of each run in a \
         column"
        ~id:fst m4_inputs m4_series;
      test "m4 keeps every row when x is in no order" (fun () ->
          let n = 1001 in
          let x = Nx.Rng.uniform ~key:(Nx.Rng.key 7) Nx.float64 [| n |] in
          (* A few columns, so that some runs have three rows or more. *)
          let size = Size.panels 5. 50. in
          let _, kept = m4_kept ~size (Nx.mul_s x 1000.) (ys n) in
          equal (list int) [ n ] (List.map Array.length kept));
      cases "m4 keeps every row of a position that map_range or stack moves"
        ~id:fst
        [
          ("x mapped", fun n -> [ x_of (map_range square (num (xs n))); y_of n ]);
          ( "y mapped",
            fun n -> [ x_of (num (xs n)); Mark.bind Role.y (folded (ys n)) ] );
          ( "y stacked",
            fun n ->
              [ x_of (num (xs n)); Mark.bind ~stack:`Zero Role.y (num (ys n)) ]
          );
        ]
        (fun (_, bindings) ->
          let n = 1001 in
          let m, seen = probe ~reduce:Mark.m4 (bindings n) Mark.index in
          ignore (drawn ~size:(Size.panels 50. 50.) m);
          equal (list int) [ n ] (List.map Array.length !seen));
      test "m4 reduces the series of each facet panel" m4_facets;
      test "m4 joins a series' rows across the rows of other facet panels"
        m4_split_facets;
      test "m4 reduces a line over instants as over its normalised values"
        (fun () ->
          let n = 1001 in
          let counts = Nx.cast Nx.int64 (Nx.arange Nx.int32 0 n 1) in
          let ys = ys n in
          let kept x =
            let m, seen =
              probe ~reduce:Mark.m4
                [ Mark.bind Role.x x; Mark.bind Role.y (num ys) ]
                Mark.index
            in
            ignore (drawn ~size:(Size.panels 50. 50.) m);
            !seen
          in
          let span = (Time.v Ms 0L, Time.v Ms (Int64.of_int (n - 1))) in
          let on_time =
            kept (time ~scale:(Scale.time ~domain:span ()) Ms counts)
          and on_line =
            kept
              (num
                 ~scale:(Scale.linear ~domain:(0., Float.of_int (n - 1)) ())
                 counts)
          in
          less int ~than:n (Array.length (List.hd on_time));
          equal (list (array int)) on_line on_time);
      prop "m4 inks what the whole line inks, within a pixel" ~count:40
        ~examples:trace_examples gen_trace inks_alike;
    ]

(* Mark.cells *)

let viridis_of r v =
  let s = Resolved.scale r (Scale.linear ~name:"color" ()) in
  Scheme.color Scheme.viridis (Scale.normalize s v)

(* [cells_image h w at] is the image whose pixel [(i, j)] is [rgba (at i j)]. *)
let cells_image h w at =
  let a = Array.make (h * w * 4) 0 in
  for i = 0 to h - 1 do
    for j = 0 to w - 1 do
      Array.blit (rgba (at i j)) 0 a (((i * w) + j) * 4) 4
    done
  done;
  Nx.create Nx.uint8 [| h; w; 4 |] a

let heatmap ?opacity z =
  layer [ rect ~x:(dim 1) ~y:(dim 0) ~fill:(num z) ?opacity () ]

let z23 () = Nx.create Nx.float64 [| 2; 3 |] [| 0.; 1.; 2.; 3.; 4.; 5. |]

(* [cells d] is the box and pixels of each cells image of the mark [0] of
   [d]. *)
let cells d =
  List.filter_map
    (function
      | Picture.Cells _, Picture.Image i -> Some (i.box, i.pixels) | _ -> None)
    (tags mark_id d)

let one_image = function
  | [ (_, px) ] -> px
  | l -> failf "%d images" (List.length l)

let cells_group =
  group "Mark.cells"
    [
      test "cells paints each cell with its row's fill" (fun () ->
          let f = heatmap (z23 ()) in
          let r = resolve f in
          let at i j = viridis_of r (Float.of_int ((i * 3) + j)) in
          equal (array int)
            (Nx.to_array (cells_image 2 3 at))
            (Nx.to_array (one_image (cells (drawn f)))));
      test "cells paints the rows of any mark that names it" (fun () ->
          let mark =
            Mark.v ~name:"cells" ~reduce:Mark.cells
              Mark.
                [
                  bind Role.x (dim 1);
                  bind Role.y (dim 0);
                  bind Role.fill (num (z23 ()));
                ]
              (fun _ -> Picture.empty)
          in
          equal (array int)
            (Nx.to_array (one_image (cells (drawn (heatmap (z23 ()))))))
            (Nx.to_array (one_image (cells (drawn (layer [ mark ]))))));
      test "cells paints each cell at its row's opacity" (fun () ->
          let z = z23 () in
          let opacity = num ~scale:(Scale.linear ~domain:(0., 5.) ()) z in
          let f = heatmap ~opacity z in
          let r = resolve f in
          let at i j =
            let k = Float.of_int ((i * 3) + j) in
            let c = viridis_of r k in
            Color.with_alpha (Color.alpha c *. (k /. 5.)) c
          in
          equal (array int)
            (Nx.to_array (cells_image 2 3 at))
            (Nx.to_array (one_image (cells (drawn f)))));
      test "a cell no row covers paints nothing" (fun () ->
          let f =
            layer
              [
                rect
                  ~x:(strings [| "a"; "b"; "a" |])
                  ~y:(strings [| "p"; "p"; "q" |])
                  ();
              ]
          in
          equal int 0 (Nx.item [ 1; 1; 3 ] (one_image (cells (drawn f)))));
      test "rows that share a cell draw as rectangles" (fun () ->
          let f =
            layer
              [
                rect ~x:(strings [| "a"; "a" |]) ~y:(strings [| "p"; "p" |]) ();
              ]
          in
          let d = drawn f in
          equal (pair int int) (0, 2)
            (List.length (cells d), List.length (fills mark_id d)));
      test "a heatmap draws its cells where map_range puts them" (fun () ->
          let f =
            layer
              [
                rect
                  ~x:(map_range (fun u -> 1. -. u) (dim 1))
                  ~y:(dim 0)
                  ~fill:(num (z23 ()))
                  ();
              ]
          in
          let d = drawn f and p = panel f in
          equal int 0 (List.length (cells d));
          let ends (_, _, path) =
            let b = Option.get (Path.bounds path) in
            let at x = (x -. Box2.minx p.box) /. Box2.w p.box in
            (at (Box2.minx b), at (Box2.maxx b))
          in
          let third k = Float.of_int k /. 3. in
          let row = List.init 3 (fun j -> (third (2 - j), third (3 - j))) in
          equal
            (list (pair (float 1e-9) (float 1e-9)))
            (row @ row)
            (List.map ends (fills mark_id d)));
      test "a heatmap of few rows over many cells draws rectangles" (fun () ->
          let n = 1_100 in
          let c () = cat (Nx.arange Nx.int32 0 n 1) in
          let d = drawn (layer [ rect ~x:(c ()) ~y:(c ()) () ]) in
          equal (pair int int) (0, n)
            (List.length (cells d), List.length (fills mark_id d)));
      test "a heatmap on a padded band scale draws rectangles" (fun () ->
          let f =
            layer
              [
                rect
                  ~x:(dim ~scale:(Scale.band ~padding:0.1 ()) 1)
                  ~y:(dim 0)
                  ~fill:(num (z23 ()))
                  ();
              ]
          in
          let d = drawn f and r = resolve f in
          equal
            (pair int (list color))
            (0, List.init 6 (fun k -> viridis_of r (Float.of_int k)))
            ( List.length (cells d),
              List.map (fun (_, c, _) -> c) (fills mark_id d) ));
      test "a gathered heatmap draws what the whole image draws" (fun () ->
          let h = 300 and w = 400 in
          let z =
            Nx.init Nx.float64 [| h; w |] (fun i ->
                Float.of_int ((i.(0) * 7) + (i.(1) * 13 mod 101)))
          in
          let f = heatmap z in
          let size = Size.panels 40. 30. in
          let r = resolve f in
          let l = layout size r in
          match cells (drawn ~size f) with
          | [ (window, px) ] ->
              less int ~than:(h * w) (Nx.numel px / 4);
              let box = (List.hd (Layout.panels l)).box in
              let whole =
                cells_image h w (fun i j -> viridis_of r (Nx.item [ i; j ] z))
              in
              same_raster (Layout.size l) (Picture.image box whole)
                (Picture.image window px)
          | l -> failf "%d images" (List.length l));
    ]

(* Mark.raster *)

(* [dots_with ~alpha reduce n] is a mark of [n] dots filled at [alpha], reduced
   by [reduce]. *)
let dots_with ?(alpha = 0.3) reduce n =
  let e = Nx.Rng.uniform ~key:(Nx.Rng.key 4) Nx.float64 [| n; 2 |] in
  let disc = Picture.fill Color.black (Path.circle (P2.v 0. 0.) 1.5) in
  Mark.v ~name:"dots" ?reduce
    [
      Mark.bind Role.x (num Nx.(slice [ A; I 0 ] e));
      Mark.bind Role.y (num Nx.(slice [ A; I 1 ] e));
    ]
    (fun r ->
      let xs, ys = Mark.points r in
      Picture.stamp
        ~fills:(Array.make (Mark.length r) (Color.v ~alpha 0.1 0.3 0.8))
        xs ys disc)

(* A panel of 20 by 20 points has 400 device pixels at density 1 and 1,600 at
   density 2, fewer than the dots, so raster applies at both. The 18 cases are
   checked whole. *)
let raster_as_drawn (alpha, density, n) =
  cover "the lightest opacity" (alpha = 0.02);
  cover "an opaque opacity" (alpha = 1.);
  let size = Size.panels 20. 20. in
  let page reduce =
    let d = drawn ~density ~size (dots_with ~alpha reduce n) in
    (d, Raster.render ~density (Drawing.renderable d))
  in
  let reduced, got = page (Some Mark.raster) in
  let _, expected = page None in
  equal int 1 (List.length (images reduced));
  within_one ~msg:"pixels" expected got

let rasters =
  group "Mark.raster"
    [
      prop "raster draws what the picture paints, within a level" ~count:30
        (Gen.triple
           (Gen.of_list ~pp:Format.pp_print_float [ 0.02; 0.3; 1. ])
           (Gen.of_list ~pp:Format.pp_print_float [ 1.; 2. ])
           (Gen.of_list ~pp:Format.pp_print_int [ 1_601; 2_400; 4_000 ]))
        raster_as_drawn;
      cases "raster draws dots as one image past its thresholds"
        ~id:(fun (n, w, _) -> Printf.sprintf "%d dots in %g by %g points" n w w)
        [
          (20_000, 400., false);
          (20_001, 400., true);
          (100, 10., false);
          (101, 10., true);
        ]
        (fun (n, w, image) ->
          let d =
            drawn ~size:(Size.panels w w)
              (layer [ dots_with (Some Mark.raster) n ])
          in
          equal (pair int int)
            (if image then (1, 0) else (0, 1))
            (List.length (images d), List.length (stamps d));
          equal ~msg:"rows named" (list int)
            [ (if image then 0 else n) ]
            (List.map
               (function Picture.Rows r, _ -> Array.length r | _ -> -1)
               (tags mark_id d)));
      test
        "raster paints the panel's picture at the density, over the device \
         pixels it reaches" (fun () ->
          let density = 2. and size = Size.panels 60.3 40.7 in
          let pictures = ref [] in
          let uniform k =
            num (Nx.Rng.uniform ~key:(Nx.Rng.key k) Nx.float64 [| 25_000 |])
          in
          let f =
            layer
              [
                Mark.v ~name:"dots" ~reduce:Mark.raster
                  [ Mark.bind Role.x (uniform 5); Mark.bind Role.y (uniform 6) ]
                  (fun r ->
                    let xs, ys = Mark.points r in
                    let p =
                      Picture.stamp
                        ~fills:
                          (Array.make (Mark.length r)
                             (Color.v ~alpha:0.3 0.1 0.3 0.8))
                        xs ys
                        (Picture.fill Color.black
                           (Path.circle (P2.v 0. 0.) 1.5))
                    in
                    pictures := p :: !pictures;
                    p);
              ]
          in
          let d = drawn ~density ~size f in
          match (images d, !pictures) with
          | [ (b, px) ], [ p ] ->
              (* Device rows count from the page's top. *)
              let bounds = Option.get (Picture.bounds p) in
              let snap g v = g (v *. density) /. density in
              let h = Renderable.h (Drawing.renderable d) in
              let x0 = snap Float.floor (Box2.minx bounds)
              and y0 = h -. snap Float.ceil (h -. Box2.miny bounds)
              and y1 = h -. snap Float.floor (h -. Box2.maxy bounds) in
              let window =
                Box2.v x0 y0
                  (snap Float.ceil (Box2.maxx bounds) -. x0)
                  (y1 -. y0)
              in
              equal (Testable.make ~pp:Box2.pp ~equal:Box2.equal) window b;
              let painted =
                Raster.render ~density
                  (Renderable.v (Box2.w window) (Box2.h window)
                     (Picture.transform (Affine.translate (-.x0) (-.y0)) p))
              in
              equal (array int) (Nx.to_array painted) (Nx.to_array px)
          | is, ps ->
              failf "%d images, %d pictures" (List.length is) (List.length ps));
    ]

(* Mark.broadcast, Mark.v *)

let broadcast_law (shape, spec) =
  let b = bound spec in
  equal (array int)
    (rows_of ~shape [ b ] Mark.shape)
    (Mark.broadcast ~shape [ b ])

(* [swatch_fills fill] is the fill of each swatch of the size legend of a mark
   whose fill is [fill], if bound. *)
let swatch_fills fill =
  let sizes = path [ Field "legend"; Field "size"; Field "num" ] in
  let seen = ref [] in
  let m =
    Mark.v ~name:"probe"
      ~swatch:(fun rows ->
        if Nx.Ptree.Path.equal (Mark.id rows) sizes then
          seen := Mark.get rows Role.fill :: !seen;
        Picture.empty)
      (Mark.bind Role.size (num (f64 [| 1.; 2.; 3.; 4. |]))
      :: Option.to_list (Option.map (Mark.bind Role.fill) fill))
      (fun _ -> Picture.empty)
  in
  ignore (drawn m);
  List.rev !seen

let neutral =
  let ink = Theme.ink Theme.default in
  Color.with_alpha (0.5 *. Color.alpha ink) ink

(* Rooms *)

let span4 name = Scale.linear ~name ~domain:(0., 4.) ()
let at4 name a = num ~scale:(span4 name) (f64 a)

(* [half_axis_line d] is half the width of the x axis line that [d] draws. *)
let half_axis_line d =
  match strokes (path [ Field "axis"; Field "x" ]) d with
  | (s, _, _) :: _ -> Stroke.width s /. 2.
  | [] -> failf "no axis line"

(* [rooms p] is the rooms of the panel [p] at its left, right, bottom and top
   edges. *)
let rooms (p : Layout.panel) =
  let b = p.box and d = p.domain in
  [
    Box2.minx d -. Box2.minx b;
    Box2.maxx b -. Box2.maxx d;
    Box2.miny d -. Box2.miny b;
    Box2.maxy b -. Box2.maxy d;
  ]

(* A mark of reach [r] at the positions [xs] and [ys], on scales of domain (0,
   4), that draws nothing. *)
let reaching ?(bindings = []) r xs ys =
  Mark.v ~name:"reaching"
    ~reach:(Mark.past (fun _ -> r))
    ([ Mark.bind Role.x (at4 "x" xs); Mark.bind Role.y (at4 "y" ys) ] @ bindings)
    (fun _ -> Picture.empty)

let gen_ink =
  Gen.triple
    (Gen.of_list ~pp:Symbol.pp every_symbol)
    (Gen.pair (Gen.float_range 0. 400.) Gen.bool)
    (Gen.pair (Gen.float_range 60. 200.) (Gen.float_range 60. 200.))

(* [clear_of_edges size f] states that the ink of the first mark of the layer
   [f] lies in its panel, half the axis line's width inside its edges. *)
let clear_of_edges size f =
  let d = drawn ~size f and b = (panel ~size f).box in
  let half = half_axis_line d in
  let ink = Option.get (Picture.bounds (Picture.group (outermost mark_id d))) in
  let tol = 1e-9 in
  at_least ~msg:"left" float_exact
    ~than:(Box2.minx b +. half -. tol)
    (Box2.minx ink);
  at_most ~msg:"right" float_exact
    ~than:(Box2.maxx b -. half +. tol)
    (Box2.maxx ink);
  at_least ~msg:"bottom" float_exact
    ~than:(Box2.miny b +. half -. tol)
    (Box2.miny ink);
  at_most ~msg:"top" float_exact
    ~than:(Box2.maxy b -. half +. tol)
    (Box2.maxy ink)

(* Dots at the corners and the centre of their domains. *)
let ink_law (symbol, (area, stroked), (w, h)) =
  cover "a dot of more than 200 square points" (area > 200.);
  cover "a stroked dot" stroked;
  let stroke = if stroked then Some (const Color.red) else None in
  let f =
    layer
      [
        dot ?stroke ~symbol:(const symbol) ~size:(const area)
          ~x:(at4 "x" [| 0.; 4.; 0.; 4.; 2. |])
          ~y:(at4 "y" [| 0.; 4.; 4.; 0.; 2. |])
          ();
        frame ();
      ]
  in
  clear_of_edges (Size.panels w h) f

(* The rooms of the panel of [labels], in a square [side] points on a side or
   more, hold the texts: the ink lies clear of the axis lines, and the room of
   an end is [0.] or the ink touches the line there. *)
let texts_law ((rows, (halign, valign), _), side) =
  let column f = num (f64 (Array.of_list (List.map f rows))) in
  let f =
    labels ~halign ~valign
      ~angle:(column (fun (_, (a, _, _)) -> a))
      ~dx:(column (fun (_, (_, dx, _)) -> dx))
      ~dy:(column (fun (_, (_, _, dy)) -> dy))
      (List.map fst rows)
  in
  let size = Size.panels side side in
  clear_of_edges size f;
  let d = drawn ~size f and p = panel ~size f in
  let half = half_axis_line d in
  let ink = Option.get (Picture.bounds (Picture.group (outermost mark_id d))) in
  let left (i : Box2.t) (b : Box2.t) =
    [
      Box2.minx i -. Box2.minx b;
      Box2.maxx b -. Box2.maxx i;
      Box2.miny i -. Box2.miny b;
      Box2.maxy b -. Box2.maxy i;
    ]
  in
  (* A room is read off two boxes, within their rounding. *)
  let kept room = room > 1e-9 in
  cover "a room" (List.exists kept (rooms p));
  cover "an end without one" (not (List.for_all kept (rooms p)));
  cover "a panel longer than its square" (Box2.w p.box > side +. 1e-9);
  List.iter2
    (fun room left -> if kept room then equal near half left)
    (rooms p) (left ink p.box)

let gen_reaching =
  let at = Gen.float_range 0. 4. in
  Gen.map
    (fun (r, ps) ->
      let xs, ys = List.split (Array.to_list ps) in
      (r, Array.of_list xs, Array.of_list ys))
    (Gen.pair (Gen.float_range 0. 10.)
       (Gen.array ~size:(Gen.int_range 1 4) (Gen.pair at at)))

(* On a side [l] long with rooms [a] and [b], the mark covering [lo] to [hi]
   asks [a + lo (l - a - b) >= r] and [b + (1 - hi) (l - a - b) >= r], [r] its
   reach and half the axis line; each room is [0.] or meets its ask exactly. *)
let least_law (r, xs, ys) =
  let f = reaching r xs ys in
  let d = drawn f and p = panel f in
  let r' = if r > 0. then r +. half_axis_line d else 0. in
  let lo a = Array.fold_left Float.min 4. a /. 4.
  and hi a = Array.fold_left Float.max 0. a /. 4. in
  cover "a room" (List.exists (fun x -> x > 0.) (rooms p));
  cover "a side without one" (List.exists (fun x -> x = 0.) (rooms p));
  let side msg room cover d =
    at_least ~msg float_exact ~than:(r' -. 1e-9) (room +. (cover *. d));
    if room > 0. then equal ~msg near r' (room +. (cover *. d))
  in
  let b = p.box and dm = p.domain in
  match rooms p with
  | [ left; right; bottom; top ] ->
      side "left" left (lo xs) (Box2.w dm);
      side "right" right (1. -. hi xs) (Box2.w dm);
      side "bottom" bottom (lo ys) (Box2.h dm);
      side "top" top (1. -. hi ys) (Box2.h dm);
      equal ~msg:"the box" (pair near near) (100., 100.) (Box2.w b, Box2.h b)
  | _ -> failf "four rooms"

let monotone_law ((r, xs, ys), (r', xs', ys')) =
  let a = reaching r xs ys and b = reaching r' xs' ys' in
  let one = rooms (panel a) and both = rooms (panel (layer [ a; b ])) in
  List.iter2 (fun x y -> at_least float_exact ~than:(x -. 1e-9) y) one both;
  equal ~msg:"a mark of reach 0" (list near) one
    (rooms (panel (layer [ a; reaching 0. xs' ys' ])))

(* Rows within their domain, its ends included, under rooms of any reach. *)
let gen_inside =
  let at = Gen.one_of [ Gen.of_list [ 0.; 1. ]; Gen.float_range 0. 1. ] in
  let pp ppf (r, (w, h), ps) =
    Format.fprintf ppf "reach %h in %h x %h at %a" r w h
      Format.(
        pp_print_list ~pp_sep:pp_print_space (fun ppf (u, v) ->
            fprintf ppf "(%h, %h)" u v))
      (Array.to_list ps)
  in
  Gen.with_pp pp
    (Gen.triple (Gen.float_range 0. 20.)
       (Gen.pair (Gen.float_range 40. 200.) (Gen.float_range 40. 200.))
       (Gen.array ~size:(Gen.int_range 1 6) (Gen.pair at at)))

let inside_law (r, (w, h), ps) =
  let us = Array.map fst ps and vs = Array.map snd ps in
  cover "a row at an end" (Array.exists (fun u -> u = 0. || u = 1.) us);
  let xs, ys =
    rows_of ~size:(Size.panels w h)
      ~reach:(Mark.past (fun _ -> r))
      [
        Mark.bind Role.x (num ~scale:unit_scale (f64 us));
        Mark.bind Role.y (num ~scale:unit_scale (f64 vs));
      ]
      Mark.points
  in
  equal ~msg:"finite" (array bool)
    (Array.make (Array.length us) true)
    (Array.map2 (fun x y -> Float.is_finite x && Float.is_finite y) xs ys)

let rooms_group =
  group "rooms"
    [
      prop "a row within its domain, its ends included, has a point"
        ~examples:
          [
            (* Rounding put the end of the domain an ulp past it. *)
            ( 0x1.17c0af1cc5cbp+3,
              (0x1.76p+7, 0x1.4p+5),
              [| (1., 0.); (1., 0.); (1., 0.); (0x1.30866c23d8b1cp-7, 0.) |] );
          ]
        gen_inside inside_law;
      prop "a dot's ink lies in the panel, clear of the axis line" gen_ink
        ink_law;
      prop "the rooms are the least that hold each text"
        ~examples:
          [
            (* Each text reaches the end its point is far from. *)
            ( ( [
                  ((0.9, 0.5, "a long text"), (0., 0., 0.));
                  ((0.1, 0.5, "a long text"), (Float.pi, 0., 0.));
                ],
                (`Right, `Middle),
                false ),
              20. );
            ( ( [ ((0x1.fcf3975e8p-1, 0., "Hi"), (3.667, 1.76, 0.)) ],
                (`Left, `Top),
                false ),
              5. );
          ]
        (Gen.pair gen_labels (Gen.float_range 5. 60.))
        texts_law;
      test "two texts that face each other keep their panel's aspect" (fun () ->
          let f =
            layer
              [
                Hugin.text ~halign:`Right
                  ~angle:(num (f64 [| 0.; Float.pi |]))
                  ~x:(at4 "x" [| 3.6; 0.4 |])
                  ~y:(at4 "y" [| 2.; 2. |])
                  ~text:(const (Text.v "a long text"))
                  ();
              ]
            |> coord (Coord.cartesian ~aspect:1. ())
          in
          let size = Size.panels 20. 20. in
          clear_of_edges size f;
          let d = (panel ~size f).domain in
          greater near ~than:0. (Box2.w d);
          equal near (Box2.w d) (Box2.h d));
      test "a row drawn alone has no part of a series cut by a dropped row"
        (fun () ->
          let runs xs ys =
            Mark.v ~name:"runs" ~reach:Mark.drawn
              [ Mark.bind Role.x (at4 "x" xs); Mark.bind Role.y (at4 "y" ys) ]
              (fun rows ->
                let bar r =
                  let xs, ys = Mark.points r in
                  Picture.stroke (Stroke.v 6.) Color.black
                    (Path.polyline
                       [| xs.(0); xs.(0) |]
                       [| ys.(0); ys.(0) +. 8. |])
                in
                Picture.group (List.map bar (List.concat (Mark.series rows))))
          in
          equal (list near)
            (rooms (panel (runs [| 0.; 4. |] [| 0.; 4. |])))
            (rooms (panel (runs [| 0.; 2.; 4. |] [| 0.; nan; 4. |]))));
      prop "the rooms are the least that hold a mark's ink" gen_reaching
        least_law;
      prop "adding a mark shrinks no room, and one of reach 0 changes none"
        (Gen.pair gen_reaching gen_reaching)
        monotone_law;
      test "stroked cells on bands of no padding lie clear of the axis line"
        (fun () ->
          let bands = Scale.band ~padding:0. () in
          let names = [| "a"; "b"; "a"; "b" |]
          and rows = [| "p"; "p"; "q"; "q" |] in
          clear_of_edges (Size.panels 80. 80.)
            (layer
               [
                 rect
                   ~x:(strings ~scale:bands names)
                   ~y:(strings ~scale:(Scale.band ~padding:0. ()) rows)
                   ~stroke:(const Color.red) ();
               ]));
      cases "a side whose marks all have reach 0 keeps no room" ~id:fst
        [
          ("bars", rect ~x:(strings [| "a"; "b" |]) ~y:(at4 "y" [| 0.; 4. |]) ());
          ( "an area",
            area ~x:(at4 "x" [| 0.; 4. |]) ~y:(at4 "y" [| 0.; 4. |]) () );
          ("an image", image (Nx.zeros Nx.uint8 [| 2; 2 |]));
          ( "a text outside its domain",
            Hugin.text ~x:(at4 "x" [| 5. |]) ~y:(at4 "y" [| 2. |])
              ~text:(const (Text.v "long"))
              () );
          ( "a text whose offset is missing",
            Hugin.text ~x:(at4 "x" [| 4. |]) ~y:(at4 "y" [| 4. |])
              ~dx:(num (f64 [| nan |]))
              ~text:(const (Text.v "long"))
              () );
          ( "a text at a place of the panel",
            Hugin.text ~x:(const 1.) ~y:(const 1.)
              ~text:(const (Text.v "long"))
              () );
          ( "a mark that states no reach",
            Mark.v ~name:"m"
              [
                Mark.bind Role.x (at4 "x" [| 0.; 4. |]);
                Mark.bind Role.y (at4 "y" [| 0.; 4. |]);
              ]
              (fun _ -> Picture.empty) );
        ]
        (fun (_, f) ->
          let p = panel f in
          equal (list near) (corners p.box) (corners p.domain));
      test "a scale shared down a column keeps one room in each panel"
        (fun () ->
          let f =
            grid
              [
                [ reaching 5. [| 0.; 4. |] [| 0.; 4. |] ];
                [
                  area ~x:(at4 "x" [| 1.; 3. |]) ~y:(num (f64 [| 1.; 2. |])) ();
                ];
              ]
            |> share [ ("x", `Shared) ]
          in
          match Layout.panels (layout (Size.panels 100. 50.) (resolve f)) with
          | [ a; b ] ->
              equal (pair near near)
                (Box2.minx a.domain, Box2.maxx a.domain)
                (Box2.minx b.domain, Box2.maxx b.domain);
              less near ~than:(Box2.w a.box) (Box2.w a.domain)
          | ps -> failf "%d panels" (List.length ps));
      test "a panel grows to hold its rooms, and a figure too small raises"
        (fun () ->
          let f = reaching 30. [| 0.; 4. |] [| 0.; 4. |] in
          let p = panel ~size:(Size.panels 10. 10.) f in
          let least = 2. *. (30. +. half_axis_line (drawn f)) in
          equal (pair near near) (least, least) (Box2.w p.box, Box2.h p.box);
          raises_match (Exn.invalid_arg ~sub:"the figure needs") (fun () ->
              layout (Size.figure 50. 50.) (resolve f)));
      test "a reach reads a size at the larger end of its range" (fun () ->
          let seen = ref [] in
          let reach r =
            seen := Option.get (Mark.get r Role.size) :: !seen;
            0.
          in
          let f =
            Mark.v ~name:"m" ~reach:(Mark.past reach)
              [
                Mark.bind Role.x (at4 "x" [| 0.; 4. |]);
                Mark.bind Role.size
                  (num
                     ~scale:(Scale.linear ~areas:(10., 50.) ())
                     (f64 [| 1.; 2. |]));
              ]
              (fun _ -> Picture.empty)
          in
          ignore (panel f);
          equal (list floats) [ [| 50. |] ] !seen);
      test "a reach is the greatest over the symbols of the mark" (fun () ->
          let reach r =
            match Mark.get r Role.symbol with
            | Some [| s |] when Symbol.equal s Symbol.square -> 7.
            | Some _ | None -> 3.
          in
          let symbols =
            Scale.band ~symbols:[| Symbol.circle; Symbol.square |] ()
          in
          let f =
            Mark.v ~name:"m" ~reach:(Mark.past reach)
              [
                Mark.bind Role.x (at4 "x" [| 0.; 4. |]);
                Mark.bind Role.y (at4 "y" [| 2.; 2. |]);
                Mark.bind Role.symbol (strings ~scale:symbols [| "a"; "b" |]);
              ]
              (fun _ -> Picture.empty)
          in
          let p = panel f in
          let r = 7. +. half_axis_line (drawn f) in
          equal (list near) [ r; r; 0.; 0. ] (rooms p));
      test "Mark.panel_domain is the panel's domain in its normalised positions"
        (fun () ->
          let seen = ref [] in
          let f =
            layer
              [
                reaching 5. [| 0.; 4. |] [| 0.; 4. |];
                Mark.v ~name:"m"
                  [ Mark.bind Role.x (at4 "x" [| 1. |]) ]
                  (fun r ->
                    seen := Mark.panel_domain r :: !seen;
                    Picture.empty);
              ]
          in
          ignore (drawn f);
          let p = panel f in
          let b = p.box and d = p.domain in
          let u x = (x -. Box2.minx b) /. Box2.w b
          and v y = (y -. Box2.miny b) /. Box2.h b in
          equal
            (list (list near))
            [
              [
                u (Box2.minx d);
                v (Box2.miny d);
                u (Box2.maxx d);
                v (Box2.maxy d);
              ];
            ]
            (List.map corners !seen));
    ]

(* Clip *)

(* [inside box b] is [true] iff the box [b] lies in [box]. *)
let inside box b =
  Box2.minx b >= Box2.minx box
  && Box2.miny b >= Box2.miny box
  && Box2.maxx b <= Box2.maxx box
  && Box2.maxy b <= Box2.maxy box

(* [cut box p] is [p] painted only within [box]: [p] itself if its bounds lie in
   [box]. *)
let cut box p =
  match Picture.bounds p with
  | Some b when not (inside box b) -> Picture.clip (Path.rect box) p
  | Some _ | None -> p

(* [cut_marks ?size f ids] is the picture of [f] with the picture of each mark
   of [ids] cut at the box of the panel it is drawn in, over its tag. *)
let cut_marks ?(size = Size.panels 100. 100.) f ids =
  let panels = Layout.panels (layout size (resolve f)) in
  let box_of id =
    List.find_map
      (fun (p : Layout.panel) ->
        if Nx.Ptree.Path.equal p.id id then Some p.box else None)
      panels
  in
  let rec go box (p : Picture.t) =
    match p with
    | Tag { tag; picture } when Option.is_some (box_of tag.id) ->
        Picture.tag tag (go (box_of tag.id) picture)
    | Tag { tag; _ } when List.exists (Nx.Ptree.Path.equal tag.id) ids -> (
        match box with Some b -> cut b p | None -> p)
    | Tag { tag; picture } -> Picture.tag tag (go box picture)
    | Group ps -> Picture.group (List.map (go box) ps)
    | Clip { rule; path; picture } -> Picture.clip ~rule path (go box picture)
    | Transform { m; picture } -> Picture.transform m (go box picture)
    | Opacity { opacity; picture } -> Picture.opacity opacity (go box picture)
    | Empty | Fill _ | Stroke _ | Glyphs _ | Image _ | Stamp _ -> p
  in
  go None (picture (drawn ~size f))

let pic = Testable.make ~pp:Picture.pp ~equal:Picture.equal

(* [same_picture ?size f g] states that [f] and [g] draw equal pictures. *)
let same_picture ?size f g =
  equal pic (picture (drawn ?size g)) (picture (drawn ?size f))

type clip_kind = Dot | Line | Area | Bar | Rule | Abline | Label

let clip_kinds = [ Dot; Line; Area; Bar; Rule; Abline; Label ]

let clip_kind_name = function
  | Dot -> "dot"
  | Line -> "line"
  | Area -> "area"
  | Bar -> "rect"
  | Rule -> "rule"
  | Abline -> "abline"
  | Label -> "text"

(* A built-in mark of [kind] on scales of domain (0, 4), at [ps], some beyond
   the domain, with a pen, a size or an offset of [k] points. *)
let clip_mark (kind, ps, k) =
  let us, vs = List.split (Array.to_list ps) in
  let us = Array.of_list us and vs = Array.of_list vs in
  let x = at4 "x" us and y = at4 "y" vs in
  match kind with
  | Dot -> dot ~x ~y ~size:(const (k *. k)) ()
  | Line -> line ~x ~y ~width:(const (k /. 2.)) ()
  | Area -> area ~x ~y ()
  | Bar ->
      rect ~x
        ~x2:(at4 "x" (Array.map (fun u -> u +. 1.) us))
        ~y ~stroke:(const Color.red) ()
  | Rule -> rule ~x ~width:(const (k /. 2.)) ()
  | Abline ->
      abline
        ~width:(const (k /. 2.))
        ~slope:(const (vs.(0) -. 2.))
        ~intercept:(const us.(0))
        ()
  | Label ->
      Hugin.text ~x ~y
        ~dx:(const (k -. 15.))
        ~dy:(const (15. -. k))
        ~text:(strings (Array.map (Printf.sprintf "%.3f") us))
        ()

let gen_clip =
  let pp ppf ((kind, ps, k), (w, h)) =
    Format.fprintf ppf "%s at %a, %g points, in %g x %g" (clip_kind_name kind)
      Format.(
        pp_print_list ~pp_sep:pp_print_space (fun ppf (u, v) ->
            fprintf ppf "(%g, %g)" u v))
      (Array.to_list ps) k w h
  in
  let at = Gen.float_range (-1.) 5. in
  Gen.with_pp pp
    (Gen.pair
       (Gen.triple (Gen.of_list clip_kinds)
          (Gen.array ~size:(Gen.int_range 1 5) (Gen.pair at at))
          (Gen.float_range 0. 30.))
       (Gen.pair (Gen.float_range 40. 200.) (Gen.float_range 40. 200.)))

(* A mark that draws nothing, to fit both domains alike for every mark. *)
let anchor = reaching 0. [| 0.; 4. |] [| 0.; 4. |]

let cut_law (m, (w, h)) =
  let size = Size.panels w h and mark = clip_mark m in
  let whole = layer [ mark; anchor ] in
  let expected = cut_marks ~size whole [ mark_id ] in
  cover "a mark cut"
    (not (Picture.equal expected (picture (drawn ~size whole))));
  cover "a mark left whole"
    (Picture.equal expected (picture (drawn ~size whole)));
  equal pic expected (picture (drawn ~size (layer [ clip mark; anchor ])))

let pp_layout l = Format.asprintf "%a" Layout.pp l

let fit_law (m, (w, h)) =
  let size = Size.panels w h and mark = clip_mark m in
  let whole = layer [ mark; anchor ] and cut = layer [ clip mark; anchor ] in
  let r = resolve whole and r' = resolve cut in
  List.iter
    (fun name ->
      let s = Scale.linear ~name () in
      equal ~msg:name fscale (Resolved.scale r s) (Resolved.scale r' s))
    [ "x"; "y" ];
  equal string (pp_layout (layout size r)) (pp_layout (layout size r'))

(* Texts on the domain's corners, each half outside the box. *)
let corner_labels ?fill ?fx () =
  Hugin.text ?fill ?fx
    ~x:(at4 "x" [| 0.; 4.; 0.; 4. |])
    ~y:(at4 "y" [| 0.; 4.; 4.; 0. |])
    ~text:(strings [| "south-west"; "north-east"; "north-west"; "south-east" |])
    ()

(* A mark of reach 0 that draws a disc of radius 5 points at each row's point,
   reduced to an image past 20,000 rows. *)
let discs n =
  let disc = Path.circle (P2.v 0. 0.) 5. in
  Mark.v ~name:"discs" ~reduce:Mark.raster
    [
      Mark.bind Role.x (at4 "x" (Array.make n 0.));
      Mark.bind Role.y
        (at4 "y"
           (Array.init n (fun i -> 4. *. Float.of_int i /. Float.of_int n)));
    ]
    (fun r ->
      let xs, ys = Mark.points r in
      Picture.stamp xs ys (Picture.fill Color.red disc))

(* Insets *)

(* The part of the page of [Size.panels 200. 160.] that the panel of an empty
   panel covers, the theme's margin being 5 points. *)
let inset_page ?theme f =
  let whole = Box2.v 0. 0. 1. 1. in
  let img = page_of ?theme (Size.panels 200. 160.) (inset ~at:whole f) in
  Nx.slice [ Nx.R (5, 165); Nx.R (5, 205) ] img

let inset_figures =
  let x = f64 [| 0.; 1.; 2.; 3. |] and y = f64 [| 3.; 1.; 2.; 5. |] in
  let two () = strings [| "a"; "b"; "a"; "b" |] in
  let field =
    Nx.init Nx.float64 [| 9; 9 |] (fun i ->
        Float.of_int ((i.(0) * i.(0)) + (3 * i.(1))))
  in
  [
    ("dots and a legend", dot ~x:(num x) ~y:(num y) ~fill:(two ()) ());
    ( "a legend inside",
      layer
        [
          dot ~x:(num x) ~y:(num y) ~fill:(two ()) ();
          legend ~side:(`Inside `Top_left) "color";
        ] );
    ("facets", dot ~x:(num x) ~y:(num y) ~fx:(two ()) ());
    ("a stepped field and its bar", contour ~fill:(num field) ());
    ("a grid", grid [ [ line ~x:(num x) ~y:(num y) (); image field ] ]);
    ( "dots drawn as one image",
      let v = Nx.linspace Nx.float64 0. 1. 30_000 in
      dot ~x:(num v) ~y:(num v) ~size:(const 9.) () );
  ]

(* A disc of radius 20 points at the middle of a panel's left edge, which it
   passes without a reach. *)
let passing =
  layer
    [
      Mark.v ~name:"disc"
        [ Mark.bind Role.x (const 0.); Mark.bind Role.y (const 0.5) ]
        (fun r ->
          let xs, ys = Mark.points r in
          Picture.stamp xs ys
            (Picture.fill Color.red (Path.circle (P2.v 0. 0.) 20.)));
    ]

(* The facet channel of an inset: none, a constant, or the codes of categories,
   some of them missing. "d" is a category of no other mark. *)
type facets = No_facet | Constant of string | Codes of int option list

let facet_names = [| "a"; "b"; "c"; "d" |]

(* [codes_channel cs] is the categories of the codes [cs], and only those they
   use. *)
let codes_channel cs =
  let used = List.sort_uniq Int.compare (List.filter_map Fun.id cs) in
  let labels = Array.of_list (List.map (Array.get facet_names) used) in
  let code c = Option.get (List.find_index (Int.equal c) used) in
  let codes = List.map (Option.fold ~none:0 ~some:code) cs in
  cat
    ~valid:(bools (Array.of_list (List.map Option.is_some cs)))
    ~labels
    (i64 (Array.of_list (List.map Int64.of_int codes)))

let facet_channel = function
  | No_facet -> None
  | Constant c -> Some (const c)
  | Codes cs -> Some (codes_channel cs)

let pp_facets ppf = function
  | No_facet -> Format.pp_print_string ppf "none"
  | Constant c -> Format.fprintf ppf "constant %s" c
  | Codes cs ->
      let code = Option.fold ~none:"-" ~some:(Array.get facet_names) in
      Format.pp_print_string ppf (String.concat " " (List.map code cs))

let gen_inset_facets =
  let open Gen in
  let pp ppf (around, (fx, fy)) =
    Format.fprintf ppf "%s, fx %a, fy %a"
      (if around then "facets around" else "alone")
      pp_facets fx pp_facets fy
  in
  let facet n =
    frequency
      [
        (2, constant No_facet);
        (2, map (fun c -> Constant c) (of_list (Array.to_list facet_names)));
        ( 4,
          map
            (fun cs -> Codes cs)
            (list ~size:(constant n)
               (frequency
                  [ (4, map Option.some (int_range 0 3)); (1, constant None) ]))
        );
      ]
  in
  with_pp pp
    (let* n = int_range 0 3 in
     pair bool (pair (facet n) (facet n)))

(* Law: an inset lies once in each panel that a mark of its facet channels draws
   in, and in no other. *)
let inset_facets_law (around, (fx, fy)) =
  let drawn_in = ref [] in
  let probe =
    Mark.v ~name:"probe"
      (List.filter_map Fun.id
         [
           Option.map (Mark.bind Role.fx) (facet_channel fx);
           Option.map (Mark.bind Role.fy) (facet_channel fy);
         ])
      (fun r ->
        drawn_in := Coord.point (Mark.projection r) 0.5 0.5 :: !drawn_in;
        Picture.empty)
  in
  let base =
    if around then
      dot ~x:(const 0.5) ~y:(const 0.5)
        ~fx:(strings [| "a"; "b"; "c" |])
        ~fy:(strings [| "a"; "b"; "c" |])
        ()
    else layer []
  in
  let inset =
    inset ?fx:(facet_channel fx) ?fy:(facet_channel fy) ~at:(Box2.v 0. 0. 1. 1.)
      (name "over" (layer []))
  in
  let l =
    layout (Size.panels 40. 30.)
      (resolve (layer [ base; probe; name "inset" inset ]))
  in
  ignore (draw ~density:1. l);
  let insets, panels =
    List.partition
      (fun (p : Layout.panel) ->
        Nx.Ptree.Path.equal p.id (path [ Field "inset"; Field "over" ]))
      (Layout.panels l)
  in
  let mid (p : Layout.panel) = Box2.mid p.box in
  let near a b =
    Float.abs (P2.x a -. P2.x b) < 1e-6 && Float.abs (P2.y a -. P2.y b) < 1e-6
  in
  let count ps (p : Layout.panel) =
    List.length (List.filter (near (mid p)) ps)
  in
  let lies = List.map (count (List.map mid insets)) panels in
  equal (list int) (List.map (count !drawn_in) panels) lies;
  equal int (List.length insets) (List.fold_left ( + ) 0 lies);
  let some k = List.exists (Int.equal k) lies in
  let codes = function Codes cs -> cs | No_facet | Constant _ -> [] in
  let cs = codes fx in
  cover "no channel" (fx = No_facet && fy = No_facet);
  cover "both channels" (fx <> No_facet && fy <> No_facet);
  cover "a panel with it beside one without" (some 0 && some 1);
  cover "no panel" (not (some 1));
  cover "a missing row" (List.mem None cs);
  cover "two rows of one panel"
    (List.compare_lengths cs (List.sort_uniq compare cs) > 0 && codes fy = []);
  cover "a category of its own" (around && List.mem (Some 3) cs)

let insets_group =
  let half = Box2.v 0.5 0. 0.5 1. in
  let filled =
    Mark.v ~name:"filled" [] (fun r ->
        let p = Coord.point (Mark.projection r) in
        Picture.fill Color.blue (Path.rect (Box2.of_pts (p 0. 0.) (p 1. 1.))))
  in
  let left = P2.v 55. 85. and right = P2.v 155. 85. in
  group "inset"
    [
      cases "draws its figure as a page of its part's size does" ~id:fst
        inset_figures (fun (_, f) ->
          within_one ~msg:"pixels"
            (page_of (Size.figure 200. 160.) f)
            (inset_page f));
      test "hides what lies under it with the theme's paper" (fun () ->
          let f = layer [ filled; inset ~at:half (layer []) ] in
          let at theme p =
            levels_at (page_of ~theme (Size.panels 200. 160.) f) p
          in
          equal (array int) (rgba Color.blue) (at Theme.default left);
          equal (array int)
            (rgba (Theme.paper Theme.default))
            (at Theme.default right);
          equal (array int) (rgba Color.blue) (at transparent right));
      test "paints nothing beyond its part" (fun () ->
          let f = layer [ filled; inset ~at:half passing ] in
          let img = page_of (Size.panels 200. 160.) f in
          equal (array int) (rgba Color.red) (levels_at img (P2.v 112. 85.));
          equal (array int) (rgba Color.blue) (levels_at img (P2.v 103. 85.)));
      prop "lies once in each panel where a mark of its facets has a row"
        gen_inset_facets inset_facets_law;
      test "gives its warnings once, however often it is repeated" (fun () ->
          let x = strings [| "a"; "\u{10FFFD}" |] in
          let d =
            drawn ~size:(Size.panels 200. 160.)
              (layer
                 [
                   grid [ [ filled; filled ] ];
                   inset ~at:half (dot ~x ~y:(const 0.5) ());
                 ])
          in
          equal (list id)
            [ path [ Index 1; Index 0; Field "axis"; Field "x" ] ]
            (List.map fst (Drawing.warnings d)));
    ]

let clips_group =
  group "clip"
    [
      prop "a mark under clip paints what its picture cut at the box paints"
        gen_clip cut_law;
      prop "clip changes no scale and no layout" gen_clip fit_law;
      test "a clip that cuts nothing leaves the picture as it was" (fun () ->
          let dots =
            dot ~size:(const 400.)
              ~x:(at4 "x" [| 0.; 4.; 0.; 4.; 2. |])
              ~y:(at4 "y" [| 0.; 4.; 4.; 0.; 2. |])
              ()
          in
          same_picture (layer [ dots ]) (layer [ clip dots ]);
          equal int 0 (clips (drawn (layer [ clip dots ]))));
      test "clip distributes over a layer" (fun () ->
          let a = corner_labels ()
          and b = abline ~slope:(const 1.) ~intercept:(const 0.) () in
          same_picture
            (layer [ clip a; clip b; anchor ])
            (clip (layer [ a; b; anchor ])));
      test "a clip of a clip is the clip" (fun () ->
          let f = layer [ corner_labels (); anchor ] in
          same_picture (clip f) (clip (clip f)));
      test "a layer does not lift a clip" (fun () ->
          let a = corner_labels () and b = corner_labels () in
          let f = layer [ a; b; anchor ] in
          equal pic (cut_marks f [ mark_id ])
            (picture (drawn (layer [ clip a; b; anchor ]))));
      test "a clipped grid cuts each cell's marks at their own panel" (fun () ->
          let cell () = layer [ corner_labels (); anchor ] in
          let a = cell () and b = cell () in
          let cells =
            [ path [ Index 0; Index 0 ]; path [ Index 1; Index 0 ] ]
          in
          let size = Size.panels 80. 60. in
          equal pic
            (cut_marks ~size (grid [ [ a; b ] ]) cells)
            (picture (drawn ~size (clip (grid [ [ a; b ] ]))));
          same_picture ~size
            (grid [ [ clip a; clip b ] ])
            (clip (grid [ [ a; b ] ])));
      test "facets cut each mark at each of its panels" (fun () ->
          let f =
            layer
              [
                corner_labels ~fx:(strings [| "p"; "p"; "q"; "q" |]) (); anchor;
              ]
          in
          equal pic (cut_marks f [ mark_id ]) (picture (drawn (clip f))));
      test "a clip reaches no guide" (fun () ->
          let f =
            layer
              [
                corner_labels ~fill:(strings [| "a"; "b"; "a"; "b" |]) ();
                anchor;
                axis ~grid:true "x";
              ]
            |> title "Corners"
          in
          equal pic (cut_marks f [ mark_id ]) (picture (drawn (clip f))));
      test "a clip reaches no frame" (fun () ->
          let cell () = framed framed_dots in
          let size = Size.panels 80. 60. in
          same_picture ~size (cell ()) (clip (cell ()));
          let cells () = grid [ [ cell (); cell () ] ] in
          same_picture ~size (cells ()) (clip (cells ()));
          equal int 0 (clips (drawn ~size (clip (cells ())))));
      test "a mark whose bounds pass the range of floats is clipped" (fun () ->
          let far =
            Mark.v ~name:"far"
              [ Mark.bind Role.x (at4 "x" [| 0.; 4. |]) ]
              (fun _ ->
                Picture.transform (Affine.scale 2. 2.)
                  (Picture.fill Color.red
                     (Path.rect (Box2.v 0. 0. 1e308 1e308))))
          in
          equal int 1 (clips (drawn (layer [ clip far ]))));
      test "a clip lies inside a raster, which covers at most the box"
        (fun () ->
          let f = layer [ discs 20_001 ]
          and g = layer [ clip (discs 20_001) ] in
          (* At density 1 an image covers whole device pixels, so it may pass
             the box by less than a point. *)
          let pixels = Box2.grow 1. (panel f).box in
          let boxes d = List.map fst (images d) in
          match (boxes (drawn f), boxes (drawn g), tags mark_id (drawn g)) with
          | [ whole ], [ cut ], [ (_, Picture.Image _) ] ->
              equal ~msg:"without clip" bool false (inside pixels whole);
              equal ~msg:"under clip" bool true (inside pixels cut)
          | _ -> failf "one image, tagged");
    ]

let marks_v =
  group "Mark.v"
    [
      cases "a mark's shape broadcasts the shape given" ~id:fst
        [
          ("constants", ([| 2; 3 |], [], [| 2; 3 |]));
          ( "with a channel",
            ( [| 2; 1 |],
              [ Mark.bind Role.x (num (f64 [| 0.; 1.; 2. |])) ],
              [| 2; 3 |] ) );
          ("none given", ([||], [ Mark.bind Role.x (const 0.5) ], [||]));
        ]
        (fun (_, (shape, bindings, expected)) ->
          equal
            (pair (array int) int)
            (expected, numel expected)
            (rows_of ~shape bindings (fun r -> (Mark.shape r, Mark.length r))));
      cases "a mark without rows is drawn in no panel" ~id:fst
        [
          ("unfaceted", [ Mark.bind Role.x (num (f64 [||])) ]);
          ( "faceted along an axis it lacks",
            [
              Mark.bind Role.x (num (f64 [||]));
              Mark.bind Role.fx (strings [| "a" |]);
            ] );
        ]
        (fun (_, bindings) ->
          let m, seen = probe bindings Mark.index in
          ignore (drawn m);
          equal (list (array int)) [] !seen);
      test "a stamp of one instance per row is tagged instance by instance"
        (fun () ->
          let z = f64 [| 1.; 2.; 3. |] in
          match
            tags mark_id (drawn (layer [ dot ~x:(num z) ~y:(num z) () ]))
          with
          | [ (Picture.Rows rows, Picture.Stamp _) ] ->
              equal (array int) [| 0; 1; 2 |] rows
          | l -> failf "%d tags, not one tagged stamp" (List.length l));
      test "a swatch has one row of the legend's shape, index and id" (fun () ->
          let swatches = ref [] in
          let m =
            Mark.v ~name:"probe"
              ~swatch:(fun r ->
                swatches := (Mark.shape r, Mark.index r, Mark.id r) :: !swatches;
                Picture.empty)
              [
                Mark.bind Role.x (num (f64 [| 0.; 1.; 2. |]));
                Mark.bind Role.fill
                  (cat ~labels:[| "a"; "b"; "c" |] (i32 [| 0; 1; 2 |]));
              ]
              (fun _ -> Picture.empty)
          in
          ignore (drawn m);
          let legend = path [ Field "legend"; Field "color"; Field "cat" ] in
          equal
            (list (triple (array int) (array int) id))
            (List.init 3 (fun k -> ([| 3 |], [| k |], legend)))
            (List.rev !swatches));
      cases "a mark without a swatch is keyed by"
        ~id:(fun (name, _, _) -> name)
        (let cats () = strings [| "a"; "b" |] in
         let x = num (f64 [| 1.; 2. |]) and y = num (f64 [| 3.; 5. |]) in
         [
           ( "a dot if it binds a symbol",
             [ Mark.bind Role.symbol (cats ()) ],
             dot ~x ~y ~symbol:(cats ()) () );
           ( "a dot if it binds a size",
             [ Mark.bind Role.size x ],
             dot ~x ~y ~size:x () );
           ( "a box if it binds a fill",
             [
               Mark.bind Role.fill (cats ());
               Mark.bind Role.stroke (const Color.red);
             ],
             rect ~x:(centers x) ~y ~fill:(cats ()) ~stroke:(const Color.red) ()
           );
           ( "a segment if it binds a stroke",
             [ Mark.bind Role.stroke (cats ()) ],
             rule ~x ~stroke:(cats ()) () );
           ( "a segment if it binds a dash",
             [ Mark.bind Role.dash (cats ()) ],
             rule ~x ~dash:(cats ()) () );
           ( "a segment if it binds a width",
             [ Mark.bind Role.width x ],
             rule ~x ~width:x () );
         ])
        (fun (_, bindings, like) ->
          let keys f =
            collect
              (function
                | Picture.Tag { tag = { id; rows = Rows [| _ |] }; picture }
                  when List.mem (Nx.Ptree.Path.Field "legend")
                         (Nx.Ptree.Path.segments id) ->
                    Some picture
                | _ -> None)
              (drawn (coord (Coord.cartesian ~axes:false ()) f))
          in
          let mine = Mark.v ~name:"mine" bindings (fun _ -> Picture.empty) in
          let expected = keys like in
          greater int ~than:1 (List.length expected);
          equal (list picture_t) expected (keys mine));
      cases
        "a swatch's colour bound to other data is the ink at half its opacity, \
         a constant keeps its own"
        ~id:(fun (n, _, _) -> n)
        [
          ( "data the legend does not show",
            Some (strings [| "a"; "b"; "a"; "b" |]),
            Some [| neutral |] );
          ("a constant", Some (const Color.red), Some [| Color.red |]);
          ("no binding", None, None);
        ]
        (fun (_, fill, expected) ->
          let fills = swatch_fills fill in
          greater int ~than:0 (List.length fills);
          equal
            (list (option (array color)))
            (List.map (fun _ -> expected) fills)
            fills);
    ]

(* Stages *)

let pair_figure b =
  grid [ [ dot ~x:(num (f64 [| 1.; 2. |])) ~y:(num (f64 [| 1.; 2. |])) (); b ] ]

let reuse =
  let size = Size.panels 80. 60. in
  let third = line ~y:(num (f64 [| 0.; 5.; 2. |])) () in
  let with_inset ?(at = Box2.v 0. 0. 1. 1.) f g = layer [ f; inset ~at g ] in
  let fresh ?theme ?(density = 1.) f =
    draw ~density (layout ?theme size (resolve f))
  in
  let again ?(theme = Theme.default) ?(density = 1.) ~prev f =
    draw ~prev ~density (layout ~theme size (resolve f))
  in
  [
    ( "with nothing changed",
      fun () ->
        let f = pair_figure (other ()) in
        (again ~prev:(fresh f) f, fresh f) );
    ( "after a tensor changes",
      fun () ->
        let prev = fresh (pair_figure (other ())) in
        let f = pair_figure (line ~y:(num (f64 [| 0.; 5.; 2. |])) ()) in
        (again ~prev f, fresh f) );
    ( "after the theme changes",
      fun () ->
        let f = pair_figure (other ()) in
        let theme = Theme.v ~accent:Color.red () in
        (again ~theme ~prev:(fresh f) f, fresh ~theme f) );
    ( "after the density changes",
      fun () ->
        let f = pair_figure (image (Nx.ones Nx.float32 [| 4; 4 |])) in
        (again ~density:2. ~prev:(fresh f) f, fresh ~density:2. f) );
    ( "after a cell is named",
      fun () ->
        let prev = fresh (pair_figure (other ())) in
        let f = pair_figure (name "val" (other ())) in
        (again ~prev f, fresh f) );
    ( "after a layer child is named",
      fun () ->
        let a = dot ~x:(const 0.5) ~y:(const 0.5) () in
        let prev = fresh (layer [ a; other () ]) in
        let f = layer [ a; name "fit" (other ()) ] in
        (again ~prev f, fresh f) );
    ( "after an inset changes",
      fun () ->
        let prev = fresh (with_inset (other ()) (other ())) in
        let f = with_inset (other ()) third in
        (again ~prev f, fresh f) );
    ( "after the panel around an inset changes",
      fun () ->
        let prev = fresh (with_inset (other ()) (other ())) in
        let f = with_inset third (other ()) in
        (again ~prev f, fresh f) );
    ( "after an inset moves",
      fun () ->
        let prev = fresh (with_inset (other ()) (other ())) in
        let f = with_inset ~at:(Box2.v 0. 0. 1. 0.8) (other ()) (other ()) in
        (again ~prev f, fresh f) );
    ( "after an inset is added",
      fun () ->
        let f = with_inset (other ()) (other ()) in
        (again ~prev:(fresh (other ())) f, fresh f) );
    ( "after an inset is removed",
      fun () ->
        let prev = fresh (with_inset (other ()) (other ())) in
        (again ~prev (other ()), fresh (other ())) );
  ]

let unread = View.(set (number "unread" ~init:0.) 1. empty)

let drawings =
  group "Drawing"
    [
      test "the page is the layout's size" (fun () ->
          let l = layout (Size.panels 80. 50.) (resolve (other ())) in
          let r = Drawing.renderable (draw ~density:1. l) in
          equal
            (pair float_exact float_exact)
            (Layout.size l)
            (Renderable.w r, Renderable.h r));
      test "a drawing with images drawn again is equal to the first" (fun () ->
          let l =
            layout (Size.panels 40. 40.)
              (resolve (image (Nx.ones Nx.uint8 [| 3; 3; 3 |])))
          in
          equal drawing (draw ~density:1. l) (draw ~density:1. l));
      test "drawings of other data differ" (fun () ->
          not_equal drawing
            (drawn (other ()))
            (drawn (line ~y:(num (f64 [| 1.; 2. |])) ())));
      test "the warnings of resolving are the drawing's" (fun () ->
          let r = resolve ~view:unread (other ()) in
          let d = draw ~density:1. (layout (Size.panels 100. 100.) r) in
          greater int ~than:0 (List.length (Resolved.warnings r));
          equal
            (list (pair id string))
            (Resolved.warnings r) (Drawing.warnings d));
    ]

let draws =
  group "draw"
    [
      cases "draw raises on a density not finite and positive"
        ~id:Float.to_string [ 0.; -1.; nan; Float.infinity ] (fun density ->
          raises_match Exn.invalid_arg (fun () ->
              draw ~density (layout (Size.panels 10. 10.) (resolve (other ())))));
      cases "draw ~prev is the drawing drawn afresh" ~id:fst reuse
        (fun (_, f) ->
          let reused, fresh = f () in
          equal drawing fresh reused);
    ]

(* Output *)

let read_file p = In_channel.with_open_bin p In_channel.input_all

(* [chunk name data] is the bytes after the PNG chunk type [name] in [data]. *)
let chunk name data =
  match String.split_first ~sep:name data with
  | Some (_, bytes) -> bytes
  | None -> failf "no %s chunk" name

let u32 s i = Int32.to_int (String.get_int32_be s i)

let saves =
  group "save"
    [
      test "another extension raises before the file is created" (fun () ->
          let file = Filename.concat (temp_dir ()) "f.jpg" in
          raises_match Exn.invalid_arg (fun () -> save file (other ()));
          satisfies ~claim:"absent" string
            (fun f -> not (Sys.file_exists f))
            file);
      cases "save writes the format its extension names, ignoring case" ~id:fst
        [ ("f.png", "\x89PNG"); ("f.SVG", "<svg"); ("f.pdf", "%PDF") ]
        (fun (name, magic) ->
          let file = Filename.concat (temp_dir ()) name in
          save file (other ());
          let data = read_file file in
          contains ~sub:magic
            (String.sub data 0 (Int.min 200 (String.length data))));
      test "a PNG is 720 by 480 pixels by default" (fun () ->
          let file = Filename.concat (temp_dir ()) "f.png" in
          save file (other ());
          let s =
            Nx.shape
              (Nx_io_unix.load file Nx_io.Image.decode
              |> Result.error_to_failure)
          in
          equal (pair int int) (720, 480) (s.(1), s.(0)));
      test "a PNG records its density in pixels per metre" (fun () ->
          (* 3 pixels a point are 3 × 72 / 0.0254 = 8503.9 a metre, unit 1. *)
          let file = Filename.concat (temp_dir ()) "f.png" in
          save ~density:3. file (other ());
          let p = chunk "pHYs" (read_file file) in
          equal (triple int int int) (8504, 8504, 1)
            (u32 p 0, u32 p 4, Char.code p.[8]));
      test "a file that cannot be written raises Sys_error" (fun () ->
          let file =
            Filename.concat (Filename.concat (temp_dir ()) "absent") "f.svg"
          in
          raises_match Exn.sys_error (fun () -> save file (other ())));
      test "a save whose rename is refused leaves the path and nothing beside"
        (fun () ->
          (* A rename over a directory that holds a file is refused on every
             system. *)
          let dir = temp_dir () in
          let file = Filename.concat dir "f.svg" in
          Sys.mkdir file 0o755;
          Out_channel.with_open_bin (Filename.concat file "inner") ignore;
          raises_match Exn.sys_error (fun () -> save file (other ()));
          equal ~msg:"the path" (array string) [| "inner" |] (Sys.readdir file);
          equal ~msg:"beside it" (array string) [| "f.svg" |] (Sys.readdir dir));
      test "a PNG records the sRGB colour space" (fun () ->
          let file = Filename.concat (temp_dir ()) "f.png" in
          save file (other ());
          contains ~sub:"sRGB" (read_file file));
      test "save gives the drawing's warnings, in order, before writing"
        (fun () ->
          let file = Filename.concat (temp_dir ()) "f.svg" in
          let f =
            layer
              [
                dot
                  ~x:(num (f64 [| 1. |]))
                  ~y:(num (f64 [| 1. |]))
                  ~fill:(cat ~labels:[| "a" |] (i32 [| 3 |]))
                  ();
                other ();
              ]
          in
          let seen = ref [] in
          save ~view:unread
            ~warn:(fun w ->
              satisfies ~claim:"not written yet" string
                (fun f -> not (Sys.file_exists f))
                file;
              seen := w :: !seen)
            file f;
          let expected =
            Drawing.warnings
              (draw ~density:2.
                 (layout (Size.figure 360. 240.) (resolve ~view:unread f)))
          in
          greater int ~than:1 (List.length expected);
          equal (list (pair id string)) expected (List.rev !seen));
    ]

(* Capture the display with one of Format's two tag handlers enabled. *)
let tags_of ?(print = false) pp f =
  let ppf = Format.formatter_of_buffer (Buffer.create 1024) in
  let tags = ref [] in
  let record = function Format.String_tag s -> tags := s :: !tags | _ -> () in
  Format.pp_set_print_tags ppf print;
  Format.pp_set_mark_tags ppf (not print);
  Format.pp_set_formatter_stag_functions ppf
    {
      print_open_stag = record;
      print_close_stag = ignore;
      mark_open_stag =
        (fun t ->
          record t;
          "");
      mark_close_stag = (fun _ -> "");
    };
  Format.fprintf ppf "%a@?" pp f;
  List.rev !tags

(* The size pp_with states. *)
let page_size = Size.figure 372. 248.

(* [rendered theme size f] is [f] drawn at [size] in [theme] as pp_with draws
   it. *)
let rendered theme size f =
  Drawing.renderable (draw ~density:2. (layout ~theme size (resolve f)))

(* The document pp_with states: [f] at [size] in the default theme, with the
   dark theme as its dark scheme, each on its own paper. *)
let schemes size f =
  Svg.render ~dark:(rendered Theme.dark size f) (rendered Theme.default size f)

(* A mark that reads its theme: a line drawn only under the default ink. *)
let by_ink ?(dark = fun () -> Picture.empty) () =
  let x = f64 [| 1.; 2.; 3. |] in
  Mark.v ~name:"by_ink"
    [ Mark.bind Role.x (num x); Mark.bind Role.y (num x) ]
    (fun rows ->
      let th = Mark.theme rows in
      if not (Color.equal (Theme.ink th) (Theme.ink Theme.default)) then dark ()
      else
        let xs, ys = Mark.points rows in
        Picture.stroke (Stroke.v 2.) (Theme.ink th) (Path.polyline xs ys))

(* Figures and the summaries pp's contract gives them. *)
let summaries =
  let dots () =
    dot ~x:(num (f64 [| 1.; 2. |])) ~y:(num (f64 [| 1.; 2. |])) ()
  in
  let rects () = rect ~y:(num (f64 [| 1.; 2. |])) () in
  let warned () =
    dot
      ~x:(num (f64 [| 1.; 2. |]))
      ~y:(num (f64 [| 1.; 2. |]))
      ~fill:(cat ~labels:[| "a" |] (i32 [| 0; 3 |]))
      ()
  in
  [
    ("a title", "Loss", fun () -> title "Loss" (other ()));
    ( "the outermost of nested titles",
      "Outer",
      fun () -> title "Outer" (title "Inner" (other ())) );
    ( "a newline as a space",
      "Two lines",
      fun () -> title "Two\nlines" (other ()) );
    ( "CR LF as one space",
      "Two lines",
      fun () -> title "Two\r\nlines" (other ()) );
    ( "a line separator as a space",
      "Two lines",
      fun () -> title "Two\u{2028}lines" (other ()) );
    ( "a title a layer lifts from a later child",
      "Second",
      fun () -> layer [ other (); title "Second" (dots ()) ] );
    ( "the outer of the titles a layer lifts",
      "Top",
      fun () ->
        layer [ title "Top" (title "Under" (other ())); title "Top" (dots ()) ]
    );
    ( "a title under a name and a coord",
      "Named",
      fun () -> name "p" (coord (Coord.cartesian ()) (title "Named" (other ())))
    );
    ("an untitled mark", "Figure of line marks", other);
    ( "a blank title as none",
      "Figure of line marks",
      fun () -> title " " (other ()) );
    ( "panel titles in a grid as none",
      "Figure of line and dot marks",
      fun () -> grid [ [ title "a" (other ()); title "b" (dots ()) ] ] );
    ( "kinds in the order they first appear",
      "Figure of line, dot and rect marks",
      fun () -> layer [ other (); dots (); other (); rects () ] );
    ( "a bound title at its key's initial value",
      "k = 2",
      fun () ->
        bind (View.number "k" ~init:2.) (fun k ->
            title (Printf.sprintf "k = %g" k) (other ())) );
    ( "the marks a bind draws",
      "Figure of dot marks",
      fun () -> bind (View.number "k" ~init:0.) (fun _ -> dots ()) );
    ("an empty layer", "Figure", fun () -> layer []);
    ( "a title with a warning",
      "Loss (1 warning)",
      fun () -> title "Loss" (warned ()) );
    ("marks with a warning", "Figure of dot marks (1 warning)", warned);
  ]

let pps =
  group "pp"
    [
      cases "pp prints a summary that names the figure where tags are not shown"
        ~id:(fun (what, _, _) -> what)
        summaries
        (fun (_, expected, f) ->
          equal string expected (Format.asprintf "%a" pp (f ())));
      cases "pp_summary prints that summary where tags are shown"
        ~id:(fun (what, _, _) -> what)
        summaries
        (fun (_, expected, f) ->
          (* Format's default functions print a marked tag as [<tag>]. *)
          let b = Buffer.create 64 in
          let ppf = Format.formatter_of_buffer b in
          Format.pp_set_mark_tags ppf true;
          Format.fprintf ppf "%a@?" pp_summary (f ());
          equal string expected (Buffer.contents b));
      test "a plain summary draws only the default theme" (fun () ->
          let f = by_ink ~dark:(fun () -> invalid_arg "dark ink") () in
          equal string "Figure of by_ink marks" (Format.asprintf "%a" pp f);
          raises_match (Exn.invalid_arg ~sub:"dark ink") (fun () ->
              tags_of pp f));
      test "pp is pp_with ()" (fun () ->
          equal (list text)
            (tags_of pp (other ()))
            (tags_of (pp_with ()) (other ())));
      cases "pp_with opens a display tag of the figure in both schemes"
        ~id:(fun (n, _, _) -> n)
        [
          ("by default", (fun f -> tags_of (pp_with ()) f), ("", page_size));
          ("printing tags", (fun f -> tags_of ~print:true pp f), ("", page_size));
          ( "with an id",
            (fun f -> tags_of (pp_with ~id:"loss" ()) f),
            ("loss", page_size) );
          ( "at a size",
            (fun f -> tags_of (pp_with ~size:(Size.panels 50. 40.) ()) f),
            ("", Size.panels 50. 40.) );
        ]
        (fun (_, printed, (id, size)) ->
          let f = other () in
          equal (list text)
            [ "quill.display\nimage/svg+xml\n" ^ id ^ "\n" ^ schemes size f ]
            (printed f));
      test
        "pp_with displays the default theme alone for a figure whose schemes \
         differ in more than colours" (fun () ->
          let f = by_ink () in
          equal (list text)
            [
              "quill.display\nimage/svg+xml\n\n"
              ^ Svg.render (rendered Theme.default page_size f);
            ]
            (tags_of (pp_with ()) f));
      test "pp_with refuses a display id holding a newline" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"newline") (fun () ->
              Format.asprintf "%a" (pp_with ~id:"a\nb" ()) (other ())));
      test "pp's figure is as wide as a prose column of 496 px" (fun () ->
          let svg = List.hd (tags_of pp (other ())) in
          (* 496 px at 0.75 point a pixel. *)
          contains ~sub:"width=\"372pt\"" svg);
      cases "every benchmark figure displays in both schemes"
        ~id:(fun (n, _, _, _) -> n)
        Hugin_test_figures.Figures.goldens
        (fun (_, f, _, _) ->
          match tags_of pp (f ()) with
          | [ s ] -> contains ~sub:"prefers-color-scheme:dark" s
          | l -> failf "%d tags" (List.length l));
    ]

(* Goldens *)

(* Each benchmark figure's PNG, written by gen/gen.exe, is a baseline within one
   colour level: arm64 fuses multiply-adds that x86-64 rounds twice, and libm's
   last bits differ, so rasters differ by a level between systems. Its SVG is an
   [expect_file] baseline, the same bytes everywhere, except for the dense
   figure's, which embeds a raster. *)
let goldens =
  let open Hugin_test_figures in
  let png (name, _, _, _) r =
    within_one ~msg:name
      (Nx_io_unix.load
         (Filename.concat "golden" (name ^ ".png"))
         Nx_io.Image.decode
      |> Result.error_to_failure)
      (Raster.render ~density:Figures.density r)
  in
  group "goldens"
    [
      cases "a benchmark figure draws its baselines"
        ~id:(fun (n, _, _, _) -> n)
        Figures.goldens
        (fun ((name, _, _, _) as g) ->
          let r = Drawing.renderable (Figures.drawing g) in
          expect_file
            ~file:(Printf.sprintf "packages/hugin/test/golden/%s.svg" name)
            (Svg.render r);
          png g r);
      test "the dense figure draws its PNG baseline" (fun () ->
          png Figures.dense (Drawing.renderable (Figures.drawing Figures.dense)));
    ]

let () =
  exit
    (run "Draw"
       ([ missing_values; roles ] @ channels
       @ [
           dots;
           lines;
           areas;
           rects;
           frames;
           unlabelled;
           rules;
           ablines;
           texts_marks;
           images_marks;
           isolines;
           contours;
           edges_cells;
           scales;
           guides;
           facets;
           axes;
           legends_figures;
           themes;
           binds;
           mark_rows;
           gets;
           ranges;
           mark_scales;
           mark_ticks;
           positions;
           mark_extents;
           projects;
           mark_series;
           warns;
           gathering;
           m4s;
           cells_group;
           rasters;
           group "Mark.broadcast"
             [
               prop "the shape of a mark drawn is Mark.broadcast's" gen_channel
                 broadcast_law;
             ];
           rooms_group;
           clips_group;
           insets_group;
           marks_v;
           drawings;
           draws;
           saves;
           pps;
           goldens;
         ]))
