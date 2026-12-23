(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The built-in marks name nothing of the library but [Api], the public names
   they use, so that a user can write each of them. *)

open Api
module Field2 = Hugin_gg_kit.Field2
module Pgon2 = Hugin_gg_kit.Pgon2

let err fn fmt =
  Format.kasprintf (fun s -> invalid_arg ("Hugin." ^ fn ^ ": " ^ s)) fmt

let pp_shape ppf s =
  Format.fprintf ppf "[%a]"
    (Format.pp_print_seq
       ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
       Format.pp_print_int)
    (Array.to_seq s)

let on = Mark.bind
let opt role = Option.map (on role)

(* Parameters, made once so that a mark rebuilt binds the same roles. *)

let curve_param = Role.param ~name:"curve" ~equal:Curve.equal
let halign_param = Role.param ~name:"halign" ~equal:( = )
let valign_param = Role.param ~name:"valign" ~equal:( = )

let same_tensor (Nx.P a) (Nx.P b) =
  match Nx.Dtype.equal_witness (Nx.dtype a) (Nx.dtype b) with
  | Some Type.Equal -> a == b
  | None -> false

let pixels_param = Role.param ~name:"pixels" ~equal:same_tensor

(* Values, read per row and through no scale. *)

let angle_role = Role.value ~name:"angle"
let dx_role = Role.value ~name:"dx"
let dy_role = Role.value ~name:"dy"

(* Derived lengths, in em *)

let line_em = 0.15
let outline_em = 0.08
let dot_em = 0.6 (* The diameter of a dot's circle. *)
let em rows k = k *. Theme.size (Mark.theme rows)
let dot_area rows = Float.pi *. Float.pow (em rows dot_em /. 2.) 2.

(* Reading rows *)

let first_value rows role =
  match Mark.get rows role with
  | Some vs when Array.length vs > 0 -> Some vs.(0)
  | _ -> None

let or_const rows role v =
  match Mark.get rows role with
  | Some vs -> vs
  | None -> Array.make (Mark.length rows) v

(* [fade o c] is [c] at the opacity [o]. *)
let fade o c = Color.with_alpha (Color.alpha c *. o) c

(* [faded rows cs] is [cs] at each row's opacity. *)
let faded rows cs =
  match Mark.get rows Role.opacity with
  | None -> cs
  | Some os -> Array.mapi (fun i c -> fade os.(i) c) cs

let finite = Float.is_finite

(* [fills rows ~default] is each row's fill, if the mark paints one: its [fill],
   or [default] unless [stroke] alone is bound. *)
let fills rows ~default =
  match (Mark.get rows Role.fill, Mark.get rows Role.stroke) with
  | Some fs, _ -> Some (faded rows fs)
  | None, Some _ -> None
  | None, None -> Some (faded rows (Array.make (Mark.length rows) default))

let strokes rows = Option.map (faded rows) (Mark.get rows Role.stroke)

(* [pen ~cap width dash] strokes at [width] with [dash], whose lengths are in
   multiples of the width. *)
let pen ?cap width dash =
  let scaled l = l *. width in
  let dash = if width > 0. then List.map scaled (Dash.lengths dash) else [] in
  Stroke.v ?cap ~dash width

(* [box (x0, x1) (y0, y1) i] is the rectangle of row [i]'s extents, in
   normalised positions. *)
let box (x0, x1) (y0, y1) i =
  Box2.of_pts (P2.v x0.(i) y0.(i)) (P2.v x1.(i) y1.(i))

(* [domain rows] is the box of normalised positions at which [Mark.project] cuts
   the geometry of [rows]: along an axis on which the mark positions on a scale,
   the image of that scale's domain, and the unit square along another. *)
let domain rows =
  let along r r2 =
    match (Mark.range rows r, Mark.range rows r2) with
    | Some f, _ | None, Some f -> (f 0., f 1.)
    | None, None -> (0., 1.)
  in
  let x0, x1 = along Role.x Role.x2 and y0, y1 = along Role.y Role.y2 in
  Box2.of_pts (P2.v x0 y0) (P2.v x1 y1)

(* [no_area_within d b] is whether the rectangle [b] has an area and meets the
   domain [d] in none. Its outline would then lie on the domain's edge or
   outside: a bin from 3 to 4 on a domain to 3 would stroke the edge at 3, ink
   for data outside the domain. A rectangle of zero width or height on the edge
   has no area, and is a datum there. *)
let no_area_within d b =
  let across lo hi lo' hi' = Float.min hi' hi -. Float.max lo' lo in
  Box2.w b > 0.
  && Box2.h b > 0.
  && (across (Box2.minx b) (Box2.maxx b) (Box2.minx d) (Box2.maxx d) <= 0.
     || across (Box2.miny b) (Box2.maxy b) (Box2.miny d) (Box2.maxy d) <= 0.)

(* [cut_outline d b] is [None] if the rectangle [b] lies within the domain [d],
   whose closed path then outlines it, and otherwise [Some p], [p] its outline
   open from a corner outside the domain. Cut by [Mark.project], [p] keeps the
   sides within the domain, joined at the corners there, and runs none along the
   domain's edges, where a closed path would: a bar from 0 to 9 on a domain to 6
   is open at its top, where a closed outline would end it at 6. *)
let cut_outline d b =
  let x0 = Box2.minx b and y0 = Box2.miny b in
  let x1 = Box2.maxx b and y1 = Box2.maxy b in
  let within_x v = Box2.minx d <= v && v <= Box2.maxx d in
  let within_y v = Box2.miny d <= v && v <= Box2.maxy d in
  if within_x x0 && within_x x1 && within_y y0 && within_y y1 then None
  else
    let xs = [| x0; x1; x1; x0 |] and ys = [| y0; y0; y1; y1 |] in
    let rec outside k =
      if k = 3 || not (within_x xs.(k) && within_y ys.(k)) then k
      else outside (k + 1)
    in
    let s = outside 0 in
    let corners =
      List.init 5 (fun k -> (xs.((s + k) mod 4), ys.((s + k) mod 4)))
    in
    (* A side of zero length is left out: cut to a point on the domain's edge,
       it would be a subpath of no length, which a round cap draws as a dot. *)
    let rec sides = function
      | a :: (b :: _ as rest) -> if a = b then sides rest else a :: sides rest
      | l -> l
    in
    let xs, ys = List.split (sides corners) in
    Some (Path.polyline (Array.of_list xs) (Array.of_list ys))

(* A bar's band position stands apart from its neighbours. *)
let bar_padding = 0.2 (* The fraction of a step between bars. *)
let bar_band = Scale.band ~padding:bar_padding ()

(* [length ~band ~stack role ch] binds [ch], a position without its other end,
   to [role]. Quantities are a length, which implies [zero] on their scale, and
   categories a band, which implies [band] if given. [stack] goes to every
   binding, so that [Mark.bind] refuses it on what is not a quantity. *)
let length : type d r.
    ?band:string Scale.t ->
    ?stack:Stack.offset ->
    (d, r) Role.t ->
    (d, r) channel ->
    Mark.binding =
 fun ?band ?stack role ch ->
  match kind ch with
  | Some Scale.Quantitative ->
      on ~imply:(Scale.linear ~zero:true ()) ?stack role ch
  | Some Scale.Categorical -> on ?imply:band ?stack role ch
  | Some Scale.Temporal | None -> on ?stack role ch

let position ?band ?stack role ~alone = function
  | None -> None
  | Some ch -> Some (if alone then length ?band ?stack role ch else on role ch)

(* [quantitative ch] is [true] iff [ch] holds quantities. *)
let quantitative : type d r. (d, r) channel option -> bool = function
  | None -> false
  | Some ch -> (
      match kind ch with
      | Some Scale.Quantitative -> true
      | Some (Scale.Categorical | Scale.Temporal) | None -> false)

(* [categorical ch] is [true] iff [ch] holds categories. *)
let categorical : type d r. (d, r) channel option -> bool = function
  | None -> false
  | Some ch -> (
      match kind ch with
      | Some Scale.Categorical -> true
      | Some (Scale.Quantitative | Scale.Temporal) | None -> false)

(* [continuous ch] is [true] iff [ch] holds data read by a continuous scale. *)
let continuous : type d r. (d, r) channel option -> bool = function
  | None -> false
  | Some ch -> (
      match kind ch with
      | Some (Scale.Quantitative | Scale.Temporal) -> true
      | Some Scale.Categorical | None -> false)

(* [given_by_edges ch] is [true] iff [ch] is a position given by edges, which
   binds its other end. *)
let given_by_edges = function
  | Some ch -> Option.is_some (edges_axis ch)
  | None -> false

let facets fx fy = [ opt Role.fx fx; opt Role.fy fy ]

let make name ?reduce ?coord ?shape ?swatch ?reach l draw =
  Mark.v ~name ?reduce ?coord ?shape ?swatch ?reach (List.filter_map Fun.id l)
    draw

(* Reaches *)

(* A symbol's outline is measured flattened within this many em, which its reach
   adds so as never to fall short. *)
let reach_tolerance_em = 0.001

(* [far rows path] is at least the greatest distance from the origin of a point
   of [path], and at most the tolerance more: the chords' ends lie on the
   outline, and the outline within the tolerance of its chords. *)
let far rows path =
  let tolerance = em rows reach_tolerance_em in
  let at m x y = Float.max m (Float.hypot x y) in
  Path.flatten ~tolerance Affine.id ~move:at ~line:at ~close:Fun.id 0. path
  +. tolerance

(* [half_width rows] is half the width of the first row's line. *)
let half_width rows =
  Option.value (first_value rows Role.width) ~default:(em rows line_em) /. 2.

(* [half_outline rows] is half the width of the outline of the first row, [0.]
   if it is not stroked. *)
let half_outline rows =
  if Option.is_some (Mark.get rows Role.stroke) then em rows outline_em /. 2.
  else 0.

(* Dots *)

(* [turn a p] is [p] turned by the angle [a] of the page about the origin. *)
let turn a p = if a = 0. then p else Path.transform (Affine.rotate a) p

(* [runs same n] is the runs of consecutive indices below [n] that [same]
   relates to the first of their run, as [(start, stop)] pairs, [stop]
   excluded. *)
let runs same n =
  let rec go acc start i =
    if i >= n then List.rev (if start < n then (start, n) :: acc else acc)
    else if same start i then go acc start (i + 1)
    else go ((start, i) :: acc) i (i + 1)
  in
  go [] 0 0

(* [single rows] is the angle of every row if they share one. *)
let single rows =
  match Mark.get rows angle_role with
  | None -> Some 0.
  | Some [||] -> Some 0.
  | Some a when Array.for_all (Float.equal a.(0)) a -> Some a.(0)
  | Some _ -> None

let draw_dot rows =
  let th = Mark.theme rows in
  let xs, ys = Mark.points rows in
  let fills = fills rows ~default:(Theme.accent th)
  and strokes = strokes rows in
  let paint = match fills with Some _ -> `Fill | None -> `Stroke in
  let areas = Mark.get rows Role.size in
  let varied =
    match areas with
    | Some a -> Array.exists (fun v -> not (Float.equal v a.(0))) a
    | None -> false
  in
  (* The area of every row if they share one. *)
  let area =
    match areas with
    | Some a when Array.length a > 0 -> a.(0)
    | Some _ | None -> dot_area rows
  in
  let pen = Stroke.v (em rows outline_em) in
  (* [glyph f s path] fills [path] with [f] and outlines it with [s], each where
     the mark paints it. *)
  let glyph f s path =
    Picture.group
      [
        (match fills with
        | Some _ -> Picture.fill f path
        | None -> Picture.empty);
        (match strokes with
        | Some _ -> Picture.stroke pen s path
        | None -> Picture.empty);
      ]
  in
  let symbols = Mark.get rows Role.symbol in
  let symbol i = match symbols with Some a -> a.(i) | None -> Symbol.circle in
  let index = Mark.index rows and id = Mark.id rows in
  let tag ks p = Picture.tag { Picture.id; rows = Picture.Rows ks } p in
  match single rows with
  | Some a when not (Float.is_finite a) -> Picture.empty
  | Some a ->
      (* Dots of one size stamp a glyph of that size, so that the stamp's
         instances are copies of it, which renderers draw fastest; dots of
         several sizes scale a glyph of unit area. *)
      let area, scales =
        match areas with
        | Some areas when varied -> (1., Some (Array.map Float.sqrt areas))
        | Some _ | None -> (area, None)
      in
      let shape s =
        glyph Color.black Color.black (turn a (Symbol.path paint area s))
      in
      let stamp ?fills ?strokes ?scales xs ys s =
        Picture.stamp ?fills ?strokes ?scales xs ys (shape s)
      in
      if Option.is_none symbols then
        stamp ?fills ?strokes ?scales xs ys Symbol.circle
      else
        (* A stamp per run of rows of one symbol, so that rows are painted in
           their order, each tagged with its rows. *)
        let run (start, stop) =
          let sub a = Array.sub a start (stop - start) in
          tag (sub index)
            (stamp ?fills:(Option.map sub fills)
               ?strokes:(Option.map sub strokes) ?scales:(Option.map sub scales)
               (sub xs) (sub ys) (symbol start))
        in
        let same i j = Symbol.equal (symbol i) (symbol j) in
        Picture.group (List.map run (runs same (Mark.length rows)))
  | None ->
      (* Rows turned by several angles: a picture per row, turned about its
         point and tagged with its row. *)
      let angles = Option.get (Mark.get rows angle_role) in
      (* Outlines of the rows' one area, made once per symbol. *)
      let made = ref [] in
      let outline s =
        match List.find_opt (fun (s', _) -> Symbol.equal s s') !made with
        | Some (_, p) -> p
        | None ->
            let p = Symbol.path paint area s in
            made := (s, p) :: !made;
            p
      in
      let path i =
        match areas with
        | Some a when varied -> Symbol.path paint a.(i) (symbol i)
        | Some _ | None -> outline (symbol i)
      in
      let colour cs i =
        match cs with Some cs -> cs.(i) | None -> Color.black
      in
      let row i =
        let a = angles.(i) in
        if not (finite xs.(i) && finite ys.(i) && finite a) then Picture.empty
        else
          let m = Affine.(translate xs.(i) ys.(i) * rotate a) in
          tag
            [| index.(i) |]
            (Picture.transform m
               (glyph (colour fills i) (colour strokes i) (path i)))
      in
      Picture.group (List.init (Mark.length rows) row)

(* A dot's ink reaches as far from its point as its symbol's outline at its
   area, turned any way, and half the outline's width past it. *)
let reach_dot rows =
  let fills = fills rows ~default:(Theme.accent (Mark.theme rows)) in
  let paint = match fills with Some _ -> `Fill | None -> `Stroke in
  let area = Option.value (first_value rows Role.size) ~default:(dot_area rows)
  and symbol =
    Option.value (first_value rows Role.symbol) ~default:Symbol.circle
  in
  far rows (Symbol.path paint area symbol) +. half_outline rows

let dot ?fill ?stroke ?opacity ?size ?symbol ?angle ?fx ?fy ~x ~y () =
  make "dot" ~reduce:Mark.raster ~swatch:draw_dot ~reach:(Mark.past reach_dot)
    ([
       Some (on Role.x x);
       Some (on Role.y y);
       opt Role.fill fill;
       opt Role.stroke stroke;
       opt Role.opacity opacity;
       opt Role.size size;
       opt Role.symbol symbol;
       opt angle_role angle;
     ]
    @ facets fx fy)
    draw_dot

(* Lines *)

(* [style ~instead runs (name, role) ~default equal] is the value of [role] of
   the first row of the series of runs [runs], with a warning naming [name], and
   the mark to use [instead], if it varies along the series. *)
let style ?(instead = "") runs (name, role) ~default equal =
  match List.filter_map (fun run -> Mark.get run role) runs with
  | [] -> default
  | vs :: _ as all ->
      let first = vs.(0) in
      if List.exists (Array.exists (fun v -> not (equal v first))) all then
        Mark.warn (List.hd runs)
          (Printf.sprintf
             "the %s varies along a series, which takes that of its first row%s"
             name instead);
      first

(* [broken vs] is the arrays [vs] end to end, one of each run of a series, with
   a [nan] between two, where a curve through them breaks. *)
let broken vs =
  match vs with
  | [] -> [||]
  | v :: rest ->
      Array.concat (v :: List.concat_map (fun v -> [ [| nan |]; v ]) rest)

(* [closed p] is [p] with every subpath closed. *)
let closed path =
  let close (p, open_) = if open_ then Path.close p else p in
  close
    (Path.fold
       ~move:(fun acc x y -> (Path.move_to (P2.v x y) (close acc), false))
       ~line:(fun (p, _) x y -> (Path.line_to (P2.v x y) p, true))
       ~cubic:(fun (p, _) a b c d x y ->
         (Path.cubic_to (P2.v a b) (P2.v c d) (P2.v x y) p, true))
       ~close:(fun (p, _) -> (Path.close p, false))
       (Path.empty, false) path)

(* [dots runs r] is a circle of radius [r] about the point of each of [runs]
   that has one row, through which no curve goes. *)
let dots runs r =
  let dot path run =
    match Mark.points run with
    | [| x |], [| y |] when finite x ->
        Path.append (Path.circle (P2.v x y) r) path
    | _ -> path
  in
  List.fold_left dot Path.empty runs

(* [draw_series ~points runs path] paints the series of runs [runs] along
   [path], given in normalised positions. A fill fills the region [path] closes
   within the domain, and a stroke strokes [path] within it, and with [points]
   the runs of one row. *)
let draw_series ~points runs path =
  let rows = List.hd runs in
  let th = Mark.theme rows in
  let instead =
    match Mark.get rows Role.fill with
    | Some _ -> ""
    | None -> ": rule ~x ~y ~x2 ~y2 draws a segment a row, each in its own"
  in
  let style runs = style ~instead runs in
  let o = style runs ("opacity", Role.opacity) ~default:1. Float.equal in
  let width =
    style runs ("width", Role.width) ~default:(em rows line_em) Float.equal
  in
  let dash = style runs ("dash", Role.dash) ~default:Dash.solid Dash.equal in
  let stroke =
    Option.map
      (fun _ ->
        style runs ("stroke", Role.stroke) ~default:Color.transparent
          Color.equal)
      (Mark.get rows Role.stroke)
  in
  match Mark.get rows Role.fill with
  | Some _ ->
      let fill =
        style runs ("fill", Role.fill) ~default:Color.transparent Color.equal
      in
      Picture.group
        [
          Picture.fill ~rule:`Even_odd (fade o fill)
            (Mark.project rows (closed path));
          (match stroke with
          | Some c ->
              Picture.stroke (pen width dash) (fade o c)
                (Mark.project rows path)
          | None -> Picture.empty);
        ]
  | None ->
      let c = fade o (Option.value stroke ~default:(Theme.accent th)) in
      let line = Picture.stroke (pen width dash) c (Mark.project rows path) in
      if points then
        Picture.group [ line; Picture.fill c (dots runs (width /. 2.)) ]
      else line

let draw_line rows =
  let curve =
    Option.value (first_value rows curve_param) ~default:Curve.linear
  in
  let series runs =
    let us, vs = List.split (List.map Mark.positions runs) in
    draw_series ~points:true runs (Curve.path curve (broken us) (broken vs))
  in
  Picture.group (List.map series (Mark.series rows))

(* A segment across the swatch's box, or the box filled. *)
let swatch_line rows =
  let x0, x1 = Mark.extent rows `X in
  match Mark.get rows Role.fill with
  | Some _ ->
      let y0, y1 = Mark.extent rows `Y in
      let box = Box2.of_pts (P2.v x0.(0) y0.(0)) (P2.v x1.(0) y1.(0)) in
      draw_series ~points:false [ rows ] (Path.rect box)
  | None ->
      draw_series ~points:false [ rows ]
        (Path.polyline [| x0.(0); x1.(0) |] [| 0.5; 0.5 |])

(* The curves whose piece between two points depends on those two points alone
   and stays within their bounding box, which M4 draws as the whole curve
   does. *)
let boxed = Curve.[ linear; step_after; step_before; step_mid ]

let line ?x ?stroke ?fill ?width ?dash ?opacity ?(curve = Curve.linear) ?fx ?fy
    ~y () =
  let x =
    match x with Some x -> on Role.x x | None -> on Role.x (index (-1))
  in
  let reduce =
    match fill with
    | None when List.exists (Curve.equal curve) boxed -> Some Mark.m4
    | _ -> None
  in
  make "line" ?reduce ~swatch:swatch_line ~reach:(Mark.past half_width)
    ([
       Some x;
       Some (on Role.y y);
       opt Role.stroke stroke;
       opt Role.fill fill;
       opt Role.width width;
       opt Role.dash dash;
       opt Role.opacity opacity;
       Some (on curve_param (const curve));
     ]
    @ facets fx fy)
    draw_line

(* Areas *)

(* [paint_area ~alone runs path] fills [path], given in normalised positions,
   with the fill of the series of runs [runs], and strokes [alone] with it. *)
let paint_area ?(alone = Path.empty) runs path =
  let rows = List.hd runs in
  let accent = Theme.accent (Mark.theme rows) in
  let o = style runs ("opacity", Role.opacity) ~default:1. Float.equal in
  let fill = style runs ("fill", Role.fill) ~default:accent Color.equal in
  let c = fade o fill in
  let region = Picture.fill c (Mark.project rows path) in
  if Path.is_empty alone then region
  else
    let pen = Stroke.v ~cap:`Butt (em rows line_em) in
    Picture.group [ region; Picture.stroke pen c (Mark.project rows alone) ]

(* [alone us y0 vs] is a segment from the baseline to the point of each run of
   one row, which bounds no region. *)
let alone us y0 vs =
  let segment path u = function
    | [| lo |], [| v |] ->
        Path.append (Path.polyline [| u.(0); u.(0) |] [| lo; v |]) path
    | _ -> path
  in
  List.fold_left2 segment Path.empty us (List.combine y0 vs)

(* Each series is the region between its curve and its baseline: [y2], or else
   the start of [y]'s length. *)
let draw_area rows =
  let curve =
    Option.value (first_value rows curve_param) ~default:Curve.linear
  in
  let base run =
    match Mark.get run Role.y2 with
    | Some y2 -> y2
    | None -> fst (Mark.extent run `Y)
  in
  let series runs =
    let us, vs = List.split (List.map Mark.positions runs) in
    let y0 = List.map base runs in
    let alone = alone us y0 vs in
    let us = broken us in
    paint_area ~alone runs
      (Curve.area curve ~x0:us ~y0:(broken y0) us (broken vs))
  in
  Picture.group (List.map series (Mark.series rows))

(* The swatch's box filled. *)
let swatch_area rows =
  let x0, x1 = Mark.extent rows `X and y0, y1 = Mark.extent rows `Y in
  let box = Box2.of_pts (P2.v x0.(0) y0.(0)) (P2.v x1.(0) y1.(0)) in
  paint_area [ rows ] (Path.rect box)

let area ?x ?y2 ?fill ?opacity ?(curve = Curve.linear) ?stack ?fx ?fy ~y () =
  if Option.is_some stack && Option.is_some y2 then
    err "area" "stack and y2 are both given";
  let x =
    match x with Some x -> on Role.x x | None -> on Role.x (index (-1))
  in
  make "area" ~swatch:swatch_area
    ([
       Some x;
       position Role.y ?stack ~alone:(Option.is_none y2) (Some y);
       opt Role.y2 y2;
       opt Role.fill fill;
       opt Role.opacity opacity;
       Some (on curve_param (const curve));
     ]
    @ facets fx fy)
    draw_area

(* Rects *)

(* [outline rows d strokes pen b i] strokes row [i]'s rectangle [b], cut at the
   edges of the domain [d], if [strokes] is given. *)
let outline rows d strokes pen b i =
  match strokes with
  | None -> Picture.empty
  | Some cs ->
      let edge =
        match cut_outline d b with
        | None -> Mark.project rows (Path.rect b)
        | Some p -> Mark.project rows p
      in
      Picture.stroke pen cs.(i) edge

(* [drawn d xe ye i] is row [i]'s rectangle if it draws one, meeting the domain
   [d] in some area or having none at all. *)
let drawn d xe ye i =
  let b = box xe ye i in
  if no_area_within d b then None else Some b

(* [boxes_path rows bs] is the outlines of the rectangles [bs], cut. *)
let boxes_path rows bs =
  Mark.project rows
    (List.fold_left (fun p b -> Path.append (Path.rect b) p) Path.empty bs)

let draw_each rows d fills strokes pen =
  let xe = Mark.extent rows `X and ye = Mark.extent rows `Y in
  let cell i =
    match drawn d xe ye i with
    | None -> Picture.empty
    | Some b ->
        Picture.group
          [
            (match fills with
            | Some cs -> Picture.fill cs.(i) (Mark.project rows (Path.rect b))
            | None -> Picture.empty);
            outline rows d strokes pen b i;
          ]
  in
  Picture.group (List.init (Mark.length rows) cell)

(* Cells given by edges

   The index states which cells are neighbours along the axes of their edges, so
   [rect] paints them without the backdrop between neighbours, by the
   constructions of [Picture]'s fills that touch. A lattice, the cells that
   differ only along the axes of edges, of one alpha is painted opaque and faded
   once. Along one axis of edges, a run of one paint is one fill, and the run's
   last cell is filled under the next cell's part within its own extent across,
   so the edge between two runs lies on paint that covers it. Cells A A B B are
   two fills, the first over the first three cells and the second over the last
   two, painted over it. Along two, each cell is filled over its next cells
   along both axes and the one diagonal to it, in index order, each next cell
   painted over it later. No coordinate is compared: rows tile because their
   edges are one tensor. *)

(* [monotone rows near far] is [false] iff two rows run in opposite directions
   from [near] to [far] once normalised. *)
let monotone rows near far =
  match (Mark.get rows near, Mark.get rows far) with
  | Some a, Some b ->
      let up = ref false and down = ref false in
      Array.iteri
        (fun i u ->
          let d = b.(i) -. u in
          if d > 0. then up := true else if d < 0. then down := true)
        a;
      not (!up && !down)
  | _ -> true

(* [ordered (a, b) i] is the interval of row [i] in [(a, b)], increasing. *)
let ordered (a, b) i = (Float.min a.(i) b.(i), Float.max a.(i) b.(i))
let box_of (x0, x1) (y0, y1) = Box2.of_pts (P2.v x0 y0) (P2.v x1 y1)

(* [lap xe ye i j along] is the part of row [j]'s rectangle within row [i]'s
   extent across [along]. *)
let lap xe ye i j along =
  let across = match along with `X -> ye | `Y -> xe in
  let lo_i, hi_i = ordered across i and lo_j, hi_j = ordered across j in
  let lo = Float.max lo_i lo_j and hi = Float.min hi_i hi_j in
  if hi <= lo then []
  else
    match along with
    | `X -> [ box_of (ordered xe j) (lo, hi) ]
    | `Y -> [ box_of (lo, hi) (ordered ye j) ]

let draw_cells rows d ex ey cs strokes pen =
  let n = Mark.length rows in
  let xe = Mark.extent rows `X and ye = Mark.extent rows `Y in
  let shape = Mark.shape rows and index = Mark.index rows in
  let rank = Array.length shape in
  let stride = Array.make rank 1 in
  for a = rank - 2 downto 0 do
    stride.(a) <- stride.(a + 1) * shape.(a + 1)
  done;
  let coord f a = f / stride.(a) mod shape.(a) in
  let boxes = Array.init n (drawn d xe ye) in
  let present i = Option.is_some boxes.(i) && Color.alpha cs.(i) > 0. in
  let own i = Option.get boxes.(i) in
  (* The rows by their datum, and the row one step past [i] along each axis of
     [axes], if it is painted. *)
  let at = Hashtbl.create n in
  for i = 0 to n - 1 do
    if present i then Hashtbl.replace at index.(i) i
  done;
  let next i axes =
    let f = index.(i) in
    if List.exists (fun a -> coord f a + 1 >= shape.(a)) axes then None
    else Hashtbl.find_opt at (List.fold_left (fun f a -> f + stride.(a)) f axes)
  in
  let axes = List.filter_map Fun.id [ ex; ey ] in
  let lattice i =
    List.fold_left (fun f a -> f - (coord f a * stride.(a))) index.(i) axes
  in
  (* The lattices in the order of their first rows. *)
  let lattices = Hashtbl.create 16 and order = ref [] in
  for i = 0 to n - 1 do
    if present i then begin
      let k = lattice i in
      match Hashtbl.find_opt lattices k with
      | None ->
          order := k :: !order;
          Hashtbl.replace lattices k [ i ]
      | Some l -> Hashtbl.replace lattices k (i :: l)
    end
  done;
  (* The areas of a lattice, each with what lies under the areas after it. *)
  let areas cells =
    match (ex, ey) with
    | Some ax, Some ay when ax <> ay ->
        let under i = [ next i [ ax ]; next i [ ay ]; next i [ ax; ay ] ] in
        List.map
          (fun i -> ([ i ], List.filter_map (Option.map own) (under i)))
          cells
    | Some a, _ | None, Some a ->
        let along = if Option.is_some ex then `X else `Y in
        let joins j i = next j [ a ] = Some i && Color.equal cs.(i) cs.(j) in
        let add i = function
          | (j :: _ as run) :: runs when joins j i -> (i :: run) :: runs
          | runs -> [ i ] :: runs
        in
        let under last =
          Option.fold ~none:[]
            ~some:(fun j -> lap xe ye last j along)
            (next last [ a ])
        in
        List.rev_map
          (fun run -> (List.rev run, under (List.hd run)))
          (List.fold_left (fun runs i -> add i runs) [] cells)
    | None, None -> []
  in
  let draw_lattice k =
    let cells =
      List.sort
        (fun i j -> compare index.(i) index.(j))
        (Hashtbl.find lattices k)
    in
    let areas = Array.of_list (areas cells) in
    let colour (run, _) = cs.(List.hd run) in
    Picture.touching (Array.map colour areas)
      ~alone:(fun k -> boxes_path rows (List.map own (fst areas.(k))))
      ~over:(fun k ->
        let run, under = areas.(k) in
        boxes_path rows (List.map own run @ under))
  in
  let outlines =
    List.init n (fun i ->
        match boxes.(i) with
        | Some b -> outline rows d strokes pen b i
        | None -> Picture.empty)
  in
  Picture.group (List.rev_map draw_lattice !order @ outlines)

let draw_rect rows =
  let fills = fills rows ~default:(Theme.accent (Mark.theme rows)) in
  let strokes = strokes rows in
  let pen = Stroke.v (em rows outline_em) in
  let ex = Mark.edges rows `X and ey = Mark.edges rows `Y in
  let tiles =
    (Option.is_some ex || Option.is_some ey)
    && (Option.is_none ex || monotone rows Role.x Role.x2)
    && (Option.is_none ey || monotone rows Role.y Role.y2)
  in
  let d = domain rows in
  match fills with
  | Some cs when tiles -> draw_cells rows d ex ey cs strokes pen
  | _ -> draw_each rows d fills strokes pen

let rect ?x ?x2 ?y ?y2 ?fill ?stroke ?opacity ?stack ?fx ?fy () =
  (* A band position across a continuous one is a bar, but across cells, which
     touch, a cell. *)
  let bars other =
    if continuous other && not (given_by_edges other) then Some bar_band
    else None
  in
  (* A length is a position of quantities without its other end. *)
  let alone p p2 = Option.is_none p2 && not (given_by_edges p) in
  let is_length p p2 = quantitative p && alone p p2 in
  let is_point p p2 =
    Option.is_some p && alone p p2 && not (quantitative p || categorical p)
  in
  let sx, sy =
    match (stack, is_length x x2, is_length y y2) with
    | None, true, true ->
        err "rect"
          "x and y are both a length, from zero: give the centers or the edges \
           of the cells on one of them, or its other end x2 or y2"
    | None, _, _ -> (None, None)
    | Some s, false, true -> (None, Some s)
    | Some s, true, false -> (Some s, None)
    | Some _, _, _ ->
        err "rect" "stack is given and not exactly one of x and y is a length"
  in
  let check name p p2 =
    if is_point p p2 then
      err "rect"
        "%s gives each row a point, of no extent: give its other end %s2, or \
         the centers or the edges of cells that lie side by side"
        name name
  in
  check "x" x x2;
  check "y" y y2;
  make "rect" ~reduce:Mark.cells ~swatch:draw_rect
    ~reach:(Mark.past half_outline)
    ([
       position Role.x ?band:(bars y) ?stack:sx ~alone:(alone x x2) x;
       opt Role.x2 x2;
       position Role.y ?band:(bars x) ?stack:sy ~alone:(alone y y2) y;
       opt Role.y2 y2;
       opt Role.fill fill;
       opt Role.stroke stroke;
       opt Role.opacity opacity;
     ]
    @ facets fx fy)
    draw_rect

(* Rules *)

(* [segments rows] is each row's segment, in normalised positions. *)
let segments rows =
  let get r = Mark.get rows r in
  match (get Role.x, get Role.x2, get Role.y, get Role.y2) with
  | Some xs, None, _, _ ->
      let y0, y1 = Mark.extent rows `Y in
      (xs, y0, xs, y1)
  | _, _, Some ys, None ->
      let x0, x1 = Mark.extent rows `X in
      (x0, ys, x1, ys)
  | Some _, Some x2, Some _, Some y2 ->
      let x, y = Mark.positions rows in
      (x, y, x2, y2)
  | _ ->
      (* The swatch of a rule binds no position: a segment across its box. *)
      let x0, x1 = Mark.extent rows `X in
      ( x0,
        Array.make (Mark.length rows) 0.5,
        x1,
        Array.make (Mark.length rows) 0.5 )

let draw_rule rows =
  let n = Mark.length rows and th = Mark.theme rows in
  let ax, ay, bx, by = segments rows in
  let colours = faded rows (or_const rows Role.stroke (Theme.ink th)) in
  let widths = or_const rows Role.width (em rows line_em) in
  let dashes = or_const rows Role.dash Dash.solid in
  let segment i =
    let path =
      Mark.project rows
        (Path.polyline [| ax.(i); bx.(i) |] [| ay.(i); by.(i) |])
    in
    if Option.is_none (Path.bounds path) then Picture.empty
    else Picture.stroke (pen ~cap:`Butt widths.(i) dashes.(i)) colours.(i) path
  in
  Picture.group (List.init n segment)

let rule ?x ?x2 ?y ?y2 ?stroke ?width ?dash ?opacity ?fx ?fy () =
  let has = Option.is_some in
  let ended p p2 = has p2 || given_by_edges p in
  let across_x = ended x x2 and across_y = ended y y2 in
  let positions =
    if has x && not across_x then
      [
        position Role.x ~alone:false x;
        position Role.y ~alone:(not across_y) y;
        opt Role.y2 y2;
      ]
    else if has y && not across_y then
      [
        position Role.y ~alone:false y;
        position Role.x ~alone:(not across_x) x;
        opt Role.x2 x2;
      ]
    else if has x && has y then
      [ opt Role.x x; opt Role.x2 x2; opt Role.y y; opt Role.y2 y2 ]
    else
      err "rule"
        "the channels match no case: give x without x2, y without y2, or x, \
         x2, y and y2; a position given by edges or centers has both its ends"
  in
  make "rule" ~reach:(Mark.past half_width)
    (positions
    @ [
        opt Role.stroke stroke;
        opt Role.width width;
        opt Role.dash dash;
        opt Role.opacity opacity;
      ]
    @ facets fx fy)
    draw_rule

(* The key of a mark that gives no swatch, from the roles its row binds. *)
let key rows =
  let binds role = Option.is_some (Mark.get rows role) in
  if binds Role.symbol || binds Role.size then draw_dot rows
  else if binds Role.fill then draw_rect rows
  else draw_rule rows

(* Lines of equations *)

let slope_role = Role.value ~name:"slope"
let intercept_role = Role.value ~name:"intercept"

(* [within m c (a, b) (ya, yb)] is the interval of the x in \[[a];[b]\] whose [y
   = m x + c] lies in \[[ya];[yb]\], if any: y is monotone in x, so these x form
   one interval. *)
let within m c (a, b) (ya, yb) =
  let lo, hi =
    if m = 0. then
      if ya <= c && c <= yb then (a, b) else (Float.infinity, Float.neg_infinity)
    else
      let x0 = (ya -. c) /. m and x1 = (yb -. c) /. m in
      (Float.max a (Float.min x0 x1), Float.min b (Float.max x0 x1))
  in
  if lo <= hi then Some (lo, hi) else None

(* [equation_path rows sx sy m c] is the line y = m x + c across the x domain of
   [sx], cut in data to the y domain of [sy], in the panel's normalised
   positions, onto which it maps the domains as [Mark.panel_domain] says: a
   segment between its ends if [sx] and [sy] are linear, and otherwise a curve
   through points one point of the page apart along x. Cutting before
   normalising keeps a clamped scale from clamping it. *)
let equation_path rows sx sy m c =
  let d = Mark.panel_domain rows in
  let into =
    Affine.(translate (Box2.minx d) (Box2.miny d) * scale (Box2.w d) (Box2.h d))
  in
  let (Scale.Floats (a, b)) = Scale.domain sx
  and (Scale.Floats (ya, yb)) = Scale.domain sy in
  match within m c (a, b) (ya, yb) with
  | None -> Path.empty
  | Some (lo, hi) -> (
      let nx = Scale.normalize sx and ny = Scale.normalize sy in
      (* Inside the interval, y leaves the domain by rounding alone. *)
      let y x = ny (Float.min yb (Float.max ya ((m *. x) +. c))) in
      Path.transform into
      @@
      match (Scale.transform sx, Scale.transform sy) with
      | Scale.Linear, Scale.Linear ->
          Path.polyline [| nx lo; nx hi |] [| y lo; y hi |]
      | _ ->
          let u0 = nx lo and u1 = nx hi in
          let at u =
            Coord.point (Mark.projection rows)
              (Box2.minx d +. (u *. Box2.w d))
              0.
          in
          let w = Float.abs (P2.x (at u1) -. P2.x (at u0)) in
          let n = Int.max 1 (Float.to_int (Float.ceil w)) in
          let x j =
            if j = 0 then lo
            else if j = n then hi
            else
              let u = u0 +. (Float.of_int j /. Float.of_int n *. (u1 -. u0)) in
              Option.value (Scale.invert sx u) ~default:Float.nan
          in
          let xs = Array.init (n + 1) x in
          Curve.path Curve.linear (Array.map nx xs) (Array.map y xs))

let draw_abline rows =
  match
    ( Mark.scale rows `X Scale.Quantitative,
      Mark.scale rows `Y Scale.Quantitative )
  with
  | Some sx, Some sy ->
      let th = Mark.theme rows in
      let slopes = or_const rows slope_role Float.nan
      and intercepts = or_const rows intercept_role Float.nan in
      let colours = faded rows (or_const rows Role.stroke (Theme.ink th)) in
      let widths = or_const rows Role.width (em rows line_em) in
      let dashes = or_const rows Role.dash Dash.solid in
      let line i =
        let m = slopes.(i) and c = intercepts.(i) in
        if not (finite m && finite c) then Picture.empty
        else
          let path = Mark.project rows (equation_path rows sx sy m c) in
          if Option.is_none (Path.bounds path) then Picture.empty
          else
            Picture.stroke
              (pen ~cap:`Butt widths.(i) dashes.(i))
              colours.(i) path
      in
      Picture.group (List.init (Mark.length rows) line)
  | _ ->
      Mark.warn rows "an abline needs quantitative x and y scales";
      Picture.empty

let abline ?stroke ?width ?dash ?opacity ?fx ?fy ~slope ~intercept () =
  make "abline" ~swatch:draw_rule
    ([
       Some (on slope_role slope);
       Some (on intercept_role intercept);
       opt Role.stroke stroke;
       opt Role.width width;
       opt Role.dash dash;
       opt Role.opacity opacity;
     ]
    @ facets fx fy)
    draw_abline

(* Texts *)

(* [draw_texts rows texts] sets [texts.(i)] at the point of each row: aligned
   about its anchor, which lies [dx] right of the point and [dy] above it, then
   turned with its offset about the point. A row at angle [0.] is placed without
   a transform. *)
let draw_texts rows texts =
  let xs, ys = Mark.points rows in
  let halign = Option.value (first_value rows halign_param) ~default:`Center
  and valign = Option.value (first_value rows valign_param) ~default:`Middle in
  let dxs = or_const rows dx_role 0. and dys = or_const rows dy_role 0. in
  let angles = or_const rows angle_role 0. in
  let fills =
    faded rows (or_const rows Role.fill (Theme.ink (Mark.theme rows)))
  in
  let set i at = Mark.text ~halign ~valign rows fills.(i) at texts.(i) in
  let label i =
    let x = xs.(i) and y = ys.(i) and a = angles.(i) in
    let dx = dxs.(i) and dy = dys.(i) in
    if not (finite x && finite a && finite dx && finite dy) then Picture.empty
    else if a = 0. then set i (P2.v (x +. dx) (y +. dy))
    else
      Picture.transform Affine.(translate x y * rotate a) (set i (P2.v dx dy))
  in
  Picture.group (List.init (Mark.length rows) label)

let draw_text rows = draw_texts rows (or_const rows Role.text (Text.v ""))

(* A swatch shows the colour of its entry on a letter centred in its box,
   upright: an alignment, offset or angle of the mark would move it out of the
   box and over its label. *)
let swatch_text rows =
  let xs, ys = Mark.points rows in
  let fills =
    faded rows (or_const rows Role.fill (Theme.ink (Mark.theme rows)))
  in
  Mark.text rows fills.(0) (P2.v xs.(0) ys.(0)) (Text.v "a")

let text ?fill ?opacity ?angle ?(halign = `Center) ?(valign = `Middle) ?dx ?dy
    ?fx ?fy ~x ~y ~text () =
  make "text" ~swatch:swatch_text ~reach:Mark.drawn
    ([
       Some (on Role.x x);
       Some (on Role.y y);
       Some (on Role.text text);
       opt Role.fill fill;
       opt Role.opacity opacity;
       opt angle_role angle;
       Some (on halign_param (const halign));
       Some (on valign_param (const valign));
       opt dx_role dx;
       opt dy_role dy;
     ]
    @ facets fx fy)
    draw_text

(* Images *)

let is_pixel : type a b. (a, b) Nx.dtype -> bool =
 fun dtype ->
  match (dtype, Nx.Dtype.kind dtype) with
  | Uint8, _ | _, Float -> true
  | _, (Signed | Unsigned | Complex | Boolean) -> false

(* [rgba px] is the image [px], of shape [[|h; w|]] or [[|h; w; c|]], as
   [Picture.image] takes it: [uint8] values as they are, and floating-point
   values clamped into [0;1] and scaled to [0;255], a pixel with a NaN component
   transparent. *)
let rgba : type a b. (a, b, Nx.host) Nx.t -> Nx.host Nx.uint8_t =
 fun px ->
  let px =
    match Nx.shape px with [| h; w |] -> Nx.reshape [| h; w; 1 |] px | _ -> px
  in
  match Nx.dtype px with
  | Uint8 -> px
  | _ ->
      let f = Nx.cast Nx.float32 px in
      let c = (Nx.shape f).(2) in
      let hole = Nx.any ~axes:[ 2 ] ~keepdims:true (Nx.isnan f) in
      let v = Nx.round (Nx.mul_s (Nx.clamp ~min:0. ~max:1. f) 255.) in
      let v =
        Nx.where (Nx.broadcast_to (Nx.shape v) hole) (Nx.zeros_like v) v
      in
      let channel k = Nx.slice [ A; A; R (k, k + 1) ] v in
      let rgb, alpha =
        match c with
        | 1 ->
            ([ v; v; v ], Nx.where hole (Nx.zeros_like v) (Nx.full_like v 255.))
        | 3 ->
            ( [ v ],
              Nx.where hole
                (Nx.zeros_like (channel 0))
                (Nx.full_like (channel 0) 255.) )
        | _ -> ([ Nx.slice [ A; A; R (0, 3) ] v ], channel 3)
      in
      Nx.cast Nx.uint8 (Nx.concatenate ~axis:2 (rgb @ [ alpha ]))

(* [lead px] is the leading axes of the image tensor [px], its datum axes. *)
let lead px =
  let shape = Nx.shape px in
  let rank = Array.length shape in
  if rank = 2 then [||] else Array.sub shape 0 (rank - 3)

(* [datum px lead k] is the image of the datum [k] of the leading axes [lead] of
   [px]. *)
let datum px lead k =
  let index = Array.make (Array.length lead) 0 and r = ref k in
  for a = Array.length lead - 1 downto 0 do
    index.(a) <- !r mod lead.(a);
    r := !r / lead.(a)
  done;
  Nx.slice (Array.to_list (Array.map (fun i -> Nx.I i) index)) px

(* [inside (a, b) i] is [true] iff the extent of row [i] lies in the domain. *)
let inside (lo, hi) (a, b) i =
  Float.min a.(i) b.(i) >= lo && Float.max a.(i) b.(i) <= hi

(* An image is placed by its extents, which a zoom can take beyond the domain.
   Pixels have no geometry to crop, so an image reaching beyond the domain is
   clipped to it, the one clip of ink. *)
let draw_image rows =
  match first_value rows pixels_param with
  | None -> Picture.empty
  | Some (Nx.P px) ->
      let at = Coord.point (Mark.projection rows) in
      let ((x0, x1) as xe) = Mark.extent rows `X
      and ((y0, y1) as ye) = Mark.extent rows `Y in
      let index = Mark.index rows and lead = lead px in
      let d = domain rows in
      let image i =
        let box = Box2.of_pts (at x0.(i) y0.(i)) (at x1.(i) y1.(i)) in
        let picture = Picture.image box (rgba (datum px lead index.(i))) in
        if
          inside (Box2.minx d, Box2.maxx d) xe i
          && inside (Box2.miny d, Box2.maxy d) ye i
        then picture
        else Picture.clip (Mark.project rows (Path.rect d)) picture
      in
      Picture.group (List.init (Mark.length rows) image)

let image ?fx ?fy px =
  let shape = Nx.shape px in
  let rank = Array.length shape in
  let dtype = Nx.dtype px in
  if not (is_pixel dtype) then
    err "image" "the dtype %s is neither uint8 nor floating point"
      (Nx.Dtype.name dtype);
  if rank < 2 then
    err "image" "the shape %a has fewer than two axes" pp_shape shape;
  let lead, h, w =
    if rank = 2 then ([||], shape.(0), shape.(1))
    else
      match shape.(rank - 1) with
      | 1 | 3 | 4 ->
          (Array.sub shape 0 (rank - 3), shape.(rank - 3), shape.(rank - 2))
      | c -> err "image" "the last axis has %d channels, not 1, 3 or 4" c
  in
  let fixed = Scale.linear ~nice:false () in
  let at v = floats [| v |] in
  make "image"
    ~coord:(Coord.cartesian ~aspect:1. ~axes:false ())
    ~shape:lead
    ([
       Some (on ~imply:fixed Role.x (at 0.));
       Some (on Role.x2 (at (float w)));
       Some
         (on ~imply:(Scale.linear ~nice:false ~reverse:true ()) Role.y (at 0.));
       Some (on Role.y2 (at (float h)));
       Some (on pixels_param (const (Nx.P px)));
     ]
    @ facets fx fy)
    draw_image

(* Sampled fields *)

let strictly_monotone a =
  let n = Array.length a in
  let rec go i s =
    i >= n - 1 || (Float.compare a.(i + 1) a.(i) = s && go (i + 1) s)
  in
  n < 2
  ||
  let s = Float.compare a.(1) a.(0) in
  s <> 0 && go 0 s

(* [fields rows vs draw] is [draw first f] for each field [f] of the mark, the
   values [vs] over its grid, [first] being the row of its first sample. A field
   whose every row is dropped, as by its opacity, is not drawn. Only a missing
   position drops some rows of a field, which then has no grid: [Draw] warns of
   it, for a mark sees no row of a field that misses them all. *)
let fields rows vs draw =
  let shape = Mark.shape rows in
  let rank = Array.length shape in
  let n = shape.(rank - 2) and m = shape.(rank - 1) in
  let xs = Option.get (Mark.get rows Role.x)
  and ys = Option.get (Mark.get rows Role.y) in
  let index = Mark.index rows and size = n * m in
  let field first =
    let warn msg =
      Mark.warn rows msg;
      Picture.empty
    in
    let cols = Array.init m (fun j -> xs.(first + j))
    and rows_y = Array.init n (fun i -> ys.(first + (i * m))) in
    if n < 2 || m < 2 then warn "a field of one row or one column has no area"
    else if not (strictly_monotone cols && strictly_monotone rows_y) then
      warn "a field whose positions are not strictly monotone"
    else
      let z = Nx.create Nx.float64 [| n; m |] (Array.sub vs first (n * m)) in
      draw first (Field2.v ~xs:cols ~ys:rows_y z)
  in
  let rec go acc first =
    if first = Array.length index then Picture.group (List.rev acc)
    else
      let of_field i = index.(i) / size = index.(first) / size in
      let next = ref (first + 1) in
      while !next < Array.length index && of_field !next do
        incr next
      done;
      if !next - first = size then go (field first :: acc) !next
      else go acc !next
  in
  go [] 0

let draw_contour rows =
  let colour = Option.get (Mark.range rows Role.fill) in
  let opacities = or_const rows Role.opacity 1. in
  let levels = Option.get (Mark.levels rows Role.fill) in
  let steps = Array.length levels - 1 in
  let colours =
    Array.init steps (fun k -> colour ((levels.(k) +. levels.(k + 1)) /. 2.))
  in
  (* The first step reaches down and the last up beyond the domain. *)
  let lo k = if k = 0 then Float.neg_infinity else levels.(k) in
  let hi k = if k = steps - 1 then Float.infinity else levels.(k + 1) in
  let paint first f =
    let band lo hi =
      Mark.project rows (Pgon2.to_path (Field2.isoband ~lo ~hi f))
    in
    Picture.touching
      (Array.map (fade opacities.(first)) colours)
      ~alone:(fun k -> band (lo k) (hi k))
      ~over:(fun k -> band (lo k) Float.infinity)
  in
  fields rows (Option.get (Mark.normalized rows Role.fill)) paint

(* [grid role ch] binds [ch], a position of a sampled field, to [role]: the
   field's extent is its grid, so it implies [nice] off on quantities. *)
let grid : type d r. (d, r) Role.t -> (d, r) channel -> Mark.binding =
 fun role ch ->
  match kind ch with
  | Some Scale.Quantitative -> on ~imply:(Scale.linear ~nice:false ()) role ch
  | Some (Scale.Categorical | Scale.Temporal) | None -> on role ch

type any = Any : ('d, 'r) channel -> any

(* [sampled name ?swatch ?x ?y each bindings draw] is the mark [name] of fields
   sampled on the grid that [x] and [y] place, which reads [bindings] besides.
   [each] are the channels, with their names, that hold one value per field. *)
let sampled name ?swatch ?x ?y each bindings draw =
  let on_x =
    match x with Some x -> grid Role.x x | None -> grid Role.x (index (-1))
  and on_y =
    match y with Some y -> grid Role.y y | None -> grid Role.y (index (-2))
  in
  let bindings = on_x :: on_y :: List.filter_map Fun.id bindings in
  let shape = Mark.broadcast bindings in
  if Array.length shape < 2 then
    err name "the shape %a has fewer than two axes" pp_shape shape;
  (* The defaults, [index (-1)] and [index (-2)], vary along their own axes. *)
  let can_vary c a =
    match c with Some c -> varies shape c a | None -> false
  in
  if can_vary x (-2) then err name "x can vary along the rows of the grid";
  if can_vary y (-1) then err name "y can vary along the columns of the grid";
  List.iter
    (fun (channel, Any c) ->
      if varies shape c (-2) || varies shape c (-1) then
        err name "%s can vary along the grid" channel)
    (List.filter_map Fun.id each);
  Mark.v ~name ~reduce:Figure.Fields ?swatch bindings draw

let named name c = Option.map (fun c -> (name, Any c)) c

let contour ?x ?y ?opacity ?fx ?fy ~fill () =
  if Option.is_none (kind fill) then err "contour" "fill is a constant";
  sampled "contour" ?x ?y
    [ named "opacity" opacity; named "fx" fx; named "fy" fy ]
    (Some (on ~imply:(Scale.linear ~steps:`Ticks ()) Role.fill fill)
    :: opt Role.opacity opacity :: facets fx fy)
    draw_contour

(* Isolines *)

let levels_param =
  Role.param ~name:"levels" ~equal:(fun a b ->
      Array.length a = Array.length b && Array.for_all2 Float.equal a b)

(* [level_places rows] is the normalised levels of an isoline: those given, or
   else the edges between the steps of its scale, or else the scale's ticks. *)
let level_places rows =
  match first_value rows levels_param with
  | Some vs ->
      let normalize = Option.get (Mark.normalize rows Role.fill) in
      let vs = List.filter Float.is_finite (Array.to_list vs) in
      let us = List.map normalize vs in
      if List.exists Float.is_nan us then
        Mark.warn rows "a level that its scale has no place for";
      List.filter (fun u -> not (Float.is_nan u)) us
  | None -> (
      match Mark.levels rows Role.fill with
      | Some us -> Array.to_list (Array.sub us 1 (Array.length us - 2))
      | None -> Array.to_list (Option.get (Mark.ticks rows Role.fill)))

(* [opened d p] is [p] with each closed subpath that has a point outside the box
   [d] an open one that ends where it starts. The cut of a closed path runs
   along the edges of [d], which a line does not follow; a subpath inside [d]
   stays closed, so its stroke joins where it starts. *)
let opened d p =
  let out x y =
    x < Box2.minx d || x > Box2.maxx d || y < Box2.miny d || y > Box2.maxy d
  in
  let push acc = function Some l -> l :: acc | None -> acc in
  let leaves =
    let see (acc, cur) x y = (acc, Option.map (fun l -> l || out x y) cur) in
    let acc, cur =
      Path.fold
        ~move:(fun (acc, cur) x y -> (push acc cur, Some (out x y)))
        ~line:see
        ~cubic:(fun st a b c e x y -> see (see (see st a b) c e) x y)
        ~close:Fun.id ([], None) p
    in
    List.rev (push acc cur)
  in
  let move (p, _, leaves) x y =
    let s = P2.v x y in
    match leaves with
    | l :: rest -> (Path.move_to s p, (s, l), rest)
    | [] -> (Path.move_to s p, (s, false), [])
  in
  let p, _, _ =
    Path.fold ~move
      ~line:(fun (p, s, r) x y -> (Path.line_to (P2.v x y) p, s, r))
      ~cubic:(fun (p, s, r) a b c e x y ->
        (Path.cubic_to (P2.v a b) (P2.v c e) (P2.v x y) p, s, r))
      ~close:(fun (p, ((s, l) as sl), r) ->
        ((if l then Path.line_to s p else Path.close p), sl, r))
      (Path.empty, (P2.v 0. 0., false), leaves)
      p
  in
  p

let draw_isoline rows =
  let levels = List.sort_uniq Float.compare (level_places rows) in
  let colours =
    faded rows (or_const rows Role.stroke (Theme.ink (Mark.theme rows)))
  and widths = or_const rows Role.width (em rows line_em)
  and dashes = or_const rows Role.dash Dash.solid
  and d = domain rows in
  fields rows
    (Option.get (Mark.unclamped rows Role.fill))
    (fun first f ->
      let add p l = Path.append (Field2.isoline l f) p in
      let lines = opened d (List.fold_left add Path.empty levels) in
      Picture.stroke
        (pen ~cap:`Butt widths.(first) dashes.(first))
        colours.(first) (Mark.project rows lines))

let isoline ?x ?y ?stroke ?width ?dash ?opacity ?fx ?fy ?levels ~z () =
  if Option.is_none (kind z) then err "isoline" "z is a constant";
  Option.iter
    (fun ls ->
      if Array.exists Float.is_nan ls then err "isoline" "a level is NaN")
    levels;
  let levels = Option.map (fun ls -> const (Array.copy ls)) levels in
  sampled "isoline" ~swatch:draw_rule ?x ?y
    [
      named "stroke" stroke;
      named "width" width;
      named "dash" dash;
      named "opacity" opacity;
      named "fx" fx;
      named "fy" fy;
    ]
    ([
       Some (on Role.fill (unkeyed z));
       opt levels_param levels;
       opt Role.stroke stroke;
       opt Role.width width;
       opt Role.dash dash;
       opt Role.opacity opacity;
     ]
    @ facets fx fy)
    draw_isoline
