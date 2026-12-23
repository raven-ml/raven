(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
module Scale = Hugin_kit.Scale
module Ticks = Hugin_kit.Ticks
open Common
open Figure
open Resolved

(* Derived lengths, in em *)

let label_em = 0.9 (* Tick labels, legend entries and facet headers. *)
let head_em = 1.2 (* The title of the whole figure, in bold. *)
let tick_em = 0.35
let minor_em = 0.2 (* The ticks between the labelled ones. *)
let pad_em = 0.25 (* From ticks, panels and swatches to their texts. *)
let rule_em = 0.08 (* Axis lines and ticks. *)
let inside_bar_em = 8.
let clear_em = 0.5 (* Between the labels of one axis or legend. *)
let title_gap_em = 0.5 (* Between a title and what it titles. *)
let gap_em = 1. (* Between a legend and what it stands beside. *)
let swatch_em = 0.8 (* Square swatches, and the height of line swatches. *)
let line_em = 1.5 (* The length of line swatches. *)
let row_gap_em = 0.4 (* Between the swatches of legend rows. *)
let bar_em = 1. (* The width of colour bars. *)
let x_spacing_em = 5. (* The spacing ticks aim for across. *)
let y_spacing_em = 3.5 (* Up. *)

(* A continuous legend of entries chooses its ticks as a guide this many labels
   long would, which aims at half as many ticks: four entries, whether or not a
   legend of areas leaves out an end of area 0. *)
let legend_span = 9.

type sides = { left : float; right : float; top : float; bottom : float }

let no_sides = { left = 0.; right = 0.; top = 0.; bottom = 0. }

let on (p : sides) : side -> float = function
  | `Left -> p.left
  | `Right -> p.right
  | `Top -> p.top
  | `Bottom -> p.bottom

(* Elements *)

type placed = {
  text : Text.t;
  set : Text.Layout.t;
  at : P2.t;
  data : bool;
  turned : bool; (* A quarter turn about [at], to read from bottom to top. *)
}

(* [set_box p] is the box of [p] about its anchor, y up. *)
let set_box p =
  let b = Text.Layout.box p.set in
  if p.turned then Box2.v (-.Box2.maxy b) (Box2.minx b) (Box2.h b) (Box2.w b)
  else b

let text_box p =
  let b = set_box p in
  Box2.v
    (P2.x p.at +. Box2.minx b)
    (P2.y p.at +. Box2.miny b)
    (Box2.w b) (Box2.h b)

(* [down_box p] is the box of [p] where guides are laid out, from the top of the
   page with y down: a text's layout has y up. *)
let down_box p =
  let b = set_box p in
  Box2.v
    (P2.x p.at +. Box2.minx b)
    (P2.y p.at -. Box2.maxy b)
    (Box2.w b) (Box2.h b)

type element =
  | Text of placed
  | Label of placed
  | Line of P2.t * P2.t
  | Rules of (P2.t * P2.t) list
  | Grid_lines of (P2.t * P2.t) list
  | Bar of { box : Box2.t; scale : int; vertical : bool }
  | Swatch of {
      box : Box2.t;
      scale : int;
      entry : int;
      entries : int;
      u : float;
    }

let shift_box dx dy b =
  Box2.v (Box2.minx b +. dx) (Box2.miny b +. dy) (Box2.w b) (Box2.h b)

let shift dx dy e =
  let pt p = P2.v (P2.x p +. dx) (P2.y p +. dy) in
  let box = shift_box dx dy and seg (p, q) = (pt p, pt q) in
  match e with
  | Text p -> Text { p with at = pt p.at }
  | Label p -> Label { p with at = pt p.at }
  | Line (p, q) -> Line (pt p, pt q)
  | Rules l -> Rules (List.map seg l)
  | Grid_lines l -> Grid_lines (List.map seg l)
  | Bar b -> Bar { b with box = box b.box }
  | Swatch s -> Swatch { s with box = box s.box }

(* [boxes e] is the boxes of the ink of [e] that count in its guide's bounds:
   grid lines lie in the data area. *)
let boxes = function
  | Text p | Label p -> [ down_box p ]
  | Line (p, q) -> [ Box2.of_pts p q ]
  | Rules l -> List.map (fun (p, q) -> Box2.of_pts p q) l
  | Grid_lines _ -> []
  | Bar { box; _ } | Swatch { box; _ } -> [ box ]

let hull = function
  | [] -> None
  | b :: bs -> Some (List.fold_left Box2.union b bs)

(* Specifications *)

type axis_part =
  | Ticks of { labelled : bool }
  | Header of { cat : int; title : Text.t list option }
  | Scale_title of { headers : bool; titles : Text.t list }

type kind =
  | Axis of { guide : guide; scale : int; part : axis_part }
  | Legend of { guide : guide; scale : int }
  | Title of { align : Text.Layout.halign; text : Text.t; whole : bool }
  | Frame

let legend_tier = 4
let title_tier = 5
let tiers = 6

let tier = function
  | Axis { part = Ticks _; _ } | Frame -> 0
  | Axis { part = Scale_title { headers = false; _ }; _ } -> 1
  | Axis { part = Header _; _ } -> 2
  | Axis { part = Scale_title { headers = true; _ }; _ } -> 3
  | Legend _ -> legend_tier
  | Title _ -> title_tier

type spec = { id : id; side : side; kind : kind }

let inside g =
  match g.kind with
  | Legend { guide = { side = Some (`Inside c); _ }; _ } -> Some c
  | Legend _ | Axis _ | Title _ | Frame -> None

type t = {
  spec : spec;
  length : float;
  bounds : Box2.t option;
  reach : float;
  least : float;
  wrap : float;
  elements : element list;
}

(* Measuring text *)

type cx = { texts : Texts.t; scales : fitted array; ticks : Ticks.t array }

let cx texts scales = { texts; scales; ticks = [||] }
let with_ticks ticks cx = { cx with ticks }
let theme cx = Texts.theme cx.texts
let em cx k = k *. Theme.size (theme cx)

let set cx ?(halign = `Left) ?(valign = `Baseline) ?width k text =
  Texts.set ~halign ~valign ?width cx.texts k text

let place cx ?halign ?valign ?width ?(turned = false) ~data k text at =
  { text; set = set cx ?halign ?valign ?width k text; at; data; turned }

let width l = Box2.w (Text.Layout.box l)
let height l = Box2.h (Text.Layout.box l)
let longest f l = List.fold_left (fun m x -> Float.max m (f x)) 0. l

let check_mapped id text l =
  Option.iter
    (fun chars ->
      let it = match Text.Layout.missing l with [ _ ] -> "it" | _ -> "them" in
      err "layout"
        "%a: %a holds %s, which no face of the theme has. Write the text \
         without %s, or load a face that has %s with Font.of_file and pass \
         ~theme:(Theme.v ~fonts:(Theme.fonts Theme.default @@ [ face ]) ())"
        pp_id id Text.pp text chars it it)
    (Texts.unmapped l)

(* Texts *)

let no_text = Text.v ""

let tick_text (t : Ticks.tick) =
  match t.context with
  | None -> Text.v t.label
  | Some c -> Text.v (t.label ^ "\n" ^ c)

let categorical (F f) =
  match f.kind with
  | Channel.Categories -> true
  | Channel.Quantities | Channel.Instants -> false

(* [named s] is [true] iff [s] is a band scale whose categories are names: a
   labelled category, whatever its text, or an indexed one shown by a text other
   than its integer in decimal. *)
let named (F f) =
  match (f.kind, Scale.domain f.scale) with
  | Channel.Categories, Scale.Categories (Scale.Labels l) -> Array.length l > 0
  | Channel.Categories, Scale.Categories (Scale.Indices ix) ->
      Array.exists (fun (i, t) -> not (String.equal t (string_of_int i))) ix
  | (Channel.Quantities | Channel.Instants), _ -> false

(* [guide_title s explicit note] is the distinct titles of [explicit], or if it
   is empty, those of the channels reading [s] in the order of the figure,
   separated by commas, then [note]. An empty title is no title. *)
let guide_title (F f) explicit note =
  let titles =
    match explicit with
    | [] ->
        List.filter_map
          (fun m -> Option.map Text.v m.m_d.title)
          (by_order f.members)
    | ts -> ts
  in
  let add acc t =
    if Text.equal t no_text || List.exists (Text.equal t) acc then acc
    else t :: acc
  in
  let rec join = function
    | ([] | [ _ ]) as l -> l
    | t :: ts -> t :: Text.v ", " :: join ts
  in
  let titles = join (List.rev (List.fold_left add [] titles)) in
  let note =
    match (note, titles) with
    | None, _ -> []
    | Some n, [] -> [ Text.v n ]
    | Some n, _ :: _ -> [ Text.v (" " ^ n) ]
  in
  match titles @ note with [] -> None | parts -> Some (Text.concat parts)

let has_title s titles = Option.is_some (guide_title s titles None)

(* [category_text s k] is the text that shows the category of index [k] in the
   domain of the band scale [s]. *)
let category_text (F f) k =
  match (f.kind, Scale.domain f.scale) with
  | Channel.Categories, Scale.Categories (Scale.Labels l) -> Text.v l.(k)
  | Channel.Categories, Scale.Categories (Scale.Indices ix) ->
      Text.v (snd ix.(k))
  | (Channel.Quantities | Channel.Instants), _ -> Text.v (string_of_int k)

let bar = Resolved.colour_bar

(* [sized s] is [true] iff the legend of [s] shows an area. *)
let sized (F f) =
  List.exists
    (fun m ->
      match m.m_use with
      | Role.Encoding { map = Area; _ } -> true
      | Role.Encoding _ | Position _ | Within _ | Facet _ | Value -> false)
    f.members

(* [stroked s] is [true] iff a channel the keys of [s] show is one of a line:
   its swatches are long enough to show one. *)
let stroked (F f) =
  let line = [ Role.stroke.name; Role.dash.name; Role.width.name ] in
  List.exists
    (fun m -> (m.m_keyed || not f.legend) && List.mem m.m_role line)
    f.members

(* [uneven s] is whether equal steps of [s] take unequal lengths, which the
   ticks between its labels tell. A stepped scale shows no value between its
   levels. *)
let uneven (F f) =
  match f.kind with
  | Channel.Quantities when Option.is_none (Scale.steps f.scale) -> (
      match Scale.transform f.scale with
      | Scale.Linear -> false
      | Log _ | Pow _ | Symlog _ | Custom _ -> true)
  | Channel.Quantities | Channel.Instants | Channel.Categories -> false

(* The frame of a side *)

let horizontal (side : side) =
  match side with `Top | `Bottom -> true | `Left | `Right -> false

(* [pt side a d] is the point [a] along [side] and [d] beyond it. *)
let pt (side : side) a d =
  match side with
  | `Top -> P2.v a (-.d)
  | `Bottom -> P2.v a d
  | `Left -> P2.v (-.d) a
  | `Right -> P2.v d a

(* [along side length u] is where the normalised position [u] lies along [side]:
   rightward on the top and bottom, upward on the left and right. *)
let along side length u =
  if horizontal side then u *. length else (1. -. u) *. length

(* The alignment of the texts beyond a side: tick labels, headers and titles. *)
let label_align : side -> Text.Layout.halign * Text.Layout.valign = function
  | `Bottom -> (`Center, `Top)
  | `Top -> (`Center, `Bottom)
  | `Left -> (`Right, `Middle)
  | `Right -> (`Left, `Middle)

(* [centre side p] is where the label [p] is centred along [side], and [extent
   cx side p] its extent there with its clearance. *)
let centre side p = if horizontal side then P2.x p.at else P2.y p.at

let extent cx side p =
  (if horizontal side then width p.set else height p.set) +. em cx clear_em

(* [thin cx side labels] keeps, in order, each label that clears the last one
   kept with their clearance: a label is dropped only where it would meet a kept
   one, so an uneven set of explicit ticks keeps its lone labels. *)
let thin cx side labels =
  let clears a b =
    Float.abs (centre side b -. centre side a)
    >= (extent cx side a +. extent cx side b) /. 2.
  in
  let keep acc p =
    match acc with last :: _ when not (clears last p) -> acc | _ -> p :: acc
  in
  List.rev (List.fold_left keep [] labels)

(* [room cx side ticks labels] is the least length of a side at which [labels],
   those of [ticks], each clear the next: the distance between two ticks is
   their distance in normalised units times the side's length, and must reach
   half their extents. *)
let room cx side (ticks : Ticks.tick list) labels =
  let rec go need ticks labels =
    match (ticks, labels) with
    | (a : Ticks.tick) :: (b :: _ as ts), la :: (lb :: _ as ls) ->
        let half = (extent cx side la +. extent cx side lb) /. 2. in
        let apart = Float.abs (b.position -. a.position) in
        go (Float.max need (half /. apart)) ts ls
    | _ -> need
  in
  go 0. ticks labels

(* [ends side length labels] is the longest of [labels] along [side] moved to
   each end of the side: a label centred on a tick may lie there at another
   length, so a guide's reach past the ends does not depend on its length. *)
let ends side length labels =
  let along p =
    let b = text_box p in
    if horizontal side then Box2.w b else Box2.h b
  in
  match labels with
  | [] -> []
  | p :: ps ->
      let p =
        List.fold_left (fun p q -> if along q > along p then q else p) p ps
      in
      let a = if horizontal side then P2.x p.at else P2.y p.at in
      let moved a' =
        if horizontal side then
          { p with at = P2.v (P2.x p.at -. a +. a') (P2.y p.at) }
        else { p with at = P2.v (P2.x p.at) (P2.y p.at -. a +. a') }
      in
      [ moved 0.; moved length ]

(* [laid g length ~wrap ~reach ~least ~counted elements] is [g] drawing
   [elements], bounded by those and the elements [counted] that thinning
   removed. *)
let laid g length ~wrap ~reach ~least ~counted elements =
  let bounds = hull (List.concat_map boxes (counted @ elements)) in
  { spec = g; length; bounds; reach; least; wrap; elements }

(* Laying out *)

(* [scaled cx side ~off ~at s t] is the ticks [t] of the scale [s], [off] beyond
   [side], and [label ?width tk], which sets the label of the tick [tk] in lines
   at most [width] wide. The position [u] lies at [at u] along the side. *)
let scaled cx side ~off ~at s (t : Ticks.t) =
  let tick = em cx tick_em in
  let rule d u = (pt side (at u) off, pt side (at u) (off +. d)) in
  let rules =
    List.map (fun (tk : Ticks.tick) -> rule tick tk.position) t.major
    @ if uneven s then List.map (rule (em cx minor_em)) t.minor else []
  in
  let halign, valign = label_align side in
  let d = off +. tick +. em cx pad_em in
  let label ?width (tk : Ticks.tick) =
    place cx ~halign ~valign ?width ~data:(categorical s) label_em
      (tick_text tk)
      (pt side (at tk.position) d)
  in
  (Rules rules, label)

let label p = Label p

(* [shares cx ~wrap ticks words] is the width of each name of the horizontal
   axis of [ticks] whose domain's image is [wrap] long, so that each clears the
   next: their distance less a clearance, or less if the name beside it has a
   word longer than that, which takes the rest. [words] is the names in their
   longest words. *)
let shares cx ~wrap (ticks : Ticks.tick list) words =
  let rec go before ticks words =
    match (ticks, words) with
    | (a : Ticks.tick) :: (b :: _ as ticks), w :: (w' :: _ as words) ->
        let apart = Float.abs (b.position -. a.position) in
        let share = (apart *. wrap) -. em cx clear_em in
        let beside w = Float.min share ((2. *. share) -. width w.set) in
        Float.min before (beside w') :: go (beside w) ticks words
    | _ :: _, _ -> [ before ]
    | [], _ -> []
  in
  List.map (Float.max 0.) (go wrap ticks words)

let axis cx g ~length ~rooms:(a, b) ~side:side_of ~wrap ~across ~labelled ~grid
    s (t : Ticks.t) =
  let side = g.side in
  (* The domain spans the side less its rooms, the room [a] at its low end: the
     left of a horizontal side, the bottom of a vertical one. *)
  let at u =
    let start = if horizontal side then a else b in
    start +. along side (length -. a -. b) u
  in
  (* An axis of names keeps every label, and its side needs the room they take
     rather than dropping any. Along a horizontal side each breaks to clear the
     next. *)
  let named = named s in
  let breaks = named && horizontal side in
  let rules, label_at = scaled cx side ~off:0. ~at s t in
  let ticks = if labelled then t.major else [] in
  let labels, words =
    if not breaks then
      let labels = List.map (fun tk -> label_at tk) ticks in
      (labels, labels)
    else
      let words = List.map (label_at ~width:0.) ticks in
      let set width tk = label_at ~width tk in
      (List.map2 set (shares cx ~wrap ticks words) ticks, words)
  in
  let lines =
    if grid then
      let line (tk : Ticks.tick) =
        (pt side (at tk.position) 0., pt side (at tk.position) (-.across))
      in
      [ Grid_lines (List.map line t.major) ]
    else []
  in
  let kept = if named then labels else thin cx side labels in
  let needed labels =
    if named then side_of (room cx side ticks labels) else 0.
  in
  (* A lone name has no other to clear: it breaks to fit the axis, and a word
     longer than that passes its ends. *)
  let reach =
    if breaks then
      Float.max (needed labels)
        (side_of (longest (fun p -> width p.set) labels))
    else needed labels
  in
  laid g length ~wrap ~reach ~least:(needed words)
    ~counted:(List.map label (labels @ ends side length labels))
    ((Line (pt side 0. 0., pt side length 0.) :: rules :: lines)
    @ List.map label kept)

(* [reach side p] is the length of [p] along [side]. *)
let reach side p =
  let b = text_box p in
  if horizontal side then Box2.w b else Box2.h b

let header cx g ~length ~wrap s cat title =
  let halign, valign = label_align g.side in
  let text =
    match Option.bind title (fun ts -> guide_title s ts None) with
    | None -> category_text s cat
    | Some t ->
        (* The category is data, drawn whatever glyphs it lacks; the title is
           figure text, which must have them all. *)
        check_mapped g.id t (set cx label_em t);
        Text.concat [ t; Text.v " "; category_text s cat ]
  in
  (* Beyond a vertical side a header reads across it, and breaking it would only
     lengthen its reach. *)
  let within width =
    let width = if horizontal g.side then width else infinity in
    place cx ~halign ~valign ~width ~data:true label_em text
      (pt g.side (length /. 2.) (em cx pad_em))
  in
  let p = within wrap in
  laid g length ~wrap ~reach:(reach g.side p)
    ~least:(reach g.side (within 0.))
    ~counted:[] [ Text p ]

(* [titled cx side ~length ~off ~width align k text] is [text] set at [k] em
   [off] beyond [side], reading along it, from bottom to top on the left and
   right, in lines at most [width] long. *)
let titled cx side ~length ~off ~width align k text =
  let a =
    match align with `Left -> 0. | `Center -> length /. 2. | `Right -> length
  in
  let turned = not (horizontal side) in
  let valign =
    match side with `Top | `Left -> `Bottom | `Bottom | `Right -> `Top
  in
  place cx ~halign:align ~valign ~width ~turned ~data:false k text
    (pt side a off)

let title cx g ~length ~wrap align k text =
  let within width =
    titled cx g.side ~length ~off:(em cx title_gap_em) ~width align k text
  in
  let p = within wrap in
  laid g length ~wrap ~reach:(reach g.side p)
    ~least:(reach g.side (within 0.))
    ~counted:[] [ Text p ]

(* A colour bar is an axis beyond a strip of its scale's colours. *)
let colour_bar cx g ~length ~wrap ~title scale (t : Ticks.t) =
  let side = g.side and gap = em cx gap_em in
  let off = gap +. em cx bar_em in
  let s = cx.scales.(scale) in
  let rules, label_at = scaled cx side ~off ~at:(along side length) s t in
  let labels = List.map (fun tk -> label_at tk) t.major in
  let box = Box2.of_pts (pt side 0. gap) (pt side length off) in
  let bar = Bar { box; scale; vertical = not (horizontal side) } in
  let deep p =
    if horizontal side then Box2.h (text_box p) else Box2.w (text_box p)
  in
  let beyond =
    off
    +. em cx (tick_em +. pad_em)
    +. longest deep labels +. em cx title_gap_em
  in
  let within width =
    Option.to_list
      (Option.map (titled cx side ~length ~off:beyond ~width `Center 1.) title)
  in
  let set = within wrap in
  let title = List.map (fun p -> Text p) set in
  laid g length ~wrap
    ~reach:(longest (reach side) set)
    ~least:(longest (reach side) (within 0.))
    ~counted:(List.map label (labels @ ends side length labels))
    ((bar :: rules :: title) @ List.map label (thin cx side labels))

(* A legend of entries is set as a block, its title first, with its top-left
   corner at the origin; the block then moves a gap beyond the side. *)

(* [entries cx g ~ncol ~wrap ~top s scale t] is the swatches of a legend, its
   labels, and the length of its side it needs: in rows of columns as wide as
   the widest entry, filled row by row, [ncol] of them if given, else one if
   vertical and as many as fit in [wrap] if horizontal. A legend of areas leaves
   out an entry of area 0, and its swatches hold the circle of the largest. *)
let entries cx g ~ncol ~wrap ~top s scale (t : Ticks.t) =
  let major, circle =
    if not (sized s) then (t.major, 0.)
    else
      let area =
        Read.area
          { Read.texts = cx.texts; scales = cx.scales; frozen = cx.ticks }
          scale
      in
      let major =
        List.filter (fun (tk : Ticks.tick) -> area tk.position > 0.) t.major
      in
      let across (tk : Ticks.tick) =
        2. *. Float.sqrt (area tk.position /. Float.pi)
      in
      (major, longest across major)
  in
  let pad = em cx pad_em and sh = Float.max (em cx swatch_em) circle in
  let sw = if stroked s then Float.max (em cx line_em) sh else sh in
  let texts = List.map (fun tk -> set cx label_em (tick_text tk)) major in
  let n = List.length major in
  let row = Float.max (sh +. em cx row_gap_em) (longest height texts) in
  let entry = sw +. pad +. longest width texts in
  let col = entry +. em cx clear_em in
  let per =
    match ncol with
    | Some k -> max 1 (min n k)
    | None when not (horizontal g.side) -> 1
    | None -> max 1 (min n (Float.to_int ((wrap +. em cx clear_em) /. col)))
  in
  let one k (tk : Ticks.tick) =
    let x = float (k mod per) *. col and y = top +. (float (k / per) *. row) in
    let box = Box2.v x (y +. ((row -. sh) /. 2.)) sw sh in
    let at = P2.v (x +. sw +. pad) (y +. (row /. 2.)) in
    ( Swatch { box; scale; entry = k; entries = n; u = tk.position },
      place cx ~valign:`Middle ~data:(categorical s) label_em (tick_text tk) at
    )
  in
  let entries = List.mapi one major in
  let rows = (n + per - 1) / per in
  let least =
    if not (horizontal g.side) then top +. (float rows *. row)
    else (float per *. col) -. em cx clear_em
  in
  (List.map fst entries, List.map snd entries, least)

let legend cx g ~length ~wrap ~ncol ~titles scale (t : Ticks.t) =
  let s = cx.scales.(scale) in
  let title = guide_title s titles t.note in
  if bar s then colour_bar cx g ~length ~wrap ~title scale t
  else
    let title =
      Option.map
        (fun text -> place cx ~valign:`Top ~data:false 1. text (P2.v 0. 0.))
        title
    in
    let top =
      Option.fold ~none:0.
        ~some:(fun p -> Box2.h (text_box p) +. em cx pad_em)
        title
    in
    let swatches, labels, least = entries cx g ~ncol ~wrap ~top s scale t in
    let least =
      if not (horizontal g.side) then least
      else
        Float.max least
          (Option.fold ~none:0. ~some:(fun p -> Box2.w (text_box p)) title)
    in
    let elements =
      Option.fold ~none:[] ~some:(fun p -> [ Text p ]) title
      @ swatches @ List.map label labels
    in
    match hull (List.concat_map boxes elements) with
    | None -> laid g length ~wrap ~reach:0. ~least:0. ~counted:[] []
    | Some block ->
        let gap = em cx gap_em in
        let dx, dy =
          match g.side with
          | `Right -> (gap, 0.)
          | `Left -> (-.(gap +. Box2.maxx block), 0.)
          | `Bottom -> (0., gap)
          | `Top -> (0., -.(gap +. Box2.maxy block))
        in
        laid g length ~wrap ~reach:least ~least ~counted:[]
          (List.map (shift dx dy) elements)

let lay cx g ~length ~rooms ~side ~across ~wrap =
  let empty =
    {
      spec = g;
      length;
      bounds = None;
      reach = 0.;
      least = 0.;
      wrap;
      elements = [];
    }
  in
  match g.kind with
  | Title { text; _ } when Text.equal text no_text -> empty
  | Title { align; text; whole } ->
      if whole then title cx g ~length ~wrap align head_em (Text.bold text)
      else title cx g ~length ~wrap align 1. text
  | Axis { guide = { show = false; _ }; _ }
  | Legend { guide = { show = false; _ }; _ } ->
      empty
  | Axis { guide; scale; part = Ticks { labelled } } ->
      let grid = match guide.kind with Axis a -> a.grid | Legend -> false in
      axis cx g ~length ~rooms ~side ~wrap ~across ~labelled ~grid
        cx.scales.(scale) cx.ticks.(scale)
  | Axis { scale; part = Header { cat; title }; _ } ->
      header cx g ~length ~wrap cx.scales.(scale) cat title
  | Axis { scale; part = Scale_title { titles; _ }; _ } -> (
      let s = cx.scales.(scale) in
      match guide_title s titles cx.ticks.(scale).note with
      | None -> empty
      | Some text -> title cx g ~length ~wrap `Center 1. text)
  | Legend { guide; scale } ->
      let titles = Option.to_list guide.title in
      legend cx g ~length ~wrap ~ncol:guide.ncol ~titles scale cx.ticks.(scale)
  | Frame ->
      (* The line an axis draws on the side, and nothing else. *)
      laid g length ~wrap ~reach:0. ~least:0. ~counted:[]
        [ Line (pt g.side 0. 0., pt g.side length 0.) ]

let protrusion g =
  match g.bounds with
  | None -> no_sides
  | Some b -> (
      let pos x = Float.max 0. x in
      let lo, hi =
        if horizontal g.spec.side then (Box2.minx b, Box2.maxx b)
        else (Box2.miny b, Box2.maxy b)
      in
      let start = pos (-.lo) and past = pos (hi -. g.length) in
      let across = { no_sides with top = start; bottom = past } in
      let along = { no_sides with left = start; right = past } in
      match g.spec.side with
      | `Left -> { across with left = pos (-.Box2.minx b) }
      | `Right -> { across with right = pos (Box2.maxx b) }
      | `Top -> { along with top = pos (-.Box2.miny b) }
      | `Bottom -> { along with bottom = pos (Box2.maxy b) })

let clip g =
  let within (b : Box2.t) =
    let cut lo hi =
      let lo = Float.max 0. lo in
      (lo, Float.max 0. (Float.min g.length hi -. lo))
    in
    if horizontal g.spec.side then
      let x, w = cut (Box2.minx b) (Box2.maxx b) in
      Box2.v x (Box2.miny b) w (Box2.h b)
    else
      let y, h = cut (Box2.miny b) (Box2.maxy b) in
      Box2.v (Box2.minx b) y (Box2.w b) h
  in
  { g with bounds = Option.map within g.bounds }

let breaks cx g =
  match g.kind with
  | Legend { scale; _ } -> bar cx.scales.(scale)
  | Axis _ | Title _ | Frame -> true

let is_bar g = List.exists (function Bar _ -> true | _ -> false) g.elements

let move p g =
  let dx = P2.x p and dy = P2.y p in
  let bounds = Option.map (shift_box dx dy) g.bounds in
  { g with bounds; elements = List.map (shift dx dy) g.elements }

let slide a g =
  if a = 0. then g
  else move (if horizontal g.spec.side then P2.v a 0. else P2.v 0. a) g

let flip_box h b =
  Box2.of_pts
    (P2.v (Box2.minx b) (h -. Box2.maxy b))
    (P2.v (Box2.maxx b) (h -. Box2.miny b))

let flip h g =
  let pt p = P2.v (P2.x p) (h -. P2.y p) in
  let box = flip_box h in
  let seg (p, q) = (pt p, pt q) in
  let element = function
    | Text p -> Text { p with at = pt p.at }
    | Label p -> Label { p with at = pt p.at }
    | Line (p, q) -> Line (pt p, pt q)
    | Rules l -> Rules (List.map seg l)
    | Grid_lines l -> Grid_lines (List.map seg l)
    | Bar b -> Bar { b with box = box b.box }
    | Swatch s -> Swatch { s with box = box s.box }
  in
  {
    g with
    bounds = Option.map box g.bounds;
    elements = List.map element g.elements;
  }

(* Choosing ticks *)

let all_ticks locale (F f) =
  match f.kind with
  | Channel.Categories ->
      Ticks.of_values ~locale f.scale (Array.of_list (category_names f.scale))
  | Channel.Quantities | Channel.Instants -> Ticks.of_values ~locale f.scale [||]

let notation (F f) =
  match f.kind with
  | Channel.Quantities -> Scale.notation f.scale
  | Channel.Instants | Channel.Categories -> None

(* A scale's explicit ticks are its guide values. Otherwise, a label's extent,
   and the spacing of ticks, are the greatest fractions of a guide's length they
   take, so that no two labels overlap on any guide. *)
let choose cx gs =
  let locale = Theme.locale (theme cx) in
  let clear = em cx clear_em in
  (* Entries never overlap their labels, which have rows or columns of their
     own. *)
  let measure g length t =
    match g.kind with
    | Legend { scale; _ } when not (bar cx.scales.(scale)) -> 1. /. legend_span
    | Axis _ | Legend _ | Title _ | Frame ->
        let l = set cx label_em (Text.v t) in
        ((if horizontal g.side then width l else height l) +. clear) /. length
  in
  let spacing g =
    match g.kind with
    | Legend { scale; _ } when not (bar cx.scales.(scale)) -> 0.
    | Axis _ | Legend _ | Title _ | Frame ->
        em cx (if horizontal g.side then x_spacing_em else y_spacing_em)
  in
  Array.mapi
    (fun i (F f as s) ->
      let shows (g, _) =
        match g.kind with
        | Axis { scale; part = Ticks _ | Header _; _ } | Legend { scale; _ } ->
            scale = i
        | Axis { part = Scale_title _; _ } | Title _ | Frame -> false
      in
      let mine = List.filter shows gs in
      let every =
        List.exists
          (fun (g, _) ->
            match g.kind with
            | Axis { part = Header _; _ } -> true
            | Axis { part = Ticks _; _ } -> named s
            | Legend _ -> categorical s
            | Axis _ | Title _ | Frame -> false)
          mine
      in
      let guides =
        List.filter
          (fun (g, l) ->
            Float.is_finite l && l > 0.
            &&
            match g.kind with
            | Axis { part = Ticks _; _ } | Legend _ -> true
            | _ -> false)
          mine
      in
      let notation = notation s in
      match (Scale.ticks f.scale, guides) with
      | Some vs, _ -> Ticks.of_values ~locale ?notation f.scale vs
      | None, _ when every -> all_ticks locale s
      | None, [] -> Ticks.of_values ~locale f.scale [||]
      | None, guides ->
          let measure t = longest (fun (g, l) -> measure g l t) guides in
          let spacing = longest (fun (g, l) -> spacing g /. l) guides in
          Ticks.choose ~locale ?notation ~spacing ~length:1. ~measure f.scale)
    cx.scales

(* Comparing and formatting *)

let equal_placed p p' =
  Text.equal p.text p'.text
  && Text.Layout.equal p.set p'.set
  && P2.equal p.at p'.at && Bool.equal p.data p'.data
  && Bool.equal p.turned p'.turned

let equal_segs =
  List.equal (fun (p, q) (p', q') -> P2.equal p p' && P2.equal q q')

let equal_element e e' =
  match (e, e') with
  | Text p, Text p' | Label p, Label p' -> equal_placed p p'
  | Line (p, q), Line (p', q') -> P2.equal p p' && P2.equal q q'
  | Rules l, Rules l' | Grid_lines l, Grid_lines l' -> equal_segs l l'
  | Bar b, Bar b' ->
      Box2.equal b.box b'.box && Int.equal b.scale b'.scale
      && Bool.equal b.vertical b'.vertical
  | Swatch s, Swatch s' ->
      Box2.equal s.box s'.box && Int.equal s.scale s'.scale
      && Int.equal s.entry s'.entry
      && Int.equal s.entries s'.entries
      && Float.equal s.u s'.u
  | (Text _ | Label _ | Line _ | Rules _ | Grid_lines _ | Bar _ | Swatch _), _
    ->
      false

(* Guides are compared in layouts of equal resolved figures, where their order
   determines their kinds. *)
let equal g g' =
  Nx.Ptree.Path.equal g.spec.id g'.spec.id
  && equal_side g.spec.side g'.spec.side
  && Float.equal g.length g'.length
  && Option.equal Box2.equal g.bounds g'.bounds
  && Float.equal g.reach g'.reach
  && Float.equal g.least g'.least
  && List.equal equal_element g.elements g'.elements

let pp_box ppf b =
  Format.fprintf ppf "[(%a, %a) (%a, %a)]" Float_print.pp (Box2.minx b)
    Float_print.pp (Box2.miny b) Float_print.pp (Box2.maxx b) Float_print.pp
    (Box2.maxy b)

(* A text and its box are on one line, whatever its length. *)
let pp_placed ppf p =
  let b = Buffer.create 64 in
  let line = Format.formatter_of_buffer b in
  Format.pp_set_geometry line ~max_indent:999_999 ~margin:1_000_000;
  Format.fprintf line "%a@?" Text.pp p.text;
  Format.fprintf ppf "%s%s %a" (Buffer.contents b)
    (if p.turned then " turned" else "")
    pp_box (text_box p)

let pp_element ppf = function
  | Text p -> Format.fprintf ppf "text %a" pp_placed p
  | Label p -> Format.fprintf ppf "label %a" pp_placed p
  | Line (p, q) -> Format.fprintf ppf "line %a" pp_box (Box2.of_pts p q)
  | Rules l -> Format.fprintf ppf "rules %d" (List.length l)
  | Grid_lines l -> Format.fprintf ppf "grid %d" (List.length l)
  | Bar { box; _ } -> Format.fprintf ppf "bar %a" pp_box box
  | Swatch { box; u; _ } ->
      Format.fprintf ppf "swatch %a %a" Float_print.pp u pp_box box

let pp ppf g =
  let kind =
    match g.spec.kind with
    | Axis { part = Ticks _; _ } -> "axis"
    | Axis { part = Header _; _ } -> "header"
    | Axis { part = Scale_title _; _ } -> "scale title"
    | Legend _ -> "legend"
    | Title _ -> "title"
    | Frame -> "frame"
  in
  Format.fprintf ppf "@[<v 2>%s %a %a" kind pp_id g.spec.id pp_side g.spec.side;
  List.iter (Format.fprintf ppf "@,%a" pp_element) g.elements;
  Format.fprintf ppf "@]"
