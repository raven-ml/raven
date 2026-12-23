(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

(* Laying out

   [Rooms] says what the marks ask of a panel's sides, [Blocks] builds the tree
   of panels, grids and guides, and [Tracks] solves its lengths and places its
   guides. [layout] chooses the ticks and breaks the texts: both depend on the
   lengths of the sides, and change the guides' depths, which those lengths
   depend on.

   Once its ticks and rows are frozen and its texts broken, a guide's depth and
   the length it takes do not depend on its side's length, and which legends
   share a band is decided once. So the layout is four solves:
   - without guides;
   - with the guides of the first choice of ticks;
   - with those of the frozen choice, each legend in a band of its own, a
     horizontal one with an entry a row, which gives the shortest sides the
     figure can take; rows wrap and legends share bands there. A text longer
     than its side there breaks, which deepens its guide, so this solve is
     repeated until each text fits or is down to its longest word;
   - with the rows and bands so chosen. A text that this leaves longer than its
     side breaks again.

   Only the last solve holds the figure to its page, and the error of a page too
   small names a size that lays out.

   An inset is laid out in the same way, as a page of its own on its part of a
   panel, once that panel has its box. *)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
module Literal = Hugin_literal.Literal
module Scale = Hugin_kit.Scale
module Ticks = Hugin_kit.Ticks
open Common
open Arrange
open Resolved
open Rooms
open Blocks
open Tracks

let horizontal = Guide.horizontal
let on = Guide.on

(* Sides *)

let side_length hull side = if horizontal side then Box2.w hull else Box2.h hull
let across hull side = if horizontal side then Box2.h hull else Box2.w hull

(* [guide_length em hull g] is the length of the side [g] is laid along: an
   inside legend is set beside a side of its own length. *)
let guide_length em hull (g : Guide.spec) =
  match Guide.inside g with
  | Some _ -> em *. Guide.inside_bar_em
  | None -> side_length hull g.side

(* [axis_rooms asks g length] is the rooms the axis [g] keeps along a side
   [length] long, none for another guide. *)
let axis_rooms asks (g : Guide.spec) length =
  match g.kind with
  | Axis { scale; part = Ticks _; _ } ->
      let axis : Role.axis = if horizontal g.side then X else Y in
      room (asks_on asks scale axis) length
  | Axis _ | Legend _ | Title _ | Frame -> (0., 0.)

(* [axis_side asks g d] is the least length of the side of [g] whose domain
   maps onto [d] points. *)
let axis_side asks (g : Guide.spec) d =
  match g.kind with
  | Axis { scale; part = Ticks _; _ } ->
      let axis : Role.axis = if horizontal g.side then X else Y in
      side_of (asks_on asks scale axis) d
  | Axis _ | Legend _ | Title _ | Frame -> d

(* [axis_image asks hull g length] is the length of the image of the domain
   that the axis [g] shows along its side of [hull], [length] long, none within
   the rounding of the side's place on the page, and [length] for another
   guide. *)
let axis_image asks hull (g : Guide.spec) length =
  match g.kind with
  | Axis { scale; part = Ticks _; _ } ->
      let axis : Role.axis = if horizontal g.side then X else Y in
      let far = if horizontal g.side then Box2.maxx hull else Box2.maxy hull in
      let slack = 4. *. Float.epsilon *. Float.abs far in
      image ~slack (asks_on asks scale axis) length
  | Axis _ | Legend _ | Title _ | Frame -> length

(* Laying out guides *)

(* What a figure is laid out without, to tell what it takes. *)
type part =
  | Ink of id (* Of a mark, past its positions. *)
  | Guides of id
  | Titles of id (* Those of the figure or cell [id]. *)

let equal_part p p' =
  match (p, p') with
  | Ink id, Ink id' | Guides id, Guides id' | Titles id, Titles id' ->
      Nx.Ptree.Path.equal id id'
  | (Ink _ | Guides _ | Titles _), _ -> false

let part_of (g : Guide.spec) =
  match g.kind with
  | Title _ -> Titles g.id
  | Axis _ | Legend _ | Frame -> Guides g.id

(* [less part node] is [node] less its guides that are [part]. *)
let rec less part node =
  let kept g = not (equal_part (part_of g) part) in
  match node with
  | Panel p -> Panel { p with guides = List.filter kept p.guides }
  | Grid g ->
      let cell c = { c with node = less part c.node } in
      let guides = List.filter (fun (_, g) -> kept g) g.guides in
      Grid { g with cells = List.map cell g.cells; guides }

let rec strip = function
  | Panel p -> Panel { p with guides = [] }
  | Grid g ->
      let cell c = { c with node = strip c.node } in
      Grid { g with cells = List.map cell g.cells; guides = [] }

(* [lay cx asks slot node geo] is [node] with its guides laid out beside the
   data areas of [geo], axes keeping the rooms of [asks]. [slot geo x] is the
   specification of the guide [x], the length of its side, the length its rows
   and texts break at, and its band and start if parted. A legend or a title not
   parted takes a band of its own. *)
let lay cx asks slot node geo =
  let bands = ref 0 in
  let one geo x =
    let (spec : Guide.spec), length, wrap, place = slot geo x in
    let across = across geo.hull spec.side in
    let rooms = axis_rooms asks spec length in
    let side = axis_side asks spec in
    let guide = Guide.lay cx spec ~length ~rooms ~side ~across ~wrap in
    let band, start =
      match (place, spec.kind) with
      | Some p, _ -> p
      | None, (Legend _ | Title _) ->
          incr bands;
          (!bands, 0.)
      | None, (Axis _ | Frame) -> (0, 0.)
    in
    { guide = slide start guide; band; start }
  in
  map one node geo

(* Laid-out figures *)

type panel = {
  id : id;
  box : Box2.t;
  domain : Box2.t;
  projection : Coord.projection;
}

(* A figure laid out on its box of the page: the whole of it, or an inset's. *)
type sheet = {
  root : id;
  on : Box2.t;
  panels : (panel * Coord.t) list;
  scales : int list; (* Those its marks read. *)
  frozen : Ticks.t array; (* Per scale of the resolved figure. *)
  guides : Guide.t list; (* On the page, in drawing order. *)
}

type t = {
  resolved : Resolved.t;
  texts : Texts.t; (* Those of its guides and of the marks it drew. *)
  asks : asks; (* On the sides of each scale of the resolved figure. *)
  page : sheet;
  insets : sheet list; (* As they are painted, after the page. *)
  lwarnings : warning list;
}

(* [check guides] raises if figure text of [guides] lacks a glyph, and is the
   warnings of the texts that are not drawn as they are written. *)
let check guides =
  let notes (g : Guide.t) = function
    | Guide.Text p | Label p ->
        if not p.data then Guide.check_mapped g.spec.id p.text p.set;
        List.map (fun flaw -> (g.spec.id, flaw)) (Texts.flaws p.text p.set)
    | Line _ | Rules _ | Grid_lines _ | Bar _ | Swatch _ -> []
  in
  dedupe
    (List.concat_map
       (fun (g : Guide.t) -> List.concat_map (notes g) g.elements)
       guides)

(* [attempt ?without ?at texts asks size r (id, s)] is the sheet of the figure [s]
   of [r], of root [id], at [size], its lower left corner at [at] on the page, by
   default the page's, and the warnings of laying it out. The guides of [without]
   are left out. *)
let attempt ?without ?(at = P2.v 0. 0.) texts asks (size : Size.t)
    (r : Resolved.t) (id, s) =
  let scales = Array.of_list r.scales in
  let cells = Arrange.panels id s in
  let own =
    let reads (F f) =
      List.exists (fun m -> Option.is_some (find_path m.m_pid cells)) f.members
    in
    List.filter
      (fun i -> reads scales.(i))
      (List.init (Array.length scales) Fun.id)
  in
  let root = build r asks scales ~own ~cells id s in
  let root = Option.fold ~none:root ~some:(fun p -> less p root) without in
  let cx = Guide.cx texts scales in
  let em = Theme.size (Texts.theme texts) in
  let unit =
    let of_side : Size.length -> float = function
      | Panels l -> l
      | Page _ -> 0.
    in
    (of_side size.width, of_side size.height)
  in
  let solve ~final node = solve em unit size ~final node in
  (* Ticks are chosen along the image of the domain, the side less its
     rooms. *)
  let lengths spec node geo =
    let add acc (geo, x) =
      let (g : Guide.spec) = spec x in
      let hull = frame geo g in
      let length = guide_length em hull g in
      (g, axis_image asks hull g length) :: acc
    in
    fold (fun acc n geo -> List.fold_left add acc (beside n geo)) [] node geo
  in
  let spec (l : laid) = l.guide.spec in
  let side geo g = guide_length em (frame geo g) g in
  let geo, _ = solve ~final:false (strip root) in
  let cx = Guide.with_ticks (Guide.choose cx (lengths Fun.id root geo)) cx in
  (* The texts of an axis lie along the image of its domain. *)
  let wrap geo g =
    let hull = frame geo g in
    axis_image asks hull g (guide_length em hull g)
  in
  let at_side geo g = (g, side geo g, wrap geo g, None) in
  let laid = lay cx asks at_side root geo in
  let geo, _ = solve ~final:false laid in
  let frozen = Guide.choose cx (lengths spec laid geo) in
  let cx = Guide.with_ticks frozen cx in
  (* With the frozen ticks, every horizontal legend one entry a row and every
     legend and title in a band of its own, a solve gives the shortest sides the
     figure can take. Rows wrap and legends share bands at those lengths, and the
     lengths they then need are what the final solve gives their sides at
     least.

     Each text starts on one line, the least depth it can have. A text that
     passes its side breaks, which deepens its guide and may shorten other sides,
     so the solve is repeated until each text fits or is down to its longest
     word. On one line a text also takes room past the ends of its side, which it
     gives back when it breaks. So it breaks at the length its side has without
     that room, or, if it would fit there, at the length it has with it. The
     length a text breaks at only falls, and its lines change only at the length
     of a run of its words, so the solves end. *)
  let one_line geo l =
    let g = spec l in
    (g, side geo g, (if Guide.breaks cx g then infinity else 0.), None)
  in
  let passes (geo, l) =
    let g = spec l in
    Guide.breaks cx g
    && l.guide.reach > Float.max l.guide.least (side geo g)
    && wrap geo g < l.guide.wrap
  in
  let passed laid geo =
    fold
      (fun any n geo -> any || List.exists passes (beside n geo))
      false laid geo
  in
  let break geo l =
    let g = spec l in
    let wrap = if passes (geo, l) then wrap geo g else l.guide.wrap in
    (g, side geo g, wrap, None)
  in
  let rec shortest laid =
    let geo, _ = solve ~final:false laid in
    if not (passed laid geo) then (laid, geo)
    else
      let clip geo l =
        if passes (geo, l) then { l with guide = Guide.clip l.guide } else l
      in
      let longest, _ = solve ~final:false (map clip laid geo) in
      let geo = if passed laid longest then longest else geo in
      shortest (lay cx asks break laid geo)
  in
  let laid, geo = shortest (lay cx asks one_line laid geo) in
  let rows geo l =
    let g = spec l in
    let wrap = if Guide.breaks cx g then l.guide.wrap else wrap geo g in
    (g, side geo g, wrap, None)
  in
  (* With the rows and bands of those lengths a side is as long or longer, save
     where a panel with an aspect, or one that holds inside legends stacked in
     one place, takes length from another. A text that then passes its side
     breaks again, and each side counts as the shortest it has been: on one
     that the page made longer, legends and titles would share bands that a
     shorter one does not hold. *)
  let again geo l =
    let g, side, wrap, place = break geo l in
    (g, Float.min side l.guide.length, wrap, place)
  in
  let rec final laid =
    let laid = part em laid in
    let geo, page = solve ~final:true laid in
    if passed laid geo then final (lay cx asks again laid geo)
    else (laid, geo, page)
  in
  let laid, geo, page = final (lay cx asks rows laid geo) in
  let place geo l =
    (spec l, side geo (spec l), l.guide.wrap, Some (l.band, l.start))
  in
  let laid = lay cx asks place laid geo in
  let by_tier (g : Guide.t) (g' : Guide.t) =
    Int.compare (Guide.tier g.spec.kind) (Guide.tier g'.spec.kind)
  in
  (* The layout places boxes from the top of the page, in reading order; the
     page has y up. *)
  let on = Box2.v (P2.x at) (P2.y at) (fst page) (snd page) in
  let top = Box2.maxy on in
  let guides =
    List.stable_sort by_tier
      (List.map
         (fun (g, o) ->
           let o = P2.v (P2.x at +. P2.x o) (P2.y o) in
           Guide.flip top (Guide.move o g))
         (placed em laid geo))
  in
  let panel acc n { hull = box; _ } =
    match n with
    | Panel { id; coord; rooms = rx, ry; _ } ->
        let box =
          Box2.v
            (P2.x at +. Box2.minx box)
            (Box2.miny box) (Box2.w box) (Box2.h box)
          |> Guide.flip_box top
        in
        let ax, bx = room rx (Box2.w box) and ay, by = room ry (Box2.h box) in
        let domain =
          Box2.v
            (Box2.minx box +. ax)
            (Box2.miny box +. ay)
            (Float.max 0. (Box2.w box -. ax -. bx))
            (Float.max 0. (Box2.h box -. ay -. by))
        in
        ({ id; box; domain; projection = Coord.project coord box }, coord)
        :: acc
    | Grid _ -> acc
  in
  let notes = check guides in
  (* A panel with an aspect whose domain has length along one side and none
     along the other, which its place on the page holds only within its
     rounding. *)
  let flat acc n { hull = box; _ } =
    match n with
    | Panel { id; ratio = Some _; rooms = rx, ry; _ } ->
        let slack x = 4. *. Float.epsilon *. Float.abs x in
        let w = image ~slack:(slack (Box2.maxx box)) rx (Box2.w box)
        and h = image ~slack:(slack (Box2.maxy box)) ry (Box2.h box) in
        if w = 0. && h > 0. then
          (id, "its aspect leaves the panel no width") :: acc
        else if h = 0. && w > 0. then
          (id, "its aspect leaves the panel no height") :: acc
        else acc
    | Panel { ratio = None; _ } | Grid _ -> acc
  in
  let flats = List.rev (fold flat [] laid geo) in
  let panels = List.rev (fold panel [] laid geo) in
  ({ root = id; on; panels; scales = own; frozen; guides }, flats @ notes)

let extent sheet = (Box2.w sheet.on, Box2.h sheet.on)

(* What takes room: the ink of a mark or a guide, [long] points of it, and the
   text that draws it, if one does. *)
type claim = { long : float; by : part; text : Text.t option }

(* [claim missing g] is what [g] takes of the sides that lack the lengths
   [missing], if it is as much as half of what one lacks. *)
let claim (dw, dh) (g : Guide.t) =
  let bounds = Option.value g.bounds ~default:(Box2.v 0. 0. 0. 0.) in
  let of_side across lacks =
    let along = Bool.equal across (horizontal g.spec.side) in
    let long =
      if Option.is_some (Guide.inside g.spec) then
        if across then Box2.w bounds else Box2.h bounds
      else if along then g.least
      else on (Guide.protrusion g) g.spec.side
    in
    let extent b = if across then Box2.w b else Box2.h b in
    let longer m = function
      | Guide.Text p | Label p ->
          let l = extent (Guide.text_box p) in
          if l > fst m then (l, Some p.text) else m
      | Line _ | Rules _ | Grid_lines _ | Bar _ | Swatch _ -> m
    in
    if lacks > 0. && long >= lacks /. 2. then
      let text = snd (List.fold_left longer (0., None) g.elements) in
      [ { long; by = part_of g.spec; text } ]
    else []
  in
  of_side true dw @ of_side false dh

(* [most texts asks size r fig ~need ~guides] is, if one mark or guide makes [fig] need
   most of what [need] exceeds the page of [size] by, its longest claim. [guides]
   are those that need it. Of a mark's ink, only an ask that binds on the
   shortest side adds to it. Each that has a claim is left out in turn, that of
   the longest first. *)
let most texts asks (size : Size.t) (r : Resolved.t) fig ~need ~guides =
  let missing (w, h) =
    let over (length : Size.length) l =
      match length with Page l' -> l -. l' | Panels _ -> 0.
    in
    (over size.width w, over size.height h)
  in
  let excess need =
    let w, h = missing need in
    w +. h
  in
  let accounts k =
    let asks =
      match k.by with
      | Ink without -> gather ~without texts r (Array.of_list r.scales)
      | Guides _ | Titles _ -> asks
    in
    let left =
      match attempt ~without:k.by texts asks size r fig with
      | sheet, _ -> extent sheet
      | exception Needs (need, _) -> need
    in
    excess left <= excess need /. 2.
  in
  let binding (x, y) =
    let on e =
      let d = flat e in
      binding e.low d @ binding e.high d
    in
    let claim (k : ask) = { long = k.ink; by = Ink k.by; text = k.text } in
    List.map claim (on x @ on y)
  in
  let claims =
    List.concat_map binding (Array.to_list asks)
    @ List.concat_map (claim (missing need)) guides
  in
  let rec first = function
    | [] -> None
    | k :: _ when accounts k -> Some k
    | k :: ks -> first (List.filter (fun k' -> not (equal_part k'.by k.by)) ks)
  in
  first (List.stable_sort (fun k k' -> Float.compare k'.long k.long) claims)

let pp_claim ppf k =
  let pp_text ppf t = Literal.pp ppf (String.concat "\n" (Text.lines t)) in
  match (k.by, k.text) with
  | Titles _, Some t -> Format.fprintf ppf "the title %a" pp_text t
  | (Ink id | Guides id), Some t ->
      Format.fprintf ppf "the text %a of %a" pp_text t pp_id id
  | (Ink id | Guides id | Titles id), None ->
      Format.fprintf ppf "the ink of %a" pp_id id

(* [up x] is the least hundredth of a point, as sizes are named in, that is at
   least [x]. *)
let up x =
  (* The nearest, or the one after it: rounding [x *. 100.] up would take some
     hundredths to the next. At large sizes the products round, and either may
     fall short of [x]; past [max_float / 100], every float is a whole number of
     them. *)
  let n = Float.round (x *. 100.) in
  if not (Float.is_finite n) then x
  else if n /. 100. >= x then n /. 100.
  else Float.max x ((n +. 1.) /. 100.)

(* [fit ?at texts asks size r fig] is [attempt ?at texts asks size r fig], or
   raises naming a size at which [fig] lays out. *)
let fit ?at texts asks (size : Size.t) r ((id, _) as fig) =
  match attempt ?at texts asks size r fig with
  | sheet -> sheet
  | exception Needs (need, guides) ->
      (* The size a figure too small names is one that lays it out. Each named
         size is strictly larger than the one tried, and an attempt whose
         choices of ticks, breaks, rows and bands are those of the attempt
         before lays out at the size that attempt named. So the attempts are at
         most one more than the changes of choice up to the widest need: at most
         three retries over 15,000 random figures. *)
      let rec fits w h =
        (* The size tried is the one named, to the hundredth printed. *)
        let w = up w and h = up h in
        let grown (length : Size.length) l =
          match length with Page _ -> Size.Page l | Panels _ -> length
        in
        let size =
          Size.v ~width:(grown size.width w) ~height:(grown size.height h)
        in
        match attempt texts asks size r fig with
        | _ -> (w, h)
        | exception Needs ((w, h), _) -> fits w h
      in
      let most = most texts asks size r fig ~need ~guides in
      let w, h = fits (fst need) (snd need) in
      let pp_figure ppf =
        if is_page id then Format.pp_print_string ppf "the figure"
        else Format.fprintf ppf "the inset %a" pp_id id
      in
      err "layout" "%t needs %s × %s pt, more than %a%a" pp_figure
        (Float_print.f 2 w) (Float_print.f 2 h) Size.pp size
        (Format.pp_print_option (fun ppf ->
             Format.fprintf ppf ", most for %a" pp_claim))
        most

(* [sheets ?at texts asks size r fig] is the sheet of [fig] and those of the
   insets of its panels, each on its part of its panel's box, with their
   warnings. *)
let rec sheets ?at texts asks size r ((id, s) as fig) =
  let ((sheet, _) as laid) = fit ?at texts asks size r fig in
  let inset (p : panel) (id, part, s) =
    let corner x y = Coord.point p.projection x y in
    let on =
      Box2.of_pts
        (corner (Box2.minx part) (Box2.miny part))
        (corner (Box2.maxx part) (Box2.maxy part))
    in
    let size : Size.t =
      { width = Page (Box2.w on); height = Page (Box2.h on) }
    in
    let at = P2.v (Box2.minx on) (Box2.miny on) in
    let laid, insets = sheets ~at texts asks size r (id, s) in
    laid :: insets
  in
  let of_cell (pid, (c : content)) =
    let cell = Option.get (find_path pid r.cells) in
    let of_panel (p, _) =
      let here (q : Resolved.panel) = Nx.Ptree.Path.equal q.pnid p.id in
      if List.exists here cell.panels then List.concat_map (inset p) c.insets
      else []
    in
    if c.insets = [] then [] else List.concat_map of_panel sheet.panels
  in
  (laid, List.concat_map of_cell (Arrange.panels id s))

let layout ?prev ?(theme = Theme.default) size (r : Resolved.t) =
  let texts = Texts.v ?reused:(Option.map (fun l -> l.texts) prev) theme in
  let asks = gather texts r (Array.of_list r.scales) in
  let (page, notes), insets =
    sheets texts asks size r (Nx.Ptree.Path.root, r.shaped)
  in
  let insets, inset_notes = List.split insets in
  let lwarnings = r.warnings @ dedupe (notes @ List.concat inset_notes) in
  { resolved = r; texts; asks; page; insets; lwarnings }

(* Observing and comparing *)

let sheets l = l.page :: l.insets
let size l = extent l.page
let panels l = List.concat_map (fun s -> List.map fst s.panels) (sheets l)
let warnings l = l.lwarnings
let resolved l = l.resolved
let texts l = l.texts
let theme l = Texts.theme l.texts
let guides l = List.concat_map (fun s -> s.guides) (sheets l)
let rooms l i axis length = room (asks_on l.asks i axis) length

let equal_panel (p, c) (p', c') =
  Nx.Ptree.Path.equal p.id p'.id
  && Box2.equal p.box p'.box
  && Box2.equal p.domain p'.domain
  && Coord.equal c c'

let equal_sheet s s' =
  Box2.equal s.on s'.on
  && List.equal equal_panel s.panels s'.panels
  && Array.length s.frozen = Array.length s'.frozen
  && Array.for_all2 Ticks.equal s.frozen s'.frozen
  && List.equal Guide.equal s.guides s'.guides

let equal l l' =
  Resolved.equal l.resolved l'.resolved
  && Theme.equal (theme l) (theme l')
  && equal_sheet l.page l'.page
  && List.equal equal_sheet l.insets l'.insets
  && List.equal Resolved.equal_warning l.lwarnings l'.lwarnings

(* Formatting *)

let pp_ticks ppf (F f, t) =
  Format.fprintf ppf "@[<hov 2>%S %a%a@ %a@]" f.name Channel.pp_kind f.kind
    (Format.pp_print_option (fun ppf p -> Format.fprintf ppf " in %a" pp_id p))
    (Resolved.panel_of f.key) Ticks.pp t

let pp_sheet scales ppf s =
  List.iter
    (fun (p, c) ->
      Format.fprintf ppf "@,panel %a %a %a" pp_id p.id Guide.pp_box p.box
        Coord.pp c;
      if not (Box2.equal p.domain p.box) then
        Format.fprintf ppf " domain %a" Guide.pp_box p.domain)
    s.panels;
  List.iter (Format.fprintf ppf "@,%a" Guide.pp) s.guides;
  Format.fprintf ppf "@,@[<v 2>ticks";
  List.iter
    (fun i -> Format.fprintf ppf "@,%a" pp_ticks (scales.(i), s.frozen.(i)))
    s.scales;
  Format.fprintf ppf "@]"

let pp ppf l =
  let w, h = size l in
  let pp_sheet = pp_sheet (Array.of_list l.resolved.scales) in
  Format.fprintf ppf "@[<v>layout %a × %a%a" Float_print.pp w Float_print.pp h
    pp_sheet l.page;
  List.iter
    (fun s ->
      Format.fprintf ppf "@,@[<v 2>inset %a %a%a@]" pp_id s.root Guide.pp_box
        s.on pp_sheet s)
    l.insets;
  if l.lwarnings <> [] then begin
    Format.fprintf ppf "@,@[<v 2>warnings";
    List.iter (Format.fprintf ppf "@,%a" pp_warning) l.lwarnings;
    Format.fprintf ppf "@]"
  end;
  Format.fprintf ppf "@]"
