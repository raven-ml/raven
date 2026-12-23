(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

(* Laying out

   [layout] turns a resolved figure into a tree of nodes: a panel per data area,
   a grid per grid and per arrangement of facet panels. Only data areas take
   tracks. Every guide stands on a side of a block, a panel or some cells of a
   grid, along the hull of the block's data areas. The guides on one edge of a
   row or column stack outward in steps:

   {v
   figure titles    past what their own node has beside them
   legends
   header titles    each step is as deep as its deepest guide along the edge,
   headers          so the axis titles and headers of neighbours line up
   axis titles
   axes
   ──────────────── the edge the data areas of a row or column share
   v}

   The legends and figure titles of a grid stand past its cells'. An edge is as
   deep as the node that reaches furthest from it. An inside legend takes no
   step: it lies in the data area of the panel at its place of its node, which
   must hold it.

   A legend is on the smallest node holding the panels it serves. A grid makes
   each gap the protrusions that meet it plus a gap, gives each track what its
   cells and guides need at least, and shares the rest among its tracks by
   weight, so the data areas of a column share their edges and those of a row
   their tops and bottoms.

   Axes, headers and legends need their panel's length, titles their cell's: a
   panel of a fixed aspect lies centred in its cell. Once its ticks and rows are
   frozen and its texts broken, a guide's depth and the length it takes do not
   depend on its side's length, and which legends share a band is decided once.
   So the layout is four solves:
   - without guides;
   - with the guides of the first choice of ticks;
   - with those of the frozen choice, each legend in a band of its own, a
     horizontal one with an entry a row, which gives the shortest sides the
     figure can take; rows wrap and legends share bands there. A text longer
     than its side there breaks, which deepens its guide, so this solve is
     repeated until each text fits or is down to its longest word;
   - with the rows and bands so chosen. A text that this leaves longer than its
     side breaks again. *)

(* An inset is laid out in the same way, as a page of its own on its part of a
   panel, once that panel has its box. *)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
module Literal = Hugin_literal.Literal
module Scale = Hugin_kit.Scale
module Ticks = Hugin_kit.Ticks
open Common
open Figure
open Arrange
open Resolved

let margin_em = 0.5 (* Around the page. *)
let horizontal = Guide.horizontal
let longest = Guide.longest

(* Rooms

   A panel maps the domain of each scale it positions on along a side onto that
   side less a room at each end, which holds the ink of the marks reaching past
   their positions. Ink reaching [ink] points past a position that lies the
   share [at] of the domain's image from an end asks of that end, on a side
   whose domain maps onto [d] points, a room of at least

   {v ink -. (at *. d) v}

   The rooms of a scale's side are the least that meet the asks of every mark
   reading it in every panel, so a scale shared by the panels of a track keeps
   each of its values at one place in each. They depend on the side's length
   alone: data and reaches are read once, before any length is known. *)

type ask = {
  at : float;
  ink : float;
  by : id; (* The mark that draws it. *)
  text : Text.t option; (* The text that draws the ink, if one does. *)
}

(* The asks of the two ends of a side. *)
type ends = { low : ask list; high : ask list }

(* The ends of a scale's sides along x and y, per scale. *)
type asks = (ends * ends) array

let no_asks = { low = []; high = [] }

let asks_on (asks : asks) i (axis : Role.axis) =
  let x, y = asks.(i) in
  match axis with X -> x | Y -> y

(* [room_at l d] is the least room that meets [l] where the domain maps onto [d]
   points, and [rooms_at e d] those of both ends. *)
let room_at l d =
  List.fold_left (fun m k -> Float.max m (k.ink -. (k.at *. d))) 0. l

let rooms_at e d = (room_at e.low d, room_at e.high d)
let with_rooms d (a, b) = if Float.is_finite d then d +. a +. b else d

(* [binding l d] is the asks of [l] that set its room at [d], none where it
   keeps none. *)
let binding l d =
  let a = room_at l d in
  if a > 0. then List.filter (fun k -> k.ink -. (k.at *. d) >= a) l else []

(* Bisecting an image's length to the floats' precision takes at most this many
   halvings over the lengths a figure takes. *)
let length_rounds = 128

(* An image a point longer that lengthens its side by less than this many points
   leaves it as long. *)
let level = 1e-9

(* [flat e] is the longest image at which the side of [e] is shortest. A side is
   as long as its image and its two rooms. As the image grows by a point, each
   room shrinks by the share [at] of the ask that binds there. The side
   shortens where the two shares pass one: two long texts that face each other,
   which a longer image parts faster than it grows. A share only falls as the
   image grows, so that image is bisected. *)
let flat e =
  let share l d =
    List.fold_left (fun m k -> Float.max m k.at) 0. (binding l d)
  in
  let grows d = 1. -. share e.low d -. share e.high d > level in
  let rec go k lo hi =
    let mid = lo +. ((hi -. lo) /. 2.) in
    if k = 0 || mid <= lo || mid >= hi then lo
    else if grows mid then go (k - 1) lo mid
    else go (k - 1) mid hi
  in
  (* One of the two shares is about a half or more, and such an ask binds no
     longer once the image is three times its ink. *)
  let most = List.fold_left (fun m k -> Float.max m k.ink) 0. in
  if grows 0. then 0.
  else go length_rounds 0. (3. *. Float.max (most e.low) (most e.high))

(* [side_of e d] is the least length of a side whose domain maps onto at least
   [d] points. It never decreases with [d]. *)
let side_of e d =
  let d = Float.max d (flat e) in
  with_rooms d (rooms_at e d)

(* [least_side e] is the least length of a side that holds the rooms of [e]. *)
let least_side e = side_of e 0.

(* [room e l] is the least rooms at the low and high ends of a side [l] long that
   meet [e]: those at the longest image [d] with [side_of e d <= l], which
   [side_of] never decreasing lets a bisection find. A side too short for them
   keeps those of the shortest that holds them. *)
let room e l =
  (* Each room only shrinks as the image grows. If both ends of the interval
     give the same rooms, so does every length between them. *)
  let rec go k lo ((a, b) as left) hi ((x, y) as right) =
    let mid = lo +. ((hi -. lo) /. 2.) in
    if (a = x && b = y) || k = 0 || mid <= lo || mid >= hi then left
    else
      let rooms = rooms_at e mid in
      if with_rooms mid rooms <= l then go (k - 1) mid rooms hi right
      else go (k - 1) lo left mid rooms
  in
  let least = flat e in
  let left = rooms_at e least in
  if not (l > with_rooms least left) then left
  else
    let right = rooms_at e l in
    if with_rooms l right <= l then right
    else go length_rounds least left l right

(* [image ~slack asks l] is the length onto which a side [l] long maps its
   domain: none within the rounding of [l] or [slack], as at the least length
   of a domain whose ends both reach an edge. *)
let image ?(slack = 0.) asks l =
  let a, b = room asks l in
  let d = l -. a -. b in
  if d <= Float.max slack (4. *. Float.epsilon *. l) then 0. else d

(* [cover (F f) mine] is the interval of the normalised positions of [f] that
   the values of its member [mine] picks cover, clamped to the domain: their
   hull, with [0.] for a length that starts at it, and the bands of the
   first and last categories of a band scale. *)
let cover (F f) (mine : Common.id * Common.id * int) =
  let mid, pid, j = mine in
  let member m =
    Nx.Ptree.Path.equal m.m_occ.mid mid
    && Nx.Ptree.Path.equal m.m_pid pid
    && m.m_index = j
  in
  let clamp u = Float.max 0. (Float.min 1. u) in
  let span u v =
    if Float.is_nan u || Float.is_nan v then None
    else Some (clamp (Float.min u v), clamp (Float.max u v))
  in
  match (f.kind, List.find_opt member f.members) with
  | _, None -> None
  | Channel.Quantities, Some m -> (
      match m.m_hull with
      | None -> None
      | Some (lo, hi) ->
          let u = Scale.normalize f.scale lo
          and v = Scale.normalize f.scale hi in
          let starts =
            match m.m_imply with Some s -> Scale.sets Zero s | None -> false
          in
          if starts then
            let z = Read.zero f.scale in
            span (Float.min z (Float.min u v)) (Float.max z (Float.max u v))
          else span u v)
  | Channel.Instants, Some m -> (
      match m.m_hull with
      | None -> None
      | Some (lo, hi) ->
          span (Scale.normalize f.scale lo) (Scale.normalize f.scale hi))
  | Channel.Categories, Some _ -> (
      match Scale.band_count f.scale with
      | 0 -> None
      | n ->
          let u = Scale.normalize_index f.scale 0
          and v = Scale.normalize_index f.scale (n - 1)
          and half = Scale.bandwidth f.scale /. 2. in
          span (Float.min u v -. half) (Float.max u v +. half))

let reading mid f =
  try f () with Invalid_argument msg -> err "layout" "%a: %s" pp_id mid msg

(* [front l] is the asks of [l] that bind at some length: those whose ink is
   longer than that of every ask nearer the end. *)
let front l =
  let nearer k k' = Float.compare k.at k'.at in
  let keep (kept, most) k =
    if k.ink > most then (k :: kept, k.ink) else (kept, most)
  in
  fst (List.fold_left keep ([], 0.) (List.sort nearer l))

(* [gather ?without texts r scales] is the asks on the sides of each of
   [scales], those of the figure [r], less those of the mark [without]. A mark
   with a reach asks on each scale its positions read: for its reach past the
   hull of its positions, or for what each row draws past its own. The ink also
   clears half the line drawn on the panel's edge. *)
let gather ?without texts (r : Resolved.t) scales : asks =
  let ctx = { Read.texts; scales; frozen = [||] } in
  let line = Theme.size (Texts.theme texts) *. Guide.rule_em /. 2. in
  let table = Array.make (Array.length scales) (no_asks, no_asks) in
  let add (o : occ) ?text i (axis : Role.axis) (lo, before) (hi, after) =
    let ask at ink l =
      if ink > 0. then { at; ink; by = o.mid; text } :: l else l
    in
    let into e =
      { low = ask lo before e.low; high = ask (1. -. hi) after e.high }
    in
    let x, y = table.(i) in
    table.(i) <- (match axis with X -> (into x, y) | Y -> (x, into y))
  in
  (* [positions o reads f] is [f axis i j] for each position [j] of [o] on data,
     which reads the scale [i] along [axis]. *)
  let positions (o : occ) reads f =
    List.iteri
      (fun j (B b) ->
        match (b.role.use, reads.(j)) with
        | Role.Position { axis; _ }, Some i
          when Option.is_none (Channel.constant b.ch) ->
            f axis i j
        | _ -> ())
      o.mark.bindings
  in
  let proj = Coord.project (Coord.cartesian ()) (Box2.v 0. 0. 1. 1.) in
  let past pid (o : occ) reads reach =
    let rows = Read.reach_rows ctx o.mark ~id:o.mid proj ~warn:ignore reads in
    (* A result that is not finite counts as [0.]. *)
    let longest m row =
      let x = reach row in
      if Float.is_finite x then Float.max m x else m
    in
    let ink = List.fold_left longest 0. rows in
    if ink > 0. then
      positions o reads (fun axis i j ->
          match cover scales.(i) (o.mid, pid, j) with
          | None -> ()
          | Some (lo, hi) -> add o i axis (lo, ink +. line) (hi, ink +. line))
  in
  (* A row is drawn in the unit square, where only its ink's bounds about its
     point are read. A row whose point lies outside the domain draws nothing. *)
  let drawn_row (o : occ) reads rows k u v =
    let row = Rows.select rows [| k |] in
    let ask (b : Box2.t) =
      let text = Option.map (fun t -> t.(0)) (Rows.get row Role.text) in
      positions o reads (fun axis i _ ->
          let at, lo, hi =
            match axis with
            | X -> (u, Box2.minx b, Box2.maxx b)
            | Y -> (v, Box2.miny b, Box2.maxy b)
          in
          add o ?text i axis (at, at -. lo +. line) (at, hi -. at +. line))
    in
    Option.iter ask (Hugin_vg.Picture.bounds (o.mark.draw row))
  in
  let drawn (c : Resolved.cell) (p : Resolved.panel) (o : occ) reads =
    let part = Option.get (find_path o.mid c.parts) in
    let sel =
      match Resolved.mask part p with
      | `None -> None
      | (`All | `Mask _) as mask -> Read.selection o.mark mask
    in
    match sel with
    | None -> ()
    | Some sel ->
        let rows =
          Rows.present
            (Read.rows ctx
               (Read.reader ~whole:true o.mark)
               ~id:o.mid proj ~axes:(None, None) ~domain:(Box2.v 0. 0. 1. 1.)
               ~rooms:(fun _ _ -> (0., 0.))
               ~warn:ignore reads sel)
        in
        let us, vs = Rows.points rows in
        Array.iteri
          (fun k u ->
            let v = vs.(k) in
            if Float.is_finite u && Float.is_finite v then
              drawn_row o reads rows k u v)
          us
  in
  let occ pid c (p : Resolved.panel) (o : occ) =
    let kept =
      match without with
      | Some id -> not (Nx.Ptree.Path.equal id o.mid)
      | None -> true
    in
    match (o.mark.reach, find_path o.mid p.reads) with
    | Some reach, Some reads when kept ->
        reading o.mid (fun () ->
            match reach with
            | Past f -> past pid o reads f
            | Drawn -> drawn c p o reads)
    | _ -> ()
  in
  List.iter
    (fun (pid, (c : Resolved.cell)) ->
      List.iter (fun p -> List.iter (occ pid c p) c.content.occs) c.panels)
    r.cells;
  let front e = { low = front e.low; high = front e.high } in
  Array.map (fun (x, y) -> (front x, front y)) table

(* Nodes *)

(* A node holds guides of type ['g]: their specifications, then the guides each
   pass lays out. *)
type 'g node =
  | Panel of {
      id : id;
      coord : Coord.t;
      ratio : float option;
          (* The height of the image of its y domain over that of its x
             domain. *)
      rooms : ends * ends; (* Of the scales its axes show. *)
      least : float * float; (* Its least width and height, for its rooms. *)
      guides : 'g list;
    }
  | Grid of 'g grid

and 'g grid = {
  id : id;
  widths : float array; (* The weights of its tracks. *)
  heights : float array;
  gap : float; (* In em. *)
  facets : bool; (* Its cells are the panels of one cell's facets. *)
  cells : 'g cell list;
  guides : (int list * 'g) list;
      (* Each with the block of cells it stands beside, by their place. *)
}

and 'g cell = { r0 : int; c0 : int; nr : int; nc : int; node : 'g node }

(* A laid-out guide, in the band of its side and tier counted outward, [start]
   along its side. *)
type laid = { guide : Guide.t; band : int; start : float }

(* [all g] is the block of every cell of [g]. *)
let all g = List.mapi (fun i _ -> i) g.cells
let path id segs = Nx.Ptree.Path.(v (segments id @ segs))

let rec holds node pid =
  match node with
  | Panel p -> Nx.Ptree.Path.equal p.id pid
  | Grid g -> List.exists (fun c -> holds c.node pid) g.cells

(* [fractions c] is where the place [c] lies across and down a box, from [0.]
   at its left or top edge to [1.] at its right or bottom edge. *)
let fractions (c : inside) =
  let across =
    match c with
    | `Top_left | `Left | `Bottom_left -> 0.
    | `Top | `Center | `Bottom -> 0.5
    | `Top_right | `Right | `Bottom_right -> 1.
  and down =
    match c with
    | `Top_left | `Top | `Top_right -> 0.
    | `Left | `Center | `Right -> 0.5
    | `Bottom_left | `Bottom | `Bottom_right -> 1.
  in
  (across, down)

(* [corner_cell c g] is the cell of [g] at its place [c]: of the cells nearest
   that fraction of its rows, the one nearest that fraction of its columns, the
   earlier in reading order of two as near. A cell is at distance [0.] from
   the lines it spans, its edges included, so a wrapped grid's short last row
   stands in for the bottom, and its cell farthest along that row for a
   bottom corner. *)
let corner_cell (c : inside) g =
  let across, down = fractions c in
  let rows = List.fold_left (fun n k -> Int.max n (k.r0 + k.nr)) 0 g.cells
  and cols = List.fold_left (fun n k -> Int.max n (k.c0 + k.nc)) 0 g.cells in
  let off target a n =
    let a = float a and b = float (a + n) in
    if target < a then a -. target else if target > b then target -. b else 0.
  in
  let key k =
    ( off (down *. float rows) k.r0 k.nr,
      off (across *. float cols) k.c0 k.nc,
      k.r0,
      k.c0 )
  in
  let first k k' = if compare (key k') (key k) < 0 then k' else k in
  match g.cells with [] -> None | k :: ks -> Some (List.fold_left first k ks)

(* [cornered c spec node] is [node] with [spec] on its panel at the place
   [c]. *)
let rec cornered c spec node =
  match node with
  | Panel p -> Panel { p with guides = p.guides @ [ spec ] }
  | Grid g -> (
      match corner_cell c g with
      | None -> Grid { g with guides = g.guides @ [ (all g, spec) ] }
      | Some k ->
          let cell k' =
            if k' == k then { k with node = cornered c spec k.node } else k'
          in
          Grid { g with cells = List.map cell g.cells })

(* [attach ~corner pids spec node] is [node] with the guide [spec id] on the
   smallest node [id] of it that holds the panels [pids], or with [corner] on
   that node's panel at that place. *)
let rec attach ?corner pids spec node =
  match node with
  | Panel p -> Panel { p with guides = p.guides @ [ spec p.id ] }
  | Grid g -> (
      match
        List.find_opt (fun c -> List.for_all (holds c.node) pids) g.cells
      with
      | None -> (
          match corner with
          | None -> Grid { g with guides = g.guides @ [ (all g, spec g.id) ] }
          | Some c -> cornered c (spec g.id) node)
      | Some c ->
          let cell c' =
            if c' == c then { c with node = attach ?corner pids spec c.node }
            else c'
          in
          Grid { g with cells = List.map cell g.cells })

(* [fold f acc node geo] folds [f] over the nodes of [node] with their data
   hulls in [geo], the cells of a grid before it. A panel of a fixed aspect may
   be shorter than its [cell]. *)
type geo = { hull : Box2.t; cell : Box2.t; kids : geo list }

let rec fold f acc node geo =
  let acc =
    match node with
    | Panel _ -> acc
    | Grid g ->
        List.fold_left2
          (fun acc c k -> fold f acc c.node k)
          acc g.cells geo.kids
  in
  f acc node geo

(* [beside node geo] is each guide of [node] with the cells it stands beside, as
   laid out in [geo]. *)
let beside node geo =
  match node with
  | Panel p -> List.map (fun g -> (geo, g)) p.guides
  | Grid g ->
      let of_block block =
        match List.filteri (fun i _ -> List.mem i block) geo.kids with
        | [] -> geo
        | k :: ks as kids ->
            (* A grid's guides lie along and beyond its cells. *)
            let cell =
              List.fold_left (fun b k -> Box2.union b k.cell) k.cell ks
            in
            { hull = cell; cell; kids }
      in
      List.map (fun (block, x) -> (of_block block, x)) g.guides

(* [on_panel g] is whether [g] lies along its panel: an axis maps the panel's
   positions, and an inside legend lies in it. Every other guide lies along
   its cell. *)
let on_panel (g : Guide.spec) =
  match g.kind with
  | Axis { part = Ticks _ | Header _; _ } | Frame | Legend _ -> true
  | Axis { part = Scale_title _; _ } | Title _ -> false

(* [frame geo g] is the box [g] stands beside: the data hull across its side,
   and along it the hull or the cell. *)
let frame geo (g : Guide.spec) =
  let h = geo.hull and c = geo.cell in
  if on_panel g then h
  else if horizontal g.side then
    Box2.v (Box2.minx c) (Box2.miny h) (Box2.w c) (Box2.h h)
  else Box2.v (Box2.minx h) (Box2.miny c) (Box2.w h) (Box2.h c)

(* Building nodes *)

(* [units s] is the length of the domain of [s] in units of its transform, or
   one if it spans none. *)
let units (F f) =
  let u = Scale.length f.scale in
  if Float.is_finite u && u > 0. then u else 1.

let default_side : Role.shown -> side = function
  | `Axis Role.X -> `Bottom
  | `Axis Role.Y -> `Left
  | `Header Role.X -> `Top
  | `Header Role.Y | `Legend -> `Right

(* [panel asks scales c p] is the facet panel [p] of a cell holding [c], with
   its axes and headers: explicit, or else the default. *)
let panel asks scales (c : content) p =
  let coord =
    match c.coords with
    | (_, k) :: _ -> k
    | [] -> (
        match List.find_map (fun o -> o.mark.coord) c.occs with
        | Some k -> k
        | None -> Coord.cartesian ())
  in
  let axis (on : Role.shown) =
    Option.bind (shown c p.reads on) (fun i ->
        let (F f) = scales.(i) in
        let explicit (_, g, _) =
          if is_axis g && String.equal g.scale f.name then Some g else None
        in
        let guide =
          match List.find_map explicit c.guides with
          | Some g -> g
          | None ->
              let show =
                match on with
                | `Axis _ -> Coord.axes coord
                | `Header _ | `Legend -> true
              in
              {
                kind = Axis { grid = false };
                scale = f.name;
                side = None;
                ncol = None;
                show;
                title = None;
              }
        in
        let header cat = Guide.Header { cat; title = None } in
        let part =
          match on with
          | `Axis _ -> Some (Guide.Ticks { labelled = true })
          | `Header Role.X -> Option.map header p.pfx
          | `Header Role.Y -> Option.map header p.pfy
          | `Legend -> None
        in
        Option.map
          (fun part ->
            {
              Guide.id = path p.pnid [ Field "axis"; Field f.name ];
              side =
                (match guide.side with
                | Some (#side as s) -> s
                | Some (`Inside _) | None -> default_side on);
              kind = Axis { guide; scale = i; part };
            })
          part)
  in
  let units on =
    Option.fold ~none:1. ~some:(fun i -> units scales.(i)) (shown c p.reads on)
  in
  let (Coord.Cartesian { aspect; _ }) = coord in
  let ratio =
    Option.map
      (fun k -> k *. units (`Axis Role.Y) /. units (`Axis Role.X))
      aspect
  in
  let guides =
    List.filter_map axis
      [ `Axis Role.X; `Axis Role.Y; `Header Role.X; `Header Role.Y ]
  in
  (* A frame draws the axis line of each side that shows no axis, so that each
     side draws one line. *)
  let frames =
    match c.frames with
    | [] -> []
    | id :: _ ->
        let shown side =
          List.exists
            (fun (g : Guide.spec) ->
              equal_side g.side side
              &&
              match g.kind with
              | Axis { guide = { show = true; _ }; part = Ticks _; _ } -> true
              | Axis _ | Legend _ | Title _ | Frame -> false)
            guides
        in
        List.filter_map
          (fun side ->
            if shown side then None else Some { Guide.id; side; kind = Frame })
          [ `Bottom; `Left; `Top; `Right ]
  in
  let on axis =
    Option.fold ~none:no_asks
      ~some:(fun i -> asks_on asks i axis)
      (shown c p.reads (`Axis axis))
  in
  (* The least length along [axis] holds the rooms of every scale a position
     there reads. *)
  let least (axis : Role.axis) =
    let of_occ m (o : occ) =
      match find_path o.mid p.reads with
      | None -> m
      | Some reads ->
          List.fold_left Float.max m
            (List.mapi
               (fun j (B b) ->
                 match (b.role.use, reads.(j)) with
                 | Role.Position { axis = a; _ }, Some i when a = axis ->
                     least_side (asks_on asks i axis)
                 | _ -> 0.)
               o.mark.bindings)
    in
    List.fold_left of_occ 0. c.occs
  in
  let rooms = (on Role.X, on Role.Y) and least = (least Role.X, least Role.Y) in
  Panel { id = p.pnid; coord; ratio; rooms; least; guides = guides @ frames }

(* [content r scales pid c] is the panel of the cell [pid], or the grid of its
   facet panels: one column per category of its fx scale and one row per
   category of its fy scale, or rows of [wrap] panels. *)
let content (r : Resolved.t) asks scales pid c =
  let cell = Option.get (find_path pid r.cells) in
  match cell.panels with
  | [ p ] when Nx.Ptree.Path.equal p.pnid pid -> panel asks scales c p
  | ps ->
      let scale i = Option.map (fun i -> scales.(i)) i in
      let count i =
        match scale i with
        | Some (F { kind = Channel.Categories; scale; _ }) ->
            Scale.band_count scale
        | Some (F { kind = Channel.Quantities | Channel.Instants; _ }) | None ->
            0
      in
      let nx = max 1 (count cell.fx) and ny = max 1 (count cell.fy) in
      let pos = Option.value ~default:0 in
      let ncols, nrows, at =
        match scale cell.fx with
        | Some (F { kind = Channel.Categories; scale; _ })
          when Option.is_some (Scale.wrap scale) ->
            let w = min (Option.get (Scale.wrap scale)) nx in
            (w, (nx + w - 1) / w, fun p -> (pos p.pfx / w, pos p.pfx mod w))
        | _ -> (nx, ny, fun p -> (pos p.pfy, pos p.pfx))
      in
      let cell p =
        let r0, c0 = at p in
        { r0; c0; nr = 1; nc = 1; node = panel asks scales c p }
      in
      let widths = Array.make ncols 1. and heights = Array.make nrows 1. in
      Grid
        {
          id = pid;
          widths;
          heights;
          gap = 1.;
          facets = true;
          cells = List.map cell ps;
          guides = [];
        }

let weights n = function None -> Array.make n 1. | Some ws -> Array.of_list ws

(* [of_shaped ~whole r asks scales id s] is the node of [s], titled by its figure
   titles, the innermost first. [whole] is whether [s] is the whole figure, or
   its only cell. *)
let rec of_shaped ~whole r asks scales id s =
  let titles =
    List.rev_map
      (fun (align, text) ->
        { Guide.id; side = `Top; kind = Title { align; text; whole } })
      s.titles
  in
  match s.body with
  | Single c -> (
      match content r asks scales id c with
      | Panel p -> Panel { p with guides = p.guides @ titles }
      | Grid g -> Grid { g with guides = List.map (fun t -> (all g, t)) titles }
      )
  | Arr a ->
      let whole = whole && List.compare_length_with a.cells 1 = 0 in
      let cell (c : Arrange.cell) =
        let node = of_shaped ~whole r asks scales c.cid c.s in
        { r0 = c.row; c0 = c.col; nr = c.rows; nc = c.cols; node }
      in
      let widths = weights a.ncols a.widths in
      let heights = weights a.nrows a.heights in
      let cells = List.map cell a.cells in
      let block = List.mapi (fun i _ -> i) cells in
      Grid
        {
          id;
          widths;
          heights;
          gap = a.gap;
          facets = false;
          cells;
          guides = List.map (fun t -> (block, t)) titles;
        }

(* [shows g] is the scale, side and category of [g] if it is a shown axis or
   header. *)
let shows (g : Guide.spec) =
  match g.kind with
  | Axis { guide = { show = true; _ }; scale; part = Ticks _ } ->
      Some (scale, g.side, None)
  | Axis { guide = { show = true; _ }; scale; part = Header { cat; _ } } ->
      Some (scale, g.side, Some cat)
  | Axis _ | Legend _ | Title _ | Frame -> None

(* [labelled node] is [node] with each axis of a panel unlabelled, and each
   header dropped, where the next cell on its side holds a panel showing it. *)
let rec labelled = function
  | Panel _ as n -> n
  | Grid g ->
      let cells =
        List.map (fun c -> { c with node = labelled c.node }) g.cells
      in
      let next c c' (side : side) =
        match side with
        | `Bottom -> c'.c0 = c.c0 && c'.nc = c.nc && c'.r0 = c.r0 + c.nr
        | `Top -> c'.c0 = c.c0 && c'.nc = c.nc && c'.r0 + c'.nr = c.r0
        | `Left -> c'.r0 = c.r0 && c'.nr = c.nr && c'.c0 + c'.nc = c.c0
        | `Right -> c'.r0 = c.r0 && c'.nr = c.nr && c'.c0 = c.c0 + c.nc
      in
      let beside c (g : Guide.spec) =
        let same g' = Option.is_some (shows g) && shows g' = shows g in
        List.exists
          (fun c' ->
            next c c' g.side
            &&
            match c'.node with
            | Panel p -> List.exists same p.guides
            | Grid _ -> false)
          cells
      in
      let relabel c (g : Guide.spec) =
        match g.kind with
        | Axis ({ part = Ticks _; _ } as a) when beside c g ->
            Some
              {
                g with
                kind = Axis { a with part = Ticks { labelled = false } };
              }
        | Axis { part = Header _; _ } when beside c g -> None
        | Axis _ | Legend _ | Title _ | Frame -> Some g
      in
      let cell c =
        match c.node with
        | Panel p ->
            {
              c with
              node =
                Panel { p with guides = List.filter_map (relabel c) p.guides };
            }
        | Grid _ -> c
      in
      Grid { g with cells = List.map cell cells }

(* Runs

   An axis or header shared by neighbours is titled once. A run is the cells of
   a written grid that follow one another along an edge and label one scale on
   it; the panels of a facet are one cell. Its title stands beside the hull of
   the run, along the panels it titles and no other. A header on the left or
   right reads its title itself.

   A title keeps within its run, so two can only meet where a run of columns and
   a run of rows cross. Rows without a title end there, which leaves nothing
   out: at most a note of ticks yet to be chosen is given on each side.
   Otherwise the columns end, as an upright title reads easily twice:

   {v
       ┌───┐   ┌───┐
       │   │   │   │
       └───┘   └───┘
     y   x   y   x      the second y stands between the columns
       ┌───┐   ┌───┐
       │   │   │   │
       └───┘   └───┘
             x          nothing crosses the last one
   v} *)

(* [edge side c] is the edge of its grid that [side] of the cell [c] lies on, and
   [reach side c] where it starts and ends along it. *)
let edge (side : side) c =
  match side with
  | `Left -> c.c0
  | `Right -> c.c0 + c.nc
  | `Top -> c.r0
  | `Bottom -> c.r0 + c.nr

let reach (side : side) c =
  if horizontal side then (c.c0, c.c0 + c.nc) else (c.r0, c.r0 + c.nr)

(* [runs titled g] is the runs of the written grid [g]: the scale, side and kind
   they label, and each axis or header labelling them, with its cell, the cell's
   index and the panel of a facet it is on. [titled k] is [true] iff the runs of
   [k] are titled, by an axis or by channels. *)
let runs titled g =
  let labels i c =
    let add k acc (s : Guide.spec) =
      match (s.kind, shows s) with
      | Axis { part = Ticks { labelled = false }; _ }, _ -> acc
      | Axis { guide; _ }, Some (scale, side, cat) ->
          ((scale, side, Option.is_some cat), (i, c, guide, k)) :: acc
      | _ -> acc
    in
    let panel (k, acc) = function
      | Panel p -> (k + 1, List.fold_left (add k) acc p.guides)
      | Grid _ -> (k + 1, acc)
    in
    match c.node with
    | Panel _ -> snd (panel (0, []) c.node)
    | Grid { facets = true; cells; _ } ->
        snd (List.fold_left (fun a c -> panel a c.node) (0, []) cells)
    | Grid _ -> []
  in
  let labels = List.rev (List.concat (List.mapi labels g.cells)) in
  let of_key ends ((_, side, _) as key) =
    let place (_, c, _, _) = (edge side c, reach side c) in
    let follows (i, c, _, _) (j, c', _, _) =
      let line = edge side c and stop = snd (reach side c) in
      i = j
      || line = edge side c'
         && stop = fst (reach side c')
         && not (ends key line stop)
    in
    let add runs x =
      match runs with
      | (last :: _ as run) :: rest when follows last x -> (x :: run) :: rest
      | _ -> [ x ] :: runs
    in
    List.filter_map (fun (k, x) -> if k = key then Some x else None) labels
    |> List.stable_sort (fun a b -> compare (place a) (place b))
    |> List.fold_left add []
    |> List.rev_map (fun run -> (key, List.rev run))
  in
  let keys = List.sort_uniq compare (List.map fst labels) in
  let whole = List.concat_map (of_key (fun _ _ _ -> false)) keys in
  (* [ends key line stop] is [true] iff a run of [key] on the edge [line] ends at
     the edge [stop], as another crosses it there. *)
  let ends ((_, side, _) as key) line stop =
    let crosses (((_, side', _) as key'), run) =
      let some p = List.exists (fun (_, c, _, _) -> p c) run in
      let rows = if horizontal side then key' else key in
      horizontal side <> horizontal side'
      && horizontal side = titled rows
      && some (fun c -> edge side' c = stop)
      && some (fun c -> fst (reach side' c) < line)
      && some (fun c -> line < snd (reach side' c))
    in
    List.exists crosses whole
  in
  List.concat_map (of_key ends) keys

(* [written node scale side] is the titles that the axes of [scale] written on
   [side] of the panels of [node] set, labelled or not. *)
let rec written node scale side =
  match node with
  | Grid g -> List.concat_map (fun c -> written c.node scale side) g.cells
  | Panel p ->
      List.filter_map
        (fun (g : Guide.spec) ->
          match g.kind with
          | Axis { guide; scale = s; part = Ticks _ | Header _ }
            when s = scale && equal_side g.side side ->
              guide.title
          | _ -> None)
        p.guides

(* [retitle f node] is [node] with the kind [k] of each guide of its panels
   replaced by [f side k]. *)
let rec retitle f = function
  | Panel p ->
      let guide (g : Guide.spec) = { g with kind = f g.side g.kind } in
      Panel { p with guides = List.map guide p.guides }
  | Grid g ->
      let cell c = { c with node = retitle f c.node } in
      Grid { g with cells = List.map cell g.cells }

(* [titled scales node] is [node] with the title of each of its runs: in its
   headers on the left or right, and otherwise on the cell that is a run by
   itself, or beside the cells of one that has several. *)
let rec titled scales node =
  match node with
  | Panel _ | Grid { facets = true; _ } -> node
  | Grid g ->
      let cell c = { c with node = titled scales c.node } in
      let g = { g with cells = List.map cell g.cells } in
      let title g ((scale, side, headers), run) =
        let (F f) = scales.(scale) in
        let titles = written (Grid g) scale side in
        let spec id guides =
          let part = Guide.Scale_title { headers; titles } in
          {
            Guide.id = path id [ Field "axis"; Field f.name ];
            side;
            kind = Axis { guide = List.hd guides; scale; part };
          }
        in
        let read side' : Guide.kind -> Guide.kind = function
          | Axis ({ scale = s; part = Header h; _ } as a)
            when s = scale && equal_side side' side ->
              Axis { a with part = Header { h with title = Some titles } }
          | k -> k
        in
        let cells =
          List.sort_uniq compare (List.map (fun (i, _, _, _) -> i) run)
        in
        let guides = List.map (fun (_, _, g, _) -> g) run in
        let on_cell i =
          let panels = List.map (fun (_, _, _, k) -> k) run in
          let node = function
            | Panel p ->
                Panel { p with guides = p.guides @ [ spec p.id guides ] }
            | Grid f ->
                Grid
                  { f with guides = f.guides @ [ (panels, spec f.id guides) ] }
          in
          let cell j c = if i = j then { c with node = node c.node } else c in
          { g with cells = List.mapi cell g.cells }
        in
        match cells with
        | _ when headers && not (horizontal side) ->
            let cell i c =
              if List.mem i cells then { c with node = retitle read c.node }
              else c
            in
            { g with cells = List.mapi cell g.cells }
        | [ i ] -> on_cell i
        | block -> { g with guides = g.guides @ [ (block, spec g.id guides) ] }
      in
      let titled (scale, side, headers) =
        (not headers)
        && Guide.has_title scales.(scale) (written (Grid g) scale side)
      in
      Grid (List.fold_left title g (runs titled g))

(* [is_page id] is [true] iff the figure of root [id] is no inset. *)
let is_page id = Nx.Ptree.Path.equal id Nx.Ptree.Path.root

(* [build r asks scales ~own ~cells id s] is the node of the figure [s] of [r], of
   root [id] and cells [cells], which reads the scales [own], in a grid of one cell, which gives a panel
   at the root the data area of [Size.panels]. A written legend is on the
   smallest node holding the cells it is written in, and a scale with none has
   one on the smallest node holding the panels its keyed readers lie in, hidden
   if none is keyed: its ticks are still those of a guide there. A categorical
   legend whose readers each have the data of a position channel of their mark,
   whose axis is shown in their panels, is left out: the axis names its
   categories. A written one is kept. An inset's title is set as a cell's. *)
let build (r : Resolved.t) asks scales ~own ~cells id s =
  let root =
    let node = of_shaped ~whole:(is_page id) r asks scales id s in
    let one = [| 1. |] in
    Grid
      {
        id;
        widths = one;
        heights = one;
        gap = 0.;
        facets = false;
        cells = [ { r0 = 0; c0 = 0; nr = 1; nc = 1; node } ];
        guides = [];
      }
  in
  let rec shown acc = function
    | Grid g -> List.fold_left (fun acc c -> shown acc c.node) acc g.cells
    | Panel p ->
        List.filter_map
          (fun g -> Option.map (fun (s, _, _) -> (s, p.id)) (shows g))
          p.guides
        @ acc
  in
  let shown = shown [] root in
  let panels pid =
    match find_path pid r.cells with
    | Some c -> List.map (fun p -> p.pnid) c.panels
    | None -> [ pid ]
  in
  let on_axis pid i =
    List.exists (fun (s, p) -> s = i && Nx.Ptree.Path.equal pid p) shown
  in
  (* Each written legend with the cells it is written in and whether a mark lies
     in one of them. *)
  let written =
    let add acc (pid, (id, g, key), marks) =
      match find_path id acc with
      | None -> acc @ [ (id, (g, key, [ pid ], marks)) ]
      | Some (_, _, pids, marks') ->
          let v = (g, key, pids @ [ pid ], marks || marks') in
          List.map
            (fun (id', v') ->
              (id', if Nx.Ptree.Path.equal id id' then v else v'))
            acc
    in
    List.concat_map
      (fun (pid, (c : content)) ->
        let first acc ((_, (g : guide), key) as l) =
          let same (_, (g' : guide), key') =
            String.equal g.scale g'.scale && equal_key key key'
          in
          if is_axis g || List.exists same acc then acc else l :: acc
        in
        List.fold_left first [] c.guides
        |> List.rev_map (fun g -> (pid, g, c.occs <> [])))
      cells
    |> List.fold_left add [] |> List.map snd
  in
  (* [named pids m] is [true] iff a position channel of the mark of [m], with
     the data of [m], reads a scale shown by an axis in each of the panels
     [pids] that [m] lies in. *)
  let named pids m =
    let position j (B b) =
      match (b.role.use, Channel.data b.ch) with
      | Role.Position _, Some d
        when Option.is_some
               (Channel.equal_lift d.Channel.lift m.m_d.Channel.lift) ->
          Some j
      | _ -> None
    in
    let positions =
      List.filter_map Fun.id (List.mapi position m.m_occ.mark.bindings)
    in
    let shows (p : Resolved.panel) =
      match find_path m.m_occ.mid p.reads with
      | None -> false
      | Some reads ->
          List.exists
            (fun j -> Option.fold ~none:false ~some:(on_axis p.pnid) reads.(j))
            positions
    in
    let cell = Option.get (find_path m.m_pid r.cells) in
    List.for_all
      (fun (p : Resolved.panel) ->
        (not (List.exists (Nx.Ptree.Path.equal p.pnid) pids)) || shows p)
      cell.panels
  in
  let legends tree i =
    let (F f) = scales.(i) in
    let readers =
      List.filter (fun m -> Role.shown_on m.m_use = Some `Legend) f.members
    in
    let readers =
      if f.legend then List.filter (fun m -> m.m_keyed) readers else readers
    in
    let kind =
      match f.kind with
      | Channel.Quantities -> "num"
      | Channel.Instants -> "time"
      | Channel.Categories -> "cat"
    in
    let stand tree (guide : guide) ~default pids =
      let place = Option.value guide.side ~default in
      let spec id =
        {
          Guide.id = path id [ Field "legend"; Field f.name; Field kind ];
          side = (match place with #side as s -> s | `Inside _ -> `Right);
          kind = Legend { guide = { guide with side = Some place }; scale = i };
        }
      in
      let corner = match place with `Inside c -> Some c | #side -> None in
      attach ?corner pids spec tree
    in
    let mine ((g : guide), key, _, _) =
      String.equal g.scale f.name && equal_key key f.key && listed (F f)
    in
    match List.filter mine written with
    | _ :: _ as written ->
        (* Alone in its cells, a legend is what they show. *)
        List.fold_left
          (fun tree (guide, _, pids, marks) ->
            let default = if marks then `Right else `Inside `Top_left in
            stand tree guide ~default (List.concat_map panels pids))
          tree written
    | [] ->
        let pids =
          match panel_of f.key with
          | Some p -> [ p ]
          | None -> List.concat_map (fun m -> panels m.m_pid) readers
        in
        let named () =
          match f.kind with
          | Channel.Categories -> List.for_all (named pids) readers
          | Channel.Quantities | Channel.Instants -> false
        in
        if readers = [] || named () then tree
        else
          let guide =
            {
              kind = Legend;
              scale = f.name;
              side = None;
              ncol = None;
              show = f.legend;
              title = None;
            }
          in
          stand tree guide ~default:`Right pids
  in
  List.fold_left legends (titled scales (labelled root)) own

(* Edges

   The data areas of a column share a left and a right edge, and those of a row
   a top and a bottom one; the sides of a grid lie on the edges of the cell that
   holds it. The guides on an edge stand outward from it. The titles of axes, the
   headers and their titles line up along the whole edge in steps, each from
   where the one before ends, whichever node they are on. A legend or a figure
   title stands by what it serves, past the guides beside that alone; those of a
   grid stand past its cells'. *)

let on (p : Guide.sides) : side -> float = function
  | `Left -> p.left
  | `Right -> p.right
  | `Top -> p.top
  | `Bottom -> p.bottom

(* [along g] is the interval along its side that [g] covers. *)
let along (g : Guide.t) =
  let b = Option.get g.bounds in
  if horizontal g.spec.side then (Box2.minx b, Box2.maxx b)
  else (Box2.miny b, Box2.maxy b)

(* [slide a g] is [g] moved [a] along its side. *)
let slide a (g : Guide.t) =
  if a = 0. then g
  else Guide.move (if horizontal g.spec.side then P2.v a 0. else P2.v 0. a) g

(* [stacked l] is [true] iff [l] has bounds and stands beyond its side: an
   inside legend takes no step and protrudes nowhere. *)
let stacked (l : laid) =
  Option.is_some l.guide.bounds && Option.is_none (Guide.inside l.guide.spec)

(* The guides on an edge: the depth of each step that the axes, the headers and
   their titles share along it, how far the guides on the adjacent sides reach
   past its ends, the first step that clears that, and the legends and titles
   that stand past those of their own node. *)
type edge = { steps : float array; past : float; from : int; piles : pile list }

(* The legends or the titles of a node on an edge: their step, their depth and
   what the node has under them. *)
and pile = { step : int; depth : float; under : edge }

let bare = { steps = [||]; past = 0.; from = max_int; piles = [] }

let join a b =
  let n = Array.length a.steps and m = Array.length b.steps in
  let at e n i = if i < n then e.steps.(i) else 0. in
  {
    steps = Array.init (Int.max n m) (fun i -> Float.max (at a n i) (at b m i));
    past = Float.max a.past b.past;
    from = Int.min a.from b.from;
    piles = a.piles @ b.piles;
  }

(* [cleared e k d] is [d], or where the step [k] of [e] clears its corners if
   that is further. *)
let cleared e k d = if e.from <= k then Float.max d e.past else d

(* [offset k e] is where the shared step [k] of [e] starts, each step after the
   one before. *)
let offset k e =
  let d = ref 0. in
  for i = 0 to k do
    d := cleared e i !d;
    if i < k && i < Array.length e.steps then d := !d +. e.steps.(i)
  done;
  !d

(* [lined whole short k] is where the shared step [k] of the edge [whole] starts
   from a node that lies [short] inside it. Axes stand on the node. *)
let lined whole short k = if k = 0 then 0. else offset k whole +. short

(* [reach whole short floor e] is how far the guides [e] of a node that lies
   [short] inside the edge [whole] reach from the node, their legends and titles
   standing at [floor] or further. *)
let rec reach whole short floor e =
  let d = ref 0. in
  Array.iteri
    (fun i l -> if l > 0. then d := Float.max !d (lined whole short i +. l))
    e.steps;
  let past d p =
    let under = Float.max floor (reach whole short floor p.under) in
    Float.max d (cleared whole p.step under +. p.depth)
  in
  List.fold_left past !d e.piles

let protrudes e = Float.max (reach e 0. 0. e) e.past

(* [raised shared e] is [e] with its legends and titles past [shared] too. *)
let rec raised shared e =
  let pile p = { p with under = join shared (raised shared p.under) } in
  { e with piles = List.map pile e.piles }

(* [below k e] is what lies under the step [k] of a node whose guides are [e]. *)
let rec below k e =
  match e.piles with [ p ] when p.step >= k -> below k p.under | _ -> e

(* The edges of a node, per column and row, and of its cells. *)
type edges = {
  level : int;
  lefts : edge array;
  rights : edge array;
  tops : edge array;
  bottoms : edge array;
  inner : edges list;
}

let sides : side list = [ `Left; `Right; `Top; `Bottom ]

let of_side e : side -> edge array = function
  | `Left -> e.lefts
  | `Right -> e.rights
  | `Top -> e.tops
  | `Bottom -> e.bottoms

(* [track (c0, c1, r0, r1) side] is the track on whose edge [side] of the cells
   from column [c0] to [c1] and row [r0] to [r1] lies. *)
let track (c0, c1, r0, r1) : side -> int = function
  | `Left -> c0
  | `Right -> c1
  | `Top -> r0
  | `Bottom -> r1

let covers c = (c.c0, c.c0 + c.nc - 1, c.r0, c.r0 + c.nr - 1)

(* [outer e side] is the edge that [side] of the whole node of [e] lies on. *)
let outer e side =
  let a = of_side e side in
  match (side, Array.length a) with
  | _, 0 -> bare
  | (`Left | `Top), _ -> a.(0)
  | (`Right | `Bottom), n -> a.(n - 1)

(* [standing node] is the guides of [node], each with the tracks it covers. *)
let standing node =
  match node with
  | Panel p -> List.map (fun g -> ((0, 0, 0, 0), g)) p.guides
  | Grid g ->
      let cells = Array.of_list (List.map covers g.cells) in
      let join (c0, c1, r0, r1) (c0', c1', r0', r1') =
        (Int.min c0 c0', Int.max c1 c1', Int.min r0 r0', Int.max r1 r1')
      in
      let of_block = function
        | [] -> (0, Array.length g.widths - 1, 0, Array.length g.heights - 1)
        | i :: is -> List.fold_left (fun t i -> join t cells.(i)) cells.(i) is
      in
      List.map (fun (block, x) -> (of_block block, x)) g.guides

(* [step level g] is the step of the guide [g] of a node of [level]: axes,
   headers and their titles share theirs along an edge. *)
let step level (g : Guide.spec) =
  let tier = Guide.tier g.kind in
  if tier < Guide.legend_tier then tier else (level * Guide.tiers) + tier

(* [within guides x] is how deep the bands of the step of [x] before its own
   are, and how deep all are, among the guides of its node. *)
let within guides (at, (l : laid)) =
  let side = l.guide.spec.side in
  let depths = Hashtbl.create 4 in
  List.iter
    (fun (at', (m : laid)) ->
      if
        stacked m
        && equal_side m.guide.spec.side side
        && track at' side = track at side
        && Guide.tier m.guide.spec.kind = Guide.tier l.guide.spec.kind
      then
        let d = on (Guide.protrusion m.guide) side in
        let d' = Option.value (Hashtbl.find_opt depths m.band) ~default:0. in
        Hashtbl.replace depths m.band (Float.max d d'))
    guides;
  Hashtbl.fold
    (fun band d (before, all) ->
      ((if band < l.band then before +. d else before), all +. d))
    depths (0., 0.)

(* [clears node level x] is the step of the guide [x] of [node] if it clears what
   reaches past the corners, and [max_int] otherwise. A guide beside several
   cells lies over their corners, and so does a title along the cell of a panel
   of a fixed aspect, and the labels at the ends of a bar. *)
let clears node level (_, (l : laid)) =
  let k = step level l.guide.spec in
  let over =
    match node with
    | Grid _ -> true
    | Panel { ratio; _ } ->
        (Option.is_some ratio && not (on_panel l.guide.spec))
        || (horizontal l.guide.spec.side && Guide.is_bar l.guide)
  in
  if k > 0 && over then k else max_int

(* [takes node level guides x] is what the axis, header or title of either [x],
   among [guides] of [node], takes of the edge it stands on. *)
let takes node level guides ((_, (l : laid)) as x) =
  let k = step level l.guide.spec in
  let steps = Array.make (k + 1) 0. in
  steps.(k) <- snd (within guides x);
  { bare with steps; from = clears node level x }

(* [over_cells node level guides tracks side] is what the axes, headers and
   titles of either among [guides] of [node] take of the edge [side] of its cells
   of [tracks]. *)
let over_cells node level guides tracks side =
  let c0, c1, r0, r1 = tracks in
  let over (((c0', c1', r0', r1') as at), (l : laid)) =
    stacked l
    && equal_side l.guide.spec.side side
    && track at side = track tracks side
    && Guide.tier l.guide.spec.kind < Guide.legend_tier
    &&
    if horizontal side then c0' <= c1 && c0 <= c1' else r0' <= r1 && r0 <= r1'
  in
  List.fold_left
    (fun acc x -> if over x then join acc (takes node level guides x) else acc)
    bare guides

(* [edges node] is the edges of [node]. *)
let rec edges node =
  let nc, nr, inner =
    match node with
    | Panel _ -> (1, 1, [])
    | Grid g ->
        ( Array.length g.widths,
          Array.length g.heights,
          List.map (fun c -> edges c.node) g.cells )
  in
  let level =
    match node with
    | Panel _ -> 0
    | Grid _ -> List.fold_left (fun l e -> Int.max l (e.level + 1)) 1 inner
  in
  let cols () = Array.make nc bare and rows () = Array.make nr bare in
  let e =
    {
      level;
      lefts = cols ();
      rights = cols ();
      tops = rows ();
      bottoms = rows ();
      inner;
    }
  in
  let add at side x =
    let a = of_side e side and k = track at side in
    if k >= 0 && k < Array.length a then a.(k) <- join a.(k) x
  in
  let guides = List.filter (fun (_, l) -> stacked l) (standing node) in
  (match node with
  | Panel _ -> ()
  | Grid g ->
      List.iter2
        (fun c i ->
          let at = covers c in
          let on side =
            match outer i side with
            | { piles = []; _ } as e -> e
            | e -> raised (over_cells node level guides at side) e
          in
          List.iter (fun s -> add at s (on s)) sides)
        g.cells inner);
  List.iter
    (fun ((at, (l : laid)) as x) ->
      let side = l.guide.spec.side and p = Guide.protrusion l.guide in
      if Guide.tier l.guide.spec.kind < Guide.legend_tier then
        add at side (takes node level guides x);
      List.iter
        (fun s ->
          if not (equal_side s side) then add at s { bare with past = on p s })
        sides)
    guides;
  (* The legends of an edge, then the titles, stand on all the node has there. *)
  let pile tier side k under =
    let on (at, (l : laid)) =
      Guide.tier l.guide.spec.kind = tier
      && equal_side l.guide.spec.side side
      && track at side = k
    in
    match List.filter on guides with
    | [] -> under
    | ((_, l) as x) :: _ as xs ->
        let clear from x = Int.min from (clears node level x) in
        let step = step level l.guide.spec and depth = snd (within guides x) in
        let from = List.fold_left clear under.from xs in
        { under with from; piles = [ { step; depth; under } ] }
  in
  List.iter
    (fun tier ->
      List.iter
        (fun side ->
          let a = of_side e side in
          Array.iteri (fun k under -> a.(k) <- pile tier side k under) a)
        sides)
    [ Guide.legend_tier; Guide.title_tier ];
  e

(* [part em node] is [node] with the legends of each side following one another
   along it, a gap apart, in the first band that holds them, those inside one
   place of a panel in one column, and the titles of a figure sharing a band
   where they lie apart. Decided at the shortest lengths a figure can take, what
   fits a side still fits it when it grows. *)
let rec part em node =
  let gap = em *. Guide.gap_em in
  let put placed (at, (l : laid)) =
    let spec = l.guide.spec in
    let mates b =
      List.filter_map
        (fun (at', (m : laid)) ->
          if
            m.band = b && at' = at
            && Option.is_some m.guide.bounds
            && equal_side m.guide.spec.side spec.side
            && Guide.tier m.guide.spec.kind = Guide.tier spec.kind
            && Guide.inside m.guide.spec = Guide.inside spec
          then Some (along m.guide)
          else None)
        placed
    in
    let rec first b =
      match (spec.kind, mates b) with
      | (Axis _ | Frame), _ | _, [] -> (b, 0.)
      | Legend _, ms ->
          let start = gap +. longest snd ms in
          let fits = start +. snd (along l.guide) <= l.guide.length in
          if fits || Option.is_some (Guide.inside spec) then (b, start)
          else first (b + 1)
      | Title _, ms ->
          let a0, a1 = along l.guide in
          let apart (b0, b1) = a1 +. gap <= b0 || b1 +. gap <= a0 in
          if List.for_all apart ms then (b, 0.) else first (b + 1)
    in
    let band, start =
      if Option.is_some l.guide.bounds then first 0 else (0, 0.)
    in
    let guide = slide start l.guide in
    let guide =
      if start > 0. then
        { guide with least = Float.max guide.least (snd (along guide)) }
      else guide
    in
    placed @ [ (at, { guide; band; start }) ]
  in
  let guides = List.map snd (List.fold_left put [] (standing node)) in
  match node with
  | Panel p -> Panel { p with guides }
  | Grid g ->
      let cells =
        List.map (fun c -> { c with node = part em c.node }) g.cells
      in
      let guides = List.map2 (fun (block, _) l -> (block, l)) g.guides guides in
      Grid { g with cells; guides }

(* Solving grids *)

let sum a = Array.fold_left ( +. ) 0. a

(* [least weights unit cells gaps] is the least length of each track: its weight
   times [unit.(i)], and at least what each cell it alone holds needs, with each
   cell spanning tracks given what it needs beyond them, by weight. [cells] are
   the start, the number of tracks and the need of each cell. *)
let least weights unit cells gaps =
  let m = Array.mapi (fun i k -> k *. unit.(i)) weights in
  List.iter (fun (s, n, l) -> if n = 1 then m.(s) <- Float.max m.(s) l) cells;
  List.iter
    (fun (s, n, l) ->
      if n > 1 then begin
        let have = ref 0. and weight = ref 0. in
        for i = s to s + n - 1 do
          have := !have +. m.(i);
          weight := !weight +. weights.(i)
        done;
        for i = s to s + n - 2 do
          have := !have +. gaps.(i)
        done;
        let excess = l -. !have in
        if excess > 0. then
          for i = s to s + n - 1 do
            let share =
              if !weight > 0. then excess *. weights.(i) /. !weight
              else excess /. float n
            in
            m.(i) <- m.(i) +. share
          done
      end)
    cells;
  m

(* [spread weights pinned m avail] is the lengths of tracks of [weights] in
   [avail], and the excess that no track takes. A track that is not [pinned] has
   the greater of its least length in [m] and its weight's share of what the
   other tracks leave; a pinned one has its least length. The share is found by
   water-filling: a track whose least length is above its share keeps it, and
   the others share again what it leaves, until none is left below its least
   length. *)
let spread weights pinned m avail =
  let n = Array.length weights in
  (* [share free] is the length per weight that the [free] tracks share. *)
  let share free =
    let rest = ref avail and total = ref 0. in
    for i = 0 to n - 1 do
      if free.(i) then total := !total +. weights.(i)
      else rest := !rest -. m.(i)
    done;
    if !total > 0. then !rest /. !total else 0.
  in
  let rec fill free =
    let u = share free in
    let next = Array.mapi (fun i f -> f && weights.(i) *. u >= m.(i)) free in
    if Array.for_all2 Bool.equal next free then (free, u) else fill next
  in
  let free, u = fill (Array.map not pinned) in
  let l = Array.mapi (fun i b -> if free.(i) then weights.(i) *. u else b) m in
  if Array.exists Fun.id free then (l, 0.)
  else (l, Float.max 0. (avail -. sum l))

(* [height (rx, ry) r w] is the height of a panel of ratio [r] and width [w]
   whose sides keep the rooms of [rx] and [ry], and [width (rx, ry) r h] the
   width of one of height [h]: the images of its domains have the ratio [r].
   A domain whose image has no length maps the other onto none, whatever the
   ratio, so that a ratio of [0.] or [inf] gives a domain of no width or no
   height instead of NaN. *)
let height (rx, ry) r w =
  let d = image rx w in
  side_of ry (if d = 0. then 0. else r *. d)

let width (rx, ry) r h =
  let d = image ry h in
  side_of rx (if d = 0. then 0. else d /. r)

(* [shrink base need e target] is the greatest [s] in \[[0];[2{^e}]\] such that
   the rows of lengths [max base.(i) (s *. need.(i))] fit in [target], [need]
   being in units of [2{^e}]: [s] is in units of [2{^-e}]. *)
let shrink base need e target =
  let n = Array.length base and most = Float.ldexp 1. e in
  let rec go active k =
    let fixed = ref 0. and needs = ref 0. in
    for i = 0 to n - 1 do
      if active.(i) then needs := !needs +. need.(i)
      else fixed := !fixed +. base.(i)
    done;
    let s =
      if !needs = 0. then most
      else Float.min most (Float.max 0. ((target -. !fixed) /. !needs))
    in
    let next = Array.mapi (fun i a -> a && s *. need.(i) > base.(i)) active in
    (* With no row left above its base, [s] is the scale that fits. *)
    if
      k = 0
      || Array.for_all2 Bool.equal next active
      || not (Array.exists Fun.id next)
    then s
    else go next (k - 1)
  in
  go (Array.mapi (fun i b -> Float.ldexp need.(i) e > b) base) n

(* A panel's aspect: its ratio and the rooms of its sides. *)
type aspect = { ratio : float; sides : ends * ends }

type measured = {
  cgaps : float array;
  rgaps : float array;
  cols_least : float array;
  rows_least : float array; (* Before aspects. *)
  aspects : (laid cell * aspect) list;
      (* Single cells holding panels with one. *)
}

type tracks = {
  col_len : float array;
  row_len : float array;
  col_gap : float array;
  row_gap : float array;
  x_off : float; (* What no track takes, split evenly about the tracks. *)
  y_off : float;
}

(* [inside em guides] is the boxes of the legends inside a panel of [guides], as
   one box per place, each with its place. *)
let inside (guides : laid list) =
  List.fold_left
    (fun acc (l : laid) ->
      match (Guide.inside l.guide.spec, l.guide.bounds) with
      | Some c, Some b ->
          let b =
            Option.fold ~none:b ~some:(Box2.union b) (List.assoc_opt c acc)
          in
          (c, b) :: List.remove_assoc c acc
      | _ -> acc)
    [] guides

(* [needs em guides] is the width and the height that [guides] need of their
   panel: an inside legend needs its box and a pad on each side. *)
let needs em guides =
  let pad = 2. *. em *. Guide.pad_em in
  let held =
    List.fold_left
      (fun (w, h) (_, b) ->
        (Float.max w (Box2.w b +. pad), Float.max h (Box2.h b +. pad)))
      (0., 0.) (inside guides)
  in
  List.fold_left
    (fun (w, h) { guide = g; _ } ->
      if Option.is_some (Guide.inside g.spec) then (w, h)
      else if horizontal g.spec.side then (Float.max w g.least, h)
      else (w, Float.max h g.least))
    held guides

(* [natural em unit node b] is the least width and height of [node], of bands
   [b], [unit] being the data area a track of weight [1.] has at least. *)
let rec natural em unit node b =
  match node with
  | Panel p ->
      let mine, cell =
        List.partition (fun l -> on_panel l.guide.spec) p.guides
      in
      let w, h = needs em mine in
      (* A panel with an aspect fits its box in its cell, so the box holds what
         the cell must hold only if both lengths ask for it. *)
      let lx, ly = p.least in
      let w = Float.max w lx and h = Float.max h ly in
      let w, h =
        match p.ratio with
        | None -> (w, h)
        | Some r ->
            (Float.max w (width p.rooms r h), Float.max h (height p.rooms r w))
      in
      let cw, ch = needs em cell in
      (Float.max w cw, Float.max h ch)
  | Grid g ->
      let m = measure em unit g b in
      let rows = aspect_rows m m.cols_least in
      (sum m.cols_least +. sum m.cgaps, sum rows +. sum m.rgaps)

and measure em (uw, uh) g b =
  let cells =
    List.map2 (fun c b -> (c, natural em (uw, uh) c.node b)) g.cells b.inner
  in
  let nc = Array.length g.widths and nr = Array.length g.heights in
  (* Where guides of both neighbours meet, their labels stay apart. A guide as
     long as its side may reach past it by a rounding. *)
  let gaps n before after =
    let gap a b =
      let meet = Float.min a b > em *. 1e-6 in
      a +. b +. (em *. if meet then Float.max g.gap Guide.clear_em else g.gap)
    in
    Array.init
      (max 0 (n - 1))
      (fun j -> gap (protrudes before.(j)) (protrudes after.(j + 1)))
  in
  let cgaps = gaps nc b.rights b.lefts and rgaps = gaps nr b.bottoms b.tops in
  let aspects =
    List.filter_map
      (fun (c, _) ->
        match c.node with
        | Panel { ratio = Some ratio; rooms; _ } when c.nr = 1 && c.nc = 1 ->
            Some (c, { ratio; sides = rooms })
        | _ -> None)
      cells
  in
  (* A guide needs a length that spans the tracks it stands beside. *)
  let across, down =
    List.partition_map
      (fun ((c0, c1, r0, r1), { guide; _ }) ->
        if horizontal guide.spec.side then Left (c0, c1 - c0 + 1, guide.least)
        else Right (r0, r1 - r0 + 1, guide.least))
      (List.filter
         (fun (_, { guide; _ }) -> Option.is_none (Guide.inside guide.spec))
         (standing (Grid g)))
  in
  let cols_least =
    least g.widths (Array.make nc uw)
      (across @ List.map (fun (c, (w, _)) -> (c.c0, c.nc, w)) cells)
      cgaps
  in
  (* A row holding a panel with an aspect takes its height from its column. *)
  let rows_least =
    let unit = Array.make nr uh in
    List.iter (fun (c, _) -> unit.(c.r0) <- 0.) aspects;
    least g.heights unit
      (down @ List.map (fun (c, (_, h)) -> (c.r0, c.nr, h)) cells)
      rgaps
  in
  { cgaps; rgaps; cols_least; rows_least; aspects }

(* [aspect_rows m cols] is the least length of each row, a row holding a panel
   with an aspect needing that panel's height at the width of its column. *)
and aspect_rows m cols =
  let need, k = aspect_need m cols in
  Array.mapi (fun i b -> Float.max b (Float.ldexp need.(i) k)) m.rows_least

(* [aspect_need m cols] is the height each row needs for its panels with an
   aspect at the widths [cols], in units of [2{^k}], and [k]: [0] where these
   heights and their sum are floats, and otherwise the least that makes them
   floats, so that the rows shrink by an exact factor however tall they ask to
   be. A ratio beyond the floats counts as [2{^1024}]. *)
and aspect_need m cols =
  let n = Array.length m.rows_least in
  let fill f =
    let need = Array.make n 0. in
    List.iter
      (fun ((c, _) as a) -> need.(c.r0) <- Float.max need.(c.r0) (f a))
      m.aspects;
    need
  in
  let plain = fill (fun (c, a) -> height a.sides a.ratio cols.(c.c0)) in
  if Float.is_finite (sum plain) then (plain, 0)
  else
    (* Mantissas and exponents, so that no product leaves the floats. Rooms, a
       few points, are lost at these lengths. *)
    let parts (c, { ratio = r; _ }) =
      let mr, er = if Float.is_finite r then Float.frexp r else (0.5, 1025) in
      let mc, ec = Float.frexp cols.(c.c0) in
      (mr *. mc, er + ec)
    in
    let top =
      List.fold_left (fun e a -> Int.max e (snd (parts a))) 0 m.aspects
    in
    let k = Int.max 1 (top - 1000) in
    let scaled a =
      let mant, e = parts a in
      Float.ldexp mant (e - k)
    in
    (fill scaled, k)

(* [tall em unit node b w] is the least height of [node] at the width [w]: that
   of [natural], or more where a panel with an aspect is wider than its least. *)
let rec tall em unit node b w =
  match node with
  | Panel p ->
      let _, h = natural em unit node b in
      Option.fold ~none:h
        ~some:(fun r -> Float.max h (height p.rooms r w))
        p.ratio
  | Grid g ->
      let m = measure em unit g b in
      let none = Array.map (fun _ -> false) g.widths in
      let cols, _ = spread g.widths none m.cols_least (w -. sum m.cgaps) in
      let rows = aspect_rows m cols in
      let over c b =
        let w = ref 0. in
        for i = c.c0 to c.c0 + c.nc - 1 do
          w := !w +. cols.(i) +. if i > c.c0 then m.cgaps.(i - 1) else 0.
        done;
        (c.r0, c.nr, tall em unit c.node b !w)
      in
      let rows =
        least g.heights
          (Array.mapi (fun i r -> r /. g.heights.(i)) rows)
          (List.map2 over g.cells b.inner)
          m.rgaps
      in
      sum rows +. sum m.rgaps

(* [reaches place l l'] is [true] iff the length [l] is at least [l'] up to the
   rounding of a length placed at [place] on the page: a cell's sides are exact
   only to it. *)
let reaches place l l' = l +. (4. *. Float.epsilon *. Float.abs place) >= l'

let solve_grid em unit g b box =
  let w = Box2.w box and h = Box2.h box in
  let m = measure em unit g b in
  let avail_w = w -. sum m.cgaps and avail_h = h -. sum m.rgaps in
  let nc = Array.length g.widths in
  let cols, slack_x =
    spread g.widths (Array.make nc false) m.cols_least avail_w
  in
  let is_aspect = Array.make (Array.length g.heights) false in
  List.iter (fun (c, _) -> is_aspect.(c.r0) <- true) m.aspects;
  let rows = aspect_rows m cols in
  let done_ cols slack_x rows =
    let rows, slack_y = spread g.heights is_aspect rows avail_h in
    {
      col_len = cols;
      row_len = rows;
      col_gap = m.cgaps;
      row_gap = m.rgaps;
      x_off = slack_x /. 2.;
      y_off = slack_y /. 2.;
    }
  in
  (* Rows that overflow by a rounding fit: shrinking by it would read widths
     back from heights, which errs by far more where rooms dwarf the image of
     y. *)
  if reaches (Box2.maxy box) avail_h (sum rows) || m.aspects = [] then
    done_ cols slack_x rows
  else begin
    (* Too short for its panels with an aspect: they shrink by one factor, which
       pins the widths of their columns. *)
    let need, k = aspect_need m cols in
    let s = shrink m.rows_least need k avail_h in
    (* A row's height is at most its need, which [s *. n] passes only where [s]
       is the bound of a shrink that nothing asked of. *)
    let tall b n =
      if n = 0. then b else Float.max b (Float.min (s *. n) (Float.ldexp n k))
    in
    let rows = Array.mapi (fun i b -> tall b need.(i)) m.rows_least in
    let s = Float.min 1. (Float.ldexp s (-k)) in
    let pinned = Array.make nc false and least = Array.copy m.cols_least in
    (* A panel's width is that at its height shrunk by [s], which past the
       floats is its width shrunk by [s]: rooms, a few points, are lost
       there. *)
    let wide (c, a) =
      let h = s *. height a.sides a.ratio cols.(c.c0) in
      if Float.is_finite h then width a.sides a.ratio h else s *. cols.(c.c0)
    in
    List.iter
      (fun ((c, _) as a) ->
        pinned.(c.c0) <- true;
        least.(c.c0) <- Float.max least.(c.c0) (wide a))
      m.aspects;
    let cols, slack_x = spread g.widths pinned least avail_w in
    done_ cols slack_x rows
  end

(* Placing *)

(* [fit_aspect rooms r box] is the largest box of ratio [r] centred in [box],
   for a panel whose sides keep [rooms]. A cell's sides are exact only to the
   rounding of its place on the page, so a height within it of the height at
   the width fits that width: else a flat panel would shrink by its rounding
   over a tiny [r]. Likewise a width within it of the width at the height fits
   that height: a tall panel's column, narrower than the rounding of its
   place, has no width as a box, and its panel would else have no height. *)
let fit_aspect rooms r box =
  let w = Box2.w box and h = Box2.h box in
  let x = Box2.maxx box and y = Box2.maxy box in
  let hw = height rooms r w and wh = width rooms r h in
  let short = (not (reaches y hw h)) && reaches x w wh in
  let w', h' = if reaches y h hw && not short then (w, hw) else (wh, h) in
  Box2.v
    (Box2.minx box +. ((w -. w') /. 2.))
    (Box2.miny box +. ((h -. h') /. 2.))
    w' h'

(* [geometry em unit node b box] is the data hulls of [node], of bands [b],
   placed in [box]. *)
let rec geometry em unit node b box =
  match node with
  | Panel { ratio = None; _ } -> { hull = box; cell = box; kids = [] }
  | Panel { ratio = Some r; rooms; _ } ->
      { hull = fit_aspect rooms r box; cell = box; kids = [] }
  | Grid g ->
      let t = solve_grid em unit g b box in
      let starts len gap o =
        let a = Array.make (Array.length len) o in
        for i = 1 to Array.length len - 1 do
          a.(i) <- a.(i - 1) +. len.(i - 1) +. gap.(i - 1)
        done;
        a
      in
      let xs = starts t.col_len t.col_gap (Box2.minx box +. t.x_off) in
      let ys = starts t.row_len t.row_gap (Box2.miny box +. t.y_off) in
      let extent len gap s n =
        let e = ref 0. in
        for i = s to s + n - 1 do
          e := !e +. len.(i)
        done;
        for i = s to s + n - 2 do
          e := !e +. gap.(i)
        done;
        !e
      in
      let cell c =
        Box2.v xs.(c.c0) ys.(c.r0)
          (extent t.col_len t.col_gap c.c0 c.nc)
          (extent t.row_len t.row_gap c.r0 c.nr)
      in
      let kid c b = geometry em unit c.node b (cell c) in
      let kids = List.map2 kid g.cells b.inner in
      let join f =
        match kids with
        | [] -> box
        | k :: ks -> List.fold_left (fun b k -> Box2.union b (f k)) (f k) ks
      in
      { hull = join (fun k -> k.hull); cell = join (fun k -> k.cell); kids }

(* [origin hull side o] is the origin of the frame of [side] of [hull], [o]
   beyond it. *)
let origin hull (side : side) o =
  match side with
  | `Top -> P2.v (Box2.minx hull) (Box2.miny hull -. o)
  | `Bottom -> P2.v (Box2.minx hull) (Box2.maxy hull +. o)
  | `Left -> P2.v (Box2.minx hull -. o) (Box2.miny hull)
  | `Right -> P2.v (Box2.maxx hull +. o) (Box2.miny hull)

(* [corner em hull c b] is the origin of the frame of the legends inside [hull]
   at its place [c], which puts their box [b] a pad from the edges it meets and
   centred along those it does not. *)
let corner em hull c b =
  let pad = em *. Guide.pad_em in
  let across, down = fractions c in
  (* [at f lo hi blo bhi] moves [blo, bhi] to the fraction [f] of [lo, hi]
     less the pads. *)
  let at f lo hi blo bhi =
    let free = hi -. lo -. (2. *. pad) -. (bhi -. blo) in
    lo +. pad +. (f *. free) -. blo
  in
  P2.v
    (at across (Box2.minx hull) (Box2.maxx hull) (Box2.minx b) (Box2.maxx b))
    (at down (Box2.miny hull) (Box2.maxy hull) (Box2.miny b) (Box2.maxy b))

let edge_of hull : side -> float = function
  | `Left -> Box2.minx hull
  | `Right -> Box2.maxx hull
  | `Top -> Box2.miny hull
  | `Bottom -> Box2.maxy hull

(* [far_edge node geo side k] is the outermost data edge on the edge [side] of
   the track [k] of [node], and the edge of its cells there: a panel of a fixed
   aspect may fall short of its track. *)
let far_edge node geo side k =
  let outer (a, c) (b, d) =
    match side with
    | `Left | `Top -> (Float.min a b, Float.min c d)
    | `Right | `Bottom -> (Float.max a b, Float.max c d)
  in
  let on =
    match node with
    | Panel _ -> []
    | Grid g ->
        List.combine g.cells geo.kids
        |> List.filter (fun (c, _) -> track (covers c) side = k)
        |> List.map (fun (c, kid) ->
            let cell = edge_of kid.cell side in
            match c.node with
            | Panel _ -> (edge_of kid.hull side, cell)
            | Grid _ -> (cell, cell))
  in
  match on with
  | [] -> (edge_of geo.hull side, edge_of geo.cell side)
  | e :: es -> List.fold_left outer e es

(* The edge of the figure that a side of a node lies on. *)
type border = {
  whole : edge; (* All along it. *)
  far : float; (* Its outermost data edge. *)
  cell : float; (* The edge of its cells. *)
  shared : edge;
      (* What the axes and titles of the grids holding the node take of it
         beside the node. *)
}

(* [start own b far cell k] is where the step [k] starts on a side of a node
   that its own guides take [own] of, on the border [b], from the edge of the
   guide's frame, which lies [far] inside [b.far] and [cell] inside [b.cell].
   Headers and the titles of axes and headers line up from [b.far], those of
   grids from their cells. Legends and figure titles stand past the guides of the
   node and of the grids holding it beside it, but clear what reaches past a
   corner anywhere on the border, so that the titles of one row line up. *)
let start own b far cell k =
  if k < Guide.legend_tier then lined b.whole far k
  else
    let floor = reach b.whole cell 0. b.shared in
    cleared b.whole k (Float.max floor (reach b.whole far floor (below k own)))

(* [placed em node geo] is each laid guide of [node] with the origin of its
   frame on the page, those of its cells first. *)
let placed em node geo =
  (* [borders side] is the border that [side] of [node] lies on. *)
  let rec go acc node geo e borders =
    let guides = standing node in
    let border side k =
      let last = Array.length (of_side e side) - 1 in
      let outermost =
        match side with `Left | `Top -> k = 0 | `Right | `Bottom -> k = last
      in
      if outermost then borders side
      else
        let far, cell = far_edge node geo side k in
        { whole = (of_side e side).(k); far; cell; shared = bare }
    in
    let cell_border tracks side =
      let k = track tracks side in
      let b = border side k in
      let shared = join b.shared (over_cells node e.level guides tracks side) in
      { b with shared }
    in
    let acc =
      match node with
      | Panel _ -> acc
      | Grid g ->
          List.fold_left2
            (fun acc c (k, e) -> go acc c.node k e (cell_border (covers c)))
            acc g.cells
            (List.combine geo.kids e.inner)
    in
    let boxes = inside (List.map snd guides) in
    let place acc (geo, _) ((tracks, (l : laid)) as x) =
      let g = l.guide in
      let hull = frame geo g.spec in
      match (Guide.inside g.spec, g.bounds) with
      | _, None -> acc
      | Some c, Some _ -> (g, corner em hull c (List.assoc c boxes)) :: acc
      | None, Some _ ->
          let side = g.spec.side in
          let k = track tracks side in
          let b = border side k in
          let own = (of_side e side).(k) in
          let out e =
            let d = e -. edge_of hull side in
            Float.max 0.
              (match side with `Left | `Top -> -.d | `Right | `Bottom -> d)
          in
          let start =
            start own b (out b.far) (out b.cell) (step e.level g.spec)
          in
          (g, origin hull side (start +. fst (within guides x))) :: acc
    in
    List.fold_left2 place acc (beside node geo) guides
  in
  let e = edges node in
  let border side =
    let k =
      match side with
      | `Left | `Top -> 0
      | `Right | `Bottom -> Array.length (of_side e side) - 1
    in
    let far, cell = far_edge node geo side k in
    { whole = outer e side; far; cell; shared = bare }
  in
  List.rev (go [] node geo e border)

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

(* [map f node geo] is [node] with each guide [x] of its nodes replaced by
   [f geo x], [geo] being the cells it stands beside. *)
let rec map f node geo =
  let guides = List.map (fun (geo, x) -> f geo x) (beside node geo) in
  match node with
  | Panel p -> Panel { p with guides }
  | Grid g ->
      let cell c k = { c with node = map f c.node k } in
      let guides = List.map2 (fun (block, _) x -> (block, x)) g.guides guides in
      Grid { g with cells = List.map2 cell g.cells geo.kids; guides }

(* [guides node] is every guide of [node]. *)
let rec guides = function
  | Panel p -> p.guides
  | Grid g ->
      List.map snd g.guides @ List.concat_map (fun c -> guides c.node) g.cells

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

(* The size a figure needs, and its guides. *)
exception Needs of (float * float) * Guide.t list

(* [up x] is [x] rounded up to the hundredth of a point that sizes are named
   in. *)
let up x =
  let n = Float.ceil (x *. 100.) in
  (* At large sizes the products round, and [n] hundredths may fall short of
     [x]; past [max_float / 100], every float is a whole number of them. *)
  if not (Float.is_finite n) then x
  else if n /. 100. >= x then n /. 100.
  else Float.max x ((n +. 1.) /. 100.)

(* [solve em unit size ~final root] is the data hulls of [root] at [size] and
   the page's size. In the [final] solve, a page too short for [root] raises
   [Needs] with a larger one. *)
let solve em unit (size : Size.t) ~final root =
  let b = edges root in
  let nw, nh = natural em unit root b in
  let out s = protrudes (outer b s) in
  let left = out `Left and top = out `Top in
  let m = em *. margin_em in
  let ow = m +. left +. out `Right +. m and oh = m +. top +. out `Bottom +. m in
  if not (Float.is_finite (ow +. nw) && Float.is_finite (oh +. nh)) then
    err "layout" "the figure needs lengths beyond the range of floats";
  (* A page of a given length shares it among the data areas. Another is as long
     as its data areas make it. *)
  let side (length : Size.length) around least =
    match length with
    | Page l -> (l, Float.max (l -. around) least)
    | Panels _ -> (around +. least, least)
  in
  let w, cw = side size.width ow nw in
  let h, ch =
    side size.height oh
      (match (size.width, size.height) with
      | Page _, Panels _ -> tall em unit root b cw
      | _ -> nh)
  in
  if final && (w < ow +. nw || h < oh +. nh) then
    raise
      (Needs
         ( (Float.max w (up (ow +. nw)), Float.max h (up (oh +. nh))),
           List.map (fun l -> l.guide) (guides root) ));
  (geometry em unit root b (Box2.v (m +. left) (m +. top) cw ch), (w, h))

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
