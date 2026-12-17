(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

(* Laying out

   [layout] turns a resolved figure into a tree of nodes: a panel per data area,
   a grid per grid and per arrangement of facet panels. Only data areas take
   tracks. Axes, headers, legends and titles are guides on a node's side, laid
   out along it and stacked outward in tiers:

   {v
   figure titles  ─┐
   legends         │ bands beyond the node's side, each as deep as its
   scale titles    │ deepest guide; guides of one tier share a band
   headers         │ where they lie apart along the side
   axis proper    ─┘
   ──────────────── the side of the hull of the node's data areas
   content          the protrusions of a grid's boundary cells
   v}

   An inside legend is in no tier: laid out as a legend on the right, it moves
   to its place in the data area of the panel at that place of its node, which
   must hold it.

   A guide serving several panels is on the smallest node holding them. A grid
   makes each gap the protrusions that meet it plus a gap, gives each track what
   its cells and guides need at least, and shares the rest among its tracks by
   weight, so the data areas of a column share their edges and those of a row
   their tops and bottoms.

   Once its ticks and rows are frozen, a guide's depth, least length and reach
   past the ends of its side do not depend on the side's length, and which
   guides share a band is decided once. So the layout is four solves: without
   guides; with the guides of the first choice of ticks; with those of the
   frozen choice, each in a band of its own and each horizontal legend one entry
   a row, which gives the shortest sides the figure can take, at whose lengths
   rows wrap and bands are shared; and a last one, whose sides are no shorter,
   so guides laid out at them fit what it reserved. *)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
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
   side less a room at each end, which holds the ink of the marks reaching
   past their positions. A mark that covers the normalised positions [lo] to
   [hi] of a scale, its ink reaching [r] past them, asks of a side [l] long
   with rooms [a] at its low end and [b] at its high end

   {v
   a +. (lo *. (l -. a -. b)) >= r      b +. ((1. -. hi) *. (l -. a -. b)) >= r
   v}

   The rooms of a scale's side are the least that meet the asks of every mark
   reading it in every panel, so a scale shared by the panels of a track keeps
   each of its values at one place in each. They depend on the side's length
   alone: data hulls and reaches are read once, before any length is known. *)

(* What a mark asks of the ends of a scale's side: room for ink reaching [r]
   past the normalised positions [lo] to [hi], in points. *)
type ask = { lo : float; hi : float; r : float }

(* The asks on a scale's sides along x and y, per scale. *)
type asks = (ask list * ask list) array

let asks_on (asks : asks) i (axis : Role.axis) =
  let x, y = asks.(i) in
  match axis with X -> x | Y -> y

(* [rooms_at asks d] is the least rooms that meet [asks] where the domain maps
   onto [d] points: each ask holds at its own ends, [r -. lo *. d] at the low
   end and [r -. (1. -. hi) *. d] at the high one. *)
let rooms_at asks d =
  List.fold_left
    (fun (a, b) k ->
      ( Float.max a (k.r -. (k.lo *. d)),
        Float.max b (k.r -. ((1. -. k.hi) *. d)) ))
    (0., 0.) asks

(* [side_of asks d] is the least length of a side whose domain maps onto [d]
   points: [d] and the rooms at [d]. It never decreases with [d]: where the
   rooms of one ask bind, it grows as [hi -. lo], and two asks binding at
   opposite ends have [lo] of the low one below [hi] of the high one. *)
let side_of asks d =
  if not (Float.is_finite d) then d
  else
    let a, b = rooms_at asks d in
    d +. a +. b

(* [least_side asks] is the least length of a side that holds the rooms of
   [asks]: at it the domain maps to a point, and every ask's ink lies in both
   rooms. *)
let least_side asks = side_of asks 0.

(* Bisecting an image's length to the floats' precision takes at most this many
   halvings over the lengths a figure takes. *)
let length_rounds = 128

(* [room asks l] is the least rooms at the low and high ends of a side [l] long
   that meet [asks]: those at the longest image [d] with [side_of asks d <= l],
   which [side_of] never decreasing lets a bisection find. A side too short for
   them keeps [r] at each end. *)
let room asks l =
  if asks = [] then (0., 0.)
  else if not (l > least_side asks) then rooms_at asks 0.
  else
    let rec go k lo hi =
      let mid = lo +. ((hi -. lo) /. 2.) in
      if k = 0 || mid <= lo || mid >= hi then lo
      else if side_of asks mid <= l then go (k - 1) mid hi
      else go (k - 1) lo mid
    in
    rooms_at asks (if side_of asks l <= l then l else go length_rounds 0. l)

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
      match List.length (category_names f.scale) with
      | 0 -> None
      | n ->
          let u = Scale.normalize_index f.scale 0
          and v = Scale.normalize_index f.scale (n - 1)
          and half = Scale.bandwidth f.scale /. 2. in
          span (Float.min u v -. half) (Float.max u v +. half))

(* [gather theme r scales] is the asks on the sides of each of [scales], those
   of the figure [r]. A mark asks room on a scale its positions read when its
   reach is positive, for its reach and half the line drawn on the panel's
   edge, which its ink then clears. *)
let reading mid f =
  try f () with Invalid_argument msg -> err "layout" "%a: %s" pp_id mid msg

let gather theme (r : Resolved.t) scales : asks =
  let ctx = { Read.theme; scales; frozen = [||] } in
  let line = Theme.size theme *. Guide.rule_em /. 2. in
  let table = Array.make (Array.length scales) ([], []) in
  let add i (axis : Role.axis) k =
    let x, y = table.(i) in
    table.(i) <- (match axis with X -> (k :: x, y) | Y -> (x, k :: y))
  in
  let proj = Coord.project (Coord.cartesian ()) (Box2.v 0. 0. 1. 1.) in
  let occ pid (p : Resolved.panel) (o : occ) =
    match (o.mark.reach, find_path o.mid p.reads) with
    | None, _ | _, None -> ()
    | Some reach, Some reads ->
        let reach =
          reading o.mid (fun () ->
              let rows =
                Read.reach_rows ctx o.mark ~id:o.mid proj ~warn:ignore reads
              in
              (* A result that is not finite counts as [0.]. *)
              List.fold_left
                (fun m row ->
                  let x = reach row in
                  if Float.is_finite x then Float.max m x else m)
                0. rows)
        in
        if reach > 0. then
          List.iteri
            (fun j (B b) ->
              match (b.role.use, reads.(j)) with
              | Role.Position { axis; _ }, Some i
                when Option.is_none (Channel.constant b.ch) -> (
                  match cover scales.(i) (o.mid, pid, j) with
                  | None -> ()
                  | Some (lo, hi) -> add i axis { lo; hi; r = reach +. line })
              | _ -> ())
            o.mark.bindings
  in
  List.iter
    (fun (pid, (c : Resolved.cell)) ->
      List.iter (fun p -> List.iter (occ pid p) c.content.occs) c.panels)
    r.cells;
  table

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
      rooms : ask list * ask list; (* Of the scales its axes show. *)
      least : float * float; (* Its least width and height, for its rooms. *)
      guides : 'g list;
    }
  | Grid of 'g grid

and 'g grid = {
  id : id;
  widths : float array; (* The weights of its tracks. *)
  heights : float array;
  cells : 'g cell list;
  guides : 'g list;
}

and 'g cell = { r0 : int; c0 : int; nr : int; nc : int; node : 'g node }

(* A laid-out guide, in the band of its side and tier counted outward. *)
type laid = { guide : Guide.t; band : int }

let guides_of = function Panel p -> p.guides | Grid g -> g.guides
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
      | None -> Grid { g with guides = g.guides @ [ spec ] }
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
          | None -> Grid { g with guides = g.guides @ [ spec g.id ] }
          | Some c -> cornered c (spec g.id) node)
      | Some c ->
          let cell c' =
            if c' == c then { c with node = attach ?corner pids spec c.node }
            else c'
          in
          Grid { g with cells = List.map cell g.cells })

(* [fold f acc node geo] folds [f] over the nodes of [node] with their data
   hulls in [geo], the cells of a grid before it. *)
type geo = { hull : Box2.t; kids : geo list }

let rec fold f acc node geo =
  let acc =
    match node with
    | Panel _ -> acc
    | Grid g ->
        List.fold_left2
          (fun acc c k -> fold f acc c.node k)
          acc g.cells geo.kids
  in
  f acc node geo.hull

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
    Option.fold ~none:[]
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
            List.length (category_names scale)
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
      Grid { id = pid; widths; heights; cells = List.map cell ps; guides = [] }

let weights n = function None -> Array.make n 1. | Some ws -> Array.of_list ws

(* [of_shaped r asks scales id s] is the node of [s], titled by its figure
   titles, the innermost first. *)
let rec of_shaped r asks scales id s =
  let titles =
    List.rev_map
      (fun (align, text) ->
        { Guide.id; side = `Top; kind = Title { align; text } })
      s.titles
  in
  match s.body with
  | Single c -> (
      match content r asks scales id c with
      | Panel p -> Panel { p with guides = p.guides @ titles }
      | Grid g -> Grid { g with guides = titles })
  | Arr a ->
      let cell (c : Arrange.cell) =
        let node = of_shaped r asks scales c.cid c.s in
        { r0 = c.row; c0 = c.col; nr = c.rows; nc = c.cols; node }
      in
      let widths = weights a.ncols a.widths in
      let heights = weights a.nrows a.heights in
      Grid
        { id; widths; heights; cells = List.map cell a.cells; guides = titles }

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

(* [showing node] is each scale and side of a shown axis or header of [node],
   with the guides and the panels showing it, headers first. *)
let showing node =
  let rec go acc = function
    | Grid g -> List.fold_left (fun acc c -> go acc c.node) acc g.cells
    | Panel p ->
        let add acc (g : Guide.spec) =
          match (shows g, g.kind) with
          | Some (scale, side, cat), Axis { guide; _ } ->
              let header = Option.is_some cat in
              (not header, (scale, side, header), guide, p.id) :: acc
          | _ -> acc
        in
        List.fold_left add acc p.guides
  in
  let group groups (_, k, g, pid) =
    match List.assoc_opt k groups with
    | None -> groups @ [ (k, ([ g ], [ pid ])) ]
    | Some (gs, pids) ->
        let v = (gs @ [ g ], pids @ [ pid ]) in
        List.map (fun (k', v') -> if k' = k then (k, v) else (k', v')) groups
  in
  let headers (a, _, _, _) (b, _, _, _) = Bool.compare a b in
  List.fold_left group [] (List.stable_sort headers (List.rev (go [] node)))

(* [retitle f node] is [node] with each guide specification [g] of its nodes
   replaced by [f g]. *)
let rec retitle f = function
  | Panel p -> Panel { p with guides = List.map f p.guides }
  | Grid g ->
      let cell c = { c with node = retitle f c.node } in
      Grid
        { g with cells = List.map cell g.cells; guides = List.map f g.guides }

(* [beside_legends node] is [node] with the title of each y axis set beside
   the axis, on its side, where a legend stands on that side of the node. *)
let rec beside_legends node =
  let beside guides =
    let legend_on side =
      List.exists
        (fun (g : Guide.spec) ->
          match g.kind with
          | Legend _ -> equal_side g.side side
          | Axis _ | Title _ | Frame -> false)
        guides
    in
    let move (g : Guide.spec) =
      match g.kind with
      | Axis { part = Scale_title { side = (`Left | `Right) as side; _ }; _ }
        when legend_on side ->
          { g with side }
      | Axis _ | Legend _ | Title _ | Frame -> g
    in
    List.map move guides
  in
  match node with
  | Panel p -> Panel { p with guides = beside p.guides }
  | Grid g ->
      let cell c = { c with node = beside_legends c.node } in
      Grid { g with cells = List.map cell g.cells; guides = beside g.guides }

(* [build r asks scales] is the node of [r], its panels keeping the rooms of
   [asks]: the title of an axis or of headers is on the smallest node holding
   the panels showing them, and a legend on the smallest node holding the
   panels its readers lie in, or an inside one on that node's panel at its
   place. Headers on the left or right read their title themselves, and a y
   title stands beside its axis where a legend stands on its side of the node:
   above a column of headers or labels, a title would sit beside the legend's
   title. A categorical legend whose readers each have the data of a position
   channel of their mark, whose axis is shown in their panels, is left out: the
   axis names its categories. An explicit legend, or a mark's, keeps it. *)
let build (r : Resolved.t) asks scales =
  let tree = of_shaped r asks scales Nx.Ptree.Path.root r.shaped in
  let titled tree ((scale, side, header), (guides, pids)) =
    let (F f) = scales.(scale) in
    let titles = List.filter_map (fun (g : guide) -> g.title) guides in
    let titled_header (g : Guide.spec) =
      match g.kind with
      | Axis ({ scale = i; part = Header h; _ } as a)
        when i = scale && equal_side g.side side ->
          let part = Guide.Header { h with title = Some titles } in
          { g with kind = Axis { a with part } }
      | Axis _ | Legend _ | Title _ | Frame -> g
    in
    if header && not (horizontal side) then retitle titled_header tree
    else
      attach pids
        (fun id ->
          {
            Guide.id = path id [ Field "axis"; Field f.name ];
            side = (if horizontal side then side else `Top);
            kind =
              Axis
                {
                  guide = List.hd guides;
                  scale;
                  part = Scale_title { side; titles };
                };
          })
        tree
  in
  let shown = showing tree in
  let tree = List.fold_left titled (labelled tree) shown in
  let explicit = Arrange.legends r.shaped in
  let panels pid =
    match find_path pid r.cells with
    | Some c -> List.map (fun p -> p.pnid) c.panels
    | None -> [ pid ]
  in
  let on_axis pid i =
    List.exists
      (fun ((s, _, _), (_, pids)) ->
        s = i && List.exists (Nx.Ptree.Path.equal pid) pids)
      shown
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
  let legend (tree, i) (F f) =
    let readers =
      List.filter (fun m -> Role.shown_on m.m_use = Some `Legend) f.members
    in
    let readers =
      if f.legend then List.filter (fun m -> m.m_keyed) readers else readers
    in
    let pids =
      match panel_of f.key with
      | Some p -> [ p ]
      | None -> List.concat_map (fun m -> panels m.m_pid) readers
    in
    let mine (_, (g : guide), key) =
      if String.equal g.scale f.name && equal_key key f.key then Some g
      else None
    in
    let explicit = List.find_map mine explicit in
    let named () =
      match (f.kind, explicit) with
      | Channel.Categories, None -> List.for_all (named pids) readers
      | (Channel.Categories | Channel.Quantities | Channel.Instants), _ -> false
    in
    if readers = [] || named () then (tree, i + 1)
    else
      let guide =
        match explicit with
        | Some g -> g
        | None ->
            {
              kind = Legend;
              scale = f.name;
              side = None;
              ncol = None;
              show = f.legend;
              title = None;
            }
      in
      let kind =
        match f.kind with
        | Channel.Quantities -> "num"
        | Channel.Instants -> "time"
        | Channel.Categories -> "cat"
      in
      let spec id =
        {
          Guide.id = path id [ Field "legend"; Field f.name; Field kind ];
          side =
            (match guide.side with
            | Some (#side as s) -> s
            | Some (`Inside _) | None -> `Right);
          kind = Legend { guide; scale = i };
        }
      in
      let corner =
        match guide.side with Some (`Inside c) -> Some c | _ -> None
      in
      (attach ?corner pids spec tree, i + 1)
  in
  beside_legends (fst (List.fold_left legend (tree, 0) r.scales))

(* Bands *)

let on (p : Guide.sides) : side -> float = function
  | `Left -> p.left
  | `Right -> p.right
  | `Top -> p.top
  | `Bottom -> p.bottom

let rank : Guide.tier -> int = function
  | Proper -> 0
  | Headers -> 1
  | Scale_titles -> 2
  | Legends -> 3
  | Figure_titles -> 4

let tier (l : laid) = rank (Guide.tier l.guide.spec.kind)

(* [along g] is the interval along its side that [g] covers. *)
let along (g : Guide.t) =
  let b = Option.get g.bounds in
  if horizontal g.spec.side then (Box2.minx b, Box2.maxx b)
  else (Box2.miny b, Box2.maxy b)

(* [stacked l] is [true] iff [l] has bounds and stands beyond its side: an
   inside legend takes no band and protrudes nowhere. *)
let stacked (l : laid) =
  Option.is_some l.guide.bounds && Option.is_none (Guide.inside l.guide.spec)

(* The bands of a node: the offset of each stacked guide beyond its side of the
   hull of the node's data areas, the node's protrusions, and the bands of its
   cells. A tree's bands are computed once, bottom up, for each solve. *)
type bands = {
  offsets : (Guide.t * float) list;
  prot : Guide.sides;
  inner : bands list; (* Of the cells of a grid. *)
}

(* [content node inner] is the protrusion of the boundary cells of [node],
   whose bands are [inner]. *)
let content node inner =
  match node with
  | Panel _ -> Guide.no_sides
  | Grid g ->
      let nc = Array.length g.widths and nr = Array.length g.heights in
      List.fold_left2
        (fun (p : Guide.sides) c b ->
          let (q : Guide.sides) = b.prot in
          let most edge a b = if edge then Float.max a b else a in
          {
            left = most (c.c0 = 0) p.left q.left;
            right = most (c.c0 + c.nc = nc) p.right q.right;
            top = most (c.r0 = 0) p.top q.top;
            bottom = most (c.r0 + c.nr = nr) p.bottom q.bottom;
          })
        Guide.no_sides g.cells inner

(* [bands node] is the bands of [node]. On a side the node protrudes by its
   content, then by each tier of guides, innermost first, in its bands, each
   as deep as its deepest guide.

   A guide within its side cannot meet the guides of the adjacent sides, which
   lie beyond the hull; one reaching past an end can. Lower tiers own the
   corner: past the axis proper, a tier with a guide reaching past an end starts
   beyond the reach there of the lower tiers' guides on the adjacent side. The
   node protrudes by its bands, or by every such reach if larger. *)
let rec bands node =
  let inner =
    match node with
    | Panel _ -> []
    | Grid g -> List.map (fun c -> bands c.node) g.cells
  in
  let content = content node inner in
  let gs = List.filter stacked (guides_of node) in
  let on_side s (l : laid) = equal_side l.guide.spec.side s in
  let reach s adjacent below =
    longest
      (fun l ->
        if on_side adjacent l && tier l < below then
          on (Guide.protrusion l.guide) s
        else 0.)
      gs
  in
  let depth (l : laid) = on (Guide.protrusion l.guide) l.guide.spec.side in
  let side s =
    let first, last =
      if horizontal s then (`Left, `Right) else (`Top, `Bottom)
    in
    let tier_bands (off, acc) k =
      match List.filter (fun l -> on_side s l && tier l = k) gs with
      | [] -> (off, acc)
      | here ->
          let clear adjacent past =
            if k > 0 && List.exists past here then reach s adjacent k else 0.
          in
          let past_start l = fst (along l.guide) < 0. in
          let past_end l = snd (along l.guide) > l.guide.length in
          let start =
            Float.max off
              (Float.max (clear first past_start) (clear last past_end))
          in
          let n = 1 + List.fold_left (fun m l -> max m l.band) 0 here in
          let offs = Array.make (n + 1) start in
          for b = 0 to n - 1 do
            let d =
              longest (fun l -> if l.band = b then depth l else 0.) here
            in
            offs.(b + 1) <- offs.(b) +. d
          done;
          (offs.(n), List.map (fun l -> (l, offs.(l.band))) here @ acc)
    in
    let off, acc =
      List.fold_left tier_bands (on content s, []) [ 0; 1; 2; 3; 4 ]
    in
    (Float.max off (Float.max (reach s first 5) (reach s last 5)), acc)
  in
  let l, gl = side `Left and r, gr = side `Right in
  let t, gt = side `Top and b, gb = side `Bottom in
  let offs = gl @ gr @ gt @ gb in
  let offsets =
    List.filter_map
      (fun g -> Option.map (fun o -> (g.guide, o)) (List.assq_opt g offs))
      gs
  in
  { offsets; prot = { left = l; right = r; top = t; bottom = b }; inner }

(* [part em node] is [node] with each guide in the first band of its side and
   tier whose guides it lies a gap apart from. Titles are anchored at the start,
   the middle or the end of their side, so guides apart along a side stay apart
   along a longer one: parted at the shortest lengths a figure can take, its
   guides stay parted at the final ones. *)
let rec part em node =
  let gap = em *. Guide.gap_em in
  let apart (a : laid) (b : laid) =
    let a0, a1 = along a.guide and b0, b1 = along b.guide in
    a1 +. gap <= b0 || b1 +. gap <= a0
  in
  let put placed (l : laid) =
    let mate b (m : laid) =
      m.band = b && stacked m
      && equal_side m.guide.spec.side l.guide.spec.side
      && tier m = tier l
    in
    let rec first b =
      if List.for_all (apart l) (List.filter (mate b) placed) then b
      else first (b + 1)
    in
    let band = if stacked l then first 0 else 0 in
    placed @ [ { l with band } ]
  in
  let guides = List.fold_left put [] (guides_of node) in
  match node with
  | Panel p -> Panel { p with guides }
  | Grid g ->
      let cells =
        List.map (fun c -> { c with node = part em c.node }) g.cells
      in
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
type aspect = { ratio : float; sides : ask list * ask list }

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

(* [needs em guides] is the width and the height that [guides] need: an inside
   legend needs its box and a pad on each side. *)
let needs em guides =
  let pad = 2. *. em *. Guide.pad_em in
  List.fold_left
    (fun (w, h) { guide = g; _ } ->
      match (Guide.inside g.spec, g.bounds) with
      | Some _, Some b ->
          (Float.max w (Box2.w b +. pad), Float.max h (Box2.h b +. pad))
      | Some _, None -> (w, h)
      | None, _ ->
          if horizontal g.spec.side then (Float.max w g.least, h)
          else (w, Float.max h g.least))
    (0., 0.) guides

(* [natural em unit node b] is the least width and height of [node], of bands
   [b], [unit] being the data area a track of weight [1.] has at least. *)
let rec natural em unit node b =
  match node with
  | Panel p -> (
      let w, h = needs em p.guides in
      (* A panel with an aspect fits its box in its cell, so the box holds what
         the cell must hold only if both lengths ask for it. *)
      let lx, ly = p.least in
      let w = Float.max w lx and h = Float.max h ly in
      match p.ratio with
      | None -> (w, h)
      | Some r ->
          (Float.max w (width p.rooms r h), Float.max h (height p.rooms r w)))
  | Grid g ->
      let m = measure em unit g b in
      let rows = aspect_rows m m.cols_least in
      (sum m.cols_least +. sum m.cgaps, sum rows +. sum m.rgaps)

and measure em (uw, uh) g b =
  let cells =
    List.map2
      (fun c b -> (c, b.prot, natural em (uw, uh) c.node b))
      g.cells b.inner
  in
  let gaps n first last before after =
    Array.init
      (max 0 (n - 1))
      (fun j ->
        let most f sel =
          List.fold_left
            (fun d (c, p, _) -> if sel c then Float.max d (f p) else d)
            0. cells
        in
        most before (fun c -> last c = j)
        +. most after (fun c -> first c = j + 1)
        +. (em *. Guide.gap_em))
  in
  let nc = Array.length g.widths and nr = Array.length g.heights in
  let cgaps =
    gaps nc
      (fun c -> c.c0)
      (fun c -> c.c0 + c.nc - 1)
      (fun (p : Guide.sides) -> p.right)
      (fun p -> p.left)
  in
  let rgaps =
    gaps nr
      (fun c -> c.r0)
      (fun c -> c.r0 + c.nr - 1)
      (fun (p : Guide.sides) -> p.bottom)
      (fun p -> p.top)
  in
  let aspects =
    List.filter_map
      (fun (c, _, _) ->
        match c.node with
        | Panel { ratio = Some ratio; rooms; _ } when c.nr = 1 && c.nc = 1 ->
            Some (c, { ratio; sides = rooms })
        | _ -> None)
      cells
  in
  (* The node's own guides need lengths that span all its tracks. *)
  let w, h = needs em g.guides in
  let cols_least =
    least g.widths (Array.make nc uw)
      ((0, nc, w) :: List.map (fun (c, _, (w, _)) -> (c.c0, c.nc, w)) cells)
      cgaps
  in
  (* A row holding a panel with an aspect takes its height from its column. *)
  let rows_least =
    let unit = Array.make nr uh in
    List.iter (fun (c, _) -> unit.(c.r0) <- 0.) aspects;
    least g.heights unit
      ((0, nr, h) :: List.map (fun (c, _, (_, h)) -> (c.r0, c.nr, h)) cells)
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

let solve_grid em unit g b w h =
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
  if sum rows <= avail_h || m.aspects = [] then done_ cols slack_x rows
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
  let ulp = 4. *. Float.epsilon *. Float.abs (Box2.maxy box) in
  let ulp_x = 4. *. Float.epsilon *. Float.abs (Box2.maxx box) in
  let hw = height rooms r w and wh = width rooms r h in
  let short = hw < h -. ulp && wh <= w +. ulp_x in
  let w', h' = if h +. ulp >= hw && not short then (w, hw) else (wh, h) in
  Box2.v
    (Box2.minx box +. ((w -. w') /. 2.))
    (Box2.miny box +. ((h -. h') /. 2.))
    w' h'

(* [geometry em unit node b box] is the data hulls of [node], of bands [b],
   placed in [box]. *)
let rec geometry em unit node b box =
  match node with
  | Panel { ratio = None; _ } -> { hull = box; kids = [] }
  | Panel { ratio = Some r; rooms; _ } ->
      { hull = fit_aspect rooms r box; kids = [] }
  | Grid g ->
      let t = solve_grid em unit g b (Box2.w box) (Box2.h box) in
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
      let hull =
        match kids with
        | [] -> box
        | k :: ks -> List.fold_left (fun h k -> Box2.union h k.hull) k.hull ks
      in
      { hull; kids }

(* [origin hull side o] is the origin of the frame of [side] of [hull], [o]
   beyond it. *)
let origin hull (side : side) o =
  match side with
  | `Top -> P2.v (Box2.minx hull) (Box2.miny hull -. o)
  | `Bottom -> P2.v (Box2.minx hull) (Box2.maxy hull +. o)
  | `Left -> P2.v (Box2.minx hull -. o) (Box2.miny hull)
  | `Right -> P2.v (Box2.maxx hull +. o) (Box2.miny hull)

(* [corner em hull c g] is the origin of the frame of the inside legend [g]
   that puts its bounds at the place [c] of [hull], a pad from the edges it
   meets and centred along those it does not. *)
let corner em hull c (g : Guide.t) =
  let b = Option.get g.bounds and pad = em *. Guide.pad_em in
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

(* [placed em node geo] is each laid guide of [node] with the origin of its
   frame on the page, those of its cells first. *)
let placed em node geo =
  let add hull acc ((g : Guide.t), o) = (g, origin hull g.spec.side o) :: acc in
  let inside hull acc (l : laid) =
    match (Guide.inside l.guide.spec, l.guide.bounds) with
    | Some c, Some _ -> (l.guide, corner em hull c l.guide) :: acc
    | _ -> acc
  in
  let rec go acc node geo b =
    let acc =
      match node with
      | Panel _ -> acc
      | Grid g ->
          List.fold_left2
            (fun acc c (k, b) -> go acc c.node k b)
            acc g.cells
            (List.combine geo.kids b.inner)
    in
    let acc = List.fold_left (add geo.hull) acc b.offsets in
    List.fold_left (inside geo.hull) acc (guides_of node)
  in
  List.rev (go [] node geo (bands node))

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

(* [span shown hull g length] is the interval along its side that [g] aligns to:
   for the title of axes or headers, the hull of the labelled axes and headers
   [shown] it titles, along their side, or, for a title above a vertical side,
   across it, from the left edge of their texts. *)
let span shown hull (g : Guide.spec) length =
  match g.kind with
  | Axis { scale; part = Scale_title { side; _ }; _ } -> (
      let serves ((g' : Guide.t), _) =
        equal_side g'.spec.side side
        &&
        match g'.spec.kind with
        | Axis { scale = i; part = Ticks { labelled = true } | Header _; _ } ->
            i = scale
        | Axis _ | Legend _ | Title _ | Frame -> false
      in
      let along = equal_side g.side side in
      let extent ((g' : Guide.t), o) =
        if along && horizontal side then [ (P2.x o, P2.x o +. g'.length) ]
        else if along then [ (P2.y o, P2.y o +. g'.length) ]
        else
          List.filter_map
            (function
              | Guide.Text p | Label p ->
                  let b = Guide.text_box p in
                  Some (P2.x o +. Box2.minx b, P2.x o +. Box2.maxx b)
              | Line _ | Rules _ | Grid_lines _ | Bar _ | Swatch _ -> None)
            g'.elements
      in
      match List.concat_map extent (List.filter serves shown) with
      | [] -> (0., length)
      | e :: es ->
          let lo, hi =
            List.fold_left
              (fun (lo, hi) (a, b) -> (Float.min lo a, Float.max hi b))
              e es
          in
          let start =
            if along && not (horizontal side) then Box2.miny hull
            else Box2.minx hull
          in
          (lo -. start, hi -. start))
  | Axis _ | Legend _ | Title _ | Frame -> (0., length)

(* [map f node geo] is [node] with the guides [gs] of each of its nodes
   replaced by [f hull gs], [hull] the node's data hull in [geo]. *)
let rec map f node geo =
  match node with
  | Panel p -> Panel { p with guides = f geo.hull p.guides }
  | Grid g ->
      let cell c k = { c with node = map f c.node k } in
      let cells = List.map2 cell g.cells geo.kids in
      Grid { g with cells; guides = f geo.hull g.guides }

let rec strip = function
  | Panel p -> Panel { p with guides = [] }
  | Grid g ->
      let cell c = { c with node = strip c.node } in
      Grid { g with cells = List.map cell g.cells; guides = [] }

(* [lay em cx asks slot node geo] is [node] with its guides laid out at the
   lengths of [geo], axes keeping the rooms of [asks]: axes and headers first,
   then the titles, which align to their labels, and legends. [slot x] is the
   specification of the guide [x], the length its rows wrap at if frozen, and
   its band if parted; a guide not parted takes a band of its own, numbered by
   its place. *)
let lay em cx asks slot node geo =
  let one hull shown k x =
    let spec, wrap, band = slot x in
    let length = guide_length em hull spec in
    let wrap = Option.value wrap ~default:length in
    let across = across hull spec.side in
    let span = span shown hull spec length in
    let rooms = axis_rooms asks spec length in
    let side = axis_side asks spec in
    let guide = Guide.lay cx spec ~length ~rooms ~side ~across ~wrap ~span in
    { guide; band = Option.value band ~default:k }
  in
  let axis hull k x =
    let spec, _, _ = slot x in
    let l =
      if rank (Guide.tier spec.kind) > 1 then None else Some (one hull [] k x)
    in
    (k, x, l)
  in
  let axes = map (fun hull xs -> List.mapi (axis hull) xs) node geo in
  let shown =
    placed em
      (map (fun _ xs -> List.filter_map (fun (_, _, l) -> l) xs) axes geo)
      geo
  in
  let guide hull (k, x, l) =
    match l with Some l -> l | None -> one hull shown k x
  in
  map (fun hull xs -> List.map (guide hull) xs) axes geo

(* Laid-out figures *)

type panel = {
  id : id;
  box : Box2.t;
  domain : Box2.t;
  projection : Coord.projection;
}

type t = {
  resolved : Resolved.t;
  theme : Theme.t;
  asks : asks; (* On the sides of each scale of the resolved figure. *)
  cx : Guide.cx; (* Its measurements. *)
  page : float * float;
  lpanels : (panel * Coord.t) list;
  frozen : Ticks.t array; (* Per scale of the resolved figure. *)
  guides : Guide.t list; (* On the page, in drawing order. *)
  lwarnings : warning list;
}

exception Needs of float * float

(* [up x] is [x] rounded up to the hundredth of a point that sizes are named
   in. *)
let up x =
  let y = x *. 100. in
  (* Past [max_float / 100], every float is a whole number of hundredths. *)
  if Float.is_finite y then Float.ceil y /. 100. else x

(* [solve em unit size ~final root] is the data hulls of [root] at [size] and
   the page's size. In the [final] solve, a figure too small for [root] raises
   [Needs] with a larger size. *)
let solve em unit size ~final root =
  let b = bands root in
  let p = b.prot and nw, nh = natural em unit root b in
  let m = em *. margin_em in
  let ow = m +. p.left +. p.right +. m and oh = m +. p.top +. p.bottom +. m in
  if not (Float.is_finite (ow +. nw) && Float.is_finite (oh +. nh)) then
    err "layout" "the figure needs lengths beyond the range of floats";
  let page, cw, ch =
    match size with
    | Size.Panels _ -> ((ow +. nw, oh +. nh), nw, nh)
    | Size.Figure (w, h) ->
        let cw = w -. ow and ch = h -. oh in
        if final && (w < ow +. nw || h < oh +. nh) then begin
          raise
            (Needs (Float.max w (up (ow +. nw)), Float.max h (up (oh +. nh))))
        end;
        ((w, h), Float.max cw nw, Float.max ch nh)
  in
  (geometry em unit root b (Box2.v (m +. p.left) (m +. p.top) cw ch), page)

(* [check guides] raises if figure text of [guides] lacks a glyph, and is the
   warnings of category labels that do. *)
let check guides =
  let note (g : Guide.t) acc = function
    | Guide.Text p | Label p -> (
        if not p.data then Guide.check_mapped g.spec.id p.text p.set;
        match Guide.unmapped p.set with
        | None -> acc
        | Some chars ->
            ( g.spec.id,
              Format.asprintf
                "the label %a has %s, which no face of the theme has" Text.pp
                p.text chars )
            :: acc)
    | Line _ | Rules _ | Grid_lines _ | Bar _ | Swatch _ -> acc
  in
  let notes =
    List.fold_left
      (fun acc (g : Guide.t) -> List.fold_left (note g) acc g.elements)
      [] guides
  in
  dedupe (List.rev notes)

let attempt ?prev theme size (r : Resolved.t) =
  let scales = Array.of_list r.scales in
  let asks = gather theme r scales in
  (* The root sits in a grid of one cell, which gives a panel at the root the
     data area of [Size.panels]. *)
  let root =
    let cell = { r0 = 0; c0 = 0; nr = 1; nc = 1; node = build r asks scales } in
    let one = [| 1. |] in
    Grid
      {
        id = Nx.Ptree.Path.root;
        widths = one;
        heights = one;
        cells = [ cell ];
        guides = [];
      }
  in
  let cx = Guide.cx ?reused:(Option.map (fun l -> l.cx) prev) theme scales in
  let em = Theme.size theme in
  let unit =
    match size with Size.Panels (w, h) -> (w, h) | Size.Figure _ -> (0., 0.)
  in
  let solve ~final node = solve em unit size ~final node in
  (* Ticks are chosen along the image of the domain, the side less its
     rooms. *)
  let lengths spec node geo =
    let add hull acc x =
      let (g : Guide.spec) = spec x in
      let length = guide_length em hull g in
      (g, axis_image asks hull g length) :: acc
    in
    fold
      (fun acc n hull -> List.fold_left (add hull) acc (guides_of n))
      [] node geo
  in
  let spec (l : laid) = l.guide.spec in
  let geo, _ = solve ~final:false (strip root) in
  let cx = Guide.with_ticks (Guide.choose cx (lengths Fun.id root geo)) cx in
  let laid = lay em cx asks (fun g -> (g, None, None)) root geo in
  let geo, _ = solve ~final:false laid in
  let frozen = Guide.choose cx (lengths spec laid geo) in
  let cx = Guide.with_ticks frozen cx in
  (* With the frozen ticks, every guide in a band of its own and every
     horizontal legend one entry a row, a solve gives the shortest sides the
     figure can take: rows wrapped and bands shared at those lengths only
     lengthen them in the final solve, where they stay wrapped and shared. *)
  let laid = lay em cx asks (fun l -> (spec l, Some 0., None)) laid geo in
  let geo, _ = solve ~final:false laid in
  let laid =
    part em (lay em cx asks (fun l -> (spec l, None, None)) laid geo)
  in
  let geo, page = solve ~final:true laid in
  let laid =
    lay em cx asks (fun l -> (spec l, Some l.guide.wrap, Some l.band)) laid geo
  in
  let by_tier (g : Guide.t) (g' : Guide.t) =
    Int.compare (rank (Guide.tier g.spec.kind)) (rank (Guide.tier g'.spec.kind))
  in
  (* The layout places boxes from the top of the page, in reading order; the
     page has y up. *)
  let ph = snd page in
  let guides =
    List.stable_sort by_tier
      (List.map
         (fun (g, o) -> Guide.flip ph (Guide.move o g))
         (placed em laid geo))
  in
  let panel acc n box =
    match n with
    | Panel { id; coord; rooms = rx, ry; _ } ->
        let box = Guide.flip_box ph box in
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
  let flat acc n box =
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
  {
    resolved = r;
    theme;
    asks;
    cx;
    page;
    lpanels = List.rev (fold panel [] laid geo);
    frozen;
    guides;
    lwarnings = r.warnings @ flats @ notes;
  }

let layout ?prev ?(theme = Theme.default) size r =
  match attempt ?prev theme size r with
  | l -> l
  | exception Needs (w, h) ->
      (* The size a figure too small names is one that lays it out. Each named
         size is strictly larger than the one tried, and an attempt whose
         choices of ticks, rows and bands are those of the attempt before lays
         out at the size that attempt named. So the attempts are at most one
         more than the changes of choice up to the widest need: at most three
         retries over 15,000 random figures. *)
      let rec fits w h =
        (* The size tried is the one named, to the hundredth printed. *)
        let w = up w and h = up h in
        match attempt theme (Size.figure w h) r with
        | _ -> (w, h)
        | exception Needs (w, h) -> fits w h
      in
      let w, h = fits w h in
      err "layout" "the figure needs %s × %s pt, more than %a" (Float_print.f 2 w)
        (Float_print.f 2 h) Size.pp size

(* Observing and comparing *)

let size l = l.page
let panels l = List.map fst l.lpanels
let warnings l = l.lwarnings
let resolved l = l.resolved
let theme l = l.theme
let coords l = l.lpanels
let frozen l = l.frozen
let guides l = l.guides
let rooms l i axis length = room (asks_on l.asks i axis) length

let equal_panel (p, c) (p', c') =
  Nx.Ptree.Path.equal p.id p'.id
  && Box2.equal p.box p'.box
  && Box2.equal p.domain p'.domain
  && Coord.equal c c'

let equal l l' =
  Resolved.equal l.resolved l'.resolved
  && Theme.equal l.theme l'.theme
  && Float.equal (fst l.page) (fst l'.page)
  && Float.equal (snd l.page) (snd l'.page)
  && List.equal equal_panel l.lpanels l'.lpanels
  && Array.length l.frozen = Array.length l'.frozen
  && Array.for_all2 Ticks.equal l.frozen l'.frozen
  && List.equal Guide.equal l.guides l'.guides
  && List.equal Resolved.equal_warning l.lwarnings l'.lwarnings

(* Formatting *)

let pp_ticks ppf (F f, t) =
  Format.fprintf ppf "@[<hov 2>%S %a%a@ %a@]" f.name Channel.pp_kind f.kind
    (Format.pp_print_option (fun ppf p -> Format.fprintf ppf " in %a" pp_id p))
    (Resolved.panel_of f.key) Ticks.pp t

let pp ppf l =
  let w, h = l.page in
  Format.fprintf ppf "@[<v>layout %a × %a" Float_print.pp w Float_print.pp h;
  List.iter
    (fun (p, c) ->
      Format.fprintf ppf "@,panel %a %a %a" pp_id p.id Guide.pp_box p.box
        Coord.pp c;
      if not (Box2.equal p.domain p.box) then
        Format.fprintf ppf " domain %a" Guide.pp_box p.domain)
    l.lpanels;
  List.iter (Format.fprintf ppf "@,%a" Guide.pp) l.guides;
  Format.fprintf ppf "@,@[<v 2>ticks";
  List.iteri
    (fun i s -> Format.fprintf ppf "@,%a" pp_ticks (s, l.frozen.(i)))
    l.resolved.scales;
  Format.fprintf ppf "@]";
  if l.lwarnings <> [] then begin
    Format.fprintf ppf "@,@[<v 2>warnings";
    List.iter (Format.fprintf ppf "@,%a" pp_warning) l.lwarnings;
    Format.fprintf ppf "@]"
  end;
  Format.fprintf ppf "@]"
