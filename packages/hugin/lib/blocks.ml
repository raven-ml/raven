(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

module Text = Hugin_text.Text
module Literal = Hugin_literal.Literal
module Scale = Hugin_kit.Scale
open Common
open Figure
open Arrange
open Resolved
open Rooms

let horizontal = Guide.horizontal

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

(* [all g] is the block of every cell of [g]. *)
let all g = List.mapi (fun i _ -> i) g.cells
let path id segs = Nx.Ptree.Path.(v (segments id @ segs))

let rec holds node pid =
  match node with
  | Panel p -> Nx.Ptree.Path.equal p.id pid
  | Grid g -> List.exists (fun c -> holds c.node pid) g.cells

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

let is_page id = Nx.Ptree.Path.equal id Nx.Ptree.Path.root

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
