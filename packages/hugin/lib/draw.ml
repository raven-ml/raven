(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Drawing

   [draw] paints a laid-out figure: the paper, then each panel's marks over its
   grid lines and inside legends, then the axes, headers, legends and titles.
   Marks clip their positions to the panel's domain, not their ink, so the stage
   clips nothing. A mark is drawn one cell at a time: its facet channels put
   each of its rows in a panel, and in each panel its reducer may draw the rows
   in its stead, reading only what it draws; its draw function draws the others,
   and the large images of what it draws are gathered. *)

open Hugin_float_text
module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Affine = Hugin_gg.Affine
module Path = Hugin_gg.Path
module Stroke = Hugin_gg.Stroke
module Color = Hugin_gg.Color
module Picture = Hugin_vg.Picture
module Renderable = Hugin_vg.Renderable
module Raster = Hugin_vg_raster
module Scale = Hugin_kit.Scale
module Time = Hugin_kit.Time
module Dash = Hugin_kit.Dash
open Common
open Channel
open Figure
open Arrange
open Resolved

(* Derived lengths, in em *)

let grid_em = 0.06

(* Opacities of the ink *)

let label_alpha = 0.75 (* Tick and legend labels. *)
let rule_alpha = 0.6 (* Axis lines and ticks. *)
let grid_alpha = 0.2

(* Reducer thresholds *)

let raster_rows = 20_000
let m4_rows = 4 (* Rows per device-pixel column. *)
let small_cells = 1_000_000
let sparse_cells = 64 (* Cells per row. *)

(* Panels *)

type t = {
  renderable : Renderable.t;
  warnings : warning list;
  layout : Layout.t;
  density : float;
}

(* Context *)

type cx = {
  ctx : Read.ctx;
  density : float;
  layout : Layout.t;
  sheet : Layout.sheet;
  resolved : Resolved.t;
}

let em cx k = k *. Theme.size (Read.theme cx.ctx)
let page_h cx = snd (Layout.size cx.layout)
let ink cx = Theme.ink (Read.theme cx.ctx)

(* [fractions cx box i axis] is the rooms that the scale [i] keeps along [axis]
   in a panel of box [box], as fractions of its side. *)
let fractions cx box i (axis : Role.axis) =
  let l = match axis with X -> Box2.w box | Y -> Box2.h box in
  if not (l > 0.) then (0., 0.)
  else
    let a, b = Layout.rooms cx.layout i axis l in
    (a /. l, b /. l)

(* [domain p] is the domain of the panel [p] in its normalised positions, which
   run up from its bottom edge: the unit square along a side of no length. *)
let domain (p : Layout.panel) =
  let b = p.box and d = p.domain in
  let w = Box2.w b and h = Box2.h b in
  let x0, x1 =
    if w > 0. then
      ((Box2.minx d -. Box2.minx b) /. w, (Box2.maxx d -. Box2.minx b) /. w)
    else (0., 1.)
  and y0, y1 =
    if h > 0. then
      ((Box2.miny d -. Box2.miny b) /. h, (Box2.maxy d -. Box2.miny b) /. h)
    else (0., 1.)
  in
  Box2.of_pts (P2.v x0 y0) (P2.v x1 y1)

(* [faded cx a] is the ink at [a] times its opacity. *)
let faded cx a =
  let ink = ink cx in
  Color.with_alpha (Color.alpha ink *. a) ink

(* [reading mid f] is [f ()], which reads the tensors of the mark [mid], with
   the errors of reading them naming the mark. *)
let reading mid f =
  try f () with Invalid_argument msg -> err "draw" "%a: %s" pp_id mid msg

(* Tagging *)

(* [tagged id index p] is [p] tagged with [id] and the rows [index], instance by
   instance if it is a stamp of one instance per row. *)
let tagged id index p =
  let tag = { Picture.id; rows = Picture.Rows index } in
  match p with Picture.Empty -> Picture.empty | _ -> Picture.tag tag p

(* Reducers *)

let device_pixels cx box =
  let d = cx.density in
  Box2.w box *. d *. Box2.h box *. d

(* [aligned cx box] is the smallest box of whole device pixels holding [box]. *)
let aligned cx box =
  let d = cx.density in
  let lo v = Float.floor (v *. d) /. d and hi v = Float.ceil (v *. d) /. d in
  let x0 = lo (Box2.minx box) in
  (* Device rows are counted from the top of the page. *)
  let h = page_h cx in
  let r0 = Float.floor ((h -. Box2.maxy box) *. d)
  and r1 = Float.ceil ((h -. Box2.miny box) *. d) in
  Box2.v x0 (h -. (r1 /. d)) (hi (Box2.maxx box) -. x0) ((r1 -. r0) /. d)

(* [rasterised cx p] is [p] as one image painted by the raster renderer at the
   density, over the device pixels its bounds reach. *)
let rasterised cx p =
  match Picture.bounds p with
  | None -> Picture.empty
  | Some b ->
      let window = aligned cx b in
      let w = Box2.w window and h = Box2.h window in
      if w <= 0. || h <= 0. then Picture.empty
      else
        let moved =
          Picture.transform
            (Affine.translate (-.Box2.minx window) (-.Box2.miny window))
            p
        in
        let px = Raster.render ~density:cx.density (Renderable.v w h moved) in
        Picture.image window px

(* [band_cells cx reads index] is the number of categories of the band scale
   that the binding [index] reads, if it has no padding. *)
let band_cells cx reads index =
  match reads.(index) with
  | None -> None
  | Some i -> (
      let (F f) = cx.ctx.scales.(i) in
      match f.kind with
      | Categorical ->
          let n = Scale.band_count f.scale in
          if n > 0 && Float.equal (Scale.bandwidth f.scale) (1. /. float n) then
            Some n
          else None
      | Quantitative | Temporal -> None)

let binding_index m (role : _ Role.t) =
  let rec go i = function
    | [] -> None
    | B b :: rest ->
        if String.equal b.role.name role.name then Some i else go (i + 1) rest
  in
  go 0 m.bindings

let binds m role = Option.is_some (find_binding role m.bindings)

(* [scaled m role] is [true] iff the scale that [role] reads puts the rows of
   [m] where they are drawn: no [map_range] and no stack moves them. *)
let scaled m role =
  match find_binding role m.bindings with
  | None -> true
  | Some (B b) -> (not (Channel.mapped b.ch)) && Option.is_none b.stack

let row_of = function Read.All -> Fun.id | Read.Rows r -> fun k -> r.(k)

(* [count m sel] is the number of rows [sel] selects of [m]. *)
let count m = function
  | Read.All -> Array.fold_left ( * ) 1 m.shape
  | Read.Rows r -> Array.length r

(* [colours cx rows] is the colour each of [rows] paints its cell with:
   transparent where it is dropped. *)
let colours cx (rows : Rows.t) =
  let n = Rows.length rows in
  let fills =
    match Rows.get rows Role.fill with
    | Some cs -> cs
    | None -> Array.make n (Theme.accent (Read.theme cx.ctx))
  in
  let os = Rows.get rows Role.opacity in
  Array.mapi
    (fun i c ->
      if rows.Rows.dropped.(i) then Color.transparent
      else
        match os with
        | None -> c
        | Some os -> Color.with_alpha (Color.alpha c *. os.(i)) c)
    fills

let byte v = Float.to_int (Float.round (255. *. Float.min 1. (Float.max 0. v)))

(* [image h w at] is the RGBA image whose pixel [(i, j)] is [at i j]. *)
let image h w at =
  let a = Array.make (h * w * 4) 0 in
  for i = 0 to h - 1 do
    for j = 0 to w - 1 do
      let c = at i j and o = ((i * w) + j) * 4 in
      a.(o) <- byte (Color.r c);
      a.(o + 1) <- byte (Color.g c);
      a.(o + 2) <- byte (Color.b c);
      a.(o + 3) <- byte (Color.alpha c)
    done
  done;
  Nx.create Nx.uint8 [| h; w; 4 |] a

(* [cells cx m panel reads ~rows ~full ~few sel] is the image whose pixels are
   the cells of the rows [sel], if they draw as one: [x] and [y] read band
   scales without padding that place the rows ([scaled]), the mark binds no
   [x2], [y2], inner bands or [stroke], no two rows share a cell, and the cells
   are at most [small_cells] or [sparse_cells] for each row, since they are held
   whole. Past 4 × 4 cells per device pixel, only the rows of the cells that
   raster output samples are read. *)
let cells cx m (panel : Layout.panel) reads ~rows ~full ~few sel =
  match (binding_index m Role.x, binding_index m Role.y) with
  | Some xi, Some yi
    when scaled m Role.x && scaled m Role.y
         && not
              (binds m Role.x2 || binds m Role.y2 || binds m Role.x_in
             || binds m Role.y_in || binds m Role.stroke) -> (
      match (band_cells cx reads xi, band_cells cx reads yi) with
      | Some nx, Some ny
        when nx * ny <= Int.max small_cells (sparse_cells * count m sel) -> (
          let pos = rows (Some [ Role.x.name; Role.y.name ]) full sel in
          let paint = Some [ Role.fill.name; Role.opacity.name ] in
          let us = Option.get (Rows.normalized pos Role.x)
          and vs = Option.get (Rows.normalized pos Role.y) in
          let cell = Array.make (nx * ny) (-1) and shared = ref false in
          let clamp n v = Int.max 0 (Int.min (n - 1) v) in
          Array.iteri
            (fun k u ->
              let v = vs.(k) in
              if
                (not pos.Rows.dropped.(k))
                && Float.is_finite u && Float.is_finite v
              then begin
                let j = clamp nx (Float.to_int (Float.floor (u *. float nx)))
                and i =
                  clamp ny (Float.to_int (Float.floor ((1. -. v) *. float ny)))
                in
                let c = (i * nx) + j in
                if cell.(c) >= 0 then shared := true else cell.(c) <- k
              end)
            us;
          if !shared then None
          else
            let proj = panel.projection and c = pos.Rows.cut in
            let box =
              Box2.of_pts
                (Coord.point proj (Box2.minx c) (Box2.maxy c))
                (Coord.point proj (Box2.maxx c) (Box2.miny c))
            in
            let tag =
              {
                Picture.id = pos.Rows.id;
                rows = Picture.Cells { box; width = nx; height = ny };
              }
            in
            let at_cell cs i j =
              let k = cell.((i * nx) + j) in
              if k < 0 then Color.transparent else cs k
            in
            match
              Pixels.plan ~density:cx.density ~h:(page_h cx) box ~rows:ny
                ~cols:nx
            with
            | None ->
                let cs = colours cx (rows paint full sel) in
                let px = image ny nx (at_cell (fun k -> cs.(k))) in
                Some (Picture.tag tag (Picture.image box px))
            | Some plan ->
                (* The rows of the sampled cells, read where they live. *)
                let wanted = Hashtbl.create 1024 in
                Array.iter
                  (fun i ->
                    if i >= 0 then
                      Array.iter
                        (fun j ->
                          if j >= 0 then
                            let k = cell.((i * nx) + j) in
                            if k >= 0 then Hashtbl.replace wanted k ())
                        plan.cols)
                  plan.rows;
                let ks =
                  Array.of_list
                    (List.sort Int.compare
                       (Hashtbl.fold (fun k () acc -> k :: acc) wanted []))
                in
                let row = row_of sel in
                let cs =
                  colours cx (rows paint few (Read.Rows (Array.map row ks)))
                in
                let at = Hashtbl.create (Array.length ks) in
                Array.iteri (fun p k -> Hashtbl.replace at k cs.(p)) ks;
                let colour i j =
                  let i = plan.rows.(i) and j = plan.cols.(j) in
                  if i < 0 || j < 0 then Color.transparent
                  else at_cell (Hashtbl.find at) i j
                in
                let px =
                  image (Array.length plan.rows) (Array.length plan.cols) colour
                in
                Some (Picture.tag tag (Picture.image plan.window px)))
      | _ -> None)
  | _ -> None

(* [quantities shape ~role l s] is the quantities of the lift [l] in a mark of
   shape [shape], where they live, its missing rows, if any, and the fitted
   scale that reads them, if [s] reads quantities or instants. *)
let quantities : type d.
    int array ->
    role:string ->
    d lift ->
    fitted ->
    (Nx.host Nx.float64_t * Nx.host Nx.bool_t option * float Scale.t) option =
 fun shape ~role l (F f) ->
  match (kind l, f.kind) with
  | Quantitative, Quantitative ->
      let (Lift.Quantities q) = Lift.eval shape ~role l f.spec in
      Some (q.values, q.miss.rows, f.scale)
  | Temporal, Temporal ->
      (* Instants are normalised on the host, and the identity on [0, 1]
         reads them. *)
      let (Lift.Instants i) = Lift.eval shape ~role l f.spec in
      let normalize = Scale.normalize f.scale in
      let us =
        Array.map
          (fun n -> normalize (Time.v i.resolution n))
          (Nx.to_array i.counts)
      in
      Some
        ( Nx.create Nx.float64 (Nx.shape i.counts) us,
          i.miss.rows,
          Scale.linear ~domain:(0., 1.) () )
  | _ -> None

(* [runs edges ~inside ~dropped x y] is the increasing positions of the rows M4
   keeps among those of the series, the rows of the [[|s; n|]] tensors [x] and
   [y], that [inside] puts in the panel, all by default, if they have more than
   [m4_rows] rows per run: of each run of consecutive rows in one column, its
   first, last, lowest and highest rows, and of each run of rows that [dropped]
   drops, none by default, its first. A row's column is the bin the [edges] put
   its [x] in, found where the data lives. Runs are numbered by a running count
   of their starts, so that [s * n] rows cost [O (s * n)] whatever their gaps.
   With fewer rows per run, as where [x] is in no order, keeping four of each
   would keep most rows. *)
let runs edges ~inside ~dropped xt yt =
  let s = (Nx.shape xt).(0) and last = (Nx.shape xt).(1) in
  let n = s * last in
  let p = Nx.arange Nx.int64 0 n 1 in
  let none = Nx.full Nx.int64 [| n |] (-1L) in
  let only k = match inside with None -> k | Some i -> Nx.logical_and k i in
  let valid =
    match dropped with
    | None -> inside
    | Some d -> Some (only (Nx.logical_not d))
  in
  (* A dropped row's column is [-1], so that a run of them is one bin. *)
  let col = Nx.flatten (Nx.searchsorted ~side:`Right edges xt) in
  let col = match dropped with None -> col | Some d -> Nx.where d none col in
  (* Each row's predecessor's column, [-2] for the first row of its series in
     the panel. *)
  let shifted t =
    Nx.flatten
      (Nx.concatenate ~axis:1
         [
           Nx.full Nx.int64 [| s; 1 |] (-2L);
           Nx.slice [ A; R (0, last - 1) ] (Nx.reshape [| s; last |] t);
         ])
  in
  let prev =
    match inside with
    | None -> shifted col
    | Some inside ->
        let before =
          shifted
            (Nx.cummax ~axis:1
               (Nx.reshape [| s; last |] (Nx.where inside p none)))
        in
        Nx.where (Nx.less_s before 0L)
          (Nx.full Nx.int64 [| n |] (-2L))
          (Nx.take (Nx.maximum_s before 0L) col)
  in
  let starts = only (Nx.not_equal col prev) in
  let run = Nx.sub_s (Nx.cumsum (Nx.cast Nx.int64 starts)) 1L in
  let bins = Int64.to_int (Nx.item [ n - 1 ] run) + 1 in
  let rows =
    match inside with
    | None -> n
    | Some i -> Int64.to_int (Nx.item [] (Nx.sum (Nx.cast Nx.int64 i)))
  in
  if rows <= m4_rows * bins then None
  else
    let within = function None -> run | Some m -> Nx.where m run none in
    let any_bin = within inside and valid_bin = within valid in
    let scatter combine bin values init =
      Nx.scatter ~combine ~axis:0 bin values init
    in
    let unset = Nx.full Nx.int64 [| bins |] Int64.max_int in
    let yv = Nx.flatten yt in
    let extreme combine init =
      let e =
        scatter combine valid_bin yv (Nx.full Nx.float64 [| bins |] init)
      in
      let hit = Nx.equal yv (Nx.take valid_bin e) in
      let hit =
        match valid with None -> hit | Some v -> Nx.logical_and v hit
      in
      scatter Min valid_bin
        (Nx.where hit p (Nx.full_like p Int64.max_int))
        unset
    in
    (* The kept rows are marked where the data lives, the unset ends of bins
       ([-1] and [max_int]) falling outside and being dropped, and read once, in
       order. *)
    let kept =
      List.fold_left
        (fun marks rows ->
          Nx.scatter ~axis:0 rows (Nx.full Nx.bool [| bins |] true) marks)
        (Nx.full Nx.bool [| n |] false)
        [
          scatter Min any_bin p unset;
          scatter Max valid_bin p (Nx.full Nx.int64 [| bins |] (-1L));
          extreme Max Float.neg_infinity;
          extreme Min Float.infinity;
        ]
    in
    Some (Array.map Int64.to_int (Nx.to_array (Nx.positions kept)))

(* [undashed m] is [true] iff [m] binds no dash other than the constant solid
   one: a reduced path moves the phase of a dash pattern along it. *)
let undashed m =
  match find_binding Role.dash m.bindings with
  | None -> true
  | Some (B b) -> (
      match
        (Role.equal_range b.role.range Role.Dashes, Channel.constant b.ch)
      with
      | Some Type.Equal, Some d -> Dash.equal d Dash.solid
      | _ -> false)

(* [m4 cx m panel reads mask] is the rows of [m] that M4 keeps of those that
   [mask] puts in [panel], as [runs] finds them, if it applies: the series have
   more than [m4_rows] rows per device-pixel column, their channels other than
   positions and facets are constant along them, and their scales place them
   ([scaled]). A column is cut at the domain's ends, and the rows beyond the
   outer edges make one more bin on each side. When the facets are constant
   along the series, only the panel's series are read; otherwise the rows of
   other panels are skipped, so that they neither join nor split a run, as they
   are absent from the panel's drawing. *)
let m4 cx m (panel : Layout.panel) reads mask =
  let shape = m.shape in
  let rank = Array.length shape in
  let last = if rank = 0 then 0 else shape.(rank - 1) in
  let d = cx.density and box = panel.box in
  let p0 = Float.floor (Box2.minx box *. d) in
  let w = Float.to_int (Float.ceil (Box2.maxx box *. d) -. p0) in
  let constant (B b) =
    match b.role.use with
    | Position { far = false; _ } | Facet _ -> true
    | _ -> not (Channel.varies shape b.ch (-1))
  in
  let facet_varies (B b) =
    match b.role.use with
    | Facet _ -> Channel.varies shape b.ch (-1)
    | _ -> false
  in
  let read role =
    match binding_index m role with
    | None -> None
    | Some index -> (
        match (List.nth m.bindings index, reads.(index)) with
        | B b, Some i ->
            Option.bind (data b.ch) (fun dt ->
                quantities shape ~role:b.role.name dt.lift cx.ctx.scales.(i))
        | B _, None -> None)
  in
  (* The values of [x] at the device-pixel edges and at the domain's ends, where
     [Mark.project] cuts the path, so that no column holds rows on both sides of
     a cut. *)
  let edges sx (a, b) =
    let device c =
      let x = (p0 +. float c) /. d in
      Option.bind
        (Coord.invert panel.projection (P2.v x (Box2.miny box)))
        (fun (u, _) -> Scale.invert sx ((u -. a) /. (1. -. a -. b)))
    in
    (* A row on an edge lies in the bin after it, so the upper end is moved up
       by an ulp, for the domain's ends to lie in it. *)
    let ends =
      match (Scale.invert sx 0., Scale.invert sx 1.) with
      | Some a, Some b ->
          [ Some (Float.min a b); Some (Float.succ (Float.max a b)) ]
      | _ -> [ None ]
    in
    let all = ends @ List.init (w + 1) device in
    if List.exists Option.is_none all then None
    else
      let all = List.sort Float.compare (List.map Option.get all) in
      Some (Nx.create Nx.float64 [| w + 3 |] (Array.of_list all))
  in
  let applies =
    rank > 0 && w > 0
    && last > m4_rows * w
    && List.for_all constant m.bindings
    && scaled m Role.x && scaled m Role.y && undashed m
  in
  let x_rooms =
    match binding_index m Role.x with
    | Some index -> (
        match reads.(index) with
        | Some i -> fractions cx box i X
        | None -> (0., 0.))
    | None -> (0., 0.)
  in
  match (applies, read Role.x, read Role.y) with
  | true, Some (x, mx, sx), Some (y, my, _) -> (
      match edges sx x_rooms with
      | None -> None
      | Some edges -> (
          let series = Array.fold_left ( * ) 1 shape / last in
          let grid t =
            Nx.reshape [| series; last |] (Nx.broadcast_to shape t)
          in
          (* The rows missing [x] or [y], none if no row is. *)
          let missing =
            match (mx, my) with
            | None, m | m, None -> m
            | Some a, Some b -> Some (Nx.logical_or a b)
          in
          let missing =
            Option.bind missing (fun d ->
                if Nx.item [] (Nx.any d) then Some d else None)
          in
          let rows = Option.map (fun r -> Read.Rows r) in
          let dropped pick =
            Option.map (fun d -> Nx.flatten (pick d)) missing
          in
          match mask with
          | `All ->
              rows
                (runs edges ~inside:None ~dropped:(dropped grid) (grid x)
                   (grid y))
          | `Mask k when List.exists facet_varies m.bindings ->
              let inside = Some (Nx.flatten (grid k)) in
              rows
                (runs edges ~inside ~dropped:(dropped grid) (grid x) (grid y))
          | `Mask k ->
              let ends = Array.copy shape in
              ends.(rank - 1) <- 1;
              let ks = Nx.reshape [| series |] (Nx.broadcast_to ends k) in
              let ids = Nx.positions ks in
              if Nx.numel ids = 0 then Some (Read.Rows [||])
              else
                let pick t = Nx.take ~axis:0 ids (grid t) in
                let kept =
                  runs edges ~inside:None ~dropped:(dropped pick) (pick x)
                    (pick y)
                in
                let ids = Nx.to_array ids in
                let row q =
                  (Int64.to_int ids.(q / last) * last) + (q mod last)
                in
                rows (Option.map (Array.map row) kept)))
  | _ -> None

(* Marks *)

(* A panel being drawn: its facet panel, layout and the pictures and warnings of
   its marks so far, latest first. *)
type target = {
  fp : Resolved.panel;
  panel : Layout.panel;
  axes : Rows.fitted option * Rows.fitted option;
  mutable pictures : Picture.t list;
  mutable notes : warning list;
}

(* [cut box p] is [p] painted only within [box], or [p] itself where it paints
   nothing beyond [box], so that a clip that cuts nothing costs nothing. Bounds
   beyond the range of floats pass the box. *)
let cut box p =
  let clipped () = Picture.clip (Path.rect box) p in
  match Picture.bounds p with
  | exception Invalid_argument _ -> clipped ()
  | None -> p
  | Some b ->
      if
        Box2.minx b >= Box2.minx box
        && Box2.miny b >= Box2.miny box
        && Box2.maxx b <= Box2.maxx box
        && Box2.maxy b <= Box2.maxy box
      then p
      else clipped ()

(* [draw_occ cx occ part targets] draws [occ], whose rows go among the panels of
   its cell by [part], in each panel of [targets] it has rows in. A clipped
   [occ] is cut at each panel's box: over its tag, which stays on a stamp so
   that its rows are given instance by instance, and inside a raster, which then
   covers at most the box. *)
let draw_occ cx occ part targets =
  let m = occ.mark in
  let full = Read.reader ~whole:true m part
  and few = Read.reader ~whole:false m part in
  let draw t mask =
    let warn msg = t.notes <- (occ.mid, msg) :: t.notes in
    let reads = Option.get (find_path occ.mid t.fp.reads) in
    let box = t.panel.box and proj = t.panel.projection in
    let clipped p = if occ.clipped then cut box p else p in
    let rows only rd sel =
      reading occ.mid (fun () ->
          Read.rows ?only cx.ctx rd ~id:occ.mid proj ~axes:t.axes
            ~domain:(domain t.panel) ~rooms:(fractions cx box) ~warn reads sel)
    in
    (* [present rd sel f] is [f] of the rows a mark sees, if there is one. A
       field that misses a position may leave none, so the warning is here. *)
    let present rd sel f =
      let all = rows None rd sel in
      if m.reduce = Some Fields && Rows.unplaced all then
        warn "a field with a missing position";
      let r = Rows.present all in
      if Rows.length r = 0 then None else Some (f r)
    in
    let drawn rd sel =
      present rd sel (fun r ->
          clipped
            (tagged occ.mid r.index
               (Pixels.gathered ~density:cx.density ~h:(page_h cx) (m.draw r))))
    in
    let selected f =
      Option.bind (reading occ.mid (fun () -> Read.selection m mask)) f
    in
    match m.reduce with
    | Some M4 -> (
        match reading occ.mid (fun () -> m4 cx m t.panel reads mask) with
        | Some kept -> drawn few kept
        | None -> selected (drawn full))
    | Some Cells ->
        selected (fun sel ->
            match cells cx m t.panel reads ~rows ~full ~few sel with
            | Some p -> Some (clipped p)
            | None -> drawn full sel)
    | Some Raster ->
        selected (fun sel ->
            let n = count m sel in
            if n > raster_rows || float n > device_pixels cx box then
              present full sel (fun r ->
                  tagged occ.mid [||] (rasterised cx (clipped (m.draw r))))
            else drawn full sel)
    | Some Fields | None -> selected (drawn full)
  in
  List.iter
    (fun t ->
      match reading occ.mid (fun () -> Resolved.mask part t.fp) with
      | `None -> ()
      | (`All | `Mask _) as mask ->
          Option.iter (fun p -> t.pictures <- p :: t.pictures) (draw t mask))
    targets

(* Panels *)

(* [panels cx] is the picture of each panel of the sheet, in its order, with the
   warnings its marks gave. *)
let panels cx =
  let r = cx.resolved in
  let laid = List.map fst cx.sheet.panels in
  let targets =
    List.concat_map
      (fun (_, (c : Resolved.cell)) ->
        let axis (fp : Resolved.panel) on =
          Option.map
            (fun i ->
              let (F f) = cx.ctx.scales.(i) in
              Rows.Fitted f.scale)
            (shown c.content fp.reads on)
        in
        let targets =
          List.filter_map
            (fun (fp : Resolved.panel) ->
              List.find_opt
                (fun (p : Layout.panel) -> Nx.Ptree.Path.equal p.id fp.pnid)
                laid
              |> Option.map (fun panel ->
                  let axes = (axis fp (`Axis Role.X), axis fp (`Axis Role.Y)) in
                  { fp; panel; axes; pictures = []; notes = [] }))
            c.panels
        in
        (match targets with
        | [] -> ()
        | _ :: _ ->
            List.iter
              (fun occ ->
                draw_occ cx occ (Option.get (find_path occ.mid c.parts)) targets)
              c.content.occs);
        targets)
      r.cells
  in
  let drawn t =
    let tag = { Picture.id = t.panel.id; rows = Picture.Rows [||] } in
    (Picture.tag tag (Picture.group (List.rev t.pictures)), List.rev t.notes)
  in
  List.filter_map
    (fun (p : Layout.panel) ->
      List.find_opt (fun t -> Nx.Ptree.Path.equal t.panel.id p.id) targets
      |> Option.map drawn)
    laid

(* Guides *)

let tag_node id p = Picture.tag { Picture.id; rows = Picture.Rows [||] } p

let segments pairs =
  List.fold_left
    (fun p (a, b) -> Path.line_to b (Path.move_to a p))
    Path.empty pairs

let bar_steps = 256

(* [stepped box ~vertical colour levels] is a colour bar in [box] that steps at
   [levels]. Each step is painted from its start to the end of the next, under
   that next step, so that no seam shows the paper between two steps. A step
   painted to the bar's far end would also do, but would harden the bar's sides
   wherever more steps end on them. *)
let stepped box ~vertical colour levels =
  let x = Box2.minx box and y = Box2.miny box in
  let w = Box2.w box and h = Box2.h box in
  let n = Array.length levels - 1 in
  let steps k m =
    let a = levels.(k) and b = levels.(Int.min n (k + m)) in
    Path.rect
      (if vertical then Box2.v x (y +. (a *. h)) w ((b -. a) *. h)
       else Box2.v (x +. (a *. w)) y ((b -. a) *. w) h)
  in
  Picture.touching
    (Array.init n (fun k -> colour ((levels.(k) +. levels.(k + 1)) /. 2.)))
    ~alone:(fun k -> steps k 1)
    ~over:(fun k -> steps k 2)

(* [keyers cx s u] is each mark that draws the key of the normalised value [u]
   in the legend of the scale [s], with the indices of its bindings that read
   [s], in the order of the figure: of the marks with a keyed channel, or of all
   if none has one, those with a row the key stands for, one of its category or
   any on a continuous scale, or every one if none has such a row. *)
let keyers cx s u =
  let (F f) = cx.ctx.scales.(s) in
  let readers =
    List.filter
      (fun m -> Role.shown_on m.m_use = Some `Legend)
      (by_order f.members)
  in
  let holds m =
    match f.kind with
    | Categorical ->
        Option.fold ~none:false
          ~some:(fun k -> List.mem k m.m_entries)
          (Scale.invert_index f.scale u)
    | Quantitative | Temporal -> Option.is_some m.m_hull
  in
  let prefer test l = match List.filter test l with [] -> l | l -> l in
  let marks = prefer (fun m -> m.m_keyed) readers |> prefer holds in
  let same m m' = Nx.Ptree.Path.equal m.m_occ.mid m'.m_occ.mid in
  let once acc m = if List.exists (same m) acc then acc else m :: acc in
  let reading m =
    List.filter_map
      (fun m' -> if same m m' then Some m'.m_index else None)
      readers
  in
  List.fold_left once [] marks |> List.rev_map (fun m -> (m.m_occ, reading m))

(* [repeated cx s keys] is a warning, if two [keys] of the legend of the scale
   [s] look the same, each key being its normalised value and the row of each
   mark that draws it. The categories past the theme's last look take its first
   one again. A figure that sets the looks, on the scale or by [map_range],
   chose which are the same, as two greys that alternate along a genome are. *)
let repeated cx s keys =
  let (F f) = cx.ctx.scales.(s) in
  let same (occ, rows) (occ', rows') =
    Nx.Ptree.Path.equal occ.mid occ'.mid && Rows.alike rows rows'
  in
  let rec find seen = function
    | [] -> None
    | (_, []) :: rest -> find seen rest
    | (u, key) :: rest -> (
        match List.find_opt (fun (_, k) -> List.equal same k key) seen with
        | Some (u', _) -> Some (u', u)
        | None -> find ((u, key) :: seen) rest)
  in
  match f.kind with
  | Quantitative | Temporal -> None
  | Categorical ->
      let chosen =
        Option.is_some (Scale.scheme f.scale)
        || Option.is_some (Scale.symbols f.scale)
        || Option.is_some (Scale.dashes f.scale)
        || not (List.exists (fun m -> m.m_keyed) f.members)
      in
      let name u =
        let k = Option.get (Scale.invert_index f.scale u) in
        match Scale.domain f.scale with
        | Scale.Categories (Scale.Labels l) -> l.(k)
        | Scale.Categories (Scale.Indices ix) -> snd ix.(k)
      in
      let warning (u, u') =
        Printf.sprintf
          "%S has the key of %S: a ~scheme, ~symbols or ~dashes of their \
           scale's own can tell them apart"
          (name u') (name u)
      in
      if chosen then None else Option.map warning (find [] keys)

(* [paint cx notes g] is the picture of the guide [g] but its lines and ticks,
   tagged with its id unless it is a figure title. *)
let paint cx notes (g : Guide.t) =
  let id = g.spec.id in
  let warn msg = notes := (id, msg) :: !notes in
  let keys = ref [] in
  let glyphs colour (p : Guide.placed) =
    if p.turned then
      Picture.transform
        Affine.(translate (P2.x p.at) (P2.y p.at) * rotate (Float.pi /. 2.))
        (Rows.glyphs colour (P2.v 0. 0.) p.set)
    else Rows.glyphs colour p.at p.set
  in
  let element : Guide.element -> Picture.t = function
    | Text p -> glyphs (ink cx) p
    | Label p -> glyphs (faded cx label_alpha) p
    | Line _ | Rules _ | Grid_lines _ -> Picture.empty
    | Bar { box; scale; vertical } -> (
        let (F { tint; _ }) = cx.ctx.scales.(scale) in
        let colors = Read.colors cx.ctx scale in
        let colour u = tint (colors u) in
        match Read.levels cx.ctx scale with
        | Some levels -> stepped box ~vertical colour levels
        | None ->
            let at k = colour ((float k +. 0.5) /. float bar_steps) in
            let px =
              if vertical then
                image bar_steps 1 (fun i _ -> at (bar_steps - 1 - i))
              else image 1 bar_steps (fun _ j -> at j)
            in
            Picture.image box px)
    | Swatch { box; scale; entry; entries; u } ->
        let proj = Coord.project (Coord.cartesian ()) box in
        let row (occ, is) =
          Read.swatch cx.ctx occ.mark ~id proj ~warn ~scale
            ~reads:(fun i -> List.mem i is)
            ~n:entries ~k:entry u
          |> Option.map (fun rows -> (occ, rows))
        in
        let key = List.filter_map row (keyers cx scale u) in
        let swatch (occ, rows) =
          Option.value occ.mark.swatch ~default:Marks.key rows
        in
        keys := (u, key) :: !keys;
        Picture.tag
          { Picture.id; rows = Picture.Rows [| entry |] }
          (Picture.group (List.map swatch key))
  in
  let p = Picture.group (List.map element g.elements) in
  match g.spec.kind with
  | Title _ -> p
  | Axis _ | Frame -> tag_node id p
  | Legend { scale; _ } ->
      Option.iter warn (repeated cx scale (List.rev !keys));
      tag_node id p

(* [rules cx gs] is the axis lines and ticks of [gs], painted opaque and faded
   as one, so that where two meet or overlap they show one tone. An axis line
   runs on past its ends by half its width, so that two meet in a whole
   corner. *)
let rules cx gs =
  let width = em cx Guide.rule_em and ink = ink cx in
  let opaque = Color.with_alpha 1. ink in
  let stroke cap l = Picture.stroke (Stroke.v ~cap width) opaque (segments l) in
  let rule : Guide.element -> Picture.t option = function
    | Line (p, q) -> Some (stroke `Square [ (p, q) ])
    | Rules l -> Some (stroke `Butt l)
    | Text _ | Label _ | Grid_lines _ | Bar _ | Swatch _ -> None
  in
  let of_guide (g : Guide.t) =
    match List.filter_map rule g.elements with
    | [] -> None
    | ps -> Some (tag_node g.spec.id (Picture.group ps))
  in
  match List.filter_map of_guide gs with
  | [] -> Picture.empty
  | ps -> Picture.opacity (Color.alpha ink *. rule_alpha) (Picture.group ps)

(* [lines cx g] is the grid lines of the guide [g], drawn under the marks. *)
let lines cx (g : Guide.t) =
  let pen = Stroke.v ~cap:`Butt (em cx grid_em) in
  let line : Guide.element -> Picture.t option = function
    | Grid_lines l ->
        Some (Picture.stroke pen (faded cx grid_alpha) (segments l))
    | Text _ | Label _ | Line _ | Rules _ | Bar _ | Swatch _ -> None
  in
  match List.filter_map line g.elements with
  | [] -> Picture.empty
  | ps -> tag_node g.spec.id (Picture.group ps)

(* Drawing *)

(* [painted cx] is the pictures of the sheet of [cx], from the bottom: the
   paper, the lines and legends under the marks, the marks and the guides over
   them; then the warnings of its marks and those of its guides. *)
let painted cx =
  let drawn = panels cx in
  let notes = ref [] in
  let guides = cx.sheet.guides in
  (* Inside legends lie under the marks, which stay visible over them. *)
  let under, over =
    List.partition
      (fun (g : Guide.t) -> Option.is_some (Guide.inside g.spec))
      guides
  in
  let painted = List.map (paint cx notes) over in
  let beneath = List.map (paint cx notes) under in
  let paper = Theme.paper (Read.theme cx.ctx) in
  let paper =
    if Color.alpha paper = 0. then Picture.empty
    else Picture.fill paper (Path.rect cx.sheet.on)
  in
  let pictures =
    (paper :: List.map (lines cx) guides)
    @ (rules cx under :: beneath)
    @ List.map fst drawn @ (rules cx over :: painted)
  in
  (pictures, List.concat_map snd drawn, List.rev !notes)

let afresh ~density l =
  if not (is_pos density) then
    err "draw" "density %a is not finite and positive" Float_print.pp density;
  let r = Layout.resolved l in
  let texts = Texts.v ~reused:(Layout.texts l) (Layout.theme l) in
  let scales = Array.of_list r.scales in
  let sheet (s : Layout.sheet) =
    let ctx = { Read.texts; scales; frozen = s.frozen } in
    let pictures, marks, guides =
      painted { ctx; density; layout = l; sheet = s; resolved = r }
    in
    ((s, Picture.group pictures), (marks, guides))
  in
  let drawn, notes = List.split (List.map sheet (Layout.sheets l)) in
  let marks, guides = List.split notes in
  let warnings =
    dedupe (Layout.warnings l @ List.concat marks @ List.concat guides)
  in
  let inset ((s : Layout.sheet), picture) = cut s.on picture in
  let picture =
    Picture.group (snd (List.hd drawn) :: List.map inset (List.tl drawn))
  in
  let w, h = Layout.size l in
  { renderable = Renderable.v w h picture; warnings; layout = l; density }

(* A layout equal to the one [prev] drew, at an equal density, draws to
   [prev]. *)
let draw ?prev ~density l =
  match prev with
  | Some (d : t) when Float.equal d.density density && Layout.equal d.layout l
    ->
      d
  | _ -> afresh ~density l

(* Comparing and formatting *)

let renderable d = d.renderable
let warnings d = d.warnings

let equal d d' =
  List.equal equal_warning d.warnings d'.warnings
  && Renderable.equal d.renderable d'.renderable

let pp ppf d =
  Format.fprintf ppf "@[<v>%a" Renderable.pp d.renderable;
  if d.warnings <> [] then begin
    Format.fprintf ppf "@,@[<v 2>warnings";
    List.iter (Format.fprintf ppf "@,%a" pp_warning) d.warnings;
    Format.fprintf ppf "@]"
  end;
  Format.fprintf ppf "@]"
