(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
open Common
open Figure
open Rooms
open Blocks

let margin_em = 0.5 (* Around the page. *)
let horizontal = Guide.horizontal
let longest = Guide.longest
let on = Guide.on

type laid = { guide : Guide.t; band : int; start : float }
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

(* [on_panel g] is [true] iff [g] lies along the data area of its panel, as axes,
   headers, frames and legends do. The titles of axes, headers and figures lie
   along its cell, which is longer if the panel has a fixed aspect. *)
let on_panel (g : Guide.spec) =
  match g.kind with
  | Axis { part = Ticks _ | Header _; _ } | Frame | Legend _ -> true
  | Axis { part = Scale_title _; _ } | Title _ -> false

let frame geo (g : Guide.spec) =
  let h = geo.hull and c = geo.cell in
  if on_panel g then h
  else if horizontal g.side then
    Box2.v (Box2.minx c) (Box2.miny h) (Box2.w c) (Box2.h h)
  else Box2.v (Box2.minx h) (Box2.miny c) (Box2.w h) (Box2.h c)

let rec map f node geo =
  let guides = List.map (fun (geo, x) -> f geo x) (beside node geo) in
  match node with
  | Panel p -> Panel { p with guides }
  | Grid g ->
      let cell c k = { c with node = map f c.node k } in
      let guides = List.map2 (fun (block, _) x -> (block, x)) g.guides guides in
      Grid { g with cells = List.map2 cell g.cells geo.kids; guides }

(* Edges

   The data areas of a column share a left and a right edge, and those of a row
   a top and a bottom one; the sides of a grid lie on the edges of the cell that
   holds it. The guides on an edge stack outward from it in steps:

   {v
   figure titles    past what their own node has beside them
   legends
   header titles    each step is as deep as its deepest guide along the edge,
   headers          so the axis titles and headers of neighbours line up
   axis titles
   axes
   ──────────────── the edge the data areas of a row or column share
   v}

   Axes, headers and their titles line up along the whole edge, whichever node
   they are on. A legend or a figure title stands by what it serves, past the
   guides beside that alone; those of a grid stand past its cells'. An edge is
   as deep as the node that reaches furthest from it. An inside legend takes no
   step: it lies in the data area of the panel at its place of its node, which
   must hold it.

   A grid makes each gap the protrusions that meet it plus a gap, gives each
   track what its cells and guides need at least, and shares the rest among its
   tracks by weight. *)

(* [along g] is the interval along its side that [g] covers. *)
let along (g : Guide.t) =
  let b = Option.get g.bounds in
  if horizontal g.spec.side then (Box2.minx b, Box2.maxx b)
  else (Box2.miny b, Box2.maxy b)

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
  match side with
  | `Left | `Top -> a.(0)
  | `Right | `Bottom -> a.(Array.length a - 1)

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
    a.(k) <- join a.(k) x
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
    let guide = Guide.slide start l.guide in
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

(* [share l] is the least data area of a track of weight [1.] on a side of
   length [l]. *)
let share : Size.length -> float = function Panels l -> l | Page _ -> 0.

(* [shown em l] is the least length onto which a panel maps a domain on a side
   of length [l]: on a page of a given length, the height of its text, below
   which a mark across the whole domain is no larger than a letter. *)
let shown em : Size.length -> float = function Page _ -> em | Panels _ -> 0.

(* [natural em size node b] is the least width and height of [node], of bands
   [b], on a page of [size]. *)
let rec natural em (size : Size.t) node b =
  match node with
  | Panel p ->
      let mine, cell =
        List.partition (fun l -> on_panel l.guide.spec) p.guides
      in
      let w, h = needs em mine in
      let floor = p.marked && Option.is_none p.ratio in
      let hold least rooms length =
        Float.max least (side_of rooms (if floor then shown em length else 0.))
      in
      let w = hold w (fst p.rooms) size.width
      and h = hold h (snd p.rooms) size.height in
      let w, h =
        match p.ratio with
        | None -> (w, h)
        | Some r ->
            (* The panel fits its box in its cell, so the box holds what the
               cell must hold only if both lengths ask for it. *)
            (Float.max w (width p.rooms r h), Float.max h (height p.rooms r w))
      in
      let cw, ch = needs em cell in
      (Float.max w cw, Float.max h ch)
  | Grid g ->
      let m = measure em size g b in
      let rows = aspect_rows m m.cols_least in
      (sum m.cols_least +. sum m.cgaps, sum rows +. sum m.rgaps)

and measure em size g b =
  let cells =
    List.map2 (fun c b -> (c, natural em size c.node b)) g.cells b.inner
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
    least g.widths
      (Array.make nc (share size.width))
      (across @ List.map (fun (c, (w, _)) -> (c.c0, c.nc, w)) cells)
      cgaps
  in
  (* A row holding a panel with an aspect takes its height from its column. *)
  let rows_least =
    let unit = Array.make nr (share size.height) in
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

(* [tall em size node b w] is the least height of [node] at the width [w]: that
   of [natural], or more where a panel with an aspect is wider than its least. *)
let rec tall em size node b w =
  match node with
  | Panel p ->
      let _, h = natural em size node b in
      Option.fold ~none:h
        ~some:(fun r -> Float.max h (height p.rooms r w))
        p.ratio
  | Grid g ->
      let m = measure em size g b in
      let none = Array.map (fun _ -> false) g.widths in
      let cols, _ = spread g.widths none m.cols_least (w -. sum m.cgaps) in
      let rows = aspect_rows m cols in
      let over c b =
        let w = ref 0. in
        for i = c.c0 to c.c0 + c.nc - 1 do
          w := !w +. cols.(i) +. if i > c.c0 then m.cgaps.(i - 1) else 0.
        done;
        (c.r0, c.nr, tall em size c.node b !w)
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
let reaches place l l' = l +. rounding place >= l'

let solve_grid em size g b box =
  let w = Box2.w box and h = Box2.h box in
  let m = measure em size g b in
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

(* [geometry em size node b box] is the data hulls of [node], of bands [b],
   placed in [box]. *)
let rec geometry em size node b box =
  match node with
  | Panel { ratio = None; _ } -> { hull = box; cell = box; kids = [] }
  | Panel { ratio = Some r; rooms; _ } ->
      { hull = fit_aspect rooms r box; cell = box; kids = [] }
  | Grid g ->
      let t = solve_grid em size g b box in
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
      let kid c b = geometry em size c.node b (cell c) in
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

(* The page *)

(* [guides node] is every guide of [node]. *)
let rec guides = function
  | Panel p -> p.guides
  | Grid g ->
      List.map snd g.guides @ List.concat_map (fun c -> guides c.node) g.cells

exception Needs of (float * float) * Guide.t list

let solve em (size : Size.t) ~final root =
  let b = edges root in
  let nw, nh = natural em size root b in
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
      | Page _, Panels _ -> tall em size root b cw
      | _ -> nh)
  in
  if final && (w < ow +. nw || h < oh +. nh) then
    raise
      (Needs
         ( (Float.max w (ow +. nw), Float.max h (oh +. nh)),
           List.map (fun l -> l.guide) (guides root) ));
  (geometry em size root b (Box2.v (m +. left) (m +. top) cw ch), (w, h))
