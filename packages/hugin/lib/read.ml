(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Color = Hugin_gg.Color
module Text = Hugin_text.Text
module Scale = Hugin_kit.Scale
module Scheme = Hugin_kit.Scheme
module Symbol = Hugin_kit.Symbol
module Dash = Hugin_kit.Dash
module Number = Hugin_kit.Number
module Ticks = Hugin_kit.Ticks
module Time = Hugin_kit.Time
open Common
open Channel
open Figure
open Resolved

type ctx = { texts : Texts.t; scales : fitted array; frozen : Ticks.t array }

let theme ctx = Texts.theme ctx.texts

(* Theme ranges, in em *)

let size_em = 1.5 (* The diameter of the circle of the largest size. *)
let width_em = (0.05, 0.5)
let em ctx k = k *. Theme.size (theme ctx)

(* Reading sources *)

type sel = All | Rows of int array

let numel s = Array.fold_left ( * ) 1 s
let count shape = function All -> numel shape | Rows r -> Array.length r
let row_of = function All -> Fun.id | Rows r -> fun k -> r.(k)

(* [source_of shape s] maps a flat index of [shape] to the flat index of a
   tensor of shape [s] broadcast to it. *)
let source_of shape s =
  if s = shape then Fun.id
  else
    let r = Array.length shape and k = Array.length s in
    let strides = Array.make r 0 and acc = ref 1 in
    for a = k - 1 downto 0 do
      if s.(a) <> 1 then strides.(r - k + a) <- !acc;
      acc := !acc * s.(a)
    done;
    fun i ->
      let rem = ref i and o = ref 0 in
      for a = r - 1 downto 0 do
        let d = shape.(a) in
        o := !o + (!rem mod d * strides.(a));
        rem := !rem / d
      done;
      !o

(* What a binding reads of its data, where the data lives: each row's quantity,
   NaN where missing; each row's instant as a count of a resolution, and the
   missing rows; on a band scale, each row's index in its domain, [-1] where
   missing; or, on no scale, each row's category code and the missing rows. *)
type source =
  | Values of Nx.host Nx.float64_t
  | Counts of Nx.host Nx.int64_t * Time.resolution * Nx.host Nx.bool_t option
  | Positions of Nx.host Nx.int64_t
  | Codes of Nx.host Nx.int64_t * Nx.host Nx.bool_t option

type reader = {
  mark : mark;
  whole : bool;
  stacks : (int option array * (float array * float array) option) list ref;
      (* The stack of the mark per scales its bindings read. *)
  sources : ((int * int option) * source) list ref;
  floats : (Nx.host Nx.packed * float array) list ref;
  ints : (Nx.host Nx.packed * int64 array) list ref;
}

let reader ~whole mark =
  {
    mark;
    whole;
    stacks = ref [];
    sources = ref [];
    floats = ref [];
    ints = ref [];
  }

let cached cache x read =
  match List.find_opt (fun (Nx.P y, _) -> equal_tensor x y) !cache with
  | Some (_, a) -> a
  | None ->
      let a = read () in
      cache := (Nx.P x, a) :: !cache;
      a

(* [gather dtype cache ~whole shape x sel] is [x] broadcast to [shape] at the
   rows [sel], as [dtype]: from the whole source, read once, or gathered where
   it lives when the rows are few. *)
let gather : type a b c d.
    (c, d) Nx.dtype ->
    (Nx.host Nx.packed * c array) list ref ->
    whole:bool ->
    int array ->
    (a, b, Nx.host) Nx.t ->
    sel ->
    c array =
 fun dtype cache ~whole shape x sel ->
  let s = Nx.shape x in
  let src = source_of shape s and m = count shape sel and row = row_of sel in
  let few = match sel with All -> false | Rows _ -> 2 * m < numel s in
  if whole || not few then
    let a = cached cache x (fun () -> Nx.to_array (Nx.cast dtype x)) in
    match sel with
    | All when s = shape -> a
    | All | Rows _ -> Array.init m (fun k -> a.(src (row k)))
  else
    let idx = Array.init m (fun k -> Int64.of_int (src (row k))) in
    Nx.to_array (Nx.cast dtype (Nx.take (Nx.create Nx.int64 [| m |] idx) x))

let floats rd x sel =
  gather Nx.float64 rd.floats ~whole:rd.whole rd.mark.shape x sel

let int64s rd x sel =
  gather Nx.int64 rd.ints ~whole:rd.whole rd.mark.shape x sel

let ints rd x sel = Array.map Int64.to_int (int64s rd x sel)

(* [missed rd m sel] is whether each of the rows [sel] is missing in [m]. *)
let missed rd m sel =
  match m with
  | None -> Array.make (count rd.mark.shape sel) false
  | Some m -> Array.map (fun f -> f <> 0.) (floats rd m sel)

let evaluate : type d.
    int array -> role:string -> d lift -> fitted option -> source =
 fun shape ~role lift scale ->
  match (kind lift, scale) with
  | Quantities, Some (F { kind = Quantities; spec; _ }) ->
      Values (Lift.values (Lift.eval shape ~role lift spec))
  | Quantities, _ ->
      Values (Lift.values (Lift.eval shape ~role lift (Scale.linear ())))
  | Instants, _ ->
      let (Lift.Instants i) = Lift.eval shape ~role lift (Scale.time ()) in
      Counts (i.counts, i.resolution, i.miss.rows)
  | Categories, Some (F { kind = Categories; scale; _ }) ->
      Positions (Lift.positions scale (Lift.eval shape ~role lift scale))
  | Categories, _ ->
      let (Lift.Categories c) = Lift.eval shape ~role lift (Scale.band ()) in
      Codes (c.codes, c.miss.rows)

(* [source rd (B b) index scale] is what the binding [index] reads of its data
   on the scale [scale], if any, evaluated once per reader. Quantities do not
   depend on which of a name's per-panel scales reads them. *)
let source rd (B b) index scale =
  let key =
    match scale with
    | Some (i, F { kind = Categories; _ }) -> (index, Some i)
    | Some (_, F { kind = Quantities | Instants; _ }) | None -> (index, None)
  in
  match List.assoc_opt key !(rd.sources) with
  | Some s -> s
  | None ->
      let d = Option.get (data b.ch) in
      let s =
        evaluate rd.mark.shape ~role:b.role.name d.lift (Option.map snd scale)
      in
      rd.sources := (key, s) :: !(rd.sources);
      s

(* Ranges *)

let stroked m =
  Option.is_some (find_binding Role.stroke m.bindings)
  && Option.is_none (find_binding Role.fill m.bindings)

(* [lerp (a, b) u] is the point [u] of the way from [a] to [b]. Within the
   interval it is clamped to it, which rounding can pass by an ulp: a position
   at its domain's end then lies in the domain the panel cuts at, where its rows
   are drawn. *)
let lerp (a, b) u =
  let v = a +. (u *. (b -. a)) in
  if u >= 0. && u <= 1. then
    Float.min (Float.max a b) (Float.max (Float.min a b) v)
  else v

(* How a role's range maps the values of a scale: by the normalised value, or on
   a band scale by the category's index in its domain. *)
type 'r range = By_value of (float -> 'r) | By_index of 'r array

(* Steps *)

(* [major ctx i] is the frozen major ticks of [i], none before they are
   chosen. *)
let major ctx i = if ctx.frozen = [||] then [] else ctx.frozen.(i).Ticks.major

let levels ctx i =
  let between us =
    let inner = List.filter (fun u -> u > 0. && u < 1.) us in
    Array.of_list (List.sort_uniq Float.compare (0. :: 1. :: inner))
  in
  match ctx.scales.(i) with
  | F { kind = Quantities; scale; _ } ->
      let at = function
        | `Ticks -> List.map (fun (t : Ticks.tick) -> t.position) (major ctx i)
        | `At vs -> List.map (Scale.normalize scale) (Array.to_list vs)
      in
      Option.map (fun s -> between (at s)) (Scale.steps scale)
  | F _ -> None

(* [step levels u] is the middle of the interval between consecutive [levels]
   that holds [u], each holding its lower level and the last also its upper one,
   or of the interval at the nearer end if [u] lies beyond them. *)
let step levels u =
  (* The greatest [k] below [n - 1] with [levels.(k) <= u], or [0]. *)
  let rec find lo hi =
    if hi - lo <= 1 then lo
    else
      let mid = (lo + hi) / 2 in
      if levels.(mid) <= u then find mid hi else find lo mid
  in
  let k = find 0 (Array.length levels - 1) in
  (levels.(k) +. levels.(k + 1)) /. 2.

(* [base ctx ~stroked ~steps ~room use range i] gives the range and missing
   value of a role of [use] on scale [i], or [None] if they are incompatible. A
   position maps onto the panel's side less the rooms [room], as fractions of
   the side. With [steps] false a stepped scale's values are mapped as they are,
   without stepping. *)
let base : type r.
    ctx ->
    stroked:bool ->
    ?steps:bool ->
    ?room:float * float ->
    Role.use ->
    r Role.range ->
    int ->
    (r range * r) option =
 fun ctx ~stroked ?(steps = true) ?(room = (0., 0.)) use range i ->
  let (F f) = ctx.scales.(i) in
  let step =
    if not steps then Fun.id
    else match levels ctx i with Some l -> step l | None -> Fun.id
  in
  let by_value g = By_value (fun u -> g (step u)) in
  match range with
  | Role.Colors -> (
      let unknown =
        Option.value (Scale.unknown f.scale) ~default:Color.transparent
      in
      match f.kind with
      | Categories ->
          let scheme =
            Option.value (Scale.scheme f.scale)
              ~default:(Theme.palette (theme ctx))
          in
          Some
            (By_index (Scheme.colors (Scale.band_count f.scale) scheme), unknown)
      | Quantities | Instants ->
          let scheme =
            Option.value (Scale.scheme f.scale)
              ~default:(Theme.scheme (theme ctx))
          in
          Some (by_value (Scheme.color scheme), unknown))
  | Role.Floats ->
      let areas : float * float =
        let circle = Float.pi *. Float.pow (em ctx size_em /. 2.) 2. in
        match f.kind with
        | Quantities -> Option.value (Scale.areas f.scale) ~default:(0., circle)
        | Instants | Categories -> (0., circle)
      in
      let g =
        match use with
        | Encoding { map = Opacity; _ } ->
            fun u -> Float.min 1. (Float.max 0. u)
        | Encoding { map = Area; _ } -> lerp areas
        | Encoding { map = Width; _ } ->
            lerp (em ctx (fst width_em), em ctx (snd width_em))
        | Position _ ->
            let a, b = room in
            lerp (a, 1. -. b)
        | Encoding { map = Color | Shape | Pattern; _ }
        | Within _ | Facet _ | Value ->
            Fun.id
      in
      Some (by_value g, Float.nan)
  | Role.Symbols -> (
      match f.kind with
      | Categories ->
          let symbols =
            match Scale.symbols f.scale with
            | Some s -> s
            | None ->
                Array.of_list
                  (if stroked then Symbol.stroked else Symbol.filled)
          in
          let k = Array.length symbols in
          Some
            ( By_index
                (Array.init (Scale.band_count f.scale) (fun i ->
                     symbols.(i mod k))),
              symbols.(0) )
      | Quantities | Instants -> None)
  | Role.Dashes -> (
      match f.kind with
      | Categories ->
          let dashes =
            match Scale.dashes f.scale with
            | Some d -> d
            | None -> Array.of_list Dash.all
          in
          let k = Array.length dashes in
          Some
            ( By_index
                (Array.init (Scale.band_count f.scale) (fun i ->
                     dashes.(i mod k))),
              dashes.(0) )
      | Quantities | Instants -> None)
  | Role.Panels -> (
      match f.kind with
      | Categories ->
          Some (By_index (Array.of_list (category_names f.scale)), "")
      | Quantities | Instants -> None)
  | Role.Texts | Role.Param _ -> None

(* [fn s range missing g] maps a normalised value on [s] through [range] and the
   channel's [g]. A missing value bypasses both. *)
let fn (F f) range missing g =
  match range with
  | By_value at -> fun u -> if Float.is_nan u then missing else g (at u)
  | By_index t -> (
      match f.kind with
      | Categories -> (
          fun u ->
            match Scale.invert_index f.scale u with
            | None -> missing
            | Some k -> g t.(k))
      | Quantities | Instants -> fun _ -> missing)

let colors ctx i =
  match base ctx ~stroked:false Role.fill.use Role.Colors i with
  | Some (range, missing) -> fn ctx.scales.(i) range missing Fun.id
  | None -> fun _ -> Color.transparent

let area ctx i =
  match base ctx ~stroked:false Role.size.use Role.Floats i with
  | Some (range, missing) -> fn ctx.scales.(i) range missing Fun.id
  | None -> fun _ -> Float.nan

(* Columns *)

let column ?norm ?unclamped ?fn ?ticks ?levels ?normalize ?cats ?band ?zero
    ?start role values =
  Rows.Col
    {
      role;
      values;
      norm;
      unclamped;
      fn;
      ticks;
      levels;
      normalize;
      cats;
      band;
      zero;
      start;
    }

(* [drop_outside ~warn ~drawn role vs miss] adds to the missing values [miss]
   those of the values [vs] for [role] outside its range, which a [map_range] or
   a size below its scale's domain can give and no mark can draw, and warns that
   the [drawn] they belong to are not drawn. Every value that a scale gives a
   mark passes here. *)
let drop_outside (type r) ~warn ~drawn (role : (_, r) Role.t) (vs : r array)
    miss =
  match (role.range, Role.limits role.use) with
  | Role.Floats, Some { holds; said } ->
      let outside = ref false in
      Array.iteri
        (fun i v ->
          if not (miss.(i) || holds v) then begin
            vs.(i) <- Float.nan;
            miss.(i) <- true;
            outside := true
          end)
        vs;
      if !outside then
        warn
          (Printf.sprintf "%s: %s whose value is not %s are not drawn" role.name
             drawn said)
  | _ -> ()

(* [zero s] is the normalised value of [0.] clamped into the domain of [s]. *)
let zero (s : float Scale.t) =
  let (Scale.Floats (a, b)) = Scale.domain s in
  Scale.normalize s (Float.max (Float.min a b) (Float.min (Float.max a b) 0.))

let ticks ctx i =
  Array.of_list (List.map (fun (t : Ticks.tick) -> t.position) (major ctx i))

(* [position_room rooms use i] is the rooms that a position of [use] keeps on
   the scale [i], none for another role. *)
let position_room rooms (use : Role.use) i =
  match use with
  | Position { axis; _ } -> rooms i axis
  | Within _ | Facet _ | Encoding _ | Value -> (0., 0.)

(* [scaled ctx ~stroked ~rooms rd (B b as bd) index sel i] is, if the role of
   [b] maps the scale [i], the column of [b] at the rows [sel] on it, and the
   rows it misses. A position's values, zero, starts and band are in the panel's
   normalised positions, which keep [rooms i axis]. The bands of a position made
   of bands within bands are those of [inner], their middles and their width in
   the band that holds them. *)
let scaled ?(stack : (float array * float array) option)
    ?(inner : (float array * float) option) ctx ~stroked ~rooms rd (B b as bd)
    index sel i =
  let (F f as s) = ctx.scales.(i) in
  let room = position_room rooms b.role.use i in
  let place = lerp (fst room, 1. -. snd room) in
  let column ?norm ?unclamped ?fn ?ticks ?levels ?normalize ?cats ?band ?zero
      ?start role values =
    match b.role.use with
    | Position _ ->
        let width w = w *. (1. -. fst room -. snd room) in
        column ?norm ?unclamped ?fn ?ticks ?levels ?normalize ?cats
          ?band:(Option.map width band) ?zero:(Option.map place zero)
          ?start:(Option.map (Array.map place) start)
          role values
    | Within _ | Facet _ | Encoding _ | Value ->
        column ?norm ?unclamped ?fn ?ticks ?levels ?normalize ?cats ?band ?zero
          ?start role values
  in
  match base ctx ~stroked ~room b.role.use b.role.range i with
  | None -> None
  | Some (range, missing) -> (
      let g = mapping b.ch and ticks = ticks ctx i in
      let fn = fn s range missing g in
      match (f.kind, source rd bd index (Some (i, s))) with
      | Quantities, Values v ->
          let normalize = Array.map (Scale.normalize f.scale) in
          (* A line at a level, such as an isoline's, is traced on values a
             clamped scale leaves beyond its domain, as it is without clamp. *)
          let free = Scale.unclamped f.scale in
          let norm, unclamped, start =
            match stack with
            | None ->
                let vs = floats rd v sel in
                let unclamped s = Array.map (Scale.normalize s) vs in
                (normalize vs, Option.map unclamped free, None)
            | Some (starts, ends) ->
                let n = count rd.mark.shape sel in
                let at a = Array.init n (fun k -> a.(row_of sel k)) in
                (* A start the scale cannot place, such as a pile's zero on a
                   log scale, is clamped into the domain, as a length's zero
                   is. *)
                let (Scale.Floats (a, b)) = Scale.domain f.scale in
                let lo = Float.min a b and hi = Float.max a b in
                let start v =
                  let u = Scale.normalize f.scale v in
                  if Float.is_nan u && Float.is_finite v then
                    Scale.normalize f.scale (Float.max lo (Float.min hi v))
                  else u
                in
                (normalize (at ends), None, Some (Array.map start (at starts)))
          in
          let zero = zero f.scale in
          let col =
            column b.role (Array.map fn norm) ~norm ?unclamped ~fn ~ticks
              ?levels:(levels ctx i)
              ~normalize:(Scale.normalize (Option.value ~default:f.scale free))
              ~zero ?start
          in
          Some (col, Array.map Float.is_nan norm)
      | Instants, Counts (c, r, m) ->
          let normalize = Scale.normalize f.scale in
          let miss = missed rd m sel in
          let norm =
            Array.mapi
              (fun k n ->
                if miss.(k) then Float.nan else normalize (Time.v r n))
              (int64s rd c sel)
          in
          let col = column b.role (Array.map fn norm) ~norm ~fn ~ticks in
          Some (col, miss)
      | Categories, Positions p ->
          let ks = ints rd p sel in
          let norm = Array.map (Scale.normalize_index f.scale) ks in
          let band = Scale.bandwidth f.scale in
          let norm, band =
            match inner with
            | None -> (norm, band)
            | Some (us, w) ->
                let within k u = u +. (band *. (us.(k) -. 0.5)) in
                (Array.mapi within norm, band *. w)
          in
          let values =
            match range with
            | By_index t ->
                Array.map (fun k -> if k < 0 then missing else g t.(k)) ks
            | By_value _ -> Array.map fn norm
          in
          let col = column b.role values ~norm ~fn ~ticks ~cats:ks ~band in
          Some (col, Array.map (fun k -> k < 0) ks)
      | (Quantities | Instants | Categories), _ ->
          assert false (* A reading's scale has the reading's kind. *))

(* [decimals l] is the decimals that write a quantity of [l]. *)
let decimals : type d. d lift -> float -> int = function
  | Num { x; _ } -> Number.decimals (Nx.dtype x)
  | Floats _ -> Number.decimals Nx.float64
  | Index _ | Time _ | Counts _ | Cat _ | Strings _ | Dim _ -> fun _ -> 0

(* [label l] is the text that shows the category of a code of [l]. *)
let label : type d. d lift -> int -> string =
 fun l ->
  match kind l with
  | Categories -> Lift.label l
  | Quantities | Instants -> string_of_int

(* [unscaled ctx rd (B b as bd) index sel] is the column of a binding that reads
   no scale, and the rows it misses. *)
let unscaled ctx rd (B b as bd) index sel =
  let g = mapping b.ch and lift = (Option.get (data b.ch)).lift in
  let blank = Text.v "" in
  let nums, texts, miss =
    match source rd bd index None with
    | Values v ->
        let v = floats rd v sel in
        let miss = Array.map Float.is_nan v in
        let texts =
          lazy
            (let d = ref 0 and dec = decimals lift in
             Array.iteri
               (fun i v -> if not miss.(i) then d := Int.max !d (dec v))
               v;
             let fmt = Number.v Number.Plain (Number.Decimals !d) in
             let locale = Theme.locale (theme ctx) in
             Array.map
               (fun v ->
                 if Float.is_nan v then blank
                 else Text.v (Number.to_string ~locale fmt v))
               v)
        in
        (v, texts, miss)
    | Counts (c, r, m) ->
        let counts = int64s rd c sel and miss = missed rd m sel in
        let texts =
          lazy
            (Array.mapi
               (fun j n ->
                 if miss.(j) then blank
                 else Text.v (Format.asprintf "%a" Time.pp (Time.v r n)))
               counts)
        in
        (Array.make (Array.length counts) Float.nan, texts, miss)
    | Codes (c, m) ->
        let codes = ints rd c sel and miss = missed rd m sel in
        let texts =
          lazy
            (let label = label lift in
             Array.mapi
               (fun j k -> if miss.(j) then blank else Text.v (label k))
               codes)
        in
        (Array.make (Array.length codes) Float.nan, texts, miss)
    | Positions _ -> assert false (* Positions are read on a scale. *)
  in
  match b.role.range with
  | Role.Floats ->
      let g i v = if miss.(i) then Float.nan else g v in
      (column b.role (Array.mapi g nums), miss)
  | Role.Texts ->
      let g i t = if miss.(i) then t else g t in
      (column b.role (Array.mapi g (Lazy.force texts)), miss)
  | Role.Colors | Role.Symbols | Role.Dashes | Role.Panels | Role.Param _ ->
      err "draw" "the role %s reads no scale" b.role.name

(* [stacked ctx rd st reads] is the starts and ends of the stacked binding of
   [st] over every row of the mark, its bindings reading the scales [reads]: a
   row that some binding other than a colour misses is dropped and stacks
   nothing. *)
let stacked ctx rd (st : Stacked.t) reads =
  let shape = rd.mark.shape in
  let read index =
    let (B b as bd) = List.nth rd.mark.bindings index in
    let scale = Option.map (fun i -> (i, ctx.scales.(i))) reads.(index) in
    let colour = match b.role.range with Role.Colors -> true | _ -> false in
    (colour, source rd bd index scale)
  in
  let sources =
    List.filter_map
      (fun index ->
        let (B b) = List.nth rd.mark.bindings index in
        Option.map (fun _ -> read index) (data b.ch))
      (List.init (List.length rd.mark.bindings) Fun.id)
  in
  let missing = function
    | Values v -> Some (Nx.isnan v)
    | Positions p -> Some (Nx.less_s p 0L)
    | Counts (_, _, m) | Codes (_, m) -> m
  in
  let keep =
    List.fold_left
      (fun keep (colour, src) ->
        match missing src with
        | Some m when not colour ->
            Nx.logical_and keep (Nx.logical_not (Nx.broadcast_to shape m))
        | _ -> keep)
      (Nx.full Nx.bool shape true)
      sources
  in
  let key index =
    match snd (read index) with
    | Values v -> Stacked.Floats v
    | Positions p | Counts (p, _, _) | Codes (p, _) -> Stacked.Ints p
  in
  match snd (read st.stacked) with
  | Values v ->
      let lengths =
        Nx.where keep (Nx.broadcast_to shape v)
          (Nx.full Nx.float64 shape Float.nan)
      in
      Some
        (Stacked.intervals st.offset shape ~lengths
           ~keys:(List.map key st.keys))
  | Counts _ | Positions _ | Codes _ -> None

let unit_square = Box2.v 0. 0. 1. 1.

(* [cut m ~rooms reads] is where the rows of [m] are cut: along each axis, the
   image of the domain of the scale its first position there reads, and the unit
   square along an axis it positions on no scale. *)
let cut m ~rooms reads =
  let along axis =
    let rec go index = function
      | [] -> (0., 1.)
      | B b :: rest -> (
          match (b.role.use, reads.(index), Channel.constant b.ch) with
          | Role.Position p, Some i, None when p.axis = axis ->
              let a, b = rooms i axis in
              (a, 1. -. b)
          | _ -> go (index + 1) rest)
    in
    go 0 m.bindings
  in
  let x0, x1 = along Role.X and y0, y1 = along Role.Y in
  Box2.of_pts (P2.v x0 y0) (P2.v x1 y1)

let rows ?only ctx rd ~id projection ~axes ~domain ~rooms ~warn reads sel =
  let m = rd.mark and stroked = stroked rd.mark in
  let n = count m.shape sel in
  let dropped = Array.make n false in
  let stack = Stacked.of_mark m in
  let intervals =
    lazy
      (match List.assoc_opt reads !(rd.stacks) with
      | Some s -> s
      | None ->
          let s = Option.bind stack (fun st -> stacked ctx rd st reads) in
          rd.stacks := (reads, s) :: !(rd.stacks);
          s)
  in
  (* The bands that the mark's rows take within the bands of the position
     [bd]. *)
  let inner (B b) =
    let bands (role : _ Role.t) =
      let index =
        List.find_index
          (fun (B b) -> String.equal b.role.name role.name)
          m.bindings
      in
      Option.bind index (fun index ->
          let bd = List.nth m.bindings index in
          let read = scaled ctx ~stroked ~rooms rd bd index sel in
          match Option.bind reads.(index) read with
          | None -> None
          | Some (Rows.Col c, _) -> (
              match (Role.equal_range c.role.range Role.Floats, c.band) with
              | Some Type.Equal, Some w -> Some ((c.values : float array), w)
              | _ -> None))
    in
    match b.role.use with
    | Position { axis = X; far = false } -> bands Role.x_in
    | Position { axis = Y; far = false } -> bands Role.y_in
    | _ -> None
  in
  let col index (B b as bd) =
    match Channel.constant b.ch with
    | Some v -> column b.role (Array.make n v)
    | None ->
        let stack =
          match stack with
          | Some st when st.stacked = index -> Lazy.force intervals
          | _ -> None
        in
        let col, miss =
          match
            Option.bind reads.(index)
              (scaled ?stack ?inner:(inner bd) ctx ~stroked ~rooms rd bd index
                 sel)
          with
          | Some col -> col
          | None -> unscaled ctx rd bd index sel
        in
        let (Rows.Col { role; values; _ }) = col in
        drop_outside ~warn ~drawn:"rows" role values miss;
        (match b.role.range with
        | Role.Colors -> ()
        | _ -> Array.iteri (fun i x -> if x then dropped.(i) <- true) miss);
        col
  in
  let wanted (B b) =
    match only with None -> true | Some l -> List.mem b.role.name l
  in
  let cols =
    List.concat
      (List.mapi (fun i b -> if wanted b then [ col i b ] else []) m.bindings)
  in
  let index =
    match sel with All -> Array.init n Fun.id | Rows r -> Array.copy r
  in
  let rows =
    {
      Rows.id;
      shape = m.shape;
      index;
      texts = ctx.texts;
      projection;
      axes;
      domain;
      cut = cut m ~rooms reads;
      cols;
      dropped;
      whole = None;
      edges = m.edges;
      warn;
    }
  in
  List.iter
    (fun (axis, role) ->
      if not (Rows.tiles rows axis) then
        warn (Printf.sprintf "the edges of %s are not monotone" role))
    [ (`X, "x"); (`Y, "y") ];
  rows

(* A colour role bound to data a legend does not show swatches in the ink at
   this fraction of its opacity. *)
let neutral_alpha = 0.5

let swatch ctx m ~id projection ~warn ~scale ~reads ~n ~k u =
  let stroked = stroked m in
  let dropped = ref false in
  let col index (B b) =
    match Channel.constant b.ch with
    | Some v -> Some (column b.role [| v |])
    | None when reads index -> (
        let (F f as s) = ctx.scales.(scale) in
        match base ctx ~stroked b.role.use b.role.range scale with
        | None -> None
        | Some (range, missing) ->
            let fn = fn s range missing (mapping b.ch) in
            let ticks = ticks ctx scale in
            let column = column ~norm:[| u |] ~fn ~ticks in
            let values = [| fn u |] in
            let miss = [| Float.is_nan u |] in
            drop_outside ~warn ~drawn:"keys" b.role values miss;
            if miss.(0) then dropped := true;
            Some
              (match f.kind with
              | Categories ->
                  let k =
                    Option.value ~default:(-1) (Scale.invert_index f.scale u)
                  in
                  let band = Scale.bandwidth f.scale in
                  column ~cats:[| k |] ~band b.role values
              | Quantities ->
                  column ?levels:(levels ctx scale)
                    ~normalize:
                      (Scale.normalize
                         (Option.value ~default:f.scale
                            (Scale.unclamped f.scale)))
                    ~zero:(zero f.scale) b.role values
              | Instants -> column b.role values))
    | None -> (
        match b.role.range with
        | Role.Colors ->
            let ink = Theme.ink (theme ctx) in
            let alpha = Color.alpha ink *. neutral_alpha in
            Some (column b.role [| Color.with_alpha alpha ink |])
        | Role.Floats | Role.Texts | Role.Symbols | Role.Dashes | Role.Panels
        | Role.Param _ ->
            None)
  in
  let cols = List.filter_map Fun.id (List.mapi col m.bindings) in
  if !dropped then None
  else
    Some
      {
        Rows.id;
        shape = [| n |];
        index = [| k |];
        texts = ctx.texts;
        projection;
        axes = (None, None);
        domain = unit_square;
        cut = unit_square;
        cols;
        dropped = [| false |];
        whole = None;
        edges = (None, None);
        warn;
      }

(* [selection m mask] is the rows of [m] that [mask] selects, [None] where it
   selects none, as it does in a mark of no rows. The mask is read only along
   the leading axes it varies along: along the others it selects blocks of
   consecutive rows, as a facet on a leading axis does. *)
let selection m mask =
  if Array.mem 0 m.shape then None
  else
    match mask with
    | `All -> Some All
    | `Mask k -> (
        let shape = m.shape and ks = Nx.shape k in
        let rank = Array.length shape and r = Array.length ks in
        let varies a = a >= rank - r && ks.(a - rank + r) <> 1 in
        let lead = ref rank in
        while !lead > 0 && not (varies (!lead - 1)) do
          decr lead
        done;
        let lead = !lead in
        let block =
          Array.fold_left ( * ) 1 (Array.sub shape lead (rank - lead))
        in
        let ends = Array.mapi (fun a d -> if a < lead then d else 1) shape in
        let k = Nx.flatten (Nx.broadcast_to ends k) in
        match Nx.to_array (Nx.positions k) with
        | [||] -> None
        | ids ->
            let rows = Array.make (Array.length ids * block) 0 in
            Array.iteri
              (fun b id ->
                let first = Int64.to_int id * block in
                for i = 0 to block - 1 do
                  rows.((b * block) + i) <- first + i
                done)
              ids;
            Some (Rows rows))

(* The reach of a mark *)

(* [reach_rows ctx m ~id proj ~warn reads] is the rows a mark's reach is called
   on: one row per symbol its symbol role gives, or one, in which each role of
   float range reading a scale takes the larger end of its range, constants keep
   theirs, a colour reading a scale takes the ink at half its opacity, and other
   roles are unbound. *)
let reach_rows ctx m ~id projection ~warn reads =
  let stroked = stroked m in
  let ink () =
    let ink = Theme.ink (theme ctx) in
    Color.with_alpha (Color.alpha ink *. neutral_alpha) ink
  in
  let col index (B b) =
    match (Channel.constant b.ch, reads.(index)) with
    | Some v, _ -> `Col (column b.role [| v |])
    | None, None -> `None
    | None, Some i -> (
        match b.role.use with
        | Position _ | Within _ | Facet _ -> `None
        | Encoding _ | Value -> (
            match b.role.range with
            | Role.Floats -> (
                match
                  base ctx ~stroked ~steps:false b.role.use b.role.range i
                with
                | None -> `None
                | Some (range, missing) -> (
                    let f = fn ctx.scales.(i) range missing (mapping b.ch) in
                    let ends = [| f 0.; f 1. |] and miss = [| false; false |] in
                    drop_outside ~warn:ignore ~drawn:"" b.role ends miss;
                    match
                      List.filter (Fun.negate Float.is_nan) (Array.to_list ends)
                    with
                    | [] -> `None
                    | v :: vs ->
                        `Col (column b.role [| List.fold_left Float.max v vs |])
                    ))
            | Role.Colors -> `Col (column b.role [| ink () |])
            | Role.Symbols -> (
                match base ctx ~stroked b.role.use b.role.range i with
                | Some (By_index t, _) ->
                    let g = mapping b.ch in
                    let symbols =
                      Array.fold_left
                        (fun acc s ->
                          let s = g s in
                          if List.exists (Symbol.equal s) acc then acc
                          else acc @ [ s ])
                        [] t
                    in
                    `Symbols (List.map (fun s -> column b.role [| s |]) symbols)
                | Some (By_value _, _) | None -> `None)
            | Role.Texts | Role.Dashes | Role.Panels | Role.Param _ -> `None))
  in
  let cols = List.mapi col m.bindings in
  let fixed =
    List.filter_map
      (function `Col c -> Some c | `None | `Symbols _ -> None)
      cols
  in
  let row cols =
    {
      Rows.id;
      shape = [| 1 |];
      index = [| 0 |];
      texts = ctx.texts;
      projection;
      axes = (None, None);
      domain = unit_square;
      cut = unit_square;
      cols;
      dropped = [| false |];
      whole = None;
      edges = (None, None);
      warn;
    }
  in
  match
    List.find_map
      (function `Symbols s -> Some s | `Col _ | `None -> None)
      cols
  with
  | None | Some [] -> [ row fixed ]
  | Some symbols -> List.map (fun s -> row (s :: fixed)) symbols
