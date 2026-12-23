(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
module Scale = Hugin_kit.Scale
open Common
open Figure
open Arrange
open Resolved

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

(* [binding_at l d] is the asks of [l] that set its room at [d], none where it
   keeps none. *)
let binding_at l d =
  let a = room_at l d in
  if a > 0. then List.filter (fun k -> k.ink -. (k.at *. d) >= a) l else []

(* Bisecting an image's length to the floats' precision takes at most this many
   halvings over the lengths a figure takes. *)
let length_rounds = 128

(* An image a point longer that lengthens its side by less than this many points
   leaves it as long. *)
let level = 1e-9

(* [flat e] is the length of the longest image at which the side of [e] is
   shortest. *)
let flat e =
  let share l d =
    List.fold_left (fun m k -> Float.max m k.at) 0. (binding_at l d)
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

let side_of e d =
  let d = Float.max d (flat e) in
  with_rooms d (rooms_at e d)

let least_side e = side_of e 0.

let binding e =
  let d = flat e in
  binding_at e.low d @ binding_at e.high d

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

let rounding x = 4. *. Float.epsilon *. Float.abs x

let image ?(place = 0.) asks l =
  let a, b = room asks l in
  let d = l -. a -. b in
  if d <= Float.max (rounding place) (rounding l) then 0. else d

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

let gather ?without texts (r : Resolved.t) : asks =
  let scales = Array.of_list r.scales in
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
               (Read.reader ~whole:true o.mark part)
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
