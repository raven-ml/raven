(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module P2 = Hugin_gg.P2
module Box2 = Hugin_gg.Box2
module Path = Hugin_gg.Path
module Color = Hugin_gg.Color
module Text = Hugin_text.Text
module Picture = Hugin_vg.Picture
module Scale = Hugin_kit.Scale

(* Columns *)

type col =
  | Col : {
      role : ('d, 'r) Role.t;
      values : 'r array;
      norm : float array option;
      unclamped : float array option;
      fn : (float -> 'r) option;
      ticks : float array option;
      levels : float array option;
      normalize : (float -> float) option;
      cats : int array option;
      band : float option;
      zero : float option;
      start : float array option;
    }
      -> col

(* Rows *)

type fitted = Fitted : 'd Scale.t -> fitted

type t = {
  id : Common.id;
  shape : int array;
  index : int array;
  texts : Texts.t;
  projection : Coord.projection;
  axes : fitted option * fitted option;
  domain : Box2.t;
  cut : Box2.t;
  cols : col list;
  dropped : bool array;
  whole : t option;
  edges : int option * int option;
  warn : string -> unit;
}

let pick a ks = Array.map (fun k -> a.(k)) ks

let select_col ks (Col c) =
  Col
    {
      c with
      values = pick c.values ks;
      norm = Option.map (fun a -> pick a ks) c.norm;
      unclamped = Option.map (fun a -> pick a ks) c.unclamped;
      cats = Option.map (fun a -> pick a ks) c.cats;
      start = Option.map (fun a -> pick a ks) c.start;
    }

let select r ks =
  {
    r with
    index = pick r.index ks;
    cols = List.map (select_col ks) r.cols;
    dropped = pick r.dropped ks;
    whole = None;
  }

let alike r r' =
  let same (Col c) (Col c') =
    match Role.equal_range c.role.range c'.role.range with
    | Some Type.Equal ->
        String.equal c.role.name c'.role.name
        && Array.equal (Role.equal_in c.role.range) c.values c'.values
    | None -> false
  in
  List.equal same r.cols r'.cols

let present r =
  if not (Array.exists Fun.id r.dropped) then r
  else
    let kept = ref [] in
    for i = Array.length r.dropped - 1 downto 0 do
      if not r.dropped.(i) then kept := i :: !kept
    done;
    { (select r (Array.of_list !kept)) with whole = Some r }

(* Observing *)

let length r = Array.length r.index

let find r (role : _ Role.t) =
  List.find_opt (fun (Col c) -> String.equal c.role.name role.name) r.cols

let get : type d v. t -> (d, v) Role.t -> v array option =
 fun r role ->
  match find r role with
  | None -> None
  | Some (Col c) -> (
      match Role.equal_range c.role.range role.range with
      | Some Type.Equal -> Some (Array.copy c.values)
      | None -> None)

let normalized r (role : _ Role.t) =
  Option.bind (find r role) (fun (Col c) -> Option.map Array.copy c.norm)

let unclamped r (role : _ Role.t) =
  Option.bind (find r role) (fun (Col c) ->
      match c.unclamped with Some _ as u -> u | None -> c.norm)

let range : type d v. t -> (d, v) Role.t -> (float -> v) option =
 fun r role ->
  match find r role with
  | None -> None
  | Some (Col c) -> (
      match Role.equal_range c.role.range role.range with
      | Some Type.Equal -> c.fn
      | None -> None)

let ticks r (role : _ Role.t) =
  Option.bind (find r role) (fun (Col c) -> Option.map Array.copy c.ticks)

let levels r (role : _ Role.t) =
  Option.bind (find r role) (fun (Col c) -> Option.map Array.copy c.levels)

let normalize r (role : (float, _) Role.t) =
  Option.bind (find r role) (fun (Col c) -> c.normalize)

let scale : type d. t -> [ `X | `Y ] -> d Scale.kind -> d Scale.t option =
 fun r axis kind ->
  match match axis with `X -> fst r.axes | `Y -> snd r.axes with
  | None -> None
  | Some (Fitted s) -> (
      match Scale.equal_kind (Scale.kind s) kind with
      | Some Type.Equal -> Some s
      | None -> None)

(* A position: the normalised value of each row, the bandwidth of its band scale
   or the normalised zero of its continuous one, and whether it reads a
   scale. *)
type position = {
  us : float array;
  band : float option;
  zero : float option;
  start : float array option;
  scaled : bool;
}

let position r role : position option =
  match find r role with
  | None -> None
  | Some (Col c) -> (
      match Role.equal_range c.role.range Role.Floats with
      | Some Type.Equal ->
          Some
            {
              us = c.values;
              band = c.band;
              zero = c.zero;
              start = c.start;
              scaled = Option.is_some c.norm;
            }
      | None -> None)

let unplaced r =
  let missing role =
    match position r role with
    | Some p -> Array.exists Float.is_nan p.us
    | None -> false
  in
  missing Role.x || missing Role.y

let edges r = function `X -> fst r.edges | `Y -> snd r.edges

let positions r =
  let n = length r in
  let at role =
    match position r role with
    | Some p -> Array.copy p.us
    | None -> Array.make n 0.5
  in
  (* A position given by edges is the middle of its cell. *)
  let mid axis near far =
    match edges r axis with
    | None -> at near
    | Some _ ->
        let a = at near and b = at far in
        Array.init n (fun i -> (a.(i) +. b.(i)) /. 2.)
  in
  (mid `X Role.x Role.x2, mid `Y Role.y Role.y2)

(* A row lies in the box where the panel cuts, its edges included. *)
let points r =
  let us, vs = positions r in
  let n = length r in
  let xs = Array.make n Float.nan and ys = Array.make n Float.nan in
  let c = r.cut in
  let inside lo hi u = lo <= u && u <= hi in
  let within_x = inside (Box2.minx c) (Box2.maxx c)
  and within_y = inside (Box2.miny c) (Box2.maxy c) in
  for i = 0 to n - 1 do
    if within_x us.(i) && within_y vs.(i) then begin
      let p = Coord.point r.projection us.(i) vs.(i) in
      xs.(i) <- P2.x p;
      ys.(i) <- P2.y p
    end
  done;
  (xs, ys)

(* [ends p i] is the interval a position covers in its own right: its band on a
   band scale, and its value otherwise. *)
let ends p i =
  let u = p.us.(i) in
  match p.band with Some w -> (u -. (w /. 2.), u +. (w /. 2.)) | None -> (u, u)

let extent r axis =
  let n = length r in
  let near, far =
    match axis with `X -> (Role.x, Role.x2) | `Y -> (Role.y, Role.y2)
  in
  let lo = Array.make n Float.nan and hi = Array.make n Float.nan in
  let cover i =
    match (position r near, position r far) with
    | None, _ -> (0., 1.)
    | Some p, Some p2 ->
        let a, b = ends p i and a', b' = ends p2 i in
        (Float.min a a', Float.max b b')
    | Some { start = Some s; us; _ }, None -> (s.(i), us.(i))
    | Some p, None -> (
        match (p.band, p.zero) with
        | Some _, _ -> ends p i
        | None, Some z when p.scaled -> (z, p.us.(i))
        | _ -> ends p i)
  in
  for i = 0 to n - 1 do
    let a, b = cover i in
    lo.(i) <- a;
    hi.(i) <- b
  done;
  (lo, hi)

(* The cells of a position given by edges tile iff their edges are monotone once
   normalised: no two cells run in opposite directions. *)
let tiles r axis =
  let near, far =
    match axis with `X -> (Role.x, Role.x2) | `Y -> (Role.y, Role.y2)
  in
  match (edges r axis, position r near, position r far) with
  | Some _, Some p, Some p2 ->
      let up = ref false and down = ref false in
      Array.iteri
        (fun i a ->
          let d = p2.us.(i) -. a in
          if d > 0. then up := true else if d < 0. then down := true)
        p.us;
      not (!up && !down)
  | _ -> true

let project r p = Path.transform (Coord.affine r.projection) (Path.crop r.cut p)

(* A series being split: the rows of its run so far and its runs before it, each
   latest first. *)
type split = { mutable run : int list; mutable past : int list list }

(* Two rows are in one series iff they share their index along every axis but
   the last and their category in every band channel that is not a position. A
   dropped row between two rows of a series, which only the whole holds, ends a
   run. *)
let series r =
  let r = Option.value r.whole ~default:r in
  let last =
    match Array.length r.shape with 0 -> 1 | k -> max 1 r.shape.(k - 1)
  in
  let cats =
    List.filter_map
      (fun (Col c) ->
        match c.role.use with Position _ | Within _ -> None | _ -> c.cats)
      r.cols
  in
  let groups = Hashtbl.create 16 and order = ref [] in
  Array.iteri
    (fun i datum ->
      let key = (datum / last, List.map (fun a -> a.(i)) cats) in
      match (Hashtbl.find_opt groups key, r.dropped.(i)) with
      | None, true -> ()
      | None, false ->
          let s = { run = [ i ]; past = [] } in
          Hashtbl.add groups key s;
          order := s :: !order
      | Some s, false -> s.run <- i :: s.run
      | Some { run = []; _ }, true -> ()
      | Some s, true ->
          s.past <- s.run :: s.past;
          s.run <- [])
    r.index;
  let run ks = select r (Array.of_list (List.rev ks)) in
  let runs s = if s.run = [] then s.past else s.run :: s.past in
  List.rev_map (fun s -> List.rev_map run (runs s)) !order

let glyphs c at l =
  let run acc colour o run =
    let colour = Option.value colour ~default:c in
    Picture.glyphs colour (P2.v (P2.x at +. P2.x o) (P2.y at +. P2.y o)) run
    :: acc
  in
  Picture.group (List.rev (Text.Layout.fold run [] l))

let text ?(halign = `Center) ?(valign = `Middle) r c at s =
  let l = Texts.set ~halign ~valign r.texts 1. s in
  (match Text.Layout.missing l with
  | [] -> ()
  | us ->
      r.warn
        (Format.asprintf "the text %a has %s, which no face of the theme has"
           Text.pp s
           (String.concat ", "
              (List.map (fun u -> Printf.sprintf "U+%04X" (Uchar.to_int u)) us))));
  glyphs c at l
