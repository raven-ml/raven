(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text
module Box2 = Hugin_gg.Box2
module Text = Hugin_text.Text
module Picture = Hugin_vg.Picture
module Scale = Hugin_kit.Scale
module Stack = Hugin_kit.Stack
module Time = Hugin_kit.Time
open Common
open Channel

(* Marks and figures *)

type rows = Rows.t
type reducer = M4 | Cells | Raster | Fields
type reach = Past of (rows -> float) | Drawn

type binding =
  | B : {
      role : ('d, 'r) Role.t;
      ch : ('d, 'r) Channel.t;
      imply : 'd Scale.t option;
      stack : Stack.offset option;
    }
      -> binding

type mark = {
  kind : string;
  reduce : reducer option;
  coord : Coord.t option;
  swatch : (rows -> Picture.t) option;
  given : binding list;
  reach : reach option;
  bindings : binding list;
  edges : int option * int option;
  draw : rows -> Picture.t;
  shape : int array;
}

type sharing = [ `Shared | `Independent ]
type side = [ `Left | `Right | `Top | `Bottom ]
type corner = [ `Top_left | `Top_right | `Bottom_left | `Bottom_right ]
type inside = [ corner | side | `Center ]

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

type place = [ side | `Inside of inside ]
type guide_kind = Axis of { grid : bool } | Legend

type guide = {
  kind : guide_kind;
  scale : string;
  side : place option;
  ncol : int option;
  show : bool;
  title : Text.t option;
}

type t =
  | Mark of mark
  | Layer of t list
  | Grid of {
      rows : t list list;
      widths : float list option;
      heights : float list option;
      gap : float option;
    }
  | Span of { rows : int; cols : int; f : t }
  | Share of (string * sharing) list * t
  | Title of { align : Text.Layout.halign; text : Text.t; f : t }
  | Coord_sys of Coord.t * t
  | Clip of t
  | Name of string * t
  | Bind : 'a View.key * ('a -> t) -> t
  | Inset of { where : mark; at : Box2.t; f : t }
  | Guide of guide
  | Frame

(* Two bindings of one role may read scales of two kinds. *)
let equal_imply : type d e. d Scale.t option -> e Scale.t option -> bool =
 fun i i' ->
  match (i, i') with
  | None, None -> true
  | Some s, Some s' -> (
      match Scale.equal_kind (Scale.kind s) (Scale.kind s') with
      | Some Type.Equal -> Scale.equal s s'
      | None -> false)
  | None, Some _ | Some _, None -> false

let equal_offset (o : Stack.offset) (o' : Stack.offset) =
  match (o, o') with
  | `Zero, `Zero | `Expand, `Expand | `Center, `Center -> true
  | _ -> false

let equal_binding (B b) (B b') =
  String.equal b.role.name b'.role.name
  &&
  match Role.equal_range b.role.range b'.role.range with
  | None -> false
  | Some Type.Equal ->
      Channel.equal b.role.range b.ch b'.ch
      && equal_imply b.imply b'.imply
      && Option.equal equal_offset b.stack b'.stack

let equal_reach r r' =
  match (r, r') with
  | Past f, Past f' -> f == f'
  | Drawn, Drawn -> true
  | (Past _ | Drawn), _ -> false

let equal_mark (m : mark) (m' : mark) =
  String.equal m.kind m'.kind
  && Option.equal ( = ) m.reduce m'.reduce
  && Option.equal Coord.equal m.coord m'.coord
  && Array.equal Int.equal m.shape m'.shape
  && Option.equal ( == ) m.swatch m'.swatch
  && Option.equal equal_reach m.reach m'.reach
  && m.draw == m'.draw
  && List.equal equal_binding m.given m'.given

let equal_sharing (s : sharing) (s' : sharing) =
  match (s, s') with
  | `Shared, `Shared | `Independent, `Independent -> true
  | `Shared, `Independent | `Independent, `Shared -> false

let equal_side (s : side) (s' : side) =
  match (s, s') with
  | `Left, `Left | `Right, `Right | `Top, `Top | `Bottom, `Bottom -> true
  | _ -> false

let pp_side ppf (side : side) =
  Format.pp_print_string ppf
    (match side with
    | `Left -> "left"
    | `Right -> "right"
    | `Top -> "top"
    | `Bottom -> "bottom")

let equal_place (p : place) (p' : place) =
  match (p, p') with
  | (#side as s), (#side as s') -> equal_side s s'
  | `Inside c, `Inside c' -> (
      match (c, c') with
      | `Top_left, `Top_left
      | `Top_right, `Top_right
      | `Bottom_left, `Bottom_left
      | `Bottom_right, `Bottom_right
      | `Center, `Center ->
          true
      | (#side as s), (#side as s') -> equal_side s s'
      | _ -> false)
  | (#side | `Inside _), _ -> false

let pp_place ppf (p : place) =
  match p with
  | #side as s -> pp_side ppf s
  | `Inside c ->
      Format.fprintf ppf "inside %s"
        (match c with
        | `Top_left -> "top left"
        | `Top_right -> "top right"
        | `Bottom_left -> "bottom left"
        | `Bottom_right -> "bottom right"
        | `Top -> "top"
        | `Bottom -> "bottom"
        | `Left -> "left"
        | `Right -> "right"
        | `Center -> "centre")

let equal_guide g g' =
  (match (g.kind, g'.kind) with
    | Axis a, Axis a' -> Bool.equal a.grid a'.grid
    | Legend, Legend -> true
    | Axis _, Legend | Legend, Axis _ -> false)
  && String.equal g.scale g'.scale
  && Option.equal equal_place g.side g'.side
  && Option.equal Int.equal g.ncol g'.ncol
  && Bool.equal g.show g'.show
  && Option.equal Text.equal g.title g'.title

let is_axis g = match g.kind with Axis _ -> true | Legend -> false

let pp_guide ppf g =
  Format.fprintf ppf "%s %S%a%a%s%s%a"
    (match g.kind with Axis _ -> "axis" | Legend -> "legend")
    g.scale
    (Format.pp_print_option (fun ppf s -> Format.fprintf ppf " %a" pp_place s))
    g.side
    (Format.pp_print_option (fun ppf k ->
         Format.fprintf ppf " in %d columns" k))
    g.ncol
    (match g.kind with Axis { grid = true } -> " grid" | _ -> "")
    (if g.show then "" else " hidden")
    (Format.pp_print_option (fun ppf t ->
         Format.fprintf ppf " titled %a" Text.pp t))
    g.title

let equal_halign (a : Text.Layout.halign) (a' : Text.Layout.halign) =
  match (a, a') with
  | `Left, `Left | `Center, `Center | `Right, `Right -> true
  | _ -> false

let rec equal f g =
  match (f, g) with
  | Mark m, Mark m' -> equal_mark m m'
  | Layer fs, Layer gs -> List.equal equal fs gs
  | Grid a, Grid b ->
      List.equal (List.equal equal) a.rows b.rows
      && Option.equal (List.equal Float.equal) a.widths b.widths
      && Option.equal (List.equal Float.equal) a.heights b.heights
      && Option.equal Float.equal a.gap b.gap
  | Span a, Span b -> a.rows = b.rows && a.cols = b.cols && equal a.f b.f
  | Share (p, f), Share (p', g) ->
      List.equal
        (fun (n, s) (n', s') -> String.equal n n' && equal_sharing s s')
        p p'
      && equal f g
  | Title a, Title b ->
      equal_halign a.align b.align && Text.equal a.text b.text && equal a.f b.f
  | Coord_sys (c, f), Coord_sys (c', g) -> Coord.equal c c' && equal f g
  | Clip f, Clip g -> equal f g
  | Name (s, f), Name (s', g) -> String.equal s s' && equal f g
  | Bind (k, fn), Bind (k', fn') -> (
      match View.equal_key k k' with
      | Some Type.Equal -> fn == fn'
      | None -> false)
  | Guide g, Guide g' -> equal_guide g g'
  | Inset a, Inset b ->
      equal_mark a.where b.where && Box2.equal a.at b.at && equal a.f b.f
  | Frame, Frame -> true
  | ( ( Mark _ | Layer _ | Grid _ | Span _ | Share _ | Title _ | Coord_sys _
      | Clip _ | Name _ | Bind _ | Inset _ | Guide _ | Frame ),
      _ ) ->
      false

(* Making marks *)

(* [broadcast s s'] is the shape [s] and [s'] broadcast to, if they do. *)
let broadcast s s' =
  match Nx.broadcast_shapes [ s; s' ] with
  | s -> Some s
  | exception Invalid_argument _ -> None

let role_name (B b) = b.role.name

let find_binding (role : _ Role.t) bindings =
  List.find_opt (fun b -> String.equal (role_name b) role.name) bindings

let check_ends fn bindings (a : _ Role.t) (b : _ Role.t) =
  match (find_binding a bindings, find_binding b bindings) with
  | None, Some _ -> err fn "%s is bound without %s" b.name a.name
  | Some (B ba), Some (B bb) -> (
      match (data ba.ch, data bb.ch) with
      | Some d, Some d'
        when Option.is_none (Scale.equal_kind (kind d.lift) (kind d'.lift)) ->
          err fn "%s and %s hold values of two kinds, %a and %a" a.name b.name
            Channel.pp_kind (kind d.lift) Channel.pp_kind (kind d'.lift)
      | _ -> ())
  | _, None -> ()

(* [check_constant fn b] raises if [b] binds a constant outside its role's
   range. *)
let check_constant fn (B b) =
  match (b.role.range, Role.limits b.role.use, Channel.constant b.ch) with
  | Role.Floats, Some { holds; said }, Some v when not (holds v) ->
      err fn "the %s %a is not %s" b.role.name Float_print.pp v said
  | _ -> ()

let check_binding fn shape (B b as bd) =
  match data b.ch with
  | None -> check_constant fn bd
  | Some d -> (
      (match (Role.scale b.role.use, d.spec, d.title) with
      | None, Some _, _ ->
          err fn "the role %s reads no scale but has a scale" b.role.name
      | None, _, Some _ ->
          err fn "the role %s reads no scale but has a title" b.role.name
      | _ -> ());
      let check_axis k =
        match axis_of shape k with
        | Some a -> a
        | None ->
            err fn "the role %s reads axis %d of the shape %a, which has none"
              b.role.name k pp_shape shape
      in
      match d.lift with
      | Index k -> ignore (check_axis k)
      | Dim { axis; labels; _ } -> (
          let a = check_axis axis in
          match labels with
          | Some l when Array.length l <> shape.(a) ->
              err fn "the role %s has %d labels for an axis of length %d"
                b.role.name (Array.length l) shape.(a)
          | _ -> ())
      | Num _ | Floats _ | Time _ | Counts _ | Cat _ | Strings _ -> ())

let mark_shape fn ?(shape = [||]) bindings =
  if Array.exists (fun d -> d < 0) shape then
    err fn "the shape %a has a negative dimension" pp_shape shape;
  let shape =
    List.fold_left
      (fun shape (B b) ->
        match Option.bind (data b.ch) (fun d -> lift_shape d.lift) with
        | None -> shape
        | Some s -> (
            match broadcast shape s with
            | Some shape -> shape
            | None ->
                err fn
                  "the channel of %s, of shape %a, does not broadcast with the \
                   shape %a"
                  b.role.name pp_shape s pp_shape shape))
      (Array.copy shape) bindings
  in
  List.iter (check_binding fn shape) bindings;
  shape

(* A stacked length has no other end, and only one position stacks. *)
let check_stacks fn bindings =
  let stacked (role : _ Role.t) =
    match find_binding role bindings with
    | Some (B { stack = Some _; _ }) -> true
    | _ -> false
  in
  let ends (a : _ Role.t) (b : _ Role.t) =
    if stacked a && Option.is_some (find_binding b bindings) then
      err fn "%s is stacked and %s is bound" a.name b.name
  in
  ends Role.x Role.x2;
  ends Role.y Role.y2;
  if stacked Role.x && stacked Role.y then err fn "x and y are both stacked"

(* Edges *)

(* A position given by edges ([Channel.Cells]) is lowered when its mark is made.
   [x] bound to [edges ~axis c], [c] holding [n + 1] values, becomes [x] bound
   to the first [n] values and [x2] to the last [n], laid along the axis, so
   that every stage after reads the two ends of each cell as it would read them
   bound by hand. A value missing in [c] is missing in both cells it bounds, by
   the masks both ends share. With the edges 0, 1 and 3 along the last axis of a
   mark of shape [[|2; 2|]], [x] holds 0 and 1 and [x2] holds 1 and 3, each of
   shape [[|1; 2|]], which broadcasts over the first axis.

   Centres are first turned into edges. *)

(* One position given by edges: its role's name, the axis it runs along, counted
   from the first, and its number of cells. *)
type cells = { name : string; at : int; n : int }

(* [neighbours n] is, for each of the [n + 1] edges of the cells centred on [n
   >= 2] values, the first [i] of the two centres [i] and [i + 1] that place it,
   and its distance from [i] in halves of theirs: [1], or [-1] and [3] for the
   outer edges, each as far from its centre as the cell's other edge. *)
let neighbours n =
  Array.init (n + 1) (fun e ->
      let i = Int.max 0 (Int.min (n - 2) (e - 1)) in
      (i, (2 * (e - i)) - 1))

(* [halfway r counts valid] is, in its resolution, the instant [halves] halves
   of the way from the count [i] of [counts], in the resolution [r], to the
   next, for the [halves] of {!neighbours}. A finer resolution keeps a half
   whole where the counts [valid] marks fit in it, and elsewhere it is rounded
   down. An instant past the first or the last one representable is that one. *)
let halfway r counts valid =
  let limit = Int64.div Int64.max_int 4000L in
  let fits n =
    Int64.compare (Int64.neg limit) n < 0 && Int64.compare n limit < 0
  in
  let fit =
    match valid with
    | None -> Array.for_all fits counts
    | Some v -> Array.for_all2 (fun ok n -> (not ok) || fits n) v counts
  in
  let r, k =
    match r with
    | Time.S when fit -> (Time.Ms, 1000L)
    | Time.Ms when fit -> (Time.Us, 1000L)
    | Time.Us when fit -> (Time.Ns, 1000L)
    | r -> (r, 1L)
  in
  let half n = Int64.shift_right n 1 and odd n = Int64.logand n 1L in
  let add n d =
    let s = Int64.add n d in
    if Int64.compare d 0L >= 0 && Int64.compare s n < 0 then Int64.max_int
    else if Int64.compare d 0L < 0 && Int64.compare s n > 0 then Int64.min_int
    else s
  in
  let at (i, halves) =
    let a = Int64.mul k counts.(i) and b = Int64.mul k counts.(i + 1) in
    (* Halves first, since [b - a] can overflow: half of it, rounded down, and
       up. *)
    let down =
      Int64.sub
        (Int64.sub (half b) (half a))
        (Int64.logand (odd a) (odd (Int64.lognot b)))
    in
    let up = Int64.add down (Int64.logxor (odd a) (odd b)) in
    if halves < 0 then add a (Int64.neg up)
    else if halves = 1 then add a down
    else add b down
  in
  (r, at)

(* [edged fn name d ~cells] is the data of the edges of the cells whose centres
   [d] holds, [cells] being their number for an index. An edge between centres
   one of which is missing is missing. No cell lies about each of two equal
   neighbours, which raise. *)
let edged (type d) fn name (d : d data) ~cells : d data =
  let edges : type a b.
      (a, b) Nx.dtype ->
      int ->
      none:a ->
      (int * int -> a) ->
      (a, b, Nx.host) Nx.t =
   fun dtype n ~none at ->
    (* No centre leaves one edge, which bounds no cell. *)
    if n = 0 then Nx.full dtype [| 1 |] none
    else Nx.create dtype [| n + 1 |] (Array.map at (neighbours n))
  in
  let mask =
    Option.map (fun v ->
        edges Nx.bool (Array.length v) ~none:true (fun (i, _) ->
            v.(i) && v.(i + 1)))
  in
  let apart cs valid equal =
    let present i = Option.fold ~none:true ~some:(fun v -> v.(i)) valid in
    for i = 0 to Array.length cs - 2 do
      if equal cs.(i) cs.(i + 1) && present i && present (i + 1) then
        err fn
          "the centres %d and %d of %s are equal, so no cell lies about each: \
           give both ends, %s and %s2"
          i (i + 1) name name name
    done
  in
  let quantities spec cs valid =
    let spec = Option.value spec ~default:(Scale.linear ()) in
    (* A value the scale cannot place, as 0 on a log scale, is missing. *)
    let equal a b =
      Float.equal a b && Float.is_finite (Scale.along spec a b 0.5)
    in
    apart cs valid equal;
    edges Nx.float64 (Array.length cs) ~none:0. (fun (i, halves) ->
        Scale.along spec cs.(i) cs.(i + 1) (Float.of_int halves /. 2.))
  in
  let instants resolution cs valid =
    apart cs valid Int64.equal;
    let resolution, at = halfway resolution cs valid in
    let counts = edges Nx.int64 (Array.length cs) ~none:0L at in
    Time { counts; resolution; valid = mask valid }
  in
  let laid shape =
    Option.map (fun v -> Nx.to_array (Nx.broadcast_to shape v))
  in
  match d.lift with
  | Num { x; valid } ->
      let cs = Nx.to_array (Nx.cast Nx.float64 x) in
      let valid = laid (Nx.shape x) valid in
      {
        d with
        lift = Num { x = quantities d.spec cs valid; valid = mask valid };
      }
  | Floats cs ->
      { d with lift = Num { x = quantities d.spec cs None; valid = None } }
  | Index _ ->
      let edge e = Float.of_int e -. 0.5 in
      { d with lift = Floats (Array.init (cells () + 1) edge) }
  | Time { counts; resolution; valid } ->
      let cs = Nx.to_array (Nx.cast Nx.int64 counts) in
      let held = Option.map Nx.logical_not (beyond_int64 counts) in
      let valid =
        match (valid, held) with
        | Some v, Some h -> Some (Nx.logical_and v h)
        | None, m | m, None -> m
      in
      let valid = laid (Nx.shape counts) valid in
      { d with lift = instants resolution cs valid }
  | Counts (resolution, cs) -> { d with lift = instants resolution cs None }
  | Dim _ | Cat _ | Strings _ -> d

(* [ends fn name e valid ~rank ~at] is the first and the last [n] of the [n + 1]
   values of [e], each laid along the axis [at] of a shape of rank [rank], and
   their mask, where both values a cell lies between are valid. *)
let ends fn name (type a b) (e : (a, b, Nx.host) Nx.t) valid ~rank ~at =
  if Array.length (Nx.shape e) <> 1 then
    err fn "the edges of %s have the shape %a, of a rank other than 1" name
      pp_shape (Nx.shape e);
  let m = Nx.numel e in
  if m = 0 then err fn "the edges of %s hold no value" name;
  let n = m - 1 in
  let lay t =
    Nx.reshape (Array.init rank (fun k -> if k = at then n else 1)) t
  in
  let first t = Nx.slice [ Nx.R (0, n) ] t
  and last t = Nx.slice [ Nx.R (1, m) ] t in
  let valid =
    Option.map
      (fun v ->
        let v = Nx.broadcast_to [| m |] v in
        lay (Nx.logical_and (first v) (last v)))
      valid
  in
  (lay (first e), lay (last e), valid, n)

(* [cut fn name d ~rank ~at] is the data of the near and far ends of the cells
   whose edges [d] holds, and their number. The far ends have no title, so the
   scale takes the title once. *)
let rec cut : type d.
    string -> string -> d data -> rank:int -> at:int -> d data * d data * int =
 fun fn name d ~rank ~at ->
  match d.lift with
  | Num { x; valid } ->
      let lo, hi, valid, n = ends fn name x valid ~rank ~at in
      ( { d with lift = Num { x = lo; valid } },
        { d with lift = Num { x = hi; valid }; title = None },
        n )
  | Floats a ->
      let x = Nx.create Nx.float64 [| Array.length a |] a in
      let lo, hi, valid, n = ends fn name x None ~rank ~at in
      ( { d with lift = Num { x = lo; valid } },
        { d with lift = Num { x = hi; valid }; title = None },
        n )
  | Time { counts; resolution; valid } ->
      let lo, hi, valid, n = ends fn name counts valid ~rank ~at in
      ( { d with lift = Time { counts = lo; resolution; valid } },
        { d with lift = Time { counts = hi; resolution; valid }; title = None },
        n )
  | Counts (resolution, a) ->
      let counts = Nx.create Nx.int64 [| Array.length a |] a in
      let lift = Time { counts; resolution; valid = None } in
      cut fn name { d with lift } ~rank ~at
  | Index _ -> err fn "the edges of %s are an index" name
  | Dim _ -> err fn "the edges of %s are a dim" name
  | Cat _ | Strings _ -> err fn "the edges of %s are categories" name

(* The rank a mark of [shape] and [given] has at least: that of its channels'
   shapes, and enough for the axis of each position given by edges. *)
let least_rank shape given =
  List.fold_left
    (fun r (B b) ->
      match edges_axis b.ch with
      | Some k -> Int.max r (if k < 0 then -k else k + 1)
      | None -> (
          match Option.bind (data b.ch) (fun d -> lift_shape d.lift) with
          | Some s -> Int.max r (Array.length s)
          | None -> r))
    (Array.length shape) given

(* [lower_binding fn ~rank ~length given b] is the bindings of [b], one of
   [given], and where its cells lie if it is a position given by cells. [length
   at] is the length of the mark's axis [at]. *)
let lower_binding fn ~rank ~length given (B b as bd) =
  match cells b.ch with
  | None -> ([ bd ], None)
  | Some (by, k, inner) -> (
      let name = b.role.name in
      if Option.is_some (edges_axis inner) then
        err fn "the edges of %s are given by edges" name;
      let far : _ Role.t =
        match name with
        | "x" -> Role.x2
        | "y" -> Role.y2
        | _ -> err fn "edges are bound to %s, which is neither x nor y" name
      in
      if Option.is_some (find_binding far given) then
        err fn "%s is bound beside a %s given by edges" far.name name;
      if Option.is_some b.stack then
        err fn "%s is given by edges and stacked" name;
      let at = if k < 0 then rank + k else k in
      match (Role.equal_range b.role.range Role.Floats, data inner) with
      | None, _ -> err fn "edges are bound to %s, which is neither x nor y" name
      | Some _, None -> err fn "the edges of %s are a constant" name
      | Some Type.Equal, Some d ->
          let d =
            match by with
            | Edges -> d
            | Centers -> edged fn name d ~cells:(fun () -> length at)
          in
          let near, far_data, n = cut fn name d ~rank ~at in
          let x = B { b with ch = with_data b.ch near }
          and x2 =
            B
              {
                role = far;
                ch = with_data b.ch far_data;
                imply = None;
                stack = None;
              }
          in
          ([ x; x2 ], Some { name; at; n }))

(* [split fn b] is [b], and the binding of its inner bands if it is a position
   made of bands within bands. *)
let split fn (B b as bd) =
  match (Channel.inner b.ch, data b.ch) with
  | None, _ | _, None -> [ bd ]
  | Some inner, Some outer -> (
      let role : _ Role.t =
        match b.role.name with
        | "x" -> Role.x_in
        | "y" -> Role.y_in
        | name -> err fn "a band within a band is bound to %s, not x or y" name
      in
      match Role.equal_range b.role.range role.range with
      | None -> assert false (* [x] and [y] map into floats. *)
      | Some Type.Equal ->
          [
            B { b with ch = with_data b.ch outer };
            B { role; ch = inner; imply = None; stack = None };
          ])

(* [lower fn ~shape given] is the bindings of [given] with each position made of
   bands within bands split in two and each given by edges lowered, and the
   positions given by edges. *)
let lower fn ?(shape = [||]) given =
  let given = List.concat_map (split fn) given in
  let rank = least_rank shape given in
  (* The centres of an index are as many as the other channels make its axis
     long: an index holds no tensor. *)
  let length at =
    let shape' =
      List.fold_left
        (fun s (B b) ->
          match
            (cells b.ch, Option.bind (data b.ch) (fun d -> lift_shape d.lift))
          with
          | None, Some s' -> Option.value (broadcast s s') ~default:s
          | _ -> s)
        shape given
    in
    let at = at - (rank - Array.length shape') in
    if at < 0 then 1 else shape'.(at)
  in
  let lowered = List.map (lower_binding fn ~rank ~length given) given in
  (List.concat_map fst lowered, List.filter_map snd lowered)

(* [check_cells fn shape cells] raises unless the axis of each position given by
   edges is as long as its cells are many: a channel of length [1] along it
   grows, and edges do not. *)
let check_cells fn shape cells =
  List.iter
    (fun c ->
      if shape.(c.at) <> c.n then
        err fn "the edges of %s bound %d cells along axis %d, of length %d"
          c.name c.n c.at shape.(c.at))
    cells

let broadcast_shape fn ?shape given =
  let bindings, cells = lower fn ?shape given in
  let s = mark_shape fn ?shape bindings in
  check_cells fn s cells;
  s

let make_mark fn ~name ?reduce ?coord ?shape ?swatch ?reach given draw =
  if name = "" then err fn "the name is empty";
  let rec distinct = function
    | [] -> ()
    | b :: rest ->
        if
          List.exists (fun b' -> String.equal (role_name b') (role_name b)) rest
        then err fn "the role %s is bound twice" (role_name b);
        distinct rest
  in
  distinct given;
  let bindings, cells = lower fn ?shape given in
  check_ends fn bindings Role.x Role.x2;
  check_ends fn bindings Role.y Role.y2;
  check_stacks fn bindings;
  let shape = mark_shape fn ?shape bindings in
  check_cells fn shape cells;
  let along role =
    List.find_map
      (fun c -> if String.equal c.name role then Some c.at else None)
      cells
  in
  {
    kind = name;
    reduce;
    coord;
    swatch;
    reach;
    given;
    bindings;
    edges = (along "x", along "y");
    draw;
    shape;
  }

(* Composing *)

let layer fs = Layer fs

let check_weights fn = function
  | None -> ()
  | Some ws ->
      List.iter
        (fun w ->
          if not (is_pos w) then
            err fn "the weight %a is not finite and positive" Float_print.pp w)
        ws

let grid ?widths ?heights ?gap rows =
  check_weights "grid" widths;
  check_weights "grid" heights;
  Option.iter
    (fun gap ->
      if not (Float.is_finite gap && gap >= 0.) then
        err "grid" "the gap %a is not finite and at least 0" Float_print.pp gap)
    gap;
  Grid { rows; widths; heights; gap }

let span ?(rows = 1) ?(cols = 1) f =
  if rows < 1 || cols < 1 then err "span" "%d × %d is less than 1 × 1" rows cols;
  Span { rows; cols; f }

let share pairs f =
  let rec distinct = function
    | [] -> ()
    | (n, _) :: rest ->
        if List.mem_assoc n rest then
          err "share" "the scale %S is named twice" n;
        distinct rest
  in
  distinct pairs;
  Share (pairs, f)

let title' ?(align = `Left) text f = Title { align; text; f }
let title ?align s f = title' ?align (Text.v s) f
let coord c f = Coord_sys (c, f)
let clip f = Clip f

let name s f =
  match s with
  | "" -> err "name" "the name is empty"
  | "axis" | "legend" | "panel" | "cell" ->
      err "name" "%S is the segment of generated nodes" s
  | _ -> Name (s, f)

let bind k fn = Bind (k, fn)

(* An inset lies in the panels where a mark of its facet channels has a row. *)
let undrawn _ = Picture.empty

let inset ?fx ?fy ~at f =
  let within lo hi = 0. <= lo && lo < hi && hi <= 1. in
  if
    not
      (within (Box2.minx at) (Box2.maxx at)
      && within (Box2.miny at) (Box2.maxy at))
  then
    err "inset"
      "the box %a is empty or passes the panel's, from (0, 0) to (1, 1)" Box2.pp
      at;
  let facet role =
    Option.map (fun ch -> B { role; ch; imply = None; stack = None })
  in
  let facets = List.filter_map Fun.id [ facet Role.fx fx; facet Role.fy fy ] in
  Inset { where = make_mark "inset" ~name:"inset" facets undrawn; at; f }

let axis' ?side ?(grid = false) ?(show = true) ?title scale =
  let side = Option.map (fun s -> (s : side :> place)) side in
  Guide { kind = Axis { grid }; scale; side; ncol = None; show; title }

let axis ?side ?grid ?show ?title scale =
  axis' ?side ?grid ?show ?title:(Option.map Text.v title) scale

(* A legend's place may be given as a [side], whose type is closed. *)
let place : [< place ] -> place = function
  | (`Left | `Right | `Top | `Bottom) as s -> s
  | `Inside c -> `Inside c

let legend' ?side ?ncol ?(show = true) ?title scale =
  (match ncol with
  | Some k when k < 1 -> err "legend" "%d columns is less than 1" k
  | _ -> ());
  let side = Option.map place side in
  Guide { kind = Legend; scale; side; ncol; show; title }

let legend ?side ?ncol ?show ?title scale =
  legend' ?side ?ncol ?show ?title:(Option.map Text.v title) scale

let frame () = Frame
