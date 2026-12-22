(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Scale = Hugin_kit.Scale
module Time = Hugin_kit.Time
open Common

type _ kind =
  | Quantities : float kind
  | Instants : Time.t kind
  | Categories : string kind

let equal_kind : type a b. a kind -> b kind -> (a, b) Type.eq option =
 fun k k' ->
  match (k, k') with
  | Quantities, Quantities -> Some Type.Equal
  | Instants, Instants -> Some Type.Equal
  | Categories, Categories -> Some Type.Equal
  | (Quantities | Instants | Categories), _ -> None

let pp_kind : type d. Format.formatter -> d kind -> unit =
 fun ppf k ->
  Format.pp_print_string ppf
    (match k with
    | Quantities -> "quantitative"
    | Instants -> "temporal"
    | Categories -> "categorical")

let of_scale_kind : type d. d Scale.kind -> d kind = function
  | Scale.Quantitative -> Quantities
  | Scale.Categorical -> Categories
  | Scale.Temporal -> Instants

type _ lift =
  | Num : {
      x : ('a, 'b, Nx.host) Nx.t;
      valid : Nx.host Nx.bool_t option;
    }
      -> float lift
  | Index : int -> float lift
  | Floats : float array -> float lift
  | Time : {
      counts : ('a, 'b, Nx.host) Nx.t;
      resolution : Time.resolution;
      valid : Nx.host Nx.bool_t option;
    }
      -> Time.t lift
  | Counts : Time.resolution * int64 array -> Time.t lift
  | Cat : {
      codes : ('a, 'b, Nx.host) Nx.t;
      valid : Nx.host Nx.bool_t option;
      labels : string array option;
    }
      -> string lift
  | Strings : string array -> string lift
  | Dim : {
      axis : int;
      valid : Nx.host Nx.bool_t option;
      labels : string array option;
    }
      -> string lift

type 'd data = {
  lift : 'd lift;
  spec : 'd Scale.t option;
  title : string option;
}

type cells = Edges | Centers

type ('d, 'r) t =
  | Const : 'r -> ('d, 'r) t
  | Data : 'd data -> ('d, 'r) t
  | Map : ('r -> 'r) * ('d, 'r) t -> ('d, 'r) t
  | Cells : cells * int * ('d, 'r) t -> ('d, 'r) t
  | Within : (string, 'r) t * (string, 'r) t -> (string, 'r) t

let kind : type d. d lift -> d kind = function
  | Num _ -> Quantities
  | Index _ -> Quantities
  | Floats _ -> Quantities
  | Time _ -> Instants
  | Counts _ -> Instants
  | Cat _ -> Categories
  | Strings _ -> Categories
  | Dim _ -> Categories

let equal_lift : type d e. d lift -> e lift -> (d, e) Type.eq option =
 fun l l' ->
  let ok b = if b then Some Type.Equal else None in
  match (l, l') with
  | Num a, Num b ->
      ok (equal_tensor a.x b.x && Option.equal ( == ) a.valid b.valid)
  | Index k, Index k' -> ok (Int.equal k k')
  | Floats a, Floats b -> ok (Array.equal Float.equal a b)
  | Time a, Time b ->
      ok
        (equal_tensor a.counts b.counts
        && a.resolution = b.resolution
        && Option.equal ( == ) a.valid b.valid)
  | Counts (r, a), Counts (r', b) -> ok (r = r' && Array.equal Int64.equal a b)
  | Cat a, Cat b ->
      ok
        (equal_tensor a.codes b.codes
        && Option.equal ( == ) a.valid b.valid
        && Option.equal equal_strings a.labels b.labels)
  | Strings a, Strings b -> ok (equal_strings a b)
  | Dim a, Dim b ->
      ok
        (Int.equal a.axis b.axis
        && Option.equal ( == ) a.valid b.valid
        && Option.equal equal_strings a.labels b.labels)
  | _ -> None

let rec equal : type d e r. r Role.range -> (d, r) t -> (e, r) t -> bool =
 fun r c c' ->
  match (c, c') with
  | Const v, Const v' -> Role.equal_in r v v'
  | Data a, Data b -> (
      match equal_lift a.lift b.lift with
      | Some Type.Equal ->
          Option.equal Scale.equal a.spec b.spec
          && Option.equal String.equal a.title b.title
      | None -> false)
  | Map (f, c), Map (f', c') -> f == f' && equal r c c'
  | Cells (by, a, c), Cells (by', a', c') ->
      by = by' && Int.equal a a' && equal r c c'
  | Within (i, o), Within (i', o') -> equal r i i' && equal r o o'
  | _ -> false

let rec data : type d r. (d, r) t -> d data option = function
  | Const _ -> None
  | Data d -> Some d
  | Map (_, c) | Cells (_, _, c) -> data c
  | Within (_, c) -> data c

let rec constant : type d r. (d, r) t -> r option = function
  | Const v -> Some v
  | Map (f, c) -> Option.map f (constant c)
  | Data _ | Cells _ | Within _ -> None

let rec mapping : type d r. (d, r) t -> r -> r = function
  | Map (f, c) ->
      let g = mapping c in
      fun v -> f (g v)
  | Cells (_, _, c) -> mapping c
  | Within (_, c) -> mapping c
  | Const _ | Data _ -> Fun.id

let keyed : type d r. (d, r) t -> bool = function
  | Data _ | Cells _ | Within _ -> true
  | Const _ | Map _ -> false

let rec cells : type d r. (d, r) t -> (cells * int * (d, r) t) option = function
  | Cells (by, a, c) -> Some (by, a, c)
  | Map (_, c) -> cells c
  | Const _ | Data _ | Within _ -> None

let rec inner : type d r. (d, r) t -> (string, r) t option = function
  | Within (i, _) -> Some i
  | Map (_, c) -> inner c
  | Const _ | Data _ | Cells _ -> None

let edges_axis c = Option.map (fun (_, a, _) -> a) (cells c)

let rec with_data : type d r. (d, r) t -> d data -> (d, r) t =
 fun c d ->
  match c with
  | Data _ -> Data d
  | Map (f, c) -> Map (f, with_data c d)
  | Cells (_, _, c) -> with_data c d
  | Within (_, c) -> with_data c d
  | Const _ -> c

let scale_kind : type d r. (d, r) t -> d Scale.kind option =
 fun c ->
  match data c with
  | None -> None
  | Some d -> (
      match kind d.lift with
      | Quantities -> Some Scale.Quantitative
      | Instants -> Some Scale.Temporal
      | Categories -> Some Scale.Categorical)

(* Lifts *)

let is_real (type a b) (dtype : (a, b) Nx.dtype) =
  match Nx.Dtype.kind dtype with
  | Float | Signed | Unsigned -> true
  | Complex | Boolean -> false

let is_integer (type a b) (dtype : (a, b) Nx.dtype) =
  match Nx.Dtype.kind dtype with
  | Signed | Unsigned -> true
  | Float | Complex | Boolean -> false

(* [fits s s'] is [true] iff [s] broadcasts to [s'] without growing it. *)
let fits s s' =
  let n = Array.length s and n' = Array.length s' in
  n <= n'
  &&
  let ok = ref true in
  for i = 0 to n - 1 do
    let d = s.(i) in
    if d <> 1 && d <> s'.(n' - n + i) then ok := false
  done;
  !ok

let check_valid fn shape = function
  | None -> ()
  | Some v ->
      if not (fits (Nx.shape v) shape) then
        err fn "valid, of shape %a, does not broadcast to the shape %a" pp_shape
          (Nx.shape v) pp_shape shape

let check_distinct fn labels =
  let seen = Hashtbl.create (Array.length labels) in
  Array.iter
    (fun l ->
      if Hashtbl.mem seen l then err fn "the label %S is repeated" l;
      Hashtbl.add seen l ())
    labels

let num ?scale ?valid ?title x =
  if not (is_real (Nx.dtype x)) then
    err "num" "the dtype %s is not real" (Nx.Dtype.name (Nx.dtype x));
  check_valid "num" (Nx.shape x) valid;
  Data { lift = Num { x; valid }; spec = scale; title }

let time ?scale ?valid ?title resolution counts =
  if not (is_integer (Nx.dtype counts)) then
    err "time" "the dtype %s is not an integer dtype"
      (Nx.Dtype.name (Nx.dtype counts));
  check_valid "time" (Nx.shape counts) valid;
  Data { lift = Time { counts; resolution; valid }; spec = scale; title }

(* The counts are of the coarsest resolution that holds every instant. *)
let instants ?scale ?title a =
  let exact r t =
    match Time.to_int64 r t with
    | Some n -> Time.equal (Time.v r n) t
    | None -> false
  in
  let holds r = Array.for_all (exact r) a in
  match List.find_opt holds Time.[ S; Ms; Us; Ns ] with
  | Some r ->
      let count t = Option.get (Time.to_int64 r t) in
      Data { lift = Counts (r, Array.map count a); spec = scale; title }
  | None ->
      err "instants"
        "int64 counts of no one resolution hold every instant: those of \
         nanoseconds go from 1677 to 2262"

let cat ?scale ?valid ?title ?labels codes =
  if not (is_integer (Nx.dtype codes)) then
    err "cat" "the dtype %s is not an integer dtype"
      (Nx.Dtype.name (Nx.dtype codes));
  check_valid "cat" (Nx.shape codes) valid;
  Option.iter (check_distinct "cat") labels;
  let labels = Option.map Array.copy labels in
  Data { lift = Cat { codes; valid; labels }; spec = scale; title }

let strings ?scale ?title a =
  Data { lift = Strings (Array.copy a); spec = scale; title }

let floats ?scale ?title a =
  Data { lift = Floats (Array.copy a); spec = scale; title }

let dim ?scale ?valid ?title ?labels axis =
  let labels = Option.map Array.copy labels in
  Data { lift = Dim { axis; valid; labels }; spec = scale; title }

let index ?scale ?title axis = Data { lift = Index axis; spec = scale; title }
let const v = Const v
let map_range f c = Map (f, c)

(* One function, so that two channels it makes of one are equal. *)
let same v = v
let unkeyed c = map_range same c
let edges ?(axis = -1) c = Cells (Edges, axis, c)

let axis_of shape k =
  let n = Array.length shape in
  let a = if k < 0 then n + k else k in
  if a < 0 || a >= n then None else Some a

let lift_shape : type d. d lift -> int array option = function
  | Num { x; _ } -> Some (Nx.shape x)
  | Time { counts; _ } -> Some (Nx.shape counts)
  | Cat { codes; _ } -> Some (Nx.shape codes)
  | Strings a -> Some [| Array.length a |]
  | Floats a -> Some [| Array.length a |]
  | Counts (_, a) -> Some [| Array.length a |]
  | Dim { valid = Some v; _ } -> Some (Nx.shape v)
  | Dim { valid = None; _ } | Index _ -> None

(* The axis the centres [c] vary along, counted from the last as their tensor
   broadcasts. *)
let centers (type d r) (c : (d, r) t) : (d, r) t =
  let err fmt = err "centers" fmt in
  if Option.is_some (edges_axis c) then err "the centres are given by cells";
  let axis =
    match data c with
    | None -> err "the centres are a constant"
    | Some { lift = Index k; _ } -> k
    | Some { lift = Dim _ | Cat _ | Strings _; _ } ->
        err "the centres are categories, whose bands are cells already"
    | Some { lift; _ } -> (
        let shape = Option.get (lift_shape lift) in
        let rank = Array.length shape in
        let long k = shape.(k) <> 1 in
        match List.filter long (List.init rank Fun.id) with
        | [ k ] -> k - rank
        | [] -> err "one centre gives its cell no width: give its edges"
        | _ ->
            err "the centres, of shape %a, vary along two axes" pp_shape shape)
  in
  Cells (Centers, axis, c)

let within c outer =
  let check c =
    if Option.is_none (data c) then err "within" "a band is a constant";
    if Option.is_some (edges_axis c) then
      err "within" "a band is given by cells";
    if Option.is_some (inner c) then
      err "within" "a band is within a band already"
  in
  check c;
  check outer;
  Within (c, outer)

let rec varies : type d r. int array -> (d, r) t -> int -> bool =
 fun shape c a ->
  Option.fold ~none:false ~some:(fun i -> varies shape i a) (inner c)
  ||
  match (axis_of shape a, edges_axis c, data c) with
  | None, _, _ | _, _, None -> false
  | Some a, Some k, Some _ -> axis_of shape k = Some a && shape.(a) > 1
  | Some a, None, Some d -> (
      let rank = Array.length shape in
      let along s =
        let off = rank - Array.length s in
        a >= off && s.(a - off) > 1
      in
      match d.lift with
      | Num { x; _ } -> along (Nx.shape x)
      | Time { counts; _ } -> along (Nx.shape counts)
      | Cat { codes; _ } -> along (Nx.shape codes)
      | Strings s -> along [| Array.length s |]
      | Floats s -> along [| Array.length s |]
      | Counts (_, s) -> along [| Array.length s |]
      | Index k | Dim { axis = k; _ } ->
          axis_of shape k = Some a && shape.(a) > 1)
