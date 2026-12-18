(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module M = Nx_array.Move

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

type axis =
  | Becomes of int
  | Whole
  | Reduced of int
  | Blocks of { factor : int; extent : int }
  | Scanned of int
  | Indexed of int
  | Regroups of { axis : int; extent : int }

type rule = Elementwise | Axes of axis array array

type compute = Windows | Partials
type terms = Closes | Keeps | Sums

type 'd t = {
  operands : 'd Devices.placement array;
  result : 'd Devices.placement;
  compute : compute;
}

type named = {
  by : string;
  name : string;
  place : string;
  at : unit Devices.placement;
  read : unit Devices.placement;
}

(* The operands' placements join in the union, a placement of the operation's
   loops: over the results' axes, then each factor [f] that [rule] reduces at
   [factor_axis f], past every axis a value has. *)
let factor_axis f = Nx_array.Layout.max_rank + f
let is_factor a = a >= Nx_array.Layout.max_rank

(* The union's axis that a cut of axis [a] of operand [i], of shape [s], into
   [t] tiles lands on: the result axis it becomes, scans or indexes, the one
   it regroups into where [t] divides both extents, or its factor, in blocks
   where [t] divides both extents. *)
let lands rule i s a t =
  let divides extent = s.(a) mod t = 0 && extent mod t = 0 in
  match rule with
  | Elementwise -> Some a
  | Axes r -> (
      match r.(i).(a) with
      | Becomes a' | Scanned a' | Indexed a' -> Some a'
      | Reduced f -> Some (factor_axis f)
      | Blocks { factor; extent } ->
          if divides extent then Some (factor_axis factor) else None
      | Regroups { axis; extent } -> if divides extent then Some axis else None
      | Whole -> None)

let product s lo hi =
  let p = ref 1 in
  for a = lo to hi - 1 do
    p := !p * s.(a)
  done;
  !p

(* A window of size [1] and step [1] reads each position alone. *)
let alone (w : M.window) = w.size = 1 && w.step = 1

(* The number of axes of [s] of one element after the product [p] of the extents
   before them. Each eager reshape asks it, so it allocates nothing. *)
let units s p =
  let n = ref 0 and q = ref 1 in
  for a = 0 to Array.length s - 1 do
    if s.(a) = 1 && !q = p then incr n;
    q := !q * s.(a)
  done;
  !n

let ambiguous s t =
  let n = Array.length s in
  let a = ref 0 and p = ref 1 and found = ref false in
  while (not !found) && !a < n do
    if s.(!a) = 1 then begin
      let m = units t !p in
      found := m > 0 && m <> units s !p
    end;
    p := !p * s.(!a);
    incr a
  done;
  !found

(* What [m] makes of axis [a] of a value of shape [s]. A reshape pairs the axes
   of one product of the extents before them in order, each with the result's
   next axis of that product and of its extent: [1; 8] to [1; 1; 8] pairs 0 with
   0 and 1 with 2, and [1; 1] to [1] pairs 0 alone. An unpaired axis regroups
   into the result's axis of more than one element of that product: [8] into [2;
   4]'s axis 0, [2; 4]'s axis 0 into [8], and [8] into [1; 2; 4]'s axis 1. Each
   window of a cut into tiles that divide both extents holds whole rows on both
   sides, so each shard reshapes alone: [8] over two devices holds [4] on each,
   which becomes [1; 4]. *)
let moved (m : M.t) s a : axis =
  match m with
  | Permute p -> (
      match Iarray.find_index (( = ) a) p with
      | Some a' -> Becomes a'
      | None -> Whole)
  | Broadcast s' ->
      let a' = a + Iarray.length s' - Array.length s in
      if s.(a) = Iarray.get s' a' then Becomes a' else Whole
  | Reshape s' -> (
      let s' = Iarray.to_array s' in
      let before = product s 0 a in
      let run sh =
        List.filter
          (fun x -> product sh 0 x = before)
          (List.init (Array.length sh) Fun.id)
      in
      let rec next e = function
        | [] -> None
        | y :: ys -> if s'.(y) = e then Some (y, ys) else next e ys
      in
      let rec pair xs ys =
        match xs with
        | [] -> None
        | x :: xs -> (
            match next s.(x) ys with
            | Some (y, ys') -> if x = a then Some y else pair xs ys'
            | None -> if x = a then None else pair xs ys)
      in
      match pair (run s) (run s') with
      | Some a' -> Becomes a'
      | None when before > 0 && s.(a) > 1 -> (
          match List.find_opt (fun y -> s'.(y) > 1) (run s') with
          | Some y -> Regroups { axis = y; extent = s'.(y) }
          | None -> Whole)
      | None -> Whole)
  | Slice rs ->
      let r = Iarray.get rs a in
      if r.start = 0 && r.step = 1 && r.count = s.(a) then Becomes a else Whole
  | Window ws ->
      if Iarray.exists (fun (w : M.window) -> w.axis = a && not (alone w)) ws
      then Whole
      else Becomes a

(* Behind the axes it keeps, put first, a reshape pairs them one to one: [0; 2;
   2] to [0; 2], keeping axis 2 as 1, is [2; 0; 2] to [2; 0] between two maps.
   The kept axes of no element go after the others where those hold elements, so
   that the others regroup after a positive product: [2; 2; 0] to [4; 0],
   keeping axis 2 as 1, is that reshape itself. *)
let stated s t keep =
  let r = Array.length s and r' = Array.length t in
  let kept = Array.make r false in
  Array.iter (fun i -> if i >= 0 then kept.(i) <- true) keep;
  let wide sh =
    List.filter (fun a -> sh.(a) <> 1) (List.init (Array.length sh) Fun.id)
  in
  let ks = List.filter (fun j -> keep.(j) >= 0) (List.init r' Fun.id) in
  let os = List.filter (fun a -> not kept.(a)) (wide s) in
  let ot = List.filter (fun j -> keep.(j) < 0) (wide t) in
  let size sh axes = List.fold_left (fun p a -> p * sh.(a)) 1 axes in
  let n = size s os in
  let first, last =
    if n > 0 && n = size t ot then List.partition (fun j -> t.(j) > 0) ks
    else (ks, [])
  in
  let into =
    List.map (fun j -> keep.(j)) first @ os @ List.map (fun j -> keep.(j)) last
  in
  let mid = first @ ot @ last in
  let back = Array.make r' (-1) in
  List.iteri (fun k j -> back.(j) <- k) mid;
  let pick sh axes = Array.of_list (List.map (fun a -> sh.(a)) axes) in
  let map p n =
    if List.length p = n && List.for_all2 ( = ) p (List.init n Fun.id) then []
    else [ M.Permute (Iarray.of_list p) ]
  in
  let s' = pick s into and t' = pick t mid in
  map into r
  @ (if s' = t' then [] else [ M.Reshape (Iarray.of_array t') ])
  @ map (Array.to_list back) (List.length mid)

let full d = { M.start = 0; count = d; step = 1 }

let extents (w : M.range array) =
  Iarray.init (Array.length w) (fun i -> (w.(i) : M.range).count)

(* A loop: every view asks it, and [Array.exists] allocates its own loop. *)
let empty (w : M.range array) =
  let i = ref 0 in
  while !i < Array.length w && (w.(!i) : M.range).count > 0 do
    incr i
  done;
  !i < Array.length w

(* A loop: [Array.for_all2] allocates its own. *)
let rec contains_from (outer : M.range array) (inner : M.range array) k =
  k = Array.length outer
  ||
  let o = outer.(k) and i = inner.(k) in
  i.start >= o.start
  && i.start + i.count <= o.start + o.count
  && contains_from outer inner (k + 1)

let contains outer inner =
  if Array.length outer <> Array.length inner then
    invalid_arg "Route.contains: windows of different ranks";
  contains_from outer inner 0

let window rule ~operand:i shape (w : M.range array) =
  match rule with
  | Elementwise -> w
  | Axes t ->
      Array.mapi
        (fun a d ->
          match t.(i).(a) with
          | Becomes a' | Scanned a' | Indexed a' -> w.(a')
          | Regroups { axis; extent } ->
              let r = w.(axis) in
              let scale n = n * d / extent in
              { r with start = scale r.start; count = scale r.count }
          | Whole | Reduced _ | Blocks _ -> full d)
        shape

(* Operand [i]'s placement [p], of shape [s], over the union's axes: a cut that
   lands on none of them holds copies. *)
let forward rule i s p = Devices.filter_map (lands rule i s) p

(* The placement [u] over the union's axes moved back to operand [i]'s, of shape
   [s]: a cut of an axis that no axis of the operand lands on holds copies. *)
let backward rule i s u =
  let source a' t =
    let rec find a =
      if a = Array.length s then None
      else if lands rule i s a t = Some a' then Some a
      else find (a + 1)
    in
    find 0
  in
  Devices.filter_map source u

(* [target] with each cut undone that an operand of [shapes] regroups into
   across rows: its tiles do not divide both extents. *)
let aligned rule shapes target =
  match rule with
  | Elementwise -> target
  | Axes r ->
      let across a' t =
        let straddles i s =
          Array.exists
            (fun a ->
              match r.(i).(a) with
              | Regroups { axis; extent } ->
                  axis = a' && (s.(a) mod t <> 0 || extent mod t <> 0)
              | Becomes _ | Scanned _ | Indexed _ | Whole | Reduced _ | Blocks _
                ->
                  false)
            (Array.init (Array.length s) Fun.id)
        in
        Array.exists Fun.id (Array.mapi straddles shapes)
      in
      Devices.filter_map
        (fun a' t -> if across a' t then None else Some a')
        target

(* The axes of operand [i], of rank [rank], that [rule] reduces, scans or
   indexes. *)
let folds rule i rank =
  match rule with
  | Elementwise -> [||]
  | Axes t ->
      Array.of_list
        (List.filter
           (fun a ->
             match t.(i).(a) with
             | Reduced _ | Blocks _ | Scanned _ | Indexed _ -> true
             | Becomes _ | Whole | Regroups _ -> false)
           (List.init rank Fun.id))

(* Whether an axis [rule] folds of an operand of [shapes] has no element,
   but an indexed one: over a target of no element along it, an [Add]'s
   updates still fold, their positions all outside. *)
let folds_empty rule shapes =
  let indexed i a =
    match rule with
    | Axes t -> (
        match t.(i).(a) with
        | Indexed _ -> true
        | Becomes _ | Whole | Reduced _ | Blocks _ | Scanned _ | Regroups _ ->
            false)
    | Elementwise -> false
  in
  Array.exists Fun.id
    (Array.mapi
       (fun i s ->
         Array.exists
           (fun a -> s.(a) = 0 && not (indexed i a))
           (folds rule i (Array.length s)))
       shapes)

(* How the devices compute over operands of [shapes] read at [operands]: by
   partials where one is read cut along an axis [rule] folds, each such axis
   holding elements, since the window law fails there; by windows
   otherwise. *)
let computed rule shapes operands =
  let cut i p =
    let axes = folds rule i (Array.length shapes.(i)) in
    Array.exists (fun a -> Devices.tiles p a > 1) axes
  in
  if
    Array.exists Fun.id (Array.mapi cut operands)
    && not (folds_empty rule shapes)
  then Partials
  else Windows

(* The union [u] without its factors' cuts: where the results lie, the mesh axes
   that cut a factor holding copies. *)
let results u =
  Devices.filter_map (fun a _ -> if is_factor a then None else Some a) u

(* The union [u] without its factors' cuts, where the operation [terms] sums
   them: the mesh axes that cut a factor sum the results. *)
let summed_results terms u =
  match terms with
  | Closes | Keeps -> results u
  | Sums ->
      List.fold_left
        (fun u (a, _) -> if is_factor a then Devices.sum u ~axis:a else u)
        u (Devices.cuts u)

(* Whether an operand of shape [s] at [p] holds, on each device of [q], the
   window [q] gives that device. An empty window reads nothing. *)
let holds p s q =
  let held j =
    let w = Devices.window q s j in
    empty w
    ||
    let i = Devices.index p (Devices.nth q j) in
    i >= 0 && contains (Devices.window p s i) w
  in
  let rec from j = j = Devices.size q || (held j && from (j + 1)) in
  from 0

let gathers r i p s =
  let q = r.operands.(i) in
  (not (Devices.equal p q)) && not (holds p s q)

(* Refusals *)

(* The name the remedy of a refusal gives operand [i]. *)
let name = function
  | 0 -> "x"
  | 1 -> "y"
  | 2 -> "z"
  | i -> "x" ^ string_of_int i

(* Raises: operand [i], at [p], is read at [q]. The remedy places it there, or
   the argument it derives from where [named] knows one. *)
let refuse ~by ~named i p q =
  match named i q with
  | Some n ->
      invalid_argf "%s: %s lies at %a and is read at %a; %s (%a) %s" n.by n.name
        Devices.pp_placement n.at Devices.pp_placement n.read n.place
        Devices.pp_call n.read n.name
  | None ->
      invalid_argf
        "%s: operand %d lies at %a and is read at %a; Nx.place (%a) %s" by i
        Devices.pp_placement p Devices.pp_placement q Devices.pp_call q (name i)

(* Raises: operand [i] lies at [p], a sum the operation does not keep, or
   [what]. The remedy closes it where it lies, or the argument it derives
   from where [named] knows one. *)
let unkept ~by ~named ?(what = "a sum the operation does not keep") i p =
  let q = Devices.closed p in
  match named i q with
  | Some n ->
      invalid_argf "%s: %s lies at %a, %s; %s (%a) %s" n.by n.name
        Devices.pp_placement n.at what n.place Devices.pp_call n.read n.name
  | None ->
      invalid_argf "%s: operand %d lies at %a, %s; Nx.place (%a) %s" by i
        Devices.pp_placement p what Devices.pp_call q (name i)

(* Routes *)

(* The route of operands joined in [order], or the refusal of the first
   operand it cannot read where it lies. *)
let attempt ~by ~named ~terms ~addend rule ps shapes order =
  (* A sum the operation adds to its results is one over their groups: its cuts
     join the union, and its terms are the results'. *)
  let added i =
    (match addend with Some a -> a = i | None -> false)
    && Devices.partial ps.(i)
  in
  let lifted i =
    let p = forward rule i shapes.(i) ps.(i) in
    if added i then Devices.closed p else p
  in
  (* An operand whose cuts do not join the union adds none, and is refused below
     unless it holds what it is read at. *)
  let u =
    List.fold_left
      (fun u i -> Option.value (Devices.union u (lifted i)) ~default:u)
      (lifted (List.hd order))
      (List.tl order)
  in
  let u = aligned rule shapes u in
  (* A folded axis of no element is read whole: no device folds a term. *)
  let u = if folds_empty rule shapes then results u else u in
  (* Results that are no sum take the groups of a sum added to them: they join
     it on each group's first device. *)
  let r = summed_results terms u in
  let r =
    match addend with
    | Some i when added i && not (Devices.partial r) ->
        Option.value (Devices.union r (Devices.uncut ps.(i))) ~default:r
    | Some _ | None -> r
  in
  (* Where operand [i], at [p], is read: at the union moved back to its axes,
     without its sum for an operand that is none, so that the devices add it to
     the first term of each group alone; at the results, for a sum added to
     them. *)
  let at i p =
    let q = backward rule i shapes.(i) (if added i then r else u) in
    if Devices.partial p then q else Devices.closed q
  in
  let read i p =
    let q = at i p in
    (* A sum's terms are read only as the terms of the same groups. *)
    let terms () = Devices.(equal (uncut p) (uncut q)) in
    if Devices.equal p q then Some p
    else if holds p shapes.(i) q && ((not (Devices.partial p)) || terms ()) then
      Some q
    else None
  in
  let reads = Array.mapi read ps in
  (* Whether the results are a sum over other groups than those of the sum added
     to them, operand [i]: closed, it joins theirs. *)
  let apart i =
    added i && Devices.partial r && not Devices.(equal (uncut ps.(i)) (uncut r))
  in
  match Array.find_index Option.is_none reads with
  | Some i when apart i ->
      let what = "a sum over other groups than the result's" in
      Error (fun () -> unkept ~by ~named ~what i ps.(i))
  | Some i -> Error (fun () -> refuse ~by ~named i ps.(i) (at i ps.(i)))
  | None ->
      let operands = Array.map Option.get reads in
      (* The results lie at an operand's own placement where it is theirs, so
         that operations chained over one placement keep it physically. *)
      let own p = Devices.equal p r in
      let result = Option.value (Array.find_opt own ps) ~default:r in
      Ok { operands; result; compute = computed rule shapes operands }

(* The route of operands not all at one placement, or at one that cuts an
   axis an operation other than an elementwise one may read whole. The
   operands join in order. Where that refuses one, those of positions join
   last, so that the values they read keep their cuts. Where that refuses
   too, the positions not whole on every device of the set join as if they
   were, so that the union is the values' alone and each device reads the
   positions it needs, which then move there. *)
let general ~by ~named ~positions ~terms ~addend rule ps shapes =
  let attempt = attempt ~named ~terms ~addend in
  let all = List.init (Array.length ps) Fun.id in
  match attempt ~by rule ps shapes all with
  | Ok r -> r
  | Error first -> (
      let indices, values =
        List.partition (fun i -> List.mem i positions) all
      in
      if indices = [] then first ()
      else
        match attempt ~by rule ps shapes (values @ indices) with
        | Ok r -> r
        | Error last -> (
            let on = Devices.on (Devices.set ps.(0)) in
            let gathered =
              List.filter (fun i -> not (Devices.equal ps.(i) on)) indices
            in
            if gathered = [] then last ()
            else
              let moved i p = if List.mem i gathered then on else p in
              let ps = Array.mapi moved ps in
              match attempt ~by rule ps shapes (values @ indices) with
              | Ok r -> r
              | Error refused -> refused ()))

(* Raises unless [terms] keeps each partial operand of [ps] and they are sums
   over the same groups. A sum added to the results is one over their groups,
   which its route checks. *)
let summed ~by ~named ~addend terms ps =
  let partial =
    List.filter
      (fun i -> Devices.partial ps.(i))
      (List.init (Array.length ps) Fun.id)
  in
  match (terms, partial) with
  | _, [] -> ()
  | Closes, i :: _ -> unkept ~by ~named i ps.(i)
  | (Keeps | Sums), partial -> (
      match List.filter (fun i -> addend <> Some i) partial with
      | [] -> ()
      | i :: rest ->
          let terms = Devices.uncut ps.(i) in
          List.iter
            (fun j ->
              if not (Devices.equal terms (Devices.uncut ps.(j))) then
                let what = "a sum over other groups than another operand's" in
                unkept ~by ~named ~what j ps.(j))
            rest)

let nameless _ _ = None

let route ~by ?(named = nameless) ?(positions = []) ?(terms = Closes) ?addend
    rule ps shapes =
  summed ~by ~named ~addend terms ps;
  (* Operands at one placement are read there, and the results lie there,
     where it cuts no axis or the operation is elementwise: each device reads
     its window of each and computes its window of the results. *)
  let p = ps.(0) in
  let alone = Array.for_all (fun q -> q == p) ps in
  let elementwise = match rule with Elementwise -> true | Axes _ -> false in
  if alone && (elementwise || Devices.cuts p = []) then
    { operands = Array.make (Array.length ps) p; result = p; compute = Windows }
  else
    let r = general ~by ~named ~positions ~terms ~addend rule ps shapes in
    (* A fold over a cut axis closes its partials, which a sum's terms are
       not; a contraction's are terms of its own. *)
    (match (r.compute, terms) with
    | Partials, Sums | Windows, _ -> ()
    | Partials, (Closes | Keeps) ->
        Array.iteri
          (fun i p -> if Devices.partial p then unkept ~by ~named i p)
          ps);
    r
