(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let ranges_closed u = List.tl (src u)
let is_loop u = is Op.End u && ranges_closed u <> []
let is_constant r = is Op.Const (nth r 0)
let extent r = Dtype.Value.to_int (vmax r) + 1
let innermost u = List.hd (closed_ranges u)

(* Whether [u] is an element of storage. An index also takes a lane of a
   computed vector. *)
let is_element u =
  is Op.Index u
  && (is Op.Stage (storage_base (nth u 0)) || Uniform.storages u <> [])

(* The 32-bit registers that the node [u] takes: those of a value loaded or
   computed and those of an accumulator, and none for a literal and for what
   only names storage, a trip or the lanes of others. *)
let words u =
  match op u with
  | Op.Index when not (is_element u) -> 0
  | Op.Index | Op.Load | Op.Wmma -> max_numel u * Heuristic_host.words (dtype u)
  | (Op.Buffer | Op.Alloc) when addrspace u = Some Dtype.Reg ->
      max_numel u * Heuristic_host.words (dtype u)
  | _ when is_elementwise u && not (is_literal u) ->
      max_numel u * Heuristic_host.words (dtype u)
  | _ -> 0

(* The most registers that the nodes [body], listed in their order, hold at
   once, each [weight] of it from its place to its last reader's. *)
let held_at_once body weight =
  let nodes = to_array body in
  let last = Tbl.create 64 in
  let read i u = List.iter (fun s -> Tbl.replace last s i) (src u) in
  Array.iteri read nodes;
  let last i = Option.value (Tbl.find_opt last nodes.(i)) ~default:i in
  Heuristic_host.peak (Array.length nodes) ~last (fun i -> weight nodes.(i))

(* A loop: [e] ends it, [part] is what runs in a trip of [r], and [stores] its
   stores. *)
type loop = { e : t; r : t; part : t list; stores : t list }

let target s = nth s 0

let loop_of e =
  let r = innermost e in
  let gate u = Nodes.mem r (ranges u) in
  let part = toposort ~gate ~calls:Skip (nth e 0) in
  { e; r; part; stores = List.filter (is Op.Store) part }

let stores_of l b =
  List.filter (fun s -> List.memq b (Uniform.storages (target s))) l.stores

(* The elements that a trip reads. *)
let read l =
  let values u = if is Op.Store u then List.tl (src u) else src u in
  let is_read u = is_element u && Nodes.mem l.r (ranges u) in
  List.filter is_read (dedup_nodes (List.concat_map values l.part))

(* Whether trips that run as one load [u] at once: each at a place of its own,
   which in memory no trip stores to. A trip waits for the one before it to read
   what that may have stored. *)
let is_joined l u =
  let is_stored b = addrspace b <> Some Dtype.Reg && stores_of l b <> [] in
  List.exists (fun i -> Nodes.mem l.r (ranges i)) (List.tl (src u))
  && not (List.exists is_stored (Uniform.storages u))

(* What a loop inside does, or a thread's wait for others, which a store that a
   workgroup shares brings with it, is for one trip at a time, as is what may
   store anywhere. Volatile storage is read as the kernel says. Copies of a
   store that splits by a flag no trip changes would each have branches. *)
let runs_alone l =
  let is_memory s = addrspace (target s) <> Some Dtype.Reg in
  let stores_memory = List.exists is_memory l.stores in
  (* A mask of constants, one a lane, is folded later. *)
  let is_fixed c =
    (not (Nodes.mem l.r (ranges c)))
    && op_in_backward_slice_with_self ~calls:Skip c
         Op.[ Param; Buffer; Alloc; Range ]
  in
  let is_volatile b = match arg b with Param p -> p.volatile | _ -> false in
  let alone u =
    match op u with
    | Op.Store ->
        addrspace (target u) = Some Dtype.Local
        || Uniform.storages (target u) = []
    | Op.Index -> List.exists is_volatile (Uniform.storages u)
    | Op.Where ->
        stores_memory
        && (not (is_invalid (base (nth u 2))))
        && List.exists is_fixed (split_uop (nth u 0) Op.And)
    | op -> Own_ranges.closes u || Op.Set.mem op Op.Set.effectful
  in
  List.exists alone l.part

let sum f = List.fold_left (fun n u -> n + f u) 0

(* The most stores of [l] to one storage, but for those that start an
   accumulator. A loop inside that is written out leaves one a trip. *)
let stored_most l =
  let starts s =
    addrspace (target s) = Some Dtype.Reg && is_literal (nth s 1)
  in
  let counted s = List.filter (fun s -> not (starts s)) s in
  List.concat_map (fun s -> Uniform.storages (target s)) l.stores
  |> dedup_nodes
  |> List.fold_left (fun n b -> max n (List.length (counted (stores_of l b)))) 0

(* The registers of what is computed before the loop [l] of [nodes] and read in
   it or after it, but for what an accumulator holds. *)
let across nodes l =
  let later = Tbl.create 64 in
  let visit u =
    if u == l.e || List.exists (Tbl.mem later) (src_without_body u) then
      Tbl.replace later u ()
  in
  List.iter visit nodes;
  let in_loop u = Nodes.mem l.r (ranges u) in
  let before = backward_slice ~calls:Skip l.e in
  let in_register u =
    let is_register at = addrspace at = Some Dtype.Reg in
    match op u with
    | Op.Load -> is_register (nth u 0)
    | Op.Index | Op.Buffer | Op.Alloc -> is_register u
    | _ -> false
  in
  let is_before u = Nodes.mem u before && not (in_loop u || in_register u) in
  let readers = List.filter (fun u -> in_loop u || Tbl.mem later u) nodes in
  sum words (List.filter is_before (dedup_nodes (List.concat_map src readers)))

(* How many trips of [l] run as one, where the kernel's accumulators leave
   [registers]. Trips that load nothing at once have nothing to wait for
   once. *)
let count ~registers nodes l =
  let read = read l in
  let loads = List.filter (is_joined l) read in
  if
    loads = []
    || (not (is_constant l.r && Axis_type.is_serial (axis_type l.r)))
    || runs_alone l
  then 1
  else
    let weight u =
      if is_element u && not (List.memq u read) then 0 else words u
    in
    let trip = max (held_at_once l.part weight) (sum words loads) in
    let copies = max (stored_most l) (sum max_numel loads) in
    let most = Postrange.Scheduler.unroll_max / copies in
    let room = (registers - across nodes l) / max 1 trip in
    max 1 (min (extent l.r) (min most room))

(* The loop [l], [k] of its trips run as one, and those left after the last
   whole [k] behind it:

   for i < n / k: x (i k); ..; x (i k + k - 1)

   x (n / k * k); ..; x (n - 1)

   What the loop did for its trips still holds:

   A trip reads what the ones before it stored, wherever a place comes from: its
   storage is after their stores ([trip]).

   It stores after what they read: {!Order.loads_first}.

   The trips left come after the loop: every storage they reach is after its
   end.

   Trips that meet at a barrier, in a loop inside or in volatile storage do not
   run as one: [runs_alone].

   Two parameters are two storages, as {!Order.loads_first} takes them. *)
let joined l k =
  let n = extent l.r in
  let reached =
    List.map target l.stores @ List.filter is_element l.part
    |> List.concat_map Uniform.storages
    |> dedup_nodes
  in
  (* A trip is what reads [r], and the places it names. One node may name a
     place and the value read there before the loop: a store's target moves, the
     value stays. *)
  let is_trip u =
    Nodes.mem l.r (ranges u)
    || Op.Set.mem (op u) Op.Set.(union movement (of_list Op.[ After; Bitcast ]))
  in
  (* The trip [i], and each node as it is there: every storage after [start] and
     after its stores as they are in the trip [before]. *)
  let trip start before i =
    let made = Tbl.create 64 in
    let rec now u =
      match Tbl.find_opt made u with
      | Some v -> v
      | None ->
          let v = if is_trip u then copy u else u in
          Tbl.replace made u v;
          v
    and copy u =
      match src u with
      | at :: value when is Op.Store u ->
          replace u ~src:(under at :: List.map now value)
      | _ -> under u
    and under u = replace u ~src:(List.map now (src u)) in
    Tbl.replace made l.r i;
    let stored b =
      match before with None -> [] | Some now -> List.map now (stores_of l b)
    in
    let wait b = Tbl.replace made b (after b (start @ stored b)) in
    List.iter wait reached;
    (now (nth l.e 0), now)
  in
  let trips start first count =
    let next (made, before) i =
      let made_i, now = trip start before O.(first + int i) in
      (made_i :: made, Some now)
    in
    fst (List.fold_left next ([], None) (List.init count Fun.id))
  in
  let whole = if k = n then 0 else n / k in
  let loop = replace l.r ~src:[ int whole ] in
  let looped =
    if whole = 0 then []
    else [ end_ (group (trips [ loop ] O.(loop * int k) k)) [ loop ] ]
  in
  let left = trips looped (int (whole * k)) (n - (whole * k)) in
  end_ (group (looped @ left)) (List.filter (( != ) l.r) (ranges_closed l.e))

let run_together (ren : Renderer.t) sink =
  match (ren.output, ren.thread_registers) with
  | Instructions { pace = Some (Waits _); _ }, Some registers ->
      let nodes = toposort ~calls:Skip sink in
      let accumulators =
        List.filter (fun u -> is Op.Alloc u || is Op.Buffer u) nodes
      in
      let registers =
        registers - List.fold_left (fun n u -> n + words u) 0 accumulators
      in
      (* The first end listed whose range is not judged has only judged loops
         inside it. *)
      let rec from_inside judged sink =
        let is_next u =
          is_loop u && not (List.mem (axis_id (innermost u)) judged)
        in
        let nodes = toposort ~calls:Skip sink in
        match List.find_opt is_next nodes with
        | None -> sink
        | Some e ->
            let l = loop_of e in
            let k = count ~registers nodes l in
            from_inside (axis_id l.r :: judged)
              (if k = 1 then sink
               else
                 substitute ~calls:Skip ~pass:Fixed_point sink
                   [ (e, joined l k) ])
      in
      from_inside [] sink
  | _ -> sink
