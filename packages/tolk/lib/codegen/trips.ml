(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let ranges_closed u = List.tl (src u)
let is_loop u = (is Op.Reduce u || is Op.End u) && ranges_closed u <> []
let is_constant r = is Op.Const (nth r 0)
let extent r = Dtype.Value.to_int (vmax r) + 1
let innermost u = List.hd (Linearizer.closed_ranges u)

(* Whether [u] reads an element of memory. An index also takes a lane of a
   computed vector. *)
let is_element u =
  is Op.Index u
  &&
  let read = storage_base (nth u 0) in
  Op.Set.mem (op read) Op.Set.defines || is Op.Stage read

(* The 32-bit registers that the node [u] takes: those of a value loaded,
   computed or accumulated, and none for a literal and for what only names
   storage, a trip or the lanes of others. *)
let words u =
  match op u with
  | Op.Index when not (is_element u) -> 0
  | Op.Index | Op.Load | Op.Reduce | Op.Wmma ->
      max_numel u * Heuristic_host.words (dtype u)
  | _ when is_elementwise u && not (is_literal u) ->
      max_numel u * Heuristic_host.words (dtype u)
  | _ -> 0

(* The most registers that the nodes [body], listed in their order, hold at
   once, each [weight] of it from its place to its last reader's. *)
let held_at_once body weight =
  let nodes = Array.of_list body in
  let last = Tbl.create 64 in
  let read i u = List.iter (fun s -> Tbl.replace last s i) (src u) in
  Array.iteri read nodes;
  let last i = Option.value (Tbl.find_opt last nodes.(i)) ~default:i in
  Heuristic_host.peak (Array.length nodes) ~last (fun i -> weight nodes.(i))

(* The threads of the kernel whose nodes are [nodes], where its ranges state
   them. *)
let threads nodes =
  let shared u =
    is Op.Range u && List.mem (axis_type u) Axis_type.[ Global; Local; Warp ]
  in
  let ranges = List.filter shared nodes in
  if List.for_all is_constant ranges then
    Some (List.fold_left (fun n r -> n * extent r) 1 ranges)
  else None

(* How many trips of [r], which the nodes [closing] close first, run as one,
   [part] being what runs inside it, where a thread has [registers] and keeps
   [in_flight] loads of global memory in flight. [loops] close the kernel's. *)
let count ~registers ~in_flight ~loops r closing part =
  (* A copy would share the accumulator of a loop, run beside another what acts
     in its turn, or take shared memory of its own for a group's. *)
  let runs_alone u =
    Own_ranges.closes u || Op.Set.mem (op u) Op.Set.effectful
  in
  let sum f = List.fold_left (fun n u -> n + f u) 0 in
  let loads = sum (fun u -> if is_element u then max_numel u else 0) part in
  let is_value = List.for_all (is Op.Reduce) closing in
  if
    loads = 0
    || (not (is_constant r && is_value))
    || List.exists runs_alone part
  then 1
  else
    let is_open q =
      List.exists (fun u -> Nodes.mem q (ranges (nth u 0))) closing
    in
    let accumulator u = List.exists is_open (ranges_closed u) in
    let outside u = not (Nodes.mem r (ranges u)) in
    let read = dedup_nodes (List.concat_map src part) in
    let held =
      sum words (List.filter accumulator loops)
      + sum words (List.filter outside read)
    in
    let trip = held_at_once part words in
    let is_global u = is_element u && addrspace u = Some Dtype.Global in
    let loaded =
      if List.exists is_global part then in_flight
      else Postrange.Scheduler.unroll_max
    in
    let most = min (loaded / loads) ((registers - held) / max 1 trip) in
    max 1 (min (extent r) most)

(* The reduces [closing] of the loop [r], [k] of its trips run as one, each
   combined in its turn, and those left after the last whole [k] behind the
   loop:

   for i < n / k: acc += x (i k); ..; acc += x (i k + k - 1)

   acc += x (n / k * k); ..; acc += x (n - 1)

   Where no loop is left, no accumulator is either, but for a product: a sum
   around it would fuse with its last factor ({!Mulacc.fuses}), which the loop
   rounds first. *)
let as_one ren slots r closing k =
  let n = extent r in
  let trips first count =
    List.init count (fun i u ->
        substitute ~calls:Skip ~pass:Once (nth u 0) [ (r, O.(first + int i)) ])
  in
  let combined u into trips =
    let trip into value =
      Unrolled.reduce ~into ren (replace u ~src:[ value u ])
    in
    List.fold_left trip into trips
  in
  let loop = replace r ~src:[ int (n / k) ] in
  let looped = if k = n then [] else trips O.(loop * int k) k in
  let left =
    if k = n then trips (int 0) n else trips (int (n / k * k)) (n mod k)
  in
  let lowered u =
    let op, _ = reduce_arg u in
    let around = List.rev (List.tl (Linearizer.closed_ranges u)) in
    if k = n && around = [] && op <> Op.Mul then
      combined u (expand (const (identity_element op (dtype u))) (shape u)) left
    else
      Unrolled.accumulated ~slot:(slots ()) u (fun acc init ->
          let store_combined deps trips =
            let acc = after acc deps in
            store acc (combined u acc trips)
          in
          let deps = init :: around in
          match (looped, left) with
          | [], left -> end_ (store_combined deps left) around
          | looped, [] ->
              end_ (store_combined (deps @ [ loop ]) looped) (around @ [ loop ])
          | looped, left ->
              let looped = store_combined (deps @ [ loop ]) looped in
              end_ (store_combined [ end_ looped [ loop ] ] left) around)
  in
  List.map (fun u -> (u, lowered u)) closing

let run_together slots (ren : Renderer.t) sink =
  match (ren.output, ren.thread_registers) with
  | Instructions { pace = Some (Waits _); _ }, Some registers ->
      let threads = threads (toposort ~calls:Skip sink) in
      let in_flight = Heuristic.loads_in_flight ren threads in
      (* A loop is judged after those inside it, on what they have become. *)
      let rec from_inside judged sink =
        let loops = List.filter is_loop (toposort ~calls:Skip sink) in
        let waits u = is_loop u && not (List.memq (innermost u) judged) in
        let next (r, closing) =
          let gate u = Nodes.mem r (ranges u) in
          let inside u = toposort ~gate ~calls:Skip (nth u 0) in
          let part = dedup_nodes (List.concat_map inside closing) in
          if List.memq r judged || List.exists waits part then None
          else Some (r, closing, part)
        in
        match List.find_map next (Helpers.group_by innermost ( == ) loops) with
        | None -> sink
        | Some (r, closing, part) ->
            let k = count ~registers ~in_flight ~loops r closing part in
            let lowered = if k = 1 then [] else as_one ren slots r closing k in
            from_inside (r :: judged)
              (substitute ~calls:Skip ~pass:Fixed_point sink lowered)
      in
      from_inside [] sink
  | _ -> sink
