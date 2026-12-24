(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Why a value may differ between a workgroup's threads. [Lanes rs] varies only
   with the thread indices and vector lanes [rs], which a reduction over them
   removes: a maximum over a workgroup's threads is the same in each. [Any]
   varies for another reason, which nothing removes. *)
type cause = Lanes of t list | Any

let uniform = Lanes []
let is_uniform = function Lanes [] -> true | Lanes _ | Any -> false

let join c0 c1 =
  match (c0, c1) with
  | Any, _ | _, Any -> Any
  | Lanes [], c | c, Lanes [] -> c
  | Lanes r0, Lanes r1 ->
      Lanes (r0 @ List.filter (fun r -> not (List.memq r r0)) r1)

let serial r = is Op.Range r && Axis_type.is_serial (axis_type r)
let unbounded r = Dtype.equal (dtype r) Dtype.Void

(* [r] is a serial loop whose trips may differ between threads: [cause] finds
   its index varying. *)
let trips_vary cause r = serial r && not (is_uniform (cause r))

let rec storages at =
  match op at with
  | Op.Where -> storages (nth at 1) @ storages (nth at 2)
  | Op.Index | Op.Shrink | Op.Bitcast | Op.After -> storages (nth at 0)
  | _ ->
      let b = buf_uop at in
      if Op.Set.mem (op b) Op.Set.defines then [ b ] else []

let space b = match arg b with Param p -> Some p.addrspace | _ -> None

let writers nodes =
  let tbl = Tbl.create 16 in
  let add w at = List.iter (fun b -> Tbl.push tbl b w) (storages at) in
  let memory a =
    List.mem (addrspace a)
      Dtype.[ Some Global; Some Local; Some Private; Some Reg ]
  in
  List.iter
    (fun u ->
      match op u with
      | Op.Store -> add u (nth u 0)
      | Op.Call -> List.iter (add u) (List.filter memory (src_without_body u))
      | _ -> ())
    nodes;
  tbl

(* What each barrier that [u] is ordered after waits for. *)
let waited_for u =
  List.filter_map
    (fun b ->
      if is Op.Barrier b then Some (backward_slice_with_self ~calls:Skip b)
      else None)
    (Nodes.to_list (backward_slice ~calls:Skip u))

(* The serial loops of [nodes] that may repeat, by the end that closes them,
   with what the barriers of a trip wait for. *)
let trips nodes =
  let repeats r = serial r && Dtype.Value.(vmax r > of_int 0) in
  let trip e = (List.filter repeats (ended_ranges e), lazy (waited_for e)) in
  let is_end u = is Op.End u || is Op.Backedge u in
  List.map trip (List.filter is_end nodes)

(* Every thread reads the same shared memory at [load] when a barrier parts it
   from each of [writes]: after the write, and, in a loop around both, before
   the next trip writes again. *)
let ordered_by_barriers ~trips writes load =
  let orders u = List.exists (Nodes.mem u) in
  let runs_in r u = Nodes.mem r (ranges u) in
  let writes_again r = runs_in r load && List.exists (runs_in r) writes in
  let before = waited_for (nth load 0) in
  let is_read_in_time (loops, waited) =
    (not (List.exists writes_again loops)) || orders load (Lazy.force waited)
  in
  List.for_all (fun w -> orders w before) writes
  && List.for_all is_read_in_time trips

(* The cause of each value of a kernel whose writes are [writes] and whose loops
   are [trips], given the register buffers and the unbounded loops already found
   varying, [marked]. *)
let causes ~launched ~writes ~trips ~marked =
  let memo = Tbl.create 256 in
  let rec cause u =
    match Tbl.find_opt memo u with
    | Some c -> c
    | None ->
        let c = compute u in
        Tbl.replace memo u c;
        c
  and sources u = List.fold_left (fun c s -> join c (cause s)) uniform (src u)
  and compute u =
    match (op u, arg u) with
    | (Op.Const | Op.Binary | Op.Buffer | Op.Alloc), _ -> uniform
    | (Op.Param | Op.Refparam), _ ->
        (* a body's parameters and variables are what each thread's call passes
           it *)
        if launched then uniform else Any
    | Op.Special, String name ->
        if String.starts_with ~prefix:"gidx" name then uniform else Any
    | Op.Range, _ -> range u
    | Op.After, _ -> cause (nth u 0)
    | Op.Load, _ -> join (sources u) (memory u)
    | Op.Reduce, _ -> reduce u
    | (Op.Wmma | Op.Call), _ -> Any
    | _ -> sources u
  and range r =
    match axis_type r with
    | Global -> uniform
    | Local | Warp | Upcast -> Lanes [ r ]
    | Placeholder -> Any
    | (Weak | Loop) when unbounded r ->
        if Tbl.mem marked r then Any else uniform
    | Weak | Loop -> if is_uniform (cause (nth r 0)) then uniform else Any
  (* A reduction removes the thread indices and lanes it reduces over; over a
     loop whose trips vary, its result varies with them. *)
  and reduce u =
    let closed = ended_ranges u in
    if List.exists (trips_vary cause) closed then Any
    else
      match cause (nth u 0) with
      | Any -> Any
      | Lanes rs -> Lanes (List.filter (fun r -> not (List.memq r closed)) rs)
  and memory load =
    match storages (nth load 0) with
    | [] | _ :: _ :: _ -> Any
    | [ b ] -> (
        let ws = Tbl.listed writes b in
        match (op b, space b, arg b) with
        | Op.Binary, _, _ -> uniform
        | _, Some Global, Param p ->
            if p.volatile || ws <> [] then Any else uniform
        | _, Some Local, _ ->
            if ordered_by_barriers ~trips ws load then uniform else Any
        | _, Some Reg, _ -> if Tbl.mem marked b then Any else uniform
        | _ -> Any)
  in
  cause

(* A register buffer varies when one of its writes leaves it varying: a call, or
   a store of a varying value, index or gate, or in a loop whose trips vary. *)
let leaves_varying cause w =
  (not (is Op.Store w))
  || (not (is_uniform (cause w)))
  || Nodes.fold (fun r v -> v || trips_vary cause r) (ranges w) false

let launched sink = match arg sink with Kernel k -> k.kernel | _ -> false

let one_thread sink =
  let is_apart u =
    match (op u, arg u) with
    | Op.Special, String name -> not (String.starts_with ~prefix:"gidx" name)
    | Op.Range, _ -> (
        match axis_type u with
        | Local | Warp | Upcast | Placeholder -> true
        | Global | Weak | Loop -> false)
    | Op.Wmma, _ -> true
    | _ -> false
  in
  launched sink && not (List.exists is_apart (toposort ~calls:Enter sink))

let varying sink =
  let launched = launched sink in
  let nodes = toposort ~calls:Skip sink in
  let writes = writers nodes and trips = trips nodes in
  let registers =
    Tbl.fold
      (fun b ws acc -> if space b = Some Dtype.Reg then (b, ws) :: acc else acc)
      writes []
  in
  let backedges = List.filter (is Op.Backedge) nodes in
  (* The least fixpoint: marks only grow, from none, until a round adds none, as
     a mark makes no value uniform. *)
  let rec solve marked =
    let cause = causes ~launched ~writes ~trips ~marked in
    let next = Tbl.create 8 in
    List.iter
      (fun e ->
        if not (is_uniform (cause (nth e 2))) then Tbl.replace next (nth e 1) ())
      backedges;
    List.iter
      (fun (b, ws) ->
        if List.exists (leaves_varying cause) ws then Tbl.replace next b ())
      registers;
    if Tbl.length next = Tbl.length marked then cause else solve next
  in
  let cause = solve (Tbl.create 8) in
  fun u -> not (is_uniform (cause u))

(* Check *)

let synchronises u = is Op.Barrier u || is Op.Wmma u

let what u =
  match op u with
  | Op.Barrier -> Some "a barrier"
  | Op.Wmma -> Some "a matrix multiply-accumulate"
  | Op.Call when List.exists synchronises (toposort ~calls:Enter (body u)) ->
      Some "a call holding a barrier or a matrix multiply-accumulate"
  | _ -> None

let is_collective u = Option.is_some (what u)
let constant_bound r = (not (unbounded r)) && is Op.Const (nth r 0)

let check sink =
  let name =
    match arg sink with Kernel k -> "kernel " ^ k.name | _ -> "a called body"
  in
  (* computed only for a synchronising operation in a loop whose bound is not a
     constant, which most kernels lack *)
  let varying = lazy (varying sink) in
  let check_loop w r =
    if serial r && (not (constant_bound r)) && Lazy.force varying r then
      invalid_arg
        (Printf.sprintf
           "%s: %s runs in loop %s, whose trips may differ between the threads \
            of a workgroup"
           name w (range_str r))
  in
  (* a kernel that reaches none of these operations needs no walk *)
  if op_in_backward_slice_with_self ~calls:Skip sink Op.[ Barrier; Wmma; Call ]
  then
    List.iter
      (fun u ->
        Option.iter
          (fun w -> Nodes.fold (fun r () -> check_loop w r) (ranges u) ())
          (what u))
      (toposort ~calls:Skip sink)
