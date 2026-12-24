(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Accesses *)

(* A load or a store that reaches [length] elements of [itemsize] bytes from
   [offset] past [base], or past 0, modulo the values of [bits] bits. *)
type access = {
  base : t option;
  offset : Bigint.t;
  bits : int;
  length : int;
  itemsize : int;
}

let access node =
  let p = nth node 0 in
  match (op p, src p) with
  | (Op.Index | Op.Shrink), buf :: start :: _ ->
      (* An index ordered after effects is the index. *)
      let start = if is Op.After start then nth start 0 else start in
      let base, offset = Coalesce.split start in
      let bits = Dtype.bitsize (dtype start) in
      let length = max_numel p and itemsize = Dtype.itemsize (dtype buf) in
      { base; offset; bits; length; itemsize }
  | _ ->
      invalid_argf "%s through %s, which is neither an index nor a run"
        (Op.name (op node))
        (Op.name (op p))

(* Whether two accesses lie at constants from one base that show them apart.
   They start in their storage, so that their distance is a value of a signed
   type of their width, and the constants' wraps to it. *)
let apart a b =
  a.itemsize = b.itemsize && a.bits = b.bits
  && Option.equal ( == ) a.base b.base
  &&
  let d = Bigint.(signed_extract (b.offset - a.offset) 0 a.bits) in
  Bigint.(d >= of_int a.length || d <= of_int (-b.length))

(* Pairs *)

(* The loads and stores of [nodes] that may reach one element and neither of
   which depends on the other, each as the load and the store. *)
let unordered nodes =
  let nodes = to_array nodes in
  let count = Array.length nodes in
  let is_load i = is Op.Load nodes.(i) in
  let storage u = buf_uop (nth u 0) in
  let places = Tbl.create 64 in
  let loads = Tbl.create 16 and stores = Tbl.create 16 in
  let visit i u =
    Tbl.replace places u i;
    if is Op.Load u then Tbl.push loads (storage u) i
    else if is Op.Store u then Tbl.push stores (storage u) i
  in
  Array.iteri visit nodes;
  let place = Tbl.find places in
  let srcs =
    Helpers.init_array count ~fill:[] (fun i ->
        List.map place (src_without_body nodes.(i)))
  in
  let accesses = Array.make count None in
  let access_at i =
    match accesses.(i) with
    | Some a -> a
    | None ->
        let a = access nodes.(i) in
        accesses.(i) <- Some a;
        a
  in
  let apart i j = apart (access_at i) (access_at j) in
  (* The stores of what the load at [i] reads, or the loads of what the store
     there writes, the last first. *)
  let others i =
    Tbl.listed (if is_load i then stores else loads) (storage nodes.(i))
  in
  let is_asked i =
    (is_load i || is Op.Store nodes.(i))
    && match others i with [] -> false | last :: _ -> last > i
  in
  (* Which of the accesses [asked] each node is or depends on, a bit each. *)
  let before = Array.make count 0 in
  (* The pairs of the accesses [asked], in their order, with those after them,
     which depend on them only through the nodes between. *)
  let pairs_of asked =
    let first = List.hd asked in
    let last =
      List.fold_left (fun l i -> Int.max l (List.hd (others i))) first asked
    in
    Array.fill before first (last - first + 1) 0;
    List.iteri (fun bit i -> before.(i) <- 1 lsl bit) asked;
    for i = first to last do
      let add set s = if s < first then set else set lor before.(s) in
      before.(i) <- List.fold_left add before.(i) srcs.(i)
    done;
    let pairs bit i =
      let is_pair j = before.(j) land (1 lsl bit) = 0 && not (apart i j) in
      List.take_while (fun j -> j > i) (others i)
      |> List.filter is_pair
      |> List.map (fun j -> (i, j))
    in
    List.concat (List.mapi pairs asked)
  in
  (* A walk for as many accesses as an int has bits. Accesses that follow each
     other mostly end near each other, so that most walks are short. *)
  let rec ask = function
    | [] -> []
    | asked ->
        let pairs = pairs_of (List.take Sys.int_size asked) in
        List.rev_append pairs (ask (List.drop Sys.int_size asked))
  in
  let node (i, j) =
    if is_load i then (nodes.(i), nodes.(j)) else (nodes.(j), nodes.(i))
  in
  (* Any order of the pairs is right. This one, the pairs of the last access
     first, only keeps the listings of kernels as they are. *)
  let last_first (i, j) (i', j') =
    match Int.compare j' j with 0 -> Int.compare i i' | c -> c
  in
  List.init count Fun.id |> List.filter is_asked |> ask |> List.sort last_first
  |> List.map node

(* Loops *)

(* The ends of the loops of [nodes] that a node runs in: those of its own ranges
   and those around them, since what ends a loop can depend on a range that a
   node in the loop does not. *)
let loops_around nodes =
  let is_end u = is Op.End u || is Op.Backedge u in
  let ends = List.filter is_end nodes in
  let memo = Tbl.create 16 in
  let rec around u =
    match Tbl.find_opt memo u with
    | Some loops -> loops
    | None ->
        let ranges = ranges u in
        let holds e = Nodes.mem (nth e 1) ranges && reaches ~calls:Skip e u in
        let own = List.filter holds ends in
        let loops = dedup_nodes (own @ List.concat_map around own) in
        Tbl.replace memo u loops;
        loops
  in
  around

(* Whether a loop [around] the node [u] starts after [x], so that [u] does. *)
let starts_after around u x =
  List.exists (fun e -> reaches ~calls:Skip (nth e 1) x) (around u)

(* Of the loops [around] the node [u] in which [other] does not run, the
   outermost. *)
let outermost around u other =
  let shared = List.map (fun e -> nth e 1) (around other) in
  let is_own e = not (List.memq (nth e 1) shared) in
  let own = List.filter is_own (around u) in
  List.filter (fun e -> not (List.exists is_own (around e))) own

(* Lost orders *)

let is_own u = is Op.Buffer u || is Op.Alloc u

let check sink =
  let nodes = toposort ~calls:Skip sink in
  if List.exists is_own nodes then begin
    let writers = Uniform.writers nodes and around = loops_around nodes in
    let check_load load b =
      let writes = Tbl.listed writers b in
      (* The loops around a load take longer to find: few loads need them. *)
      let follows =
        List.exists (reaches ~calls:Skip load) writes
        || List.exists (starts_after around load) writes
      in
      if not follows then
        Ops.refuse sink
          "a load of its own %d %s in %s follows no write of them: either the \
           kernel never writes them, or a pass lost the write"
          (max_numel b)
          (repr_dtype (dtype b))
          (match addrspace b with
          | Some Dtype.Reg -> "registers"
          | Some Dtype.Local -> "shared memory"
          | _ -> "memory")
    in
    let visit u =
      if is Op.Load u then
        List.iter (check_load u)
          (List.filter is_own (Uniform.storages (nth u 0)))
    in
    List.iter visit nodes
  end

(* Barriers *)

type barrier = {
  node : t;
  before : Nodes.t;  (** What the barrier depends on. *)
  after : t -> bool;  (** Whether a node depends on the barrier. *)
}

(* The barriers of [nodes], in their order. *)
let barriers around nodes =
  let barrier node =
    let later = Tbl.create 64 in
    let visit u =
      if u == node || List.exists (Tbl.mem later) (src_without_body u) then
        Tbl.replace later u ()
    in
    List.iter visit nodes;
    let starts_after e = Tbl.mem later (nth e 1) in
    let after u = Tbl.mem later u || List.exists starts_after (around u) in
    { node; before = backward_slice ~calls:Skip node; after }
  in
  List.map barrier (List.filter (is Op.Barrier) nodes)

(* The loads of shared memory in [nodes] with no barrier between them and a
   store of what they read, each with one that can be: the last that the store
   depends on and the load doesn't. The store may be another thread's, of any
   element, so that places apart for one thread tell nothing. *)
let crossed around nodes =
  let is_shared u = addrspace (nth u 0) = Some Dtype.Local in
  let storage u = buf_uop (nth u 0) in
  let barriers = barriers around nodes in
  (* For each storage, the barriers before a store of it, once each. *)
  let sets = Tbl.create 16 in
  let add_store u =
    if is Op.Store u && is_shared u then begin
      let set = List.filter (fun b -> b.after u) barriers in
      let known = Tbl.listed sets (storage u) in
      if not (List.exists (List.equal ( == ) set) known) then
        Tbl.push sets (storage u) set
    end
  in
  if not (List.is_empty barriers) then List.iter add_store nodes;
  let pairs load =
    let pair set =
      let between = List.filter (fun b -> not (b.after load)) set in
      if List.exists (fun b -> Nodes.mem load b.before) between then None
      else
        match List.rev between with
        | [] -> None
        | last :: _ -> Some (load, last.node)
    in
    List.filter_map pair (Tbl.listed sets (storage load))
  in
  let loads = List.filter (fun u -> is Op.Load u && is_shared u) nodes in
  List.concat_map pairs loads

(* Order *)

let loads_first sink =
  let nodes = toposort ~calls:Skip sink in
  let around = loops_around nodes in
  let is_free (load, later) =
    not (starts_after around load later || starts_after around later load)
  in
  match List.filter is_free (unordered nodes @ crossed around nodes) with
  | [] -> sink
  | pairs ->
      (* What waits, a store, a barrier or the range of a loop, with what it
         waits for. *)
      let waits = Tbl.create 16 in
      let order (load, waiter) =
        let first =
          match outermost around load waiter with [] -> [ load ] | es -> es
        and later =
          match outermost around waiter load with
          | [] -> [ waiter ]
          | es -> List.map (fun e -> nth e 1) es
        in
        List.iter (fun u -> List.iter (Tbl.push waits u) first) later
      in
      List.iter order pairs;
      let ordered u =
        let deps = dedup_nodes (List.rev (Tbl.listed waits u)) in
        let after_deps x = after x deps in
        let u' =
          match op u with
          | Op.Store -> with_first u (at_storage after_deps (nth u 0))
          (* One more source tells it from a barrier of [deps] too. *)
          | Op.Barrier -> replace u ~src:(src u @ [ after_deps (v Op.Noop) ])
          | _ -> with_first u (after_deps (nth u 0))
        in
        (u, u')
      in
      let later = List.filter (Tbl.mem waits) nodes in
      substitute ~calls:Skip ~pass:Fixed_point sink (List.map ordered later)
