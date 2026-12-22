(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Accesses *)

(* The load or store [node] reaches [length] elements of [itemsize] bytes from
   [offset] past [base], or past 0, modulo the values of [bits] bits. *)
type access = {
  node : t;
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
      { node; base; offset; bits; length; itemsize }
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
  let storage u = buf_uop (nth u 0) in
  let accessed_by o =
    let tbl = Tbl.create 16 in
    List.iter (fun u -> if is o u then Tbl.replace tbl (storage u) ()) nodes;
    tbl
  in
  let loaded = accessed_by Op.Load and stored = accessed_by Op.Store in
  (* Only storage both loaded and stored can hold such a pair. *)
  let is_paired u =
    (is Op.Load u && Tbl.mem stored (storage u))
    || (is Op.Store u && Tbl.mem loaded (storage u))
  in
  (* Those accesses are numbered as they are met, and [before] holds those each
     node is or depends on, as a set of bits. Of two accesses, only the later
     one met can depend on the other. *)
  let before = Tbl.create 64 and met = ref 0 and pairs = ref [] in
  let loads = Tbl.create 16 and stores = Tbl.create 16 in
  let found u = Option.value (Tbl.find_opt before u) ~default:Bigint.zero in
  let add_access u set =
    let a = access u and b = storage u in
    let is_load = is Op.Load u in
    let own, others = if is_load then (loads, stores) else (stores, loads) in
    let is_before i = Bigint.(sign (extract set i 1)) <> 0 in
    let pair (i, o) =
      if not (apart a o || is_before i) then
        pairs := (if is_load then (u, o.node) else (o.node, u)) :: !pairs
    in
    List.iter pair (Tbl.listed others b);
    Tbl.push own b (!met, a);
    let bit = Bigint.(shift_left one !met) in
    incr met;
    Bigint.logor set bit
  in
  let visit u =
    let add set s = Bigint.logor set (found s) in
    let set = List.fold_left add Bigint.zero (src_without_body u) in
    let set = if is_paired u then add_access u set else set in
    if Bigint.sign set <> 0 then Tbl.replace before u set
  in
  List.iter visit nodes;
  !pairs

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

(* Order *)

(* The address [at] known only after [deps]. *)
let rec pin deps at =
  match op at with
  | Op.Index | Op.Shrink -> with_first at (after (nth at 0) deps)
  | _ -> with_first at (pin deps (nth at 0))

let loads_first sink =
  let nodes = toposort ~calls:Skip sink in
  let around = loops_around nodes in
  let is_free (load, store) =
    not (starts_after around load store || starts_after around store load)
  in
  match List.filter is_free (unordered nodes) with
  | [] -> sink
  | pairs ->
      (* What waits, a store or the range of a loop, with what it waits for. *)
      let waits = Tbl.create 16 in
      let order (load, store) =
        let first =
          match outermost around load store with [] -> [ load ] | es -> es
        and later =
          match outermost around store load with
          | [] -> [ store ]
          | es -> List.map (fun e -> nth e 1) es
        in
        List.iter (fun u -> List.iter (Tbl.push waits u) first) later
      in
      List.iter order pairs;
      let ordered u =
        let deps = dedup_nodes (List.rev (Tbl.listed waits u)) in
        let x = nth u 0 in
        (u, with_first u (if is Op.Store u then pin deps x else after x deps))
      in
      let later = List.filter (Tbl.mem waits) nodes in
      substitute ~calls:Skip ~pass:Fixed_point sink (List.map ordered later)
