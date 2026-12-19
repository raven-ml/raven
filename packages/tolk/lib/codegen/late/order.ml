(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Accesses *)

(* The load or store [node] reaches [length] elements of [itemsize] bytes from
   [start], which is [base + offset], or [offset] alone. *)
type access = {
  node : t;
  start : t;
  base : t option;
  offset : Bigint.t;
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
      let length = max_numel p and itemsize = Dtype.itemsize (dtype buf) in
      { node; start; base; offset; length; itemsize }
  | _ ->
      invalid_argf "%s through %s, which is neither an index nor a run"
        (Op.name (op node))
        (Op.name (op p))

(* Whether a run from [x] ends before one from [y] starts, or the other way,
   where [y - x] is within [lo] and [hi], [x]'s run being [n] elements and [y]'s
   [m]. *)
let beside (lo, hi) n m = Bigint.(of_int n <= lo || hi <= of_int (-m))
let bounds u = Dtype.Value.(to_z (vmin u), to_z (vmax u))

(* Whether the constants of two starts of one base show the accesses apart. The
   starts lie in their storage, so their difference is a value of a signed type
   of their width, and the constants' wraps to it. *)
let side_by_side a b =
  a.itemsize = b.itemsize
  && Option.equal ( == ) a.base b.base
  &&
  let bits = Dtype.bitsize (dtype a.start) in
  let d = Bigint.(signed_extract (b.offset - a.offset) 0 bits) in
  beside (d, d) a.length b.length

(* Whether the bounds of two starts show the accesses apart in one trip of the
   loops both run in. A range that only one runs in is in its start alone, so it
   stays in the difference, at its bounds. The difference is a value of a signed
   type, so an unsigned start is first widened. *)
let apart a b =
  let beside d = beside d a.length b.length in
  let within_bounds () =
    let lo_a, hi_a = bounds a.start and lo_b, hi_b = bounds b.start in
    beside Bigint.(lo_b - hi_a, hi_b - lo_a)
  and simplified () =
    let signed u =
      if Dtype.is_unsigned (dtype u) then cast u Dtype.Int64 else u
    in
    let x = signed a.start and y = signed b.start in
    let lo, hi = bounds (simplify O.(x - y)) in
    (* A difference simplifies better one way than the other. *)
    beside (bounds (simplify O.(y - x))) || beside Bigint.(neg hi, neg lo)
  in
  a.itemsize = b.itemsize && (within_bounds () || simplified ())

(* Check *)

let refuse sink a b =
  let load, store = if is Op.Load a.node then (a, b) else (b, a) in
  let kernel = match arg sink with Kernel k -> k.name | _ -> "" in
  let storage = expr (buf_uop (nth load.node 0)) in
  let start a = Render.render ~simplify:false a.start in
  invalid_argf
    "kernel %s: the load of %s at %s, of length %d, and the store at %s, of \
     length %d, may reach one element, and neither depends on the other"
    kernel storage (start load) load.length (start store) store.length

let check sink =
  let nodes = toposort ~calls:Skip sink in
  let storage u = buf_uop (nth u 0) in
  let accessed_by o =
    let tbl = Tbl.create 16 in
    List.iter (fun u -> if is o u then Tbl.replace tbl (storage u) ()) nodes;
    tbl
  in
  let loaded = accessed_by Op.Load and stored = accessed_by Op.Store in
  (* Only storage both loaded and stored can hold such a pair. *)
  let is_checked u =
    (is Op.Load u && Tbl.mem stored (storage u))
    || (is Op.Store u && Tbl.mem loaded (storage u))
  in
  (* The checked accesses are numbered as they are met, and [before] holds those
     each node is or depends on, as a set of bits. Of two accesses, only the
     later one met can depend on the other. *)
  let before = Tbl.create 64 and met = ref 0 in
  let loads = Tbl.create 16 and stores = Tbl.create 16 in
  let found tbl u = Option.value (Tbl.find_opt tbl u) ~default:Bigint.zero in
  let before_sources u =
    List.fold_left
      (fun set s -> Bigint.logor set (found before s))
      Bigint.zero (src_without_body u)
  in
  (* [Linearizer.add_control_flow] orders a range's bound after the range of the
     loop it is in, or after the end of a sibling. The range is after what the
     loop's range is, in either case, and not after the sibling, whose place is
     that pass's choice. [enclosing] holds what each range takes so from the
     loop it is in. *)
  let enclosing = Tbl.create 16 in
  let before_range r =
    let nested bound set =
      Tbl.replace enclosing r set;
      Bigint.logor set (found before bound)
    in
    let b = nth r 0 in
    match if is Op.After b then src b else [] with
    | [ bound; loop ] when is Op.Range loop -> nested bound (found before loop)
    | [ bound; e ] when is Op.End e || is Op.Backedge e ->
        nested bound (found enclosing (nth e 1))
    | _ -> before_sources r
  in
  let check_access u set =
    let a = access u and b = storage u in
    let own, others =
      if is Op.Load u then (loads, stores) else (stores, loads)
    in
    let is_before i = Bigint.(sign (extract set i 1)) <> 0 in
    (* The cheapest first: most pairs are of two elements of one base. *)
    let settled i o = side_by_side a o || is_before i || apart a o in
    List.iter
      (fun (i, o) -> if not (settled i o) then refuse sink a o)
      (Tbl.listed others b);
    Tbl.push own b (!met, a);
    let bit = Bigint.(shift_left one !met) in
    incr met;
    Bigint.logor set bit
  in
  let visit u =
    let set = if is Op.Range u then before_range u else before_sources u in
    let set = if is_checked u then check_access u set else set in
    if Bigint.sign set <> 0 then Tbl.replace before u set
  in
  List.iter visit nodes
