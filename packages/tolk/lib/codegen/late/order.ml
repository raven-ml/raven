(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Accesses *)

(* The load or store [node] reaches [length] elements of [itemsize] bytes from
   [start], which is [base + offset], or [offset] alone, modulo the values of
   its type ({!split}). *)
type access = {
  node : t;
  start : t;
  base : t option;
  offset : Bigint.t;
  length : int;
  itemsize : int;
}

(* The terms and the constant whose sum [u] is, modulo the values of [bits]
   bits: those of a sum of as many bits or more read as another type are its
   own. *)
let rec split bits u =
  match src u with
  | [ x ]
    when is Op.Cast u
         && Dtype.is_int (dtype x)
         && Dtype.bitsize (dtype x) >= bits ->
      split bits x
  | _ -> (
      match Coalesce.split u with
      | Some terms, at when terms != u ->
          let terms, more = split bits terms in
          (terms, Bigint.(at + more))
      | sum -> sum)

let access node =
  let p = nth node 0 in
  match (op p, src p) with
  | (Op.Index | Op.Shrink), buf :: start :: _ ->
      (* An index ordered after effects is the index. *)
      let start = if is Op.After start then nth start 0 else start in
      let base, offset = split (Dtype.bitsize (dtype start)) start in
      let length = max_numel p and itemsize = Dtype.itemsize (dtype buf) in
      { node; start; base; offset; length; itemsize }
  | _ ->
      invalid_argf "%s through %s, which is neither an index nor a run"
        (Op.name (op node))
        (Op.name (op p))

let bounds u = Dtype.Value.(to_z (vmin u), to_z (vmax u))

(* The values from [lo] to [hi] that are [at] and any number of [step]s. *)
type differences = {
  lo : Bigint.t;
  hi : Bigint.t;
  at : Bigint.t;
  step : Bigint.t;
}

let between (lo, hi) = { lo; hi; at = lo; step = Bigint.one }

(* A known integer that divides every value [u] takes, through the shifts that
   the multiplications by powers of two are by now: 8 for [(x << 3) * -1]. *)
let rec factor u =
  let literal c = snd (bounds c) in
  match (op u, src u) with
  | Op.Add, [ x; y ] -> Bigint.gcd (factor x) (factor y)
  | Op.Mul, [ x; c ] when is_literal c -> Bigint.(abs (literal c) * factor x)
  | Op.Shl, [ x; c ] when is_literal c ->
      Bigint.shift_left (factor x) (Bigint.to_int (literal c))
  | _ -> Bigint.abs (const_factor u)

(* Those that [u] takes. The sum of a loop's trips by 32 and 4 is 4, 36, 68. *)
let differences u =
  let lo, hi = bounds u and base, at = Coalesce.split u in
  match base with
  | None -> between (lo, hi)
  | Some terms -> { lo; hi; at; step = factor terms }

(* Whether a run from [x] ends before one from [y] starts, or the other way, at
   each [y - x] of [d], [x]'s run being [n] elements and [y]'s [m]: the runs
   overlap at the differences from [1 - m] to [n - 1]. *)
let beside d n m =
  let open Bigint in
  let lo = max d.lo (of_int (Int.sub 1 m))
  and hi = min d.hi (of_int (Int.pred n)) in
  d.at + (ceildiv (lo - d.at) d.step * d.step) > hi

(* Whether the constants of two starts of one base show the accesses apart. The
   starts lie in their storage, so their difference is a value of a signed type
   of their width, and the constants' wraps to it. *)
let side_by_side a b =
  a.itemsize = b.itemsize
  && Option.equal ( == ) a.base b.base
  &&
  let bits =
    min (Dtype.bitsize (dtype a.start)) (Dtype.bitsize (dtype b.start))
  in
  let d = Bigint.(signed_extract (b.offset - a.offset) 0 bits) in
  beside (between (d, d)) a.length b.length

(* [y - x]. A term of both is taken from each, since a sum simplifies two terms
   of one value only where they are side by side, and what is left of [x] is
   taken away a term at a time. *)
let difference y x =
  let rec without l u =
    match l with
    | [] -> []
    | t :: ts -> if t == u then ts else t :: without ts u
  in
  let ys = split_uop y Op.Add and xs = split_uop x Op.Add in
  let left = List.fold_left without ys xs
  and taken = List.fold_left without xs ys in
  let zero = int ~dtype:(dtype y) 0 in
  List.fold_left O.( - ) (List.fold_left O.( + ) zero left) taken |> simplify

(* Whether the bounds of two starts, or the steps between them, show the
   accesses apart in one trip of the loops both run in. A range that only one
   runs in is in its start alone, so it stays in the difference, at its bounds.
   The difference is a value of a signed type, so an unsigned start is first
   widened. *)
let apart a b =
  let beside d = beside d a.length b.length in
  let within_bounds () =
    let lo_a, hi_a = bounds a.start and lo_b, hi_b = bounds b.start in
    beside (between Bigint.(lo_b - hi_a, hi_b - lo_a))
  and simplified () =
    let signed u =
      if Dtype.is_unsigned (dtype u) then cast u Dtype.Int64 else u
    in
    beside (differences (difference (signed b.start) (signed a.start)))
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
