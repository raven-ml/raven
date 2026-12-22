(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
module V = Dtype.Value

let pm = Pattern_matcher.v
let zero = V.of_int 0
let one = V.of_int 1

(* Conditions *)

(* [parse_valid v] is [Some (e, `Le c)] if the clause [v] states [e <= c] of an
   integer [e], and [Some (e, `Ge c)] if it states [e >= c].

   [a < b] states [a <= vmax b - 1], or [b >= a + 1] for a constant [a]. Its
   negation [not (a < b)] states [a >= vmin b], or [b <= a]. *)
let parse_valid v =
  let neg = op v = Op.Cmpeq && is_const (nth v 1) && equals (nth v 1) zero in
  let lt = if neg then nth v 0 else v in
  if op lt <> Op.Cmplt || not (Dtype.is_int (dtype (nth lt 0))) then None
  else
    let a = nth lt 0 and b = nth lt 1 in
    if not (is_const a) then
      if neg then Some (a, `Ge (V.to_z (vmin b)))
      else Some (a, `Le (Bigint.pred (V.to_z (vmax b))))
    else
      match value a with
      | #Dtype.value as c ->
          let c = V.to_z c in
          Some (b, if neg then `Le c else `Ge (Bigint.succ c))
      | `Invalid -> None

(* The bound on the integer [e], and on each that [e] is a cast of the value
   of. *)
let rec below_casts ((e, side) as bound) =
  let c = match side with `Le c | `Ge c -> c in
  match src e with
  | [ x ]
    when op e = Op.Cast
         && Dtype.is_int (dtype x)
         && (not (overflows x (dtype e)))
         && exact (dtype x) [ `Int c ] ->
      bound :: below_casts (x, side)
  | _ -> [ bound ]

(* What the clause [v] states of integers: its {!parse_valid}, and where it
   bounds the bits of a signed integer as an unsigned one's by [c], a signed
   one's value too, that the integer lies from 0 to [c]. *)
let stated v =
  match parse_valid v with
  | None -> []
  | Some ((e, `Le c) as bound) when op e = Op.Bitcast ->
      let x = nth e 0 in
      let signed =
        Dtype.is_int (dtype x) && not (Dtype.is_unsigned (dtype x))
      in
      if signed && Dtype.is_unsigned (dtype e) && exact (dtype x) [ `Int c ]
      then (bound :: below_casts (x, `Ge Bigint.zero)) @ below_casts (x, `Le c)
      else [ bound ]
  | Some bound -> below_casts bound

(* Each expression the clauses of [valid] bound, in order of first appearance,
   with the least and greatest values they state, the last clause of each side
   holding. *)
let clause_bounds valid =
  let add bounds (e, side) =
    let set (lo, hi) =
      match side with `Le c -> (lo, Some c) | `Ge c -> (Some c, hi)
    in
    match List.assq_opt e bounds with
    | None -> bounds @ [ (e, set (None, None)) ]
    | Some _ -> List.map (fun (k, b) -> (k, if k == e then set b else b)) bounds
  in
  List.fold_left add [] (List.concat_map stated (split_uop valid Op.And))

let fake i e lo hi = variable ~dtype:(dtype e) ("fake" ^ string_of_int i) lo hi

(* [s], an expression over the variables of [subs], simplified, each variable
   put back, and simplified again. *)
let simplified_back s subs =
  let back = List.map (fun (e, x) -> (x, e)) subs in
  simplify (substitute ~calls:Skip ~pass:Fixed_point (simplify s) back)

(* Whether the clause [e >= lo] states that a term of [e] is at least 1: [lo] is
   1 and [e] is a sum, which does not wrap, of irreducible terms other than
   constants. At int8, -128 + -127 is 1 with no term at least 1. *)
let term_at_least_1 e lo =
  let terms = split_uop e Op.Add in
  let irreducible t =
    Op.Set.mem (op t) Op.Set.irreducible && op t <> Op.Const
  in
  let sum f = List.fold_left (fun s t -> V.(s + f t)) zero terms in
  op e = Op.Add
  && V.(lo = one)
  && List.for_all irreducible terms
  && exact (dtype e) [ sum vmin; sum vmax ]

(* [u] simplified knowing that some term of the sum [e] is at least 1: each term
   in turn is assumed so, and the result kept where every assumption gives it.
   Of a stack of two lanes, each lane they agree on is kept. *)
let given_term_at_least_1 u i e =
  let candidates =
    List.map (fun t -> (t, fake i t one (vmax t))) (split_uop e Op.Add)
  in
  let slice = backward_slice_with_self ~calls:Skip u in
  if not (List.for_all (fun (t, _) -> Nodes.mem t slice) candidates) then u
  else
    let given c = simplified_back (assuming u [ c ]) [ c ] in
    match List.map given candidates with
    | n :: news when List.for_all (( == ) n) news -> n
    | n :: _ as news
      when op u = Op.Stack && List.compare_length_with (src u) 2 = 0 ->
        let same k = List.for_all (fun w -> nth w k == nth n k) news in
        let u = if same 0 then replace u ~src:[ nth n 0; nth u 1 ] else u in
        if same 1 then replace u ~src:[ nth u 0; nth n 1 ] else u
    | _ -> u

let uop_given_valid ?(try_simplex = true) valid u =
  let or_bound f e = function Some c -> `Int c | None -> f e in
  let exprs =
    List.mapi
      (fun i (e, (lo, hi)) -> (i, e, or_bound vmin e lo, or_bound vmax e hi))
      (clause_bounds valid)
  in
  let simplex u (i, e, lo, _) =
    if try_simplex && term_at_least_1 e lo then given_term_at_least_1 u i e
    else u
  in
  let u = List.fold_left simplex u exprs in
  (* every clause at once, each expression whole *)
  let subs = List.map (fun (i, e, lo, hi) -> (e, fake i e lo hi)) exprs in
  let s = assuming u subs in
  if s == u then u else simplified_back s subs

(* A clause on an expression others depend on comes first, then one of tighter
   bound, so that a weaker clause does not hide what a stronger one shows. *)
let valid_priority v valids =
  match parse_valid v with
  | None -> (0, Bigint.zero)
  | Some (e, side) -> (
      let depends o = e == o || Nodes.mem e (backward_slice ~calls:Skip o) in
      ( -List.length (List.filter depends valids),
        match side with `Le c -> c | `Ge c -> Bigint.neg c ))

(* [valids] by priority, those of one priority as they stand. *)
let by_priority valids =
  let keyed = List.map (fun v -> (valid_priority v valids, v)) valids in
  let order ((d0, c0), _) ((d1, c1), _) =
    match Int.compare d0 d1 with 0 -> Bigint.compare c0 c1 | c -> c
  in
  List.map snd (List.stable_sort order keyed)

(* A load runs where the gates around it fail too, so its own gate must survive
   what they assume: only index arithmetic that reads no memory takes an
   assumption. One element's load is addressed by an index, and a load of
   several, which memory coalescing makes, by a shrink of its buffer, with no
   index. *)
let reads_memory u =
  op_in_backward_slice_with_self ~calls:Skip u [ Op.Index; Op.Load ]

let simplify_valid valid =
  if reads_memory valid then None
  else
    let valids = by_priority (split_uop valid Op.And) in
    let given ret clause =
      let clause =
        match ret with
        | [] -> clause
        | _ -> uop_given_valid (conj (List.rev ret)) clause
      in
      clause :: ret
    in
    let ret = List.rev (List.fold_left given [] (dedup_nodes valids)) in
    if List.equal ( == ) ret valids then None else Some (conj ret)

(* The complete symbolic *)

(* A float factor moved out of a sum changes its rounding, and out of a maximum
   its NaN and signed zeros. The maximum of x * m is the maximum of x times m
   only where x * m grows with x, which an unsigned product that wraps does not:
   over r < 4, the uint8 maximum of r * 255 is 255, where 3 * 255 wraps to 253.
   So a factor leaves no unsigned maximum, and a signed one only where no
   product wraps, its own included. A maximum over a range that may be empty is
   its identity where the range is empty, which the factor would scale: it keeps
   the identity there. *)
let reduce_mul_chain r =
  match arg r with
  | Reduce { op = Op.Max; _ } when Dtype.is_unsigned (dtype r) -> None
  | Reduce { op = (Op.Add | Op.Max) as rop; _ }
    when not (Dtype.is_float (dtype r)) -> (
      let ranges = List.tl (src r) in
      let outside m =
        let parents = backward_slice ~calls:Skip m in
        (not (List.memq m ranges))
        && List.for_all (fun rg -> not (Nodes.mem rg parents)) ranges
        && (rop <> Op.Max || V.(vmin m >= zero))
      in
      let prod = List.fold_left mul (int 1) in
      let body = function [] -> const_v (nth r 0) one | ms -> prod ms in
      let wraps factor body =
        let products b = V.[ vmin factor * b; vmax factor * b ] in
        V.(vmin factor < zero)
        || not (exact (dtype r) (products (vmin body) @ products (vmax body)))
      in
      match List.partition outside (split_uop (nth r 0) Op.Mul) with
      | [], _ -> None
      | out, inside when rop = Op.Max && wraps (prod out) (body inside) -> None
      | out, inside -> (
          let moved = mul (replace r ~src:(body inside :: ranges)) (prod out) in
          let runs rg = O.(int 0 < nth rg 0) in
          match List.filter (fun rg -> V.(vmin (nth rg 0) <= zero)) ranges with
          | _ :: _ as empty when rop = Op.Max ->
              let identity = const_like r (identity_element rop (dtype r)) in
              Some (where (conj (List.map runs empty)) moved identity)
          | _ -> Some moved))
  | _ -> None

let drop_and_clauses cond x i =
  let xs = Ops.ranges x in
  let keeps c =
    let cs = Nodes.to_list (Ops.ranges c) in
    cs = [] || List.exists (fun r -> Nodes.mem r xs) cs
  in
  match List.partition keeps (split_uop cond Op.And) with
  | _, [] -> None
  | keep, _ -> Some (where (uprod (bool true) keep) x i)

let pm_drop_and_clauses =
  pm (fun () ->
      [
        rule invalid_gate (fun m -> drop_and_clauses (m "cond") (m "x") (m "i"));
      ])

(* The load a selection's value reads through casts and maxima with a positive
   zero, each of which keeps the +0. a gated load reads where its gate fails. *)
let rec loaded x =
  match op x with
  | Op.Cast -> loaded (nth x 0)
  | Op.Max when nth x 0 == const_like (nth x 0) (`Int Bigint.zero) ->
      loaded (nth x 1)
  | _ -> x

(* [None] when no clause moves; the rule's contract is
   {!pm_move_where_on_load}'s. *)
let where_on_load cond x zero =
  let ld = loaded x in
  match (op ld, src ld) with
  | Op.Index, [ buf; idx ] when Dtype.is_pos_zero (dtype x) (value zero) ->
      let load_valid = get_valid idx in
      let in_load = split_uop load_valid Op.And in
      let idx_slice = backward_slice_with_self ~calls:Skip idx in
      let idx_ranges = Ops.ranges idx in
      let can_move c =
        let own u = op u <> Op.Index || Nodes.mem u idx_slice in
        (not (is_const c))
        && List.for_all
             (fun r -> Nodes.mem r idx_ranges)
             (Nodes.to_list (Ops.ranges c))
        && List.for_all own
             (Nodes.to_list (backward_slice_with_self ~calls:Skip c))
      in
      let clauses = split_uop cond Op.And in
      let fresh = List.filter (fun c -> not (List.memq c in_load)) clauses in
      let moved, keep = List.partition can_move fresh in
      if List.compare_lengths keep clauses = 0 then None
      else
        (* The clauses in one order, whichever the selection states them in: two
           loads of one index under one gate are one load. *)
        let always, gates = List.partition is_const (in_load @ moved) in
        let gates = always @ by_priority (List.sort compare_structure gates) in
        let gate = uprod (List.hd gates) (List.tl gates) in
        let gated = index buf [ valid (get_idx idx) gate ] in
        let x = substitute ~calls:Skip ~pass:Fixed_point x [ (ld, gated) ] in
        Some (where (uprod (bool true) keep) x zero)
  | _ -> None

let pm_move_where_on_load =
  let zero = Upat.cvar ~arg:(`Int Bigint.zero) "zero" in
  pm (fun () ->
      [
        rule
          Upat.(where (var "cond") (var "x") zero)
          (fun m -> where_on_load (m "cond") (m "x") (m "zero"));
        rule
          Upat.(where (var "cond") zero (var "x"))
          (fun m -> where_on_load (logical_not (m "cond")) (m "x") (m "zero"));
      ])

let gated_given_valid cond x i =
  if (not (Dtype.equal (dtype x) Dtype.Weak_int)) || reads_memory x then None
  else Some (where cond (uop_given_valid ~try_simplex:false cond x) i)

let pm_simplify_valid =
  pm (fun () ->
      [
        rule (Upat.op Op.And ~dtype:[ Dtype.Bool ] ~name:"valid") (fun m ->
            simplify_valid (m "valid"));
        rule invalid_gate (fun m ->
            gated_given_valid (m "cond") (m "x") (m "i"));
      ])

(* The effects that [u] is or waits for, the last of each chain. *)
let effects u =
  let silent = Op.Set.of_list [ Op.Range; Op.Noop; Op.Stack; Op.After ] in
  let seen = Tbl.create 16 and found = ref [] in
  let rec visit u =
    if not (Tbl.mem seen u) then begin
      Tbl.replace seen u ();
      let is_effect =
        Dtype.equal (dtype u) Dtype.Void && not (Op.Set.mem (op u) silent)
      in
      if is_effect then found := u :: !found
      else List.iter visit (src_without_body u)
    end
  in
  visit u;
  List.rev !found

(* Whether [u] does nothing: a no-op, or the group of no effects. *)
let is_nothing u =
  match (op u, src u) with Op.Noop, _ | Op.Stack, [] -> true | _ -> false

(* What runs before a store that writes nothing, or else [y]. A group that has
   an effect is no such store and stays whole, with all it waits for. *)
let before_idle y =
  let idle = is_nothing y || (op y = Op.After && is_nothing (nth y 0)) in
  if not idle then [ y ]
  else
    match effects y with
    | [] -> []
    | _ when is_group y -> [ y ]
    | es -> [ group es ]

let pm_idle_stores =
  let x = Upat.v ~op:(Op.Set.of_list [ Op.Sink; Op.End; Op.After ]) ~name:"x" in
  pm (fun () ->
      [
        rule (x ()) (fun m ->
            let x = m "x" in
            let following srcs =
              if List.equal ( == ) srcs (src x) then None
              else Some (replace x ~src:srcs)
            in
            match (op x, src x) with
            | Op.After, y :: deps -> (
                match List.concat_map before_idle deps with
                | [] -> Some y
                | deps -> following (y :: deps))
            | Op.End, e :: counters -> (
                match before_idle e with
                | [] -> Some (v Op.Noop)
                | es -> following (es @ counters))
            | _, srcs -> following (List.concat_map before_idle srcs));
      ])

(* A sink takes the sources of these sources in their place. *)
let sink_like = Op.Set.of_list [ Op.Noop; Op.Stack; Op.Sink; Op.After ]

let splice root =
  let spliced x = Op.Set.mem (op x) sink_like in
  if not (List.exists spliced (src root)) then None
  else
    let srcs =
      List.concat_map (fun x -> if spliced x then src x else [ x ]) (src root)
    in
    Some (v (op root) ~src:srcs ~arg:(arg root))

let pm_clean_up_group_sink =
  pm (fun () ->
      [ rule (Upat.op Op.Sink ~name:"root") (fun m -> splice (m "root")) ])

let sym =
  let indexed = Upat.op Op.Index ~name:"index" in
  let gated_store idx cond x =
    store (index (nth idx 0) [ valid (nth idx 1) cond ]) x
  in
  Pattern_matcher.concat
    [
      symbolic;
      pm_simplify_valid;
      pm (fun () ->
          [
            (* powers *)
            rule (Upat.op Op.Pow ~name:"p") (fun m ->
                let p = m "p" in
                if Dtype.is_int (dtype p) then
                  Transcendental.xpow_int (nth p 0) (nth p 1) (dtype p)
                else Some (Transcendental.xpow (nth p 0) (nth p 1)));
            (* stores of a load of their own index, alone or under a
               selection *)
            rule
              (Upat.store indexed [ Upat.load indexed [] ])
              (fun m -> Some (after (v Op.Noop) [ m "index" ]));
            rule
              Upat.(
                store indexed
                  [ where (var "gate") (var "alt") (load indexed []) ])
              (fun m -> Some (gated_store (m "index") (m "gate") (m "alt")));
            rule
              Upat.(
                store indexed
                  [ where (var "gate") (load indexed []) (var "alt") ])
              (fun m ->
                let gate = logical_not (m "gate") in
                Some (gated_store (m "index") gate (m "alt")));
            (* gated stores *)
            rule
              (Upat.op Op.Store
                 ~src:
                   Upat.[ indexed; where (var "cond") (var "val") invalid_pat ])
              (fun m -> Some (gated_store (m "index") (m "cond") (m "val")));
            (* factors out of a reduction *)
            rule
              (Upat.reduce ~name:"r" ~allow_any_len:true (Upat.op Op.Mul) [])
              (fun m -> reduce_mul_chain (m "r"));
            (* (x + y) * c is x * c + y * c for a weak integer, which does not
               wrap; a float's inf * 0 is NaN *)
            rule
              Upat.(
                named "a" (var ~dtype:[ Dtype.Weak_int ] "x" + var "y")
                * cvar "c")
              (fun m ->
                let a = m "a" and c = m "c" in
                let fit v = Shape.fits a V.(v * vmin c) in
                let bounds u = [ vmin u; vmax u ] in
                if List.for_all fit (bounds (m "x") @ bounds (m "y")) then
                  Some O.((m "x" * c) + (m "y" * c))
                else None);
          ]);
      pm_clean_up_group_sink;
    ]
