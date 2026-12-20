(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Linearizing *)

(* A node's place in the ideal order: its depth, the number of ranges it runs
   inside, then its kind, then a parameter's slot. *)
type priority = { depth : int; kind : int; slot : int option }

(* The kinds, a smaller one earlier in the ideal order: definitions first, in a
   fixed order; a loop's end before the other nodes of its depth, so that the
   loop closes as soon as its body is done; a range after them, so that it opens
   just before its body. *)
let priority u =
  let kind, slot =
    match (op u, arg u) with
    | Op.Param, Param p -> (-20, Some p.slot)
    | Op.Buffer, _ ->
        ((if addrspace u = Some Dtype.Local then -17 else -18), None)
    | (Op.End | Op.Backedge), _ -> (-5, None)
    | Op.Load, _ -> (-1, None)
    | Op.Store, _ -> (1, None)
    | Op.Range, _ -> (5, None)
    | _ -> (0, None)
  in
  { depth = Nodes.cardinal (ranges u); kind; slot }

let compare_priority p0 p1 =
  let c = Int.compare p0.depth p1.depth in
  if c <> 0 then c
  else
    let c = Int.compare p0.kind p1.kind in
    if c <> 0 then c else Option.compare Int.compare p0.slot p1.slot

(* As tinygrad prints its priority tuples. *)
let pp_priority ppf { depth; kind; slot } =
  let pp_slot ppf = function
    | None -> Format.pp_print_string ppf "None"
    | Some slot -> Format.pp_print_int ppf slot
  in
  Format.fprintf ppf "(%d, %d, %a)" depth kind pp_slot slot

(* A heap of distinct ints in [a.(0)] to [a.(n - 1)], the greatest at the
   root. *)
let rec sift_up (a : int array) i =
  let parent = (i - 1) / 2 in
  if i > 0 && a.(parent) < a.(i) then begin
    let x = a.(i) in
    a.(i) <- a.(parent);
    a.(parent) <- x;
    sift_up a parent
  end

let rec sift_down (a : int array) n i =
  let l = (2 * i) + 1 in
  if l < n then begin
    let c = if l + 1 < n && a.(l + 1) > a.(l) then l + 1 else l in
    if a.(c) > a.(i) then begin
      let x = a.(i) in
      a.(i) <- a.(c);
      a.(c) <- x;
      sift_down a n c
    end
  end

(* Branches *)

let readers nodes =
  let readers = Tbl.create 256 in
  let read u s = Tbl.push readers s u in
  List.iter (fun u -> List.iter (read u) (src_without_body u)) nodes;
  Tbl.listed readers

let read_only_by ~stays ~readers nodes is_in =
  let found = Tbl.create 64 in
  let visit u =
    let is_found () =
      let readers = readers u in
      readers <> [] && List.for_all (Tbl.mem found) readers && not (stays u)
    in
    if is_in u || is_found () then Tbl.replace found u ()
  in
  List.iter visit (List.rev nodes);
  Tbl.mem found

(* The branches that each of [nodes] runs in without depending on them: those
   that all its readers run in, where it runs in the loops around them. What
   others are ordered after stays outside, as a store whose memory is read once
   the kernel is over, and a buffer has its place from the kernel's start. *)
let run_in nodes =
  let inside = Tbl.create 16 in
  let found u = Tbl.listed inside u in
  match List.filter Isa.is_branch nodes with
  | [] -> found
  | branches ->
      let readers = readers nodes and ordered = Tbl.create 16 in
      let order u =
        if is Op.After u then
          List.iter (fun s -> Tbl.replace ordered s ()) (List.tl (src u))
      in
      List.iter order nodes;
      let add b =
        let runs_in r u = Nodes.mem r (ranges u) || List.memq r (found u) in
        let around = List.filter (( != ) b) (Nodes.to_list (ranges b)) in
        let stays u =
          u == b || is Op.Buffer u || Tbl.mem ordered u
          || not (List.for_all (fun r -> runs_in r u) around)
        in
        let is_in u = u != b && runs_in b u in
        let is_inside = read_only_by ~stays ~readers nodes is_in in
        List.iter
          (fun u -> if is_inside u && not (is_in u) then Tbl.push inside u b)
          nodes
      in
      List.iter add branches;
      found

let linearize ?(by_structure = Setting.value Setting.tuple_order) sink =
  let nodes = toposort ~calls:Skip sink in
  let lst = Array.of_list nodes and run_in = run_in nodes in
  let sources u = src_without_body u @ run_in u in
  let n = Array.length lst in
  let index = Tbl.create n in
  Array.iteri (fun i u -> Tbl.replace index u i) lst;
  let out_degree = Array.make n 0 in
  let rec count = function
    | [] -> ()
    | s :: rest ->
        let i = Tbl.find index s in
        out_degree.(i) <- out_degree.(i) + 1;
        count rest
  in
  Array.iter (fun u -> count (sources u)) lst;
  let priority u =
    let p = priority u in
    { p with depth = p.depth + List.length (run_in u) }
  in
  let priorities = Array.map priority lst in
  (* Number the nodes in the ideal order. *)
  let structure =
    if by_structure then structure_ranks sink lst else Array.make n 0
  in
  let ideal i0 i1 =
    match compare_priority priorities.(i0) priorities.(i1) with
    | 0 -> Int.compare structure.(i0) structure.(i1)
    | c -> c
  in
  let by_nkey = Array.init n Fun.id in
  Array.stable_sort ideal by_nkey;
  let nkey = Array.make n 0 in
  Array.iteri (fun k i -> nkey.(i) <- k) by_nkey;
  (* Then place them in the topological order closest to it, from the end:
     [ready] is a heap of the numbers of the nodes whose consumers are all
     placed. *)
  let ready = Array.make n 0 and len = ref 1 and placed = ref [] in
  let rec release = function
    | [] -> ()
    | v :: rest ->
        let i = Tbl.find index v in
        out_degree.(i) <- out_degree.(i) - 1;
        if out_degree.(i) = 0 then begin
          ready.(!len) <- nkey.(i);
          incr len;
          sift_up ready (!len - 1)
        end;
        release rest
  in
  ready.(0) <- nkey.(n - 1);
  while !len > 0 do
    let u = lst.(by_nkey.(ready.(0))) in
    decr len;
    ready.(0) <- ready.(!len);
    sift_down ready !len 0;
    placed := u :: !placed;
    release (sources u)
  done;
  let order = !placed in
  if Setting.value Setting.debug_linearize then
    List.iteri
      (fun i u ->
        Format.printf "%4d %-20s %s %a@." i
          (Format.asprintf "%a" Op.pp (op u))
          (multirange_str ~color:true ~pad:10 (Nodes.to_list (ranges u)))
          pp_priority
          priorities.(Tbl.find index u))
      order;
  order

(* Like [graph_rewrite], for the lines of a list. *)
let rewrite_lines f lines =
  let replaced = Tbl.create 64 in
  let find x = Option.value (Tbl.find_opt replaced x) ~default:x in
  let rewrite i u =
    let nu = replace u ~src:(List.map find (src u)) in
    let ret, lines = Option.value (f i nu) ~default:(nu, [ nu ]) in
    Tbl.replace replaced u ret;
    lines
  in
  List.concat (List.mapi rewrite lines)

(* Chaining loops *)

(* There are three relationships between the loops x and y: nested, when ending
   x depends on ending y and ending y depends on range x; dependent, when ending
   x depends on ending y and ending y does not depend on range x; independent,
   when ending x does not depend on ending y. Everything is nested inside the
   sink. *)

let is_loop u = match op u with Op.End | Op.Backedge -> true | _ -> false
let union d0 d1 = d0 @ List.filter (fun x -> not (List.memq x d0)) d1

let rec pairs = function
  | x :: (y :: _ as rest) -> (x, y) :: pairs rest
  | _ -> []

let add_control_flow sink =
  (* Each node's ranges and loops, in the order they are met, a range or a loop
     itself last; and each loop or sink with its children, the loops not yet
     nested that it depends on and whose range they depend on. *)
  let deps = Tbl.create 256 and nested = Tbl.create 64 and families = ref [] in
  let visit u =
    let d =
      List.fold_left
        (fun d s -> union d (Tbl.find deps s))
        [] (src_without_body u)
    in
    if is_loop u || op u = Op.Sink then begin
      let inside x = op u = Op.Sink || List.memq (nth u 1) (Tbl.find deps x) in
      let children =
        List.filter
          (fun x -> is_loop x && (not (Tbl.mem nested x)) && inside x)
          d
      in
      List.iter (fun x -> Tbl.replace nested x ()) children;
      families := (u, children) :: !families
    end;
    let own = op u = Op.Range || is_loop u in
    Tbl.replace deps u (if own then d @ [ u ] else d)
  in
  List.iter visit (toposort ~calls:Skip sink);
  let subs = ref [] in
  (* A loop's children run one after another, those that depend on fewer of
     their siblings first, the first inside the loop's range. The ordering
     dependency goes on the range's bound, wrapped in an AFTER, so that a range
     keeps one source. *)
  let chain (parent, children) =
    let siblings_before x =
      List.length
        (List.filter (fun u -> List.memq u (Tbl.find deps x)) children)
    in
    let order =
      List.map (fun x -> (siblings_before x, x)) children
      |> List.stable_sort (fun (n0, _) (n1, _) -> Int.compare n0 n1)
      |> List.map snd
    in
    let after_previous (x, y) =
      let r = nth y 1 in
      if List.memq r (Tbl.find deps x) then
        invalid_arg
          (Printf.sprintf "range %s would run after a loop that depends on it"
             (range_str r));
      subs := (r, replace ~src:[ after (nth r 0) [ x ] ] r) :: !subs
    in
    let sequence =
      if op parent = Op.Sink then order else nth parent 1 :: order
    in
    List.iter after_previous (pairs sequence)
  in
  List.iter chain (List.rev !families);
  substitute ~calls:Skip ~pass:Fixed_point sink (List.rev !subs)

(* Splitting ends *)

(* An end closes the ranges among its sources and those its other sources run
   inside. *)
let do_split_ends e =
  let closed s = if op s = Op.Range then [ s ] else Nodes.to_list (ranges s) in
  let rngs =
    Helpers.dedup (module Ops) (List.concat_map closed (List.tl (src e)))
  in
  let innermost_first =
    List.stable_sort (fun r0 r1 -> compare_range_arg r1 r0) rngs
  in
  Some (List.fold_left (fun ret r -> end_ ret [ r ]) (nth e 0) innermost_first)

let pm_split_ends =
  Pattern_matcher.(
    v (fun () ->
        [ rule (Upat.op Op.End ~name:"e") (fun m -> do_split_ends (m "e")) ]))
