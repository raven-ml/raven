(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Parts stored mapped

   A value [d] with maps [f_i] of its boxes [in_i] is stored as

   m = where in_1 (f_1 d) (where in_2 (f_2 d) d)

   [d] then has one reader, at its own elements, and computes in [m]'s kernel,
   and each map runs there once an element of [d], where its readers would
   compute it again at each of their elements or store it apart. *)

(* What the graph of [nodes], in order, holds: whether each node reads no array
   (constants, their stacks, as a movement's shape, and what moves or computes
   from them), and whether it runs a reduction of its own, the walk stopping
   where another kernel's work begins. *)
type graph_facts = { constant : Ops.t -> bool; reduces : Ops.t -> bool }

let graph_facts nodes =
  let constant = Tbl.create 256 and reduces = Tbl.create 256 in
  let holds t x = Option.value ~default:false (Tbl.find_opt t x) in
  let boundary x =
    match op x with
    | Op.Stage | Op.After | Op.Store | Op.Call | Op.Copy -> true
    | _ -> false
  in
  List.iter
    (fun u ->
      let leaf = op u = Op.Const in
      let moves = is_elementwise u || is_movement u || op u = Op.Stack in
      Tbl.replace constant u
        (leaf || (moves && List.for_all (holds constant) (src u)));
      Tbl.replace reduces u
        (op u = Op.Reduce
        || ((not (boundary u)) && List.exists (holds reduces) (src u))))
    nodes;
  let reduces d = op d = Op.Reduce || List.exists (holds reduces) (src d) in
  { constant = holds constant; reduces }

(* The box the shrink [s] reads, each axis's start and end, where they are
   integers. *)
let box s =
  match marg s with
  | Shrink b ->
      List.fold_right
        (fun (lo, n) acc ->
          match (lo, n, acc) with
          | Int lo, Int n, Some acc -> Some ((lo, lo + n) :: acc)
          | _ -> None)
        b (Some [])
  | _ -> None

let disjoint a b = List.exists2 (fun (l, h) (l', h') -> h <= l' || h' <= l) a b

(* A box of a value, the shrink that reads it, and the nodes of the map it is
   read through, in order, none where it is read raw. *)
type part = { shrink : Ops.t; box : (int * int) list; map : Ops.t list }

let read_raw p = List.is_empty p.map

(* The node the part's readers read. *)
let read_node p = List.fold_left (fun _ x -> x) p.shrink p.map

(* The part of [d] the shrink [s] reads, raw unless it is read through a map
   alone. *)
let part g readers d s box =
  let inside = Tbl.create 8 in
  Tbl.replace inside s ();
  let order = ref [ s ] in
  let fits x = List.is_empty (shape x) || equal_shape (shape x) (shape s) in
  let joins c =
    (not (Tbl.mem inside c))
    && is_elementwise c
    && equal_shape (shape c) (shape s)
    && List.for_all
         (fun x -> Tbl.mem inside x || (g.constant x && fits x))
         (src c)
  in
  (* A node joins once every source it reads from the map is in it, so [order]
     lists each after its sources. *)
  let rec grow = function
    | [] -> ()
    | x :: rest ->
        let added = List.filter joins (readers x) in
        List.iter
          (fun c ->
            Tbl.replace inside c ();
            order := c :: !order)
          added;
        grow (added @ rest)
  in
  grow [ s ];
  let nodes = List.rev !order in
  let elsewhere x = List.exists (fun c -> not (Tbl.mem inside c)) (readers x) in
  let mapped =
    match List.filter elsewhere nodes with
    | [ f ] -> f != s && Dtype.equal (dtype f) (dtype d)
    | _ -> false
  in
  { shrink = s; box; map = (if mapped then List.tl nodes else []) }

(* The parts of [d], where it is stored mapped. *)
let mapped_parts g readers d =
  let rs = readers d in
  let shrink r =
    if op r = Op.Shrink && nth r 0 == d then
      Option.map (fun b -> (r, b)) (box r)
    else None
  in
  let boxes = List.filter_map shrink rs in
  let rec apart = function
    | [] -> true
    | (_, b) :: rest ->
        List.for_all (fun (_, b') -> disjoint b b') rest && apart rest
  in
  if
    List.compare_length_with rs 2 < 0
    || List.compare_lengths boxes rs <> 0
    || (not (apart boxes))
    || not (g.reduces d)
  then None
  else
    let parts = List.map (fun (s, b) -> part g readers d s b) boxes in
    if List.for_all read_raw parts then None else Some parts

(* The padding that places the part [p] in [d]. *)
let padding d p =
  List.map2 (fun (lo, hi) n -> Some (Int lo, Sint.(n - Int hi))) p.box (shape d)

(* The constant [c], a scalar or of the part [p]'s shape, at [d]'s shape: a
   scalar, which broadcasts, as it is; a scalar broadcast to [p]'s shape
   broadcast to [d]'s; any other [c] padded, its padding read only outside [p]'s
   box. *)
let widened d p c =
  let scalar u = List.is_empty (shape u) in
  if scalar c then c
  else if op c = Op.Expand && scalar (nth c 0) then expand (nth c 0) (shape d)
  else pad c (padding d p)

(* [d] with each mapped part's map in its box. *)
let mapped_value d parts =
  let over acc p =
    if read_raw p then acc
    else
      let image = Tbl.create 8 in
      Tbl.replace image p.shrink d;
      let at x =
        match Tbl.find_opt image x with Some y -> y | None -> widened d p x
      in
      List.iter
        (fun x -> Tbl.replace image x (replace x ~src:(List.map at (src x))))
        p.map;
      let inside =
        pad ~value:(`Bool false)
          (const_like ~dtype:Dtype.Bool p.shrink (`Bool true))
          (padding d p)
      in
      where inside (Tbl.find image (read_node p)) acc
  in
  List.fold_left over d parts

(* Whether two shrinks of [nodes] read one value, as a value stored mapped has a
   reader for each of its boxes. *)
let cut nodes =
  let cut u = if op u = Op.Shrink then Some (nth u 0) else None in
  let values = List.filter_map cut nodes in
  List.compare_lengths (dedup_nodes values) values < 0

let store_parts nodes sink =
  let g = graph_facts nodes and readers = Indexing.readers nodes in
  (* The parts of each value stored mapped, and each part's read node, with its
     value and its box. *)
  let mapped = Tbl.create 4 and reads = Tbl.create 16 in
  List.iter
    (fun d ->
      match mapped_parts g readers d with
      | None -> ()
      | Some parts ->
          Tbl.replace mapped d parts;
          List.iter (fun p -> Tbl.replace reads (read_node p) (d, p.box)) parts)
    nodes;
  if Tbl.length reads = 0 then sink
  else
    let values = Tbl.create 4 in
    let store u x =
      Option.iter
        (fun parts -> Tbl.replace values u (mapped_value x parts))
        (Tbl.find_opt mapped u);
      match Tbl.find_opt reads u with
      | None -> x
      | Some (d, box) ->
          shrink (Tbl.find values d)
            (List.map (fun (lo, hi) -> Some (Int lo, Int hi)) box)
    in
    Indexing.rebuild store sink

let store sink =
  let nodes = toposort ~calls:Skip sink in
  if cut nodes then store_parts nodes sink else sink
