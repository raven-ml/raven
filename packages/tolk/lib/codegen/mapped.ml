(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Parts stored mapped

   A value [d] that runs a reduction and that several kernels read is stored,
   and each reader reads it there. Where every reader reads a box of [d], the
   boxes pairwise disjoint, and a box is read through a map of it alone, [d] is
   stored with each such box holding its map's value,

   m = where in_1 (f_1 d) (where in_2 (f_2 d) d)

   and each map's readers read its box of [m], as does a box read raw. [d] then
   has one reader, at its own elements, and computes in [m]'s kernel, and each
   map runs there once an element of [d], where its readers would compute it
   again at each of their elements or store it apart.

   A map is the elementwise nodes of its box's shape computed from the box and
   constants alone, each a scalar or of the box's shape, read elsewhere through
   one node, of [d]'s type. [m] computes every map at every element of [d] and
   keeps its value only inside its box: an elementwise operation gives a value
   at every operand, a committed integer's quotient by [0] included. A box read
   otherwise, raw and through a map at once, or through a map that fails these,
   is read raw. *)

let elementwise u = Op.Set.mem (op u) Op.Set.elementwise

(* What the graph of [nodes], in order, holds: whether each node reads no array
   (constants, their stacks, as a movement's shape, and what moves or computes
   from them), and whether it runs a reduction of its own, the walk stopping
   where another kernel's work begins. *)
type graph_facts = { constant : Ops.t -> bool; reduces : Ops.t -> bool }

let graph_facts nodes =
  let constant = Tbl.create 256 and reduces = Tbl.create 256 in
  let holds t x = Option.value ~default:false (Tbl.find_opt t x) in
  let boundary x = List.mem (op x) Op.[ Stage; After; Store; Call; Copy ] in
  List.iter
    (fun u ->
      let leaf = op u = Op.Const in
      let moves =
        elementwise u || Op.Set.mem (op u) Op.Set.movement || op u = Op.Stack
      in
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

(* A box of a value, the shrink that reads it, and its map's nodes in order, the
   shrink first: the last is the node its readers read. *)
type part = { shrink : Ops.t; box : (int * int) list; nodes : Ops.t list }

let read_raw p = List.compare_length_with p.nodes 1 = 0
let read_node p = List.nth p.nodes (List.length p.nodes - 1)

(* The part of [d] the shrink [s] reads, raw unless it is read through a map
   alone. *)
let part g readers d s box =
  let inside = Tbl.create 8 in
  Tbl.replace inside s ();
  let order = ref [ s ] in
  let fits x = List.is_empty (shape x) || equal_shape (shape x) (shape s) in
  let joins c =
    (not (Tbl.mem inside c))
    && elementwise c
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
  { shrink = s; box; nodes = (if mapped then nodes else [ s ]) }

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
        (List.tl p.nodes);
      let inside =
        pad ~value:(`Bool false)
          (const_like ~dtype:Dtype.Bool p.shrink (`Bool true))
          (padding d p)
      in
      where inside (Tbl.find image (read_node p)) acc
  in
  List.fold_left over d parts

let store sink =
  let nodes = toposort ~calls:Skip sink in
  let consumers = Tbl.create 256 in
  List.iter
    (fun u ->
      List.iter
        (fun x ->
          (* [u]'s sources come together, so a second read of [x] finds [u]
             first. *)
          match Tbl.find_opt consumers x with
          | Some (v :: _) when v == u -> ()
          | l -> Tbl.replace consumers x (u :: Option.value ~default:[] l))
        (src u))
    nodes;
  let readers x = Option.value ~default:[] (Tbl.find_opt consumers x) in
  let g = graph_facts nodes in
  (* Each part's read node, with its value, the part and the value's parts. *)
  let reads = Tbl.create 16 in
  List.iter
    (fun d ->
      Option.iter
        (fun parts ->
          List.iter
            (fun p -> Tbl.replace reads (read_node p) (d, p, parts))
            parts)
        (mapped_parts g readers d))
    nodes;
  if Tbl.length reads = 0 then sink
  else
    let image = Tbl.create 256 in
    let at x = Option.value ~default:x (Tbl.find_opt image x) in
    let values = Tbl.create 16 in
    let value d parts =
      match Tbl.find_opt values d with
      | Some v -> v
      | None ->
          let v = mapped_value (at d) parts in
          Tbl.replace values d v;
          v
    in
    let rebuilt u =
      match Tbl.find_opt reads u with
      | Some (d, p, parts) ->
          let bounds = List.map (fun (lo, hi) -> Some (Int lo, Int hi)) p.box in
          Tbl.replace image u (shrink (value d parts) bounds)
      | None ->
          let s = src u in
          let s' = List.map at s in
          if not (List.for_all2 ( == ) s s') then
            Tbl.replace image u (replace u ~src:s')
    in
    List.iter rebuilt nodes;
    at sink
