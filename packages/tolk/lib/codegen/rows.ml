(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Indexing

(* A stage that reduces rows, as a norm's sum of squares or a softmax's maximum,
   is computed where it is read when each kernel reading it, with it computed in
   place, is a row kernel whose layout fits ({!Heuristic.row}): the kernel's
   threads then share the row's reductions, computed once a row, where the stage
   would take a launch and a round trip through memory. Each round inlines the
   stages that read no stage inlined in the same round, so that a softmax's
   maximum first joins the stage of its sum, then both join the division. *)

let union a b = a @ List.filter (fun x -> not (List.memq x a)) b

(* The kernels reading [x], each once, as the stage or store of their value:
   [None] where [x] reaches one other than as its value, as through an index or
   a range's bound. *)
let kernels_reading parents =
  let memo = Tbl.create 256 in
  let rec go x =
    match Tbl.find_opt memo x with
    | Some r -> r
    | None ->
        Tbl.replace memo x None;
        let through p =
          match op p with
          | Op.Stage when nth p 0 == x -> Some [ p ]
          | Op.Store when nth p 1 == x -> Some [ p ]
          | Op.Reduce when nth p 0 == x -> go p
          | Op.Stage | Op.Store | Op.Reduce | Op.Index | Op.Range | Op.Call
          | Op.Sink | Op.After | Op.End ->
              None
          | _ -> go p
        in
        let add acc p =
          Option.bind acc (fun ks -> Option.map (union ks) (through p))
        in
        let r = List.fold_left add (Some []) (parents x) in
        Tbl.replace memo x r;
        r
  in
  go

(* The nodes the value [v] computes before it reads storage or a stage. *)
let inside v x = x == v || not (List.mem (op x) Op.[ Stage; After ])
let region v = toposort ~calls:Skip ~gate:(inside v) v

(* The value [v] as its kernel computes it: a value computed where it is read
   takes the read's index, and the two simplify together. *)
let simplified v =
  let opaque =
    Pattern_matcher.v (fun () ->
        [
          Pattern_matcher.rule
            (Upat.v ~op:(Op.Set.of_list Op.[ Stage; After ]) ())
            (fun _ -> raise Bottom_up_gate);
        ])
  in
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() v
    (Around_sources { before = opaque; after = Shape.symbolic })

let is_read_of st u = op u = Op.Index && nth u 0 == st

(* The stages one round inlines. *)
let round ~cores tsink =
  let nodes = toposort ~calls:Skip tsink in
  let parents = Tbl.create 256 in
  let parents_of x = Option.value (Tbl.find_opt parents x) ~default:[] in
  List.iter
    (fun u ->
      List.iter
        (fun s -> Tbl.replace parents s (u :: parents_of s))
        (src_without_body u))
    nodes;
  let kernels_of = kernels_reading parents_of in
  let taken = Tbl.create 4 in
  (* [v] with the reads of [taken] computed in place. *)
  let in_place ?gate v =
    rebuild ?gate
      (fun u x ->
        if op u = Op.Index && Tbl.mem taken (nth u 0) then
          Indexing.inline (nth x 0) (List.tl (src x))
        else x)
      v
  in
  let is_row cores kernel =
    let over, value =
      if op kernel = Op.Stage then (List.tl (src kernel), nth kernel 0)
      else (List.tl (src (nth kernel 0)), nth kernel 1)
    in
    Option.is_some
      (Heuristic.row cores over
         (simplified (in_place ~gate:(inside value) value)))
  in
  let take st =
    let reads = parents_of st and computed = region (nth st 0) in
    let device = match arg st with Stage o -> o.device | _ -> None in
    match Option.bind device (fun d -> List.assoc_opt d cores) with
    | Some (c : Heuristic.cores)
      when c.at_once && is_removable st
           && List.for_all (is_read_of st) reads
           && List.exists (fun x -> op x = Op.Reduce) computed
           && not
                (List.exists
                   (fun x -> op x = Op.Index && Tbl.mem taken (nth x 0))
                   computed) -> (
        let add acc u =
          Option.bind acc (fun ks -> Option.map (union ks) (kernels_of u))
        in
        match List.fold_left add (Some []) reads with
        | None | Some [] -> ()
        | Some (_ :: _ :: _) when Nodes.cardinal (ranges (nth st 0)) = 0 -> ()
        | Some kernels ->
            Tbl.replace taken st ();
            if not (List.for_all (is_row c) kernels) then Tbl.remove taken st)
    | _ -> ()
  in
  List.iter (fun u -> if op u = Op.Stage then take u) nodes;
  (List.of_seq (Tbl.to_seq_keys taken), fun g -> in_place g)

let closed_in st =
  List.concat_map
    (fun u -> if op u = Op.Reduce then List.tl (src u) else [])
    (region (nth st 0))

let inline ~cores tsink =
  let rec go rows tsink =
    match round ~cores tsink with
    | [], _ -> (tsink, rows)
    | taken, in_place ->
        go (List.concat_map closed_in taken @ rows) (in_place tsink)
  in
  go [] tsink
