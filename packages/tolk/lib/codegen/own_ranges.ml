(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* The nodes that close ranges. *)
let closes u =
  match op u with
  | Op.End | Op.Reduce | Op.Stage | Op.Backedge -> ended_ranges u <> []
  | _ -> false

(* The ranges [u] closes that are loops. Threads are the kernel's own, and the
   same ones wherever a node closes them. *)
let looped u =
  let is_thread r = List.mem (axis_type r) Axis_type.[ Global; Local; Warp ] in
  List.filter (Fun.negate is_thread) (dedup_nodes (ended_ranges u))

let same_nodes us xs =
  List.compare_lengths us xs = 0 && List.for_all (fun u -> List.memq u xs) us

(* The ranges that each of [nodes], listed sources first, reads, itself or
   through its sources, and no node on the way closes. {!Ops.val-ranges} leaves
   out what an [After] waits for the end of, which is another loop's where two
   share a range. *)
let read nodes =
  let read = Tbl.create 256 in
  let add u =
    let below = dedup_nodes (List.concat_map (Tbl.listed read) (src u)) in
    let own = if closes u then ended_ranges u else [] in
    let left = List.filter (fun r -> not (List.memq r own)) below in
    let left = if is Op.Range u then u :: left else left in
    if left <> [] then Tbl.replace read u left
  in
  List.iter add nodes;
  Tbl.listed read

(* Whether [x] is a source of one of [us], or of their sources in turn. *)
let is_under us x =
  let reached u = x != u && Nodes.mem x (backward_slice ~calls:Skip u) in
  List.exists reached us

let loops sink =
  let nodes = toposort ~calls:Skip sink in
  let read = lazy (read nodes) in
  let read u = Lazy.force read u in
  let may_join u = is Op.End u || is Op.Reduce u in
  let alike u x =
    may_join u && may_join x
    && List.equal ( == ) (List.tl (src u)) (List.tl (src x))
    && same_nodes (read u) (read x)
  in
  (* Whether [us] would wait for one of themselves were they one loop, through
     the loops [others]. A loop of one node adds no way that its node's sources
     are not. *)
  let waits others us =
    let rec reach unmet from =
      List.exists (is_under from) us
      ||
      match List.partition (List.exists (is_under from)) unmet with
      | [], _ -> false
      | met, unmet -> reach unmet (List.concat met)
    in
    reach (List.filter (fun l -> List.compare_length_with l 1 > 0) others) us
  in
  let rec place before u = function
    | [] -> List.rev ([ u ] :: before)
    | l :: after
      when alike (List.hd l) u
           && not (waits (List.rev_append before after) (u :: l)) ->
        List.rev_append before ((l @ [ u ]) :: after)
    | l :: after -> place (l :: before) u after
  in
  List.fold_left (fun ls u -> place [] u ls) [] (List.filter closes nodes)

(* A loop met where the ranges that it reads have the names [around]. *)
type met = { around : Ops.t list; names : (Ops.t * Ops.t) list }

(* A loop's own ranges, and of which copy each takes the name where the loop is
   first met: of none where it is the first over that range, listed sources
   first. *)
type loop = {
  own : Ops.t list;
  copies : int option list;
  mutable met : met list;
}

(* The walk from the sink down knows the names of the ranges that it is in. A
   loop that it meets names its own, and names them anew where a range that it
   reads has another name, since it is another loop there.

   A loop is in another if it reads that one's trip. In

   for r { for r { c += 1 }; d[r] = a[r] }

   over one range the inner loop reads nothing of the outer: the graph holds it
   once, beside the outer, and it runs once. *)
let give sink =
  let nodes = toposort ~calls:Skip sink in
  let ranges = List.filter (is Op.Range) nodes in
  let listed rs = List.filter (fun r -> List.memq r rs) ranges in
  let claimed = Hashtbl.create 16 and last = ref 0 in
  let copy r =
    let id = axis_id r in
    if Hashtbl.mem claimed id then (
      incr last;
      Some !last)
    else (
      Hashtbl.replace claimed id ();
      None)
  in
  let loop_of = Tbl.create 16 in
  let add_loop us =
    let own = listed (looped (List.hd us)) in
    let loop = { own; copies = List.map copy own; met = [] } in
    List.iter (fun u -> Tbl.replace loop_of u loop) us
  in
  List.iter add_loop (loops sink);
  if !last = 0 then sink
  else
    let read = read nodes and walked = Tbl.create 256 in
    let rec walk names u =
      let read = listed (read u) in
      let name r = Option.value (List.assq_opt r names) ~default:r in
      let around = List.map name read in
      let is_same (x, _) = List.equal ( == ) around x in
      match List.find_opt is_same (Tbl.listed walked u) with
      | Some (_, u') -> u'
      | None ->
          let names = List.combine read around in
          let u' =
            match Tbl.find_opt loop_of u with
            | Some loop -> rebuilt (own_names loop names around @ names) u
            | None when is Op.Range u && name u != u -> name u
            | None -> rebuilt names u
          in
          Tbl.push walked u (around, u');
          u'
    and rebuilt names u =
      let srcs = List.map (walk names) (src u) in
      if List.for_all2 ( == ) (src u) srcs then u else replace u ~src:srcs
    and own_names loop names around =
      let is_same m = List.equal ( == ) around m.around in
      match List.find_opt is_same loop.met with
      | Some m -> m.names
      | None ->
          let copies =
            if loop.met = [] then loop.copies else List.map copy loop.own
          in
          let add own r copy =
            let r' = rebuilt (own @ names) r in
            let name n = copy_range n r' in
            (r, Option.fold copy ~none:r' ~some:name) :: own
          in
          let names = List.fold_left2 add [] loop.own copies in
          loop.met <- { around; names } :: loop.met;
          names
    in
    walk [] sink

(* The identity names a loop, whatever its axis type, which optimising changes:
   a renderer writes the loop's index by it, and an instruction set its
   labels. *)
let clash sink =
  let taken = Hashtbl.create 16 in
  let bound r =
    if dtype r = Dtype.Void then "unbounded"
    else "below " ^ Render.render ~simplify:false (nth r 0)
  in
  let clash r =
    match Hashtbl.find_opt taken (axis_id r) with
    | None ->
        Hashtbl.replace taken (axis_id r) r;
        None
    | Some other ->
        Some
          (Printf.sprintf "two loops have the identity %s, one %s and one %s"
             (range_str r) (bound other) (bound r))
  in
  List.find_map clash (List.filter (is Op.Range) (toposort ~calls:Skip sink))

let unordered sink =
  let nodes = toposort ~calls:Skip sink in
  let read = lazy (read nodes) and writers = lazy (Uniform.writers nodes) in
  let is_place u = is Op.Index u || is Op.Shrink u in
  let loaded x =
    let values =
      if is Op.Store x then List.tl (src x) else src_without_body x
    in
    List.concat_map Uniform.storages (List.filter is_place values)
  in
  let name b =
    match arg b with
    | Param p -> Printf.sprintf "%s %d" (Op.name (op b)) p.slot
    | _ -> Op.name (op b)
  in
  let fault r =
    let closes_it u =
      (is Op.End u || is Op.Reduce u) && List.memq r (ended_ranges u)
    in
    let loops = List.filter closes_it nodes in
    let clash u =
      let apart v = not (v == u || is_under [ u ] v || is_under [ v ] u) in
      let others = List.filter apart loops in
      let writes w = is_under others w && not (is_under [ u ] w) in
      let stored b = List.exists writes (Tbl.listed (Lazy.force writers) b) in
      (* What runs in a trip of [u], or of a loop within one, reads a range that
         [u] does not. *)
      let around = Lazy.force read u in
      let is_run x =
        List.exists (fun r -> not (List.memq r around)) (Lazy.force read x)
      in
      let run = toposort ~gate:(fun x -> x == u || is_run x) ~calls:Skip u in
      if others = [] then None
      else List.find_opt stored (List.concat_map loaded run)
    in
    let describe b =
      Printf.sprintf
        "two loops over %s, neither after the other, and one loads what the \
         other stores in %s"
        (range_str r) (name b)
    in
    Option.map describe (List.find_map clash loops)
  in
  let is_ordered u = is Op.Range u && axis_type u = Axis_type.Loop in
  List.find_map fault (List.filter is_ordered nodes)

(* One of two ends would start before the first and after it, and a loop of none
   would never repeat. *)
let check sink =
  let nodes = toposort ~calls:Skip sink in
  let is_end u = is Op.End u || is Op.Backedge u in
  let ended = List.concat_map ended_ranges (List.filter is_end nodes) in
  let ends r = List.length (List.filter (( == ) r) ended) in
  (* Threads run at once: every end may close theirs. *)
  let is_loop u =
    is Op.Range u && not (List.mem (axis_type u) Axis_type.[ Global; Local ])
  in
  let unended r =
    if ends r = 1 then None
    else Some (Printf.sprintf "the loop %s has %d ends" (range_str r) (ends r))
  in
  match clash sink with
  | Some _ as fault -> fault
  | None -> List.find_map unended (List.filter is_loop nodes)
