(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* What the lift reads of the kernel it rewrites, each made once a reduce asks
   for it: whether a value varies between a workgroup's threads, and the
   consumers of each node, each once. *)
type kernel = { varying : (t -> bool) Lazy.t; consumers : t list Tbl.t Lazy.t }

let consumers sink =
  let tbl = Tbl.create 256 in
  let record u s =
    if not (List.memq u (Tbl.listed tbl s)) then Tbl.push tbl s u
  in
  List.iter (fun u -> List.iter (record u) (src u)) (toposort ~calls:Skip sink);
  tbl

(* The reduce and its loop *)

(* The nodes from [u] down to the reduce it computes from, through casts and
   arithmetic whose other sources read no reduce. *)
let rec reduce_chain u =
  if is Op.Reduce u then Some [ u ]
  else if not (is Op.Cast u || Op.Set.mem (op u) Op.Set.alu) then None
  else
    let reads x = op_in_backward_slice_with_self ~calls:Skip x [ Op.Reduce ] in
    match List.filter reads (src u) with
    | [ x ] -> Option.map (List.cons u) (reduce_chain x)
    | _ -> None

let serial_range q =
  is Op.Range q
  && Axis_type.is_serial (axis_type q)
  && not (Dtype.equal (dtype q) Dtype.Void)

(* Whether the loop [rho] of the reduce [r] is [r]'s alone: each node of [r]
   that computes from it is read inside [r] only, so that a new bound inside [r]
   leaves no node of the old loop elsewhere. *)
let own_loop read_by r rho =
  let inside = backward_slice_with_self ~calls:Skip r in
  let from_rho = Tbl.create 16 in
  List.for_all
    (fun u ->
      let reads = u == rho || List.exists (Tbl.mem from_rho) (src u) in
      if reads then Tbl.replace from_rho u ();
      (not reads) || u == r
      || List.for_all (fun c -> Nodes.mem c inside) (read_by u))
    (toposort ~calls:Skip r)

(* The reduce that [v] computes from and its outermost serial loop, if each node
   from [v] to the reduce is read once and the loop is the reduce's alone. *)
let reduce_loop kernel v =
  let ( let* ) = Option.bind in
  let* chain = reduce_chain v in
  let r = List.nth chain (List.length chain - 1) in
  let* rho =
    List.filter serial_range (List.tl (src r)) |> List.sort compare_range_arg
    |> fun rs -> List.nth_opt rs 0
  in
  let read_by u = Tbl.listed (Lazy.force kernel.consumers) u in
  let once u = List.compare_length_with (read_by u) 1 = 0 in
  if List.for_all once chain && own_loop read_by r rho then Some (r, rho)
  else None

(* Bounding the loop *)

(* Where a value is read: where the [Holds] clauses all hold, or where the
   [Fails] gate does not. *)
type read_where = Holds of t list | Fails of t

(* [v] with the loop of the reduce it computes from bounded to run only where
   [read] says, through those of its conditions that are uniform and that read
   only ranges the reduce runs inside. [None] where there is no such loop or no
   such condition that the loop's bound does not hold yet. *)
let bounded kernel read v =
  let ( let* ) = Option.bind in
  let* r, rho = reduce_loop kernel v in
  let varying = Lazy.force kernel.varying and outside = ranges r in
  let known q =
    (not (varying q))
    && List.for_all (fun x -> Nodes.mem x outside) (Nodes.to_list (ranges q))
  in
  let n = nth rho 0 in
  let zero = const_like n (`Int Bigint.zero) in
  (* A gate the bound already holds would hide the trips it states. *)
  let held = if is Op.Where n then split_uop (nth n 0) Op.And else [] in
  let news q = known q && not (List.memq q held) in
  let* trips =
    match read with
    | Fails g -> if news g then Some (where g zero n) else None
    | Holds clauses -> (
        match List.filter news clauses with
        | [] -> None
        | c :: cs -> Some (where (List.fold_left O.( land ) c cs) n zero))
  in
  let rho' = replace rho ~src:[ trips ] in
  let r' =
    replace r ~src:(List.map (fun x -> at_trip x [ (rho, rho') ]) (src r))
  in
  Some (substitute ~calls:Skip ~pass:Fixed_point v [ (r, r') ])

(* Each arm of a selection is read only where the selection takes it, so each is
   bounded alone. *)
let bound_arms kernel w =
  match src w with
  | [ g; x; e ] when x != e -> (
      let holds = Holds (split_uop g Op.And) in
      match (bounded kernel holds x, bounded kernel (Fails g) e) with
      | None, None -> None
      | x', e' ->
          let x = Option.value x' ~default:x
          and e = Option.value e' ~default:e in
          Some (replace w ~src:[ g; x; e ]))
  | _ -> None

(* A store through an invalid index writes only where its gate holds. *)
let bound_stored kernel st =
  match (src st, src (nth (nth st 0) 1)) with
  | at :: v :: rest, [ g; _; e ] when is_invalid e ->
      let store v = replace st ~src:(at :: v :: rest) in
      Option.map store (bounded kernel (Holds (split_uop g Op.And)) v)
  | _ -> None

let pm_lift =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Where ~name:"w") (fun kernel m ->
            bound_arms kernel (m "w"));
        rule_ctx
          (Upat.op Op.Store ~name:"st" ~allow_any_len:true
             ~src:Upat.[ op Op.Index ~src:[ wild; op Op.Where ]; wild ])
          (fun kernel m -> bound_stored kernel (m "st"));
      ])

let lift_where varying sink =
  let kernel = { varying; consumers = lazy (consumers sink) } in
  graph_rewrite ~calls:Skip ~pass:Once ~ctx:kernel sink (After_sources pm_lift)

let lift sink = lift_where (lazy (Uniform.varying sink)) sink

let by_memory sink =
  let lifted = lift_where (lazy (fun _ -> false)) sink in
  lifted != sink
  &&
  let before = backward_slice_with_self ~calls:Skip sink in
  let is_new_bound r =
    is Op.Range r && (not (Nodes.mem r before)) && bound_loads r
  in
  List.exists is_new_bound (toposort ~calls:Skip lifted)
