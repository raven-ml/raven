(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let sint = sint_to_uop

(* Indices *)

let is_gather u =
  op u = Op.Index && List.exists (fun i -> ndim i > 0) (List.tl (src u))

let gated idx x =
  match List.filter (fun g -> g != bool true) (List.map get_valid idx) with
  | [] -> x
  | g :: gs ->
      where (uprod g gs) x (const (Dtype.const (dtype x) (`Int Bigint.zero)))

let rec stack_select i lanes =
  match lanes with
  | [] -> invalid_arg "stack_select: no lanes"
  | [ x ] -> x
  | _ ->
      let n = List.length lanes in
      (* The greatest power of two below [n]: the top bit of [n - 1]. *)
      let half = 1 lsl (Bigint.numbits (Bigint.of_int (n - 1)) - 1) in
      let lo = List.filteri (fun k _ -> k < half) lanes
      and hi = List.filteri (fun k _ -> k >= half) lanes in
      where
        (lt (mod_ i (int (2 * half))) (int half))
        (stack_select i lo) (stack_select i hi)

(* Movements *)

let pm_pad = Pattern_matcher.concat Symbolic.[ symbolic; pm_simplify_valid ]

let pm_reshape =
  Pattern_matcher.concat
    Symbolic.[ symbolic; pm_simplify_valid; pm_drop_and_clauses ]

let simplified pm u =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u (After_sources pm)

(* The sink of the index into [in_shape] of the element that [idxs] names in
   [out_shape], flattened in row-major order and split again. Simplifying it
   merges what reshapes of reshapes would stack. *)
let split_index in_shape out_shape idxs =
  let _, terms =
    List.fold_right2
      (fun n i (stride, terms) ->
        (Sint.(stride * n), mul (sint stride) i :: terms))
      out_shape idxs (Int 1, [])
  in
  let flat = usum (int 0) (List.rev terms) in
  let _, split =
    List.fold_right
      (fun n (rest, split) -> (O.(rest // sint n), O.(rest % sint n) :: split))
      in_shape (flat, [])
  in
  simplified pm_reshape (Ops.sink split)

(* Simplification orders operands by the numbers of their ranges. So that the
   result depends on the places of the ranges alone, placeholders numbered by
   place stand for them, once a first simplification has put the operands in
   order. *)
let reshape_index in_shape out_shape idxs =
  let idxs = simplify (Ops.sink idxs) in
  let placeholder i r =
    (r, replace r ~arg:(Range { axis_type = Placeholder; axis_id = [ i ] }))
  in
  let placeholders = List.mapi placeholder (Nodes.to_list (ranges idxs)) in
  let held = substitute ~calls:Skip ~pass:Fixed_point idxs placeholders in
  let moved = split_index in_shape out_shape (src held) in
  src
    (substitute ~calls:Skip ~pass:Fixed_point moved
       (List.map (fun (r, p) -> (p, r)) placeholders))

let pad_index in_shape b idxs =
  let shifted (i, n) (start, size) =
    if Sint.equal size n && Sint.equal start (Int 0) then i
    else
      let inside =
        bitwise_and (ge i (sint start)) (lt i (sint Sint.(n + start)))
      in
      (* Simplified on its own, so that the index's selection wraps the new
         validity alone. *)
      valid (sub i (sint start)) (simplified pm_pad inside)
  in
  List.map2 shifted (List.combine idxs in_shape) b

let shrink_index b idxs =
  let shifted i (start, _) =
    if Sint.equal start (Int 0) then i else add i (sint start)
  in
  List.map2 shifted idxs b

let move in_shape m idxs =
  match m with
  | Reshape out_shape -> reshape_index in_shape out_shape idxs
  | Expand added -> List.drop (List.length added) idxs
  | Pad b -> pad_index in_shape b idxs
  | Shrink b -> shrink_index b idxs
  | Permute p -> List.map (List.nth idxs) (Helpers.argsort p)

(* Memos of moved indices: a devectorized kernel moves the same lane index
   through the same movement of many sources, and a reshape simplifies each. A
   key is the source's shape, the movement, as its operation and its sizes in a
   row, and the index. *)
module Moved = Hashtbl.Make (struct
  type t = sint list * (Op.t * sint list) * Ops.t list

  let equal (s, (k, m), i) (s', (k', m'), i') =
    k = k' && equal_shape s s' && equal_shape m m' && List.equal ( == ) i i'

  let hash (s, (k, m), i) =
    let add h n = (h * 31) + n in
    let size h = function
      | Int n -> add h (Hashtbl.hash n)
      | Sym u -> add h (Ops.hash u)
    in
    let sizes = List.fold_left size in
    Hashtbl.hash
      (List.fold_left
         (fun h u -> add h (Ops.hash u))
         (sizes (sizes (Hashtbl.hash k) m) s)
         i)
end)

type memo = Ops.t list Moved.t

let memo () = Moved.create 16

let in_a_row m =
  let pairs = List.concat_map (fun (a, b) -> [ a; b ]) in
  match m with
  | Reshape s -> (Op.Reshape, s)
  | Expand s -> (Op.Expand, s)
  | Pad b -> (Op.Pad, pairs b)
  | Shrink b -> (Op.Shrink, pairs b)
  | Permute p -> (Op.Permute, List.map (fun axis -> Int axis) p)

let apply_movement_op ?memo in_shape m idxs =
  match memo with
  | None -> move in_shape m idxs
  | Some memo -> (
      let key = (in_shape, in_a_row m, idxs) in
      match Moved.find_opt memo key with
      | Some moved -> moved
      | None ->
          let moved = move in_shape m idxs in
          Moved.replace memo key moved;
          moved)

let hold_reads idxs =
  let is_read u = op u = Op.Index && shape_opt u = Some [] in
  let arithmetic =
    toposort ~calls:Skip ~gate:(fun u -> not (is_read u)) (Ops.sink idxs)
  in
  let reads =
    List.concat_map (fun u -> List.filter is_read (src u)) arithmetic
  in
  match dedup_nodes reads with
  | [] -> (idxs, Fun.id)
  | reads ->
      (* A parameter in the ALU address space keeps a weak type, as storage
         cannot. Its slot is below those of arguments, from [0] up, and of
         variables, [-1]. *)
      let hold i u =
        let vmin_vmax = (vmin u, vmax u) and addrspace = Dtype.Alu in
        let held = param_arg ~vmin_vmax ~addrspace ~slot:(-2 - i) (dtype u) in
        (u, v Op.Param ~src:[ size_src None ] ~arg:(Param held))
      in
      let held = List.mapi hold reads in
      let replaced subs us =
        src (substitute ~calls:Skip ~pass:Fixed_point (Ops.sink us) subs)
      in
      (replaced held idxs, replaced (List.map (fun (u, p) -> (p, u)) held))

(* Ranges *)

type fresh = int ref

let fresh () = ref 0

let new_ranges (fresh : fresh) sizes =
  List.map
    (fun size ->
      decr fresh;
      range ~axis_type:Weak size [ !fresh ])
    sizes

(* Leaves alone each node that no range replaced reaches. *)
let pm_reached =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.v ~op:Op.Set.all ~name:"x" ())
          (fun subs m ->
            let rs = ranges (m "x") in
            if Seq.exists (fun r -> Nodes.mem r rs) (Tbl.to_seq_keys subs) then
              None
            else raise Bottom_up_gate);
      ])

let with_ranges u subs =
  substitute ~calls:Skip ~pass:Fixed_point ~extra_pm:pm_reached u subs

let extent rs =
  let times n r =
    if op r = Op.Range then n *. Dtype.Value.to_float (vmax (nth r 0)) else n
  in
  List.fold_left times 1. rs

let moves_with_loop u = List.exists is_loop_range (Nodes.to_list (ranges u))

let in_backedge u =
  List.exists
    (fun r -> Dtype.equal (dtype r) Dtype.Void)
    (Nodes.to_list (ranges u))

let rec digit x =
  match (op x, src x) with
  | Op.Range, _ -> Some x
  | (Op.Div | Op.Mod), [ y; by ] when op by = Op.Const -> (
      let size = Bigint.succ (Dtype.Value.to_z (vmax y)) in
      match value by with
      | `Int c when Bigint.sign c > 0 && Bigint.divisible size c -> digit y
      | _ -> None)
  | _ -> None

(* Stages *)

let is_kept u =
  match arg u with
  | Stage { keep = Whole; addrspace = Global; _ } -> true
  | _ -> false

let is_removable u =
  match arg u with
  | Stage { keep = Removable | Broadcast; addrspace = Global; _ } -> true
  | _ -> false

let rec kernel_boundary u =
  is_kept u
  || has_buffer_identity ~after_ok:true u
  || (List.mem (op u) Op.[ Reshape; After ] && kernel_boundary (nth u 0))

let is_register u = addrspace u = Some Dtype.Reg

let rec runs_inside u =
  match op u with
  | Op.Range -> true
  | Op.Store | Op.End | Op.Backedge -> Nodes.cardinal (ranges u) > 0
  | Op.After -> is_register u || List.exists runs_inside (src u)
  | _ -> false

let run_of_stored u = is_run u && kernel_boundary (nth u 0)

let region v =
  let computed u = not (kernel_boundary u || is_removable u) in
  toposort ~calls:Skip ~gate:computed v

let inline stage idx =
  let value = nth stage 0 and over = List.tl (src stage) in
  let subs =
    List.filter
      (fun (r, i) -> op r = Op.Range && r != i)
      (List.combine over idx)
  in
  gated idx (if subs = [] then value else with_ranges value subs)

let stage_apart ?device:home ?closed fresh u =
  let device = match device u with Some _ as d -> d | None -> home in
  let opts = { device; addrspace = Dtype.Global; keep = Whole } in
  let own =
    match closed with
    | None -> Fun.const true
    | Some closed -> fun r -> List.memq r closed
  in
  match List.filter own (Nodes.to_list (ranges u)) with
  | [] -> index (stage ~opts u [ int 0 ]) [ int 0 ]
  | at ->
      let over = new_ranges fresh (List.map (fun r -> Sym (nth r 0)) at) in
      index (stage ~opts (with_ranges u (List.combine at over)) over) at

let stored_value stage =
  let value = nth stage 0 in
  if is_removable stage && widens value then nth value 0 else value

let compiled_on_its_own c =
  op c = Op.Call && List.mem (op (nth c 0)) Op.[ Sink; Program; Linear ]

let readers nodes =
  let readers = Tbl.create 256 in
  let of_node s = Option.value (Tbl.find_opt readers s) ~default:[] in
  let reads u s = Tbl.replace readers s (u :: of_node s) in
  List.iter
    (fun u -> List.iter (reads u) (dedup_nodes (src_without_body u)))
    nodes;
  of_node

let rebuild ?gate f root =
  let image = Tbl.create 256 in
  let at s = Option.value (Tbl.find_opt image s) ~default:s in
  List.iter
    (fun u -> Tbl.replace image u (f u (replace u ~src:(List.map at (src u)))))
    (toposort ~calls:Skip ?gate root);
  at root
