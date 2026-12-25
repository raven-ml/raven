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

(* Memos of moved indices: a devectorized kernel moves the same lane index
   through the same movement of many sources, and a reshape or a pad simplifies
   each. A key is the source's shape, the movement's sizes in a row, two an axis
   for a pad, and the index. *)
module Moved = Hashtbl.Make (struct
  type t = sint list * sint list * Ops.t list

  let equal (s, m, i) (s', m', i') =
    equal_shape s s' && equal_shape m m' && List.equal ( == ) i i'

  let hash (s, m, i) =
    let add h n = (h * 31) + n in
    let size h = function Int n -> add h n | Sym u -> add h (Ops.hash u) in
    let sizes = List.fold_left size in
    Hashtbl.hash
      (List.fold_left (fun h u -> add h (Ops.hash u)) (sizes (sizes 0 m) s) i)
end)

type memo = Ops.t list Moved.t

let memo () = Moved.create 16

(* [move idxs], the index [idxs] moved into [in_shape] by a movement of the
   sizes [sizes], once for each [memo]. *)
let once ?memo move in_shape sizes idxs =
  match memo with
  | None -> move idxs
  | Some memo -> (
      let key = (in_shape, sizes, idxs) in
      match Moved.find_opt memo key with
      | Some moved -> moved
      | None ->
          let moved = move idxs in
          Moved.replace memo key moved;
          moved)

(* The runs of axes that a reshape takes to each other, last first: the sizes of
   a run of the source's axes, and as many elements of the result's axes, each
   its size and its index. Symbolic sizes make one run of all. *)
let runs in_shape out =
  let rec cut p q ins outs ins' outs' =
    match (ins', outs') with
    | [], [] -> [ (ins, outs) ]
    | _ when p = q && not (ins = [] && outs = []) ->
        (ins, outs) :: cut 1 1 [] [] ins' outs'
    | Int n :: rest, _ when p <= q || outs' = [] ->
        cut (p * n) q (Int n :: ins) outs rest outs'
    | _, ((Int n, _) as o) :: rest -> cut p (q * n) ins (o :: outs) ins' rest
    | _ -> raise_notrace Exit
  in
  try cut 1 1 [] [] (List.rev in_shape) (List.rev out)
  with Exit -> [ (in_shape, out) ]

(* The index along each axis of the sizes [sizes] of the element [flat] of their
   row-major order. [flat] is below their product where it is valid, so the
   outermost axis of more than one element has its quotient alone: a remainder
   would fold only where the bounds of [flat] are known, which those of an index
   loaded from storage are not. *)
let rec split_flat flat sizes =
  match sizes with
  | [] -> []
  | Int 1 :: inner -> int 0 :: split_flat flat inner
  | _ :: inner ->
      let along n (rest, split) =
        (O.(rest // sint n), O.(rest % sint n) :: split)
      in
      let outermost, split = List.fold_right along inner (flat, []) in
      outermost :: split

(* The index into [in_shape] of the element that [idxs] names in [out_shape]: in
   each run of axes, flattened in row-major order and split again. Simplifying
   it merges what reshapes of reshapes would stack. *)
let split_index in_shape out_shape idxs =
  let split moved (ins, outs) =
    let _, terms =
      List.fold_right
        (fun (n, i) (stride, terms) ->
          (Sint.(stride * n), mul (sint stride) i :: terms))
        outs (Int 1, [])
    in
    let flat = usum (int 0) (List.rev terms) in
    split_flat flat ins @ moved
  in
  let runs = runs in_shape (List.combine out_shape idxs) in
  src (simplify ~rules:pm_reshape (Ops.sink (List.fold_left split [] runs)))

(* Simplification orders operands by the numbers of their ranges. So that the
   result depends on the places of the ranges alone, placeholders numbered by
   place stand for them, once a first simplification has put the operands in
   order. Indices that differ by their ranges alone are then split once. *)
let reshape_index ?memo in_shape out_shape idxs =
  let idxs = simplify (Ops.sink idxs) in
  let placeholder i r =
    (r, replace r ~arg:(Range { axis_type = Placeholder; axis_id = [ i ] }))
  in
  let placeholders = List.mapi placeholder (Nodes.to_list (ranges idxs)) in
  let held = substitute ~calls:Skip ~pass:Fixed_point idxs placeholders in
  let moved =
    once ?memo (split_index in_shape out_shape) in_shape out_shape (src held)
  in
  src
    (substitute ~calls:Skip ~pass:Fixed_point (Ops.sink moved)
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
      valid (sub i (sint start)) (simplify ~rules:pm_pad inside)
  in
  List.map2 shifted (List.combine idxs in_shape) b

let shrink_index b idxs =
  let shifted i (start, _) =
    if Sint.equal start (Int 0) then i else add i (sint start)
  in
  List.map2 shifted idxs b

let apply_movement_op ?memo in_shape m idxs =
  match m with
  | Reshape out_shape ->
      once ?memo
        (reshape_index ?memo in_shape out_shape)
        in_shape out_shape idxs
  | Pad b ->
      let sizes = List.concat_map (fun (start, n) -> [ start; n ]) b in
      once ?memo (pad_index in_shape b) in_shape sizes idxs
  | Expand added -> List.drop (List.length added) idxs
  | Shrink b -> shrink_index b idxs
  | Permute p -> List.map (List.nth idxs) (Helpers.argsort p)

let hold_reads idxs =
  let is_read u = op u = Op.Index && shape_opt u = Some [] in
  let reads_of i =
    if not (op_in_backward_slice_with_self ~calls:Skip i [ Op.Index ]) then []
    else
      toposort ~calls:Skip ~gate:(fun u -> not (is_read u)) (Ops.sink [ i ])
      |> List.concat_map (fun u -> List.filter is_read (src u))
  in
  match dedup_nodes (List.concat_map reads_of idxs) with
  | [] -> (idxs, Fun.id)
  | reads ->
      let all = Ops.sink idxs in
      let held = hold all (List.map (fun u -> (u, (vmin u, vmax u))) reads) in
      ( src (substitute ~calls:Skip ~pass:Fixed_point all held),
        fun us -> src (release (Ops.sink us) held) )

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
  || ((op u = Op.Reshape || op u = Op.After) && kernel_boundary (nth u 0))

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
  let readers = Tbl.create 64 in
  let reads u s = Tbl.push readers s u in
  List.iter
    (fun u -> List.iter (reads u) (dedup_nodes (src_without_body u)))
    nodes;
  Tbl.listed readers

let rebuild ?gate f root =
  let image = Tbl.create 64 in
  let at s = Option.value (Tbl.find_opt image s) ~default:s in
  List.iter
    (fun u -> Tbl.replace image u (f u (replace u ~src:(List.map at (src u)))))
    (toposort ~calls:Skip ?gate root);
  at root
