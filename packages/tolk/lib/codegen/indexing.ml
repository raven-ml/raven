(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let sint = sint_to_uop

let is_gather u =
  op u = Op.Index && List.exists (fun i -> ndim i > 0) (List.tl (src u))

(* A tree of selections on the bits of [r0], the most significant first. *)
let rec stack_select r0 srcs =
  match srcs with
  | [] -> invalid_arg "stack_select: no lanes"
  | [ x ] -> x
  | _ ->
      let n = List.length srcs in
      let half = 1 lsl (Bigint.numbits (Bigint.of_int (n - 1)) - 1) in
      let lo = List.filteri (fun i _ -> i < half) srcs
      and hi = List.filteri (fun i _ -> i >= half) srcs in
      where
        (lt (mod_ r0 (int (2 * half))) (int half))
        (stack_select r0 lo) (stack_select r0 hi)

(* Movements *)

let apply_reshape in_shape out_shape urngs =
  let _, axes_in =
    List.fold_left2
      (fun (acc, axes) s r -> (Sint.(acc * s), mul (sint acc) r :: axes))
      (Int 1, []) (List.rev out_shape)
      (List.rev (src urngs))
  in
  let combined = usum (int 0) (List.rev axes_in) in
  let _, axes_out =
    List.fold_left
      (fun (c, axes) s -> (O.(c // sint s), O.(c % sint s) :: axes))
      (combined, []) (List.rev in_shape)
  in
  (* Simplifying merges what reshapes of reshapes would otherwise stack. *)
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() (Ops.sink axes_out)
    (After_sources
       (Pattern_matcher.concat
          Symbolic.[ symbolic; pm_simplify_valid; pm_drop_and_clauses ]))

let pad_valid = Pattern_matcher.concat Symbolic.[ symbolic; pm_simplify_valid ]

(* Memos of movements on indices: a devectorized kernel moves the same lane
   index through the same movement of many sources, and the reshape of an index
   is a symbolic simplification. Keys compare nodes by [==], as hash-consing
   allows. *)
module Moved = Hashtbl.Make (struct
  type t = sint list * movement * Ops.t list

  let equal_pair (a, b) (c, d) = equal_sint a c && equal_sint b d

  let equal_movement m0 m1 =
    match (m0, m1) with
    | Reshape a, Reshape b | Expand a, Expand b -> equal_shape a b
    | Pad a, Pad b | Shrink a, Shrink b -> List.equal equal_pair a b
    | Permute a, Permute b -> List.equal Int.equal a b
    | _ -> false

  let equal (s0, m0, r0) (s1, m1, r1) =
    equal_shape s0 s1 && equal_movement m0 m1 && List.equal ( == ) r0 r1

  let hash_sint = function Int n -> Hashtbl.hash n | Sym u -> Ops.hash u
  let hash_sints h l = List.fold_left (fun h s -> (h * 31) + hash_sint s) h l

  let hash_pairs h l =
    List.fold_left
      (fun h (a, b) -> (((h * 31) + hash_sint a) * 31) + hash_sint b)
      h l

  let hash (s, m, r) =
    let h =
      match m with
      | Reshape a -> hash_sints 1 a
      | Expand a -> hash_sints 2 a
      | Pad a -> hash_pairs 3 a
      | Shrink a -> hash_pairs 4 a
      | Permute a -> List.fold_left (fun h p -> (h * 31) + p) 5 a
    in
    let h = hash_sints h s in
    Hashtbl.hash (List.fold_left (fun h u -> (h * 31) + Ops.hash u) h r)
end)

type memo = Ops.t list Moved.t

let memo () = Moved.create 16

let move in_shape m rngs =
  match m with
  | Shrink b ->
      List.map2
        (fun a (off, _) ->
          if Sint.equal off (Int 0) then a else add a (sint off))
        rngs b
  | Permute p -> List.map (List.nth rngs) (Helpers.argsort p)
  | Expand added -> List.drop (List.length added) rngs
  | Pad b ->
      (* The validity is simplified on its own, so that the pad's selection
         wraps the new validity alone. *)
      List.map2
        (fun (r, sh) (off, sz) ->
          if Sint.equal sz sh && Sint.equal off (Int 0) then r
          else
            let inside =
              bitwise_and (ge r (sint off)) (lt r (sint Sint.(sh + off)))
            in
            valid
              (sub r (sint off))
              (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() inside
                 (After_sources pad_valid)))
        (List.combine rngs in_shape)
        b
  | Reshape out_shape ->
      (* Simplifying first puts the ranges in their canonical order. *)
      let sink = simplify (Ops.sink rngs) in
      let sub_array =
        List.mapi
          (fun i r ->
            ( r,
              replace r
                ~arg:
                  (Range { axis_type = Axis_type.Placeholder; axis_id = [ i ] })
            ))
          (Nodes.to_list (ranges sink))
      in
      let reshaped =
        apply_reshape in_shape out_shape
          (substitute ~calls:Skip ~pass:Fixed_point sink sub_array)
      in
      src
        (substitute ~calls:Skip ~pass:Fixed_point reshaped
           (List.map (fun (r, p) -> (p, r)) sub_array))

let apply_movement_op ?memo in_shape m rngs =
  match memo with
  | None -> move in_shape m rngs
  | Some memo -> (
      let key = (in_shape, m, rngs) in
      match Moved.find_opt memo key with
      | Some moved -> moved
      | None ->
          let moved = move in_shape m rngs in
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
      (* No storage, so of a weak type where the read is of one. *)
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

let extent rs =
  let size n r =
    if op r <> Op.Range then n else n *. Dtype.Value.to_float (vmax (nth r 0))
  in
  List.fold_left size 1. rs

let moves_with_loop u =
  List.exists
    (fun r -> Axis_type.equal (axis_type r) Axis_type.Loop)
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

let gated idx x =
  match List.filter (fun g -> g != bool true) (List.map get_valid idx) with
  | [] -> x
  | g :: gs ->
      where (uprod g gs) x (const (Dtype.const (dtype x) (`Int Bigint.zero)))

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

let region v =
  toposort ~calls:Skip
    ~gate:(fun u -> not (kernel_boundary u || is_removable u))
    v

let run_of_stored u = is_run u && kernel_boundary (nth u 0)

(* [u] with [subs] in the nodes whose ranges they replace: the others are shared
   as they are. *)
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

let inline stage idx =
  let value = nth stage 0 in
  let subs =
    List.filter
      (fun (r, i) -> op r = Op.Range && r != i)
      (List.combine (List.tl (src stage)) idx)
  in
  gated idx (if subs = [] then value else with_ranges value subs)

let stage_apart ?device:home fresh u =
  let device = match device u with Some _ as d -> d | None -> home in
  let over = Nodes.to_list (ranges u) in
  let rs = new_ranges fresh (List.map (fun r -> Sym (nth r 0)) over) in
  let opts = { device; addrspace = Dtype.Global; keep = Whole } in
  let value = with_ranges u (List.combine over rs) in
  match over with
  | [] -> index (stage ~opts value [ int 0 ]) [ int 0 ]
  | _ -> index (stage ~opts value rs) over

let stored_value st =
  let value = nth st 0 in
  if is_removable st && widens value then nth value 0 else value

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
