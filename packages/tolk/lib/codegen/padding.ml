(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let idle ?(unwritten = Fun.const None) sink x ~inside =
  let nodes = toposort ~calls:Skip sink in
  let reads u = Nodes.mem x (ranges u) in
  let gate u =
    let i = nth u 1 in
    replace u ~src:[ nth u 0; valid (get_idx i) O.(inside land get_valid i) ]
  in
  let written =
    List.filter_map
      (fun u -> if is Op.Store u then Some (nth u 0) else None)
      nodes
  in
  (* What [u] is where the padding's trips have nothing to do. *)
  let idled u =
    match (op u, src u) with
    | Op.Reduce, value :: closed when List.memq x closed ->
        let combine, _ = reduce_arg u in
        let dtype = dtype u in
        let identity = const ~dtype (identity_element combine dtype) in
        Some (with_first u (where inside value identity))
    | Op.Index, [ _; i ] when reads i -> (
        match if List.memq u written then None else unwritten u with
        | Some _ as by -> by
        | None -> Some (gate u))
    (* The store's index alone: another reader of the same one may stand outside
       the loop. *)
    | Op.Store, i :: _ when is Op.Index i && reads u ->
        Some (with_first u (gate i))
    | Op.Backedge, [ body; loop; cond ] when reads u ->
        Some (replace u ~src:[ body; loop; O.(inside land cond) ])
    | _ -> None
  in
  let has_no_gate u =
    match (op u, src u) with
    | Op.Barrier, _ -> false
    | Op.Store, i :: _ when is Op.Index i -> false
    | o, _ -> Op.Set.mem o Op.Set.effectful && reads u
  in
  match List.find_opt has_no_gate nodes with
  | Some u -> Error u
  | None ->
      let pair u = Option.map (fun by -> (u, by)) (idled u) in
      (* An idle store or reduction holds others, which idle in it. *)
      let idle = List.filter_map pair nodes in
      Ok (substitute ~calls:Skip ~pass:Fixed_point sink idle)
