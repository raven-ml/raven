(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Whether the index [i] is [r] and terms that [varies] does not hold of. *)
let consecutive ~varies r i =
  match List.filter varies (split_uop i Op.Add) with
  | [ t ] -> t == r
  | _ -> false

(* The types moved by the trips of [r], which the store [st] takes, or [None] if
   it cannot take several at once. [written] is the storage that the stores of
   the loop write. *)
let moved ~written r st =
  let varying =
    let held = Tbl.create 16 in
    let add u =
      if u == r || List.exists (Tbl.mem held) (src u) then Tbl.replace held u ()
    in
    List.iter add (toposort ~calls:Skip st);
    held
  in
  let varies = Tbl.mem varying in
  let place u =
    match src u with
    | [ buf; i ] when (not (varies buf)) && consecutive ~varies r i -> Some buf
    | _ -> None
  in
  let at = nth st 0 in
  let is_loaded u =
    u == at
    ||
    match place u with
    | Some buf -> (
        match Uniform.storages buf with
        | [] -> false
        | read -> not (List.exists (fun b -> List.memq b written) read))
    | None -> false
  in
  let arithmetic = Tbl.create 16 in
  let rec takes u =
    (not (varies u))
    || Tbl.mem arithmetic u
    ||
    let ok =
      match op u with
      | Op.Load -> List.compare_length_with (src u) 1 = 0 && is_loaded (nth u 0)
      | Op.Index -> is_loaded u
      | _ -> is_elementwise u && List.for_all takes (src u)
    in
    if ok then Tbl.replace arithmetic u ();
    ok
  in
  match src st with
  (* A third source is a gate: lanes of which some store need a masked store. *)
  | [ at; value ]
    when Option.is_some (place at) && Shape.max_numel value = 1 && takes value
    ->
      let types = Tbl.fold (fun u () ts -> dtype u :: ts) arithmetic [] in
      Some (dtype (nth at 0) :: dtype value :: types)
  | _ -> None

let effects body = if is_group body then List.tl (src body) else [ body ]

(* The types that the trips of [r] move, if [stores], which it closes, can all
   take several at once. Two that write one storage cannot: where trip [r]
   stores [a[r]], then [a[r + 1]], trip [r + 1] stores over the second. *)
let all_moved r stores =
  let storages = List.map (fun st -> Uniform.storages (nth st 0)) stores in
  let written = List.concat storages in
  let types = List.map (moved ~written r) stores in
  let distinct = Helpers.dedup (module Ops) written in
  if
    List.exists List.is_empty storages
    || List.exists Option.is_none types
    || List.compare_lengths written distinct <> 0
  then None
  else Some (List.concat_map Option.get types)

(* A loop to run in vectors: the ranges its end closes, [r] the innermost and
   the others [around] it. *)
type loop = { body : t; r : t; around : t list; trips : int; lanes : int }

(* The loop that [u] ends, if it can run in vectors of [bytes]. One whose trips
   threads may share, as [can_split] tells, stays whole. *)
let vector_loop ~can_split bytes u =
  let in_lanes x = axis_type x = Axis_type.Upcast in
  let is_free r =
    match axis_type r with
    | Axis_type.Loop -> true
    | Weak -> not (can_split r)
    | _ -> false
  in
  match if op u = Op.End then closed_ranges u else [] with
  | r :: around when is_free r -> (
      let body = nth u 0 in
      let stores = effects body in
      let trips = Shape.known_size (Sym (nth r 0)) in
      match Option.map Bigint.to_int trips with
      | Some trips
        when stores <> []
             && List.for_all (is Op.Store) stores
             && not (List.exists in_lanes (Nodes.to_list (ranges body))) ->
          let widest = List.fold_left (fun w t -> max w (Dtype.itemsize t)) 1 in
          Option.bind (all_moved r stores) (fun types ->
              let lanes = bytes / widest types in
              if lanes > 1 && lanes <= trips then
                Some { body; r; around; trips; lanes }
              else None)
      | _ -> None)
  | _ -> None

(* [l] by vectors, then the trips they leave by one, within the ranges around
   it. Another loop may close [l.r] too, in vectors of other lanes: the lanes
   are in the names of the ranges made. *)
let in_vectors { body; r; around; trips; lanes } =
  let axis ?(axis_type = axis_type r) k n =
    range ~axis_type ~dtype:(dtype r) (Int n) (axis_id r @ [ lanes; k ])
  in
  let body_at i = at_trip body [ (r, i) ] in
  let vector = axis 0 (trips / lanes) in
  let lane = axis ~axis_type:Axis_type.Upcast 1 lanes in
  let whole = end_ (body_at O.((vector * int lanes) + lane)) [ lane; vector ] in
  let left = trips mod lanes in
  let both =
    if left = 0 then whole
    else
      let rest = axis 2 left and kept = trips - left in
      let body = body_at O.(int kept + rest) in
      (* Where the loop updates what it writes, each of the two reads storage
         that the other writes, and nothing else says which runs first. *)
      let after_whole st =
        let at = nth st 0 in
        (at, at_storage (fun s -> after s [ whole ]) at)
      in
      let body =
        substitute ~calls:Skip ~pass:Once body
          (List.map after_whole (effects body))
      in
      group [ whole; end_ body [ rest ] ]
  in
  if around = [] then both else end_ both around

(* The loops of [sink] to run in vectors, each with its end. *)
let loops (ren : Renderer.t) sink =
  match ren.registers with
  | Some { bytes; _ }
    when Renderer.fills_vectors ren && not (Setting.value Setting.noopt) ->
      let nodes = toposort ~calls:Skip sink in
      let emulated = Decomp_dtype.emulates ren in
      if List.exists (fun u -> emulated (dtype u)) nodes then []
      else
        let can_split = Blocks.can_split nodes in
        let loop u =
          Option.map (fun l -> (u, l)) (vector_loop ~can_split bytes u)
        in
        List.filter_map loop nodes
  | _ -> []

(* The optimisations see effects pinned to their ranges, and [take] bare
   ones. *)
let takes_within ren sink axis =
  let sink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink
      (After_sources Simplify.pm_unpin_effects)
  in
  let within (_, { body; r; _ }) = r != axis && Nodes.mem axis (ranges body) in
  List.exists within (loops ren sink)

let take ren sink =
  match loops ren sink with
  | [] -> sink
  | loops ->
      let vectors (u, l) = (u, in_vectors l) in
      substitute ~calls:Skip ~pass:Fixed_point sink (List.map vectors loops)
