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

(* The types moved by the trips of [r], which the store [st] takes alone, or
   [None] if it cannot take several at once. *)
let moved r st =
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
  let stored = storage_base (nth at 0) in
  let is_loaded u =
    u == at
    ||
    match place u with
    | Some buf -> storage_base buf != stored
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
  | [ at; value ]
    when Option.is_some (place at) && Shape.max_numel value = 1 && takes value
    ->
      let types = Tbl.fold (fun u () ts -> dtype u :: ts) arithmetic [] in
      Some (dtype (nth at 0) :: dtype value :: types)
  | _ -> None

let take (ren : Renderer.t) sink =
  let lanes_of bytes u =
    match src u with
    | [ st; r ]
      when op st = Op.Store && op r = Op.Range && axis_type r = Axis_type.Loop
      -> (
        let in_lanes x = axis_type x = Axis_type.Upcast in
        let inside = Nodes.to_list (ranges st) in
        match Option.map Bigint.to_int (Shape.known_size (Sym (nth r 0))) with
        | Some n when not (List.exists in_lanes inside) ->
            let widest ts =
              List.fold_left (fun w t -> max w (Dtype.itemsize t)) 1 ts
            in
            let lanes = Option.map (fun ts -> bytes / widest ts) (moved r st) in
            Option.bind lanes (fun lanes ->
                if 1 < lanes && lanes < n then Some (st, r, n, lanes) else None)
        | _ -> None)
    | _ -> None
  in
  (* Another loop may close [r] too, in vectors of other lanes: the lanes are in
     the names of the ranges made. *)
  let in_vectors (st, r, n, lanes) =
    let axis ?axis_type k trips =
      let id = axis_id r @ [ lanes; k ] in
      range ?axis_type ~dtype:(dtype r) (Int trips) id
    in
    let loop at ranges =
      end_ (substitute ~calls:Skip ~pass:Fixed_point st [ (r, at) ]) ranges
    in
    let vector = axis 0 (n / lanes) and lane = axis ~axis_type:Upcast 1 lanes in
    let whole = loop O.((vector * int lanes) + lane) [ lane; vector ] in
    let left = n mod lanes in
    if left = 0 then whole
    else
      let rest = axis 2 left and kept = n - left in
      group [ whole; loop O.(int kept + rest) [ rest ] ]
  in
  let emulates =
    List.exists
      (fun u -> Decomp_dtype.emulates ren (dtype u))
      (toposort ~calls:Skip sink)
  in
  match ren.registers with
  | Some { bytes; _ } when Renderer.fills_vectors ren && not emulates ->
      let loop u = Option.map (fun l -> (u, in_vectors l)) (lanes_of bytes u) in
      substitute ~calls:Skip ~pass:Fixed_point sink
        (List.filter_map loop (toposort ~calls:Skip sink))
  | _ -> sink
