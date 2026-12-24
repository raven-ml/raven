(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let sizes s =
  List.map
    (function
      | Int n -> n | Sym _ -> invalid_arg "a symbolic axis has no lanes")
    s

let rec positions = function
  | [] -> [ [] ]
  | n :: sizes ->
      let tails = positions sizes in
      List.concat_map
        (fun i -> List.map (List.cons i) tails)
        (List.init n Fun.id)

let at u idx = index u (List.map int idx)

let uniform x =
  match src x with
  | s :: rest when shape s = [] -> (
      match op x with
      | Op.Expand -> Some s
      | Op.Stack when List.for_all (( == ) s) rest -> Some s
      | _ -> None)
  | _ -> None

let rec lane_of u =
  match (op u, src u) with
  | Op.Bitcast, [ x ]
    when Dtype.itemsize (dtype x) = Dtype.itemsize (dtype u)
         && Dtype.is_bool (dtype x) = Dtype.is_bool (dtype u) ->
      lane_of x
  | Op.Index, [ v; k ] when max_numel v > 1 && is_literal k ->
      Some (v, Dtype.Value.to_int (vmax k))
  | _ -> None

let permuted lanes sizes order =
  let lanes = Array.of_list lanes in
  let stride axis = Helpers.prod (List.drop (axis + 1) sizes) in
  let strides = List.map stride order in
  let at idx = List.fold_left2 (fun at st i -> at + (st * i)) 0 strides idx in
  List.map
    (fun idx -> lanes.(at idx))
    (positions (List.map (List.nth sizes) order))

let is_shape_changing_bitcast u =
  is Op.Bitcast u && not (List.equal Sint.equal (shape u) (shape (nth u 0)))
