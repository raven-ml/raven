(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

let unit d = Shape.Sint.equal d (Int 1)

(* A reshape that only adds or drops axes of one element carries its source's
   flags [inner] to its own axes [s] in order: an axis of one element repeats,
   and each other axis is the source's next axis of more than one. [None] for
   any other reshape. *)
let reshaped ss s inner =
  let big l = List.filter (fun d -> not (unit d)) l in
  if not (Ops.equal_shape (big ss) (big s)) then None
  else
    let rest =
      ref (List.filteri (fun i _ -> not (unit (List.nth ss i))) inner)
    in
    let next d =
      if unit d then true
      else
        match !rest with
        | x :: tl ->
            rest := tl;
            x
        | [] -> false
    in
    Some (List.map next s)

let axes u =
  let memo = Ops.Tbl.create 16 in
  let rec axes u =
    match Ops.Tbl.find_opt memo u with
    | Some r -> r
    | None ->
        let r = own u in
        Ops.Tbl.add memo u r;
        r
  and own u =
    let s = Shape.shape u in
    let follow =
      match Ops.op u with
      | Op.Expand | Op.Permute -> (
          match Shape.marg u with
          | Expand front ->
              Some (List.map (fun _ -> true) front @ axes (Ops.nth u 0))
          | Permute perm ->
              let inner = Array.of_list (axes (Ops.nth u 0)) in
              Some (List.map (fun i -> inner.(i)) perm)
          | _ -> None)
      | Op.Reshape ->
          let src = Ops.nth u 0 in
          reshaped (Shape.shape src) s (axes src)
      | op when Op.Set.mem op Op.Set.elementwise ->
          (* An element of an elementwise node reads its operands' elements at
             its own position, and a scalar operand's one element. *)
          let operand x =
            match Shape.shape_opt x with
            | Some [] -> Some (List.map (fun _ -> true) s)
            | Some sx when Ops.equal_shape sx s -> Some (axes x)
            | _ -> None
          in
          List.fold_left
            (fun acc x ->
              match (acc, operand x) with
              | Some a, Some r -> Some (List.map2 ( && ) a r)
              | _ -> None)
            (Some (List.map (fun _ -> true) s))
            (Ops.src u)
      | _ -> None
    in
    let single = List.map unit s in
    match follow with
    | Some f when List.length f = List.length s -> List.map2 ( || ) f single
    | _ -> single
  in
  axes u

let once along u =
  let cut r d =
    match d with
    | Ops.Int n when n <= 1 -> None
    | _ -> if r then Some (Ops.Int 0, Ops.Int 1) else None
  in
  Shape.shrink u (List.map2 cut along (Shape.shape u))
