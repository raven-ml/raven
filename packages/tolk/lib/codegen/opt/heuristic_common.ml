(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
module K = Postrange.Scheduler

let debug () = Setting.value Setting.debug

(* A split the heuristic has checked applies. *)
let split k axis amount target =
  match K.apply_opt k (Opt.Split { axis; amount; target; top = false }) with
  | Ok axes -> axes
  | Error why -> invalid_arg (Lazy.force why)

(* A split that may not apply: whether it did. *)
let try_split k axis amount target =
  Result.is_ok (K.apply_opt k (Opt.Split { axis; amount; target; top = false }))

let divisible s n =
  match known_size s with
  | Some s -> Bigint.(equal (rem s (of_int n)) zero)
  | None -> false

let shape_at k i = List.nth (K.full_shape k) i
let holds = function Sint.Known b -> b | Sint.Cond u -> to_bool u
let size_at k i = Option.get (known_size (shape_at k i))
let idx b = get_idx (nth b 1)
let indexes r b = Nodes.mem r (backward_slice ~calls:Skip (idx b))
let reads r b = Nodes.mem r (backward_slice_with_self ~calls:Skip (idx b))

(* The addresses [k] stores to. *)
let stored_addresses k =
  List.filter_map
    (fun u -> if op u = Op.Store then Some (nth u 0) else None)
    (toposort ~calls:Skip (K.ast k))

let int_literal u = known_size (Sym u)
let rec gcd a b = if b = 0 then a else gcd b (a mod b)

(* The run of [o] along the range [r]: [d] if [o] reads [r] only as [r / d], 1
   otherwise. *)
let run o r =
  let readers =
    List.filter
      (fun u -> List.memq r (src u))
      (Nodes.to_list (backward_slice_with_self ~calls:Skip o))
  in
  let divisor u = if op u = Op.Div then int_literal (nth u 1) else None in
  match List.map divisor readers with
  | Some d :: rest when List.for_all (Option.equal Bigint.equal (Some d)) rest
    ->
      d
  | _ -> Bigint.one

(* The stride of the range [r] in the index [i]: 1 for a term [r], [c] for a
   term [r * c]. *)
let stride r i =
  List.find_map
    (fun t ->
      if t == r then Some Bigint.one
      else if op t = Op.Mul && nth t 0 == r then int_literal (nth t 1)
      else None)
    (split_uop i Op.Add)

(* [n]'s greatest common divisor with the positive [a]. *)
let gcd_with a n = gcd a (Bigint.to_int (Bigint.rem n (Bigint.of_int a)))

(* The ranges of the axes of [k] of a role in [types], reduced if [reduce]. *)
let ranges_of ?reduce k types =
  List.map (List.nth (K.rngs k)) (K.axes_of ?reduce k types)

(* Contractions *)

(* The accesses [u] computes from, outside the reductions it reads. *)
let accesses u =
  List.filter
    (fun x -> op x = Op.Index)
    (toposort ~calls:Skip ~gate:(fun x -> op x <> Op.Reduce) u)

(* Whether [u] reads a reduction that runs in a range of [over]: a sum over
   [over] would compute it again at each of its trips. A reduction that runs in
   none is a value of the outputs alone, as a row's expert that a reduction over
   the experts finds. *)
let reduces_in over u =
  List.exists
    (fun x ->
      op x = Op.Reduce && List.exists (fun c -> Nodes.mem c (ranges x)) over)
    (Nodes.to_list (backward_slice_with_self ~calls:Skip u))

(* Whether the reduce [r] adds products. *)
let sums_product r =
  (match arg r with Reduce { op = Op.Add; _ } -> true | _ -> false)
  && op (nth r 0) = Op.Mul

(* The bytes of the buffers [m]'s accesses read, each once and at its largest
   size, or [None] if one is not a parameter. *)
let read_bytes m =
  let buffers =
    List.fold_left
      (fun acc a -> if List.memq (nth a 0) acc then acc else nth a 0 :: acc)
      [] (accesses m)
  in
  List.fold_left
    (fun acc b ->
      match acc with
      | Some n when op b = Op.Param ->
          Some (n + (Dtype.itemsize (dtype b) * max_numel b))
      | _ -> None)
    (Some 0) buffers

(* [k]'s contraction and the ranges it closes, in the order of [k]'s axes. The
   candidates are its reductions that sum a product of two computations of
   accesses over at least one of [k]'s weak axes, neither operand reading a
   reduction that runs in a range the sum closes. Of these it is the one whose
   operands read the most bytes ([read_bytes]), the memory a stream serves. A
   sum whose bytes are not counted ranks first; of equal ones, the first. A
   weighted sum of 8 experts' outputs, 64 KiB, beside the shared expert's Q8_0
   product of 512 values a row, 1.1 MB, is not the contraction, nor a norm's sum
   of 2048 squares before it. A reduction an operand reads, such as a row's
   expert, comes before it. *)
let contraction k =
  let candidate r =
    if not (sums_product r) then None
    else
      let m = nth r 0 in
      let over =
        List.filter
          (fun u -> List.memq u (List.tl (src r)))
          (ranges_of ~reduce:true k [ Weak ])
      in
      let operand o = accesses o <> [] && not (reduces_in over o) in
      if over <> [] && operand (nth m 0) && operand (nth m 1) then Some (m, over)
      else None
  in
  (* whether [a] bytes rank before [b]: more, or not counted where [b] is *)
  let before a b =
    match (a, b) with
    | None, Some _ -> true
    | Some a, Some b -> a > b
    | _, None -> false
  in
  List.fold_left
    (fun best r ->
      match candidate r with
      | None -> best
      | Some (m, over) -> (
          let bytes = read_bytes m in
          match best with
          | Some (_, b) when not (before bytes b) -> best
          | _ -> Some ((m, over), bytes)))
    None (K.reduceops k)
  |> Option.map fst

let contracted k =
  match contraction k with Some (_, over) -> over | None -> []
