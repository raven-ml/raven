(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let rule = Pattern_matcher.rule

(* [List.map f l], if [f] is [Some] on each element. *)
let rec all f = function
  | [] -> Some []
  | x :: rest ->
      Option.bind (f x) (fun y -> Option.map (List.cons y) (all f rest))

(* The types whose elementwise operations are computed on vectors, and the most
   lanes of one. *)
type t = { dtypes : Dtype.t list; lanes : int }

(* Weak types are those of addresses, which are computed lane by lane. *)
let v (ren : Renderer.t) =
  let dtypes =
    if ren.vector_lanes <= 1 then []
    else
      let emulated = Decomp_dtype.emulates ren in
      List.filter (fun dt -> not (emulated dt)) (Renderer.supported_dtypes ren)
  in
  { dtypes; lanes = ren.vector_lanes }

(* Operands *)

(* The scalar every lane of [x] holds, if [x] expands one. *)
let splat x =
  if is Op.Expand x && shape (nth x 0) = [] then Some (nth x 0) else None

(* The lanes [x] holds in the flat order of its shape, if it is a view of values
   that move into a vector as a literal, memory or registers do: constants,
   loads, an accumulator's in register memory among them, lanes of vectors and
   elementwise operations, whose lanes are their own, through reshapes,
   expansions, which repeat their source's lanes, permutations and stacks.
   [Codegen.index_lanes] walks the same views but stacks, and indexes whatever
   they show, where these lanes are [None] for a value that does not move into a
   vector. *)
let rec lanes_of x =
  match (op x, shape x) with
  | _, [] when is_literal x || is Op.Load x || is Op.Index x -> Some [ x ]
  | _, [] -> None
  | Op.Reshape, _ -> lanes_of (nth x 0)
  | Op.Stack, _ -> Option.map List.concat (all lanes_of (src x))
  | Op.Expand, _ -> (
      match marg x with
      | Expand front when all_known front ->
          let copies = Helpers.prod (Lanes.sizes front) in
          let repeated l = List.concat (List.init copies (fun _ -> l)) in
          Option.map repeated (lanes_of (nth x 0))
      | _ -> None)
  | Op.Permute, _ ->
      let permuted l =
        Lanes.permuted l (Lanes.sizes (shape (nth x 0))) (permute_arg x)
      in
      Option.map permuted (lanes_of (nth x 0))
  | _, [ Int n ] when is_elementwise x ->
      Some (List.init n (fun k -> Lanes.at x [ k ]))
  | _ -> None

(* The vector [x] is of [n] lanes in the flat order of its shape, if it holds
   them in order, through reshapes: an elementwise operation of [n] lanes, or a
   stack of [n] lanes of values that move into a vector ([lanes_of]). A load
   fills every lane that reads it, and a lane of a computed vector any lanes
   that read it, through a broadcast or a permutation: the vector is put
   together by a shuffle. A stack of lanes computed apart would be put together
   lane by lane. *)
let rec in_order n x =
  if is Op.Reshape x then in_order n (nth x 0)
  else if is_elementwise x && equal_shape (shape x) [ Int n ] then Some x
  else
    match lanes_of x with
    | Some l when List.compare_length_with l n = 0 ->
        if is Op.Stack x && List.equal ( == ) l (src x) then Some x
        else Some (stack l)
    | _ -> None

(* What an operation of [n] lanes on vectors reads its source [x] as: the scalar
   every lane reads, the invalid value among them, or the vector of its lanes in
   order. *)
let operand vs n x =
  if is_invalid (base x) then Some (base x)
  else
    match splat x with
    | Some c -> Some c
    | None when Dtype.mem (dtype x) vs.dtypes -> in_order n x
    | None -> None

let is_scalar x = shape x = []

(* Whether an operation of [n] lanes on [operands] computes each lane once. A
   lane of a vector operation is its own, and a lane of a stack is its element:
   where a load fills several lanes and every other operand repeats them too,
   the lanes repeat, and computed apart each is computed once. So they do where
   every operand is a scalar. *)
let distinct_lanes n operands =
  let vectors = List.filter (fun x -> not (is_scalar x)) operands in
  List.exists (fun v -> not (is Op.Stack v)) vectors
  ||
  let lanes = Array.init n (fun i -> List.map (fun v -> nth v i) vectors) in
  let rec distinct i j =
    if i >= n then true
    else if j >= n then distinct (i + 1) (i + 2)
    else if List.equal ( == ) lanes.(i) lanes.(j) then false
    else distinct i (j + 1)
  in
  distinct 0 1

(* Operations *)

(* The widths of the vectors [n] lanes split into, more than [lanes]: vectors of
   [lanes] and a last of the rest. A rest of one lane would be computed apart,
   which made Clang's loop strength reduction take seconds: the last [lanes + 1]
   lanes are two vectors instead. *)
let split_widths lanes n =
  let k = n / lanes and r = n mod lanes in
  let whole k = List.init k (fun _ -> lanes) in
  if r = 1 then whole (k - 1) @ [ (lanes / 2) + 1; lanes - (lanes / 2) ]
  else if r = 0 then whole k
  else whole k @ [ r ]

(* The [w] lanes from lane [a] of the operand [x], a vector, or a scalar, which
   every lane reads. *)
let lanes_at x a w =
  if is_scalar x then x
  else
    let lane k =
      if is Op.Stack x then nth x (a + k) else Lanes.at x [ a + k ]
    in
    stack (List.init w lane)

(* The operation [b] of [n] lanes on [operands], in the vectors of [split_widths
   lanes n], as the stack of their lanes. *)
let split_lanes lanes b operands n =
  let chunk a w =
    let c = replace b ~src:(List.map (fun x -> lanes_at x a w) operands) in
    (a + w, List.init w (fun k -> Lanes.at c [ k ]))
  in
  let _, chunks = List.fold_left_map chunk 0 (split_widths lanes n) in
  stack (List.concat chunks)

(* A source of lanes computed apart would be put together lane by lane, and
   lanes that repeat are computed once each apart. An operation of more than
   [vs.lanes] lanes is computed in vectors of them: Clang's time grows faster
   than the lanes of the vectors it puts together. *)
let operation vs b =
  if not (is_elementwise b && Dtype.mem (dtype b) vs.dtypes) then None
  else
    let n = Helpers.prod (Lanes.sizes (shape b)) in
    match all (operand vs n) (src b) with
    | Some operands when n > 1 && distinct_lanes n operands ->
        let flat =
          if n > vs.lanes then split_lanes vs.lanes b operands n
          else replace b ~src:operands
        in
        Some (reshape flat (shape b))
    | _ -> None

(* Addresses *)

(* The address [e] with each lane it reads of an elementwise operation on
   vectors computed as the operation on its sources' lanes. *)
let address e =
  let memo = Tbl.create 16 in
  let rec go u =
    match Tbl.find_opt memo u with
    | Some r -> r
    | None ->
        let r = computed u in
        Tbl.replace memo u r;
        r
  and computed u =
    match src u with
    | [ v; k ]
      when is Op.Index u && is Op.Const k && is_elementwise v
           && not (is_scalar v) ->
        let lane x =
          if is_invalid (base x) then base x
          else if is_scalar x then x
          else index x [ k ]
        in
        go (replace v ~src:(List.map lane (src v)))
    | srcs when is_elementwise u -> replace u ~src:(List.map go srcs)
    | _ -> u
  in
  go e

let index vs b i =
  match shape i with
  | [ Int n ] when is_elementwise i ->
      let lane k = address (Lanes.at i [ k ]) in
      Some (index b [ stack (List.init n lane) ])
  | [] when vs.dtypes <> [] ->
      let a = address i in
      if a == i then None else Some (index b [ a ])
  | _ -> None

(* Constants *)

(* The boolean a constant is, if it is one. *)
let boolean u =
  let c = if is Op.Cast u then nth u 0 else u in
  if not (is Op.Const c) then None
  else match value c with `Bool b -> Some b | _ -> None

(* The selection [w] between [a] and [b] by the constants [picks], a lane each.
   A picked constant may be a bare weak literal, whose type the selection
   derived from its other branch ({!Uop_weak}): it takes the selection's type,
   which a stack of lanes does not derive, so that a bitcast of the stack reads
   lanes of that width and not of the literal's default int32. *)
let picked w a b picks =
  let lane i pick =
    let y = if pick then a else b in
    if is_scalar y then y else Lanes.at y [ i ]
  in
  Uop_weak.commit_weak_consts
    (stack (List.mapi lane picks))
    (if weak w then None else Some (dtype w))

(* The elementwise operation [x] with each scalar it reads in every lane read as
   the scalar. *)
let on_scalars x =
  if not (List.exists (fun s -> Option.is_some (splat s)) (src x)) then None
  else
    let scalar s = Option.value (splat s) ~default:s in
    let x' = replace x ~src:(List.map scalar (src x)) in
    Some (if is_scalar x' then mop x' (Expand (shape x)) else x')

let pm_constants =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op ~name:"w" Op.Where) (fun m ->
            let w = m "w" in
            match src w with
            | [ c; a; b ] when is Op.Stack c ->
                Option.map (picked w a b) (all boolean (src c))
            | _ -> None);
        rule (Upat.v ~op:Op.Set.elementwise ~name:"x" ()) (fun m ->
            on_scalars (m "x"));
        rule
          (Upat.op Op.Index ~src:[ Upat.var "x"; Upat.wild ])
          (fun m -> splat (m "x"));
      ])
