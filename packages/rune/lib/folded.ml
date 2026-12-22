(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

type t = Ops.t

(* Constants *)

let movement = function
  | Op.Reshape | Op.Expand | Op.Permute | Op.Shrink -> true
  | _ -> false

(* A scalar literal: a constant of no axis, or a cast of one. *)
let scalar u = Ops.is_literal u && Shape.shape u = [] && not (Ops.is_invalid u)

(* A constant node's elements, as scalar literals: one, or one per index along
   one axis, as a stack of literals gives each of its lanes, the joined parts of
   a complex constant among them. *)
type held = Uniform of t | Lanes of int * t array

let ints dims =
  List.fold_right
    (fun d acc ->
      match (d, acc) with Ops.Int n, Some ns -> Some (n :: ns) | _ -> None)
    dims (Some [])

let product ns = List.fold_left ( * ) 1 ns
let after a ns = product (List.filteri (fun i _ -> i > a) ns)
let on a ls = if Array.length ls = 1 then Uniform ls.(0) else Lanes (a, ls)

(* [moved u h] is the elements of the movement [u] of a node whose elements are
   [h]: the lanes' axis followed to its place in [u]. A reshape keeps it where
   some axis of [u] has its size and the elements after it number as after it in
   the source, so that each element keeps its lane. *)
let moved u = function
  | Uniform _ as h -> Some h
  | Lanes (a, ls) -> (
      let n = Array.length ls in
      match Shape.marg u with
      | Ops.Permute order ->
          Option.map
            (fun (j, _) -> Lanes (j, ls))
            (List.find_opt
               (fun (_, s) -> s = a)
               (List.mapi (fun j s -> (j, s)) order))
      | Ops.Shrink bounds -> (
          match List.nth bounds a with
          | Ops.Int start, Ops.Int size -> Some (on a (Array.sub ls start size))
          | _ -> None)
      | Ops.Expand _ ->
          Some (Lanes (a + Shape.ndim u - Shape.ndim (Ops.nth u 0), ls))
      | Ops.Reshape _ -> (
          match (ints (Shape.shape (Ops.nth u 0)), ints (Shape.shape u)) with
          | Some src, Some dst ->
              let inner = after a src in
              List.find_mapi
                (fun b d ->
                  if d = n && after b dst = inner then Some (Lanes (b, ls))
                  else None)
                dst
          | _ -> None)
      | Ops.Pad _ -> None)

(* [constant u] is the elements of [u] where [u] is a scalar literal, a stack of
   them or a movement of one. *)
let rec constant u =
  match Ops.op u with
  | op when movement op -> (
      match constant (Ops.nth u 0) with None -> None | Some h -> moved u h)
  | Op.Stack ->
      let lane s =
        match constant s with
        | Some (Uniform l) when Dtype.equal (Ops.dtype l) (Ops.dtype u) ->
            Some l
        | _ -> None
      in
      let ls = List.map lane (Ops.src u) in
      if List.mem None ls then None
      else Some (on 0 (Array.of_list (List.filter_map Fun.id ls)))
  | _ when scalar u -> Some (Uniform u)
  | _ -> None

let uniform u = match constant u with Some (Uniform l) -> Some l | _ -> None

(* Exclusions *)

(* The value of the scalar literal [u] as its type holds it. *)
let held u =
  match Dtype.const (Ops.dtype u) (Ops.value u) with
  | #Dtype.value as v -> Some v
  | `Invalid -> None

let value u = Option.bind (uniform u) held

let source_value u i =
  let s = Ops.nth u i in
  if scalar s then held s else None

(* A float converted to an integer type folds only where the type holds its
   truncation. *)
let held_by dt = function
  | `Float f -> (
      Float.is_finite f
      &&
      let t = Bigint.of_float f in
      match (Dtype.min dt, Dtype.max dt) with
      | `Int lo, `Int hi -> Bigint.geq t lo && Bigint.leq t hi
      | _ -> false)
  | _ -> true

(* [kept u] is [true] where the node [u], of a graph of scalars, is left to
   tolk's code generation: see the interface. *)
let kept u =
  let dt = Ops.dtype u in
  match Ops.op u with
  | Op.Exp2 | Op.Log2 | Op.Sin | Op.Pow | Op.Threefry -> true
  | Op.Mulacc -> not (Dtype.equal dt Float32 || Dtype.equal dt Float64)
  | Op.Truncdiv | Op.Truncmod | Op.Div | Op.Mod -> (
      match source_value u 1 with Some (`Int _) -> false | _ -> true)
  | Op.Cast when Dtype.mem dt Dtype.ints -> (
      let s = Ops.nth u 0 in
      if not (Dtype.is_float (Ops.dtype s)) then false
      else
        match source_value u 0 with
        | Some v -> not (held_by dt v)
        | None -> true)
  | Op.Cast | Op.Bitcast -> false
  | op -> not (Ops.is_literal u || Op.Set.mem op Op.Set.alu)

(* Folding *)

(* [rewritten s] is the graph of scalars [s] rewritten by tolk's rules to a
   fixed point, sources first, as {!Ops.graph_rewrite} would, or [None] where it
   holds a node left to code generation, judged on its rewritten sources. A
   graph of an Ops function is a few nodes, too few for that walk's tables to
   pay. *)
let rec rewritten s =
  if scalar s then Some s
  else
    let srcs = List.filter_map rewritten (Ops.src s) in
    if List.compare_lengths srcs (Ops.src s) <> 0 then None
    else
      let u = Ops.replace s ~src:srcs in
      if kept u then None
      else
        match Ops.Pattern_matcher.rewrite Shape.symbolic_simple () u with
        | Some v when v != u -> rewritten v
        | _ -> Some u

(* Memo

   What this domain's lowering has folded: each graph of scalars to its
   rewriting, and each value to its last moved node. A lowering folds the same
   few over and over: a lgamma's series terms and a Newton step's over the same
   literals, the same truth's byte in every comparison. A graph is hash-consed,
   so its node is the key: its operations, types and literals' bits. *)

type memo = {
  rewritings : Ops.t option Ops.Tbl.t;
  moved : (Ops.sint list * Ops.t) Ops.Tbl.t;
}

let memo : memo option Domain.DLS.key = Domain.DLS.new_key (fun () -> None)

let memoised f =
  match Domain.DLS.get memo with
  | Some _ -> f ()
  | None ->
      let m = { rewritings = Ops.Tbl.create 16; moved = Ops.Tbl.create 16 } in
      Domain.DLS.set memo (Some m);
      Fun.protect ~finally:(fun () -> Domain.DLS.set memo None) f

let rewriting s =
  match Domain.DLS.get memo with
  | None -> rewritten s
  | Some m -> (
      match Ops.Tbl.find_opt m.rewritings s with
      | Some r -> r
      | None ->
          let r = rewritten s in
          Ops.Tbl.add m.rewritings s r;
          r)

(* The scalar [v] at [dims]. *)
let moved v dims =
  let at () =
    Shape.expand (Shape.reshape v (List.map (fun _ -> Ops.Int 1) dims)) dims
  in
  match Domain.DLS.get memo with
  | None -> at ()
  | Some m -> (
      match Ops.Tbl.find_opt m.moved v with
      | Some (d, u) when Ops.equal_shape d dims -> u
      | _ ->
          let u = at () in
          Ops.Tbl.replace m.moved v (dims, u);
          u)

(* The shape of operands of one shape. *)
let common = function
  | [] -> None
  | a :: rest ->
      let s = Shape.shape a in
      if List.for_all (fun b -> Ops.equal_shape (Shape.shape b) s) rest then
        Some s
      else None

(* [fold build args] is [build args], or where every operand is a constant its
   value moved to its shape: [build] of the operands' scalar literals, a graph
   of scalars that tolk's own rules fold to the value its code generation would
   give [build args]. *)
let fold build args =
  let ls = List.filter_map uniform args in
  let folded =
    if List.compare_lengths ls args <> 0 then None
    else
      match (common args, rewriting (build ls)) with
      | Some dims, Some v when scalar v -> Some (dims, v)
      | _ -> None
  in
  match folded with None -> build args | Some (dims, v) -> moved v dims

(* Whether [u] is other than {!uniform}. An operation folds only where no
   operand varies, and most operands of a lowering do: their operation is built
   at once, without {!fold}'s lists and closure. *)
let varies u = Option.is_none (uniform u)

let unary f x =
  if varies x then f x
  else fold (function [ x ] -> f x | _ -> assert false) [ x ]

let binary f x y =
  if varies x || varies y then f x y
  else fold (function [ x; y ] -> f x y | _ -> assert false) [ x; y ]

let ternary f x y z =
  if varies x || varies y || varies z then f x y z
  else fold (function [ x; y; z ] -> f x y z | _ -> assert false) [ x; y; z ]

(* Elementwise *)

let alu x op rest =
  if varies x || List.exists varies rest then Ops.alu x op rest
  else
    fold
      (function x :: rest -> Ops.alu x op rest | [] -> assert false)
      (x :: rest)

let cast x dt =
  if varies x then Ops.cast x dt else unary (fun x -> Ops.cast x dt) x

(* A bitcast to a type of another size reads its source's last axis, which a
   scalar literal lacks. *)
let bitcast x dt =
  if varies x || Dtype.itemsize (Ops.dtype x) <> Dtype.itemsize dt then
    Ops.bitcast x dt
  else unary (fun x -> Ops.bitcast x dt) x

let add = binary Ops.add
let mul = binary Ops.mul
let lt = binary Ops.lt
let eq = binary Ops.eq
let maximum = binary Ops.maximum
let bitwise_and = binary Ops.bitwise_and
let bitwise_or = binary Ops.bitwise_or
let bitwise_xor = binary Ops.bitwise_xor
let shl = binary Ops.shl
let shr = binary Ops.shr
let reciprocal = unary Ops.reciprocal
let trunc = unary Ops.trunc
let sqrt = unary Ops.sqrt
let exp2 = unary Ops.exp2
let log2 = unary Ops.log2
let sub = binary Ops.sub
let neg = unary Ops.neg

let div ?rounding x y =
  if varies x || varies y then Ops.div ?rounding x y
  else binary (Ops.div ?rounding) x y

let mod_ = binary Ops.mod_
let fmod = binary Ops.fmod
let floor = unary Ops.floor
let pow = binary Ops.pow
let gt = binary Ops.gt
let le = binary Ops.le
let ge = binary Ops.ge
let ne = binary Ops.ne
let logical_not = unary Ops.logical_not
let bitwise_not = unary Ops.bitwise_not
let where = ternary Ops.where
let minimum = binary Ops.minimum

module O = struct
  let int = Ops.O.int
  let float = Ops.O.float
  let bool = Ops.O.bool
  let ( + ) = add
  let ( - ) = sub
  let ( * ) = mul
  let ( / ) x y = div x y
  let ( // ) = binary Ops.O.( // )
  let ( % ) = mod_
  let ( ~- ) = neg
  let ( < ) = lt
  let ( > ) = gt
  let ( <= ) = le
  let ( >= ) = ge
  let ( <> ) = ne
  let ( land ) = bitwise_and
  let ( lor ) = bitwise_or
  let ( lxor ) = bitwise_xor
  let lnot = bitwise_not
  let ( lsl ) = shl
  let ( lsr ) = shr
end
