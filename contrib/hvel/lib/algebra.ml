(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

(* Basis vectors *)

type basis_vector = E of int | Infinity | Origin
type basis = basis_vector list list

(* The inner product of two basis vectors, the one statement of the metric. *)
let dot u v =
  match (u, v) with
  | E i, E j when i = j -> if i > 0 then 1. else -1.
  | Infinity, Origin | Origin, Infinity -> -1.
  | _ -> 0.

(* The [e]s by index, then infinity, then the origin. *)
let compare_vectors u v =
  match (u, v) with
  | E i, E j -> Int.compare i j
  | E _, _ -> -1
  | _, E _ -> 1
  | _ -> Stdlib.compare u v

let pp_vector ppf = function
  | E i when i < 0 -> Format.fprintf ppf "e(%d)" i
  | E i -> Format.fprintf ppf "e%d" i
  | Infinity -> Format.pp_print_string ppf "infinity"
  | Origin -> Format.pp_print_string ppf "origin"

(* Blades *)

(* A blade is the outer product of the basis vectors of a list. The keys of
   [Blades] are increasing, so each blade has one key, up to its sign. Shorter
   blades come first. *)
module Blades = Map.Make (struct
  type t = basis_vector list

  let compare a b =
    match List.compare_lengths a b with
    | 0 -> List.compare compare_vectors a b
    | c -> c
end)

let pp_blade ppf = function
  | [] -> Format.pp_print_string ppf "1"
  | b ->
      let pp_sep ppf () = Format.pp_print_char ppf '^' in
      Format.pp_print_list ~pp_sep pp_vector ppf b

(* [prepend s u b] is [s (u ∧ b)] as a sign and a key, [None] if [b] holds [u].
   Each vector that [u] passes changes the sign. *)
let rec prepend s u = function
  | [] -> Some (s, [ u ])
  | v :: rest as b ->
      let c = compare_vectors u v in
      if c = 0 then None
      else if c < 0 then Some (s, u :: b)
      else Option.map (fun (s, rest) -> (s, v :: rest)) (prepend (-.s) u rest)

(* [contract s u b] is the terms of [s (u ⌋ b)], the inner product of [u] with
   each vector of [b] in turn, times what [b] is without it. *)
let rec contract s u = function
  | [] -> []
  | v :: rest ->
      let after =
        List.map (fun (s, rest) -> (s, v :: rest)) (contract (-.s) u rest)
      in
      if dot u v = 0. then after else (s *. dot u v, rest) :: after

(* [times a b] is the geometric product of two blades. A vector [u] times a
   blade is [u ∧ b + u ⌋ b], so the first vector of [u ∧ a] comes off by [(u ∧
   a) b = u (a b) - (u ⌋ a) b]. *)
let times a b =
  let rec terms s a b =
    match a with
    | [] -> [ (s, b) ]
    | u :: a ->
        let multiplied (s, b) =
          Option.to_list (prepend s u b) @ contract s u b
        in
        let contracted (s, a) = terms s a b in
        List.concat_map multiplied (terms s a b)
        @ List.concat_map contracted (contract (-.s) u a)
  in
  let add sum (s, b) =
    let plus old =
      let s = s +. Option.value old ~default:0. in
      if s = 0. then None else Some s
    in
    Blades.update b plus sum
  in
  List.fold_left add Blades.empty (terms 1. a b)

(* [key ~by b] is the sign and the key of the blade [b] of a caller. *)
let key ~by b =
  let prepend u (s, k) =
    if u = E 0 then
      invalid_argf "%s: %a holds E 0, which is no basis vector" by pp_blade b;
    match prepend s u k with
    | Some b -> b
    | None -> invalid_argf "%s: %a holds %a twice" by pp_blade b pp_vector u
  in
  List.fold_right prepend b (1., [])

let blades vectors =
  ignore (key ~by:"Hvel.Algebra.blades" vectors);
  let rec choose k = function
    | _ when k = 0 -> [ [] ]
    | [] -> []
    | u :: rest -> List.map (List.cons u) (choose (k - 1) rest) @ choose k rest
  in
  List.concat_map
    (fun k -> choose k vectors)
    (List.init (List.length vectors + 1) Fun.id)

(* Coefficients *)

(* [(c, None)] is the float [c], which the formula fixes. [(c, Some x)] is [c]
   times the tensor [x] of one number per object. A sign or a constant factor
   thus costs no operation until a sum or a tensor needs it. *)
type ('b, +'d) coefficient = float * (float, 'b, 'd) Nx.t option

let scaled c x =
  if c = 1. then x else if c = -1. then Nx.neg x else Nx.mul_s x c

let product (c, x) (d, y) =
  match (x, y) with
  | None, z | z, None -> (c *. d, z)
  | Some x, Some y -> (c *. d, Some (Nx.mul x y))

(* [tensor ~like c] is [c] as a tensor, at [like]'s dtype and placement. *)
let tensor ~like = function
  | c, None -> Nx.scalar_like like c
  | c, Some x -> scaled c x

(* The floats are added among themselves, so that constants cancel exactly, and
   then to the tensors. Of these the positive ones come first: the sum starts
   with no negation, and each product it adds or subtracts is one that a
   compiler can fuse with the addition. *)
let sum terms =
  let split = function c, None -> Either.Left c | c, Some x -> Right (c, x) in
  let floats, tensors = List.partition_map split terms in
  let float = List.fold_left ( +. ) 0. floats in
  let tensors = List.filter (fun (c, _) -> c <> 0.) tensors in
  let positive, others = List.partition (fun (c, _) -> c > 0.) tensors in
  let add acc (c, x) =
    if c = -1. then Nx.sub acc x else Nx.add acc (scaled c x)
  in
  match positive @ others with
  | [] -> (float, None)
  | [ (c, x) ] when float = 0. -> (c, Some x)
  | (c, x) :: rest ->
      let x = List.fold_left add (scaled c x) rest in
      (1., Some (if float = 0. then x else Nx.add_s x float))

(* Elements *)

(* [parts] holds no coefficient that is the float zero. [source] is the batch of
   the tensors the element was computed from and one of them, which gives a
   result its dtype and its placement. Both outlive the parts that vanish, so
   the shape of a result depends on the shapes of a formula's tensors alone. *)
type ('b, +'d) t = {
  parts : ('b, 'd) coefficient Blades.t;
  source : (int array * (float, 'b, 'd) Nx.t) option;
}

let of_terms source terms =
  let add parts (k, term) = Blades.add_to_list k term parts in
  let coefficient _ terms =
    match sum (List.rev terms) with 0., None -> None | c -> Some c
  in
  let terms = List.fold_left add Blades.empty terms in
  { parts = Blades.filter_map coefficient terms; source }

let join ~by a b =
  match (a.source, b.source) with
  | None, source | source, None -> source
  | Some (s, x), Some (s', _) -> (
      match Nx.broadcast_shapes [ s; s' ] with
      | batch -> Some (batch, x)
      | exception Invalid_argument _ ->
          invalid_argf "%s: batches %a and %a do not broadcast" by Nx.pp_shape s
            Nx.pp_shape s')

let scalar source c = of_terms source [ ([], c) ]
let of_float c = scalar None (c, None)

let of_number x =
  let x = Nx.Prim.lent ~by:"Hvel.Algebra.of_number" x in
  scalar (Some (Nx.shape x, x)) (1., Some x)

let blade b =
  let s, k = key ~by:"Hvel.Algebra.blade" b in
  of_terms None [ (k, (s, None)) ]

(* Operations *)

let map_parts f a = { a with parts = Blades.mapi f a.parts }
let select keep a = { a with parts = Blades.filter (fun k _ -> keep k) a.parts }
let scale s a = map_parts (fun _ (c, x) -> (s *. c, x)) a
let neg a = scale (-1.) a

let add ~by a b =
  let source = join ~by a b in
  of_terms source (Blades.bindings a.parts @ Blades.bindings b.parts)

(* [multiply ~keep a b] is the terms of [a b] on the blades [k], from [i] of [a]
   and [j] of [b], with [keep i j k]. The others are not computed. *)
let multiply ~by ~keep a b =
  let source = join ~by a b in
  let terms (i, x) (j, y) =
    let blades = Blades.filter (fun k _ -> keep i j k) (times i j) in
    if Blades.is_empty blades then []
    else
      let c, z = product x y in
      List.map (fun (k, s) -> (k, (s *. c, z))) (Blades.bindings blades)
  in
  let parts = Blades.bindings b.parts in
  let terms p = List.concat_map (terms p) parts in
  of_terms source (List.concat_map terms (Blades.bindings a.parts))

let everything _ _ _ = true
let outer i j k = List.length k = List.length i + List.length j
let grade n a = select (fun k -> List.length k = n) a

(* Reversing [n] vectors takes [n (n - 1) / 2] exchanges of neighbours. *)
let reverse a =
  let sign k =
    let n = List.length k in
    if n * (n - 1) / 2 mod 2 = 0 then 1. else -1.
  in
  map_parts (fun k (c, x) -> (sign k *. c, x)) a

let sandwich m x =
  let by = "Hvel.Algebra.sandwich" in
  let grades =
    List.map (fun (k, _) -> List.length k) (Blades.bindings x.parts)
  in
  let keep _ _ k = List.mem (List.length k) grades in
  multiply ~by ~keep (multiply ~by ~keep:everything m x) (reverse m)

(* Tensors *)

let pp_blades ppf parts =
  let pp_sep ppf () = Format.pp_print_string ppf ", " in
  let blades = List.map fst (Blades.bindings parts) in
  Format.pp_print_list ~pp_sep pp_blade ppf blades

(* [keys ~by basis] is the sign and the key of each blade of [basis]. *)
let keys ~by basis =
  if basis = [] then invalid_argf "%s: the basis is empty" by;
  let add seen b =
    let _, k = key ~by b in
    match Blades.find_opt k seen with
    | None -> Blades.add k b seen
    | Some b' ->
        invalid_argf "%s: the basis holds one blade twice, as %a and %a" by
          pp_blade b' pp_blade b
  in
  ignore (List.fold_left add Blades.empty basis);
  List.map (key ~by) basis

let read basis x =
  let by = "Hvel.Algebra.read" in
  let keys = keys ~by basis in
  let shape = Nx.shape x in
  let last = Array.length shape - 1 in
  let n = List.length basis in
  if last < 0 || shape.(last) <> n then
    invalid_argf "%s: a basis of %d blades reads a last axis of %d, got %a" by n
      n Nx.pp_shape shape;
  let x = Nx.Prim.lent ~by x in
  let batch = List.init last (fun _ -> Nx.A) in
  let part i (s, k) = (k, (s, Some (Nx.slice (batch @ [ Nx.I i ]) x))) in
  of_terms (Some (Array.sub shape 0 last, x)) (List.mapi part keys)

let source_of ~by a =
  match a.source with
  | Some source -> source
  | None -> invalid_argf "%s: the element is made of floats alone" by

(* [numbers ~by a] is the function from a coefficient of [a] to its tensor over
   the batch of [a]. *)
let numbers ~by a =
  let batch, like = source_of ~by a in
  fun c -> Nx.broadcast_to batch (tensor ~like c)

let write_by ~by basis a =
  let keys = keys ~by basis in
  let inside k = List.exists (fun (_, k') -> k = k') keys in
  let outside = select (fun k -> not (inside k)) a in
  if not (Blades.is_empty outside.parts) then
    invalid_argf "%s: the basis lacks %a" by pp_blades outside.parts;
  let number = numbers ~by a in
  let coefficient (s, k) =
    match Blades.find_opt k a.parts with
    | None -> number (0., None)
    | Some (c, x) -> number (s *. c, x)
  in
  Nx.stack ~axis:(-1) (List.map coefficient keys)

let write basis a = write_by ~by:"Hvel.Algebra.write" basis a

let number_by ~by a =
  let others = select (fun k -> k <> []) a in
  if not (Blades.is_empty others.parts) then
    invalid_argf "%s: the element is no number, it has parts on %a" by pp_blades
      others.parts;
  let scalar = Blades.find_opt [] a.parts in
  numbers ~by a (Option.value scalar ~default:(0., None))

let to_number a = number_by ~by:"Hvel.Algebra.to_number" a

(* For the kinds, whose elements hold tensors on batches that broadcast. None of
   these raises then. *)

let inner_by ~by a b = number_by ~by (multiply ~by ~keep:(fun _ _ k -> k = []) a b)
let inner a b = inner_by ~by:"Hvel.Algebra.inner" a b
let norm2 a = inner_by ~by:"Hvel.Algebra.norm2" a (reverse a)

let coefficient b a =
  let by = "Hvel.Algebra.coefficient" in
  let s, k = key ~by b in
  let c, x = Option.value (Blades.find_opt k a.parts) ~default:(0., None) in
  numbers ~by a (s *. c, x)

let without basis a =
  let by = "Hvel.Algebra.without" in
  let keys = keys ~by basis in
  select (fun k -> not (List.exists (fun (_, k') -> k = k') keys)) a

let where c a b =
  let by = "Hvel.Algebra.where" in
  let c = Nx.Prim.lent ~by c in
  let batch, like = source_of ~by { a with source = join ~by a b } in
  let batch =
    match Nx.broadcast_shapes [ Nx.shape c; batch ] with
    | batch -> batch
    | exception Invalid_argument _ ->
        invalid_argf "%s: condition %a and batch %a do not broadcast" by
          Nx.pp_shape (Nx.shape c) Nx.pp_shape batch
  in
  let choose _ x y =
    let tensor x = tensor ~like (Option.value x ~default:(0., None)) in
    Some (1., Some (Nx.where c (tensor x) (tensor y)))
  in
  { parts = Blades.merge choose a.parts b.parts; source = Some (batch, like) }

let matrix basis f =
  let by = "Hvel.Algebra.matrix" in
  let ks = keys ~by basis in
  let columns =
    List.map (fun (s, k) -> f (of_terms None [ (k, (s, None)) ])) ks
  in
  let source =
    List.fold_left
      (fun acc col -> join ~by { col with source = acc } col)
      None columns
  in
  let source = Some (source_of ~by { parts = Blades.empty; source }) in
  let tensors =
    List.map (fun col -> write_by ~by basis { col with source }) columns
  in
  Nx.stack ~axis:(-1) tensors

(* The exponential *)

(* The terms of each series of [turning], enough for second derivatives in
   float64. The largest error is that of the second derivative of [cos h] by
   [h²]. The first term left out adds at most 42 · 0.05⁵ / 14! = 1.5e-16 to it,
   1.8e-15 of its value. Five terms would leave 8.3e-9 of it. *)
let turning_terms = 7

(* [turning x], for [x = h²], is [cos h], [sin h / h] and [(sin h / h - cos h) /
   2h²]. *)
let turning x =
  let rec factorial n =
    if n = 0 then 1. else Float.of_int n *. factorial (n - 1)
  in
  let alternating c =
    let term k = if k mod 2 = 0 then c k else -.c k in
    List.init turning_terms term
  in
  let cos_h =
    Numbers.with_series x
      (alternating (fun k -> 1. /. factorial (2 * k)))
      (fun x -> Nx.cos (Nx.sqrt x))
  in
  let sinc_h =
    Numbers.with_series x
      (alternating (fun k -> 1. /. factorial ((2 * k) + 1)))
      (fun x ->
        let h = Nx.sqrt x in
        Nx.div (Nx.sin h) h)
  in
  let third =
    Numbers.with_series x
      (alternating (fun k -> Float.of_int (k + 1) /. factorial ((2 * k) + 3)))
      (fun x -> Nx.div (Nx.sub sinc_h cos_h) (Nx.mul_s x 2.))
  in
  (cos_h, sinc_h, third)

(* The square of [a] is [q - h²], where [h] is a number and [q = a ∧ a] holds
   infinity, so that [q² = 0]. As [q] commutes with [a], a function [f] of the
   square is [f (-h²) + q f' (-h²)]. The exponential of [a] is [cosh r + a sinh
   r / r] for [r² = a²], two functions of the square, and their values and
   derivatives at [-h²] are those of [turning]. *)
let exp a =
  let by = "Hvel.Algebra.exp" in
  (* The keys are increasing, so the second [E] is positive as the first is. *)
  let allowed = function [ E i; (E _ | Infinity) ] -> i > 0 | _ -> false in
  let others = select (fun k -> not (allowed k)) a in
  if not (Blades.is_empty others.parts) then
    invalid_argf "%s: an exponent has no part on %a" by pp_blades others.parts;
  let times keep a b = multiply ~by ~keep a b in
  let of_grade n _ _ k = List.length k = n in
  let turn = select (fun k -> not (List.mem Infinity k)) a in
  let twice = times outer turn turn in
  if not (Blades.is_empty twice.parts) then
    invalid_argf "%s: an exponent turns in one plane, this one has %a" by
      pp_blades twice.parts;
  let _, like = source_of ~by a in
  let number c = scalar a.source c and ( + ) = add ~by in
  if Blades.is_empty turn.parts then number (1., None) + a
  else
    let h2 = neg (times (of_grade 0) turn turn) in
    (* It has no part where the squares of floats underflow. *)
    let h2 = Option.value (Blades.find_opt [] h2.parts) ~default:(0., None) in
    let cos_h, sinc_h, third = turning (tensor ~like h2) in
    let number x = number (1., Some x) in
    let q = times outer a a in
    number cos_h
    + times outer (number sinc_h) (a + scale 0.5 q)
    + times outer (number third) (times (of_grade 2) a q)

(* Printing *)

(* Whether a coefficient prints with a minus, and its text after it: its number
   where it holds one that the host can read, and else the shape of its
   batch. *)
let coefficient_text (c, x) =
  let number v =
    let minus = Float.sign_bit v && not (Float.is_nan v) in
    let pp = Nx.Dtype.pp_value ~digits:8 Nx.float64 in
    (minus, Format.asprintf "%a" pp (if minus then -.v else v))
  in
  let shape x = (false, Format.asprintf "%a" Nx.pp_shape (Nx.shape x)) in
  match x with
  | None -> number c
  | Some x when Nx.numel x <> 1 -> shape x
  | Some x -> (
      match Nx.item (List.init (Nx.ndim x) (fun _ -> 0)) x with
      | v -> number (c *. v)
      | exception Invalid_argument _ -> shape x)

let pp ppf a =
  let pp_part k coefficient first =
    let minus, text = coefficient_text coefficient in
    if not first then Format.fprintf ppf "@ %c " (if minus then '-' else '+')
    else if minus then Format.pp_print_char ppf '-';
    if k = [] then Format.pp_print_string ppf text
    else if text = "1" then pp_blade ppf k
    else Format.fprintf ppf "%s %a" text pp_blade k;
    false
  in
  Format.pp_open_hovbox ppf 0;
  if Blades.fold pp_part a.parts true then Format.pp_print_char ppf '0';
  Format.pp_close_box ppf ()

(* Operators *)

let wedge a b = multiply ~by:"Hvel.Algebra.wedge" ~keep:outer a b
let ( ~- ) = neg
let ( * ) a b = multiply ~by:"Hvel.Algebra.( * )" ~keep:everything a b
let ( - ) a b = add ~by:"Hvel.Algebra.( - )" a (neg b)
let ( + ) a b = add ~by:"Hvel.Algebra.( + )" a b
