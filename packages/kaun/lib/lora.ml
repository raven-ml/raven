(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Path = Nx.Ptree.Path

type ('a, _) t = { a : 'a; b : 'a }

let walk c { a; b } =
  let open Nx.Ptree.Walk in
  let a = field c "a" leaf a in
  let b = field c "b" leaf b in
  { a; b }

type scale = Alpha of float | Rs_alpha of float

(* Numbers in messages, to six significant digits and in the same text on every
   system: [%g] calls C's printf, which writes 5e+038 under mingw-w64. *)
let pp_number = Nx.Dtype.pp_value ~digits:6 Nx.float64

(* Refusals name the function, then the parameter's path where there is one. *)
let refuse ~by path fmt =
  let at = match Path.to_string path with "" -> "" | p -> p ^ ": " in
  Format.kasprintf (fun m -> invalid_arg (by ^ ": " ^ at ^ m)) fmt

let check_scale ~by scale =
  let (Alpha alpha | Rs_alpha alpha) = scale in
  if not (Float.is_finite alpha) then
    Format.kasprintf invalid_arg "%s: scale %a is not finite" by pp_number alpha

(* [scale]'s multiplier at rank [r], finite as the adapter's dtype [dt] stores
   it: products by an infinite multiplier are NaN wherever [b] is zero. *)
let multiplier ~by path scale dt r =
  let s =
    match scale with
    | Alpha alpha -> alpha /. float r
    | Rs_alpha alpha -> alpha /. sqrt (float r)
  in
  if not (Float.is_finite (Nx.Dtype.of_float dt s)) then
    refuse ~by path "multiplier %a is not finite in the adapter's %a" pp_number
      s Nx.pp_dtype dt;
  s

let cut axis x = List.mem axis (Nx.Placement.cut_axes (Nx.placement x))

(* [l]'s rank, its factors being [[| r; n |]] and [[| m; r |]]. *)
let shaped ~by path l =
  let fit =
    Nx.ndim l.a = 2
    && Nx.ndim l.b = 2
    && Nx.dim 0 l.a = Nx.dim 1 l.b
    && Nx.dim 0 l.a >= 1
  in
  if not fit then
    refuse ~by path "factors a %a and b %a are not [r; n] and [m; r], r >= 1"
      Nx.pp_shape (Nx.shape l.a) Nx.pp_shape (Nx.shape l.b);
  Nx.dim 0 l.a

(* [l]'s rank, its factors whole along their rank axis: the term's second
   product reads the first along that axis on each device. *)
let rank ~by path l =
  let r = shaped ~by path l in
  if cut 0 l.a then refuse ~by path "factor a is cut along its rank axis";
  if cut 1 l.b then refuse ~by path "factor b is cut along its rank axis";
  r

let exact ~by path x dt =
  if not (Nx.Dtype.exact (Nx.dtype x) dt) then
    refuse ~by path "%a is not exact into the adapter's %a" Nx.pp_dtype
      (Nx.dtype x) Nx.pp_dtype dt

let matrix ~by path w =
  if Nx.ndim w <> 2 then
    refuse ~by path "an adapter of a value of shape %a, which is no matrix"
      Nx.pp_shape (Nx.shape w)

(* [l]'s factors have the extents and the dtype an adapter of the matrix [w]
   has. *)
let fits ~by path l w =
  let m = Nx.dim 0 w and n = Nx.dim 1 w in
  if Nx.dim 1 l.a <> n || Nx.dim 0 l.b <> m then
    refuse ~by path
      "factors a %a and b %a are not [r; %d] and [%d; r], as the matrix %a \
       takes"
      Nx.pp_shape (Nx.shape l.a) Nx.pp_shape (Nx.shape l.b) n m Nx.pp_shape
      (Nx.shape w);
  exact ~by path w (Nx.dtype l.a)

(* [l]'s rank, [l] being an adapter of the matrix [w]. *)
let rank_for ~by path l w =
  matrix ~by path w;
  let r = rank ~by path l in
  fits ~by path l w;
  r

(* Constructors *)

(* Where the factors [a] and [b] of an adapter of [w] lie: closed, as [w] does
   along the axis each shares with it, and whole along its rank, [a]'s first
   axis and [b]'s second. A factor is a parameter, and an update of a sum's
   terms is not the update of the sum. *)
let factors_at w =
  let at = Nx.Placement.closed (Nx.placement w) in
  (Nx.Placement.uncut ~axis:0 at, Nx.Placement.uncut ~axis:1 at)

let make_by (type b c d) ~by (module M : Nx.Ptree.S) ~(key : d Nx.Rng.key)
    ~ranks (dt : (float, c) Nx.dtype) (model : ((float, b, d) Nx.t, d) M.t) :
    (((float, c, d) Nx.t, d) t option, d) M.t =
  let index = ref (-1) in
  let adapter path w r =
    if Nx.ndim w <> 2 then
      refuse ~by path "a rank at a parameter of shape %a, which is no matrix"
        Nx.pp_shape (Nx.shape w);
    if r < 1 then refuse ~by path "rank %d is not positive" r;
    exact ~by path w dt;
    let m = Nx.dim 0 w and n = Nx.dim 1 w in
    let a_at, b_at = factors_at w in
    let key = Nx.Rng.fold_in key !index in
    let u = Nx.Rng.uniform_at a_at ~key dt [| r; n |] in
    (* [2u - 1] is exact in [dt], so each draw rounds once, at the bound. *)
    let bound = 1. /. sqrt (float n) in
    let a = Nx.mul_s (Nx.sub_s (Nx.mul_s u 2.) 1.) bound in
    { a; b = Nx.zeros_at b_at dt [| m; r |] }
  in
  Nx.Ptree.Payload.map
    (module M)
    (fun path w ->
      incr index;
      Option.map (adapter path w) (ranks path))
    model

let make (module M : Nx.Ptree.S) ~key ~ranks dt model =
  make_by ~by:"Lora.make" (module M) ~key ~ranks dt model

let init (module M : Nx.Ptree.S) ~key ~ranks model =
  make_by ~by:"Lora.init" (module M) ~key ~ranks Nx.float32 model

(* Adapted models *)

let check_dropout ~by (rate, key) =
  if not (rate >= 0. && rate < 1.) then
    Format.kasprintf invalid_arg "%s: dropout rate %a is outside [0, 1)" by
      pp_number rate;
  let words = Nx.shape (Nx.Rng.to_tensor key) in
  if Array.length words > 1 then
    Format.kasprintf invalid_arg
      "%s: the dropout key is a batch of keys of shape %a" by Nx.pp_shape
      (Array.sub words 0 (Array.length words - 1))

let adapted (type b c d) (module M : Nx.Ptree.S) ~scale ?dropout
    (model : ((float, b, d) Nx.t, d) M.t)
    (adapters : (((float, c, d) Nx.t, d) t option, d) M.t) :
    ((float, b, d) Nx.t, d) M.t =
  let by = "Lora.adapted" in
  check_scale ~by scale;
  Option.iter (check_dropout ~by) dropout;
  let index = ref (-1) in
  Nx.Ptree.Payload.map2
    (module M)
    (fun path w l ->
      incr index;
      match l with
      | None -> w
      | Some l ->
          let r = rank_for ~by path l w in
          let multiplier = multiplier ~by path scale (Nx.dtype l.a) r in
          let dropout =
            match dropout with
            | None -> None
            | Some (rate, key) -> Some (rate, key, !index)
          in
          Adapted.v ~path ~multiplier ~dropout ~a:l.a ~b:l.b w)
    model adapters

(* A matrix adapted twice is merged from its first adapter on. *)
let rec merged_matrix : type b d. (float, b, d) Nx.t -> (float, b, d) Nx.t =
 fun w ->
  match Adapted.find ~by:"Lora.merged" w with
  | None -> w
  | Some h -> Adapted.merged h (merged_matrix (Adapted.matrix h))

let merged (type b d) (module M : Nx.Ptree.S)
    (model : ((float, b, d) Nx.t, d) M.t) : ((float, b, d) Nx.t, d) M.t =
  Nx.Ptree.Payload.map (module M) (fun _ w -> merged_matrix w) model

(* One matrix *)

let place ~matrix:w l =
  let by = "Lora.place" in
  matrix ~by Path.root w;
  ignore (shaped ~by Path.root l : int);
  fits ~by Path.root l w;
  let a_at, b_at = factors_at w in
  { a = Nx.place a_at l.a; b = Nx.place b_at l.b }

let apply ~scale l x =
  let by = "Lora.apply" in
  check_scale ~by scale;
  let r = rank ~by Path.root l in
  if Nx.ndim x = 0 then
    invalid_arg (by ^ ": x is 0-d, without an axis of inputs");
  exact ~by Path.root x (Nx.dtype l.a);
  let multiplier = multiplier ~by Path.root scale (Nx.dtype l.a) r in
  Adapted.update ~multiplier ~a:l.a ~b:l.b x

let merge ~scale l w =
  let by = "Lora.merge" in
  check_scale ~by scale;
  let r = rank_for ~by Path.root l w in
  let multiplier = multiplier ~by Path.root scale (Nx.dtype l.a) r in
  Adapted.merge ~multiplier ~a:l.a ~b:l.b w
