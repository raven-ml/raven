(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Witness

type float_type = Float_type : (float, 's) Nx.dtype -> float_type

let float_types =
  [
    Float_type Nx.float4_e2m1fn;
    Float_type Nx.float8_e4m3fn;
    Float_type Nx.float8_e5m2;
    Float_type Nx.float16;
    Float_type Nx.bfloat16;
    Float_type Nx.float32;
    Float_type Nx.float64;
  ]

let pp ppf (Float_type dt) = Nx.pp_dtype ppf dt

let constants =
  let signed = List.concat_map (fun c -> [ c; -.c ]) in
  signed [ 0.; Float.infinity; 1.; 0x1p-24; 0.1; 1e300; 1e-300 ] @ [ Float.nan ]

let least_normals = [ 0x1p-6; 0x1p-14; 0x1p-126; 0x1p-1022 ]

(* The constants and the formats' least normals, each with the floats of the
   codes on either side of its own, [codes] being [dt]'s integers: the ends of
   the finite floats, the least subnormals and the NaNs beside the infinities
   and below zero. *)
let near dt codes =
  let values = constants @ least_normals @ List.map Float.neg least_normals in
  let values =
    Nx.create Nx.float64 [| List.length values |] (Array.of_list values)
  in
  let x = Nx.bitcast codes (Nx.cast dt values) in
  let by d = Nx.bitcast dt (Nx.add x (Nx.cast codes (Nx.scalar Nx.int64 d))) in
  [ by (-1L); by 0L; by 1L ]

(* Every code of [codes], or one in [every]. *)
let codes_of dt codes every =
  Nx.bitcast dt (Nx.init codes [| 256 |] (fun i -> i.(0) * every))

let operand (type s) (dt : (float, s) Nx.dtype) =
  let parts : (float, s, Nx.host) Nx.t list =
    match dt with
    | Float4_e2m1fn ->
        let x = [| 0.; 0.5; 1.; 1.5; 2.; 3.; 4.; 6. |] in
        let x = Nx.cast dt (Nx.create Nx.float32 [| 8 |] x) in
        [ x; Nx.neg x ]
    | Float8_e4m3fn -> [ codes_of dt Nx.uint8 1 ]
    | Float8_e5m2 -> [ codes_of dt Nx.uint8 1 ]
    | Float16 -> codes_of dt Nx.uint16 257 :: near dt Nx.uint16
    | Bfloat16 -> codes_of dt Nx.uint16 257 :: near dt Nx.uint16
    | Float32 -> near dt Nx.uint32
    | Float64 -> near dt Nx.uint64
  in
  Nx.concatenate ~axis:0 parts

let least_normal (type s) (dt : (float, s) Nx.dtype) =
  match dt with
  | Float4_e2m1fn -> 1.
  | Float8_e4m3fn -> 0x1p-6
  | Float8_e5m2 | Float16 -> 0x1p-14
  | Bfloat16 | Float32 -> 0x1p-126
  | Float64 -> 0x1p-1022

(* [x]'s subnormals replaced by 1. *)
let without_subnormals x =
  let a = Nx.cast Nx.float64 (Nx.abs x) in
  let least = Nx.full_like a (least_normal (Nx.dtype x)) in
  let subnormal =
    Nx.logical_and (Nx.greater a (Nx.zeros_like a)) (Nx.less a least)
  in
  Nx.where subnormal (Nx.ones_like x) x

(* Each extreme of [x] by a constant, [captured] holding them in arrays, and its
   name. *)
let extremes (type s d) (captured : (float, s, d) Nx.t list)
    (x : (float, s, d) Nx.t) =
  let by_form name c (form, k) =
    let at side = Printf.sprintf "%s by %h, %s, %s" name c form side in
    fun f -> [ (at "right", f x k); (at "left", f k x) ]
  in
  let by_constant c held =
    let forms =
      [
        ("scalar", Nx.scalar_like x c);
        ( "stretched",
          Nx.broadcast_to (Nx.shape x) (Nx.reshape [| 1 |] (Nx.scalar_like x c))
        );
        ("whole", Nx.full_like x c);
        ("captured", held);
      ]
    in
    List.concat_map
      (fun form ->
        by_form "maximum" c form Nx.maximum
        @ by_form "minimum" c form Nx.minimum)
      forms
  in
  List.concat (List.map2 by_constant constants captured)

let by_constants (type d) subnormals (module S : Nx.Devices with type d = d)
    (Float_type dt) =
  Compiled.set S.v;
  let x = operand dt in
  let x = if subnormals then x else without_subnormals x in
  let captured = List.map (fun c -> Nx.full dt [| 1 |] c) constants in
  let eager = extremes captured x in
  let there = List.map (Nx.place S.on) captured in
  let compiled =
    Compiled.jit
      Nx.Ptree.(tensor @-> returns (list tensor))
      (fun x -> List.map snd (extremes there x))
      (Nx.place S.on x)
  in
  List.iter2
    (fun (msg, y) y' ->
      equal ~msg bits_t (bits y) (bits (Nx.place Nx.Host.on y')))
    eager compiled

let by_constants ?(subnormals = true) (module S : Nx.Devices) t =
  by_constants subnormals (module S) t
