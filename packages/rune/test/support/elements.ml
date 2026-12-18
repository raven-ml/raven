(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module D = Nx_array.Dtype

let numel s = Array.fold_left ( * ) 1 s

let format (type s) (dt : (float, s) D.t) =
  let f = D.float_format dt in
  (f.exponent_bits, f.fraction_bits)

let low w r = Int64.to_int r land ((1 lsl w) - 1)

let signed w r =
  let v = low w r in
  if v >= 1 lsl (w - 1) then v - (1 lsl w) else v

let complex raws n =
  let part i = Int64.float_of_bits raws.(i) in
  Array.init n (fun i -> { Complex.re = part (2 * i); im = part ((2 * i) + 1) })

(* Reading a signalling NaN through an OCaml float can quiet it. Build the
   integer array first and reinterpret its bits. *)
let value (type v s) (dt : (v, s) D.t) shape (raws : int64 array) :
    (v, s, Nx.host) Nx.t =
  let ints : type w r. (w, r) D.t -> (int64 -> w) -> (w, r, Nx.host) Nx.t =
   fun d f -> Nx.create d shape (Array.map f raws)
  in
  match dt with
  | D.Float64 -> Nx.bitcast dt (ints D.Int64 Fun.id)
  | D.Float32 -> Nx.bitcast dt (ints D.Int32 Int64.to_int32)
  | D.Float16 | D.Bfloat16 -> Nx.bitcast dt (ints D.Uint16 (low 16))
  | D.Float8_e4m3fn | D.Float8_e5m2 -> Nx.bitcast dt (ints D.Uint8 (low 8))
  | D.Float4_e2m1fn -> Nx.bitcast dt (ints D.Uint4 (low 4))
  | D.Int64 -> ints dt Fun.id
  | D.Uint64 -> ints dt Fun.id
  | D.Int32 -> ints dt Int64.to_int32
  | D.Uint32 -> ints dt Int64.to_int32
  | D.Int16 -> ints dt (signed 16)
  | D.Uint16 -> ints dt (low 16)
  | D.Int8 -> ints dt (signed 8)
  | D.Uint8 -> ints dt (low 8)
  | D.Int4 -> ints dt (signed 4)
  | D.Uint4 -> ints dt (low 4)
  | D.Bool -> ints dt (fun r -> Int64.logand r 1L = 1L)
  | D.Bit -> ints dt (fun r -> Int64.logand r 1L = 1L)
  | D.Complex128 -> Nx.create dt shape (complex raws (numel shape))
  | D.Complex64 -> Nx.create dt shape (complex raws (numel shape))

let raws_of (D.Any dt) n = if D.is D.Complex dt then 2 * n else n

let int_ends (type v s) (dt : (v, s) D.t) =
  let sign = Int64.shift_left 1L (D.bits dt - 1) in
  if D.is D.Signed dt then (Int64.neg sign, Int64.pred sign)
  else (0L, Int64.pred (Int64.add sign sign))

(* Float classes *)

type cls = Number | Zero | Inf | Nan | Subnormal

let float_class (type s) (dt : (float, s) D.t) r =
  let fmt = D.float_format dt in
  let e, f = (fmt.exponent_bits, fmt.fraction_bits) in
  let ex = low e (Int64.shift_right_logical r f) in
  let mask = Int64.pred (Int64.shift_left 1L f) in
  let fr = Int64.logand r mask in
  if ex = 0 then if fr = 0L then Zero else Subnormal
  else if ex < (1 lsl e) - 1 then Number
  else if fmt.infinities then if fr = 0L then Inf else Nan
  else if fmt.nans && fr = mask then Nan
  else Number

let negative (type s) (dt : (float, s) D.t) r =
  Int64.logand r (Int64.shift_left 1L (D.bits dt - 1)) <> 0L

(* Generators *)

let among xs = Gen.one_of (List.map Gen.constant xs)

let float_raw (type s) ~spread classes (dt : (float, s) D.t) =
  let open Gen in
  let fmt = D.float_format dt in
  let e, f = (fmt.exponent_bits, fmt.fraction_bits) in
  let bias = (1 lsl (e - 1)) - 1 and top = (1 lsl e) - 1 in
  let mask = Int64.pred (Int64.shift_left 1L f) in
  let field sign ex fr =
    let s = if sign then Int64.shift_left 1L (e + f) else 0L in
    Int64.(logor s (logor (shift_left (of_int ex) f) fr))
  in
  let* cls = classes in
  let* sign = bool in
  let* ex = int_range (max 1 (bias - spread)) (min (top - 1) (bias + spread)) in
  let+ fr = map (Int64.logand mask) int64 in
  let some fr = if fr = 0L then 1L else fr in
  match cls with
  | Zero -> field sign 0 0L
  | Subnormal -> field sign 0 (some fr)
  | Inf when fmt.infinities -> field sign top 0L
  | Nan when fmt.infinities -> field sign top (some fr)
  | Nan when fmt.nans -> field sign top mask
  | Number | Inf | Nan -> field sign ex fr

let draw ~spread classes (D.Any dt) =
  let open Gen in
  match D.kind dt with
  | D.Float -> float_raw ~spread classes dt
  | D.Complex -> float_raw ~spread classes D.Float64
  | D.Boolean -> map Int64.of_int (int_range 0 1)
  | D.Signed | D.Unsigned ->
      let lo, hi = int_ends dt in
      frequency
        [
          (1, among [ lo; hi ]);
          (3, map Int64.of_int (int_range (-3) 3));
          (1, int64);
        ]

(* Views *)

type view = Plain | Transposed | Flipped | Broadcast

let view_name = function
  | Plain -> "plain"
  | Transposed -> "transposed"
  | Flipped -> "flipped"
  | Broadcast -> "broadcast"

let base view s =
  match view with
  | Plain | Flipped -> s
  | Transposed -> Array.of_list (List.rev (Array.to_list s))
  | Broadcast -> Array.mapi (fun i n -> if i = 0 then 1 else n) s

let viewed view s x =
  match view with
  | Plain -> x
  | Transposed -> Nx.transpose x
  | Flipped -> Nx.flip x
  | Broadcast -> Nx.broadcast_to s x

let operand (type v s) (dt : (v, s) D.t) view s raws : (v, s, Nx.host) Nx.t =
  viewed view s (value dt (base view s) raws)
