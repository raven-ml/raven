(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
open Windtrap

(* Bits *)

let low x = Int64.logand x 0xffff_ffffL
let high x = Int64.shift_right_logical x 32
let on_high x = Int64.shift_left x 32
let signed x = Int64.of_int32 (Int64.to_int32 x)
let of_bool b = if b then 1L else 0L
let wrong_count () = failwith "a row has other sources"
let unary f = function [ x ] -> f x | _ -> wrong_count ()
let binary f = function [ x; y ] -> f x y | _ -> wrong_count ()
let ternary f = function [ x; y; z ] -> f x y z | _ -> wrong_count ()
let quaternary f = function [ x; y; z; t ] -> f x y z t | _ -> wrong_count ()

(* Floats

   A float of 16 or 32 bits, or a product of two, is exact as a double, so one
   operation on doubles rounds once. A product and a sum are two: the sum is
   rounded to odd first, so that what the double rounds to is what its exact
   value does. *)

let of_bits dt x =
  match dt with
  | Dtype.Float64 -> Int64.float_of_bits x
  | Float32 -> Int32.float_of_bits (Int64.to_int32 x)
  | _ -> (
      let bits = Int64.to_int x land ((1 lsl Dtype.bitsize dt) - 1) in
      match Dtype.of_bits dt (Bigint.of_int bits) with
      | `Float x -> x
      | _ -> assert false)

let to_bits dt x =
  match dt with
  | Dtype.Float64 -> Int64.bits_of_float x
  | Float32 -> low (Int64.of_int32 (Int32.bits_of_float x))
  | _ ->
      let bits = Dtype.to_bits dt (Dtype.truncate dt (`Float x)) in
      Int64.of_int (Bigint.to_int bits)

let to_odd ~rest x =
  let is_odd = Int64.logand (Int64.bits_of_float x) 1L = 1L in
  if (not (Float.is_finite x)) || rest = 0. || is_odd then x
  else if rest > 0. then Float.succ x
  else Float.pred x

let fma dt x y z =
  if dt = Dtype.Float64 then Float.fma x y z
  else
    let p = x *. y in
    let s = p +. z in
    let t = s -. p in
    to_odd s ~rest:(p -. (s -. t) +. (z -. t))

let least_normal dt =
  let exponents, _ = Dtype.finfo dt in
  Float.ldexp 1. (2 - (1 lsl (exponents - 1)))

let to_integer ~nan ~is_signed ~bits x =
  let most = Float.ldexp 1. (if is_signed then bits - 1 else bits) in
  let least = if is_signed then -.most else 0. in
  let whole = if bits = 64 then Int64.minus_one else 0xffff_ffffL in
  let top = if is_signed then Int64.shift_right_logical whole 1 else whole in
  if Float.is_nan x then nan
  else if x >= most then top
  else if x <= least then if is_signed then Int64.logxor whole top else 0L
  else if x >= 0x1p63 then
    Int64.add Int64.min_int (Int64.of_float (x -. 0x1p63))
  else Int64.logand whole (Int64.of_float x)

(* Cases *)

type 'line case = {
  name : string;
  lines : 'line list;
  want : int64 -> int64 -> int64 -> int64;
  agrees : want:int64 -> int64 -> bool;
}

(* Whether a result is the one wanted, any NaN for another, or as near to it as
   [error], which is relative, where that is not near the ends of its type. *)
let agrees ?(error = 0.) to_float ~want got =
  let x = to_float want and y = to_float got in
  let size = Float.abs x in
  want = got
  || (Float.is_nan x && Float.is_nan y)
  || error > 0.
     && ((not (size > 1e-30 && size < 1e30))
        || Float.abs (y -. x) <= error *. size)

(* A thread's words, which rows take for integers and floats of any width:
   small, at their ends, or any. Mostly the three are of one kind, so that the
   values of a type meet. *)
let words =
  let open Gen in
  let small = map Int64.of_int (int_range (-70) 70) in
  let integers =
    one_of [ small; of_list [ 0x7fff_ffffL; 0x8000_0000L; 0x8000_0001L ] ]
  in
  let floats dt =
    let quarters = map (fun n -> float_of_int n /. 4.) (int_range (-40) 40) in
    let subnormals =
      map (fun x -> x *. least_normal dt) (float_range (-1.) 1.)
    in
    let ends = of_list [ 0.; -0.; infinity; neg_infinity; nan ] in
    map (to_bits dt)
      (one_of [ quarters; float_range (-1e20) 1e20; subnormals; ends ])
  in
  let halves x =
    map (fun (x, y) -> Int64.logor (low x) (on_high y)) (pair x x)
  in
  let kinds =
    [
      int64;
      small;
      halves integers;
      halves (floats Float32);
      halves (floats Float16);
      halves (floats Bfloat16);
      floats Float64;
    ]
  in
  one_of (List.map (fun x -> triple x x x) (one_of kinds :: kinds))

let test_cases name cases ~threads run =
  prop ~count:20 name
    (Gen.array ~size:(Gen.constant threads) words)
    (fun inputs ->
      let given = Buffer.create (24 * threads) in
      let add = Buffer.add_int64_le given in
      let add_words (x, y, z) =
        add x;
        add y;
        add z
      in
      Array.iter add_words inputs;
      let out = run (Buffer.contents given) in
      let wrong_of n { name; want; agrees; _ } =
        let wrong t (x, y, z) =
          let got = String.get_int64_le out (8 * ((n * threads) + t)) in
          let want = want x y z in
          if agrees ~want got then None
          else
            Some
              (Printf.sprintf "%s of %#Lx, %#Lx and %#Lx is %#Lx, not %#Lx" name
                 x y z got want)
        in
        Seq.find_map Fun.id (Seq.mapi wrong (Array.to_seq inputs))
      in
      equal (list string) [] (List.filter_map Fun.id (List.mapi wrong_of cases)))
