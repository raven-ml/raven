(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
open Lower_bits
module D = Nx_array.Dtype
module P = Nx_kernel.Prog

exception Unlowered of string

(* Elements *)

let dtype (D.Any dt) : Dtype.t =
  match dt with
  | D.Float64 | D.Complex128 -> Float64
  | D.Float32 | D.Complex64 -> Float32
  | D.Float16 -> Float16
  | D.Bfloat16 -> Bfloat16
  | D.Float8_e4m3fn | D.Float8_e5m2 | D.Float4_e2m1fn -> Uint8
  | D.Int64 -> Int64
  | D.Uint64 -> Uint64
  | D.Int32 -> Int32
  | D.Uint32 -> Uint32
  | D.Int16 -> Int16
  | D.Uint16 -> Uint16
  | D.Int8 | D.Int4 -> Int8
  | D.Uint8 | D.Uint4 -> Uint8
  | D.Bool | D.Bit -> Uint8

let is_complex (D.Any dt) = D.is D.Complex dt

let dims dt s =
  let s = List.map (fun n -> Ops.Int n) (Array.to_list s) in
  if is_complex dt then s @ [ Ops.Int 2 ] else s

let parts dt u =
  if not (is_complex dt) then [ u ]
  else
    let s = Shape.shape u in
    let r = List.length s in
    let part i =
      Shape.reshape
        (Shape.shrink u
           (List.init r (fun j ->
                if j = r - 1 then Some (Ops.Int i, Ops.Int (i + 1)) else None)))
        (List.filteri (fun j _ -> j < r - 1) s)
    in
    [ part 0; part 1 ]

let of_parts dt us =
  match us with
  | [ u ] when not (is_complex dt) -> u
  | [ re; im ] when is_complex dt ->
      let last u = Shape.reshape u (Shape.shape u @ [ Ops.Int 1 ]) in
      Shape.cat ~axis:(Shape.ndim re) (last re) [ last im ]
  | _ -> invalid_arg "Lower_arith.of_parts: parts of another dtype"

let int n = `Int (Bigint.of_int n)

(* Nodes

   Constants take the type and shape of the node they meet. Integer arithmetic
   runs on unsigned types of 32 or 64 bits only: C wraps those, and promotes
   narrower ones to [int], whose sums carry past their width. *)

let num ?dtype u n = Shape.const_like ?dtype u (int n)
let where = Folded.where
let not_ = Folded.logical_not
let ( && ) = Folded.bitwise_and
let ( || ) = Folded.bitwise_or
let ( + ) = Folded.add
let ( - ) = Folded.sub
let ( * ) = Folded.mul
let ( land ) x n = Folded.bitwise_and x (num x n)
let ( lor ) = Folded.bitwise_or
let ( lxor ) = Folded.bitwise_xor
let ( lsl ) x n = Folded.shl x (num x n)
let ( lsr ) x n = Folded.shr x (num x n)
let ( < ) = Folded.lt
let ( = ) = Folded.eq
let ( <> ) = Folded.ne
let of_bits t u = Folded.bitcast u t
let one_if c u = where c (num u 1) (num u 0)

(* Narrow floats

   float16, bfloat16, the float8 dtypes and float4_e2m1fn compute in float32,
   but for a negation and an absolute value of float16 and bfloat16, which act
   on their own bits ([held16]). float16 and bfloat16 convert by tolk's casts,
   which every target renders exactly when widening and, when narrowing,
   rounds once to nearest with ties to even; a NaN stays a NaN, as nx's NaN
   rule allows. tolk sees the 8- and 4-bit floats as bytes: a code decodes
   exactly, and a result encodes once as [Dtype.of_float] stores, by integer
   formulas on float32's bits. *)

let narrow (D.Any dt) =
  match dt with
  | D.Float16 | D.Bfloat16 | D.Float8_e4m3fn | D.Float8_e5m2 | D.Float4_e2m1fn
    ->
      true
  | _ -> false

let f32 u = of_bits Float32 u
let pow2 u e = Shape.const_like ~dtype:Float32 u (`Float (Float.ldexp 1. e))

(* The value of the magnitude code [q] of [m] fraction bits and bias [bias]: a
   subnormal's is its fraction times the least subnormal, a normal's its fields
   moved into float32's. Both are exact. *)
let mini_value q m bias =
  let e = q lsr m and frac = q land Stdlib.((1 lsl m) - 1) in
  let sub = Folded.cast frac Float32 * pow2 q Stdlib.(1 - bias - m) in
  let normal =
    f32 (((e + num q Stdlib.(127 - bias)) lsl 23) lor (frac lsl Stdlib.(23 - m)))
  in
  where (e = num q 0) sub normal

(* [v], positive, with the sign bit [s], 0 or 1. *)
let with_sign v s = f32 (bits v lor (s lsl 31))

(* The e2m1 code in the low 4 bits of the [Uint32] [c], decoded through
   float32's own fields: its magnitude's 3 bits moved under float32's low
   exponent bits and top fraction bit, the bias added. A normal's value, [c land 7 >= 2], is
   then its own; a subnormal's is [1 + f/2] under the exponent of [1], less
   [1] (F. Giesen, "Half to float done quick", 2012, half_to_float_fast2's
   magic subtraction), exact. No operand is a float32 subnormal, which x86
   multiplies through a microcode assist, and 10 operations a code decode it,
   against 15 for {!mini_value}'s arms and {!with_sign}. *)
let e2m1 c =
  let b = (c land 7) lsl 22 in
  let normal = f32 (b + num c Stdlib.(126 lsl 23)) in
  let sub = Folded.sub (f32 (b + num c Stdlib.(127 lsl 23))) (pow2 c 0) in
  f32 (bits (where (c land 6 = num c 0) sub normal) lor ((c land 8) lsl 28))

(* A byte float's code [c], as a [Uint32], decoded. *)
let of_byte (D.Any dt) c =
  match dt with
  | D.Float8_e4m3fn ->
      let q = c land 0x7F in
      let v = where (q = num q 0x7F) (nan (f32 q)) (mini_value q 3 7) in
      with_sign v (c lsr 7)
  | D.Float8_e5m2 ->
      let q = c land 0x7F in
      let nan = f32 (num q 0x7FC00000 lor ((q land 1) lsl 21)) in
      let inf = f32 (num q 0x7F800000) in
      let v =
        where
          (num q 0x7C < q)
          nan
          (where (q = num q 0x7C) inf (mini_value q 2 15))
      in
      with_sign v (c lsr 7)
  | _ -> e2m1 c

let decode (D.Any dt as d) x =
  match dt with
  | D.Float16 | D.Bfloat16 -> Folded.cast x Float32
  | _ -> of_byte d (Folded.cast x Uint32)

(* The magnitude code of [f], not NaN, rounded to nearest, ties to even; one
   past the format's largest finite code means [f] overflows. Below the least
   normal, adding 2^(24-bias-m) makes the float sum round to a multiple of the
   least subnormal; above it, the integer rounds the fraction and a carry runs
   into the exponent. *)
let mini_round f m bias =
  let u = bits f land 0x7FFFFFFF in
  let magic = pow2 u Stdlib.(24 - bias - m) in
  let sub =
    bits (f32 u + magic) - num u Stdlib.((127 + 24 - bias - m) lsl 23)
  in
  let odd = (u lsr Stdlib.(23 - m)) land 1 in
  let normal =
    (u
    - num u Stdlib.((127 - bias) lsl 23)
    + num u Stdlib.((1 lsl (22 - m)) - 1)
    + odd)
    lsr Stdlib.(23 - m)
  in
  where (u < num u Stdlib.((128 - bias) lsl 23)) sub normal

let saturate q top = where (num q top < q) (num q top) q

(* [f], a float32, stored into the byte float [d] as its code. *)
let to_byte (D.Any dt) f =
  let i = bits f in
  let u = i land 0x7FFFFFFF in
  let nan = num u 0x7F800000 < u in
  let sign = i lsr 31 in
  match dt with
  | D.Float8_e4m3fn ->
      let q = saturate (mini_round f 3 7) 0x7E in
      (sign lsl 7) lor where nan (num q 0x7F) q
  | D.Float8_e5m2 ->
      let q = saturate (mini_round f 2 15) 0x7C in
      let quiet = num u 0x7E lor ((u lsr 21) land 1) in
      (sign lsl 7) lor where nan quiet q
  | _ ->
      let q = saturate (mini_round f 1 1) 7 in
      where nan (num q 0) ((sign lsl 3) lor q)

(* [f], a float32, stored into the narrow float [d]. *)
let encode (D.Any dt as d) f =
  match dt with
  | D.Float16 -> Folded.cast f Float16
  | D.Bfloat16 -> Folded.cast f Bfloat16
  | _ -> Folded.cast (to_byte d f) Uint8

(* Integers

   An integer dtype narrower than 32 bits computes in the 32-bit integer of its
   signedness; int4 and uint4 wrap to four bits on the store. *)

let is_signed (D.Any dt) = D.is D.Signed dt
let is_wide (D.Any dt) = Stdlib.( = ) (D.bits dt) 64

(* [x] as the unsigned bits of its compute type, sign-extended where [d] is
   signed. *)
let lift d x =
  if is_wide d then bits x
  else if is_signed d then Folded.bitcast (Folded.cast x Int32) Uint32
  else Folded.cast x Uint32

(* [x] as the signed or unsigned value of its compute type. *)
let value d x =
  if is_wide d then x else Folded.cast x (if is_signed d then Int32 else Uint32)

(* [r], unsigned bits of 32 or 64, stored into the integer dtype [d] modulo its
   width. *)
let store (D.Any dt as d) r =
  match dt with
  | D.Int4 ->
      let r = Folded.cast r Uint32 in
      Folded.bitcast
        (Folded.cast ((r land 15 lxor num r 8) - num r 8) Uint8)
        Int8
  | D.Uint4 -> Folded.cast (r land 15) Uint8
  | _ ->
      let t = dtype d in
      Folded.bitcast (Folded.cast r (unsigned t)) t

(* [x], an integer of [s], stored into the integer dtype [d] modulo its width:
   sign- or zero-extended to 64 bits first. *)
let wrap s d x =
  let w =
    if is_signed s then Folded.bitcast (Folded.cast x Int64) Uint64
    else Folded.cast x Uint64
  in
  store d w

let int_unary d (k : P.unary) x =
  let zero = num x 0 and one = num x 1 in
  let neg = store d (num (lift d x) 0 - lift d x) in
  match k with
  | Neg -> neg
  | Recip ->
      let unit = if is_signed d then x = one || x = num x (-1) else x = one in
      where unit x zero
  | Abs -> if is_signed d then where (x < zero) neg x else x
  | Sign ->
      if is_signed d then where (x < zero) (num x (-1)) (one_if (zero < x) x)
      else one_if (x <> zero) x
  | Floor | Ceil | Round | Trunc -> x
  | _ -> invalid_arg "Lower_arith: a float kind of an integer"

(* [x] to the power [e], wrapping: tolk's power of the unsigned patterns, which
   squares over the exponent's bits, or multiplies out a constant one, in a type
   whose products wrap. A negative exponent gives 0 but for a base of 1 or -1,
   selected on the signed values. *)
let int_pow d x e =
  let power = store d (Folded.alu (lift d x) Op.Pow [ lift d e ]) in
  if not (is_signed d) then power
  else
    let one = num x 1 and minus = num x (-1) in
    let odd = e land 1 <> num e 0 in
    let inverse =
      where (x = one) one (where (x = minus) (where odd minus one) (num x 0))
    in
    where (e < num e 0) inverse power

(* Integer division: tolk's quotient by 0 is 0 and its remainder the dividend,
   and the least value's quotient by -1 wraps to it and its remainder is 0, as
   nx's are. *)
let int_div d ~rem x y =
  let op = if rem then Op.Truncmod else Op.Truncdiv in
  let q = Folded.alu (value d x) op [ value d y ] in
  store d (if is_wide d then bits q else Folded.bitcast q Uint32)

(* Threefry-2x32 with 20 rounds: the counter and the key are word pairs, the low
   word first, and so is the result. Each group of four rounds gives its
   rotations, then the key words it injects and its count. *)
let schedule =
  [
    ([ 13; 15; 26; 6 ], 1, 2, 1);
    ([ 17; 29; 16; 24 ], 2, 0, 2);
    ([ 13; 15; 26; 6 ], 0, 1, 3);
    ([ 17; 29; 16; 24 ], 1, 2, 4);
    ([ 13; 15; 26; 6 ], 2, 0, 5);
  ]

let threefry counter key =
  let low w = Folded.cast w Uint32 and high w = Folded.cast (w lsr 32) Uint32 in
  let k0 = low key and k1 = high key in
  let ks = [| k0; k1; num k0 0x1BD11BDA lxor k0 lxor k1 |] in
  let round (x0, x1) r =
    let x0 = x0 + x1 in
    (x0, (x1 lsl r) lor (x1 lsr Stdlib.(32 - r)) lxor x0)
  in
  let four xs (rs, a, b, s) =
    let x0, x1 = List.fold_left round xs rs in
    (x0 + ks.(a), x1 + ks.(b) + num x1 s)
  in
  let x0, x1 =
    List.fold_left four (low counter + k0, high counter + k1) schedule
  in
  (Folded.cast x1 Uint64 lsl 32) lor Folded.cast x0 Uint64

let int_binary d (k : P.binary) x y =
  let arith f = store d (f (lift d x) (lift d y)) in
  match k with
  | Add -> arith ( + )
  | Sub -> arith ( - )
  | Mul -> arith ( * )
  | Idiv -> int_div d ~rem:false x y
  | Mod -> int_div d ~rem:true x y
  | Pow -> int_pow d x y
  | Maximum -> where (x < y) y x
  | Minimum -> where (y < x) y x
  | And -> Folded.bitwise_and x y
  | Or -> x lor y
  | Xor -> x lxor y
  | Threefry -> threefry x y
  | Fdiv | Atan2 -> invalid_arg "Lower_arith: a float kind of integers"

(* Booleans

   A boolean is its byte, true where it is not zero: a bitcast keeps the byte,
   and the kinds read its truth and give 0 or 1. *)

let truth x = x <> num x 0

let one = function
  | [ x ] -> x
  | _ -> invalid_arg "Lower_arith: a value of parts"

let byte b = Folded.cast b Uint8

let bool_binary (k : P.binary) x y =
  byte
  @@
  let x = truth x and y = truth y in
  match k with
  | And | Minimum -> x && y
  | Or | Maximum -> x || y
  | Xor -> x lxor y
  | _ -> invalid_arg "Lower_arith: a numeric kind of booleans"

let compare_exact (k : P.compare) x y =
  match k with
  | Equal -> x = y
  | Not_equal -> x <> y
  | Less -> x < y
  | Less_equal -> not_ (y < x)

let bool_compare (k : P.compare) x y =
  let x = truth x and y = truth y in
  match k with
  | Equal -> x = y
  | Not_equal -> x <> y
  | Less -> not_ x && y
  | Less_equal -> not_ x || y

let pair = function
  | [ re; im ] -> (re, im)
  | _ -> invalid_arg "Lower_arith: a complex value"

let unpair (re, im) = [ re; im ]

(* Casts

   A source reads as a float32, a float64, or an integer: a narrow float decodes
   to float32, a complex number reads by its real part, a boolean as 0 or 1. *)

type source = Single of Ops.t | Double of Ops.t | Integer of D.any * Ops.t

let source (D.Any dt as d) xs =
  match (D.kind dt, xs) with
  | Float, [ x ] when D.equal dt D.Float64 -> Double x
  | Float, [ x ] when D.equal dt D.Float32 -> Single x
  | Float, [ x ] -> Single (decode d x)
  | Complex, re :: _ when D.equal dt D.Complex128 -> Double re
  | Complex, re :: _ -> Single re
  | (Signed | Unsigned), [ x ] -> Integer (d, x)
  | Boolean, [ x ] -> Integer (D.Any D.Uint8, byte (truth x))
  | _ -> invalid_arg "Lower_arith: parts of another dtype"

let node_of = function Single x | Double x | Integer (_, x) -> x

(* The bounds of an integer dtype, from its width: its least value and the
   power of two past its greatest. A sub-byte dtype's are its own, not those of
   the byte that holds it. *)
let bounds (D.Any dt) =
  let w = D.bits dt and power n = Bigint.shift_left Bigint.one n in
  if D.is D.Signed dt then
    (Bigint.neg (power Stdlib.(w - 1)), power Stdlib.(w - 1))
  else (Bigint.zero, power w)

(* A float truncated toward zero into the integer dtype [d], saturated to its
   range, NaN giving 0. Only values in range convert, since C leaves the others
   undefined. The bounds are powers of two, which a float holds exactly. *)
let truncate d x =
  let t = dtype d in
  let least, past = bounds d in
  let bound v = Shape.const_like x (`Float (Bigint.to_float v)) in
  let nan = is_nan x
  and low = x < bound least
  and high = not_ (x < bound past) in
  let safe = where (nan || low || high) (Shape.const_like x (`Float 0.)) x in
  let edge v = Shape.const_like ~dtype:t x (`Int v) in
  let in_range = Folded.cast safe t in
  where nan (edge Bigint.zero)
    (where low (edge least) (where high (edge (Bigint.pred past)) in_range))

let to_float32 = function
  | Single x -> x
  | Double x | Integer (_, x) -> Folded.cast x Float32

let to_float64 = function
  | Single x | Integer (_, x) -> Folded.cast x Float64
  | Double x -> x

(* [s] stored into [d], neither complex nor boolean. *)
let store_real (D.Any dt as d) s =
  match dt with
  | D.Float64 -> to_float64 s
  | D.Float32 -> to_float32 s
  | _ when narrow d -> (
      match s with
      | Single x -> encode d x
      | Double x | Integer (_, x) -> encode d (Decomp_dtype.narrow x Float32))
  | _ -> (
      match s with
      | Single x | Double x -> truncate d x
      | Integer (si, x) -> wrap si d x)

let is_zero x =
  if Dtype.is_float (Ops.dtype x) then x = Shape.const_like x (`Float 0.)
  else x = num x 0

let cast_parts ~src:(D.Any s as src) (D.Any dt as d) xs =
  match D.kind dt with
  | _ when D.equal s dt -> xs
  | Boolean when D.is D.Complex s ->
      let re, im = pair xs in
      [ byte (not_ (is_zero re && is_zero im)) ]
  | Boolean when D.is D.Boolean s -> [ byte (truth (one xs)) ]
  | Boolean -> [ byte (not_ (is_zero (node_of (source src xs)))) ]
  | Complex when D.is D.Complex s ->
      List.map (fun x -> Folded.cast x (dtype d)) xs
  | Complex ->
      let part =
        if D.equal dt D.Complex128 then D.Any D.Float64 else D.Any D.Float32
      in
      let re = store_real part (source src xs) in
      [ re; Shape.const_like re (`Float 0.) ]
  | _ -> [ store_real d (source src xs) ]

(* Bitcasts

   A value's bits as the unsigned integer of its width, a sub-byte code in the
   low bits of a byte, and back. A complex64 number is its real part's bits in
   the low word, as the host stores it. *)

let raw (D.Any dt) xs =
  match (dt, xs) with
  | D.Complex64, [ re; im ] ->
      (Folded.cast (bits im) Uint64 lsl 32) lor Folded.cast (bits re) Uint64
  | D.Int4, [ x ] -> bits x land 15
  | _, [ x ] -> bits x
  | _ -> invalid_arg "Lower_arith: parts of another dtype"

let of_raw (D.Any dt as d) r =
  match dt with
  | D.Complex64 ->
      [ f32 (Folded.cast r Uint32); f32 (Folded.cast (r lsr 32) Uint32) ]
  | D.Int4 -> [ store d r ]
  | _ -> [ of_bits (dtype d) r ]

let bitcast_parts ~src:(D.Any s as src) (D.Any dt as d) xs =
  if D.equal s dt then xs else of_raw d (raw src xs)

(* Kinds

   A kind takes and gives each value as its parts ({!parts}). A narrow float's
   kind computes on its decoded float32s and encodes its result once. *)

let widen d x = if narrow d then decode d x else x

(* float16 and bfloat16 are held in their own types, so a negation and an
   absolute value, which act on the sign bit alone, act on theirs: a NaN keeps
   its bits, where through float32 a folded conversion of a signalling NaN
   constant would quiet it. *)
let held16 (D.Any dt) =
  match dt with D.Float16 | D.Bfloat16 -> true | _ -> false

let narrowed d f xs =
  let y = f (List.map (widen d) xs) in
  if narrow d then encode d y else y

(* Fma at a narrow float rounds its exact value once.

   - float16 and bfloat16, held in their own types, give a Mulacc of that
     type, which tolk's codegen rounds once on every target
     (pm_narrow_mulacc in Codegen.full_rewrite_to_sink).
   - float8_e4m3fn and float4_e2m1fn give a Mulacc of their decoded
     float32s, encoded after: two roundings that equal one on every triple
     of codes, each format checked exhaustively against the exact value.
   - float8_e5m2, held as bytes, has products of at most 6 bits in
     [2^-32, 2^32), exact and normal in a float32, and sums below 2^33, so
     TwoSum's error is exact: the sum rounded to odd from it, stepped one
     float32 toward zero where the error has the other sign and its last
     bit set where the error is not zero, encodes once (Boldo and
     Melquiond, "Emulation of FMA and correctly-rounded sums: proved
     algorithms using rounding to odd", IEEE Trans. Computers 57(4), 2008,
     Theorem 3). A NaN or an infinity makes the error NaN, which no
     comparison holds, so the sum passes. Rounded to nearest in a float32
     first, 1.5 * 2^-7 * -1.25 * 2^15 + 2^-16 would give -512, not -448. *)
let fma_e5m2 d a b c =
  let a = decode d a and b = decode d b and c = decode d c in
  let r, e = Lower_real.two_sum (a * b) c in
  let zero = Shape.const_like e (`Float 0.) in
  let below = e < zero and above = zero < e in
  let toward_zero = (below && zero < r) || (above && r < zero) in
  let u = bits r in
  encode d
    (f32 (where toward_zero (u - num u 1) u lor one_if (below || above) u))

let fma_narrow (D.Any dt as d) a b c =
  match dt with
  | D.Float16 | D.Bfloat16 -> Lower_real.fma a b c
  | D.Float8_e5m2 -> fma_e5m2 d a b c
  | _ -> encode d (Lower_real.fma (decode d a) (decode d b) (decode d c))

let op1 (k : P.op1) ~src:(D.Any s as src) dt xs =
  match k with
  | Copy -> xs
  | Cast -> cast_parts ~src dt xs
  | Bitcast -> bitcast_parts ~src dt xs
  | Unary ((Neg | Abs) as u) when held16 src -> [ Lower_real.unary u (one xs) ]
  | Unary u -> (
      match D.kind s with
      | Float -> [ narrowed src (fun xs -> Lower_real.unary u (one xs)) xs ]
      | Complex -> unpair (Lower_complex.unary u (pair xs))
      | Signed | Unsigned -> [ int_unary src u (one xs) ]
      | Boolean -> invalid_arg "Lower_arith: a numeric kind of booleans")

let op2 (k : P.op2) (D.Any s as d) xs ys =
  match (k, D.kind s) with
  | Binary b, Float ->
      [
        narrowed d
          (function [ x; y ] -> Lower_real.binary b x y | _ -> assert false)
          (xs @ ys);
      ]
  | Binary b, Complex -> unpair (Lower_complex.binary b (pair xs) (pair ys))
  | Binary b, (Signed | Unsigned) -> [ int_binary d b (one xs) (one ys) ]
  | Binary b, Boolean -> [ bool_binary b (one xs) (one ys) ]
  | Compare c, Float ->
      [ byte (Lower_real.compare c (widen d (one xs)) (widen d (one ys))) ]
  | Compare c, Complex -> [ byte (Lower_complex.compare c (pair xs) (pair ys)) ]
  | Compare c, (Signed | Unsigned) ->
      [ byte (compare_exact c (one xs) (one ys)) ]
  | Compare c, Boolean -> [ byte (bool_compare c (one xs) (one ys)) ]

let binary k d xs ys = op2 (Binary k) d xs ys

let op3 (k : P.op3) (D.Any s as d) cs xs ys =
  match (k, cs) with
  | Where, [ c ] -> List.map2 (where (truth c)) xs ys
  | Fma, _ when narrow d -> [ fma_narrow d (one cs) (one xs) (one ys) ]
  | Fma, _ when D.is D.Float s ->
      [
        narrowed d
          (function [ a; b; c ] -> Lower_real.fma a b c | _ -> assert false)
          (cs @ xs @ ys);
      ]
  | Fma, _ ->
      let a = one cs and b = one xs and c = one ys in
      [ store d ((lift d a * lift d b) + lift d c) ]
  | Where, _ -> invalid_arg "Lower_arith: a condition of parts"

(* Leaves *)

let broadcast c s =
  let dims = List.map (fun n -> Ops.Int n) (Array.to_list s) in
  Shape.expand (Shape.reshape c (List.map (fun _ -> Ops.Int 1) dims)) dims

(* [word b] is the bytes [b], in the host's order, as an unsigned integer. *)
let word b =
  let n = ref Bigint.zero in
  for i = Stdlib.(String.length b - 1) downto 0 do
    n := Bigint.add (Bigint.shift_left !n 8) (Bigint.of_int (Char.code b.[i]))
  done;
  !n

(* [value tdt b] is the constant of [tdt] whose bits are [b]. A float is its
   bits' integer read as [tdt], which keeps a NaN's sign and payload. *)
let value tdt b : Dtype.const =
  let w = `Int (word b) in
  if Dtype.is_float tdt then (Dtype.bitcast (unsigned tdt) tdt w :> Dtype.const)
  else (Dtype.truncate tdt w :> Dtype.const)

(* [values d b] is the constant of each part of the element of [d] whose bits
   are [b]. *)
let values (D.Any dt as d) b =
  let parts =
    match dt with
    | D.Int4 ->
        (* The code's low four bits, sign-extended. *)
        let c = Stdlib.(Char.code b.[0] land 0xf) in
        [ String.make 1 (Char.chr Stdlib.(if c >= 8 then c + 0xf0 else c)) ]
    | _ when is_complex d ->
        let h = Stdlib.(String.length b / 2) in
        [ String.sub b 0 h; String.sub b h h ]
    | _ -> [ b ]
  in
  List.map (value (dtype d)) parts

let const d b s =
  List.map (fun c -> broadcast (Ops.const ~dtype:(dtype d) c) s) (values d b)

let fill dt x = values (D.Any dt) (P.bits dt x)

let coord s a =
  let r = Array.length s in
  let v = Shape.arange ~dtype:Int64 s.(a) in
  Shape.expand
    (Shape.reshape v
       (List.init r (fun j -> Ops.Int (if Stdlib.(j = a) then s.(a) else 1))))
    (List.map (fun n -> Ops.Int n) (Array.to_list s))

(* Programs *)

(* The parts of each output of [p], its leaves' parts given by [leaf]. *)
let run (p : P.t) leaf =
  let dtype_of i = P.dtype p i in
  let values = Array.make (Iarray.length p.nodes) [] in
  Iarray.iteri
    (fun i (n : P.node) ->
      values.(i) <-
        (match n with
        | (In _ | Coord _ | Const _) as n -> leaf n
        | Op1 (k, dt, j) -> op1 k ~src:(dtype_of j) dt values.(j)
        | Op2 (k, j, l) -> op2 k (dtype_of j) values.(j) values.(l)
        | Op3 (k, j, l, m) ->
            op3 k (dtype_of l) values.(j) values.(l) values.(m)))
    p.nodes;
  Iarray.to_array p.outs |> Array.map (fun o -> values.(o))

let prog (p : P.t) s ins =
  if Stdlib.(Array.length ins <> Iarray.length p.ins) then
    invalid_arg "Lower_arith.prog: one node per operand";
  let leaf : P.node -> _ = function
    | In k -> parts (Iarray.get p.ins k) ins.(k)
    | Coord a -> [ coord s a ]
    | Const (dt, b) -> const dt b s
    | _ -> assert false
  in
  let outs = run p leaf in
  Array.mapi (fun i v -> of_parts (P.dtype p (Iarray.get p.outs i)) v) outs

let scalar (p : P.t) ~coord ins =
  if Stdlib.(Array.length ins <> Iarray.length p.ins) then
    invalid_arg "Lower_arith.scalar: one element per operand";
  let leaf : P.node -> _ = function
    | In k -> ins.(k)
    | Coord a -> [ coord a ]
    | Const (dt, b) ->
        List.map (fun c -> Ops.const ~dtype:(dtype dt) c) (values dt b)
    | _ -> assert false
  in
  run p leaf

let cast ~src dt x = of_parts dt (cast_parts ~src dt (parts src x))

(* Bitcasts across widths

   A value's elements lie in bytes in C order: an element of a byte or more as
   its bytes, low first, and a sub-byte one [8 / bits] to a byte, the first in
   the low bits. A bitcast reads those bits in another dtype. Nodes of a byte or
   more are read through tolk's bitcast, which resizes the last axis by the
   ratio of its types' sizes; sub-byte codes are split from their bytes and
   joined into them by shifts. *)

(* The shifts [0; b; ...; (k - 1) b] along the last axis, of [k], of the
   unsigned [u]'s shape. *)
let shifts b u =
  let s = Shape.shape u in
  let r = List.length s in
  let k = extent u Stdlib.(r - 1) in
  let along =
    List.init r (fun i -> Ops.Int (if Stdlib.(i = r - 1) then k else 1))
  in
  Shape.expand
    (Shape.reshape
       (Shape.arange ~step:b ~dtype:(Ops.dtype u) Stdlib.(k * b))
       along)
    s

(* [split b k c] is each element of the unsigned codes [c] as [k] codes of [b]
   bits along a new last axis, the first from the low bits. Codes and bytes
   stay [Uint8]: a node of a sub-byte dtype holds its code masked, so no shift
   or sum of disjoint fields passes 255, and C's promotion to [int] changes
   nothing. *)
let split b k c =
  let s = Shape.shape c in
  let wide = Shape.expand (Shape.unsqueeze c (-1)) (s @ [ Ops.Int k ]) in
  Folded.shr wide (shifts b wide) land Stdlib.((1 lsl b) - 1)

(* [join b c] is [split]'s inverse: the codes of [b] bits along [c]'s last axis
   as one code, the first in the low bits, of [c]'s shape without that axis. *)
let join b c =
  let s = Shape.shape c in
  let r = List.length s in
  Shape.reshape
    (Shape.rop (Folded.shl c (shifts b c)) Op.Add [ Stdlib.(r - 1) ])
    (List.filteri (fun i _ -> Stdlib.(i < r - 1)) s)

let bitcast ~src:(D.Any s as src) (D.Any t as d) shape x =
  let open Stdlib in
  let bs = D.bits s and bt = D.bits t in
  if bs = bt then of_parts d (bitcast_parts ~src d (parts src x))
  else
    let ints l = List.map (fun n -> Ops.Int n) l in
    let shape = Array.to_list shape in
    let r = List.length shape in
    (* Each element of [front] holds [per] bits: the operand's elements of a
       narrowing, a widening's result's. *)
    let front =
      if bs > bt then shape else List.filteri (fun i _ -> i < r - 1) shape
    in
    let out = if bs > bt then shape @ [ bs / bt ] else front in
    let per = Int.max bs bt in
    let size d = Dtype.itemsize (dtype d) * 8 in
    let code y = one (of_raw d y) in
    let node =
      if bs < 8 && bt < 8 then
        let c = raw src [ x ] in
        if bs > bt then code (split bt (bs / bt) c) else code (join bs c)
      else
        let words () = Shape.reshape x (ints (front @ [ per / size src ])) in
        if bs >= 8 && bt >= 8 then Folded.bitcast (words ()) (dtype d)
        else
          let bytes =
            if bs >= 8 then Folded.bitcast (words ()) Uint8
            else
              let c = raw src [ x ] in
              join bs (Shape.reshape c (ints (front @ [ per / 8; 8 / bs ])))
          in
          if bt >= 8 then Folded.bitcast bytes (dtype d)
          else code (split bt (8 / bt) bytes)
    in
    Shape.reshape node (dims d (Array.of_list out))

(* Widened reads

   A cast into a dtype that holds each of its operand's values lowers to a cast,
   a boolean's truth test then its cast, or a narrow float's decode, then a
   cast: nodes that read its operand's node alone, along a path of sources the
   lowering fixes. [widened] follows each pair's path from [u] to a candidate
   and builds that pair's cast of it, which is [u] exactly when it is [u]'s
   node, as nodes are hash-consed. *)

(* Stdlib's comparisons and connectives, which this file's node operators
   shadow. *)
open Stdlib

let widens (D.Any s) (D.Any d) = D.exact s d && D.bits s < D.bits d

(* A pair's cast as a path: the operation of the cast's node, and from it to its
   operand's node each step's operation and the index of the source taken. *)
type path = { src : D.any; dst : D.any; root : Op.t; steps : (Op.t * int) list }

(* The first path from [u] down to [p], by levels, so the shortest. *)
let path_to p u =
  let seen = Ops.Tbl.create 16 in
  let rec level = function
    | [] -> None
    | paths -> (
        match List.find_opt (fun (v, _) -> v == p) paths with
        | Some (_, steps) -> Some (List.rev steps)
        | None ->
            let below (v, steps) =
              List.filter
                (fun (w, _) ->
                  let novel = not (Ops.Tbl.mem seen w) in
                  if novel then Ops.Tbl.add seen w ();
                  novel)
                (List.mapi (fun i w -> (w, (Ops.op v, i) :: steps)) (Ops.src v))
            in
            level (List.concat_map below paths))
  in
  level [ (u, []) ]

(* The paths of the widening pairs of real dtypes whose cast makes a node of
   tolk's type [t] and computes. *)
let paths_into t =
  let reals = List.filter (fun (D.Any d) -> not (D.is D.Complex d)) D.all in
  let path src dst =
    let p = Shape.param ~shape:[ Ops.Int 4 ] 0 (dtype src) in
    let u = cast ~src dst p in
    match path_to p u with
    | None | Some [] -> None
    | Some steps -> Some { src; dst; root = Ops.op u; steps }
  in
  List.concat_map
    (fun s ->
      List.filter_map
        (fun d ->
          if widens s d && Dtype.equal (dtype d) t then path s d else None)
        reals)
    reals

(* The paths into each type a compilation has asked for, built on first use so
   that a program that compiles no widening builds none. A domain that loses the
   race to add a type built the same paths. *)
let built : (Dtype.t * path list) list Atomic.t = Atomic.make []

let rec paths t =
  let known = Atomic.get built in
  match List.find_opt (fun (t', _) -> Dtype.equal t t') known with
  | Some (_, ps) -> ps
  | None ->
      let ps = paths_into t in
      if Atomic.compare_and_set built known ((t, ps) :: known) then ps
      else paths t

(* The node a path reaches from [u], where each node on the way has the path's
   operation and source. *)
let rec follow u = function
  | [] -> Some u
  | (op, i) :: rest -> (
      if not (Op.equal (Ops.op u) op) then None
      else
        match List.nth_opt (Ops.src u) i with
        | Some v -> follow v rest
        | None -> None)

let widened u =
  let op = Ops.op u in
  let narrowest best { src = D.Any s as src; dst; root; steps } =
    let narrower =
      match best with Some (D.Any b, _) -> D.bits s < D.bits b | None -> true
    in
    if (not (Op.equal root op)) || not narrower then best
    else
      match follow u steps with
      | Some x
        when Dtype.equal (Ops.dtype x) (dtype src) && cast ~src dst x == u ->
          Some (src, x)
      | _ -> best
  in
  Option.map snd (List.fold_left narrowest None (paths (Ops.dtype u)))
