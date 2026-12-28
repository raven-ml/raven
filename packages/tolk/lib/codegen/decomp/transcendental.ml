(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC AND SunPro
  ---------------------------------------------------------------------------*)

(* The coefficients of the sine, cosine and logarithm kernels, and the split of
   [1/ln 2] in [xlog2], are fdlibm's ([k_sin.c], [k_cos.c], [k_log.h],
   [e_log2.c], [e_log2f.c]), which carry this notice:

   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed
   at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy,
   modify, and distribute this software is freely granted, provided that this
   notice is preserved. *)

open Ops
open Shape

(* Types

   The functions compute in float32 and float64, of single and double
   precision. *)

type precision = Single | Double

let transcendental_dtypes = Dtype.[ Float32; Float64 ]

let not_in what dt =
  invalid_arg (Format.asprintf "%a is not %s" Dtype.pp dt what)

let precision d =
  match dtype d with
  | Float32 -> Single
  | Float64 -> Double
  | dt -> not_in "a float32 or float64" dt

let float_of : precision -> Dtype.t = function
  | Single -> Float32
  | Double -> Float64

(* [int_like_width d] is the signed integer type of [d]'s width. *)
let int_like_width d : Dtype.t =
  match precision d with Single -> Int32 | Double -> Int64

let float_like u x = const_like u (`Float x)
let int_like u n = const_like u (`Int (Bigint.of_int n))

(* inf to inf, -inf to neg_inf, NaN to nan, anything else to ratio. *)
let lazy_map_numbers x ~inf ~neg_inf ~nan ratio =
  where
    O.(x <> float infinity)
    (where O.(x <> x) nan (where O.(x <> float neg_infinity) ratio neg_inf))
    inf

(* Bit manipulation *)

let mantissa_bits dt = snd (Dtype.finfo dt)

let exponent_bias dt =
  let fnuz = Dtype.mem dt Dtype.fp8_fnuz in
  (1 lsl (fst (Dtype.finfo dt) - 1)) - if fnuz then 0 else 1

let exponent_mask dt = (1 lsl fst (Dtype.finfo dt)) - 1

let pow2 y =
  if y < 0 then invalid_arg (Printf.sprintf "negative shift %d" y);
  const (`Int (Bigint.shift_left Bigint.one y))

let shr x y = O.(x // pow2 y)
let shl x y = O.(x * pow2 y)

(* [rintk d] is [d] plus a half of its sign, rounded in [d]'s type and
   truncated. *)
let rintk d =
  let half = where O.(d < float 0.) (float_like d (-0.5)) (float_like d 0.5) in
  cast O.(d + half) (int_like_width d)

(* [pow2if q dt] is [2^q] in [dt], for [q], an integer of [dt]'s width, in the
   range of [dt]'s normal exponents. *)
let pow2if q dt =
  bitcast (shl O.(q + int (exponent_bias dt)) (mantissa_bits dt)) dt

let ilogb2k d =
  let dt = dtype d in
  let dint = bitcast d (int_like_width d) in
  O.(
    (shr dint (mantissa_bits dt) land int (exponent_mask dt))
    - int (exponent_bias dt))

let ldexp3k d e =
  let dt = dtype d in
  let m2 = shl (cast e (int_like_width d)) (mantissa_bits dt) in
  bitcast O.(bitcast d (int_like_width d) + m2) dt

let ldexp2k d e =
  O.(d * pow2if (shr e 1) (dtype d) * pow2if (e - shr e 1) (dtype d))

(* [frexp v] is [(m, e)] with [|v| = |m| 2^e] and [0.5 <= |m| < 1], for a normal
   [v]. [e] is unsigned and wraps around for [|v| < 0.5]. *)
let frexp v =
  let dt = dtype v in
  (* m1 keeps the mantissa, and the sign except in float64; m2 sets the exponent
     that puts the mantissa in [0.5, 1). *)
  let ((m1, m2, bits_dt) : _ * _ * Dtype.t) =
    match precision v with
    | Double -> (0x000FFFFFFFFFFFFF, 0x3FE0000000000000, Uint64)
    | Single -> (0x807FFFFF, 0x3F000000, Uint32)
  in
  let bits = bitcast v bits_dt in
  let exponent = O.(shr bits (mantissa_bits dt) land int (exponent_mask dt)) in
  let mantissa = bitcast O.(bits land int m1 lor int m2) dt in
  (mantissa, O.(exponent - int (exponent_bias dt) + int 1))

(* Argument reductions

   A reduction of [d] is [(r, r_lo, q)] with [d = q pi/2 + r + r_lo], [r] the
   remainder rounded and [r_lo] the rest. The quadrant of [d] is [q] modulo
   4. *)

(* 1/(2pi) in 32-bit words, the first its integer part: 1312 bits, as a
   float64's greatest exponent needs *)
let one_over_two_pi =
  [|
    0x00000000;
    0x28be60db;
    0x9391054a;
    0x7f09d5f4;
    0x7d4d3770;
    0x36d8a566;
    0x4f10e410;
    0x7f9458ea;
    0xf7aef158;
    0x6dc91b8e;
    0x909374b8;
    0x01924bba;
    0x82746487;
    0x3f877ac7;
    0x2c4a69cf;
    0xba208d7d;
    0x4baed121;
    0x3a671c09;
    0xad17df90;
    0x4e64758e;
    0x60d4ce7d;
    0x272117e2;
    0xef7e4a0e;
    0xc7fe25ff;
    0xf7816603;
    0xfbcbc462;
    0xd6829b47;
    0xdb4d9fb3;
    0xc9f2c26d;
    0xd3d18fd9;
    0xa797fa8b;
    0x5d49eeb1;
    0xfaf97c5e;
    0xcf41ce7d;
    0xe294a4ba;
    0x9afed7ec;
    0x47e35742;
    0x1580cc11;
    0xbf1edaea;
    0xfc33ef08;
    0x26bd0d87;
    0x6a78e458;
  |]

(* [turn_fraction d] is [(zh, zl, p)]: the fraction of a turn in [d >= 1], to
   128 bits in the 64-bit words [zh] and [zl], and [d]'s precision [p]. *)
let turn_fraction d =
  (* d = m * 2^(e - w), the integer m of w bits in k words of 32 bits *)
  let p = precision d in
  let w, k, max_exp =
    match p with Single -> (24, 1, 128) | Double -> (53, 2, 1024)
  in
  let f, e = frexp d in
  let m = cast O.(f * float (Float.ldexp 1. w)) Uint64 in
  let ms =
    let low = O.(m land int 0xffffffff) in
    if k = 1 then [ low ] else [ low; shr m 32 ]
  in
  (* d/(2pi) * 2^128 mod 2^128 comes from the words of 1/(2pi) at d's exponent,
     with g words below it for the carries *)
  let g = 2 in
  let l = 4 + k + g in
  let shift = 128 - w in
  let e = maximum O.(cast e Int32 + int shift) (int 0) in
  let i = O.(e // int 32) and s = cast O.(e land int 31) Uint64 in
  (* [a.(j)] is the word [i + j - 3] of the table, 0 outside it. The window of
     [l + 1] words at 0 moves to [i] by each bit of [i] from the highest, as a
     barrel shifter does, so a word takes one selection per bit of [i] where a
     comparison with each position takes 34 in float64. [i] is greatest at a
     frexp exponent of [max_exp + 1], an infinity's. *)
  let at n =
    let n = n - 3 in
    let inside = n >= 0 && n < Array.length one_over_two_pi in
    int ~dtype:Uint64 (if inside then one_over_two_pi.(n) else 0)
  in
  let rec shifted window step =
    if step = 0 then window
    else
      let set = O.(i land int step <> int 0) in
      let move m =
        let stay = window.(m) and moved = window.(m + step) in
        if moved == stay then stay else where set moved stay
      in
      shifted (Array.init (l + step) move) (step / 2)
  in
  let rec above n p = if p > n then p else above n (2 * p) in
  let size = above ((max_exp + 1 + shift) / 32) 1 in
  let a = shifted (Array.init (l + size) at) (size / 2) in
  let b =
    List.init l (fun j ->
        let next = a.(j + 1) in
        O.((a.(j) lsl s) lor (next lsr (int 32 - s)) land int 0xffffffff))
  in
  (* columns of 32 bits, from g + 1 words below the binary point to the top
     word *)
  let terms = Array.make (g + 5) [] in
  let push c t = terms.(c + g + 1) <- terms.(c + g + 1) @ [ t ] in
  List.iteri
    (fun k mk ->
      List.iteri
        (fun j bj ->
          let p = O.(mk * bj) and c = k - j + 3 in
          if -g - 1 <= c && c <= 3 then push c O.(p land int 0xffffffff);
          if -g - 1 <= c + 1 && c + 1 <= 3 then push (c + 1) (shr p 32))
        b)
    ms;
  let z, _ =
    Array.fold_left
      (fun (z, carry) ts ->
        let col =
          match ts @ carry with
          | t :: rest -> List.fold_left add t rest
          | [] -> invalid_arg "an empty column"
        in
        (O.(col land int 0xffffffff) :: z, [ shr col 32 ]))
      ([], []) terms
  in
  (* [z] holds the columns from the top *)
  let zh, zl =
    match z with
    | z3 :: z2 :: z1 :: z0 :: _ -> (O.(shl z3 32 lor z2), O.(shl z1 32 lor z0))
    | _ -> invalid_arg "fewer than four columns"
  in
  (zh, zl, p)

(* [round_to p c] is [c] rounded to the precision [p]. *)
let round_to p c =
  match p with
  | Double -> c
  | Single -> Int32.float_of_bits (Int32.bits_of_float c)

(* Dekker's factor, [2^ceil(n/2) + 1] for [n] bits of significand, splits a
   float into halves whose products are exact. *)
let splitter = function Double -> 134217729. | Single -> 4097.

(* [2pi/2^64] to twice the precision [p]: its leading part [k] in halves [(k_hi,
   k_lo)], and the rest. *)
let turn_unit p =
  let pi_lo = 1.2246467991473532e-16 in
  let k = round_to p (Float.ldexp (2. *. Float.pi) (-64)) in
  let c = round_to p (k *. splitter p) in
  let k_hi = round_to p (c -. round_to p (c -. k)) in
  let rest = (2. *. Float.pi) -. Float.ldexp k 64 +. (2. *. pi_lo) in
  (k, k_hi, k -. k_hi, Float.ldexp rest (-64))

(* [fast_two_sum a b] is [(s, e)] with [s = a + b] rounded and [s + e] exact,
   for [a] zero or of an exponent at least [b]'s. *)
let fast_two_sum a b =
  let s = O.(a + b) in
  (s, O.(b - (s - a)))

(* [radians hi zl p] is the angle of [hi + zl 2^-64] units of [2^-64] turn, for
   a signed [hi] below [2^62] in magnitude, as [(r, r_lo)]: [r] rounded once to
   the precision [p], and the rest. The fraction is summed in two floats, from
   parts that convert exactly and whose sums are each exact as a rounded sum and
   its error, then multiplied by [2pi/2^64] in two floats. *)
let radians hi zl p =
  let low n = O.(hi land int Stdlib.((1 lsl n) - 1)) in
  (* each part a count of units of 2^e *)
  let first, rest =
    match p with
    | Double -> ((shr hi 32, 32), [ (low 32, 0); (shr zl 11, -53) ])
    | Single ->
        ( (shr hi 42, 42),
          [
            (O.(shr hi 21 land int 0x1fffff), 21); (low 21, 0); (shr zl 43, -43);
          ] )
  in
  let term (c, e) = O.(cast c (float_of p) * float (Float.ldexp 1. e)) in
  let sum (s, e) part =
    let s, e' = fast_two_sum s (term part) in
    (s, O.(e + e'))
  in
  let t = term first in
  let s, e = List.fold_left sum (t, float_like t 0.) rest in
  let k, k_hi, k_lo, k_rest = turn_unit p in
  let c = O.(s * float (splitter p)) in
  let s_hi = O.(c - (c - s)) in
  let s_lo = O.(s - s_hi) in
  let prod = O.(s * float k) in
  let prod_err =
    O.(
      (s_hi * float k_hi)
      - prod
      + (s_hi * float k_lo)
      + (s_lo * float k_hi)
      + (s_lo * float k_lo))
  in
  fast_two_sum prod O.(prod_err + (s * float k_rest) + (e * float k))

(* [payne_hanek d] reduces a [d >= 1], infinities excluded, to [|r| <= pi/4]. It
   multiplies [d]'s whole mantissa by the bits of [1/(2pi)] at its exponent, to
   128 bits of the fraction, which keeps [r] within an ulp of the exact
   remainder whatever [d]'s magnitude. *)
let payne_hanek d =
  let zh, zl, p = turn_fraction d in
  (* The quotient rounds to the nearest quadrant: from half a quadrant up, the
     remainder is the fraction less a quadrant. *)
  let half = O.(shr zh 61 land int 1) in
  let q = cast O.(shr zh 62 + half) Int32 in
  let hi =
    O.(cast (zh land int 0x3fffffffffffffff) Int64 - shl (cast half Int64) 62)
  in
  let r, r_lo = radians hi zl p in
  (r, r_lo, q)

(* [cody_waite p d] reduces a [|d| <= 39800] of the precision [p] to [|r| <=
   pi/4 + (pi/2) u], where [u], the error of the quotient, is below [2.1e-3] in
   float32 and [4e-12] in float64. [q pi/2] is subtracted in four parts: those
   of float32 have 8, 9, 9 and 24 bits, those of float64 25, 24, 25 and 52, so
   that the products by a quotient below 2^15 are exact but the last, and so are
   the first two differences. The third rounds once the remainder is large
   enough; its error is carried to the last. *)
let cody_waite p d =
  let a, b, c, last =
    match p with
    | Double ->
        ( 1.5707963109016418457,
          1.5893254712295856735e-08,
          6.123233932053594251e-17,
          6.368317163510949908e-25 )
    | Single ->
        ( 1.5703125,
          0.00048351287841796875,
          3.13855707645416259765e-07,
          6.077100628276710381e-11 )
  in
  let quadrant = rintk O.(d * float 0.636619772367581343075535053490057448) in
  let q = cast quadrant (dtype d) in
  let x = O.((q * float (-.a)) + d) in
  let x = O.((q * float (-.b)) + x) in
  let x, e = fast_two_sum x O.(q * float (-.c)) in
  let r, r_lo = fast_two_sum x O.(e + (q * float (-.last))) in
  (r, r_lo, cast quadrant Int32)

(* Polynomials *)

(* [poly_n x [c0; c1; ...; cn]] is [c0 x^n + c1 x^(n-1) + ... + cn], by Horner's
   rule, each step a product and a sum, or with [fused] one multiply-add. *)
let poly_n ?(fused = false) x = function
  | c :: cs when fused ->
      let step acc c = alu acc Op.Mulacc [ x; float_like x c ] in
      List.fold_left step (float_like x c) cs
  | c :: cs ->
      List.fold_left (fun acc c -> O.((acc * x) + float c)) (float c) cs
  | [] -> invalid_arg "a polynomial without coefficients"

(* Sine and cosine of a remainder

   On [[-pi/4, pi/4]], the sine is [r + r^3 S(r^2)] and the cosine [1 - r^2/2 +
   r^4 C(r^2)], with fdlibm's minimax coefficients ([__kernel_sin],
   [__kernel_cos]), in float32 the leading ones rounded. The leading term of
   each is exact and the others small, so that only the last addition rounds at
   the result's scale; the cosine adds back the rounding of [1 - r^2/2] ([w]
   below), which is not small. Both take the remainder as [r + r_lo], its
   rounding [r_lo] first order: the remainder rounded alone costs up to an ulp
   of the result. *)

let sin_kernel p r r_lo z =
  let s =
    match p with
    | Double ->
        [
          1.58969099521155010221e-10;
          -2.50507602534068634195e-08;
          2.75573137070700676789e-06;
          -1.98412698298579493134e-04;
          8.33333333332248946124e-03;
        ]
    | Single ->
        [
          2.75573137070700676789e-06;
          -1.98412698298579493134e-04;
          8.33333333332248946124e-03;
        ]
  in
  let v = O.(z * r) in
  O.(
    r
    - ((z * ((float 0.5 * r_lo) - (v * poly_n z s)))
      - r_lo
      - (v * float (-1.66666666666666324348e-01))))

let cos_kernel p r r_lo z =
  let c =
    match p with
    | Double ->
        [
          -1.13596475577881948265e-11;
          2.08757232129817482790e-09;
          -2.75573143513906633035e-07;
          2.48015872894767294178e-05;
          -1.38888888888741095749e-03;
          4.16666666666666019037e-02;
        ]
    | Single ->
        [
          -2.75573143513906633035e-07;
          2.48015872894767294178e-05;
          -1.38888888888741095749e-03;
          4.16666666666666019037e-02;
        ]
  in
  let h = O.(float 0.5 * z) in
  let w = O.(float 1. - h) in
  O.(w + (float 1. - w - h + ((z * z * poly_n z c) - (r * r_lo))))

(* Functions *)

(* The sine of [d = q pi/2 + r] is that of [r] or its cosine, by the parity of
   [q], negated in the lower half-turn. *)
let xsin ?(fast = false) ?(switch_over = 30.0) d =
  let p = precision d in
  let bounded =
    Dtype.Value.(`Float (-.switch_over) < vmin d && vmax d < `Float switch_over)
  in
  let fast = fast || bounded in
  let zero = float_like d 0. in
  let x = lazy_map_numbers d ~inf:zero ~neg_inf:zero ~nan:zero d in
  let x_sign = where O.(x < int 0) (int_like x (-1)) (int_like x 1) in
  let x_abs = O.(x * x_sign) in
  let r, r_lo, q =
    if fast then cody_waite p x_abs
    else
      (* Payne-Hanek takes angles from 1 on; the smaller ones take Cody-Waite,
         precise below the switch-over. *)
      let r, r_lo, q = cody_waite p x_abs
      and r', r_lo', q' = payne_hanek x_abs in
      let small = O.(x_abs < float switch_over) in
      (where small r r', where small r_lo r_lo', where small q q')
  in
  let z = O.(r * r) in
  let s =
    where
      O.(q land int 1 <> int 0)
      (cos_kernel p r r_lo z) (sin_kernel p r r_lo z)
  in
  let s = O.(s * x_sign) in
  let s = where O.(q land int 2 <> int 0) O.(-s) s in
  (* A zero is its own sine, of its sign. *)
  let s = where O.(x <> int 0) s x in
  let nan = float_like d Dtype.nan in
  lazy_map_numbers d ~inf:nan ~neg_inf:nan ~nan s

let xexp2 ~fused d =
  let p = precision d in
  let zero = float_like d 0. in
  let x = lazy_map_numbers d ~inf:zero ~neg_inf:zero ~nan:zero d in
  let q = rintk x in
  let s = O.(x - q) in
  (* A polynomial with 13 non-zero terms on [-(log 2)/2, (log 2)/2]. *)
  let u =
    match p with
    | Double ->
        poly_n ~fused s
          [
            0.4434359082926529454e-9;
            0.7073164598085707425e-8;
            0.1017819260921760451e-6;
            0.1321543872511327615e-5;
            0.1525273353517584730e-4;
            0.1540353045101147808e-3;
            0.1333355814670499073e-2;
            0.9618129107597600536e-2;
            0.5550410866482046596e-1;
            0.2402265069591012214e+0;
            0.6931471805599452862e+0;
            0.1000000000000000000e+1;
          ]
    | Single ->
        poly_n ~fused s
          [
            0.1535920892e-3;
            0.1339262701e-2;
            0.9618384764e-2;
            0.5550347269e-1;
            0.2402264476e+0;
            0.6931471825e+0;
            1.0;
          ]
  in
  let u = ldexp2k u q in
  let upper, lower =
    match p with Double -> (1024, -2000) | Single -> (128, -150)
  in
  let u = where O.(d >= int upper) (float_like d infinity) u in
  let u = where O.(d < int lower) (float_like d 0.) u in
  where O.(d <> d) (float_like d Dtype.nan) u

(* A power below the normal numbers is estimated 2^24 times as great, where it
   is normal, and rounds once as it is scaled back. The sum is exact down to
   -150, below which the power is 0. *)
let exp2_from estimate d =
  let is_small = O.(d < float (-126.)) in
  let y = estimate (where is_small O.(d + float 24.) d) in
  where is_small O.(y * float 0x1p-24) y

(* The logarithm of [d = m 2^e], [m] in [[1/sqrt 2, sqrt 2)], is [e + log2 (1 +
   f)] for [f = m - 1], which is exact. [log (1 + f)] is [f - h + s (h + R)]
   with [h = f^2/2], [s = f / (2 + f)] and [R] a minimax polynomial in [s^2]
   that approximates [2 atanh s / s - 2] (fdlibm's [__kernel_log]): every term
   but [f] is small, so only the sum rounds at the result's scale. Base 2 then
   keeps [f - h] in two parts, the first of few enough bits that its product by
   the leading part of [1/ln 2] is exact, and adds [e] last, carrying the
   rounding of that sum. *)
let xlog2 d =
  let p = precision d in
  let dt = dtype d in
  let least_normal = Float.ldexp 1. (1 - exponent_bias dt) in
  let is_denormal = O.(d < float least_normal) in
  let a = where is_denormal O.(d * float (Float.ldexp 1. 64)) d in
  let e = cast (ilogb2k O.(a * float (Float.sqrt 2.))) dt in
  let m = ldexp3k a O.(-e) in
  let e = where is_denormal O.(e - int 64) e in
  let f = O.(m - float 1.) in
  let s = O.(f / (float 2. + f)) in
  let z = O.(s * s) in
  let lg =
    match p with
    | Double ->
        [
          1.479819860511658591e-01;
          1.531383769920937332e-01;
          1.818357216161805012e-01;
          2.222219843214978396e-01;
          2.857142874366239149e-01;
          3.999999999940941908e-01;
          6.666666666666735130e-01;
        ]
    | Single ->
        [ 0xf89e26.0p-26; 0x91e9ee.0p-25; 0xccce13.0p-25; 0xaaaaaa.0p-24 ]
  in
  let h = O.(float 0.5 * f * f) in
  let tail = O.(s * (h + (z * poly_n z lg))) in
  (* [keep] clears the low half of a float64's bits, and the low 12 of a
     float32's. *)
  let ((bits_dt, keep) : Dtype.t * _) =
    match p with
    | Double -> (Uint64, Bigint.of_string "0xffffffff00000000")
    | Single -> (Uint32, Bigint.of_int 0xfffff000)
  in
  let bits = bitcast O.(f - h) bits_dt in
  let hi = bitcast O.(bits land const_like bits (`Int keep)) dt in
  let lo = O.(f - hi - h + tail) in
  let ivln2_hi, ivln2_lo =
    match p with
    | Double -> (1.44269504072144627571e+00, 1.67517131648865118353e-10)
    | Single -> (1.4428710938e+00, -1.7605285393e-04)
  in
  let val_hi = O.(hi * float ivln2_hi) in
  let val_lo = O.(((lo + hi) * float ivln2_lo) + (lo * float ivln2_hi)) in
  let w = O.(e + val_hi) in
  let r = O.(val_lo + (e - w + val_hi) + w) in
  let r = where O.(d <> float infinity) r (float_like r infinity) in
  let r = where O.(d <> float 0.0) r (float_like r neg_infinity) in
  (* Some targets do not find -0.0 equal to 0.0; its reciprocal is -inf. So is
     that of a negative number too small for its reciprocal to be finite, which
     the next select makes NaN. *)
  let r =
    where O.(reciprocal d <> float neg_infinity) r (float_like r neg_infinity)
  in
  let r = where O.(d < float (-0.0)) (float_like r Dtype.nan) r in
  where O.(d <> d) (float_like r Dtype.nan) r

let xpow base exponent =
  let ret =
    exp2 (mul (log2 (where O.(base < int 0) O.(-base) base)) exponent)
  in
  (* A negative base gives NaN for an exponent that is not an integer, and the
     sign of the exponent's parity otherwise; -inf is never NaN, its power stays
     |base| ** exponent. Both are asked of the float itself, since no integer
     type holds every exponent: an infinity, and every float past the type's
     precision, is an even integer. *)
  let whole x = eq x (trunc x) in
  let signed = where (whole O.(exponent * float 0.5)) ret O.(-ret) in
  let nan = float_like ret Dtype.nan in
  let fraction = where O.(base <> float neg_infinity) nan ret in
  let neg_base = where (whole exponent) signed fraction in
  (* x ** 0 is 1, 0 ** 0 and inf ** 0 included. *)
  where
    (eq exponent (int 0))
    (int_like ret 1)
    (where O.(base < int 0) neg_base ret)

(* [int_power base exponent dt] squares and multiplies over the exponent's bits,
   in the unsigned type of [dt]'s width, each product masked so that it wraps
   instead of growing. *)
let int_power base exponent dt =
  let edt = dtype exponent in
  if
    Dtype.equal edt Dtype.Weak_int
    && op exponent <> Op.Const
    && fits_no_int exponent
  then invalid_arg "a weak exponent past 64 bits has no machine value";
  let udt = Dtype.unsigned dt in
  let b = bitcast (cast base dt) udt in
  let mask = const_like b (Dtype.max udt :> Dtype.const) in
  let wrap u = O.(u land mask) in
  let lo, hi =
    if Dtype.mem edt Dtype.ints && overflows exponent edt then
      (Dtype.min edt, Dtype.max edt)
    else (vmin exponent, vmax exponent)
  in
  let nbits = Bigint.numbits (Bigint.max (Dtype.Value.to_z hi) Bigint.zero) in
  let lit n = int_like exponent n in
  let rec go i ret sq =
    if i = nbits then ret
    else
      let bit = O.((exponent lsr lit i) land lit 1) in
      let ret = where O.(bit <> lit 0) (wrap O.(ret * sq)) ret in
      go (i + 1) ret (if i < nbits - 1 then wrap O.(sq * sq) else sq)
  in
  let ret = bitcast (go 0 (int_like b 1) b) dt in
  if Dtype.Value.(lo >= of_int 0) then ret
  else
    (* A negative exponent truncates to 0, but for 1 and -1. An unsigned base
       has no -1: its greatest value is itself. *)
    let one = int_like ret 1 and sb = bitcast b dt in
    let at_one = where (eq sb one) one (int_like ret 0) in
    let neg =
      if Dtype.is_unsigned dt then at_one
      else
        let odd = O.(exponent land lit 1 <> lit 0) in
        where
          (eq sb (int_like sb (-1)))
          (where odd (int_like ret (-1)) one)
          at_one
    in
    where O.(exponent < lit 0) neg ret

let xpow_int base exponent dt =
  if Dtype.mem dt Dtype.ints then Some (int_power base exponent dt) else None

(* Rewriting *)

(* The matchers made, each under its arguments' key, so that a target's rules
   compile once in the process rather than for each kernel. Domains share the
   matchers, whose lazy state is atomic ({!Ops.Pattern_matcher.v}). *)
let made = Helpers.Memo.create ()

let patterns ops =
  Helpers.Memo.get made ops @@ fun () ->
  let other_floats =
    List.filter
      (fun dt -> not (Dtype.mem dt transcendental_dtypes))
      Dtype.floats
  in
  let lowered op = not (Op.Set.mem op ops) in
  let d = Upat.var "d" in
  let decompose (op, f) =
    if not (lowered op) then []
    else
      Pattern_matcher.
        [
          rule (Upat.op ~dtype:transcendental_dtypes ~src:[ d ] op) (fun m ->
              Some (f (m "d")));
          rule (Upat.op ~dtype:other_floats ~src:[ d ] ~name:"x" op) (fun m ->
              let x = m "x" in
              Some (cast (alu (cast (m "d") Float32) (Ops.op x) []) (dtype x)));
        ]
  in
  let sqrt =
    if not (lowered Sqrt) then []
    else
      [
        Pattern_matcher.rule (Upat.op ~each:d Sqrt) (fun m ->
            Some (xpow (m "d") (float_like (m "d") 0.5)));
      ]
  in
  let transcendentals =
    let fused = Op.Set.mem Op.Mulacc ops in
    [ (Op.Exp2, xexp2 ~fused); (Log2, xlog2); (Sin, fun d -> xsin d) ]
  in
  Pattern_matcher.v (fun () -> List.concat_map decompose transcendentals @ sqrt)
