(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Decimal digits of floats, exact on every system.

   A finite float is c 2^q for integers c and q, so its value is an exact
   decimal: c 2^q is c 5^-q 10^q when q < 0. This module writes it as a decimal
   natural and then only cuts, compares and increments digits. Nothing rounds on
   the way, so every answer is the exact one on every system. The float
   operations are frexp, ldexp, fmod, and in [limbs] a subtraction and a
   division whose results are integers below 2^53, all exact, and no table is
   needed.

   A natural is an array of limbs, least significant first, perhaps with zero
   limbs on top. Limbs are in base 10^9 where [int] has 63 bits and in base 10^4
   where it has 31 or 32, as under js_of_ocaml: a product of two limbs, or of a
   limb and a factor below [room], plus two limbs, stays inside [int]. The
   answers do not depend on the base.

   Every function reads [|x|]. Callers take the sign from [Float.sign_bit x], so
   that [-0.] and a negative number that rounds to zero keep it: [decimals 2
   (-0.001)] is [("0", 0)], which C writes [-0.00]. *)

(* Naturals *)

(* A primitive, so that the compiler folds the base to a constant and divides by
   multiplying. *)
external int_size : unit -> int = "%int_size"

let wide = int_size () >= 63
let digits = if wide then 9 else 4
let base = if wide then 1_000_000_000 else 10_000
let room = if wide then 1 lsl 30 else 1 lsl 16

(* [top a] is the number of limbs of [a] up to its last nonzero one. *)
let top a =
  let n = ref (Array.length a) in
  while !n > 0 && a.(!n - 1) = 0 do
    decr n
  done;
  !n

(* [pow b k] is [b^k], [b] 2 or 5, multiplied in place by factors below [room].
   [b^k] has at most [0.7 k + 1] digits. *)
let pow b k =
  let a = Array.make ((((7 * k / 10) + 1) / digits) + 2) 0 in
  a.(0) <- 1;
  let live = ref 1 and k = ref k in
  while !k > 0 do
    let m = ref b and j = ref 1 in
    while !j < !k && !m * b < room do
      m := !m * b;
      incr j
    done;
    let carry = ref 0 in
    for i = 0 to !live - 1 do
      let t = (a.(i) * !m) + !carry in
      a.(i) <- t mod base;
      carry := t / base
    done;
    while !carry > 0 do
      a.(!live) <- !carry mod base;
      carry := !carry / base;
      incr live
    done;
    k := !k - !j
  done;
  a

(* [scale a m] is [a m], [m] below [room]: the last carry is below [m], so two
   limbs hold it. *)
let scale a m =
  let n = Array.length a in
  let r = Array.make (n + 2) 0 and carry = ref 0 in
  for i = 0 to n - 1 do
    let t = (a.(i) * m) + !carry in
    r.(i) <- t mod base;
    carry := t / base
  done;
  r.(n) <- !carry mod base;
  r.(n + 1) <- !carry / base;
  r

let mul a b =
  let na = top a and nb = top b in
  let r = Array.make (na + nb + 1) 0 in
  for j = 0 to nb - 1 do
    let carry = ref 0 in
    for i = 0 to na - 1 do
      let t = r.(i + j) + (a.(i) * b.(j)) + !carry in
      r.(i + j) <- t mod base;
      carry := t / base
    done;
    r.(na + j) <- !carry
  done;
  r

let compare a b =
  let n = top a in
  if n <> top b then Int.compare n (top b)
  else begin
    let i = ref (n - 1) in
    while !i > 0 && a.(!i) = b.(!i) do
      decr i
    done;
    if n = 0 then 0 else Int.compare a.(!i) b.(!i)
  end

(* [trunc a i] is [a] without its limbs below [i]. *)
let trunc a i =
  let r = Array.copy a in
  Array.fill r 0 (Int.min i (Array.length a)) 0;
  r

(* [bump a i d] is [a + d base^i], [d] from 0 to [base]. *)
let bump a i d =
  let r = Array.make (Int.max (Array.length a) i + 2) 0 in
  Array.blit a 0 r 0 (Array.length a);
  let i = ref i and carry = ref d in
  while !carry > 0 do
    let t = r.(!i) + !carry in
    r.(!i) <- t mod base;
    carry := t / base;
    incr i
  done;
  r

let limb a i = if i < Array.length a then a.(i) else 0

(* [ndigits a] is the number of decimal digits of the nonzero [a]. *)
let ndigits a =
  let rec width l = if l < 10 then 1 else 1 + width (l / 10) in
  let n = top a in
  (digits * (n - 1)) + width a.(n - 1)

(* [text a e] is the nonzero decimal [a 10^e] as its digits, without leading or
   trailing zeros, and the exponent of the last one. Only the limbs from the
   lowest nonzero one are written. *)
let text a e =
  let n = top a and low = ref 0 in
  while a.(!low) = 0 do
    incr low
  done;
  let len = digits * (n - !low) in
  let b = Bytes.create len in
  for i = !low to n - 1 do
    let l = ref a.(i) in
    for j = 1 to digits do
      Bytes.set b
        (len - (digits * (i - !low)) - j)
        (Char.chr (48 + (!l mod 10)));
      l := !l / 10
    done
  done;
  let first = ref 0 and last = ref (len - 1) in
  while Bytes.get b !first = '0' do
    incr first
  done;
  while Bytes.get b !last = '0' do
    decr last
  done;
  ( Bytes.sub_string b !first (!last - !first + 1),
    e + (digits * !low) + len - 1 - !last )

(* [align a e p] is [(a', i, e')], [a 10^e] written as [a' 10^e'] with the unit
   of limb [i] at [10^p] and a limb below it, for [p > e]. *)
let align a e p =
  let j = digits - ((p - e) mod digits) in
  let rec ten j = if j = 0 then 1 else 10 * ten (j - 1) in
  (scale a (ten j), (p - e + j) / digits, e - j)

(* Floats *)

(* [decode x] is [(c, q)] with [|x| = c 2^q], [c] below 2^53 and [q] at least
   the subnormals' exponent, -1074, [c] as a float, which holds it exactly. *)
let decode x =
  if not (Float.is_finite x) then invalid_arg "Float_text: not finite";
  let x = Float.abs x in
  let q = Int.max (snd (Float.frexp x) - 53) (-1074) in
  (Float.ldexp x (-q), q)

(* [limbs c] is [c], an integer below 2^53, read from the float by exact
   remainders. *)
let limbs c =
  let a = Array.make 5 0 and c = ref c and i = ref 0 in
  while !c > 0. do
    let r = Float.rem !c (Float.of_int base) in
    a.(!i) <- Float.to_int r;
    c := (!c -. r) /. Float.of_int base;
    incr i
  done;
  a

(* [exact x] is [(v, e)] with [|x| = v 10^e]. *)
let exact x =
  let c, q = decode x in
  let u, e = if q >= 0 then (pow 2 q, 0) else (pow 5 (-q), q) in
  (mul u (limbs c), e)

(* Rounding *)

(* [round v e p] is the nonzero [v 10^e] rounded to a multiple of [10^p], to
   nearest, ties to even, for [e < p <= e + ndigits v]. *)
let round v e p =
  let v, i, e = align v e p in
  let d = trunc v i in
  let m = compare v (bump d (i - 1) (base / 2)) in
  let r = if m > 0 || (m = 0 && limb d i mod 2 = 1) then bump d i 1 else d in
  if top r = 0 then ("0", 0) else text r e

(* [n] is compared before any arithmetic on it, so that [max_int] and [min_int]
   cannot wrap: [e] and [ndigits v] stay within a few thousand. *)
let significant n x =
  if n < 1 then invalid_arg "Float_text.significant: fewer than one digit";
  let v, e = exact x in
  if top v = 0 then ("0", 0)
  else if n >= ndigits v then text v e
  else round v e (e + ndigits v - n)

(* Past [e + ndigits v], the value is under a tenth of [10^-n] and rounds to
   0. *)
let decimals n x =
  let v, e = exact x in
  if top v = 0 then ("0", 0)
  else if n >= -e then text v e
  else if n < -(e + ndigits v) then ("0", 0)
  else round v e (-n)
