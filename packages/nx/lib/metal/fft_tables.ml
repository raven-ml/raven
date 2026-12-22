(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type bigbytes = Plan.bigbytes
type dd = { hi : float; lo : float }
type cdd = { re : dd; im : dd }

(* Double-double arithmetic: a value hi + lo, |lo| <= ulp(hi) / 2. *)

(* Error. Take each double-double addition and division to err by at most 2^-104
   relative to its result, and each product by 2^-103.

   A root: the angle t = (π/2) r / l <= π/4 errs by about 2^-102.6 absolute
   ([half_pi] within 2^-107.6, the ratio and the product), and sine and cosine
   move by no more than t does. Each series sums 15 terms into a partial sum of
   at most 1, 2^-104 each, 2^-100.1; term k comes from k products and k
   divisions, so the terms err by at most Σ_k 2k 2^-103 t^k / k! <= 2 t e^t
   2^-103 = 2^-101.2; the series stops below 2^-118. Each part errs by at most
   2^-99.3, a root by √2 2^-99.3 <= 2^-98.

   A product of two roots (the chirp) errs by at most 2 2^-98 and its own
   arithmetic, about 2^-101: 2^-96.

   A kernel's FFT computes in float64, u = 2^-53, from numbers and roots rounded
   once to it, each within u / √2. A complex product errs by at most √5 u,
   whether or not the compiler fuses it, so a twiddle, a product of two roots,
   by (√2 + √5) u = 3.7 u, a point's product by one by 6 u, and by a root by 3
   u. A pass of radix p is √p times a unitary map: relative to its result's
   norm, the twiddles' products err by 6 u, its DFT's products by 3 √p u and its
   p - 1 additions by (p - 1) √p u: 21.6 u at 5 and 29.9 u at 7, at most 10.7 u
   a bit of m, and at 2, whose DFT multiplies by 1 and -1 alone, 7.5 u. With the
   numbers' rounding and the division by m, a kernel errs by at most 16 (1 +
   log₂ m) u = (1 + log₂ m) 2^-49 relative in norm. *)

let dd x = { hi = x; lo = 0. }

let two_sum a b =
  let s = a +. b in
  let bb = s -. a in
  { hi = s; lo = a -. (s -. bb) +. (b -. bb) }

let fast_two_sum a b =
  let s = a +. b in
  { hi = s; lo = b -. (s -. a) }

let add a b =
  let s = two_sum a.hi b.hi and t = two_sum a.lo b.lo in
  let s = fast_two_sum s.hi (s.lo +. t.hi) in
  fast_two_sum s.hi (s.lo +. t.lo)

let neg a = { hi = -.a.hi; lo = -.a.lo }

(* p + e = a.hi b.hi exactly, then the cross terms. *)
let mul a b =
  let p = a.hi *. b.hi in
  let e = Float.fma a.hi b.hi (-.p) in
  fast_two_sum p (Float.fma a.hi b.lo (Float.fma a.lo b.hi e))

(* [a / d] for a float [d]: the remainder [a.hi - q d] is exact. *)
let div a d =
  let q = a.hi /. d in
  let r = Float.fma (-.q) d a.hi in
  fast_two_sum q ((r +. a.lo) /. d)

(* [a / b] of integers below 2^53. *)
let ratio a b = div (dd (Float.of_int a)) (Float.of_int b)

let cmul a b =
  {
    re = add (mul a.re b.re) (neg (mul a.im b.im));
    im = add (mul a.re b.im) (mul a.im b.re);
  }

let conj a = { a with im = neg a.im }

(* Roots of unity *)

let half_pi = { hi = 1.5707963267948966; lo = 6.123233995736766e-17 }

(* sin t and cos t for 0 <= t <= π/4 by their series: past 30 terms, t^k / k! is
   below 2^-118. *)
let sincos t =
  let rec go k term s c =
    if k = 30 then (s, c)
    else
      let s, c =
        match k mod 4 with
        | 0 -> (s, add c term)
        | 1 -> (add s term, c)
        | 2 -> (s, add c (neg term))
        | _ -> (add s (neg term), c)
      in
      go (k + 1) (div (mul term t) (Float.of_int (k + 1))) s c
  in
  go 0 (dd 1.) (dd 0.) (dd 0.)

(* w_l^k = e^(-2πi k / l), 4l <= 2^53: [4k = q l + r] by integers, the angle
   within its quarter turn taken from the nearer end, at most π/4, then turned
   by [q] quarters, so that the multiples of l / 4 are exact and the series
   converge within 30 terms. *)
let root l k =
  let k = k mod l in
  let q = 4 * k / l and r = 4 * k mod l in
  let far = 2 * r > l in
  let s, c = sincos (mul half_pi (ratio (if far then l - r else r) l)) in
  let s, c = if far then (c, s) else (s, c) in
  let cr, sr =
    match q with
    | 0 -> (c, s)
    | 1 -> (neg s, c)
    | 2 -> (neg c, neg s)
    | _ -> (s, neg c)
  in
  { re = cr; im = neg sr }

(* w_l^k for any k < l as low.(k mod 2^bits) high.(k lsr bits), the bits half of
   l's, so that a table of l roots takes about 2 √l of [root]. *)
type roots2 = { bits : int; low : cdd array; high : cdd array }

let roots2 l =
  let rec log2 b = if 1 lsl b < l then log2 (b + 1) else b in
  let bits = (log2 0 + 1) / 2 in
  let nl = 1 lsl bits in
  {
    bits;
    low = Array.init nl (root l);
    high = Array.init ((l + nl - 1) / nl) (fun i -> root l (i * nl));
  }

let at t k = cmul t.low.(k land ((1 lsl t.bits) - 1)) t.high.(k lsr t.bits)

(* Rounding *)

let least_normal = Float.ldexp 1. (-126)
let to_f32 x = Int32.float_of_bits (Int32.bits_of_float x)

(* [hi + lo] renormalised, so that [hi] is the double nearest it, then [hi] to
   the nearest float32; where [hi] lies halfway, [g] is the other float32 and
   [lo] picks the side. A zero [lo] keeps the sign of a zero [hi], which a sum
   with [+0] would lose. *)
let round x =
  let x = if x.lo = 0. then x else two_sum x.hi x.lo in
  let f = to_f32 x.hi in
  let d = x.hi -. f in
  let f =
    if d = 0. || x.lo = 0. then f
    else
      let g = f +. (d +. d) in
      if to_f32 g = g && d > 0. = (x.lo > 0.) then g else f
  in
  if Float.abs f < least_normal then Float.copy_sign 0. f else f

let bigbytes n =
  Bigarray.Array1.create Bigarray.int8_unsigned Bigarray.c_layout n

let set32 (b : bigbytes) at v =
  for i = 0 to 3 do
    Bigarray.Array1.unsafe_set b (at + i) ((v lsr (8 * i)) land 0xff)
  done

let set_float32 b at f = set32 b at (Int32.to_int (Int32.bits_of_float f))

(* Number [i] of [b] gets [w], rounded. A part that rounds to zero, exactly or
   below the least normal float32, is stored [+0]: its sign is the arithmetic's,
   no number's, and a kernel's zero signs follow its tables'. *)
let store b i w =
  let part x =
    let f = round x in
    if f = 0. then 0. else f
  in
  set_float32 b (8 * i) (part w.re);
  set_float32 b ((8 * i) + 4) (part w.im)

let table count number =
  let b = bigbytes (8 * count) in
  for i = 0 to count - 1 do
    store b i (number i)
  done;
  b

(* The forward DFT of a 7-smooth length

   On vectors of complex floats, the parts of number [i] at [2 i] and [2 i + 1].
   The loops call no function on floats, which would box them. *)

module V = Float.Array

let set v i w =
  V.set v (2 * i) w.re.hi;
  V.set v ((2 * i) + 1) w.im.hi

let vec_of numbers =
  let v = V.create (2 * Array.length numbers) in
  Array.iteri (set v) numbers;
  v

let least_factor n =
  if n mod 2 = 0 then 2
  else if n mod 3 = 0 then 3
  else if n mod 5 = 0 then 5
  else 7

(* A pass of Stockham's FFT of [x]'s [n] points into [y]. [x] holds the DFTs of
   the [n / l] runs of [l] points of the operand [n / l] apart, the run from
   point [j] at [j l]; [y] gets those of [p l] points, each the [p]-point DFTs
   of [p] runs' bins times [w_n^(s k r)], [r = n / (p l)]. [low], [high] and
   [shift] are {!roots2}'s of [n], and [roots] the [p] roots of [p]. *)
let pass x y ~n ~l ~p ~low ~high ~shift ~roots =
  let r = n / (p * l) and mask = (1 lsl shift) - 1 in
  let terms = V.create (2 * p) in
  for j = 0 to r - 1 do
    for k = 0 to l - 1 do
      for s = 0 to p - 1 do
        let e = s * k * r in
        let a = 2 * (e land mask) and b = 2 * (e lsr shift) in
        let ar = V.unsafe_get low a and ai = V.unsafe_get low (a + 1) in
        let br = V.unsafe_get high b and bi = V.unsafe_get high (b + 1) in
        let wr = (ar *. br) -. (ai *. bi) and wi = (ar *. bi) +. (ai *. br) in
        let i = 2 * (((j + (s * r)) * l) + k) in
        let xr = V.unsafe_get x i and xi = V.unsafe_get x (i + 1) in
        V.unsafe_set terms (2 * s) ((xr *. wr) -. (xi *. wi));
        V.unsafe_set terms ((2 * s) + 1) ((xr *. wi) +. (xi *. wr))
      done;
      for q = 0 to p - 1 do
        let re = ref 0. and im = ref 0. in
        for s = 0 to p - 1 do
          let e = 2 * (s * q mod p) in
          let wr = V.unsafe_get roots e and wi = V.unsafe_get roots (e + 1) in
          let tr = V.unsafe_get terms (2 * s) in
          let ti = V.unsafe_get terms ((2 * s) + 1) in
          re := !re +. ((tr *. wr) -. (ti *. wi));
          im := !im +. ((tr *. wi) +. (ti *. wr))
        done;
        let i = 2 * ((((j * p) + q) * l) + k) in
        V.unsafe_set y i !re;
        V.unsafe_set y (i + 1) !im
      done
    done
  done

(* The forward DFT of [a]'s [n] points divided by [n], a pass a prime of [n]
   between [a] and a vector of its length. *)
let fft_scaled a n =
  let t = roots2 n in
  let low = vec_of t.low and high = vec_of t.high in
  let rec go x y l =
    if l = n then x
    else begin
      let p = least_factor (n / l) in
      let roots = vec_of (Array.init p (root p)) in
      pass x y ~n ~l ~p ~low ~high ~shift:t.bits ~roots;
      go y x (l * p)
    end
  in
  let x = go a (V.create (2 * n)) 1 in
  let d = Float.of_int n in
  V.map_inplace (fun v -> v /. d) x;
  x

(* [v]'s number [i]. *)
let get v i = { re = dd (V.get v (2 * i)); im = dd (V.get v ((2 * i) + 1)) }

(* Checks *)

let smooth n =
  let rec strip n p = if n mod p = 0 then strip (n / p) p else n in
  n >= 1 && strip (strip (strip (strip n 2) 3) 5) 7 = 1

let is_prime n =
  let rec from d = d * d > n || (n mod d <> 0 && from (d + 1)) in
  n >= 2 && from 2

let most = 1 lsl 53

let check_length name l =
  if l < 1 || l > most / 4 then
    invalid_arg (Printf.sprintf "Fft_tables.%s: length %d" name l)

(* Tables *)

let roots l ~start ~step ~count =
  check_length "roots" l;
  if start < 0 || step < 0 || count < 0 then
    invalid_arg
      (Printf.sprintf "Fft_tables.roots: start %d, step %d, count %d" start step
         count);
  let k = ref (start mod l) and dk = step mod l in
  table count (fun _ ->
      let w = root l !k in
      k := (!k + dk) mod l;
      w)

let low_bits = Kernels.fft_low_bits

let global l =
  let nl = 1 lsl low_bits in
  ( roots l ~start:0 ~step:1 ~count:nl,
    roots l ~start:0 ~step:nl ~count:((l + nl - 1) / nl) )

(* [f j c_j] for each j < n in order, c_j = w_2n^(j² mod 2n): j² mod 2n grows by
   2j + 1 a step, so no product passes 64 bits. *)
let iter_chirp n f =
  let t = roots2 (2 * n) in
  let q = ref 0 in
  for j = 0 to n - 1 do
    f j (at t !q);
    q := (!q + (2 * j) + 1) mod (2 * n)
  done

let chirp n =
  if n < 1 || n > most / 8 then
    invalid_arg (Printf.sprintf "Fft_tables.chirp: %d points" n);
  let b = bigbytes (8 * n) in
  iter_chirp n (store b);
  b

let bluestein_floats ~n ~m =
  if n < 1 || m < (2 * n) - 1 || m > most / 4 || not (smooth m) then
    invalid_arg (Printf.sprintf "Fft_tables.bluestein: %d points at %d" n m);
  let a = V.make (2 * m) 0. in
  iter_chirp n (fun j c ->
      let b = conj c in
      set a j b;
      if j > 0 then set a (m - j) b);
  fft_scaled a m

let bluestein ~n ~m = table m (get (bluestein_floats ~n ~m))

let rec powmod b e n =
  if e = 0 then 1 mod n
  else
    let h = powmod b (e / 2) n in
    let h = h * h mod n in
    if e mod 2 = 1 then h * b mod n else h

(* The least g whose powers reach every unit mod a prime [n]: g^(m/q) is not 1
   for any prime q of m = n - 1. *)
let primitive_root n =
  let m = n - 1 in
  let rec from g =
    if
      List.for_all
        (fun q -> m mod q <> 0 || powmod g (m / q) n <> 1)
        [ 2; 3; 5; 7 ]
    then g
    else from (g + 1)
  in
  from 1

let check_rader n =
  if n > 1 lsl 31 || not (is_prime n && smooth (n - 1)) then
    invalid_arg (Printf.sprintf "Fft_tables.rader: %d" n)

(* b_s = w_n^(g^-s mod n), s < m, and its transform divided by m. *)
let rader_from n g =
  let m = n - 1 in
  let gi = powmod g (m - 1) n in
  let a = V.create (2 * m) in
  let p = ref 1 in
  for s = 0 to m - 1 do
    set a s (root n !p);
    p := !p * gi mod n
  done;
  fft_scaled a m

let rader n =
  check_rader n;
  let g = primitive_root n and m = n - 1 in
  let logs = bigbytes (4 * n) in
  Bigarray.Array1.fill logs 0;
  let p = ref 1 in
  for s = 0 to m - 1 do
    set32 logs (4 * !p) s;
    p := !p * g mod n
  done;
  (table m (get (rader_from n g)), logs)

let rader_floats n =
  check_rader n;
  rader_from n (primitive_root n)
