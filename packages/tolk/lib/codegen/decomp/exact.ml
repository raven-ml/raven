(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* In the comments, p is the precision of the type, 24 or 53 bits, RN rounds to
   the nearest float, and an ulp of x is the distance between the floats around
   it. *)

(* Floats as bits *)

(* [bits] is the unsigned integer of the type's width, [mantissa] is p - 1 and
   [bias] the exponent field of 1. The exponents of ordinary operands are from
   [-ordinary] to below [ordinary]. *)
type format = { bits : Dtype.t; mantissa : int; bias : int; ordinary : int }

let format x =
  match dtype x with
  | Float64 -> { bits = Uint64; mantissa = 52; bias = 1023; ordinary = 480 }
  | _ -> { bits = Uint32; mantissa = 23; bias = 127; ordinary = 56 }

let z n = const (`Int n)
let bits x = bitcast x (format x).bits
let like x u = bitcast u (dtype x)

(* [e] in the place of the exponent field. *)
let field f e = Bigint.(shift_left (of_int e) f.mantissa)
let sign_bit f = Bigint.(shift_left one) (Dtype.bitsize f.bits - 1)
let magnitude f u = O.(u land z Bigint.(pred (sign_bit f)))

(* The bits of 2^e. Those of positive floats are in the order of the floats. *)
let power f e = cconst f.bits (`Int (field f (f.bias + e)))

(* The float after the positive [x]. *)
let next x = like x O.(bits x + int 1)

(* [a * b + c], rounded once. *)
let fma a b c = alu a Op.Mulacc [ b; c ]
let is_double x = Dtype.equal (dtype x) Float64

(* Ordinary operands *)

(* RN (a / b).

   [y] is the seed of 1/b, within 1.25 * 2^-20 of it, times 1 + 1.5 * 2^-20: it
   is above 1/b, and 1 - b y is below 0 and above -2^-18. With [e] the first
   terms of its powers, one in float32 and two in float64, y (1 + e) is 1/b but
   for a factor 1 + k, with |k| below 2^-36 in float32 and 2^-55 in float64.

   [q] is RN of a value within a fifth of an ulp of a/b. In float32 the product
   by [e] can be subnormal, which moves that value by 2^-15 ulps at most. [r] is
   a - b q, exact: it is an integer below 2^p, in units of the product of b's
   and q's ulps. The result is RN of [q + r (1 + e) y], which is a/b but for k
   and for the rounding of [r (1 + e)]. It is RN (a / b) where no midpoint of
   two floats is between that sum and a/b.

   Let b be B of its ulps. A midpoint is j / 2B ulps away from a/b for an
   integer j, which is not 0, since b times a midpoint has more than p bits.
   Where q is next to that midpoint, |r| is at most (B + |j|) / 2 units, and a
   unit of [r (1 + e)] moves the sum by 1/B ulps.

   Where |j| is 1, |r| is at most 2^(p-1), and |r (1 + e)| is below it, as e is
   below 0. There floats are at most half a unit apart, and rounding moves the
   sum by 1/4B at most. Elsewhere it moves it by 1/2B at most. k moves it by
   less than 1/5B more: in all, by less than the |j| / 2B to the midpoint. *)
let quotient (seeds : Renderer.seeds) a b =
  let y = O.(seeds.reciprocal b * float (1. +. (1.5 *. 0x1p-20))) in
  let e = fma (neg b) y (const_like b (`Float 1.)) in
  let e = if is_double b then fma e e e else e in
  let q = fma a y O.(a * y * e) in
  let r = fma (neg b) q a in
  fma (fma r e r) y q

(* RN (sqrt x).

   [y], the seed, is 1 / sqrt x within 1.25 * 2^-20. So [g] is sqrt x, and [h]
   is 1 / (2 sqrt x), within 2^-19 in float32, and within 2^-38 in float64,
   where a step of Newton's method makes both closer.

   A last step from x - g^2 would give sqrt x within 2^-13 ulps. From x - g
   (next g) it gives as much, less half the distance from g to the next float.
   [low] is RN of that: RN (sqrt x), or the float before it.

   The sign of x - low (next low), which is exact, tells which. Let low be M
   ulps. sqrt x is above the midpoint M + 1/2 where x is above M^2 + M + 1/4,
   and since x is an integer number of ulps squared, where it is above M (M +
   1). It is never at the midpoint. *)
let root (seeds : Renderer.seeds) x =
  let y = seeds.reciprocal_sqrt x in
  let g = O.(x * y) and h = O.(y * float 0.5) in
  let g, h =
    if is_double x then
      let e = fma (neg g) h (const_like x (`Float 0.5)) in
      (fma g e g, fma h e h)
    else (g, h)
  in
  let residual g = fma (neg g) (next g) x in
  let low = fma (residual g) h g in
  where O.(residual low > float 0.) (next low) low

(* Whether x is not ordinary. The exponent alone tells, which the high half of a
   float64 holds.

   Twice the bits leave out the sign, and those of the bound past ordinary x
   still fit in 32 bits. Less twice those of the least ordinary float, they are
   below twice the bits between the bounds for an ordinary x alone: a smaller x
   wraps around, to more than any bound. *)
let is_rare x =
  let f = format x in
  let high, f =
    if is_double x then
      ( cast O.(bits x lsr int 32) Uint32,
        { f with bits = Uint32; mantissa = f.mantissa - 32 } )
    else (bits x, f)
  in
  let twice e = cconst f.bits (`Int (field f (2 * (f.bias + e)))) in
  let least = twice (-f.ordinary) and past = twice f.ordinary in
  O.(past - least - int 1 < high + high - least)

(* Every operand *)

(* The bits of the power of two [t] such that [x t^2] is ordinary, for a finite
   [x] above 0, given its bits. It is 1 where [x] is ordinary. *)
let scaling f x =
  let least = power f (-f.ordinary) and past = power f f.ordinary in
  where O.(x < least) past (where O.(x < past) (power f 0) least)

(* RN (a / b): the quotient [q] of |a| and |b| scaled to ordinary operands,
   scaled back by [c^2]. A GPU may have few units for float64, so what bits can
   tell or make is left to them.

   [q c] is exact, unless [q c c] is beyond the largest float or below half of
   the least, where it rounds as that does. So [scaled] is [q c^2] rounded once.

   Where it is not subnormal, that is exact. Elsewhere [q] is a/b, but for
   [c^2], rounded to p bits. The midpoint of two subnormals has p bits at most,
   so where one is between [q c^2] and a/b, it is [q c^2]: [q] stands for a tie,
   and the remainder [r], if not 0, tells on which side of it a/b is.

   [lost] is what the last rounding left out, exact, times 2^bias, by which half
   of the least subnormal is 2^-(p - 1). There is a tie where it is that, and it
   was rounded to the wrong side where [r] has its sign: a/b rounds to the next
   float on that side, [up] or [down]. [r] is never -0. Where [lost] is infinite
   or a NaN, no bit was lost.

   The estimate [special] is 0, infinite or a NaN where an operand is, and there
   it is the quotient. Its seed reads no signaling NaN, which the scaling has
   made quiet. *)
let quotient_of_any (seeds : Renderer.seeds) a b =
  let f = format a in
  let size x = magnitude f (bits x) in
  let ua = size a and ub = size b in
  let ta = scaling f ua and tb = scaling f ub and one = power f 0 in
  let ordinary u t = O.(like a u * like a (t + t - one)) in
  let sa = ordinary ua ta and sb = ordinary ub tb in
  let q = quotient seeds sa sb in
  let r = fma (neg sb) q sa and c = like a O.(tb + one - ta) in
  let once = O.(q * c) in
  let scaled = O.(once * c) in
  let unit = const_like a (`Float (Float.ldexp 1. f.bias)) in
  let lost = fma once O.(c * unit) (neg O.(scaled * unit)) in
  let signed x = cast (bits x) (if is_double x then Int64 else Int32) in
  let half = power f (-f.mantissa) in
  let up = O.(eq (bits lost) half land (int 0 < signed r)) in
  let down =
    O.(eq (bits lost) (half lor z (sign_bit f)) land (signed r < int 0))
  in
  let u = bits scaled in
  let finite = where up O.(u + int 1) (where down O.(u - int 1) u) in
  let special = bits O.(sa * seeds.reciprocal sb) in
  let is_finite =
    O.((int 0 < special) land (special < power f (Int.succ f.bias)))
  in
  let sign = O.(bits a lxor bits b land z (sign_bit f)) in
  like a O.(where is_finite finite special lor sign)

(* RN (sqrt x) for an [x] that is not ordinary: scaled by an even power of two,
   it is, and its root is never subnormal, so that it scales back exactly. *)
let root_of_any seeds x =
  let { ordinary; _ } = format x in
  let small = O.(x < float 1.) in
  let scale e =
    where small
      (const_like x (`Float (Float.ldexp 1. e)))
      (const_like x (`Float (Float.ldexp 1. (-e))))
  in
  let up = scale (2 * ordinary) and back = scale (-ordinary) in
  let r = O.(root seeds (x * up) * back) in
  let its_own = O.(eq x (float 0.) lor eq x (float infinity)) in
  where its_own x r

(* Integers *)

(* A factor that makes a seed of 1/b at least 1/b, whatever the errors of the
   seed and of two roundings: above by less than 2^-18 of it. *)
let raised = 1. +. (1.5 *. 0x1p-20)

(* The integer quotient of [a] and [b], rounded towards zero, where |a| is below
   2^17 and |b| below 2^24. The product that is truncated is above |a / b| by
   less than 1 / |b|, the least distance from there to the next integer, and |a
   / b| itself where that is an integer. *)
let small_quotient (seeds : Renderer.seeds) a b =
  let float32 x = cast x Dtype.Float32 in
  let y = O.(seeds.reciprocal (float32 b) * float raised) in
  cast (cast O.(float32 a * y) Dtype.Int32) (dtype a)

(* The high half of the product of two unsigned integers of one type. *)
let high_product a b =
  let wide x = cast x Dtype.Uint64 in
  if Dtype.bitsize (dtype a) = 32 then
    cast O.((wide a * wide b) lsr int 32) Dtype.Uint32
  else
    let low x = wide (cast x Dtype.Uint32) and high x = O.(x lsr int 32) in
    let crossed = O.((high a * low b) + high (low a * low b)) in
    let last = O.((low a * high b) + low crossed) in
    O.((high a * high b) + high crossed + high last)

(* The quotient of two unsigned integers of w bits.

   [z] is an integer at most 2^w / b, and d is how far below. The quotient [q]
   from it is below a / b by a d / 2^w at most, before it is truncated: where d
   is at most 2, two corrections are enough.

   The seed gives a [z] within a factor 1 - k, with k below 2^-18, and a unit. A
   step adds z (2^w - b z) / 2^w, which leaves d below 1 + b d^2 / 2^w, and
   never adds to d. So where b is above 2^(w - 18), d is below 2 from the start.
   Elsewhere d is at most 1 + 2^(w - 18) / b, then below 1.1 + 2^(w - 36) / b,
   which in 32 bits is below 2, and then below 1.1. Where the seed gives a [z]
   of 0, 2^w - b z is computed as 0, and no step changes it. *)
let unsigned_quotient (seeds : Renderer.seeds) a b =
  let dt = dtype a in
  let w = Dtype.bitsize dt in
  let z =
    if is_literal b then
      (* A quotient by 0 may be any integer: that by 1. *)
      let d = Bigint.max Bigint.one (Dtype.Value.to_z (vmin b)) in
      cconst dt (`Int Bigint.(pred (shift_left one w) / d))
    else
      let scale = float (raised *. 0x1p-32) in
      let y = seeds.reciprocal O.(cast b Dtype.Float32 * scale) in
      let step z _ = O.(z + high_product z (neg (b * z))) in
      if w = 32 then step (cast y dt) ()
      else
        let y = cast O.(y * float 0x1p32) dt in
        step (step y ()) ()
  in
  let q = high_product a z in
  let correct (q, r) =
    let is_low = O.(r >= b) in
    (where is_low O.(q + int 1) q, where is_low O.(r - b) r)
  in
  fst (correct (correct (q, O.(a - (q * b)))))

(* The quotient of two integers, by their magnitudes. *)
let integer_quotient seeds a b =
  let within n x =
    Dtype.Value.(of_int (Int.neg n) < vmin x && vmax x < of_int n)
  in
  if within (1 lsl 17) a && within (1 lsl 24) b then small_quotient seeds a b
  else
    let dt = dtype a in
    let unsigned = if Dtype.bitsize dt = 64 then Dtype.Uint64 else Uint32 in
    let is_negative x = O.(x < int 0) in
    let may_be_negative x = Dtype.Value.(vmin x < of_int 0) in
    let signed is_minus x = where is_minus (neg x) x in
    let magnitude x =
      let w = cast x unsigned in
      if is_literal x then
        cconst unsigned (`Int (Bigint.abs (Dtype.Value.to_z (vmin x))))
      else if may_be_negative x then signed (is_negative x) w
      else w
    in
    let q = cast (unsigned_quotient seeds (magnitude a) (magnitude b)) dt in
    match List.filter may_be_negative [ a; b ] with
    | [] -> q
    | [ x ] -> signed (is_negative x) q
    | _ -> signed (is_negative O.(a lxor b)) q

(* Rewriting *)

(* Numbers that no storage slot and no range of the kernel has. *)
let fresh_numbers sink =
  let all = toposort ~calls:Skip sink in
  let past n u =
    if is Op.Range u then List.fold_left max n (axis_id u) else n
  in
  let next =
    ref (List.fold_left past (free_slot Op.[ Buffer; Alloc ] all) all)
  in
  fun () ->
    incr next;
    !next

(* A new register for values of type [dt], read and written after [deps]. *)
let register fresh dt =
  let cell = placeholder ~slot:(fresh ()) ~addrspace:Reg [ 1 ] dt in
  fun deps -> index (after cell deps) [ int 0 ]

(* [common], but [value inside] where [rare] holds, computed in a loop that runs
   no trip elsewhere. [inside x] is x read from a register in the loop, so all
   that is computed from it is computed in the loop. *)
let branch fresh ~rare ~common value =
  let trip =
    range ~axis_type:Loop (Sym O.(where rare (int 1) (int 0))) [ fresh () ]
  in
  let inside x =
    if is_literal x then x
    else
      let at = register fresh (dtype x) in
      load (at [ store (at []) x; trip ]) []
  in
  let at = register fresh (dtype common) in
  let first = store (at []) common in
  let last = store (at [ first; trip ]) (value inside) in
  load (at [ end_ last [ trip ] ]) []

(* Float64's quotient, rounded, is float32's for any operands, in fewer nodes.
   But NVIDIA's GPUs have few float64 units. On an RTX 5000 Ada, 8 divisions of
   each of 4 million elements, 1 operand in 100 subnormal, take 435 us with it
   in the branch and 62 us with this. *)
let divide seeds fresh a b =
  branch fresh
    ~rare:O.(is_rare a lor is_rare b)
    ~common:(quotient seeds a b)
    (fun inside -> quotient_of_any seeds (inside a) (inside b))

let square_root seeds fresh x =
  branch fresh ~rare:(is_rare x) ~common:(root seeds x) (fun inside ->
      root_of_any seeds (inside x))

(* A float narrower than a float32 is computed in one. Float32 has at least
   twice its bits and two more, for which rounding twice is rounding once.

   A quotient that is subnormal in bfloat16 is subnormal in float32 too, and has
   fewer bits there. But where it is not a midpoint of bfloat16's it is at least
   2^-142 from one, as bfloat16's significands are below 2^8, and float32 moves
   it by 2^-150 at most. *)
let rewrite_float seeds fresh u =
  let dt = if is_double u then Dtype.Float64 else Float32 in
  let operand n = ccast (nth u n) dt in
  let result =
    if is Op.Sqrt u then square_root seeds fresh (operand 0)
    else divide seeds fresh (operand 0) (operand 1)
  in
  cast result (dtype u)

let rewrite_integer seeds u =
  let operand n = ccast (nth u n) (dtype u) in
  let a = operand 0 and b = operand 1 in
  let q = integer_quotient seeds a b in
  if is Op.Truncdiv u then q else O.(a - (q * b))

(* A seed is a function of a scalar. *)
let scalar u =
  let n = max_numel u in
  if n = 1 then u
  else
    Printf.ksprintf invalid_arg "no seed computes a vector: %s of %d lanes"
      (Op.name (op u))
      n

let lower seeds sink =
  let fresh = fresh_numbers sink in
  let rule ops dtype f =
    let op = Op.Set.of_list ops in
    Pattern_matcher.rule (Upat.v ~op ~dtype ~name:"u" ()) (fun m ->
        Some (f (scalar (m "u"))))
  in
  let rules =
    Pattern_matcher.v (fun () ->
        [
          rule Op.[ Fdiv; Sqrt ] Dtype.floats (rewrite_float seeds fresh);
          rule Op.[ Truncdiv; Truncmod ] Dtype.ints (rewrite_integer seeds);
        ])
  in
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink (After_sources rules)
