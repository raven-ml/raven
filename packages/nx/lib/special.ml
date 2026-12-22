(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Special functions, each one expression of the kernels' kinds, which nx.ml
   runs as one map.

   A function's regions run on every element, each over its inputs clamped into
   the region by [where], and [where] selects the region's result, so that every
   intermediate is finite where its region is not selected. Where an identity
   maps the whole domain into one region (a reflection, a recurrence shifted by
   a masked count), the input is mapped and one formula runs. Edges and NaN are
   selected last. The tables come from [Special_tables], which
   packages/nx/test/gen/special_tables.py writes. *)

module D = Nx_array.Dtype
module E = Nx_kernel.Prog.E
module T = Special_tables

(* In this file [x + y] and [x < y] are expressions. Counts are computed under
   [Stdlib.( … )]. *)
open E

(* The constant [v] in the dtype of [x]. *)
let lit x v = const (dtype x) v
let yes = const D.Bool true
let not b = b lxor yes
let isnan x = x <> x
let isfinite x = abs x < lit x Float.infinity

(* Horner from the leading coefficient, on coefficients that are expressions;
   [horner] on constants. *)
let horner_t cs t =
  let acc = ref cs.(0) in
  for i = 1 to Stdlib.(Array.length cs - 1) do
    acc := (!acc * t) + cs.(i)
  done;
  !acc

let horner cs t = horner_t (Array.map (lit t) cs) t

(* [x] where [inside], elsewhere the point [b] of the region. *)
let clamp inside x b = where inside x (lit x b)

(* [x] kept within [lo] and [hi], [lo <= hi]; a NaN stays. *)
let within lo hi x = where (x < lo) lo (where (x > hi) hi x)

(* The product of [f k] over the integers [k] from [first] to [last] below [n],
   each element's own count. *)
let product_below n first last f =
  let product = ref (lit n 1.) in
  for k = first to last do
    let k = float_of_int k in
    product := where (n > lit n k) (!product * f k) !product
  done;
  !product

let tables (type w) (x : (float, w) E.t) =
  match dtype x with D.Float64 -> T.float64 | _ -> T.float32

(* Logarithms rounded to a double, written out: [Stdlib.log] calls the C
   library, whose last bit may differ by system, and on Windows by domain.
   [log_0_9] and [log_0_01] are the logarithms of the doubles [0.9] and [0.01],
   the values they stand for. *)
let ln2 = 0x1.62e42fefa39efp-1
let ln10 = 0x1.26bb1bbb55516p+1
let log_pi = 0x1.250d048e7a1bdp+0
let log_2pi = 0x1.d67f1c864beb5p+0
let log_sqrt_2pi = 0.5 *. log_2pi
let log_two_over_sqrt_pi = 0x1.eeb95b094c191p-4
let log_0_9 = -0x1.af8e8210a415cp-4
let log_0_01 = -0x1.26bb1bbb55515p+2

let max_float_of (type w) (x : (float, w) E.t) =
  (D.float_format (dtype x)).max_finite

(* [log (max_float_of x)]. *)
let log_max_float_of (type w) (x : (float, w) E.t) =
  match dtype x with
  | D.Float64 -> 0x1.62e42fefa39efp+9
  | _ -> 0x1.62e42feba39efp+6

(* Error function *)

(* fdlibm's rationals for erf and erfc at [x], by region of [a = |x|]: erf's P/Q
   in [x^2] below 0.84375 ([small]), a P/Q about 1 to 1.25 ([near]), and the
   tails' R/S in [1/a^2] to 28 ([tail]), each over its argument clamped into its
   region ([Special_tables] holds the boundaries). Below 1.25 they give [erf]
   itself, [x + x P/Q] in [small], whose [1 - erf] is written two ways about
   0.25, and [erx + P/Q] at [a] in [near]. In [tail], [erfc a] is [exp (-a^2 -
   0.5625 + R/S) / a]. *)
type 'b erf_rationals = {
  small : (bool, D.bool_elt) E.t;
  near : (bool, D.bool_elt) E.t;
  tail : (bool, D.bool_elt) E.t;
  below_near : (bool, D.bool_elt) E.t; (* [a < 1.25], [small] or [near] *)
  erf_small : (float, 'b) E.t; (* [erf x] where [small] *)
  erfc_small : (float, 'b) E.t; (* [1 - erf x] where [small] *)
  pq : (float, 'b) E.t; (* [erf a - erx] where [near] *)
  at : (float, 'b) E.t; (* [a] where [tail], 2 elsewhere *)
  rs : (float, 'b) E.t; (* the tails' R/S in [1/at^2] *)
}

let erf_rationals x a =
  let lit = lit x in
  let small = a < lit T.erf_small_below
  and below_near = a < lit T.erf_near_below in
  let near = (not small) && below_near in
  let tail = (not below_near) && a < lit T.erfc_far_from in
  let xs = clamp small x 0.5 in
  let z = xs * xs in
  let xy = xs * (horner T.erf_small_p z / horner T.erf_small_q z) in
  let erf_small = xs + xy in
  let erfc_small =
    where
      (xs < lit T.erfc_small_split)
      (lit 1. - erf_small)
      (lit 0.5 - (xy + (xs - lit 0.5)))
  in
  let s = clamp near a 1. - lit 1. in
  let pq = horner T.erf_near_p s / horner T.erf_near_q s in
  let at = clamp tail a 2. in
  let w = recip (at * at) in
  let mid = at < lit T.erfc_mid_below in
  let rs =
    where mid (horner T.erfc_mid_p w) (horner T.erfc_far_p w)
    / where mid (horner T.erfc_mid_q w) (horner T.erfc_far_q w)
  in
  { small; near; tail; below_near; erf_small; erfc_small; pq; at; rs }

(* fdlibm's erfc from the rationals, 0 or 2 from 28. [x^2] is held exactly as
   [hi + lo] by [fma], so the exponential of its rounded part is exact in its
   argument. Its parts also give [erf x] below 1.25, to the relative precision
   of the rationals, and, from 1.25 up, [2/sqrt pi exp (-x^2) / erfc x = 2/sqrt
   pi x exp (0.5625 - R/S)], which divides no tiny number by another. *)
type 'b erfc_parts = {
  erfc : (float, 'b) E.t;
  erf : (float, 'b) E.t; (* [erf x] where [|x| < 1.25] *)
  upper : (bool, D.bool_elt) E.t; (* [x >= 1.25] *)
  ratio : (float, 'b) E.t; (* [2/sqrt pi exp (-x^2) / erfc x] where [upper] *)
}

let erfc_parts x =
  let lit = lit x in
  let a = abs x and positive = x > lit 0. in
  let r = erf_rationals x a in
  let r_near =
    where positive (lit (1. -. T.erx) - r.pq) (r.pq + lit T.erx + lit 1.)
  in
  let hi = r.at * r.at in
  let lo = fma r.at r.at (-hi) in
  let e = exp (-hi) * exp (r.rs - lit 0.5625 - lo) in
  let q = e / r.at in
  let r_tail = where positive q (lit 2. - q) in
  let r_far = where positive (lit 0.) (lit 2.) in
  let erf_near = r.pq + lit T.erx in
  {
    erfc =
      where r.small r.erfc_small
        (where r.near r_near (where r.tail r_tail r_far));
    erf = where r.small r.erf_small (where positive erf_near (-erf_near));
    upper = (not r.below_near) && positive;
    ratio = r.at * exp (lit 0.5625 - r.rs) * lit (2. /. Float.sqrt Float.pi);
  }

let erfc_at x = (erfc_parts x).erfc

(* erfinv: Giles' guess, single precision at float32 and double at float64, a
   polynomial in [w = -log ((1 - p)(1 + p))] or [sqrt w] by region, its
   coefficients selected per element; then one Newton step, whose derivative is
   the implicit one: on [erf y = p] below [|p| = erf 1.25], and on [erfc |y| = 1
   - |p|] above, where [1 - |p|] is exact and [erf] would round to 1. One
   [erfc_parts] serves both. *)
let erfinv_at p =
  let lit = lit p in
  let t = tables p in
  let edge = abs p >= lit 1. in
  let p = clamp (not edge) p 0. in
  let w = -log ((lit 1. - p) * (p + lit 1.)) in
  let central = w < lit t.erfinv_central_below
  and far = w >= lit t.erfinv_far_from in
  (* [sqrt] of [w] floored at 1, where the tails' polynomials are not selected:
     its derivative is infinite at [w = 0]. *)
  let r = sqrt (clamp (not central) w 1.) in
  let u =
    where central
      (w - lit t.erfinv_central_shift)
      (r - where far (lit t.erfinv_far_shift) (lit t.erfinv_near_shift))
  in
  let coefficient i =
    where central
      (lit t.erfinv_central.(i))
      (where far (lit t.erfinv_far.(i)) (lit t.erfinv_near.(i)))
  in
  let y =
    p * horner_t (Array.init (Array.length t.erfinv_central) coefficient) u
  in
  let inner = abs p < lit t.erfinv_newton_split in
  let a = abs y in
  let parts = erfc_parts (where inner y a) in
  (* [erf' y = 2/sqrt pi exp (-y^2)], so each step multiplies by its
     reciprocal. *)
  let slope = exp (y * y) * lit (Float.sqrt Float.pi /. 2.) in
  let central_y = y - ((parts.erf - p) * slope) in
  let tail_a = a + ((parts.erfc - (lit 1. - abs p)) * slope) in
  let tail_y = where (p < lit 0.) (-tail_a) tail_a in
  where inner central_y tail_y

(* [-x/sqrt 2] as [th + tl], for finite [x]. *)
let split_sqrt1_2 x =
  let lit = lit x in
  let t = tables x in
  let c = lit (-.t.sqrt1_2_hi) in
  let th = x * c in
  (th, fma x c (-th) + (x * lit (-.t.sqrt1_2_lo)))

(* The standard normal's distribution function at [x], [erfc t / 2] at [t =
   -x/sqrt 2 = th + tl], to first order in [tl]: [erfc (th + tl) = erfc th (1 -
   g tl)] for [g = 2/sqrt pi exp (-th^2) / erfc th], which the parts of [erfc
   th] give in the upper tail. Elsewhere [th] is clamped to [-erfc_far_from],
   below which [exp (-th^2)] is 0 already, so that [th^2] and its partial
   derivative stay finite for every finite [x]. *)
let ndtr_of th tl parts =
  let lit = lit th in
  let e = parts.erfc in
  let far = -.T.erfc_far_from in
  let tc = clamp (not parts.upper) (clamp (th >= lit far) th far) 0. in
  let g =
    exp (-(tc * tc))
    * lit (2. /. Float.sqrt Float.pi)
    / where parts.upper (lit 1.) e
  in
  let g = where parts.upper parts.ratio g in
  (* Where [erfc th] underflows to [+0], the correction would only flip its
     sign. *)
  where (e = lit 0.) e (e * lit 0.5 * (lit 1. - (g * tl)))

let ndtr_at x =
  let lit = lit x in
  let finite = isfinite x in
  let th, tl = split_sqrt1_2 (clamp finite x 0.) in
  let r = ndtr_of th tl (erfc_parts th) in
  where finite r (where (x > lit 0.) (lit 1.) (lit 0.))

(* [ndtr x]'s asymptotic series below the table's threshold, [ndtr x = pdf x /
   (-x) (1 + s)] for [s = sum_k (-1)^k (2k - 1)!! / x^(2k)]. *)
let ndtr_series x =
  let t = tables x in
  let v = recip (x * x) in
  v * horner t.log_ndtr_series v

(* [log (ndtr x)] below the table's threshold, from [s = ndtr_series x]: [-x^2/2
   - log (-x) - log (2 pi)/2 + log1p s]. *)
let log_ndtr_far x s =
  let lit = lit x in
  -((x * lit 0.5 * x) + log (-x)) - lit log_sqrt_2pi + log1p s

(* Whether [x] is positive, [ndtr (-|x|)], its logarithm, and [log (ndtr
   |x|)], from one [ndtr] at [-|x|]: the logarithm down to the table's
   threshold, [log_ndtr_far] below, and [log1p] of the negation. Beyond [-sqrt
   (2 max_float)], [x^2/2] overflows and the logarithm is [-infinity]; the far
   branch runs at a finite point there, so that its partial derivatives stay
   finite, an infinite [x]'s too. *)
let ndtr_halves x =
  let lit = lit x in
  let t = tables x in
  let positive = x > lit 0. in
  let y = where positive (-x) x in
  let below = y < lit t.log_ndtr_below in
  let n = ndtr_at y in
  let reach = -.(Float.sqrt 2. *. Float.sqrt (max_float_of x)) in
  let yf = clamp (below && y >= lit reach) y (2. *. t.log_ndtr_below) in
  let far = log_ndtr_far yf (ndtr_series yf) in
  let near = log (where below (lit 1.) n) in
  let far = where (y < lit reach) (lit Float.neg_infinity) far in
  (positive, n, where below far near, log1p (-n))

let log_ndtr_at x =
  let positive, _, lower, upper = ndtr_halves x in
  where positive upper lower

(* AS 241's guess on the lower tail, [x < 0] with [ndtr x = q] for [q] below
   [1/2 - ndtri_central_below], from its two rationals in [sqrt (-log q)], one
   evaluated with each coefficient selected. *)
let ndtri_tail_guess log_q =
  let lit = lit log_q in
  let t = tables log_q in
  let s = sqrt (-log_q) in
  let near = s <= lit T.ndtri_near_below in
  let u =
    where near
      (clamp near s 3. - lit T.ndtri_near_shift)
      (clamp (not near) s 6. - lit T.ndtri_far_shift)
  in
  let selected near_cs far_cs =
    horner_t
      (Array.map2 (fun n f -> where near (lit n) (lit f)) near_cs far_cs)
      u
  in
  -(selected t.ndtri_near_p t.ndtri_far_p
   / selected t.ndtri_near_q t.ndtri_far_q)

(* AS 241's central guess, [x] with [ndtr x = 1/2 + dc] for [|dc|] at most
   [ndtri_central_below]. *)
let ndtri_central dc =
  let t = tables dc in
  let r = lit dc T.ndtri_central_r - (dc * dc) in
  dc * (horner t.ndtri_central_p r / horner t.ndtri_central_q r)

(* AS 241 fits its tail rationals for [sqrt (-log q)] up to [ndtri_fit_r], [x =
   -38]. *)
let ndtri_fit_r = 27.

(* [x] with [ndtr x = 1/2 + d], from [d] and [log_q], the logarithm of the
   nearer tail's mass [1/2 - |d|], finite: a tail's mass may lie far below the
   least positive float while its logarithm keeps its digits. A guess on the
   nearer tail, then one Newton step: on [erf (x/sqrt 2)/2 = d] where [|d| <=
   0.425], from AS 241's central guess, whose residual is relative to [x]; on
   [log_ndtr x = log_q] in the tails. One [erfc_parts] serves both steps, at
   the central [x/sqrt 2] or at the tail's [-x/sqrt 2].

   Where AS 241 is fitted its tail guess is within 1e-7 at float32 and 3e-17
   at float64. Past it the rationals' relative error grows, to 1e-4 at [x =
   -1.4e4], and their powers overflow from about [x = -4e13] at float32 and
   [-3e45] at float64; there the guess is the asymptote [log (ndtr x) = -h -
   log (2h) / 2 - 1 / (2h) - log (2 pi) / 2 + O (1 / h^2)] for [h = x^2/2],
   solved for [h] by two fixed-point steps from [h = -log q - log (2 pi) / 2],
   which leave a relative error of 4e-10 at [x = -38], 2e-12 at [-100] and
   below the roundoff from [-500]. [log (2h)] is taken as [log h + log 2] and
   [1 / (2h)] as [0.5 / h], so that neither overflows where [h] is finite, as
   it is up to [sqrt (2 max_float)]. The step squares the guess's error, to
   below the roundoff of [x].

   Down to the table's threshold the tail step's ratio is [ndtr x / pdf x =
   exp (log_ndtr x + x^2/2 + log (2 pi)/2)]; below, [(1 + s) / (-x)] from
   [ndtr]'s series, where the sum in the exponent would cancel to a few units
   of the roundoff of [x^2] and float32 would be off by [e^8] at [x = -1e4]. *)
let ndtri_mass d log_q =
  let lit = lit d in
  let t = tables d in
  let central = abs d <= lit T.ndtri_central_below in
  let dc = clamp central d 0. in
  let xc = ndtri_central dc in
  let lower = d < lit 0. in
  let log_q = where central (lit log_0_01) log_q in
  let fit_log_q = -.(ndtri_fit_r *. ndtri_fit_r) in
  let fit = log_q >= lit fit_log_q in
  let rational = ndtri_tail_guess (clamp fit log_q fit_log_q) in
  let v = lit (-.log_sqrt_2pi) - clamp (not fit) log_q fit_log_q in
  let fixed h = v - ((log h + lit ln2) * lit 0.5) - (recip h * lit 0.5) in
  let asymptote = sqrt (fixed (fixed v)) * lit (-.Float.sqrt 2.) in
  let xt = where fit rational asymptote in
  let far = xt < lit t.log_ndtr_below in
  let xn = clamp (not far) xt t.log_ndtr_below in
  let xf = clamp far xt (2. *. t.log_ndtr_below) in
  let th, tl = split_sqrt1_2 xn in
  let parts = erfc_parts (where central (xc * lit (1. /. Float.sqrt 2.)) th) in
  let ln = log (ndtr_of th tl parts) in
  let s = ndtr_series xf in
  let lf = where far (log_ndtr_far xf s) ln in
  (* Each step divides by the density: [exp (x^2/2) sqrt (2 pi)] centrally,
     and in the tails the ratio above. One exponential serves both. *)
  let half_square x = x * lit 0.5 * x in
  let e =
    exp
      (where central (half_square xc) (ln + half_square xn + lit log_sqrt_2pi))
  in
  let residual = (parts.erf * lit 0.5) - dc in
  let central_x = xc - (residual * lit (Float.sqrt (2. *. Float.pi)) * e) in
  let ratio = where far ((s + lit 1.) / -xf) e in
  let tail_x = xt - ((lf - log_q) * ratio) in
  where central central_x (where lower tail_x (-tail_x))

let ndtri_at p =
  let lit = lit p in
  let q = where (p < lit 0.5) p (lit 1. - p) in
  ndtri_mass (p - lit 0.5) (log (clamp (q > lit 0.) q 0.01))

(* Gamma *)

(* [sin (pi f)] for [f] in [0, 1/2], a polynomial the generator fits, which asks
   nothing of [sin]'s reduction of large arguments. *)
let sinpi_half f =
  let t = tables f in
  f * horner t.sinpi (f * f)

(* [x] reduced modulo 2 exactly, [|x|] folded into [0, 1/2] as [f], and whether
   it was folded from (1/2, 1]: [|sin (pi x)| = sin (pi f)]. *)
let fold_pi x =
  let lit = lit x in
  let reduced = x - (round (x * lit 0.5) * lit 2.) in
  let m = abs reduced in
  let folded = m > lit 0.5 in
  (reduced, folded, where folded (lit 1. - m) m)

let sinpi_abs x =
  let _, _, f = fold_pi x in
  sinpi_half f

(* fdlibm's polynomials on (0, 2): [lgamma (2 - t)] about 2, [lgamma (tc + t)]
   about the minimum [tc] and [lgamma (1 + t)] about 1, each relative to the
   zero it starts from. *)
let lgamma_about_two t = (t * horner T.lgamma_a t) - (t * lit t 0.5)

let lgamma_about_min t =
  let lit = lit t in
  (t * t * horner T.lgamma_t t) - lit T.lgamma_tt + lit T.lgamma_tf

let lgamma_about_one t =
  (t * horner T.lgamma_u t / horner T.lgamma_v t) - (t * lit t 0.5)

(* fdlibm's lgamma for [y > 0]: on (0, 2) polynomials about 1, the minimum and
   2, with [-log y] below 0.9; on [2, 8) its rational on [2, 3) after a shift
   down by a masked count; from 8 Stirling's series. *)
let lgamma_pos y =
  let lit = lit y in
  let below2 = y < lit T.lgamma_shift_from in
  let below8 = y < lit T.lgamma_stirling_from in
  let small = y < lit T.lgamma_small in
  let ys = clamp below2 y 1.5 in
  let ym = clamp ((not below2) && below8) y 2.5 in
  let i = floor ym in
  let f = ym - i in
  let last = Stdlib.(int_of_float T.lgamma_stirling_from - 2) in
  let z = product_below i 2 last (fun k -> f + lit k) in
  let yb = clamp (not below8) y 10. in
  (* One logarithm serves the three regions: of [y] below 0.9, of the shift's
     product on [2, 8) and of [y] from 8. *)
  let log_y = log (where small (clamp small ys 0.5) (where below8 z yb)) in
  let r_log = where small (-log_y) (lit 0.) in
  let about_one_or_two =
    where small (ys >= lit T.lgamma_c) (ys >= lit T.lgamma_f)
  in
  let about_min =
    (not about_one_or_two)
    && where small (ys >= lit T.lgamma_b) (ys >= lit T.lgamma_e)
  in
  let t0 =
    clamp about_one_or_two (where small (lit 1. - ys) (lit 2. - ys)) 0.1
  in
  let p0 = lgamma_about_two t0 in
  let t1 =
    clamp about_min
      (where small (ys - lit (T.lgamma_tc -. 1.)) (ys - lit T.lgamma_tc))
      0.
  in
  let p1 = lgamma_about_min t1 in
  let t2 =
    clamp
      (not (about_one_or_two || about_min))
      (where small ys (ys - lit 1.))
      0.1
  in
  let p2 = lgamma_about_one t2 in
  let r_small = r_log + where about_one_or_two p0 (where about_min p1 p2) in
  let pm = (f * lit 0.5) + (f * horner T.lgamma_s f / horner T.lgamma_r f) in
  let r_mid = pm + log_y in
  let zz = recip yb in
  let w = (zz * horner T.lgamma_w (zz * zz)) + lit T.lgamma_w0 in
  let r_big = ((yb - lit 0.5) * (log_y - lit 1.)) + w in
  where below2 r_small (where below8 r_mid r_big)

let epsilon (type w) (x : (float, w) E.t) = (D.float_format (dtype x)).epsilon

let min_normal (type w) (x : (float, w) E.t) =
  (D.float_format (dtype x)).min_normal

let euler_gamma = 0.57721566490153286061

(* [log |Gamma x|]: [-log |x| - gamma x] below [epsilon] in magnitude, where
   [sin (pi x)] would round [pi x]; below 0 the reflection [log pi - log |sin
   (pi x)| - lgamma (1 - x)]; +inf at the poles. *)
let lgamma_at x =
  let lit = lit x in
  let eps = epsilon x in
  let negative = x < lit 0. in
  let regular = isfinite x && not (x = lit 0.) in
  let y = clamp regular (where negative (lit 1. - x) x) 1. in
  let r = lgamma_pos y in
  let s = sinpi_abs (clamp (negative && regular) x (-0.5)) in
  let pole = s = lit 0. in
  let reflected = lit log_pi - log (where pole (lit 1.) s) - r in
  let inf = lit Float.infinity in
  let r = where negative (where pole inf reflected) r in
  let tiny = regular && abs x < lit eps in
  let xt = clamp tiny x (eps /. 2.) in
  let r = where tiny (-log (abs xt) - (xt * lit euler_gamma)) r in
  where regular r (where (x = lit Float.neg_infinity) (lit Float.nan) inf)

(* digamma for [y > 0]: on [1, 2] [(y - root) g (y - 3/2)]; below 1 and from 2
   to the table's threshold the recurrence [psi y = psi (y - 1) + 1/(y - 1)]
   maps [y] into [1, 2] by a masked count; from the threshold [log y - 1/(2y) -
   sum_k B_2k / (2k y^2k)]. *)
let digamma_pos y =
  let lit = lit y in
  let t = tables y in
  let below1 = y < lit 1. and asymptotic = y >= lit t.digamma_from in
  let ym = clamp (not asymptotic) y 1.5 in
  let n = where (ym >= lit 2.) (floor ym - lit 1.) (lit 0.) in
  let c = where (ym < lit 1.) (ym + lit 1.) (ym - n) in
  let core =
    (c - lit t.digamma_root_hi - lit t.digamma_root_lo)
    * horner t.digamma_core (c - lit 1.5)
  in
  let shift = ref (lit 0.) in
  for k = 1 to Stdlib.(int_of_float t.digamma_from - 2) do
    let on = n >= lit (float_of_int k) in
    let d = where on (ym - lit (float_of_int k)) (lit 1.) in
    shift := !shift + where on (recip d) (lit 0.)
  done;
  let shift = where below1 (-recip (clamp below1 ym 0.5)) !shift in
  let ya = clamp asymptotic y (2. *. t.digamma_from) in
  let v = recip (ya * ya) in
  let far = log ya - (lit 0.5 / ya) - (v * horner t.digamma_series v) in
  where asymptotic far (shift + core)

(* digamma: [-1/x - gamma] below [epsilon] in magnitude, where the reflection's
   [cot] would form [1/sin^2] past the range in its derivative; below 0 the
   reflection [psi (1 - x) - pi cot (pi x)], NaN at the poles; [-inf] at [+0]
   and [+inf] at [-0]. *)
let digamma_at x =
  let lit = lit x in
  let eps = epsilon x in
  let negative = x < lit 0. in
  let zero = x = lit 0. in
  let regular = isfinite x && not zero in
  let tiny = regular && abs x < lit eps in
  let y = clamp (regular && not tiny) (where negative (lit 1. - x) x) 1. in
  let r = digamma_pos y in
  let reflect = regular && negative && not tiny in
  let xn = clamp reflect x (-0.5) in
  let reduced, folded, f = fold_pi xn in
  let sin_f = sinpi_half f in
  let cos_f = sinpi_half (lit 0.5 - f) in
  let pole = sin_f = lit 0. in
  let cot = cos_f / where pole (lit 1.) sin_f in
  let cot = where (folded lxor (reduced < lit 0.)) (-cot) cot in
  let reflected = r - (cot * lit Float.pi) in
  let r = where negative (where pole (lit Float.nan) reflected) r in
  let xt = clamp tiny x (eps /. 2.) in
  let r = where tiny (-recip xt - lit euler_gamma) r in
  let edge =
    where zero
      (where (recip x < lit 0.) (lit Float.infinity) (lit Float.neg_infinity))
      (where (x = lit Float.infinity) x (lit Float.nan))
  in
  where regular r edge

(* fdlibm's [w] less its constant: Stirling's correction [s x = lgamma x - (x -
   1/2) log x + x - log (2 pi)/2], a polynomial in [1/x]. *)
let stirling x =
  let z = recip x in
  z * horner T.lgamma_w (z * z)

(* [s q - s (q + p)], each power's difference written as [1/q^n - 1/(q + p)^n =
   p z1 z2 (z1^(n-1) + z1^(n-2) z2 + ... + z2^(n-1))] for [z1 = 1/q] and [z2 =
   1/(q + p)], so that its derivative in [q] is not lost where [q + p] rounds to
   [q]. *)
let stirling_difference q p =
  let lit = lit q in
  let z1 = recip q and z2 = recip (q + p) in
  (* [h] is the sum of the [m + 1] products of [m] factors [z1] or [z2]. *)
  let h = ref (lit 1.) and z1m = ref (lit 1.) in
  let terms = Array.length T.lgamma_w in
  let sum = ref (lit 0.) in
  for m = 0 to Stdlib.((2 * terms) - 2) do
    if Stdlib.(m > 0) then (
      z1m := !z1m * z1;
      h := (z2 * !h) + !z1m);
    if Stdlib.(m mod 2 = 0) then
      (* [T.lgamma_w] is highest degree first: [w_k] for [n = 2k - 1] is at
         [terms - k]. *)
      sum := !sum + (!h * lit T.lgamma_w.(Stdlib.(terms - 1 - (m / 2))))
  done;
  p * (z1 * z2) * !sum

(* [lgamma (q + p) - lgamma q] for [p, q > 0], written from [Q = q + n], [n] the
   masked count that takes [q] past 8, as Stirling's series at [Q], [p (log Q -
   1) + (p + Q - 1/2) log1p (p/Q)] and the corrections' difference, less the
   shift's [log1p] of [prod_k (1 + p/(q + k)) - 1], accumulated without
   cancelling. Each term is a function of [p/q] or of a difference written as
   one, so the derivative in either argument keeps its precision when [p] is far
   below [q]. [tail] is all but [p (log Q - 1)]. *)
type 'b shift = {
  big_q : (float, 'b) E.t;
  log_q : (float, 'b) E.t;
  l1 : (float, 'b) E.t; (* [log1p (p/Q)] *)
  corrections : (float, 'b) E.t;
  tail : (float, 'b) E.t;
}

let shift p q =
  let lit = lit p in
  let n =
    where
      (q >= lit T.lgamma_stirling_from)
      (lit 0.)
      (lit T.lgamma_stirling_from - floor q)
  in
  let big_q = q + n in
  let log_q = log big_q in
  (* [log1p h] for [h = p/Q] as [h r], with [r = log1p h / h = 1 - h/2] where
     [h^2] is below [epsilon], which keeps every intermediate normal where the
     result is. *)
  let h = p / big_q in
  let series = h < lit (Float.sqrt (epsilon h)) in
  let hl = clamp (not series) h 0.5 in
  let r = where series (lit 1. - (h * lit 0.5)) (log1p hl / hl) in
  let corrections = stirling_difference big_q p in
  let e = ref (lit 0.) in
  for k = 0 to Stdlib.(int_of_float T.lgamma_stirling_from - 1) do
    let hk = p / (q + lit (float_of_int k)) in
    let hk = where (n > lit (float_of_int k)) hk (lit 0.) in
    e := !e + (hk + (!e * hk))
  done;
  let tail =
    (p * (((p - lit 0.5) / big_q) + lit 1.) * r) - (corrections + log1p !e)
  in
  { big_q; log_q; l1 = h * r; corrections; tail }

(* [log B(a, b)], with [p <= q] the arguments, is [lgamma p - (lgamma (p + q) -
   lgamma q)]. From [p = 8], [lgamma p] is Stirling's series too: [(p - 1/2) log
   (p/(p + q)) + (q - 1/2) log (q/(p + q)) - log (p + q)/2 + log (2 pi)/2] and
   the corrections, no term of which overflows before the result does. *)
let lbeta_at a b =
  let lit = lit a in
  let le = a <= b in
  let p0 = where le a b and q0 = where le b a in
  let valid = p0 > lit 0. && q0 < lit Float.infinity in
  let p = clamp valid p0 1. and q = clamp valid q0 1. in
  let large = p >= lit T.lgamma_stirling_from in
  let s = shift p q in
  let difference = (p * (s.log_q - lit 1.)) + s.tail in
  let small = lgamma_pos (clamp (not large) p 1.) - difference in
  let pl = clamp large p 10. in
  let large_r =
    ((pl - lit 0.5) * (log (pl / s.big_q) - s.l1))
    - ((s.big_q - lit 0.5) * s.l1)
    - ((s.log_q + s.l1) * lit 0.5)
    + (stirling pl + s.corrections + lit log_sqrt_2pi)
  in
  let r = where large large_r small in
  let nan = lit Float.nan in
  let edge =
    where
      (p0 > lit 0.)
      (lit Float.neg_infinity)
      (where (q0 = lit Float.infinity) nan (lit Float.infinity))
  in
  let r = where valid r edge in
  where (isnan a || isnan b || p0 < lit 0.) nan r

(* Modified Bessel functions *)

(* [sum_k cs.(k) T_k t] by Clenshaw's recurrence. *)
let clenshaw cs t =
  let lit = lit t in
  let n = Array.length cs in
  let two_t = t + t in
  let b1 = ref (lit cs.(Stdlib.(n - 1))) and b2 = ref (lit 0.) in
  for k = Stdlib.(n - 2) downto 1 do
    let b = lit cs.(k) + (two_t * !b1) - !b2 in
    b2 := !b1;
    b1 := b
  done;
  lit cs.(0) + (t * !b1) - !b2

(* [i0e] and [i1e] at [a = |x|], taken by selection so that [-0] takes the
   right-hand branch with [+0]. On [0, bessel_split], [near] is the series of
   [q] with [i0e a h = 1 + a q], so that [i0e 0] is 1, or of [h^2 i1e a / a],
   for [h = 1 + bessel_weight a], the weight keeping the series' terms of the
   order of its value; above, [far] is the series of [sqrt a i0e a] or [sqrt a
   i1e a]. Each region runs on its clamped [a]. *)
let bessel_parts x near far =
  let lit = lit x in
  let a = where (x < lit 0.) (-x) x in
  let inside = a <= lit T.bessel_split in
  let an = clamp inside a (T.bessel_split /. 2.) in
  let h = (an * lit T.bessel_weight) + lit 1. in
  let tn = (an * lit (2. /. T.bessel_split)) - lit 1. in
  let af = clamp (not inside) a (2. *. T.bessel_split) in
  let tf = (lit (2. *. T.bessel_split) / af) - lit 1. in
  (inside, an, clenshaw near tn, h, clenshaw far tf / sqrt af)

let i0e_at x =
  let t = tables x in
  let inside, a, q, h, far = bessel_parts x t.i0e_near t.i0e_far in
  where inside (((a * q) + lit x 1.) / h) far

let i1e_at x =
  let t = tables x in
  let inside, _, near, h, far = bessel_parts x t.i1e_near t.i1e_far in
  where inside (x * (near / (h * h))) (where (x < lit x 0.) (-far) far)

(* Incomplete gamma *)

(* [log Γ(1 + a) / a] for [a] in (0, 1], from fdlibm's polynomials: about 2 in
   [1 - a], about the minimum, and about 1 in [a], where it is a ratio of
   polynomials that holds its precision for a subnormal [a]. *)
let lgamma1p_ratio a =
  let lit = lit a in
  let two = a >= lit T.lgamma_c in
  let low = not two in
  let about_min = low && a >= lit T.lgamma_b in
  let about_one = low && not about_min in
  let a1 = clamp about_one a 0.1 in
  let near_one = (horner T.lgamma_u a1 / horner T.lgamma_v a1) - lit 0.5 in
  let far =
    where two
      (lgamma_about_two (clamp two (lit 1. - a) 0.1))
      (lgamma_about_min (clamp about_min (a - lit (T.lgamma_tc -. 1.)) 0.))
  in
  where about_one near_one (far / clamp (not about_one) a 0.5)

(* [S w = sum_j w^(j - 1) / (2j + 1)] to [n] terms: [atanh z = z (1 + z^2 S
   z^2)]. *)
let atanh_series n w =
  let c i = 1. /. float_of_int Stdlib.((2 * (n - i)) + 1) in
  horner (Array.init n c) w

(* Stirling's correction [s a = lgamma a - (a - 1/2) log a + a - log (2 pi)/2]
   for [a >= 1]: fdlibm's polynomial from 8, and below, shifted past 8 by the
   masked count [n]: [s a = s (a + n) + sum_(k < n) (s (a + k) - s (a + k +
   1))], each difference [z^2 S z^2] for [z = 1/(2 (a + k) + 1)], with no
   cancellation. *)
let stirling_from_one (t : T.t) a =
  let lit = lit a in
  let n = where (a >= lit 8.) (lit 0.) (lit 8. - floor a) in
  let s = ref (stirling (a + n)) in
  Array.iteri
    (fun k terms ->
      let z = recip ((a * lit 2.) + lit (float_of_int Stdlib.((2 * k) + 1))) in
      let w = z * z in
      let d = w * atanh_series terms w in
      s := !s + where (n > lit (float_of_int k)) d (lit 0.))
    t.igamma_shift_terms;
  !s

(* [erfc w e^(w^2)] for [w >= 0]: fdlibm's erfc with the exponential folded in,
   [e^(w^2) erfc w] below 1.25 and [exp (R/S - 0.5625) / w] in the tail, and
   from [erfc_far_from], where the tail ends and its rationals lose their
   precision, the asymptotic series. *)
let erfcx_at w =
  let lit = lit w in
  let t = tables w in
  let r = erf_rationals w w in
  let e_near = lit (1. -. T.erx) - r.pq in
  let wb = clamp r.below_near w 0.5 in
  let r_below = exp (wb * wb) * where r.small r.erfc_small e_near in
  let r_tail = exp (r.rs - lit 0.5625) / r.at in
  let far = w >= lit T.erfc_far_from in
  let wf = clamp far w (2. *. T.erfc_far_from) in
  let r_far =
    horner t.erfcx_series (recip (wf * wf * lit 2.))
    / (wf * lit (Float.sqrt Float.pi))
  in
  where r.below_near r_below (where r.tail r_tail r_far)

(* Temme's sum [T = sum_k c_k(eta) u^k], [u = 1/a], each [c_k] a polynomial in
   [eta], as [c_k + u s] from the highest [k]: a gradient adds its terms in the
   order of the program's nodes, which the order of [+]'s operands sets. *)
let temme_sum (t : T.t) eta u =
  let cs = Array.map (fun c -> horner c eta) t.igamma_temme in
  let s = ref cs.(0) in
  for k = 1 to Stdlib.(Array.length cs - 1) do
    s := cs.(k) + (u * !s)
  done;
  !s

(* [log (1 - e^l)] for [l < 0]. *)
let log1mexp l =
  let near = l > lit l (-.ln2) in
  where near
    (log (-expm1 (clamp near l (-1.))))
    (log1p (-exp (clamp (not near) l (-1.))))

(* Q's continued fraction for [x >= max (a, igamma_corner)]: [x + 1 - a - f],
   whose reciprocal is [Q e^x x^-a Gamma(a)], Legendre's fraction evaluated
   backward from its fixed depth. *)
let igamma_cf (t : T.t) a x =
  let lit = lit x in
  let xa = x - a in
  let f = ref (lit 0.) in
  for n = t.igamma_cf_depth downto 1 do
    let k = float_of_int n in
    f := (lit k - a) * lit k / (xa + lit ((2. *. k) +. 1.) - !f)
  done;
  xa + lit 1. - !f

(* The corner's [x J], [J = sum_n (-x)^(n-1) / ((a + n) n!)], for [a < 1] and [x
   < igamma_corner]. *)
let corner_series (t : T.t) a x =
  let lit = lit x in
  let jsum = ref (lit 0.) in
  let factorial = ref 1. in
  let terms = t.igamma_corner_terms in
  for n = 1 to terms do
    factorial := !factorial *. float_of_int n
  done;
  for n = terms downto 1 do
    jsum := recip ((a + lit (float_of_int n)) * lit !factorial) - (x * !jsum);
    factorial := !factorial /. float_of_int n
  done;
  x * !jsum

(* The corner's [c = a log x - log Gamma(1 + a)] and [j = a x J]: [Q = e^c j -
   expm1 c]. *)
let igamma_corner_parts (t : T.t) a x log_x =
  (a * (log_x - lgamma1p_ratio a), a * corner_series t a x)

(* The logarithms of the incomplete gamma ratio [P(a, x)] and of [Q(a, x) = 1 -
   P(a, x)], for finite [a > 0] and [x >= 0], [log_x] being [log x], finite
   where [x] underflows; and a function of which tail [T] is meant, the upper or
   not, that gives the logarithm of the slope [x pdf(x) / T] of [log T] in [log
   x]. After DiDonato and Morris's GRATIO (ACM TOMS 654), each region of which
   computes the tail it keeps precise.

   In the corner [a < 1], [x < 1.1], both: [P = x^a / Γ(1 + a) (1 - j)] and [Q =
   e^c j - expm1 c], [c = a log x - log Γ(1 + a)], [j] a series in [x].

   From [a = 20] where [|x/a - 1| <= 0.4], the smaller, by Temme's uniform
   expansion [e^-y (erfc w e^(w^2) / 2 ± T / sqrt (2 pi a))] for [y = w^2 = a
   eta^2 / 2], [eta = v sqrt (2 kappa)] analytic through [x = a].

   Elsewhere [P] by its series for [x] below [max (a, 1.1)], and [Q] beyond by
   Legendre's continued fraction, evaluated backward.

   The other tail is [log (1 - e^l)] of the computed one, never above 0.9. The
   prefactor's exponent below [a = 1] is [a log x - x - log Γ(1 + a)]; from 1 it
   is [-bd0 - log (2 pi a)/2 - s a], [bd0 = a (mu - log1p mu)] for [mu = x/a -
   1] (Loader), which in [v = (x - a)/(x + a)] is [a v^2 kappa], [kappa = 2/(1 -
   v) - 2 v S v^2], up to [|v| = 1/2], and [x - a - a log (x/a)] beyond. *)
let igamma_core a x log_x =
  let lit = lit x in
  let t = tables a in
  let corner = a < lit 1. && x < lit T.igamma_corner in
  let temme =
    a >= lit T.igamma_temme_from && abs (x - a) <= a * lit T.igamma_temme_width
  in
  let below = x < lit T.igamma_corner || x < a in
  let series = (not temme) && a >= lit 1. && below in
  let cf = not (corner || temme || series) in
  (* The prefactor. *)
  let small_a = a < lit 1. in
  let a_lo = clamp small_a a 0.5 in
  let lg1p_ratio = lgamma1p_ratio a_lo in
  let direct = (a_lo * (log_x - lg1p_ratio)) - x in
  let a_hi = clamp (not small_a) a 1. in
  let v = (x - a_hi) / (x + a_hi) in
  let near = abs v <= lit T.igamma_near_v in
  let vn = clamp near v 0. in
  let w = vn * vn in
  let s = atanh_series t.igamma_near_terms w in
  let kappa = (lit 2. / (lit 1. - vn)) - (vn * s * lit 2.) in
  let lam = x / a_hi in
  (* Far below [a] the logarithm is a difference: through [log lam] the slope [a
     / x] would pass as [a² / x], which can overflow. The cut is a normal number
     at float16 too. *)
  let tiny = lam < lit (Float.max 0x1p-60 (min_normal lam)) in
  let log_lam =
    where tiny (log_x - log a_hi) (log (clamp (not (near || tiny)) lam 4.))
  in
  let bd0 = where near (a_hi * w * kappa) (x - a_hi - (a_hi * log_lam)) in
  let log_a = log a_hi in
  let lr =
    where small_a direct
      (-(bd0 + ((log_a + lit log_2pi) * lit 0.5) + stirling_from_one t a_hi))
  in
  (* P's series. *)
  let a_s = clamp series a 2. and x_s = clamp series x 1. in
  let sum = ref (lit 1.) in
  for n = t.igamma_series_terms downto 1 do
    sum := (!sum * (x_s / (a_s + lit (float_of_int n)))) + lit 1.
  done;
  let lp_series = lr + log !sum in
  (* Q's continued fraction. *)
  let a_c = clamp cf a 1. and x_c = clamp cf x 2. in
  let cf_x = igamma_cf t a_c x_c in
  let lq_cf = lr + log a_c - log cf_x in
  (* The corner. *)
  let x_k = clamp corner x 0.5 in
  let log_xk = clamp corner log_x (-.ln2) in
  let xj = corner_series t a_lo x_k in
  let c_a = log_xk - lg1p_ratio in
  let c = a_lo * c_a in
  let j = a_lo * xj in
  (* At a shape below [2^-60] whose [c] is small, as it is but where [x] itself
     underflows, [log P = a (c/a - x J)] and [Q / a = e^c x J - (c / a) (1 +
     c/2)], to within [a] and [c^2] relatively, keep their precision and sign as
     [a] becomes subnormal, and [log a] the derivative. *)
  let tiny_a = a_lo < lit 0x1p-60 && abs c < lit 0x1p-28 in
  let lp_corner = where tiny_a (a_lo * (c_a - xj)) (c + log1p (-j)) in
  let q_a = (exp c * xj) - (c_a * ((c * lit 0.5) + lit 1.)) in
  let lq_corner =
    where tiny_a
      (log a_lo + log (where tiny_a q_a (lit 1.)))
      (log ((exp c * j) - expm1 c))
  in
  (* Temme's expansion. *)
  let eta = vn * sqrt (kappa * lit 2.) in
  let eta = clamp temme eta 0. and a_t = clamp temme a_hi 40. in
  let q_native = eta >= lit 0. in
  let wt = where q_native eta (-eta) * sqrt (a_t * lit 0.5) in
  let tt = temme_sum t eta (recip a_t) in
  let scaled =
    (erfcx_at wt * lit 0.5)
    + (where q_native tt (-tt) / sqrt (a_t * lit (2. *. Float.pi)))
  in
  let lt_temme = log scaled - (wt * wt) in
  (* Each region's tail, and the other. *)
  let native = where temme lt_temme (where series lp_series lq_cf) in
  let native_upper = where temme q_native (not series) in
  let other = log1mexp native in
  let lp = where corner lp_corner (where native_upper other native) in
  let lq = where corner lq_corner (where native_upper native other) in
  (* The slope's logarithm [lr + log a - log T], which a region forms from its
     own ratio where it computes [T] directly, as [log a - log sum], [log cf],
     [log (sqrt (a / 2 pi) e^-s(a) / scaled)] and [log a - x - log1p (-j)]:
     where [T] is tiny the difference of the two logarithms would keep only
     their absolute error, some [|log T| ε], and the slope that much relative
     error. *)
  let lr_a = lr + log a in
  let ls_temme =
    (log a_t * lit 0.5)
    - lit log_sqrt_2pi - stirling_from_one t a_t - log scaled
  in
  let ls_native =
    where temme ls_temme (where series (log a_s - log !sum) (log cf_x))
  in
  let log_slope upper =
    where corner
      (where upper (lr_a - lq_corner) (log a_lo - x_k - log1p (-j)))
      (where (native_upper lxor upper) (lr_a - other) ls_native)
  in
  (lp, lq, log_slope)

(* Where [a = 0] each tail is its limit: [P(a, x) = 1 - a E1(x) + O(a^2)] for [x
   > 0], so [P = 1] and [Q = 0]. [Q] is written there as [a] times [Q/a] at [a =
   2^-61], whose relative error from [E1(x)] is about [2^-61], so that its slope
   in [a] is [E1(x)]. *)
let limit_a = 0x1p-61

(* A tail on the whole domain, [P(a, x)] or, where [upper], [Q(a, x)], as its
   logarithm and its value. [P] is 0 at [x = 0] and where [a = inf], 1 at [x =
   inf] and, as its limit, at [a = 0]; NaN outside [a >= 0, x >= 0], at a NaN,
   at [a = x = 0] and at [a = x = inf]. *)
let gamma_tail upper a x =
  let lit = lit x in
  let a_inf = a = lit Float.infinity and x_inf = x = lit Float.infinity in
  let zero = x = lit 0. and a_zero = a = lit 0. in
  let nan =
    isnan a || isnan x
    || a < lit 0.
    || x < lit 0.
    || (a_inf && x_inf) || (a_zero && zero)
  in
  let limit = a_zero && not (nan || x_inf) in
  let regular = not (nan || a_inf || a_zero || x_inf || zero) in
  let a_c = where limit (lit limit_a) (clamp regular a 1.) in
  let x_c = clamp (regular || limit) x 1. in
  let lp, lq, _ = igamma_core a_c x_c (log x_c) in
  let r = where (upper || limit) lq lp in
  (* [a + 0] is [+0] at [-0], with [a]'s slope. *)
  let q =
    (clamp limit a 0. + lit 0.) * exp (where limit (r - log a_c) (lit 0.))
  in
  let p_zero = a_inf || zero in
  (* Where [a = inf], [Q] tends to 1 from below for [x > 0]: its logarithm is
     [-0]. *)
  let edge =
    where (p_zero lxor upper) (lit Float.neg_infinity)
      (where (a_inf && not zero) (lit (-0.)) (lit 0.))
  in
  (* [log Q] is [-inf] there, selected: a logarithm of [0] would make every
     slope through it NaN. *)
  let at_limit = where upper (lit Float.neg_infinity) (log1p (-q)) in
  let l =
    where regular r (where limit at_limit (where nan (lit Float.nan) edge))
  in
  let v = where limit (where upper q (lit 1. - q)) (exp l) in
  (* At [x = 0], where [P(a, x) = x^a / Γ(a + 1) + O(x^(a + 1))], the value is
     written so that its slope in [x] is that limit's: 1 at [a = 1] and 0 above.
     [x + 0] is [+0] at [x = -0], with [x]'s slope. *)
  let at_zero = zero && a > lit 0. && isfinite a in
  let p = where (a = lit 1.) (x + lit 0.) (lit 0.) in
  (l, where at_zero (where upper (lit 1. - p) p) v)

(* [log Γ(1 + a)] for [a >= 1], as precise as a guess needs. *)
let lgamma_a1 (t : T.t) a =
  let lit = lit a in
  ((a + lit 0.5) * log a) - a + (stirling_from_one t a + lit log_sqrt_2pi)

(* GAMINV's asymptotic form for a large [x] from [y = -log (q Γ(a))]: [x = y +
   c1 + c2/y + ... + c5/y^4], each [c_k] a polynomial in [c1 = (a - 1) log y]
   whose coefficients are polynomials in [a]. *)
let gaminv_asymptotic a y =
  let lit = lit a in
  let s = lit 1. - a in
  let c1 = -(s * log y) in
  let p cs = horner cs a in
  let c2 = -(s * (c1 + lit 1.)) in
  let c3 = s * horner_t [| lit 0.5; lit 2. - a; p [| -1.5; 2.5 |] |] c1 in
  let c4 =
    -(s
     * horner_t
         [|
           lit (1. /. 3.);
           p [| -1.5; 2.5 |];
           p [| 1.; -6.; 7. |];
           p [| 11. /. 6.; -46. /. 6.; 47. /. 6. |];
         |]
         c1)
  in
  let c5 =
    -(s
     * horner_t
         [|
           lit (-0.25);
           p [| 11. /. 6.; -17. /. 6. |];
           p [| -3.; 13.; -13. |];
           p [| 1.; -12.5; 36.; -30.5 |];
           p [| 25. /. 12.; -195. /. 12.; 477. /. 12.; -379. /. 12. |];
         |]
         c1)
  in
  horner_t [| c5; c4; c3; c2; c1 |] (recip y) + y

(* DiDonato and Morris's initial approximation (GAMINV, TOMS 654) to [log x],
   for finite [a > 0], the smaller tail's logarithm [l] and which tail it is,
   [lp] and [lq] the logarithms of [P] and [Q]: within about 0.1 of [log x].
   Below [a = 1], forms in [B = q Γ(1 + a) / a] for a large [x], and a power
   [x^a / Γ(1 + a)] on [P] otherwise; from 1, a normal quantile's expansion
   about [a], then corrections in either tail. *)
let gaminv_guess t a l q_tail lp lq =
  let lit = lit a in
  let small = a < lit 1. in
  let a_lo = clamp small a 0.5 in
  let lg1_lo = a_lo * lgamma1p_ratio a_lo in
  (* Below 1, a large [x] where [B < 0.45], [y = -log B]. *)
  let y = -(lq + (lg1_lo - log a_lo)) in
  let b = exp (-y) in
  let large_x = small && b < lit 0.45 in
  let yl = clamp large_x y 1. and al = clamp large_x a 0.5 in
  let bl = exp (-yl) in
  let s = lit 1. - al in
  let tt = yl - (s * log yl) in
  let g_tiny_a =
    let e = -(bl + lit euler_gamma) in
    e + (exp e * exp (exp e))
  in
  let g_mid = log (yl - (s * log tt) - log1p (s / (tt + lit 1.))) in
  let u =
    (((tt + ((lit 3. - al) * lit 2.)) * tt) + ((lit 2. - al) * (lit 3. - al)))
    / (((tt + (lit 5. - al)) * tt) + lit 2.)
  in
  let g_low_b = log (yl - (s * log tt) - log u) in
  let g_asym = log (gaminv_asymptotic al (clamp (bl < lit 0.01) yl 100.)) in
  let g_large =
    where
      (al < lit 0.3 && bl >= lit 0.35)
      g_tiny_a
      (where (bl >= lit 0.15) g_mid (where (bl > lit 0.01) g_low_b g_asym))
  in
  (* Below 1 otherwise, the power form on [P], divided by [1 - x/(a + 1)]. *)
  let power =
    where
      (lq - y < lit (-8. *. ln10))
      (-((exp lq / a_lo) + lit euler_gamma))
      ((lp + lg1_lo) / a_lo)
  in
  let ratio = exp power / (a_lo + lit 1.) in
  let g_power = power - log1p (-where (ratio < lit 0.9) ratio (lit 0.9)) in
  let below_one = where large_x g_large g_power in
  (* From 1, the normal quantile's expansion. *)
  let ah = clamp (not small) a 2. in
  let lg1 = lgamma_a1 t ah in
  let y = -(lq + (lg1 - log ah)) in
  let r = sqrt (l * lit (-2.)) in
  let n = r - (horner T.igamma_guess_p r / horner T.igamma_guess_q r) in
  let n = where q_tail n (-n) in
  let ra = sqrt ah and n2 = n * n in
  let xc =
    ah + (n * ra)
    + ((n2 - lit 1.) * lit (1. /. 3.))
    + (n * (n2 - lit 7.) / (ra * lit 36.))
    + (n
       * ((((n2 * lit 9.) + lit 256.) * n2) - lit 433.)
       / (ah * ra * lit 38880.)
      - (((((n2 * lit 3.) + lit 7.) * n2) - lit 16.) / (ah * lit 810.)))
  in
  let xc = where (xc > lit 0.) xc (lit 1e-30) in
  let ap1 = ah + lit 1. in
  (* The upper tail beyond [3a]: [x = y + (a - 1) log x - log1p (-(a - 1)/(x +
     1))] twice from [xc], or, where [y] is large, the asymptotic form. *)
  let beyond = q_tail && xc >= ah * lit 3. in
  let yh = clamp beyond y 10. and xb = clamp beyond xc 10. in
  let ab = clamp beyond ah 2. in
  let am1 = ab - lit 1. in
  let iterate x = yh + (am1 * log x) - log1p (-(am1 / (x + lit 1.))) in
  let far =
    yh >= lit 0.
    && yh >= where (ab * am1 > lit 2.) (ab * am1) (lit 2.) * lit ln10
  in
  let g_beyond =
    where far
      (log (gaminv_asymptotic (clamp far ab 2.) (clamp far yh 100.)))
      (log (iterate (iterate (clamp (not far) xb 10.))))
  in
  (* The lower tail below [0.7 (a + 1)]: [w = log p + log Γ(a + 1)], four
     fixed-point steps below [0.15 (a + 1)] and, where they end above [0.01 (a +
     1)] or [xc] is above [0.15 (a + 1)], one step on P's series. *)
  let low = (not q_tail) && xc <= ap1 * lit 0.7 in
  let w = lp + lg1 in
  let a_w = clamp low ah 2. and w = clamp low w (-1.) in
  let ap1 = a_w + lit 1. and ap2 = a_w + lit 2. and ap3 = a_w + lit 3. in
  let fixed x = (w + (x - log1p (x / ap1 * ((x / ap2) + lit 1.)))) / a_w in
  let x1 = exp (w / a_w) in
  let x2 = exp (fixed x1) in
  let x3 = exp (fixed x2) in
  let y4 =
    (w + (x3 - log1p (x3 / ap1 * ((x3 / ap2 * ((x3 / ap3) + lit 1.)) + lit 1.))))
    / a_w
  in
  let x4 = exp y4 in
  let tiny_x = xc <= ap1 * lit 0.15 in
  let done_ = tiny_x && x4 <= ap1 * lit 0.01 in
  let xs = where tiny_x x4 (clamp low xc 1.) in
  let xs = where (xs <= ap1 * lit 0.7) xs (ap1 * lit 0.7) in
  let term = ref (lit 1.) and sum = ref (lit 1.) in
  for k = 1 to T.igamma_guess_terms do
    term := !term * (xs / (a_w + lit (float_of_int k)));
    sum := !sum + !term
  done;
  let tw = w - log !sum in
  let x5 = exp ((xs + tw) / a_w) in
  let d = a_w - x5 in
  let step = ((a_w * log x5) - x5 - tw) / where (abs d > lit 1e-3) d (lit 1.) in
  let g_series = log x5 + log1p (-where (abs step < lit 0.5) step (lit 0.)) in
  let g_low = where done_ y4 g_series in
  let from_one = where beyond g_beyond (where low g_low (log xc)) in
  where small below_one from_one

(* Quantiles' last step

   The gamma's and the beta's quantiles take Halley steps in a variable [t],
   [log x] or the logit of [x], on [F = log T - l], [T] the smaller tail and
   [l] its target's logarithm, then one step more from the iterate held
   constant, so that a derivative runs through that step alone, one
   incomplete function. That step meets the root to fifth order in Newton's
   step [d], with the coefficients [c_k = F^(k) / (k! F')] measured in [F]'s
   curvature [c2 = F'' / 2F']: where [c_k] is [O(c2^(k-1))] its error is
   [O(d (c2 d)^4)], and its derivatives are the quantile's to [O((c2 d)^4)]
   relative for the first and [O((c2 d)^3)] for the second. The Halley
   counts are the least after which, on the generator's grid, the step puts
   [x] within [u/8] and its first two derivatives in [l] within the bounds
   [Special_tables] states. *)

(* [x] through its bits, which no derivative passes. *)
let constant (type w) (x : (float, w) E.t) : (float, w) E.t =
  let dt = dtype x in
  if Stdlib.(D.bits dt = 64) then bitcast dt (bitcast D.Int64 x)
  else bitcast dt (bitcast D.Int32 x)

let zero_of x = x - constant x

(* The root [h] of [F (t + h)] to fifth order, from [F]'s Taylor series at [t]
   inverted in Newton's step [d = -F / F']: [h = d - c2 d^2 + (2 c2^2 - c3) d^3
   + (5 c2 (c3 - c2^2) - c4) d^4], [c_k = F^(k) / (k! F')]. [F]'s slope is [s =
   ± e^(g - log T)], [g] the logarithm of the tail's derivative in [t], so [u =
   (log |s|)' = g' - s]; [lam], [l1] and [l2] are [g'], [g''] and [g''']: [F'' =
   s u], [F''' = s (u^2 + u')] and [F'''' = s (u^3 + 3 u u' + u'')], [u' = l1 -
   s u]. The step is Newton's where the series is far from converging, [c2 d]
   past 1/2, and where [t]'s ulp is so coarse that [u] is rounding: [s] past
   [ε^(-3/4)] or [d] past 1/2. *)
let fifth_order f s lam l1 l2 =
  let lit = lit f in
  let d = -(f / s) in
  let u = lam - s in
  let uu = u * u in
  let u1 = l1 - (s * u) in
  let u2 = l2 - (s * (uu + u1)) in
  let c2 = u * lit 0.5 in
  let c3 = (uu + u1) * lit (1. /. 6.) in
  let c4 = ((u * (uu + (u1 * lit 3.))) + u2) * lit (1. /. 24.) in
  let k3 = (c2 * c2 * lit 2.) - c3 in
  let k4 = (c2 * (c3 - (c2 * c2)) * lit 5.) - c4 in
  let bent =
    abs s < lit (Float.pow (epsilon s) (-0.75))
    && abs d < lit 0.5
    && abs (c2 * d) < lit 0.5
  in
  let e = where bent d (lit 0.) in
  where bent (e + (e * (e * ((e * (k3 + (e * k4))) - c2)))) d

(* The step [h] as a Taylor series of the value at [t + h] takes it. A step
   reaches 1/2 only where an ulp of [t] does, so far out that the value is an
   end of its range, which no step moves. *)
let taylor_step h = where (abs h >= lit h 0.5) (lit h 0.) h

(* [-|z|], whose slope at 0, where [abs]'s is 0, is one of its two sides'. *)
let below_zero z = where (z < lit z 0.) z (-z)

(* [log (1 + e^z)], no term of which overflows. *)
let softplus z = where (z < lit z 0.) (lit z 0.) z + log1p (exp (below_zero z))

(* A probability's halves: the logarithms of its smaller tail and of the other,
   and whether the smaller is the upper one. [halves_of_p] takes them from the
   lower tail [p] and [halves_of_odds] from the log odds [h]. *)
let halves_of_p p =
  let lit = lit p in
  let q_tail = p > lit 0.5 in
  let m = where q_tail (lit 1. - p) p in
  (log m, log1p (-m), q_tail)

let halves_of_odds h =
  let m = below_zero h in
  (-softplus (-m), -softplus m, h >= lit h 0.)

(* The gamma's quantile at the halves of a probability inside (0, 1), for finite
   [a > 0]: GAMINV's guess, then Halley steps in [y = log x] on the logarithm of
   the smaller tail, which stays finite where [x] underflows and is concave in
   [y], and the last step [h]. The quantile is [exp (y + h)], [y] constant. Each
   step's slope [d log T / dy = ± x pdf(x) / T] is the one [igamma_core]
   computes. *)
let igamma_inverse a (l, lc, q_tail) =
  let lit = lit a in
  let t = tables a in
  let lq = where q_tail l lc and lp = where q_tail lc l in
  let y = gaminv_guess t a l q_tail lp lq in
  let sign = where q_tail (lit (-1.)) (lit 1.) in
  let y_hi = lit (log_max_float_of a) in
  let y_lo = lit (-.max_float_of a) / where (a < lit 1.) (lit 1.) a in
  (* [log T - l] at [y] for the shape [a], and its slope in [y]. *)
  let residual_of a y =
    let x = exp y in
    let lp, lq, log_slope = igamma_core a x y in
    (x, where q_tail lq lp - l, sign * exp (log_slope q_tail))
  in
  let halley y =
    let y = within y_lo y_hi y in
    let x, g, slope = residual_of a y in
    let d = g / slope in
    let den = lit 1. - (d * (a - x - slope) * lit 0.5) in
    let d = where (den > lit 0.5) (d / den) d in
    (* A step beyond 1 in [log x] leaves the guess's reach, which happens only
       where [x] near [a] is finer than [y]'s precision, past [a = 2^20]. *)
    y - where (abs d <= lit 1.) d (where (d < lit 0.) (lit (-1.)) (lit 1.))
  in
  let y = ref y in
  for _ = 1 to t.igamma_halley_steps do
    y := halley !y
  done;
  (* The last step: [g = a y - x - log Γ(a + 1)] has the derivatives [a - x],
     [-x] and [-x] in [y]. *)
  let y = constant !y in
  let x, f, slope = residual_of a y in
  (y, fifth_order f slope (a - x) (-x) (-x))

(* The quantile with the domain's edges: 0 at the probability that is 0 at [x =
   0], [inf] at the other end and where [a = inf]; at [a = 0], where all the
   mass is at 0, the limit: 0 but at that other end. NaN outside [a >= 0] and
   [p] in [0, 1]. *)
let gammaincinv_at a p upper =
  let lit = lit a in
  let nan = isnan a || isnan p || a < lit 0. || p < lit 0. || p > lit 1. in
  let low = where upper (p = lit 1.) (p = lit 0.) in
  let high = where upper (p = lit 0.) (p = lit 1.) in
  let inf = high || (a = lit Float.infinity && not low) in
  let zero = low || (a = lit 0. && not high) in
  let regular = not (nan || zero || inf) in
  let a = clamp regular a 1. and p = clamp regular p 0.5 in
  let l, lc, q_tail = halves_of_p p in
  let y, h = igamma_inverse a (l, lc, upper lxor q_tail) in
  (* [e^h] by its series through [h^4]. *)
  let h = taylor_step h in
  let r = exp y * horner [| 1. /. 24.; 1. /. 6.; 0.5; 1.; 1. |] h in
  where regular r
    (where nan (lit Float.nan) (where zero (lit 0.) (lit Float.infinity)))

(* [r] where [regular], elsewhere an end of a scale of logarithms: [inf] where
   [high], [-inf] where not, and NaN where [nan]. *)
let or_end r ~regular ~nan ~high =
  let inf = lit r Float.infinity in
  where regular r (where nan (lit r Float.nan) (where high inf (-inf)))

(* The gamma's log odds [log (P / Q)] at [x]: [-inf] at [x = 0] and where [a =
   inf], [inf] at [x = inf] and where [a = 0], NaN where both hold. *)
let logit_gammainc a x =
  let lit = lit x in
  let inf = lit Float.infinity in
  let low = x = lit 0. || a = inf and high = x = inf || a = lit 0. in
  let nan = (not (a >= lit 0. && x >= lit 0.)) || (low && high) in
  let regular = not (nan || low || high) in
  let x = clamp regular x 1. in
  let lp, lq, _ = igamma_core (clamp regular a 1.) x (log x) in
  or_end (lp - lq) ~regular ~nan ~high

(* The logarithm of the quantile at the log odds [h], with [gammaincinv]'s
   edges. Past [1/ε²] the log odds are [x] to the precision promised, and their
   square could overflow. *)
let logit_gammaincinv a h =
  let lit = lit a in
  let inf = lit Float.infinity in
  let nan = isnan h || not (a >= lit 0.) in
  let high = h = inf || (a = inf && h > -inf) in
  let regular = a > lit 0. && a < inf && abs h < inf in
  let eps = epsilon h in
  let far = regular && h > lit (1. /. (eps *. eps)) in
  let halves = halves_of_odds (clamp (regular && not far) h 0.) in
  let y, step = igamma_inverse (clamp regular a 1.) halves in
  let r = where far (log (clamp far h 1.)) (y + step) in
  or_end r ~regular ~nan ~high

(* Incomplete beta function

   TOMS 708 (DiDonato and Morris, ACM TOMS 18, 1992), in logarithms, but for
   APSER, whose region BPSER serves. After the swap [(a, b, x) -> (b, a, 1 - x)]
   each region computes one tail directly, as a logarithm [l], and the other is
   [log (1 - e^l)]. Per element one region applies, so the costly part every
   method shares, the logarithm of [x^a y^b / (a B(a, b))] for the arguments the
   region's method needs, runs once on arguments selected per element; each
   method's series runs on every element over its inputs clamped into its
   region. [x] is the only exact input: [log x], [log (1 - x)] and [a - (a + b)
   x] come from it to the dtype's precision. *)

(* [(e - log1p e) / e^2] for [|e| <= rlog1_series], from [log1p e = 2 atanh r],
   [r = e / (e + 2)]: [1/(e + 2) - 2 r S(r^2) / (e + 2)^2], [S] that of
   [atanh_series]; no term cancels another. *)
let rlog1_ratio e =
  let lit = lit e in
  let d = recip (e + lit 2.) in
  let r = e * d in
  d - (r * d * d * lit 2. * atanh_series (tables e).rlog1_terms (r * r))

(* [a - (a + b) x] to the dtype's precision: [a + b] and its product with [x]
   are held in two parts, so that the difference keeps its precision near the
   mean [a / (a + b)], where the incomplete beta function is most sensitive to
   it. *)
let lambda_of a b x =
  let s = a + b in
  let bv = s - a in
  let s_lo = a - (s - bv) + (b - bv) in
  let p = s * x in
  let p_lo = fma s x (-p) + (s_lo * x) in
  a - p - p_lo

let bcorr p q = stirling p + stirling_difference q p

(* The front [log (x^a y^b / (a B(a, b)))]. Below [beta_large] in either
   argument, with [p <= q] the arguments and [v] the variable of [p]: [q log w +
   p (log (v Q) - 1) + tail - lgamma p], [w] the variable of [q], so that
   neither [p log v] nor [lgamma (p + q) - lgamma q] cancels the other where [v
   Q] is near 1; [lgamma p] is [lgamma (1 + f) + log prod_k (f + k)] for [p = f
   + m], [f] in (0, 1], and [lgamma (1 + f)] from [lgamma1p_ratio], so that
   [lgamma p + log a] holds no [log a] to cancel where [p] is [a]. From
   [beta_large], [-(a u + b w)] for [u = e - log1p e], [e = -lam / a], and [w]
   likewise in [lam / b], with the corrections' difference: [x] and [y] enter
   through [lam = a - (a + b) x] alone near the mean.

   With it [log (x^a / (a B(a, b)))], BPSER's front, which below [beta_large]
   leaves [q log w] out where [p] is [a]: there the rest is O(a), and adding [b
   log y] to it to take it away would round away its digits. *)
let front a b x y lx ly lam =
  let lit = lit x in
  let large = a >= lit T.beta_large && b >= lit T.beta_large in
  let small = not large in
  let a_s = clamp small a 1. and b_s = clamp small b 1. in
  let a_le = a_s <= b_s in
  let p = where a_le a_s b_s and q = where a_le b_s a_s in
  let v = where a_le x y and lv = where a_le lx ly in
  let lw = where a_le ly lx in
  let s = shift p q in
  let vq = v * s.big_q in
  (* A subnormal [v] has lost digits that [lv] keeps, and just above one the
     slope [p / v], [p] below [beta_large], overflows. *)
  let least = lit (min_normal v *. T.beta_large) in
  let normal = v >= least && vq >= least in
  let log_vq = where normal (log (clamp normal vq 1.)) (lv + s.log_q) in
  (* [p = f + m]: [m = ceil p - 1] shifts, [f] in (0, 1]. *)
  let m = ceil p - lit 1. in
  let f = p - m in
  let last = Stdlib.(int_of_float T.beta_large - 2) in
  let prod = product_below m 1 last (fun k -> f + lit k) in
  let unshifted = m = lit 0. in
  (* [-lgamma p - log a]: [-lgamma (1 + f) - log prod], less [log a], plus [log
     p] where [m = 0], those two cancelling where [p] is [a]. *)
  let log_a = log a_s in
  let rest =
    where (unshifted && a_le) (lit 0.) (where unshifted (log p) (lit 0.) - log_a)
  in
  let core =
    (p * (log_vq - lit 1.)) + s.tail + (rest - (f * lgamma1p_ratio f) - log prod)
  in
  let a_l = clamp large a 10. and b_l = clamp large b 10. in
  let lam_l = clamp large lam 0. in
  let part n e l other =
    let near = abs e <= lit T.rlog1_series in
    let en = clamp near e 0. in
    where near (en * en * rlog1_ratio en) (e - (l + log1p (other / n)))
  in
  let u = part a_l (-lam_l / a_l) lx b_l in
  let w = part b_l (lam_l / b_l) ly a_l in
  let al_le = a_l <= b_l in
  let p_l = where al_le a_l b_l and q_l = where al_le b_l a_l in
  let phi_large =
    ((log p_l - log1p (p_l / q_l)) * lit 0.5)
    - ((a_l * u) + (b_l * w))
    - (log a_l + lit log_sqrt_2pi)
    - bcorr p_l q_l
  in
  let phi = where large phi_large ((q * lw) + core) in
  (phi, where (small && a_le) core (phi - (b * ly)))

(* BPSER's series [sum_n c_n / (a + n)], [c_n = prod_k (1 - b/k) x]: [I_x(a, b)
   = x^a / (a B(a, b)) (1 + a sum)] for [b <= 1] or [b x <= 0.7]. *)
let bpser_sum a b x =
  let lit = lit x in
  let t = tables x in
  let c = ref (lit 1.) and sum = ref (lit 0.) in
  for n = 1 to t.bpser_terms do
    let fn = float_of_int n in
    c := !c * (lit 0.5 - (b * lit (1. /. fn)) + lit 0.5) * x;
    sum := !sum + (!c / (a + lit fn))
  done;
  !sum

(* BUP's terms [x^(a+i) y^b / ((a + i) B(a + i, b))], [i < n] for a masked count
   [n <= beta_bup_most], each the one before it times [r_l = (a + b + l) x / (a
   + 1 + l)]: their sum relative to an anchor term, the first, or the last where
   every ratio is at least 1, so that no partial sum overflows; and the first
   term relative to the anchor, which may underflow to 0. [anchor_last] is
   whether the last is the anchor. *)
let bup_last_anchor a b x n =
  let lit = lit x in
  let two = n >= lit 2. in
  let l = clamp two (n - lit 2.) 0. in
  let last = (a + b + l) * x / (a + l + lit 1.) in
  two && last >= lit 1.

let bup_sum a b x n anchor_last =
  let lit = lit x in
  let g = ref (lit 1.) and total = ref (lit 1.) in
  for i = 1 to Stdlib.(T.beta_bup_most - 1) do
    let fi = float_of_int i in
    let active = n > lit fi in
    let l =
      clamp active (where anchor_last (n - lit (1. +. fi)) (lit (fi -. 1.))) 0.
    in
    let r = (a + b + l) * x / (a + l + lit 1.) in
    g := where active (!g * where anchor_last (recip r) r) !g;
    total := !total + where active !g (lit 0.)
  done;
  (!total, where anchor_last !g (lit 1.))

(* The second BUP's sum, [n] terms relative to the first, every ratio below
   1. *)
let bup_sum_down a b x n =
  let lit = lit x in
  let d = ref (lit 1.) and total = ref (lit 1.) in
  for i = 1 to Stdlib.(n - 1) do
    let l = float_of_int Stdlib.(i - 1) in
    d := !d * ((a + b + lit l) * x / (a + lit (l +. 1.)));
    total := !total + !d
  done;
  !total

(* BFRAC's continued fraction for [a, b > 1], [lam = a - (a + b) x >= 0]: [log
   (1 / (beta_0 + alpha_1 / (beta_1 + alpha_2 / ...)))], evaluated backward from
   its fixed depth; [I_x(a, b)] is it times [x^a y^b / B(a, b)]. With [s_k = a +
   2k - 1], DiDonato and Morris's terms are [alpha_k = (a + k - 1) (a + b + k -
   1) k (b - k) x^2 / s_k^2] and [beta_k = k + k (b - k) x / s_k + (a + k) (1 +
   lam + k (1 + y)) / (s_k + 2)], [beta_0 = (1 + lam) a / (a + 1)]. *)
let bfrac a b x y lam =
  let lit = lit x in
  let t = tables x in
  let c = lam + lit 1. and yp1 = y + lit 1. and apb = a + b in
  (* [(s_k, k (b - k) x)]. *)
  let term k = (a + lit ((2. *. k) -. 1.), (b - lit k) * x * lit k) in
  let beta k (s, w) =
    (w / s) + ((a + lit k) * (c + (yp1 * lit k)) / (s + lit 2.)) + lit k
  in
  let alpha k (s, w) =
    (a + lit (k -. 1.)) * (apb + lit (k -. 1.)) * (w * x) / (s * s)
  in
  let depth = t.bfrac_depth in
  let current = ref (term (float_of_int depth)) in
  let f = ref (beta (float_of_int depth) !current) in
  for n = depth downto 1 do
    let k = float_of_int n in
    let alpha_k = alpha k !current in
    let below =
      if Stdlib.(n = 1) then c * a / (a + lit 1.)
      else (
        current := term (k -. 1.);
        beta (k -. 1.) !current)
    in
    f := below + (alpha_k / !f)
  done;
  -log !f

(* BASYM: [log I_x(a, b)] for [a, b > beta_frac_a] near the mean by Temme's
   asymptotic expansion as DiDonato and Morris write it, [lam >= 0]. Its
   coefficients [d_i] are [sign (b - a)^i G_i(h) / (1 + h)^(i div 2)] for [h]
   the smaller argument over the larger, [G_i] from the tables. [f = lam^2 g]
   keeps [sqrt f] smooth where [lam] is 0. *)
let basym a b lam =
  let lit = lit a in
  let t = tables a in
  let a_le = a <= b in
  let p = where a_le a b and q = where a_le b a in
  let h = p / q in
  let r0 = recip (h + lit 1.) in
  let sign = where (b >= a) (lit 1.) (-lit 1.) in
  let w0 = sign * recip (sqrt (p * (h + lit 1.))) in
  let e1 = -lam / a and e2 = lam / b in
  let g = (rlog1_ratio e1 / a) + (rlog1_ratio e2 / b) in
  let f = lam * lam * g in
  let z0 = lam * sqrt g in
  let z2 = f + f in
  let c0 = 2. /. Float.sqrt Float.pi and c1 = 0.5 /. Float.sqrt 2. in
  let poly i = horner t.basym.(Stdlib.(i - 1)) h in
  let j0 = ref (erfcx_at z0 * lit (0.5 /. c0)) and j1 = ref (lit c1) in
  let sum = ref (!j0 + (poly 1 * lit c1 * w0)) in
  let znm1 = ref (z0 * lit (Float.sqrt 2.)) and zn = ref z2 in
  let rp = ref (lit 1.) and ww = ref w0 in
  let terms = Stdlib.(Array.length t.basym - 1) in
  let n = ref 2 in
  while Stdlib.(!n <= terms) do
    let fn = float_of_int !n in
    j0 := (!znm1 * lit c1) + (!j0 * lit (fn -. 1.));
    j1 := (!zn * lit c1) + (!j1 * lit fn);
    znm1 := z2 * !znm1;
    zn := z2 * !zn;
    rp := !rp * r0;
    ww := !ww * w0;
    let t0 = poly !n * !rp * (!ww * !j0) in
    ww := !ww * w0;
    let t1 = poly Stdlib.(!n + 1) * !rp * (!ww * !j1) in
    sum := !sum + (t0 + t1);
    n := Stdlib.(!n + 2)
  done;
  log !sum + lit log_two_over_sqrt_pi - f - bcorr p q

(* [Q(b, z) / (e^-z z^b / Gamma(b))] for [b <= 1], [z > 0], from the incomplete
   gamma's corner below [igamma_corner], [(e^c j - expm1 c) / (b e^(c - z))],
   and its continued fraction above. *)
let gamma_ratio b z =
  let t = tables z in
  let corner = z < lit b T.igamma_corner in
  let zc = clamp corner z 0.5 in
  let c, j = igamma_corner_parts t b zc (log zc) in
  let below = ((exp c * j) - expm1 c) / (b * exp (c - zc)) in
  let zf = clamp (not corner) z 2. in
  where corner below (recip (igamma_cf t b zf))

(* BGRAT's asymptotic expansion of [I_x(a0 + m, b)] for [a0 + m >= 15] and [b <=
   1], relative to [x^a0 y^b / B(a0, b)]: [U sum], [U = e^-z z^b Gamma(a + b) /
   (Gamma(b) Gamma(a) nu^b)] over that front is [(z / (nu y))^b x^(nu - a0)
   prod_k<m (a0 + b + k) / (a0 + k)], for [nu = a + (b - 1)/2], [z = -nu log x].
   Its coefficients [d_n(b)] come from the tables. *)
let bgrat a0 b x y lx m =
  let lit = lit x in
  let t = tables x in
  let a = a0 + m in
  let nu = a + ((b - lit 1.) * lit 0.5) in
  let z = -nu * lx in
  let last = Stdlib.(T.beta_bup_terms - 1) in
  let prod =
    product_below m 0 last (fun k -> (a0 + b + lit k) / (a0 + lit k))
  in
  let u = exp ((b * log (-lx / y)) + ((nu - a0) * lx)) * prod in
  let v = lit 0.25 / (nu * nu) and t2 = lx * lx * lit 0.25 in
  let j = ref (gamma_ratio b z) in
  let sum = ref !j and tt = ref (lit 1.) in
  Array.iteri
    (fun i d ->
      let bp2n = b + lit (2. *. float_of_int i) in
      j := ((bp2n * (bp2n + lit 1.) * !j) + ((bp2n + lit 1. + z) * !tt)) * v;
      tt := !tt * t2;
      sum := !sum + (horner d b * !j))
    t.bgrat;
  u * !sum

(* [log T.beta_power_bx], written out as above. [T.beta_power_x] is 0.9,
   whose logarithm is [log_0_9]. *)
let log_beta_power_bx = -0x1.6d3c324e13f50p-2

(* The variables of [log_betainc_point]: [x], [y = 1 - x], their logarithms [lx]
   and [ly], [s] the smaller of [x] and [y], whether [x >= 1/2], and whether [x
   = 1/2]. *)
type 'b beta_point = {
  x : (float, 'b) E.t;
  y : (float, 'b) E.t;
  lx : (float, 'b) E.t;
  ly : (float, 'b) E.t;
  s : (float, 'b) E.t;
  upper_half : (bool, D.bool_elt) E.t;
  half : (bool, D.bool_elt) E.t;
}

(* Everything comes from [s], the smaller of [x] and [1 - x], exact both ways,
   so that [(b, a, 1 - x)] computes what [(a, b, x)] does bit for bit where [x
   >= 1/2]: [y], the logarithms and [p - (p + q) v] for [v] either variable.
   At [x = 1/2] both variables are 1/2: their logarithms are [log x] and [log
   (1 - x)], the same bits with each its own derivative. *)
let beta_point x =
  let lit = lit x in
  let upper_half = x >= lit 0.5 in
  let y = lit 1. - x in
  let s = where upper_half y x in
  let half = x = lit 0.5 in
  let ls = log s and l1s = log1p (-s) in
  let lx = where half (log x) (where upper_half l1s ls) in
  let ly = where half (log y) (where upper_half ls l1s) in
  { x; y; lx; ly; s; upper_half; half }

(* [p - (p + q) v] at [pt], [v] its [x] where [v_is_x], else its [y]: at [x =
   1/2], [(p - q)/2 + (p + q) (1/2 - v)], whose last term is an exact 0. *)
let lam_at pt p q v_is_x =
  let lit = lit p in
  let off = where v_is_x (lit 0.5 - pt.x) (pt.x - lit 0.5) in
  where pt.half
    (((p - q) * lit 0.5) + ((p + q) * off))
    (where
       (v_is_x lxor pt.upper_half)
       (lambda_of p q pt.s)
       (-lambda_of q p pt.s))

(* The logarithm of the tail that is computed directly, of [I_x(a, b)] and [1 -
   I_x(a, b)], and whether it is the upper one, for finite [a, b > 0] at a point
   inside (0, 1), whose [x] or [y] may underflow where its logarithm does not.
   After the swap, which a tie makes where [tie], the regions name the method
   for [(a0, b0, x0)]; the direct tail is the swapped problem's lower one or its
   upper one. *)
let ibeta_core ~tie a b pt =
  let lit = lit a in
  let { x; y; lx; ly; _ } = pt in
  let t = tables x in
  let eps = t.beta_eps in
  let lam_at = lam_at pt in
  let lam = lam_at a b yes in
  let small = a <= lit 1. || b <= lit 1. in
  let swap =
    where small
      (x > lit 0.5 || (x = lit 0.5 && tie))
      (lam < lit 0. || (lam = lit 0. && tie))
  in
  let sel u v = where swap v u in
  let a0 = sel a b and b0 = sel b a and x0 = sel x y and y0 = sel y x in
  let lx0 = sel lx ly and ly0 = sel ly lx and lam0 = sel lam (-lam) in
  (* Either argument at most 1. *)
  let fp = small && b0 < lit eps && b0 < a0 * lit eps in
  (* Where [b0 x0] is below [eps], BPSER's series is 1 and no term of its front
     cancels another: in logarithms the front is relatively exact however near 0
     it is, and [log1mexp] keeps the complement. The other methods divide by
     [x0], which may have underflowed. *)
  let first = small && (not fp) && b0 * x0 <= lit eps in
  let rest = small && (not fp) && not first in
  let both = a0 <= lit 1. && b0 <= lit 1. in
  let far = x0 >= lit T.beta_x_far in
  let low = a0 >= lit T.beta_a_small || a0 >= b0 || a0 * lx0 <= lit log_0_9 in
  let near_pow =
    x0 < lit T.beta_x_near && a0 * log (x0 * b0) <= lit log_beta_power_bx
  in
  let bp_small =
    fp || first
    || (rest && both && low)
    || (rest && (not both) && (b0 <= lit 1. || ((not far) && near_pow)))
  in
  let past_bp = rest && not bp_small in
  let bpy = past_bp && far in
  let grat_small = past_bp && not far in
  let alone = grat_small && (not both) && b0 > lit T.beta_bgrat_b in
  let g20 = grat_small && not alone in
  (* Both above 1. *)
  let big = not small in
  let below40 = big && b0 < lit T.beta_b_small in
  let bp_big = below40 && b0 * x0 <= lit T.beta_bpser_bx in
  let bup = below40 && not bp_big in
  let bup_bp = bup && x0 <= lit T.beta_bup_x in
  let bup_g = bup && not bup_bp in
  let bup2_on = bup_g && a0 <= lit T.beta_bgrat_b in
  let beyond = big && not below40 in
  let frac_on =
    where (a0 <= b0)
      (a0 <= lit T.beta_frac_a || lam0 > a0 * lit T.beta_frac_lambda)
      (b0 <= lit T.beta_frac_a || lam0 > b0 * lit T.beta_frac_lambda)
  in
  let frac = beyond && frac_on and asym = beyond && not frac_on in
  let bp = bp_small || bp_big in
  let shifted_b = bup_bp || bup_g in
  (* [b0 = n + bb], [bb] in (0, 1]; the first BUP runs on [(b0, a0, y0)] for 20
     terms or on [(bb, a0, y0)] for [n]. *)
  let n_fl = floor b0 in
  let whole = n_fl = b0 in
  let n_b = where whole (n_fl - lit 1.) n_fl in
  let bb = b0 - n_b in
  let bup_on = g20 || shifted_b in
  let terms = float_of_int T.beta_bup_terms in
  let u_a = clamp bup_on (where g20 b0 bb) 1. in
  let u_b = clamp bup_on a0 1. and u_x = clamp bup_on y0 0.5 in
  let u_n = clamp bup_on (where g20 (lit terms) n_b) 1. in
  let last = bup_last_anchor u_a u_b u_x u_n in
  let direct_upper = bpy || g20 || alone in
  (* The front's arguments: [(a0, b0, x0)], [(b0, a0, y0)], or the first BUP's
     anchor term [(u_a + j, a0, y0)]. *)
  let on_y = direct_upper || shifted_b in
  let f_a =
    where shifted_b
      (u_a + where last (u_n - lit 1.) (lit 0.))
      (where on_y b0 a0)
  in
  let f_b = where on_y a0 b0 in
  let f_on = not asym in
  let f_a = clamp f_on f_a 2. and f_b = clamp f_on f_b 2. in
  let f_x = clamp f_on (where on_y y0 x0) 0.5 in
  let f_y = clamp f_on (where on_y x0 y0) 0.5 in
  let f_lx = clamp f_on (where on_y ly0 lx0) (-.ln2) in
  let f_ly = clamp f_on (where on_y lx0 ly0) (-.ln2) in
  (* [f_x] is [x] itself where it is [x0] unswapped or [y0] swapped. *)
  let f_lam = lam_at f_a f_b (not (on_y lxor swap)) in
  let fr, fr_x = front f_a f_b f_x f_y f_lx f_ly (clamp f_on f_lam 0.) in
  (* BPSER's series on [(a0, b0, x0)], [(b0, a0, y0)] or [(a0, bb, x0)]. *)
  let s_on = bp || bpy || bup_bp in
  let s_a = clamp s_on (where bpy b0 a0) 1. in
  let s_b = clamp s_on (where bpy a0 (where bup_bp bb b0)) 1. in
  let s_x = clamp s_on (where bpy y0 x0) 0.5 in
  let series = bpser_sum s_a s_b s_x in
  let l_bp = fr_x + log1p (s_a * series) in
  (* The first BUP's terms, relative to the front; [g0] is its first term
     relative to the front, in whose units the other parts add. *)
  let total, g0 = bup_sum u_a u_b u_x u_n last in
  let total = where alone (lit 0.) total in
  (* BPSER on [(a0, bb, x0)] in units of the first term [y0^bb x0^a0 / (bb B(bb,
     a0))]: [bb / (a0 y0^bb) (1 + a0 sum)]. *)
  let r_a = clamp bup_bp a0 2. and r_b = clamp bup_bp bb 0.5 in
  let bp_rel =
    exp (-(r_b * clamp bup_bp ly0 (-0.5)))
    * r_b / r_a
    * ((r_a * series) + lit 1.)
  in
  (* The second BUP, on [(a0, bb, x0)] for 20 terms: its first term is the first
     BUP's times [bb / a0]. *)
  let v_a = clamp bup2_on a0 2. and v_b = clamp bup2_on bb 0.5 in
  let bup2 =
    v_b / v_a * bup_sum_down v_a v_b (clamp bup2_on x0 0.5) T.beta_bup_terms
  in
  let bup2 = where bup2_on bup2 (lit 0.) in
  (* BGRAT on [(b0 (+ 20), a0, y0)] or [(a0 (+ 20), bb, x0)]: relative to [x^a
     y^b / B(a, b)] for its unshifted arguments, which is the first BUP term
     times [u_a]. *)
  let g_on = g20 || alone || bup_g in
  let g_a0 = clamp g_on (where bup_g a0 b0) 20. in
  let g_b = clamp g_on (where bup_g bb a0) 0.5 in
  let g_x = clamp g_on (where bup_g x0 y0) 0.9 in
  let g_y = clamp g_on (where bup_g y0 x0) 0.1 in
  let g_lx = clamp g_on (where bup_g lx0 ly0) log_0_9 in
  let g_m = where (g20 || bup2_on) (lit terms) (lit 0.) in
  let g_u = clamp g_on (where bup_g bb b0) 1. in
  let grat = g_u * bgrat g_a0 g_b g_x g_y g_lx g_m in
  let extra = where bup_bp bp_rel (where g_on (bup2 + grat) (lit 0.)) in
  let l_bup = fr + log (total + (g0 * extra)) in
  let l_frac = fr + log f_a + bfrac f_a f_b f_x f_y (clamp frac lam0 1.) in
  let l_asym =
    basym (clamp asym a0 200.) (clamp asym b0 200.) (clamp asym lam0 0.)
  in
  let l =
    where (bp || bpy) l_bp
      (where (g20 || alone || shifted_b) l_bup (where frac l_frac l_asym))
  in
  (l, direct_upper lxor swap)

(* [log I_x(a, b)], or [log (1 - I_x(a, b))] where [upper]. A tie swaps to put
   the larger argument second, as [(b, a, 1 - x)] does, and at [a = b] to
   compute the tail asked for directly, so that the two compute the same. *)
let log_betainc_point upper a b pt =
  let l, is_upper = ibeta_core ~tie:(where upper (a >= b) (a > b)) a b pt in
  where (is_upper lxor upper) (log1mexp l) l

(* The argument a vanishing tail is measured at: its ratio to the argument there
   is the tail's slope at 0, to within its square. *)
let beta_vanishing = 0x1p-61
let log_beta_vanishing = -61. *. ln2

(* A tail on the whole domain: [a, b >= 0], [x] in [0, 1], as its logarithm and
   its value. The lower tail is 1 at [x = 1], at [a = 0] and at [b = +inf], 0 at
   [x = 0], at [b = 0] and at [a = +inf], and NaN where a 1 meets a 0. At [a =
   0], with [b] finite and [x] inside, the upper tail is [a C] for [C] its ratio
   to [a] at [beta_vanishing], so that its slope in [a] is [C]; at [b = 0] the
   lower tail likewise. *)
let beta_tail upper a b x =
  let lit = lit x in
  let positive v = v > lit 0. in
  let finite v = isfinite v && positive v in
  let inf v = v = lit Float.infinity in
  let zero v = v = lit 0. in
  let inside = x > lit 0. && x < lit 1. in
  let interior = finite a && finite b && inside in
  let at_a0 = zero a && finite b && inside in
  let at_b0 = zero b && finite a && inside in
  let slope = at_a0 || at_b0 in
  let run = interior || slope in
  (* On those two edges the tail that vanishes, the upper at [a = 0]. *)
  let a_r = where at_a0 (lit beta_vanishing) a in
  let b_r = where at_b0 (lit beta_vanishing) b in
  let upper_r = where slope at_a0 upper in
  let r =
    log_betainc_point upper_r (clamp run a_r 1.) (clamp run b_r 1.)
      (beta_point (clamp run x 0.5))
  in
  let n = clamp slope (where at_a0 a b) 0.5 in
  let log_c = clamp slope (r - lit log_beta_vanishing) 0. in
  (* [+ 0] writes the tail at [n = -0] as [+0]. *)
  let vanishing = (n * exp log_c) + lit 0. in
  let wants = where at_a0 upper (not upper) in
  (* The vanishing tail's logarithm takes [n] only where it is wanted, so that
     no [1 / n] at [n = 0] meets a zero cotangent. *)
  let l_slope =
    where wants (log (clamp wants n 0.5) + log_c) (log1p (-vanishing))
  in
  let v_slope = where wants vanishing (lit 1. - vanishing) in
  (* At an end of [x] the tail that vanishes there is written so that its slope
     in [x] is its one-sided limit, [x^(a-1) (1-x)^(b-1) / B(a, b)]: at [x = 0]
     the lower tail is [b x] where [a = 1] and [0] elsewhere, its slope [b] or
     [0] (infinite below [a = 1], which no form here gives); at [x = 1] the
     upper tail is [a (1 - x)] where [b = 1]. In [a] and [b] the slopes are
     0. *)
  let ends = finite a && finite b && (zero x || x = lit 1.) in
  let a_e = clamp ends a 1. and b_e = clamp ends b 1. in
  let x_e = clamp ends x 0.5 in
  let at_x0 = zero x in
  let e =
    where at_x0
      (where (a_e = lit 1.) (b_e * x_e) (lit 0.))
      (where (b_e = lit 1.) (a_e * (lit 1. - x_e)) (lit 0.))
  in
  let e = e + lit 0. in
  let gone = where at_x0 (not upper) upper in
  let l_end = where gone (lit Float.neg_infinity) (log1p (-e) + lit 0.) in
  let v_end = where gone e (lit 1. - e) in
  let one = x = lit 1. || zero a || inf b in
  let nil = zero x || zero b || inf a in
  let is_one = one lxor upper in
  (* A tail of 1 for [x] inside is a limit, reached from below: its logarithm is
     [-0]. *)
  let log_one = where inside (lit (-0.)) (lit 0.) in
  let l_edge = where is_one log_one (lit Float.neg_infinity) in
  let v_edge = where is_one (lit 1.) (lit 0.) in
  let invalid =
    isnan a || isnan b || isnan x
    || a < lit 0.
    || b < lit 0.
    || x < lit 0.
    || x > lit 1.
    || (one && nil)
  in
  let nan = lit Float.nan in
  let l = where interior r (where slope l_slope (where ends l_end l_edge)) in
  let v =
    where interior (exp r) (where slope v_slope (where ends v_end v_edge))
  in
  (where invalid nan l, where invalid nan v)

(* Incomplete beta inverse

   The beta's quantile works in [z = log (x / (1 - x))], in which both tails'
   logarithms are concave, the logit of a beta draw having a log-concave
   density: Newton on either converges from any start, and from the side
   where the tail's tangent lies above it without passing the root. Each
   tail is linear far out: [log I] meets [a z - log (a B(a, b))] as [z]
   falls, and [log (1 - I)] meets [-b z - log (b B(a, b))] as [z] rises, and
   lies below that line everywhere, by concavity. So the root lies between
   the two lines' roots, [z_lo] for the lower tail at [log P] and [z_hi] for
   the upper at [log Q]. *)

(* The point of logit [z]: [x] and [1 - x] each from its own logarithm, which
   stays finite where the variable underflows. The logarithms are [-softplus
   (-z)] and [-softplus z], which share [log1p (e^-|z|)], computed once. *)
let logit_point z =
  let lit = lit z in
  let shared = log1p (exp (below_zero z)) in
  let lx = -(where (z < lit 0.) (-z) (lit 0.) + shared) in
  let ly = -(where (z < lit 0.) (lit 0.) z + shared) in
  let x = exp lx and y = exp ly in
  let upper_half = z >= lit 0. in
  { x; y; lx; ly; s = where upper_half y x; upper_half; half = z = lit 0. }

(* The lower tail's power form solved for [z] at [log P = lp]: [log I = a lx
   - la + log1p (a S(x))], [la = log (a B(a, b))] and [S(x) = sum_k (1 - b)_k
   x^k / (k! (a + k))], BPSER's series, which keeps its precision as [a]
   falls. Its [lx = (lp + la - log1p (a S)) / a] is solved by
   [beta_guess_terms] fixed-point steps from the line's root [z_lo], [S] to
   as many terms, and [z = lx - log (1 - e^lx)] kept within [z_lo, z_hi];
   with the first term it leaves, the error in [z], as its scale. *)
let power_guess a b lp la z_lo z_hi =
  let lit = lit a in
  let c = lp + la in
  let series x =
    let term = ref (lit 1.) and sum = ref (lit 0.) in
    for k = 1 to T.beta_guess_terms do
      let fk = float_of_int k in
      term := !term * ((lit fk - b) / lit fk * x);
      sum := !sum + (!term / (a + lit fk))
    done;
    let k = float_of_int Stdlib.(T.beta_guess_terms + 1) in
    let next = !term * ((lit k - b) / lit k * x) in
    (* The series is BPSER's, and its terms fall at least twofold, where
       [x] is at most 1/2 and [b x] at most [beta_guess_bx]. *)
    let valid =
      x <= lit 0.5 && b * x <= lit T.beta_guess_bx && a * !sum > lit (-0.5)
    in
    (!sum, where valid (abs (next / (a + lit k))) (lit Float.infinity))
  in
  let z_of lx =
    let lx = where (lx < lit 0.) lx (lit (-.epsilon lx)) in
    lx - log (-expm1 lx)
  in
  let z = ref z_lo in
  for _ = 1 to T.beta_guess_terms do
    let sum, _ = series (exp (-softplus (- !z))) in
    let next = z_of ((c - log1p (a * sum)) / a) in
    z := where (isnan next) !z (within z_lo z_hi next)
  done;
  (!z, snd (series (exp (-softplus (- !z)))))

(* Temme's asymptotic inversion in [r = a + b] (J. Comput. Appl. Math. 41
   (1992), section 3): [eta = eta0 + e1 / r + e2 / r^2 + e3 / r^3], [eta0 =
   -erfc^-1 (2 P) / sqrt (r / 2)] the normal quantile of [P] over [sqrt r] and
   each [e_k] a polynomial in [eta0] whose coefficients are polynomials in [s^2
   = x0] over powers of [s c = sqrt (x0 (1 - x0))], as Temme gives them on
   page 151; then [z] with [x0 log (x / x0) + (1 - x0) log ((1 - x) / (1 -
   x0)) = -eta^2 / 2] on the side of the mean [x0 = a / r] that [eta]'s sign
   gives. That equation's left side is concave in [z], with the slope [x0 -
   x], and Newton runs from its quadratic approximation about [z0 = logit
   x0]. *)
let temme_guess a b l q_tail =
  let lit = lit a in
  let m = exp l in
  let r = a + b in
  let x0 = a / r and y0 = b / r in
  let s2 = x0 and sc = sqrt (x0 * y0) in
  let n = ndtri_mass (where q_tail (lit 0.5 - m) (m - lit 0.5)) l in
  let eta0 = n / sqrt r in
  let rec power x n =
    if Stdlib.(n = 0) then lit 1. else x * power x Stdlib.(n - 1)
  in
  (* The term [c(s^2) / (d (s c)^n)] of [eta0^j]. *)
  let term (d, n, c) = horner c s2 / (power sc n * lit d) in
  let e =
    Array.map (fun row -> horner_t (Array.map term row) eta0) T.beta_temme
  in
  let e1 = e.(0) and e2 = e.(1) and e3 = e.(2) in
  let ir = recip r in
  let eta = eta0 + (ir * (e1 + (ir * (e2 + (ir * e3))))) in
  let z0 = log x0 - log y0 in
  let half_eta2 = eta * eta * lit 0.5 in
  (* With [d = z - z0] the equation's left side is [g = u t - log1p (u
     expm1 t)], at [u = x0], [t = d] or at [u = y0], [t = -d]. Near the mean
     [u] is the smaller of the two, whose terms round by [u t ε] where the
     slope is about [u v t], so that a step's rounding stays near [ε]: written
     as the two logarithms' sum, [g]'s rounding is that of [x0 log x0 + y0 log
     y0] whatever [eta], and where [eta] is near 0 a step divides it by a
     slope near 0. Far from the mean [t] is negative, so [expm1 t] stays
     finite. *)
  let d = ref (eta / sc) in
  for _ = 1 to T.beta_guess_newton do
    let far = abs !d >= lit 1. in
    let mirror = where far (!d > lit 0.) (y0 <= x0) in
    let u = where mirror y0 x0 and v = where mirror x0 y0 in
    let t = where mirror (- !d) !d in
    let em = expm1 t in
    let f = (u * t) - log1p (u * em) + half_eta2 in
    (* [dg / dt = -u v expm1 t / (1 + u expm1 t)], and [x0 - x] is [dg / dd]. At
       the mean, where the slope is 0, [eta] is 0 and so is [f]. *)
    let dt = -(u * v * em / ((u * em) + lit 1.)) in
    let slope = where mirror (-dt) dt in
    let flat = slope = lit 0. in
    let step = where flat (lit 0.) (f / where flat (lit 1.) slope) in
    let next = !d - step in
    (* A step to the other side of [z0], or past the floats, halves the distance
       to [z0] instead. *)
    let wrong = (not (isfinite next)) || next * eta < lit 0. in
    d := where wrong (!d * lit 0.5) next
  done;
  z0 + !d

(* The tail's logarithm below which Temme's form is no longer a guess: its
   series is in [eta], which grows with the tail's depth. *)
let temme_guess_to = -1000.

(* The logit of [x] where [I_x(a, b)] is near the gamma's [P(a, w)], [w = -nu
   log (1 - x)] and [nu = b + (a - 1)/2], as it is for [b] large beside [a]
   (Temme, section 4; BGRAT's leading term): GAMINV's guess for [log w], then
   [log x] and [log (1 - x) = -w / nu]. *)
let gamma_guess t a b l q_tail lp lq =
  let lit = lit a in
  let nu = b + ((a - lit 1.) * lit 0.5) in
  let lu = gaminv_guess t a l q_tail lp lq - log nu in
  let u = exp lu in
  let small = u < lit (Float.sqrt (epsilon u)) in
  let us = clamp (not small) u 1. in
  let lx = where small (lu - (u * lit 0.5)) (log (-expm1 (-us))) in
  lx + u

(* [log (a B(a, b))] for finite [a, b > 0], which is O(a) as [a] falls: where
   [a] is below 1 and at most [b], [log Γ(1 + a) - (log Γ(a + b) - log Γ(b))],
   each part from its own form relative to [a], so that nothing cancels to
   leave rounding divided by [a]; elsewhere [log a + log B(a, b)], whose terms
   cancel nowhere their difference is small beside [a]. [lbeta] is [log
   B(a, b)], which either order of the shapes computes to the same bits. *)
let log_scaled_beta a b lbeta =
  let lit = lit a in
  let small = a < lit 1. && a <= b in
  let a_s = clamp small a 0.5 and b_s = clamp small b 1. in
  let s = shift a_s b_s in
  let difference = (a_s * (s.log_q - lit 1.)) + s.tail in
  let near = (a_s * lgamma1p_ratio a_s) - difference in
  where small near (log a + lbeta)

(* A first [z] for finite [a, b > 0], from the logarithms [lp] and [lq] of [P]
   and [Q] at the root and [l], the smaller, within [z_lo, z_hi]: the lower
   tail's power form where the terms it leaves are below [beta_guess_gap], the
   upper's likewise; else the gamma's form where the larger shape exceeds the
   smaller [beta_guess_ratio] times, is at least [beta_guess_gamma_from] and the
   smaller is below [beta_guess_temme_from] or the tail beyond [temme_guess_to];
   else, where the smaller is below 1 and the larger below
   [beta_guess_gamma_from], the power form that leaves less; else Temme's. *)
let beta_guess t a b l q_tail lp lq =
  let lit = lit a in
  let lbeta = lbeta_at a b in
  let la = log_scaled_beta a b lbeta and lb = log_scaled_beta b a lbeta in
  (* A shape near the least float sends the bounds past the largest. *)
  let largest = lit (max_float_of a) in
  let finite = within (-largest) largest in
  (* Each bound moves out by the error of its terms, [log (a B)] within
     [lbeta]'s 512 ulps, so that the root stays inside. *)
  let out l s n = (((abs l + abs s) / n) + lit 1.) * lit (512. *. epsilon a) in
  let z_lo = ((lp + la) / a) - out lp la a in
  let z_hi = -((lq + lb) / b) + out lq lb b in
  let z_lo = finite z_lo and z_hi = finite z_hi in
  let z_p, gap_p = power_guess a b lp la z_lo z_hi in
  let z_q, gap_q = power_guess b a lq lb (-z_hi) (-z_lo) in
  let lo = where (a <= b) a b and hi = where (a <= b) b a in
  let gamma =
    (lo < lit T.beta_guess_temme_from || l < lit temme_guess_to)
    && hi >= lit T.beta_guess_gamma_from
    && hi > lo * lit T.beta_guess_ratio
  in
  let small = (not gamma) && hi < lit T.beta_guess_gamma_from && lo < lit 1. in
  let power = gap_p < lit T.beta_guess_gap || gap_q < lit T.beta_guess_gap in
  let gamma = (not power) && gamma in
  let temme = not (power || gamma || small) in
  (* Each form reads its arguments where it is taken, and a point of its
     domain elsewhere, so that its intermediates stay finite. The gamma's form
     takes the smaller shape first: where it is [b], it solves the problem
     mirrored, [(b, a)] at [-z] with the tails exchanged. *)
  let swap = gamma && a > b in
  let g_a = clamp gamma lo 1. and g_b = clamp gamma hi 10. in
  let z_g =
    gamma_guess t g_a g_b l (q_tail lxor swap) (where swap lq lp)
      (where swap lp lq)
  in
  let z_g = where swap (-z_g) z_g in
  let z_t = temme_guess (clamp temme a 2.) (clamp temme b 2.) l q_tail in
  let z_s = where (gap_p <= gap_q) z_p (-z_q) in
  let z =
    where
      (gap_p < lit T.beta_guess_gap)
      z_p
      (where
         (gap_q < lit T.beta_guess_gap)
         (-z_q)
         (where gamma z_g (where small z_s z_t)))
  in
  (within z_lo z_hi z, z_lo, z_hi)

(* The beta's quantile at the halves of a probability inside (0, 1), for finite
   [a, b > 0]: the guess, then Halley steps in [z] on the logarithm of the
   smaller tail, each kept within [z_lo, z_hi], and the last step [h]. The
   quantile's logit is [z + h], [z] constant. Each step's slope [d log T / dz =
   ± x y pdf(x) / T] is formed from [front]'s [log (x^a y^b / (a B(a, b)))],
   which keeps its precision where [a] and [b] are large. *)
let ibeta_inverse a b (l, lc, q_tail) =
  let lit = lit a in
  let t = tables a in
  let lq = where q_tail l lc and lp = where q_tail lc l in
  let z, z_lo, z_hi = beta_guess t a b l q_tail lp lq in
  let sign = where q_tail (lit (-1.)) (lit 1.) in
  (* [log T - l] at the point [pt] for the shapes [a] and [b], its slope in
     [z], and [lam = a - (a + b) x]. *)
  let residual_of a b pt =
    let lt_ = log_betainc_point q_tail a b pt in
    let lam = lam_at pt a b yes in
    let fr, _ = front a b pt.x pt.y pt.lx pt.ly lam in
    (lt_ - l, sign * exp (fr + log a - lt_), lam)
  in
  (* Halley's correction of the Newton step [d] where it changes the step by at
     most half: farther from the root it would shrink the step where the tail is
     flat. *)
  let halley_step d slope lam =
    let den = lit 1. - (d * (lam - slope) * lit 0.5) in
    where (den > lit 0.5 && den < lit 1.5) (d / den) d
  in
  (* A step stays within [z_lo, z_hi]; one that is NaN, where [x] or [1 - x]
     underflows at both bounds, keeps [z]. *)
  let halley z =
    let g, slope, lam = residual_of a b (logit_point z) in
    let next = z - halley_step (g / slope) slope lam in
    where (isnan next) z (within z_lo z_hi next)
  in
  let z = ref z in
  for _ = 1 to t.beta_halley_steps do
    z := halley !z
  done;
  (* The last step: [g = a log x + b log (1 - x) - log B(a, b)] has the
     derivatives [lam], [-(a + b) x y] and [-(a + b) x y (y - x)] in [z]. *)
  let z = constant !z in
  let pt = logit_point z in
  let f, slope, lam = residual_of a b pt in
  let l1 = -((a + b) * (pt.x * pt.y)) in
  (z, fifth_order f slope lam l1 (l1 * (pt.y - pt.x)))

(* The logistic function at [z + h] by its Taylor series at [z] through [h^4],
   [x + x y h (1 + h ((y - x) / 2 + h ((1 - 6 x y) / 6 + h (y - x) (1 - 12 x y)
   / 24)))], whose [y = 1 - x] keeps the digits that [x] near 1 rounds away: [z
   + h] would round [h] to [z]'s precision. *)
let logistic_step z h =
  let lit = lit z in
  let { x; y; _ } = logit_point z in
  let w = x * y and y_x = y - x and h = taylor_step h in
  let taylor =
    horner_t
      [|
        y_x * (lit 1. - (w * lit 12.)) * lit (1. /. 24.);
        (lit 1. - (w * lit 6.)) * lit (1. /. 6.);
        y_x * lit 0.5;
        lit 1.;
      |]
      h
  in
  let x = where (x < lit 0.5) x (lit 1. - y) in
  x + (x * y * h * taylor)

(* The quantile with the domain's edges: [0] at the probability that is [0]
   at [x = 0], [1] at the other end; inside, [0] where the lower tail is 1,
   at [a = 0] or [b = inf], and [1] where it is 0, at [b = 0] or [a = inf].
   NaN outside [a, b >= 0] and [p] in [0, 1], and where both hold. *)
let betaincinv_at a b p upper =
  let lit = lit a in
  let one = a = lit 0. || b = lit Float.infinity in
  let nil = b = lit 0. || a = lit Float.infinity in
  let nan =
    isnan a || isnan b || isnan p
    || a < lit 0.
    || b < lit 0.
    || p < lit 0.
    || p > lit 1.
    || (one && nil)
  in
  let low = where upper (p = lit 1.) (p = lit 0.) in
  let high = where upper (p = lit 0.) (p = lit 1.) in
  let zero = low || (one && not high) in
  let unit = high || nil in
  let regular = not (nan || zero || unit) in
  let a = clamp regular a 2. and b = clamp regular b 2. in
  let l, lc, q_tail = halves_of_p (clamp regular p 0.5) in
  let z, h = ibeta_inverse a b (l, lc, upper lxor q_tail) in
  where regular (logistic_step z h)
    (where nan (lit Float.nan) (where zero (lit 0.) (lit 1.)))

(* The beta's log odds [log (I / (1 - I))] at the point of logit [z]: [-inf] at
   [z = -inf] and where all the mass is at 1, at [b = 0] and [a = inf]; [inf] at
   [z = inf] and where it is at 0, at [a = 0] and [b = inf]; NaN where both
   hold. *)
let logit_betainc a b z =
  let lit = lit a in
  let inf = lit Float.infinity in
  let low = z = -inf || b = lit 0. || a = inf in
  let high = z = inf || a = lit 0. || b = inf in
  let nan = isnan z || (not (a >= lit 0. && b >= lit 0.)) || (low && high) in
  let regular = not (nan || low || high) in
  let a = clamp regular a 2. and b = clamp regular b 2. in
  let pt = logit_point (clamp regular z 0.) in
  let l, is_upper = ibeta_core ~tie:(a > b) a b pt in
  let h = l - log1mexp l in
  or_end (where is_upper (-h) h) ~regular ~nan ~high

(* The quantile's logit at the log odds [h], with [betaincinv]'s edges. *)
let logit_betaincinv a b h =
  let lit = lit a in
  let inf = lit Float.infinity in
  let one = a = lit 0. || b = inf and nil = b = lit 0. || a = inf in
  let nan = isnan h || (not (a >= lit 0. && b >= lit 0.)) || (one && nil) in
  let high = h = inf || (nil && h > -inf) in
  let regular = not (nan || one || nil || abs h = inf) in
  let a = clamp regular a 2. and b = clamp regular b 2. in
  let z, step = ibeta_inverse a b (halves_of_odds (clamp regular h 0.)) in
  or_end (z + step) ~regular ~nan ~high

(* The functions *)

let nan_through x r = where (isnan x) x r
let erfc x = nan_through x (erfc_at x)
let ndtr x = nan_through x (ndtr_at x)
let log_ndtr x = nan_through x (log_ndtr_at x)

let ndtri p =
  let lit = lit p in
  let r = ndtri_at p in
  let r = where (p = lit 0.) (lit Float.neg_infinity) r in
  let r = where (p = lit 1.) (lit Float.infinity) r in
  where (p < lit 0. || p > lit 1. || isnan p) (lit Float.nan) r

(* [log (ndtr x / ndtr (-x))], odd: near 0 [log ((1 + e) / (1 - e))] for [e =
   erf (|x| / sqrt 2)], which keeps the relative precision of [x], and the
   difference of the tails' logarithms beyond. *)
let logit_ndtr x =
  let lit = lit x in
  let positive, _, small, large = ndtr_halves x in
  let y = where positive x (-x) in
  let near = y < lit 1. in
  let e = erf (clamp near y 0.5 * lit (Float.sqrt 0.5)) in
  let h = where near (log1p (lit 2. * e / (lit 1. - e))) (large - small) in
  nan_through x (where positive h (-h))

(* [x] with [logit_ndtr x = h]: the smaller tail's mass is [1/2 + d] for [d =
   -tanh (|h| / 2) / 2], exact to its own precision near the median. *)
let logit_ndtri h =
  let lit = lit h in
  let finite = isfinite h in
  let v = clamp finite h 0. in
  let em = expm1 (below_zero v) in
  let d = em / (lit 2. * (lit 2. + em)) in
  let x = ndtri_mass d (-softplus (-below_zero v)) in
  where finite (where (v < lit 0.) x (-x)) h

let lgamma x = nan_through x (lgamma_at x)
let digamma x = nan_through x (digamma_at x)

let erfinv p =
  let lit = lit p in
  let edge = abs p = lit 1. in
  let inf = where (p < lit 0.) (lit Float.neg_infinity) (lit Float.infinity) in
  let r = where edge inf (erfinv_at p) in
  where (abs p > lit 1. || isnan p) (lit Float.nan) r

let i0e x = nan_through x (i0e_at x)
let i1e x = nan_through x (i1e_at x)
let lbeta a b = lbeta_at a b

(* Which tail a family computes, the same at every element. *)
let lower = const D.Bool false
let upper = yes
let log_gammainc a x = fst (gamma_tail lower a x)
let log_gammaincc a x = fst (gamma_tail upper a x)
let gammainc a x = snd (gamma_tail lower a x)
let gammaincc a x = snd (gamma_tail upper a x)
let gammaincinv a p = gammaincinv_at a p lower
let gammainccinv a q = gammaincinv_at a q upper
let log_betainc a b x = fst (beta_tail lower a b x)
let log_betaincc a b x = fst (beta_tail upper a b x)
let betainc a b x = snd (beta_tail lower a b x)
let betaincc a b x = snd (beta_tail upper a b x)
let betaincinv a b p = betaincinv_at a b p lower
let betainccinv a b q = betaincinv_at a b q upper
