(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
module D = Nx_array.Dtype
module Arith = Lower_arith
module Bits = Lower_bits

type monoid = Nx_kernel.monoid = Sum | Prod | Max | Min

let refuse m ~scan (D.Any dt) =
  match (m, dt) with
  | Prod, (D.Complex64 | D.Complex128) ->
      raise
        (Arith.Unlowered "Rune.Lower_reduce: a complex Prod is not lowered")
  | (Max | Min), D.Complex128 when scan ->
      raise
        (Arith.Unlowered
           "Rune.Lower_reduce: a complex128 Max or Min scan is not lowered")
  | _ -> ()

let extents u = List.init (Shape.ndim u) (Bits.extent u)

let dims s = List.map (fun e -> Ops.Int e) s
let int u n = Shape.const_like u (`Int (Bigint.of_int n))
let bit k = `Int (Bigint.shift_left Bigint.one k)

(* [any p us] is the elementwise or of [p] over the nodes [us]. *)
let any p us =
  List.fold_left
    (fun a u -> Ops.bitwise_or a (p u))
    (p (List.hd us))
    (List.tl us)

(* Integers fold on unsigned patterns of 32 or 64 bits: C, Metal and CUDA leave
   signed overflow undefined and promote narrower types to [int], where [65535 *
   65535] overflows. The pattern wraps as nx's integers do, and [store] keeps
   its low bits by the unsigned type of the integer's width. *)
let folded t = if Dtype.itemsize t < 4 then Dtype.Uint32 else Bits.unsigned t
let lift u = Ops.cast u (folded (Ops.dtype u))
let store t r = Ops.bitcast (Ops.cast r (Bits.unsigned t)) t

(* [back u axes m] is the result [m] of a reduction of [u] along [axes],
   expanded to [u]'s shape. *)
let back u axes m =
  let s = extents u in
  let kept = List.mapi (fun i e -> if List.mem i axes then 1 else e) s in
  Shape.expand (Shape.reshape m (dims kept)) (dims s)

(* [along u axes v] is the vector [v] laid over [u]'s [axes], C order,
   expanded to [u]'s shape. *)
let along u axes v =
  let s = extents u in
  let over = List.mapi (fun i e -> if List.mem i axes then e else 1) s in
  Shape.expand (Shape.reshape v (dims over)) (dims s)

(* [only u axis b] is [b] at [axis] of [u]'s axes, [None] elsewhere. *)
let only u axis b =
  List.init (Shape.ndim u) (fun i -> if i = axis then Some b else None)

(* [padded ~value axis before after u] is [u] with [before] and [after]
   elements of [value] added along [axis], or removed where negative. *)
let padded ?value axis before after u =
  Shape.pad ?value u (only u axis (Ops.Int before, Ops.Int after))

(* [positions ~dtype u axes n] is [n - p] at each element of [u], [p] its
   position in C order of the indices along [axes], [n] their count: [n] down to
   [1] laid over [axes]. *)
let positions ~dtype u axes n =
  along u axes (Shape.arange ~start:n ~step:(-1) ~dtype 0)

(* Sums and products

   [arith f op u] folds the node [u] by [op]: a reduction or a scan. A float sum
   is {!from_zero}. *)

(* [from_zero r] is the float sum [r] of a REDUCE or a running sum from [+0], as
   nx sums: tolk starts a loop's accumulator from [+0], but sums the terms alone
   where no loop is left, so a sum of [-0] terms would stay [-0]. Adding [+0]
   changes no other sum. *)
let from_zero r = Ops.add r (Shape.const_like r (`Float 0.))

let arith f op u =
  let t = Ops.dtype u in
  if not (Dtype.is_float t) then store t (f op (lift u))
  else
    let r = f op u in
    if Op.equal op Op.Add then from_zero r else r

(* Extremes

   A float's order key is the signed integer of its bits, a negative float's
   magnitude bits flipped: the greater float has the greater key and [-0] is
   just below [+0]. The key is its own inverse. A minimum is the maximum of the
   complemented keys, and that of booleans their product, which negates none.
   NaN terms take the greatest key, which no number takes and which reads back
   as a NaN, so an extreme with a NaN term is a NaN.

   A complex number orders by its real part, then its imaginary part. With
   float32 parts, each key biased to unsigned, [k xor min_int], packs the real
   key over the imaginary one in a uint64, whose Max is the extreme: NaN terms
   take the greatest, both of whose parts read back as NaNs. With float64
   parts, a REDUCE Max of the real keys, then of the imaginary keys of the
   terms whose real key is it, NaN terms aside: a scan cannot take that second
   Max, and refuses. *)

let order k =
  let flipped = Shape.const_like k (Dtype.max (Ops.dtype k) :> Dtype.const) in
  Ops.where (Ops.lt k (int k 0)) (Ops.bitwise_xor k flipped) k

let least k = Shape.const_like k (Dtype.min (Ops.dtype k) :> Dtype.const)
let most k = Shape.const_like k (Dtype.max (Ops.dtype k) :> Dtype.const)

let extreme f axes ~greatest ~nan xs =
  let flip k = if greatest then k else Ops.bitwise_not k in
  let key u = flip (order (Ops.bitcast u (Bits.signed (Ops.dtype u)))) in
  let value t k = Ops.bitcast (order (flip k)) t in
  match xs with
  | [ x ] when Dtype.is_bool (Ops.dtype x) ->
      [ f (if greatest then Op.Max else Op.Mul) x ]
  | [ x ] when not (Dtype.is_float (Ops.dtype x)) ->
      [ flip (f Op.Max (flip x)) ]
  | [ x ] ->
      let k = key x in
      [ value (Ops.dtype x) (f Op.Max (Ops.where nan (most k) k)) ]
  | [ re; im ] when Dtype.itemsize (Ops.dtype re) = 4 ->
      let biased k =
        Ops.cast (Ops.bitcast (Ops.bitwise_xor k (least k)) Uint32) Uint64
      in
      let kr = biased (key re) and ki = biased (key im) in
      let packed = Ops.bitwise_or (Ops.shl kr (int kr 32)) ki in
      let m = f Op.Max (Ops.where nan (most packed) packed) in
      let unbiased u =
        let k = Ops.bitcast (Ops.cast u Uint32) Int32 in
        Ops.bitwise_xor k (least k)
      in
      [
        value Float32 (unbiased (Ops.shr m (int m 32)));
        value Float32 (unbiased m);
      ]
  | [ re; im ] ->
      let kr = key re and ki = key im in
      let mr = f Op.Max (Ops.where nan (most kr) kr) in
      let top =
        Ops.bitwise_and (Ops.logical_not nan) (Ops.eq kr (back re axes mr))
      in
      let mi = f Op.Max (Ops.where top ki (least ki)) in
      [ value Float64 mr; value Float64 mi ]
  | _ -> invalid_arg "Lower_reduce: a value of another dtype"

(* [fold m f axes xs] folds the parts [xs] of a value of a carrier by [m] with
   [f] along [axes]. *)
let fold m f axes xs =
  match m with
  | Sum -> List.map (arith f Op.Add) xs
  | Prod -> List.map (arith f Op.Mul) xs
  | Max | Min -> extreme f axes ~greatest:(m = Max) ~nan:(any Bits.is_nan xs) xs

(* [carried ~src c x] is [x] in the carrier [c]; a boolean as its truth, so that
   its extremes are any and all. *)
let carried ~src (D.Any dt as c) x =
  if D.is D.Boolean dt then Ops.ne x (int x 0) else Arith.cast ~src c x

(* [result ~carrier dt ys] is the value in [dt] whose parts in the carrier are
   [ys], as {!carried} gives them. *)
let result ~carrier dt ys =
  let stored y = if Dtype.is_bool (Ops.dtype y) then Ops.cast y Uint8 else y in
  Arith.cast ~src:carrier dt (Arith.of_parts carrier (List.map stored ys))

let of_extreme : Nx_kernel.extreme -> monoid = function
  | Max -> Max
  | Min -> Min

(* The number of terms of [u] along [axes]. *)
let terms u axes = List.fold_left (fun n a -> n * Bits.extent u a) 1 axes

let num u v = Shape.const_like u (`Float v)
let finite u = Ops.lt (Bits.magnitude u) (num u Float.infinity)
let shift m = Ops.where (finite m) m (num m 0.)
let ( /: ) x y = Ops.alu x Op.Fdiv [ y ]
let exp = Lower_real.unary Exp
let log = Lower_real.unary Log

(* Logsumexp

   [c + log Σ exp (x - c)], [c] the maximum [m] where finite and [0] elsewhere,
   so that no term is shifted by an infinity. The sum is [0] for no term or
   terms all [-∞], [+∞] with a [+∞] term and a NaN with a NaN term, so the
   result is [-∞], [+∞] or a NaN there.

   For the bound in [lower_reduce.mli], an error of [E] ulps is a relative [(2E
   + 1) u]. [s] takes [(n - 1) u] from its sum, [(2E + 1) u] from [exp], and at
   most [(n - 1) u / e] from the rounding of the shifts [x - c], as [|x - c| exp
   (x - c) <= 1/e], so [1 + 1/e < 1.37]; its log, of a sum within [[1, n]], adds
   [(2L + 1) u ln n]. *)
let logsumexp f axes x =
  let c = shift (List.hd (fold Max f axes [ x ])) in
  let s = List.hd (fold Sum f axes [ exp (Ops.sub x (back x axes c)) ]) in
  Ops.add c (log s)

(* Moments

   The mean [Σ x / n], then the variance by the corrected two-pass algorithm
   (Chan, Golub and LeVeque, "Algorithms for computing the sample variance",
   1983): [(Σ d² - Σ d (Σ d / n)) / n], [d = x - mean]. [Σ (x - c)² - (Σ (x -
   c))² / n] is [Σ (x - μ)²] for any [c], so the mean's rounding reaches the
   variance at second order. [Σ d (Σ d / n)] is at most [Σ d²], so it overflows
   only where [Σ d²] does, which gives [+∞]. Where rounding makes the difference
   negative, the variance is [+0]. A NaN mean makes every [d] a NaN. Since the
   correction removes the mean's error to second order, the mean's bound [B]
   enters the variance's only through its products with [u]. *)
let moments f axes n x =
  let sum u = List.hd (fold Sum f axes [ u ]) in
  let s = sum x in
  let n = num s (Float.of_int n) in
  let mean = s /: n in
  let d = Ops.sub x (back x axes mean) in
  let s1 = sum d and s2 = sum (Ops.mul d d) in
  let q = Ops.sub s2 (Ops.mul s1 (s1 /: n)) /: n in
  let var =
    Ops.where
      (Ops.eq s2 (num s2 Float.infinity))
      s2
      (Ops.where (Ops.lt q (num q 0.)) (num q 0.) q)
  in
  (mean, var)

(* Arg

   A term matches the extreme where each of its parts has the extreme's bits,
   or where it has a NaN part and the extreme is a NaN. *)

let same x y =
  if Dtype.is_float (Ops.dtype x) then Ops.eq (Bits.bits x) (Bits.bits y)
  else Ops.eq x y

let all p us =
  List.fold_left
    (fun a u -> Ops.bitwise_and a (p u))
    (p (List.hd us))
    (List.tl us)

(* [position axes xs m] is the int64 position, in C order of the indices along
   [axes], of the first term of the parts [xs] matching the extreme [m]: [n - k]
   for the greatest key [k] of a match, keys [n] down to [1]. *)
let position axes xs m =
  let u = List.hd xs in
  let n = terms u axes in
  let m' = List.map (back u axes) m in
  let found = all (fun (x, y) -> same x y) (List.combine xs m') in
  let found =
    if not (Dtype.is_float (Ops.dtype u)) then found
    else
      Ops.bitwise_or found
        (Ops.bitwise_and (any Bits.is_nan xs) (any Bits.is_nan m'))
  in
  let key = positions ~dtype:Int64 u axes n in
  let k = Shape.rop (Ops.where found key (int key 0)) Op.Max axes in
  Ops.sub (int k n) k

(* [changes axis ys] is, at each position [j] along [axis] of the running
   extreme [ys], the position of its first term matching it: the running
   maximum of the positions where it changes its bits, as the extreme changes
   only at a term that matches no term before it. The extreme at [-1] is [0],
   whose change at [0] gives [0] anyway. *)
let changes axis ys =
  let u = List.hd ys in
  let n = Bits.extent u axis in
  let before y = padded axis 0 (-1) (padded axis 1 0 y) in
  let changed = any (fun y -> Ops.logical_not (same y (before y))) ys in
  let j = along u [ axis ] (Shape.arange ~dtype:Int64 n) in
  Shape.cumalu (Ops.where changed j (int j 0)) axis Op.Max

let reduce r axes ~src dt x =
  let c = Nx_kernel.carrier src in
  let f op u = Shape.rop u op axes in
  let xs = Arith.parts c (carried ~src c x) in
  let out = result ~carrier:c dt in
  match (r : Nx_kernel.reduction) with
  | Monoid m ->
      refuse m ~scan:false src;
      [ out (fold m f axes xs) ]
  | Logsumexp -> [ out [ logsumexp f axes (List.hd xs) ] ]
  | Moments ->
      let x = List.hd xs in
      let mean, var = moments f axes (terms x axes) x in
      [ out [ mean ]; out [ var ] ]
  | Arg e ->
      let m = fold (of_extreme e) f axes xs in
      [ out m; position axes xs m ]

(* Scans *)

(* [join axis k x] is [k] then [x] along [axis]. Shape.cat adds zero-padded
   pieces, which would turn a [-0] into [+0]: floats join as their bits. *)
let join axis k x =
  let cat k x = Shape.cat ~axis k [ x ] in
  match Ops.dtype x with
  | t when Dtype.is_float t ->
      let b = Bits.unsigned t in
      Ops.bitcast (cat (Ops.bitcast k b) (Ops.bitcast x b)) t
  | _ -> cat k x

(* [negative_zeros f x y] is the running float sum [y] of [x], [-0] where every
   term so far, the carry's included, is [-0], as a sum started from a [-0]
   carry gives. Cost: a running any. *)
let negative_zeros f x y =
  let t = Ops.dtype x in
  if not (Dtype.is_float t) then y
  else
    let bits = Ops.bitcast x (Bits.unsigned t) in
    let sign = Shape.const_like bits (bit ((8 * Dtype.itemsize t) - 1)) in
    let other = f Op.Max (Ops.ne bits sign) in
    Ops.where other y (Shape.const_like y (`Float (-0.)))

(* A carry is the term before each slice's first: the scan runs over it, then
   drops its result. *)
let running m axis ~carry c xs =
  let f op u = Shape.cumalu u axis op in
  match carry with
  | None -> fold m f [ axis ] xs
  | Some k ->
      let joined =
        List.map2 (join axis) (Arith.parts c (carried ~src:c c k)) xs
      in
      let ys = fold m f [ axis ] joined in
      let ys = if m = Sum then List.map2 (negative_zeros f) joined ys else ys in
      List.map (padded axis (-1) 0) ys

(* [network axis combine xs] is the inclusive scan along [axis] of the states
   whose components are the nodes [xs], by Brent and Kung's network, as
   {!Nx_kernel.section-scans} states it: neighbours [2j] and [2j + 1] combine
   into pairs, the pairs scan, result [0] is state [0], result [2j + 1] is the
   pairs' result [j], and result [2j], for [j > 0], the pairs' result [j - 1]
   combined with state [2j]. [combine a b] combines the states [a] then [b].
   Each level is contiguous, so that tolk realises it, as an inlined level
   would read up to [n] states per result: [2 log₂ n] kernels of [O(n)] work
   in all. *)
let rec network axis combine xs =
  let m = Bits.extent (List.hd xs) axis in
  if m <= 1 then xs
  else
    let half = m / 2 and rows = (m + 1) / 2 in
    (* The states [2j + k], [j < n]. *)
    let pick k n u =
      let u = padded axis 0 ((2 * n) - m) u in
      let u = Shape.unflatten u axis [ Ops.Int n; Ops.Int 2 ] in
      let u = padded (axis + 1) (-k) (k - 1) u in
      Shape.squeeze ~axis:(axis + 1) u
    in
    let p = combine (List.map (pick 0 half) xs) (List.map (pick 1 half) xs) in
    let q = network axis combine (List.map Ops.contiguous p) in
    let before = List.map (padded axis 1 (rows - half - 1)) q in
    let states = List.map (pick 0 rows) xs in
    (* Result [0] is state [0] itself: a Moments state of count [0] combined
       first would multiply an overflowing [δ²] by [0]. *)
    let u = List.hd states in
    let j = along u [ axis ] (Shape.arange ~dtype:Int32 rows) in
    let first = Ops.eq j (int j 0) in
    let evens = List.map2 (Ops.where first) states (combine before states) in
    let interleave e o =
      let o = padded axis 0 (rows - half) o in
      let y = Shape.stack ~axis:(axis + 1) [ e; o ] in
      let y = Shape.flatten ~start:axis ~stop:(axis + 1) y in
      Ops.contiguous (padded axis 0 (m - (2 * rows)) y)
    in
    List.map2 interleave evens q

(* A Logsumexp state is a maximum [m] and a sum [s] of [exp (x - c)], [c] being
   [m] where finite and [0] elsewhere; a term [x] is [(x, exp (x - c))].

   For the scan's bound in [lower_reduce.mli], a combination rescales each sum
   by an [exp], within [(2E + 1) u], or by [exp 0 = 1] exactly, multiplies,
   within [u], and adds, within [u]. Along a term's path, the rescales'
   arguments round within [u (X - x)], where [X] is the terms' maximum, which
   moves [s] by a relative [u ln N] at most. [c + log s] adds the [log]'s [(2L +
   1) u ln N] and its own rounding. *)
let lse_terms x = [ x; exp (Ops.sub x (shift x)) ]

let lse_combine a b =
  match (a, b) with
  | [ ma; sa ], [ mb; sb ] ->
      let m = Ops.maximum ma mb in
      let c = shift m in
      let e u = exp (Ops.sub u c) in
      [ m; Ops.add (Ops.mul sa (e ma)) (Ops.mul sb (e mb)) ]
  | _ -> invalid_arg "Lower_reduce: a state of another arity"

(* A Moments state is a mean [μ] of terms shifted by [c], a sum [S] of squared
   deviations and a count [n], combined by Chan, Golub and LeVeque's (1.5b), the
   mean weighted; [c] is the slice's first term where finite, else [0], and a
   term [x] is [(x - c, 0, 1)].

   For the scan's bound in [lower_reduce.mli], a combination's mean errs by its
   states' largest error and [3 u R] at most, its sum by a relative [7 u], and
   the means' errors reach the variance through each [δ²], [δ] the difference of
   the states' means. At each depth the Cauchy-Schwarz inequality bounds their
   weighted sum by [N √V / 2]. *)
let moments_combine a b =
  match (a, b) with
  | [ ma; sa; na ], [ mb; sb; nb ] ->
      let n = Ops.add na nb in
      let wa = na /: n and wb = nb /: n in
      let d = Ops.sub mb ma in
      let between = Ops.mul (Ops.mul d d) (Ops.mul na wb) in
      let s = Ops.add (Ops.add sa sb) between in
      [ Ops.add (Ops.mul wa ma) (Ops.mul wb mb); s; n ]
  | _ -> invalid_arg "Lower_reduce: a state of another arity"

let scan r axis ~carry ~src dt x =
  let c = Nx_kernel.carrier src in
  let xs = Arith.parts c (carried ~src c x) in
  let out = result ~carrier:c dt in
  let x = List.hd xs in
  match (r : Nx_kernel.reduction) with
  | Monoid m ->
      refuse m ~scan:true src;
      [ out (running m axis ~carry c xs) ]
  | Arg e ->
      (* The running extreme by its Max or Min scan, and each position as the
         last position up to it where the extreme changes. *)
      let m = of_extreme e in
      refuse m ~scan:true src;
      let ys = running m axis ~carry:None c xs in
      [ out ys; changes axis ys ]
  | Logsumexp ->
      let ms = network axis lse_combine (lse_terms x) in
      let m = List.hd ms and s = List.nth ms 1 in
      [ out [ Ops.add (shift m) (log s) ] ]
  | Moments ->
      let first = padded axis 0 (1 - Bits.extent x axis) x in
      let c = shift (Shape.expand first (dims (extents x))) in
      let terms = [ Ops.sub x c; num x 0.; num x 1. ] in
      let ms = network axis moments_combine terms in
      let mean = List.hd ms and s = List.nth ms 1 and n = List.nth ms 2 in
      let var = Ops.where (finite mean) (s /: n) (num s Float.nan) in
      [ out [ Ops.add c mean ]; out [ var ] ]

(* Contractions

   Each operand is laid over the axes [B, I, J, K]: its batch axes in pair
   order, [a]'s free axes, [b]'s, its contracted axes in pair order; [a] of
   extent [1] along [J] and [b] along [I], expanded. A REDUCE Add over [K] sums
   the products; tolk lays out the reduce of a product itself. A complex product
   is [(ar br - ai bi) + i (ar bi + ai br)].

   For the bound in [lower_reduce.mli]: before the sum, a product rounds once,
   or not at all where tolk fuses it into the addition that takes it or where a
   matrix unit multiplies narrow operands; a scale rounds its element or its
   partial sum once; and a complex part's product rounds once more in the
   difference or sum with its pair. In any association a sum of [K] terms passes
   each through at most [K - 1] inexact additions, since an addition is exact
   where one side holds no term, and off a matrix unit, by the blocks [β]
   counts, through at most [256 + ⌈K / 128⌉]: [β]'s [5/4] pays for a matrix
   unit's truncations. So off a matrix unit a term rounds at most [K + 1 + s]
   times for [K] up to 256 and [258 + ⌈K / 128⌉ + s] past it, within [β(K) + s]
   for every [K] of a sum in blocks; a single running sum's are rune.mli's
   single chain's. On a matrix unit of narrow operands a real product is exact
   and rounds only in the sum and its scale, within [β(K) + s] too; one of
   float32 operands, as Metal's, may round it once more. A complex accumulator
   never takes a matrix unit. *)

type scale = Exponent of Ops.t | Value of D.any * Ops.t
type operand = { dtype : D.any; node : Ops.t; scale : scale option }

let free r named =
  List.filter (fun i -> not (List.mem i named)) (List.init r Fun.id)

(* [laid u s order ~at ~ones target] is [u], of extents [s], with its axes in
   [order], [ones] axes of extent [1] inserted before axis [at], expanded to
   [target]. *)
let laid u s order ~at ~ones target =
  let s = List.map (List.nth s) order in
  let before = List.filteri (fun i _ -> i < at) s in
  let after = List.filteri (fun i _ -> i >= at) s in
  let s = before @ List.init ones (fun _ -> 1) @ after in
  Shape.expand (Shape.reshape (Shape.permute u order) (dims s)) (dims target)

(* [lay u at target] is [u] with its axis [k] at axis [at.(k)] of the extents
   [target], expanded along the others. *)
let lay u at target =
  let order =
    List.sort
      (fun i j -> Int.compare (List.nth at i) (List.nth at j))
      (List.init (List.length at) Fun.id)
  in
  let s = List.mapi (fun i e -> if List.mem i at then e else 1) target in
  Shape.expand (Shape.reshape (Shape.permute u order) (dims s)) (dims target)

(* A sub-byte accumulator's node holds a byte, which wraps to its width. *)
let wrap acc r =
  match acc with
  | D.Any D.Int4 -> Arith.cast ~src:(D.Any D.Int8) acc r
  | D.Any D.Uint4 -> Arith.cast ~src:(D.Any D.Uint8) acc r
  | _ -> r

let zero u =
  Shape.const_like u
    (if Dtype.is_float (Ops.dtype u) then `Float 0. else `Int Bigint.zero)

(* [products ~batch ~contracting a b] is the sums of the products of the parts
   [a] and [b], values of one accumulator, held as {!close} takes them: a
   float as it is, an integer lifted. With it, whether the contracted extent
   is [0]. *)
let products ~batch ~contracting a b =
  let sa = extents (List.hd a) and sb = extents (List.hd b) in
  let ba = List.map fst batch and bb = List.map snd batch in
  let ka = List.map fst contracting and kb = List.map snd contracting in
  let fa = free (List.length sa) (ba @ ka) in
  let fb = free (List.length sb) (bb @ kb) in
  let pick s = List.map (List.nth s) in
  let target = pick sa ba @ pick sa fa @ pick sb fb @ pick sa ka in
  let nb = List.length ba and nfa = List.length fa and nfb = List.length fb in
  let float = Dtype.is_float (Ops.dtype (List.hd a)) in
  let held u = if float then u else lift u in
  let lay s order ~at ~ones u = held (laid u s order ~at ~ones target) in
  let a = List.map (lay sa (ba @ fa @ ka) ~at:(nb + nfa) ~ones:nfb) a in
  let b = List.map (lay sb (bb @ fb @ kb) ~at:nb ~ones:nfa) b in
  let k = List.init (List.length ka) (fun i -> List.length target - 1 - i) in
  let sum u = Shape.rop u Op.Add k in
  let r =
    match (a, b) with
    | [ ar; ai ], [ br; bi ] ->
        [
          sum (Ops.sub (Ops.mul ar br) (Ops.mul ai bi));
          sum (Ops.add (Ops.mul ar bi) (Ops.mul ai br));
        ]
    | [ a ], [ b ] -> [ sum (Ops.mul a b) ]
    | _ -> invalid_arg "Lower_reduce.contract: operands of another dtype"
  in
  (r, List.exists (Int.equal 0) (pick sa ka))

(* [close ~acc ~out ~empty t init r] is the sums [r] of {!products}, of operands
   of node type [t], each {!from_zero} where a float, then [init] added, rounded
   once to [out]. Where [empty] the result is [init] itself: adding the empty
   sum's [+0] would turn an [init] of [-0] into [+0]. *)
let close ~acc ~out ~empty t init r =
  let float = Dtype.is_float t in
  let held u = if float then u else lift u in
  let r = if float then List.map from_zero r else r in
  let r =
    match init with
    | Some i ->
        let i = List.map held (Arith.parts acc (Arith.cast ~src:out acc i)) in
        if empty then i else List.map2 Ops.add r i
    | None -> r
  in
  let r = if float then r else List.map (store t) r in
  Arith.cast ~src:acc out (wrap acc (Arith.of_parts acc r))

(* [sum ~batch ~contracting ~acc ~out a b init] contracts the parts [a] and [b],
   values of [acc]. *)
let sum ~batch ~contracting ~acc ~out a b init =
  let r, empty = products ~batch ~contracting a b in
  close ~acc ~out ~empty (Ops.dtype (List.hd a)) init r

(* Scales

   A scale is read at each element of its block: the scale's axis of [k]
   repeated [n / k] times in place, for an operand's axis of [n]. A code [e]
   scales by [2^(e - 127)], NaN at [255]: the float of bits [(e + 896) << 52] in
   [float64], and of bits [e << 23] in [float32], but at [0], whose [2^-127] is
   the subnormal of bits [1 << 22]. Where the target keeps subnormals, the
   host's processors (rune.mli's faithful devices) or a GPU whose multiplies
   take them at full rate ({!Tolk.Renderer.t.full_rate_subnormals}), an element
   is multiplied by that subnormal. Elsewhere, where a multiply may flush it to
   zero, as on Apple's GPUs, the element is multiplied by [1/2] at [0], [1]
   above it, and then by [2^-126]: two normal factors, the first exact wherever
   the product is not below the least subnormal, so the same product, subnormal
   only where it is. *)

let blocks u s =
  let e = extents u in
  let ratio = List.map2 (fun n k -> if k = 0 then 1 else n / k) s e in
  let spread = List.concat (List.map2 (fun k r -> [ k; r ]) e ratio) in
  let u = Shape.reshape u (dims (List.concat_map (fun k -> [ k; 1 ]) e)) in
  Shape.reshape (Shape.expand u (dims spread)) (dims s)

(* Whether [r]'s float multiplies keep a subnormal operand. *)
let keeps_subnormals (r : Renderer.t) =
  r.full_rate_subnormals || String.equal r.target.device "CPU"

(* [scaled ~keeps t x code] is [x] times the scale of [code], in [t]; [keeps] is
   {!keeps_subnormals} of the target's renderer. *)
let scaled ~keeps (t : Dtype.t) x code =
  let e = Ops.cast code (Bits.unsigned t) in
  let k n = Shape.const_like e (`Int (Bigint.of_int n)) in
  let power bits =
    let p = Ops.bitcast bits t in
    Ops.where (Ops.eq e (k 255)) (Bits.nan p) p
  in
  let least = Ops.eq e (k 0) in
  match t with
  | Float32 when keeps () ->
      Ops.mul x (power (Ops.where least (k 0x400000) (Ops.shl e (k 23))))
  | Float32 ->
      let p = power (Ops.where least (k 0x800000) (Ops.shl e (k 23))) in
      let f v = Shape.const_like ~dtype:Float32 p (`Float v) in
      Ops.mul (Ops.mul x (Ops.where least (f 0.5) (f 1.))) p
  | _ -> Ops.mul x (power (Ops.shl (Ops.add e (k 896)) (k 52)))

(* Whether every element of [dt] times a scale of [scale] in [acc] is a
   bfloat16: an e2m1 value, of two significant bits, times a power of two of
   float32's range is one, an overflow's infinity and a NaN included. *)
let bfloat16_values dt scale acc =
  match (dt, scale, acc) with
  | D.Any D.Float4_e2m1fn, Exponent _, D.Any D.Float32 -> true
  | _ -> false

(* bfloat16's fields: the sign at bit 15, the exponent at bit 7, the
   mantissa's top bit at bit 6. e2m1's sign is bit 3 of a code, its
   exponent and mantissa bits 2 to 0. *)
let bf16_sign = 15
and bf16_exponent = 7
and bf16_mantissa_top = 6
and e2m1_sign = 3

(* [2^-127], the bfloat16 subnormal of e8m0's byte 0, and bfloat16's quiet
   NaN, of byte 255. *)
let bf16_least_scale = 0x0040
and bf16_nan = 0x7FC0

(* A code's placed bits are the code times [2^-126]; this undoes it. *)
let e2m1_placed = Float.ldexp 1. 126

(* [e2m1_bfloat16 code scale] is the bfloat16 product of the e2m1 [code], a
   [Uint8] below 16, and the e8m0 [scale] byte, the value the float32 route
   rounds a float32 product to, by exact steps.

   A code [s e1 e0 m] goes to the bfloat16 of bits [s << 15 | e1 e0 m << 6], the
   fields of [c << 12 | c << 6], which don't overlap for a code below 16, so
   that one product makes both. With exponent field [e] and top mantissa bit
   [m], that is the code times [2^-126], the subnormal [m/2 · 2^-126] where [e]
   is [0]; one product by [2^126] makes it the code. The scale is the bfloat16
   of bits [s << 7], [2^-127] (bits [0x0040]) at [0] and NaN at [255], as
   {!scaled}'s float32 where the target keeps subnormals. A code, of two
   significant bits, times a power of two of bfloat16's range is exact, an
   overflow's infinity included: bfloat16 and float32 share the range. One
   product by [2^(s - 1)] would overflow past [s = 128]. Codes [±0.5] multiply
   the subnormal [2^-127], so a target takes this only where its multiplies keep
   subnormals at full rate ({!Tolk.Renderer.t.full_rate_subnormals}). *)
let e2m1_bfloat16 code scale =
  let k x n = Shape.const_like x (`Int (Bigint.of_int n)) in
  let bf16 x = Ops.bitcast (Ops.cast x Dtype.Uint16) Dtype.Bfloat16 in
  let c = Ops.cast code Dtype.Uint32 in
  let sign = 1 lsl e2m1_sign and to_sign = bf16_sign - e2m1_sign in
  let twice = Ops.mul c (k c ((1 lsl to_sign) lor (1 lsl bf16_mantissa_top))) in
  let fields = (sign lsl to_sign) lor ((sign - 1) lsl bf16_mantissa_top) in
  let bits = Ops.bitwise_and twice (k c fields) in
  let s = Ops.cast scale Dtype.Uint32 in
  let scale =
    Ops.where
      (Ops.eq s (k s 0))
      (k s bf16_least_scale)
      (Ops.where (Ops.eq s (k s 255)) (k s bf16_nan)
         (Ops.shl s (k s bf16_exponent)))
  in
  let v = bf16 bits in
  let up = Shape.const_like ~dtype:Dtype.Bfloat16 v (`Float e2m1_placed) in
  Ops.mul (Ops.mul v up) (bf16 scale)

(* [entered ~renderer acc ~other x] is [x]'s parts stored into [acc], each
   element times its block's scale read into [acc], the product rounded once.
   Where [other], the other operand's dtype, is bfloat16 and [x]'s products
   are all bfloat16s, a product enters as a float32 cast of its bfloat16, the
   same value: tolk's tensor cores multiply a product of two float32 casts of
   their input type, so the two operands then share the bf16 core. Against
   another dtype no core takes both, and the round trip would cost a cast per
   element for nothing. Where [renderer]'s multiplies keep subnormals at full
   rate, the bfloat16 of an e2m1 product is built in bfloat16
   ({!e2m1_bfloat16}); elsewhere it is rounded from its float32 where
   [renderer] has a core that takes bfloat16, or where [stored] (default
   [false]): a GPU's blocks of routed rows, whose slices' decoded values the
   schedule may store, which rounded take half the bytes. It enters
   unrounded otherwise, as in the host's decode step, where the rounding took
   a third of the routed MXFP4 product's time. *)
let entered ?(stored = false) ~renderer acc ~other { dtype; node; scale } =
  let x = Arith.cast ~src:dtype acc node in
  match (scale, acc) with
  | None, _ -> Arith.parts acc x
  | Some sc, D.Any (D.Float32 | D.Float64) -> (
      let ren () = Lazy.force renderer in
      let subnormals () = (ren ()).Renderer.full_rate_subnormals in
      let keeps () = keeps_subnormals (ren ()) in
      let t = Arith.dtype acc and s = extents x in
      let v =
        match sc with
        | Exponent c -> scaled ~keeps t x (blocks c s)
        | Value (d, v) -> Ops.mul x (blocks (Arith.cast ~src:d acc v) s)
      in
      let bf16 = D.Any D.Bfloat16 in
      let paired = match other with D.Any D.Bfloat16 -> true | _ -> false in
      let bf16_core () =
        stored
        ||
        List.exists
          (fun (tc : Tc.t) -> Dtype.equal tc.dtype_in Bfloat16)
          (ren ()).Renderer.tensor_cores
      in
      match sc with
      | _ when not (paired && bfloat16_values dtype sc acc) -> [ v ]
      | Exponent c when subnormals () ->
          [ Arith.cast ~src:bf16 acc (e2m1_bfloat16 node (blocks c s)) ]
      | _ when not (bf16_core ()) -> [ v ]
      | _ -> [ Arith.cast ~src:bf16 acc (Arith.cast ~src:acc bf16 v) ])
  | Some _, D.Any d ->
      raise
        (Arith.Unlowered
           (Printf.sprintf
              "Rune.Lower_reduce: a contraction scaled in %s is not lowered"
              (D.name d)))

(* Segments

   A segmented contraction's ids, [Bs; n] for the batch extents [Bs] and the
   segmented axis's [n], put index [r] in group [ids.{r}] where that lies in
   [\[0, g)]. *)

(* Whether each id lies in [\[0, g)]: an unsigned comparison, which puts the
   negative ids past [g]. *)
let in_range o g =
  Ops.lt (Ops.bitcast o Uint64)
    (Shape.const_like ~dtype:Uint64 o (`Int (Bigint.of_int g)))

(* [unless has ~acc ~out init r] is the result [r] where [has] holds, and
   elsewhere that of no products: [init] as [acc] holds it, rounded into
   [out], or [+0]. *)
let unless has ~acc ~out init r =
  let none =
    match init with
    | Some i -> Arith.cast ~src:acc out (Arith.cast ~src:out acc i)
    | None -> zero r
  in
  let keep r n = Ops.where has r n in
  Arith.of_parts out
    (List.map2 keep (Arith.parts out r) (Arith.parts out none))

(* [move u ~src ~dst] is [u] with its axis [src] moved to [dst]. *)
let move u ~src ~dst =
  let rest = List.filter (( <> ) src) (List.init (Shape.ndim u) Fun.id) in
  let before = List.filteri (fun i _ -> i < dst) rest in
  let after = List.filteri (fun i _ -> i >= dst) rest in
  Shape.permute u (before @ (src :: after))

(* [block_bound ~n ~g c] bounds the blocks of [c] indices that [g] groups of
   [n] indices cut into: a group of [1 + c m] indices takes [m + 1] blocks,
   and at most [min n g] groups hold an index, so the groups take at most
   [m + ⌊(n - m) / c⌋] for [m = min n g]. *)
let block_bound ~n ~g c =
  let m = min n g in
  m + ((n - m) / c)

(* Routing

   Blocks of [c] indices of one group, each group's indices in order from its
   first block, routed by counting: each index's rank in its group, the
   groups' counts and each group's first block, the blocks of the groups
   before it. Each index takes a {e slot} of the [S = B c] slots, [c] a
   block, its group's first block's first slot plus its rank. A slot's index
   is a gather, not a scatter, which tolk runs on one thread. The arrays a
   product reads are stored, so that its operands' indices read no reduce.

   Each form below is one kernel's comparisons in place of a scan's or a
   search's kernels, each a launch, while its comparisons are within
   {!budget}:
   - a group's first block, the sum of the blocks of the groups before it,
     [g²] terms a batch index, in place of a scan's stages;
   - an index's rank, the indices of its group before it, [n²] comparisons,
     and a slot's index, the one whose slot it is, [S n]. Past the budget,
     a one-hot of the ids' running sum along the indices gives the ranks and,
     at its last index, the counts, and each slot finds its index by a binary
     search of its group's running count for its rank, in [⌈log2 (n + 1)⌉]
     gathers.

   Both forms give the same integers. *)

type route = {
  blocks : int;  (** [B]. *)
  slot : Ops.t;  (** [Bs; n]: each index's slot, [S] for one in no group. *)
  row : Ops.t;  (** [Bs; S]: each slot's index, [n] for a slot of none. *)
  owner : Ops.t;  (** [Bs; B]: each block's group, [0] for a block of none. *)
  start : Ops.t;  (** [Bs; g]: each group's first block. *)
  spans : Ops.t;  (** [Bs; g]: each group's count of blocks, unstored. *)
  count : Ops.t;  (** [Bs; g]: each group's count of indices. *)
  used : Ops.t;  (** [Bs]: the blocks the groups take, unstored. *)
}

(* What a launch costs, in comparisons of int64 keys, fitted to the forms of a
   sort's first [k] on fudge. Each is inside a range where no shape timed took
   over 15% more than by the rule before: 2^8 to 2^11 on its 14-core host, and
   2^21 to 2^23 on its RTX 5000 Ada, whose 100 units share a kernel's
   comparisons. *)
let launch (r : Renderer.t) =
  if r.has_local then (1 lsl 16) * max 1 r.units else 1 lsl 10

(* Comparisons that pay for the launches they save. No sum's order follows
   them: both forms of each choice compute the same integers. *)
let budget (r : Renderer.t) = (1 lsl 16) * max 1 r.units

(* [within budget es] is whether the product of the extents [es] is at most
   [budget], by division, so that the product cannot overflow. *)
let within budget es =
  List.mem 0 es || List.fold_left (fun b e -> b / e) budget es >= 1

(* [per_block u bs blocks c] is [u], [Bs; B], at each slot's block,
   [Bs; S]: [u.{σ / c}]. *)
let per_block u bs blocks c =
  let nb = List.length bs in
  let wide = bs @ [ blocks; c ] in
  let x = lay u (List.init (nb + 1) Fun.id) wide in
  Shape.reshape x (dims (bs @ [ blocks * c ]))

(* [owned u e] is [u], [Bs; g], read at each group [e], [Bs; m]. *)
let owned u e = Bits.take u (Shape.ndim u - 1) e

(* [first_above cum ~n ~g e t] is, for each group [e] and [t] of [Bs; m], the
   least index [r < n] whose running count [cum.{r, e}] of [e]'s indices, [cum]
   of [Bs; n g], passes [t], or [n]: the index of group [e]'s rank [t], and [n]
   where it has no such rank. It is one of the [c] from [r], which end by [n]:
   [r + c <= n + 1]. Each step reads the last count of their first half, below
   [n], and keeps that half or the rest, as [c - half] candidates either way: of
   an odd [c], one more than the first half has. *)
let first_above cum ~n ~g e t =
  let axis = Shape.ndim cum - 1 in
  let rec go c r =
    if c = 1 then r
    else
      let half = c / 2 in
      let last = Ops.add r (int r (half - 1)) in
      let at = Ops.add (Ops.mul last (int last g)) e in
      let passed = Ops.le (Bits.take ~clamped:true cum axis at) t in
      go (c - half) (Ops.where passed (Ops.add r (int r half)) r)
  in
  go (n + 1) (int t 0)

let route ~budget o ~g ~c =
  let s = extents o in
  let nb = List.length s - 1 in
  let bs = List.filteri (fun i _ -> i < nb) s and n = List.nth s nb in
  let blocks = block_bound ~n ~g c in
  let last = blocks * c in
  let wide = bs @ [ n; g ] in
  let up = List.init (nb + 1) Fun.id in
  let lead = List.init nb Fun.id in
  let hot =
    Ops.eq (lay o up wide) (lay (Shape.arange ~dtype:Int64 g) [ nb + 1 ] wide)
  in
  let one = Ops.cast hot Int64 in
  let compared = within budget (bs @ [ last; n ]) in
  let cum = if compared then None else Some (Shape.cumalu one nb Op.Add) in
  let cum = Option.map Ops.contiguous cum in
  let rank =
    match cum with
    | None ->
        (* Over [Bs; n; n'], the indices [r'] before [r] of its id. *)
        let pairs = bs @ [ n; n ] in
        let id = lay o up pairs and id' = lay o (lead @ [ nb + 1 ]) pairs in
        let at a = lay (Shape.arange ~dtype:Int64 n) [ a ] pairs in
        let earlier =
          Ops.bitwise_and (Ops.lt (at (nb + 1)) (at nb)) (Ops.eq id' id)
        in
        Shape.rop (Ops.cast earlier Int64) Op.Add [ nb + 1 ]
    | Some cum ->
        let rank = Ops.sub cum (int cum 1) in
        Shape.rop (Ops.where hot rank (int rank 0)) Op.Add [ nb + 1 ]
  in
  (* The running count exists only past the budget, so over at least one
     index: its last row is the counts. *)
  let count =
    match cum with
    | Some cum ->
        let row = Some (Ops.Int (n - 1), Ops.Int n) in
        let cut = List.init (nb + 2) (fun i -> if i = nb then row else None) in
        Shape.reshape (Shape.shrink cum cut) (dims (bs @ [ g ]))
    | None -> Ops.contiguous (Shape.rop one Op.Add [ nb ])
  in
  let spans = Ops.add count (int count (c - 1)) in
  let spans = Ops.div ~rounding:`Trunc spans (int spans c) in
  let start =
    if within budget (bs @ [ g; g ]) then
      (* Over [Bs; g; g'], the spans of the groups [e'] before [e]. *)
      let pairs = bs @ [ g; g ] in
      let at a = lay (Shape.arange ~dtype:Int64 g) [ a ] pairs in
      let other = lay spans (lead @ [ nb + 1 ]) pairs in
      let before = Ops.lt (at (nb + 1)) (at nb) in
      Shape.rop (Ops.where before other (int other 0)) Op.Add [ nb + 1 ]
    else Ops.sub (Shape.cumalu spans nb Op.Add) spans
  in
  let start = Ops.contiguous start in
  (* An exclusive scan's last element plus its last term is the total. *)
  let used =
    if g = 0 then Shape.rop spans Op.Add [ nb ]
    else
      let final u =
        let at = Some (Ops.Int (g - 1), Ops.Int g) in
        let cut = List.init (nb + 1) (fun i -> if i = nb then at else None) in
        Shape.reshape (Shape.shrink u cut) (dims bs)
      in
      Ops.add (final start) (final spans)
  in
  let keep = lead @ [ nb + 1 ] in
  let first = lay start keep wide in
  let first = Shape.rop (Ops.where hot first (int first 0)) Op.Add [ nb + 1 ] in
  let slot = Ops.add (Ops.mul first (int first c)) rank in
  let slot = Ops.contiguous (Ops.where (in_range o g) slot (int slot last)) in
  (* Whether block [β] is group [e]'s, [Bs; g; B]. *)
  let target = bs @ [ g; blocks ] in
  let per u = lay u up target in
  let beta = lay (Shape.arange ~dtype:Int64 blocks) [ nb + 1 ] target in
  let from = per start in
  let mine =
    Ops.bitwise_and (Ops.le from beta) (Ops.lt beta (Ops.add from (per spans)))
  in
  let e = lay (Shape.arange ~dtype:Int64 g) [ nb ] target in
  let owner = Shape.rop (Ops.where mine e (int e 0)) Op.Add [ nb ] in
  let owner = Ops.contiguous owner in
  let row =
    match cum with
    | None ->
        (* Over [Bs; S; n], the greatest [n - r] of an index [r] at slot
           [σ], [0] where none is. *)
        let pairs = bs @ [ last; n ] in
        let at = lay slot (lead @ [ nb + 1 ]) pairs in
        let sigma = lay (Shape.arange ~dtype:Int64 last) [ nb ] pairs in
        let r = lay (Shape.arange ~dtype:Int64 n) [ nb + 1 ] pairs in
        let back = Ops.sub (int r n) r in
        let back = Ops.where (Ops.eq at sigma) back (int back 0) in
        let most = Shape.rop back Op.Max [ nb + 1 ] in
        Ops.sub (int most n) most
    | Some cum ->
        (* Each slot's group, its rank in it, and that rank's index. *)
        let e = per_block owner bs blocks c in
        let slots = bs @ [ last ] in
        let sigma = lay (Shape.arange ~dtype:Int64 last) [ nb ] slots in
        let t = Ops.sub sigma (Ops.mul (owned start e) (int sigma c)) in
        let cum = Shape.reshape cum (dims (bs @ [ n * g ])) in
        first_above cum ~n ~g e t
  in
  { blocks; slot; row = Ops.contiguous row; owner; start; spans; count; used }

(* [spread p xs sides axis] is the positions [p], [Bs; m], laid over the
   extents [xs] with [axis]'s replaced by [m]: [p]'s batch axes at [sides],
   its last at [axis], expanded along the others. *)
let spread p xs sides axis =
  let m = List.nth (extents p) (Shape.ndim p - 1) in
  let target = List.mapi (fun i e -> if i = axis then m else e) xs in
  lay p (sides @ [ axis ]) target

(* [picked x axis p] is the operand [x] read at the positions [p] along
   [axis], [p] laid over [x]'s shape ({!spread}): its parts and its scale,
   spread over its elements, each by {!Bits.take}. A position outside the
   axis reads zeros. *)
let picked ?clamped { dtype; node; scale } axis p =
  let parts = Arith.parts dtype node in
  let s = extents (List.hd parts) in
  let take u = Bits.take ?clamped u axis p in
  let node = Arith.of_parts dtype (List.map take parts) in
  let scale =
    Option.map
      (function
        | Exponent c -> Exponent (take (blocks c s))
        | Value (d, v) -> Value (d, take (blocks v s)))
      scale
  in
  { dtype; node; scale }

(* [splitted u axis parts] is the node [u] with its axis [axis] cut into
   axes of the extents [parts]. *)
let splitted u axis parts =
  let s = extents u in
  let cut x e = if x = axis then parts else [ e ] in
  Shape.reshape u (dims (List.concat (List.mapi cut s)))

(* [split x axis parts] is the operand [x] with its axis [axis] cut so, its
   scale, read at its own elements ({!picked}), alike. *)
let split { dtype; node; scale } axis parts =
  let cut u = splitted u axis parts in
  let scale =
    Option.map
      (function
        | Exponent c -> Exponent (cut c) | Value (d, v) -> Value (d, cut v))
      scale
  in
  { dtype; node = cut node; scale }

(* [gathered dt u axis p] is the value [u] of [dt] read at the positions [p]
   along [axis], each part by {!Bits.take}. *)
let gathered dt u axis p =
  Arith.of_parts dt (List.map (fun u -> Bits.take u axis p) (Arith.parts dt u))

(* Routed blocks

   A block of one group's rows reads the group's slice once: a group of [k]
   rows reads it [⌈k / c⌉] times in blocks of [c], and [n] rows over [g]
   groups give each [n / g] on average, the mean. A tensor core multiplies a
   block of rows at once from the fewest it takes along its [M]
   ({!Tolk.Heuristic.core_rows}, 48 on CUDA); without one, blocks stream,
   each reading its slice at the memory's rate. Measured on an RTX 5000
   Ada. *)

(* A core's block holds its fewest rows while they hold [core_held] times the
   mean, then {!Tolk.Stage.warp_tile}. A group that spills past its block
   doubles its reads, against 3-4% that a read in blocks of 48 saves over 64. A
   model's routing crowds rows into some groups: on gpt-oss-20b's own routing
   blocks of 48 lose to 64 from 2.4 to 2.5 times the mean, its experts'
   products 1.2-5.8% slower at 160 to 288 tokens, where routing drawn uniformly
   favours 48 there by 3.5%. 3 holds the crossover with a margin. *)
let core_held = 3

(* [block_rows ~core ~host ~n ~g] is the rows of a block of [n] rows over
   [g] groups, or [1] for each row reading its own slice, as rows share
   slices from one row a group on average. [core] is the fewest rows a core
   takes of the product, if one does, and [host] whether it renders for the
   host.

   Where a core takes the product it takes the blocks, the slice decoded or
   stored. While a group holds at most 4 rows, a core's blocks and blocks of
   4 read each used slice once, and the form that issues less a weight is
   the faster: a stream decodes the slice in each block of 4 that reads it,
   24.4 instructions a weight on gpt-oss-20b's MXFP4 experts at 12 tokens
   against the core's 9.0. A slice of their gate and up projection took
   19.4-20.3 µs streamed against 18.2-19.2 on the core, of their down
   projection 9.6-10.1 against 9.4-10.0, at 5 to 24 tokens, save 10.2-11.2
   where the core's grid sits just past a wave. Past 4 rows a group the
   stream reads the slice again.

   A decoded slice's kernel moves 0.53 bytes a weight against a stored
   bfloat16 slice's 2: each trip carries 3.8 times fewer bytes, so a core's
   kernel whose workgroups fall well short of a wave of the device's slots,
   or just past one, waits on the memory, where a stored slice's runs at the
   memory's rate from a quarter of a wave. On gpt-oss-20b's own routing its
   experts layer takes 10.7-15.2% less on the core at 8 to 16 tokens, 17.8%
   at its 12-token prompt, though one of 48 routings takes 2.8% more at 9
   and 4 of 24 uniform draws up to 2.3% more at 8 to 11. A routing onto 3
   or 4 of a Mixtral-like layer's 8 MXFP4 experts (14336 by 4096, top 2) at
   4 to 6 tokens, 128 workgroups for the down projection, takes up to 7.1%
   more, routings drawn uniformly there 1.1-2.3% less. A split of the
   kernel's reduce across workgroups, not the block's rows, would remove
   these losses.

   The gate that skips a block of no rows bounds the reduce's loop by its
   trips or none, which tolk counts as its trips: both forms sum in blocks
   ({!Rune}), 2880 terms on gpt-oss-20b.

   Without a core, off the host, every block streams and padding rows cost as
   much as real ones: blocks of 4 from one row a group, of 8 from 5 and of 16
   from 32. A streamed block shares no decoded tile among its rows: a thread
   reads or decodes a weight once for the rows its own tile holds, so rows past
   that tile add padding and save nothing. On gpt-oss-20b's MXFP4 experts layer
   streamed, rows routed uniformly at random, 4 rows a group took 1.99 ms in
   blocks of 4, 1.51 of 8, 1.60 of 64, and its gate and up product at 16 rows a
   group 2.08 ms in blocks of 8, 2.23 of 16, 3.01 of 32 and 5.70 of 64. Over 256
   Q4_K experts of 512 by 2048, top 8 (an RTX 5000 Ada, rows of float32), each
   block forming its weights as it sums them, as tolk computes a decode few rows
   read, 16 rows a group took 1.80 ms in blocks of 8 and of 16, 2.26 of 32 and
   4.08 of 64; 64 rows 6.69, 6.21, 6.22 and 7.78, which is why blocks grow to 16
   from 32 rows; 2048 tokens of which one expert takes nearly every one 5.91 ms
   in blocks of 16, 6.57 of 32 and 8.51 of 64. With the decoded stack stored, 16
   rows took 5.00 ms in blocks of 16 against 23.7 in blocks of 64. Blocks of 32
   or 64 were never the fastest. On the host, 1.5 rows a group took 83 ms in
   blocks of 4 against 106 per row, and 12 rows 273 of 8 against 306 of 4. A
   core's block holds at least a staged warp's rows ({!Tolk.Stage.warp_tile}),
   the most a core takes in one warp: blocks of 80 read 10-13% slower than 64 at
   equal reads of their slices.

   On the host, where each block reads a stored copy of its group's slice or
   decodes it in the product's tile ({!rows}), blocks stay at 8 rows past 5 a
   group, where larger blocks leave each group's last block part empty: the 512
   tokens of gpt-oss-20b's gate and up projection routed uniformly took 0.89 s
   in blocks of 8 against 1.77 s in blocks of 64 with a copy a block (untimed),
   the blocks' grid 2272 slots against 4032, and those of 2048 tokens over
   Qwen4's 256 Q4_K experts 714 ms against 744 in blocks of 16. *)
let block_rows ~core ~host ~n ~g =
  if n < g then 1
  else
    match Lazy.force core with
    | Some c -> if core_held * n < c * g then c else max c Tolk.Stage.warp_tile
    | None ->
        if n < 5 * g then 4 else if n < 32 * g || Lazy.force host then 8 else 16

(* Whether a movement of [u], down to its base, expands it: a row read again
   at several positions, as one token's row by each of its experts. *)
let rec expands u =
  Op.Set.mem (Ops.op u) Op.Set.movement
  && (Ops.op u = Op.Expand || expands (Ops.nth u 0))

(* [stored x] is the operand [x] with each part that computes elementwise,
   and that no movement expands, stored at its own elements. A core's tile
   gathers a block's rows through the row map as it stages them
   ({!Tolk.Stage}), from storage alone: a computed operand is otherwise
   stored at the slots, padding included, or computed in the tile unstaged.
   Its [n] rows are at most the slots. A part that expands is read in
   place, where storing it would copy each row once per position; a part
   that computes over an expanded value, as [f (broadcast x)], is stored
   at every position, still at most the slots. *)
let store u =
  if expands u || not (Op.Set.mem (Ops.op (Ops.base u)) Op.Set.elementwise)
  then u
  else Ops.contiguous u

let stored x =
  let parts = List.map store (Arith.parts x.dtype x.node) in
  { x with node = Arith.of_parts x.dtype parts }

(* Entered once a call

   An element of an operand enters the products of as many outputs as the
   other operand's free extents hold: its reuse. A tile of the host holds at
   most {!Tolk.Heuristic.tile_outputs} outputs, so an element of more reuse
   enters several tiles, and each computes it again where rune computes it
   in the tile: {!entered}'s conversion, or the routed rows' gather at their
   slots, a slot of no index read as zeros ({!rows}). The tile's runs then
   read a lane of a computed vector, shuffles at each entry, where a loaded
   float is a broadcast from memory. Stored once a call, entered at the
   accumulator's type, the operand is read as loads: a packed copy "is
   amortized over 2mc × kc × n computation so that O(n) computations will
   be performed for every copied item" (Goto and van de Geijn, "Anatomy of
   High-Performance Matrix Multiplication", TOMS 34(3), 5.1). The copy costs
   {!Tolk.Heuristic.copy_entries} entries, so it pays where the tiles would
   enter each element more often. An element of either operand enters as
   many products in all, so the copy of the operand of more reuse holds the
   fewer elements; the other's, as a projection's weights, is the one a
   product's tiles of rows read again from memory, at twice a bfloat16's
   bytes each time, and is not stored. A scaled operand is decoded in the
   tile, which tolk stages for several tiles of rows ({!Tolk.Stage.panels}).

   A computed operand, as a norm's output, is copied by the kernel that
   computes it, which stores it at the accumulator's type in place of its own
   type; an argument read in place, or the routed rows at their slots, by a
   kernel of its own. Either way the copy costs its bytes: stored by a kernel
   of its own, the 64 rows of an argument of a product by MXFP4 weights of
   1024 by 1024 took it from 1.17 to 0.77 ms a call, the row of a product of
   one row by Q8_0 weights of 4096 by 2880 from 0.99 to 0.89 (fudge, two
   P-cores, locked).

   The cost that does appear is the copy's where the other operand enters
   each output once and carries no scale, as a decode step's row by bfloat16
   weights: the product streams those weights, its tiles' entries of the
   copy's operand hide behind that stream, and the copy only adds its bytes.
   Stored at float32, the row of gpt-oss-20b's key, query and value
   projection of one row took 1.15-1.21 ms a call against 1.11-1.13 with the
   row converted in the tile, whether a norm's kernel or one of its own
   stored it, and its head 42.0-42.2 ms against 40.5 (fudge, two P-cores,
   locked); its decode step at 512 took up to 1.8% longer. Against decoded
   weights, whose tile decodes them, the copy pays: Q8_0's decode step took
   2% less.

   tolk's schedule states the general rule: a value a reduction reads again at
   outputs its index does not count stays stored, where it reads more than one
   buffer, does work and holds no more bytes than it reads. A conversion of one
   buffer it inlines, and a widening it would store at its narrow type, which
   brings the conversion back into each tile. The schedule is the same for every
   target, and the cost of entering a computed value again lies in the host's
   tile alone, a lane broadcast across its run: a GPU's product stages its
   operands at their input type or reads them per thread. So the host's
   lowering, which knows its target, stores the operand before the schedule. *)

(* [entered_once ~renderer ~acc ~batch ~contracting ~gathered a b] is the
   operand of a product, if either, that the host stores entered at [acc]
   once a call: of [a] and [b], laid as {!sum} pairs them, the one of more
   reuse, [a] on a tie, where rune computes it in the product's tile, by
   {!entered}'s conversion or, for [a] where [gathered], the routed rows'
   gather at their slots, where it carries no scale, and where its reuse
   passes {!Tolk.Heuristic.copy_entries} times
   {!Tolk.Heuristic.tile_outputs}, 512 for float32 on AVX2; none where the
   other operand enters each output once unscaled. Only a float
   accumulator's operand is stored, the case measured. *)
let entered_once ~renderer ~acc ~batch ~contracting ~gathered a b =
  let t = Arith.dtype acc in
  let free_extents x side =
    let s = extents (List.hd (Arith.parts x.dtype x.node)) in
    let bound = List.map side (batch @ contracting) in
    List.fold_left (fun n i -> n * List.nth s i) 1 (free (List.length s) bound)
  in
  let ra = free_extents b snd and rb = free_extents a fst in
  let side, x, reuse, gathered, other, other_reuse =
    if ra >= rb then (`A, a, ra, gathered, b, rb) else (`B, b, rb, false, a, ra)
  in
  let streamed = other_reuse = 1 && Option.is_none other.scale in
  let computed = gathered || not (Dtype.equal (Arith.dtype x.dtype) t) in
  let pays () =
    match Tolk.Heuristic.tile_outputs (Lazy.force renderer) t with
    | None -> false
    | Some outputs -> reuse > outputs * Tolk.Heuristic.copy_entries t
  in
  if
    Dtype.is_float t && Option.is_none x.scale && computed && (not streamed)
    && pays ()
  then
    Some side
  else None

(* [core_in acc x y] is the dtype a tensor core multiplies the rows [x] and
   the slices [y] in, if one may: bfloat16 for unscaled bfloat16 rows against
   codes whose scaled values a bfloat16 holds ({!entered}), else an unscaled
   pair's shared dtype. *)
let core_in acc x y =
  match (x.dtype, x.scale, y.dtype, y.scale) with
  | D.Any D.Bfloat16, None, _, Some s when bfloat16_values y.dtype s acc ->
      Some Dtype.Bfloat16
  | D.Any d, None, D.Any e, None when D.equal d e -> Some (Arith.dtype x.dtype)
  | _ -> None

(* [Rows]: row [r] of [a]'s [a_axis] reads [b] at its group along [b_axis],
   which then holds [a]'s rows, a batch pair whose axis moves back among [a]'s
   free axes in the result. Each row contracts with its own group's slice
   alone: the work of one slice's contraction, whatever [g].

   Where {!block_rows} is [1], or [g] is [0] or more than a slice's elements,
   each row reads [b]'s slice at its id, clamped into [\[0, g)]. Otherwise
   the rows are routed ({!route}) into blocks of {!block_rows} rows: each
   slot reads [a]'s row at its index and [b]'s slice at its block's group,
   [owner[σ / c]], and [init] at its index, so that [init] enters the sum
   once; its output is stored, and each row reads its slot's. A slot of no
   index reads [a] as zeros against a real slice, so that it may compute
   [0 · ∞]; no row reads it. Where a core takes the blocks, [a] is first
   {!stored}, and a slot of no index is not stored. A row in no group takes
   the no-product rule. *)
let rows ~renderer ~batch ~contracting ~acc ~out a b init o ~a_axis ~b_axis =
  let shape x = extents (List.hd (Arith.parts x.dtype x.node)) in
  let sa = shape a and sb = shape b in
  let n = List.nth sa a_axis and g = List.nth sb b_axis in
  (* The fewest rows a core takes of a block of stored slices: [b]'s one free
     extent past 1 is the core's outputs, its last contracted extent the
     core's block. A decoded slice is asked as a stored one: a core takes its
     blocks from 16 rows on CUDA, unmeasured, and blocks of 32 ran slower
     than 48 on an RTX 5000 Ada, gpt-oss-20b's Q8_0 prefill 22.6-23.1 ms against
     20.6-20.8 at 12 tokens and 28.4-29.4 against 27.8-28.1 at 64. *)
  let tile = lazy (Tolk.Heuristic.tile_rows (Lazy.force renderer)) in
  let core =
    lazy
      (let bound = b_axis :: List.map snd (batch @ contracting) in
       let fb = free (List.length sb) bound in
       let outputs = List.filter (fun e -> e > 1) (List.map (List.nth sb) fb) in
       match (outputs, List.rev contracting, core_in acc a b) with
       | [ outputs ], (_, kb) :: _, Some dtype_in when List.nth sb kb > 0 ->
           Tolk.Heuristic.core_rows (Lazy.force renderer)
             ~decoded:(false, false) ~dtype_in ~dtype_out:(Arith.dtype acc)
             ~outputs ~block:(List.nth sb kb)
       | _ -> None)
  in
  let nb = List.length batch in
  let fa = free (List.length sa) (List.map fst (batch @ contracting)) in
  let j = nb + Option.get (List.find_index (Int.equal a_axis) fa) in
  let a_sides = List.map fst batch and b_sides = List.map snd batch in
  let r_sides = List.init nb Fun.id in
  let inside = in_range o g in
  let init_at i p =
    let s = extents (List.hd (Arith.parts out i)) in
    gathered out i j (spread p s r_sides j)
  in
  (* Routing works in [n g], at most the products' [n] times a slice's
     elements where [g] is at most those: with more groups, each row reads
     its own slice. *)
  let slice =
    List.fold_left ( * ) 1
      (List.filteri (fun i _ -> i <> b_axis && not (List.mem i b_sides)) sb)
  in
  let r =
    let c =
      if g = 0 || g > slice then 1
      else
        let host = lazy (Option.is_some (Lazy.force tile)) in
        block_rows ~core ~host ~n ~g
    in
    if c = 1 then
      let id = Ops.where inside o (int o 0) in
      let b' = picked ~clamped:true b b_axis (spread id sb b_sides b_axis) in
      let a' = entered ~renderer acc ~other:b.dtype a in
      let b' = entered ~renderer acc ~other:a.dtype b' in
      let laid = Option.map (move ~src:j ~dst:nb) init in
      let pairs = batch @ [ (a_axis, b_axis) ] in
      let r = sum ~batch:pairs ~contracting ~acc ~out a' b' laid in
      move ~src:nb ~dst:j r
    else
      let r = route ~budget:(budget (Lazy.force renderer)) o ~g ~c in
      let blocks = r.blocks in
      (* On blocks a core takes, [a]'s computed rows are stored in their own
         order and the core's tile gathers them ({!stored}). With the slots
         of no index unstored below, gpt-oss-20b's experts layer took 8-11%
         less at 17 to 128 tokens and 5.5% at 512 on an RTX 5000 Ada than
         with its activation stored at the slots, and with an activation
         without a transcendental, computed in the tile unstaged, 33-42%
         less. *)
      let cored =
        match Lazy.force core with Some k -> c >= k | None -> false
      in
      let a = if cored then stored a else a in
      (* [a]'s rows at their slots, [a_axis] cut into the blocks and their
         rows, and [b]'s slices at the blocks' groups: a batch pair of the
         blocks. *)
      let a' = picked a a_axis (spread r.row sa a_sides a_axis) in
      let a' = split a' a_axis [ blocks; c ] in
      let owner = spread r.owner sb b_sides b_axis in
      let up x = if x > a_axis then x + 1 else x in
      let shift = List.map (fun (x, y) -> (up x, y)) in
      let pairs = shift batch @ [ (a_axis, b_axis) ] in
      let contracting = shift contracting in
      (* On the host the rows at their slots, or the slices, are stored
         entered once a call where the tiles would enter them again
         ({!entered_once}), a slice whole. *)
      let once =
        entered_once ~renderer ~acc ~batch:pairs ~contracting ~gathered:true
          a' b
      in
      let a' = entered ~renderer acc ~other:b.dtype a' in
      let a' = if once = Some `A then List.map store a' else a' in
      (* On the host, which has no core, each block's rows read its group's
         decoded slice of scaled codes in tiles of rows of the product
         ({!Tolk.Heuristic.tile_rows}). A block of one tile of MXFP4 codes,
         of an exponent scale, decodes its slice in the tile while the
         groups hold fewer than 3 rows on average, about as many blocks as
         groups: at 12 tokens of gpt-oss-20b, blocks of 4, its gate and up
         took 89-95 ms there against 114-127 copied (untimed). Past that,
         and for other scales, each group's slice is decoded once and stored
         at the accumulator's type, and each block reads its group's: at 32
         tokens 141-155 ms against 162-167 in the tile, at 57 194-199
         against 225-233, at 512, in blocks of 8 not 64, 0.89 s against
         1.77 with a copy a block (untimed). A copy a block decodes a
         group's slice at least as often wherever [n >= g]; in the tile a
         Q8_0 slice took 8 rows by 2 columns, its block's 32 values
         unrolled filling the conversions' budget. An unscaled slice that
         {!entered_once} stores is stored so too. No slice of the host
         enters rounded to bfloat16; a GPU's do, and the schedule chooses
         what it stores ({!entered}). *)
      let tile = Lazy.force tile in
      let in_tile =
        match (tile, b.scale) with
        | Some t, Some (Exponent _) -> c <= t && n < 3 * g
        | _ -> false
      in
      let whole =
        once = Some `B
        || (Option.is_some tile && Option.is_some b.scale && not in_tile)
      in
      let b' =
        if whole then
          let whole = entered ~renderer acc ~other:a.dtype b in
          let node = Arith.of_parts acc (List.map store whole) in
          let b = { dtype = acc; node; scale = None } in
          entered ~renderer acc ~other:a.dtype
            (picked ~clamped:true b b_axis owner)
        else
          entered ~stored:(Option.is_none tile) ~renderer acc ~other:a.dtype
            (picked ~clamped:true b b_axis owner)
      in
      (* The result's slots: [blocks] at [nb], the rows of a block at [j + 1],
         read back at each row's slot. *)
      let cut u =
        let cut u = splitted u j [ blocks; c ] in
        Arith.of_parts out (List.map cut (Arith.parts out u))
      in
      let laid =
        Option.map (fun i -> move ~src:j ~dst:nb (cut (init_at i r.row))) init
      in
      let y = sum ~batch:pairs ~contracting ~acc ~out a' b' laid in
      let y = move ~src:nb ~dst:j y in
      (* The groups take the first blocks, each at least one row: a block past
         them holds only padding, whose slots no row reads, so it holds no value
         and its products need not run. *)
      let s = extents (List.hd (Arith.parts out y)) in
      let beta = lay (Shape.arange ~dtype:Int64 blocks) [ j ] s in
      let held = Ops.lt beta (lay r.used r_sides s) in
      (* No row reads a slot of no index either: on a core's blocks its store
         is skipped, the slot's row [n]. A streamed block's guarded store
         took gpt-oss-20b's gate and up projection 20 µs more at 12 tokens,
         past the padding it saved. *)
      let held =
        if not cored then held
        else
          let bs = List.filteri (fun i _ -> i < nb) (extents r.row) in
          let row = Shape.reshape r.row (dims (bs @ [ blocks; c ])) in
          let row = lay row (r_sides @ [ j; j + 1 ]) s in
          Ops.bitwise_and held (Ops.lt row (int row n))
      in
      let held u = Ops.where held u (Shape.const_like u `Invalid) in
      let y = Arith.of_parts out (List.map held (Arith.parts out y)) in
      let merge u =
        let s = List.mapi (fun x e -> if x = j then e * c else e) (extents u) in
        let s = List.filteri (fun x _ -> x <> j + 1) s in
        Ops.contiguous (Shape.reshape u (dims s))
      in
      let y = Arith.of_parts out (List.map merge (Arith.parts out y)) in
      init_at y r.slot
  in
  let value = Arith.parts out r |> List.hd |> extents in
  let has = lay inside (r_sides @ [ j ]) value in
  unless has ~acc ~out init r

(* [Contracting] in blocks of [c] indices, routed ({!route}): each group's
   indices in order, cut into [⌈k / c⌉] blocks from its first for a group of
   [k], so that no block holds indices of two groups, as many blocks as
   {!block_bound} bounds. Each block's products sum into its partial result,
   each position read at its slot's index by rune's gather, a slot of none
   reading [0] from each operand, so that its product adds [+0]. Each group
   then sums its own blocks' partial results, materialised, over [⌈n / c⌉]
   places, the most blocks a group takes: its [i]th block at place [i], [+0]
   past its last. tolk splits a sum by its places, so the association
   follows the group's count alone. Summed by block number or by index, it
   would follow the other groups' counts, which place the group's first
   block and first index. Blocks of [n] indices give each group that holds
   an index one block, its own, at one place. *)
let blocked ~budget ~batch ~contracting ~acc ~out a b init o ~groups:g ~pair
    ~c =
  let ka, kb = List.nth contracting pair in
  let n = Bits.extent (List.hd a) ka in
  let nb = List.length batch in
  let r = route ~budget o ~g ~c in
  let blocks = r.blocks in
  let ms = extents r.row in
  let bs = List.filteri (fun i _ -> i < nb) ms in
  (* An operand's part [u] with its axis [k] cut into the blocks and their
     positions, each position read at its slot's index. *)
  let read side k u =
    let s = extents u in
    let sides = List.map side batch in
    let x = Bits.take u k (spread r.row s sides k) in
    let cut x e = if x = k then [ blocks; c ] else [ e ] in
    Shape.reshape x (dims (List.concat (List.mapi cut s)))
  in
  let a = List.map (read fst ka) a and b = List.map (read snd kb) b in
  let shift ka kb (i, j) =
    ((if i < ka then i else i + 1), if j < kb then j else j + 1)
  in
  let batch' = (ka, kb) :: List.map (shift ka kb) batch in
  let contracting' =
    List.mapi
      (fun q p -> if q = pair then (ka + 1, kb + 1) else shift ka kb p)
      contracting
  in
  let parts, empty = products ~batch:batch' ~contracting:contracting' a b in
  let parts = List.map Ops.contiguous parts in
  (* Each group's sum of its blocks' partial results, [g; Bs; fa; fb]: at
     [i] below its count of blocks the partial result of block [start + i],
     past it position [blocks], which loads [+0]. *)
  let most = (n + c - 1) / c in
  let place = bs @ [ g; most ] in
  let i = lay (Shape.arange ~dtype:Int64 most) [ nb + 1 ] place in
  let own u = lay u (List.init (nb + 1) Fun.id) place in
  let at =
    Ops.where (Ops.lt i (own r.spans)) (Ops.add (own r.start) i) (int i blocks)
  in
  let gather u =
    let rest = List.tl (extents u) in
    let wide = g :: most :: rest in
    let at = lay at (List.init nb (fun i -> i + 2) @ [ 0; 1 ]) wide in
    let at = Shape.reshape at (dims ((g * most) :: rest)) in
    let x = Shape.reshape (Bits.take u 0 at) (dims wide) in
    Shape.rop x Op.Add [ 1 ]
  in
  let t = Ops.dtype (List.hd a) in
  let y = close ~acc ~out ~empty t init (List.map gather parts) in
  let has = Ops.lt (int r.count 0) r.count in
  let value = Arith.parts out y |> List.hd |> extents in
  let has = lay has (List.init nb succ @ [ 0 ]) value in
  unless has ~acc ~out init y

(* [ceil_sqrt m] is [⌈√m⌉] for [m >= 0]. *)
let ceil_sqrt m =
  let r = Float.to_int (Float.sqrt (Float.of_int m)) in
  let r = if r * r > m then r - 1 else r in
  let r = if (r + 1) * (r + 1) <= m then r + 1 else r in
  if r * r < m then r + 1 else r

(* For each index of its other axes, a [Contracting] contraction of [g] groups
   over [n] indices takes, in blocks of [c] indices, [B c] products and [g B]
   sums of partial results, [B] the bound of {!block_bound}. The block size is
   [⌈n / g⌉] or [⌈√(n - g)⌉], whichever takes fewer, the latter near the
   count's least, [n - g + 2 g √(n - g) + g²], where that takes fewer
   products and sums than [g n]. Otherwise it is [n]: one block a group. *)
let block_size ~n ~g =
  let whole = max 1 n in
  if g = 0 || n <= g then whole
  else
    let cost c =
      let b = block_bound ~n ~g c in
      (b * c) + (g * b)
    in
    let by_groups = (n + g - 1) / g and by_root = max 1 (ceil_sqrt (n - g)) in
    let c = if cost by_root < cost by_groups then by_root else by_groups in
    if cost c < g * n then c else whole

(* Scaling a block's partial sum

   [Value] scales of codes: where every element of [q] is exact in the other
   operand's narrow float and a tensor core of that type takes the contraction,
   the scale multiplies the sum over its block rather than each element, as a
   core multiplies only its two narrow inputs: [Σ_B d_B Σ_c x q]. A product of
   [x] and [q] is exact in float32 barring overflow, so each term takes at most [c - 1] sums, one
   rounding of [partial * d], and [B - 1] outer sums, against [K + 1 = cB + 1]
   in the bound: [(c - 1) + 1 + (B - 1) <= cB + 1], from [(c - 1) (B - 1) >= 0],
   each rounding at most [2u] on a core that truncates its sums. *)
let partial ~renderer ~batch ~contracting ~acc ~out a b init =
  let narrow = function D.Any D.Bfloat16 | D.Any D.Float16 -> true | _ -> false in
  (* [other] the plain operand and [scaled] the operand with the scale [d] of
     values [v]. *)
  let attempt ~scaled ~other (d, v) ~side =
    let ints = Arith.dtype scaled.dtype and over = Arith.dtype other.dtype in
    match (acc, List.rev contracting) with
    | D.Any D.Float32, (ka, kb) :: outer_rev
      when Dtype.is_int ints && narrow other.dtype
           && Dtype.can_lossless_cast ints over
           && (not (List.is_empty outer_rev))
           && (Option.is_none other.scale) -> (
        let inner_axis = match side with `A -> ka | `B -> kb in
        let sq = extents scaled.node and sd = extents v in
        let extent_ok =
          List.nth sd inner_axis = 1
          && List.for_all2
               (fun i (s, e) -> i = inner_axis || s = e)
               (List.init (List.length sq) Fun.id)
               (List.combine sq sd)
        in
        if not extent_ok then None
        else
          let block = List.nth sq inner_axis in
          (* The free extents past 1 of the product's factors, in its order:
             a core's M and N each take one range of the operand that reads
             it and not the other's. The codes are the decoded factor. *)
          let free_of u pairs =
            let s = extents u in
            let bound = List.map pairs (batch @ contracting) in
            List.filter
              (fun e -> e > 1)
              (List.map (List.nth s) (free (List.length s) bound))
          in
          let first, second, decoded =
            match side with
            | `A ->
                (free_of scaled.node fst, free_of other.node snd, (true, false))
            | `B ->
                (free_of other.node fst, free_of scaled.node snd, (false, true))
          in
          let fits =
            match (first, second) with
            | [ rows ], [ outputs ] when block > 0 ->
                Tolk.Heuristic.core_fits (Lazy.force renderer) ~decoded
                  ~dtype_in:over ~dtype_out:Float32 ~rows ~outputs ~block
            | _ -> false
          in
          if not fits then None
          else
            let outer = List.rev outer_rev in
            let batch' = batch @ outer in
            let q = Arith.cast ~src:scaled.dtype acc scaled.node in
            let x = Arith.cast ~src:other.dtype acc other.node in
            let a', b' = match side with `A -> (q, x) | `B -> (x, q) in
            let r, empty =
              products ~batch:batch' ~contracting:[ (ka, kb) ] [ a' ] [ b' ]
            in
            let inner = List.hd r in
            let sa = extents a' and sb = extents b' in
            let empty =
              empty
              || List.exists (fun (ka, _) -> List.nth sa ka = 0) outer
            in
            let nb = List.length batch in
            let fa = free (List.length sa) (List.map fst (batch' @ [ (ka, kb) ])) in
            let fb = free (List.length sb) (List.map snd (batch' @ [ (ka, kb) ])) in
            let pick s = List.map (List.nth s) in
            let target =
              pick sa (List.map fst batch') @ pick sa fa @ pick sb fb
            in
            (* The scale, without its axis of 1, laid over [inner]'s axes. *)
            let side_of = match side with `A -> fst | `B -> snd in
            let sd' = List.filteri (fun i _ -> i <> inner_axis) sd in
            let drop i = if i > inner_axis then i - 1 else i in
            let dv = Shape.reshape (Arith.cast ~src:d acc v) (dims sd') in
            let own_free = match side with `A -> fa | `B -> fb in
            let order =
              List.map drop (List.map side_of batch' @ own_free)
            in
            let at, ones =
              match side with
              | `A -> (nb + List.length outer + List.length fa, List.length fb)
              | `B -> (nb + List.length outer, List.length fa)
            in
            let scaled_sum = Ops.mul inner (laid dv sd' order ~at ~ones target) in
            let axes = List.init (List.length outer) (fun i -> nb + i) in
            let summed = Shape.rop scaled_sum Op.Add axes in
            Some (close ~acc ~out ~empty (Ops.dtype x) init [ summed ]))
    | _ -> None
  in
  match (a.scale, b.scale) with
  | None, Some (Value (d, v)) -> attempt ~scaled:b ~other:a (d, v) ~side:`B
  | Some (Value (d, v)), None -> attempt ~scaled:a ~other:b (d, v) ~side:`A
  | _ -> None

let contract ~renderer ~batch ~contracting ~segments ~acc ~out a b init =
  let batch = Iarray.to_list batch in
  let contracting = Iarray.to_list contracting in
  let entered () =
    ( entered ~renderer acc ~other:b.dtype a,
      entered ~renderer acc ~other:a.dtype b )
  in
  match (segments : Ops.t Nx_kernel.segments option) with
  | None -> (
      match partial ~renderer ~batch ~contracting ~acc ~out a b init with
      | Some r -> r
      | None ->
          let a', b' = entered () in
          let once =
            entered_once ~renderer ~acc ~batch ~contracting ~gathered:false a b
          in
          let copy side x = if once = Some side then List.map store x else x in
          sum ~batch ~contracting ~acc ~out (copy `A a') (copy `B b') init)
  | Some (Rows { ids; a_axis; b_axis }) ->
      rows ~renderer ~batch ~contracting ~acc ~out a b init ids ~a_axis ~b_axis
  | Some (Contracting { ids; groups; pair }) -> (
      let a, b = entered () in
      let n = Bits.extent (List.hd a) (fst (List.nth contracting pair)) in
      let c = block_size ~n ~g:groups in
      let budget = budget (Lazy.force renderer) in
      blocked ~budget ~batch ~contracting ~acc ~out a b init ids ~groups ~pair
        ~c)
