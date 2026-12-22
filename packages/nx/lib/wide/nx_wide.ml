(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Double-word numbers

   A number is [hi + lo] with [hi] that sum rounded to nearest. The arithmetic
   is Joldes, Muller and Popescu's ("Tight and rigorous error bounds for basic
   building blocks of double-word arithmetic", ACM TOMS 44(2), 2017), with the
   bounds Muller and Rideau proved in Coq (ACM TOMS 48(1), 2022). Each bound
   assumes every sum and product rounded once, as written, and no underflow or
   overflow.

   A value is normalised words, or words a walk rebuilt, whose normalisation
   waits for the first operation that reads them: a rebuild may hold values an
   interpretation traces outside its extent, on which nothing can be computed
   yet. Words a walk rebuilt may be donated values; normalised words never
   are. *)

type ('s, 'd) words = { hi : (float, 's, 'd) Nx.t; lo : (float, 's, 'd) Nx.t }
type ('s, 'd) t = Normal of ('s, 'd) words | Pending of ('s, 'd) words

let err fn fmt =
  Printf.ksprintf (fun m -> invalid_arg ("Nx_wide." ^ fn ^ ": " ^ m)) fmt

let check_dtype fn (type s) (dt : (float, s) Nx.dtype) =
  match dt with
  | Float32 | Float64 -> ()
  | Float16 | Bfloat16 | Float8_e4m3fn | Float8_e5m2 | Float4_e2m1fn ->
      err fn "dtype %s, expected float32 or float64" (Nx.Dtype.name dt)

(* Error-free transformations: each pair's sum is exactly the operation's
   result. [fast_two_sum a b] needs [a]'s exponent at least [b]'s, which [|a| >=
   |b|] ensures. *)

let two_sum a b =
  let s = Nx.add a b in
  let a' = Nx.sub s b in
  let b' = Nx.sub s a' in
  (s, Nx.add (Nx.sub a a') (Nx.sub b b'))

let fast_two_sum a b =
  let s = Nx.add a b in
  (s, Nx.sub b (Nx.sub s a))

let two_prod a b =
  let p = Nx.mul a b in
  (p, Nx.fma a b (Nx.neg p))

(* A result whose words are not both finite is [plain], the float result of the
   high words, with a zero low word: an operand or the result is infinite or
   NaN, and the algorithm's error terms are then meaningless. A zero result is
   exact; it is [plain] when that is a zero, which gives it the sign floats do
   ([x - x] is [+0], [-0 * x] is [-0]), and [+0] otherwise, as where the words
   of a sum cancel and [plain]'s rounded terms do not. That zero is [zh + 0],
   which moves with the operands where a constant would not: a derivative
   through the result is the sum's. *)
let settle plain (zh, zl) =
  let zero = Nx.zeros_like zl in
  let finite = Nx.logical_and (Nx.isfinite zh) (Nx.isfinite zl) in
  let nonzero = Nx.not_equal zh zero in
  let signed = Nx.where (Nx.equal plain zero) plain (Nx.add_s zh 0.) in
  {
    hi = Nx.where finite (Nx.where nonzero zh signed) plain;
    lo = Nx.where (Nx.logical_and finite nonzero) zl zero;
  }

(* [normalise hi lo] is the normalised pair of [hi + lo], by the fast two-sum of
   the larger magnitude first, which forms nothing past the sum: a two-sum's
   difference overflows where [hi] is near the largest float and [lo] is of the
   other sign, as in [max_float + -0.375 max_float]. The sum [a + b] is taken as
   [a - (0 - b)], which differs where [b] is a zero: it is then [a], [-0] with
   its sign. A pair already normalised is so returned unchanged, and its high
   word is still the sum of both words, as a derivative through it reads it. *)
let normalise hi lo =
  let first = Nx.greater_equal (Nx.abs hi) (Nx.abs lo) in
  let a = Nx.where first hi lo and b = Nx.where first lo hi in
  let s = Nx.sub a (Nx.sub (Nx.zeros_like b) b) in
  settle s (s, Nx.sub b (Nx.sub s a))

(* [words by w] is [w]'s normalised words, for the function [by], which may read
   them several times. *)
let words by = function
  | Normal w -> w
  | Pending w -> normalise (Nx.Prim.lent ~by w.hi) (Nx.Prim.lent ~by w.lo)

let v ?lo hi =
  let lent x = Nx.Prim.lent ~by:"Nx_wide.v" x in
  check_dtype "v" (Nx.dtype hi);
  match lo with
  | None -> Normal { hi = lent hi; lo = Nx.zeros_like hi }
  | Some lo ->
      let shape =
        try Nx.broadcast_shapes [ Nx.shape hi; Nx.shape lo ]
        with Invalid_argument _ ->
          let pp = Format.asprintf "%a" Nx.pp_shape in
          err "v" "shapes %s and %s do not broadcast"
            (pp (Nx.shape hi))
            (pp (Nx.shape lo))
      in
      let word x = Nx.broadcast_to shape (lent x) in
      Normal (normalise (word hi) (word lo))

let hi w = (words "Nx_wide.hi" w).hi
let lo w = (words "Nx_wide.lo" w).lo

(* AccurateDWPlusDW (their Algorithm 6): within [3u² / (1 - 4u)], a bound Muller
   and Rideau show is reached asymptotically. A sum of a number and its negation
   is [+0]: every two-sum of it is exact and zero. *)
let accurate x y =
  let sh, sl = two_sum x.hi y.hi in
  let th, tl = two_sum x.lo y.lo in
  let vh, vl = fast_two_sum sh (Nx.add sl th) in
  (sh, fast_two_sum vh (Nx.add tl vl))

let sum_words x y =
  let sh, z = accurate x y in
  settle sh z

let add x y =
  let by = "Nx_wide.add" in
  Normal (sum_words (words by x) (words by y))

let sub x y =
  let by = "Nx_wide.sub" in
  let y = words by y in
  Normal (sum_words (words by x) { hi = Nx.neg y.hi; lo = Nx.neg y.lo })

(* DWTimesDW3 (their Algorithm 12), every partial product formed: within [(4u² +
   u³/2) / (1 + u)² < 4u²] for a precision of at least 5 bits, Muller and
   Rideau's Theorem 2.8, which tightens the original [5u²]. With zero low words
   it is [two_prod] of the high words, exact. *)
let product x y =
  let ch, cl1 = two_prod x.hi y.hi in
  let tl1 = Nx.fma x.hi y.lo (Nx.mul x.lo y.lo) in
  let cl2 = Nx.fma x.lo y.hi tl1 in
  fast_two_sum ch (Nx.add cl1 cl2)

let mul x y =
  let by = "Nx_wide.mul" in
  let x = words by x and y = words by y in
  Normal (settle (Nx.mul x.hi y.hi) (product x y))

(* DWDivDW3 (their Algorithm 18): one Newton step refines [th = 1 / yh] to the
   double word [m] near [1 / y], and the quotient is [x m], within [9.8u²]. [1 -
   yh th] is exact, since [th] is [1 / yh] rounded. The step is DWTimesFP3 of [e
   = 1 - y th] by [th] (their Algorithm 9) and DWPlusFP of that and [th] (their
   Algorithm 4); the product is Algorithm 12, the one their proof bounds. *)
let div x y =
  let by = "Nx_wide.div" in
  let x = words by x and y = words by y in
  let th = Nx.recip y.hi in
  let rh = Nx.fma (Nx.neg y.hi) th (Nx.ones_like th) in
  let eh, el = fast_two_sum rh (Nx.neg (Nx.mul y.lo th)) in
  let ch, cl = two_prod eh th in
  let dh, dl = fast_two_sum ch (Nx.fma el th cl) in
  let sh, sl = two_sum dh th in
  let mh, ml = fast_two_sum sh (Nx.add dl sl) in
  Normal (settle (Nx.div x.hi y.hi) (product x { hi = mh; lo = ml }))

(* Where [hi] is not an integer, [|lo| <= ulp hi / 2] keeps every integer out of
   reach and [floor w] is [floor hi]. Where it is, [floor w] is [hi + floor lo],
   which [normalise] holds exactly. A NaN [hi] differs from its floor. *)
let floor w =
  let w = words "Nx_wide.floor" w in
  let fh = Nx.floor w.hi in
  let integral = Nx.equal fh w.hi in
  Normal (normalise fh (Nx.where integral (Nx.floor w.lo) (Nx.zeros_like w.lo)))

(* A number's normalised pair is unique and rounding is monotone, so the pairs
   order as the numbers do, high words first. *)
let less a b =
  let by = "Nx_wide.less" in
  let a = words by a and b = words by b in
  Nx.logical_or (Nx.less a.hi b.hi)
    (Nx.logical_and (Nx.equal a.hi b.hi) (Nx.less a.lo b.lo))

let equal a b =
  let by = "Nx_wide.equal" in
  let a = words by a and b = words by b in
  Nx.logical_and (Nx.equal a.hi b.hi) (Nx.equal a.lo b.lo)

(* Sums *)

(* [w] summed along its last axis, of [2^levels] numbers, by halving: element
   [i] of the first half is added to element [i] of the second, until one is
   left. The tree has [levels] levels and depends only on the shape. [plain],
   the high words, is summed as floats in the same tree: it is the sum where the
   words are not finite, whose value depends on the association, as where
   [max_float + max_float - infinity] is NaN or -infinity.

   A compiler that fuses the whole tree over every number makes a program that
   grows with the count, and rune's did not compile one at a million numbers. So
   each [chunk_levels] levels run on rows of [2^chunk_levels] numbers, then
   their results are stored with [Nx.copy]: a compiled sum is then [⌈levels /
   chunk_levels⌉] programs. Five levels compile fastest: a fresh process's
   first compiled call of a sum of 10^6 float64 numbers takes 2.4 s at two
   levels a program, 2.2 s at three, 2.3 s at four and 1.8 s at five, and the
   compiled sum then runs in the same time at three and five. Computed eagerly,
   each store copies its three results once more: about [3n / 31] elements in
   all for [n] numbers. *)
let chunk_levels = 5

let rec halve plain w levels =
  if levels = 0 then (plain, w)
  else
    let c = min chunk_levels levels in
    let shape = Nx.shape w.hi in
    let r = Array.length shape in
    let rows =
      Array.append
        (Array.sub shape 0 (r - 1))
        [| shape.(r - 1) lsr c; 1 lsl c |]
    in
    let rec fold plain w width =
      if width = 1 then (plain, w)
      else
        let half = width / 2 in
        let cut lo hi x =
          Nx.slice (List.init r (fun _ -> Nx.A) @ [ Nx.R (lo, hi) ]) x
        in
        let part lo hi = { hi = cut lo hi w.hi; lo = cut lo hi w.lo } in
        let _, (hi, lo) = accurate (part 0 half) (part half width) in
        fold (Nx.add (cut 0 half plain) (cut half width plain)) { hi; lo } half
    in
    let split x = Nx.reshape rows x in
    let plain, s =
      fold (split plain) { hi = split w.hi; lo = split w.lo } (1 lsl c)
    in
    let out = Array.sub rows 0 r in
    let store x = Nx.copy (Nx.reshape out x) in
    halve (store plain) { hi = store s.hi; lo = store s.lo } (levels - c)

let sum ?axes w =
  let w = words "Nx_wide.sum" w in
  let shape = Nx.shape w.hi in
  let r = Array.length shape in
  let axes =
    match axes with
    | None -> List.init r Fun.id
    | Some axes ->
        let axis a =
          let a' = if a < 0 then a + r else a in
          if a' < 0 || a' >= r then err "sum" "axis %d is outside rank %d" a r;
          a'
        in
        let axes = List.map axis axes in
        if List.length (List.sort_uniq Int.compare axes) <> List.length axes
        then err "sum" "an axis repeats";
        List.sort Int.compare axes
  in
  let kept =
    List.filter (fun d -> not (List.mem d axes)) (List.init r Fun.id)
  in
  let out = Array.of_list (List.map (fun d -> shape.(d)) kept) in
  let n = List.fold_left (fun n d -> n * shape.(d)) 1 axes in
  (* The summed axes, last and flattened into one. *)
  let flat x =
    Nx.reshape (Array.append out [| n |]) (Nx.transpose ~axes:(kept @ axes) x)
  in
  (* Zeros pad the count to a power of two, and no summand to one zero: adding a
     zero is exact. *)
  let rec log2_ceil k = if 1 lsl k >= n then k else log2_ceil (k + 1) in
  let levels = log2_ceil 0 in
  let padded x =
    let x = flat x in
    let extra = (1 lsl levels) - n in
    if extra = 0 then x
    else
      Nx.pad
        (Array.mapi
           (fun d _ -> if d = Array.length out then (0, extra) else (0, 0))
           (Nx.shape x))
        0. x
  in
  let hi = padded w.hi in
  let plain, s = halve hi { hi; lo = padded w.lo } levels in
  (* The sum starts from [+0], as [Nx.sum]'s does: a sum of [-0] terms is [+0],
     whether or not zeros padded it. *)
  let plain = Nx.add_s (Nx.reshape out plain) 0. in
  Normal (settle plain (Nx.reshape out s.hi, Nx.reshape out s.lo))

(* Structures *)

(* A walk rebuilds a number from the words it returns, whose normalisation waits
   for the first operation, since the words may be values an interpretation
   traces outside its extent. Words returned unchanged are normalised already,
   and normalise to themselves. *)
let walk c t =
  let w = match t with Normal w | Pending w -> w in
  let open Nx.Ptree.Walk in
  let hi = field c "hi" tensor w.hi in
  let lo = field c "lo" tensor w.lo in
  Pending { hi; lo }
