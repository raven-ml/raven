(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Every activation lowers to Nx operations with reverse- and forward-mode rules
   in Rune (add, mul, expm1, sigmoid, softplus, ndtr, cast, where), so they all
   differentiate. *)

(* A float constant in [x]'s element type, for the [_s] scalar operations. *)
let const x v = Nx.Dtype.of_float (Nx.dtype x) v

(* Numbers in messages, to six significant digits and in the same text on every
   system: [%g] calls C's printf, which writes 5e+038 under mingw-w64. *)
let pp_number = Nx.Dtype.pp_value ~digits:6 Nx.float64

(* [x] where it is positive or NaN, and zero elsewhere, [-0.] included: there [x
   <= 0] is false. Selecting the zero gives the derivative [0] at [0]. A
   selection rounds nothing, so it needs no float32. *)
let relu x =
  let zero = Nx.scalar_like x (const x 0.0) in
  Nx.where (Nx.less_equal x zero) zero x

let leaky ~slope x =
  Nx.where (Nx.greater_s x (const x 0.0)) x (Nx.mul_s x (const x slope))

let leaky_relu (type a b d) ?(negative_slope = 0.01) (x : (a, b, d) Nx.t) :
    (a, b, d) Nx.t =
  match Nx.Dtype.kind (Nx.dtype x) with
  | Float ->
      Narrow.wide (Nx.dtype x)
        { f = (fun c -> leaky ~slope:negative_slope (Nx.cast c x)) }
  | Complex | Signed | Unsigned | Boolean -> leaky ~slope:negative_slope x

(* The negative branch reads [x] only where it is selected, and [0] elsewhere:
   the unselected branch's cotangent is zero, and [expm1 x]'s derivative is
   infinite for large [x] (above about 88 at float32), so [0 * inf] would make
   the gradient NaN. The selected value has no kink at [0], where both [where]s
   pick the negative branch and the derivative is [alpha]. *)
let elu_at ~alpha x =
  let zero = Nx.scalar_like x (const x 0.0) in
  let positive = Nx.greater x zero in
  let negative = Nx.expm1 (Nx.where positive zero x) in
  Nx.where positive x (Nx.mul_s negative (const x alpha))

let elu ?(alpha = 1.0) x =
  if not (alpha > 0. && Float.is_finite alpha) then
    Format.kasprintf invalid_arg
      "Fn.elu: alpha must be finite and positive, got %a" pp_number alpha;
  Narrow.wide (Nx.dtype x) { f = (fun c -> elu_at ~alpha (Nx.cast c x)) }

(* [x * g x] for a [g] that rises from [0.] at [-inf] to [1.] at [inf]. At
   float32 and float64 [g] reads [0.] at and below [-1e4] and [1.] at and above
   [1e4], so [x * g x] is [-0.] below [-1e4] and [x] above [1e4]: [x] where [x >
   1e4], else [c * g c] for [c] that is [-1e4] where [|x| > 1e4] and [x]
   elsewhere. This gives the limits at the infinities, where [x * g x] reads
   [inf * 0. = NaN]. The selections send no derivative to [c * g c] where [|x| >
   1e4], which would read [inf * g' x = inf * 0.] or gelu_approx's [x ^ 3] past
   its overflow, so the derivative is [1] above and [0] below in either mode. A
   NaN selects neither, so it reaches the value and both derivatives. Above
   [1e4], [c] is only unselected, and [-1e4] serves there too: one mask and one
   constant. *)
let rising g x =
  let far = Nx.greater_s (Nx.abs x) (const x 1e4) in
  let c = Nx.where far (Nx.scalar_like x (const x (-1e4))) x in
  Nx.where (Nx.greater_s x (const x 1e4)) x (Nx.mul c (g c))

(* [x Φ(x)] with {!Nx.ndtr}, which keeps [Φ]'s relative precision in the lower
   tail, where [(1 + erf (x / sqrt 2)) / 2] cancels to [0] long before [x Φ(x)]
   underflows: at float32 from [x] about [-5.5]. *)
let gelu_at x = rising Nx.ndtr x

(* [2 sqrt(2/π)]: [(1 + tanh u) / 2] is [sigmoid (2u)], which keeps the lower
   tail where [1 + tanh u] cancels. *)
let two_sqrt_2_over_pi = 1.5957691216057308

let gelu_approx_at x =
  rising
    (fun x ->
      let x3 = Nx.mul x (Nx.mul x x) in
      Nx.sigmoid
        (Nx.mul_s
           (Nx.add x (Nx.mul_s x3 (const x 0.044715)))
           (const x two_sqrt_2_over_pi)))
    x

let silu_at x = rising Nx.sigmoid x
let gelu x = Narrow.wide (Nx.dtype x) { f = (fun c -> gelu_at (Nx.cast c x)) }

let gelu_approx x =
  Narrow.wide (Nx.dtype x) { f = (fun c -> gelu_approx_at (Nx.cast c x)) }

let silu x = Narrow.wide (Nx.dtype x) { f = (fun c -> silu_at (Nx.cast c x)) }

(* [Nx.softplus] computes a narrow float at float32 and rounds once itself. *)
let softplus x = Nx.softplus x

(* Sampling masks *)

let last_axis ~fn logits =
  let shape = Nx.shape logits in
  let rank = Array.length shape in
  if rank = 0 then
    Printf.ksprintf invalid_arg "Fn.%s: logits must not be a scalar" fn;
  (Array.sub shape 0 (rank - 1), shape.(rank - 1))

(* A per-row parameter, of shape [||] or the logits' leading shape, as a column
   over the vocabulary axis. *)
let column ~fn ~lead param =
  let ps = Nx.shape param in
  if ps <> [||] && ps <> lead then
    Printf.ksprintf invalid_arg
      "Fn.%s: the parameter must be a scalar or have the logits' leading shape"
      fn;
  let one = Array.append lead [| 1 |] in
  if ps = [||] then
    Nx.broadcast_to one (Nx.reshape (Array.map (fun _ -> 1) one) param)
  else Nx.reshape one param

(* Entries below the threshold leave the distribution; ties at it stay. *)
let keep_from ~threshold logits =
  Nx.where
    (Nx.greater_equal logits threshold)
    logits
    (Nx.scalar_like logits Float.neg_infinity)

(* Both masks compare against a threshold read from the sorted values. The
   sorting permutation is never demanded: compiled, it takes a second sort over
   keys twice or four times as wide. *)
let sorted_desc logits = fst (Nx.sort ~descending:true ~axis:(-1) logits)

let keep_top_k ~k logits =
  let lead, vocab = last_axis ~fn:"keep_top_k" logits in
  let k = column ~fn:"keep_top_k" ~lead k in
  (* Clamped before the [- 1], which would wrap [Int64.min_int] to the top. *)
  let k = Nx.clamp ~min:1L ~max:(Int64.of_int vocab) k in
  let at = Nx.sub_s k 1L in
  let sorted = sorted_desc logits in
  keep_from ~threshold:(Nx.take_along_axis ~axis:(-1) at sorted) logits

let keep_top_p ~p logits =
  let lead, vocab = last_axis ~fn:"keep_top_p" logits in
  let p = column ~fn:"keep_top_p" ~lead p in
  let sorted = sorted_desc logits in
  let probs = Nx.softmax ~axes:[ -1 ] sorted in
  (* The mass strictly before each entry: an entry stays while that mass is
     below [p], so the fewest entries reaching [p] survive, and the first always
     does. *)
  let before = Nx.sub (Nx.cumsum ~axis:(-1) probs) probs in
  (* [p >= 1] keeps everything: a confident row's cumulative sum rounds to one
     before its tail, which the mass test alone would drop. *)
  let all = Nx.greater_equal p (Nx.ones_like p) in
  let kept = Nx.cast Nx.int64 (Nx.logical_or (Nx.less before p) all) in
  let count = Nx.sum ~axes:[ -1 ] ~keepdims:true kept in
  let at =
    Nx.clamp ~min:0L ~max:(Int64.of_int (vocab - 1)) (Nx.sub_s count 1L)
  in
  keep_from ~threshold:(Nx.take_along_axis ~axis:(-1) at sorted) logits
