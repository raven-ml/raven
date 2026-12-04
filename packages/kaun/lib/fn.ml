(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Every activation lowers to Nx operations with reverse- and forward-mode rules
   in Rune (add, mul, abs, exp, log, tanh, erf, sigmoid, where), so they all
   differentiate. *)

(* A float constant in [x]'s element type, for the [_s] scalar operations. *)
let const x v = Nx.Dtype.of_float (Nx.dtype x) v

(* Numbers in messages, to six significant digits and in the same text on every
   system: [%g] calls C's printf, which writes 5e+038 under mingw-w64. *)
let pp_number = Nx.Dtype.pp_value ~digits:6 Nx.float64

(* [x] where it is positive or NaN, and zero elsewhere, [-0.] included: there [x
   <= 0] is false. Selecting the zero gives the derivative [0] at [0]. *)
let relu x =
  let zero = Nx.scalar_like x (const x 0.0) in
  Nx.where (Nx.less_equal x zero) zero x

let leaky_relu ?(negative_slope = 0.01) x =
  Nx.where
    (Nx.greater_s x (const x 0.0))
    x
    (Nx.mul_s x (const x negative_slope))

(* The negative branch reads [x] only where it is selected, and [0] elsewhere:
   the unselected branch's cotangent is zero, and [expm1 x]'s derivative is
   infinite for large [x] (above about 88 at float32), so [0 * inf] would make
   the gradient NaN. The selected value has no kink at [0], where both [where]s
   pick the negative branch and the derivative is [alpha]. *)
let elu ?(alpha = 1.0) x =
  if not (alpha > 0. && Float.is_finite alpha) then
    Format.kasprintf invalid_arg
      "Fn.elu: alpha must be finite and positive, got %a" pp_number alpha;
  let zero = Nx.scalar_like x (const x 0.0) in
  let positive = Nx.greater x zero in
  let negative = Nx.expm1 (Nx.where positive zero x) in
  Nx.where positive x (Nx.mul_s negative (const x alpha))

let inv_sqrt2 = 0.7071067811865476
let sqrt_2_over_pi = 0.7978845608028654

let gelu x =
  let gauss_cdf =
    Nx.add_s (Nx.erf (Nx.mul_s x (const x inv_sqrt2))) (const x 1.0)
  in
  Nx.mul_s (Nx.mul x gauss_cdf) (const x 0.5)

let gelu_approx x =
  let x3 = Nx.mul x (Nx.mul x x) in
  let inner =
    Nx.mul_s
      (Nx.add x (Nx.mul_s x3 (const x 0.044715)))
      (const x sqrt_2_over_pi)
  in
  Nx.mul_s (Nx.mul x (Nx.add_s (Nx.tanh inner) (const x 1.0))) (const x 0.5)

let silu x = Nx.mul x (Nx.sigmoid x)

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
