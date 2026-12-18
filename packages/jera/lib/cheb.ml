(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type extension = Bounded | Hold | Polynomial

type ('v, 'b, 'd) series = {
  s : ('v, 'd) Nx.Ptree.t;
  breaks : (float, 'b, 'd) Nx.t;
  coefficients : 'v;
  extension : extension;
}

(* u = 2 (x − lo) / (hi − lo) − 1. Double before dividing so small fractions
   survive rounding and the reverse pass divides before doubling. When doubling
   may overflow, halve the divisor instead. When a difference itself may
   overflow or saturate, halve all three points first. *)
let coordinate e lo hi x =
  let width = Nx.sub hi lo and offset = Nx.sub x lo in
  let span =
    match e with
    | Bounded | Hold -> width
    | Polynomial -> Nx.maximum width (Nx.abs offset)
  in
  let limit = Num.huge (Nx.dtype x) in
  let small = Nx.less_equal_s span (0.5 *. limit) in
  let fits = Nx.less_s span limit in
  let start = Nx.mul_s lo 0.5 in
  let distance y d = Nx.where fits d (Nx.sub (Nx.mul_s y 0.5) start) in
  let num = Nx.where small (Nx.mul_s offset 2.) (distance x offset) in
  let den = Nx.where small width (Nx.mul_s (distance hi width) 0.5) in
  Nx.sub_s (Nx.div num den) 1.

let locate fn e breaks x =
  let n = Nx.dim 0 breaks - 1 in
  let first = Nx.get [ 0 ] breaks and last = Nx.get [ n ] breaks in
  (* A point is in the domain if it is NaN, which evaluates to NaN, or finite
     and, unless the series is extended, between the ends. An infinite point has
     no piece under any extension. *)
  let within =
    match e with
    | Bounded ->
        Nx.logical_and (Nx.greater_equal x first) (Nx.less_equal x last)
    | Hold | Polynomial -> Nx.ones_like (Nx.isnan x)
  in
  let inside =
    Nx.logical_or (Nx.isnan x) (Nx.logical_and (Nx.isfinite x) within)
  in
  Nx.check
    Nx.Ptree.(pair tensor (pair tensor tensor))
    inside
    (x, (first, last))
    (fun i (x, (first, last)) ->
      Invalid_argument
        (if Float.is_finite (Nx.item [] x) then
           Printf.sprintf
             "%s: the point at [%d] is %s, outside the domain [%s, %s]" fn i.(0)
             (Num.item x) (Num.item first) (Num.item last)
         else
           Printf.sprintf "%s: the point at [%d] is %s, which no piece holds" fn
             i.(0) (Num.item x)));
  (* The piece is the one at the point clamped to the domain: the last of
     positive width ending at it, or at the first break the first of positive
     width starting there. Empty pieces, of zero width, hold no point. The
     coordinate comes from the point itself, so [Polynomial] continues the end
     pieces' series. *)
  let inside = Nx.minimum (Nx.maximum x first) last in
  let before = Nx.searchsorted ~side:`Left breaks inside in
  let i =
    Nx.where (Nx.equal_s before 0L)
      (Nx.sub_s (Nx.searchsorted ~side:`Right breaks inside) 1L)
      (Nx.sub_s before 1L)
  in
  let i = Nx.clamp ~min:0L ~max:(Int64.of_int (n - 1)) i in
  let x = match e with Hold -> inside | Bounded | Polynomial -> x in
  let lo = Nx.take i breaks and hi = Nx.take (Nx.add_s i 1L) breaks in
  (i, coordinate e lo hi x)

let nodes n =
  if n = 0 then [| 0. |]
  else
    (* sin is odd and exact at 0, so the points are symmetric. *)
    Array.init (n + 1) (fun j ->
        Float.sin (Float.pi *. float ((2 * j) - n) /. float (2 * n)))

(* Add before halving to keep cancellation exact. At the dtype's limit halve
   first, since the sum may have saturated or overflowed. Both halves of a
   finite interval have finite width. *)
let midpoint a b =
  let sum = Nx.add a b in
  Nx.where
    (Nx.less_s (Nx.abs sum) (Num.huge (Nx.dtype sum)))
    (Nx.mul_s sum 0.5)
    (Nx.add (Nx.mul_s a 0.5) (Nx.mul_s b 0.5))

let interpolate a b =
  let mid = midpoint a b in
  fun w ->
    let near = Nx.where (Nx.less_s w 0.5) a b in
    Nx.lerp near mid (Nx.mul_s (Nx.minimum w (Nx.rsub_s 1. w)) 2.)

let points ~degree ~like =
  let u = Num.constant (Nx.beside like) (Nx.dtype like) (nodes degree) in
  let left = Nx.less_s u 0. and distance = Nx.abs u in
  fun lo hi ->
    let column = Nx.reshape [| Nx.dim 0 lo; 1 |] in
    let ends = Nx.where left (column lo) (column hi) in
    Nx.lerp (column (midpoint lo hi)) ends distance

let uniform ~degree ~pieces ~like =
  let s =
    Num.constant (Nx.beside like) (Nx.dtype like)
      (Array.init (pieces + 1) (fun k -> float k /. float pieces))
  in
  let points = points ~degree ~like in
  fun a b ->
    let breaks = interpolate a b s in
    let lo = Nx.slice [ Nx.R (0, pieces) ] breaks
    and hi = Nx.slice [ Nx.R (1, pieces + 1) ] breaks in
    (breaks, points lo hi)

(* [m] of [r] rows applied along axis 1 of [c] of shape [[p; k] @ rest]. *)
let along m c =
  let shape = Nx.shape c in
  let rest = Array.sub shape 2 (Array.length shape - 2) in
  let r = Array.length m and k = shape.(1) in
  let m =
    Nx.place (Nx.beside c)
      (Nx.create (Nx.dtype c) [| r; k |] (Array.concat (Array.to_list m)))
  in
  let flat = Nx.reshape [| shape.(0); k; Array.fold_left ( * ) 1 rest |] c in
  Nx.reshape (Array.concat [ [| shape.(0); r |]; rest ]) (Nx.matmul m flat)

(* [w] of shape [[p]] reshaped to broadcast against [[p; k] @ rest]. *)
let per_piece c w =
  Nx.reshape (Array.append [| Nx.dim 0 w |] (Array.make (Nx.ndim c - 1) 1)) w

(* c_k = (2/n) Σ''_j f_j T_k(x_j), with x_j = −cos(πj/n) and the terms of the
   first and last node halved, then c_0 and c_n halved. *)
let fit v =
  let n = Nx.dim 1 v - 1 in
  if n = 0 then v
  else
    let half i = if i = 0 || i = n then 0.5 else 1. in
    let m =
      Array.init (n + 1) (fun k ->
          Array.init (n + 1) (fun j ->
              let cos =
                Float.cos (Float.pi *. float (k * (n - j)) /. float n)
              in
              2. /. float n *. half j *. half k *. cos))
    in
    along m v

(* On [−1, 1]: c3 = (d0 + d1 − (y1 − y0)) / 16, c2 = (d1 − d0) / 8, c1 = (y1 −
   y0) / 2 − c3 and c0 = (y0 + y1) / 2 − c2, from the cubic's monomial form and
   u² = (T0 + T2) / 2, u³ = (3 T1 + T3) / 4. *)
let hermite y0 y1 d0 d1 =
  let open Nx in
  let dy = sub y1 y0 in
  let c3 = div_s (sub (add d0 d1) dy) 16. in
  let c2 = div_s (sub d1 d0) 8. in
  let c1 = sub (div_s dy 2.) c3 in
  let c0 = sub (div_s (add y0 y1) 2.) c2 in
  stack ~axis:1 [ c0; c1; c2; c3 ]

let clenshaw u g =
  let n = Nx.dim 1 g - 1 in
  let g = Nx.moveaxis 1 0 g in
  let u =
    Nx.reshape (Array.append [| Nx.dim 0 u |] (Array.make (Nx.ndim g - 2) 1)) u
  in
  let c k = Nx.get [ k ] g in
  if n = 0 then c 0
  else
    let two_u = Nx.mul_s u 2. in
    (* b_k = c_k + 2u b_(k+1) − b_(k+2), and the value c_0 + u b_1 − b_2. *)
    let rec go k b1 b2 =
      if k = 0 then
        let v = Nx.add (c 0) (Nx.mul u b1) in
        Option.fold ~none:v ~some:(Nx.sub v) b2
      else
        let b = Nx.add (c k) (Nx.mul two_u b1) in
        let b = Option.fold ~none:b ~some:(Nx.sub b) b2 in
        go (k - 1) b (Some b1)
    in
    go (n - 1) (c n) None

(* The half-width dx/du is the midpoint of −lo and hi even when hi − lo
   overflows. Keep the full width when halving would lose a bit. *)
let transform op breaks m c =
  let compute dtype =
    let b = Nx.cast dtype breaks in
    let n = Nx.dim 0 b - 1 in
    let lo = Nx.slice [ Nx.R (0, n) ] b
    and hi = Nx.slice [ Nx.R (1, n + 1) ] b in
    let w = per_piece c (Nx.sub hi lo)
    and half = per_piece c (midpoint (Nx.neg lo) hi) in
    let empty = per_piece c (Nx.equal lo hi) in
    let c = Nx.cast dtype c in
    let y = along m c in
    match op with
    | `Derivative ->
        (* Use the factor 2/w where its derivative −2/w² fits. Beyond those
           limits differentiate the quotient directly, doubling the numerator
           for tiny widths and halving the denominator for large ones. A
           derivative below half the smallest subnormal rounds to 0. *)
        let min_subnormal = Num.tiny dtype *. Num.eps dtype in
        let narrow = Nx.less_s w (Float.sqrt (2. /. Num.huge dtype)) in
        let wide = Nx.greater_equal_s w (2. /. Float.sqrt min_subnormal) in
        let one = Nx.ones_like w and two = Nx.full_like w 2. in
        let span = Nx.where narrow one (Nx.where wide two w) in
        let dx = Nx.where narrow w (Nx.where wide half one) in
        let y = Nx.where empty (Nx.zeros_like y) y in
        Nx.div (Nx.mul y (Nx.div two span)) (Nx.where empty one dx)
    | `Integral ->
        (* A zero width cancels finite coefficients and carries their tangent as
           the break moves. Discard only those that would give 0 × NaN or 0 ×
           infinity and spoil the integral on every following piece. *)
        let discard = Nx.logical_and empty (Nx.logical_not (Nx.isfinite y)) in
        let y = Nx.where discard (Nx.zeros_like y) y in
        let small = Nx.less_s w (2. *. Num.tiny dtype) in
        let dx = Nx.where small w half in
        Nx.mul (Nx.where small (Nx.mul_s y 0.5) y) dx
  in
  if Num.bits (Nx.dtype breaks) = 64 || Num.bits (Nx.dtype c) = 64 then
    Nx.cast (Nx.dtype c) (compute Nx.float64)
  else Nx.cast (Nx.dtype c) (compute Nx.float32)

(* d/du of Σ c_j T_j is Σ_k c'_k T_k with c'_k = (2 / (1 + δ_k0)) Σ_(j > k, j −
   k odd) j c_j, and d/dx = (2 / w) d/du. *)
let derivative breaks c =
  let n = Nx.dim 1 c - 1 in
  if n = 0 then Nx.zeros_like c
  else
    let m =
      Array.init n (fun k ->
          Array.init (n + 1) (fun j ->
              if j > k && (j - k) mod 2 = 1 then
                float (2 * j) /. if k = 0 then 2. else 1.
              else 0.))
    in
    transform `Derivative breaks m c

(* ∫T_0 = T_1, ∫T_1 = T_2 / 4 and ∫T_k = T_(k+1) / 2(k+1) − T_(k−1) / 2(k−1), up
   to constants, and dx = (w / 2) du. Each piece's constant then makes the
   antiderivative continuous and zero at the first break. *)
let integral breaks c =
  let n = Nx.dim 1 c - 1 in
  let m = Array.make_matrix (n + 2) (n + 1) 0. in
  m.(1).(0) <- 1.;
  for k = 1 to n do
    m.(k + 1).(k) <- m.(k + 1).(k) +. (1. /. float (2 * (k + 1)));
    if k >= 2 then m.(k - 1).(k) <- m.(k - 1).(k) -. (1. /. float (2 * (k - 1)))
  done;
  let c = transform `Integral breaks m c in
  let sign k = if k mod 2 = 0 then 1. else -1. in
  let left = along [| Array.init (n + 2) sign |] c in
  let right = along [| Array.make (n + 2) 1. |] c in
  let pieces = Nx.dim 0 c in
  let gain = Nx.sub right left in
  let start =
    Nx.concatenate ~axis:0
      [
        Nx.zeros_like (Nx.slice [ Nx.R (0, 1) ] gain);
        Nx.cumsum ~axis:0 (Nx.slice [ Nx.R (0, pieces - 1) ] gain);
      ]
  in
  let c0 =
    Nx.add (Nx.slice [ Nx.R (0, pieces); Nx.R (0, 1) ] c) (Nx.sub start left)
  in
  Nx.concatenate ~axis:1
    [ c0; Nx.slice [ Nx.R (0, pieces); Nx.R (1, n + 2) ] c ]
