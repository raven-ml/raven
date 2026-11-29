# Filtering images

A filter computes each pixel from its window, whose pixels the preamble
of [`Mynd.Filter`](../lib/mynd.mli) indexes by offset. The rules that
read past the border are in the section Reading outside the image of
[`Mynd`](../lib/mynd.mli). The filters below are made of
`Mynd.Filter.correlate`, `Mynd.Filter.windows` and
`Mynd.Filter.gaussian`: box blurs, unsharp masks, a constant other than
zero past the border, the Laplacian, rank, minimum and maximum filters,
the bilateral filter and the discrete Gaussian.

```ocaml {.run}
#require "mynd"
#require "nx"
#require "rune"
```

```ocaml {.run}
module Data = struct
  let img =
    Nx.create Nx.float64 [| 6; 8; 1 |]
      (Array.init 48 (fun k -> Float.of_int ((k * 29) mod 47) /. 46.))
end

open Data

let largest a = Array.fold_left (fun m v -> Float.max m (Float.abs v)) 0. a
let floats x = Nx.to_array (Nx.cast Nx.float64 x)
let distance a b = largest (floats (Nx.sub a b))
```

```output
module Data : sig val img : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t end
val largest : float array -> float = <fun>
val floats : ('a, 'b, 'c) Nx.t -> float array = <fun>
val distance : ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t -> float = <fun>
```

## Box blur

A box blur of extent `k` is the mean of a `k` by `k` window. Its weights
are a column of `1 / k` times a row of `1 / k`, so it is two calls of
`k` products a pixel each. Each call rounds once
([`Mynd.Filter.correlate`](../lib/mynd.mli)), so the two differ from one
call of `k²` products by rounding:

```ocaml {.run}
let box edge k x =
  let w = Nx.full Nx.float64 [| k; 1 |] (1. /. Float.of_int k) in
  Mynd.Filter.correlate ~edge (Nx.reshape [| 1; k |] w) (Mynd.Filter.correlate ~edge w x)
```

```output
val box :
  [< Nx.extension ] ->
  int ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

For a large `k`, running sums cost two subtractions a pixel at any
extent. The image is extended as the window reads it, summed along each
axis from a zero, and each window's sum is the difference of two running
sums `k` apart:

```ocaml {.run}
(* [cut ~axis lo hi x] is [x]'s elements [lo] to [hi - 1] along [axis]. *)
let cut ~axis lo hi x =
  Nx.slice (List.init (Nx.ndim x + axis) (fun _ -> Nx.A) @ [ Nx.R (lo, hi) ]) x

let window_sums ~axis k x =
  let n = Nx.dim axis x - k + 1 in
  let zero = Nx.zeros_like (cut ~axis 0 1 x) in
  let s = Nx.cumsum ~axis (Nx.concatenate ~axis [ zero; x ]) in
  Nx.sub (cut ~axis k (k + n) s) (cut ~axis 0 n s)

let box_sums edge k x =
  let x = Nx.extend ~axis:(-3) edge (k / 2, (k - 1) / 2) x in
  let x = Nx.extend ~axis:(-2) edge (k / 2, (k - 1) / 2) x in
  Nx.div_s (window_sums ~axis:(-2) k (window_sums ~axis:(-3) k x)) (Float.of_int (k * k))

let () = assert (distance (box `Replicate 5 img) (box_sums `Replicate 5 img) < 1e-12)
```

```output
val cut : axis:int -> int -> int -> ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t =
  <fun>
val window_sums : axis:int -> int -> ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t =
  <fun>
val box_sums :
  Nx.extension -> int -> (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t = <fun>
```

The running sums grow along the image, so their differences carry the
rounding of the largest of them. In float32, take the sums in float64.

A window of even extents is centred on its pixel's top-left corner (the
preamble of [`Mynd.Filter`](../lib/mynd.mli)). Weights with a row and a
column of zeros put before them centre it on the opposite corner, and
read one more row and column.

## Unsharp mask

An unsharp mask adds back `a` times the detail that a blur removes,
`x + a (x - blur x)`, which is `Nx.lerp (blur x) x (1 + a)`. A flat
region has no detail and stays flat:

```ocaml {.run}
let sharpen a x =
  let blur = Mynd.Filter.gaussian ~edge:`Symmetric_half ~radius:4 (Nx.scalar Nx.float64 1.2) x in
  Nx.lerp blur x (Nx.full_like x (1. +. a))

let () =
  let flat = Nx.full Nx.float64 [| 5; 5; 1 |] 0.3 in
  assert (distance (sharpen 0.8 flat) flat < 1e-15)
```

```output
val sharpen :
  float ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

## A constant past the border

`` `Zero `` reads zero past the border
(the section Reading outside the image of
[`Mynd`](../lib/mynd.mli)). To read a constant `v` there,
correlate the image less `v` and add back `v` times the weights' sum,
which a correlation of a constant image gives:

```ocaml {.run}
let correlate_with_fill v k x =
  let s = Nx.item [] (Nx.sum k) in
  Nx.add_s (Mynd.Filter.correlate ~edge:`Zero k (Nx.sub_s x v)) (v *. s)

let () =
  let k = Nx.full Nx.float64 [| 3; 3 |] (1. /. 9.) in
  let flat = Nx.full Nx.float64 [| 4; 4; 1 |] 0.7 in
  assert (distance (correlate_with_fill 0.7 k flat) flat < 1e-15)
```

```output
val correlate_with_fill :
  float ->
  (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t =
  <fun>
```

## Laplacian

The Laplacian `∂²/∂x² + ∂²/∂y²` of a smooth image is approximated by its
second differences, the weights below. On `x² + y²` it is `4`, exactly,
at every pixel whose window lies inside the image:

```ocaml {.run}
let laplacian edge x =
  let w = Nx.create Nx.float64 [| 3; 3 |] [| 0.; 1.; 0.; 1.; -4.; 1.; 0.; 1.; 0. |] in
  Mynd.Filter.correlate ~edge w x

let () =
  let bowl = Nx.init Nx.float64 [| 6; 7; 1 |] (fun i -> Float.of_int ((i.(0) * i.(0)) + (i.(1) * i.(1)))) in
  let l = laplacian `Replicate bowl in
  let inside = Nx.slice [ Nx.R (1, 5); Nx.R (1, 6) ] l in
  assert (distance inside (Nx.full_like inside 4.) = 0.)
```

```output
val laplacian :
  [< Nx.extension ] ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

Second differences amplify noise. Blurring first, by
`Mynd.Filter.gaussian`, gives the Laplacian of the Gaussian.

## Rank, minimum and maximum filters

[`Mynd.Filter.windows`](../lib/mynd.mli) gives each pixel's window as
two trailing axes. Any reduction over them is a filter, such as the
rank `r` of each window sorted, its least element or its greatest. Rank
`(n - 1) / 2` of a window of `n` offsets is the lower median
([`Mynd.Filter.median`](../lib/mynd.mli)), which `median` computes in
less memory.

```ocaml {.run}
let rank edge (kh, kw) r x =
  let w = Mynd.Filter.windows ~edge (kh, kw) x in
  let s = Nx.shape w in
  let flat = Nx.reshape (Array.append (Array.sub s 0 (Array.length s - 2)) [| kh * kw |]) w in
  let sorted, _ = Nx.sort ~axis:(-1) flat in
  Nx.slice [ Nx.A; Nx.A; Nx.A; Nx.I r ] sorted

let minimum edge size x = Nx.min ~axes:[ -2; -1 ] (Mynd.Filter.windows ~edge size x)
let maximum edge size x = Nx.max ~axes:[ -2; -1 ] (Mynd.Filter.windows ~edge size x)

let () =
  assert (distance (rank `Periodic (3, 3) 4 img) (Mynd.Filter.median ~edge:`Periodic (3, 3) img) = 0.);
  assert (distance (rank `Replicate (3, 3) 0 img) (minimum `Replicate (3, 3) img) = 0.)
```

```output
val rank :
  [< Mynd.extension ] ->
  int * int -> int -> ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t = <fun>
val minimum :
  [< Mynd.extension ] -> int * int -> ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t =
  <fun>
val maximum :
  [< Mynd.extension ] -> int * int -> ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t =
  <fun>
```

Sorting stores `kh kw` elements a pixel, and the minimum and maximum read
that many ([`Mynd.Filter.windows`](../lib/mynd.mli)). A NaN in a window
makes its minimum and maximum NaN, and the sort puts NaN after every
number, so a rank is NaN only past the window's numbers (`Nx.min`,
`Nx.max` and the section Order and counted lengths of
[`nx.mli`](../../../packages/nx/lib/nx.mli)).

## Bilateral filter

A bilateral filter averages a pixel's window with weights that fall with
distance in the image and with difference in colour, so it smooths
regions and keeps their edges. The colour difference is one Euclidean
distance across the channels, so the channels of a pixel share their
weights and no colour bleeds across an edge into another channel.

```ocaml {.run}
let bilateral edge ~radius ~space ~range x =
  let k = (2 * radius) + 1 in
  let w = Mynd.Filter.windows ~edge (k, k) x in
  let centre = Nx.unsqueeze ~axes:[ -2; -1 ] x in
  let d2 = Nx.sum ~axes:[ -3 ] ~keepdims:true (Nx.square (Nx.sub w centre)) in
  let spatial =
    Nx.init Nx.float64 [| k; k |] (fun i ->
        let dy = Float.of_int (i.(0) - radius) and dx = Float.of_int (i.(1) - radius) in
        Float.exp (-.((dx *. dx) +. (dy *. dy)) /. (2. *. space *. space)))
  in
  let weight = Nx.mul spatial (Nx.exp (Nx.div_s d2 (-2. *. range *. range))) in
  Nx.div (Nx.sum ~axes:[ -2; -1 ] (Nx.mul weight w)) (Nx.sum ~axes:[ -2; -1 ] weight)
```

```output
val bilateral :
  [< Mynd.extension ] ->
  radius:int ->
  space:float ->
  range:float ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

With an infinite range every colour weighs alike, and the filter is the
Gaussian blur of the same deviation:

```ocaml {.run}
let () =
  let b = bilateral `Replicate ~radius:3 ~space:1.1 ~range:Float.infinity img in
  let g = Mynd.Filter.gaussian ~edge:`Replicate ~radius:3 (Nx.scalar Nx.float64 1.1) img in
  assert (distance b g < 1e-12)
```

## The discrete Gaussian

[`Mynd.Filter.gaussian`](../lib/mynd.mli) samples the Gaussian at the
pixels. Below a deviation of about one pixel those samples blur less
than the deviation states ([`Mynd.Filter.gaussian`](../lib/mynd.mli)).
Scale space,
the family of an image's blurs by every deviation, needs another kernel,
Lindeberg's discrete analogue of the Gaussian. Its blurs compose, so a
blur by `σ₁` then by `σ₂` is the blur by `√(σ₁² + σ₂²)`, and its
variance is `σ²` at every deviation.

Its transform is `e^(σ² (cos θ - 1))` at each frequency `θ`. Its
weights on `2r + 1` pixels follow by an inverse discrete Fourier
transform at `M = 2r + 1` frequencies, which folds the tails past `r`
back onto those weights, so they sum to `1` exactly. The deviation is
data, so the weights are differentiable in it, and their variance `σ²`
has derivative `2σ`.

```ocaml {.run}
let discrete ~radius sigma =
  let m = (2 * radius) + 1 in
  let theta j = 2. *. Float.pi *. Float.of_int j /. Float.of_int m in
  let cosines =
    Nx.init Nx.float64 [| m; m |] (fun i ->
        Float.cos (Float.of_int (i.(0) - radius) *. theta i.(1)) /. Float.of_int m)
  in
  let c = Nx.init Nx.float64 [| m |] (fun i -> Float.cos (theta i.(0)) -. 1.) in
  let spectrum = Nx.exp (Nx.mul (Nx.square (Nx.unsqueeze ~axes:[ -1 ] sigma)) c) in
  Nx.matmul spectrum (Nx.transpose cosines)

let discrete_blur edge ~radius sigma x =
  let g = discrete ~radius sigma in
  Mynd.Filter.correlate ~edge (Nx.unsqueeze ~axes:[ -1 ] g)
    (Mynd.Filter.correlate ~edge (Nx.unsqueeze ~axes:[ -2 ] g) x)

let () =
  let g = discrete ~radius:12 (Nx.scalar Nx.float64 1.5) in
  let n = Nx.init Nx.float64 [| 25 |] (fun i -> Float.of_int (i.(0) - 12)) in
  assert (Float.abs (Nx.item [] (Nx.sum g) -. 1.) < 1e-12);
  assert (Float.abs (Nx.item [] (Nx.sum (Nx.mul g (Nx.square n))) -. 2.25) < 1e-8);
  let impulse = floats (discrete ~radius:2 (Nx.scalar Nx.float64 0.)) in
  assert (largest (Array.mapi (fun i v -> if i = 2 then v -. 1. else v) impulse) < 1e-15);
  let variance s = Nx.sum (Nx.mul (discrete ~radius:12 s) (Nx.square n)) in
  let d = Rune.grad' variance (Nx.scalar Nx.float64 1.5) in
  assert (Float.abs (Nx.item [] d -. 3.) < 1e-6);
  let b = discrete_blur `Replicate ~radius:3 (Nx.scalar Nx.float64 0.8) img in
  assert (Nx.shape b = Nx.shape img)
```

```output
val discrete :
  radius:int ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val discrete_blur :
  [< Nx.extension ] ->
  radius:int ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

The weights past `r` fold back onto those within it, so the radius must
hold the kernel's tails, as for the sampled Gaussian.

## A deviation for each image

Deviations are paired with the images (the preamble of
[`Mynd.Filter`](../lib/mynd.mli)), so an augmentation that draws a
deviation for each image, here uniformly from `(0.1, 2)`, blurs the
batch in one call:

```ocaml {.run}
let () =
  let batch = Nx.broadcast_to [| 4; 6; 8; 1 |] img in
  let sigmas = Nx.create Nx.float64 [| 4 |] (Array.init 4 (fun _ -> 0.1 +. Random.float 1.9)) in
  let blurred = Mynd.Filter.gaussian ~edge:`Symmetric_whole ~radius:4 sigmas batch in
  assert (Nx.shape blurred = [| 4; 6; 8; 1 |])
```

A small deviation blurs little. Below `0.3` a neighbour one pixel away
weighs under `e^(-1/2σ²)`, `0.39 %`, of the centre, and the two passes
give all the neighbours together under `1.55 %` of a pixel's result. So
the blur moves a pixel of an 8-bit image by under 4 levels.

<!-- quill 8fccc2214b21952b7abd6bc916707274 -->
