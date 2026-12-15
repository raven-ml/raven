(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Reductions, scans and contractions as tolk nodes.

    Each function takes nodes as {!Lower_arith} holds elements and computes what
    {!Nx_kernel.type-reduction}, {!Nx_kernel.S.scan} and {!Nx_kernel.S.contract}
    state, within the bounds below. These bounds implement the reduction rows of
    {!Rune.section-numerics}.

    A float result computes in its {e accumulator}, which is the carrier
    ({!Nx_kernel.carrier}) of a reduction or a scan and [acc] of a contraction.
    [u] is the accumulator's unit roundoff, its parts' for a complex one, and
    [γ(k) = k u / (1 - k u)] and [β(n) = ⌈5 min(n, 256) / 4⌉ + ⌈n / 128⌉], as
    {!Nx_kernel.section-bounds} defines them. Each bound holds barring overflow
    and underflow, before the rounding into the destination, which adds its
    own.

    tolk adds at most 256 terms of a float sum, a tensor core's products
    counted, into one running sum before adding that sum into another, in
    order. Two kinds of sum keep one running sum: a sum over a range whose
    trip count is not a constant, as one read from memory (a gate that runs
    a range's trips or none counts them), and, on a GPU, any sum whose
    accumulators pass 320 bytes a thread, [float32] past 80 accumulators
    and [float64] past 40, a staged tensor core's tile among them. Their
    bounds are a single chain's: those stated here with [n - 1] in place of
    [β(n)] and [2K + 1] in place of [β(K)].

    {1:monoids Monoids and Arg}

    - {b Extremes} give nx's bits except at a NaN. They order [-0] below [+0],
      and complex numbers by real part, then imaginary part. On booleans they
      are any and all.
    - {b Integer sums and products} wrap and are exact.
    - {b Float sums and products} add or multiply their terms in the accumulator
      in an association tolk chooses. A sum of a reduction's [n] terms is
      within [γ(β(n)) Σ|x|] of the exact one, a sum of the [n] terms up to a
      scan's result with its carry within [γ(n - 1) Σ|x|], and a product within
      a relative [γ(n - 1)]. A sum whose
      terms are all [-0] is [+0], except a scan's result with a carry, which is
      [-0] where the carry and every term up to it are [-0]. The sum of no term
      is [+0] and the product [1]. A complex sum adds each part as a float sum.
    - {b Arg} gives the extreme's position exactly, that of the first NaN term
      where the extreme is a NaN.
    - {b NaNs}: a sum, a product or an extreme with a NaN term is a NaN with an
      unspecified sign and payload, and a complex extreme then has two NaN
      parts.

    {1:bounds Logsumexp and Moments}

    Their special values are {!Nx_kernel.type-reduction}'s: a [Logsumexp] is
    [-∞] for no term or terms all [-∞], [+∞] where a term is [+∞] and none
    is a NaN, and a NaN where a term is one; [Moments] are NaNs for no term
    or a NaN term, and with an infinite term and no NaN the mean is the sum
    of the infinities and the variance a NaN. A variance is never negative.

    Their bounds are to first order in [u]. [E] and [L] are the bounds in ulps
    of [Exp] and [Log], nx's own, since {!Lower_real} computes both by nx's
    sequence, and an error of [n] ulps counts as a
    relative error of [(2n + 1) u] from the exact result. [M] is the mean of the
    terms' magnitudes. A reduction of [n] terms:

    {t
      | result | bound |
      |:--|:--|
      | [Logsumexp] [r] | [(1.37 β + 2E + 1 + (2L + 1) ln n) u + u|r|] |
      | mean [μ] | [B = (β + 2) u M] |
      | variance [V] | [(β + 5) u V + 2 (β + 1) u B √V + 3 (β + 3) u B²] | }

    with [β = β(n)].

    A [Logsumexp] or [Moments] scan combines its terms by the odd/even network
    ({!Nx_kernel.section-network}). The scan's output at index [i], of
    [N = i + 1] terms, passes through at most [D = max 0 (2⌈log₂ N⌉ - 1)] of its
    combinations. [R] is the range of the terms. Where [N] is exact in the
    carrier:

    {t
      | result | bound |
      |:--|:--|
      | [Logsumexp] [r] | [((2E + 3) D + (2L + 2) ln N) u + u|r|] |
      | mean [μ]        | [(4 D + 1) u R + u|μ|]                  |
      | variance [V]    | [(7 D + 1) u V + (4 D² - 2 D) u R √V]   |
    } *)

open Tolk

(** {1:reductions Reductions and scans} *)

val reduce :
  Nx_kernel.reduction ->
  int list ->
  src:Nx_array.Dtype.any ->
  Nx_array.Dtype.any ->
  Ops.t ->
  Ops.t list
(** [reduce r axes ~src dt x] is the reduction [r] of the node [x], a value of
    [src], along [axes], in [src]'s carrier ({!Nx_kernel.carrier}) and rounded
    once to [dt], as {!Nx_kernel.S.reduce}'s destinations: one node, or the
    mean then the variance for [Moments], or the extreme then its [int64]
    position for [Arg]. Each drops [axes].

    Raises {!Lower_arith.Unlowered} for a complex [Prod]. *)

val scan :
  Nx_kernel.reduction ->
  int ->
  carry:Ops.t option ->
  src:Nx_array.Dtype.any ->
  Nx_array.Dtype.any ->
  Ops.t ->
  Ops.t list
(** [scan r axis ~carry ~src dt x] is the inclusive running reduction [r] of the
    node [x], a value of [src], along [axis], in [src]'s carrier and rounded
    once to [dt], its nodes as {!reduce}'s, each of [x]'s shape. With [Some c],
    each slice starts from its element of [c], a value of the carrier of extent
    [1] along [axis]. Only a [Monoid] uses a carry; another [r] ignores it. A
    slice of [n] terms takes [O(n)] work, in about [2 log₁₆ n] kernels for a
    [Monoid] and [2 log₂ n] for a [Logsumexp] or [Moments].

    Raises {!Lower_arith.Unlowered} for a complex [Prod], and a [complex128]
    [Max], [Min] or [Arg]. *)

(** {1:contractions Contractions}

    A contraction stores each operand into [acc] and, where the operand has a
    block scale ({!type-scale}), multiplies each element by its block's scale
    read into [acc]. It sums the products from [+0] in [acc], then adds
    [init], and rounds the sum once to [out]. An integer [acc] wraps and is
    exact. A float32 contraction of integer codes whose [Value] scale runs
    along its first contracted axes with a narrow float of a type that holds
    every code, where {!Tolk.Heuristic.core_fits} holds of the product's
    factors in its order, the codes the decoded one, sums the products
    along its last contracted axis, multiplies each partial sum by its
    block's scale, then sums the blocks: a tensor core multiplies only its
    narrow operands.

    A float [acc]'s result [r] of [K] products is within
    [u|r| + (1 + u) γ(β(K) + s) Σ|a||b|] of the exact [r], where [s] is the
    number of scaled operands, and the [u|r|] term is [0] without [init]:
    {!Nx.contract}'s bound where [s] is [0]. On a tensor core of [float32]
    operands, as Apple's GPUs have, a product may round as well as the sum, and
    [β(K) + 1 + s] stands in place of [β(K) + s]. A complex [acc]'s real part is
    within [u|r| + (1 + u) γ(β(K)) Σ(|ar br| + |ai bi|)] of the exact one, and
    its imaginary part within [u|r| + (1 + u) γ(β(K)) Σ(|ar bi| + |ai br|)], [r]
    that part. Since
    [(|ar br| + |ai bi|){^2} + (|ar bi| + |ai br|){^2} <= 2 |a|{^2} |b|{^2}], a
    complex result is within {!Nx.contract}'s bound in modulus. *)

(** The type for a contraction operand's block scale ({!Nx_kernel.type-scale}):
    the node of an array of its rank whose extents divide the operand's. *)
type scale =
  | Exponent of Ops.t
      (** A [uint8] node of codes. Code [e] scales its block by [2{^e - 127}],
          and [255] makes it NaN. *)
  | Value of Nx_array.Dtype.any * Ops.t
      (** A node of that dtype. Each scale is read into [acc] before it
          multiplies its block. *)

(** The type for a contraction operand: its dtype, its node and its scale. *)
type operand = {
  dtype : Nx_array.Dtype.any;
  node : Ops.t;
  scale : scale option;
}

val launch : Tolk.Renderer.t -> int
(** [launch r] is what a launch on [r]'s target costs, in comparisons: those a
    kernel there makes in its time. [2{^16}] times a GPU's units, one where
    it states none, and [2{^10}] on the host. *)

val budget : Tolk.Renderer.t -> int
(** [budget r] is the comparisons a kernel on [r]'s target makes in place of
    the launches of a scan or a search that compute the same integers:
    [2{^16}] times [r]'s units, or [2{^16}] where it states none. *)

val contract :
  renderer:Tolk.Renderer.t Lazy.t ->
  batch:(int * int) iarray ->
  contracting:(int * int) iarray ->
  segments:Ops.t Nx_kernel.segments option ->
  acc:Nx_array.Dtype.any ->
  out:Nx_array.Dtype.any ->
  operand ->
  operand ->
  Ops.t option ->
  Ops.t
(** [contract ~renderer ~batch ~contracting ~segments ~acc ~out a b init] is
    the contraction of [a] with [b] by the pairs [batch] and [contracting], as
    {!Nx_kernel.S.contract} states, in the form the section above states for
    [renderer]'s tensor cores. [init], where present, must be a value of
    [out]. Each group of [segments], by a node of [int64] ids, is as
    {!Nx_kernel.type-segments} states. An output without products is [init] in
    [acc], rounded to [out], or [+0].

    Of the segmented forms, a [Rows] output's [K] in the bounds above is the
    contracted extent, and a [Contracting] output's [K] counts its group's
    indices alone. The other indices add exact zeros, which can change only a
    zero result's sign.

    A [Rows] contraction of [n] rows over [g] groups contracts each row with
    its own group's slice of [b] alone. Where [n < g], or [g] is [0] or more
    than a slice's elements, each row loads its slice at its id, the
    products of the contraction of one slice, in one kernel. Otherwise it
    routes the rows by counting, in work [n g] and [S ⌈log2 (n + 1)⌉] or,
    within {!budget}, [n² + S n], into [S = B c] slots of blocks of [c]
    rows of one group, [B = m + ⌊(n - m) / c⌋] for [m = min n g]: each block
    loads its group's slice, the rows enter at their slots, and each row
    reads its slot's stored output.

    [c] follows the fewest rows [r] a tensor core takes of a block of stored
    slices, {!Tolk.Heuristic.core_rows} on [renderer] of the dtype both operands
    enter a core in, accumulated in [acc], [b]'s one free extent past 1 as the
    outputs and [b]'s last contracted extent, past 0, as the block, both factors
    asked as stored ([~decoded:(false, false)]) whether or not [b] is scaled.
    That dtype is bfloat16 for unscaled bfloat16 rows against [float4_e2m1fn]
    codes of an [Exponent] scale into [float32], or an unscaled pair's shared
    dtype; for other operands no core takes a block. Where a core takes one, [c]
    is 4 while [n <= 2 g] and an operand is scaled, else [r] while [3 n < r g],
    else the greater of [r] and 64. Where none does, [c] is 4 below 5 rows a
    group on average; from 5, 8 on the host, and elsewhere 8 below 32 and 16
    from 32.

    A row's sum runs over the contracted extent in the kernel's order
    whatever its slot, and the form is chosen from the shapes, the dtypes,
    [renderer] and the tensor-core settings {!Tolk.Heuristic.core_rows}
    reads, so a row's bits are a function of those, its row and its group's
    slice; with [b]'s groups cut over devices, [g] is each device's, so the
    order follows the count of groups.

    A [Contracting] contraction of [g] groups over a pair of [n] indices
    routes the indices as [Rows] does and cuts each group into blocks of [c]
    indices from its first: at most [B] blocks, [B c] products for each
    index of the other axes into [B] partial results stored apart, and
    [g ⌈n / c⌉] loads of them, each group summing its own blocks from its
    first. [c] is [⌈n / g⌉] or [⌈√(n - g)⌉], with [B = g + ⌊(n - g) / c⌋],
    where that takes fewer products and sums than [g n]. Otherwise [c] is
    [n] and each group takes one block: [g n] products. A group's bits so do
    not depend on the other groups' counts.

    Raises {!Lower_arith.Unlowered} for a scale with an [acc] other than
    [float32] or [float64]. *)
