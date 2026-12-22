(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels of {!Nx_kernel.S} for NVIDIA GPUs.

    [computes_on d] is [true] iff [d]'s processor ({!Rig.arch}) is ["sm_89"] and
    this library's GPU functions load on [d]. The first call for [d], of
    [computes_on] or of a kernel, loads them, and a load that fails answers
    [false] from [computes_on] and [Declined] from a kernel, as every later call
    does. [computes_on d] raises {!Rig.Lost} if [d] is lost.

    {b Calls.} Kernels claim through {!Nx_array.door} until their work is
    submitted, and answer [Done] once it is on [d]'s timeline. On a lost [d]
    they raise {!Rig.Lost}, as the door does. Several domains may call the
    kernels concurrently.

    {b Results.} A kernel computes a kind of {!Nx_kernel.Prog} with the bits of
    the function of its name in [nx_kinds.h], but for a NaN's sign and payload,
    which are unspecified. Subnormal operands and results are kept.

    {b Memory.} Beside its arrays, a call takes memory on [d], of the sizes its
    section states: {e workspace} for its temporaries, and {e tickets}, which
    are zeroed 32-bit words. It raises {!Rig.Out_of_memory} where [d] lacks that
    memory. For later calls, [d] keeps at most 192 MiB: 64 MiB of workspace, 64
    MiB of tickets and 64 MiB of the transforms' plans
    ({!section-transforms_memory}). A call that needs more takes buffers of its
    own, which return to [d] once its work is done. Kept memory that a later
    call replaces returns once collected ({!Rig.section-reclaim}), since another
    domain's call may still use it.

    A call allocates {e words} on the OCaml heap. Their number is bounded
    whatever its operands' extents, but where its section says that it grows
    with them. It keeps none but those of what [d] keeps for later calls: the
    transforms' plans, and at most 64 submissions ({!Rig.Submission}) for each
    GPU function that starts one. *)

(** {1:loop_kernels Loops}

    [map], [reduce] and [scan] compute every case {!Nx_kernel.S} offers. A
    scan's destination may be its carry. A reduction or a scan of a program's
    output has the bits of that output mapped into an array, then reduced or
    scanned.

    A program that one launch cannot hold runs as several, with the bits of one.
    It is one of many operands, outputs or values held at once. *)

(** {2:loops_order Association}

    A reduction's terms fall in {e blocks} of 1024 consecutive numbers
    ({!Nx_kernel.section-reductions}), and a block's in 16 lanes by number
    modulo 16. Each lane combines its terms in increasing number, a float or
    complex [Sum]'s from [+0] and any other's from its first. Then, for [h] = 8,
    4, 2 and 1, lane [i] takes lane [i + h] for [i] below [h]. A lane that holds
    no term is left out. The blocks combine by a binary tree whose left part
    holds the largest power of two of blocks below their count, each part
    combined the same way.

    A scan cuts each slice into {e chunks} of 4096 terms from its start. A
    chunk's total is its terms reduced as above. The carry into chunk 0 is the
    slice's element of a given carry, else [+0] for a [Sum]; any other scan's
    chunk 0 has none. The carry into chunk [c + 1] is the carry into chunk [c]
    combined with chunk [c]'s total. Each result is its chunk's carry combined
    with the chunk's terms up to it, left to right.

    A [Logsumexp] or a [Moments] reduction finds its terms' maximum or mean,
    then sums their exponentials or squared deviations from it, each pass in the
    order above. Their scans combine by {!Nx_kernel}'s odd/even network
    ({!Nx_kernel.section-scans}).

    nx.cpu combines terms in the same order, so reductions, and scans but those
    in nx.cuda's own order ({!section-own_order}), have its bits. They keep the
    bounds that its interface states. *)

(** {2:own_order nx.cuda's own order}

    A [Sum] scan whose carrier is [float32] or [float64], into a destination of
    that dtype, along the destination's innermost axis of more than one element,
    adds in nx.cuda's {e own order}. A chunk of 4096 terms falls in 256
    {e spans} of 16 terms, and the spans in 8 {e strips} of 32:
    + Each span adds its terms in order, from its first.
    + A strip scans its spans' sums in five steps. In step [d], for [d] = 1, 2,
      4, 8 and 16, span [r ≥ d] adds span [r - d]'s value from the step before
      ahead of its own. A strip's total is its last span's value.
    + A chunk's total is its strips' totals, added in order. Its carry is the
      slice's carry, else [+0], then the earlier chunks' totals, added in order.
    + A result adds, left to right, its chunk's carry, the totals of the earlier
      strips of its chunk, the value of the previous span of its strip, and its
      span's terms up to it. *)

(** {2:loops_memory Memory}

    A map takes no workspace, a reduction or a scan at most the sum of these,
    each rounded up to 16 bytes:
    - for a reduction whose outputs have more than 16 blocks, 32 bytes for every
      16 blocks of each output. It takes a ticket for each output too;
    - for a [Logsumexp] or a [Moments] reduction, 8 bytes for each output;
    - for a reduction into an array that is not C-contiguous, a copy of it;
    - for a scan of more than one chunk a slice, 32 bytes for each chunk. A scan
      along its destination's innermost axis takes a ticket for each chunk and
      two more, but a [Logsumexp] or a [Moments] scan takes none of these.

    A program that runs as several launches also takes temporaries:
    - one of the dtype of each node, over the loop's axes along which the node
      {e varies}: those of its leaves, which are a load's axes of more than one
      element and a nonzero stride, a padded load's axes and a coordinate's;
    - one of the loop's shape for each padded load it copies, for each
      destination identical to a load, and for a scan's terms.

    Each is rounded up to 16 bytes, and those that one launch takes together to
    256. *)

(** {1:moves Gathers, scatters, assemblies and folds}

    [gather], [gather_ranges], [scatter], [assemble] and [fold] compute every
    case {!Nx_kernel.S} offers. *)

(** {2:scatter_order Scatters}

    A float [Add] gives [x + S] at a target [x] of [n >= 1] updates. [S] is
    their sum by the complete binary tree over the positions along the axis, of
    extent [m]. A node is the sum of its lower half's updates plus the upper
    half's, or the one half that has updates. The result has the same bits
    whatever [~unique] and the layouts. A narrow float is summed in [float32]
    and rounded once, and each part of a complex number is summed apart.

    A value passes through at most [h = min n (⌈log₂ m⌉ + 1)] additions, so the
    result, before that rounding, is within [γ(h) (|x| + Σ|uᵢ|)] of the exact
    sum ({!Nx_kernel.section-bounds}). *)

(** {2:fold_order Folds}

    An element of [dst] adds its taps from left to right in C order of their
    numbers. Each addition is {!Nx_kernel.Prog.Add}'s in [dst]'s dtype, so a
    narrow float rounds and a 4-bit integer wraps at each one. nx.cpu adds in
    the same order, so the results are its bits. *)

(** {2:moves_memory Memory}

    A call takes workspace:
    - a [gather_ranges], 24 bytes a run and 8 for each 4096 runs of a lead
      index;
    - a [Set] without [~unique], 4 bytes an element of [dst], or 8 where the
      updates have [2{^32}] or more along the axis;
    - a [Max] or [Min] of complex numbers, 4 bytes an element of [dst];
    - a float or complex [Add] without [~unique], 21 KiB and at most [75 + 2 w]
      bytes an update below [2{^32}] updates, more from there on, [w] being the
      bytes of an element, 4 for a narrow float.

    Any other takes none. *)

(** {1:contractions Contraction}

    [contract] computes every contraction {!Nx_kernel.S} offers, but declines a
    segmented call of [2{^31} - 1] groups or more. A scale multiplies each
    element, rounded once into the accumulator. *)

(** {2:contraction_order Association}

    An output's bits depend on its terms and [init], the call's dtypes and
    extents, and whether it is scaled or segmented. They do not depend on a
    layout or on a segmented call's ids. Both parts of a complex output sum in
    one association, of the terms {!Nx_kernel.section-contraction} numbers.

    An output's terms fall in {e ranges} in increasing k. A range sums its terms
    in blocks of 256 from its start, each from [+0], and adds the blocks' sums
    in order. The ranges' sums are added in order, then [init], and the result
    rounds once into [dst].

    {b Fused multiply-adds.} A block sums in increasing k, one fused
    multiply-add a term. An output has at most 64 ranges, each of whole spans of
    32 terms. Their number follows from the call's dtypes and extents, and may
    differ between the outputs of one call. *)

(** {2:matrix_units Matrix units}

    The {e matrix units} are the circuits of the GPU that multiply small
    matrices. A call sums on them where:
    - it is unscaled, unsegmented and into [float32];
    - its operands are both [float16], or each [bfloat16] or float8;
    - its contracted extent [k] is at most [2{^30}];
    - its rows [m] and its columns [n] each exceed 8, if an operand is float8.

    A block then sums in increasing k, 8 terms at a time. A unit aligns 8 exact
    products and the running sum to the largest exponent among them, keeps 25
    bits of each and truncates their sum to [float32].

    The terms make [r = ⌈k / 128⌉] spans of 128 and [S] ranges. Range [s] takes
    the spans from [⌊s r / S⌋] to below [⌊(s + 1) r / S⌋]. [S] is
    [max 1 (min 16 ⌊r / 16⌋)] where [m] or [n] is at most 4 or the call has at
    most [2{^18}] outputs, and [max 1 (min 16 ⌊r / 256⌋)] otherwise. *)

(** {2:contraction_bounds Bounds}

    Let [K] be an output's products and [u] the accumulator's unit roundoff. The
    error factor ({!Nx_kernel.section-bounds}) is:
    - on the matrix units, [γ(B + 2⌈B/8⌉ + ⌈K/256⌉ + S - 2)], [B = min(K, 256)];
    - of fused multiply-adds, [γ(d(K) + σ)] into a real accumulator, [σ] the
      scaled operands, and [√2 γ(d(2K))] into a complex one, with
      [d(t) = min(t, 256) + ⌈t/256⌉ + min(64, ⌈t/32⌉) - 2]. *)

(** {2:contraction_memory Memory}

    Axes {e merge} where one stride steps through all their elements in C order.
    A contraction takes workspace of at most the sum of these, each rounded up
    to 256 bytes:
    - for an operand, a copy in its dtype, a byte an element where narrower. The
      copy is of the accumulator's dtype for a scaled operand or a complex
      accumulator, twice that for a complex call's [b], and of [bfloat16] for a
      float8 operand of the matrix units. Into an integer accumulator, an
      operand of another dtype may take a copy in each. A copy pads the
      contracted extent to 16 bytes. It holds batch or free axes of stride 0
      once, and contracted ones as at most 128 elements;
    - for [init] and for [dst], a copy in the accumulator's dtype;
    - for each range of an output, an element of the accumulator. Each batch
      element's outputs, and each group's, round up to whole tiles of at most
      [2{^15}]. An output of one range takes it only for more than 256 fused
      multiply-adds;
    - in a [Rows] call, 36 bytes a row, 12 a group of each batch element and 8
      more;
    - in a [Contracting] call, for each batch element, 4 bytes a contracted
      index, or 8 past an extent of [2{^31} - 1], 16 a group and 8 more, and 8 a
      group for each 4096 contracted indices or fewer;
    - in either, a copy of the ids, where their batch axes do not merge.

    An integer accumulator's elements take at least 4 bytes here, and the
    indices of no group count as one group more. A segmented call holds the
    tables of at most [2{^24}] rows or contracted indices at a time, or of one
    batch element's contracted indices where it has more. A call takes a ticket
    for each tile whose outputs have several ranges.

    An operand of a real call takes no copy where it is unscaled, not float8, of
    a byte or more an element, and:
    - the accumulator is a float, or is of its dtype, of 32 bits or more;
    - its batch, free and contracted axes each merge, its contracted elements,
      more than one, are contiguous, and their extent is a multiple of 16 bytes;
    - its batch elements, groups, and rows or columns start on 16 bytes.

    [init] and [dst] take none where they are of the accumulator's dtype, of 32
    bits or more, and their batch, row and column axes each merge, a complex
    one's columns being contiguous.

    The words of a call of several launches grow with its extents. It takes
    several as past [2{^30}] rows or columns, on the matrix units past 65,535
    batch elements, and segmented past [2{^24}] rows or contracted indices over
    its batch. *)

(** {1:matrices Matrices}

    The routines compute every case {!Nx_kernel.S} offers. A matrix's results
    are a function of its values alone, whatever its batch or its layout. *)

(** {2:matrices_order Order of operations}

    Each element of [cholesky]'s, [lu]'s and [solve_triangular]'s results takes
    the operations of the unblocked right-looking algorithm. Its updates come in
    step order, from the last row for an upper [op a], and its division last.
    Each update is one fused multiply-add into its own value, or two for each
    part of a complex one, its terms in the order
    {!Nx_kernel.section-contraction} numbers them. A division by a complex
    number whose imaginary part is [0], as Cholesky's pivots are, divides each
    part of the dividend by the divisor's real part. Any other is [Fdiv]'s
    ({!Nx_kernel.Prog}). A Cholesky pivot is the square root of its element's
    real part.

    [qr]'s [q] is the product of [k] Householder reflectors [I - τ v vᴴ], its
    first [k] columns when reduced, whole when complete. [r]'s diagonal is real,
    of either sign. *)

(** {2:matrices_bounds Bounds}

    With [γ] as {!Nx_kernel.section-bounds} defines it, [u] the dtype's unit
    roundoff, [ν(k) = k η], [η] the dtype's least positive subnormal, [2{^-149}]
    or [2{^-1074}], [k] doubled on complex dtypes, and [|·|] taken elementwise,
    the bounds below hold. Their [ν] terms bound what rounding below the least
    normal number adds.
    - [cholesky]: [L Lᴴ = a + Δ] with
      [|Δ_ij| <= γ(n + 1) (|L| |Lᴴ|)_ij + ν(n + 1) (1 + L_jj)]. The [Upper]
      factor is the [Lower] one's conjugate transpose, bit for bit.
    - [lu]: [L U = P a + Δ] with
      [|Δ_ij| <= γ(k + 2) (|L| |U|)_ij + ν(k + 2) (1 + |U_pp|)], [p = min(i, j)]
      and [P] the rows' permutation.
    - [qr]: with [g = γ(k (2m + 10))] and [h = ν(k (2m + 10))], each column
      [a_j] has [‖a_j - q r_j‖₂ <= g ‖a_j‖₂ + √m h], and each element of
      [qᴴq - I] is at most [g] in magnitude.
    - [solve_triangular]: [(op a + Δ) x = b + δ] with [|Δ| <= γ(n + 2) |op a|]
      and [|δ_i| <= ν(n + 2) (1 + |(op a)_ii|)] for each column of [b], [op a]
      the triangle read, conjugate-transposed under [adjoint], ones on its
      diagonal under [unit_diagonal]. *)

(** {2:spectral_bounds Bounds of the spectral routines}

    [eigh], [svd] and [eig] iterate, each up to a limit. A matrix that has not
    converged by then is NaN in every result. Otherwise, with [γ] and [ν] as
    above, and [θ(k) = k t], [t] the dtype's least normal number, [2{^-126}] or
    [2{^-1022}], and [k] doubled on complex dtypes:
    - [eigh]: with [g = γ(16n)] and [h = ν(16n)],
      [‖a - v diag w vᴴ‖_F <= g ‖a‖_F + h] and [‖vᴴv - I‖_F <= g]. Each
      eigenvalue is within [g ‖a‖₂ + h] of [a]'s with [v], and within
      [g ‖a‖₂ + θ(16n)] without.
    - [svd]: with [g = γ(16 max(m, n) + 100)] and [h = ν(16 max(m, n) + 100)],
      [‖a - u diag s vh‖_F <= g ‖a‖_F + h] over [u]'s first [k] columns and
      [vh]'s first [k] rows, [‖uᴴu - I‖_F <= g] and [‖vh vhᴴ - I‖_F <= g],
      reduced or complete. Each singular value is within [g ‖a‖₂ + h] of [a]'s
      with [vectors], and within [g ‖a‖₂ + θ(16 max(m, n) + 100)] without.
    - [eig]: it balances [a] into [b = D⁻¹ Pᵀ a P D], [P] a permutation and [D]
      diagonal, of powers of 2 that bring each row's norm near its column's.
      With [g = γ(16n)] and [h = ν(16n)], [w] is the spectrum of [a + E] with
      [‖D⁻¹ Pᵀ E P D‖_F <= g ‖b‖_F + h], with [v] or without. Each column [v_j]
      has [|‖v_j‖₂ - 1| <= g] and
      [‖D⁻¹ Pᵀ (a v_j - w_j v_j)‖₂ <= (g ‖b‖_F + h) ‖D⁻¹ Pᵀ v_j‖₂]. *)

(** {2:eig_order Order of [eig]'s results}

    [w] is in the order the Schur form's diagonal leaves it. Each column of [v]
    has an element of largest magnitude real and positive.

    On real [a], the values of [w] that are not real come in adjacent conjugate
    pairs, the one of positive imaginary part first, with conjugate columns of
    [v]. A real value has a [+0] imaginary part, and its column of [v] has [+0]
    imaginary parts. *)

(** {2:matrices_memory Memory}

    [cholesky], [lu], [solve_triangular] and [qr] take at most this workspace
    for each matrix, in elements of its dtype and bytes, [c] being [q]'s columns
    and [b = min k 64]:
    - [cholesky]: none up to order 64, and [128 n] elements, or [192 n] complex
      ones, and 4 bytes past it.
    - [lu]: [max(m, n) max(k / 2, 68)] elements, or [max(m, n) max(k, 68)]
      complex ones, and [18 m] bytes.
    - [solve_triangular], of [r] columns of [b]: none up to order 64, or 32 at
      [complex128], and [n² / 4 + n r / 2] elements, or [n² / 4 + max(n, 64) r]
      complex ones, and 4 bytes past it.
    - [qr], with [e = max(n - b, c)]: [k + (m + 3) (b + e)] elements, or
      [k + (m + 3) (b + 2 e)] complex ones, for its copies, and
      [128 (e + 127) + min(m (e + 127) / 4, 2{^22})] for its sums.

    A [solve_triangular] also copies an [a] whose batch axes do not merge into
    one strided axis, into [n²] elements a matrix more of its workspace.

    A [qr] also copies [a] into its workspace, unless [a] is C-contiguous and
    the call takes one launch. It takes one for at most 16 columns, 1024 rows,
    and 48 KiB of [64 + n + n² + n (n - 1) / 2 + n c] elements. Any other takes
    [m b + 2 b max(n, c) + b² ⌈k / b⌉] elements a matrix more of its workspace.
    Its products may take tickets, as
    {{!section-contraction_memory}contractions} do.

    Alignment adds at most 4 KiB a call.

    The words of a call on large matrices grow with their extents, the spectral
    routines' included. *)

(** {2:spectral_memory Memory of the spectral routines}

    [eigh] past order 32, [svd] past 32 rows or columns, and [eig] take at most
    this workspace for each matrix, in elements of [a]'s dtype, reals of its
    precision and bytes. [M] is [max(m, n)], and [c] the columns of the factor
    of [M] rows, [0] without [vectors].
    - [eigh]: with [v], [2 n² + 98 n + 66 ⌈n / 256⌉ + 2113] elements,
      [3 n² + 77 n] reals and [24 n + 112] bytes. Without,
      [n² + 66 n + 66 ⌈n / 256⌉ + 2113] elements, [3 n] reals and 96 bytes.
    - [svd]: [M (k + c + 32) + 66 ⌈M / 32⌉ + k² + 64 max(c, k) + 2 k + 2113]
      elements, [2 k² + 263 k + 260] reals and [768 k + 892] bytes. Where
      [M >= 4096] and [M >= 4 k], as many again with [k] for [M].
    - [eig], with [v] or without: [4 n² + n] elements, [2 n² + 4 n] reals and 16
      bytes.

    An [a] that is not C-contiguous is copied first. Alignment adds at most 512
    bytes a matrix and 2 KiB a call. The largest of a call's products takes the
    workspace of a {{!section-contraction_memory}contraction} of its matrices
    too. *)

(** {1:sorting Sorts and numbering}

    [sort] and [unique] compute every case {!Nx_kernel.S} offers, but [sort] may
    decline an operand of more than [2{^39}] elements, and [unique] declines
    [2{^32}] rows or more.

    {2:sorts_memory Memory}

    A [sort] takes workspace of at most 70 bytes an element of its operand and a
    few kilobytes, and none for slices of at most 4096 elements, 2048 of
    [complex128]. A numbering takes at most 75 bytes a row and a few kilobytes.
    Its words grow with its keys' columns. *)

(** {1:transforms Fourier transforms}

    [c2c], [r2c] and [c2r] compute every case {!Nx_kernel.S} offers.

    A {e line} is the points along the transformed axis at one index of the
    others. Its bits depend on its points and its precision alone, whatever its
    array's layout or batch. *)

(** {2:transforms_bounds Bounds}

    A line of [n] points is {e smooth} where [n] has no prime factor past 7.

    Barring underflow and overflow, and to first order in [u], a transform [ŷ]
    of [N] points, the product of the points along [axes], is within
    [‖ŷ - y‖₂ <= E u √N ‖x‖₂] of the exact [y]. [u] is the unit roundoff of
    [x]'s parts, and [‖x‖₂] the norm of [x], for a [c2r] √2 times its operand's.
    [E] sums over [axes], for the [n] points along each:
    - [5.35 log₂ n] for a smooth line, and [91 log₂ n + 236] for any other;
    - along the last axis of even [n], the term of [n / 2] points, plus [11] for
      an [r2c] and [20] for a [c2r]. *)

(** {2:transforms_memory Memory}

    A transform takes workspace of at most [3 m] complex points a line of the
    axis that needs most, [m] being [n] for a smooth line and [4 n] for any
    other. It takes none for lines of at most 512 points. A [c2r] along several
    axes also takes a copy of its operand.

    The host makes a line's {e plan}, its tables, on the calling thread, and a
    first call at a new [n] waits for it. A line that is not smooth may take a
    plan of [m + n] complex points, [m] from [2 n - 2] to [4 n - 4], in time
    that grows as [m log m]. [d] keeps the 16 plans made last, of at most 64 MiB
    together. A plan of more is made again at each call. A transform raises
    [Stdlib.Out_of_memory] where the host lacks memory for a plan.

    A transform's words grow with its axes and its lines' points. *)

(** {1:attention_cuda Attention}

    [attention] computes every case {!Nx_kernel.S} offers. It sums on the
    {{!section-matrix_units}matrix units} for [float16] or [bfloat16] queries
    into [float32], and by fused multiply-adds for any other call. *)

(** {2:attention_order Order}

    A pair's [x] is its output 1 ({!Nx_kernel.section-attention}), whose [q·k]
    adds its products in increasing dimension from [+0]. A row reads its keys in
    {e blocks} of 64 counted from key 0, from the block holding its start up to
    its length. It keeps a maximum [m], a sum [l] and [dv] elements [a], from
    [-∞], [+0] and [+0]. A block in which the row has no visible pair leaves
    them as they were. Any other block takes these steps:
    + [m'] is the greatest of [m] and the visible pairs' [x], a NaN where one
      is.
    + Where [m'] is [-∞], the weights are [0], [α] is [1], and [m] and [l] stay.
      Otherwise a visible pair's weight is [exp (x - m')] and a hidden one's
      [0], [α] is [exp (m - m')], [l] becomes [α l + s] in one fused
      multiply-add, and [m] becomes [m']. [s] sums the weights, the [j]th into
      lane [j mod 8], each lane in order; then lane [i] takes lane [i + h] for
      [i] below [h], for [h] = 4, 2 and 1.
    + The weight of each visible pair that output 2 drops becomes [0].
    + [a] becomes [α a + y] in one fused multiply-add an element. [y] adds the
      weights times the values in increasing key from [+0], over the kept pairs
      alone where a value is a NaN or an infinity.

    Then [o] is [a / l + 0], rounded once, and [lse] is [m + log l], or [+∞]
    where [m] is. [exp] and [log] are {!Nx_kernel.Prog.Exp}'s and
    {!Nx_kernel.Prog.Log}'s, and the pair program's outputs have the bits {!map}
    gives them.

    On fused multiply-adds, [q·k] and [y] fuse each product into their sum. The
    matrix units add 8 products at a time, and [y] takes each weight rounded
    once to the values' dtype ([c = 1], {!Nx_kernel.section-attention}). But [y]
    fuses the products of the unrounded weights in each run of 128 columns of
    [o], from column 0, where the block's values hold a NaN or an infinity.

    A value at a pair that is hidden from a row or dropped, a NaN or an infinity
    included, never reaches the row's [o]. A key below its lead index's start is
    never read. *)

(** {2:attention_parts Parts}

    A call of few rows cuts its keys into {e parts}, by its dtypes and extents
    alone. Let [R] be 128, or 64 with a [float64] accumulator, and [G = hq / hk]
    the query heads that read a key head. A {e query tile} holds, at one lead
    index, [c = min G (max 1 ⌊R / min tq R⌋)] of those heads and
    [min tq ⌊R / c⌋] rows of each. Let [g] be the query tiles times the pieces
    of [R] columns of [o], and [b] the blocks of [tk] keys. A part is [⌈b / P'⌉]
    blocks, [P' = max 1 (min ⌈256 / g⌉ ⌊b / 4⌋)], and a call has
    [P = ⌈b / ⌈b / P'⌉⌉] of them.

    Each part keeps an [m], [l] and [a] of its own, and a row's parts merge in
    order. With [m'] the greater of [m] and the part's [mₚ], [α = exp (m - m')]
    and [β = exp (mₚ - m')], [l] becomes [α l + β lₚ], each product rounded, and
    [a] becomes [β aₚ + α a], [β aₚ] fused into the rounded [α a]. Where [m'] is
    [-∞], [l] stays and [a] becomes [a + aₚ].

    On fused multiply-adds, a call of one part computes as nx.cpu does over one
    span of keys, with its bits. *)

(** {2:attention_bounds Bounds}

    Let [p(k) = ⌈k / 256⌉ - 1] and [u] be the accumulator's unit roundoff. The
    error factor ({!Nx_kernel.section-bounds}) of [q·k] and of [o]'s sum is
    [γ(k + 1 + p(k))] for [float32] and [float64] queries and
    [γ(k + 2⌈k / 8⌉ + p(k))] for [float16] and [bfloat16] ones.

    For a row that reads [t] keys, from its start up to its length, let [n] be
    the blocks and [r + 1] the parts that hold one of them. From key 0,
    [n = ⌈t / 64⌉] and [r ≤ p(t)], and a start within a block or a part can add
    one to each. The [ε] of {!Nx_kernel.section-attention} is
    [e{^λu} (11 (n + 2r) + 11 + ln t) u' + (e{^λu} - 1) ln t + u' |lse|],
    [u' = u / (1 - u)] and [λ] being 3 in [float32] and 5 in [float64]. *)

(** {2:attention_memory Memory}

    A node of the pair program {e varies} along the loop's axes that its
    coordinates read, and those of more than one element that its loads stride.
    With [r] the rows of [q], a call takes:
    - [P r (dv + 2)] accumulator elements, where it has [P > 1]
      {{!section-attention_parts}parts};
    - for each of outputs 0 and 2, unless it is the constant [true], 8 bytes a
      block of keys at each index of the lead axes, heads and rows along which
      it varies. The two take at most 64 MiB, or the bytes of a query tile's
      rows of every query head that reads one key head where those are more. A
      call that would take more goes in {e bands} of rows or heads, which change
      no bit, and its words grow with its bands.

    A pair program takes no more where a launch holds its values, and each node
    is a [Copy] or one of these:
    - in [float32] and [float64], [Neg], [Add], [Sub], [Mul], [Fdiv], [Maximum],
      [Minimum], [Exp], [Log], [Tanh] or a comparison;
    - in [int64], [Neg], [Abs], [Sign], [Add], [Sub], [Mul], [Idiv], [Mod],
      [Maximum], [Minimum], [And], [Or], [Xor] or a comparison;
    - in [uint32], [bool] and [bit], [And], [Or], [Xor], [Maximum], [Minimum] or
      a comparison;
    - a comparison of [uint16], [uint8] or [uint4];
    - a [Where] of a dtype of at most 64 bits;
    - a cast among [float32], [float64], [int64] and [bool].

    For any other, {!map} first computes nodes into temporaries, of the node's
    dtype at each index of the axes along which it varies, and takes what it
    needs to compute them:
    - output 0 or 2, itself;
    - of output 1, the nodes that read no score and that a node reading it
      reads, or output 1 itself where it reads none; or, where a launch still
      does not hold the rest, an accumulator element a pair in their place. *)

include Nx_kernel.S

(**/**)

val contract_wide_k : int -> unit
(** [contract_wide_k n] makes a Contracting call hold its contracted indices in
    8 bytes past a contracted extent of [n], at least 0 and at most
    [2{^31} - 1], so that a test reaches them with few indices. *)

val numbering_words : int -> unit
(** [numbering_words n] makes a numbering's submission sort at most [n] columns
    of its keys, at least one and at most 8, so that a test reaches several
    submissions with few columns. *)

val numbering_direct : int option -> unit
(** [numbering_direct n] makes a numbering of at most [m] rows, [Some m], store
    its rows' ids straight at their rows, and one of more sort them by row, so
    that a test reaches the sort with few rows. [None], the initial state,
    restores the library's rule, by the device's last-level cache. It applies to
    calls planned after it returns. *)

val attention_bits : int -> unit
(** [attention_bits n] makes an attention go in bands where its bits take more
    than [n] bytes ({!section-attention_memory}), at least 0 and at most 64 MiB,
    the initial limit, so that a test reaches several bands with few rows. It
    applies to calls planned after it returns. *)

val bound_iterations :
  sweeps:int -> steps:int -> qr:int -> rotations:int -> unit
(** [bound_iterations ~sweeps ~steps ~qr ~rotations] sets the spectral routines'
    limits ({!section-spectral_bounds}) to [sweeps] Jacobi sweeps, [steps]
    iterates of a secular equation, its first guess among them, [qr max(10, h)]
    QR iterations of [eig] an eigenvalue, [h] the order that balancing leaves to
    iterate on, and [max(rotations k{^2}, k)] rotations of [svd]'s bidiagonal QR
    sweeps, so that tests reach each failure with small matrices.
    [~sweeps:60 ~steps:30 ~qr:30 ~rotations:6], the initial limits, restores
    them. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [sweeps] or [steps] is below [1], or if [qr] or
    [rotations] is negative. *)
