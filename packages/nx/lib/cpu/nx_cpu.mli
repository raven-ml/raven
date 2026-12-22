(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels of {!Nx_kernel.S} for host memory.

    [computes_on d] is {!Rig.reaches}[ Rig.host d]: [true] iff the host
    addresses [d]'s memory. The kernels compute every case {!Nx_kernel.S}
    offers, but [unique] declines keys of [2{^40} - 1] rows or more.

    On x86-64, nx.cpu needs AVX2, FMA, F16C, BMI2, SSE4.2 and POPCNT, and a
    system that saves the AVX registers. Without them, initialising the library
    raises [Failure].

    {b Calls.} Kernels claim through {!Nx_array.door} until they return, and
    answer [Done] once their work is done. Several domains may call the kernels
    concurrently.

    A call keeps other domains waiting to collect for at most about the time one
    core takes to copy 1 MiB, however many operands, reductions or nodes it has.
    It releases the domain lock for its work where:
    - it estimates that the work takes one core more than about a tenth of that
      time;
    - an operand lies over memory that something other than its device holds
      ({!Rig.Buffer.is_borrowed}), such as a mapped file's pages, whose read may
      wait for storage.

    Other threads of the domain may then run, and the call returns once it has
    the lock again. A call that holds the lock computes on the calling thread
    alone. Released work may take several threads, which run one job at a time,
    so it may wait for another call's job to end.

    {b Results.} No layout and no number of threads changes a bit of a result,
    but for a NaN's sign and payload, which are unspecified. An element's bits
    do not depend on the extents of the axes its kernel maps over, but for a
    contraction's rows and columns ({!section-contraction_order}) and an
    attention's query rows and heads ({!section-attention_spans}).

    A kernel computes a kind of {!Nx_kernel.Prog} with the bits of the function
    of its name in [nx_kinds.h], NaNs aside, on every architecture. So [Exp2] is
    exact at integers whose power is in the dtype, and [Log2] at powers of two.
    Subnormal operands and results are kept.

    {b Memory.} Beside its arrays, a call takes host memory of the sizes its
    section states, tables that grow with the number of its nodes, operands,
    pieces or taps, and small buffers for each thread. For later calls, each
    thread that computes keeps at most about 32 MiB until it ends, and the
    process at most 128 MiB of the transforms' plans
    ({!section-transforms_memory}). *)

(** {1:lane_order Lane order}

    {e Lane order} is an association of a sum's or a product's terms, numbered
    as {!Nx_kernel.section-reductions} and {!Nx_kernel.section-contraction}
    number them. They fall in {e blocks} of 1024 consecutive numbers, and a
    block's in 16 lanes by number modulo 16. Each lane combines its terms in
    increasing number, a sum's from [+0] and a product's from its first. Then,
    for [h] = 8, 4, 2 and 1, lane [i] takes lane [i + h] for [i] below [h]. A
    lane that holds no term is left out. The blocks combine by a binary tree
    whose left part holds the largest power of two of blocks below their count,
    each part combined the same way. *)

(** {1:reductions Loops}

    A reduction or a scan of a program's output has the bits of that output
    mapped into an array, then reduced or scanned. Each of a call's reductions
    has the bits it has alone.

    A destination of a reduction or a scan may be identical to its operand, to a
    program's load or to a scan's carry. The results are then those of fresh
    destinations. *)

(** {2:sums Sums and products}

    A float or complex [Sum] or [Prod] reduction combines each output's terms in
    lane order.

    A float or complex [Sum] or [Prod] scan cuts each slice into {e chunks} of
    4096 terms from its start. A chunk's total is its terms reduced in lane
    order. The carry into chunk 0 is the slice's element of a given carry, else
    [+0] for a [Sum]; a [Prod]'s chunk 0 has none. The carry into chunk [c + 1]
    is the carry into chunk [c] combined with chunk [c]'s total. Each result is
    its chunk's carry combined with the chunk's terms up to it, left to right.
    So the scan of a slice from a chunk's start, given the carry into that
    chunk, has the bits of the whole slice's scan from there on. *)

(** {2:states Logsumexp and Moments}

    A [Logsumexp] or a [Moments] reduction makes two passes over its terms, each
    in lane order:
    - a [Logsumexp] finds the terms' maximum [m], then gives [c + log s], [c]
      being [m] where finite and [0] elsewhere, and [s] the sum of
      [exp (x - c)]. An [exp] of less than [-87] in [float32], or [-708] in
      [float64], counts as [0]: these thresholds are the {e cut}. The result is
      a NaN where [m] is;
    - a [Moments] finds the mean [c], the terms' sum over their count [n], then
      gives the variance [(Σ d² - Σ d (Σ d / n)) / n], [d = x - c]. It is [+0]
      where that is negative, or [Σ d²] where that is [+∞]. Both are a NaN where
      [c] is.

    Let [u] be the carrier's unit roundoff,
    [L = ⌈min (n, 1024) / 16⌉ + min (3, n - 1)] and [D = ⌈log₂ ⌈n / 1024⌉⌉].
    Barring overflow and underflow, to first order in [u], and before the
    rounding into a narrower destination:
    - a [Logsumexp] [r] is within [(L + D + 5 + 6 ln n) u + u|r|] of the exact
      one;
    - a mean is within [E = (L + D) u M + u|μ|] of the exact [μ], [M] being the
      mean of the terms' magnitudes;
    - a variance is within
      [(L + D + 5) u V + 2 (L + D + 1) u E √V + (3L + 3D + 7) u E²] of the exact
      [V]. *)

(** {2:state_scans Logsumexp and Moments scans}

    A [Logsumexp] or a [Moments] scan combines states on each slice by the
    odd/even network ({!Nx_kernel.section-scans}), each operation in the carrier
    as {!Nx_kernel.Prog} computes it. Below, [D] is the network's.

    A [Logsumexp]'s state is a maximum [m] and a sum [s]. Let [e z] be [exp z],
    or [0] for [z] below the cut:
    - a term [x] is the state [(x, e (x - c))], [c] being [x] where finite and
      [0] elsewhere;
    - a state [a] then a state [b] combine as [m = Maximum (ma, mb)] and
      [s = sa e (ma - c) + sb e (mb - c)], [c] being [m] where finite and [0]
      elsewhere;
    - result [i] is [m + log s], or [m] where [m] is not finite;
    - where the terms up to [i] have a finite maximum, the result is within
      [(7 D + 6 ln (i + 1)) u + u|r|] of the exact [r].

    A [Moments]' state is a mean [μ], a sum [S] of squared deviations and a
    count [n]. Let [c] be the slice's first term, or [0] where that term is not
    finite:
    - a term [t] is the state [(t - c, +0, 1)];
    - a state [a] then a state [b] combine as [n = na + nb], [δ = μb - μa],
      [w = nb / n], [μ = μa + δ w] and [S = (Sa + Sb) + (δ δ) (na w)]. Where
      [μa] or [μb] is not finite, [μ] is [μa + μb];
    - result [i] is the mean [c + μ] and the variance [S / (i + 1)], or [μ - μ]
      where [μ] is not finite;
    - for [i + 1] exact in the carrier, [R] the range of the terms up to [i] and
      [V] their variance, the mean is within [(4 D + 1) u R + u|μ|] of the exact
      [μ] and the variance within [(7 D + 1) u V + (4 D² - 2 D) u R √V]. *)

(** {2:loops_memory Memory}

    A map, a reduction or a scan holds, until it returns:
    - for each padded load whose pad adds elements, a copy of its operand
      padded, before the windows. An axis that the operand broadcasts and the
      pad leaves alone has one element there;
    - for each destination of a reduction or a scan that is not of the carrier,
      but an [Arg]'s positions, a copy of it in the carrier;
    - for a [Logsumexp] or a [Moments] scan of an operand narrower than the
      carrier, a copy of it in the carrier;
    - for each operand, load or carry identical to a destination of a reduction
      or a scan, a copy of it;
    - at most 48 bytes for each 256 terms of an output, and 16 bytes an output
      for a [Logsumexp] or a [Moments] reduction. *)

(** {1:contractions Contractions}

    A scale multiplies each element: an element of a scaled operand enters [acc]
    as [Cast] stores it, times its scale, rounded once. *)

(** {2:contraction_order Order}

    A call's {e rows} are the product of [a]'s free extents, its {e columns} the
    product of [b]'s, and its {e depth} the contracted extent. On every host, a
    float or complex contraction adds its terms, numbered as
    {!Nx_kernel.section-contraction} numbers them, then [init], in one of two
    orders:
    - in {e chain order} where the rows and the columns are both above 4 and
      multiply to at least 64, and the depth is below 128 times their product.
      The terms fall in blocks of 256 consecutive numbers. A block adds its
      terms in increasing number, from [+0], and the blocks' sums are added in
      order;
    - in lane order otherwise ({!section-lane_order}).

    A segmented call takes one order for all its groups, so the ids do not
    change it. A [Rows] call's columns are those of one index along [b_axis],
    and a [Contracting] call's depth is the pair's whole extent. A group's bits
    are those of an unsegmented call of its indices alone, in that order. The
    ids may be [dst] itself. *)

(** {2:contraction_bound Bound}

    Let [K] be an output's products and [u] the unit roundoff of [acc]. The
    error factor ({!Nx_kernel.section-bounds}) is [γ(d(K) + σ)] into a real
    [acc], [σ] being the number of scaled operands, and [√2 γ(d(2K))] into a
    complex one, with:
    - [d(t) = min(t, 256) + ⌈t/256⌉ - 1] in chain order;
    - [d(t) = ⌈min(t, 1024)/16⌉ + ⌈log₂ min(t, 16)⌉ + ⌈log₂ ⌈t/1024⌉⌉] in lane
      order.

    It is at most the one that {!Nx_kernel} allows. *)

(** {2:contraction_memory Memory}

    A contraction may hold copies of [a] and [b], whole or in part, and holds:
    - [dst]'s elements in [acc], or in 8 bits for an [acc] of 4, where [dst] is
      of another dtype or [acc] is of 4 bits. So too where [dst] is [init] and
      the call is in chain order, for more than 256 products an output, or 128
      complex ones;
    - in lane order against an operand of 16 MiB or more a batch element, sums
      of at most a quarter of those bytes;
    - for a scaled operand, its scales in [acc], and 8 bytes for each index of
      its batch, of its free axes and of its contracted ones;
    - in a [Rows] call, copies of [a], [init] and [dst], and in a [Contracting]
      call, copies of [a] and [b];
    - in either, 16 bytes for each index of the ids, and 8 for each group of
      each batch element and 16 more. *)

(** {1:scatters Gathers and scatters}

    A [scatter]'s [Add] adds a target's updates left to right,
    [(… ((x + u1) + u2) + …) + un]. It holds, until it returns, at most the sum
    of these, [w] being the bytes of an element:
    - 8 bytes an update, where they are [2{^16}] or more and the axis is not the
      last;
    - to sort the updates by target, 8 MiB, or [4 + max w 8] bytes an update
      where the targets take more than the host's largest cache, and 8 KiB for
      each 12000 updates and for each thread;
    - for copies of the targets, [w] bytes an update;
    - for a narrow float's [Add], 4 bytes a target, 40 bytes an update and 12
      KiB for each thread. *)

(** {1:folds Folds}

    An element of [dst] adds its taps from left to right in C order of their
    numbers. Each addition is {!Nx_kernel.Prog.Add}'s in [dst]'s dtype, so a
    narrow float rounds and a 4-bit integer wraps at each one. *)

(** {1:cpu_numbering Sorts and numbering}

    [unique] declines keys of [2{^40} - 1] rows or more. Its hash is keyed by a
    seed drawn from the system's random source when the library initialises, so
    that keys chosen in advance cannot slow a call.

    A [sort] holds about 32 bytes for each element of the slices it sorts at
    once, at most one a thread. A [unique] holds at most about [16 w + 43] bytes
    a row of [w] words, and a table of some of the keys for each thread. *)

(** {1:transforms Fourier transforms}

    A {e line} is the points along the transformed axis at one index of the
    others. Its bits depend on its points and its precision alone, whatever its
    array's layout or batch, and are the same on every architecture, NaNs aside.
*)

(** {2:transforms_bounds Bounds}

    Barring underflow and overflow, a transform [ŷ] of [N] points, the product
    of the points along [axes], is within [‖ŷ - y‖₂ <= ε u √N ‖x‖₂] of the exact
    [y]. [u] is the unit roundoff of [x]'s parts, and [‖x‖₂] the norm of [x],
    for a [c2r] √2 times its operand's, the parts that never contribute
    included. [ε] sums [e(n)] over [axes], for the [n] points along each:
    - [e(n) = 8 Σ p{^3/2} + 8] over [n]'s prime factors [p], with multiplicity;
    - where a prime factor of [n] exceeds 250, [e(n) = 6 e(m) + 26] instead, [m]
      being the least power of two at least [2n - 2]. The first [e(n)] still
      holds where the transform of the conjugate chirp [e{^πi j²/n}], wrapped at
      [m], exceeds [2 √(2n - 1)] in magnitude;
    - along the last axis of a real transform of even [n >= 512], [e(n/2) + 8]
      in place of [e(n)]. *)

(** {2:transforms_memory Memory}

    A transform needs a {e plan}, its tables, for each length it transforms, and
    a first call at a length waits for it. The process keeps at most 16 plans of
    at most 128 MiB together, and replaces the least recently used first. A plan
    that does not fit is made again at each call.

    In complex points of the transform's precision, the plan of a line of [n]
    points holds:
    - at most about [2 n], and near [n] for a long line, where no prime factor
      of [n] exceeds 250 or where the first [e(n)] still holds
      ({!section-transforms_bounds});
    - about [2 m + n], [m] as there, for any other [n]. Making it holds about
      [3 m + n] points of [complex128] more until it is made;
    - along the last axis of a real transform of even [n >= 512], what a line of
      [n / 2] points does, and [n / 2] more.

    So no plan of [2{^24}] points or more is kept in single precision, nor of
    [2{^23}] in double.

    A call holds, until it returns:
    - for each thread, at most [24 m] complex points, [m] being a line's points,
      or below 4 times as many where they have a prime factor above 250;
    - for an [r2c], a complex copy of its lines, but none for an even
      [n >= 512];
    - for a [c2r], a complex copy of its lines, of [n / 2] points each for an
      even [n >= 512], and, along several axes, a copy of its operand. *)

(** {1:cpu_attention Attention} *)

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
    where [m] is. A row of [l = 0] has [o = +0] and [lse = -∞]. [exp] and [log]
    are {!Nx_kernel.Prog.Exp}'s and {!Nx_kernel.Prog.Log}'s, and the pair
    program's outputs have the bits [map] gives them. [q·k] and [y] fuse each
    product into their sum, and [y] takes the weights in the accumulator.

    A value at a pair that is hidden from a row or dropped, a NaN or an infinity
    included, never reaches the row's [o]. A key below its lead index's start is
    never read, and a row has the bits of the call without starts whose output 0
    hides the keys below its start. A row's bits depend on its own pairs, [dk],
    [dv], the dtypes and its {{!section-attention_spans}spans} alone. *)

(** {2:attention_spans Spans}

    A call of few rows cuts its keys into {e spans}, by its extents alone. Let
    [h = min (hq / hk) 64], [n = ⌈tk / 64⌉] and [z = max 8 ⌈n / 64⌉]. Where
    [tq <= ⌊64 / h⌋] and [n > z], a span is [z] blocks, counted from key 0. Any
    other call has one span.

    Each span that holds a key from the row's start up to its length keeps an
    [m], [l] and [a] of its own, and they join the first's in increasing key.
    With [mₛ], [lₛ] and [aₛ] the span's:
    - where [mₛ > m], [α = exp (m - mₛ)], [l] becomes [α l + lₛ], [a] becomes
      [α a + aₛ] and [m] becomes [mₛ];
    - otherwise [β = exp (mₛ - m)], or [1] where both are [-∞], [l] becomes
      [β lₛ + l], [a] becomes [β aₛ + a], and [m] a NaN where [mₛ] is.

    Each is one fused multiply-add. *)

(** {2:attention_bounds Bounds}

    Let [u] be the accumulator's unit roundoff and [u' = u / (1 - u)]. The error
    factor ({!Nx_kernel.section-bounds}) of [q·k] is [γ(dk + 1)].

    For a row that reads [t] keys, from its start up to its length, let [n] be
    the blocks that hold one of them. From key 0, [n = ⌈t / 64⌉], and a start
    within a block can add one. The factor of [o]'s sum is [γ(min (t, 64) + n)],
    at most [γ(t + 1)]. The [ε] of {!Nx_kernel.section-attention} is
    [e{^λu} (11 n + 11 + ln t) u' + (e{^λu} - 1) ln t + u' |lse|], [λ] being 3
    in [float32] and 5 in [float64]. [lse] alone is within that with [6 n + 10]
    in place of [11 n + 11]. *)

(** {2:attention_memory Memory}

    With [w] the bytes of an accumulator element, a call holds, until it
    returns:
    - for each thread, at most [w (128 dk + 192 dv + 8192) + 12288] bytes;
    - unless output 0 is the constant [true], [2 ⌈tk / 64⌉] bytes for each
      thread, [tq ⌈tk / 64⌉] bytes and at most 1 MiB, and, for each load that
      output 0 reads, two elements for each block of keys at each index of the
      lead axes, heads and rows along which it steps, and 16 bytes for each
      index of those axes and each block;
    - for a call of several {{!section-attention_spans}spans}, at most
      [2 w (dv + 2)] bytes for each row and span, and for 64 rows more. *)

(** {1:matrices Matrices}

    A matrix's results are a function of its values alone, whatever its batch or
    its layout. A destination of [solve_triangular] may be identical to [a] or
    [b]. The results are then those of a fresh destination.

    [qr]'s [q] is the product of [k] Householder reflectors [I - τ v vᴴ], its
    first [k] columns when reduced, whole when complete. [r]'s diagonal is real,
    of either sign. *)

(** {2:matrices_bounds Bounds}

    With [γ] as {!Nx_kernel.section-bounds} defines it, [u] the dtype's unit
    roundoff, [ε(k) = k η], [η] the dtype's least positive subnormal, [2{^-149}]
    or [2{^-1074}], [k] doubled on complex dtypes, and [|·|] taken elementwise,
    the bounds below hold. Their [ε] terms bound what rounding below the least
    normal number adds.
    - [cholesky]: [L Lᴴ = a + Δ] with
      [|Δ_ij| <= γ(n + 1) (|L| |Lᴴ|)_ij + ε(n + 1) (1 + L_jj)]. The [Upper]
      factor is the [Lower] one's conjugate transpose, bit for bit.
    - [lu]: [L U = P a + Δ] with
      [|Δ_ij| <= γ(2k) (|L| |U|)_ij + ε(2k) (1 + |U_pp|)], [p = min(i, j)] and
      [P] the rows' permutation.
    - [qr]: with [g = γ(k (2m + 10))] and [h = ε(k (2m + 10))], each column
      [a_j] has [‖a_j - q r_j‖₂ <= g ‖a_j‖₂ + √m h], and each element of
      [qᴴq - I] is at most [g] in magnitude.
    - [solve_triangular]: [(op a + Δ) x = b + δ] with [|Δ| <= γ(2n) |op a|] and
      [|δ_i| <= ε(2n) (1 + |(op a)_ii|)] for each column of [b], [op a] the
      triangle read, conjugate-transposed under [adjoint], ones on its diagonal
      under [unit_diagonal].
    - [eigh]: with [g = γ(16n)] and [h = ε(16n)],
      [‖a - v diag w vᴴ‖_F <= g ‖a‖_F + h] and [‖vᴴv - I‖_F <= g]. Each
      eigenvalue is within [g ‖a‖₂ + h] of [a]'s, with [v] or without.
    - [svd]: with [g = γ(16 max(m, n) + 100)] and [h = ε(16 max(m, n) + 100)],
      [‖a - u diag s vh‖_F <= g ‖a‖_F + h] over [u]'s first [k] columns and
      [vh]'s first [k] rows, [‖uᴴu - I‖_F <= g] and [‖vh vhᴴ - I‖_F <= g],
      reduced or complete. Each singular value is within [g ‖a‖₂ + h] of [a]'s,
      with [vectors] or without.
    - [eig]: it balances [a] into [b = D⁻¹ Pᵀ a P D], [P] a permutation and [D]
      diagonal, of powers of 2 that bring each row's norm near its column's.
      [D = I] where they are equal already, as on a normal matrix or one with
      [|a_ij| = |a_ji|]. With [g = γ(16n)] and [h = ε(16n)], [w] is the spectrum
      of [a + E] with [‖D⁻¹ Pᵀ E P D‖_F <= g ‖b‖_F + h], with [v] or without.
      Each column [v_j] has [|‖v_j‖₂ - 1| <= g] and
      [‖D⁻¹ Pᵀ (a v_j - w_j v_j)‖₂ <= (g ‖b‖_F + h) ‖D⁻¹ Pᵀ v_j‖₂]. *)

(** {2:values_alone Values alone}

    [eigh] without [v], and [svd] without [vectors], give the bits of the values
    that they give with them where the lesser extent is below 128. From there
    on, and for [eig] at any order, the two may differ. *)

(** {2:eig_order Order of [eig]'s results}

    [w] is in the order the Schur form's diagonal leaves it. Each column of [v]
    has an element of largest magnitude real, positive on complex [a].

    On real [a], the values of [w] that are not real come in adjacent conjugate
    pairs, the one of positive imaginary part first, with conjugate columns of
    [v]. A real value has a [+0] imaginary part, and its column of [v] has [+0]
    imaginary parts. *)

(** {2:matrices_memory Memory}

    A call holds, until it returns, the copies its products take
    ({!section-contraction_memory}) and, for each matrix it computes at once, at
    most one a thread, at most about this many elements of [a]'s dtype. [k] is
    the matrix's lesser extent and [l] its greater, and terms of a lower order
    in the extents are left out:
    - [n²] for [solve_triangular];
    - [288 m] for [lu];
    - [m n] for [qr];
    - [7 k²] for [eigh], [3 l k + 9 k²] for [svd] and [5 k²] for [eig], with the
      vectors or without. *)

(** {1:kernels Kernels} *)

include Nx_kernel.S

(**/**)

val one_thread : (unit -> 'a) -> 'a
(** [one_thread f] is [f ()], every call of the calling thread running its
    work on that thread alone while [f] runs, nested calls included. The
    bits are those of any threads. For tests. *)

val released_tables : unit -> int
(** [released_tables ()] is the count of tables the calling thread's calls have
    allocated with the domain lock released: those that a count of a call's
    operands, pieces or nodes sizes past what the call keeps on its stack. For
    tests. *)

val targets : string list
(** [targets] is the names of the target tables the host runs, each one's
    instructions a superset of the one's before: ["base"] first, and last
    the best, which nx.cpu runs from the start. Only the contractions' and
    linear algebra's kernels differ by table. For tests. *)

val with_target : string -> (unit -> 'a) -> 'a
(** [with_target t f] is [f ()], every call running target table [t]'s
    kernels while [f] runs, on every thread. Raises [Invalid_argument] where
    [t] is not in {!targets}. For tests, while no other domain calls
    nx.cpu. *)

val with_cache : int -> (unit -> 'a) -> 'a
(** [with_cache n f] is [f ()], every call choosing its algorithms while
    [f] runs as if the host's largest cache held [n] bytes. The bits are
    the same. For tests, while no other domain calls nx.cpu. *)

val linalg_entry : unit -> int * string
(** [linalg_entry ()] is the address of the matrix routines' entry for code
    compiled while the process runs, and the digest of [linalg_entry.h], which
    states its call. *)

val with_linalg_entry : int * string -> (unit -> 'a) -> 'a
(** [with_linalg_entry e f] is [f ()], {!linalg_entry} answering [e] while [f]
    runs. For tests, while no other domain compiles. *)

val with_two_stage : int -> (unit -> 'a) -> 'a
(** [with_two_stage n f] is [f ()], every [eigh] and [svd] of the calling thread
    while [f] runs taking the two-stage reduction from order [n], an [svd] by
    the lesser extent, with or without vectors and at every dtype, and the
    one-stage reduction below it, except inside a nested [with_two_stage], whose
    order holds until it returns. A call takes the order its thread had when it
    started. Other threads, on this domain or another, keep theirs. The bits are
    those of the reduction taken. [with_two_stage 0 f] runs [f] at the default
    crossovers. Raises [Invalid_argument] where [n] is negative or below 128 but
    not 0. For tests. *)

(** The stages of the two-stage reduction: to a band, the bulge chase from the
    band to a tridiagonal or bidiagonal matrix, and the back-transform of the
    vectors by the reflectors of both, or by a one-stage reduction's. *)
type two_stage = Band | Chase | Back

val two_stage_splits : two_stage -> int
(** [two_stage_splits s] is the count of stage [s]'s steps that the calling
    thread's routines handed to several threads since it started. A step of
    [Band] updates the trailing matrix of one panel, one of [Chase] is the whole
    chase, and one of [Back] applies one side's reflectors: an [svd] with
    vectors takes two, for [u] and [vh]. For tests. *)

val most_threads : unit -> int
(** [most_threads ()] is the most threads a job of the calling thread on at most
    32 MiB asks the host's pool for: the host's performance cores
    ({!Rig_pool.performance_cores}), and 1 under {!one_thread}. On Linux the
    pool runs it on at most the CPUs of the calling thread's affinity
    ({!Rig_pool}). For tests. *)

val floor_holds : ecx1:int -> ebx7:int -> xcr0:int -> bool
(** [floor_holds ~ecx1 ~ebx7 ~xcr0] is [true] iff a processor whose
    CPUID.01H:ECX is [ecx1] and CPUID.07H.00H:EBX [ebx7], under XCR0
    [xcr0], has what nx.cpu requires on x86-64. For tests. *)

val unique_seed : int64 -> unit
(** [unique_seed s] keys [unique]'s hash by [s] for the calls that start
    after it. For tests. *)

val unique_state : int64 array -> int64
(** [unique_state ws] is the state of [unique]'s hash after the words [ws]
    under the current seed. Rows whose words leave one state hash alike: a
    row [[|a; c lxor unique_state [|a|]|]] has the hash of every other such
    row of the same [c]. For tests. *)

(**/**)
