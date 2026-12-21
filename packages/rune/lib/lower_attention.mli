(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Attention as kernels of its own.

    {!lower} computes {!Nx.Prim.Attention} without storing anything of the pair
    loop's shape: a kernel folds each query row over its keys in tiles, with a
    running maximum, sum and accumulator of weighted values (online softmax),
    and divides at the end. A row's tiles start at the one holding its start. A
    tile of keys whose every pair of a workgroup's rows the starts, the lengths
    and the mask hide is skipped, and one whose every pair the mask shows runs
    without evaluating it. The page table skips no tile: a tile where the
    starts, the lengths and the mask show a pair runs, reading the pages of its
    keys whose entries are in range. Keys split into runs as a call without
    starts splits them.

    A kernel's code, registers and workgroup memory are bounded by its tiles,
    whatever [dk] and [dv]: it loops over the keys' tiles and the head's
    dimensions. A tile holds no more keys than the call has where its unit
    allows: on a tensor core or an FFMA micro-tile the fewest of 16, 32 and 64
    that fit and hold them, else the most that fit; elsewhere at most the call's
    keys. The kernel that folds a row's runs of keys holds one term a run: at
    most the row's tiles of keys, and the least power of two that reaches the
    target's [stream_threads] over a workgroup's threads. On a tensor core where
    one chains its accumulator and otherwise on an FFMA micro-tile, the keys'
    dimensions go in chunks of at most 256 bytes and the values' columns in
    blocks of at most 512 bytes of accumulators, 128 float32 columns, a block a
    workgroup, which computes the tile's scores for itself; the weights stay in
    the registers of the product they chain into where the core chains its
    accumulator, and otherwise go through workgroup memory, and the block's sums
    stay in registers.

    {b Numerics.} Scores, their maxima and sums, the weights and [lse] compute
    in the accumulator, in base 2: each score is multiplied by [log₂ e] and
    exponentiated by [exp2], and [lse] is [(m + log₂ l) ln 2] for the row's
    maximum [m] and sum [l]. A row's weights are each [2{^x - m{_t}}] at its
    tile's running maximum [m{_t}], times one [α = 2{^m{_t'-1} - m{_t'}}] for
    each later tile [t'] where the maximum rose. The arguments' roundings sum to
    one rounding of [x - m], as in a two-pass softmax, and each rise adds an
    [exp2] and a product, [(2E + 1) u] for [E] the ulps of {!Nx.exp2}; the sum
    [l] adds one rescale a tile, of at most 16, 32 or 64 keys. Together these
    stay within the bound rune's {!Nx.logsumexp} states
    ({!Rune.section-numerics}) for rows of several tiles of at least 9 keys; a
    row of one tile takes no rescale. On a tensor core each weight rounds once
    to [v]'s dtype before the value product, which sums in the core's order; on
    an FFMA micro-tile each [acc] sums its products in key order, each weight in
    the accumulator. A pair the program's output 2 drops counts in [l] and
    weighs [0] in the value product, as in each kernel of {!linear}. Keys split
    into runs fold the runs' states in order, one rescale and one addition more
    a weight. [o] is [acc / l] rounded once into its dtype. A tile skipped holds
    no visible pair; a NaN or an infinity at a hidden or dropped key within a
    row's [\[start, length)] reaches [o] only through a tile that runs, and one
    outside it, or a table entry of a page holding no key of it, never does.

    {!linear} computes the derivative's transpose as three kernels: [δ] by rows,
    then [q̄] by query rows over their keys and [k̄] and [v̄] by keys over their
    group's rows, each pair's weight recomputed from [lse] and no sum split
    across workgroups. The kernels compute seven products a tile of pairs: [S],
    [dP] and [q̄] for [q̄], and [S], [dP], [k̄] and [v̄] for the keys' kernel. Where
    the keys' kernel passes the workgroup memory or a budget of a thread's
    registers, on CUDA past 144 dimensions, [k̄] and [v̄] take a launch each,
    which computes [S] again. On a tensor core a sum that alone passes that
    budget, on CUDA [q̄]'s and [k̄]'s past 224 dimensions, is cut into two to four
    blocks of columns, a block a workgroup, each of which computes [S] and [dP]
    again. No split changes a bit. A call over values of no column, whose output
    is its [lse], takes no [v̄] kernel and no [dP]. Its [lse], [q̄] and [k̄] are
    the bits of the same call over values with [ō = 0] where both calls' tiles
    hold as many keys, in as many runs, and their derivatives' tiles as many
    keys and rows. A tile's keys share workgroup memory with their values'
    block, so values of more columns may take fewer keys a tile, and then the
    bits may differ; both calls hold the bound rune's Numerics section states.
    Each product runs on {!lower}'s unit. On a tensor core the weights and the
    scores' cotangents round once to the operands' dtype. On an FFMA micro-tile
    they stay in the accumulator and each sum adds its terms in [K]'s order; the
    query rows' or keys' operands are copied into workgroup memory at most 128
    bytes of a row at a time, and the pairs go in tiles of 32, 16 or 8 keys or
    rows, 16 first past 64 dimensions, the first whose workgroup memory and
    accumulators fit. Each sum adds in a fixed order of the shapes and the
    target. Where four blocks do not fit, on CUDA past 352 dimensions of keys
    and values, and on an FFMA micro-tile past 160 of either, the derivative's
    default computes it, as products over the stored weights. On an idle RTX
    5000 Ada the tensor core's kernels take, over 8 heads of 2048 rows, 0.49 of
    the default's time at 256 dimensions and 0.92 at 352, and over 1024 batches
    of 4 heads of 40 rows up to 1.2 of it, where the operands' way from device
    memory is the time. Past 64 dimensions on an FFMA micro-tile, a call of
    whole vectors of 4 dimensions, of at least 256 keys and at least 256 query
    rows over the heads that share a key head, takes the default while the
    weights it stores, rows by keys over every lead index and head in the
    accumulator, hold at most 2 GiB. *)

open Tolk

val lower :
  device:Ops.device ->
  renderer:Renderer.t ->
  ('v 's 'd. ('v, 's, 'd) Nx.t -> Ops.t) ->
  'r Nx.Prim.t ->
  Ops.t array
(** [lower ~device ~renderer node op] is the node of [o] and of [lse] of the
    [Attention] [op], computed on [device] by kernels [renderer] renders, each
    operand [x] read from [node x]. Where [op] has no row, no key or no key
    head, [o] is zeros and [lse] is [-∞] and no kernel runs.

    Raises {!Lower_arith.Unlowered} where [op] has pairs ({!pairs}) and
    [renderer] has no workgroup memory, as a host's, which computes such a call
    by its default ({!Attention.forward}). Raises [Invalid_argument] if [op] is
    not an [Attention]. *)

val pairs : 'r Nx.Prim.t -> bool
(** [pairs op] is [true] iff the [Attention] [op] has a row, a key and a key
    head. {!lower} computes one of none by no kernel, on any target.

    Raises [Invalid_argument] if [op] is not an [Attention]. *)

type operand = Nx_array.Dtype.any * int array * Ops.t
(** The type for an operand of the derivative: its dtype, shape and node. *)

val linear :
  device:Ops.device ->
  renderer:Renderer.t ->
  Attention.spec ->
  transposed:bool ->
  operand array ->
  operand array ->
  Ops.t array option
(** [linear ~device ~renderer spec ~transposed data args] is the nodes of
    {!Attention.linear}'s results, computed on [device] by kernels [renderer]
    renders, where it has them: dense keys, forward values of a column or
    more, [o] of the query's dtype, no load [spec.tangents] marks, keys of a
    dimension or more, rows and keys, on a unit {!lower}'s kernels take, within
    its workgroup memory and their budget of registers: a tensor core that
    chains its accumulator, in at most four blocks of columns, or an FFMA
    micro-tile, to 160 dimensions, in tiles of 8 keys or rows or more, and not
    over long heads past 64 dimensions whose weights fit the default's bound.
    Elsewhere it is [None], and the derivative computes as its default. *)

(**/**)

val forward_tiles :
  Renderer.t ->
  Nx_array.Dtype.any ->
  q:int array ->
  k:int array ->
  dv:int ->
  (int * int) option
(** [forward_tiles r dt ~q ~k ~dv] is [(keys, runs)] of {!lower}'s kernel on
    [r]'s tensor core for dense queries and keys of [dt] shaped [q] and [k],
    [[lead…; heads; rows; dims]], values of [dv] columns and a float32
    accumulator: the keys a tile holds and the runs each row's keys split
    into. It is [None] where the call takes no core, whose tiles hold 32 keys,
    or the call's keys where fewer, and whose runs do not depend on [dv]. *)

val derivative_tile : Tc.t -> wide:bool -> int
(** [derivative_tile tc ~wide] is the keys or rows a tile of {!linear}'s
    kernels holds on [tc], a whole number of steps of its [N] and [K]; [wide]
    for keys or values past 64 dimensions, or where the kernels copy a tile
    into workgroup memory while they compute on the one before. *)

val lower_linear :
  device:Ops.device ->
  renderer:Renderer.t ->
  transposed:bool ->
  ('v 's 'd. ('v, 's, 'd) Nx.t -> Ops.t) ->
  'r Nx.Prim.t ->
  Ops.t array option
(** [lower_linear ~device ~renderer ~transposed node op] is {!linear}'s nodes
    of the [Attention] [op]'s derivative at its own [o] and [lse] ({!lower}),
    each operand [x] read from [node x], where [renderer]'s target takes the
    derivative's kernels: where [transposed], the query's, keys' and values'
    cotangents for cotangents of ones of [o] and [lse], else the tangents of
    [o] and [lse] for tangents of ones of the query, keys and values. They are
    the kernels a compiled gradient or jvp runs, made without a device, for the
    suites to render on the host. [None] for paged keys, and where {!linear}
    is.

    Raises [Invalid_argument] if [op] is not an [Attention]. *)

(**/**)
