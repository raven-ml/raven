(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Gathers, scatters, folds, assemblies, sorts and numberings as tolk
    graphs.

    Each function takes nodes as {!Lower_arith} holds elements and computes what
    {!Nx_kernel.S} states of its operation. Every shape must be static.

    {b Numerics.} These bounds implement the indexing rows of
    {!Rune.section-numerics}. A gather, a scatter by [Set], an assembly and a
    sort move elements, so they give the bits of nx's kernels, a NaN's sign and
    payload included. So does a scatter where no update lands. A scatter by
    [Max] or [Min] gives nx's bits except at a NaN result, which may be any NaN,
    of one NaN part or two for a complex number, and at a boolean [true] that no
    update changes, which may keep the operand's byte where that is not [1]. A
    scatter by [Add] wraps integers exactly. Where [n] updates [u1], …, [un]
    land on an element [x], the float sum of [x] and those updates adds in the
    carrier ({!Nx_kernel.carrier}) in an association {!scatter} chooses, and
    rounds once. Before that rounding it is within [γ(n) (|x| + Σ |ui|)] of the
    exact sum, where [γ] is as {!Nx_kernel.section-bounds} defines it for the
    carrier. Each part of a complex sum is such a sum. The sum is [-0] where [x]
    and every [ui] are [-0], and [+0] for other terms whose sum is zero. A fold
    of [m] terms [ti] sums them as a scatter's [Add] does, within
    [γ(m - 1) Σ |ti|]. It is [-0] where every [ti] is [-0], and [+0] where it
    has no term. It rounds a narrow float once, from [float32], while nx's
    kernel rounds each of its additions. *)

open Tolk

val gather : Nx_array.Dtype.any -> axis:int -> Ops.t -> Ops.t -> Ops.t
(** [gather d ~axis idx x] is [x], a value of [d], read at the [int64] positions
    [idx] along [axis], as {!Nx_kernel.S.gather} states. It has [idx]'s shape,
    and zero bits where a position lies outside the axis. Each element is one
    indexed load, except where [idx] has [x]'s rank, along an axis other than
    [axis] where both repeat: there one element is loaded and expanded. *)

val scatter :
  ?dst:(Ops.t -> Ops.t) ->
  ?changes:(Ops.t -> bool) ->
  host:bool ->
  unique:bool ->
  Renderer.t ->
  Ops.device ->
  Nx_array.Dtype.any ->
  Nx_kernel.combine ->
  axis:int ->
  idx:Ops.t ->
  updates:Ops.t ->
  Ops.t ->
  Ops.t
(** [scatter ~dst ~changes ~host ~unique ren device d combine ~axis ~idx
     ~updates into] is [into], a value of [d], with [updates] combined by
    [combine] at the positions [idx] holds along [axis], as {!Nx.Prim.Scatter}
    states: [idx] and [updates] are [into] with [axis] replaced by one axis or
    more, which the kernel walks as one, in C order. It is for a program on
    [device], whose kernels compile for the host's processors where [host] holds
    ({!Tolk_engine.target}) and are rendered by [ren]. [unique] is the caller's
    promise that no two updates target one element: where two do, the result
    there is unspecified. Without it, under [Set], the last update in C order of
    [updates] wins.

    For [n] positions and [k] updates along [axis], nx's kernel stores [n + k]
    elements. The scatter combines the updates in a kernel of its own, into
    storage that holds [into], each thread walking its updates in C order:
    [n + k] work at each index of the other axes where [host] holds, and at most
    [n + r k] elsewhere, for [r <= min n k] runs of positions, as many as keep
    [ren]'s [stream_threads] busy; [n] of it fills the storage. A thread walks
    every update whatever [r], so threads may take [h] chunks of [⌈k / h⌉]
    consecutive updates each, each chunk combined apart into storage of its own,
    which a reduction along the chunks then combines with [into]: a walk of
    about [k / h] updates, [h m] more work for the [m] elements of [into], and
    up to two more kernels. That storage holds [h m] elements: at most
    [stream_threads] where [host] holds, and elsewhere at most [stream_threads]
    or the elements of [updates], whichever is more. The threads take chunks
    where they shorten the walk by more than the two kernels and the reduction
    ({!plan}). An element then takes [Set]'s last update and [Max]'s or [Min]'s
    extreme as in C order, and [Add]'s sum of each chunk's updates in C order,
    the chunks' sums in an association {!Lower_reduce.reduce} chooses. A narrow
    float's [Add] sums in [float32]: in one chunk, in a copy of [into], with a
    byte per element of [into] that marks where updates land.

    On a GPU, updates that target distinct elements take no walk: a thread for
    each combines it into its element, [n + k] work. That holds under [unique],
    for every combine but a narrow float's [Add], and for a [Set] of rows,
    positions an expansion repeats along every axis after [axis], where each
    thread of the walk would take more than [2 √k] updates and within the bounds
    {!election} states. Such a [Set] first elects its rows: in one kernel, each
    row's position is compared with those of the later rows at its index of the
    axes before [axis], [p k{^2}] comparisons for [p] such indices, and each row
    a later one overwrites is dropped. Each target then takes one update, the
    last in C order, as the walk gives it. A walk of chunks of at most [2 √k]
    updates is about as short as the election; below the bounds the walk is
    shorter than the election's launch, and above them the comparisons outnumber
    the walk's steps. The host always walks.

    A scatter in chunks and a narrow float's [Add] give a value, as other
    operations do. Any other scatter combines into [dst v], storage of [v]'s
    dtype and element count that holds [v], [into]'s parts flat in C order, and
    the result is that storage once combined. No value but the result may lie in
    it once the scatter's kernel runs. [dst] defaults to a fresh buffer that [v]
    is stored into. A caller may put storage that holds [into] already in place
    of [dst v] in the graph, as a donated argument's or a loop's carry's: the
    scatter then fills nothing, and what reads that storage as it was before the
    kernel reads it first, or through a copy tolk makes
    ({!Tolk.Schedule.create_schedule}).

    The result of a [Set] in chunks reads [updates] as a value. Any other
    scatter's kernel reads them through the movements that view them where they
    view storage that starts where its parameter assumes, without storing them
    first. Updates that view a computed value, or that view through a pad or a
    symbolic movement, are stored first, as are those that view a storage [b]
    where [changes b], which a scatter may write over: a kernel that read it
    while it wrote there would read a copy of the whole storage. [changes] holds
    of none by default.

    Raises {!Lower_arith.Unlowered} for a boolean [Add]. *)

val fold :
  Nx_array.Dtype.any -> Nx_kernel.pad -> int iarray -> Ops.t -> Ops.t
(** [fold d pad shape x] is the adjoint, applied to [x], of a [Padded] load by
    [pad] from a value of [d] and [shape], as {!Nx_kernel.S.fold} states. [x]
    has the load's result shape. Its work is [O(size·(l·step + n))] at each
    index of the other axes, for [l] windows of [size] elements [step] apart
    over an axis of [n].

    Raises {!Lower_arith.Unlowered} for a boolean [d]. *)

val assemble :
  ('v, 's) Nx_array.Dtype.t ->
  'v ->
  int iarray ->
  (Nx_array.Move.range iarray * Ops.t) list ->
  Ops.t
(** [assemble dt fill shape pieces] is the value of [dt] and [shape] made of
    [pieces], as {!Nx_kernel.S.assemble} states. Its element at an index is that
    of the last piece whose region holds the index, or [fill] where none does.
    Each piece selects its elements over the earlier ones, making [p N] selects
    for [p] pieces of [m] elements in all into [N] elements, each over every
    piece's node at that element: a kernel computes each piece at every element
    unless tolk folds its mask away. nx's kernel stores [N + m]. For no piece,
    or one over its background (the fill, or a first piece whose region is all
    of [shape]) that reads storage as it lies, each element loads at most two
    values and computes only its background. *)

val sort :
  launch:int ->
  Nx_array.Dtype.any ->
  axis:int ->
  descending:bool ->
  k:int option ->
  Ops.t ->
  Ops.t * Ops.t
(** [sort ~launch d ~axis ~descending ~k x] is the elements of [x], a value
    of [d], sorted stably along [axis], then their [int64] positions, as
    {!Nx_kernel.S.sort} states; with [Some k], the first [k] of each slice.
    Each slice sorts by a bitonic network over its keys packed above their
    positions, one pass per 32 bits of key: [O(n log² n)] work and about
    [log² n / 2] kernels a pass for [n] elements, two passes for a 64-bit
    dtype or [complex64], four for [complex128].

    A first [k] of keys of at most 32 bits takes the cheapest of three forms,
    a launch costing [launch] comparisons ({!Lower_reduce.launch}): the
    network; [k] rounds, each the least key past the last round's, a kernel
    of [n] comparisons a slice, two where tolk splits a long slice's
    reduction; or each key's rank, the count of the keys that precede it,
    then the first [k] ranks, two kernels of [n (n + k)] comparisons a
    slice.

    Raises {!Lower_arith.Unlowered} for an axis of more than [2{^31}]
    elements. *)

val unique :
  host:bool -> Renderer.t -> Ops.device -> size:int -> Ops.t -> Ops.t array
(** [unique ~host ren device ~size keys] is the numbering of the rows of the
    [int64] node [keys], of [[n; w]], as {!Nx_kernel.S.unique} states: [ids],
    [first] and [counts] of [size] entries, and [count], 0-d, for a program
    on [device] whose kernels compile for the host's processors where [host]
    holds and are rendered by [ren]. It sorts the rows stably by {!sort}, a
    sort of [n] [uint64] words for each column, then scatters by {!scatter}:
    [O(w n log² n)] work.

    Raises {!Lower_arith.Unlowered} for more than [2{^31}] rows. *)

(**/**)

val plan :
  host:bool -> Renderer.t -> p:int -> n:int -> q:int -> k:int -> int * int
(** [plan ~host ren ~p ~n ~q ~k] is the runs of positions and the chunks of
    updates that {!scatter} takes for [into] of [m = p·n·q] elements, an axis of
    [n] between [p] and [q], under [p·k·q] updates. The chunks are at most [√k],
    or, on a GPU where that is more, as many as [stream_threads] hold partials
    for and as leave each [n] updates. *)

val election : Renderer.t -> p:int -> n:int -> q:int -> k:int -> bool
(** [election ren ~p ~n ~q ~k] is whether a GPU's [Set] {!scatter} of rows
    into [into] of [p·n·q] elements, an axis of [n] between [p] and [q],
    under [k] rows of [q] updates at each of the [p] indices, elects its
    rows; where it does not, it walks. It elects where {!plan}'s chunks hold
    more than [2 √k] updates each, from 16 rows to [2{^30}] comparisons
    [p k{^2}]. *)
