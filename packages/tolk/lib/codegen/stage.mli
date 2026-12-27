(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Staging a tensor core's operands through shared memory, and a product's
    operand through a panel on the host ({!section-panels}).

    A tensor core ({!Op.Wmma}) reads each operand as fragments of a tile: the
    box of addresses its index spans over the workgroup's threads and the
    thread's lanes, at each trip of the loop of its sum. Read from global
    memory, each warp loads its own fragments in a few bytes at a time, and
    warps that share a tile load it again. Staged, every thread of the workgroup
    copies the tile into memory the workgroup shares, [16] bytes at a time, once
    a trip, and the cores read their fragments back from it:

    {v
      global  ──copy, 16 bytes a thread──▶  shared, swizzled  ──▶  fragments
    v}

    Staging moves values and never rounds them: a staged kernel computes the
    bits of the kernel of the same optimisations unstaged.

    {b Two stages.} Where the target copies asynchronously
    ({!Renderer.staging}), the copy of the next trip's tile overlaps this trip's
    cores, in a second slot:

    {v
      before the loop:  copy chunk 0 into slot 0;  barrier
      trip k:           copy chunk k + 1 into slot (k + 1) mod 2
                        read slot k mod 2, compute;  barrier
    v}

    One barrier a trip retires every read of slot [k mod 2] before trip [k + 1]
    overwrites it, and publishes chunk [k + 1] before it is read. The barriers
    are the ones code generation places between a store to shared memory and the
    reads after it. The loop's first copy runs before each run of the loop, at
    each trip of every serial loop around it. A tile that steps through several
    loops, as an operand summed over heads and then a head's width does, steps
    through them as one loop of trips counted outermost first, the trip after an
    inner loop's last being the next outer trip's first, where one node closes
    them all, their extents are constant and that node closes no other loop
    inside the outermost; it copies in one stage otherwise. So does a tile whose
    index or gate loads at a place its loops move, as a mask over the summed
    axis: the next trip's part is read only once that trip runs. Numbers at a
    place no loop moves, as the rows and the expert of a routed product's block,
    leave it two stages. Without asynchronous copies a single stage copies each
    trip's tile at the start of the trip. *)

val depth : ?used:int -> Renderer.t -> int list -> int
(** [depth ~used ren tiles] is the number of stages a core whose staged
    operands' tiles hold [tiles] bytes takes on [ren], beside [used] bytes
    (default [0]) of shared memory other cores take: [2] where [ren] copies
    asynchronously and two stages fit {!Renderer.t.shared_max}, [1] where one
    does, and [0], staging nothing, where neither does, where [tiles] is empty
    or a tile holds less than one copy of [16] bytes, or where [ren]'s cores
    read global memory ({!Renderer.staging}'s [Direct]). *)

val operands : Renderer.t -> Ops.t -> Ops.t
(** [operands ren sink] is the kernel [sink], whose optimisations are applied,
    with each tensor core's operands staged ({!depth}) that read global memory
    through an index whose terms that read the workgroup's threads and the
    thread's lanes form a dense box of strided dimensions: each element read
    once, and none of those terms reading another range. One dimension of the
    box may be gathered rows: a term [c · t] whose [t] reads the threads and
    lanes only through one load of global memory, a row map, whose own index's
    terms form one dimension of the box. Each copy loads its row's entry of the
    map and reads that row, so the operand's rows are gathered once a workgroup;
    such a tile is staged only where several warps read it: where a local range
    of the workgroup does not move the operand's index. A gate on such an
    operand, its index's validity or a selection of [0], copies [0] where it
    fails. An operand's tile steps through every serial loop of more than one
    trip that its index reads, its row map's included, but the steps of a trip,
    which it takes whole, and a core whose copied tiles step through different
    loops stays unstaged. A gate that a further loop moves stays at the read,
    and the copy is made without it. An operand computed elementwise from loads
    of global memory, and not {!decoded}, is staged where some of its loads that
    read the threads and lanes read such a box, and each that reads none reads
    fewer of the threads' and lanes' elements than the box of most elements. The
    loads whose tiles step through the loops of its tile of most elements are
    copied, where those are the loops of each operand that is a load, and the
    others stay loads, as a per-head scale stays while the core's loop runs
    within a head, and as a norm's scale and shift stay beside its normalised
    rows where their gate over a padded axis reads lanes their own box does not
    hold; the operand computes on the copies as it did on the loads. Rows
    gathered through a map of row indices, which hold no box and read at least
    as many of the threads' and lanes' elements as the map's, keep their operand
    unstaged.

    A {!decoded} operand is staged where [ren] copies asynchronously
    ({!Renderer.staging}) and each of its loads is copied or held. A load is
    copied where every copy of its tile a trip is one asynchronous copy of [16]
    bytes: its innermost dimension contiguous in whole copies, and every other
    term of its address and its storage's start multiples of [16] bytes, the
    index read simplified. A load whose copies a trip are not so is held where
    its one loop moves it by at most a line of [128] bytes over all its trips:
    its tile over the threads, the lanes and that loop, one run of whole copies,
    is copied once before the loop into shared memory, which the operand reads
    at each trip. A tile is held only where the operand has copied loads and
    each is staged, so that none is left to the L1 that shared memory shares an
    SM's store with, and in the shared memory every core's stages leave. The
    first trip's reads wait for the held copies at the barrier of the stages'
    first copies.

    The loops of a kernel it stages run in order ({!Ops.Axis_type.Loop}),
    whatever they were: a trip writes the cells of shared memory that an earlier
    one read.

    An operand whose terms mix the box's ranges with others otherwise stays
    unstaged, as do the cores of a kernel that holds other shared memory or
    reduces across threads. *)

val admits : Renderer.t -> Ops.t -> bool
(** [admits ren sink] is [true] iff {!operands} stages every operand of each
    tensor core of [sink] on [ren], a computed operand through the loads it
    copies, tiles permitting ({!depth}): the question the heuristic asks before
    it gives a core the staged tile ({!Heuristic.hand_coded_optimizations}). *)

val stages_product : Renderer.t -> Ops.t -> bool
(** [stages_product ren sink] is [true] iff {!operands} stages a sum of products
    of [sink] that a thread computes in its registers, a multiplication a sum of
    [Add] reduces, and every such product it stages takes two stages ({!depth}).
    It stages one where [ren] copies asynchronously ({!Renderer.staging}), the
    kernel holds no other shared memory and reduces across no threads, neither
    operand is {!decoded}, and each tile it copies reads the sum's lanes in its
    innermost dimension, contiguous, while every other dimension of the tile
    moves first with a thread: adjacent threads read adjacent rows, a copy's run
    along the sum ({!type-product_tile}), which {!layout} places on different
    banks. Such a product is staged as a core is: its operands' tiles copied as
    {!operands} copies a core's, the product reading them back. Its loop takes
    trips of several steps: the most, at most 32 values of the sum a trip, that
    leave two trips, keep the blocks of the sum's running sums whole
    ({!Chains.block}) and whose two stages fit {!Renderer.t.shared_max}. The
    steps are a loop inside the trips that the tiles take whole, so each output
    adds the same terms in the same order as the loop unstaged. A load that two
    products read, as a SwiGLU's two projections read one input, is copied once,
    by the first, and the second reads that tile. *)

val stages_every_product : Renderer.t -> Ops.t -> bool
(** [stages_every_product ren sink] is {!stages_product} of [sink] with its
    staged products' loops in trips of several steps, as {!operands} copies
    them: every product's tiles of a trip, beside the others', fit their stages.
    [stages_product] asks it of each step's tiles, which fit wherever one
    product's do. *)

type product_tile = {
  threads : int * int;  (** The workgroup's threads along M and along N. *)
  outputs : int * int;  (** A thread's outputs along M and along N. *)
  run : int;  (** The values of K a thread unrolls: a copy's. *)
}
(** The shape of a staged product's tile ({!stages_product}). *)

val product_tile :
  Renderer.t ->
  itemsize:int ->
  sizes:int * int * int ->
  short:bool ->
  product_tile option
(** [product_tile ren ~itemsize ~sizes:(m, n, k) ~short] is the tile of a staged
    product ({!stages_product}) of [m] rows by [n] columns over [k] values,
    whose operands of [itemsize] bytes are laid out along K; [None] where [ren]
    copies no tile in two stages, or where [k] takes neither run below. A
    workgroup takes 16 threads along M and 8 along N. A thread holds 8 by 8
    outputs, 4 by 4 where [short], or along an axis the least power of two with
    which the threads hold all of it, where that is fewer; there is no tile
    where one output each does. K is unrolled by a copy's run: the values of a
    copy of [16] bytes where they divide [k] at least twice, else of a copy of
    [8] bytes where they divide [k] and [k]'s values take at least [256] bytes,
    since such a copy moves half as much. Each output axis splits into its
    threads first, so that they take its adjacent rows, then its outputs, and is
    padded to their product where that does not divide it. *)

val steps : Renderer.t -> Ops.t -> k:Ops.t -> int
(** [steps ren sink ~k] is the least count of steps of the range [k] a trip at
    which each row of the tiles {!operands} copies from global memory covers a
    sector of [32] bytes, the unit in which an asynchronous copy reads global
    memory, where [k] steps the row along its innermost dimension, [k] keeps
    more than one trip and the cores' stages keep their depth ({!depth}). It
    divides [k]'s extent, and is [1] where no tile reads a row so, no such count
    exists, or [ren] copies no tile asynchronously ({!Renderer.staging}). A row
    of [16] bytes a trip, as MXFP4's codes are at [32] values a trip, reads each
    sector at two trips. The heuristic upcasts the core's [K] by that count
    where the core keeps the unstaged splits
    ({!Heuristic.hand_coded_optimizations}). *)

val warp_tile : int
(** [warp_tile] is the rows and the columns of the outputs a warp of a staged
    core holds at most ({!tile}). *)

val tile :
  Renderer.t ->
  Ops.t ->
  Ops.wmma ->
  core_threads:int ->
  workgroups:int option ->
  sizes:int * int * int ->
  axes:Ops.t * Ops.t * Ops.t ->
  in_run:(int -> bool) ->
  (Opt.t list * bool) option
(** [tile ren sink w ~core_threads ~workgroups ~sizes:(n, m, k) ~axes ~in_run]
    is the optimisations of the staged tile of the tensor core of [sink] whose
    argument is [w], pads and splits ({!Opt.t.Padto}, {!Opt.t.Split}) whose
    [axis] is [0], [1] or [2] for the core's N, M and K, in the order to apply
    them, and whether the core has two stages and a known count of workgroups,
    when {!admits} and {!depth} stage the core; [None] otherwise, as for a core
    reading gathered rows, whose warps the core does not yet split. [n], [m] and
    [k] are the sizes of those axes as the core leaves them, [0] when unknown,
    [axes] their ranges, and [workgroups] the kernel's, if known. A warp holds
    {!warp_tile} by {!warp_tile} outputs; a workgroup takes 2 by 2 warps where
    [M] and [N] divide by 2, one on each of the four schedulers of an NVIDIA SM
    since Volta, and [K] is unrolled to 32 elements a trip where it divides. The
    stages [s] are those {!operands} copies: {!depth} of the tiles its loads
    copy, at their types, beside the stages of the kernel's earlier cores, and
    one where the tiles step through no loop or loops that are no nest, or an
    index or a gate loads at a place that they move. While the kernel keeps
    fewer than [core_threads / s] threads, the warp tile halves, [M] then [N],
    down to half of {!warp_tile} a side: a pipeline overlaps a warp's copies
    with its cores, so it needs fewer warps in flight. Where neither the whole
    warp tile's upcast of [N] nor its half divides [n], [N] is first padded to a
    multiple of the whole tile's ({!Opt.t.Padto}): its padded columns multiply
    zeros into outputs never stored, and every plan divides it. [M] pads the
    same way where no operand reads its rows in runs, so that [in_run] holds of
    its padded count of tiles; rows in runs already have a plan, a warp's tiles
    falling to what a run holds.

    Where [ren] states its compute units and the bytes a unit keeps in flight
    ({!Renderer.t.units}, {!Renderer.t.in_flight}), the core has two stages and
    [workgroups] is known, the tile follows them. Past that plan, where its
    accumulators take at most {!Chains.held} bytes a thread and so are blocked
    into running sums, the warp tile halves on, [M] then [N] in turn, down to
    the core's own, and the plan whose busiest unit copies the fewest bytes a
    trip is taken: [⌈g / units⌉] of the plan's [g] workgroups, each copying its
    rows of each operand. [K] is then unrolled to the least depth from 32
    elements at which those copies reach [in_flight], or the deepest where none
    does, among the depths that keep the stages and the blocks of the sum's
    running sums, where [K] is its sum's innermost range; it stays at 32
    otherwise. Each output so sums the same terms in the same order whatever the
    plan and the units, and [K] is never split among a workgroup's warps.

    [in_run u] is whether [u] of the core's tiles of rows read one value of an
    operand: [M]'s upcast falls by one tile, and its local split is left out,
    while it does not hold, so that a run of three tiles takes one warp. *)

(**/**)

val layout : itemsize:int -> cols:int -> Ops.t -> Ops.t -> Ops.t
(** [layout ~itemsize ~cols col row] is the offset in a staged tile of the
    element at [col] in [row], rows of [cols] elements of [itemsize] bytes: each
    row's [16]-byte chunks permuted by an XOR with bits of [row], so that the
    [16]-byte chunks of eight consecutive rows at one column, and eight
    consecutive chunks of the tile in row order from a multiple of eight, fall
    on eight different [16]-byte slots of a [128]-byte line of shared memory's
    banks. A row that is no whole number of [16]-byte chunks, or of items of
    more than [16] bytes, is laid out in order, [row · cols + col]. *)

(**/**)

(** {1:panels Panels on the host}

    A product with an operand decoded from integer codes, as a quantised
    matrix's is, decodes each value in every tile of outputs that reads it: 64
    rows in tiles of 8 decode it 8 times. Staged, the values the operand takes
    within one trip of the output loops it reads, its {e panel}, are decoded
    into a buffer on the stack of the thread that computes them, and the trips
    of the other output loops, the {e row tiles}, read them back, as a packed
    panel of a matrix is reused across the rows of the other (Low et al.,
    "Analytical Modeling is Enough for High Performance BLIS", ACM TOMS,
    §4.3.2).

    A plain operand is staged too where vectors read it apart, as a matrix
    stored [[out; in]], whose columns they gather, or a wide one stored
    [[in; out]], whose terms lie far apart: the copy gathers each value once,
    and the row tiles read vectors that lie one after another.

    Row tiles run in groups, each with its own copy of the panel. One loop runs
    over the groups of every panel, which a launch shares among the host's
    cores:

    {v
      for each panel's columns, and each group of row tiles:    (the launch)
        for the sum's ranges and lanes:  panel <- operand
        for each row tile of the group:
          sum the product, reading the panel
    v}

    A panel lies in rows of its sum's ranges. Its fastest lanes are the widest
    of the output's, which the sums compute as a vector, so each step of a sum
    reads whole vectors of it.

    The panels of long sums do not fit a thread's stack. Such a sum runs block
    by block ({!Chains}): a group copies the panel of one block, adds that block
    to the totals of each of its row tiles, which wait in a buffer beside the
    panel, and goes on to the next. The order of the sum stays the same. *)

val decoded : Ops.t -> bool
(** [decoded o] is [true] iff [o] converts integer codes into floats, by a cast
    or a bitcast, outside any access's address: integers that a load of integer
    storage gives, through integer arithmetic alone. A float's bits read as an
    integer, as a bfloat16's sign is selected, are no codes. *)

val panels : Renderer.t -> Ops.t -> Ops.t
(** [panels ren sink] is the kernel [sink], whose optimisations are applied,
    with operands of its sums of products staged, to the same bits. It is [sink]
    where [ren] does not target the host (["CPU"]) or states no thread's frame
    ({!Renderer.t.private_max}), or the output loops have no constant bounds or
    are no nest.

    An operand is staged where its panel fits the frame beside the kernel's
    other registers ({!check_frame}), and
    - it is {!decoded}, and at least 2 row tiles read the panel; or
    - the sums' vectors fill a register and read it apart, and at least 8 row
      tiles read each of at least 8 panels.

    Where the panels of all such operands do not fit together, sums run block by
    block: an operand takes the panel of a block, and its sum the totals of a
    group. A sum that another sum holds, or whose loops a row tile bounds, does
    not.

    Vectors read an operand apart, in a sum of several trips, where it lies
    - at unit stride along them, its terms at least 1 KiB apart;
    - at unit stride along the sum, of more than 64 trips; or
    - at unit stride along neither, as along a padded axis, each of whose lanes
      is clamped to the last real one.

    Decoded operands are staged first, then those whose panel of the whole sum
    is larger, while they fit and read no output loop the first does not. A
    launch then runs at least 64 groups where the row tiles allow, of at most
    128 row tiles and at least 4, 8 with a plain operand, or all there are.
    Groups differ by at most one row tile. *)

val packs : Renderer.t -> Ops.t -> bool
(** [packs ren sink] is [true] iff a tile laid out for panels serves [sink]:
    some operand that is not {!decoded} repays a panel, and {!panels}[ ren sink]
    stages every such one. *)

val check_frame : Renderer.t -> Ops.t -> unit
(** [check_frame ren sink] checks that the kernel [sink]'s register storage, its
    {!Dtype.Reg} buffers and stages, fits the bytes [ren] states a thread's
    frame holds ({!Renderer.t.private_max}), past which the thread fails with no
    word from below tolk.

    Raises [Invalid_argument] naming the device and the bytes, and the bytes of
    register stages, which cannot move to storage, if any, where it does not
    fit. *)
