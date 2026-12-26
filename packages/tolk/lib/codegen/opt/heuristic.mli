(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Hand-coded kernel optimisations.

    Rules of thumb that pick a kernel's optimisations ({!Opt.t}) from its shape
    and accesses, without measuring it. A reduce axis is one a reduction closes;
    the upcastable axes are the global, local and weak axes of a known size that
    no reduction closes, and the unrollable axes those that one does. An unroll
    is an upcast of a reduce axis. A bound, stride, tile or divisor that is a
    constant of a type other than the weak ones, a cast of a weak one
    ({!Ops.is_literal}), is read as its value, so the optimisations do not
    depend on the integer type of a kernel's ranges and index.

    A kernel holding a range of size 0, which does no work along it, takes no
    optimisation. Otherwise the first of these that applies decides:

    - the {{!section-rows}row layout}, for a kernel marked a row kernel
      ({!Ops.kernel_info}'s [row]), the layout {!row} finds for it;
    - {{!section-streaming}streaming}, when the reuse of the streamed operand is
      at most 32, the contraction sums at least 8 values an output for each
      thread of a SIMD group ({!Renderer.t.simd_threads}), 256 on CUDA, or a
      number not known, and does at most the renderer's
      {!Renderer.t.per_byte_first} multiply-adds per byte of the buffers the
      streamed operand reads, or a number not known: the product of its output
      and contracted axes' sizes against the bytes of each buffer once, unknown
      when a size is symbolic or the operand reads a buffer that is not a
      parameter. A reuse past 16 streams only when no tensor core of two stages
      over a known count of workgroups ({!Stage.tile}) applies, whatever its
      threads, since the streamed operand is then read in several passes. Where
      the streamed operand is decoded ({!Stage.decoded}), a reuse past 1 streams
      only when no tensor core applies: a core decodes each value once, as a
      stream of up to 16 rows does, and multiplies the rows in its instruction
      where the stream multiplies each on its lanes;
    - a {{!section-cores}tensor core}, where the kernel has no contraction or
      its first reduce, which {!Opt.Tc} takes, is the contraction. The core
      takes one of its reduce axes, and the others stay loops around it, unless
      an unstaged core's operand reads one inside the core's [K]
      ({{!section-cores}below});
    - streaming, when the reuse is at most 32 or the streamed operand is
      decoded, whatever its reuse;
    - the {{!section-general}general rules}, preceded on the host by the
      {{!section-decodes}decodes}.

    The streaming guards are arithmetic on the kernel's sizes and index terms,
    so a kernel that passes them takes the layout, unless a core takes it first,
    and only a tensor core is tried. On the host, a renderer that knows its
    vector registers ({!Renderer.t.registers}) bounds the general rules with
    {{!section-budget}the budget}.

    {1:rows Rows}

    A row kernel reduces rows and reads the reductions along them, as a norm
    sums a row's squares and scales the row by the sum, or a softmax takes a
    row's maximum, the sum of its exponentials and their quotients ({!row}). Its
    layout gives each row one workgroup of [t] threads. Each reduction's range
    and the output's range along the row are split, in turn:
    + by the layout's vector width, the lanes of an upcast;
    + the first reduction's by [t] into a local axis, which the other
      reductions' and the output's join (a group,
      {!Postrange.Scheduler.apply_opt});
    + the [n / (w t)] values left a thread, unrolled, the reductions' first.

    Each thread then holds [n / t] values of the row, the reductions combine the
    threads' partials through shared memory, and the row is reduced once. A
    layout of one thread leaves the workgroup's threads to the rows, as the
    general rules lay them out. The layout fixes its own lanes and is bounded as
    {!row} says, not by {!live_registers}.

    {1:streaming Streaming}

    Streaming applies on a renderer with local indices and shared memory to a
    kernel where no range's bound reads an axis and that has no call, and no
    code in the target's language ({!Postrange.Scheduler.opaque}). Of the
    kernel's reduces that sum a product of two computations of accesses, neither
    reading a reduce that runs in a range the sum closes, it takes the one whose
    operands read the most bytes of their buffers, each once and at its largest
    size, the memory a stream serves: a sum reading a buffer that is not a
    parameter first, and of equal ones the first. A row's expert that a reduce
    over the experts finds runs in the row alone, and is computed once for the
    row. An operand's reuse is the product of the sizes of the global axes it
    does not read, times [d] for each it reads only as its quotient by [d]. The
    operand of least reuse is streamed, or of two of equal reuse the one laid
    out along a contracted axis. Its main access is the one with an axis of unit
    stride, a term of its index, whose terms of an axis the reduce contracts
    span the most bytes. No layout applies, and the kernel falls to the next
    rule, when it has no such access.

    When that axis [u] is contracted, the kernel takes the rows layout, when [u]
    splits into more than one thread and a global axis that the streamed operand
    reads other than as a quotient divides by the rows of a workgroup below,
    [4 / w]. A split that {!Postrange.Scheduler.apply_opt} refuses is skipped.
    - With reuse, the axes it comes from are upcast, each by its share of the
      largest divisor of the reuse up to 16; a reuse of [f] outputs along one
      axis the operand does not read takes [ceil (f / 16)] passes instead, of as
      many outputs each, the axis padded where they do not divide it.
    - [u] splits into the largest power of two of local threads, up to a SIMD
      group's ({!Renderer.t.simd_threads}), that divides it, and when they take
      [u] whole and are fewer, the contracted axis of the next stride in the
      main access into as many more as make a SIMD group's or divide it. These
      are the lanes.
    - Without reuse, a workgroup's 4 SIMD groups split into [w] along a row's
      reduce and [4 / w] rows. What the lanes leave of [u], or else of the axis
      of the next stride, is [n] loads of a lane a row, which a SIMD group
      unrolls as below. Where [n] exceeds that unroll at one SIMD group a row,
      so that the lanes would loop, [w] is the most of 4 and 2 that divides [n]
      and leaves each SIMD group at least 8 of its loads, and that many local
      threads split it; otherwise [w] is 1. A thread's trips run in turn, each
      waiting out a load's latency, so a long row takes more SIMD groups, and a
      row one trip holds keeps one. With reuse [w] is 1.
    - The first global axis that the streamed operand reads, the other does not
      and [4 / w] divides, or else one both read, splits by [4 / w] into local
      threads without reuse, and by 4 into upcast lanes with it.
    - What the lanes and SIMD groups leave of [u], or else of the axis of the
      next stride, is unrolled by its largest divisor up to 8, or 4 with reuse.
      Without reuse, a kernel of [t] threads, fewer than
      {!Renderer.t.stream_threads} [S], takes up to [ceil (8 S / t)], at most
      {!Postrange.Scheduler.unroll_max}: more loads in flight a thread, toward
      the [8 S] that many threads keep.
    - Each contracted axis that no split has taken, other than [u], and along
      which the other operand is read at unit stride, is unrolled whole where
      its values there fit one load of 16 bytes and a SIMD group's lanes,
      stepping the other operand by its stride along [u], load across more than
      a 128-byte line.

    When that axis is a global axis, the kernel takes the columns layout: after
    the upcast of the reuse, the axis splits into as many local threads as a
    workgroup's most ({!Renderer.t.local_threads_max}) over a SIMD group's, 32
    on CUDA, fewer down to 8 with few outputs, and 2 upcast lanes, and the first
    reduce axis into the least power of two of local threads that makes the
    renderer's {!Renderer.t.stream_threads} threads, at most what a workgroup's
    most leaves beside those across the axis, or the largest that divides it,
    halved until the workgroup's shared memory, through which those threads sum
    their outputs, holds them. An axis the local threads and lanes do not divide
    is padded to a multiple of them, its padded columns loading nothing and
    stored nowhere, where that holds at most 6/5 of its size, the ratio a tensor
    core's padded work is bounded by ({{!section-cores}below}): a padded column
    idles a lane and moves no byte. It does not apply when more than
    [stream_threads] outputs are left after the upcast, or when such a pad
    passes that bound.

    {1:cores Tensor cores}

    A tensor core applies to the first of the three candidate axes on which
    {!Opt.Tc} does at level [0], where its tile divides the kernel's extents,
    else to the first on which it does at level [2]: the core then pads the
    extents its tile does not divide, each padded step multiplying zeros, and is
    taken only while the extents padded hold at most 6/5 of the work of the
    extents themselves; a staged core's pad of N or M to its tile
    ({!Stage.tile}) comes beside that bound, as does a pad of [N] or [M] past 16
    that a decoded operand does not read: its outputs share each value the
    operand decodes, and only a pad's own bound, at most four times the axis
    ({!Postrange.Scheduler.apply_opt}), holds it. Its [M] and [N] axes are
    upcast by the first of 5, 4, 3 and 2 that divides them, and [N] splits
    locally by the largest of 4 and 2 that divides it and leaves at least
    {!Renderer.t.local_workgroups} workgroups. Each upcast applies only when it
    leaves at least [core_threads / t] workgroups ({!Renderer.t.core_threads}),
    [t] the threads of the core, a workgroup's, and each split when the count is
    not known.

    After those splits, each other reduce axis of [n] values that an operand
    reads at unit stride, and the core's own [K] at stride [n], is unrolled
    whole where [n] of the operand's values fit a 16-byte load: the operand
    reads the two axes as one run, so the values a thread's fragment holds along
    [K] become adjacent. A decoded 4-bit operand splits the reduce into bytes
    and a byte's two codes, which the other operand reads at [2b + c]: the core
    takes the bytes, and the codes unrolled make one load where two trips read
    the values two apart. The core's [K] is then upcast by {!Stage.steps}, so
    that each row staging copies a trip covers a sector: MXFP4's codes are
    copied 32 bytes a row a trip, 64 values.

    {b Partial forms.} A core whose operand is decoded from integers and whose
    sum runs another reduce axis beside the core's [K], as a Q8_0 matrix's
    blocks of 32 values each scaled after its sum, is a partial form: [K] is a
    block's values, and the other axis the blocks. Its [K], where it then holds
    at most 32 values, as a last unrollable axis below, is unrolled whole, so
    that a trip of the blocks takes a block. The core's steps keep their order.

    A core whose operands are staged ({!Stage.tile}) takes the staged tile
    instead of those splits and floors, its [N] padded to the tile's where no
    tile divides it, and its [M] likewise where no operand reads its rows in
    runs. Where the operands read [M] only as its quotient by [d], as blocks of
    [d] rows read their expert's matrix, and the core's tile times [M]'s upcast
    does not divide [d], [M] is upcast by the first of 5, 4, 3 and 2 that
    divides it and whose warp divides [d], if one does: a warp whose rows cross
    blocks loads each block's matrix. The staged tile keeps its warps' and
    workgroups' rows within such a run by lowering [M]'s upcast a tile at a time
    and leaving out its local split.

    {b Decodes.} On a GPU, a value of an operand decoded from integers, whose
    [R] outputs along one axis read it at one index, is decoded at most
    [ceil (R / 16)] times when the kernel streams or takes a core whose upcast
    of those rows applies, since a thread's upcast or a core's rows hold up to
    16 of the outputs. A core whose floor refuses the upcast decodes it once a
    tile of its rows, [ceil (R / 8)] times on a core of 8 rows, and a core whose
    fragment holds each value of the operand in several lanes ({!Tc.fragment})
    that many times more.

    {1:general The general rules}

    A kernel that neither streams nor takes a core takes the rules below in
    order. Where the first, grouping, applies, only the unroll follows it, of
    the last reduce axis that the group leaves. On a renderer that states a
    thread's registers ({!Renderer.t.thread_registers}), the masked upcasts, the
    upcast loop, the unroll and the upcast by 4 take a split only where the
    kernel's {!live_registers}, each value that runs inside the split axis
    counted in as many more lanes as the split makes, stay at most that: a map
    of 20000 operations takes no lanes on CUDA. In a GPU's contraction the
    upcast loop counts each value other than a load that no reduce reads in one
    lane, as the compiler runs what the contraction stores through a lane at a
    time, and its results in their lanes until the last such value reads them.
    The layouts that fix their own lanes are not counted: the contraction rule,
    blocked or short, whose operands the count overstates, which blocks only
    where what it stores, so counted with its results in their doubled lanes,
    fits; a staged product, which holds at most 64 outputs a thread; a core,
    whose fragments the hardware fixes; and a stream, whose layout fixes a
    thread's rows.

    - {b Grouping}: when the upcastable axes hold at most 2048 elements, or, in
      a kernel that is not a contraction and each of whose reduces sums at least
      256 values an output, fewer than the renderer's [stream_threads], [t]
      local threads take consecutive indices of one of the first three reduce
      axes, the first that splits by [t], else the first longer than 32 padded
      to a multiple of [t], of those a load reads at unit stride, then of the
      others; each class of axes tries [t], then its halves down to 16. [t] is
      16, doubled up to the renderer's {!Renderer.t.simd_threads} while the mean
      length of the kernel's reduces exceeds [2 t²]: a thread adds its [n / t]
      values and then the group's [t] partials, each step one instruction of its
      SIMD group. Where no load reads the axis the group takes at unit stride
      but one reads an output axis so, 16 threads first take consecutive indices
      of the first such axis whose split leaves the group one, padded first to a
      multiple of 16 where 16 does not divide it and the padded axis holds at
      most 6/5 of its size, and are the workgroup's fastest ([lidx0]); the group
      then takes 16. Consecutive threads of a SIMD group then read consecutive
      addresses where a load allows it.
    - Masked axes, of size at most 7, are upcast whole, while their product
      stays at most 49: those a term of a selection's condition, a conjunction,
      runs in, where the term, its loops' bounds included, reads no memory and
      no variable.
    - While the upcastable axes hold at least 1024 elements, or in a GPU's map
      at least 4 times [stream_threads], and fewer than 32 lanes are upcast, one
      more axis is upcast by 3 or 4, chosen among axes some access does not
      index while indexing every upcast axis, least indexed and of least stride
      first, 3 before 4 of one axis; 4 before 3, on a renderer with local
      indices, for an axis of a map that a store reads at unit stride, in a type
      whose accesses the renderer merges by 4 ({!Coalesce.merges_four}) and has
      natively, and for every axis of a contraction that the next rule would
      block once its two output axes some operand does not index are upcast by
      4, and whose blocked threads, a 64th of its outputs, number at least
      [core_threads].
    - On a renderer with local indices, a contraction summed in 4 bytes or fewer
      whose loop upcast two axes, each by 4 and each leaving part of its axis,
      where an operand does not index each, 2 divides each, and what is left of
      them once halved holds a SIMD group's threads in powers of two, has its
      last unrollable axis unrolled by 4 when 4 divides it, and by nothing
      otherwise. It is blocked when its threads once blocked, a 64th of its
      outputs, number at least 256 for each of the renderer's
      {!Renderer.t.units}, or are not known: each axis is upcast again by 2. The
      units move no sum's order: blocked or not, its reduce is unrolled alike.
      Where one of the two upcasts took its axis whole, the output axis that the
      same accesses index takes its place, as the width of a projection's heads
      takes the heads'. Where both operands of its product read the unrolled
      axis at unit stride, as a product by the transpose of a matrix stored
      [[outputs; inputs]] does, and so a layer's input gradient [dY Wᵀ] whatever
      [W]'s layout, and attention's scores [q kᵀ], no output axis lies along
      adjacent addresses, so what the unroll leaves of the axis splits, blocked
      or not, into the first local threads, as many as read in their runs of 4
      one sector of 32 bytes of the widest operand's row, 2 for [float32] and 4
      for a [bfloat16] product no core takes, halved while they do not divide it
      or leave each fewer than 16 trips; their partials are added through shared
      memory, as a group's are.
    - The last unrollable axis of any other kernel is unrolled whole if of size
      at most 32 (and a second one if both are at most 3), or else by 4, when at
      most 4 lanes are upcast or no reduce axis is, and fewer than 64. On a host
      that knows its registers, a contraction's axis can take its place
      ({{!section-budget}the budget}). A host that takes lanes of a longer axis
      also unrolls whole the last unrollable axis of size at most 3 that a
      reduce inside that axis's loop closes. On a renderer with local indices,
      where no output axis is upcast, as in a grouped kernel, a longer axis is
      unrolled by its largest divisor up to the loads that a thread of a stream
      without reuse keeps in flight, 8 to 32, in place of the 4. Where that
      divisor is less than 8, the axis is padded and unrolled by the fewest
      lanes that make as few trips as that many loads would.
    - If nothing is upcast, the last upcastable axis is upcast by 4 when 4
      divides it, in a GPU's map where the upcastable axes hold at least 4 times
      [stream_threads]. A map on a renderer with local indices computes in a
      thread of its own each output that a lane would, so lanes pay only where
      the threads they leave still fill the device.
    - On a renderer with local indices, global and weak axes of a constant size
      that take threads ({!Postrange.Scheduler.threadless}) become local: up to
      three axes, those some access does not index first, split by the first of
      32 (axis [0] only), 16, 8, 4, 3 and 2 that divides them while the
      workgroup stays within 128 threads, those along a reduce counted. In a
      map, the innermost axis, which every store reads at the stride of a
      thread's run of consecutive elements, takes where that gives it fewer the
      least divisor of its size whose threads' runs of the narrowest store's
      elements span 16 bytes, ahead of the other axes where they would leave it
      fewer. A blocked contraction keeps that split where it lays a power of two
      of at least 2 threads along the later of its two axes; else 16 or 8
      threads, whichever pads it less, lie along the later axis and the rest of
      128 along the other, each axis padded to its threads ({!Opt.t.Padto}),
      unless one takes no threads or a pad is refused. One whose reduce took
      threads, blocked or not, lays in their place along the later axis the
      largest power of two whose square the lanes of a SIMD group beside those
      threads hold, 4 beside 2 on CUDA, so that a load reads as many rows of
      each operand.

    {1:host The host}

    The host is the [CPU] device; a host vector spans 64 bytes, two registers of
    AVX2.

    {2:decodes Decodes on the host}

    On the host, which streams nothing, a decoded operand's rows share its
    decodes before the general rules. Along an output axis, [f] outputs read
    each value of a decoded operand at one index: the axis's size where the
    operand does not read it, [d] where it reads it only as its quotient by [d].
    Each such axis, later axes first, is upcast by the largest amount up to 16
    that divides the axis and one such operand's [f] and keeps the kernel within
    {{!section-budget}the budget}. A host that does not know its registers takes
    at most 4. These upcasts come before any other, so along an axis whose
    stores lie apart, as a product's rows, each row's accumulators take a
    register of their own, and the budget holds at most {!tile_rows} rows.

    {2:budget The budget}

    A kernel of the host with a reduce, for a renderer that knows its vector
    registers ({!Renderer.t.registers}), counts its lanes in registers
    ({!held_registers}): its upcasts after the masked and shared ones, and its
    unroll, take only what keeps its accumulators, one for each output lane of a
    reduce, within {!Renderer.accumulators} of them, each conversion within 64
    lanes, those of the upcast axes its value reads that hold distinct values
    ([n] lanes of an axis read as a quotient by [d] hold [n / gcd n d], and a
    reduce's lanes are summed before it), and an iteration within 512 lanes, the
    product of its upcast axes, the unrolled ones among them; an output upcast
    counts too the fewest lanes the unroll would take: the last unrollable axis
    whole where it holds at most 32 and no contraction takes the unroll in its
    place, 4 otherwise. A file of no fewer registers, each no narrower, takes no
    fewer output lanes. These upcasts apply however few elements the upcastable
    axes hold.

    Unrolled lanes with running values of their own ({!Unrolled.by_lanes}) are
    not in that count. An unroll takes more than 4 of them only where those of
    every reduce in its loop fit {!Renderer.accumulators} together
    ({!Heuristic_host.unrolled_lanes}). An unroll by 4, or of a whole axis,
    bounds each reduce's by itself, so a loop of several may hold more, and
    spill.

    The first upcasts the axis its stores write at unit stride. It takes an axis
    of at most 16 whole where that fits with an unroll of the last reduce axis,
    whole too, and their lanes then decide the condition of a selection that
    both axes run in, as the terms of a running sum's chunk that lie past an
    element. Otherwise, when every access that reads the axis reads it at unit
    stride, it takes the largest power of two, at most 16, that keeps the lanes
    within a vector of the accumulators' type, divides the axis and fits. In a
    kernel that sums products, an access may instead read the axis apart in two
    ways. It may gather it: read at unit stride the last reduce axis it reads,
    past which every reduce axis holds at most 3, as a matrix stored [[out; in]]
    is read by its product. Or it may read it in blocks: its index stays the
    same over at least 16 consecutive terms of its sum, the run of the last
    reduce axis it reads times the terms of the reduce axes after it whose loops
    run around it, as a row's scales are read once a block of its codes. A
    gathered axis takes the largest power of two that fills one register and
    fits, and the output axis the gathering accesses do not read the largest
    that fits beside it. The upcasts by 3 or 4 follow while they fit, whatever
    the lanes; when none is left, one more, by 2, of an output axis that an
    access reading a reduce axis does not index, while it fits.

    A contraction is first laid out for a panel: its stored axis is padded to
    and takes a vector, read apart or not, and the output axis its accesses do
    not read the largest power of two that fits beside it, 4 rows by 16 float32
    columns on AVX2. It keeps that layout where panels then serve it
    ({!Stage.packs}).

    The unroll takes what fits while the lanes upcast fill fewer registers than
    the target has, and next to a wholly unrolled axis of at most 3, unrolls the
    next reduce axis by the largest power of two that keeps the unrolled lanes
    within a vector of the reduce's type.

    On a host that knows its registers, where the last unrollable axis is a
    sum's that does not run at once with the kernel's contraction
    ({!held_registers}) and sums fewer terms than it, as a remainder's summed
    after a product's main loop, the contraction's last unrollable axis takes
    the unroll in its place, whole where that fits and it holds at most 32
    values, else by 4 where 4 divides it and fits: the contraction's loop holds
    the kernel's work, and its unroll makes its sum's dependency chains
    independent.

    A kernel of the host without a reduce takes in place of the upcasts after
    its masked axes one upcast of its last output axis that 2 divides, by the
    largest power of two, at most 16, that keeps its lanes within a vector of
    the widest type it reads, writes or computes, and again while they have
    room. It takes none when each stored value that computes holds 5 operations
    or more for each operation of its longest chain, or when the kernel computes
    a type the target emulates.

    A compiler then makes vectors of the loops left. Where the renderer selects
    instructions itself ({!Renderer.selects}), such a kernel of many operations
    takes the lanes of one register. An axis of at most 16 that they hold goes
    whole, unless a loop within it keeps its vectors
    ({!Store_lanes.takes_within}). Before any upcast, another that they do not
    divide is cut into vectors and a rest ({!Postrange.Scheduler.cut}). *)

val hand_coded_optimizations : Postrange.Scheduler.t -> Postrange.Scheduler.t
(** [hand_coded_optimizations k] is a copy of [k] with the optimisations these
    rules pick; [k] itself is left as it is. Each optimisation it records
    applies ({!Postrange.Scheduler.apply_opt}), so the copy keeps each effect of
    [k] ({!Postrange.apply_opts}).

    Raises [Invalid_argument] naming [k]'s axes if [k] is marked a row kernel
    ({!Ops.kernel_info}'s [row]) and {!kernel_row} finds no layout for it, or
    {!Postrange.Scheduler.apply_opt} refuses a split of its layout: a schedule
    marks a kernel only where {!kernel_row} found a layout for it. *)

type cores = {
  tensor : Tc.t list;
      (** The tensor cores that {!Opt.Tc} takes for a contraction whose types
          they compute ({!Tc.takes}) and whose shape they fit
          ({!core_fits_shape}): those {!Renderer.takes_core} takes. *)
  at_once : bool;
      (** Whether the device runs a kernel's points at once, as workgroups of
          threads ({!Renderer.t}'s [has_local]), rather than in turn, as a
          host's loops. *)
  local_threads : int;
      (** The most threads of a workgroup ({!Renderer.t.local_threads_max}). *)
  simd_threads : int;
      (** The threads of a SIMD group ({!Renderer.t.simd_threads}). *)
  shared_bytes : int;
      (** The bytes of a workgroup's shared memory ({!Renderer.t.shared_max}).
      *)
  thread_registers : int option;
      (** A thread's 32-bit registers, if stated
          ({!Renderer.t.thread_registers}). *)
  private_bytes : int option;
      (** The bytes of a thread's private memory, if stated
          ({!Renderer.t.private_max}). *)
  fill : int;
      (** The outputs of a kernel that fill the device: the threads that hide
          its loads ({!Renderer.t.stream_threads}) where [at_once], and the
          blocks of a loop ({!Blocks.fill}) elsewhere. *)
}
(** The type for what a device's renderer tells a schedule of its kernels. *)

val cores : Renderer.t -> cores
(** [cores ren] is what [ren] tells a schedule of its kernels. *)

val find_cores : (Ops.device * cores) list -> Ops.t -> cores option
(** [find_cores cores u] is what [cores] lists for [u]'s device, if [u] has one
    that [cores] lists. *)

type row = private {
  n : int;  (** The row's extent. *)
  threads : int;  (** [t], the threads of a row's workgroup. *)
  lanes : int;  (** The vector width, [4] or [1]. *)
  output : Ops.t option;  (** The output's range along the row, if any. *)
  reduced : Ops.t list;
      (** The ranges the reductions close, in the order of the reductions. *)
}
(** The type for a row kernel's layout ({{!section-rows}rows}). *)

val row : cores -> Ops.t list -> Ops.t -> row option
(** [row c at v] is the layout of the row kernel that stores [v] at the
    positions [at], on a device that tells [c], if it is one and a layout fits.
    [v]'s reductions are those it computes, not those of the storage it reads
    ({!Op.Stage}, {!Op.After}). It is one where:
    - [c.at_once] holds, and [v] has reductions, each closing one range of one
      constant extent [n], the same for each;
    - no node of [v] or [at] that the kernel computes fixes its threads
      ({!Postrange.fixes_threads}) or is register storage ({!Dtype.Reg});
    - of the ranges [at] runs in, at most one, the output, runs along the row:
      one of extent [n] that no reduction runs in, or a flat range of rows and
      their elements, of a multiple of [n], that the reductions read only as its
      quotient by [n], the row;
    - no reduction runs in a range a reduction closes, and none is computed
      again: each range around a reduction that it does not run in, or reads
      only as a quotient by a constant past [1], is the output's or one a
      reduction closes;
    - it has an output or a reduction reads another's value, as a softmax's sum
      reads its maximum: a kernel of independent reductions stored at the rows
      alone computes each row once as it is;
    - the row runs along memory: in [at] and in the positions of each read of
      storage outside shared memory and registers, the output's range and the
      ranges the reductions close appear only in the last position, each alone
      as a term of it (a flat output as its remainder by [n]) and not in its
      validity, and no node divides them or takes them modulo a constant other
      than a flat output's [n]. In a read whose last position has no other term
      that is a range or a flat output's row, times [1] or [-1], the term may
      instead be computed from values read from storage, reaching ranges only
      through them, as a router's top values read through the indices its sort
      decodes: a gather, whose elements lie where the data puts them, whatever
      their stride. It is refused where a term of the position reads data at a
      range other than the row's that the last position of [at] or of a read
      takes as a term, times [1] or [-1], along which another layout reads
      memory.

    A layout of [t] threads fits where [t] divides [n], each thread holds at
    most {!Postrange.Scheduler.upcast_max} values of the row, and, where the
    device states them, [n / t] values of each reduction take at most
    [c.thread_registers] 32-bit registers. [t] is [1], or a multiple of
    [c.simd_threads] at most [c.local_threads] and {!Chains.chain} whose
    partials, [t] of each reduction, fit in [c.shared_bytes]; the fewest threads
    that fit are taken. Its lanes are [4] where [t > 1] and [4 t] divides [n],
    else [1]: 2048 takes 128 threads of 4 lanes, 2880 takes 192 of 1, and 8192
    takes none. *)

val kernel_row : cores -> Ops.t -> row option
(** [kernel_row c k] is {!row} of the kernel [k]'s one store, at an index of
    storage, on a device that tells [c]: [None] if [k] has another number of
    stores. *)

val core_fits :
  Renderer.t ->
  decoded:bool * bool ->
  dtype_in:Dtype.t ->
  dtype_out:Dtype.t ->
  rows:int ->
  outputs:int ->
  block:int ->
  bool
(** [core_fits ren ~decoded ~dtype_in ~dtype_out ~rows ~outputs ~block] is
    [true] iff a contraction of two [dtype_in] factors of one free axis each,
    the first of extent [rows] and the second of [outputs], accumulated in
    [dtype_out] and summed over [block] of them at a time, leaves streaming
    ({!section-streaming}) to take a tensor core of [ren]: one of {!val-cores}
    of those dtypes fits its shape ({!core_fits_shape}). [decoded] says of the
    first factor and of the second whether it is decoded from integers
    ({!Stage.decoded}). A caller that writes a contraction asks it to choose a
    form for the layout the kernel will take. *)

val core_fits_shape :
  Tc.t -> decoded:bool * bool -> rows:int -> outputs:int -> block:int -> bool
(** [core_fits_shape tc ~decoded ~rows ~outputs ~block] is [true] iff a core
    comes before a stream of a contraction of two factors laid out along the
    reduce, the first of [rows] free and the second of [outputs], each decoded
    from integers as [decoded] says, and [tc] takes it.

    A core comes first where the lesser of [rows] and [outputs], the reuse of
    the factor that streams ({!section-streaming}), is past the reuse at which a
    core comes before streaming that factor: 1 where it is decoded, 32
    otherwise. The second factor streams where [rows] are fewer than [outputs],
    the first otherwise, a tie included, as two operands laid out along the
    reduce take it. The shape alone does not decide the rest: a kernel that the
    streaming guards or the streams' layouts refuse ({!section-streaming}), or
    that a core of two stages takes ({!Stage.tile}), can take a core at reuses
    this does not name.

    [tc] takes [block] along its [K] and [rows] and [outputs] along its [M] and
    [N], in either role: padded to multiples of them within the bound on
    padding's work that the heuristic's cores keep. An extent past 16 that no
    decoded factor reads, where one is, counts as padded to the tile, as the
    heuristic's cores leave its pad out of the bound ({!section-cores}). Of the
    three candidates the cores section names, a sum over two ranges puts the
    first factor's rows on [N] only in the third, with its last reduce range
    along [K]: where [K] does not take that range, as the two halves of an MXFP4
    code byte, rows that only CUDA's [N] tile of 8 holds within the bound, 7 and
    8, stream where this names a core. *)

val core_rows :
  Renderer.t ->
  decoded:bool * bool ->
  dtype_in:Dtype.t ->
  dtype_out:Dtype.t ->
  outputs:int ->
  block:int ->
  int option
(** [core_rows ren ~decoded ~dtype_in ~dtype_out ~outputs ~block] is the fewest
    rows of a contraction as {!core_fits} takes it, of [outputs] outputs, that a
    tensor core of [ren] takes with the rows along its [M]: the least multiple
    of a core's [M] at which a core comes before a stream ({!core_fits_shape}),
    the least over the cores {!core_fits} would try that take [outputs] along
    their [N] and [block] along their [K]. It is [None] where no such core is
    tried or none of them comes first at any such multiple. {!core_fits} holds
    of these rows. A caller that cuts rows into blocks asks it for the smallest
    block a core takes with the rows along its [M]. *)

val tile_rows : Renderer.t -> int option
(** [tile_rows ren] is, where [ren] renders for the host, the most rows the
    {{!section-decodes}decodes on the host} upcast along an output axis whose
    stores lie apart, as a product's rows: half the target's vector registers, a
    register a row, at most 16, or 4 where [ren] does not know its registers. It
    is [None] off the host.

    The rows of one tile share a decode of each value they read at one index. So
    in a kernel of one reduce whose decoded operand reads every output axis
    after the rows', blocks of at most this many rows, each block reading one
    matrix, have each block's matrix decoded once, in its tile, under the
    hand-coded optimisations (a search or recorded optimisations may choose
    otherwise). A caller that cuts rows into blocks asks it whether a block's
    decoded matrix needs storing for its rows to share it. *)

val tile_outputs : Renderer.t -> Dtype.t -> int option
(** [tile_outputs ren dt] is, where [ren] renders for the host and knows its
    vector registers ({!Renderer.t.registers}), the most outputs of a reduce of
    [dt] that one tile of a kernel holds: the lanes of the registers that
    {{!section-budget}the budget} leaves its accumulators, a register holding as
    many lanes of [dt] as fit, at 4 bytes for a type narrower than 4. On AVX2 a
    [float32] tile holds 64, {!tile_rows} rows of a register's 8 lanes. It is
    [None] off the host and where [ren] does not know its registers.

    A tile enters each value its outputs read into its lanes once: it loads it,
    or computes it from what it loads. So a value of an operand that [r] outputs
    of a product read enters at least [r / tile_outputs ren dt] tiles, each
    computing it again where the product computes it, as a conversion. A caller
    that writes a product asks it how often the tiles would compute a value of
    an operand that a copy could hold instead ({!copy_entries}). *)

val copy_entries : Dtype.t -> int
(** [copy_entries dt] is the most entries into a host tile's lanes that a copy
    of a value stored once at [dt] costs: [2 * Dtype.itemsize dt], 8 for
    [float32]. The copy stores the value at [dt], and its reader loads it at
    [dt] in place of its source, which the copy loads instead: twice [dt]'s
    bytes more. A tile enters a value it computes, a narrow float it converts or
    a value it loads at a computed address, by shuffles that gather the value
    and broadcast its lane, where a load of a stored value broadcasts it; those
    take at least the time the host's memory streams a byte to a core. So a copy
    pays where the tiles would enter each value more than [copy_entries dt]
    times: a reuse past [copy_entries dt] times {!tile_outputs}, whether the
    copy joins a kernel that runs anyway or runs as a kernel of its own. *)

val held_registers : Postrange.Scheduler.t -> Renderer.registers -> int
(** [held_registers k file] is the registers of [file] that the accumulators [k]
    holds at once take: one accumulator for each output lane of each reduce,
    counted for each reduce over it and the reduces it runs at once with, those
    that close a range it closes or run inside a range it closes, inside whose
    ranges it runs, whose value its body reads or that read its value in their
    body, the most of those counts. A sum whose loop runs after another's, as a
    remainder summed after a product's main loop, holds its accumulators only
    once the other's are done. A sum with no loop, each of its ranges upcast or
    the last unrollable axis, of at most 32, which the unroll takes whole where
    no contraction takes it in its place, runs as straight-line code beside the
    results of the sums it is combined with, and holds its accumulators at once
    with every other reduce. A register of [file.bytes] holds as many lanes of a
    reduce's type as fit, at 4 bytes for a type narrower than 4, which C
    computes as an [int] or a [float], and no more than [k]'s stores write at
    consecutive addresses as their indices read now: a term a later split
    nested, as [(a * 4 + b) * 3 + c], is no consecutive run, so the count can
    exceed what the budget judged before that split. A kernel without a reduce
    holds nothing. *)

val loads_in_flight : Renderer.t -> int option -> int
(** [loads_in_flight ren threads] is the most loads that a thread of a kernel of
    [threads] threads, [None] if not known, waits for at once: as many as keep
    the memory of [ren]'s part busy ({!Renderer.t.stream_threads}) in so few
    threads, from [8] to {!Postrange.Scheduler.unroll_max}, and [8] for [None].
*)

val live_registers : Ops.t -> int
(** [live_registers sink] is the most 32-bit registers that the values of [sink]
    hold at once, in the order {!Linearizer.linearize} lists its nodes. A value
    is a load, an elementwise operation's result, or a node other than a
    constant that an elementwise operation reads, as a range in an index; it
    holds its registers from its node to the last node that reads it, both
    included. A value of [n] bytes takes [(n + 3) / 4] registers in each of its
    lanes, a boolean or a weak value one, and has as many lanes as the product
    of the bounds of the {!Ops.Axis_type.Upcast} ranges it runs inside. Of
    [out[i] = x (x + 1)], [x], [x + 1] and their product hold 3 registers at the
    product, and 12 if [i] is an upcast of 4. A compiler that schedules the
    nodes otherwise holds more or fewer.

    Raises [Invalid_argument] if an upcast range's bound is not a literal. *)

(**/**)

val hand_coded_with :
  core_threads:int -> Postrange.Scheduler.t -> Postrange.Scheduler.t
(** [hand_coded_with ~core_threads k] is {!hand_coded_optimizations} with the
    renderer's [core_threads] made [core_threads]. *)
