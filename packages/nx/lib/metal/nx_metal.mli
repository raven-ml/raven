(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels of {!Nx_kernel.S} for Apple GPUs of the Apple7 family or later.

    [computes_on d] is [true] iff [d]'s processor ({!Rig.arch}) is of an Apple
    GPU family from ["Apple7"] on, such as ["Apple7"] for an M1 and ["Apple8"]
    for an M2, and this library's metallib loads on [d]. Its kernels are checked
    on GPUs of the Apple7 and Apple8 families, where every rule below holds. Two
    rules rest on what the GPU does, so a later family may break them: it may
    keep a [float32] or [bfloat16] subnormal ({b Subnormal numbers}), and its
    matrix units may sum a tile's terms ({!section-contractions},
    {!section-matrices}, {!section-metal_attention}) in another order or with
    other roundings. The first call for [d], of [computes_on] or of a kernel,
    loads the metallib, and a load that fails answers [false] from [computes_on]
    and [Declined] from a kernel, as every later call does. [computes_on d]
    raises {!Rig.Lost} if [d] is lost. Kernels claim through {!Nx_array.door}
    until their work is submitted, and answer [Done] once it is on [d]'s
    timeline; on a lost [d] they raise {!Rig.Lost}, as the door does. A call of
    many launches may return only once most of them have run, and its arrays
    stay claimed until then. Past its first submission, a call of one submission
    or several raises only {!Rig.Lost}, which the commit after a submission
    ({b Time}) may raise too, or the host's [Out_of_memory]; a destination it
    writes, donated or given, then holds unspecified values. Several domains may
    call its kernels concurrently. An operand another domain writes while a call
    runs gives unspecified results.

    A call's first launch of a GPU function on [d] waits while Metal compiles
    the function into a pipeline, and starts compiling the other functions of
    its family, those of calls like it, without waiting for them. While they
    compile, Metal starts and completes the process's GPU work later: on an M1
    Max, where Metal's cache holds none of a family's pipelines, a process's
    first call of the family took up to about 0.3 s, and each call after it up
    to about 0.13 s until the family was built. A call that weighs its launch
    against another function's, such as a transposed cast against a map's tiles,
    waits for that function's pipeline too. A call of several submissions waits
    so for the pipelines of all of them before its first. A contraction's family
    is its operands' dtype and [b]'s layout ({!section-contractions}). The first
    time a machine runs this version of them, a family's functions compiled
    together took about 0.5 s for casts ({b Time}), 0.6 s for direct reductions
    along a row and 22.7 s for attention's ({!section-metal_attention}), whose
    first call waits up to 1.5 s for its own function. Metal keeps pipelines
    across processes. On an M1 Max, a process's first call, a [float32]
    contraction of 64 rows, columns and terms, takes about 220 ms where Metal's
    cache holds none of its pipelines and 150 ms where it holds them; the first
    call of another family, about 45 ms and 5 ms; and a call whose pipelines are
    made, 0.3 ms. A map's direct forms of 32 bits, of a narrow float or of bytes
    have functions of their own, so that a map that takes none of them runs none
    of their code: they hold 0.44 MB of the metallib's 8.0 MB. The matrix
    routines' own [float32] tiles hold 0.24 MB of it, in two sets of 0.12 MB:
    the negated tiles, which a routine's negated product alone takes, and the
    tiles that read a routine's options, which only a product takes that fills
    one triangle of its output or starts its first range of sums from that
    output.

    The loops' interpreters, which run a map's, a reduction's, a scan's or a
    network's program, are specialised ({!Plan.specialised}): Metal compiles a
    pipeline of one for each {e key}, the classes of kinds the program holds
    (complex64's binary kinds and negation, its other unary kinds, 64-bit
    integers' kinds and [float32]'s costly kinds), for a map of 4 elements a
    thread outside tiles whether it takes quads, and, for a scan, how it folds
    its chain, so that a pipeline holds the code of its calls' kinds alone. No
    key holds complex64's kinds beside 64-bit integers' kinds; complex64's other
    unary kinds share no key with another class, and no key but a map's; and no
    key but a map's holds [float32]'s costly kinds beside complex64's or 64-bit
    integers' kinds. On an M1 Max, where Metal's cache holds none of them, a
    key's pipeline compiles in about 1 s at most. A program that computes such
    kinds together runs in parts, each launch of a key's classes passing the
    values the next reads through temporaries of every element, in the call's
    workspace or a buffer of its own; the parts give one launch's bits. A call
    that plans with an interpreter ranks its paths as if Metal granted each
    key's groups 1024 threads, the most it grants, without making their
    pipelines, then starts the pipelines of the keys it launches together, waits
    for each, and splits its work by the threads Metal grants each pipeline,
    which its registers bound. On an M1 Max, where Metal's cache holds none of
    them and no other compile of nx.metal runs, a call waits about as long as
    for the slowest of them: 900 ms for two keys that compile in 860 and 770 ms
    alone. A key granted fewer threads than its groups take is refused for the
    life of the process: the call takes the path ranked next, of 1 element a
    thread for 4 and a reduction's tape for its direct kernel, and declines only
    where no path's key is granted. No bit depends on that path: reductions and
    scans fold their terms in the order {b Association} states on each.

    A kernel's work on [d] is one submission ({!Rig.Submission}) of
    {e launches}, each of one GPU function of nx.metal's metallibs, which run in
    order, or several such submissions in order ({b Time}). A kernel allocates
    {e words} on the OCaml heap, a number its operands' extents do not change,
    and keeps none once it returns but the submissions it keeps for later calls
    on [d]: for each GPU function, those of at most 64 calls or parts of calls
    that launch it first; of the specialised steps, the Fourier transforms'
    ({!section-metal_fft}) and the direct scans' ({!section-metal_loops}), the
    calls or parts holding at most 256 steps among them; and the plans of maps,
    at most 2 MiB of them, none of over 8 KiB, in 256 groups of 8 KiB by a hash
    of every fact of their operands, so that maps whose operands differ in any
    fact, their shape alone included, spread over the groups alike. A map of the
    same program value as an earlier map, over operands of the same dtypes,
    layouts, paddings, fills and placement in memory, and of the same operands
    sharing buffers, takes the earlier map's plan, and allocates a few words for
    each operand in place of its planning's thousands. A call's values, its
    launches' grids and words, go into blocks that rig keeps for the life of the
    process ({!Rig.submit}): [32 + 16 w] bytes for each launch of a GPU function
    of [w] words, in as many sets as submits were ever under way at once, each
    as large as the largest submission it served. The exceptions are the calls
    that split into more launches than their section keeps ({b Time}), whose
    launches, and so whose words, grow with their extents: each takes a
    submission of its own, which no later call reuses. A call's plan holds host
    memory for each launch: about 200 bytes, 8 more for each of its words and 40
    for each buffer it addresses, so about 48 MB for 10{^ 5} launches of 16
    words and 4 buffers. On a Mac that memory is the GPU's too, so where a
    section states the largest array a call takes, it states one that leaves
    that room. Beside its arrays, a kernel takes {e workspace}, memory on [d]
    for its temporaries, {e tickets}, zero 32-bit words its groups count on, and
    {e constants}, tables of bytes that no launch writes, of the sizes its
    section states. It keeps at most 64 MiB of workspace, 4 MiB of tickets and
    16 constants of at most 64 MiB together for later calls on [d], and a call
    that needs more takes buffers of its own, which return to [d] once its work
    is done. Kept memory that a later call replaces returns once collected
    ({!Rig.section-reclaim}), since another domain's call may still use it. A
    kernel raises {!Rig.Out_of_memory} where [d] lacks that memory.

    {b Time.} Metal ends a command buffer that runs too long and the device is
    lost: every later call on [d] raises {!Rig.Lost}, and after repeated losses
    macOS may revoke the process's access to the GPU. Each launch's estimated
    time on 7 cores each at the least share of bandwidth among nx.metal's GPUs,
    is at most 50 ms, and longer work runs as several launches. The estimate
    bounds a launch within its submission, and is meant to err high there; the
    submission's own start, about 21 us of a lone call's 25 us on an M1 Max, is
    not estimated. It adds the time of the launch's dispatch, 1.37 us at most
    for an empty kernel in a chain of dependent dispatches on an M1 Max, then
    that of its most loaded core, which runs [⌈g / 7⌉] of its [g] groups: the
    time of their memory traffic at 7.08 GB/s, the least share of its GPU's
    bandwidth a core of the M1 to M4 GPUs reads at, 0.85 of the M3 Pro's 150
    GB/s over its 18 cores, counting every 128-byte line its operands' elements
    could touch wherever they lie, once for each run of touches a line or less
    apart, so that a line read again after the launch has moved others counts
    again, the time of their work over the lanes they fill at 0.91 of a
    [float32] operation a lane and a cycle, the rate independent [fma]s reach on
    an M1 Max, at the GPU's sustained clock, and the time of its longest chain
    of dependent steps, a thread's waits on its reads included, for each wave of
    the groups its cores hold at once, as many as Metal lets a group of the
    kernel have threads. A dependent step's time, a dependent read's and a
    padded load's decode are measured, on an M1 Max; the operations each other
    section weighs are estimates. A call whose launches are estimated to take
    longer than 10 s together, or of more than 10{^ 5} launches, runs as several
    submissions in order, each of at most 10 s and 10{^ 5} launches. Once a call
    has submitted work estimated past 39 ms, it commits the GPU's work
    ({!Rig.Point.reached}), so that a command buffer holds at most 20 s of one
    domain's calls.

    {b Float64 and complex128.} The GPU has no float64 arithmetic. A kernel
    declines every call that computes on a [float64] or [complex128] value:
    arithmetic, casts between them and another dtype, comparisons and extremes.
    Kernels that move bits alone compute at those dtypes.

    {b Subnormal numbers.} At [float32] and [bfloat16], every kind of
    {!Nx_kernel.Prog} that computes a float reads a subnormal operand as a zero
    of its sign, and gives a zero of the exact result's sign where that result
    is nonzero and below [2{^-126}], the least normal number, in magnitude. A
    kind whose result is an integer value, a boolean or an operand's bits is
    exact, subnormal operands included: [Neg], [Abs], [Sign], [Floor], [Ceil],
    [Round], [Trunc], [Maximum], [Minimum] and the comparisons. A reduction's
    combines follow the same rule: a sum or a product combines as [Add] or [Mul]
    does, an extreme or an [Arg] as [Maximum] or [Minimum]. [complex64] keeps
    the bounds of {!Nx_kernel.Prog.section-complex_results} where no part of its
    computation underflows. [float16], the 8-bit floats and [float4_e2m1fn] keep
    subnormal operands and results, but their reductions and scans combine in
    [float32], and those combines follow [float32]'s rule: a product of tiny
    terms, reduced or scanned, whose running value falls below [2{^-126}] is a
    zero. So a scan of [float8_e5m2] terms near [2{^-15}] whose ninth product
    lies below it, then an infinity, gives NaN where a backend that keeps the
    product gives the infinity.

    Each section below states, for a family of kernels, what it computes, how
    its float results associate and what bounds them, and the memory it takes.
*)

(** {1:moves Moves}

    [map] copies a program each of whose outputs is an operand's bits, the
    operand itself or a [Copy], a [Bitcast], or a [Cast] of it into its own
    dtype or between integers of one width, of a [Plain] load, at every dtype of
    a byte or more, into C-contiguous destinations; it runs every other program,
    and one into a destination that is not C-contiguous, as a loop
    ({!section-metal_loops}). It copies an output in pieces, one launch each,
    within the time each launch allows, and runs as a loop a copy one group of
    which would take longer. An operand whose elements lie at consecutive
    positions is copied as bytes, a thread an aligned block of 16 bytes of the
    destination, from one aligned load of 16 bytes where the source's bytes lie
    at the destination's address modulo 16, and from two otherwise; a block
    whose loads would leave the run or its launch's part copies its bytes one at
    a time. 16 bytes weigh 128 operations. An operand whose innermost axis, once
    adjacent axes that step alike are merged, is a row of consecutive elements
    of 16 bytes or more beside other axes is copied as rows of bytes: a thread
    an aligned block of 16 bytes of the destination, from at most two rows, each
    read by one or two aligned loads of 16 bytes where they lie within the bytes
    the operand's layout reaches, its bytes one at a time otherwise. A block
    weighs 128 operations, and for each axis before its row 64 where the copy's
    byte indices fit 32 bits and 4096 past them. An operand whose innermost
    axis, once merged, steps two elements of 8 bytes or fewer, each stored on
    its width, in a copy whose byte indices fit 32 bits, is copied the same way
    where its rows hold 96 bytes or more of elements of 1 or 2 bytes or 192 of 4
    bytes, or 16 bytes or more where no block of the destination crosses a row's
    end: a single row, or rows of a multiple of 16 bytes into a destination that
    starts on 16 bytes. A thread copies a block of 16 bytes of the destination
    from the two or three aligned loads of 16 bytes that hold the 32 source
    bytes its elements lie in, its elements one at a time where they cross a
    row's end; a block weighs as a row's and reads 32 bytes. An element copied
    one at a time, in a block a row's end crosses or a partial block of the
    destination, weighs 512 operations more, 16 cycles of its SIMD group's 32
    lanes, which wait on it; and a group of 32 blocks that holds such a block
    weighs a block's elements more, for the loop it issues, counted for as many
    groups as the fewer of such blocks and the copy's groups of 32 blocks, at
    least as many as the groups that hold one. An operand of rows of more than 7
    axes once merged takes a constant of 24 bytes an axis. Any other operand is
    copied an element a thread: an element weighs 128 operations, and for each
    axis of its operand past the first once adjacent axes that step alike are
    merged, 64 more where the copy's indices fit 32 bits, a division by a
    multiplier the host gives, and 4096 past them, a 64-bit division the GPU
    emulates; it reads a line of 128 bytes for each load of its unit of copy
    where the operand's innermost axis steps 128 bytes or more. Where they fit,
    its launches run a kernel of the element's unit of copy, 1, 2, 4 or 8 bytes,
    which holds neither the 64-bit path nor the other units'. A call of more
    than two launches an output takes a submission of its own. It takes no
    ticket, and takes a constant of 24 bytes an axis for each operand of more
    than 8 axes once merged. An output whose operand shares memory with another
    output's destination first copies the operand into workspace: the elements
    between the first and the last its layout reaches, or its elements in order
    where they are fewer, so that a broadcast operand takes only the elements it
    reads. *)

(** {1:metal_loops Loops}

    [map], [reduce] and [scan] run a program's kinds through the functions of
    nx_kinds.h that nx.cpu's kinds call, so each gives nx.cpu's bits at every
    dtype, but where an operand or a result is subnormal
    ({b Subnormal numbers}). Every kind computes in its own dtype's precision or
    in [float32] for a float narrower than it, rounding once into the narrow
    float.

    {b Association.} A reduction folds its terms in nx.cpu's lane order: each
    output's terms in blocks of 1024, term [16 j + l] of a block folded in order
    into lane [l] of its 16, then the lanes and then the blocks combined by the
    pairwise tree. A scan chains each slice's terms in order, in chunks of 4096,
    each chunk from its slice's carry and the totals of the chunks before it,
    folded in order, a chunk's total its terms reduced as a reduction's, in that
    lane order and tree. [Logsumexp] and [Moments] reduce as nx.cpu's: the
    maximum or the mean first, then the terms' exponentials or squared
    deviations from it; and they scan by {!Nx_kernel}'s odd/even network, each
    result the joins of the same states nx.cpu's are. So reductions and scans
    have nx.cpu's bits, but where a combine underflows.

    {b Memory.} A reduction whose output has more than 16 blocks takes 32 bytes
    of workspace for every 16 blocks of each output, and a ticket for each
    output; a [Logsumexp] or [Moments] that takes its passes in launches of
    their own takes 4 bytes for each output more. A reduction whose group's
    terms run past a launch takes 32 bytes for each thread of a launch's groups
    more. A scan of more than one chunk a slice takes 32 bytes of workspace for
    each chunk and 32 for each slice, and one of a chunk a slice whose chunk
    runs past a launch 32 bytes for each slice. A [Logsumexp] or [Moments] scan
    of more than one block a slice takes 12 bytes for each block and 24 for each
    level of its blocks' network, one more than the bits of a slice's blocks,
    for each slice; a [Moments] scan takes 4 bytes for each slice more. A tiled
    map's group takes 4,224 bytes of threadgroup memory a staged load past the
    values it holds at once; a direct map's, which holds none, takes 16 bytes
    where it stages none. A loop's launch holds its parameters, the walk of its
    axes, its operands' strides and the program's tape, in 672 bytes; past them,
    it takes a constant of their bytes. Those bytes hold the operands' offsets
    and extents, so a call over other views of the same arrays takes a constant
    of its own, which the host writes and uploads before the call runs, and
    which replaces one a device keeps.

    A program too wide for a launch, past 12 operands and destinations, 10 for a
    reduction or a scan, whose workspace and tickets take two, or a group's 32
    KiB of threadgroup memory for the values it holds at once, runs in parts:
    each maps the values that later nodes read into temporaries in workspace,
    each of its node's dtype over the axes along which the node varies, and the
    parts give the bits one launch would. A map past a launch's buffers runs its
    outputs in passes, halved until each fits; a pass each of whose outputs
    moves an operand's bits, as {!moves} states, copies them as moves do.

    {b Time.} A loop's launch weighs each kind by its work on an element at its
    slowest, estimates all: 8 operations for a kind of a few, 512 for one of a
    polynomial, 4096 for a [complex64] transcendental and 1024 for a 64-bit
    integer division, each with 16 more for the tape's dispatch but in a direct
    map or reduction or a cast, and as many links of its chain, at most 512; and
    its chain by its loads' dependent reads. A map's padded load is charged the
    bytes its steps along the loop's axes move, as though each element were
    read, and its decode an element: 493 operations and 243 an axis of the loop
    where each element finds its coordinates, 257 an axis where it does at 4
    elements a thread, 81 an axis under quads, and, over 2{^ 32} indices or more
    or where a padded coordinate reaches 2{^ 31} or more, 2,179 and 677 for each
    64-bit division its coordinates take. A reduction's or a scan's padded load
    is charged a line an element. A reduction's group is charged the lines its
    outputs' terms touch together, so that outputs side by side share theirs as
    a row's terms do. A map whose loads, read first, take too much threadgroup
    memory for 4 elements a thread is also estimated with each load read at its
    first reader, and takes the plan of the lower estimate. A map is {e direct}
    where its program, as the tape runs it, reads at most three operands of 8,
    16 or 32 bits, not padded, each as it is, as a truth or decoded from
    [bfloat16] or [float16]; computes one kind, a [Where] or neither; and stores
    the result, as it is, wrapped to a narrow integer or encoded into [bfloat16]
    or [float16], into one destination of 8, 16 or 32 bits, over fewer than
    2{^ 32} indices of a loop of at most 8 axes, axes of one element dropped and
    two axes merged into one where every operand steps through them as one. It
    runs the tape's steps in registers, 4 elements a thread, and has the tape's
    bits. A direct map whose operands and destination are each of 32 bits, each
    taken and its result given as it is, whose threads take 4 consecutive
    indices, runs in a kernel of its own, which holds no path of the other
    widths and conversions: one for its long kinds, at [float32] [Recip],
    [Sqrt], [Exp], [Exp2], [Log], [Log2], [Log1p], [Expm1], [Sin], [Cos], [Tan],
    [Asin], [Acos], [Atan], [Sinh], [Cosh], [Tanh], [Erf], [Fdiv], [Mod], [Pow]
    and [Atan2], at [int32] and [uint32] [Recip], [Idiv], [Mod] and [Pow]; one
    for every other kind, a [Where] or neither, so that neither holds the
    other's code. Such a map whose destination's elements, in the order of their
    indices, lie one after another from its first, and each of whose loads'
    elements lie so or all at its first, runs, for each of the two, a kernel of
    its own that reads no axis, stride or position of its operands and holds no
    path that does; it reads or writes four consecutive elements at once where
    they lie on their size. A direct map whose operands and destination are each
    a [bfloat16], or each a [float16], each decoded and its result encoded,
    whose threads take 4 consecutive indices, runs likewise in kernels of its
    float's codec, one for its long kinds and one for the others. One whose
    operands and destination are each of 8 bits ([int8], [uint8] or [bool]),
    each element taken as it is or as a truth and its result as it is or
    wrapped, whose threads take 4 consecutive indices, runs likewise in a kernel
    of bytes but for its long kinds, which keep the general direct kernel. A map
    is a {e cast} where its program loads one operand, not padded, casts it into
    a dtype of 8, 16, 32 or 64 bits but [complex64], other than a cast that
    moves bits ({!moves}), and stores it into one destination over fewer than
    2{^ 32} indices. It runs in a kernel of the source's class and the target's
    width, 4 elements a thread, each operand's 4 as one vector where they lie on
    its size, takes no tiles, and has the tape's bits. Where its load is one a
    map would stage, as a transposed one, and the tape's tiles have the lower
    estimate, it runs as a map on them instead. A source of 8 or 4 bits, but
    [bit], takes its results from a table of its codes, the sources of one width
    sharing a kernel; any other source is a class of its own. A cast is never
    run as a direct map, though a lone decode from or encode into [bfloat16] or
    [float16] is one too. A map of 4 elements a thread over fewer than 2{^ 32}
    indices takes {e tiles} where a load would otherwise read a line for each
    element. Let [a] and [b] be the last two axes of extent past 1 of its loop,
    two axes merged into one where every operand steps through them as one. A
    load is {e staged} where it is plain, of 8, 16 or 32 bits, of stride 1 along
    [b] and of at least 32 elements along [a], either way, and [a] and [b] have
    32 indices or more. A group then takes 32 indices along [b] by 32
    consecutive along [a], and reads each staged load into threadgroup memory
    along [b] before the program runs; the estimate charges a tile's operands
    their lines along [a], and a staged load's along [b], and the staging 2
    operations an element. A map takes tiles where it reads no padded load, its
    group's values and stages fit in 32 KiB and its estimate with them is below
    its estimate without. No bit depends on the tiles. Loads of 64 bits, of
    [complex64] or of dtypes narrower than a byte, padded loads and the operands
    of reductions and scans are never staged. A reduction by monoids alone whose
    reduced axes are each of extent 1 runs as a map of its outputs' terms: each
    term at its carrier, a float or complex [Sum]'s added to [+0], which comes
    first, read from a constant at stride 0, then cast into its destination. So
    it has the reduction's bits, and it is a direct map where its term is its
    load and its dtypes are a direct map's. A [Monoid Sum], [Monoid Max],
    [Monoid Min] or [Arg] reduction, and each pass of a [Logsumexp] or
    [Moments], is {e direct} where its program reads one such operand and takes
    its element as the term, as it is, as a truth or decoded from [bfloat16] or
    [float16]; its value goes into a destination of 8, 16 or 32 bits of its
    carrier, or of [bfloat16] or [float16] from [float32], and an [Arg]'s
    position into its [int64] destination; and its loop has fewer than 2{^ 32}
    indices. Each lane reads 8 or 16 of its terms at once and folds them in
    registers in the tape's order, so it has the tape's bits. A direct reduction
    runs {e along a row}, in a kernel of its reduction and its element's dtype,
    where its carrier is [float32], its term a [float32] element as it is or,
    but for a [Logsumexp]'s or [Moments]' second pass, a [bfloat16] or [float16]
    one decoded, and its pass's reduced axes of extent past 1, at least one,
    step through every operand of the pass as one axis: in the order of [axes],
    each one's stride is the next one's times the next one's extent, no operand
    is padded and no node is a [Coord]. A pass holds a call's reductions, in
    halves while they need more planes or buffers than a launch holds, and the
    operands they read: the call's, or, in a program that runs in parts, the
    temporaries its parts wrote. Its lanes fold by plain additions and
    comparisons, and again by the tape's where a NaN or a zero could make them
    differ, so it too has the tape's bits. Its launch is weighed by its kernel's
    work on a term, not the tape's: a read every 8 terms, a decode and a plain
    fold, then the term read again and folded by the tape's, so its operand's
    bytes count twice; a [float16] term's count once, folded by the tape's
    alone. A direct [Monoid Sum], [Monoid Max] or [Monoid Min] runs
    {e down columns} where its reduced axes step through its operand as one axis
    of a stride other than 0 and 1, after a kept axis of stride 1, and each
    output has 2 to 16 terms over at least 1024 outputs, or 17 to 1024 over at
    least 8192: a thread folds one output's terms in 16 lanes of registers, lane
    [l] its terms [l], [l + 16], ... in order, and merges its lanes as a row's
    lanes merge, so it has their bits, while consecutive threads read
    consecutive elements. Each count of 2 to 16 terms takes a pipeline of its
    own, compiled for that count. A float sum's lanes fold by plain additions,
    and again by the tape's where it ends a NaN, so its launch is weighed with
    both passes, its operand's bytes counted twice. A direct [Logsumexp] or
    [Moments] whose outputs have at most 16 blocks runs in one launch: each
    output's group folds its maximum or its mean, then reads its terms again and
    folds their exponentials or squared deviations from it; else its second pass
    runs in launches after its first's, reading the centers from workspace. The
    second pass's lanes fold by plain additions, and again by the tape's where a
    sum ends a NaN, so it has the tape's bits; its launch is weighed as a row's,
    an exponential at 32 operations, the refold a term at a time as a chain of
    dependent steps, after its first pass's where they share it. A thread of any
    loop that would take 4 elements a run takes 1 where a run of 4, with the
    most work any loop's mode adds to a run, would take a launch past 50 ms. A
    reduction's output whose groups take longer than a launch allows leaves its
    groups' states in workspace, and launches of a group each output merge them.
    A group whose terms take longer than a launch allows runs in launches that
    each take a run of each thread's terms, leaving its threads' states in
    workspace for the next. A [Logsumexp] of [float32] terms plans to at least
    2{^ 30.5} elements down 8192 columns, its outputs side by side and its terms
    a row apart, along rows of 4 terms and along rows of 8192.

    A scan by a monoid along an axis of extent 1 runs as a map too: each result
    is its term at its carrier, folded into the carry, which comes first, where
    the scan has one, else as a reduction's output of one term; a boolean term
    or carry is read as true or false. A scan cuts each slice into chunks of up
    to 4096 terms. [S] threads compute a chunk's terms, each every [S]th, and
    its first thread folds them in order, 16 links a term; a reduction gives
    each chunk's total first, and one thread then folds a slice's chunk totals
    in order from its carry. [S] is the least power of two, from 16 where the
    scan's results step by one along the slice and a slice has 16 terms or more,
    else from 1, at which a thread's share of the chain of a term's program, its
    store aside, is at most the fold's 16 links; it stops at 256, and at the
    least power of two at or past the chunk's terms. Where either fold would
    take a launch past 50 ms by the estimate, it runs in launches that each take
    a run of its terms, 4 or 1 a thread, [S] halved down to its least where one
    run would take longer, leaving its state in workspace for the next. No bit
    depends on [S] or the launches. The chunk totals' fold is a chain: a 1-D
    scan of 2{^ 28} terms folds 65,536 totals one after another.

    A [Monoid] or [Arg] scan whose scanned value is one kind, a [Where] or a
    cast of at most three plain loads of 8, 16 or 32 bits, computed in
    [float32], [int32] or [uint32] into results of that dtype, with 32-bit
    indices, takes its terms in registers instead, through the same functions,
    in a GPU function specialised to its {e key}: its kind, its operands' loads
    and dtypes, its reduction and whether its results step by one. Where they
    step by one along slices of 32 terms or more, a SIMD-group takes 8 chunks,
    32 terms of each a step, 4 neighbouring threads 16 neighbouring terms, and
    each thread reads its next step's terms before it folds a step; else a group
    of 256 threads takes the chunks of 32 neighbouring slices, 64 terms of each
    a step, 8 threads a slice's. A [float32] [Sum] or [Prod] and an [Arg] fold a
    chunk's terms in order; a [Max], a [Min] and an integer [Sum] or [Prod],
    whose combines give the same bits in any grouping, scan 4 threads' terms by
    SIMD shuffles. No bit depends on the path.

    A program makes a key for each such scan it calls that differs in them,
    whatever its shape or strides. A call starts the pipelines of its new keys
    together with its interpreters' and waits for each: on an M1 Max, about 150
    to 210 ms a key, and about 1 ms where Metal's cache holds it, which it does
    not promise. [d] keeps the functions of the 256 keys made last, of every
    specialised function together, whatever their use since; one that drops out
    is made again at its next use. A key granted fewer threads than its groups
    take is refused as an interpreter's is, and the scan runs on the tape.

    A [Logsumexp] or [Moments] scan cuts each slice into blocks of [G] tiles of
    [256 v / W] terms, [v] the elements a thread takes, 4 or 1. Its group takes
    a block of each of [W] slices side by side, a power of two: as many as its
    tiles hold a slice's terms in, at least 32 where the results do not step by
    one along the slice, at most the slices. [G] is the most tiles, a power of
    two, that keep a block within 4096 terms and its group within a launch, down
    to one tile. A group scans its block's tiles in order in threadgroup memory,
    each tile's end carried by the network of the block's tiles before. A slice
    of more than one block takes three passes: every block's total, in parallel;
    the network over each slice's block totals, a thread a slice, about two
    joins a block, across launches where they take longer than one; then every
    block's results, in parallel, each from the network's result at the end of
    the block before. A [Moments] scan first maps each slice's first term, as a
    [float32], to the center its states deviate from. Where Metal lets a group
    have 256 threads, the fewest, a 1-D slice of 2{^ 24} terms takes at most
    0.44 s by the estimate. A scan declines where one element's program takes a
    launch past 50 ms by these weights: past about 2,300 nodes of a polynomial
    kind, or 1,800 of a [complex64] transcendental. *)

(** {1:contractions Contraction}

    [contract] computes a contraction, unsegmented or of [Rows] or [Contracting]
    segments, of operands, scales, [init] and [dst] of any dtype but [float64]
    and [complex128]: into a [float32], [complex64] or integer accumulator. Each
    element and [init] enter the accumulator, and the sum enters [dst], by their
    casts. An unsegmented or [Rows] call's float sums run on the matrix units.
    It declines every other call, a [Rows] one of [2{^32} - 1] groups or more,
    and a [Contracting] one of [2{^32}] outputs or contracted indices or more, a
    [complex64] output counting as two. Its [dst] may be of any layout, strided,
    offset, with negative strides or its axes stored apart, where every other
    kernel but the loops' takes only C-contiguous destinations; a [Contracting]
    call's is to merge its groups with its batch axes, its row axes and its
    column axes each into one axis, as a C-contiguous one does, or the call
    declines. A [float16] or [bfloat16] product is exact in [float32]. A sum
    reads a subnormal element of [a], [b] or [init] of [float32] or [complex64]
    as a zero of its sign; an output of no terms is [init]'s cast, unread by a
    sum.

    The tiles of a [float32] call hold its operands' elements as [float16] where
    both operands are of [float16], [float8_e4m3fn], [float8_e5m2],
    [float4_e2m1fn], [int8], [uint8], [int4], [uint4], [bool] or [bit], dtypes
    all of whose values [float16] holds; else as [bfloat16] where both are of
    [bfloat16] or of those but [float16]; else as [float32]. That dtype is the
    call's {e stage}, [float32] for a scaled call. A call that neither the
    vector kernels (below) nor a loader takes on its own dtypes, of an unscaled
    operand not of its stage's dtype, is the call of that operand's cast into it
    ({!Nx_kernel.Prog.Cast}): the cast is made at each call, so a weight that
    many calls read is cheaper cast once. The call of the casts follows the
    rules below at its own dtypes, the vector kernels' and their association
    included.

    A scale ({!Nx_kernel.type-scale}) multiplies each element, rounded once into
    [float32]. A [Value] multiplies the element's cast by its own, a [float32]
    multiplication under {b Subnormal numbers}. An [Exponent] code [e]
    multiplies by [2{^e - 127}] through the element's bits, never through a
    float scale: code 255 gives NaN; NaN, the infinities and the zeros keep
    their value; an element subnormal in [float32] reads as a zero of its sign;
    the product is an infinity past the largest [float32], a zero of its sign
    below [2{^-126}], and exact otherwise.

    A scaled [float32] call whose tiles' rows ([a], or [b] where [n <= 16 < m])
    are unscaled and whose columns are a weight as a model stores it reads the
    weight and its scale where they lie, through tiles made for their dtypes,
    its {e loaders}: [float4_e2m1fn] by [Exponent] codes, and [int8] by [Value]s
    of [float16] or [float32], each with rows of [float32], [float16] or
    [bfloat16]. Each element times its scale is as above, so no bit depends on
    the loaders. A call of fewer than [2{^32}] terms takes them at every tile
    but 64 x 64 where each of the weight's runs fits its scale, and a weight
    narrower than a byte has no negative stride and its columns or its terms
    contiguous. Its batch axes and its groups' axis fit where the scale holds
    one block along them, or blocks of one element; its terms and its columns
    where each block is whole, the blocks along every axis of more than one
    element but the run's innermost are of one element, and the scale's strides
    merge over its blocks. A weight whose terms make two runs, the inner
    contiguous, as Q8_0's blocks of 32 quants between their scales, is read
    where it lies too, its terms along its columns, where its batch and free
    axes each merge.

    A [complex64] call of an operand of another dtype is the call of that
    operand's cast into [complex64], made at each call. One of an [init] and a
    [dst] of another dtype casts [init] into a [complex64] temporary, computes
    into it, and casts it into [dst].

    A [complex64] call computes its {e real form}, a [float32] call of [m] rows,
    [2n] columns and [2K] terms. Row [i]'s terms [2p] and [2p + 1] are [a]'s
    element [p]'s parts [ar] and [ai]; [b]'s element at term [p] and column [j]
    is the real block of terms [2p], [2p + 1] and columns [2j], [2j + 1] that
    holds [br], [bi] above [-bi], [br]. Column [2j] is the real part's sum, of
    [ar·br] then [ai·(-bi)] a product, and column [2j + 1] the imaginary part's,
    of [ar·bi] then [ai·br]: the products' real terms in the order
    {!Nx_kernel.section-contraction} numbers them.

    An integer call is exact modulo [2{^w}], [w] its accumulator's bits: each
    element and [init] enter the accumulator by their casts, the products and
    their sum wrap, and the sum enters [dst] by its cast. Where [a] and [b] are
    both integers of 8 bits or fewer or booleans, the matrix units compute it as
    a [float16] call of its extents: each product of two such values is below
    [2{^16}] in magnitude, so a sum of 256 of them is an integer below [2{^24}],
    which [float32] holds, and each block of 256 terms of a range sums at
    [float32], then adds into a 64-bit integer sum. Other integer calls, of
    wider integers or of floats, take a thread an output for each range of k,
    which reads each element at its own dtype, [S] as tiles' with [T] the groups
    of 256 outputs and [G] 384. Neither changes a bit by its association.

    A [Rows] call's id is read as an [int64] and tested [0 <= id < g] whole: an
    id below 0 or past [g], [2{^32} + 1] included, puts its row in no group. A
    prepass puts each row in a bucket, its batch element's group or the bucket
    of no group, and lists the rows bucket after bucket. Tiles of 32 x 64 where
    [m >= 16 g], [m] a batch element's rows, else of 16 x 64, each hold rows of
    one bucket in any order and multiply its group's [b]; the tiles of the
    bucket of no group compute no product, so their outputs are [init] alone, or
    [+0]. All batch elements' rows take at most
    [⌈batch m / R⌉ + min (batch g + 1) (batch m) - 1] rows of tiles of [R] rows,
    [T] being those times the tiles of 64 the columns take, [G] 288 for 32 x 64
    at [float32] and [float16] and 544 at [bfloat16], and as 16 x 64's
    otherwise. A row's sum is the association above whichever tile holds it, so
    no bit depends on the ids or on the other rows' groups. An integer [Rows]
    call takes the thread an output, which reads its row's group's [b], and so
    does a float one of many groups for its products, whose rows no prepass
    sorts. That is one that the vector kernels do not take, of [k <= 128] and
    [256 k n <= batch g], or of more than [2{^22}] groups a batch element, [n]
    and [k] the call's own at [complex64]. Its association is the one below with
    [T] the groups of 256 outputs of the call, a [complex64] one's those of its
    real form, and [G] 384: up to 128 terms, one range, as the tiles'.

    A [Contracting] call takes a thread an output, as the other integer calls,
    at every accumulator. A prepass lists each batch element's contracted
    indices by group, each group's in increasing order, after testing each id as
    a [Rows] call's. An output's terms are its group's products in that order,
    numbered from 0, and its [K] the group's count: [r] and [S] below follow
    from that count, each range of the group's own terms, with [T] the groups of
    256 outputs of the call and [G] 384. A [float32] call's sums are fused
    multiply-adds of the elements' casts, or of their products with their
    scales; a [complex64] call's thread computes a column of its real form,
    whose outputs [T] counts. An output of a group without terms has no
    products. So no bit depends on the ids but through the output's own group's
    count.

    {b Association.} A call computes tiles of outputs: of 16 x 64 where the
    rows, or the columns where [n <= 16 < m], are at most 16, [m] and [n] the
    rows' and columns' extents multiplied; else of 64 x 64 where the call has at
    least 96 of them, the batch elements times the tiles of 64 its rows and
    columns take; else of 32 x 32. An output's [r = ⌈K / 32⌉] spans of 32 terms
    go in [S] ranges, range [s] taking the spans from [⌊s r / S⌋] to below
    [⌊(s + 1) r / S⌋]. With [T] the call's tiles, [S = 1] where [2 T >= G], else
    [S = max 1 (min (min 64 ⌊r / 8⌋) ⌈G / T⌉)]. [G] is 192 for tiles of 64 x 64
    at [float32] and [float16], 384 at [bfloat16]; 416, 384 and 736 for 32 x 32
    at [float32], [float16] and [bfloat16]; 160, 352 and 352 for 16 x 64, at the
    call's stage. Each range sums from [+0] in increasing k, one fused
    multiply-add a term. The ranges' sums add in increasing k, rounding each
    addition, then [init], and the result rounds once into [dst]. So a call's
    bits depend on its dtypes, whether it is scaled and its extents alone. A
    [complex64] call follows these rules as its real form, and its tiles' rows
    are always [a]'s. Each range is one running sum, of up to [K] products, so
    [β(n)] is [2n + 1] ({!Nx_kernel.section-bounds}). A term passes at most [K]
    roundings, and one more for each operand of a [Value] scale, so the error
    factor is [γ(K + σ)], [σ] those operands, within [γ(β(K))]. A [complex64]
    part is within [γ(2K)] of the sum of its [2K] terms' magnitudes, so its
    error factor is [√2 γ(2K)], within [√2 γ(β(2K)) = √2 γ(4K + 1)]. Each
    multiply-add and addition follows {b Subnormal numbers} at [float32].

    A [float32] call takes the {e vector kernels} instead where its wider
    operand is of a key and its other operand of [float32], [float16] or
    [bfloat16], or scaled. The keys and their bounds on a call's rows are: 11
    for [float4_e2m1fn] by [Exponent] codes and 3 for [int8] by [Value]s of
    [float16] or [float32], 16 for both in a [Rows] call; 2 for unscaled
    [float16] and [bfloat16]; 1 for unscaled [float32]. Their bounds on [K] are
    [2{^20}] for the unscaled keys, [2{^19}] for the scaled keys, [2{^18}] in a
    [Rows] call. The wider operand is [b] where the rows number at most [b]'s
    bound a batch element, the columns at least 256 and [K] at most [b]'s bound;
    else, but in a [Rows] call, [a] where the columns number at most [a]'s
    bound, the rows at least 256 and [K] at most [a]'s bound. A call without
    terms takes the tiles' path. There an output's [r = ⌈K / 32⌉] spans of 32
    terms are dealt to [S = min 32 (2{^⌊log₂ r⌋})] lanes, span [j] to lane
    [j mod S]; each lane sums its terms from [+0] in increasing k, one fused
    multiply-add a term; the lanes' sums combine by halving, lane [l] adding
    lane [l + h]'s for [h = S/2, ..., 1]; then [init], and one rounding into
    [dst]. A [Rows] row of no group is [init] alone, or [+0]. So a vector call's
    bits depend on its dtypes, whether it is scaled and [K] alone, and change
    where its rows or [K] cross a key's bounds or its columns 256: these
    constants are part of the contract. The error factor is the tiles'
    [γ(K + σ)].

    {b Memory.} An operand is first copied in C order into workspace, but where
    loaders read it in place, unless its batch, free and contracting axes each
    merge into one axis, its terms contiguous where its free axes give the
    tiles' rows ([a], or [b] where [n <= 16 < m]), its terms or its columns
    contiguous otherwise. So is an [init] whose axes do not merge or that shares
    memory with [dst] through another layout. A [complex64] call's [a] must have
    its terms contiguous to be read in place. Where [S > 1], the launches cut k,
    there is an [init], [dst] is of neither [float32] nor the operands' dtype or
    shares memory with an operand, or a [complex64] [dst]'s columns are not
    contiguous, each range's sums take 4 bytes of workspace an output, 8 a
    [complex64] one, and a last pass adds them into [dst]. An integer call's
    sums take 8 bytes an output, and the last pass is skipped only where the
    matrix units store into an integer [dst] of the accumulator's 32 or 64 bits.
    An operand narrower than a byte is widened into workspace in C order, a byte
    an element, where the matrix units read it or its axes do not merge, but
    where loaders read it, and so is such an [init] whose axes do not merge. A
    scaled operand's products with its scales are written into workspace in C
    order, 4 bytes an element, but where loaders read it. The casts of a call
    take one buffer of their distinct elements at the stage's dtype, an axis of
    stride 0 being one element there, of at most 64 MiB: past it the call is cut
    into pieces, each a call of a box of the outputs (ranges of batch elements,
    of [a]'s rows and of [b]'s columns, every term) that keeps the call's
    exchange, tiles, [S] and vector kernels, so no bit changes. Pieces take
    whole batch elements first; else, in each batch element, the operand whose
    cast takes at most 32 MiB is cast once and the other is cut, or both are cut
    within 32 MiB each, the smaller cast again for each piece of the larger:
    [p - 1] more casts of it for [p] pieces of the larger. A piece holds at
    least a row of [a] or a column of [b] with its terms. Where such a line's
    cast passes its share (what the other's cast leaves, or 32 MiB), the piece's
    call casts it in chunks of terms into a band of at most its share in
    workspace, before the tiles' launches of each chunk, which read the band in
    its place: each term of the line is read once more, and each chunk reads and
    writes its sums, 4 bytes an output a range. A call the vector kernels take
    casts each such line whole, and any call a line whose terms make several
    runs of strides: its buffer holds [k] elements of each such line at the
    stage's dtype, and the call raises {!Rig.Out_of_memory} where [d] lacks
    them; beside such a line, a line of the other operand takes a band of what
    it leaves of 64 MiB, and a band of a span of terms a range at least. Each
    piece casts and computes in submissions of its own, after the piece before,
    reading the operand not cast again: a 12 GB [int8] weight cut beside an [a]
    of 32 MiB reads about 40% more bytes than the call uncut, and a [Rows] call
    runs its prepass each piece. A piece's casts, its call and its copy each run
    as several submissions where their launches pass 10 s, as a call does.
    Without terms, a last pass alone writes [dst]. A [Rows] call's [b] is copied
    with its groups after its batch where its batch, contracting and free axes
    do not each merge, and its ids where their batch axes do not. Its prepass
    takes 4 bytes a row of a bucket, and for the tiles 4 more of a list, 12 a
    tile row of the bound and 8 a bucket. A [Contracting] call's prepass takes 4
    bytes a contracted index of a batch element, 8 a group of a batch element
    and 8 more a batch element, and 4 a group of a window ({b Time}) for each
    part of a batch element's indices, in parts of at least 4096 indices, of at
    most [2{^22}] such counts together or one part; its float sums take 4 bytes
    an output a range, its real form's for [complex64], the most ranges a group
    of [K] terms takes. A call whose [dst] does not merge its batch axes, its
    row axes and its column axes each into one axis computes in pieces as above,
    each into a temporary of [dst]'s dtype in C order, then copies it into
    [dst]: the temporary takes the pieces' buffer, or half of it beside casts,
    which take the other half, and a piece is cut further, along its batch, then
    its rows, then its columns, down to one output, until its temporary fits.
    Each piece's copy reads and writes its outputs once more and is a launch of
    its own. A [complex64] call whose [dst] is of another dtype computes so too,
    its temporaries [complex64] and cast into [dst]. A [Contracting] call is
    never cut: its casts take a buffer of 8 bytes a distinct element of each
    operand cast, and 8 an output where [dst] is of another dtype, whatever
    their size, and it raises {!Rig.Out_of_memory} where [d] lacks them. A call
    but a [Contracting] one of [2{^31}] outputs or more computes in pieces as
    above, each of fewer, cut the same way. A [Rows] call of more rows than its
    prepass reads in a launch's time, about 1.8 million of 8 groups, 96,000 of
    100,000 groups, and 12 million where it sorts none, computes so too, in
    pieces of whole batch elements, else of fewer rows of one: each piece's
    prepass takes workspace for its own rows, and no bit changes. A contraction
    takes no ticket. A call of more than 8 launches takes a submission of its
    own.

    A vector call reads its wider operand where it lies where its terms are
    contiguous or form Q8_0's blocks of a multiple of 32 contiguous terms, or
    where its columns are contiguous and its terms merge. A [float4_e2m1fn] one
    must also start at a whole byte, with even strides and none negative, and
    where its terms are contiguous, a scaled one's scale blocks along k must be
    a multiple of 8 terms or all of them. Otherwise it copies an unscaled one in
    C order, and writes a scaled one's products with its scales, 4 bytes an
    element: Q8_0's blocks stored with their columns contiguous take that pass,
    about 0.7 ns an element of the weight on the M1 Max. Its other operand is
    copied where its terms are not contiguous, and written as its products where
    scaled. Its sums take 4 bytes of workspace an output, and a last pass adds
    them into [dst], where there is an [init], [dst] is neither [float32] nor of
    the dtype of an unscaled [float16] or [bfloat16] other operand, or it shares
    memory with an operand; a [Rows] call's with an [init] also takes 4 bytes a
    row for its rows' buckets.

    {b Time.} The tiles run in blocks of [c] tiles: of 4 rows of tiles by all
    the columns of tiles where both number 8 or more, else of one row. A core
    holds as many tiles' groups at once as its 64 KiB of threadgroup memory and
    its 3072 threads allow. A launch weighs the rows of [a] and the columns of
    [b] its tiles read, once each, as the cache serves them, 4 bytes an output
    of a range's sum, twice where it resumes one, 2 operations a product, 4 for
    tiles of 16 x 64, and a chain of a step a term. A loader weighs its weight's
    bytes an element, and 512 operations an element it holds. A cast is a map of
    its own, before the call of the casts. A loader over a weight of terms
    contiguous reads 4 to 16 terms at a time, with one scale, at least where the
    weight's blocks and its scale's blocks along k are of a multiple of 16 terms
    and at least 32, as Q8_0's and MXFP4's are; it reads other weights an
    element at a time, slower. A [float4_e2m1fn] weight's runs of 8 elements are
    read as words where its first element starts on 4 bytes and its steps are
    whole words: 16 rows of MXFP4's 5760 x 2880 stored k x n take about 0.42 ms
    on the M1 Max, and 0.66 ms where the weight starts 2 bytes into a word.
    Launches take whole ranges in windows of the most tiles within a launch's
    time, a multiple of [lcm (G, c)] tiles, else of [c] tiles, else of one,
    while a window holds at least a wave of the GPU's groups or every tile. Else
    each launch takes one unit over a chunk of k, a multiple of 32 terms, in
    increasing k, resuming the sums before it, the largest unit whose 32 terms
    fit; else smaller windows. A scaled operand's products take a thread an
    element, in launches of the most elements within a launch's time. An integer
    call off the matrix units takes its outputs in one launch where that fits a
    launch's time, else in windows of 1, 1/2, 1/4 … of them, each over the
    longest chunks of k that fit, the ones of the fewest launches. A
    [Contracting] one takes chunks of its prepass's list instead: a launch
    takes, of every group's indices, those in each [J]th block of the list, so
    that long groups run together and a launch's indices stay within its time
    wherever the longest groups lie. It takes at least the launches of the call
    whose indices are all in one group, which it can't tell apart before the ids
    are read: 10 million indices in 10 million groups take about 950 launches,
    6.1 s on the M1 Max, and 100 million in 1000 groups about 270. A [Rows]
    call's prepass is one launch of one group, which reads the ids and then,
    where it sorts the rows, the buckets twice for each chunk of 2048 buckets: a
    call whose prepass takes longer than a launch's time computes in pieces of
    fewer rows ({b Memory}); a tile of its weighs its own reads of [b]. The sort
    takes 0.5 to 1 ns a row for each 2048 groups on the M1 Max, which the thread
    an output spares: 1 million rows of 16 terms and one column in 1 million
    groups take about 18 ms. A [Contracting] call's prepass counts and lists its
    indices a part a group, and scans each batch element's counts in one group,
    2048 counts at a time, in launches of the most groups within a launch's
    time. Where one group would take longer, it lists the call's groups in
    windows of the most that fit, one after another, each reading every id
    twice: past about 5.5 million groups, or 14 million indices in 100,000
    groups. The lists, and so the bits, are those of one window. A vector call's
    threadgroups of 128 threads each take a column group, [4 (32 / S) c] columns
    of [c] a lane, 1 for [float32], 4 for [float4_e2m1fn] and 2 for the other
    keys, and a pass of rows: 2 for [float16] and [bfloat16] past one row
    outside [Rows] calls, else 1. Over a weight of columns contiguous, its
    threadgroups are of 256 threads and 4 bytes of threadgroup memory a sum of
    each, at most 8, a lane holding 16 bytes of an unscaled weight's adjacent
    columns and a pass one row, or 8 adjacent columns of a scaled one and a pass
    4 rows but for [Rows] calls and one row. A column group's passes run
    together, and its launches take the most column groups within a launch's
    time, each pass weighing a read of its columns' weight. No bit depends on
    the launches. A [float32] call of 4096 rows, columns and terms takes 6
    launches. *)

(** {1:metal_fft Fourier transforms}

    [c2c] computes a [complex64] transform, [r2c] one of [float32] points into
    [complex64] bins and [c2r] one of [complex64] bins into [float32] points,
    along axes of at most [2{^32}] points. A line of [n] points of no prime
    factor past 7 runs an FFT of its points, and any other Rader's or
    Bluestein's convolution: Rader's where [n] is a prime whose [n - 1] has no
    prime factor past 7 and is at most 4096, Bluestein's otherwise, of the
    7-smooth length [m] from [2n - 1] to [2 (2n - 1)] that costs least; along an
    [r2c]'s or a [c2r]'s last axis of even [n], the line of [n / 2] points runs,
    by Bluestein's where not 7-smooth. A line of at most 4096 points runs in a
    group of threads, its points in threadgroup memory, in passes of DFTs, each
    pass past the first multiplying its points by roots of [n] first: its
    factors 2 first, three at a time as 8-point DFTs, then a 2- or 4-point DFT
    for those left, where the line then takes at most 256 threads, each taking
    [⌊8 / R⌋] of a pass's [n / R] [R]-point DFTs, as every power of two up to
    2048 does; else four at a time as 16-point DFTs, then a 2-, 4- or 8-point
    DFT; then its 7s, its 5s and its 3s. A longer line of [n = s M] points runs
    [M] lines of [s] points, multiplies each point by a root of [n], then runs
    [s] lines of [M] points, each the same way while [M] passes 4096, between
    transposes through workspace: at most [⌈log₂ n / 8⌉] lengths of lines, each
    of at most 4096 points. A line its layout does not keep in rows goes through
    workspace and back, its bits unchanged. At [n = 4096], where 16 lines or
    more lie side by side, one element apart, and a line's consecutive points
    lie at most 8 KiB apart, the three passes run instead as two launches of 16
    lines a group, the first pass, then the other two, through workspace: a
    choice of speed, made from the layout, that computes the same bits. Lines of
    at most 2048 points that lie one element apart run side by side, a group's
    lines' same points together, where no side is scattered or wide, in place of
    moving them into rows: the same bits too.

    A convolution runs its FFT of [m] points twice, each point of the first
    FFT's result multiplied by a kernel's between, then conjugated: in the
    line's group where [m] is at most 4096, else as longer lines, the chirps and
    the kernel's product in the transposes. Rader's, of [m = n - 1] points,
    loads point [g{^s}] as its point [s], [g] the least primitive root of [n],
    and gives bin 0 the sum of the first FFT's bin 0 and point 0, and bin
    [g{^-s}] the sum of point 0 and the conjugate of the second FFT's point [s].
    Bluestein's multiplies point [j] by the chirp [e{^-πi j² / n}] and pads to
    [m] points with zeros, and gives bin [k < n] the conjugate of the second
    FFT's point [k] times the chirp's [k]. The kernels and the chirps are
    rounded as the roots are.

    Along an [r2c]'s or a [c2r]'s last axis, a line of odd [n] runs as a complex
    line of real points: an [r2c] stores its bins up to [n / 2], and a [c2r]
    completes its bins by [X{_ n-k} = conj X{_ k}] as it loads them and stores
    the real parts. A line of even [n] runs as a line of [h = n / 2] complex
    points [x{_ 2j} + i x{_ 2j+1}]: an [r2c] splits its FFT's points [k] and
    [h - k] into bins [k] and [h - k], bin [h] from bin 0's pair, and a [c2r]
    makes its points [k] and [h - k] from bins [k] and [h - k] before its FFT,
    each pair with the root [w{_ n}{^ k}]: within the line's group, the root
    from one table, and past 4096 points [h], in launches of their own, a
    product of two. A [c2r] along several axes runs the others first, into
    workspace. The transforms decline those of other dtypes of an element or
    more, and those along an axis of more than [2{^32}] points; one of no
    element writes nothing, and an [r2c] of no point stores bins of [+0]. Each
    part of a root is the [float32] nearest its exact value, unless that value
    lies within [2{^-98}] of a halfway point, from tables made in double-double
    arithmetic on the host.

    A Bluestein line's tables are its kernel, [8 m] bytes, its chirp, [8 n], and
    past 4096 points its FFT's roots, [m / 128] bytes and 8 KiB. The host makes
    the kernel by an FFT of [m] points on one thread, in [32 m] bytes of its own
    memory and in time that grows as [m log m]: on an M1 Max, about 0.2 s at [m]
    of [2{^20}], 0.9 s at [2{^22}] and 3.8 s at [2{^24}]. A first call at a new
    [n] waits for it. Later ones do too where the tables together pass the 64
    MiB of constants a device keeps, as they do past [n] of about 2.7 million,
    or where other calls' constants have replaced them.

    A line of [l] points other than 4096, a line of [n] points or one of a
    longer line's, or a convolution's FFT, runs a {e step}, a GPU function
    specialised to [l] and the line's convolution. A call's first use of new
    steps waits while Metal makes them, together: on an M1 Max, about 0.1 s for
    the first and 15 ms for each other, a convolution's about 0.25 s and 35 ms,
    and a process's first call about 0.2 s more; where Metal's cache holds a
    step, which it does not promise, about 1 ms. A call along [a] axes, each of
    at most [2{^32}] points, uses at most [4 a] steps. [d] keeps the functions
    of the 256 steps made last, whatever their use since; one that drops out is
    made again at its next use.

    A line of [n] points [x] whose parts lie below its threshold in magnitude,
    the least of those that apply to it: [(1 - 2{^-17}) (π/2) 2{^115}] for a
    complex 7-smooth line of at most 4096 points, [(1 - 2{^-17}) 2{^124} / n]
    for a real one or a longer one, [2{^108}] for a Rader line and
    [(1 - 2{^-17}) 2{^124} / m{^2}] for a Bluestein line, gives a result within
    [e 2{^-24} √n ‖x‖₂ + c n 2{^-126}] of its exact transform in norm, [‖x‖₂]
    the norm of its points, a [c2r]'s those of the line its bins complete, bin
    0's and bin [n / 2]'s imaginary parts dropped; [e = 5.35 log₂ n] for a
    7-smooth [n] and [91 log₂ n + 236] for another, but along an [r2c]'s last
    axis of even [n], [e(n / 2) + 11], and a [c2r]'s, [e(n / 2) + 20]; and
    [c = 13.29], [42] for a Rader line and [76 √n + 72] for a Bluestein line,
    along an [r2c]'s or a [c2r]'s last axis of even [n] the [c] of the line of
    [n / 2] points, which covers the flushing of its split or its pre-pass too,
    and which is never a Rader line: Bluestein's convolution computes it where
    [n / 2] is a prime past 7. The second term bounds the flushing of subnormals
    ({b Subnormal numbers}): each operation on a part errs by less than
    [2{^-126}] where it flushes, twice that for a product by a root, and the
    arithmetic that remains carries the error to the result multiplied by at
    most its norm; over the line's loads and each pass's products and levels of
    sums, its steps' in turn, that is [c n 2{^-126}], [c] a bound over every
    sequence of passes, finite since a pass's share falls with the points before
    it (7.52 at 4096, 12.98 at 2187). A convolution's [c] sums the same over its
    loads, its products, both FFTs and its sums, with the norm of the kernel's
    product and the FFT after it, which grows as [√n] for Bluestein's. No value
    a complex 7-smooth line of at most 4096 points computes, intermediate sums
    included, exceeds [4n/π] times its largest part in magnitude, so the exact
    values stay below [2{^128}] under [(π/2) 2{^115}], and the margin [2{^-17}]
    keeps their roundings finite. A real 7-smooth line's or a longer one's stay
    within [(2 + 2√2) n] times it: each value a sum over at most [n] points of
    at most twice a point's part each; an [r2c]'s split's two operands, from the
    sum and the rotated difference of its FFT's points [k] and [h - k], each
    within [√2 n] times it, as those points lie within [√2 n / 2] times it, and
    their sum twice a bin's real part; and a [c2r]'s pre-pass's points' parts
    within [2 + 2√2] times the bins'. A convolution's values stay below
    [2{^128}] under its own threshold. Rader's: its FFTs within [4m/π] times
    their points' parts, the kernel's within [√n / m] in magnitude, so within
    [(16√2/π²) m √n] times the line's largest part. Bluestein's: the chirped
    points within [√2] times it in magnitude, so the first FFT's values within
    [√2 n] times; the kernel's within [(2n - 1) / m]; the second FFT's values,
    partial sums included, and the chirps' products after it within
    [√2 n (2n - 1)], at most [(√2/2) m (m + 1)] times, below [2{^123.6}] under
    the threshold. A halved line's split at most doubles that and its pre-pass
    multiplies it by [2 + 2√2], below [2{^126}]. The line of parts [±m] whose
    bin 1 is greatest reaches [2{^128}] near [(π/2) 2{^115}], and past it a part
    of the result may be infinite or NaN. An [Inverse] transform is the
    conjugate of the [Forward] transform of the conjugated operand, bit for bit,
    signs of zeros included. A line's bits depend on its points alone, whatever
    its array's layout, batch or offset. *)

(** {1:sorting Sorts and numbering}

    [sort] and [unique] compute every dtype, every layout of their operand,
    direction and number of kept elements, and keys of any number of columns,
    into C-contiguous destinations. They use only integer arithmetic on the
    elements' bits, so their results are the contract's exact ones, subnormal
    numbers included.

    An element's key has [k] bytes: the element's, or one where it has fewer
    than 8 bits. A sort's launches depend on its slices' length [n]:
    - A slice of at most 4096 elements, 2048 of [complex128], sorts in a group's
      threadgroup memory: one launch. One of more than 512 elements, and at most
      2048 of 8 bytes or 1024 of 16, sorts as one run instead (below) where its
      estimate is less that way and its elements are contiguous or narrower than
      a byte: one launch.
    - A longer slice that keeps at most a quarter of that is selected: a launch
      zeroes the selects, a round of radix select takes a launch for each of the
      [k] key bytes and of the [p] bytes of [n - 1], a launch gathers the
      elements kept and one sorts them: [k + p + 3] launches.
    - Any other slice sorts by radix or by runs and merges, whichever its
      estimate is less for, and by radix where [k] is 1 and [n] passes [2{^17}],
      or past [2{^31}] elements. By radix, a launch zeroes the digit counts, one
      counts the digits of every byte of the keys, then each byte takes a launch
      that moves the elements, after one that counts where a slice has several
      parts: [2 + k] or [2 + 2k] launches. A slice takes parts enough for a few
      groups a core, at most 256, and more where a part's launch would pass 50
      ms. A byte that every key of a slice shares is skipped within its
      launches. By runs and merges, a launch sorts each run of [R] elements of a
      slice in a group, [R] 4096 for elements of at most 4 bytes and 1024 for
      wider ones, then each of [M = ⌈log2 ⌈n / R⌉⌉] launches merges pairs of
      runs into one: [1 + M] launches.

    Where a slice's elements, of a byte or more, are not contiguous, as along
    the first axis of a matrix, a sort copies its slices contiguous into
    workspace first, in a copy's launches, where its estimate is less that way,
    but for slices that fit a group and 1-byte elements of an [x] of at most 32
    MiB, which it reads where they lie. Slices beside one another along the last
    axis of the others, each element a 128-byte line from its slice's next, are
    estimated to read each line once for as many of them as a line holds and a
    wave of the M1's groups runs at once. A launch whose estimate passes 50 ms
    runs as several, each over a range of its groups, and the call then takes a
    submission of its own. A sort whose values or positions share a byte with
    [x], as where the values are [x], sorts a copy of [x] in workspace, made in
    a copy's launches, unless it selects or merges runs, whose launches that
    store read no [x]. Arrays over one buffer share a byte where the bytes their
    elements reach do. Each launch's unit of work, a group's, is bounded
    whatever the extents, so no sort or numbering is declined.

    A numbering of [r > 0] rows of [w > 0] columns zeroes its bit words in one
    launch, sorts the rows a column at a time from the last, each column as a
    sort of 8-byte keys, then numbers them in four launches. A numbering of no
    row takes one launch. A numbering of more than 8 columns takes a submission
    of its own.

    {2:sorts_memory Memory}

    Workspace a call, [e] an element's bytes (one below 8 bits), [c] the block's
    4096 elements (2048 of [complex128]):
    - block: none.
    - select: [count * 1088] bytes of state, [count * 2112] from [2{^32}]
      elements a slice, and [count * c * (e + 8)] of candidates.
    - radix: [count * k * 256 * 8] bytes of digit counts, 16 from [2{^32}]
      elements a slice; [count * 4] of masks; [count * P * 256 * 4] where a
      slice has [P > 1] parts, 8 from [2{^32}]; and about [count * n * (e + 4)],
      [e + 8] from [2{^32}], for a buffer where [k >= 2] and a second where
      [k >= 3]. The second lies in the positions where a sort of 32-bit
      elements, below [2{^32}] a slice, keeps every element of slices whose
      positions follow one another.
    - runs and merges: about [count * n * (e + 4)] bytes for a buffer where
      [M >= 1] and a second where [M >= 2]. The second lies in the positions
      where a sort of elements of at most 4 bytes keeps every element of slices
      whose positions follow one another and share no byte with [x].
    - numbering: about 64 bytes a row: 40 of order, numbers and first rows, 24
      of a column's sort buffers.

    A sort that copies [x] first takes [count * n * e] bytes more. A call whose
    workspace passes 64 MiB takes a buffer of its own. *)

(** {1:metal_index Gathers, scatters, assemblies and folds}

    [gather], [gather_ranges] and [assemble] move elements bit for bit, at every
    dtype, from operands of any layout into C-contiguous destinations. Each
    moves its elements in {e units}, one a thread. Its axes are first merged,
    each into the one outside it, where the destination, the source and the
    positions all step alike, an element's bytes counting as an innermost axis:
    a C-contiguous [float32] [[4; 2]] is one axis of 32 bytes. For elements of a
    byte or more, the unit is then the widest of 16, 8, 4, 2 and 1 bytes that
    divides the addresses of both ends, each end's stride along every merged
    axis in bytes, and the innermost axis's bytes where both ends step one byte
    along it, else a byte; a take of whole rows moves 16 bytes a thread. An
    element of 1 or 4 bits is a unit of its own, stored by atomic operations on
    its 32-bit word, so that the elements beside it in that word, another
    array's included, keep their bits. A unit weighs 128 operations, 64 more for
    each axis past the first once adjacent axes that step alike are merged, 4096
    where a launch's units reach [2{^32}], and 512 more for an atomic store.
    Units go in launches each within the time a launch allows. A move of more
    than 4 axes once merged takes a constant of 40 bytes an axis. A call
    declines where one unit's launch would pass the time a launch allows.

    [gather_ranges] first writes, for each lead index, the running maxima of
    [ends] into workspace: 8 bytes a run and 16 a row, each group of 256 threads
    taking 4096 runs. A row of more than 4096 runs takes levels of the groups'
    maxima, 8 bytes each, and a launch a level that carries them into the level
    below. A thread a position of [dst] along the runs' axis then finds its run
    by halving the row's maxima, [⌈log₂ k⌉] reads for [k] runs, and writes its
    source position, which a gather then reads: 4 bytes a position where [x]'s
    runs' axis has fewer than [2{^31}] elements, else 8. The positions take at
    most 64 MiB of workspace: past it, the call writes and gathers them a chunk
    at a time, through the same 64 MiB.

    [assemble] writes the fill where its pieces do not cover [dst], as moves of
    a pattern in units: around the largest box of a piece whose ranges step by
    one, at most two boxes of [dst] an axis (along each axis, the indices before
    and after the box's, within the box's ranges along the axes before it), else
    over the whole of [dst]. It then moves each piece in the order given, a
    launch or more each, so that the last piece over an element gives it. A
    first piece that is [dst]'s own elements in place moves nothing. A fill
    around a box of [r] axes is so up to [2 r] launches, and a call of more than
    8 launches takes a submission of its own.

    [scatter] computes [Set] at every dtype, and [Add], [Max] and [Min] at every
    dtype {!Nx_kernel.S.scatter} takes them at but [float64] and [complex128],
    which it declines. It first moves [into] into [dst], unless they are one
    array, then writes only the elements an update lands on, so every other one
    keeps [into]'s bits, a signalling NaN's and a subnormal's included.

    With [~unique], or updates of extent 1 along the axis, a launch moves each
    update to its target for [Set], in units as [assemble] does, and combines
    each into its element for the others, a thread an update. Without either,
    [Add] at the integers of 32 and 64 bits, and [Max] and [Min] at those of 32
    bits and at [float32], combine each update into its element by atomics, a
    thread an update and without workspace: the order in which a target's
    updates land changes no bit. At [float32] a launch first writes into [dst]
    an image of each element of [into] whose order as an integer is the
    combine's, any NaN winning over every number, and another turns the images
    back after the updates: the elements no update lands on still get [into]'s
    bits. A launch's estimate counts all its updates on one target, whatever
    [idx] holds.

    Every other call sorts the updates by target. An {e entry} is one update, or
    the row of them along the innermost axes that [idx] steps 0 along, as where
    whole rows scatter: a launch writes each entry's target as its key, a radix
    sort orders the keys, stably, and a launch moves each target's last entry
    for [Set]. The others combine each target's entries in [⌈⌈log₂ m⌉ / 8⌉]
    passes, at least one, for updates of extent [m] along the axis. A pass
    combines, for each 256 consecutive blocks of the positions the pass before
    combined, the values of those blocks: a thread takes up to 8 consecutive
    columns of an entry and combines at most 256 values of each in a pass,
    however many updates share a target, and the launches and their estimates
    depend on the operands' shapes and layouts alone.

    A float [Add] so gives [x + S] at a target [x] of [n >= 1] updates, [S]
    their sum by the complete binary tree over the positions along the axis: at
    each node the sum of its lower half's updates plus the upper half's, or the
    one that has updates. It has the same bits whatever the launches, [~unique]
    and the layouts. Narrow floats are summed in [float32] and rounded once. A
    value passes through at most [h = min n (⌈log₂ m⌉ + 1)] additions, so the
    result, before that rounding, is within [γ(h) (|x| + Σ|uᵢ|)] of the exact
    sum ({!Nx_kernel.section-bounds}), and at [float32], [bfloat16] and each
    part of [complex64] within [(1 + γ(h)) (2n + 1) 2{^-126}] more for what
    {b Subnormal numbers} flushes. Integer sums wrap, and [Max] and [Min] are
    {!Nx_kernel.Prog.Maximum} and [Minimum], exact on subnormal numbers.

    A scatter that sorts takes workspace, for fewer than [2{^32}] entries and
    rows of [dst]: at most 28 bytes an entry, 4 more an update for [Add], [Max]
    and [Min], 8 at 64-bit dtypes, and 64 KiB. Past [2{^32}] rows of [dst], an
    entry takes 8 more. A call of more than 16 launches takes a submission of
    its own.

    [fold] computes at every dtype {!Nx_kernel.Prog.Add} takes but [float64] and
    [complex128], which it declines. A thread an element of [dst] finds the taps
    that read it and adds them from left to right in C order of their numbers,
    each addition {!Nx_kernel.Prog.Add}'s, so that a narrow float or a 4-bit
    integer rounds or wraps at each one: nx.cpu's association, and nx.cpu's bits
    where no [float32] or [bfloat16] operand or partial sum is subnormal. It
    finds a window's first tap that reads an element by a division by
    [step / dilation] and one by [step] where the dilation divides the step,
    else by at most [step / gcd (step, dilation)] divisions by [step], and each
    later one by an addition. A division is 32-bit, 64-bit where [dst] has
    [2{^32}] elements or more or a padded position or a step reaches [2{^31}].
    Its element indices, positions in [x], taps and tap numbers are 32-bit where
    each lies below [2{^30}], else 64-bit. An element of 1 or 4 bits is stored
    as a gather's is. Where an element's taps would take one launch past its
    time, the fold runs as launches of ranges of tap numbers, each adding its
    taps onto the sums the last left in [dst], so that the ranges leave every
    bit as one launch would. A fold takes a constant of 136 bytes an axis and a
    window, and 8 bytes a window for each range past the first.

    A fold without interior padding whose windows' taps each reach no further
    than their step reads each element of [dst] from at most one element of [x]:
    it moves those elements as [assemble] moves a piece, after a fill of [+0]
    around the box they cover where their indices follow each other along every
    axis, else over the whole of [dst]. Along an axis, the taps that land in
    [dst] are a first window's from some tap on, whole windows, and a last
    window's up to some tap: a move each product of these, at most [3{^w}] for
    [w] windows. Where their dispatches would take more than a launch's time,
    the fold kernel computes it instead. *)

(** {1:matrices Matrices}

    [cholesky], [lu], [solve_triangular] and [qr] compute every call at
    [float32] and [complex64], and decline the others. {!section-spectral}
    states which calls of [eigh], [svd] and [eig] compute. An operand whose
    batch axes do not merge into one strided axis, such as one that permutes
    them or repeats a matrix along one of them, is copied into the workspace
    first, each matrix once an index of the batch.

    Each routine computes on [a′], its operands with each subnormal element read
    as a zero of its sign, and its results are [a′]'s. Each element of
    [cholesky]'s, [lu]'s and [solve_triangular]'s results takes the operations
    of the unblocked right-looking algorithm: its updates in step order (from
    the last row for an upper [op a]), each one fused multiply-add into its own
    value, a complex one two for each of its real and imaginary parts, its terms
    in the order {!Nx_kernel.section-contraction} numbers them, and its division
    last. A division by a complex number whose imaginary part is [0], as
    Cholesky's pivots are, divides each part of the dividend by the divisor's
    real part, and any other is [Fdiv]'s ({!Nx_kernel.Prog}). A matrix's results
    are a function of its values alone, whatever its batch.

    With [γ] as {!Nx_kernel.section-bounds} defines it, [ν(k) = k 2{^-126}], [k]
    doubled at [complex64], and [|·|] taken elementwise, the bounds below hold
    for [a′]. Their [ν] terms bound what flushing below the least normal number
    adds.
    - [cholesky]: [L Lᴴ = a′ + Δ] with
      [|Δ_ij| <= γ(n + 1) (|L| |Lᴴ|)_ij + ν(n + 1) (1 + L_jj)], and NaN for a
      matrix that is not definite. The [Upper] factor is the [Lower] one's
      conjugate transpose, bit for bit.
    - [lu]: [L U = P a′ + Δ] with
      [|Δ_ij| <= γ(k + 2) (|L| |U|)_ij + ν(k + 2) (1 + |U_pp|)], [p = min(i, j)]
      and [P] the rows' permutation.
    - [qr]: with [g = γ(k (2m + 10))] and [h = ν(k (2m + 10))], each column
      [a′_j] has [‖a′_j - q r_j‖₂ <= g ‖a′_j‖₂ + √m h], and each element of
      [qᴴq - I] is at most [g] in magnitude.
    - [solve_triangular]: [(op a′ + Δ) x = b′ + δ] with
      [|Δ| <= γ(n + 2) |op a′|] and [|δ_i| <= ν(n + 2) (1 + |(op a′)_ii|)] for
      each column of [b′], and NaN for a matrix whose [op a′] has a zero on its
      diagonal. *)

(** {2:spectral Spectral routines}

    [eigh], [svd] and [eig] compute, at [float32] and [complex64], these calls:
    - [eigh] of order at most 32, by cyclic Jacobi in a group's threadgroup
      memory; past 32, by reduction to a real tridiagonal [T] in panels of 32
      columns, then for [w] alone bisection on [T], and with [v] divide and
      conquer on [T], its leaves of 32 by Jacobi, and the panels' reflectors
      applied to its vectors;
    - [svd], with the vectors or without, [k = min(m, n)]: where [m] and [n] are
      at most 32, by one-sided cyclic Jacobi in a group's threadgroup memory; of
      [k = 0], its factors the identity's columns. Past 32, [a′], or its
      transpose where [m < n], is scaled by the power of 2 that brings its
      largest part to at least 1 and below 2, and, where it is not square,
      factored as [q r], as [qr] factors it. Then [r]'s svd is by Jacobi where
      [k <= 32]; past it, by reduction of [r], or of the square [a′], to a
      bidiagonal matrix in panels of 32 columns, then on its Golub-Kahan matrix,
      a tridiagonal of order [2k] and eigenvalues [±s], by bisection for [s]
      alone, and with the vectors by [eigh]'s divide and conquer, the halves of
      its vectors made orthonormal by a QR each and the panels' reflectors
      applied to them. [q] is applied to the left vectors last;
    - [eig], with [v] or without: each matrix balanced, reduced to Hessenberg
      form [H = Qᴴ b Q] in panels of 32 columns and to Schur form [H = Z S Zᴴ]
      by shifted QR, then for [v] the eigenvectors of [S] by back substitution
      in blocks of 127 rows from the bottom and of 512 columns from the right, a
      group a column, each block of rows' terms on the rows above added by a
      product, each block of columns multiplied by [Z]'s columns to its last,
      and the balancing undone. [H] of order at most 75 iterates by the
      double-shift QR in a group. Past 75 it iterates by the multishift QR with
      early deflation of Braman, Byers and Mathias (SIAM J. Matrix Anal. Appl.
      23(4), 2002): 16 shifts a sweep, chased as small bulges in windows of 32
      rows, and an early deflation on a window of at most 32 rows at the active
      block's foot. A group a matrix runs the iteration and applies each
      window's and each early deflation's transformation to the rows and columns
      near it, and a launch over the GPU applies the rest to [H] and to [Z]
      before the group's next.

    A call declines where one step of one matrix is estimated past one launch's
    50 ms ({b Time}, above). [eigh] with [v] declines past order about 28,900,
    and [svd] with the vectors past [k] of about 14,400, where a group prepares
    a merge of divide and conquer's deflation; [svd] declines for [s] alone past
    [k] of about 52,900, where a step of bisection counts a whole matrix's
    eigenvalues. [eig] declines past order about 35,900, where balancing
    composes a matrix's permutation in one thread, two dependent reads a row,
    and passes it, and at [complex64] with [v] past 25,200, where a double-shift
    sweep of a block of 75 rows or less, over its rows and columns of [H] and
    [Z], passes it; its workspace (below) is then about 6 GB a matrix at
    [float32], 11 at [complex64] for [w] alone and 6 with [v]. [eig] plans the
    launches its limits below allow a matrix that does not converge, and
    computes a call however many they are and whatever their estimate, past a
    call's 10 s ({b Time}) among them: a matrix that converges leaves the
    launches past its last empty. Every other call of them declines. Each
    computes on [a′], as {!section-matrices} states, and a matrix's results are
    a function of its values alone, whatever its batch. Jacobi iterates to 60
    sweeps and a root of divide and conquer's secular equation to 30 steps.
    [eig]'s QR iterates on [H] of order [h], the order balancing leaves to
    iterate on, with [m = max(10, h)]: past order 75, to [20 (⌈m/16⌉ + 10)]
    multishift sweeps of the matrix in all, whose shifts times the order of the
    active block they sweep total at most [11 m (m + 186)], and to as many early
    deflations as sweeps and [m] more, since a sweep follows every early
    deflation that deflates nothing; at order 75 or less, and on each block of
    order [k <= 75] that deflation leaves, to [30 max(10, k)] double-shift
    sweeps. A matrix on which an iteration does not converge within its limit,
    or that holds a NaN or an infinity where it is read, is NaN in every result.
    Otherwise, with [γ] and [ν] as {!section-matrices} defines them, [‖·‖_F] the
    Frobenius norm and [‖·‖₂] the spectral one:
    - [eigh]: with [g = γ(16n)] and [h = ν(16n)],
      [‖a′ - v diag w vᴴ‖_F <= g ‖a′‖_F + h] and [‖vᴴv - I‖_F <= g]; each
      eigenvalue within [g ‖a′‖₂ + h] of [a′]'s.
    - [svd]: with [g = γ(16 max(m, n) + 100)] and [h = ν(16 max(m, n) + 100)],
      [‖a′ - u diag s vh‖_F <= g ‖a′‖_F + h] over [u]'s first [k] columns and
      [vh]'s first [k] rows, [‖uᴴu - I‖_F <= g] and [‖vh vhᴴ - I‖_F <= g],
      reduced or complete; each singular value within [g ‖a′‖₂ + h] of [a′]'s.
    - [eig]: it balances [a′] into [b = D⁻¹ Pᵀ a′ P D], [P] a permutation and
      [D] diagonal, of powers of 2 that bring each row's norm near its column's,
      in at most 256 passes over the rows; a matrix that needs more keeps the
      [D] its 256 passes reach. With [g = γ(16n)] and [h = ν(16n)], [w] is the
      spectrum of [a′ + E] with [‖D⁻¹ Pᵀ E P D‖_F <= g ‖b‖_F + h], with [v] or
      without, and each column [v_j] has [|‖v_j‖₂ - 1| <= g] and
      [‖D⁻¹ Pᵀ (a′ v_j - w_j v_j)‖₂ <= (g ‖b‖_F + h) ‖D⁻¹ Pᵀ v_j‖₂].

    No analysis of rounding gives the bounds of [eigh] and [svd] past 32: tests
    hold results to them, on random matrices and on deficient, graded and
    clustered ones, of few distinct rows and of equal elements. The last two,
    scanned at orders 33 to 1,100 and tried up to 6,144 with [eigh] and 4,096
    with [svd], lose the most orthogonality found, under 0.4 of [g].

    [eigh]'s [w] ascends. [svd]'s [s] descends. [eig]'s [w] is in the order the
    Schur form's diagonal leaves it, and each column of [v] has an element of
    largest magnitude real and positive. On real [a], [w]'s values that are not
    real come in adjacent conjugate pairs, the one of positive imaginary part
    first, with conjugate columns of [v], a pair's imaginary part below
    [2{^-126}] in magnitude [±2{^-126}], its sign kept; a real value has a [+0]
    imaginary part and its column of [v] [+0] imaginary parts.

    [eigh] past 32 takes workspace of at most [n² + 62 n] elements of [a]'s
    dtype, [3 n] floats, [6 n] ints and 32 bytes a matrix for [w] alone, and
    with [v] [2 n² + 1,840 n] elements, its products' copies and sums included,
    [3 n² + 82 n] floats, [8 n] ints and 24 bytes; [svd] past [M = max(m, n)] of
    32, for [s] alone, at most [k² + 102 k + 128] elements of [a]'s dtype, [7 k]
    floats, [6 k] ints and 36 bytes a matrix, and where [M > k]
    [M k + 2 M + k + b (2 M + 4 k)] elements more, [b = min(k, 128)]; with the
    vectors, [c] the columns of the factor of [M] rows, [k] or, complete, [M],
    at most [k (3 M + 2 c + 4 k + 2) + 2 M] elements, [k] floats and 36 bytes a
    matrix where [k <= 32], and past it [k² + 102 k + 128] elements,
    [14 k² + 190 k + 8,192] floats and 36 bytes, and where [M > k]
    [M k + 2 M + k + b (2 M + 4 k + 2 c)] elements more; and where [M > k], for
    its products' sums at most [64 b min(c, 1,024)] elements a matrix, [c = k]
    for [s] alone; [eig], [n² + 97 n + 1,024] elements for [w] alone, and with
    [v] at most [3 n² + 97 n + 1,024] up to order 512 and [n² + 1,604 n + 1,024]
    past it, [4 n] floats, [n] ints and 148 bytes of the iteration's state a
    matrix, a scratch, the largest of [4 n] bytes, past order 75
    [min(8 n², 4,096 + 2{^17} t)] bytes, and [4 (b + 1) ⌈n / 127⌉] bytes and
    past order 127 [128 (b + 1)] elements more, [t] an element's bytes and
    [b = min(n, 512)], and for its products' sums and copies at most
    [641 n + 1,171,456] elements a matrix, [1,171,456] for the sums of a
    product's ranges of terms, which span at most 286 tiles of 64 x 64 outputs;
    [eig] forms [Z] in [v]'s memory. A matrix's [a], results and workspace then
    take about [8 n²] bytes at [float32] for [w] alone, [16 n²] with [v], and
    [16 n²] and [24 n²] at [complex64], 48 GiB from order about 80,300, 56,800,
    56,800 and 46,300. At [complex64], [v] may be [a] itself, since [eig] reads
    [a] only before it first writes [v], and a matrix then takes [8 n²] bytes
    less. An [a] that is not C-contiguous is copied first, into [m n] elements
    more a matrix. Alignment adds at most 512 bytes a matrix and 2 KiB a call.
*)

(** {1:metal_attention Attention}

    [attention] computes every case {!Nx_kernel.S} offers at a [float32]
    accumulator, of [float16], [bfloat16] or [float32] queries, keys and values,
    over dense or paged keys, with any lengths, starts or page table rows, and
    any pair program. It declines a call of [float64] queries or accumulator
    ({b Float64 and complex128}).

    A group runs up to 32 query rows of one key head: of [c] of its [g] query
    heads, [c = min g (max 1 (32 / min tq 32))], [min tq (32 / c)] rows each.
    Each row reads its keys in blocks of 64 counted from key 0, from the block
    holding its start up to its length. It keeps [m], [l] and [a] of [dv]
    elements from [-∞], [+0] and [+0], as nx.cpu's: [q·k] fused in increasing
    dimension from [+0] times the scale; [m'] the greatest of [m] and the
    block's scores, a NaN where one is; where [m'] is [-∞] the weights are [0],
    [α = 1], and [m] and [l] stay as they were, else [α = exp (m - m')], the
    weights [exp (x - m')] and [l = α l + s] in one fused multiply-add, with [s]
    the weights' sum through nx.cpu's eight lanes; then the weight of each
    visible pair that output 2 drops is [0]. Then, whatever [m'], the block's
    part [p] sums the weights times the values from [+0], fused in increasing
    key, over the kept pairs alone where a value is a NaN or an infinity, and
    [a = α a + p] in one fused multiply-add. A block in which the row has no
    visible pair leaves its state as it was. Then [o = a / l + 0] rounded once,
    and [lse = m + log l]; a row of no weight takes [o = +0] and [lse = -∞].
    [exp] and [log] are {!Nx_kernel.Prog.Exp}'s and {!Nx_kernel.Prog.Log}'s.
    That is nx.cpu's arithmetic over one span of keys, so [o] and [lse] are
    within nx.cpu's bounds, but where a value is subnormal
    ({b Subnormal numbers}). A value at a pair hidden from a row or dropped
    never reaches its [o]. A key outside \[start, length) or of a table entry
    outside \[[0], [pages]) is never read. A table row outside the table sees no
    key.

    {b The pair program.} A launch computes outputs 0 and 2 where each is the
    constant [true] or a [bool] load, and output 1 where it is the score, or the
    score added to, subtracted from, subtracted from by or multiplied by a
    [float32] load or a node that does not read the score. Other nodes of an
    output that do not read the score are {!map}'s launches into temporaries
    before it, at [lead… × hq × tq × tk] elements each. An output 1 of any other
    form takes a launch that stores each score, [4] bytes a pair, then {!map}'s
    launch of output 1 over them, before the launch that reads it. Each
    temporary holds its node's values, so the bits are the program's.

    {b Time.} A launch takes the most groups whose estimate fits a launch's time
    ({b Time budget}); a call whose group alone passes a launch's is declined.

    {b Memory.} A group takes threadgroup memory by its dtype and its [dk]: at
    [float16] and [bfloat16], 11376 bytes where [dk] is 64 or less and 20592
    where it passes 64; at [float32], 15472 and 28784; and 256 more where output
    2 is not the constant [true]. *)

include Nx_kernel.S

(**/**)

val bound_sorts : parts:int -> wide:int -> unit
(** [bound_sorts ~parts ~wide] makes a radix pass cut a slice into at most
    [parts] parts in place of 256, more only where a part's launch would pass
    its budget, and a slice of at least [2{^wide}] elements take 64-bit
    positions and counts whose low words carry at bit [wide], in place of
    [2{^32}] and 32, so that tests reach them with small arrays. It applies to
    calls planned after it returns.

    Raises [Invalid_argument] if [parts] is not in \[1; 256\] or [wide] not in
    \[1; 32\]. *)

val bound_fresh : workspace:int -> tickets:int -> unit
(** [bound_fresh ~workspace ~tickets] makes a call take buffers of its own past
    [workspace] bytes of workspace and [tickets] bytes of tickets, in place of
    64 MiB and 4 MiB, so that tests reach them with small arrays. It applies to
    calls planned after it returns.

    Raises [Invalid_argument] if a bound is negative or above its kept size. *)

val bound_kept : launches:int -> unit
(** [bound_kept ~launches] makes a call of more than [launches] launches take a
    submission of its own, so that tests reach one with small arrays; [max_int]
    restores the library's rule. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [launches] is negative. *)

val bound_iterations :
  sweeps:int -> steps:int -> qr:int -> passes:int -> secular:int -> unit
(** [bound_iterations ~sweeps ~steps ~qr ~passes ~secular] sets the spectral
    routines' limits ({!section-spectral}) to [sweeps] Jacobi sweeps,
    [qr max(10, k)] double-shift sweeps of [eig] on a block of order [k <= 75],
    [passes] of [eig]'s balancing and [secular] steps of a root of divide and
    conquer's secular equation, so that tests reach each limit with small
    matrices; makes a launch of a step that resumes where the last stopped,
    [eig]'s QR and its back substitution's blocks among them, run at most
    [steps] of its steps, a back substitution's step a row, so that they reach
    every place a launch can end.
    [~sweeps:60 ~steps:max_int ~qr:30 ~passes:256 ~secular:30], the initial
    values, restores them. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [sweeps], [steps], [passes] or [secular] is
    below [1] or [qr] is negative. *)

val bound_schur :
  ?epoch:int ->
  ?allowance:float ->
  sweeps:int ->
  shifts:int ->
  window:int ->
  unit ->
  unit
(** [bound_schur ?epoch ?allowance ~sweeps ~shifts ~window ()] sets [eig]'s
    multishift QR limits ({!section-spectral}), with [m = max(10, h)], to
    [sweeps (⌈m/16⌉ + 10)] sweeps and [shifts m (m + 186)] for their shifts
    times their blocks' order, so that tests reach them with small matrices;
    makes a launch of the QR run at most [epoch] windows of a sweep, the
    library's choice where absent, and spend [allowance] of the work the library
    gives it, at least twice its largest step's, [1.] where absent, so that
    tests reach sweeps of several launches and launches that end at each kind of
    step; and stops the Schur form of an early deflation's window of [j] rows,
    and of the [j] rows at the active block's foot whose eigenvalues give a
    sweep its shifts where the window leaves too few, after [window j²] bulge
    positions and the sweep that passes them, its rows not yet converged then
    deflating nothing and giving no shift, so that tests reach those cases. The
    cap applies to those forms alone: a block of order 75 or less iterates to
    [bound_iterations]' [qr] sweeps. [~sweeps:20 ~shifts:11 ~window:2 ()], the
    initial values, restores them. The results' bits follow none of [epoch]'s
    and [allowance]'s values, and the workspace none of the arguments. It
    applies to calls planned after it returns.

    Raises [Invalid_argument] if an argument is negative, [epoch] is not
    positive, or [allowance] is not in (0, 1\]. *)

val bound_direct : bool -> unit
(** [bound_direct b] makes a direct map or reduction, or a cast ({b Time}), run
    its tape where [b] is [false], so that tests check the two against each
    other; [true], the initial value, restores the library's rule. It applies to
    calls planned after it returns. *)

val bound_columns : bool -> unit
(** [bound_columns b] makes a direct reduction down columns run the row path
    where [b] is [false], so that tests check the two against each other;
    [true], the initial value, restores the library's rule. It applies to calls
    planned after it returns. *)

val bound_copy : wide:int -> unit
(** [bound_copy ~wide] makes a copy of elements one at a time take 64-bit
    indices in a launch that reaches its element [2{^wide} - 256], in place of
    [2{^32} - 256], and a copy of rows take 64-bit byte indices in a launch that
    reaches its byte [2{^wide} - 256] and in every launch where an extent of its
    axes, its row's in bytes, passes [2{^wide} - 256], so that tests reach them
    with small arrays. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [wide] is not in \[9; 32\]. *)

val bound_fft_wide : int -> unit
(** [bound_fft_wide n] makes a Fourier transform's side take 64-bit offsets
    where a line's points span more than [n] elements, in place of [2{^31} - 1],
    so that tests reach the transposes and pairs of such sides, and the plans
    that route their lines past the steps, with small arrays. It applies to
    calls planned after it returns.

    Raises [Invalid_argument] if [n] is past [2{^31} - 1] or below [8191], the
    span of a step's rows, a halved line's [8192] floats at most. *)

val bound_index :
  ?runs:int ->
  ?region:int ->
  ?narrow:int ->
  ?taps:int ->
  ?keys:int ->
  unit ->
  unit
(** [bound_index ~runs ~region ~narrow ~taps ~keys ()] makes a range gather's
    runs take levels of [runs] runs (defaults to 4096), a power of two at most
    4096, so that tests reach two and three levels with few runs; its positions
    take at most [region] bytes at a time (defaults to 64 MiB), at least 8, so
    that tests reach several chunks with few positions; and they take 64 bits
    where the source axis has [2{^narrow}] elements or more (defaults to 31),
    from 1 to 31, so that tests reach 64-bit positions with small arrays; and a
    fold divides in 64 bits where a padded position or a step reaches [2{^taps}]
    (defaults to 31), from 1 to 31, and holds its indices, positions and taps in
    64 bits where one reaches [2{^(taps - 1)}], so that tests reach both with
    small arrays; and a scatter that sorts its updates divides in 64 bits where
    they have [2{^keys}] units or more, and takes 64-bit keys from as many
    targets (defaults to 32), from 0 to 32, so that tests reach both with small
    arrays. A bound left out takes its default. It applies to calls planned
    after it returns.

    Raises [Invalid_argument] if a bound is outside its range. *)

val bound_offsets : int -> unit
(** [bound_offsets n] makes an attention index its keys and values in 32 bits
    only where each reach is below [n], in place of [2{^31}], so that tests
    reach the 64-bit form with small arrays; [0] takes it always. The reaches
    are those of a row of [k] and of [v] over its elements and, where the keys
    are dense, of a block of at most 64 keys over its keys: the count less one
    times the step's magnitude. Both forms give the same bits. It applies to
    calls planned after it returns.

    Raises [Invalid_argument] if [n] is not in \[[0]; [2{^31}]\]. *)

val kept_calls : Rig.t -> int
(** [kept_calls d] is the number of submissions kept for later calls on [d], [0]
    before [d]'s first call. *)

val made_calls : Rig.t -> int
(** [made_calls d] is the number of submissions made for calls on [d], kept or
    not, [0] before [d]'s first call. A part submitted right after itself
    ({!Plan.finish}) takes the one made for it. *)

val kept_keys_on : Rig.t -> int
(** [kept_keys_on d] is the number of specialised kernels' keys whose functions
    [d] keeps for later calls, at most 256 or {!bound_keys}'s bound. Each holds
    a copy of its family's metallib, 0.28 MB to 0.52 MB, beside its pipeline: up
    to about 130 MB of host memory at 256 keys, their pipelines aside. *)

val kept_call_keys_on : Rig.t -> int
(** [kept_call_keys_on d] is the number of keys that the submissions kept for
    later calls on [d] launch, each counted once for each submission, at most
    256 or {!bound_keys}'s bound. *)

val bound_keys : int -> unit
(** [bound_keys n] makes a device keep the functions of the [n] keys made last,
    and submissions that launch at most [n] keys together, in place of 256, so
    that tests drop keys with few calls; [bound_keys 256] restores it. It
    applies to keys and submissions kept after it returns.

    Raises [Invalid_argument] if [n] is not in \[1; 256\]. *)

val forget_keys : Rig.t -> unit
(** [forget_keys d] drops the functions of the keys that [d] keeps, the
    submissions it keeps that launch one and the keys it refused ({!refuse}), so
    that a test starts from none.

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val start_key : Rig.t -> Kernels.t -> int array -> unit
(** [start_key d k cs] starts making on [d] the pipeline of [k]'s key [cs],
    where [d] keeps none, as a call that misses the key does, and returns
    without waiting. Until a grant of the key ({!gpu}) has waited for that
    pipeline, every grant of it on [d] waits for the same one, so that tests
    hold the grants of two domains while it is made.

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val started_keys : Rig.t -> int
(** [started_keys d] is the number of keys' pipelines started on [d], by calls
    and {!start_key}, [0] before [d]'s first call. *)

val prepare : Rig.t -> Fft.call list -> unit
(** [prepare d calls] makes on [d] the pipelines of every key [calls] launch
    that [d] does not keep, together, so that a test's first calls wait for
    none; [d] keeps them as a call's. Of more than 256 keys, it keeps the last
    made.

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val bound_constants : int -> unit
(** [bound_constants n] makes a device keep at most [n] bytes of constants, in
    place of 64 MiB, so that tests reach a call's own constants with small ones.
    It applies to calls submitted after it returns.

    Raises [Invalid_argument] if [n] is negative or above 64 MiB. *)

val resolved : Rig.t -> Kernels.t -> bool
(** [resolved d k] is [true] iff a call on [d] waited for [k]'s pipeline: for a
    specialised kernel ({!Plan.specialised}), the pipeline of one of its keys
    that [d] keeps ({!kept_keys_on}).

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val gpu : Rig.t -> Plan.gpu
(** [gpu d] is the GPU nx.metal plans [d]'s calls for: {!Plan.fewest_cores}
    cores, and the threads by which its plans rank a kernel's pipeline,
    specialised by its constants ({!Plan.specialised}), and count the groups of
    it a core holds at once. A key ranks at {!Plan.most_threads}, or [0] once
    refused on [d], without its pipeline. Its {!Plan.granted} makes a key's
    pipeline that [d] does not keep, or waits for the one a call on [d] started,
    and keeps the key once, or refuses it on [d] ({!refuse}) where Metal grants
    its groups fewer threads than {!Kernels.threads}.

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val refuse : Rig.t -> Kernels.t -> int array -> unit
(** [refuse d k cs] records [k]'s key [cs] refused on [d], as a grant below
    {!Kernels.threads}[ k] does, so that tests reach the path a plan ranks next
    without a compiler that refuses a key. It lasts until {!forget_keys}.

    Raises [Invalid_argument] if nx.metal does not compute on [d]. *)

val kept_constants : Rig.t -> int
(** [kept_constants d] is the number of constants kept for later calls on [d],
    [0] before [d]'s first call. *)

val bound_plans : int -> unit
(** [bound_plans n] makes a device keep at most [n] bytes of maps' plans, in
    place of 2 MiB, so that tests compare calls that plan with calls that find
    their plan; [0] keeps none. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [n] is negative or above 2 MiB. *)

val bound_pieces : int -> unit
(** [bound_pieces n] makes a call's casts take a buffer of at most [n] bytes, in
    place of 64 MiB, so that tests cut small calls into pieces. It applies to
    calls planned after it returns.

    Raises [Invalid_argument] if [n] is not positive or above 64 MiB. *)

val bound_outputs : int -> unit
(** [bound_outputs n] makes a contraction compute at most [n] outputs a piece,
    in place of [2{^31} - 1], so that tests cut small calls into pieces. It
    applies to calls planned after it returns.

    Raises [Invalid_argument] if [n] is not positive or above [2{^31} - 1]. *)

val kept_plans : Rig.t -> int
(** [kept_plans d] is the number of maps' plans kept for later calls on [d], of
    the current bounds or earlier ones, [0] before [d]'s first map. *)

val call :
  Rig.t ->
  written:Nx_array.any iarray ->
  read:Nx_array.any iarray ->
  Plan.t ->
  Nx_array.answer
(** [call d ~written ~read c] is the answer of a kernel on [d] that planned [c],
    claiming [written] and [read] through {!Nx_array.door}. *)

val product :
  ?init_first:bool ->
  ?neg:bool ->
  ?conj_a:bool ->
  ?conj_b:bool ->
  ?tri:[ `Lower | `Upper ] ->
  ?ranges:int ->
  ?workspace:bool ->
  acc:Nx_array.Dtype.any ->
  init:bool ->
  y:Nx_array.any ->
  Nx_array.any ->
  Nx_array.any ->
  Nx_array.answer
(** [product ~acc ~init ~y a m] is the matrix routines' product
    {!Contract.product} [y <- [y +] op(a) op(m)] of [a] [batch; rows; k] and [m]
    [batch; k; cols] into [y] [batch; rows; cols], as one call, with its
    options. With [workspace], each matrix is copied by {!Contract.copy} into a
    piece of the workspace laid out as it is in its buffer, the product computed
    there and [y] copied back. [y] shares no byte with [a] or [m]. It is
    [Declined] where a step finds no launches ({!Contract.Decline}). *)

module Kernels = Kernels
(** The metallib's kernels and their words. For tests. *)

module Plan = Plan
(** Calls of the kernels, as a family plans them. For tests. *)

module Operands = Operands
(** What a plan reads of a call's arrays. For tests. *)

module Moves = Moves
(** The plans of maps that move bits. For tests. *)

module Loop = Loop
(** The plans of maps, reductions and scans of programs. For tests. *)

module Contract = Contract
(** The plans of contractions. For tests. *)

module Pieces = Pieces
(** The pieces of a contraction whose casts pass a buffer. For tests. *)

module Factor = Factor
(** The plans of the matrix routines. For tests. *)

module Fft_tables = Fft_tables
(** The Fourier transforms' tables. For tests. *)

module Fft = Fft
(** The Fourier transforms' plans. For tests. *)

module Sort = Sort
(** The plans of sorts and numberings. For tests. *)

module Index = Index
(** The plans of gathers, scatters, assemblies and folds. For tests. *)

module Spectral = Spectral
(** The spectral routines' plans. For tests. *)

(**/**)
