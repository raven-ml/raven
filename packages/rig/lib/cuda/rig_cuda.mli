(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** NVIDIA GPUs, driven through the CUDA library.

    A device of this library is one GPU, opened on its primary context with
    two CUDA streams of its own, its queues ["COMPUTE:0"] and ["COPY:0"].
    ["COMPUTE:0"] runs launches, copies and fills, and ["COPY:0"] runs copies
    and fills. The device's timeline word is the word its opener's [make] is
    given, in rig's array of words, and the streams write it themselves. The
    first device that opens registers that array for every context
    ([cuMemHostRegister], portable and mapped) in its GPU's primary context,
    which the process keeps, so the registration lasts for the process. A
    GPU has one device at a time.

    A kernel reaches the GPU in a cubin, a fatbin or PTX text. {!Rig.Image.load}
    loads it as a CUDA module and places every function's code on the GPU. Each
    {!Rig.submit} enqueues its parts on the streams and returns without waiting
    for them, a launch with [cuLaunchKernel] or, in a run of launches, through a
    CUDA graph ({!section-replay}), and a copy with [cuMemcpyAsync]. CUDA events
    order a value's work after the previous value's work, on both streams. Each
    submit of parts or waits enqueues on ["COPY:0"] a write of its value into
    the word ([cuStreamWriteValue64]), which runs once the value's work and the
    work before it have completed, whatever work follows it; a commit, or a
    submit 64 values past the last write, writes a value with no work
    ({!section-work}). Work that waits for another device's point waits on the
    GPU, as a stream wait on that device's word, where the facts allow it
    ({!section-facts}).

    Given a device [g] that [Rig.open_ (Rig_cuda.gpu 0)] opened, a buffer [x]
    on it that holds [n] floats, where [n] is a multiple of 256, and a cubin
    [bin] compiled from
    {v
    extern "C" __global__ void twice(float *x) {
      x[blockIdx.x * blockDim.x + threadIdx.x] *= 2;
    }
    v}
    this doubles [x] in place:
    {[
    let image = Rig.Image.load g bin |> Result.get_ok in
    let twice = Rig.Image.resolve image "twice" |> Option.get in
    let twice =
      Rig.Submission.(launch ~refs:[| write 0 ~at:0 |] twice ~params:8)
    in
    let s = Rig.Submission.make g [| twice |] in
    let args =
      Rig.Submission.
        { groups = (n / 256, 1, 1); threads = (256, 1, 1); shared = 0;
          params = Bytes.empty }
    in
    Rig.Point.wait (Rig.submit s ~buffers:[| x |] ~args:[| args |])
    ]}
    The kernel's parameters are its one pointer. They are given no bytes, so
    they read the offset [0], and the ref puts the address of [x]'s first
    byte in those 8 bytes.

    A device lives until {!Rig.close} or a loss, and a fault of its work ends
    the GPU's use for the rest of the process ({!section-failure}). Other CUDA
    libraries in the process share the primary context. Every call that needs
    a current context makes the device's current on the calling thread, and
    restores the thread's previous context before it returns. Any domain may
    call any function of this module, at the same time as other domains. A
    function that waits for CUDA lets other domains run while it waits.

    {!count} and an opener's [make], called from a callback inside a lock
    ([Rig]'s domains section), raise [Invalid_argument], having changed
    nothing. rig calls
    the functions of {!section-driver}, but [locate] and [peer], holding no lock
    ({!Rig_edge.section-drivers}); one called from such a
    callback raises
    [Invalid_argument], having changed nothing, where it would take a lock
    that the interrupted call holds.

    {!Rig_edge} states how rig drives a device through its driver, and
    {!Rig_edge.section-calls} how it hands the driver work. *)

(** {1:opening Opening}

    A device needs:
    {ul
    {- the CUDA library of CUDA 12.4 or later (driver 550);}
    {- a GPU with 64-bit stream memory operations, with which its streams
       write and wait on timeline words;}
    {- unified addressing, under which the GPU's memory and the host's share
       one address space.}}

    The CUDA library ([libcuda]) is loaded at the first call of {!count},
    {!buses} or an opener's [make], by its standard name from the platform's
    library search path: [libcuda.so.1] (or [libcuda.so]) on Linux,
    [nvcuda.dll] on Windows, [libcuda.dylib] on macOS. A library of that name
    earlier on the path is loaded in its place, for the whole process. A load
    that fails is tried again at the next call. Building and linking this
    library needs no CUDA installation. *)

type t
(** The type for open devices: a GPU's primary context, two streams and a
    timeline word. *)

val count : unit -> (int, string) result
(** [count ()] is the number of GPUs CUDA sees, or [Error why] if the CUDA
    library cannot be loaded or initialised or CUDA cannot list its GPUs. A
    machine with none is [Ok 0]. [CUDA_VISIBLE_DEVICES] decides which GPUs
    CUDA sees. The list is read at the first call whose load and listing both
    succeed, and kept for the process. *)

val buses : unit -> (string list, string) result
(** [buses ()] is the PCI bus addresses of the GPUs CUDA sees, in {!gpu}'s
    order, as Linux writes them under [/sys/bus/pci], such as
    ["0000:01:00.0"], or {!count}'s [Error]. *)

val gpu : int -> t Rig_edge.opener
(** [gpu i] is the opener of GPU [i], the [i]th by PCI address among the GPUs
    CUDA sees, whatever [CUDA_DEVICE_ORDER] says. When CUDA sees every GPU,
    it is the GPU [nvidia-smi] numbers [i]. The opener is named ["CUDA"] for
    [0] and ["CUDA:i"] otherwise. Its [make] opens a device on the GPU's
    primary context, with streams of its own.

    [make] sets the context's [CU_LIMIT_MAX_L2_FETCH_GRANULARITY] to 128
    bytes where it reads 64, the value CUDA reports before any set. On an
    RTX 5000 Ada, until a set, the L2 fetches from memory only the 32-byte
    sectors a miss names. At 128, a kernel that reads a few bytes of each of
    many rows in each iteration of a loop misses a quarter as often, and a
    random scalar read from memory moves four times the bytes it moved
    before. The limit holds for every kernel in the context, other
    libraries' included, after the device closes too. A limit set before
    the open stays unless it is 64, which cannot be told from CUDA's report.
    Each open sets it again, so a program that wants another value sets it
    after every open, with CUDA's [cuCtxSetLimit].

    [make] is [Error] with the reason:
    {ul
    {- while a device of GPU [i] is open, or a stopped device's work on GPU
       [i] still runs;}
    {- if the CUDA library cannot be loaded or initialised, or lacks a
       function of CUDA 12.4;}
    {- if CUDA sees no GPU [i] ({!count}), or the GPU lacks what
       {!section-opening} requires;}
    {- with CUDA's error, such as the error of a fault earlier in the
       process.}}

    Raises [Invalid_argument] if [i < 0]. *)

(** {1:driver The driver}

    rig calls these functions. On CUDA, {!alloc}, {!free}, {!locate},
    {!map_host}, {!peer}, {!map_peer} and {!val-dma} behave as in
    {!section-memory}; {!val-image}, {!entry} and {!unload} as in
    {!section-code}; {!sleep} and {!stop} as in {!section-failure}; and the C
    functions as in {!section-work}. rig never calls {!grow}, since
    [rig_cuda_room] never answers [RIG_GROW]. *)

include Rig_edge.Driver with type t := t

val capability : t -> Rig_cuda_abi.t
(** [capability g] is [g]'s record for compiled code, which [g]'s facts
    declare ({!Rig_cuda_abi.declare}): the functions of the CUDA library [g]
    was opened with. *)

(** {1:facts Facts}

    {t
      | Fact             | Value                                            |
      |------------------|--------------------------------------------------|
      | [arch]           | ["sm_XY"], the GPU's compute capability          |
      | [budget]         | [cuMemGetInfo]'s total at open                   |
      | [queues]         | ["COMPUTE:0"] and ["COPY:0"]                     |
      | [copy_engine]    | [Some 1], ["COPY:0"]                             |
      | [completion]     | [Store]                                          |
      | [waits]          | [true]                                           |
      | [may_block]      | [true]                                           |
      | [hang_ms]        | [None]                                           |
      | [maps_host]      | [CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED]    |
      | [host_addresses] | [false]                                          |
      | [alignment]      | [256], as CUDA aligns every allocation           |
      | [granules]       | [[(0, 256); (1048577, 2097152)]], measured below |
      | [cache_bytes]    | [CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE], [None] if 0 |
      | [compute_units]  | [CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT], SMs  |
      | [capability]     | {!Rig_cuda_abi.t} ({!val-capability})            |
      | [word]           | The word [make] was given, registered            |
      | [bus]            | [cuDeviceGetPCIBusId], in lowercase              |
      | [capacity]       | [cuMemGetInfo]'s free and total                  |
    }

    [capacity] ({!Rig.val-capacity}) is [cuMemGetInfo] in the device's context,
    the [budget]'s source (CUDA Driver API, Memory Management): its total is
    the memory available to the context, and its free "the amount of memory
    on the device that is free according to the OS": the total less every
    process's allocations. CUDA states that it "is not guaranteed to be able
    to allocate all of" it, and states no granularity for an allocation.
    Measured on an RTX 5000 Ada, the free falls in whole blocks of 32 MiB,
    which the GPU's pool ({!section-memory}) takes as its allocations need
    them and gives back once none of them is in use. Allocations share the
    blocks, each taking its bytes in multiples of 512 at the pool's next
    free address, and one spans blocks where it needs to: 1 byte, 4 KiB and
    1 MiB and 4 KiB each take 32 MiB alone, three of 8 MiB and one byte take
    32 MiB together and a fourth takes 32 MiB more, and 32 MiB and one byte
    takes 64 MiB, one more of it 32 MiB more. The device's [granules]
    ({!Rig.granules}) state an allocation's bytes in multiples of 512, the
    least it takes of a block it shares. The total there is
    33,881,587,712 bytes, as [cuDeviceTotalMem] also states.

    [arch] is ["sm_89"] for compute capability 8.9. ["COMPUTE:0"] runs
    [Fill], [Copy] and [Launch], and ["COPY:0"] runs [Fill] and [Copy]. The
    streams write the word, and the host does not address [Device] memory.
    The word holds an unsigned 64-bit integer in the host's byte order, and
    the device's values start after the value it holds when [make] returns.
    [alignment] is 256 since the CUDA C++ Programming Guide (Device Memory
    Accesses) states that every address an allocation routine of the driver
    or runtime API returns "is always aligned to at least 256 bytes".
    On a GPU that registers no host memory, or when the word [make] was
    given lies outside rig's array, the word is eight bytes of the device's
    own page-locked memory, which starts at that value. That word,
    one 8-byte [cuMemHostAlloc] allocation, goes back when rig frees it
    ({!Rig_edge.type-facts}). Its free, as every free of host memory, may
    wait for the GPU's work.

    The streams wait on any aligned 64-bit word the device's work addresses,
    whoever writes it. A submission's waits go to its stream in batches, as
    many as it carries. On a GPU that drives a display, the display's
    watchdog ends a kernel that runs too long
    ([CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT]). Nothing else bounds the
    GPU's work in time ({!section-failure}). *)

(** {1:work Work}

    The device's [struct rig_driver] holds [rig_cuda_room], [rig_cuda_submit],
    [rig_cuda_commit], [rig_cuda_settle] and [rig_cuda_trim], which [rig_cuda.h]
    declares. [rig_cuda_trim] destroys the device's graphs ({!section-replay}).
    A part on queue [0] runs on ["COMPUTE:0"], one on queue [1] on ["COPY:0"].

    A [rig_cuda_submit] of parts or waits commits its value and returns
    [RIG_COMMITTED]: it enqueues on ["COPY:0"] a write of the value into the
    word ([cuStreamWriteValue64]), behind the value's work where the value ends
    on ["COPY:0"], and otherwise after a wait for a CUDA event behind its work
    on ["COMPUTE:0"], so the write delays no later launch. A submit of neither
    enqueues nothing and returns [RIG_OK], and [rig_cuda_commit] enqueues its
    write, but for a value 64 values past the last write, whose submit enqueues
    it and returns [RIG_COMMITTED], so the device commits each value at most 64
    values late. A submit of parts or waits first writes the value before its
    own, where no write has, so a value of no work is written before later work.
    The writes run in the order of their values, so the word never moves
    backwards, and each waits for its value's work and no later value's, so the
    word shows each value once its work and the work before it have completed.
    The write follows a system-wide memory fence
    ([CU_STREAM_WRITE_VALUE_DEFAULT]), so the work's writes are visible once the
    word shows the value.

    A write on ["COPY:0"] runs where the stream's copies run. A copy that the
    GPU's copy engine runs, and that follows no launch still running, thus shows
    its value once it has completed, while another process's kernels hold the
    compute engine. On the 620 driver, CUDA runs an upload of up to some 24 to
    32 KiB on the compute engine, so such a copy waits for those kernels, as may
    a fill.

    A fill [f] is called as [f stream arg v], with the device's context
    current on the calling thread ({!Rig_cuda_abi}). A copy part moves its
    rows between the handles of two regions of the device, at their
    offsets, in one 2D copy, or a copy per row where a pitch exceeds the
    GPU's [CU_DEVICE_ATTRIBUTE_MAX_PITCH] or CUDA refuses the pitches, and
    a copy part that fills sets its bytes with one memset. A part must not
    write a timeline word, the device's or another's. Only the devices'
    streams write their words, and a word that work wrote could move
    backwards or show work that has not completed.

    A wait holds the work back until the aligned 64-bit word at [at] holds
    at least [value], compared circularly, in the sense that [x] is at least
    [w] if [x - w], as a signed 64-bit integer, is not negative.

    [rig_cuda_room] never returns [RIG_LATER], since a stream takes any amount
    of work, nor [RIG_GROW]. [rig_cuda_submit] instead blocks while a stream is
    full, until the device's earlier work frees it. A timed submit that measures
    blocks for its round trips, tens of microseconds, and one timed 1,024 values
    after an unconverted value waits for that value. For a value rig times,
    [rig_cuda_submit] records a timing event on each stream a value's work
    enters, after the value's waits, and one after its work on the stream it
    ends on, into one of 1,024 stamps, whose events it makes at the stamp's
    first use. It waits for the value 1,024 values before it, whose events it
    reuses, if that value was timed. [rig_cuda_settle], or a later timed
    [rig_cuda_submit], converts the earliest start and the end to the host's
    clock, in value order, as {!Rig_edge.section-calls} requires of [settle]. A
    failed conversion loses the device.

    The device measures its clock against the host's when it opens, and again in
    a timed [rig_cuda_submit] that finds the last measure 8 s old. A measure
    records a reference event on a stream of the device's own between two
    readings of the host's clock, asking CUDA until the event has completed,
    eight times, and keeps the closest; while that is over 10 µs it tries again,
    up to sixteen times. An event's time is its elapsed time since the
    reference, a float of milliseconds, plus the host's time at the reference. A
    time is thus within half the closest round trip of the host's clock, 5 µs
    once a round trip within 10 µs is seen, plus the GPU timer's rate error
    since the measure, plus half a float step at its distance from the
    reference, half a microsecond within 8 s. A round trip waits for the
    device's turn while another program's work holds the GPU: over a millisecond
    on an sm_89 that one keeps busy.

    {2:launches Launches}

    A launch runs its function over the groups, threads and dynamic shared
    memory of its block, plain with [cuLaunchKernel] or as a node of a graph
    ({!section-replay}), and passes its parameters as one buffer
    ([CU_LAUNCH_PARAM_BUFFER_POINTER]). A launch's
    bytes past those its function reads ({!Rig.Image.params}) are not
    passed.

    [rig_cuda_room] refuses a launch if:
    {ul
    {- it is on queue [1];}
    {- its block has a size of [0] along an axis;}
    {- it has more groups or threads along an axis than the GPU allows
       ([CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X] to [_Z],
       [CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X] to [_Z]);}
    {- it has more threads per group, or more dynamic shared memory, than
       its function's limits.}} *)

(** {1:replay Replay}

    A submission's runs of consecutive launches play through CUDA graphs. A run
    ends before a part that is no launch or whose function runs plain, and
    before a launch that starts after a part of ["COPY:0"] that ["COMPUTE:0"]
    has not yet waited for, so that only that launch and those after it wait for
    ["COPY:0"]. That wait covers all the work ["COPY:0"] was given before the
    launch, so launches that each start after one copy there play as one run. A
    run of one launch runs plain, with [cuLaunchKernel]. A longer run's {e key}
    is the sequence of its launches' functions, and the device keeps a table of
    the keys its runs have played:
    - A key's first play enters it in the table, and its run launches plain.
    - Its second play makes its graph from the run's own launches, one kernel
      node a launch, each after the one before, and launches it
      ([cuGraphLaunch]), one call for the run's kernels.
    - Each later play compares each launch's grid, block, dynamic shared memory
      and parameter bytes with those its node holds, rewrites the nodes that
      differ ([cuGraphExecNodeSetParams]) and launches the graph. The comparison
      is exact, so the graph runs the run's own launches.

    A rewrite reaches the graph's launches after it and none queued before, so
    it never waits for the device's work, and a graph's launch blocks while
    ["COMPUTE:0"] is full, as [cuLaunchKernel] does. On the GPU a node that
    follows a rewritten node starts as slowly as a graph's first node, for the
    graph's life, whatever the rewrite changed. That is why a graph is made from
    launches that ran, and why a key names the functions: a run whose functions
    recur rewrites only the launches whose groups, threads, shared memory or
    parameters changed, such as the addresses of buffers made anew.

    A make runs inside the submit, once a key, under the device's turn: every
    other submitter of the device waits for it, and {!unload} does too. Measured
    on an RTX 5000 Ada under the 620 driver, a make costs the submitting thread
    about 4.4 µs a node, and a graph holds about 8.3 KiB of GPU memory a node
    and 85 KiB besides, and of the host's 8 KiB a node of 20 parameter bytes to
    24 KiB a node of 4 KiB. Neither the device's budget nor the host's counts
    this memory, but [capacity]'s free falls by its GPU part. The table holds
    one key for each sequence of functions the device's runs played, and a graph
    for each played twice. A key names only functions of images the device has
    loaded, so the table grows with the distinct sequences of loaded code a
    program runs, until an {!unload} or a trim.

    {!unload} destroys the graphs that hold a function of its image and forgets
    the keys that name one. A trim, [rig_cuda_trim], which rig runs at a
    {!Rig.free_cache} of the device and from the second round of a reclamation
    for its budget ({!Rig.section-reclaim}), and {!stop} destroy every graph and
    forget every key, so that a key's next play is its first again. CUDA frees a
    graph whose launches are queued once they complete ([cuGraphExecDestroy]),
    so they run as they were submitted, and neither waits for them.
    [rig_cuda_trim] ignores CUDA's errors, as {!stop} does, and destroys nothing
    where it cannot make the device's context current: the graphs then stay
    until the next trim or the stop. The host memory of a destroyed graph
    returns to CUDA, and the process's resident memory need not fall. On the 620
    driver its GPU memory serves the process's later allocations, and one that
    needs the memory of a graph whose launches are queued waited in [cuMemAlloc]
    for them to complete, a wait that no loss ends; an allocation from the pool
    ({!section-memory}) is unmeasured there and may wait alike. A reclamation
    that trims the device waits for the device's work before it tries again
    ({!Rig.section-reclaim}); an allocation on another thread meanwhile, or
    after a {!Rig.free_cache}, may still wait. [capacity]'s free
    does not rise, even after [cuDeviceGraphMemTrim] (CUDA's reference states
    what it keeps only for memory that graph memory nodes reserve).

    A make that CUDA refuses for lack of memory, of the GPU's or the host's,
    leaves every key not yet made playing plain until the next trim. One refused
    for another reason while the context stands leaves its key playing plain
    until then, unless CUDA refused to add a node: that node's function then
    runs plain from then on, as one does whose node CUDA refuses to rewrite
    ([CUDA_ERROR_INVALID_VALUE] or [CUDA_ERROR_NOT_SUPPORTED]), and the device
    forgets the keys that name it. Either way the run launches plain, and the
    refusal loses nothing, though a plain launch that CUDA refuses too fails the
    submit as any launch does. A function that needs clusters, whose launch must
    set a cluster size ([CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET]) or which
    has one of its own ([CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH]), runs plain
    from its {!entry}, since CUDA checks clusters only at a launch. Any other
    error of a make, a rewrite or a graph's launch fails the submit
    ({!section-failure}). *)

(** {1:memory Memory}

    A region is an allocation of the device, host memory it maps, or another
    device's memory it maps. {!alloc} returns:
    {ul
    {- for [Device], GPU memory, which the host does not address, from the
       GPU's pool;}
    {- for [Pinned], page-locked host memory that the host and every CUDA
       device address ([cuMemHostAlloc], portable and mapped). It is not
       write-combined, so the host reads it through its caches;}
    {- for [Mapped], [None], since CUDA maps no GPU memory for the host:
       its facts declare no [mapped], and {!flush} does nothing.}}
    An allocation is [None] if CUDA refuses it, such as for lack of memory.
    {!alloc} and {!map_host} raise [Invalid_argument] for fewer than one
    byte.

    A region's {!locate} [address] is the address of its first byte in the
    process's unified address space, which every CUDA device's work uses. Its
    [handle] is the address by which CUDA names its allocation: the device
    address for GPU memory, the host address for host memory. Its [host] is
    that host address for host memory, and [None] for GPU memory.

    {!free} frees an allocation, and ends a region that {!map_peer} or
    {!map_host} gave.

    A GPU's pool is its default stream-ordered memory pool
    ([cuDeviceGetDefaultMemPool]). An allocation ([cuMemAllocAsync]) and a
    free ([cuMemFreeAsync]) run on the calling thread's default stream
    ([CU_STREAM_PER_THREAD]), which no work of rig's streams waits for or
    delays, each followed by a synchronize of that stream: an allocation is
    then ready for every stream, and a free returns the memory to CUDA at
    once, the pool's release threshold being CUDA's default of 0. A free so
    waits for no work of the GPU, where [cuMemFree] may wait for all of the
    context's: rig frees memory only once no work uses it. Other code in the
    process shares the pool: a release threshold it raises keeps freed
    memory in the pool, and work it queues on the legacy default stream
    delays rig's allocations and frees. An open that enables a GPU's access
    to another's memory ({!peer}) enables it to that GPU's pool too
    ([cuMemPoolSetAccess]). A GPU without pools
    ([CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED] 0: drivers before CUDA
    11.2, and some vGPU and WSL setups) does not open.

    {!peer}[ g g'] is [true] if [g] and [g'] are devices of one GPU, and
    otherwise iff CUDA gave [g]'s GPU access to the GPU memory of [g']'s
    when the later of the two GPUs first opened. That open enables the
    access both ways where CUDA gives it, for the rest of the process.
    {!map_peer} maps host memory always, and GPU memory where {!peer} is
    [true], and is [Never] otherwise. Freeing a {!map_peer} region ends only
    that region. Peer access between two GPUs is untested.

    {!map_host}[ g a n] page-locks the [n] bytes at [a] for every CUDA device
    and maps them, at the address CUDA gives for the memory
    ([cuMemHostGetDevicePointer]). Page-locking belongs to the process, and
    the region's pages stay locked until every region {!map_host} gave over
    them, on any device, is freed. The last free unlocks them. One made
    while a {!map_host} or an open of a CUDA device runs, on another thread
    or in the call its callback interrupted, may instead leave them locked
    until no such call runs. The result depends on what is already locked:
    {ul
    {- A range inside one that {!map_host} locked is mapped and counts
       against it.}
    {- A range inside one allocation that CUDA locked for another owner,
       such as an allocation of {!alloc} or of another library, is mapped as
       it is, uncounted. That memory must stay locked until the region is
       freed.}
    {- Any other range is locked. Where CUDA refuses, it is [No_room] if
       CUDA had no memory to lock or map the range, and [Never] otherwise,
       as for read-only memory, a shared mapping of a file and a range that
       overlaps locked memory without lying inside one of its ranges.}}
    It is also [Never] where [g] does not map host memory ([maps_host]).

    On Linux, CUDA locks host pages for writing, which Linux refuses for a
    shared mapping of a file. A CUDA device therefore cannot borrow a region
    that an io device holds for writing through a shared mapping of a file
    ({!Rig_edge.Io.pages}), and copies to and from that region go through
    staging memory.

    {!val-dma}[ g r ~fn] exports the whole allocation [r] lies in as a
    dma-buf ([cuMemGetHandleForAddressRange], with no flags), at [r]'s
    distance from the allocation's start. CUDA exports [Device] memory only
    where its kernel driver can, as [CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED]
    states: on Linux, with NVIDIA's open kernel modules. It exports
    [Pinned] memory only where [CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED]
    holds, an attribute from CUDA 13 on. The kernel maps the memory for
    [fn] where [fn] registers the dma-buf, and refuses there a topology it
    does not support. With no flags it maps a coherent GPU's memory as the
    host's pages, over the GPU's link to the host, so a NIC behind the
    GPU's own PCIe switch reaches it through the host's memory system, at
    that link's bandwidth, where a BAR1 mapping would cross only the
    switch. [fn] reads what the device's work wrote once that work's value
    is reached, since the word's write ([cuStreamWriteValue64_v2]) fences
    the stream's writes for every reader first. It is [Error], naming the
    cause: for an [fn] that is no bus address or no function under
    [/sys/bus/pci/devices]; where CUDA exports no dma-buf, naming the
    attribute that decides it; and for an allocation whose start or size is
    off the host's page, as CUDA's export requires and its allocations,
    aligned to 256 bytes, need not be. *)

(** {1:code Code}

    CUDA may wait for all of the GPU's work before {!free} frees an
    allocation, before {!val-image} loads a module, and before a module is
    unloaded. CUDA waits as the
    scheduling in the primary context's flags says
    ([cuDevicePrimaryCtxSetFlags]), and an open leaves those flags as it
    finds them. Under CUDA's default, [CU_CTX_SCHED_AUTO], CUDA may
    busy-wait, and a call behind queued work then spends processor time until
    that work completes, however long the device's word stands still. rig's
    own waits sleep once the word has stood still for 200 ms
    ({!Rig.section-hangs}).

    {!val-image}[ g bin] is [Ok (Loaded m)] with [m] the CUDA module of [bin]:
    a cubin, a fatbin, or PTX text, which CUDA compiles for the GPU. It places
    every function's code before it returns, whatever [CUDA_MODULE_LOADING]
    asks, so neither {!entry} nor a launch loads code later. Each function may
    take as much dynamic shared memory as a block of the GPU can have, less its
    static shared memory. The result is [Error] with CUDA's error if CUDA
    refuses [bin], for instance a cubin for another GPU or PTX that the driver
    does not compile, or lacks the memory for its code.

    {!entry}[ m f] is the entry of kernel [f] of [m]. Its [code] is the kernel's
    [CUfunction], which compiled code passes to [cuLaunchKernel]. Its [launch]
    is C memory that holds the function and its limits: the most threads a group
    of it has ([CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK]), and the most dynamic
    shared memory a group of it takes. Both are valid until [m] is unloaded, and
    a second {!entry} for [f] returns the same. Its [params] end at the kernel's
    last parameter ([cuFuncGetParamInfo]), and its [threads] are the most
    threads above. A launch hands CUDA those [params] bytes of its parameters,
    since CUDA refuses a buffer of another size. {!entry} answers [Refused] for
    a kernel of more parameter bytes than CUDA launches on the GPU: 32,764 on
    compute capability 7.0 or later, and 4,096 below. CUDA holds local memory
    for every thread the GPU runs at once, of the most bytes a thread of any
    kernel launched so far keeps ([CU_LIMIT_STACK_SIZE]), and a launch of a
    kernel that keeps more grows it. {!entry} answers [No_memory n], having
    made nothing, for a kernel that keeps more than CUDA holds and whose
    local memory the GPU's free memory cannot hold when the entry is made
    ([cuMemGetInfo]), with [n] the bytes of that local memory: the bytes a
    thread keeps ([CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]) times the threads the
    GPU runs at once. A launch past the free memory would fail and end the
    device; memory taken after the entry is made, before its first launch,
    can still do so.

    {!unload} destroys the device's graphs that hold a function of the image and
    forgets the keys that name one ({!section-replay}), then unloads the module.
*)

(** {1:failure Failure and stopping}

    rig loses a device when CUDA reports a fault of its work, such as an
    illegal address or a kernel that a display's watchdog ended, at a later
    call. A fault leaves the process in an inconsistent state: every later
    CUDA call returns the fault's error, and to use CUDA again the process
    must be terminated and relaunched. So the GPU cannot be opened again,
    and every other CUDA device of the process is lost at its first call
    that CUDA answers with the fault's error ({!Rig.section-loss}).

    Before a fault, {!alloc}, {!map_host}, {!val-image} and {!entry} return
    CUDA's refusals as their result, [None], [Never] or [No_room], [Error] or
    [Absent], and {!unload} raises {!exception-Fault} if CUDA refuses to unload
    the module. After a fault, the calls of {!alloc}, {!map_host}, {!val-image},
    {!entry}, {!unload} and {!sleep} that call CUDA raise {!exception-Fault}
    with its error, and the others answer as before the fault, such as an
    {!entry} for a function already found or a {!sleep} once the word has moved.
    [rig_cuda_submit] and [rig_cuda_commit] then return [RIG_FAILED] once they
    call CUDA ({!section-work} says when). {!free} and {!stop} ignore CUDA's
    errors and raise nothing.

    A [rig_cuda_submit] that fails returns [RIG_FAILED] with what it was doing
    and the error of the first CUDA call that failed, including one a fill made,
    as in
    ["running a fill: CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was
     encountered"]. The parts enqueued before the failure may run, and the
    others never do.

    A failed device stays failed, since CUDA may keep the context's error for
    the process. Every later [rig_cuda_submit] enqueues none of its parts, and
    every later [rig_cuda_submit] returns the same failure. The word still
    reaches every value, so that work waiting on it on other devices runs on. A
    failed [rig_cuda_submit], and every later one, writes its value after its
    waits, every earlier value and the work it enqueued. It writes nothing once
    the context has failed, whose work no longer runs, or if CUDA refuses a call
    that orders the write.

    {!sleep} asks CUDA each millisecond whether [g]'s streams have met an
    error ([cuStreamQuery]), and raises {!exception-Fault} with CUDA's error
    once one has.

    {!stop} ignores [fault]. If [g]'s work has ended (every value's work has
    completed, its streams are idle, or a fault has ended the context's work),
    it writes the last value. Otherwise the word reaches it once the work ends,
    unless the work waits on a word of another device that never reaches its
    value, and it keeps an event behind the work on each stream. Either way it
    destroys [g]'s graphs, streams and other events, which CUDA frees once their
    work ends. The GPU can be opened again once that work ends, by completing or
    by a fault. CUDA signals no fault, so after one the GPU's next open raises
    the word to the last value, and until then the device does not count as
    stopped; that open's [make] answers the fault's error. The stop frees [g]'s
    C state but for what reading the word needs, the 64-byte edge, which stays
    for the process. Once the word shows the last value and the stop has
    returned, no work of [g] writes it: the write of the last value follows
    every command of both streams, and the stop and the next open raise the word
    only once both streams are idle or one has met an error, after which CUDA
    runs none of the context's queued work, as the 615 driver does (CUDA's
    reference states only that such an error is returned to every later call).
    Compiled code may still call the [symbol] function of {!val-capability}
    after {!stop}, and rig's {!free} and {!unload} may come after the GPU has
    opened again, since the device's modules lie in the GPU's primary context,
    which the process keeps. *)

(** {1:references References}
    - {{:https://docs.nvidia.com/cuda/cuda-driver-api/}CUDA Driver API}: Primary
      Context Management, Stream Management, Event Management, Stream Memory
      Operations ([cuStreamWaitValue64], [cuStreamWriteValue64],
      [cuStreamBatchMemOp], [CUstreamWaitValue_flags]), Memory Management
      ([cuMemHostAlloc], [cuMemHostRegister]), Unified Addressing, Peer Context
      Memory Access, Module Management, Graph Management ([cuGraphCreate],
      [cuGraphAddNode], [cuGraphInstantiateWithFlags],
      [cuGraphExecNodeSetParams], [cuGraphLaunch], [cuGraphExecDestroy],
      [cuGraphDestroy], [cuDeviceGraphMemTrim]), Execution Control
      ([CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET]), Error Handling
      ([CUDA_ERROR_ILLEGAL_ADDRESS]), Version Management ([cuDriverGetVersion]).
    - {{:https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#graph-memory-nodes}
       CUDA Programming Guide}: Graph Memory Nodes (Physical Memory Footprint),
      what CUDA keeps of the memory that graph memory nodes reserve, and what
      [cudaDeviceGraphMemTrim] gives back.
    - {{:https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters/}
       CUDA 12.1 Supports Large Kernel Parameters}: a kernel's parameters
      take up to 32,764 bytes on Volta and later under a CUDA 12.1 driver or
      newer, and 4,096 below Volta. *)

(**/**)

val replays : t -> int * int
(** [replays g] is [(played, plain)]: the runs [g]'s submits played through a
    graph and the launches they ran plain, since [g] opened; [(0, 0)] once [g]
    is stopped. *)

val made : t -> int
(** [made g] is the number of graphs [g]'s submits made since [g] opened; [0]
    once [g] is stopped. *)

val graph_bytes : t -> int
(** [graph_bytes g] is the GPU memory the graphs [g] holds take, counted at 85
    KiB a graph and 8,500 bytes a node; [0] once [g] is stopped. *)

val set_ceiling : t -> int -> unit
(** [set_ceiling g n] makes {!alloc} refuse [Device] memory of [k] bytes, as it
    does when CUDA has no memory, while [graph_bytes g + k > n]; [0] lifts the
    ceiling, which is where [g] opens. Nothing once [g] is stopped.

    Raises [Invalid_argument] if [n < 0]. *)

val backdate_measure : t -> unit
(** [backdate_measure g] dates [g]'s last measure of its clock 8 s earlier than
    it was taken, which makes it 8 s wrong. [g]'s next timed submit finds the
    measure 8 s old and measures again. Until then a time converted against it
    lies 8 s early, held at the end of the value converted before it. The
    program runs no other call of [g] meanwhile. Nothing once [g] is stopped. *)

val measure_round_trip : t -> int
(** [measure_round_trip g] is the closest round trip, in nanoseconds, of [g]'s
    last measure of its clock ({!section-work}): its times lie within half of it
    of the host's clock, plus the errors that section states. It is [0] once [g]
    is stopped. The program runs no other call of [g] meanwhile. *)
