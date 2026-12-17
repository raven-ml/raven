(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The Mac's GPU, driven through Apple's Metal framework.

    Each device of this library owns a Metal command queue on the Mac's GPU.
    A device has one rig queue, ["COMPUTE:0"], which runs launches and fills.
    Its memory is shared memory that the GPU and the host address alike, so
    the host copies it and the device has no copy engine.

    A kernel reaches the GPU in a metallib, the binary Apple's Metal compiler
    makes. {!Rig.Image.load} loads the metallib as a Metal library. The first
    {!Rig.Image.resolve} of one of its functions compiles the function for
    the GPU into a pipeline, which later launches reuse, unless
    {!Rig.Image.prepare} started the compile before; Metal compiles the
    functions prepared together at once. A Metal command
    buffer holds encoded work, and Metal runs it only once it is committed.
    The device keeps at most one {e open command buffer}, which collects the
    work of consecutive values until the device commits it. Each
    {!Rig.submit} encodes its launches into the open command buffer
    and returns without waiting for them. The device commits the open
    command buffer when a wait asks for one of its values, and on its own
    often enough to keep the GPU busy ({!section-work}). As each command
    buffer completes, Metal calls a handler of the device on one of Metal's
    threads. The handlers write into the device's timeline word the last
    value of each command buffer once it and every buffer committed before
    it have completed without failure.

    This program adds [x] to [y] on the GPU and prints [y[10] = 11]. It
    needs [add.metallib], compiled from
    {v
    struct args { device const float *x; device float *y; };
    kernel void add(constant args &a [[buffer(0)]],
                    uint i [[thread_position_in_grid]]) { a.y[i] += a.x[i]; }
    v}
    {[
    let n = 1024

    let () =
      let ok = function Ok v -> v | Error why -> failwith why in
      let d = ok (Rig.open_ (Rig_metal.gpu 0)) in
      let lib =
        In_channel.with_open_bin "add.metallib" In_channel.input_all
      in
      let image = ok (Rig.Image.load d lib) in
      let x = Rig.Buffer.create d (4 * n)
      and y = Rig.Buffer.create d (4 * n) in
      Rig.Buffer.write x Bigarray.float32 (fun a ->
          for i = 0 to n - 1 do a.{i} <- Float.of_int i done);
      Rig.Buffer.write y Bigarray.float32 (fun a -> Bigarray.Array1.fill a 1.);
      let add = Option.get (Rig.Image.resolve image "add") in
      let add =
        Rig.Submission.(
          launch ~refs:[| read 0 ~at:0; write 1 ~at:8 |] add ~params:16)
      in
      let s = Rig.Submission.make d [| add |] in
      let args =
        Rig.Submission.
          { groups = (n / 256, 1, 1); threads = (256, 1, 1); shared = 0;
            params = Bytes.empty }
      in
      ignore (Rig.submit s ~buffers:[| x; y |] ~args:[| args |] : Rig.Point.t);
      Rig.Buffer.read y Bigarray.float32 (fun a ->
          Printf.printf "y[10] = %g\n" a.{10});
      Rig.close d
    ]}
    The host addresses the device's memory, so it writes [x] and [y] in
    place, after any work on them ({!Rig.Buffer.write}). The program gives
    no parameter bytes, so the 8 at [0] and [8] read [0], the offset, and
    the kernel reads them as the GPU addresses of [x]'s and [y]'s first
    bytes, [a.x] and [a.y]. [n] is a multiple of 256, the threads of a
    group. {!Rig.Buffer.read} of [y] returns once the launch has completed,
    and raises {!Rig.Lost} if its command buffer failed.

    A device lives until {!Rig.close} or a loss ({!section-failure}). Any
    domain may call any function of this module, at the same time as other
    domains. {!sleep} and {!prepare} let other domains run while they wait
    for Metal.

    An [icb] ({!Rig_metal_abi}) and an opener's [make], called from a
    callback inside a lock ([Rig]'s domains section), raise
    [Invalid_argument], having changed nothing. rig calls the functions of
    {!section-driver}, but [locate] and [peer], holding no lock
    ({!Rig_edge.section-drivers}); one called from such a callback raises
    [Invalid_argument], having changed nothing, where it would take a lock
    that the interrupted call holds.

    Compiled code can encode Metal commands of its own, such as indirect
    command buffers, in a fill: a C function that the driver's [submit] calls
    with the open command buffer's encoder ({!Rig_metal_abi}).
    {!Rig_edge} states how rig drives a device through its driver, and
    {!Rig_edge.section-calls} how it hands the driver work. *)

(** {1:opening Opening}

    Each device holds a residency set. A device opens on macOS 15 or later, on a
    GPU of Apple6 or a later Apple GPU family, which have residency sets, or on
    a GPU of a Mac GPU family and no Apple family where Metal makes it one. The
    library builds on every system, and off macOS no device opens.

    An open refuses a GPU whose highest Apple family is below Apple6 before
    Metal is asked for a residency set, with the reason
    ["the GPU's Apple family is below Apple6, which residency sets need"]. It
    refuses a GPU where Metal makes no residency set with the reason
    ["Metal made no residency set"]. Apple's feature set tables list residency
    sets for no Mac family. Under Metal's API validation ([MTL_DEBUG_LAYER]),
    the open of a GPU of a Mac family without them may end the process instead
    of returning the refusal. *)

type t
(** The type for open devices. *)

val count : unit -> (int, string) result
(** [count ()] is the number of GPUs: [Ok 1] on a Mac whose GPU supports
    Metal, and [Ok 0] otherwise. A counted GPU opens only where
    {!section-opening} says. *)

val gpu : int -> t Rig_edge.opener
(** [gpu i] is the opener of GPU [i], named ["METAL"] for [0] and ["METAL:i"]
    otherwise. Its [make] opens a new device on each call, with a Metal
    command queue, a timeline and a {!val-capability} of its own, even while
    an earlier device of the GPU is open or its work still runs.

    [make] is [Error] with the reason if the Mac has no GPU [i] ({!count}), if
    the Mac lacks what {!section-opening} requires, or if Metal cannot make the
    device's command queue, fence or residency set.

    Raises [Invalid_argument] if [i < 0]. *)

(** {1:driver The driver}

    rig calls these functions. On Metal, {!alloc}, {!free}, {!locate},
    {!map_host}, {!peer}, {!map_peer} and {!val-dma} behave as in
    {!section-memory}; {!val-image}, {!prepare}, {!entry} and {!unload} as in
    {!section-code}; {!sleep} and {!stop} as in {!section-failure}; and the C
    functions as in {!section-work}. *)

include Rig_edge.Driver with type t := t

val capability : t -> Rig_metal_abi.t
(** [capability d] is [d]'s record for compiled code, which [d]'s facts
    declare ({!Rig_metal_abi.declare}). A program holds the [Rig.t] that
    {!Rig.open_} returned, never [d], and gets the record under
    {!Rig_metal_abi.key}. Its [align] is [4] on an Apple GPU
    family, the minimum constant buffer offset alignment of Apple's Metal
    feature set tables. The tables give none for Mac families, where [align]
    is [256], a multiple of every smaller power of two, which costs only
    padding. *)

(** {1:facts Facts}

    {t
      | Fact             | Value                                          |
      |------------------|------------------------------------------------|
      | [arch]           | ["AppleN"] or ["Mac2"]                         |
      | [budget]         | [recommendedMaxWorkingSetSize]                 |
      | [queues]         | ["COMPUTE:0"], which runs [Fill], [Launch]     |
      | [copy_engine]    | [None]                                         |
      | [completion]     | [Host]                                         |
      | [waits]          | no [stores] or [hosts]; [most] [0]             |
      | [may_block]      | [true]                                         |
      | [hang_ms]        | [None]                                         |
      | [maps_host]      | [true]                                         |
      | [host_addresses] | [true]                                         |
      | [alignment]      | [256] ({!section-memory})                      |
      | [cache_bytes]    | [None]: no API of Metal states it              |
      | [compute_units]  | The GPU's cores, from the IORegistry           |
      | [capability]     | {!Rig_metal_abi.t} ({!val-capability})         |
      | [word]           | The word [make] was given, which no work reads |
      | [bus]            | [None]                                         |
      | [capacity]       | [None]                                         |
    }

    [arch] is the highest Apple GPU family the GPU supports, such as
    ["Apple7"] for an M1, else its Mac family, ["Mac2"]. [budget] is the
    memory, in bytes, that Metal recommends the device keep allocated at most.
    [capacity] ({!Rig.val-capacity}) is [None]: Metal states no free memory.
    [currentAllocatedSize] counts the memory of the device's own resources,
    and [recommendedMaxWorkingSetSize] is a recommendation, not the memory's
    size.
    The word holds an unsigned 64-bit integer in the host's byte order, and
    the device's values start after the value it holds when [make] returns.
    Its location has a host address and no device address: only the
    completion handlers and {!stop} write it.

    [compute_units] is the GPU's cores, a threadgroup running whole on one
    ({!Rig.compute_units}). Metal states no count, but the GPU's entry in
    macOS's I/O Registry does: the open finds the entry whose ID is the device's
    [registryID] and reads that entry's [gpu-core-count]. Apple's GPU driver
    publishes that property and Apple does not document it. [compute_units] is
    [None] where the entry has no such property, where it is not an integer of
    at least [1], and where the I/O Registry gives no entry; the device opens
    either way.

    The device's queue waits only for the device's own work, so rig waits on
    the host for the points a submission waits for, before it hands the
    submission to the driver. [hang_ms] is [None] because Metal ends a command
    buffer it judges to run too long, with [MTLCommandBufferErrorTimeout]. *)

(** {1:work Work}

    The device's [struct rig_driver] holds [rig_metal_room],
    [rig_metal_submit], [rig_metal_commit] and [rig_metal_trim], which
    [rig_metal.h] declares, and no [settle]: the command buffers' completion
    handlers write a value's times before they raise the word.
    [rig_metal_trim] gives back the parameter arena ({!section-launches}).
    [rig_metal_submit] encodes the parts of a value, in order, into the open
    command buffer, and opens one if none is open. A command buffer has one
    compute encoder, which runs its commands one after the other
    ([MTLDispatchTypeSerial]), and each command buffer runs after the one
    committed before it.

    The device commits the open command buffer in four cases:
    {ul
    {- a commit ({!Rig_edge.section-calls}), for any value it is given;}
    {- a [rig_metal_submit] that finds fewer than three of the device's
       committed command buffers uncompleted, so that the GPU finds work
       queued behind the one it runs;}
    {- the completion of a command buffer while the open one holds work;}
    {- a [rig_metal_submit] after which the open command buffer's estimated
       GPU work reaches 2 ms, or which leaves 256 values in it, so the
       device commits each value at most 256 values late. The estimate is
       the buffer's parts, its launches and fills, times the GPU time per
       part, in whole nanoseconds, of the last command buffer with parts to
       complete: its [GPUEndTime] less its [GPUStartTime] over its parts.
       Before one completes, only the 256 applies. A fill that splits is a
       part of each command buffer it encodes into. The commit lets the GPU
       run the buffer while the host fills the next. The estimate decides
       only where a command buffer ends, between values: it never splits a
       value's work, and a command buffer ends after any value whose parts in
       it are estimated at 2 ms or more.}}
    A [rig_metal_submit] that commits returns [RIG_COMMITTED].

    Metal calls a handler of the device on one of Metal's threads once a command
    buffer has completed, successfully or not ([addCompletedHandler:]). The
    handlers store into the word in the order the command buffers were
    committed, with release ordering. Once a command buffer and every one
    committed before it have completed, the last value whose work it holds is
    stored. A command buffer that failed stores nothing, and from then on no
    handler stores into the word, even for a later command buffer that succeeds,
    until {!stop}. A value with no parts is reached once the work before it has
    completed. A command buffer's values are so one group of the word
    ({!Rig_edge}): a value is reached once the last value of its command buffer
    has completed, so a wait for it also waits for the values after it in its
    command buffer.

    A fill receives the open compute encoder, encodes into it, and may start
    new command buffers ({!Rig_metal_abi}).

    [rig_metal_room] returns [RIG_LATER] and [RIG_GROW] for launches'
    parameters alone ({!section-launches}). For command buffers,
    [rig_metal_submit] instead blocks, before it opens a command buffer,
    while the device has 1,024
    command buffers, as many as its Metal queue holds, counting the open one
    and the committed ones not yet completed. [rig_metal_commit] commits the
    open command buffer, which holds the work of every value not yet
    committed.

    {2:launches Launches}

    A launch dispatches its function once, in the open command buffer's
    encoder. It sets the function's pipeline; its parameters as kernel buffer
    [0], unless it has none, in the device's {e parameter arena}, a shared
    buffer bound at each launch with [setBuffer:offset:atIndex:]; its
    threadgroup memory, rounded up to a multiple of 16 bytes, as threadgroup
    memory [0] ([setThreadgroupMemoryLength:atIndex:]), unless it is [0]; and
    its grid ([dispatchThreadgroups:threadsPerThreadgroup:]). The function
    reads its parameters' bytes at [[[buffer(0)]]], in the [constant] or the
    [device] address space, and each ref's 8 bytes as the GPU address of the
    ref's buffer plus the offset. Its parameters start on 256 bytes, so any
    type of an alignment of at most 256 bytes may be declared there. The
    Metal compiler assumes that the object a pointer argument refers to is
    aligned as its type requires (Metal Shading Language Specification,
    §2.5), and Apple states no alignment for the copy
    [setBytes:length:atIndex:] makes, so a launch never binds its parameters
    with it.

    The Metal Feature Set Tables bound a buffer's contents by its length
    alone, so the device's [maxBufferLength] bounds a launch's parameters.
    The launches take the arena's bytes in turn, each at an offset that is a
    multiple of 256 bytes, the largest constant buffer offset alignment, from
    an arena whose first byte is on 256 bytes. The bytes of a command
    buffer's launches come back once its work completes. [rig_metal_room]
    returns [RIG_LATER] for parts whose parameters the arena holds only once
    earlier work completes, and [RIG_GROW] for parts whose parameters exceed
    the empty arena, as a device's first launch with parameters finds it.
    The growth ({!val-grow}) makes an arena of the least power of two of
    bytes, at least 1 MiB and at most [maxBufferLength], that holds twice
    them, and the next submission takes it; the command buffers that use the
    old one keep it until their work completes. An arena of 1 MiB holds the
    parameters of 4,096 launches of at most 256 bytes each whose command
    buffers have not completed. A submission past what the arena holds
    waits until enough of that work completes, and the GPU runs it
    meanwhile. A growth Metal has no memory for answers [Short], so a launch
    rig cannot find memory for raises [Rig.Out_of_memory]. Apple documents
    no alignment for a buffer's first byte ({!section-memory}), so a growth
    whose arena Metal places, by its GPU or host address, off a multiple of
    256 bytes raises [Fault] and makes nothing. The arena stays until a
    {!Rig.free_cache} of the device, a reclamation for its budget from the
    second round ({!Rig.section-reclaim}) or its stop, which give it back once
    the command buffers that use it complete; the next launch with parameters
    then grows an arena anew, as the first did. The arena counts in no
    budget, since a budget counts buffers, images' code and caches
    ({!Rig.section-reclaim}), as no driver's queues count in one.

    [rig_metal_room] refuses a launch if:
    {ul
    {- an axis of its grid or threadgroup has size [0];}
    {- its threadgroup holds more threads, along an axis or in all, than the
       least of the pipeline's [maxTotalThreadsPerThreadgroup] and the three
       axes of the device's [maxThreadsPerThreadgroup];}
    {- its threadgroup memory, rounded, exceeds the device's
       [maxThreadgroupMemoryLength] less the function's
       [staticThreadgroupMemoryLength].}}
    It also refuses parts whose parameters take more than [maxBufferLength]
    together.

    {2:times Times}

    For a value rig times, [rig_metal_submit] commits the open command
    buffer, runs the value's work in command buffers of its own and commits
    them immediately. The value's times are the first one's [GPUStartTime]
    and the last one's [GPUEndTime]. Timing therefore costs the device its
    batching. Both times are on the host's clock ({!Rig_clock}) already, so
    nothing is converted. *)

(** {1:memory Memory}

    {!alloc} makes the same shared memory ([MTLResourceStorageModeShared])
    for every {!Rig_edge.type-memory}. A region is resident for the work of
    every submission whose submit starts after {!alloc} or {!map_host} has
    returned. Apple documents no alignment for a buffer's first byte. Metal
    places a buffer below a page at a multiple of 256 bytes and a larger one
    at a page, so the device's [alignment] ({!Rig_edge.type-facts}) is 256.
    A buffer whose GPU or host address breaks it faults the device, so
    {!Rig.Buffer.create} raises {!Rig.Lost}, and so does every later use of
    the device and of its memory. {!alloc} and {!map_host} raise
    [Invalid_argument] for fewer than one byte.

    {!locate} returns a region's GPU address ([gpuAddress]), which kernels
    read and write, its host address, and its [MTLBuffer]. {!free} takes the
    region out of the device's residency set, unless the device stopped, and
    releases its [MTLBuffer].

    Metal wraps only memory that starts at a page, so {!map_host}[ d p n]
    wraps the pages that hold the [n] bytes at [p], without a copy, and the
    region's host address is [p] rounded down to a page. It is [Never] if
    Metal cannot wrap the memory; Metal gives no reason.

    {!peer} is [false] and {!map_peer} is [Never], since a Metal device maps
    only its own memory and the host's. {!val-dma} is [Error], since Metal
    gives no other device DMA to its buffers. *)

(** {1:code Code}

    {!val-image} loads a metallib, or a specialised metallib
    ({!section-specialised}), as a Metal library, and leaves compiling its
    functions to {!prepare}. The result is [Ok (Loaded i)], or [Error] with
    the reason if a specialised metallib's header breaks its format, if
    Metal cannot load the bytes as a library, or if one of its functions is
    not a compute kernel.

    {!prepare} starts Metal's asynchronous compile of a function into a
    pipeline ([MTLComputePipelineState]) that indirect command buffers may
    also run, unless one was started, then waits at most [still_ms]
    milliseconds for Metal's answer, with the thread's signals unblocked as
    in {!sleep}. Metal compiles in its own processes, several pipelines at
    once. It is [true] once Metal answered, with a pipeline or a refusal, and
    for a function that has an entry or is none of the image's. A start the
    host has no memory for raises [Out_of_memory] at a positive [still_ms],
    and is [true] at [0], having started nothing. A prepare or an entry
    waits while another domain's prepare starts a compile of the same image.
    Calls for one function from several domains concurrently make one
    pipeline.

    The start queues the compile on a serial queue of this library's, and calls
    Metal for none of it. The queue's thread asks Metal for the function and the
    function constants it declares, then for the compile. A function that
    declares constants is first specialised by Metal's asynchronous call, at the
    image's values, and its compile goes on the queue once Metal answers. A
    compile that waits on Metal's shader cache, as the next paragraph says when,
    keeps the queue's thread, and every compile started later waits behind it.
    The prepares wait for their answers as for slow compiles, at most [still_ms]
    each, with the thread's signals unblocked.

    Metal keeps the code it compiles in a {e shader cache} on disk. A process's
    first compile opens the cache, whether it finds its function there or not,
    and locks files of it until the process exits, and a program the process
    starts after that holds those locks too while it lives. A first compile in
    another process that meets those files waits until no process holds them. So
    that no compile waits on another process, the first {!count} or open
    ({!gpu}) in a process, before Metal has made a device in it, gives the
    process a cache directory that no other live process uses. The directory is
    the first of the numbered directories in [rig.metal], beside Metal's own
    directory for the process's application bundle, whose lock the process can
    take. The process holds the lock until it exits, and a program it starts
    after taking it holds the lock too while it lives, so that meanwhile a later
    process takes another directory. A process finds there what the processes
    that held the directory before it compiled. This library never removes the
    directories. The directory serves every Metal compile of the process, those
    of other libraries included. A child of [fork] made after that keeps its
    parent's directory, which the parent and every such child share, and a first
    compile of one may wait on another. Moving the cache uses a call that macOS
    exports without documenting it. Where macOS lacks or ignores that call,
    where the process has no user cache directory or cannot make or lock the
    files of its own, or where Metal has made a device or answered its directory
    in the process first, the process keeps Metal's own cache, one per
    application bundle and one that every process without a bundle shares, and
    its first compile may wait until the processes that hold files of that cache
    exit.

    {!entry} takes the pipeline of the compile a prepare found answered, and
    waits for nothing. Every later call returns the same entry, which is
    valid until {!unload}. The entry's [code] is the pipeline's address, and
    its [launch] the address of what a launch reads, the pipeline and its
    limits. Its [threads] are the least of the pipeline's
    [maxTotalThreadsPerThreadgroup] and the device's axes. Its [params] are
    the size, trailing padding included, of the struct the function reads
    as kernel buffer 0, [Some 0] for a function with no buffer 0, and [None]
    where buffer 0 points to another type, such as words, whose length the
    function does not state. {!entry} raises [Invalid_argument] with Metal's
    reason if Metal made no pipeline of the function, such as for a function
    that needs more threadgroup memory than the GPU family has, and with the
    reason of a refusal of the image's values ({!section-specialised}).
    The refusal is kept: every later entry raises it, until the metallib is
    loaded again. An entry of a function that no prepare found answered raises
    [Invalid_argument].

    {!unload} releases the library, the pipelines {!prepare} started and the
    launches {!entry} made of them. It waits for no compile: a pipeline Metal
    has not answered is released once made. An indirect command buffer that
    records one of these pipelines keeps it until its own release
    ({!Rig_metal_abi.type-icb}).

    {2:specialised Specialised metallibs}

    A specialised metallib is the bytes ["RMSC"], a count [n], [n] values,
    then a metallib. The count is an unsigned 32-bit integer and each value
    a 32-bit word, all in little-endian order. Value [k] is the value of
    function constant [k] of each function of the image that declares it,
    at the type that function declares, so two functions may read one value
    at two types. The types are [bool], [char], [uchar], [short], [ushort],
    [int] and [uint]. [char], [short] and [int] read the word as a
    two's-complement integer, so [0xffffff80] is [-128] for a [char] and an
    [int] takes every word; [bool] and the unsigned types read it as an
    unsigned integer. A function ignores the values of constants it does
    not declare, so a function that declares none runs as from the metallib
    alone. A metallib without the header has no values.

    {!val-image} is [Error] if the bytes end inside the count, if the
    values pass the bytes, or if no byte follows them. A function's entry
    is refused if:
    {ul
    {- it declares a required constant at index [n] or above, which Metal
       may compile into a pipeline that stores nothing;}
    {- a value lies outside its constant's type, as read, such as [2] for a
       [bool], [0x8000] for a [short] or [0xffffffff] for a [ushort], which
       Metal would truncate;}
    {- a constant of another type, such as [float], has a value.}}
    A constant that has no value and is not required takes the value the
    function gives it where [is_function_constant_defined] is false.

    The images of one metallib under different headers are images of their
    own: each compiles its pipelines and releases them with its library at
    its unload, which rig makes once the image is collected
    ({!Rig.Image.load}). An image's code counts no bytes in a budget, so
    images a program drops prompt no collection: until the collector
    reaches them they keep their pipelines. *)

(** {1:failure Failure and stopping}

    A submission fails immediately if a fill returns a failure, if Metal
    cannot make a command buffer or an encoder, or if Metal raises an
    exception. [rig_metal_submit] then drops the open command buffer
    uncommitted, with the work of every value it held, and returns
    [RIG_FAILED] with the reason. It fails later if Metal reports that a
    command buffer holding its work failed, such as one Metal ended because
    it ran too long ([MTLCommandBufferErrorTimeout]) or kept the GPU from the
    display. The reason is then ["the GPU's work failed: "] followed by
    Metal's description of the error and, in parentheses, its domain and
    code, such as ["(MTLCommandBufferErrorDomain, code 2)"]. In that domain
    the code is an [MTLCommandBufferError], here
    [MTLCommandBufferErrorTimeout], which the description, at times the GPU
    driver's own text, may not name. Either way no handler stores into the
    word again ({!section-work}), and the word stays below every value the
    failed command buffer held until {!stop}.

    The device keeps its first failure. Once it has recorded the failure,
    {!sleep} raises {!exception-Fault} with it, every [rig_metal_submit]
    returns [RIG_FAILED] with it and runs nothing, and every
    [rig_metal_commit] returns [RIG_FAILED]. rig loses the device at the
    first such call, which these make:
    {ul
    {- a {!Rig.submit} on the device;}
    {- a wait for the device's work, such as {!Rig.Point.wait},
       {!Rig.Buffer.wait} or a {!Rig.close} that has work to wait for.}}
    Until then the device is live. Work encoded before the failure was
    recorded may still run. While a command buffer runs, a wait lasts until
    the buffer completes or Metal reports its failure.

    {!sleep} blocks on a condition the handlers signal, and uses no processor
    time while it waits.

    {!stop} ignores [fault]. It drops the open command buffer uncommitted, so
    its work never runs. If every command buffer the device committed has
    completed, it writes the last value [rig_metal_submit] received into the
    word, and no work of the device writes memory again. Otherwise the
    committed work may write memory while it runs. Once the last such
    command buffer has completed, its handler writes the last value into the
    word, whatever that work did. The stop gives back what the device runs
    work with: its Metal command queue, fence, residency set and command
    buffer ring, which each command buffer, committed or dropped, keeps
    until Metal releases its completion handler, some time after the handler
    returns. Once the word shows the last value and [stop] has returned, no
    handler writes it: the handlers write in order, and the one that
    completes the last command buffer writes the last value. The few bytes
    of C state that read the word stay with the device. {!sleep} on a
    stopped device raises [Invalid_argument]. *)

(** {1:references References}
    - Apple's Metal framework headers (macOS 26 SDK): [MTLCommandQueue.h]
      ([newCommandQueueWithMaxCommandBufferCount:], [addResidencySet:]),
      [MTLCommandBuffer.h] ([addCompletedHandler:], [status], [error],
      [MTLCommandBufferErrorDomain], [MTLCommandBufferErrorTimeout],
      [GPUStartTime], [GPUEndTime],
      [computeCommandEncoderWithDispatchType:]), [MTLFence.h],
      [MTLResidencySet.h] ([addAllocation:], [commit]), [MTLDevice.h]
      ([newBufferWithLength:options:],
      [newBufferWithBytesNoCopy:length:options:deallocator:],
      [recommendedMaxWorkingSetSize], [maxBufferLength], [supportsFamily:],
      [maxThreadsPerThreadgroup], [maxThreadgroupMemoryLength], [registryID]:
      "Returns the IORegistry ID for the Metal device"),
      [MTLBuffer.h] ([gpuAddress], [contents]), [MTLLibrary.h]
      ([newLibraryWithData:error:], [functionNames], [newFunctionWithName:],
      [newFunctionWithName:constantValues:completionHandler:],
      [functionType], [functionConstantsDictionary], [MTLFunctionConstant]),
      [MTLFunctionConstantValues.h] ([setConstantValue:type:atIndex:]),
      [MTLComputePipeline.h]
      ([supportIndirectCommandBuffers], [maxTotalThreadsPerThreadgroup],
      [staticThreadgroupMemoryLength]), [MTLDevice.h]
      ([newComputePipelineStateWithDescriptor:options:completionHandler:]),
      [MTLComputeCommandEncoder.h]
      ([setBuffer:offset:atIndex:],
      [setThreadgroupMemoryLength:atIndex:],
      [dispatchThreadgroups:threadsPerThreadgroup:]),
      [MTLIndirectCommandBuffer.h].
    - Apple's IOKit framework header [IOKitLib.h] (macOS 26 SDK):
      [IORegistryEntryIDMatching], which matches "a registered, active IOService
      found with the given registry entry ID", [IOServiceGetMatchingService],
      [IORegistryEntryCreateCFProperty] and [IOObjectRelease]. [gpu-core-count]
      appears in none of Apple's documentation.
    - {{:https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/Pipelines.html}
       Metal Best Practices Guide, Pipelines}: "Building these pipelines
      asynchronously maximizes performance and parallelism."
    - {{:https://developer.apple.com/documentation/metal/mtllibrary/makefunction(name:)}
       makeFunction(name:)}: of a function with function constants, "you can
      only use the returned instance to query the [functionConstants]
      property".
    - {{:https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets}
       Simplifying GPU resource management with residency sets}: a set added to
      a queue keeps its committed allocations resident for every command buffer
      of the queue.
    - {{:https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)}
       makeBuffer(bytesNoCopy:length:options:deallocator:)}: the wrapped memory
      starts at a page.
    - {{:https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbytes(_:length:index:)}
       setBytes(_:length:index:)}: it states no alignment for its copy.
    - {{:https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbuffer(_:offset:index:)}
       setBuffer(_:offset:index:)}: the offset of a buffer bound to a [device]
      argument is aligned to its type's size, and a [constant] one's to the
      family's minimum.
    - {{:https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf}Metal
       Shading Language Specification}, §2.5: the compiler assumes that the
      object a pointer argument refers to is aligned as its type requires.
    - {{:https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf}Metal
       feature set tables}: GPU families, minimum constant buffer offset
      alignment, and buffer contents limited only by the buffer's length. *)

(**/**)

(* For rig's tests. *)

(* [pipelines ()] is the number of pipelines that the builds of the process's
   devices hold, which their entries share. A build holds its pipeline from
   Metal's answer until the last of its image's unload and Metal's handler
   drops it. *)
val pipelines : unit -> int

(* [settle ()] returns once Metal answered every compile {!prepare} started
   in the process. In a child forked while a compile was pending it never
   returns. *)
val settle : unit -> unit

(* [hold_builds true] holds the queue that compiles start on until
   [hold_builds false]: a start reaches Metal only then, and so does the
   compile of a specialised function, which goes on the queue once Metal
   specialised it. {!pipelines} counts none of them meanwhile, and
   {!prepare} waits for them and answers [false]. rig_metal's own refusals
   come from the start, so they wait too. A call of Metal's made before
   [hold_builds true] is not held, and its answer arrives; after {!settle}
   none is in flight. *)
val hold_builds : bool -> unit

(* [held i] is the number of [i]'s functions with an entry or a started
   build. A build holds a pipeline once Metal answers, unless Metal refused
   the function. *)
val held : image -> int

(* [buffers ()] is the number of buffers that the regions of the process's
   devices hold, their allocations and mappings. *)
val buffers : unit -> int

(* [runs ()] is the number of devices whose run state lives: what a device
   runs work with, from its open until its {!stop} and the end of every
   command buffer it made. *)
val runs : unit -> int

(* [arena d] is the handle of [d]'s parameter arena ({!section-launches}), or
   [0n] while [d] holds none. It reads the arena while no submit runs on [d]. *)
val arena : t -> nativeint

(* A gate: a shared event of a device's GPU, closed until {!open_gate}. *)
type gate

(* [gate d] is a closed gate of the open device [d].

   Raises [Invalid_argument] if [d] stopped, and [Failure] if Metal makes no
   event. *)
val gate : t -> gate

(* [hold] is the address of a fill ({!Rig_metal_abi}) whose argument is the 8
   bytes of [gate_handle g], for a gate [g] of the fill's device. It ends the
   open encoder, makes the command buffer wait there until [open_gate g], and
   opens a new encoder for the work after it. That command buffer does not
   complete before [open_gate g], so a wait for its work, such as a close's,
   lasts until then. Committed before its device stopped, it still completes
   after [open_gate g] and holds the device's run state ({!runs}) until it does,
   for as long as the process runs if [g] never opens; a stop or a failure that
   drops it uncommitted runs none of it. The command buffer keeps the gate's
   event. *)
val hold : nativeint

(* [gate_handle g] is the address of [g]'s event, while [g] is reachable. *)
val gate_handle : gate -> nativeint

(* [open_gate g] opens [g]: the work held at it runs. Opening an open gate does
   nothing. *)
val open_gate : gate -> unit

(* [holds d] is the number of holds of the open device [d]'s run state
   ({!runs}): one for [d], and one for each command buffer [d] opened whose
   completion handler Metal has not released. Metal releases a handler after it
   returned, so at [1] no handler of [d]'s runs. It is [0] once [d] stopped. *)
val holds : t -> int

(* [command_buffer] is the address of a C function [void *(void *queue)] that a
   fill may call with its [queue] ({!Rig_metal_abi}): it answers the command
   buffer that holds the open encoder, unretained. *)
val command_buffer : nativeint

(* [shader_cache ()] is the directory in which Metal keeps the code it compiles
   for the process ({!section-code}), as Metal answers it, or [""] where macOS
   lacks the call that answers. Metal's first answer fixes the directory, so
   asked before the process's first {!count} or open, it keeps the process in
   Metal's own cache. *)
val shader_cache : unit -> string

(* A device's ring of command buffers, driven by hand without Metal: a test
   plays the submitter, which commits command buffers, and Metal's handler,
   which completes them in any order. Commit [k] (from [0]) takes the value
   after the last one taken when it ends a submission, [0] otherwise, and
   completes with the times [10k + 1] and [10k + 2]. *)
module Ring : sig
  type t

  (* [make n] is a ring of [n] slots, [1 <= n <= 8], whose word reads [0]. *)
  val make : int -> t

  (* [commit r ~last] takes a slot of [r] and commits its command buffer,
     which ends a submission iff [last]. It is the slot's index. The ring
     has a free slot. *)
  val commit : t -> last:bool -> int

  (* [complete r i ~failed] completes the command buffer of slot [i], which
     failed with the message ["command buffer k failed"] iff [failed]. *)
  val complete : t -> int -> failed:bool -> unit

  (* [word r] is the value in [r]'s word. *)
  val word : t -> int

  (* [times r k] is the start and end times written for commit [k],
     [(0, 0)] until written. *)
  val times : t -> int -> int * int

  (* [failure r] is the first failure the ring recorded. *)
  val failure : t -> string option

  (* [sleep r] is what the ring's sleep answers when the word changes at
     once. *)
  val sleep : t -> string option

  (* [stop r] is [true] after writing the last value taken into the word,
     iff no slot is taken. *)
  val stop : t -> bool
end
