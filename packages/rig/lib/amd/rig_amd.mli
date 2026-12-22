(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The driver of AMD GPUs.

    A device of this driver is one AMD GPU. Paths find and take GPUs, and
    the driver runs them. A {e path} is a library that reaches a GPU in one
    way and gives the driver what it found there: the GPU's description,
    and functions that allocate the GPU's memory, make its hardware queues,
    wait for its interrupt and stop it ({!type-path}). [Rig_amd_amdgpu]
    reaches a GPU through Linux's [amdgpu] kernel driver, and [Rig_amd_pci]
    drives the GPU's PCI function itself, with no kernel driver. Each offers
    an opener whose [make] fills a path and calls {!make}.

    From any path, {!make} builds the same device. Two queues take rig's
    work. ["COMPUTE:0"] is a ring of PM4 or AQL packets that the GPU's
    compute engine reads, and ["COPY:0"] a ring of SDMA packets that a copy
    engine reads. Both rings lie in [Pinned] memory, so the driver's
    [submit] places packets and rings the queues' doorbells with plain
    stores. The {e argument segment} is [Pinned] memory for the bytes the
    queues read or the GPU writes, such as the words through which one
    queue waits for the other. Its {e argument plane}, memory of the
    segment's size used at the segment's offsets ([Host_read] of
    {!type-place}), holds the arguments [submit] copies for each launch,
    which only kernels read. The last packet of a value's work is
    its {e release}, which writes the value into the timeline word, the
    eight bytes of host memory that the opener's [make] is given, once the
    work has completed, and raises the
    path's interrupt, on which {!val-sleep} blocks. What differs between
    paths, such as a bound on how long work runs or whether the GPU maps
    host memory, is a field of the path, which the device's facts carry
    ({!section-facts}). The sections below hold on every path.

    {v
    rig --room, submit--> COMPUTE:0 ring, PM4 or AQL --+
                          COPY:0 ring, SDMA -----------+--> GPU
                                                             |
                              release of value v, interrupt  |
    rig <----- sleep ------- timeline word, host memory <----+

    path: the GPU's memory, its hardware queues, its interrupt, its stop
    v}

    A device's life goes like this:
    {ol
    {- A path's opener reaches the GPU and fills a {!type-path}.}
    {- {!make} makes the device's rings, argument segment and plane, and
       maps its timeline word, through the path. [Rig.open_] runs these two
       steps through the opener's [make].}
    {- rig gives each submission to the driver's [room] and [submit]
       ({!section-c}). The GPU runs its parts and releases its value.}
    {- Once rig loses or closes the device, {!val-stop} ends it
       ({!section-stop}).}}

    Unless a value says otherwise, a function that calls the path returns the
    path's refusal of its arguments as [None] or [Error], and raises {!Fault}
    for any other failure of the GPU or the path. {!val-free} and {!val-stop}
    never raise it. Any domain may call any value concurrently with others,
    except the C functions and {!val-stop}, which rig calls as
    {!Rig_edge.Driver} states. {!val-sleep} may run beside the C functions. The
    [scratch] of the device's capability, and an opener's [make], called from a
    callback inside a lock ([Rig]'s domains section), raise [Invalid_argument],
    having changed nothing ({!Rig_edge.section-drivers}).

    A program names a GPU through a path's opener:
    {[
    match Rig.open_ (Rig_amd_amdgpu.gpu 0) with
    | Error why -> prerr_endline why
    | Ok d -> print_endline (Rig.arch d) (* such as "gfx1201" *)
    ]}

    {!Rig_edge.section-calls} states how rig hands a driver work for its
    queues, and {!Rig_edge} what its timeline word shows. [Rig_pci]'s
    section on what an open needs states what an open of a GPU with no
    kernel driver needs. *)

(** {1:gpus GPUs}

    An AMD GPU has two version numbers. Its processor
    ({!Rig_amd_abi.Gpu.processor}), such as gfx942, names the code objects
    it runs. Its GC version, such as 9.4.3, names the block that runs its
    compute queues, whose registers and packets follow it. The Instinct MI300
    series is processor gfx942 with GC 9.4.3. This driver names GPUs by
    processor, and [Rig_amd_pci], which programs the GC, by GC version.

    The driver drives gfx942, gfx950 (the MI350 series), and the processors
    of GFX11 and GFX12. On a GPU of one die its compute queue reads PM4
    packets. On a GPU of several, such as the MI300X, it reads AQL packets,
    which every die runs ({!Rig_amd_abi.Capability.type-compute}). The copy
    queue reads SDMA packets.

    On a GPU of several dies, the AQL queue hands every kernel the device's
    scratch memory.

    The driver has run on gfx1201 alone. Its AQL queue, with the dispatch,
    scratch and room of GPUs of several dies, has never run on hardware. *)

(** {1:order Order}

    ["COMPUTE:0"] runs words ({!Rig.Submission.words}) and launches, and
    ["COPY:0"], the copy engine, runs words and copies. The parts of one queue
    run in array order. A part's [after] indices, which rig derives
    ({!Rig_edge.type-queue}), order it after parts of the other queue, and two
    parts of different queues that [after] does not order may run in
    parallel.

    A copy runs on the copy engine or on the compute engine, and keeps its
    place in the order of ["COPY:0"] whichever engine runs it, as does a copy
    of no bytes.

    Value [v]'s work starts once the work of [v - 1] has completed, on both
    queues. A submission of no parts releases its value once [v - 1] is
    reached.

    A wait for another device's point holds the submission's work back until the
    aligned 64-bit word at the wait's address holds at least the point's value,
    compared as unsigned integers. The compute queue makes such waits only on a
    GPU whose GC and compute firmware ([mec] of {!type-path}) this library knows
    to compare 64-bit words. On other GPUs the driver's [waits] is [false]
    ({!Rig_edge.type-facts}), and rig waits on the host.

    {b Caches.} The first part of a submission on the compute engine, and any
    part after a wait for the other queue, follows an invalidation of every
    cache of the GPU, its L2 included, after the L2 is written back. Any
    other launch follows at least an invalidation of the caches above the
    L2. A launch therefore reads what the host, the copy queue, other devices
    and the launches before it wrote. Its arguments are among them: the L2
    may keep lines of the argument plane, and the host writes a
    submission's arguments before that first invalidation, which drops the
    lines earlier values left. A value's release writes the L2 back,
    so the host and other devices read what its work wrote once the value is
    reached. *)

(** {1:device_memory Memory}

    {ul
    {- [Device] memory is GPU memory, which the host does not address.}
    {- [Pinned] memory is host memory that the GPU addresses, which the host
       reads as fast as other memory.}
    {- [Mapped] memory is GPU memory that the host also addresses through
       the GPU's memory BAR, write-combined. The device makes it ([mapped] in
       {!Rig_edge.type-facts}) where its path declares its [Bar] memory fit
       for it ({!field-combines}) and the host reaches the register that
       flushes the host data path ({!field-hdp}). {!val-flush} drains the
       calling thread's write-combining buffers with a full barrier, then
       stores to that register and reads it back, after which the writes
       before it are in the GPU's memory. Each submission's first compute
       packet invalidates and writes back the GPU's L2 before its work reads,
       and its copy engine reads the memory itself, so later work reads what
       the host wrote. Submissions flush nothing for it.}}

    {!val-alloc} returns [None] if the GPU or the host lacks the memory, and
    for [Mapped] memory where the device makes none or the BAR has no room.
    {!val-alloc} and {!val-map_host} raise [Invalid_argument] for fewer than
    one byte. Freeing a mapping ends the mapping alone, and the memory it
    maps stays.

    {!locate} returns the GPU address of a region's first byte, and that
    address again as the handle, since the GPU names memory by address. The
    host address is [None] iff the region is [Device] memory or a
    {!val-map_peer} view of [Device] memory.

    {!peer} and {!val-map_peer} return [true] and a view at the same GPU
    address iff paths of one [key] opened both devices and this device's
    path reaches the other GPU's memory ([reaches] of {!type-path}). Peer
    access between two GPUs is untested.

    {!val-dma} is the path's answer ([dma] of {!type-path}), or [Error]
    where the path gives no register that flushes the GPU's host data path
    ([hdp] of {!type-path}), since another function's writes through the
    memory BAR pass it as the host's do. Once a region is given, each of the
    device's submissions flushes that path before the GPU reads, for the
    device's life, so the device's later work reads what the function
    wrote. Another device's work through a view of the region
    ({!val-map_peer}) is not ordered after the function's writes, and may
    read bytes from before them. The function reads what a value's work
    wrote once the value is reached, since its release writes the L2 back,
    and the host data path of the GPUs this driver drives keeps no read
    cache to invalidate.

    {!val-map_host} returns a region the GPU addresses, or [Never] if the
    path maps no host memory, and otherwise the path's refusal of the pages
    ({!field-map_host}). Both paths map host pages for writing, so it
    answers [Never] for pages mapped read-only, such as an io device's
    pages over a read-only file.
    [Rig_amd_amdgpu]'s kernel driver faults the pages in for writing, and
    [Rig_amd_pci] pins them for writing through VFIO. *)

(** {1:images Images}

    {!val-image} returns [Place (n, lay)] for a code object, whose image
    takes [n] bytes ({!Rig_amd_abi.Code_object.size}) of the GPU's own
    memory, from which its code runs. It returns [Error msg]:
    {ul
    {- if the binary is not a code object, with
       {!Rig_amd_abi.Code_object.of_string}'s message;}
    {- if it is for another processor, as
       ["a code object for gfx90a; the GPU is gfx1201"];}
    {- if a kernel takes more local data share than the GPU has, naming
       the kernel and both sizes.}}

    {!entry} returns the address of the kernel's descriptor, the symbol
    [f ^ ".kd"], as [code], which a dispatch names, the kernel's [explicit_size]
    as [params] and its [max_threads] as [threads]
    ({!Rig_amd_abi.Code_object.type-kernel}). It makes the kernel's launch and
    grows the device's scratch memory to the kernel's private segment. It
    answers [No_memory n], having made nothing, if the GPU has no memory for the
    [n] bytes of that scratch. The scratch it replaces goes back once the
    kernels that use it are done, at the next growth, a {!Rig.free_cache}, an
    {!val-alloc} that finds no memory, or {!val-stop}. It answers [Refused] for
    a kernel:
    - that reads an implicit argument that is a runtime's service ([Other] of
      {!Rig_amd_abi.Code_object.type-hidden});
    - that reads its dispatch packet, on a GPU of one die;
    - whose scratch for a die of a GPU of several exceeds
      {!Rig_amd_abi.Scratch.max_records} bytes.

    {!unload} frees the launches. *)

(** {1:driver Driver}

    The sections above state what this driver adds to each value's
    contract. *)

include Rig_edge.Driver

(** {1:this This driver}

    {2:facts Facts}

    The device's facts ({!Rig_edge.type-facts}) are:
    - [arch], the GPU's processor ({!Rig_amd_abi.Gpu.processor}), such as
      ["gfx1201"];
    - [budget], the bytes of the GPU's own memory, the path's [budget];
    - [queues], ["COMPUTE:0"], which runs [Words] and [Launch], and ["COPY:0"],
      which runs [Words] and [Copy], index [0] and [1] in C;
    - [copy_engine], [Some 1], ["COPY:0"];
    - [completion], [Store], since the queue that releases a value writes the
      word;
    - [waits], [true] iff the compute queue compares 64-bit words
      ({!section-order});
    - [may_block], [false], since the C functions write memory and call no
      system function;
    - [hang_ms], the path's [hang_ms];
    - [maps_host], [true] iff the path maps host memory ([map_host] of
      {!type-path});
    - [host_addresses], [false], since the host does not address [Device]
      memory;
    - [alignment], [4096], since both paths allocate whole 4 KiB pages of the
      GPU, at addresses that start on one;
    - [cache_bytes], the path's [cache_bytes]: the L2's and the MALL's bytes as
      the kernel driver states them on the amdgpu path, [None] where it states
      no L2, and [None] on the PCI path, which reads neither;
    - [compute_units], [Some n] with [n] the units of every die that each hold a
      whole work-group ({!Rig.compute_units}), from the path's [gpu]: its
      enabled compute units before GC 10, and from GC 10 its enabled work-group
      processors, half its compute units. Code in WGP mode
      ([COMPUTE_PGM_RSRC1]'s [WGP_MODE], LLVM's default) runs a group's waves on
      both compute units of a processor, and code in CU mode on one, so the
      processor holds every group whole in either mode. A planner for code
      compiled in CU mode, as tolk's is, has two compute units to a unit;
    - [capability], {!Rig_amd_abi.Capability.t}, under {!Rig_amd_abi.key};
    - [word], the device's timeline word, as {b Word.} below states;
    - [bus], the path's [bus], the GPU's PCI function.

    Its {!Rig.val-capacity} is [Some { total = budget; free = f () }] where the
    path's [available] is [Some f], and [None] otherwise: each path's interface
    states its sources.

    {b Capability.} The record holds the GPU, its clock, its compute queue's
    packets, its work-group processors that run work, and, on a device made
    with [trace] ({!make}), its trace buffers. On an AQL queue its
    [scratch] grows the device's scratch memory, which the queue hands
    every kernel, and returns [Error] once {!val-stop} has begun. On a PM4
    queue the dispatch of each launch names the scratch.

    {b Word.} The device maps rig's whole array of words through the path
    ([map_host] of {!type-path}). The path's first map of the array on a GPU
    makes the mapping, and every later one counts against it: a GPU maps the
    array once, at the host's addresses, while a device of it lives. On a
    path that maps no host memory, or when the word [make] was given lies
    outside the array, the word is eight bytes of the device's own
    [Pinned] memory, started at the given word's value. The device's values
    start after that value. The word holds an unsigned 64-bit integer in the
    host's byte order. A release writes it after its work's writes reached
    memory. A release on
    ["COMPUTE:0"] writes all 64 bits, and one on ["COPY:0"] the low 32
    bits, so the driver releases on ["COMPUTE:0"] every value whose low 32
    bits are [0], the only values whose high 32 bits change.

    {b Sleep.} {!val-sleep} blocks on the path's interrupt, which every
    release raises, and lets other domains run while it waits. It may return
    on the interrupt of an earlier release or of other work of the GPU. The
    path reports a fault of the device's work, such as a page fault or a
    reset of the GPU, and {!val-sleep} raises it as {!Fault} with the path's
    report.

    {2:c C functions}

    [edge]'s [room], [submit] and [settle] are [rig_amd_room],
    [rig_amd_submit] and [rig_amd_settle], declared in [rig_amd.h]. Its
    [commit] does nothing, since [submit] places each value's release and
    returns [RIG_COMMITTED]. A part is:
    {ul
    {- words, whole packets of the queue's kind: PM4, or AQL in multiples of
       16 words, on ["COMPUTE:0"], and SDMA on ["COPY:0"];}
    {- on ["COMPUTE:0"], a launch. [submit] writes the kernel's arguments
       into the argument plane: the launch's parameters, each ref's
       address added, then the implicit arguments the kernel reads
       ({!Rig_amd_abi.Code_object.type-hidden}) for a grid of whole groups
       that starts at work-item 0. A group takes the kernel's group segment
       plus the launch's shared memory of local data share;}
    {- on ["COPY:0"], a copy between two GPU addresses, its handles, whose
       ranges do not overlap. A box of two rows or more whose pitches are
       multiples of 4 bytes is sub-window copies
       ({!Rig_amd_abi.Sdma.val-window}) of up to [most_rows] rows each, in the
       largest element of up to 16 bytes that divides its width, its
       pitches and each side's address modulo 4, if its width and pitches
       fit the packet in those elements and each side's address modulo 4
       plus its width is at most its pitch; any other box is linear copies
       of each row. A fill is
       a [CONST_FILL] of its whole dwords, as many bytes a packet as a
       linear copy moves, and a linear copy of each unaligned end, at most
       three bytes, from four bytes of the argument segment that hold its
       byte. It reads no other memory. The compute engine runs only copies
       of one row.}}

    A submission takes fewer words than the compute ring holds, at most
    half the copy ring and at most half the argument segment, whose offsets
    its arguments take in the plane, since its SDMA packets and argument
    bytes never wrap. The segment also holds 8 bytes per part, the word
    through which a part of one queue orders a part of the other. [room]
    returns [RIG_NEVER] for parts that exceed the largest rings the path
    makes ([most_ring] of {!type-path}: 2 GiB through [Rig_amd_amdgpu];
    through [Rig_amd_pci] 16 GiB for the compute queue and 8 GiB for the
    copy queue, but 16 MiB on SDMA 4, whose one queue that path programs
    keeps the ring the device opens with), or that the device does not run,
    and [RIG_GROW] for parts that exceed its rings or its segment. On SDMA 4
    over [Rig_amd_pci], a submission of copies past half that ring, about
    170,000 linear copies of one packet each, never fits, and
    [Rig.Buffer.submit_copy] then submits a box of that many rows that
    sub-windows do not copy in several submissions.

    {!val-grow} then makes, of [Pinned] memory of the first power of two from
    4096 bytes that holds twice what the parts need and at most [most_ring], a
    segment, with its plane of [Host_read] memory, or for each ring they exceed
    a new queue of the path's on a new ring, with read and write positions of
    its own at 0 ([queue] of {!type-path}). The next [room] that needs them
    installs them once the device reached every value submitted, and every
    [room] answers [RIG_LATER] until then, so the device's work ends while other
    threads submit: later work goes to the new queue, whose doorbell is another,
    and the replaced queue, which read every packet, runs beside it until the
    next growth, a {!Rig.free_cache} or {!val-stop} destroys it ([retire] of
    {!type-path}) and gives back its ring. A growth whose parts need more than a
    queue a growth made and no [room] installed replaces that queue, which ran
    no work. It makes the new queue first and then destroys the one it replaces.
    Where the path answers [Full] for the new one, as over [Rig_amd_pci], it
    destroys the old one first and makes the new one in its slot, so over
    [Rig_amd_pci] a path holds at most two queues of a kind. Segments and rings
    never shrink. {!val-grow} answers [Short n] if the path lacks [n] bytes of
    memory, or another resource for a queue, having made nothing that stays and
    kept what a growth handed, and raises {!Fault} if the path refuses a queue
    for another reason. A copy in linear copies takes a packet for each 1 GiB of
    each row it moves (4 MiB on SDMA engines before 4.4.2 and on 5.0 and 5.1).
    The device does not run:
    - a copy of one byte or more on ["COMPUTE:0"];
    - words on an AQL queue that are not whole packets;
    - a launch whose parameters end before its kernel's explicit arguments do
      ([explicit_size] of {!Rig_amd_abi.Code_object.type-kernel});
    - a launch whose grid or group has an empty axis, whose groups have more
      work-items than its kernel's [max_threads], or whose shared memory exceeds
      the GPU's local data share less the kernel's group segment;
    - on a GPU of several dies, a launch of [2{^32}] work-items or more along an
      axis;
    - a part with an [after] index not below its own.

    On PM4 and SDMA rings, the queues read none of a submission's packets
    before all of them are placed, since [submit] moves the write position
    and rings the doorbell last. An AQL queue may read a packet as soon as
    its header is placed, and [submit] places each header after the rest of
    its packet. rig gives [submit] no waits where the compute queue cannot
    wait, as the device's facts state ({!Rig_edge.type-facts}).

    {b Times.} For a value rig times, each queue the value's work enters
    writes the GPU's clock after the value's waits, and the queue that
    releases the value writes it before the release: on ["COMPUTE:0"] once
    the dispatches before it have completed (PM4's [COPY_DATA] of the
    clock), on ["COPY:0"] after a fence has waited for its copies (SDMA's
    [TIMESTAMP]). [settle], or a later [submit],
    converts the earliest start and the end to the host's clock, in value
    order, with each no earlier than the end of the value converted before
    it, since a value's work starts once every earlier value's work has
    completed. A stamp of a completed value that the work never wrote makes
    the next [settle] fail, which loses the device.

    A device measures the clock against the host's clock as the path's
    {!type-clock} says, and converts a stamp along the line through its
    first measure, at open, and its latest, once they lie a second apart,
    and at [clock_hz] from the latest before. A measure through a {!Source}
    takes the time of a host clock between two readings of it. A source may
    count another counter of the clock's rate, a constant apart from the
    clock, as KFD's does on GFX 12: the device takes the constant
    once, at open, from stamps its compute queue writes between two
    readings of the host's clock, the closest pair of eight, against a read
    of the source, and adds it to every read. That read is the first of
    sixteen before the stamps within 10 µs, else the first of sixteen after
    them within 10 µs, else the narrowest; it is also the measure at open,
    which, if wider than 10 µs, the first re-measure within 10 µs replaces
    in the line. A re-measure whose readings lie more than 10 µs apart is
    dropped. A time is thus within
    its measure's deviation plus the line's rate error over the time since
    the latest measure, at most 62.5 ms. A measure's deviation is half its
    interval, 5 µs once a measure within the bound is taken. The rate error
    is at most the two measures' deviations over their distance, 10 µs over
    a second (10 ppm) for deviations of 5 µs, and the clock's own until
    they lie a second apart. Through KFD, KFD samples its host clock after
    it reads the GPU's counter, and the device maps that sample to the
    host's clock with a pair of readings of its own. A measure's deviation
    is then half its interval plus KFD's gap between the counter read and
    its host sample. That gap is one-sided, usually one register read, and
    unbounded under preemption. Through a {!Source} a time also holds the
    constant's error: half the stamps' interval plus the deviation of the
    read it was taken against, for the device's life. The constant stays
    fixed for that life, and a counter that moved against the clock would
    shift every time by the move: a conversion that puts a value's start
    before its [submit], or its end after the conversion, by more than
    1 ms leaves both its times [0], as for work the device cannot time, so
    rig has no times for it ({!Rig.Profile.type-event}). A late
    read of the source, as KFD's under preemption, does the same. With
    {!Round_trip} the device measures at open only, and its times drift
    from the host's clock at the clock's rate error since open.

    {2:stop Stop}

    {!val-stop} passes [fault] to the path's [stop], which destroys the
    device's queues. Once none runs, it writes the last value given to
    [submit] into the word and gives back the device's own memory. If the
    path could not destroy every queue, the device keeps its memory, and
    the word reaches that value only if the queues still run and complete
    their work.

    Either way the stop frees the C state the device ran work with, its
    rings' and timed values' records, which the queues never read. The edge
    that reads the word, 24 bytes, stays for the process. A word of the
    device's own goes back when rig frees it ({!Rig_edge.type-facts}).

    Once the word shows the last value and {!val-stop} has returned, no work
    of the device writes it: the queues release values in order, and the
    last value's release is the last write; the stop writes the word itself
    only once the path destroyed every queue. *)

(** {2:measures Measures}

    A device made with [measure] ({!make}) counts [measure.counters] around
    each launch of a value rig times. It takes the GPU's stable power
    state ([stable_power] of {!type-path}) and holds it as its path states,
    so every process's work on the GPU runs at its stable clocks
    meanwhile. Of the 8 SQ counters a GFX12 SQ counts at once, it counts at
    most 4, ["SQ_WAVES"] and ["SQ_WAVES_SAVED"] two of them, which it counts
    whether listed or not.

    A measured launch starts once the work before it has completed, and
    the work after it on the compute queue starts once its counters are
    stored. Its submission's [Work] covers both. A copy part of the same
    value runs on the copy queue and waits only for what its [after] names,
    so it may run during the launch, and a counter of cycles or waits may
    then include its contention for memory. Work rig does not time is not
    measured.

    Its [Counters] event has the launch's own start and stop and each
    counter's values as {!Rig_amd_abi.Counter.t} lays them out. The values
    are the launch's alone and exact unless another process counts on the
    GPU, or waves started under another process's counting still run. A
    launch records no [Counters], and counts in an [Unmeasured] event, if
    ["SQ_WAVES"] differs from its grid's waves, if ["SQ_WAVES_SAVED"] is not
    [0], if a value reads [2{^32} - 1], if the host had no memory for its
    records, or once the device's VMID is seen to have moved, until a count
    with no launch reads nothing under the filter of the launch after it:
    the GPU may then have counted another process's waves as the device's.
    ["SQ_WAVES_SAVED"] is not [0] when the GPU preempted the launch and
    saved its waves ({!Rig_amd_abi.Counter.section-counting}), as it does
    when more compute queues of all processes have work than it runs at
    once. A [Counters] event's ["SQ_WAVES_SAVED"] values are therefore
    [0].

    The device's facts list the counters, ["SQ_WAVES"] and
    ["SQ_WAVES_SAVED"] first, each with one value per place
    {!Rig_amd_abi.Counter.t} counts it in. *)

type measure = { counters : string list }
(** The type for the counters a device measures, by their names in
    {!Rig_amd_abi.Counter.names}. *)

(** {1:paths Paths}

    Only path libraries use these values. A path reaches a GPU in one way,
    reads what the device needs, and gives it all to {!make} as a
    {!type-path}. What the driver does when a path refuses or fails a call,
    such as a [stop] that answers [`Unknown] or a [free] that raises, is
    untested. *)

type 'm memory = {
  address : int;  (** The GPU address of its first byte. *)
  host : int option;
      (** The host address of its first byte, if the host addresses it. *)
  data : 'm;  (** The path's own data for it. *)
}
(** The type for memory a path gives a device. *)

(** The type for where a path places memory. *)
type place =
  | Gpu  (** GPU memory, which the host does not address. *)
  | Bar
      (** GPU memory that the host addresses through the GPU's memory BAR,
          with the caching of the path's mapping ({!field-combines}):
          write-combined, so the host writes it fast and reads it slowly,
          cached where the GPU's memory is coherent with the processor's,
          or uncached. *)
  | Host
      (** Host memory the GPU addresses, cached for the host and snooped by
          the GPU. The path owns it, so that no unmap of the process's memory
          takes it from the GPU. *)
  | Host_read
      (** [Host] memory that the GPU only reads. The GPU must never write
          it: where a path maps it writable, nothing reports such a store.
          A path lets the GPU's L2 keep its lines only on a GPU where it
          knows that an acquire at system scope, such as the one before a
          submission's first part on the compute engine ({!section-order}),
          drops them, and places it as [Host] elsewhere. A path may map it
          read-only for the GPU, so that a store of the GPU's to it
          faults. *)

(** The type for how a device reads the GPU's clock, the clock of its
    stamps, against the host's clock ({!section-c}). *)
type clock =
  | Source of int
      (** The address of the path's [struct rig_amd_clock] ([rig_amd.h]),
          which the path keeps while a device may read it. A device reads
          it at open and again in [rig_amd_settle] and in a [rig_amd_submit]
          that converts an earlier value's stamps, at most every 62.5 ms,
          and takes at open the constant between its counter and the clock
          ({!section-c}). *)
  | Round_trip
      (** The device measures at open only, with a stamp its compute queue
          writes between two readings of the host's clock, the closest of
          eight. *)

(** The type for a path's refusal of a call. *)
type refusal =
  | Lacking of string
      (** The path, the kernel driver or the GPU lacked memory or another
          resource for it, as the reason says. *)
  | Full of string
      (** The queues of the kind already hold every slot the path has for
          them, as the reason says; a [retire] frees one. *)
  | Refused of string  (** Any other refusal, as the reason says. *)

type 'm path = {
  key : 'm Type.Id.t;
      (** The path's key: devices whose paths share [key] are of one
          machine, and map each other's memory with [map_peer]. *)
  index : int;
      (** The GPU's number among the machine's AMD GPUs in bus order
          ({!is_gpu}). *)
  gpu : Rig_amd_abi.Gpu.t;  (** The GPU, as its formats depend on it. *)
  waves : int;  (** The most waves a compute unit runs concurrently. *)
  lds : int;  (** The local data share of a workgroup, in bytes. *)
  clock_hz : int;  (** The frequency of the GPU's clock, in hertz. *)
  clock : clock;
      (** How a device reads the GPU's clock against the host's clock. *)
  mec : int;  (** The version of the firmware of its compute queues. *)
  wgps : int array array;
      (** The work-group processors that run work: [wgps.(e).(a)] has bit [w]
          set iff processor [w] of shader array [a] of shader engine [e] does,
          engines numbered across dies. A die whose processors the path cannot
          read has every processor of its arrays set. *)
  budget : int;
      (** The bytes of the GPU's own memory: {!Rig.val-capacity}'s [total]
          where [available] is [Some _]. *)
  available : (unit -> int) option;
      (** [Some f] where the path reports what the GPU's memory would still
          give: [f ()] is, of [budget], the bytes it would give any process
          at the call, {!Rig.val-capacity}'s [free], counting what the
          device's memory holds as held. It raises {!Fault} where the path
          cannot read it. [None] where the path reports none, and the
          device's capacity is then [None]. *)
  granules : (int * int) list;
      (** The units in which [alloc] takes the GPU's memory, [Gpu] and [Bar],
          as {!Rig_edge.type-facts} states them. *)
  cache_bytes : int option;
      (** [Some n] with [n] the bytes of the GPU's L2 and its MALL (Infinity
          Cache) together, or [None] if the path does not know the L2's. *)
  alloc : place -> int -> 'm memory option;
      (** [alloc k n] is [n] new bytes of memory placed at [k], or [None] if
          that memory is exhausted, or if the GPU has no [Bar] memory. The
          device asks [Gpu] for [Device] memory, [Host] for [Pinned] memory,
          [Bar] for [Mapped] memory, [Host_read] for its argument plane, and
          [Bar] for its traces, with [Host] where it has none. *)
  map_host : (int -> int -> 'm memory option Rig_edge.mapping) option;
      (** [Some map] if the GPU maps host memory. [map a n] maps for the GPU
          the pages that hold the [n] bytes of host memory at [a] and must
          answer [Maps (Some m)]. [m]'s [address] is where the GPU reaches the
          byte at [a], and its [host] is [Some a]. Where the path refuses the pages, it is
          [No_room] if the path lacked the room it maps them in, and [Never]
          otherwise, such as for read-only pages. [map_host] is [None] if the
          GPU maps no host memory. *)
  reaches : int -> bool;
      (** [reaches j] is [true] iff [map_peer] maps the GPU memory the path
          gives a device of GPU [j], numbered as [index]. It is [true] for
          this GPU. *)
  map_peer : 'm memory -> 'm memory option Rig_edge.mapping;
      (** [map_peer m] maps for the GPU the memory [m] that the path gave
          another of its devices, at the same address, and must answer
          [Maps (Some _)]. It is [Never] if the
          GPU does not reach that device's GPU's memory, and [No_room] if the
          path lacked the room to map it. Memory of a device of
          the same GPU is in its address space already, so the view maps
          nothing, and [free] of it gives nothing back. *)
  free : 'm memory -> unit;
      (** [free m] gives back what [alloc], [map_host] or [map_peer] gave. *)
  bus : string option;
      (** The bus address of the GPU's PCI function on its machine. *)
  dma : 'm memory -> fn:string -> (Rig_edge.dma, string) result;
      (** [dma m ~fn] is how the function at [fn] reaches the memory [m] that
          [alloc] gave, as {!Rig_edge.Driver.val-dma} states, or [Error]
          with the path's reason. The path keeps the memory where it lies:
          it refuses where [fn] would reach GPU memory only once the memory
          moved. *)
  queue :
    [ `Pm4 | `Aql | `Sdma ] ->
    ring:int ->
    bytes:int ->
    read:int ->
    write:int ->
    (int, refusal) result;
      (** [queue k ~ring ~bytes ~read ~write] makes a hardware queue that
          reads packets of [k] from the [bytes] bytes of [Pinned] memory at
          [ring], a power of two of at most [most_ring k], writes its read
          position to the 64-bit word at [read] and reads its write position
          from the word at [write], all GPU addresses. Its read and write
          positions start at 0, and [write] holds 0. It is the host address
          of the queue's 64-bit doorbell, or [Error r]. The device makes one
          queue of each kind at open, and one more of a kind for each growth
          of that queue's ring ({!section-c}), which runs beside the queue it
          replaces until that one goes ([retire]). A path whose slots for
          the kind all hold queues answers [Error (Full _)], and needs no
          memory for a queue in a slot a [retire] freed; a path that never
          answers [Full] holds three queues of a kind while a growth
          replaces a queue no work ran on. A [queue] that raises may have
          made the queue, which [stop] must then destroy. *)
  retire : int -> unit;
      (** [retire bell] destroys the queue [queue] made whose doorbell is at
          [bell], which has read every packet up to its write position. The
          device then gives back its ring and positions. It raises {!Fault}
          if the path could not destroy it. *)
  most_ring : [ `Pm4 | `Aql | `Sdma ] -> int;
      (** [most_ring k] is the most bytes of a ring of a queue of kind [k],
          a power of two: the bound of the path's interface or of the queue's
          registers. *)
  hdp : int option;
      (** The host address of the 32-bit register whose store flushes the
          GPU's host data path, after which host writes through the memory BAR
          are in the GPU's memory; [None] if the host does not reach it. The
          register must stay mapped until [stop] is called. *)
  combines : bool;
      (** Whether the path declares its [Bar] memory fit for [Mapped]
          memory: made, and mapped by the host write-combined, or cached
          where the GPU's memory is coherent with the processor's. The
          device does not check the declaration. It makes [Mapped] memory
          only where it is [true] and [hdp] is [Some _]. *)
  interrupt : int;
      (** The nonzero context that the interrupt of a value's release
          carries, which wakes [sleep]. *)
  hang_ms : int option;
      (** [Some n] where the path drives the GPU without a kernel driver:
          work whose word has not moved for [n] milliseconds hung. [None]
          where a kernel driver owns the GPU. It is the [hang_ms] of the
          device's facts ({!Rig_edge.type-facts}). *)
  interrupts : unit -> int;
      (** [interrupts ()] is the path's count of the interrupts its sleeps
          took and the faults they recorded, as [sleep] compares it. *)
  sleep : ms:int -> after:int -> unit;
      (** [sleep ~ms ~after] returns once the GPU interrupts, at once if a
          sleep of the path, in any domain, took an interrupt or recorded a
          fault since [interrupts ()] was [after], or after [ms]
          milliseconds. {!val-sleep} reads [after] before it reads the word
          it sleeps on, so a release after that read wakes the sleep even
          when another domain's sleep took its interrupt. A path that cannot
          keep the count must say which sleeps may wait out [ms] instead. It
          raises {!Fault} with the path's report of a fault of the GPU's
          work. *)
  stable_power : unit -> (unit, string) result;
      (** [stable_power ()] holds the GPU's clocks and shader engines steady,
          as measures and traces need, for as long as the path states. *)
  stop : fault:string option -> [ `Stopped | `Unknown ];
      (** [stop ~fault] destroys the queues [queue] made, one whose [queue]
          call raised included. It returns [`Stopped] once none of them runs
          or none can write memory outside the GPU, and [`Unknown] if one
          may. [fault] is the reason rig lost the device for, if it lost it
          for a fault or a hang ({!Rig_edge.Driver.stop}). A path that keeps
          the GPU's state for later opens records it; a path that keeps none
          ignores it. The device gives back the memory the path gave at
          [`Stopped], and keeps it until the process exits at [`Unknown] and
          where [stop] raises, an asynchronous exception included, unless
          [halted] then holds. *)
  halted : unit -> bool;
      (** [halted ()] is [true] once no queue [queue] made can write memory
          outside the GPU, as after a [stop] that turned the GPU's bus
          mastering off, whatever it raised after. A path that cannot tell
          answers [false]. *)
}
(** The type for what a path gives a device. A path fills it with functions
    over its own state, which this library never names.
    {ul
    {- Each function returns the GPU's refusal as [None] or [Error], and raises
       {!Fault} for any other failure of the GPU or of the path.}
    {- Any domain may call them at the same time, except [stop], which the
       device calls once. After [stop] the device calls only [free] and
       [reaches]. It keeps [free] until it has given back all the memory
       the path gave, and [reaches] for the life of the process.}
    {- A [sleep] that another domain began before [stop] may still be waiting
       when [stop] runs. It returns without reading the GPU once [stop] has
       begun.}
    {- A function that holds a lock across OCaml code must take it with
       {!Lock.protect} ({!section-locks}).}} *)

val make :
  ?measure:measure ->
  ?trace:bool ->
  word:nativeint ->
  'm path ->
  (t, string) result
(** [make ~word p] is a device of the GPU [p] reaches, whose timeline word is
    the 8 bytes at the host address [word] ({!Rig_edge.type-opener}). It
    makes, through [p], the device's queues, argument segment and plane,
    maps its word, and loads the kernel the device copies with; with
    [measure], it measures those counters ({!section-measures}), and loads
    the kernel that reads its VMID.

    With [~trace:true] (defaults to [false]), it takes the GPU's stable power
    state through [p]'s [stable_power] and makes the device's thread trace
    buffers, its capability's [trace], which it holds until its stop. The
    buffers take 256 MiB per shader engine, across the GPU's dies, of [p]'s
    [Bar] memory ({!type-place}), or of its [Host] memory where [p] has no [Bar]
    memory with room. A trace writes into its windows through the device's
    address space until a stop on the GPU turns it off, and a stop may never
    run, as when the process dies mid-trace. So a path passes [~trace:true] only
    where nothing but the device changes the buffers or the tables that map them
    while a trace runs, and where the memory a trace writes stays the path's
    after the process dies, until the GPU stops writing.

    A failed [make] gives back what it took once
    [p]'s [stop] returns [`Stopped], and keeps it otherwise. It calls [stop]
    only if it made a queue, or if [p]'s [queue] raised, which may have made
    one.

    The result is [Error msg]:
    {ul
    {- if this library does not drive the GPU's processor, or knows no
       registers for its GC, naming the processor;}
    {- if [p] refuses a queue, with [p]'s message;}
    {- if [p] lacks the memory the device needs, naming what it was for;}
    {- if [p]'s [Pinned] memory, or the [Host_read] memory of the argument
       plane, has no host address;}
    {- if this library's copy kernel for the GPU's processor does not load,
       naming the kernel and the processor and saying why;}
    {- if [p.clock] cannot read the GPU's clock, or, with {!Round_trip},
       the GPU writes no stamp of its clock within a second;}
    {- with [measure], if the GPU is not a GFX12 GPU of one die, if a
       counter is unknown, listed twice or not an SQ counter, or if they
       are more than 4 with ["SQ_WAVES"] and ["SQ_WAVES_SAVED"], naming
       why, or with [stable_power]'s message;}
    {- with [trace], with [stable_power]'s message, or if [p] lacks the
       memory for the trace buffers.}}

    It takes its first measure of the GPU's clock as [p.clock] says.

    Raises [Invalid_argument] if [p.interrupt] is [0], if [p.clock_hz] is
    below [1], or if a count of [p.gpu] ({!Rig_amd_abi.Gpu.t}) is below
    [1]. *)

val is_gpu : vendor:int -> class_:int -> bool
(** [is_gpu ~vendor ~class_] is [true] iff a PCI function of vendor [vendor]
    and 24-bit class code [class_] is an AMD GPU: AMD's vendor [0x1002] and a
    display controller or a processing accelerator, base class [0x03] or
    [0x12]. Every path numbers a machine's GPUs [0], [1], … in bus order among
    such functions. *)

(** {2:locks A path's locks}

    For a path's implementation. A path that holds a lock across OCaml code
    must take it with {!Lock.protect}, which counts it among its thread's
    locks ([rig_hold] in [rig_edge.h]), so that a call of rig's or of the
    driver's from a callback inside it is refused as the call starts and
    does not wait for good.

    {b Warning.} The path must take its locks in the order {!Lock.create}
    states. Nothing checks it, and two threads that take two locks in
    opposite orders wait for each other for good. Only a take by the thread
    that holds the lock raises. A path's entries must run their whole body
    inside {!Lock.guarded}; one that does not may raise [Invalid_argument]
    from a lock it takes later, with what it changed before left changed,
    and a signal's handler may run anywhere in it. *)

module Lock : sig
  type t
  (** The type for a path's locks. *)

  val create : unit -> t
  (** [create ()] is a new lock. A thread may take it while it holds an
      image's lock, a device's, or rig.pci's driver lock or a hold's
      ([Rig_pci.Driver]), and may take rig.pci's memory locks while it holds
      it. *)

  val protect : t -> (unit -> 'a) -> 'a
  (** [protect l f] is [f ()] run holding [l], which it gives back as [f]
      returns or raises.

      Raises [Invalid_argument], having taken nothing, if the calling thread
      holds [l], as a callback that interrupts a section does. *)

  val guarded : string -> (unit -> 'a) -> 'a
  (** [guarded fn f] is [f ()] run with the calling thread's signals blocked
      but inside the path's waits, except on Windows, where OCaml has no
      signal masks and it blocks none. It raises [Invalid_argument], naming
      [fn], having run nothing, if the calling thread holds a lock of rig's
      or of a driver's. A path's opener's [make] and its public functions
      that may take a lock run their whole body inside it
      ({!Rig_edge.section-drivers}). *)
end

(** {1:references References}

    {ul
    {- LLVM's
       {{:https://llvm.org/docs/AMDGPUUsage.html}User Guide for AMDGPU
       Backend}: code objects, kernel descriptors, the memory model of each
       GFX version; [cumode], "When disabled native WGP wavefront execution
       mode is used", and its default, "off"; Memory Model GFX10-GFX11 and
       Memory Model GFX12: "In WGP wavefront execution mode the wavefronts of
       a work-group are executed on the SIMDs of both CUs of the WGP", and "In
       CU wavefront execution mode the wavefronts of a work-group are executed
       on the SIMDs of a single CU of the WGP".}} *)

(**/**)

(* [capability g] is the record [g]'s facts declare, which a program finds under
   {!Rig_amd_abi.key}. *)
val capability : t -> Rig_amd_abi.Capability.t

(* [hold_sleeps f] makes each later {!val-sleep} that reads the word unmoved
   call [f ()] before the path's sleep, until the next [hold_sleeps]: a test
   holds one domain's sleep there while another domain's sleep takes the
   interrupt. [hold_sleeps ignore] holds none. Any domain may call it. *)
val hold_sleeps : (unit -> unit) -> unit

(* [renumber g v] makes [v] the value after [g]'s last one: the timeline word
   and the last value given become [v - 1]. [g] is idle: its word holds the
   last value it was given. Tests reach the values a long run reaches, such as
   those past 2^31 and 2^32, without making that many submissions.

   Raises [Invalid_argument] if [g] has stopped or is not idle, if [v - 1] is
   below its last value, or from a callback inside a lock ({!Lock.guarded}). *)
val renumber : t -> int -> unit

(* [ring g q] is [(n, size)]: the 32-bit words [g] placed on the ring of its
   queue [q] since it made the ring, and the ring's size in words. A word's
   place on the ring is its count modulo [size]. Tests check that their
   submissions wrapped a ring. While another domain submits, [n] may be an
   earlier count.

   Raises [Invalid_argument] if [g] has stopped, if it has no queue [q], or
   from a callback inside a lock ({!Lock.guarded}). *)
val ring : t -> string -> int * int

(* [segment g] is the bytes of [g]'s argument segment. Tests check that their
   submissions grew it.

   Raises [Invalid_argument] if [g] has stopped, or from a callback inside a
   lock ({!Lock.guarded}). *)
val segment : t -> int

(* [set_first_sizes ~compute ~copy ~segment] makes the first compute ring,
   copy ring and argument segment of a device made from then on [compute],
   [copy] and [segment] bytes, a ring no larger than the most its path makes,
   and is the sizes it replaces: [(16 MiB, 16 MiB, 2 MiB)] until a call. A
   test shrinks them so that small submissions reach the growths of rings and
   segment. A path that makes one queue of a kind, as SDMA 4 over PCI does
   for copies, cannot grow that kind's ring, and its most is the default
   first: a smaller first there makes room ask for a growth that faults, so
   a test leaves that ring at its default. Any domain may call it.

   Raises [Invalid_argument] if a size is not a power of two of at least
   4096 bytes. *)

val set_first_sizes :
  compute:int -> copy:int -> segment:int -> int * int * int

(* [path_capacity p] is the {!Rig.val-capacity} a device of the path [p]
   reports. *)
val path_capacity : 'm path -> Rig_edge.capacity option

(* [path_compute_units p] is the {!Rig.compute_units} a device of the path [p]
   states. *)
val path_compute_units : 'm path -> int

(* [stale_filter g w] makes the next filter word [g] places, a drain's or a
   measured launch's, [w], in place of the one its filter wave stores. A
   test makes [g] count another process's waves, as after a move of its
   VMID.

   Raises [Invalid_argument] if [g] has stopped or measures no counters, or
   from a callback inside a lock ({!Lock.guarded}). *)
val stale_filter : t -> int -> unit
