(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The driver of NVIDIA GPUs.

    A device of this library is one NVIDIA GPU. The GPU's resource manager
    (RM) is the part of NVIDIA's software that makes the GPU's objects, such
    as its channels, its memory and its address spaces, for its clients. A
    {e path} is a library that reaches the RM one way and gives this library
    what it reached, as a {!type-path}. [Rig_nv_nvidia] reaches it through
    NVIDIA's kernel driver, and [Rig_nv_pci] through the GPU's own system
    processor, with no kernel driver. Each path's opener calls {!make}.

    The device runs its work on two hardware {e channels}, one for compute and
    one for copies, and copies out of its memory on a third
    ({!section-copying}). A channel fetches 64-bit entries from its ring, the
    GPFIFO, in order, and runs the 32-bit words of the segment each entry
    names ({!Rig_nv_abi.Method}). rig hands the device a submission through
    the two C functions of [rig_nv.h], [rig_nv_room] and [rig_nv_submit].
    [rig_nv_submit] writes the submission's parts into the channels' rings
    and wakes the channels through the GPU's doorbell register, with stores
    to memory alone. Each submission ends with a release that writes its
    value into the timeline word.

    {v
    Rig.submit -> rig_nv_room, rig_nv_submit      C, stores only
                      |                |
                      v                v
              compute channel     copy channel    ring entries name words
                      |                |
                      +-- release v ---+
                              |
                              v
                        timeline word             read by Rig_nv.sleep
    v}

    A device lives from {!make}, which allocates its channels and their
    memory, until rig calls {!val-stop}, which frees the channels and asks
    the path to let go of the GPU. Between them rig submits, waits in
    {!sleep}, allocates and frees memory, and loads images.

    Any domain may call any function, at the same time as others, within
    the rules rig keeps for every driver ({!Rig_edge.Driver}). A C caller
    other than rig must call [rig_nv_room] before each [rig_nv_submit], with
    no other call of either on the device between them. A function that
    calls the RM returns the RM's refusal of its arguments as its result,
    [None] or [Error], and raises {!Fault} for any other failure;
    {!signaled} never raises it, and {!make} returns it as [Error]. A
    path's [free] that fails keeps the memory it was given, and the call
    that freed raises its {!Fault}, {!val-grow} also where it would answer
    [Short]. A call that fails for another reason reports that failure in
    the Fault's place. {!make} returns its own [Error], and {!val-grow}
    raises its own exception. {!val-stop} raises a [free]'s {!Fault} once it
    has stopped the device and given back every other memory. The memory an
    RM object names stays taken while the RM keeps the object, or while the
    path keeps the object's channel registered. A {!Fault} from the RM's
    [free] or the path's [unregister] passes on as a [free]'s does, but
    {!val-stop} drops it and asks the path to stop ({!section-faults}).

    The capability's [local] and the paths' openers, called from a callback
    inside a lock ([Rig]'s domains section), raise [Invalid_argument],
    having changed nothing ({!Rig_edge.section-drivers}). Locks nest in
    this order, and a take out of it raises [Invalid_argument], having
    taken nothing: an image's, which {!entry} and {!unload} hold; a device's
    local memory lock, which {!entry} and {!val-stop} hold; and a path's
    ({!Lock}).

    Compiled code finds the record its launch descriptors depend on under
    {!Rig_nv_abi.key}:
    {[
    let d = Result.get_ok (Rig.open_ (Rig_nv_nvidia.gpu 0)) in
    let g = Option.get (Rig.capability d Rig_nv_abi.key) in
    Printf.printf "%s, %d SMs\n" (Rig.arch d)
      (g.gpcs * g.tpcs_per_gpc * g.sms_per_tpc)
    ]}

    {!Rig_edge.section-calls} states how rig hands a driver work. *)

(** {1:driver Driver} *)

include Rig_edge.Driver

val capability : t -> Rig_nv_abi.Gpu.t
(** [capability g] is [g]'s GPU as compiled code sees it, which [g]'s facts
    declare ({!Rig_nv_abi.declare}). *)

(** {1:facts Facts}

    {t
      | Fact | Value |
      |------|-------|
      | [arch] | The multiprocessors' architecture, such as ["sm_89"]. |
      | [budget] | The path's {!field-budget}. |
      | [queues] | ["COMPUTE:0"] and ["COPY:0"] ({!section-submitting}). |
      | [copy_engine] | [Some 1], ["COPY:0"]. |
      | [completion] | [Store]: the channels' releases, or a submission's last launch, write the word. |
      | [waits] | [stores] and [hosts]. |
      | [may_block] | [false]: its C functions only store to memory. |
      | [hang_ms] | The path's {!field-hang_ms}. |
      | [maps_host] | [true] iff the path maps host memory. |
      | [host_addresses] | [false]: the host does not address [Device] memory. |
      | [alignment] | [4096]: each path allocates whole pages of 4 KiB. |
      | [cache_bytes] | The path's {!field-cache_bytes}. |
      | [compute_units] | The path's {!field-compute_units}, the enabled SMs. |
      | [capability] | {!val-capability} ({!Rig_nv_abi.declare}). |
      | [word] | The word [make] was given, mapped through the path. |
      | [bus] | The path's {!field-bus}. |
      | [capacity] | The path's {!field-budget} and {!field-available}. |
    }

    The device maps the 64 KiB of rig's array of words that holds its word
    through the path ({!field-map_host}), so that its channels write it. On a
    path that maps no host memory, or when the word [make] was given lies
    outside the array, the word is eight bytes of the device's own [Pinned]
    memory, which starts at the given word's value and which rig reads through
    {!signaled}. That word, in a page of the device's own, goes back when rig
    frees it ({!Rig_edge.type-facts}). The device's values start after that
    value. The word holds, as an unsigned 64-bit integer in the host's byte
    order, the last value [v] such that the work of every value up to [v] has
    completed. A channel writes it once its work has completed and that work's
    writes are visible to the system. A read returns the value
    before a release or the value after it. This assumes the copy engine writes
    a 64-bit release as one store. The capability's [local] grows the local
    memory the compute channel gives kernels ({!Rig_nv_abi.Gpu.t.local}). A
    growth takes effect at the next submission that uses the compute channel,
    after its waits and before its parts. After {!val-stop}, [local] returns
    [Error]. The record also holds the classes and counts the path read of the
    GPU, and the windows onto shared and local memory the device set on its
    compute channel. *)

(** {1:submitting Submitting}

    ["COMPUTE:0"] runs [Words] and [Launch] parts, and ["COPY:0"] runs
    [Words] and [Copy] parts. A part of [Words] is ring entries that
    compiled code wrote ({!Rig_nv_abi.Gpfifo.entry}).

    The device keeps device order and prefix order
    ({!Rig_edge.section-calls}), and the release of [v] waits for the work
    of [v] to complete, so two submissions never overlap on the GPU. An
    untimed submission whose parts all run on the compute channel and whose
    last part is a launch, of a value whose low 32 bits are not [0], has
    that launch release [v] as it completes, which follows every launch
    before it. Such a [v] has the high 32 bits of [v - 1], so the word goes
    from [v - 1] to [v] even if the launch writes the 64 bits in two stores,
    which NVIDIA does not rule out. A part
    starts once the parts before it on its queue have completed, and reads
    what they wrote. [Words] run on their queue's
    channel. A copy runs on either channel and keeps its place in its
    queue's order, even a copy of zero bytes. On ["COPY:0"] a copy part of
    rows runs as one multi-line launch of the copy engine for each
    [2{^32} - 1] rows, and a copy of one row, or of rows that hold more than
    2 GiB or lie [2{^32}] bytes or more apart, as one launch of one line for
    each 2 GiB of each row. A fill writes its byte by the copy engine's
    remap of a constant, which reads no memory: in components of four bytes
    from the first multiple of 4 of its address, 2 GiB a launch, and of one
    byte in the at most three bytes at each end. On sm_80, sm_86, sm_87 and
    sm_89, a copy or a fill of one row of at least 256 KiB within the
    device's own [Device] memory runs instead as a kernel of the driver on
    the compute channel.

    A wait names an aligned 64-bit word that the device's work addresses,
    and a value [w]. It holds the submission's work back until the word
    holds at least [w] in circular order ({!Rig_nv_abi.Method.acquire}),
    whoever wrote it.

    Each channel's ring holds 262,144 entries when {!make} allocates the
    channel. A [Words] part of [n] words takes [1 + n/2] of them, and none if
    [n] is [0]; launches and copies take none of their own. The driver's own
    words go into segments of the channel's segment ring, and each launch's
    descriptor and constant bank 0 into the compute channel's launch ring.
    [rig_nv_room] returns [RIG_GROW] for parts that exceed the segment ring, the
    launch ring or a channel's ring. The growth ({!val-grow}) makes each such
    segment or launch ring anew, of the least power of two of bytes, at least a
    page, that holds twice what the parts take, and the next submission that
    needs it starts on it. A {!Rig.free_cache}, or a reclamation for the
    device's budget from the second round ({!Rig.section-reclaim}), gives back
    the rings a growth made that no submission started on. Where the device has
    reached the work submitted before a ring last grew, it also puts that ring
    back to the 1 MiB one the device opened with, which stays until the device
    stops. The next submission starts on it, and one whose parts exceed it grows
    the ring again. A ring a growth made goes back, once a later growth, a
    {!Rig.free_cache} or such a reclamation replaced it, at the device's next
    growth, allocation or {!Rig.free_cache} after the device has reached the
    work of the submissions that used it.

    The RM fixes the entries of a channel's ring when it allocates the channel,
    so for parts that exceed a channel's ring the growth makes the device's two
    channels anew, in a new channel group, as {!make} does: each ring holds the
    least power of two of entries that holds twice what the parts take, at most
    [2{^31}], and no fewer than the newest channels'. Once a submission needs
    the new channels, every submission on the device waits until the device has
    reached every value submitted before it; the next then starts on them, and
    places there the words a new channel owes before its parts: the engines'
    binding, the windows and the local memory. The channels they replace go back
    at the device's next growth, allocation or {!Rig.free_cache}. A
    {!Rig.free_cache} or such a reclamation keeps the channels the device runs
    on, until a later growth replaces them or the device stops: channels with
    fewer entries would make the next submission wait until the device reached
    every value submitted before it. Where the path's RM frees objects, it gives
    back the channels a growth made that no submission started on, unless a
    submission waits to start on them. A growth that the path or the RM lacks
    memory or another resource for answers [Short] ({!Rig_edge.type-grown}), and
    the device keeps its channels. Where the path's RM frees no object
    ({!type-rm}'s [free] is [None]), the channels a growth replaces stay until
    the device stops. Each growth at least doubles a channel's ring, from
    262,144 entries to at most
    [2{^31}], so a device keeps at most 26 replaced sets: their rings, which
    take less than twice the largest of each channel, and the objects the RM
    made for each set's channels.

    The driver holds at most 32,768 values in flight, a number it chooses
    for its stamp ring and its marks of each channel's work: [rig_nv_room]
    returns [RIG_LATER] while that many values submitted are not reached.

    [rig_nv_room] returns [RIG_NEVER] for parts that take more than
    [2{^31} - 1] entries of a channel's ring, the most the ring holds: a
    channel holds the log2 of its ring's entries in 5 bits on each
    generation this driver runs. It returns it too for a part the device
    does not run:
    - a part that is no words, copy or launch;
    - a part on neither queue, a launch on ["COPY:0"], or a copy of one byte
      or more on ["COMPUTE:0"];
    - ring entries of an odd number of words;
    - an [after] index that is not below the part's own;
    - a launch whose grid or group has an axis of size [0] or exceeds
      {!Rig_nv_abi.Qmd.max_size}, whose group has more threads than
      {!Rig_nv_abi.Launch.max_threads}, or whose dynamic shared memory,
      rounded up to 128 bytes, exceeds {!Rig_nv_abi.Launch.dynamic_shared}.

    Launches, whose constant bank 0 {!entry} bounds, copies whose rows
    hold at most 2 GiB, with pitches and rows below [2{^32}], and fills of
    at most 2 GiB take no ring entry of their own, and the segment and
    launch rings grow to hold them. The driver's words for them close into
    an entry for each 4 MiB of segment, and a segment ring lies below
    [2{^40}], so their entries stay below the 262,144 a channel's ring holds
    from its open, and only memory bounds them. Words, and longer copies,
    take the entries their sizes take.

    A launch's constant bank 0 is its kernel's, of at most
    {!Rig_nv_abi.Launch.max_bank_bytes}: its first KiB holds the driver's
    parameters, and the kernel's own start where its compiler places them.
    A launch's bytes past those the kernel reads ({!Rig.Image.params}) are
    left out.

    [rig_nv_room] reads the word first, so [RIG_LATER] means that a value
    the device was given is not yet reached. [rig_nv_submit] never fails,
    since it only stores to memory, and returns [RIG_COMMITTED], since the
    channels run work as soon as they fetch it, and rig never asks the
    device to commit. A submission of no parts writes its value after its
    waits and every earlier value.

    For a value rig times, each channel the value's work enters writes a
    stamp of the GPU's timer after the value's waits, and the channel that
    releases the value writes one before the release
    ({!Rig_nv_abi.Method.release_stamp}). On COMPUTE a stamp waits for the
    channel's earlier work to complete. [rig_nv_settle], the [edge]'s
    [settle], or a later [rig_nv_submit] converts the earliest start and
    the end to the host's clock, as {!Rig_edge.section-calls} states for
    [settle]. A stamp of a completed value that the work never wrote makes
    the next [rig_nv_settle] fail, and so does a failed read of the GPU's
    timer in it. Either loses the device.

    A device measures the timer against the host's clock through the
    path's {!type-clock}, and converts a stamp along the line through its
    first measure, at open, and its latest, once they lie a second apart,
    and at the timer's nominal rate of a nanosecond a tick before. A
    measure takes the time of a host clock between two readings of it. A
    re-measure whose readings lie more than 10 µs apart is dropped, and the
    measure at open keeps the first of sixteen reads within 10 µs, or the
    narrowest, which the first re-measure within 10 µs replaces. A time is
    thus within half its measure's interval, 5 µs once a measure within the
    bound is taken, plus the line's rate error over the time since the
    latest measure, at most 62.5 ms. That rate error is at most 10 µs over
    the measures' distance, 10 ppm, and the timer's own until they are a
    second apart. Through NVIDIA's kernel driver ({!Source}) the driver
    takes the readings around its read of the timer's registers, and the
    device takes one more pair, to map the driver's clock to the host's.
    With {!Registers} the device reads the registers itself, at open only,
    and its times drift from the host's clock at the timer's rate error
    since open.

    A launch with dynamic shared memory runs in the multiprocessors'
    configuration of the most shared memory ({!Rig_nv_abi.Qmd.t.shared}). *)

(** {1:copying Copying out}

    A device copies out of its memory on a channel of its own, in a channel
    group of its own on its path's [out_engine], where the path names one,
    bounds no progress ([hang_ms] is [None]) and the RM makes the channel. Its
    [struct rig_driver] then holds [rig_nv_copy_out] and [rig_nv_copy_out_wait]
    of [rig_nv.h] ({!Rig_edge.section-calls}), and a copy out waits for none of
    the queues' work. Any other device copies out on its queues.

    The copy reads every write of the work the timeline word shows. A wait
    returns once the copy and every copy out started before it have completed
    and their bytes reach the host, or answers [RIG_FAILED] once the RM writes
    an error for the channel, which then copies nothing more. The first
    failure's message stays the device's. *)

(** {1:regions Memory}

    - [Device] memory is the GPU's, which the host does not address.
    - [Pinned] memory is host memory that the GPU reads and writes
      coherently with the host.
    - [Mapped] memory is the GPU's, which the host also addresses through
      the GPU's memory BAR, write-combined. The device makes it ([mapped]
      in {!Rig_edge.type-facts}) where its path declares its [Bar] memory
      write-combined ({!field-combines}) and has a flush word
      ({!field-flush}). {!val-flush} drains the calling thread's
      write-combining buffers with a full fence, then reads the flush word,
      whose read returns once the writes before it through the BAR have
      reached the GPU. Submissions flush nothing for it.

    {!val-alloc} returns [None] if the GPU or the host lacks the memory,
    and for [Mapped] memory where the device makes none or the BAR has no
    room. {!val-alloc} and {!val-map_host} raise [Invalid_argument] for
    fewer than one byte. The device itself holds [Pinned] memory for its
    rings and its word, and 1 MiB for the descriptors and constant banks of
    its launches, in the BAR where the BAR had room at {!make} and in
    [Pinned] memory otherwise.

    {!locate} returns the address of a region's first byte in the GPU's
    virtual address space ({!Rig_nv_abi.Gpu}). Its handle is the same
    address, and its host address is [None] for [Device] memory. Freeing a
    view ({!val-map_peer}) leaves the memory it maps and the other views in
    place. A view must be freed before the region it maps, as rig does
    ({!Rig_edge.Driver}): freeing that region first may give its memory or
    its addresses out again while the view still reaches them.

    {!peer} is [true] iff paths of one [key] opened both devices and this
    device's path reaches the other GPU's memory ([reaches] of
    {!type-path}), and {!val-map_peer} then maps it. Peer access between
    GPUs is untested. {!val-map_host} answers [Never] if the path maps no
    host memory, and the path's refusal of the pages otherwise
    ({!field-map_host}).

    {!val-dma} is the path's answer ({!field-dma}). Another function reads
    what a value's work wrote once the value is reached: a copy's release
    writes the word once the copy engine's earlier copies are complete
    ({!Rig_nv_abi.Method.copy_release}), and a compute release once its
    launches' writes are visible to the system. The device's later work
    reads what the function wrote once its writes are complete: a copy
    engine reads the memory itself, and each launch's descriptor invalidates
    the compute engine's data caches as the launch starts. *)

(** {1:images Images}

    An image is a cubin ({!Rig_nv_abi.Cubin}). {!val-image} returns
    [Place (n, lay)] for a cubin that {!Rig_nv_abi.Cubin.of_string} accepts,
    where [n] is its {!Rig_nv_abi.Cubin.size}, and [Error msg] otherwise.
    [lay r] relocates the cubin for the address of [r]. Every relocation
    must name a symbol the image defines, so CUDA's driver-supplied device
    functions, such as [__assertfail] and [vprintf], are unavailable: an
    image that refers to one is refused even if the kernel to launch never
    calls it. A device opened with [Rig_cuda.gpu] runs such images.

    The first submission on the compute channel after a [lay] invalidates
    the compute engine's instruction cache before its parts, since a cubin
    may load where another one's code was.

    {!entry} returns the address of the kernel's first instruction; the image
    starts there less the kernel's [code] offset
    ({!Rig_nv_abi.Cubin.type-kernel}). Its [params] are the kernel's
    [params_bytes], and its [threads] the launch's
    {!Rig_nv_abi.Launch.max_threads}. It sets the function up for launch
    ({!Rig_nv_abi.Launch.make}) and grows the compute channel's local memory to
    serve it ({!Rig_nv_abi.Gpu.t.local}). A {!Rig.free_cache} replaces the local
    memory with one that serves only the functions an image's {!entry} set up,
    until its {!unload}, and what {!Rig_nv_abi.Gpu.t.local} was asked for, or
    gives it back where there are none; where the GPU has no memory for the
    smaller one, the larger stays until a later {!Rig.free_cache}. A local
    memory another replaced goes back once the device has reached the work
    submitted before the replacement: at once, or at the device's next {!entry}
    that sets a function up, call of {!Rig_nv_abi.Gpu.t.local}, allocation or
    {!Rig.free_cache}. Every function's threads need at least the 576 bytes the
    driver reserves, so that much stays from the first function an image's
    {!entry} sets up until its {!unload}. It answers [No_memory n], having made
    nothing, if the GPU has no memory for the [n] bytes of that local memory,
    and raises [Invalid_argument] with the reason if the function takes more
    than a launch can, such as a constant bank 0 of more than 64 KiB. {!unload}
    frees the launch descriptors of the image's functions, and leaves its code
    region to rig. *)

(** {1:faults Faults and stopping}

    The RM stops a channel that faults, such as on a read its page tables
    refuse, and writes the error into the channel's notifier, a page of
    [Pinned] memory. The multiprocessors and the MMU report their own
    faults to the RM, and a path may learn of others ({!field-check}).

    {!sleep} reads the word and the notifiers every millisecond, and lets
    other domains run while it waits. As it starts to wait it asks the path
    for its report, and raises {!Fault} if the path has one. Once a notifier
    holds an error it asks the path and the RM for their reports, and raises
    {!Fault}. If the path has a report, {!Fault} carries it. Otherwise
    {!Fault} has a line for each distinct notifier error, by number and name,
    then one for each fault the multiprocessors or the MMU reported, or the
    RM's refusal to read them; an MMU line names the faulting address and
    access.

    While no notifier holds an error, a sleep asks only the path. The RM
    writes a channel's notifier when it stops the channel, when its GSP
    fails, and when it finds the GPU off the bus, and a sleep raises it. A
    GPU loss the RM has not found keeps the word still: where the path
    bounds progress ({!field-hang_ms}), rig loses the device with
    ["no progress for n ms"], and elsewhere the wait lasts until the program
    gives the device up ({!Rig.lose}). Work that completes after a fault
    raises nothing.

    A wait for work that runs long lasts until the work ends, unless the
    path bounds progress: rig then loses the device past that bound.

    {!val-stop} ignores its [fault]. It ends the path's registration of the
    channels ({!field-unregister}) and frees them, which makes the RM
    preempt their work, then asks the path to stop ({!field-stop}). If the
    path unregistered and the RM freed the channels, or the path returns
    [`Stopped], the word holds the last submitted value before {!val-stop}
    returns, and the memory the device holds itself goes back to the path.
    Otherwise the word reaches that value when the channels stop or finish,
    and that memory stays allocated for the life of the process. Regions rig
    allocated return as {!Rig_edge.Driver.val-stop} states, in both cases.

    Either way the stop frees the C state the device ran work with, its
    templates and the channels' records, which the channels never read. The
    edge that reads the word, 80 bytes, stays for the process.

    The RM ends the channels' work by preempting it, and stops a channel once it
    idles. With release 615.71.09 a channel group leaves the compute engine only
    once its kernel ends, so a kernel that runs holds off both up to the RM's
    timeout. Where the word is below the last submitted value, the stop
    therefore first keeps each group's channels from being scheduled again
    ({!field-disable}), then preempts the group, waiting at most 1 ms
    ({!field-preempt}), and resets the compute channel of each group whose
    preempt timed out ({!field-reset}): that group's kernel holds the compute
    engine, and the reset ends it at once. A group that waits, or whose kernel
    ends within the wait, leaves the engine and is not reset. It starts no other
    work, unless the RM refused to keep its channels off, as one that runs on
    the CPU does. A refused reset leaves the kernel to hold off the frees.
    Channels the stop kept off and does not free are scheduled again, and those
    the RM did not stop finish their work. On NVIDIA's kernel driver the reset's
    reason is [KILL_PROCESS] from release 610, for which the RM logs no error,
    and [DEFAULT] before it, for which the RM logs Xid 43 to the system's log,
    an error after which NVIDIA rates the GPU healthy. Over PCI the reason is
    [DEFAULT], since the GSP's release, 570.144, has no [KILL_PROCESS]: the GSP
    records Xid 43 in its own journal, which no system log receives. There the
    GSP's free of a group left on the runlist waits even when the group's work
    only waits, and the first steps spare that wait.

    Once the word shows the last value and {!val-stop} has returned, no work
    of the device writes it. A channel's release of a value follows its work,
    and the channels end their work with the last value's release. The stop
    raises the word itself only once the channels are freed or the path
    stopped them, or once both channels' notifiers hold an error: the RM
    stops a channel it reports an error for. A raised word would release the
    waits of a channel still running, whose own releases would then lower
    it, so with one channel stopped the word reaches the last value only as
    the other's work ends. *)

(** {1:paths Paths}

    A path reaches a GPU's RM, allocates the RM's device, subdevice and
    virtual address space for the GPU, reads what the device needs, and
    gives it all to {!make} as a {!type-path}. {!make} allocates everything
    else the device holds, its channels and their memory, through the
    path. What the driver does when a path or the RM refuses a call, such
    as a [stop] that answers [`Unknown], is untested. *)

type params =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
(** The type for the parameters of an RM call: bytes outside the OCaml heap,
    which the RM reads and writes in place. *)

val params : int -> params
(** [params n] is [n] zero bytes. *)

val get : params -> int * int -> int
(** [get p (at, n)] is the field of [n] bytes at byte [at] of [p], in the
    host's byte order, as the RM lays out its parameters: unsigned for 1, 2
    and 4 bytes, and for 8 the value [Int64.to_int] gives, its top bit
    dropped.

    Raises [Invalid_argument] if [n] is not 1, 2, 4 or 8, or if the field
    ends past [p]. *)

val set : params -> int * int -> int -> unit
(** [set p (at, n) x] writes the low [n] bytes of [x] to the field of [n]
    bytes at byte [at] of [p], as {!get} reads it.

    Raises [Invalid_argument] if [n] is not 1, 2, 4 or 8, or if the field
    ends past [p]. *)

type refusal =
  | Lacking of string
      (** The RM or the path lacks the memory or another resource the call
          takes, such as an RM that answered [NV_ERR_NO_MEMORY] or
          [NV_ERR_INSUFFICIENT_RESOURCES] (NVIDIA's [nvstatuscodes.h]), or a
          kernel that failed the call with [ENOMEM]. *)
  | Timed_out of string
      (** The RM's wait for the GPU reached its timeout ([NV_ERR_TIMEOUT]), such
          as a preempt's of a channel group whose kernel runs. *)
  | Refused of string  (** Any other refusal or failure. *)
(** The type for the RM's refusal of a call, with a message that names the
    call and the answer. *)

type rm = {
  release : int;
      (** The release of the RM's interface, such as [615], which sets the
          layout of parameters that changed between releases. *)
  client : int;  (** The client, which the device's objects descend from. *)
  alloc : parent:int -> int -> params option -> (int, refusal) result;
      (** [alloc ~parent cls p] is a new object of class [cls] under [parent],
          made with the parameters [p], or the RM's refusal. *)
  token : int -> (int, refusal) result;
      (** [token ch] is the work submit token of the channel [ch], the word a
          device stores at the path's {!field-doorbell} to wake it
          ([NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN]), or the RM's
          refusal. *)
  schedule : int -> params -> (unit, refusal) result;
      (** [schedule group p] schedules the channels of the channel group
          [group] as [p], an [NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS] of
          {!field-release}, says ([NVA06C_CTRL_CMD_GPFIFO_SCHEDULE]), or is the
          RM's refusal. *)
  promote : int -> params -> (unit, refusal) result;
      (** [promote group p] sets how many bytes a miss in the GPU's caches
          fetches from video memory for the channels of the channel group
          [group], as [p], an [NV0090_CTRL_PROGRAM_VIDMEM_PROMOTE_PARAMS],
          says ([NV0090_CTRL_CMD_PROGRAM_VIDMEM_PROMOTE], which the group
          hands to its graphics context), or is the RM's refusal. *)
  boost : int -> (unit, refusal) result;
      (** [boost subdevice] raises the clocks of the GPU of [subdevice] to
          their maximum, at CUDA's high priority, with no end
          ([NV2080_CTRL_CMD_PERF_BOOST] with the flags [_CMD_BOOST_TO_MAX],
          [_CUDA_YES] and [_CUDA_PRIORITY_HIGH], for
          [NV2080_CTRL_PERF_BOOST_DURATION_INFINITE]), or is the RM's
          refusal. *)
  sm_errors : int -> params -> (unit, refusal) result;
      (** [sm_errors debugger p] reads into [p], an
          [NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS], the errors of
          the multiprocessors [p] asks for, through the debugger object
          [debugger] ([NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES]), or is
          the RM's refusal. *)
  mmu_faults : int -> params -> (unit, refusal) result;
      (** [mmu_faults debugger p] reads into [p], an
          [NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS], the MMU's faults the
          debugger object [debugger] recorded
          ([NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO]), or is the RM's
          refusal. *)
  preempt : int -> params -> (unit, refusal) result;
      (** [preempt group p] takes the channels of the channel group [group] off
          the GPU's engines, waiting as [p], an [NVA06C_CTRL_PREEMPT_PARAMS],
          says, and gives them back to the runlist after the wait
          ([NVA06C_CTRL_CMD_PREEMPT]), or is the RM's refusal: [Timed_out] if
          the wait reached its timeout. *)
  disable : int -> params -> (unit, refusal) result;
      (** [disable subdevice p] keeps the channels [p], an
          [NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS], lists from being scheduled
          on the GPU of the subdevice [subdevice], or schedules them again, as
          [p] says ([NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS]), or is the RM's
          refusal. *)
  reset : int -> (unit, refusal) result;
      (** [reset ch] ends the work of the compute channel [ch] at once, and no
          other channel group's, whether or not [ch] holds the compute engine
          ([NV906F_CTRL_CMD_RESET_CHANNEL]), for a reason the path picks, or is
          the RM's refusal: [Refused] from a path that cannot reset channels
          ({!section-faults}). *)
  free : (parent:int -> int -> (unit, refusal) result) option;
      (** [Some f] if the RM frees objects before it stops, where [f ~parent
          obj] frees [obj] and every object under it, or is the RM's refusal;
          [None] if every object lives as long as the RM, so that a device
          keeps the channels a growth replaces until it stops
          ({!section-submitting}). *)
}
(** The type for a GPU's resource manager, as a path reaches it: its
    allocations, frees, and each command the driver sends, which the path
    answers as NVIDIA's RM does. Any domain may call its functions at any
    time. *)

type gpu = {
  channel_class : int;  (** The class of its channels. *)
  compute_class : int;  (** The class of its compute engine. *)
  copy_class : int;  (** The class of its copy engine. *)
  sm_version : int;
      (** The version of its multiprocessors, as the RM reports it
          ([NV2080_CTRL_GR_INFO_INDEX_SM_VERSION]), such as [0x809]. *)
  gpcs : int;  (** Its graphics processing clusters. *)
  tpcs_per_gpc : int;  (** The texture processing clusters of one. *)
  sms_per_tpc : int;  (** The streaming multiprocessors of one of those. *)
  warps_per_sm : int;  (** The most warps a multiprocessor runs concurrently. *)
}
(** The type for what a path reads of a GPU, from which {!make} builds its
    {!Rig_nv_abi.Gpu.t}. *)

type 'm memory = {
  address : int;
      (** The GPU address of its first byte. No byte of it lies from
          {!windows} to [2{^40}]. [Host] and [Bar] memory ({!type-place}),
          and host memory the path maps, lie below {!windows}, since the
          device's rings, descriptors and semaphores lie in such memory
          ({!Rig_nv_abi.Gpu}). A path may map host memory at a GPU address
          of its own, as the host's may lie higher. *)
  host : int option;
      (** The host address of its first byte, if the host addresses it. *)
  handle : int;  (** The RM's name for it, which channel allocations take. *)
  data : 'm;  (** The path's own data for it. *)
}
(** The type for memory a path gives a device. *)

(** The type for where a path places memory. *)
type place =
  | Gpu  (** The GPU's memory, which the host does not address. *)
  | Bar
      (** The GPU's memory, which the host also addresses through the GPU's
          memory BAR, with the caching of the path's mapping
          ({!field-combines}). *)
  | Host  (** Host memory that the GPU reads and writes coherently. *)

(** The type for how a device reads the GPU's timer, the clock of its
    stamps, against the host's clock ({!section-submitting}). *)
type clock =
  | Source of int
      (** The address of the path's [struct rig_nv_clock] ([rig_nv.h]),
          which the path keeps while a device may read it. A device reads
          it at open and again in [rig_nv_settle], at most every
          62.5 ms. *)
  | Registers of int
      (** The host address at which the GPU's BAR 0 is mapped, whose timer
          registers ([NV_PTIMER_TIME_0] and [_1]) a device reads at open
          only. *)

type 'm path = {
  key : 'm Type.Id.t;
      (** The path's key. Devices whose paths have one key are of one
          machine, and map each other's memory with [map_peer]. *)
  index : int;  (** The GPU's number ({!is_gpu}). *)
  rm : rm;  (** The GPU's RM. *)
  device : int;  (** The RM's device object of the GPU. *)
  subdevice : int;  (** Its subdevice object. *)
  vaspace : int;  (** The virtual address space the device's channels use. *)
  gpu : gpu;  (** The GPU's classes and counts. *)
  budget : int;
      (** The bytes of the GPU's memory from which the path allocates, for
          every process and for the RM: {!Rig.val-capacity}'s [total]. *)
  available : unit -> int;
      (** [available ()] is, of [budget], the bytes the path reports it would
          still give, to any process, at the call: {!Rig.val-capacity}'s
          [free]. It counts as held what the device's memory holds. It
          raises {!Fault} where the path cannot read it. *)
  granules : (int * int) list;
      (** The units in which [alloc] takes the GPU's memory, [Gpu] and [Bar],
          as {!Rig_edge.type-facts} states them. *)
  cache_bytes : int option;
      (** [Some n] with [n] the bytes of the GPU's L2 cache, its last level,
          as the RM states it, or [None] where the RM states none. *)
  compute_units : int option;
      (** [Some n] with [n] the GPU's enabled SMs, as the RM states them, or
          [None] where the RM states none. *)
  doorbell : int;
      (** The host address of the 4-byte register into which the device
          stores a channel's work submit token to wake the channel
          ([NVC361_NOTIFY_CHANNEL_PENDING]). *)
  flush : int option;
      (** [Some a] if the host address [a] is a 32-bit word of the GPU's
          [Bar] memory, whose read returns once the host's writes through
          the GPU's BAR before it reached the GPU. A device reads it before
          waking its channels while its launches lie in the BAR, and in
          {!val-flush}. [None] if the BAR had no room for it, and the device
          then places no memory in the BAR. The word must stay mapped until
          [stop] is called. *)
  combines : bool;
      (** Whether the path declares the host's mapping of [Bar] memory
          write-combined, as the kernel driver makes it whatever caching
          its caller asks for. The device does not check the declaration.
          It makes [Mapped] memory only where it is [true] and [flush] is
          [Some _]. *)
  alloc : place -> int -> 'm memory option;
      (** [alloc k n] is [n] new bytes placed at [k] at an address aligned
          to 4 KiB, or [None] if the GPU or the host lacks the memory, or,
          for [Bar] memory, the BAR lacks the room. The device asks [Gpu]
          for [Device] memory, [Host] for [Pinned] memory and [Bar] for
          [Mapped] memory. *)
  map_host : (int -> int -> 'm memory option Rig_edge.mapping) option;
      (** [Some map] if the GPU maps host memory: [map a n] maps the [n] bytes
          of host memory at [a] for the GPU and must answer [Maps (Some m)],
          or the path's refusal, [No_room] where it lacked the room it maps
          them in and [Never] otherwise ({!Rig_edge.type-mapping}). The path
          maps whole pages and
          keeps them mapped until every memory it gave over them is freed.
          [None] if the GPU maps no host memory. *)
  reaches : int -> bool;
      (** [reaches i] is [true] iff this GPU's work addresses the GPU memory of
          another GPU of this path's machine, GPU [i], numbered as [index]. *)
  map_peer : 'm memory -> 'm memory option Rig_edge.mapping;
      (** [map_peer m] maps for this GPU the memory [m] of another device of
          this path and must answer [Maps (Some _)], or its refusal: [Never]
          where this GPU cannot
          address it, [No_room] where it lacked the room to map it. *)
  free : 'm memory -> unit;
      (** [free m] gives back what [alloc], [map_host] or [map_peer] gave. *)
  bus : string option;
      (** The bus address of the GPU's PCI function on its machine. *)
  dma : 'm memory -> fn:string -> (Rig_edge.dma, string) result;
      (** [dma m ~fn] is how the function at [fn] reaches the memory [m] that
          [alloc] gave, as {!Rig_edge.Driver.val-dma} states, or [Error]
          with the path's reason. *)
  register : int -> (unit, string) result;
      (** [register c] makes the channel [c], which the device allocated under
          [device], ready to run, as the path requires. *)
  unregister : int -> (unit, string) result;
      (** [unregister c] gives back what [register c] took, before the device
          frees [c]. *)
  check : unit -> unit;
      (** [check ()] raises {!Fault} with the path's report of a fault of the
          GPU's work that the RM sent the path, or of the GPU's failure, such as
          a lost function. It must not wait for another process: {!sleep}
          calls it as each wait starts, so a sleep lasts past its [still_ms]
          by as long as [check] takes. A PCI path's [check] reads
          the GPU's configuration space, a round trip where the GPU is on
          another machine. *)
  hang_ms : int option;
      (** [Some n] where the path drives the GPU without a kernel driver:
          work whose timeline word has not moved for [n] milliseconds hung.
          [None] where a kernel driver owns the GPU. It is the [hang_ms] of
          the device's facts ({!Rig_edge.type-facts}). *)
  out_engine : int option;
      (** [Some e] with [e] the type of a copy engine the GPU schedules apart
          from its graphics engine, on a runlist of its own
          ([NV2080_ENGINE_TYPE_COPY(n)] of [cl2080_notification.h]), on which a
          device copies out ({!section-copying}); [None] if the path knows of
          none. *)
  clock : clock;
      (** How a device reads the GPU's timer against the host's clock. *)
  stop : unit -> [ `Stopped | `Unknown ];
      (** [stop ()] ends the path's hold of the GPU after the device has freed
          its channels. It must return [`Stopped] only once none of the
          device's work runs or can write memory outside the GPU, and
          [`Unknown] if some may. It takes no fault: no path keeps GPU state
          that a fault spoils for later opens, since NVIDIA's kernel driver
          recovers its GPUs itself and a GPU held over PCI is reset by its
          next open whatever ended its last. *)
}
(** The type for what a path gives a device. Each function must return the
    RM's refusal as its result and raise {!Fault} for any other failure, and
    must allow any domain to call it at the same time as others. It takes
    its locks, and its opener checks the thread's, as {!section-locks}
    states. After the device's {!val-stop}, the
    device calls only [free] and [reaches]. It keeps [free] until it has
    given back all the memory the path gave, and [reaches] for the life of
    the process. *)

(** {2:locks A path's locks}

    For a path's implementation. A path must take each lock it holds across
    OCaml code with {!Lock.protect}, which counts it among the locks its
    thread holds, so that a call from a callback inside it is refused as it
    starts ({!Rig_edge.section-drivers}). A path's lock comes last in the
    order of the module's preamble, and a path holds one of its locks at a
    time ({!Lock.protect}).

    {b Warning.} A path's opener's [make] and its public functions that may
    take a lock must run their whole body inside {!Lock.guarded}; one that
    does not may raise [Invalid_argument] from a lock it takes later, with
    what it changed before left changed, and a signal's handler may run
    anywhere in it. *)

module Lock : sig
  type t
  (** The type for a path's locks. *)

  val create : unit -> t
  (** [create ()] is a new lock. A thread may take it while it holds an
      image's lock or a device's local memory lock. *)

  val protect : t -> (unit -> 'a) -> 'a
  (** [protect l f] is [f ()] run holding [l], which it gives back as [f]
      returns or raises. A path holds one of its locks at a time.

      Raises [Invalid_argument], having taken nothing, if the calling thread
      holds a path's lock, [l] included. *)

  val try_protect : t -> (unit -> unit) -> bool
  (** [try_protect l f] is [true] once [f ()] ran as in {!protect}, or
      [false], having run nothing, if another thread holds [l] or the
      calling thread holds a path's lock. It never waits. *)

  val guarded : string -> (unit -> 'a) -> 'a
  (** [guarded fn f] is [f ()] run with the calling thread's signals blocked
      but inside the path's waits ({!Rig_edge.section-drivers}), except on
      Windows, where OCaml has no signal masks and it blocks none. It raises
      [Invalid_argument], naming [fn], having run nothing, if the calling
      thread holds a lock of rig's or of a driver's. A path calls it as
      {!section-locks} states. *)
end

val make : word:nativeint -> 'm path -> (t, string) result
(** [make ~word p] is the device of the GPU [p] reaches, whose timeline word
    is the 8 bytes at the host address [word] ({!Rig_edge.type-opener}).
    Under [p.device] it allocates a channel group with one context share,
    the two channels, whose rings {!section-submitting} sizes, and their
    memory, and asks the RM to run the GPU at its highest clocks. It asks
    the RM to have a miss in the GPU's caches fetch 128 bytes from video
    memory for the group's channels ([p.rm.promote]), where until set it
    fetches only the 32-byte sectors it names, as CUDA's context does once
    its [CU_LIMIT_MAX_L2_FETCH_GRANULARITY] is 128: a kernel that reads a few
    bytes of each of many rows in each iteration of a loop then misses a
    quarter as often, and a random scalar read from video memory moves four
    times the bytes. That is a hint: a refusal of it leaves the fetches at
    32 bytes and fails nothing.

    It then takes its first measure of the GPU's timer through [p.clock].

    [Error msg] if [p.rm.release] is none of [570], [580], [610], [615] and
    [620], if the RM refuses an object, if [p] lacks the memory, or if
    [p.clock] cannot read the timer. A failed [make] frees what it allocated, but an
    object the RM does not free, or a registration [p] does not end, and the
    memory either names, which the GPU may still read: [msg] then says what
    stays, after its reason, and a fault of that give-back. [p]'s own objects
    stay allocated, and another [make] may use them once this one has failed
    or its device has stopped. *)

val windows : int
(** [windows] is [2{^40} - 8 GiB], the first of the GPU addresses at which a
    device's kernels see their local and shared memory, which end at
    [2{^40}]. A path gives no memory there ({!type-memory}). *)

val is_gpu : vendor:int -> class_:int -> bool
(** [is_gpu ~vendor ~class_] is [true] iff a PCI function of vendor [vendor] and
    24-bit class code [class_] is an NVIDIA GPU: NVIDIA's vendor [0x10de] and a
    display controller, base class [0x03].

    Every path numbers a machine's NVIDIA GPUs [0], [1], … in bus order among
    such functions, whichever kernel driver holds each: GPU [i] of one path is
    GPU [i] of every other. *)

(**/**)

(* [rm t] is the RM of the path of [t], with the RM's device object of the GPU
   and what the path read of the GPU, for the suites that ask the RM for what
   no device does. Raises [Invalid_argument] once [t] stopped. *)
val rm : t -> rm * int * gpu
