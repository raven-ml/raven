(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Devices such as GPUs, and the order of the work they run.

    A {e device} holds memory and, unless it is an io device, runs work on
    it. The {!host} is this process's device. A driver's device, such as a
    GPU, runs the work its driver places on the device's queues, and a
    program opens it with the opener the driver supplies ({!open_}). An
    {e io device} holds memory that the host reads and writes through the
    calls of an io library, such as files ({!open_io}, {!Buffer.of_io}). A
    program uses the devices of another machine through that machine's host
    ({!section-machines}).

    Most programs need only {!open_}, {!Buffer} and {!Buffer.copy}. {!Image},
    {!Submission}, {!submit}, {!Local} and {!Buffer.section-taking} are for
    libraries that run compiled code, keep values per device or write
    results over their inputs.

    Work on a GPU runs asynchronously. The call that submits it returns before
    the work has run. So that the host can tell what has run, rig numbers the
    work submitted to a device with consecutive integers, in the order the
    device accepts it. These numbers are the {e values} of the device's
    {e timeline}. A value [v] is {e reached} once the work of every value up to
    [v] has completed. A {e point} is a device together with one of its values
    ({!Point}). Work or host access {e follows} other work when it starts after
    that work has completed, and so sees its writes. It follows a point when it
    starts after the point is reached.

    An {e allocation} is the memory that one call, such as {!Buffer.create},
    makes on a device. A {e buffer} is a range of bytes in an allocation, and
    a {e borrow} is a buffer on another device over the same allocation,
    without a copy ({!Buffer.borrow}). Each allocation records, for each
    device, the point of its last write and the point of its last use.
    These points are its {e stamps}.

    rig orders work and host access by the stamps of the memory they use
    ({!section-order}). Two pieces of work need an order only when they share
    memory, so the order lives with the memory and no submit names the work it
    follows. {!submit} returns the point of the work it runs, which host code
    waits for ({!Point.wait}). An allocation returns to its device some time
    after no buffer over it, and no array made of it, is reachable
    ({!section-reclaim}).

    A function may write its result over the memory of an argument it no
    longer needs, which is called {e donation}. A {e claim} records that
    something reads an allocation, so that a donation writes only memory
    that nothing else reads ({!section-claims}). A donor first {e takes}
    that memory, which succeeds only where nothing else claims it, so every
    buffer made over the memory until then is {e dead} from then on
    ({!Buffer.take}).

    A device is {e lost} when it can run no more work, for good, such as
    after a fault of its driver ({!section-loss}). Unless a function's doc
    says otherwise:
    {ul
    {- a call that takes a buffer raises [Invalid_argument] if the buffer is
       dead;}
    {- a call that uses a device or a buffer's memory raises {!Lost} where
       {!section-loss_memory} says;}
    {- a call that allocates raises {!Out_of_memory} if its device cannot
       provide the bytes ({!section-reclaim});}
    {- a call may be made from any domain, concurrently with any other,
       and one that may take a lock raises [Invalid_argument], having done
       nothing, when it is made inside a lock ({!section-domains}).}}

    A call said to allocate nothing allocates nothing in native code. In
    bytecode it may allocate a few words of its own on the OCaml heap.

    This copies five bytes to a device and back. The blit back reads [dev],
    so it follows the blit that wrote it.
    {[
      let d = Result.get_ok (Rig.open_ opener) in
      let dev = Rig.Buffer.create d 5 in
      Rig.Buffer.blit_from_string "hello" 0 dev 0 5;
      let b = Bytes.create 5 in
      Rig.Buffer.blit_to_bytes dev 0 b 0 5
    ]}

    The sections below state every rule. {!section-timeline}, {!section-order}
    and {!section-domains} say how work is ordered, {!section-loss} what a lost
    device leaves, {!section-reclaim} when memory returns, and {!section-claims}
    when a donor may write. A driver implements {!Rig_edge}. *)

(** {1:devices Devices}

    A machine has at most one open device per name. *)

type t
(** The type for devices. *)

val host : t
(** [host] is this process's device, named ["CPU"]. Its memory is the
    process's memory, and its work is the process's own code: host access,
    and launches of code it links, which run on its cores
    ({!section-host_code}). *)

(** {2:opening Opening and closing}

    An open returns [Error why] when the device cannot be opened, and raises
    [Invalid_argument] when it is misused. Every open is [Error], before
    anything else, after the process has failed, with the reason given to
    {!fail}, and when the machine's host ({!section-machines}) is lost or
    closed, with what that host's {!Lost} prints. Otherwise an open of a lost
    device's name ends that device as {!close} does: it runs the device's owed
    stop and moves its collected memory, and may raise what either raises
    ({!section-stops}). It is [Error] while the driver's stop
    ({!Rig_edge.Driver.val-stop}) has not returned. Every open is [Error] while
    65,535 devices hold every device slot: an open that finds every device slot
    held first runs a collection and returns the memory collected on every
    device ({!section-reclaim}), then takes one that this freed.

    A device holds a {e device slot} of the process's 65,535, a bound that comes
    from a point fitting an OCaml int ({!Point}). It holds its device slot while
    it is open, while memory of it or a value its submissions keep remains to
    return, and while it is lost and has not stopped ({!section-stops}). A
    device that never stops, the process's first {!failure}, a device whose
    timeline passed 2{^ 46} and one whose memory an asynchronous exception
    leaked ({!section-errors}) hold theirs for the rest of the process. A device
    that opens takes a free device slot, and its values go on past every value
    the slot's earlier devices were given, so the number of opens a process
    makes has no bound. Each open still costs what its driver keeps for the
    process, as the driver's documentation states. The GPU drivers keep a few
    dozen bytes of C state per open. A device whose driver declares [maps_host]
    ({!Rig_edge.type-facts}) reads the timeline words its queue waits on
    ({!section-timeline}) through one mapping, made at its first such wait and
    kept until it stops. Another device, or a wait on a timeline word of its
    driver's own ({!Rig_edge.type-opener}), takes a borrow of the word instead,
    and keeps one for each device slot it waits on, of the slot's device it
    waited on last. A timeline word of a driver's own goes back once its device
    has left its device slot and those borrows are collected, as other memory
    does ({!section-reclaim}). A device lost before it reached every value it
    was given leaves its device slot too, and keeps its record for the rest of
    the process, which its dropped points raise {!Lost} with.

    An exception raised inside an open, by the opener's [make] or
    asynchronously ({!section-errors}), is raised again. The name is then
    unopened, or open with the device the open made, which the next open
    returns. A handle that [make] returned and that no device holds is
    stopped once ({!Rig_edge.Driver.val-stop}). *)

val open_ : ?machine:t -> 'a Rig_edge.opener -> (t, string) result
(** [open_ ~machine o] is the open device named [o.name] on [machine]'s
    machine (defaults to this machine). If none is open there, [o.make ()]
    opens one. It is [Error why] if [o.make ()] is [Error why]. It is
    [Error ("NAME: " ^ reason)] if reading the new device's facts
    ({!Rig_edge.type-facts}) raises its driver's [Fault reason].

    Raises [Invalid_argument] if the device open under that name is another
    driver's, if the facts break a rule of {!Rig_edge.type-facts}, or if
    called on the thread that runs an open of that name, from the opener's
    [make] or a callback inside that open ({!section-domains}). *)

val open_io : ?machine:t -> string -> (t, string) result
(** [open_io ~machine name] is the open io device named [name] on
    [machine]'s machine (defaults to this machine), or a new one if none is
    open there: two opens of one name, by any io libraries, answer the same
    device. An io device runs no work and makes no memory. Its memory is the
    regions that io libraries give it ({!Buffer.of_io}), each with its
    library's functions. It is [Error why] where {!open_} is.

    Raises [Invalid_argument] if a driver's device is open under [name], or
    if called on the thread that runs an open of that name, from a callback
    inside that open ({!section-domains}). *)

val software : string -> (t, string) result
(** [software name] is {!open_} of the {e software device} named [name] on this
    machine. A software device's memory is its own, in host memory that this
    process addresses. Its work is this process's code, and it has a timeline of
    its own. It runs C calls, copies, and launches of the code it links as
    {!host} does ({!section-host_code}), each before {!submit} returns, and
    states their times to a profile ({!Profile}). It serves a program that
    places work on several devices of a machine without a GPU. It is [Error why]
    where {!open_} is.

    Raises as {!open_} does. *)

val close : t -> unit
(** [close d] waits for the work submitted on [d] before the call, then loses
    [d] with the reason ["closed"] and returns once its driver's stop
    ({!Rig_edge.Driver.val-stop}) has returned, which may be before [d] has
    stopped ({!section-stops}). From then on, uses of [d] raise {!Lost}. Its
    memory and its mappings of other memory return as {!section-stops} states.
    Work that another domain submits on [d] during the close may be lost with
    [d]. Every caller that opens [d]'s name shares [d] ({!open_}), so [close]
    ends it for all of them. The code that owns the process's use of [d], such
    as a program's main function, closes it. A library must leave open a device
    it shares.
    - On another machine's host ({!host_of}), lost or not, [close] first closes
      every device of that machine, including those still opening, and opens on
      that machine are [Error] from then on.
    - On any other lost [d], [close] runs its owed stop, or waits for the close
      or open that runs it ({!section-stops}).
    - An io device runs no work, so [close] waits only for its library's calls
      in flight, such as a read of a file ({!Rig_edge.Io}).
    - A close that an exception cut short, such as [Sys.Break], or one of [d]'s
      driver in its stop or in a free, finishes when [close] is called again, at
      an open of [d]'s name that ends [d], or at a close of its machine's host.

    Raises [Invalid_argument], leaving [d] as it was, if [d] is {!host}, if
    [d] is a machine's host and the call runs on the thread of an open on
    that machine, from its opener's [make] or a callback inside it
    ({!section-domains}), or, whatever [d], if the call runs inside a driver
    call ({!section-domains}): a close of that call's device would wait for
    it, and {!lose} ends a device from there. *)

(** {2:properties Properties}

    A device's properties are set when it opens, and keep their values once it
    is lost. A device's properties, timeline and reason live as long as the
    program holds the device. Its points name it until a later device takes its
    device slot ({!Point.val-device}), and answer {!Point.wait} and
    {!Point.reached} for good. Its driver's stop releases what the device needs
    only to run work, such as its queues, and once its work has ended rig gives
    back its mappings of other devices' timeline words and memory. *)

val name : t -> string
(** [name d] is [d]'s name for people: its opener's [name], with
    ["@MACHINE"] appended for a device of another machine. *)

val equal : t -> t -> bool
(** [equal d d'] is [d == d']: each device is one value for the life of the
    process. A reopened name is another device ({!section-loss}). *)

val pp : Format.formatter -> t -> unit
(** [pp] formats a device's {!val-name}. *)

val bus : t -> string option
(** [bus d] is the bus address of [d]'s PCI function on its machine, such as
    ["0000:03:00.0"], as its driver states it ({!Rig_edge.type-facts}), or
    [None] for a device that has none: {!host}, a software device, an io
    device, a Metal device and a device of another machine. *)

val computes : t -> bool
(** [computes d] is [true] iff [d] runs work, as every device but an io
    device does. *)

val runs_on_host : t -> bool
(** [runs_on_host d] is [true] iff [d]'s work is this process's code, which
    holds for {!host} and a {!software} device. The host computes on such a
    device's memory as on its own. *)

(** The type for the kinds of a device's memory that {!Buffer.create} allocates.
*)
type memory = Rig_edge.memory =
  | Device
      (** The device's own memory, which counts in the device's {!budget}. *)
  | Pinned
      (** Page-locked host memory that the device's driver allocates for the
          device, which both the device's work and the host address, with no
          flush needed between them. Which {!budget} it counts in is stated in
          {!section-reclaim}. A device whose memory the host addresses, such as
          {!host}, a {!software} device or a Metal device, has none
          ({!Buffer.create}). Host memory reaches a device through
          {!Buffer.borrow}. *)
  | Mapped
      (** The device's own memory, which counts in the device's {!budget} and
          which the host writes through a write-combined window, such as a GPU's
          memory BAR, so that work reads the bytes at the device's speed with no
          copy on its queues. The host stores into the window only inside rig's
          calls: {!Buffer.write}, {!Buffer.blit_from_string}, the fills, and
          copies from memory the host addresses ({!Buffer.section-copying}).
          Before it returns, each flushes the stores the calling thread made in
          the window during the call, so the work of every submission after it,
          on any device, sees the bytes; other threads must not write through
          the array {!Buffer.write} gives. A {!close} of the device waits for
          these calls. Elsewhere the host does not address it: {!Buffer.read}
          refuses it, its {!Buffer.borrow} on {!host} is [None], and a copy out
          of it runs on a copy engine, as one out of [Device] memory does. On a
          device whose memory the host addresses, it is the device's [Device]
          memory. {!Buffer.create} raises [Invalid_argument] on a device that
          has none ({!offers}), and {!Out_of_memory} where the window or the
          budget has no room for it once reclamation ran ({!section-reclaim}).
      *)

val offers : t -> memory -> bool
(** [offers d k] is [true] iff {!Buffer.create}[ ~memory:k d n] makes [d]'s
    memory of the kind [k] for [n > 0]; where it is [false], that call raises
    [Invalid_argument].
    - [Device] memory: every device but an io device, which makes none
      ({!Buffer.of_io}).
    - [Pinned] memory: a device whose memory the host does not address, which
      excludes {!host}, a {!software} device, a Metal device and a driver's
      device whose driver declares [host_addresses] ({!Rig_edge.type-facts}),
      and is not an io device.
    - [Mapped] memory: a device whose memory the host addresses, where it is the
      device's own memory, and a driver's device whose driver makes it ([mapped]
      in {!Rig_edge.type-facts}), such as an NVIDIA GPU through its kernel
      driver.

    It answers from what [d]'s driver stated at its open, also once [d] is lost.
*)

val alignment : t -> int
(** [alignment d] is the power of two that the first byte of every non-empty
    buffer {!Buffer.create} makes on [d] starts on, whatever its kind and
    size, as [d]'s driver states it from its allocator
    ({!Rig_edge.type-facts}): [16] for {!host}, [64] for a {!software}
    device and [1] for an io device. {!Buffer.create} starts a host buffer
    of 128 bytes or more on 128 bytes or a page, multiples of this alignment
    that hold for those sizes only. For a device of another machine, it is
    that machine's device's. *)

val granules : t -> (int * int) list
(** [granules d] is the units in which [d]'s driver takes [d]'s own memory,
    the memory that counts in [d]'s budget, as it states them
    ({!Rig_edge.type-facts}): pairs [(from, unit)] by increasing [from], the
    first's [0]. A buffer of [n] bytes takes a whole number of the [unit] of
    the last pair whose [from] is at most [n], and counts so in {!allocated}:
    [[(0, 65536); (2097152, 2097152)]] for an NVIDIA GPU through its kernel
    driver, whose RM takes video memory in 64 KiB below 2 MiB and in 2 MiB
    from there. [[(0, 4)]] states no unit beyond the {!word}: {!host}, whose
    budget counts the host's memory, an io device and a {!software}
    device. For a device of another machine, it is that machine's
    device's. *)

val cache_bytes : t -> int option
(** [cache_bytes d] is [Some n] with [n] the bytes of [d]'s last-level cache,
    the cache farthest from its compute units through which its work's memory
    accesses pass, as [d]'s driver states it at open ({!Rig_edge.type-facts}),
    and [None] where its driver does not know it. A memory-side cache behind
    that one, such as AMD's Infinity Cache behind its L2, counts with it: [n]
    is their sum. It is a fact of the physical part: two devices of one
    {!arch} may state different sizes, so it suits what runs, such as sizing
    a buffer whose reads evict the caches before a timed run. For {!host} and
    a {!software} device, it is the largest cache of the host's processor as
    the system states it, [None] where it states none; for an io device,
    [None]; for a device of another machine, that machine's device's. A
    driver's module states what its devices give. *)

val compute_units : t -> int option
(** [compute_units d] is [Some n] with [n] the number of [d]'s compute units,
    and [None] where its driver does not know it. A launch's groups are spread
    over a device's compute units: each group runs whole on one unit, and the
    units run groups in parallel. A unit is the part of the device that holds a
    whole group, whatever the code. A driver's device states [n] at open
    ({!Rig_edge.type-facts}), and its driver's module names the unit. For
    {!host} and a {!software} device, a unit is a thread a launch runs on, and a
    launch of [g] groups runs on at most [min n g] threads
    ({!section-host_launches}). [n] is then the host's performance cores
    ({!Rig_pool.performance_cores}). For an io device, which runs no work, it is
    [None]; for a device of another machine, that machine's device's. *)

val capability : t -> 'a Type.Id.t -> 'a option
(** [capability d k] is the record that [d]'s driver declares under [k]
    ({!Rig_edge.type-capability}), filled when [d] opened, or [None] if it
    declares none under [k]. *)

(** {3:arches Arches}

    A device's {e arch} names the code its processor runs. A driver's device's
    arch is the processor as its driver names it, such as ["gfx1100"], ["sm_89"]
    or ["Apple7"]. A {!software} device's is the host's, an io device's is [""],
    and a device of another machine has that machine's.

    A host's arch is a {e level} of its instruction set, followed by each
    {e feature} past that level that rig reads and the processor has, each after
    a [+], in lexicographic order. A feature that includes another is stated
    with it. A host runs the code of each arch of its instruction set whose
    level is at most its own and whose features are among its own. For a device
    of any other arch, rig answers for the code of that arch alone
    ({!runs_arch}). Its driver may load more ({!Image.load}), as AMD's loads on
    a ["gfx1201"] a code object for the generic processor ["gfx12-generic"].
    - On x86-64 the level is the highest of the x86-64 psABI whose features the
      processor has and whose registers the system enables (XCR0): ["x86-64"],
      ["x86-64-v2"], ["x86-64-v3"] or ["x86-64-v4"], each running the code of
      those below it. The features are the dot products of bytes and 16-bit
      integers, each stated from the level whose registers it takes: [avxvnni]
      (AVX-VNNI) from ["x86-64-v3"] and [avx512vnni] (AVX512_VNNI) from
      ["x86-64-v4"]. An Arrow Lake is ["x86-64-v3+avxvnni"].
    - On arm64 the level is ["arm64"], the base architecture with floating point
      and Advanced SIMD. The one feature is [fp16], half-precision arithmetic in
      both (FEAT_FP16), which rig reads from macOS's [hw.optional.arm.FEAT_FP16]
      alone. An M1 is ["arm64+fp16"], and an arm64 host of another system is
      ["arm64"].
    - On riscv64 the level is ["riscv64"], RV64GC. The features are the
      extensions that every processor of the host has, as Linux states them
      through [riscv_hwprobe] (from Linux 6.4, and [v] from 6.5), under their
      names in the ISA manual: the vectors [v] (V 1.0), where the process may
      use them, the address and bit operations [zba] and [zbb], and half
      precision, converted ([zfhmin], [zvfhmin]) or computed ([zfh], [zvfh]),
      the [zv] ones only with [v]. Past the 128 bits that [v] gives a vector
      register at least, the host has each of [zvl256b], [zvl512b] and so on, by
      doubling, up to the bits its registers hold:
      ["riscv64+v+zba+zbb+zfh+zfhmin+zvfh+zvfhmin+zvl256b"]. A riscv64 host of
      another system than Linux is ["riscv64"].
    - On another instruction set that rig knows, the arch is the set's name as
      Linux's [uname] gives it, with no level or features: ["ppc64le"],
      ["ppc64"], ["s390x"] or ["loongarch64"]. On one it does not know, the arch
      is [""].

    The x86-64 psABI,
    {{:https://gitlab.com/x86-psABIs/x86-64-ABI}System V Application Binary
     Interface, AMD64 Architecture Processor Supplement}, §3.1.1, table
    "Micro-Architecture Levels". Intel's SDM, vol. 1, §14.3.2 and §15.4, for the
    features past them. The
    {{:https://github.com/ARM-software/acle}Arm C Language Extensions},
    "Function Multi Versioning", which names FEAT_FP16 [fp16] and writes
    features in lexicographic order. The
    {{:https://github.com/riscv/riscv-isa-manual}RISC-V Instruction Set Manual},
    vol. 1, for its extensions. *)

val arch : t -> string
(** [arch d] is [d]'s arch ({!section-arches}). *)

val instruction_set : t -> string
(** [instruction_set d] is the instruction set of [d]'s {!arch}: ["x86_64"] for
    an x86-64 arch, ["arm64"] for an arm64 arch, ["riscv64"] for a riscv64 arch,
    and the arch itself for any other. *)

val runs_arch : arch:string -> string -> bool
(** [runs_arch ~arch code] is [true] iff [code] is [arch], or both are hosts'
    arches and a host of arch [arch] runs code compiled for [code]
    ({!section-arches}). *)

(** {2:machines Machines}

    A {e machine} is a host and the devices it drives. A library that uses
    another computer opens that machine's host with {!open_host}, then the
    machine's devices with {!open_}'s [machine]. A library must give each
    machine it connects to a name of its own for the life of the process,
    and treat a second connection to one address as another machine.
    [Rig_remote] runs jobs over the devices of several machines, and states
    how a job fails. *)

val open_host : machine:string -> 'a Rig_edge.opener -> (t, string) result
(** [open_host ~machine o] is {!open_} of the host of the machine named
    [machine], a driver's device of that machine that runs submissions and
    loads the code its driver takes. A machine has one host for its life, so
    [open_host] of a machine whose host is lost or closed is [Error].

    Raises [Invalid_argument] as {!open_}, or if [machine] has a host of
    another name that is still opening, or open and not lost. *)

val host_of : t -> t
(** [host_of d] is the host of [d]'s machine: {!host} for this machine's
    devices, and the device {!open_host} opened for another machine's. A
    host is its own host. The loss of another machine's host loses none of
    its devices. *)

val reaches : t -> t -> bool
(** [reaches d d'] is [true] iff [d]'s work can address [d']'s own memory
    ({!Device}) through a borrow on [d] ({!Buffer.borrow}). A compiler that
    places copies asks it before any buffer exists.
    - A device reaches its own memory.
    - {!host} reaches the memory of a {!software} device, and of a driver's
      device whose driver declares [host_addresses] ({!Rig_edge.type-facts}).
    - Every other device whose driver declares [maps_host], as a software
      device's does, reaches {!host}'s memory and every software device's
      memory.
    - Every other device reaches the memory of another device of its own driver
      that it maps ({!Rig_edge.Driver.peer}).
    - Devices of different machines never reach each other. An io device and any
      other device never reach each other.

    Another machine's host is a driver's device of that machine, and these rules
    hold for it there. *)

(** {1:timeline Timelines}

    {!submit} assigns the values of a device's timeline, and so do the copies
    and fills of {!Buffer.section-copying} and {!Image.load} for the work the
    device runs, and {!Buffer.submit_copy} and {!Buffer.submit_fill} on {!host}
    for a copy or fill the host makes, in the order the device accepts the work,
    whichever domain submits it. The device's {e submitted} value is the last
    value assigned on its timeline ({!submitted}). A device reports the values
    it has reached ({!signaled}) in its {e timeline word}, eight bytes of memory
    that hold the last value it reported and that other devices' queues may wait
    on ({!Rig_edge}). A lost device may report more ({!section-loss}).

    A driver may hold submitted work until it is {e committed}, released by
    the driver to the device, and a device runs only committed work. Every
    wait for a point, on the host or in another device's queue, first
    commits the work it waits for. A driver also commits on its own at least
    once every [k] values, where [k] is a constant of the driver's that its
    interface states, such as 256 for Metal ({!Rig_edge.section-calls}). rig
    does not read [k]. A device so reports each value at most [k] values
    late while work is submitted, and a program never commits by hand.
    {!signaled} commits nothing, so the last values submitted may stay
    unreported until a wait or {!Point.reached} commits them. *)

(** Points on timelines.

    A point is an immediate value, so storing one in an array or a record
    allocates nothing. *)
module Point : sig
  type device := t

  type t [@@immediate]
  (** The type for points. *)

  val device : t -> device option
  (** [device p] is [Some d], [p]'s device [d], until [d] has stopped and a
      later device took its device slot ({!section-opening}), and [None] from
      then on. It is [None] from the start for the point {!submitted} gives
      on a device with no work submitted. *)

  val value : t -> int
  (** [value p] is [p]'s value, above the value its device's timeline
      started after ({!Rig.submitted}), or [0] for the point {!submitted}
      gives on a device with no work submitted. *)

  val wait : t -> unit
  (** [wait p] returns once [p]'s device has reached [p]'s value. It commits the
      device's work up to that value, then blocks however long that work runs,
      unless the device has a hang bound ({!section-hangs}). On a device that
      reports its values in groups ({!Rig_edge}), it also waits for the later
      values of [p]'s value's group submitted before the wait: on Metal, the
      rest of its command buffer, at most 255 values, which [Rig_metal] states
      when it ends. While it blocks it releases the domain lock
      ({!section-domains}). It returns at once for a point its device reached
      before a loss, whatever device its device slot holds now.

      Raises {!Lost} if the device was lost before it reached [p]'s value,
      or is lost during the wait before it does. *)

  val reached : t -> bool
  (** [reached p] is [true] iff [p]'s device has reached [p]'s value, as {!wait}
      would find it, also once a later device took [p]'s device slot. Otherwise
      it commits the device's work as {!wait} does, so a loop on it ends once
      that work runs. The commit waits for no work. It waits up to 200 ms for
      another submit or commit on the device, and blocks while a driver that
      declares [may_block] commits.

      Raises {!Lost} if the device was lost before it reached [p]'s value. *)

  val wait_for : ns:int -> t -> bool
  (** [wait_for ~ns p] waits as {!wait} does, for at most [ns] nanoseconds,
      in rounds that each look at [p]'s value, then at the clock. It is the
      last round's answer: [true] if that round found [p]'s device had
      reached [p]'s value, also once [ns] passed, and [false] if it found
      the value unreached and [ns] passed. [false] loses nothing, and the
      work runs on. An [ns] past the clock's range waits as {!wait} does.
      [false] comes no sooner than [ns] after the call, and an answer comes
      at most one round of the wait after [ns]: its commit, which waits up
      to 200 ms for another submit or commit on the device and blocks while
      a driver that declares [may_block] commits ({!reached}), its look for
      faults of the devices whose work the device's queue waits for
      ({!section-hangs}), and one sleep of the device's driver. With
      [ns <= 0] it answers as {!reached} does.

      Raises {!Lost} as {!wait} does, and [Invalid_argument] inside a lock
      ({!section-domains}), whatever [ns]. *)

  val submitted : device -> t
  (** [submitted d] is the point of the last value submitted on [d]
      ({!Rig.submitted}). It is reached once all the work submitted on [d]
      before the call is done, at once on {!host}, whose work is done when its
      submit returns. For a device with no work submitted since it opened, also
      one that took the device slot of a lost device, it is a point whose
      {!val-device} is [None], reached at once. *)

  val pp : Format.formatter -> t -> unit
  (** [pp] formats a point as [NAME:v], or [ended:v] once {!val-device} is
      [None]. *)
end

val submitted : t -> int
(** [submitted d] is the last value assigned on [d]'s timeline
    ({!section-timeline}), or, before any, the value [d]'s timeline started
    after: [0] for a device that took a device slot no device took before, and
    the last value the slot's earlier device was given otherwise. It never
    decreases. *)

val signaled : t -> int
(** [signaled d] is the last value [d] has reported. While [d] is live,
    [d] has reached it, and the writes of the work up to it are visible to
    the host. On a lost [d] it may move on to dropped values
    ({!section-loss}). It commits no work and waits for no work
    ({!section-timeline}). *)

(** {1:order Order}

    Follows is transitive. These rules say which work and host code follow
    which:
    + {e Device order.} On one device, the work of value [v] follows the work of
      every value below [v], on every queue.
    + {e Parts.} Within a submission, a part follows each earlier part that may
      share memory with it, where one of the two writes. {!Submission}'s
      preamble says which parts may share memory, and {!Rig_edge.type-queue}
      which queue each runs on. A {!Submission.words} part, whose effect rig
      cannot see, also follows every earlier part, and a later part on its queue
      follows it. Launches that {!Submission.at_once} states independent do not
      follow one another. Parts that need no order may run concurrently.
    + {e Memory.} Work that reads an allocation follows every device's last
      write of it. Work that writes it follows every use of it, by any device.
    + {e Host access.} Host code after {!Point.wait}[ p], or after
      {!Point.reached}[ p] answers [true], follows [p]'s work. {!Buffer.read}'s
      function follows every device's last write of the buffer's memory, and
      {!Buffer.write}'s every use of it, as host code after
      {!Buffer.wait}[ b Read] or [b Read_write] does. {!Buffer.submit_copy},
      {!Buffer.copy}, {!Buffer.blit_to_bytes}, {!Buffer.blit_from_string},
      {!Buffer.submit_fill} and {!Buffer.fill} order their work the same way, as
      work that reads the buffer they copy from and writes the buffer they
      write.
    + {e Submits.} Work follows the host code that the program orders before the
      call that submits it. So work submitted after {!Point.wait}[ p] returns
      follows [p]'s work, and work submitted after a host write to memory that
      its device addresses sees the write. For another GPU's memory that the
      device addresses through a borrow, the last rests on peer access between
      GPUs, whose status each driver's interface states.

    Rule 3 works through each allocation's stamps. Once {!submit} has
    assigned its value [v] on [d], it hands the work to [d]'s driver and adds
    [(d, v)] to the stamps of every allocation the work uses, also when the
    driver fails to take the work and [d] is lost. A copy that a device runs
    does the same. Work on {!host} is done when its submit returns, so it
    adds no point. A later access reads the stamps of the memory it uses and
    follows the points they name, and a submit may wait for one on the host
    ({!section-submits}).

    Work through an {!Submission.unordered} ref is the one exception to rule 3.
    It follows no other work on the allocation beyond its device's order, and no
    later work or host access follows it. The program orders it against work
    that runs at the same time with atomics on flags that both read. To make
    later work follow it, the program submits on its device, after it, a
    submission with no parts that fixes the buffer as [Read_write]
    ({!Submission.make}): rule 1 puts that submission after the work, and rule 3
    puts every later access after that submission.

    Two pieces of work on two devices that share no memory have no order. A
    program that needs one waits for the first work's point, then submits the
    second (rules 4 and 5).

    An access follows the points that the stamps hold when it reads them, so the
    stamps order two calls only where the program orders the calls themselves.
    If two domains concurrently submit work on two devices that uses one
    allocation, and either work writes it, nothing makes either follow the
    other. Work and host access that start after both submits have returned
    follow both. Where neither work writes a whole word ({!section-words}) that
    holds bytes the other writes, bytes that both works write hold either work's
    values or a mix of them; otherwise the values of such a word are
    unspecified. A program that needs one work to follow the other orders the
    two, such as by starting the second submit after the first has returned. In
    the same way, a wait orders the host after the work submitted before it
    returns, and after nothing that another domain submits later. On one device,
    device order orders all work. Where work that another domain submits
    meanwhile writes bytes that a host access reads, or that a copy reads in
    several pieces ({!Buffer.section-copying}), the access or copy reads each of
    those bytes as it stands at some moment before, during or after that work,
    and may read different bytes at different moments. *)

(** {2:words Words}

    rig orders memory in {e words}. A word is the {!word} bytes that start at a
    multiple of {!word} from the first byte of an allocation, or of the host's
    address space for host memory. Two buffers {e share memory} for rule 2 where
    they hold bytes of one word ({!Buffer.overlaps}). Rule 3 and the claims
    ({!section-claims}) cover a whole allocation ({!Buffer.same_allocation}),
    even across disjoint views. A copy refuses buffers that share a byte
    ({!Buffer.share_byte}).

    A non-empty allocation that {!Buffer.create} makes holds whole words:
    its bytes past its length, up to the next multiple of {!word}, hold
    unspecified values. Work and host code that access a buffer of such
    memory may read and write each whole word that holds a byte of the
    buffer, as an atomic on a word of elements narrower than a byte does.
    The bytes outside the buffer that such an access reaches are its own
    allocation's, in words the buffer shares, so rig orders them with it.
    On a device whose {!alignment} is a word or more, as every GPU's and
    the host's is, the allocation starts on a word, so its words lie at
    addresses that are multiples of {!word}. *)

val word : int
(** [word] is [4], the bytes of a word. *)

(** {1:domains Domains}

    Calls on several domains run concurrently, and the stamps order them only
    as far as {!section-order} states. Host access to one buffer from several
    domains needs synchronization of the program's own, as for any shared
    bigarray.

    While a function waits it holds no lock of rig's, with two exceptions:
    {ul
    {- {!open_} holds its name's lock while the opener runs, so opens of one
       name run one at a time while opens of other names go on.}
    {- While a driver's [room], [submit] or [commit] blocks, where its
       driver declares [may_block], other submits and commits on that device
       wait for it. On {!host} and a {!software} device, whose submit runs
       its work before it returns, other submits on the device wait for that
       work before they take a value. Waits for the device's earlier values
       return meanwhile.}}

    A wait releases the domain lock while it blocks, and returns to OCaml at
    least every 200 ms, where a pending [Sys.Break] from Ctrl-C raises. An
    interrupted wait loses no device and assigns no value.

    rig also holds locks of its own, briefly, inside most calls, and a driver
    or an io library holds its own inside its calls and inside the functions
    of its record that compiled code calls ({!capability}). A signal handler,
    finaliser or [Gc.Memprof] callback runs where the code it interrupts
    allocates or polls, which may be inside such a lock on the same thread.
    A call is made {e inside a lock} when such a callback makes it while its
    thread holds a lock of rig's, of a driver's or of an io library's. It is
    made {e inside a driver call} when its thread is inside a counted call
    of a device's driver ({!Rig_edge.section-drivers}) or of an io library
    ({!Rig_edge.Io}), such as a wait's sleep in a driver or a read of a
    file, inside a driver's stop ({!Rig_edge.Driver.val-stop}), or inside a
    write of [Mapped] memory by the host ({!Buffer.write}, a blit, a fill or
    a copy into it) up to the end of its flush: from a callback that lands
    there, or from {!Buffer.write}'s function.

    A call to rig that may take a lock, made inside a lock, raises
    [Invalid_argument] as it starts, having done nothing. It raises even where
    it needs none of the locks its thread holds, since the thread's count of its
    locks does not say which they are. A function that takes no lock may be
    called from a callback at any point, and never raises it:
    - every function of {!section-properties}, {!host_of}, {!reaches},
      {!budget}, {!allocated}, {!charged}, {!allocation}, {!submitted}, {!lost}
      and {!failure};
    - every function of {!Point} but {!Point.wait} and {!Point.wait_for};
    - {!Buffer.of_bigarray}, {!Buffer.view}, {!Buffer.reached}, {!Buffer.row},
      and every function of {!Buffer.section-properties},
      {!Buffer.section-taking} and {!Buffer.section-low} but {!Buffer.val-dma};
    - every function of {!Image} but {!Image.load}, {!Image.resolve} and
      {!Image.prepare}, of {!Submission} but {!Submission.make}, and of
      {!Profile} but {!Profile.take};
    - {!Local.new_key}, and {!Local.get} of a value already made for the device.

    Nor do {!signaled}, {!fail} and {!lose} raise it.

    Outside a lock, a call from a callback runs as any call does, but for a
    {!close} made inside a driver call ({!close}).
    If the callback lets the exception escape, it ends the interrupted call as
    an asynchronous exception ({!section-errors}). The callback must not block
    either, in a wait of rig's or for another thread: other calls, and every
    round of reclamation, wait meanwhile for the lock its thread holds. A
    program that calls rig from such a callback handles that exception, or
    has the callback record the work for the program's own code to do, such
    as in an [Atomic.t]. *)

(** {1:loss Loss}

    A device becomes lost when:
    {ul
    {- its driver reports a fault, or fails to take or commit work;}
    {- another exception escapes its driver while the driver changes the
       device's memory or code ({!section-errors});}
    {- its progress stands still past its hang bound ({!section-hangs});}
    {- its next value would pass [2]{^ 47}[ - 1], the last a point holds
       ({!submit});}
    {- its queue waits for a value that a lost device never reached;}
    {- {!lose} loses it;}
    {- {!close} ends it;}
    {- {!fail} fails the process;}
    {- in a child of [fork], it is a driver's device the child inherited
       ({!section-stops}).}}
    A loss is final. Opening the device's name again makes a new device,
    unequal to the lost one, with a timeline of its own, and a lost device's
    properties keep their values. A loss spreads to no other device except
    along queue waits, as below. A fault of something that several devices
    share, such as CUDA, whose fault fails every later CUDA call of the
    process, loses each device it reaches through that device's own driver.

    rig treats as completed the values a device had reached when its loss
    was recorded. The work of later values may have run in full, in part or
    not at all, and no program can tell which. Values the lost device
    reports past those are {e dropped}. They are never reached, and they
    count only for the return of memory ({!section-reclaim}). The loss spreads
    along every chain of queue waits for values the lost device never
    reached. *)

(** {2:loss_memory Memory after a loss}

    A use of memory {e depends on} the points whose work must have
    completed for the use to be valid.
    {ul
    {- A read depends on the points of every device's last write of the
       memory. This holds for {!Buffer.wait}[ b Read], {!Buffer.read},
       {!Buffer.blit_to_bytes}, the source of a {!Buffer.copy}, a submit's
       read, and a claim that [rig_buffer_claim] takes for reading
       ({!Buffer.section-low}).}
    {- A use through an {!Submission.unordered} ref depends on no point.}
    {- Every other use depends on every point of the stamps, such as a
       write, a borrow, {!Buffer.wait}[ b Read_write], {!Buffer.write},
       {!Buffer.export}, and a take ({!Buffer.take}).}}

    After a loss, these raise {!Lost}:
    {ul
    {- every use of the lost device, of its memory through any buffer, and
       of a borrow on it, unless the function's doc states another outcome
       on a lost device, as those of {!close}, {!set_budget}, {!free_cache}
       and the properties ({!section-properties}) do;}
    {- every use of other memory that depends on a point the lost device
       never reached, since that point's work may never have run.}}
    A point the lost device never reached stays so. Memory with a last write
    at such a point raises {!Lost} at every use through rig's calls but an
    {!Submission.unordered} one, for the rest of the process. Memory that
    the lost device only read raises it only for the uses that depend on
    every point, and only until the device has stopped ({!section-stops}):
    from then on its unreached reads count as done, since they no longer
    run and changed no memory. An array {!Buffer.export} made over such
    memory before the loss reads and writes it with no check of loss, and
    its bytes may be the old ones, the lost work's, or a mix.

    These rules hold for work that writes only the memory its submission
    names. A kernel that writes outside it may have changed any memory its
    device addresses, before or after a loss. *)

(** {2:hangs Hangs}

    rig keeps a clock per device: how long its timeline word has stood still, as
    waits read it. The clock starts again when a wait finds that the timeline
    word moved, or that work was committed to the device after its timeline word
    reached all its earlier work. A wait whose device's clock has passed 200 ms
    sleeps in the driver between reads, and looks at each device whose work the
    device's queue waits for: one whose own clock has passed 200 ms is asked for
    a fault its driver recorded, so the loss spreads ({!section-loss}) though no
    wait is on that device.

    rig loses no device for the time its work runs, unless its driver declares a
    {e hang bound}, [hang_ms] in {!Rig_edge.type-facts}, as a GPU driven over
    PCI without a kernel driver does. Such a device's clock also starts again
    when a wait finds that its queue waits for another device's unreached point,
    and when one finds that it no longer does. A wait that finds the clock past
    [n] ms, with committed work unreached and the queue waiting for no other
    device, loses the device with the reason ["no progress for n ms"], so the
    loss comes [n] ms or more after its work stalled. Only a wait checks the
    bound, so no device is lost to a hang while nothing waits for it.

    A GPU's driver may itself end a kernel that runs too long, or that keeps
    other work from the GPU, which is a fault ({!section-loss}). The driver's
    library says what is known of its bound.

    A program bounds a wait with {!Point.wait_for}. To give up on a
    device's work, it loses the device ({!lose}) and closes it, and the
    device's stop ends the work as its driver states ({!section-stops}).
    A close bounded in time:
    {[
      let close_within ~ns d =
        (match Rig.Point.wait_for ~ns (Rig.Point.submitted d) with
        | true -> ()
        | false -> Rig.lose d "its work did not end in time"
        | exception Rig.Lost _ -> ());
        Rig.close d
    ]} *)

(** {2:stops Stops and forks}

    A lost device has {e stopped} once its driver's stop
    ({!Rig_edge.Driver.val-stop}) has returned and the device reports its last
    submitted value. Only then do its memory, once collected, and the values its
    submissions keep ({!Submission.make}) return. Its mappings of other memory
    ({!Buffer.borrow}) go back when its driver's stop returns if it has stopped
    by then, and otherwise at the first {!close} or {!free_cache} of it,
    {!Buffer.create} or {!Buffer.borrow} on it, or round of reclamation
    ({!section-reclaim}) after it has stopped. A device that never reports that
    value keeps them for the life of the process. A device whose timeline word
    is its driver's own ({!Rig_edge.type-facts}) reports a value only when rig
    reads that word: at its stop, at {!signaled}, and at the calls that move its
    collected memory. Until such a read, rig counts it as not stopped.

    From its loss on, a device's stop is {e owed} until a call runs it. Only
    {!close}, after waiting for the device's driver calls in flight and the
    host's writes into its [Mapped] memory ({!Buffer.write}), and an open of the
    device's name ({!section-opening}), once none is in flight, run it. No other
    call does: neither the call that lost the device, nor a use of it, nor
    {!lose}, nor {!fail}, nor reclamation. A lost device that is never closed
    keeps its stop owed, and with it its memory, its device slot and the values
    its submissions keep. Until its stop, the work its driver took may go on
    running: a GPU driven over PCI, with no kernel driver to end its work, may
    keep running it, reading and writing the memory it addresses. So a program
    that has no more use for a lost device closes it, and the device's memory
    returns once it has stopped. A GPU driven over PCI whose memory another GPU
    maps still, or may still write, stays taken past its stop, its own work
    ended: an open of its name is [Error] until that GPU's mapping of the memory
    has gone and it can no longer write it, so that no open resets the GPU and
    gives that memory out meanwhile.

    A call that runs a stop takes the time of the driver's stop, and raises
    again any exception other than a fault that escapes it. Once the stop has
    returned, every close of the device, and an open that finds it under its
    name, moves the device's collected memory ({!section-reclaim}), whichever
    call ran the stop, and raises again any exception other than a fault that
    escapes the driver's free. The next such call finishes what an exception
    left. Since no call runs a stop but a close and an open, an exception that
    ends the call that lost a device, such as Ctrl-C's, never lands in its stop.

    A close in an [at_exit] function, reached through [exit] from a callback
    that landed inside a driver call ({!section-domains}), such as a signal
    handler in a wait, raises [Invalid_argument] ({!close}), and the
    exception escapes [exit]: such a function catches it, or calls {!lose}
    instead.

    In a child of [fork], every driver's device inherited from the parent is
    lost, with the reason ["forked"] unless it was lost before, and its
    points count as never reached. The child never calls that device's
    driver, and a submission on it made before the fork keeps nothing: once
    the submission is collected, the child's next call that moves collected
    memory ({!section-reclaim}), on any device, lets go of the value it
    keeps, without waiting for its work. A value kept by a submission on
    {!host} returns as in any process, so one kept after work a thread of
    the parent was submitting on {!host} at the fork stays until the
    child's next submit on {!host}. rig leaves a live io device as it was,
    and each io library decides what a fork does to its regions, as a child
    of [fork] keeps the open files of its parent. An io device whose stop
    has not returned at the fork, owed or under way, stays lost in the
    child, which runs no stop of it and frees none of its memory, since that
    stop is the parent's. The host's staging memory that a thread of the
    parent was copying through at the fork ({!Buffer.section-copying}) stays
    in the child for good. A claim ({!section-claims}) that another thread
    of the parent held at the fork, as a copy holds one across a release
    of the runtime, passes to the child with no owner, and the child never
    frees that buffer's memory. A child forked while a thread of the parent
    returned idle cached memory at an epoch's end ({!section-reclaim}) keeps
    its cached memory until {!free_cache}, that of the devices it opens
    included. A device the child opens is its own. The child
    waits for none of the calls in flight in the parent. A child forked
    inside a driver call ({!section-domains}) other than a driver's stop,
    such as from {!Buffer.write}'s function, is outside it, and its
    {!close} of a device it opened runs as any close does. A child forked
    inside a driver's stop, from code the stop runs such as the driver's own,
    runs the rest of that stop on the state of the parent's driver, which rig
    cannot prevent, and calls that driver no more once the stop returned.

    Linux copies memory that a driver locked for a device, and up to a huge
    page around it, at another moment of a fork than the rest of the process.
    What the parent's other threads write there during the fork may reach the
    child in part, and a child whose C heap was copied so can abort in
    [malloc]. No driver locks memory that rig took from the C library's heap:
    the host buffers a device can borrow lie apart from it ({!Buffer.create}).
    A bigarray of the program's that a device borrows ({!Buffer.of_bigarray})
    may lie in it. A program that forks while other threads run makes such an
    array with {!Buffer.export}, from a host buffer of at least
    {!Buffer.paged_from} bytes. *)

(** {2:errors Errors and failure}

    An exception raised inside a call to rig leaves rig's own state consistent:
    its devices, names, timelines, stamps and memory. Every later call behaves
    as its doc states as far as that state decides it. No later call waits on
    the call the exception ended, and no name stays opening. In bytecode,
    though, after an exception that a finaliser or a [Gc.Memprof] callback
    raises inside a driver's call, a later call may wait for good, and a later
    call on that thread, on any device, may raise [Invalid_argument] as inside a
    lock.

    An {e asynchronous} exception is one the runtime raises where the call
    allocates OCaml values or polls, such as [Sys.Break],
    [Stdlib.Out_of_memory], or an exception from a signal handler, a finaliser
    or a [Gc.Memprof] callback, or where a function of the call starts, as
    [Stack_overflow] is. It may leak the memory of the call it interrupts, and a
    region the call was moving to the cache or the driver ({!section-reclaim}),
    but none that a driver's call made for it, nor memory an allocation took
    from the cache to reuse: an exception once the driver's call returned leaves
    it to return as it would have, once unreachable or at the device's stop, and
    loses no device. A device whose memory such an exception leaked keeps its
    device slot ({!section-opening}) for the rest of the process. One that
    interrupts a driver's stop ({!section-stops}) may leave that device never
    stopped, holding its memory and its device slot for the rest of the process.

    rig blocks every signal on the calling thread, but those a fault raises
    ([SIGSEGV], [SIGBUS], [SIGFPE], [SIGILL], [SIGTRAP], [SIGABRT] and
    [SIGSYS]), across each call it makes to a driver or an io library but the
    reads of a timeline word or an address and the check of a peer, which wait
    for nothing, and the driver unblocks them only inside its waits. A signal
    that comes while such a call runs outside its waits is delivered at the
    call's next wait or once the call has returned, so its handler, a Ctrl-C's
    [Sys.Break] included, never ends the call there. One that comes during a
    driver's wait runs its handler before the wait returns, and its exception
    ends the call as an asynchronous one. Reclamation ({!section-reclaim})
    that gives memory back to a driver one region at a time blocks signals
    from before it takes its first region, rig's own code between the
    regions included, and gives the thread its mask back after every 64
    regions, holding none, and at its end: a signal waits for at most 64
    regions, and a finaliser or
    [Gc.Memprof] callback that runs at a poll point among them runs with
    signals blocked. A function of a driver's library that
    a program calls directly, such as an opener or a function of a
    {!capability}, blocks signals in the same way, but for one whose doc says
    it runs the program's code. A driver's finalisers and exit handlers take no
    signal, even in their waits. A thread that rig starts blocks every signal
    for its life. Blocking applies to the calling thread only: a signal sent to
    the process while this thread blocks it goes to another thread that does
    not, and a program with several threads chooses the one that takes it with
    [Thread.sigmask]. On Windows, where OCaml has no signal masks, rig blocks
    no signal: one runs its handler at the next allocation or poll point of
    any thread that runs OCaml code, a driver's call, finaliser or exit
    handler included, and the handler's exception, a Ctrl-C's [Sys.Break]
    included, ends that call there as an asynchronous one.

    A driver changes the memory and code that a device's work uses when it
    allocates, maps or gives back memory, and when it loads, looks up or unloads
    code. An exception other than a fault that escapes the driver during such a
    change may leave it half done. rig then loses the device, with the
    exception's text as the reason ({!Lost}), and raises the exception again.
    Calls that allocate, borrow, load or ask for a function ({!Image.resolve})
    make such changes, and so do reclamation ({!section-reclaim}), on whichever
    device's memory returns, and a submit that gives back its device's mappings
    of other devices' timeline words ({!section-opening}). An asynchronous
    exception from any of these calls may therefore lose a device. Every other
    exception leaves the device serving later calls, such as one that interrupts
    a wait ({!section-domains}), one from an io library's call, the
    [Invalid_argument] of a function the device cannot run ({!Image.resolve}),
    and that of a call made inside a lock ({!section-domains}). *)

exception Lost of t * string
(** [Lost (d, why)] is raised by a use that the loss of [d] makes invalid
    ({!section-loss_memory}). [why] is one of:
    {ul
    {- the driver's message for a fault or a failed [submit] or [commit];}
    {- for another exception that escaped the driver ({!section-errors}),
       its constructor's name and its arguments, each immediate one, such as
       an [int], as its integer, each string quoted and any other as [_],
       such as ["Stdlib.Sys.Break"], ["Out_of_memory"],
       ["Failure(\"no queue\")"] or ["E(3, \"x\", _)"];}
    {- ["no progress for n ms"] for a hang ({!section-hangs});}
    {- ["NAME lost"] for a device lost because its queue waited for the lost
       device named [NAME];}
    {- ["closed"] for a device {!close} ended;}
    {- the reason given to {!lose};}
    {- the reason given to {!fail};}
    {- ["forked"] in a child of [fork];}
    {- ["out of memory"] when the C heap had no room for the reason.}}
    It prints as ["NAME lost: why"] with [d]'s name. *)

val lost : t -> string option
(** [lost d] is [Some why] if [d] is lost, where [why] is the reason its
    {!Lost} carries, and [None] otherwise. It raises nothing and waits for
    nothing. *)

val fail : string -> unit
(** [fail why] fails the process. Every device but {!host} that is not lost
    is lost with [why], as a fault loses a device, and devices already lost
    keep their reason. Every {!open_} and {!open_io} that starts afterwards
    returns [Error why] without calling its opener, and one that races
    [fail] makes a lost device. [fail] runs no stop: each device's runs at
    its close ({!section-stops}). Only the first call acts. *)

val lose : t -> string -> unit
(** [lose d why] loses [d] with the reason [why] at once. A [d] already lost
    keeps its reason. [lose] runs no stop: [d]'s work may run on until
    {!close} runs it ({!section-stops}). A wait for [d]'s work on another
    thread raises {!Lost}, and a {!close}'s wait goes on to the stop, once
    its current sleep or driver call returns. The loss spreads along queue
    waits ({!section-loss}) and is the process's {!failure} if none came
    before. [lose] takes no lock and waits for nothing.

    Raises [Invalid_argument] if [d] is {!host}. *)

val failure : unit -> string option
(** [failure ()] is the process's first failure, if any: the first loss of a
    device that no {!close} or fork ended, as {!Lost} prints it, or [why] of
    {!fail} if that came first. It raises nothing and waits for nothing. *)

(** {1:reclaim Reclamation}

    Memory returns on its own once collected, or early through
    {!Buffer.free}. After its use, the life of an allocation goes like this:
    {ol
    {- {e Collection.} Once every buffer over the allocation, and every
       array {!Buffer.read}, {!Buffer.write} or {!Buffer.export} made of it,
       is unreachable, the OCaml collector collects it, on whichever domain
       the collector runs. A prepared submission keeps the buffers it uses
       reachable ({!Submission}). {!Buffer.free} skips this step, but for
       those arrays.}
    {- {e Waiting.} It waits until every point of its stamps, and of the
       work that used it through {!Submission.unordered} refs, which rig
       records beside the stamps, is reached or dropped.}
    {- {e Reuse.} It then enters its device's {e cache}, the device's
       returned memory, which {!Buffer.create} reuses with empty stamps. A
       new buffer over it waits for no work of its earlier use.}
    {- {e Release.} Cached memory returns to the driver when the cache is freed
       ({!free_cache}), when the budget is lowered ({!set_budget}), or when an
       allocation needs the room. Cached memory that no allocation took through
       256 whole major cycles of the collector returns, at the first allocation
       after the end of the {e epoch} of 256 cycles in which it reached that
       age, on any device, once that allocation has taken its own memory from
       its device's cache where it can. Memory that allocations take within
       each 256 cycles stays: the collector marks a cached allocation's records
       at each cycle, and over 256 cycles the marking costs about what making
       the allocation again does. A program that makes no allocation keeps its
       cache until {!free_cache}. Staging memory that no copy holds
       ({!Buffer.section-copying}) returns at {!free_cache}, at a {!set_budget}
       that leaves its device over its budget, from reclamation's second round,
       and when a driver has no room for a mapping, once the work that used it
       is done. An allocation that finishes waiting while its device holds more
       than its budget skips the cache, as does an io device's memory, and
       returns to the driver. A lost device's memory returns as
       {!section-stops} states.}}
    Memory that an asynchronous exception leaked ({!section-errors}), the
    interrupted call's or a region on its way to the cache or the driver,
    may never take the steps it had left.

    Collected memory moves to the cache or the driver only inside rig's calls,
    on any domain. {!Buffer.create}, {!Buffer.of_string}, {!Buffer.of_io},
    {!Buffer.submit_copy} and {!Buffer.copy} first move the collected memory
    whose points are reached or dropped on the devices they use, and let go of
    the values that collected submissions on those devices keep, once the work
    submitted on the device before the first such call after the collection is
    done, also when they then raise {!Lost}. {!free_cache} moves memory on its
    device, reclamation on every device, and a {!close}, and an open of a lost
    device's name, on the device they end. The first of these moves after a
    device left its device slot also moves memory on the devices that map its
    timeline word, where that is its driver's own. Each of these moves first
    releases the keeps collected on any device ({!Buffer.val-keep}), and moves
    the memory and lets go of the kept values collected on any device whose stop
    returned, such as a closed one. Moving collected memory whose work is done
    into its device's cache allocates nothing of rig's own on the OCaml heap,
    unless the cache comes to hold more entries of one size than it has held
    since it last held none of that size. Memory collected while a domain blocks
    returns through other domains' calls. A device reports its values up to [k]
    values late ({!section-timeline}), and memory and kept values return by what
    it reports.

    A device's {e budget} is the most bytes it holds at one time of the memory
    that counts in it: its live buffers, its loaded images' code and its cache
    ({!budget}), each allocation by its whole words ({!section-words}). [Pinned]
    memory counts in the host's budget. A host buffer counts the bytes it takes
    of the host's memory: its whole words, at least 16 bytes for a
    non-empty one, since the C library may start a smaller allocation on less
    than {!alignment}, and up to 112 more where it starts on 128 bytes
    ({!Buffer.create}). On Windows, where [free] releases no allocation aligned
    to a page, one that starts on a page counts a page less 16 bytes more. An
    allocation's bytes also pace the OCaml collector ({!section-pace}), so a
    device nearing its budget collects unreachable buffers more often. Live
    buffers are freed only by {!Buffer.free}, so a program that keeps every
    buffer reachable and frees none runs out of memory however large its budget.
    - The host keeps returned buffers of {!Buffer.paged_from} bytes or more for
      reuse. A kept buffer that no allocation took through 2 whole major cycles
      of the collector is freed as the cycle that completes them ends, so a
      [Gc.full_major] frees every one that waits. Buffers of a size that
      allocations take within every two cycles stay, as many as the program held
      of that size at once. Pages of a host buffer that reuses none fault in at
      their first write, in the call that writes them.
    - On Linux, host buffers of {!Buffer.paged_from} bytes or more are mappings
      of the process, which may hold 65,530 unless [vm.max_map_count] says
      otherwise. Neighbours share one, so only a program that keeps tens of
      thousands of such buffers, and freed those between them, nears the limit.
      Past it an allocation raises {!Out_of_memory}, whatever memory is free.
    - On a driver's device, an allocation larger than the budget it counts in
      raises {!Out_of_memory} immediately, without freeing the cache.
    - An allocation that its budget or its driver refuses reclaims in rounds,
      and tries again after each. A round frees the cached memory charged to
      that budget. From the second round on it also returns staging memory that
      no copy holds and, for a device's budget, gives back what the device's
      queues grew into and what its driver's interface says the driver's trim
      frees, unless a submit is growing them. The second round then runs the
      collector. The third runs it again only if, since the second's run began,
      a finaliser ran or rig let go of a value that may hold memory, such as a
      collected submission's [keep] ({!Submission.make}): only those make memory
      unreachable that the second run missed. Last, the round waits for the work
      that holds back other collected memory charged to that budget, whichever
      device runs it, as one that borrowed the memory does. Where the budget
      refused, it waits only for as much memory as the allocation lacks, and for
      none if all of it would not be enough; where the driver refused, for all
      of it. From the second round it then waits for the work submitted to the
      budget's device, which may still read what the trim gave back. The
      allocation raises {!Out_of_memory} after three such rounds.
    - When a driver has no room for a mapping that a borrow ({!Buffer.borrow})
      or staging memory needs, such as under a limit on locked memory or on
      mappings, rig returns memory once and asks again. The process's devices
      may share such a limit, so rig runs the collector, waits for each device
      of the machine that has unfinished work, and returns on each the mappings
      of borrows collected or ended, the staging memory no copy holds and the
      cached [Pinned] memory. It frees no other cached memory. It raises
      {!Out_of_memory} if the driver still has no room.
    - A growth of a device's queues ({!submit}) that its driver has no memory
      for reclaims as an allocation does, both the device's budget and the
      host's, as the driver may grow them in memory that counts in either, but
      runs no trim of the device it grows and waits for none of that device's
      work for one.

    An allocation may wait, without bound, for the work of the device whose
    budget it reclaims and of any device that holds memory back. Losing a
    device it waits for ({!section-loss}) ends that wait. An allocation for
    another device that then still finds no room raises {!Out_of_memory} for
    its own device. Work that ends only after a later call of the program, such
    as a run that waits for bytes another machine's next run sends, can keep an
    allocation made before that call on the same thread waiting for good. *)

val budget : t -> int
(** [budget d] is [d]'s budget ({!section-reclaim}). It starts at [max_int]
    for {!host} and an io device, and at its driver's [budget]
    ({!Rig_edge.type-facts}) for a driver's device: the [total] of
    {!val-capacity} where that is [Some _]. *)

val allocated : t -> int
(** [allocated d] is the bytes that [d] holds now of the memory that counts
    in its budget ({!section-reclaim}), its cache included, each region as
    {!allocation} counts it. On {!host} it leaves out the returned buffers
    the host keeps for reuse ({!free_cache}). They count in the host's
    budget, and an allocation frees them before the budget refuses it, so
    an allocation of [budget host - allocated host] bytes, as {!allocation}
    counts them, fits the budget. *)

type capacity = Rig_edge.capacity = {
  total : int;
      (** The bytes of the device's own memory from which its driver allocates,
          for every process and for itself. It does not change while the device
          is open. *)
  free : int;
      (** Of [total], the bytes the driver reports it would still give, to this
          process or another, at the call. Other processes change it at any
          time, and no driver narrows it to this process's use on a device that
          others share. [0 <= free <= total], and [free] counts as held every
          byte this process holds on the device, its cache included
          ({!section-reclaim}). It errs high where a driver leaves memory that
          other processes hold out of it or an allocator cannot place a request
          whole, and low where a driver counts allocations in larger units than
          it admits them in, as KFD does; each driver's module states which. So
          an allocation of [free] bytes or fewer may still raise
          {!Out_of_memory}, and one of more may succeed. *)
}
(** The type for a device's memory as its driver reports it. *)

val capacity : t -> capacity option
(** [capacity d] is [Some c], [d]'s memory as [d]'s driver reports it at the
    call, or [None] where the driver reports none: for {!host}, a {!software}
    device and an io device, whose memory is the machine's, and for a device
    whose driver states no free memory, such as a Metal device. A driver's
    module states where its two numbers come from and what its [free] leaves
    out.

    A program that checks that [n] more bytes fit on [d], such as a compiled
    step's footprint, returns the cache first:
    {[
      Rig.free_cache d;
      let room = Rig.budget d - Rig.allocated d in
      let room =
        match Rig.capacity d with Some c -> min room c.free | None -> room
      in
      n <= room
    ]}

    Raises {!Lost} if [d] is a driver's device and lost. *)

val charged : ?memory:memory -> t -> t
(** [charged ~memory d] is the device in whose budget a buffer of [d]'s memory
    of kind [memory] (default [Device], {!type-memory}) counts, as
    {!section-reclaim} states: [d] for its [Device] and [Mapped] memory, and for
    [Pinned] memory where the host addresses [d]'s memory; {!host} for other
    [Pinned] memory. *)

val allocation : ?memory:memory -> t -> int -> int
(** [allocation ~memory d n] is the bytes a buffer of [n] bytes of [d]'s memory
    of kind [memory] (default [Device], {!type-memory}) counts in the budget of
    {!charged}[ ~memory d]: on {!host}, the bytes it takes of the host's
    memory, its whole words, at least 16 bytes where [n > 0], and those its
    start takes; in another device's budget, the bytes its driver takes, its
    whole words in whole units of {!granules}; in the host's budget, its whole
    words.

    Raises [Invalid_argument] if [n < 0]. *)

val set_budget : t -> int -> unit
(** [set_budget d n] sets [d]'s budget to [n], then frees cached memory
    ({!free_cache}) until [d] holds at most [n] bytes or its cache is empty.
    It never frees a live buffer. On a lost [d] it raises no {!Lost}.

    Raises [Invalid_argument] if [n < 0]. *)

val free_cache : t -> unit
(** [free_cache d] first returns [d]'s staging memory that no copy holds
    ({!Buffer.section-copying}), then moves [d]'s collected memory
    ({!section-reclaim}), then returns [d]'s cached memory to its driver once
    the work using it is done. On a lost [d] that has stopped
    ({!section-stops}), that is all of its memory that is collected. Last,
    unless a submit is growing [d]'s queues, it gives back what they grew into
    to hold submissions ({!submit}): the room rig keeps for the queue waits of
    [d]'s work on other devices' values ({!section-loss}), but for the waits of
    work not yet done, and, where [d]'s driver's interface says so, the driver's
    memory, also once the work using it is done. On {!host}, it frees the
    returned buffers the host keeps for reuse, and the blocks rig keeps for
    later submits that no submit holds. On a lost [d] it raises no
    {!Lost}. *)

exception Out_of_memory of t * int
(** [Out_of_memory (d, n)] is raised when [d] cannot allocate [n] bytes,
    immediately or after the rounds of reclamation. [d] is the device the
    allocation was for, also when another device's budget refused it, as the
    host's does for [Pinned] memory ({!Pinned}). A mapping a borrow needs raises
    it too, for the bytes of the memory it maps ({!Buffer.borrow}). *)

(** {2:pace The collector's pace}

    rig makes the collector run often enough that the memory of dropped buffers
    stays bounded. A program that tunes the collector ([Gc.control]) meets these
    rules:
    - A dropped host buffer holds its memory until a collection frees it: a
      minor one for a buffer the minor heap still holds, and a major cycle
      otherwise. A buffer starts in the minor heap at any size, unless
      [custom_minor_max_size] ([Gc.control]) is 0. Once the bytes of host
      buffers that reached the major heap since the last cycle reach a bound,
      they complete one cycle's work of the collector, a buffer counting at most
      the bound. A buffer that starts young of more than [custom_minor_max_size]
      bytes counts an eighth of its bytes at birth as well, so buffers that die
      young still bring a cycle per eight bounds of them. The bound is
      [custom_major_ratio] / 150 of the program's memory, the allocating
      domain's major heap and the host buffers live at the last cycle, or half
      the host's last-level cache or three times the buffer being made, if
      either is more, and at least 4 MiB. Three buffers count only up to
      [custom_major_ratio] / 150 of the room left in the budget the memory
      counts in, so on host memory they count in full unless {!set_budget} sets
      the host's. The runtime estimates a cycle's work from the major heap's
      size, as if [space_overhead] said its live share, and a cycle does the
      work of its live blocks only: a heap of less live data ends its cycles
      sooner and runs more of them, each of less work. A dropped buffer returns
      with the sweep after the marking that finds it unreachable, so its memory
      returns within about two cycles. Above its floors the bound is
      proportional to [custom_major_ratio], so raising the ratio holds more
      dropped memory between cycles and runs fewer of them. rig sets none of the
      runtime's parameters. The bytes of buffers the minor heap holds bring a
      minor collection once they reach the same bound, a buffer counting less
      than the bound. For a buffer of more than [custom_minor_max_size] bytes,
      that collection runs before the buffer is made, as the minor heap collects
      before a block that does not fit: beyond its eighth, the buffer counts
      toward a major cycle only once a minor collection that its birth did not
      bring finds it live. A loop that keeps each result until the next of its
      size is made, as one that replaces its result, brings a minor collection
      at most once per as many results as the bound holds, three unless a room's
      share caps it, beside the two minor collections that each major cycle runs
      and one per minor heap of OCaml words the loop allocates. A minor
      collection empties every domain's minor heap, so on several domains the
      collections such loops bring add up, and each promotes the result that
      every domain holds.
    - A dropped buffer of another device holds its memory until a collection
      frees it, as a host buffer does. It starts in the minor heap and paces
      both collections as a host buffer does, against the bound below. A
      budget's {e room} is the bytes it has left. Memory that counts in the
      host's budget, a driver's device's [Pinned] memory, brings a cycle as host
      buffers do, floors included, beside the bytes live in the host's budget at
      the last cycle; or sooner, once the dropped bytes reach
      [custom_major_ratio] / 150 of the host's room. The memory of a {!software}
      device and of a driver's device whose driver declares [host_addresses]
      ({!Rig_edge.type-facts}) brings a cycle as host buffers do, floors
      included, with the device's live bytes standing for the host buffers live:
      its {!allocated} bytes outside its cache, less those of its buffers made
      since the major cycle before last ended; or sooner, once the dropped bytes
      reach [custom_major_ratio] / 150 of the device's room, so a device nearing
      its budget collects in time. A device's other memory brings a cycle at
      that share of its room alone. Either amount is at least a page, and for a
      buffer of at most [custom_minor_max_size] bytes at least the minor heap's
      bytes.
    - The runtime may complete fewer major cycles than this pace asks for, on
      several domains or on one that holds a small share of the program's major
      heap. So an allocation on a device, the host included, whose buffers made
      since a major cycle last ended and not yet collected hold 50 times the
      larger of its own bytes and the amount above completes a cycle first,
      stopping every domain. The amount is counted without its three buffers,
      and with live bytes only of buffers held through the last three ends of a
      major cycle. Other domains whose allocations reach the same point
      meanwhile join that cycle. The cycle runs no function given to
      [Gc.finalise]: each domain runs its own at its next poll, so no allocation
      waits for another thread's. An unreachable buffer can take three cycles to
      be collected, and each domain allocating on the device may pass the point
      once in each. A device's dropped memory therefore stays under about three
      times the sum of those 50 amounts and one allocation for each such domain,
      plus buffers that were live: each counts in the amount until a cycle finds
      it dropped, so together they hold at most 150 / [custom_major_ratio]
      amounts, 3.4 at the default. The bound holds at the largest amount of the
      last five cycles: after a large part of the device's memory is dropped, it
      stays that high for up to five cycles. Where the amount is the share of a
      room, 50 of them pass the room at the default [custom_major_ratio], and
      the room bounds dropped memory before they do: an allocation that finds
      none reclaims ({!section-reclaim}). *)

(** {1:claims Claims}

    Every view and borrow of an allocation shares the allocation's claims.
    - A {e read claim} marks an allocation as being read. The host holds one
      during {!Buffer.read} and {!Buffer.write}, {!submit} on every allocation
      the work uses until it returns, and a copy, blit or fill
      ({!Buffer.section-copying}) on its buffers until it returns. Work on a
      device holds none, since the stamps order a write in place after that
      work.
    - A {e keep} ({!Buffer.val-keep}) is a claim that lasts until
      {!Buffer.release} ends it or its value is unreachable.
    - Memory that something outside rig can read or write is
      {e outside the claims}, for good. This holds for memory
      {!Buffer.of_bigarray} and {!Buffer.of_io} make, memory {!Buffer.export}
      exported, memory {!Buffer.val-dma} described or refused, and memory
      {!Buffer.share} marked.
    - A {e take} ({!Buffer.take}) of memory succeeds where its buffer spans it
      ({!Buffer.spans}), no claim holds it, it is not outside the claims, and it
      admits writes ({!Buffer.val-access}). Every buffer made over the memory
      before the take is dead from then on, and a call that uses a dead buffer's
      bytes raises [Invalid_argument] with the reason given to the take. Taking
      frees nothing: the memory lives on in the buffer the take returns, which
      admits writes. Its taker may write it in place, and no holder of a buffer
      made before the take sees the write. Code that the taker hands the new
      buffer sees the write, so the taker orders that code's accesses as for a
      buffer it made.

    A read claim or keep of a live buffer is never refused. A take is one C step
    that runs no OCaml code, and a claim, keep, {!Buffer.share}, take or
    {!Buffer.free} on another domain that meets it spins until it ends: for a
    take of [n] buffers, about as long as [n] read claims take.

    Which inputs a function donates is part of that function's contract, and the
    function decides alone. A caller that passes a buffer to such a function and
    still needs its bytes keeps it across the call ({!Buffer.val-keep}). The
    take then answers [None], the function writes its result elsewhere, and the
    buffer stays live with its bytes.

    A host reader of memory that another domain may take uses {!Buffer.read},
    which claims before it waits, since a claim taken after {!Buffer.wait}
    returns leaves a moment in which a take writes the memory. Host code over
    several buffers keeps them ({!Buffer.val-keep}) and waits for them
    ({!Buffer.wait}) under the keep. Where no other domain may take the memory,
    the reader may use {!Buffer.wait} alone.

    A prepared submission keeps its fixed memory and the buffers its parts name
    for its life ({!Submission.make}). It claims the buffers a submit passes
    only while the submit runs. A take between two submits can kill one of them,
    and the next submit with it then raises [Invalid_argument] for the dead
    buffer. A library that holds buffers it does not own over its submits keeps
    them ({!Buffer.val-keep}) for as long as it holds them, or passes their
    memory to {!Buffer.share}.

    A donor takes its inputs ({!Buffer.take}) before it writes over them, and
    uses the buffers the take returns as buffers it made: it may write them from
    the host, copy into them, submit work on them, export them or share them. An
    input whose buffers lie on several devices, such as the shards of an array
    split across GPUs, is taken whole or not at all, in one call:
    {[
    match Rig.Buffer.take ~why bs with
    | Some bs -> write_in_place bs
    | None -> write_into (List.map fresh bs)
    ]} *)

(** {1:buffers Buffers} *)

(** The type for accesses to memory: what a buffer admits, what a host
    access waits for, and how fixed memory is used ({!Submission.make}). *)
type access =
  | Read  (** Reading. *)
  | Read_write
      (** Reading and writing, which the buffer must admit
          ({!Buffer.val-access}). *)

(** Buffers of device memory.

    A buffer's {e memory} is the whole allocation it lies in. A {e view} is
    a buffer over part of another buffer's bytes, in the same allocation
    ({!Buffer.view}). Views and borrows share their memory's stamps and
    claims, so work through any of them is work on that allocation. rig does
    not interpret the bytes.

    A device's work addresses only buffers on that device. To use another
    device's memory, a submission names a borrow of it, which exists where the
    device can map that memory ({!Rig.reaches}). A {e mapping} is the access to
    an allocation that a device's driver makes for the device. A borrow that
    needs one holds the borrowing device's mapping of the allocation, which
    every live borrow of it on that device shares. The first borrow that needs
    a mapping pays for the mapping. The device's driver maps the pages and
    locks them where the device needs that. The mapping lasts while a borrow
    holding it lives. Once the last has ended ({!Buffer.unborrow}) or been
    collected, rig releases the mapping after the borrowing device has run the
    work submitted until then. When the allocation returns, rig releases its
    mappings the same way and gives it back after them. A lost device keeps its
    mappings until it has stopped ({!Rig.section-stops}). Empty memory borrows
    on every device of its machine but an io device, whatever {!Rig.reaches}
    says, and an io device's on every other device.

    {!Buffer.create}, {!Buffer.of_string}, {!Buffer.of_bigarray} and
    {!Buffer.of_io} make an allocation, with empty stamps, and
    {!Buffer.view} and {!Buffer.borrow} make further buffers over it. Its
    stamps order its uses ({!Rig.section-order}), and it returns as
    {!Rig.section-reclaim} states. *)
module Buffer : sig
  type device := t

  type t
  (** The type for buffers. Compare buffers with [==]. Polymorphic
      comparison does not look at their bytes: [compare] terminates, with an
      order that says nothing about contents, and [(=)] raises
      [Invalid_argument] when it reaches two buffers of one device, a buffer
      and itself included, and finds buffers of different devices unequal.
      [Hashtbl.hash] depends on a buffer's range and on its memory's
      addresses and state, which can change while the buffer lives, as when
      a device first borrows host memory. *)

  (** {1:making Making buffers} *)

  val paged_from : int
  (** [paged_from] is the least size of a buffer of {!Rig.host} that {!create}
      starts on a page, so that devices can {!borrow} it: 64 KiB, or four
      of the host's pages where those are more, as on 64 KiB pages. Starting on
      a page costs up to a page of slack, at most a quarter of the buffer. *)

  val create : ?memory:memory -> device -> int -> t
  (** [create d n] is a buffer of [n] new bytes of [d]'s memory of kind [memory]
      (defaults to [Device]), with unspecified contents. An empty buffer
      allocates nothing. A non-empty one starts on [d]'s {!alignment}, and its
      memory runs on to whole words ({!Rig.section-words}). A host buffer of at
      least {!paged_from} bytes starts on a page, so devices can {!borrow} it,
      and on Linux lies apart from the C library's heap ({!Rig.section-stops});
      a smaller one of at least 128 bytes starts on 128 bytes, so threads that
      write it in pieces of whole 128-byte blocks share no cache line, on Apple
      silicon's 128-byte lines or x86's 64-byte ones.

      Raises [Invalid_argument] if [n < 0], if [memory] is [Pinned] and the
      host addresses [d]'s memory, if [memory] is [Mapped] and [d] has none
      ({!Rig.offers}), or if [n > 0] and [d] is an io device, which makes
      no memory ({!of_io}), and {!Lost} if [d] is lost or its driver faults
      during the allocation. *)

  val of_string : string -> t
  (** [of_string s] is a buffer on {!host} holding [s]'s bytes, placed as
      {!create} places a host buffer. *)

  val of_bigarray : ('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> t
  (** [of_bigarray ba] is a buffer on {!host} over [ba]'s bytes, without a copy.
      It keeps [ba] reachable, and its memory is outside the claims
      ({!Rig.section-claims}). Each call makes a new allocation with stamps of
      its own, even over bytes another call wraps, so rig does not order work
      through one such buffer with work through the other. Wrap an array once
      and share the buffer through {!view} and {!borrow}. *)

  val of_io :
    device ->
    (module Rig_edge.Io with type region = 'r) ->
    'r ->
    access:access ->
    int ->
    t
  (** [of_io d (module I) r ~access n] is a buffer of the io device [d] over
      the [n] bytes of [r], a {e region} of the io library [I]. A region is
      memory as its library represents it, such as an open file. Its memory
      admits [access], which is [Read] for a region given for reading, such
      as a file opened read-only. Its memory is outside the claims
      ({!Rig.section-claims}), and [r] returns to [I.free]
      ({!Rig_edge.Io.free}) once unreachable.

      Raises [Invalid_argument] if [d] is not an io device or [n < 0], and
      {!Lost} if [d] is lost or closed. *)

  val view : t -> first:int -> length:int -> t
  (** [view b ~first ~length] is the [length] bytes of [b] from its byte
      [first] on, in [b]'s memory.

      Raises [Invalid_argument] if [b] is dead, [first] or [length] is
      negative, or the bytes do not lie inside [b]'s. *)

  val borrow : device -> t -> t option
  (** [borrow d b] is a buffer on [d] over [b]'s bytes, without a copy, or
      [None] if [d] cannot map [b]'s memory ({!Rig.reaches}) or its driver never
      maps it, such as pages mapped read-only. [d] maps the memory of every
      device it reaches, and a device that reaches {!host}'s memory also maps
      other memory of its machine that the host addresses, an io device's memory
      through its pages included ({!Rig_edge.Io.pages}). A driver's device maps
      memory that the host addresses, other than its own driver's, only where it
      starts on a page, and none that {!create} made on {!host} or on a
      {!software} device with fewer than {!paged_from} bytes, wherever it
      starts. It is [Some b] for [b] on [d]. The borrow keeps [b] reachable and
      shares its memory, so work through it is ordered as work on [b], and a
      borrow of a borrow maps the memory the first one maps.

      Raises [Invalid_argument] if [b] is dead; {!Lost} if [d] is
      lost or its driver faults during the borrow; {!Rig.Out_of_memory} if
      [d]'s driver has no room for the mapping ({!Rig.section-reclaim}); and
      [Sys_error] if asking an io library for [b]'s pages fails transiently
      ({!Rig_edge.Io.pages}). *)

  val free : ?why:string -> t -> bool
  (** [free ~why b] tries to return [b]'s memory early, and is [false], changing
      nothing, where {!take}[ ~why [b]] would be [None]: [b] does not span its
      memory ({!spans}), something else claims it, it is outside the claims, or
      it admits only [Read] ({!Rig.section-claims}). Otherwise every live buffer
      over the memory is dead with the reason [why] (["freed"] by default),
      which {!dead} then answers, the memory returns once the work using it is
      done, as collected memory does ({!Rig.section-reclaim}), and it is [true].

      Raises [Invalid_argument] if [b] is dead. *)

  val unborrow : ?why:string -> t -> bool
  (** [unborrow ~why b] tries to end the borrow [b] early, and is [false],
      changing nothing, if a claim through the borrow or one of its views keeps
      it, such as a host access or a submit on another domain, or a prepared
      submission that names it ({!val-keep}). Otherwise every live buffer of the
      borrow, its views included, is dead with the reason [why] (["unborrowed"]
      by default), which {!dead} then answers, the memory and its other buffers
      live on, the borrow's hold of its mapping ends as at its collection, and
      it is [true]. Claims of the memory through its other buffers neither
      refuse it nor see it, and a take or free of the memory on another domain
      waits for the unborrow. A program ends a borrow to unlock host memory it
      keeps.

      Raises [Invalid_argument] if [b] is dead, is not a borrow on a device
      other than its memory's owner, or is a view of part of one. *)

  (** {1:properties Properties}

      These return a value for every buffer, a dead one included, and raise
      nothing. *)

  val device : t -> device
  (** [device b] is the device [b] is on: [d] for a buffer that {!create},
      {!of_io} or {!borrow} made on [d], {!host} for one that {!of_string} or
      {!of_bigarray} made, and its buffer's device for a {!view} and for
      each buffer {!take} returns. *)

  val length : t -> int
  (** [length b] is the number of [b]'s bytes. *)

  val is_borrowed : t -> bool
  (** [is_borrowed b] is [true] iff [b] lies over memory that something other
      than [b]'s device holds, either a bigarray ({!of_bigarray}) or another
      device's memory ({!borrow}). *)

  val spans : t -> bool
  (** [spans b] is [true] iff [b]'s bytes are all of its memory, as for a
      buffer {!create}, {!of_string}, {!of_bigarray} or {!of_io} made, a
      borrow of one, or a view of all of one. *)

  val same_allocation : t -> t -> bool
  (** [same_allocation a b] is [true] iff [a] and [b] belong to one allocation
      ({!Rig.section-words}). Views and borrows keep their buffer's allocation,
      even when empty. A {!take} keeps it too, so its result and the dead
      original still belong to one allocation. Two calls of {!of_bigarray} make
      distinct allocations even over the same bytes. *)

  val overlaps : t -> t -> bool
  (** [overlaps b b'] is [true] iff [b] and [b'] share memory: they hold
      bytes of one word ({!Rig.section-words}), through views of one
      allocation, a borrow and the memory it maps, or two bigarrays over
      bytes of one word. An empty buffer overlaps nothing. A
      buffer {!val-free} killed keeps its place, which memory made since may
      take. *)

  val share_byte : t -> t -> bool
  (** [share_byte b b'] is [true] iff [b] and [b'] share a byte of memory,
      seen as {!overlaps} sees it, where {!overlaps} holds too. A copy
      refuses two buffers that share a byte. *)

  val access : t -> access
  (** [access b] is the access [b] admits, which its views and borrows
      admit too. It is what [b]'s memory admits: [Read_write] for memory
      {!create}, {!of_string} and {!of_bigarray} make, what {!of_io} was
      given, and [Read_write] for each buffer {!take} returns.

      rig never writes through a [Read] buffer, and refuses a copy or work
      that would ({!copy}, {!Submission.make}, {!submit}), and {!write} of
      it raises. A write through an array {!export} made breaks this, and
      reads of the memory then see unspecified bytes. A library that writes
      its caller's buffer checks this first, so that it reports the error
      itself. *)

  val dead : t -> string option
  (** [dead b] is [Some why] if [b] is dead, where [why] is the reason of the
      call that killed it: the take or free of its memory ({!take}, {!val-free})
      or the end of its borrow ({!unborrow}). It is [None] otherwise. A library
      that receives a buffer checks it first, so that it reports the error
      itself. *)

  (** {1:host_access Host access}

      The host reads and writes a buffer's bytes in place where it
      {e addresses} the buffer's memory: memory on {!host}, a borrow on
      {!host} included, and memory of a device of this machine that has a
      host address, such as a {!software} device's. {!write} also writes
      [Mapped] memory of a device of this machine, through its window. {!read}
      and {!write} take a read claim on the memory, so that no take
      writes it meanwhile ({!Rig.section-claims}), wait for the work the
      access follows, call their function on the bytes, then release the
      claim when it returns or raises, after the flush of a window {!write}
      wrote. The bytes are an array of [length b /
      Bigarray.kind_size_in_bytes k] elements of kind [k], in the host's byte
      order, without a copy, and are ordered only during the call. An empty
      buffer is an empty array, whatever its memory. {!export} waits itself,
      and {!wait} orders other host code. Host access takes no value and
      adds no point to the stamps. The blits and {!fill}
      ({!section-copying}) copy bytes to and from any memory, the host's or
      not.

      A wait covers only the work submitted before it returns
      ({!Rig.section-order}), and work submitted while the function of
      {!read} or {!write} runs is not ordered after its accesses. Host
      access from several domains needs its own synchronization.

      {!read}, {!write} and {!export} raise [Invalid_argument] if [b] is
      dead, its bytes are not a whole number of elements of [k], [b] has
      bytes that the host does not address, other than those of [Mapped]
      memory for {!write}, or that do not start at a multiple of the
      elements' size (of one component's size for complex kinds). *)

  val wait : t -> access -> unit
  (** [wait b access] returns once the work that a host access [access] of
      [b] must follow is done. For [Read] it waits for every device's last
      write of [b]'s memory, and for [Read_write] for every use of it by any
      device. It allocates nothing when that work is already done.
      {ul
      {- Host memory and an io device's memory have work to wait for only
         where a device borrowed them.}
      {- It does not wait for work through {!Submission.unordered} refs,
         which the caller orders.}
      {- It takes no claim, so a take on another domain may write the
         memory once it returns, which {!read}, {!write}, the copies, the
         blits and {!fill} prevent.}}

      Raises [Invalid_argument] if [b] is dead, and {!Lost} where
      {!Rig.section-loss_memory} says, before it waits on any device if the
      loss came first. *)

  val reached : t -> access -> bool
  (** [reached b access] is [true] iff {!wait}[ b access] would return
      without blocking, as the work it waits for is done. Host access then
      follows that work as after {!wait}. Otherwise it commits that work on
      each of its devices as {!Point.reached} does, blocking as that commit
      blocks, so a loop on it ends once the work runs. It allocates
      nothing.

      Raises [Invalid_argument] if [b] is dead, and {!Lost} where {!wait}
      does. *)

  val read :
    t ->
    ('a, 'b) Bigarray.kind ->
    (('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> 'c) ->
    'c
  (** [read b k f] is [f a], where [a] is [b]'s bytes as elements of [k],
      once every device's last write of [b]'s memory is done. [a] is the
      memory itself, so the host must address it where [b] has bytes;
      {!blit_to_bytes} copies out of any memory. [f] must not write through
      [a], since work that reads the memory may still run, and must not keep
      [a] after it returns, since nothing orders a later access through it. *)

  val write :
    t ->
    ('a, 'b) Bigarray.kind ->
    (('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> 'c) ->
    'c
  (** [write b k f] is [f a], where [a] is [b]'s bytes as elements of [k],
      once every use of [b]'s memory is done. Work submitted after [write]
      returns sees [f]'s writes. [f] must not keep [a] after it returns,
      since nothing orders a later access through it. For [Mapped] memory,
      [a] is its window, which the host writes fast and reads slowly. Once
      [f] returns or raises, [write] flushes the stores the calling thread
      made through [a] inside [f], and only those: other threads must not
      write through [a], and a store through [a] after that reaches no later
      work. A {!Rig.close} of [b]'s device waits for that flush, and one
      called from [f] raises [Invalid_argument] ({!Rig.close}).

      Raises [Invalid_argument] also if [b] admits only [Read]
      ({!val-access}), and {!Lost} if [b]'s device is lost before [f] is
      called or its driver faults in the flush. Where [f] and the flush both
      raise, [f]'s exception passes. *)

  val export :
    t -> ('a, 'b) Bigarray.kind -> ('a, 'b, Bigarray.c_layout) Bigarray.Array1.t
  (** [export b k] is [b]'s bytes as elements of [k] for good, once every use
      of [b]'s memory is done, for code that keeps them, such as a library's
      array. The array keeps the memory alive while it is reachable. From
      then on the memory is outside the claims ({!share}), and the caller
      orders access through the array with later work, as for
      {!of_bigarray}. The array reads without any check of loss
      ({!Rig.section-loss_memory}).

      Raises [Invalid_argument] also if [b]'s memory is not {!host}'s, which
      {!create} made on {!host}, or {!of_string} or {!of_bigarray} made.
      Another device's memory is refused even where the host addresses it,
      since every use of a lost device's memory raises {!Lost}
      ({!Rig.section-loss_memory}) and reads through an array cannot. *)

  (** {1:copying Copying}

      A copy is ordered as work that reads its source and writes its
      destination. Where the host addresses both sides, or one side is an io
      device's memory and the host addresses the other, the host or the io
      device copies. The host also copies from memory it addresses into [Mapped]
      memory of this machine, through its window, which it flushes before the
      copy returns; a copy out of [Mapped] memory is a device's, as out of
      [Device] memory. Otherwise a device copies on its {e copy engine}, the
      queue that its driver names in [copy_engine] ({!Rig_edge.type-facts}), and
      the copy takes the next value of that device's timeline
      ({!Rig.submitted}). Where that device runs no copy and its side of the
      copy is a borrow on it, the device whose memory it borrows copies instead.
      On another machine, a device of that machine copies.

      A borrow of an io device's memory is its pages, whose reads by the
      host or by work are as its io library states once the object behind
      them changes, such as a file that a truncation cut short ([Rig_disk]).
      Memory an io device owns, its own or a borrow of its pages
      ({!borrow}), moves only through its io library's read or write. A
      copy from or into it never reads or writes the pages, and no device
      maps them for it, so a copy from a file cut short raises what the io
      library's read raises. Two allocations of one object, such as two
      opens of one file, are two memories that share no byte ({!overlaps}).
      A program must not copy between bytes of the object that both name,
      whose result is unspecified.

      A device copies directly between memory on it, its own or a borrow on it,
      and memory the host does not page that the device maps, which is another
      device's memory of its driver and another driver's memory that the host
      addresses, such as its [Pinned] memory. Such a mapping lasts until the
      memory returns, also where a borrow made it.

      Memory the host pages (the host's own, a bigarray's, an exported
      array's and a software device's) reaches the copy engine of a device of
      this machine through a borrow on that device that the copy names
      ({!borrow}). A copy that names the memory itself passes through
      staging memory, also while a borrow of it lives.

      Any other copy passes through {e staging memory}, host memory that rig
      makes in allocations of at most 32 MiB, each at the first copy whose bytes
      need it, and maps on each device that copies through it for the
      allocation's life. Between a device and memory the host pages, the host
      moves the bytes into or out of staging memory before the call returns.
      Such a copy is synchronous for the host and slower than a copy through a
      borrow of the same memory, which takes the device's direct route once the
      borrow has paid for its mapping. A program that copies one allocation many
      times borrows it once and copies through the borrow.

      A copy holds one allocation, or two for more than 32 MiB, until the
      transfers the host makes for it are done. A copy of at most 32 MiB whose
      bytes the host writes into staging memory puts them after the bytes
      earlier such copies put in an allocation that no copy holds, where it has
      room, and waits for no work there; once rig has seen that allocation's
      work done, it puts them at its start. Where none has room, it takes an
      allocation large enough whose work is done; else, while no allocation that
      no copy holds has 32 MiB, a new one; else the one large enough whose bytes
      were placed from its start longest ago, and waits for its work. A copy
      whose bytes a device writes into staging memory takes an allocation large
      enough whose work is done, or a new one, and no copy puts bytes after
      them. Staging memory so grows by at most 64 MiB for each copy holding it
      at once, by at most 64 MiB in all for copies whose bytes the host wrote
      into it and whose work is still queued, and by at most 64 MiB for each
      copy whose bytes a device wrote into it and whose work is still queued.
      A copy of more than 32 MiB whose bytes the host writes waits
      before it reuses one of its two allocations until the work that last read
      it is done; where a device writes them, its queue waits.

      A copy's allocations serve the copies after it. Staging memory that no
      copy holds stays until rig returns it: at {!free_cache} of its device
      ({!host} for host memory), at a {!set_budget} that leaves that device over
      its budget, from reclamation's second round, and when a driver has no room
      for a mapping ({!Rig.section-reclaim}). Copies that run one after another,
      or several at a time over and over, so keep theirs. An allocation returns
      once the work that used it is done.

      A device that maps no host memory ([maps_host] in
      {!Rig_edge.type-facts}) stages through memory of its own that both it
      and the host address, its [Pinned] memory, or its own memory where
      the host addresses it, kept and returned in the same way, and returned
      too once the device is lost and has stopped. Between two such devices, the
      host copies from one device's staging memory into the other's.

      The blits copy between a buffer and an OCaml string or bytes, and
      {!submit_fill} and {!fill} set a buffer's bytes. They are ordered as
      copies. Where the host addresses the buffer ({!section-host_access})
      and no io device owns its memory, the host copies or sets the bytes
      once the work the copy follows is done, as it writes [Mapped] memory
      for {!blit_from_string} and the fills. Otherwise the blits' bytes pass
      through staging memory, and a device copies them to or from the buffer
      as {!copy} does. A fill of memory an io device owns is its io library's
      writes from host memory that holds the byte. Any other fill runs on the
      copy engine of the buffer's device, or, for a borrow on a device that
      runs no copy, of the device whose memory it borrows, and reads no
      memory.

      {!submit_copy} and {!submit_fill} return once their work is queued, as
      {!Rig.submit} returns, with a point that is reached once the work is
      done. {!copy}, {!fill} and the blits return once their bytes are where
      they go.

      A copy, blit or fill holds a read claim on its buffers' memory until it
      returns, so that no take writes the memory meanwhile
      ({!Rig.section-claims}). Work that a copy left queued on a device holds
      none, as no work on a device does: the stamps order a taker's write
      after it. *)

  type box = {
    src_offset : int;  (** The byte of the source where the first row starts. *)
    dst_offset : int;  (** The byte of the destination where it starts. *)
    width : int;  (** The bytes of each row. *)
    rows : int;  (** The number of rows. *)
    src_pitch : int;
        (** The bytes from the start of a row of the source to the start of
            the next. *)
    dst_pitch : int;  (** The same in the destination. *)
  }
  (** The type for boxes: [rows] rows of [width] bytes. Row [i] starts at
      byte [src_offset + i * src_pitch] of the source and at byte
      [dst_offset + i * dst_pitch] of the destination. A box {e fits} a
      source and a destination when its fields are non-negative, each pitch
      is at least [width], and, if it has bytes, its last row ends within
      each side: [src_offset + (rows - 1) * src_pitch + width] is at most
      the source's length, and likewise for the destination, computed
      without overflow. A box of one row is a run of bytes ({!row}). *)

  val row : ?src_offset:int -> ?dst_offset:int -> int -> box
  (** [row ~src_offset ~dst_offset n] is the box of one row of [n] bytes,
      at [src_offset] and [dst_offset] (default to [0]), with pitches of
      [n]. *)

  val submit_copy : src:t -> dst:t -> box array -> Point.t
  (** [submit_copy ~src ~dst boxes] copies the bytes of each box of [boxes] from
      [src] into [dst], one box after the other, and is a point that is reached
      once every byte is there. A byte of [dst] that two boxes write holds the
      later box's byte. The copy is ordered as work that reads [src] and writes
      [dst] ({!Rig.section-order}), and [submit_copy] reads [boxes] once.
      - Where a device copies directly, the copy is one submission on that
        device, or several in order where the driver takes none that large.
        [submit_copy] returns once they are queued, and the point is the last
        one's.
      - Where the copy passes through staging memory, [submit_copy] returns once
        the transfers the host makes are done and the others are queued. The
        point is that of its last transfer, which follows the others.
      - Where the host or an io device copies, [submit_copy] returns once the
        copy is done, and the point is a point of {!Rig.host} that is reached. A
        copy of no bytes returns such a point.

      An io device's library reads the rows of every box in one call, which may
      read them at once, unless two of them write a byte of [dst] in common
      ({!Rig_edge.Io.read}), so many ranges of a file read faster in one copy
      than in a copy each. It blocks where {!Rig.submit} blocks, where the host
      copies after the work the copy follows, where a transfer into staging
      memory waits for the work that last read that memory, and where the host
      moves bytes out of staging memory after a device's transfer into it, which
      it waits for. A device of another machine queues a copy into memory the
      host pages and does not wait. It allocates.

      Memory outside the claims, such as a bigarray's ({!of_bigarray}) or
      an exported array's ({!export}), is read and written by the copy until
      its point is reached, so a program orders its own access through such
      an array after the point.

      Raises [Invalid_argument] if [src] or [dst] is dead, they share a byte of
      memory, a box does not fit them, [dst] admits only [Read], one side is an
      io device's memory and the other a borrow of it, the copy has bytes and no
      device can copy between the two sides, or one row of a box fits in no
      submission of the device's driver. Raises {!Lost} if a device that runs a
      transfer is lost before its submission, or its submission loses it, or
      while the host waits for a transfer it moves bytes after; {!Out_of_memory}
      if staging memory cannot be allocated or mapped ({!Rig.section-reclaim}),
      or the device's queues must grow for a submission and it has no memory for
      the growth ({!Rig.submit}); and what an io library's read or write raises.
      Where it raises after it queued some of the copy's submissions, those
      still run, so [dst] may hold some of the copy's bytes. *)

  val copy : src:t -> dst:t -> unit
  (** [copy ~src ~dst] copies [src]'s bytes into [dst] and returns once they
      are there: {!submit_copy}[ ~src ~dst [| row (length src) |]], then a
      wait for its point, holding its read claims until it returns. Where the
      host copies between memory it addresses, after the work the copy
      follows is done and while no profile is being taken, it allocates
      nothing.

      Raises [Invalid_argument] if they differ in length, and otherwise as
      {!submit_copy} raises. Raises {!Lost} also if the copy is lost during
      the wait. *)

  val blit_from_string : string -> int -> t -> int -> int -> unit
  (** [blit_from_string s i b j n] copies the [n] bytes of [s] from [i] into
      [b] from its byte [j].

      Raises [Invalid_argument] if the ranges are not valid, [b] is dead or
      it admits only [Read], and otherwise as {!copy}[ ~dst:b] raises. *)

  val blit_to_bytes : t -> int -> bytes -> int -> int -> unit
  (** [blit_to_bytes b i s j n] copies the [n] bytes of [b] from its byte [i]
      into [s] from [j].

      Raises [Invalid_argument] if the ranges are not valid or [b] is dead,
      and otherwise as {!copy}[ ~src:b] raises. *)

  val submit_fill : t -> char -> Point.t
  (** [submit_fill b c] sets every byte of [b] to [c], and is a point that is
      reached once they are set, returned as {!submit_copy} returns it.
      {!section-copying} says who sets them.

      Raises [Invalid_argument] if [b] is dead or admits only [Read], or [b] has
      bytes, the host does not address it and no device sets them. Raises
      {!Lost} as {!submit_copy} does, and what an io library's write raises. *)

  val fill : t -> char -> unit
  (** [fill b c] sets every byte of [b] to [c] and returns once they are
      set: {!submit_fill}[ b c], then a wait for its point, holding its read
      claim until it returns.

      Raises as {!submit_fill} raises, and {!Lost} also if the fill is lost
      during the wait. *)

  (** {1:taking Taking and keeping}

      For libraries that write a result over an input, or that hold buffers
      they do not own over calls ({!Rig.section-claims}). *)

  val share : t -> unit
  (** [share b] puts [b]'s memory outside the claims for good, through every
      view and borrow. A library calls it before it hands out a value over
      the memory that its own claims do not track, so that no take writes
      what that value reads. {!export} does the same to the memory it
      exports.

      Raises [Invalid_argument] if [b] is dead. *)

  type keep
  (** The type for keeps: claims on memory that last until they are
      released or their value is unreachable. *)

  val keep : t list -> keep
  (** [keep bs] claims the memory of each of [bs] until {!release} ends the
      keep or, once the keep is unreachable, until the first call that
      moves collected memory after its collection ({!Rig.section-reclaim}).
      No {!take} or {!val-free} of that memory succeeds meanwhile. A library
      that holds buffers it does not own over calls, such as a linked
      program's inputs, keeps them. Each keep allocates a value that the
      collector finalises and a record in the C heap, so a claim for the
      length of one call costs more as a keep than as {!read}'s.

      Raises [Invalid_argument], claiming none of [bs], if a buffer is
      dead. *)

  val release : keep -> unit
  (** [release k] ends [k]'s claims now, so a take that starts after it
      returns finds none of them. A later release of [k], and [k]'s
      collection, then end nothing. It takes no lock, so it may run on any
      domain and in a callback inside a lock ({!Rig.section-domains}). If an
      asynchronous exception interrupts it, the claims it has not ended last
      until a later release or [k]'s collection. *)

  val own : t -> bool
  (** [own b] is [true] iff [b] is live, {!spans} its memory, and nothing else
      claims that memory, as {!take} asks of each of its buffers. A {!take} of
      [b] alone made now then takes the memory, or raises {!Lost} as it does for
      a lost device's memory. [own] claims and changes nothing and raises
      nothing, and it is [false] for a dead buffer. On another domain a claim, a
      keep or a {!share} may follow the answer, and while a take or a
      {!val-free} of the memory, or an {!unborrow} of a borrow of it, runs there
      the answer is [false]. *)

  val take : why:string -> t list -> t list option
  (** [take ~why bs] takes the memory of every buffer of [bs], or of none
      ({!Rig.section-claims}). It is [Some bs'] if each buffer {!spans} its
      memory and nothing else claims any of that memory: no read claim or keep,
      and no memory outside the claims or that admits only [Read]. Every live
      buffer over that memory is dead with the reason [why], which {!dead} then
      answers, and [bs'] holds, in [bs]'s order, the one live buffer over each
      memory, which admits writes. It is [None] otherwise, and changes nothing.
      Two buffers of [bs] over one memory each claim the other's, so [take] is
      [None] for them.

      Raises [Invalid_argument] if a buffer of [bs] is dead, and {!Lost}
      where it would take memory that is a lost device's, or whose work a
      lost device did not reach. *)

  (** {1:low Low level}

      For the libraries that submit work. C code reads a buffer's host
      address, its length, where its bytes lie and the reason it is dead with
      [rig_buffer_host], [rig_buffer_bytes], [rig_buffer_span] and
      [rig_buffer_why], claims its memory with [rig_buffer_claim] and
      [rig_buffer_release], and waits under the claim with [rig_buffer_wait],
      which runs {!wait}. [rig.h] declares them and states each one's contract,
      with those of [rig_buffer_borrowed], [rig_buffers_overlap],
      [rig_buffers_claim] and [rig_buffers_release]. [rig_buffer_host] is [NULL]
      for [Mapped] memory, which the host writes only through rig's calls
      ({!Rig.type-memory}).

      Memory is {e handle-only} when its driver names it by a handle and
      gives it no address ({!Rig_edge.location}). *)

  val phase : t -> int -> int
  (** [phase b n] is the address of [b]'s first byte, in the addresses of [b]'s
      device's work, modulo [n], for [n] a power of two. [b] starts on a
      multiple of [n] iff it is [0]. Handle-only memory has no address here. Its
      allocation starts on the {!alignment} of the device whose memory it is, so
      for an [n] up to that alignment [phase] answers from [b]'s {!offset}. A
      borrow of it answers as its memory does, since a device maps another's
      memory by pages and no device's alignment exceeds a page.

      Raises [Invalid_argument] if [b] is dead or an io device's memory, if
      [n] is not a positive power of two, or if [b] is handle-only and [n]
      exceeds that alignment. *)

  val offset : t -> int
  (** [offset b] is the number of bytes of [b]'s memory before [b]'s first
      byte. *)

  (** The type for how another PCI function of a buffer's machine, such as a
      network adapter, reaches its memory by DMA ({!val-dma}). *)
  type dma = Rig_edge.dma =
    | Bus of (int * int) list
        (** The memory's bus addresses on its machine, as (address, bytes)
            pairs in order, each a multiple of 4096. They hold until the
            process exits. *)
    | Dmabuf of { fd : int; offset : int }
        (** A new dma-buf file descriptor, close-on-exec, which the caller
            owns and closes, and the offset of the allocation's first byte
            in it. The dma-buf keeps the memory until its last reference
            goes, such as a NIC's registration of it. *)

  val dma : t -> fn:string -> (dma, string) result
  (** [dma b ~fn] is how the PCI function at the bus address [fn] of [b]'s
      machine, such as a network adapter, reaches the whole allocation [b]'s
      memory lies in, which starts {!offset} bytes before [b]'s first byte,
      as the driver of the device whose memory it is describes it, or
      [Error why] where that driver cannot ({!Rig_edge.Driver.val-dma}). A
      borrow's answer is its memory's owner's.

      The memory is then outside the claims for good ({!share}), also
      where the driver refused, and once described the allocation never
      returns to its device's cache.

      {b Warning.} No stamp records [fn]'s reads and writes. The caller lets
      [fn] read the memory only once the work that last wrote it is reached,
      and lets work use bytes [fn] wrote only after [fn]'s writes are done,
      submitting that work afterwards. Whether the work of the device whose
      memory it is then reads [fn]'s bytes, its driver states of its own [dma].
      Another device's work through a {!borrow} of the memory may read bytes
      from before [fn]'s writes.

      Raises [Invalid_argument] if [b] is dead or empty, or is {!host}'s, a
      software device's or an io device's memory, or inside a lock
      ({!Rig.section-domains}), and {!Lost} if the device whose memory it is is
      lost. *)

  val handle : t -> nativeint
  (** [handle b] is the driver's object for [b]'s memory
      ({!Rig_edge.location}), such as an [MTLBuffer], which [b] starts
      {!offset} bytes into. It is [0n] for an empty buffer that {!create}
      made on a driver's device.

      {b Warning.} The object lives only while [b] is reachable. Work that
      uses it must keep [b] reachable until the work is done, for example
      with the [keep] of its submission ({!Submission.make}), and must not
      {!val-free} it.

      Raises [Invalid_argument] if [b] is dead, or is {!host}'s or an io
      device's memory, which no driver object names. *)
end

(** {1:submitting Running work}

    A device runs code from an {!Image} loaded on it. A {!Submission}
    describes work for one device once, and {!submit} runs it with one
    submit's buffers and values and returns the point of that work on the
    device's timeline.

    A library runs work like this:
    + It loads an image ({!Image.load}), resolves its functions
      ({!Image.resolve}), and makes a submission of parts that launch them
      ({!Submission.make}).
    + It calls {!submit} with this submit's buffers and each launch's values
      ({!Submission.type-args}): its grid, its threads and its parameters.
    + Once the submission is unreachable, its memory returns after the work of
      its last submit is done, but for the blocks that hold its launches' values
      at a submit, which rig keeps for later submits ({!submit}).

    {!section-host_objects} has an example. *)

(** {2:images Images} *)

(** Code loaded on a device. *)
module Image : sig
  type device := t

  type t
  (** The type for loaded images: a binary in a device's format, whose
      functions that device's work runs. *)

  val load : device -> string -> (t, string) result
  (** [load d binary] loads [binary] on [d], such as a code object for AMD, a
      cubin for NV, a CUDA module for CUDA, a metallib for Metal or a
      relocatable ELF object for {!host} or a {!software} device
      ({!section-host_linking}). Each call loads [binary] again, so that each
      image's module variables are its own ({!section-host_code} for host code).
      Where [d]'s memory holds the code, it counts in [d]'s {!budget}, and
      [load] places it there after the work submitted on [d] before it. Where
      [d]'s copy engine copies it, [load] returns without waiting for that work
      or the copy, and work that runs the image follows the copy. The image
      stays loaded while it is reachable. A call on [d] that finds it collected
      ({!Rig.section-reclaim}) unloads it once the work submitted on [d] before
      that call is done.

      It is [Error why] if [d]'s driver rejects [binary], where [why] is
      [d]'s {!val-name}, then the driver's reason. [d] stays usable.

      Raises [Invalid_argument] if [d] is an io device, which loads no code,
      or its driver places the code in [d]'s memory ([Place] in
      {!Rig_edge.type-code}) where [d] has no copy engine and the host does
      not address that memory; {!Lost} if [d] is lost or its driver faults
      during the load; and {!Rig.Out_of_memory} if [d] has no room for the
      code after the rounds of reclamation ({!Rig.section-reclaim}). *)

  val links : device -> bool
  (** [links d] is [true] iff code compiled for [d]'s host processor runs on
      [d]: [d] is a host or a {!software} device, and rig links host code for
      its host's {!instruction_set}, ["x86_64"], ["arm64"] or, under Linux,
      ["riscv64"] ({!section-host_platforms}). Where it is [false] on a host or
      a software device, a {!load} of host code is [Error] naming the
      instruction set. *)

  val device : t -> device
  (** [device i] is the device [i] is loaded on. *)

  type func
  (** The type for a function of a loaded image. A function keeps its image
      reachable. *)

  val resolve : t -> string -> func option
  (** [resolve i f] is [i]'s function [f], made ready to launch, or [None] if
      [i] has none. The first resolve of [f] makes what its launches need,
      such as its scratch, and waits for what the device makes slowly, as
      Metal compiles a pipeline. It waits as a wait does
      ({!section-domains}): a resolve interrupted while it waits loses
      nothing, and the next resolve of [f] waits for what the first started.
      [i] keeps the device's refusal of [f]: every resolve of [f] on [i]
      raises it, and only a new {!load} of the binary asks the device again.

      Raises [Invalid_argument] if [i]'s device cannot run [f]
      ({!Rig_edge.Driver.entry}), {!Out_of_memory} if the device has no
      memory for what [f]'s launches need after the rounds of reclamation
      ({!section-reclaim}), and {!Lost} if [i]'s device is lost. *)

  val prepare : t -> string -> unit
  (** [prepare i f] may start making [i]'s function [f] ready to launch,
      and returns without waiting. The first {!resolve} of [f] waits for
      what it started and returns or raises what it would have. Preparing
      each function a program launches before resolving any lets a device
      that makes them slowly, as Metal compiles a pipeline, make them
      concurrently; on another device it does nothing. It does nothing if
      [i] has no function [f], or [f] was resolved or prepared, and may wait
      while another domain starts making a function of [i]. What it starts
      is [i]'s until [i] unloads, which waits for none of it.

      Raises {!Lost} if [i]'s device is lost. *)

  val name : func -> string
  (** [name fn] is [fn]'s name in its image. *)

  val image : func -> t
  (** [image fn] is the image [fn] belongs to. *)

  val params : func -> int option
  (** [params fn] is the number of parameter bytes, from byte [0], that [fn]
      reads, or [None] if its driver does not know it. A launch of [fn] must
      give at least that many ({!Submission.launch}). *)

  val threads : func -> int option
  (** [threads fn] is the most threads a group of [fn] may have, or [None]
      if its driver does not know it. {!submit} refuses more. *)

  (** {1:raw Raw function values}

      This value serves code that refers to a function outside a launch's
      parameters, such as an indirect command buffer, a CUDA graph over a
      module's functions, or host code that calls another image's function.
      rig cannot see where such code keeps a value, so it cannot keep the
      image loaded for it. Except for these uses, a launch is better given a
      function's value by an entry ref ({!Submission.entry}), which keeps
      the image. *)

  val entry : func -> int
  (** [entry fn] is the value by which compiled code refers to [fn] (the
      [code] of {!Rig_edge.Driver.entry}), such as a kernel descriptor's
      address, a [CUfunction], an [MTLComputePipelineState] or the address
      of a host function.

      {b Warning.} The value is valid only while [fn] is reachable. Work that
      uses it must keep [fn] reachable until the work is done, for example
      with the [keep] of its submission ({!Submission.make}). *)
end

(** {2:host_code Host code}

    {!host} and a {!software} device run code that the process links from
    relocatable ELF objects, on the host's cores. {!Image.load} on either links
    an object into executable memory ({!section-host_linking}), and the image's
    functions are the named symbols of its executable sections. Linked code
    holds no variables, so the images of one object, on the host and on every
    software device, share one link of it while any of them is reachable: a load
    finds the link, their functions have the same {!Image.entry}, and the memory
    is unmapped once none of them is reachable. The host's queue runs only
    launches; a software device's queues also run C calls and copies. *)

(** {3:host_launches Launches}

    A launch runs on the thread that submits it and on the workers of the
    host's pool, which the host's other parallel code, such as nx's CPU
    kernels, and the launches of every software device share, and it is
    done when {!submit} returns. The submitting domain releases the domain
    lock while the launch runs ({!section-domains}), so other domains run,
    and collect, meanwhile.

    A host function's C type is
    {v void f(const void *params, int64_t first, int64_t end); v}
    [params] points to the launch's parameters, in which each ref holds the
    host address it names ({!Submission.type-ref}). The launch's {e threads}
    are numbered [g * t + i], where [g] is a group's index in the grid with x
    fastest, [t] the threads of a group, and [i] a thread's index in its group
    with x fastest. Each call of [f] runs the threads [first] to [end - 1],
    which are whole groups, and the calls together run each thread once. The
    calls run in any order and in parallel, on at most as many threads as the
    host has performance cores ({!Rig_pool.performance_cores}), so a call must
    not write what another reads. Parts run in turn, but for the launches of one
    {!Submission.at_once}, whose calls run in parallel too. A launch with shared
    memory, with an axis of zero groups or threads, or with more than 2{^62}
    threads never runs, and {!submit} raises. *)

(** {3:host_objects Objects}

    A C compiler makes such an object, for instance with
    {v clang -c -O2 -fPIC --target=x86_64-none-unknown-elf f.c v}
    for an x86_64 host. For an arm64 host the flags are
    [--target=aarch64-none-unknown-elf -ffixed-x18], since macOS and Windows
    reserve the register [x18]. For a riscv64 host they are
    [--target=riscv64-none-unknown-elf -march=rv64gc -mno-relax
    -fno-jump-tables], since the link only fills in addresses: it shortens no
    code, as relaxation asks of one, and subtracts no address from another, as a
    jump table does.

    For instance, this function adds the floats of two arrays into a third:
    {v
    #include <stdint.h>
    struct add { const float *x, *y; float *z; int64_t n; };
    void add(const struct add *p, int64_t first, int64_t end) {
      for (int64_t i = first; i < end && i < p->n; i++)
        p->z[i] = p->x[i] + p->y[i];
    }
    v}
    Loaded once, it runs over [n] floats in 64 groups:
    {[
    let image = Result.get_ok (Rig.Image.load Rig.host obj) in
    let add = Option.get (Rig.Image.resolve image "add") in
    let refs =
      Rig.Submission.[| read 0 ~at:0; read 1 ~at:8; write 2 ~at:16 |]
    in
    let s = Rig.Submission.(make Rig.host [| launch ~refs add ~params:32 |]) in
    let params = Bytes.make 32 '\000' in
    Bytes.set_int64_le params 24 (Int64.of_int n);
    let args =
      Rig.Submission.
        { groups = (64, 1, 1); threads = ((n + 63) / 64, 1, 1); shared = 0;
          params }
    in
    ignore (Rig.submit s ~buffers:[| x; y; z |] ~args:[| args |])
    ]} *)

(** {3:host_linking Linking}

    {!Image.load} on {!host} or a {!software} device links an object that
    meets these rules, and is [Error] for any other:
    {ul
    {- The host is x86_64, arm64 or, under Linux, riscv64, and the object is a
       well-formed 64-bit, little-endian, relocatable ELF object ([ET_REL]) for
       the host's machine ([EM_X86_64], [EM_AARCH64] or [EM_RISCV]).}
    {- No allocated section is writable and not empty, as a [.data] or
       [.bss] in use would be. Code that needs a variable gets it through
       its parameters.}
    {- Each relocation holds its addend in its entry ([SHT_RELA]), is of a
       type listed under {!section-host_relocations}, uses no symbol defined
       outside the image, such as a common or thread-local variable, patches
       inside the image, and has a value that fits its field.}
    {- Each symbol the object refers to and does not define is defined by
       the process ({!section-host_symbols}).}
    {- The image and its stubs fit in [max_int] bytes.}}

    The link lays out the object's allocated sections ([SHF_ALLOC]), its code
    and read-only data, in one image, each at an address that is a multiple
    of its alignment ([sh_addralign]). It writes the image once, applies its
    relocations, then makes the memory executable. The load is [Error] where
    the system refuses it that memory. The memory is never writable and
    executable at the same time ({!section-host_platforms}). *)

(** {3:host_relocations Relocations}

    The relocations are those a compiler emits for position-independent code
    of the small code model, with [-fPIC], that calls functions and reads its
    own data. For a relocation at the place [P] of the image, of the symbol
    whose address is [S], with the addend [A], the link writes:
    {ul
    {- [R_X86_64_PC32]: [S + A - P].}
    {- [R_X86_64_PLT32]: [S + A - P], for a call or jump, through a stub
       when [S] is out of its reach.}
    {- [R_AARCH64_ADR_PREL_PG_HI21]: [Page(S + A) - Page(P)].}
    {- [R_AARCH64_ADD_ABS_LO12_NC], and [R_AARCH64_LDST8_ABS_LO12_NC] to
       [R_AARCH64_LDST128_ABS_LO12_NC] for loads and stores of 8 to 128
       bits: the low 12 bits of [S + A].}
    {- [R_AARCH64_CALL26] and [R_AARCH64_JUMP26]: [S + A - P], through a
       stub when [S] is out of reach.}
    {- [R_RISCV_CALL] and [R_RISCV_CALL_PLT]: [S + A - P] in the two
       instructions at [P], through a stub when [S] is out of reach.}
    {- [R_RISCV_PCREL_HI20]: the upper 20 bits of [S + A - P + 0x800], since
       the lower 12 are signed.}
    {- [R_RISCV_PCREL_LO12_I]: the low 12 bits of the distance that the
       [R_RISCV_PCREL_HI20] at its symbol states.}}

    A stub lies after the image for each symbol the object refers to and does
    not define, with a word that holds the symbol's address. An x86_64 stub
    jumps through the word and uses no register. An arm64 stub loads the word
    into [x17], which a veneer may use, and a riscv64 stub into [t3], as the
    entries of a procedure linkage table do.

    {b References.}
    {ul
    {- The {{:https://gitlab.com/x86-psABIs/x86-64-ABI}x86-64 psABI}, chapter
       4.4: relocation types and their formulas.}
    {- The
       {{:https://github.com/ARM-software/abi-aa/blob/main/aaelf64/aaelf64.rst}
        ELF for the Arm 64-bit Architecture}, section 5.7: relocation types,
       their formulas and fields, and the registers a veneer may use.}
    {- The
       {{:https://github.com/riscv-non-isa/riscv-elf-psabi-doc}RISC-V ELF
        psABI}, "Relocations" and "Procedure Linkage Table".}} *)

(** {3:host_symbols Symbols}

    A symbol the object refers to is its definition in the object, or else
    its definition in the libraries the process loaded into its global
    scope, such as the C and math libraries. A function of another image is
    called through its address, which an entry ref places in the launch's
    parameters ({!Submission.entry}).

    A compiler also calls functions the source does not name, such as
    [__extendhfsf2] where the machine has no instruction for a 16-bit float
    conversion, or [memcpy] for a large copy. The object defines these, or
    they come from the process and follow the process's convention. On x86_64
    Windows that convention differs from that of an object for no system, so
    code for Windows defines every function the compiler calls, or is
    compiled for Windows' convention ({!section-host_abi}). *)

(** {3:host_abi Calling conventions}

    Linked code follows its object's convention. A compiler that targets ELF
    without an operating system uses System V AMD64 on x86_64, AAPCS64 on arm64
    and, for rv64gc, LP64D on riscv64. x86_64 Windows has its own convention,
    but the host still calls a function by System V. A function of the process's
    libraries follows the platform's convention, so on x86_64 Windows linked
    code declares those it calls [__attribute__((ms_abi))], or is compiled for
    Windows' convention, as with [--target=x86_64-w64-windows-gnu-elf
    -mno-stack-arg-probe -mno-red-zone], and declares the functions the host
    calls [__attribute__((sysv_abi))]. Such code's [long] has 32 bits. Code for
    an ELF target probes no stack, and Windows commits a thread's stack one
    guard page at a time, so on Windows a thread's stack is committed, but for
    its last 64 KiB, before the thread first runs linked code. A stack frame of
    any size within it then runs, as elsewhere. *)

(** {3:host_platforms Platform support}

    The host links code on x86_64 and arm64 hosts running Linux, macOS, FreeBSD
    or Windows, and on riscv64 hosts running Linux ({!Image.links}). On arm64
    macOS the code's memory is mapped with [MAP_JIT], whose write protection
    only the linking thread lifts while it writes. Elsewhere the memory is
    mapped writable, then made executable and read-only once written. *)

(** {3:host_macos Executable memory on macOS}

    On macOS, a program built with the hardened runtime maps executable memory
    only with the [com.apple.security.cs.allow-jit] entitlement (arm64) or
    [com.apple.security.cs.allow-unsigned-executable-memory] (x86_64). Without
    it a load is an [Error]. With [com.apple.security.cs.single-jit], a
    process maps executable memory once, so its loads that link after the
    first are [Error]s.

    With [com.apple.security.cs.jit-write-allowlist], the system writes code
    only through functions that the executable, or a library it loaded at
    start-up, lists. rig's C stubs list theirs, so loads work where the stubs
    are linked into the executable: in native programs, and in bytecode ones
    built with [-custom] or [-output-complete-exe]. In a bytecode program
    that loads the stubs at run time, as [ocamlrun] does, the system ends the
    process at its first load. Link the stubs into its executable, or give it
    the [com.apple.security.cs.jit-write-allowlist-freeze-late] entitlement
    and call [pthread_jit_write_freeze_callbacks_np] once the stubs are
    loaded, before its first load. *)

(** {2:prepared Submissions} *)

(** Prepared submissions.

    A submission is work for one device, made of {e parts}, such as copies and
    launches. It is made once and submitted many times. The buffers and the
    launches' values change from one submit to the next, so they are arguments
    of {!submit}. Any number of domains or threads submit one submission
    concurrently, each with its own values.

    A submission's {e fixed memory} is the buffers that every submit uses
    and that neither a part nor a submit names, such as an argument buffer
    and the memory its addresses name. Each is fixed with an access, and
    each submit orders it by that access. A buffer may be fixed in any
    number of submissions.

    Rule 2 of {!Rig.section-order} orders a submission's parts by the memory
    they use. A copy reads its [src] and writes its [dst], words read their
    buffer and use the slots of their [uses] with their access, a buffer ref
    uses its slot as its kind says, and every part uses the fixed memory with
    its access. Two uses may share memory where their buffers share a word
    ({!Buffer.overlaps}), or where either is a slot, whose buffer only a submit
    gives. A {!Submission.unordered} ref orders nothing.

    rig places each part on one of the device's queues, as
    {!Rig_edge.type-queue} states, and orders it after the parts it follows,
    whichever queues run them.

    A submission keeps every buffer and image its parts name, its fixed memory
    and its [keep] reachable while it is reachable, so that memory is never
    freed between {!Submission.make} and a submit. A launch needs no [keep] for
    its image, since an image unloads only once the work submitted before the
    image became unreachable is done ({!Image.load}). {!Rig.section-claims} says
    how a submission and its submits claim them. *)
module Submission : sig
  type device := t

  type t
  (** The type for prepared submissions. *)

  (** {1:refs Refs} *)

  type ref
  (** The type for a launch's or a C call's references to a submit's buffers and
      to functions. A ref places a value in the 8 parameter bytes at [at] when
      the work runs. [at] must be a multiple of 8 and its 8 bytes must lie among
      the part's parameters, and two refs of a part must not share an [at].

      A {e buffer ref} names a {e slot}, an index of {!submit}'s [buffers].
      Its 8 bytes hold a byte offset into the slot's buffer, and when the
      work runs they hold that offset plus the address of the buffer's first
      byte, as the device's work addresses it. Through a buffer ref the work
      may address only the words that hold that buffer's bytes
      ({!Rig.section-words}), and write them only through a {!write} or an
      {!unordered} ref. rig orders the work by its buffer refs and checks
      neither rule.

      {!read}, {!write} and {!unordered} raise [Invalid_argument] if [slot]
      or [at] is negative or [at] is no multiple of 8, and {!entry} if [at]
      is. *)

  val read : int -> at:int -> ref
  (** [read slot ~at] is a ref through which the work reads the buffer
      [slot]. *)

  val write : int -> at:int -> ref
  (** [write slot ~at] is a ref through which the work reads and writes the
      buffer [slot], which must admit writes ({!Buffer.val-access}). *)

  val unordered : int -> at:int -> ref
  (** [unordered slot ~at] is a ref through which the work reads and writes
      the buffer [slot] at any time, ordered only by device order, the
      exception to rule 3 of {!Rig.section-order}. The buffer must admit
      writes. *)

  val entry : Image.func -> at:int -> ref
  (** [entry fn ~at] is a ref whose 8 bytes hold, when the work runs, the
      value by which the device's work refers to [fn] ({!Image.entry}). Each
      submit writes it over the bytes its values put there. The submission
      keeps [fn] reachable, so the work may call [fn] through it. [fn]'s
      image must be loaded on the device. *)

  (** {1:parts Parts} *)

  type part
  (** The type for parts: a piece of a submission's work. *)

  (** The type for the ends of a copy. *)
  type side =
    | Slot of int  (** The buffer a submit passes as this slot ({!submit}). *)
    | Buffer of Buffer.t  (** This buffer, in every submit. *)

  val copy : src:side -> dst:side -> part
  (** [copy ~src ~dst] copies [src]'s bytes into [dst]. The two buffers must
      have one length and share no byte of memory, and [dst] must
      admit writes. Each buffer must be on the device
      ({!Buffer.borrow} puts another device's memory there). On a driver's
      device of another machine, one of the two may instead be memory this
      process's host addresses, whose bytes the device's driver carries. A
      slot's buffer may be such memory only if copies alone name the slot.
      {!make} checks where the ends that are buffers are, and each {!submit}
      checks the ends that are slots, with its buffers.

      Raises [Invalid_argument] if [src] and [dst] are one slot or a slot is
      negative, a buffer end is dead, [dst] is a buffer that admits only
      reads, or both ends are buffers and they differ in length or
      share a byte. *)

  val launch :
    ?refs:ref array -> ?label:string -> Image.func -> params:int -> part
  (** [launch ~refs ~label fn ~params] runs [fn] once, over the grid of groups
      of threads that a submit's values for it set ({!type-args}), with
      [params] bytes of parameters, which those values give, and each of
      [refs] (defaults to [[||]]) placed ({!type-ref}), which [launch] reads
      once. [fn]'s image must be loaded on the device. [label] names the
      launch's work in profiles ({!Profile.event}) and in its refusals; it
      defaults to [fn]'s name ({!Image.name}), and tells apart launches of
      one function.

      Raises [Invalid_argument] if [params] is negative or above
      [2{^31} - 32], the most one block holds ({!Rig.section-valid}), or is
      fewer than the bytes [fn] reads where its driver knows them
      ({!Image.params}); or if two refs share an [at], or a ref's 8 bytes
      lie past [params] or past the bytes [fn] reads. *)

  val at_once : workers:int -> part array -> part
  (** [at_once ~workers launches] is the launches of [launches], each a
      {!launch}, which need no order among themselves. Rule 2 of
      {!Rig.section-order} orders each against every other part of the
      submission, and none against another of them, whatever memory they use. A
      device may run them at the same time or in turn. A submit's [args] and the
      refusals of {!make} count each launch, in order, as a part of its own.

      On the host and on a {!software} device they run as one launch of all
      their groups does ({!section-host_launches}), on at most [workers]
      threads, the submitting one among them. Waking a thread takes longer than
      a short launch, so give as many as the work of all of [launches] repays,
      and [1] where it repays none. A thread may take several groups in one go,
      fewer toward the end, so put the launches whose groups take longest last.
      Other devices do not read [workers].

      {b Warning.} rig cannot check that they are independent. In every submit,
      with the buffers it passes, a byte that one of them writes must not be
      read or written by another: the values of such a byte, and what reads it
      computes, are otherwise unspecified. One buffer passed in two slots counts
      as one.

      Raises [Invalid_argument] if an element is no {!launch}, or if [workers]
      is below [1]. *)

  val c_call : ?refs:ref array -> nativeint -> params:int -> part
  (** [c_call ~refs f ~params] calls the C function at [f], an
      [int f(void *queue, void *arg, uint64_t v)], once at each submit. [v] is
      the work's value. On a device whose driver queues work through its
      vendor's library, [f] adds commands to [queue], which run in the part's
      place among the device's work, and must not wait for them: the driver's
      ABI library says what [queue] is and what [f] may call. On a {!software}
      device, [queue] is [NULL] and [f] does the work itself.

      [arg] is the host address of the argument, the [params] bytes of
      parameters that a submit's values for the C call give ({!type-args}), with
      each of [refs] (defaults to [[||]]) placed ({!type-ref}), and is valid
      only during the call. [f] must call no function of the OCaml runtime,
      since the driver may call it with the runtime released. [f] returns [0],
      or another value for a failure, which loses the device.

      Raises [Invalid_argument] if [params] is negative or above
      [2{^31} - 32], or if two refs share an [at] or a ref's 8 bytes lie past
      [params]. *)

  val words : ?uses:(int * access) array -> Buffer.t -> part
  (** [words ~uses b] places the 32-bit words of [b] on the device's queue, such
      as indirect-buffer or GPFIFO entries. Words may do what rig cannot see,
      such as start a thread trace or invalidate caches before a launch, so rule
      2 of {!Rig.section-order} orders them after every earlier part, and
      {!Rig_edge.type-queue} says which queue runs them. Memory the words
      address is ordered against other work only if it is among the submission's
      fixed memory or in a slot of [uses] (defaults to [[||]]): each pair
      [(slot, access)] says the words use the buffer [slot] with [access], as a
      buffer ref uses its slot ({!type-ref}). On a machine's host ({!host_of}),
      such a slot that no ref or copy names may hold memory of any device of
      that machine, which the words reach by means of their own. The words are
      given no address of these buffers. A driver may bound the words of one
      submission ({!Rig.section-valid}).

      Raises [Invalid_argument] if [b] is dead, the host does not address its
      memory, or its length is no multiple of 4, or if a slot of [uses] is
      negative or appears twice. *)

  (** {1:making Making} *)

  val make :
    ?keep:'a -> ?fixed:(Buffer.t * access) list -> device -> part array -> t
  (** [make ~keep ~fixed d parts] is a submission of [parts] on [d]. Its
      slots are [0] to [n - 1], where [n] is one more than the highest slot
      its buffer refs and copies name, and each submit passes one buffer per
      slot ({!submit}). One buffer may fill several slots. [fixed] (defaults
      to [[]]) is the submission's fixed memory. [make] reads [parts] once,
      and no bytes of the buffers, so a caller may write {!address}es into
      them afterwards.

      [keep] is a value the work uses beyond memory, such as the driver
      objects that an indirect command buffer made. The
      submission keeps it reachable while it is reachable. Once the
      submission is collected, [keep] goes as {!Rig.section-reclaim} states,
      or, on a lost [d] and in a child of [fork], as {!Rig.section-stops}
      states. [keep] orders no memory.
      {!Rig.Submission}'s preamble states how the parts are ordered.

      Raises [Invalid_argument] if the submission would not be valid
      ({!Rig.section-valid}), and {!Lost} if [d] is lost. *)

  val address : t -> Buffer.t -> int
  (** [address s b] is the address of [b]'s first byte as the work of [s]'s
      device addresses it, where [b]'s bytes lie within a buffer of [s]'s
      fixed memory. A caller writes it into a submit's [params]
      ({!type-args}) or into memory [s] fixes, such as an argument buffer or
      a replay's commands, before the submit that reads it. An empty buffer
      that {!Buffer.create} made on a driver's device has the address [0].
      An address fits in the 62 bits of an [int]'s non-negative range.

      Raises [Invalid_argument] if [b] is dead or handle-only memory
      ({!Buffer.section-low}), or no buffer of [s]'s fixed memory holds [b]'s
      bytes. *)

  (** {1:values Values} *)

  type args = {
    groups : int * int * int;
        (** The grid: its groups along x, y and z. *)
    threads : int * int * int;
        (** The threads of each group along x, y and z. *)
    shared : int;  (** The dynamic shared memory of each group, in bytes. *)
    params : Bytes.t;  (** The first bytes of the parameters. *)
  }
  (** The type for the values that one launch or C call reads at a {!submit}. A
      C call reads only [params].

      [params] are the first bytes of the part's parameters as its function
      reads them, little-endian, as [Bytes.set_int64_le] writes them. The
      parameters past them read [0]. At a buffer ref's [at], the 8 bytes hold
      the offset into its buffer ({!type-ref}), read the same way; at an entry
      ref's, the submit writes the function's value over them ({!entry}).

      A caller that submits with the same grid again keeps its values and
      rewrites their [params] in place between submits, which allocates
      nothing, since {!submit} copies them before it returns. *)
end

(** {3:valid Valid submissions}

    A submission is {e valid} when its device runs submitted work and has a
    queue for each of its parts, as {!Rig.Submission} places them; its images
    are live; its parts' buffers and its fixed memory are live and on the
    device, but as {!Submission.copy} and {!Submission.words} admit; no fixed
    buffer it writes admits only [Read]; every slot below the highest is named,
    and none by both an {!Submission.unordered} ref and an ordered use; and the
    blocks of its launches and C calls, which hold a submit's values, take at
    most [2{^32} - 1] bytes, each block 32 bytes and twice its parameters
    rounded up to a multiple of 16. {!Submission.make} raises for each.

    A submit is valid when it passes one buffer per slot and one value per
    launch or C call; no value's [params] is longer than its part's parameters;
    each size of a launch's grid, threads and shared memory lies in [0] to
    [2{^32} - 1], and its threads per group are at most what its function runs,
    where its driver knows it ({!Image.threads}); no buffer its work uses is
    dead; each buffer is on the device ({!Buffer.borrow}), but as
    {!Submission.copy} and {!Submission.words} admit; it writes through no
    [Read] buffer ({!Buffer.val-access}); each copy's two buffers have one
    length and share no byte; no ref names handle-only memory
    ({!Buffer.section-low}); and its driver can run the work
    ({!Rig_edge.section-calls}). A driver may bound the words one submission
    places on its queues, its own packets' included, where its queues cannot
    grow past a size, as its interface states. {!submit} raises for each. *)

(** {2:submits Submitting}

    A submit's work is ordered by the rules of {!section-order}. The device's
    queue waits for another device's point where its driver supports that
    ({!Rig_edge.type-facts}). Otherwise {!submit} waits for the point on the
    host. The work follows a point of its own device by device order, and
    nothing waits for that point. A submit for which the driver's [room] finds
    no room on the device's queues waits until the device has reached one more
    value, and asks again, holding no lock while it waits. A driver may instead
    block in its [submit] until the work fits, as Metal's does, and other
    submits and commits on the device then wait for it ({!section-domains}).

    A submit copies its values into blocks that rig keeps for later submits: as
    many sets as submits and {!free_cache}s of {!host} were ever under way
    concurrently, each as large as the largest submission it served
    ({!section-valid}), until a {!free_cache} of {!host} frees the sets no
    submit holds. A [params] shorter than its part costs its own bytes and those
    an earlier submit of the same blocks may have written past them, which the
    submit sets back to [0]. *)

val submit :
  Submission.t ->
  buffers:Buffer.t array ->
  args:Submission.args array ->
  Point.t
(** [submit s ~buffers ~args] runs the work of [s] once and returns its point
    [(d, v)], where [d] is [s]'s device and [v] is one more than
    {!submitted}[ d]. The work uses [buffers.(i)] as its slot [i]
    ({!Submission.make}), and its [j]th launch or C call, in the order of [s]'s
    parts, reads [args.(j)]. A submission with no launch or C call takes [[||]].

    [submit] reads each element of [buffers] once, and uses the elements of
    [args] that it checked, so a store into either array from another domain or
    a callback while [submit] runs gives it the old element or the new, never
    one it did not check, and a refusal names the values it refuses. The bytes
    of a [params] written meanwhile are some of each. [submit] copies the values
    before it returns, so a change to them afterwards changes nothing of [v]'s
    work.

    [submit] blocks while [d]'s queues have no room for the work, while it waits
    for a point on the host, and where its driver's interface says it blocks, as
    some do while a profile is being taken. Where the work exceeds [d]'s queues
    and its driver grows them ({!Rig_edge.Driver.grow}), [submit] grows them
    first. Other submits on [d] go on meanwhile and may take earlier values, and
    a growth short of memory fails no other submit. [submit] allocates nothing
    unless it waits, a profile is being taken or [d]'s queues grow. On {!host}
    and a {!software} device, [v]'s work is done when [submit] returns.

    Raises [Invalid_argument] if the submit would not be valid
    ({!section-valid}). Raises [Stdlib.Out_of_memory] if the host has no memory
    for the submit's state, its blocks included. Raises {!Out_of_memory} if
    [d]'s queues must grow for the work and [d] has no memory for the growth
    after the rounds of reclamation ({!section-reclaim}). Raises {!Lost} if [d]
    is lost before [submit] returns, or if its driver fails to take the work. A
    submit after [d]'s value [2]{^ 47}[ - 1], the last a point holds, loses [d]
    with that reason and assigns nothing. *)

(** {1:per_device Values per device}

    A library keeps values per device under a {e key}, such as the image it
    loaded on each device and the workspace its code uses there. A key's value
    on a device is what the key's [init] makes at the first {!Local.get} on that
    device ({!Local.new_key}), and it lives as long as the device. Once the
    device's driver's stop ({!Rig_edge.Driver.val-stop}) has returned, rig drops
    the value, so the memory it holds can return, and {!close} returns after the
    drop. A reopened name is a new device, with values of its own. *)

module Local : sig
  type device := t

  type 'a key
  (** The type for keys of values of type ['a] kept per device. *)

  val new_key : (device -> 'a) -> 'a key
  (** [new_key init] is a key whose value on a device [d] is [init d]. A key
      is never freed, so a library must make its keys once, such as at a
      module's top level. *)

  val get : 'a key -> device -> 'a
  (** [get k d] is [k]'s value on [d]. The first get of [k] on [d] runs
      [init d] and stores its result, which every later get answers. A get
      that finds its value takes no lock and allocates nothing.
      {ul
      {- [init d] runs on the calling domain holding no lock of rig's, so it
         may call any of rig's functions, [get] of any key included.}
      {- Gets that race on a device with no value may each run [init d]. The
         first value stored is kept and every get answers it, so [init] makes
         values of which a spare is harmless.}
      {- An [init] that gets [k] on [d] runs a nested [init], whose value is
         stored first, so both gets answer it.}
      {- If [init d] raises, [get] raises it and stores nothing.}}

      Raises {!Lost} if [d] is lost, also when the loss comes while [init d]
      runs and no other get stored a value first. *)
end

(** {1:profiles Profiles} *)

(** Profiles of devices' work.

    A profile of every device is taken while a function runs
    ({!Profile.take}). Profiles nest and overlap, in any domains, and each
    holds the events recorded while it is taken. An operation that takes
    time, a submit or a copy, is recorded in the profiles being taken when
    it is asked that are still taken when it is recorded, and in none
    started after it was asked.
    Every time is on the host's clock ({!Rig_clock}). When no profile is
    being taken, recording costs one atomic read and allocates nothing.
    Taking a profile may slow the submits of a device whose driver times its
    work, as the driver's interface states. *)
module Profile : sig
  type device := t

  (** The type for profile events. Times are in nanoseconds.
      rig records a submission's work, spans, allocations, loads and copies.
      A device whose driver measures its launches' counters records
      [Counters] and [Unmeasured] events, as its driver's interface states.
      A library whose compiled code measures its work, such as with a
      device's thread traces, records [Trace] events ({!record}). *)
  type event =
    | Work of {
        point : Point.t;  (** The submit's point ({!submit}). *)
        device : device;
        lane : string;  (** Its track within the device. *)
        name : string;
        start : int;
        stop : int;
      }
        (** A submission's work on a lane of its device, from when the device
            started it to when the device ended all its parts' work, on the lane
            of the queue its first part ran on, such as ["COMPUTE:0"]
            ({!Rig_edge.type-queue}). Each submission with parts records it. It
            is named after its launches, each by its label
            ({!Submission.launch}), in the order of its parts, joined by [", "],
            or, with no launch, after its first part's kind, ["copies"],
            ["c_calls"] or ["words"]. A device whose driver cannot time a
            submission's work records none of it, nor does one whose driver
            finds the work's converted times outside the host's window around
            it, from the submit to their conversion, by more than the driver
            states. A device of another machine ({!host_of}) records none.

            The driver's interface states how exact the times are
            ({!Rig_clock}). *)
    | Span of {
        device : device;
        lane : string;  (** Its track within the device. *)
        name : string;
        start : int;
        stop : int;
      }
        (** Host code that {!span} timed, on the calling domain's lane of
            {!host}: ["domain 0"], ["domain 1"], …. *)
    | Allocation of { device : device; time : int; allocated : int }
        (** The bytes of memory [device] allocated from [time] on. *)
    | Load of { image : Image.t; binary : string; time : int }
        (** An image loaded. *)
    | Counters of {
        device : device;
        name : string;
        start : int;
        stop : int;
        counters : (string * int array) list;
            (** Each counter's name and its count during the run, one per unit
                of the hardware that counts it. *)
      }
        (** The counters of a run of a launch, [name] its label
            ({!Submission.launch}). *)
    | Trace of {
        device : device;
        name : string;
        start : int;
        stop : int;
        part : int;  (** The index of the device's unit that wrote it. *)
        data : string;  (** The trace as the device wrote it. *)
      }  (** The thread trace that a unit of a device wrote during a run. *)
    | Unmeasured of { device : device; time : int; runs : int }
        (** [runs] runs of functions on [device], submitted while a profile
            was taken, whose counters its driver could not measure, as the
            driver's interface states. [time] is the end of their
            submission's work, or when rig read them where the device could
            not time that work. *)
    | Copy of {
        src : device;
        dst : device;
        bytes : int;
        point : Point.t option;
            (** [Some p] for a copy a device runs, [p] its submission's point,
                and [None] for a copy the host or an io device runs. *)
        start : int;
        stop : int;
      }
        (** A transfer of [bytes] from [src]'s memory to [dst]'s: a copy part
            of a submission ({!Submission.copy}), rig's own and those of a
            {!Buffer.submit_copy} among them, or a copy the host or an io
            device runs. A box ({!Buffer.type-box}) records the bytes of its
            rows. [src] and [dst] are the devices in whose {!allocated} count
            the memory the bytes leave and reach lies ({!section-reclaim}),
            or the device whose memory it is where it counts in none. So a
            {!Buffer.borrow} names the device whose memory it borrows, and
            [Pinned] memory the device whose budget it counts in.

            Each copy part of a submission records an event with the times
            of the submission's [Work] where its device times the work.
            Otherwise the event starts when the copy was asked, at the
            submit. It ends when the copy ended where the submit runs it, as
            for a copy the host or an io device runs, and otherwise when
            {!take} reads that it is done, so the event then lasts at least
            as long as the copy. A copy through staging memory records each
            piece into and out of it, with {!host} as one side, and no event
            of its own. A fill
            ({!Buffer.submit_fill}) moves no bytes from memory and records
            none: where a device runs it, its submission's [Work] is named
            ["copies"]. *)

  val take : (unit -> 'a) -> 'a * event list
  (** [take f] is [f ()] and the events recorded while it ran, in time order
      and, at equal times, longest first, then in the order they were
      recorded. Before it returns it waits for the work whose events are
      still to be read, such as the submissions made while it ran. If [f]
      raises, [take] discards the events and raises the exception again with
      its backtrace.

      Raises {!Lost} naming a device whose events are still to be read if it
      is lost before they are read, having discarded the events. That device
      may be any whose work was recorded while [f] ran, another domain's
      included. A {!close} first reads its device's events of completed
      work, so a device that [f] closes raises nothing. An event that
      another domain's [take] has begun to read when the close starts stays
      that [take]'s, which then raises the close's {!Lost}. *)

  val enabled : unit -> bool
  (** [enabled ()] is [true] iff some profile is being taken. *)

  val record : event -> unit
  (** [record e] adds [e] to each profile being taken when it is called, so
      {!take} returns it among rig's own events, in time order. It records
      nothing while no profile is being taken, so counters a library reads after
      [take] has returned join no profile, even one of the work they count. The
      times of [e] must be on the host's clock ({!Rig_clock}). *)

  val span : string -> (unit -> 'a) -> 'a
  (** [span name f] is [f ()], recorded as a span named [name] on the calling
      domain's lane of {!host}, from the call until [f] returns or raises, in
      each profile taken when the call starts. *)

  val output_chrome_trace : out_channel -> event list -> unit
  (** [output_chrome_trace oc events] writes [events] to [oc] in Chrome's
      trace event format, JSON, which Perfetto and [chrome://tracing] load.
      It writes a process per device, a thread per lane, a complete event per
      work and span, per copy (on its [src]'s process) and per run's counters
      (each summed over its units), a counter [memory] per allocation change,
      and instant events for loads, traces and unmeasured runs. Times are
      microseconds from the earliest event. [oc] is neither flushed nor
      closed. *)
end

(**/**)

(* What rig.program, nx.top and rig.top read *)

val changes : t -> int
(** [changes d] is the number of times [d]'s budget changed, plus one once [d]
    is lost: it never decreases, and grows each time {!budget}[ d] or
    {!lost}[ d] changes. [nx.top] sums it over a set's devices. *)

val devices : unit -> t list
(** [devices ()] are {!host} then, in device slot order, each device that holds
    one ({!section-opening}), lost ones included. A device that left its device
    slot, as a closed one does once nothing of it remains to return, is not
    among them. [rig.top] lists them as the instances of its observer. *)

(** The times of a run's steps, which [Rig_program.time] reads. *)
module Timer : sig
  type t
  (** The type for the times of a run's steps: for each step, the value of
      the submit that timed its work, if any. *)

  val make : int -> t
  (** [make n] times [n] steps, none given work yet. *)

  val submit :
    t ->
    int ->
    Submission.t ->
    buffers:Buffer.t array ->
    args:Submission.args array ->
    Point.t
  (** [submit t i s ~buffers ~args] is {!submit}[ s ~buffers ~args] with its
      work timed as step [i] of [t], replacing the work [i] had, whether or not
      a profile is being taken. Where a profile taken at the submit records the
      work ({!Profile.Work}), it records the same times. A submission with no
      parts times nothing. *)

  val read : t -> int array
  (** [read t] waits for each step's work and is, for each step, the time in
      nanoseconds from when its device started the work to when it ended it, as
      its driver wrote them, [0] for a step given no work and [-1] where the
      driver did not time it. It gives back what [t] holds.

      Raises {!Lost} if a step's device is lost, or closed ({!close}), before
      [read] has read its times, having given back what [t] holds. *)

  val drop : t -> unit
  (** [drop t] gives back what [t] holds, unread, as after a run that raised. *)
end

(* For rig's tests *)

val set_ceiling : int -> unit
(** [set_ceiling k] makes an allocation complete a major cycle once its device's
    buffers made since a cycle last ended and not yet collected hold [k] times
    the larger of its bytes and the pace's bound ({!section-pace}), in place of
    50, so that rig's tests reach the ceiling on one domain. Raises
    [Invalid_argument] if [k < 1]. *)

val ceiling_cycles : unit -> int
(** [ceiling_cycles ()] is the number of allocations that completed a major
    cycle for the ceiling or joined one ({!section-pace}): domains due at once
    join one cycle, and each counts. *)

val time_records : t -> int
(** [time_records d] is the number of [d]'s time records that are taken: given
    to a value its driver times and not given back. *)

val submit_state : unit -> int
(** [submit_state ()] is the bytes of the state, blocks included, that rig keeps
    for later submits ({!submit}) in the sets no submit holds at the call. *)

val wait_room : t -> int
(** [wait_room d] is the number of waits rig's record of [d]'s queue waits has
    room for: the waits of [d]'s work on other devices' values, which a loss of
    one of those devices spreads along ({!section-loss}). *)

val on_host_exchange : (int -> unit) -> unit
(** [on_host_exchange f] makes the next load that links host code call [f a]
    once, [a] being the new link's first address, after the load found no link
    of its object to share ({!section-host_code}) and before it adds its own.
    [f] is unset before it runs, so a load in [f] links without it. For rig's
    tests, which link the same object in [f] so that the outer load loses. *)

val on_drain : (unit -> unit) -> unit
(** [on_drain f] makes the next of rig's moves of collected memory and kept
    values ({!section-reclaim}) that has anything to do call [f ()] once,
    before it releases a keep or moves anything. [f] is unset before it runs,
    so a move in [f] runs without it. For rig's tests, which hold a move there
    while another domain releases, collects or moves. *)

val set_cache_epoch : int -> int
(** [set_cache_epoch n] makes an epoch [n] of the collector's major cycles, the
    running one ending within [n] cycles from now, and is an epoch's cycles
    before, 256 at first. The first allocation once an epoch has ended starts
    the next one: once it has taken its own memory from its device's cache
    where it can, it returns the cached memory that no allocation took through
    [n] whole cycles, on every device ({!section-reclaim}). Memory so returns
    between [n + 1] and [2n] cycles after it entered the cache, while an
    allocation runs at every cycle. For rig's tests, which run epochs of a few
    cycles where a program's take hundreds.

    Raises [Invalid_argument] if [n < 1]. *)

val profile_waits : unit -> int
(** [profile_waits ()] is the number of {!Profile.take}s whose reads wait for an
    entry of theirs that a {!close} on another domain reads: work whose events
    the take returns once the close has read them. For rig's tests, which hold
    the close's read meanwhile. *)

val open_timeouts : unit -> int
(** [open_timeouts ()] is the number of waits for opens in flight that rig's
    200 ms period ended, rather than a wake-up: an open's wait for another
    open of its name ({!open_}), and a close's for the opens on its host's
    machine ({!close}). For rig's tests, which tell a wait an open's end woke
    from one the period ended. *)

val x86_arch :
  ecx1:int ->
  ebx7:int ->
  ecx7:int ->
  eax7_1:int ->
  ecx81:int ->
  xcr0:int ->
  string
(** [x86_arch ~ecx1 ~ebx7 ~ecx7 ~eax7_1 ~ecx81 ~xcr0] is the {!arch} of an
    x86-64 host whose CPUID.01H:ECX, CPUID.07H.00H:EBX and ECX,
    CPUID.07H.01H:EAX and CPUID.80000001H:ECX are [ecx1], [ebx7], [ecx7],
    [eax7_1] and [ecx81], and whose XCR0 is [xcr0]. *)

val riscv64_arch : extensions:int -> vector_bytes:int -> string
(** [riscv64_arch ~extensions ~vector_bytes] is the {!arch} of a riscv64 host
    whose system states the bits [extensions] for
    [RISCV_HWPROBE_KEY_IMA_EXT_0], and whose vector registers hold
    [vector_bytes] bytes, [0] where it runs no V 1.0. *)
