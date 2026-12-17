(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The path that opens AMD GPUs through Linux's [amdgpu] kernel driver.

    The kernel driver owns the GPU and shares it with other programs. This
    library opens a GPU through the driver's compute interface, [/dev/kfd],
    and the GPU's render node, and gives {!Rig_amd} what the device needs
    ({!Rig_amd.type-path}): memory the kernel driver allocates and maps,
    queues it schedules, and events it signals on the GPU's interrupts. The
    device then runs as every {!Rig_amd} device does. The kernel driver
    keeps the GPU's firmware, power and resets, and reports faults.

    A program opens each of the machine's AMD GPUs through its opener:
    {[
    let devices =
      Result.map
        (fun n -> List.init n (fun i -> Rig.open_ (Rig_amd_amdgpu.gpu i)))
        (Rig_amd_amdgpu.count ())
    ]}

    {b Numbering.} GPU [i] is the [i]th of the machine's AMD GPUs in bus
    order ({!Rig_amd.is_gpu}), whichever driver holds each, so a GPU taken
    from the kernel driver keeps its index, and the others theirs. The GPUs
    are named ["AMD"], ["AMD:1"], ["AMD:2"], ….

    {b The machine's files.} {!buses}, {!count} and an opener's [make] read
    the machine's files: its PCI functions under [/sys/bus/pci], the kernel
    driver's description of its GPUs under [/sys], and the kernel driver's
    files under [/dev].

    {b Privileges.} Opening needs read and write access to [/dev/kfd] and to
    the GPU's render node, [/dev/dri/renderD*], which members of the
    [render] group have, and no other privilege. *)

val buses : unit -> (string list, string) result
(** [buses ()] is the bus addresses of the machine's AMD GPUs
    ({!Rig_amd.is_gpu}), in bus order: by domain, bus, device and function,
    each as a number. GPU [i] is the [i]th, whichever driver holds it. It is
    [Ok []] where [/sys/bus/pci] does not exist, such as off Linux. Each call
    reads the files again, and changes nothing on the machine.

    A function whose files cannot be read, as while the kernel removes it, is
    left out.

    [Error why] if the machine's PCI functions cannot be listed, such as
    when the process has no file left. *)

val count : unit -> (int, string) result
(** [count ()] is the number [n] of {!buses}, so GPUs are numbered [0]
    to [n - 1], or their [Error]. A machine with no AMD GPU is [Ok 0]. *)

val gpu : ?measure:Rig_amd.measure -> int -> Rig_amd.t Rig_edge.opener
(** [gpu i] is the opener of GPU [i], named ["AMD"] for [0] and ["AMD:i"]
    otherwise. Each [make ()] opens a new device of the GPU with queues of
    its own, also while other devices of the GPU are open, but for one
    opened with [measure]. With [measure], the opener is named as without,
    followed by [" measuring "] and the counters, ["SQ_WAVES"] and
    ["SQ_WAVES_SAVED"] first and the others in their order, separated by
    commas, such as ["AMD measuring SQ_WAVES,SQ_WAVES_SAVED,SQ_INSTS_VALU"],
    and its device measures counters ({!Rig_amd.section-measures}). While
    it is open no other device of its GPU opens in the process, an open
    with other counters included, and it opens only if none is open. Its
    device holds the GPU's stable power state ({!section-stable}). The
    process reads the list of GPUs at the first [make] that can read it, and
    keeps it, so after a GPU is plugged in or removed it may differ from
    {!buses}.

    [make ()] returns [Error msg]:
    - if the machine's PCI functions cannot be read, saying why;
    - if [i] is past the GPUs listed, saying how many there are;
    - if the [amdgpu] driver does not hold the GPU;
    - if a file cannot be opened, naming it and the reason;
    - if the kernel driver refuses a request of the open, naming the step and
      the reason;
    - if the GPU faulted in this process, with the fault ({!section-process});
    - if a device of the GPU is open in the process, and either it or this one
      measures counters, saying so;
    - with {!Rig_amd.make}'s message, or the report of a fault while the device
      opens.

    Raises [Invalid_argument] if [i < 0]. [make] raises it, having opened
    nothing, from a callback inside a lock ([Rig]'s domains section). *)

(** {1:process The process's GPU}

    The process opens [/dev/kfd] once, at the first open that succeeds in
    making it, and every later open uses that file. The
    kernel driver gives a process one address space per GPU, which the
    first open of the GPU takes and the process keeps until it exits. Every
    device of the GPU works in it, and a fault of one device's work is
    reported to every device of the GPU.

    An open after a device of the GPU was lost makes new queues in that
    address space. Once the kernel driver has reported a fault of the GPU's
    work, though, rig refuses the GPU for the rest of the process, since by
    default ([no_queue_eviction_on_vm_fault] of the [amdgpu] module is [0])
    the kernel driver schedules none of the process's queues on it again.
    Every later [make] of the GPU then returns [Error], every
    {!Rig_amd.val-sleep} of its devices raises the fault, and only another
    process can use the GPU. A forked child opens a GPU anew, in an address
    space of its own, and the parent keeps its devices.

    {b Memory.} The kernel driver maps a page of host memory once per GPU,
    for every device of the GPU the process opens. A region whose pages all
    lie within a region {!Rig_amd.val-map_host} gave a device of the same
    GPU shares that mapping, which lasts until the last region over it is
    freed, also once those devices have stopped. {!Rig_amd.val-map_host}
    refuses pages of which some, but not all, lie within such a region. A
    device reaches the memory of another GPU's device where the kernel
    driver's topology lists a link between the two GPUs.

    {b Capacity.} The path's [budget] ({!Rig_amd.type-path}), the total of a
    device's {!Rig.val-capacity}, is the GPU's own memory as the kernel
    driver's topology states it: the sizes of its node's public and private
    heaps. From KFD 1.9, Linux 6.0, the path's [available], the capacity's
    free, is KFD's [AMDKFD_IOC_AVAILABLE_MEMORY] at each call: that memory
    less what every process's KFD allocations, pinned memory and KFD's
    reserve for page tables and RAS pages hold, rounded down to 2 MiB on a
    discrete GPU and to a page on an APU that prefers GTT memory. On a
    discrete GPU it counts each KFD allocation in whole 2 MiB, where KFD
    admits a request against the allocations' own bytes, so it may be lower
    than the room KFD admits a request in. It leaves out the memory that
    graphics clients, of this process or another, hold unpinned, which makes
    it higher. A KFD that subtracts past zero, as Linux 6.0's may, reports
    [0]. Below KFD 1.9 the path reports none, and the capacity is [None].

    {b Other functions.} {!Rig_amd.val-dma} exports the buffer object a
    region lies in as a new dma-buf ({!Rig_edge.Dmabuf}), through KFD. The
    dma-buf holds the object until its last reference goes, freed or not.
    The kernel driver serves an importer the bus does not carry to the GPU's
    BAR from host memory, and moves the object there for the GPU's own work
    too, so the export of GPU memory is [Error] where Linux's p2pdma would
    not carry [fn]'s requests to the GPU ({!Rig_pci.Machine.forwards}), and
    also, for a process that cannot read the bridges' ACS controls, as one
    without [CAP_SYS_ADMIN], wherever only a common bridge would carry them;
    its reason names that cause. It
    is [Error] too for an [fn] that names no PCI function of the machine,
    and below KFD 1.12, Linux 6.4. The device's facts name the GPU's
    function as [bus].

    {b Sleeps.} From KFD 1.14, Linux 6.5, a release wakes every
    {!Rig_amd.val-sleep} that waits for it. Before, a sleep that looked at
    the word while another domain's sleep was waiting may miss the release's
    interrupt, which that one takes, and wait out rig's still interval,
    200 ms, before it looks again.

    {b Child processes.} On Linux before 6.17, each child that the process
    starts after its first open of an AMD GPU holds up the process's work on
    its AMD GPUs for about 100 ms. The child inherits the descriptor of the
    GPU's render node, which the process keeps open until it exits. However
    the child is started, it closes that copy at its exec, or at its exit if
    it does not exec, and the close makes the kernel driver take all the
    process's queues off the GPUs for that time. A program avoids the stall
    by starting its children before its first open of a GPU through this
    path, or by running on Linux 6.17 or later, or on a 6.16 stable release
    that carries the kernel driver's fix. The stable releases of 6.12 lack
    it.

    {b Faults.} The kernel driver reports a fault of the GPU's work, a page
    fault with its address or a hardware exception, such as a reset, with its
    cause from Linux 6.8. {!Rig_amd.val-sleep} raises it when its wait ends, in
    rig's waits at most 200 ms after it began. The kernel driver reports no page
    fault of a GFX11 GPU before Linux 6.5. The kernel driver bounds no work on a
    KFD queue in time, nor does rig: the device's [hang_ms] is [None]
    ({!Rig_edge.type-facts}). A program that gives up on the work loses the
    device ({!Rig.lose}), and its stop destroys the device's queues, which ends
    their waves.

    {b Faults of several GPUs.} A hardware exception of any AMD GPU the process
    may access is a fault of every one it uses: a reset of one ends the
    process's work on all, and KFD reports a reset of one GPU's hung queues
    alike. A reset of a GPU the process may not access, such as one its
    container was not given, ends its work on all too, but KFD does not report
    it, and the waits for that work never end. A page fault is its GPU's alone,
    and the others keep working. KFD keeps the process's last page fault,
    whichever GPU had it, and a GPU's render node its own. A GPU's page fault
    that another's replaced in KFD before a sleep or an open read it, and that
    its render node did not keep, is lost, and the waits for its work never end.
    No render node keeps one before Linux 6.7.

    {b Tracing.} Thread traces are offered by [Rig_amd_pci], which owns the
    GPU. Here the [trace] of a device's {!Rig_amd.capability} is always
    [None]. A trace, once started, writes into its buffers through the
    process's address space until a stop that the process's queue runs
    turns it off, and the kernel driver never turns it off. The kernel
    driver may take the process's queues off the GPU at any time to run
    other work, then move the trace's buffers and the tables that map the
    address space, and a trace still running then writes into memory the
    process may no longer own. After a fault of the process's work, the
    kernel driver runs none of the process's queues again, so no stop can
    run.

    {2:stable The stable power state}

    The state holds the GPU's clocks and shader engines steady. A device of
    the GPU that measures counters takes it at open, holds it while it is
    open, and gives it back when it stops, which sets the GPU's level to
    [auto]: a level the GPU had before, such as [manual] or [high], is not
    restored.

    One process holds the state at a time: another process's open that
    needs it fails meanwhile. A process that exits without stopping
    its devices gives the state back shortly after its exit, as the kernel
    driver frees what the process held, so an open just after may still
    fail. A kernel driver older than its fix of the state's handling may
    keep it held by a process that exited, which writing [auto] to the
    GPU's [power_dpm_force_performance_level], as root, frees.

    The kernel driver gives a process no hold of a level already set, so
    the state is taken only from a level outside the profiles, such as
    [auto]. A write to [power_dpm_force_performance_level] leaves its level
    held by no process, and takes it from a process that held it. That
    process is not told: its device that took the state measures at the
    level written until it stops. Any other open that needs the state fails
    while that level is a profile, such as [profile_standard], naming the
    level, until [auto] is written there, as root. *)

(**/**)

(* [buses_under ~root], [count_under ~root] and [gpu_under ~root] are
   {!buses}, {!count} and {!gpu} for the machine whose files are under the
   directory [root] in place of ["/"], such as a container's view of its host
   or a test's tree. Every [root] a process uses must show the same kernel
   driver. The process opens [/dev/kfd] under the [root] of the first open
   that makes it, and reads the list of GPUs under a [root] at the first
   [make] there that can read it. *)
val buses_under : root:string -> (string list, string) result
val count_under : root:string -> (int, string) result
val gpu_under :
  ?measure:Rig_amd.measure -> root:string -> int -> Rig_amd.t Rig_edge.opener

(* [event_age ()] is [true] iff this process's KFD, which it opens from
   [/dev/kfd] as an open does, keeps the age of signal events (KFD 1.14), so
   that no sleep misses a release's interrupt, as the module's sleeps
   paragraph says. [false] if KFD cannot be opened. Raises [Invalid_argument]
   from a callback inside a lock. *)
val event_age : unit -> bool

(* [page_fault i] is the page fault of the process's work that GPU [i]'s render
   node keeps, which tells the GPU's fault once KFD names another GPU's, or
   [None] if it keeps none, as on Linux before 6.7. [Error why] if the process
   has not opened the GPU. *)
val page_fault : int -> (string option, string) result

(* [gpu_at root bus] is the GPU at bus address [bus] as the [amdgpu] driver
   describes it under the directory [root]: its topology node and its blocks'
   versions. [Error msg] if the driver does not hold it. *)
val gpu_at : string -> string -> (Rig_amd_abi.Gpu.t, string) result

(* The type for a machine's AMD GPUs as the [amdgpu] driver describes them, read
   once, but for a GPU the driver did not hold at the last look. *)
type machine

(* [machine_at root] is the AMD GPUs of the machine whose files are under the
   directory [root], as {!buses} lists them, each with the node the driver has
   for it. [Error] with the system's error if its PCI functions cannot be
   read. *)
val machine_at : string -> (machine, string) result

(* [gpus_of m] is the GPUs of [m] in bus order as {!gpu_at} describes each. A
   GPU [Error] at the last look is looked at again; one found is kept. Raises
   [Invalid_argument] from a callback inside a lock ({!Rig_amd.Lock.guarded}). *)
val gpus_of : machine -> (string * (Rig_amd_abi.Gpu.t, string) result) list

(* [save_area_at root bus] is the bytes of a compute queue's context save area
   for the GPU at [bus] as the [amdgpu] driver describes it under the directory
   [root]: each die's area and its debugger area, as the kernel driver requires.
   [Error msg] as [gpu_at]. *)
val save_area_at : string -> string -> (int, string) result

(* [memory_at root bus] is the bytes of the GPU's own memory at [bus] as the
   [amdgpu] driver describes it under the directory [root], the path's
   [budget]. [Error msg] as [gpu_at]. *)
val memory_at : string -> string -> (int, string) result

(* [reports_free v] is [true] iff a KFD of version [v], major * 1000 + minor,
   reports the GPU's free memory: from 1.9 on. *)
val reports_free : int -> bool

(* [wgps_of gpu ~arrays ~per_array cus] is the work-group processors of each
   shader array of [gpu], engines numbered across dies ({!Rig_amd.path}'s
   [wgps]), from the render node's compute-unit bitmap [cus] (16 ints, engine by
   engine as [cu_bitmap] lays them out), which describes the first die: later
   dies have each of an array's [per_array] compute units set. [arrays] is the
   shader arrays of an engine. *)
val wgps_of :
  Rig_amd_abi.Gpu.t ->
  arrays:int ->
  per_array:int ->
  int array ->
  int array array
