(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Running compiled schedules on rig's devices.

    The compiler ({!Tolk}) turns a schedule into calls of compiled programs and
    copies, with the ranges and loops around them
    ({!Tolk.Compile.compile_linear}). This library describes rig's devices to
    the compiler ({!target}), and turns a compiled schedule into a program of
    rig ({!Rig_program}), which it loads once ({!link}) and runs as often as it
    is asked to, on the buffers bound to its parameters ({!run}).

    A schedule names its devices by strings ({!Tolk.Ops.type-device}); the
    caller maps each name to a device, and no registry does. Every device of a
    schedule is of one machine ({!Rig.host_of}). *)

open Tolk

(** {1:devices Devices} *)

val target : Rig.t -> Helpers.Target.t
(** [target d] is what [d]'s programs are compiled for, a function of [d]. It
    names no renderer: {!Tolk.Device.renderer} chooses it. A Metal, CUDA, AMD or
    NV device, as its driver declares it ({!Rig.capability}), has its vendor's
    device kind and its {!Rig.arch}. A host, of this machine or another, and a
    device whose work is this process's code ({!Rig.runs_on_host}), such as a
    {!Rig.software} device, run host programs: device ["CPU"], and architecture
    its host's {!Rig.instruction_set} with the processor and the features its
    host's {!Rig.arch} names: an x86-64 level, as in
    ["x86_64,x86-64-v3,avxvnni"]; on arm64 [generic], the base architecture, as
    in ["arm64,generic,fp16"]; on riscv64 [rv64gc], as in
    ["riscv64,rv64gc,v,zba"]. So a program runs on every host that runs code of
    its arch.

    On this machine Clang also tunes the code for its processor, which chooses
    among the arch's instructions and adds none, as in
    ["x86_64,x86-64-v3,avxvnni,tune=native"] ({!Tolk.Compiler_cpu.clang}). On
    this machine under Windows the architecture names the system, as in
    ["x86_64-windows,x86-64-v3,tune=native"], under which Clang compiles an
    x86_64 program for Windows' calling convention. Another machine's
    architecture names no system.

    Raises [Invalid_argument] if [d] runs no program: an io device, or another
    device that no vendor claims; and {!Tolk.Renderer.Uncomputable} if [d] is a
    host or software device on which rig links no host code
    ({!Rig.Image.links}), as on ppc64le. *)

val renderer : Rig.t -> Renderer.t
(** [renderer d] is the renderer of [d]'s {!target}, which writes the source of
    its programs, made once per target ({!Tolk.Device.renderer}).

    Raises as {!target} and {!Tolk.Device.renderer} do. *)

val compiles : Rig.t -> (unit, string) result
(** [compiles d] is [Ok ()] if {!renderer}[ d] writes instructions
    ({!Tolk.Renderer.t.isa}) or its compiler compiles a blank source on this
    machine, and [Error why] otherwise. [why] is the reason {!renderer} gives in
    {!Tolk.Renderer.Uncomputable}, the message of {!renderer}'s [Failure], as
    where the compiler's library is missing, or the compiler's message, as where
    Clang is missing or {!Tolk.Compiler_cpu.clang} refuses it. A program may
    still raise {!Tolk.Renderer.Compiler.Compile_error} where [compiles d] is
    [Ok ()]. A compiler's answer is kept for [d]'s target for the process. It
    neither reads nor keeps a binary in the disk cache, and ignores
    {!Tolk.Setting.assert_compile}.

    Raises [Invalid_argument] as {!target} does, and [Sys_error] or
    [Unix.Unix_error] as a compile does when it cannot make its temporary files.
*)

val part : Rig.t -> string
(** [part d] names [d]'s physical part as rig states it: its {!Rig.arch}, the
    bytes of its last-level cache ({!Rig.cache_bytes}), and, for an AMD GPU,
    the compute units that run its work. Parts of one {!target} may run a
    program at different speeds, and a beam search keeps what it measured
    under the part it timed on ({!Tolk.Search.beam_search}). Devices that rig
    states alike, as the host and a {!Rig.software} device, or two GPUs of
    one model, have one name. So do two models that rig states alike: two
    NVIDIA GPUs of one arch and cache size, and two Metal GPUs of one family,
    whose cache rig does not state. One GPU opened through two drivers that
    state different facts, as an AMD GPU through its kernel driver, which
    states its cache, and over PCI, which does not, has two names. *)

(** {1:schedules Linked schedules} *)

type t
(** The type for linked schedules. *)

(** The type for where a schedule's storage that no buffer is bound to lives. *)
type storage =
  | Linked
      (** Made at link, in its device's memory, which the runs share and the
          schedule holds while it is reachable. *)
  | Per_run
      (** Made by each run in its device's memory before its first call, and
          returned after its last ({!Rig.Buffer.free}), its memory coming back
          once the work on it is done, so that the schedule holds none of it
          between runs. A run holds its storage whole: a schedule lowered by
          {!Tolk.Jit.jit_lower} plans one arena per device
          ({!Tolk.Memory.memory_plan_rewrite}), so a run then holds what its
          plan places at once. *)

val link :
  devices:(string -> Rig.t) ->
  ?bound:(Ops.t * Rig.Buffer.t) list ->
  ?storage:storage ->
  Ops.t ->
  t
(** [link ~devices ~bound ~storage linear] is the compiled schedule [linear]
    ({!Tolk.Compile.compile_linear}, compiled for the {!target} of each device)
    loaded on [devices], which maps each device name of [linear] to its device.
    - Each storage node ({!Tolk.Op.Buffer}) is bound to its buffer in [bound]
      (default [[]]), of its device, and is made otherwise as [storage]
      (default {!Linked}) says, starting at its phase ({!run}). The schedule
      keeps the memory of every bound buffer a kernel or copy accesses
      ({!Rig.Buffer.val-keep}) while it is reachable, so no call takes it. A
      link that raises keeps none of them.
    - A kernel is launched on the device of its first argument. A host program
      splits its loop over the host's cores where the program splits one
      ({!Tolk.Ops.kernel_info.split}), by the operations and bytes of memory the
      program's estimates count ({!Tolk.Ops.type-estimates}): into a block for
      each 2{^ 16} operations or for each 2{^ 18} bytes, whichever gives more,
      at least one and at most one per iteration, or the next number of blocks
      that divides the iterations evenly.
    - A copy is a copy part of a submission of its source's device, or else of
      its destination's, where that device copies and reaches both sides and
      they are both GPU memory or both memory the host computes on
      ({!Rig.runs_on_host}); otherwise it is a move of the program
      ({!Rig_program.step}), one {!Rig.Buffer.submit_copy}.
    - Consecutive kernels and copies of one device are one submission
      ({!Rig.Submission}), and each of them is a submission of its own while
      {!Tolk.Setting.debug} is [2] or more, so that a submission's work in a
      profile ({!Rig.Profile.Work}) is one kernel's.
    - A launch is labelled with its kernel's name, numbered past the
      schedule's first program of that name ([n1], [n2], ...), so that a
      profile's work names kernels of one name apart.
    - A range around calls is a loop of the program, and so is a back edge,
      which reads its flag before each trip.

    The variables a run binds, and the values computed from them, are words of
    the run's ints. A value under a range may move with its trips, by a constant
    factor per range: an offset into a buffer, the offset a copy reads or
    writes, a scalar argument, a grid or a range's trips. A split program's
    blocks are fixed for the run. An operation in an integer type of committed
    width wraps at it, as in the kernel: a sum in [int32] past [2{^31} - 1] is
    negative. A cast to an integer type that does not hold its operand's bounds
    keeps the operand's low bits, wherever it sits in a value. A 64-bit value
    past an OCaml [int] is no word of a run. A [uint64] one from
    [2{^64} - 2{^62}] up, such as the cast of a small negative value, still has
    the bits of an [int], as which a scalar argument of 8 bytes alone reads it.
    On any other, and on such a cast whose number is read, under another
    operation, such as its quotient by [2{^32}], or as an offset, which counts
    bytes, a range's trips, a grid or a split program's count, the link raises
    on a constant and the run on a value computed per run. A scalar argument
    takes a value its bytes hold as a signed or an unsigned integer: the link
    raises on a constant they do not hold, and the run on such a value of 4
    bytes computed per run ({!Rig_program.type-scalar}).

    A kernel is compiled for the bounds its scalar parameters state
    ({!Tolk.Ops.type-param_arg}), so it is launched only with arguments that lie
    in them. The argument that gives a split loop its count is one of them, even
    where the program's code reads it no more. An argument whose own bounds
    ({!Tolk.Ops.vmin}, {!Tolk.Ops.vmax}) lie in its parameter's costs a run
    nothing. Of any other, the link raises on a constant outside them and on a
    value that moves with a loop's trips, and the run on a value it computes,
    before it launches any kernel. A count that a kernel loads from memory is no
    argument: no launch checks it, and its loop is never split.

    Raises [Invalid_argument] if [devices] does not map a device of [linear], if
    its devices are of several machines, if a kernel's device is of another kind
    than its program's target, if [bound] binds a node that is not storage, or a
    buffer of another device or of fewer bytes than the node's, a buffer a
    kernel or copy accesses that is dead, or a buffer a kernel accesses that
    does not start at the node's phase ({!run}), if a computing device starts
    its memory on fewer bytes ({!Rig.alignment}) than the alignment of a storage
    node made there at link, if kernels access a parameter at two alignments or
    phases, if a value under a range moves with its trips in another way than
    above, a narrowing cast's operand among them, or a sum or product in an
    integer type of committed width whose bounds that type or an [int] does not
    hold, if a constant scalar argument's bytes hold its value neither signed
    nor unsigned, if a constant scalar argument lies outside its parameter's
    bounds, or one that moves with a loop's trips may, if a constant past an
    [int] is not read as its bits, or if [linear] is not a compiled schedule;
    {!Rig.Out_of_memory} if a device cannot allocate its storage at link; and
    [Failure] with the reason if the program does not load, such as a device
    that refuses a program's binary. *)

val run : ?vars:(string * int) list -> t -> Rig.Buffer.t option array -> unit
(** [run ~vars s slots] runs [s] with the buffer of [slots.(i)] bound to its
    parameter [i] (an untagged {!Tolk.Op.Param}), on the parameter's device, and
    each variable of the schedule bound to its value in [vars] (default [[]]),
    or else to the value its call binds it to
    ({!Tolk.Hcq2.get_call_kernel_args}), a value within the variable's bounds.
    The calls of the kernels {!Tolk.Schedule.create_linear} makes bind
    no name their sink binds to one value, unless the kernel runs as one with a
    custom kernel that takes it, so [vars] must bind such a name; that function
    returns it among its variables. It runs the calls of [s] in order, with each
    range's trips, and each back edge's while its flag holds
    ({!Rig_program.run}).

    A kernel's vector accesses are aligned to their width only where each buffer
    it accesses starts at its parameter's phase: its first byte lies the
    parameter's [phase] bytes past a multiple of its [align]
    ({!Tolk.Ops.type-param_arg}), as {!Rig.Buffer.phase} tells. [run] checks
    this of each buffer a kernel of [s] accesses, before any work runs. A copy
    moves bytes wherever they start, so a buffer that only copies access may
    start anywhere.

    {b Warning.} The members of a launch ({!Tolk.Shape.launch}) run at once, and
    [run] does not check that the buffers of two slots are apart. Where a launch
    writes the buffer of one slot and reads or writes that of another, and the
    two share memory, the values written are unspecified.

    [run] returns once every call is submitted: a read of a result waits for the
    work that wrote it ({!Rig.Buffer.read}). [s] keeps none of the buffers of
    [slots] once [run] returns. Runs of [s] are serialized: a run starts once
    the previous one returned.

    When the setting {!Tolk.Setting.debug} is [1] or more and [s] runs ten calls
    or more, [run] first prints ["jit execs n calls"] on standard output, [n]
    its number of calls. When it is [2] or more, [run] prints a line for each
    kernel on standard output: its device, how many kernels ran before it, its
    launch's label, its number of arguments, and its time and throughput, where
    its device records its submission's work ({!Rig.Profile.Work}).

    Raises [Invalid_argument] if [slots] does not bind each parameter of [s] to
    a buffer of its device holding its parameter's bytes, if a buffer a kernel
    accesses does not start at its parameter's phase, if [vars] leaves out a
    variable its call binds no value to, if it binds a variable to a value
    outside the bounds of a variable of its name, which decide whether a cast of
    it narrows ({!link}), if a scalar argument lies outside its parameter's
    bounds ({!link}), if a value it computes is past an [int] and not read as
    its bits ({!link}), and as {!Rig_program.run} does; {!Rig.Out_of_memory} if
    a device cannot allocate the storage of a schedule linked {!Per_run}: no
    call has run, and the storage the run made is returned. *)

(** {1:timing Timing}

    A search times many programs of one kernel, each a few times: it links each
    call ({!link_call}), allocates slots once, for the first ({!slots}), and
    times the runs of each on them ({!time}), each from a clean, cold cache
    ({!val-scrub}). *)

val footprint :
  devices:(string -> Rig.t) ->
  ?bound:(Ops.t * Rig.Buffer.t) list ->
  ?storage:storage ->
  Ops.t ->
  (Rig.t * int) list
(** [footprint ~devices ~bound ~storage linear] is, for each device of the
    compiled schedule [linear] and the host, the bytes {!link} with the same
    arguments makes there, and for {!Per_run} each run beside them, as
    {!Rig.allocation} counts them: the program's memory and the words of its
    runs ({!Rig_program.footprint}), and the storage a run makes. It links
    nothing, makes no memory and loads no image; images' code is not
    counted. It raises as {!link} does. *)

val link_call : devices:(string -> Rig.t) -> Ops.t -> t
(** [link_call ~devices call] is the call [call] of a compiled program
    ({!Tolk.Op.Program}) linked as a schedule of one call, whose kernel is a
    submission of its own. [call]'s arguments supply its buffers and positional
    scalars; {!time}'s [vars] bind free variables.

    Raises [Invalid_argument] if [call] is not a call of a compiled program, and
    as {!link} does. *)

val slots : t -> Rig.Buffer.t option array
(** [slots s] is, for each slot that a parameter of [s] takes, a buffer of the
    parameter's device holding the parameter's bytes, starting at its phase,
    and [None] for a slot no parameter takes: slots {!run} and
    {!time} accept. Their contents are unspecified.

    Raises {!Rig.Out_of_memory} if a device cannot allocate a buffer. *)

type scrub
(** The type for what empties the caches of a schedule's devices before a
    time. *)

val scrub : t -> scrub
(** [scrub s] is, for each device that runs a kernel of [s] and whose
    last-level cache's bytes its driver states ({!Rig.cache_bytes}), a buffer
    of twice those bytes in the device's memory, written once, and a kernel
    compiled for the device that reads it whole. It serves {!time} of every
    schedule whose kernels run on those devices. A device whose driver states
    no cache bytes, such as a Metal device or an AMD GPU over PCI, has none.

    Raises {!Rig.Out_of_memory} if a device cannot allocate its buffer, and
    [Failure] with the reason if a kernel does not compile or load. *)

val time :
  ?vars:(string * int) list ->
  ?scrub:scrub ->
  t ->
  Rig.Buffer.t option array ->
  float
(** [time ~vars s slots] is the time in seconds of one run of [s] on [slots]
    with [vars] ({!run}), reporting nothing on standard output whatever
    {!Tolk.Setting.debug} holds. The time is the sum, over the run's
    submissions that run a kernel of [s], of their devices' times for their
    work ({!Rig_program.time}). A submission of several kernels counts once,
    and one of copies alone counts nothing. Only the run's submissions are
    timed, so work of other domains and of profiles taken around it adds
    nothing. A time loads nothing, and allocates no device memory but the
    storage of a schedule linked {!Per_run}.

    With [scrub], the run starts from a clean, cold cache on each device of
    [scrub] that runs a kernel of [s]: before the run, and outside its time,
    [time] reads that device's buffer and waits for the read, which leaves
    none of the run's buffers in the device's last-level cache and none of
    their lines to write back. A read of twice the cache's bytes evicts every
    line wherever the run's buffers lie. On the host this holds for the cache
    the system states, the largest of its first core's: a cache it does not
    state, such as Apple silicon's system cache, and the last-level caches of
    other core complexes, which the read shares among them, may keep lines.
    Without [scrub], or on a device it has none for, the run finds what the
    caches hold.

    Raises [Invalid_argument], before the scrub and the run, if [s] has a
    loop, whose steps a run may submit once per trip ({!Rig_program.time});
    [Failure] naming the device and the kernels if a device did not time a
    submission of the run that runs a kernel of [s], as a driver drops a
    sample it cannot time, such as one it finds outside the host's window: a
    caller that samples several times can take the sample as lost. Raises as
    {!run} does, and {!Rig.Lost} if a device of [s] is lost, or closed,
    before the time has read its times. *)

(**/**)

val source_digest : string
(** [source_digest] is the digest of the engine's sources, as
    {!Tolk.Jit.source_digest} is of tolk's ({!compile}). For the suites. *)

val blocks : extent:int -> ops:int -> bytes:int -> int * int
(** [blocks ~extent ~ops ~bytes] is the grid of a host launch of a split loop of
    [extent] iterations, estimated to do [ops] operations and move [bytes] bytes
    of memory ({!link}): its groups, the blocks, and their threads, the
    iterations of each. Their product is [extent], which the program does not
    check ({!Tolk.Codegen.pack_args}): a larger grid writes past the buffers.
    For the suites.

    Raises [Invalid_argument] if [extent] is not from [1] to
    {!Tolk.Blocks.most_iterations}, as no split loop's is
    ({!Tolk.Blocks.can_split}). *)

val compile :
  ?beam:int ->
  ?search:
    (samples:Search.samples ->
    int ->
    Postrange.Scheduler.t ->
    Postrange.Scheduler.t) ->
  devices:(string -> Rig.t) ->
  held_bufs:Ops.t list ->
  inputs:Ops.t list ->
  Ops.t ->
  Ops.t * (string * int) list
(** [compile ~beam ~search ~devices ~held_bufs ~inputs sink] is the schedule of
    [sink] that {!link} takes, compiled for each device name's device, and the
    variables a run binds, each with its value in [sink]
    ({!Tolk.Schedule.bindings}). [sink] names three kinds of storage:
    - each of [inputs] is the parameter of its position, which a run binds;
    - each of [held_bufs], whose contents outlive a run, stays in the schedule;
    - an {!Tolk.Op.Alloc} is storage the program makes, with a device.

    The schedule is {!Tolk.Schedule.create_linear}'s, lowered by
    {!Tolk.Jit.jit_lower} with [beam] and [search].

    It depends on [sink] through the function it computes
    ({!Tolk.Schedule.export}) and what that function takes for each extern:
    other buffers or other values of its variables give the same one. A name
    bound to several values is no variable of a run: its values are part of the
    function. A later process that compiles an equal function, up to the numbers
    of its ranges ({!Tolk.Schedule.numbered}), reads the schedule from the
    {!Tolk.Helpers.Diskcache} (table ["compiled"]), under the same settings that
    shape compilation ({!Tolk.Jit.shaping}), for devices of the same names,
    renderers and compilers, and with the same sources of tolk and of the engine
    ({!Tolk.Jit.source_digest}, {!source_digest}). It then runs no schedule and
    no compiler, and its programs are reduced to what {!link} reads: their
    {{!Tolk.Ops.type-arg}[Kernel]} argument, parameters and binary.

    Nothing is kept for a call that asks for a beam search, for one under
    {!Tolk.Setting.debug} or {!Tolk.Setting.check_oob}, whose checks a hit would
    skip, while {!Tolk.Compile.kernels} collects, with {!Tolk.Setting.ccache}
    off or {!Tolk.Setting.scache} below [2], or for a device without a renderer
    or a compiler that names itself. An entry damaged on disk is made anew and
    replaced.

    Raises [Invalid_argument] if [sink] names a buffer that is neither one of
    [inputs] nor held, and as {!Tolk.Schedule.create_linear} and
    {!Tolk.Jit.jit_lower} do; {!Tolk.Renderer.Uncomputable} if a kernel lies on
    a device that {!target} raises it for, a device that only holds storage
    being no such device; and [Sys_error] if the entry cannot be written. *)
