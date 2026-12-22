(** Running kernels on the host, or on a device, through the engine.

    Kernels are compiled for the host's target
    ({!Tolk_engine.target}[ Rig.host]), or the device's, and run on buffers made
    from arrays of values, whose contents after the run are read back. *)

open Tolk

val target : Rig.t -> Helpers.Target.t
(** [target d] is {!Tolk_engine.target}[ d]. Skips the running test
    ({!Windtrap.skip}) where [d] runs a host's programs, as a host of this
    machine or another and a software device do, and this machine cannot compile
    them ({!Tolk_engine.compiles}), as where Clang is missing, the host's
    processor is below the level the instructions need or rig links no host code
    for [d], with the reason, as a GPU test skips without its GPU. *)

val renderer : Rig.t -> Renderer.t
(** [renderer d] is {!Tolk_engine.renderer}[ d], skipping as {!target} does. *)

val clang : unit -> Renderer.t
(** [clang ()] is {!Cstyle.clang} for the host, whichever renderer {!target}
    names, for tests of what a C program alone does: its source, the vectors it
    names, and the bodies and code it calls. Skips the running test
    ({!Windtrap.skip}) where Clang does not compile for the host. *)

val instructions : unit -> Renderer.t
(** [instructions ()] is the renderer that writes the host's instructions,
    {!X86.renderer}, {!Arm64.renderer} or {!Riscv64.renderer}, each list it
    allocates checked ({!Allocation.checked}). Skips the running test
    ({!Windtrap.skip}) where none writes them, or where the host's processor is
    below the level they need. *)

val program : Renderer.t -> Ops.t list -> Ops.t
(** [program r uops] is the linearized kernel [uops] rendered with [r] and
    compiled with [r]'s compiler ({!Codegen.compile}). For an instruction set
    ({!Renderer.t.isa}), it is the program of its sink, linearized again without
    optimisations ({!Codegen.linearize}).

    Raises {!Renderer.Compiler.Compile_error} if the compiler rejects the
    source. *)

val on_host :
  ?vars:(string * int) list ->
  Ops.t ->
  (int * Dtype.value array) list ->
  (int * Dtype.value array) list
(** [on_host ~vars prg buffers] runs the compiled program [prg] once on the host
    ({!Tolk_engine.link_call}) and is the contents of each of its buffer
    parameters after the run, by slot, in the order [prg] declares them. The
    buffer of slot [s] starts as the array [buffers] gives [s], or as zeros if
    it gives none, and lies at its parameter's phase ({!Ops.type-param_arg}). A
    scalar of [prg] is bound by [vars] to the value of its name ({!Ops.expr}),
    [p<slot>] for a nameless one; so is a positional scalar that only [prg]'s
    launch reads, as the rows of a host program in blocks. A slot below the last
    that no parameter takes holds the [int32] [0].

    A parameter of more than [2]{^ [31]} elements, whose places need 64 bits,
    has as many as its array instead: [prg] reaches no other.

    Raises [Invalid_argument] if another array's length is not its buffer's
    size, and as {!Tolk_engine.link_call} and {!Tolk_engine.run} do. *)

val on :
  ?vars:(string * int) list ->
  Rig.t ->
  Ops.t ->
  (int * Dtype.value array) list ->
  (int * Dtype.value array) list
(** [on ~vars d prg buffers] is {!on_host} on the device [d]: [prg], compiled
    for [d]'s target ({!Tolk_engine.target}), runs once on buffers of [d]. *)

val stored : Dtype.value -> Dtype.value
(** [stored v] is [v] as a program's buffer holds it: a boolean is the byte [0]
    or [1], an integer of {!Dtype.Uint8}. *)

(** {1:buffers Buffers of values} *)

val buffer : Rig.t -> Dtype.t -> Dtype.value array -> Rig.Buffer.t
(** [buffer d dt values] is a new buffer of [d] holding [values], elements of
    type [dt]; one byte if [values] is empty. *)

val values : Dtype.t -> Rig.Buffer.t -> Dtype.value array
(** [values dt b] is the elements of type [dt] that [b] holds, as many as fit,
    once the work that writes them is done ({!Rig.Buffer.blit_to_bytes}). *)

(** {1:devices Test devices} *)

val devices : unit -> (string * Rig.t) list
(** [devices ()] maps ["CPU"] to {!Rig.host}, and ["CPU:1"], ["CPU:2"] and
    ["CPU:3"] to software devices ({!Rig.software}), which run the host's code.
    The software devices are opened by the first call. *)
