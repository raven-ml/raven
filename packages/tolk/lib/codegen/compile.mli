(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The compilation of the kernels a schedule calls.

    {!lower_and_compile} replaces each kernel that a schedule ({!Schedule})
    calls by its program, and {!compile_linear} makes a schedule ready to link
    and run. Running it is the engine's.

    {b Targets.} A kernel's parameters name no device: it is compiled for the
    device of its call's first storage argument ({!Hcq2.get_call_arg_uops}), by
    the renderer that {!Device.renderer} picks for the target the caller gives
    that device.

    {b Programs.} The kernels of one program key ({!Codegen.program_key}) take
    one program, compiled once. A program that this process has made or the disk
    keeps ({!Codegen.read}) is read on the calling domain, and the others are
    made together in parallel ({!Codegen.to_programs}). Where one of those, or a
    launch's member, asks for a beam search, whose timings a concurrent
    compilation would disturb, they are made in order.

    {b Launches.} A launch ({!Shape.launch}) that its target cannot run is first
    split, in order, into launches that it can ({!section-launches}).

    {b Searches.} A beam search times a kernel's candidates on the values that
    one run passes it ({!section-samples}). *)

(** {1:launches Launches a target can run}

    A member that fixes its threads or reduces may share values between a
    workgroup's threads through shared memory and barriers. The launch selects
    it by the workgroup index alone, so that every thread of a workgroup reaches
    each barrier of the member it runs.

    {b In a GPU's instructions} ({!Renderer.selects}) a launch runs the programs
    that its members' kernels are alone, compiled before it, one code for the
    members of one program. A member joins the first launch where each program
    can run in workgroups of the most threads of any ({!Isa.t.joins}), of at
    most {!Renderer.t.launch_members} members whose programs' arguments take at
    most 8 bytes for each of {!Renderer.t.launch_args}. The launch takes the
    shared memory of the program that takes the most. A member that asks for a
    beam search runs alone.

    {b In text}, a member that holds threads joins only members whose workgroups
    have as many. One that asks for a beam search on a target with workgroups
    joins only members of its kernel, its threads known once searched. Where the
    target cannot declare shared memory in a launch
    ({!Renderer.t.launch_locals}), a member that holds threads runs alone.

    Such a launch, and a host's, holds at most:
    - {!Renderer.t.launch_members} members;
    - {!Renderer.t.launch_args} arguments;
    - {!Renderer.t.shared_max} bytes of shared memory, which its bodies declare
      together, members of one kernel being one body.

    A member's threads and memory are read from its lowered kernel
    ({!Codegen.workgroup}), which its program then takes, only where a launch
    holds members of several kernels that hold threads on a target with
    workgroups. *)

(** {1:samples Samples}

    A kernel, or a launch's member, is searched on the values that a call of its
    program key passes: the first, in order, that some run makes. Those values
    are the samples of every kernel of the key.

    A call passes expressions of the ranges around it and of variables, taken at
    one run. Each range is at the middle of the trips that every run making any
    trip makes: the range of an {!Op.End} of [n] trips at [(n - 1) / 2], and a
    back edge's at [0], since its flag is tested before each trip. A bound
    variable is at its value, and any other at the middle of its bounds, a value
    a run may bind. A call inside a range of no trips passes nothing.

    A key none of whose calls passes values is compiled with its kernels, and a
    launch's members, asking for no search, under the key of such kernels. The
    program kept for it is not the searched one, which a compile whose calls run
    makes. *)

(** {1:compiling Compiling kernels} *)

val lower_and_compile :
  ?search:Codegen.search ->
  targets:(string -> Helpers.Target.t) ->
  Ops.t ->
  Ops.t
(** [lower_and_compile ~search ~targets linear] is [linear] with its launches
    split, and the body of each call that is a kernel ({!Op.Sink} with
    {!Ops.type-kernel_info}), outside the bodies of the calls, replaced by its
    compiled program ({!Codegen.to_program}). The device [d] compiles for the
    target [targets d]. [search] is {!Codegen.to_program}'s [beam].

    Raises as {!Codegen.to_program} and {!Device.renderer} do, and, before any
    kernel compiles:
    - [Invalid_argument] if a kernel's first storage argument names no device,
      or, unless {!Setting.spec} is [0], if an argument of a kernel, a launch's
      members included, starts elsewhere than its parameter assumes
      ({!Spec.verify_starts});
    - {!Renderer.Uncomputable} if a kernel holds a value of a data type its
      renderer's target neither has nor emulates ({!Decomp_dtype.computes}), as
      float64 on Metal. *)

(** {1:schedules Compiling schedules} *)

val compile_linear :
  ?search:Codegen.search ->
  targets:(string -> Helpers.Target.t) ->
  Ops.t ->
  Ops.t
(** [compile_linear ~search ~targets linear] is the schedule [linear], whose
    devices compile for the targets [targets] gives, ready to link and run:
    + when the setting {!Setting.beam} is [1] or more, each kernel that asks for
      no beam search asks for one of that width, wherever its call lies: in a
      loop, or as a launch's member ({!Shape.is_launch});
    + its kernels are compiled ({!lower_and_compile}, with [search]);
    + the storage it allocates ({!Op.Alloc}) in global memory is numbered by its
      order, from [-1] down, so that the result depends on what [linear]
      computes and on nothing the process made before.

    Each call of the result is a call of a compiled {!Op.Program} (a kernel), or
    of an {!Op.Store} of its second argument's storage into its first's (a
    copy); an {!Op.End} of ranges around such calls, which run once for each
    combination of the ranges' values, the last range varying fastest; or an
    {!Op.Backedge} of a range and a flag around them, which run once per trip of
    the range while the flag's boolean holds.

    Raises as {!lower_and_compile} does. *)

(**/**)

type kernel = {
  name : string;  (** Its name, as optimisation named it. *)
  key : string;  (** Its program key ({!Codegen.program_key}). *)
  ast : Ops.t;  (** The sink it was compiled from, before optimisation. *)
  renderer : Renderer.t;  (** The renderer it was compiled for. *)
  opts : Opt.t list;  (** The optimisations its program applied, in order. *)
}
(** The type for a kernel {!lower_and_compile} compiled. *)

val collecting : unit -> bool
(** [collecting ()] is [true] on a domain running {!kernels}'s function. *)

val kernels : (unit -> 'a) -> 'a * kernel list
(** [kernels f] is [f ()] and each kernel of each schedule that
    {!lower_and_compile} compiles on the calling domain while [f] runs, in
    order, whether its program was made or kept. A [kernels] inside [f] takes
    the kernels found while it runs. For the suites. *)

val split_launch : ?lowered:Codegen.lowered -> Renderer.t -> Ops.t -> Ops.t list
(** [split_launch ~lowered ren e] is the launch [e] as launches that [ren] can
    run ({!lower_and_compile}), the kernels it lowers for their threads kept in
    [lowered] ({!Codegen.workgroup}). *)
