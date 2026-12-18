(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The compilation of the kernels a schedule calls.

    This module compiles every kernel a schedule ({!Schedule}) calls, in
    parallel. Running them is the engine's. *)

val lower_and_compile :
  ?search:
    (samples:Search.samples ->
    int ->
    Postrange.Scheduler.t ->
    Postrange.Scheduler.t) ->
  targets:(string -> Helpers.Target.t) ->
  Ops.t ->
  Ops.t
(** [lower_and_compile ~search ~targets linear] is [linear] with the body of
    each call that is a kernel ({!Op.Sink} with {!Ops.type-kernel_info}),
    outside the bodies of the calls, replaced by its compiled program
    ({!Codegen.to_program}), for the renderer {!Device.renderer} picks for the
    target [targets d] of the device [d] of the call's first storage argument
    ({!Hcq2.get_call_arg_uops}): a kernel's parameters name no device.

    A launch ({!Shape.launch}) runs on a target only within what it can run, so
    it is first split, in order, into launches that fit: a member that fixes its
    threads or reduces, which may share values between a workgroup's threads
    through workgroup memory and barriers, joins only members whose workgroups
    have as many threads ({!Codegen.workgroup}), which the launch selects by the
    workgroup index alone, so that every thread of a workgroup reaches each
    barrier of the member it runs; one that asks for a beam search on a target
    with workgroups joins only members of its kernel, its threads known once
    searched. Such a member runs alone where the target cannot declare workgroup
    memory there ({!Renderer.t.launch_locals}); a launch holds at most
    {!Renderer.t.launch_members} members, {!Renderer.t.launch_args} arguments,
    at most [n] buffers where {!Setting.max_kernel_buffers} is [n] above [0],
    and bodies declaring at most {!Renderer.t.shared_max} bytes of workgroup
    memory together, members of one kernel one body. A member's threads and
    memory are read from its lowered kernel ({!Codegen.workgroup}), which its
    program then takes, only where a launch holds members of several kernels
    that hold threads on a target with workgroups.

    The kernels of one program key ({!Codegen.program_key}) take one program,
    compiled once: a key whose program this process has made or the disk keeps
    ({!Codegen.read}) takes it, read on the calling domain, and the others, one
    kernel of each, are made together in parallel ({!Codegen.to_programs}),
    except when one of them, or a member of a launch, asks for a beam search:
    the search times candidates ([search]), which a concurrent compilation would
    disturb, so they are then compiled in order. [search] is
    {!Codegen.to_program}'s [beam].

    A kernel, or a launch's member, is searched on values one of its calls
    passes ({!Search.beam_search}): those of the first call of its program key,
    in order, that some run makes, the samples of every kernel of the key. A
    call passes expressions of the ranges around it and of variables, taken at
    one run: each range at the middle of the trips that every run making any
    trip makes, the range of an {!Op.End} of [n] trips at [(n - 1) / 2] and a
    back edge's at [0], since its flag is tested before each trip; each bound
    variable at its value; and each other one at the middle of its bounds, a
    value a run may bind. A call inside a range of no trips there passes
    nothing. A key none of whose calls passes values is compiled with its
    kernels, and a launch's members, asking for no search, under the key of such
    kernels ({!Codegen.program_key}): the program kept for it is not the
    searched one, which a compile whose calls run makes.

    Raises as {!Codegen.to_program} does, [Invalid_argument] if a kernel's first
    storage argument names no device or {!Device.renderer} finds no renderer for
    a target, {!Device.Uncomputable} if a kernel holds a value of a data type
    its renderer's target neither has nor emulates ({!Decomp_dtype.computes}),
    as float64 on Metal, before any kernel compiles, and [Failure] if the
    renderer's compiler's library is missing. *)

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

val compile_linear :
  ?search:
    (samples:Search.samples ->
    int ->
    Postrange.Scheduler.t ->
    Postrange.Scheduler.t) ->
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

val split_launch : ?lowered:Codegen.lowered -> Renderer.t -> Ops.t -> Ops.t list
(** [split_launch ~lowered ren e] is the launch [e] as launches that [ren] can
    run ({!lower_and_compile}), the kernels it lowers for their threads kept in
    [lowered] ({!Codegen.workgroup}). *)
