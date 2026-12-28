(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Code generation: from a kernel to a program.

    A kernel is the sink of a graph of loads, stores and arithmetic over ranges,
    with its {!Ops.type-kernel_info} as argument. It closes each of its loops,
    the ranges other than of lanes ({!Ops.Axis_type.Upcast}), and each range has
    an identity ({!Ops.axis_id}) that no other has, whatever their axis types:
    two ranges of one argument and equal trips are one node when built, which no
    check can tell from one loop. Code generation turns a kernel into a program
    for a renderer ({!Renderer.t}) in three steps:
    - {!full_rewrite_to_sink} optimises the kernel's loops, then lowers it to
      the nodes the renderer writes: vector axes are expanded into lanes,
      reductions into accumulators, loops into launch dimensions, vectors into
      scalars and merged accesses, and the operations and types the target lacks
      into ones it has;
    - {!Linearizer.linearize} orders those nodes into a list of instructions;
    - the renderer writes the list as source, and its compiler turns the source
      into a binary ({!Renderer.Compiler}). For a renderer of instructions
      ({!Isa}), each value of the list is given a register ({!Regalloc}), and
      the list itself is encoded.

    {!to_program} runs the three and returns an {!Op.Program} that holds each
    step's result, which it keeps for later calls and processes. {!linearize}
    then {!compile} run the same steps and keep nothing, for programs that live
    only as long as their caller, as a search's candidates do. Nothing here runs
    a program or opens a device.

    A program computes what its kernel does, each operation on floats but a
    sum's additions rounded once to its type, except that a transcendental
    function is within the bound of its decomposition
    ({!Transcendental.val-patterns}) and a target that flushes subnormals reads
    and writes them as zeros of their sign. An {!Op.Mulacc} of a float narrower
    than a float32 rounds once too, subnormals aside on a target that flushes
    them: where the renderer's does not ({!Renderer.t.fma}) and its multiply-add
    in a float32 does not already, it is computed in a float32 and rounded once
    from there.

    A float sum adds its terms, in each thread, into running sums of at most 256
    terms, which it adds in order. Where they do not divide a range's trips, the
    last takes the trips left, padded on a GPU with trips that add [+0]. A range
    whose trips no literal, nor a gate between a literal and none, states keeps
    one running sum, and so does a GPU thread whose accumulators take more than
    320 bytes, which a second running sum would spill. The terms come in the
    order the kernel's optimisations give them: an unrolled reduce adds its
    lanes in place and adds that partial into the thread's running sum, or,
    where {!Chains.apart} says so, adds each lane into a running sum of its own
    and those by halves ({!Chains.nest}); a tensor core's step adds its products
    at once, aligning and truncating them; a workgroup adds its threads'
    partials in order; and a sum the schedule splits into two kernels adds the
    second's partials in order. Where the renderer writes a multiply-add of
    float32 or float64 values, a product, a reduce by {!Op.Mul} over lanes alone
    among them, is added into its running sum, or into its unrolled lanes'
    partial, as one multiply-add, rounded once, the first lane's product of a
    partial rounded alone. So is a product that a selection takes against [+0.],
    as a mask or a padded trip's gate, which adds [+0.] where it is not taken
    ({!Mulacc}). A reduce by {!Op.Mul} over a loop rounds before it is added. A
    term of a sum of [n] terms so passes at most
    [⌈5 min(n, 256) / 4⌉ + ⌈n / 128⌉] roundings, a core's step counting [5/4] a
    product, and [s - 1] more where the schedule splits the sum into [s]
    partials.

    An integer division or remainder whose divisor's bounds reach 0 divides by 1
    where the divisor is 0, and selects its value there: a quotient by 0 is 0,
    and a remainder by 0 the dividend. Boolean storage is stored as bytes: a
    store writes 0 or 1, and a load reads any byte but 0 as true. *)

(** {1:lowering Lowering} *)

type samples = {
  args : (int * int) list;
      (** The value of each nameless scalar parameter, by its slot. *)
  vars : (string * int) list;  (** The value of each variable, by its name. *)
}
(** The type for the values of a kernel's scalar parameters that a beam search
    times its candidates on ({!Search.beam_search}): values one of its calls
    passes. *)

type search =
  samples:samples -> int -> Postrange.Scheduler.t -> Postrange.Scheduler.t
(** The type for beam searches: [search ~samples w k] is [k] with the
    optimisations that a search of width [w] picks, its candidates timed on
    [samples]. *)

val full_rewrite_to_sink :
  ?optimize:bool ->
  ?beam:search ->
  ?samples:samples ->
  Ops.t ->
  Renderer.t ->
  Ops.t
(** [full_rewrite_to_sink ~optimize ~beam ~samples ast ren] is the kernel [ast]
    lowered for [ren], ready to be linearized. Each of its effects runs as often
    as in [ast], whatever its place, its value or a range's bound folds to
    ({!Simplify.pinned}): once per step of the ranges it depends on. A range
    known to have one step may go. An effect that reads an upcast or unrolled
    range only through its own ordering runs once per lane group. An effect that
    only the index of an {!Op.Stack}, or a lane no index selects, is ordered
    after may not run: make it a source of [ast] too.

    If [optimize] (default [true]), its loops are first simplified and optimised
    ({!Postrange.apply_opts}), unless its kernel information is [optimized], its
    optimisations applied already: with the optimisations its argument lists, or
    else, if its argument asks for a beam search of width [w] greater than [0]
    and its time does not depend on what memory holds, with [beam ~samples w],
    or else with {!Heuristic.hand_coded_optimizations} unless the setting
    {!Setting.noopt} holds. A kernel whose builder fixed its threads takes
    neither, and one that buffers values does not take the heuristic
    ({!Postrange.apply_opts}). A kernel's time depends on what memory holds
    where a loop's bound reads memory ({!Postrange.apply_opts}), or where
    lowering could run a sum's loop only where a clause read from memory holds,
    as in [where (fl[i / 64] <> 0, Σ, Invalid)]: lowering bounds the loop of a
    sum that a selection or a gated store reads by the clauses of its condition
    that are the same for a workgroup's threads, which the optimisations decide,
    so every clause is counted.

    If [optimize], the kernel's tensor cores then read their operands staged
    through shared memory ({!Stage.operands}), and on the host its products'
    operands are staged through panels ({!Stage.panels}) and its largest output
    loop outside any loop a back edge repeats runs in blocks
    ({!Ops.kernel_info.split}). The work of a gated store then runs in a branch
    if one pays ({!Branches.split}), whether [optimize] holds or not.

    Divisions by constants become multiplications ({!Decomp_op.late_patterns})
    where [ren] has an instruction set: a compiler divides its own way.

    When the setting {!Setting.spec} is [1] or more, [ast] is checked against
    {!Spec.tensor}, the kernel against {!Spec.accesses} once its accesses are
    lowered, and the result against {!Spec.program}, and a load of storage that
    the kernel makes is refused if it follows no write of it ({!Order.check});
    when {!Setting.dbgtv} is not empty, a graph that fails its specification is
    first printed on standard output ({!Uir.render}). When {!Setting.debug} is
    [5] or more, [ast] is printed so before it is lowered.

    A load of shared storage reads what another thread stored there only behind
    a workgroup barrier. It gets one where it reads that storage through an
    {!Op.After} that lists the store, or that lists what depends on it, but not
    from an {!Op.After} of ranges alone, though a store precedes their loop. A
    loop that loads what it stores there gets one at its end.

    Once its workgroup barriers are placed, the kernel is checked
    ({!Uniform.check}) whatever the setting {!Setting.spec}: a barrier or a
    matrix multiply-accumulate in a loop whose trips may differ between a
    workgroup's threads is refused. Once lowered, a store waits for each load of
    what it writes that does not depend on it ({!Order.loads_first}), and a
    kernel left with two loops of one identity, or with a loop that has not
    exactly one end or back edge, is refused.

    Raises [Invalid_argument] if [optimize] holds and [ast]'s argument is not a
    {!Ops.type-kernel_info}, if two ranges of [ast] have one identity, if two
    loops over one range that runs in order have no order where one loads what
    the other stores, if nothing closes one of its loops ({!Ops.ranges}), if its
    beam search is asked for without [beam] or [samples], if an optimisation its
    argument lists does not apply, with the reason, if a check fails, or if a
    pass does, as {!Postrange.apply_opts} does for a store that breaks a weak
    range's promise. *)

(** {1:linearizing Linearizing} *)

val line_rewrite :
  Ops.t list ->
  ('ctx, Ops.t * Ops.t list) Ops.Pattern_matcher.t ->
  'ctx ->
  Ops.t list
(** [line_rewrite l m ctx] rewrites the instruction list [l], each node after
    its sources: each node is rebuilt on the results of its sources, and a rule
    of [m] that matches the rebuilt node gives its result, the node its users
    see, and the instructions that replace it; a node no rule matches stays. [l]
    must list each node after its sources. It may list a node more than once:
    later nodes read what its last one became. *)

val pm_linearize_cleanups : (unit, Ops.t * Ops.t list) Ops.Pattern_matcher.t
(** [pm_linearize_cleanups] makes a gated {!Op.Store} a store inside an {!Op.If}
    on its gate, closed by an {!Op.Endif}, and the range of a branch an {!Op.If}
    on the branch's condition ({!Isa.branch_condition}), closed the same way:
    what reads the range reads zero, and the number of its trips stays, read by
    nothing. It raises [Invalid_argument] on an {!Op.If} or {!Op.Endif} already
    in the list. *)

(** {1:programs Programs} *)

type lowered
(** The type for a store of lowered kernels, each taken once: a kernel that
    {!workgroup} lowers is kept there for its next lowering. *)

val lowered : unit -> lowered
(** [lowered ()] is an empty store. *)

val to_program :
  ?beam:search -> ?samples:samples -> Ops.t -> Renderer.t -> Ops.t
(** [to_program ~beam ~samples ast ren] is the program of [ast] for [ren]: an
    {!Op.Program} whose argument is its {!Ops.program_info} for [ren]'s target,
    and whose sources are:
    + the lowered sink ({!full_rewrite_to_sink}, optimised unless [ast]'s kernel
      information is [optimized]), whose kernel information holds the program's
      cost estimates: {!Renderer.Estimates.of_uops} of the sink linearized
      ({!Linearizer.linearize}), not counting index arithmetic;
    + an {!Op.Linear} of the instructions: the sink linearized
      ({!Linearizer.linearize}), gated stores and branches made conditional
      ({!pm_linearize_cleanups}) and, where there is a branch, the values that
      nothing reads then left out;
    + an {!Op.Source} of the source [ren] writes for them;
    + an {!Op.Binary} of that source compiled by [ren]'s compiler
      ({!Renderer.Compiler.compile_cached}), without what shows the kernel to a
      reader: its comments, such as a GPU kernel's launch sizes, its name, the
      kernel being {!Renderer.symbol} in the binary, and its parameters' names,
      which show their buffers' sizes, each parameter being [tolk_argN] for its
      slot [N] unless the kernel's name is one of these names or a parameter's
      own. Kernels whose sources differ in those alone, as kernels of one
      operation over two extents or over buffers of two sizes may, take one
      binary, which each launch runs over its own sizes. On the host,
      {!Renderer.symbol} is the entry the host's launches call,
      [f (p, first, end)], [p] pointing to the kernel's arguments laid out as
      {!Renderer.Tiny_elf.layout} lays them: a split program's call runs its
      loop's trips from [first] to [end - 1], up to its last.

    Where [ren] has an instruction set ({!Renderer.selects}), the lowered sink
    is rewritten into its instructions once its estimates are taken and its
    arguments packed. The {!Op.Linear} is then the machine's: the
    {{!Isa.lists} ready list}, its registers allocated ({!Regalloc.allocate}),
    its frame entered and left ({!Isa.t.insert_linearized}), and finished by
    {!Isa.after_allocation}. It holds {{!Isa.is_line}lines} alone, and every
    register that an instruction it reaches defines is physical: the list keeps
    no instruction as it was before allocation. The program's sink keeps its
    kernel information and has no sources. The binary is the machine code
    {!Isa.t.asm} gives.

    {b Warning.} An argument the program writes must not overlap another in
    memory. Lowering takes two parameters to be of two storages, and neither it
    nor the program checks that they are: with arguments that overlap, what the
    program computes is unspecified.

    Lowering adds no access past a buffer: the trips that padding adds, as a
    GPU's padded running sum's, are gated.

    A call of a sink inside [ast] runs its body as part of the program: before
    [ast] is lowered, each such body, its own calls first, is lowered alone
    without optimisation ({!full_rewrite_to_sink}[ ~optimize:false]) and becomes
    the {!Op.Linear} of its instructions, made as the program's are. A call of a
    program not yet compiled becomes the {!Op.Linear} of the program's
    instructions; such a program must have been made as a body another kernel
    calls ({!Ops.kernel_info.kernel} [false]) where [ren] packs arguments
    ({!Renderer.t.packed_args}), and is refused otherwise, its arguments being
    packed for a launch. A call of a compiled program is refused. Each body is
    named after its call ({!Helpers.to_function_name}), a second body of one
    name in [ast] followed by [_1], and so on. The renderer writes such a body
    as a function ({!Cstyle}). A body that stores to shared memory
    ({!Dtype.Local}) writes each of its call's arguments there, and one that
    loads from it reads them: workgroup barriers order these accesses against
    the program's, as they order the program's own, a read of a written buffer
    waiting at one and a loop that writes and reads a buffer ending each trip
    with one. A body is a scope of its own: the program's loops, the slots of
    its variables (after those of its parameters) and of the storage it makes
    (after its own) do not depend on a body's, even where a node of the body is
    one of the program's.

    A launch ({!Shape.is_launch}) runs its members at once. Each member is
    lowered as a kernel of its own, with its optimisations (a member that asks
    for a beam search is searched with [beam] as a kernel is, its candidates
    timed alone, outside the launch, on the values of [samples], the launch's,
    that its first call in the launch passes), its checks and its launch
    dimensions, and its instructions become a body the launch calls, members of
    one kernel one body, each passed its hardware indices, its named variables
    and, on the host, its split loop's bounds. On a target with workgroups, the
    launch's workgroups are its members' laid end to end, and its threads the
    most any member has: a member runs inside a loop of one trip or none whose
    bound reads the workgroup index, and the thread index where the member has
    fewer threads, and is passed its workgroup and thread indices decomposed by
    its own sizes, the first axis fastest, as the target numbers threads. On the
    host, the launch's split loop runs blocks of about equal work
    ({!Ops.kernel_info.split}): equal runs of at least {!Blocks.block_work}
    operations, or the one of them all, of its members' split iterations laid
    end to end, each of its share of the member's estimated work, at most a
    block's. A block runs the iterations whose first operation it holds. Each
    member is a call of its own, but in a GPU's instructions, where one call
    runs the members of one kernel ({!Launcher.program}). A body is out of line
    on every target, its call being compiled on its own ({!Ops.type-call_info}),
    so that a compiler compiles it once. The launch's estimates are the sum of
    its members', a count that only the run knows at its greatest.

    Where [ren] writes instructions ({!Renderer.selects}), a member's body is
    the code of its own program, kept as any program is, which the launch's code
    holds once. A host's launch writes what a member reads into its frame before
    each call, all in one block: of eight bytes for each parameter of the member
    of most, however many members there are. A GPU's finds it among its own
    arguments ({!Launcher.program}).

    [ast] is a kernel's sink. [to_program ast ren] and
    [compile (linearize ast ren) ren] are equal programs: [to_program] is the
    pipeline that keeps what it makes, {!linearize} and {!compile} the one that
    keeps nothing.

    A kernel's parameters name no device ({!Spec.program}): a program runs on
    the devices of its call's arguments, so one program serves every device of
    its target.

    Programs are kept: a second call with an [ast] equal to the first's, a
    renderer of the same name and target whose binaries are made alike
    ({!Renderer.cachekey}), and the same values of the settings and variables
    that shape what compilation makes ({!Setting.shaping}) returns the program
    the first made. [to_program] may be called from several domains at once, and
    makes each program once: a call that asks for a program another domain is
    making waits for it. A call that raises keeps nothing, and the next call
    makes the program anew.

    Programs are also kept on disk ({!Helpers.Diskcache}, table ["to_program"]),
    for later processes, up to their source: a program is read back under the
    same key and the same sources of this library, and its binary is then the
    one that its compiler's table ({!Renderer.Compiler.cachekey}) keeps for its
    source ({!Renderer.Compiler.compile_cached}). A program read back is not
    checked against {!Spec.program} again. An entry damaged on disk is made anew
    and replaced. A program in instructions is encoded again when it is read
    back. A program is kept on disk only while its compiler keeps its binaries
    there, and the program of a kernel that asks for a beam search, or of a
    launch one of whose members does, is not.

    When the setting {!Setting.debug} is [3] or more, the optimisations applied
    are printed on standard output, from [4] the source too, and from [7] a
    compiled binary is disassembled ({!Renderer.Compiler.disassemble}), for a
    program read back from disk too.

    Raises [Invalid_argument] if [ast] is not an {!Op.Sink} with kernel
    information, if a call of a sink inside it has no name, if it calls a body
    and [ren] has an instruction set, if a launch's member has a symbolic launch
    dimension or split or, in a GPU's instructions, cannot run in the launch's
    workgroups ({!Isa.t.joins}), or as {!full_rewrite_to_sink} does. Raises
    {!Renderer.Compiler.Compile_error} if the compiler rejects the source. *)

val to_programs :
  ?beam:search ->
  ?samples:(string * samples) list ->
  ?lowered:lowered ->
  (Ops.t * Renderer.t) list ->
  unit
(** [to_programs ~beam ~samples ~lowered kernels] makes the program of each
    kernel [(ast, ren)] of [kernels] that {!read}, run on the calling domain,
    does not find, as {!to_program}[ ~beam ~samples:s ast ren] does, [s] being
    the samples [samples] (default [[]]) holds for its key ({!program_key}), if
    any, the lowerings [lowered] keeps taken ({!workgroup}), and keeps it, so
    that a later {!to_program} returns it; kernels whose programs are all found
    spawn no domain. Up to as many workers as the setting {!Setting.parallel}
    allows run on {!Worker.map}; each takes kernels to lower and render until
    none is left, then compiles its sources, each compiler's by one call of
    {!Renderer.Compiler.compile_all}, so that a compiler that compiles several
    sources in one run of its toolchain ({!Renderer.Compiler.batch}) starts it
    once per worker. A kernel in instructions ({!Renderer.selects}) has no
    source to compile: the worker that takes it makes it whole. The programs
    that launches in instructions call are made so before any of [kernels].
    Kernels of several keys can make one compiled text, as two that differ in
    their names alone: the text is compiled once, by the first worker to reach
    its compile, and another worker that renders it waits for that compile, and
    compiles it itself if that compile raised. When a kernel, or a member of a
    launch, asks for a beam search, whose timings concurrent compiles would
    disturb, each kernel is made in turn, in order, by {!to_program}. A kernel
    another domain is making at once may be made twice, and one program is kept:
    a {!to_program} call holds the kernel's key from when it begins making the
    program, and [to_programs] keeps a program only where no other call holds or
    has kept its key once it has compiled it.

    Raises what {!to_program} raises. A call that raises may have kept some of
    the programs, in memory or on disk, and a later call makes the rest. *)

val program_key : Ops.t -> Renderer.t -> string
(** [program_key ast ren] is the key under which {!to_program} keeps the program
    of the kernel's sink [ast] for [ren], in memory and on disk: two kernels of
    one key take one program. Kernels that differ only in the order of a
    commutative index operation's operands have one key, and one program made
    from either, with one source. The key names [ren] by its name, target and
    compiler, and no device: renderers that agree in those make one program
    ({!Renderer}). *)

val searched_width : Ops.t -> int
(** [searched_width ast] is the widest beam search the kernel's sink [ast] asks
    for ({!Ops.kernel_info.beam}): its own, or for a launch its members', each
    searched as a kernel of its own. [0] asks for none. *)

val read : Ops.t -> Renderer.t -> Ops.t option
(** [read ast ren] is the program {!to_program} returns for [ast] and [ren] when
    it can do so without rendering or compiling: the program this process has
    made under the same key, or else one kept on disk, whose binary its
    compiler's table keeps too or whose instructions [read] encodes
    ({!Renderer.selects}), which [read] then keeps as {!to_program} would. It is
    [None] otherwise, and then renders, compiles, shows and keeps nothing. It
    waits for no program being made: one another domain is making is [None].

    Raises [Invalid_argument] as {!to_program} does before rendering. *)

val program_kernel : Ops.t -> Ops.t
(** [program_kernel ast] is the kernel {!to_program} makes [ast]'s program from:
    [ast] with the operands of each commutative index operation ordered by its
    own ranges. A launch's members are lowered from theirs. *)

val workgroup : ?lowered:lowered -> Ops.t -> Renderer.t -> int * int
(** [workgroup ~lowered ast ren] is [(threads, bytes)]: the threads of a
    workgroup of the kernel [ast] lowered for [ren] ({!full_rewrite_to_sink}),
    and the bytes of shared memory it declares, each array rounded up to the 16
    bytes the renderers align it to. Both are kept on disk under [ast]'s program
    key. Where the disk holds no entry, [program_kernel ast] is lowered, and
    where it calls nothing and asks for no beam search its lowering is kept in
    [lowered]: {!to_programs} given [lowered] takes it for the program of [ast],
    or of a launch that holds [ast] as a member, for [ren] under the same
    settings ({!Setting.shaping}), so that the kernel is optimised and lowered
    once.

    Raises [Invalid_argument] if [ast]'s lowering runs a beam search
    ({!Ops.type-kernel_info}'s [beam], unless memory gates its loops), whose
    threads are known only once searched, if a workgroup's threads are symbolic,
    or as {!to_program} does before compiling. *)

val workgroups :
  ?lowered:lowered -> (Ops.t * Renderer.t) list -> (int * int) list
(** [workgroups ~lowered kernels] is
    [List.map (fun (ast, ren) -> workgroup ~lowered ast ren) kernels]: what the
    disk keeps is read on the calling domain, and the rest is lowered on several
    domains ({!Worker.map}). *)

val pack_args : ?split:Ops.split -> Ops.t -> Ops.t list -> Ops.t
(** [pack_args ~split sink params] is the lowered kernel [sink] reading its
    parameters [params] as bytes: one parameter, [args], of eight bytes per
    parameter, holds each at its offset ({!Renderer.Tiny_elf.iter_sig}). A
    scalar is the value loaded there, and a buffer the address loaded there,
    read as the buffer ({!Op.Refparam}). [params] must be in slot order, the
    order a launch lays the arguments out in; another order reads the wrong
    bytes. With [split], the two variables of that split are read from two more
    parameters, of slots [1] and [2]: the first iteration to run and the one
    after the last. Nothing holds them to the loop: a launch's groups times its
    threads must be the loop's count, and a larger grid writes past the buffers.
    {!linearize} packs so, after taking its estimates, the parameters of a
    kernel the runtime launches ({!Ops.kernel_info.kernel}) for a renderer with
    {!Renderer.t.packed_args}, and passes its split if it writes instructions
    ({!Renderer.selects}). *)

val linearize : ?optimize:bool -> Ops.t -> Renderer.t -> Ops.t
(** [linearize ~optimize ast ren] is the program of the kernel's sink [ast] for
    [ren] up to its instructions: an {!Op.Program} whose sources are the first
    two of {!to_program}'s, the lowered sink ({!full_rewrite_to_sink}
    [~optimize], [optimize] defaulting to whether [ast]'s kernel information is
    not [optimized]) and the {!Op.Linear} of its instructions, and whose
    argument is its {!Ops.program_info}. It renders, compiles and keeps nothing.
    A kernel whose optimisations are applied
    ({!Postrange.Scheduler.get_optimized_ast}), lowered with [optimize], is the
    program {!to_program} makes of the kernel it was optimised from with those
    optimisations: a search times that program ({!Search.beam_search}).

    Raises as {!to_program} does before rendering. *)

val compile : Ops.t -> Renderer.t -> Ops.t
(** [compile prg ren] is the program {!linearize} made, [prg], completed for
    [ren] with its source and its binary as {!to_program} makes them, anew and
    kept nowhere: neither the program, in memory or on disk, nor its binary,
    which [ren]'s compiler makes ({!Renderer.Compiler.compile}) without reading
    or filling its disk cache table, so that {!Setting.assert_compile} does not
    apply. A beam search hands it a renderer whose compiler reads and fills that
    table ({!Search.beam_search}).

    When the setting {!Setting.debug} is [4] or more, the source is printed on
    standard output, and from [7] the binary is disassembled.

    Raises [Invalid_argument] if [prg] is not a program {!linearize} made, and
    {!Renderer.Compiler.Compile_error} if the compiler rejects the source. *)

(**/**)

val blocked_sums :
  ?optimize:bool ->
  ?beam:search ->
  ?samples:samples ->
  Ops.t ->
  Renderer.t ->
  Ops.t
(** [blocked_sums ~optimize ~beam ~samples ast ren] is [ast] lowered as
    {!full_rewrite_to_sink} lowers it, up to its reductions: each float sum of
    more than 256 terms a thread nested into blocks of at most 256 terms, whose
    sums an outer reduce adds in order, and the order of each reduction's lanes
    written ({!Chains.nest}). *)

val allocate_registers : threads:int -> Isa.t -> Ops.t list -> Ops.t list
(** [allocate_registers ~threads isa lines] is the machine's list {!to_program}
    makes of [lines], the selected instructions in order of a kernel whose
    workgroups have [threads]. *)

val programs : unit -> int
(** [programs ()] is the number of programs {!to_program} and {!read} have made
    in this process, from their kernels or read back from disk. A call that
    finds its program kept in memory makes none, and one that raises or reads
    none makes none. *)

val lowerings : unit -> int
(** [lowerings ()] is the number of kernels {!full_rewrite_to_sink} has lowered
    in this process, the bodies of calls inside kernels included. For the tests.
*)

val prepared : Ops.t -> Ops.t
(** [prepared ast] is [ast] as {!full_rewrite_to_sink} hands it to
    {!Postrange.apply_opts}: lowered by the passes before the optimisations. *)

val unblocked : Renderer.t -> Ops.t -> Ops.t list
(** [unblocked ren sink] is each float [Add] reduce of [sink], a {!blocked_sums}
    result, whose running sum takes more than 256 terms a thread and is neither
    an outer sum of blocks nor a stated exception: a range whose trips no
    literal, nor a gate between a literal and none, states, or accumulators past
    320 bytes a thread on a renderer with local threads. A range a gate bounds,
    [where g n 0], counts its [n] trips. For the tests. *)

val index_lanes : Ops.t -> Ops.t list
(** [index_lanes x] is the lanes of [x], whose sizes are known, in the flat
    order of its shape: lane [k] is [x] indexed at the constants of its
    position, read from the node [x] views through reshapes, expansions and
    permutations. A lane of a pad, a shrink or a flip is an index of it, which
    {!Prepare.pm_mops} moves. For the tests. *)
