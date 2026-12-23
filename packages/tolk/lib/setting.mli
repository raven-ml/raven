(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Settings.

    A setting is a value of the library's global state, read from an environment
    variable when the program starts and overridable for the extent of a
    function call with {!context}. It is declared once, with its variable and
    what its value reaches. Besides settings, tolk reads only where it finds
    files: [CACHEDB] ({!Helpers.cachedb}), the variables {!Helpers.cache_dir}
    reads, the system's [PATH] and [LD_LIBRARY_PATH], and the variable that
    names a library's file ([C.findlib]). Tolk's settings are all declared here
    ({!tolk}), so that each can be bound with {!context}. A library that
    compiles with tolk declares its own settings with this module too, so that
    the caches key on those that reach its output.

    A variable set to the empty string reads as unset, on every system, as
    Windows reads it to a program that asks for one variable.

    A setting has an initial value, read from its environment variable when it
    is declared, and a current value on each domain: the innermost {!context}
    override made on the domain, or else the value it had on the domain that
    spawned it, when it spawned it, or else the initial value.

    Integers are an optional [+] or [-] followed by decimal digits, where a
    single underscore may separate two digits, surrounded by any number of
    spaces, tabs, newlines, vertical tabs, form feeds and carriage returns.
    Numbers are an optional [+] or [-] followed by [inf], [infinity] or [nan] in
    any case, or by a decimal number: digits with an optional fraction ([1.5],
    [1.] or [.5]) and an optional exponent ([e] or [E], an optional sign, and
    digits), with digits and white space as for integers. A number reads as the
    float nearest it, ties to even, except on Windows, whose C library
    (mingw-w64's) may read a decimal that no float equals as a neighbour of the
    nearest float. *)

(** {1:reach Reach} *)

(** What a setting's value reaches.

    A compilation makes a schedule, a kernel's program, the optimizations a
    search picks or a compiled schedule from its arguments: the graph, and the
    renderer with its compiler. A setting reaches {!Output} if a change of its
    value alone can change what a compilation that returns makes, for the same
    measurements, since what a search picks depends on the times it measures. It
    reaches {!Process} otherwise: then a change makes compilation only print,
    check, keep, look up or work in parallel otherwise, or raise where it
    returned.

    A setting that chooses a device's renderer reaches {!Output}: a caller that
    keeps what it compiles for a device, as [Rune.jit] does, names the device
    alone.

    A compiler names the tools it runs and their options in its cache key
    ({!Renderer.Compiler.v}), which the caches take with what it makes, so a
    setting read when a compiler is made, such as where its tools are, reaches
    the process. *)
type reach =
  | Output
      (** The caches of what compilation makes key on its value ({!shaping}). *)
  | Process  (** No cache keys on its value. *)

(** {1:settings Settings}

    Declare a setting at a module's top level, so that it is declared before
    anything is compiled. Every constructor raises [Invalid_argument] if a
    setting named [key] is already declared, or if the variable [key] holds
    something its type does not read, non-ASCII digits and white space included,
    or an integer out of [int]'s range. A constructor that raises declares
    nothing. *)

type 'a t
(** The type for settings of type ['a]. *)

val int : reach:reach -> string -> int -> int t
(** [int ~reach key default] is a setting whose initial value is the integer the
    variable [key] holds, or [default] if [key] is unset. *)

val bool : reach:reach -> string -> bool -> bool t
(** [bool ~reach key default] is a setting whose initial value is [true] iff the
    variable [key] holds a nonzero integer, and [default] if [key] is unset. *)

val float : reach:reach -> string -> float -> float t
(** [float ~reach key default] is a setting whose initial value is the number
    the variable [key] holds, or [default] if [key] is unset. *)

val string : reach:reach -> string -> string -> string t
(** [string ~reach key default] is a setting whose initial value is the variable
    [key] as written, or [default] if [key] is unset. *)

val int_option : reach:reach -> string -> int option t
(** [int_option ~reach key] is a setting whose initial value is [Some n] if the
    variable [key] holds the integer [n], and [None] if [key] is unset: the
    setting's documentation states what [None] stands for. *)

val key : 'a t -> string
(** [key v] is the name of [v]'s environment variable. *)

val value : 'a t -> 'a
(** [value v] is [v]'s current value on the calling domain. *)

(** The type for settings bound to values. *)
type binding = B : 'a t * 'a -> binding  (** [B (v, x)] binds [v] to [x]. *)

val context : binding list -> (unit -> 'a) -> 'a
(** [context bindings f] is [f ()], run with each setting of [bindings] holding
    its bound value; when a setting is bound twice, the later binding wins. Each
    setting gets its previous value back when [f] returns or raises, and the
    calling domain then keeps no reference to a bound value.

    The overrides are seen by what runs meanwhile on the calling domain, and by
    the domains it spawns meanwhile, which start with its values. Other domains
    do not see them, so domains override settings independently. *)

val shaping_under : binding list -> (string * string) list
(** [shaping_under bindings] is {!shaping} as it is in [context bindings]:
    each setting of [bindings] whose reach is {!Output} shown at its bound
    value, the later binding of a setting winning. It binds nothing: what runs
    meanwhile on the calling domain sees the settings as they are. *)

val shaping : unit -> (string * string) list
(** [shaping ()] is the name and the current value on the calling domain, as
    text, of each setting whose reach is {!Output}, sorted by name: what the
    caches of programs, schedules and searches key on. Two values have the same
    text only if they are equal, any two NaNs counting as equal, and every text
    is printable ASCII: a number is written in hexadecimal, a string, and each
    string of a list, as an OCaml string literal, the literals of a list
    separated by [,], and [None] as [""]. While no such setting changes on the
    calling domain, the result is the same list, and reading it allocates
    nothing. A {!context} that binds settings to the values they hold leaves it
    the same list while it runs, and once a {!context} ends the list is the one
    it found, unless a setting was declared or changed meanwhile. *)

(** {1:integers Integers} *)

val parse_int : string -> int option
(** [parse_int s] is the integer [s] holds, read as a setting reads one, or
    [None] if [s] holds none or one out of [int]'s range. *)

(** {1:tolk Tolk's settings}

    Levels and counts are integers; switches are [true] when their variable
    holds a nonzero integer. *)

val debug : int t
(** [debug] is the verbosity of diagnostics printed on standard output, from
    [DEBUG]. [0] prints nothing and each level adds detail. Defaults to [0].
    Reaches {!Process}. *)

val beam : int t
(** [beam] is the width of the beam search that picks kernel optimizations, from
    [BEAM]. [0] applies hand-coded optimizations instead. Defaults to [0].
    Reaches {!Output}. *)

val jitbeam : int option t
(** [jitbeam] is the width of the beam search for the kernels of a captured
    schedule ([Jit]), from [JITBEAM]. [None], the default, stands for {!beam}'s
    current value. Reaches {!Output}. *)

val noopt : bool t
(** [noopt] disables kernel optimizations, from [NOOPT]. Defaults to [false].
    Reaches {!Output}. *)

val no_color : bool t
(** [no_color] makes {!Helpers.colored} leave text unchanged, from [NO_COLOR].
    Defaults to [false]. Reaches {!Process}. *)

val cachelevel : int t
(** [cachelevel] enables the {!Helpers.Diskcache} when positive, from
    [CACHELEVEL]. Defaults to [2]. Reaches {!Process}. *)

val cachesize : int t
(** [cachesize] is the most bytes the files of the {!Helpers.Diskcache} hold,
    from [CACHESIZE]; [0] sets no bound. Defaults to 5 GiB ([5368709120]), the
    default of the compiler cache ccache. Raises [Invalid_argument] when the
    module is initialised if [CACHESIZE] is negative. Reaches {!Process}. *)

val ignore_beam_cache : bool t
(** [ignore_beam_cache] makes the beam search ignore the results it cached, from
    [IGNORE_BEAM_CACHE]. Defaults to [false]. Reaches {!Process}. *)

val disable_fast_idiv : bool t
(** [disable_fast_idiv] keeps code generation from replacing integer division by
    a constant with a multiplication and a shift, from [DISABLE_FAST_IDIV]. For
    a renderer that selects instructions ({!Renderer.t.isa}), which has no
    compiler to do so, it is replaced whatever the setting. Defaults to [true].
    Reaches {!Output}. *)

val max_kernel_buffers : int t
(** [max_kernel_buffers] is the number of buffers one kernel may access, from
    [MAX_KERNEL_BUFFERS]. [0] uses the device's limit. Defaults to [0]. Reaches
    {!Output}. *)

val parallel : int t
(** [parallel] is the number of domains compiling kernels and running the beam
    search, from [PARALLEL]. [0] works on the calling domain. Defaults to the
    host's cores ({!Rig_pool.cores}), at most the domains the runtime
    recommends. Reaches {!Process}. *)

val spec : int t
(** [spec] is whether the graphs passed between stages are checked against their
    specifications, from [SPEC]: [0] checks nothing, and any other value checks
    them. Defaults to [1]. Reaches {!Process}. *)

val check_oob : bool t
(** [check_oob] makes specification checks prove that memory accesses stay
    within their buffers, from [CHECK_OOB]. Defaults to [false]. Reaches
    {!Process}. *)

val tuple_order : bool t
(** [tuple_order] makes linearization order nodes of equal priority by their
    structure, from [TUPLE_ORDER]. Otherwise they keep their topological order.
    Defaults to [true]. Reaches {!Output}. *)

val ccache : bool t
(** [ccache] keeps compiled programs and binaries in the {!Helpers.Diskcache},
    from [CCACHE]. Defaults to [true]. Reaches {!Process}. *)

val allow_tf32 : bool t
(** [allow_tf32] lets float32 matrix multiplications use TF32 tensor cores on
    NVIDIA devices, from [ALLOW_TF32]. Defaults to [false]. Reaches {!Output}.

    A TF32 core rounds each operand to 10 mantissa bits, so a contraction it
    computes may err past the bound [Nx.contract] states: setting it chooses
    that precision explicitly. *)

val scache : int t
(** [scache] is where schedules are cached, from [SCACHE]: [0] nowhere, [1] in
    memory, [2] or more also in the {!Helpers.Diskcache}, where a compiled
    schedule is kept whole too. Defaults to [2]. Reaches {!Process}. *)

val disallow_broadcast : bool t
(** [disallow_broadcast] makes an elementwise operation on operands of different
    shapes fail instead of broadcasting them, from [DISALLOW_BROADCAST].
    Defaults to [false]. Reaches {!Process}. *)

val rows : bool t
(** [rows] lets a schedule compute a row's reductions in the kernel that reads
    them, a row kernel ({!Heuristic.row}), from [ROWS]. Defaults to [true].
    Reaches {!Output}. *)

val expand_ssa : bool t
(** [expand_ssa] makes C-style code generation ({!Cstyle}) give every value a
    local variable, from [EXPAND_SSA]. Otherwise a value read once is written
    into the expression that reads it. Defaults to [false]. Reaches {!Output}.
*)

val beam_strict_mode : bool t
(** [beam_strict_mode] makes the beam search raise what the compilation of a
    candidate raises, but [Failure], instead of dropping the candidate, from
    [BEAM_STRICT_MODE]. Defaults to [false]. Reaches {!Process}. *)

val beam_log_surpass_max : bool t
(** [beam_log_surpass_max] prints the candidates the beam search drops for their
    lanes, their threads, their instructions or their operations, from
    [BEAM_LOG_SURPASS_MAX]. Defaults to [false]. Reaches {!Process}. *)

val beam_debug : int t
(** [beam_debug] is the verbosity of the beam search's diagnostics, from
    [BEAM_DEBUG]: from [1], the kernel searched, the candidates whose timing
    failed and the result; from [2], every candidate timed. Defaults to [0].
    Reaches {!Process}. *)

val machine_code : bool t
(** [machine_code] makes tolk write the instructions of host kernels itself
    where it has a renderer for the host's processor, {!X86} on x86-64, {!Arm64}
    on arm64 and {!Riscv64} on riscv64, rather than compile them with Clang,
    from [MACHINE_CODE]. Defaults to [false]. Reaches {!Output}: it chooses the
    renderer of a host's kernels ({!Device.val-renderer}). *)

val gpu_renderers : string list t
(** [gpu_renderers] names renderers that GPUs' kernels are to have, the
    preferred first, of the devices that have them ({!Device.val-renderer}),
    from [GPU_RENDERERS]: a [,]-separated list, empty items dropped. [NVIDIA]
    writes the instructions of NVIDIA's GPUs without NVIDIA's compiler, and
    [AMD] those of AMD's RDNA4 GPUs without AMD's. Defaults to [[]], each
    device's first renderer. Reaches {!Output}. *)

val cc : string t
(** [cc] is the program {!Compiler_cpu.clang} runs, from [CC], read when the
    compiler is made. Defaults to ["clang"]. Reaches {!Process}. *)

val cuda_path : string t
(** [cuda_path] is the directory of the CUDA toolkit whose headers
    {!Compiler_cuda.nvrtc} includes, from [CUDA_PATH], read when the compiler is
    made. [""], the default, searches the usual directories. Reaches {!Process}.
*)

val rocm_path : string t
(** [rocm_path] is the directory of the ROCm installation whose comgr library
    {!Compiler_amd.hip} loads, from [ROCM_PATH]. Defaults to ["/opt/rocm"].
    Reaches {!Process}. *)

val assert_compile : bool t
(** [assert_compile] makes compiling a source whose binary no disk cache table
    holds raise ({!Renderer.Compiler.compile_cached}), from [ASSERT_COMPILE]. A
    beam search's candidates compile through that table too, so a candidate
    whose binary is not kept raises, which drops it unless
    {!Setting.beam_strict_mode} holds ({!Search.beam_search}). Defaults to
    [false]. Reaches {!Process}. *)

val rewrite_stack_limit : int t
(** [rewrite_stack_limit] is how many entries the work list of
    {!Ops.graph_rewrite} may hold past one for each node of its graph, from
    [REWRITE_STACK_LIMIT]. Defaults to [250000]. Reaches {!Process}. *)

val debug_linearize : bool t
(** [debug_linearize] prints each node linearization places, with its position,
    operation, ranges and priority ({!Linearizer.linearize}), from
    [DEBUG_LINEARIZE]. Defaults to [false]. Reaches {!Process}. *)

val dbgtv : string t
(** [dbgtv], when not empty, makes code generation print the instructions of a
    program that fails its specification check ({!Codegen}), from [DBGTV].
    Defaults to [""]. Reaches {!Process}. *)

(**/**)

val getenv : string -> string option
(** [getenv key] is the value of the environment variable [key], and [None] if
    it is unset or empty. Tolk reads every variable with it. *)
