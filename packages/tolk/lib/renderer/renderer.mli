(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Renderers: what code generation may emit for a target, and how it becomes a
    program.

    A renderer describes one target to code generation: the launch sizes and
    memory it offers, the operations and data types it has natively, its tensor
    cores, the rewrites it needs last, how a linearized kernel is written as
    source, and how its binary is made. Each target builds its renderer with
    {!v}.

    A renderer holds only facts its target fixes, never those read from a
    device's physical part, such as its compute units or cache bytes: every
    device of a target runs one program of a kernel, which computes the same
    bits on each. A target may fix a count measured on one of its parts, at the
    cost of speed on its other parts. A count that moves the order of a sum, as
    [core_threads], [stream_threads] and [local_workgroups] do, is fixed so that
    every part computes the same bits; one that moves only speed, as [units]
    does, is fixed so that every part runs the same programs, which one key
    serves wherever they are compiled, for a device of another machine or for
    none. A program is kept under its renderer's name and target
    ({!Codegen.program_key}), so renderers of one name and target must make the
    same programs, and a renderer made with other facts takes another name. *)

(** {1:storage Storage} *)

val with_storage : Ops.t -> Dtype.t -> Ops.t
(** [with_storage u dt] is the access [u] restated at [dt]: the first define
    ({!Op.Param}, {!Op.Refparam}, {!Op.Buffer}, {!Op.Alloc} or {!Op.Extern}) or
    {!Op.Bitcast} reached from [u] through first sources takes element type
    [dt], a bitcast being a view that owns its type and keeps the storage below
    it, and the nodes on the way are rebuilt on it, keeping their other sources,
    such as an index's gate. The nodes that take their data type from their
    first source, as {!Op.Index}, {!Op.Load} and {!Op.After} do, take [dt]; a
    {!Op.Cast} keeps its own. An access takes its data type from its storage, so
    accessing memory at another type retypes the storage.

    Raises [Invalid_argument] if the first sources end before reaching a
    storage, or reach a constant table ({!Op.Binary}). *)

(** {1:estimates Cost estimates} *)

(** Cost estimates of kernels. *)
module Estimates : sig
  type t = Ops.estimates
  (** The type for estimates. *)

  val zero : t
  (** [zero] is the estimate of no work: every count is [0]. *)

  val of_uops : ?ignore_indexing:bool -> Ops.t list -> t
  (** [of_uops ~ignore_indexing uops] estimates the linearized kernel [uops]:
      - [ops] counts arithmetic and logic operations, an operation on a vector
        once per lane, a multiply-add as two, and a tensor core product as
        [2 N M K / threads], rounded down, the share of each thread of its warp
        (the cores of {!Tc} divide it exactly);
      - [lds] counts the bytes of each load and store, except those of
        registers;
      - [mem] counts, for each parameter, the bytes loaded from it and the bytes
        stored into it, each at most the parameter's size: a buffer read again
        is counted once.

      Each operation counts once per iteration of the ranges and hardware
      indices around it. A range with no trip count, a loop, counts as one
      iteration, a trip count that depends on a hardware index is taken at index
      [0], and one that depends on another range, as a triangular loop's does,
      or on a value loaded from memory, at its greatest value: a count reads no
      value but the run's variables. A branch ({!Isa.branch_condition}) counts
      as taken whatever its gate, as a gated load or store does, and the number
      of its trips is no operation. [ops] and each parameter's part of [mem] are
      simplified. With [ignore_indexing] (default [false]), the operations that
      compute the indices of {!Op.Index} and {!Op.Shrink} nodes, up to the
      {!Op.End} or {!Op.Backedge} of any loop they read, are not counted. What
      an {!Op.After} orders an index after is none of them.

      The counts are exact: an integer count that does not fit an [int], as of a
      loop bounded by a value loaded from memory, is a node of constants, which
      [ops] and [mem] simplify to one.

      Raises [Invalid_argument] if an {!Op.End} or {!Op.Backedge} closes no
      {!Op.Range}, or if an {!Op.Wmma} node has no tensor core argument. *)
end

(** {1:uncomputable Kernels a device cannot compute} *)

exception Uncomputable of string
(** [Uncomputable reason] is raised where a device cannot compute a kernel the
    compiler would give it. [reason] says why, and names the device or its
    architecture, as in
    ["a kernel on CPU, where rig links no host code for ppc64le"]. A malformed
    architecture is no reason: it raises [Invalid_argument]. *)

(** {1:compilers Compilers} *)

(** Compilers: source to binary.

    A compiler turns the source a renderer writes into the bytes of a program.
    Compiling runs nothing: a compiler may call a toolchain, and returns its
    output. *)
module Compiler : sig
  exception Compile_error of string
  (** Raised by a compiler that rejects its source, with the toolchain's
      message. *)

  type t
  (** The type for compilers. *)

  val v :
    ?cachekey:(unit -> string) ->
    ?disassemble:(string -> unit) ->
    (string -> string) ->
    t
  (** [v ~cachekey ~disassemble compile] is the compiler that compiles a source
      with [compile]. [disassemble] prints a binary as instructions on standard
      output; it defaults to printing nothing. [cachekey ()] names everything
      besides a source that determines its binary: the toolchain, its version
      and its options. The caches of programs and searches key on it, and
      binaries are kept in the {!Helpers.Diskcache} table it names while the
      setting {!Setting.ccache} holds. [cachekey] is called when the name is
      first needed, and again only after it raised. *)

  val batch :
    ?cachekey:(unit -> string) ->
    ?disassemble:(string -> unit) ->
    (string list -> string list) ->
    t
  (** [batch ~cachekey ~disassemble compile] is {!v}'s compiler, whose [compile]
      is given several sources at once and returns their binaries in their
      order. Each binary is the one [compile] makes of its source given alone.
      {!compile}, {!compile_cached} and {!compile_all} raise [Invalid_argument]
      where [compile] returns other than one binary per source. *)

  val cachekey : t -> string option
  (** [cachekey c] is the name of [c]'s toolchain and options, if [c] has one:
      the table of its binaries, whether or not they are kept.

      Raises what [c]'s [cachekey] function raises. *)

  val compile : t -> string -> string
  (** [compile c src] is [src] compiled by [c].

      Raises {!Compile_error} if [c] rejects [src]. *)

  val kept : t -> string -> string option
  (** [kept c src] is the binary of [src] held in [c]'s disk cache table while
      {!Setting.ccache} holds, if any: what {!compile_cached} returns without
      compiling. An entry that does not read, or cannot be read, is none.

      Raises what {!cachekey} raises. *)

  val compile_cached : t -> string -> string
  (** [compile_cached c src] is the binary of [src] held in [c]'s disk cache
      table, or else [compile c src] ({!compile}), which is then kept there,
      while {!Setting.ccache} holds; otherwise it is [compile c src]. An entry
      that does not read, or cannot be read, is compiled anew and replaced.

      Raises {!Compile_error} as {!compile}, what {!cachekey} raises, and
      [Invalid_argument] naming [src] if it must be compiled under
      {!Setting.assert_compile}. *)

  val compile_all : t -> string list -> string list
  (** [compile_all c srcs] is [List.map (compile_cached c) srcs], with the
      sources that [c]'s disk cache does not hold, each once, compiled by one
      call of [c]'s function: one of {!batch}'s compiles them in one run of its
      toolchain. Where that call raises {!Compile_error}, each is compiled
      alone, in the order of [srcs].

      Raises as {!compile_cached} does, for the first of [srcs] that raises. *)

  val disassemble : t -> string -> unit
  (** [disassemble c lib] prints the binary [lib] as instructions on standard
      output, if [c] can. *)
end

(** {1:programs Compiled programs' parameters} *)

(** A compiled program's parameters, as a runtime packs them. *)
module Tiny_elf : sig
  type param = {
    addrspace : Dtype.addr_space;
        (** {!Dtype.Alu} for a scalar, passed as its value; any other for a
            buffer, passed as its address. *)
    dtype : Dtype.t;  (** The type of its elements. *)
  }
  (** The type for the parameters of a program. *)

  val iter_sig : ?offset:int -> param list -> (int * Dtype.t) list
  (** [iter_sig ~offset signature] is where the value of each parameter of
      [signature] lies when their values are packed in order from byte [offset],
      each aligned to its size: its byte offset and its type, a scalar's own and
      a buffer's address's {!Dtype.Uint64}. [offset] must be non-negative and
      defaults to [0]. *)

  val layout : Ops.t list -> (int * Dtype.t) list
  (** [layout params] is {!iter_sig} of the parameters [params], in their order:
      how a kernel's arguments lie when packed, on every target.

      Raises [Invalid_argument] if an element of [params] is no parameter. *)
end

(** {1:renderers Renderers} *)

type registers = {
  count : int;  (** The number of vector registers. *)
  bytes : int;  (** The bytes of a vector register. *)
  chains : int option;
      (** The registers of running values that keep a core's multiply-adds in
          flight. Each running value waits for its last addition, so the cycles
          of a multiply-add times those that start a cycle is how many a loop
          can use. More of them gain nothing, and take registers from the values
          they read. [None] where the target has no such instruction, or none of
          its cores was timed. *)
}
(** The type for a target's vector register file. *)

val accumulators : registers -> int
(** [accumulators file] is the most registers of [file] that a loop's running
    values take: its [chains], and half of [file] where they are not known. *)

type seeds = {
  reciprocal : Ops.t -> Ops.t;
  reciprocal_sqrt : Ops.t -> Ops.t;
  exp2 : (Ops.t -> Ops.t) option;
}
(** The type for the estimates from which a processor's quotients, of floats and
    of integers, square roots and, where it has one, powers of two are computed.
    Each is a function from a scalar [x] of {!Dtype.Float32} or
    {!Dtype.Float64}, and of {!Dtype.Float32} alone for [exp2], to the node that
    computes it in [x]'s type: [reciprocal x] is [1 / x], [reciprocal_sqrt x] is
    [1 / sqrt x] and [exp2 x] is [2]{^ [x]}.

    Where the magnitude of [x] is from [2]{^ [-56]} to below [2]{^ [56]}, or
    from [2]{^ [-480]} to below [2]{^ [480]} in {!Dtype.Float64}, each is within
    a relative error of [1.25 * 2]{^ [-20]}, but that [reciprocal_sqrt x] is a
    NaN if [x] is negative. Besides, [reciprocal 0.] is [infinity],
    [reciprocal infinity] is [0.], and [reciprocal] of a quiet NaN and
    [reciprocal_sqrt neg_infinity] are NaNs. At any other [x] either may be any
    value.

    Where [x] is at least [-126.], [exp2 x] is within 2 units in the last place
    of the correctly rounded power, and is that power where [x] is a whole
    number, a zero included, or the power is [infinity]. Below, where the power
    is no normal number, it is from [0.] to [2]{^ [-126]}. It is a NaN at a NaN.
*)

(** The type for how a target's tensor cores take the operands that lie in
    global memory ({!Stage}). *)
type staging =
  | Direct
      (** The core reads them from global memory, as where the target has no
          shared memory. *)
  | Waited
      (** Each trip of the core's loop first copies its tile into shared memory,
          and waits for the copies. *)
  | Async
      (** A thread copies from global to shared memory without waiting for the
          copy, which a barrier then waits for, as PTX's [cp.async] does from
          sm_80: each trip copies the next one's tile while its cores run. *)

(** The type for how a renderer's programs get their binaries. *)
type output =
  | Source of Compiler.t  (** A compiler makes them of the rendered source. *)
  | Instructions of Isa.t
      (** tolk selects the instructions of a kernel and encodes them itself. *)

type t = private {
  name : string;
      (** The renderer's name, which tells apart renderers of one target. *)
  target : Helpers.Target.t;  (** The target rendered for. *)
  suffix : string;
      (** A mark of the renderer's output, which tells apart programs of one
          device that different renderers made. *)
  supports_float4 : bool;
      (** Loads and stores of consecutive elements may be merged into one vector
          access. *)
  half8 : bool;
      (** Vectors of eight 16-bit floats are written, so that a copy of 16 bytes
          of them from global into local memory merges into one
          ({!Coalesce.memory_coalescing}). *)
  byte_words : bool;
      (** A vector of 2 or 4 {!Dtype.Uint8} is written as one unsigned integer
          word, and one of 16 as four 32-bit words, each byte read from them by
          a shift and built into them by one, so that adjacent [Uint8] loads
          merge into one load of the words, and 16 bytes copied from global into
          local memory into one copy ({!Coalesce.memory_coalescing}). *)
  full_rate_subnormals : bool;
      (** A float multiply takes a subnormal operand unflushed, as fast as a
          normal one, so that a lowering may build an exact value through one.
          [false] for a target that may flush subnormals or multiplies them
          slower. *)
  registers : registers option;
      (** The target's vector register file, if its target names one. Its
          registers load from any element and hold every type: a target whose
          vector accesses have to be aligned to their width states none. The
          file sets the widest merged access ({!Coalesce.memory_coalescing})
          and, on the [CPU] device, how many lanes a kernel's accumulators hold
          ({!Heuristic}), which moves the order of a sum: the target fixes it,
          as every such count, never a compiler or a processor. *)
  thread_registers : int option;
      (** The 32-bit registers the heuristic lets a kernel's values hold at
          once, counted by {!Heuristic.live_registers}, and by
          {!Trips.run_together} those of the trips that run as one: the most a
          thread has, 255 on CUDA and NV, past which ptxas spills, and 256 in
          the instructions tolk writes for AMD, by the lines it writes and no
          time: a thread of a workgroup past 320 has fewer. The masked upcasts,
          the upcast loop, the reduce unroll and the upcast by 4 take no lanes
          that would pass it ({!Heuristic}). The layouts that fix their own
          lanes are not bounded: the contraction rule, blocked or short, which
          the count overcharges (on CUDA its blocked layouts, counted 341 to
          343, take 128 registers without spilling, and a short product by a
          polynomial of degree 17 of one operand, counted 313, takes 80); staged
          products, which hold at most 64 outputs a thread; tensor cores, whose
          fragments the hardware fixes; and streams, whose layout fixes a
          thread's rows. [None], which bounds nothing, elsewhere, as for what
          comgr compiles. *)
  private_max : int option;
      (** The bytes past which a thread's private memory, its registers and
          its frame, fails with no word from below tolk: on the host three
          quarters of a thread's stack ({!host_stack}). A loop of lanes keeps
          its carries in registers while they fit it and in rows of storage
          past it ({!Ops.end_}), and a kernel whose registers that cannot
          move pass it is refused ({!Stage.check_frame}). [None] where the
          target's compiler or driver refuses an over-large frame itself, as
          CUDA's does (ptxas past 512 KiB a thread; the driver past the
          local memory it reserves for every thread the GPU runs at once,
          which rig answers as out of memory), or states no bound; there
          carries stay in registers. *)
  vector_lanes : int;
      (** The most lanes of a vector that arithmetic, logic, comparisons,
          selections and conversions compute at once: an operation of more lanes
          computes them in vectors of [vector_lanes] and a last of the rest, its
          last [vector_lanes + 1] lanes as two vectors of [vector_lanes / 2 + 1]
          and [vector_lanes - vector_lanes / 2] where one lane would be left. At
          [1] or less, each lane is computed apart. *)
  has_local : bool;
      (** The target launches workgroups of several threads, numbered by local
          indices. *)
  has_shared : bool;  (** The threads of a workgroup share memory. *)
  global_max : int list;
      (** The greatest number of workgroups on each axis, [x], [y] and [z].
          Empty, each axis is bounded by [global_prod_max] alone, or, without
          it, no workgroup axis is allowed. *)
  local_max : int list;
      (** The greatest number of threads of a workgroup on each axis. *)
  local_threads_max : int;
      (** The greatest number of threads of a workgroup over all its axes: 1024
          on CUDA, AMD's GPUs and Apple's but Apple2's and Apple3's 512, and 1
          on a target that launches no workgroups. It moves the order of a sum,
          so it is fixed per target. *)
  simd_threads : int;
      (** The threads of a SIMD group, which a compute unit runs one instruction
          for at once: a CUDA warp's 32, an AMD wave's 64 on gfx9 and 32 from
          gfx10, a Metal SIMD group's 32, and 1 on a target that launches no
          workgroups. It moves the order of a sum, so it is fixed per target. *)
  global_prod_max : int list option;
      (** If any, the greatest number of threads on each axis, workgroups times
          their threads. *)
  shared_max : int;  (** The bytes of memory a workgroup shares. *)
  staging : staging;
      (** How a tensor core's operands reach it: through shared memory, in the
          stages {!Stage.depth} counts, or [Direct]ly. *)
  tensor_cores : Tc.t list;  (** The tensor cores, in order of preference. *)
  per_byte_first : int;
      (** The multiply-adds per byte of a contraction's streamed operand up to
          which it streams before a tensor core is tried ({!Heuristic}): where a
          core's tiles start to run faster than threads that stream the operand,
          a crossover of the target's achieved rates. It moves the order of a
          sum, so it is fixed per target, never read from a device. *)
  core_threads : int;
      (** The threads a kernel keeps once a tensor core's splits apply: a split
          applies only while [core_threads / t] workgroups of the core's [t]
          threads remain ({!Heuristic}). Fewer leave memory short of loads in
          flight; more refuse reuse. A float32 contraction's blocking reads it
          too: it takes 4 before 3 only where a 64th of its outputs number at
          least [core_threads], or where a staged product's tile takes it. The
          count moves the order of a sum, so it is fixed per target, never read
          from a device. *)
  stream_threads : int;
      (** The threads that keep a part's memory busy, about as many loads in
          flight as its latency times its bandwidth. A kernel that streams an
          operand runs about as many, or keeps more loads in flight a thread in
          fewer, and a kernel of fewer outputs with a long reduce groups its
          reduce ({!Heuristic}). A kernel without a reduce computes several
          outputs a thread only where as many threads are left. The count moves
          the order of a sum, so it is fixed per target, as [core_threads] is.
      *)
  local_workgroups : int;
      (** The fewest workgroups a split of threads into larger workgroups
          leaves, so that each compute unit of a part takes about as many
          ({!Heuristic}). A local split of a tensor core's [N] keeps the threads
          and packs a workgroup's warps onto one compute unit, which balances
          the units coarser. It governs a core whose operands are not staged; a
          staged core's split shares each copied tile among its warps. Fixed per
          target, as [core_threads] is. *)
  units : int;
      (** The compute units over which a part of the target spreads its
          workgroups, [0] where not stated: a staged core's tile counts the
          bytes its busiest unit copies ({!Stage.tile}). No sum's order follows
          it, but a program is kept under its target alone
          ({!Codegen.program_key}), so it is fixed per target, at the count of
          the part measured, as [local_workgroups] is: a part of another count
          takes the same programs, whose sums keep their order, at another
          speed. *)
  in_flight : int;
      (** The bytes of copies from memory a compute unit keeps in flight to fill
          its shared memory near its peak rate: a copy's least latency times the
          unit's peak rate of fill, by the margin that nine tenths of the peak
          takes. A staged core's trips carry its busiest unit that many bytes
          where its sums' blocks and shared memory allow ({!Stage.tile}). [0]
          where unmeasured, which keeps a staged core's trips at [32] values and
          its tile at [core_threads]'s. It moves no sum's order. Fixed per
          target, as [core_threads] is. *)
  l2 : int;
      (** The bytes of the cache a part of the target's units share between them
          and memory, [0] where not stated, which starts no workgroup in a
          group: a staged core's workgroups start in groups where the operand
          they walk is larger ({!Stage.tile}). It moves no sum's order, but a
          program is kept under its target alone ({!Codegen.program_key}), so it
          is fixed per target, at the part measured, as [units] is: a part of
          another cache takes the same programs at another speed. *)
  seeds : seeds option;
      (** The estimates from which code generation computes the quotients of
          floats and of integers, the remainders of integers and the square
          roots ({!Exact}), and [None] if the target computes its own. *)
  extra_matcher : (unit, Ops.t) Ops.Pattern_matcher.t;
      (** The rewrites the target needs after every other. *)
  launch_members : int;
      (** The most members a launch's program holds ({!Shape.launch}): a launch
          calls each member on its own, and past this count it runs no faster or
          the target's compiler takes longer for each member. A larger launch
          runs as several. *)
  launch_args : int;
      (** The most arguments a launch passes: on CUDA, the 4 KiB of parameters a
          kernel takes, 512 of 8 bytes. A launch of more runs as several. One of
          programs passes an argument once for each that reads it. *)
  launch_locals : bool;
      (** Whether a member of a launch can declare workgroup memory. A member
          that fixes its threads or reduces may hold values there; where this is
          [false], as on Metal, such a member runs alone. *)
  packed_args : bool;
      (** A kernel takes its arguments as bytes: one parameter, which holds each
          argument at its offset ({!Tiny_elf.iter_sig}), a buffer by its
          address. The kernel loads each argument as its type, so the bytes must
          start on 8 bytes, the largest an argument takes. *)
  operations : Op.Set.t;
      (** The operations the target has natively. Code generation decomposes the
          others. *)
  native : Dtype.t -> bool;
      (** [native dt] is [true] iff the target has values of [dt]; see
          {!supported_dtypes}. *)
  fma : Dtype.t -> bool;
      (** [fma dt] holds only where an {!Op.Mulacc} of the float [dt], as the
          target writes it, rounds once to [dt], subnormals aside on a target
          that flushes them. Code generation rewrites a float narrower than a
          float32 otherwise, unless its multiply-add in a float32 already rounds
          once ({!Codegen}). *)
  render : Ops.t list -> string;
      (** [render uops] is the source of the linearized kernel [uops]: a listing
          of its instructions, where [output] is [Instructions]. *)
  output : output;  (** How a kernel's binary is made. *)
}
(** The type for renderers. *)

val host_stack : int
(** [host_stack] is the bytes of the least default stack of a thread among
    the C libraries raven supports, musl's 128 KiB. A host kernel runs on the
    stack of the thread that runs it: a rig pool's worker has 8 MiB, the
    calling thread its own, which a thread a program starts takes at the C
    library's default. *)

val v :
  ?name:string ->
  ?suffix:string ->
  ?supports_float4:bool ->
  ?half8:bool ->
  ?byte_words:bool ->
  ?full_rate_subnormals:bool ->
  ?registers:registers ->
  ?thread_registers:int ->
  ?private_max:int ->
  ?vector_lanes:int ->
  ?has_local:bool ->
  ?has_shared:bool ->
  ?global_max:int list ->
  ?local_max:int list ->
  ?local_threads_max:int ->
  ?simd_threads:int ->
  ?global_prod_max:int list ->
  ?shared_max:int ->
  ?staging:staging ->
  ?tensor_cores:Tc.t list ->
  ?per_byte_first:int ->
  ?core_threads:int ->
  ?stream_threads:int ->
  ?local_workgroups:int ->
  ?units:int ->
  ?in_flight:int ->
  ?l2:int ->
  ?seeds:seeds ->
  ?extra_matcher:(unit, Ops.t) Ops.Pattern_matcher.t ->
  ?launch_members:int ->
  ?launch_args:int ->
  ?launch_locals:bool ->
  ?packed_args:bool ->
  ?operations:Op.Set.t ->
  ?native:(Dtype.t -> bool) ->
  ?fma:(Dtype.t -> bool) ->
  ?render:(Ops.t list -> string) ->
  ?output:output ->
  Helpers.Target.t ->
  t
(** [v target] is the renderer for [target] with these fields. The defaults
    describe a target that renders nothing:
    - [name] is ["Renderer"] and [suffix] is [""];
    - [supports_float4], [has_local] and [has_shared] are [true], [registers],
      [thread_registers] and [private_max] are [None], [half8], [byte_words] and
      [full_rate_subnormals] are [false] and [vector_lanes] is [1];
    - [global_max] and [local_max] are [0x8FFFFFFF] on each axis, and
      [global_prod_max] is [None];
    - [local_threads_max] is [1024], a CUDA block's, and [simd_threads] [32], a
      CUDA warp's;
    - [shared_max] is [32768], and [staging] is [Direct];
    - [tensor_cores] and [operations] are empty, and so are the rules of
      [extra_matcher];
    - [per_byte_first] is [64], [sm_89]'s crossover, [core_threads] is [16384],
      [stream_threads] [32768] and [local_workgroups] [256], [sm_89]'s, which
      every target takes until its own are measured;
    - [units], [in_flight] and [l2] are [0];
    - [launch_members] is [max_int]; CUDA's and Metal's renderers bound it;
    - [launch_args] is [max_int];
    - [launch_locals] is [true];
    - [packed_args] is [false];
    - [seeds] is [None];
    - [native] holds for every data type, and [fma] for {!Dtype.Float32} and
      {!Dtype.Float64};
    - [render] raises [Invalid_argument];
    - [output] is a compiler that returns its source unchanged and caches
      nothing. *)

val symbol : string
(** [symbol] is the name of the kernel in every program's binary, by which a
    launch runs it. *)

val with_compiler : Compiler.t -> t -> t
(** [with_compiler c r] is [r] with its rendered source compiled by [c]. *)

val cachekey : t -> string option
(** [cachekey r] names what makes the binaries of [r]'s programs, in the keys of
    what is kept of them: its compiler's {!Compiler.cachekey}, which is [None]
    if it keeps no binaries, or for [Instructions] a constant, since such a key
    names this library's sources too. *)

val takes_core : t -> Tc.t -> bool
(** [takes_core r tc] is [true] iff a kernel for [r] may compute on [tc]:
    always, but for a float32 core on CUDA or NV, which rounds its inputs to
    TF32 and is taken only under {!Setting.allow_tf32}. *)

val supported_dtypes : t -> Dtype.t list
(** [supported_dtypes r] is the data types of {!Dtype.all}, in order, that [r]
    has natively ({!t.native}), without {!Dtype.Float64} if it has no
    {!Dtype.Int64}: a double cannot be bitcast without a 64-bit integer. *)

val selects : t -> bool
(** [selects r] is whether tolk selects the instructions of [r]'s kernels itself
    ({!t.output}). No compiler follows, so that code generation does first what
    one does to the C of other renderers: it folds what cancels, unrolls loops,
    moves work out of loops and branches, and orders what needs registers. *)

val fills_vectors : t -> bool
(** [fills_vectors r] is whether tolk itself puts the values of [r]'s kernels in
    vector registers: it {!selects} their instructions, and they have such
    registers ([r.registers]). Code generation then gives lanes to what a
    compiler would, and moves whole registers. *)

(**/**)

val with_isa : name:string -> Isa.t -> t -> t
(** [with_isa ~name isa r] is [r] with its kernels written in [isa], whose
    instructions [r] must list ({!t.render}), and [name] added to its name.
    Another set needs another [name]: a program is kept under its renderer's
    name ({!Codegen.program_key}). *)

val with_seeds : name:string -> seeds -> t -> t
(** [with_seeds ~name s r] is [r] with {!t.seeds} [s] and [name] added to its
    name. Other seeds need another [name]: a program is kept under its
    renderer's name ({!Codegen.program_key}). *)
