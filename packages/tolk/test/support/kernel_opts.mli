(** Kernel optimisations, the settings they run under, the renderers they
    target, and what an optimised kernel must still write.

    The readers take golden cells as tinygrad prints them. *)

open Tolk

(** {1:opts Optimisations} *)

val opt : Opt.t Windtrap.testable
(** [opt] compares optimisations structurally, orders them by {!Opt.compare} and
    prints them as tinygrad does ({!Opt.pp}). *)

val opt_of_cell : string -> Opt.t
(** [opt_of_cell s] is the optimisation tinygrad prints as [s]:
    [Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))].

    Raises [Failure] naming [s] if it is not one. *)

val opts_of_cell : string -> Opt.t list
(** [opts_of_cell s] is the optimisations of the tuple tinygrad prints as [s]:
    [()], [(o,)] or [(o0, o1)], each [o] as {!opt_of_cell} reads it.

    Raises [Failure] naming [s] if it is not one. *)

(** {1:settings Settings} *)

val settings_of_cell : string -> Setting.binding list
(** [settings_of_cell s] binds the settings of [s], space-separated [NAME=value]
    pairs such as [ALLOW_TF32=1], which name the environment variables of
    {!Setting.allow_tf32} and {!Setting.noopt}. A pair that {!target_of_cell}
    reads binds nothing. It binds {!Setting.allow_fp8_core} too, whatever [s]
    is: tinygrad takes that core unasked.

    Raises [Failure] naming a pair that is none of these. *)

(** {1:renderers Renderers} *)

val rebuilt :
  ?name:string ->
  ?registers:Renderer.registers option ->
  ?private_max:int option ->
  ?has_shared:bool ->
  ?staging:Renderer.staging ->
  ?tensor_cores:Tc.t list ->
  ?units:int ->
  ?in_flight:int ->
  ?native:(Dtype.t -> bool) ->
  ?render:(Ops.t list -> string) ->
  Renderer.t ->
  Renderer.t
(** [rebuilt r] is [r] with the fields given. A program is kept under its
    renderer's name ({!Codegen.program_key}), so a renderer that compiles
    otherwise than [r] takes another [name]. *)

val unstaged : Renderer.t -> Renderer.t
(** [unstaged r] is [r], under another name, whose kernels read every operand
    where it lies: its tensor cores take none through shared memory, and it
    bounds no frame, so that the host holds no panel. *)

val target_of_cell : string -> Renderer.t -> Renderer.t
(** [target_of_cell s r] is [r] as the settings of [s] that tolk has as facts of
    its target change it, under another name unless [s] is empty: at [TC=0] it
    has no tensor core, and at [EMULATED_DTYPES=long,half] it lacks those data
    types, {!Dtype.Uint64} with {!Dtype.Int64}. [TC_OPT=2] is the level at which
    tolk's cores pad, and changes nothing.

    Raises [Failure] on another [TC] or [TC_OPT]. *)

val renderer_of_row : (string -> string) -> Renderer.t
(** [renderer_of_row cell] is the renderer of a row with the columns [device],
    [arch], [has_local], [has_shared], [shared_max] and [registers], the vector
    registers' number and bytes as [16x32] or none if empty, and the tensor
    cores of its device and architecture: {!Tc.metal} on [METAL], [Tc.cuda arch]
    on [CUDA] and [NV], and [Tc.amd arch] on [AMD], none elsewhere. Its
    {!Tolk.Renderer.t.simd_threads} and {!Tolk.Renderer.t.local_threads_max} are
    its device's and architecture's: 64 and 1024 on gfx9, 1 and 1 on [CPU], and
    32 and 1024 elsewhere. It stages no operand. A column [per_byte_first] gives
    {!Tolk.Renderer.t.per_byte_first}, and a column [units]
    {!Tolk.Renderer.t.units}, each its default where the row has none or it is
    empty.

    Raises [Failure] if their number is not the row's [tensor_cores]. *)

(** {1:writes Writes} *)

val inputs : Ops.t -> (int * Dtype.value array) list
(** [inputs k] is the storage of [k]'s parameters, by slot: small integers,
    exact in every data type, so that a sum of products of them is computed
    exactly whatever its order. *)

val variables : Ops.t -> (string * int) list
(** [variables k] binds each of [k]'s variables to its greatest value. *)

val writes : Ops.t -> (int * int * Dtype.value) list
(** [writes k] is what the kernel [k] writes ({!Interpreter.writes}) from its
    {!inputs}, its {!variables} and the variables its scalar parameters hold
    bound to their greatest values. *)

val write : (int * int * Dtype.value) Windtrap.testable
(** [write] compares writes ({!Interpreter.writes}) by slot, index and value,
    floats up to a relative [1e-5], which reassociating a floating point sum
    stays within. *)
