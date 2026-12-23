(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Operations lowered to tolk, compiled and run on the host.

    What compiles for the host skips the running test where the host's programs
    cannot compile ({!Tolk_engine.compiles}), as where Clang is missing or rig
    links no host code. *)

val target : string -> Tolk.Helpers.Target.t
(** [target s] is the target written [DEVICE:RENDERER:ARCH], as
    ["CUDA:CUDA:sm_89"].

    Raises [Invalid_argument] if [s] is not. *)

val run :
  ?cores:(string * Tolk.Heuristic.cores) list ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  'v array
(** [run f] is the elements, in C order, of [f ()] computed by lowering each
    operation [f] applies ({!Rune.Lower.op}) into one tolk graph, compiled and
    run on the host. A value [f] did not compute is bound as storage that holds
    its elements, read through its layout where it is a view of an array's
    storage, and once however many operations read it, as a compiled call binds
    each argument and capture once. [cores] are what the schedule takes each
    device's kernels to be ({!Tolk.Schedule.create_linear}), by default the
    host's own ({!Tolk.Heuristic.val-cores} of its renderer): given others for
    ["CPU"], the host's schedule keeps apart the products their tensor cores
    take, and computes where they are read the values it would where points run
    at once, though its kernels run without them.

    The graph is compiled once: a graph equal to one {!run} compiled before,
    under the same settings ({!Tolk.Setting.shaping}), but for its storage, runs
    that one's program over its own storage's bytes, as a compiled call runs one
    variant over each call's arguments. Given [cores], it is compiled anew. *)

(** A graph {!run} computes. *)
type graph = One : (unit -> ('v, 's, 'd) Nx.t) -> graph

val prime : graph list -> unit
(** [prime gs] makes the kernels of each graph of [gs], scheduled as {!run}
    schedules it alone, in one compile of them all
    ({!Tolk.Codegen.to_programs}), which renders them on the host's workers and
    gives the host's compiler their sources in few runs: a later run of a graph
    of [gs] finds its kernels made. It computes no result. *)

val primed :
  ('c -> graph list) -> 'c list -> ('c -> 'a) -> 'c -> 'a
(** [primed graphs examples f] is [f], whose first call primes the graphs of
    each of [examples] ({!prime}): a law whose cases take its
    examples' forms finds their kernels made. *)

val nodes : (unit -> ('v, 's, 'd) Nx.t) -> int
(** [nodes f] is the number of nodes of the graph {!run} compiles for [f]: the
    nodes its result reaches ({!Tolk.Ops.toposort}), the calls among them one
    node each. *)

val map : (Tolk.Ops.t -> Tolk.Ops.t) -> (float, 's, 'd) Nx.t -> float array
(** [map f x] is the elements, in C order, of [f] applied to the node of [x]'s
    elements, a [float32] or [float64] array, compiled as {!run} compiles and
    run on the host. [f] keeps the node's shape and type. *)

val work :
  ?rows:bool ->
  ?target:Tolk.Helpers.Target.t ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  int * int
(** [work ~target f] is the arithmetic operations, and the bytes loaded and
    stored, that the kernels of {!run}'s schedule for [f] are estimated to
    perform ({!Tolk.Hcq2.estimate_uop}), summed over its calls, each member of a
    launch one. Where [target] is given, [f] is lowered and its kernels made for
    a host of [target]'s processor, by [target]'s renderer without its toolchain
    ({!Tolk.Cstyle.without_compiler}), so that the estimates do not depend on
    this host's processor. [rows] is {!sources}'s.

    Raises [Invalid_argument] if the schedule runs calls in a loop. *)

val kernels :
  ?cores:(string * Tolk.Heuristic.cores) list ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  int
(** [kernels ~cores f] is the number of kernels of {!run}'s schedule for
    [f], given [cores] as {!run} is, each member of a launch one. *)

val sources :
  ?rows:bool ->
  target:Tolk.Helpers.Target.t ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  (string * Tolk.Ops.t * string) list
(** [sources ~target f] is each kernel of the schedule that computes [f ()]
    on [target]'s device, as [target]'s renderer tells of its kernels
    ({!Tolk.Heuristic.val-cores}), lowered as for a device whose work is not this
    process's code: its name, the sink it was compiled from and the source
    [target]'s renderer writes for it, made without the target's toolchain
    ({!Tolk.Cstyle.without_compiler}), in the order the schedule calls them. If
    not [rows], which defaults to [true], the schedule is told that a thread
    holds no element of a row, and so makes no row kernel
    ({!Tolk.Heuristic.row}). *)

val own_kernels :
  target:Tolk.Helpers.Target.t ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  (string * Tolk.Ops.t) list
(** [own_kernels ~target f] is each kernel of its own that [f ()], lowered as
    {!sources} lowers it, calls ({!Tolk.Shape.custom_kernel}): its sink's name
    ({!Tolk.Ops.kernel_info}), which the lowering gave it, and its sink,
    unlinearized, in {!Tolk.Ops.toposort}'s order of the calls. The graph is
    not scheduled: the kernels a schedule would make of the rest of it are not
    among them. *)

val derivative_kernels :
  ?transposed:bool ->
  target:Tolk.Helpers.Target.t ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  (string * Tolk.Ops.t) list option list
(** [derivative_kernels ~target f] is, for each [Nx.attention] [f ()]
    computes, in turn, the kernels of their own that its derivative calls on
    [target]'s device, at the call's own [o] and [lse], as {!own_kernels} gives
    them, or [None] where the derivative takes its default, and so has no
    kernels of attention's own ([Rune.attention_linear]): where [transposed]
    (default), its transpose's at cotangents of ones, else its own at tangents
    of ones of the query, keys and values. *)
