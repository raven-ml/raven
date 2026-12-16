(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the CUDA suite and bench share: the GPU, the harness's kernels and runs
    of them as rig's launches, calls of nx.cuda's contractions, reductions and
    scans, their device time, and operands drawn on the device. *)

(** {1:gpu The GPU} *)

type gpu
(** The type for the GPU the suite runs on: the machine's NVIDIA GPU 0 through
    one of rig's drivers. *)

val gpu : unit -> gpu
(** [gpu ()] is GPU 0, opened at the first call and kept for the process:
    through CUDA's library, or through NVIDIA's kernel driver and rig.nv if the
    environment variable [NX_CUDA_RIG] is ["nv"]. It skips the test if that
    driver opens no GPU 0.

    Raises [Failure] if nx.cuda does not compute on it, and [Invalid_argument]
    if [NX_CUDA_RIG] names neither ["cuda"] nor ["nv"]. *)

val through_nv : unit -> bool
(** [through_nv ()] is [true] iff {!gpu} opens GPU 0 through rig.nv. *)

val device : gpu -> Rig.t
(** [device g] is [g]'s device. *)

val arch : gpu -> string
(** [arch g] is [g]'s compute capability, as ["sm_89"]. *)

val sms : gpu -> int
(** [sms g] is [g]'s count of multiprocessors: as CUDA counts them, or as
    rig.nv's description of the GPU states its clusters. *)

(** {1:images Images} *)

type image
(** The type for loaded cubins. *)

val harness : gpu -> image
(** [harness g] is the harness's cubin (harness.h) loaded on [g] once. *)

(** {1:launches Launches} *)

(** The type for a kernel's parameters, laid out in order as 8-byte words: its
    addresses first. *)
type param =
  | A of Rig.Buffer.t  (** The address of a buffer's first byte. *)
  | W of int  (** A 64-bit word. *)
  | D of int * int  (** Two 32-bit words. *)

type launch
(** The type for launches of a kernel, by name. *)

val launch :
  string ->
  grid:int * int * int ->
  block:int ->
  ?shared:int ->
  param list ->
  launch
(** [launch k ~grid ~block ~shared ps] is a launch of the kernel [k] over [grid]
    blocks of [block] threads along X, with [shared] dynamic shared bytes
    (defaults to [0]) and the parameters [ps].

    Raises [Invalid_argument] if an address follows another parameter. *)

type run
(** The type for runs: launches of an image's kernels, a driver's copy, or a
    call of one of nx.cuda's kernels ({!section-calls}). A run keeps the
    buffers it names. *)

val record : image -> launch list -> run
(** [record i ls] is the run of [ls], in order, as one submission's launches,
    every buffer they address written.

    Raises [Invalid_argument] if [i] has no kernel a launch names. *)

val driver_copy : src:Rig.Buffer.t -> dst:Rig.Buffer.t -> run
(** [driver_copy ~src ~dst] is the driver's copy of [src]'s bytes into [dst], a
    {!Rig.Submission.copy} part, which runs on the copy engine. *)

(** {1:runs Runs} *)

val run : gpu -> run -> unit
(** [run g r] runs [r], launches on [g]'s queue ["COMPUTE:0"], a driver copy on
    ["COPY:0"], and returns once it is done. *)

val call : run -> unit
(** [call r] calls the kernel of the call [r] once and returns once its work is
    queued. It allocates nothing beyond what nx.cuda's kernel allocates.

    Raises [Invalid_argument] if [r] is not a call, and [Failure] if nx.cuda
    declines it. *)

val issue : gpu -> count:int -> run -> unit
(** [issue g ~count r] calls the kernel of the call [r] [count] times behind a
    hold, releases the hold, and returns once their work is done. With a warm
    [r] it allocates nothing beyond what the calls allocate.

    Raises [Invalid_argument] if [r] is not a call. *)

val busy : gpu -> run -> count:int -> unit
(** [busy g r ~count] runs [r] [count] times with no hold and returns once they
    are done: work that brings the GPU's clock to where [r] keeps it. *)

val device_time : gpu -> run -> count:int -> float
(** [device_time g r ~count] runs [r] [count] times and is the GPU's time per
    run, in seconds: the span between two timer stamps around the runs on
    ["COMPUTE:0"], behind a kernel that holds it until every run is queued, so
    that the host never starves the GPU. A long [count] is cut into rounds of at
    most 512 launches, their spans summed. The hold waits for the host to make
    a round's calls, which is how long they take: a call that allocates and
    frees workspace can take 100 ms on fudge. A [count] of a few milliseconds
    of the GPU's time holds it no longer; warm the GPU with {!busy}.

    Raises [Failure] if a round's launches outgrew the stream, or its calls
    their hold, before its hold ran out. *)

val sm_clock : gpu -> float
(** [sm_clock g] is the clock of one of [g]'s multiprocessors, in MHz, over a
    million of its cycles. Measured right after work, it is the clock the work
    ended at: the GPU moves its clock over milliseconds. *)

(** {1:floors Floors} *)

val floor_copy : ins:Rig.Buffer.t list -> out:Rig.Buffer.t -> launch
(** [floor_copy ~ins ~out], a launch of the {!harness}, writes to each 16-byte
    vector of [out] the XOR of the vectors at its index in the one to three
    [ins] that reach it: the copy floor of work that reads [ins] and writes
    [out].

    Raises [Invalid_argument] if [ins] has none or more than three buffers, or a
    buffer's length is not a multiple of 16. *)

val floor_read : gpu -> Rig.Buffer.t -> launch
(** [floor_read g b], a launch of the {!harness}, reads [b]'s 16-byte vectors
    and writes a word per block: the floor of a reduction over [b].

    Raises [Invalid_argument] if [b]'s length is not a multiple of 16. *)

(** {1:calls Calls of nx.cuda's kernels} *)

type operand = {
  buffer : Rig.Buffer.t;
  dtype : int;  (** Its dtype's code. *)
  shape : int array;
  strides : int array;  (** In elements. *)
  first : int;  (** Bytes from the buffer's start to element 0. *)
}
(** The type for operands of nx.cuda's kernels. *)

val contract :
  gpu ->
  a:operand ->
  b:operand ->
  ?init:operand ->
  y:operand ->
  batch:(int * int) list ->
  contracting:(int * int) list ->
  acc:int ->
  unit ->
  run option
(** [contract g ~a ~b ~init ~y ~batch ~contracting ~acc ()] computes the
    contraction with {!Nx_cuda.contract} into [y], its work
    queued on [g], and is the run that computes it again; or [None] if
    nx.cuda declines it. [batch] and [contracting] pair an axis of [a] with
    one of [b].

    Raises what {!Nx_cuda.contract} raises, and [Invalid_argument] for a
    refusal or an [init] of another dtype than [y]'s. *)

val reduce :
  gpu ->
  Nx_kernel.monoid ->
  axes:int list ->
  x:operand ->
  y:operand ->
  run option
(** [reduce g m ~axes ~x ~y] reduces [x] by [m] along [axes] into [y] with
    {!Nx_cuda.reduce}, a load of [x] read plain, its work queued on [g], and is
    the run that computes it again; or [None] if nx.cuda declines it.

    Raises what {!Nx_cuda.reduce} raises, and [Invalid_argument] for a
    refusal. *)

val scan :
  gpu -> Nx_kernel.monoid -> axis:int -> x:operand -> y:operand -> run option
(** [scan g m ~axis ~x ~y] scans [x] by [m] along [axis] into [y] with
    {!Nx_cuda.scan}, as {!reduce} reduces. *)

val array : operand -> Nx_array.any
(** [array o] is [o] as an array over its buffer. *)

val loop_launches : int
(** [loop_launches] is the launches a call of nx.cuda's [map], [reduce] or
    [scan] counts for in a round of queued launches: more than it submits,
    since each launch carries 32 KiB of parameters. *)

val kernel_call :
  what:string ->
  launches:int ->
  Nx_array.any list ->
  (unit -> Nx_array.answer) ->
  run option
(** [kernel_call ~what ~launches arrays f] calls [f], a call of nx.cuda's
    kernel [what] over [arrays] that submits at most [launches] launches,
    and is the run that calls it again; or [None] if nx.cuda declines it.

    Raises [Invalid_argument] for a refusal. *)

(** {1:memory Memory} *)

val buffer : gpu -> int -> Rig.Buffer.t
(** [buffer g n] is [n] bytes of [g]'s memory. *)

val read : Rig.Buffer.t -> string
(** [read b] is [b]'s bytes, copied to the host. *)

val write : Rig.Buffer.t -> string -> unit
(** [write b s] copies [s] into [b], of [s]'s length. *)

(** How {!generate} draws values ([harness.h]'s [nx_harness_draw]). *)
type draw =
  | Uniform  (** Floats in [\[-1, 1)], integers over their range. *)
  | Wide of int
      (** Floats of a random sign and an exponent uniform in [[-e, e]]; integers
          as [Uniform]. *)
  | Small  (** Integers in [\[-8, 8)], or [\[0, 16)] unsigned. *)

val generate :
  gpu -> Rig.Buffer.t -> ('v, 's) Nx_array.Dtype.t -> draw -> seed:int -> unit
(** [generate g b dt d ~seed] fills [b] with elements of [dt] drawn by [d] from
    [seed], each a function of [seed] and its index: as many as [b] holds.

    Raises [Invalid_argument] if [dt] is complex or narrower than a byte: it
    draws the floats from float64 to float8, the integers and booleans. *)

(** {1:loops Loops} *)

val loop_over : int -> int -> bool -> int
(** [loop_over l d small] is [l / d] as a loop's kernel divides an index [l] by
    the product [d] of its inner extents, in 32 bits where [small]. *)
