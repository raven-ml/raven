(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels set up for launch on a GPU.

    A launch of a cubin's kernel ({!Cubin.type-kernel}) depends on the GPU as
    well: its compute engine's class sets the launch descriptor's version and
    the layout of the driver's parameters, and the GPU's limits bound the shared
    memory and threads a launch may take.

    Constant bank [0] is written anew for each launch: the driver's
    parameters ({!Qmd.val-parameters}), then the kernel's. A launch's
    descriptor is built from a {!t} ({!Qmd.make}).

    {b References.} The CUDA C++ Programming Guide, "Technical Specifications
    per Compute Capability", for compute capabilities 8.0 to 12.0: the registers
    and constant memory a kernel may use. *)

type t = private {
  kernel : Cubin.kernel;  (** The kernel. *)
  gpu : Gpu.t;  (** The GPU. *)
}
(** The type for kernels set up for launch on a GPU: a kernel, and a GPU whose
    launches can take it. *)

val make : Gpu.t -> Cubin.kernel -> (t, string) result
(** [make g k] is [Ok l], [k] set up for launch on [g], or [Error msg] if [k]
    takes more than a launch can, [msg] saying which:
    - more shared memory than {!max_shared_bytes}, the 1 KiB the driver reserves
      included;
    - more than 255 registers a thread;
    - a constant bank of index outside \[[0];[7]\], the banks a launch
      descriptor names, or of more than 64 KiB;
    - parameters that end past its constant bank [0] ({!banks}).

    Raises [Invalid_argument] if [g.compute_class] is none of the classes
    {!Gpu.t} names, or if [g.sass_version] is outside \[[0];[0xff]\], the
    versions a launch descriptor holds. *)

val max_bank_bytes : int
(** [max_bank_bytes] is the most bytes of a constant bank a launch reads, 64
    KiB: {!make} refuses a kernel's bank of more. *)

val banks : t -> Cubin.bank list
(** [banks l] is the constant banks a launch addresses: the kernel's
    ({!Cubin.type-kernel}), with a bank [0] of 352 bytes at offset [0] first if
    it has none. *)

val local_bytes : t -> int
(** [local_bytes l] is the local memory each thread of a launch needs: the
    kernel's stack and the 576 bytes the driver reserves. *)

val max_shared_bytes : int
(** [max_shared_bytes] is the most shared memory a block takes, 100 KiB. *)

val shared_bytes : t -> int
(** [shared_bytes l] is the shared memory each block of [l] takes of its own:
    the kernel's and the driver's 1 KiB, rounded up to 128 bytes. *)

val dynamic_shared : t -> int
(** [dynamic_shared l] is the most dynamic shared memory a block of [l] may take
    beside its own ({!Qmd.field-shared}): {!max_shared_bytes} less
    {!shared_bytes}[ l]. *)

val max_blocks : shared_bytes:int -> int
(** [max_blocks ~shared_bytes] is the most blocks of a kernel of [shared_bytes]
    of shared memory that one processor has the memory to run at once: those
    whose {!val-shared_bytes} are {!max_shared_bytes} together, or [0] if a
    launch can't take one. *)

val max_threads : t -> int
(** [max_threads l] is the most threads a block of [l] may have: [1024], or
    fewer for the registers its threads use. *)

val max_registers : threads:int -> int
(** [max_registers ~threads] is the most registers, up to [255], that each
    thread of a kernel may use ({!Cubin.type-kernel}) for its blocks to have
    [threads] ({!max_threads}).

    Raises [Invalid_argument] if [threads] is not from [1] to [1024]. *)
