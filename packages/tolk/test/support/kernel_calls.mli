(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Targets, kernels and storage that the suites of {!Tolk.Compile} and
    {!Tolk.Hcq2} build calls from. *)

open Tolk

(** {1:targets Targets} *)

val target_of_string : string -> Helpers.Target.t
(** [target_of_string s] is the target that {!Helpers.Target.pp} writes [s] for,
    with an interface that holds no [:] and no properties, as
    ["CUDA:CUDA:sm_89"].

    Raises [Invalid_argument] if [s] is written for no such target. *)

val host : Renderer.t
(** [host] is the renderer of a host of level x86-64-v3, for tests that lower a
    host's kernels and run none. It needs no compiler, on any machine. *)

(** {1:kernels Kernels} *)

val buffer : ?dtype:Dtype.t -> int -> int -> Ops.t
(** [buffer ~dtype slot n] is the parameter at [slot] of [n] elements of [dtype]
    (default {!Dtype.Float32}). *)

val map_kernel :
  ?name:string -> ?beam:int -> ?n:int -> ?src:int -> (Ops.t -> Ops.t) -> Ops.t
(** [map_kernel ~name ~beam ~n ~src f] is the kernel [name] (default ["map"])
    asking for a beam search of [beam] (default [0]) that stores [f] of each of
    the [n] (default [4]) float32 elements of slot [src] (default [1]) into slot
    0. *)

val plus_one : Ops.t
(** [plus_one] is the {!map_kernel} that adds [1.]. *)

val program : Ops.t -> Ops.t
(** [program kernel] is [kernel]'s program for {!host}. *)

val copy_call : Ops.t -> Ops.t -> Ops.t
(** [copy_call dst src] is the call that copies [src] into [dst], [src]
    broadcast to [dst]'s shape. *)

(** {1:storage Storage} *)

val storage : ?device:string -> ?dtype:Dtype.t -> int -> Ops.t
(** [storage ~device ~dtype n] is new storage of [n] elements of [dtype]
    (default {!Dtype.Float32}) on [device] (default ["CPU"]). *)

(** {1:settings Settings} *)

val plain : (unit -> 'a) -> 'a
(** [plain f] is [f ()] without colour, which kernel names carry and the
    recorded goldens lack. *)
