(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** nx.cuda as nx.kernel's suites run it. *)

val gpu : unit -> Nx_kernels_support.backend
(** [gpu ()] is nx.cuda on the machine's NVIDIA GPU 0 through CUDA, as ["cuda"],
    opened at the first call by {!Nx_kernels_support.open_gpu}, which skips the
    test where there is none. *)

val nv : unit -> Nx_kernels_support.backend
(** [nv ()] is nx.cuda on GPU 0 through NVIDIA's kernel driver and rig.nv, as
    ["cuda/nv"], opened at the first call. Its kernels are the cubin CUDA loads,
    so its suites check that its results are CUDA's bits. It skips the test
    where {!gpu} does or rig.nv opens no GPU. *)

val declared : Nx_kernels_support.declared option
(** [declared] is {!gpu}'s backend, where {!Nx_kernels_support.gpu_kernels} and
    the host is no Apple one. *)

val declared_nv : Nx_kernels_support.declared option
(** [declared_nv] is {!nv}'s backend, where {!Nx_kernels_support.gpu_kernels}
    and the host is a Unix but no Apple one. *)
