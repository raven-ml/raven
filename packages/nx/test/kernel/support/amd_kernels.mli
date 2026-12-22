(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** nx.amd as nx.kernel's suites run it. *)

val gpu : unit -> Nx_kernels_support.backend
(** [gpu ()] is nx.amd on the machine's AMD GPU 0 through Linux's amdgpu driver,
    as ["amd"], opened at the first call by {!Nx_kernels_support.open_gpu},
    which skips the test where there is none. *)

val declared : Nx_kernels_support.declared option
(** [declared] is {!gpu}'s backend, where {!Nx_kernels_support.gpu_kernels} and
    the host is a Unix but no Apple one. *)
