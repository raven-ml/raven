(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The host's worker threads.

    The pool's interface is C, [rig_pool.h]. This module readies it as the
    program starts, before any thread uses it, and gives its counts of cores to
    OCaml. *)

val cores : unit -> int
(** [cores ()] is [rig_pool_cores ()]: the cores the process may occupy, the
    most threads a job runs on. *)

val performance_cores : unit -> int
(** [performance_cores ()] is [rig_pool_performance_cores ()]: the cores the
    process may occupy that run compute-bound work at more than half the speed
    of the fastest. *)
