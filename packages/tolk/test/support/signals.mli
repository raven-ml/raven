(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The real-time signals of the C library. *)

val sigrtmin : unit -> int option
(** [sigrtmin ()] is the C library's [SIGRTMIN], the first real-time signal a
    program may use, numbered as the system numbers it, or [None] where the
    system has no real-time signals. On Linux the C library keeps for itself the
    signals from 32, the system's first real-time signal, up to [SIGRTMIN]. *)
