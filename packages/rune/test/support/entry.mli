(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Other entries of nx.cpu's matrix routines ({!Nx_cpu.with_linalg_entry}). *)

val out_of_memory : unit -> int
(** [out_of_memory ()] is the address of an entry that computes nothing and
    answers that memory ran out. *)
