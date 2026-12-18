(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Setup shared by rig's benchmarks. Workers set up one row at a time in the
    parent's working directory. File errors raise [Sys_error]. *)

val no_huge_pages : unit -> unit
(** [no_huge_pages ()] keeps newly faulted host memory on base pages on Linux.
    Otherwise page size at each fault depends on the host's fragmentation. Does
    nothing elsewhere. Raises [Failure] if the kernel refuses. *)

val files : unit -> (string -> int -> string) * (string -> string)
(** [files ()] is [(data, fresh)] for a suite. Call it before [Thumper.run] to
    give the workers one directory on the current filesystem, removed when the
    parent exits normally.

    For a plain file name [name], [data name n] is the path of a file of [n]
    nonzero bytes, written once. Use the same size for each use of a name.
    [fresh name] removes any previous file of that name and gives its path. Use
    separate names for inputs and outputs. *)
