(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the disk's suites ask of the system. *)

val set_file_size : int -> int
(** [set_file_size n] sets this process's soft limit of a file's size to [n]
    bytes and ignores [SIGXFSZ], so growing a file past it fails with [EFBIG]:
    [0], the errno, or [-1] on Windows, which has no such limit. *)

val drop_pages : string -> int
(** [drop_pages path] writes the dirty pages of the file at [path] to storage
    and drops its cached pages, so that the next read reaches storage: [0], or
    the errno. On Linux only; [-1] elsewhere. *)

val identified : string -> bool
(** [identified path] is whether the system gives the file at [path] the
    identity by which the disk reopens a file, as [rig_disk.mli] names it: a
    file handle on Linux, an APFS or HFS+ volume on macOS, a file ID on Windows.
    Where it gives none, the disk keeps the file's descriptor until its buffers
    are collected. *)

val fault_reads : wait:float -> unit
(** [fault_reads ~wait] makes the first run of a read of runs of the disk that
    begins after the call fail with an I/O error without reading, as storage
    that fails a read does, and each other run of that read that began wait
    until it failed, then [wait] seconds, before it reads ([rig_disk_fault_runs]
    in [rig_disk_stubs.c]). So at most one run a thread of the read begins
    before the failure. Nothing on Windows. *)

val restore_reads : unit -> unit
(** [restore_reads ()] undoes {!fault_reads}. A read of runs after the failed
    one reads as without {!fault_reads}. *)

val hold_pool : unit -> unit
(** [hold_pool ()] runs a compute job of two chunks on two threads of the
    host's pool ([rig_pool_run] in [rig_pool.h]), whose every chunk lasts until
    {!release_pool}. A domain that calls it holds the pool's compute workers
    until then. *)

val pool_held : unit -> bool
(** [pool_held ()] is whether a chunk of {!hold_pool}'s job began. *)

val release_pool : unit -> unit
(** [release_pool ()] ends {!hold_pool}'s job. *)

val max_descriptors : int
(** [max_descriptors] bounds idle descriptors for files the disk can reopen. *)

val exe : string
(** [exe] is the absolute path of this suite's executable. *)

val dir : string
(** [dir] is this worker's directory beside {!exe}. *)

val own_dir : unit -> unit
(** [own_dir ()] removes files left by dead workers and makes {!dir}. Each
    process that writes its own files calls this once at startup. Only the owner
    removes the directory at exit, so a fork can use it too. *)
