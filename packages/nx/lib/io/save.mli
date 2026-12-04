(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Saves that leave, after a crash, the old file or the whole new one. {!Nx_io}
    states what a save promises, and {!Rig_disk.replace} how it is kept. *)

val write : string -> (Unix.file_descr -> unit) -> unit
(** [write path f] is [Rig_disk.replace path f]. A [Failure], [Sys_error] or
    [Unix.Unix_error] from [f] or from the replace raises [Failure] naming
    [path], and an [Invalid_argument] from [f] passes unchanged. A refused
    rename keeps the new file, which the [Failure] names. *)

val string : Unix.file_descr -> string -> unit
(** [string fd s] writes [s] to [fd]. *)

val bytes :
  Unix.file_descr ->
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t ->
  unit
(** [bytes fd b] writes [b] to [fd]. *)
