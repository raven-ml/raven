(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** HDF5 files. {!Nx_io.Hdf5}, {!Nx_io.Hdf5.decode} and
    {!Nx_io.Hdf5.decode_partial} document them. A group or a dataset keeps its
    file's bytes or its partial file, and its header's messages, which its
    readers decode. *)

type t

module Group : sig
  type t

  val path : t -> string
  val attributes : t -> (string list, string) result
  val attribute : t -> string -> (Nx.host Nx.packed, string) result
end

val read : string -> Rig.Buffer.t -> Group.t list * t list
(** [read path file] is the groups and the datasets of the bytes [file] named
    [path].

    Raises {!Fail.Malformed} without the name as {!Nx_io.Hdf5.decode} states. *)

val decode : Partial.t -> (Group.t list * t list, Partial.error) result
(** As {!Nx_io.Hdf5.decode_partial}. *)

val path : t -> string
val shape : t -> (int array, string) result
val chunk : t -> (int array option, string) result
val attributes : t -> (string list, string) result
val attribute : t -> string -> (Nx.host Nx.packed, string) result
val values : t -> (Nx.host Nx.packed, string) result

val lookup3 : ?init:int -> string -> int

val window :
  t ->
  start:int array ->
  shape:int array ->
  (Nx.host Nx.packed, Partial.error) result
(** As {!Nx_io.Hdf5.window}. *)

val rows :
  t ->
  row:int array ->
  rows:int array ->
  (Nx.host Nx.packed, Partial.error) result
(** As {!Nx_io.Hdf5.rows}. *)

val strings : t -> Nx.host Nx.packed -> (string array, string) result
(** As {!Nx_io.Hdf5.strings}. *)
