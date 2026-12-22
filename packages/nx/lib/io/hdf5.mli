(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** HDF5 files. {!Nx_io.Hdf5}, {!Nx_io.Hdf5.decode} and
    {!Nx_io.Hdf5.decode_partial} document them. A group or a dataset keeps its
    file's bytes or its partial file, and its header's messages, which its
    readers decode. *)

type 'e t

type 'd attribute =
  | Array : ('v, 's, 'd) Nx.t -> 'd attribute
  | String : string -> 'd attribute
  | Strings : { shape : int array; strings : string array } -> 'd attribute

module Group : sig
  type 'e t

  val path : _ t -> string
  val attributes : _ t -> (string list, string) result
  val attribute : 'e t -> string -> (Nx.host attribute, 'e) result
end

val read : 'e Partial.source -> ('e Group.t list * 'e t list, 'e) result
(** [read s] is as {!Nx_io.Hdf5.decode} and {!Nx_io.Hdf5.decode_partial} state.
*)

val path : _ t -> string
val shape : _ t -> (int array, string) result
val chunk : _ t -> (int array option, string) result
val nbytes : _ t -> (int, string) result
val attributes : _ t -> (string list, string) result
val attribute : 'e t -> string -> (Nx.host attribute, 'e) result
val values : 'e t -> (Nx.host Nx.packed, 'e) result

val lookup3 : ?init:int -> string -> int

val window :
  'e t -> start:int array -> shape:int array -> (Nx.host Nx.packed, 'e) result
(** As {!Nx_io.Hdf5.window}. *)

val rows :
  'e t -> row:int array -> rows:int array -> (Nx.host Nx.packed, 'e) result
(** As {!Nx_io.Hdf5.rows}. *)

val strings : 'e t -> Nx.host Nx.packed -> (string array, 'e) result
(** As {!Nx_io.Hdf5.strings}. *)
