(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The SafeTensors format. *)

val code : ('v, 's) Nx_array.Dtype.t -> (string * int) option
(** [code dt] is [dt]'s name in the format and its rank in the reference
    implementation's order of the format's dtypes, or [None] if the format has
    no [dt]. A file orders its arrays by decreasing rank. *)

val check_name : by:string -> string -> unit
(** [check_name ~by name] is [()] if {!load} accepts [name] as an array's name.

    Raises [Invalid_argument] naming [by] and [name] if [name] is not UTF-8 or
    is the header's metadata key. *)

val load : Rig.Buffer.t -> Nx.host Archive.t
(** [load file] is the arrays of the bytes [file].

    Raises {!Fail.Malformed} if its header is malformed or the file's length is
    not the one the header describes. *)

val metadata : Rig.Buffer.t -> (string * string) list
(** [metadata file] is the metadata of the bytes [file], in the header's order,
    [[]] if it has none.

    Raises {!Fail.Malformed} as {!load} does, and if a key is given twice. *)

val header :
  by:string ->
  ?metadata:(string * string) list ->
  (string * string * int array * int) list ->
  string
(** [header ~by ~metadata entries] is the header of a file of [metadata]
    (default [[]]) and [entries], each a name, a dtype's code, a shape and a
    length in bytes, whose data follows in that order.

    Raises [Invalid_argument] naming [by] if it is longer than {!load} reads. *)
