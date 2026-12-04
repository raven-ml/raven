(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** TIFF files. {!Nx_io.Tiff}, {!Nx_io.Tiff.decode},
    {!Nx_io.Tiff.decode_partial} and {!Nx_io.Tiff.encode} document them. An IFD
    keeps its file's bytes or its partial file, from which {!window} and
    {!samples} read. *)

type value =
  | Byte of int array
  | Ascii of string
  | Short of int array
  | Long of int array
  | Rational of (int * int) array
  | Sbyte of int array
  | Undefined of string
  | Sshort of int array
  | Slong of int array
  | Srational of (int * int) array
  | Float of float array
  | Double of float array
  | Long8 of int64 array
  | Slong8 of int64 array

type t
type compression = Uncompressed | Deflate

val read : string -> Rig.Buffer.t -> t list
(** [read path file] is the IFDs of the bytes [file] named [path].

    Raises {!Fail.Malformed} without the name as {!Nx_io.Tiff.decode} states. *)

val decode : Partial.t -> (t list, Partial.error) result
(** As {!Nx_io.Tiff.decode_partial}. *)

val tags : t -> (int * value) list

val window :
  t ->
  row:int ->
  col:int ->
  rows:int ->
  cols:int ->
  (Nx.host Nx.packed, Partial.error) result
(** As {!Nx_io.Tiff.window}. *)

val samples : t -> (Nx.host Nx.packed, string) result
(** As {!Nx_io.Tiff.samples}. *)

val encode :
  ?tile:int * int ->
  ?compression:compression ->
  ?tags:(int * value) list ->
  ('v, 's, 'd) Nx.t ->
  Sink.t ->
  unit
(** Raises [Invalid_argument] naming [Nx_io.Tiff.encode] and {!Fail.Malformed}
    as {!Nx_io.Tiff.encode} states. *)
