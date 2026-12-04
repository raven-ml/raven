(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** WAV files. {!Nx_io.Audio} and {!Nx_io.Audio.decode} document them. A value
    keeps its file's bytes, from which {!window} and {!samples} read. Functions
    raise {!Fail.Malformed} without the name. *)

type t

val read : Rig.Buffer.t -> t
(** [read file] is the WAV file of the bytes [file].

    Raises {!Fail.Malformed} as {!Nx_io.Audio.decode} states. *)

val rate : t -> int
val length : t -> int
val channels : t -> int
val bits : t -> int
val channel_mask : t -> int

val samples : t -> Nx.host Nx.packed
(** Raises {!Fail.Malformed} as {!Nx_io.Audio.samples} states. *)

val window : t -> row:int -> rows:int -> Nx.host Nx.packed
(** [window t ~row ~rows] requires the rows to lie in [t]'s.

    Raises {!Fail.Malformed} as {!Nx_io.Audio.window} states. *)

val encode :
  ?bits:int ->
  ?channel_mask:int ->
  rate:int ->
  ('v, 's, 'd) Nx.t ->
  Sink.t ->
  unit
(** Raises [Invalid_argument] naming [Nx_io.Audio.encode_wav] and
    {!Fail.Malformed} as {!Nx_io.Audio.encode_wav} states. *)
