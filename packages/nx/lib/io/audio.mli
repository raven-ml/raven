(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Audio files. {!Nx_io.Audio} and {!Nx_io.Audio.decode} document them. *)

type t

val read : string -> Rig.Buffer.t -> t
(** [read path file] is the audio file of the bytes [file] named [path].

    Raises {!Fail.Malformed} without the name as {!Nx_io.Audio.decode} states.
*)

val rate : t -> int
val length : t -> int
val channels : t -> int
val bits : t -> int
val channel_mask : t -> int

val samples : t -> (Nx.host Nx.packed, string) result
(** As {!Nx_io.Audio.samples}. *)

val blocks :
  ?row:int -> t -> rows:int -> (Nx.host Nx.packed, string) result Seq.t
(** As {!Nx_io.Audio.blocks}. *)

val window : t -> row:int -> rows:int -> (Nx.host Nx.packed, string) result
(** As {!Nx_io.Audio.window}. *)
