(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Delimited text. {!Nx_io.Text} states the format. *)

val encode : sep:string -> ('v, 's, 'd) Nx.t -> Sink.t -> unit

val decode :
  sep:string ->
  comments:string ->
  skiprows:int ->
  ('v, 's) Nx_array.Dtype.t ->
  Rig.Buffer.t ->
  ('v, 's, Nx.host) Nx.t
