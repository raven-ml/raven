(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Writing HDF5 files. {!Nx_io.Hdf5.encode} documents it. *)

type 'd attribute =
  | Array : ('v, 's, 'd) Nx.t -> 'd attribute
  | String : string -> 'd attribute
type 'd node

val dataset :
  ?chunk:int array ->
  ?attributes:(string * 'd attribute) list ->
  ('v, 's, 'd) Nx.t ->
  'd node

val group :
  ?attributes:(string * 'd attribute) list -> (string * 'd node) list -> 'd node

val encode :
  ?attributes:(string * 'd attribute) list ->
  (string * 'd node) list ->
  Sink.t ->
  unit
