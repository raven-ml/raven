(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Where an encoder writes. {!Nx_io.type-sink} states what a sink does. *)

type t = Lz.bigbytes -> unit

val string : t -> string -> unit
(** [string s x] gives [s] the bytes of [x], copied into memory of their own,
    and nothing if [x] is empty. Encoders give their headers and text this way.
*)
