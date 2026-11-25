(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** SHA-256, as FIPS 180-4 defines it. *)

val string : string -> string
(** [string s] is the SHA-256 digest of [s], 32 bytes. *)
