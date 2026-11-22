(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** OCaml source as highlighted HTML. *)

val add_escaped : Buffer.t -> string -> unit
(** [add_escaped b s] adds [s] to [b] with the ampersand, angle brackets and
    double quote written as character references. *)

val to_html : string -> string
(** [to_html s] is {!Quill_html.highlight}. *)
