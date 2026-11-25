(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** OCaml source as highlighted HTML. *)

val add_escaped : Buffer.t -> string -> unit
(** [add_escaped b s] adds [s] to [b] with the ampersand, angle brackets and
    double quote written as character references. *)

val to_html : ?error:int * int -> ?described_by:string -> string -> string
(** [to_html ?error ?described_by s] is {!Quill_html.highlight}, the span of
    [error] described by the element of id [described_by], when not empty. *)
