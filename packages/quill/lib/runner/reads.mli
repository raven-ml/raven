(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The toplevel names a phrase reads.

    A phrase reads the head of every long identifier in its text, in every
    namespace, as the environment before the phrase resolves it: [r] reads [r],
    [M.r] and [M.t] read [M], and [r] under a toplevel [open M] reads [M]. A
    local binding that shadows a toplevel name still reads it, so reads only err
    toward more names. Names of the libraries the runner links are not toplevel
    names. *)

val of_phrase : Env.t -> Parsetree.toplevel_phrase -> Ident.t list
(** [of_phrase env phrase] is what [phrase] reads in [env]. *)

val of_source : Env.t -> string -> Ident.t list
(** [of_source env source] is what the phrases of [source] read in [env], or
    nothing if [source] does not parse. *)
