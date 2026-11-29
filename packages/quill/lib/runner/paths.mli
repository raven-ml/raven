(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Answers' paths through a wrapped library's alias module.

    dune compiles a wrapped library [Lib]'s modules with [-open Lib__], so an
    interface that names a sibling's type [M.t] holds the path [Lib__.M.t], and
    an exception's runtime name is [Lib__M.E]. Answers write such a path
    [Lib.M…] when the cell's [Lib.M] is, through its aliases, that sibling. *)

val install : unit -> unit
(** [install ()] makes the compiler's outcome printers ({!Oprint}) write
    [Lib.M…] for each identifier [Lib__.M…] or [Lib__M…] they print, when
    [Lib.M], looked up in {!Toploop.toplevel_env} as they print, is an alias of
    the sibling. Call it after the toplevel's initialization. *)
