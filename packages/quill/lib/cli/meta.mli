(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Installed libraries as their findlib [META] files describe them.

    The library [p.a.b] is described by the [META] file of the package [p], in
    the block [package "a" ( package "b" ( … ) )]. That file is [DIR/p/META] for
    the first [DIR] that has one among the directories of [OCAMLPATH], then the
    directory of the standard library quill was built with and its parent: where
    findlib looks when no configuration file says otherwise. *)

type t
(** The type for a library's description. *)

val find : ?metas:string -> string -> t option
(** [find ?metas name] is the description of the library [name], or [None] when
    no [META] file describes it or the file does not read. A file
    [metas/META.p], as dune writes at the root of a workspace for each of its
    packages [p], describes [p] before the installed one. *)

val requires : t -> string list
(** [requires t] are the libraries [t] requires under no predicate: those its
    [requires] fields without predicates name, in order. *)

val is_ppx : t -> bool
(** [is_ppx t] is [true] when [t] is a preprocessor: it sets [ppx], or
    [library_kind] to [ppx_rewriter] or [ppx_deriver]. *)
