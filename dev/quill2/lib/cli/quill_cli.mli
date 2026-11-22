(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The [quill] command line.

    [quill run FILE…] runs each notebook in a fresh runner and stores its
    outputs, figures and stamp. [quill check FILE…] runs each one and writes
    nothing; it exits 0 exactly when [quill run] would succeed and change no
    byte of the notebook or its figure directory.

    A notebook's first cell declares the libraries its cells use, with
    [#require "LIB"] directives before any other phrase. quill picks the runner
    of each notebook: the one [--runner EXE] names, which must link exactly the
    declared libraries; quill itself, which links no library, for a notebook
    that declares none; and otherwise the runner it builds for the declaration
    and keeps in its cache, which [--rebuild] builds anew.

    Exit codes: 0 when every cell behaved as declared and, for [check], nothing
    would change; 1 when a cell failed unexpectedly, a [.fails] cell succeeded,
    outputs differ, the notebook is stale or changed during the run, or the
    runner cannot be built or started, or does not link exactly the declared
    libraries; 2 for a malformed notebook, a misplaced [#require] included, or a
    malformed command line; 130 when interrupted, with nothing written. *)

val main : unit -> unit
(** [main ()] runs the command line and exits. *)

(**/**)

val declaration : Quill_doc.t -> (string list, Quill_doc.error list) result
(** [declaration doc] is the sorted libraries [doc] declares, or each misplaced
    or malformed [#require]. *)

val is_ppx : string -> bool option
(** [is_ppx name] is whether the library [name] is a preprocessor, as its [META]
    file says, or [None] when no [META] file describes it. *)

val locks : Unix.file_descr -> string -> bool
(** [locks fd file] is [true] when [fd], open on [file], is still the file at
    that path: neither removed nor replaced since it was opened. A lock on [fd]
    then locks [file]. *)
