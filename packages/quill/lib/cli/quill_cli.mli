(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The [quill] command line.

    [quill run FILE…] runs each notebook in a fresh runner and stores its
    outputs, figures and stamp. [quill check FILE…] runs each one and writes
    nothing; it exits 0 exactly when [quill run] would succeed and change no
    byte of the notebook or its figure directory, and a page can show each of
    its islands: their scripts' files and data files are in the notebook's
    directory or below it, and fit a frame. It runs no island. [quill html FILE]
    writes the notebook's static page beside it, one file, and refuses a book's
    index ({!Quill_html.is_index}); [quill html INDEX -o DIR] writes the site of
    the book [INDEX] lists. Neither runs a cell. [quill open FILE] serves the
    notebook's live page on 127.0.0.1 until interrupted: cells run from the
    page, outputs stream as they are written, and saving the file runs from its
    first changed cell, as does editing a cell's code in the page, which writes
    only its source. [quill open] is not supported on Windows.

    Errors and warnings name the notebook's lines, wherever they point. Values
    that hold a location, [__FILE__], [__LINE__], [__LOC__] and
    [Assert_failure]'s, name the cell, as [nb.md, cell 3], and its line within
    the cell, under [run] and in the page alike, so they do not depend on where
    the cell sits; text an output prints in a compiler message's form, as
    [__LOC__]'s, reads as the notebook's lines too.

    A notebook's first cell declares the libraries its cells use, with
    [#require "LIB"] directives before any other phrase. quill picks the runner
    of each notebook: the one [--runner EXE] names, which must link exactly the
    declared libraries; quill itself, which links no library, for a notebook
    that declares none; and otherwise the runner it builds for the declaration
    and keeps in its cache, which [--rebuild] builds anew. That runner links the
    declared libraries, and the [LIB.top] of each library [LIB] it links,
    declared or required by one that is, directly or not, when [LIB.top] is
    installed: a top belongs to its library and applies wherever the library is
    linked, so a notebook that declares only [talon] gets [nx.top] and [rig.top]
    beside [talon.top].

    [quill dune [--package PKG] [--metas DIR] FILE…] prints the dune stanzas
    that check a package's notebooks in its own build, and runs no cell: a
    runner for each distinct declaration of [FILE…], named [runner_N] in the
    order first declared and built as quill builds the runner of that
    declaration, on [quill.runner.boot] ({!Quill_runner.interfaces_c}); then a
    rule attached to [runtest], and to [PKG]'s when given, that checks each
    notebook in its declaration's runner, or in quill itself when it declares
    nothing, and depends on every source file of the notebooks' directory and
    below. Paths in the stanzas are those of [FILE…] from the directory above:
    the stanzas are for a [dynamic_include] in a subdirectory of the directory
    the paths start from. The [META] file of each package [P] is [DIR/META.P]
    when it exists, as dune writes them at the root of a workspace, and
    otherwise the installed one. quill's guide, [doc/index.md], gives the three
    stanzas of a package's [doc/dune]: a rule that writes the stanzas when the
    [quill] program and [quill.runner.boot] are installed or in the workspace,
    one that writes an empty file otherwise, since dune reads a
    [dynamic_include] in every build and fails on a file no rule writes, and the
    [dynamic_include].

    Exit codes: 0 when every cell behaved as declared and, for [check], nothing
    would change; 1 when a cell failed unexpectedly, a [.fails] cell succeeded,
    outputs differ, the notebook is stale or changed during the run, or the
    runner cannot be built or started, or does not link exactly the declared
    libraries, and for [html] when a notebook is stale or a file cannot be
    written; 2 for a malformed notebook, a misplaced [#require] included, a
    notebook that is not a page, such as one linking to a missing file, an
    island whose script's file is missing, or a malformed command line; 130 when
    interrupted, with nothing written. *)

val main : unit -> unit
(** [main ()] runs the command line and exits. *)

(**/**)

type live
(** The type for live pages being served. *)

type limits = {
  line : int;  (** The bytes of a request's line or of one of its fields. *)
  fields : int;  (** The header fields of a request. *)
  body : int;  (** The bytes of a request's body. *)
  head : float;  (** The seconds a request has to arrive, body included. *)
  send : float;
      (** The seconds a write to a client may wait; a drop takes up to twice
          this. *)
  send_buffer : int option;
      (** The bytes of a connection's send buffer, or [None] for the system's.
      *)
  connections : int;  (** The connections handled at once. *)
  idle : float;
      (** The seconds a stream of events waits for a change before it sends a
          comment. *)
}
(** The type for the limits of what a page's clients may hold. *)

val open_live :
  ?limits:limits -> runner:string -> string -> (live, string) result
(** [open_live ?limits ~runner file] serves the live page of [file], whose cells
    run in the runner [runner], as [quill open --runner] does, and returns.
    [limits] defaults to [quill open]'s. *)

val live_url : live -> string
(** [live_url l] is the address [quill open] prints. *)

val settle : live -> unit
(** [settle l] reads the notebook now, then waits until no run is asked for or
    in progress. *)

val close_live : live -> unit
(** [close_live l] stops serving and kills the page's runner. *)

val connections : live -> int
(** [connections l] is the number of connections [l] handles now. *)

val await_connections : live -> int -> unit
(** [await_connections l n] waits until [l] handles at most [n] connections. *)

val before_cell : (unit -> unit) ref
(** [before_cell] is called by a page's session before it decides whether to run
    the next cell. It is [ignore] by default. *)

val after_cell : (unit -> unit) ref
(** [after_cell] is called by a page's session once the runner answered a cell,
    before the session takes the answer. It is [ignore] by default. *)

val writing : (unit -> unit) ref
(** [writing] is called by a writer that holds a notebook's lock and found the
    bytes it read, before it writes. It is [ignore] by default. *)

val declaration : Quill_doc.t -> (string list, Quill_doc.error list) result
(** [declaration doc] is the sorted libraries [doc] declares, or each misplaced
    or malformed [#require]. *)

val export_page : string -> (string, string) result
(** [export_page file] writes the static page of the notebook [file], as
    [quill html file] does, and is its path, or the errors it reports. *)

val export_site : dir:string -> string -> (int, string) result
(** [export_site ~dir index] writes the site of the book [index] lists into
    [dir], as [quill html index -o dir] does, and is the number of pages, or the
    errors it reports. *)

val is_ppx : string -> bool option
(** [is_ppx name] is whether the library [name] is a preprocessor, as its [META]
    file says, or [None] when no [META] file describes it. *)

val tops : string list -> string list
(** [tops libraries] are the [LIB.top] libraries the runner built for the
    declaration [libraries] links besides those it names, in the order met. *)

val locks : Unix.file_descr -> string -> bool
(** [locks fd file] is [true] when [fd], open on [file], is still the file at
    that path: neither removed nor replaced since it was opened. A lock on [fd]
    then locks [file]. *)
