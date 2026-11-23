(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Notebook files on disk: reading them, running their cells, and writing what
    a run produced.

    A writer writes a notebook only if the file still holds the bytes it read:
    new figures first, named by their contents so that none is overwritten, then
    the notebook, to a temporary file in its directory renamed over it, then it
    deletes the figures nothing references. A writer holds an advisory lock on
    the notebook while it writes, so a second writer is refused. Readers take no
    lock. *)

type error =
  | Malformed of Quill_doc.error list  (** The notebook does not parse. *)
  | Failed of string
      (** A cell failed unexpectedly, a [.fails] cell succeeded, the child died,
          or a rule of the run broke; the report is ready to print. *)

val read : string -> (Quill_doc.t, error) result
(** [read file] reads and parses the notebook [file]. *)

(** {1:cells Cells} *)

val request : int -> Quill_doc.cell -> Quill_protocol.cell
(** [request i c] is the request that runs [c], the [i]th cell from 1. *)

type judged = {
  region : Quill_doc.region;
      (** What the cell showed, as a run stores it; its error is the cell's
          error, or else [failure]. *)
  figures : (string * string) list;
      (** The figures the cell drew: paths relative to the notebook's directory,
          and bytes. *)
  failure : string option;
      (** Why a run stops at this cell, as a report ready to print: it failed
          unexpectedly, a [.fails] cell succeeded, the runner died, it displays
          what pages cannot show, or it has an [#id] or a caption and draws no
          figure. *)
}
(** The type for what a cell did, as a run judges it. *)

val judge :
  Quill_doc.t ->
  Quill_doc.cell ->
  Quill_protocol.output list ->
  (Quill_protocol.ended, string) result ->
  judged
(** [judge doc c outputs ended] judges what [c] of [doc] showed and how it
    ended, as {!Child.run} gives them. A [text/plain] display is text, and an
    SVG or PNG display a figure. Each location in its text and error that names
    a cell of [doc], as [File "nb.md, cell 3", line 2] does, names the file at
    that cell's line, whichever cell it points into. *)

(** {1:runs Runs} *)

val spawn :
  runner:string ->
  libraries:string list ->
  Quill_doc.t ->
  (Child.t, string) result
(** [spawn ~runner ~libraries doc] starts a fresh process of the runner [runner]
    in the directory of [doc], once it says it links exactly [libraries], the
    libraries [doc] declares. [Error] is a report ready to print. *)

type run
(** The type for a finished run: the document it would write and the figures it
    drew. *)

val run :
  runner:string -> libraries:string list -> Quill_doc.t -> (run, error) result
(** [run ~runner ~libraries doc] runs every cell of [doc] in order in a fresh
    process of the runner [runner], once it says it links exactly [libraries],
    the libraries [doc] declares. A cell that fails, unless it has [.fails],
    stops the run; so does a [.fails] cell that succeeds, and a cell with [#id]
    or a caption that draws no figure. *)

val result : run -> Quill_doc.t
(** [result r] is the document with the run's regions and stamp. *)

val write : run -> (unit, error) result
(** [write r] writes [r]'s notebook and figures under the rules above. [Error]
    if the notebook changed since it was read, or another writer holds it. *)

val diff : run -> string option
(** [diff r] is [None] when writing [r] would change no byte of the notebook or
    of its figure directory, and otherwise a report of the differences: each
    cell whose region changes, stored lines against this run's, and the figure
    files that would be added or removed. *)
