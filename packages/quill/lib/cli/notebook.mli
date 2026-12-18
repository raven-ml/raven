(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Notebook files on disk: reading them, running their cells, and writing what
    a run produced or an edit to a cell's source.

    A writer writes a notebook only if the file still holds the bytes it read:
    new figures first, named by their contents so that none is overwritten, then
    the notebook, to a temporary file in its directory, of the notebook's mode,
    renamed over it, then it deletes the figures nothing references. A writer
    holds an advisory lock from its read of the bytes to its last write, so a
    writer in another process is refused; writers in one process take turns
    themselves. The lock is on [.NAME.lock], a file beside the notebook [NAME],
    which the writer removes once done; one left by a writer that died locks
    nothing. Readers take no lock.

    The rule holds between writers that take the lock. An editor that takes no
    lock and saves between a writer's check of the bytes and its rename is
    overwritten. *)

type error =
  | Malformed of Quill_doc.error list  (** The notebook does not parse. *)
  | Failed of string
      (** A cell failed unexpectedly, a [.fails] cell succeeded, the child died,
          or a rule of the run broke; the report is ready to print. *)

val read : string -> (Quill_doc.t, error) result
(** [read file] reads and parses the notebook [file]. *)

val write_file : string -> string -> unit
(** [write_file path s] writes [s] to [path] through a temporary file in the
    same directory, then renamed over it, so a reader sees the old bytes or the
    new ones, and a write that fails or is interrupted leaves the old bytes. The
    file keeps the mode it had; a new one takes the process's default. It takes
    no lock.

    Raises [Unix.Unix_error] or [Sys_error] if the file system refuses. *)

val writing_to : string -> (unit -> ('a, error) result) -> ('a, error) result
(** [writing_to file f] is [f ()], with a failure of the file system, named by
    its path or else by [file], as [Error (Failed _)]. *)

(** {1:cells Cells} *)

val request : Quill_doc.t -> int -> Quill_doc.cell -> Quill_protocol.cell
(** [request doc i c] is the request that runs [c], the [i]th cell of [doc] from
    1, named by {!Quill_doc.cell_name}. *)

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
    SVG or PNG display a figure. A location in the region names a cell by
    {!Quill_doc.cell_name} and its own lines, as the runner reports it:
    [File "nb.md, cell 3", line 2]. The error of a cell whose runner died names
    [c]'s code so too. Text added outside the cell leaves them true, and a page
    shows them at the file's lines ({!Quill_doc.place}). The failure, which a
    run prints and does not store, names the file at that cell's line in [doc],
    then the cell and its line: [File "nb.md", line 12 (cell 3, line 2)]. The
    file is named without its directory, here and in the region's other reports.
*)

(** {1:runs Runs} *)

val spawn :
  check:(unit -> unit) ->
  runner:string ->
  libraries:string list ->
  Quill_doc.t ->
  (Child.t, string) result
(** [spawn ~check ~runner ~libraries doc] starts a fresh process of the runner
    [runner] in the directory of [doc], once it says it links exactly
    [libraries], the libraries [doc] declares. It calls [check ()] while it
    waits, as {!Child.spawn} does. [Error] is a report ready to print. *)

type run
(** The type for a finished run: the document it would write and the figures it
    drew. *)

val run :
  check:(unit -> unit) ->
  runner:string ->
  libraries:string list ->
  Quill_doc.t ->
  (run, error) result
(** [run ~check ~runner ~libraries doc] runs every cell of [doc] in order in a
    fresh process of the runner [runner], once it says it links exactly
    [libraries], the libraries [doc] declares. A cell that fails, unless it has
    [.fails], stops the run; so does a [.fails] cell that succeeds, and a cell
    with [#id] or a caption that draws no figure. [check ()] is called while the
    run waits for the runner; if it raises, the runner is killed and the
    exception passes on. *)

val result : run -> Quill_doc.t
(** [result r] is the document with the run's regions and stamp. *)

val write : run -> (unit, error) result
(** [write r] writes [r]'s notebook and figures under the rules above. [Error]
    if the notebook changed since it was read, another writer holds it, or the
    file system refuses a write. *)

val diff : run -> string option
(** [diff r] is [None] when writing [r] would change no byte of the notebook or
    of its figure directory, and otherwise a report of the differences: each
    cell whose region changes, stored lines against this run's, and the figure
    files that would be added or removed. *)

(** {1:edits Edits} *)

val digest : string -> string
(** [digest s] is the hex {!Digest.BLAKE128} of the bytes [s], as
    {!write_change} takes it. *)

(** The type for changes to a notebook's cells, each naming a cell by its index
    in {!Quill_doc.cells}, from 0. *)
type change =
  | Source of int * string
      (** The cell's source becomes this one ({!Quill_doc.with_source}). *)
  | Add_below of int * string
      (** A cell of this source follows the cell ({!Quill_doc.with_cell_below}).
      *)
  | Add_above of int * string
      (** A cell of this source precedes the cell, or, when the index is the
          number of cells, follows the notebook's last block
          ({!Quill_doc.with_cell_above}). *)
  | Delete of int
      (** The cell and its region go ({!Quill_doc.without_cell}). *)
  | Insert of { cell : int; at : int; text : string }
      (** The bytes [text], which read as one more cell, go [at] bytes after the
          end of the cell above [cell] ({!Quill_doc.cell_end}), or after the
          file's start when [cell] is [0] ({!Quill_doc.with_cell_bytes}). *)
  | Prose of int * string
      (** The prose block of this index, the one above the cell of that index or
          below the last, takes this text ({!Quill_doc.with_prose}). *)

val write_change :
  string ->
  digest:string ->
  change ->
  (Quill_doc.t * change option, error) result
(** [write_change file ~digest c] writes the change [c] to the notebook [file],
    under the rules above, the bytes read being those whose {!val-digest} is
    [digest], and is the notebook written and, for a delete, the change that
    undoes it. Only the bytes [c] names change: the other cells' outputs, the
    figures and the stamp stay, so the stored outputs are stale until a run
    writes them.

    A delete's undo is the [Insert] of the bytes it removed, at the cell's
    index, which gives back the bytes read. Placed from the end of the cell
    above, it still gives the cell back after a change to another cell.

    [Error (Failed _)] when the file does not hold those bytes, has no such cell
    or byte, another writer holds it, or the file system refuses the write;
    [Error (Malformed _)] when the notebook cannot take [c]. Reports name the
    file by its name, without its directory. *)

(**/**)

val writing : (unit -> unit) ref
(** [writing] is called by a writer that holds a notebook's lock and found the
    bytes it read, before it writes, for tests to hold it there. It is [ignore]
    by default. *)
