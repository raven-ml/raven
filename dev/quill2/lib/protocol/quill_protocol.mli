(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The wire between quill and a runner.

    A {e runner} is the executable that runs a notebook's cells: a toplevel and
    the libraries linked into it. quill, the {e parent}, starts it with the
    arguments {!child_argument} and the notebook's directory, then the two talk
    over the runner's standard input and output.

    The runner speaks first: one line holding this protocol's {!version}, then a
    {!Ready} reply. The parent then sends requests, one at a time, each answered
    by one reply, and ends the session by closing the runner's input. Everything
    after the version line is marshalled values, which only a peer of the same
    version can read, so the parent reads the line before any value and stops
    when it is not its own.

    {b Checkpoints.} The runner keeps a checkpoint after every cell it ran: the
    toplevel's bindings and the global state results depend on. Checkpoint [k]
    is the one after cell [k], and checkpoint [0] the one before any cell. Each
    {!Run} runs the next cell below the latest checkpoint. A {!Restore} goes
    back to an earlier checkpoint, and discards those below it, so that the
    parent runs every cell from there on with what a fresh runner would hold.

    {b Stop.} SIGINT stops the running cell: its outcome is {!outcome.stopped},
    and its checkpoint holds what its phrases computed. A runner raises
    [Sys.Break] only while a phrase's code runs; a SIGINT in any other part of a
    cell stops it before its next phrase, and one between cells does nothing. *)

(** {1:launch Launch} *)

val child_argument : string
(** [child_argument] is the first argument of a runner's command line. The
    second is the directory the runner works in. *)

val version : int
(** [version] is this protocol's version. It changes whenever a type of this
    module does. *)

(** {1:messages Messages} *)

type cell = {
  file : string;  (** The notebook's path, as locations name it. *)
  line : int;  (** The line of [file] where [source] starts, from 1. *)
  source : string;  (** The cell's text. *)
  fails : bool;  (** The cell must fail. *)
}
(** The type for a cell to run. *)

type output =
  | Text of string
      (** Bytes the cell wrote, in the order they reached the capture. *)
  | Display of { mime : string; data : string; text : string }
      (** A display: its MIME type, its bytes, and the text printed inside its
          tag. *)

type outcome = {
  outputs : output list;
  error : string option;
      (** The report of the failure that ended the cell, as the toplevel prints
          it. *)
  stopped : bool;  (** A Stop reached the runner while the cell ran. *)
}
(** The type for what a cell did. *)

type request =
  | Run of cell
      (** Run a cell below the latest checkpoint, then keep a checkpoint after
          it. *)
  | Restore of { cell : int; cells : string list }
      (** Cell [cell] is the first that changed, was inserted or was deleted,
          and the notebook's cells are now [cells], by their source. Go back to
          the latest checkpoint above cell [cell] whose values, as far as the
          cells below it read them, are as that checkpoint left them. *)
  | Forget of int
      (** [Forget k] drops the checkpoints above cell [k] but the one it starts
          from, checkpoint [k - 1], with the values only they hold. A {!Restore}
          that needs one of them is answered {!Replace}. *)

(** The type for why a restore went back further than the latest checkpoint
    above the change. Each names the value that moved it and the cell that made
    it: the restore goes back to the checkpoint before that cell. *)
type moved =
  | Changed of { name : string; bound : int; by : int option }
      (** The value of [name], which cell [bound] made, changed in place since
          the checkpoint; [by] is the cell whose last run changed it, when a
          checkpoint shows which. *)
  | Unobservable of { name : string; bound : int }
      (** The value of [name], which cell [bound] made, reaches state the runner
          cannot read, so it may have changed. *)
  | Retyped of { name : string; bound : int }
      (** A later cell fixed the weak type of [name], which cell [bound] made.
      *)

type reply =
  | Ready of (string list, string) result
      (** The runner is ready, with the findlib names of the libraries it links,
          or cannot run cells, with the reason. *)
  | Ran of outcome  (** What the requested cell did. *)
  | Restored of { kept : int; moved : moved option }
      (** The runner went back to checkpoint [kept]: the parent runs the cells
          from [kept + 1] on. [moved] says why [kept] is earlier than the latest
          checkpoint above the change. *)
  | Replace of string
      (** The runner cannot restore, for the reason given, and changed nothing:
          the parent replaces it with a fresh runner. *)
  | Forgot  (** The checkpoints are dropped. *)

(** {1:io Reading and writing}

    Each writer flushes its channel. Each reader raises [End_of_file] when the
    channel ends before a whole message. *)

val write_version : out_channel -> unit
(** [write_version oc] writes the version line. *)

val read_version : in_channel -> (unit, string) result
(** [read_version ic] reads a line and checks that it is the version line.
    [Error] says what the line is instead, another version or not a runner's
    line at all, as a phrase that follows "the runner EXE". *)

val write_request : out_channel -> request -> unit
(** [write_request oc r] writes [r]. *)

val read_request : in_channel -> request
(** [read_request ic] reads a request. *)

val write_reply : out_channel -> reply -> unit
(** [write_reply oc r] writes [r]. *)

val read_reply : in_channel -> reply
(** [read_reply ic] reads a reply. *)
