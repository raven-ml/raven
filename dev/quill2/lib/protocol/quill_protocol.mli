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
    {!Ready} reply. The parent then sends {!Run} requests, one at a time, each
    answered by a {!Ran} reply, and ends the session by closing the runner's
    input. Everything after the version line is marshalled values, which only a
    peer of the same version can read, so the parent reads the line before any
    value and stops when it is not its own. *)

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

type outcome = { outputs : output list; error : string option }
(** The type for what a cell did. [error] is the report of the failure that
    stopped the cell, as the toplevel prints it. *)

type request = Run of cell  (** Run a cell. *)

type reply =
  | Ready of (string list, string) result
      (** The runner is ready, with the findlib names of the libraries it links,
          or cannot run cells, with the reason. *)
  | Ran of outcome  (** What the requested cell did. *)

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
