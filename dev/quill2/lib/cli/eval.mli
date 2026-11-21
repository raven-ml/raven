(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Evaluating cells in this process's toplevel.

    The toplevel types every phrase against interfaces embedded in the
    runner, never against files, and evaluates it against the libraries
    linked into the runner. Evaluation uses no [Unix]: the caller captures
    what cells print and hands the capture in, so a browser worker can take
    the place of a process.

    A cell is toplevel input: a sequence of phrases with the manual's
    meaning. Each phrase is typed under a snapshot of type variables, undone
    when the phrase fails. A phrase that does not parse, does not type or
    raises fails its cell, and the cell's later phrases do not run; the
    bindings earlier phrases made stay. *)

(** {1:outputs Outputs} *)

type output =
  | Text of string  (** Bytes the cell wrote, in the order they reached the capture. *)
  | Display of { mime : string; data : string; text : string }
      (** A display: its MIME type, its bytes, and the text printed inside
          its tag. *)

type outcome = { outputs : output list; error : string option }
(** The type for what a cell did. [error] is the report of the failure that
    stopped the cell, as the toplevel prints it. *)

(** {1:capture Capture} *)

type capture = {
  start : unit -> unit;
      (** [start ()] sends what the process writes on its standard output and
          error to a fresh capture. *)
  length : unit -> int;  (** [length ()] is the number of bytes captured. *)
  stop : unit -> string;
      (** [stop ()] restores standard output and error and is the bytes
          captured since [start]. *)
}
(** The type for capturing a cell's output. *)

(** {1:eval Evaluation} *)

val init : interfaces:string -> printers:string list -> (unit, string) result
(** [init ~interfaces ~printers] sets up the toplevel: [interfaces] is the
    module text the [interfaces] tool generates for the runner, and
    [printers] are the values installed as toplevel printers, as
    [#install_printer] does. [Error] names a printer that does not install,
    with the toplevel's report. Call [init] once, before {!cell}. *)

val cell : capture -> Quill_doc.cell -> outcome
(** [cell capture c] runs the phrases of [c]. Locations in its error name the
    notebook's file and lines when [c] does not have [.fails], and are
    relative to the cell ([Line 1] is its first line) when it does, so that a
    stored error does not change when text above the cell moves.

    [#load], [#load_rec], [#use], [#mod_use], [#use_output], [#directory] and
    [#remove_directory] fail the cell: a cell sees exactly what the runner
    links. An unbound module's report lists the modules the runner offers. *)
