(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Evaluating cells in this process's toplevel.

    The toplevel types every phrase against interfaces embedded in the runner,
    never against files, and evaluates it against the libraries linked into the
    runner. Evaluation uses no [Unix]: the caller captures what cells print and
    hands the capture in, so a browser worker can take the place of a process.

    A cell is toplevel input: a sequence of phrases with the manual's meaning. A
    phrase that does not parse, does not type or raises fails its cell, and the
    cell's later phrases do not run; the bindings earlier phrases made stay. A
    phrase that does not type leaves the types of earlier bindings as they were;
    one that ran keeps the types it fixed, whether it raised or not. *)

(** {1:capture Capture} *)

type capture = {
  start : unit -> unit;
      (** [start ()] sends what the process writes on its standard output and
          error to a fresh capture. *)
  length : unit -> int;  (** [length ()] is the number of bytes captured. *)
  stop : unit -> string;
      (** [stop ()] restores standard output and error and is the bytes captured
          since [start]. *)
}
(** The type for capturing a cell's output. *)

(** {1:eval Evaluation} *)

val init :
  interfaces:string ->
  libraries:string list ->
  printers:string list ->
  observers:string list ->
  waits:string list ->
  (unit, string) result
(** [init ~interfaces ~libraries ~printers ~observers ~waits] sets up the
    toplevel: [interfaces] is the value of the module the runner's build
    generates for it, [libraries] the findlib names of the libraries the runner
    links, [printers] the values installed as toplevel printers, as
    [#install_printer] does, [observers] the values of type [t -> int] that
    {!Walk.observe} calls on values of an abstract type [t], and [waits] the
    values of type [unit -> unit] that every cell ends with. It makes SIGINT
    stop the running cell. [Error] names a value that does not install, with the
    reason. Call [init] once, before {!cell}. *)

val cell :
  capture -> Quill_protocol.cell -> Quill_protocol.outcome * Ident.t list
(** [cell capture c] runs the phrases of [c], then each wait, and is what it did
    and the names it read ({!Reads}). A wait that raises fails the cell unless a
    phrase failed first. Locations in its error name the notebook's file and
    lines when [c] does not have [fails], and are relative to the cell ([Line 1]
    is its first line) when it does, so that a stored error does not change when
    text above the cell moves.

    A SIGINT while the cell runs stops it: [Sys.Break] is raised while a
    phrase's code runs, and elsewhere the cell stops before its next phrase.

    [#require "LIB"] does nothing when the runner links [LIB] and fails the cell
    otherwise. [#load], [#load_rec], [#use], [#mod_use], [#use_output],
    [#directory] and [#remove_directory] fail the cell: a cell sees exactly what
    the runner links. An unbound module's report lists the modules the runner
    offers. *)
