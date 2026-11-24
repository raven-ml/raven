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
          error to the capture. *)
  length : unit -> int;  (** [length ()] is the number of bytes captured. *)
  mark : Quill_protocol.mark -> unit;
      (** [mark m] sends [m] to quill, before the cell writes any byte after it.
      *)
  input : Quill_protocol.input -> unit;  (** [input i] sends [i] to quill. *)
  stop : unit -> unit;  (** [stop ()] restores standard output and error. *)
}
(** The type for capturing a cell's output. *)

(** {1:eval Evaluation} *)

val init : interfaces:string -> libraries:string list -> unit
(** [init ~interfaces ~libraries] sets up the toplevel: [interfaces] is the
    value of the module the runner's build generates for it, and [libraries] the
    findlib names of the libraries the runner links. It makes SIGINT stop the
    running cell. Call [init] once, before {!install}. *)

val install : printers:string list -> (unit, string) result
(** [install ~printers] installs [printers] as toplevel printers, as
    [#install_printer] does, each named by its path, and reads the observers and
    waits that libraries installed as they initialized ({!Hooks.start}). [Error]
    names each printer that does not install and each directive that failed,
    with the reason. Call it once every library linked into the runner has
    initialized, before {!cell}: it reads their values. *)

val unstop : unit -> unit
(** [unstop ()] forgets the Stop of the cell that ended. Call it once that
    cell's [Ran] is sent: a later SIGINT is for the cell the parent asks for
    next. *)

val cell :
  capture ->
  values:(string * string) list ->
  Quill_protocol.cell ->
  Quill_protocol.ended * Ident.t list
(** [cell capture ~values c] runs the phrases of [c], then each wait, and is how
    it ended and the names it read ({!Reads}). Each display tag it opens or
    closes on the standard formatters is a {!Quill_protocol.mark} given to
    [capture.mark]. [values] are the values of inputs, by label
    ({!Quill2.Session.set}); the first read of each input, in the cell's phrases
    or its waits, goes to [capture.input] before the read returns. A wait that
    raises is called again until it returns, or until Stop has reached the cell,
    and each exception it raised fails the cell: its report follows that of the
    phrase that failed, if one did, and those of the earlier waits. Locations
    name the cell, as {!Quill_protocol.cell.name} gives it, and count its lines
    from 1, so that what a cell shows does not change when text above it moves;
    a [.fails] cell's name the toplevel's input ([Line 1] is the cell's first
    line).

    A SIGINT while the cell runs stops it: [Sys.Break] is raised while a
    phrase's code runs, and elsewhere the cell stops before its next phrase. A
    SIGINT that lands while a phrase is typed raises [Sys.Break] as that
    phrase's code starts ({!Stop}). A SIGINT that lands before the cell starts,
    after the last {!unstop}, stops it before its first phrase.

    [#require "LIB"] does nothing when the runner links [LIB] and fails the cell
    otherwise. [#load], [#load_rec], [#use], [#mod_use], [#use_output],
    [#directory] and [#remove_directory] fail the cell: a cell sees exactly what
    the runner links. An unbound module's report lists the modules the runner
    offers. *)

(**/**)

val before_phrase : (unit -> unit) ref
(** [!before_phrase ()] runs before each phrase of a cell is typed, once the
    runner checked for a Stop. *)

(**/**)
