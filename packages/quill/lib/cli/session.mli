(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A live notebook: the file as last read, one runner kept across runs, and
    what each cell shows.

    The runner keeps a checkpoint after each cell it ran. A run to cell [k] goes
    back to the latest checkpoint above [k], and above every cell that changed
    or that read an input set since, whose values the cells below read are as it
    left them ({!Child.restore}), then runs every cell from there to [k]. A run
    stops at a cell that fails as a run of the file would stop, at a stopped
    cell, and before the next cell once another run is asked for or the notebook
    changed at or above it. The last cell of the last run is the session's
    {e target}. A change to the file at or above the target runs from its first
    changed cell to the target, when the session's runner is alive and has run a
    cell; a session that has run nothing runs nothing. A change the page wrote
    ({!write}) runs nothing unless it asks.

    The session keeps a value for each input a reader set ({!set}), which every
    cell it runs reads, whatever runner runs it; a run of the file reads none.

    A cell the runner ran, with what is now its request ({!Notebook.request}),
    and with no change above it, shows its outputs from that run and the inputs
    it read. Below a change, a cell the runner ran shows them too, marked
    [Running] while it runs and [Stale] after, at the cell it is now. That is
    the cell a longest common subsequence of the cells it ran in and of the
    cells now pairs it with, by source and [.fails]; or, in a run of changed
    cells between two such pairs that holds as many cells on both sides, the
    cell in its place. Below the cells a run reached, a cell an earlier run
    reached shows that run's outputs, placed the same way, [Stale] until it runs
    again. Every other cell shows its region in the file. The marks say which
    outputs a fresh run of the file would not store, and why:
    {!Quill_html.Running} for the cell running, [Queued] for a cell the run in
    progress has yet to reach, [Stopped] for a stopped cell, which shows what it
    printed and no error, [Off_file] for a cell at or below a cell that, in the
    runs that built its checkpoint, read an input away from its default, and
    below one that was stopped, [Blocked] for a cell below one that failed, and
    [Stale] for a cell at or below one that changed, ran again or read an input
    set to another value since it ran, as a run that a Stop cancelled leaves it,
    with the reason "edited since it ran" for a cell whose source changed, and
    for a region of a file whose stamp does not hold. A file whose stamp holds
    shows its regions unmarked. Until a run, such regions are [Stale] without a
    reason, and the status says once that the outputs are older than the file.
*)

type t
(** The type for live notebooks. A thread of their own runs their cells. *)

val create :
  runner:(check:(unit -> unit) -> string list -> (string, string) result) ->
  Quill_doc.t ->
  t
(** [create ~runner doc] is a session of [doc] that has run nothing.
    [runner ~check l] is the runner of a notebook that declares the libraries
    [l], or a report ready to print. [check ()] raises if the session cancelled
    the run while the runner builds. *)

val edit : t -> Quill_doc.t -> unit
(** [edit t doc] makes [doc], a change from outside the page, the notebook, and
    runs from its first changed cell when the runner is alive and has run a
    cell. *)

val write : ?run:int -> t -> Quill_doc.t -> unit
(** [write ~run t doc] makes [doc], a change the page wrote, the notebook. It
    runs nothing, unless [run] asks for a run to cell [run], counting from 1, as
    {!val-run} does, in the same step. *)

val unreadable : t -> string -> unit
(** [unreadable t report] says that the file changed into something that does
    not read, for the reason [report]; the notebook stays as it was. *)

val run : t -> int -> unit
(** [run t k] asks for a run to cell [k], counting from 1, which runs [k] and
    the cells above it that the runner has not run, changed, or that read an
    input set since. A [k] past the last cell runs to the end. *)

val set : t -> string -> string -> unit
(** [set t label v] makes [v] the value of the input [label], as text
    ({!Quill_protocol.input}), and asks for a run from the first cell that read
    [label] to the target, if one did and [v] is not its value already. A value
    the input does not take reads as its default. *)

val all : t -> unit
(** [all t] asks for a run to the end, which runs every cell [run] would, and
    every cell from the first that was stopped, so that the run completes. *)

val fresh : t -> unit
(** [fresh t] asks for a run of every cell in a new runner, to the end. *)

val stop : t -> unit
(** [stop t] cancels the runs asked for, cancels a runner starting up, and stops
    the running cell: the first [stop] interrupts it, and a second, before it
    stopped, kills the runner, whose replacement runs from the first cell. *)

type cell = {
  region : Quill_doc.region;  (** What the cell shows. *)
  error_at : (int * int) option;
      (** The bytes of the cell's source, from [fst] to before [snd], that the
          error [region] shows names, when it is the failure of a run of that
          source in this session. *)
  mark : Quill_html.mark option;
  inputs : Quill_protocol.input list;  (** The inputs it read. *)
  took : float option;
      (** How long the run it shows took, in seconds, once it ended. *)
}
(** The type for what a cell shows. *)

type view = {
  doc : Quill_doc.t;  (** The notebook. *)
  cells : cell list;  (** What each cell of [doc] shows. *)
  values : (string * string) list;
      (** The values set for inputs, by label, as text. *)
  figures : (string * string) list;
      (** The figures of the outputs from runs: paths relative to the notebook's
          directory, and bytes. *)
  busy : bool;  (** A run is asked for or in progress. *)
  status : string;  (** What the session does, or did last, as a sentence. *)
}
(** The type for what a session shows. *)

val view : t -> view
(** [view t] is what [t] shows now. *)

val await : ?until:float -> t -> int -> int option
(** [await ~until t g] waits until [t] changed since generation [g], or until
    the time [until], as {!Unix.gettimeofday} counts it, has passed, and is
    [t]'s generation then, or [None] once [t] is closed. Generation [0] is
    before any change. [until] is never by default. *)

val settle : t -> unit
(** [settle t] waits until no run is asked for or in progress. *)

val close : t -> unit
(** [close t] stops [t]'s thread and kills its runner. *)

(**/**)

val before_cell : (unit -> unit) ref
(** [before_cell] is called by a session's thread before it decides whether to
    run the next cell, for tests to hold it there. It is [ignore] by default. *)

val after_cell : (unit -> unit) ref
(** [after_cell] is called by a session's thread once the runner answered a
    cell, before the session takes the answer. It is [ignore] by default. *)
