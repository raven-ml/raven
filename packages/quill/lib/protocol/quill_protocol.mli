(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The wire between quill and a runner.

    A {e runner} is the executable that runs a notebook's cells: a toplevel and
    the libraries linked into it. quill, the {e parent}, creates an empty
    {e capture} file, starts the runner with the arguments {!child_argument},
    the notebook's directory and the capture's path, then the two talk over the
    runner's standard input and output.

    The runner speaks first: one line holding this protocol's {!version}, then a
    {!Ready} reply, once it has opened the capture. The parent then sends
    requests, one at a time, and ends the session by closing the runner's input.
    Each request is answered by one reply; a {!Run} is answered by a {!Mark} for
    each display tag the cell opened or closed and an {!Input} for each input it
    read, in the order the cell made them, then {!Ran}. Everything after the
    version line is marshalled values, which only a peer of the same version can
    read, so the parent reads the line before any value and stops when it is not
    its own.

    {b Capture.} While a cell runs, the runner appends what it writes on its
    standard output and error to the capture, so that the text keeps the order
    in which it reached the descriptors. The parent empties the capture before
    each {!Run}, reads it as it grows, and cuts it at the cell's marks with
    {!outputs}, while the cell runs and once it ended. A runner sends a mark
    before it writes any byte after it, so every mark at an offset the capture
    has reached was sent before the parent read that far.

    {b Checkpoints.} The runner keeps a checkpoint after every cell it ran: the
    toplevel's bindings and the global state results depend on. Checkpoint [k]
    is the one after cell [k], and checkpoint [0] the one before any cell. Each
    {!Run} runs the next cell below the latest checkpoint. A {!Restore} goes
    back to an earlier checkpoint, and discards those below it, so that the
    parent runs every cell from there on with what a fresh runner would hold.

    {b Stop.} SIGINT stops the running cell: its {!ended.stopped} holds, and its
    checkpoint holds what its phrases computed. A runner raises [Sys.Break] only
    while a phrase's code runs. A SIGINT in any other part of a cell stops it
    before its next phrase; one that lands while a phrase is typed raises
    [Sys.Break] once that phrase's code runs. One between cells, after the
    previous {!Ran} was sent, stops the next cell before its first phrase. *)

(** {1:launch Launch} *)

val child_argument : string
(** [child_argument] is the first argument of a runner's command line. The
    second is the directory the runner works in, and the third the path of the
    capture. *)

val version : int
(** [version] is this protocol's version. It changes whenever a type of this
    module does. *)

(** {1:messages Messages} *)

type cell = {
  name : string;
      (** The cell's name, as its locations and [__FILE__] give it: the
          notebook's path and the cell's position, as [nb.md, cell 3]. *)
  source : string;
      (** The cell's text. Locations count its lines from 1, so that a cell's
          outputs do not change when text above it moves; quill places them in
          the file. *)
  fails : bool;  (** The cell must fail. *)
}
(** The type for a cell to run. *)

(** The type for where display tags opened and closed in a cell's capture. *)
type mark =
  | Opened of { at : int; mime : string; id : string; data : string }
      (** A display tag opened when the capture held [at] bytes: the display's
          MIME type, its id, which is empty for a display that replaces nothing,
          and its bytes. *)
  | Closed of int  (** A display tag closed when the capture held that many. *)

type output =
  | Text of string
      (** Bytes the cell wrote, in the order they reached the capture. *)
  | Display of { mime : string; id : string; data : string; text : string }
      (** A display: its MIME type, its id, its bytes, and the text printed
          inside its tag. *)

val outputs : string -> mark list -> output list
(** [outputs capture marks] is what a cell showed, from the bytes [capture] it
    wrote and its [marks], in the order the runner sent them. The text between a
    tag's opening and its closing is that display's [text], and a display inside
    another is part of the outer one's text; a tag still open runs to the end.
    The text before a display drops the spaces and tabs that end it, and a
    display followed by a line feed, [\n] or [\r\n], takes it: the answer
    [val x : t = ] and the newline after its displayed value leave [val x : t =]
    and the display.

    A display whose id is not empty and is the id of an earlier display replaces
    that one, where it stood, and leaves its own place empty: a figure a loop
    draws again with one id shows once, in its last state. Marks past the end of
    [capture] are ignored, so a capture read while the cell runs is cut as far
    as it reached. *)

(** {2:streaming Cutting a capture as it grows} *)

type cut
(** The type for a capture cut as it grows. A cut keeps the data of a display
    only until a later display of its id closes, and cuts again only what more
    bytes could change: a figure a loop draws again costs the memory of one. *)

val cut : unit -> cut
(** [cut ()] is an empty capture. *)

val mark : cut -> mark -> unit
(** [mark c m] adds the next mark the runner sent. *)

val feed : cut -> string -> unit
(** [feed c s] adds the next bytes of the capture. Every mark at an offset [c]
    reaches with [s] must have been given first, as the parent reads them. *)

val shown : cut -> output list
(** [shown c] is {!outputs} of the bytes and marks given to [c]. *)

(** {2:inputs Inputs} *)

type input = Quill.Session.read
(** The type for an input a cell read, as the cell's library records it. *)

(** {2:requests Requests and replies} *)

type ended = {
  error : string option;
      (** The report of the failure that ended the cell, as the toplevel prints
          it. *)
  at : (int * int) option;
      (** The bytes of the cell's source, from [fst] to before [snd], that the
          failure's first location names, when it names the cell: what the type
          checker or the parser points at, the phrase that raised, or the
          directive refused. *)
  stopped : bool;  (** A Stop reached the runner while the cell ran. *)
}
(** The type for how a cell ended. *)

type request =
  | Run of { cell : cell; unstop : bool; values : (string * string) list }
      (** Run a cell below the latest checkpoint, then keep a checkpoint after
          it. With [unstop], a Stop that reached the runner before the request
          is forgotten: the parent sends it after a Stop that arrived once the
          previous cell had ended. [values] are the values of inputs that
          readers set, by label, as text; the cell reads every other input as
          its default. A run of the file sends none. *)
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
  | Mark of mark
      (** A display tag of the running cell opened or closed. Sent before the
          cell writes any byte after the tag's place. *)
  | Input of input
      (** The running cell read an input for the first time. Sent before the
          read returns. *)
  | Ran of ended  (** The requested cell ended. *)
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
(** [read_version ic] is [check_version (input_line ic)]. *)

val check_version : string -> (unit, string) result
(** [check_version line] checks that [line], without its newline, is the version
    line. [Error] says what the line is instead, another version or not a
    runner's line at all, as a phrase that follows "the runner EXE". *)

val write_request : out_channel -> request -> unit
(** [write_request oc r] writes [r]. *)

val read_request : in_channel -> request
(** [read_request ic] reads a request. *)

val write_reply : out_channel -> reply -> unit
(** [write_reply oc r] writes [r]. *)

val read_reply : in_channel -> reply
(** [read_reply ic] reads a reply. *)
