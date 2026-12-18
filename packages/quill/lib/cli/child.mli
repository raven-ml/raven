(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Running cells in a runner.

    A runner is started in the notebook's directory with OCaml's default
    [Random] state and [OCAMLRUNPARAM] cleared, and keeps a checkpoint after
    each cell it ran ({!Quill_protocol}). The runner's standard error is
    quill's.

    One thread drives a runner; {!interrupt} and {!abort} may come from another.
*)

type t
(** The type for a running runner. *)

val creating : (unit -> 'a) -> 'a
(** [creating f] is [f ()], run while no other [creating] runs. A thread accepts
    a connection, or starts a process, in [creating]: where the system has no
    [accept4], [Unix.accept] sets the accepted socket's close-on-exec flag only
    after accepting it, and a process started meanwhile would inherit the
    socket. *)

val spawn : check:(unit -> unit) -> dir:string -> string -> (t, string) result
(** [spawn ~check ~dir exe] starts the runner [exe] in directory [dir] and waits
    until it is ready, calling [check ()] while it waits; [check] stops the wait
    by raising. [Error] says why the runner is not ready: it speaks another
    protocol or none, it could not start, it died, or it cannot run cells, such
    as when a printer does not install. If waiting for readiness fails or
    [check] raises, [spawn] kills and reaps the runner. *)

val libraries : t -> string list
(** [libraries t] is the findlib names of the libraries [t] offers. *)

type shown = {
  outputs : Quill_protocol.output list;
  inputs : Quill_protocol.input list;  (** The inputs read, in order. *)
}
(** The type for what a cell showed. *)

val run :
  ?check:(unit -> unit) ->
  ?progress:(shown -> unit) ->
  unstop:bool ->
  values:(string * string) list ->
  t ->
  Quill_protocol.cell ->
  shown * (Quill_protocol.ended, string) result
(** [run ?check ?progress ~unstop ~values t c] runs [c] in [t], below its latest
    checkpoint, with the values of inputs [values], by label, first forgetting a
    Stop that reached [t] before when [unstop], and is what [c] showed and how
    it ended. [Error] says how the runner died, from a call to [exit] in the
    cell to a crash in C code or {!abort}; what [c] showed is then what it
    showed until it died.

    [check ()] is called while [c] runs, and stops the wait by raising; the
    caller must then kill [t].

    [progress] is given what [c] showed so far each time it changed, a tenth of
    a second apart at most often, while [c] runs: text as it reaches the
    capture, displays as their tags open and close, inputs as they are read. *)

val restore :
  t -> cell:int -> cells:string list -> (Quill_protocol.reply, string) result
(** [restore t ~cell ~cells] asks [t] to go back for a change at cell [cell],
    the notebook's cells being now [cells] ({!Quill_protocol.Restore}). The
    reply is [Restored] or [Replace]. [Error] says how the runner died. *)

val interrupt : t -> unit
(** [interrupt t] sends [t] SIGINT, which stops its running cell. *)

val abort : t -> unit
(** [abort t] kills [t] at once. A {!run} in progress returns [Error]. *)

val close : ?check:(unit -> unit) -> t -> unit
(** [close ?check t] ends [t] once quill is done with it and frees what it
    holds. It closes [t]'s requests, which makes a runner waiting for one exit 0
    and run its [at_exit] functions, and kills [t] if it has not exited 2
    seconds later, as when a cell runs on. [check ()] is called meanwhile; if it
    raises, [close] kills [t] at once and the exception passes on. *)

val kill : t -> unit
(** [kill t] kills [t] at once and frees what it holds. *)
