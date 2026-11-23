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

val spawn : exe:string -> dir:string -> (t, string) result
(** [spawn ~exe ~dir] starts the runner [exe] in directory [dir] and waits until
    it is ready. [Error] says why it is not: it speaks another protocol or none,
    it died, or it cannot run cells, such as when a printer does not install. *)

val libraries : t -> string list
(** [libraries t] is the findlib names of the libraries [t] offers. *)

val run :
  ?progress:(Quill_protocol.output list -> unit) ->
  unstop:bool ->
  t ->
  Quill_protocol.cell ->
  Quill_protocol.output list * (Quill_protocol.ended, string) result
(** [run ~progress ~unstop t c] runs [c] in [t], below its latest checkpoint,
    first forgetting a Stop that reached [t] before when [unstop], and is what
    [c] showed and how it ended. [Error] says how the runner died, from a call
    to [exit] in the cell to a crash in C code or {!abort}; the outputs are then
    what [c] showed until it died.

    [progress] is given what [c] showed so far each time it changed, a tenth of
    a second apart at most often, while [c] runs: text as it reaches the
    capture, displays as their tags open and close. *)

val restore :
  t -> cell:int -> cells:string list -> (Quill_protocol.reply, string) result
(** [restore t ~cell ~cells] asks [t] to go back for a change at cell [cell],
    the notebook's cells being now [cells] ({!Quill_protocol.Restore}). The
    reply is [Restored] or [Replace]. [Error] says how the runner died. *)

val interrupt : t -> unit
(** [interrupt t] sends [t] SIGINT, which stops its running cell. *)

val abort : t -> unit
(** [abort t] kills [t] at once. A {!run} in progress returns [Error]. *)

val kill : t -> unit
(** [kill t] ends [t] and frees what it holds. *)
