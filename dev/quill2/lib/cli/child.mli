(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Running cells in a runner.

    A run executes its cells in one fresh runner, started in the notebook's
    directory with OCaml's default [Random] state and [OCAMLRUNPARAM] cleared.
    The runner's standard error is quill's. *)

type t
(** The type for a running runner. *)

val spawn : exe:string -> dir:string -> (t, string) result
(** [spawn ~exe ~dir] starts the runner [exe] in directory [dir] and waits until
    it is ready. [Error] says why it is not: it speaks another protocol or none,
    it died, or it cannot run cells, such as when a printer does not install. *)

val libraries : t -> string list
(** [libraries t] is the findlib names of the libraries [t] offers. *)

val run : t -> Quill_protocol.cell -> (Quill_protocol.outcome, string) result
(** [run t c] runs [c] in [t]. [Error] says how the runner died, from a call to
    [exit] in the cell to a crash in C code. *)

val kill : t -> unit
(** [kill t] ends [t]. *)
