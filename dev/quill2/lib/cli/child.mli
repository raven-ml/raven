(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Running cells in a child process.

    A run executes its cells in one fresh child: the runner's own executable,
    started in the notebook's directory with an empty standard input,
    OCaml's default [Random] state and [OCAMLRUNPARAM] cleared. The child
    reads cells from the parent and answers each with its
    {!Eval.outcome}. Killing the child frees everything the cells made. *)

type t
(** The type for a running child. *)

val spawn : dir:string -> (t, string) result
(** [spawn ~dir] starts a child in directory [dir] and waits until its
    toplevel is ready. [Error] is the child's report when it does not start,
    such as a printer that does not install. *)

val run : t -> Quill_doc.cell -> (Eval.outcome, string) result
(** [run t c] runs [c] in [t]. [Error] says how the child died, from a call
    to [exit] in the cell to a crash in C code. *)

val kill : t -> unit
(** [kill t] ends [t]. *)

val serve : dir:string -> interfaces:string -> printers:string list -> unit -> 'a
(** [serve ~dir ~interfaces ~printers ()] is the child's side: it moves to
    [dir], initializes the
    toplevel with {!Eval.init}, then runs each cell the parent sends, until
    the parent closes the channel. It never returns. *)

val child_argument : string
(** [child_argument] is the first command-line argument that makes the runner
    a child: [main] calls {!serve} when it sees it. *)
