(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The [quill] command line.

    [quill run FILE…] runs each notebook in a fresh child and stores its
    outputs, figures and stamp. [quill check FILE…] runs each one and writes
    nothing; it exits 0 exactly when [quill run] would succeed and change no
    byte of the notebook or its figure directory.

    Exit codes: 0 when every cell behaved as declared and, for [check],
    nothing would change; 1 when a cell failed unexpectedly, a [.fails] cell
    succeeded, outputs differ, the notebook is stale or changed during the
    run; 2 for a malformed notebook or command line; 130 when interrupted,
    with nothing written. *)

val main : interfaces:string -> printers:string list -> unit -> unit
(** [main ~interfaces ~printers ()] runs the command line of this runner and
    exits. [interfaces] is the module text of the runner's embedded
    interfaces and [printers] the toplevel printers installed in every run.
    When the runner is started as a child, [main] serves cells instead. *)
