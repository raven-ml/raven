(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Global state that results depend on, which a checkpoint saves.

    {!save} takes and {!restore} puts back the toplevel's printers, the
    observers and waits its directives installed ({!Hooks}), the labels of the
    inputs declared ({!Quill2.Input}), warnings and flags, the names of weak
    type variables in answers, the standard formatters' geometry, the default
    [Random] state, [Printexc]'s recording of backtraces and the working
    directory.

    Three parts have no inverse, so {!restore} cannot put them back: [Hashtbl]'s
    randomization, [Printexc]'s printers, and the domain-local slots that
    notebook code made, which hold values the walk reads. {!irreversible} says
    whether one of them changed. *)

(** {1:printers Printers} *)

type printer
(** The type for a toplevel printer, installed or once installed. *)

val printer : Env.t -> Longident.t -> printer option
(** [printer env lid] is the printer [lid] names in [env], as [#install_printer]
    finds it, if it is one. *)

val installed : printer -> unit
(** [installed p] records that [p] is now installed. *)

val removed : printer -> unit
(** [removed p] records that [p] is no longer installed. *)

val printer_path : printer -> Path.t
(** [printer_path p] is the path of [p]'s function. *)

(** {1:weak Weak type names} *)

val rename_weak : Outcometree.out_phrase -> Outcometree.out_phrase
(** [rename_weak phrase] is [phrase] with each weak type variable the compiler
    named renamed by the runner: [weakN], numbered in the order the runner first
    prints the variable. A variable the user named keeps its name. The numbering
    is part of the saved state, so after a restore an answer names its weak
    variables as a fresh run's does. *)

(** {1:state State} *)

type t
(** The type for the saved state. *)

val init : unit -> (unit, string) result
(** [init ()] starts tracking: domain-local slots made from now on are notebook
    code's. [Error] says why [Printexc]'s printers cannot be found. Call it
    once, after the libraries the runner links have initialized. *)

val save : unit -> t
(** [save ()] is the current state. *)

val restore : t -> unit
(** [restore t] puts the state of [t] back, except for the parts without an
    inverse. *)

val printers : t -> printer list
(** [printers t] are the printers installed in [t]. *)

val waits : t -> Path.t list
(** [waits t] are the paths of the functions of the waits installed in [t]. *)

val exception_printers : t -> Obj.t
(** [exception_printers t] is the list of functions [Printexc] held in [t], as
    {!Printexc.register_printer} adds to it: a new list after each registration,
    whose tail is the one before. *)

val irreversible : was:t -> t -> string option
(** [irreversible ~was now] says what changed between [was] and [now] that
    {!restore} cannot put back, if anything. *)
