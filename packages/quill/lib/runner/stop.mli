(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The stop point at the start of each phrase's code.

    A Stop that lands while a phrase is typed or compiled cannot raise there,
    and the phrase's code may never return. The runner puts {!item} before each
    phrase's items: it calls {!check}, which raises [Sys.Break] for that Stop as
    soon as the phrase's code starts.

    Cells reach this unit by its compilation unit's name, which the runner's
    typechecker reads from {!install}'s interface; cells do not otherwise see
    the runner's units. *)

val check : unit -> unit
(** [check ()] raises [Sys.Break] if a Stop was {!miss}ed since the last
    {!clear} or [check]. It is the unit's first value: {!install}'s interface
    holds it alone, so it must stay first. *)

val miss : unit -> unit
(** [miss ()] records a Stop that landed outside a phrase's code. *)

val clear : unit -> unit
(** [clear ()] forgets a Stop {!miss} recorded. *)

val checked : Parsetree.structure -> Parsetree.structure
(** [checked items] is [items] with a call to {!check} where their code starts,
    with ghost locations. For one expression [e], or one [let _ = e], [e]
    becomes [check (); e], which keeps the toplevel's answer; any other items
    get [let () = check ()] first. *)

val install : unit -> unit
(** [install ()] makes the typechecker read this unit's interface as
    [val check : unit -> unit]. Call it after {!Interfaces.install}. *)
