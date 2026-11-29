(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The dune stanzas that build a runner, shared by the runners quill builds for
    itself ({!Cache}) and those [quill dune] writes for a package's pages.

    The stanzas of the runner [NAME] build [NAME.bc.exe] on [quill.runner.boot]
    ({!Quill_runner.interfaces_c}) from three executables: [NAME_env.bc], which
    links [quill] and the offered libraries, so that its imports are what cells
    see; [NAME_full.bc], which adds the runner library and the [.top] libraries,
    so that its imports are what the tops add, and whose module's [.cmt] holds
    the load path of every interface; and the runner. Their modules are written
    by rules, so the stanzas need no other file. None is a library, so a
    [dynamic_include] can generate them. *)

val runner : name:string -> libraries:string list -> tops:string list -> string
(** [runner ~name ~libraries ~tops] are the stanzas of the runner [name] that
    offers [libraries], which is not empty, and links [tops]. *)

val tops : ?metas:string -> string list -> string list
(** [tops ?metas libraries] is the [LIB.top] of each library [LIB] the runner
    for [libraries] links, the declared ones and those they require, directly or
    not, as [META] files say ({!Meta.find}), when a [META] file describes
    [LIB.top] and the declaration does not name it, in the order met. *)

val check : package:string option -> runner:string option -> string -> string
(** [check ~package ~runner page] is the rule that checks [page], a path from
    the directory above the stanzas', in the runner [runner], or in quill itself
    without one. It is attached to [runtest], and to [package]'s when given, and
    depends on every source file of that directory and below. *)
