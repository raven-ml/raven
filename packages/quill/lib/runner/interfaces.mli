(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Interfaces embedded in a runner: the value {!Quill_runner.interfaces}
    generates, and its installation in the toplevel. *)

val generate :
  ?tops:string ->
  exe:string ->
  object_file:string ->
  root:string ->
  unit ->
  (string, string) result
(** [generate] is {!Quill_runner.interfaces}. *)

val generate_c :
  ?tops:string ->
  libraries:string list ->
  exe:string ->
  object_file:string ->
  root:string ->
  unit ->
  (string, string) result
(** [generate_c] is {!Quill_runner.interfaces_c}. *)

val generate_deps : object_file:string -> root:string -> unit -> string
(** [generate_deps] is {!Quill_runner.interfaces_deps}. *)

val install : string -> string list
(** [install v] makes the typechecker read each unit's interface from [v], the
    value {!generate} defines, and never from a file, and adds [v]'s directories
    to the load path the toplevel's initialization sets up. It is the names of
    [v]'s units. Call it before that initialization. *)

val tops : string -> string list
(** [tops v] are the units of [v] that only the [LIB.top] libraries link. *)

val initialized : string -> string list
(** [initialized v] are the units of [v] that only the [LIB.top] libraries link
    and that have initialized. Call it after the toplevel's initialization. *)
