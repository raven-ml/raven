(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tables in the toplevel.

    Linking [talon.top], or [#require "talon.top"] in a toplevel, installs
    {!observe} and {!observe_column} with the directive [#install_observer]
    where the toplevel has it, as a notebook's runner does. Elsewhere it does
    nothing. *)

val observe : Talon.t -> int
(** [observe t] is [0]. A table never changes: its columns are immutable and
    hold values of their own ({!Talon.Column}), so no call on [t], and no
    donation of a tensor it took or gave, changes what a use of [t] gives. A
    read may count a column's nulls and keep the count, which changes [t]'s
    representation and no result. Only which table a name holds can change,
    which its caller tells by identity. *)

val observe_column : Talon.Column.t -> int
(** [observe_column c] is [0]: a column never changes, as {!observe} says of a
    table. *)
