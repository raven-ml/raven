(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tables in the toplevel.

    Linking [talon.top], or [#require "talon.top"] in a toplevel, installs
    {!Talon.pp} and {!Talon.Query.pp} as the printers of tables and queries, so
    that answers show a table's first and last rows and a query's plan. Where
    the toplevel has the directive [#install_observer], as a notebook's runner
    does, it also installs {!observe} and {!observe_column} with it. *)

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
