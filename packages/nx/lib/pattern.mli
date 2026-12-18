(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Axis patterns: the parser behind [Nx.Pattern], the extents a pattern gives
    its names where it meets shapes, and the movements a one-operand pattern
    makes of a shape.

    A pattern is checked when parsed: its grammar, its names' places, its sums.
    Extents are checked where a pattern meets shapes. Messages start with the
    [by] the caller passes, then the pattern's text in quotes.

    This module depends on nothing of the engine; {!Contraction} and [Nx]
    parse patterns by it. *)

(** {1:patterns Patterns} *)

type 'n layout = 'n list list
(** A layout: each axis as the names it merges, major first. [1], an axis of
    extent [1], merges none, and a name written alone merges itself. *)

type t = private {
  text : string;  (** As written, for messages. *)
  names : string array;
      (** Each name once, in its first place among the operands. *)
  operands : int layout list;
      (** Each operand's layout, a name numbered by its place in [names] and
          [...] an axis of one name, numbered [Array.length names]. *)
  result : int layout;  (** The result's layout, numbered alike. *)
  plain : bool;
      (** [true] iff no operand repeats a name and each summed name is in
          two operands or more, as [Nx.rearrange] and [Nx.contract]
          require. *)
}
(** A pattern whose structure holds the rules of [Nx.Pattern.v]. With two
    operands or more, or one that repeats or sums a name, [...] leads every
    layout or none. *)

val v : by:string -> string -> t
(** [v ~by s] is the pattern [s].

    Raises [Invalid_argument] as [Nx.Pattern.v] says, naming [by] and [s]. *)

val inverse : by:string -> t -> t
(** [inverse ~by p] is [p] with its operand and result exchanged.

    Raises [Invalid_argument] naming [by] if [p] has more than one operand or
    is not [plain]. *)

val pp : Format.formatter -> t -> unit
(** [pp] formats a pattern as its text, quoted. *)

(** {1:extents Extents} *)

val resolve :
  by:string ->
  sizes:(string * int) list ->
  label:(int -> string) ->
  t ->
  (string * int array) list ->
  (extents:int array * operands:int layout list * result:int layout)
(** [resolve ~by ~sizes ~label p xs] meets [p] with the operands [xs], each a
    dtype's name and a shape, one for each of [p]'s operands. Of [p]'s [n]
    names and the [c] axes its [...] covers, numbered [n] to [n + c - 1]:

    - [extents] is each one's extent.
    - [operands] and [result] are [p]'s layouts with [...] written out, each
      axis it covers a name.

    A name takes its extent from [sizes] or from an axis it stands on alone. A
    group whose known extents multiply to [0] has no element and leaves its
    other names unknown; otherwise its known extents divide its axis exactly
    and leave its one unknown name the quotient, which may give another group
    its own. [label k] names the [k]th operand in messages.

    Raises [Invalid_argument] naming [by] as [Nx.contract] says. *)

(** {1:moves Movements} *)

val shape : int array -> int layout -> int array
(** [shape ext l] is the shape of the layout [l] over the extents [ext]. *)

val between : int array -> int layout -> int layout -> Nx_array.Move.t list
(** [between ext src dst] is the movements, in order, from the layout [src] to
    the layout [dst] over the extents [ext], each holding every name of other
    than one element the other does: a [Reshape] that splits groups into their
    names of other than one element, a [Permute] that leaves out [src]'s axes of
    one element, permutes, and adds [dst]'s, and a [Reshape] that merges groups,
    each left out where it changes nothing. A name of one element that is an
    axis of its own on both sides is carried by the [Permute], so its cut stays
    on its axis; one a layout repeats is carried once per place, in order. Over
    a value of no element, each reshape is {!Route.stated}'s, which keeps each
    group it leaves as it is on its axis. *)

val moves :
  by:string ->
  sizes:(string * int) list ->
  t ->
  string * int array ->
  Nx_array.Move.t list
(** [moves ~by ~sizes p x] is the movements {!between} the operand [x], a
    dtype's name and a shape, and the result of the one-operand pattern [p].

    Raises [Invalid_argument] naming [by] as [Nx.rearrange] says, and if [p] is
    not [plain]. *)
