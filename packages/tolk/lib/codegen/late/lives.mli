(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Where the registers of a list are live.

    A register's units, the parts it is written and read by, are numbered from
    [0], and lines by their places in the list. A unit is {e live} at a line if
    a path from it reads the unit before it writes it. A path may skip a branch.
    From the end of a loop it runs the loop again or leaves it. *)

(** {1:loops Loops} *)

val opens_loop : Ops.t -> bool
(** [opens_loop u] is [true] iff [u] is an {!Op.Range} or an {!Op.If}. *)

type loop = {
  first : int;  (** The line that opens it. *)
  last : int;
      (** The line that ends it: the last to read [first] that is no
          {{!Isa.is_label}label}. *)
  outer : loop option;  (** The innermost loop around it. *)
  is_branch : bool;
      (** Whether it is a branch, which may run no trip and runs no second. A
          loop that is none runs once at least. *)
}
(** The type for loops and branches. *)

val loops : Ops.t array -> (loop option * loop option) array
(** [loops lines] is, for each line, the innermost loop around it, and the loop
    it opens, where a line ends that. A line that {{!opens_loop}opens} one is
    outside its own. The list may be a piece of one, {{!Isa.lists}ready} for
    allocation or not: a branch is an {!Op.If} in one that is, and the range of
    a {{!Isa.is_branch}branch} in one that isn't.

    Loops must nest, each ending on a line of its own. This isn't checked. *)

val ends : int -> loop option -> bool
(** [ends i loop] is [true] iff [loop] is a loop whose last line is [i]. *)

(** {1:units Units} *)

val named_units :
  (int -> Ops.t list -> 'a list) -> Isa.defined list array -> Ops.t -> 'a list
(** [named_units make defined name] is the units that the register [name] stands
    for, [defined] being what each line defines, or none if no line defines it.
    [make i choices] is the units of a register that is in one of [choices] and
    that the line [i] is the first to define. A virtual register goes by its own
    name, an instruction's by the instruction, and a physical one by those of
    its units, whichever run they are named in. A part stands for those of its
    register's that it has. Apply it to [make] and [defined] once. *)

(** {1:lives Lives} *)

type line = {
  reads : int list;  (** The units it reads, before it writes any. *)
  writes : int list;
  loop : loop option;  (** The innermost loop around it. *)
  opens : loop option;
}
(** The type for what a line does with units. *)

type t = {
  reads : int list array;  (** By unit, the lines that read it, in order. *)
  writes : int list array;  (** By unit, the lines that write it, in order. *)
  spans : (int * int) list array;
      (** By unit, the first and last line of each run of lines it is live at,
          in order. *)
  read_first : int list array;
      (** By the last line of each loop that is no branch, the units that the
          loop reads before it writes them. *)
  entering : int list;  (** The units live at the first line, in order. *)
}
(** The type for lives. *)

val find : line array -> int -> t
(** [find lines count] is the lives of [count] units in [lines]. *)

val lines_of : int -> 'a array -> (int -> 'a -> int list) -> int list array
(** [lines_of count lines units] is, for each of [count] units, the lines [i]
    with it in [units i lines.(i)], in order and each once. *)
