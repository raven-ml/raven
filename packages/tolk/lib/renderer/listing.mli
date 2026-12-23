(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Machine instructions as data, and the lists of them that make a kernel.

    An instruction set states its instructions as rows, and gives two functions
    on lists of them with their arguments: one for their bytes and one for their
    text. *)

(**/**)

(** {1:rows Rows}

    A {e row} is an instruction for one choice of its operands' kinds. *)

type ('operand, 'code) row = {
  name : string;
      (** The mnemonic and the kinds of the operands: ["vaddps ymm, ymm, ymm"].
      *)
  mnemonic : string;
  operands : 'operand list;  (** In the order of the text. *)
  writes : Isa.writes;
      (** Where it writes its first operand, which it reads too if that is
          {{!Isa.is_over_first}over} the first. *)
  results : int;
      (** How many of its first operands are registers it writes, if it writes
          any. *)
  code : 'code;  (** What of its encoding its operands do not say. *)
}
(** The type for rows. *)

val row :
  ?writes:Isa.writes ->
  ?results:int ->
  kind:('operand -> string) ->
  string ->
  'operand list ->
  'code ->
  ('operand, 'code) row
(** [row ~kind mnemonic operands code] is the row of these fields, with [kind o]
    the name of the operand [o]'s kind. [writes] defaults to {!Isa.Over_any},
    and [results] to [1]. *)

val family : 'key list -> ('key -> 'row) -> ('key * 'row) list
(** [family keys row] is the rows of one instruction, [row k] under each [k] of
    [keys], which tells it apart: a width in bits, a condition. A key that is
    absent has no instruction. *)

val pairs : 'a list -> 'b list -> ('a * 'b) list
(** [pairs xs ys] is every [(x, y)], in the order of [xs], then of [ys]. *)

(** {1:lines Lines} *)

(** The type for the lines of a kernel: a row applied to an argument for each
    operand, the place of a label, zeros up to a multiple of so many bytes, a
    power of two, or bytes. No path runs into the last two. *)
type ('operand, 'code, 'arg) line =
  | Ins of ('operand, 'code) row * 'arg list
  | Mark of int
  | Align of int
  | Data of string

val fold_args :
  ('acc -> 'operand -> 'arg -> 'acc) ->
  'acc ->
  ('operand, 'code) row ->
  'arg list ->
  'acc
(** [fold_args f acc row args] folds [f] over [row]'s operands, each with its
    argument.

    Raises [Invalid_argument], naming [row], if it has not as many operands. *)

val refuse : ('operand, 'code) row -> string -> 'a
(** [refuse row why] raises [Invalid_argument] with [row]'s name and [why]. *)

val refuse_kind : ('operand, 'code) row -> 'a
(** [refuse_kind row] is {!refuse} for an argument that is not of its operand's
    kind. *)

(** {1:labels Labels} *)

type labels
(** The type for the places of a kernel's labels, in bytes from its start. *)

val labels : unit -> labels
(** [labels ()] places none. *)

val place : labels -> int -> int -> unit
(** [place labels l at] places [l] at [at].

    Raises [Invalid_argument] if [l] is placed. *)

val find : labels -> int -> int
(** [find labels l] is the place of [l].

    Raises [Invalid_argument] if it has none. *)

(** {1:assembling Assembling} *)

val add_zeros : int -> Buffer.t -> unit
(** [add_zeros n code] adds the zeros of [Align n] to [code]. *)

val assemble :
  size:(('operand, 'code) row -> int) ->
  (Buffer.t ->
  distance:(int -> int) ->
  ('operand, 'code) row ->
  'arg list ->
  unit) ->
  ('operand, 'code, 'arg) line list ->
  string
(** [assemble ~size add lines] is the machine code of [lines], for instructions
    whose bytes are known before any label has a place: [size row], which
    [add code ~distance row args] adds to [code]. [distance l] is the bytes from
    the start of the instruction to the label [l].

    Raises [Invalid_argument] as {!place}, {!find} and [add]. *)

(** {1:text Text} *)

val label_name : int -> string
(** [label_name l] is the label [l] in a text: [".L0"] for [0]. *)

val print :
  (Buffer.t -> ('operand, 'code) row -> 'operand -> 'arg -> unit) ->
  ('operand, 'code, 'arg) line list ->
  string
(** [print add_arg lines] is the text of [lines], a line each: a label and a
    colon, [.balign], bytes, or a mnemonic and the arguments between commas,
    with [add_arg] to write one.

    Raises [Invalid_argument] as {!fold_args}. *)
