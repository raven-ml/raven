(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Instructions that are fields of one word, as a GPU's are.

    A row says where the bits of each operand stand and what the others are. The
    one description writes the instruction and reads it back. *)

(**/**)

type 'kind operand = {
  kind : 'kind;  (** What its argument may be. *)
  places : (int * int) list;
      (** Where its argument's bits stand, the lowest first: the first bit of
          the word, and how many. *)
}
(** The type for operands. *)

type 'time code = {
  bytes : int;  (** The length of the word, least byte first. *)
  fixed : (int * int * int) list;
      (** The bits the row itself sets: the first, how many, and their value.
          Those that neither they nor an operand name are zeros. *)
  time : 'time;  (** How the instruction runs. *)
}
(** The type for what a row says of its word but its operands. *)

type ('kind, 'time) row = ('kind operand, 'time code) Listing.row
(** The type for rows of words. *)

val get : string -> int * int -> int
(** [get words (at, n)] is the [n] bits of [words] from the bit [at], at most
    62, where the bits of a byte follow those of the byte before it, its lowest
    first. *)

val put : bytes -> int * int -> int -> unit
(** [put words place v] writes the low bits of [v] at [place] ({!get}). *)

val width : 'kind operand -> int
(** [width operand] is how many bits its argument has. *)

val signed : ('kind, 'time) row -> 'kind operand -> int -> int
(** [signed row operand v] is the bits of the integer [v] in two's complement,
    as many as [operand] has.

    Raises [Invalid_argument], naming [row], if [v] needs more. *)

val of_signed : 'kind operand -> int -> int
(** [of_signed operand bits] is the integer whose {!signed} is [bits]. *)

val write :
  ('kind, 'time) row -> ('kind operand -> 'arg -> int) -> 'arg list -> bytes
(** [write row to_bits args] is the word of [row] on [args], each with the bits
    [to_bits operand arg] in the places of its operand.

    Raises [Invalid_argument], naming [row], if it has not as many operands or
    an operand has no place for its bits. *)

val reader :
  ('kind, 'time) row list ->
  string ->
  int ->
  (('kind, 'time) row * int list) option
(** [reader rows code at] is the first of [rows] that writes the bytes of [code]
    from the byte [at], as many as its word has, with the bits of its operands.
    It is [None] if none does. A word with a bit set that a row does not name is
    not that row's. A row whose word starts as a longer one's does comes after
    it in [rows].

    [reader rows] does once the work that does not depend on the code. *)
