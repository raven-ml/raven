(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The suites of the encoders of machine instructions.

    Each holds its encoder to an assembler's bytes: [encodings.txt], beside the
    suite, has an instruction a line, its bytes, a tab and its text. The suite
    states the instructions and [gen/assemble.py] fills in the bytes. *)

open Tolk

type ('operand, 'code, 'arg) t = {
  rows : ('operand, 'code) Listing.row list;
  print : ('operand, 'code, 'arg) Listing.line list -> string;
  assemble : ('operand, 'code, 'arg) Listing.line list -> string;
  label : int -> 'arg;  (** The argument that is a label. *)
  held : int -> 'operand -> 'arg;
      (** [held i o] is an argument for the operand [o], the [i]th, that no
          other operand of its instruction has. *)
  edges : ('operand, 'code) Listing.row -> 'operand -> 'arg list;
      (** [edges row o] is the arguments where the encoding of [o] changes. *)
}
(** The type for encoders, with the arguments they are tried on. *)

val vary :
  ('operand, 'code, 'arg) t ->
  ('operand, 'code) Listing.row ->
  'arg list ->
  'arg list list
(** [vary t row args] is [args] with each edge of each operand in its place, the
    others as they are. *)

val lines :
  ?more:(('operand, 'code) Listing.row -> 'arg list list) ->
  shape:(('operand, 'code) Listing.row -> 'shape) ->
  ('operand, 'code, 'arg) t ->
  ('operand, 'code, 'arg) Listing.line list
(** [lines ~shape t] is the instructions of [encodings.txt]: one for each row,
    and for the first row of each [shape] its operands' edges, with [more row]
    after them. [shape row] is what [row]'s encoding depends on but the bits its
    instruction alone has. [more] defaults to none. *)

val row_tests :
  ('operand, 'code, 'arg) t ->
  reads_destination:(('operand, 'code) Listing.row -> bool) ->
  ('operand, 'code, 'arg) Listing.line list ->
  Windtrap.test list
(** [row_tests t ~reads_destination lines] tests that names tell the rows apart,
    that those that write over an operand are those [reads_destination] says the
    manual has read their destination, and that [encodings.txt] has the text of
    [lines]. Run with [-u], the last writes the texts, a new one without bytes.
*)

val bytes_test :
  ('operand, 'code, 'arg) t ->
  ('operand, 'code, 'arg) Listing.line list ->
  Windtrap.test
(** [bytes_test t lines] tests that [lines], between the labels [0] and [1],
    have the bytes of [encodings.txt]. *)

val row : ('operand, 'code, 'arg) t -> string -> ('operand, 'code) Listing.row
(** [row t name] is the row [name]. *)

val refusal_tests :
  ('operand, 'code, 'arg) t ->
  jump:string ->
  (string * string * 'arg list) list ->
  Windtrap.test list
(** [refusal_tests t ~jump cases] tests that [t] refuses to assemble each case
    [(title, name, args)], the row [name] on [args], naming the row; and, for
    the jump of the row [jump], a label that has no place or two. *)
