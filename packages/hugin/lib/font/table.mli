(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The bytes of a font file, read by position.

    A table is a range of the file's bytes. Reads take positions relative to its
    start and raise {!Malformed} for a byte outside it, so that a position the
    file states, however large or negative, reads nothing outside the table. *)

type range =
  | File
  | Table of string  (** By its tag. *)
  | Glyph of int  (** The outline of a glyph. *)

type t = {
  s : string;  (** The file. *)
  range : range;  (** What the bytes hold, for messages. *)
  off : int;
  len : int;
  steps : int ref;  (** Those left to the file ({!spend}). *)
}

exception Malformed of string
exception Unsupported of string

val malformed : ('a, unit, string, 'b) format4 -> 'a
(** [malformed fmt ...] raises {!Malformed} with the message. *)

val unsupported : ('a, unit, string, 'b) format4 -> 'a
(** [unsupported fmt ...] raises {!Unsupported} with the message. *)

val name : t -> string
(** [name t] is how messages name [t], a tag in quotes for a table. *)

val fault : t -> ('a, unit, string, 'b) format4 -> 'a
(** [fault t fmt ...] is {!malformed} with [name t] before the message. *)

(** {1:reading Reading} *)

val file : string -> t
(** [file s] is the whole file [s]. Its ranges share its steps. *)

val check : t -> int -> int -> unit
(** [check t pos n] raises unless [t] holds [n] bytes at [pos]. *)

val u8 : t -> int -> int
val i8 : t -> int -> int
val u16 : t -> int -> int
val i16 : t -> int -> int
val i32 : t -> int -> int

val u32 : t -> int -> int
(** [u32 t pos] is the unsigned big-endian integer of 32 bits at [pos] in [t].
    The other readers are named alike, [i] standing for signed. *)

(** {1:work Bounding work}

    A file can refer many times to one part, such as a component of glyphs, a
    subroutine or a list of kerning pairs, so that walking each reference takes
    far more steps than the file has bytes. Decoding a file takes at most
    16,777,216 steps, not counting 64 for each byte of a glyph, a bound of
    hugin's own, which OpenType does not set.

    Steps are free by the glyph, and not by the file, so that a subset of a font
    that decodes decodes too: it keeps each glyph's bytes, and its glyphs are
    fewer. *)

val spend : ?bytes:int -> t -> int -> unit
(** [spend ~bytes t n] takes the steps of a walk of [n] over a part that others
    may refer to from those left to the file of [t], but for the 64 free for
    each of the [bytes] (defaults to [0]) of the glyph that the walk is for. It
    raises {!Unsupported} if fewer are left. Only decoding a file spends its
    steps: queries of the font, which domains share, must not. *)
