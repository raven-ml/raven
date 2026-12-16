(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Partial files. {!Nx_io.Partial} documents them. *)

type t

val v : name:string -> length:int -> t
val add : t -> at:int -> string -> t

type error = [ `Missing of (int * int) list | `Malformed of string ]

val name : t -> string
(** [name p] is [p]'s name. *)

val length : t -> int
(** [length p] is the length of the file [p] holds part of. *)

val together : t -> pos:int -> int -> bool
(** [together p ~pos n] is [true] iff one piece of [p] holds the bytes [pos] to
    [pos + n - 1], which {!view} then copies none of.

    Raises {!Fail.Malformed} if they do not lie in the file. *)

(** {1:reading Reading}

    A read of bytes that [p] lacks raises a private exception, which a {!source}
    runs into [`Missing]. So a decoder reads a partial file as it reads a whole
    one, and stops at the first byte it lacks, before a value depends on it. *)

val need : t -> pos:int -> int -> unit
(** [need p ~pos n] is [()] if [p] holds the bytes [pos] to [pos + n - 1], and
    stops at those it lacks otherwise.

    Raises {!Fail.Malformed} if they do not lie in the file. *)

val view : t -> pos:int -> int -> Rig.Buffer.t
(** [view p ~pos n] is the bytes [pos] to [pos + n - 1]: [p]'s own memory where
    one piece holds them, and a copy on the host otherwise. They must not be
    written.

    Raises {!Fail.Malformed} if they do not lie in the file. *)

val reader : t -> most:int -> pos:int -> int -> (Storage.bytes -> unit) -> unit
(** [reader p ~most] reads ranges of at most [most] bytes one at a time: applied
    to [~pos n f], it applies [f] to the bytes {!view} gives. One buffer of
    [most] bytes holds in turn each range that crosses pieces, so the bytes are
    [f]'s only until it returns. *)

val reads :
  t -> int -> (int -> int * int) -> int -> (Storage.bytes -> unit) -> unit
(** [reads p n range] is {!reader} over [n] ranges known beforehand: applied to
    [i], in \[0;[n]-1\], and [f], it applies [f] to the bytes of the range
    [(pos, k) = range i]. It stops for the bytes that all [n] ranges lack. *)

val string : t -> pos:int -> int -> string
(** [string p ~pos n] is a copy of {!view}[ p ~pos n]. *)

type lacks
(** The type for the bytes a round's reads have been found to lack. *)

val gather : (lacks -> 'a) -> 'a
(** [gather f] is [f lacks]. Where an {!attempt} of [f] stopped, [gather f]
    stops for the bytes all of them lack, also where [f] then stops or raises
    {!Fail.Malformed}: past such a stop, [f] reads what the whole file's read
    may not reach. Any other exception of [f] passes through. So one round of a
    caller's loop names what several reads lack. *)

val attempt : lacks -> (unit -> 'a) -> 'a option
(** [attempt lacks f] is [Some (f ())], or [None] when [f] stops at bytes its
    file lacks, which [lacks] gains. *)

(** {1:sources Sources} *)

type 'e source = {
  file : t;  (** What a decoder reads. *)
  run : 'a. (unit -> 'a) -> ('a, 'e) result;
      (** [run f] is [Ok (f ())], or the error of the bytes at which [f] stops.
      *)
}
(** The type for what a decoder is given, its errors ['e]. *)

val whole : name:string -> Rig.Buffer.t -> string source
(** [whole ~name b] is the file of bytes [b], which lacks none. Its error is
    {!Fail.Malformed}'s message, starting with [name]. *)

val part : t -> error source
(** [part p] is [p]. Its error is [`Missing rs], [rs] sorted, disjoint, and
    merged where they touch, or [`Malformed why], [why] starting with [p]'s
    name. *)
