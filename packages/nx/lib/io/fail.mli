(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Errors, as {!Nx_io} states them.

    Code that finds bytes breaking their format raises {!Malformed}, and the
    functions of {!Nx_io} turn it into an [Error] at their return. No other
    exception is caught, so a bug's exception, or a failed read of the bytes,
    passes through. *)

exception Malformed of string
(** The exception for bytes that break their format, with why. *)

val invalid_argf : ('a, unit, string, 'b) format4 -> 'a

val failf : ('a, unit, string, 'b) format4 -> 'a
(** [failf] raises [Failure], for a mismatch between an archive and what is
    asked of it. *)

val malformed : string -> 'a
(** [malformed why] raises {!Malformed}. *)

val malformedf : ('a, unit, string, 'b) format4 -> 'a

val stub : (unit -> 'a) -> 'a
(** [stub f] is [f ()], a call of a C stub that raises [Failure] for bytes that
    break their format, with that [Failure] raised as {!Malformed}. *)

val pp_shape : int array -> string
(** [pp_shape s] is [s] as ["[2; 3]"]. *)

val file : string -> (unit -> 'a) -> 'a
(** [file name f] is [f ()], whose {!Malformed} message is made to start with
    [name]. [f] raises it without the name, or the message names it twice. *)

val result : (unit -> 'a) -> ('a, string) result
(** [result f] is [Ok (f ())], or [Error why] if [f] raises {!Malformed}. *)

val decode : string -> (unit -> 'a) -> ('a, string) result
(** [decode name f] is [result (fun () -> file name f)]. *)

val partial :
  (unit -> ('a, (int * int) list) result) ->
  ('a, [> `Missing of (int * int) list | `Malformed of string ]) result
(** [partial f] is [f ()], its ranges as [`Missing], or [`Malformed why] if [f]
    raises {!Malformed}. *)
