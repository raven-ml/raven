(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** HTTP/1.1 (RFC 9112), as much as the live page needs: one request per
    connection, bodies sized by [Content-Length], and Server-Sent Events. *)

type request = {
  meth : string;  (** The method, such as [GET]. *)
  path : string;  (** The target's path, percent-decoded. *)
  query : (string * string) list;
      (** The target's query, as [name=value] pairs, percent-decoded. *)
  headers : (string * string) list;
      (** The header fields, their names in lowercase, in order. *)
}
(** The type for requests, without their bodies. *)

type error = { status : int; why : string }
(** The type for requests refused: the status to answer with, and why. *)

type limits = {
  line : int;  (** The bytes of the request line or a field line. *)
  fields : int;  (** The header fields. *)
  body : int;  (** The bytes of a body. *)
}
(** The type for the limits of what a request may hold. *)

type reader
(** The type for the bytes of a request arriving on a socket. *)

val reader : Unix.file_descr -> deadline:float -> reader
(** [reader fd ~deadline] reads a request from [fd], which must arrive by the
    time [deadline], as {!Unix.gettimeofday} counts it. *)

val read : reader -> limits -> (request, error) result
(** [read r limits] reads a request line and the header fields after it. [Error]
    with status 414 for a request line over [limits.line] bytes, 431 for a field
    line over that or more fields than [limits.fields], 408 when the deadline
    passes, and 400 for anything else that is not a request. *)

val header : request -> string -> string option
(** [header r name] is the value of the first field [name], in lowercase, of
    [r]. *)

val body : reader -> limits -> request -> (string, error) result
(** [body r limits req] reads the body of [req], [Content-Length] bytes, from
    [r]. [Error] with status 411 when the length is missing, 400 when it is not
    digits or [r] ends first, 413 when it is over [limits.body], and 408 when
    the deadline passes. *)

val respond :
  out_channel -> int -> headers:(string * string) list -> string -> unit
(** [respond oc status ~headers body] writes a response, with [headers], the
    body's length and [Connection: close]. *)

val events : out_channel -> headers:(string * string) list -> unit
(** [events oc ~headers] writes the head of a response that streams Server-Sent
    Events. *)

val comment : out_channel -> unit
(** [comment oc] writes an empty comment, which pages ignore, and flushes [oc].
*)

val event : out_channel -> string -> string -> unit
(** [event oc name data] writes the event [name] holding [data], one [data]
    field per line, and flushes [oc]. *)
