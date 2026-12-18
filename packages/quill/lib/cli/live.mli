(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The live page of a notebook: its {!Session}, served over HTTP/1.1 on
    127.0.0.1, on a port the system picks.

    {b Access.} The server answers only a request whose [Host] is
    [127.0.0.1:PORT] or [localhost:PORT], and whose [Origin], when it has one,
    is [http://] followed by one of those. The URL {!url} gives carries a token
    in its query, [t]. [GET /], [GET /events] and the notebook's source need it
    there; a cookie would reach every server on 127.0.0.1. A [POST] needs an
    [Origin] and the header [X-Quill-Token] holding the token, which only the
    page holds: pages of other origins cannot read it. [/quill.js] and
    [/_quill/], which hold nothing of the notebook, are public.

    {b Resources.} [GET /] is the page, rendered by {!Quill_html} as a static
    page is, with what the session shows and its marks; it loads [/quill.js],
    which swaps what [GET /events] streams and edits a cell's code in a
    textarea. [/events] is a stream of Server-Sent Events: [file], the
    {!Notebook.val-digest} of the notebook's bytes the page shows, then [page],
    the whole page, when the stream starts and whenever the notebook changes;
    [cell], one cell's element, when what it shows changes, at most one in
    flight; and [status], the line [busy] or [idle] then the session's status.
    [/_quill/] holds the stylesheet and its fonts, and the notebook's name its
    source. Images are in the page as [data:] URLs: a figure from a run, and a
    file the notebook shows when it is a regular file under the notebook's
    directory, links resolved. The server serves no other file. [POST /run],
    whose body is a cell's index from 0, runs to that cell ({!Session.run});
    [POST /all] runs every cell ({!Session.all}); [POST /input?label=L], whose
    body is a value as text, sets the input [L] ({!Session.set}); [POST /stop]
    stops; [POST /fresh] runs every cell in a new runner.

    A source is a body each of whose lines ends with a newline.
    [POST /edit?cell=I&digest=D] writes its source as the source of the cell of
    index [I], from 0; [POST /add?cell=I&digest=D] adds a cell of its source,
    empty by default, below it, or above it with [&above];
    [POST /delete?cell=I&digest=D] deletes it, its region included; and
    [POST /insert?cell=I&at=A&digest=D] inserts its bytes as the cell [I], [A]
    bytes after the end of the cell above. Each writes over the bytes whose
    digest is [D] ({!Notebook.write_change}), makes the result the session's
    notebook and runs nothing ({!Session.write}), except that [&run] in an
    edit's query runs to the cell. It is answered 204 once written, with
    [X-Quill-Digest] the digest of the bytes written; a delete is answered 200,
    its body the insert that undoes it: [I A], a newline, and the bytes. A file
    that no longer holds those bytes, or that another quill writes, is answered
    409 and read again, so that the page is sent what it holds; a change the
    cell cannot take is answered 400. Either way the file is unchanged. The
    server's own writes take turns, and it reads the file only between them.

    Every response carries [Referrer-Policy: no-referrer],
    [X-Content-Type-Options: nosniff] and [Cache-Control: no-store]. The page
    carries [Content-Security-Policy: frame-ancestors 'none'], and every other
    response
    [Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline';
     sandbox]. No response carries a CORS header or a cookie.

    {b Limits.} A request's head and body must arrive within {!limits.head}, and
    a write to a client that waits {!limits.send} drops it, so that a page that
    stops reading its events lets its connection go. A channel retries a write
    that waited with one byte, so a drop takes up to twice {!limits.send}. A
    request over the limits is answered 414, 431, 411, 413, 400 or 408, and
    closed. A connection past {!limits.connections} is answered 503 unread, and
    so is one no thread can be started for.

    {b The file.} The server reads the notebook a few times a second, and a
    change is an {!Session.edit}. *)

type t
(** The type for live pages being served. *)

type limits = {
  line : int;  (** The bytes of a request's line or of one of its fields. *)
  fields : int;  (** The header fields of a request. *)
  body : int;  (** The bytes of a request's body. *)
  head : float;  (** The seconds a request has to arrive, body included. *)
  send : float;
      (** The seconds a write to a client may wait; a drop takes up to twice
          this. *)
  send_buffer : int option;
      (** The bytes of a connection's send buffer, or [None] for the system's.
      *)
  connections : int;  (** The connections handled at once. *)
  idle : float;
      (** The seconds a stream of events waits for a change before it sends a
          comment, which fails once its page is gone. *)
}
(** The type for the limits of what clients may hold. *)

val default_limits : limits
(** [default_limits] is 8 KiB per line, 64 fields, a 1 MiB body, 10 seconds for
    a request and for a write, the system's send buffers, 64 connections, and a
    comment after 15 idle seconds. *)

val start :
  ?limits:limits ->
  runner:(check:(unit -> unit) -> string list -> (string, string) result) ->
  string ->
  (t, Notebook.error) result
(** [start ?limits ~runner file] reads the notebook [file] and serves its live
    page, with runners from [runner] ({!Session.create}). [Error] on Windows,
    before anything is read or bound, and when [file] does not read or the
    server cannot listen. [limits] is {!default_limits} by default. *)

val url : t -> string
(** [url t] is the address that opens the page:
    [http://127.0.0.1:PORT/?t=TOKEN]. *)

val settle : t -> unit
(** [settle t] reads the notebook now, then waits until no run is asked for or
    in progress. *)

val close : t -> unit
(** [close t] stops serving and kills the session's runner. *)

(**/**)

val connections : t -> int
(** [connections t] is the number of connections [t] handles now. *)

val await_connections : t -> int -> unit
(** [await_connections t n] waits until [t] handles at most [n] connections. *)
