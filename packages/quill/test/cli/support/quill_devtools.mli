(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Headless Chrome, driven over its DevTools pipe.

    Chrome reads commands on its descriptor 3 and writes replies and events on
    4, as JSON messages each ended by a NUL byte. *)

type t
(** The type for a running Chrome. *)

val find : unit -> (string, string) result
(** [find ()] is the Chrome executable to drive: [QUILL_TEST_CHROME] when set,
    else Google Chrome's macOS application, else the first of [google-chrome],
    [chromium] and [chromium-browser] on [PATH]. The error says what was looked
    for. *)

val start : string -> t
(** [start file] starts the Chrome [file] headless and without its sandbox, on a
    temporary user data directory. Its pages match [(pointer: fine)] and
    [(hover: hover)], as a desktop's with a mouse do, on every system. *)

val close : t -> unit
(** [close t] closes [t]'s pipe, waits for Chrome to exit, kills it by its pid
    when it has not after 5 s, and removes its user data directory. *)

val call :
  ?session:string -> t -> string -> (string * Jsont.json) list -> Jsont.json
(** [call ?session t meth params] is the result of the command [meth] with
    [params], sent to the page [session] or else to the browser.

    Raises [Failure] when Chrome answers with an error. Fails the running test
    when Chrome closes its pipe, with the end of what Chrome wrote to its
    standard error. Waits as long as Chrome takes to answer. *)

val drain : t -> Jsont.json list
(** [drain t] is the events Chrome sent since the last [drain], oldest first. *)

val member : string -> Jsont.json -> Jsont.json
(** [member name v] is the member [name] of the object [v], or null. *)

val show : Jsont.json -> string
(** [show v] is [v] as JSON text, for messages. *)
