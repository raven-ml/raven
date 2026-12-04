(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** URLs of the files a page loads, and reading those files.

    A page reads a file beside its notebook only when the file is regular and
    its real path, links resolved, lies under the notebook's directory. *)

val media_type : string -> string
(** [media_type path] is the media type of the file [path], by its extension:
    images, stylesheets, fonts, scripts and Markdown, and
    [application/octet-stream] otherwise. *)

val is_image : string -> bool
(** [is_image path] is [true] when [path]'s extension names an image a page
    shows: SVG, PNG, JPEG, GIF or WebP. *)

val data_url : string -> string -> string
(** [data_url path bytes] is the [data:] URL of [bytes], of [path]'s
    {!media_type}, in base64. *)

val encode : string -> string
(** [encode path] is [path] percent-encoded for a URL, its [/] kept. *)

val read_regular : string -> string option
(** [read_regular path] is the bytes of [path] when it is a regular file, and
    [None] otherwise. A FIFO is refused, not waited on.

    Raises [Unix.Unix_error] if [path] does not exist or cannot be opened. *)

val under : dir:string -> string -> string option
(** [under ~dir path] is the real path of [path] when it lies under the real
    path of [dir], and [None] otherwise, a missing file included. *)
