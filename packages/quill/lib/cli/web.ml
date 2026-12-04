(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

let media_type path =
  match String.lowercase_ascii (Filename.extension path) with
  | ".svg" -> "image/svg+xml"
  | ".png" -> "image/png"
  | ".jpg" | ".jpeg" -> "image/jpeg"
  | ".gif" -> "image/gif"
  | ".webp" -> "image/webp"
  | ".css" -> "text/css; charset=utf-8"
  | ".woff2" -> "font/woff2"
  | ".js" -> "text/javascript; charset=utf-8"
  | ".md" -> "text/markdown; charset=utf-8"
  | _ -> "application/octet-stream"

let is_image path = String.starts_with ~prefix:"image/" (media_type path)

let base64 s =
  let alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
  in
  let n = String.length s in
  let b = Buffer.create ((n + 2) / 3 * 4) in
  let byte i = if i < n then Char.code s.[i] else 0 in
  let rec loop i =
    if i < n then begin
      let v = (byte i lsl 16) lor (byte (i + 1) lsl 8) lor byte (i + 2) in
      let digit k =
        Buffer.add_char b alphabet.[(v lsr (18 - (6 * k))) land 63]
      in
      digit 0;
      digit 1;
      if i + 1 < n then digit 2 else Buffer.add_char b '=';
      if i + 2 < n then digit 3 else Buffer.add_char b '=';
      loop (i + 3)
    end
  in
  loop 0;
  Buffer.contents b

(* A data URL's media type holds no space: [text/css;charset=utf-8]. *)
let data_url path bytes =
  let media = String.concat "" (String.split_on_char ' ' (media_type path)) in
  strf "data:%s;base64,%s" media (base64 bytes)

let encode path =
  let keep = function
    | 'A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '-' | '.' | '_' | '~' | '/' -> true
    | _ -> false
  in
  let b = Buffer.create (String.length path) in
  String.iter
    (fun c ->
      if keep c then Buffer.add_char b c
      else Buffer.add_string b (strf "%%%02X" (Char.code c)))
    path;
  Buffer.contents b

(* Windows opens no directory, so [stat] refuses one before the open. A FIFO's
   open would wait for a writer, so the open does not block, in case the path
   changed since; the flag stays set, since a regular file's reads ignore it,
   and Windows clears it only on sockets. *)
let read_regular path =
  if (Unix.stat path).st_kind <> S_REG then None
  else
    let fd = Unix.openfile path [ O_RDONLY; O_NONBLOCK; O_CLOEXEC ] 0 in
    Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
    if (Unix.fstat fd).st_kind <> S_REG then None
    else Some (In_channel.input_all (Unix.in_channel_of_descr fd))

let under ~dir path =
  match (Unix.realpath path, Unix.realpath dir) with
  | real, dir when String.starts_with ~prefix:(Filename.concat dir "") real ->
      Some real
  | _ -> None
  | exception Unix.Unix_error _ -> None
