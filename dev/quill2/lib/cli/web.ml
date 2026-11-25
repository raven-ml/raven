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

(* Natural widths *)

let png_signature = "\x89PNG\r\n\x1a\n"

(* The widest image a page shows at its natural width, in CSS pixels: past it a
   width is a mistake, which a page shows as if it had none. *)
let max_width = 16_384.
let sane w = if w > 0. && w <= max_width then Some w else None

(* A PNG's width is the first field of its IHDR chunk, after the signature, the
   chunk's length and its type. *)
let png_width bytes =
  if
    String.length bytes < 24
    || (not (String.starts_with ~prefix:png_signature bytes))
    || String.sub bytes 12 4 <> "IHDR"
  then None
  else sane (Int32.to_float (String.get_int32_be bytes 16))

let is_space c = c = ' ' || c = '\t' || c = '\n' || c = '\r'

(* [attribute tag name] is the value of the attribute [name], in double or
   single quotes, in the start tag [tag], or [None]. *)
let attribute tag name =
  let n = String.length tag and k = String.length name in
  let rec skip i = if i < n && is_space tag.[i] then skip (i + 1) else i in
  let rec find i =
    if i + k > n then None
    else if
      is_space tag.[i - 1]
      && String.sub tag i k = name
      &&
      let j = skip (i + k) in
      j < n && tag.[j] = '='
    then
      let j = skip (skip (i + k) + 1) in
      if j >= n || (tag.[j] <> '"' && tag.[j] <> '\'') then None
      else
        match String.index_from_opt tag (j + 1) tag.[j] with
        | None -> None
        | Some e -> Some (String.sub tag (j + 1) (e - j - 1))
    else find (i + 1)
  in
  find 1

(* CSS pixels per unit of an absolute length: 96 to the inch. *)
let units =
  [
    ("px", 1.);
    ("pt", 96. /. 72.);
    ("pc", 16.);
    ("in", 96.);
    ("cm", 96. /. 2.54);
    ("mm", 96. /. 25.4);
  ]

(* An SVG's width is its root's [width], in user units or an absolute
   length's. *)
let svg_width bytes =
  let ( let* ) = Option.bind in
  let* start =
    let rec find i =
      match String.index_from_opt bytes i '<' with
      | None -> None
      | Some i
        when i + 4 <= String.length bytes && String.sub bytes i 4 = "<svg" ->
          Some i
      | Some i -> find (i + 1)
    in
    find 0
  in
  let* stop = String.index_from_opt bytes start '>' in
  let* w = attribute (String.sub bytes start (stop - start)) "width" in
  let w = String.trim w in
  let number, scale =
    match List.find_opt (fun (u, _) -> String.ends_with ~suffix:u w) units with
    | Some (u, scale) ->
        (String.sub w 0 (String.length w - String.length u), scale)
    | None -> (w, 1.)
  in
  match float_of_string_opt (String.trim number) with
  | Some w -> sane (w *. scale)
  | None -> None

let natural_width path bytes =
  match media_type path with
  | "image/svg+xml" -> svg_width bytes
  | "image/png" -> png_width bytes
  | _ -> None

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

let read_regular path =
  let fd = Unix.openfile path [ O_RDONLY; O_NONBLOCK; O_CLOEXEC ] 0 in
  Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
  if (Unix.fstat fd).st_kind <> S_REG then None
  else begin
    Unix.clear_nonblock fd;
    Some (In_channel.input_all (Unix.in_channel_of_descr fd))
  end

let under ~dir path =
  match (Unix.realpath path, Unix.realpath dir) with
  | real, dir when String.starts_with ~prefix:(Filename.concat dir "") real ->
      Some real
  | _ -> None
  | exception Unix.Unix_error _ -> None
