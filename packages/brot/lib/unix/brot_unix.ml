(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read path = In_channel.with_open_bin path In_channel.input_all

(* Loading *)

let from_file path =
  match read path with
  | exception Sys_error msg -> Error ("File error: " ^ msg)
  | text -> Brot.of_string text

let from_model_file ~vocab ?merges ?normalizer ?pre ?post ?decoder ?added_tokens
    ?bos_token ?eos_token ?pad_token ?unk_token () =
  let vocab = read vocab in
  let merges = Option.map read merges in
  Brot.of_model_files ~vocab ?merges ?normalizer ?pre ?post ?decoder
    ?added_tokens ?bos_token ?eos_token ?pad_token ?unk_token ()

(* Saving *)

let save_pretrained t ~path =
  let text = Brot.to_string t in
  (try Sys.mkdir path 0o755 with Sys_error _ -> ());
  File_out.write (Filename.concat path "tokenizer.json") text

let save_model_files ?prefix t ~folder =
  List.map
    (fun (name, text) ->
      let path = Filename.concat folder name in
      File_out.write path text;
      path)
    (Brot.model_files ?prefix t)

(* Training text *)

let chunk_size = 65536

(* The bytes of [path] from [offset], at most [chunk_size] of them. The file is
   open only for the read, so a traversal that stops early holds no
   descriptor. *)
let read_chunk path offset =
  In_channel.with_open_bin path (fun ic ->
      In_channel.seek ic (Int64.of_int offset);
      let buf = Bytes.create chunk_size in
      let n = In_channel.input ic buf 0 chunk_size in
      if n = chunk_size then Bytes.unsafe_to_string buf
      else Bytes.sub_string buf 0 n)

(* [pieces] joined, the last given first: a line spanning many chunks is joined
   once. *)
let join = function
  | [ piece ] -> piece
  | pieces -> String.concat "" (List.rev pieces)

(* The lines of [path] from [offset]. [pieces] are the parts of a line begun
   before [offset], last first, none of them empty. *)
let rec file_lines path ~offset ~pieces () =
  let chunk = read_chunk path offset in
  if chunk = "" then
    if pieces = [] then Seq.Nil else Seq.Cons (join pieces, Seq.empty)
  else
    chunk_lines path
      ~offset:(offset + String.length chunk)
      chunk ~pos:0 ~pieces ()

(* The lines of [chunk] from [pos], then of the file past it, at [offset]. *)
and chunk_lines path ~offset chunk ~pos ~pieces () =
  let len = String.length chunk in
  match String.index_from_opt chunk pos '\n' with
  | None when pos = len -> file_lines path ~offset ~pieces ()
  | None ->
      let pieces = String.sub chunk pos (len - pos) :: pieces in
      file_lines path ~offset ~pieces ()
  | Some stop ->
      let line = join (String.sub chunk pos (stop + 1 - pos) :: pieces) in
      Seq.Cons (line, chunk_lines path ~offset chunk ~pos:(stop + 1) ~pieces:[])

let lines paths =
  Seq.concat_map
    (fun path -> file_lines path ~offset:0 ~pieces:[])
    (List.to_seq paths)
