(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The repository at a fixed commit, so that a cached file is the one
   fetched. *)
let repo = "sentence-transformers/all-MiniLM-L6-v2"
let revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

let files =
  [
    "config.json";
    "tokenizer.json";
    "sentence_bert_config.json";
    "model.safetensors";
  ]

let cached () =
  List.for_all
    (fun file ->
      Sys.file_exists (Kaun_hf.cache_path ~commit:revision ~file repo))
    files

let json ?offline file =
  let path = Kaun_hf.download_file ?offline ~revision ~file repo in
  let text = In_channel.with_open_bin path In_channel.input_all in
  match Jsont_bytesrw.decode_string Jsont.json text with
  | Ok j -> j
  | Error e -> failwith (path ^ ": " ^ e)

(* sentence-transformers' token limit, max_seq_length. *)
let max_tokens ?offline () =
  let fail why = failwith ("sentence_bert_config.json: " ^ why) in
  match json ?offline "sentence_bert_config.json" with
  | Jsont.Object (mems, _) -> (
      match Jsont.Json.find_mem "max_seq_length" mems with
      | Some (_, Jsont.Number (n, _)) when Float.is_integer n -> int_of_float n
      | _ -> fail "no integer max_seq_length")
  | _ -> fail "not an object"

let model ?offline () =
  let config = json ?offline "config.json" in
  let tokenizer =
    let path =
      Kaun_hf.download_file ?offline ~revision ~file:"tokenizer.json" repo
    in
    match Brot_unix.from_file path with
    | Ok t -> t
    | Error e -> failwith (path ^ ": " ^ e)
  in
  let weights = Kaun_hf.load_safetensors ?offline ~revision repo in
  let entries =
    List.map
      (fun n -> (n, Option.get (Nx_io.Archive.find n weights)))
      (Nx_io.Archive.names weights)
  in
  Minilm.Model.v ~config ~tokenizer ~max_tokens:(max_tokens ?offline ()) entries
