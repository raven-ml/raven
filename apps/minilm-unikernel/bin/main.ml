(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* minilm-unikernel embed TEXT... prints each text's embedding by
   all-MiniLM-L6-v2 on a line, its floats separated by spaces. minilm-unikernel
   search --corpus FILE QUERY prints the lines of FILE closest in meaning to
   QUERY, one per line after its score. The checkpoint is fetched on first use
   (Minilm_unikernel_hub). It runs on the host, the reference the unikernel is
   checked against. *)

open Minilm_unikernel

(* The program's name in its messages, the same wherever it runs. *)
let name = "minilm-unikernel"

let usage =
  String.concat "\n"
    [
      "Usage:";
      "  " ^ name ^ " embed TEXT...";
      "  " ^ name ^ " search --corpus FILE [-k N] QUERY";
      "Options:";
    ]

(* Texts embedded per call of Model.embed, which bounds its memory. *)
let batch = 32

(* [texts] embedded [batch] at a time, as one value. *)
let embed m texts =
  let texts = Array.of_list texts in
  let n = Array.length texts in
  let part j =
    let start = j * batch in
    Model.embed m
      (Array.to_list (Array.sub texts start (min batch (n - start))))
  in
  if n = 0 then Model.embed m []
  else Nx.concatenate ~axis:0 (List.init ((n + batch - 1) / batch) part)

let print_embeddings m texts =
  let e = Nx.to_array (embed m texts) in
  let dim = Model.dim m in
  List.iteri
    (fun i _ ->
      let row = Array.sub e (i * dim) dim in
      print_endline
        (String.concat " "
           (Array.to_list (Array.map (Printf.sprintf "%.9g") row))))
    texts

(* A corpus file's lines that hold more than spaces. *)
let lines file =
  In_channel.with_open_bin file In_channel.input_lines
  |> List.filter (fun l -> String.trim l <> "")

let search m ~corpus ~k query =
  let docs = Array.of_list (lines corpus) in
  let index = Index.of_rows (embed m (Array.to_list docs)) in
  let q = Nx.reshape [| Model.dim m |] (Model.embed m [ query ]) in
  List.iter
    (fun (~id, ~score) -> Printf.printf "%.4f\t%s\n" score docs.(id))
    (Index.search index ~k q)

let parse args specs =
  let anon = ref [] in
  let argv = Array.of_list (name :: args) in
  (try
     Arg.parse_argv argv (Arg.align specs) (fun a -> anon := a :: !anon) usage
   with
  | Arg.Help m ->
      print_string m;
      exit 0
  | Arg.Bad m ->
      prerr_string m;
      exit 2);
  List.rev !anon

let fail_usage what =
  prerr_string (name ^ ": " ^ what ^ "\n" ^ Arg.usage_string [] usage);
  exit 2

let () =
  match List.tl (Array.to_list Sys.argv) with
  | "embed" :: args -> (
      match parse args [] with
      | [] -> fail_usage "embed needs a text"
      | texts -> print_embeddings (Minilm_unikernel_hub.model ()) texts)
  | "search" :: args -> (
      let corpus = ref "" and k = ref 5 in
      let specs =
        [
          ( "--corpus",
            Arg.Set_string corpus,
            "FILE the texts searched, one per line" );
          ("-k", Arg.Set_int k, "N the number of lines printed (5)");
        ]
      in
      match parse args specs with
      | [ query ] ->
          if !corpus = "" then fail_usage "search needs --corpus FILE";
          if !k < 0 then fail_usage "-k must not be negative";
          search (Minilm_unikernel_hub.model ()) ~corpus:!corpus ~k:!k query
      | _ -> fail_usage "search needs one query")
  | [ ("-help" | "--help") ] -> print_string (Arg.usage_string [] usage)
  | _ -> fail_usage "embed or search expected"
