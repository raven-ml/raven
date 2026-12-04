(* The minilm job: the query, its first argument, and each line of the corpus,
   printed with their token ids by the embedded tokenizer. *)

external tokenizer : unit -> string = "minilm_tokenizer_string"
external corpus : unit -> string = "minilm_corpus_string"

let print t text =
  let ids = Array.to_list (Array.map string_of_int (Brot.encode_ids t text)) in
  Printf.printf "%S: %s\n" text (String.concat " " ids)

let () =
  let t =
    match Brot.of_string (tokenizer ()) with Ok t -> t | Error e -> failwith e
  in
  print t Sys.argv.(1);
  String.split_on_char '\n' (corpus ())
  |> List.filter (fun l -> String.trim l <> "")
  |> List.iter (print t)
(* Embedding and search go here, once nx.io loads safetensors from bytes. *)
