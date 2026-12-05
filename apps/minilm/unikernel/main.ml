(* The minilm job: every line of the corpus, ranked by the cosine similarity of
   its embedding by the embedded checkpoint with that of the query, the first
   argument, and printed after its score. *)

external model :
  unit -> (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  = "minilm_model_bytes"

external config : unit -> string = "minilm_config_string"
external tokenizer : unit -> string = "minilm_tokenizer_string"
external corpus : unit -> string = "minilm_corpus_string"

(* all-MiniLM-L6-v2's token limit, max_seq_length in its
   sentence_bert_config.json. *)
let max_tokens = 256
let ok = function Ok v -> v | Error e -> failwith e

let () =
  let weights =
    ok
      (Nx_io.Safetensors.decode ~name:"model.safetensors"
         (Rig.Buffer.of_bigarray (model ())))
  in
  let entries =
    List.map
      (fun n -> (n, Option.get (Nx_io.Archive.find n weights)))
      (Nx_io.Archive.names weights)
  in
  let config = ok (Jsont_bytesrw.decode_string Jsont.json (config ())) in
  let tokenizer = ok (Brot.of_string (tokenizer ())) in
  let m = Minilm.Model.v ~config ~tokenizer ~max_tokens entries in
  let docs =
    String.split_on_char '\n' (corpus ())
    |> List.filter (fun l -> String.trim l <> "")
    |> Array.of_list
  in
  let index =
    Minilm.Index.of_rows (Minilm.Model.embed m (Array.to_list docs))
  in
  let q =
    Nx.reshape [| Minilm.Model.dim m |] (Minilm.Model.embed m [ Sys.argv.(1) ])
  in
  List.iter
    (fun (~id, ~score) -> Printf.printf "%.4f\t%s\n" score docs.(id))
    (Minilm.Index.search index ~k:(Array.length docs) q)
