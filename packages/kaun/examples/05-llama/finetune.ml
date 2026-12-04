(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Fine-tuning Llama with low-rank adapters, on the host.

   Without [--repo] or [--dir], the model is a tiny random Llama over byte
   tokens, written first as a sharded checkpoint of two files to a temporary
   directory, so the whole program runs without the network. With [--repo R] it
   is R's checkpoint and tokenizer, downloaded and cached (Llama 3.2 1B is about
   2.5 GB), and with [--dir D] the checkpoint, configuration and tokenizer in
   the directory D.

   The program trains adapters of the token table and of each block's
   projections on a text ([--text FILE], a paragraph of its own by default),
   [--steps] compiled AdamW steps, and prints each step's loss. [--save FILE]
   writes the adapters and the optimizer's state, which [--resume FILE] reads
   back: a resumed run takes the same batches and computes the same numbers as
   one that never stopped. [--peft-in DIR] starts from a PEFT directory's
   adapters, [--peft-out DIR] writes the trained adapters as one, and [--merged
   DIR] writes the checkpoint's files with the adapters merged into their
   weights, beside a copy of its configuration, index and tokenizer, then checks
   the merged model's logits against the adapted model's. [--dir DIR] reads the
   merged checkpoint. *)

module Peft = Kaun_hf.Peft

let default_text =
  "The adapters of a matrix are two small factors whose product is added to \
   it. Training them leaves the matrix as it is, and a model of many matrices \
   learns a new task from few parameters. Once trained, the product is merged \
   into the matrix, and the model computes as before at no extra cost."

let host _ ~axis:_ = Nx.Host.on
let index_file = "model.safetensors.index.json"

(* A tiny tied Llama over bytes. *)
let tiny : Nx.host Llama.config =
  {
    vocab_size = 256;
    dim = 64;
    n_layers = 2;
    n_heads = 4;
    n_kv_heads = 2;
    head_dim = 16;
    hidden_dim = 128;
    norm_eps = 1e-5;
    rope = Kaun.Rope.make ~head_dim:16 ~context:128 ();
    tied = true;
  }

let json_file path v =
  match Jsont_bytesrw.encode_string Jsont.json v with
  | Ok s ->
      Out_channel.with_open_bin path (fun oc -> Out_channel.output_string oc s)
  | Error e -> failwith e

(* The tiny model's checkpoint in [dir]: its first block in one file, the rest
   in another, and the index that names each entry's file, as a sharded
   HuggingFace checkpoint lays them. Each matrix is drawn from a normal of
   deviation 0.02, each norm is ones. *)
let tiny_checkpoint dir =
  let zero = Llama.to_hf (Llama.make ~key:(Nx.Rng.key 0) tiny) in
  let draw i name =
    let (Nx.P x) = Option.get (Nx_io.Archive.find name zero) in
    let shape = Nx.shape x in
    if Array.length shape = 1 then (name, Nx.P x)
    else
      let key = Nx.Rng.fold_in (Nx.Rng.key 1) i in
      (name, Nx.P (Nx.mul_s (Nx.Rng.normal ~key Nx.float32 shape) 0.02))
  in
  let entries = List.mapi draw (Nx_io.Archive.names zero) in
  let first (name, _) = String.starts_with ~prefix:"model.layers.0." name in
  let one, two = List.partition first entries in
  let shards =
    [
      ("model-00001-of-00002.safetensors", one);
      ("model-00002-of-00002.safetensors", two);
    ]
  in
  let write (file, entries) =
    Nx_io_unix.save (Filename.concat dir file)
      (Nx_io.Safetensors.encode
         ~metadata:[ ("format", "pt") ]
         (Nx_io.Archive.of_list entries))
    |> Result.error_to_failure
  in
  List.iter write shards;
  let names (file, entries) =
    List.map (fun (n, _) -> Jsont.Json.(mem (name n) (string file))) entries
  in
  json_file
    (Filename.concat dir index_file)
    Jsont.Json.(
      object'
        [
          mem (name "metadata") (object' []);
          mem (name "weight_map") (object' (List.concat_map names shards));
        ])

let tokenizer path =
  match Brot_unix.from_file path with
  | Ok t -> fun s -> Brot.encode_ids t s
  | Error e -> failwith ("tokenizer: " ^ e)

let tokenizer_file = "tokenizer.json"

(* The other files of the checkpoint in [dir] that a merged checkpoint keeps, so
   that [--dir] reads it as it reads [dir]. *)
let others dir =
  List.filter Sys.file_exists
    (List.map (Filename.concat dir)
       [ "config.json"; index_file; tokenizer_file ])

(* The model's configuration, its checkpoint's files, the other files a merged
   checkpoint keeps, and a tokenizer. The tiny checkpoint's directory is removed
   when the program exits. *)
let source ~repo ~dir =
  if repo <> "" then
    let file f = Kaun_hf.download_file ~file:f repo in
    let names = Kaun_hf.safetensors_files repo in
    let others =
      "config.json" :: tokenizer_file
      :: (if names = [ "model.safetensors" ] then [] else [ index_file ])
    in
    ( Llama.config_of_json (Kaun_hf.load_config repo),
      List.map file names,
      List.map file others,
      tokenizer (file tokenizer_file) )
  else if dir <> "" then
    let config =
      In_channel.with_open_bin
        (Filename.concat dir "config.json")
        In_channel.input_all
      |> Jsont_bytesrw.decode_string Jsont.json
      |> Result.fold ~ok:Fun.id ~error:failwith
    in
    ( Llama.config_of_json config,
      Kaun_hf.local_safetensors_files dir,
      others dir,
      tokenizer (Filename.concat dir tokenizer_file) )
  else begin
    let dir = Filename.temp_dir "llama-lora" "" in
    at_exit (fun () ->
        Array.iter
          (fun f -> Sys.remove (Filename.concat dir f))
          (Sys.readdir dir);
        Sys.rmdir dir);
    tiny_checkpoint dir;
    let bytes s = Array.init (String.length s) (fun i -> Char.code s.[i]) in
    (tiny, Kaun_hf.local_safetensors_files dir, others dir, bytes)
  end

(* Batch [k]'s inputs and labels: [batch] windows of [seq] tokens, the labels
   one token on, taken in turn around the text. *)
let batch tokens ~batch ~seq k =
  let n = Array.length tokens - seq - 1 in
  if n <= 0 then failwith "finetune: the text is shorter than a window";
  let window j off =
    let start = (((k * batch) + j) * seq mod n) + off in
    Array.init seq (fun i -> Int64.of_int tokens.(start + i))
  in
  let rows off = Array.concat (List.init batch (fun j -> window j off)) in
  let ids off = Nx.create Nx.int64 [| batch; seq |] (rows off) in
  (ids 0, ids 1)

(* [src]'s bytes in a file of [dir], written beside it and renamed over it, so a
   copy that fails leaves no torn file. *)
let copy src dir =
  let data = In_channel.with_open_bin src In_channel.input_all in
  let name = Filename.basename src in
  let tmp, oc =
    Filename.open_temp_file ~mode:[ Open_binary ] ~perms:0o666 ~temp_dir:dir
      ("." ^ name ^ ".")
      ".tmp"
  in
  try
    Fun.protect
      ~finally:(fun () -> close_out_noerr oc)
      (fun () ->
        output_string oc data;
        close_out oc);
    Sys.rename tmp (Filename.concat dir name)
  with e ->
    (try Sys.remove tmp with Sys_error _ -> ());
    raise e

let max_abs x = Nx.item [] (Nx.max (Nx.abs x))

(* How far the merged model's logits may lie from the adapted model's, as a
   share of the largest logit. Merging rounds each adapted weight into the
   model's dtype once more than the adapted model's reads do, which moves a
   logit by some of that dtype's roundings at each layer. A merge of other
   weights, as a table the adapters were not trained on, moves the logits by
   their own size. *)
let merged_bound (type b) (dt : (float, b) Nx.dtype) =
  match dt with Nx.Dtype.Float64 | Float32 -> 1e-4 | _ -> 5e-2

let run (type b) (dt : (float, b) Nx.dtype) ~cfg ~files ~others ~tokens ~repo
    ~steps ~rank ~alpha ~lr ~seq ~text_batch ~resume ~save ~peft_in ~peft_out
    ~merged =
  let weights =
    Nx_io.Archive.union
      (List.map
         (fun f ->
           Nx_io_unix.load f Nx_io.Safetensors.decode |> Result.error_to_failure)
         files)
  in
  let peft = Option.map (Peft.load Nx.float32) peft_in in
  (* A PEFT directory may carry base parameters, which the model reads in place
     of the checkpoint's. *)
  let weights =
    match peft with None -> weights | Some t -> Peft.with_base t weights
  in
  let model : ((float, b, Nx.host) Nx.t, Nx.host) Llama.params =
    Llama.of_hf ~placement:host cfg dt weights
  in
  let targets = Llama.targets cfg in
  (* The record the trained adapters are written with: the PEFT directory's,
     whose base and origin they keep, or a fresh one. *)
  let file, adapters =
    match peft with
    | Some t -> (t, Peft.to_adapters (module Llama.Params) ~targets t model)
    | None ->
        ( {
            (Peft.empty ~scale:(Kaun.Lora.Alpha alpha)) with
            base_model = (if repo = "" then None else Some repo);
          },
          Llama_lora.init ~key:(Nx.Rng.key 2) ~rank model )
  in
  let scale = file.scale in
  let state = Llama_lora.start adapters in
  let state =
    match resume with
    | None -> state
    | Some path -> Llama_lora.load path ~like:state
  in
  let step = Llama_lora.step cfg ~scale ~lr model in
  (* The optimizer's counter says which batch comes next. *)
  let first = Int32.to_int (Nx.item [] (snd state).step) in
  let state = ref state in
  for k = first to first + steps - 1 do
    let ids, labels = batch tokens ~batch:text_batch ~seq k in
    let s, loss = step !state ids labels in
    state := s;
    Printf.printf "step %d: loss %.4f\n%!" (k + 1) (Nx.item [] loss)
  done;
  Option.iter (fun path -> Llama_lora.save path !state) save;
  let adapters = fst !state in
  let t = Peft.of_adapters (module Llama.Params) ~targets file adapters in
  Option.iter (fun dir -> Peft.save dir t) peft_out;
  Option.iter
    (fun dir ->
      Peft.merge_files (module Llama.Params) ~targets t adapters files dir;
      List.iter (fun f -> copy f dir) others;
      let merged =
        Llama.of_hf ~placement:host cfg dt
          (Nx_io.Archive.union
             (List.map
                (fun f ->
                  Nx_io_unix.load f Nx_io.Safetensors.decode
                  |> Result.error_to_failure)
                (Kaun_hf.local_safetensors_files dir)))
      in
      let adapted =
        Kaun.Lora.adapted (module Llama.Params) ~scale model adapters
      in
      let ids, _ = batch tokens ~batch:1 ~seq 0 in
      let logits p =
        Nx.cast Nx.float32 (Llama.logits cfg p (Llama.hidden cfg p ids))
      in
      let want = logits adapted in
      let gap = max_abs (Nx.sub (logits merged) want) in
      let bound = merged_bound dt *. max_abs want in
      if not (gap <= bound) then begin
        Printf.eprintf
          "finetune: the merged model's logits lie %g from the adapted \
           model's, past %g\n"
          gap bound;
        exit 1
      end;
      Printf.printf "merged into %s: logits within %g of the adapted model's\n"
        dir gap)
    merged

let () =
  let repo = ref "" and dir = ref "" and text = ref "" in
  let steps = ref 20 and rank = ref 8 and alpha = ref 16. and lr = ref 1e-3 in
  let seq = ref 32 and text_batch = ref 4 and dtype = ref "" in
  let resume = ref "" and save = ref "" in
  let peft_in = ref "" and peft_out = ref "" and merged = ref "" in
  Arg.parse
    [
      ( "--repo",
        Arg.Set_string repo,
        "HuggingFace repository of the model (default: a tiny random model)" );
      ( "--dir",
        Arg.Set_string dir,
        "Directory of the model's checkpoint, config.json and tokenizer.json" );
      ("--text", Arg.Set_string text, "File of the text to train on");
      ("--steps", Arg.Set_int steps, "Number of training steps");
      ("--rank", Arg.Set_int rank, "Rank of each adapter");
      ("--alpha", Arg.Set_float alpha, "Multiplier alpha / rank");
      ("--lr", Arg.Set_float lr, "Learning rate");
      ("--seq", Arg.Set_int seq, "Tokens a window");
      ("--batch", Arg.Set_int text_batch, "Windows a step");
      ( "--dtype",
        Arg.Set_string dtype,
        "float32, float16 or bfloat16 (default: the weights' own)" );
      ("--resume", Arg.Set_string resume, "Resume from a saved state");
      ("--save", Arg.Set_string save, "Save the state after training");
      ("--peft-in", Arg.Set_string peft_in, "Start from a PEFT directory");
      ("--peft-out", Arg.Set_string peft_out, "Write a PEFT directory");
      ("--merged", Arg.Set_string merged, "Write the merged checkpoint");
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "finetune [--repo R | --dir D] [--text FILE] [--steps N] [--save FILE] \
     [--resume FILE] [--peft-in DIR] [--peft-out DIR] [--merged DIR]";
  let cfg, files, others, tokenize = source ~repo:!repo ~dir:!dir in
  let text =
    if !text = "" then default_text
    else In_channel.with_open_bin !text In_channel.input_all
  in
  let opt s = if s = "" then None else Some s in
  let (Llama.Dtype dt) =
    if !dtype <> "" then Llama.dtype_of_string !dtype
    else if !repo = "" && !dir = "" then Llama.Dtype Nx.float32
    else
      Llama.stored_dtype
        (Nx_io.Archive.union
           (List.map
              (fun f ->
                Nx_io_unix.load f Nx_io.Safetensors.decode
                |> Result.error_to_failure)
              files))
  in
  run dt ~cfg ~files ~others ~tokens:(tokenize text) ~repo:!repo ~steps:!steps
    ~rank:!rank ~alpha:!alpha ~lr:!lr ~seq:!seq ~text_batch:!text_batch
    ~resume:(opt !resume) ~save:(opt !save) ~peft_in:(opt !peft_in)
    ~peft_out:(opt !peft_out) ~merged:(opt !merged)
