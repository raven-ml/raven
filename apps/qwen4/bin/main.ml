(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Greedy decoding with Qwen4's text model: the tokens most likely to follow
   a prompt of token ids, one a line of standard output, compiled over
   [--devices]. *)

(* The most tokens a call feeds unless [--piece] says otherwise. A prompt goes
   in pieces of this many: a piece's n-gram rows, 4,096 tokens of Qwen4's 2,048
   values at float32, are the 32 MiB that one copy to a device takes without
   waiting. *)
let default_piece = 4096

let json_of_file path =
  let text = In_channel.with_open_bin path In_channel.input_all in
  match Jsont_bytesrw.decode_string Jsont.json text with
  | Ok j -> j
  | Error e -> failwith (path ^ ": " ^ e)

(* The configuration and weights of a checkpoint's directory, or of a Hub
   repository's safetensors files. *)
let checkpoint model =
  if Sys.file_exists model && Sys.is_directory model then
    let load file =
      Result.error_to_failure (Nx_io_unix.load file Nx_io.Safetensors.decode)
    in
    ( json_of_file (Filename.concat model "config.json"),
      Nx_io.Archive.union
        (List.map load (Kaun_hf.local_safetensors_files model)) )
  else (Kaun_hf.load_config model, Kaun_hf.load_safetensors model)

(* The GGUF file [file], local or of the Hub repository [repo], with its other
   parts when it is one of several. *)
let gguf ~repo file =
  if repo <> "" then Kaun_hf.load_gguf ~file repo
  else
    let load path =
      Result.error_to_failure (Nx_io_unix.load path Nx_io.Gguf.decode)
    in
    let g = load file in
    let names = Result.error_to_failure (Nx_io.Gguf.part_names file g) in
    Result.error_to_failure
      (Nx_io.Gguf.join
         (List.map (fun n -> if n = file then g else load n) names))

type dtype = Dtype : (float, 'b) Nx.dtype -> dtype

(* The dtype the checkpoint stores its embedding at. *)
let stored_dtype weights =
  let name = "model.language_model.embed_tokens.weight" in
  match Nx_io.Archive.find name weights with
  | None -> failwith (name ^ ": no entry in the checkpoint")
  | Some (Nx.P table) -> (
      match Nx.dtype table with
      | Nx.Dtype.Bfloat16 -> Dtype Nx.bfloat16
      | Nx.Dtype.Float32 -> Dtype Nx.float32
      | _ -> failwith (name ^ " is not a bfloat16 or float32 entry"))

let ids_of_string s =
  Array.of_list
    (List.map
       (fun i -> int_of_string (String.trim i))
       (String.split_on_char ',' s))

(* Decodes [count] tokens after [prompt] through [r], giving each to
   [on_token]. *)
let decode r shapes ~count ~on_token prompt =
  let e = Layer_loop.engine r in
  let s = Result.get_ok (Kaun_engine.admit e ~scope:"" prompt) in
  let greedy = Rune.jit' (Nx.argmax ~axis:1) in
  let t0 = Unix.gettimeofday () in
  let first = ref t0 in
  let rec go st n =
    match Kaun_engine.plan e shapes [ s ] with
    | None -> n
    | Some c ->
        let logits, st = Layer_loop.run r st c in
        if not (List.hd c.lanes).choice then go st n
        else begin
          let token = Int64.to_int (Nx.item [ 0 ] (greedy logits)) in
          if n = 0 then first := Unix.gettimeofday ();
          on_token token;
          if n + 1 = count then n + 1
          else begin
            Kaun_engine.push e s [| token |];
            go st (n + 1)
          end
        end
  in
  let n = go (Layer_loop.state r) 0 in
  let rate = float_of_int (n - 1) /. (Unix.gettimeofday () -. !first) in
  Printf.eprintf "prompt of %d tokens: %.2f s; %d tokens, %.1f a second\n"
    (Array.length prompt) (!first -. t0) n rate

(* The bytes of [p]'s arrays, a packed matrix's parts counted. *)
let size p =
  Nx.Ptree.fold
    (Nx.Ptree.instantiate (module Qwen4))
    (fun _ t n -> n + Nx.nbytes t)
    p 0

(* Greedy decoding of [count] tokens after [prompt] with the model [p] at [at],
   in calls of up to [piece] tokens. *)
let generate ~at ~count ~piece cfg dt p prompt =
  Printf.eprintf "weights on the devices: %.2f GB\n%!"
    (float_of_int (size p) /. 1e9);
  let n = Array.length prompt in
  let shapes =
    [
      { Kaun_engine.batch = 1; seq = min n piece; cells = 1 };
      { batch = 1; seq = 1; cells = 1 };
    ]
  in
  let r = Layer_loop.make ~at ~rows:1 ~width:(n + count) ~batch:1 cfg p dt in
  decode r shapes ~count prompt ~on_token:(fun t ->
      print_endline (string_of_int t))

let () =
  let model = ref "" and file = ref "" and devices = ref "cpu" in
  let ids = ref "" and count = ref 32 and piece = ref default_piece in
  Arg.parse
    [
      ( "--model",
        Arg.Set_string model,
        "A checkpoint's directory or a Hub repository of Qwen4's safetensors \
         weights, or with --gguf the Hub repository of the GGUF file" );
      ( "--gguf",
        Arg.Set_string file,
        "A GGUF file of Qwen4, or one of its parts, local or of the repository \
         --model names; the model computes at float32" );
      ( "--devices",
        Arg.Set_string devices,
        "Compile over these devices, as Rig_gpus.open_all names them (default \
         cpu)" );
      ( "--ids",
        Arg.Set_string ids,
        "The prompt's token ids, separated by commas" );
      ("--count", Arg.Set_int count, "Tokens to generate (default 32)");
      ( "--piece",
        Arg.Set_int piece,
        "The most tokens a call feeds (default 4096, whose n-gram rows a copy \
         takes without waiting)" );
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "main.exe (--model MODEL | --gguf FILE [--model REPO]) --ids IDS \
     [--devices LIST] [--count N] [--piece N]";
  if (!model = "" && !file = "") || !ids = "" then begin
    prerr_endline "main.exe: --model or --gguf, and --ids, are required";
    exit 2
  end;
  if !count < 1 || !piece < 1 then begin
    prerr_endline "main.exe: --count and --piece are at least 1";
    exit 2
  end;
  let prompt = ids_of_string !ids in
  let (module D) =
    Nx.devices (Result.error_to_failure (Rig_gpus.open_all !devices))
  in
  let generate cfg dt p =
    generate ~at:D.on ~count:!count ~piece:!piece cfg dt p prompt
  in
  if !file <> "" then begin
    let g = gguf ~repo:!model !file in
    let cfg = Config.of_gguf g in
    let p = Load.of_gguf ~placement:D.on cfg Nx.float32 g in
    generate cfg Nx.float32 p
  end
  else
    let config, weights = checkpoint !model in
    let cfg = Config.of_json config in
    let (Dtype dt) = stored_dtype weights in
    generate cfg dt (Load.of_safetensors ~placement:D.on cfg dt weights)
