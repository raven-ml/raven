(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Text generation with pretrained Llama 3.2 1B.

   Downloads the weights and tokenizer from an ungated HuggingFace mirror (about
   2.5 GB, cached afterwards) and samples a continuation of a prompt through
   key-value caches. [--devices LIST] places the model on a device, the host by
   default, tensor-parallel over several, and compiles the decode step for them
   with [Rune.jit], which is how a GPU computes; [--eager] decodes eagerly on
   the host instead. [--temperature 0] decodes greedily. Over several devices,
   software devices ([cpu:k]) among them, the step compiles as over one.

   [--gguf FILE] reads the configuration and the weights from a GGUF checkpoint
   instead, quantised or not, decoded at float32 unless [--dtype] says
   otherwise; the tokenizer still comes from [--repo], which must be the
   checkpoint's model: [--gguf tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --repo
   TinyLlama/TinyLlama-1.1B-Chat-v1.0]. *)

open Kaun

(* Tensor parallelism over the set [s]: the projections into the heads and the
   hidden features split by columns, those out of them by rows, the caches on
   their kv-heads, and the rest a copy on each device. On one device every leaf
   is whole there. *)
let parallel s role ~axis =
  match role with
  | Llama.Whole -> Nx.Placement.on s
  | Column | Row | Kv_heads -> Nx.Placement.split ~axis s

(* The sampling parameters are tensors, so a compiled step reads them as
   arguments: a captured temperature would be frozen into its program. *)
type 'd sampling = {
  temperature : 'd Nx.float32_t;
  k : 'd Nx.int64_t;
  p : 'd Nx.float32_t;
}

let walk_sampling c s =
  let open Nx.Ptree.Walk in
  let temperature = field c "temperature" tensor s.temperature in
  let k = field c "k" tensor s.k in
  let p = field c "p" tensor s.p in
  { temperature; k; p }

(* A call's inputs, as [Kaun_engine.call] makes them for the one store: its run
   number and the table cells it sets, then where its tokens sit. *)
type 'd input = {
  number : 'd Nx.int64_t;
  cells : 'd Nx.int64_t;
  ids : 'd Nx.int64_t;
  pos : 'd Nx.int64_t;
  row : 'd Nx.int64_t;
  writes : 'd Nx.int64_t;
}

let walk_input c x =
  let open Nx.Ptree.Walk in
  let number = field c "number" tensor x.number in
  let cells = field c "cells" tensor x.cells in
  let ids = field c "ids" tensor x.ids in
  let pos = field c "pos" tensor x.pos in
  let row = field c "row" tensor x.row in
  { number; cells; ids; pos; row; writes = field c "writes" tensor x.writes }

(* [bucket n] is the least power of two at or above [n]. *)
let bucket n =
  let rec up w = if w >= n then w else up (2 * w) in
  up 1

(* One step function serves the whole generation: it reads a call's inputs, the
   key and the sampling parameters, is given the books and the caches, donated,
   and returns the next token, the next key, and the books and caches written.
   [Kaun_engine] keeps the sequence's slots and builds each call: the slot each
   token writes, and the edits of the table's cells, which the step applies to
   the books on the device ([Kaun_engine.apply]) before it makes the index. The
   inputs enter as tensors, so a program [Rune.jit] compiles serves every
   position of one shape. The caches, the books, the key and the sampling
   parameters are made where the parameters are, [placement] placing each as
   [Llama.of_hf] did.

   Two shapes compile: the prefill's, the prompt padded on the left to a power
   of two, and a decode step's. Every call reads the table at one width, the
   decode's length: a call's attention stops at each lane's length. *)
let generate (type b d) ~jit
    ~(placement : Llama.role -> axis:int -> d Nx.Placement.t) cfg
    (params : ((float, b, d) Nx.t, d) Llama.params) (dt : (float, b) Nx.dtype)
    ~temperature ~top_k ~top_p ~seed ~max_tokens prompt =
  let whole = placement Whole ~axis:0 in
  let greedy = temperature <= 0.0 in
  let step x key sampling (books, caches) =
    let tables, last = Kaun_engine.apply books x.number [ x.cells ] in
    let seq = Nx.dim 1 x.ids in
    let store = Cache_index.Any (List.hd caches).Attention.Cache.store in
    let index, tables =
      Cache_index.make ~row:x.row ~pos:x.pos
        [ (store, List.hd tables, x.writes) ]
    in
    let h, caches = Llama.cached cfg params caches index x.ids in
    (* The last position's logits, at float32 for the masks and the draw. *)
    let logits =
      Nx.cast Nx.float32
        (Llama.logits cfg params (Nx.slice [ A; I (seq - 1) ] h))
    in
    let keys = Nx.Rng.split key in
    let next =
      if greedy then Nx.argmax ~axis:1 logits
      else
        Nx.Rng.categorical ~key:keys.(1)
          (Fn.keep_top_p ~p:sampling.p
             (Fn.keep_top_k ~k:sampling.k
                (Nx.div logits (Nx.reshape [| 1; 1 |] sampling.temperature))))
    in
    ((next, keys.(0)), ((tables, last), caches))
  in
  let state =
    Nx.Ptree.(
      pair (pair (list tensor) tensor) (instantiate (module Llama.State)))
  in
  let step =
    if not jit then step
    else
      let compiled =
        Rune.jit
          Nx.Ptree.(
            v walk_input @-> Nx.Rng.ptree @-> v walk_sampling @-> state
            @-> returns (pair (pair tensor Nx.Rng.ptree) state))
          step
      in
      fun x key s st -> compiled x key s (Nx.Ptree.donate state st)
  in
  let n0 = Array.length prompt in
  let context = n0 + max_tokens in
  let most = Rope.context cfg.Llama.rope in
  if context > most then
    invalid_arg
      (Printf.sprintf
         "generate: %d tokens of prompt and output exceed the rotation's \
          context %d"
         context most);
  let caches =
    Llama.state cfg dt
      (Cache_index.room ~cut:placement whole (Counts (fun _ -> context)))
  in
  (* The engine of one row and the caches' one store, a slot for each position
     of the decode. A slot's bytes matter only to [Kaun_engine.sizes]. *)
  let (Cache_index.Positions { reach; every; context = c }) =
    (List.hd caches).Attention.Cache.store
  in
  let e =
    Kaun_engine.make ~rows:1 ~width:context
      [
        (Kaun_engine.Positions { reach; every; context = c; bytes = 1 }, context);
      ]
  in
  let s =
    Result.get_ok
      (Kaun_engine.admit e ~scope:"" (Array.map Int64.to_int prompt))
  in
  let sampling =
    {
      temperature = Nx.scalar_at whole Nx.float32 (Float.max temperature 1e-6);
      k = Nx.scalar_at whole Nx.int64 (Int64.of_int top_k);
      p = Nx.scalar_at whole Nx.float32 top_p;
    }
  in
  let state =
    ref
      (Nx.Rng.place whole (Nx.Rng.key seed), (Kaun_engine.books e whole, caches))
  in
  (* Feeds the sequence's due tokens in a call of [seq] tokens and appends the
     token chosen after them. The slots hold the whole decode and nothing joins
     or frees a slot, so a call carries no edit a fix would set. *)
  let cells = 1 in
  let feed seq =
    match Kaun_engine.call e { Kaun_engine.batch = 1; seq; cells } [ s ] with
    | Error _ -> failwith "generate: the slots hold every position"
    | Ok c ->
        if c.fixes <> [] then failwith "generate: a call of one row has no fix";
        let dev t = Nx.place whole t in
        let x =
          {
            number = Nx.scalar_at whole Nx.int64 (Int64.of_int c.number);
            cells = dev (List.hd c.edits);
            ids = dev c.ids;
            pos = dev c.pos;
            row = dev c.row;
            writes = dev (List.hd c.writes);
          }
        in
        let key, st = !state in
        let (token, key), st = step x key sampling st in
        state := (key, st);
        (* Reading the token waits for the step. *)
        let token = Nx.item [ 0 ] token in
        Kaun_engine.push e s [| Int64.to_int token |];
        token
  in
  let out = Array.make max_tokens 0L in
  if max_tokens > 0 then out.(0) <- feed (bucket n0);
  (* The first decode step compiles under [--devices]: the rate counts the steps
     after it. *)
  let steps = ref 0 and stepping = ref 0. in
  for n = 1 to max_tokens - 1 do
    let t0 = Unix.gettimeofday () in
    out.(n) <- feed 1;
    if n > 1 then begin
      incr steps;
      stepping := !stepping +. (Unix.gettimeofday () -. t0)
    end
  done;
  if !steps > 0 then
    Printf.printf "%.2f tok/s\n%!" (float_of_int !steps /. !stepping);
  out

(* Where the configuration and the weights come from. *)
type checkpoint = Hf of Nx.host Nx_io.Archive.t | Gguf of Nx_io.Gguf.t

let load_tokenizer repo =
  let path = Kaun_hf.download_file ~file:"tokenizer.json" repo in
  match Brot_unix.from_file path with
  | Ok t -> t
  | Error e -> failwith ("tokenizer: " ^ e)

let () =
  let prompt = ref "The capital of France is" in
  let count = ref 24 and devices = ref "cpu" and eager = ref false in
  let dtype = ref "" and temperature = ref 0.7 and seed = ref 0 in
  let top_k = ref 50 and top_p = ref 0.9 in
  let repo = ref Llama.default_repo and gguf = ref "" in
  Arg.parse
    [
      ("--prompt", Arg.Set_string prompt, "Text to continue");
      ("--count", Arg.Set_int count, "Number of tokens to generate");
      ( "--devices",
        Arg.Set_string devices,
        "Compile the decode step over these devices, tensor-parallel over \
         several: a device (cpu, the default, or METAL) or a comma-separated \
         list (CPU:1,CPU:2,CPU:3,CPU:4)" );
      ("--eager", Arg.Set eager, "Compute eagerly, on the host");
      ( "--dtype",
        Arg.Set_string dtype,
        "float32, float16 or bfloat16 (default: the weights' own)" );
      ("--temperature", Arg.Set_float temperature, "0 decodes greedily");
      ("--top-k", Arg.Set_int top_k, "Keep the k most likely tokens");
      ("--top-p", Arg.Set_float top_p, "Keep the smallest set reaching mass p");
      ("--seed", Arg.Set_int seed, "Sampling seed");
      ( "--repo",
        Arg.Set_string repo,
        "HuggingFace repository of the model and its tokenizer (default: Llama \
         3.2 1B)" );
      ("--gguf", Arg.Set_string gguf, "Read the model from this GGUF file");
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "llama [--prompt P] [--count N] [--devices LIST] [--eager] [--dtype DT] \
     [--repo R] [--gguf FILE]";
  if !count < 0 then begin
    prerr_endline "llama: --count must not be negative";
    exit 2
  end;
  let checkpoint =
    if !gguf = "" then Hf (Kaun_hf.load_safetensors !repo)
    else
      Gguf (Nx_io_unix.load !gguf Nx_io.Gguf.decode |> Result.error_to_failure)
  in
  let cfg =
    match checkpoint with
    | Hf _ -> Llama.config_of_json (Kaun_hf.load_config !repo)
    | Gguf g -> Llama.config_of_gguf g
  in
  let tokenizer = load_tokenizer !repo in
  (* The tokenizer opens the ids with the begin-of-text token the model was
     trained to start from. *)
  let ids = Array.map Int64.of_int (Brot.encode_ids tokenizer !prompt) in
  (* At the weights' own dtype the import casts nothing, and float32 holds a
     quantised file's decoded values exactly. *)
  let (Llama.Dtype dt) =
    match (!dtype, checkpoint) with
    | "", Hf weights -> Llama.stored_dtype weights
    | "", Gguf _ -> Llama.Dtype Nx.float32
    | d, _ -> Llama.dtype_of_string d
  in
  let run ~jit placement =
    let cfg = Llama.place_config (placement Llama.Whole ~axis:0) cfg in
    let params =
      match checkpoint with
      | Hf weights -> Llama.of_hf ~placement cfg dt weights
      | Gguf g -> Llama.of_gguf ~placement cfg dt g
    in
    generate ~jit ~placement cfg params dt ~temperature:!temperature
      ~top_k:!top_k ~top_p:!top_p ~seed:!seed ~max_tokens:!count ids
  in
  let toks =
    let (module D) =
      Nx.devices (Result.error_to_failure (Rig_gpus.open_all !devices))
    in
    run ~jit:(not !eager) (parallel D.v)
  in
  (* The prompt's tokens decode with the continuation: a SentencePiece tokenizer
     drops the space that opens the text it decodes, so the continuation decoded
     alone would lose its first space. *)
  print_endline
    (Brot.decode tokenizer ~skip_special_tokens:true
       (Array.map Int64.to_int (Array.append ids toks)))
