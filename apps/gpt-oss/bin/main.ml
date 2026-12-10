(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Chat with gpt-oss: a harmony conversation decoded greedily through
   key-value caches, compiled over [--devices], or eagerly with [--eager]. *)

open Kaun

(* The most likely next token after [ids] at the positions [pos], and the caches
   with their keys and values written. With [jit] the whole model is one
   program. *)
let greedy ~jit at room cfg p =
  let step caches pos ids =
    let index = Cache_index.lanes room pos in
    let h, caches = Gpt_oss.cached cfg p caches index ids in
    let last = Nx.slice [ A; I (Nx.dim 1 h - 1) ] h in
    (Nx.argmax ~axis:1 (Gpt_oss.logits cfg p last), caches)
  in
  let caches = Nx.Ptree.instantiate (module Gpt_oss.State) in
  let run =
    if not jit then step
    else
      Rune.jit
        Nx.Ptree.(caches @-> tensor @-> tensor @-> returns (pair tensor caches))
        step
  in
  fun cs pos ids ->
    run (Nx.Ptree.donate caches cs) (Nx.place at pos) (Nx.place at ids)

(* Decodes [prompt] and up to [count] tokens after it, giving each to
   [on_token] until it says to stop. *)
let decode step caches ~count ~on_token prompt =
  let n0 = Array.length prompt in
  let next caches p ids =
    let n = Array.length ids in
    let pos = Nx.init Nx.int64 [| 1; n |] (fun i -> Int64.of_int (p + i.(1))) in
    let token, caches = step caches pos (Nx.create Nx.int64 [| 1; n |] ids) in
    (Nx.item [ 0 ] token, caches)
  in
  let t0 = Unix.gettimeofday () in
  let token, caches = next caches 0 prompt in
  let t1 = Unix.gettimeofday () in
  let rec go n token caches =
    if on_token token || n = count then n
    else
      let token, caches = next caches (n0 + n - 1) [| token |] in
      go (n + 1) token caches
  in
  let n = go 1 token caches in
  let rate = float_of_int (n - 1) /. (Unix.gettimeofday () -. t1) in
  Printf.eprintf "\nprefill of %d tokens: %.2f s; %d tokens, %.1f a second\n"
    n0 (t1 -. t0) n rate

(* Prints the answer on standard output and, if [show_analysis], everything else
   the assistant writes on standard error, each channel on its own lines. Says
   whether the assistant ended its turn. *)
let printer harmony ~show_analysis =
  let parser = ref (Harmony.parser harmony) and last = ref Harmony.Final in
  fun token ->
    let p, text = Harmony.feed !parser (Int64.to_int token) in
    parser := p;
    Option.iter
      (fun (channel, text) ->
        let oc = if channel = Harmony.Final then stdout else stderr in
        if channel <> !last && !last <> Harmony.Final && show_analysis then
          prerr_newline ();
        last := channel;
        if channel = Harmony.Final || show_analysis then begin
          output_string oc text;
          flush oc
        end)
      text;
    Harmony.stopped p

let () =
  let repo = ref "tiny-random/gpt-oss-mxfp4" and devices = ref "cpu" in
  let revision = ref "main" in
  let eager = ref false in
  let prompt = ref "What is the capital of France?" and count = ref 256 in
  let show_analysis = ref false in
  Arg.parse
    [
      ( "--repo",
        Arg.Set_string repo,
        "A gpt-oss repository (default tiny-random/gpt-oss-mxfp4)" );
      ( "--revision",
        Arg.Set_string revision,
        "Its branch, tag or commit (default main), a name resolved to its \
         commit on first use" );
      ( "--devices",
        Arg.Set_string devices,
        "Compile over these devices, expert-parallel over several, as \
         Rig_gpus.open_all names them: a device (cpu, the default, or cuda) \
         or a comma-separated list (CPU:1,CPU:2)" );
      ( "--eager",
        Arg.Set eager,
        "Compute eagerly, not compiled: on the host, whose set has kernels" );
      ("--prompt", Arg.Set_string prompt, "What the user says");
      ("--count", Arg.Set_int count, "Most tokens to generate (default 256)");
      ( "--show-analysis",
        Arg.Set show_analysis,
        "Print the model's reasoning on standard error" );
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "main.exe [--repo REPO] [--revision REV] [--devices LIST] [--eager] \
     [--prompt TEXT] [--count N] [--show-analysis]";
  let cfg =
    Gpt_oss.config_of_json (Kaun_hf.load_config ~revision:!revision !repo)
  in
  let weights = Kaun_hf.load_safetensors ~revision:!revision !repo in
  let harmony =
    Harmony.of_file
      (Kaun_hf.download_file ~revision:!revision ~file:"tokenizer.json" !repo)
  in
  let ids = Harmony.render harmony !prompt in
  let on_token = printer harmony ~show_analysis:!show_analysis in
  (* At the weights' own dtype the import casts nothing. *)
  let (Gpt_oss.Dtype dt) = Gpt_oss.stored_dtype weights in
  let (module D) =
    Nx.devices (Result.error_to_failure (Rig_gpus.open_all !devices))
  in
  let placement = Gpt_oss.expert_parallel D.v in
  let p = Gpt_oss.of_hf ~placement cfg dt weights in
  let cfg = Gpt_oss.place_config D.on cfg in
  let size =
    Cache_index.Lanes { batch = 1; length = Array.length ids + !count }
  in
  let room = Cache_index.room ~cut:placement D.on size in
  decode
    (greedy ~jit:(not !eager) D.on room cfg p)
    (Gpt_oss.state cfg dt room)
    ~count:!count ~on_token
    (Array.map Int64.of_int ids)
