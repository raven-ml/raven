(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type kind = Delta | Sparse

type t = {
  vocab : int;
  dim : int;
  streams : int;
  rank : int;
  kinds : kind array;
  eps : float;
  k_heads : int;
  v_heads : int;
  k_dim : int;
  v_dim : int;
  conv : int;
  heads : int;
  kv_heads : int;
  head_dim : int;
  theta : float;
  rotary : int;
  ix_heads : int;
  ix_dim : int;
  group : int;
  budget : int;
  experts : int;
  routed : int;
  hidden : int;
  shared_hidden : int;
  ple_layer : int;
  ple_conv : int;
  ple_dim : int;
  ngram : int;
  ngram_heads : int;
  eos : int;
}

let fail fmt = Printf.ksprintf (fun s -> failwith ("config.json: " ^ s)) fmt

let of_json j =
  let text =
    match Jsont.Json.decode (Jsont.mem "text_config" Jsont.json) j with
    | Ok t -> t
    | Error e -> fail "%s" e
  in
  let get ?absent name codec =
    match Jsont.Json.decode (Jsont.mem ?absent name codec) text with
    | Ok v -> v
    | Error e -> fail "%s" e
  in
  let int name = get name Jsont.int in
  let refuse name = fail "text_config.%s: unsupported value" name in
  let kind = function
    | "linear_attention" -> Delta
    | "full_attention" -> Sparse
    | _ -> refuse "layer_types"
  in
  let kinds =
    get "layer_types" (Jsont.array (Jsont.map ~dec:kind Jsont.string))
  in
  if Array.length kinds <> int "num_hidden_layers" then
    fail "text_config.layer_types: %d kinds for num_hidden_layers %d"
      (Array.length kinds) (int "num_hidden_layers");
  (* transformers counts the layers of ple_layer_ids from 1. *)
  let ple_layer =
    match get "ple_layer_ids" (Jsont.list Jsont.int) with
    | [ l ] -> l - 1
    | _ -> refuse "ple_layer_ids"
  in
  (* transformers reads the n-gram rule's eos as the first of a list. *)
  let eos =
    let first =
      Jsont.map ~dec:(function e :: _ -> e | [] -> refuse "eos_token_id")
    in
    get "eos_token_id"
      (Jsont.any ~dec_number:Jsont.int
         ~dec_array:(first (Jsont.list Jsont.int))
         ())
  in
  if get "hidden_act" Jsont.string <> "silu" then refuse "hidden_act";
  if get "output_gate_type" Jsont.string <> "sigmoid" then
    refuse "output_gate_type";
  if not (get ~absent:true "norm_topk_prob" Jsont.bool) then
    refuse "norm_topk_prob";
  if get "attention_bias" Jsont.bool then refuse "attention_bias";
  if int "indexer_kv_heads" <> 1 then refuse "indexer_kv_heads";
  if int "indexer_budget" mod int "indexer_compress_ratio" <> 0 then
    refuse "indexer_budget";
  (* The schedule as transformers reads it, from rope_parameters. Text positions
     are one on each of its three axes, so mrope_section, which deals its pairs
     to the axes, does not move them. *)
  let rope = Kaun_hf.rope_parameters text in
  let schedule ?absent name codec =
    match Jsont.Json.decode (Jsont.mem ?absent name codec) rope with
    | Ok v -> v
    | Error e -> fail "text_config.rope_parameters: %s" e
  in
  if schedule "rope_type" Jsont.string <> "default" then
    refuse "rope_parameters.rope_type";
  let theta = schedule "rope_theta" Jsont.number in
  let rotary =
    truncate
      (float (int "head_dim")
      *. schedule ~absent:1. "partial_rotary_factor" Jsont.number)
  in
  if rotary <= 0 || rotary mod 2 <> 0 || rotary > int "indexer_head_dim" then
    refuse "rope_parameters.partial_rotary_factor";
  let k_heads = int "linear_num_key_heads" in
  let v_heads = int "linear_num_value_heads" in
  if v_heads mod k_heads <> 0 then refuse "linear_num_value_heads";
  let ngram = int "ngram_size" and ngram_heads = int "heads_per_ngram" in
  if ngram < 2 then refuse "ngram_size";
  if ngram_heads < 1 then refuse "heads_per_ngram";
  let ple_dim = int "ple_embed_dim" in
  if ple_dim mod ((ngram - 1) * ngram_heads) <> 0 then refuse "ple_embed_dim";
  {
    vocab = int "vocab_size";
    dim = int "hidden_size";
    streams = int "hc_count";
    rank = int "hc_lowrank";
    kinds;
    eps = get "rms_norm_eps" Jsont.number;
    k_heads;
    v_heads;
    k_dim = int "linear_key_head_dim";
    v_dim = int "linear_value_head_dim";
    conv = int "linear_conv_kernel_dim";
    heads = int "num_attention_heads";
    kv_heads = int "num_key_value_heads";
    head_dim = int "head_dim";
    theta;
    rotary;
    ix_heads = int "indexer_n_heads";
    ix_dim = int "indexer_head_dim";
    group = int "indexer_compress_ratio";
    budget = int "indexer_budget";
    experts = int "num_experts";
    routed = int "num_experts_per_tok";
    hidden = int "moe_intermediate_size";
    shared_hidden = int "shared_expert_intermediate_size";
    ple_layer;
    ple_conv = int "ple_conv_kernel_size";
    ple_dim;
    ngram;
    ngram_heads;
    eos;
  }

let arch = "qwen4exp"

let of_gguf g =
  let fail fmt = Printf.ksprintf (fun s -> failwith ("GGUF: " ^ s)) fmt in
  let metadata = Nx_io.Gguf.metadata g in
  (match List.assoc_opt "general.architecture" metadata with
  | Some (String a) when a = arch -> ()
  | _ -> fail "general.architecture: %s expected" arch);
  let key k = arch ^ "." ^ k in
  let find k = List.assoc_opt (key k) metadata in
  let get k =
    match find k with Some v -> v | None -> fail "%s: missing" (key k)
  in
  (* A count or a size: an integer of any type in [[0, max_int]]. *)
  let integer k : Nx_io.Gguf.value -> int = function
    | (Uint8 n | Int8 n | Uint16 n | Int16 n | Uint32 n | Int32 n) when n >= 0
      ->
        n
    | (Uint64 n | Int64 n)
      when Int64.compare n 0L >= 0
           && Int64.compare n (Int64.of_int max_int) <= 0 ->
        Int64.to_int n
    | _ -> fail "%s: not an integer in [0, max_int]" (key k)
  in
  let int k = integer k (get k) in
  let array k =
    match get k with Array a -> a | _ -> fail "%s: not an array" (key k)
  in
  let number k =
    match get k with
    | Float32 x | Float64 x -> x
    | _ -> fail "%s: not a float" (key k)
  in
  let refuse k = fail "%s: unsupported value" (key k) in
  (match find "nextn_predict_layers" with
  | None -> ()
  | Some n ->
      if integer "nextn_predict_layers" n <> 0 then
        refuse "nextn_predict_layers");
  (match find "rope.scaling.type" with
  | None | Some (String "none") -> ()
  | Some _ -> refuse "rope.scaling.type");
  let kinds =
    Array.map
      (function
        | Nx_io.Gguf.Bool true -> Delta
        | Bool false -> Sparse
        | _ -> fail "%s: not a boolean" (key "attention.recurrent_layers"))
      (array "attention.recurrent_layers")
  in
  if Array.length kinds <> int "block_count" then
    fail "%s: %d layers for block_count %d"
      (key "attention.recurrent_layers")
      (Array.length kinds) (int "block_count");
  (* Gated DeltaNet layers compress nothing; every attention layer by one
     ratio. *)
  let ratios =
    Array.map
      (integer "attention.compress_ratios")
      (array "attention.compress_ratios")
  in
  if Array.length ratios <> Array.length kinds then
    refuse "attention.compress_ratios";
  let group =
    Array.fold_left
      (fun group (kind, r) ->
        match (kind, group) with
        | Delta, _ when r = 0 -> group
        | Sparse, None when r > 0 -> Some r
        | Sparse, Some g when r = g -> group
        | _ -> refuse "attention.compress_ratios")
      None
      (Array.combine kinds ratios)
  in
  let group =
    match group with Some g -> g | None -> refuse "attention.compress_ratios"
  in
  let ple_layer =
    match array "ple.layers" with
    | [| l |] -> integer "ple.layers" l
    | _ -> refuse "ple.layers"
  in
  let head_dim = int "attention.key_length" in
  if int "attention.value_length" <> head_dim then
    refuse "attention.value_length";
  let budget = int "attention.indexer.top_k" in
  if budget mod group <> 0 then refuse "attention.indexer.top_k";
  let ix_dim = int "attention.indexer.key_length" in
  let rotary = int "rope.dimension_count" in
  if rotary <= 0 || rotary mod 2 <> 0 || rotary > ix_dim then
    refuse "rope.dimension_count";
  let k_heads = int "ssm.group_count" and v_heads = int "ssm.time_step_rank" in
  if k_heads = 0 then refuse "ssm.group_count";
  if v_heads = 0 || v_heads mod k_heads <> 0 then refuse "ssm.time_step_rank";
  if int "ssm.inner_size" mod v_heads <> 0 then refuse "ssm.inner_size";
  let ngram = int "ple.ngram_size"
  and ngram_heads = int "ple.heads_per_ngram" in
  if ngram < 2 then refuse "ple.ngram_size";
  if ngram_heads < 1 then refuse "ple.heads_per_ngram";
  let vocab =
    match find "vocab_size" with
    | Some n -> integer "vocab_size" n
    | None -> (Nx_io.Gguf.info "token_embd.weight" g).shape.(0)
  in
  {
    vocab;
    dim = int "embedding_length";
    streams = int "hyper_connection.count";
    rank = int "hyper_connection.low_rank";
    kinds;
    eps = number "attention.layer_norm_rms_epsilon";
    k_heads;
    v_heads;
    k_dim = int "ssm.state_size";
    v_dim = int "ssm.inner_size" / v_heads;
    conv = int "ssm.conv_kernel";
    heads = int "attention.head_count";
    kv_heads = int "attention.head_count_kv";
    head_dim;
    theta = number "rope.freq_base";
    rotary;
    ix_heads = int "attention.indexer.head_count";
    ix_dim;
    group;
    budget;
    experts = int "expert_count";
    routed = int "expert_used_count";
    hidden = int "expert_feed_forward_length";
    shared_hidden = int "expert_shared_feed_forward_length";
    ple_layer;
    ple_conv = int "ple.conv_kernel";
    ple_dim = int "embedding_length_per_layer_input" * (ngram - 1) * ngram_heads;
    ngram;
    ngram_heads;
    eos = int "ple.eos_token_id";
  }
