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
