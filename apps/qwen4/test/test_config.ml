(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Config.of_json on the small checkpoints' config.json, whose fields are named
   and nested as the published file's: each field read from its member, the
   layer kinds in order, ple_layer_ids counted from 1, and a refusal for each
   member the model cannot compute as stated. *)

open Windtrap
open Fixture

let config name =
  json_of_file (Filename.concat (checkpoint_dir name) "config.json")

(* Layer kinds as letters, D for Gated DeltaNet and S for attention. *)
let letters kinds =
  String.concat ""
    (Array.to_list
       (Array.map (function Config.Delta -> "D" | Sparse -> "S") kinds))

(* The values each config.json states. *)
let fields name ~layers ~budget ~routed ~hidden ~ple_dim () =
  let c = Config.of_json (config name) in
  let eq field want got = equal ~msg:field int want got in
  eq "vocab" 128 c.vocab;
  eq "dim" 16 c.dim;
  eq "streams" 4 c.streams;
  eq "rank" 4 c.rank;
  equal ~msg:"kinds" string layers (letters c.kinds);
  equal ~msg:"eps" float_exact 1e-6 c.eps;
  eq "k_heads" 2 c.k_heads;
  eq "v_heads" 4 c.v_heads;
  eq "k_dim" 8 c.k_dim;
  eq "v_dim" 8 c.v_dim;
  eq "conv" 4 c.conv;
  eq "heads" 4 c.heads;
  eq "kv_heads" 2 c.kv_heads;
  eq "head_dim" 16 c.head_dim;
  equal ~msg:"theta" float_exact 10000. c.theta;
  eq "rotary" 4 c.rotary;
  eq "ix_heads" 4 c.ix_heads;
  eq "ix_dim" 8 c.ix_dim;
  eq "group" 4 c.group;
  eq "budget" budget c.budget;
  eq "experts" 6 c.experts;
  eq "routed" routed c.routed;
  eq "hidden" hidden c.hidden;
  eq "shared_hidden" 8 c.shared_hidden;
  eq "ple_layer" 1 c.ple_layer;
  eq "ple_conv" 4 c.ple_conv;
  eq "ple_dim" ple_dim c.ple_dim;
  eq "ngram" 3 c.ngram;
  eq "ngram_heads" 8 c.ngram_heads;
  eq "eos" 124 c.eos

let decode codec j =
  match Jsont.Json.decode codec j with Ok v -> v | Error e -> failwith e

(* [text_config] of the dense checkpoint's config.json changed by [edit]. *)
let edited edit =
  let j = config "qwen4-dense" in
  let text = decode edit (decode (Jsont.mem "text_config" Jsont.json) j) in
  decode (Jsont.set_mem Jsont.json "text_config" text) j

let set ?allow_absent name codec v = Jsont.set_mem ?allow_absent codec name v

(* [rope_parameters] changed by [edit]. *)
let rope edit =
  Jsont.update_mem "rope_parameters"
    (Jsont.map ~dec:(decode edit) ~enc:Fun.id Jsont.json)

let refusals =
  [
    ("missing hc_count", "hc_count", Jsont.delete_mem "hc_count");
    ( "an unknown layer kind",
      "layer_types",
      set "layer_types" (Jsont.list Jsont.string)
        [ "linear_attention"; "mamba"; "linear_attention"; "full_attention" ] );
    ( "fewer layer kinds than layers",
      "layer_types",
      set "num_hidden_layers" Jsont.int 5 );
    ( "two n-gram layers",
      "ple_layer_ids",
      set "ple_layer_ids" (Jsont.list Jsont.int) [ 2; 3 ] );
    ("another activation", "hidden_act", set "hidden_act" Jsont.string "gelu");
    ( "another output gate",
      "output_gate_type",
      set "output_gate_type" Jsont.string "silu" );
    ( "unnormalised routing",
      "norm_topk_prob",
      set ~allow_absent:true "norm_topk_prob" Jsont.bool false );
    ("attention biases", "attention_bias", set "attention_bias" Jsont.bool true);
    ("two indexer keys", "indexer_kv_heads", set "indexer_kv_heads" Jsont.int 2);
    ( "value heads not a multiple of key heads",
      "linear_num_value_heads",
      set "linear_num_value_heads" Jsont.int 5 );
    ("n-grams of one token", "ngram_size", set "ngram_size" Jsont.int 1);
    ("no head an n-gram", "heads_per_ngram", set "heads_per_ngram" Jsont.int 0);
    ( "rows the heads do not divide",
      "ple_embed_dim",
      set "ple_embed_dim" Jsont.int 33 );
    ( "a budget of part of a group",
      "indexer_budget",
      set "indexer_budget" Jsont.int 2046 );
    ( "another schedule",
      "rope_parameters.rope_type",
      rope (set "rope_type" Jsont.string "yarn") );
    ( "an odd count of turned features",
      "rope_parameters.partial_rotary_factor",
      rope (set "partial_rotary_factor" Jsont.number 0.3125) );
    ( "more turned features than an indexer head's",
      "rope_parameters.partial_rotary_factor",
      rope (set "partial_rotary_factor" Jsont.number 0.75) );
  ]

let () =
  run "Config"
    [
      test "qwen4-dense"
        (fields "qwen4-dense" ~layers:"DDDS" ~budget:2048 ~routed:2 ~hidden:12
           ~ple_dim:32);
      test "qwen4-sparse"
        (fields "qwen4-sparse" ~layers:"DDDSDDDS" ~budget:8 ~routed:3 ~hidden:8
           ~ple_dim:16);
      test "eos as a list, its first element" (fun () ->
          let c =
            Config.of_json
              (edited (set "eos_token_id" (Jsont.list Jsont.int) [ 7; 124 ]))
          in
          equal ~msg:"eos" int 7 c.eos);
      cases "refusals"
        ~id:(fun (case, _, _) -> case)
        refusals
        (fun (_, member, edit) ->
          raises_match (Exn.failure ~sub:member) (fun () ->
              Config.of_json (edited edit)));
    ]
  |> exit
