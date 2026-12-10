(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's hyperparameters.

    A configuration holds the sizes of the text model's parts and the kind of
    each layer, as the [text_config] object of a checkpoint's [config.json]
    states them. Each field's doc names the member it is read from. A model's
    functions take the configuration it was loaded with. *)

(** The type for a layer's mixer. *)
type kind =
  | Delta  (** Gated DeltaNet ({!Delta_net}): [linear_attention]. *)
  | Sparse
      (** Attention over the tokens an indexer selects: [full_attention]. *)

type t = {
  vocab : int;  (** Token ids, [vocab_size]. *)
  dim : int;  (** A token's width, [hidden_size]. *)
  streams : int;
      (** Copies of the residual stream a token carries, [hc_count]. *)
  rank : int;  (** The rank of a gated residual's gates, [hc_lowrank]. *)
  kinds : kind array;  (** Each layer's mixer, [layer_types]. *)
  eps : float;  (** The [eps] of every RMS norm, [rms_norm_eps]. *)
  k_heads : int;
      (** Gated DeltaNet's query and key heads, [linear_num_key_heads]. *)
  v_heads : int;
      (** Its value heads, [linear_num_value_heads], a multiple of [k_heads]. *)
  k_dim : int;  (** A query or key head's width, [linear_key_head_dim]. *)
  v_dim : int;  (** A value head's width, [linear_value_head_dim]. *)
  conv : int;  (** The width of its convolution, [linear_conv_kernel_dim]. *)
  heads : int;  (** Attention's query heads, [num_attention_heads]. *)
  kv_heads : int;  (** Its key and value heads, [num_key_value_heads]. *)
  head_dim : int;  (** Their width, [head_dim]. *)
  theta : float;
      (** The base of the rotary schedule's frequencies, [rope_theta] of
          [rope_parameters]. *)
  rotary : int;
      (** The features at the start of a query or key head that the schedule
          rotates, [head_dim] times [partial_rotary_factor] of
          [rope_parameters], rounded down. An indexer head rotates as many. *)
  ix_heads : int;  (** The indexer's query heads, [indexer_n_heads]. *)
  ix_dim : int;  (** Their width and its key's, [indexer_head_dim]. *)
  group : int;
      (** Tokens a group key of the indexer averages, [indexer_compress_ratio].
      *)
  budget : int;  (** Tokens the indexer keeps a query, [indexer_budget]. *)
  experts : int;  (** Routed experts a layer holds, [num_experts]. *)
  routed : int;  (** Experts a token goes to, [num_experts_per_tok]. *)
  hidden : int;  (** An expert's inner width, [moe_intermediate_size]. *)
  shared_hidden : int;
      (** The shared expert's, [shared_expert_intermediate_size]. *)
  ple_layer : int;
      (** The layer, counted from [0], before which the n-gram layer adds to the
          stream. [ple_layer_ids] counts it from [1]. *)
  ple_conv : int;
      (** The n-gram layer's convolution, [ple_conv_kernel_size]. *)
  ple_dim : int;
      (** The width of a token's n-gram rows together, [ple_embed_dim]. *)
  ngram : int;  (** Tokens an n-gram spans at most, [ngram_size]. *)
  ngram_heads : int;
      (** The table's heads each length of n-gram is hashed into,
          [heads_per_ngram]. *)
  eos : int;
      (** The token at which n-gram ids restart, [eos_token_id], or its first
          element when it is a list. *)
}
(** The type for Qwen4's hyperparameters. *)

val of_json : Jsont.json -> t
(** [of_json j] is the configuration [j]'s member [text_config] states.

    Raises [Failure] naming the member if one is missing, or if [layer_types]
    holds a kind other than [linear_attention] and [full_attention] or differs
    in length from [num_hidden_layers], [ple_layer_ids] holds other than one id,
    [hidden_act] is not [silu], [output_gate_type] is not [sigmoid],
    [norm_topk_prob] is [false], [attention_bias] is [true], [indexer_kv_heads]
    is not [1], [indexer_compress_ratio] does not divide [indexer_budget], the
    rotary schedule is of a [rope_type] other than [default] or rotates an odd
    number of features, none, or more than an indexer head holds,
    [linear_num_key_heads] does not divide [linear_num_value_heads],
    [ngram_size] is under [2], [heads_per_ngram] is under [1], or the table's
    heads, [(ngram_size - 1) * heads_per_ngram], do not divide [ple_embed_dim].
*)
