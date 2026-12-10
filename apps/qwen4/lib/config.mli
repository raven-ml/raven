(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's hyperparameters.

    A configuration holds the sizes of the text model's parts and the kind of
    each layer, as the [text_config] object of a checkpoint's [config.json]
    states them, or a GGUF file's metadata ({!of_gguf}). Each field's doc names
    the member it is read from. A model's functions take the configuration it
    was loaded with. *)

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

val of_gguf : Nx_io.Gguf.t -> t
(** [of_gguf g] is the configuration the GGUF file [g] states, of architecture
    [qwen4exp], as llama.cpp's converter writes it. A field is read from the key
    [qwen4exp.k], [k] being:

    - [vocab]: [vocab_size], or without it the rows of the array
      [token_embd.weight].
    - [dim]: [embedding_length]; [streams] and [rank]: [hyper_connection.count]
      and [hyper_connection.low_rank].
    - [kinds]: [attention.recurrent_layers], one boolean a layer, [true] for
      Gated DeltaNet, as many as [block_count].
    - [eps]: [attention.layer_norm_rms_epsilon], which the file stores at
      float32.
    - [k_heads], [v_heads], [k_dim] and [conv]: [ssm.group_count],
      [ssm.time_step_rank], [ssm.state_size] and [ssm.conv_kernel]; [v_dim]:
      [ssm.inner_size] over [v_heads].
    - [heads], [kv_heads] and [head_dim]: [attention.head_count],
      [attention.head_count_kv] and [attention.key_length].
    - [theta] and [rotary]: [rope.freq_base] and [rope.dimension_count].
    - [ix_heads], [ix_dim] and [budget]: [attention.indexer.head_count],
      [attention.indexer.key_length] and [attention.indexer.top_k]; [group]: the
      ratio [attention.compress_ratios] gives each attention layer.
    - [experts], [routed], [hidden] and [shared_hidden]: [expert_count],
      [expert_used_count], [expert_feed_forward_length] and
      [expert_shared_feed_forward_length].
    - [ple_layer]: the one id of [ple.layers], counted from [0]; [ple_conv],
      [ngram], [ngram_heads] and [eos]: [ple.conv_kernel], [ple.ngram_size],
      [ple.heads_per_ngram] and [ple.eos_token_id]; [ple_dim]:
      [embedding_length_per_layer_input], the width of a row of the table, times
      the table's heads, [(ngram - 1) * ngram_heads].

    Raises [Failure] naming the key if one is missing or is not of its type, a
    count or size outside [[0, max_int]] included, if [general.architecture] is
    not [qwen4exp], if [attention.recurrent_layers] differs in length from
    [block_count], [attention.compress_ratios] gives a Gated DeltaNet layer a
    ratio other than [0] or the attention layers other than one positive ratio,
    [ple.layers] holds other than one id, [attention.value_length] differs from
    [attention.key_length], [ssm.group_count] is [0], [ssm.time_step_rank] does
    not divide [ssm.inner_size], the file holds [nextn_predict_layers] other
    than [0], whose layers this model does not compute, [rope.scaling.type] is
    other than [none], and as {!of_json} does on the members these keys state.
*)
