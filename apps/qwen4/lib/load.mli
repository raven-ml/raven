(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's weights from the files that store them. *)

val of_safetensors :
  placement:'d Nx.Placement.t ->
  Config.t ->
  (float, 'b) Nx.dtype ->
  'e Nx_io.Archive.t ->
  ((float, 'b, 'd) Nx.t, 'd) Qwen4.t
(** [of_safetensors ~placement cfg dt weights] is the model [weights] holds
    under [model.language_model.], laid out as [cfg] says, its leaves at [dt]
    and placed at [placement]. The output projection is [lm_head.weight], at the
    file's top level.

    The file stores a model of the same function in other layouts, which this
    rearranges on [weights]'s set before placing:

    - Gated DeltaNet's value heads are grouped by key head: its value head
      [g * (v_heads / k_heads) + r] reads key head [g]. They become value head
      [r * k_heads + g] ({!Delta_net}) in each tensor that has a value head
      axis: the values and [z] of the projections, the values' filters, [b],
      [a], [A_log], [dt_bias] and [out]'s inputs.
    - Its [in_proj_qkv] and [in_proj_z], and its [in_proj_b] and [in_proj_a],
      are joined; so are a gated residual's [input_mix_weight_down] and
      [block_inject_weight], and the router's [gate] and [shared_expert_gate].
    - A norm of a gated residual, of the n-gram layer or of an attention or
      indexer head holds [w], which scales by [1 + w]: the model holds [1 + w],
      computed and kept in float32. Gated DeltaNet's decay is [-exp A_log],
      computed and kept in float32, with [dt_bias].
    - An expert stack's [gate_up_proj] holds the gate, then up.
    - The n-gram table is stored in shards, [shard_0], [shard_1] and on. The
      model holds them as {!Ngram.make}'s shards, on the host at [shard_0]'s
      dtype, never at [dt] or [placement]: placed so ({!Nx.place}), an entry of
      an archive on the host, as a mapped safetensors file's, is the file's
      memory, so the load copies none of the table, whose 160,003,086 rows of
      128 values are 41 GB at bfloat16 in the published file. A step reads its
      rows from the file's pages, and a row whose page is not in memory waits on
      the file's storage. A shard stored at another dtype than [shard_0]'s is
      cast, a copy.

    Raises [Failure] naming the entry if one is missing, has another shape than
    [cfg] says, or has a dtype other than a float's. Raises [Invalid_argument]
    as {!Ngram.make} does on the n-gram table and its constants. *)

val of_gguf :
  placement:'d Nx.Placement.t ->
  Config.t ->
  (float, 'b) Nx.dtype ->
  Nx_io.Gguf.t ->
  ((float, 'b, 'd) Nx.t, 'd) Qwen4.t
(** [of_gguf ~placement cfg dt g] is the model the GGUF file [g] holds, laid out
    as [cfg] says ({!Config.of_gguf}), its leaves at [dt] and placed at
    [placement]. A matrix the model reads by products, a projection, a stack
    of experts or the embedding, is read with {!Kaun_hf.gguf_weight}: a float
    array at [dt] as a view of the file's bytes, and one at another dtype, or
    in a block format, as a matrix held as stored ([Nx_quant.matrix]), which
    the model reads where it lies, decoding nothing at the load. A [BF16]
    projection read at float32 so streams two bytes a weight. An array the
    model computes with elementwise or reshapes, a norm's scale, the decay, a
    convolution's filters, and the router with the shared expert's gate, is
    read with {!Nx_io.Archive.float}, cast where its dtype is not [dt].

    The file holds the model's layouts, as llama.cpp's converter writes them:
    Gated DeltaNet's value heads in the model's order; its projections to the
    queries, keys and values and to [z], and to [b] and [a], each one array; a
    gated residual's [down] and its injection one array; a norm that scales by
    [1 + w] as [1 + w], and the decay as [-exp A_log]. Layer [i]'s arrays are
    named [blk.i.*]: [hc_attn_*] and [hc_ffn_*] for its gated residuals;
    [attn_qkv_gate], [ssm_beta_alpha], [ssm_conv1d], [ssm_a], [ssm_dt.bias],
    [ssm_norm] and [ssm_out] for Gated DeltaNet; [attn_q], [attn_k], [attn_v],
    [attn_output], their norms and [indexer.*] for attention; [ffn_*] for the
    experts; and [ple_*] in layer [ple_layer]. [output_hc_*] is the last gated
    residual, [token_embd] the embedding and [output] the head. The indexer's
    [q_proj] and [k_proj] are joined, and so are the router's [ffn_gate_inp] and
    the shared expert's gate [ffn_gate_inp_shexp], stored as [[| dim |]] or
    [[| 1; dim |]].

    The n-gram table is the one array [per_layer_token_embd.weight], held on the
    host as {!Ngram.make}'s one shard, never at [dt] or [placement]: a float
    array at the dtype the file stores it at, a packed one read at float32. The
    load copies it from the file into memory of its own ({!Nx.copy}), 11.5 GB
    for the IQ4_NL table of 160,003,584 rows: a step's rows depend on the token
    it was given, so none can be read before it, and a row read from a file's
    pages waits on its storage. Its constants are the metadata
    [qwen4exp.ple.layer_multipliers], [qwen4exp.ple.head_vocab_sizes] and
    [qwen4exp.ple.head_offsets].

    Raises [Failure] naming the array if one is missing, has another shape than
    [cfg] says, or has a type {!Kaun_hf.gguf_weight} or {!Nx_io.Archive.float}
    refuses; naming the first array the model does not read, and how many there
    are, if the file holds any ({!Nx_io.Gguf.import}); and naming the key if a
    constant is missing or not of integers. Raises [Invalid_argument] as
    {!Nx.concatenate} does where the file stores two arrays the model joins in
    two formats, and as {!Ngram.make} does on the n-gram table and its
    constants. *)
