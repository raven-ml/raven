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
      128 values are 41 GB at bfloat16 in the published file. A shard stored at
      another dtype than [shard_0]'s is cast, a copy.

    Raises [Failure] naming the entry if one is missing, has another shape than
    [cfg] says, or has a dtype other than a float's. Raises [Invalid_argument]
    as {!Ngram.make} does on the n-gram table and its constants. *)
