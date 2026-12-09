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
    and placed at [placement].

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
    - A gated residual's norm holds [w], which scales by [1 + w]: the model
      holds [1 + w], computed and kept in float32. Gated DeltaNet's decay is
      [-exp A_log], computed and kept in float32, with [dt_bias].
    - An expert stack's [gate_up_proj] holds the gate, then up.

    Raises [Failure] naming the entry if one is missing, has another shape than
    [cfg] says, or has a dtype other than a float's; and for a layer of kind
    {!Config.Sparse}, whose attention this version does not load. *)
