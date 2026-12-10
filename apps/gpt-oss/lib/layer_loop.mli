(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** gpt-oss compiled one block at a time.

    The model is {!Gpt_oss.block} folded over the layers. Here the block is
    compiled as a program that reads a block's weights and the cache index and
    is given that layer's cache and the residual stream, and a host loop calls
    it once per layer. A cache's store is part of its structure, so the block
    compiles once per store: twice, for the sliding and the full layers
    ({!Gpt_oss.state}). Compilation cost does not grow with depth, a call holds
    one layer's intermediates at a time, so a whole prompt goes through in one
    call, and each layer's weights stay the leaves the import placed. *)

val greedy :
  placement:'d Nx.Placement.t ->
  ('r, 'e) Kaun.Cache_index.room ->
  'd Gpt_oss.config ->
  ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params ->
  ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list ->
  Nx.host Nx.int64_t ->
  Nx.host Nx.int64_t ->
  'd Nx.int64_t * ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list
(** [greedy ~placement room cfg p caches pos ids] is the most likely next token
    of each lane of [room], of shape [[| batch |]], after the tokens [ids] at
    the positions [pos], both [[| batch; seq |]], and the caches with their keys
    and values written: {!Gpt_oss.cached} over {!Kaun.Cache_index.lanes}, then a
    compiled head over the last position. [caches] are made through [room]
    ({!Gpt_oss.state}) and donated. Apply it to [room cfg p] once and reuse the
    result: the partial application holds the programs.

    A call places [pos] and [ids] at [placement], and an embedding program
    embeds the ids and makes the index. A block program is {!Gpt_oss.block}
    compiled on the signature

    {[
    Nx.Ptree.(
      block @-> cache @-> v Cache_index.walk @-> tensor
      @-> returns (pair tensor cache))
    ]}

    where [block] and [cache] instantiate {!Gpt_oss.Block} and
    {!Kaun.Attention.Cache}: it reads its layer's weights and the index, and is
    given its layer's cache and the residual stream, both donated
    ({!Nx.Ptree.donate}). Each program compiles once per call shape. The
    programs run on the devices [p] is placed on
    ({!Gpt_oss.of_hf}[ ~placement]), whose leaves they read where they are,
    split ones included; [placement] is a copy on each of them. Over several
    devices each program compiles as over one ({!Rune.section-compiled}).

    Raises [Invalid_argument] as {!Kaun.Cache_index.lanes} and {!Gpt_oss.cached}
    do. *)
