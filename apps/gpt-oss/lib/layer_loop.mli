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

val cached :
  placement:'d Nx.Placement.t ->
  'd Gpt_oss.config ->
  ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params ->
  ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list ->
  'e Kaun.Cache_index.t ->
  'e Nx.int64_t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list
(** [cached ~placement cfg p] is {!Gpt_oss.cached}[ cfg p] run where [p] is
    placed by an embedding program and a block program per store, each compiled
    once per call shape. Apply it once and reuse the result: the partial
    application holds the programs. A block program is {!Gpt_oss.block} compiled
    on the signature

    {[
    Nx.Ptree.(
      block @-> cache @-> v Cache_index.walk @-> tensor
      @-> returns (pair tensor cache))
    ]}

    where [block] and [cache] instantiate {!Gpt_oss.Block} and
    {!Kaun.Attention.Cache}: it reads its layer's weights and the index, and is
    given its layer's cache and the residual stream, both donated
    ({!Nx.Ptree.donate}). A call places the index and the ids at [placement],
    and the embedding program embeds the ids and resolves the index once for all
    the layers ({!Kaun.Cache_index.resolve}), so a full layer's block program
    computes nothing of the index's addressing; a sliding one's computes it
    within its reach. A call donates the caches it is given. The programs run on
    the devices [p] is placed on ({!Gpt_oss.of_hf}[ ~placement]), whose leaves
    they read where they are, split ones included; [placement] is a copy on each
    of them. Over several devices each program compiles as over one
    ({!Rune.section-compiled}). *)

val greedy :
  placement:'d Nx.Placement.t ->
  'd Gpt_oss.config ->
  ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params ->
  ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list ->
  'e Kaun.Cache_index.t ->
  'e Nx.int64_t ->
  'd Nx.int64_t * ((float, 'b, 'd) Nx.t, 'd) Kaun.Attention.Cache.t list
(** [greedy ~placement cfg p caches index ids] is the most likely next token of
    each sequence, of shape [[| batch |]], after the tokens [ids], and the
    caches with their keys and values written: {!cached} and a compiled head
    over the last position. Apply it to [cfg p] once and reuse the result. *)
