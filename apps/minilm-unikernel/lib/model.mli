(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Sentence embeddings by all-MiniLM-L6-v2 and the models of its architecture.

    A {e model} maps a text to its {e embedding}, a vector of {!dim} floats of
    Euclidean norm 1, so that texts of similar meaning have embeddings of high
    cosine similarity ({!Index}). A text of no tokens, the empty text under a
    tokenizer that adds no special tokens, has the zero vector, as
    sentence-transformers defines it. Its all-MiniLM-L6-v2 (Apache-2.0) is such
    a model, of 384 floats. A model turns a text into its embedding in four
    steps:

    + Its tokenizer cuts the text into WordPiece tokens between [[CLS]] and
      [[SEP]]. A text of more tokens than the model's {e token limit} loses its
      last ones, so that [[CLS]], its first tokens and [[SEP]] make up the
      limit.
    + Its encoder, BERT's (Devlin et al., 2019,
      {{:https://arxiv.org/abs/1810.04805}arXiv:1810.04805}), gives each token a
      vector of {!dim} floats that depends on every token of the text.
    + The token vectors are averaged: their sum is divided by their number, or
      by [1e-9] for a text of no tokens.
    + The mean is divided by its Euclidean norm, or by [1e-12] where the norm is
      smaller.

    These are the steps of sentence-transformers' [Transformer], [Pooling] with
    [pooling_mode="mean"] and [Normalize] modules over a transformers
    [BertModel], and another checkpoint of that pipeline loads as
    all-MiniLM-L6-v2 does.

    A model is made from values: the checkpoint's entries, its [config.json]
    decoded, its tokenizer and its token limit. Reading files is the caller's,
    so a program without a file system can embed. A model computes eagerly, at
    float32, on the devices its entries lie on.

    {[
    let m =
      Minilm_unikernel.Model.v ~config ~tokenizer ~max_tokens:256 entries
    in
    let e = Minilm_unikernel.Model.embed m [ "A cat sat."; "A dog ran." ] in
    Nx.shape e (* [| 2; 384 |] *)
    ]} *)

type 'd t
(** The type for models whose parameters lie on the set ['d]. *)

val v :
  config:Jsont.json ->
  tokenizer:Brot.t ->
  max_tokens:int ->
  (string * 'd Nx.packed) list ->
  'd t
(** [v ~config ~tokenizer ~max_tokens entries] is the model of the checkpoint
    [entries] of a transformers [BertModel], each named as its
    [model.safetensors] names it, as in
    ["encoder.layer.0.attention.self.query.weight"]. [config] is its
    [config.json], [tokenizer] its [tokenizer.json], and [max_tokens] the token
    limit, [max_seq_length] in sentence-transformers'
    [sentence_bert_config.json]: 256 for all-MiniLM-L6-v2.

    A float32 entry is used as it lies. A float16, bfloat16 or float64 entry is
    cast to float32, which allocates. Entries the model does not use, such as
    the pooler's, are not read.

    Raises [Failure] naming the member if [config] lacks [vocab_size],
    [hidden_size], [num_hidden_layers], [num_attention_heads],
    [intermediate_size], [max_position_embeddings], [type_vocab_size],
    [layer_norm_eps] or [hidden_act] or holds one of another type, if its
    [hidden_act] is not ["gelu"] or its [position_embedding_type], when present,
    not ["absolute"]. Raises [Failure] naming the entry if one is missing, has
    another shape than [config] gives it, or is not a float16, bfloat16, float32
    or float64 entry. Raises [Invalid_argument] if [max_tokens] is below 2 or
    above [max_position_embeddings], or if [num_attention_heads] does not divide
    [hidden_size]. *)

val dim : 'd t -> int
(** [dim m] is the number of floats of [m]'s embeddings, the [hidden_size] of
    its configuration. *)

val embed : 'd t -> string list -> 'd Nx.float32_t
(** [embed m texts] is the embeddings of [texts], row [i] that of the [i]-th
    text: a value of shape [[| List.length texts; dim m |]] beside [m]'s
    parameters ({!Nx.beside}).

    The texts are encoded as one batch, each padded to the longest, and a text's
    embedding does not depend on the texts beside it, up to float32 rounding. A
    batch's memory grows with the number of texts times the square of the
    longest's tokens, so a long list is embedded a part at a time. A text that
    holds the text of one of the tokenizer's special tokens, such as ["[MASK]"],
    gets that token, as sentence-transformers gives it. *)
