(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Neural networks as typed parameter records.

    Kaun has no layer or trainer abstraction. A layer is a record of parameters
    with a payload hole and an [apply] function; a model is a record of layers
    with one [walk], one line per field (see {!Linear} for the pattern).
    [Nx.Ptree.instantiate] makes the model a structure at its tensor type, a
    training step composes [Rune.value_and_grad] with a [Vega] optimizer update,
    and the training loop is ordinary [Seq] iteration over {!Data} minibatches.

    {[
    let model = Nx.Ptree.instantiate (module Model)

    let step (params, ostate) (x, y) =
      let loss p = Loss.softmax_cross_entropy_sparse (Model.apply p x) y in
      let l, grads = Rune.value_and_grad model loss params in
      let params, ostate =
        Vega.adamw_step model ~lr:(Vega.rate 1e-3) ostate ~params ~grads
      in
      ((params, ostate), Nx.item [] l)
    ]}

    Layers with random parameters are made from a key ({!Init}), which decides
    their draws and where their parameters lie; the norms are made at a
    placement. An epoch's order ({!Data}) is drawn from a key. Keyless dropout
    draws from the ambient {!Nx.Rng} scope; open one with {!Nx.Rng.with_key} for
    reproducibility. A traced function, as [Rune.jit]'s, refuses a draw without
    a key from a scope around it: a compiled step passes its dropout key as an
    input, as [~key] or as a scope it opens at that key. *)

(** {1:layers Layers}

    Parameterized building blocks. Each module pairs a parameter record with
    constructors ({!Linear.init}, {!Linear.make}), an [apply] function, and the
    [walk] that makes it compose into models that can be differentiated and
    saved. *)

module Linear = Linear
(** Dense (fully connected) layers, and the model-as-record pattern. *)

module Embedding = Embedding
(** Token-id to dense-vector lookup tables. *)

module Conv = Conv
(** Convolution layers over any number of spatial axes, channels last. *)

module Conv_transpose = Conv_transpose
(** Transposed convolution layers, which upsample at a stride above one. *)

module Attention = Attention
(** Multi-head self-attention, and the pure
    {!Attention.scaled_dot_product_attention} core. *)

module Cache_index = Cache_index
(** Where a call's tokens sit in a cache: each token's position and the slots of
    each sequence. *)

module Layer_norm = Layer_norm
(** Layer normalization over the feature axis. *)

module Rms_norm = Rms_norm
(** Root mean square normalization over the feature axis. *)

module Batch_norm = Batch_norm
(** Batch normalization, with running statistics as explicit state. *)

(** {1:adapters Adapters}

    Small trained updates of a model whose own parameters stay as they are. *)

module Lora = Lora
(** Low-rank adapters of matrices, and models that read a matrix with its
    adapter. *)

(** {1:functions Stateless functions}

    Pure operations with no parameters: activations, pooling, dropout. *)

module Fn = Fn
(** Activation functions ([relu], [gelu], [silu], ...) and sampling masks. *)

module Pool = Pool
(** Max and average pooling over any number of spatial axes, channels
    last. *)

module Rope = Rope
(** Rotary position embeddings: a frequency schedule and its rotation. *)

module Delta_rule = Delta_rule
(** The gated delta rule: a recurrence that keeps a matrix for each sequence. *)

module Dropout = Dropout
(** Dropout with an explicit [~training] flag and optional {!Nx.Rng} key. *)

module Init = Init
(** Weight initializers (Glorot, He, LeCun, variance scaling). *)

(** {1:training Training} *)

module Loss = Loss
(** Scalar training objectives: regression and classification losses. *)

module Data = Data
(** Minibatch [Seq.t]s over in-memory tensors, with shuffling. *)

module Metric = Metric
(** Evaluation metrics: accuracy, precision/recall/F1, AUC-ROC. *)
