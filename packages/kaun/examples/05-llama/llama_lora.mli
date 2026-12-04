(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Fine-tuning {!Llama} with low-rank adapters ({!Kaun.Lora}).

    The adapters of a model are the model's own record at payload
    [Lora.t option] ({!adapters}). A {e training state} is the adapters and
    their AdamW state ({!Vega.adam_state}). A compiled step ({!step}) takes a
    state and a batch of tokens, and gives the next state and the batch's loss.
    The model it captures receives no gradient. A state saves to one SafeTensors
    file and loads from it ({!save}, {!load}). The adapters go to and from
    PEFT's files through {!Kaun_hf.Peft} with {!Llama.targets}, and
    {!Kaun_hf.Peft.merge_files} merges them into a HuggingFace checkpoint's
    files, one file at a time. *)

(** {1:adapters Adapters} *)

type 'd adapters = (('d Nx.float32_t, 'd) Kaun.Lora.t option, 'd) Llama.params
(** The type for single-precision adapters on the set ['d]: the model's record
    at payload [Kaun.Lora.t option] ({!Kaun.Lora}). *)

val adapters : unit -> ('d adapters, 'd) Nx.Ptree.t
(** [adapters ()] is the adapters' structure. Their leaves are at [tok.table.a],
    [blocks.0.attn.q.w.b], ... *)

val ranks : rank:int -> Nx.Ptree.Path.t -> int option
(** [ranks ~rank path] is [Some rank] at the token table and at the weight of
    each block's projections ([attn.q], [attn.k], [attn.v], [attn.out], [gate],
    [up], [down]), and [None] elsewhere. In a tied model the table's adapter is
    also the head's. *)

val init :
  key:'d Nx.Rng.key ->
  rank:int ->
  ((float, 'b, 'd) Nx.t, 'd) Llama.params ->
  'd adapters
(** [init ~key ~rank model] is
    [Kaun.Lora.make (module Llama.Params) ~key ~ranks:(ranks ~rank) Nx.float32
     model]: the adapted model computes what [model] computes. *)

(** {1:training Training} *)

type 'd state = 'd adapters * ('d adapters, 'd) Vega.adam_state
(** The type for training states. *)

val state : unit -> ('d state, 'd) Nx.Ptree.t
(** [state ()] is the training states' structure. It visits [0.]{e path} at each
    adapter's leaf, then [1.mu.]{e path} and [1.nu.]{e path} for each, then
    [1.step]. *)

val start : 'd adapters -> 'd state
(** [start a] is [a] and a fresh AdamW state ({!Vega.adamw_init}). *)

val step :
  'd Llama.config ->
  scale:Kaun.Lora.scale ->
  lr:float ->
  ((float, 'b, 'd) Nx.t, 'd) Llama.params ->
  'd state ->
  'd Nx.int64_t ->
  'd Nx.int64_t ->
  'd state * 'd Nx.float32_t
(** [step cfg ~scale ~lr model] is a compiled training step ({!Rune.jit}).
    [step cfg ~scale ~lr model s ids labels] is the state after one AdamW step
    ({!Vega.adamw_step}, at the rate [lr] and the default weight decay) of [s]'s
    adapters on the loss, and the loss at [s], at float32. The loss is the mean
    cross-entropy ({!Kaun.Loss.softmax_cross_entropy_sparse}) of the adapted
    model's logits for the [[| batch; seq |]] tokens [ids] against the
    [[| batch; seq |]] tokens [labels]. Each block's activations are computed
    again in the backward pass ({!Rune.remat}).

    The step takes [s] donated ({!Nx.Ptree.donate}), so [s] must not be read
    after the call. A run that saves a state saves it before the next step. *)

(** {1:files Files} *)

val save : string -> 'd state -> unit
(** [save path s] writes [s] to the SafeTensors file [path], each array under
    its path in {!state}. *)

val load : string -> like:'d state -> 'd state
(** [load path ~like] is the state that {!save} wrote to [path], each array
    placed where [like]'s lies. [like] gives the ranks.

    Raises [Failure] as {!Nx_io.Archive.to_value} does, naming the entry, if the
    file holds other ranks or another model's adapters. *)
