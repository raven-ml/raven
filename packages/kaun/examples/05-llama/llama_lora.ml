(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module T = Nx.Ptree

(* Adapters *)

type 'd adapters = (('d Nx.float32_t, 'd) Kaun.Lora.t option, 'd) Llama.params

let adapters () : ('d adapters, 'd) T.t =
  T.(nest (module Llama.Params) (option (instantiate (module Kaun.Lora))))

let ranks ~rank path =
  match T.Path.segments path with
  | [ Field "tok"; Field "table" ] -> Some rank
  | [
   Field "blocks";
   Index _;
   Field "attn";
   Field ("q" | "k" | "v" | "out");
   Field "w";
  ] ->
      Some rank
  | [ Field "blocks"; Index _; Field ("gate" | "up" | "down"); Field "w" ] ->
      Some rank
  | _ -> None

let init ~key ~rank model =
  Kaun.Lora.make
    (module Llama.Params)
    ~key ~ranks:(ranks ~rank) Nx.float32 model

(* Training *)

type 'd state = 'd adapters * ('d adapters, 'd) Vega.adam_state

let state () =
  let a = adapters () in
  T.pair a (Vega.adam_ptree a)

let start a = (a, Vega.adamw_init (adapters ()) a)

(* The logits of [ids], each block staged by [Rune.remat]: the backward pass
   keeps each block's input stream and computes the rest of the block again. The
   block is the staged function's capture, so an adapted block's factors reach
   the differentiation through it. The whole index reads no cache, as in
   [Llama.hidden]. *)
let logits cfg (p : _ Llama.params) ids =
  let batch = Nx.dim 0 ids and seq = Nx.dim 1 ids in
  let at = Nx.placement ids in
  let whole = Nx.Placement.(closed (uncut at)) in
  let nothing =
    Llama.cache
      ~placement:(fun _ ~axis:_ -> whole)
      cfg ~slots:0
      (Nx.dtype p.norm.Kaun.Rms_norm.gamma)
  in
  let index =
    Kaun.Cache_index.place at (Kaun.Cache_index.whole ~batch ~seq ())
  in
  let block x b cache =
    Rune.remat
      T.(tensor @-> returns tensor)
      (fun x -> fst (Llama.block cfg b cache index x))
      x
  in
  let h =
    List.fold_left2 block (Kaun.Embedding.apply p.tok ids) p.blocks nothing
  in
  Llama.logits cfg p h

let step cfg ~scale ~lr model =
  let a = adapters () in
  let s = T.pair a (Vega.adam_ptree a) in
  let lr = Vega.rate lr in
  (* The adapted model is made from the differentiated argument, so the gradient
     reaches the factors. *)
  let loss ids labels adapters =
    let p = Kaun.Lora.adapted (module Llama.Params) ~scale model adapters in
    Kaun.Loss.softmax_cross_entropy_sparse (logits cfg p ids) labels
  in
  let train (adapters, opt) ids labels =
    let l, grads = Rune.value_and_grad a (loss ids labels) adapters in
    let adapters, opt = Vega.adamw_step a ~lr opt ~params:adapters ~grads in
    ((adapters, opt), Nx.cast Nx.float32 l)
  in
  let compiled =
    Rune.jit T.(s @-> tensor @-> tensor @-> returns (pair s tensor)) train
  in
  fun state ids labels -> compiled (T.donate s state) ids labels

(* Files *)

let save path s =
  Nx_io_unix.save path
    (Nx_io.Safetensors.encode (Nx_io.Archive.of_value (state ()) s))
  |> Result.error_to_failure

let load path ~like =
  Nx_io.Archive.to_value (state ()) ~like
    (Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure)
