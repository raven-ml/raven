(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun

let failf fmt = Printf.ksprintf failwith fmt
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Configuration *)

type config = {
  vocab : int;
  hidden : int;
  layers : int;
  heads : int;
  intermediate : int;
  positions : int;
  types : int;
  eps : float;
}

let member name = function
  | Jsont.Object (mems, _) -> Option.map snd (Jsont.Json.find_mem name mems)
  | _ -> None

let wrong name what =
  failf "Minilm_unikernel.Model.v: config: %s is not %s" name what

let number json name =
  match member name json with
  | Some (Jsont.Number (f, _)) -> f
  | _ -> wrong name "a number"

let int json name =
  let f = number json name in
  if Float.is_integer f then int_of_float f else wrong name "an integer"

let string json name =
  match member name json with
  | Some (Jsont.String (s, _)) -> Some s
  | None -> None
  | Some _ -> wrong name "a string"

let config json =
  (match string json "hidden_act" with
  | Some "gelu" -> ()
  | Some a ->
      failf "Minilm_unikernel.Model.v: config: hidden_act %S, not \"gelu\"" a
  | None -> wrong "hidden_act" "a string");
  (match string json "position_embedding_type" with
  | None | Some "absolute" -> ()
  | Some p ->
      failf
        "Minilm_unikernel.Model.v: config: position_embedding_type %S, not \
         \"absolute\""
        p);
  {
    vocab = int json "vocab_size";
    hidden = int json "hidden_size";
    layers = int json "num_hidden_layers";
    heads = int json "num_attention_heads";
    intermediate = int json "intermediate_size";
    positions = int json "max_position_embeddings";
    types = int json "type_vocab_size";
    eps = number json "layer_norm_eps";
  }

(* Parameters: kaun layers, named in the comments as the checkpoint names
   them. *)

type 'd f32 = 'd Nx.float32_t

type 'd layer = {
  attn : ('d f32, 'd) Attention.t; (* attention.self, attention.output.dense *)
  attn_norm : ('d f32, 'd) Layer_norm.t; (* attention.output.LayerNorm *)
  up : ('d f32, 'd) Linear.t; (* intermediate.dense *)
  down : ('d f32, 'd) Linear.t; (* output.dense *)
  out_norm : ('d f32, 'd) Layer_norm.t; (* output.LayerNorm *)
}

type 'd t = {
  config : config;
  tokenizer : Brot.t;
  max_tokens : int;
  words : ('d f32, 'd) Embedding.t;
  positions : ('d f32, 'd) Embedding.t;
  token_type : 'd f32; (* Row 0 of the token type table, every token's. *)
  embed_norm : ('d f32, 'd) Layer_norm.t;
  layers : 'd layer list;
}

let pp_shape s = String.concat "; " (Array.to_list (Array.map string_of_int s))

(* The entry [name] at float32, of shape [shape]. *)
let entry (type d) (entries : (string * d Nx.packed) list) ~shape name : d f32 =
  match List.assoc_opt name entries with
  | None -> failf "Minilm_unikernel.Model.v: %s: no such entry" name
  | Some (Nx.P x) -> (
      if Nx.shape x <> shape then
        failf "Minilm_unikernel.Model.v: %s: shape [%s], [%s] expected" name
          (pp_shape (Nx.shape x))
          (pp_shape shape);
      match Nx.Dtype.equal_witness (Nx.dtype x) Nx.float32 with
      | Some Type.Equal -> x
      | None -> (
          match Nx.dtype x with
          | Nx.Dtype.Float16 | Nx.Dtype.Bfloat16 | Nx.Dtype.Float64 ->
              Nx.cast Nx.float32 x
          | dt ->
              failf "Minilm_unikernel.Model.v: %s: %s, not a float entry" name
                (Nx.Dtype.name dt)))

let v ~config:json ~tokenizer ~max_tokens entries =
  let c = config json in
  if max_tokens < 2 || max_tokens > c.positions then
    invalid_argf "Minilm_unikernel.Model.v: max_tokens %d is not in [2, %d]"
      max_tokens c.positions;
  if c.heads <= 0 || c.hidden mod c.heads <> 0 then
    invalid_argf
      "Minilm_unikernel.Model.v: %d heads do not divide hidden_size %d" c.heads
      c.hidden;
  let entry = entry entries in
  let h = c.hidden in
  let norm name =
    {
      Layer_norm.gamma = entry ~shape:[| h |] (name ^ ".weight");
      beta = Some (entry ~shape:[| h |] (name ^ ".bias"));
    }
  in
  let linear ~inputs ~outputs name =
    {
      Linear.w = entry ~shape:[| outputs; inputs |] (name ^ ".weight");
      b = Some (entry ~shape:[| outputs |] (name ^ ".bias"));
    }
  in
  let table rows name = entry ~shape:[| rows; h |] (name ^ ".weight") in
  let layer i =
    let at s = Printf.sprintf "encoder.layer.%d.%s" i s in
    let self s = linear ~inputs:h ~outputs:h (at ("attention.self." ^ s)) in
    {
      attn =
        {
          q = self "query";
          k = self "key";
          v = self "value";
          out = linear ~inputs:h ~outputs:h (at "attention.output.dense");
        };
      attn_norm = norm (at "attention.output.LayerNorm");
      up = linear ~inputs:h ~outputs:c.intermediate (at "intermediate.dense");
      down = linear ~inputs:c.intermediate ~outputs:h (at "output.dense");
      out_norm = norm (at "output.LayerNorm");
    }
  in
  {
    config = c;
    tokenizer;
    max_tokens;
    words = { table = table c.vocab "embeddings.word_embeddings" };
    positions = { table = table c.positions "embeddings.position_embeddings" };
    token_type =
      Nx.slice [ I 0 ] (table c.types "embeddings.token_type_embeddings");
    embed_norm = norm "embeddings.LayerNorm";
    layers = List.init c.layers layer;
  }

let dim m = m.config.hidden

(* Forward pass *)

(* A post-norm block: each sublayer's output is added to its input, then
   normalised. A token sees no key at or past its text's length. *)
let block m ~lengths l x =
  let eps = m.config.eps in
  let head_dim = m.config.hidden / m.config.heads in
  let a = Attention.apply ~head_dim ~lengths l.attn x in
  let x = Layer_norm.apply ~eps l.attn_norm (Nx.add x a) in
  let y = Linear.apply l.down (Fn.gelu (Linear.apply l.up x)) in
  Layer_norm.apply ~eps l.out_norm (Nx.add x y)

(* The token vectors of [ids], [[| n; seq |]], each text at type 0. *)
let hidden m ids ~lengths =
  let seq = Nx.dim 1 ids in
  let pos = Nx.arange_at (Nx.beside ids) Nx.int64 0 seq 1 in
  let x =
    Nx.add
      (Nx.add (Embedding.apply m.words ids) (Embedding.apply m.positions pos))
      m.token_type
  in
  let x = Layer_norm.apply ~eps:m.config.eps m.embed_norm x in
  List.fold_left (fun x l -> block m ~lengths l x) x m.layers

(* The mean of each text's first [length] token vectors, divided by its norm or
   by 1e-12 where the norm is smaller. The count is floored at 1e-9, as
   sentence-transformers floors it, so a text of no tokens gives zeros. *)
let pool h ~lengths =
  let seq = Nx.dim 1 h in
  let pos = Nx.arange_at (Nx.beside lengths) Nx.int64 0 seq 1 in
  let real =
    Nx.less (Nx.unsqueeze ~axes:[ 0 ] pos) (Nx.unsqueeze ~axes:[ 1 ] lengths)
  in
  let real = Nx.cast Nx.float32 (Nx.unsqueeze ~axes:[ 2 ] real) in
  let sum = Nx.sum ~axes:[ 1 ] (Nx.mul h real) in
  let count = Nx.maximum_s (Nx.cast Nx.float32 lengths) 1e-9 in
  let mean = Nx.div sum (Nx.unsqueeze ~axes:[ 1 ] count) in
  let norm = Nx.sqrt (Nx.sum ~axes:[ 1 ] ~keepdims:true (Nx.square mean)) in
  Nx.div mean (Nx.maximum_s norm 1e-12)

(* The texts' ids, cut to the token limit, and padded with 0 after each text's
   own up to the longest's; the number of each text's own ids. *)
let tokens m texts =
  let truncation = Brot.truncation m.max_tokens in
  let flat, lengths = Brot.encode_batch_ids m.tokenizer ~truncation texts in
  let n = Array.length lengths in
  let seq = Array.fold_left max 0 lengths in
  let ids = Array.make (n * seq) 0L in
  let start = ref 0 in
  for i = 0 to n - 1 do
    for j = 0 to lengths.(i) - 1 do
      ids.((i * seq) + j) <- Int64.of_int32 flat.{!start + j}
    done;
    start := !start + lengths.(i)
  done;
  ( Nx.create Nx.int64 [| n; seq |] ids,
    Nx.create Nx.int64 [| n |] (Array.map Int64.of_int lengths) )

let embed m texts =
  let at = Nx.beside m.words.table in
  if texts = [] then Nx.zeros_at at Nx.float32 [| 0; dim m |]
  else
    let ids, lengths = tokens m texts in
    let ids = Nx.place at ids and lengths = Nx.place at lengths in
    pool (hidden m ids ~lengths) ~lengths
