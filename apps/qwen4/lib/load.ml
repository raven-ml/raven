(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun

let prefix = "model.language_model."

(* The file's value heads, where head [g * per + r] reads key head [g], in the
   model's order, where head [r * k_heads + g] does: axis [axis] of [t],
   [v_heads] heads wide, split into [k_heads; per] and swapped. *)
let tile (cfg : Config.t) ~axis t =
  let shape = Nx.shape t in
  let per = cfg.v_heads / cfg.k_heads in
  let split =
    Array.concat
      [
        Array.sub shape 0 axis;
        [| cfg.k_heads; per; shape.(axis) / cfg.v_heads |];
        Array.sub shape (axis + 1) (Array.length shape - axis - 1);
      ]
  in
  Nx.reshape shape (Nx.swapaxes axis (axis + 1) (Nx.reshape split t))

let of_safetensors ~placement (cfg : Config.t) dt weights =
  let place x = Nx.place placement x in
  let read dt ~shape name =
    Nx_io.Archive.float ~shape dt (prefix ^ name) weights
  in
  let float ~shape name = read dt ~shape name in
  let linear w = { Linear.w = place w; b = None } in
  let wide = cfg.streams * cfg.dim in
  (* A norm by stream that holds [w], as the [1 + w] it scales by. *)
  let norm name =
    let w = read Nx.float32 ~shape:[| wide |] name in
    place (Nx.reshape [| cfg.streams; cfg.dim |] (Nx.add_s w 1.))
  in
  let residual ~inject at =
    let entry name ~shape = float ~shape (at ^ "." ^ name ^ ".weight") in
    let low = entry "input_mix_weight_down" ~shape:[| cfg.rank; wide |] in
    let injection () =
      entry "block_inject_weight" ~shape:[| cfg.streams; wide |]
    in
    {
      Residual.norm = norm (at ^ ".hc_norm.weight");
      down =
        linear
          (if inject then Nx.concatenate ~axis:0 [ low; injection () ] else low);
      up = linear (entry "input_mix_weight_up" ~shape:[| wide; cfg.rank |]);
    }
  in
  let delta at =
    let entry name = at ^ ".linear_attn." ^ name in
    let vh = cfg.v_heads and values = cfg.v_heads * cfg.v_dim in
    let keys = 2 * cfg.k_heads * cfg.k_dim in
    let channels = keys + values in
    (* Queries and keys as stored, values by head. *)
    let qkv t =
      Nx.concatenate ~axis:0
        [
          Nx.slice [ R (0, keys) ] t;
          tile cfg ~axis:0 (Nx.slice [ R (keys, channels) ] t);
        ]
    in
    let heads ~shape name = tile cfg ~axis:0 (float ~shape (entry name)) in
    let fixed name =
      tile cfg ~axis:0 (read Nx.float32 ~shape:[| vh |] (entry name))
    in
    let conv =
      float ~shape:[| channels; 1; cfg.conv |] (entry "conv1d.weight")
    in
    {
      Delta_net.qkvz =
        linear
          (Nx.concatenate ~axis:0
             [
               qkv
                 (float ~shape:[| channels; cfg.dim |]
                    (entry "in_proj_qkv.weight"));
               heads ~shape:[| values; cfg.dim |] "in_proj_z.weight";
             ]);
      ba =
        linear
          (Nx.concatenate ~axis:0
             [
               heads ~shape:[| vh; cfg.dim |] "in_proj_b.weight";
               heads ~shape:[| vh; cfg.dim |] "in_proj_a.weight";
             ]);
      conv = { Conv.w = place (Nx.moveaxis 1 (-1) (qkv conv)); b = None };
      decay = place (Nx.neg (Nx.exp (fixed "A_log")));
      dt_bias = place (fixed "dt_bias");
      norm = place (float ~shape:[| cfg.v_dim |] (entry "norm.weight"));
      out =
        linear
          (tile cfg ~axis:1
             (float ~shape:[| cfg.dim; values |] (entry "out_proj.weight")));
    }
  in
  let sparse at =
    let entry name = at ^ ".self_attn." ^ name in
    let hd = cfg.head_dim and d = cfg.ix_dim in
    let proj ~outputs ~inputs name =
      linear (float ~shape:[| outputs; inputs |] (entry name))
    in
    (* A norm of a head that holds [w], as the [1 + w] it scales by. *)
    let head_norm n name =
      place (Nx.add_s (read Nx.float32 ~shape:[| n |] (entry name)) 1.)
    in
    {
      Sparse_attention.attention =
        {
          Attention.q =
            proj ~outputs:(cfg.heads * 2 * hd) ~inputs:cfg.dim "q_proj.weight";
          k = proj ~outputs:(cfg.kv_heads * hd) ~inputs:cfg.dim "k_proj.weight";
          v = proj ~outputs:(cfg.kv_heads * hd) ~inputs:cfg.dim "v_proj.weight";
          out = proj ~outputs:cfg.dim ~inputs:(cfg.heads * hd) "o_proj.weight";
        };
      q_norm = head_norm hd "q_norm.weight";
      k_norm = head_norm hd "k_norm.weight";
      ix =
        proj
          ~outputs:((cfg.ix_heads + 1) * d)
          ~inputs:cfg.dim "indexer.index_qk_proj.weight";
      ix_q_norm = head_norm d "indexer.q_layernorm.weight";
      ix_k_norm = head_norm d "indexer.k_layernorm.weight";
    }
  in
  let experts at =
    let entry name ~shape = float ~shape (at ^ ".mlp." ^ name) in
    let e = cfg.experts and h = cfg.hidden and sh = cfg.shared_hidden in
    let gate_up = entry "experts.gate_up_proj" ~shape:[| e; 2 * h; cfg.dim |] in
    {
      Experts.router =
        linear
          (Nx.concatenate ~axis:0
             [
               entry "gate.weight" ~shape:[| e; cfg.dim |];
               entry "shared_expert_gate.weight" ~shape:[| 1; cfg.dim |];
             ]);
      gate = place (Nx.slice [ A; R (0, h) ] gate_up);
      up = place (Nx.slice [ A; R (h, 2 * h) ] gate_up);
      down = place (entry "experts.down_proj" ~shape:[| e; cfg.dim; h |]);
      shared_gate =
        linear (entry "shared_expert.gate_proj.weight" ~shape:[| sh; cfg.dim |]);
      shared_up =
        linear (entry "shared_expert.up_proj.weight" ~shape:[| sh; cfg.dim |]);
      shared_down =
        linear (entry "shared_expert.down_proj.weight" ~shape:[| cfg.dim; sh |]);
    }
  in
  let ple at =
    let entry name = at ^ ".ple." ^ name in
    let from_rows ~outputs name =
      linear (float ~shape:[| outputs; cfg.ple_dim |] (entry name))
    in
    let conv =
      float ~shape:[| wide; 1; cfg.ple_conv |] (entry "conv1d.weight")
    in
    {
      Ple.key = from_rows ~outputs:wide "key_proj.weight";
      value = from_rows ~outputs:cfg.dim "value_proj.weight";
      norm_key = norm (entry "norm_key.weight");
      norm_query = norm (entry "norm_query.weight");
      norm_conv = norm (entry "norm_conv.weight");
      conv = { Conv.w = place (Nx.moveaxis 1 (-1) conv); b = None };
    }
  in
  (* The n-gram table's shards at the dtype the file stores, on the host, and
     its constants. *)
  let ngram at =
    let entry name = prefix ^ at ^ ".ple.ple_embedding." ^ name in
    let ints name =
      Nx.to_array (Nx_io.Archive.tensor Nx.int64 (entry name) weights)
    in
    let shard i = entry (Printf.sprintf "ngram_embedding.shard_%d.weight" i) in
    let make (type b) (dt : (float, b) Nx.dtype) =
      let rec shards i =
        match Nx_io.Archive.find (shard i) weights with
        | None when i > 0 -> []
        | _ ->
            Nx.place Nx.Host.on (Nx_io.Archive.float dt (shard i) weights)
            :: shards (i + 1)
      in
      Ngram.make cfg ~multipliers:(ints "layer_multipliers")
        ~sizes:(ints "ngram_heads_vocab_sizes")
        ~offsets:(ints "ngram_heads_offsets")
        (shards 0)
    in
    (* Another dtype than a float's is refused by the read at float32. *)
    match Nx_io.Archive.find (shard 0) weights with
    | Some (Nx.P x) -> (
        match Nx.dtype x with
        | Nx.Dtype.Float16 -> make Nx.float16
        | Nx.Dtype.Bfloat16 -> make Nx.bfloat16
        | Nx.Dtype.Float64 -> make Nx.float64
        | _ -> make Nx.float32)
    | None -> make Nx.float32
  in
  let layer_at i = Printf.sprintf "layers.%d" i in
  let ple_at = layer_at cfg.ple_layer in
  let layer i kind =
    let at = layer_at i in
    let mixer : _ Qwen4.mixer =
      match kind with
      | Config.Delta -> Delta (delta at)
      | Sparse -> Sparse (sparse at)
    in
    {
      Qwen4.mix_in = residual ~inject:true (at ^ ".attn_hyper_connection");
      mixer;
      mix_ffn = residual ~inject:true (at ^ ".mlp_hyper_connection");
      experts = experts at;
    }
  in
  {
    Qwen4.embed =
      {
        Embedding.table =
          place (float ~shape:[| cfg.vocab; cfg.dim |] "embed_tokens.weight");
      };
    ple = ple ple_at;
    layers = List.mapi layer (Array.to_list cfg.kinds);
    mix_out = residual ~inject:false "hyper_connection_mixer";
    head =
      linear
        (Nx_io.Archive.float ~shape:[| cfg.vocab; cfg.dim |] dt "lm_head.weight"
           weights);
    ngram = ngram ple_at;
  }

(* GGUF *)

let of_gguf ~placement (cfg : Config.t) dt g =
  Nx_io.Gguf.import
    (fun g ->
      let place x = Nx.place placement x in
      (* A matrix the model reads by products, held as the file stores it. *)
      let read dt ~shape name = Kaun_hf.gguf_weight ~shape dt name g in
      (* An array the model computes with elementwise, or reshapes, cast to
         [dt]. *)
      let cast dt ~shape name =
        Nx_io.Archive.float ~shape dt name (Nx_io.Gguf.tensors g)
      in
      let linear ~outputs ~inputs name =
        {
          Linear.w =
            place (read dt ~shape:[| outputs; inputs |] (name ^ ".weight"));
          b = None;
        }
      in
      let fixed ~shape name = place (cast Nx.float32 ~shape name) in
      let wide = cfg.streams * cfg.dim in
      let norm name =
        place
          (Nx.reshape [| cfg.streams; cfg.dim |]
             (cast Nx.float32 ~shape:[| wide |] (name ^ ".weight")))
      in
      (* A depthwise convolution's filters, [[| channels; taps |]] in the
         file. *)
      let conv ~channels ~taps name =
        {
          Conv.w =
            place
              (Nx.reshape [| channels; taps; 1 |]
                 (cast dt ~shape:[| channels; taps |] name));
          b = None;
        }
      in
      let residual ~inject at =
        {
          Residual.norm = norm (at ^ "_norm");
          down =
            (if inject then
               linear ~outputs:(cfg.rank + cfg.streams) ~inputs:wide
                 (at ^ "_down_inject")
             else linear ~outputs:cfg.rank ~inputs:wide (at ^ "_down"));
          up = linear ~outputs:wide ~inputs:cfg.rank (at ^ "_up");
        }
      in
      let delta at =
        let entry name = at ^ "." ^ name in
        let vh = cfg.v_heads and values = cfg.v_heads * cfg.v_dim in
        let channels = (2 * cfg.k_heads * cfg.k_dim) + values in
        {
          Delta_net.qkvz =
            linear ~outputs:(channels + values) ~inputs:cfg.dim
              (entry "attn_qkv_gate");
          ba = linear ~outputs:(2 * vh) ~inputs:cfg.dim (entry "ssm_beta_alpha");
          conv = conv ~channels ~taps:cfg.conv (entry "ssm_conv1d.weight");
          decay = fixed ~shape:[| vh |] (entry "ssm_a");
          dt_bias = fixed ~shape:[| vh |] (entry "ssm_dt.bias");
          norm =
            place (cast dt ~shape:[| cfg.v_dim |] (entry "ssm_norm.weight"));
          out = linear ~outputs:cfg.dim ~inputs:values (entry "ssm_out");
        }
      in
      let sparse at =
        let entry name = at ^ "." ^ name in
        let hd = cfg.head_dim and d = cfg.ix_dim in
        let head_norm n name = fixed ~shape:[| n |] (entry name ^ ".weight") in
        let ix name ~outputs =
          read dt ~shape:[| outputs; cfg.dim |] (entry name ^ ".weight")
        in
        {
          Sparse_attention.attention =
            {
              Attention.q =
                linear
                  ~outputs:(cfg.heads * 2 * hd)
                  ~inputs:cfg.dim (entry "attn_q");
              k =
                linear ~outputs:(cfg.kv_heads * hd) ~inputs:cfg.dim
                  (entry "attn_k");
              v =
                linear ~outputs:(cfg.kv_heads * hd) ~inputs:cfg.dim
                  (entry "attn_v");
              out =
                linear ~outputs:cfg.dim ~inputs:(cfg.heads * hd)
                  (entry "attn_output");
            };
          q_norm = head_norm hd "attn_q_norm";
          k_norm = head_norm hd "attn_k_norm";
          ix =
            {
              Linear.w =
                place
                  (Nx.concatenate ~axis:0
                     [
                       ix "indexer.q_proj" ~outputs:(cfg.ix_heads * d);
                       ix "indexer.k_proj" ~outputs:d;
                     ]);
              b = None;
            };
          ix_q_norm = head_norm d "indexer.q_norm";
          ix_k_norm = head_norm d "indexer.k_norm";
        }
      in
      let experts at =
        let entry name = at ^ "." ^ name in
        let e = cfg.experts and h = cfg.hidden and sh = cfg.shared_hidden in
        let stack ~shape name =
          place (read dt ~shape (entry name ^ ".weight"))
        in
        (* The shared expert's gate, stored as [[| dim |]] or [[| 1; dim |]].
           It joins the router, which is cast: a float vector has no matrix
           held as stored. *)
        let shared_gate =
          let name = entry "ffn_gate_inp_shexp.weight" in
          match (Nx_io.Gguf.info name g).shape with
          | [| d |] when d = cfg.dim ->
              Nx.reshape [| 1; d |] (cast dt ~shape:[| d |] name)
          | _ -> cast dt ~shape:[| 1; cfg.dim |] name
        in
        {
          Experts.router =
            {
              Linear.w =
                place
                  (Nx.concatenate ~axis:0
                     [
                       cast dt ~shape:[| e; cfg.dim |]
                         (entry "ffn_gate_inp.weight");
                       shared_gate;
                     ]);
              b = None;
            };
          gate = stack ~shape:[| e; h; cfg.dim |] "ffn_gate_exps";
          up = stack ~shape:[| e; h; cfg.dim |] "ffn_up_exps";
          down = stack ~shape:[| e; cfg.dim; h |] "ffn_down_exps";
          shared_gate =
            linear ~outputs:sh ~inputs:cfg.dim (entry "ffn_gate_shexp");
          shared_up = linear ~outputs:sh ~inputs:cfg.dim (entry "ffn_up_shexp");
          shared_down =
            linear ~outputs:cfg.dim ~inputs:sh (entry "ffn_down_shexp");
        }
      in
      let ple at =
        let entry name = at ^ "." ^ name in
        {
          Ple.key = linear ~outputs:wide ~inputs:cfg.ple_dim (entry "ple_key");
          value =
            linear ~outputs:cfg.dim ~inputs:cfg.ple_dim (entry "ple_value");
          norm_key = norm (entry "ple_norm_key");
          norm_query = norm (entry "ple_norm_query");
          norm_conv = norm (entry "ple_norm_conv");
          conv =
            conv ~channels:wide ~taps:cfg.ple_conv (entry "ple_conv1d.weight");
        }
      in
      (* The n-gram table, one array at the dtype the file stores a float array
         at, float32 for a packed one, on the host; its constants are
         metadata. *)
      let ngram =
        let name = "per_layer_token_embd.weight" in
        let ints k =
          let k = "qwen4exp.ple." ^ k in
          match List.assoc_opt k (Nx_io.Gguf.metadata g) with
          | Some (Array a) ->
              Array.map
                (function
                  | Nx_io.Gguf.Uint64 n | Int64 n -> n
                  | Uint8 n | Int8 n | Uint16 n | Int16 n | Uint32 n | Int32 n
                    ->
                      Int64.of_int n
                  | _ -> failwith ("GGUF: " ^ k ^ ": not an integer array"))
                a
          | _ -> failwith ("GGUF: " ^ k ^ ": missing or not an array")
        in
        (* Copied from the file: a step's rows hash the token just chosen, so
           none can be read ahead, and a row read from the file's pages waits on
           its storage. *)
        let make (type b) (dt : (float, b) Nx.dtype) =
          Ngram.make cfg ~multipliers:(ints "layer_multipliers")
            ~sizes:(ints "head_vocab_sizes") ~offsets:(ints "head_offsets")
            [ Nx.copy (Kaun_hf.gguf_weight dt name g) ]
        in
        match (Nx_io.Gguf.info name g).dtype with
        | F16 -> make Nx.float16
        | BF16 -> make Nx.bfloat16
        | F64 -> make Nx.float64
        | _ -> make Nx.float32
      in
      let blk i = Printf.sprintf "blk.%d" i in
      let layer i kind =
        let mixer : _ Qwen4.mixer =
          match kind with
          | Config.Delta -> Delta (delta (blk i))
          | Sparse -> Sparse (sparse (blk i))
        in
        {
          Qwen4.mix_in = residual ~inject:true (blk i ^ ".hc_attn");
          mixer;
          mix_ffn = residual ~inject:true (blk i ^ ".hc_ffn");
          experts = experts (blk i);
        }
      in
      {
        Qwen4.embed =
          {
            Embedding.table =
              place
                (read dt ~shape:[| cfg.vocab; cfg.dim |] "token_embd.weight");
          };
        ple = ple (blk cfg.ple_layer);
        layers = List.mapi layer (Array.to_list cfg.kinds);
        mix_out = residual ~inject:false "output_hc";
        head = linear ~outputs:cfg.vocab ~inputs:cfg.dim "output";
        ngram;
      })
    g
