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
  let residual at =
    let entry name ~shape = float ~shape (at ^ "." ^ name ^ ".weight") in
    let norm = read Nx.float32 ~shape:[| wide |] (at ^ ".hc_norm.weight") in
    let scale = Nx.reshape [| cfg.streams; cfg.dim |] (Nx.add_s norm 1.) in
    {
      Residual.norm = place scale;
      down =
        linear
          (Nx.concatenate ~axis:0
             [
               entry "input_mix_weight_down" ~shape:[| cfg.rank; wide |];
               entry "block_inject_weight" ~shape:[| cfg.streams; wide |];
             ]);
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
  let layer i kind =
    let at = Printf.sprintf "layers.%d" i in
    match kind with
    | Config.Sparse ->
        failwith
          (Printf.sprintf
             "Load.of_safetensors: layer %d: attention layers are not loaded \
              yet"
             i)
    | Delta ->
        {
          Qwen4.mix_in = residual (at ^ ".attn_hyper_connection");
          mixer = Delta (delta at);
          mix_ffn = residual (at ^ ".mlp_hyper_connection");
          experts = experts at;
        }
  in
  {
    Qwen4.embed =
      {
        Embedding.table =
          place (float ~shape:[| cfg.vocab; cfg.dim |] "embed_tokens.weight");
      };
    layers = List.mapi layer (Array.to_list cfg.kinds);
  }
