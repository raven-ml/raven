(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Writes a GPT-2 small enough to train in a test, as train.exe reads one: its
   config.json, its weights in Hugging Face's layout, and a token file of 100
   ids below its vocabulary. *)

let vocab = 64
let positions = 16
let embd = 8
let layers = 2
let inner = 32

let config =
  Printf.sprintf
    {|{"vocab_size": %d, "n_positions": %d, "n_embd": %d, "n_layer": %d, "n_head": 2, "n_inner": %d}|}
    vocab positions embd layers inner

let () =
  let key = ref (Nx.Rng.key 0) in
  let normal shape =
    let ks = Nx.Rng.split !key in
    key := ks.(0);
    Nx.P (Nx.mul_s (Nx.Rng.normal ~key:ks.(1) Nx.float32 shape) 0.02)
  in
  let norm name =
    [
      (name ^ ".weight", Nx.P (Nx.ones Nx.float32 [| embd |]));
      (name ^ ".bias", Nx.P (Nx.zeros Nx.float32 [| embd |]));
    ]
  in
  let linear name inputs outputs =
    [
      (name ^ ".weight", normal [| inputs; outputs |]);
      (name ^ ".bias", Nx.P (Nx.zeros Nx.float32 [| outputs |]));
    ]
  in
  let block i =
    let at s = Printf.sprintf "h.%d.%s" i s in
    List.concat
      [
        norm (at "ln_1");
        linear (at "attn.c_attn") embd (3 * embd);
        linear (at "attn.c_proj") embd embd;
        norm (at "ln_2");
        linear (at "mlp.c_fc") embd inner;
        linear (at "mlp.c_proj") inner embd;
      ]
  in
  let entries =
    [
      ("wte.weight", normal [| vocab; embd |]);
      ("wpe.weight", normal [| positions; embd |]);
    ]
    @ List.concat_map block (List.init layers Fun.id)
    @ norm "ln_f"
  in
  Nx_io_unix.save "model.safetensors"
    (Nx_io.Safetensors.encode (Nx_io.Archive.of_list entries))
  |> Result.error_to_failure;
  Out_channel.with_open_bin "config.json" (fun oc -> output_string oc config);
  Nx_io_unix.save "tokens.npy"
    (Nx_io.Npy.encode
       (Nx.init Nx.int32 [| 100 |] (fun i ->
            Int32.of_int (i.(0) * 37 mod vocab))))
  |> Result.error_to_failure
