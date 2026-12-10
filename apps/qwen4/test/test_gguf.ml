(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Config.of_gguf and Load.of_gguf on the GGUF files llama.cpp's converter wrote
   of the small checkpoints, against Config.of_json and Load.of_safetensors on
   the checkpoints themselves.

   qwen4-decay's file holds every array at float32: its model is the safetensors
   model leaf for leaf, with the converter's forms (the norms' 1 + w, the
   decay's -exp A_log, the joined projections, the value heads' order) computed
   by the converter at float32, bit for bit but for the decay, within 3 float32
   steps, the sum of torch's and nx's exps' stated errors; and its n-gram table
   row for row. Its logits are compared with transformers' as test_layers
   compares the float checkpoints': with the exact recurrence's, within the
   tolerance the generator states (Fixture.tau). The configuration a file states
   is the checkpoint's, but for eps, which the file holds at float32. A file's
   metadata, written again with one key changed, is refused naming the key; a
   configuration the file's arrays do not match is refused naming an array.
   qwen4-sparse's file packs its arrays (test_packed); its configuration is
   compared here. *)

open Windtrap
open Fixture

let gguf name file =
  Nx_io_unix.load (Filename.concat (checkpoint_dir name) file) Nx_io.Gguf.decode
  |> Result.error_to_failure

let files =
  [ ("qwen4-decay", "model-f32.gguf"); ("qwen4-sparse", "model-q8_0.gguf") ]

(* Configurations as their fields' names and values, floats in hexadecimal. *)
let fields (c : Config.t) =
  let i name v = (name, string_of_int v) in
  let f name v = (name, Printf.sprintf "%h" v) in
  [
    i "vocab" c.vocab;
    i "dim" c.dim;
    i "streams" c.streams;
    i "rank" c.rank;
    ( "kinds",
      String.concat ""
        (Array.to_list
           (Array.map (function Config.Delta -> "D" | Sparse -> "S") c.kinds))
    );
    f "eps" c.eps;
    i "k_heads" c.k_heads;
    i "v_heads" c.v_heads;
    i "k_dim" c.k_dim;
    i "v_dim" c.v_dim;
    i "conv" c.conv;
    i "heads" c.heads;
    i "kv_heads" c.kv_heads;
    i "head_dim" c.head_dim;
    f "theta" c.theta;
    i "rotary" c.rotary;
    i "ix_heads" c.ix_heads;
    i "ix_dim" c.ix_dim;
    i "group" c.group;
    i "budget" c.budget;
    i "experts" c.experts;
    i "routed" c.routed;
    i "hidden" c.hidden;
    i "shared_hidden" c.shared_hidden;
    i "ple_layer" c.ple_layer;
    i "ple_conv" c.ple_conv;
    i "ple_dim" c.ple_dim;
    i "ngram" c.ngram;
    i "ngram_heads" c.ngram_heads;
    i "eos" c.eos;
  ]

let float32 x = Int32.float_of_bits (Int32.bits_of_float x)

let same_config (name, file) =
  test name (fun () ->
      let want, _ = checkpoint name in
      equal ~msg:"fields"
        (list (pair string string))
        (fields { want with eps = float32 want.eps })
        (fields (Config.of_gguf (gguf name file))))

(* A GGUF file of [metadata] and no array. *)
let metadata_only metadata =
  let b = Buffer.create 4096 in
  let i32 n = Buffer.add_int32_le b (Int32.of_int n) in
  let i64 n = Buffer.add_int64_le b (Int64.of_int n) in
  let str s =
    i64 (String.length s);
    Buffer.add_string b s
  in
  let rec tag : Nx_io.Gguf.value -> int = function
    | Uint8 _ -> 0
    | Int8 _ -> 1
    | Uint16 _ -> 2
    | Int16 _ -> 3
    | Uint32 _ -> 4
    | Int32 _ -> 5
    | Float32 _ -> 6
    | Bool _ -> 7
    | String _ -> 8
    | Array _ -> 9
    | Uint64 _ -> 10
    | Int64 _ -> 11
    | Float64 _ -> 12
  and value : Nx_io.Gguf.value -> unit = function
    | Uint8 n -> Buffer.add_uint8 b n
    | Int8 n -> Buffer.add_int8 b n
    | Uint16 n -> Buffer.add_uint16_le b n
    | Int16 n -> Buffer.add_int16_le b n
    | Uint32 n | Int32 n -> i32 n
    | Uint64 n | Int64 n -> Buffer.add_int64_le b n
    | Float32 x -> Buffer.add_int32_le b (Int32.bits_of_float x)
    | Float64 x -> Buffer.add_int64_le b (Int64.bits_of_float x)
    | Bool v -> Buffer.add_uint8 b (Bool.to_int v)
    | String s -> str s
    | Array a ->
        i32 (if Array.length a = 0 then 4 else tag a.(0));
        i64 (Array.length a);
        Array.iter value a
  in
  Buffer.add_string b "GGUF";
  i32 3;
  i64 0;
  i64 (List.length metadata);
  List.iter
    (fun (k, v) ->
      str k;
      i32 (tag v);
      value v)
    metadata;
  Nx_io.Gguf.decode ~name:"edited.gguf"
    (Rig.Buffer.of_string (Buffer.contents b))
  |> Result.error_to_failure

let decay_metadata =
  lazy (Nx_io.Gguf.metadata (gguf "qwen4-decay" "model-f32.gguf"))

(* The decay file's metadata with [key] set to [v], or removed for [None]. *)
let set key v () =
  let m = Lazy.force decay_metadata in
  let others = List.filter (fun (k, _) -> k <> key) m in
  match v with None -> others | Some v -> others @ [ (key, v) ]

let key k = "qwen4exp." ^ k
let uint n = Some (Nx_io.Gguf.Uint32 n)

let recurrent bools =
  Some (Nx_io.Gguf.Array (Array.map (fun v -> Nx_io.Gguf.Bool v) bools))

let config_refusals =
  [
    ( "another architecture",
      "general.architecture",
      set "general.architecture" (Some (String "llama")) );
    ( "missing hyper_connection.count",
      key "hyper_connection.count",
      set (key "hyper_connection.count") None );
    ( "a width not an integer",
      key "embedding_length",
      set (key "embedding_length") (Some (String "16")) );
    ( "a layer predicting the next tokens",
      key "nextn_predict_layers",
      set (key "nextn_predict_layers") (uint 1) );
    ( "another rotary schedule",
      key "rope.scaling.type",
      set (key "rope.scaling.type") (Some (String "yarn")) );
    ( "fewer layer kinds than layers",
      key "attention.recurrent_layers",
      set (key "attention.recurrent_layers") (recurrent [| true; true; false |])
    );
    ( "a compressed Gated DeltaNet layer",
      key "attention.compress_ratios",
      set
        (key "attention.compress_ratios")
        (Some
           (Array (Array.map (fun n -> Nx_io.Gguf.Uint32 n) [| 4; 0; 0; 4 |])))
    );
    ( "two n-gram layers",
      key "ple.layers",
      set (key "ple.layers") (Some (Array [| Uint32 1; Uint32 2 |])) );
    ( "values wider than keys",
      key "attention.value_length",
      set (key "attention.value_length") (uint 32) );
    ( "a budget of part of a group",
      key "attention.indexer.top_k",
      set (key "attention.indexer.top_k") (uint 2046) );
    ( "an odd count of turned features",
      key "rope.dimension_count",
      set (key "rope.dimension_count") (uint 3) );
    ( "more turned features than an indexer head's",
      key "rope.dimension_count",
      set (key "rope.dimension_count") (uint 16) );
    ( "value heads not a multiple of key heads",
      key "ssm.time_step_rank",
      set (key "ssm.time_step_rank") (uint 5) );
    ( "values the value heads do not divide",
      key "ssm.inner_size",
      set (key "ssm.inner_size") (uint 33) );
    ( "n-grams of one token",
      key "ple.ngram_size",
      set (key "ple.ngram_size") (uint 1) );
    ( "no head an n-gram",
      key "ple.heads_per_ngram",
      set (key "ple.heads_per_ngram") (uint 0) );
    ("no key heads", key "ssm.group_count", set (key "ssm.group_count") (uint 0));
    ( "a negative count",
      key "expert_count",
      set (key "expert_count") (Some (Int32 (-1))) );
    ( "a count past max_int",
      key "expert_count",
      set (key "expert_count") (Some (Uint64 Int64.max_int)) );
  ]

(* The arrays of [m] by path, as float32 values. *)
let leaves (m : ((float, Nx.float32_elt, Nx.host) Nx.t, Nx.host) Qwen4.t) =
  List.rev
    (Nx.Ptree.fold
       (Nx.Ptree.instantiate (module Qwen4))
       (fun p t acc -> (Nx.Ptree.Path.to_string p, flat t) :: acc)
       m [])

(* Every row of [m]'s n-gram table, read as each head's. *)
let table (cfg : Config.t) rows (m : _ Qwen4.t) =
  let heads = (cfg.ngram - 1) * cfg.ngram_heads in
  Ngram.rows m.ngram Nx.float32
    (Nx.init Nx.int64 [| rows; heads |] (fun i -> Int64.of_int i.(0)))

(* The logits after each token of [ids] in one call from an empty state. *)
let logits cfg m ids =
  let n = Array.length ids in
  let room = room ~lanes:1 n in
  let pass =
    cached cfg ~rope:(rope cfg) m
      (empty cfg Nx.float32 room ~context:n)
      (piece room 0 n) (ids_tensor [| ids |])
  in
  Qwen4.logits cfg m pass.outputs.(Array.length pass.outputs - 1)

let decay =
  lazy
    (let cfg, m = model Nx.float32 "qwen4-decay" in
     let g = gguf "qwen4-decay" "model-f32.gguf" in
     (cfg, m, g, Load.of_gguf ~placement:Nx.Host.on cfg Nx.float32 g))

(* The greatest distance between [want] and [got] in float32 values: 0 for the
   same bits, 1 for neighbours. *)
let ulps want got =
  let order x =
    let b = Int64.of_int32 (Int32.bits_of_float x) in
    if Int64.compare b 0L >= 0 then b
    else Int64.sub (Int64.of_int32 Int32.min_int) b
  in
  Array.fold_left max 0
    (Array.map2
       (fun w g -> Int64.to_int (Int64.abs (Int64.sub (order w) (order g))))
       want got)

let float_file =
  [
    test "every leaf, the decay within 3 float32 steps" (fun () ->
        let _, m, _, m' = Lazy.force decay in
        let want = leaves m and got = leaves m' in
        equal ~msg:"leaves" (list string) (List.map fst want) (List.map fst got);
        List.iter2
          (fun (p, w) (_, g) ->
            (* The converter computes -exp A_log with torch's float32 exp on the
               CPU, SLEEF's, within 1 ulp of e^x; the safetensors loader with
               Nx.exp, within 2. Each lies within its ulps of e^x, so the two
               lie at most 3 float32 steps apart. *)
            if String.ends_with ~suffix:".decay" p then
              less ~msg:p int ~than:4 (ulps w g)
            else equal ~msg:p (array float_exact) w g)
          want got);
    test "the n-gram table, bit for bit" (fun () ->
        let cfg, m, g, m' = Lazy.force decay in
        let rows =
          (Nx_io.Gguf.info "per_layer_token_embd.weight" g).shape.(0)
        in
        same "rows" (table cfg rows m) (table cfg rows m'));
    test "logits" (fun () ->
        let cfg, _, _, m = Lazy.force decay in
        let fx = load "qwen4-decay" in
        let at = Printf.sprintf "prompts.long.%s" in
        next_logits ~tol:(tau fx)
          ~want:(tensor fx (at "exact.logits"))
          ~argmax:(ints fx (at "exact.logits_argmax"))
          (ints fx (at "positions"))
          (logits cfg m (ints fx (at "ids"))));
  ]

(* The decay checkpoint's configuration changed by [edit]. *)
let load_refusal (case, sub, edit) =
  test case (fun () ->
      let cfg, _, g, _ = Lazy.force decay in
      raises_match (Exn.failure ~sub) (fun () ->
          Load.of_gguf ~placement:Nx.Host.on (edit cfg) Nx.float32 g))

let load_refusals =
  [
    ( "a missing array",
      "blk.4.",
      fun (c : Config.t) -> { c with kinds = Array.append c.kinds [| Delta |] }
    );
    ( "an array never read",
      "blk.3.",
      fun (c : Config.t) -> { c with kinds = Array.sub c.kinds 0 3 } );
    ( "another shape",
      "_exps.weight",
      fun (c : Config.t) -> { c with hidden = c.hidden + 1 } );
  ]

let () =
  run "GGUF"
    [
      group "Config.of_gguf"
        (List.map same_config files
        @ [
            cases "refusals"
              ~id:(fun (case, _, _) -> case)
              config_refusals
              (fun (_, sub, metadata) ->
                raises_match (Exn.failure ~sub) (fun () ->
                    Config.of_gguf (metadata_only (metadata ()))));
          ]);
      group "a float32 file" float_file;
      group "Load.of_gguf refuses" (List.map load_refusal load_refusals);
    ]
  |> exit
