(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What Llama's walk visits: its leaf paths and reports, with a tied and an
   untied head. *)

open Windtrap

let cfg ~tied : Nx.host Llama.config =
  {
    vocab_size = 11;
    dim = 8;
    n_layers = 2;
    n_heads = 2;
    n_kv_heads = 1;
    head_dim = 4;
    hidden_dim = 16;
    norm_eps = 1e-5;
    rope = Kaun.Rope.make ~head_dim:4 ~context:64 ();
    tied;
  }

let visits s x =
  List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) (Nx.Ptree.visits s x)

let leaf p = p ^ ": a leaf"
let linear p = [ leaf (p ^ ".w"); p ^ ".b: None" ]

let block i =
  let at s = Printf.sprintf "blocks.%d.%s" i s in
  List.concat
    [
      [ leaf (at "attn_norm.gamma") ];
      linear (at "attn.q");
      linear (at "attn.k");
      linear (at "attn.v");
      linear (at "attn.out");
      [ leaf (at "ffn_norm.gamma") ];
      linear (at "gate");
      linear (at "up");
      linear (at "down");
    ]

let body =
  List.concat
    [
      [ leaf "tok.table"; "blocks: length 2" ];
      block 0;
      block 1;
      [ leaf "norm.gamma" ];
    ]

let test_params () =
  let params = Nx.Ptree.instantiate (module Llama.Params) in
  equal ~msg:"a tied head" (list string) (body @ [ "head: None" ])
    (visits params (Llama.make ~key:(Nx.Rng.key 0) (cfg ~tied:true)));
  equal ~msg:"an untied head" (list string)
    (body @ ("head: Some" :: linear "head"))
    (visits params (Llama.make ~key:(Nx.Rng.key 0) (cfg ~tied:false)))

(* GGUF files *)

let le n bytes =
  String.init bytes (fun i -> Char.chr ((n lsr (8 * i)) land 0xff))

let u64 n = le n 8
let gstring s = u64 (String.length s) ^ s
let align n = (n + 31) / 32 * 32

(* Metadata values by the specification's table of types. *)
let kv_u32 key n = gstring key ^ le 4 4 ^ le n 4

let kv_f32 key x =
  gstring key ^ le 6 4 ^ le (Int32.to_int (Int32.bits_of_float x)) 4

let kv_string key s = gstring key ^ le 8 4 ^ gstring s

(* A GGUF file of [kvs] and [tensors], each a name, a type tag, a logical shape
   and its bytes, every data start aligned to 32. *)
let gguf_file kvs tensors =
  let offsets, _ =
    List.fold_left
      (fun (offs, next) (_, _, _, data) ->
        (align next :: offs, align next + String.length data))
      ([], 0) tensors
  in
  let offsets = List.rev offsets in
  let info (name, tag, shape, _) off =
    gstring name
    ^ le (Array.length shape) 4
    ^ String.concat "" (List.rev_map u64 (Array.to_list shape))
    ^ le tag 4 ^ u64 off
  in
  let header =
    "GGUF" ^ le 3 4
    ^ u64 (List.length tensors)
    ^ u64 (List.length kvs)
    ^ String.concat "" kvs
    ^ String.concat "" (List.map2 info tensors offsets)
  in
  let data = Buffer.create 4096 in
  List.iter2
    (fun (_, _, _, bytes) off ->
      Buffer.add_string data (String.make (off - Buffer.length data) '\000');
      Buffer.add_string data bytes)
    tensors offsets;
  let start = align (String.length header) in
  header
  ^ String.make (start - String.length header) '\000'
  ^ Buffer.contents data

let with_gguf kvs tensors f =
  let path = Filename.temp_file "llama" ".gguf" in
  Fun.protect
    ~finally:(fun () -> Sys.remove path)
    (fun () ->
      Out_channel.with_open_bin path (fun oc ->
          output_string oc (gguf_file kvs tensors));
      f (Nx_io_unix.load path Nx_io.Gguf.decode |> Result.error_to_failure))

(* The storage formats, each with a range of integers it holds exactly at the
   scales [encode] writes: Q8_0 at d = 1, Q4_K at d = dmin = 1 with every
   sub-block's scale 1 and min 8, Q6_K at d = 1 with every scale 1. *)
type format = F32 | F16 | Q8_0 | Q4_K | Q6_K

let tag = function F32 -> 0 | F16 -> 1 | Q8_0 -> 8 | Q4_K -> 12 | Q6_K -> 14

let range = function
  | F32 | F16 -> (-1024, 1024)
  | Q8_0 -> (-128, 127)
  | Q4_K -> (-8, 7)
  | Q6_K -> (-32, 31)

let one = 0x3c00

(* The float16 bits of an integer of magnitude below 2048. *)
let f16_of_int v =
  if v = 0 then 0
  else
    let a = abs v in
    let rec log2 e = if a lsr (e + 1) = 0 then e else log2 (e + 1) in
    let e = log2 0 in
    (if v < 0 then 0x8000 else 0)
    lor ((e + 15) lsl 10)
    lor ((a lsl (10 - e)) land 0x3ff)

(* The bytes of a row of values in [format], by ggml's block layouts
   (ggml-common.h). *)
let encode format (row : int array) =
  let b = Buffer.create 256 in
  let byte n = Buffer.add_char b (Char.chr (n land 0xff)) in
  let half n = Buffer.add_string b (le n 2) in
  let blocks size f =
    for i = 0 to (Array.length row / size) - 1 do
      f (Array.sub row (i * size) size)
    done
  in
  (match format with
  | F32 ->
      Array.iter
        (fun v ->
          Buffer.add_string b
            (le (Int32.to_int (Int32.bits_of_float (Float.of_int v))) 4))
        row
  | F16 -> Array.iter (fun v -> half (f16_of_int v)) row
  | Q8_0 ->
      blocks 32 (fun y ->
          half one;
          Array.iter byte y)
  | Q4_K ->
      blocks 256 (fun y ->
          half one;
          half one;
          List.iter byte [ 1; 1; 1; 1; 8; 8; 8; 8; 0x81; 0x81; 0x81; 0x81 ];
          for c = 0 to 3 do
            for l = 0 to 31 do
              let q i = y.((64 * c) + i) + 8 in
              byte (q l lor (q (l + 32) lsl 4))
            done
          done)
  | Q6_K ->
      blocks 256 (fun y ->
          let q i = y.(i) + 32 in
          let ql = Bytes.make 128 '\000' and qh = Bytes.make 64 '\000' in
          let set bs i n = Bytes.set bs i (Char.chr n) in
          for h = 0 to 1 do
            for l = 0 to 31 do
              let q0 = q ((128 * h) + l) and q1 = q ((128 * h) + l + 32) in
              let q2 = q ((128 * h) + l + 64) and q3 = q ((128 * h) + l + 96) in
              set ql ((64 * h) + l) (q0 land 15 lor ((q2 land 15) lsl 4));
              set ql ((64 * h) + l + 32) (q1 land 15 lor ((q3 land 15) lsl 4));
              set qh
                ((32 * h) + l)
                ((q0 lsr 4)
                lor ((q1 lsr 4) lsl 2)
                lor ((q2 lsr 4) lsl 4)
                lor ((q3 lsr 4) lsl 6))
            done
          done;
          Buffer.add_bytes b ql;
          Buffer.add_bytes b qh;
          for _ = 1 to 16 do
            byte 1
          done;
          half one));
  Buffer.contents b

(* A model whose every width is a whole number of Q4_K and Q6_K blocks. *)
let dim = 256
let heads = 4
let kv_heads = 2
let head_dim = dim / heads
let hidden = 256
let vocab = 3
let n_layers = 3
let context = 32

let metadata =
  [
    kv_string "general.architecture" "llama";
    kv_u32 "llama.context_length" context;
    kv_u32 "llama.embedding_length" dim;
    kv_u32 "llama.block_count" n_layers;
    kv_u32 "llama.feed_forward_length" hidden;
    kv_u32 "llama.rope.dimension_count" head_dim;
    kv_u32 "llama.attention.head_count" heads;
    kv_u32 "llama.attention.head_count_kv" kv_heads;
    kv_f32 "llama.attention.layer_norm_rms_epsilon" 1e-5;
    kv_f32 "llama.rope.freq_base" 500.;
  ]

(* Each layer's projections, [q; k; v; out; gate; up; down], in formats that
   give the reordered q and k each format. *)
let layer_formats =
  [|
    [| Q8_0; Q4_K; Q6_K; F16; F32; Q8_0; Q4_K |];
    [| Q4_K; Q6_K; Q8_0; Q6_K; F16; Q4_K; Q8_0 |];
    [| Q6_K; F16; F32; Q4_K; Q8_0; Q6_K; F16 |];
  |]

(* llama.cpp's reordering of a head's q or k rows: its row 2j + c is
   HuggingFace's row c * head_dim / 2 + j. *)
let pair_rows ~heads rows (m : int array array) =
  let half = rows / heads / 2 in
  Array.init rows (fun r ->
      let h = r / (2 * half) and j = r mod (2 * half) / 2 and c = r mod 2 in
      m.((h * 2 * half) + (c * half) + j))

(* [convert st] is a model's GGUF tensors and the HuggingFace archive of the
   same values, drawn from [st]. *)
let convert st =
  let tensors = ref [] and hf = ref [] in
  let entry ?heads format ~gguf ~name shape =
    let lo, hi = range format in
    let rows = shape.(0)
    and cols = if Array.length shape = 1 then 1 else shape.(1) in
    let m =
      Array.init rows (fun _ ->
          Array.init cols (fun _ -> lo + Random.State.int st (hi - lo + 1)))
    in
    let stored =
      match heads with None -> m | Some heads -> pair_rows ~heads rows m
    in
    let bytes =
      if Array.length shape = 1 then
        encode format (Array.map (fun r -> r.(0)) stored)
      else String.concat "" (Array.to_list (Array.map (encode format) stored))
    in
    tensors := (gguf ^ ".weight", tag format, shape, bytes) :: !tensors;
    let values = Array.map Float.of_int (Array.concat (Array.to_list m)) in
    hf := (name ^ ".weight", Nx.P (Nx.create Nx.float32 shape values)) :: !hf
  in
  entry Q4_K ~gguf:"token_embd" ~name:"model.embed_tokens" [| vocab; dim |];
  for i = 0 to n_layers - 1 do
    let f = layer_formats.(i) in
    let gguf s = Printf.sprintf "blk.%d.%s" i s in
    let name s = Printf.sprintf "model.layers.%d.%s" i s in
    let matrix ?heads k g n shape =
      entry ?heads f.(k) ~gguf:(gguf g) ~name:(name n) shape
    in
    entry F32 ~gguf:(gguf "attn_norm") ~name:(name "input_layernorm") [| dim |];
    matrix ~heads 0 "attn_q" "self_attn.q_proj" [| dim; dim |];
    matrix ~heads:kv_heads 1 "attn_k" "self_attn.k_proj"
      [| kv_heads * head_dim; dim |];
    matrix 2 "attn_v" "self_attn.v_proj" [| kv_heads * head_dim; dim |];
    matrix 3 "attn_output" "self_attn.o_proj" [| dim; dim |];
    entry F32 ~gguf:(gguf "ffn_norm")
      ~name:(name "post_attention_layernorm")
      [| dim |];
    matrix 4 "ffn_gate" "mlp.gate_proj" [| hidden; dim |];
    matrix 5 "ffn_up" "mlp.up_proj" [| hidden; dim |];
    matrix 6 "ffn_down" "mlp.down_proj" [| dim; hidden |]
  done;
  entry F16 ~gguf:"output_norm" ~name:"model.norm" [| dim |];
  entry Q6_K ~gguf:"output" ~name:"lm_head" [| vocab; dim |];
  (List.rev !tensors, Nx_io.Archive.of_list !hf)

let host _ ~axis:_ = Nx.Host.on

(* A room of [n] slots a store, on the host. *)
let room n = Kaun.Cache_index.room ~cut:host Nx.Host.on (Counts (fun _ -> n))

(* The index of lanes of [context] positions, lane [b] holding [lens.(b)] tokens
   at positions [from.(b)] on, padded on the left to the longest. *)
let lanes ~context ?from lens =
  let batch = Array.length lens in
  let seq = Array.fold_left max 1 lens in
  let from = Option.value from ~default:(Array.make batch 0) in
  let pos =
    Nx.init Nx.int64 [| batch; seq |] (fun i ->
        let b = i.(0) and pad = seq - lens.(i.(0)) in
        Int64.of_int (if i.(1) < pad then -1 else from.(b) + i.(1) - pad))
  in
  Kaun.Cache_index.lanes
    (Kaun.Cache_index.room Nx.Host.on (Lanes { batch; length = context }))
    pos

(* Each leaf's name and values. *)
let leaves p =
  let a =
    Nx_io.Archive.of_value (Nx.Ptree.instantiate (module Llama.Params)) p
  in
  List.map
    (fun name ->
      let shape =
        match Nx_io.Archive.find name a with
        | Some (Nx.P t) -> Nx.shape t
        | None -> [||]
      in
      (name, Nx.to_array (Nx_io.Archive.float ~shape Nx.float64 name a)))
    (Nx_io.Archive.names a)

let test_import =
  prop ~count:8 "a converted file loads as the HuggingFace one" Gen.nat
    (fun seed ->
      let tensors, hf = convert (Random.State.make [| seed |]) in
      with_gguf metadata tensors (fun g ->
          let cfg = Llama.config_of_gguf g in
          equal
            (list (pair string (array float_exact)))
            (leaves (Llama.of_hf ~placement:host cfg Nx.float32 hf))
            (leaves (Llama.of_gguf ~placement:host cfg Nx.float32 g))))

let summary (c : _ Llama.config) =
  ( [
      c.vocab_size;
      c.dim;
      c.n_layers;
      c.n_heads;
      c.n_kv_heads;
      c.head_dim;
      c.hidden_dim;
      Kaun.Rope.context c.rope;
    ],
    c.tied )

let frequencies ~theta =
  Kaun.Rope.frequencies (Kaun.Rope.make ~theta ~head_dim ~context ())

let test_config () =
  let tensors, _ = convert (Random.State.make [| 0 |]) in
  with_gguf metadata tensors (fun g ->
      let cfg = Llama.config_of_gguf g in
      equal
        (pair (list int) bool)
        ( [ vocab; dim; n_layers; heads; kv_heads; head_dim; hidden; context ],
          false )
        (summary cfg);
      equal ~msg:"norm_eps" float_exact
        (Int32.float_of_bits (Int32.bits_of_float 1e-5))
        cfg.norm_eps;
      equal ~msg:"the standard schedule at the file's base" (array float_exact)
        (frequencies ~theta:500.)
        (Kaun.Rope.frequencies cfg.rope))

(* A tied file, without output.weight, that names its vocabulary and stores
   Llama 3's divisors of the standard frequencies. *)
let test_llama3_config () =
  let divisors =
    Array.init (head_dim / 2) (fun i -> Float.of_int (1 lsl (i mod 4)))
  in
  let tensors =
    [
      ( "token_embd.weight",
        tag F16,
        [| vocab; dim |],
        encode F16 (Array.make (vocab * dim) 0) );
      ( "rope_freqs.weight",
        tag F32,
        [| head_dim / 2 |],
        encode F32 (Array.map int_of_float divisors) );
    ]
  in
  with_gguf (kv_u32 "llama.vocab_size" 7 :: metadata) tensors (fun g ->
      let cfg = Llama.config_of_gguf g in
      equal
        (pair (list int) bool)
        ([ 7; dim; n_layers; heads; kv_heads; head_dim; hidden; context ], true)
        (summary cfg);
      equal ~msg:"the standard frequencies over the divisors"
        (array float_exact)
        (Array.map2 ( /. ) (frequencies ~theta:500.) divisors)
        (Kaun.Rope.frequencies cfg.rope))

let without key = List.filter (fun kv -> kv <> key) metadata

let test_config_errors =
  cases ~id:fst "metadata the import rejects"
    [
      ( "another architecture",
        ( kv_string "general.architecture" "gpt2"
          :: without (kv_string "general.architecture" "llama"),
          "llama GGUF: architecture gpt2, llama expected" ) );
      ( "a missing key",
        ( without (kv_u32 "llama.block_count" n_layers),
          "llama GGUF: missing llama.block_count" ) );
      ( "a rotary scaling",
        ( kv_string "llama.rope.scaling.type" "linear" :: metadata,
          "llama GGUF: unsupported llama.rope.scaling.type linear" ) );
      ( "a partial rotary",
        ( kv_u32 "llama.rope.dimension_count" 32
          :: without (kv_u32 "llama.rope.dimension_count" head_dim),
          "llama GGUF: llama.rope.dimension_count 32 rotates part of a head of \
           64" ) );
    ]
    (fun (_, (kvs, message)) ->
      let tensors, _ = convert (Random.State.make [| 0 |]) in
      with_gguf kvs tensors (fun g ->
          raises (Failure message) (fun () -> Llama.config_of_gguf g)))

(* A block format nx_quant does not decode, Q4_0 (tag 2, 18 bytes per 32
   values). *)
let test_unknown_format () =
  let tensors, _ = convert (Random.State.make [| 0 |]) in
  let v = "blk.0.attn_v.weight" in
  let tensors =
    List.map
      (fun ((name, _, shape, _) as t) ->
        if name <> v then t
        else
          (name, 2, shape, String.make (shape.(0) * shape.(1) / 32 * 18) '\000'))
      tensors
  in
  with_gguf metadata tensors (fun g ->
      let cfg = Llama.config_of_gguf g in
      raises
        (Failure
           (v
          ^ ": not a float16, bfloat16, float32, float64, Q8_0, Q4_K or Q6_K \
             entry"))
        (fun () -> Llama.of_gguf ~placement:host cfg Nx.float32 g))

(* Forward passes *)

let dtypes = Llama.[ Dtype Nx.float32; Dtype Nx.float16; Dtype Nx.bfloat16 ]
let dtype_name (Llama.Dtype dt) = Nx.Dtype.name dt
let of_floats dt shape xs = Nx.cast dt (Nx.create Nx.float64 shape xs)

(* A tensor as its shape and its elements' bits. *)
let value = pair (array int) (array float_exact)
let value_of t = (Nx.shape t, Nx.to_array (Nx.cast Nx.float64 t))

(* A model at [dt] of parameters in [-1, 1), drawn from [st]. *)
let model st dt cfg =
  let params = Nx.Ptree.instantiate (module Llama.Params) in
  let draw _ x =
    let shape = Nx.shape x in
    let n = Array.fold_left ( * ) 1 shape in
    of_floats (Nx.dtype x) shape
      (Array.init n (fun _ -> Random.State.float st 2. -. 1.))
  in
  Nx.Ptree.cast
    (module Llama.Params)
    dt
    (Nx.Ptree.map params draw (Llama.make ~key:(Nx.Rng.key 0) cfg))

(* A tied model's head is its final norm, then the linear layer whose weight is
   the model's token table. *)
let test_tied_head =
  cases ~id:dtype_name
    "a tied model's logits are the normed stream times the token table's \
     transpose"
    dtypes (fun (Llama.Dtype dt) ->
      let st = Random.State.make [| 5 |] in
      let cfg = cfg ~tied:true in
      let p = model st dt cfg in
      let h =
        of_floats dt [| 2; 3; cfg.dim |]
          (Array.init
             (2 * 3 * cfg.dim)
             (fun _ -> Random.State.float st 2. -. 1.))
      in
      let normed = Kaun.Rms_norm.apply ~eps:cfg.norm_eps p.norm h in
      equal value
        (value_of (Nx.matmul normed (Nx.transpose p.tok.table)))
        (value_of (Llama.logits cfg p h)))

(* [Llama.block] folded over the blocks and their caches, from the tokens'
   embeddings. *)
let fold cfg (p : _ Llama.params) caches index ids =
  let x, rev =
    List.fold_left2
      (fun (x, cs) b c ->
        let x, c = Llama.block cfg b c index x in
        (x, c :: cs))
      (Kaun.Embedding.apply p.tok ids, [])
      p.blocks caches
  in
  (x, List.rev rev)

(* A stream and its caches' keys and values. *)
let state = pair value (list (pair value value))

let state_of (x, caches) =
  ( value_of x,
    List.map
      (fun (c : _ Kaun.Attention.Cache.t) ->
        (value_of c.keys, value_of c.values))
      caches )

(* A model drawn from [seed] and the lengths of its lanes' prompts, fed whole or
   through caches. *)
type folded = {
  dtype : Llama.dtype;
  seed : int;
  lens : int array;
  whole : bool;
}

let pp_folded ppf c =
  Format.fprintf ppf "%s, seed %d, lanes of [%a] tokens, %s"
    (dtype_name c.dtype) c.seed
    Format.(pp_print_array ~pp_sep:pp_print_space pp_print_int)
    c.lens
    (if c.whole then "whole" else "cached")

let folded =
  let open Gen in
  with_pp pp_folded
  @@ let+ dtype = of_list dtypes
     and+ seed = nat
     and+ lens =
       frequency
         [
           (1, constant [| 1 |]);
           (5, array ~size:(int_range 1 3) (int_range 1 5));
         ]
     and+ whole = bool in
     { dtype; seed; lens; whole }

(* [Llama.cached] is the fold of [Llama.block], and [Llama.hidden] that fold
   over the whole index and empty caches: the stream and the caches, bit for
   bit. Through caches, the prompts are fed ragged, then one more token a lane,
   which reads what the prompts wrote. *)
let law_block_fold (c : folded) =
  let (Llama.Dtype dt) = c.dtype in
  let batch = Array.length c.lens in
  let seq = Array.fold_left max 0 c.lens in
  List.iter (fun d -> cover ("at " ^ dtype_name d) (d == c.dtype)) dtypes;
  cover "the whole index" c.whole;
  cover "through caches" (not c.whole);
  cover "one lane of one token" (c.lens = [| 1 |]);
  cover "ragged lanes" ((not c.whole) && Array.exists (fun l -> l < seq) c.lens);
  let st = Random.State.make [| c.seed |] in
  let cfg = cfg ~tied:true in
  let p = model st dt cfg in
  let ids s =
    Nx.create Nx.int64 [| batch; s |]
      (Array.init (batch * s) (fun _ ->
           Int64.of_int (Random.State.int st cfg.vocab_size)))
  in
  let same caches index ids =
    let got = fold cfg p caches index ids in
    equal state (state_of (Llama.cached cfg p caches index ids)) (state_of got);
    got
  in
  if c.whole then
    let ids = ids seq in
    let index, room = Kaun.Cache_index.whole ids in
    let nothing = Llama.state cfg dt room in
    let x, _ = same nothing index ids in
    equal ~msg:"hidden" value (value_of (Llama.hidden cfg p ids)) (value_of x)
  else
    let context = seq + 1 in
    let empty = Llama.state cfg dt (room (batch * context)) in
    let _, caches = same empty (lanes ~context c.lens) (ids seq) in
    let next = lanes ~context ~from:c.lens (Array.make batch 1) in
    ignore (same caches next (ids 1))

(* Against transformers

   Each case of golden/ is a model of one layer as transformers 5.25.1's
   save_pretrained writes it, a stream of two lanes of 20 tokens, and what
   transformers' LlamaDecoderLayer makes of it under a causal mask, in float64
   (gen/block.py). *)

let golden = Filename.concat (Sys.getcwd ()) "golden"
let reference_cases = [ "default"; "llama3" ]

let read_json path =
  In_channel.with_open_bin path In_channel.input_all
  |> Jsont_bytesrw.decode_string Jsont.json
  |> Result.fold ~ok:Fun.id ~error:failwith

(* The case's config.json, its layer at [dt], and its expected entries. *)
let reference case dt =
  let file f = Filename.concat (Filename.concat golden case) f in
  let json = read_json (file "config.json") in
  let cfg = Llama.config_of_json json in
  let p = Llama.from_file ~placement:host cfg dt (file "model.safetensors") in
  let expected =
    Nx_io_unix.load (file "expected.safetensors") Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  (json, cfg, List.hd p.blocks, expected)

(* transformers computes the norms, the rotary angles and the softmax in float32
   whatever the model's dtype, and a float32 block rounds everywhere: the two
   differ by float32 roundings. The largest gap measured is 1.3e-6 at float64
   and 2.2e-6 at float32, on outputs up to 4.8; the standard schedule in place
   of the file's moves an output by 2.4 or more. *)
let near_reference = float 2e-5
let reference_value = pair (array int) (array near_reference)

(* What a float32 or float64 block makes of a whole stream. *)
let test_reference =
  cases
    ~id:(fun (case, d) -> case ^ " at " ^ dtype_name d)
    "a block computes what transformers' decoder layer computes"
    (List.concat_map
       (fun case ->
         List.map
           (fun d -> (case, d))
           Llama.[ Dtype Nx.float64; Dtype Nx.float32 ])
       reference_cases)
    (fun (case, Llama.Dtype dt) ->
      let _, cfg, b, expected = reference case dt in
      let x = Nx_io.Archive.float dt "x" expected in
      let index, room = Kaun.Cache_index.whole x in
      let nothing = Llama.state cfg dt room in
      let y, _ = Llama.block cfg b (List.hd nothing) index x in
      equal reference_value
        (value_of (Nx_io.Archive.float Nx.float64 "y" expected))
        (value_of y))

(* The stream's tokens but the last through a cache, then the last, which reads
   what the others wrote. *)
let test_reference_cached =
  cases ~id:Fun.id
    "a block fed through its cache computes what transformers' decoder layer \
     computes"
    reference_cases (fun case ->
      let _, cfg, b, expected = reference case Nx.float64 in
      let x = Nx_io.Archive.float Nx.float64 "x" expected in
      let batch = Nx.dim 0 x and seq = Nx.dim 1 x in
      let cache = List.hd (Llama.state cfg Nx.float64 (room (batch * seq))) in
      let first, cache =
        Llama.block cfg b cache
          (lanes ~context:seq (Array.make batch (seq - 1)))
          (Nx.slice [ A; R (0, seq - 1) ] x)
      in
      let last, _ =
        Llama.block cfg b cache
          (lanes ~context:seq
             ~from:(Array.make batch (seq - 1))
             (Array.make batch 1))
          (Nx.slice [ A; R (seq - 1, seq) ] x)
      in
      equal reference_value
        (value_of (Nx_io.Archive.float Nx.float64 "y" expected))
        (value_of (Nx.concatenate ~axis:1 [ first; last ])))

(* [json] as transformers 4 wrote it: the theta at the top and the rest of
   [rope_parameters] under [rope_scaling]. *)
let older (json : Jsont.json) =
  match json with
  | Jsont.Object (mems, meta) -> (
      match Jsont.Json.find_mem "rope_parameters" mems with
      | Some (_, Jsont.Object (params, pmeta)) ->
          let is name ((n, _), _) = n = name in
          let theta, rest = List.partition (is "rope_theta") params in
          let others =
            List.filter (fun m -> not (is "rope_parameters" m)) mems
          in
          let scaling =
            (Jsont.Json.name "rope_scaling", Jsont.Object (rest, pmeta))
          in
          Jsont.Object (others @ theta @ [ scaling ], meta)
      | _ -> failwith "no rope_parameters")
  | _ -> failwith "not an object"

(* Files that hold both layouts, written by hand; their frequencies are those of
   the config LlamaConfig.from_dict reads, as gen/block.py states. *)
let mixed_cases = [ "mixed_theta"; "mixed_both" ]

(* transformers computes its frequencies in float32. *)
let test_reference_schedule =
  cases ~id:Fun.id "the rotary schedule of config.json is transformers'"
    (reference_cases @ mixed_cases) (fun case ->
      let file f = Filename.concat (Filename.concat golden case) f in
      let cfg = Llama.config_of_json (read_json (file "config.json")) in
      let expected =
        Nx_io_unix.load (file "expected.safetensors") Nx_io.Safetensors.decode
        |> Result.error_to_failure
      in
      equal
        (array (float_rel ~rel:1e-6 ~abs:0.))
        (Nx.to_array (Nx_io.Archive.float Nx.float64 "inv_freq" expected))
        (Kaun.Rope.frequencies cfg.rope))

let test_older_layout =
  cases ~id:Fun.id
    "a config under rope_theta and rope_scaling reads as under rope_parameters"
    reference_cases (fun case ->
      let json, cfg, _, _ = reference case Nx.float64 in
      let old = Llama.config_of_json (older json) in
      equal ~msg:"the frequencies" (array float_exact)
        (Kaun.Rope.frequencies cfg.rope)
        (Kaun.Rope.frequencies old.rope);
      equal ~msg:"the rest" (pair (list int) bool) (summary cfg) (summary old))

(* Adapters

   A tied model at float64 whose table and block projections have adapters: what
   the adapted model computes against the model of merged matrices, which rounds
   in another order. *)

module Lora = Kaun.Lora
module T = Nx.Ptree

module Adapters = struct
  type ('a, 'd) t = (('a, 'd) Lora.t option, 'd) Llama.Params.t

  let walk c x = T.Walk.(under Llama.Params.walk (option Lora.walk)) c x
end

let f64 = Nx.float64

let adapters :
    ( ((Nx.host Nx.float64_t, Nx.host) Lora.t option, Nx.host) Llama.params,
      Nx.host )
    T.t =
  T.instantiate (module Adapters)

let scale = Lora.Alpha 4.

(* Rank 2 at the token table and rank 3 at each projection. *)
let ranks path =
  match List.rev (T.Path.segments path) with
  | Field "table" :: _ -> Some 2
  | Field "w" :: _ -> Some 3
  | _ -> None

(* A tied model and its adapters, the factors [b] drawn too so that the adapters
   change what the model computes. *)
let adapted_fixture () =
  let st = Random.State.make [| 7 |] in
  let cfg = cfg ~tied:true in
  let base = model st f64 cfg in
  let made =
    Lora.make (module Llama.Params) ~key:(Nx.Rng.key 1) ~ranks f64 base
  in
  let draw _ x =
    let n = Array.fold_left ( * ) 1 (Nx.shape x) in
    of_floats (Nx.dtype x) (Nx.shape x)
      (Array.init n (fun _ -> 0.4 *. (Random.State.float st 1. -. 0.5)))
  in
  (cfg, base, T.map adapters draw made)

let adapted base a = Lora.adapted (module Llama.Params) ~scale base a
let merged base a = Lora.merged (module Llama.Params) (adapted base a)
let forward cfg p ids = Llama.logits cfg p (Llama.hidden cfg p ids)
let loss y = Nx.mean (Nx.square y)
let prompt = Nx.create Nx.int64 [| 2; 4 |] [| 3L; 1L; 4L; 1L; 5L; 9L; 2L; 6L |]

(* Values that two orders of rounding give at float64. *)
let near = float_rel ~rel:1e-9 ~abs:1e-9
let near_value = pair (array int) (array near)

(* A structure's arrays by path. *)
let by_path s x =
  List.rev
    (T.fold s
       (fun path t acc -> (T.Path.to_string path, value_of t) :: acc)
       x [])

let near_leaves = list (pair string near_value)

let test_adapters_structure () =
  let _, base, ads = adapted_fixture () in
  equal ~msg:"the adapters' paths" (list string)
    (List.concat
       [
         [ "tok.table.a"; "tok.table.b" ];
         List.concat_map
           (fun i ->
             List.concat_map
               (fun m ->
                 List.map (Printf.sprintf "blocks.%d.%s.w.%s" i m) [ "a"; "b" ])
               [
                 "attn.q"; "attn.k"; "attn.v"; "attn.out"; "gate"; "up"; "down";
               ])
           [ 0; 1 ];
       ])
    (List.map fst (by_path adapters ads));
  let params = T.instantiate (module Llama.Params) in
  equal ~msg:"merged, against merge at each matrix"
    (list (pair string value))
    (by_path params
       (T.Payload.map2
          (module Llama.Params)
          (fun _ w l ->
            match l with None -> w | Some l -> Lora.merge ~scale l w)
          base ads))
    (by_path params (merged base ads))

let test_adapted_forward () =
  let cfg, base, ads = adapted_fixture () in
  let y = forward cfg (adapted base ads) prompt in
  equal ~msg:"against the merged model" near_value
    (value_of (forward cfg (merged base ads) prompt))
    (value_of y);
  not_equal ~msg:"against the model without adapters" near_value
    (value_of (forward cfg base prompt))
    (value_of y)

let merged_grad cfg base ads =
  Rune.grad adapters (fun a -> loss (forward cfg (merged base a) prompt)) ads

let test_adapted_grad () =
  let cfg, base, ads = adapted_fixture () in
  equal near_leaves
    (by_path adapters (merged_grad cfg base ads))
    (by_path adapters
       (Rune.grad adapters
          (fun a -> loss (forward cfg (adapted base a) prompt))
          ads))

(* Two ragged prompts through caches, then two more tokens a lane: each call's
   logits and the caches it leaves. *)
let decode cfg p =
  let context = 6 in
  let step (caches, from, outs) ids =
    let n = Nx.dim 1 ids in
    let lens = if n = 1 then [| 1; 1 |] else [| 4; 2 |] in
    let index = lanes ~context ~from lens in
    let h, caches = Llama.cached cfg p caches index ids in
    let out = (value_of (Llama.logits cfg p h), snd (state_of (h, caches))) in
    (caches, Array.map2 ( + ) from lens, out :: outs)
  in
  let ids shape xs = Nx.create Nx.int64 shape xs in
  let empty = Llama.state cfg f64 (room (2 * context)) in
  let _, _, outs =
    List.fold_left step
      (empty, [| 0; 0 |], [])
      [
        ids [| 2; 4 |] [| 3L; 1L; 4L; 1L; 0L; 0L; 5L; 9L |];
        ids [| 2; 1 |] [| 2L; 6L |];
        ids [| 2; 1 |] [| 5L; 3L |];
      ]
  in
  List.rev outs

let test_adapted_decode () =
  let cfg, base, ads = adapted_fixture () in
  equal
    (list (pair near_value (list (pair near_value near_value))))
    (decode cfg (merged base ads))
    (decode cfg (adapted base ads))

(* Fine-tuning

   The program's steps on a float32 model: its compiled step, the files of its
   state, PEFT's files through [Llama.targets], and the merged checkpoint. *)

module Tune = Llama_lora
module Peft = Kaun_hf.Peft

let f32 = Nx.float32
let tune_adapters : (Nx.host Tune.adapters, Nx.host) T.t = Tune.adapters ()
let tune_state : (Nx.host Tune.state, Nx.host) T.t = Tune.state ()
let lr = 1e-2

(* A float32 model and its adapters at rank 2, each [b] drawn so that the
   adapters change what the model computes. *)
let tune_fixture ~tied =
  let st = Random.State.make [| 11 |] in
  let cfg = cfg ~tied in
  let base = model st f32 cfg in
  let draw _ x =
    let n = Array.fold_left ( * ) 1 (Nx.shape x) in
    of_floats (Nx.dtype x) (Nx.shape x)
      (Array.init n (fun _ -> 0.4 *. (Random.State.float st 1. -. 0.5)))
  in
  let made = Tune.init ~key:(Nx.Rng.key 3) ~rank:2 base in
  (cfg, base, made, T.map tune_adapters draw made)

(* Batch [k]: two lanes of five tokens and the tokens that follow them, in a
   sequence that repeats every four tokens. *)
let tokens k =
  let ids off =
    Nx.create Nx.int64 [| 2; 5 |]
      (Array.init 10 (fun i -> Int64.of_int ((k + i + off) mod 4)))
  in
  (ids 0, ids 1)

(* [n] steps from batch [from], the state each gives and their losses. *)
let train step state ~from n =
  let rec go state k losses =
    if k = from + n then (state, List.rev losses)
    else
      let ids, labels = tokens k in
      let state, l = step state ids labels in
      go state (k + 1) (Nx.item [] l :: losses)
  in
  go state from []

let fresh made = Tune.start (T.map tune_adapters (fun _ x -> Nx.copy x) made)

(* What [Tune.step] states: one AdamW step at the rate [lr] and the default
   weight decay, on the mean cross-entropy of the adapted model's logits, and
   the loss before it. The reference computes it uncompiled, without remat, on
   the merged model. *)
let eager_step cfg base (a, opt) ids labels =
  let loss a =
    let p =
      Lora.merged
        (module Llama.Params)
        (Lora.adapted (module Llama.Params) ~scale base a)
    in
    Kaun.Loss.softmax_cross_entropy_sparse (forward cfg p ids) labels
  in
  let l, grads = Rune.value_and_grad tune_adapters loss a in
  let a, opt =
    Vega.adamw_step tune_adapters ~lr:(Vega.rate lr) opt ~params:a ~grads
  in
  ((a, opt), l)

(* The two sides round differently: the merged matrices once more, and the
   compiled program in its own order. At float32 the losses and the factors
   after a step agree within some of float32's roundings, 1e-6 of their size. A
   step without weight decay moves a factor by 1e-4 of its size, and one at
   another rate, with another scale or without a block's gradient, by more. *)
let near_step = pair (array int) (array (float_rel ~rel:2e-6 ~abs:1e-7))

let test_tune_step () =
  Compiled.here ();
  let cfg, base, _, ads = tune_fixture ~tied:true in
  let compiled, losses =
    train (Tune.step cfg ~scale ~lr base) (fresh ads) ~from:0 2
  in
  let eager, expected = train (eager_step cfg base) (fresh ads) ~from:0 2 in
  equal ~msg:"the losses" (list (float_rel ~rel:2e-6 ~abs:0.)) expected losses;
  equal ~msg:"the adapters after two steps"
    (list (pair string near_step))
    (by_path tune_adapters (fst eager))
    (by_path tune_adapters (fst compiled))

let test_tune_loss () =
  Compiled.here ();
  let cfg, base, made, _ = tune_fixture ~tied:true in
  let step = Tune.step cfg ~scale ~lr base in
  let _, losses = train step (Tune.start made) ~from:0 6 in
  less float_exact ~than:(List.hd losses) (List.nth losses 5)

let with_dir f =
  let dir = Filename.temp_dir "llama-lora" "" in
  let rm () =
    Array.iter (fun n -> Sys.remove (Filename.concat dir n)) (Sys.readdir dir);
    Sys.rmdir dir
  in
  Fun.protect ~finally:rm (fun () -> f dir)

(* Four steps in one run, and two steps, a save, a load into a fresh state and a
   fresh step, then two steps. *)
let test_tune_resume () =
  Compiled.here ();
  let cfg, base, made, _ = tune_fixture ~tied:true in
  let whole, losses =
    train (Tune.step cfg ~scale ~lr base) (fresh made) ~from:0 4
  in
  with_dir (fun dir ->
      let path = Filename.concat dir "state.safetensors" in
      let half, _ =
        train (Tune.step cfg ~scale ~lr base) (fresh made) ~from:0 2
      in
      Tune.save path half;
      let loaded = Tune.load path ~like:(fresh made) in
      let resumed, rest =
        train (Tune.step cfg ~scale ~lr base) loaded ~from:2 2
      in
      equal ~msg:"the last two losses" (list float_exact)
        (List.filteri (fun i _ -> i >= 2) losses)
        rest;
      equal ~msg:"the state"
        (list (pair string value))
        (by_path tune_state whole)
        (by_path tune_state resumed))

let tied_name tied = if tied then "tied" else "untied"

let test_peft_roundtrip =
  cases ~id:tied_name "PEFT's files hold the adapters, bit for bit"
    [ true; false ] (fun tied ->
      let cfg, base, _, ads = tune_fixture ~tied in
      let targets = Llama.targets cfg in
      with_dir (fun dir ->
          Peft.save dir
            (Peft.of_adapters
               (module Llama.Params)
               ~targets (Peft.empty ~scale) ads);
          let file = Peft.load f32 dir in
          equal ~msg:"the tie" bool tied file.tied;
          equal ~msg:"the adapters"
            (list (pair string value))
            (by_path tune_adapters ads)
            (by_path tune_adapters
               (Peft.to_adapters (module Llama.Params) ~targets file base))))

(* Values that float32 sums in two orders give. *)
let near32 = pair (array int) (array (float_rel ~rel:1e-5 ~abs:1e-5))

(* The model's checkpoint as [files] of [dir], each a list of entry names. *)
let write_checkpoint base dir files =
  let entries = Llama.to_hf base in
  List.map
    (fun (file, names) ->
      let path = Filename.concat dir file in
      Nx_io_unix.save path
        (Nx_io.Safetensors.encode
           ~metadata:[ ("format", "pt") ]
           (Nx_io.Archive.of_list
              (List.map
                 (fun n -> (n, Option.get (Nx_io.Archive.find n entries)))
                 names)))
      |> Result.error_to_failure;
      path)
    files

(* A checkpoint in two files, its first block in one and the rest in the other,
   merged into another directory and read back by [Llama.of_hf]. *)
let test_merged_export =
  cases ~id:tied_name
    "the merged checkpoint computes the adapted model's logits" [ true; false ]
    (fun tied ->
      let cfg, base, _, ads = tune_fixture ~tied in
      let names = Nx_io.Archive.names (Llama.to_hf base) in
      let first n = String.starts_with ~prefix:"model.layers.0." n in
      let one, two = List.partition first names in
      let targets = Llama.targets cfg in
      let t =
        Peft.of_adapters (module Llama.Params) ~targets (Peft.empty ~scale) ads
      in
      with_dir (fun src ->
          with_dir (fun dst ->
              let files =
                write_checkpoint base src
                  [ ("a.safetensors", one); ("b.safetensors", two) ]
              in
              Peft.merge_files (module Llama.Params) ~targets t base files dst;
              let out =
                List.map (Filename.concat dst)
                  [ "a.safetensors"; "b.safetensors" ]
              in
              let merged =
                Llama.of_hf ~placement:host cfg f32
                  (Nx_io.Archive.union
                     (List.map
                        (fun f ->
                          Nx_io_unix.load f Nx_io.Safetensors.decode
                          |> Result.error_to_failure)
                        out))
              in
              let adapted =
                Lora.adapted (module Llama.Params) ~scale base ads
              in
              equal near32
                (value_of (forward cfg adapted prompt))
                (value_of (forward cfg merged prompt)))))

(* A checkpoint without the weight of a projection that has an adapter: the
   merge would leave the adapter out. *)
let test_merged_refuses () =
  let cfg, base, _, ads = tune_fixture ~tied:true in
  let targets = Llama.targets cfg in
  let t =
    Peft.of_adapters (module Llama.Params) ~targets (Peft.empty ~scale) ads
  in
  let down = "model.layers.1.mlp.down_proj" in
  let names =
    List.filter
      (fun n -> n <> down ^ ".weight")
      (Nx_io.Archive.names (Llama.to_hf base))
  in
  with_dir (fun src ->
      with_dir (fun parent ->
          let files =
            write_checkpoint base src [ ("model.safetensors", names) ]
          in
          let dst = Filename.concat parent "merged" in
          raises
            (Failure
               (Printf.sprintf
                  "Kaun_hf.Peft.merge_files: %s: no entry %s.weight in the \
                   files"
                  down down))
            (fun () ->
              Peft.merge_files (module Llama.Params) ~targets t base files dst);
          equal ~msg:"the merged directory exists" bool false
            (Sys.file_exists dst)))

let () =
  exit
    (run "llama"
       [
         group "structures" [ test "the parameters' walk" test_params ];
         group "forward"
           [
             test_tied_head;
             prop "cached and hidden are the fold of block" folded
               law_block_fold;
           ];
         group "transformers"
           [
             test_reference;
             test_reference_cached;
             test_reference_schedule;
             test_older_layout;
           ];
         group "adapters"
           [
             test
               "the adapters of the table and of each projection, and merged \
                against merge at each matrix"
               test_adapters_structure;
             test "the adapted model computes what the merged model computes"
               test_adapted_forward;
             test "Rune.grad of the adapters is the merged model's"
               test_adapted_grad;
             test "decoding through caches reads the adapted model"
               test_adapted_decode;
           ];
         group "fine-tuning"
           [
             test
               "a compiled step, its state donated, steps twice as an eager \
                AdamW step on the merged model"
               test_tune_step;
             test "six compiled steps lower the loss" test_tune_loss;
             test
               "a run resumed from a saved state steps as one that never \
                stopped"
               test_tune_resume;
             test_peft_roundtrip;
             test_merged_export;
             test
               "merge_files refuses a checkpoint without an adapted weight, \
                before it writes"
               test_merged_refuses;
           ];
         group "gguf"
           [
             test_import;
             test "the configuration" test_config;
             test "a tied Llama 3 configuration" test_llama3_config;
             test_config_errors;
             test "a block format nx_quant does not decode" test_unknown_format;
           ];
       ])
