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
      f (Nx_io.load_gguf path))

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
    let nothing = Llama.cache ~placement:host cfg ~slots:0 dt in
    let index = Kaun.Cache_index.whole ~batch ~seq () in
    let x, _ = same nothing index ids in
    equal ~msg:"hidden" value (value_of (Llama.hidden cfg p ids)) (value_of x)
  else
    let context = seq + 1 in
    let empty = Llama.cache ~placement:host cfg ~slots:(batch * context) dt in
    let index = Kaun.Cache_index.rows ~context c.lens in
    let _, caches = same empty index (ids seq) in
    ignore (same caches (Kaun.Cache_index.advance index) (ids 1))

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

(* One AdamW step of the adapters on [objective], with the loss before it. *)
let step objective (a, opt) ids =
  let l, g = Rune.value_and_grad adapters (fun a -> objective a ids) a in
  let a, opt =
    Vega.adamw_step adapters ~lr:(Vega.rate 1e-2) opt ~params:a ~grads:g
  in
  ((a, opt), l)

let test_adapted_step () =
  Compiled.here ();
  let cfg, base, ads = adapted_fixture () in
  let state = T.pair adapters (Vega.adam_ptree adapters) in
  let fresh () =
    (T.map adapters (fun _ x -> Nx.copy x) ads, Vega.adamw_init adapters ads)
  in
  let compiled =
    Rune.jit
      T.(state @-> tensor @-> returns (pair state tensor))
      (step (fun a ids -> loss (forward cfg (adapted base a) ids)))
  in
  let s1, l1 = compiled (T.donate state (fresh ())) prompt in
  let (a2, _), l2 = compiled (T.donate state s1) prompt in
  let reference = step (fun a ids -> loss (forward cfg (merged base a) ids)) in
  let r1, k1 = reference (fresh ()) prompt in
  let (b2, _), k2 = reference r1 prompt in
  equal ~msg:"the losses of the two steps"
    (pair near_value near_value)
    (value_of k1, value_of k2)
    (value_of l1, value_of l2);
  equal ~msg:"the adapters after two steps" near_leaves (by_path adapters b2)
    (by_path adapters a2)

(* [Llama.hidden] with each block staged by [Rune.remat]: the block is the
   staged function's capture and the stream its argument. *)
let hidden_remat cfg (p : _ Llama.params) ids =
  let batch = Nx.dim 0 ids and seq = Nx.dim 1 ids in
  let index = Kaun.Cache_index.whole ~batch ~seq () in
  let nothing = Llama.cache ~placement:host cfg ~slots:0 f64 in
  List.fold_left2
    (fun x b c ->
      Rune.remat
        T.(tensor @-> returns tensor)
        (fun x -> fst (Llama.block cfg b c index x))
        x)
    (Kaun.Embedding.apply p.tok ids)
    p.blocks nothing

let test_adapted_remat () =
  let cfg, base, ads = adapted_fixture () in
  let forward p = Llama.logits cfg p (hidden_remat cfg p prompt) in
  equal ~msg:"the forward" near_value
    (value_of
       (Llama.logits cfg (merged base ads)
          (Llama.hidden cfg (merged base ads) prompt)))
    (value_of (forward (adapted base ads)));
  let expected = by_path adapters (merged_grad cfg base ads) in
  let grad a =
    Rune.grad adapters (fun a -> loss (forward (adapted base a))) a
  in
  equal ~msg:"Rune.grad" near_leaves expected (by_path adapters (grad ads));
  Compiled.here ();
  equal ~msg:"Rune.jit of Rune.grad" near_leaves expected
    (by_path adapters (Rune.jit T.(adapters @-> returns adapters) grad ads))

(* Two ragged prompts through caches, then two more tokens a lane: each call's
   logits and the caches it leaves. *)
let decode cfg p =
  let context = 6 in
  let step (caches, index, outs) ids =
    let h, caches = Llama.cached cfg p caches index ids in
    let out = (value_of (Llama.logits cfg p h), snd (state_of (h, caches))) in
    (caches, Kaun.Cache_index.advance index, out :: outs)
  in
  let ids shape xs = Nx.create Nx.int64 shape xs in
  let empty = Llama.cache ~placement:host cfg ~slots:(2 * context) f64 in
  let _, _, outs =
    List.fold_left step
      (empty, Kaun.Cache_index.rows ~context [| 4; 2 |], [])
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
             test
               "a compiled AdamW step of the adapters, its state donated, \
                steps twice as the merged model's"
               test_adapted_step;
             test "a Rune.remat per block captures the adapted block"
               test_adapted_remat;
             test "decoding through caches reads the adapted model"
               test_adapted_decode;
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
