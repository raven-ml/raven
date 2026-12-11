(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The jitted decode step of a GPT-2 124M shaped decoder: one token in, one
   token out, through key-value caches, with the state donated and the sampled
   token read back on the host as a generate loop does. The stack is built here
   from kaun layers with zero weights: the step's cost does not depend on their
   values, and kaun ships no model to depend on. Each weight, and the position
   the step reads, is copied to storage of its own, as a loaded model's are: a
   constant is one element seen at every index, which a compiled call folds.

   The cache lengths show how the step scales with the cache it carries, not
   only with the single position it writes. The widths hold the pools at 4096
   slots and the position at 128 and read the table's first 256, 1024 or 4096
   columns, as a decode loop that buckets its width does: they time the width a
   step reads, apart from the slots it holds, which cost nothing. On a GPU the
   step at position 128 reads 256 columns of a table or 65536, and should read
   no key past the position in either.

   gpt-oss-20b's own decode step and prefill are measured by its app's
   suite, apps/gpt-oss/bench; the routed products below guard its kernels.

   The cases compile in their setups. [--warm] runs each case's setup and one
   call in a process of its own, which fills tolk's disk cache: the cases then
   read their kernels back, and a forked worker, which cannot reach Metal's
   compiler, needs it. *)

open Kaun

let vocab = 50257
and positions = 1024
and embd = 768
and inner = 3072

let layers = 12
and heads = 12

let head_dim = embd / heads
let eps = 1e-5

(* The decoder lies on any set. *)
type 'd tensor = 'd Nx.float32_t

type 'd block = {
  ln1 : ('d tensor, 'd) Layer_norm.t;
  attn : ('d tensor, 'd) Attention.t;
  ln2 : ('d tensor, 'd) Layer_norm.t;
  fc : ('d tensor, 'd) Linear.t;
  proj : ('d tensor, 'd) Linear.t;
}

type 'd model = {
  wte : ('d tensor, 'd) Embedding.t;
  wpe : ('d tensor, 'd) Embedding.t;
  blocks : 'd block list;
  ln_f : ('d tensor, 'd) Layer_norm.t;
}

(* Zero weights, unit gains and zero biases at [at], each in storage of its
   own. *)
let model at =
  let fill v shape = Nx.place at (Nx.copy (Nx.full Nx.float32 shape v)) in
  let norm () =
    { Layer_norm.gamma = fill 1. [| embd |]; beta = Some (fill 0. [| embd |]) }
  in
  let linear ~inputs ~outputs =
    {
      Linear.w = fill 0. [| outputs; inputs |];
      b = Some (fill 0. [| outputs |]);
    }
  in
  let block () =
    {
      ln1 = norm ();
      attn =
        {
          Attention.q = linear ~inputs:embd ~outputs:embd;
          k = linear ~inputs:embd ~outputs:embd;
          v = linear ~inputs:embd ~outputs:embd;
          out = linear ~inputs:embd ~outputs:embd;
        };
      ln2 = norm ();
      fc = linear ~inputs:embd ~outputs:inner;
      proj = linear ~inputs:inner ~outputs:embd;
    }
  in
  {
    wte = { Embedding.table = fill 0. [| vocab; embd |] };
    wpe = { Embedding.table = fill 0. [| positions; embd |] };
    blocks = List.init layers (fun _ -> block ());
    ln_f = norm ();
  }

let cached m caches index ids =
  let x =
    Nx.add
      (Embedding.apply m.wte ids)
      (Embedding.apply m.wpe (Cache_index.positions index))
  in
  let x, rev =
    List.fold_left2
      (fun (x, cs) b c ->
        let a, c =
          Attention.cached ~head_dim b.attn c index
            (Layer_norm.apply ~eps b.ln1 x)
        in
        let x = Nx.add x a in
        let mlp =
          Linear.apply b.proj
            (Fn.gelu_approx (Linear.apply b.fc (Layer_norm.apply ~eps b.ln2 x)))
        in
        (Nx.add x mlp, c :: cs))
      (x, []) m.blocks caches
  in
  (x, List.rev rev)

let logits m h =
  Linear.apply
    { Linear.w = m.wte.Embedding.table; b = None }
    (Layer_norm.apply ~eps m.ln_f h)

(* Caches of [slots] slots at [at], whose store holds [context] positions. *)
let cache ~context ~slots at =
  let room = Cache_index.room at (Counts (fun _ -> slots)) in
  let store = Cache_index.Positions { reach = None; every = 1; context } in
  List.init layers (fun _ ->
      Attention.Cache.make ~kv_heads:heads ~head_dim room Nx.float32 store)

(* [lowered name f] is [f ()], refused when a compiled call in it ran
   evaluated: a compiled row that rune declines to lower would time
   evaluation and look like a regression of the compiler. *)
let lowered name f =
  let before = Rune.evaluations () in
  let y = f () in
  if Rune.evaluations () > before then
    failwith (name ^ ": a compiled call ran evaluated");
  y

(* A decode loop on [on] warmed past its two compilations, over pools of [slots]
   slots. The returned thunk decodes one token at position [at], reading the
   table's first [width] columns, from the previous call's token and caches:
   every measured step is in range, whatever the number of samples. A step makes
   its index from the positions and the table, each token writing the slot of
   its position. *)
let decoder on ~slots ~width ~at =
  let params = model on in
  let caches = Nx.Ptree.list (Nx.Ptree.instantiate (module Attention.Cache)) in
  let compiled =
    Rune.jit
      Nx.Ptree.(
        tensor @-> tensor @-> tensor @-> caches @-> returns (pair tensor caches))
      (fun token pos table caches ->
        let seq = (Nx.shape token).(1) in
        let store = Cache_index.Any (List.hd caches).Attention.Cache.store in
        let index, _ = Cache_index.make ~pos [ (store, table, pos) ] in
        let h, caches = cached params caches index token in
        let last = Nx.slice [ A; I (seq - 1) ] h in
        (Nx.reshape [| 1; 1 |] (Nx.argmax ~axis:1 (logits params last)), caches))
  in
  let step token pos table cs =
    compiled token pos table (Nx.Ptree.donate caches cs)
  in
  let columns n =
    Nx.place on (Nx.reshape [| 1; n |] (Nx.arange Nx.int64 0 n 1))
  in
  let state =
    ref
      (step
         (Nx.place on (Nx.zeros Nx.int64 [| 1; 8 |]))
         (columns 8) (columns slots)
         (cache ~context:(max width slots) ~slots on))
  in
  let pos = Nx.place on (Nx.create Nx.int64 [| 1; 1 |] [| Int64.of_int at |]) in
  let table = columns width in
  let advance () =
    let token, caches = !state in
    state := step token pos table caches;
    ignore (Nx.item [ 0; 0 ] (fst !state) : int64)
  in
  lowered "decode" advance;
  advance

(* [decoder] whose step first sets its table's cells through
   [Kaun_engine.apply], as a step of an engine's call does: [cells] cells of
   padding, and the run's number, checked. Beside the step at the same width, it
   times the check and the edit. *)
let applied on ~slots ~width ~at ~cells =
  let params = model on in
  let caches = Nx.Ptree.list (Nx.Ptree.instantiate (module Attention.Cache)) in
  let books = Nx.Ptree.(pair (list tensor) tensor) in
  let state = Nx.Ptree.pair books caches in
  let compiled =
    Rune.jit
      Nx.Ptree.(
        tensor @-> tensor @-> tensor @-> tensor @-> state
        @-> returns (pair tensor state))
      (fun token pos number edit (books, caches) ->
        let books = Kaun_engine.apply books number [ edit ] in
        let seq = (Nx.shape token).(1) in
        let store = Cache_index.Any (List.hd caches).Attention.Cache.store in
        let index, _ =
          Cache_index.make ~pos [ (store, List.hd (fst books), pos) ]
        in
        let h, caches = cached params caches index token in
        let last = Nx.slice [ A; I (seq - 1) ] h in
        ( Nx.reshape [| 1; 1 |] (Nx.argmax ~axis:1 (logits params last)),
          (books, caches) ))
  in
  let run = ref 0 in
  let step token pos st =
    incr run;
    let number = Nx.place on (Nx.scalar Nx.int64 (Int64.of_int !run)) in
    let edit = Nx.place on (Nx.full Nx.int64 [| 3; cells |] (-1L)) in
    compiled token pos number edit (Nx.Ptree.donate state st)
  in
  let columns n =
    Nx.place on (Nx.reshape [| 1; n |] (Nx.arange Nx.int64 0 n 1))
  in
  let state =
    ref
      (step
         (Nx.place on (Nx.zeros Nx.int64 [| 1; 8 |]))
         (columns 8)
         ( ([ columns width ], Nx.place on (Nx.scalar Nx.int64 0L)),
           cache ~context:(max width slots) ~slots on ))
  in
  let pos = Nx.place on (Nx.create Nx.int64 [| 1; 1 |] [| Int64.of_int at |]) in
  let advance () =
    let token, st = !state in
    state := step token pos st;
    ignore (Nx.item [ 0; 0 ] (fst !state) : int64)
  in
  lowered "decode through apply" advance;
  advance

(* A case: its name, and its setup, which compiles the case's program and
   returns one synchronized call. A setup runs in the measuring worker, since a
   device handle does not survive the fork that isolates a case. *)
type case = { name : string; setup : unit -> unit -> unit }

let gpt2 =
  List.map
    (fun len ->
      {
        name = Printf.sprintf "decode step, cache %d" len;
        setup =
          (fun () -> decoder Nx.Host.on ~slots:len ~width:len ~at:(len / 2));
      })
    [ 256; 1024 ]
  @ List.map
      (fun width ->
        {
          name = Printf.sprintf "decode step at 128, width %d" width;
          setup = (fun () -> decoder Nx.Host.on ~slots:4096 ~width ~at:128);
        })
      [ 256; 1024; 4096 ]
  @ [
      {
        name = "decode step at 128, width 1024, through apply";
        setup =
          (fun () ->
            applied Nx.Host.on ~slots:4096 ~width:1024 ~at:128 ~cells:256);
      };
    ]

(* Routed quantised products at gpt-oss-20b's shapes: the gate and up projection
   of one layer's 32 experts, MXFP4 [[| 32; 5760; 2880 |]], applied to each
   token's 4 experts, compiled. One token is a decode step's product; a prompt's
   tokens share experts, 512 of them on a GPU and 64 on the host, where 512 take
   most of a minute a call. On the host, one token's product also runs eagerly.
   Each operand is copied to storage of its own, as a model's are: a constant is
   one element seen at every index, which a compiled call folds.

   The codes are random bytes from a fixed key, as a checkpoint's look, at the
   scale byte 127, a scale of one. A product's speed depends on its codes: on
   x86 a kernel runs a few percent faster or slower on zero codes than on random
   ones. *)

let experts = 32
and per_token = 4
and outputs = 5760
and inputs = 2880

(* [random shape] is uniformly random bytes of [shape], whose last axis is a
   multiple of 4, the same for every call. *)
let random shape =
  let last = Array.length shape - 1 in
  let words = Array.mapi (fun i n -> if i = last then n / 4 else n) shape in
  Nx.reshape shape
    (Nx.bitcast Nx.uint8 (Nx.Rng.bits ~key:(Nx.Rng.key 42) words))

(* How a product runs: compiled, or eagerly, which only the host does. *)
type run = Compiled | Eager

(* [own at t] is [t] copied to storage of its own, at [at]. *)
let own at t = Nx.place at (Nx.copy t)

let routed ~run ~tokens at =
  let w =
    Nx_quant.place at
      (Nx_quant.mxfp4
         ~scales:
           (Nx.copy (Nx.full Nx.uint8 [| experts; outputs; inputs / 32 |] 127))
         (Nx.copy (random [| experts; outputs; inputs / 2 |])))
  in
  (* Each token's experts, distinct, spread over all of them. *)
  let ids =
    Nx.init Nx.int64 [| tokens; per_token |] (fun i ->
        Int64.of_int (((i.(0) * 7) + (i.(1) * 8)) mod experts))
  in
  let x = Nx.full Nx.float32 [| tokens; 1; inputs |] 0.5 in
  let product ids x = Nx_quant.apply_experts ~ids w x in
  let f =
    match run with
    | Eager -> product
    | Compiled ->
        Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) product
  in
  let ids = own at ids and x = own at x in
  (match run with
  | Eager -> ignore (f ids x)
  | Compiled -> ignore (lowered "moe" (fun () -> f ids x)));
  fun () -> Nx.sync (f ids x)

(* A routed MXFP4 product of 64 bfloat16 tokens on the host, 4 of 8 experts
   of [[| 512; 512 |]] a token, compiled. Against bfloat16 rows each code
   times its scale enters as a bfloat16, which the host rounds from a float32
   product. Built as CUDA builds it, through the subnormal [2^-127] times
   [2^126], a product of this shape took 1.6 times as long on fudge: x86
   multiplies a subnormal through a microcode assist. *)
let routed_bfloat16 at =
  let experts = 8 and n = 512 and tokens = 64 in
  let w =
    Nx_quant.place at
      (Nx_quant.mxfp4
         ~scales:(Nx.copy (Nx.full Nx.uint8 [| experts; n; n / 32 |] 127))
         (Nx.copy (random [| experts; n; n / 2 |])))
  in
  let ids =
    Nx.init Nx.int64 [| tokens; per_token |] (fun i ->
        Int64.of_int (((i.(0) * 7) + (i.(1) * 2)) mod experts))
  in
  let x = Nx.cast Nx.bfloat16 (Nx.full Nx.float32 [| tokens; 1; n |] 0.5) in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun ids x -> Nx_quant.apply_experts ~ids w x)
  in
  let ids = own at ids and x = own at x in
  ignore (lowered "moe" (fun () -> f ids x));
  fun () -> Nx.sync (f ids x)

(* Dense quantised products, one per format, at a decode step's shape: one token
   by a [[| 4096; 4096 |]] projection, compiled. MXFP4 is read from a
   checkpoint's bytes and from GGUF's blocks, whose codes a product reads
   through their pairing of values [j] and [j + 16]. Random codes at scales of
   one, copied to storage of their own, as the routed product's are. *)

let dense = 4096

(* A part of a block: fixed bytes, or a number of random ones. *)
type part = Fixed of int array | Random of int

(* The float16 [1.], little-endian. *)
let one = [| 0x00; 0x3c |]

(* [dense] rows of blocks of [per] values, each laid out as [parts], on the host
   in storage of their own. *)
let blocks ~per parts =
  let n = dense / per in
  let part = function
    | Random len -> random [| dense; n; len |]
    | Fixed b ->
        let len = Array.length b in
        Nx.broadcast_to [| dense; n; len |]
          (Nx.create Nx.uint8 [| 1; 1; len |] b)
  in
  let b = Nx.concatenate ~axis:2 (List.map part parts) in
  Nx.copy (Nx.reshape [| dense; -1 |] b)

let formats =
  [
    ( "mxfp4",
      fun () ->
        Nx_quant.mxfp4
          ~scales:(Nx.copy (Nx.full Nx.uint8 [| dense; dense / 32 |] 127))
          (Nx.copy (random [| dense; dense / 2 |])) );
    ( "mxfp4 blocks",
      fun () ->
        Nx_quant.mxfp4_blocks (blocks ~per:32 [ Fixed [| 127 |]; Random 16 ]) );
    ("q8_0", fun () -> Nx_quant.q8_0 (blocks ~per:32 [ Fixed one; Random 32 ]));
    ( "q4_k",
      fun () ->
        Nx_quant.q4_k (blocks ~per:256 [ Fixed one; Fixed one; Random 140 ]) );
    ("q6_k", fun () -> Nx_quant.q6_k (blocks ~per:256 [ Random 208; Fixed one ]));
  ]

let linear make at =
  let w = Nx_quant.place at (make ()) in
  let f = Rune.jit' (Nx_quant.apply w) in
  let x = own at (Nx.full Nx.float32 [| 1; dense |] 0.5) in
  ignore (lowered "linear" (fun () -> f x));
  fun () -> Nx.sync (f x)

(* MXFP4 products of several tokens by one [[| n; n |]] matrix, compiled: on a
   GPU at [n = 16384], 142 MB of codes and scales, past its L2, and on the host
   at 1024. Every token reads every value of the matrix, so the speed turns on
   where its decoding runs: stored once, or in the product's tiles, which share
   it between the tokens they hold. The tokens are bfloat16, a model's
   activations, which a GPU's tensor cores multiply, or float32. A Q8_0
   matrix of 16384, 285 MB, by bfloat16 tokens multiplies each block's
   partial sum by its scale on a tensor core where the core's tile holds the
   tokens, and streams 12 on CUDA. *)

type activations = Bfloat16 | Float32
type weights = Mxfp4 | Q8_0

let matrix ~n = function
  | Mxfp4 ->
      Nx_quant.mxfp4
        ~scales:(Nx.copy (Nx.full Nx.uint8 [| n; n / 32 |] 127))
        (Nx.copy (random [| n; n / 2 |]))
  | Q8_0 ->
      let scales =
        Nx.broadcast_to [| n; n / 32; 2 |]
          (Nx.create Nx.uint8 [| 1; 1; 2 |] one)
      in
      let codes = random [| n; n / 32; 32 |] in
      Nx_quant.q8_0
        (Nx.copy
           (Nx.reshape [| n; -1 |] (Nx.concatenate ~axis:2 [ scales; codes ])))

let tokens_product ~n ~weights ~tokens ~activations at =
  let w = Nx_quant.place at (matrix ~n weights) in
  let call (type b) (x : (float, b, _) Nx.t) =
    let f = Rune.jit' (Nx_quant.apply w) in
    let x = own at x in
    ignore (lowered "tokens product" (fun () -> f x));
    fun () -> Nx.sync (f x)
  in
  let x = Nx.full Nx.float32 [| tokens; n |] 0.5 in
  match activations with
  | Bfloat16 -> call (Nx.cast Nx.bfloat16 x)
  | Float32 -> call x

(* Several tokens by the dense Q4_K projection, compiled. The tokens share its
   matrix: bfloat16 tokens sum its quants about their sub-blocks' centres, which
   a GPU's tensor cores multiply, and their sums by the remainders; float32
   tokens sum its values. *)
let q4_k_tokens ~tokens ~activations at =
  let w = Nx_quant.place at (List.assoc "q4_k" formats ()) in
  let call (type b) (x : (float, b, _) Nx.t) =
    let f = Rune.jit' (Nx_quant.apply w) in
    let x = own at x in
    ignore (lowered "q4_k tokens" (fun () -> f x));
    fun () -> Nx.sync (f x)
  in
  let x = Nx.full Nx.float32 [| tokens; dense |] 0.5 in
  match activations with
  | Bfloat16 -> call (Nx.cast Nx.bfloat16 x)
  | Float32 -> call x

(* Q4_K products on a GPU at the shapes of a mixture of 256 experts, compiled,
   by bfloat16 rows. A decode step routes a token to 8 experts: the gate and up
   projection, [[| 256; 512; 2048 |]], multiplies the token's row at each, the
   down projection, [[| 256; 2048; 512 |]], each expert's own row, and a dense
   projection of [[| 2048; 2048 |]] the token's row. Each matrix meets one row,
   so a product forms each value as it sums it and reads the 8 matrices' blocks,
   4.7 MB of a stack's 151 MB, where they lie. A call takes the next of 32 sets
   of 8 ids, no id in two sets, or the next of 64 dense matrices, so that it
   reads its blocks from memory: one set called again reads them from the GPU's
   cache. *)

(* Q4_K blocks of [shape] rows of [k] values, scales of one over random 6-bit
   fields and quants, in storage of their own. *)
let q4_k_blocks shape ~k =
  let s = Array.append shape [| k / 256 |] in
  let part = function
    | Random len -> random (Array.append s [| len |])
    | Fixed b ->
        let len = Array.length b in
        let lead = Array.make (Array.length s) 1 in
        Nx.broadcast_to (Array.append s [| len |])
          (Nx.create Nx.uint8 (Array.append lead [| len |]) b)
  in
  let parts = List.map part [ Fixed one; Fixed one; Random 140 ] in
  Nx.copy
    (Nx.reshape (Array.append shape [| -1 |]) (Nx.concatenate ~axis:(-1) parts))

(* [rows] bfloat16 rows of [k] values, at [at]. *)
let bfloat16_rows at ~key shape =
  own at
    (Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key key) Nx.float32 shape))

let q4_k_experts ~n ~k ~rows at =
  let experts = 256 and routed = 8 and sets = 32 in
  let w = Nx_quant.place at (Nx_quant.q4_k (q4_k_blocks [| experts; n |] ~k)) in
  let ids =
    Array.init sets (fun j ->
        own at
          (Nx.init Nx.int64 [| routed |] (fun i ->
               Int64.of_int (j + (sets * i.(0))))))
  in
  let x = bfloat16_rows at ~key:7 [| rows; k |] in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun ids x -> Nx_quant.apply_experts ~ids w x)
  in
  ignore (lowered "q4_k experts" (fun () -> f ids.(0) x));
  let turn = ref 0 in
  fun () ->
    let ids = ids.(!turn mod sets) in
    incr turn;
    Nx.sync (f ids x)

(* Q4_K products of a prompt's [tokens] float32 rows through 8 of 256 experts
   each, compiled, as Qwen4's prefill calls them: at 64 tokens an expert takes 2
   rows on average, at 512 tokens 16. No tensor core takes float32 rows, so on a
   GPU they stream in blocks of rows of one expert. *)
let q4_k_prompt ~tokens ~n ~k at =
  let experts = 256 and routed = 8 in
  let w = Nx_quant.place at (Nx_quant.q4_k (q4_k_blocks [| experts; n |] ~k)) in
  (* A token's experts are distinct, and at 512 tokens each expert takes 16
     rows: 37 is odd, so [37 t] runs over every residue twice. *)
  let ids =
    own at
      (Nx.init Nx.int64 [| tokens; routed |] (fun i ->
           Int64.of_int (((i.(0) * 37) + (i.(1) * 32)) mod experts)))
  in
  let x =
    own at (Nx.Rng.normal ~key:(Nx.Rng.key 10) Nx.float32 [| tokens; 1; k |])
  in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun ids x -> Nx_quant.apply_experts ~ids w x)
  in
  ignore (lowered "q4_k prompt" (fun () -> f ids x));
  fun () -> Nx.sync (f ids x)

let q4_k_row ~n at =
  let matrices = 64 in
  let blocks = q4_k_blocks [| matrices; n |] ~k:n in
  let ws = Array.init matrices (fun j -> own at (Nx.slice [ Nx.I j ] blocks)) in
  let x = bfloat16_rows at ~key:8 [| 1; n |] in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun blocks x -> Nx_quant.apply (Nx_quant.q4_k blocks) x)
  in
  ignore (lowered "q4_k row" (fun () -> f ws.(0) x));
  let turn = ref 0 in
  fun () ->
    let w = ws.(!turn mod matrices) in
    incr turn;
    Nx.sync (f w x)

(* A product made at a placement of any set: its one call, waited for. *)
type product = { at : 'd. 'd Nx.Placement.t -> unit -> unit }

(* A case of [product] on the set [devices ()] mints, over the devices it opens.
   A GPU's set has no kernels, so its products are compiled. *)
let on devices name product =
  {
    name;
    setup =
      (fun () ->
        let module D = (val devices () : Nx.Devices) in
        product.at D.on);
  }

let routed_on devices ~run ~tokens suffix =
  on devices
    (Printf.sprintf "routed product, %d tokens%s" tokens suffix)
    { at = (fun at -> routed ~run ~tokens at) }

let q4_k_tokens_on devices ~tokens activations =
  on devices
    (Printf.sprintf "q4_k product of %d, %d %s tokens" dense tokens
       (match activations with Bfloat16 -> "bfloat16" | Float32 -> "float32"))
    { at = (fun at -> q4_k_tokens ~tokens ~activations at) }

let q4_k_prompt_on devices ~tokens ~n ~k name =
  on devices
    (Printf.sprintf "q4_k routed product, %d float32 tokens, 8 of 256, %s"
       tokens name)
    { at = (fun at -> q4_k_prompt ~tokens ~n ~k at) }

(* The routed products of each count of [tokens], the dense ones, then MXFP4's
   of [n] by [n] at each count of tokens and activations of [many]. *)
let products ~tokens ~n ~many devices =
  List.map (fun tokens -> routed_on devices ~run:Compiled ~tokens "") tokens
  @ List.map
      (fun (format, make) ->
        on devices
          (Printf.sprintf "%s product, 1 token" format)
          { at = (fun at -> linear make at) })
      formats
  @ List.map
      (fun (weights, tokens, activations) ->
        on devices
          (Printf.sprintf "%s product of %d, %d %s tokens"
             (match weights with Mxfp4 -> "mxfp4" | Q8_0 -> "q8_0")
             n tokens
             (match activations with
             | Bfloat16 -> "bfloat16"
             | Float32 -> "float32"))
          {
            at = (fun at -> tokens_product ~n ~weights ~tokens ~activations at);
          })
      many

let host =
  let devices () = (module Nx.Host : Nx.Devices) in
  products ~tokens:[ 1; 64 ] ~n:1024
    ~many:[ (Mxfp4, 10, Bfloat16); (Mxfp4, 64, Bfloat16) ]
    devices
  @ [
      routed_on devices ~run:Eager ~tokens:1 ", eager";
      on devices "routed product of 8 experts of 512, 64 bfloat16 tokens"
        { at = (fun at -> routed_bfloat16 at) };
      q4_k_tokens_on devices ~tokens:64 Bfloat16;
      q4_k_tokens_on devices ~tokens:64 Float32;
      q4_k_prompt_on devices ~tokens:512 ~n:512 ~k:2048 "gate and up";
    ]

let get_ok = function Ok d -> d | Error e -> failwith e

(* A prompt's rows through every expert: 16 bfloat16 rows for each of the 256
   matrices, 4096 rows. Rows share a matrix, so the product sums the quants
   about their sub-blocks' centres on a tensor core, and the rows' sums by the
   remainders. *)
let q4_k_rows ~n ~k at =
  let experts = 256 and rows = 16 in
  let w = Nx_quant.place at (Nx_quant.q4_k (q4_k_blocks [| experts; n |] ~k)) in
  let x = bfloat16_rows at ~key:9 [| experts; rows; k |] in
  let f = Rune.jit' (Nx_quant.apply w) in
  ignore (lowered "q4_k rows" (fun () -> f x));
  fun () -> Nx.sync (f x)

let gpu_many =
  List.map
    (fun n -> (Mxfp4, n, Bfloat16))
    [ 1; 7; 8; 12; 14; 16; 17; 32; 64; 128; 256; 512 ]
  @ [ (Mxfp4, 64, Float32) ]
  @ List.map (fun n -> (Q8_0, n, Bfloat16)) [ 7; 8; 12; 14; 16; 17; 32 ]

(* The GPU: CUDA's first, else AMD's first. *)
let gpu =
  lazy
    (match Rig_gpus.open_ "CUDA" with
    | Ok d -> d
    | Error _ -> get_ok (Rig_gpus.open_ "AMD"))

(* Whether a [vendor] GPU opens, asked of a forked child: the workers forked
   to isolate the cases open it as that child did. *)
let opens vendor = Result.is_ok (Rig_gpus.opens vendor)

(* Metal's cases where its device opens, asked of a forked child too. *)
let metal () =
  if opens "metal" then
    [
      ( "metal",
        products ~tokens:[ 1; 512 ] ~n:16384 ~many:gpu_many (fun () ->
            Nx.devices [ get_ok (Rig_gpus.open_ "METAL") ]) );
    ]
  else []

let q4_k devices =
  [
    on devices "q4_k experts, 8 of 256, gate and up"
      { at = (fun at -> q4_k_experts ~n:512 ~k:2048 ~rows:1 at) };
    on devices "q4_k experts, 8 of 256, down"
      { at = (fun at -> q4_k_experts ~n:2048 ~k:512 ~rows:8 at) };
    on devices "q4_k row, 2048" { at = (fun at -> q4_k_row ~n:2048 at) };
    on devices "q4_k rows, 4096 of 256, gate and up"
      { at = (fun at -> q4_k_rows ~n:512 ~k:2048 at) };
    on devices "q4_k rows, 4096 of 256, down"
      { at = (fun at -> q4_k_rows ~n:2048 ~k:512 at) };
    q4_k_tokens_on devices ~tokens:48 Float32;
    q4_k_tokens_on devices ~tokens:64 Float32;
    q4_k_prompt_on devices ~tokens:64 ~n:512 ~k:2048 "gate and up";
    q4_k_prompt_on devices ~tokens:512 ~n:512 ~k:2048 "gate and up";
    q4_k_prompt_on devices ~tokens:512 ~n:2048 ~k:512 "down";
  ]

let quant () =
  let devices () = Nx.devices [ Lazy.force gpu ] in
  let gpu =
    match List.find_opt opens [ "cuda"; "amd" ] with
    | None -> []
    | Some vendor ->
        [
          ( vendor,
            products ~tokens:[ 1; 512 ] ~n:16384 ~many:gpu_many devices
            @ q4_k devices );
        ]
  in
  (("host", host) :: metal ()) @ gpu

(* A tensor-parallel feed-forward over four software devices, compiled: the
   gate and up projections cut along their outputs, the down projection
   along its inputs and asked for the devices' terms, closed once after the
   residual add, at width 2880 and 720 hidden features for 8 tokens. Its
   allocation counts the closing's steps as the step runs them. Until the
   collector first returns its buffers, rig's cache misses and a call takes
   up to 290 words more, for about 32 calls; thumper's warmup is timed, so on
   a loaded machine its count fell among them. The setup, in each trial's
   worker, runs [warm_calls] calls first. *)
let warm_calls = 64

let parallel =
  let dim = 2880 and hidden = 2880 / 4 and tokens = 8 in
  let setup () =
    let module D =
      (val Nx.devices
             (List.init 4 (fun k ->
                  get_ok
                    (Rig.software (Printf.sprintf "kaun-bench-tp-%d" k)))))
    in
    let linear at inputs outputs =
      let w = own at (Nx.full Nx.float32 [| outputs; inputs |] (1. /. 64.)) in
      { Linear.w; b = None }
    in
    let gate = linear (D.split ~axis:0) dim hidden
    and up = linear (D.split ~axis:0) dim hidden
    and down = linear (D.split ~axis:1) hidden dim in
    let close x = Nx.place (Nx.Placement.closed (Nx.placement x)) x in
    let step x =
      let h = Nx.mul (Fn.silu (Linear.apply gate x)) (Linear.apply up x) in
      close (Nx.add x (Linear.apply ~sum:true down h))
    in
    let f = Rune.jit' step in
    let x = own D.on (Nx.full Nx.float32 [| tokens; dim |] 0.5) in
    ignore (lowered "tensor-parallel feed-forward" (fun () -> f x));
    for _ = 1 to warm_calls do
      Nx.sync (f x)
    done;
    fun () -> Nx.sync (f x)
  in
  [ { name = "tensor-parallel feed-forward over 4 memory devices"; setup } ]

(* A mixture-of-experts layer as gpt-oss's, top 2 of 4 experts at width 256
   for 4 tokens, row parallel over four software devices: each expert's first
   projection cut along its outputs and its second along its inputs, asked
   for the devices' terms, which the top-2 combine keeps and one closing
   after the residual add closes. Closing each expert's rows instead moves
   two rows a token. Compiled; its allocation counts the closing's steps as
   the step runs them. Until finalisers return its buffers, rig's cache
   misses and a call takes 164 words more: on fudge, calls 0-8, 17-62,
   115-171 and 279-283 of a process, then one call in about 113. The setup
   runs [5 * warm_calls] calls first, past the runs of misses; the lone
   misses after them fell in no exactness probe of 18 quick checks. *)
let experts_layer =
  let experts = 4 and per_token = 2 and width = 256 and tokens = 4 in
  let setup () =
    let module D =
      (val Nx.devices
             (List.init 4 (fun k ->
                  get_ok
                    (Rig.software (Printf.sprintf "kaun-bench-moe-%d" k)))))
    in
    let weight at s = own at (Nx.full Nx.float32 s (1. /. 64.)) in
    let first = weight (D.split ~axis:2) [| experts; width; 2 * width |]
    and second = weight (D.split ~axis:1) [| experts; 2 * width; width |] in
    let ids =
      own D.on
        (Nx.init Nx.int64 [| tokens; per_token |] (fun i ->
             Int64.of_int (((i.(0) * 3) + (i.(1) * 2)) mod experts)))
    and gates = own D.on (Nx.full Nx.float32 [| tokens; per_token |] 0.5) in
    let expert owners rows =
      let h = Nx.matmul rows (Nx.take ~axis:0 owners first) in
      Nx.matmul ~sum:true (Fn.silu h) (Nx.take ~axis:0 owners second)
    in
    let close x = Nx.place (Nx.Placement.closed (Nx.placement x)) x in
    let step x =
      let y =
        Nx.map_segments ~segments:experts ids expert
          (Nx.unsqueeze ~axes:[ -2 ] x)
      in
      let combined =
        Nx.sum ~axes:[ -2 ] (Nx.mul y (Nx.unsqueeze ~axes:[ -1 ] gates))
      in
      close (Nx.add x combined)
    in
    let f = Rune.jit' step in
    let x = own D.on (Nx.full Nx.float32 [| tokens; width |] 0.5) in
    ignore (lowered "mixture of experts" (fun () -> f x));
    for _ = 1 to 5 * warm_calls do
      Nx.sync (f x)
    done;
    fun () -> Nx.sync (f x)
  in
  [
    {
      name = "mixture of experts, row parallel over 4 memory devices";
      setup;
    };
  ]

(* Compiled attention of a prefill on the GPU over a whole index: [n] tokens at
   [hq] query heads over 8 key heads, bfloat16 in a float32 accumulator, 64
   dimensions. A tile the mask hides is skipped and one it shows runs without
   voting: the ranges of the positions along the rows of a tile and of the
   columns along its keys class the causal mask, as for [Nx.causal]. A
   regression that stops classing a mask, by reading a column as data or a
   position as an unknown, makes the hidden half vote. Under [reach], a store's,
   every pair of a tile that runs also compares its key with the query's
   position less the reach: at [max_int], a reach that hides nothing, that is
   what the comparison costs over a mask without one. *)
let prefill ?reach ~hq ~n () =
  let setup () =
    let module D = (val Nx.devices [ Lazy.force gpu ]) in
    let at = D.on in
    let draw seed shape =
      Nx.place at
        (Nx.cast Nx.bfloat16
           (Nx.Rng.normal ~key:(Nx.Rng.key seed) Nx.float32 shape))
    in
    let q = draw 1 [| 1; hq; n; 64 |]
    and k = draw 2 [| 1; 8; n; 64 |]
    and v = draw 3 [| 1; 8; n; 64 |] in
    let store = Cache_index.Positions { reach; every = 1; context = n } in
    let f =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
        (fun q k v ->
          (* [whole] reads [batch; seq] from its argument's first axes. *)
          let index, room = Cache_index.whole (Nx.swapaxes 1 2 q) in
          let cache =
            Attention.Cache.make ~kv_heads:8 ~head_dim:64 room Nx.bfloat16 store
          in
          fst (Attention.Cache.attend cache index q k v))
    in
    let call () = ignore (Nx.item [ 0; 0; 0; 0 ] (f q k v) : float) in
    lowered "prefill attention" call;
    call
  in
  {
    name =
      Printf.sprintf "prefill attention, %d/8 heads, %d tokens%s" hq n
        (if reach = None then "" else ", widest reach");
    setup;
  }

let prefills () =
  match List.find_opt opens [ "cuda"; "amd" ] with
  | None -> []
  | Some vendor ->
      [
        ( vendor,
          [
            prefill ~hq:8 ~n:2048 ();
            prefill ~hq:8 ~n:4096 ();
            prefill ~reach:max_int ~hq:8 ~n:4096 ();
            prefill ~hq:64 ~n:512 ();
          ] );
      ]

(* The decode step on the GPU at position 128, over a narrow table and a wide
   one. 65536 columns is the narrowest width at which a step that reads past
   each lane's length costs more than the budget: on fudge's RTX 5000 Ada it
   took 1.73 ms reading past the length and 1.57 ms bounded by it; at 32768
   columns, 1.53 and 1.56 ms. *)
let widths = [ 256; 65536 ]

let gpt2_gpu () =
  match List.find_opt opens [ "cuda"; "amd" ] with
  | None -> []
  | Some vendor ->
      [
        ( vendor,
          List.map
            (fun width ->
              {
                name = Printf.sprintf "decode step at 128, width %d" width;
                setup =
                  (fun () ->
                    let module D = (val Nx.devices [ Lazy.force gpu ]) in
                    decoder D.on ~slots:4096 ~width ~at:128);
              })
            widths );
      ]

(* One token through 8 Gated DeltaNet layers on the GPU, compiled in one
   program: each layer's state, 2 value heads for each of 16 key heads, 128 by
   128 in float32, 2 MiB, read from a donated pool of 2 slots through an index
   of [Cache_index.make], advanced by [Delta_rule.apply] and written back to the
   other slot, Qwen4's shapes, each layer's output the next one's values. The
   index is made once, by a call of its own, as a runner's step passes it to its
   layers' programs. A layer that stores the new state, then copies it for the
   pool's write, writes 2 MiB more; the layers hold that cost above a call's
   own. *)
let layers_in_a_call = 8

let delta_rule at =
  let per = 2 and heads = 16 and d = 128 in
  (* Drawn on the host, in [0, 1). *)
  let draw seed shape =
    Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 shape
  in
  (* Keys and queries of norm 1, decays below 1 and shares below 1. *)
  let unit seed =
    let x = Nx.sub_s (draw seed [| 1; 1; heads; 1; d |]) 0.5 in
    own at
      (Nx.div x (Nx.sqrt (Nx.sum ~axes:[ -1 ] ~keepdims:true (Nx.square x))))
  in
  let q = unit 1 and k = unit 2 in
  let v = own at (draw 3 [| 1; per; heads; 1; d |]) in
  let g = own at (Nx.neg (draw 4 [| 1; per; heads; 1 |])) in
  let beta = own at (draw 5 [| 1; per; heads; 1 |]) in
  let pools =
    List.init layers_in_a_call (fun i ->
        {
          Cache_index.store = Cache_index.Sequence;
          entries = own at (draw (6 + i) [| 2; per; heads; d; d |]);
        })
  in
  let index_s = Nx.Ptree.v Cache_index.walk in
  let pools_s =
    Nx.Ptree.list
      (Nx.Ptree.v (fun c p ->
           Nx.Ptree.Walk.under Cache_index.walk_pool Nx.Ptree.Walk.tensor c p))
  in
  (* Position 100 of one lane, which reads slot 0 and writes slot 1. *)
  let index =
    let ints v = Nx.place at (Nx.create Nx.int64 [| 1; 1 |] [| v |]) in
    let make =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns index_s)
        (fun pos table slots ->
          fst
            (Cache_index.make ~pos
               [ (Cache_index.Any Cache_index.Sequence, table, slots) ]))
    in
    make (ints 100L) (ints 0L) (ints 1L)
  in
  let step =
    Rune.jit
      Nx.Ptree.(
        index_s @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
        @-> pools_s
        @-> returns (pair tensor pools_s))
      (fun index g beta q k v ps ->
        let pos = Nx.reshape [| 1; 1; 1; 1 |] (Cache_index.positions index) in
        let layer (v, written) p =
          let o, s =
            Delta_rule.apply ~pos ~g ~beta q k v (Cache_index.read index p)
          in
          (o, Cache_index.write index p s :: written)
        in
        let o, written = List.fold_left layer (v, []) ps in
        (o, List.rev written))
  in
  let pools = ref pools in
  let call () =
    let o, ps = step index g beta q k v (Nx.Ptree.donate pools_s !pools) in
    pools := ps;
    Nx.sync o;
    List.iter (fun (p : _ Cache_index.pool) -> Nx.sync p.entries) ps
  in
  lowered "delta rule" call;
  call

let delta_rules () =
  match List.find_opt opens [ "cuda"; "amd" ] with
  | None -> []
  | Some vendor ->
      [
        ( vendor,
          [
            {
              name = "one token, 8 layers of 32 heads 128, in pools";
              setup =
                (fun () ->
                  let module D = (val Nx.devices [ Lazy.force gpu ]) in
                  delta_rule D.on);
            };
          ] );
      ]

(* A GPU case times its calls only. A dropped GPU result returns to rig's cache
   once a major cycle finalises it, so whether a call's result takes cached
   memory or new memory from the driver, and the words that cost, follows the
   collection's phase. rig's bench counts a create that hits the cache and one
   that misses it exactly. *)
let gpu_metrics = [ Thumper.Metric.wall_time ]

let bench c =
  Thumper.bench_with_setup ~setup:c.setup c.name (fun call -> call ())

let () =
  match Array.to_list Sys.argv with
  | [ _; "--warm" ] ->
      List.iter
        (fun c -> c.setup () ())
        (gpt2
        @ List.concat_map snd (gpt2_gpu ())
        @ parallel @ experts_layer
        @ List.concat_map snd (quant ())
        @ List.concat_map snd (prefills ())
        @ List.concat_map snd (delta_rules ()))
  | _ ->
      (* The eager routed product takes over half a second a call, so its trial
         outlasts the default deadline. *)
      Thumper.run "kaun_decode"
        ~config:Thumper.Config.(default |> deadline 120.)
        ~budgets:[ Thumper.Budget.no_slower_than 0.05 ]
        [
          Thumper.group "Gpt2"
            (List.map bench gpt2
            @ List.map
                (fun (name, cases) ->
                  Thumper.group ~metrics:gpu_metrics name (List.map bench cases))
                (gpt2_gpu ()));
          Thumper.group "Parallel" (List.map bench (parallel @ experts_layer));
          Thumper.group "Quant"
            (List.map
               (fun (name, cases) ->
                 let metrics =
                   if name = "host" then None else Some gpu_metrics
                 in
                 Thumper.group ?metrics name (List.map bench cases))
               (quant ()));
          Thumper.group "Attention"
            (List.map
               (fun (name, cases) ->
                 Thumper.group ~metrics:gpu_metrics name (List.map bench cases))
               (prefills ()));
          Thumper.group "DeltaRule"
            (List.map
               (fun (name, cases) ->
                 Thumper.group ~metrics:gpu_metrics name (List.map bench cases))
               (delta_rules ()));
        ]
      |> exit
