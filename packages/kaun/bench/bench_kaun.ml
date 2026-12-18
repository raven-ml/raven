(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kaun (typed parameter records + composable training step) across a few
   representative workloads:

   - an MLP (784 -> 256 -> 128 -> 10, relu, batch 128, float32, softmax
   cross-entropy) trained one full step with Adam, and separately with SGD; -
   the same MLP's forward pass in isolation; - a small CNN (two conv + max-pool
   blocks then a dense head) trained one full step with Adam; - a 3 x 3
   max-pool's gradient, compiled; - a single Linear layer (512 -> 512, batch
   128) forward, and forward+backward; - a layer norm
   over 8 x 512 tokens of 512 features; - causal attention over 8 heads of 256
   positions, with and without sinks, forward, and its gradient in the queries,
   and that gradient compiled; - the compiled LoRA training step of a small
   Llama (2 blocks of 64 features, a tied table of 256 tokens, rank 8, batch 4
   of 32 tokens), its state donated from one call to the next.

   Every case measures only the operation: inputs, parameters and optimizer
   state are built once in setup, outside the timed region. The train-step cases
   run one full step (forward, loss, backward, optimizer update) from the same
   fixed initial state each call. The Linear and MLP-forward cases isolate
   kaun/lib layer code from the optimizer in vega. *)

(* MLP: 3 layers, 784 -> 256 -> 128 -> 10. *)

let batch = 128
let d_in = 784
let d_h1 = 256
let d_h2 = 128
let d_out = 10
let lr = 1e-3

module Mlp = struct
  type ('a, 'd) t = {
    l1 : ('a, 'd) Kaun.Linear.t;
    l2 : ('a, 'd) Kaun.Linear.t;
    l3 : ('a, 'd) Kaun.Linear.t;
  }

  let walk c { l1; l2; l3 } =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Kaun.Linear.walk l1 in
    let l2 = field c "l2" Kaun.Linear.walk l2 in
    let l3 = field c "l3" Kaun.Linear.walk l3 in
    { l1; l2; l3 }

  let apply p x =
    let open Kaun in
    Linear.apply p.l3
      (Fn.relu (Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 x))))
end

(* CNN: two conv + max-pool blocks then a dense head, channels last, 28x28x1
   inputs, batch 32, float32. Spatial size shrinks 28 -conv3-> 26 -pool2-> 13
   -conv3-> 11 -pool2-> 5, so the head sees 16 * 5 * 5 features. *)

let cnn_batch = 32
let cnn_img = 28
let cnn_feats = 16 * 5 * 5

module Cnn = struct
  type ('a, 'd) t = {
    c1 : ('a, 'd) Kaun.Conv.t;
    c2 : ('a, 'd) Kaun.Conv.t;
    head : ('a, 'd) Kaun.Linear.t;
  }

  let walk c { c1; c2; head } =
    let open Nx.Ptree.Walk in
    let c1 = field c "c1" Kaun.Conv.walk c1 in
    let c2 = field c "c2" Kaun.Conv.walk c2 in
    let head = field c "head" Kaun.Linear.walk head in
    { c1; c2; head }

  let apply p x =
    let open Kaun in
    let h = Pool.max ~window:[| 2; 2 |] (Fn.relu (Conv.apply p.c1 x)) in
    let h = Pool.max ~window:[| 2; 2 |] (Fn.relu (Conv.apply p.c2 h)) in
    Linear.apply p.head (Nx.reshape [| cnn_batch; -1 |] h)
end

(* The Llama example's LoRA step over a small Llama. Each weight is copied to
   storage of its own, as a loaded model's is: a zero initializer's constant
   would fold into the compiled program. The setup compiles the step with one
   call, and each measured call steps the state the call before returned. *)
let lora_cfg : Nx.host Llama.config =
  {
    vocab_size = 256;
    dim = 64;
    n_layers = 2;
    n_heads = 4;
    n_kv_heads = 2;
    head_dim = 16;
    hidden_dim = 128;
    norm_eps = 1e-5;
    rope = Kaun.Rope.make ~head_dim:16 ~context:64 ();
    tied = true;
  }

let lora_step () =
  let params = Nx.Ptree.instantiate (module Llama.Params) in
  let model =
    Nx.Ptree.map params
      (fun _ x -> Nx.copy x)
      (Llama.make ~key:(Nx.Rng.key 0) lora_cfg)
  in
  let adapters = Llama_lora.init ~key:(Nx.Rng.key 1) ~rank:8 model in
  let step = Llama_lora.step lora_cfg ~scale:(Kaun.Lora.Alpha 16.) ~lr model in
  let tokens off =
    Nx.init Nx.int64 [| 4; 32 |] (fun i ->
        Int64.of_int (((i.(0) * 32) + i.(1) + off) mod 256))
  in
  let ids = tokens 0 and labels = tokens 1 in
  let state = ref (Llama_lora.start adapters) in
  let call () =
    let s, loss = step !state ids labels in
    state := s;
    Nx.sync loss
  in
  call ();
  call

(* Kaun_engine's host work over gpt-oss-20b's stores, a full one and one sliding
   over 128 positions, at 64 rows of 131,072 columns. Each measured call is
   abandoned, so every call starts from one state. *)

module Engine = Kaun_engine

let engine_rows = 64

let full_store =
  Engine.Positions { reach = None; every = 1; context = 131072; bytes = 24576 }

let sliding_store =
  Engine.Positions
    { reach = Some 128; every = 1; context = 131072; bytes = 24576 }

let engine ~full ~sliding =
  Engine.make ~rows:engine_rows ~width:131072
    [ (full_store, full); (sliding_store, sliding) ]

let cells = 256

let called e shape ss =
  match Engine.call e shape ss with
  | Ok c -> c
  | Error _ -> failwith "Engine: a call refused"

(* Feeds [ss] in chunks of 4 x 512 until none is due. *)
let rec feed e ss =
  let due =
    List.filter
      (fun s ->
        let v = Engine.numbers e s in
        v.length > v.fed)
      ss
  in
  if due <> [] then begin
    let lanes = List.filteri (fun i _ -> i < 4) due in
    ignore (called e { Engine.batch = 4; seq = 512; cells } lanes);
    feed e ss
  end

(* [n] sequences of [len] tokens, each in a scope of its own, fed. *)
let fed e ~n ~len =
  let ss =
    List.init n (fun i ->
        Result.get_ok
          (Engine.admit e ~scope:(string_of_int i) (Array.init len Fun.id)))
  in
  feed e ss;
  ss

let push_all e ss = List.iter (fun s -> Engine.push e s [| 0 |]) ss

(* 64 decode lanes of 1,024 tokens, after a call that took the setup's edits. *)
let decode_lanes () =
  let e = engine ~full:(64 * 1100) ~sliding:(64 * 200) in
  let ss = fed e ~n:engine_rows ~len:1024 in
  let shape = { Engine.batch = engine_rows; seq = 1; cells } in
  push_all e ss;
  ignore (called e shape ss);
  push_all e ss;
  fun () -> Engine.abandon e (called e shape ss)

(* A sequence of 2,001 tokens joining at 2,000 the slots a finished one left:
   2,000 cells of the full store and 127 of the sliding one, in pieces of
   256. *)
let join_prefix () =
  let e = engine ~full:4096 ~sliding:4096 in
  let prompt = Array.init 2001 Fun.id in
  let a = Result.get_ok (Engine.admit e ~scope:"" prompt) in
  feed e [ a ];
  Engine.finish e a;
  (* A call of another scope takes the finished row's edits. *)
  let other = Result.get_ok (Engine.admit e ~scope:"other" [| 0 |]) in
  ignore (called e { Engine.batch = 1; seq = 1; cells } [ other ]);
  let b = Result.get_ok (Engine.admit e ~scope:"" prompt) in
  let shape = { Engine.batch = 1; seq = 1; cells } in
  fun () -> Engine.abandon e (called e shape [ b ])

(* 64 sequences owing one token each, with free slots for 62 of them: the plan
   suspends the last and calls the others. *)
let plan_suspending () =
  let len = 16 in
  let e = engine ~full:((engine_rows * len) + 62) ~sliding:(64 * 200) in
  let ss = fed e ~n:engine_rows ~len in
  push_all e ss;
  let shapes =
    { Engine.batch = 4; seq = 512; cells }
    :: { Engine.batch = 8; seq = 4; cells }
    :: List.map
         (fun batch -> { Engine.batch; seq = 1; cells })
         [ 1; 2; 4; 8; 16; 32; 64 ]
  in
  let suspensions () = (Engine.counts e).suspensions in
  let before = suspensions () in
  (match Engine.plan e shapes ss with
  | Some c ->
      if suspensions () <> before + 1 then
        failwith "Engine: the plan suspended other than one sequence";
      Engine.abandon e c
  | None -> failwith "Engine: nothing planned");
  fun () ->
    match Engine.plan e shapes ss with
    | Some c -> Engine.abandon e c
    | None -> failwith "Engine: nothing planned"

(* One-hot labels [0; 1; ...; d_out-1] cycled over [n] rows. *)
let one_hot n =
  let labels =
    Nx.init Nx.int64 [| n |] (fun i -> Int64.of_int (i.(0) mod d_out))
  in
  Nx.cast Nx.float32 (Nx.one_hot ~num_classes:d_out labels)

(* The gradient of a 3 × 3 max-pool at stride 2, padded by one, over 8 float32
   images of [56; 56; 64], compiled, warm: windows that overlap, whose
   cotangents sum back onto the image. *)
let max_pool_grad () =
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 1) Nx.float32 [| 8; 56; 56; 64 |] in
  let dy = Nx.Rng.normal ~key:(Nx.Rng.key 2) Nx.float32 [| 8; 28; 28; 64 |] in
  let pool =
    Kaun.Pool.max ~window:[| 3; 3 |] ~stride:[| 2; 2 |]
      ~padding:[| (1, 1); (1, 1) |]
  in
  let grad =
    Rune.jit
      Nx.Ptree.(tensor @-> returns tensor)
      (Rune.grad' (fun x -> Nx.sum (Nx.mul dy (pool x))))
  in
  let call () = Nx.sync (grad x) in
  call ();
  call

let mlp = Nx.Ptree.instantiate (module Mlp)
let cnn = Nx.Ptree.instantiate (module Cnn)

let () =
  Nx.Rng.with_key (Nx.Rng.key 42) @@ fun () ->
  (* MLP: inputs, parameters, and both optimizer states. *)
  let x = Nx.Rng.normal Nx.float32 [| batch; d_in |] in
  let y = one_hot batch in
  let params =
    {
      Mlp.l1 =
        Kaun.Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:d_in ~outputs:d_h1;
      l2 = Kaun.Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:d_h1 ~outputs:d_h2;
      l3 =
        Kaun.Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:d_h2 ~outputs:d_out;
    }
  in
  let loss p = Kaun.Loss.softmax_cross_entropy (Mlp.apply p x) y in
  let adam_state = Vega.adam_init mlp params in
  let sgd_state = Vega.sgd_init mlp params in
  let adam_step () =
    let l, grads = Rune.value_and_grad mlp loss params in
    let params', state' =
      Vega.adam_step mlp ~lr:(Vega.rate lr) adam_state ~params ~grads
    in
    (l, params', state')
  in
  let sgd_step () =
    let l, grads = Rune.value_and_grad mlp loss params in
    let params', state' =
      Vega.sgd_step mlp ~lr:(Vega.rate lr) sgd_state ~params ~grads
    in
    (l, params', state')
  in

  (* CNN: inputs, parameters, and Adam state. *)
  let cx = Nx.Rng.normal Nx.float32 [| cnn_batch; cnn_img; cnn_img; 1 |] in
  let cy = one_hot cnn_batch in
  let cnn_params =
    {
      Cnn.c1 =
        Kaun.Conv.init ~key:(Nx.Rng.next_key ()) ~in_channels:1 ~out_channels:8
          ~kernel_size:[| 3; 3 |];
      c2 =
        Kaun.Conv.init ~key:(Nx.Rng.next_key ()) ~in_channels:8 ~out_channels:16
          ~kernel_size:[| 3; 3 |];
      head =
        Kaun.Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:cnn_feats
          ~outputs:d_out;
    }
  in
  let cnn_loss p = Kaun.Loss.softmax_cross_entropy (Cnn.apply p cx) cy in
  let cnn_state = Vega.adam_init cnn cnn_params in
  let cnn_step () =
    let l, grads = Rune.value_and_grad cnn cnn_loss cnn_params in
    let params', state' =
      Vega.adam_step cnn ~lr:(Vega.rate lr) cnn_state ~params:cnn_params ~grads
    in
    (l, params', state')
  in

  (* A single Linear layer in isolation: forward, and value_and_grad through
     it. *)
  let lin_in = 512 and lin_out = 512 and lin_batch = 128 in
  let lin =
    Kaun.Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:lin_in ~outputs:lin_out
  in
  let lx = Nx.Rng.normal Nx.float32 [| lin_batch; lin_in |] in
  let lin_loss p = Nx.sum (Kaun.Linear.apply p lx) in

  (* A layer norm over an attention block's activations: each lane's mean
     and variance broadcast along its row. *)
  let norm = Kaun.Layer_norm.init ~dim:512 Nx.Host.on in
  let acts = Nx.Rng.normal Nx.float32 [| 8; 512; 512 |] in

  (* Causal attention over 8 heads of 256 positions of 64 features, with and
     without sinks: its output, and its gradient in the queries, eager and
     compiled. *)
  let heads () = Nx.Rng.normal Nx.float32 [| 8; 256; 64 |] in
  let aq = heads () and ak = heads () and av = heads () in
  let sinks = Nx.Rng.normal Nx.float32 [| 8; 1 |] in
  let attend ?sinks q =
    Kaun.Attention.scaled_dot_product_attention ~mask:Nx.causal ?sinks q ak av
  in
  let attend_grad ?sinks q = Rune.grad' (fun q -> Nx.sum (attend ?sinks q)) q in
  let attend_grad_jit =
    Rune.jit Nx.Ptree.(tensor @-> returns tensor) (fun q -> attend_grad q)
  in

  let scores = Nx.Rng.normal ~key:(Nx.Rng.key 1) Nx.float32 [| 8; 512 |] in
  let labels = Nx.create Nx.int64 [| 8 |] (Array.init 8 Int64.of_int) in

  let budgets =
    [
      Thumper.Budget.no_slower_than 0.05; Thumper.Budget.no_more_alloc_than 0.01;
    ]
  in
  Thumper.run "kaun" ~budgets
    [
      Thumper.group "TrainStep"
        [
          Thumper.bench "train step" (fun () -> adam_step ());
          Thumper.bench "sgd train step" (fun () -> sgd_step ());
        ];
      Thumper.group "Forward"
        [ Thumper.bench "apply" (fun () -> Mlp.apply params x) ];
      Thumper.group "Conv"
        [
          Thumper.bench "conv train step" (fun () -> cnn_step ());
          Thumper.bench_with_setup ~setup:max_pool_grad
            "max pool grad compiled 8x56x56x64-3x3s2" (fun call -> call ());
        ];
      Thumper.group "Linear"
        [
          Thumper.bench "linear fwd" (fun () -> Kaun.Linear.apply lin lx);
          Thumper.bench "linear fwd+bwd" (fun () ->
              Rune.value_and_grad
                (Nx.Ptree.instantiate (module Kaun.Linear))
                lin_loss lin);
        ];
      Thumper.group "LayerNorm"
        [
          Thumper.bench "layer norm 8x512x512" (fun () ->
              Kaun.Layer_norm.apply norm acts);
        ];
      Thumper.group "Attention"
        [
          Thumper.bench "causal 8x256x64" (fun () -> attend aq);
          Thumper.bench "causal 8x256x64 grad" (fun () -> attend_grad aq);
          Thumper.bench "causal 8x256x64 grad compiled" (fun () ->
              Nx.sync (attend_grad_jit aq));
          Thumper.bench "causal sinks 8x256x64" (fun () -> attend ~sinks aq);
          Thumper.bench "causal sinks 8x256x64 grad" (fun () ->
              attend_grad ~sinks aq);
        ];
      Thumper.group "Metric"
        [
          Thumper.bench "macro F1 8x512" (fun () ->
              Kaun.Metric.f1 scores labels);
          Thumper.bench "micro F1 8x512" (fun () ->
              Kaun.Metric.f1 ~average:`Micro scores labels);
        ];
      Thumper.group "Lora"
        [
          Thumper.bench_with_setup ~setup:lora_step "llama train step compiled"
            (fun call -> call ());
        ];
      Thumper.group "Engine"
        [
          Thumper.bench_with_setup ~setup:decode_lanes
            "call of 64 decode lanes at 131072 columns" (fun call -> call ());
          Thumper.bench_with_setup ~setup:join_prefix
            "call joining a 2000-token prefix of remembered slots" (fun call ->
              call ());
          Thumper.bench_with_setup ~setup:plan_suspending
            "plan over 64 live sequences with one suspension" (fun call ->
              call ());
        ];
    ]
  |> exit
