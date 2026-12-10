(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The layer loop at gpt-oss's depth, on small random weights placed on CPU:1, a
   device with storage of its own in memory the host addresses: each block
   program compiles and reads its layer's weights and the cache index where they
   lie, writes each pool in its own storage, and a call copies nothing onto
   CPU:1. *)

open Windtrap
open Kaun

let cfg =
  let layers =
    List.init 24 (fun i -> if i mod 2 = 0 then Gpt_oss.Sliding else Full)
  in
  {
    Gpt_oss.vocab_size = 64;
    dim = 32;
    layers;
    window = 4;
    n_heads = 4;
    n_kv_heads = 2;
    head_dim = 8;
    hidden_dim = 32;
    experts = 4;
    experts_per_token = 2;
    swiglu_limit = 7.0;
    norm_eps = 1e-5;
    rope = Rope.make ~head_dim:8 ~context:64 ();
    attention_scale = 1.0 /. sqrt 8.0;
    tied = false;
  }

let cpu1_device = Result.get_ok (Rig.software "CPU:1")

module Cpu1 = (val Nx.devices [ cpu1_device ])

let cpu1 = Cpu1.on
let placed_cfg = Gpt_oss.place_config cpu1 cfg

(* A room of [n] slots a store on CPU:1. *)
let room n = Cache_index.room cpu1 (Counts (fun _ -> n))

(* With [q8_0], the attention projections and the head are packed as Q8_0,
   quantised on the host. *)
let params ?(q8_0 = false) () =
  Nx.Rng.with_key (Nx.Rng.key 7) @@ fun () ->
  let host shape = Nx.mul_s (Nx.Rng.normal Nx.float32 shape) 0.1 in
  let f shape = Nx.place cpu1 (host shape) in
  let linear ?(bias = true) i o =
    { Linear.w = f [| o; i |]; b = (if bias then Some (f [| o |]) else None) }
  in
  let projection ?(bias = true) i o =
    if not q8_0 then Gpt_oss.Float (linear ~bias i o)
    else
      let w = Nx_quant.quantize_q8_0 (host [| o; i |]) in
      let b = if bias then Some (f [| o |]) else None in
      Gpt_oss.Quant { w = Nx_quant.place cpu1 w; b }
  in
  let norm () =
    { Rms_norm.gamma = Nx.place cpu1 (Nx.ones Nx.float32 [| 32 |]) }
  in
  let q = cfg.n_heads * cfg.head_dim and kv = cfg.n_kv_heads * cfg.head_dim in
  let e = cfg.experts and d = cfg.dim and h = cfg.hidden_dim in
  let block _ =
    {
      Gpt_oss.attn_norm = norm ();
      attn =
        { Gpt_oss.qkv = projection d (q + (2 * kv)); out = projection q d };
      sinks = f [| cfg.n_heads |];
      ffn_norm = norm ();
      router = linear d e;
      moe =
        {
          Moe.gate_up = Moe.Float (f [| e; d; 2 * h |]);
          gate_up_bias = f [| e; 2 * h |];
          down = Moe.Float (f [| e; h; d |]);
          down_bias = f [| e; d |];
        };
    }
  in
  {
    Gpt_oss.tok = { Embedding.table = f [| cfg.vocab_size; d |] };
    blocks = List.map block cfg.layers;
    norm = norm ();
    head = Some (projection ~bias:false d cfg.vocab_size);
  }

(* Each pool's storage, read without sharing it: a value over its memory
   would keep the next call from taking it. *)
let storage caches =
  let of_leaf x = [ Nx.Repr.read ~by:"test" x Nx_array.buffer ] in
  List.concat_map
    (fun (c : _ Attention.Cache.t) -> of_leaf c.keys @ of_leaf c.values)
    caches

(* Buffers compare as the byte of memory they start at: a call that wrote a
   value in its own storage returns it over the memory it was given. *)
let at =
  Testable.make
    ~pp:(fun ppf b ->
      Format.fprintf ppf "%s at %d"
        (Rig.name (Rig.Buffer.device b))
        (Rig.Buffer.offset b))
    ~equal:(fun b b' ->
      Rig.Buffer.overlaps b b' && Rig.Buffer.offset b = Rig.Buffer.offset b')

(* [received m f] is [f ()] and the bytes that copies moved into the memory [m]
   while it ran. *)
let received m f =
  let y, events = Rig.Profile.take f in
  let count n = function
    | Rig.Profile.Copy { dst; bytes; _ } when Rig.equal dst m -> n + bytes
    | _ -> n
  in
  (y, List.fold_left count 0 events)

let placement =
  Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)

type claim = Placed | In_place | No_copy

(* [test_blocks claim] runs the loop and checks [claim]: [Placed] that every
   program compiles and the weights, the pools and the output lie on CPU:1,
   [In_place] that every pool is written in its own storage, [No_copy] that a
   call after the first copies nothing onto CPU:1. *)
let test_blocks claim () =
  let p = params () in
  let n0 = 5 and steps = 3 in
  let context = n0 + steps + 1 in
  let caches = Gpt_oss.state cfg Nx.float32 (room context) in
  List.iter
    (fun c ->
      equal ~msg:"the builder places each pool" placement cpu1
        (Nx.placement c.Attention.Cache.keys))
    caches;
  let cached = Layer_loop.cached ~placement:cpu1 placed_cfg p in
  let index = Cache_index.rows ~context [| n0 |] in
  let ids = Nx.create Nx.int64 [| 1; n0 |] (Array.init n0 Int64.of_int) in
  let x, caches = cached caches index ids in
  let x = ref x and caches = ref caches and index = ref index in
  for step = 1 to steps do
    let msg = Printf.sprintf "step %d" step in
    let token = Nx.create Nx.int64 [| 1; 1 |] [| Int64.of_int step |] in
    index := Cache_index.advance !index;
    let before = storage !caches in
    let evaluated = Rune.evaluations () in
    let (x', caches'), uploaded =
      received cpu1_device (fun () -> cached !caches !index token)
    in
    (match claim with
    | Placed ->
        (* Every block program compiles: an evaluated one would compute by
           nx's operations. *)
        equal ~msg:(msg ^ ": no program is evaluated") int evaluated
          (Rune.evaluations ())
    | In_place ->
        equal
          ~msg:(msg ^ ": every pool is written in its own storage")
          (list at) before (storage caches')
    | No_copy ->
        (* The first single-token call compiles its programs. After it, the
           index and the token, host values the layer loop places on CPU:1,
           are placed over their own memory, which CPU:1 reaches (Nx.place),
           and the weights and caches are there already. *)
        if step > 1 then
          equal ~msg:(msg ^ ": nothing is copied onto CPU:1") int 0 uploaded);
    x := x';
    caches := caches'
  done;
  if claim = Placed then begin
    let gamma = (List.hd p.blocks).attn_norm.gamma in
    equal ~msg:"the weights stay placed" placement cpu1 (Nx.placement gamma);
    equal ~msg:"the weights stay readable" float_exact 1.0
      (Nx.item [ 0 ] gamma);
    equal ~msg:"the output is on CPU:1" placement cpu1 (Nx.placement !x)
  end

(* The compiled loop over Q8_0 projections gives the eager model's logits
   for a prompt and a step after it, within float32 sums' error, with every
   program compiled. *)
let test_q8_0 () =
  let p = params ~q8_0:true () in
  let n0 = 5 in
  let context = n0 + 1 in
  let caches () = Gpt_oss.state cfg Nx.float32 (room context) in
  let compiled = Layer_loop.cached ~placement:cpu1 placed_cfg p in
  let eager c index ids =
    Gpt_oss.cached placed_cfg p c
      (Cache_index.place cpu1 index)
      (Nx.place cpu1 ids)
  in
  let agree msg (want, _) (got, _) =
    let logits h = Nx.to_array (Gpt_oss.logits placed_cfg p h) in
    equal ~msg
      (array (float_rel ~rel:1e-4 ~abs:1e-5))
      (logits want) (logits got)
  in
  let evaluated = Rune.evaluations () in
  let index = Cache_index.rows ~context [| n0 |] in
  let ids = Nx.create Nx.int64 [| 1; n0 |] (Array.init n0 Int64.of_int) in
  let want = eager (caches ()) index ids in
  let got = compiled (caches ()) index ids in
  agree "the prompt" want got;
  let index = Cache_index.advance index in
  let token = Nx.create Nx.int64 [| 1; 1 |] [| 3L |] in
  agree "the step"
    (eager (snd want) index token)
    (compiled (snd got) index token);
  equal ~msg:"no program is evaluated" int evaluated (Rune.evaluations ())

(* A cache's store is part of the block program's structure: a loop over both
   layer kinds lowers one block program more than a loop over either alone. *)
let test_two_programs () =
  let lowered layers =
    let cfg = { cfg with Gpt_oss.layers } in
    let p = params () in
    let p = { p with blocks = List.filteri (fun i _ -> i < 2) p.blocks } in
    let caches = Gpt_oss.state cfg Nx.float32 (room 4) in
    let cached =
      Layer_loop.cached ~placement:cpu1 (Gpt_oss.place_config cpu1 cfg) p
    in
    let before = Rune.lowerings () in
    ignore
      (cached caches
         (Cache_index.rows ~context:4 [| 2 |])
         (Nx.create Nx.int64 [| 1; 2 |] [| 1L; 2L |]));
    Rune.lowerings () - before
  in
  let sliding = lowered [ Gpt_oss.Sliding; Gpt_oss.Sliding ] in
  equal ~msg:"two full layers lower as two sliding ones" int sliding
    (lowered [ Gpt_oss.Full; Gpt_oss.Full ]);
  equal ~msg:"sliding then full lowers one block program more" int (sliding + 1)
    (lowered [ Gpt_oss.Sliding; Gpt_oss.Full ])

(* The logits of every position of a 12-token prompt fed to [cached] in
   chunks of 1, 7 and 4 tokens, the last boundary inside a window. *)
let prompt = 12

let ids =
  Nx.create Nx.int64 [| 1; prompt |]
    (Array.init prompt (fun i -> Int64.of_int (7 * i mod 64)))

let logits cfg p h = Nx.to_array (Nx.place Nx.Host.on (Gpt_oss.logits cfg p h))

let chunked cfg p cached =
  let caches = Gpt_oss.state cfg Nx.float32 (room prompt) in
  let table =
    Nx.reshape [| 1; prompt |] (Nx.arange_at cpu1 Nx.int64 0 prompt 1)
  in
  let _, hs, _ =
    List.fold_left
      (fun (at, hs, caches) len ->
        let pos =
          Nx.reshape [| 1; len |] (Nx.arange_at cpu1 Nx.int64 at (at + len) 1)
        in
        let h, caches =
          cached caches
            (Cache_index.make ~pos ~table ())
            (Nx.place cpu1 (Nx.slice [ A; R (at, at + len) ] ids))
        in
        (at + len, h :: hs, caches))
      (0, [], caches) [ 1; 7; 4 ]
  in
  logits cfg p (Nx.concatenate ~axis:1 (List.rev hs))

(* Cached in chunks, the model gives the whole prompt's logits. *)
let test_chunked () =
  let p = params () in
  equal ~msg:"every position"
    (array (float_rel ~rel:1e-4 ~abs:1e-5))
    (logits placed_cfg p (Gpt_oss.hidden placed_cfg p (Nx.place cpu1 ids)))
    (chunked placed_cfg p (Gpt_oss.cached placed_cfg p))

(* The layer loop computes what the whole model compiled as one program
   does. *)
let test_one_program_equals () =
  let cfg = { placed_cfg with Gpt_oss.layers = [ Gpt_oss.Sliding; Full ] } in
  let p = params () in
  let p = { p with blocks = List.filteri (fun i _ -> i < 2) p.blocks } in
  let caches = Nx.Ptree.instantiate (module Gpt_oss.State) in
  let whole =
    Rune.jit
      Nx.Ptree.(
        caches @-> v Cache_index.walk @-> tensor
        @-> returns (pair tensor caches))
      (Gpt_oss.cached cfg p)
  in
  equal ~msg:"every position"
    (array (float_rel ~rel:1e-5 ~abs:1e-6))
    (chunked cfg p whole)
    (chunked cfg p (Layer_loop.cached ~placement:cpu1 cfg p))

let () =
  exit
    (run "gpt-oss layer loop"
       [
         group "block programs"
           [
             test "each compiles and reads its weights and index where they lie"
               (test_blocks Placed);
             test "each writes its cache in the cache's own storage"
               (test_blocks In_place);
             test "a call after the first copies nothing onto CPU:1"
               (test_blocks No_copy);
             test "Q8_0 projections compile to the eager model's logits"
               test_q8_0;
             test "each layer kind runs its own block program" test_two_programs;
             test "cached in chunks gives the whole prompt's logits"
               test_chunked;
             test "the layer loop computes the one-program model"
               test_one_program_equals;
           ];
       ])
