(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* rune's costs, each row a call a user makes. Every input is a host value,
   but a GPU row's, and every row waits for what it computes: an operation over
   values of every set builds a formula and computes nothing, so a row over them
   would time the formula. The rows that share a workload with the former rune's
   suite keep its code and id. *)

let f32 = Nx.float32
let ops = 100

let chain x =
  let t = ref x in
  for _ = 1 to ops do
    t := Nx.sin !t
  done;
  !t

(* rune's chain: [ops] sines and their sum. *)
let chain_sum x = Nx.sum (chain x)

(* Values placed on the host, which compute where they are made and are read
   from their memory. *)
let host x = Nx.place Nx.Host.on x
let one () = host (Nx.Rng.uniform ~key:(Nx.Rng.key 0) f32 [| 1 |])
let floats k = host (Nx.Rng.uniform ~key:(Nx.Rng.key 1) f32 [| k |])

(* rune's chain input: 64 elements. *)
let x64 () = host (Nx.Rng.uniform ~key:(Nx.Rng.key 12) f32 [| 64 |])

(* [y] once the work that computes it is done. *)
let synced y =
  Nx.sync y;
  y

let synced2 (y, z) = (synced y, synced z)
let synced3 (x, y, z) = (synced x, synced y, synced z)

(* [y] once the work that computes each of its arrays is done. *)
let synced_all s y =
  Nx.Ptree.fold s (fun _ x () -> Nx.sync x) y ();
  y

let t = Nx.Ptree.tensor

(* Trace: a step of [ops] sines traced over no row, which evaluates nothing. *)
let trace_rows () =
  let init = one () and none = host (Nx.zeros f32 [| 0; 1 |]) in
  let step c _ = (chain c, ()) in
  [
    Thumper.bench "chain-100" (fun () ->
        synced (fst (Rune.scan t t Nx.Ptree.unit step ~init none)));
  ]

(* Loops: a step of [ops] sines over [rows] rows, eagerly and under forward
   and reverse mode. A cost per operation or per row shows at 100 rows as at
   1000, and one quadratic in the rows a hundredfold. *)
let rows = 100

let loop_rows () =
  let init = one () and xs = host (Nx.zeros f32 [| rows; 1 |]) in
  let step c _ = (chain c, ()) in
  let scan c = fst (Rune.scan t t Nx.Ptree.unit step ~init:c xs) in
  let id = Printf.sprintf "%dx%d" ops rows in
  [
    Thumper.bench ("scan-" ^ id) (fun () -> synced (scan init));
    (* One scan of the step's derivative, and a scan stacking its residuals
       then a reversed scan of its transpose. *)
    Thumper.bench ("scan-jvp-" ^ id) (fun () ->
        synced2 (Rune.jvp' scan init init));
    Thumper.bench ("scan-grad-" ^ id) (fun () ->
        synced (Rune.grad' (fun c -> Nx.sum (scan c)) init));
  ]

(* Declined: [ops] adds of constants in a traced step, under reverse mode and in
   a map, which reach neither the tracer nor the map and compute at the call,
   against the same adds eagerly. Each add is waited for. *)
let adds a b =
  for _ = 1 to ops do
    Nx.sync (Nx.add a b)
  done

let declined_rows () =
  let a = one () and b = one () and xs = host (Nx.zeros f32 [| 1; 1 |]) in
  [
    Thumper.bench "add-1-nx-eager" (fun () -> adds a b);
    Thumper.bench "add-1-under-grad" (fun () ->
        synced
          (Rune.grad'
             (fun x ->
               adds a b;
               Nx.sum x)
             a));
    Thumper.bench "add-1-under-scan" (fun () ->
        synced
          (fst
             (Rune.scan t t Nx.Ptree.unit
                (fun c _ ->
                  adds a b;
                  (c, ()))
                ~init:a xs)));
    Thumper.bench "add-1-under-vmap" (fun () ->
        synced
          (Rune.vmap'
             (fun x ->
               adds a b;
               x)
             xs));
  ]

(* [ops] products by 2, 3 and 2 in turn: each [Nx.mul_s] builds its program,
   equal to the one before last, which forward mode finds again. *)
let scaled_chain x =
  let t = ref x in
  for i = 1 to ops do
    t := Nx.mul_s !t (if i mod 3 = 2 then 3. else 2.)
  done;
  Nx.sum !t

(* DeepChain: rune's chain over 64 elements, eagerly and under forward and
   reverse mode, and a chain of products by scalars under forward mode. *)
let deep_rows () =
  let x = x64 () in
  let v = host (Nx.ones_like x) in
  [
    Thumper.bench "chain-fwd-nx-eager" (fun () -> synced (chain_sum x));
    Thumper.bench "chain-jvp" (fun () -> synced2 (Rune.jvp' chain_sum x v));
    Thumper.bench "chain-grad" (fun () -> synced (Rune.grad' chain_sum x));
    Thumper.bench "scaled-chain-jvp" (fun () ->
        synced2 (Rune.jvp' scaled_chain x v));
  ]

(* Remat: DeepChain's gradient through a remat, whose backward pass computes the
   chain again. *)
let remat_rows () =
  let x = x64 () in
  let f = Rune.remat Nx.Ptree.(tensor @-> returns tensor) chain in
  [
    Thumper.bench "chain-grad" (fun () ->
        synced (Rune.grad' (fun x -> Nx.sum (f x)) x));
  ]

(* MlpGrad: one step's loss and gradient of a three-layer perceptron, 784 to 256
   to 128 to 10, a batch of 128, float32, against its forward pass. *)
type 'a mlp = { w1 : 'a; b1 : 'a; w2 : 'a; b2 : 'a; w3 : 'a; b3 : 'a }

module Mlp = struct
  type ('a, _) t = 'a mlp

  let walk c { w1; b1; w2; b2; w3; b3 } =
    let open Nx.Ptree.Walk in
    let w1 = field c "w1" leaf w1 in
    let b1 = field c "b1" leaf b1 in
    let w2 = field c "w2" leaf w2 in
    let b2 = field c "b2" leaf b2 in
    let w3 = field c "w3" leaf w3 in
    let b3 = field c "b3" leaf b3 in
    { w1; b1; w2; b2; w3; b3 }
end

let mlp = Nx.Ptree.instantiate (module Mlp)

(* Draws held in host memory, so that each use reads them. *)
let normal k shape =
  Nx.place Nx.Host.on (Nx.Rng.normal ~key:(Nx.Rng.key k) f32 shape)

(* rune's relu. *)
let relu x =
  let zero = Nx.scalar_like x 0. in
  Nx.where (Nx.less_equal x zero) zero x

let forward p x =
  let h1 = relu (Nx.add (Nx.matmul x p.w1) p.b1) in
  let h2 = relu (Nx.add (Nx.matmul h1 p.w2) p.b2) in
  Nx.add (Nx.matmul h2 p.w3) p.b3

let mlp_params () =
  let zeros n = Nx.place Nx.Host.on (Nx.zeros f32 [| n |]) in
  {
    w1 = normal 1 [| 784; 256 |];
    b1 = zeros 256;
    w2 = normal 2 [| 256; 128 |];
    b2 = zeros 128;
    w3 = normal 3 [| 128; 10 |];
    b3 = zeros 10;
  }

let mlp_rows () =
  let params = mlp_params () in
  let x = normal 4 [| 128; 784 |] and y = normal 5 [| 128; 10 |] in
  let loss p = Nx.mean (Nx.square (Nx.sub (forward p x) y)) in
  [
    Thumper.bench "mlp forward (nx eager)" (fun () -> synced (loss params));
    Thumper.bench "mlp value_and_grad" (fun () ->
        let l, g = Rune.value_and_grad mlp loss params in
        (synced l, synced_all mlp g));
  ]

(* ConvGrad: the weight gradient of a first convolution layer's sum, 32
   float32 images of [28; 28; 1] into 8 channels by a 3 × 3 kernel, as a
   training step takes it; and the weight and input gradients of a 3 × 3
   depthwise convolution's sum, padded by one, over 8 float32 images of
   [56; 56; 64], one channel a group, eagerly and compiled, warm. *)
let conv_rows () =
  let x = normal 12 [| 32; 28; 28; 1 |] and w = normal 13 [| 8; 3; 3; 1 |] in
  let image = normal 14 [| 8; 56; 56; 64 |] in
  let kernel = normal 15 [| 64; 3; 3; 1 |] in
  let depthwise (x, w) =
    Nx.sum (Nx.conv ~groups:64 ~padding:[| (1, 1); (1, 1) |] x w)
  in
  let pair = Nx.Ptree.(pair tensor tensor) in
  let compiled () =
    let f =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor tensor))
        (fun x w -> Rune.grad pair depthwise (x, w))
    in
    ignore (synced2 (f image kernel));
    f
  in
  [
    Thumper.bench "conv-grad-f32-32x28x28x1-3x3-to-8" (fun () ->
        synced (Rune.grad' (fun w -> Nx.sum (Nx.conv x w)) w));
    Thumper.bench "depthwise-weight-grad-f32-8x56x56x64-3x3" (fun () ->
        synced (Rune.grad' (fun w -> depthwise (image, w)) kernel));
    Thumper.bench "depthwise-input-grad-f32-8x56x56x64-3x3" (fun () ->
        synced (Rune.grad' (fun x -> depthwise (x, kernel)) image));
    Thumper.bench_with_setup "depthwise-grads-jit-f32-8x56x56x64-3x3"
      ~setup:compiled (fun f -> synced2 (f image kernel));
  ]

(* PerSampleGrads: a gradient per example of a batch of 128, one map of reverse
   mode: of an elementwise loss of the example, and of the perceptron's loss of
   the example with respect to its last layer's weights. *)
let per_sample_rows () =
  let params = mlp_params () in
  let x = normal 10 [| 128; 784 |] and c = normal 11 [| 784 |] in
  let ew xi = Nx.sum (Nx.square (Nx.sin (Nx.mul xi c))) in
  let w3_loss xi w3 =
    Nx.sum (Nx.square (forward { params with w3 } (Nx.reshape [| 1; 784 |] xi)))
  in
  [
    Thumper.bench "per-sample grads ew" (fun () ->
        synced (Rune.vmap' (Rune.grad' ew) x));
    Thumper.bench "per-sample mlp w3 grads" (fun () ->
        synced (Rune.vmap' (fun xi -> Rune.grad' (w3_loss xi) params.w3) x));
  ]

(* Jacobians: of a chain of [ops] sines over 64 float32 elements, each one map
   of forward or reverse mode over the elements. *)
let jacobian_rows () =
  let x = x64 () in
  [
    Thumper.bench "jacfwd-64" (fun () -> synced (Rune.jacfwd' chain x));
    Thumper.bench "jacrev-64" (fun () -> synced (Rune.jacrev' chain x));
  ]

(* A map's scan whose output reads no lane computes once, whatever the number of
   lanes: a prefix sum over loads of a lane's 16384 elements and of a capture,
   its output the capture's sum alone, beside 64 lanes. Computed per lane, it
   would take 64 times as long. *)
let shared_rows () =
  let n = 16384 in
  let k = floats n and xs = Nx.reshape [| 64; n |] (floats (64 * n)) in
  let any = Nx.Dtype.Any f32 in
  let prog =
    Nx_kernel.Prog.v
      ~ins:(Iarray.of_list [ any; any ])
      (Iarray.of_list [ Nx_kernel.Prog.In 0; In 1 ])
      ~outs:(Iarray.of_list [ 1 ])
  in
  let scan x =
    Nx.Prim.eval ~by:"bench"
      (Scan
         {
           layout = Nx_array.Layout.contiguous (Iarray.of_list [ n ]);
           axis = 0;
           prog;
           reduction = Monoid (Sum, 0, f32);
           loads = [| Plain x; Plain k |];
           carry = None;
           at = None;
         })
  in
  [
    Thumper.bench "vmap-scan-capture-64-lanes" (fun () ->
        synced (Rune.vmap' scan xs));
  ]

(* Attention's backward pieces: the gradient of a softmax over 8 × 256 rows
   of 256 scores, and of products over the first 256, 512, 768 and 1024 of
   8 × 1024 keys, whose slices' transposes are summed. *)
let attention_rows () =
  let s = normal 12 [| 8; 256; 256 |] and w = normal 13 [| 8; 256; 256 |] in
  let k = normal 14 [| 8; 1024; 64 |] and u = normal 15 [| 8; 1024; 64 |] in
  let prefixes k =
    List.fold_left
      (fun acc n ->
        let first x = Nx.slice [ A; R (0, n) ] x in
        Nx.add acc (Nx.sum (Nx.mul (first k) (first u))))
      (Nx.scalar_like k 0.) [ 256; 512; 768; 1024 ]
  in
  [
    Thumper.bench "softmax-grad-8x256x256" (fun () ->
        synced (Rune.grad' (fun s -> Nx.sum (Nx.mul w (Nx.softmax s))) s));
    Thumper.bench "prefixes-grad-8x1024x64" (fun () ->
        synced (Rune.grad' prefixes k));
  ]

(* Attention's eager gradient under lengths, which computes over groups of
   rows and joins their results: 8 rows of 32 to 256 of 512 keys in order
   and shuffled, 4 heads of 64 query rows of 32, and 512 rows of 8 and 100
   of 128 keys alternating, 2 heads of one query row of 16. *)
let lengths_rows () =
  let case name lens ~h ~tq ~tk ~d =
    let b = Array.length lens in
    let lengths =
      host (Nx.create Nx.int64 [| b |] (Array.map Int64.of_int lens))
    in
    let loss = function
      | [ q; k; v ] ->
          let o, _ = Nx.attention ~lengths ~acc:f32 ~kv:(Nx.Dense { k; v }) q in
          Nx.sum o
      | _ -> invalid_arg "lengths_rows"
    in
    let xs =
      [
        normal 16 [| b; h; tq; d |];
        normal 17 [| b; h; tk; d |];
        normal 18 [| b; h; tk; d |];
      ]
    in
    let s = Nx.Ptree.(list tensor) in
    Thumper.bench name (fun () -> synced_all s (Rune.grad s loss xs))
  in
  [
    case "lengths-grad-sorted-8x512"
      [| 32; 32; 64; 64; 128; 128; 256; 256 |]
      ~h:4 ~tq:64 ~tk:512 ~d:32;
    case "lengths-grad-shuffled-8x512"
      [| 256; 32; 128; 64; 32; 256; 64; 128 |]
      ~h:4 ~tq:64 ~tk:512 ~d:32;
    case "lengths-grad-alternating-512x128"
      (Array.init 512 (fun i -> if i mod 2 = 0 then 8 else 100))
      ~h:2 ~tq:1 ~tk:128 ~d:16;
  ]

(* Attention's eager gradient and jvp in its query alone, the keys and values
   captured, as over a cache, and its jvp in the values alone: 2 × 4 heads of 64
   query rows over 512 keys of 32. *)
let query_rows () =
  let k = normal 19 [| 2; 4; 512; 32 |] and v = normal 20 [| 2; 4; 512; 32 |] in
  let q = normal 21 [| 2; 4; 64; 32 |] in
  let loss q =
    let o, _ = Nx.attention ~acc:f32 ~kv:(Nx.Dense { k; v }) q in
    Nx.sum o
  in
  let t = normal 22 [| 2; 4; 64; 32 |] in
  let values v =
    let o, _ = Nx.attention ~acc:f32 ~kv:(Nx.Dense { k; v }) q in
    Nx.sum o
  in
  let u = normal 23 [| 2; 4; 512; 32 |] in
  [
    Thumper.bench "query-grad-2x4x64x512" (fun () -> synced (Rune.grad' loss q));
    Thumper.bench "query-jvp-2x4x64x512" (fun () ->
        synced2 (Rune.jvp' loss q t));
    Thumper.bench "values-jvp-2x4x64x512" (fun () ->
        synced2 (Rune.jvp' values v u));
  ]

(* Jit: a compiled call's hit path, and rune's chain compiled; a training
   step's update of donated state, written in place; the gradient of a
   compiled call; and compiled operations whose lowering a past fix made
   cheap: indexing, sorting, an FFT, products, dense linear algebra and
   transcendental functions. *)
let n = 4096
let f64 = Nx.float64

let positions k bound =
  host
    (Nx.cast Nx.int64
       (Nx.mul
          (Nx.Rng.uniform ~key:(Nx.Rng.key 2) f32 [| k |])
          (Nx.scalar f32 (Float.of_int bound))))

(* [warm make run] is a case of [run (make ())], the compiled function [make]
   gives compiled in the worker by one uncounted call: compiling may start
   domains, after which thumper cannot fork its workers. *)
let warm name make run =
  Thumper.bench_with_setup name
    ~setup:(fun () ->
      let f = make () in
      ignore (run f);
      f)
    run

let pair_fn () = Nx.Ptree.(tensor @-> tensor @-> returns tensor)
let split_fn () = Nx.Ptree.(tensor @-> returns (pair tensor tensor))
let svd_fn () = Nx.Ptree.(tensor @-> returns (triple tensor tensor tensor))

(* Uniform host values of [dt] in [[lo, hi)]. *)
let between dt k lo hi shape =
  host
    (Nx.add_s
       (Nx.mul_s (Nx.Rng.uniform ~key:(Nx.Rng.key k) dt shape) (hi -. lo))
       lo)

(* [projection ~rows ~outputs ~normed] calls a compiled bfloat16 product of
   [rows] rows of 2880, normed by RMS where [normed], by weights of [outputs]
   rows. *)
let projection ~rows ~outputs ~normed =
  let k = 2880 in
  let pattern = Nx.Pattern.v "x i, o i -> x o | i" in
  let x = host (Nx.full Nx.bfloat16 [| rows; k |] 0.5)
  and scale = host (Nx.full Nx.bfloat16 [| k |] 1.5)
  and w = host (Nx.full Nx.bfloat16 [| outputs; k |] 0.25) in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun x scale w ->
        let x = if normed then Nx.rms_norm ~eps:1e-5 ~scale x else x in
        Nx.contract Nx.bfloat16 pattern x w)
  in
  fun () -> f x scale w

(* A recurrent step's products: 16 rows of 256 by two [256; 256] weights through
   [tanh]. [widened] reads bfloat16 operands and widens them to float32 where
   the products read them. [cast_step] scans two trips of a bfloat16 carry by
   float32 weights it captures, each cast to bfloat16 in the step, as a model
   trained in mixed precision writes it. A product that reads a weight narrow
   converts it in its kernel, where every row shares it. *)
let step_args () =
  let w k = Nx.mul_s (normal k [| 256; 256 |]) 0.05 in
  (normal 3 [| 16; 256 |], (w 1, w 2))

let narrow_args () =
  let bf x = host (Nx.cast Nx.bfloat16 x) in
  let c, (w1, w2) = step_args () in
  (bf c, (bf w1, bf w2))

let widened (c, (w1, w2)) =
  let wide = Nx.cast f32 in
  Nx.tanh (Nx.matmul (Nx.matmul (wide c) (wide w1)) (wide w2))

let cast_step xs (c, (w1, w2)) =
  let bf = Nx.cast Nx.bfloat16 in
  let step c _ = (Nx.tanh (Nx.matmul (Nx.matmul c (bf w1)) (bf w2)), ()) in
  Nx.cast f32 (fst (Rune.scan t t Nx.Ptree.unit step ~init:(bf c) xs))

(* [stepped f args] is [f] compiled over a row block and two weights, called on
   [args]. *)
let stepped f args =
  let g =
    Rune.jit Nx.Ptree.(pair tensor (pair tensor tensor) @-> returns tensor) f
  in
  fun () -> g args

(* An MXFP4 weight of [shape], its last axis the inputs: codes drawn
   uniformly, every block's scale 1. *)
let mxfp4 shape =
  let n = Array.length shape in
  let codes = Array.copy shape and scales = Array.copy shape in
  codes.(n - 1) <- shape.(n - 1) / 2;
  scales.(n - 1) <- shape.(n - 1) / 32;
  Nx_quant.mxfp4
    ~scales:(host (Nx.full Nx.uint8 scales 127))
    (host
       (Nx.cast Nx.uint8
          (Nx.mul_s (between f32 51 0. 1. codes) 255.)))

(* A two-layer perceptron's loss over a batch of 32 rows of 64 inputs, 128
   hidden units and 10 outputs (rune's workload). *)
let small_mlp = Nx.Ptree.(pair (pair tensor tensor) (pair tensor tensor))

let small_loss ((w1, b1), (w2, b2)) x =
  let h = Nx.tanh (Nx.add (Nx.matmul x w1) b1) in
  let y = Nx.add (Nx.matmul h w2) b2 in
  Nx.mean (Nx.mul y y)

let grad_of_jit () =
  let p =
    ( (between f32 30 (-0.1) 0.1 [| 64; 128 |], host (Nx.zeros f32 [| 128 |])),
      (between f32 31 (-0.1) 0.1 [| 128; 10 |], host (Nx.zeros f32 [| 10 |])) )
  and x = between f32 32 (-1.) 1. [| 32; 64 |] in
  warm "grad-of-jit-mlp-float32"
    (fun () ->
      let l =
        Rune.jit Nx.Ptree.(small_mlp @-> tensor @-> returns tensor) small_loss
      in
      fun p -> Rune.grad small_mlp (fun p -> l p x) p)
    (fun g -> synced_all small_mlp (g p))

(* [k] rows of 64 written into a donated table of 4096 rows, each call taking
   the last one's result. The rows combine in the table's memory, a store of
   16 rows costing about the eager call's 2 us, where a pass over the table
   would cost 50 times that. Where [flat], the table is held flat and reshaped
   to rows around the scatter, which keeps it in place. *)
let donated_scatter ?(flat = false) k =
  let slots = 4096 and width = 64 in
  Thumper.bench_with_setup
    (Printf.sprintf "scatter-%d-rows-into-donated-%s%dx%d" k
       (if flat then "flat-" else "")
       slots width)
    ~setup:(fun () ->
      let write cache u i =
        let p = Nx.reshape [| k; 1 |] i in
        if not flat then Nx.scatter ~axis:0 p u cache
        else
          let rows = Nx.reshape [| slots; width |] cache in
          Nx.reshape [| slots * width |] (Nx.scatter ~axis:0 p u rows)
      in
      let g =
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
          write
      in
      let u = between f32 33 (-1.) 1. [| k; width |] in
      let i =
        host
          (Nx.create Nx.int64 [| k |]
             (Array.init k (fun r -> Int64.of_int (r * (slots / k)))))
      in
      let shape = if flat then [| slots * width |] else [| slots; width |] in
      let table = host (Nx.zeros f32 shape) in
      (g, ref (g (Nx.donate table) u i), u, i))
    (fun (g, table, u, i) ->
      table := g (Nx.donate !table) u i;
      synced !table)

(* The keys of 8 tokens of 8 heads of 64, a rotation's two halves concatenated,
   their heads and token axes swapped, written into a donated cache of 4096
   slots, each call taking the last one's result: the scatter reads the updates
   where the concatenation stores them, with no copy. *)
let rotated_scatter () =
  let slots = 4096 and heads = 8 and dim = 64 and tokens = 8 in
  Thumper.bench_with_setup "scatter-rotated-keys-into-donated-4096x8x64"
    ~setup:(fun () ->
      let write cache k i =
        let half j =
          Nx.slice [ Nx.A; Nx.A; Nx.A; Nx.R (j * dim / 2, (j + 1) * dim / 2) ] k
        in
        let k = Nx.concatenate ~axis:3 [ Nx.neg (half 1); half 0 ] in
        let u = Nx.reshape [| tokens; heads; dim |] (Nx.swapaxes 1 2 k) in
        Nx.scatter ~axis:0 (Nx.reshape [| tokens; 1; 1 |] i) u cache
      in
      let g =
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
          write
      in
      let k = between f32 34 (-1.) 1. [| 1; heads; tokens; dim |] in
      let i =
        host
          (Nx.create Nx.int64 [| tokens |]
             (Array.init tokens (fun r -> Int64.of_int (r * 7))))
      in
      let cache = host (Nx.zeros f32 [| slots; heads; dim |]) in
      (g, ref (g (Nx.donate cache) k i), k, i))
    (fun (g, cache, k, i) ->
      cache := g (Nx.donate !cache) k i;
      synced !cache)

(* The log density of 8 Gaussian processes at 11 points and its gradient in
   each process's values and log length scale and amplitude, in float64: a
   Cholesky factor of each covariance, a triangular solve and the log of the
   factor's diagonal (rune's workload). *)
let gaussian () =
  let chains = 8 and m = 11 in
  let params = Nx.Ptree.(pair tensor tensor) in
  let pts =
    host (Nx.init f64 [| m |] (fun i -> Float.of_int (i.(0) - (m / 2))))
  in
  let sq =
    Nx.square (Nx.sub (Nx.reshape [| m; 1 |] pts) (Nx.reshape [| 1; m |] pts))
  in
  let jitter = Nx.mul_s (Nx.eye f64 m) 1e-6 in
  let density (h, f) =
    let scale i =
      Nx.reshape [| chains; 1; 1 |] (Nx.exp (Nx.slice [ Nx.A; Nx.I i ] h))
    in
    let rho = scale 0 and alpha = scale 1 in
    let cov =
      Nx.add jitter
        (Nx.mul (Nx.square alpha)
           (Nx.exp (Nx.div sq (Nx.mul_s (Nx.square rho) (-2.)))))
    in
    let l = Nx.cholesky cov in
    let w = Nx.solve_triangular l f in
    Nx.sub
      (Nx.mul_s (Nx.sum (Nx.square w)) (-0.5))
      (Nx.sum (Nx.log (Nx.diagonal l)))
  in
  let p =
    ( between f64 34 0. 1. [| chains; 2 |],
      between f64 35 (-1.) 1. [| chains; m |] )
  in
  let out = Nx.Ptree.pair Nx.Ptree.tensor params in
  warm
    (Printf.sprintf "gaussian-process-grad-float64-%dx%d" chains m)
    (fun () ->
      Rune.jit
        Nx.Ptree.(params @-> returns out)
        (Rune.value_and_grad params density))
    (fun g -> synced_all out (g p))

(* The outer product of a vector taken from the lower triangle of each of 256
   covariances of 11 variables in float64, as an observation takes it from a
   Gaussian's. They fill 250 kB, past a core's first cache, where a row is best
   stored upwards. *)
let downdate () =
  let n = 256 and m = 11 in
  let covs = between f64 36 (-1.) 1. [| n; m; m |]
  and gains = between f64 37 (-1.) 1. [| n; m |] in
  warm
    (Printf.sprintf "downdate-lower-float64-%dx%dx%d" n m m)
    (fun () ->
      Rune.jit (pair_fn ()) (fun p k ->
          let column = Nx.reshape [| n; m; 1 |] k
          and row = Nx.reshape [| n; 1; m |] k in
          Nx.sub p (Nx.tril (Nx.mul column row))))
    (fun f -> synced (f covs gains))

(* [n] software devices of one set, named apart from every other set's. *)
let software_set =
  let sets = ref 0 in
  fun n ->
    incr sets;
    let name i = Printf.sprintf "bench-jit-%d-%d" !sets i in
    Nx.devices
      (List.init n (fun i -> Result.get_ok (Rig.software (name i))))

(* Holds rig's cache epochs past a row's measurement. An epoch ends after a
   count of the collector's major cycles, and the call that ends one returns
   every device's idle cached memory, allocating as it does. Where an end falls
   among the measured calls turns on all the worker allocated before, which
   changes with the build, and the row's words would change with it. The running
   epoch ends at the next cycle; the allocation after it starts one that
   outlasts the run. *)
let hold_epochs () =
  ignore (Rig.set_cache_epoch 1 : int);
  ignore (Rig.set_cache_epoch (1 lsl 30) : int);
  Gc.full_major ()

let sine shape seed =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun j -> 0.3 *. sin (Float.of_int ((seed * 7919) + j))))

(* A two-layer perceptron's training step: its weights less a tenth of the
   gradient of its output's mean square. *)
let perceptron_step (x, (w1, w2)) =
  let loss (w1, w2) =
    let y = Nx.matmul (Nx.tanh (Nx.matmul x w1)) w2 in
    Nx.mean (Nx.mul y y)
  in
  let g1, g2 = Rune.grad Nx.Ptree.(pair tensor tensor) loss (w1, w2) in
  (Nx.sub w1 (Nx.mul_s g1 0.1), Nx.sub w2 (Nx.mul_s g2 0.1))

let perceptron_fn () =
  Nx.Ptree.(pair tensor (pair tensor tensor) @-> returns (pair tensor tensor))

(* The perceptron's step over a batch of 64 placed at [batch] and its weights
   at [on], compiled, as a call. *)
let perceptron_call ~on batch =
  let x = Nx.place batch (sine [| 64; 64 |] 3) in
  let w =
    (Nx.place on (sine [| 64; 128 |] 1), Nx.place on (sine [| 128; 16 |] 2))
  in
  let f = Rune.jit (perceptron_fn ()) perceptron_step in
  fun () -> ignore (synced2 (f (x, w)))

(* The compile bench's data-parallel step, warm: the perceptron, its batch cut
   across 16 software devices, the gradient summed across them before the
   update. Its call is one program of rig's, its storage made per call. *)
let data_parallel_step () =
  warm "devices/dp-step-16"
    (fun () ->
      let (module S) = software_set 16 in
      perceptron_call ~on:S.on (S.split ~axis:0))
    (fun call -> call ())

(* The perceptron's step, warm, compiled on a software device of its own from
   each of four domains: the measured domain's call runs while the other three
   call theirs, every launch on the host's one pool. *)
let stepping_domains = 4

let domain_steps () =
  Thumper.bench_with_setup "devices/step-4-domains"
    ~setup:(fun () ->
      let calls =
        List.init stepping_domains (fun _ ->
            let (module S) = software_set 1 in
            perceptron_call ~on:S.on S.on)
      in
      List.iter (fun call -> call ()) calls;
      let stop = Atomic.make false in
      let rival call =
        Domain.spawn (fun () ->
            while not (Atomic.get stop) do
              call ()
            done)
      in
      (List.hd calls, stop, List.map rival (List.tl calls)))
    ~teardown:(fun (_, stop, rivals) ->
      Atomic.set stop true;
      List.iter Domain.join rivals)
    (fun (call, _, _) -> call ())

(* A switch over a value cut across 4 software devices, warm: each call reads
   the index on the program's device and runs one branch's kernels. *)
let sharded_switch () =
  warm "devices/switch-4"
    (fun () ->
      let (module S) = software_set 4 in
      let x = Nx.place (S.split ~axis:0) (sine [| 4096 |] 3) in
      let i = Nx.place S.on (Nx.scalar Nx.int32 1l) in
      let f i x =
        Rune.switch Nx.Ptree.tensor i
          [ (fun () -> Nx.sin x); (fun () -> Nx.cos x) ]
      in
      let g = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) f in
      fun () -> ignore (synced (g i x)))
    (fun call -> call ())

(* A check over a value cut across 4 software devices, warm: one reduction of
   its flags across them, the datum's element gathered at the first false,
   and the check of the one flag that results. *)
let sharded_check () =
  warm "devices/check-4"
    (fun () ->
      let (module S) = software_set 4 in
      let x = Nx.place (S.split ~axis:0) (sine [| 4096 |] 3) in
      let f x =
        Nx.check Nx.Ptree.tensor (Nx.less_s (Nx.abs x) 2.) x (fun _ _ -> Exit);
        Nx.neg x
      in
      let g = Rune.jit Nx.Ptree.(tensor @-> returns tensor) f in
      fun () -> ignore (synced (g x)))
    (fun call -> call ())

(* The backward call of one layer [relu (h w)] of fully sharded training, warm:
   512 by 512 float32 weights and a batch of 64, both cut along axis 0 across
   8 software devices, the weights gathered whole on each. *)
let sharded_backward () =
  warm "devices/fsdp-backward-8"
    (fun () ->
      hold_epochs ();
      let (module S) = software_set 8 in
      let d = 512 in
      let layer (w, h) =
        let y = Nx.matmul h (Nx.place S.on w) in
        Nx.maximum y (Nx.zeros_like y)
      in
      let two = Nx.Ptree.(pair tensor tensor) in
      let backward =
        Rune.jit
          Nx.Ptree.(two @-> tensor @-> returns two)
          (fun wh dy -> snd (Rune.vjp two Nx.Ptree.tensor layer wh) dy)
      in
      let w = Nx.place (S.split ~axis:0) (sine [| d; d |] 0) in
      let h = Nx.place (S.split ~axis:0) (sine [| 64; d |] 4) in
      let dy = Nx.place (S.split ~axis:0) (sine [| 64; d |] 5) in
      fun () -> ignore (synced2 (backward (w, h) dy)))
    (fun call -> call ())

(* The distances from the centre of a 104 x 104 grid over [[-1, 1)], and the sum
   of 14 rational terms over them, each of a multiple of [r]. *)
let grid () =
  let n = 104 in
  let c = Nx.sub_s (Nx.div_s (Nx.arange_f f64 0. (Float.of_int n) 1.) 52.) 1. in
  let xs = Nx.reshape [| n; 1 |] c and ys = Nx.reshape [| 1; n |] c in
  host (Nx.sqrt (Nx.add (Nx.mul xs xs) (Nx.mul ys ys)))

let waves grid r =
  List.fold_left
    (fun acc k ->
      let rk = Nx.mul_s r (Float.of_int k) in
      Nx.add acc (Nx.div (Nx.sub rk grid) (Nx.add_s (Nx.mul rk grid) 1.)))
    (Nx.zeros_like grid) (List.init 14 succ)

let tri_fn () = Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)

(* [hist] targets that [hist_k] updates land on: a histogram, or a small
   table's gradient. *)
let hist = 16
let hist_k = 1 lsl 20
let histogram p u into = Nx.scatter ~combine:Nx.Add ~axis:0 p u into

(* A scan's step that adds [scan_k] updates into a fresh target of
   [scan_n] zeros, then into its carry. *)
let scan_n = 1024
let scan_k = 4

let scan_scatter xs c0 =
  let step c r =
    let idx = Nx.cast Nx.int64 (Nx.mul_s r (Float.of_int scan_n)) in
    let y = Nx.scatter ~combine:Nx.Add ~axis:0 idx r (Nx.zeros_like c) in
    (Nx.add c y, Nx.sum y)
  in
  fst (Rune.scan' step ~init:c0 xs)

(* [levels_summed at s] chains nine levels and sums them, as a likelihood over a
   tree's levels does: level [l] reduces a [45; b] float64 producer through an
   [8; 45] matrix to the scalar the next level reads, [b] from 256 to 1, and the
   sum reads each scalar again. Its constants are placed at [at]. *)
let levels_summed at =
  let terms = 45 and rows = 8 in
  let n = Nx.init f64 [| terms; 1 |] (fun i -> float i.(0)) in
  let g = Nx.place at (Nx.lgamma (Nx.add_s n 1.)) and n = Nx.place at n in
  let c =
    Nx.init f64 [| rows; terms |] (fun i ->
        1. /. float (1 + (((i.(0) * 7) + (i.(1) * 3)) mod 13)))
  in
  let c = Nx.place at c in
  let tau b =
    Nx.place at
      (Nx.init f64 [| 1; b |] (fun i -> 1.5 +. (float (i.(1) mod 11) /. 10.)))
  in
  let taus = List.map tau [ 256; 128; 64; 32; 16; 8; 4; 2; 1 ] in
  let level s tau =
    let x = Nx.mul s tau in
    let w = Nx.exp (Nx.sub (Nx.sub (Nx.mul n (Nx.log x)) x) g) in
    Nx.sum (Nx.log (Nx.matmul (Nx.mul s c) w))
  in
  fun s ->
    let zero = Nx.zeros_like s in
    let step (acc, prev) tau =
      let v = level (Nx.add s (Nx.mul_s prev 1e-300)) tau in
      (Nx.add acc v, v)
    in
    fst (List.fold_left step (zero, zero) taus)

(* [selected_series x] is a series of 25 terms in [x], one of two by the sign of
   [x]. *)
let selected_series x =
  let series c =
    let term s k = Nx.add_s (Nx.mul s x) (c /. Float.of_int k) in
    List.fold_left term x (List.init 25 succ)
  in
  Nx.where (Nx.less_s x 0.) (series 1.) (series (-2.))

let jit_rows () =
  let x = x64 () and a = one () and b = one () in
  let level_scale = host (Nx.scalar f64 1.) in
  let hist_positions = positions hist_k hist and hist_updates = floats hist_k in
  let hist_into = floats hist in
  let scan_rows = between f32 40 0. 1. [| 64; scan_k |] in
  let scan_carry = host (Nx.zeros f32 [| scan_n |]) in
  let xs = floats n and ps = positions n n and g = floats n in
  let logits = between f32 62 (-4.) 4. [| 512; 32 |] in
  let into = floats 1024 and us = floats 16 and qs = positions 16 1024 in
  (* The same updates from a value's second element, 4 bytes past 16. *)
  let us_off = Nx.slice [ Nx.R (1, 17) ] (floats 17) in
  let stacked =
    List.init 64 (fun i -> between f32 (100 + i) (-1.) 1. [| 64 |])
  in
  let points k = between f64 70 (-1.) 1. [| k |]
  and widths k = between f64 71 0.1 1. [| k; 1 |] in
  let points5 = points 5 and widths5 = widths 5 in
  let points7 = points 7 and widths7 = widths 7 in
  let columns7 = between f32 73 (-1.) 1. [| 7 |]
  and rows1024 = between f32 74 0.1 1. [| 1024; 1 |] in
  let nodes = between f64 72 (-1.) 1. [| 16; 1; 1 |] in
  let zs = host (Nx.cast Nx.complex64 xs) in
  let m = Nx.reshape [| 64; 64 |] xs in
  let pm = between f32 36 (-1.) 1. [| 64; 64 |] in
  let square16 =
    host (Nx.cast Nx.bfloat16 (between f32 38 (-1.) 1. [| 256; 256 |]))
  in
  let exp_rows = positions 4096 64 in
  let table = between f32 37 (-1.) 1. [| 4096; 64 |]
  and tokens = positions 1024 4096 in
  let sa =
    host
      (Nx.add
         (between f64 38 0. 1. [| 32; 32 |])
         (Nx.mul_s (Nx.eye f64 32) 32.))
  and sb = between f64 39 0. 1. [| 32 |] in
  let sym =
    let a = between f32 40 (-1.) 1. [| 64; 8; 8 |] in
    host (Nx.add a (Nx.matrix_transpose a))
  in
  let symmetric k seed =
    let a = between f64 seed (-1.) 1. [| k; k |] in
    host (Nx.add a (Nx.matrix_transpose a))
  in
  let sym64 = symmetric 64 60 and sym128 = symmetric 128 61 in
  let angles = between f32 41 (-30.) 30. [| 65536 |] in
  let angles64 = between f64 41 (-30.) 30. [| 65536 |] in
  let bases = between f32 43 0.01 30. [| 65536 |] in
  let exponents = between f32 47 (-3.) 3. [| 65536 |] in
  let shapes16 = between Nx.float16 65 0.5 10. [| 65536 |]
  and tails16 = between Nx.float16 66 0.01 0.99 [| 65536 |] in
  let trials = host (Nx.full Nx.int32 [| 65536 |] 100l)
  and chances = between f32 67 0. 1. [| 65536 |] in
  let scaled = between f32 49 (-1.) 1. [| 100; 400 |] in
  let long_rows = between f64 53 (-1.) 1. [| 100; 50500 |] in
  let short_rows = between f32 57 (-1.) 1. [| 4096; 32 |] in
  let tailed_rows = between f32 57 (-1.) 1. [| 4096; 31 |] in
  let wide_rows = between f32 65 (-1.) 1. [| 128; 4096 |]
  and row_offsets = between f32 66 (-1.) 1. [| 128; 1 |]
  and row_scales = between f32 67 0.5 2. [| 128; 1 |] in
  let wide = between f64 50 0. 1. [| 1_000_000 |] in
  let kv_cache = between f32 58 (-1.) 1. [| 4096; 128 |]
  and kv_row = between f32 59 (-1.) 1. [| 1; 128 |] in
  let normed = between f32 63 (-1.) 1. [| 64; 256 |]
  and normed_by = between f32 64 (-1.) 1. [| 256; 128 |] in
  let views =
    List.map
      (fun (k, rows) -> between f32 k (-1.) 1. [| rows; 64 |])
      [ (60, 1000); (61, 24); (62, 3072) ]
  in
  let radius = host (Nx.full f64 [| 1 |] 0.7) in
  let experts_ids = positions 64 32 |> Nx.reshape [| 16; 4 |] in
  let experts_x = between f32 52 (-1.) 1. [| 16; 1; 256 |] in
  let prompt_ids = positions 2048 32 |> Nx.reshape [| 512; 4 |] in
  let prompt_x = between f32 53 (-1.) 1. [| 512; 1; 256 |] in
  let large_a = between f32 77 (-1.) 1. [| 1024; 1024 |]
  and large_b = between f32 78 (-1.) 1. [| 1024; 1024 |] in
  let wide_a = between f32 79 (-1.) 1. [| 256; 300 |]
  and wide_b = between f32 80 (-1.) 1. [| 300; 512 |] in
  let linear_x = between f32 63 (-1.) 1. [| 3328; 440 |]
  and linear_w = between f32 64 (-1.) 1. [| 1792; 440 |] in
  let narrow_x = between f32 81 (-1.) 1. [| 1024; 440 |]
  and narrow_w = between f32 82 (-1.) 1. [| 128; 440 |] in
  let masked_a = between f32 101 (-1.) 1. [| 256; 512 |]
  and masked_b = between f32 102 (-1.) 1. [| 512; 256 |]
  and squares_x = between f64 106 (-1.) 1. [| 1024; 2048 |]
  and squares_y = between f64 107 (-1.) 1. [| 1024; 2048 |] in
  let kept key shape =
    host (Nx.less_s (Nx.Rng.uniform ~key:(Nx.Rng.key key) f32 shape) 0.75)
  in
  let masked_product kept () =
    Rune.jit (pair_fn ()) (fun a b ->
        let terms =
          Nx.mul (Nx.unsqueeze ~axes:[ 2 ] a) (Nx.unsqueeze ~axes:[ 0 ] b)
        in
        Nx.sum ~axes:[ 1 ]
          (Nx.where
             (Nx.unsqueeze ~axes:[ 2 ] kept)
             terms (Nx.scalar_like terms 0.)))
  in
  let few_a = between f32 83 (-1.) 1. [| 64; 1024 |]
  and few_b = between f32 84 (-1.) 1. [| 1024; 128 |] in
  let long_a = between f32 85 (-1.) 1. [| 512; 8192 |]
  and long_b = between f32 86 (-1.) 1. [| 8192; 512 |] in
  let linear () =
    let pattern = Nx.Pattern.v "x i, o i -> x o | i" in
    Rune.jit (pair_fn ()) (fun x w -> Nx.contract Nx.float32 pattern x w)
  in
  let exp_x = between f32 65 (-1.) 1. [| 8; 4096 |]
  and exp_m = between f32 66 (-1.) 1. [| 4096; 512 |] in
  let narrow dt x = host (Nx.cast dt x) in
  let exp_x16 = narrow Nx.bfloat16 exp_x
  and exp_m16 = narrow Nx.bfloat16 exp_m
  and sin_x = narrow Nx.float16 exp_x
  and sin_m = narrow Nx.float16 exp_m in
  let log_x = between f64 68 0.5 2. [| 1; 4096 |]
  and log_m = between f64 69 (-1.) 1. [| 4096; 512 |] in
  let sigmoid_x = between f32 70 (-1.) 1. [| 1; 4096 |] in
  let square_x = between f32 71 (-1.) 1. [| 2048; 4096 |]
  and square_m = between f32 72 (-1.) 1. [| 4096; 2 |] in
  let dropout_key = Nx.Rng.key 4
  and dropout_x = between f32 67 (-1.) 1. [| 1024; 1024 |] in
  let x1m = between f64 13 (-1.) 1. [| 1_000_000 |] in
  let dirichlet_key = Nx.Rng.key 3 in
  let concentrations = host (Nx.full f32 [| 4096; 8 |] 2.) in
  let longs = positions (1 lsl 20) max_int in
  let leaves = List.init 64 (fun k -> between f32 (100 + k) (-1.) 1. [| 4 |]) in
  [
    warm "add-1-hit"
      (fun () -> Rune.jit (pair_fn ()) Nx.add)
      (fun f -> synced (f a b));
    (* A compiled draw of rows of 8: the gamma draws, their row's greatest,
       its integer limb sums and the quotients. *)
    warm "dirichlet-f32-4Kx8"
      (fun () ->
        Rune.jit
          Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
          (fun key a -> Nx.Rng.dirichlet ~key a))
      (fun f -> synced (f dirichlet_key concentrations));
    (* A step that calls OCaml between two additions: its program evaluated
       around the callback, each addition a compiled call. *)
    warm "callback-1-hit"
      (fun () ->
        let s = Nx.Ptree.(tensor @-> returns tensor) in
        Rune.jit (pair_fn ()) (fun a b ->
            let c = Nx.add a b in
            Nx.add (Rune.callback s ~like:c Fun.id c) b))
      (fun f -> synced (f a b));
    (* The same around a callback over 64 donated arguments: each argument
       becomes a value of its own, asked against every other argument. *)
    warm "callback-over-64-donated"
      (fun () ->
        let s = Nx.Ptree.(tensor @-> returns tensor) in
        Rune.jit
          Nx.Ptree.(list tensor @-> returns (list tensor))
          (fun xs ->
            let x = List.hd xs in
            let c = Rune.callback s ~like:x Fun.id x in
            List.map (fun y -> Nx.add y c) xs))
      (fun f ->
        synced_all
          Nx.Ptree.(list tensor)
          (f (List.map (fun l -> Nx.donate (Nx.copy l)) leaves)));
    warm "jit run chain"
      (fun () -> Rune.jit' chain_sum)
      (fun f -> synced (f x));
    (* A root whose solver only returns what the step computed: the call runs
       the solution, and no residual. *)
    warm "chain-100-rooted-hit"
      (fun () ->
        Rune.jit' (fun x ->
            let y = chain x in
            Rune.root Nx.Ptree.tensor
              ~residual:(fun r -> Nx.sub r y)
              (fun () -> y)))
      (fun f -> synced (f x));
    (* A call that stacks a map's lanes, under a map of other lanes than
       those it was first traced in. *)
    warm "lanes-3-after-2-hit"
      (fun () ->
        let a = Rune.axis () in
        let g = Rune.jit' (fun x -> Nx.add x (Nx.sum (Rune.lanes a x))) in
        ignore (Rune.vmap' ~axis:a g (host (Nx.ones f32 [| 2; 1 |])));
        (Rune.vmap' ~axis:a g, host (Nx.ones f32 [| 3; 1 |])))
      (fun (f, xs) -> synced (f xs));
    grad_of_jit ();
    Thumper.bench_with_setup "donated-step-4096"
      ~setup:(fun () ->
        let step =
          Rune.jit (pair_fn ()) (fun w g ->
              Nx.sub w (Nx.mul (Nx.scalar_like w 0.01) g))
        in
        let w = ref (step (Nx.donate (floats n)) g) in
        (step, w))
      (fun (step, w) ->
        w := step (Nx.donate !w) g;
        synced !w);
    (* 64 rows of 64, each a sine, stacked: each row is computed into its region
       of the result, where a selection would compute every row's sines at each
       element. *)
    warm "stack-64-sines-of-64"
      (fun () ->
        Rune.jit
          Nx.Ptree.(list tensor @-> returns tensor)
          (fun xs -> Nx.stack (List.map Nx.sin xs)))
      (fun f -> synced (f stacked));
    warm "gather-4096"
      (fun () -> Rune.jit (pair_fn ()) (fun p x -> Nx.take p x))
      (fun f -> synced (f ps xs));
    (* 4096 rows of a table of 64 exponentials: each is computed once,
       where computed at each row read it would be 64 times. *)
    warm "take-4096-of-exp-64x64"
      (fun () ->
        Rune.jit (pair_fn ()) (fun p t -> Nx.take ~axis:0 p (Nx.exp t)))
      (fun f -> synced (f exp_rows pm));
    warm "scatter-1024x16"
      (fun () ->
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
          (fun p u into -> Nx.scatter ~axis:0 p u into))
      (fun f -> synced (f qs us into));
    (* A scatter whose updates are a view off 16 bytes reads them where they
       lie, as it does at 16 bytes, with no copy kernel before it. *)
    warm "scatter-1024x16-of-a-view-off-16"
      (fun () ->
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
          (fun p u into -> Nx.scatter ~axis:0 p u into))
      (fun f -> synced (f qs us_off into));
    (* A histogram: 2^20 updates added into 16 targets, which the threads
       take in chunks. *)
    warm "scatter-add-1048576-into-16"
      (fun () -> Rune.jit (tri_fn ()) histogram)
      (fun f -> synced (f hist_positions hist_updates hist_into));
    (* A scan whose 64 steps each scatter 4 updates into a fresh target of
       1024 zeros: a scatter is a kernel of its own and fills its storage. *)
    warm "scan-scatter-64-trips"
      (fun () -> Rune.jit (pair_fn ()) scan_scatter)
      (fun f -> synced (f scan_rows scan_carry));
    donated_scatter 16;
    (* An embedding's gradient: 1024 tokens' rows added into a table of
       zeros. *)
    warm "take-grad-1024-of-4096x64"
      (fun () ->
        Rune.jit (pair_fn ()) (fun i table ->
            Rune.grad'
              (fun t ->
                let e = Nx.take ~axis:0 i t in
                Nx.sum (Nx.mul e e))
              table))
      (fun f -> synced (f tokens table));
    donated_scatter 1024;
    donated_scatter ~flat:true 1024;
    rotated_scatter ();
    (* A sort keeping its positions: keys and positions sorted together. *)
    warm "sort-with-positions-4096"
      (fun () -> Rune.jit (split_fn ()) (fun x -> Nx.sort x))
      (fun f -> synced2 (f xs));
    (* gpt-oss's router at a prompt of 512 tokens: the first 4 of 32 logits of
       each. *)
    warm "top-k-4-of-512x32"
      (fun () -> Rune.jit (split_fn ()) (fun x -> Nx.top_k ~k:4 x))
      (fun f -> synced2 (f logits));
    (* The same router at 4096 tokens, past the comparisons a first k ranks in
       one kernel: it takes a round a key kept. *)
    warm "top-k-4-of-4096x32"
      (fun () ->
        let logits = between f32 65 (-4.) 4. [| 4096; 32 |] in
        let f = Rune.jit (split_fn ()) (fun x -> Nx.top_k ~k:4 x) in
        fun () -> f logits)
      (fun f -> synced2 (f ()));
    (* The greatest value of each channel: a kernel keeps 3 accumulators a
       batch element, which no power of two of lanes holds. *)
    warm "max-float32-of-8x3x224x224"
      (fun () ->
        let images = between f32 66 (-4.) 4. [| 8; 3; 224; 224 |] in
        let f = Rune.jit' (Nx.max ~axes:[ 2; 3 ]) in
        fun () -> f images)
      (fun f -> synced (f ()));
    (* A compiled variance and root, which scale every lane. *)
    warm "var-float64-1M"
      (fun () -> Rune.jit' Nx.var)
      (fun f -> synced (f x1m));
    warm "std-float64-1M"
      (fun () -> Rune.jit' Nx.std)
      (fun f -> synced (f x1m));
    warm "fft-4096"
      (fun () -> Rune.jit' (fun x -> Nx.fft x))
      (fun f -> synced (f zs));
    warm "matmul-64"
      (fun () -> Rune.jit (pair_fn ()) Nx.matmul)
      (fun f -> synced (f m m));
    (* A product that every core shares. nx's [contract] group times it eagerly
       under the same name, as it does the next row's. *)
    warm "matmul-f32-1024"
      (fun () -> Rune.jit (pair_fn ()) Nx.matmul)
      (fun f -> synced (f large_a large_b));
    (* A product of 300 terms, unrolled by 4: no divisor of its 75 trips fills
       half a block of 64, so its last block is short. *)
    warm "matmul-f32-256x300x512"
      (fun () -> Rune.jit (pair_fn ()) Nx.matmul)
      (fun f -> synced (f wide_a wide_b));
    (* Products and a sum of squares whose masked terms count for nothing: a
       flag for each of the 512 terms, one for each element of the first matrix,
       and one for each square. *)
    warm "matmul-masked-f32-256x512x256"
      (masked_product (kept 103 [| 1; 512 |]))
      (fun f -> synced (f masked_a masked_b));
    warm "matmul-masked-each-f32-256x512x256"
      (masked_product (kept 104 [| 256; 512 |]))
      (fun f -> synced (f masked_a masked_b));
    warm "squares-masked-f64-1024x2048"
      (fun () ->
        let kept = kept 105 [| 1024; 2048 |] in
        Rune.jit (pair_fn ()) (fun x y ->
            let d = Nx.sub x y in
            Nx.sum ~axes:[ 1 ]
              (Nx.where kept (Nx.mul d d) (Nx.scalar_like d 0.))))
      (fun f -> synced (f squares_x squares_y));
    (* 64 rows by a matrix whose terms lie 512 bytes apart: the host reads it in
       place, since a panel of it would not repay its copy. *)
    warm "matmul-f32-64x1024x128"
      (fun () -> Rune.jit (pair_fn ()) Nx.matmul)
      (fun f -> synced (f few_a few_b));
    (* 8192 terms, whose panel would take 512 KiB of a thread's stack: the host
       packs and sums 256 of them at a time. *)
    warm "matmul-f32-512x8192x512"
      (fun () -> Rune.jit (pair_fn ()) Nx.matmul)
      (fun f -> synced (f long_a long_b));
    (* A linear layer's product as Kaun.Linear computes it, its weight stored
       [out; in]: 3328 rows of 440 inputs to 1792 outputs, TESSERA's medium
       student's feed-forward layer. *)
    warm "linear-float32-3328x440-to-1792" linear (fun f ->
        synced (f linear_x linear_w));
    (* Few outputs, whose weight the host packs in 8 panels: the cores share
       groups of rows of each. *)
    warm "linear-float32-1024x440-to-128" linear (fun f ->
        synced (f narrow_x narrow_w));
    (* A mixture of experts' product, 16 tokens of 4 ids each through 32
       MXFP4 experts of 256 by 256, compiled: each row contracts with its own
       expert's matrix alone. *)
    warm "experts-mxfp4-16x4of32-256"
      (fun () ->
        let w = mxfp4 [| 32; 256; 256 |] in
        Rune.jit (pair_fn ()) (fun ids x -> Nx_quant.apply_experts ~ids w x))
      (fun f -> synced (f experts_ids experts_x));
    (* The same experts for a prompt of 512 tokens: the rows of a block that
       share an expert read each of its decoded values. *)
    warm "experts-mxfp4-512x4of32-256"
      (fun () ->
        let w = mxfp4 [| 32; 256; 256 |] in
        Rune.jit (pair_fn ()) (fun ids x -> Nx_quant.apply_experts ~ids w x))
      (fun f -> synced (f prompt_ids prompt_x));
    (* A SwiGLU between two experts' products, as gpt-oss's feed-forward block
       runs it, for the 16 tokens: its sigmoid stored once per element of the
       first product, which each output of the second reads. *)
    warm "experts-swiglu-mxfp4-16x4of32-256"
      (fun () ->
        let up = mxfp4 [| 32; 512; 256 |] and down = mxfp4 [| 32; 256; 256 |] in
        Rune.jit (pair_fn ()) (fun ids x ->
            let h = Nx_quant.apply_experts ~ids up x in
            let half i =
              Nx.slice [ Nx.A; Nx.A; Nx.R (i * 256, (i + 1) * 256) ] h
            in
            let g = half 0 and l = half 1 in
            Nx_quant.apply_experts ~ids down
              (Nx.mul (Nx.mul g (Nx.sigmoid g)) (Nx.add_s l 1.))))
      (fun f -> synced (f experts_ids experts_x));
    (* An exponential of 8 rows of 4096 that every output of their product by a
       4096 by 512 matrix reads: stored, it costs 8 x 4096 exponentials, where
       each output computing it would cost 512 times that. *)
    warm "exp-then-matmul-float32-8x4096-by-512"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.exp x) m))
      (fun f -> synced (f exp_x exp_m));
    (* The same at bfloat16 and, for a sine, float16, which compute through
       float32; a logarithm of one float64 row and a sigmoid of one float32 row,
       a vector by a matrix, where inlined each of the 512 outputs computes the
       row's 4096 again. *)
    warm "exp-then-matmul-bfloat16-8x4096-by-512"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.exp x) m))
      (fun f -> synced (f exp_x16 exp_m16));
    warm "sin-then-matmul-float16-8x4096-by-512"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.sin x) m))
      (fun f -> synced (f sin_x sin_m));
    warm "log-then-matmul-float64-1x4096-by-512"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.log x) m))
      (fun f -> synced (f log_x log_m));
    warm "sigmoid-then-matmul-float32-1x4096-by-512"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.sigmoid x) m))
      (fun f -> synced (f sigmoid_x exp_m));
    (* A square of 2048 rows of 4096, by a 4096 by 2 matrix: computed in the
       product, the 32 MB rows are read once; stored, they are also written and
       read again. *)
    warm "square-then-matmul-float32-2048x4096-by-2"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.mul x x) m))
      (fun f -> synced (f square_x square_m));
    (* A product of 64 rows by a 4096 by 512 matrix plus one of 128 more columns
       by a 128 by 512 matrix, as a quantised product adds its remainder over
       blocks of 32: one kernel, whose second sum runs in a loop after the
       product's. On the host its tile and unroll are the product's alone. *)
    warm "matmul-plus-remainder-float32-64x4096-by-512"
      (fun () ->
        let x = between f32 73 (-1.) 1. [| 64; 4096 |]
        and w = between f32 74 (-1.) 1. [| 4096; 512 |]
        and s = between f32 75 (-1.) 1. [| 64; 128 |]
        and v = between f32 76 (-1.) 1. [| 128; 512 |] in
        let f =
          Rune.jit
            Nx.Ptree.(
              tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
            (fun x w s v -> Nx.add (Nx.matmul x w) (Nx.matmul s v))
        in
        fun () -> f x w s v)
      (fun f -> synced (f ()));
    (* A dropout mask of 1024 by 1024 that two operations read, a product and a
       column sum: on the host it is stored at float32, the type both read. *)
    warm "dropout-mask-float32-1024x1024"
      (fun () ->
        Rune.jit
          Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
          (fun key x ->
            let p = Nx.full_like x 0.9 in
            let m = Nx.cast Nx.float32 (Nx.Rng.bernoulli ~key p) in
            Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m)))
      (fun f -> synced (f dropout_key dropout_x));
    (* Sixteen slices of a 64 by 64 value, each shifted, concatenated along the
       columns: their stores write strided regions of one result, which run as
       one launch. *)
    warm "concatenate-16-column-slices-64x64"
      (fun () ->
        Rune.jit
          Nx.Ptree.(tensor @-> returns tensor)
          (fun x ->
            Nx.concatenate ~axis:1
              (List.init 16 (fun i ->
                   Nx.add_s
                     (Nx.slice [ Nx.A; Nx.R (4 * i, (4 * i) + 4) ] x)
                     (Float.of_int i)))))
      (fun f -> synced (f pm));
    (* gpt-oss's projections on the host, bfloat16, compiled. A prompt's 512
       rows of 2880 by a query's weights [4096; 2880], whose rows each output
       reads again; one row of a decode step by the key, query and value weights
       [5120; 2880], which stream; that row as an RMS norm computes it, by those
       weights and by Q8_0 weights [4096; 2880]. *)
    warm "projection-bfloat16-512x2880-to-4096"
      (fun () -> projection ~rows:512 ~outputs:4096 ~normed:false)
      (fun f -> synced (f ()));
    warm "projection-bfloat16-1x2880-to-5120"
      (fun () -> projection ~rows:1 ~outputs:5120 ~normed:false)
      (fun f -> synced (f ()));
    warm "normed-projection-bfloat16-1x2880-to-5120"
      (fun () -> projection ~rows:1 ~outputs:5120 ~normed:true)
      (fun f -> synced (f ()));
    warm "normed-q8_0-projection-1x2880-to-4096"
      (fun () ->
        let k = 2880 in
        let x = host (Nx.full Nx.bfloat16 [| 1; k |] 0.5)
        and scale = host (Nx.full Nx.bfloat16 [| k |] 1.5) in
        let w =
          Nx_quant.place Nx.Host.on
            (Nx_quant.blocks Q8_0
               (Nx.full Nx.uint8 [| 4096; k / 32 * 34 |] 0x11))
        in
        let f =
          Rune.jit (pair_fn ()) (fun x scale ->
              Nx_quant.apply w (Nx.rms_norm ~eps:1e-5 ~scale x))
        in
        fun () -> f x scale)
      (fun f -> synced (f ()));
    warm "widened-bfloat16-step-16x256x256"
      (fun () -> stepped widened (narrow_args ()))
      (fun f -> synced (f ()));
    (* The gradient of 8 sines through a remat, compiled: the backward pass
       stores the remat's computed argument and computes the sines again. A
       longer chain takes too long to compile. *)
    warm "remat-chain-8-grad-hit"
      (fun () ->
        let sines x =
          List.fold_left (fun t _ -> Nx.sin t) x (List.init 8 Fun.id)
        in
        let f = Rune.remat Nx.Ptree.(tensor @-> returns tensor) sines in
        Rune.jit' (Rune.grad' (fun x -> Nx.sum (f (Nx.neg x)))))
      (fun g -> synced (g x));
    (* A function of bfloat16 values, computed through float32 in vectors whose
       lanes are stored whole. *)
    warm "tanh-bfloat16-256x256"
      (fun () -> Rune.jit' Nx.tanh)
      (fun f -> synced (f square16));
    (* Values clipped to two constants, one comparison each. *)
    warm "clip-float32-64x64"
      (fun () -> Rune.jit' (Nx.clamp ~min:(-0.5) ~max:0.5))
      (fun f -> synced (f pm));
    (* A product of a value's positive part, whose maximum the product reads
       once per column. *)
    warm "maximum-matmul-float32-64"
      (fun () ->
        Rune.jit (pair_fn ()) (fun x w ->
            Nx.matmul (Nx.maximum x (Nx.zeros_like x)) w))
      (fun f -> synced (f pm m));
    (* An LU factorization with partial pivoting and two triangular solves,
       each a call of nx's routine. *)
    warm "solve-float64-32"
      (fun () -> Rune.jit (pair_fn ()) Nx.solve)
      (fun f -> synced (f sa sb));
    (* One call of nx's routine, over a batch. *)
    warm "eigh-float32-64x8x8"
      (fun () -> Rune.jit (split_fn ()) (fun a -> Nx.eigh f32 a))
      (fun f -> synced2 (f sym));
    (* One call over one uniform symmetric matrix. *)
    warm "eigh-float64-64"
      (fun () -> Rune.jit (split_fn ()) (fun a -> Nx.eigh f64 a))
      (fun f -> synced2 (f sym64));
    warm "eigh-float64-128"
      (fun () -> Rune.jit (split_fn ()) (fun a -> Nx.eigh f64 a))
      (fun f -> synced2 (f sym128));
    (* One call over the same matrices. *)
    warm "svd-float64-64"
      (fun () -> Rune.jit (svd_fn ()) (fun a -> Nx.svd f64 a))
      (fun f -> synced3 (f sym64));
    warm "svd-float64-128"
      (fun () -> Rune.jit (svd_fn ()) (fun a -> Nx.svd f64 a))
      (fun f -> synced3 (f sym128));
    gaussian ();
    downdate ();
    (* Sines of a buffer's angles in [[-30, 30]]; sines of angles a tanh
       bounds to [[-30, 30]], which need no long reduction, read net of the
       tanh row; and tanh, one exponential each. *)
    warm "sin-float32-64K"
      (fun () -> Rune.jit' Nx.sin)
      (fun f -> synced (f angles));
    warm "sin-float64-64K"
      (fun () -> Rune.jit' Nx.sin)
      (fun f -> synced (f angles64));
    warm "sin-bounded-float32-64K"
      (fun () -> Rune.jit' (fun x -> Nx.sin (Nx.mul_s (Nx.tanh x) 30.)))
      (fun f -> synced (f angles));
    warm "tanh-float32-64K"
      (fun () -> Rune.jit' Nx.tanh)
      (fun f -> synced (f angles));
    (* The counts of 1024 keys below each angle, in no order: the data decides
       each round of a search, so a branch there is mispredicted. *)
    warm "searchsorted-float32-64K-in-1K"
      (fun () ->
        let keys = host (Nx.linspace f32 (-30.) 30. 1024) in
        Rune.jit' (Nx.searchsorted ~side:`Left keys))
      (fun f -> synced (f angles));
    (* 2^20 int64s below 2^62 cast to float32: the host converts each through
       a double rounded to odd, so that it rounds once. *)
    warm "cast-int64-float32-1M"
      (fun () -> Rune.jit' (Nx.cast f32))
      (fun f -> synced (f longs));
    (* 2^20 normal draws from a key argument: a Box-Muller transform, whose sine
       and cosine read an angle its uniform bounds below 2 pi. *)
    warm "normal-float32-1M"
      (fun () ->
        ( Rune.jit
            Nx.Ptree.(Nx.Rng.ptree @-> returns tensor)
            (fun key -> Nx.Rng.normal ~key f32 [| 1 lsl 20 |]),
          Nx.Rng.key 53 ))
      (fun (f, key) -> synced (f key));
    (* 2^16 float16 gamma quantiles, shapes in [0.5, 10): the guess and the
       Halley steps, each an incomplete gamma whose regions every element
       computes. *)
    warm "gammaincinv-float16-64K"
      (fun () -> Rune.jit (pair_fn ()) Nx.gammaincinv)
      (fun f -> synced (f shapes16 tails16));
    (* 2^16 binomial counts of 100 trials from a key argument, probabilities in
       [0, 1): a fifth by inversion, the rest by transformed rejection. *)
    warm "binomial-float32-64K"
      (fun () ->
        ( Rune.jit
            Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> tensor @-> returns tensor)
            (fun key n p -> Nx.Rng.binomial ~key n p),
          Nx.Rng.key 54 ))
      (fun (f, key) -> synced (f key trials chances));
    (* The gradient in its radius [r] of a sum over a 104 x 104 grid of [w / (1
       + w^2)], [w] the sum of 14 terms of multiples of [r], which 28 operations
       broadcast: reverse mode sums a cotangent over the grid for each, and each
       reads [w]'s, which computes every term of the cell. *)
    warm "grad-broadcast-radius-float64-104x104"
      (fun () ->
        let grid = grid () in
        Rune.jit'
          (Rune.grad' (fun r ->
               let w = waves grid r in
               Nx.sum (Nx.div w (Nx.add_s (Nx.mul w w) 1.)))))
      (fun g -> synced (g radius));
    (* Nine chained levels returned summed: stored, each level is reduced once,
       where computed in each reader the sum reduces every level again. *)
    warm "levels-summed-float64-9x45x8"
      (fun () -> Rune.jit' (levels_summed Nx.Host.on))
      (fun f -> synced (f level_scale));
    (* A running sum over the negated logs of uniform draws, as nested
       sampling's error estimate: its windows of 16 read each element up to 16
       times, which compute each draw and its log once when stored. *)
    warm "cumsum-neg-log-uniform-8x1024"
      (fun () ->
        ( Rune.jit
            Nx.Ptree.(Nx.Rng.ptree @-> returns tensor)
            (fun key ->
              let u = Nx.Rng.uniform ~key f64 [| 8; 1024 |] in
              Nx.cumsum ~axis:1 (Nx.neg (Nx.log u))),
          Nx.Rng.key 48 ))
      (fun (f, key) -> synced (f key));
    (* A running sum of a cheap value, its windows of 400 each computing it
       again at every trip when inlined: stored, it is computed once. *)
    warm "cumsum-scaled-float32-100x400"
      (fun () -> Rune.jit' (fun x -> Nx.cumsum ~axis:1 (Nx.mul_s x 2.)))
      (fun f -> synced (f scaled));
    (* A running sum of a value of its positions, as nested sampling's
       shrinkage: each result adds the totals of the blocks of 16 before it,
       each reduced once when stored, where inlined it reduces them again. *)
    warm "cumsum-reciprocals-float64-1024"
      (fun () ->
        Rune.jit' (fun x ->
            let left =
              Nx.rsub_s 1025. (Nx.arange_f_at Nx.Host.on f64 0. 1024. 1.)
            in
            Nx.mul x (Nx.cumsum (Nx.recip left))))
      (fun f -> synced (f level_scale));
    (* A running sum along rows of 50500 terms: chunks of 16, then their
       chunks, a few operations per element. *)
    warm "cumsum-float64-100x50500"
      (fun () -> Rune.jit' (fun x -> Nx.cumsum ~axis:1 x))
      (fun f -> synced (f long_rows));
    (* Running sums along rows of 32 terms: two chunks of 16, then a window
       over their last terms. *)
    warm "cumsum-float32-4096x32"
      (fun () -> Rune.jit' (fun x -> Nx.cumsum ~axis:1 x))
      (fun f -> synced (f short_rows));
    (* Running sums along rows of 31 terms: a chunk of 16 and the 15 terms past
       it, summed once, where each result summed them again. *)
    warm "cumsum-float32-4096x31"
      (fun () -> Rune.jit' (fun x -> Nx.cumsum ~axis:1 x))
      (fun f -> synced (f tailed_rows));
    (* 128 rows of 4096 numbers, each row with its own offset and scale,
       squashed to bytes. A vector of bytes is a part of a cache line: cores
       that shared a row out would share its lines, where cores that each take
       rows share none. *)
    warm "squashed-rows-uint8-128x4096"
      (fun () ->
        Rune.jit' (fun x ->
            let y = Nx.tanh (Nx.mul (Nx.sub x row_offsets) row_scales) in
            Nx.cast Nx.uint8 (Nx.mul_s (Nx.add_s y 1.) 127.)))
      (fun f -> synced (f wide_rows));
    (* Powers of bases in [[0.01, 30)] to exponents in [[-3, 3)]. *)
    warm "pow-float32-64K"
      (fun () -> Rune.jit (pair_fn ()) Nx.pow)
      (fun f -> synced (f bases exponents));
    (* A double-word sum of 10^6 float64 numbers, both words returned: a tree
       of 20 levels, a program of a few levels each, whose stores hold each
       program's results. *)
    warm "wide-sum-1e6"
      (fun () ->
        Rune.jit (split_fn ()) (fun x ->
            let s = Nx_wide.sum (Nx_wide.v x) in
            (Nx_wide.hi s, Nx_wide.lo s)))
      (fun f -> synced2 (f wide));
    (* A decode step's key cache: its 4096 rows of 128 and the step's new row,
       concatenated into the cache the next step reads, 2 MiB copied. *)
    warm "kv-concat-decode"
      (fun () ->
        Rune.jit (pair_fn ()) (fun cache row ->
            Nx.concatenate ~axis:0 [ cache; row ]))
      (fun f -> synced (f kv_cache kv_row));
    (* Blocks of 1000, 24 and 3072 rows of 64 concatenated and doubled: 1 MiB
       read and 1 MiB written for little arithmetic. *)
    warm "cat-3-views-scaled-4096x64"
      (fun () ->
        Rune.jit
          Nx.Ptree.(list tensor @-> returns tensor)
          (fun xs -> Nx.mul_s (Nx.concatenate ~axis:0 xs) 2.))
      (fun f -> synced (f views));
    (* A norm of 64 rows of 256 before their product by 256 x 128: the norm's
       map stays a kernel of its own, which the product would compute again at
       each of its 128 output columns. *)
    warm "rms-norm-matmul-64x256x128"
      (fun () -> Rune.jit (pair_fn ()) (fun x m -> Nx.matmul (Nx.rms_norm x) m))
      (fun f -> synced (f normed normed_by));
    (* One of two series of 25 terms by the sign of a point moved by a width,
       for 7 points and 7 widths, then 1024: the selection reads data, so every
       output computes both, and outputs in vectors of their own wait on none.
       Then the sum of one over 16 nodes, for 5 and 5. *)
    warm "selected-series-f64-7x7"
      (fun () ->
        Rune.jit (pair_fn ()) (fun points widths ->
            selected_series (Nx.add points widths)))
      (fun f -> synced (f points7 widths7));
    warm "selected-series-f32-1024x7"
      (fun () ->
        Rune.jit (pair_fn ()) (fun points widths ->
            selected_series (Nx.add points widths)))
      (fun f -> synced (f columns7 rows1024));
    warm "selected-series-summed-f64-16x5x5"
      (fun () ->
        Rune.jit (tri_fn ()) (fun points widths nodes ->
            Nx.sum ~axes:[ 0 ]
              (selected_series (Nx.add points (Nx.mul widths nodes)))))
      (fun f -> synced (f points5 widths5 nodes));
    data_parallel_step ();
    domain_steps ();
    sharded_backward ();
    sharded_switch ();
    sharded_check ();
  ]

(* Loops whose lanes stop apart: Newton's iteration for one value's square root,
   to a relative residual, mapped over 256 lanes from 0.5 to 10,000, whose lanes
   stop after 4 to 10 trips, each held at its donor meanwhile (rune's
   workload). *)
let lanes = 256

let lane_newton a =
  Rune.iterate' ~max:64
    ~until:(fun x -> Nx.less (Nx.abs (Nx.sub (Nx.mul x x) a)) (Nx.mul_s a 1e-5))
    (fun x -> Nx.mul_s (Nx.add x (Nx.div a x)) 0.5)
    (Nx.add_s a 1.)

let lane_values () =
  let spread i = Float.of_int i.(0) /. Float.of_int (lanes - 1) in
  host (Nx.init f32 [| lanes |] (fun i -> 0.5 *. (20_000. ** spread i)))

let lane_rows () =
  let a = lane_values () in
  let mapped = Rune.vmap' lane_newton in
  [
    Thumper.bench (Printf.sprintf "vmap-newton-%d-lanes-eager" lanes) (fun () ->
        synced (mapped a));
  ]

(* Bodies: a scan in a custom_jvp rule under grad, inside a total's collect: the
   rule's program threads the total's running value through the scan's steps,
   each adding its row's sum (rune's workload, 64 x 16 rows). *)
let added = Rune.Total.make ()

let scanned_rule =
  Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
      let y =
        fst
          (Rune.scan'
             (fun c xi ->
               Rune.Total.add added (Nx.sum xi);
               (Nx.add c (Nx.sin xi), c))
             ~init:(Nx.zeros_like (Nx.get [ 0 ] x))
             x)
      in
      (y, fun dx -> Nx.sum ~axes:[ 0 ] (Nx.mul (Nx.cos x) dx)))

let grad_rule_in_scope x =
  Rune.grad'
    (fun x ->
      let y, _ =
        Rune.Total.collect added
          ~init:(host (Nx.scalar f32 0.))
          (fun () -> scanned_rule x)
      in
      Nx.sum y)
    x

let body_rows () =
  let rows = Nx.reshape [| 64; 16 |] (floats (64 * 16)) in
  [
    Thumper.bench "grad-scan-in-a-rule-in-a-total-scope-eager" (fun () ->
        synced (grad_rule_in_scope rows));
  ]

(* Totals: 64 lanes, each adding its row's sum and, on each of a scan's 16
   trips, the row's element, to a total collected around the map, which adds the
   lanes of each addition in turn. *)
let summed = Rune.Total.make ()

let lane_sums r =
  Rune.Total.add summed (Nx.sum r);
  fst
    (Rune.scan'
       (fun c xi ->
         Rune.Total.add summed xi;
         (Nx.add c xi, c))
       ~init:(Nx.zeros_like (Nx.get [ 0 ] r))
       r)

(* A total collected inside a map of [k] lanes, to which each of a scan's 4
   trips adds the block Gᵀ G of every lane's state G, gathered with
   [Rune.lanes]: one [[k; k]] value, whatever the number of lanes. *)
let blocks = Rune.Total.make ()

let alike_blocks k =
  let a = Rune.axis () in
  let xs = Nx.reshape [| 4; k |] (floats (4 * k)) in
  let lane d =
    let (h, _), g =
      Rune.Total.collect blocks
        ~init:(host (Nx.zeros f32 [| k; k |]))
        (fun () ->
          Rune.scan'
            (fun h x ->
              let h = Nx.tanh (Nx.add (Nx.mul h d) x) in
              let gh = Rune.lanes a h in
              Rune.Total.add blocks (Nx.matmul (Nx.transpose gh) gh);
              (h, h))
            ~init:(Nx.zeros_like d) xs)
    in
    Nx.add (Nx.sum h) (Nx.sum (Nx.matmul g (Nx.reshape [| k; 1 |] d)))
  in
  Rune.vmap' ~axis:a lane

(* A total collected inside a map of 64 lanes, to which a remat adds each
   lane's row: a sum that starts as one value and takes the lanes its additions
   give it. *)
let own = Rune.Total.make ()

let lane_own r =
  snd
    (Rune.Total.collect own ~init:(host (Nx.zeros f32 [| 16 |])) (fun () ->
         Rune.remat
           Nx.Ptree.(tensor @-> returns tensor)
           (fun r ->
             Rune.Total.add own r;
             Nx.sum r)
           r))

let total_rows () =
  let rows = Nx.reshape [| 64; 16 |] (floats (64 * 16)) in
  let around f =
    snd
      (Rune.Total.collect summed
         ~init:(host (Nx.scalar f32 0.))
         (fun () -> ignore (synced (f rows))))
  in
  let k = 256 in
  let ds = Nx.reshape [| k; k |] (floats (k * k)) in
  [
    Thumper.bench "vmap-scan-64-lanes-eager" (fun () ->
        synced (around (Rune.vmap' lane_sums)));
    warm "vmap-scan-64-lanes-replay"
      (fun () -> Rune.jit' (Rune.vmap' lane_sums))
      (fun g -> synced (around g));
    Thumper.bench "vmap-remat-own-total-64-lanes-eager" (fun () ->
        synced (Rune.vmap' lane_own rows));
    warm "vmap-scan-alike-total-256-lanes-replay"
      (fun () -> Rune.jit' (alike_blocks k))
      (fun g -> synced (g ds));
  ]

(* Roots: the gradient of a scan whose step holds a root, x² = a + r for each
   row r, its solve Newton's iteration and its linear solve the default dense
   one: the backward scan solves the transposed system once per row. *)
let root_rows () =
  (* The gradient at [a] of x = a², whose linear solve halves its error 50
     times. *)
  let jit_solved a =
    let solve =
      Rune.jit' (fun b ->
          let rec go n x =
            if n = 0 then x
            else go (n - 1) (Nx.add (Nx.mul_s x 0.5) (Nx.mul_s b 0.5))
          in
          go 50 b)
    in
    let squared a =
      Rune.root Nx.Ptree.tensor
        ~linear_solve:(fun _ b -> solve b)
        ~residual:(fun x -> Nx.sub x (Nx.mul a a))
        (fun () -> Nx.mul a a)
    in
    fun () -> Rune.grad' (fun a -> Nx.sum (squared a)) a
  in
  let rs = floats 16 and a = host (Nx.full f32 [| 1 |] 2.) in
  let sqrt_root a =
    Rune.root Nx.Ptree.tensor
      ~residual:(fun x -> Nx.sub (Nx.mul x x) a)
      (fun () ->
        Rune.iterate' ~max:32
          ~until:(fun x ->
            Nx.less_s (Nx.max (Nx.abs (Nx.sub (Nx.mul x x) a))) 1e-5)
          (fun x -> Nx.mul_s (Nx.add x (Nx.div a x)) 0.5)
          (Nx.add_s a 1.))
  in
  let f a =
    let c, _ =
      Rune.scan' ~init:a
        (fun c r -> (sqrt_root (Nx.add c (Nx.reshape [| 1 |] r)), c))
        rs
    in
    Nx.sum c
  in
  [
    Thumper.bench "grad-root-in-scan-16-eager" (fun () ->
        synced (Rune.grad' f a));
    (* Compiled: each row's derivative solves the root's linear system. *)
    warm "grad-root-in-scan-16-replay"
      (fun () -> Rune.jit' (Rune.grad' f))
      (fun g -> synced (g a));
    (* Not compiled, but for its linear solve, a compiled call of 100
       operations. *)
    warm "grad-root-jit-solve-65536"
      (fun () -> jit_solved (floats 65536))
      (fun g -> synced (g ()));
  ]

(* WarmStart: a compiled function's first call, its trace, lowering and link,
   with tolk's caches warm, as a fresh process's would be. *)

(* [fresh name f] is a row of the words of a call of [f] that finds nothing of
   an earlier one. A full collection before it leaves no node of an earlier
   lowering for the hash-consing to find, and no collection runs within the
   call, which must fit the minor heap of 8M words. Only the minor heap's words
   are counted: the table of nodes goes to the major one, and how often it grows
   depends on the ids that earlier calls used up. *)
let fresh name f =
  Thumper.bench_with_setup name
    ~metrics:[ Thumper.Metric.minor_alloc_words ]
    ~setup:(fun () ->
      Gc.set { (Gc.get ()) with minor_heap_size = 1 lsl 23 };
      ignore (f ()))
    (fun () ->
      Gc.full_major ();
      f ())

let warm_rows () =
  let x = one () and w = floats n and g = floats n in
  (* A step's first call that donates the weights it updates, as a training or
     decoding step does. *)
  let donated () =
    let step =
      Rune.jit (pair_fn ()) (fun w g ->
          Nx.sub w (Nx.mul (Nx.scalar_like w 0.01) g))
    in
    synced (step (Nx.donate (Nx.copy w)) g)
  in
  (* A step's first call over 250 parameters of 4 elements, each returned plus
     its reverse, and 250 donated buffers it does not read: 500 donated leaves.
     Each result takes an unread buffer's memory. A choice that allocates at
     each buffer it looks at costs 15% more words at this size, and more with
     each leaf. *)
  let of_four n v =
    List.init n (fun i -> Nx.slice [ Nx.R (4 * i, (4 * i) + 4) ] v)
  in
  let params = of_four 250 w in
  let reflect (ws, _) = List.map (fun w -> Nx.add w (Nx.flip w)) ws in
  let state = Nx.Ptree.(pair (list tensor) (list tensor)) in
  let leaves () = List.map (fun p -> Nx.donate (Nx.copy p)) params in
  let many () =
    let step = Rune.jit Nx.Ptree.(state @-> returns (list tensor)) reflect in
    synced_all Nx.Ptree.(list tensor) (step (leaves (), leaves ()))
  in
  (* A step's first call over 500 donated buffers [b] of 4 elements, then 500
     [q]. Results [b_p + b_(p+1)] take their [b_p] in clean pairs; then each
     result [b_0 + flip b_0 + q_i + flip q_i] takes its [q_i], which costs what
     every [b] down the chain costs it. A choice that walks the chain for each
     such result takes time that grows with the square of the leaves and
     allocates no more, so this row's time guards it. The time counts a full
     collection before the call: without one, the collector's own timing moves
     the row by 3%. *)
  let bs = of_four 500 w and qs = of_four 500 g in
  let ties (bs, qs) =
    let rec chain = function
      | b :: (c :: _ as rest) -> Nx.add b c :: chain rest
      | [ b ] -> [ Nx.add b b ]
      | [] -> []
    in
    let around x = Nx.add x (Nx.flip x) in
    let b0 = around (List.hd bs) in
    chain bs @ List.map (fun q -> Nx.add b0 (around q)) qs
  in
  let tied () =
    let step = Rune.jit Nx.Ptree.(state @-> returns (list tensor)) ties in
    let leaves l = List.map (fun p -> Nx.donate (Nx.copy p)) l in
    synced_all Nx.Ptree.(list tensor) (step (leaves bs, leaves qs))
  in
  (* A layer's first call over a weight stored transposed, as an imported
     checkpoint's [out; in] matrix is read as [in; out]. *)
  let m = Nx.reshape [| 64; 64 |] w and xs = Nx.reshape [| 64; 64 |] g in
  let wt = Nx.matrix_transpose m in
  let transposed () =
    synced (Rune.jit (pair_fn ()) (fun x w -> Nx.matmul x w) xs wt)
  in
  [
    Thumper.bench_with_setup "chain-100"
      ~setup:(fun () -> ignore (Rune.jit' chain x))
      (fun () -> synced (Rune.jit' chain x));
    fresh "chain-100-fresh" (fun () -> synced (Rune.jit' chain x));
    Thumper.bench_with_setup "donated-step-4096"
      ~setup:(fun () -> ignore (donated ()))
      donated;
    fresh "donated-reflect-500-leaves" many;
    Thumper.bench_with_setup "donated-ties-1000-leaves"
      ~metrics:[ Thumper.Metric.wall_time ]
      ~setup:(fun () -> ignore (tied ()))
      (fun () ->
        Gc.full_major ();
        tied ());
    Thumper.bench_with_setup "transposed-matmul-64"
      ~setup:(fun () -> ignore (transposed ()))
      transposed;
  ]

(* Custom: a custom_jvp call outside every transformation, the shape of a log
   density with its gradient: a rule of [ops] sines and a sum, whose tangent map
   pairs the tangent with a value the rule computes. The rule and its map are
   traced, then the rule's value evaluated. And a second derivative through such
   a rule. *)
let custom_rows () =
  let x = x64 () in
  let density =
    Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
        let y = chain x in
        (Nx.sum y, fun dx -> Nx.sum (Nx.mul y dx)))
  in
  (* The same shape as a custom_vjp, under grad of grad: each order evaluates
     the residuals' code once. *)
  let rule =
    Rune.custom_vjp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
        let y = chain x in
        (Nx.sum y, fun g -> Nx.mul g y))
  in
  let grad_grad x =
    Rune.grad' (fun x -> Nx.sum (Rune.grad' rule x)) x
  in
  [
    Thumper.bench "custom-jvp-call" (fun () -> synced (density x));
    Thumper.bench "custom-vjp-grad-grad" (fun () -> synced (grad_grad x));
  ]

(* JitFootprint and JitLoops: replays of compiled programs, each compiled in
   its setup's first call: [lorenz] an Euler integration of 64 states, its
   steps written out or as one scan; [rnn] an affine recurrence
   h <- x_t W + h U over a batch of 32 with a sum-of-squares loss, its value
   and its gradient. *)

type 'a lorenz = { lx : 'a; ly : 'a; lz : 'a }

module Lorenz = struct
  type ('a, _) t = 'a lorenz

  let walk c { lx; ly; lz } =
    let open Nx.Ptree.Walk in
    let lx = field c "x" leaf lx in
    let ly = field c "y" leaf ly in
    let lz = field c "z" leaf lz in
    { lx; ly; lz }
end

let lorenz_t = Nx.Ptree.instantiate (module Lorenz)

let lorenz_step { lx = x; ly = y; lz = z } =
  let dt = 0.0625 in
  let dx = Nx.mul_s (Nx.sub y x) 10. in
  let dy = Nx.sub (Nx.mul x (Nx.sub (Nx.scalar_like z 28.) z)) y in
  let dz = Nx.sub (Nx.mul x y) (Nx.mul_s z 2.5) in
  {
    lx = Nx.add x (Nx.mul_s dx dt);
    ly = Nx.add y (Nx.mul_s dy dt);
    lz = Nx.add z (Nx.mul_s dz dt);
  }

let lorenz_sum { lx; ly; lz } = Nx.sum (Nx.add (Nx.add lx ly) lz)

let lorenz n s =
  let rec go i s = if i = 0 then s else go (i - 1) (lorenz_step s) in
  lorenz_sum (go n s)

let lorenz_scan n s =
  let rows = Nx.zeros f32 [| n; 1 |] in
  let s, () =
    Rune.scan lorenz_t Nx.Ptree.tensor Nx.Ptree.unit
      (fun s _ -> (lorenz_step s, ()))
      ~init:s rows
  in
  lorenz_sum s

type 'a rnn = { w : 'a; u : 'a; h0 : 'a; xs : 'a list }

module Rnn = struct
  type ('a, _) t = 'a rnn

  let walk c { w; u; h0; xs } =
    let open Nx.Ptree.Walk in
    let w = field c "w" leaf w in
    let u = field c "u" leaf u in
    let h0 = field c "h0" leaf h0 in
    let xs = field c "xs" (list leaf) xs in
    { w; u; h0; xs }
end

let rnn_t = Nx.Ptree.instantiate (module Rnn)

let rnn_forward p =
  let step (h, loss) x =
    let h = Nx.add (Nx.matmul x p.w) (Nx.matmul h p.u) in
    (h, Nx.add loss (Nx.sum (Nx.square h)))
  in
  snd (List.fold_left step (p.h0, Nx.scalar_like p.h0 0.) p.xs)

let rnn_params horizon =
  let k = ref 20 in
  let draw shape =
    incr k;
    Nx.mul_s (normal !k shape) 0.1
  in
  {
    w = draw [| 32; 32 |];
    u = draw [| 32; 32 |];
    h0 = draw [| 32; 32 |];
    xs = List.init horizon (fun _ -> draw [| 32; 32 |]);
  }

(* A step of gradient accumulation over stacks of 8 layers' weights read by
   [Nx.get], a scan of 4 chunks summing the gradient in its carry: each row's
   gradient is added into its region of the carry, in the carry's storage. *)
let stacked_layers = 8
let stacked_t = Nx.Ptree.(pair tensor tensor)

let stacked_step (ws, a) =
  let block (w1, w2) a =
    let h = Nx.matmul a w1 in
    Nx.add a (Nx.matmul (Nx.maximum h (Nx.zeros_like h)) w2)
  in
  let loss (w1, w2) x =
    let layer i = (Nx.get [ i ] w1, Nx.get [ i ] w2) in
    Nx.sum
      (List.fold_left
         (fun a i -> block (layer i) a)
         (Nx.sin x)
         (List.init stacked_layers Fun.id))
  in
  let step (l, (s1, s2)) x =
    let v, (g1, g2) = Rune.value_and_grad stacked_t (fun ws -> loss ws x) ws in
    ((Nx.add l v, (Nx.add s1 g1, Nx.add s2 g2)), ())
  in
  let w1, w2 = ws in
  let init = (Nx.scalar f32 0., (Nx.zeros_like w1, Nx.zeros_like w2)) in
  fst
    (Rune.scan Nx.Ptree.(pair tensor stacked_t) t Nx.Ptree.unit step ~init
       (Nx.reshape [| 4; 16; 32 |] a))

let footprint_rows () =
  let state k = normal k [| 64 |] in
  let s = { lx = state 13; ly = state 14; lz = state 15 } in
  let lorenz_row name f =
    warm name
      (fun () -> Rune.jit Nx.Ptree.(lorenz_t @-> returns tensor) f)
      (fun g -> synced (g s))
  in
  let rnn_row name horizon f =
    let p = rnn_params horizon in
    warm name (fun () -> f ()) (fun g -> g p)
  in
  let fwd () =
    let g = Rune.jit Nx.Ptree.(rnn_t @-> returns tensor) rnn_forward in
    fun p -> synced (g p)
  in
  let grad () =
    let g =
      Rune.jit Nx.Ptree.(rnn_t @-> returns rnn_t) (Rune.grad rnn_t rnn_forward)
    in
    fun p -> synced_all rnn_t (g p)
  in
  [
    lorenz_row "lorenz n10 replay" (lorenz 10);
    lorenz_row "lorenz n100 replay" (lorenz 100);
    rnn_row "rnn-fwd h2 replay" 2 fwd;
    rnn_row "rnn-fwd h20 replay" 20 fwd;
    rnn_row "rnn-grad h20 replay" 20 grad;
    (let ws =
       ( Nx.mul_s (normal 70 [| stacked_layers; 32; 64 |]) 0.05,
         Nx.mul_s (normal 71 [| stacked_layers; 64; 32 |]) 0.05 )
     and a = normal 72 [| 64; 32 |] in
     let out = Nx.Ptree.(pair tensor stacked_t) in
     warm "stacked-grad-scan k4 replay"
       (fun () ->
         Rune.jit Nx.Ptree.(pair stacked_t tensor @-> returns out) stacked_step)
       (fun g -> synced_all out (g (ws, a))));
  ]

(* Newton's iteration for the square roots of 1024 values in [[0.5, 4.5)],
   until every residual is small: the condition is tested in the loop, with
   no wait on the host per trip (rune's workload). *)
let newton a =
  Rune.iterate' ~max:64
    ~until:(fun x -> Nx.less_s (Nx.max (Nx.abs (Nx.sub (Nx.mul x x) a))) 1e-3)
    (fun x -> Nx.mul_s (Nx.add x (Nx.div a x)) 0.5)
    (Nx.add_s a 1.)

(* An iterate whose 64 steps each write a row of 64 into a carried table of
   4096 rows, at the step's count: each step stores its row alone, where a pass
   over the table would cost 64 times the loop's other work. *)
let rows_loop x =
  let slots = 4096 and width = 64 and steps = 64 in
  let step (table, (row, i)) =
    let at = Nx.reshape [| 1; 1 |] (Nx.cast Nx.int64 i) in
    let table = Nx.scatter ~axis:0 at (Nx.unsqueeze ~axes:[ 0 ] row) table in
    (table, (Nx.sin row, Nx.add_s i 1l))
  in
  let table, _ =
    Rune.iterate
      Nx.Ptree.(pair tensor (pair tensor tensor))
      ~max:slots
      ~until:(fun (_, (_, i)) -> Nx.greater_equal_s i (Int32.of_int steps))
      step
      (Nx.zeros f32 [| slots; width |], (x, Nx.scalar Nx.int32 0l))
  in
  table

(* Two carries of [1024; 1024] floats, each updated by its own sines over 8
   trips. *)
let two = Nx.Ptree.(pair tensor tensor)

let two_carries ab =
  let step (a, b) _ =
    let a = Nx.add_s (Nx.mul_s (Nx.sin a) 0.5) 0.25 in
    let b = Nx.add_s (Nx.mul_s (Nx.cos b) 0.5) 0.125 in
    ((a, b), ())
  in
  fst (Rune.scan two t Nx.Ptree.unit step ~init:ab (Nx.zeros f32 [| 8; 1 |]))

(* Scans of two carries of 1M floats over 8 trips whose next [a] is a nested
   construct's result over the carry [b], whose next value is [a]: a cycle
   through a cond's, a nested scan's or a nested iterate's result, which the
   loop stores from that result's storage with no copy of its own. *)
let cycle_through inner (a, b) =
  let ps = Nx.create Nx.bool [| 8 |] (Array.init 8 (fun i -> i mod 2 = 0)) in
  let step (a, b) p = ((inner p b a, a), ()) in
  fst (Rune.scan two t Nx.Ptree.unit step ~init:(a, b) ps)

let through_cond p b a =
  Rune.cond t p (fun () -> Nx.add b a) (fun () -> Nx.flip b)

let through_scan _ b a =
  let mask = Nx.create Nx.bool [| 2; 1 |] [| true; false |] in
  fst
    (Rune.scan t t Nx.Ptree.unit
       (fun d m -> (Nx.where m a (Nx.flip d), ()))
       ~init:b mask)

let through_iterate _ b a =
  fst
    (Rune.iterate
       Nx.Ptree.(pair tensor tensor)
       ~max:3
       ~until:(fun (_, i) -> Nx.greater_equal_s i 2l)
       (fun (d, i) -> (Nx.add d a, Nx.add_s i 1l))
       (b, Nx.scalar Nx.int32 0l))

(* A cond whose untaken branch scans 1M trips over a capture of 4096 floats: the
   call computes the taken branch's negation alone. *)
let untaken_loop =
  let w = Nx.linspace Nx.float64 0. 1. 4096 in
  fun x ->
    Rune.cond' (Nx.greater_s x 0.)
      (fun () ->
        fst
          (Rune.scan' ~init:x
             (fun c _ -> (Nx.sum (Nx.mul w c), c))
             (Nx.zeros Nx.float64 [| 1_000_000; 0 |])))
      (fun () -> Nx.neg x)

(* A switch of 4 branches, each returning a pair of 1M floats, one elementwise
   kernel each: a branch carries its results in the previous branch's storage,
   with no copy of its own. *)
let four_branches (i, (a, b)) =
  Rune.switch two i
    (List.init 4 (fun j () ->
         (Nx.add_s a (Float.of_int j), Nx.mul_s b (Float.of_int (j + 2)))))

(* 64 steps on 4096 rows of 64, step [i] swapping the row of largest element in
   column [i] with the first by two scatters, as a heap's pop swaps its root: a
   step reads a column and writes two rows, one a slice of the array, so a copy
   of the array at each step shows. *)
let swaps x =
  let row p a = Nx.take ~axis:0 (Nx.reshape [| 1 |] p) a in
  let write p r a = Nx.scatter ~axis:0 (Nx.reshape [| 1; 1 |] p) r a in
  let step (a, i) =
    let column = Nx.take ~axis:1 (Nx.reshape [| 1 |] (Nx.cast Nx.int64 i)) a in
    let p = Nx.argmax column in
    let first = Nx.slice [ R (0, 1) ] a in
    (write (Nx.zeros Nx.int64 [||]) (row p a) (write p first a), Nx.add_s i 1l)
  in
  fst
    (Rune.iterate
       Nx.Ptree.(pair tensor tensor)
       ~max:64
       ~until:(fun (_, i) -> Nx.greater_equal_s i 64l)
       step
       (x, Nx.scalar Nx.int32 0l))

let jit_loop_rows () =
  let carried = (normal 19 [| 1024; 1024 |], normal 20 [| 1024; 1024 |]) in
  let state k = normal k [| 64 |] in
  let s = { lx = state 13; ly = state 14; lz = state 15 } in
  let a = between f32 42 0.5 4.5 [| 1024 |] in
  let lanes_a = lane_values () in
  let row = normal 16 [| 64 |] and table = normal 17 [| 4096; 64 |] in
  [
    warm "iterate-64-rows-into-4096x64-replay"
      (fun () -> Rune.jit' rows_loop)
      (fun g -> synced (g row));
    warm "iterate-64-swaps-in-4096x64-replay"
      (fun () -> Rune.jit' swaps)
      (fun g -> synced (g table));
    warm "lorenz-scan-n100-replay"
      (fun () ->
        Rune.jit Nx.Ptree.(lorenz_t @-> returns tensor) (lorenz_scan 100))
      (fun g -> synced (g s));
    (* The scan's gradient: a known loop stacking residuals, then a reversed
       one. *)
    warm "lorenz-scan-grad-n100-replay"
      (fun () ->
        Rune.jit
          Nx.Ptree.(lorenz_t @-> returns lorenz_t)
          (Rune.grad lorenz_t (lorenz_scan 100)))
      (fun g -> synced_all lorenz_t (g s));
    warm "newton-1024-replay"
      (fun () -> Rune.jit' newton)
      (fun g -> synced (g a));
    (* Its gradient: the loop stacks its steps in room for 64, and the
       backward loop runs over the steps taken. *)
    warm "newton-grad-1024-replay"
      (fun () -> Rune.jit' (Rune.grad' (fun a -> Nx.sum (newton a))))
      (fun g -> synced (g a));
    (* The lanes stop apart: the loop runs while any lane runs on. *)
    warm
      (Printf.sprintf "vmap-newton-%d-lanes-replay" lanes)
      (fun () -> Rune.jit' (Rune.vmap' lane_newton))
      (fun g -> synced (g lanes_a));
    (* Two independent carries of one domain, each trip's update one kernel:
       the loop's body runs them as one, under one set of lanes for both. *)
    warm "scan-two-carries-1024x1024-8-trips"
      (fun () -> Rune.jit Nx.Ptree.(two @-> returns two) two_carries)
      (fun g -> synced_all two (g carried));
    warm "scan-bfloat16-cast-step-16x256x256-2-trips"
      (fun () ->
        stepped (cast_step (host (Nx.zeros f32 [| 2; 1 |]))) (step_args ()))
      (fun f -> synced (f ()));
    warm "scan-cycle-through-cond-1024x1024-8-trips"
      (fun () ->
        Rune.jit Nx.Ptree.(two @-> returns two) (cycle_through through_cond))
      (fun g -> synced_all two (g carried));
    warm "scan-cycle-through-scan-1024x1024-8-trips"
      (fun () ->
        Rune.jit Nx.Ptree.(two @-> returns two) (cycle_through through_scan))
      (fun g -> synced_all two (g carried));
    warm "scan-cycle-through-iterate-1024x1024-8-trips"
      (fun () ->
        Rune.jit Nx.Ptree.(two @-> returns two) (cycle_through through_iterate))
      (fun g -> synced_all two (g carried));
    warm "cond-untaken-scan-1m-trips"
      (fun () -> Rune.jit' untaken_loop)
      (fun g -> synced (g (host (Nx.scalar Nx.float64 (-2.)))));
    warm "switch-4-branches-pairs-1024x1024"
      (fun () ->
        Rune.jit Nx.Ptree.(pair tensor two @-> returns two) four_branches)
      (fun g -> synced_all two (g (host (Nx.scalar Nx.int32 3l), carried)));
  ]

(* TrainStep: one compiled training step of a perceptron 784 -> 256 -> 128 ->
   10 over a batch of 128, its loss's gradient and an Adam update of donated
   parameters and moments, the shape of kaun's training step: its words are the
   hit path's over 18 leaves. *)
type 'a adam = { params : 'a mlp; m : 'a mlp; v : 'a mlp }

module Adam = struct
  type ('a, _) t = 'a adam

  let walk c { params; m; v } =
    let open Nx.Ptree.Walk in
    let params = field c "params" Mlp.walk params in
    let m = field c "m" Mlp.walk m in
    let v = field c "v" Mlp.walk v in
    { params; m; v }
end

let adam = Nx.Ptree.instantiate (module Adam)

let map3 f a b c =
  {
    w1 = f a.w1 b.w1 c.w1;
    b1 = f a.b1 b.b1 c.b1;
    w2 = f a.w2 b.w2 c.w2;
    b2 = f a.b2 b.b2 c.b2;
    w3 = f a.w3 b.w3 c.w3;
    b3 = f a.b3 b.b3 c.b3;
  }

let train_rows () =
  let x = normal 17 [| 128; 784 |] and y = normal 18 [| 128; 10 |] in
  let zeros_like p =
    map3 (fun w _ _ -> Nx.place Nx.Host.on (Nx.zeros_like w)) p p p
  in
  let step =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> adam @-> returns (pair tensor adam))
      (fun x y { params; m; v } ->
        let loss p = Nx.mean (Nx.square (Nx.sub (forward p x) y)) in
        let l, g = Rune.value_and_grad mlp loss params in
        let lr = 1e-3 and b1 = 0.9 and b2 = 0.999 in
        let moment b m g = Nx.add (Nx.mul_s m b) (Nx.mul_s g (1. -. b)) in
        let m = map3 (fun m g _ -> moment b1 m g) m g g in
        let v = map3 (fun v g _ -> moment b2 v (Nx.square g)) v g g in
        let update p m v =
          Nx.sub p (Nx.div (Nx.mul_s m lr) (Nx.add_s (Nx.sqrt v) 1e-8))
        in
        let params = map3 update params m v in
        (l, { params; m; v }))
  in
  [
    Thumper.bench_with_setup "train-step"
      ~setup:(fun () ->
        let p = mlp_params () in
        let state = ref { params = p; m = zeros_like p; v = zeros_like p } in
        let _, s = step x y (Nx.Ptree.donate adam !state) in
        state := s;
        state)
      (fun state ->
        let l, s = step x y (Nx.Ptree.donate adam !state) in
        state := synced_all adam s;
        synced l);
  ]

(* GPUs: compiled calls on the first CUDA GPU and on the first AMD GPU, where
   one opens. *)

type gpu = Cuda | Amd

let gpu_name = function Cuda -> "CUDA" | Amd -> "AMD"

(* A call made at a placement of any set, which waits for what it computes. *)
type call = { at : 'd. 'd Nx.Placement.t -> unit -> unit }

(* [on_gpu g name c] is a row of [c]'s call at [g]'s placement, opened and
   compiled in the worker. *)
let on_gpu g name c =
  warm name
    (fun () ->
      match Rig_gpus.open_ (gpu_name g) with
      | Error e -> failwith e
      | Ok gpu ->
          let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
          c.at D.on)
    (fun call -> call ())

(* [c]'s call in the instructions that tolk writes for NVIDIA's GPUs. *)
let in_instructions c =
  {
    at =
      (fun at ->
        let call = c.at at in
        fun () ->
          Tolk.Setting.context
            [ B (Tolk.Setting.gpu_renderers, [ "NVIDIA" ]) ]
            call);
  }

(* 2^20 incomplete betas: one straight kernel of 401 divisions and roots, each
   with a branch for rare operands. *)
let betainc_call =
  {
    at =
      (fun at ->
        let draw k least most =
          let u = Nx.Rng.uniform ~key:(Nx.Rng.key k) f32 [| 1 lsl 20 |] in
          Nx.place at (Nx.add_s (Nx.mul_s u (most -. least)) least)
        in
        let a = draw 90 0.5 20. and b = draw 91 0.5 20. in
        let x = draw 92 0.01 0.99 in
        let f = Rune.jit' (fun x -> Nx.betainc a b x) in
        fun () -> ignore (synced (f x)));
  }

(* Attention compiled: o of [hq] query heads over [hk] key heads of [tk]
   keys, [tq] query rows of [d] (default 64), at [dt], accumulating in
   float32, under no
   mask, a causal one, a causal window of 128 keys, or a causal window read
   from an array, wider than every key, as a model's full layers pass when
   its others are windowed. *)
type mask = Full | Causal | Window | Reach

let attention_call (type s) ?(d = 64) (dt : (float, s) Nx.dtype) ~hq ~hk ~tq ~tk
    mask =
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast dt (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| 1; hq; tq; d |] in
        let k = draw 81 [| 1; hk; tk; d |] and v = draw 82 [| 1; hk; tk; d |] in
        let mask : (d Nx.pair -> d Nx.bool_t) option =
          match mask with
          | Full -> None
          | Causal -> Some Nx.causal
          | Window ->
              Some
                (fun p ->
                  Nx.logical_and (Nx.causal p) (Nx.less p.q (Nx.add_s p.k 128L)))
          | Reach ->
              let w = Nx.place at (Nx.create Nx.int64 [||] [| Int64.max_int |]) in
              Some
                (fun p -> Nx.logical_and (Nx.causal p) (Nx.greater p.k (Nx.sub p.q w)))
        in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
            (fun q k v ->
              fst (Nx.attention ?mask ~acc:f32 ~kv:(Nx.Dense { k; v }) q))
        in
        fun () -> ignore (synced (f q k v)));
  }

(* Attention compiled over paged keys, as a key cache holds them: [hq] query
   heads over [hk] key heads of 64 dimensions, in pools of [slots] pages of
   one key, whose table names page [j] at key [j] before the length [len]
   and [-1] from it on; [tq] query rows, the last at position [len - 1],
   under a causal mask or a causal window of 128 keys. *)
let paged_attention_call (type s) (dt : (float, s) Nx.dtype) ~hq ~hk ~tq ~len ~slots
    mask =
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast dt (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| 1; hq; tq; 64 |] in
        let k = draw 81 [| slots; hk; 1; 64 |] and v = draw 82 [| slots; hk; 1; 64 |] in
        let table =
          Nx.place at
            (Nx.init Nx.int64 [| 1; slots |] (fun i ->
                 if i.(1) < len then Int64.of_int i.(1) else -1L))
        in
        let lengths = Nx.place at (Nx.create Nx.int64 [| 1 |] [| Int64.of_int len |]) in
        let mask (p : d Nx.pair) =
          match mask with
          | Window ->
              let pos = Nx.add p.q (Nx.sub_s p.len (Int64.of_int p.tq)) in
              Nx.logical_and (Nx.causal p) (Nx.less pos (Nx.add_s p.k 128L))
          | Causal -> Nx.causal p
          | Full | Reach -> invalid_arg "paged_attention_call: a mask"
        in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
            (fun q k v ->
              fst
                (Nx.attention ~lengths ~mask ~acc:f32
                   ~kv:(Nx.Paged { k; v; table; rows = None })
                   q))
        in
        fun () -> ignore (synced (f q k v)));
  }

(* A decode step compiled over a window of 128 keys that a start bounds:
   gpt-oss's 64 query heads over 8 key heads of 64 dimensions, its query at
   position [pos], over pages of 256 keys of a pool of 8 that the table names in
   a ring, every entry in range. The kernel reads the window's pages alone,
   whatever [pos]. *)
let window_at_call ~pos =
  let page = 256 and pool = 8 in
  let len = pos + 1 in
  let max_pages = (len + page - 1) / page in
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| 1; 64; 1; 64 |] in
        let k = draw 81 [| pool; 8; page; 64 |]
        and v = draw 82 [| pool; 8; page; 64 |] in
        let table =
          Nx.place at
            (Nx.init Nx.int64 [| 1; max_pages |] (fun i ->
                 Int64.of_int (i.(1) mod pool)))
        in
        let one x =
          Nx.place at (Nx.create Nx.int64 [| 1 |] [| Int64.of_int x |])
        in
        let lengths = one len and starts = one (len - 128) in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
            (fun q k v ->
              fst
                (Nx.attention ~lengths ~starts ~mask:Nx.causal ~acc:f32
                   ~kv:(Nx.Paged { k; v; table; rows = None })
                   q))
        in
        fun () -> ignore (synced (f q k v)));
  }

(* A decode step compiled over 64 lanes that read one table of 131072 pages a
   row by their rows, at position 128: 8 query heads over 8 key heads of 64
   dimensions, pages of 16 keys, each lane's 9 pages its own of a pool of 576,
   the rest of its row [-1]. The call reads each lane's entries in place, where
   a gather of the table would move its 64 MiB. *)
let rows_call =
  let lanes = 64 and width = 131072 and page = 16 and len = 129 in
  let held = (len + page - 1) / page in
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| lanes; 8; 1; 64 |] in
        let k = draw 81 [| lanes * held; 8; page; 64 |]
        and v = draw 82 [| lanes * held; 8; page; 64 |] in
        let table =
          Nx.place at
            (Nx.create Nx.int64 [| lanes; width |]
               (Array.init (lanes * width) (fun i ->
                    let b = i / width and j = i mod width in
                    if j < held then Int64.of_int ((b * held) + j) else -1L)))
        in
        let ints f =
          Nx.place at (Nx.create Nx.int64 [| lanes |] (Array.init lanes f))
        in
        let rows = ints Int64.of_int in
        let lengths = ints (fun _ -> Int64.of_int len) in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
            (fun q k v ->
              fst
                (Nx.attention ~lengths ~mask:Nx.causal ~acc:f32
                   ~kv:(Nx.Paged { k; v; table; rows = Some rows })
                   q))
        in
        fun () -> ignore (synced (f q k v)));
  }

(* Attention's gradient compiled: the query's, keys' and values' of
   [Σ w∘o] over {!attention_call}'s call, [w] drawn as the operands are. Its
   cotangent [ō] is [w] itself, which the program copies before attention's
   kernels read it: a launch of the loss's, where a network's would compute
   [ō]. *)
let attention_grad_call (type s) ?(d = 64) (dt : (float, s) Nx.dtype) ~hq ~hk ~tq ~tk mask =
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast dt (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| 1; hq; tq; d |] and w = draw 83 [| 1; hq; tq; d |] in
        let k = draw 81 [| 1; hk; tk; d |] and v = draw 82 [| 1; hk; tk; d |] in
        let mask : (d Nx.pair -> d Nx.bool_t) option =
          match mask with Causal -> Some Nx.causal | _ -> None
        in
        let loss = function
          | [ q; k; v ] ->
              let o, _ = Nx.attention ?mask ~acc:f32 ~kv:(Nx.Dense { k; v }) q in
              Nx.sum (Nx.mul (Nx.cast f32 w) (Nx.cast f32 o))
          | _ -> invalid_arg "attention_grad_call"
        in
        let s = Nx.Ptree.(list tensor) in
        let f = Rune.jit Nx.Ptree.(s @-> returns s) (Rune.grad s loss) in
        fun () -> ignore (synced_all s (f [ q; k; v ])));
  }

(* Forward mode compiled: [Σ w∘o] along tangents of the query, keys and
   values, over {!attention_call}'s call. *)
let attention_jvp_call (type s) (dt : (float, s) Nx.dtype) ~hq ~hk ~tq ~tk =
  {
    at =
      (fun (type d) (at : d Nx.Placement.t) ->
        let draw i s =
          Nx.place at
            (Nx.cast dt (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let q = draw 80 [| 1; hq; tq; 64 |] and w = draw 83 [| 1; hq; tq; 64 |] in
        let k = draw 81 [| 1; hk; tk; 64 |] and v = draw 82 [| 1; hk; tk; 64 |] in
        let loss = function
          | [ q; k; v ] ->
              let o, _ = Nx.attention ~acc:f32 ~kv:(Nx.Dense { k; v }) q in
              Nx.sum (Nx.mul (Nx.cast f32 w) (Nx.cast f32 o))
          | _ -> invalid_arg "attention_jvp_call"
        in
        let s = Nx.Ptree.(list tensor) and ts = [ q; k; v ] in
        let f =
          Rune.jit
            Nx.Ptree.(s @-> s @-> returns (pair tensor tensor))
            (fun xs ts -> Rune.jvp s Nx.Ptree.tensor loss xs ts)
        in
        fun () -> ignore (synced2 (f [ q; k; v ] ts)));
  }

(* Attention compiled on the host: a causal prefill of 8 heads of 512 rows
   and a decode step of one row a head over 4096 keys, float32. *)
let host_attention_rows () =
  let row name c = Thumper.bench name (c.at Nx.Host.on) in
  [
    row "jit-f32-8x512x64-causal"
      (attention_call f32 ~hq:8 ~hk:8 ~tq:512 ~tk:512 Causal);
    row "jit-f32-decode-8x4096x64"
      (attention_call f32 ~hq:8 ~hk:8 ~tq:1 ~tk:4096 Full);
  ]

(* A decode step's cache update, nx's dispatch/kv-append-4096 compiled: one
   row written at a position held in data into gpt-oss's keys of one layer, a
   [1; 8; 4096; 64] bfloat16 cache, each call updating the last call's result.
   Donated, the row is written in place; copied, the cache is copied first. *)
let kv_append ~donated =
  {
    at =
      (fun at ->
        let place x = Nx.place at x in
        let cache = ref (place (Nx.zeros Nx.bfloat16 [| 1; 8; 4096; 64 |])) in
        let row = place (Nx.ones Nx.bfloat16 [| 1; 8; 1; 64 |]) in
        let pos = place (Nx.scalar Nx.int64 2048L) in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
            (fun cache row pos -> Nx.set Nx.[ A; A; D (pos, 1); A ] row cache)
        in
        fun () ->
          let c = if donated then Nx.donate !cache else !cache in
          cache := synced (f c row pos));
  }

(* A map of 5 lanes around an iterate whose lanes may stop apart, its step a
   scan of 50 rows over each lane's 65536 floats broadcast 64 times: a held lane
   reads its donor's, which the scan reads 64 times a row. *)
let held_broadcast =
  {
    at =
      (fun at ->
        let lanes = 5 and k = 64 and n = 65536 in
        let draw i s = Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s) in
        let x = draw 70 [| lanes; n |] and a = draw 71 [| lanes; k |] in
        let starts = Nx.place at (Nx.zeros Nx.int32 [| lanes |]) in
        let rows = Nx.place at (Nx.zeros f32 [| 50 |]) in
        let t = Nx.Ptree.tensor in
        let step x a =
          let xb = Nx.broadcast_to [| k; n |] x in
          fst
            (Rune.scan t t Nx.Ptree.unit
               (fun a _ ->
                 let w = Nx.unsqueeze ~axes:[ 1 ] (Nx.sin a) in
                 ( Nx.add (Nx.mul_s a 0.5) (Nx.mean ~axes:[ 1 ] (Nx.mul xb w)),
                   () ))
               ~init:a rows)
        in
        let s = Nx.Ptree.(tensor @-> pair tensor tensor @-> returns tensor) in
        let f =
          Rune.jit s
            (Rune.vmap s (fun x (a, start) ->
                 fst
                   (Rune.iterate
                      Nx.Ptree.(pair tensor tensor)
                      ~max:1
                      ~until:(fun (_, s) ->
                        Nx.greater_equal s (Nx.add_s start 1l))
                      (fun (a, s) -> (step x a, Nx.add_s s 1l))
                      (a, start))))
        in
        fun () -> ignore (synced (f x (a, starts))));
  }

(* The gradient of 2 chains of 4 residual blocks [a + relu (a w1) w2] at
   [at], each block under a remat, a batch of 1024, width 64, hidden 256:
   each block's backward pass is a call of its own, which joins no launch
   of the program around it. *)
let remat_chains =
  {
    at =
      (fun at ->
        let w seed r c =
          Nx.place at
            (Nx.mul_s (Nx.Rng.normal ~key:(Nx.Rng.key seed) f32 [| 8; r; c |])
               0.05)
        in
        let ws = (w 1 64 256, w 2 256 64) in
        let a = Nx.place at (Nx.ones f32 [| 1024; 64 |]) in
        let block (w1, w2) x =
          let h = Nx.matmul x w1 in
          Nx.add x (Nx.matmul (Nx.maximum h (Nx.zeros_like h)) w2)
        in
        let loss (w1s, w2s) a =
          List.fold_left
            (fun s c ->
              let x =
                List.fold_left
                  (fun x i ->
                    let j = (4 * c) + i in
                    Rune.remat
                      Nx.Ptree.(tensor @-> returns tensor)
                      (block (Nx.get [ j ] w1s, Nx.get [ j ] w2s))
                      x)
                  (Nx.sin (Nx.add_s a (float c)))
                  (List.init 4 Fun.id)
              in
              Nx.add s (Nx.sum x))
            (Nx.place at (Nx.scalar f32 0.))
            [ 0; 1 ]
        in
        let g =
          Rune.jit
            Nx.Ptree.(pair tensor tensor @-> tensor @-> returns tensor)
            (fun ws a -> Rune.grad' (loss ws) a)
        in
        fun () -> ignore (synced (g ws a)));
  }

(* 148 float16 gradients of 256 to 2048 values at [at], as many as GPT-2 124M's
   parameters, and whether every one is finite. *)
let gradients at =
  List.init 148 (fun i ->
      Nx.place at
        (Nx.cast Nx.float16
           (Nx.Rng.uniform
              ~key:(Nx.Rng.key (60 + i))
              f32
              [| 256 * (1 + (i mod 8)) |])))

let finite gs =
  List.fold_left
    (fun acc g -> Nx.logical_and acc (Nx.all (Nx.isfinite g)))
    (Nx.all (Nx.isfinite (List.hd gs)))
    (List.tl gs)

(* The bytes that a decode row's copies of its matrix span: 4 of the RTX 5000
   Ada's 64 MiB L2, so that each call, reading the next copy, reads its matrix
   from memory, as a decode step reads each layer's matrices once. *)
let l2_span = 4 * 64 * 1024 * 1024

(* A decode row's matrix: Q8_0 blocks, or bfloat16 values. *)
type decode_matrix = Q8_0 | Bf16

(* One float32 row of [k] values by a matrix of [n] rows through
   [Nx_quant.apply], compiled, each call reading the next of the copies that
   span [l2_span]. *)
let decode_call matrix n k =
  {
    at =
      (fun at ->
        let x =
          Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key 100) f32 [| 1; k |])
        in
        let copies w bytes =
          Array.init ((l2_span + bytes - 1) / bytes) (fun _ -> Nx.place at w)
        in
        let next = ref 0 in
        let rotate ws f () =
          let w = ws.(!next mod Array.length ws) in
          incr next;
          ignore (synced (f w x))
        in
        match matrix with
        | Q8_0 ->
            let row = k / 32 * 34 in
            let ws = copies (Nx.full Nx.uint8 [| n; row |] 0x11) (n * row) in
            rotate ws
              (Rune.jit (pair_fn ()) (fun w x ->
                   Nx_quant.apply (Nx_quant.blocks Q8_0 w) x))
        | Bf16 ->
            let w =
              Nx.cast Nx.bfloat16
                (Nx.Rng.normal ~key:(Nx.Rng.key 101) f32 [| n; k |])
            in
            rotate
              (copies w (n * k * 2))
              (Rune.jit (pair_fn ()) (fun w x ->
                   Nx_quant.apply (Nx_quant.float w) x)));
  }

(* qwen4's shared expert's down projection fused with its routed combine: 8
   experts' weighted float32 outputs of 2048 values, summed, plus half one
   float32 row of 512 by a Q8_0 matrix of 2048 rows, compiled, each call reading
   the next of the copies that span [l2_span]. *)
let shared_down_call () =
  {
    at =
      (fun at ->
        let rows = 2048 and depth = 512 and experts = 8 in
        let row = depth / 32 * 34 in
        let normal k shape =
          Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key k) f32 shape)
        in
        let x = normal 100 [| 1; depth |]
        and y = normal 102 [| experts; rows |]
        and r = normal 103 [| experts; 1 |] in
        let w = Nx.full Nx.uint8 [| rows; row |] 0x11 in
        let ws =
          Array.init
            ((l2_span + (rows * row) - 1) / (rows * row))
            (fun _ -> Nx.place at w)
        in
        let f =
          Rune.jit
            Nx.Ptree.(
              tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
            (fun w x y r ->
              Nx.add
                (Nx.sum ~axes:[ 0 ] (Nx.mul r y))
                (Nx.mul_s (Nx_quant.apply (Nx_quant.blocks Q8_0 w) x) 0.5))
        in
        let next = ref 0 in
        fun () ->
          let w = ws.(!next mod Array.length ws) in
          incr next;
          ignore (synced (f w x y r)));
  }

(* A GPU row times its calls only: a GPU buffer's release allocates when the
   collector finalises it, so a call's count depends on the collection's
   phase. *)
(* A running sum along the last axis of uniform values of [shape]. *)
let cumsum_at dt shape =
  {
    at =
      (fun at ->
        let x = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 54) dt shape) in
        let f = Rune.jit' (fun x -> Nx.cumsum ~axis:1 x) in
        fun () -> ignore (synced (f x)));
  }

(* [rows] rows of 2048 float32 inputs times weights of 512 and of 64 rows,
   stored [outputs; inputs] as a checkpoint stores a linear layer's. *)
let products_of_one_input rows =
  {
    at =
      (fun at ->
        let draw i s = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s) in
        let x = draw 69 [| rows; 2048 |]
        and big = draw 70 [| 512; 2048 |]
        and small = draw 71 [| 64; 2048 |] in
        let f =
          Rune.jit
            Nx.Ptree.(
              tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
            (fun x big small ->
              ( Nx.matmul x (Nx.matrix_transpose big),
                Nx.matmul x (Nx.matrix_transpose small) ))
        in
        fun () -> ignore (synced2 (f x big small)));
  }

(* A projection of [rows] rows of 2048 float32 inputs to 260 outputs, read as
   two parts through maps: its first 256 through silu, then a product to 2048
   outputs, its last 4 through a scaled sigmoid. Where [guarded], the silu
   keeps its limits past [1e4] in magnitude by two selections, as kaun's. *)
let packed_projection_two_maps ?(guarded = false) rows =
  {
    at =
      (fun at ->
        let draw i s = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s) in
        let x = draw 72 [| rows; 2048 |]
        and down = draw 73 [| 260; 2048 |]
        and up = draw 74 [| 2048; 256 |] in
        let silu v =
          if guarded then
            let far = Nx.greater_s (Nx.abs v) 1e4 in
            let c = Nx.where far (Nx.scalar_like v (-1e4)) v in
            Nx.where (Nx.greater_s v 1e4) v (Nx.mul c (Nx.sigmoid c))
          else Nx.mul v (Nx.sigmoid v)
        in
        let f =
          Rune.jit
            Nx.Ptree.(
              tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
            (fun x down up ->
              let d = Nx.matmul x (Nx.matrix_transpose down) in
              let low = Nx.slice [ A; R (0, 256) ] d
              and logits = Nx.slice [ A; R (256, 260) ] d in
              ( Nx.matmul (silu (Nx.div_s low 4.)) (Nx.matrix_transpose up),
                Nx.mul_s (Nx.sigmoid (Nx.div_s logits 4.)) 2. ))
        in
        fun () -> ignore (synced2 (f x down up)));
  }

(* A sum along [axis] of uniform float32 values of [shape]. *)
let sum_at shape axis =
  {
    at =
      (fun at ->
        let x = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 55) f32 shape) in
        let f = Rune.jit' (fun x -> Nx.sum ~axes:[ axis ] x) in
        fun () -> ignore (synced (f x)));
  }

(* A log-sum-exp along the last axis of uniform float32 values of [shape]:
   its first kernel is the rows' maximum. *)
let logsumexp_at shape =
  {
    at =
      (fun at ->
        let x = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 56) f32 shape) in
        let f = Rune.jit' (fun x -> Nx.logsumexp ~axes:[ 1 ] x) in
        fun () -> ignore (synced (f x)));
  }

(* gpt-oss-20b's RMS norm with its scale over a prefill's 512 rows of 2880
   bfloat16: its last kernel, the scaled map, has a workgroup over rows and
   columns. *)
let rms_norm_call =
  {
    at =
      (fun at ->
        let draw i s =
          Nx.place at
            (Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
        in
        let x = draw 97 [| 512; 2880 |] and scale = draw 98 [| 2880 |] in
        let f =
          Rune.jit
            Nx.Ptree.(tensor @-> tensor @-> returns tensor)
            (fun x scale -> Nx.rms_norm ~eps:1e-5 ~scale x)
        in
        fun () -> ignore (synced (f x scale)));
  }

(* A row's reductions and what reads them, over [rows] rows of [n] normal
   float32 values, the norms with a scale of [n]: each compiles to one kernel
   that computes a row's reductions where it reads the row, on one thread for a
   row of 8 and else a workgroup's. *)
type row_program = Rms | Layer | Softmax

let row_call program rows n =
  {
    at =
      (fun at ->
        let draw i s = Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s) in
        let x = draw 91 [| rows; n |] and scale = draw 92 [| n |] in
        let scaled f =
          let f = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) f in
          fun () -> f x scale
        in
        let call =
          match program with
          | Rms -> scaled (fun x scale -> Nx.rms_norm ~eps:1e-6 ~scale x)
          | Layer ->
              scaled (fun x scale ->
                  let m = Nx.mean ~axes:[ 1 ] ~keepdims:true x in
                  let v = Nx.var ~axes:[ 1 ] ~keepdims:true x in
                  Nx.mul (Nx.div (Nx.sub x m) (Nx.sqrt (Nx.add_s v 1e-5))) scale)
          | Softmax ->
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> returns tensor)
                  (Nx.softmax ~axes:[ 1 ])
              in
              fun () -> f x
        in
        fun () -> ignore (synced (call ())));
  }

(* A prefill's keys: [rows] rows of 512 bfloat16 set into a donated pool of
   twice as many, each call taking the last one's result. *)
let set_rows_at rows =
  {
    at =
      (fun at ->
        let slots = 2 * rows and width = 512 in
        let draw i s =
          Nx.place at
            (Nx.cast Nx.bfloat16 (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s))
        in
        let u = draw 60 [| rows; width |] in
        let i =
          Nx.place at
            (Nx.create Nx.int64 [| rows; 1 |]
               (Array.init rows (fun r -> Int64.of_int (2 * r))))
        in
        let write pool u i = Nx.scatter ~axis:0 i u pool in
        let f = Rune.jit (tri_fn ()) write in
        let pool = ref (f (Nx.donate (draw 61 [| slots; width |])) u i) in
        fun () ->
          pool := f (Nx.donate !pool) u i;
          ignore (synced !pool));
  }

(* The first [k] along the last axis of uniform float32 values of [shape], and
   their positions. *)
let top_k_at ~k shape =
  {
    at =
      (fun at ->
        let x = Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 63) f32 shape) in
        let f = Rune.jit (split_fn ()) (fun x -> Nx.top_k ~k x) in
        fun () -> ignore (synced2 (f x)));
  }

(* A product of two uniform float32 [1024; 1024] matrices compiled with a beam
   search of width 2 on 8 domains, searched in each trial, the beam's cache
   ignored: the kernel the search keeps decides the call's time. *)
let searched_matmul =
  {
    at =
      (fun at ->
        let x =
          Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 56) f32 [| 1024; 1024 |])
        in
        let f = Rune.jit' ~beam:2 ~parallel:8 (fun x -> Nx.matmul x x) in
        Tolk.Setting.context
          [ B (Tolk.Setting.ignore_beam_cache, true) ]
          (fun () -> ignore (synced (f x)));
        fun () -> ignore (synced (f x)));
  }

(* [x + s] and [y * s] for [s] made of [p] by 184 steps [s * s - 0.5], two
   operations each. *)
let shared_scalar p x y =
  let s = ref p in
  for _ = 1 to 184 do
    s := Nx.sub_s (Nx.mul !s !s) 0.5
  done;
  (Nx.add x !s, Nx.mul y !s)

(* Assemblies: values made of pieces, as Nx.stack, Nx.concatenate, Nx.set
   and Nx.pad make them, at the host and at a GPU, whose time their form
   decides: a selection fused into the reader, or storage of their own. *)

(* A function of float32 values at any placement. *)
type 'd v32 = (float, Nx.float32_elt, 'd) Nx.t
type over = { f : 'd. 'd v32 list -> 'd v32 }

(* [over_values shapes o] is a call of [o.f] compiled over uniform values of
   [shapes]. *)
let over_values shapes o =
  {
    at =
      (fun at ->
        let xs =
          List.mapi
            (fun i s ->
              Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key (500 + i)) f32 s))
            shapes
        in
        let f = Rune.jit Nx.Ptree.(list tensor @-> returns tensor) o.f in
        fun () -> ignore (synced (f xs)));
  }

(* Rotary embedding's two halves of the rows of [x], each rotated by [c] and
   [s], joined. *)
let rotated x c s =
  let w = (Nx.shape x).(1) / 2 in
  let x1 = Nx.slice [ Nx.A; Nx.R (0, w) ] x in
  let x2 = Nx.slice [ Nx.A; Nx.R (w, 2 * w) ] x in
  Nx.concatenate ~axis:1
    [ Nx.sub (Nx.mul x1 c) (Nx.mul x2 s); Nx.add (Nx.mul x2 c) (Nx.mul x1 s) ]

let assembly_calls =
  let rows k s = List.init k (fun _ -> s) in
  let last xs = List.nth xs (List.length xs - 1) in
  let init xs = List.filteri (fun i _ -> i < List.length xs - 1) xs in
  [
    (* 64 rows of 64 sines stacked, and 8 rows of 1024. *)
    ( "stack-64-sines-of-64",
      over_values (rows 64 [| 64 |])
        { f = (fun xs -> Nx.stack (List.map Nx.sin xs)) } );
    ( "stack-8-sines-of-1024",
      over_values (rows 8 [| 1024 |])
        { f = (fun xs -> Nx.stack (List.map Nx.sin xs)) } );
    (* 256 argument rows of 64 stacked: a copy a row, one program. *)
    ("stack-256-rows-of-64", over_values (rows 256 [| 64 |]) { f = Nx.stack });
    (* 16 products of [64; 1024] weights by one [1024; 1] vector. *)
    ( "stack-16-matvecs",
      over_values
        (rows 16 [| 64; 1024 |] @ [ [| 1024; 1 |] ])
        {
          f =
            (fun xs ->
              let v = last xs in
              Nx.stack
                (List.map
                   (fun w -> Nx.reshape [| 64 |] (Nx.matmul w v))
                   (init xs)));
        } );
    (* 64 sines of 32 and of 96 alternately, concatenated. *)
    ( "cat-unequal-64-sines",
      over_values
        (List.init 64 (fun i -> if i mod 2 = 0 then [| 32 |] else [| 96 |]))
        { f = (fun xs -> Nx.concatenate ~axis:0 (List.map Nx.sin xs)) } );
    (* Four [4096; 64] pieces stacked along a new last axis and scaled. *)
    ( "stack-4-minor-axis",
      over_values
        (rows 4 [| 4096; 64 |] @ [ [| 4096; 64; 4 |] ])
        {
          f =
            (function
            | [ a; b; c; d; e ] ->
                Nx.mul
                  (Nx.stack ~axis:2 [ Nx.sin a; Nx.cos b; Nx.sin c; Nx.cos d ])
                  e
            | _ -> invalid_arg "stack-4-minor-axis");
        } );
    (* A [4096; 64] piece plus one, padded by a column on each side and
       doubled: a computed piece within its fill. *)
    ( "pad-columns-of-computed-4096x64",
      over_values
        [ [| 4096; 64 |] ]
        {
          f =
            (fun xs ->
              Nx.mul_s
                (Nx.pad [| (0, 0); (1, 1) |] 0. (Nx.add_s (List.hd xs) 1.))
                2.);
        } );
    (* A row set into a [1024; 1024] matrix at a position the program holds,
       read by a sum: one view over another. *)
    ( "set-row-of-1024x1024-summed",
      over_values
        [ [| 1024; 1024 |]; [| 1024 |] ]
        {
          f =
            (function
            | [ x; v ] -> Nx.sum ~axes:[ 1 ] (Nx.set [ Nx.I 3 ] v x)
            | _ -> invalid_arg "set-row");
        } );
    (* Rotary embedding of queries and keys of [512; 128], read by
       attention. *)
    ( "rope-in-attention-512x128",
      over_values
        [
          [| 512; 128 |]; [| 512; 64 |]; [| 512; 64 |]; [| 512; 128 |];
          [| 512; 128 |];
        ]
        {
          f =
            (function
            | [ x; c; s; y; v ] ->
                let r4 t = Nx.reshape [| 1; 1; 512; 128 |] t in
                let q = r4 (rotated x c s) and k = r4 (rotated y c s) in
                let o, _ =
                  Nx.attention ~acc:f32 ~kv:(Nx.Dense { k; v = r4 v }) q
                in
                Nx.reshape [| 512; 128 |] o
            | _ -> invalid_arg "rope-in-attention");
        } );
  ]

(* The host's assembly rows. 64 rows of 64 sines is [Jit]'s own row. *)
let assembly_rows () =
  List.filter_map
    (fun (name, c) ->
      if name = "stack-64-sines-of-64" then None
      else Some (warm name (fun () -> c.at Nx.Host.on) (fun call -> call ())))
    assembly_calls

(* gpt-oss's gate and up projection at a prompt of [tokens] with bfloat16
   experts, compiled: each token's row by the [2880; 5760] matrices of 4 of
   32 experts, distinct and spread over all of them. A core's speed does not
   depend on the weights' values, so they are constant. *)
let experts_call tokens =
  {
    at =
      (fun at ->
        let k = 2880 and n = 5760 in
        let w = Nx.place at (Nx.full Nx.bfloat16 [| 32; k; n |] (1. /. 64.)) in
        let ids =
          Nx.place at
            (Nx.init Nx.int64 [| tokens; 4 |] (fun i ->
                 Int64.of_int (((i.(0) * 7) + (i.(1) * 8)) mod 32)))
        in
        let x =
          Nx.place at
            (Nx.cast Nx.bfloat16
               (Nx.Rng.uniform ~key:(Nx.Rng.key 96) f32 [| tokens; 1; k |]))
        in
        let f =
          Rune.jit (tri_fn ()) (fun ids x w -> Nx.matmul_segments ids x w)
        in
        fun () -> ignore (synced (f ids x w)));
  }

(* The same projection with MXFP4 experts, [5760; 2880] matrices of codes,
   every block's scale 1, through [Nx_quant.apply_experts], each token's
   experts [route t j] or spread over all of them. *)
let experts_mxfp4_call ?(route = fun t j -> ((t * 7) + (j * 8)) mod 32) tokens
    =
  {
    at =
      (fun at ->
        let k = 2880 and n = 5760 in
        let w =
          Nx_quant.place at
            (Nx_quant.mxfp4
               ~scales:(Nx.full Nx.uint8 [| 32; n; k / 32 |] 127)
               (Nx.full Nx.uint8 [| 32; n; k / 2 |] 0x5a))
        in
        let ids =
          Nx.place at
            (Nx.init Nx.int64 [| tokens; 4 |] (fun i ->
                 Int64.of_int (route i.(0) i.(1))))
        in
        let x =
          Nx.place at
            (Nx.cast Nx.bfloat16
               (Nx.Rng.uniform ~key:(Nx.Rng.key 96) f32 [| tokens; 1; k |]))
        in
        let f =
          Rune.jit (pair_fn ()) (fun ids x -> Nx_quant.apply_experts ~ids w x)
        in
        fun () -> ignore (synced (f ids x)));
  }

(* A Mixtral-like down projection at a prompt of 4 tokens: each token's row
   by the [4096; 14336] MXFP4 matrices of 2 of 8 experts, routed onto 3 of
   them, every block's scale 1. A core's kernel over 3 slices fills a
   fraction of a wave of workgroups and waits on the memory. *)
let experts_few_call =
  {
    at =
      (fun at ->
        let k = 14336 and n = 4096 and tokens = 4 in
        let w =
          Nx_quant.place at
            (Nx_quant.mxfp4
               ~scales:(Nx.full Nx.uint8 [| 8; n; k / 32 |] 127)
               (Nx.full Nx.uint8 [| 8; n; k / 2 |] 0x5a))
        in
        let ids =
          Nx.place at
            (Nx.init Nx.int64 [| tokens; 2 |] (fun i ->
                 Int64.of_int (((i.(0) * 2) + i.(1)) mod 3)))
        in
        let x =
          Nx.place at
            (Nx.cast Nx.bfloat16
               (Nx.Rng.uniform ~key:(Nx.Rng.key 96) f32 [| tokens; 1; k |]))
        in
        let f =
          Rune.jit (pair_fn ()) (fun ids x -> Nx_quant.apply_experts ~ids w x)
        in
        fun () -> ignore (synced (f ids x)));
  }

(* The experts gpt-oss-20b's layer 10 routes the first 64 tokens of a prompt
   to, 4 a token: 15 of its 32 experts, three of them taking 185 of the 256
   rows, as a prompt's tokens share their experts. *)
let prompt_route =
  [|
    [| 28; 9; 6; 7 |]; [| 6; 7; 19; 10 |]; [| 0; 19; 6; 25 |];
    [| 0; 25; 19; 6 |]; [| 0; 25; 19; 6 |]; [| 25; 0; 19; 6 |];
    [| 25; 0; 19; 6 |]; [| 25; 0; 19; 6 |]; [| 0; 6; 26; 31 |];
    [| 0; 19; 25; 9 |]; [| 19; 25; 0; 6 |]; [| 19; 25; 0; 28 |];
    [| 19; 25; 0; 6 |]; [| 19; 25; 0; 10 |]; [| 19; 25; 0; 3 |];
    [| 25; 19; 0; 29 |]; [| 19; 25; 0; 7 |]; [| 25; 19; 0; 29 |];
    [| 25; 19; 0; 29 |]; [| 25; 19; 0; 29 |]; [| 25; 19; 0; 29 |];
    [| 25; 0; 19; 6 |]; [| 25; 19; 0; 8 |]; [| 25; 19; 0; 8 |];
    [| 25; 0; 19; 3 |]; [| 25; 19; 0; 3 |]; [| 25; 19; 0; 3 |];
    [| 25; 19; 0; 8 |]; [| 25; 19; 0; 3 |]; [| 25; 19; 0; 10 |];
    [| 25; 19; 0; 8 |]; [| 25; 19; 0; 8 |]; [| 25; 19; 0; 7 |];
    [| 25; 19; 0; 10 |]; [| 25; 19; 29; 0 |]; [| 25; 19; 0; 6 |];
    [| 25; 19; 0; 29 |]; [| 25; 19; 0; 3 |]; [| 25; 19; 0; 7 |];
    [| 25; 19; 0; 3 |]; [| 0; 25; 19; 6 |]; [| 25; 19; 0; 28 |];
    [| 25; 19; 0; 7 |]; [| 25; 19; 0; 10 |]; [| 25; 19; 0; 3 |];
    [| 19; 25; 0; 3 |]; [| 19; 25; 0; 12 |]; [| 25; 19; 0; 6 |];
    [| 25; 19; 0; 10 |]; [| 25; 19; 0; 10 |]; [| 25; 19; 0; 29 |];
    [| 19; 25; 0; 29 |]; [| 19; 25; 29; 0 |]; [| 19; 25; 0; 29 |];
    [| 25; 19; 0; 29 |]; [| 25; 19; 0; 29 |]; [| 25; 19; 0; 12 |];
    [| 25; 19; 0; 24 |]; [| 25; 19; 0; 29 |]; [| 25; 19; 0; 8 |];
    [| 25; 19; 0; 3 |]; [| 19; 25; 0; 28 |]; [| 25; 19; 0; 8 |];
    [| 25; 19; 0; 3 |];
  |]

(* A mixture of experts' block at a prompt of [tokens], gpt-oss-20b's MXFP4
   experts with an activation without a transcendental: each token's row
   through 4 of 32 experts' gate and up projections, [2880] to [5760], the
   gate half cut off at 0 times the linear half plus 1, and the experts' down
   projections back to [2880]. The down projection's rows so compute. *)
let experts_relu_call tokens =
  {
    at =
      (fun at ->
        let k = 2880 in
        let matrix n =
          Nx_quant.place at
            (Nx_quant.mxfp4
               ~scales:(Nx.full Nx.uint8 [| 32; n; k / 32 |] 127)
               (Nx.full Nx.uint8 [| 32; n; k / 2 |] 0x5a))
        in
        let up = matrix (2 * k) and down = matrix k in
        let ids =
          Nx.place at
            (Nx.init Nx.int64 [| tokens; 4 |] (fun i ->
                 Int64.of_int (((i.(0) * 7) + (i.(1) * 8)) mod 32)))
        in
        let x =
          Nx.place at
            (Nx.cast Nx.bfloat16
               (Nx.Rng.uniform ~key:(Nx.Rng.key 96) f32 [| tokens; 1; k |]))
        in
        let block ids x =
          let h = Nx_quant.apply_experts ~ids up x in
          let half i = Nx.slice [ Nx.A; Nx.A; Nx.R (i * k, (i + 1) * k) ] h in
          let a = Nx.mul (Nx.clamp ~min:0. (half 0)) (Nx.add_s (half 1) 1.) in
          Nx_quant.apply_experts ~ids down a
        in
        let f = Rune.jit (pair_fn ()) block in
        fun () -> ignore (synced (f ids x)));
  }

(* The mean squared error of a linear model, 128 rows of 256 by 32 outputs,
   without its gradient: the one value reads the predictions, which a sum run
   over the products inside its loop computes far slower than one reading them
   stored. *)
let squared_error =
  {
    at =
      (fun at ->
        let draw i shape =
          Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 shape)
        in
        let x = draw 99 [| 128; 256 |] and w = draw 100 [| 256; 32 |] in
        let y = draw 101 [| 128; 32 |] in
        let f =
          Rune.jit (tri_fn ()) (fun x w y ->
              Nx.mean (Nx.square (Nx.sub (Nx.matmul x w) y)))
        in
        fun () -> ignore (synced (f x w y)));
  }

(* Probe each GPU once in a child. The parent starts no driver, so the workers
   forked for each case can open the same GPU. *)
let gpu_groups g =
  let timed name extra =
    List.map (fun (name, c) -> on_gpu g name c) assembly_calls
    @ [
      (* 16 computed pieces of [64; 4] concatenated along axis 1: 16 strided
         stores of one state, which only their mark runs as one launch. *)
      on_gpu g "cat-16-columns-of-exp-64x64"
        (over_values
           [ [| 64; 64 |] ]
           {
             f =
               (fun xs ->
                 let x = List.hd xs in
                 Nx.concatenate ~axis:1
                   (List.init 16 (fun i ->
                        Nx.exp
                          (Nx.slice [ Nx.A; Nx.R (i * 4, (i + 1) * 4) ] x))));
           });
      (* The decode step's key cache concatenated with its new row, and a
         double-word sum of 10^6 float64 numbers, a pad of one piece. *)
      on_gpu g "kv-concat-decode"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let cache = draw 58 [| 4096; 128 |]
              and row = draw 59 [| 1; 128 |] in
              let f =
                Rune.jit (pair_fn ()) (fun cache row ->
                    Nx.concatenate ~axis:0 [ cache; row ])
              in
              fun () -> ignore (synced (f cache row)));
        };
      (* 2^16 binomial counts of 100 trials on the GPU: one kernel of some
         20000 operations, whose lanes would spill out of a thread's
         registers. *)
      on_gpu g "binomial-float32-64K"
        {
          at =
            (fun at ->
              let p =
                Nx.place at
                  (Nx.Rng.uniform ~key:(Nx.Rng.key 67) f32 [| 65536 |])
              and n = Nx.place at (Nx.full Nx.int32 [| 65536 |] 100l)
              and key = Nx.place at (Nx.Rng.to_tensor (Nx.Rng.key 54)) in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
                  (fun key n p ->
                    Nx.Rng.binomial ~key:(Nx.Rng.of_tensor key) n p)
              in
              fun () -> ignore (synced (f key n p)));
        };
      on_gpu g "wide-sum-1e6"
        {
          at =
            (fun at ->
              let x =
                Nx.place at
                  (Nx.Rng.uniform ~key:(Nx.Rng.key 50) f64 [| 1_000_000 |])
              in
              let f =
                Rune.jit (split_fn ()) (fun x ->
                    let s = Nx_wide.sum (Nx_wide.v x) in
                    (Nx_wide.hi s, Nx_wide.lo s))
              in
              fun () -> ignore (synced2 (f x)));
        };
      (* Nine chained levels returned summed, as the host's row: stored, each
         level is reduced once. *)
      on_gpu g "levels-summed-float64-9x45x8"
        {
          at =
            (fun at ->
              let f = Rune.jit' (levels_summed at) in
              let s = Nx.place at (Nx.scalar f64 1.) in
              fun () -> ignore (synced (f s)));
        };
      (* A float64 sine, hundreds of operations an element, read by a sum and by
         an elementwise output: their two kernels read it stored, or each
         computes it. *)
      on_gpu g "sin-read-by-two-float64-1000"
        {
          at =
            (fun at ->
              let x = Nx.place at (Nx.linspace f64 0.01 3.1 1_000) in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> returns (pair tensor tensor))
                  (fun x ->
                    let s = Nx.sin x in
                    (Nx.sum s, Nx.add_s s 1.))
              in
              fun () -> ignore (synced2 (f x)));
        };
      (* A sigmoid of a row of 64 broadcast into each row of a 64 by 64
         product: each thread computes the sigmoid it reads in the product's
         kernel, where storing it first would cost a launch. *)
      on_gpu g "sigmoid-broadcast-float32-64x64"
        {
          at =
            (fun at ->
              let v =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key 61) f32 [| 64 |])
              and m =
                Nx.place at
                  (Nx.Rng.uniform ~key:(Nx.Rng.key 62) f32 [| 64; 64 |])
              in
              let f =
                Rune.jit (pair_fn ()) (fun m v ->
                    Nx.mul m (Nx.unsqueeze ~axes:[ 0 ] (Nx.sigmoid v)))
              in
              fun () -> ignore (synced (f m v)));
        };
      (* Two projections of one input, of 512 and 64 outputs: at one row two
         matrix-vector products whose workgroups take as many threads, which
         run as one launch, small enough that the launch shows; at 512 rows
         two matrix products. *)
      on_gpu g "products-of-one-vector" (products_of_one_input 1);
      on_gpu g "products-of-one-input-512" (products_of_one_input 512);
      (* The packed projection's maps run in its kernel, once an element,
         where the 256 through silu would be stored on their own. *)
      on_gpu g "packed-projection-two-maps" (packed_projection_two_maps 1);
      (* Its 512 rows, as a prompt's, through a guarded silu, take the
         contraction's tile by 4 by 4 with the maps in the kernel that stores
         them, where counted in every lane the maps would refuse it. *)
      on_gpu g "packed-projection-two-maps-512"
        (packed_projection_two_maps ~guarded:true 512);
      (* Sums of 2048 rows of 8192 and of 2048 columns of 16384 float32: few
         outputs, each summed by a workgroup's threads together, which read
         consecutive addresses where they take consecutive elements of a row,
         or consecutive columns. *)
      on_gpu g "sum-rows-float32-2048x8192" (sum_at [| 2048; 8192 |] 1);
      on_gpu g "sum-columns-float32-16384x2048" (sum_at [| 16384; 2048 |] 0);
      (* A float32 product of 16384 rows of 440 by 1320 columns, an attention's
         fused projection: 3 divides the columns, and 8 outputs a thread leave
         165 runs of them, which no power of two of threads divides. *)
      on_gpu g "matmul-float32-16384x440x1320"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 60 [| 16384; 440 |] and w = draw 61 [| 440; 1320 |] in
              let f = Rune.jit (pair_fn ()) Nx.matmul in
              fun () -> ignore (synced (f x w)));
        };
      (* A float32 product of 8 rows, less than a GPU holds: 512 threads take
         each block of 16 outputs, and one of them stores the sums over the
         group. *)
      on_gpu g "matmul-float32-8x64x32"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 58 [| 8; 64 |] and w = draw 59 [| 64; 32 |] in
              let f = Rune.jit (pair_fn ()) Nx.matmul in
              fun () -> ignore (synced (f x w)));
        };
      (* A float32 product into 110 columns, as attention's derivative sums
         a head's 2048 keys of 110 dimensions: 3 and 4 divide no output axis
         past the rows, so the columns pad to 112 to take 8 outputs a
         thread. *)
      on_gpu g "matmul-float32-16384x2048x110"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 67 [| 16384; 2048 |] and w = draw 68 [| 2048; 110 |] in
              let f = Rune.jit (pair_fn ()) Nx.matmul in
              fun () -> ignore (synced (f x w)));
        };
      (* The same product by a matrix stored [1320; 440], [outputs; inputs]
         as a checkpoint stores a linear layer's, read through its
         transpose: both operands lie along the reduce. *)
      on_gpu g "matmul-float32-transposed-16384x440x1320"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 60 [| 16384; 440 |] and w = draw 61 [| 1320; 440 |] in
              let f =
                Rune.jit (pair_fn ()) (fun x w ->
                    Nx.matmul x (Nx.matrix_transpose w))
              in
              fun () -> ignore (synced (f x w)));
        };
      (* The same transposed product, 440 by 440, plus an addend stored as
         two halves of 220 columns interleaved into its 440, as TESSERA's day
         encoding, a stack of sines and cosines, meets its second embedding:
         the product's columns split into 220 pairs. *)
      on_gpu g "matmul-float32-transposed-pairs-16384x440x440"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 60 [| 16384; 440 |] and w = draw 61 [| 440; 440 |] in
              let halves = draw 62 [| 2; 16384; 220 |] in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
                  (fun x w halves ->
                    let pairs = Nx.moveaxis 0 2 halves in
                    Nx.add
                      (Nx.matmul x (Nx.matrix_transpose w))
                      (Nx.reshape [| 16384; 440 |] pairs))
              in
              fun () -> ignore (synced (f x w halves)));
        };
      (* A transposed product of whisper's 1500 frames, large-v3-turbo's
         feed-forward into 5120: the upcast by 4 leaves 375 runs of the
         frames, which pad to 376 to take their second upcast. *)
      on_gpu g "matmul-float32-transposed-1500x1280x5120"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 62 [| 1500; 1280 |]
              and w = draw 63 [| 5120; 1280 |] in
              let f =
                Rune.jit (pair_fn ()) (fun x w ->
                    Nx.matmul x (Nx.matrix_transpose w))
              in
              fun () -> ignore (synced (f x w)));
        };
      (* An attention's output projection: 4 heads of 110 laid out heads
         first, as attention writes them, read through the swap of heads and
         rows by a matrix stored [440; 440], [outputs; inputs]. A row's 110
         values lie 440 bytes apart, so 16 bytes divide no run of them. *)
      on_gpu g "matmul-float32-merged-heads-16384x4x110x440"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let o = draw 69 [| 64; 4; 256; 110 |]
              and w = draw 61 [| 440; 440 |] in
              let f =
                Rune.jit (pair_fn ()) (fun o w ->
                    Nx.matmul
                      (Nx.reshape [| 16384; 440 |] (Nx.swapaxes 1 2 o))
                      (Nx.matrix_transpose w))
              in
              fun () -> ignore (synced (f o w)));
        };
      (* A transposed product summing 64 values, 16 runs of 4: too short a
         reduce to split between threads (16 trips each), as attention's
         scores at a head width of 64. *)
      on_gpu g "matmul-float32-transposed-16384x64x1320"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 64 [| 16384; 64 |] and w = draw 65 [| 1320; 64 |] in
              let f =
                Rune.jit (pair_fn ()) (fun x w ->
                    Nx.matmul x (Nx.matrix_transpose w))
              in
              fun () -> ignore (synced (f x w)));
        };
      (* The input gradient of the C-order layer above, dY Wᵀ: both
         operands lie along the reduce, the layer's 1320 outputs. *)
      on_gpu g "matmul-float32-input-gradient-16384x1320x440"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let dy = draw 66 [| 16384; 1320 |]
              and w = draw 61 [| 440; 1320 |] in
              let f =
                Rune.jit (pair_fn ()) (fun dy w ->
                    Nx.matmul dy (Nx.matrix_transpose w))
              in
              fun () -> ignore (synced (f dy w)));
        };
      (* The same product laid out by attention's 4 heads of 110, as an
         encoder's projection writes it: the heads, upcast whole, lend their
         second upcast to the width the same operands read. *)
      on_gpu g "matmul-float32-heads-16384x440x4x110"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key i) f32 s)
              in
              let x = draw 62 [| 64; 256; 440 |]
              and w = draw 63 [| 440; 4; 110 |] in
              let heads = Nx.Pattern.v "b t k, k h d -> b h t d | k" in
              let f = Rune.jit (pair_fn ()) (Nx.contract f32 heads) in
              fun () -> ignore (synced (f x w)));
        };
      (* The position of the greatest of gpt-oss's 201088 bfloat16 logits, a
         greedy decode step's last call: two reductions, each split into 128
         runs of 1571, a prime, that a workgroup's threads read together. *)
      on_gpu g "argmax-bfloat16-201088"
        {
          at =
            (fun at ->
              let x =
                Nx.place at
                  (Nx.cast Nx.bfloat16
                     (Nx.Rng.uniform ~key:(Nx.Rng.key 57) f32 [| 201088 |]))
              in
              let f = Rune.jit' (Nx.argmax ~axis:0) in
              fun () -> ignore (synced (f x)));
        };
      (* The log-softmax of whisper's 51866 float32 logits, twice a prime,
         as a decode step takes it: a maximum and a sum of exponentials, each
         split into 256 runs of a padded axis. *)
      on_gpu g "log-softmax-float32-51866"
        {
          at =
            (fun at ->
              let x =
                Nx.place at
                  (Nx.Rng.uniform ~key:(Nx.Rng.key 58) f32 [| 1; 51866 |])
              in
              let f = Rune.jit' (Nx.log_softmax ~axes:[ 1 ]) in
              fun () -> ignore (synced (f x)));
        };
      (* gpt-oss's gate and up projection with bfloat16 experts at prompts
         of 64 and 512 tokens, routed into blocks of 48 and of 64 rows for a
         tensor core, each block reading its rows through a row map. *)
      on_gpu g "experts-bfloat16-64x4of32-2880x5760" (experts_call 64);
      on_gpu g "experts-bfloat16-512x4of32-2880x5760" (experts_call 512);
      (* 12 tokens, 1.5 rows an expert: bfloat16 experts on a tensor core in
         blocks of 48, where blocks of 4 streamed took 2.05 ms against 1.60. *)
      on_gpu g "experts-bfloat16-12x4of32-2880x5760" (experts_call 12);
      (* 18 tokens, 2.25 rows an expert: MXFP4 experts on a tensor core in
         blocks of 48, as from 1 row an expert. *)
      on_gpu g "experts-mxfp4-18x4of32-2880x5760" (experts_mxfp4_call 18);
      (* 4 tokens routed onto 3 of 8 experts: MXFP4 experts on a tensor
         core in blocks of 48, where blocks of 4 streamed took 248 us
         against 342. *)
      on_gpu g "experts-mxfp4-4x2of8-14336x4096" experts_few_call;
      (* 64 tokens routed as a prompt's are, in blocks of 48: the 15
         experts' 130 MB of codes pass the device's cache, so each call
         reads them from memory, as a model's step does. *)
      on_gpu g "experts-mxfp4-prompt-64x4of32-2880x5760"
        (experts_mxfp4_call ~route:(fun t j -> prompt_route.(t).(j)) 64);
      (* 32 tokens, 4 rows an expert, on tensor cores in blocks of 48: the
         down projection's computed rows are stored in their own order, which
         its tile gathers as it stages them. *)
      on_gpu g "experts-relu-mxfp4-32x4of32-2880" (experts_relu_call 32);
      (* 512 tokens, 64 rows an expert: past the count that comparisons
         route, each expert's rows are searched for, and the products read
         them at loaded positions. *)
      on_gpu g "experts-relu-mxfp4-512x4of32-2880" (experts_relu_call 512);
      (* gpt-oss's router at a decode step and at a prompt of 512 tokens: the
         first 4 of 32 logits of each token. *)
      on_gpu g "top-k-4-of-1x32" (top_k_at ~k:4 [| 1; 32 |]);
      on_gpu g "top-k-4-of-512x32" (top_k_at ~k:4 [| 512; 32 |]);
      (* The first 64 of one row of 4096, where a round, a reduction of one
         output, costs more than a step of the sorting network. *)
      on_gpu g "top-k-64-of-1x4096" (top_k_at ~k:64 [| 1; 4096 |]);
      (* Running sums: rows of 400 and of 1024, whose time is mostly one
         launch per stage, and long rows of 50500. *)
      on_gpu g "cumsum-float32-100x400" (cumsum_at f32 [| 100; 400 |]);
      on_gpu g "cumsum-float32-8x1024" (cumsum_at f32 [| 8; 1024 |]);
      on_gpu g "cumsum-float32-4096x31" (cumsum_at f32 [| 4096; 31 |]);
      on_gpu g "cumsum-float32-100x50500" (cumsum_at f32 [| 100; 50500 |]);
      (* Whether 148 float16 gradients are all finite, as a loss scale's step
         asks of a model's: one kernel of 148 reductions joined by a
         conjunction. *)
      on_gpu g "finite-of-148-float16"
        {
          at =
            (fun at ->
              let gs = gradients at in
              let f =
                Rune.jit Nx.Ptree.(list tensor @-> returns tensor) finite
              in
              fun () -> ignore (synced (f gs)));
        };
      (* The same check selecting each gradient or zeros, as a loss scale's step
         selects its updates: each of the 148 selections reads the check's one
         value. *)
      on_gpu g "finite-selects-148-float16"
        {
          at =
            (fun at ->
              let gs = gradients at in
              let selected gs =
                let ok = finite gs in
                List.map (fun g -> Nx.where ok g (Nx.zeros_like g)) gs
              in
              let s = Nx.Ptree.(list tensor) in
              let f = Rune.jit Nx.Ptree.(s @-> returns s) selected in
              fun () -> ignore (synced_all s (f gs)));
        };
      (* A sum of 64 terms read by two scalar results, [v + Σ y] over 4096
         terms and [2 v]: one kernel stores it and each reads it, a launch
         more than computing it in each. *)
      on_gpu g "sum-read-by-two-scalars-64"
        {
          at =
            (fun at ->
              let draw k n =
                Nx.place at (Nx.Rng.uniform ~key:(Nx.Rng.key k) f32 [| n |])
              in
              let x = draw 70 64 and y = draw 71 4096 in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor tensor))
                  (fun x y ->
                    let v = Nx.sum x in
                    (Nx.add v (Nx.sum y), Nx.mul_s v 2.))
              in
              fun () -> ignore (synced2 (f x y)));
        };
      (* A float32 scalar of 368 operations read by two kernels of other
         domains: just past the budget past which a scalar several kernels
         compute is stored once, by a kernel of its own, and read. *)
      on_gpu g "shared-scalar-368-ops-read-by-two"
        {
          at =
            (fun at ->
              let p = Nx.place at (Nx.scalar f32 0.3) in
              let x = Nx.place at (Nx.linspace f32 0. 1. 1024) in
              let y = Nx.place at (Nx.linspace f32 0. 1. 512) in
              let f =
                Rune.jit
                  Nx.Ptree.(t @-> t @-> t @-> returns (pair t t))
                  shared_scalar
              in
              fun () -> ignore (synced2 (f p x y)));
        };
      (* The sum of a weighted contraction's result: [w] of [4096 x 4096]
         times [a × b] of [4096 x 512 x 4096] products, which a sum run over
         the products inside its loop computes far slower than one reading
         them stored. *)
      on_gpu g "sum-of-contraction-4096x512x4096"
        {
          at =
            (fun at ->
              let draw i s = Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s) in
              let a = draw 90 [| 4096; 512 |] and b = draw 91 [| 512; 4096 |] in
              let w = draw 92 [| 4096; 4096 |] in
              let p = Nx.Pattern.v "i j, j k -> i k | j" in
              let f =
                Rune.jit (tri_fn ())
                  (fun w a b -> Nx.sum (Nx.mul w (Nx.contract f32 p a b)))
              in
              fun () -> ignore (synced (f w a b)));
        };
      (* The sum of the squares of a 4096 x 4096 matrix's row sums, which a
         sum run over the row sums inside its loop computes far slower than
         one reading them stored. *)
      on_gpu g "sum-of-row-sums-4096x4096"
        {
          at =
            (fun at ->
              let x =
                Nx.place at
                  (Nx.Rng.normal ~key:(Nx.Rng.key 93) f32 [| 4096; 4096 |])
              in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> returns tensor)
                  (fun x ->
                    let r = Nx.sum ~axes:[ 1 ] x in
                    Nx.sum (Nx.mul r r))
              in
              fun () -> ignore (synced (f x)));
        };
      (* A weighted sum of a [256 x 256 x 32] value's sums along its last
         axis: 32 terms an element, which a sum run inside the loop of the
         one reading it computes faster than one that stores them. *)
      on_gpu g "sum-of-last-axis-sums-256x256x32"
        {
          at =
            (fun at ->
              let draw i s = Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s) in
              let z = draw 97 [| 256; 256; 32 |] and x = draw 98 [| 256; 256 |] in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> tensor @-> returns tensor)
                  (fun x z -> Nx.sum (Nx.mul x (Nx.sum ~axes:[ 2 ] z)))
              in
              fun () -> ignore (synced (f x z)));
        };
      (* A dropout mask: a Bernoulli draw over 4096 x 4096 cast to float32,
         which a product and a sum read, stored at its booleans' width and
         widened where each reads it. *)
      on_gpu g "bernoulli-mask-read-by-two-4096x4096"
        {
          at =
            (fun at ->
              let x =
                Nx.place at
                  (Nx.Rng.normal ~key:(Nx.Rng.key 96) f32 [| 4096; 4096 |])
              in
              let k = Nx.Rng.place at (Nx.Rng.key 5) in
              let f k x =
                let p = Nx.full_like x 0.9 in
                let m = Nx.cast f32 (Nx.Rng.bernoulli ~key:k p) in
                Nx.add (Nx.mul x m) (Nx.sum ~axes:[ 0 ] ~keepdims:true m)
              in
              let g =
                Rune.jit Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor) f
              in
              fun () -> ignore (synced (g k x)));
        };
      (* A Q8_0 projection of 512 bfloat16 rows of 2880 to 4096 outputs,
         whose blocks' partial sums a tensor core computes and their scales
         multiply. *)
      on_gpu g "q8_0-projection-bfloat16-512x2880-to-4096"
        {
          at =
            (fun at ->
              let k = 2880 in
              let w =
                Nx_quant.place at
                  (Nx_quant.blocks Q8_0
                     (Nx.full Nx.uint8 [| 4096; k / 32 * 34 |] 0x11))
              in
              let x =
                Nx.place at
                  (Nx.cast Nx.bfloat16
                     (Nx.Rng.normal ~key:(Nx.Rng.key 99) f32 [| 512; k |]))
              in
              let f =
                Rune.jit Nx.Ptree.(tensor @-> returns tensor) (Nx_quant.apply w)
              in
              fun () -> ignore (synced (f x)));
        };
      (* Decode products of one row, their matrices read from memory: a
         workgroup's 4 SIMD groups split between rows and a row's reduce. Q8_0
         by 260 rows of 8192 and 512 of 2048 take 4 groups a row, 2048 of 512
         take 2, and bfloat16 by 64 rows of 2048 takes 4; bfloat16 by 260 rows
         of 512, which one unrolled trip of a SIMD group holds, keeps one. *)
      on_gpu g "q8_0-decode-1x8192-to-260" (decode_call Q8_0 260 8192);
      on_gpu g "q8_0-decode-1x2048-to-512" (decode_call Q8_0 512 2048);
      on_gpu g "q8_0-decode-1x512-to-2048" (decode_call Q8_0 2048 512);
      on_gpu g "bfloat16-decode-1x2048-to-64" (decode_call Bf16 64 2048);
      on_gpu g "bfloat16-decode-1x512-to-260" (decode_call Bf16 260 512);
      (* The combine fused before it: the product, which reads the most bytes,
         is the sum the workgroup streams. *)
      on_gpu g "q8_0-shared-down-1x512-to-2048" (shared_down_call ());
      (* A model's logits and their loss: a contraction of [2048 x 1024 x
         8192] products, returned, and the mean of its rows' log-sum-exp,
         which reads it stored. Stored once, into the result, the logits cost
         no copy. *)
      on_gpu g "logits-and-loss-2048x1024x8192"
        {
          at =
            (fun at ->
              let draw i s = Nx.place at (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s) in
              let x = draw 94 [| 2048; 1024 |] and w = draw 95 [| 1024; 8192 |] in
              let p = Nx.Pattern.v "i j, j k -> i k | j" in
              let loss l =
                let m = Nx.max ~axes:[ 1 ] ~keepdims:true l in
                let e = Nx.exp (Nx.sub l m) in
                Nx.mean (Nx.add m (Nx.log (Nx.sum ~axes:[ 1 ] ~keepdims:true e)))
              in
              let f =
                Rune.jit
                  Nx.Ptree.(t @-> t @-> returns (pair t t))
                  (fun x w ->
                    let l = Nx.contract f32 p x w in
                    (l, loss l))
              in
              fun () -> ignore (synced2 (f x w)));
        };
      (* A histogram: 2^20 updates added into 16 targets. *)
      on_gpu g "scatter-add-1048576-into-16"
        {
          at =
            (fun at ->
              let put x = Nx.place at x in
              let p = put (positions hist_k hist) in
              let u = put (floats hist_k) and into = put (floats hist) in
              let f = Rune.jit (tri_fn ()) histogram in
              fun () -> ignore (synced (f p u into)));
        };
      (* A banded gather's gradient, as a spectrum model's: 8 rows of 287,896
         updates added into 4899 targets each, more elements than the
         threads that keep the GPU busy, which take the updates in
         chunks. *)
      on_gpu g "scatter-add-8x287896-into-8x4899"
        {
          at =
            (fun at ->
              let put x = Nx.place at x in
              let rows t s = put (Nx.reshape s t) in
              let k = 287_896 and n = 4899 in
              let p = rows (positions (8 * k) n) [| 8; k |] in
              let u = rows (floats (8 * k)) [| 8; k |] in
              let into = rows (floats (8 * n)) [| 8; n |] in
              let f =
                Rune.jit (tri_fn ()) (fun p u into ->
                    Nx.scatter ~combine:Nx.Add ~axis:1 p u into)
              in
              fun () -> ignore (synced (f p u into)));
        };
      (* Elections of a prefill's rows, each row's comparisons one reduce
         that tolk spreads over a workgroup's threads: 512 rows, 4096, and
         16384, where one reduce loses to a split of it that tolk lacks. *)
      on_gpu g "scatter-512-rows-into-donated-bf16-1024x512" (set_rows_at 512);
      on_gpu g "scatter-4096-rows-into-donated-bf16-8192x512"
        (set_rows_at 4096);
      on_gpu g "scatter-16384-rows-into-donated-bf16-32768x512"
        (set_rows_at 16384);
      (* The rows' maximum that starts a log-sum-exp, a softmax and an RMS
         norm, over a prefill's 4096 rows of gpt-oss-20b's 2880: one thread a
         row runs it as a chain of 2880 steps. *)
      on_gpu g "logsumexp-float32-4096x2880" (logsumexp_at [| 4096; 2880 |]);
      (* gpt-oss-20b's RMS norm at a prefill of 512 tokens. *)
      on_gpu g "rms-norm-bfloat16-512x2880" rms_norm_call;
      (* Rows reduced in the kernel that reads them: a decode step's norm and
         a prefill's, a softmax of a few logits and of many short rows, a
         layer norm of gpt-oss's width, whose 2880 take 192 threads of one
         lane, and 2048 rows of 2048, where a workgroup a row loses to the
         kernels it replaces by about 5%. *)
      on_gpu g "jit-rms-norm-1x2048" (row_call Rms 1 2048);
      on_gpu g "jit-rms-norm-512x2048" (row_call Rms 512 2048);
      on_gpu g "jit-rms-norm-2048x2048" (row_call Rms 2048 2048);
      on_gpu g "jit-softmax-1x8" (row_call Softmax 1 8);
      on_gpu g "jit-softmax-4096x128" (row_call Softmax 4096 128);
      on_gpu g "jit-layer-norm-4x2880" (row_call Layer 4 2880);
      (* Attention's scores of 8 heads of 64 at 2048 positions in float32,
         [h i d, h j d -> h i j]: its kernel keeps the heads apart from the
         queries, along which the keys repeat. *)
      on_gpu g "scores-float32-8x2048x64"
        {
          at =
            (fun at ->
              let draw i =
                Nx.place at
                  (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 [| 8; 2048; 64 |])
              in
              let q = draw 70 and k = draw 71 in
              let p = Nx.Pattern.v "h i d, h j d -> h i j | d" in
              let f =
                Rune.jit
                  Nx.Ptree.(tensor @-> tensor @-> returns tensor)
                  (fun q k -> Nx.contract f32 p q k)
              in
              fun () -> ignore (synced (f q k)));
        };
      (* Attention: a prefill of 8 heads, 2048 and 4096 rows, full, causal,
         in a window of 128 keys and in one wider than the keys, and the gradient of one of 2048; a
         decode step of one row a head over 4096 keys; gpt-oss's decode, 64
         query heads over 8 key heads, and its prefill of 512 rows and decode
         step over keys paged in a cache of 1024; its decode step over a
         window of 128 keys a start bounds at position 1048576; and a decode
         step of 64 lanes that read a table of 131072 pages a row by rows. *)
      on_gpu g "attention/jit-bf16-8x2048x64-full"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-bf16-8x2048x64-causal"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Causal);
      on_gpu g "attention/jit-bf16-8x4096x64-causal"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:4096 ~tk:4096 Causal);
      on_gpu g "attention/jit-bf16-8x4096x64-window128"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:4096 ~tk:4096 Window);
      on_gpu g "attention/jit-bf16-8x4096x64-reach"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:4096 ~tk:4096 Reach);
      on_gpu g "attention/jit-f32-8x2048x64-full"
        (attention_call f32 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-grad-bf16-8x2048x64-full"
        (attention_grad_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-grad-bf16-8x2048x64-causal"
        (attention_grad_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Causal);
      (* An lse-only call's gradient: attention over values of no column,
         its loss reading [lse] alone, at 176 batches of 4 heads of 256 keys
         of 160 dimensions, which compiles attention's kernels and no launch
         for the values. *)
      on_gpu g "attention/jit-grad-lse-only-bf16-176x4x256x160"
        {
          at =
            (fun at ->
              let draw i s =
                Nx.place at
                  (Nx.cast Nx.bfloat16 (Nx.Rng.normal ~key:(Nx.Rng.key i) f32 s))
              in
              let shape = [| 176; 4; 256; 160 |] in
              let q = draw 80 shape and k = draw 81 shape in
              let v = Nx.place at (Nx.zeros Nx.bfloat16 [| 176; 4; 256; 0 |]) in
              let w = draw 83 [| 176; 4; 256 |] in
              let loss = function
                | [ q; k; v ] ->
                    let _, lse =
                      Nx.attention ~acc:f32 ~kv:(Nx.Dense { k; v }) q
                    in
                    Nx.sum (Nx.mul (Nx.cast f32 w) (Nx.cast f32 lse))
                | _ -> invalid_arg "an lse-only call"
              in
              let s = Nx.Ptree.(list tensor) in
              let f = Rune.jit Nx.Ptree.(s @-> returns s) (Rune.grad s loss) in
              fun () -> ignore (synced_all s (f [ q; k; v ])));
        };
      on_gpu g "attention/jit-grad-bf16-8x2048x128-full"
        (attention_grad_call ~d:128 Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      (* Heads past 64 dimensions: 110, one block of values in tiles of 64
         keys and the gradient's keys and values in one launch; 256, one
         block of values a head and the gradient's columns in two; a
         teacher's 1024 dimensions over 40 keys, 2048 heads of 40 rows. *)
      on_gpu g "attention/jit-bf16-8x2048x110-full"
        (attention_call ~d:110 Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-grad-bf16-8x2048x110-full"
        (attention_grad_call ~d:110 Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-grad-bf16-8x2048x256-full"
        (attention_grad_call ~d:256 Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      (* float32's gradient past 64 dimensions on the FFMA unit, which the
         derivative's default computes from the weights it stores: 2048 rows
         of 160, where the default beats the kernels, and 4096, whose 512 MiB
         of weights stay within its bound. *)
      on_gpu g "attention/jit-grad-f32-8x2048x160-full"
        (attention_grad_call ~d:160 f32 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048 Full);
      on_gpu g "attention/jit-grad-f32-8x4096x160-full"
        (attention_grad_call ~d:160 f32 ~hq:8 ~hk:8 ~tq:4096 ~tk:4096 Full);
      on_gpu g "attention/jit-bf16-2048x40x1024-full"
        (attention_call ~d:1024 Nx.bfloat16 ~hq:2048 ~hk:2048 ~tq:40 ~tk:40 Full);
      on_gpu g "attention/jit-grad-bf16-2048x40x1024-full"
        (attention_grad_call ~d:1024 Nx.bfloat16 ~hq:2048 ~hk:2048 ~tq:40 ~tk:40 Full);
      on_gpu g "attention/jit-jvp-bf16-8x2048x64-full"
        (attention_jvp_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:2048 ~tk:2048);
      on_gpu g "attention/jit-bf16-decode-8x4096x64"
        (attention_call Nx.bfloat16 ~hq:8 ~hk:8 ~tq:1 ~tk:4096 Full);
      on_gpu g "attention/jit-f32-decode-8x4096x64"
        (attention_call f32 ~hq:8 ~hk:8 ~tq:1 ~tk:4096 Full);
      on_gpu g "attention/jit-bf16-gqa-64x8x4096x64-decode"
        (attention_call Nx.bfloat16 ~hq:64 ~hk:8 ~tq:1 ~tk:4096 Full);
      on_gpu g "attention/jit-bf16-paged-64x8x512x64-causal"
        (paged_attention_call Nx.bfloat16 ~hq:64 ~hk:8 ~tq:512 ~len:512 ~slots:1024 Causal);
      on_gpu g "attention/jit-bf16-paged-64x8x512x64-window128"
        (paged_attention_call Nx.bfloat16 ~hq:64 ~hk:8 ~tq:512 ~len:512 ~slots:1024 Window);
      on_gpu g "attention/jit-bf16-paged-64x8x1024x64-decode"
        (paged_attention_call Nx.bfloat16 ~hq:64 ~hk:8 ~tq:1 ~len:513 ~slots:1024 Causal);
      on_gpu g "attention/jit-bf16-paged-decode-window128-at-1048576"
        (window_at_call ~pos:1048576);
      on_gpu g "attention/jit-bf16-paged-rows-64x131072" rows_call;
      on_gpu g "kv-append-4096" (kv_append ~donated:true);
      on_gpu g "kv-append-4096-copied" (kv_append ~donated:false);
      on_gpu g "held-lanes-iterate-over-broadcast-5x64x65536" held_broadcast;
      on_gpu g "squared-error-128x256x32" squared_error;
    ]
    @ extra
    |> Thumper.group ~metrics:[ Thumper.Metric.wall_time ] name
  in
  if Result.is_error (Rig_gpus.opens (gpu_name g)) then []
  else
    match g with
    | Amd ->
        (* Across processes, the search on fudge's RTX 5000 keeps kernels whose
           calls take 116 to 138 us, too wide for a row. *)
        [
          timed "Amd" [ on_gpu g "search/matmul-float32-1024" searched_matmul ];
        ]
    | Cuda ->
        (* The remat's backward calls also allocate an exact number of words.
           Changes to lowering or launch order can regroup them. *)
        [
          timed "Cuda"
            [
              on_gpu g "betainc-float32-1M-own-instructions"
                (in_instructions betainc_call);
              (* Its softmax takes the processor's own power of two. *)
              on_gpu g "rope-in-attention-512x128-own-instructions"
                (in_instructions
                   (List.assoc "rope-in-attention-512x128" assembly_calls));
              (* Its weights are decoded in halves, two an instruction. *)
              on_gpu g "experts-relu-mxfp4-512x4of32-2880-own-instructions"
                (in_instructions (experts_relu_call 512));
            ];
          Thumper.group "CudaWords"
            [ on_gpu g "remat-chains-2x4-grad-hit" remat_chains ];
        ]

(* A trial's setup compiles its programs: a cold tolk cache takes seconds for
   the largest, which the default 10 s deadline would kill. *)
let config = Thumper.Config.(default |> deadline 60.)

let () =
  exit
    (Thumper.run "rune" ~config
       ([
          Thumper.group "Trace" (trace_rows ());
          Thumper.group "Loops" (loop_rows () @ lane_rows ());
          Thumper.group "Declined" (declined_rows ());
          Thumper.group "DeepChain" (deep_rows ());
          Thumper.group "Remat" (remat_rows ());
          Thumper.group "Jit" (jit_rows () @ assembly_rows ());
          Thumper.group "WarmStart" (warm_rows ());
          Thumper.group "MlpGrad" (mlp_rows ());
          Thumper.group "ConvGrad" (conv_rows ());
          Thumper.group "PerSampleGrads" (per_sample_rows ());
          Thumper.group "Jacobians" (jacobian_rows ());
          Thumper.group "Maps" (shared_rows ());
          Thumper.group "Attention"
            (attention_rows () @ lengths_rows () @ query_rows ()
           @ host_attention_rows ());
          Thumper.group "Custom" (custom_rows ());
          Thumper.group "JitLoops" (jit_loop_rows ());
          Thumper.group "JitFootprint" (footprint_rows ());
          Thumper.group "TrainStep" (train_rows ());
          Thumper.group "Bodies" (body_rows ());
          Thumper.group "Totals" (total_rows ());
          Thumper.group "Roots" (root_rows ());
        ]
       @ gpu_groups Cuda @ gpu_groups Amd))
