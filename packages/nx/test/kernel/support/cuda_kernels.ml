(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx_kernels_support

(* nx_cuda.mli's attention. With [p(k) = ⌈k / 256⌉ - 1], at least the merges of
   the parts a row of [k] keys from key 0 spans, its error factor is [γ(k + 1 +
   p(k))], and [γ(k + 2⌈k/8⌉ + p(k))] for float16 and bfloat16 queries, keys and
   values, which the matrix units may sum; its [ε] is [e{^λu} (11 (n + 2p(t)) +
   11 + ln t) u' + (e{^λu} - 1) ln t + u' |lse|], [n] the row's [⌈t / 64⌉]
   blocks. Where every output is [0], its weights are exact, as nx.cpu's are,
   and a merge of parts multiplies by [exp (+0)]: [1]. It may apply weights
   through a rounding to the values' dtype. *)
let attention =
  let unit acc =
    if acc = Nx_array.Dtype.Any Float32 then 0x1p-24 else 0x1p-53
  in
  let parts t = Int.max 0 (((t + 255) / 256) - 1) in
  let factor q acc k =
    let u = unit acc in
    let units =
      match q with
      | Nx_array.Dtype.Any (Float16 | Bfloat16) ->
          k + (2 * ((k + 7) / 8)) + parts k
      | _ -> k + 1 + parts k
    in
    let k = Float.of_int units in
    k *. u /. (1. -. (k *. u))
  in
  let epsilon acc t lse =
    let u = unit acc in
    let u' = u /. (1. -. u) and ln = Float.log (Float.of_int t) in
    let lambda = if u = 0x1p-24 then 3. else 5. in
    let grow = Float.exp (lambda *. u) in
    let n = ((t + 63) / 64) + (2 * parts t) in
    (grow *. (Float.of_int ((11 * n) + 11) +. ln) *. u')
    +. ((grow -. 1.) *. ln)
    +. (u' *. Float.abs lse)
  in
  {
    factor;
    epsilon;
    zero_weights = (fun _ _ -> 0.);
    rounds_weights = true;
    float64 = true;
  }

(* nx_cuda.mli states it computes every kind at every dtype. *)
let on name device =
  {
    name;
    kernels = (module Nx_cuda);
    device;
    computes = (fun _ _ -> true);
    arith = (fun _ -> true);
    around = (fun f -> f ());
    attention = Some attention;
    lane_order = true;
    transform_factor = gpu_transform;
    scan_order = false;
    contract_sums = Blocks;
    underflow = Gradual;
  }

let cuda =
  lazy
    (on "cuda"
       (open_gpu (module Nx_cuda) { (Rig_cuda.gpu 0) with name = "CUDA:0" }))

let nv =
  lazy
    (ignore (Lazy.force cuda);
     on "cuda/nv"
       (open_gpu (module Nx_cuda) { (Rig_nv_nvidia.gpu 0) with name = "NV:0" }))

let gpu () = Lazy.force cuda

let declared =
  if gpu_kernels && not apple then Some { label = "cuda"; opened = cuda }
  else None

let declared_nv =
  if gpu_kernels && Sys.unix && not apple then
    Some { label = "cuda/nv"; opened = nv }
  else None

let nv () = Lazy.force nv
