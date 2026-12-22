(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx_kernels_support

(* nx_metal.mli states it computes every kind at every dtype, but those that
   compute on a float64 or complex128 value: it moves their bits, by a Copy, a
   Bitcast, a Fill or a Where, and casts between dtypes it computes on. *)
let arith : Nx_array.Dtype.any -> bool = function
  | Any (Float64 | Complex128) -> false
  | Any _ -> true

let computes k dt =
  match k with
  | K1 (Copy | Bitcast) | K0 (Fill _) | K3 Where -> true
  | K0 (Iota _) | K1 _ | K2 _ | K3 _ -> arith dt

(* Its reductions and scans associate as nx.cpu's do. Its attention has nx.cpu's
   bounds, in float32 alone. It declines every transform but the complex64 c2c,
   and the float32 r2c and c2r. Their bound adds c n 2^-126 for flushed
   subnormals, which the laws' values in [-1, 1] leave far below the first term,
   so the first alone is a stricter check. *)
let opened =
  lazy
    {
      name = "metal";
      kernels = (module Nx_metal);
      device = open_gpu (module Nx_metal) (Rig_metal.gpu 0);
      computes;
      arith;
      around = (fun f -> f ());
      attention = Some { (Option.get cpu.attention) with float64 = false };
      lane_order = true;
      transform_factor = gpu_transform;
      scan_order = true;
      contract_sums = Running;
      underflow = Flush;
    }

let gpu () = Lazy.force opened

let declared =
  if gpu_kernels && apple then Some { label = "metal"; opened } else None
