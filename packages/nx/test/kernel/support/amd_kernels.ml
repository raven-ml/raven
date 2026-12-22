(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx_kernels_support

(* nx_amd.mli states it computes every kind at every dtype, its reductions in
   nx.cpu's lane order and its scans in nx.cpu's chunks, every transform, and
   every attention: a row reads its keys in nx.cpu's blocks and order, so its
   error factor is [γ(k + 1)] and its [ε] counts nx.cpu's [11n + 11]
   roundings. *)
let opened =
  lazy
    {
      name = "amd";
      kernels = (module Nx_amd);
      device = open_gpu (module Nx_amd) (Rig_amd_amdgpu.gpu 0);
      computes = (fun _ _ -> true);
      arith = (fun _ -> true);
      around = (fun f -> f ());
      attention = cpu.attention;
      lane_order = true;
      transform_factor = gpu_transform;
      scan_order = true;
      contract_sums = Running;
      underflow = Gradual;
    }

let gpu () = Lazy.force opened

let declared =
  if gpu_kernels && Sys.unix && not apple then Some { label = "amd"; opened }
  else None
