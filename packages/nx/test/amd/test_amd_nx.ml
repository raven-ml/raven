(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx on a set whose kernels are nx.amd's, on the machine's AMD GPU 0: a take at
   every dtype is its definition, positions of several axes among them, and a
   take and a scatter of several axes of positions give the host's values
   (Nx_gather_support). Attention under causal gives the bits of its mask's
   array (Nx_causal_support). Every test skips where rig opens no AMD GPU that
   nx.amd computes on. *)

open Windtrap

let set =
  lazy
    (Option.map
       (fun (b : Nx_kernels_support.backend) ->
         Nx_support.devices ~kernels:b.kernels [ b.device ])
       (Nx_kernels_support.amd ()))

let set () =
  match Lazy.force set with
  | Some set -> set
  | None -> skip ~reason:"no AMD GPU that nx.amd computes on" ()

let () =
  exit
    (run "nx on nx.amd"
       [
         group "a set of nx.amd's kernels" (Nx_gather_support.tests set);
         group "attention under causal" (Nx_causal_support.tests set);
       ])
