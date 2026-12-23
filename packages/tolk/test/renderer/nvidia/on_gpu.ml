(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels listed by hand, settled, checked and run on an NVIDIA GPU. *)

open Windtrap
open Tolk
open Nvidia
include Gpu_launch

(* The compute capability of [d], if the rows are of it. *)
let sm_of d =
  match Scanf.sscanf_opt (Rig.arch d) "sm_%d" Fun.id with
  | Some sm when List.mem sm [ 80; 86; 87; 89 ] -> sm
  | _ -> skip ~reason:(Rig.arch d ^ " has other instructions") ()

type kernel = {
  params : int list; (* the bytes of each *)
  stack : int;
  shared : int;
  lines : line list;
}

(* [k], settled, checked and loaded on [d]. *)
let load ?(settle = settle) d k =
  let settled = settle k.lines in
  let code = assemble settled in
  let used = registers k.lines in
  Timing.nvidia ~registers:used code;
  let entry =
    {
      Rig_nv_abi.Cubin.registers = used + 2;
      stack_bytes = k.stack;
      shared_bytes = k.shared;
      params = k.params;
    }
  in
  let cubin = Rig_nv_abi.Cubin.of_code ~sm:(sm_of d) ~name:"k" entry code in
  Gpu_launch.load d cubin ~name:"k" ~listing:(print settled)

let word64 x =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 x;
  Bytes.to_string b

(* [laws device] on the GPU through CUDA and through rig's own driver. [device]
   opens it, or skips the test. *)
let on_each laws =
  let on kind = group ("on " ^ kind) (laws (fun () -> Gpus.gpu kind)) in
  [ on "CUDA"; on "NV" ]
