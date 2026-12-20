(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels listed by hand, settled, checked and run on an NVIDIA GPU. *)

open Windtrap
open Tolk
open Nvidia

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
  let code = assemble (settle k.lines) in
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
  let image = require_ok (Rig.Image.load d cubin) in
  require_some (Rig.Image.resolve image "k")

let buffer d s =
  let b = Rig.Buffer.create d (String.length s) in
  Rig.Buffer.blit_from_string s 0 b 0 (String.length s);
  b

let contents b =
  let n = Rig.Buffer.length b in
  let bytes = Bytes.create n in
  Rig.Buffer.blit_to_bytes b 0 bytes 0 n;
  Bytes.unsafe_to_string bytes

(* One launch of [fn], whose first parameters are the addresses of [buffers] and
   the others [params]. *)
let launch d fn ~blocks ~threads ~params buffers =
  let refs =
    List.mapi (fun n _ -> Rig.Submission.write n ~at:(8 * n)) buffers
  in
  let at = 8 * List.length buffers in
  let bytes = at + String.length params in
  let s =
    let part =
      Rig.Submission.launch ~refs:(Array.of_list refs) fn ~params:bytes
    in
    Rig.Submission.make d [| part |]
  in
  let params = Bytes.of_string (String.make at '\000' ^ params) in
  let args =
    {
      Rig.Submission.groups = (blocks, 1, 1);
      threads = (threads, 1, 1);
      shared = 0;
      params;
    }
  in
  let point = Rig.submit s ~buffers:(Array.of_list buffers) ~args:[| args |] in
  Rig.Point.wait point

let word64 x =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 x;
  Bytes.to_string b

(* [laws device] on the GPU through CUDA and through rig's own driver. [device]
   opens it, or skips the test. *)
let on_each laws =
  let on kind = group ("on " ^ kind) (laws (fun () -> Gpus.gpu kind)) in
  [ on "CUDA"; on "NV" ]
