(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type loaded = { device : Rig.t; fn : Rig.Image.func; listing : string }

let load device image ~name ~listing =
  print_endline listing;
  print_endline (Vendor.about device);
  On_card.between (fun () ->
      let image = require_ok (Rig.Image.load device image) in
      { device; fn = require_some (Rig.Image.resolve image name); listing })

let fill b s =
  On_card.between (fun () ->
      Rig.Buffer.blit_from_string s 0 b 0 (String.length s))

let buffer d s =
  let b = On_card.between (fun () -> Rig.Buffer.create d (String.length s)) in
  fill b s;
  b

let contents b =
  let n = Rig.Buffer.length b in
  let bytes = Bytes.create n in
  Rig.Buffer.blit_to_bytes b 0 bytes 0 n;
  Bytes.unsafe_to_string bytes

let launch { device; fn; listing } ~blocks ~threads ~params ~outs ins =
  let buffers = outs @ ins in
  let refs =
    List.mapi (fun n _ -> Rig.Submission.write n ~at:(8 * n)) buffers
  in
  let at = 8 * List.length buffers in
  let bytes = at + String.length params in
  let s =
    let part =
      Rig.Submission.launch ~refs:(Array.of_list refs) fn ~params:bytes
    in
    Rig.Submission.make device [| part |]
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
  On_card.run ~listing (fun () ->
      let buffers = Array.of_list buffers in
      Rig.Point.wait (Rig.submit s ~buffers ~args:[| args |]);
      List.map contents outs)
