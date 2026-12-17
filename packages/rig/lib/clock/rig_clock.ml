(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external now : unit -> (int[@untagged])
  = "caml_rig_clock_now_byte" "caml_rig_clock_now"
[@@noalloc]

let after ns =
  let t = now () in
  if ns > max_int - t then max_int else t + ns
