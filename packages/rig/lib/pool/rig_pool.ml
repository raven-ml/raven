(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The C registers its fork handlers here, while the program has one thread. *)
external prepare : unit -> unit = "rig_pool_caml_prepare" [@@noalloc]

let () = prepare ()

external cores : unit -> int = "rig_pool_caml_cores" [@@noalloc]

external performance_cores : unit -> int = "rig_pool_caml_performance_cores"
[@@noalloc]
