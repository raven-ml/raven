(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The C counts the cores and registers its fork handlers here, while the
   program has one thread. *)
external prepare : unit -> unit = "rig_pool_caml_prepare" [@@noalloc]

let () = prepare ()

(* The message naming RIG_CORES where its value was refused. *)
external refused : unit -> string option = "rig_pool_caml_refused"

let refused = refused ()

external count : unit -> int = "rig_pool_caml_cores" [@@noalloc]

external count_fast : unit -> int = "rig_pool_caml_performance_cores"
[@@noalloc]

let cores () = match refused with None -> count () | Some m -> invalid_arg m

let performance_cores () =
  match refused with None -> count_fast () | Some m -> invalid_arg m
