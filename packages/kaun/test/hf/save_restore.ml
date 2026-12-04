(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* [save_restore DIR] saves DIR's adapters into DIR again and prints the message
   of the [Failure] that raises, for test_peft's save in a child whose files may
   not grow. It exits with 1 if the save succeeds. *)

let () =
  let dir = Sys.argv.(1) in
  let t = Kaun_hf.Peft.load Nx.float32 dir in
  match Kaun_hf.Peft.save dir t with
  | () -> exit 1
  | exception Failure m -> print_string m
