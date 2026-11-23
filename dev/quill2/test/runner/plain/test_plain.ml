(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let behaviour = function
  | Sys.Signal_default -> "default"
  | Signal_ignore -> "ignored"
  | Signal_handle _ -> "handled"

let sigint () =
  let b = Sys.signal Sys.sigint Sys.Signal_default in
  Sys.set_signal Sys.sigint b;
  behaviour b

(* What [init] changes, read before the test runner installs its own
   handlers. *)
let () =
  let before = sigint () in
  let tags = Format.pp_get_mark_tags Format.std_formatter () in
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[] ~printers:[];
  let after = sigint () in
  let tags_after = Format.pp_get_mark_tags Format.std_formatter () in
  exit
  @@ run "quill_runner_plain"
       [
         test "init sets up no toplevel in a program that is no runner"
           (fun () ->
             equal string before after;
             equal bool tags tags_after);
       ]
