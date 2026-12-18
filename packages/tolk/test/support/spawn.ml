(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let children_of pid =
  let pid = string_of_int pid in
  match Unix.open_process_args_in "pgrep" [| "pgrep"; "-P"; pid |] with
  | exception Unix.Unix_error _ -> Windtrap.skip ~reason:"pgrep does not run" ()
  | ic -> (
      let listed = In_channel.input_all ic in
      match Unix.close_process_in ic with
      | WEXITED (0 | 1) ->
          List.sort compare
            (List.filter_map int_of_string_opt
               (String.split_on_char '\n' listed))
      | _ -> Windtrap.skip ~reason:"pgrep failed" ())

let children () = children_of (Unix.getpid ())

let idle_workers () =
  let workers = children () in
  Windtrap.(not_equal (list int) ~msg:"workers" [] workers);
  workers

let kill_children () =
  List.iter
    (fun pid ->
      Unix.kill pid Sys.sigkill;
      ignore (Unix.waitpid [] pid))
    (children ())

external forbid : unit -> unit = "tolk_test_forbid_spawn"
