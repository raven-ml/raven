(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let generate ?tops exe object_file root =
  match Quill_runner.interfaces ?tops ~exe ~object_file ~root () with
  | Ok text -> print_string text
  | Error e ->
      prerr_endline ("quill2-interfaces: " ^ e);
      exit 1

let () =
  match Sys.argv with
  | [| _; exe; object_file; root |] -> generate exe object_file root
  | [| _; exe; object_file; root; full; runner |] ->
      generate ~tops:(full, runner) exe object_file root
  | _ ->
      prerr_endline "usage: quill2-interfaces EXE OBJECT ROOT [FULL RUNNER]";
      exit 2
