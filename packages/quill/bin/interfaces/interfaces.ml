(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let usage =
  "usage: quill-interfaces EXE OBJECT ROOT [FULL]\n\
  \       quill-interfaces --c EXE OBJECT ROOT FULL [LIB…]\n\
  \       quill-interfaces --deps OBJECT ROOT"

let print = function
  | Ok text -> print_string text
  | Error e ->
      prerr_endline ("quill-interfaces: " ^ e);
      exit 1

let () =
  match Array.to_list Sys.argv with
  | [ _; "--deps"; object_file; root ] ->
      print_string (Quill_runner.interfaces_deps ~object_file ~root ())
  | [ _; exe; object_file; root ] ->
      print (Quill_runner.interfaces ~exe ~object_file ~root ())
  | [ _; exe; object_file; root; full ] ->
      print (Quill_runner.interfaces ~tops:full ~exe ~object_file ~root ())
  | _ :: "--c" :: exe :: object_file :: root :: full :: libraries ->
      print
        (Quill_runner.interfaces_c ~tops:full ~libraries ~exe ~object_file ~root
           ())
  | _ ->
      prerr_endline usage;
      exit 2
