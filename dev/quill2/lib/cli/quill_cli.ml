(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Cmdliner

let exit_ok = 0
let exit_failed = 1
let exit_malformed = 2
let exit_interrupted = 130

(* [print_report s] prints [s] on its own lines. *)
let print_report s =
  prerr_string s;
  if not (String.ends_with ~suffix:"\n" s) then prerr_newline ()

let report = function
  | Notebook.Malformed errors ->
      List.iter (Format.eprintf "%a@." Quill_doc.pp_error) errors;
      exit_malformed
  | Failed message ->
      print_report message;
      exit_failed

let summary doc =
  let cells = Quill_doc.cells doc in
  let figures =
    List.concat_map (fun (c : Quill_doc.cell) -> c.region.outputs) cells
    |> List.filter (function Quill_doc.Figure _ -> true | Text _ -> false)
  in
  let plural n word = Printf.sprintf "%d %s%s" n word (if n = 1 then "" else "s") in
  Printf.printf "quill: %s: %s, %s\n%!" (Quill_doc.file doc)
    (plural (List.length cells) "cell") (plural (List.length figures) "figure")

let ( let* ) r f = match r with Ok v -> f v | Error e -> report e

let run_file file =
  let* doc = Notebook.read file in
  let* run = Notebook.run doc in
  let* () = Notebook.write run in
  summary (Notebook.result run);
  exit_ok

let check_file file =
  let* doc = Notebook.read file in
  let* run = Notebook.run doc in
  match Notebook.diff run with
  | None -> exit_ok
  | Some diff ->
      print_report diff;
      exit_failed

(* Each file runs on its own; the exit code is the worst of theirs. *)
let each f files =
  match List.fold_left (fun code file -> max code (f file)) exit_ok files with
  | code -> code
  | exception Sys.Break -> exit_interrupted

let files = Arg.(non_empty & pos_all file [] & info [] ~docv:"FILE")

let run_cmd =
  let doc = "Run notebooks and store their outputs" in
  Cmd.v (Cmd.info "run" ~doc) Term.(const (each run_file) $ files)

let check_cmd =
  let doc = "Run notebooks and check that their stored outputs are what they print" in
  Cmd.v (Cmd.info "check" ~doc) Term.(const (each check_file) $ files)

let cmd =
  let doc = "Notebooks that are pages" in
  Cmd.group (Cmd.info "quill" ~doc) [ run_cmd; check_cmd ]

let main ~interfaces ~printers () =
  match Sys.argv with
  | [| _; arg; dir |] when arg = Child.child_argument ->
      Child.serve ~dir ~interfaces ~printers ()
  | _ -> (
      Sys.catch_break true;
      match Cmd.eval_value' cmd with
      | `Ok code -> exit code
      | `Exit code when code = Cmd.Exit.cli_error -> exit exit_malformed
      | `Exit code -> exit code)
