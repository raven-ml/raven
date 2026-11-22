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
  let plural n word =
    Printf.sprintf "%d %s%s" n word (if n = 1 then "" else "s")
  in
  Printf.printf "quill: %s: %s, %s\n%!" (Quill_doc.file doc)
    (plural (List.length cells) "cell")
    (plural (List.length figures) "figure")

let ( let* ) r f = match r with Ok v -> f v | Error e -> report e

(* [runner_for ~given ~rebuild doc libraries] is the runner of [doc], which
   declares [libraries]: [given] when there is one, quill itself for a notebook
   that declares nothing, and otherwise the one built for the declaration. *)
let runner_for ~given ~rebuild doc libraries =
  match (given, libraries) with
  | Some exe, _ -> Ok exe
  | None, [] -> Ok Sys.executable_name
  | None, libraries ->
      Cache.runner ~rebuild libraries
      |> Result.map_error (fun e ->
          Notebook.Failed (Quill_doc.file doc ^ ": " ^ e))

(* [prepare ~runner ~rebuild file] reads and runs the notebook [file]. *)
let prepare ~runner ~rebuild file =
  let ( let* ) = Result.bind in
  let* doc = Notebook.read file in
  let* libraries =
    Declaration.libraries doc
    |> Result.map_error (fun es -> Notebook.Malformed es)
  in
  let* exe = runner_for ~given:runner ~rebuild doc libraries in
  Notebook.run ~runner:exe ~libraries doc

let run_file ~runner ~rebuild file =
  let* run = prepare ~runner ~rebuild file in
  let* () = Notebook.write run in
  summary (Notebook.result run);
  exit_ok

let check_file ~runner ~rebuild file =
  let* run = prepare ~runner ~rebuild file in
  match Notebook.diff run with
  | None -> exit_ok
  | Some diff ->
      print_report diff;
      exit_failed

(* Each file runs on its own; the exit code is the worst of theirs. *)
let each f runner rebuild files =
  match
    List.fold_left
      (fun code file -> max code (f ~runner ~rebuild file))
      exit_ok files
  with
  | code -> code
  | exception Sys.Break -> exit_interrupted

let files = Arg.(non_empty & pos_all file [] & info [] ~docv:"FILE")

let runner_arg =
  let doc =
    "Run the cells in the runner $(docv), and build none. $(docv) must link \
     exactly the libraries the notebook declares."
  in
  Arg.(value & opt (some string) None & info [ "runner" ] ~docv:"EXE" ~doc)

let rebuild =
  let doc =
    "Remove the runner built for the notebook's declaration, and build it anew."
  in
  Arg.(value & flag & info [ "rebuild" ] ~doc)

let notebooks f =
  let choose runner rebuild files =
    match (runner, rebuild) with
    | Some _, true ->
        `Error
          ( true,
            "--rebuild builds a runner and --runner names one: give one of them"
          )
    | _ -> `Ok (each f runner rebuild files)
  in
  Term.(ret (const choose $ runner_arg $ rebuild $ files))

let run_cmd =
  let doc = "Run notebooks and store their outputs" in
  Cmd.v (Cmd.info "run" ~doc) (notebooks run_file)

let check_cmd =
  let doc =
    "Run notebooks and check that their stored outputs are what they print"
  in
  Cmd.v (Cmd.info "check" ~doc) (notebooks check_file)

let cmd =
  let doc = "Notebooks that are pages" in
  Cmd.group (Cmd.info "quill" ~doc) [ run_cmd; check_cmd ]

(* Terminated or hung up, quill stops as when interrupted: the run unwinds,
   which kills the runner, and writes nothing. *)
let stop_on signal =
  Sys.set_signal signal (Signal_handle (fun _ -> raise Sys.Break))

let main () =
  Sys.catch_break true;
  stop_on Sys.sigterm;
  stop_on Sys.sighup;
  match Cmd.eval_value' cmd with
  | `Ok code -> exit code
  | `Exit code when code = Cmd.Exit.cli_error -> exit exit_malformed
  | `Exit code -> exit code

let declaration = Declaration.libraries
let is_ppx name = Option.map Meta.is_ppx (Meta.find name)
let locks = Cache.locks
