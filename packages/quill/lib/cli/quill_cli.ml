(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Cmdliner

let exit_ok = 0
let exit_failed = 1
let exit_malformed = 2
let exit_interrupted = 130
let strf = Printf.sprintf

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
    |> List.filter (function
      | Quill_doc.Figure _ -> true
      | Text _ | Data _ -> false)
  in
  let plural n word =
    Printf.sprintf "%d %s%s" n word (if n = 1 then "" else "s")
  in
  Printf.printf "quill: %s: %s, %s\n%!" (Quill_doc.file doc)
    (plural (List.length cells) "cell")
    (plural (List.length figures) "figure")

let ( let* ) r f = match r with Ok v -> f v | Error e -> report e

(* Stops *)

(* The signals beside SIGINT that stop quill as an interrupt does. Windows has
   no SIGHUP and never generates SIGTERM: its console's Ctrl-C and Ctrl-Break,
   which arrive as SIGINT, are the only stops a process there can catch. *)
let stops = if Sys.win32 then [] else [ Sys.sigterm; Sys.sighup ]

(* No handler raises. An exception raised where a signal lands could come
   between the start of a process and the code that stops it, or in the middle
   of stopping one. A run's waits call [check] instead, which raises [Sys.Break]
   once a stop arrived. *)
let stopped = Atomic.make false
let check () = if Atomic.get stopped then raise Sys.Break

let stop_runs () =
  let stop = Sys.Signal_handle (fun _ -> Atomic.set stopped true) in
  List.iter (fun s -> Sys.set_signal s stop) (Sys.sigint :: stops)

(* [quill html] starts no process, so a stop may raise where it lands: the files
   it writes remove their temporary files as the exception passes. *)
let raise_stops () =
  let stop = Sys.Signal_handle (fun _ -> raise Sys.Break) in
  List.iter (fun s -> Sys.set_signal s stop) (Sys.sigint :: stops)

(* Runs *)

(* [runner_for ~given ~rebuild ~check libraries] is the runner of a notebook
   that declares [libraries]: [given] when there is one, quill itself for a
   notebook that declares nothing, and otherwise the one built for the
   declaration. *)
let runner_for ~given ~rebuild ~check libraries =
  match (given, libraries) with
  | Some exe, _ -> Ok exe
  | None, [] -> Ok Sys.executable_name
  | None, libraries -> Cache.runner ~check ~rebuild libraries

(* [prepare ~runner ~rebuild file] reads and runs the notebook [file]. *)
let prepare ~runner ~rebuild file =
  let ( let* ) = Result.bind in
  let* doc = Notebook.read file in
  let* libraries =
    Declaration.libraries doc
    |> Result.map_error (fun es -> Notebook.Malformed es)
  in
  let* exe =
    runner_for ~given:runner ~rebuild ~check libraries
    |> Result.map_error (fun e ->
        Notebook.Failed (Quill_doc.file doc ^ ": " ^ e))
  in
  Notebook.run ~check ~runner:exe ~libraries doc

let store_file ~runner ~rebuild file =
  let ( let* ) = Result.bind in
  let* run = prepare ~runner ~rebuild file in
  check ();
  let* () = Notebook.write run in
  Ok (Notebook.result run)

let run_file ~runner ~rebuild file =
  let* doc = store_file ~runner ~rebuild file in
  summary doc;
  exit_ok

let check_file ~runner ~rebuild file =
  let* run = prepare ~runner ~rebuild file in
  check ();
  match Notebook.diff run with
  | None ->
      let* () = Export.islands (Notebook.result run) in
      exit_ok
  | Some diff ->
      print_report diff;
      exit_failed

(* Each file runs on its own; the exit code is the worst of theirs. A stop is
   checked again before a notebook is written or reported, and once all are
   done. *)
let each f runner rebuild files =
  stop_runs ();
  let file code file =
    check ();
    max code (f ~runner ~rebuild file)
  in
  match
    let code = List.fold_left file exit_ok files in
    check ();
    code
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

(* [until_quit ()] waits until quill is interrupted, terminated or hung up. The
   handlers only write to a pipe, so whichever thread runs them stops nothing
   but this wait. No thread blocks the signals: a runner inherits the mask of
   the thread that starts it, and must take SIGINT. *)
let until_quit () =
  let r, w = Child.creating (Unix.pipe ~cloexec:true) in
  let quit =
    Sys.Signal_handle (fun _ -> ignore (Unix.write_substring w "x" 0 1))
  in
  List.iter (fun s -> Sys.set_signal s quit) (Sys.sigint :: stops);
  fun () ->
    let b = Bytes.create 1 in
    let rec wait () =
      match Unix.read r b 0 1 with
      | _ -> ()
      | exception Unix.Unix_error (EINTR, _, _) -> wait ()
    in
    wait ()

let open_file runner file =
  let runner ~check = runner_for ~given:runner ~rebuild:false ~check in
  let wait = until_quit () in
  let* live = Live.start ~runner file in
  print_endline ("quill: " ^ Live.url live);
  wait ();
  Live.close live;
  exit_interrupted

let open_cmd =
  let doc = "Serve a notebook's live page" in
  let man =
    [
      `S Manpage.s_description;
      `P
        "Prints the address of the page, on 127.0.0.1, and serves it until \
         interrupted. Nothing runs until the page runs to a cell, or runs \
         every cell; then saving the notebook runs again to the last cell the \
         page ran, from its first changed cell. A cell's code edits in the \
         page, which writes it to the notebook when it loses the focus; \
         outputs in the file are written only by $(b,quill run). Outputs a run \
         of the file would not store are marked. Press ? in the page for its \
         keys.";
    ]
  in
  let file = Arg.(required & pos 0 (some file) None & info [] ~docv:"FILE") in
  Cmd.v (Cmd.info "open" ~doc ~man) Term.(const open_file $ runner_arg $ file)

let err_site = "is a book's index: name the site's directory with -o DIR"

let html output file =
  let* doc = Notebook.read file in
  match output with
  | Some dir ->
      let* pages = Export.site ~dir doc in
      Printf.printf "quill: wrote %s: %d pages\n%!" dir pages;
      exit_ok
  | None when Quill_html.is_index doc ->
      report (Failed (strf "%s %s" file err_site))
  | None ->
      let* path = Export.page doc in
      Printf.printf "quill: wrote %s\n%!" path;
      exit_ok

let html_file output file =
  raise_stops ();
  match html output file with
  | code -> code
  | exception Sys.Break -> exit_interrupted

let html_cmd =
  let doc = "Write a notebook's page, or a book's site" in
  let man =
    [
      `S Manpage.s_description;
      `P
        "Of a notebook $(i,NAME).md, writes $(i,NAME).html beside it: one file \
         that reads complete with no network, its Source link holding the \
         notebook. Of a book's index, writes a site into the directory $(b,-o) \
         names: a page per chapter beside a copy of its notebook, the files \
         they show and link to, quill's stylesheet and fonts under _quill/, \
         and book.html, the whole book on one page.";
      `P
        "Runs no cell. Refuses a notebook whose cells or outputs changed since \
         its last run, a figure whose bytes do not match its name, and a link \
         to a file that is missing or lies outside the notebook's directory.";
    ]
  in
  let file = Arg.(required & pos 0 (some file) None & info [] ~docv:"FILE") in
  let output =
    let doc =
      "Read $(i,FILE) as a book's index, and write the book's site into the \
       directory $(docv)."
    in
    Arg.(
      value & opt (some string) None & info [ "o"; "output" ] ~docv:"DIR" ~doc)
  in
  Cmd.v (Cmd.info "html" ~doc ~man) Term.(const html_file $ output $ file)

let cmd =
  let doc = "Notebooks that are pages" in
  Cmd.group (Cmd.info "quill" ~doc) [ run_cmd; check_cmd; html_cmd; open_cmd ]

let main () =
  match Cmd.eval_value' cmd with
  | `Ok code -> exit code
  | `Exit code when code = Cmd.Exit.cli_error -> exit exit_malformed
  | `Exit code -> exit code

let declaration = Declaration.libraries

type live = Live.t

type limits = Live.limits = {
  line : int;
  fields : int;
  body : int;
  head : float;
  send : float;
  send_buffer : int option;
  connections : int;
  idle : float;
}

let error_text = function
  | Notebook.Failed e -> e
  | Malformed es ->
      String.concat "\n" (List.map (Format.asprintf "%a" Quill_doc.pp_error) es)

let store ~runner file =
  store_file ~runner:(Some runner) ~rebuild:false file
  |> Result.map ignore
  |> Result.map_error error_text

let open_live ?limits ~runner file =
  Live.start ?limits ~runner:(fun ~check:_ _ -> Ok runner) file
  |> Result.map_error error_text

let export_page file =
  Result.bind (Notebook.read file) Export.page |> Result.map_error error_text

let export_site ~dir file =
  Result.bind (Notebook.read file) (Export.site ~dir)
  |> Result.map_error error_text

let live_url = Live.url
let settle = Live.settle
let close_live = Live.close
let connections = Live.connections
let await_connections = Live.await_connections
let before_cell = Session.before_cell
let after_cell = Session.after_cell
let writing = Notebook.writing
let is_ppx name = Option.map Meta.is_ppx (Meta.find name)
let tops = Cache.tops
let locks = Cache.locks
