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

(* [runner_for ~given ~rebuild libraries] is the runner of a notebook that
   declares [libraries]: [given] when there is one, quill itself for a notebook
   that declares nothing, and otherwise the one built for the declaration. *)
let runner_for ~given ~rebuild libraries =
  match (given, libraries) with
  | Some exe, _ -> Ok exe
  | None, [] -> Ok Sys.executable_name
  | None, libraries -> Cache.runner ~rebuild libraries

(* [prepare ~runner ~rebuild file] reads and runs the notebook [file]. *)
let prepare ~runner ~rebuild file =
  let ( let* ) = Result.bind in
  let* doc = Notebook.read file in
  let* libraries =
    Declaration.libraries doc
    |> Result.map_error (fun es -> Notebook.Malformed es)
  in
  let* exe =
    runner_for ~given:runner ~rebuild libraries
    |> Result.map_error (fun e ->
        Notebook.Failed (Quill_doc.file doc ^ ": " ^ e))
  in
  Notebook.run ~runner:exe ~libraries doc

let run_file ~runner ~rebuild file =
  let* run = prepare ~runner ~rebuild file in
  let* () = Notebook.write run in
  summary (Notebook.result run);
  exit_ok

let check_file ~runner ~rebuild file =
  let* run = prepare ~runner ~rebuild file in
  match Notebook.diff run with
  | None ->
      let* () = Export.islands (Notebook.result run) in
      exit_ok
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

(* The signals beside SIGINT that stop quill as an interrupt does. Windows has
   no SIGHUP and never generates SIGTERM: its console's Ctrl-C and Ctrl-Break,
   which arrive as SIGINT, are the only stops a process there can catch. *)
let stops = if Sys.win32 then [] else [ Sys.sigterm; Sys.sighup ]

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
  let runner = runner_for ~given:runner ~rebuild:false in
  let* live = Live.start ~runner file in
  let wait = until_quit () in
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

let html_file output file =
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

(* [declarations files] is each notebook of [files] with the libraries it
   declares. *)
let declarations files =
  let ( let* ) = Result.bind in
  let declared acc file =
    let* acc = acc in
    let* doc = Notebook.read file in
    let* libraries =
      Declaration.libraries doc
      |> Result.map_error (fun es -> Notebook.Malformed es)
    in
    Ok ((file, libraries) :: acc)
  in
  List.fold_left declared (Ok []) files |> Result.map List.rev

(* [stanzas ~package ~metas files] are a runner for each distinct declaration of
   [files], named [runner_N] in the order first met, then a rule that checks
   each notebook, in quill itself for one that declares nothing. *)
let stanzas ~package ~metas files =
  let ( let* ) = Result.bind in
  let* declared = declarations files in
  let distinct =
    List.fold_left
      (fun acc (_, libraries) ->
        if libraries = [] || List.mem libraries acc then acc
        else acc @ [ libraries ])
      [] declared
  in
  let named = List.mapi (fun i l -> (l, strf "runner_%d" (i + 1))) distinct in
  let runner (libraries, name) =
    Recipe.runner ~name ~libraries ~tops:(Recipe.tops ?metas libraries)
  in
  let check (file, libraries) =
    Recipe.check ~package ~runner:(List.assoc_opt libraries named) file
  in
  Ok (String.concat "\n" (List.map runner named @ List.map check declared))

let dune_file package metas files =
  match stanzas ~package ~metas files with
  | Ok text ->
      print_string text;
      exit_ok
  | Error e -> report e

let dune_cmd =
  let doc = "Print the dune stanzas that check a package's pages" in
  let man =
    [
      `S Manpage.s_description;
      `P
        "Prints, for the notebooks $(i,FILE)..., a runner for each distinct \
         declaration, named $(b,runner_)$(i,N) in the order first declared, \
         and a rule attached to $(b,runtest) that checks each notebook in its \
         declaration's runner, or in quill itself when it declares nothing. \
         Each runner links the declared libraries and the $(i,LIB)$(b,.top) of \
         each library $(i,LIB) it links, as $(b,quill run) builds it, on \
         $(b,quill.runner.boot). The stanzas are for a $(b,dynamic_include) in \
         a subdirectory of the directory the paths start from, and each check \
         depends on every source file of that directory. Runs no cell.";
    ]
  in
  let package =
    let doc = "Attach each check to the package $(docv)." in
    Arg.(value & opt (some string) None & info [ "package" ] ~docv:"PKG" ~doc)
  in
  let metas =
    let doc =
      "Read the META file of each package $(i,P) from $(docv)/META.$(i,P) when \
       it exists, as dune writes them at the root of a workspace, before the \
       installed ones."
    in
    Arg.(value & opt (some dir) None & info [ "metas" ] ~docv:"DIR" ~doc)
  in
  Cmd.v
    (Cmd.info "dune" ~doc ~man)
    Term.(const dune_file $ package $ metas $ files)

let cmd =
  let doc = "Notebooks that are pages" in
  Cmd.group (Cmd.info "quill" ~doc)
    [ run_cmd; check_cmd; html_cmd; open_cmd; dune_cmd ]

(* Terminated or hung up, quill stops as when interrupted: the run unwinds,
   which kills the runner, and writes nothing. *)
let stop_on signal =
  Sys.set_signal signal (Signal_handle (fun _ -> raise Sys.Break))

let main () =
  Sys.catch_break true;
  List.iter stop_on stops;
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

let open_live ?limits ~runner file =
  Live.start ?limits ~runner:(fun _ -> Ok runner) file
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
