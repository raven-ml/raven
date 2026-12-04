(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let file = "nb.md"
let cell source = "```ocaml {.run}\n" ^ source ^ "```\n"
let notebook cells = String.concat "\n" (List.map cell cells)

let requires names =
  String.concat "" (List.map (Printf.sprintf "#require %S\n") names)

let parse s =
  match Quill_doc.of_string ~file s with
  | Ok t -> t
  | Error es ->
      failf "%S does not parse:@\n%a" s
        (Format.pp_print_list Quill_doc.pp_error)
        es

let declaration cells = Quill_cli.declaration (parse (notebook cells))

(* An error as its location and message. *)
let error_view (e : Quill_doc.error) =
  ((e.loc.first_line, e.loc.first, e.loc.last), e.message)

let errors = list (pair (triple int int int) string)
let pp_errors = Format.pp_print_list Quill_doc.pp_error
let declared cells = require_ok ~pp:pp_errors (declaration cells)
let rejected cells = List.map error_view (require_error (declaration cells))

let misplaced =
  "#require is not at the start of the first cell: move it to the first cell, \
   before any other phrase"

let malformed =
  "#require takes one findlib name in a string, as in #require \"nx\""

(* Generators *)

let component =
  let char =
    Gen.frequency
      [
        (6, Gen.char_range 'a' 'z');
        (2, Gen.char_range '0' '9');
        (1, Gen.of_list [ '_'; '-'; 'A' ]);
      ]
  in
  Gen.string_of ~size:(Gen.int_range 1 6) char

let name =
  Gen.frequency
    [
      (2, Gen.of_list ~pp:Format.pp_print_string [ "nx"; "nx.io"; "cmarkit" ]);
      ( 3,
        Gen.map (String.concat ".")
          (Gen.list ~size:(Gen.int_range 1 3) component) );
    ]
  |> Gen.with_pp Format.pp_print_string

let names = Gen.list ~size:(Gen.int_range 0 6) name

let has_duplicate l =
  List.length (List.sort_uniq String.compare l) < List.length l

(* Laws *)

let declares_sorted_set =
  prop
    "the first cell's leading #require directives declare their names, sorted, \
     once each"
    names (fun names ->
      cover "no name" (names = []);
      cover "a repeated name" (has_duplicate names);
      equal (list string)
        (List.sort_uniq String.compare names)
        (declared [ requires names ^ "let x = 1\n"; "let y = x\n" ]))

let later_cell_rejected =
  prop "a #require in a later cell is an error at that directive"
    Gen.(triple names name (int_range 1 3))
    (fun (names, lib, k) ->
      let cells =
        List.init (k + 1) (fun i ->
            if i = 0 then requires names else "let x = 1\n")
      in
      let cells =
        List.mapi
          (fun i c ->
            if i = k then Printf.sprintf "#require %S\n" lib ^ c else c)
          cells
      in
      let line =
        (List.nth (Quill_doc.cells (parse (notebook cells))) k).loc.first_line
        + 1
      in
      let directive = String.length (Printf.sprintf "#require %S" lib) in
      equal errors [ ((line, 0, directive), misplaced) ] (rejected cells))

(* Cases *)

let after_a_phrase () =
  equal errors
    [ ((4, 0, 18), misplaced) ]
    (rejected [ "#require \"nx\"\nlet x = 1;;\n#require \"cmarkit\"\n" ])

let malformed_cases =
  cases
    "a #require whose argument is not one findlib name in a string is an error"
    ~id:Fun.id
    [
      "#require nx";
      "#require \"a b\"";
      "#require \"\"";
      "#require \"a..b\"";
      "#require \".a\"";
      "#require \"a/b\"";
      "#require 1";
      "#require";
    ] (fun directive ->
      equal errors
        [ ((2, 0, String.length directive), malformed) ]
        (rejected [ directive ^ "\n" ]))

(* What a reader takes for the declaration: directives with the phrases'
   separators and the comments a reader skips between them. *)
let layout_cases =
  cases "directives separated by ;;, comments or docstrings declare their names"
    ~id:fst
    [
      ("two directives on one line", "#require \"nx\";; #require \"cmarkit\"\n");
      ( "a comment after a directive",
        "#require \"nx\" (* c *)\n#require \"cmarkit\"\n" );
      ( "a docstring before",
        "(** Setup. *)\n#require \"nx\"\n#require \"cmarkit\"\n" );
      ( "a floating docstring before",
        "(** Setup. *)\n\n#require \"nx\"\n#require \"cmarkit\"\n" );
      ( "a docstring between",
        "#require \"nx\"\n\n(** Setup. *)\n\n#require \"cmarkit\"\n" );
    ]
    (fun (_, source) ->
      equal (list string) [ "cmarkit"; "nx" ]
        (declared [ source ^ "let x = 1\n" ]))

let declaration =
  group "declaration"
    [
      declares_sorted_set;
      later_cell_rejected;
      test "a #require after another phrase of the first cell is an error"
        after_a_phrase;
      malformed_cases;
      layout_cases;
      test "a notebook without cells declares nothing" (fun () ->
          equal (list string) []
            (require_ok ~pp:pp_errors
               (Quill_cli.declaration (parse "# Title\n"))));
      test "a first cell that does not parse declares nothing" (fun () ->
          equal (list string) [] (declared [ "#require \"nx\"\nlet x =\n" ]));
      test "a #require in a listing declares nothing" (fun () ->
          equal (list string) []
            (require_ok ~pp:pp_errors
               (Quill_cli.declaration
                  (parse
                     ("```ocaml\n#require \"nx\"\n```\n\n" ^ cell "let x = 1\n")))));
    ]

(* META files *)

(* A META file as dune writes it: comments, predicates, fields over several
   lines, [+=], and subpackages, nested. *)
let meta =
  {|version = "1.0"
description = ""
requires = "pkg.base
            unix"
archive(byte) = "pkg.cma"
archive(native) = "pkg.cmxa"
package "base" (
  directory = "base"
  requires = ""
  archive(byte) = "base.cma"
)
package "rewriter" (
  directory = "rewriter"
  requires(ppx_driver) = "ppxlib
                          ppxlib.ast"
  archive(ppx_driver,byte) = "rewriter.cma"
  # This is what dune uses to find out the runtime dependencies of
  # a preprocessor
  ppx_runtime_deps = "pkg.base"
  # This line makes things transparent for people mixing preprocessors
  # and normal dependencies
  requires(-ppx_driver) = "pkg.base"
  ppx(-ppx_driver,-custom_ppx) = "./ppx.exe --as-ppx"
  library_kind = "ppx_rewriter"
)
package "deriver" (
  directory = "deriver"
  requires(ppx_driver) = "ppxlib"
  requires(ppx_driver) += "pkg.base"
  library_kind = "ppx_deriver"
)
package "nested" (
  directory = "nested"
  requires = "pkg.base"
  requires += "unix"
  package "inner" (
    directory = "inner"
    library_kind = "ppx_rewriter"
  )
)
|}

let meta_cases =
  cases "a library's META says whether it is a preprocessor" ~id:fst
    [
      ("pkg", Some false);
      ("pkg.base", Some false);
      ("pkg.rewriter", Some true);
      ("pkg.deriver", Some true);
      ("pkg.nested", Some false);
      ("pkg.nested.inner", Some true);
      ("pkg.missing", None);
      ("pkg.base.missing", None);
      ("other", None);
    ]
    (fun (name, expected) ->
      let dir = temp_dir () in
      Sys.mkdir (Filename.concat dir "pkg") 0o755;
      Out_channel.with_open_bin
        (Filename.concat (Filename.concat dir "pkg") "META")
        (fun oc -> output_string oc meta);
      setenv "OCAMLPATH" (Some dir);
      equal (option bool) expected (Quill_cli.is_ppx name))

(* Libraries a requires, directly or not: b and c, and a again through e. d is
   required only under a predicate, and its top is not linked. *)
let required =
  [
    ("a", {|requires = "b e"|});
    ("b", {|requires = "c unix"
package "top" ( requires = "b" )|});
    ("c", {|requires(ppx_driver) = "d"
package "top" ( )|});
    ("d", {|package "top" ( )|});
    ("e", {|requires = "a"|});
  ]

let top_cases =
  cases "a runner links the .top of each library its declaration requires"
    ~id:(fun (declared, _) -> String.concat ", " declared)
    [
      ([ "a" ], [ "b.top"; "c.top" ]);
      ([ "a"; "c.top" ], [ "b.top" ]);
      ([ "b.top" ], [ "c.top" ]);
      ([ "c" ], [ "c.top" ]);
      ([ "d" ], [ "d.top" ]);
      ([ "missing" ], []);
    ]
    (fun (declared, expected) ->
      let dir = temp_dir () in
      List.iter
        (fun (name, meta) ->
          Sys.mkdir (Filename.concat dir name) 0o755;
          Out_channel.with_open_bin
            (Filename.concat (Filename.concat dir name) "META")
            (fun oc -> output_string oc meta))
        required;
      setenv "OCAMLPATH" (Some dir);
      equal (list string) expected (Quill_cli.tops declared))

let metas = group "META" [ meta_cases; top_cases ]

(* Lock files. The descriptor opens with [O_SHARE_DELETE], as a lock file's
   does: Windows removes or renames no file open without it. Windows refuses a
   rename over a file held open even then, so there the file is replaced by
   another made at its path. *)

let replace path =
  let other = path ^ ".new" in
  Out_channel.with_open_bin other ignore;
  Sys.rename other path

let remake path =
  Sys.remove path;
  Out_channel.with_open_bin path ignore

let lock_cases =
  cases "a descriptor locks its file while the path names that file" ~id:fst
    [
      ("the same file", (ignore, true));
      ("the file removed", (Sys.remove, false));
      ("the file replaced", ((if Sys.win32 then remake else replace), false));
      ( "the file renamed away",
        ((fun path -> Sys.rename path (path ^ ".old")), false) );
    ]
    (fun (_, (change, expected)) ->
      let path = Filename.concat (temp_dir ()) "lock" in
      let fd =
        Unix.openfile path [ O_RDWR; O_CREAT; O_CLOEXEC; O_SHARE_DELETE ] 0o644
      in
      Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
      change path;
      equal bool expected (Quill_cli.locks fd path))

let locks = group "lock files" [ lock_cases ]

(* Descriptors. [inherited ()] is the descriptors above 2 that a process started
   now holds, as a shell that looks for each of the caller's says. *)
let inherited () =
  let top =
    Sys.readdir "/dev/fd" |> Array.to_list
    |> List.filter_map int_of_string_opt
    |> List.fold_left max 2
  in
  let script =
    Printf.sprintf
      "n=3; while [ $n -le %d ]; do [ -e /dev/fd/$n ] && echo $n; n=$((n + \
       1)); done"
      top
  in
  let ic = Unix.open_process_args_in "/bin/sh" [| "/bin/sh"; "-c"; script |] in
  let out = In_channel.input_all ic in
  match Unix.close_process_in ic with
  | WEXITED 0 ->
      List.filter_map int_of_string_opt (String.split_on_char '\n' out)
  | _ -> failf "the shell that looks for descriptors failed: %s" out

(* [leaked f] is the descriptors that a process started by the [probe] [f] calls
   holds, and one started before [f] did not. *)
let leaked f =
  if Sys.win32 then skip ~reason:"no /dev/fd" ();
  let before = inherited () in
  f (fun () -> List.filter (fun n -> not (List.mem n before)) (inherited ()))

let probe_sees =
  test "A process holds an inheritable descriptor open when it starts"
  @@ fun () ->
  let found =
    leaked @@ fun probe ->
    let d = Unix.dup ~cloexec:false Unix.stdin in
    Fun.protect ~finally:(fun () -> Unix.close d) probe
  in
  equal ~msg:"descriptors" int 1 (List.length found)

let channels =
  cases "A file quill opens stays out of the processes started meanwhile"
    ~id:fst
    [
      ( "read by the standard library",
        fun path probe -> In_channel.with_open_bin path (fun _ -> probe ()) );
      ( "written by the standard library",
        fun path probe -> Out_channel.with_open_bin path (fun _ -> probe ()) );
      ( "opened by open_in",
        fun path probe ->
          let ic = open_in_bin path in
          Fun.protect ~finally:(fun () -> close_in ic) probe );
      ( "opened by open_out",
        fun path probe ->
          let oc = open_out_bin path in
          Fun.protect ~finally:(fun () -> close_out oc) probe );
    ]
    (fun (_, opened) ->
      let path = Filename.concat (temp_dir ()) "f" in
      Out_channel.with_open_bin path (fun oc -> output_string oc "x");
      equal (list int) [] (leaked (opened path)))

let descriptors = group "descriptors" [ probe_sees; channels ]

(* Shutdown. Done with a runner, quill closes its requests, waits [grace]
   seconds for it to exit, and then kills it; told to stop, it kills it at once.
   A notebook that declares no library runs in quill itself. *)

let quill = Filename.concat (Sys.getcwd ()) "../../bin/quill/main.bc.exe"
let grace = 2.

(* Code for a cell that writes the runner's pid to the file [pid] of the
   notebook's directory: the shell [Sys.command] starts is the runner's
   child. *)
let write_pid =
  "ignore (Sys.command \"echo $PPID > pid.tmp && mv pid.tmp pid\")"

(* [start source] starts [quill run] on a notebook of the one cell [source] in a
   fresh directory, and is that directory and quill's pid. *)
let start source =
  let dir = temp_dir () in
  let nb = Filename.concat dir file in
  Out_channel.with_open_bin nb (fun oc ->
      output_string oc (notebook [ source ]));
  let pid =
    Unix.create_process quill [| quill; "run"; nb |] Unix.stdin Unix.stderr
      Unix.stderr
  in
  (dir, pid)

(* [quill_run source] runs [quill run] as [start] does, and is the directory,
   the exit status and the seconds the run took. *)
let quill_run source =
  let started = Unix.gettimeofday () in
  let dir, pid = start source in
  let _, status = Unix.waitpid [] pid in
  (dir, status, Unix.gettimeofday () -. started)

(* [runner dir] is the pid a cell wrote with [write_pid], once written. *)
let rec runner dir =
  let path = Filename.concat dir "pid" in
  if Sys.file_exists path then
    int_of_string
      (String.trim (In_channel.with_open_bin path In_channel.input_all))
  else (
    Unix.sleepf 0.01;
    runner dir)

(* [gone pid] is [true] when no process has the pid [pid]. *)
let gone pid =
  match Unix.kill pid 0 with
  | () -> false
  | exception Unix.Unix_error (ESRCH, _, _) -> true

(* Windows's [Unix.kill] sends only SIGKILL, which ends a process without its
   handlers: there the one stop quill takes is the console's Ctrl-C, which a
   test cannot send. *)
let posix () =
  if Sys.win32 then skip ~reason:"Windows sends no signal but SIGKILL" ()

let status =
  Testable.make
    ~pp:(fun ppf -> function
      | Unix.WEXITED n -> Format.fprintf ppf "exited %d" n
      | WSIGNALED s -> Format.fprintf ppf "killed by signal %d" s
      | WSTOPPED s -> Format.fprintf ppf "stopped by signal %d" s)
    ~equal:( = )

(* quill's exit code when told to stop. *)
let interrupted = 130

let at_exit_runs =
  test "A runner's at_exit functions run when quill is done with it"
  @@ fun () ->
  let dir, ended, _ =
    quill_run
      "let () = at_exit (fun () -> Out_channel.with_open_bin \"exited\" ignore)\n"
  in
  equal status (WEXITED 0) ended;
  equal ~msg:"exited exists" bool true
    (Sys.file_exists (Filename.concat dir "exited"))

(* A runner that loops in its at_exit function. *)
let stuck =
  "let () = at_exit (fun () -> " ^ write_pid ^ "; while true do () done)\n"

let stuck_killed =
  test "A runner that does not exit is killed after the grace period"
  @@ fun () ->
  let dir, ended, took = quill_run stuck in
  equal status (WEXITED 0) ended;
  (* quill exits once it reaped the runner it killed. Only POSIX can look for
     the runner from outside: Windows has no signal 0, and its shell no $PPID
     for the cell to write. *)
  if not Sys.win32 then
    equal ~msg:"the runner is gone" bool true (gone (runner dir));
  (* The run starts quill twice, as itself and as the runner, beside the grace
     period. *)
  less float_exact ~than:(grace +. 10.) took

(* A terminal's Ctrl-C reaches quill and the runner, whose cell may ignore
   it. *)
let stopped_at_once =
  cases "A runner is killed at once when quill is told to stop" ~id:fst
    [
      ("interrupted", [ `Quill Sys.sigint; `Runner Sys.sigint ]);
      ("terminated", [ `Quill Sys.sigterm ]);
      ("hung up", [ `Quill Sys.sighup ]);
    ]
  @@ fun (_, signals) ->
  posix ();
  let dir, pid =
    start
      ("let () = Sys.set_signal Sys.sigint Signal_ignore; " ^ write_pid
     ^ "; while true do () done\n")
  in
  let r = runner dir in
  let signalled = Unix.gettimeofday () in
  List.iter
    (function `Quill s -> Unix.kill pid s | `Runner s -> Unix.kill r s)
    signals;
  let _, ended = Unix.waitpid [] pid in
  let took = Unix.gettimeofday () -. signalled in
  equal status (WEXITED interrupted) ended;
  equal ~msg:"the runner is gone" bool true (gone r);
  less float_exact ~than:grace took

let stopped_in_grace =
  test "A runner is killed when quill is told to stop in the grace period"
  @@ fun () ->
  posix ();
  let dir, pid = start stuck in
  (* The pid is written once the runner exits, in the grace period. *)
  let r = runner dir in
  Unix.kill pid Sys.sigterm;
  let _, ended = Unix.waitpid [] pid in
  equal status (WEXITED interrupted) ended;
  equal ~msg:"the runner is gone" bool true (gone r)

let shutdown =
  group "shutdown"
    [ at_exit_runs; stuck_killed; stopped_at_once; stopped_in_grace ]

(* Export *)

let rec mkdir_p dir =
  if not (Sys.file_exists dir) then begin
    mkdir_p (Filename.dirname dir);
    Sys.mkdir dir 0o755
  end

(* [tree files] is a new directory holding [files], each a path and its
   bytes. *)
let tree files =
  let dir = temp_dir () in
  List.iter
    (fun (path, bytes) ->
      let path = Filename.concat dir path in
      mkdir_p (Filename.dirname path);
      Out_channel.with_open_bin path (fun oc -> output_string oc bytes))
    files;
  dir

let read_file path = In_channel.with_open_bin path In_channel.input_all

let site_error =
  require_error ~pp:(fun ppf n -> Format.fprintf ppf "%d pages" n)

let page_error = require_error ~pp:Format.pp_print_string

let index chapters =
  "# B\n\n"
  ^ String.concat ""
      (List.mapi
         (fun i c -> Printf.sprintf "%d. [C%d](%s)\n" (i + 1) i c)
         chapters)

let climbs =
  test "refuses a file a book's page reaches above the book's directory"
  @@ fun () ->
  let dir =
    tree
      [
        ("book/index.md", index [ "one.md" ]);
        ("book/one.md", "# One\n\n[data](../book/data.csv)\n");
        ("book/data.csv", "1\n");
      ]
  in
  let out = Filename.concat dir "site/inner" in
  let e =
    site_error
      (Quill_cli.export_site ~dir:out (Filename.concat dir "book/index.md"))
  in
  contains ~sub:"../book/data.csv leads outside the book's directory" e;
  equal bool false (Sys.file_exists (Filename.concat dir "site"))

let climbs_back =
  test "copies a file a page reaches through .. inside the book" @@ fun () ->
  let dir =
    tree
      [
        ("book/index.md", index [ "bk/one.md" ]);
        ("book/bk/one.md", "# One\n\n[data](../bk/data.csv)\n");
        ("book/bk/data.csv", "1\n");
      ]
  in
  let out = Filename.concat dir "site" in
  let n =
    require_ok ~pp:Format.pp_print_string
      (Quill_cli.export_site ~dir:out (Filename.concat dir "book/index.md"))
  in
  equal int 3 n;
  equal string "1\n" (read_file (Filename.concat out "bk/data.csv"));
  contains ~sub:"href=\"../bk/data.csv\""
    (read_file (Filename.concat out "bk/one.html"));
  contains ~sub:"href=\"bk/data.csv\""
    (read_file (Filename.concat out "book.html"));
  let index = read_file (Filename.concat out "index.html") in
  contains ~sub:"href=\"_quill/quill.css\"" index;
  contains ~sub:"href=\"book.html\"" index

let collides =
  cases "refuses a linked file at the path of a page" ~id:fst
    [
      ("a chapter's page", ("two.html", "two.html"));
      ("the index's page", ("index.html", "index.html"));
      ("the book's one page", ("book.html", "book.html"));
    ]
    (fun (_, (link, page)) ->
      let dir =
        tree
          [
            ("book/index.md", index [ "one.md"; "two.md" ]);
            ("book/one.md", Printf.sprintf "# One\n\n[x](%s)\n" link);
            ("book/two.md", "# Two\n");
            ("book/" ^ link, "<p>mine</p>\n");
          ]
      in
      let out = Filename.concat dir "site" in
      let e =
        site_error
          (Quill_cli.export_site ~dir:out (Filename.concat dir "book/index.md"))
      in
      contains ~sub:page e;
      equal bool false (Sys.file_exists out))

let missing =
  cases "names the file a page refers to and cannot read" ~id:fst
    [
      ("a missing file", ("[x](gone.csv)", "gone.csv does not exist"));
      ( "a file outside",
        ("[x](../out.csv)", "../out.csv leads outside the notebook's directory")
      );
      ("a directory", ("[x](sub)", "sub is not a regular file"));
      ( "a figure not written",
        ( "```ocaml {.run}\nx\n```\n\n![x](nb.figures/" ^ String.make 32 'a'
          ^ ".svg)",
          "nb.figures/" ^ String.make 32 'a'
          ^ ".svg does not exist; quill run writes the notebook's figures" ) );
    ]
    (fun (_, (md, message)) ->
      (* Stamped, so that only the file is wrong. *)
      let doc = parse ("# N\n\n" ^ md ^ "\n") in
      let regions =
        List.map (fun (c : Quill_doc.cell) -> c.region) (Quill_doc.cells doc)
      in
      let md = Quill_doc.to_string (Quill_doc.with_regions doc regions) in
      let dir = tree [ ("out.csv", "1\n"); ("nb/nb.md", md) ] in
      Sys.mkdir (Filename.concat dir "nb/sub") 0o755;
      let e =
        page_error (Quill_cli.export_page (Filename.concat dir "nb/nb.md"))
      in
      contains ~sub:message e)

let book_is_chosen =
  test "reports an index's own errors when asked for a site" @@ fun () ->
  let dir = tree [ ("book/index.md", "# B\n\n1. [A](a.md)\n2. text\n") ] in
  let e =
    site_error
      (Quill_cli.export_site
         ~dir:(Filename.concat dir "site")
         (Filename.concat dir "book/index.md"))
  in
  contains ~sub:"an item of an index is one link to a chapter's .md file" e

(* A directory it may write but not read cannot be opened to sync: the page is
   written, and the sync skipped. Root reads any directory. *)
let unreadable_dir =
  test "writes a page into a directory that cannot be opened" @@ fun () ->
  if Sys.win32 then skip ~reason:"directory modes are POSIX's" ();
  if Unix.geteuid () = 0 then skip ~reason:"root reads any directory" ();
  let dir = tree [ ("nb/nb.md", "# T\n\ntext\n") ] in
  let nb = Filename.concat dir "nb" in
  Unix.chmod nb 0o300;
  let output =
    Fun.protect
      ~finally:(fun () -> Unix.chmod nb 0o755)
      (fun () ->
        require_ok ~pp:Format.pp_print_string
          (Quill_cli.export_page (Filename.concat nb "nb.md")))
  in
  contains ~sub:"<html" (read_file output);
  equal ~msg:"the directory" (array string) [| "nb.html"; "nb.md" |]
    (let names = Sys.readdir nb in
     Array.sort compare names;
     names)

let export =
  group "export"
    [ climbs; climbs_back; collides; missing; book_is_chosen; unreadable_dir ]

let () =
  exit
    (run "quill_cli"
       [ declaration; metas; locks; descriptors; shutdown; export ])
