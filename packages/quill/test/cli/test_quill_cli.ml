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

(* Lock files *)

let lock_cases =
  cases "a descriptor locks its file while the path names that file" ~id:fst
    [
      ("the same file", (ignore, true));
      ("the file removed", (Sys.remove, false));
      ( "the file replaced",
        ( (fun path ->
            let other = path ^ ".new" in
            Out_channel.with_open_bin other ignore;
            Sys.rename other path),
          false ) );
      ( "the file renamed away",
        ((fun path -> Sys.rename path (path ^ ".old")), false) );
    ]
    (fun (_, (change, expected)) ->
      let path = Filename.concat (temp_dir ()) "lock" in
      let fd = Unix.openfile path [ O_RDWR; O_CREAT; O_CLOEXEC ] 0o644 in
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

(* [png w] is the start of a PNG [w] pixels wide and 1 high. *)
let png w =
  let b = Bytes.create 8 in
  Bytes.set_int32_be b 0 w;
  Bytes.set_int32_be b 4 1l;
  "\x89PNG\r\n\x1a\n\000\000\000\013IHDR" ^ Bytes.to_string b
  ^ "\008\006\000\000\000"

let svg width =
  Printf.sprintf "<?xml version=\"1.0\"?>\n<svg %s viewBox=\"0 0 9 9\"/>" width

let widths =
  cases "reads an image's natural width in CSS pixels"
    ~id:(fun (path, bytes, _) ->
      path ^ " "
      ^ String.escaped (String.sub bytes 0 (min 60 (String.length bytes))))
    [
      ("a.png", png 640l, Some 640.);
      ("a.png", png 1l, Some 1.);
      ("a.png", png 16384l, Some 16384.);
      ("a.png", png 16385l, None);
      ("a.png", png 0l, None);
      ("a.png", png Int32.max_int, None);
      ("a.png", png Int32.min_int, None);
      ("a.png", png (-1l), None);
      ("a.png", String.sub (png 640l) 0 20, None);
      ("a.png", "", None);
      ("a.svg", svg "width=\"360\"", Some 360.);
      ("a.svg", svg "width='360px'", Some 360.);
      ("a.svg", svg "width=\" 360pt \"", Some 480.);
      ("a.svg", svg "width=\"6pc\"", Some 96.);
      ("a.svg", svg "width=\"1in\"", Some 96.);
      ("a.svg", svg "width=\"2.54cm\"", Some 96.);
      ("a.svg", svg "width=\"25.4mm\"", Some 96.);
      ("a.svg", svg "width=\"50%\"", None);
      ("a.svg", svg "width=\"20em\"", None);
      ("a.svg", svg "stroke-width=\"3\"", None);
      ("a.svg", svg "", None);
      ("a.svg", svg "width=\"0\"", None);
      ("a.svg", svg "width=\"-5\"", None);
      ("a.svg", svg "width=\"1e9\"", None);
      ("a.svg", svg "width=\"nan\"", None);
      ("a.svg", svg "width=360", None);
      ("a.svg", "<svg width=\"360\"", None);
      ("a.svg", "\000\255 garbage <", None);
      ("a.png", svg "width=\"360\"", None);
      ("a.svg", png 640l, None);
      ("a.gif", "GIF89a\001\000\001\000", None);
    ]
    (fun (path, bytes, expected) ->
      equal (option (float 1e-9)) expected (Quill_cli.natural_width path bytes))

let export =
  group "export"
    [ widths; climbs; climbs_back; collides; missing; book_is_chosen ]

let () =
  exit (run "quill_cli" [ declaration; metas; locks; descriptors; export ])
