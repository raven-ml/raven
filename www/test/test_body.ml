open Windtrap
open Www_gen

let ( / ) = Filename.concat

(* A repository at [dir/repo] holding [files], each a path from [dir] and its
   text, so that a file at [dir] lies outside it. *)
let repo files =
  let dir = temp_dir ~prefix:"www" () in
  let rec mkdir_p d =
    if not (Sys.file_exists d) then (
      mkdir_p (Filename.dirname d);
      Sys.mkdir d 0o755)
  in
  let write (path, text) =
    let file = dir / path in
    mkdir_p (Filename.dirname file);
    Out_channel.with_open_bin file (fun oc -> output_string oc text)
  in
  mkdir_p (dir / "repo");
  List.iter write files;
  { Body.root = dir / "repo"; site = (fun _ -> None) }

(* [repo] with its files at [/path] on the site. *)
let on_site env = { env with Body.site = (fun path -> Some ("/" ^ path)) }
let doc slot = Printf.sprintf "# Title\n\n```slot\n%s\n```\n" slot

(* The file and line of each error rendering [doc.md] gives. *)
let errors env =
  match Body.render env "doc.md" with
  | Ok _ -> failf "doc.md renders"
  | Error es ->
      List.map
        (fun (e : Quill_doc.error) -> (e.loc.file, e.loc.first_line, e.message))
        es

let slot_line = 3

let slots =
  group "slots"
    [
      test "an excerpt slot is the definition, highlighted" (fun () ->
          let env =
            repo
              [
                ("repo/doc.md", doc "excerpt lib/a.ml f");
                ("repo/lib/a.ml", "let f x =\n  x + 1\n\nlet g = 0\n");
              ]
          in
          match Body.render env "doc.md" with
          | Error es ->
              failf "doc.md fails:@\n%a"
                (Format.pp_print_list Quill_doc.pp_error)
                es
          | Ok b ->
              equal string
                "<pre class=\"code\" tabindex=\"0\"><code \
                 class=\"language-ocaml\"><span \
                 class=\"hl-keyword\">let</span> f x =\n\
                \  x + <span class=\"hl-number\">1</span>\n\
                 </code></pre>\n"
                b.body);
      test "an authored figure keeps its SVG's natural width" (fun () ->
          let env =
            repo
              [
                ( "repo/doc.md",
                  "# Title\n\nA lede.\n\n![A bowl](fig.svg \"The bowl\")\n" );
                ( "repo/fig.svg",
                  "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"360pt\" \
                   height=\"240pt\"/>" );
              ]
          in
          match Body.render (on_site env) "doc.md" with
          | Error es ->
              failf "doc.md fails:@\n%a"
                (Format.pp_print_list Quill_doc.pp_error)
                es
          | Ok b -> contains ~sub:"style=\"--natural: 480px\"" b.body);
      cases "a slot that cannot be filled is an error at its line"
        ~id:(fun (slot, _) -> slot)
        [
          ("excerpt lib/none.ml f", None);
          ("excerpt lib/a.ml none", None);
          ("excerpt lib f", None);
          ( "excerpt ../secret.ml f",
            Some
              "the slot excerpt ../secret.ml f: ../secret.ml lies outside the \
               repository" );
          ( "excerpt lib/../../secret.ml f",
            Some
              "the slot excerpt lib/../../secret.ml f: lib/../../secret.ml \
               lies outside the repository" );
          ("excerpt lib/a.ml", None);
        ]
        (fun (slot, message) ->
          let env =
            repo
              [
                ("repo/doc.md", doc slot);
                ("repo/lib/a.ml", "let f x = x\n");
                ("secret.ml", "let f x = x\n");
              ]
          in
          match errors env with
          | [ (file, line, m) ] ->
              equal (pair string int) ("doc.md", slot_line) (file, line);
              Option.iter (fun expected -> equal string expected m) message
          | es -> failf "%d errors" (List.length es));
    ]

(* Notebooks *)

let cell source = "```ocaml {.run}\n" ^ source ^ "```\n"
let declaration = cell "#require \"nx\"\n"

(* A rule that checks [pages] with quill, as a package's doc dune writes it. *)
let quill_rule pages =
  Printf.sprintf
    "(rule\n\
    \ (deps (:pages %s) (glob_files %%{workspace_root}/META.*))\n\
    \ (action (with-stdout-to quill.inc\n\
    \  (run %%{bin:quill} dune --package p %%{pages}))))\n"
    pages

let page = "# Page\n\n" ^ declaration ^ "\n" ^ cell "let x = 1\n"

let tested =
  cases "a page is tested when a rule checks it with quill and it shows code"
    ~id:(fun (what, _, _, _) -> what)
    [
      ( "a glob of its directory",
        "p/doc/a.md",
        [ ("repo/p/doc/dune", quill_rule "(glob_files *.md)") ],
        true );
      ( "a file of its directory",
        "p/README.md",
        [ ("repo/p/dune", quill_rule "README.md") ],
        true );
      ( "a glob of the directory above",
        "p/doc/a.md",
        [ ("repo/p/dune", quill_rule "README.md (glob_files doc/*.md)") ],
        true );
      ( "another page",
        "p/doc/a.md",
        [ ("repo/p/doc/dune", quill_rule "b.md") ],
        false );
      ( "a rule that runs no quill",
        "p/doc/a.md",
        [
          ( "repo/p/doc/dune",
            "(rule (deps (:pages a.md)) (action (run cat %{pages})))\n" );
        ],
        false );
      ("no rule", "p/doc/a.md", [], false);
    ]
  @@ fun (_, file, dunes, expected) ->
  let env = repo (("repo/" ^ file, page) :: dunes) in
  equal bool expected (Repo.tested ~root:env.root file)

let unreadable =
  cases "a rule whose pages the site cannot read fails, naming its dune"
    ~id:Fun.id
    [
      "(glob_files_rec *.md)";
      "%{deps}";
      "(glob_files %{dir}/*.md)";
      "(glob_files missing/*.md)";
    ]
  @@ fun pages ->
  let env =
    repo [ ("repo/p/doc/a.md", page); ("repo/p/doc/dune", quill_rule pages) ]
  in
  match Repo.tested ~root:env.root "p/doc/a.md" with
  | tested -> failf "tested is %b" tested
  | exception Failure m -> contains ~sub:(env.root / "p/doc/dune") m

let only_declaration =
  test "a page whose one cell declares its libraries is not tested" @@ fun () ->
  let env =
    repo
      [
        ("repo/p/doc/a.md", "# Page\n\n" ^ declaration);
        ("repo/p/doc/dune", quill_rule "(glob_files *.md)");
      ]
  in
  equal bool false (Repo.tested ~root:env.root "p/doc/a.md")

let tab =
  cases "a tab is the first cell that shows code" ~id:fst
    [
      ("the page's", (None, "let x = 1"));
      ("its section's", (Some "later", "let y = 2"));
    ]
  @@ fun (_, (section, expected)) ->
  let env =
    repo
      [
        ( "repo/a.md",
          "# Page\n\n" ^ declaration ^ "\n" ^ cell "let x = 1\n"
          ^ "\n## Later\n\n```ocaml\nlet listed = 0\n```\n\n"
          ^ "```ocaml {.run .hide}\nlet hidden = 0\n```\n\n"
          ^ cell "let y = 2\n" );
      ]
  in
  equal string expected (Repo.tested_code ?section (env.root / "a.md"))

let notebooks = group "notebooks" [ tested; unreadable; only_declaration; tab ]
let () = exit (run "www" [ slots; notebooks ])
