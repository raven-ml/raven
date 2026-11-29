open Windtrap
open Www_gen

let ( / ) = Filename.concat

(* A repository at [dir/repo] holding [files], each a path from [dir] and its
   text, so that a file at [dir] lies outside it. *)
let repo files =
  let dir = temp_dir ~prefix:"www" () in
  let write (path, text) =
    let file = dir / path in
    if not (Sys.file_exists (Filename.dirname file)) then
      Sys.mkdir (Filename.dirname file) 0o755;
    Out_channel.with_open_bin file (fun oc -> output_string oc text)
  in
  Sys.mkdir (dir / "repo") 0o755;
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

let () = exit (run "www" [ slots ])
