(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let pp_errors = Format.pp_print_list Quill_doc.pp_error

let parse ?(file = "nb.md") s =
  match Quill_doc.of_string ~file s with
  | Ok t -> t
  | Error es -> failf "%S does not parse:@\n%a" s pp_errors es

(* A site that puts each file at its path, marked. *)
let site (d : Quill_html.dest) = Ok ("u:" ^ d.path)

let render ?book ?(link = site) t =
  match Quill_html.render ?book ~link t with
  | Ok p -> p
  | Error es ->
      failf "%S does not render:@\n%a" (Quill_doc.to_string t) pp_errors es

let page ?file s = render (parse ?file s)

let errors ?book ?(link = site) t =
  match Quill_html.render ?book ~link t with
  | Ok _ -> failf "%S renders" (Quill_doc.to_string t)
  | Error es -> es

let messages ?book ?link t =
  List.map (fun (e : Quill_doc.error) -> e.message) (errors ?book ?link t)

(* [occurrences ~sub s] is the positions of [sub] in [s]. *)
let occurrences ~sub s =
  let n = String.length sub in
  let rec loop i acc =
    if i + n > String.length s then List.rev acc
    else if String.sub s i n = sub then loop (i + n) (i :: acc)
    else loop (i + 1) acc
  in
  loop 0 []

let contains_sub ~sub s = occurrences ~sub s <> []

let escape s =
  let b = Buffer.create (String.length s) in
  let add = function
    | '&' -> Buffer.add_string b "&amp;"
    | '<' -> Buffer.add_string b "&lt;"
    | '>' -> Buffer.add_string b "&gt;"
    | '"' -> Buffer.add_string b "&quot;"
    | c -> Buffer.add_char b c
  in
  String.iter add s;
  Buffer.contents b

(* [text_of_html h] is the text of the HTML [h]: its tags removed and its
   character references decoded. Pages write references only for the ampersand,
   the angle brackets and the double quote. *)
let text_of_html h =
  let n = String.length h in
  let b = Buffer.create n in
  let entity = function
    | "amp" -> "&"
    | "lt" -> "<"
    | "gt" -> ">"
    | "quot" -> "\""
    | e -> failf "unexpected character reference &%s;" e
  in
  let rec loop i =
    if i < n then
      match h.[i] with
      | '<' -> loop (String.index_from h i '>' + 1)
      | '&' ->
          let j = String.index_from h i ';' in
          Buffer.add_string b (entity (String.sub h (i + 1) (j - i - 1)));
          loop (j + 1)
      | c ->
          Buffer.add_char b c;
          loop (i + 1)
  in
  loop 0;
  Buffer.contents b

let hex = "0123456789abcdef0123456789abcdef"

(* Witnesses *)

let pp_kind ppf = function
  | Quill_html.Link -> Format.pp_print_string ppf "Link"
  | Image -> Format.pp_print_string ppf "Image"

let dest =
  Testable.make
    ~pp:(fun ppf (d : Quill_html.dest) ->
      Format.fprintf ppf "{%a; %S; %a}" pp_kind d.kind d.path
        (Format.pp_print_option (fun ppf -> Format.fprintf ppf "%S"))
        d.fragment)
    ~equal:( = )

let nav =
  Testable.make
    ~pp:(fun ppf (n : Quill_html.nav) ->
      Format.fprintf ppf "{href = %S; title = %S}" n.href n.title)
    ~equal:( = )

(* Highlighting *)

let ( let+ ) = Gen.( let+ )

(* Pieces of OCaml, with the ones that open a token and never close it, so that
   a concatenation reaches every token and every unclosed end. *)
let ocaml_pieces =
  [
    "let";
    "rec";
    "x";
    " ";
    "\n";
    "\t";
    "\r\n";
    "=";
    "->";
    "::";
    ":=";
    "|>";
    "Some";
    "M.f";
    "`Tag";
    "'a";
    "'x'";
    "'\\n'";
    "'\\123'";
    "'\\x41'";
    "'\\o101'";
    "'\"'";
    "'";
    "\"str\"";
    "\"a\\\"b\"";
    "\"";
    "\\";
    "(* c *)";
    "(* (* nested *) *)";
    "(* \"*)\" *)";
    "(* '\"' *)";
    "(*";
    "*)";
    "(*)";
    "{|quoted|}";
    "{id|q|}|id}";
    "{%ext|x|}";
    "{%%ext.a id|y|id}";
    "{";
    "}";
    "|";
    "0";
    "42";
    "1_000";
    "0x1F";
    "0o17";
    "0b101";
    "3.14";
    "1e-3";
    "0x1p4";
    "42L";
    "7n";
    "~f:";
    "~f";
    "?opt:";
    "?x";
    "~-";
    "\\#let";
    "<b>";
    "&amp;";
    "\x00";
    "\xff";
    "\xc3\xa9";
    "match";
    "with";
    "fun";
    "effect";
  ]

let ocaml =
  let+ pieces =
    Gen.list ~size:(Gen.int_range 0 24) (Gen.of_list ocaml_pieces)
  in
  String.concat "" pieces

(* Tokens of the manual's lexical conventions, each with the kind it is. *)
let tokens =
  [
    ("let", "keyword");
    ("effect", "keyword");
    ("lsl", "keyword");
    ("Some", "capitalized");
    ("`Tag", "variant");
    ("'a", "type-variable");
    ("'x'", "char");
    ("'\\n'", "char");
    ("'\\123'", "char");
    ("'\"'", "char");
    ("\"a\\\"b\"", "string");
    ("{|a \" b|}", "string");
    ("{id|a|}b|id}", "string");
    ("{%ext|a|}", "string");
    ("(* a (* b *) c *)", "comment");
    ("(* \"*)\" *)", "comment");
    ("(* '\"' *)", "comment");
    ("(* open", "comment");
    ("\"open", "string");
    ("0x1F", "number");
    ("1_000.5e-3", "number");
    ("42L", "number");
    ("0b101", "number");
    ("0x1p-4", "number");
    ("~f:", "label");
    ("?x", "label");
    ("~x", "label");
  ]

let highlight =
  group "highlight"
    [
      prop "keeps the text of arbitrary bytes" Gen.string (fun s ->
          equal string s (text_of_html (Quill_html.highlight s)));
      prop "keeps the text of OCaml" ocaml (fun s ->
          let h = Quill_html.highlight s in
          cover "a comment" (contains_sub ~sub:"hl-comment" h);
          cover "a string" (contains_sub ~sub:"hl-string" h);
          cover "a keyword" (contains_sub ~sub:"hl-keyword" h);
          equal string s (text_of_html h));
      cases "colours a token of its kind as one span" ~id:fst tokens
        (fun (s, kind) ->
          let span = Printf.sprintf "<span class=\"hl-%s\">" kind in
          equal string (span ^ escape s ^ "</span>") (Quill_html.highlight s));
      test "leaves names and operators as text" (fun () ->
          equal string "x |&gt; f.y" (Quill_html.highlight "x |> f.y"));
    ]

(* Pages *)

let pages =
  group "pages"
    [
      test "takes the title and the lede out of the body" (fun () ->
          let p = page "# Hello *world*\n\nThe *lede*.\n\nBody.\n" in
          equal string "Hello world" p.title;
          equal string "hello-world" p.anchor;
          equal (option string) (Some "The <em>lede</em>.") p.lede;
          equal string "The lede." p.description;
          equal string "Body.\n" (text_of_html p.body));
      test "describes a page without a lede by its title" (fun () ->
          let p = page "# Title\n\n## Part\n\nText.\n" in
          equal (option string) None p.lede;
          equal string "Title" p.description);
      test "takes as the lede only the block after the title" (fun () ->
          let p = page "# T\n\n- item\n\nText.\n" in
          equal (option string) None p.lede);
      test "skips blank lines and comments before the title" (fun () ->
          equal string "T" (page "\n<!-- c -->\n\n# T\n").title);
      test "lists the ## headings as contents" (fun () ->
          let p = page "# T\n\n## A\n\nx\n\n### B\n\n## C `x`\n\n## A\n" in
          let contents =
            List.map (fun (a, h) -> (a, text_of_html h)) p.contents
          in
          equal
            (list (pair string string))
            [ ("a", "A"); ("c-x", "C x"); ("a-1", "A") ]
            contents);
      test "keeps links, images and footnote references out of the contents"
        (fun () ->
          let p =
            page
              "# T\n\n\
               Lede.\n\n\
               ## A[^n] [l](x.md) <https://a.org> ![i](p.png) <!-- c -->\n\n\
               [^n]: N.\n"
          in
          let html = snd (List.hd p.contents) in
          List.iter (fun sub -> not_contains ~sub html) [ "<a"; "<img"; "<sup" ];
          equal string "A l https://a.org i" (String.trim (text_of_html html));
          in_order ~subs:[ "note-ref"; "href=\"u:x.md\""; "<img" ] p.body);
      test "reports an error in a ## heading once" (fun () ->
          equal int 1
            (List.length
               (errors (parse "# T\n\n## ![i](https://x.org/a.png)\n"))));
      test "gives headings their anchors" (fun () ->
          let p = page "# T\n\n## Two words\n\n## Two words\n" in
          in_order ~subs:[ "id=\"two-words\""; "id=\"two-words-1\"" ] p.body);
      test "has no number and no neighbours outside a book" (fun () ->
          let p = page "# T\n\n## A\n" in
          equal (option string) None p.number;
          equal (option nav) None p.previous;
          equal (option nav) None p.next);
      test "writes no comment" (fun () ->
          not_contains ~sub:"secret" (page "# T\n\n<!-- secret -->\n\nx\n").body);
    ]

(* Links *)

let figure_line = Printf.sprintf "![a figure](nb.figures/%s.svg)" hex

let links_notebook =
  String.concat "\n"
    [
      "# T";
      "";
      "The lede.";
      "";
      "[a](other.md#sec) [b](dir/my%20file.csv) ![c](img/a%20b.png)";
      "[d](https://x.org/y) [e](/abs) [f](#t) [g][ref] <https://auto.org>";
      "[h](mailto:a@b.c) [i](other.md#caf%C3%A9)";
      "";
      "[ref]: notes.md \"Notes\"";
      "";
      "```ocaml {.run}";
      "x";
      "```";
      "";
      figure_line;
      "";
    ]

let given_links () =
  let given = ref [] in
  let link (d : Quill_html.dest) =
    given := d :: !given;
    Ok ("u:" ^ d.path)
  in
  let p = render ~link (parse links_notebook) in
  (p, List.rev !given)

let links =
  group "links"
    [
      test "passes each relative destination to link, decoded" (fun () ->
          let _, given = given_links () in
          let d kind path fragment : Quill_html.dest =
            { kind; path; fragment }
          in
          equal (list dest)
            [
              d Link "other.md" (Some "sec");
              d Link "dir/my file.csv" None;
              d Image "img/a b.png" None;
              d Link "notes.md" None;
              d Link "other.md" (Some "caf\xc3\xa9");
              d Image (Printf.sprintf "nb.figures/%s.svg" hex) None;
            ]
            given);
      test "appends the fragment to the URL that link gives" (fun () ->
          let p, _ = given_links () in
          contains ~sub:"href=\"u:other.md#sec\"" p.body;
          contains ~sub:"href=\"u:other.md#caf\xc3\xa9\"" p.body);
      test "keeps destinations with a scheme or a / as they are" (fun () ->
          let p, _ = given_links () in
          in_order
            ~subs:
              [
                "href=\"https://x.org/y\"";
                "href=\"/abs\"";
                "href=\"#t\"";
                "href=\"https://auto.org\"";
                "href=\"mailto:a@b.c\"";
              ]
            p.body);
      test "passes a figure's path in a directory that needs escaping"
        (fun () ->
          let file = "my nb.md" in
          let src = Printf.sprintf "my%%20nb.figures/%s.png" hex in
          let t =
            parse ~file
              (Printf.sprintf "# T\n\n```ocaml {.run}\nx\n```\n\n![f](%s)\n" src)
          in
          let given = ref [] in
          let link (d : Quill_html.dest) =
            given := d.path :: !given;
            Ok "x"
          in
          ignore (render ~link t);
          equal (list string)
            [ Printf.sprintf "my nb.figures/%s.png" hex ]
            !given);
      test "reports an Error of link at the destination" (fun () ->
          let link _ = Error "no such file" in
          match errors ~link (parse "# T\n\nText\nand [a](a.md).\n") with
          | [ e ] ->
              equal string "no such file" e.message;
              equal int 4 e.loc.first_line
          | es -> failf "%a" pp_errors es);
      test "rejects a fragment that names no anchor of the page" (fun () ->
          equal (list string)
            [ "this page has no anchor nowhere" ]
            (messages (parse "# T\n\n[x](#nowhere)\n")));
      test "accepts fragments naming a heading or a cell" (fun () ->
          let p =
            page
              "# T\n\n\
               ## Sec\n\n\
               ```ocaml {.run #c}\n\
               x\n\
               ```\n\n\
               [a](#t) [b](#sec) [c](#c)\n"
          in
          contains ~sub:"href=\"#c\"" p.body);
    ]

(* Cells *)

let cells_notebook =
  String.concat "\n"
    [
      "# T";
      "";
      "```ocaml {.run}";
      "let x = 1";
      "```";
      "";
      "```output";
      "val x : int = 1";
      "```";
      "";
      "```ocaml {.run .hide}";
      "let secret = \"<b>\"";
      "```";
      "";
      "```ocaml {.run #plot caption=\"A plot\"}";
      "plot ()";
      "```";
      "";
      figure_line;
      "";
      "```ocaml {.run .fails}";
      "1 + \"a\"";
      "```";
      "";
      "```error";
      "Error: wrong type";
      "```";
      "";
    ]

let cells =
  group "cells"
    [
      test "shows each cell's highlighted code, then its outputs" (fun () ->
          let p = page cells_notebook in
          in_order
            ~subs:
              [
                "data-cell=\"0\"";
                Quill_html.highlight "let x = 1\n";
                "val x : int = 1";
                "data-cell=\"1\"";
                "data-cell=\"2\"";
                "data-cell=\"3\"";
              ]
            p.body);
      test "holds a hidden cell's source in a template" (fun () ->
          let p = page cells_notebook in
          contains
            ~sub:
              "<template data-cell>let secret = &quot;&lt;b&gt;&quot;\n\
               </template>"
            p.body;
          not_contains
            ~sub:(Quill_html.highlight "let secret = \"<b>\"\n")
            p.body);
      test "makes a captioned figure a figure with its caption" (fun () ->
          let p = page cells_notebook in
          in_order
            ~subs:
              [
                "<figure id=\"plot\">";
                Printf.sprintf "src=\"u:nb.figures/%s.svg\"" hex;
                "alt=\"a figure\"";
                "<figcaption>";
                "A plot";
                "</figure>";
              ]
            p.body);
      test "marks a failing cell's error" (fun () ->
          let p = page cells_notebook in
          in_order
            ~subs:[ "data-cell=\"3\""; "class=\"error\""; "Error: wrong type" ]
            p.body);
      test "gives a cell without outputs an empty outputs element" (fun () ->
          let p = page "# T\n\n```ocaml {.run}\nx\n```\n" in
          contains ~sub:"<div class=\"outputs\"></div>" p.body);
      test "lists each cell's element as the body holds it" (fun () ->
          let p = page cells_notebook in
          equal int 4 (List.length p.cells);
          in_order ~subs:p.cells p.body;
          List.iteri
            (fun i c ->
              starts_with
                ~prefix:
                  (Printf.sprintf "<div class=\"cell\" data-cell=\"%d\"" i)
                c)
            p.cells);
    ]

(* Marks *)

let marked_page marks =
  match Quill_html.render ~marks ~link:site (parse cells_notebook) with
  | Ok p -> p
  | Error es -> failf "the notebook does not render:@\n%a" pp_errors es

let mark_rows =
  [
    (Quill_html.Running, "running", "<strong>Running</strong></p>");
    (Queued, "queued", "<strong>Queued</strong></p>");
    (Stale "", "stale", "<strong>Stale</strong></p>");
    ( Stale "lr was set to 0.5",
      "stale",
      "<strong>Stale</strong> <span class=\"why\">lr was set to 0.5</span></p>"
    );
    ( Blocked "cell <1>",
      "blocked",
      "<strong>Blocked</strong> <span class=\"why\">by cell \
       &lt;1&gt;</span></p>" );
    ( Off_file "cell 1 was stopped",
      "off-file",
      "<strong>Off the file</strong> <span class=\"why\">cell 1 was \
       stopped</span></p>" );
    (Stopped, "stopped", "<strong>Stopped</strong></p>");
  ]

let marks =
  group "marks"
    [
      cases "set the marked cell's data-mark and start its outputs"
        ~id:(fun (_, _, label) -> label)
        mark_rows
        (fun (mark, kind, label) ->
          let p = marked_page [ (1, mark) ] in
          let c = List.nth p.cells 1 in
          starts_with
            ~prefix:
              (Printf.sprintf
                 "<div class=\"cell\" data-cell=\"1\" data-mark=\"%s\">" kind)
            c;
          in_order
            ~subs:[ "<div class=\"outputs\"><p class=\"state\">"; label ]
            c;
          List.iteri
            (fun i c -> if i <> 1 then not_contains ~sub:"data-mark" c)
            p.cells);
      test "leave a page without marks as it was" (fun () ->
          equal (list string) (page cells_notebook).cells (marked_page []).cells);
      test "show a time after the mark, and a time alone unmarked" (fun () ->
          match
            Quill_html.render
              ~marks:[ (1, Stale "cell 1 changed") ]
              ~times:[ (1, 0.25); (2, 75.) ]
              ~link:site (parse cells_notebook)
          with
          | Error es -> failf "the notebook does not render:@\n%a" pp_errors es
          | Ok p ->
              contains
                ~sub:
                  "<p class=\"state\"><strong>Stale</strong> <span \
                   class=\"why\">cell 1 changed</span><span class=\"time\">0.2 \
                   s</span></p>"
                (List.nth p.cells 1);
              contains
                ~sub:
                  "<p class=\"state\"><span class=\"time\">1 min 15 \
                   s</span></p>"
                (List.nth p.cells 2);
              not_contains ~sub:"data-mark" (List.nth p.cells 2));
      test "show a reason the cell above showed only to screen readers"
        (fun () ->
          let why = Quill_html.Blocked "cell 1" in
          let p = marked_page [ (1, why); (2, why); (3, Stale "cell 1") ] in
          contains
            ~sub:"<strong>Blocked</strong> <span class=\"why\">by cell 1</span>"
            (List.nth p.cells 1);
          contains
            ~sub:
              "<strong title=\"by cell 1\">Blocked</strong> <span class=\"why \
               hidden\">by cell 1</span>"
            (List.nth p.cells 2);
          contains
            ~sub:"<strong>Stale</strong> <span class=\"why\">cell 1</span>"
            (List.nth p.cells 3));
    ]

(* Actions *)

let acting body =
  match Quill_html.render ~actions:true ~link:site (parse body) with
  | Ok p -> p
  | Error es -> failf "the notebook does not render:@\n%a" pp_errors es

let actions =
  group "actions"
    [
      test
        "name each cell, give it Run and Delete beside its state, and an add \
         below" (fun () ->
          let p = acting cells_notebook in
          List.iteri
            (fun i c ->
              let n = i + 1 in
              in_order
                ~subs:
                  [
                    Printf.sprintf "role=\"group\" aria-label=\"Cell %d\">" n;
                    "<div class=\"outputs\"><p class=\"state\">";
                    "<span class=\"tools\">";
                    Printf.sprintf "aria-label=\"Run to cell %d\"" n;
                    Printf.sprintf "aria-label=\"Delete cell %d\"" n;
                    "</span></p>";
                    Printf.sprintf "aria-label=\"Add a cell below cell %d\"" n;
                  ]
                c;
              not_contains ~sub:"<pre class=\"code\" tabindex" c)
            p.cells);
      test "end a page without cells with an add" (fun () ->
          let p = acting "# T\n\nProse.\n" in
          contains ~sub:"class=\"add\" aria-label=\"Add a cell\"" p.body);
      test "add nothing without actions" (fun () ->
          not_contains ~sub:"class=\"add\"" (page "# T\n\nProse.\n").body);
    ]

(* Controls *)

(* A menu's options carry their choices as values, so that a choice with spaces
   a browser would trim or collapse in an option's text posts back as it is. *)
let controls =
  test "a menu's options hold their choices as values, escaped" @@ fun () ->
  let choices = [ " a"; "b  c"; "d<\"" ] in
  let input =
    {
      Quill_html.label = "o";
      control = Menu choices;
      value = "b  c";
      default = " a";
      note = None;
    }
  in
  match
    Quill_html.render
      ~inputs:[ (1, [ input ]) ]
      ~link:site (parse cells_notebook)
  with
  | Error es -> failf "the notebook does not render:@\n%a" pp_errors es
  | Ok p ->
      in_order
        ~subs:
          [
            "<option value=\" a\">";
            "<option value=\"b  c\" selected>";
            "<option value=\"d&lt;&quot;\">";
          ]
        (List.nth p.cells 1)

(* Notes and alerts *)

let alert_kinds = [ "NOTE"; "TIP"; "IMPORTANT"; "WARNING"; "CAUTION" ]

let notes_and_alerts =
  group "notes and alerts"
    [
      test "places a footnote after the paragraph that cites it" (fun () ->
          let p =
            page "# T\n\nLede.\n\nOne[^a].\n\nTwo[^a].\n\n[^a]: The note.\n"
          in
          let body = text_of_html p.body in
          in_order ~subs:[ "One"; "The note."; "Two" ] body;
          equal int 1 (List.length (occurrences ~sub:"The note." body)));
      test "places a note a note cites after it" (fun () ->
          let p =
            page
              "# T\n\nLede.\n\nA[^a].\n\nB.\n\n[^a]: One[^b].\n\n[^b]: Two.\n"
          in
          in_order ~subs:[ "A1"; "One"; "Two"; "B." ] (text_of_html p.body));
      cases "makes a quote with a marker an alert" ~id:Fun.id alert_kinds
        (fun kind ->
          let p = page (Printf.sprintf "# T\n\n> [!%s]\n> Careful.\n" kind) in
          let cls =
            Printf.sprintf "class=\"alert %s\"" (String.lowercase_ascii kind)
          in
          in_order ~subs:[ cls; "Careful." ] p.body;
          not_contains ~sub:"[!" p.body);
      test "keeps a quote whose marker has text after it" (fun () ->
          let p = page "# T\n\n> [!NOTE] Careful.\n" in
          contains ~sub:"<blockquote>" p.body;
          contains ~sub:"[!NOTE] Careful." p.body);
    ]

(* Rejections *)

let err_title = "a page starts with its title, a # heading"
let err_math = "math is not rendered yet: write it as code"

let rejections =
  group "rejections"
    [
      cases "rejects a notebook that does not start with a # heading"
        ~id:(Printf.sprintf "%S")
        [ ""; "Text.\n\n# T\n"; "## T\n"; "---\n\n# T\n" ] (fun s ->
          equal (list string) [ err_title ] (messages (parse s)));
      test "accepts a setext title" (fun () ->
          equal string "T" (page "T\n=\n").title);
      test "rejects inline and displayed math" (fun () ->
          equal (list string) [ err_math; err_math ]
            (messages (parse "# T\n\nSo $x$.\n\n$$\ny\n$$\n")));
      test "rejects a § link outside a book" (fun () ->
          equal (list string)
            [ "a § link reads as its target's number only in a book" ]
            (messages (parse "# T\n\n## A\n\n[§](#a)\n")));
      test "rejects an image with a scheme, at its destination" (fun () ->
          let t =
            parse "# T\n\nLede.\n\nA ![logo][l].\n\n[l]: https://x.org/a.png\n"
          in
          match errors t with
          | [ e ] ->
              equal (pair int int) (7, 5) (e.loc.first_line, e.loc.first);
              contains ~sub:"another host" e.message
          | es -> failf "expected one error, got:@\n%a" pp_errors es);
    ]

(* Escaping *)

let nasty_pieces =
  [
    "<";
    ">";
    "&";
    "\"";
    "'";
    "</template>";
    "</samp>";
    "</figcaption>";
    "-->";
    "<b>";
    "&amp;";
    "&lt;";
    "\xc3\xa9";
    "\xe2\x94\x82";
    "\xff";
    "\xc3";
    "\x00";
    "a";
    " ";
    "\t";
    "\n";
    "\r";
    "`";
    "{";
    "}";
    "\\";
  ]

let pieces ps =
  Gen.map (String.concat "")
    (Gen.list ~size:(Gen.int_range 0 16) (Gen.of_list ps))

let without bad =
  List.filter (fun p -> not (List.exists (fun c -> String.contains p c) bad))

let nasty = Gen.one_of [ Gen.string; pieces nasty_pieces ]

(* Alternative text is valid UTF-8 on one line, without U+0000. *)
let one_line =
  pieces
    (List.filter
       (fun p -> not (List.mem p [ "\n"; "\r"; "\x00"; "\xff"; "\xc3" ]))
       nasty_pieces)

let caption_text = pieces (without [ '`'; '"'; '\n'; '\r' ] nasty_pieces)

let tricky s =
  List.exists (fun sub -> contains_sub ~sub s) [ "<"; "&"; "\""; "</"; "-->" ]

(* [elements ~start ~stop h] is the text of each part of [h] between [start] and
   the next [stop]. *)
let elements ~start ~stop h =
  List.map
    (fun i ->
      let i = i + String.length start in
      let j = List.find (fun j -> j >= i) (occurrences ~sub:stop h) in
      text_of_html (String.sub h i (j - i)))
    (occurrences ~sub:start h)

let renderer_tags =
  [
    "div";
    "pre";
    "samp";
    "code";
    "span";
    "template";
    "figure";
    "figcaption";
    "img";
    "p";
  ]

(* [tags h] is the name of each tag of [h]. *)
let tags h =
  let name i =
    let i = if i < String.length h && h.[i] = '/' then i + 1 else i in
    let j = ref i in
    while
      !j < String.length h
      && Char.lowercase_ascii h.[!j] >= 'a'
      && Char.lowercase_ascii h.[!j] <= 'z'
    do
      incr j
    done;
    String.sub h i (!j - i)
  in
  List.map (fun i -> name (i + 1)) (occurrences ~sub:"<" h)

let only_renderer_tags body =
  equal (list string) []
    (List.filter (fun t -> not (List.mem t renderer_tags)) (tags body))

let reread t = parse (Quill_doc.to_string t)
let first_cell t = List.hd (Quill_doc.cells t)

let stored_text s =
  assume (Option.is_some (Quill_doc.text s));
  cover "a tricky text" (tricky s);
  let text = Option.get (Quill_doc.text s) in
  let t = parse "# T\n\nLede.\n\n```ocaml {.run .fails}\nx\n```\n" in
  let region : Quill_doc.region =
    { outputs = [ Text text ]; error = Some text }
  in
  let t = reread (Quill_doc.with_regions t [ region ]) in
  let stored =
    match (first_cell t).region with
    | { outputs = [ Text o ]; error = Some e } ->
        [ (o :> string); (e :> string) ]
    | _ -> fail "the region does not read back"
  in
  let body = (render t).body in
  equal (list string) stored (elements ~start:"<samp>" ~stop:"</samp>" body);
  only_renderer_tags body

let longest_run c s =
  let best = ref 0 and run = ref 0 in
  String.iter
    (fun d ->
      if d = c then (
        incr run;
        best := max !best !run)
      else run := 0)
    s;
  !best

let hidden_source s =
  cover "a tricky source" (tricky s);
  let fence = String.make (max 3 (longest_run '`' s + 1)) '`' in
  let t =
    parse
      (String.concat ""
         [
           "# T\n\nLede.\n\n";
           fence;
           "ocaml {.run .hide}\n";
           s;
           "\n";
           fence;
           "\n";
         ])
  in
  let body = (render t).body in
  equal (list string) [ (first_cell t).source ]
    (elements ~start:"<template data-cell>" ~stop:"</template>" body);
  only_renderer_tags body

let figure_texts (alt, caption) =
  cover "a tricky alternative text" (tricky alt);
  cover "a tricky caption" (tricky caption);
  let nb =
    "# T\n\nLede.\n\n```ocaml {.run caption=\"" ^ caption ^ "\"}\nx\n```\n"
  in
  match Quill_doc.of_string ~file:"nb.md" nb with
  | Error _ -> assume false
  | Ok t ->
      let f : Quill_doc.figure =
        { digest = Digest.BLAKE128.of_hex hex; format = Svg; alt }
      in
      let region : Quill_doc.region =
        { outputs = [ Figure f ]; error = None }
      in
      let t = reread (Quill_doc.with_regions t [ region ]) in
      let cell = first_cell t in
      let stored_alt =
        match cell.region.outputs with
        | [ Figure f ] -> f.alt
        | _ -> fail "the region does not read back"
      in
      let body = (render t).body in
      equal (list string) [ stored_alt ]
        (elements ~start:"alt=\"" ~stop:"\"" body);
      equal (list string)
        [ Option.get cell.caption ]
        (elements ~start:"<figcaption>" ~stop:"</figcaption>" body);
      only_renderer_tags body

let escaping =
  group "escaping"
    [
      prop "shows stored text as it is" nasty stored_text;
      prop "shows a hidden cell's source as it is" nasty hidden_source;
      prop "shows alternative text and captions as they are"
        (Gen.pair one_line caption_text)
        figure_texts;
    ]

(* Books *)

let in_memory files file =
  match List.assoc_opt file files with
  | Some s -> Ok s
  | None -> Error "no such file"

let figure_of name = Printf.sprintf "![s](%s.figures/%s.svg)" name hex

let book_files =
  [
    ( "book/index.md",
      "# Raven\n\n\
       All of raven.\n\n\
       - [Preface](chapters/preface.md)\n\n\
       ## Arrays\n\n\
       1. [Arrays](chapters/arrays.md)\n\
       2. [Broadcasting](chapters/broad%20casting.md)\n" );
    ("book/chapters/preface.md", "# Preface\n\nWhy.\n\n## Readers\n");
    ( "book/chapters/arrays.md",
      "# Arrays\n\n\
       ## Layout\n\n\
       ### Strides\n\n\
       ```ocaml {.run #strides-fig caption=\"Strides\"}\n\
       x\n\
       ```\n\n" ^ figure_of "arrays" ^ "\n\n## Views\n\n### Slices\n" );
    ( "book/chapters/broad casting.md",
      "# Broadcasting\n\n\
       ## Rules\n\n\
       See [§](arrays.md#strides), [§](arrays.md), [§](arrays.md#strides-fig), \
       [§](#rules), and [§](arrays.md#arrays).\n" );
  ]

let read_book ?(files = book_files) index =
  Quill_html.book
    (parse ~file:index (List.assoc index files))
    ~read:(in_memory files)

let the_book () =
  match read_book "book/index.md" with
  | Ok b -> b
  | Error es -> failf "the book does not read:@\n%a" pp_errors es

let chapter b file =
  List.find (fun t -> Quill_doc.file t = file) (Quill_html.chapters b)

let book_page b file = render ~book:b (chapter b file)

let book_errors ~files index =
  match read_book ~files index with
  | Ok _ -> fail "the book reads"
  | Error es -> List.map (fun (e : Quill_doc.error) -> e.message) es

let books =
  group "books"
    [
      test "lists its chapters in the index's order, joined to its directory"
        (fun () ->
          equal (list string)
            [
              "book/chapters/preface.md";
              "book/chapters/arrays.md";
              "book/chapters/broad casting.md";
            ]
            (List.map Quill_doc.file (Quill_html.chapters (the_book ()))));
      test "numbers the ordered items through the index" (fun () ->
          let b = the_book () in
          let number f = (book_page b f).number in
          equal
            (list (option string))
            [ None; Some "1"; Some "2" ]
            (List.map number
               [
                 "book/chapters/preface.md";
                 "book/chapters/arrays.md";
                 "book/chapters/broad casting.md";
               ]));
      test "numbers a numbered chapter's sections and figures" (fun () ->
          let p = book_page (the_book ()) "book/chapters/arrays.md" in
          let contents =
            List.map (fun (a, h) -> (a, text_of_html h)) p.contents
          in
          equal
            (list (pair string string))
            [ ("layout", "1.1 Layout"); ("views", "1.2 Views") ]
            contents;
          in_order
            ~subs:
              [
                "1.1 Layout";
                "1.1.1 Strides";
                "Figure 1.1 Strides";
                "1.2.1 Slices";
              ]
            (text_of_html p.body));
      test "leaves a ### before the first ## unnumbered" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n1. [A](a.md)\n2. [C](c.md)\n");
              ("a.md", "# A\n\n### Early\n\n## Sec\n\n### Sub\n");
              ("c.md", "# C\n\n[§](a.md#early)\n");
            ]
          in
          let b =
            match read_book ~files "index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          let body = text_of_html (book_page b "a.md").body in
          in_order ~subs:[ "Early"; "1.1 Sec"; "1.1.1 Sub" ] body;
          not_contains ~sub:"1.0" body;
          equal (list string)
            [ "a § link names a numbered chapter, section or figure" ]
            (messages ~book:b (chapter b "c.md")));
      test "numbers nothing in an unnumbered chapter" (fun () ->
          let p = book_page (the_book ()) "book/chapters/preface.md" in
          equal
            (list (pair string string))
            [ ("readers", "Readers") ]
            (List.map (fun (a, h) -> (a, text_of_html h)) p.contents));
      test "reads § links as their targets' numbers" (fun () ->
          let p = book_page (the_book ()) "book/chapters/broad casting.md" in
          contains
            ~sub:"See §1.1.1, Chapter 1, Figure 1.1, §2.1, and Chapter 1."
            (text_of_html p.body));
      test "shows the index's lists as its contents, numbered" (fun () ->
          let b = the_book () in
          let p =
            render ~book:b
              (parse ~file:"book/index.md"
                 (List.assoc "book/index.md" book_files))
          in
          in_order
            ~subs:[ "Preface"; "1 Arrays"; "2 Broadcasting" ]
            (text_of_html p.body);
          not_contains ~sub:"1 Preface" (text_of_html p.body));
      test "links each page to its neighbours" (fun () ->
          let b = the_book () in
          let index =
            render ~book:b
              (parse ~file:"book/index.md"
                 (List.assoc "book/index.md" book_files))
          in
          let n href title : Quill_html.nav = { href; title } in
          let neighbours f =
            let p = book_page b f in
            (p.previous, p.next)
          in
          equal
            (pair (option nav) (option nav))
            (None, Some (n "u:chapters/preface.md" "Preface"))
            (index.previous, index.next);
          equal
            (pair (option nav) (option nav))
            (Some (n "u:../index.md" "Raven"), Some (n "u:arrays.md" "Arrays"))
            (neighbours "book/chapters/preface.md");
          equal
            (pair (option nav) (option nav))
            (Some (n "u:arrays.md" "Arrays"), None)
            (neighbours "book/chapters/broad casting.md"));
      test "rejects a § link to an unnumbered target" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n- [P](p.md)\n1. [A](a.md)\n");
              ("p.md", "# P\n\n#### Deep\n");
              ( "a.md",
                "# A\n\n[§](p.md) [§](p.md#deep) [§](index.md#b) [§](../x.md)\n"
              );
            ]
          in
          let b =
            match read_book ~files "index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          equal (list string)
            (List.init 4 (fun _ ->
                 "a § link names a numbered chapter, section or figure"))
            (messages ~book:b (chapter b "a.md")));
      test "reports what is wrong with the index, in file order" (fun () ->
          let files =
            [
              ( "index.md",
                "# B\n\n\
                 ```ocaml {.run}\n\
                 x\n\
                 ```\n\n\
                 - [A](a.md)\n\
                 - text\n\
                 - [M](m.md)\n\
                 - [O](../o.md)\n\
                 - [S](index.md)\n\
                 - [W](sub/..\\\\o.md)\n\n\
                 > quote\n\n\
                 1. [A again](a.md)\n" );
              ("a.md", "# A\n");
            ]
          in
          equal (list string)
            [
              "an index holds no cell";
              "an item of an index is one link to a chapter's .md file";
              "no such file";
              "a chapter lies in the index's directory or below it";
              "an index does not list itself";
              "a chapter's path separates its directories with /";
              "an index holds only headings, paragraphs and lists of chapters";
              "this chapter is listed twice";
            ]
            (book_errors ~files "index.md"));
      test "reports read, chapter, then anchor errors" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n- [A](a.md)\n- [C](c.md)\n- [M](m.md)\n");
              ("a.md", "# A\n\n[x](c.md#nope) [y](a.md#a)\n");
              ("c.md", "# C\n\n```\nopen\n");
            ]
          in
          equal (list string)
            [ "no such file"; "this fence is never closed: end it with ```" ]
            (book_errors ~files "index.md");
          let files =
            [
              ("index.md", "# B\n\n- [A](a.md)\n- [C](c.md)\n");
              ("a.md", "# A\n\n[x](c.md#nope) [y](a.md#a)\n");
              ("c.md", "# C\n");
            ]
          in
          equal (list string)
            [ "c.md has no anchor nope" ]
            (book_errors ~files "index.md"));
      test "rejects an index without a title" (fun () ->
          equal (list string) [ err_title ]
            (book_errors ~files:[ ("index.md", "- [A](a.md)\n") ] "index.md"));
      test "matches a page to the book by its normalized path" (fun () ->
          let files =
            [ ("./b/index.md", "# B\n\n1. [A](a.md)\n"); ("b/a.md", "# A\n") ]
          in
          let b =
            match read_book ~files "./b/index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          let index =
            render ~book:b (parse ~file:"b/index.md" "# B\n\n1. [A](a.md)\n")
          in
          equal (option string) (Some "A")
            (Option.map (fun (n : Quill_html.nav) -> n.title) index.next);
          equal (option string) (Some "1")
            (render ~book:b (parse ~file:"b/./x/../a.md" "# A\n")).number);
      test "refuses to render a page it does not hold" (fun () ->
          let b = the_book () in
          raises_match Exn.invalid_arg (fun () ->
              Quill_html.render ~book:b ~link:site (parse "# Other\n")));
    ]

(* Documents *)

let csp =
  "default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; \
   font-src 'self' data:; base-uri 'none'; form-action 'none'"

let small =
  String.concat "\n"
    [
      "# Small";
      "";
      "A page with *one* cell.";
      "";
      "## Code";
      "";
      "It adds[^n].";
      "";
      "```ocaml {.run}";
      "1 + 1";
      "```";
      "";
      "```output";
      "- : int = 2";
      "```";
      "";
      "> [!TIP]";
      "> Try it.";
      "";
      "[^n]: Twice.";
      "";
    ]

let document assets =
  Quill_html.document ~assets ~source:"small.md" (page small)

let quoted_urls s =
  List.map
    (fun i ->
      let start = i + String.length "url(\"" in
      String.sub s start (String.index_from s start '"' - start))
    (occurrences ~sub:"url(\"" s)

let documents =
  group "documents"
    [
      test "loads a script it is given, deferred, from its own origin"
        (fun () ->
          let d =
            Quill_html.document ~script:"/quill.js?t=a&b" ~assets:Embedded
              ~source:"small.md" (page small)
          in
          contains ~sub:"<script src=\"/quill.js?t=a&amp;b\" defer></script>" d;
          contains
            ~sub:
              (Printf.sprintf
                 "content=\"%s; script-src 'self'; connect-src 'self'\"" csp)
            d);
      test "is a page with a policy that allows no script" (fun () ->
          let d = document Embedded in
          starts_with ~prefix:"<!doctype html>" d;
          contains ~sub:(Printf.sprintf "content=\"%s\"" csp) d;
          not_contains ~sub:"<script" d);
      test "holds the title, lede, body and Source link" (fun () ->
          in_order
            ~subs:
              [
                "<title>Small</title>";
                "<meta name=\"description\" content=\"A page with one cell.\">";
                ">Small</h1>";
                "A page with <em>one</em> cell.";
                "data-cell=\"0\"";
                "href=\"small.md\">Source</a>";
              ]
            (document Embedded));
      test "embeds its fonts as data: URLs, under 300 KB" (fun () ->
          let d = document Embedded in
          let urls = quoted_urls d in
          equal int 5 (List.length urls);
          List.iter
            (fun u -> starts_with ~prefix:"data:font/woff2;base64," u)
            urls;
          let total = List.fold_left (fun n u -> n + String.length u) 0 urls in
          less int ~than:300_000 total);
      test "loads quill.css from the shared directory" (fun () ->
          let d =
            Quill_html.document
              ~assets:(Shared { dir = "../_quill" })
              ~source:"x.md" (page small)
          in
          contains ~sub:"<link rel=\"stylesheet\" href=\"../_quill/quill.css\">"
            d;
          not_contains ~sub:"url(" d);
      test "declares the language it is given, and none otherwise" (fun () ->
          let p = page small in
          contains ~sub:"<html lang=\"fr-CA\">"
            (Quill_html.document ~lang:"fr-CA" ~assets:Embedded ~source:"s.md" p);
          contains ~sub:"<html>" (document Embedded));
      test "escapes the parts of the page it is given" (fun () ->
          let p = { (page small) with number = Some "<3>"; title = "<T>" } in
          let d =
            Quill_html.document ~lang:"\"x" ~assets:Embedded ~source:"\"s" p
          in
          List.iter
            (fun sub -> contains ~sub d)
            [ "&lt;3&gt;"; "&lt;T&gt;"; "lang=\"&quot;x\""; "href=\"&quot;s\"" ];
          not_contains ~sub:"<3>" d);
      test "gives quill.css and every file it loads" (fun () ->
          let css = List.assoc "quill.css" Quill_html.files in
          let urls = quoted_urls css in
          equal int 5 (List.length urls);
          List.iter
            (fun u -> is_some ~msg:u (List.assoc_opt u Quill_html.files))
            urls);
      test "shows a small page" (fun () ->
          let d =
            Quill_html.document
              ~assets:(Shared { dir = "_quill" })
              ~source:"small.md" (page small)
          in
          expect d
          @@ __POS_OF__
               {|
            <!doctype html>
            <html>
            <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'">
            <meta name="color-scheme" content="light dark">
            <title>Small</title>
            <meta name="description" content="A page with one cell.">
            <link rel="stylesheet" href="_quill/quill.css">
            </head>
            <body>
            <main class="quill">
            <header>
            <h1 id="small">Small</h1>
            <p class="lede">A page with <em>one</em> cell.</p>
            </header>
            <h2 id="code">Code</h2>
            <p>It adds<sup class="note-ref"><a href="#fn.1" role="doc-noteref">1</a></sup>.</p>
            <aside class="notes">
            <div class="note" id="fn.1" role="doc-footnote"><span class="note-n">1</span><p>Twice.</p>
            </div>
            </aside>
            <div class="cell" data-cell="0">
            <pre class="code" tabindex="0"><code class="language-ocaml"><span class="hl-number">1</span> + <span class="hl-number">1</span>
            </code></pre>
            <div class="outputs"><pre class="output" tabindex="0"><samp>- : int = 2
            </samp></pre>
            </div>
            </div>
            <div class="alert tip" role="note">
            <p class="alert-title">Tip</p>
            <p>Try it.</p>
            </div>
            <footer><a href="small.md">Source</a></footer>
            </main>
            </body>
            </html>
            |});
    ]

(* Colours *)

(* The colour tokens of the first [:root] block after [marker] in [css]. *)
let tokens_after marker css =
  let from = List.hd (occurrences ~sub:marker css) in
  let start = List.find (fun i -> i >= from) (occurrences ~sub:":root {" css) in
  let block = String.sub css start (String.index_from css start '}' - start) in
  let token line =
    match String.split_on_char ':' (String.trim line) with
    | [ name; value ] when String.starts_with ~prefix:"--" name ->
        let value = String.trim value in
        let name = String.sub name 2 (String.length name - 2) in
        Some (name, String.sub value 0 (String.length value - 1))
    | _ -> None
  in
  List.filter_map token (String.split_on_char '\n' block)

(* WCAG 2.2's relative luminance and contrast ratio. *)
let luminance hex =
  let channel i =
    let c = float_of_int (int_of_string ("0x" ^ String.sub hex i 2)) /. 255. in
    if c <= 0.04045 then c /. 12.92 else Float.pow ((c +. 0.055) /. 1.055) 2.4
  in
  (0.2126 *. channel 1) +. (0.7152 *. channel 3) +. (0.0722 *. channel 5)

let contrast a b =
  let la = luminance a and lb = luminance b in
  (Float.max la lb +. 0.05) /. (Float.min la lb +. 0.05)

let css = List.assoc "quill.css" Quill_html.files

(* [colour_tokens css] is each token that a [color: var(--x)] declaration of
   [css] reads, following [--x: var(--y)] declarations to the tokens they
   read. *)
let colour_tokens css =
  let after sub =
    List.map (fun i -> i + String.length sub) (occurrences ~sub css)
  in
  let name i = String.sub css i (String.index_from css i ')' - i) in
  let declares i =
    let j = i - String.length "color: var(--" in
    j = 0 || String.contains " \n{;" css.[j - 1]
  in
  let rec expand x =
    match after ("--" ^ x ^ ": var(--") with
    | [] -> [ x ]
    | is -> List.concat_map (fun i -> expand (name i)) is
  in
  let used = List.filter declares (after "color: var(--") in
  List.sort_uniq compare (List.concat_map (fun i -> expand (name i)) used)

let control_tokens = [ "accent" ]

(* A token [--on-x] colours text on the fill [--x], and is checked on it
   alone. *)
let on_fill t = String.starts_with ~prefix:"on-" t
let page_text = List.filter (fun t -> not (on_fill t)) (colour_tokens css)

(* Each scheme overrides the light tokens: dark ones under the reader's
   preference, white backgrounds in print. *)
let schemes =
  let light = tokens_after ":root {" css in
  let over marker =
    let tokens = tokens_after marker css in
    tokens @ List.filter (fun (n, _) -> not (List.mem_assoc n tokens)) light
  in
  [
    ("light", light);
    ("dark", over "@media screen and (prefers-color-scheme: dark)");
    ("print", over "@media print");
  ]

let check_contrast ~minimum names (scheme, tokens) =
  let colour name =
    match List.assoc_opt name tokens with
    | Some c -> c
    | None -> failf "the %s scheme has no --%s" scheme name
  in
  List.iter
    (fun name ->
      List.iter
        (fun bg ->
          let msg = Printf.sprintf "%s: --%s on --%s" scheme name bg in
          at_least ~msg (float 1e-9) ~than:minimum
            (contrast (colour name) (colour bg)))
        [ "bg"; "surface" ])
    names

let colours =
  group "colours"
    [
      test "reads the colours of text from the stylesheet" (fun () ->
          let found = colour_tokens css in
          equal (list string) []
            (List.filter
               (fun t -> not (List.mem t found))
               [ "text"; "muted"; "accent"; "note"; "caution"; "hl-keyword" ]));
      cases "sets text at 4.5:1 on both backgrounds" ~id:fst schemes
        (check_contrast ~minimum:4.5 page_text);
      cases "sets text on a fill at 4.5:1 on the fill" ~id:fst schemes
        (fun (scheme, tokens) ->
          let fills = List.filter on_fill (colour_tokens css) in
          equal ~msg:"text on a fill" bool true (fills <> []);
          List.iter
            (fun t ->
              let fill = String.sub t 3 (String.length t - 3) in
              at_least
                ~msg:(Printf.sprintf "%s: --%s on --%s" scheme t fill)
                (float 1e-9) ~than:4.5
                (contrast (List.assoc t tokens) (List.assoc fill tokens)))
            fills);
      cases "sets controls at 3:1 on both backgrounds" ~id:fst schemes
        (check_contrast ~minimum:3. control_tokens);
    ]

let () =
  exit
    (run "quill_html"
       [
         highlight;
         pages;
         links;
         cells;
         marks;
         actions;
         controls;
         notes_and_alerts;
         rejections;
         escaping;
         books;
         documents;
         colours;
       ])
