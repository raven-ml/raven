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
let resolved url : (Quill_html.resolved, string) result =
  Ok { url; width = None }

let site (d : Quill_html.dest) = resolved ("u:" ^ d.path)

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
let occurrences ~sub s = List.rev (String.find_all ~sub List.cons s [])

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

let contents (p : Quill_html.page) =
  List.map
    (fun (h : Quill_html.heading) -> (h.level, h.anchor, text_of_html h.html))
    p.contents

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

(* [spans h] is each byte of the text of the HTML [h] and the classes of the
   spans that hold it, innermost first. *)
let spans h =
  let n = String.length h in
  let class_of tag =
    match occurrences ~sub:"class=\"" tag with
    | [] -> ""
    | i :: _ ->
        let i = i + String.length "class=\"" in
        String.sub tag i (String.index_from tag i '"' - i)
  in
  let rec loop i stack acc =
    if i >= n then List.rev acc
    else if h.[i] = '<' then
      let j = String.index_from h i '>' in
      let tag = String.sub h (i + 1) (j - i - 1) in
      if tag = "/span" then loop (j + 1) (List.tl stack) acc
      else loop (j + 1) (class_of tag :: stack) acc
    else if h.[i] = '&' then
      loop (String.index_from h i ';' + 1) stack (stack :: acc)
    else loop (i + 1) stack (stack :: acc)
  in
  loop 0 [] []

(* [colours h] is the [hl-] class that colours each byte of [h]'s text, or
   [""]. *)
let colours h =
  let hl c = String.starts_with ~prefix:"hl-" c in
  List.map
    (fun stack -> Option.value ~default:"" (List.find_opt hl stack))
    (spans h)

(* [underline h] is the text of [h] that its [error-at] span holds. *)
let underline h =
  let text = text_of_html h in
  let held = List.map (List.mem "error-at") (spans h) in
  String.concat ""
    (List.filteri
       (fun i _ -> List.nth held i)
       (List.init (String.length text) (fun i -> String.make 1 text.[i])))

let highlight =
  group "highlight"
    [
      prop "keeps the text of arbitrary bytes" Gen.string (fun s ->
          equal string s (text_of_html (Quill_html.highlight s)));
      prop "keeps the text of OCaml" ocaml (fun s ->
          let h = Quill_html.highlight s in
          cover "a comment" (String.includes ~affix:"hl-comment" h);
          cover "a string" (String.includes ~affix:"hl-string" h);
          cover "a keyword" (String.includes ~affix:"hl-keyword" h);
          equal string s (text_of_html h));
      cases "colours a token of its kind as one span" ~id:fst tokens
        (fun (s, kind) ->
          let span = Printf.sprintf "<span class=\"hl-%s\">" kind in
          equal string (span ^ escape s ^ "</span>") (Quill_html.highlight s));
      test "leaves names and operators as text" (fun () ->
          equal string "x |&gt; f.y" (Quill_html.highlight "x |> f.y"));
      prop "underlines the bytes an error names, and colours them as without"
        (Gen.triple ocaml Gen.nat Gen.nat) (fun (s, a, b) ->
          let n = String.length s in
          let a = if n = 0 then 0 else a mod n in
          let b = if n = 0 then 0 else a + 1 + (b mod (n - a)) in
          let h = Quill_html.highlight ~error:(a, b) s in
          let c = Array.of_list (colours (Quill_html.highlight s)) in
          cover "an underline that starts inside a coloured token"
            (a > 0 && a < n && c.(a) <> "" && c.(a - 1) = c.(a));
          equal ~msg:"the text" string s (text_of_html h);
          equal ~msg:"the colours" (list string)
            (colours (Quill_html.highlight s))
            (colours h);
          equal ~msg:"the underline" string
            (String.sub s a (b - a))
            (underline h));
      test "underlines nothing outside the source" (fun () ->
          equal string
            (Quill_html.highlight "let x")
            (Quill_html.highlight ~error:(7, 9) "let x"));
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
      test "lists the ## and ### headings as contents" (fun () ->
          let p =
            page "# T\n\n## A\n\nx\n\n### B\n\n#### D\n\n## C `x`\n\n## A\n"
          in
          equal
            (list (triple int string string))
            [ (2, "a", "A"); (3, "b", "B"); (2, "c-x", "C x"); (2, "a-1", "A") ]
            (contents p));
      test "keeps links, images and footnote references out of the contents"
        (fun () ->
          let p =
            page
              "# T\n\n\
               Lede.\n\n\
               ## A[^n] [l](x.md) <https://a.org> ![i](p.png) <!-- c -->\n\n\
               [^n]: N.\n"
          in
          let html = (List.hd p.contents).html in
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
    resolved ("u:" ^ d.path)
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
            resolved "x"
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
            ~subs:
              [
                "data-cell=\"3\"";
                "<pre class=\"error\" tabindex=\"0\"><samp>";
                "Error: wrong type";
              ]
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

(* Outputs and figures *)

let hex2 = "fedcba9876543210fedcba9876543210"
let figure_of_hex h = Printf.sprintf "![a figure](nb.figures/%s.svg)" h

(* [one_cell ?attrs outputs] is a page of one cell, of attributes [attrs] after
   [.run], whose region holds [outputs], given as stored blocks. *)
let one_cell ?(attrs = "") outputs =
  page
    (String.concat "\n\n"
       (("# T\n\nLede.\n\n```ocaml {.run" ^ attrs ^ "}\nx\n```") :: outputs)
    ^ "\n")

let output_fence s = "```output\n" ^ s ^ "```"

(* [titled title h] is the stored figure of digest [h] whose alt text is
   [title]. *)
let titled title h = Printf.sprintf "![%s](nb.figures/%s.svg)" title h

let outputs_and_figures =
  group "outputs and figures"
    [
      cases "shows a text of up to three lines as a result, unboxed"
        ~id:String.escaped
        [
          "val x : int = 1\n";
          "a\tb\n";
          "- : string = \"\"\n";
          "val points : Hugin.t = <abstr>\nval truth : Hugin.t = <abstr>\n";
          "a\nb\nc\n";
        ] (fun text ->
          let p = one_cell [ output_fence text ] in
          contains
            ~sub:
              (Printf.sprintf
                 "<pre class=\"result\" tabindex=\"0\"><samp>%s</samp></pre>"
                 (escape text))
            p.body;
          not_contains ~sub:"class=\"output\"" p.body);
      cases "shows a longer text in a box" ~id:String.escaped
        [ "a\nb\nc\nd\n"; "val xs : int list =\n  [1;\n   2;\n   3]\n" ]
        (fun text ->
          let p = one_cell [ output_fence text ] in
          contains
            ~sub:
              (Printf.sprintf
                 "<pre class=\"output\" tabindex=\"0\"><samp>%s</samp></pre>"
                 (escape text))
            p.body;
          not_contains ~sub:"class=\"result\"" p.body);
      cases "counts the lines of a text taller than its box" ~id:fst
        [
          ("15 lines", (15, None));
          ( "16 lines",
            (16, Some "<p class=\"lines\" data-more=\"1\">16 lines</p>") );
          ( "200 lines",
            (200, Some "<p class=\"lines\" data-more=\"185\">200 lines</p>") );
        ]
        (fun (_, (n, note)) ->
          let lines k =
            String.concat "" (List.init k (Printf.sprintf "%d\n"))
          in
          let p = one_cell [ output_fence (lines n) ] in
          match note with
          | None ->
              not_contains ~sub:"class=\"lines\"" p.body;
              not_contains ~sub:"excerpt" p.body
          | Some note ->
              in_order
                ~subs:
                  [
                    Printf.sprintf
                      "<pre class=\"output\" \
                       tabindex=\"0\"><samp>%s</samp></pre>"
                      (lines n);
                    Printf.sprintf
                      "<pre class=\"output excerpt\" \
                       aria-hidden=\"true\"><samp>%s</samp></pre>"
                      (lines 15);
                    note;
                  ]
                p.body);
      test "gives an image the natural width its caller knows" (fun () ->
          let link (d : Quill_html.dest) : (Quill_html.resolved, string) result
              =
            let width =
              if String.ends_with ~suffix:(hex ^ ".svg") d.path then Some 653.
              else None
            in
            Ok { url = "u:" ^ d.path; width }
          in
          let p =
            require_ok ~pp:pp_errors
              (Quill_html.render ~link
                 (parse
                    ("# T\n\nLede.\n\n```ocaml {.run}\nx\n```\n\n"
                   ^ figure_of_hex hex ^ "\n\n" ^ figure_of_hex hex2 ^ "\n")))
          in
          contains ~sub:"alt=\"a figure\" style=\"--natural: 653px\">" p.body;
          equal int 1 (List.length (occurrences ~sub:"--natural" p.body)));
      cases
        "gives a frame its floor, and a tab stop when it can scroll on a 320 \
         px screen"
        ~id:(fun (w, attrs, _) ->
          Printf.sprintf "%s%s"
            (Option.fold ~none:"unknown" ~some:string_of_float w)
            attrs)
        [
          (None, "", [ "<div class=\"frame\">"; "<div class=\"frame\">" ]);
          ( Some 386.,
            "",
            [
              "<div class=\"frame\" style=\"--floor: 289.5px\">";
              "<div class=\"frame\">";
            ] );
          ( Some 387.,
            "",
            [
              "<div class=\"frame\" tabindex=\"0\" style=\"--floor: 290.25px\">";
              "<div class=\"frame\">";
            ] );
          ( Some 2000.,
            "",
            [
              "<div class=\"frame\" tabindex=\"0\" style=\"--floor: 1500px\">";
              "<div class=\"frame\">";
            ] );
          ( Some 386.,
            " caption=\"Two\"",
            [ "<div class=\"frame\" style=\"--floor: 289.5px\">" ] );
          ( Some 387.,
            " caption=\"Two\"",
            [
              "<div class=\"frame\" tabindex=\"0\" style=\"--floor: 290.25px\">";
            ] );
        ]
        (fun (width, attrs, expected) ->
          let link (d : Quill_html.dest) : (Quill_html.resolved, string) result
              =
            let width =
              if String.ends_with ~suffix:(hex ^ ".svg") d.path then width
              else None
            in
            Ok { url = "u:" ^ d.path; width }
          in
          let p =
            require_ok ~pp:pp_errors
              (Quill_html.render ~link
                 (parse
                    ("# T\n\nLede.\n\n```ocaml {.run" ^ attrs ^ "}\nx\n```\n\n"
                   ^ figure_of_hex hex ^ "\n\n" ^ figure_of_hex hex2 ^ "\n")))
          in
          let tag i =
            String.sub p.body i (String.index_from p.body i '>' - i + 1)
          in
          equal (list string) expected
            (List.map tag (occurrences ~sub:"<div class=\"frame\"" p.body)));
      test "shows a captioned cell's figures together, at the first" (fun () ->
          let p =
            one_cell ~attrs:" #rates caption=\"Three rates\""
              [
                output_fence "before\n";
                figure_of_hex hex;
                output_fence "between\nlines\n";
                figure_of_hex hex2;
              ]
          in
          in_order
            ~subs:
              [
                "before";
                "<figure id=\"rates\"><div class=\"frame\">";
                Printf.sprintf "nb.figures/%s.svg" hex;
                Printf.sprintf "nb.figures/%s.svg" hex2;
                "</div><figcaption>";
                "Three rates";
                "</figure>";
                "between";
              ]
            p.body;
          equal int 1 (List.length (occurrences ~sub:"<figure" p.body)));
      test "makes a .states cell's figures a group, its titles on buttons"
        (fun () ->
          let p =
            one_cell ~attrs:" .states #rates caption=\"Two rates\""
              [
                output_fence "before\n";
                titled "lr = 0.05" hex;
                titled "lr < 1" hex2;
              ]
          in
          in_order
            ~subs:
              [
                "before";
                "<figure id=\"rates\" class=\"states\">";
                "<div class=\"switch\" role=\"radiogroup\" aria-label=\"Figure \
                 shown\">";
                "<button type=\"button\" role=\"radio\" aria-checked=\"true\" \
                 tabindex=\"0\">lr = 0.05</button>";
                "<button type=\"button\" role=\"radio\" aria-checked=\"false\" \
                 tabindex=\"-1\">lr &lt; 1</button>";
                "</div><div class=\"frame\">";
                Printf.sprintf
                  "<img class=\"shown\" src=\"u:nb.figures/%s.svg\" alt=\"lr = \
                   0.05\">"
                  hex;
                Printf.sprintf
                  "<img src=\"u:nb.figures/%s.svg\" alt=\"lr &lt; 1\">" hex2;
                "</div><figcaption>";
                "Two rates";
                "</figcaption></figure>";
              ]
            p.body;
          equal ~msg:"the page has controls" bool true p.controls);
      cases
        "shows a .states cell's figures as one figure when they make no group"
        ~id:(String.concat ", ")
        [
          [ "lr = 1" ];
          [ "lr = 1"; "lr = 1" ];
          [ "lr = 1"; "" ];
          [ "a"; "b"; "a" ];
        ]
        (fun titles ->
          let hexes = [ hex; hex2; hex ] in
          let p =
            one_cell ~attrs:" .states caption=\"Rates\""
              (List.mapi (fun i t -> titled t (List.nth hexes i)) titles)
          in
          contains ~sub:"<figure><div class=\"frame\"><img src=" p.body;
          not_contains ~sub:"switch" p.body;
          not_contains ~sub:"shown" p.body);
      test "leaves an unlabelled cell's figures as images, each in a frame"
        (fun () ->
          let p = one_cell [ figure_of_hex hex; figure_of_hex hex2 ] in
          not_contains ~sub:"<figure" p.body;
          equal int 2 (List.length (occurrences ~sub:"<img" p.body));
          equal int 2
            (List.length (occurrences ~sub:"<div class=\"frame\"><img" p.body)));
      test "makes an image alone with a title an authored figure" (fun () ->
          let p =
            page
              "# T\n\nLede.\n\n![The bowl](bowl.svg \"The loss & its bowl\")\n"
          in
          in_order
            ~subs:
              [
                "<figure><div class=\"frame\">";
                "<img src=\"u:bowl.svg\" alt=\"The bowl\">";
                "</div><figcaption>";
                "Figure 1";
                "The loss &amp; its bowl";
                "</figcaption></figure>";
              ]
            p.body;
          not_contains ~sub:"title=" p.body;
          not_contains ~sub:"<p><img" p.body);
      cases "leaves other images inline" ~id:String.escaped
        [
          "![The bowl](bowl.svg)\n";
          "See ![The bowl](bowl.svg \"Bowl\").\n";
          "- ![The bowl](bowl.svg \"Bowl\")\n";
          "> ![The bowl](bowl.svg \"Bowl\")\n";
        ] (fun md ->
          let p = page ("# T\n\nLede.\n\n" ^ md) in
          not_contains ~sub:"<figure" p.body;
          contains ~sub:"<img src=\"u:bowl.svg\"" p.body);
      test "numbers captioned figures of cells and authors in order" (fun () ->
          let p =
            page
              (String.concat "\n"
                 [
                   "# T";
                   "";
                   "Lede.";
                   "";
                   "![a](a.svg \"First\")";
                   "";
                   "```ocaml {.run #c caption=\"Second\"}";
                   "x";
                   "```";
                   "";
                   figure_line;
                   "";
                   "```ocaml {.run #d}";
                   "x";
                   "```";
                   "";
                   figure_line;
                   "";
                   "![b](b.svg \"Third\")";
                   "";
                   "See [§](#c).";
                   "";
                 ])
          in
          let body = text_of_html p.body in
          in_order
            ~subs:
              [
                "Figure 1 First";
                "Figure 2 Second";
                "Figure 3 Third";
                "See Figure 2.";
              ]
            body;
          equal int 3 (List.length (occurrences ~sub:"<figcaption>" p.body)));
    ]

(* Marks *)

let marked_page marks =
  match Quill_html.render ~marks ~link:site (parse cells_notebook) with
  | Ok p -> p
  | Error es -> failf "the notebook does not render:@\n%a" pp_errors es

(* A mark's reason is one line of text: its state, then why. *)
let mark_rows =
  [
    (Quill_html.Running, "running", "Running");
    (Queued, "queued", "Queued");
    (Stale "", "stale", "Stale");
    (Stale "lr was set to 0.5", "stale", "Stale · lr was set to 0.5");
    (Blocked "cell <1>", "blocked", "Blocked by cell &lt;1&gt;");
    ( Off_file "cell 1 was stopped",
      "off-file",
      "Off the file · cell 1 was stopped" );
    (Stopped, "stopped", "Stopped");
  ]

let why n text =
  Printf.sprintf "<span class=\"why\" id=\"why-%d\">%s</span>" n text

let hidden_why n text =
  Printf.sprintf "<span class=\"why hidden\" id=\"why-%d\">%s</span>" n text

let marks =
  group "marks"
    [
      cases
        "set the marked cell's data-mark and start its outputs with its reason"
        ~id:(fun (_, _, text) -> text)
        mark_rows
        (fun (mark, kind, text) ->
          let p = marked_page [ (1, mark) ] in
          let c = List.nth p.cells 1 in
          starts_with
            ~prefix:
              (Printf.sprintf
                 "<div class=\"cell\" data-cell=\"1\" data-mark=\"%s\">" kind)
            c;
          in_order
            ~subs:[ "<div class=\"outputs\"><p class=\"state\">"; why 1 text ]
            c;
          List.iteri
            (fun i c -> if i <> 1 then not_contains ~sub:"data-mark" c)
            p.cells);
      test "leave a page without marks as it was" (fun () ->
          equal (list string) (page cells_notebook).cells (marked_page []).cells);
      test
        "show a time after the reason, a time alone unmarked, and a stop's in \
         it" (fun () ->
          match
            Quill_html.render
              ~marks:[ (1, Stale "cell 1 changed"); (3, Stopped) ]
              ~times:[ (1, 0.25); (2, 75.); (3, 12.) ]
              ~link:site (parse cells_notebook)
          with
          | Error es -> failf "the notebook does not render:@\n%a" pp_errors es
          | Ok p ->
              contains
                ~sub:
                  ("<p class=\"state\">"
                  ^ why 1 "Stale · cell 1 changed"
                  ^ "<span class=\"time\">0.2 s</span></p>")
                (List.nth p.cells 1);
              contains
                ~sub:
                  "<p class=\"state\"><span class=\"time\">1 min 15 \
                   s</span></p>"
                (List.nth p.cells 2);
              not_contains ~sub:"data-mark" (List.nth p.cells 2);
              contains
                ~sub:
                  ("<p class=\"state\">" ^ why 3 "Stopped after 12 s" ^ "</p>")
                (List.nth p.cells 3));
      test "join a range of one state, its reason once at its head" (fun () ->
          let p =
            marked_page
              [
                (0, Stale "cell 1 changed");
                (1, Stale "cell 1 changed");
                (2, Stale "edited since it ran");
                (3, Blocked "cell 3");
              ]
          in
          let c i = List.nth p.cells i in
          not_contains ~sub:"data-joined" (c 0);
          contains ~sub:(why 0 "Stale · cell 1 changed") (c 0);
          contains ~sub:"data-mark=\"stale\" data-joined>" (c 1);
          contains ~sub:(hidden_why 1 "Stale · cell 1 changed") (c 1);
          contains ~sub:"data-mark=\"stale\" data-joined>" (c 2);
          contains ~sub:(why 2 "Stale · edited since it ran") (c 2);
          contains ~sub:"data-mark=\"blocked\">" (c 3);
          contains ~sub:(why 3 "Blocked by cell 3") (c 3));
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
                    Printf.sprintf "role=\"group\" aria-label=\"Cell %d\"" n;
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
      test "give a range's head Run to here, to the range's last cell"
        (fun () ->
          let stale = Quill_html.Stale "cell 1 changed" in
          let p =
            match
              Quill_html.render ~actions:true
                ~marks:[ (1, stale); (2, stale); (3, Quill_html.Running) ]
                ~link:site (parse cells_notebook)
            with
            | Ok p -> p
            | Error es ->
                failf "the notebook does not render:@\n%a" pp_errors es
          in
          let to_here = "class=\"to\"" in
          contains
            ~sub:
              "<button type=\"button\" class=\"to\" data-to=\"2\" \
               aria-label=\"Run to cell 3\">Run to here</button>"
            (List.nth p.cells 1);
          not_contains ~sub:to_here (List.nth p.cells 2);
          not_contains ~sub:to_here (List.nth p.cells 3);
          contains ~sub:"aria-describedby=\"why-1\"" (List.nth p.cells 1);
          contains ~sub:"aria-describedby=\"why-2\"" (List.nth p.cells 2));
      test
        "give a blocked range's head Edit for the cell that failed, and its \
         cells no time" (fun () ->
          let blocked = Quill_html.Blocked "cell 2" in
          let p =
            match
              Quill_html.render ~actions:true
                ~marks:[ (2, blocked); (3, blocked) ]
                ~times:[ (1, 0.5); (2, 4.8); (3, 1.2) ]
                ~link:site (parse cells_notebook)
            with
            | Ok p -> p
            | Error es ->
                failf "the notebook does not render:@\n%a" pp_errors es
          in
          let head = List.nth p.cells 2 in
          contains
            ~sub:
              "<button type=\"button\" class=\"to\" data-edit=\"1\">Edit cell \
               2</button>"
            head;
          not_contains ~sub:"Run to here" head;
          not_contains ~sub:"class=\"time\"" head;
          not_contains ~sub:"class=\"time\"" (List.nth p.cells 3));
      test "offer code and text below each cell" (fun () ->
          let p = acting cells_notebook in
          List.iteri
            (fun i c ->
              in_order
                ~subs:
                  [
                    Printf.sprintf
                      "aria-label=\"Add a cell below cell %d\">+ Code</button>"
                      (i + 1);
                    Printf.sprintf
                      "class=\"text\" aria-label=\"Add text below cell %d\">+ \
                       Text</button>"
                      (i + 1);
                  ]
                c)
            p.cells);
      test "underline the bytes of a cell's error, described by the error"
        (fun () ->
          match
            Quill_html.render ~actions:true
              ~errors:[ (3, (0, 1)) ]
              ~link:site (parse cells_notebook)
          with
          | Error es -> failf "the notebook does not render:@\n%a" pp_errors es
          | Ok p ->
              let c = List.nth p.cells 3 in
              in_order
                ~subs:
                  [
                    "aria-describedby=\"error-3\"";
                    "<pre class=\"code\" data-error=\"0-1\">";
                    "<span class=\"error-at\" aria-describedby=\"error-3\">";
                    "<pre class=\"error\" tabindex=\"0\" id=\"error-3\">";
                  ]
                c);
      test "end a page without cells with an add" (fun () ->
          let p = acting "# T\n\nProse.\n" in
          contains ~sub:"class=\"add\" aria-label=\"Add a cell\"" p.body);
      test "add nothing without actions" (fun () ->
          not_contains ~sub:"class=\"add\"" (page "# T\n\nProse.\n").body);
    ]

(* Prose *)

let prose_notebook =
  "# T\n\n\
   The lede.\n\n\
   More.\n\n\
   ```ocaml {.run}\n\
   let x = 1\n\
   ```\n\n\
   ```ocaml {.run}\n\
   let y = 2\n\
   ```\n\n\
   See <!-- a comment --> [OCaml](https://ocaml.org) & *more*.\n"

let prose_page =
  group "prose"
    [
      test "wraps each block of a live page, its text in a template" (fun () ->
          let p = acting prose_notebook in
          equal ~msg:"blocks" int 3 (List.length p.prose);
          List.iteri
            (fun k b ->
              starts_with
                ~prefix:
                  (Printf.sprintf
                     "<div class=\"prose\" data-prose=\"%d\" role=\"group\" \
                      aria-label=\"Text\""
                     k)
                b;
              contains ~sub:b p.body)
            p.prose;
          contains
            ~sub:
              "<template>See &lt;!-- a comment --&gt; \
               [OCaml](https://ocaml.org) &amp; *more*.</template></div>"
            (List.nth p.prose 2));
      test "holds the title and lede in the first block, once" (fun () ->
          let p = acting prose_notebook in
          in_order
            ~subs:[ "<header>"; "<h1 id=\"t\">T</h1>"; "The lede."; "More." ]
            (List.hd p.prose);
          let html = Quill_html.document ~assets:Embedded ~source:"nb.md" p in
          equal ~msg:"titles" int 1 (List.length (occurrences ~sub:"<h1" html)));
      test "hides an empty block" (fun () ->
          let p = acting prose_notebook in
          contains ~sub:"aria-label=\"Text\" hidden>" (List.nth p.prose 1);
          not_contains ~sub:"hidden>" (List.nth p.prose 2));
      test "renders a block as the static page does" (fun () ->
          let live = List.nth (acting prose_notebook).prose 2 in
          let inner =
            String.sub live
              (String.index live '>' + 2)
              (List.hd (occurrences ~sub:"<template>" live)
              - String.index live '>' - 2)
          in
          contains ~sub:inner (page prose_notebook).body);
      test "leaves a static page unwrapped" (fun () ->
          let p = page prose_notebook in
          equal ~msg:"blocks" (list string) [] p.prose;
          not_contains ~sub:"class=\"prose\"" p.body);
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
      cases "titles an alert by the strong emphasis that starts it"
        ~id:String.escaped
        [
          "> [!WARNING]\n\
           > **Above 0.82 it *diverges*.** Every step overshoots.\n";
          "> [!WARNING]\n\
           >\n\
           > **Above 0.82 it *diverges*.**\n\
           > Every step overshoots.\n";
        ] (fun md ->
          let p = page ("# T\n\nLede.\n\n" ^ md) in
          in_order
            ~subs:
              [
                "<div class=\"alert warning\" role=\"note\">";
                "<p class=\"alert-title\"><span class=\"kind\">Warning</span> \
                 <span class=\"title\">Above 0.82 it \
                 <em>diverges</em>.</span></p>";
                "<p>Every step overshoots.</p>";
              ]
            p.body;
          equal int 1 (List.length (occurrences ~sub:"diverges" p.body)));
      test "titles an alert by strong emphasis alone in its paragraph"
        (fun () ->
          let p =
            page "# T\n\nLede.\n\n> [!TIP]\n> **Fewer steps**\n>\n> Body.\n"
          in
          in_order
            ~subs:
              [ "<span class=\"title\">Fewer steps</span></p>"; "<p>Body.</p>" ]
            p.body);
      cases "titles an alert by its kind alone otherwise"
        ~id:(fun (md, _) -> String.escaped md)
        [
          ( "> [!NOTE]\n> It is *not* **bold**.\n",
            "<p>It is <em>not</em> <strong>bold</strong>.</p>" );
          ( "> [!NOTE]\n> **Never** run this.\n",
            "<p><strong>Never</strong> run this.</p>" );
          ( "> [!NOTE]\n> **Never**\n> run this.\n",
            "<p><strong>Never</strong>\nrun this.</p>" );
        ]
        (fun (md, body) ->
          let p = page ("# T\n\nLede.\n\n" ^ md) in
          contains ~sub:"<p class=\"alert-title\">Note</p>" p.body;
          contains ~sub:body p.body);
      test "keeps a quote whose marker has text after it" (fun () ->
          let p = page "# T\n\n> [!NOTE] Careful.\n" in
          contains ~sub:"<blockquote>" p.body;
          contains ~sub:"[!NOTE] Careful." p.body);
    ]

(* Math *)

let math_error s =
  match errors (parse s) with
  | [ e ] -> (e.loc.first_line, e.loc.first, e.loc.last, e.message)
  | es -> failf "%S: %d errors" s (List.length es)

let fraction = "<mfrac><mi>a</mi><mi>b</mi></mfrac>"

(* A displayed equation as {!untabbed} shows it. *)
let equation ?(attrs = "") ?(number = "") body =
  Printf.sprintf
    "<div class=\"equation\"%s><div class=\"eq-row\"><div \
     class=\"formula\"><math display=\"block\">%s</math></div>%s</div></div>"
    attrs body number

(* [untabbed html] is [html] without its formulas' tab stops, which follow a
   formula's estimated width. *)
let untabbed html =
  let formula = "class=\"formula\"" and tab = " tabindex=\"0\"" in
  let at i pre =
    i + String.length pre <= String.length html
    && String.sub html i (String.length pre) = pre
  in
  let b = Buffer.create (String.length html) in
  let rec go i =
    if i >= String.length html then Buffer.contents b
    else if at i formula && at (i + String.length formula) tab then (
      Buffer.add_string b formula;
      go (i + String.length formula + String.length tab))
    else (
      Buffer.add_char b html.[i];
      go (i + 1))
  in
  go 0

let eq_number n = Printf.sprintf "<span class=\"eq-number\">(%s)</span>" n

let math =
  group "math"
    [
      test "renders inline math as MathML" (fun () ->
          let p = page "# T\n\nLede.\n\nSo $`x^2`$ and $`` a`b ``$ hold.\n" in
          contains ~sub:"So <math><msup><mi>x</mi><mn>2</mn></msup></math> and"
            p.body;
          contains ~sub:"<math><mi>a</mi><mi>`</mi><mi>b</mi></math> hold"
            p.body;
          equal bool true p.math);
      test
        "shows cut inline math as hidden pieces after its whole, which a wide \
         piece's tab stop names" (fun () ->
          let p = page "# T\n\nLede.\n\nSo $`a=b`$ holds.\n" in
          let whole =
            "<math><mi>a</mi><mo form=\"infix\">=</mo><mi>b</mi></math>"
          in
          let id =
            "math-" ^ String.sub (Digest.to_hex (Digest.string whole)) 0 8
          in
          contains
            ~sub:
              (Printf.sprintf
                 "So <math class=\"whole\" id=\"%s\"><mi>a</mi><mo \
                  form=\"infix\">=</mo><mi>b</mi></math><math \
                  aria-hidden=\"true\"><mi>a</mi><mo \
                  form=\"infix\">=</mo></math><math \
                  aria-hidden=\"true\"><mi>b</mi></math> holds"
                 id)
            p.body;
          let sum n = String.concat "" (List.init n (fun _ -> "x")) in
          let wide = page ("# T\n\nLede.\n\nSo $`" ^ sum 40 ^ "`$ holds.\n") in
          contains ~sub:"So <span class=\"scroll\" tabindex=\"0\"><math>"
            wide.body;
          let cut =
            page ("# T\n\nLede.\n\nSo $`a = " ^ sum 40 ^ "`$ holds.\n")
          in
          in_order
            ~subs:
              [
                "<math class=\"whole\" id=\"math-";
                "<span class=\"scroll\" tabindex=\"0\" role=\"group\" \
                 aria-labelledby=\"math-";
                "<math aria-hidden=\"true\"><mi>x</mi>";
              ]
            cut.body);
      test "shows no math on a page without it" (fun () ->
          let p = page "# T\n\nLede.\n\nA price, \\$5, and `$x$` in code.\n" in
          not_contains ~sub:"<math" p.body;
          contains ~sub:"A price, $5, and <code>$x$</code> in code." p.body;
          equal bool false p.math);
      test "shows math in the lede and in headings" (fun () ->
          let p = page "# The $`n`$ page\n\nOf $`k`$.\n\n## Size $`m`$\n" in
          equal string "The n page" p.title;
          equal (option string)
            (Some "Of <span class=\"glue\"><math><mi>k</mi></math>.</span>")
            p.lede;
          contains ~sub:"Size <math><mi>m</mi></math></h2>" p.body;
          equal bool true p.math);
      test "shows a title's math in its heading, and its TeX as text" (fun () ->
          let p =
            page "# Why $`\\frac{1}{n}`$\n\nLede.\n\n## Size $`\\sqrt{x}`$\n"
          in
          let frac = "<math><mfrac><mn>1</mn><mi>n</mi></mfrac></math>" in
          equal string "Why \\frac{1}{n}" p.title;
          equal string ("Why " ^ frac) p.title_html;
          equal (list string) [ "Size \\sqrt{x}" ]
            (List.map (fun (h : Quill_html.heading) -> h.html) p.contents);
          equal bool true p.math;
          let d = Quill_html.document ~assets:Embedded ~source:"t.md" p in
          contains ~sub:"<title>Why \\frac{1}{n}</title>" d;
          contains ~sub:(">Why " ^ frac ^ "</h1>") d);
      test "shows a math span it reads as text as its source" (fun () ->
          let p = page "# T\n\nLede.\n\nFrom $$ x $$ on.\n" in
          contains ~sub:"<p>From $$ x $$ on.</p>" p.body;
          equal bool false p.math);
      test "renders a math fence as a displayed equation" (fun () ->
          let p = page "# T\n\n```math\n\\frac{a}\n  {b}\n```\n" in
          contains ~sub:(equation fraction) (untabbed p.body);
          equal bool true p.math);
      test
        "makes an equation a tab stop where it may not fit the narrowest column"
        (fun () ->
          let tab tex =
            let body = (page ("# T\n\n```math\n" ^ tex ^ "\n```\n")).body in
            String.includes ~affix:"tabindex" body
          in
          let sum n = String.concat "+" (List.init n (fun _ -> "x")) in
          equal ~msg:"x" bool false (tab "x");
          equal ~msg:"8 terms, about 220 px" bool false (tab (sum 8));
          equal ~msg:"10 terms, about 280 px" bool true (tab (sum 10));
          equal ~msg:"40 terms" bool true (tab (sum 40)));
      test "numbers labelled equations alone, in order" (fun () ->
          let p =
            page
              "# T\n\n\
               ```math {#eq-a}\n\
               x\n\
               ```\n\n\
               ```math\n\
               y\n\
               ```\n\n\
               ```math {#eq-b}\n\
               \\frac{a}{b}\n\
               ```\n\n\
               See [§](#eq-b) and [§](#eq-a).\n"
          in
          in_order
            ~subs:
              [
                equation ~attrs:" id=\"eq-a\"" ~number:(eq_number "1")
                  "<mi>x</mi>";
                equation "<mi>y</mi>";
                equation ~attrs:" id=\"eq-b\"" ~number:(eq_number "2") fraction;
                "<a href=\"#eq-b\" class=\"ref\">Equation 2</a> and <a \
                 href=\"#eq-a\" class=\"ref\">Equation 1</a>";
              ]
            (untabbed p.body));
      cases "reports a formula's error at its line and columns" ~id:fst
        [
          ("# T\n\nSo $`x^`$.\n", (3, 6, 7, "^ needs an argument after it"));
          ("# T\n\nSo $`` x^ ``$.\n", (3, 8, 9, "^ needs an argument after it"));
          ( "# T\n\nOne\n$`\\frac{a}\n{\\label{b}}`$\n",
            ( 5,
              1,
              7,
              "quill's math has no \\label: label a displayed equation on its \
               fence, ```math {#eq-x}" ) );
          ( "# T\n\n```math\nx\n  \\operatorname{f}\n```\n",
            ( 5,
              2,
              15,
              "quill's math has no \\operatorname: write an upright name as \
               \\mathrm{name}" ) );
          ( "# T\n\n> ```math\n> \\left(x\n> ```\n",
            (4, 2, 7, "this \\left is never closed by \\right") );
        ]
        (fun (s, expected) ->
          equal (quad int int int string) expected (math_error s));
      test "reports an error in a heading's math once" (fun () ->
          equal int 1 (List.length (errors (parse "# T\n\n## A $`\\foo`$\n"))));
    ]

(* Rejections *)

let err_title = "a page starts with its title, a # heading"

let rejections =
  group "rejections"
    [
      cases "rejects a notebook that does not start with a # heading"
        ~id:(Printf.sprintf "%S")
        [ ""; "Text.\n\n# T\n"; "## T\n"; "---\n\n# T\n" ] (fun s ->
          equal (list string) [ err_title ] (messages (parse s)));
      test "accepts a setext title" (fun () ->
          equal string "T" (page "T\n=\n").title);
      test
        "rejects a § link outside a book to anything but a figure or an \
         equation" (fun () ->
          equal (list string)
            (List.init 3 (fun _ ->
                 "outside a book, a § link names a captioned figure's cell or \
                  a labelled equation"))
            (messages
               (parse
                  "# T\n\n\
                   ## A\n\n\
                   ```ocaml {.run #c}\n\
                   x\n\
                   ```\n\n\
                   [§](#a) [§](#c) [§](other.md#f)\n")));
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
  List.exists
    (fun affix -> String.includes ~affix s)
    [ "<"; "&"; "\""; "</"; "-->" ]

(* [elements ~start ~stop h] is the text of each part of [h] between [start] and
   the next [stop]. *)
let elements ~start ~stop h =
  List.map
    (fun i ->
      let i = i + String.length start in
      let j = Option.get (String.find_first ~sub:stop ~start:i h) in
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
        [ "Figure 1 " ^ Option.get cell.caption ]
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

(* A book whose two chapters share a title, with notes, figures and links
   between its pages, for its one page. *)
let whole_files =
  [
    ( "book/index.md",
      "# Raven\n\n\
       All of raven.\n\n\
       - [Preface](chapters/preface.md)\n\n\
       ## Arrays\n\n\
       1. [Arrays](chapters/arrays.md)\n\
       2. [Again](chapters/again.md)\n" );
    ( "book/chapters/preface.md",
      "# Preface\n\n\
       Why[^n].\n\n\
       ## Readers\n\n\
       See [arrays](arrays.md#views), [the top](../index.md), [the \
       parts](../index.md#arrays) and [data](data/x.csv).\n\n\
       [^n]: A note.\n" );
    ( "book/chapters/arrays.md",
      List.assoc "book/chapters/arrays.md" book_files
      ^ "\nA note[^n].\n\n[^n]: Here.\n" );
    ( "book/chapters/again.md",
      "# Arrays\n\n\
       Again[^n], from [§](arrays.md#strides-fig) and [§](arrays.md).\n\n\
       ## Layout\n\n\
       [^n]: Another.\n" );
  ]

let whole_book () =
  match read_book ~files:whole_files "book/index.md" with
  | Ok b -> b
  | Error es -> failf "the book does not read:@\n%a" pp_errors es

let whole () =
  require_ok ~pp:pp_errors (Quill_html.render_book ~link:site (whole_book ()))

(* [attribute_values ~name h] is the value of each attribute [name] of [h]. *)
let attribute_values ~name h =
  let start = " " ^ name ^ "=\"" in
  List.map
    (fun i ->
      let i = i + String.length start in
      String.sub h i (String.index_from h i '"' - i))
    (occurrences ~sub:start h)

let duplicates l =
  List.sort_uniq compare
    (List.filter (fun x -> List.length (List.filter (( = ) x) l) > 1) l)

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
          equal
            (list (triple int string string))
            [
              (2, "layout", "1.1 Layout");
              (3, "strides", "1.1.1 Strides");
              (2, "views", "1.2 Views");
              (3, "slices", "1.2.1 Slices");
            ]
            (contents p);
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
            [ "a § link names a numbered chapter, section, figure or equation" ]
            (messages ~book:b (chapter b "c.md")));
      test "numbers a numbered chapter's equations with its number" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n- [P](p.md)\n\n1. [A](a.md)\n2. [C](c.md)\n");
              ("p.md", "# P\n\n```math {#eq-p}\np\n```\n");
              ( "a.md",
                "# A\n\n```math {#eq-x}\nx\n```\n\n```math {#eq-y}\ny\n```\n" );
              ( "c.md",
                "# C\n\n\
                 ```math {#eq-z}\n\
                 z\n\
                 ```\n\n\
                 See [§](a.md#eq-y) and [§](#eq-z).\n" );
            ]
          in
          let b =
            match read_book ~files "index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          contains ~sub:(eq_number "1.2") (book_page b "a.md").body;
          let c = book_page b "c.md" in
          contains
            ~sub:
              (equation ~attrs:" id=\"eq-z\"" ~number:(eq_number "2.1")
                 "<mi>z</mi>")
            (untabbed c.body);
          contains ~sub:"See Equation 1.2 and Equation 2.1."
            (text_of_html c.body);
          contains
            ~sub:(equation ~attrs:" id=\"eq-p\"" "<mi>p</mi>")
            (untabbed (book_page b "p.md").body);
          let whole =
            require_ok ~pp:pp_errors (Quill_html.render_book ~link:site b)
          in
          in_order
            ~subs:
              [
                equation ~attrs:" id=\"p/eq-p\"" "<mi>p</mi>";
                equation ~attrs:" id=\"a/eq-y\"" ~number:(eq_number "1.2")
                  "<mi>y</mi>";
                "<a href=\"#a/eq-y\" class=\"ref\">Equation 1.2</a>";
              ]
            (untabbed whole.body);
          equal bool true whole.math);
      test "rejects a § link to an equation of an unnumbered chapter" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n- [P](p.md)\n\n1. [A](a.md)\n");
              ("p.md", "# P\n\n```math {#eq-p}\np\n```\n");
              ("a.md", "# A\n\n[§](p.md#eq-p)\n");
            ]
          in
          let b =
            match read_book ~files "index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          equal (list string)
            [ "a § link names a numbered chapter, section, figure or equation" ]
            (messages ~book:b (chapter b "a.md")));
      test "numbers nothing in an unnumbered chapter" (fun () ->
          let p = book_page (the_book ()) "book/chapters/preface.md" in
          equal
            (list (triple int string string))
            [ (2, "readers", "Readers") ]
            (contents p));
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
                 "a § link names a numbered chapter, section, figure or \
                  equation"))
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
      test "carries the book's contents, the page marked with its outline"
        (fun () ->
          let p = book_page (the_book ()) "book/chapters/arrays.md" in
          let toc = Option.get p.toc in
          in_order
            ~subs:
              [
                "<a href=\"u:../index.md\">Raven</a>";
                "<a href=\"u:preface.md\">Preface</a>";
                "<li class=\"part\">Arrays</li>";
                "<a href=\"u:arrays.md\" aria-current=\"page\"><span \
                 class=\"number\">1</span> Arrays</a>";
                "<a href=\"#layout\"><span class=\"number\">1.1</span> Layout";
                "<a href=\"#strides\"><span class=\"number\">1.1.1</span> \
                 Strides";
                "<a href=\"#views\">";
                "<a href=\"u:broad casting.md\"><span \
                 class=\"number\">2</span> Broadcasting</a>";
              ]
            toc;
          equal int 1 (List.length (occurrences ~sub:"aria-current" toc));
          not_contains ~sub:"#readers" toc);
      test "leaves the index's parts out of its outline" (fun () ->
          let b = the_book () in
          let p =
            render ~book:b
              (parse ~file:"book/index.md"
                 (List.assoc "book/index.md" book_files))
          in
          let toc = Option.get p.toc in
          contains ~sub:"aria-current=\"page\">Raven</a></li>" toc;
          not_contains ~sub:"href=\"#arrays\"" toc);
      test "has no contents outside a book" (fun () ->
          equal (option string) None (page "# T\n\n## A\n").toc);
      test "leaves the figures of an unnumbered chapter unnumbered" (fun () ->
          let files =
            [
              ("index.md", "# B\n\n- [P](p.md)\n1. [A](a.md)\n");
              ( "p.md",
                "# P\n\n```ocaml {.run #f caption=\"Cap\"}\nx\n```\n\n"
                ^ figure_of "p" ^ "\n" );
              ("a.md", "# A\n\nLede.\n\n[§](p.md#f)\n");
            ]
          in
          let b =
            match read_book ~files "index.md" with
            | Ok b -> b
            | Error es -> failf "%a" pp_errors es
          in
          let p = book_page b "p.md" in
          contains ~sub:"<figcaption>Cap</figcaption>" p.body;
          not_contains ~sub:"Figure" (text_of_html p.body);
          equal (list string)
            [ "a § link names a numbered chapter, section, figure or equation" ]
            (messages ~book:b (chapter b "a.md")));
      cases "tells an index by its shape"
        [
          ("# B\n\n- [A](a.md)\n", true);
          ("# B\n\nAll of B.\n\n## Part\n\n1. [A](a.md)\n2. [C](c/c.md)\n", true);
          ("# B\n\n- [O](../o.md)\n", true);
          ("# B\n\nNo list.\n", false);
          ("# B\n\n- [A](a.md)\n- text\n", false);
          ("# B\n\n- [A](a.md#x)\n", false);
          ("# B\n\n- [A](a.txt)\n", false);
          ("# B\n\n- [A](a.md)\n\n> quote\n", false);
          ("# B\n\n- [A](a.md)\n\n```ocaml {.run}\nx\n```\n", false);
          ("- [A](a.md)\n", false);
        ]
        ~id:(fun (s, _) -> String.escaped s)
        (fun (s, expected) ->
          equal bool expected (Quill_html.is_index (parse ~file:"i.md" s)));
      test "puts each chapter in an article, its headings one level lower"
        (fun () ->
          let p = whole () in
          equal string "Raven" p.title;
          equal (option string) (Some "All of raven.") p.lede;
          in_order
            ~subs:
              [
                "<article id=\"preface\">";
                "<h2 id=\"preface/preface\">Preface</h2>";
                "<h3 id=\"preface/readers\">Readers</h3>";
                "</article>";
                "<article id=\"arrays\">";
                "Chapter 1";
                "<h2 id=\"arrays/arrays\">Arrays</h2>";
                "<h3 id=\"arrays/layout\"><span class=\"number\">1.1</span> \
                 Layout</h3>";
                "<h4 id=\"arrays/strides\">";
                "<figure id=\"arrays/strides-fig\">";
                "Figure 1.1";
                "<article id=\"arrays-1\">";
                "Chapter 2";
                "<h3 id=\"arrays-1/layout\">";
              ]
            p.body;
          not_contains ~sub:"<h1" p.body;
          not_contains ~sub:"toc" p.body;
          equal
            (pair (option nav) (option nav))
            (None, None) (p.previous, p.next));
      test "lists its parts and chapters first, for print" (fun () ->
          let p = whole () in
          starts_with ~prefix:"<nav class=\"chapters\"" p.body;
          let list =
            String.sub p.body 0 (List.hd (occurrences ~sub:"</nav>" p.body))
          in
          in_order
            ~subs:
              [
                "<a href=\"#preface\">Preface</a>";
                "<li class=\"part\">Arrays</li>";
                "<a href=\"#arrays\"><span class=\"number\">1</span> Arrays</a>";
                "<a href=\"#arrays-1\"><span class=\"number\">2</span> \
                 Arrays</a>";
              ]
            list;
          not_contains ~sub:"#raven" list);
      test "points links between its pages within the page" (fun () ->
          let p = whole () in
          List.iter
            (fun sub -> contains ~sub p.body)
            [
              "<a href=\"#arrays/views\">arrays</a>";
              "<a href=\"#raven\">the top</a>";
              "<a href=\"u:index.md#arrays\">the parts</a>";
              "<a href=\"#arrays-1/fn.1\" role=\"doc-noteref\">";
              "<a href=\"#arrays/strides-fig\" class=\"ref\">Figure 1.1</a>";
              "<a href=\"#arrays\" class=\"ref\">Chapter 1</a>";
            ];
          in_order
            ~subs:
              [
                "<a href=\"#raven\">Raven</a>";
                "<a href=\"#preface\">Preface</a>";
                "<a href=\"#arrays\">";
                "<a href=\"#arrays-1\">";
              ]
            (Option.get p.toc);
          not_contains ~sub:"aria-current" (Option.get p.toc);
          in_order
            ~subs:
              [
                "<a href=\"#preface\">Preface</a>";
                "<a href=\"#preface/readers\">Readers</a>";
                "<a href=\"#arrays\">";
                "<a href=\"#arrays/layout\">";
                "<a href=\"#arrays/views\">";
                "<a href=\"#arrays-1\">";
                "<a href=\"#arrays-1/layout\">";
              ]
            (Option.get p.toc);
          not_contains ~sub:"#arrays/strides\"" (Option.get p.toc));
      test "gives link its destinations from the index's directory" (fun () ->
          let given = ref [] in
          let link (d : Quill_html.dest) =
            given := d.path :: !given;
            resolved ("u:" ^ d.path)
          in
          let p =
            require_ok ~pp:pp_errors
              (Quill_html.render_book ~link (whole_book ()))
          in
          List.iter
            (fun path -> is_true ~msg:path (List.mem path !given))
            [
              "chapters/data/x.csv";
              Printf.sprintf "chapters/arrays.figures/%s.svg" hex;
            ];
          contains ~sub:"href=\"u:chapters/data/x.csv\"" p.body);
      test "names every anchor once and links only to its anchors" (fun () ->
          let d =
            Quill_html.document
              ~assets:(Shared { dir = "_quill" })
              ~source:"index.md" (whole ())
          in
          let ids = attribute_values ~name:"id" d in
          let fragments =
            List.filter_map
              (fun h ->
                if String.starts_with ~prefix:"#" h then
                  Some (String.sub h 1 (String.length h - 1))
                else None)
              (attribute_values ~name:"href" d)
          in
          equal (list string) [] (duplicates ids);
          equal (list string) []
            (List.filter (fun f -> not (List.mem f ids)) fragments);
          less int ~than:(List.length fragments) 10);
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

(* [policy d] is the Content Security Policy of the document [d]. *)
let policy d =
  let key = "http-equiv=\"Content-Security-Policy\" content=\"" in
  match occurrences ~sub:key d with
  | [ i ] ->
      let start = i + String.length key in
      String.sub d start (String.index_from d start '"' - start)
  | is -> failf "the document has %d policies" (List.length is)

(* [inline_scripts d] is the text of each [<script>] of [d] without attributes,
   in order. *)
let inline_scripts d =
  List.map
    (fun i ->
      let start = i + String.length "<script>" in
      let stop =
        List.find (fun j -> j > start) (occurrences ~sub:"</script>" d)
      in
      String.sub d start (stop - start))
    (occurrences ~sub:"<script>" d)

let quoted_urls s =
  List.map
    (fun i ->
      let start = i + String.length "url(\"" in
      String.sub s start (String.index_from s start '"' - start))
    (occurrences ~sub:"url(\"" s)

let documents =
  group "documents"
    [
      test
        "loads a script it is given, deferred, from its own origin, and frames \
         from its origin" (fun () ->
          let d =
            Quill_html.document ~script:"/quill.js?t=a&b" ~assets:Embedded
              ~source:"small.md" (page small)
          in
          contains ~sub:"<script src=\"/quill.js?t=a&amp;b\" defer></script>" d;
          contains
            ~sub:
              (Printf.sprintf
                 "content=\"%s; script-src 'self'; connect-src 'self'; \
                  frame-src 'self'\""
                 csp)
            d);
      cases "runs no script on a page with nothing for it to act on"
        ~id:String.escaped
        [
          "# T\n\nLede.\n\nText.\n";
          "# T\n\n\
           Lede.\n\n\
           ```ocaml {.run .hide}\n\
           1\n\
           ```\n\n\
           ```output\n\
           - : int = 1\n\
           ```\n";
        ] (fun md ->
          let d =
            Quill_html.document ~assets:Embedded ~source:"t.md" (page md)
          in
          starts_with ~prefix:"<!doctype html>" d;
          equal ~msg:"the policy" string csp (policy d);
          not_contains ~sub:"<script" d);
      cases
        "holds quill's script on a page with code, a group or a neighbour, \
         allowed by its hash alone"
        ~id:fst
        [
          ("a cell", page small);
          ("a listing", page "# T\n\nLede.\n\n```ocaml\nlet x = 1\n```\n");
          ( "a group",
            one_cell ~attrs:" .states caption=\"Rates\""
              [ titled "a" hex; titled "b" hex2 ] );
          ( "a neighbour",
            render ~book:(the_book ())
              (parse ~file:"book/index.md"
                 (List.assoc "book/index.md" book_files)) );
        ]
        (fun (_, p) ->
          let d = Quill_html.document ~assets:Embedded ~source:"t.md" p in
          equal ~msg:"the scripts" (list string) [ Quill_html.script ]
            (inline_scripts d);
          equal ~msg:"the policy" string
            (Printf.sprintf "%s; script-src %s" csp
               (Quill_html.script_source Quill_html.script))
            (policy d));
      test
        "holds a script that HTML reads as its bytes: no carriage return, \
         which HTML reads as a newline before hashing, and no end tag or \
         comment opening" (fun () ->
          let script = String.lowercase_ascii Quill_html.script in
          List.iter
            (fun sub -> not_contains ~sub script)
            [ "\r"; "</script"; "<!--" ]);
      test "holds no other script than the one it loads" (fun () ->
          let d =
            Quill_html.document ~script:"/quill.js" ~assets:Embedded
              ~source:"small.md" (page small)
          in
          equal (list string) [] (inline_scripts d);
          equal int 1 (List.length (occurrences ~sub:"<script" d)));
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
      test "embeds its text fonts as data: URLs" (fun () ->
          let urls = quoted_urls (document Embedded) in
          equal int 5 (List.length urls);
          List.iter
            (fun u -> starts_with ~prefix:"data:font/woff2;base64," u)
            urls);
      test "embeds the math font too on a page with math, under 300 KB"
        (fun () ->
          let p = page "# T\n\nSo $`x^2`$.\n" in
          let d = Quill_html.document ~assets:Embedded ~source:"t.md" p in
          let urls = quoted_urls d in
          equal int 6 (List.length urls);
          contains ~sub:"font-family: \"Quill Math\"" d;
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
          equal int 6 (List.length urls);
          List.iter
            (fun u -> is_some ~msg:u (List.assoc_opt u Quill_html.files))
            urls);
      test "saves the source under the name it is given" (fun () ->
          let d =
            Quill_html.document ~download:"sm\"all.md" ~assets:Embedded
              ~source:"data:text/markdown;base64,eA==" (page small)
          in
          contains
            ~sub:
              "<a href=\"data:text/markdown;base64,eA==\" \
               download=\"sm&quot;all.md\">Source</a>"
            d;
          not_contains ~sub:"download" (document Embedded));
      test "holds a book's contents after the column, linked from the top"
        (fun () ->
          let p = book_page (the_book ()) "book/chapters/arrays.md" in
          let d =
            Quill_html.document ~one_page:"../book.html"
              ~assets:(Shared { dir = "../_quill" })
              ~source:"arrays.md" p
          in
          in_order
            ~subs:
              [
                "<div class=\"book\">";
                "<main class=\"quill\">";
                "<a href=\"#contents\">Contents</a>";
                ">Arrays</h1>";
                "Source</a>";
                "</main>";
                "<nav class=\"contents\" id=\"contents\" \
                 aria-label=\"Contents\">";
                "<h2 class=\"contents-title\">Contents</h2>";
                Option.get p.toc;
                "<a href=\"../book.html\">";
                "</nav>";
              ]
            d;
          not_contains ~sub:"#contents" (document Embedded);
          not_contains ~sub:"book.html"
            (Quill_html.document ~assets:Embedded ~source:"arrays.md" p));
      test "shows a small page" (fun () ->
          let d =
            Quill_html.document
              ~assets:(Shared { dir = "_quill" })
              ~source:"small.md" (page small)
          in
          let elide ~sub ~by s =
            match occurrences ~sub s with
            | [ i ] ->
                String.sub s 0 i ^ by
                ^ String.sub s
                    (i + String.length sub)
                    (String.length s - i - String.length sub)
            | is -> failf "%d occurrences of %S" (List.length is) sub
          in
          expect
            (d
            |> elide ~sub:Quill_html.script ~by:"SCRIPT"
            |> elide
                 ~sub:(Quill_html.script_source Quill_html.script)
                 ~by:"'sha256-HASH'")
          @@ __POS_OF__
               {|
            <!doctype html>
            <html>
            <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; base-uri 'none'; form-action 'none'; script-src 'sha256-HASH'">
            <meta name="color-scheme" content="light dark">
            <title>Small</title>
            <meta name="description" content="A page with one cell.">
            <link rel="stylesheet" href="_quill/quill.css">
            <script>SCRIPT</script>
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
            <div class="outputs"><pre class="result" tabindex="0"><samp>- : int = 2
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

(* SHA-256 *)

let to_hex s =
  String.concat ""
    (List.map
       (fun c -> Printf.sprintf "%02x" (Char.code c))
       (List.of_seq (String.to_seq s)))

let sha256 =
  group "sha256"
    [
      cases "gives FIPS 180-4's digests"
        ~id:(fun (name, _, _) -> name)
        [
          ( "empty",
            "",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
          );
          ( "abc",
            "abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
          );
          ( "448 bits",
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
          );
          ( "896 bits",
            "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
          );
          ( "a million a",
            String.make 1_000_000 'a',
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
          );
        ]
        (fun (_, message, digest) ->
          equal string digest (to_hex (Quill_html.sha256 message)));
      (* NIST CAVP, SHA256ShortMsg.rsp. At 56 bytes the length needs a second
         block. At 64 the message fills the first block. *)
      cases "pads binary messages at the length and block boundaries"
        ~id:(fun (s, _) -> Printf.sprintf "%d bytes" (String.length s))
        [
          ( "\x3e\xbf\xb0\x6d\xb8\xc3\x8d\x5b\xa0\x37\xf1\x36\x3e\x11\x85"
            ^ "\x50\xaa\xd9\x46\x06\xe2\x68\x35\xa0\x1a\xf0\x50\x78\x53\x3c"
            ^ "\xc2\x5f\x2f\x39\x57\x3c\x04\xb6\x32\xf6\x2f\x68\xc2\x94\xab"
            ^ "\x31\xf2\xa3\xe2\xa1\xa0\xd8\xc2\xbe\x51",
            "6595a2ef537a69ba8583dfbf7f5bec0ab1f93ce4c8ee1916eff44a93af5749c4"
          );
          ( "\x2d\x52\x44\x7d\x12\x44\xd2\xeb\xc2\x86\x50\xe7\xb0\x56\x54"
            ^ "\xba\xd3\x5b\x3a\x68\xee\xdc\x7f\x85\x15\x30\x6b\x49\x6d\x75"
            ^ "\xf3\xe7\x33\x85\xdd\x1b\x00\x26\x25\x02\x4b\x81\xa0\x2f\x2f"
            ^ "\xd6\xdf\xfb\x6e\x6d\x56\x1c\xb7\xd0\xbd\x7a",
            "cfb88d6faf2de3a69d36195acec2e255e2af2b7d933997f348e09f6ce5758360"
          );
          ( "\xe2\xf7\x6e\x97\x60\x6a\x87\x2e\x31\x74\x39\xf1\xa0\x3f\xcd"
            ^ "\x92\xe6\x32\xe5\xbd\x4e\x7c\xbc\x4e\x97\xf1\xaf\xc1\x9a\x16"
            ^ "\xfd\xe9\x2d\x77\xcb\xe5\x46\x41\x6b\x51\x64\x0c\xdd\xb9\x2a"
            ^ "\xf9\x96\x53\x4d\xfd\x81\xed\xb1\x7c\x44\x24\xcf\x1a\xc4\xd7"
            ^ "\x5a\xce\xeb",
            "18041bd4665083001fba8c5411d2d748e8abbfdcdfd9218cb02b68a78e7d4c23"
          );
          ( "\x5a\x86\xb7\x37\xea\xea\x8e\xe9\x76\xa0\xa2\x4d\xa6\x3e\x7e"
            ^ "\xd7\xee\xfa\xd1\x8a\x10\x1c\x12\x11\xe2\xb3\x65\x0c\x51\x87"
            ^ "\xc2\xa8\xa6\x50\x54\x72\x08\x25\x1f\x6d\x42\x37\xe6\x61\xc7"
            ^ "\xbf\x4c\x77\xf3\x35\x39\x03\x94\xc3\x7f\xa1\xa9\xf9\xbe\x83"
            ^ "\x6a\xc2\x85\x09",
            "42e61e174fbb3897d6dd6cef3dd2802fe67b331953b06114a65c772859dfc1aa"
          );
        ]
        (fun (s, digest) -> equal string digest (to_hex (Quill_html.sha256 s)));
      test "names an inline script by its hash in base64" (fun () ->
          equal string "'sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU='"
            (Quill_html.script_source ""));
    ]

(* Colours *)

(* The colour tokens of the first root block after [marker] in [css]. *)
let tokens_after marker css =
  let from = List.hd (occurrences ~sub:marker css) in
  let start =
    List.find (fun i -> i >= from) (occurrences ~sub:":where(:root) {" css)
  in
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

(* [pick ~dark v] is the colour of the token value [v] in the dark or the light
   scheme: [light-dark(l, d)] is [l] or [d]. *)
let pick ~dark v =
  let prefix = "light-dark(" in
  if not (String.starts_with ~prefix v) then v
  else
    let args =
      String.sub v (String.length prefix)
        (String.length v - String.length prefix - 1)
    in
    (* The comma between the two colours lies outside any parentheses. *)
    let depth = ref 0 and comma = ref None in
    String.iteri
      (fun i c ->
        match c with
        | '(' -> incr depth
        | ')' -> decr depth
        | ',' when !depth = 0 && !comma = None -> comma := Some i
        | _ -> ())
      args;
    match !comma with
    | None -> failf "a light-dark value without two colours: %s" v
    | Some i ->
        let l = String.sub args 0 i
        and d = String.sub args (i + 1) (String.length args - i - 1) in
        String.trim (if dark then d else l)

(* The light and dark schemes, and print, which sets white backgrounds over the
   light one. *)
let schemes =
  let tokens = tokens_after ".quill, :where(:root) {" css in
  let scheme ~dark = List.map (fun (n, v) -> (n, pick ~dark v)) tokens in
  let light = scheme ~dark:false in
  let print = tokens_after "@media print" css in
  [
    ("light", light);
    ("dark", scheme ~dark:true);
    ( "print",
      print @ List.filter (fun (n, _) -> not (List.mem_assoc n print)) light );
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
      test "gives browsers without light-dark the light colours" (fun () ->
          let light = List.assoc "light" schemes in
          let fallback =
            tokens_after "@supports not (color: light-dark(#000, #fff))" css
          in
          equal
            (list (pair string string))
            []
            (List.filter
               (fun (n, v) -> List.assoc_opt n fallback <> Some v)
               (List.filter
                  (fun (_, v) -> String.starts_with ~prefix:"#" v)
                  light)));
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
      cases "sets an alert's text at 4.5:1 on its tint" ~id:fst schemes
        (fun (scheme, tokens) ->
          let colour name =
            match List.assoc_opt name tokens with
            | Some c -> c
            | None -> failf "the %s scheme has no --%s" scheme name
          in
          List.iter
            (fun kind ->
              let kind = String.lowercase_ascii kind in
              let tint = kind ^ "-tint" in
              List.iter
                (fun name ->
                  at_least
                    ~msg:(Printf.sprintf "%s: --%s on --%s" scheme name tint)
                    (float 1e-9) ~than:4.5
                    (contrast (colour name) (colour tint)))
                [ kind; "text"; "muted"; "accent" ])
            alert_kinds);
    ]

(* [png w] is the start of a PNG [w] pixels wide and 1 high. *)
let png w =
  let b = Bytes.create 8 in
  Bytes.set_int32_be b 0 w;
  Bytes.set_int32_be b 4 1l;
  "\x89PNG\r\n\x1a\n\000\000\000\013IHDR" ^ Bytes.to_string b
  ^ "\008\006\000\000\000"

(* [chunk kind data] is a PNG chunk of [data]. Its CRC is zero: quill reads
   none. *)
let chunk kind data =
  let b = Bytes.create 4 in
  Bytes.set_int32_be b 0 (Int32.of_int (String.length data));
  Bytes.to_string b ^ kind ^ data ^ "\000\000\000\000"

(* [phys x y unit] is a pHYs chunk of [x] and [y] pixels per unit, [unit] its
   unit specifier: 1 the metre, 0 unknown. *)
let phys x y unit =
  let b = Bytes.create 9 in
  Bytes.set_int32_be b 0 x;
  Bytes.set_int32_be b 4 y;
  Bytes.set_uint8 b 8 unit;
  chunk "pHYs" (Bytes.to_string b)

let idat = chunk "IDAT" "\x78\x01"
let iend = chunk "IEND" ""
let srgb = chunk "sRGB" "\000"

(* [png_with w chunks] is a PNG [w] pixels wide whose chunks after IHDR are
   [chunks]. *)
let png_with w chunks = png w ^ "\000\000\000\000" ^ String.concat "" chunks

(* A pHYs chunk in metres states each pixel's size: a PNG [w] pixels wide at [x]
   pixels per metre is [w / x] metres wide, at 0.0254 metres to the inch and 96
   CSS pixels to the inch. A density that PNG's integers state exactly, such as
   5000 pixels per metre (127 per inch), gives an exact width; one rounded to a
   whole number of pixels per metre, as 144 per inch is to 5669, gives a width
   as close to the stated one as that rounding allows. Pixels that are not
   square are as wide as the X axis's density states. *)
let densities =
  cases "reads a PNG's width at the density its pHYs chunk states"
    ~id:(fun (name, _, _, _) -> name)
    [
      ("no pHYs", png_with 720l [ idat; iend ], Some 720., 1e-9);
      ("127 dpi", png_with 635l [ phys 5000l 5000l 1; idat ], Some 480., 1e-9);
      ("254 dpi", png_with 254l [ phys 10000l 10000l 1; idat ], Some 96., 1e-9);
      ("144 dpi", png_with 720l [ phys 5669l 5669l 1; idat ], Some 480., 0.05);
      ("72 dpi", png_with 720l [ phys 2835l 2835l 1; idat ], Some 960., 0.2);
      ("192 dpi", png_with 720l [ phys 7559l 7559l 1; idat ], Some 360., 0.05);
      ( "unit unknown",
        png_with 720l [ phys 5000l 5000l 0; idat ],
        Some 720.,
        1e-9 );
      ("unit 2", png_with 720l [ phys 5000l 5000l 2; idat ], Some 720., 1e-9);
      ( "taller pixels",
        png_with 635l [ phys 5000l 10000l 1; idat ],
        Some 480.,
        1e-9 );
      ( "wider pixels",
        png_with 635l [ phys 10000l 5000l 1; idat ],
        Some 240.,
        1e-9 );
      ( "after another chunk",
        png_with 635l [ srgb; phys 5000l 5000l 1; idat ],
        Some 480.,
        1e-9 );
      ( "after IDAT",
        png_with 635l [ idat; phys 5000l 5000l 1; iend ],
        Some 635.,
        1e-9 );
      ("no X density", png_with 720l [ phys 0l 5000l 1; idat ], Some 720., 1e-9);
      ( "X density past a PNG integer",
        png_with 720l [ phys Int32.min_int 5000l 1; idat ],
        Some 720.,
        1e-9 );
      ( "Y density past a PNG integer",
        png_with 720l [ phys 5000l (-1l) 1; idat ],
        Some 720.,
        1e-9 );
      ( "pHYs of 8 bytes",
        png_with 720l [ chunk "pHYs" (String.sub (phys 5000l 5000l 1) 8 8) ],
        Some 720.,
        1e-9 );
      ( "cut in its pHYs",
        String.sub (png_with 635l [ phys 5000l 5000l 1 ]) 0 45,
        Some 635.,
        1e-9 );
      ( "wider than a page at its density",
        png_with 1000l [ phys 100l 100l 1; idat ],
        None,
        1e-9 );
      ( "more pixels than a page, a page wide at its density",
        png_with 25400l [ phys 10000l 10000l 1; idat ],
        Some 9600.,
        1e-9 );
    ]
    (fun (_, bytes, expected, eps) ->
      equal
        (option (float eps))
        expected
        (Quill_html.natural_width "a.png" bytes))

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
      equal (option (float 1e-9)) expected (Quill_html.natural_width path bytes))

(* Islands *)

let digest s = Digest.BLAKE128.to_hex (Digest.BLAKE128.string s)

(* [islanded cells] is a notebook of a captioned cell for each [(data, html)] of
   [cells], its figure, its data files' links, then an island of [html], of
   attributes [.island] and those of [html]'s first line when it starts with
   one, and the files its islands read. *)
let islanded ?(files = []) cells =
  let cell k (data, attrs, html) =
    String.concat "\n\n"
      ([
         Printf.sprintf "```ocaml {.run caption=\"Cell %d.\"}\nx\n```" k;
         figure_line;
       ]
      @ List.map
          (fun d -> Printf.sprintf "[data](nb.figures/%s.json)" (digest d))
          data
      @ [ Printf.sprintf "```html {.island%s}\n%s\n```" attrs html ])
  in
  let text =
    String.concat "\n\n" ("# T\n\nLede." :: List.mapi cell cells) ^ "\n"
  in
  let data =
    List.concat_map
      (fun (data, _, _) ->
        List.map (fun d -> ("nb.figures/" ^ digest d ^ ".json", d)) data)
      cells
  in
  let read path =
    match List.assoc_opt path (data @ files) with
    | Some bytes -> Ok bytes
    | None -> Error (path ^ ": no such file")
  in
  (parse text, read)

let island_list (doc, read) =
  match Quill_html.islands ~read doc with
  | Ok is -> is
  | Error es -> failf "the islands are refused:@\n%a" pp_errors es

let island_page (doc, read) =
  match Quill_html.render ~read ~link:site doc with
  | Ok p -> Quill_html.document ~assets:Embedded ~source:"nb.md" p
  | Error es -> failf "the page is refused:@\n%a" pp_errors es

(* [data_script i] is the text of the script that holds [i]'s data. *)
let data_script (i : Quill_html.island) =
  let key = "<script type=\"application/json\" id=\"quill-data\">" in
  match occurrences ~sub:key i.document with
  | [ k ] ->
      let start = k + String.length key in
      let stop =
        List.find (fun j -> j > start) (occurrences ~sub:"</script>" i.document)
      in
      String.sub i.document start (stop - start)
  | ks -> failf "%d data scripts" (List.length ks)

let lib = "function draw() { return 1; }\n"

let two_islands =
  islanded
    ~files:[ ("lib.js", lib) ]
    [
      ( [ "[1]"; "{\"a\": 2}" ],
        "",
        "<script src=\"lib.js\"></script>\n<script>one()</script>" );
      ( [ "[3]" ],
        " .hide",
        "<canvas></canvas>\n\
         <script src=\"./lib.js\"></script>\n\
         <script>two()</script>" );
    ]

let island_cases =
  group "islands"
    [
      cases "a frame's data escapes <, U+2028 and U+2029, its other bytes kept"
        ~id:fst
        [
          ("<", ("[\"</script>\"]", "[[\"\\u003c/script>\"]]"));
          ("<!--", ("[\"<!--\"]", "[[\"\\u003c!--\"]]"));
          ("U+2028", ("\"a\xe2\x80\xa8b\"", "[\"a\\u2028b\"]"));
          ("U+2029", ("\"a\xe2\x80\xa9b\"", "[\"a\\u2029b\"]"));
          ( "other characters",
            ( "{ \"\xe2\x80\xa7\": \"&>\\u003c\xc3\xa9\" }",
              "[{ \"\xe2\x80\xa7\": \"&>\\u003c\xc3\xa9\" }]" ) );
        ]
        (fun (_, (data, expected)) ->
          match island_list (islanded [ ([ data ], "", "<p>") ]) with
          | [ i ] -> equal string expected (data_script i)
          | is -> failf "%d islands" (List.length is));
      test "a frame's data holds each of its cell's data, in display order"
        (fun () ->
          match island_list two_islands with
          | [ i; j ] ->
              equal string "[[1],{\"a\": 2}]" (data_script i);
              equal string "[[3]]" (data_script j)
          | is -> failf "%d islands" (List.length is));
      test
        "a page's policy allows each script of its islands' frames by its \
         hash, once, in order, and widens nothing else" (fun () ->
          let d = island_page two_islands in
          let helper, ones, twos =
            match island_list two_islands with
            | [ i; j ] -> (List.hd i.scripts, i.scripts, j.scripts)
            | is -> failf "%d islands" (List.length is)
          in
          equal ~msg:"the first frame's scripts" (list string)
            [ helper; lib; "one()" ] ones;
          equal ~msg:"the second frame's scripts" (list string)
            [ helper; lib; "two()" ] twos;
          equal ~msg:"the policy" string
            (Printf.sprintf "%s; script-src %s" csp
               (String.concat " "
                  (List.map Quill_html.script_source
                     [ Quill_html.script; helper; lib; "one()"; "two()" ])))
            (policy d));
      test "a page holds each island's frame after its still, as srcdoc"
        (fun () ->
          in_order
            ~subs:
              (List.concat_map
                 (fun (i : Quill_html.island) ->
                   [
                     "class=\"frame";
                     "<iframe class=\"island\" sandbox=\"allow-scripts\"";
                     "srcdoc=\"" ^ escape i.document ^ "\"";
                   ])
                 (island_list two_islands))
            (island_page two_islands));
      test "a static page shows an island's source unless it is .hide"
        (fun () ->
          let d = island_page two_islands in
          equal ~msg:"the sources shown" int 1
            (List.length (occurrences ~sub:"<code class=\"language-html\">" d));
          let code src = "<code class=\"language-html\">" ^ escape src in
          contains ~sub:(code "<script src=\"lib.js\"></script>") d;
          not_contains ~sub:(code "<canvas></canvas>") d);
      test
        "a frame's document holds its policy, but for the sandbox and framing, \
         before any script" (fun () ->
          List.iter
            (fun (i : Quill_html.island) ->
              let meta =
                Printf.sprintf
                  "<meta http-equiv=\"Content-Security-Policy\" \
                   content=\"default-src 'none'; script-src %s; style-src \
                   'unsafe-inline'; img-src data:; font-src data:; base-uri \
                   'none'; form-action 'none'\">"
                  (String.concat " "
                     (List.map Quill_html.script_source i.scripts))
              in
              in_order ~subs:[ "<head>"; meta; "<script" ] i.document;
              equal ~msg:"policies" int 1
                (List.length
                   (occurrences ~sub:"Content-Security-Policy" i.document)))
            (island_list two_islands));
      test "a frame's own policy sandboxes it and allows its scripts alone"
        (fun () ->
          match island_list two_islands with
          | i :: _ ->
              equal string
                (Printf.sprintf
                   "sandbox allow-scripts; default-src 'none'; script-src %s; \
                    style-src 'unsafe-inline'; img-src data:; font-src data:; \
                    base-uri 'none'; form-action 'none'; frame-ancestors \
                    'self'"
                   (String.concat " "
                      (List.map Quill_html.script_source i.scripts)))
                (Quill_html.island_policy i)
          | [] -> fail "no island");
      test "an island's digest names its frame's document" (fun () ->
          List.iter
            (fun (i : Quill_html.island) ->
              equal string (to_hex (Quill_html.sha256 i.document)) i.digest)
            (island_list two_islands));
      cases "an island is refused, at its fence," ~id:fst
        [
          ( "when a script's file is missing",
            ( islanded [ ([ "1" ], "", "<script src=\"gone.js\"></script>") ],
              "gone.js: no such file" ) );
          ( "when a data file is missing",
            ( ( fst (islanded [ ([ "1" ], "", "<p>") ]),
                fun p -> Error (p ^ ": gone") ),
              ".json: gone" ) );
          ( "when a data file's bytes are not its digest's",
            ( (fst (islanded [ ([ "1" ], "", "<p>") ]), fun _ -> Ok "2"),
              "do not digest to its name" ) );
          ( "when a script's file holds </script",
            ( islanded
                ~files:[ ("a.js", "let s = '</SCRIPT>';") ]
                [ ([ "1" ], "", "<script src=\"a.js\"></script>") ],
              "</script" ) );
          ( "when a script's file holds <!--",
            ( islanded
                ~files:[ ("a.js", "if (a <!--b) f()") ]
                [ ([ "1" ], "", "<script src=\"a.js\"></script>") ],
              "<!--" ) );
          ( "when a script's file is not UTF-8",
            ( islanded
                ~files:[ ("a.js", "\xff") ]
                [ ([ "1" ], "", "<script src=\"a.js\"></script>") ],
              "UTF-8" ) );
        ]
        (fun (_, ((doc, read), sub)) ->
          match Quill_html.islands ~read doc with
          | Ok _ -> fail "the island is taken"
          | Error [ e ] ->
              equal ~msg:"the line" int 13 e.loc.first_line;
              contains ~sub e.message
          | Error es -> failf "%d errors" (List.length es));
      test "a page with an island and no reader is refused" (fun () ->
          let doc, _ = islanded [ ([ "1" ], "", "<p>") ] in
          match Quill_html.render ~link:site doc with
          | Ok _ -> fail "the page renders"
          | Error [ e ] -> contains ~sub:"reads no file" e.message
          | Error es -> failf "%d errors" (List.length es));
    ]

let () =
  exit
    (run "quill_html"
       [
         widths;
         densities;
         highlight;
         pages;
         links;
         cells;
         outputs_and_figures;
         marks;
         actions;
         prose_page;
         controls;
         notes_and_alerts;
         math;
         rejections;
         escaping;
         books;
         documents;
         sha256;
         colours;
         island_cases;
       ])
