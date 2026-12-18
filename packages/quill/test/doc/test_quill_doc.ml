(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let file = "nb.md"
let hex = "0123456789abcdef0123456789abcdef"
let stamp_of hex = "<!-- quill " ^ hex ^ " -->"
let pp_errors = Format.pp_print_list Quill_doc.pp_error

let parse ?(file = file) s =
  match Quill_doc.of_string ~file s with
  | Ok t -> t
  | Error es -> failf "%S does not parse:@\n%a" s pp_errors es

let errors s =
  match Quill_doc.of_string ~file s with
  | Ok _ -> failf "%S parses" s
  | Error es -> es

let regions t =
  List.map (fun (c : Quill_doc.cell) -> c.region) (Quill_doc.cells t)

let stored s = Option.get (Quill_doc.text s)

(* Witnesses *)

let pp_output ppf = function
  | Quill_doc.Text s -> Format.fprintf ppf "Text %S" (s :> string)
  | Figure f ->
      Format.fprintf ppf "Figure {%s.%s; alt = %S}"
        (Digest.BLAKE128.to_hex f.digest)
        (match f.format with Svg -> "svg" | Png -> "png")
        f.alt
  | Data d -> Format.fprintf ppf "Data %s" (Digest.BLAKE128.to_hex d)

let pp_region ppf (r : Quill_doc.region) =
  Format.fprintf ppf "{outputs = [%a]; error = %a}"
    (Format.pp_print_list
       ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
       pp_output)
    r.outputs
    (Format.pp_print_option (fun ppf (e : Quill_doc.text) ->
         Format.fprintf ppf "%S" (e :> string)))
    r.error

let region = Testable.make ~pp:pp_region ~equal:( = )

let doc =
  Testable.make
    ~pp:(fun ppf t -> Format.fprintf ppf "%S" (Quill_doc.to_string t))
    ~equal:(fun t0 t1 ->
      String.equal (Quill_doc.to_string t0) (Quill_doc.to_string t1))

let loc_span (l : Quill_doc.loc) = (l.first_line, l.first, l.last_line, l.last)
let span = quad int int int int

(* Generators *)

let ( let+ ), ( and+ ), ( let* ) = Gen.(( let+ ), ( and+ ), ( let* ))

let one_line_of pieces =
  let+ ps = Gen.list ~size:(Gen.int_range 0 6) (Gen.of_list pieces) in
  String.concat "" ps

(* Text that a terminal or Markdown would read as something else. *)
let text_pieces =
  [
    "x";
    "- : int = 3\n";
    "# x\n";
    "<!--\n";
    "-->\n";
    "|a|b|\n";
    ":::\n";
    "```\n";
    "````\n";
    "~~~\n";
    "a`b``c";
    "\r";
    "\r\n";
    "\n";
    "\t";
    "  ";
    "\x1b[0m";
    "\x00";
    "\xff";
    "\xc3";
    "\xc3\xa9";
    "\xe2\x82\xac";
    stamp_of hex ^ "\n";
  ]

let stored_text =
  let+ s = one_line_of text_pieces in
  match Quill_doc.text s with Some t -> t | None -> stored "x"

(* Alternative texts in the domain of [with_regions]: one line of valid UTF-8
   without U+0000. *)
let alt_pieces =
  [
    "a";
    " ";
    "\t";
    "]";
    "[";
    "\\";
    "*";
    "_";
    "`";
    "!";
    "&amp;";
    "&";
    "<";
    ">";
    "(";
    ")";
    "~~";
    "$";
    "^";
    "#";
    "|";
    "\x01";
    "\xc3\xa9";
    "\xc2\xa0";
  ]

let figure =
  let+ seed = Gen.small_int
  and+ format = Gen.of_list Quill_doc.[ Svg; Png ]
  and+ alt = one_line_of alt_pieces in
  Quill_doc.Figure
    { digest = Digest.BLAKE128.string (string_of_int seed); format; alt }

let data =
  let+ seed = Gen.small_int in
  Quill_doc.Data (Digest.BLAKE128.string (string_of_int seed))

let output =
  Gen.one_of [ Gen.map (fun s -> Quill_doc.Text s) stored_text; figure; data ]

let region_gen =
  let+ outputs = Gen.list ~size:(Gen.int_range 0 3) output
  and+ error = Gen.option stored_text in
  { Quill_doc.outputs; error }

type chunk = Prose of string | Cell of string list * string

(* The word [prose] appears only in prose, and [cell_] only in cells' sources,
   so that an edit of one is an edit of the author's text or of a cell. *)
let prose =
  Gen.of_list
    [
      "Some *prose*.";
      "Trailing prose.  ";
      "- : int = 3";
      "# Heading";
      "| a | b |\n|---|---|\n| 1 | 2 |";
      "> A quote.";
      "- An item.";
      "```ocaml\nlet listing = 1\n```";
      "~~~\ncode\n~~~";
      "<!-- A comment. -->";
      "See `code` and [a link](https://ocaml.org).";
      "    indented";
      "Text\nover lines.\t";
    ]

let cell =
  let+ attrs =
    Gen.subsequence [ ".hide"; ".fails"; "#id"; "caption=\"A plot.\"" ]
  and+ source =
    Gen.of_list
      [
        "";
        "let cell_x = 1\n";
        "let cell_s = \"``\"\n\nlet () = print_string cell_s\n";
        "  cell_1 + 1\n";
      ]
  in
  Cell (attrs, source)

let chunk = Gen.frequency [ (1, Gen.map (fun s -> Prose s) prose); (1, cell) ]
let separator = Gen.of_list [ "\n\n"; "\n"; "\n\n\n" ]

(* Names whose bytes a link destination would read as something else. *)
let files =
  [
    "nb.md";
    "a&amp;b.md";
    "a#b.md";
    "a?b.md";
    "notes:v2.md";
    "a\x01b.md";
    "a\nb.md";
    "my notes.md";
    "a(b.md";
    "\xc3\xa9t\xc3\xa9.md";
  ]

(* Ids are numbered so that cells' ids stay unique. *)
let render_chunk i = function
  | Prose s -> s
  | Cell (attrs, source) ->
      let attr a = if a = "#id" then Printf.sprintf "#c%d" i else a in
      Printf.sprintf "```ocaml {%s}\n%s```"
        (String.concat " " (".run" :: List.map attr attrs))
        source

(* A stamp, when drawn, digests nothing: it is stale. *)
let render ~crlf ~final_newline ~stamp chunks =
  let n = List.length chunks in
  let piece i (c, sep) =
    let last = if final_newline then "\n" else "" in
    render_chunk i c ^ if i = n - 1 then last else sep
  in
  let s = String.concat "" (List.mapi piece chunks) in
  let s =
    match stamp with None -> s | Some e -> s ^ "\n\n" ^ stamp_of hex ^ e
  in
  if crlf then String.concat "\r\n" (String.split_on_char '\n' s) else s

type notebook = {
  file : string;
  text : string;
  regions : Quill_doc.region list;
  crlf : bool;
  ends_with_cell : bool;
  cell_before_text : bool;
}

let pp_notebook ppf nb =
  Format.fprintf ppf "{file = %S; text = %S; regions = [%a]}" nb.file nb.text
    (Format.pp_print_list
       ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
       pp_region)
    nb.regions

let notebook =
  let gen =
    let* chunks, (crlf, final_newline), (file, stamp) =
      Gen.triple
        (Gen.list ~size:(Gen.int_range 0 6) (Gen.pair chunk separator))
        (Gen.pair Gen.bool Gen.bool)
        (Gen.pair (Gen.of_list files)
           (Gen.option (Gen.of_list [ ""; "\n"; "\n\n" ])))
    in
    let is_cell = function Cell _, _ -> true | Prose _, _ -> false in
    let cells = List.length (List.filter is_cell chunks) in
    let rec cell_before_text = function
      | (Cell _, "\n") :: (Prose _, _) :: _ -> true
      | _ :: rest -> cell_before_text rest
      | [] -> false
    in
    let+ regions = Gen.list ~size:(Gen.constant cells) region_gen in
    {
      file;
      text = render ~crlf ~final_newline ~stamp chunks;
      regions;
      crlf;
      ends_with_cell =
        (match List.rev chunks with c :: _ -> is_cell c | [] -> false);
      cell_before_text = cell_before_text chunks;
    }
  in
  Gen.with_pp pp_notebook gen

(* [stamp_hex_at s] is the position of the hex digest of the stamp of [s], the
   last [<!-- quill ] of [s], if any. *)
let stamp_hex_at s =
  let prefix = "<!-- quill " in
  let rec loop i =
    if i < 0 then None
    else if String.sub s i (String.length prefix) = prefix then
      Some (i + String.length prefix)
    else loop (i - 1)
  in
  loop (String.length s - String.length prefix)

(* [replace_hex s] is [s] with the hex digest of its stamp replaced. *)
let replace_hex s =
  match stamp_hex_at s with
  | None -> s
  | Some i ->
      String.sub s 0 i ^ hex ^ String.sub s (i + 32) (String.length s - i - 32)

(* What [with_regions t (stored regions)] does to the bytes [s] of [t]: with
   cells and a stamp, it replaces the stamp's digest; with cells and no stamp,
   it appends one; without cells, it removes the stamp, if any. *)
let changes_at_most_the_stamp ~file s =
  let t = parse ~file s in
  let out = Quill_doc.to_string (Quill_doc.with_regions t (regions t)) in
  match (Quill_doc.cells t, stamp_hex_at s) with
  | [], None -> equal string s out
  | [], Some _ -> starts_with ~prefix:out s
  | _, None -> starts_with ~prefix:s out
  | _, Some i ->
      equal int (String.length s) (String.length out);
      equal string (String.sub s 0 i) (String.sub out 0 i);
      equal string
        (String.sub s (i + 32) (String.length s - i - 32))
        (String.sub out (i + 32) (String.length s - i - 32))

(* [edit ~sub ~by s] is [s] with its first [sub] replaced by [by], if any. *)
let edit ~sub ~by s =
  let n = String.length sub in
  let rec find i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else find (i + 1)
  in
  match find 0 with
  | None -> None
  | Some i ->
      Some
        (String.sub s 0 i ^ by ^ String.sub s (i + n) (String.length s - i - n))

(* Laws *)

let laws =
  group "laws"
    [
      prop "reading then writing is the identity" notebook (fun nb ->
          cover "crlf" nb.crlf;
          let parse = parse ~file:nb.file in
          let t = parse nb.text in
          Law.round_trip string doc parse Quill_doc.to_string nb.text;
          Law.round_trip string doc parse Quill_doc.to_string
            (Quill_doc.to_string (Quill_doc.with_regions t nb.regions)));
      prop "the stored regions change at most the stamp" notebook (fun nb ->
          let has_stamp = Option.is_some (stamp_hex_at nb.text) in
          cover "a stale stamp" has_stamp;
          cover "a stamp without cells" (has_stamp && nb.regions = []);
          changes_at_most_the_stamp ~file:nb.file nb.text;
          let ran =
            Quill_doc.to_string
              (Quill_doc.with_regions (parse ~file:nb.file nb.text) nb.regions)
          in
          changes_at_most_the_stamp ~file:nb.file ran;
          changes_at_most_the_stamp ~file:nb.file (replace_hex ran));
      prop "written regions read back and are current" notebook (fun nb ->
          cover "a region ends the file" nb.ends_with_cell;
          cover "a cell precedes a line of text" nb.cell_before_text;
          cover "a cell" (nb.regions <> []);
          cover "a notebook named nb.md" (nb.file = "nb.md");
          let parse = parse ~file:nb.file in
          let check t =
            let t' =
              parse (Quill_doc.to_string (Quill_doc.with_regions t nb.regions))
            in
            equal (list region) nb.regions (regions t');
            equal ~msg:"stale" bool false (Quill_doc.stale t')
          in
          let t = parse nb.text in
          let empty = { Quill_doc.outputs = []; error = None } in
          check t;
          check
            (Quill_doc.with_regions t (List.map (fun _ -> empty) nb.regions)));
      prop "an edit to a cell or a region makes a notebook stale, another not"
        notebook (fun nb ->
          let parse = parse ~file:nb.file in
          let ran =
            Quill_doc.to_string
              (Quill_doc.with_regions (parse nb.text) nb.regions)
          in
          let stale_after what expected = function
            | None -> ()
            | Some s ->
                cover what true;
                equal ~msg:what bool expected (Quill_doc.stale (parse s))
          in
          let nl = if nb.crlf then "\r\n" else "\n" in
          stale_after "an edit to prose" false
            (edit ~sub:"prose" ~by:"words" ran);
          stale_after "an edit to a cell" true
            (edit ~sub:"cell_" ~by:"cell__" ran);
          stale_after "an edit to a region" true
            (edit ~sub:("output" ^ nl) ~by:("output" ^ nl ^ "z" ^ nl) ran));
      prop "with_regions is idempotent" notebook (fun nb ->
          cover "a cell" (nb.regions <> []);
          Law.idempotent doc
            (fun t -> Quill_doc.with_regions t nb.regions)
            (parse ~file:nb.file nb.text));
      prop "text is idempotent" (one_line_of text_pieces) (fun s ->
          let f s =
            match Quill_doc.text s with Some t -> (t :> string) | None -> ""
          in
          Law.idempotent string f s);
      prop "text is not empty and ends with a newline" (one_line_of text_pieces)
        (fun s ->
          match Quill_doc.text s with
          | None -> ()
          | Some t ->
              let t = (t :> string) in
              ends_with ~suffix:"\n" t);
    ]

(* Stored text *)

let stored_text_cases =
  cases "text stores what a terminal shows"
    ~id:(fun (s, _) -> Printf.sprintf "%S" s)
    [
      ("", None);
      ("\r", None);
      ("\n", Some "\n");
      ("a", Some "a\n");
      ("a\n", Some "a\n");
      ("a\r\nb", Some "a\nb\n");
      ("abc\rX", Some "Xbc\n");
      ("\xc3\xa9t\xc3\xa9\rx", Some "xt\xc3\xa9\n");
      ("a\tb", Some "a\tb\n");
      ("\x1b[31mred", Some "\\x1B[31mred\n");
      ("\xff", Some "\\xFF\n");
      ("\xc3", Some "\\xC3\n");
      ("\x00\x7f", Some "\\x00\\x7F\n");
    ]
    (fun (s, expected) ->
      equal (option string) expected
        (Option.map
           (fun (t : Quill_doc.text) -> (t :> string))
           (Quill_doc.text s)))

(* Errors *)

let fig_name = "nb.figures/" ^ hex ^ ".svg"
let cell_src = "```ocaml {.run}\nx\n```\n"

let error_rows =
  [
    ("raw HTML block", "<div>x</div>\n", (1, 0, 1, 12), "raw HTML");
    ("raw HTML inline", "a <br> b\n", (1, 2, 1, 6), "raw HTML");
    ("HTML after a comment", "<!-- a --> <b>\n", (1, 0, 1, 14), "raw HTML");
    ("comment closed by --!>", "<!-- a --!> b -->\n", (1, 0, 1, 17), "raw HTML");
    ("unclosed comment", "text\n\n<!-- a\nb\n", (3, 0, 4, 1), "never closed");
    ( "a beta cell's id",
      "<!-- quill:cell id=\"c_x\" -->\n" ^ cell_src,
      (1, 0, 1, 28),
      "beta format" );
    ( "a beta output's start",
      cell_src ^ "<!-- quill:output -->\n",
      (4, 0, 4, 21),
      "beta format" );
    ( "a beta output's end",
      "x\n\n<!-- /quill:output -->\n",
      (3, 0, 3, 22),
      "beta format" );
    ("a beta stdout", "<!-- out:stdout -->\n", (1, 0, 1, 19), "beta format");
    ("a beta stderr", "<!-- out:stderr -->\n", (1, 0, 1, 19), "beta format");
    ("a beta error", "<!-- out:error -->\n", (1, 0, 1, 18), "beta format");
    ( "a beta display",
      "<!-- out:display image/svg+xml -->\n",
      (1, 0, 1, 34),
      "beta format" );
    ( "a beta figures line",
      "<!-- quill:figures files -->\n",
      (1, 0, 1, 28),
      "beta format" );
    ( "a beta marker inline",
      "a <!-- out:stdout --> b\n",
      (1, 2, 1, 21),
      "beta format" );
    ("javascript link", "[a](javascript:x)\n", (1, 0, 1, 17), "javascript");
    ("data image", "![a](data:image/png;base64,AA)\n", (1, 0, 1, 30), "data");
    ( "javascript autolink",
      "<javascript:alert(1)>\n",
      (1, 0, 1, 21),
      "javascript" );
    ("file reference", "[a][r]\n\n[r]: file:///etc\n", (1, 0, 1, 6), "file");
    ("tab in a link", "[x](<java\tscript:alert(1)>)\n", (1, 0, 1, 27), "%20");
    ("tab reference", "[x](java&#9;script:alert(1))\n", (1, 0, 1, 28), "%20");
    ("newline reference", "[x](java&#10;script:x)\n", (1, 0, 1, 22), "%20");
    ("leading control", "[x](<\001javascript:x>)\n", (1, 0, 1, 20), "%20");
    ("leading space", "[x](< javascript:x>)\n", (1, 0, 1, 20), "%20");
    ("DEL in a link", "[x](<a\127b>)\n", (1, 0, 1, 10), "%20");
    ("space in an image", "![x](<a b.png>)\n", (1, 0, 1, 15), "%20");
    ( "tab in a reference definition",
      "[x][r]\n\n[r]: <java\tscript:x>\n",
      (1, 0, 1, 6),
      "%20" );
    ("open fence", "```ocaml\nlet x = 1\n", (1, 0, 2, 9), "never closed");
    ("::: line", "a\n:::\n", (2, 0, 2, 3), ":::");
    ("::: line in a quote", "> :::\n", (1, 2, 1, 5), ":::");
    ("::: line, CRLF", "a\r\n:::\r\n", (2, 0, 2, 3), ":::");
    ( "cell in a list",
      "- ```ocaml {.run}\n  x\n  ```\n",
      (1, 2, 3, 5),
      "top level" );
    ( "cell in a quote",
      "> ```ocaml {.run}\n> x\n> ```\n",
      (1, 2, 3, 5),
      "top level" );
    ( "attributes on python",
      "```python {.run}\nx\n```\n",
      (1, 3, 1, 16),
      "only ocaml" );
    ( "attributes without a space",
      "```ocaml{.run}\nx\n```\n",
      (1, 3, 1, 14),
      "only ocaml" );
    ( "unknown attribute",
      "```ocaml {.run .foo}\nx\n```\n",
      (1, 3, 1, 20),
      ".foo" );
    ("attribute twice", "```ocaml {.run .run}\nx\n```\n", (1, 3, 1, 20), "twice");
    ( ".states without a caption",
      "```ocaml {.run .states #g}\nx\n```\n",
      (1, 3, 1, 26),
      "caption" );
    ("no .run", "```ocaml {.hide}\nx\n```\n", (1, 3, 1, 16), ".run");
    ( "unclosed caption",
      "```ocaml {.run caption=\"a}\nx\n```\n",
      (1, 3, 1, 26),
      "never closed" );
    ( "caption with a backtick",
      "~~~ocaml {.run caption=\"a`b\"}\nx\n~~~\n",
      (1, 3, 1, 29),
      "backtick" );
    ("unclosed braces", "```ocaml {.run\nx\n```\n", (1, 3, 1, 14), "braces");
    ("output fence alone", "```output\nx\n```\n", (1, 0, 3, 3), "output fence");
    ( "output fence without a blank line",
      cell_src ^ "```output\ny\n```\n",
      (4, 0, 6, 3),
      "output fence" );
    ("error fence alone", "```error\nx\n```\n", (1, 0, 3, 3), "error fence");
    ( "error fence before an output",
      cell_src ^ "\n```error\ne\n```\n\n```output\no\n```\n",
      (5, 0, 7, 3),
      "last block" );
    ("figure in prose", "![a](" ^ fig_name ^ ")\n", (1, 0, 1, 53), "nb.figures/");
    ( "figure in a sentence",
      "see ![a](" ^ fig_name ^ ")\n",
      (1, 4, 1, 57),
      "nb.figures/" );
    ( "badly named figure",
      cell_src ^ "\n![a](nb.figures/xyz.svg)\n",
      (5, 0, 5, 24),
      "named" );
    ( "uppercase figure name",
      cell_src ^ "\n![a](nb.figures/" ^ String.uppercase_ascii hex ^ ".png)\n",
      (5, 0, 5, 53),
      "named" );
    ( "empty output fence",
      cell_src ^ "\n```output\n```\n",
      (5, 0, 6, 3),
      "at least one line" );
    ( "empty error fence",
      cell_src ^ "\n```error\n```\n",
      (5, 0, 6, 3),
      "at least one line" );
    ( "stamp before the last line",
      stamp_of hex ^ "\n\ntext\n",
      (1, 0, 1, 47),
      "last line" );
    ( "id twice",
      "```ocaml {.run #a}\nx\n```\n\n```ocaml {.run #a}\ny\n```\n",
      (5, 3, 5, 18),
      "taken" );
    ( "id of a heading",
      "# Intro\n\n```ocaml {.run #intro}\nx\n```\n",
      (3, 3, 3, 22),
      "heading" );
    ( "id of a heading's anchor, a space a dash",
      "# A  B\n\n```ocaml {.run #a--b}\nx\n```\n",
      (3, 3, 3, 21),
      "heading" );
    ( "id of a heading's anchor, non-ASCII kept",
      "# Stra\xc3\x9fe\n\n```ocaml {.run #stra\xc3\x9fe}\nx\n```\n",
      (3, 3, 3, 24),
      "heading" );
    ( "id of a heading's anchor, punctuation dropped",
      "# `Code`, *x*!\n\n```ocaml {.run #code-x}\nx\n```\n",
      (3, 3, 3, 23),
      "heading" );
    ( "id of a third repeated heading",
      "# A\n\n# A-1\n\n# A\n\n```ocaml {.run #a-2}\nx\n```\n",
      (7, 3, 7, 20),
      "heading" );
    ( "id with a quote",
      "```ocaml {.run #a\"b}\nx\n```\n",
      (1, 3, 1, 20),
      "letters" );
    ("id with a dot", "```ocaml {.run #a.b}\nx\n```\n", (1, 3, 1, 20), "letters");
    ( "id with brackets",
      "```ocaml {.run #<b>}\nx\n```\n",
      (1, 3, 1, 20),
      "letters" );
    ( "id of a repeated heading",
      "# A\n\n# A\n\n```ocaml {.run #a-1}\nx\n```\n",
      (5, 3, 5, 20),
      "heading" );
    ( "a math fence with words after it",
      "```math eq-x\nx\n```\n",
      (1, 3, 1, 12),
      "{#eq-x}" );
    ( "a math fence with a bad label",
      "```math {#eq.x}\nx\n```\n",
      (1, 3, 1, 15),
      "letters" );
    ( "a math fence with an empty label",
      "```math {#}\nx\n```\n",
      (1, 3, 1, 11),
      "letters" );
    ( "an equation's label twice",
      "```math {#eq-x}\nx\n```\n\n```math {#eq-x}\ny\n```\n",
      (5, 3, 5, 15),
      "taken" );
    ( "an equation's label of a cell",
      "```ocaml {.run #a}\nx\n```\n\n```math {#a}\ny\n```\n",
      (5, 3, 5, 12),
      "taken" );
    ( "a cell's id of an equation",
      "```math {#a}\ny\n```\n\n```ocaml {.run #a}\nx\n```\n",
      (5, 3, 5, 18),
      "taken" );
    ( "an equation's label of a heading",
      "# Intro\n\n```math {#intro}\ny\n```\n",
      (3, 3, 3, 16),
      "heading" );
  ]

(* A captioned cell on lines 1 to 3, then a blank line: an island after it
   starts on line 5. *)
let captioned = "```ocaml {.run caption=\"C.\"}\nx\n```\n\n"
let island html = "```html {.island}\n" ^ html ^ "\n```\n"

let island_rows =
  [
    ("an island alone", island "<p>", (1, 0, 3, 3), "captioned cell");
    ( "an island after a cell without a caption",
      cell_src ^ "\n" ^ island "<p>",
      (5, 0, 7, 3),
      "captioned cell" );
    ( "an island after text",
      captioned ^ "Text.\n\n" ^ island "<p>",
      (7, 0, 9, 3),
      "captioned cell" );
    ( "a second island after a cell",
      captioned ^ island "<p>" ^ "\n" ^ island "<p>",
      (9, 0, 11, 3),
      "captioned cell" );
    ( "an island in a list",
      captioned ^ "- ```html {.island}\n  x\n  ```\n",
      (5, 2, 7, 5),
      "top level" );
    ( "an unknown island attribute",
      captioned ^ "```html {.island .run}\nx\n```\n",
      (5, 3, 5, 22),
      ".island and .hide" );
    ( "html attributes without .island",
      captioned ^ "```html {.hide}\nx\n```\n",
      (5, 3, 5, 15),
      ".island and .hide" );
    ( ".island twice",
      captioned ^ "```html {.island .island}\nx\n```\n",
      (5, 3, 5, 25),
      "twice" );
    ( "an inline handler",
      captioned ^ island "<p>\n<button onclick=\"go()\">Go</button>",
      (7, 8, 7, 22),
      "onclick" );
    ( "an inline handler in capitals",
      captioned ^ island "<svg ONLOAD=go()></svg>",
      (6, 5, 6, 16),
      "onload" );
    ( "a src with a scheme",
      captioned ^ island "<script src=\"https://cdn.org/d3.js\"></script>",
      (6, 8, 6, 35),
      "relative" );
    ( "an absolute src",
      captioned ^ island "<script src=\"/d3.js\"></script>",
      (6, 8, 6, 20),
      "relative" );
    ( "a src with a query",
      captioned ^ island "<script src=\"d3.js?v=7\"></script>",
      (6, 8, 6, 23),
      "relative" );
    ( "a script with a src and text",
      captioned ^ island "<script src=\"d3.js\">go()</script>",
      (6, 0, 6, 0),
      "text of its own" );
    ( "a script holding <!--",
      captioned ^ island "<script>if (a <!--b) go()</script>",
      (6, 0, 6, 0),
      "<!--" );
    ( "a script never closed",
      captioned ^ island "<script>go()",
      (6, 0, 6, 0),
      "never closed" );
    ( "a comment never closed",
      captioned ^ island "<p>\n<!-- a",
      (7, 0, 7, 0),
      "never closed" );
    ( "a tag never closed",
      captioned ^ island "<canvas id=\"a\"",
      (6, 0, 6, 0),
      "never closed" );
    ( "a quoted value never closed",
      captioned ^ island "<canvas id=\"a>",
      (6, 8, 6, 8),
      "never closed" );
    ("a plaintext", captioned ^ island "<plaintext>", (6, 0, 6, 0), "plaintext");
    ( "a link to the figure directory outside a region",
      "[data](nb.figures/" ^ String.make 32 'a' ^ ".json)\n",
      (1, 0, 1, 56),
      "as its data" );
    ( "a data line whose name is not a digest",
      cell_src ^ "\n[data](nb.figures/x.json)\n",
      (5, 0, 5, 25),
      "HEX.json" );
    ( "a data line of another text",
      cell_src ^ "\n[the data](nb.figures/" ^ String.make 32 'a' ^ ".json)\n",
      (5, 0, 5, 60),
      "HEX.json" );
  ]

let island_accepted =
  [
    captioned ^ island "<p>x</p>";
    captioned ^ "```html {.island .hide}\n<p>x</p>\n```\n";
    captioned ^ "```html {.hide .island}\n<p>x</p>\n```\n";
    captioned ^ "```output\n1\n```\n\n" ^ island "<p>x</p>";
    captioned ^ island "<style>p::after { content: '<script' }</style>";
    captioned ^ island "<!-- <script> -->";
    captioned ^ island "<p title=\"onclick=go()\" data-on=\"x\">x</p>";
    captioned ^ island "<p>1 < 2 and 3 > 2</p>";
    captioned ^ island "<script src=\"lib/d3.v7.min.js\"></script>";
    "```html\n<b onclick=\"go()\">\n```\n";
  ]

let error_cases =
  cases "of_string rejects"
    ~id:(fun (name, _, _, _) -> name)
    (error_rows @ island_rows)
    (fun (_, s, expected, word) ->
      match errors s with
      | [ e ] ->
          equal span expected (loc_span e.loc);
          contains ~sub:word e.message
      | es -> failf "expected one error, got:@\n%a" pp_errors es)

(* A notebook quill's beta format wrote: each marker is an error, so that a run
   never takes the old outputs for the author's text. *)
let beta_notebook =
  test "of_string rejects each marker of a beta notebook" (fun () ->
      let s =
        "<!-- quill:figures files -->\n\
         # Beta\n\n\
         <!-- quill:cell id=\"c_1\" -->\n\
         ```ocaml {.run}\n\
         let x = 1\n\
         ```\n\
         <!-- quill:output -->\n\
         <!-- out:stdout -->\n\
         val x : int = 1\n\
         <!-- /quill:output -->\n"
      in
      let es = errors s in
      equal (list int) [ 1; 4; 8; 9; 11 ]
        (List.map (fun (e : Quill_doc.error) -> e.loc.first_line) es);
      List.iter
        (fun (e : Quill_doc.error) ->
          equal string
            "this is a marker of quill's beta format; see CHANGES.md under \
             Quill for its replacement"
            e.message)
        es)

(* Constructs quill gives no meaning, or allows. *)
let accepted_rows =
  [
    "\\:::\n";
    "`:::`\n";
    "::: x\n";
    "a :::\n";
    "*a*:::\n";
    ":::*a*\n";
    "```\n:::\n```\n";
    "<!-- a -->\n";
    "<!-->\n";
    "a <!-- b --> c\n";
    "[a](https://ocaml.org)\n";
    "[a](rel/path.md)\n";
    "[a](rel%20path.md)\n";
    "[a](#anchor)\n";
    "[a](mailto:a@b.org)\n";
    "<a@b.org>\n";
    "![a](other.png)\n";
    "![a](./nb.figures/x.svg)\n";
    "```ocaml\nx\n```\n";
    "```output foo\nx\n```\n";
    "- ```ocaml\n  x\n  ```\n";
    "> ```\n> x\n\nText.\n";
    "<!-- quill abc -->\n";
    "<!-- quill; -->\n";
    "<!-- quillx:cell -->\n";
    "<!-- see quill:cell -->\n";
    "# A\n\n```ocaml {.run #a-1}\nx\n```\n";
    "# A  B\n\n```ocaml {.run #a-b}\nx\n```\n";
    "# Stra\xc3\x9fe\n\n```ocaml {.run #strasse}\nx\n```\n";
    "```ocaml {.run #Fig_1-a}\nx\n```\n";
    "```ocaml {.run #\xc3\xa9t\xc3\xa9}\nx\n```\n";
    "```\n$x$\n```\n";
    "```math\nx\n```\n";
    "```math {#eq-x}\nx\n```\n";
    "~~~math   {#eq-x}\nx\n~~~\n";
  ]

let accepted_cases =
  cases "of_string accepts" ~id:(Printf.sprintf "%S")
    (accepted_rows @ island_accepted) (fun s -> ignore (parse s))

let pp_part ppf = function
  | Quill_doc.Markup m -> Format.fprintf ppf "Markup %S" m
  | Script t -> Format.fprintf ppf "Script %S" t
  | Src p -> Format.fprintf ppf "Src %S" p

let part = Testable.make ~pp:pp_part ~equal:( = )

let island_parts =
  cases "an island's HTML is cut at its scripts" ~id:fst
    [
      ( "a library, then an inline script",
        ( "<canvas></canvas>\n\
           <script src=\"a.js\"></script>\n\
           <script>let p = \"</p>\";</script>",
          Quill_doc.
            [
              Markup "<canvas></canvas>\n<script>";
              Src "a.js";
              Markup "</script>\n<script>";
              Script "let p = \"</p>\";";
              Markup "</script>\n";
            ] ) );
      ( "tags in capitals, attributes kept",
        ( "<SCRIPT SRC='b.js' type=module></SCRIPT >",
          [ Markup "<SCRIPT type=module>"; Src "b.js"; Markup "</SCRIPT >\n" ]
        ) );
      ( "a script that is no end tag inside raw text",
        ( "<textarea></script></textarea><script>go()</script>",
          [
            Markup "<textarea></script></textarea><script>";
            Script "go()";
            Markup "</script>\n";
          ] ) );
    ]
    (fun (_, (html, parts)) ->
      match Quill_doc.islands (parse (captioned ^ island html)) with
      | [ i ] ->
          equal (list part) parts i.parts;
          equal int 0 i.cell;
          equal bool false i.hide
      | is -> failf "%d islands" (List.length is))

let errors_tests =
  group "errors"
    [
      error_cases;
      beta_notebook;
      accepted_cases;
      island_parts;
      test "lists every error in file order" (fun () ->
          let es = errors "<div>\n\n```\nx\n" in
          equal (list span)
            [ (1, 0, 1, 5); (3, 0, 4, 1) ]
            (List.map (fun (e : Quill_doc.error) -> loc_span e.loc) es));
      test "a file that is not .md is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"nb.txt") (fun () ->
              Quill_doc.of_string ~file:"nb.txt" ""));
      test "pp_loc prints one line as the compiler does" (fun () ->
          let l =
            {
              Quill_doc.file;
              first_line = 3;
              first = 0;
              last_line = 3;
              last = 3;
            }
          in
          equal string "File \"nb.md\", line 3, characters 0-3"
            (Format.asprintf "%a" Quill_doc.pp_loc l));
      test "pp_loc prints lines as the compiler does" (fun () ->
          let l =
            {
              Quill_doc.file;
              first_line = 3;
              first = 0;
              last_line = 5;
              last = 3;
            }
          in
          equal string "File \"nb.md\", lines 3-5, characters 0-3"
            (Format.asprintf "%a" Quill_doc.pp_loc l));
      test "pp_error prints the location, then the message" (fun () ->
          let loc =
            {
              Quill_doc.file;
              first_line = 1;
              first = 0;
              last_line = 1;
              last = 2;
            }
          in
          let e = { Quill_doc.loc; message = "m" } in
          equal string "File \"nb.md\", line 1, characters 0-2:\nError: m"
            (Format.asprintf "%a" Quill_doc.pp_error e));
    ]

(* Math *)

(* [spans s] is the TeX of each inline math span of [s] written [$`…`$]. *)
let spans s =
  let inline _ acc = function
    | Cmarkit.Inline.Ext_math_span (m, _) ->
        Cmarkit.Folder.ret (Quill_doc.inline_math m :: acc)
    | _ -> Cmarkit.Folder.default
  in
  let folder = Cmarkit.Folder.make ~inline () in
  List.rev (Cmarkit.Folder.fold_doc folder [] (Quill_doc.doc (parse s)))

let labels s =
  let block _ acc = function
    | Cmarkit.Block.Ext_math_block (cb, _) ->
        Cmarkit.Folder.ret (Quill_doc.math_label cb :: acc)
    | _ -> Cmarkit.Folder.default
  in
  let folder = Cmarkit.Folder.make ~block () in
  List.rev (Cmarkit.Folder.fold_doc folder [] (Quill_doc.doc (parse s)))

(* What GitHub does with a source, where it was observed: it draws math between
   bare dollars, which quill rejects, or as quill does, from [$`…`$], or shows
   text. *)
type github = Bare_math | Same_math | Shows_text | Unobserved

(* Each source, what GitHub does with it, and the spans [of_string] rejects, as
   (first line, first byte, last line, byte after the last). *)
let bare_dollars =
  [
    ({|$\{a, b\}$|}, Bare_math, [ (1, 0, 1, 10) ]);
    ({|$\|x\| \, y \; z$|}, Bare_math, [ (1, 0, 1, 17) ]);
    ({|$a \\ b$|}, Bare_math, [ (1, 0, 1, 8) ]);
    ( {|$$\begin{pmatrix} a & b \\ c & d\end{pmatrix}$$|},
      Bare_math,
      [ (1, 0, 1, 47) ] );
    ("$$\nx\n$$", Bare_math, [ (1, 0, 3, 2) ]);
    ("$x$", Bare_math, [ (1, 0, 1, 3) ]);
    ("$$x$", Bare_math, [ (1, 0, 1, 4) ]);
    ("$x$$", Bare_math, [ (1, 0, 1, 4) ]);
    ({|$\$5 + x$|}, Shows_text, [ (1, 0, 1, 9) ]);
    ("matrix $$a$$ inline", Shows_text, [ (1, 7, 1, 12) ]);
    ("$5-$10", Shows_text, [ (1, 0, 1, 4) ]);
    ("$5/$10", Shows_text, [ (1, 0, 1, 4) ]);
    ("$HOME/$PATH", Shows_text, [ (1, 0, 1, 7) ]);
    ("$x$1", Shows_text, [ (1, 0, 1, 3) ]);
    ("$x$a", Shows_text, [ (1, 0, 1, 3) ]);
    ({|$`\{a\} \\ \|x\| \, y`$|}, Same_math, []);
    ("$$ x $$", Unobserved, []);
    ("[a](u$x$.md)", Shows_text, []);
    ("[a](https://x.org/?$filter=a&$top=5)", Shows_text, []);
    ({|[a](u "$x$")|}, Shows_text, []);
    ("![a](u$x$.png)", Shows_text, []);
    ("[a][r]\n\n[r]: u$x$.md", Shows_text, []);
    ("<https://x.org/$x$>", Shows_text, []);
    ("a <!-- $x$ --> b", Shows_text, []);
    ("[$x$](u.md)", Bare_math, [ (1, 1, 1, 4) ]);
    ("[a](u$x$.md) and $y$", Bare_math, [ (1, 17, 1, 20) ]);
    ({|\\$x$|}, Unobserved, [ (1, 2, 1, 5) ]);
    ("$``x`$", Unobserved, [ (1, 0, 1, 6) ]);
    ("So $`a`b`$.", Unobserved, [ (1, 3, 1, 10) ]);
    ("$a$ and $b$", Unobserved, [ (1, 0, 1, 3); (1, 8, 1, 11) ]);
    ("a $x\ny$ b", Unobserved, [ (1, 2, 2, 2) ]);
    ("# The $n$ page", Unobserved, [ (1, 6, 1, 9) ]);
    ("- a $x$", Unobserved, [ (1, 4, 1, 7) ]);
    ("> a $x$", Unobserved, [ (1, 4, 1, 7) ]);
    ("| a | b |\n|---|---|\n| $x$ | y |", Unobserved, [ (3, 2, 3, 5) ]);
    ("| a | b |\n|---|---|\n| $a | b$ |", Unobserved, []);
    ("$`x`$ and $`` a`b ``$", Same_math, []);
    ({|A price, \$5, and \$10.|}, Shows_text, []);
    ("From $5 to $10.", Unobserved, []);
    ("It costs $5.", Unobserved, []);
    ({|\$x$|}, Unobserved, []);
    ("$ x$", Unobserved, []);
    ("a $x\n$ b", Unobserved, []);
    ("$$$x$$$", Unobserved, []);
    ("`$x$` in code", Unobserved, []);
    ("`a $` b$", Unobserved, []);
  ]

let bare_dollar_spans =
  cases "rejects math between bare dollars"
    ~id:(fun (s, _, _) -> String.escaped s)
    bare_dollars
    (fun (source, github, expected) ->
      let rejected =
        match Quill_doc.of_string ~file (source ^ "\n") with
        | Ok _ -> []
        | Error es ->
            List.iter
              (fun (e : Quill_doc.error) ->
                contains ~sub:"$`…`$" e.message;
                contains ~sub:{|\$|} e.message)
              es;
            List.map (fun (e : Quill_doc.error) -> loc_span e.loc) es
      in
      equal (list span) expected rejected;
      match github with
      | Bare_math ->
          equal ~msg:"GitHub draws math between bare dollars" bool true
            (rejected <> [])
      | Same_math ->
          equal ~msg:"GitHub draws math as quill does" (list span) [] rejected
      | Shows_text | Unobserved -> ())

let math_tests =
  group "math"
    [
      bare_dollar_spans;
      cases "reads the TeX of inline math" ~id:fst
        [
          ("$`x^2`$", Some "x^2");
          ("$` x `$", Some "x");
          ("$`  x  `$", Some " x ");
          ("$` `$", Some " ");
          ("$`` a`b ``$", Some "a`b");
          ("$`a\nb`$", Some "a b");
        ]
        (fun (s, expected) ->
          equal (list (option string)) [ expected ] (spans (s ^ "\n")));
      cases "reads the label of a math fence" ~id:fst
        [
          ("```math\nx\n```", None);
          ("```math {#eq-x}\nx\n```", Some "eq-x");
          ("~~~ math {#Fig_1}\nx\n~~~", Some "Fig_1");
        ]
        (fun (s, expected) ->
          equal (list (option string)) [ expected ] (labels (s ^ "\n")));
    ]

(* Reading *)

let one_cell s =
  match Quill_doc.cells (parse s) with
  | [ c ] -> c
  | cs -> failf "expected one cell, got %d" (List.length cs)

let reading =
  group "reading"
    [
      test "a cell's attributes and source" (fun () ->
          let c =
            one_cell
              "Intro.\n\n\
               ```ocaml {.run .hide .fails .states #fig caption=\"A b.\"}\n\
               let x = 1\n\n\
               let y = 2\n\
               ```\n"
          in
          equal span (3, 0, 3, 56) (loc_span c.loc);
          equal string "let x = 1\n\nlet y = 2\n" c.source;
          equal (triple bool bool bool) (true, true, true)
            (c.hide, c.fails, c.states);
          equal (option string) (Some "fig") c.id;
          equal (option string) (Some "A b.") c.caption);
      test "a cell without attributes is a listing" (fun () ->
          equal int 0
            (List.length (Quill_doc.cells (parse "```ocaml\nx\n```\n"))));
      test "an empty cell has an empty source" (fun () ->
          equal string "" (one_cell "```ocaml {.run}\n```\n").source);
      test "a region of a tilde fence after two blank lines" (fun () ->
          let c = one_cell (cell_src ^ "\n\n~~~output\na\n~~~\n") in
          equal region
            { outputs = [ Text (stored "a\n") ]; error = None }
            c.region);
      test "a region in a CRLF file" (fun () ->
          let c =
            one_cell
              "```ocaml {.run}\r\n\
               x\r\n\
               ```\r\n\
               \r\n\
               ```output\r\n\
               a\r\n\
               b\r\n\
               ```\r\n"
          in
          equal region
            { outputs = [ Text (stored "a\nb\n") ]; error = None }
            c.region);
      test "a figure by reference, with emphasis in its alt" (fun () ->
          let c =
            one_cell
              (cell_src ^ "\n![alt *t*][f]\n\n[f]: nb.figures/" ^ hex ^ ".png\n")
          in
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Png;
              alt = "alt t";
            }
          in
          equal region { outputs = [ Figure f ]; error = None } c.region);
      test "an error fence ends a region" (fun () ->
          let c =
            one_cell (cell_src ^ "\n```output\no\n```\n\n```error\ne\n```\n")
          in
          equal region
            { outputs = [ Text (stored "o\n") ]; error = Some (stored "e\n") }
            c.region);
      test "a paragraph ends a region" (fun () ->
          let t = parse (cell_src ^ "\n```output\no\n```\n\nText.\n") in
          equal int 1 (List.length (Quill_doc.cells t)));
      test "doc has one Cell block per cell and no stamp" (fun () ->
          let t =
            Quill_doc.with_regions
              (parse (cell_src ^ "\nText.\n\n" ^ cell_src))
              [
                { outputs = [ Text (stored "o\n") ]; error = None };
                { outputs = []; error = None };
              ]
          in
          let blocks =
            match Cmarkit.Doc.block (Quill_doc.doc t) with
            | Cmarkit.Block.Blocks (bs, _) -> bs
            | b -> [ b ]
          in
          let is_cell = function Quill_doc.Cell _ -> true | _ -> false in
          let is_html = function
            | Cmarkit.Block.Html_block _ -> true
            | _ -> false
          in
          equal int 2 (List.length (List.filter is_cell blocks));
          equal int 0 (List.length (List.filter is_html blocks)));
      test "doc gives each heading its anchor" (fun () ->
          let t = parse "# A  B\n\n# A  B\n\n> ## Quoted, *it*\n" in
          let block _ ids = function
            | Cmarkit.Block.Heading (h, _) ->
                Cmarkit.Folder.ret (Cmarkit.Block.Heading.id h :: ids)
            | _ -> Cmarkit.Folder.default
          in
          let ids =
            Cmarkit.Folder.fold_doc
              (Cmarkit.Folder.make ~block ())
              [] (Quill_doc.doc t)
          in
          equal
            (list (option string))
            [ Some "a--b"; Some "a--b-1"; Some "quoted-it" ]
            (List.rev_map (Option.map (function `Auto id | `Id id -> id)) ids));
      cases "doc's heading anchor is GitHub's"
        ~id:(fun (heading, _) -> Printf.sprintf "%S" heading)
        [
          ("Filters near z = \xc2\xb11", "filters-near-z--1");
          ("Ship it \xf0\x9f\x9a\x80", "ship-it-");
          ("\xc3\x89T\xc3\x89 \xce\xa9", "\xc3\xa9t\xc3\xa9-\xcf\x89");
          ("Stra\xc3\x9fe", "stra\xc3\x9fe");
          ("1\xc2\xbd x\xcc\x83", "1\xc2\xbd-x\xcc\x83");
          ("\xc4\xb0", "i\xcc\x87");
          ("\xc4\x80\xc4\x81\xc4\x82", "\xc4\x81\xc4\x81\xc4\x83");
          ("\xf0\x9e\xa4\xa1", "\xf0\x9e\xa5\x83");
          ("a_b-c \xe2\x80\x94 d", "a_b-c--d");
        ]
        (fun (heading, expected) ->
          let block _ ids = function
            | Cmarkit.Block.Heading (h, _) ->
                Cmarkit.Folder.ret (Cmarkit.Block.Heading.id h :: ids)
            | _ -> Cmarkit.Folder.default
          in
          let ids =
            Cmarkit.Folder.fold_doc
              (Cmarkit.Folder.make ~block ())
              []
              (Quill_doc.doc (parse ("# " ^ heading ^ "\n")))
          in
          equal
            (list (option string))
            [ Some expected ]
            (List.map (Option.map (function `Auto id | `Id id -> id)) ids));
      cases "doc reads a table's second row alone as its delimiter row"
        ~id:(fun (source, _) -> Printf.sprintf "%S" source)
        (let delimited = [ "header"; "delimiters"; "data" ] in
         [
           ("| a |\n|---|\n| 1 |\n", delimited);
           ("| a |\n| --- |\n| 1 |\n", delimited);
           ("| a |\n|  :---:  |\n| 1 |\n", delimited);
           ("| a |\n| ---: |\n| 1 |\n", delimited);
           ("| a |\n|:--|\n| 1 |\n", delimited);
           ( "| a | b |\n| - | - |\n| 1 | 2 |\n| - | - |\n| 3 | 4 |\n",
             [ "header"; "delimiters"; "data"; "data"; "data" ] );
           ( "| a |\n|---|\n| 1 |\n|:-:|\n| 2 |\n",
             [ "header"; "delimiters"; "data"; "data"; "data" ] );
           ("| 1 |\n| 2 |\n| - |\n", [ "data"; "data"; "data" ]);
           ("|---|\n| 1 |\n", [ "data"; "data" ]);
         ])
        (fun (source, expected) ->
          let kind ((row, _), _) =
            match row with
            | `Header _ -> "header"
            | `Sep _ -> "delimiters"
            | `Data _ -> "data"
          in
          let block _ kinds = function
            | Cmarkit.Block.Ext_table (table, _) ->
                Cmarkit.Folder.ret
                  (List.map kind (Cmarkit.Block.Table.rows table) @ kinds)
            | _ -> Cmarkit.Folder.default
          in
          let kinds =
            Cmarkit.Folder.fold_doc
              (Cmarkit.Folder.make ~block ())
              []
              (Quill_doc.doc (parse source))
          in
          equal (list string) expected kinds);
      test "figure_dir and figure_path name the figure directory" (fun () ->
          let t = parse ~file:"dir/nb.md" "" in
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Svg;
              alt = "";
            }
          in
          equal string "nb.figures" (Quill_doc.figure_dir t);
          equal string
            ("nb.figures/" ^ hex ^ ".svg")
            (Quill_doc.figure_path t f));
    ]

(* Writing *)

let figure alt =
  { Quill_doc.digest = Digest.BLAKE128.of_hex hex; format = Svg; alt }

let figure_region alt =
  { Quill_doc.outputs = [ Figure (figure alt) ]; error = None }

let one_text s = [ { Quill_doc.outputs = [ Text (stored s) ]; error = None } ]
let written s rs = Quill_doc.to_string (Quill_doc.with_regions (parse s) rs)

let writing =
  group "writing"
    [
      test "a fence is longer than the text's backtick runs" (fun () ->
          contains ~sub:"\n`````output\n"
            (written cell_src (one_text "a ```` b\n")));
      test "a fence is at least three backticks" (fun () ->
          contains ~sub:"\n```output\n" (written cell_src (one_text "a\n")));
      test "a region uses the line ending before it" (fun () ->
          contains ~sub:"```\r\n\r\n```output\r\na\r\n```"
            (written "```ocaml {.run}\r\nx\r\n```\r\n" (one_text "a\n")));
      test "a figure before a line of text stays its own paragraph" (fun () ->
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Svg;
              alt = "a";
            }
          in
          let t =
            parse
              (written (cell_src ^ "Text.\n")
                 [ { outputs = [ Figure f ]; error = None } ])
          in
          equal (list region)
            [ { outputs = [ Figure f ]; error = None } ]
            (regions t));
      cases "a cell ends at its region's last line, or its fence's"
        ~id:(fun (s, _) -> String.escaped s)
        [
          ("```ocaml {.run}\nx\n```\n\nText.\n", "```ocaml {.run}\nx\n```");
          ( "```ocaml {.run}\r\nx\r\n```\r\n\r\n```output\r\na\r\n```\r\n",
            "```ocaml {.run}\r\nx\r\n```\r\n\r\n```output\r\na\r\n```" );
        ]
        (fun (s, before) ->
          equal int (String.length before) (Quill_doc.cell_end (parse s) 0));
      test "a document without cells is unchanged" (fun () ->
          equal string "Text.\n" (written "Text.\n" []));
      test "a document without cells loses its stamp" (fun () ->
          equal string "Text.\n"
            (written ("Text.\n\n" ^ stamp_of hex ^ "\n") []));
      test "a document with cells and no stamp gets one" (fun () ->
          let s = written cell_src [ { outputs = []; error = None } ] in
          starts_with ~prefix:(cell_src ^ "\n<!-- quill ") s);
      cases "a figure reads back from a notebook named" ~id:Fun.id
        [
          "my notes.md";
          "my <notes>.md";
          "a(b).md";
          "a(b.md";
          "a)b.md";
          "<x.md";
          "a\\*b.md";
          "back\\slash.md";
          "tab\tname.md";
          "a&amp;b.md";
          "a#b.md";
          "notes:v2.md";
          "a\x01b.md";
          "a\nb.md";
        ] (fun file ->
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Svg;
              alt = "a";
            }
          in
          let rs = [ { Quill_doc.outputs = [ Figure f ]; error = None } ] in
          let t = Quill_doc.with_regions (parse ~file cell_src) rs in
          equal (list region) rs (regions (parse ~file (Quill_doc.to_string t))));
      cases "a figure's destination percent-encodes the notebook's name" ~id:fst
        ([
           ("a#b.md", "a%23b.figures/");
           ("a?b.md", "a%3Fb.figures/");
           ("a&amp;b.md", "a%26amp%3Bb.figures/");
           ("my notes.md", "my%20notes.figures/");
           ("\xc3\xa9t\xc3\xa9.md", "%C3%A9t%C3%A9.figures/");
           ("a-b_c.~d.md", "a-b_c.~d.figures/");
         ]
        (* Windows names no file with a colon: its paths read one as a drive's
           or a stream's. *)
        @ if Sys.win32 then [] else [ ("notes:v2.md", "notes%3Av2.figures/") ])
        (fun (file, dest) ->
          let t =
            Quill_doc.with_regions (parse ~file cell_src) [ figure_region "a" ]
          in
          contains ~sub:("](" ^ dest ^ hex) (Quill_doc.to_string t));
      test "a figure's path is a file path" (fun () ->
          let t = parse ~file:"a#b.md" "" in
          equal string
            ("a#b.figures/" ^ hex ^ ".svg")
            (Quill_doc.figure_path t (figure "a")));
      test "an alt text escapes only what Markdown would read" (fun () ->
          contains ~sub:"![A square, 1. (b) #2!]("
            (written cell_src [ figure_region "A square, 1. (b) #2!" ]);
          contains ~sub:"![a\\\\ \\` \\* \\_ \\[\\] \\< \\& \\~ \\$]("
            (written cell_src [ figure_region "a\\ ` * _ [] < & ~ $" ]));
      test "a new region before a line of text is followed by a blank line"
        (fun () ->
          starts_with
            ~prefix:(cell_src ^ "\n```output\na\n```\n\nText.\n\n<!-- quill ")
            (written (cell_src ^ "Text.\n") (one_text "a\n")));
      test "a removed stamp keeps the blanks that end the line before"
        (fun () ->
          equal string "Text.  \n"
            (written ("Text.  \n\n" ^ stamp_of hex ^ "\n") []));
      test "a removed stamp after a list keeps the list's line" (fun () ->
          equal string "- a\r\n"
            (written ("- a\r\n\r\n\r\n" ^ stamp_of hex ^ "\r\n") []));
      test "too few regions are refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"regions") (fun () ->
              written cell_src []));
      test "an alt text with a newline is refused" (fun () ->
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Svg;
              alt = "a\nb";
            }
          in
          raises_match (Exn.invalid_arg ~sub:"alt") (fun () ->
              written cell_src [ { outputs = [ Figure f ]; error = None } ]));
      test "an alt text of invalid UTF-8 is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"alt") (fun () ->
              written cell_src [ figure_region "a\xff" ]));
      test "an alt text with U+0000 is refused" (fun () ->
          let f =
            {
              Quill_doc.digest = Digest.BLAKE128.of_hex hex;
              format = Svg;
              alt = "a\x00";
            }
          in
          raises_match (Exn.invalid_arg ~sub:"alt") (fun () ->
              written cell_src [ { outputs = [ Figure f ]; error = None } ]));
    ]

(* Staleness *)

let stale expected s = equal bool expected (Quill_doc.stale (parse s))

let staleness =
  let ran = written (cell_src ^ "\nText.\n") (one_text "out\n") in
  group "stale"
    [
      test "a document without cells is not stale" (fun () ->
          stale false "Text.\n");
      test "a document with cells and no stamp is stale" (fun () ->
          stale true cell_src);
      test "a document that ran is not stale" (fun () -> stale false ran);
      test "a stamp of other cells with the same bytes is stale" (fun () ->
          let two = "```ocaml {.run}\nx\n```\n\n```ocaml {.run}\ny\n```\n" in
          let ran =
            written two
              [ { outputs = []; error = None }; { outputs = []; error = None } ]
          in
          let stamp =
            String.sub ran
              (String.length two + 1)
              (String.length (stamp_of hex))
          in
          stale false (two ^ "\n" ^ stamp ^ "\n");
          stale true
            ("```ocaml {.run}\nx\nocaml {.run}y\n```\n\n" ^ stamp ^ "\n"));
    ]

(* Prose *)

(* [normal s] is [s] without the blank lines that start and end it, as a prose
   block holds it. *)
let normal s =
  let blank l = String.for_all (fun c -> c = ' ' || c = '\t') l in
  let rec drop = function l :: ls when blank l -> drop ls | ls -> ls in
  let lines = String.split_on_char '\n' s in
  String.concat "\n" (List.rev (drop (List.rev (drop lines))))

(* A third of the texts are empty and a sixth hold a cell: about a third of the
   blocks drawn hold text, so emptying one needs empty texts that often for
   every run to reach it. *)
let texts =
  Gen.frequency
    [
      (2, Gen.of_list [ ""; "\n" ]);
      (1, Gen.constant "```ocaml {.run}\nlet cell_z = 3\n```");
      ( 3,
        Gen.of_list
          [
            "Some *prose*.";
            "\n\nTwo\n\nparagraphs.\n\n";
            "- An item.\n  more";
            "    indented";
            "Trailing  ";
            "## Heading";
            "> A quote.";
            "```ocaml\nlet listing = 1\n```";
            "<!-- A comment. -->";
          ] );
    ]

let written_prose t k s =
  match Quill_doc.with_prose t k s with
  | Ok t -> t
  | Error e -> failf "block %d does not take %S: %a" k s Quill_doc.pp_error e

let prose_refused t k s =
  match Quill_doc.with_prose t k s with
  | Ok t' -> failf "block %d takes %S: %S" k s (Quill_doc.to_string t')
  | Error (e : Quill_doc.error) -> e.message

(* A cell as the author wrote it, which a prose edit keeps. *)
let as_written (c : Quill_doc.cell) = (c.source, c.fails, c.hide, c.id)
let as_written_t = quad string bool bool (option string)
let code_cell = "Text can't hold a code cell; add one with + Code"

let two_cells =
  "# T\n\n\
   Intro.\n\n\
   ```ocaml {.run}\n\
   let x = 1\n\
   ```\n\n\
   Middle with [a].\n\n\
   ```ocaml {.run}\n\
   let y = 2\n\
   ```\n"

let ran nb = Quill_doc.with_regions (parse ~file:nb.file nb.text) nb.regions

let prose_tests =
  group "prose"
    [
      cases "prose gives the text before, between and after the cells"
        ~id:(fun (s, _) -> Printf.sprintf "%S" s)
        [
          ("Text.\n", [ "Text." ]);
          ("", [ "" ]);
          ( "\n\
             # T\n\n\
             Intro.\n\n\
             ```ocaml {.run}\n\
             x\n\
             ```\n\n\
             ```output\n\
             1\n\
             ```\n\n\n\
             Mid\r\n\
             dle\n\
            \  \n\
             ```ocaml {.run}\n\
             y\n\
             ```\n\n" ^ stamp_of hex ^ "\n",
            [ "# T\n\nIntro."; "Mid\ndle"; "" ] );
          ("```ocaml {.run}\nx\n```\nTrailing  \n\n\n", [ ""; "Trailing  " ]);
        ]
        (fun (s, blocks) ->
          equal (list string) blocks (Quill_doc.prose (parse s)));
      prop "prose has a block more than cells, and its own text keeps the bytes"
        notebook (fun nb ->
          let t = ran nb in
          let blocks = Quill_doc.prose t in
          cover "a cell" (nb.regions <> []);
          cover "an empty block" (List.mem "" blocks);
          equal ~msg:"blocks" int
            (List.length (Quill_doc.cells t) + 1)
            (List.length blocks);
          List.iteri (fun k s -> equal doc t (written_prose t k s)) blocks);
      prop "a text written reads back, and the cells and other blocks stay"
        (Gen.with_pp
           (fun ppf (nb, (k, s)) ->
             Format.fprintf ppf "%S in block %d of %a" s k pp_notebook nb)
           (Gen.pair notebook (Gen.pair (Gen.int_range 0 6) texts)))
        (fun (nb, (k, s)) ->
          let t = ran nb in
          let blocks = Quill_doc.prose t in
          let k = k mod List.length blocks in
          let old = List.nth blocks k in
          match Quill_doc.with_prose t k s with
          | Error e ->
              cover "a text holding a cell is refused" (e.message = code_cell)
          | Ok t' ->
              cover "written" true;
              cover "written in CRLF" nb.crlf;
              cover "into an empty block" (old = "" && normal s <> "");
              cover "emptying a block" (old <> "" && normal s = "");
              cover "after the last cell" (k > 0 && k = List.length blocks - 1);
              equal ~msg:"blocks" (list string)
                (List.mapi (fun j b -> if j = k then normal s else b) blocks)
                (Quill_doc.prose t');
              let cells t = List.map as_written (Quill_doc.cells t) in
              equal ~msg:"cells" (list as_written_t) (cells t) (cells t');
              equal ~msg:"regions" (list region) (regions t) (regions t');
              equal ~msg:"stale" bool false (Quill_doc.stale t');
              (* A file without a line break left writes [\n]. *)
              let broken = String.contains (Quill_doc.to_string t') '\n' in
              if old <> "" && normal s <> "" && broken then
                equal ~msg:"the old text back" doc t (written_prose t' k old));
      cases "with_prose writes the block's bytes"
        ~id:(fun (s, k, text, _) ->
          Printf.sprintf "%S in block %d of %S" text k s)
        [
          ( "# T\n\n```ocaml {.run}\nx\n```\n\n```ocaml {.run}\ny\n```\n",
            1,
            "Hi",
            "# T\n\n```ocaml {.run}\nx\n```\n\nHi\n\n```ocaml {.run}\ny\n```\n"
          );
          ( "# T\n\n\
             ```ocaml {.run}\n\
             x\n\
             ```\n\n\n\
             Hi\n\n\n\
             ```ocaml {.run}\n\
             y\n\
             ```\n",
            1,
            "\n\n",
            "# T\n\n```ocaml {.run}\nx\n```\n\n```ocaml {.run}\ny\n```\n" );
          ( "# T\n\n\
             ```ocaml {.run}\n\
             x\n\
             ```\n\n\n\
             Hi\n\n\n\
             ```ocaml {.run}\n\
             y\n\
             ```\n",
            1,
            "Ho\nhum\n",
            "# T\n\n\
             ```ocaml {.run}\n\
             x\n\
             ```\n\n\n\
             Ho\n\
             hum\n\n\n\
             ```ocaml {.run}\n\
             y\n\
             ```\n" );
          ( "# T\n\n```ocaml {.run}\nx\n```\n\n" ^ stamp_of hex ^ "\n",
            1,
            "End",
            "# T\n\n```ocaml {.run}\nx\n```\n\nEnd\n\n" ^ stamp_of hex ^ "\n" );
          ( "# T\n\n```ocaml {.run}\nx\n```",
            1,
            "End",
            "# T\n\n```ocaml {.run}\nx\n```\n\nEnd\n" );
          ("# T\r\n\r\nA\r\n", 0, "# T\n\nB\nC", "# T\r\n\r\nB\r\nC\r\n");
        ]
        (fun (s, k, text, bytes) ->
          equal string bytes
            (Quill_doc.to_string (written_prose (parse s) k text)));
      cases "with_prose refuses a text that changes another block"
        ~id:(fun (k, s, _) -> Printf.sprintf "%S in block %d" s k)
        [
          (1, "```ocaml {.run}\nlet z = 3\n```", Some code_cell);
          (1, "Text.\n\n<!-- open", None);
          (1, "```ocaml {.hide}\nlet z = 3\n```", None);
          (1, "```\nopen", None);
          (1, "```output\n1\n```", None);
          (2, "[a]: https://ocaml.org", None);
          (2, stamp_of hex, None);
          (1, "a\rb", None);
        ]
        (fun (k, s, message) ->
          let why = prose_refused (parse two_cells) k s in
          Option.iter (fun m -> equal string m why) message);
      test "with_prose takes a block of the document" (fun () ->
          let t = parse two_cells in
          raises_match (Exn.invalid_arg ~sub:"block") (fun () ->
              Quill_doc.with_prose t 3 "x");
          raises_match (Exn.invalid_arg ~sub:"block") (fun () ->
              Quill_doc.with_prose t (-1) "x"));
    ]

let () =
  exit
    (run "quill_doc"
       [
         laws;
         prose_tests;
         group "text" [ stored_text_cases ];
         errors_tests;
         math_tests;
         reading;
         writing;
         staleness;
       ])
