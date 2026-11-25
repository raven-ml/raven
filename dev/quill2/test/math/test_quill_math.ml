(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let strf = Printf.sprintf

let converted ~display tex =
  match Quill_math.to_mathml ~display tex with
  | Ok f -> f
  | Error e -> failf "%S fails at %d-%d: %s" tex e.first e.last e.message

(* The formula as a page shows it: its pieces side by side, if it has any. *)
let convert ~display tex =
  match converted ~display tex with
  | { pieces = []; mathml; _ } -> mathml
  | { pieces; _ } ->
      String.concat ""
        (List.map (fun (p : Quill_math.formula) -> p.mathml) pieces)

let math body = "<math>" ^ body ^ "</math>"
let block body = "<math display=\"block\">" ^ body ^ "</math>"

(* [occurrences ~sub s] is how many times [sub] occurs in [s]. *)
let occurrences ~sub s =
  let n = String.length sub in
  let rec go i k =
    if i + n > String.length s then k
    else if String.sub s i n = sub then go (i + n) (k + 1)
    else go (i + 1) k
  in
  go 0 0

(* [without ~sub s] is [s] without its occurrences of [sub]. *)
let without ~sub s =
  let n = String.length sub in
  let b = Buffer.create (String.length s) in
  let rec go i =
    if i >= String.length s then Buffer.contents b
    else if i + n <= String.length s && String.sub s i n = sub then go (i + n)
    else (
      Buffer.add_char b s.[i];
      go (i + 1))
  in
  go 0

(* Pieces of the shapes the interface states. *)

let mi s = strf "<mi>%s</mi>" s
let upright s = strf "<mi mathvariant=\"normal\">%s</mi>" s
let mn s = strf "<mn>%s</mn>" s
let mo s = strf "<mo>%s</mo>" s

(* An operator in a script, spaced as TeX spaces it there. *)
let tight s = strf "<mo lspace=\"0em\" rspace=\"0em\">%s</mo>" s

(* An operator that ends a piece of inline math, or starts one, spaced as in the
   formula whole. *)
let infix s = strf "<mo form=\"infix\">%s</mo>" s

(* Where inline math is cut into two [<math>] elements. *)
let cut = "</math><math>"
let bare s = strf "<mo stretchy=\"false\">%s</mo>" s

let bar s =
  strf "<mo lspace=\"0em\" rspace=\"0em\" stretchy=\"false\">%s</mo>" s

let mrow s = "<mrow>" ^ s ^ "</mrow>"
let mtext s = strf "<mtext>%s</mtext>" s
let nbsp = "\u{00A0}"
let prime s = strf "<mo class=\"prime\" lspace=\"0em\" rspace=\"0em\">%s</mo>" s
let space em = strf "<mspace width=\"%sem\"></mspace>" em
let thin = space "0.1667"
let apply = "<mo>\u{2061}</mo>"
let tag t a b = strf "<%s>%s%s</%s>" t a b t

(* A radical, with the class of the surd its radicand needs: 0 for the font's
   base glyph, 1 for its first larger form, none for a taller one. *)
let radical ?surd t radicand index =
  let cls = Option.fold ~none:"" ~some:(strf " class=\"surd-%d\"") surd in
  strf "<%s%s>%s%s</%s>" t cls radicand index t

let sqrt ?surd radicand = radical ?surd "msqrt" radicand ""

let fence form s =
  strf "<mo fence=\"true\" form=\"%s\" stretchy=\"true\">%s</mo>" form s

let fenced l body r = mrow (fence "prefix" l ^ body ^ fence "postfix" r)
let cell s = "<mtd>" ^ s ^ "</mtd>"
let tr cells = "<mtr>" ^ String.concat "" (List.map cell cells) ^ "</mtr>"

let table ?(display = false) cls rows =
  strf "<mtable class=\"%s\" displaystyle=\"%b\">%s</mtable>" cls display
    (String.concat "" (List.map tr rows))

let ab_cd = table "matrix" [ [ mi "a"; mi "b" ]; [ mi "c"; mi "d" ] ]
let accent cls s = strf "<mo class=\"%s\" stretchy=\"false\">%s</mo>" cls s

(* Constructs *)

let converts name rows =
  cases name ~id:fst rows (fun (tex, mathml) ->
      equal string (math mathml) (convert ~display:false tex))

let characters =
  converts "converts characters and symbols"
    [
      ("x", mi "x");
      ("x y", mi "x" ^ mi "y");
      ("3.14", mn "3.14");
      ("2x", mn "2" ^ mi "x");
      ("3.", mn "3" ^ mi ".");
      ("a-b", mi "a" ^ infix "−" ^ cut ^ mi "b");
      ("a*b", mi "a" ^ infix "∗" ^ cut ^ mi "b");
      ("a=b", mi "a" ^ infix "=" ^ cut ^ mi "b");
      ("a<b", mi "a" ^ infix "&lt;" ^ cut ^ mi "b");
      ("a, b", mi "a" ^ mo "," ^ mi "b");
      ("(x]", bare "(" ^ mi "x" ^ bare "]");
      ("|x|", bar "|" ^ mi "x" ^ bar "|");
      ("n!", mi "n" ^ bare "!");
      ("\\alpha\\Gamma", mi "α" ^ upright "Γ");
      ("α≤β", mi "α" ^ infix "≤" ^ cut ^ mi "β");
      ("\\varepsilon\\phi\\varphi", mi "ε" ^ mi "ϕ" ^ mi "φ");
      ("\\infty\\partial", mi "∞" ^ mi "∂");
      ("\\imath\\jmath\\ell", mi "ı" ^ mi "ȷ" ^ mi "ℓ");
      ("x\\in A", mi "x" ^ infix "∈" ^ cut ^ mi "A");
      ("a\\times b", mi "a" ^ infix "×" ^ cut ^ mi "b");
      ("f\\to g", mi "f" ^ infix "→" ^ cut ^ mi "g");
      ("\\cdots", mo "⋯");
      ("\\{x\\}", bare "{" ^ mi "x" ^ bare "}");
      ("\\langle x\\rangle", bare "⟨" ^ mi "x" ^ bare "⟩");
      ("\\|x\\|", bar "‖" ^ mi "x" ^ bar "‖");
      ("\\#\\%\\&\\$\\_", mi "#" ^ mi "%" ^ mi "&amp;" ^ mi "$" ^ mi "_");
      ("a\\,b", mi "a" ^ thin ^ mi "b");
      ("a\\;b", mi "a" ^ space "0.2778" ^ mi "b");
      ("a\\quad b", mi "a" ^ space "1" ^ mi "b");
      ("a\\qquad b", mi "a" ^ space "2" ^ mi "b");
      ("a\\!b", mi "a" ^ "<mrow class=\"back\"></mrow>" ^ mi "b");
      ("a~b", mi "a" ^ mtext nbsp ^ mi "b");
      ("a\\ b", mi "a" ^ mtext nbsp ^ mi "b");
      ("", "");
    ]

let scripts =
  converts "converts scripts and primes"
    [
      ("x_i", tag "msub" (mi "x") (mi "i"));
      ("x^2", tag "msup" (mi "x") (mn "2"));
      ("x_i^2", tag "msubsup" (mi "x") (mi "i" ^ mn "2"));
      ("x^2_i", tag "msubsup" (mi "x") (mi "i" ^ mn "2"));
      ("x^{10}", tag "msup" (mi "x") (mn "10"));
      ("x^10", tag "msup" (mi "x") (mn "1") ^ mn "0");
      ("x^{a+b}", tag "msup" (mi "x") (mrow (mi "a" ^ tight "+" ^ mi "b")));
      ("{x^a}^b", tag "msup" (tag "msup" (mi "x") (mi "a")) (mi "b"));
      ("^2", tag "msup" (mrow "") (mn "2"));
      ("f'", tag "msup" (mi "f") (prime "′"));
      ("f'''", tag "msup" (mi "f") (prime "‴"));
      ("f''^2", tag "msup" (mi "f") (mrow (prime "″" ^ mn "2")));
      ("f_1'", tag "msubsup" (mi "f") (mn "1" ^ prime "′"));
    ]

let structures =
  converts "converts fractions, radicals, delimiters and text"
    [
      ("\\frac{a}{b}", tag "mfrac" (mi "a") (mi "b"));
      ("\\frac12", tag "mfrac" (mn "1") (mn "2"));
      ( "\\frac{a+b}{2}",
        tag "mfrac" (mrow (mi "a" ^ tight "+" ^ mi "b")) (mn "2") );
      ("\\sqrt{x}", sqrt ~surd:0 (mi "x"));
      ("\\sqrt[3]{x}", radical ~surd:0 "mroot" (mi "x") (mn "3"));
      ( "\\sqrt[{n+1}]x",
        radical ~surd:0 "mroot" (mi "x") (mrow (mi "n" ^ tight "+" ^ mn "1")) );
      ( "\\left(\\frac{a}{b}\\right)",
        fenced "(" (tag "mfrac" (mi "a") (mi "b")) ")" );
      ("\\left. x \\right|", mrow (mi "x" ^ fence "postfix" "|"));
      ("\\left\\langle x\\right\\rangle", fenced "⟨" (mi "x") "⟩");
      ("\\left[x\\right\\}", fenced "[" (mi "x") "}");
      ("\\text{if  x}", mtext ("if" ^ nbsp ^ "x"));
      ("\\text{ a\\$b }", mtext (nbsp ^ "a$b" ^ nbsp));
      ("\\text{für {x}}", mtext ("für" ^ nbsp ^ "x"));
      ("\\text{a<b}", mtext "a&lt;b");
    ]

let names =
  converts "converts big operators and function names"
    [
      ( "\\sum_{i=1}^n",
        tag "msubsup" (mo "∑") (mrow (mi "i" ^ tight "=" ^ mn "1") ^ mi "n") );
      ("\\int_0^1", tag "msubsup" (mo "∫") (mn "0" ^ mn "1"));
      ("\\sin x", mi "sin" ^ apply ^ thin ^ mi "x");
      ("\\sin(x)", mi "sin" ^ apply ^ bare "(" ^ mi "x" ^ bare ")");
      ("2\\log n", mn "2" ^ thin ^ mi "log" ^ apply ^ thin ^ mi "n");
      ("\\exp", mi "exp" ^ apply);
      ("\\lim_{n} a", tag "msub" (mi "lim") (mi "n") ^ apply ^ thin ^ mi "a");
      ("\\liminf", mi "lim inf" ^ apply);
    ]

let alphabets =
  converts "converts alphabets"
    [
      ("\\mathbf{x}", mi "𝐱");
      ("\\mathbf{v1}", mrow (mi "𝐯" ^ mn "𝟏"));
      ("\\mathbf{AB}", mi "𝐀𝐁");
      ("\\mathbf{\\alpha\\Gamma}", mrow (mi "𝛂" ^ mi "𝚪"));
      ("\\mathbb{R}", mi "ℝ");
      ("\\mathbb{E}", mi "𝔼");
      ("\\mathbb{1}", mn "𝟙");
      ("\\mathcal{L}", mi "ℒ");
      ("\\mathcal{A}", mi "𝒜");
      ("\\mathcal{a}", mi "a");
      ("\\mathrm{d}x", upright "d" ^ mi "x");
      ("\\mathrm{soft max}", mi "softmax");
      ("\\mathrm{x_1}", tag "msub" (upright "x") (mn "1"));
      ("\\mathbf x", mi "𝐱");
    ]

let accents =
  converts "converts accents"
    [
      ("\\hat{x}", tag "mover" (mi "x") (accent "accent n1 low" "ˆ"));
      ("\\hat x", tag "mover" (mi "x") (accent "accent n1 low" "ˆ"));
      ("\\tilde{A}", tag "mover" (mi "A") (accent "accent n3" "~"));
      ( "\\bar{xy}",
        tag "mover" (mrow (mi "x" ^ mi "y")) (accent "accent low" "‾") );
      ("\\vec{v}", tag "mover" (mi "v") (accent "vec n1" "→"));
      ("\\dot{\\theta}", tag "mover" (mi "θ") (accent "accent n2 low" "˙"));
      ( "\\widehat{x}",
        tag "mover" (mi "x") "<mo class=\"hat-1\" stretchy=\"true\">ˆ</mo>" );
      ( "\\widehat{xyz}",
        tag "mover"
          (mrow (mi "x" ^ mi "y" ^ mi "z"))
          "<mo class=\"hat-3\" stretchy=\"true\">ˆ</mo>" );
      ("\\widetilde{x}", tag "mover" (mi "x") "<mo stretchy=\"true\">~</mo>");
      ( "\\widetilde{xy}",
        tag "mover"
          (mrow (mi "x" ^ mi "y"))
          "<mo class=\"tilde-2\" stretchy=\"true\">~</mo>" );
      ( "\\overline{x}",
        "<menclose notation=\"top\" class=\"over\">" ^ mi "x" ^ "</menclose>" );
      ( "\\underline{x}",
        "<menclose notation=\"bottom\" class=\"under\">" ^ mi "x"
        ^ "</menclose>" );
    ]

let environments =
  converts "converts matrices, cases and aligned"
    [
      ("\\begin{matrix}a&b\\\\c&d\\end{matrix}", mrow ab_cd);
      ("\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}", fenced "(" ab_cd ")");
      ("\\begin{bmatrix}a&b\\\\c&d\\end{bmatrix}", fenced "[" ab_cd "]");
      ("\\begin{Bmatrix}a&b\\\\c&d\\end{Bmatrix}", fenced "{" ab_cd "}");
      ("\\begin{vmatrix}a&b\\\\c&d\\end{vmatrix}", fenced "|" ab_cd "|");
      ("\\begin{Vmatrix}a&b\\\\c&d\\end{Vmatrix}", fenced "‖" ab_cd "‖");
      ( "\\begin{matrix} a \\\\ \\end{matrix}",
        mrow (table "matrix" [ [ mi "a" ] ]) );
      ( "\\begin{matrix} a & \\\\ & d \\end{matrix}",
        mrow (table "matrix" [ [ mi "a"; "" ]; [ ""; mi "d" ] ]) );
      ( "\\begin{cases} 1 & x > 0 \\\\ 0 & \\text{else} \\end{cases}",
        mrow
          (fence "prefix" "{"
          ^ table "cases"
              [
                [ mn "1"; mi "x" ^ mo "&gt;" ^ mn "0" ];
                [ mn "0"; mtext "else" ];
              ]) );
      ( "\\begin{aligned} a &= b + c \\\\ &= d \\end{aligned}",
        mrow
          (table ~display:true "aligned"
             [
               [ mi "a"; "<mi></mi>" ^ mo "=" ^ mi "b" ^ mo "+" ^ mi "c" ];
               [ ""; "<mi></mi>" ^ mo "=" ^ mi "d" ];
             ]) );
    ]

let displayed =
  cases
    "places limits in displayed math, outside fractions, scripts and matrices"
    ~id:fst
    [
      ( "\\sum_{i=1}^n i",
        tag "munderover" "<mo movablelimits=\"false\">∑</mo>"
          (mrow (mi "i" ^ tight "=" ^ mn "1") ^ mi "n")
        ^ mi "i" );
      ("\\prod_i", tag "munder" "<mo movablelimits=\"false\">∏</mo>" (mi "i"));
      ("\\int_0^1", tag "msubsup" (mo "∫") (mn "0" ^ mn "1"));
      ( "\\lim_{x\\to 0} f",
        tag "munder" (mi "lim") (mrow (mi "x" ^ tight "→" ^ mn "0"))
        ^ apply ^ thin ^ mi "f" );
      ("\\max^a", tag "mover" (mi "max") (mi "a") ^ apply);
      ( "\\frac{\\sum_i x}{n}",
        tag "mfrac" (mrow (tag "msub" (mo "∑") (mi "i") ^ mi "x")) (mi "n") );
      ( "e^{\\sum_i x}",
        tag "msup" (mi "e") (mrow (tag "msub" (mo "∑") (mi "i") ^ mi "x")) );
      ( "\\begin{pmatrix}\\sum_i\\end{pmatrix}",
        fenced "(" (table "matrix" [ [ tag "msub" (mo "∑") (mi "i") ] ]) ")" );
      ( "\\begin{aligned}&\\sum_i\\end{aligned}",
        mrow
          (table ~display:true "aligned"
             [
               [
                 "";
                 "<mi></mi>"
                 ^ tag "munder" "<mo movablelimits=\"false\">∑</mo>" (mi "i");
               ];
             ]) );
      ( "\\sqrt{\\sum_i}",
        tag "msqrt"
          (tag "munder" "<mo movablelimits=\"false\">∑</mo>" (mi "i"))
          "" );
    ]
    (fun (tex, mathml) ->
      equal string (block mathml) (convert ~display:true tex))

let nesting =
  test "nests constructs in one another" (fun () ->
      let tex = "\\frac{\\sqrt{x^2+1}}{\\left(\\sum_{i} a_i\\right)^2}" in
      let num =
        sqrt ~surd:0 (tag "msup" (mi "x") (mn "2") ^ tight "+" ^ mn "1")
      in
      let den =
        tag "msup"
          (fenced "("
             (tag "msub" (mo "∑") (mi "i") ^ tag "msub" (mi "a") (mi "i"))
             ")")
          (mn "2")
      in
      equal string (math (tag "mfrac" num den)) (convert ~display:false tex))

(* Spacing and breaks *)

let breaks =
  converts "cuts inline math after its top-level relations and operators"
    [
      ("a=b+c", mi "a" ^ infix "=" ^ cut ^ mi "b" ^ infix "+" ^ cut ^ mi "c");
      ("a = -b", mi "a" ^ infix "=" ^ cut ^ infix "−" ^ mi "b");
      ("-x", mo "−" ^ mi "x");
      ("a=", mi "a" ^ mo "=");
      ("=a", mo "=" ^ mi "a");
      ("a, b", mi "a" ^ mo "," ^ mi "b");
      ("{a+b}", mrow (mi "a" ^ mo "+" ^ mi "b"));
      ( "\\left(a+b\\right)=c",
        fenced "(" (mi "a" ^ mo "+" ^ mi "b") ")" ^ infix "=" ^ cut ^ mi "c" );
      ("\\sin x=0", mi "sin" ^ apply ^ thin ^ mi "x" ^ infix "=" ^ cut ^ mn "0");
    ]

let unbroken =
  test "never cuts displayed math" (fun () ->
      equal string
        (block (mi "a" ^ mo "=" ^ mi "b" ^ mo "+" ^ mi "c"))
        (convert ~display:true "a=b+c"))

let script_spacing =
  cases "spaces no operator in a script, as TeX"
    ~id:(fun (d, t, _) -> strf "%s%s" (if d then "displayed " else "") t)
    [
      ( false,
        "x_{i=1}",
        math (tag "msub" (mi "x") (mrow (mi "i" ^ tight "=" ^ mn "1"))) );
      ( false,
        "x^{a,b}",
        math (tag "msup" (mi "x") (mrow (mi "a" ^ tight "," ^ mi "b"))) );
      ( false,
        "\\frac{a+b}{c}",
        math (tag "mfrac" (mrow (mi "a" ^ tight "+" ^ mi "b")) (mi "c")) );
      ( true,
        "\\frac{a+b}{c}",
        block (tag "mfrac" (mrow (mi "a" ^ mo "+" ^ mi "b")) (mi "c")) );
      ( true,
        "\\frac{\\frac{a+b}{c}}{d}",
        block
          (tag "mfrac"
             (tag "mfrac" (mrow (mi "a" ^ tight "+" ^ mi "b")) (mi "c"))
             (mi "d")) );
      (false, "\\sqrt{a+b}", math (sqrt ~surd:0 (mi "a" ^ mo "+" ^ mi "b")));
      ( true,
        "\\begin{pmatrix}\\frac{a+b}{2}\\end{pmatrix}",
        block
          (fenced "("
             (table "matrix"
                [
                  [ tag "mfrac" (mrow (mi "a" ^ tight "+" ^ mi "b")) (mn "2") ];
                ])
             ")") );
      ( true,
        "\\begin{pmatrix}a+b\\end{pmatrix}",
        block (fenced "(" (table "matrix" [ [ mi "a" ^ mo "+" ^ mi "b" ] ]) ")")
      );
    ]
    (fun (display, tex, expected) ->
      equal string expected (convert ~display tex))

let inner_spacing =
  converts "puts a thin space between two groups that grow"
    [
      ( "\\left(a\\right)\\left[b\\right]",
        fenced "(" (mi "a") ")" ^ thin ^ fenced "[" (mi "b") "]" );
      ( "\\begin{pmatrix}a\\end{pmatrix}\\begin{bmatrix}b\\end{bmatrix}",
        fenced "(" (table "matrix" [ [ mi "a" ] ]) ")"
        ^ thin
        ^ fenced "[" (table "matrix" [ [ mi "b" ] ]) "]" );
      ("\\left(a\\right)b", fenced "(" (mi "a") ")" ^ mi "b");
      ( "x^{\\left(a\\right)\\left(b\\right)}",
        tag "msup" (mi "x")
          (mrow (fenced "(" (mi "a") ")" ^ fenced "(" (mi "b") ")")) );
    ]

(* Which form of the surd a browser draws, measured in Chromium with quill's
   math font. *)
let surds =
  cases "names the surd a radicand needs"
    ~id:(fun (d, t, _) -> strf "%s%s" (if d then "displayed " else "") t)
    [
      (false, "\\sqrt{b^2-4ac}", Some 0);
      (false, "\\sqrt{f_c}", Some 0);
      (false, "\\sqrt{\\left(x\\right)}", Some 0);
      (false, "\\sqrt{\\hat x}", Some 0);
      (false, "\\sqrt{\\int}", Some 0);
      (false, "\\sqrt{\\frac12}", Some 1);
      (false, "\\sqrt{\\sum_i x}", Some 1);
      (false, "\\sqrt{x_i^2}", Some 1);
      (false, "\\sqrt{\\sqrt x}", Some 1);
      (true, "\\sqrt{x^2}", Some 0);
      (true, "\\sqrt{\\sqrt x}", Some 1);
      (true, "\\sqrt{\\frac12}", None);
      (true, "\\sqrt{\\int}", None);
      (true, "\\sqrt[3]{\\frac12}", None);
      (false, "\\sqrt[3]{\\frac12}", Some 1);
    ]
    (fun (display, tex, surd) ->
      let mathml = convert ~display tex in
      let cls n = strf " class=\"surd-%d\"" n in
      let tag =
        if String.length tex > 5 && tex.[5] = '[' then "<mroot" else "<msqrt"
      in
      match surd with
      | Some n -> contains ~sub:(tag ^ cls n ^ ">") mathml
      | None -> contains ~sub:(tag ^ ">") mathml)

let tucks =
  converts "tucks a subscript under the foot of ℓ"
    [
      ("\\ell_i", tag "msub" "<mi class=\"tuck\">ℓ</mi>" (mi "i"));
      ("\\ell_i^2", tag "msubsup" "<mi class=\"tuck\">ℓ</mi>" (mi "i" ^ mn "2"));
      ("\\ell^2", tag "msup" (mi "ℓ") (mn "2"));
      ("x_i", tag "msub" (mi "x") (mi "i"));
    ]

let width_em tex = (converted ~display:true tex).width

let widths =
  group "widths"
    [
      cases "estimates a space at its width" ~id:fst
        [ ("\\quad", 1.); ("\\qquad", 2.); ("\\quad\\qquad", 3.) ]
        (fun (tex, w) -> equal (float 1e-9) w (width_em tex));
      prop "estimates a longer sum wider"
        Gen.(int_range 1 20)
        (fun n ->
          let sum k = String.concat "+" (List.init k (fun _ -> "x")) in
          less float_exact ~than:(width_em (sum (n + 1))) (width_em (sum n)));
    ]

(* Errors *)

let err_label =
  "quill's math has no \\label: label a displayed equation on its fence, \
   ```math {#eq-x}"

let error_t =
  Testable.make
    ~pp:(fun ppf (first, last, message) ->
      Format.fprintf ppf "%d-%d: %s" first last message)
    ~equal:( = )

let errors =
  cases "names each error and its bytes" ~id:fst
    [
      ("\\label{x}", (0, 6, err_label));
      ( "x\\operatorname{f}",
        ( 1,
          14,
          "quill's math has no \\operatorname: write an upright name as \
           \\mathrm{name}" ) );
      ( "\\begin{cases}\\left( a & b \\right)\\end{cases}",
        (13, 18, "this \\left is never closed by \\right") );
      ( "\\left( a \\\\ b \\right)",
        (0, 5, "this \\left is never closed by \\right") );
      ("{\\left( a } \\right)", (1, 6, "this \\left is never closed by \\right"));
      ("\\displaystyle x", (0, 13, "quill's math has no \\displaystyle"));
      ("{x", (0, 1, "this { is never closed"));
      ("x}", (1, 2, "this } closes no {"));
      ("x^", (1, 2, "^ needs an argument after it"));
      ("x_}", (1, 2, "_ needs an argument after it"));
      ("x^a^b", (3, 4, "a second superscript: brace the first, {x^a}^b"));
      ("x_a_b", (3, 4, "a second subscript: brace the first, {x_a}_b"));
      ("x^a'", (3, 4, "a second superscript: brace the first, {x^a}^b"));
      ("f'^a^b", (4, 5, "a second superscript: brace the first, {x^a}^b"));
      ("f'''''", (1, 6, "a script holds at most four primes"));
      ("\\frac{a}", (0, 5, "\\frac needs an argument after it"));
      ("\\sqrt", (0, 5, "\\sqrt needs an argument after it"));
      ("\\sqrt[3{x}", (5, 6, "this [ of \\sqrt is never closed by ]"));
      ("a&b", (1, 2, "& stands only in a matrix, cases or aligned"));
      ("a\\\\b", (1, 3, "\\\\ stands only in a matrix, cases or aligned"));
      ("\\left(x", (0, 5, "this \\left is never closed by \\right"));
      ("x\\right)", (1, 7, "this \\right closes no \\left"));
      ( "\\left\\alpha x\\right)",
        ( 0,
          5,
          "\\left takes a delimiter after it, such as ( or \\langle, or . for \
           none" ) );
      ("\\begin{foo}x\\end{foo}", (7, 10, "quill's math has no environment foo"));
      ( "\\begin x",
        (0, 6, "\\begin takes an environment's name in braces, \\begin{pmatrix}")
      );
      ( "\\begin{matrix}a",
        (0, 14, "\\begin{matrix} is never ended by \\end{matrix}") );
      ( "\\begin{matrix}a\\end{pmatrix}",
        (20, 27, "\\end{pmatrix} closes \\begin{matrix}") );
      ( "\\begin{cases}a&b&c\\end{cases}",
        (0, 13, "cases has two columns, a value and its condition") );
      ( "\\begin{matrix}a\\\\[2pt]b\\end{matrix}",
        (15, 17, "quill's math has no row spacing: \\\\ takes no [ ]") );
      ("\\begin{matrix}a&b}\\end{matrix}", (17, 18, "this } closes no {"));
      ("\\end{matrix}", (0, 4, "this \\end closes no \\begin"));
      ("x$", (1, 2, "$ ends math in TeX: write \\$ for a dollar sign"));
      ("#", (0, 1, "# is TeX's parameter: write \\# for the sign"));
      ("50%", (2, 3, "% starts a TeX comment: write \\% for a percent sign"));
      ("\\text{\\alpha}", (6, 12, "quill's \\text has no \\alpha"));
      ("\\text{a$b}", (7, 8, "write \\$ for $ in \\text"));
      ("\\text{a^b}", (7, 8, "quill's \\text holds no ^"));
      ("\\text{ab", (5, 6, "this { is never closed"));
      ("\\text x", (0, 5, "\\text takes its text in braces, \\text{…}"));
      ("x‽", (1, 4, "quill's math has no character ‽ (U+203D)"));
      ("x\\", (1, 2, "this \\ names no command"));
      ("\xff", (0, 1, "this byte is not UTF-8"));
      ("\\frac{a}{\\label{b}}", (9, 15, err_label));
    ]
    (fun (tex, expected) ->
      match Quill_math.to_mathml ~display:false tex with
      | Ok f -> failf "%S converts to %s" tex f.mathml
      | Error e -> equal error_t expected (e.first, e.last, e.message))

(* Depth *)

let err_depth = "this formula nests deeper than 256 levels"

(* [nested n ~open_ ~inner ~close] is [inner] inside [n - 1] pairs of [open_]
   and [close]: [n] levels deep, the outermost one level. *)
let nested n ~open_ ~inner ~close =
  String.concat "" (List.init (n - 1) (fun _ -> open_))
  ^ inner
  ^ String.concat "" (List.init (n - 1) (fun _ -> close))

let shapes =
  [
    ("braces", ("{", "}", 1));
    ("unbraced arguments", ("\\sqrt ", "", 6));
    ("superscripts", ("x^{", "}", 3));
    ("delimiters", ("\\left(", "\\right)", 6));
  ]

let depth =
  group "depth"
    [
      cases "converts a formula 256 levels deep" ~id:fst shapes
        (fun (_, (open_, close, _)) ->
          let tex = nested 256 ~open_ ~inner:"x" ~close in
          match Quill_math.to_mathml ~display:true tex with
          | Ok _ -> ()
          | Error e -> failf "fails at %d-%d: %s" e.first e.last e.message);
      cases "rejects a formula 257 levels deep, at its deepest level" ~id:fst
        shapes (fun (_, (open_, close, width)) ->
          let tex = nested 257 ~open_ ~inner:"x" ~close in
          let at = 256 * width in
          match Quill_math.to_mathml ~display:true tex with
          | Ok _ -> fail "converts"
          | Error e ->
              equal error_t (at, at + 1, err_depth) (e.first, e.last, e.message));
      test "rejects a million opening braces" (fun () ->
          match
            Quill_math.to_mathml ~display:false (String.make 1_000_000 '{')
          with
          | Ok _ -> fail "converts"
          | Error e ->
              equal error_t (256, 257, err_depth) (e.first, e.last, e.message));
    ]

(* Laws *)

let ( let+ ) = Gen.( let+ )
let ( and+ ) = Gen.( and+ )

(* Formulas of the subset, built from smaller ones. *)
let rec formula depth =
  let atom =
    Gen.of_list
      [
        "x";
        "y";
        "2";
        "3.5";
        "\\alpha";
        "\\Gamma";
        "\\infty";
        "+";
        "-";
        "=";
        "\\le";
        "(";
        ")";
        "\\to";
        "\\cdots";
        "\\,";
        "\\sin";
        "\\lim";
        "\\sum";
        "\\int";
        "\\text{if x}";
        "\\mathbb{R}";
        "\\mathbf{v}";
        "\\mathcal{L}";
        "\\mathrm{d}";
        "f'";
        "α";
        "≤";
        "\\{";
        "\\|";
        "\\!";
      ]
  in
  if depth = 0 then atom
  else
    let sub = formula (depth - 1) in
    let two shape =
      let+ a = sub and+ b = sub in
      shape a b
    in
    let one shape = Gen.map shape sub in
    Gen.one_of
      [
        atom;
        two (strf "%s %s");
        two (strf "\\frac{%s}{%s}");
        one (strf "\\sqrt{%s}");
        two (strf "\\sqrt[{%s}]{%s}");
        two (strf "{%s}^{%s}");
        two (strf "{%s}_{%s}");
        one (strf "\\left( %s \\right)");
        one (strf "\\left. %s \\right|");
        one (strf "\\hat{%s}");
        one (strf "\\widehat{%s}");
        one (strf "\\overline{%s}");
        one (strf "\\mathbf{%s}");
        two (strf "\\begin{pmatrix} %s & %s \\\\ 1 & 0 \\end{pmatrix}");
        two (strf "\\begin{cases} %s & %s \\end{cases}");
        two (strf "\\begin{aligned} %s &= %s \\\\ &= 0 \\end{aligned}");
      ]

(* [tags_balance s] is [true] when each tag of the markup [s] closes the last
   one open. *)
let tags_balance s =
  let n = String.length s in
  let rec go stack i =
    match String.index_from_opt s i '<' with
    | None -> stack = []
    | Some i ->
        let j = String.index_from s i '>' in
        let inside = String.sub s (i + 1) (j - i - 1) in
        let name = List.hd (String.split_on_char ' ' inside) in
        if name.[0] = '/' then
          match stack with
          | top :: stack when "/" ^ top = name -> go stack (j + 1)
          | _ -> false
        else if j + 1 <= n then go (name :: stack) (j + 1)
        else false
  in
  go [] 0

(* [shown s] is the characters of the markup [s] outside its text elements. *)
let shown s =
  let n = String.length s in
  let at i sub =
    i + String.length sub <= n && String.sub s i (String.length sub) = sub
  in
  let rec skip_text i = if at i "</mtext>" then i else skip_text (i + 1) in
  let rec go acc i =
    if i >= n then acc
    else if at i "<mtext>" then go acc (skip_text i)
    else
      let d = String.get_utf_8_uchar s i in
      go (Uchar.utf_decode_uchar d :: acc) (i + Uchar.utf_decode_length d)
  in
  go [] 0

let laws =
  group "laws"
    [
      prop "cuts inline math into pieces that make the whole formula"
        (formula 3) (fun tex ->
          match Quill_math.to_mathml ~display:false tex with
          | Error e ->
              failf "%S fails at %d-%d: %s" tex e.first e.last e.message
          | Ok { pieces = []; mathml; _ } ->
              cover "whole" true;
              equal int 1 (occurrences ~sub:"<math>" mathml)
          | Ok { pieces; mathml; width } ->
              cover "cut" true;
              let joined =
                String.concat ""
                  (List.map (fun (p : Quill_math.formula) -> p.mathml) pieces)
              in
              equal string mathml (without ~sub:"</math><math>" joined);
              List.iter
                (fun (p : Quill_math.formula) ->
                  equal int 0 (List.length p.pieces);
                  at_most (float 1e-9) ~than:width p.width)
                pieces);
      prop "converts every formula of the subset to balanced MathML" (formula 3)
        (fun tex ->
          match Quill_math.to_mathml ~display:true tex with
          | Error e ->
              failf "%S fails at %d-%d: %s" tex e.first e.last e.message
          | Ok { mathml; _ } ->
              equal ~msg:mathml bool true (tags_balance mathml));
      prop "shows only characters of chars, besides text" (formula 3)
        (fun tex ->
          let s = convert ~display:false tex in
          List.iter
            (fun u ->
              if not (List.mem u Quill_math.chars) then
                failf "%S shows U+%04X" tex (Uchar.to_int u))
            (shown s));
      prop "fails on any text within its bytes"
        Gen.(
          map (String.concat "")
            (list
               (of_list
                  [
                    "x";
                    "2";
                    "^";
                    "_";
                    "{";
                    "}";
                    "[";
                    "]";
                    "&";
                    "\\\\";
                    "'";
                    " ";
                    "\\frac";
                    "\\sqrt";
                    "\\left(";
                    "\\right)";
                    "\\left";
                    "\\right";
                    "\\begin{pmatrix}";
                    "\\end{pmatrix}";
                    "\\begin{cases}";
                    "\\end{aligned}";
                    "\\text{";
                    "\\hat";
                    "\\mathbf";
                    "\\sin";
                    "$";
                    "\\foo";
                    "é";
                    "\xff";
                    "\\";
                    ".";
                  ])))
        (fun tex ->
          match Quill_math.to_mathml ~display:false tex with
          | Ok { mathml; _ } ->
              cover "converts" true;
              equal ~msg:mathml bool true (tags_balance mathml)
          | Error e ->
              cover "fails" true;
              at_least int ~than:0 e.first;
              at_most int ~than:e.last e.first;
              at_most int ~than:(String.length tex) e.last);
      cases "holds the italic form a browser draws for each letter"
        ~id:(fun (c, _) -> c)
        [
          ("x", 0x1D465);
          ("h", 0x210E);
          ("A", 0x1D434);
          ("α", 0x1D6FC);
          ("ω", 0x1D714);
          ("∂", 0x1D715);
          ("ϕ", 0x1D719);
          ("ı", 0x1D6A4);
        ]
        (fun (_, u) -> mem uchar (Uchar.of_int u) Quill_math.chars);
      test "holds the surd a browser draws for a radical" (fun () ->
          mem uchar (Uchar.of_int 0x221A) Quill_math.chars);
      test "lists chars in increasing order, once each" (fun () ->
          equal (list uchar)
            (List.sort_uniq Uchar.compare Quill_math.chars)
            Quill_math.chars);
    ]

let () =
  exit
    (run "quill_math"
       [
         characters;
         scripts;
         structures;
         names;
         alphabets;
         accents;
         environments;
         displayed;
         nesting;
         breaks;
         unbroken;
         script_spacing;
         inner_spacing;
         surds;
         tucks;
         widths;
         errors;
         depth;
         laws;
       ])
