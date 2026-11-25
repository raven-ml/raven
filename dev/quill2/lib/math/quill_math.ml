(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A formula is read into a closed tree by a recursive descent over its bytes,
   then printed as MathML. Reading fails at the first error, raised as [Failed]
   and caught by [to_mathml]. *)

let strf = Printf.sprintf

type error = { first : int; last : int; message : string }

exception Failed of error

let fail first last message = raise (Failed { first; last; message })
let failf first last fmt = Printf.ksprintf (fail first last) fmt

(* Formulas *)

(* How an operator spaces and whether it grows: delimiters written bare keep
   their size. *)
type op = Bin | Rel | Punct | Inner | Open | Close | Delim
type font = Bold | Roman | Blackboard | Calligraphic

(* An accent: its character, whether WebKit draws it a line high, and whether it
   is the arrow of [\vec]. *)
type mark = { char : string; low : bool; vec : bool }
type wide = Hat | Tilde
type line = Over | Under
type table = Matrix of (string * string) option | Cases | Aligned

type node =
  | Ident of string  (** [<mi>]: italic when one letter, upright otherwise. *)
  | Upright of string  (** One upright letter. *)
  | Number of string
  | Op of op * string
  | Large of { op : string; limits : bool }
  | Fn of { name : string; limits : bool }
  | Primes of string
  | Text of string
  | Space of float  (** In em; negative for [\!]. *)
  | Row of node list
  | Frac of node * node
  | Sqrt of node
  | Root of { radicand : node; index : node }
  | Scripts of node * scripts
  | Fenced of { left : string; right : string; body : node list }
  | Accent of mark * node
  | Wide of wide * node
  | Line of line * node
  | Table of table * node list list

and scripts = Sub of node | Sup of node | Both of node * node

(* Symbols: what a command or a character stands for. *)

type symbol =
  | Letter of string  (** Italic when alone, as lowercase Greek. *)
  | Capital of string  (** Upright, as uppercase Greek. *)
  | Ord of string
  | Mo of op * string
  | Big of string * bool  (** A big operator, and whether it takes limits. *)
  | Name of string * bool  (** A function name, likewise. *)

let greek =
  [
    ("alpha", Letter "α"); ("beta", Letter "β"); ("gamma", Letter "γ");
    ("delta", Letter "δ"); ("epsilon", Letter "ϵ"); ("varepsilon", Letter "ε");
    ("zeta", Letter "ζ"); ("eta", Letter "η"); ("theta", Letter "θ");
    ("vartheta", Letter "ϑ"); ("iota", Letter "ι"); ("kappa", Letter "κ");
    ("varkappa", Letter "ϰ"); ("lambda", Letter "λ"); ("mu", Letter "μ");
    ("nu", Letter "ν"); ("xi", Letter "ξ"); ("pi", Letter "π");
    ("varpi", Letter "ϖ"); ("rho", Letter "ρ"); ("varrho", Letter "ϱ");
    ("sigma", Letter "σ"); ("varsigma", Letter "ς"); ("tau", Letter "τ");
    ("upsilon", Letter "υ"); ("phi", Letter "ϕ"); ("varphi", Letter "φ");
    ("chi", Letter "χ"); ("psi", Letter "ψ"); ("omega", Letter "ω");
    ("Gamma", Capital "Γ"); ("Delta", Capital "Δ"); ("Theta", Capital "Θ");
    ("Lambda", Capital "Λ"); ("Xi", Capital "Ξ"); ("Pi", Capital "Π");
    ("Sigma", Capital "Σ"); ("Upsilon", Capital "Υ"); ("Phi", Capital "Φ");
    ("Psi", Capital "Ψ"); ("Omega", Capital "Ω");
  ]
[@@ocamlformat "disable"]

let ordinary =
  [
    ("infty", "∞"); ("partial", "∂"); ("nabla", "∇"); ("forall", "∀");
    ("exists", "∃"); ("nexists", "∄"); ("emptyset", "∅"); ("varnothing", "∅");
    ("imath", "ı"); ("jmath", "ȷ"); ("ell", "ℓ"); ("hbar", "ℏ"); ("Re", "ℜ");
    ("Im", "ℑ"); ("aleph", "ℵ"); ("beth", "ℶ"); ("wp", "℘"); ("angle", "∠");
    ("top", "⊤"); ("bot", "⊥"); ("neg", "¬"); ("lnot", "¬"); ("triangle", "△");
    ("Box", "□"); ("square", "□"); ("blacksquare", "■"); ("checkmark", "✓");
    ("dagger", "†"); ("ddagger", "‡"); ("flat", "♭"); ("natural", "♮");
    ("sharp", "♯"); ("clubsuit", "♣"); ("diamondsuit", "♢");
    ("heartsuit", "♡"); ("spadesuit", "♠"); ("complement", "∁");
    ("prime", "′"); ("#", "#"); ("%", "%"); ("&", "&"); ("$", "$"); ("_", "_");
  ]
[@@ocamlformat "disable"]

let binary =
  [
    ("pm", "±"); ("mp", "∓"); ("times", "×"); ("div", "÷"); ("cdot", "⋅");
    ("ast", "∗"); ("star", "⋆"); ("circ", "∘"); ("bullet", "∙"); ("cap", "∩");
    ("cup", "∪"); ("uplus", "⊎"); ("sqcap", "⊓"); ("sqcup", "⊔"); ("vee", "∨");
    ("lor", "∨"); ("wedge", "∧"); ("land", "∧"); ("setminus", "∖");
    ("wr", "≀"); ("diamond", "⋄"); ("bigtriangleup", "△");
    ("bigtriangledown", "▽"); ("triangleleft", "◁"); ("triangleright", "▷");
    ("lhd", "⊲"); ("rhd", "⊳"); ("unlhd", "⊴"); ("unrhd", "⊵");
    ("oplus", "⊕"); ("ominus", "⊖"); ("otimes", "⊗"); ("oslash", "⊘");
    ("odot", "⊙"); ("bigcirc", "◯"); ("amalg", "⨿");
  ]
[@@ocamlformat "disable"]

let relations =
  [
    ("le", "≤"); ("leq", "≤"); ("ge", "≥"); ("geq", "≥"); ("ne", "≠");
    ("neq", "≠"); ("equiv", "≡"); ("sim", "∼"); ("simeq", "≃");
    ("approx", "≈"); ("cong", "≅"); ("propto", "∝"); ("prec", "≺");
    ("succ", "≻"); ("preceq", "⪯"); ("succeq", "⪰"); ("ll", "≪"); ("gg", "≫");
    ("subset", "⊂"); ("supset", "⊃"); ("subseteq", "⊆"); ("supseteq", "⊇");
    ("subsetneq", "⊊"); ("supsetneq", "⊋"); ("sqsubset", "⊏");
    ("sqsupset", "⊐"); ("sqsubseteq", "⊑"); ("sqsupseteq", "⊒"); ("in", "∈");
    ("ni", "∋"); ("notin", "∉"); ("vdash", "⊢"); ("dashv", "⊣");
    ("models", "⊨"); ("mid", "∣"); ("nmid", "∤"); ("parallel", "∥");
    ("nparallel", "∦"); ("perp", "⊥"); ("asymp", "≍"); ("bowtie", "⋈");
    ("doteq", "≐"); ("smile", "⌣"); ("frown", "⌢"); ("coloneqq", "≔");
    ("triangleq", "≜"); ("lesssim", "≲"); ("gtrsim", "≳");
    ("leqslant", "⩽"); ("geqslant", "⩾"); ("nless", "≮"); ("ngtr", "≯");
    ("nleq", "≰"); ("ngeq", "≱"); ("nsim", "≁"); ("ncong", "≇");
    ("therefore", "∴"); ("because", "∵"); ("to", "→"); ("gets", "←");
    ("leftarrow", "←"); ("rightarrow", "→"); ("leftrightarrow", "↔");
    ("Leftarrow", "⇐"); ("Rightarrow", "⇒"); ("Leftrightarrow", "⇔");
    ("uparrow", "↑"); ("downarrow", "↓"); ("updownarrow", "↕");
    ("Uparrow", "⇑"); ("Downarrow", "⇓"); ("Updownarrow", "⇕");
    ("mapsto", "↦"); ("longleftarrow", "⟵"); ("longrightarrow", "⟶");
    ("longleftrightarrow", "⟷"); ("Longleftarrow", "⟸");
    ("Longrightarrow", "⟹"); ("Longleftrightarrow", "⟺");
    ("longmapsto", "⟼"); ("implies", "⟹"); ("impliedby", "⟸");
    ("iff", "⟺"); ("hookleftarrow", "↩"); ("hookrightarrow", "↪");
    ("nearrow", "↗"); ("searrow", "↘"); ("swarrow", "↙"); ("nwarrow", "↖");
    ("leftharpoonup", "↼"); ("leftharpoondown", "↽");
    ("rightharpoonup", "⇀"); ("rightharpoondown", "⇁");
    ("rightleftharpoons", "⇌"); ("leadsto", "⇝");
  ]
[@@ocamlformat "disable"]

let delimiters =
  [
    ("{", Mo (Open, "{")); ("}", Mo (Close, "}"));
    ("lbrace", Mo (Open, "{")); ("rbrace", Mo (Close, "}"));
    ("lbrack", Mo (Open, "[")); ("rbrack", Mo (Close, "]"));
    ("langle", Mo (Open, "⟨")); ("rangle", Mo (Close, "⟩"));
    ("lfloor", Mo (Open, "⌊")); ("rfloor", Mo (Close, "⌋"));
    ("lceil", Mo (Open, "⌈")); ("rceil", Mo (Close, "⌉"));
    ("lvert", Mo (Open, "|")); ("rvert", Mo (Close, "|"));
    ("lVert", Mo (Open, "‖")); ("rVert", Mo (Close, "‖"));
    ("vert", Mo (Delim, "|")); ("Vert", Mo (Delim, "‖")); ("|", Mo (Delim, "‖"));
    ("backslash", Mo (Delim, "\\"));
  ]
[@@ocamlformat "disable"]

let dots =
  [
    ("ldots", "…"); ("dots", "…"); ("cdots", "⋯"); ("vdots", "⋮"); ("ddots", "⋱");
  ]

let large =
  [
    ("sum", ("∑", true)); ("prod", ("∏", true)); ("coprod", ("∐", true));
    ("bigcup", ("⋃", true)); ("bigcap", ("⋂", true)); ("bigvee", ("⋁", true));
    ("bigwedge", ("⋀", true)); ("bigoplus", ("⨁", true));
    ("bigotimes", ("⨂", true)); ("bigodot", ("⨀", true));
    ("biguplus", ("⨄", true)); ("bigsqcup", ("⨆", true));
    ("int", ("∫", false)); ("iint", ("∬", false)); ("iiint", ("∭", false));
    ("oint", ("∮", false));
  ]
[@@ocamlformat "disable"]

let functions =
  List.map
    (fun n -> (n, (n, false)))
    [
      "arccos"; "arcsin"; "arctan"; "arg"; "cos"; "cosh"; "cot"; "coth"; "csc";
      "deg"; "dim"; "exp"; "hom"; "ker"; "lg"; "ln"; "log"; "sec"; "sin";
      "sinh"; "tan"; "tanh";
    ]
  @ List.map
      (fun n -> (n, (n, true)))
      [ "det"; "gcd"; "inf"; "lim"; "max"; "min"; "Pr"; "sup" ]
  @ [ ("liminf", ("lim inf", true)); ("limsup", ("lim sup", true)) ]
[@@ocamlformat "disable"]

let symbols =
  greek
  @ List.map (fun (n, s) -> (n, Ord s)) ordinary
  @ List.map (fun (n, s) -> (n, Mo (Bin, s))) binary
  @ List.map (fun (n, s) -> (n, Mo (Rel, s))) relations
  @ delimiters
  @ List.map (fun (n, s) -> (n, Mo (Inner, s))) dots
  @ List.map (fun (n, (s, limits)) -> (n, Big (s, limits))) large
  @ List.map (fun (n, (s, limits)) -> (n, Name (s, limits))) functions

let by_name = Hashtbl.of_seq (List.to_seq symbols)

let text_of = function
  | Letter s | Capital s | Ord s | Mo (_, s) | Big (s, _) | Name (s, _) -> s

(* A character beyond ASCII stands for the first command that writes it. *)
let by_char =
  let t = Hashtbl.create 256 in
  let add (_, sym) =
    let s = text_of sym in
    if String.length s > 1 && not (Hashtbl.mem t s) then Hashtbl.add t s sym
  in
  List.iter add symbols;
  Hashtbl.replace t "−" (Mo (Bin, "−"));
  t

(* ASCII characters other than letters, digits and TeX's markup. *)
let ascii_symbol = function
  | '+' -> Some (Mo (Bin, "+"))
  | '-' -> Some (Mo (Bin, "−"))
  | '*' -> Some (Mo (Bin, "∗"))
  | ('=' | '<' | '>' | ':') as c -> Some (Mo (Rel, String.make 1 c))
  | (',' | ';') as c -> Some (Mo (Punct, String.make 1 c))
  | ('(' | '[') as c -> Some (Mo (Open, String.make 1 c))
  | (')' | ']' | '!' | '?') as c -> Some (Mo (Close, String.make 1 c))
  | '|' -> Some (Mo (Delim, "|"))
  | ('/' | '.' | '@' | '"' | '`') as c -> Some (Ord (String.make 1 c))
  | _ -> None

let accents =
  [
    ("hat", { char = "ˆ"; low = true; vec = false });
    ("check", { char = "ˇ"; low = true; vec = false });
    ("tilde", { char = "~"; low = false; vec = false });
    ("acute", { char = "´"; low = true; vec = false });
    ("grave", { char = "`"; low = true; vec = false });
    ("dot", { char = "˙"; low = true; vec = false });
    ("ddot", { char = "¨"; low = true; vec = false });
    ("breve", { char = "˘"; low = true; vec = false });
    ("bar", { char = "‾"; low = true; vec = false });
    ("vec", { char = "→"; low = false; vec = true });
    ("mathring", { char = "˚"; low = true; vec = false });
  ]

let wide_char = function Hat -> "ˆ" | Tilde -> "~"

(* Spaces in em, as TeX's thin, medium and thick spaces and quads. *)
let spaces =
  [
    (",", 3. /. 18.); (":", 4. /. 18.); (">", 4. /. 18.); (";", 5. /. 18.);
    ("!", -3. /. 18.); ("quad", 1.); ("qquad", 2.);
  ]
[@@ocamlformat "disable"]

(* The delimiters [\left] and [\right] take, as they show. *)
let fences =
  [
    ("(", "("); (")", ")"); ("[", "["); ("]", "]"); ("|", "|"); ("/", "/");
    ("<", "⟨"); (">", "⟩"); ("\\{", "{"); ("\\}", "}"); ("\\lbrace", "{");
    ("\\rbrace", "}"); ("\\lbrack", "["); ("\\rbrack", "]");
    ("\\langle", "⟨"); ("\\rangle", "⟩"); ("\\lfloor", "⌊");
    ("\\rfloor", "⌋"); ("\\lceil", "⌈"); ("\\rceil", "⌉"); ("\\vert", "|");
    ("\\lvert", "|"); ("\\rvert", "|"); ("\\Vert", "‖"); ("\\lVert", "‖");
    ("\\rVert", "‖"); ("\\|", "‖"); ("\\backslash", "\\"); ("\\uparrow", "↑");
    ("\\downarrow", "↓"); ("\\updownarrow", "↕"); ("\\Uparrow", "⇑");
    ("\\Downarrow", "⇓"); ("\\Updownarrow", "⇕");
  ]
[@@ocamlformat "disable"]

let environments =
  [
    ("matrix", Matrix None);
    ("pmatrix", Matrix (Some ("(", ")")));
    ("bmatrix", Matrix (Some ("[", "]")));
    ("Bmatrix", Matrix (Some ("{", "}")));
    ("vmatrix", Matrix (Some ("|", "|")));
    ("Vmatrix", Matrix (Some ("‖", "‖")));
    ("cases", Cases);
    ("aligned", Aligned);
  ]

(* Alphabets *)

(* [fold_chars f acc s] folds [f] over the code points of the UTF-8 string
   [s]. *)
let fold_chars f acc s =
  let rec go acc i =
    if i >= String.length s then acc
    else
      let d = String.get_utf_8_uchar s i in
      go
        (f acc (Uchar.to_int (Uchar.utf_decode_uchar d)))
        (i + Uchar.utf_decode_length d)
  in
  go acc 0

let utf_8 u =
  let b = Buffer.create 4 in
  Buffer.add_utf_8_uchar b (Uchar.of_int u);
  Buffer.contents b

let is_upper_greek u = u >= 0x391 && u <= 0x3A9 && u <> 0x3A2
let is_lower_greek u = u >= 0x3B1 && u <= 0x3C9

(* The Greek variants that follow the small letters in every mathematical Greek
   alphabet: partial, then ϵ ϑ ϰ ϕ ϱ ϖ. *)
let greek_variants = [ 0x2202; 0x3F5; 0x3D1; 0x3F0; 0x3D5; 0x3F1; 0x3D6 ]

let rec index x i = function
  | [] -> None
  | y :: _ when y = x -> Some i
  | _ :: l -> index x (i + 1) l

(* [greek_offset u] is the place of [u] in the layout every mathematical Greek
   alphabet shares: 25 capitals, nabla, 25 small letters, then the variants. *)
let greek_offset u =
  if is_upper_greek u then Some (u - 0x391)
  else if u = 0x2207 then Some 25
  else if is_lower_greek u then Some (26 + u - 0x3B1)
  else Option.map (( + ) 51) (index u 0 greek_variants)

(* [in_alphabet ?upper ?lower ?digits ?greek u] is [u] in the mathematical
   alphabet whose capitals, small letters, digits and Greek start at the code
   points given, when it holds [u]. *)
let in_alphabet ?upper ?lower ?digits ?greek u =
  let at base offset = Option.map (fun b -> b + offset) base in
  if u >= 0x41 && u <= 0x5A then at upper (u - 0x41)
  else if u >= 0x61 && u <= 0x7A then at lower (u - 0x61)
  else if u >= 0x30 && u <= 0x39 then at digits (u - 0x30)
  else Option.bind greek (fun g -> Option.map (( + ) g) (greek_offset u))

(* Capitals that Unicode keeps in Letterlike Symbols, outside their alphabets'
   blocks. *)
let double_struck_holes =
  [ ('C', 0x2102); ('H', 0x210D); ('N', 0x2115); ('P', 0x2119); ('Q', 0x211A);
    ('R', 0x211D); ('Z', 0x2124) ]
[@@ocamlformat "disable"]

let script_holes =
  [ ('B', 0x212C); ('E', 0x2130); ('F', 0x2131); ('H', 0x210B); ('I', 0x2110);
    ('L', 0x2112); ('M', 0x2133); ('R', 0x211B) ]
[@@ocamlformat "disable"]

let hole holes u =
  if u >= 0x41 && u <= 0x5A then List.assoc_opt (Char.chr u) holes else None

(* [styled font u] is [u] in [font]'s alphabet, or [u] when the alphabet does
   not hold it: [\mathbb] and [\mathcal] hold no Greek, and [\mathcal] only
   capitals, as in TeX. *)
let styled font u =
  let mapped =
    match font with
    | Roman -> None
    | Bold ->
        in_alphabet ~upper:0x1D400 ~lower:0x1D41A ~digits:0x1D7CE ~greek:0x1D6A8
          u
    | Blackboard -> (
        match hole double_struck_holes u with
        | Some h -> Some h
        | None -> in_alphabet ~upper:0x1D538 ~lower:0x1D552 ~digits:0x1D7D8 u)
    | Calligraphic -> (
        match hole script_holes u with
        | Some h -> Some h
        | None -> in_alphabet ~upper:0x1D49C u)
  in
  Option.value ~default:u mapped

let styled_string font s =
  let b = Buffer.create (String.length s) in
  fold_chars (fun () u -> Buffer.add_string b (utf_8 (styled font u))) () s;
  Buffer.contents b

(* [italic u] is the character a browser draws for a one-letter [<mi>] [u], from
   Unicode's italic alphabet, whose h is Planck's constant. *)
let italic u =
  match u with
  | 0x68 -> Some 0x210E
  | 0x131 -> Some 0x1D6A4
  | 0x237 -> Some 0x1D6A5
  | _ -> in_alphabet ~upper:0x1D434 ~lower:0x1D44E ~greek:0x1D6E2 u

(* Reading *)

(* The formula, the next byte to read, the byte where reading stops (the end, or
   the [\]] of a radical's index while it is read), and the levels of rows and
   arguments open. *)
type reader = {
  s : string;
  mutable i : int;
  mutable limit : int;
  mutable depth : int;
}

(* What ends a row of atoms. *)
type stop = End | Brace | Amp | Newline | End_env | Right

let is_space c = c = ' ' || c = '\t' || c = '\n' || c = '\r'
let is_letter c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
let is_digit c = c >= '0' && c <= '9'
let at_end r = r.i >= r.limit
let next r = r.s.[r.i]

let skip_space r =
  while (not (at_end r)) && is_space (next r) do
    r.i <- r.i + 1
  done

(* [name_at r i] is the name of the command whose backslash is at [i], and the
   byte after it: letters, or else one character. *)
let name_at r i =
  if i + 1 >= r.limit then fail i (i + 1) "this \\ names no command"
  else if is_letter r.s.[i + 1] then begin
    let j = ref (i + 1) in
    while !j < r.limit && is_letter r.s.[!j] do
      incr j
    done;
    (String.sub r.s (i + 1) (!j - i - 1), !j)
  end
  else
    let n = Uchar.utf_decode_length (String.get_utf_8_uchar r.s (i + 1)) in
    (String.sub r.s (i + 1) n, i + 1 + n)

(* [command r] reads the command at [r.i]: its name, its first byte and the byte
   after it. Spaces after a name of letters are skipped, as in TeX. *)
let command r =
  let first = r.i in
  let name, last = name_at r first in
  r.i <- last;
  if is_letter r.s.[first + 1] then skip_space r;
  (name, first, last)

let peek_command r = fst (name_at r r.i)

(* Each row and unbraced argument is a level, read by a recursive call: the
   bound keeps a formula's stack and tree small, and is far past what a formula
   nests. *)
let max_depth = 256

let err_depth =
  Printf.sprintf "this formula nests deeper than %d levels" max_depth

(* [deeper r read] is [read ()], one level deeper. *)
let deeper r read =
  if r.depth = max_depth then
    fail r.i (min (r.i + 1) (String.length r.s)) err_depth;
  r.depth <- r.depth + 1;
  let v = read () in
  r.depth <- r.depth - 1;
  v

let unexpected r = function
  | End -> fail r.i r.i "the formula ends here"
  | Brace -> fail r.i (r.i + 1) "this } closes no {"
  | Amp -> fail r.i (r.i + 1) "& stands only in a matrix, cases or aligned"
  | Newline ->
      fail r.i (r.i + 2) "\\\\ stands only in a matrix, cases or aligned"
  | End_env -> fail r.i (r.i + 4) "this \\end closes no \\begin"
  | Right -> fail r.i (r.i + 6) "this \\right closes no \\left"

let err_dollar = "$ ends math in TeX: write \\$ for a dollar sign"
let err_hash = "# is TeX's parameter: write \\# for the sign"
let err_percent = "% starts a TeX comment: write \\% for a percent sign"

let err_label =
  "quill's math has no \\label: label a displayed equation on its fence, \
   ```math {#eq-x}"

let of_symbol ~font sym =
  match (sym, font) with
  | Letter s, None -> Ident s
  | Letter s, Some Roman -> Upright s
  | Letter s, Some f -> Ident (styled_string f s)
  | Capital s, (None | Some Roman) -> Upright s
  | Capital s, Some f -> Ident (styled_string f s)
  | Ord s, _ -> Ident s
  | Mo (op, s), _ -> Op (op, s)
  | Big (op, limits), _ -> Large { op; limits }
  | Name (name, limits), _ -> Fn { name; limits }

(* [row r ~font] reads atoms up to what ends them, which it leaves to read. *)
let rec row r ~font = deeper r (fun () -> row_items r ~font)

and row_items r ~font =
  let rec loop acc =
    skip_space r;
    if at_end r then (List.rev acc, End)
    else
      match next r with
      | '}' -> (List.rev acc, Brace)
      | '&' -> (List.rev acc, Amp)
      | ('^' | '_') as c -> loop (script r ~font c acc)
      | '\'' -> loop (primes r ~font acc)
      | '\\' -> (
          match peek_command r with
          | "\\" -> (List.rev acc, Newline)
          | "end" -> (List.rev acc, End_env)
          | "right" -> (List.rev acc, Right)
          | _ -> loop (atom r ~font ~single:false :: acc))
      | _ -> loop (atom r ~font ~single:false :: acc)
  in
  loop []

(* [group r ~font] reads a braced group, its brace at [r.i]. *)
and group r ~font =
  let first = r.i in
  r.i <- r.i + 1;
  match row r ~font with
  | nodes, Brace ->
      r.i <- r.i + 1;
      Row nodes
  | _, End -> fail first (first + 1) "this { is never closed"
  | _, stop -> unexpected r stop

(* [attach at c acc s] is [acc] with [s], the script [c] read at [at], on its
   last atom. *)
and attach at c acc s =
  let twice () =
    if c = '^' then
      fail at (at + 1) "a second superscript: brace the first, {x^a}^b"
    else fail at (at + 1) "a second subscript: brace the first, {x_a}_b"
  in
  let base, rest =
    match acc with b :: rest -> (b, rest) | [] -> (Row [], [])
  in
  let node =
    match (base, c) with
    | Scripts (b, Sub sub), '^' -> Scripts (b, Both (sub, s))
    | Scripts (b, Sup sup), '_' -> Scripts (b, Both (s, sup))
    | Scripts _, _ -> twice ()
    | b, '^' -> Scripts (b, Sup s)
    | b, _ -> Scripts (b, Sub s)
  in
  node :: rest

and script r ~font c acc =
  let at = r.i in
  r.i <- r.i + 1;
  attach at c acc (argument r ~font ~what:(String.make 1 c) ~at)

(* Primes are a superscript, which a [^] after them joins. *)
and primes r ~font acc =
  let at = r.i in
  while (not (at_end r)) && next r = '\'' do
    r.i <- r.i + 1
  done;
  let primes =
    match r.i - at with
    | 1 -> "′"
    | 2 -> "″"
    | 3 -> "‴"
    | 4 -> "⁗"
    | _ -> fail at r.i "a script holds at most four primes"
  in
  skip_space r;
  let sup =
    if (not (at_end r)) && next r = '^' then begin
      let caret = r.i in
      r.i <- r.i + 1;
      Row [ Primes primes; argument r ~font ~what:"^" ~at:caret ]
    end
    else Primes primes
  in
  attach at '^' acc sup

(* [argument r ~font ~what ~at] reads the argument of [what], written at [at]: a
   braced group, or one character or command. *)
and argument r ~font ~what ~at =
  skip_space r;
  let missing () =
    failf at (at + String.length what) "%s needs an argument after it" what
  in
  if at_end r then missing ()
  else
    match next r with
    | '{' -> group r ~font
    | '}' | '&' | '^' | '_' | '\'' -> missing ()
    | '\\' -> (
        match peek_command r with
        | "\\" | "end" | "right" -> missing ()
        | _ -> deeper r (fun () -> atom r ~font ~single:true))
    | _ -> deeper r (fun () -> atom r ~font ~single:true)

(* [atom r ~font ~single] reads one atom. Unless [single], as for an argument,
   it reads a number's digits whole, and a styled word's letters. *)
and atom r ~font ~single =
  let c = next r in
  match c with
  | '\\' -> command_atom r ~font
  | '{' -> group r ~font
  | '0' .. '9' -> number r ~font ~single
  | 'a' .. 'z' | 'A' .. 'Z' -> letters r ~font ~single
  | '~' ->
      r.i <- r.i + 1;
      Text "\u{00A0}"
  | '$' -> fail r.i (r.i + 1) err_dollar
  | '#' -> fail r.i (r.i + 1) err_hash
  | '%' -> fail r.i (r.i + 1) err_percent
  | c when Char.code c < 0x80 -> (
      match ascii_symbol c with
      | Some sym ->
          r.i <- r.i + 1;
          of_symbol ~font sym
      | None -> failf r.i (r.i + 1) "quill's math has no character %C" c)
  | _ -> (
      let d = String.get_utf_8_uchar r.s r.i in
      let n = Uchar.utf_decode_length d in
      let ch = String.sub r.s r.i n in
      match Hashtbl.find_opt by_char ch with
      | Some sym ->
          r.i <- r.i + n;
          of_symbol ~font sym
      | None ->
          failf r.i (r.i + n) "quill's math has no character %s (U+%04X)" ch
            (Uchar.to_int (Uchar.utf_decode_uchar d)))

and number r ~font ~single =
  let first = r.i in
  let digit () = (not (at_end r)) && is_digit (next r) in
  r.i <- r.i + 1;
  if not single then begin
    while digit () do
      r.i <- r.i + 1
    done;
    if r.i + 1 < r.limit && next r = '.' && is_digit r.s.[r.i + 1] then begin
      r.i <- r.i + 1;
      while digit () do
        r.i <- r.i + 1
      done
    end
  end;
  let s = String.sub r.s first (r.i - first) in
  Number (match font with None -> s | Some f -> styled_string f s)

(* A letter is an italic variable; under an alphabet, a run of letters is one
   word. *)
and letters r ~font ~single =
  let take () =
    let c = next r in
    r.i <- r.i + 1;
    String.make 1 c
  in
  match font with
  | None -> Ident (take ())
  | Some f ->
      let b = Buffer.create 8 in
      Buffer.add_string b (take ());
      let more () =
        skip_space r;
        (not single) && (not (at_end r)) && is_letter (next r)
      in
      while more () do
        Buffer.add_string b (take ())
      done;
      let word = Buffer.contents b in
      if String.length word = 1 && f = Roman then Upright word
      else Ident (styled_string f word)

and command_atom r ~font =
  let name, first, last = command r in
  let what = "\\" ^ name in
  let arg ?(font = font) () = argument r ~font ~what ~at:first in
  match name with
  | "frac" ->
      let num = arg () in
      Frac (num, arg ())
  | "sqrt" -> radical r ~font ~at:first
  | "left" -> fenced r ~font ~at:first
  | "text" -> text r ~at:first
  | "mathbf" -> arg ~font:(Some Bold) ()
  | "mathrm" -> arg ~font:(Some Roman) ()
  | "mathbb" -> arg ~font:(Some Blackboard) ()
  | "mathcal" -> arg ~font:(Some Calligraphic) ()
  | "widehat" -> Wide (Hat, arg ())
  | "widetilde" -> Wide (Tilde, arg ())
  | "overline" -> Line (Over, arg ())
  | "underline" -> Line (Under, arg ())
  | "begin" -> environment r ~font ~at:first
  | " " | "\n" | "\t" | "\r" -> Text "\u{00A0}"
  | "label" -> fail first last err_label
  | _ -> (
      match List.assoc_opt name accents with
      | Some mark -> Accent (mark, arg ())
      | None -> (
          match List.assoc_opt name spaces with
          | Some em -> Space em
          | None -> (
              match Hashtbl.find_opt by_name name with
              | Some sym -> of_symbol ~font sym
              | None when name = "operatorname" ->
                  fail first last
                    "quill's math has no \\operatorname: write an upright name \
                     as \\mathrm{name}"
              | None -> failf first last "quill's math has no %s" what)))

(* [closing_bracket r i] is the [\]] that closes the index opened at [i - 1],
   outside braces. *)
and closing_bracket r i =
  let rec go depth i =
    if i >= r.limit then None
    else
      match r.s.[i] with
      | '\\' -> go depth (i + 2)
      | '{' -> go (depth + 1) (i + 1)
      | '}' -> if depth = 0 then None else go (depth - 1) (i + 1)
      | ']' when depth = 0 -> Some i
      | _ -> go depth (i + 1)
  in
  go 0 i

and radical r ~font ~at =
  skip_space r;
  if (not (at_end r)) && next r = '[' then begin
    let opening = r.i in
    match closing_bracket r (opening + 1) with
    | None -> fail opening (opening + 1) "this [ of \\sqrt is never closed by ]"
    | Some closing ->
        let limit = r.limit in
        r.i <- opening + 1;
        r.limit <- closing;
        let index, stop = row r ~font in
        if stop <> End then unexpected r stop;
        r.limit <- limit;
        r.i <- closing + 1;
        let radicand = argument r ~font ~what:"\\sqrt" ~at in
        Root { radicand; index = Row index }
  end
  else Sqrt (argument r ~font ~what:"\\sqrt" ~at)

(* [delimiter r ~what ~at] reads the delimiter after [what], written at [at]:
   what it shows, or [""] for [.]. *)
and delimiter r ~what ~at =
  skip_space r;
  let bad () =
    failf at
      (at + String.length what)
      "%s takes a delimiter after it, such as ( or \\langle, or . for none" what
  in
  if at_end r then bad ()
  else
    let key =
      match next r with
      | '.' -> "."
      | '\\' ->
          let name, _, last = command r in
          r.i <- last;
          "\\" ^ name
      | c -> String.make 1 c
    in
    if key = "." then begin
      r.i <- r.i + 1;
      ""
    end
    else
      match List.assoc_opt key fences with
      | Some shown ->
          if key.[0] <> '\\' then r.i <- r.i + 1;
          shown
      | None -> bad ()

and fenced r ~font ~at =
  let left = delimiter r ~what:"\\left" ~at in
  match row r ~font with
  | body, Right ->
      let _, right_at, _ = command r in
      let right = delimiter r ~what:"\\right" ~at:right_at in
      Fenced { left; right; body }
  | _, (End | Brace | Amp | Newline | End_env) ->
      fail at (at + 5) "this \\left is never closed by \\right"

(* Text keeps its characters; spaces collapse into one, which does not break,
   since MathML trims and breaks spaces of text. *)
and text r ~at =
  skip_space r;
  if at_end r || next r <> '{' then
    fail at (at + 5) "\\text takes its text in braces, \\text{…}"
  else begin
    let opening = r.i in
    r.i <- r.i + 1;
    let b = Buffer.create 16 in
    let space = ref false in
    let add s =
      if !space then Buffer.add_string b "\u{00A0}";
      space := false;
      Buffer.add_string b s
    in
    let rec loop depth =
      if at_end r then fail opening (opening + 1) "this { is never closed"
      else
        let c = next r in
        match c with
        | '{' ->
            r.i <- r.i + 1;
            loop (depth + 1)
        | '}' ->
            r.i <- r.i + 1;
            if depth > 0 then loop (depth - 1)
        | '\\' ->
            let first = r.i in
            let name, last = name_at r first in
            r.i <- last;
            (match name with
            | "{" | "}" | "$" | "%" | "&" | "#" | "_" -> add name
            | " " | "\n" | "\t" | "\r" -> space := true
            | _ -> failf first last "quill's \\text has no \\%s" name);
            loop depth
        | '~' ->
            r.i <- r.i + 1;
            add "\u{00A0}";
            loop depth
        | '$' | '%' | '#' | '&' | '_' ->
            failf r.i (r.i + 1) "write \\%c for %c in \\text" c c
        | '^' -> fail r.i (r.i + 1) "quill's \\text holds no ^"
        | c when is_space c ->
            r.i <- r.i + 1;
            space := true;
            loop depth
        | _ ->
            let n = Uchar.utf_decode_length (String.get_utf_8_uchar r.s r.i) in
            add (String.sub r.s r.i n);
            r.i <- r.i + n;
            loop depth
    in
    loop 0;
    if !space then Buffer.add_string b "\u{00A0}";
    Text (Buffer.contents b)
  end

(* [environment_name r ~what ~at] reads the braced name after [what]. *)
and environment_name r ~what ~at =
  skip_space r;
  let bad () =
    failf at
      (at + String.length what)
      "%s takes an environment's name in braces, %s{pmatrix}" what what
  in
  if at_end r || next r <> '{' then bad ()
  else
    let first = r.i + 1 in
    let j = ref first in
    while !j < r.limit && (is_letter r.s.[!j] || r.s.[!j] = '*') do
      incr j
    done;
    if !j >= r.limit || r.s.[!j] <> '}' then bad ()
    else begin
      r.i <- !j + 1;
      (String.sub r.s first (!j - first), first, !j)
    end

and environment r ~font ~at =
  let name, first, last = environment_name r ~what:"\\begin" ~at in
  let kind =
    match List.assoc_opt name environments with
    | Some k -> k
    | None -> failf first last "quill's math has no environment %s" name
  in
  let rec read_rows acc cells =
    let cell, stop = row r ~font in
    let cells = Row cell :: cells in
    match stop with
    | Amp ->
        r.i <- r.i + 1;
        read_rows acc cells
    | Newline ->
        let at = r.i in
        r.i <- r.i + 2;
        skip_space r;
        if (not (at_end r)) && next r = '[' then
          fail at (at + 2) "quill's math has no row spacing: \\\\ takes no [ ]";
        read_rows (List.rev cells :: acc) []
    | End_env ->
        let _, end_at, _ = command r in
        let closing, efirst, elast =
          environment_name r ~what:"\\end" ~at:end_at
        in
        if closing <> name then
          failf efirst elast "\\end{%s} closes \\begin{%s}" closing name;
        List.rev (List.rev cells :: acc)
    | End ->
        failf at (last + 1) "\\begin{%s} is never ended by \\end{%s}" name name
    | stop -> unexpected r stop
  in
  let rows =
    match List.rev (read_rows [] []) with
    | [ Row [] ] :: (_ :: _ as rest) -> List.rev rest
    | rows -> List.rev rows
  in
  if kind = Cases && List.exists (fun cells -> List.length cells > 2) rows then
    fail at (last + 1) "cases has two columns, a value and its condition";
  Table (kind, rows)

let read tex =
  let r = { s = tex; i = 0; limit = String.length tex; depth = 0 } in
  let rec valid i =
    if i < String.length tex then
      let d = String.get_utf_8_uchar tex i in
      if Uchar.utf_decode_is_valid d then valid (i + Uchar.utf_decode_length d)
      else fail i (i + 1) "this byte is not UTF-8"
  in
  valid 0;
  match row r ~font:None with
  | nodes, End -> nodes
  | _, stop -> unexpected r stop

(* Printing *)

let add_escaped b s =
  String.iter
    (function
      | '<' -> Buffer.add_string b "&lt;"
      | '>' -> Buffer.add_string b "&gt;"
      | '&' -> Buffer.add_string b "&amp;"
      | c -> Buffer.add_char b c)
    s

let element b tag ?(attrs = "") content =
  Buffer.add_string b (strf "<%s%s>" tag attrs);
  add_escaped b content;
  Buffer.add_string b (strf "</%s>" tag)

(* A one-letter base nudges an accent right by its italic lean: a little, more,
   or most. *)
let lean =
  [ ("n1", "DHKLUcegorsuvxyzΠΥΨαδηιμνοτυχϵ");
    ("n2", "BCEGIMNOPQRSTXZlpqtwΓΘΞΣΦΩβεζθξρςφψϑϕϱ");
    ("n3", "AFJdfΔΛ") ]
[@@ocamlformat "disable"]

let contains_char set s =
  let n = String.length s in
  let rec go i =
    i + n <= String.length set && (String.sub set i n = s || go (i + 1))
  in
  n > 0 && go 0

let one_char s =
  s <> ""
  && Uchar.utf_decode_length (String.get_utf_8_uchar s 0) = String.length s

let rec lean_class = function
  | Row [ n ] -> lean_class n
  | (Ident s | Upright s) when one_char s ->
      List.find_map
        (fun (cls, set) -> if contains_char set s then Some cls else None)
        lean
  | _ -> None

(* [width n] is about how many em [n] takes, to widen an accent over it: a small
   letter or digit about half, another character about one. *)
let rec width = function
  | Ident s | Upright s | Number s ->
      fold_chars
        (fun w u ->
          if (u >= 0x61 && u <= 0x7A) || is_lower_greek u then w +. 0.56
          else if u >= 0x30 && u <= 0x39 then w +. 0.5
          else w +. 0.92)
        0. s
  | Row ns -> List.fold_left (fun w n -> w +. width n) 0. ns
  | Scripts (base, s) ->
      let scripts =
        match s with
        | Sub n | Sup n -> width n
        | Both (a, b) -> width a +. width b
      in
      width base +. (0.7 *. scripts)
  | _ -> 1.

(* Extents *)

(* Surds *)

(* [surd ~display n] is the form of the surd a radical over [n] takes in quill's
   math font: [Some 0] its base glyph, [Some 1] its first larger form, [None] a
   taller one. quill.css closes the space that Chromium leaves after the first
   two, as it sizes a radical by the surd's widest form. *)
let surd ~display n =
  let rec size = function
    | Frac _ -> if display then 2 else 1
    | Sqrt _ | Root _ -> 1
    | Table _ -> 2
    | Large _ -> if display then 2 else 0
    | Scripts (Large _, _) -> if display then 2 else 1
    | Scripts (base, Both _) -> max 1 (size base)
    | Scripts (base, (Sub n | Sup n)) -> max (size base) (min 1 (size n))
    | Row ns | Fenced { body = ns; _ } ->
        List.fold_left (fun m n -> max m (size n)) 0 ns
    | Accent (_, n) | Wide (_, n) | Line (_, n) -> size n
    | _ -> 0
  in
  match size n with 0 -> Some 0 | 1 -> Some 1 | _ -> None

let surd_attrs ~display n =
  Option.fold ~none:"" ~some:(strf " class=\"surd-%d\"") (surd ~display n)

(* STIX's ℓ leans right: its foot ends 0.14em before its advance, where a
   subscript starts, and the font gives no kern to bring the subscript in.
   quill.css moves the subscript of a base of class [tuck] under the foot. *)
let tucked = [ "ℓ" ]

(* A group that grows to its contents, which TeX spaces from another such group
   by a thin space. *)
let is_inner = function
  | Fenced _ | Table ((Matrix (Some _) | Cases), _) -> true
  | _ -> false

(* About how many em a character takes in the math font. *)
let char_extent u =
  if (u >= 0x61 && u <= 0x7A) || is_lower_greek u then 0.52
  else if u >= 0x30 && u <= 0x39 then 0.5
  else if (u >= 0x41 && u <= 0x5A) || is_upper_greek u then 0.72
  else if u >= 0x27F5 && u <= 0x27FF then 1.6
  else if u = 0x2C || u = 0x2E || u = 0x3A || u = 0x3B then 0.28
  else 0.7

let chars_extent ?(per_char = char_extent) s =
  fold_chars (fun w u -> w +. per_char u) 0. s

(* Text is upright and narrower than math letters. *)
let text_extent u = if u = 0x20 || u = 0xA0 then 0.25 else 0.45

(* The space MathML's operator dictionary puts on each side of an operator, and
   the space quill.css puts around a fraction, a matrix's cell and a fence. *)
let rel_space = 0.2778
let bin_space = 0.2222
let large_space = 0.1667
let frac_space = 0.12
let cell_space = 0.4
let fence_extent = 0.45

(* A script's size, of its base's. *)
let script_scale = 0.7

(* [extent ~display ~script n] is about how many em of its own size [n] takes:
   [display] in display style, [script] in a script, where operators take no
   space. *)
let rec extent ~display ~script n =
  let small n = script_scale *. extent ~display:false ~script:true n in
  match n with
  | Ident s | Upright s | Number s -> chars_extent s
  | Text s -> chars_extent ~per_char:text_extent s
  | Fn { name; _ } -> chars_extent ~per_char:text_extent name
  | Op (Rel, s) when not script -> chars_extent s +. (2. *. rel_space)
  | Op (Bin, s) when not script -> chars_extent s +. (2. *. bin_space)
  | Op (Punct, _) when not script -> 0.28 +. large_space
  | Op ((Open | Close | Delim | Punct), _) -> 0.36
  | Op (_, s) -> chars_extent s
  | Large _ -> (if display then 1.44 else 1.) +. (2. *. large_space)
  | Primes _ -> 0.35
  | Space em -> em
  | Row ns ->
      (* The printer spaces a function's name from what follows it, and two
         groups that grow, by a thin space. *)
      let thin = 0.1667 in
      let rec go w prev = function
        | [] -> w
        | n :: rest ->
            let space =
              match (prev, n) with
              | Some p, n when is_inner p && is_inner n && not script -> thin
              | Some (Fn _ | Scripts (Fn _, _)), _ -> thin
              | _ -> 0.
            in
            go (w +. space +. extent ~display ~script n) (Some n) rest
      in
      go 0. None ns
  | Frac (num, den) ->
      let part n =
        if display then extent ~display:false ~script n else small n
      in
      Float.max (part num) (part den) +. (2. *. frac_space)
  | Sqrt n -> 0.85 +. extent ~display ~script n
  | Root { radicand; index } ->
      0.85 +. extent ~display ~script radicand +. (0.5 *. small index)
  | Scripts (base, s) -> (
      let scripts =
        match s with
        | Sub n | Sup n -> small n
        | Both (a, b) -> Float.max (small a) (small b)
      in
      let base_extent = extent ~display ~script base in
      match base with
      | (Large { limits = true; _ } | Fn { limits = true; _ }) when display ->
          Float.max base_extent scripts
      | _ -> base_extent +. scripts)
  | Fenced { body; _ } ->
      (* A fence grows wider as it grows taller, around a fraction or a big
         operator. *)
      let tall =
        List.exists
          (function
            | Frac _ | Large _ | Scripts (Large _, _) -> true | _ -> false)
          body
      in
      let fence = if tall && display then 0.6 else fence_extent in
      (2. *. fence) +. extent ~display ~script (Row body)
  | Accent (_, n) | Wide (_, n) | Line (_, n) -> extent ~display ~script n
  | Table (kind, rows) ->
      let display = kind = Aligned in
      let column j =
        List.fold_left
          (fun w cells ->
            match List.nth_opt cells j with
            | Some n -> Float.max w (extent ~display ~script n)
            | None -> w)
          0. rows
      in
      let columns = List.fold_left (fun m r -> max m (List.length r)) 0 rows in
      let gap j =
        match kind with
        | Matrix _ -> 2. *. cell_space
        | Cases -> 1.
        | Aligned -> if j mod 2 = 0 then 2. else 0.
      in
      let fences =
        match kind with
        | Matrix (Some _) -> 2. *. fence_extent
        | Cases -> fence_extent
        | Matrix None | Aligned -> 0.
      in
      List.fold_left ( +. ) fences
        (List.init columns (fun j -> column j +. if j = 0 then 0. else gap j))

let wide_class w = function
  | Hat ->
      if w <= 1. then "hat-1"
      else if w < 1.6 then "hat-2"
      else if w < 2.5 then "hat-3"
      else "hat-4"
  | Tilde ->
      if w <= 1. then ""
      else if w < 1.6 then "tilde-2"
      else if w < 2.5 then "tilde-3"
      else "tilde-4"

let takes_limits = function
  | Large { limits; _ } | Fn { limits; _ } -> limits
  | _ -> false

let is_function = function Fn _ | Scripts (Fn _, _) -> true | _ -> false

(* TeX spaces a function name from an ordinary atom before it, and from what
   follows unless it is a delimiter. *)
let rec is_ordinary = function
  | Ident _ | Upright _ | Number _ | Op (Close, _) | Fenced _ -> true
  | Scripts (base, _) -> is_ordinary base
  | _ -> false

let is_delimiter = function
  | Op ((Open | Delim), _) | Fenced _ -> true
  | _ -> false

let thin_space = "<mspace width=\"0.1667em\"></mspace>"

let fence b ~form s =
  if s <> "" then
    element b "mo"
      ~attrs:(strf " fence=\"true\" form=\"%s\" stretchy=\"true\"" form)
      s

(* TeX may break a line after a relation, unless another follows, and after a
   binary operator that follows an atom. Any other operator is unary. *)
let breaks_after prev n rest =
  let is_rel = function Op (Rel, _) -> true | _ -> false in
  let is_operator = function
    | Op ((Bin | Rel | Punct | Open), _) | Large _ -> true
    | _ -> false
  in
  match (prev, n, rest) with
  | Some _, Op (Rel, _), next :: _ -> not (is_rel next)
  | Some p, Op (Bin, _), _ :: _ -> not (is_operator p)
  | _ -> false

let math_cut = "</math><math>"

(* TeX sets no space around a relation, a binary operator or a punctuation mark
   in a script. An operator at a cut of inline math is explicitly infix, as it
   is in the whole formula, so that it keeps its spacing. *)
let operator b ~script ~infix op s =
  match op with
  | Open | Close -> element b "mo" ~attrs:" stretchy=\"false\"" s
  (* TeX spaces a bar as a letter; MathML's dictionary as a relation, between
     two atoms. *)
  | Delim ->
      element b "mo" ~attrs:" lspace=\"0em\" rspace=\"0em\" stretchy=\"false\""
        s
  | (Bin | Rel | Punct) when script ->
      element b "mo" ~attrs:" lspace=\"0em\" rspace=\"0em\"" s
  | _ -> element b "mo" ~attrs:(if infix then " form=\"infix\"" else "") s

(* [print b ~display ~script n] prints [n] in display style when [display], in a
   script when [script]. *)
let rec print b ~display ~script = function
  | Ident s -> element b "mi" s
  | Upright s -> element b "mi" ~attrs:" mathvariant=\"normal\"" s
  | Number s -> element b "mn" s
  | Op (op, s) -> operator b ~script ~infix:false op s
  | Large { op; _ } -> element b "mo" op
  | Fn { name; _ } -> element b "mi" name
  | Primes s ->
      element b "mo" ~attrs:" class=\"prime\" lspace=\"0em\" rspace=\"0em\"" s
  | Text s -> element b "mtext" s
  | Space em when em < 0. -> Buffer.add_string b "<mrow class=\"back\"></mrow>"
  | Space em ->
      Buffer.add_string b (strf "<mspace width=\"%.4gem\"></mspace>" em)
  | Row [ n ] -> print b ~display ~script n
  | Row ns ->
      Buffer.add_string b "<mrow>";
      items b ~display ~script ns;
      Buffer.add_string b "</mrow>"
  | Frac (num, den) ->
      (* A fraction in text style sets its parts as scripts. *)
      let script = script || not display in
      Buffer.add_string b "<mfrac>";
      print b ~display:false ~script num;
      print b ~display:false ~script den;
      Buffer.add_string b "</mfrac>"
  | Sqrt n ->
      Buffer.add_string b (strf "<msqrt%s>" (surd_attrs ~display n));
      (match n with
      | Row ns -> items b ~display ~script ns
      | n -> print b ~display ~script n);
      Buffer.add_string b "</msqrt>"
  | Root { radicand; index } ->
      Buffer.add_string b (strf "<mroot%s>" (surd_attrs ~display radicand));
      print b ~display ~script radicand;
      print b ~display:false ~script:true index;
      Buffer.add_string b "</mroot>"
  | Scripts (base, s) -> scripts b ~display ~script base s
  | Fenced { left; right; body } ->
      Buffer.add_string b "<mrow>";
      fence b ~form:"prefix" left;
      items b ~display ~script body;
      fence b ~form:"postfix" right;
      Buffer.add_string b "</mrow>"
  | Accent (mark, base) ->
      let classes =
        List.filter_map Fun.id
          [
            (if mark.vec then Some "vec" else Some "accent");
            lean_class base;
            (if mark.low then Some "low" else None);
          ]
      in
      Buffer.add_string b "<mover>";
      print b ~display ~script base;
      element b "mo"
        ~attrs:
          (strf " class=\"%s\" stretchy=\"false\"" (String.concat " " classes))
        mark.char;
      Buffer.add_string b "</mover>"
  | Wide (w, base) ->
      let cls = wide_class (width base) w in
      let cls = if cls = "" then "" else strf " class=\"%s\"" cls in
      Buffer.add_string b "<mover>";
      print b ~display ~script base;
      element b "mo" ~attrs:(cls ^ " stretchy=\"true\"") (wide_char w);
      Buffer.add_string b "</mover>"
  | Line (l, n) ->
      let notation, cls =
        match l with Over -> ("top", "over") | Under -> ("bottom", "under")
      in
      Buffer.add_string b
        (strf "<menclose notation=\"%s\" class=\"%s\">" notation cls);
      print b ~display ~script n;
      Buffer.add_string b "</menclose>"
  | Table (kind, rows) -> table b ~script kind rows

(* In displayed math, the limits of a big operator or a name such as [\lim]
   stand under and over it. *)
and scripts b ~display ~script base s =
  let limits = display && takes_limits base in
  let tag =
    match (limits, s) with
    | true, Sub _ -> "munder"
    | true, Sup _ -> "mover"
    | true, Both _ -> "munderover"
    | false, Sub _ -> "msub"
    | false, Sup _ -> "msup"
    | false, Both _ -> "msubsup"
  in
  Buffer.add_string b (strf "<%s>" tag);
  (match base with
  | Large { op; _ } when limits ->
      element b "mo" ~attrs:" movablelimits=\"false\"" op
  | Ident x when List.mem x tucked && match s with Sup _ -> false | _ -> true ->
      element b "mi" ~attrs:" class=\"tuck\"" x
  | base -> print b ~display ~script base);
  (match s with
  | Sub n | Sup n -> print b ~display:false ~script:true n
  | Both (sub, sup) ->
      print b ~display:false ~script:true sub;
      print b ~display:false ~script:true sup);
  Buffer.add_string b (strf "</%s>" tag)

(* [items b ~display ~script ns] prints a row's atoms, applying function names
   to what follows them. With [~cut:true], it prints the top of inline math, and
   ends one [<math>] and starts the next after each atom where TeX may break the
   line. *)
and items ?(cut = false) b ~display ~script ns =
  let rec go prev ~cont = function
    | [] -> ()
    | n :: rest ->
        if
          (not script)
          && Option.fold ~none:false ~some:is_inner prev
          && is_inner n
        then Buffer.add_string b thin_space;
        let breaks = cut && breaks_after prev n rest in
        (match n with
        | Op (op, s) when breaks || cont -> operator b ~script ~infix:true op s
        | n when is_function n -> (
            if Option.fold ~none:false ~some:is_ordinary prev then
              Buffer.add_string b thin_space;
            print b ~display ~script n;
            Buffer.add_string b "<mo>\u{2061}</mo>";
            match rest with
            | next :: _ when not (is_delimiter next) ->
                Buffer.add_string b thin_space
            | _ -> ())
        | n -> print b ~display ~script n);
        if breaks then Buffer.add_string b math_cut;
        go (Some n) ~cont:breaks rest
  in
  go None ~cont:false ns

(* A matrix's and a case's cells are in text style, an aligned one's in display
   style, as in TeX. Each left-aligned column of [aligned], the second of a
   pair, starts with an empty atom, so that a relation that starts it spaces as
   one. *)
and table b ~script kind rows =
  let cls, fences, display =
    match kind with
    | Matrix f -> ("matrix", f, false)
    | Cases -> ("cases", Some ("{", ""), false)
    | Aligned -> ("aligned", None, true)
  in
  Buffer.add_string b "<mrow>";
  Option.iter (fun (l, _) -> fence b ~form:"prefix" l) fences;
  Buffer.add_string b
    (strf "<mtable class=\"%s\" displaystyle=\"%b\">" cls display);
  let cell j n =
    Buffer.add_string b "<mtd>";
    if kind = Aligned && j mod 2 = 1 then Buffer.add_string b "<mi></mi>";
    (match n with
    | Row ns -> items b ~display ~script ns
    | n -> print b ~display ~script n);
    Buffer.add_string b "</mtd>"
  in
  List.iter
    (fun cells ->
      Buffer.add_string b "<mtr>";
      List.iteri cell cells;
      Buffer.add_string b "</mtr>")
    rows;
  Buffer.add_string b "</mtable>";
  Option.iter (fun (_, r) -> fence b ~form:"postfix" r) fences;
  Buffer.add_string b "</mrow>"

type formula = { mathml : string; width : float; pieces : formula list }

(* [split s sep] is [s] cut at each [sep]. *)
let split s sep =
  let n = String.length sep in
  let rec go start i acc =
    if i + n > String.length s then
      List.rev (String.sub s start (String.length s - start) :: acc)
    else if String.sub s i n = sep then
      go (i + n) (i + n) (String.sub s start (i - start) :: acc)
    else go start (i + 1) acc
  in
  go 0 0 []

(* [groups nodes] is [nodes] cut after each atom where TeX may break a line, as
   [items ~cut:true] cuts them. *)
let groups nodes =
  let rec go prev group acc = function
    | [] -> List.rev (List.rev group :: acc)
    | n :: rest ->
        if breaks_after prev n rest then
          go (Some n) [] (List.rev (n :: group) :: acc) rest
        else go (Some n) (n :: group) acc rest
  in
  go None [] [] nodes

let to_mathml ~display tex =
  match read tex with
  | exception Failed e -> Error e
  | nodes -> (
      let b = Buffer.create ((4 * String.length tex) + 32) in
      Buffer.add_string b
        (if display then "<math display=\"block\">" else "<math>");
      items b ~cut:(not display) ~display ~script:false nodes;
      Buffer.add_string b "</math>";
      let width = extent ~display ~script:false (Row nodes) in
      match split (Buffer.contents b) math_cut with
      | [ mathml ] -> Ok { mathml; width; pieces = [] }
      | parts ->
          let piece part nodes =
            let mathml =
              (if String.starts_with ~prefix:"<math>" part then "" else "<math>")
              ^ part
              ^
              if String.ends_with ~suffix:"</math>" part then "" else "</math>"
            in
            {
              mathml;
              width = extent ~display ~script:false (Row nodes);
              pieces = [];
            }
          in
          let mathml = String.concat "" parts in
          Ok { mathml; width; pieces = List.map2 piece parts (groups nodes) })

(* Characters *)

let chars =
  let set = Hashtbl.create 1024 in
  let add u = Hashtbl.replace set u () in
  let add_string s = fold_chars (fun () u -> add u) () s in
  for u = 0x20 to 0x7E do
    add u
  done;
  add_string "\u{00A0}\u{2061}−′″‴⁗";
  (* An engine draws a radical with the font's surd. *)
  add_string "√";
  List.iter (fun (_, sym) -> add_string (text_of sym)) symbols;
  List.iter (fun (_, m) -> add_string m.char) accents;
  List.iter (fun (_, s) -> add_string s) fences;
  List.iter (fun w -> add_string (wide_char w)) [ Hat; Tilde ];
  add_string "‖";
  let letters =
    List.init 26 (( + ) 0x41)
    @ List.init 26 (( + ) 0x61)
    @ List.init 10 (( + ) 0x30)
    @ List.filter is_upper_greek (List.init 25 (( + ) 0x391))
    @ List.init 25 (( + ) 0x3B1)
    @ (0x2207 :: greek_variants) @ [ 0x131; 0x237 ]
  in
  let styles = [ Bold; Blackboard; Calligraphic ] in
  List.iter (fun u -> List.iter (fun f -> add (styled f u)) styles) letters;
  List.iter (fun u -> Option.iter add (italic u)) letters;
  Hashtbl.to_seq_keys set |> List.of_seq |> List.sort compare
  |> List.map Uchar.of_int
