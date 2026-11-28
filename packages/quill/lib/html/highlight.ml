(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* One pass splits the source into the tokens of the manual's "Lexical
   conventions" (OCaml 5.5). A token that pages colour becomes a span; the rest
   is escaped text. Source that does not lex, such as an unclosed string, is
   still split: the open token runs to the end. *)

let add_escaped b s =
  let add = function
    | '&' -> Buffer.add_string b "&amp;"
    | '<' -> Buffer.add_string b "&lt;"
    | '>' -> Buffer.add_string b "&gt;"
    | '"' -> Buffer.add_string b "&quot;"
    | c -> Buffer.add_char b c
  in
  String.iter add s

type kind =
  | Comment
  | String
  | Char
  | Number
  | Keyword
  | Capitalized
  | Variant
  | Label
  | Type_variable

let class_name = function
  | Comment -> "hl-comment"
  | String -> "hl-string"
  | Char -> "hl-char"
  | Number -> "hl-number"
  | Keyword -> "hl-keyword"
  | Capitalized -> "hl-capitalized"
  | Variant -> "hl-variant"
  | Label -> "hl-label"
  | Type_variable -> "hl-type-variable"

let keywords =
  String.split_on_char ' '
    "and as assert asr begin class constraint do done downto effect else end \
     exception external false for fun function functor if in include inherit \
     initializer land lazy let lor lsl lsr lxor match method mod module \
     mutable new nonrec object of open or private rec sig struct then to true \
     try type val virtual when while with"

let is_lower c = c = '_' || ('a' <= c && c <= 'z')
let is_upper c = 'A' <= c && c <= 'Z'
let is_digit c = '0' <= c && c <= '9'
let is_hex c = is_digit c || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F')
let is_ident_start c = is_lower c || is_upper c
let is_ident c = is_ident_start c || is_digit c || c = '\''

(* The scanners below take the source [s] and a position, and return the
   position after what they read, at most [String.length s]. *)

let rec skip p s i =
  if i < String.length s && p s.[i] then skip p s (i + 1) else i

let at s i = if i < String.length s then s.[i] else '\000'
let has s i c = i < String.length s && s.[i] = c

(* [string s i] ends the string literal whose contents start at [i]. *)
let rec string s i =
  if i >= String.length s then i
  else
    match s.[i] with
    | '\\' -> string s (min (i + 2) (String.length s))
    | '"' -> i + 1
    | _ -> string s (i + 1)

(* [quoted s i] ends the quoted string [{id|…|id}], or the quoted extension
   [{%ext id|…|id}], that opens at [i]. *)
let quoted s i =
  let after_percent = skip (( = ) '%') s (i + 1) in
  let delim_start =
    if after_percent = i + 1 then after_percent
    else
      let ext_end = skip (fun c -> is_ident c || c = '.') s after_percent in
      skip (fun c -> c = ' ' || c = '\t') s ext_end
  in
  let delim_end = skip is_lower s delim_start in
  if not (has s delim_end '|') then None
  else
    let close =
      "|" ^ String.sub s delim_start (delim_end - delim_start) ^ "}"
    in
    let rec find k =
      if k + String.length close > String.length s then String.length s
      else if String.sub s k (String.length close) = close then
        k + String.length close
      else find (k + 1)
    in
    Some (find (delim_end + 1))

(* [char s i] ends the character literal that opens at [i], if one does. *)
let char s i =
  let closes j = if has s j '\'' then Some (j + 1) else None in
  match at s (i + 1) with
  | '\\' -> (
      match at s (i + 2) with
      | '\\' | '"' | '\'' | 'n' | 't' | 'b' | 'r' | ' ' -> closes (i + 3)
      | '0' .. '9' -> closes (i + 5)
      | 'o' -> closes (i + 6)
      | 'x' -> closes (i + 5)
      | _ -> None)
  | '\'' -> None
  | _ when i + 1 < String.length s -> closes (i + 2)
  | _ -> None

(* [comment s i depth] ends the comment whose contents start at [i], at nesting
   [depth]. Strings and character literals inside are skipped as the compiler
   skips them, so that [(* "*)" *)] is one comment. *)
let rec comment s i depth =
  if i >= String.length s then i
  else
    match s.[i] with
    | '(' when has s (i + 1) '*' -> comment s (i + 2) (depth + 1)
    | '*' when has s (i + 1) ')' ->
        if depth = 1 then i + 2 else comment s (i + 2) (depth - 1)
    | '"' -> comment s (string s (i + 1)) depth
    | '{' -> (
        match quoted s i with
        | Some j -> comment s j depth
        | None -> comment s (i + 1) depth)
    | '\'' -> (
        match char s i with
        | Some j -> comment s j depth
        | None -> comment s (i + 1) depth)
    | _ -> comment s (i + 1) depth

(* [number s i] ends the integer or float literal that starts at [i], with its
   modifier, as in [0x1F], [1_000.5e-3] or [42L]. *)
let number s i =
  let digits p j = skip (fun c -> p c || c = '_') s j in
  let exponent marks j =
    if not (String.contains marks (at s j)) then j
    else
      let k =
        if at s (j + 1) = '+' || at s (j + 1) = '-' then j + 2 else j + 1
      in
      if is_digit (at s k) then digits is_digit k else j
  in
  let fraction p marks j =
    let j = if at s j = '.' then digits p (j + 1) else j in
    exponent marks j
  in
  let j =
    match (at s i, at s (i + 1)) with
    | '0', ('x' | 'X') when is_hex (at s (i + 2)) ->
        fraction is_hex "pP" (digits is_hex (i + 2))
    | '0', ('o' | 'O' | 'b' | 'B') when is_digit (at s (i + 2)) ->
        digits is_digit (i + 2)
    | _ -> fraction is_digit "eE" (digits is_digit i)
  in
  match at s j with 'G' .. 'Z' | 'g' .. 'z' -> j + 1 | _ -> j

(* [label s i] ends the label [~name:] or [?name:], or the punned [~name], that
   opens at [i]. *)
let label s i =
  let j = skip is_ident s (i + 1) in
  if has s j ':' && not (has s (j + 1) ':' || has s (j + 1) '=') then j + 1
  else j

(* [token s i] is the token that starts at [i]: its kind if pages colour it, and
   its end. *)
let token s i =
  let c = s.[i] and next = at s (i + 1) in
  match c with
  | '(' when next = '*' -> (Some Comment, comment s (i + 2) 1)
  | '"' -> (Some String, string s (i + 1))
  | '{' -> (
      match quoted s i with Some j -> (Some String, j) | None -> (None, i + 1))
  | '\'' -> (
      match char s i with
      | Some j -> (Some Char, j)
      | None when is_ident_start next ->
          (Some Type_variable, skip is_ident s (i + 1))
      | None -> (None, i + 1))
  | ('~' | '?') when is_lower next -> (Some Label, label s i)
  | '`' when is_ident_start next -> (Some Variant, skip is_ident s (i + 1))
  | '\\' when next = '#' && is_ident_start (at s (i + 2)) ->
      (None, skip is_ident s (i + 2))
  | c when is_digit c -> (Some Number, number s i)
  | c when is_upper c -> (Some Capitalized, skip is_ident s i)
  | c when is_lower c ->
      let j = skip is_ident s i in
      if List.mem (String.sub s i (j - i)) keywords then (Some Keyword, j)
      else (None, j)
  | _ -> (None, i + 1)

let to_html ?error ?(described_by = "") s =
  let n = String.length s in
  let b = Buffer.create (2 * n) in
  let first, last =
    match error with
    | Some (a, z) when 0 <= a && a < z && a < n -> (a, min z n)
    | _ -> (-1, -1)
  in
  let open_error () =
    Buffer.add_string b "<span class=\"error-at\"";
    if described_by <> "" then begin
      Buffer.add_string b " aria-describedby=\"";
      add_escaped b described_by;
      Buffer.add_string b "\""
    end;
    Buffer.add_string b ">"
  in
  let piece kind i j =
    let text = String.sub s i (j - i) in
    match kind with
    | None -> add_escaped b text
    | Some k ->
        Buffer.add_string b "<span class=\"";
        Buffer.add_string b (class_name k);
        Buffer.add_string b "\">";
        add_escaped b text;
        Buffer.add_string b "</span>"
  in
  (* A token the underline starts or ends in is cut there, so that the spans
     nest. *)
  let rec pieces kind = function
    | i :: (j :: _ as rest) ->
        if i = first then open_error ();
        piece kind i j;
        if j = last then Buffer.add_string b "</span>";
        pieces kind rest
    | [ _ ] | [] -> ()
  in
  let rec loop i =
    if i < n then begin
      let kind, j = token s i in
      let cuts = List.filter (fun c -> i < c && c < j) [ first; last ] in
      pieces kind ((i :: cuts) @ [ j ]);
      loop j
    end
  in
  loop 0;
  Buffer.contents b
