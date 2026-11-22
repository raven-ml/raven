(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let is_name s =
  let component c =
    c <> ""
    && String.for_all
         (function
           | 'A' .. 'Z' | 'a' .. 'z' | '0' .. '9' | '_' | '-' -> true
           | _ -> false)
         c
  in
  List.for_all component (String.split_on_char '.' s)

let loc (l : Location.t) : Quill_doc.loc =
  let s = l.loc_start and e = l.loc_end in
  {
    file = s.pos_fname;
    first_line = s.pos_lnum;
    first = s.pos_cnum - s.pos_bol;
    last_line = e.pos_lnum;
    last = e.pos_cnum - e.pos_bol;
  }

(* The phrases of a cell, read by the toplevel's parser, with the locations of
   the notebook. A cell that does not parse has none here. *)
let phrases (c : Quill_doc.cell) =
  let lexbuf = Lexing.from_string c.source in
  Location.init lexbuf c.loc.file;
  lexbuf.lex_curr_p <-
    { lexbuf.lex_curr_p with pos_lnum = c.loc.first_line + 1 };
  match Warnings.without_warnings (fun () -> Parse.use_file lexbuf) with
  | phrases -> phrases
  | exception (Syntaxerr.Error _ | Lexer.Error _) -> []

type phrase =
  | Require of string
  | Malformed of Location.t
  | Misplaced of Location.t
  | Text
  | Other

(* A docstring that documents no item, [(** … *)] between blank lines, is a
   phrase of its own, [[@@@ocaml.text]], which reads as a comment. *)
let is_text (item : Parsetree.structure_item) =
  match item.pstr_desc with
  | Pstr_attribute { attr_name = { txt = "ocaml.text"; _ }; _ } -> true
  | _ -> false

let classify ~declaring (p : Parsetree.toplevel_phrase) =
  match p with
  | Ptop_dir
      {
        pdir_name = { txt = "require"; _ };
        pdir_arg = Some { pdira_desc = Pdir_string lib; _ };
        pdir_loc;
      }
    when is_name lib ->
      if declaring then Require lib else Misplaced pdir_loc
  | Ptop_dir { pdir_name = { txt = "require"; _ }; pdir_loc; _ } ->
      Malformed pdir_loc
  | Ptop_def items when List.for_all is_text items -> Text
  | _ -> Other

(* [cell_phrases ~first c] classifies the phrases of [c]: the first cell
   declares until its first phrase other than a directive or a docstring. *)
let cell_phrases ~first c =
  let rec go declaring = function
    | [] -> []
    | p :: rest ->
        let phrase = classify ~declaring p in
        phrase :: go (match phrase with Other -> false | _ -> declaring) rest
  in
  go first (phrases c)

let misplaced =
  "#require is not at the start of the first cell: move it to the first cell, \
   before any other phrase"

let malformed =
  "#require takes one findlib name in a string, as in #require \"nx\""

let libraries doc =
  let phrases =
    List.concat
      (List.mapi
         (fun i c -> cell_phrases ~first:(i = 0) c)
         (Quill_doc.cells doc))
  in
  let libraries =
    List.filter_map (function Require lib -> Some lib | _ -> None) phrases
  in
  let error = function
    | Misplaced l -> Some { Quill_doc.loc = loc l; message = misplaced }
    | Malformed l -> Some { Quill_doc.loc = loc l; message = malformed }
    | Require _ | Text | Other -> None
  in
  match List.filter_map error phrases with
  | [] -> Ok (List.sort_uniq String.compare libraries)
  | errors -> Error errors
