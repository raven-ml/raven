(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A META file is a list of entries: [NAME [(PREDICATES)] = "VALUE"], with [+=]
   for [=], and [package "NAME" ( ENTRIES )]. Comments run from [#] to the end
   of the line. Reading fails with [Exit]. *)

type entry =
  | Var of { name : string; preds : string list; value : string }
  | Package of string * entry list

type t = entry list

(* Tokens *)

type token = Word of string | String of string | Lparen | Rparen | Eq | Comma

let is_delimiter = function
  | ' ' | '\t' | '\n' | '\r' | '#' | '(' | ')' | '=' | ',' | '"' | '+' -> true
  | _ -> false

let tokens s =
  let n = String.length s in
  let rec go i acc =
    if i >= n then List.rev acc
    else
      match s.[i] with
      | ' ' | '\t' | '\n' | '\r' -> go (i + 1) acc
      | '#' -> go (Option.value ~default:n (String.index_from_opt s i '\n')) acc
      | '(' -> go (i + 1) (Lparen :: acc)
      | ')' -> go (i + 1) (Rparen :: acc)
      | ',' -> go (i + 1) (Comma :: acc)
      | '=' -> go (i + 1) (Eq :: acc)
      | '+' when i + 1 < n && s.[i + 1] = '=' -> go (i + 2) (Eq :: acc)
      | '"' -> string (i + 1) (Buffer.create 16) acc
      | c when is_delimiter c -> raise Exit
      | _ ->
          let j = ref i in
          while !j < n && not (is_delimiter s.[!j]) do
            incr j
          done;
          go !j (Word (String.sub s i (!j - i)) :: acc)
  and string i b acc =
    if i >= n then raise Exit
    else
      match s.[i] with
      | '"' -> go (i + 1) (String (Buffer.contents b) :: acc)
      | '\\' when i + 1 < n ->
          Buffer.add_char b s.[i + 1];
          string (i + 2) b acc
      | c ->
          Buffer.add_char b c;
          string (i + 1) b acc
  in
  go 0 []

(* Entries *)

let rec block acc = function
  | ([] | Rparen :: _) as rest -> (List.rev acc, rest)
  | Word "package" :: String name :: Lparen :: rest -> (
      match block [] rest with
      | inner, Rparen :: rest -> block (Package (name, inner) :: acc) rest
      | _ -> raise Exit)
  | Word name :: rest -> (
      let preds, rest =
        match rest with Lparen :: rest -> predicates [] rest | _ -> ([], rest)
      in
      match rest with
      | Eq :: String value :: rest ->
          block (Var { name; preds; value } :: acc) rest
      | _ -> raise Exit)
  | _ -> raise Exit

and predicates acc = function
  | Word p :: Comma :: rest -> predicates (p :: acc) rest
  | Word p :: Rparen :: rest -> (List.rev (p :: acc), rest)
  | _ -> raise Exit

let parse s =
  match block [] (tokens s) with entries, [] -> entries | _ -> raise Exit

(* Lookup *)

let search_path () =
  let ocamlpath =
    match Sys.getenv_opt "OCAMLPATH" with
    | None | Some "" -> []
    | Some path -> String.split_on_char (if Sys.win32 then ';' else ':') path
  in
  ocamlpath
  @ [ Config.standard_library; Filename.dirname Config.standard_library ]

let rec subpackage entries = function
  | [] -> Some entries
  | name :: rest ->
      List.find_map
        (function Package (n, inner) when n = name -> Some inner | _ -> None)
        entries
      |> Fun.flip Option.bind (fun inner -> subpackage inner rest)

(* [file ?metas package] is the first [META] file that describes [package]:
   [metas/META.package], then [DIR/package/META] along the search path. *)
let file ?metas package =
  let given =
    Option.map (fun d -> Filename.concat d ("META." ^ package)) metas
  in
  let installed dir = Filename.concat (Filename.concat dir package) "META" in
  Option.to_list given @ List.map installed (search_path ())
  |> List.find_opt Sys.file_exists

let find ?metas name =
  match String.split_on_char '.' name with
  | [] -> None
  | package :: path ->
      file ?metas package
      |> Fun.flip Option.bind (fun meta ->
          match parse (In_channel.with_open_bin meta In_channel.input_all) with
          | entries -> subpackage entries path
          | exception (Exit | Sys_error _) -> None)

(* A [requires] value separates names with blanks or commas. *)
let requires t =
  let blank = function ' ' | '\t' | '\n' | '\r' | ',' -> ' ' | c -> c in
  let names value =
    String.split_on_char ' ' (String.map blank value) |> List.filter (( <> ) "")
  in
  List.concat_map
    (function
      | Var { name = "requires"; preds = []; value } -> names value | _ -> [])
    t

let is_ppx t =
  List.exists
    (function
      | Var { name = "ppx"; _ } -> true
      | Var { name = "library_kind"; value = "ppx_rewriter" | "ppx_deriver"; _ }
        ->
          true
      | _ -> false)
    t
