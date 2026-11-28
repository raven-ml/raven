(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Checks that the Content Security Policy of each page named on the command
   line allows exactly the page's scripts: each inline, by the hash a browser
   computes, listed in the page's order without repeats. Prints a line for each
   page, and exits 1 when one fails.

   It reads pages that quill writes, by the strings quill writes: one policy
   [<meta>] in quill's spelling, and scripts as [<script>] without attributes.
   It is not an HTML parser, and says another page fails. *)

let strf = Printf.sprintf
let read file = In_channel.with_open_bin file In_channel.input_all

let find ?(from = 0) sub s =
  let n = String.length sub in
  let rec go i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else go (i + 1)
  in
  go from

(* [all sub s] is the positions of [sub] in [s]. *)
let all sub s =
  let rec go from acc =
    match find ~from sub s with
    | None -> List.rev acc
    | Some i -> go (i + 1) (i :: acc)
  in
  go 0 []

let policy page =
  let key = "<meta http-equiv=\"Content-Security-Policy\" content=\"" in
  match all key page with
  | [ i ] ->
      let start = i + String.length key in
      Ok (String.sub page start (String.index_from page start '"' - start))
  | is -> Error (strf "%d policies" (List.length is))

(* [script_sources policy] is the sources of [policy]'s [script-src]. *)
let script_sources policy =
  String.split_on_char ';' policy
  |> List.map String.trim
  |> List.find_map (fun d ->
      match String.split_on_char ' ' d with
      | "script-src" :: sources -> Some sources
      | _ -> None)
  |> Option.value ~default:[]

(* [scripts page] is the text of each script of [page], in order, or an error
   for one that loads a file. *)
let scripts page =
  let script i =
    let tag_end = String.index_from page i '>' in
    if tag_end <> i + String.length "<script" then
      Error (strf "a script with attributes at byte %d" i)
    else
      let start = tag_end + 1 in
      match find ~from:start "</script>" page with
      | Some stop -> Ok (String.sub page start (stop - start))
      | None -> Error (strf "an unclosed script at byte %d" i)
  in
  List.fold_right
    (fun i acc ->
      match (script i, acc) with
      | Ok s, Ok ss -> Ok (s :: ss)
      | (Error _ as e), _ | _, (Error _ as e) -> e)
    (all "<script" page) (Ok [])

(* [newlines s] is [s] as HTML reads it before a browser hashes a script: each
   CR LF, and each lone CR, as LF. *)
let newlines s =
  let crlf =
    String.split_on_char '\n' s
    |> List.map (fun line ->
        if String.ends_with ~suffix:"\r" line then
          String.sub line 0 (String.length line - 1)
        else line)
  in
  String.concat "\n" crlf |> String.map (fun c -> if c = '\r' then '\n' else c)

let rec first_each = function
  | [] -> []
  | x :: rest -> x :: first_each (List.filter (( <> ) x) rest)

let check file =
  let page = read file in
  match (policy page, scripts page) with
  | Error e, _ | _, Error e ->
      Printf.printf "%s: %s\n" file e;
      false
  | Ok policy, Ok scripts ->
      let wanted =
        first_each
          (List.map (fun s -> Quill_html.script_source (newlines s)) scripts)
      in
      let allowed = script_sources policy in
      if allowed = wanted then begin
        Printf.printf "%s: allows exactly its scripts (%d)\n" file
          (List.length scripts);
        true
      end
      else begin
        Printf.printf "%s: allows %s for scripts %s\n" file
          (String.concat " " allowed)
          (String.concat " " wanted);
        false
      end

let () =
  let files = List.tl (Array.to_list Sys.argv) in
  let ok = List.for_all Fun.id (List.map check files) in
  exit (if ok then 0 else 1)
