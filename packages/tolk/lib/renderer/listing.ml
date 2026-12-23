(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Rows *)

type ('operand, 'code) row = {
  name : string;
  mnemonic : string;
  operands : 'operand list;
  writes : Isa.writes;
  results : int;
  code : 'code;
}

let row ?(writes = Isa.Over_any) ?(results = 1) ~kind mnemonic operands code =
  let name =
    match operands with
    | [] -> mnemonic
    | _ -> mnemonic ^ " " ^ String.concat ", " (List.map kind operands)
  in
  { name; mnemonic; operands; writes; results; code }

let family keys row = List.map (fun k -> (k, row k)) keys
let pairs xs ys = List.concat_map (fun x -> List.map (fun y -> (x, y)) ys) xs

(* Lines *)

type ('operand, 'code, 'arg) line =
  | Ins of ('operand, 'code) row * 'arg list
  | Mark of int
  | Align of int
  | Data of string

let refuse row why = invalid_argf "%s: %s" row.name why
let refuse_kind row = refuse row "an argument is not of its operand's kind"

let fold_args f acc row args =
  if List.compare_lengths row.operands args <> 0 then
    refuse row (Printf.sprintf "%d arguments" (List.length args));
  List.fold_left2 f acc row.operands args

type labels = (int, int) Hashtbl.t

let labels () = Hashtbl.create 16

let place labels l at =
  if Hashtbl.mem labels l then invalid_argf "label %d is placed twice" l;
  Hashtbl.add labels l at

let find labels l =
  match Hashtbl.find_opt labels l with
  | Some at -> at
  | None -> invalid_argf "label %d is not placed" l

let add_zeros n code =
  let at = Buffer.length code in
  Buffer.add_string code (String.make (Helpers.round_up at n - at) '\000')

(* Assembling *)

let assemble ~size add lines =
  let labels = labels () in
  let place_labels at = function
    | Mark l ->
        place labels l at;
        at
    | Align n -> Helpers.round_up at n
    | Ins (row, _) -> at + size row
    | Data bytes -> at + String.length bytes
  in
  let code = Buffer.create (List.fold_left place_labels 0 lines) in
  let add_line = function
    | Mark _ -> ()
    | Align n -> add_zeros n code
    | Ins (row, args) ->
        let at = Buffer.length code in
        add code ~distance:(fun l -> find labels l - at) row args
    | Data bytes -> Buffer.add_string code bytes
  in
  List.iter add_line lines;
  Buffer.contents code

(* Text *)

let label_name l = ".L" ^ string_of_int l
let margin = String.make 8 ' '

(* [bytes], 16 a line. *)
let rec add_data b bytes =
  let n = String.length bytes in
  let first = min 16 n in
  let byte c = string_of_int (Char.code c) in
  let line = String.to_seq (String.sub bytes 0 first) |> List.of_seq in
  Buffer.add_string b margin;
  Buffer.add_string b (".byte   " ^ String.concat ", " (List.map byte line));
  Buffer.add_char b '\n';
  if n > first then add_data b (String.sub bytes first (n - first))

let add_line add_arg b = function
  | Mark l ->
      Buffer.add_string b (label_name l);
      Buffer.add_string b ":\n"
  | Align n -> Buffer.add_string b (Printf.sprintf "%s.balign %d, 0\n" margin n)
  | Data bytes -> add_data b bytes
  | Ins (row, args) ->
      Buffer.add_string b margin;
      Buffer.add_string b row.mnemonic;
      (* Operands start at a column of their own after short mnemonics. *)
      let before = String.make (max 1 (8 - String.length row.mnemonic)) ' ' in
      let add before operand arg =
        Buffer.add_string b before;
        add_arg b row operand arg;
        ", "
      in
      ignore (fold_args add before row args);
      Buffer.add_char b '\n'

let print add_arg lines =
  let b = Buffer.create 4096 in
  List.iter (add_line add_arg b) lines;
  Buffer.contents b
