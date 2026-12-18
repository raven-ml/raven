(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type column = { name : string; ty : Type.any; declared : bool }

let invalid by fmt = Printf.ksprintf (fun s -> invalid_arg (by ^ ": " ^ s)) fmt
let type_name (Type.Any t) = Format.asprintf "%a" Type.pp t
let plural n word = Printf.sprintf "%d %s%s" n word (if n = 1 then "" else "s")
let quoted s = Format.asprintf "%a" Type.pp_quoted s

let declare ~by ~check columns =
  let seen = Hashtbl.create 16 in
  List.iter
    (fun (name, _) ->
      if not (String.is_valid_utf_8 name) then
        invalid by "the column name %s is not UTF-8" (quoted name);
      if Hashtbl.mem seen name then
        invalid by "two columns are named %s" (quoted name);
      Hashtbl.add seen name ())
    columns;
  Array.of_list
    (List.map
       (fun (name, ty) ->
         check ~by name ty;
         { name; ty; declared = true })
       columns)

let index columns name =
  Array.find_index (fun c -> String.equal c.name name) columns

let with_type ~by ~check name ty columns =
  match index columns name with
  | None -> invalid by "no column %s in the format" (quoted name)
  | Some i ->
      check ~by name ty;
      let columns = Array.copy columns in
      columns.(i) <- { name; ty; declared = true };
      columns

let indices columns names =
  List.map (fun name -> Option.get (index columns name)) names

let schema columns =
  Schema.v (Array.fold_right (fun c cs -> (c.name, c.ty) :: cs) columns [])

let check_schema ~by expected actual =
  if not (Schema.equal actual expected) then
    invalid by "the query's columns are not the format's: %s, against %s"
      (Format.asprintf "%a" Schema.pp actual)
      (Format.asprintf "%a" Schema.pp expected)

let thousands n =
  let s = string_of_int n and b = Buffer.create 16 in
  String.iteri
    (fun i c ->
      if i > 0 && (String.length s - i) mod 3 = 0 then Buffer.add_char b ',';
      Buffer.add_char b c)
    s;
  Buffer.contents b

(* [scalars s] is the number of Unicode scalar values of the UTF-8 [s]. *)
let scalars s =
  let n = ref 0 in
  String.iter (fun c -> if Char.code c land 0xC0 <> 0x80 then incr n) s;
  !n

let pp_columns ~sniffed ppf columns =
  Option.iter
    (fun rows ->
      Format.fprintf ppf ", types sniffed from %s"
        (match rows with
        | 0 -> "no rows"
        | 1 -> "1 row"
        | n -> thousands n ^ " rows"))
    sniffed;
  let left =
    Array.map
      (fun c ->
        let (Type.Any ty) = c.ty in
        Format.asprintf "%a %a" Type.pp_name c.name Type.pp ty)
      columns
  in
  let width = Array.fold_left (fun w s -> max w (scalars s)) 0 left in
  Array.iteri
    (fun i c ->
      Format.fprintf ppf "@,  %s" left.(i);
      if sniffed <> None && c.declared then
        Format.fprintf ppf "%s declared"
          (String.make (width - scalars left.(i)) ' '))
    columns
