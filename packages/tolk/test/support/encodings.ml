(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

type ('operand, 'code, 'arg) t = {
  rows : ('operand, 'code) Listing.row list;
  print : ('operand, 'code, 'arg) Listing.line list -> string;
  assemble : ('operand, 'code, 'arg) Listing.line list -> string;
  label : int -> 'arg;
  held : int -> 'operand -> 'arg;
  edges : ('operand, 'code) Listing.row -> 'operand -> 'arg list;
}

(* Lines *)

let replace l i x = List.mapi (fun j y -> if j = i then x else y) l

let vary t (row : _ Listing.row) args =
  List.concat
    (List.mapi
       (fun i operand -> List.map (replace args i) (t.edges row operand))
       row.operands)

let line_text t line = String.trim (t.print [ line ])

let lines ?(more = fun _ -> []) ~shape t =
  let shapes = Hashtbl.create 64 in
  let of_row (row : _ Listing.row) =
    let shape = shape row in
    let fresh = not (Hashtbl.mem shapes shape) in
    Hashtbl.replace shapes shape ();
    let held = List.mapi t.held row.operands in
    let edges = if fresh then vary t row held @ more row else [] in
    List.map (fun args -> Listing.Ins (row, args)) (held :: edges)
  in
  let seen = Hashtbl.create 4096 in
  List.concat_map of_row t.rows
  |> List.filter (fun line ->
      let text = line_text t line in
      let fresh = not (Hashtbl.mem seen text) in
      Hashtbl.replace seen text ();
      fresh)

(* The corpus *)

let corpus = Filename.concat (Sys.getcwd ()) "encodings.txt"

let attested () =
  let parse line =
    match String.split_on_char '\t' line with
    | [ bytes; text ] -> (text, bytes)
    | _ -> failwith ("encodings.txt: not an encoding: " ^ line)
  in
  In_channel.with_open_bin corpus In_channel.input_all
  |> String.split_on_char '\n'
  |> List.filter (fun l -> l <> "")
  |> List.map parse

let write encodings =
  let line (text, bytes) = Printf.sprintf "%s\t%s\n" bytes text in
  String.concat "" (List.map line encodings)

let hex s =
  String.concat ""
    (List.map
       (fun c -> Printf.sprintf "%02x" (Char.code c))
       (List.of_seq (String.to_seq s)))

let encodings t lines =
  let code = t.assemble ((Listing.Mark 0 :: lines) @ [ Mark 1 ]) in
  let start = ref 0 in
  let encoding line =
    let size = String.length (t.assemble [ Mark 0; line; Mark 1 ]) in
    let bytes = String.sub code !start size in
    start := !start + size;
    (line_text t line, hex bytes)
  in
  let encodings = List.map encoding lines in
  equal ~msg:"bytes of no line" int (String.length code) !start;
  encodings

(* Tests *)

let row_tests t ~reads_destination lines =
  let names rows = List.map (fun (r : _ Listing.row) -> r.name) rows in
  [
    test "each have a name of their own" (fun () ->
        let names = names t.rows in
        equal (list string)
          (List.sort_uniq compare names)
          (List.sort compare names));
    test "write over an operand where they read the register they write"
      (fun () ->
        let is_over (r : _ Listing.row) = Isa.is_over_first r.writes in
        equal (list string)
          (names (List.filter reads_destination t.rows))
          (names (List.filter is_over t.rows)));
    test "each have a line in encodings.txt, and each shape its edges"
      (fun () ->
        let bytes = Hashtbl.of_seq (List.to_seq (attested ())) in
        let keep line =
          let text = line_text t line in
          (text, Option.value (Hashtbl.find_opt bytes text) ~default:"")
        in
        expect_file ~file:corpus (write (List.map keep lines)));
  ]

let bytes_test t lines =
  test "gives the bytes of encodings.txt" (fun () ->
      equal text (write (attested ())) (write (encodings t lines)))

let row t name =
  match List.find_opt (fun (r : _ Listing.row) -> r.name = name) t.rows with
  | Some r -> r
  | None -> failwith ("no row " ^ name)

let refuses t prefix lines =
  raises_match
    (function Invalid_argument m -> String.starts_with ~prefix m | _ -> false)
    (fun () -> t.assemble lines)

let refusal_tests t ~jump cases =
  let of_case (title, name, args) =
    test title (fun () ->
        refuses t (name ^ ": ") [ Listing.Ins (row t name, args) ])
  in
  let refuses_label title lines =
    test title (fun () -> refuses t "label 3 " lines)
  in
  let jump = row t jump in
  let to_label arg = if arg = t.label 0 then t.label 3 else arg in
  let args = List.map to_label (List.mapi t.held jump.operands) in
  List.map of_case cases
  @ [
      refuses_label "a jump to a label placed nowhere"
        [ Listing.Ins (jump, args) ];
      refuses_label "a label placed twice" [ Mark 3; Mark 3 ];
    ]
