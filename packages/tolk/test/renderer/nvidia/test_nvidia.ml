(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk
open Nvidia
open Listings

(* The corpus

   Each line of encodings.txt is a word ptxas wrote and its text
   ([gen/ptxas.py]). *)

(* ptxas bounds each access of global memory by a descriptor, in two uniform
   registers, where tolk names none: no more differs. *)
let with_descriptor (row : row) =
  let starts = String.starts_with row.name in
  let uniform =
    if starts ~prefix:"ldg." then Some 32
    else if starts ~prefix:"stg" || starts ~prefix:"ldgsts" then Some 64
    else None
  in
  let descriptor at =
    let is_bound (first, _, _) = first <> at in
    {
      row with
      name = "desc " ^ row.name;
      mnemonic = "desc " ^ row.mnemonic;
      operands = row.operands @ [ { kind = Bits 6; places = [ (at, 6) ] } ];
      code =
        {
          row.code with
          fixed = (76, 1, 1) :: List.filter is_bound row.code.fixed;
        };
    }
  in
  Option.map descriptor uniform

let plain_name (row : row) =
  match String.split_on_char ' ' row.name with
  | "desc" :: name -> String.concat " " name
  | _ -> row.name

let rows = rows ()
let read = reader (rows @ List.filter_map with_descriptor rows)
let corpus = Filename.concat (Sys.getcwd ()) "encodings.txt"

let words () =
  let word line = List.hd (String.split_on_char '\t' line) in
  In_channel.with_open_bin corpus In_channel.input_all
  |> String.split_on_char '\n'
  |> List.filter (( <> ) "")
  |> List.map word

let of_hex s =
  String.init
    (String.length s / 2)
    (fun i -> Char.chr (int_of_string ("0x" ^ String.sub s (2 * i) 2)))

let hex s =
  String.to_seq s |> Seq.map Char.code
  |> Seq.map (Printf.sprintf "%02x")
  |> List.of_seq |> String.concat ""

let corpus_tests =
  [
    test "a word is of one row, and encodings.txt has its text" (fun () ->
        let line word =
          let text w = word ^ "\t" ^ Timing.text w ^ "\n" in
          Option.map text (read (of_hex word) 0)
        in
        expect_file ~file:corpus
          (String.concat "" (List.filter_map line (words ()))));
    test "an instruction's word is ptxas's" (fun () ->
        let nops n = List.init n (fun _ -> word (ins "nop" [])) in
        let write hex =
          let w = Option.get (read (of_hex hex) 0) in
          let of_arg = function Label l -> Some l | _ -> None in
          let before, after =
            match List.find_map of_arg w.args with
            | None -> ([], [])
            | Some l when l > 0 -> ([], nops ((l / 16) - 1) @ [ At l ])
            | Some l -> (At l :: nops (-l / 16), [])
          in
          let at = 16 * max 0 (List.length before - 1) in
          String.sub (assemble (before @ [ Word w ] @ after)) at 16
        in
        let words = words () in
        equal (list string) words (List.map (fun w -> hex (write w)) words));
    test "each row has a word" (fun () ->
        let reached = Hashtbl.create 256 in
        let add word =
          match read (of_hex word) 0 with
          | Some { row; _ } -> Hashtbl.replace reached (plain_name row) ()
          | None -> ()
        in
        List.iter add (words ());
        let is_missing (row : row) =
          (* The corpus holds no padding, and ptxas no other [nop]. *)
          row.name <> "nop" && not (Hashtbl.mem reached row.name)
        in
        let missing = List.filter is_missing rows in
        equal (list string) [] (List.map (fun (r : row) -> r.name) missing));
  ]

(* Encoding *)

let encoding_tests =
  let refuses name lines why =
    test name (fun () ->
        raises_match (Exn.invalid_arg ~sub:why) (fun () ->
            assemble (List.map word lines)))
  in
  let sum args = ins "iadd3 r, r, imm, r, signs" args in
  let jump l = ins "bra label" [ Label l ] in
  let nops n = List.init n (fun _ -> ins "nop" []) in
  [
    test "a row's name is its own" (fun () ->
        let names = List.map (fun (r : row) -> r.name) rows in
        equal (list string)
          (List.sort_uniq compare names)
          (List.sort compare names));
    test "a load that may not happen reads its register" (fun () ->
        let is_guarded_load (row : row) =
          match row.operands with
          | { kind = Rd _; _ } :: _ ->
              List.exists (fun o -> o.Word.kind = When) row.operands
          | _ -> false
        in
        List.iter
          (fun (row : row) ->
            equal ~msg:row.name bool (is_guarded_load row)
              (Isa.is_over_first row.writes))
          rows);
    refuses "registers that do not start at a multiple"
      [ ins "ldg.b64 r64, r64, imm" [ r 3; r 4; i 0 ] ]
      "3 does not start its registers";
    refuses "a register past the last"
      [ ins "mov r, r" [ r 256; rz ] ]
      "256 does not start its registers";
    refuses "an offset too far"
      [ ins "ldg.b32 r, r64, imm" [ r 0; r 4; i 0x80_0000 ] ]
      "8388608 has no place";
    refuses "an immediate of more than 32 bits"
      [ sum [ r 0; r 1; i 0x1_0000_0000; rz; i 0 ] ]
      "has no place";
    refuses "a constant at an odd place"
      [ ins "mov r, c[]" [ r 0; i 0x161 ] ]
      "353 is no multiple of 4";
    refuses "both sources of a sum negated"
      [ ins "iadd3 r, r, r, r, signs" [ r 0; r 1; r 2; rz; i 3 ] ]
      "its first two sources are both negated";
    refuses "an argument of another kind"
      [ ins "mov r, r" [ r 0; i 1 ] ]
      "mov r, r";
    refuses "too few arguments" [ ins "mov r, r" [ r 0 ] ] "mov r, r";
    refuses "a label that is nowhere" [ jump 7 ] "7";
    refuses "a label in two places" [ Mark 7; jump 7; Mark 7 ] "7";
    test "a delay past 15 cycles has no place in a word" (fun () ->
        raises_match (Exn.invalid_arg ~sub:"16 has no place") (fun () ->
            assemble [ word ~cycles:16 (ins "nop" []) ]));
    test "a listing says what each word waits for, raises and keeps" (fun () ->
        let half =
          word ~cycles:5 ~waits:[ 0; 1 ] ~written:2 ~read:3 ~kept:[ 0; 1 ]
            (ins "hfma2 r, r, r, r, signs, lanes"
               [ r 0; r 1; r 2; r 3; i 2; i 1 ])
        in
        print_string (print [ At 1; half; word (jump 1) ]);
        expect (output ())
        @@ __POS_OF__
             {|
          .L1:
                  hfma2   r0, r1, r2, r3, -c, a                    ; wait sb0, wait sb1, write sb2, read sb3, keep 0 1, stall 5
                  bra     .L1
          |});
    test "a label before a jump and one after" (fun () ->
        let code =
          assemble
            (List.map word
               ((Listing.Mark 0 :: nops 3) @ [ jump 1; jump 0; Mark 1 ]))
        in
        let target k =
          match read code (16 * k) with
          | Some { args = [ Label at ]; _ } -> at
          | _ -> fail "no jump"
        in
        equal (list int) [ 80; 0 ] [ target 3; target 4 ]);
  ]

let () =
  exit
  @@ run "Nvidia"
       [ group "corpus" corpus_tests; group "encoding" encoding_tests ]
