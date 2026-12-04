(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Inputs outside quill, as a program that links the library reads them. *)

open Windtrap
module I = Quill.Input

(* Outside quill, every input is its default. *)
let defaults =
  test "Outside quill, an input is its default" @@ fun () ->
  equal float_exact 0.001 (I.float ~min:0. ~max:1. ~default:0.001 "lr");
  equal float_exact 0.5 (I.float ~step:0.25 ~min:0. ~max:1. ~default:0.5 "half");
  equal int 3 (I.int ~min:1 ~max:9 ~default:3 "n");
  equal bool true (I.bool ~default:true "b");
  equal string "adam" (I.choice ~default:"adam" [ "sgd"; "adam" ] "o");
  equal string "" (I.text ~default:"" "t");
  equal ~msg:"read again" int 3 (I.int ~min:1 ~max:9 ~default:3 "n")

let refused =
  let row name f = (name, f) in
  cases "A declaration that cannot be is refused"
    ~id:(fun (name, _) -> name)
    [
      row "a float default below its range" (fun () ->
          I.float ~min:0. ~max:1. ~default:(-0.5) "f1" |> ignore);
      row "a float default above its range" (fun () ->
          I.float ~min:0. ~max:1. ~default:1.5 "f2" |> ignore);
      row "a nan default" (fun () ->
          I.float ~min:0. ~max:1. ~default:Float.nan "f3" |> ignore);
      row "an empty float range" (fun () ->
          I.float ~min:1. ~max:0. ~default:0.5 "f4" |> ignore);
      row "a zero step" (fun () ->
          I.float ~step:0. ~min:0. ~max:1. ~default:0.5 "f5" |> ignore);
      row "a negative step" (fun () ->
          I.float ~step:(-0.1) ~min:0. ~max:1. ~default:0.5 "f6" |> ignore);
      row "an infinite step" (fun () ->
          I.float ~step:Float.infinity ~min:0. ~max:1. ~default:0.5 "f7"
          |> ignore);
      row "an int default out of its range" (fun () ->
          I.int ~min:1 ~max:9 ~default:0 "i1" |> ignore);
      row "a choice default that is no choice" (fun () ->
          I.choice ~default:"lion" [ "sgd"; "adam" ] "c1" |> ignore);
      row "no choice" (fun () -> I.choice ~default:"" [] "c2" |> ignore);
      row "a choice given twice" (fun () ->
          I.choice ~default:"sgd" [ "sgd"; "adam"; "sgd" ] "c3" |> ignore);
      row "a label declared with another kind" (fun () ->
          ignore (I.int ~min:0 ~max:1 ~default:0 "k");
          I.bool ~default:false "k" |> ignore);
      row "a label declared with another range" (fun () ->
          ignore (I.int ~min:0 ~max:1 ~default:0 "r");
          I.int ~min:0 ~max:2 ~default:0 "r" |> ignore);
      row "a label declared with another default" (fun () ->
          ignore (I.text ~default:"a" "d");
          I.text ~default:"b" "d" |> ignore);
    ]
    (fun (_, f) -> raises_match (Exn.invalid_arg ~sub:"Quill.Input") f)

(* A float reads as the shortest decimal that reads back as it: the text of
   each, as the shortest round trip of IEEE 754 doubles gives it. *)
let float_texts =
  let row x text = (text, x) in
  cases "A float's text is the shortest decimal that reads back as it"
    ~id:(fun (text, _) -> text)
    [
      row 0.1 "0.1";
      row 0.5 "0.5";
      row (1. /. 3.) "0.3333333333333333";
      row (0.1 +. 0.2) "0.30000000000000004";
      row (Float.ldexp 1. (-54)) "5.551115123125783e-17";
      row (Float.ldexp 1. (-1074)) "5e-324";
      row 1e-4 "0.0001";
    ]
    (fun (text, x) ->
      let reads = ref [] in
      Quill.Session.set ~read:(fun r -> reads := r :: !reads) [];
      ignore (I.float ~min:0. ~max:1. ~default:x text);
      match !reads with
      | [ r ] -> equal string text r.default
      | rs -> failf "%d reads" (List.length rs))

(* Data *)

(* JSON texts, printed with each kind of blank between tokens, every escape, raw
   UTF-8 and each form of number. *)
type json =
  | Atom of string
  | Str of string
  | Arr of json list
  | Obj of (string * json) list

let blank = Gen.of_list [ ""; " "; "\n"; "\t"; "\r\n"; "  " ]

let piece =
  Gen.of_list
    [
      "a";
      " ";
      "\\\"";
      "\\\\";
      "\\/";
      "\\b";
      "\\f";
      "\\n";
      "\\r";
      "\\t";
      "\\u00e9";
      "\\uD83D\\uDE00";
      "\xc3\xa9";
      "\xe2\x80\xa8";
      "\xf0\x9f\x98\x80";
      "</script>";
      "\x7f";
    ]

let str = Gen.map (String.concat "") (Gen.list ~size:(Gen.int_range 0 4) piece)

let atom =
  Gen.one_of
    [
      Gen.of_list [ "true"; "false"; "null"; "0"; "-0"; "1e3"; "2.5E-7" ];
      Gen.map string_of_int Gen.int;
      Gen.map (Printf.sprintf "%.17g") (Gen.such_that Float.is_finite Gen.float);
    ]

let rec json depth =
  let open Gen in
  if depth = 0 then
    one_of [ map (fun a -> Atom a) atom; map (fun s -> Str s) str ]
  else
    let sub = json (depth - 1) in
    let size = int_range 0 3 in
    frequency
      [
        (1, json 0);
        (2, map (fun l -> Arr l) (list ~size sub));
        (2, map (fun l -> Obj l) (list ~size (pair str sub)));
      ]

(* [print j] is the text of [j], with the blanks [bs] drawn in turn. *)
let print bs j =
  let b = Buffer.create 64 and bs = ref bs in
  let blank () =
    match !bs with
    | [] -> ()
    | x :: rest ->
        Buffer.add_string b x;
        bs := rest @ [ x ]
  in
  let rec go = function
    | Atom a -> Buffer.add_string b a
    | Str s -> Buffer.add_string b ("\"" ^ s ^ "\"")
    | Arr l ->
        Buffer.add_char b '[';
        blank ();
        List.iteri
          (fun i j ->
            if i > 0 then (
              Buffer.add_char b ',';
              blank ());
            go j;
            blank ())
          l;
        Buffer.add_char b ']'
    | Obj l ->
        Buffer.add_char b '{';
        blank ();
        List.iteri
          (fun i (k, j) ->
            if i > 0 then (
              Buffer.add_char b ',';
              blank ());
            go (Str k);
            blank ();
            Buffer.add_char b ':';
            blank ();
            go j;
            blank ())
          l;
        Buffer.add_char b '}'
  in
  blank ();
  go j;
  blank ();
  Buffer.contents b

let quoted ppf s = Format.fprintf ppf "%S" s

let texts =
  Gen.with_pp quoted
    (let open Gen in
     let* depth = int_range 0 4 in
     let+ j = json depth and+ bs = list ~size:(int_range 0 5) blank in
     print bs j)

(* An array or an object: its text ends with its closing bracket, blanks
   aside. *)
let containers =
  Gen.with_pp quoted
    (let open Gen in
     let* depth = int_range 1 4 in
     let+ j = json depth and+ bs = list ~size:(int_range 0 5) blank in
     match j with Arr _ | Obj _ -> print bs j | j -> print bs (Arr [ j ]))

(* [closing s] is the index of the last byte of [s] that is not a blank. *)
let closing s =
  let rec go i =
    match s.[i] with ' ' | '\t' | '\n' | '\r' -> go (i - 1) | _ -> i
  in
  go (String.length s - 1)

let not_json = Exn.invalid_arg ~sub:"not JSON"

let data_cases =
  group "Data"
    [
      prop "Quill.data takes every JSON text" texts (fun s ->
          cover "an object" (String.contains s '{');
          cover "an escape" (String.contains s '\\');
          Quill.data s);
      prop "Quill.data refuses an array or object cut before its end" containers
        (fun s ->
          for k = 0 to closing s do
            raises_match
              ~msg:(Printf.sprintf "%S" (String.sub s 0 k))
              not_json
              (fun () -> Quill.data (String.sub s 0 k))
          done);
      cases "Quill.data refuses" ~id:fst
        [
          ("an empty text", "");
          ("blanks", " \n");
          ("nan", "nan");
          ("NaN", "NaN");
          ("Infinity", "Infinity");
          ("-Infinity", "[-Infinity]");
          ("a trailing comma", "[1,]");
          ("a key without a value", "{\"a\"}");
          ("a key that is no string", "{a:1}");
          ("a leading zero", "01");
          ("a point without digits", "1.");
          ("a leading point", ".5");
          ("a plus sign", "+1");
          ("a minus alone", "-");
          ("an exponent without digits", "1e");
          ("a single quote", "'a'");
          ("an unknown escape", "\"\\x41\"");
          ("a short \\u", "\"\\u12\"");
          ("a raw newline in a string", "\"a\nb\"");
          ("a raw tab in a string", "\"a\tb\"");
          ("two texts", "[1] [2]");
          ("a cut literal", "tru");
          ("a comment", "[1] // one");
          ("a vertical tab as a blank", "\x0b1");
          ("a byte-order mark", "\xef\xbb\xbf1");
          ("a NUL after the text", "1\x00");
          ("a lone continuation byte", "\"\x80\"");
          ("an overlong encoding", "\"\xc0\xaf\"");
          ("a surrogate in UTF-8", "\"\xed\xa0\x80\"");
          ("a cut sequence", "\"\xe2\x80\"");
          ("100 000 opened arrays", String.make 100_000 '[');
        ]
        (fun (_, s) -> raises_match not_json (fun () -> Quill.data s));
      test "Quill.data takes 100 000 nested arrays" (fun () ->
          Quill.data (String.make 100_000 '[' ^ String.make 100_000 ']'));
      test "Quill.data says at which byte a text stops being JSON" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"byte 3 is not a comma or ]")
            (fun () -> Quill.data "[1 2]"));
    ]

let () = exit (run "quill" [ defaults; refused; float_texts; data_cases ])
