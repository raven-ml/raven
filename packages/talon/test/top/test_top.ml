(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Column = Talon.Column
module Kind = Talon.Kind
module Type = Talon.Type

(* A table of a float column made from a tensor and an integer column with a
   null, whose count no read has kept yet. *)
let table () =
  let x = Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |] in
  let t =
    Talon.v
      [
        ("x", Column.of_tensor x);
        ("n", Column.of_options Type.int32 [| Some 1; None; Some 3 |]);
      ]
  in
  (x, t)

let contents t =
  ( Column.values Kind.float (Talon.column t "x"),
    Column.options Kind.int (Talon.column t "n") )

(* The table's contents as [table] made them. *)
let made = ([| 1.; 2.; 3. |], [| Some 1; None; Some 3 |])
let contents_t = pair (array float_exact) (array (option int))

let reads =
  test "reads leave a table and its columns as made" @@ fun () ->
  let _, t = table () in
  let n = Talon.column t "n" in
  equal int 1 (Column.null_count n);
  ignore (Talon.to_tensor Nx.float64 [ "x" ] t : (float, _, _) Nx.t);
  ignore (Format.asprintf "%a" Talon.pp t : string);
  ignore (Talon.rows (Talon.take (Nx.create Nx.int64 [| 1 |] [| 2L |]) t));
  equal contents_t made (contents t);
  equal (array (option int)) (snd made) (Column.options Kind.int n)

let donation =
  test "a donation of the tensor a table took leaves it as it was" @@ fun () ->
  let x, t = table () in
  ignore (Nx.neg (Nx.donate x) : (float, _, _) Nx.t);
  equal contents_t made (contents t)

(* Printers *)

(* [answer phrase] is what the toplevel prints for [phrase]. *)
let answer phrase =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  let phrase = !Toploop.parse_toplevel_phrase (Lexing.from_string phrase) in
  ignore (Toploop.execute_phrase true ppf phrase);
  Format.pp_print_flush ppf ();
  Buffer.contents b

(* What the toplevel prints for a value [pp] formats in a vertical box, after
   [prefix]: the box's lines start at the column [prefix] ends. *)
let printed prefix pp v =
  let lines = String.split_on_char '\n' (Format.asprintf "%a" pp v) in
  let indent = "\n" ^ String.make (String.length prefix) ' ' in
  prefix ^ String.concat indent lines ^ "\n"

let source = "Talon.v [ (\"n\", Talon.Column.v Talon.Type.int64 [| 1; 2 |]) ]"
let shown = Talon.v [ ("n", Column.v Type.int64 [| 1; 2 |]) ]

let printers =
  group "printers"
    [
      test "a table answers as Talon.pp formats it" (fun () ->
          equal string
            (printed "val t : Talon.t = " Talon.pp shown)
            (answer ("let t = " ^ source ^ ";;")));
      test "a query answers as Talon.Query.pp formats it" (fun () ->
          equal string
            (printed "val q : Talon.Query.t = " Talon.Query.pp
               (Talon.Query.of_table shown))
            (answer ("let q = Talon.Query.of_table (" ^ source ^ ");;")));
    ]

let () = exit @@ run "talon_top" [ reads; donation; printers ]
