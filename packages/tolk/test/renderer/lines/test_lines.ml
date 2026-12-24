(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Lines: what selection refuses, and where the lines of a branch
   stand. The hosts' suites hold the rest, by the kernels they run. *)

open Windtrap
open Tolk

(* A set that has nothing of its own, and is asked for nothing else. *)
let bare =
  let unasked _ = fail "selection asks for more" in
  {
    Lines.name = "Bare";
    as_c = "BARE=0";
    rows = Lines.by_name [];
    loaded = unasked;
    stored = unasked;
    indexed = unasked;
    reinterpreted = unasked;
    computed = unasked;
    jump = (fun ~holds:_ _ -> unasked);
    own = (fun _ -> None);
  }

let selected u = Ops.Pattern_matcher.rewrite (Lines.isel_matcher bare) () u

(* The nodes of [kernel] that a set answers for itself, refused by [why]. *)
let refused name ~why op kernel =
  test
    ("a set without " ^ name ^ " refuses one by name")
    (fun () ->
      let u = List.find (Ops.is op) (Ops.toposort ~calls:Skip kernel) in
      raises_match (Exn.invalid_arg ~sub:why) (fun () -> selected u))

(* A row whose last operand is a place, of two nodes. *)
let argument operand nodes =
  match (operand, nodes) with
  | `Register, x :: nodes -> Some ([ x ], nodes)
  | `Place, x :: y :: nodes -> Some ([ x; y ], nodes)
  | _ -> None

let load =
  let kind = function `Register -> "r" | `Place -> "m" in
  Listing.row ~kind "load" [ `Register; `Place ] ()

let a, b, c = Ops.(int 0, int 1, int 2)

(* Lines of no operand, a jump taken where a test fails and the one taken where
   it holds, and the plain jump. *)
let row ?(operands = []) name =
  Listing.row ~kind:(fun `Label -> "l") name operands ()

let jumping = List.map (row ~operands:[ `Label ]) [ "unless"; "when"; "jump" ]

let rows =
  Lines.by_name (jumping @ List.map row [ "one"; "two"; "three"; "end" ])

let line name srcs =
  Ops.call (Ops.native ~returns:(Scalar Void) (Instruction name)) srcs

(* A branch around [body], past the place that its first node is. One that
   [gives] a value has a place for its lines. *)
let branch ~gives n body =
  let past = Ops.v Op.Noop ~arg:(String (string_of_int n)) in
  let start = Ops.v Op.If ~src:[ past ] in
  let place = if gives then [ Ops.v Op.Noop ~src:[ start ] ] else [] in
  (line "unless l" [ past ] :: start :: body)
  @ [ Ops.v Op.Endif ~src:(start :: place); Isa.label past ]

let listed ?aside lines =
  let arguments ~label row nodes =
    let label_of `Label = function
      | u :: nodes -> Some (label u, nodes)
      | [] -> None
    in
    Lines.arguments label_of row nodes
  in
  let text : _ Listing.line -> string = function
    | Mark l -> Printf.sprintf ".L%d:" l
    | Ins (row, ls) ->
        String.concat " " (row.mnemonic :: List.map (Printf.sprintf ".L%d") ls)
    | Align _ | Data _ -> fail "a table was listed"
  in
  List.map text
    (Lines.listing ?aside ~row_of:(Lines.row_of rows) ~arguments lines)

let aside =
  {
    Lines.turned = (fun _ place -> line "when l" [ place ]);
    always = (fun place -> line "jump l" [ place ]);
  }

let () =
  exit
    (run "Tolk.Lines"
       [
         group "selection"
           [
             refused "tables" Op.Binary
               ~why:
                 "Bare's kernels hold no table: pass its bytes as an argument"
               (Selection_kernels.table "table");
             refused "barriers" Op.Barrier
               ~why:"Bare has no instruction for BARRIER"
               (Ops.sink [ Ops.barrier [ Ops.v Op.Noop ] ]);
           ];
         group "arguments"
           [
             test "each operand takes its nodes, and the rest are left"
               (fun () ->
                 equal
                   (list (list Uops.uop))
                   [ [ a ]; [ b; c ] ]
                   (Lines.arguments argument load [ a; b; c; a ]));
             test "an instruction that lacks an operand is named" (fun () ->
                 raises_match
                   (Exn.invalid_arg ~sub:"load r, m: it lacks an operand")
                   (fun () -> Lines.arguments argument load [ a; b ]));
           ];
         group "listing"
           [
             test "a branch's lines stay where they are" (fun () ->
                 equal (list string)
                   [ "unless .L0"; "one"; ".L0:"; "end" ]
                   (listed
                      (branch ~gives:true 0 [ line "one" [] ]
                      @ [ line "end" [] ])));
             test "those of a branch that gives a value stand after the others"
               (fun () ->
                 equal (list string)
                   [ "when .L0"; ".L1:"; "end"; ".L0:"; "one"; "jump .L1" ]
                   (listed ~aside
                      (branch ~gives:true 0 [ line "one" [] ]
                      @ [ line "end" [] ])));
             test "those of another stay, but for what gives a value in it"
               (fun () ->
                 let inner = branch ~gives:true 1 [ line "two" [] ] in
                 let body = (line "one" [] :: inner) @ [ line "three" [] ] in
                 equal (list string)
                   [
                     "unless .L0";
                     "one";
                     "when .L1";
                     ".L2:";
                     "three";
                     ".L0:";
                     "end";
                     ".L1:";
                     "two";
                     "jump .L2";
                   ]
                   (listed ~aside
                      (branch ~gives:false 0 body @ [ line "end" [] ])));
             test "one that gives a value in another jumps back into it"
               (fun () ->
                 let inner = branch ~gives:true 1 [ line "two" [] ] in
                 let body = (line "one" [] :: inner) @ [ line "three" [] ] in
                 equal (list string)
                   [
                     "when .L0";
                     ".L1:";
                     "end";
                     ".L2:";
                     "two";
                     "jump .L3";
                     ".L0:";
                     "one";
                     "when .L2";
                     ".L3:";
                     "three";
                     "jump .L1";
                   ]
                   (listed ~aside
                      (branch ~gives:true 0 body @ [ line "end" [] ])));
             cases "a branch that lacks a bound is refused" ~id:fst
               [
                 ("its end", fun u -> not (Ops.is Op.Endif u));
                 ("its start", fun u -> not (Ops.is Op.If u));
                 ("the jump past it", fun u -> Isa.code u <> Some "unless l");
               ]
               (fun (_, kept) ->
                 let lines = branch ~gives:true 0 [ line "one" [] ] in
                 raises_match (Exn.invalid_arg ~sub:"a branch") (fun () ->
                     listed ~aside (List.filter kept lines)));
           ];
       ])
