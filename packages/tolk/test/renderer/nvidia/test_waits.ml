(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The waits of a settled list, by a checker that follows the encoded words
   (Timing): drawn lists pass, and fail with any one wait cut short. *)

open Windtrap
open Tolk
open Nvidia
open Listings

(* Lists that share few registers, so that most instructions wait for
   another. *)

let labels = 3

let arg kind =
  let open Gen in
  let run units =
    map (fun n -> r (n * units)) (int_range 0 ((16 / units) - 1))
  in
  match kind with
  | R (units, _) | Rd units -> frequency [ (8, run units); (1, constant rz) ]
  | P | Pd -> map p (int_range 0 2)
  | Bd | B -> constant (Register (convergence 0))
  | Constant -> constant (i params_at)
  | Special -> constant (i tid)
  | When -> map i (int_range 0 1)
  | Target -> map (fun l -> Label l) (int_range 0 (labels - 1))
  | Bits _ | Halves | In_order _ | Signed _ | Signs _ | Sum_signs _ | Compare ->
      constant (i 1)

let line_of times = drawn_line ~arg:(fun { Word.kind; _ } -> arg kind) times
let touching = computing @ [ Memory; Commit ]

let list_of ~size times =
  Gen.map
    (fun lines -> lines @ [ ins "exit" [] ])
    (Gen.list ~size:(Gen.int_range 1 size) (line_of times))

(* Each label is placed before one of the lines. *)
let looping =
  let open Gen in
  let place (lines, places) =
    let n = List.length lines in
    let marks_at k =
      List.mapi (fun l at -> (l, at mod n)) places
      |> List.filter_map (fun (l, at) ->
          if at = k then Some (Listing.Mark l) else None)
    in
    List.concat (List.mapi (fun k line -> marks_at k @ [ line ]) lines)
  in
  map place
    (pair
       (list_of ~size:40 (Jump :: Barrier :: Sync :: touching))
       (list ~size:(constant labels) (int_range 0 1000)))

let listing =
  let pp ppf l = Format.pp_print_string ppf (print (List.map word l)) in
  Gen.with_pp pp

(* The registers that a drawn list may name. *)
let registers = 16
let check items = Timing.nvidia ~registers (assemble items)

let is_broken items =
  match check items with () -> false | exception Timing.Broken _ -> true

(* [items], each time without one of the waits of a word, or a cycle of it. *)
let cut items =
  let shorter (c : control) =
    let without n = { c with waits = List.filter (( <> ) n) c.waits } in
    List.concat
      [
        (if c.cycles > 1 then [ { c with cycles = c.cycles - 1 } ] else []);
        (if c.written = None then [] else [ { c with written = None } ]);
        (if c.read = None then [] else [ { c with read = None } ]);
        List.map without c.waits;
      ]
  in
  let cut k = function
    | At _ -> []
    | Word w ->
        let put control =
          List.mapi
            (fun j x -> if j = k then Word { w with control } else x)
            items
        in
        List.map put (shorter w.control)
  in
  List.concat (List.mapi cut items)

let copies = "ldgsts.b64 r, imm, r64, imm, p"
let copy = ins copies [ r 4; i 0; r 2; i 0; Register always ]
let product = "hmma.16.8.8.f32.f16 r128, r64, r, r128"
let long_product = "hmma.16.8.16.f32.f16 r128, r128, r64, r128"
let stored x = ins "stg.b32 r64, imm, r" [ rz; i 0; x ]
let load d = ins "ldg.b32 r, r64, imm" [ d; r 2; i 0 ]
let add d x = ins "iadd3 r, r, imm, r, signs" [ d; x; i 1; rz; i 0 ]

let loop words =
  (At 0 :: words) @ [ word ~cycles:5 (ins "bra label" [ Label 0 ]) ]

let controls items =
  List.filter_map (function Word w -> Some w.control | At _ -> None) items

let settled =
  [
    prop "a settled list gives each instruction what it waits for"
      (listing looping) (fun lines ->
        let goes_back =
          let places = Hashtbl.create 3 in
          let is_back = function
            | Listing.Mark l ->
                Hashtbl.add places l ();
                false
            | Ins ({ mnemonic = "bra"; _ }, Label l :: _) ->
                Hashtbl.mem places l
            | _ -> false
          in
          List.exists is_back lines
        in
        cover "a loop" goes_back;
        check (settle lines));
    prop "none of its waits is more than that"
      (listing (list_of ~size:6 touching))
      (fun lines ->
        let cuts = cut (settle lines) in
        cover "a wait" (cuts <> []);
        List.iter
          (fun cut ->
            if not (is_broken cut) then failf "passes as well:\n%s" (print cut))
          cuts);
    test "no load waits for another, past six of them too" (fun () ->
        let loads = List.init 8 (fun n -> load (r (8 + n))) in
        let reads = List.init 8 (fun n -> add (r (8 + n)) (r (8 + n))) in
        let items = settle (loads @ reads) in
        check items;
        let waits = List.map (fun c -> List.length c.waits) (controls items) in
        equal (list int) (List.init 8 (fun _ -> 0)) (List.take 8 waits));
    test "a copy that is waited for last shares no load's counter" (fun () ->
        let loads = List.init 6 (fun n -> load (r (8 + n))) in
        let reads = List.init 6 (fun n -> add (r (8 + n)) (r (8 + n))) in
        let items =
          settle ((ins "ldgdepbar" [] :: loads) @ reads @ [ ins "bar.sync" [] ])
        in
        check items;
        let raised = List.map (fun c -> c.written) (controls items) in
        let copy = List.hd raised in
        equal int 1 (List.length (List.filter (( = ) copy) raised)));
    test "a barrier waits for the copies closed before it" (fun () ->
        let items = settle [ copy; ins "ldgdepbar" []; ins "bar.sync" [] ] in
        check items;
        let commit = List.nth (controls items) 1 in
        let barrier = List.nth (controls items) 2 in
        equal (list int) [ require_some commit.written ] barrier.waits);
    test "a delay past 15 cycles goes on in words that do nothing" (fun () ->
        let after name product cycles =
          let items = settle [ product; stored (r 0) ] in
          check items;
          equal ~msg:name (list int) cycles
            (List.map (fun c -> c.cycles) (controls items))
        in
        (* A store reads a product over 8 elements 15 cycles after it, and one
           over 16 after 23. *)
        after "8" (ins product [ r 0; r 8; r 12; rz ]) [ 15; 1 ];
        after "16" (ins long_product [ r 0; r 8; r 4; rz ]) [ 15; 8; 1 ]);
  ]

(* Sources kept *)

let keeping =
  let one name args = ins name (List.map r args) in
  let signed name args = ins name (List.map r args @ [ i 0 ]) in
  let ffma = signed "ffma r, r, r, r, signs" in
  let sum = signed "iadd3 r, r, r, r, signs" in
  let wide = one "imad.wide.u32 r64, r, r, r64" in
  let half args =
    ins "hfma2 r, r, r, r, signs, lanes" (List.map r args @ [ i 0; i 0 ])
  in
  let of_matrices = one long_product in
  let keeps name slots line next =
    test name (fun () ->
        let items = settle [ line; next ] in
        check items;
        equal (list int) slots (List.hd (controls items)).kept)
  in
  [
    keeps "each source" [ 0; 1; 2 ] (ffma [ 0; 1; 2; 3 ]) (ffma [ 4; 1; 2; 3 ]);
    keeps "none by another slot" [] (ffma [ 0; 1; 2; 3 ]) (ffma [ 4; 2; 3; 1 ]);
    keeps "none that the word writes" [ 1 ]
      (ffma [ 1; 1; 2; 3 ])
      (ffma [ 4; 1; 2; 5 ]);
    keeps "the third, past an immediate" [ 2 ]
      (ins "ffma r, r, imm, r, signs" [ r 0; r 1; i 2; r 3; i 0 ])
      (ffma [ 4; 5; 1; 3 ]);
    keeps "the second that an immediate moved" [ 1 ]
      (ins "ffma r, r, r, imm, signs" [ r 0; r 1; r 3; i 2; i 0 ])
      (ffma [ 4; 5; 3; 1 ]);
    keeps "a sum's second by the third slot" [ 2 ]
      (signed "fadd r, r, r, signs" [ 0; 1; 2 ])
      (ffma [ 4; 5; 1; 2 ]);
    keeps "a sum's for a product" [ 0; 1 ]
      (sum [ 0; 1; 2; 4 ])
      (wide [ 6; 1; 2; 4 ]);
    keeps "a wide product's first alone" [ 0 ]
      (wide [ 6; 1; 2; 4 ])
      (sum [ 0; 1; 2; 8 ]);
    keeps "none of a wide product's for another" []
      (wide [ 6; 1; 2; 4 ])
      (wide [ 8; 1; 2; 4 ]);
    keeps "a half's first two" [ 0; 1 ]
      (half [ 0; 1; 2; 3 ])
      (half [ 4; 1; 2; 3 ]);
    keeps "none of a float32's for a half" []
      (ffma [ 0; 1; 2; 3 ])
      (half [ 4; 1; 2; 3 ]);
    keeps "none for a compare of halves" []
      (ffma [ 0; 1; 2; 3 ])
      (ins "hsetp2 p, r, r, cmp" [ p 0; r 1; r 2; i 1 ]);
    keeps "none for a float64" []
      (wide [ 6; 1; 3; 4 ])
      (ins "dadd r64, r64, r64, signs" [ r 8; r 2; r 4; i 0 ]);
    keeps "none for a tensor core" []
      (ffma [ 0; 1; 4; 3 ])
      (ins product [ r 8; r 2; r 4; rz ]);
    keeps "none of a product's for another word" []
      (of_matrices [ 8; 0; 4; zero ])
      (ffma [ 12; 0; 4; 3 ]);
    test "none across a label" (fun () ->
        let items =
          settle [ ffma [ 0; 1; 2; 3 ]; Mark 0; ffma [ 4; 1; 2; 3 ] ]
        in
        equal (list int) [] (List.hd (controls items)).kept);
  ]

(* Times *)

(* [touched] is what each instruction touches, all by the same registers. *)
let longest_is_last name need touched =
  test name (fun () ->
      let uses f = List.sort_uniq compare (List.concat_map f touched) in
      let reads = uses (fun t -> t.Settle.reads) in
      let writes = uses (fun t -> t.Settle.writes) in
      let covers dependence (unit, earlier) (unit', later) =
        if unit = unit' then
          match
            (need dependence earlier (Some later), need dependence earlier None)
          with
          | Settle.Cycles n, (Settle.Cycles all | Finished all)
          | Finished n, Finished all ->
              at_least int ~than:n all
          | Finished _, Cycles _ -> fail "only one is to be finished"
      in
      let each dependence earlier later =
        List.iter (fun u -> List.iter (covers dependence u) later) earlier
      in
      each Settle.Read_after_write writes reads;
      each Write_after_write writes writes;
      each Write_after_read reads writes)

let rows_touch =
  let arg { Word.kind; _ } =
    match kind with R _ | Rd _ -> r 0 | P | Pd -> p 0 | _ -> i 0
  in
  let of_row (row : row) = touches (Ins (row, List.map arg row.operands)) in
  List.map of_row (rows ())

let refuses name ?(registers = registers) items why =
  test name (fun () ->
      let is_why = function
        | Timing.Broken s -> String.includes ~affix:why s
        | _ -> false
      in
      raises_match is_why (fun () -> Timing.nvidia ~registers (assemble items)))

let refusals =
  let sum ?kept d = word ?kept (add (r d) (r 1)) in
  [
    refuses "a value read a cycle early"
      [ word ~cycles:3 (add (r 0) rz); word (add (r 1) (r 0)) ]
      "starts 3 cycles, not 4, after";
    refuses "a load read unwaited for"
      [ word ~cycles:15 (load (r 0)); word (add (r 1) (r 0)) ]
      "without waiting for";
    refuses "a counter waited for before it is up"
      [ word ~written:0 (load (r 0)); word ~waits:[ 0 ] (add (r 1) (r 0)) ]
      "without waiting for";
    refuses "a value read early by the next trip alone"
      (loop
         [
           word ~cycles:7 (add (r 1) (r 0));
           word (ins product [ r 0; r 8; r 12; rz ]);
         ])
      "not 16, after";
    refuses "a load read by the next trip alone"
      (loop [ word ~cycles:2 (add (r 1) (r 0)); word (load (r 0)) ])
      "without waiting for";
    refuses "a register past those stated" ~registers:4
      [ word (load (r 4)) ]
      "r4 is past 4 registers";
    refuses "a jump that takes a cycle"
      [ At 0; word (ins "bra label" [ Label 0 ]) ]
      "takes 1 cycles, less than 5";
    refuses "another thread in a delay of 12 cycles"
      (match word ~cycles:12 (add (r 0) rz) with
      | Word w -> [ Word { w with control = { w.control with yields = true } } ]
      | At _ -> [])
      "lets another thread run in 12 cycles";
    refuses "a source kept that the next word does not read"
      [ sum ~kept:[ 0 ] 2; word (add (r 3) (r 0)) ]
      "keeps a source that the next word does not take by slot 0";
    refuses "a source kept for a word that takes none"
      [
        sum ~kept:[ 0 ] 2;
        word (ins "hsetp2 p, r, r, cmp" [ p 0; r 1; r 0; i 1 ]);
      ]
      "keeps a source that the next word does not take by slot 0";
    refuses "a source kept that the word writes"
      [ word ~cycles:4 ~kept:[ 0 ] (add (r 1) (r 1)); sum 2 ]
      "keeps a source that the next word does not take by slot 0";
  ]

let () =
  exit
  @@ run "Nvidia's waits"
       [
         group "settled lists" settled;
         group "a word keeps for the next" keeping;
         group "what any later use may need is no less than one's"
           [
             longest_is_last "of tolk's instructions" need rows_touch;
             longest_is_last "of NVIDIA's compiler's" Ptxas.need
               Ptxas.all_touched;
           ];
         group "the checker refuses" refusals;
       ]
