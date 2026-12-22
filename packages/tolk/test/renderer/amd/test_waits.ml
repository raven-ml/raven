(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The waits of a settled list, by a checker that reads its text (Amd_waits).
   LLVM's kernels hold the checker to the rules, and lists drawn here hold the
   settled ones to it. *)

open Windtrap
open Tolk
open Amd

let is_broken l =
  match Amd_waits.check l with
  | () -> false
  | exception Amd_waits.Broken _ -> true

(* [l] with its [n]th instruction, for each that only waits. *)
let waits l =
  List.mapi (fun n i -> (n, i)) l
  |> List.filter (fun (_, i) -> Amd_waits.is_wait i)

(* LLVM's kernels *)

(* Each with its name. *)
let kernels =
  lazy
    (let add kernels line =
       match (kernels, String.starts_with ~prefix:"# " line) with
       | _, true -> (line, Buffer.create 4096) :: kernels
       | (_, text) :: _, false ->
           Buffer.add_string text (line ^ "\n");
           kernels
       | [], false -> failwith "kernels.txt: a line of no kernel"
     in
     In_channel.with_open_bin "kernels.txt" In_channel.input_all
     |> String.split_on_char '\n'
     |> List.filter (( <> ) "")
     |> List.fold_left add []
     |> List.rev_map (fun (name, b) ->
         (name, Amd_waits.read (Buffer.contents b))))

let settle_again l =
  let bare = Amd_waits.bare l in
  Amd_waits.settled bare (settle (Amd_waits.lines bare))

let llvm =
  [
    test "LLVM's waits are what the rules ask for, and no more" (fun () ->
        let spare (name, l) =
          Amd_waits.check l;
          let is_spare (n, _) = not (is_broken (Amd_waits.without l n)) in
          let text (_, i) = name ^ ": " ^ Amd_waits.text i in
          List.map text (List.filter is_spare (waits l))
        in
        let spare = List.concat_map spare (Lazy.force kernels) in
        List.iter print_endline spare;
        (* LLVM waits where a scalar is read by a vector instruction after it is
           written, and not before; and it waits for the stores of a group of
           one wave, whose barriers it drops. *)
        expect (output ())
        @@ __POS_OF__
             {|
          # hip_group_reduce: s_wait_dscnt 0x0
          # hip_group_reduce: s_wait_alu depctr_sa_sdst(0)
          # hip_group_reduce_upcasted: s_wait_dscnt 0x0
          # hip_group_reduce_upcasted: s_wait_alu depctr_sa_sdst(0)
          # hip_matmul: s_wait_dscnt 0x0
          # hip_matmul: s_wait_alu depctr_sa_sdst(0)
          # hip_sum: s_wait_dscnt 0x0
          |});
    (* LLVM never waits so, and what [settle] writes is no witness against a
       rule that the checker has wrong as it does. *)
    cases "a wait that is too short is refused" ~id:fst
      [
        ( "a scalar load that may end after the next",
          "s_load_b32 s4, s[0:1], 0\n\
           s_load_b32 s5, s[0:1], 0\n\
           s_wait_kmcnt 1\n\
           v_mov_b32_e32 v0, s4\n\
           s_endpgm" );
        ( "a load with one after it",
          "global_load_b32 v4, v[2:3], off, offset:0\n\
           global_load_b32 v5, v[2:3], off, offset:0\n\
           s_wait_loadcnt 2\n\
           v_mov_b32_e32 v0, v4\n\
           s_endpgm" );
        ( "a scalar that a scalar line wrote before a vector one did",
          "v_mov_b32_e32 v0, s4\n\
           s_mov_b32 s4, s0\n\
           v_cmp_eq_u32_e64 s4, v1, 0\n\
           s_wait_alu 0xf1ff\n\
           v_cndmask_b32_e64 v1, 0, 1, s4\n\
           s_endpgm" );
      ]
      (fun (_, text) -> equal bool true (is_broken (Amd_waits.read text)));
    test "settled again, each passes" (fun () ->
        List.iter
          (fun (_, l) -> Amd_waits.check (settle_again l))
          (Lazy.force kernels));
  ]

(* Drawn lists *)

let row name = List.find (fun (row : row) -> row.name = name) (rows ())
let s n = Register n
let v n = Register (vector n)
let ins name args = Listing.Ins (row name, args)
let labels = 3

(* Few registers, so that most instructions need another's. *)
let arg { Word.kind; _ } =
  let open Gen in
  let run make ~of_ count =
    let align = min count 4 in
    map (fun n -> make (n * align)) (int_range 0 ((of_ - count) / align))
  in
  let vectors count = map (fun n -> v n) (int_range 0 (max 0 (8 - count))) in
  let scalars count =
    let general = run s ~of_:(max 8 count) count in
    if count > 2 then general
    else frequency [ (4, general); (1, constant (s vcc)) ]
  in
  let constant_of n = constant (Immediate n) in
  match kind with
  | Vd count | Vsum count | V count | Factor count -> vectors count
  | Sd count | S count -> scalars count
  | Maskd | Mask -> scalars 1
  | Base -> scalars 2
  | Src count | Float_src count ->
      frequency [ (3, vectors count); (2, scalars count); (1, constant_of 1) ]
  | Ssrc count -> frequency [ (4, scalars count); (1, constant_of 1) ]
  | Target -> map (fun l -> Label l) (int_range 0 (labels - 1))
  | Literal _ | High_half | Displacement | Offset _ | Signed_factors | Count
  | Waited ->
      constant_of 1

(* A line of one of [parts], each as likely, that does more than wait. *)
let line_of parts =
  let open Gen in
  let line (row : row) =
    let add operand args =
      map (fun (x, args) -> x :: args) (pair (arg operand) args)
    in
    let args = List.fold_right add row.operands (constant []) in
    map (fun args -> Listing.Ins (row, args)) args
  in
  let of_part part =
    let is_drawn (row : row) = row.code.time = part && row.name <> "v_nop" in
    List.filter is_drawn (rows ()) |> List.map line |> one_of
  in
  one_of (List.map of_part parts)

let computing = [ Scalar; Vector; Product; Scalar_load; Load; Store; Shared ]
let ends = ins "s_endpgm" []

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
       (map
          (fun lines -> lines @ [ ends ])
          (list ~size:(int_range 1 40) (line_of (Jump :: Barrier :: computing))))
       (list ~size:(constant labels) (int_range 0 1000)))

let listing = Gen.with_pp (fun ppf l -> Format.pp_print_string ppf (print l))
let read lines = Amd_waits.read (print lines)

let goes_back lines =
  let placed = Hashtbl.create labels in
  let is_back = function
    | Listing.Mark l ->
        Hashtbl.add placed l ();
        false
    | Ins (_, [ Label l ]) -> Hashtbl.mem placed l
    | _ -> false
  in
  List.exists is_back lines

(* Vector lines that read the scalars drawn, after which a write of any is not
   safe to read, then at most one write of each: [settle] waits for each line
   that wrote a scalar, though a scalar line waits itself for the vector one
   that it writes over. *)
let hazardous lines =
  let read_by_vector n = ins "v_mov_b32_e32 v, src" [ v 8; s n ] in
  let before =
    List.map read_by_vector [ 0; 1; 2; 3; 4; 5; 6; 7; vcc; vcc + 1 ]
  in
  let written = Hashtbl.create 16 in
  let written_by (row : row) args =
    let scalars { Word.kind; _ } arg =
      match (kind, arg) with
      | Sd count, Register n -> List.init count (fun i -> n + i)
      | Maskd, Register n -> [ n ]
      | _ -> []
    in
    List.concat (List.map2 scalars row.operands args)
  in
  let is_first = function
    | Listing.Ins (row, args) ->
        let scalars = written_by row args in
        let is_first = not (List.exists (Hashtbl.mem written) scalars) in
        if is_first then
          List.iter (fun n -> Hashtbl.replace written n ()) scalars;
        is_first
    | Mark _ | Align _ | Data _ -> true
  in
  before @ List.filter is_first lines @ [ ends ]

(* [lines] settled, as lines. *)
let settle lines =
  let (Settled lines) = settle lines in
  lines

let drawn =
  [
    prop "a settled list gives each instruction what it waits for"
      (listing looping) (fun lines ->
        cover "a loop" (goes_back lines);
        cover "too soon as it is" (is_broken (read lines));
        Amd_waits.check (read (settle lines)));
    prop "each of its waits is needed"
      (listing
         (Gen.map hazardous
            (Gen.list ~size:(Gen.int_range 1 12) (line_of computing))))
      (fun lines ->
        let settled = read (settle lines) in
        Amd_waits.check settled;
        let waits = waits settled in
        cover "a wait" (waits <> []);
        List.iter
          (fun (n, _) ->
            let cut = Amd_waits.without settled n in
            if not (is_broken cut) then
              failf "passes without its instruction %d:\n%s" n
                (print (settle lines)))
          waits);
  ]

(* Rules, one by one *)

let load d = ins "global_load_b32 v, v64, offset" [ d; v 2; Immediate 0 ]
let store a = ins "global_store_b32 v64, v, offset" [ v 2; a; Immediate 0 ]
let shared d = ins "ds_load_b32 v, v, offset" [ d; v 2; Immediate 0 ]
let scalar_load d = ins "s_load_b32 s, s64, offset" [ d; s 0; Immediate 0 ]
let move d a = ins "v_mov_b32_e32 v, src" [ d; a ]
let scalar_move d a = ins "s_mov_b32 s, ssrc" [ d; a ]
let compare m a = ins "v_cmp_eq_u32_e64 mask, src, src" [ m; a; Immediate 0 ]

let select d m =
  ins "v_cndmask_b32_e64 v, src, src, mask" [ d; Immediate 0; Immediate 1; m ]

let product d a b c =
  ins "v_wmma_f16_16x16x16_f16 v128, v128, v128, v128" [ d; a; b; c ]

let jump l = ins "s_cbranch_scc1 label" [ Label l ]

(* [lines] break a rule as they are. Settled, they break none, and their text is
   printed. *)
let settled name lines =
  let settled = settle (lines @ [ ends ]) in
  equal ~msg:(name ^ ", as they are") bool true
    (is_broken (read (lines @ [ ends ])));
  Amd_waits.check (read settled);
  Printf.printf "%s:\n%s" name (print settled)

let rules =
  [
    test "a load is waited for by the count of those after it" (fun () ->
        settled "global"
          [ load (v 4); load (v 5); load (v 6); move (v 0) (v 4) ];
        settled "shared" [ shared (v 4); shared (v 5); move (v 0) (v 4) ];
        settled "scalar"
          [ scalar_load (s 4); scalar_load (s 5); move (v 0) (s 4) ];
        settled "half of an address"
          [
            scalar_load (s 5);
            ins "s_load_b32 s, s64, offset" [ s 6; s 4; Immediate 0 ];
          ];
        settled "written again" [ load (v 4); move (v 4) (v 0) ];
        settled "in a loop" [ Mark 0; move (v 0) (v 4); load (v 4); jump 0 ];
        expect (output ())
        @@ __POS_OF__
             {|
          global:
                  global_load_b32 v4, v[2:3], off, offset:0
                  global_load_b32 v5, v[2:3], off, offset:0
                  global_load_b32 v6, v[2:3], off, offset:0
                  s_wait_loadcnt 2
                  v_mov_b32_e32 v0, v4
                  s_endpgm
          shared:
                  ds_load_b32 v4, v2, offset:0
                  ds_load_b32 v5, v2, offset:0
                  s_wait_dscnt 1
                  v_mov_b32_e32 v0, v4
                  s_endpgm
          scalar:
                  s_load_b32 s4, s[0:1], 0
                  s_load_b32 s5, s[0:1], 0
                  s_wait_kmcnt 0
                  v_mov_b32_e32 v0, s4
                  s_endpgm
          half of an address:
                  s_load_b32 s5, s[0:1], 0
                  s_wait_kmcnt 0
                  s_load_b32 s6, s[4:5], 0
                  s_endpgm
          written again:
                  global_load_b32 v4, v[2:3], off, offset:0
                  s_wait_loadcnt 0
                  v_mov_b32_e32 v4, v0
                  s_endpgm
          in a loop:
          .L0:
                  v_mov_b32_e32 v0, v4
                  global_load_b32 v4, v[2:3], off, offset:0
                  s_wait_loadcnt 0
                  s_cbranch_scc1 .L0
                  s_endpgm
          |});
    test "a scalar written after a vector line read it, or its neighbour"
      (fun () ->
        let before = move (v 0) (s 4) in
        settled "by a scalar line, for a vector line"
          [ before; scalar_move (s 4) (s 0); move (v 1) (s 4) ];
        settled "for a scalar line"
          [ before; scalar_move (s 4) (s 0); scalar_move (s 6) (s 4) ];
        settled "its neighbour"
          [ before; scalar_move (s 5) (s 0); move (v 1) (s 5) ];
        settled "by a vector line"
          [ before; compare (s 4) (v 1); select (v 1) (s 4) ];
        settled "in vcc"
          [ move (v 0) (s vcc); compare (s vcc) (v 1); select (v 1) (s vcc) ];
        settled "read round a loop"
          [
            scalar_move (s 4) (s 0);
            Mark 0;
            move (v 0) (s 4);
            scalar_move (s 4) (s 1);
            jump 0;
          ];
        expect (output ())
        @@ __POS_OF__
             {|
          by a scalar line, for a vector line:
                  v_mov_b32_e32 v0, s4
                  s_mov_b32 s4, s0
                  s_wait_alu 0xfffe
                  v_mov_b32_e32 v1, s4
                  s_endpgm
          for a scalar line:
                  v_mov_b32_e32 v0, s4
                  s_mov_b32 s4, s0
                  s_wait_alu 0xfffe
                  s_mov_b32 s6, s4
                  s_endpgm
          its neighbour:
                  v_mov_b32_e32 v0, s4
                  s_mov_b32 s5, s0
                  s_wait_alu 0xfffe
                  v_mov_b32_e32 v1, s5
                  s_endpgm
          by a vector line:
                  v_mov_b32_e32 v0, s4
                  v_cmp_eq_u32_e64 s4, v1, 0
                  s_wait_alu 0xf1ff
                  v_cndmask_b32_e64 v1, 0, 1, s4
                  s_endpgm
          in vcc:
                  v_mov_b32_e32 v0, vcc_lo
                  v_cmp_eq_u32_e64 vcc_lo, v1, 0
                  s_wait_alu 0xfffd
                  v_cndmask_b32_e64 v1, 0, 1, vcc_lo
                  s_endpgm
          read round a loop:
                  s_mov_b32 s4, s0
                  s_wait_alu 0xfffe
          .L0:
                  v_mov_b32_e32 v0, s4
                  s_mov_b32 s4, s1
                  s_wait_alu 0xfffe
                  s_cbranch_scc1 .L0
                  s_endpgm
          |});
    test "a scalar that no vector line reads needs no wait" (fun () ->
        let lines =
          [
            compare (s 4) (v 1);
            scalar_move (s 6) (s 4);
            scalar_move (s 8) (s 6);
            scalar_move (s exec) (s 8);
            move (v 0) (v 1);
            ends;
          ]
        in
        equal string (print lines) (print (settle lines)));
    test "a product whose factor is the last one's sum" (fun () ->
        let first = product (v 0) (v 4) (v 8) (v 12) in
        let after a b c = [ first; product (v 16) a b c ] in
        settled "the first" (after (v 2) (v 8) (v 12));
        settled "the second" (after (v 8) (v 0) (v 12));
        let is_fine name lines =
          let lines = lines @ [ ends ] in
          equal ~msg:name string (print lines) (print (settle lines))
        in
        is_fine "a sum it adds to" (after (v 4) (v 8) (v 0));
        is_fine "after another vector line"
          [ first; move (v 20) (v 4); product (v 16) (v 0) (v 8) (v 12) ];
        expect (output ())
        @@ __POS_OF__
             {|
          the first:
                  v_wmma_f16_16x16x16_f16 v[0:3], v[4:7], v[8:11], v[12:15]
                  v_nop
                  v_wmma_f16_16x16x16_f16 v[16:19], v[2:5], v[8:11], v[12:15]
                  s_endpgm
          the second:
                  v_wmma_f16_16x16x16_f16 v[0:3], v[4:7], v[8:11], v[12:15]
                  v_nop
                  v_wmma_f16_16x16x16_f16 v[16:19], v[8:11], v[0:3], v[12:15]
                  s_endpgm
          |});
    test "a barrier waits for every access before it" (fun () ->
        let barrier =
          [ ins "s_barrier_signal -1" []; ins "s_barrier_wait -1" [] ]
        in
        settled "a store" (store (v 0) :: barrier);
        settled "a load" ([ load (v 4) ] @ barrier @ [ move (v 0) (v 4) ]);
        expect (output ())
        @@ __POS_OF__
             {|
          a store:
                  global_store_b32 v[2:3], v0, off, offset:0
                  s_wait_loadcnt 0
                  s_wait_storecnt 0
                  s_wait_dscnt 0
                  s_barrier_signal -1
                  s_barrier_wait -1
                  s_endpgm
          a load:
                  global_load_b32 v4, v[2:3], off, offset:0
                  s_wait_loadcnt 0
                  s_wait_storecnt 0
                  s_wait_dscnt 0
                  s_barrier_signal -1
                  s_barrier_wait -1
                  v_mov_b32_e32 v0, v4
                  s_endpgm
          |});
    test "a wait leaves no more than its counter holds" (fun () ->
        let loads = List.init 70 (fun n -> load (v (5 + n))) in
        let settled = settle ((load (v 4) :: loads) @ [ move (v 0) (v 4) ]) in
        let last_wait =
          List.rev settled
          |> List.find_map (function
            | Listing.Ins ((row : row), [ Immediate n ])
              when row.code.time = Wait ->
                Some n
            | _ -> None)
        in
        equal (option int) (Some 62) last_wait);
    test "a list that waits is not settled again" (fun () ->
        let settled = settle [ load (v 4); move (v 0) (v 4); ends ] in
        raises_match (Exn.invalid_arg ~sub:"s_wait_loadcnt") (fun () ->
            settle settled));
  ]

let () =
  exit
  @@ run "Amd's waits"
       [ group "LLVM" llvm; group "drawn" drawn; group "rules" rules ]
