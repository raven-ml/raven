(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Allocation: a list's allocation holds, and fails once altered. *)

open Windtrap
open Tolk

let i32 n = Ops.int ~dtype:Int32 n
let machine general = { Toy.general; vector = 1 }

(* A register set before a loop and in it, five values alive across the loop,
   and a selection on flags after it. *)
let lines machine =
  let buf = Shape.placeholder ~slot:(-1) ~addrspace:Reg [ 1 ] Dtype.Int32 in
  let values = List.init 5 (fun i -> Toy.imm (i32 (i + 1))) in
  let start = Toy.set machine buf (List.hd values) in
  let range = Ops.range ~dtype:Int32 (Int 2) [ 0 ] in
  let set = Toy.set machine buf range in
  let add (last, sums) x =
    let sum = Toy.ins last "ADD" [ x ] in
    (sum, sum :: sums)
  in
  let total, sums = List.fold_left add (buf, []) values in
  let flags = Toy.cmp total (List.hd values) in
  values
  @ [ buf; start; range; set; Ops.end_ (Ops.v Op.Noop) [ range ] ]
  @ List.rev sums
  @ [ flags; Toy.select total (List.hd values) flags ]

(* The list ready for [general] registers, and its allocation. *)
let allocated general =
  let machine = machine general in
  let isa = Toy.isa machine and lines = lines machine in
  let ctx = Isa.linear_ctx lines in
  let before = Codegen.line_rewrite lines isa.pre_regalloc_matcher ctx in
  (before, Regalloc.allocate isa ctx before)

let is_named name u = Isa.code u = Some name

let move u =
  let slot s =
    match Ops.value s with
    | `Int n -> Bigint.to_int n
    | _ -> invalid_arg "a slot is no integer"
  in
  match (Isa.code u, Ops.src_without_body u) with
  | Some "fill", [ s ] -> Some (Allocation.Fill (slot s, Isa.rdef u))
  | Some "spill", [ r; s ] -> Some (Spill (slot s, Isa.rdef r))
  | _ -> None

let check = Allocation.check (Toy.isa (machine 4)) ~move

let broken ~sub before after =
  raises_match
    (function
      | Allocation.Broken s ->
          contains ~sub s;
          true
      | _ -> false)
    (fun () -> check before after)

(* [lines] without each one, in turn, that [is_one]. *)
let without_each is_one lines =
  List.filteri (fun _ u -> is_one u) lines
  |> List.map (fun u -> List.filter (fun u' -> u' != u) lines)

let dropped name ~sub =
  test
    ("a " ^ name ^ " dropped is found")
    (fun () ->
      let before, after = allocated 4 in
      let altered = without_each (is_named name) after in
      greater int ~msg:"altered lists" ~than:0 (List.length altered);
      List.iter (broken ~sub before) altered)

(* [u] before each of [lines] that [is_one]. *)
let insert u is_one =
  List.concat_map (fun u' -> if is_one u' then [ u; u' ] else [ u' ])

let () =
  exit
    (run "Allocation"
       [
         test "an allocation holds" (fun () ->
             let before, after = allocated 4 in
             greater int ~msg:"spills" ~than:0
               (List.length (List.filter (is_named "spill") after));
             check before after);
         dropped "fill" ~sub:"which is not there";
         test "an eviction where a register is free is found" (fun () ->
             let before, _ = allocated 12 and _, after = allocated 4 in
             broken ~sub:"is free" before after);
         test "an argument's register written before its line is found"
           (fun () ->
             let reg slot = Isa.vreg slot Int32 (Toy.general (machine 4)) in
             let argument = Isa.reg 0 in
             let x = Ops.ins ~regs:[ reg (-1) ] (i32 5) "imm" [] in
             let sum = Ops.ins ~regs:[ reg (-2) ] argument "ADD" [ x ] in
             let allocate lines =
               let isa = Toy.isa (machine 4) in
               (lines, Regalloc.allocate isa (Isa.linear_ctx lines) lines)
             in
             let before, after = allocate [ argument; x; sum ] in
             check before after;
             let before, after = allocate [ x; argument; sum ] in
             broken ~sub:"before its own line" before after);
         test "a register that is none of the choices is found" (fun () ->
             let before, _ = allocated 4 and _, after = allocated 12 in
             broken ~sub:"not of its choices" before after);
         test "an instruction between a compare and its reader is found"
           (fun () ->
             let before, after = allocated 4 in
             let other = Ops.ins ~dtype:Void (i32 0) "nop" [] in
             let insert = insert other (is_named "sel") in
             broken ~sub:"flags" (insert before) (insert after));
       ])
