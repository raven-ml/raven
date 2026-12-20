(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Allocation: a list's allocation holds, and fails once altered. *)

open Windtrap
open Tolk

let i32 n = Ops.int ~dtype:Int32 n
let machine general = { Toy.general; vector = 1 }

(* A register set before a loop and in it, five values computed from an argument
   alive across the loop, and a selection on flags after it. *)
let lines machine =
  let buf = Shape.placeholder ~slot:(-1) ~addrspace:Reg [ 1 ] Dtype.Int32 in
  let argument = Isa.reg 0 in
  let constants = List.init 5 (fun i -> Toy.imm (i32 (i + 1))) in
  let values = List.map (fun c -> Toy.ins argument "MAX" [ c ]) constants in
  let start = Toy.set machine buf (List.hd values) in
  let range = Ops.range ~dtype:Int32 (Int 2) [ 0 ] in
  let set = Toy.set machine buf range in
  let add (last, sums) x =
    let sum = Toy.ins last "MAX" [ x ] in
    (sum, sum :: sums)
  in
  let total, sums = List.fold_left add (buf, []) values in
  let flags = Toy.cmp total (List.hd values) in
  argument
  :: List.concat_map (fun (c, x) -> [ c; x ]) (List.combine constants values)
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
  | Some "fill", [ s ] -> [ Allocation.Fill (Slot (slot s), Isa.rdef u) ]
  | Some "spill", [ r; s ] -> [ Spill (slot s, Isa.rdef r) ]
  | _ -> []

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
             let argument = Isa.reg 0 and first = Isa.reg 1 in
             let x = Ops.ins ~regs:[ reg (-1) ] first "ADD" [ first ] in
             let sum = Ops.ins ~regs:[ reg (-2) ] argument "ADD" [ x ] in
             let allocate lines =
               let isa = Toy.isa (machine 4) in
               (lines, Regalloc.allocate isa (Isa.linear_ctx lines) lines)
             in
             let before, after = allocate [ first; argument; x; sum ] in
             check before after;
             let before, after = allocate [ first; x; argument; sum ] in
             broken ~sub:"before its own line" before after);
         test "one instruction is a sum with either operand in memory"
           (fun () ->
             let isa = Toy.isa (machine 4) in
             let choices = Toy.general (machine 4) in
             let argument = Isa.reg 0 and held = List.nth choices in
             let ins reg u name srcs = Ops.ins ~regs:[ reg ] u name srcs in
             let values reg_a reg_b =
               ( ins reg_a argument "ADD" [ argument ],
                 ins reg_b argument "MUL" [ argument ] )
             in
             let reg k = Isa.vreg (-k) Int32 choices in
             let a, b = values (reg 1) (reg 2) in
             let before =
               [ argument; a; b; ins (reg 3) a "ADD" [ b ] ]
               @ [ ins (reg 4) b "ADD" [ a ] ]
             in
             let a, b = values (held 1) (held 2) in
             let sum = ins (held 3) b "ADD@" [ i32 0 ] in
             let after = [ argument; a; isa.spill 0 (held 1); b; sum; sum ] in
             let form a b k =
               Allocation.From_memory (Slot 0, ins (held 3) a "ADD" [ b ], k)
             in
             let filled = isa.fill 0 (held 0) in
             let move u =
               if u == sum then [ form b filled 1; form filled b 0 ] else move u
             in
             Allocation.check isa ~move before after;
             let wrong u = if u == sum then [ form a filled 1 ] else move u in
             raises_match
               (function Allocation.Broken _ -> true | _ -> false)
               (fun () -> Allocation.check isa ~move:wrong before after));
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
