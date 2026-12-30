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
  let add (last, sums) x =
    let sum = Toy.ins last "MAX" [ x ] in
    (sum, sum :: sums)
  in
  let total, sums = List.fold_left add (buf, []) values in
  let flags = Toy.cmp total (List.hd values) in
  argument
  :: List.concat_map (fun (c, x) -> [ c; x ]) (List.combine constants values)
  @ [ buf; start ]
  @ Toy.counted machine ~id:(-2) 2 (fun i -> [ Toy.set machine buf i ])
  @ List.rev sums
  @ [ flags; Toy.select total (List.hd values) flags ]

(* The list ready for [general] registers, and its allocation. *)
let allocated general =
  let machine = machine general in
  let isa = Toy.isa machine and lines = lines machine in
  let ctx = Isa.linear_ctx lines in
  let before = Codegen.line_rewrite lines (Isa.before_allocation isa) ctx in
  (before, Regalloc.allocate ~threads:1 isa ctx before)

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

let check =
  Allocation.check ~sets_flags:Toy.sets_flags (Toy.isa (machine 4)) ~move

let broken_by check ~sub before after =
  raises_match
    (function
      | Allocation.Broken s ->
          contains ~sub s;
          true
      | _ -> false)
    (fun () -> check before after)

let broken = broken_by check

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

(* A machine of eight units, [names] of the registers of a list on it, and the
   registers they are given. *)
let eight = machine 8
let units = Toy.general eight
let pairs = Toy.aligned 2 units
let name ?(among = units) k = Isa.vreg (-1 - k) Dtype.Int32 among

let ins ?lanes ?dtype reg name u srcs =
  Toy.ins ?lanes ?dtype ~regs:[ reg ] u name srcs

let set reg k = Ops.ins ~regs:[ reg ] (i32 k) "imm" []
let store u = Ops.ins ~dtype:Void u "use" []

(* [x] is written before a branch and in it, by the second and third results.
   Threads that part there also name where they meet. *)
let branch ~meets before after =
  let c = set (Isa.reg 7) 1 and x = set before 3 in
  let place = Ops.v Op.Noop in
  let jump = Ops.ins ~dtype:Void place "jz" [ c ] in
  let meeting = Ops.v Op.Noop ~src:[ place ] in
  let entry = Ops.ins ~dtype:Void meeting "enter" [] in
  let entered = if meets then [ entry ] else [] in
  let named = if meets then [ entry; meeting ] else [] in
  let branch = Ops.v Op.If ~src:(place :: named) in
  let x' = set after 4 in
  let lines =
    [ c; x; jump ] @ entered @ [ branch; x' ]
    @ [ Ops.v Op.Endif ~src:[ branch ]; store after ]
  in
  (lines, x, x')

let on_eight = Allocation.check ~sets_flags:Toy.sets_flags (Toy.isa eight) ~move
let fill_of k p = (Toy.isa eight).fill k p
let spill_of k p = (Toy.isa eight).spill k p
let fill k r = fill_of k (Isa.reg r)
let spill k r = spill_of k (Isa.reg r)
let broken_on_eight = broken_by on_eight

(* [a] and [b] fill the two places that [c] may take, each of [lanes] units.
   After the line that makes [c], [a] is read [soon] lines on and [b] [late], or
   where [looped] the next trip reads [b]. The list before allocation, and after
   it where the value numbered [leaves], [a]'s or [b]'s, leaves for [c]. *)
let crowded ~looped ~lanes ~soon ~late leaves =
  let argument = Isa.reg 0 and range = Ops.range (Int 2) [ 0 ] in
  let place k = lanes * (k + 1) in
  let lines reg moved =
    let value k = Ops.ins ~regs:[ reg k ] argument "ADD" [ i32 k ] in
    let a = value 0 and b = value 1 and c = value 2 in
    let last = if looped then Ops.ins ~dtype:Void range "jne" [] else store b in
    let line k =
      if k = 1 then [ store c ]
      else if k = soon then moved fill 0 @ [ store a ]
      else if k = late then moved fill 1 @ [ last ]
      else [ store (Ops.after argument [ Ops.int k ]) ]
    in
    (argument :: a :: moved spill 0)
    @ (b :: moved spill 1)
    @ (if looped then [ range; store b ] else [])
    @ (c :: List.concat_map line (List.init late succ))
  in
  let among = List.take 2 (List.drop 1 (Toy.aligned lanes units)) in
  let given k = Isa.reg ~units:lanes (place (if k = 2 then leaves else k)) in
  let moved move k =
    if k = leaves then List.init lanes (fun j -> move j (place k + j)) else []
  in
  (lines (name ~among) (fun _ _ -> []), lines given moved)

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
         test "a line that is gone is found" (fun () ->
             let before = [ set (name 0) 3; store (name 0) ] in
             let after = [ set (Isa.reg 0) 3; Ops.v Op.Noop ] in
             broken_on_eight ~sub:"line 1 is gone" before after);
         test "an eviction where a register is free is found" (fun () ->
             let before, _ = allocated 12 and _, after = allocated 4 in
             broken ~sub:"is free" before after);
         cases "one wanted more than twice as late is the better to evict"
           ~id:(fun (looped, lanes) ->
             Printf.sprintf "%d units%s" lanes
               (if looped then ", a trip" else ""))
           [ (false, 1); (false, 2); (true, 1); (true, 2) ]
           (fun (looped, lanes) ->
             let check check ~late leaves =
               let before, after =
                 crowded ~looped ~lanes ~soon:3 ~late leaves
               in
               check before after
             in
             List.iter (check on_eight ~late:6) [ 0; 1 ];
             check on_eight ~late:7 1;
             check
               (broken_on_eight ~sub:"wanted more than twice as late")
               ~late:7 0);
         test "a copy left between registers that are one is found" (fun () ->
             let s = set (name 0) 3 in
             let d = Isa.copy ~reg:(name 1) s in
             let before = [ s; d; store d ] in
             let s = set (Isa.reg 0) 3 in
             on_eight before [ s; Ops.v Op.Noop; store s ];
             let d = Isa.copy ~reg:(Isa.reg 1) s in
             broken_on_eight ~sub:"which could be one with it" before
               [ s; d; store d ]);
         test "a group's threads have the registers it leaves them" (fun () ->
             let files general = (Toy.isa (machine general)).files 1 in
             let isa = Toy.isa (machine 12) in
             let isa =
               { isa with files = (fun n -> files (if n = 1 then 12 else 4)) }
             in
             let check =
               Allocation.check ~threads:2 ~sets_flags:Toy.sets_flags isa ~move
             in
             let before, whole = allocated 12 and _, after = allocated 4 in
             check before after;
             broken_by check ~sub:"not of its choices" before whole;
             let fill_twice u =
               match move u with
               | [ Fill (Slot s, _) ] -> [ u; isa.fill s (Isa.reg 11) ]
               | _ -> [ u ]
             in
             broken_by check ~sub:"leaves no thread" before
               (List.concat_map fill_twice after));
         test "an argument's register written before its line is found"
           (fun () ->
             let reg slot = Isa.vreg slot Int32 in
             let argument = Isa.reg 0 and first = Isa.reg 1 in
             let x choices =
               Ops.ins ~regs:[ reg (-1) choices ] first "ADD" [ first ]
             and sum x =
               let regs = [ reg (-2) (Toy.general (machine 4)) ] in
               Ops.ins ~regs argument "ADD" [ x ]
             in
             let allocate lines =
               let isa = Toy.isa (machine 4) in
               let ctx = Isa.linear_ctx lines in
               (lines, Regalloc.allocate ~threads:1 isa ctx lines)
             in
             let late = x (Toy.general (machine 4)) in
             let before, after = allocate [ first; argument; late; sum late ] in
             check before after;
             (* It may take the argument's register alone. *)
             let early = x [ argument ] in
             let before, after =
               allocate [ first; early; argument; sum early ]
             in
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
             Allocation.check ~sets_flags:Toy.sets_flags isa ~move before after;
             let wrong u = if u == sum then [ form a filled 1 ] else move u in
             raises_match
               (function Allocation.Broken _ -> true | _ -> false)
               (fun () ->
                 Allocation.check ~sets_flags:Toy.sets_flags isa ~move:wrong
                   before after));
         test "a run over its first operand is found over another" (fun () ->
             let lines ~a ~b ~r =
               let a = set a 3 and b = set b 4 in
               let r = ins ~lanes:2 r "SUB" a [ b ] in
               [ a; b; r; store r ]
             in
             let before =
               lines ~a:(name ~among:pairs 0) ~b:(name ~among:pairs 1)
                 ~r:(name ~among:pairs 2)
             in
             let after r =
               lines ~a:(Isa.reg ~units:2 0) ~b:(Isa.reg ~units:2 2)
                 ~r:(Isa.reg ~units:2 r)
             in
             on_eight before (after 0);
             on_eight before (after 4);
             broken_on_eight ~sub:"writes over an operand" before (after 2));
         test "a unit is read of a physical run that a line writes" (fun () ->
             let lines k =
               let pair = Isa.reg ~units:2 4 in
               let x = set pair 3 in
               [ x; store (Isa.part x k) ]
             in
             on_eight (lines 1) (lines 1);
             broken_on_eight ~sub:"which is not there" (lines 1) (lines 0));
         test "a run evicted where another is free is found" (fun () ->
             let lines ~a ~b =
               let a = set a 3 in
               let b = set b 4 in
               (a, b)
             in
             let a, b =
               lines ~a:(name ~among:pairs 0) ~b:(name ~among:pairs 1)
             in
             let before = [ a; b; store b; store a ] in
             let after r =
               let a, b =
                 lines ~a:(Isa.reg ~units:2 0) ~b:(Isa.reg ~units:2 r)
               in
               let kept = [ a; spill 0 0; spill 1 1; b; store b ] in
               kept @ [ fill 0 0; fill 1 1; store (Isa.reg ~units:2 0) ]
             in
             let a', b' =
               lines ~a:(Isa.reg ~units:2 0) ~b:(Isa.reg ~units:2 2)
             in
             on_eight before [ a'; b'; store b'; store a' ];
             broken_on_eight ~sub:"is free" before (after 0));
         test "a fill that stands early is judged with those of its reader"
           (fun () ->
             (* Four values on three registers: the first is filled where the
                last was, which moves to where the second was. [d] is still to
                be read where [e] is filled. *)
             let nop = Ops.ins ~dtype:Void (i32 0) "nop" [] in
             let read_all a b e = Ops.ins ~dtype:Void a "use" [ b; e ] in
             let values reg = List.init 7 (fun k -> set (reg k) (k + 1)) in
             let before =
               let three = List.take 3 units in
               let two = List.take 2 (List.drop 3 units) in
               let among k = if k < 4 then three else two in
               match values (fun k -> name ~among:(among k) k) with
               | [ a; c; h; b; e; g; d ] ->
                   [ a; c; h; b; e; g; d; store c; store h; store g; nop ]
                   @ [ read_all a b e; store d ]
               | _ -> assert false
             in
             let after r =
               let reg k = Isa.reg (List.nth [ 0; 1; 2; 0; 3; 4; 3 ] k) in
               match values reg with
               | [ a; c; h; b; e; g; d ] ->
                   [ a; spill 0 0; c; h; b; spill 1 0 ]
                   @ [ e; spill 2 3; g; d; spill 3 3 ]
                   @ [ store c; store h; store g; fill 0 0; nop ]
                   @ [ fill 1 1; fill 2 r ]
                   @ [ read_all (Isa.reg 0) (Isa.reg 1) (Isa.reg r) ]
                   @ [ fill 3 3; store (Isa.reg 3) ]
               | _ -> assert false
             in
             on_eight before (after 4);
             broken_on_eight ~sub:"evicts what register 3 holds, and 4 is free"
               before (after 3));
         test "a register that a skipped branch leaves elsewhere is found"
           (fun () ->
             let lines ~meets before after =
               let lines, _, _ = branch ~meets before after in
               lines
             in
             let check meets =
               let before = lines ~meets (name 0) (name 0) in
               on_eight before (lines ~meets (Isa.reg 1) (Isa.reg 1));
               broken_on_eight ~sub:"which is not there" before
                 (lines ~meets (Isa.reg 1) (Isa.reg 2))
             in
             List.iter check [ false; true ]);
         test "a line for all threads is found where threads part" (fun () ->
             let check ~meets line =
               let before, x, x' = branch ~meets (name 0) (name 0) in
               let after, _, _ = branch ~meets (Isa.reg 1) (Isa.reg 1) in
               let together = ( == ) (line x x') in
               Allocation.check ~together ~sets_flags:Toy.sets_flags
                 (Toy.isa eight) ~move before after
             in
             check ~meets:true (fun x _ -> x);
             check ~meets:false (fun _ x' -> x');
             raises_match
               (function
                 | Allocation.Broken s ->
                     contains ~sub:"is for all threads" s;
                     true
                 | _ -> false)
               (fun () -> check ~meets:true (fun _ x' -> x')));
         test "a register that is none of the choices is found" (fun () ->
             let before, _ = allocated 4 and _, after = allocated 12 in
             broken ~sub:"not of its choices" before after);
         test "an instruction between a compare and its reader is found"
           (fun () ->
             let before, after = allocated 4 in
             let other = Ops.ins ~dtype:Void (i32 0) "nop" [] in
             let insert = insert other (is_named "sel") in
             broken ~sub:"flags" (insert before) (insert after));
         test "a store listed in its place and as a compare is found" (fun () ->
             let lines x ~times =
               let stored = store x in
               let last = Ops.ins ~dtype:Void x "use" [ stored ] in
               (x :: List.init times (Fun.const stored)) @ [ last ]
             in
             let check times =
               on_eight
                 (lines (set (name 0) 3) ~times)
                 (lines (set (Isa.reg 0) 3) ~times)
             in
             check 1;
             raises_match
               (function
                 | Allocation.Broken s ->
                     contains ~sub:"in its place and as a compare" s;
                     true
                 | _ -> false)
               (fun () -> check 2));
         test "a constant that sets flags before their reader is found"
           (fun () ->
             let k = set (name 0) 3 and x = set (name 1) 4 in
             let lines ~filled r x =
               let flags = Ops.ins ~dtype:Void x "cmp" [ x ] in
               let k = if filled then set (Isa.reg 0) 3 else k in
               let read = Ops.ins ~regs:[ r ] x "sel" [ k; flags ] in
               [ x; flags ]
               @ (if filled then [ k ] else [])
               @ [ read; store read ]
             in
             let before = k :: lines ~filled:false (name 2) x in
             let after =
               Ops.v Op.Noop
               :: lines ~filled:true (Isa.reg 2) (set (Isa.reg 1) 4)
             in
             on_eight before after;
             raises_match
               (function
                 | Allocation.Broken s ->
                     contains ~sub:"sets flags" s;
                     true
                 | _ -> false)
               (fun () ->
                 Allocation.check ~sets_flags:(is_named "imm") (Toy.isa eight)
                   ~move before after));
       ])
