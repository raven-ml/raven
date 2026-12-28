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

(* [n] lines that read [u], each its own. *)
let reads_of u n = List.init n (fun k -> store (Ops.after u [ Ops.int k ]))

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

(* A loop whose values share three registers, the first named by 0. That one
   leaves for the frame early in each trip. Later [x] leaves, where [other] is
   wanted a line after it and [between] more, and the register named by [result]
   is then written over [x]. *)
let over_one_that_left ?(between = 0) ~result () =
  let name = name ~among:(List.take 3 (List.drop 1 units)) in
  let body i =
    let value k =
      let c = Toy.imm (i32 (k + 1)) in
      (c, ins (name k) "MAX" i [ c ])
    in
    let line (c, x) = [ c; x ] in
    let other = value 1 and first = value 0 in
    let a = value 2 and b = value 3 in
    let x = value 4 and c = value 5 and d = value 6 in
    let one = Toy.imm (i32 1) in
    let last = ins (name result) "SUB" (snd x) [ one ] in
    let read = List.map (fun (_, x) -> store x) in
    List.concat_map line [ other; first; a; b ]
    @ read [ a; b; other; first ]
    @ List.concat_map line [ x; c; d ]
    @ read [ c; d ]
    @ [ one; last ] @ reads_of i between @ read [ other ]
    @ [ store last ]
  in
  let lines = Toy.counted eight ~id:(-50) 2 body in
  let ready = Isa.before_allocation (Toy.isa eight) in
  Codegen.line_rewrite lines ready (Isa.linear_ctx lines)

(* That loop's allocation, with [between] reads of its count in the register
   that holds it, where [first] and [x] are one. *)
let allocated_over ?(between = 0) () =
  let before = over_one_that_left ~result:0 () in
  let ctx = Isa.linear_ctx before in
  let after = Regalloc.allocate ~threads:1 (Toy.isa eight) ctx before in
  let count = Isa.rdef (List.find (is_named "ADD") after) in
  let line u =
    if is_named "SUB" u then u :: reads_of count between else [ u ]
  in
  List.concat_map line after

(* The body of a loop [i] counts, whose values share three registers. [x] is
   written before a branch, where [p] and [q] leave it the first register, and
   again in it, where it takes another, as [other] must have the first. So past
   the branch [x] is in none. The sum [y] reads [x] from its slot and is one
   with it. [d] and [e] then need two registers, and [y] leaves for one: [other]
   is wanted later, and [y], stored since the loop began, costs no store. *)
let over_one_parted i =
  let three = List.take 3 (List.drop 1 units) in
  let value ?(among = three) ?as_ k =
    let c = Toy.imm (i32 (k + 1)) in
    (c, ins (name ~among (Option.value as_ ~default:k)) "MAX" i [ c ])
  in
  let line (c, x) = [ c; x ] and read (_, x) = store x in
  let x = value 0 and x' = value ~as_:0 1 in
  let p = value ~among:(List.drop 1 three) 2 in
  let q = value ~among:(List.drop 1 three) 3 in
  let start = Ops.range ~dtype:Int32 (Int 1) [ 0 ] in
  let place = Ops.v Op.Noop ~arg:(Ops.arg start) in
  let jump = Ops.ins ~dtype:Void place "jz" [ i ] in
  let start = Ops.replace start ~src:[ jump ] in
  let other = value ~among:(List.take 1 three) 4 in
  let a = value 5 and b = value 6 and d = value 7 and e = value 8 in
  let y = ins (name ~among:three 9) "ADD" (snd a) [ snd x' ] in
  List.concat_map line [ p; q; x ]
  @ [ read p; read q; read x; start ]
  @ line x'
  @ [ Ops.end_ (Ops.v Op.Noop) [ start ] ]
  @ List.concat_map line [ other; a; b ]
  @ [ y; read b ]
  @ List.concat_map line [ d; e ]
  @ [ read d; read e; store y; read other ]

(* [after] with the second store in a slot, and the second fill, of slot [k]. *)
let second_in k after =
  let second name = List.nth (List.filter (is_named name) after) 1 in
  let store = second "spill" and load = second "fill" in
  let moved u =
    if u == store then spill_of k (Isa.rdef (List.hd (Ops.src_without_body u)))
    else if u == load then fill_of k (Isa.rdef u)
    else u
  in
  List.map moved after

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
         test "a value whose register left in the loop costs no store again"
           (fun () ->
             let after = allocated_over () in
             on_eight (over_one_that_left ~result:0 ()) after;
             broken_on_eight ~sub:"no dearer to evict"
               (over_one_that_left ~result:7 ())
               (second_in 100 after));
         test "a value that a branch parts has left its register" (fun () ->
             let lines = Toy.counted eight ~id:(-50) 2 over_one_parted in
             let isa = Toy.isa eight and sets_flags = Toy.sets_flags in
             ignore (Allocation.allocate ~sets_flags isa lines));
         test "one wanted more than twice as late is the better to evict"
           (fun () ->
             broken_on_eight ~sub:"no dearer to evict"
               (over_one_that_left ~between:40 ~result:0 ())
               (allocated_over ~between:40 ()));
         test "a copy left between registers that are one is found" (fun () ->
             let s = set (name 0) 3 in
             let d = Isa.copy ~reg:(name 1) s in
             let before = [ s; d; store d ] in
             let s = set (Isa.reg 0) 3 in
             on_eight before [ s; Ops.v Op.Noop; store s ];
             let d = Isa.copy ~reg:(Isa.reg 1) s in
             broken_on_eight ~sub:"which could be one with it" before
               [ s; d; store d ]);
         test "a slot is of one register" (fun () ->
             let after = allocated_over () in
             broken_on_eight ~sub:"which is not one with it"
               (over_one_that_left ~result:7 ())
               after;
             broken_on_eight ~sub:"in another slot"
               (over_one_that_left ~result:0 ())
               (second_in 100 after));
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
