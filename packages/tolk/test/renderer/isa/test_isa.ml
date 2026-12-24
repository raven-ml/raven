(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Isa: the registers and instructions every instruction set
   shares, and the kernels it readies, run in a toy one. *)

open Windtrap
open Tolk
module O = Ops.O

let i32 n = Ops.int ~dtype:Int32 n

(* Registers *)

let choices = List.init 4 Isa.reg

let made ?(dt = Dtype.Int32) slot =
  Ops.ins ~regs:[ Isa.vreg slot dt choices ] (Ops.int ~dtype:dt 7) "imm" []

let buffer ?(slot = -5) ?(n = 1) dt =
  Shape.placeholder ~slot ~addrspace:Reg [ n ] dt

let register = option Uops.uop

(* The register a line defines, whatever its choices. *)
let isa = Toy.isa { general = 4; vector = 2 }

let registers_of u =
  List.map
    (fun (d : Isa.defined) -> (Some d.name, d.choices))
    (Isa.defined isa u)

let defined u = Option.bind (List.nth_opt (registers_of u) 0) fst

(* [u] as a ready list has it. *)
let listed u = Isa.listed ~choices:isa.choices (Isa.linear_ctx [ u ]) u

let registers =
  group "registers"
    [
      test "an instruction's value is in the register it defines" (fun () ->
          let u = made (-1) in
          equal (list Uops.uop) [ Isa.vreg (-1) Int32 choices ] (Isa.regs u);
          is_some (Isa.vdef u);
          equal register (defined u) (Isa.vdef u);
          equal
            (list (list Uops.uop))
            [ choices ]
            (List.map snd (registers_of u)));
      test "an instruction may define several, its value's first" (fun () ->
          let regs =
            [
              Isa.vreg (-1) Int32 [ Isa.reg 0 ];
              Isa.vreg (-2) Int32 [ Isa.reg 2 ];
            ]
          in
          let u = Ops.ins ~regs (made (-3)) "div" [ made (-4) ] in
          equal (list Uops.uop) regs (Isa.regs u);
          equal register (defined u) (Isa.vdef u);
          let second = List.nth (registers_of u) 1 in
          equal (list Uops.uop) [ Isa.reg 2 ] (snd second));
      test "an instruction that states none has none by name" (fun () ->
          equal (list Uops.uop) [] (Isa.regs (Ops.ins (i32 1) "imm" []));
          let cmp = Ops.ins ~dtype:Void (made (-1)) "cmp" [ i32 1 ] in
          equal (list Uops.uop) [] (Isa.regs cmp));
      test "two registers are one by their slot and type" (fun () ->
          let name slot dt = Isa.vdef (made ~dt slot) in
          equal register (name (-1) Int32)
            (Isa.vdef (Ops.after (made (-1)) [ i32 3 ]));
          not_equal register (name (-1) Int32) (name (-2) Int32);
          not_equal register (name (-1) Int32) (name (-1) Float32));
      test "an after, a cast and a bitcast are in their source's register"
        (fun () ->
          let u = made (-1) in
          let same msg v = equal register ~msg (Isa.vdef u) (Isa.vdef v) in
          same "after" (Ops.after u [ made (-2) ]);
          same "cast" (Ops.cast u Int64);
          same "bitcast" (Ops.bitcast u Float32));
      test "an instruction on a physical register defines it" (fun () ->
          let r = Isa.reg 3 in
          let u = Ops.ins ~regs:[ r ] ~dtype:Float32 (i32 1) "imm" [] in
          equal Uops.uop r (Isa.rdef u);
          equal Uops.uop r (Isa.rdef (Ops.cast r Float32));
          equal
            (list (pair register (list Uops.uop)))
            [ (Some r, [ r ]) ]
            (registers_of u));
      test "a physical register on a line of its own is defined there"
        (fun () ->
          let r = Isa.reg 3 in
          equal (list Uops.uop) [ r ] (Isa.regs r));
      test "a register buffer is a register its line does not define" (fun () ->
          let buf = buffer Int32 in
          let store = Isa.copy ~reg:(Isa.vreg (-5) Int32 choices) (made (-1)) in
          equal (list Uops.uop) [] (Isa.regs buf);
          is_some (Isa.vdef buf);
          equal register (Isa.vdef buf) (defined store);
          equal register (Isa.vdef buf) (Isa.vdef (Ops.after buf [ store ])));
      test "what is no line's value is in no register" (fun () ->
          let none msg u = equal register ~msg None (Isa.vdef u) in
          none "a constant" (i32 1);
          none "a compare" (Ops.ins ~dtype:Void (made (-1)) "cmp" [ i32 1 ]);
          none "a range" (Ops.range (Int 2) [ 0 ]));
      test "rdef refuses a virtual register and a node in none" (fun () ->
          let refuses u = raises_match Exn.invalid_arg (fun () -> Isa.rdef u) in
          refuses (made (-1));
          refuses (i32 1));
    ]

(* Runs *)

let quad = Isa.vreg (-7) Int32 [ Isa.reg ~units:4 0; Isa.reg ~units:4 4 ]
let two = Isa.vreg (-8) Int32 [ Isa.reg ~units:2 0; Isa.reg ~units:2 2 ]

(* The registers that the lines in [u]'s place define. *)
let copied u = List.concat_map Isa.regs (snd (listed u))

let runs =
  group "runs"
    [
      test "a part of a part is a part of the whole" (fun () ->
          equal Uops.uop (Isa.part quad 3)
            (Isa.part (Isa.part ~units:2 quad 2) 1));
      test "a part of a physical register is a physical register" (fun () ->
          equal Uops.uop (Isa.reg 5) (Isa.part (Isa.reg ~units:2 4) 1);
          equal Uops.uop (Isa.reg ~units:2 6)
            (Isa.part ~units:2 (Isa.reg ~units:4 4) 2));
      test "a run starts at a multiple of the power of two that holds it"
        (fun () ->
          equal (list int) [ 1; 2; 4; 4; 8 ]
            (List.map Isa.block [ 1; 2; 3; 4; 5 ]);
          let refuses f = raises_match Exn.invalid_arg f in
          refuses (fun () -> Isa.reg ~units:2 5);
          refuses (fun () -> Isa.reg ~units:3 6);
          refuses (fun () -> Isa.part ~units:2 quad 1);
          refuses (fun () -> Isa.part ~units:2 (Isa.reg ~units:4 4) 1));
      test "a part past its register is refused" (fun () ->
          let x = Ops.ins ~regs:[ two ] (i32 1) "imm" [] in
          List.iter
            (fun u ->
              raises_match (Exn.invalid_arg ~sub:"is past its register")
                (fun () -> Isa.part u 2))
            [ two; x; Isa.reg ~units:2 4; Isa.part ~units:2 quad 2 ]);
      test "a join into half a run copies into each of its units" (fun () ->
          let half = Isa.part ~units:2 quad 2 in
          let x = made (-1) and y = made (-2) in
          let join = Isa.join Int32 ~reg:half [ x; y ] in
          equal (list Uops.uop)
            [ Isa.part quad 2; Isa.part quad 3 ]
            (copied join);
          equal (list register)
            [ Isa.vdef (Isa.part quad 2); Isa.vdef (Isa.part quad 3) ]
            (List.map Isa.vdef (snd (listed join))));
      test "a copy of a run copies each unit in turn" (fun () ->
          let p = Ops.ins ~regs:[ two ] (i32 1) "imm" [] in
          let other = Isa.vreg (-9) Int32 [ Isa.reg ~units:2 4 ] in
          equal (list Uops.uop)
            [ Isa.part other 0; Isa.part other 1 ]
            (copied (Isa.copy ~reg:other p)));
      test "a copy of fewer units than its register is refused" (fun () ->
          raises_match
            (Exn.invalid_arg ~sub:"a copy of 1 units into a register of 2")
            (fun () -> listed (Isa.copy ~reg:two (made (-1)))));
      test "a join of a unit of its own register is refused" (fun () ->
          let p = Ops.ins ~regs:[ two ] (i32 1) "imm" [] in
          raises_match
            (Exn.invalid_arg
               ~sub:"a copy reads a unit of the register it writes") (fun () ->
              listed (Isa.join Int32 ~reg:two [ Isa.part p 1; Isa.part p 0 ])));
    ]

let instructions =
  group "instructions"
    [
      test "code names an instruction alone" (fun () ->
          equal (option string) (Some "imm") (Isa.code (made (-1)));
          equal (option string) None (Isa.code (i32 1)));
      test "copy keeps its source's type" (fun () ->
          let u = made ~dt:Float32 (-1) in
          let reg = Isa.vreg (-2) Float32 choices in
          let moved = Isa.copy ~reg u in
          equal Dtypes.dtype Float32 (Ops.dtype moved);
          equal (list Uops.uop) [ reg ] (Isa.regs moved);
          equal bool true (Isa.is_copy moved);
          equal bool true (Isa.is_copy (Isa.copy u));
          equal bool false (Isa.is_copy u));
      test "a label marks a range, and the exit the label" (fun () ->
          let r = Ops.range (Int 2) [ 0 ] in
          let start = Isa.label r in
          let exit = Isa.label start in
          equal bool true (Isa.is_label start && Isa.is_label exit);
          not_equal Uops.uop start exit;
          equal (list Uops.uop) [ r ] (Ops.src_without_body start);
          equal bool false (Isa.is_label (made (-1))));
      test "a list's new registers are below every slot it names" (fun () ->
          let ctx = Isa.linear_ctx [ buffer ~slot:(-9) Int32; made (-4) ] in
          equal int 0 ctx.stack_size;
          let first = ctx.vregs () in
          let second = ctx.vregs () in
          less int ~than:(-9) first;
          less int ~than:first second;
          less int ~than:0 ((Isa.linear_ctx []).vregs ()));
    ]

(* Ready lines *)

let ready =
  group "a ready line"
    [
      test "an instruction that states no register takes the set's choices"
        (fun () ->
          let u = Ops.ins ~dtype:Int32 (made (-1)) "CAST" [ i32 3 ] in
          equal
            (list (pair register (list Uops.uop)))
            [ (Some u, choices) ]
            (registers_of u);
          equal register (Some u) (Isa.vdef u);
          equal register (Some u) (Isa.vdef (Ops.after u [ made (-2) ])));
      test "one_of states the registers it takes, the first its value's"
        (fun () ->
          let one = [ Isa.reg 0 ] and two = [ Isa.reg 2 ] in
          let regs = [ Isa.one_of one; Isa.one_of two ] in
          let u = Ops.ins ~regs (made (-1)) "div" [] in
          equal register (Some u) (defined u);
          equal
            (list (list Uops.uop))
            [ one; two ]
            (List.map snd (registers_of u)));
      test "a result names its register" (fun () ->
          let pair = [ Isa.reg ~units:2 2 ] and one = [ Isa.reg 0 ] in
          let regs = List.map Isa.one_of [ one; pair; one ] in
          let u, lines = listed (Ops.ins ~regs (made (-1)) "div" []) in
          equal (list Uops.uop) [ u ] lines;
          let names = List.init 3 (fun k -> Isa.vdef (Isa.result u k)) in
          equal (list register) names (List.map fst (registers_of u));
          equal (list register)
            (List.init 3 (fun k -> Some (Isa.result u k)))
            names;
          equal
            (list (list Uops.uop))
            [ one; pair; one ]
            (List.map snd (registers_of u)));
      test
        "an instruction names its value's register of several units, and its \
         parts their units" (fun () ->
          let choice = [ Isa.reg ~units:2 2 ] in
          let u = Ops.ins ~regs:[ Isa.one_of choice ] (i32 1) "imm" [] in
          equal (pair Uops.uop (list Uops.uop)) (u, [ u ]) (listed u);
          equal register (Some u) (Isa.vdef u);
          equal register (Some (Isa.part u 1)) (Isa.vdef (Isa.part u 1)));
      test "a result whose register has a name goes by it" (fun () ->
          let regs =
            [ Isa.one_of [ Isa.reg 0 ]; Isa.vreg (-3) Int32 choices ]
          in
          let u = Ops.ins ~regs (made (-1)) "div" [] in
          equal register (Isa.vdef (made (-3))) (Isa.vdef (Isa.result u 1)));
      test "an instruction that returns nothing defines none" (fun () ->
          let u = Ops.ins ~dtype:Void (made (-1)) "st" [ made (-2) ] in
          equal (list (pair register (list Uops.uop))) [] (registers_of u);
          equal (pair Uops.uop (list Uops.uop)) (u, [ u ]) (listed u));
      test "the compare an instruction reads is the line before it" (fun () ->
          let flags = Ops.ins ~dtype:Void (made (-1)) "cmp" [ made (-2) ] in
          let u = Ops.ins (made (-1)) "sel" [ made (-2); flags ] in
          equal (pair Uops.uop (list Uops.uop)) (u, [ flags; u ]) (listed u));
      test "a loop's jump back has no line before it" (fun () ->
          let start = Isa.label (Ops.range (Int 2) [ 0 ]) in
          let back = Ops.ins ~dtype:Void start "jmp" [] in
          equal (pair Uops.uop (list Uops.uop)) (back, [ back ]) (listed back));
    ]

(* Kernels

   Each runs in the toy instruction set and writes what it computes. *)

(* A machine of few registers, whose kernels spill, and one of the registers
   that the toy puts a vector of 16 lanes together from, one a lane. *)
let machine = { Toy.general = 18; vector = 4 }
let wide_machine = { machine with vector = 18 }

let toy_of machine =
  Toy.renderer ~wrap:(Allocation.checked ~sets_flags:Toy.sets_flags) machine

let toy = toy_of machine

(* The last value stored at each element. *)
let left stores =
  let last = Hashtbl.create 64 in
  List.iter (fun (slot, i, x) -> Hashtbl.replace last (slot, i) x) stores;
  Hashtbl.fold (fun (slot, i) x acc -> (slot, i, x) :: acc) last []
  |> List.sort (fun (s, i, _) (s', i', _) -> compare (s, i) (s', i'))

(* What [k] writes, which its order leaves alone: also with chains beside each
   other. *)
let written ?(on = toy) k =
  let by r =
    let prg = Codegen.linearize k r in
    Toy.run ~inputs:(Kernel_opts.inputs k) (Ops.src (Ops.nth prg 1))
    |> List.map (fun (s : Toy.store) -> (s.slot, s.element, s.value))
    |> left
  in
  let by_need = by on in
  equal (list Kernel_opts.write) ~msg:"listed for a processor that holds few"
    by_need
    (by (Checked.holding_few on));
  by_need

let kernel ?(opts = []) loops =
  Ops.sink ~kernel:(Ops.kernel_info ~opts_to_apply:opts ()) loops

let storage slot n dt = Shape.param ~shape:[ Int n ] slot dt
let loop n axis = Ops.range ~axis_type:Weak (Int n) [ axis ]
let at buf i = Ops.index buf [ i ]
let split axis amount target = Opt.Split { axis; amount; target; top = false }

(* [o[i] = sum_j f a[i, j] b[j]] over 4 x 16. *)
let weighted dt opts =
  let o = storage 0 4 dt and a = storage 1 64 dt and b = storage 2 16 dt in
  let i = loop 4 0 and j = loop 16 1 in
  let a = Ops.load (at a O.((i * Ops.int 16) + j)) []
  and b = Ops.load (at b j) [] in
  kernel ~opts
    [ Ops.end_ (Ops.store (at o i) (Ops.reduce O.(a * b) Add [ j ])) [ i ] ]

let sums =
  let opts =
    [
      ("as it is", toy, []);
      ("four sums at once", toy, [ split 0 4 Upcast ]);
      ("four steps a trip", toy, [ split 1 4 Upcast ]);
      ("both", toy_of wide_machine, [ split 0 4 Upcast; split 1 4 Upcast ]);
    ]
  in
  let table dt =
    cases
      (Format.asprintf "a sum of products of %a" Dtype.pp dt)
      ~id:(fun (name, _, _) -> name)
      opts
      (fun (_, on, opts) ->
        let k = weighted dt opts in
        equal (list Kernel_opts.write) (Kernel_opts.writes k) (written ~on k))
  in
  [ table Int32; table Float32 ]

(* Kernels lowered by hand: their optimisations are none. *)

let values msg expected k =
  let shown (_, _, x) = x in
  equal (list Dtypes.value) ~msg
    (List.map (fun n -> `Int (Bigint.of_int n)) expected)
    (List.map shown (written k))

let o n = storage 0 n Dtype.Int32
let a = storage 1 4 Dtype.Int32 (* 0, 1, 2, 0 *)

(* [o[i] = a[i] if i < 2, and 0 elsewhere], where [a] has 2 elements: the
   address past them is never read. *)
let gated_load =
  let a = storage 1 2 Dtype.Int32 in
  let i = Ops.range ~dtype:Int32 (Int 4) [ 0 ] in
  let x = Ops.load (at a (Shape.valid i O.(i < i32 2))) [] in
  kernel [ Ops.end_ (Ops.store (at (o 4) i) x) [ i ] ]

(* [o[i] = 5 if a[i] < 2]. *)
let gated_store =
  let i = Ops.range ~dtype:Int32 (Int 4) [ 0 ] in
  let inside = Shape.valid i O.(Ops.load (at a i) [] < i32 2) in
  kernel [ Ops.end_ (Ops.store (at (o 4) inside) (i32 5)) [ i ] ]

(* [o[0] = a[i] if x < a[i]] in each trip [i], [x] what [read o i] loads, with
   the stores [aside i x] between the two. The gate is on the store where the
   kernel is [lowered], and on its place before. *)
let greatest ~lowered (read, aside) =
  let o = o 3 and i = Ops.range ~dtype:Int32 (Int 4) [ 0 ] in
  let x = read o i and y = Ops.load (at a i) [] in
  let first = Ops.after o (i :: aside i x) in
  let gate = O.(x < y) in
  let st =
    if lowered then Ops.store ~gate (at first (i32 0)) y
    else Ops.store (at first (Shape.valid (i32 0) gate)) y
  in
  kernel [ Ops.end_ (Ops.group (st :: aside i x)) [ i ] ]

let each_trip o i = Ops.load (at (Ops.after o [ i ]) (i32 0)) []
let before_all o _ = Ops.load (at o (i32 0)) []
let nothing _ _ = []

(* What the last trip of a loop inside [i]'s loads there, held in a register. *)
let in_loop o i =
  let r = buffer ~slot:0 Int32 and j = Ops.range ~dtype:Int32 (Int 2) [ 1 ] in
  let x = Ops.load (at (Ops.after o [ i; j ]) (i32 0)) [] in
  let held = Ops.end_ (Ops.store (at (Ops.after r [ i ]) (i32 0)) x) [ j ] in
  Ops.load (at (Ops.after r [ held ]) (i32 0)) []

(* A call that is given [o]. *)
let passed _ x =
  let place = at (Ops.after (o 3) [ x ]) (i32 0) in
  [ Ops.call (Ops.native (Ops.Symbol "f")) [ place ] ]

(* A store at a place of [o] that the column [a] gives, 0 in two trips. *)
let elsewhere i x =
  [ Ops.store (at (Ops.after (o 3) [ x ]) (Ops.load (at a i) [])) (i32 5) ]

(* [r] starts at 7 and is [i] where [a[i] < 2]; [o] is [r], then [r] where
   [gate] holds. *)
let gated_registers gate =
  let r = buffer ~slot:0 Int32 and zero = i32 0 in
  let i = Ops.range ~dtype:Int32 (Int 4) [ 0 ] in
  let start = Ops.after r [ Ops.store (at r zero) (i32 7) ] in
  let inside = Shape.valid zero O.(Ops.load (at a i) [] < i32 2) in
  let step = Ops.store (at (Ops.after start [ i ]) inside) i in
  let r = Ops.after r [ Ops.end_ step [ i ] ] in
  let gate = O.(Ops.load (at a (i32 2)) [] < i32 gate) in
  kernel
    [
      Ops.store (at (o 2) zero) (Ops.load (at r zero) []);
      Ops.store (at (o 2) (i32 1)) (Ops.load (at r (Shape.valid zero gate)) []);
    ]

(* [r] holds 4 values stored in a loop and read in another. *)
let indexed_registers =
  let r = buffer ~slot:0 ~n:4 Int32 in
  let i = Ops.range ~dtype:Int32 (Int 4) [ 0 ]
  and j = Ops.range ~dtype:Int32 (Int 4) [ 1 ] in
  let stored = Ops.end_ (Ops.store (at r i) (Ops.load (at a i) [])) [ i ] in
  let x = Ops.load (at (Ops.after r [ stored ]) j) [] in
  kernel [ Ops.end_ (Ops.store (at (o 4) j) O.(x + i32 1)) [ j ] ]

let run_of buf start n = Ops.v Op.Shrink ~src:[ buf; i32 start; i32 n ]

(* [r]'s elements 0 and 1 to 2 are stored, and read as [reads] says, each as its
   first element and its number of them. *)
let window_registers reads =
  let r = buffer ~slot:0 ~n:3 Int32 in
  let x = Ops.load (at a (i32 1)) [] in
  let pair = Ops.load (run_of a 1 2) [] in
  let r =
    Ops.after r [ Ops.store (at r (i32 0)) x; Ops.store (run_of r 1 2) pair ]
  in
  let store k (start, n) =
    if n = 1 then Ops.store (at (o 3) (i32 k)) (Ops.load (at r (i32 start)) [])
    else Ops.store (run_of (o 3) k n) (Ops.load (run_of r start n) [])
  in
  kernel (List.mapi store reads)

(* [r]'s element 0 is stored, a call takes its address, then it is read. *)
let passed_registers =
  let r = buffer ~slot:0 ~n:2 Int32 in
  let first r = at r (i32 0) in
  let set = Ops.after r [ Ops.store (first r) (i32 1) ] in
  let call = Ops.call (Ops.native (Ops.Symbol "f")) [ first set ] in
  let r = Ops.after r [ call ] in
  kernel [ Ops.store (at (o 1) (i32 0)) (Ops.load (first r) []) ]

(* The storage a kernel is left with: each buffer's address space and size. *)
let placed isa k =
  Isa.ready isa k |> Ops.toposort ~calls:Skip
  |> List.filter (Ops.is Op.Buffer)
  |> List.map (fun u -> (Option.get (Ops.addrspace u), Shape.max_numel u))
  |> List.sort compare

let addrspace = Testable.make ~equal:( = ) ~pp:Dtype.pp_addr_space
let lowered k = Codegen.full_rewrite_to_sink k toy

(* The type of the count of a loop that writes [n] bytes, and the bound that the
   count is below while the loop runs again. *)
let counted_to n =
  let bytes = storage 0 n Dtype.Uint8 and i = loop n 0 in
  let one = Ops.int ~dtype:Uint8 1 in
  let sink = lowered (kernel [ Ops.end_ (Ops.store (at bytes i) one) [ i ] ]) in
  let isel_matcher = Ops.Pattern_matcher.fold (fun () -> []) in
  let jump ~holds:_ c place = Ops.ins ~dtype:Void place "jump" [ c ] in
  let selection = Fun.const { Isa.isel_matcher; jump } in
  let nodes =
    Isa.select { isa with selection } sink |> Ops.toposort ~calls:Skip
  in
  let count = List.find (Ops.is Op.Buffer) nodes in
  let back = Ops.nth (List.find (Ops.is Op.Backedge) nodes) 2 in
  let again = List.nth (Ops.src_without_body back) 1 in
  (Ops.dtype count, Selection.literal (Ops.nth again 1))

let buffers ?(isa = isa) msg expected k =
  equal (list (pair addrspace int)) ~msg expected (placed isa k)

let readied =
  group "readies a kernel"
    (sums
    @ [
        cases "a loop counts in a type that holds its trips"
          ~id:(fun (n, _) -> string_of_int n)
          [
            ((1 lsl 31) - 1, Dtype.Int32);
            (1 lsl 31, Int64);
            ((1 lsl 31) + 1, Int64);
          ]
          (fun (n, dt) ->
            equal
              (pair Dtypes.dtype (option int64))
              (dt, Some (Int64.of_int n))
              (counted_to n));
        test "a gated load reads nothing where its gate fails" (fun () ->
            values "values" [ 0; 1; 0; 0 ] gated_load;
            buffers "a slot for the alternative"
              [ (Private, 1) ]
              (lowered gated_load));
        test "a gated store writes nothing where its gate fails" (fun () ->
            values "values" [ 5; 5; 5 ] gated_store;
            buffers "a slot to write over"
              [ (Private, 1) ]
              (lowered gated_store));
        cases "a store whose gate read its place"
          ~id:(fun (name, _, _) -> name)
          [
            ("in its trip, writes there again", (each_trip, nothing), []);
            ( "before the loop, writes elsewhere",
              (before_all, nothing),
              [ (Dtype.Private, 1) ] );
            ( "before another store, writes elsewhere",
              (each_trip, elsewhere),
              [ (Private, 1) ] );
            ( "before a barrier, writes elsewhere",
              (each_trip, fun _ x -> [ Ops.barrier [ x ] ]),
              [ (Private, 1) ] );
            ( "in a loop inside its trip, writes elsewhere",
              (in_loop, nothing),
              [ (Private, 1); (Reg, 1) ] );
          ]
          (fun (_, reads, slots) ->
            let k = greatest ~lowered:false reads in
            equal (list Kernel_opts.write)
              (left (Kernel_opts.writes k))
              (written k);
            buffers "slots" slots (greatest ~lowered:true reads));
        test "a store whose gate read its place before a call writes elsewhere"
          (fun () ->
            buffers "slots"
              [ (Private, 1) ]
              (greatest ~lowered:true (each_trip, passed)));
        test "an access that takes its gate needs no slot" (fun () ->
            let isa = { isa with guards = true } in
            let no_slot k = buffers ~isa "no slot" [] (lowered k) in
            no_slot gated_load;
            no_slot gated_store);
        test "a gated access of a register selects its value" (fun () ->
            values "read" [ 3; 3 ] (gated_registers 3);
            values "not read" [ 3; 0 ] (gated_registers 2);
            buffers "no slot" [ (Reg, 1) ] (lowered (gated_registers 3)));
        test "registers indexed by a loop are on the stack" (fun () ->
            buffers "storage" [ (Private, 4) ] indexed_registers;
            values "values" [ 1; 2; 3; 1 ] indexed_registers);
        test "each run of registers read and stored apart is a register"
          (fun () ->
            let k = window_registers [ (0, 1); (1, 2) ] in
            buffers "storage" [ (Reg, 1); (Reg, 2) ] k;
            values "values" [ 1; 1; 2 ] k);
        test "registers read across two runs are on the stack" (fun () ->
            let k = window_registers [ (2, 1); (0, 2) ] in
            buffers "storage" [ (Private, 3) ] k;
            values "values" [ 2; 1; 1 ] k);
        test "registers a call takes the address of are on the stack" (fun () ->
            buffers "storage" [ (Private, 2) ] passed_registers);
      ])

(* Meetings *)

let rows = Arm64.rows ()
let named name = List.find (fun (r : Arm64.row) -> r.mnemonic = name) rows
let row_of = Lines.row_of (Lines.by_name rows)
let entries = Toy.tokens { predicates = 0; scalars = 0; tokens = 8 }

(* arm64's set, whose threads run in step. An address of a place stands for a
   GPU's line that keeps the threads which enter, and a store of it, of no other
   operand, for the one that waits for them. *)
let parting =
  let target =
    {
      Helpers.Target.empty with
      device = "CPU";
      renderer = "ARM64";
      arch = "arm64,armv8.2-a,fp16";
    }
  in
  let arm64 = Arm64.renderer target in
  let isa = Checked.isa arm64 in
  let files n =
    { Isa.registers = entries; overflow = Refused; banks = 1 } :: isa.files n
  in
  let enter place =
    Lines.ins ~regs:[ Isa.one_of entries ] Dtype.Uint64 (named "adr") [ place ]
  in
  let leave entry = Lines.ins Dtype.Void (named "str") [ entry ] in
  let meeting = Some { Isa.enter; leave; waits = true } in
  Renderer.variant ~name:"meeting" ~isa:{ isa with files; meeting } arm64

let enters u = match Isa.regs u with [ r ] -> List.memq r entries | _ -> false

let leaves u =
  match (row_of u, Ops.src_without_body u) with
  | Some row, [ entry ] -> row == named "str" && enters entry
  | _ -> false

let jumps_to u =
  let is_jump row = String.starts_with ~prefix:"b." row.Listing.mnemonic in
  Option.fold (row_of u) ~none:false ~some:is_jump

(* What is wrong with where the threads of the allocated [lines] meet. *)
let misplaced lines =
  let lines = Array.of_list lines in
  let first u = List.nth_opt (Ops.src_without_body u) 0 in
  let labels = Ops.Tbl.create 8 and wrong = ref [] in
  let found i what = wrong := Printf.sprintf "line %d %s" i what :: !wrong in
  let label i u =
    let place = Option.get (first u) in
    if Ops.Tbl.mem labels place then found i "is a second label of its place";
    Ops.Tbl.replace labels place i
  in
  Array.iteri (fun i u -> if Isa.is_label u then label i u) lines;
  let place u = Option.bind (first u) (Ops.Tbl.find_opt labels) in
  (* The entries not left yet, innermost first, and the stretches of the list
     from an entry to the label where its threads meet. *)
  let visit (inside, stretches) (i, u) =
    if enters u then ((i, u) :: inside, stretches)
    else if not (leaves u) then (inside, stretches)
    else
      match inside with
      | (start, entry) :: outer
        when Isa.rdef entry == Isa.rdef (Option.get (first u)) ->
          if place entry <> Some (i + 1) then
            found i "is not followed by where its threads meet";
          (outer, (start, i + 1) :: stretches)
      | _ ->
          found i "leaves what was not entered last";
          (inside, stretches)
  in
  let inside, stretches = Seq.fold_left visit ([], []) (Array.to_seqi lines) in
  List.iter (fun (i, _) -> found i "is never left") inside;
  let jump i u =
    match place u with
    | Some at when Option.is_some (row_of u) && not (enters u) ->
        let holds (first, last) k = first < k && k <= last in
        if List.exists (fun s -> holds s i <> holds s at) stretches then
          found i "jumps past where its threads meet"
    | _ -> ()
  in
  Array.iteri jump lines;
  List.rev !wrong

(* [o[i] = i] for each [i] below [trips]. *)
let counts_to trips =
  let i = Ops.range ~axis_type:Weak trips [ 0 ] in
  kernel [ Ops.end_ (Ops.store (at (o 4) i) (Ops.cast i Int32)) [ i ] ]

(* Loops and branches, how many jumps each has, and how many times its threads
   meet. What a kernel writes may differ between the threads that read it. *)
let ranges =
  let read buf = Ops.load (at buf (Ops.int 0)) [] in
  let trips buf = Ops.Sym (Ops.cast (read buf) Weak_int) in
  let few buf = Ops.O.(read buf < Ops.int 1) in
  let one_if buf = Ops.where (few buf) (Ops.int 1) (Ops.int 0) in
  (* [o[1] = 1], in a branch that nothing counts. *)
  let gated_by buf =
    let i = Ops.range ~axis_type:Weak (Sym (one_if buf)) [ 0 ] in
    let out = Ops.after (o 4) [ i ] in
    kernel [ Ops.end_ (Ops.store (at out (Ops.int 1)) (i32 1)) [ i ] ]
  in
  let repeated =
    let loop = Ops.loop 0 in
    let out = Ops.after (o 4) [ loop ] in
    let step = Ops.store (at out (Ops.int 0)) Ops.O.(read out + i32 1) in
    kernel [ Ops.backedge step ~loop ~cond:(few (Ops.after (o 4) [ step ])) ]
  in
  let nested =
    let branch = Ops.range ~axis_type:Weak (Sym (one_if (o 4))) [ 0 ] in
    let out = Ops.after (o 4) [ branch ] in
    let i = Ops.range ~axis_type:Weak (trips out) [ 1 ] in
    let loop = Ops.end_ (Ops.store (at out i) (Ops.cast i Int32)) [ i ] in
    kernel [ Ops.end_ loop [ branch ] ]
  in
  [
    ("of constant trips", counts_to (Ops.Int 4), 2, 0);
    ("bounded by what no thread writes", counts_to (trips a), 2, 0);
    ("bounded by what a thread may write", counts_to (trips (o 4)), 2, 1);
    ("bounded by a selection by it", counts_to (Sym (one_if (o 4))), 2, 1);
    ("repeated while it holds", repeated, 1, 1);
    ("a branch on what no thread writes", gated_by a, 1, 0);
    ("a branch on what a thread may write", gated_by (o 4), 1, 1);
    ("a loop in a branch, both on what a thread may write", nested, 3, 2);
  ]

(* [k], whose memory may differ between the threads that read it. *)
let volatile k =
  let turn u =
    match Ops.arg u with
    | Param p when Ops.is Op.Param u ->
        Some (u, Ops.replace u ~arg:(Param { p with volatile = true }))
    | _ -> None
  in
  let params = List.filter_map turn (Ops.toposort ~calls:Skip k) in
  Ops.substitute ~calls:Skip ~pass:Fixed_point k params

(* A set that lists the lines of a loop itself, without its meeting. *)
let rewrites_ranges () =
  let own =
    let r = Ops.Upat.op Op.Range ~name:"r" ~allow_any_len:true in
    let start m = Some (m "r", [ m "r" ]) in
    Ops.Pattern_matcher.(fold (fun () -> [ rule r start ]))
  in
  let isa = { isa with pre_regalloc_matcher = own } in
  raises_match
    (Exn.invalid_arg ~sub:"an instruction set has a rule of its own for RANGE")
    (fun () ->
      Codegen.linearize (counts_to (Ops.Int 4))
        (Renderer.variant ~name:"without ranges" ~isa toy))

let meetings =
  let lines k = Ops.src (Ops.nth (Codegen.linearize k parting) 1) in
  group "meetings"
    [
      test "the threads of each loop and branch that part meet after it"
        (fun () ->
          let kernels = Selection_kernels.all ~bytes:16 [ 1 ] in
          let kernels = List.map volatile kernels in
          let listed = List.map lines kernels in
          let found = List.mapi (fun i l -> (i, misplaced l)) listed in
          equal
            (list (pair int (list string)))
            []
            (List.filter (fun (_, wrong) -> wrong <> []) found);
          let meet = List.filter (List.exists enters) listed in
          less ~msg:"lists where threads meet" int ~than:(List.length meet) 0);
      cases "they meet once, and only where the trips may differ"
        ~id:(fun (range, _, _, _) -> range)
        ranges
        (fun (_, kernel, jumps, times) ->
          let lines = lines kernel in
          equal (list string) [] (misplaced lines);
          equal ~msg:"jumps" int jumps
            (List.length (List.filter jumps_to lines));
          equal ~msg:"meetings" int times
            (List.length (List.filter enters lines)));
      test "a set that lists a loop itself is refused" rewrites_ranges;
    ]

(* Programs *)

let sets =
  List.map
    (fun (renderer, target) ->
      (target, renderer (Kernel_calls.target_of_string target)))
    [
      (X86.renderer, "CPU:X86:x86_64,x86-64-v3");
      (Arm64.renderer, "CPU:ARM64:arm64,generic");
      (Riscv64.renderer, "CPU:RISCV64:riscv64,rv64gc,v,zvl256b");
      (Nvidia.renderer, "CUDA:NVIDIA:sm_89");
      (Amd.renderer, "AMD:AMD:gfx1201");
    ]

(* The disk cache keeps a program as its text. *)
let programs =
  cases "a program in instructions reads back from its text" ~id:fst sets
    (fun (_, renderer) ->
      let reads_back (_, k, _) =
        let program = Codegen.linearize k renderer in
        equal Uops.uop program (Graph.of_string (Graph.to_string program))
      in
      List.iter reads_back
        (Selection_kernels.loopeds @ Selection_kernels.tripless))

(* Operations *)

(* Stores in 4 lanes what [build] makes of an element of each of [dts]. *)
let makes dts build =
  let source dt : Selection_kernels.source = { dt; values = []; any = true } in
  Selection_kernels.one { name = "one"; sources = List.map source dts; build } 4

let computes op dts = makes dts (fun xs -> Ops.alu (List.hd xs) op (List.tl xs))

(* A kernel that holds [op], as it is given or once it is lowered, if a kernel
   may. It names every operation, so that a new one says which it is. One type
   stands for all: the computations of {!Selection_kernels} go over the
   types. *)
let kernel_of (op : Op.t) =
  let open Selection_kernels in
  match op with
  | Exp2 | Log2 | Sin | Sqrt | Recip | Trunc -> Some (computes op [ Float32 ])
  | Fdiv | Pow -> Some (computes op [ Float32; Float32 ])
  | Mulacc -> Some (computes op [ Float32; Float32; Float32 ])
  | Threefry -> Some (computes op [ Uint64; Uint64 ])
  | Neg -> Some (computes op [ Int32 ])
  | Add | Mul | Sub | Shl | Shr | Truncdiv | Truncmod | Div | Mod | Max | Cmplt
  | Cmpne | Cmpeq | Xor | Or | And ->
      Some (computes op [ Int32; Int32 ])
  | Where -> Some (computes op [ Bool; Int32; Int32 ])
  | Sink | Param | Refparam | Const | Range | End | Index | Shrink | Load
  | Store ->
      Some (computes Add [ Int32; Int32 ])
  | Cast -> Some (makes [ Float32 ] (fun xs -> Ops.cast (List.hd xs) Int32))
  | Bitcast ->
      Some (makes [ Float32 ] (fun xs -> Ops.bitcast (List.hd xs) Int32))
  | Reduce -> Some (total Add Int32).sink
  | Noop | Backedge -> Some (counting (List.hd countings))
  | Stack | If | Endif -> Some (gated_rows Below Int32).sink
  | Buffer | After | Barrier -> Some (overwritten ~threads:1 ~again:false)
  | Special -> Some (numbering ~groups:[ 2 ] ~threads:[ 4 ] ~room:8)
  (* On the first core that takes it. *)
  | Wmma -> Some (tensor_product ~core:(-1) (16, 16, 16) Float16 Float32).sink
  | Binary -> Some (table "table")
  | Call -> Some calls_programs
  | Native -> Some calls_an_address
  (* Lowered before a program, or around kernels. *)
  | Reshape | Permute | Expand | Pad | Stage | Copy | Detach
  | Contiguous_backward | Alloc | Extern | Getaddr | Program | Linear | Source
    ->
      None

(* A function of C that has the name of an instruction, one that a set selects
   or that a kernel holds before it, is a function still. *)
let functions kernels (_, renderer) =
  let selected k =
    match Selection_kernels.compile renderer k with
    | program -> List.filter_map Isa.code (Ops.src (Ops.nth program 1))
    | exception Invalid_argument _ -> []
  in
  let earlier = [ "copy"; "label"; "exp2"; "reciprocal"; "reciprocal sqrt" ] in
  let names =
    List.sort_uniq String.compare (earlier @ List.concat_map selected kernels)
  in
  let calling name =
    let place slot =
      Ops.index (Shape.param ~shape:[ Int 1 ] slot Dtype.Float32) [ Ops.int 0 ]
    in
    let f = Ops.native ~returns:(Scalar Float32) (Symbol name) in
    let given = Ops.call f [ Ops.load (place 1) [] ] in
    Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.store (place 0) given ]
  in
  let taken name =
    match Codegen.linearize (calling name) renderer with
    | (_ : Ops.t) -> true
    | exception Invalid_argument _ -> false
  in
  equal (list string) [] (List.filter taken names)

(* The setting that a set names for what only C can call. *)
let as_c name =
  match name with
  | "NVIDIA" -> "GPU_RENDERERS=CUDA"
  | "AMD" -> "GPU_RENDERERS=HIP"
  | _ -> "MACHINE_CODE=0"

let set_of target = List.nth (String.split_on_char ':' target) 1

let calls_c (target, renderer) =
  let k =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.call (Ops.native (Format "")) [] ]
  in
  let set = set_of target in
  raises
    (Invalid_argument
       (Printf.sprintf "a kernel in %s instructions can't call C code: %s %s"
          set (as_c set) "compiles the kernel as C"))
    (fun () -> Codegen.linearize k renderer)

let operations =
  let kernels =
    List.filter_map
      (fun op -> Option.map (fun k -> (op, k)) (kernel_of op))
      (Op.Set.to_list Op.Set.all)
  in
  let op = Testable.make ~pp:Op.pp ~equal:Op.equal in
  let refused (name, renderer) =
    let calls =
      ( Op.Native,
        Printf.sprintf
          "a kernel in %s instructions can't make this call of an address" name
      )
    and tables =
      ( Op.Binary,
        name ^ "'s kernels hold no table: pass its bytes as an argument" )
    in
    if (renderer : Renderer.t).has_local then [ tables; calls ]
    else
      [
        (Op.Special, "cannot limit dim dims=(2), max_sizes=(1, 0, 0)");
        (Wmma, "no tensor core available");
      ]
  in
  group "operations"
    [
      test "each kernel of the list holds its operation" (fun () ->
          (* A GPU that selects nothing keeps what lowering makes. *)
          let target = Kernel_calls.target_of_string "CUDA:NVIDIA:sm_89" in
          let gpu =
            Renderer.v ~tensor_cores:(Tc.cuda "sm_89") ~packed_args:true target
          in
          let holds (op, k) =
            List.exists
              (fun k -> List.exists (Ops.is op) (Ops.toposort ~calls:Enter k))
              [ k; Codegen.linearize k gpu ]
          in
          equal (list op) []
            (List.map fst (List.filter (fun k -> not (holds k)) kernels)));
      cases "every set compiles each, or refuses it by name" ~id:fst sets
        (fun (target, renderer) ->
          let name = set_of target in
          let refusal (op, k) =
            match Selection_kernels.compile renderer k with
            | (_ : Ops.t) -> None
            | exception Invalid_argument why -> Some (op, why)
          in
          equal
            (list (pair op string))
            (refused (name, renderer))
            (List.filter_map refusal kernels));
      cases "a function named as an instruction is refused" ~id:fst sets
        (functions (List.map snd kernels));
      cases "a call of C code names the setting that compiles it" ~id:fst sets
        calls_c;
    ]

let () =
  exit
    (run "Tolk.Isa"
       [
         registers;
         runs;
         instructions;
         ready;
         readied;
         meetings;
         programs;
         operations;
       ])
