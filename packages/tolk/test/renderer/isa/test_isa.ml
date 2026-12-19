(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Isa: the registers and instructions every instruction set
   shares, and the kernels its pre_isel_matcher readies, run in a toy one. *)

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
let defined u = Option.map fst (List.nth_opt (Isa.register_choices u) 0)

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
            (List.map snd (Isa.register_choices u)));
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
          let second = List.nth (Isa.register_choices u) 1 in
          equal (list Uops.uop) [ Isa.reg 2 ] (snd second));
      test "an instruction given none defines none, whatever it returns"
        (fun () ->
          let defines_none u =
            equal (list Uops.uop) [] (Isa.regs u);
            equal register None (Isa.vdef u)
          in
          defines_none (Ops.ins (i32 1) "imm" []);
          defines_none (Ops.ins ~dtype:Void (made (-1)) "cmp" [ i32 1 ]));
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
            (list (pair Uops.uop (list Uops.uop)))
            [ (r, [ r ]) ]
            (Isa.register_choices u));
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

(* Instructions given registers *)

let with_registers u =
  let ctx = Isa.linear_ctx [ made (-1); made (-2) ] in
  Isa.with_registers ctx (fun _ -> choices) u

let taken u = List.map snd (Isa.register_choices u)

let given =
  group "with_registers"
    [
      test "a value without a register takes one of those given" (fun () ->
          let u, lines =
            with_registers (Ops.ins ~dtype:Float32 (made (-1)) "CAST" [ i32 3 ])
          in
          equal (list Uops.uop) [ u ] lines;
          equal (list (list Uops.uop)) [ choices ] (taken u);
          equal Dtypes.dtype Float32 (Ops.dtype u);
          equal (option string) (Some "CAST") (Isa.code u);
          equal (list Uops.uop) [ made (-1); i32 3 ] (Ops.src_without_body u));
      test "one_of states the registers it takes, each its own" (fun () ->
          let one = [ Isa.reg 0 ] and two = [ Isa.reg 2 ] in
          let regs = [ Isa.one_of one; Isa.one_of two ] in
          let u, _ = with_registers (Ops.ins ~regs (made (-1)) "div" []) in
          equal (list (list Uops.uop)) [ one; two ] (taken u);
          match Isa.register_choices u with
          | [ (r0, _); (r1, _) ] -> not_equal Uops.uop r0 r1
          | _ -> fail "two registers");
      test "a register an instruction has is kept" (fun () ->
          equal
            (pair Uops.uop (list Uops.uop))
            (made (-1), [ made (-1) ])
            (with_registers (made (-1))));
      test "an instruction that returns nothing is given none" (fun () ->
          let u = Ops.ins ~dtype:Void (made (-1)) "st" [ made (-2) ] in
          equal (pair Uops.uop (list Uops.uop)) (u, [ u ]) (with_registers u));
      test "the compare an instruction reads is the line before it" (fun () ->
          let flags = Ops.ins ~dtype:Void (made (-1)) "cmp" [ made (-2) ] in
          let u, lines =
            with_registers (Ops.ins (made (-1)) "sel" [ made (-2); flags ])
          in
          equal (list Uops.uop) [ flags; u ] lines);
      test "a jump has no line before it" (fun () ->
          let start = Isa.label (Ops.range (Int 2) [ 0 ]) in
          let back = Ops.ins ~dtype:Void start "jmp" [] in
          equal
            (pair Uops.uop (list Uops.uop))
            (back, [ back ]) (with_registers back));
    ]

(* Kernels

   Each runs in the toy instruction set and writes what it computes. *)

let machine = { Toy.general = 18; vector = 4 }
let toy = Toy.renderer ~wrap:Allocation.checked machine

(* The last value stored at each element. *)
let left (trace : Toy.store list) =
  let last = Hashtbl.create 64 in
  List.iter
    (fun (s : Toy.store) -> Hashtbl.replace last (s.slot, s.element) s.value)
    trace;
  Hashtbl.fold (fun (slot, i) x acc -> (slot, i, x) :: acc) last []
  |> List.sort (fun (s, i, _) (s', i', _) -> compare (s, i) (s', i'))

let written k =
  let prg = Codegen.linearize k toy in
  left (Toy.run ~inputs:(Kernel_opts.inputs k) (Ops.src (Ops.nth prg 1)))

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
      ("as it is", []);
      ("four sums at once", [ split 0 4 Upcast ]);
      ("four steps a trip", [ split 1 4 Upcast ]);
      ("both", [ split 0 4 Upcast; split 1 4 Upcast ]);
    ]
  in
  let table dt =
    cases (Format.asprintf "a sum of products of %a" Dtype.pp dt) ~id:fst opts
      (fun (_, opts) ->
        let k = weighted dt opts in
        equal (list Kernel_opts.write) (Kernel_opts.writes k) (written k))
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
let placed k =
  let slots =
    let n = ref (-1) in
    fun () ->
      decr n;
      !n
  in
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:slots
    (Isa.place_register_buffers slots k)
    (Before_sources Isa.pre_isel_matcher)
  |> Ops.toposort ~calls:Skip
  |> List.filter (Ops.is Op.Buffer)
  |> List.map (fun u -> (Option.get (Ops.addrspace u), Shape.max_numel u))
  |> List.sort compare

let addrspace = Testable.make ~equal:( = ) ~pp:Dtype.pp_addr_space
let lowered k = Codegen.full_rewrite_to_sink k toy

let buffers msg expected k =
  equal (list (pair addrspace int)) ~msg expected (placed k)

let readied =
  group "readies a kernel"
    (sums
    @ [
        test "a gated load reads nothing where its gate fails" (fun () ->
            values "values" [ 0; 1; 0; 0 ] gated_load;
            buffers "a slot for the alternative"
              [ (Local, 1) ]
              (lowered gated_load));
        test "a gated store writes nothing where its gate fails" (fun () ->
            values "values" [ 5; 5; 5 ] gated_store;
            buffers "a slot to write over" [ (Local, 1) ] (lowered gated_store));
        test "a gated access of a register selects its value" (fun () ->
            values "read" [ 3; 3 ] (gated_registers 3);
            values "not read" [ 3; 0 ] (gated_registers 2);
            buffers "no slot" [ (Reg, 1) ] (lowered (gated_registers 3)));
        test "registers indexed by a loop are on the stack" (fun () ->
            buffers "storage" [ (Local, 4) ] indexed_registers;
            values "values" [ 1; 2; 3; 1 ] indexed_registers);
        test "each run of registers read and stored apart is a register"
          (fun () ->
            let k = window_registers [ (0, 1); (1, 2) ] in
            buffers "storage" [ (Reg, 1); (Reg, 2) ] k;
            values "values" [ 1; 1; 2 ] k);
        test "registers read across two runs are on the stack" (fun () ->
            let k = window_registers [ (2, 1); (0, 2) ] in
            buffers "storage" [ (Local, 3) ] k;
            values "values" [ 2; 1; 1 ] k);
        test "registers a call takes the address of are on the stack" (fun () ->
            buffers "storage" [ (Local, 2) ] passed_registers);
      ])

let () = exit (run "Tolk.Isa" [ registers; instructions; given; readied ])
