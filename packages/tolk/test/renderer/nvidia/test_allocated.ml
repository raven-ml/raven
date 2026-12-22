(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels listed by hand on virtual registers, given registers by allocation,
   checked, and run on a GPU: pairs of registers, predicates that overflow into
   general registers, and loads that leave some threads' registers alone. *)

open Windtrap
open Tolk
open Nvidia
open Listings
open On_gpu

(* Instructions

   One is named by its row. It reads its operands as the row has them, after the
   register it writes over where the row is tied. *)

let i32 n = Ops.int ~dtype:Int32 n

let ins ?(dtype = Dtype.Int32) regs name srcs =
  Ops.ins ~dtype ~regs (List.hd srcs) name (List.tl srcs)

let line name srcs = ins ~dtype:Void [] name srcs
let thread_registers n = List.init n (fun k -> Isa.reg (2 + k))
let predicates = List.init 6 (fun n -> Isa.reg (predicate n))

(* Registers of no file: allocation gives them to nothing. *)
let rz = Isa.reg zero
let stack = Isa.reg 1
let loop_test = Isa.reg (predicate 6)
let met = Isa.reg (convergence 0)
let lt = i32 1
let ne = i32 5
let none = i32 0
let is_predicate r = List.exists (( == ) r) predicates

(* The move of a unit into another of any file. *)
let move x r =
  match (is_predicate (Isa.rdef x), is_predicate r) with
  | false, false -> ins [ r ] "mov r, r" [ x ]
  | true, false -> ins [ r ] "iadd.x r, r, r, p, signs" [ rz; rz; x; none ]
  | false, true -> ins [ r ] "isetp.u32 p, r, imm, cmp" [ x; i32 0; ne ]
  | true, true ->
      let holds = Isa.reg always in
      ins [ r ] "plop3 p, p, p, p, imm" [ x; holds; holds; i32 0xf0 ]

let row_of u = Option.bind (Isa.code u) (Hashtbl.find_opt named)

let is_tied u =
  Option.fold (row_of u) ~none:false ~some:(fun r -> r.Listing.tied)

let moves x r =
  let part k = move (Isa.part x k) (Isa.part r k) in
  List.init (Isa.units r) part

(* A loop's end jumps back to the label of its body. *)
let after_allocation u =
  match (Ops.op u, Isa.regs u, Ops.src_without_body u) with
  | Op.End, _, body :: _ -> Some (u, [ line "bra label" [ body ] ])
  | _, [ r ], [ x ] when Isa.is_copy u -> Some (u, [ move x r ])
  | _, [ r ], x :: _ when is_tied u && Isa.rdef x != r ->
      Some (u, moves (Isa.rdef x) r @ [ u ])
  | _ -> None

let rules f =
  let open Ops.Pattern_matcher in
  let rule op =
    let u = Ops.Upat.op op ~name:"u" ~allow_any_len:true in
    rule_ctx u (fun ctx m -> f ctx (m "u"))
  in
  fold (fun () -> [ rule Op.Call; rule Op.End ])

let ready ~choices ctx u =
  if Ops.is Op.Call u then Some (Isa.listed ~choices ctx u) else None

(* The set of [general] general registers, and the bytes of its last frame. *)
let isa general =
  let frame = ref 0 in
  let file = { Isa.registers = thread_registers general; overflow = Frame } in
  let choices _ = file.registers in
  let assign_spill_slot (ctx : Isa.linear_ctx) _ =
    let slot = ctx.stack_size in
    ctx.stack_size <- slot + 4;
    slot
  in
  let enter (ctx : Isa.linear_ctx) lines =
    frame := (ctx.stack_size + 15) / 16 * 16;
    let top = ins [ stack ] "mov r, c[]" [ i32 0x28 ] in
    let below = [ stack; i32 (- !frame); rz; none ] in
    top :: ins [ stack ] "iadd3 r, r, imm, r, signs" below :: lines
  in
  ( frame,
    {
      Isa.isel_matcher = (fun _ -> Ops.Pattern_matcher.fold (fun () -> []));
      reads_lanes = false;
      pre_regalloc_matcher = rules (ready ~choices);
      files =
        Fun.const [ { Isa.registers = predicates; overflow = Into file }; file ];
      guards = true;
      parts = (fun _ _ -> false);
      choices;
      writes = (fun u -> if is_tied u then Over_first else Over_any);
      assign_spill_slot;
      spill = (fun slot r -> line "stl.b32 r, imm, r" [ stack; i32 slot; r ]);
      fill = (fun slot r -> ins [ r ] "ldl.b32 r, r, imm" [ stack; i32 slot ]);
      from_memory = (fun _ _ _ -> None);
      insert_linearized = enter;
      post_regalloc_matcher = rules (fun _ u -> after_allocation u);
      asm = (fun _ _ -> "");
    } )

(* The lines of an allocated list. *)
let listing lines =
  let labels = Ops.Tbl.create 4 in
  let label u =
    match Ops.Tbl.find_opt labels u with
    | Some n -> n
    | None ->
        let n = Ops.Tbl.length labels in
        Ops.Tbl.replace labels u n;
        n
  in
  let arg u =
    match Isa.vdef u with
    | Some r -> Register (Ops.param_arg_of r).slot
    | None when Ops.is_literal u -> (
        match Ops.value u with
        | `Int n -> Immediate (Bigint.to_int n)
        | _ -> fail "an operand is no integer")
    | None -> Label (label u)
  in
  let listed u =
    let srcs = Ops.src_without_body u in
    match row_of u with
    | Some { operands = []; _ } as row ->
        Some (Listing.Ins (Option.get row, []))
    | Some row ->
        let read = if row.tied then List.tl srcs else srcs in
        Some (Listing.Ins (row, List.map arg (Isa.regs u @ read)))
    | None when Isa.is_label u -> Some (Mark (label (List.hd srcs)))
    | None -> None
  in
  List.filter_map listed (List.filter (Ops.is Op.Call) lines)

(* [lines], each after the parts of registers that it reads: a list has a node
   after its sources. *)
let with_parts lines =
  let parts u = List.filter (Ops.is Op.Shrink) (Ops.src_without_body u) in
  List.concat_map (fun u -> parts u @ [ u ]) lines |> Ops.dedup_nodes

(* [lines] on [general] registers, allocated and checked. *)
let kernel ~params general lines =
  let frame, isa = isa general in
  let lines = with_parts (lines (isa.choices rz)) in
  (* Its comparisons write predicates, and no line sets a flag. *)
  let sets_flags = Fun.const false in
  let _, lines = Allocation.allocate ~sets_flags isa lines in
  let lines = listing lines in
  { params; stack = !frame; shared = 0; lines }

(* Lines that kernels share *)

let pairs general = Toy.aligned 2 general
let one = Isa.one_of
let predicate_ = Isa.one_of predicates

(* The thread's index, and the lines that find its element of each buffer, of
   the bytes that [sizes] gives. *)
let elements general sizes =
  let thread = ins [ one general ] "s2r r, sr" [ i32 tid ] in
  let element param bytes =
    let size = ins [ one general ] "mov r, imm" [ i32 bytes ] in
    let from = i32 (params_at + (8 * param)) in
    let at = [ one (pairs general) ] in
    (size, ins at "imad.wide.u32 r64, r, r, c[]" [ thread; size; from ])
  in
  let found = List.mapi element sizes in
  ( thread,
    List.map snd found,
    thread :: List.concat_map (fun (size, at) -> [ size; at ]) found )

let load64 general at =
  ins [ one (pairs general) ] "ldg.b64 r64, r64, imm" [ at; i32 0 ]

let load32 general at = ins [ one general ] "ldg.b32 r, r64, imm" [ at; i32 0 ]
let store name at x = line name [ at; i32 0; x ]
let store64 = store "stg.b64 r64, imm, r64"
let store32 = store "stg.b32 r64, imm, r"

let is_not_zero x =
  ins [ predicate_ ] "isetp.u32 p, r, imm, cmp" [ x; none; ne ]

let stop = line "exit" [ none ]

(* [x + y] of 64 bits: its lines, and its halves in the registers given. *)
let add64 (low, high) x y =
  let half k = [ Isa.part x k; Isa.part y k ] in
  let l =
    ins [ low; predicate_ ] "iadd.co r, p, r, r, signs" (half 0 @ [ none ])
  in
  let carry = Isa.result l 1 in
  let h = ins [ high ] "iadd.x r, r, r, p, signs" (half 1 @ [ carry; none ]) in
  (l, h)

let joined general l h = Isa.join Uint64 ~reg:(one (pairs general)) [ l; h ]

(* Kernels

   Each thread reads its element of the buffers after the outputs. *)

(* [out = a + b]. *)
let add_kernel general =
  match elements general [ 8; 8; 8 ] with
  | _, [ out; a; b ], found ->
      let x = load64 general a and y = load64 general b in
      let l, h = add64 (one general, one general) x y in
      let sum = joined general l h in
      found @ [ x; y; l; h; sum; store64 out sum; stop ]
  | _ -> assert false

(* [out = if flag <> 0 then a else b], then [b], where a thread whose flag is
   zero has no address to load [a] from. *)
let guarded_kernel general =
  match elements general [ 8; 8; 8; 8; 4 ] with
  | _, [ out; kept; a; b; flags ], found ->
      let y = load64 general b and p = is_not_zero (load32 general flags) in
      let flag = List.nth (Ops.src_without_body p) 0 in
      let half k =
        ins [ one general ] "sel r, r, r, p" [ Isa.part a k; rz; p ]
      in
      let l = half 0 and h = half 1 in
      let at = joined general l h in
      let x =
        ins
          [ one (pairs general) ]
          "ldg.b64 r64, r64, imm, when, p" [ y; at; none; none; p ]
      in
      found @ [ y; flag; p; l; h; at; x; store64 out x; store64 kept y; stop ]
  | _ -> assert false

(* Eight conditions that hold at once: bit [k] of [a] is set. The fourth is
   stored as a byte, and [out] is the sum of [3 ** k] over those that hold. *)
let conditions = 8
let weight k = int_of_float (3. ** float_of_int k)

let predicates_kernel general =
  match elements general [ 1; 4; 4 ] with
  | _, [ fourth; out; a ], found ->
      let x = load32 general a in
      let set k =
        let bit = [ x; i32 (1 lsl k); rz; i32 0xc0 ] in
        let bit = ins [ one general ] "lop3 r, r, imm, r, imm" bit in
        (bit, is_not_zero bit)
      in
      let sets = List.init conditions set in
      let byte = Isa.copy ~reg:(one general) (snd (List.nth sets 3)) in
      let start = ins [ one general ] "mov r, r" [ rz ] in
      let add (sum, lines) (k, (_, p)) =
        let more = [ sum; i32 (weight k); rz; none ] in
        let more = ins [ one general ] "iadd3 r, r, imm, r, signs" more in
        let next = ins [ one general ] "sel r, r, r, p" [ more; sum; p ] in
        (next, lines @ [ more; next ])
      in
      let numbered = List.mapi (fun k set -> (k, set)) sets in
      let sum, lines = List.fold_left add (start, []) numbered in
      found @ [ x ]
      @ List.concat_map (fun (bit, p) -> [ bit; p ]) sets
      @ [ byte; store "stg.u8 r64, imm, r" fourth byte; start ]
      @ lines
      @ [ store32 out sum; stop ]
  | _ -> assert false

(* [out = a + n * b] in [n] trips, [n] a thread's own from 0 on, then [a]. The
   threads that leave wait for the others. *)
let loop_kernel general =
  match elements general [ 8; 8; 8; 8; 4 ] with
  | _, [ out; kept; a; b; trips ], found ->
      let x = load64 general a and y = load64 general b in
      let trips = load32 general trips in
      let sum = Isa.vreg (-1) Uint64 (pairs general) in
      let trip = Isa.vreg (-2) Int32 general in
      let l, h = add64 (Isa.part sum 0, Isa.part sum 1) sum y in
      let next = [ trip; i32 1; rz; none ] in
      let range = Ops.range (Int 2) [ 0 ] in
      let body = Ops.v Op.Noop ~arg:(String "body") in
      let over = Ops.v Op.Noop ~arg:(String "over") in
      List.concat
        [
          found;
          [ x; y; trips; Isa.copy ~reg:sum x ];
          [ ins [ trip ] "mov r, r" [ rz ] ];
          [ line "bssy b, label" [ met; over ]; range; Isa.label body ];
          [ ins [ loop_test ] "isetp.u32 p, r, r, cmp" [ trip; trips; lt ] ];
          [ line "bra label, when, p" [ range; i32 1; loop_test ] ];
          [ l; h; ins [ trip ] "iadd3 r, r, imm, r, signs" next ];
          [ Ops.end_ body [ range ]; Isa.label range ];
          [ line "bsync b" [ met ]; Isa.label over ];
          [ store64 out sum; store64 kept x; stop ];
        ]
  | _ -> assert false

(* Launches *)

let threads = 64

(* [lines] on many registers, where nothing is stored in the frame, and on so
   [few] that something is, write [want] of what [gen] draws in the outputs,
   which start with other bytes. *)
let writes name ~few lines ~sizes gen ~given ~want device =
  let on (id, general) =
    let kernel =
      lazy (kernel ~params:(List.map (fun _ -> 8) sizes) general lines)
    in
    let loaded = lazy (load (device ()) (Lazy.force kernel)) in
    prop ~count:10
      (Printf.sprintf "%s in %s registers" name id)
      (Gen.array ~size:(Gen.constant threads) gen)
      (fun xs ->
        let { stack; _ } = Lazy.force kernel in
        equal bool ~msg:"a frame" (general = few) (stack > 0);
        let d = device () and loaded = Lazy.force loaded in
        let each f = String.concat "" (List.map f (Array.to_list xs)) in
        let want = List.map each want in
        let blank s = buffer d (String.map (fun _ -> '\xa5') s) in
        let outs = List.map blank want in
        let ins = List.map (fun f -> buffer d (each f)) given in
        launch d loaded ~blocks:1 ~threads ~params:"" (outs @ ins);
        List.iter2 (fun w out -> equal string w (contents out)) want outs)
  in
  List.map on [ ("many", 40); ("few", few) ]

let word32 n = String.sub (word64 (Int64.of_int n)) 0 4
let int32 = Gen.int_range 0 0xffff_ffff

let laws device =
  let d = lazy (device ()) in
  let device () = Lazy.force d in
  List.concat_map
    (fun f -> f device)
    [
      writes "a sum of 64 bits with its carry" ~few:6 add_kernel
        ~sizes:[ 8; 8; 8 ]
        Gen.(pair int64 int64)
        ~given:[ (fun (a, _) -> word64 a); (fun (_, b) -> word64 b) ]
        ~want:[ (fun (a, b) -> word64 (Int64.add a b)) ];
      writes "a load that some threads skip" ~few:8 guarded_kernel
        ~sizes:[ 8; 8; 8; 8; 4 ]
        Gen.(triple int64 int64 (int_range 0 2))
        ~given:
          [
            (fun (a, _, _) -> word64 a);
            (fun (_, b, _) -> word64 b);
            (fun (_, _, flag) -> word32 flag);
          ]
        ~want:
          [
            (fun (a, b, flag) -> word64 (if flag <> 0 then a else b));
            (fun (_, b, _) -> word64 b);
          ];
      writes "more conditions than predicates" ~few:6 predicates_kernel
        ~sizes:[ 1; 4; 4 ] int32 ~given:[ word32 ]
        ~want:
          [
            (fun x -> String.make 1 (Char.chr ((x lsr 3) land 1)));
            (fun x ->
              let term k = (x lsr k) land 1 * weight k in
              word32 (List.fold_left ( + ) 0 (List.init conditions term)));
          ];
      writes "a loop that threads leave in turn" ~few:8 loop_kernel
        ~sizes:[ 8; 8; 8; 8; 4 ]
        Gen.(triple int64 int64 (int_range 0 20))
        ~given:
          [
            (fun (a, _, _) -> word64 a);
            (fun (_, b, _) -> word64 b);
            (fun (_, _, n) -> word32 n);
          ]
        ~want:
          [
            (fun (a, b, n) -> word64 Int64.(add a (mul b (of_int n))));
            (fun (a, _, _) -> word64 a);
          ];
    ]

let () = exit (run "Tolk.Nvidia allocated" (on_each laws))
