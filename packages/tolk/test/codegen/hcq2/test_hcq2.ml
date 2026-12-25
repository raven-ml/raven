open Windtrap
open Tolk
open Kernel_calls

let rejects f = raises_match (Exn.invalid_arg ?sub:None) f
let uop = Uops.uop
let uops = list Uops.uop

let estimates =
  let equal (e0 : Ops.estimates) (e1 : Ops.estimates) =
    Shape.Sint.equal e0.ops e1.ops
    && Shape.Sint.equal e0.lds e1.lds
    && Shape.Sint.equal e0.mem e1.mem
  in
  Testable.make ~pp:Ops.pp_estimates ~equal

let counts ops lds mem : Ops.estimates =
  { ops = Int ops; lds = Int lds; mem = Int mem }

(* Kernels and calls *)

(* The kernel that stores [x * n] into slot 0, [n] a variable read by name. *)
let scaled_kernel variables =
  let out = buffer 0 1 in
  let product =
    List.fold_left
      (fun acc v -> Ops.mul acc (Ops.cast v Dtype.Float32))
      (Ops.float ~dtype:Float32 2.)
      variables
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"scaled" ())
    [ Ops.store (Ops.index out [ Ops.int 0 ]) product ]

let n = Ops.variable ~dtype:Int32 "n" (`Int Bigint.one) (`Int (Bigint.of_int 8))
let m = Ops.variable ~dtype:Int32 "m" (`Int Bigint.one) (`Int (Bigint.of_int 8))
let bound v x = Shape.bind v (`Int (Bigint.of_int x))
let loop = Ops.range ~axis_type:Loop (Int 4) [ 100 ]
let custom_call args = Ops.call (Ops.native (Ops.Symbol "f")) args

(* Recorded schedules *)

(* The schedule [name], its kernels compiled to x86-64's instructions, whose
   blocks the calls' arguments bound. *)
let compiled name =
  let target = target_of_string "CPU:X86:x86_64,x86-64-v3" in
  Compile.lower_and_compile
    ~targets:(fun _ -> target)
    (Golden.sink ("../compile/" ^ name ^ ".golden"))

(* A cell's values separated by spaces, [-] for none. *)
let words cell = if cell = "-" then [] else String.split_on_char ' ' cell

let var_vals cell =
  List.map
    (fun w ->
      match String.split_on_char '=' w with
      | [ k; v ] -> (k, int_of_string v)
      | _ -> invalid_arg ("no binding " ^ w))
    (words cell)

let position call u =
  let rec find i = function
    | s :: _ when s == u -> Printf.sprintf "%%%d" i
    | _ :: rest -> find (i + 1) rest
    | [] -> Format.asprintf "%a" Ops.pp_arg (Ops.arg u)
  in
  find 0 (Ops.src call)

(* A free variable by its name, a bound value, a bound variable's included, by
   its value. *)
let variable u =
  match Ops.arg u with
  | Param { bound = Some x; _ } ->
      Format.asprintf "%a" Dtype.pp_const (x :> Dtype.const)
  | Param { name = Some name; _ } -> name
  | Const c -> Format.asprintf "%a" Dtype.pp_const c
  | _ -> Format.asprintf "%a" Ops.pp_arg (Ops.arg u)

(* A kernel argument: a buffer as its position in [call], a scalar as
   {!variable} says. *)
let kernel_arg call u =
  if Ops.addrspace u = Some Alu || Ops.op u = Const then variable u
  else position call u

let recorded_call cell =
  List.nth (Ops.src (compiled (cell "program"))) (int_of_string (cell "call"))

let reads_as_recorded cell =
  let call = recorded_call cell and var_vals = var_vals (cell "var_vals") in
  let bufs = Hcq2.get_call_arg_uops call in
  let body = Ops.body call in
  let e = Hcq2.estimate_uop call in
  let ints = List.map string_of_int in
  equal (list string) ~msg:"bufs"
    (words (cell "bufs"))
    (List.map (position call) bufs);
  if Op.equal (Ops.op body) Program then
    equal (list string) ~msg:"args"
      (words (cell "args"))
      (List.map (kernel_arg call) (Hcq2.get_call_kernel_args call body));
  equal (list string) ~msg:"estimates"
    [ cell "ops"; cell "lds"; cell "mem" ]
    (ints
       (List.map (fun s -> Shape.sym_infer s var_vals) [ e.ops; e.lds; e.mem ]))

let recorded_calls =
  group
    "calls › read each call of a recorded schedule as its golden states: its \
     buffers, arguments and cost"
    [
      Golden.cases "../compile/calls.golden" ~key:[ "program"; "call" ]
        reads_as_recorded;
    ]

(* Calls *)

let arguments =
  group "get_call_arg_uops"
    [
      test "is a call's storage arguments in order, without its scalar ones"
        (fun () ->
          let a = storage 4 and b = storage 4 in
          let trip = Ops.O.((loop * int 2) + int 1) in
          let call =
            Ops.call
              (program (scaled_kernel [ n ]))
              [ a; bound m 3; b; n; trip ]
          in
          equal uops [ a; b ] (Hcq2.get_call_arg_uops call));
      test "is empty for a call of no argument" (fun () ->
          equal uops [] (Hcq2.get_call_arg_uops (Ops.call (Ops.sink []) [])));
    ]

let kernel_args =
  group "get_call_kernel_args"
    [
      test "is the variable a call binds to each name, in the program's order"
        (fun () ->
          let prg = program (scaled_kernel [ n; m ]) in
          let a = storage 1 in
          let call = Ops.call prg [ a; bound m 5; bound n 2 ] in
          equal (list string) ~msg:"the program's parameters" [ "b0"; "n"; "m" ]
            (List.map
               (fun p ->
                 if Ops.addrspace p = Some Alu then variable p else "b0")
               (Shape.kernel_params prg));
          equal uops
            [ a; bound n 2; bound m 5 ]
            (Hcq2.get_call_kernel_args call prg));
      test "is the variable itself, at no slot, where the call leaves it free"
        (fun () ->
          let prg = program (scaled_kernel [ n; m ]) in
          let call = Ops.call prg [ storage 1; bound m 5 ] in
          match Hcq2.get_call_kernel_args call prg with
          | [ _; free; five ] ->
              equal string "n" (variable free);
              equal int (-1)
                (match Ops.arg free with Param p -> p.slot | _ -> -2);
              equal uop (bound m 5) five
          | us -> failf "three values, not %d" (List.length us));
      test "is the call's argument in the slot of a scalar parameter" (fun () ->
          let index = Shape.param ~addrspace:Alu 1 Int32 in
          let prg = program (scaled_kernel [ n; index ]) in
          let trip = Ops.O.((loop * int 2) + int 1) and a = storage 1 in
          let call = Ops.call prg [ a; trip; bound n 4 ] in
          equal uops [ a; trip; bound n 4 ] (Hcq2.get_call_kernel_args call prg));
      test "is each buffer's argument for a program of no variable" (fun () ->
          let prg = program (scaled_kernel []) and a = storage 1 in
          equal uops [ a ] (Hcq2.get_call_kernel_args (Ops.call prg [ a ]) prg));
    ]

(* A nameless scalar parameter of [slot]. *)
let nameless slot = Shape.param ~addrspace:Alu slot Int32

let symbolic = function
  | Ops.Sym u -> u
  | Int n -> failf "%d, where a symbolic size is expected" n

(* [Hcq2.call_values call] of the symbolic size [u]. *)
let passed call u = symbolic (Hcq2.call_values call (Sym u))

let values =
  group "call_values"
    [
      test "replaces a nameless parameter by the call's argument in its slot"
        (fun () ->
          let trip = Ops.O.((loop * int 2) + int 1) in
          let call = Ops.call (program plus_one) [ storage 1; trip ] in
          equal uop
            Ops.O.(trip * int 3)
            (passed call Ops.O.(nameless 1 * int 3)));
      test "replaces a variable by the variable the call binds to its name"
        (fun () ->
          let call = Ops.call (program (scaled_kernel [ n ])) [ bound n 4 ] in
          equal uop Ops.O.(bound n 4 + int 1) (passed call Ops.O.(n + int 1)));
      test "replaces a variable the call leaves free by the run's, at slot -1"
        (fun () ->
          let call = Ops.call (program (scaled_kernel [ n ])) [ storage 1 ] in
          match Ops.arg (passed call n) with
          | Param p ->
              equal (pair (option string) int) (Some "n", -1) (p.name, p.slot)
          | _ -> fail "n is replaced by a parameter");
      test "raises Failure for a nameless slot past the call's arguments"
        (fun () ->
          let call = Ops.call (program plus_one) [ storage 1 ] in
          raises_match (Exn.failure ?sub:None) (fun () ->
              passed call (nameless 3)));
      test "raises Invalid_argument for a negative nameless slot" (fun () ->
          let call = Ops.call (program plus_one) [ storage 1 ] in
          rejects (fun () -> passed call (nameless (-2))));
    ]

let costs =
  group "estimate_uop"
    [
      test "is a program's kernel estimates" (fun () ->
          let prg = program plus_one in
          let expected =
            match Ops.arg (Ops.nth prg 0) with
            | Kernel { estimates = Some e; _ } -> e
            | _ -> fail "a compiled kernel holds its estimates"
          in
          equal estimates expected
            (Hcq2.estimate_uop (Ops.call prg [ storage 4; storage 4 ])));
      test
        "is nothing for a program whose kernel holds no estimates, as \
         tinygrad's" (fun () ->
          let prg = program plus_one in
          let bare = Ops.replace ~src:(plus_one :: List.tl (Ops.src prg)) prg in
          equal estimates (counts 0 0 0)
            (Hcq2.estimate_uop (Ops.call bare [ storage 4; storage 4 ])));
      test "binds a kernel's scalar parameters to what the call passes"
        (fun () ->
          let iters = Ops.Sym (nameless 1) in
          let sized =
            Ops.sink
              ~kernel:
                (Ops.kernel_info
                   ~estimates:{ ops = iters; lds = Int 0; mem = Int 0 }
                   ())
              []
          in
          let prg = program plus_one in
          let prg = Ops.replace prg ~src:(sized :: List.tl (Ops.src prg)) in
          let call = Ops.call prg [ storage 4; bound n 4 ] in
          equal uop (bound n 4) (symbolic (Hcq2.estimate_uop call).ops));
      test "sees a call through its afters" (fun () ->
          let call = copy_call (storage 4) (storage 4) in
          equal estimates (Hcq2.estimate_uop call)
            (Hcq2.estimate_uop (Ops.after call [ storage 1 ])));
      test "is a copy's bytes, loaded and stored and touched" (fun () ->
          equal estimates (counts 0 24 24)
            (Hcq2.estimate_uop
               (copy_call (storage ~dtype:Int16 12) (storage ~dtype:Int16 12))));
      test "is nothing for any other call" (fun () ->
          equal estimates (counts 0 0 0)
            (Hcq2.estimate_uop (custom_call [ storage 4 ])));
    ]

let () =
  exit
    (run "Tolk.Hcq2" [ recorded_calls; arguments; kernel_args; values; costs ])
