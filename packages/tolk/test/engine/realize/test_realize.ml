open Windtrap
open Tolk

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

(* Targets *)

let target ?(arch = "x86_64,x86-64") device renderer =
  { Helpers.Target.device; renderer; arch; interface = ""; indices = "" }

let clang = target "CPU" ""

(* Every device's target, [clang], for which the test skips where Clang compiles
   nothing. *)
let targets _ =
  Clang.here clang.arch;
  clang

(* A renderer whose binary is its source's bytes, for the calls built here. *)
let uncompiled =
  Renderer.with_compiler (Renderer.Compiler.v Fun.id) (Cstyle.clang clang)

(* Kernels and calls *)

let buffer ?(dtype = Dtype.Float32) slot n =
  Shape.param ~shape:[ Int n ] slot dtype

(* The kernel that stores [f] of each element of slot [src] (default [1]) into
   slot 0. *)
let map_kernel ?(name = "map") ?(beam = 0) ?(n = 4) ?(src = 1) f =
  let out = buffer 0 n and inp = buffer src n in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let store = Ops.store (Ops.index out [ i ]) (f (Ops.index inp [ i ])) in
  Ops.sink ~kernel:(Ops.kernel_info ~name ~beam ()) [ Ops.end_ store [ i ] ]

let plus_one = map_kernel (fun x -> Ops.add x (Ops.float ~dtype:Float32 1.))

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

let program kernel = Codegen.to_program kernel uncompiled
let n = Ops.variable ~dtype:Int32 "n" (`Int Bigint.one) (`Int (Bigint.of_int 8))
let m = Ops.variable ~dtype:Int32 "m" (`Int Bigint.one) (`Int (Bigint.of_int 8))
let bound v x = Shape.bind v (`Int (Bigint.of_int x))
let loop = Ops.range ~axis_type:Loop (Int 4) [ 100 ]

let storage ?(device = "CPU") ?(dtype = Dtype.Float32) n =
  Ops.new_buffer device n dtype

let linear calls = Ops.v Linear ~src:calls
let custom_call args = Ops.call (Ops.custom_function "f" []) args

let program_info prg =
  match Ops.arg prg with
  | Program p -> p
  | _ -> invalid_arg "a program holds its program information"

let calls_of l = List.map Ops.without_after (Ops.src l)
let body_of call = Ops.nth call 0

(* The graph a compiled schedule is compared with: each program's binary its
   source's bytes, as the goldens record them. *)
let as_recorded linear = Uops.binaries_as_sources linear

(* Recorded schedules *)

let programs =
  [
    "add";
    "sum";
    "two_outputs";
    "assign";
    "custom_kernel";
    "custom_kernel_scalar";
    "precompiled_scalar";
    "copy";
    "copy_view";
    "copy_big";
    "copy_variable";
    "variable_shrink";
    "variable_two";
  ]

let schedule name = Golden.sink (name ^ ".golden")
let compiled name = Golden.sink (name ^ "_compiled.golden")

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

(* A free variable by its name, a bound value, a bound variable's included,
   by its value. *)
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

let in_colour f = Setting.context [ B (Setting.no_color, false) ] f

(* The goldens were recorded without colour, which kernel names carry. *)
let plain f = Setting.context [ B (Setting.no_color, true) ] f

let reads_as_recorded cell =
  let call = recorded_call cell and var_vals = var_vals (cell "var_vals") in
  let bufs = Realize.get_call_arg_uops call in
  let body = body_of call in
  let outs, ins = Realize.get_call_outs_ins call in
  let e = Realize.estimate_uop call in
  let ints = List.map string_of_int in
  equal (list string) ~msg:"bufs"
    (words (cell "bufs"))
    (List.map (position call) bufs);
  if Op.equal (Ops.op body) Program then
    equal (list string) ~msg:"args"
      (words (cell "args"))
      (List.map (kernel_arg call) (Realize.get_call_kernel_args call body));
  equal (list string) ~msg:"outs" (words (cell "outs")) (ints outs);
  equal (list string) ~msg:"ins" (words (cell "ins")) (ints ins);
  equal string ~msg:"name" (cell "name")
    (in_colour (fun () -> Realize.get_call_name ~var_vals call bufs));
  equal (list string) ~msg:"estimates"
    [ cell "ops"; cell "lds"; cell "mem" ]
    (ints
       (List.map (fun s -> Shape.sym_infer s var_vals) [ e.ops; e.lds; e.mem ]))

let recorded_calls =
  group
    "calls › read each call of a recorded schedule as its golden states: its \
     buffers, arguments, writes, reads, name and cost"
    [ Golden.cases "calls.golden" ~key:[ "program"; "call" ] reads_as_recorded ]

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
          equal uops [ a; b ] (Realize.get_call_arg_uops call));
      test "is empty for a call of no argument" (fun () ->
          equal uops []
            (Realize.get_call_arg_uops (Ops.call (Ops.sink []) [])));
    ]

let kernel_args =
  group "get_call_kernel_args"
    [
      test
        "is the variable a call binds to each name, in the program's order"
        (fun () ->
          let prg = program (scaled_kernel [ n; m ]) in
          let a = storage 1 in
          let call = Ops.call prg [ a; bound m 5; bound n 2 ] in
          equal (list string) ~msg:"the program's parameters"
            [ "b0"; "n"; "m" ]
            (List.map
               (fun p ->
                 if Ops.addrspace p = Some Alu then variable p else "b0")
               (Shape.kernel_params prg));
          equal uops
            [ a; bound n 2; bound m 5 ]
            (Realize.get_call_kernel_args call prg));
      test "is the variable itself, at no slot, where the call leaves it free"
        (fun () ->
          let prg = program (scaled_kernel [ n; m ]) in
          let call = Ops.call prg [ storage 1; bound m 5 ] in
          match Realize.get_call_kernel_args call prg with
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
          equal uops [ a; trip; bound n 4 ]
            (Realize.get_call_kernel_args call prg));
      test "is each buffer's argument for a program of no variable" (fun () ->
          let prg = program (scaled_kernel []) and a = storage 1 in
          equal uops [ a ]
            (Realize.get_call_kernel_args (Ops.call prg [ a ]) prg));
    ]

(* A nameless scalar parameter of [slot]. *)
let nameless slot = Shape.param ~addrspace:Alu slot Int32

let values =
  group "call_values"
    [
      test "replaces a nameless parameter by the call's argument in its slot"
        (fun () ->
          let trip = Ops.O.((loop * int 2) + int 1) in
          let call = Ops.call (program plus_one) [ storage 1; trip ] in
          equal uop
            Ops.O.(trip * int 3)
            (Realize.call_values call Ops.O.(nameless 1 * int 3)));
      test "replaces a variable by the variable the call binds to its name"
        (fun () ->
          let call = Ops.call (program (scaled_kernel [ n ])) [ bound n 4 ] in
          equal uop
            Ops.O.(bound n 4 + int 1)
            (Realize.call_values call Ops.O.(n + int 1)));
      test "replaces a variable the call leaves free by the run's, at slot -1"
        (fun () ->
          let call = Ops.call (program (scaled_kernel [ n ])) [ storage 1 ] in
          match Ops.arg (Realize.call_values call n) with
          | Param p ->
              equal (pair (option string) int) (Some "n", -1) (p.name, p.slot)
          | _ -> fail "n is replaced by a parameter");
      test "raises Failure for a nameless slot past the call's arguments"
        (fun () ->
          let call = Ops.call (program plus_one) [ storage 1 ] in
          raises_match (Exn.failure ?sub:None) (fun () ->
              Realize.call_values call (nameless 3)));
      test "raises Invalid_argument for a negative nameless slot" (fun () ->
          let call = Ops.call (program plus_one) [ storage 1 ] in
          rejects (fun () -> Realize.call_values call (nameless (-2))));
    ]

let outs_ins =
  group "get_call_outs_ins"
    [
      test "is a program's outputs and inputs" (fun () ->
          let prg = program plus_one in
          let info = program_info prg in
          equal
            (pair (list int) (list int))
            (info.outs, info.ins)
            (Realize.get_call_outs_ins (Ops.call prg [ storage 4; storage 4 ])));
      test "is the destination written and the source read for a copy"
        (fun () ->
          equal
            (pair (list int) (list int))
            ([ 0 ], [ 1 ])
            (Realize.get_call_outs_ins (Shape.store_call (storage 4) (storage 4))));
      test "is nothing for any other call" (fun () ->
          equal
            (pair (list int) (list int))
            ([], [])
            (Realize.get_call_outs_ins (custom_call [ storage 4 ])));
    ]

let names =
  group "get_call_name"
    [
      test "is a program's kernel name, as the kernel gives it" (fun () ->
          let call =
            Ops.call
              (program (map_kernel ~name:"plus one" Fun.id))
              [ storage 4; storage 4 ]
          in
          equal string "plus one"
            (Realize.get_call_name call (Realize.get_call_arg_uops call)));
      test "is a copy's size and devices, each cut to seven characters"
        (fun () ->
          let dst = storage ~device:"METAL:12345" 4
          and src = storage ~device:"CPU" 4 in
          let call = Shape.store_call dst src in
          equal string "copy       16 B, METAL:1 <- CPU    "
            (plain (fun () ->
                 Realize.get_call_name call (Realize.get_call_arg_uops call))));
      test "is in yellow" (fun () ->
          let call = Shape.store_call (storage 4) (storage 4) in
          in_colour (fun () ->
              equal string
                (Helpers.colored Yellow "copy       16 B,     CPU <- CPU    ")
                (Realize.get_call_name call (Realize.get_call_arg_uops call))));
      test "sizes a copy with the variables' values" (fun () ->
          let v =
            Ops.variable "v" (`Int Bigint.one) (`Int (Bigint.of_int 10))
          in
          let src = Shape.shrink (storage 10) [ Some (Int 0, Sym v) ] in
          let call =
            Shape.store_call (Shape.shrink (storage 10) [ Some (Int 0, Sym v) ]) src
          in
          equal string "copy       12 B,     CPU <- CPU    "
            (plain (fun () ->
                 Realize.get_call_name
                   ~var_vals:[ ("v", 3) ]
                   call
                   (Realize.get_call_arg_uops call))));
      test "raises Invalid_argument for any other call" (fun () ->
          let call = custom_call [ storage 4 ] in
          rejects (fun () ->
              Realize.get_call_name call (Realize.get_call_arg_uops call)));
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
            (Realize.estimate_uop (Ops.call prg [ storage 4; storage 4 ])));
      test
        "is nothing for a program whose kernel holds no estimates, as \
         tinygrad's" (fun () ->
          let prg = program plus_one in
          let bare = Ops.replace ~src:(plus_one :: List.tl (Ops.src prg)) prg in
          equal estimates (counts 0 0 0)
            (Realize.estimate_uop (Ops.call bare [ storage 4; storage 4 ])));
      test "sees a call through its afters" (fun () ->
          let call = Shape.store_call (storage 4) (storage 4) in
          equal estimates
            (Realize.estimate_uop call)
            (Realize.estimate_uop (Ops.after call [ storage 1 ])));
      test "is a copy's bytes, loaded and stored and touched" (fun () ->
          equal estimates (counts 0 24 24)
            (Realize.estimate_uop
               (Shape.store_call (storage ~dtype:Int16 12)
                  (storage ~dtype:Int16 12))));
      test "is nothing for any other call" (fun () ->
          equal estimates (counts 0 0 0)
            (Realize.estimate_uop (custom_call [ storage 4 ])));
    ]

(* Compiling *)

let recorded_compilation =
  group
    "lower_and_compile › compiles each recorded schedule as its golden states"
    (List.map
       (fun name ->
         Golden.graph (name ^ "_compiled.golden") (fun () ->
             plain (fun () ->
                 as_recorded
                   (Realize.lower_and_compile ~targets (schedule name)))))
       programs)

let compiled_bodies l = List.map (fun c -> Ops.op (body_of c)) (calls_of l)

(* The kernel that stores twice each float64 element of slot 1 into slot 0. *)
let doubled =
  let out = buffer ~dtype:Float64 0 4 and inp = buffer ~dtype:Float64 1 4 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let x = Ops.index inp [ i ] in
  let store = Ops.store (Ops.index out [ i ]) (Ops.add x x) in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"doubled" ()) [ Ops.end_ store [ i ] ]

let doubled_on d =
  let f64 () = storage ~device:d ~dtype:Float64 4 in
  linear [ Ops.call doubled [ f64 (); f64 () ] ]

(* [s] holds [sub]. *)
let holds sub s =
  let n = String.length sub in
  let rec at i =
    i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
  in
  at 0

let compiling =
  group "lower_and_compile"
    [
      test
        "refuses a float64 kernel where the target lacks float64, before any \
         kernel compiles"
        (fun () ->
          (* Without 64-bit integers no renderer has float64. *)
          let no_long f =
            Setting.context [ B (Setting.emulated_dtypes, [ "long" ]) ] f
          in
          let fresh = float_of_int (Ops.unique_num ()) in
          let first =
            Ops.call
              (map_kernel (fun x -> Ops.mul x (Ops.float ~dtype:Float32 fresh)))
              [ storage 4; storage 4 ]
          in
          let l = linear (first :: Ops.src (doubled_on "CPU")) in
          let before = Codegen.programs () in
          raises_match
            (function
              | Device.Uncomputable { device; reason } ->
                  device = "CPU" && holds "CPU" reason && holds "f64" reason
              | _ -> false)
            (fun () -> no_long (fun () -> Realize.lower_and_compile ~targets l));
          equal int ~msg:"programs made" 0 (Codegen.programs () - before);
          equal
            (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
            ~msg:"with 64-bit integers" [ Program ]
            (compiled_bodies
               (Realize.lower_and_compile ~targets (doubled_on "CPU"))));
      test "leaves a linear of no kernel as it is" (fun () ->
          let l = linear [ Shape.store_call (storage 4) (storage 4) ] in
          equal uop l (Realize.lower_and_compile ~targets l));
      test "makes each call of a kernel a call of its program" (fun () ->
          let l = linear [ Ops.call plus_one [ storage 4; storage 4 ] ] in
          equal
            (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
            [ Program ]
            (compiled_bodies (Realize.lower_and_compile ~targets l)));
      test "compiles each kernel once" (fun () ->
          let l =
            linear
              [
                Ops.call plus_one [ storage 4; storage 4 ];
                Ops.call plus_one [ storage 4; storage 4 ];
              ]
          in
          match calls_of (Realize.lower_and_compile ~targets l) with
          | [ c0; c1 ] -> equal uop (body_of c0) (body_of c1)
          | cs -> failf "two calls, not %d" (List.length cs));
      test "compiles the kernels of one key once, each on its call's device"
        (fun () ->
          let fresh = float_of_int (Ops.unique_num ()) in
          let call d =
            let scale x = Ops.mul x (Ops.float ~dtype:Float32 fresh) in
            let kernel = map_kernel scale in
            Ops.call kernel [ storage ~device:d 4; storage ~device:d 4 ]
          in
          let devices c =
            List.sort_uniq String.compare
              (List.filter_map Ops.device (List.tl (Ops.src c)))
          in
          let before = Codegen.programs () in
          let l =
            Realize.lower_and_compile ~targets
              (linear [ call "CPU:1"; call "CPU:2" ])
          in
          equal int ~msg:"programs made" 1 (Codegen.programs () - before);
          equal (list (list string)) [ [ "CPU:1" ]; [ "CPU:2" ] ]
            (List.map devices (calls_of l)));
      test "collects each kernel's name and key, made or kept, on its domain"
        (fun () ->
          let fresh = float_of_int (Ops.unique_num ()) in
          let kernel =
            map_kernel (fun x -> Ops.mul x (Ops.float ~dtype:Float32 fresh))
          in
          let sinks = [ kernel; kernel ] in
          let call k d =
            Ops.call k [ storage ~device:d 4; storage ~device:d 4 ]
          in
          let compile () =
            ignore
              (Realize.lower_and_compile ~targets
                 (linear (List.map2 call sinks [ "CPU:1"; "CPU:2" ])))
          in
          let kernels = list (pair string string) in
          let found f =
            let v, ks = Realize.kernels f in
            (v, List.map (fun (k : Realize.kernel) -> (k.name, k.key)) ks)
          in
          let (), made = found compile in
          let ((), kept), outer = found (fun () -> found compile) in
          let (), elsewhere =
            found (fun () -> Domain.join (Domain.spawn compile))
          in
          let (), all = Realize.kernels compile in
          equal (list uop) ~msg:"each kernel's sink" sinks
            (List.map (fun (k : Realize.kernel) -> k.ast) all);
          (* Each kernel's optimisations are those its kept program applied. *)
          List.iter
            (fun (k : Realize.kernel) ->
              match Codegen.read k.ast k.renderer with
              | None -> failf "%s has no program" k.name
              | Some prg -> (
                  match Ops.arg (Ops.nth prg 0) with
                  | Kernel i ->
                      equal (list Kernel_opts.opt) ~msg:k.name i.applied_opts
                        k.opts
                  | _ -> failf "%s's program names no kernel" k.name))
            all;
          equal int ~msg:"kernels" 2 (List.length made);
          equal int ~msg:"keys" 1
            (List.length (List.sort_uniq String.compare (List.map snd made)));
          equal kernels ~msg:"kept" made kept;
          equal kernels ~msg:"around an inner collector" [] outer;
          equal kernels ~msg:"on another domain" [] elsewhere);
      test "keeps each call's arguments" (fun () ->
          let args = [ storage 4; storage 4 ] in
          match
            calls_of
              (Realize.lower_and_compile ~targets
                 (linear [ Ops.call plus_one args ]))
          with
          | [ c ] -> equal uops args (List.tl (Ops.src c))
          | cs -> failf "one call, not %d" (List.length cs));
      test "leaves a compiled program alone" (fun () ->
          let l =
            linear [ Ops.call (program plus_one) [ storage 4; storage 4 ] ]
          in
          equal uop l (Realize.lower_and_compile ~targets l));
      test "raises Invalid_argument when no renderer serves a call's target"
        (fun () ->
          rejects (fun () ->
              Realize.lower_and_compile
                ~targets:(fun _ -> target "NULL" "")
                (linear [ Ops.call plus_one [ storage 4; storage 4 ] ])));
    ]

(* Beam search *)

(* A search that records the width each kernel asks for and leaves the kernel as
   it is, with the most searches it saw run at once. Each search lasts 10 ms so
   that searches run in parallel would overlap. No event can hold them instead:
   a search that waited for another would deadlock the serial call it checks.
   The sleep can only miss an overlap, never fail a serial call. *)
let recording_search () =
  let widths = ref [] and live = Atomic.make 0 and peak = Atomic.make 0 in
  let lock = Mutex.create () in
  let search ~samples:_ width s =
    let now = 1 + Atomic.fetch_and_add live 1 in
    if now > Atomic.get peak then Atomic.set peak now;
    Mutex.protect lock (fun () -> widths := width :: !widths);
    Unix.sleepf 0.01;
    Atomic.decr live;
    s
  in
  (search, (fun () -> List.rev !widths), fun () -> Atomic.get peak)

(* Kernels no other call compiles, even in a rerun of the suite, since compiled
   programs are kept. *)
let beam_kernels () =
  let fresh = float_of_int (Ops.unique_num ()) in
  List.init 4 (fun i ->
      map_kernel ~name:(Printf.sprintf "k%d" i) ~beam:(i + 2) (fun x ->
          Ops.mul x (Ops.float ~dtype:Float32 (fresh +. float_of_int i))))

let beam =
  group "lower_and_compile with a beam search"
    [
      test
        "searches each kernel with the width it asks for, in order, one at a \
         time" (fun () ->
          let search, widths, peak = recording_search () in
          let calls =
            List.map
              (fun k -> Ops.call k [ storage 4; storage 4 ])
              (beam_kernels ())
          in
          ignore (Realize.lower_and_compile ~search ~targets (linear calls));
          equal (list int) [ 2; 3; 4; 5 ] (widths ());
          equal int ~msg:"searches at once" 1 (peak ()));
      test
        "searches each launch's members with the widths they ask for, in \
         order, one at a time" (fun () ->
          let search, widths, peak = recording_search () in
          let calls =
            List.map
              (fun k -> Ops.call k [ storage 4; storage 4 ])
              (beam_kernels ())
          in
          let launch i =
            Shape.launch [ List.nth calls i; List.nth calls (i + 1) ]
          in
          ignore
            (Realize.lower_and_compile ~search ~targets
               (linear [ launch 0; launch 2 ]));
          equal (list int) [ 2; 3; 4; 5 ] (widths ());
          equal int ~msg:"searches at once" 1 (peak ()));
      test
        "raises Invalid_argument for a kernel that asks for one when none is \
         given" (fun () ->
          rejects (fun () ->
              Realize.lower_and_compile ~targets
                (linear
                   [
                     Ops.call
                       (map_kernel ~name:"asks" ~beam:2 Fun.id)
                       [ storage 4; storage 4 ];
                   ])));
    ]

(* Parallel compilation *)

let distinct_kernels =
  List.init 6 (fun i ->
      map_kernel ~name:(Printf.sprintf "p%d" i) (fun x ->
          Ops.add x (Ops.float ~dtype:Float32 (float_of_int (100 + i)))))

(* A child lowers the calls of [distinct_kernels] on up to 4 domains over the
   disk cache, and prints how many domains it spawned. *)
let lowers_distinct () =
  let calls =
    List.map (fun k -> Ops.call k [ storage 4; storage 4 ]) distinct_kernels
  in
  let before = Worker.spawns () in
  ignore (Realize.lower_and_compile ~targets (linear calls));
  print_int (Worker.spawns () - before)

let parts = [ ("lowers distinct", lowers_distinct) ]

let spawned db =
  match
    Disk_cache.child ~env:[ ("PARALLEL", "4") ] ~cachedb:db "lowers distinct"
  with
  | Ok out -> int_of_string out
  | Error err -> failf "the child failed: %s" err

let parallel =
  group "lower_and_compile in parallel"
    [
      test "reads the programs the disk keeps without spawning a domain"
        (fun () ->
          Clang.here clang.arch;
          let db = Disk_cache.fresh () in
          greater int ~msg:"compiling" ~than:0 (spawned db);
          equal int ~msg:"reading back" 0 (spawned db));
      test "compiles each kernel into the program it compiles into alone"
        (fun () ->
          Clang.here clang.arch;
          let calls =
            List.map
              (fun k -> Ops.call k [ storage 4; storage 4 ])
              distinct_kernels
          in
          let alone =
            List.map
              (fun k ->
                Codegen.to_program k (Device.renderer clang |> Result.get_ok))
              distinct_kernels
          in
          equal uops alone
            (List.map body_of
               (calls_of (Realize.lower_and_compile ~targets (linear calls)))));
    ]

let collecting =
  group "collecting"
    [
      test "is true on the domain running kernels' function alone" (fun () ->
          let (here, elsewhere), _ =
            Realize.kernels (fun () ->
                ( Realize.collecting (),
                  Domain.join (Domain.spawn Realize.collecting) ))
          in
          equal (triple bool bool bool) (false, true, false)
            (Realize.collecting (), here, elsewhere));
    ]

let () =
  Disk_cache.play parts;
  exit
    (run "Realize"
       [
         recorded_calls;
         arguments;
         kernel_args;
         values;
         outs_ins;
         names;
         costs;
         recorded_compilation;
         compiling;
         beam;
         parallel;
         collecting;
       ])
