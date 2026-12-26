open Windtrap
open Tolk
open Kernel_calls

let rejects f = raises_match (Exn.invalid_arg ?sub:None) f
let uop = Uops.uop
let uops = list Uops.uop

(* Targets *)

let targets _ = host.target

(* Kernels and calls *)

let linear calls = Ops.v Linear ~src:calls
let calls_of l = List.map Ops.without_after (Ops.src l)

(* The target the goldens are recorded for. *)
let recorded_target = target_of_string "CPU::x86_64,x86-64-v3"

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

(* Compiling *)

let recorded_compilation =
  group
    "lower_and_compile › compiles each recorded schedule as its golden states"
    (List.map
       (fun name ->
         Golden.graph (name ^ "_compiled.golden") (fun () ->
             plain (fun () ->
                 let targets _ = recorded_target in
                 Uops.without_code
                   (Compile.lower_and_compile ~targets (schedule name)))))
       programs)

let compiled_bodies l = List.map (fun c -> Ops.op (Ops.body c)) (calls_of l)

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

(* A kernel no other call compiles, whose parameters start on 16 bytes, but for
   the one it writes, which starts [phase] bytes past. *)
let fresh_kernel ?(phase = 0) () =
  let out = Shape.param ~shape:[ Int 4 ] ~phase 0 Float32 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let x = Ops.index (buffer 1 4) [ i ] in
  let k = Ops.float ~dtype:Float32 (float_of_int (Ops.unique_num ())) in
  let store = Ops.store (Ops.index out [ i ]) (Ops.mul x k) in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"fresh" ()) [ Ops.end_ store [ i ] ]

(* Schedules of kernels that suit their arguments, but for the last, which reads
   floats 4 bytes past a boundary. *)
let off_start_schedules =
  let off () = Ops.new_buffer ~phase:4 "CPU" 4 Float32 in
  let suited () = Ops.call (fresh_kernel ()) [ storage 4; storage 4 ]
  and unsuited () = Ops.call (fresh_kernel ()) [ storage 4; off () ] in
  [
    ("a kernel alone", fun () -> linear [ suited (); unsuited () ]);
    ( "a launch's member",
      fun () -> linear [ suited (); Shape.launch [ suited (); unsuited () ] ] );
    ( "a launch of one member",
      fun () -> linear [ suited (); Shape.launch [ unsuited () ] ] );
    ( "a kernel that writes the storage it reads, through a parameter that \
       suits it",
      fun () ->
        let state = off () in
        let call = Ops.call (fresh_kernel ~phase:4 ()) [ state; state ] in
        linear [ suited (); call ] );
  ]

(* Compiles a kernel for [target], a host's in instructions. *)
let compiled_for target () =
  let targets _ = target_of_string target in
  Setting.context
    [ B (Setting.machine_code, Some true) ]
    (fun () ->
      Compile.lower_and_compile ~targets
        (linear [ Ops.call plus_one [ storage 4; storage 4 ] ]))

let compiling =
  group "lower_and_compile"
    [
      test
        "refuses a float64 kernel where the target lacks float64, before any \
         kernel compiles" (fun () ->
          (* Metal's kernels alone have no float64, and its compiler is
             macOS's. *)
          let metal = target_of_string "METAL:METAL:Apple9" in
          (match Device.renderer metal with
          | (_ : Renderer.t) -> ()
          | exception Failure reason -> skip ~reason ());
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
              | Renderer.Uncomputable reason ->
                  String.includes ~affix:"CPU" reason
                  && String.includes ~affix:"f64" reason
              | _ -> false)
            (fun () -> Compile.lower_and_compile ~targets:(fun _ -> metal) l);
          equal int ~msg:"programs made" 0 (Codegen.programs () - before);
          equal
            (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
            ~msg:"on the host" [ Program ]
            (compiled_bodies
               (Compile.lower_and_compile ~targets (doubled_on "CPU"))));
      cases
        "a kernel is Uncomputable on a processor its host's instructions need \
         more of:"
        ~id:Fun.id
        [
          "CPU::x86_64,x86-64-v2";
          "CPU::riscv64,rv64imac";
          "CPU::riscv64,rv64i";
          "CPU::riscv64,rv64gc,-d";
        ] (fun target ->
          raises_match
            (function Renderer.Uncomputable _ -> true | _ -> false)
            (compiled_for target));
      cases "a kernel for a malformed or unknown architecture raises, for"
        ~id:Fun.id
        [ "CPU::x86_64"; "CPU::sparc,v9"; "METAL::AppleX"; "CUDA::sm_x" ]
        (fun target ->
          raises_match (Exn.invalid_arg ?sub:None) (compiled_for target));
      test "leaves a linear of no kernel as it is" (fun () ->
          let l = linear [ Kernel_calls.copy_call (storage 4) (storage 4) ] in
          equal uop l (Compile.lower_and_compile ~targets l));
      test "makes each call of a kernel a call of its program" (fun () ->
          let l = linear [ Ops.call plus_one [ storage 4; storage 4 ] ] in
          equal
            (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
            [ Program ]
            (compiled_bodies (Compile.lower_and_compile ~targets l)));
      test "compiles each kernel once" (fun () ->
          let l =
            linear
              [
                Ops.call plus_one [ storage 4; storage 4 ];
                Ops.call plus_one [ storage 4; storage 4 ];
              ]
          in
          match calls_of (Compile.lower_and_compile ~targets l) with
          | [ c0; c1 ] -> equal uop (Ops.body c0) (Ops.body c1)
          | cs -> failf "two calls, not %d" (List.length cs));
      test "makes each launch one call of a program" (fun () ->
          let call () = Ops.call plus_one [ storage 4; storage 4 ] in
          let first = [ call (); call () ] and second = [ call (); call () ] in
          let l = linear [ call (); Shape.launch first; Shape.launch second ] in
          let compiled = Compile.lower_and_compile ~targets l in
          equal
            (list (Testable.make ~pp:Op.pp ~equal:Op.equal))
            [ Program; Program; Program ]
            (compiled_bodies compiled);
          equal uop ~msg:"compiled again" compiled
            (Compile.lower_and_compile ~targets compiled));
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
            Compile.lower_and_compile ~targets
              (linear [ call "CPU:1"; call "CPU:2" ])
          in
          equal int ~msg:"programs made" 1 (Codegen.programs () - before);
          equal
            (list (list string))
            [ [ "CPU:1" ]; [ "CPU:2" ] ]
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
              (Compile.lower_and_compile ~targets
                 (linear (List.map2 call sinks [ "CPU:1"; "CPU:2" ])))
          in
          let kernels = list (pair string string) in
          let found f =
            let v, ks = Compile.kernels f in
            (v, List.map (fun (k : Compile.kernel) -> (k.name, k.key)) ks)
          in
          let (), made = found compile in
          let ((), kept), outer = found (fun () -> found compile) in
          let (), elsewhere =
            found (fun () -> Domain.join (Domain.spawn compile))
          in
          let (), all = Compile.kernels compile in
          equal (list uop) ~msg:"each kernel's sink" sinks
            (List.map (fun (k : Compile.kernel) -> k.ast) all);
          (* Each kernel's optimisations are those its kept program applied. *)
          List.iter
            (fun (k : Compile.kernel) ->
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
              (Compile.lower_and_compile ~targets
                 (linear [ Ops.call plus_one args ]))
          with
          | [ c ] -> equal uops args (List.tl (Ops.src c))
          | cs -> failf "one call, not %d" (List.length cs));
      test "leaves a compiled program alone" (fun () ->
          let l =
            linear [ Ops.call (program plus_one) [ storage 4; storage 4 ] ]
          in
          equal uop l (Compile.lower_and_compile ~targets l));
      cases
        "refuses a kernel whose argument starts elsewhere than its parameter \
         assumes, before any kernel compiles, for"
        ~id:fst off_start_schedules (fun (_, schedule) ->
          let before = Codegen.programs () in
          raises_match (Exn.invalid_arg ~sub:"its parameter assumes a start")
            (fun () -> Compile.lower_and_compile ~targets (schedule ()));
          equal int ~msg:"programs made" 0 (Codegen.programs () - before));
      test "raises Invalid_argument when no renderer serves a call's target"
        (fun () ->
          rejects (fun () ->
              Compile.lower_and_compile
                ~targets:(fun _ -> target_of_string "NULL")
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
          ignore (Compile.lower_and_compile ~search ~targets (linear calls));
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
            (Compile.lower_and_compile ~search ~targets
               (linear [ launch 0; launch 2 ]));
          equal (list int) [ 2; 3; 4; 5 ] (widths ());
          equal int ~msg:"searches at once" 1 (peak ()));
      test
        "raises Invalid_argument for a kernel that asks for one when none is \
         given" (fun () ->
          rejects (fun () ->
              Compile.lower_and_compile ~targets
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
  ignore (Compile.lower_and_compile ~targets (linear calls));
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
          let db = Disk_cache.fresh () in
          greater int ~msg:"compiling" ~than:0 (spawned db);
          equal int ~msg:"reading back" 0 (spawned db));
      test "compiles each kernel into the program it compiles into alone"
        (fun () ->
          let calls =
            List.map
              (fun k -> Ops.call k [ storage 4; storage 4 ])
              distinct_kernels
          in
          let alone =
            List.map (fun k -> Codegen.to_program k host) distinct_kernels
          in
          equal uops alone
            (List.map Ops.body
               (calls_of (Compile.lower_and_compile ~targets (linear calls)))));
    ]

let collecting =
  group "collecting"
    [
      test "is true on the domain running kernels' function alone" (fun () ->
          let (here, elsewhere), _ =
            Compile.kernels (fun () ->
                ( Compile.collecting (),
                  Domain.join (Domain.spawn Compile.collecting) ))
          in
          equal (triple bool bool bool) (false, true, false)
            (Compile.collecting (), here, elsewhere));
    ]

let () =
  Disk_cache.play parts;
  exit
    (run "Tolk.Compile"
       [ recorded_compilation; compiling; beam; parallel; collecting ])
