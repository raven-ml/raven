(* Tests of Tolk_engine: the targets it gives devices, and linked schedules,
   whose runs write what their programs compute, on the buffers bound to them,
   one run at a time and without allocating. *)

open Windtrap
open Tolk
module Engine = Tolk_engine
module Buffer = Rig.Buffer

let host = Rig.host
let floats xs = Array.map (fun x -> `Float x) xs

let value =
  let close = Testable.float_rel ~rel:1e-5 ~abs:1e-6 in
  Testable.make ~pp:(Testable.pp Dtypes.value) ~equal:(fun v0 v1 ->
      match (v0, v1) with
      | `Float x, `Float y ->
          (Float.is_nan x && Float.is_nan y) || Testable.equal close x y
      | v0, v1 -> Testable.equal Dtypes.value v0 v1)

let values = array value

(* The recorded programs name the devices of their generator: its CPU is also
   CPU:0, PYTHON is a software device, and its disk is named after a
   directory. *)
let named =
  ("CPU:0", host)
  :: ("PYTHON", List.assoc "CPU:3" (Run.devices ()))
  :: ("DISK:/tmp/tolk-schedule", Rig_disk.device)
  :: Run.devices ()

let device name =
  match List.assoc_opt name named with
  | Some d -> d
  | None -> invalid_arg ("no device is named " ^ name)

let devices = device

let renderer = lazy (Run.renderer host)

(* [linear] compiled for the targets of [devices]. *)
let compile ?(devices = devices) linear =
  Compile.compile_linear ~targets:(fun n -> Run.target (devices n)) linear

(* Devices *)

let target = Testable.make ~pp:Helpers.Target.pp ~equal:( = )

(* The processor and the features that the host's arch names. *)
let host_processor () =
  match String.split_on_char '+' (Rig.arch host) with
  | "arm64" :: features -> "generic" :: features
  | "riscv64" :: features -> "rv64gc" :: features
  | level :: features when Rig.instruction_set host = "x86_64" ->
      level :: features
  | _ -> fail ("an arch this test has no target for: " ^ Rig.arch host)

(* What the part [part] ({!parts}) says in a process of the environment
   [env]. *)
let asked env part =
  match Disk_cache.child ~env ~cachedb:(Disk_cache.fresh ()) part with
  | Ok said -> said
  | Error err -> failf "the child failed: %s" err

let targets =
  group "target"
    [
      test
        "the host's names its arch, that Clang tunes for its own processor, \
         and its system under Windows, whose functions follow a convention of \
         their own, and no renderer" (fun () ->
          if not (Rig.Image.links host) then
            skip ~reason:"rig links no host code here" ();
          let system = if Sys.win32 then "-windows" else "" in
          let machine = Rig.instruction_set host ^ system in
          let fields = (machine :: host_processor ()) @ [ "tune=native" ] in
          equal target
            (Kernel_calls.target_of_string ("CPU::" ^ String.concat "," fields))
            (Engine.target host));
      test "where rig links no host code, the host runs no program" (fun () ->
          if Rig.Image.links host then
            skip ~reason:"rig links host code here" ();
          raises_match
            (function
              | Renderer.Uncomputable why ->
                  String.includes ~affix:(Rig.name host) why
              | _ -> false)
            (fun () -> Engine.target host));
      test "a software device compiles as the host" (fun () ->
          equal target (Run.target host) (Run.target (device "CPU:1")));
      test "a software device is the host's part" (fun () ->
          equal string (Engine.part host) (Engine.part (device "CPU:1")));
      test "the disk runs no program" (fun () ->
          raises_match Exn.invalid_arg (fun () -> Engine.target Rig_disk.device));
      test
        "a target's renderer is made once, and shared by the devices that \
         compile for it" (fun () ->
          ignore (Run.target host);
          let name ppf (r : Renderer.t) = Format.pp_print_string ppf r.name in
          let renderer = Testable.make ~pp:name ~equal:( == ) in
          let made = Engine.renderer host in
          equal renderer made (Engine.renderer host);
          equal renderer made (Engine.renderer (device "CPU:1"));
          raises_match Exn.invalid_arg (fun () ->
              Engine.renderer Rig_disk.device));
      test "Metal compiles for its GPU family" (fun () ->
          let d = Gpus.gpu "Metal" in
          let t = Engine.target d in
          equal (pair string string) ("METAL", Rig.arch d) (t.device, t.arch));
    ]

(* Kernels on the host

   A kernel built from UOps: out[i] = a[i] * n + b[i] for [size] elements
   (default four), where out, a and b are the parameters 0, 1 and 2 and n a
   variable. *)

let kernel ?(name = "axpy") ?(size = 4) ?bound () =
  let open Ops.O in
  let buffer slot = Shape.placeholder ~slot [ size ] Float32 in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0)
      (Dtype.Value.of_int 100)
  in
  let n =
    match bound with
    | Some v -> Shape.bind n (`Int (Bigint.of_int v))
    | None -> n
  in
  let i = Ops.range ~axis_type:Weak (Int size) [ 0 ] in
  let at b = Ops.index (buffer b) [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.end_ (Ops.store (at 0) ((at 1 * Ops.cast n Float32) + at 2)) [ i ] ]

let compiled ?name ?size ?bound () =
  Codegen.to_program (kernel ?name ?size ?bound ()) (Lazy.force renderer)

let axpy = lazy (compiled ())

(* Compiles

   [compiles d] agrees with a compile of a kernel for [d], made anew and kept
   nowhere ([Codegen.compile]), so that no binary of an earlier run answers for
   the compiler. *)
(* Whether a kernel compiles for [d], its renderer included: a renderer that
   cannot be made, as where its compiler's library is missing, compiles
   none. *)
let kernel_compiles d =
  match Engine.renderer d with
  | exception (Failure _ | Renderer.Uncomputable _) -> false
  | r -> (
      match Codegen.compile (Codegen.linearize (kernel ()) r) r with
      | (_ : Ops.t) -> true
      | exception Renderer.Compiler.Compile_error _ -> false)

let agrees d = equal bool (kernel_compiles d) (Result.is_ok (Engine.compiles d))

(* What a child says of the host: [ok] or the reason it compiles nothing, and
   what [axpy] computes there. *)
let parts =
  [
    ( "compiles",
      fun () ->
        match Engine.compiles host with
        | Ok () -> print_string "ok"
        | Error why -> print_string why );
    ( "axpy",
      fun () ->
        Run.on_host
          ~vars:[ ("n", 3) ]
          (compiled ~size:2 ())
          [ (1, floats [| 1.; 2. |]); (2, floats [| 10.; 20. |]) ]
        |> List.assoc 0
        |> Array.iter (function `Float x -> Printf.printf "%g " x | _ -> ()) );
  ]

let compiles =
  group "compiles"
    [
      test "the host is Ok iff a kernel compiles for it" (fun () ->
          if not (Rig.Image.links host) then
            skip ~reason:"rig links no host code here" ();
          agrees host);
      test "the host is an error naming CC where CC names no program" (fun () ->
          if not (Rig.Image.links host) then
            skip ~reason:"rig links no host code here" ();
          let cc = Filename.concat (temp_dir ()) "clang" in
          contains ~sub:cc
            (asked [ ("CC", cc); ("MACHINE_CODE", "0") ] "compiles"));
      test
        "a host needs no compiler under MACHINE_CODE, nor an x86-64 one where \
         it is unset" (fun () ->
          ignore (Run.instructions ());
          (* An empty variable reads as unset. *)
          let set = if Rig.instruction_set host = "x86_64" then "" else "1" in
          let env = [ ("MACHINE_CODE", set); ("PATH", ""); ("CC", "clang") ] in
          equal string "ok" (asked env "compiles");
          equal string "13 26 " (asked env "axpy"));
    ]

(* A kernel long enough for the host clock to see it run. *)
let long_axpy () = kernel ~name:"long_axpy" ~size:(1 lsl 18) ()
let a = floats [| 1.; 2.; 3.; 4. |]
let b = floats [| 10.; 20.; 30.; 40. |]

(* [prg] called on parameters of [size] floats on [name], one per slot. *)
let call_on name ~size ~slots prg =
  Ops.call prg
    (List.init slots (fun slot ->
         Shape.param ~shape:[ Ops.Int size ] ~device:name slot Float32))

let buffers () =
  [|
    Some (Run.buffer host Float32 (floats [| 0.; 0.; 0.; 0. |]));
    Some (Run.buffer host Float32 a);
    Some (Run.buffer host Float32 b);
  |]

let axpy_on_host prg =
  Engine.link_call ~devices (call_on "CPU" ~size:4 ~slots:3 prg)

(* A view of [n] bytes of [b] whose first byte lies [phase] bytes past a
   16-byte boundary. *)
let view_at_phase b phase n =
  let first = (phase - Buffer.phase b 16 + 16) mod 16 in
  Buffer.view b ~first ~length:n

(* [n] bytes of a buffer of [d] whose first byte lies [phase] bytes past a
   16-byte boundary, holding [bytes] where given. *)
let at_phase ?bytes d phase n =
  let v = view_at_phase (Buffer.create d (n + 15)) phase n in
  Option.iter (fun src -> Buffer.copy ~src ~dst:v) bytes;
  v

(* A copy of [b] 4 bytes past a 16-byte boundary. *)
let off_phase b = at_phase ~bytes:b (Buffer.device b) 4 (Buffer.length b)

(* axpy whose parameter 1 lies 4 bytes past a 16-byte boundary, called on the
   host. *)
let phased_kernel () =
  let open Ops.O in
  let buffer slot =
    if slot = 1 then Shape.param ~shape:[ Ops.Int 4 ] ~phase:4 slot Float32
    else Shape.placeholder ~slot [ 4 ] Float32
  in
  let n =
    Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0)
      (Dtype.Value.of_int 100)
  in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let at b = Ops.index (buffer b) [ i ] in
  let sink =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"phased_axpy" ())
      [ Ops.end_ (Ops.store (at 0) ((at 1 * Ops.cast n Float32) + at 2)) [ i ] ]
  in
  Codegen.to_program sink (Lazy.force renderer)

let phased_prg = lazy (phased_kernel ())

let phased_call () =
  Ops.call (Lazy.force phased_prg)
    (List.init 3 (fun slot ->
         let phase = if slot = 1 then 4 else 0 in
         Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" ~phase slot
           Float32))

let phased_axpy () = Engine.link_call ~devices (phased_call ())

(* What a refusal of a buffer off its phase says. *)
let off_its_phase = Exn.invalid_arg ~sub:"bytes past a multiple of 16"

(* out[i] = a[i + 3] * n + b[i] for four elements, a eight floats 4 bytes past a
   16-byte boundary: a[3] to a[6] lie on 16 bytes, which the kernel reads as one
   float4. *)
let shifted_axpy =
  lazy
    (let open Ops.O in
     let a = Shape.param ~shape:[ Ops.Int 8 ] ~phase:4 1 Float32 in
     let buffer slot = Shape.placeholder ~slot [ 4 ] Float32 in
     let n =
       Ops.variable ~dtype:Int32 "n" (Dtype.Value.of_int 0)
         (Dtype.Value.of_int 100)
     in
     let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
     let at b = Ops.index b [ i ] in
     let a_i = Ops.index a [ i + Ops.int 3 ] in
     let sink =
       Ops.sink
         ~kernel:(Ops.kernel_info ~name:"shifted_axpy" ())
         [
           Ops.end_
             (Ops.store
                (at (buffer 0))
                ((a_i * Ops.cast n Float32) + at (buffer 2)))
             [ i ];
         ]
     in
     Codegen.to_program sink (Lazy.force renderer))

(* A buffer the schedule makes 4 bytes past a 16-byte boundary: a copy of slot 1
   into it, then shifted_axpy over it into slot 0. Storage made off its phase
   would put the float4 12 bytes past 16, where x86 faults. *)
let runs_on_made_storage () =
  let param slot n =
    Shape.param ~shape:[ Ops.Int n ] ~device:"CPU" slot Float32
  in
  let made = Ops.new_buffer ~phase:4 "CPU" 8 Float32 in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Kernel_calls.copy_call made (param 1 8);
          Ops.call (Lazy.force shifted_axpy) [ param 0 4; made; param 2 4 ];
        ]
  in
  let s = Engine.link ~devices (compile linear) and bufs = buffers () in
  bufs.(1) <-
    Some (Run.buffer host Float32 (floats [| 0.; 0.; 0.; 1.; 2.; 3.; 4.; 0. |]));
  Engine.run ~vars:[ ("n", 3) ] s bufs;
  equal values
    (floats [| 13.; 26.; 39.; 52. |])
    (Run.values Float32 (Option.get bufs.(0)))

let runs_at_its_phase () =
  let s = phased_axpy () and bufs = buffers () in
  bufs.(1) <- Some (off_phase (Option.get bufs.(1)));
  Engine.run ~vars:[ ("n", 3) ] s bufs;
  equal values
    (floats [| 13.; 26.; 39.; 52. |])
    (Run.values Float32 (Option.get bufs.(0)))

let runs_a_kernel () =
  let s = axpy_on_host (Lazy.force axpy) and bufs = buffers () in
  Engine.run ~vars:[ ("n", 3) ] s bufs;
  equal values
    (floats [| 13.; 26.; 39.; 52. |])
    (Run.values Float32 (Option.get bufs.(0)))

(* A kernel that stores each element of a buffer into itself. *)
let runs_for_nothing () =
  let x = Shape.placeholder ~slot:0 [ 4 ] Float32 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let store = Ops.store (Ops.index x [ i ]) (Ops.index x [ i ]) in
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ~name:"still" ()) [ Ops.end_ store [ i ] ]
  in
  let prg = Codegen.to_program sink (Lazy.force renderer) in
  Engine.run
    (Engine.link_call ~devices (call_on "CPU" ~size:4 ~slots:0 prg))
    [||]

let takes_the_bound_value () =
  let s = axpy_on_host (compiled ~name:"axpy_bound" ~bound:2 ()) in
  let bufs = buffers () in
  Engine.run s bufs;
  equal values
    (floats [| 12.; 24.; 36.; 48. |])
    (Run.values Float32 (Option.get bufs.(0)))

(* The do-while loops of the Linearizer suite, each storing what it counts. *)
let counts_in_a_loop (name, count) =
  test
    (name ^ " runs its loops to " ^ string_of_int count)
    (fun () ->
      let sink =
        Golden.sink ("../../codegen/late/linearizer/" ^ name ^ ".golden")
      in
      let prg = Codegen.to_program sink (Lazy.force renderer) in
      equal values
        [| `Int (Bigint.of_int count) |]
        (List.assoc 0 (Run.on_host prg [])))

let with_binary bytes prg =
  let srcs = Ops.src prg in
  Ops.replace prg
    ~src:
      (List.filteri (fun i _ -> i < 3) srcs
      @ [ Ops.v Op.Binary ~arg:(Ops.Bytes bytes) ])

let on_the_host =
  group "kernels on the host"
    [
      test "a kernel runs on its buffers, in the order of its globals"
        runs_a_kernel;
      test "a kernel that writes nothing takes no buffer" runs_for_nothing;
      test "a call of a sink that is no launch fails, passed no buffer"
        (fun () ->
          let x = Shape.placeholder ~slot:0 [ 4 ] Float32 in
          let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
          let store = Ops.store (Ops.index x [ i ]) (Ops.index x [ i ]) in
          let sink =
            Ops.sink
              ~kernel:(Ops.kernel_info ~name:"still" ())
              [ Ops.end_ store [ i ] ]
          in
          raises_match Exn.invalid_arg (fun () ->
              Engine.link ~devices (Ops.v Op.Linear ~src:[ Ops.call sink [] ])));
      test "a variable left out of vars takes its bound value"
        takes_the_bound_value;
      group "loops"
        (List.map counts_in_a_loop
           [
             ("wait_loop", 10);
             ("nested_loop", 12);
             ("two_loops", 25);
             ("loop_in_loop", 12);
           ]);
      test "link_call refuses a node that is no call of a compiled program"
        (fun () ->
          raises_match Exn.invalid_arg (fun () ->
              Engine.link_call ~devices (Lazy.force axpy)));
      test "link fails with the host's reason for refusing a binary" (fun () ->
          raises_match Exn.failure (fun () ->
              axpy_on_host (with_binary "no object" (Lazy.force axpy))));
      test "run refuses fewer slots than parameters" (fun () ->
          let s = axpy_on_host (Lazy.force axpy) in
          raises_match Exn.invalid_arg (fun () ->
              Engine.run ~vars:[ ("n", 1) ] s (Array.sub (buffers ()) 0 2)));
      test "run refuses a buffer smaller than its parameter" (fun () ->
          let s = axpy_on_host (Lazy.force axpy) in
          let bufs = buffers () in
          bufs.(0) <- Some (Run.buffer host Float32 (floats [| 0.; 0.; 0. |]));
          raises_match Exn.invalid_arg (fun () ->
              Engine.run ~vars:[ ("n", 1) ] s bufs));
      test "run refuses a buffer that starts off its parameter's phase"
        (fun () ->
          let s = axpy_on_host (Lazy.force axpy) in
          let bufs = buffers () in
          bufs.(1) <- Some (off_phase (Option.get bufs.(1)));
          raises_match
            (Exn.invalid_arg ~sub:"slot 1's buffer of CPU starts 4 bytes")
            (fun () -> Engine.run ~vars:[ ("n", 1) ] s bufs);
          equal values
            (floats [| 0.; 0.; 0.; 0. |])
            (Run.values Float32 (Option.get bufs.(0))));
      test "a parameter of phase 4 runs on a buffer 4 bytes past 16"
        runs_at_its_phase;
      test "storage made at link of phase 4 is made 4 bytes past 16"
        runs_on_made_storage;
      test "run refuses a phase-4 parameter's buffer on a 16-byte boundary"
        (fun () ->
          let s = phased_axpy () in
          let bufs = buffers () in
          bufs.(1) <- Some (at_phase ~bytes:(Option.get bufs.(1)) host 0 16);
          raises_match
            (Exn.invalid_arg ~sub:"slot 1's buffer of CPU starts 0 bytes")
            (fun () -> Engine.run ~vars:[ ("n", 1) ] s bufs));
      test "link refuses a parameter that two calls access at two phases"
        (fun () ->
          let axpy = call_on "CPU" ~size:4 ~slots:3 (Lazy.force axpy) in
          raises_match (Exn.invalid_arg ~sub:"slot 1 is accessed") (fun () ->
              Engine.link ~devices
                (compile (Ops.v Op.Linear ~src:[ axpy; phased_call () ]))));
      test "run takes the slots of a phase-4 parameter" (fun () ->
          let s = phased_axpy () in
          Engine.run ~vars:[ ("n", 1) ] s (Engine.slots s));
      test "run refuses an unbound variable" (fun () ->
          let s = axpy_on_host (Lazy.force axpy) in
          raises_match Exn.invalid_arg (fun () -> Engine.run s (buffers ())));
    ]

(* Host programs in blocks

   A kernel of [m] sums, out[i] = sum_j a[i k + j] b[j] for [k] terms, with
   the optimisations [opts] or the heuristic's. Each sum is summed in one
   block, in the same order whatever the blocks. *)

let sums ?(name = "sums") ?opts m k =
  let buffer slot n = Shape.placeholder ~slot [ n ] Float32 in
  let a = buffer 1 (m * k) and b = buffer 2 k in
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int k) [ 1 ] in
  let term =
    let open Ops.O in
    Ops.index a [ (i * Ops.int k) + j ] * Ops.index b [ j ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name ?opts_to_apply:opts ())
    [
      Ops.end_
        (Ops.store
           (Ops.index (buffer 0 m) [ i ])
           (Ops.reduce term Op.Add [ j ]))
        [ i ];
    ]

(* Values whose sums round differently in another order, from [seed]. *)
let scattered ?(seed = 0) n =
  let at x = Float.of_int (x + (seed * 7919)) in
  floats (Array.init n (fun x -> Float.sin (at x) *. 1e3))

(* The function of [sums m k], unoptimised so that its loop runs [m]
   iterations, compiled and loaded once for each [m] and [k]. *)
let sums_fn =
  let loaded = Hashtbl.create 8 in
  fun m k ->
    match Hashtbl.find_opt loaded (m, k) with
    | Some fn -> fn
    | None ->
        let prg =
          Codegen.to_program (sums ~opts:[] m k) (Lazy.force renderer)
        in
        let image = Result.get_ok (Rig.Image.load host (Uops.binary_of prg)) in
        let fn = require_some (Rig.Image.resolve image Renderer.symbol) in
        Hashtbl.replace loaded (m, k) fn;
        fn

(* The bits of [sums m k] on scattered values of [seed], launched on the host in
   the grid [(blocks, each)], whose product is [m]: its parameters are the
   addresses of out, a and b, then the bounds of a block, two int32s, which each
   call takes from the threads it runs. *)
let sums_in ?seed (blocks, each) m k =
  let s =
    Rig.Submission.(
      make host
        [|
          launch
            ~refs:[| write 0 ~at:0; read 1 ~at:8; read 2 ~at:16 |]
            (sums_fn m k) ~params:32;
        |])
  in
  let params = Bytes.make 32 '\000' in
  let args =
    {
      Rig.Submission.groups = (blocks, 1, 1);
      threads = (each, 1, 1);
      shared = 0;
      params;
    }
  in
  let out = Run.buffer host Float32 (floats (Array.make m 0.)) in
  ignore
    (Rig.submit s
       ~buffers:
         [|
           out;
           Run.buffer host Float32 (scattered ?seed (m * k));
           Run.buffer host Float32 (scattered ?seed k);
         |]
       ~args:[| args |]
      : Rig.Point.t);
  Array.map
    (function `Float x -> Int64.bits_of_float x | _ -> assert false)
    (Run.values Float32 out)

(* A split loop of [m] iterations worth [worth] blocks, on values of [seed]. *)
let gen_split =
  let open Gen in
  let* m = of_list [ 1; 2; 17; 96; 510; 512; 1031 ] in
  let few = Int.min m 16 in
  let* worth =
    frequency [ (1, constant 1); (1, constant m); (4, int_range 1 few) ]
  in
  let+ seed = int_range 0 1000 in
  (m, worth, seed)

let same_bits_in_any_blocks (m, worth, seed) =
  let ((blocks, each) as grid) =
    Engine.blocks ~extent:m ~ops:(worth * Blocks.block_work) ~bytes:0
  in
  cover "one block" (blocks = 1);
  cover "several blocks of several iterations" (blocks > 1 && each > 1);
  cover "a block per iteration" (m > 1 && blocks = m);
  let one = sums_in ~seed (1, m) m 64 in
  not_equal ~msg:"the sums are written" (array int64) (Array.make m 0L) one;
  equal (array int64) one (sums_in ~seed grid m 64)

(* The grid of a loop of [extent] iterations worth [worth] blocks. *)
let gen_grid =
  let open Gen in
  let* extent =
    frequency
      [
        (4, int_range 1 5000);
        (2, of_list [ 2; 17; 1031; 4999; 1_000_003; 2_147_483_647 ]);
        (1, of_list [ 49; 4096; 1_000_000; 4_294_967_291; (1 lsl 32) - 1 ]);
      ]
  in
  let few = Int.min extent 64 in
  let+ worth =
    frequency [ (4, int_range 1 few); (1, constant few); (1, constant 0) ]
  in
  (extent, worth)

let grid_is_the_loop (extent, worth) =
  let blocks, each =
    Engine.blocks ~extent ~ops:(worth * Blocks.block_work) ~bytes:0
  in
  let least = Int.max 1 worth in
  cover "as many blocks as it is worth" (least > 1 && blocks = least);
  cover "more, of several iterations" (blocks > least && each > 1);
  cover "a block per iteration, of more than it is worth"
    (blocks > least && each = 1);
  equal ~msg:"the grid's product" int extent (blocks * each);
  at_least ~msg:"blocks" int ~than:least blocks;
  (* No number of blocks from what it is worth up divides the loop before. *)
  let skipped = Int.min (blocks - least) 5000 in
  equal ~msg:"fewer blocks that divide the loop" (list int) []
    (List.filter
       (fun n -> extent mod n = 0)
       (List.init skipped (fun i -> least + i)))

(* [x[i] = x[i] + 1] over the first [n] of [most] int32s, [n] a variable of at
   least [least], in a program that states itself worth [worth] blocks. *)
let most = 1031

let counts ~machine_code ~least worth =
  let n =
    Ops.variable "n" (Dtype.Value.of_int least) (Dtype.Value.of_int most)
  in
  let x = Shape.placeholder ~slot:0 [ most ] Int32 in
  let i = Ops.range ~axis_type:Weak (Sym n) [ 0 ] in
  let at = Ops.index x [ i ] in
  let more = Ops.store at Ops.O.(at + int 1) in
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ~name:"counts" ()) [ Ops.end_ more [ i ] ]
  in
  let ren = if machine_code then Run.instructions () else Run.clang () in
  let prg = Codegen.to_program sink ren in
  let kernel = Ops.nth prg 0 in
  match Ops.arg kernel with
  | Ops.Kernel ({ estimates = Some e; _ } as k) ->
      let ops : Ops.sint = Int (worth * Blocks.block_work) in
      let estimates = Some { e with ops } in
      let kernel = Ops.replace kernel ~arg:(Kernel { k with estimates }) in
      Ops.replace prg ~src:(kernel :: List.tl (Ops.src prg))
  | _ -> fail "a kernel of no estimates"

(* A linked schedule finds the grid of each run's count, whatever the last
   run's. *)
let gen_counts =
  let open Gen in
  let count =
    frequency
      [
        (1, constant 0);
        (2, of_list [ 1; 2; 17; 97; most ]);
        (4, int_range 1 most);
      ]
  in
  pair (int_range 1 40) (list ~size:(int_range 1 4) count)

let writes_each_once machine_code (worth, runs) =
  let least = if List.mem 0 runs then 0 else 1 in
  cover "a run of no iteration" (least = 0);
  cover "runs in several blocks"
    (least = 1 && worth > 1 && List.exists (fun n -> n > 1) runs);
  cover "runs of other counts" (List.length (List.sort_uniq compare runs) > 1);
  let prg = counts ~machine_code ~least worth in
  let is_split =
    match Ops.arg (Ops.nth prg 0) with
    | Ops.Kernel k -> Option.is_some k.split
    | _ -> false
  in
  equal ~msg:"runs in blocks" bool (least = 1) is_split;
  let slot =
    Shape.param ~shape:[ Ops.Int most ] ~device:(Rig.name host) 0 Int32
  in
  let s = Engine.link_call ~devices:(fun _ -> host) (Ops.call prg [ slot ]) in
  let ints f = Array.init most (fun i -> `Int (Bigint.of_int (f i))) in
  let x = Run.buffer host Int32 (ints (fun _ -> 0)) in
  List.iter (fun n -> Engine.run ~vars:[ ("n", n) ] s [| Some x |]) runs;
  let times i = List.length (List.filter (fun n -> i < n) runs) in
  equal values (ints times) (Run.values Int32 x)

(* [out[i] = 2 (a1[i] + ... + an[i])] over the first [extent] of [m] floats
   (defaults to all), [n] being [inputs] (defaults to [1]), and [plus] added, a
   variable: with one input, a kernel that moves 8 bytes for each operation. Of
   a [row] past [1], its default, [ak[i]] is the sum of [row] floats. It stores
   nothing if not [writes], behind a gate that never holds. *)
let doubled ?extent ?(inputs = 1) ?(row = 1) ?plus ?(writes = true) m =
  let extent = Option.value extent ~default:(Ops.Int m) in
  let name =
    match extent with
    | Int _ -> Printf.sprintf "doubled_%d_%d_%d" m inputs row
    | Sym _ -> "doubled_some"
  in
  let buffer ?(row = 1) slot = Shape.placeholder ~slot [ m * row ] Float32 in
  let i = Ops.range ~axis_type:Weak extent [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int row) [ 1 ] in
  let at slot =
    if row = 1 then Ops.index (buffer slot) [ i ]
    else Ops.index (buffer ~row slot) [ Ops.O.((i * int row) + j) ]
  in
  let others = List.init (inputs - 1) (fun k -> at (k + 2)) in
  let sum = List.fold_left Ops.add (at 1) others in
  let sum = if row = 1 then sum else Ops.reduce sum Add [ j ] in
  let twice = Ops.O.(sum * Ops.float 2.) in
  let plus' v = Ops.O.(twice + Ops.cast v Float32) in
  let stored = Option.fold ~none:twice ~some:plus' plus in
  let place = if writes then i else Shape.valid i Ops.O.(at 1 < at 1) in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.end_ (Ops.store (Ops.index (buffer 0) [ place ]) stored) [ i ] ]

let doubled_program =
  let compiled = Hashtbl.create 8 in
  fun m ->
    match Hashtbl.find_opt compiled m with
    | Some prg -> prg
    | None ->
        let prg = Codegen.to_program (doubled m) (Lazy.force renderer) in
        Hashtbl.replace compiled m prg;
        prg

(* The blocks a host launch of the compiled [prg] runs in, by its split and
   estimates, and the iterations of each. *)
let launch_split prg =
  match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel { split = Some s; estimates = Some e; _ } -> (
      match (s.iterations, e.ops, e.mem) with
      | Int extent, Int ops, Int bytes -> Engine.blocks ~extent ~ops ~bytes
      | _ -> failwith "a split of symbolic estimates")
  | _ -> (1, 1)

let launch_blocks prg = fst (launch_split prg)

let doubles_in_blocks (m, seed) =
  let prg = doubled_program m in
  let blocks = launch_blocks prg in
  cover "one block" (blocks = 1);
  cover "several blocks" (blocks > 1);
  let a =
    Array.init m (fun x -> Float.of_int (((x + (seed * 7919)) mod 2001) - 1000))
  in
  let out = List.assoc 0 (Run.on_host prg [ (1, floats a) ]) in
  equal values (floats (Array.map (fun x -> 2. *. x) a)) out

(* A kernel of a launch's members: of [m] floats, its calls pass [inputs]
   buffers of [row] floats for each, of which it reads all but the last
   [unread], and it adds [plus], one of {!variables}. Without [writes] it does
   none of it: its program is empty. *)
type kind = {
  m : int;
  row : int;
  inputs : int;
  unread : int;
  plus : string option;
  writes : bool;
}

let kind ?(inputs = 1) ?(row = 1) ?(unread = 0) ?plus ?(writes = true) m =
  { m; row; inputs; unread; plus; writes }

(* The variables that a member may read, and what a run binds them to. *)
let variables = [ ("v", 42); ("w", 7) ]

(* A member of a launch on the host: its storage, its call and the values it
   writes. *)
type member = {
  out : Ops.t * Rig.Buffer.t;
  given : (Ops.t * Rig.Buffer.t) list;
  call : Ops.t;
  doubles : float array;
}

(* A call of the kernel [kind], over its first [extent] floats. *)
let member ?extent { m; row; inputs; unread; plus; writes } ~seed =
  let input k =
    Array.init (m * row) (fun x ->
        Float.of_int ((x + (((seed * 8) + k) * 7919)) mod 2001))
  in
  let storage xs =
    let n = Array.length xs in
    (Ops.new_buffer "CPU" n Float32, Run.buffer host Float32 (floats xs))
  in
  let inputs' = List.init inputs input in
  let out = storage (Array.make m nan) and given = List.map storage inputs' in
  let read = List.take (inputs - unread) inputs' in
  let added = Option.fold plus ~none:0 ~some:(Fun.flip List.assoc variables) in
  let sum x =
    let of_row a = Array.fold_left ( +. ) 0. (Array.sub a (x * row) row) in
    List.fold_left (fun s a -> s +. of_row a) 0. read
  in
  let variable name =
    Ops.variable name (Dtype.Value.of_int 0) (Dtype.Value.of_int 100)
  in
  let plus = Option.map variable plus in
  let inputs = inputs - unread in
  let kernel = doubled ?extent ~inputs ~row ?plus ~writes m in
  {
    out;
    given;
    call = Ops.call kernel (List.map fst (out :: given));
    doubles =
      Array.init m (fun x ->
          if writes then (2. *. sum x) +. Float.of_int added else nan);
  }

(* The launch of [calls], compiled to instructions iff [machine_code]. *)
let compiled_launch ~machine_code calls =
  let launch = Shape.launch calls in
  Setting.context
    [ B (Setting.machine_code, Some machine_code) ]
    (fun () -> compile (Ops.v Op.Linear ~src:[ launch ]))

let launched ~machine_code members =
  let bound = List.concat_map (fun m -> m.out :: m.given) members in
  let calls = List.map (fun m -> m.call) members in
  Engine.link ~devices ~bound (compiled_launch ~machine_code calls)

let wrote m = equal values (floats m.doubles) (Run.values Float32 (snd m.out))

(* A launch of a member for each [(kind, seed)] of [drawn]: each writes what its
   kernel does alone, whether their work is worth the pool or not. *)
let launch_doubles machine_code drawn =
  let kinds = List.map fst drawn in
  let some f = List.exists f kinds in
  let bytes k = 4 * k.m * (((k.inputs - k.unread) * k.row) + 1) in
  let bytes = List.map bytes kinds in
  let total = List.fold_left ( + ) 0 bytes in
  let largest = List.fold_left max 0 bytes in
  (* 2^18 bytes fill a block. *)
  cover "work below two blocks" (total < 1 lsl 19);
  cover "work past two blocks" (total > 1 lsl 19);
  cover "one member of most of the work"
    (List.length drawn > 2 && largest > 1 lsl 20 && 10 * largest > 9 * total);
  let rows = List.map (fun k -> k.row) kinds in
  cover "a member of few heavy iterations"
    (some (fun k -> k.m < 1000 && k.row > 1000) && List.mem 1 rows);
  let distinct = List.sort_uniq compare kinds in
  cover "members alike" (List.length drawn > 1 && List.length distinct = 1);
  cover "members of several kernels, some alike"
    (List.length distinct > 1 && List.compare_lengths distinct drawn < 0);
  cover "a member of more buffers than registers pass"
    (some (fun k -> k.inputs > 7));
  cover "a member that leaves arguments unread" (some (fun k -> k.unread > 0));
  cover "a member that reads a variable" (some (fun k -> k.plus <> None));
  cover "one that does both" (some (fun k -> k.unread > 0 && k.plus <> None));
  cover "a member that does nothing" (some (fun k -> not k.writes));
  cover "a launch that does nothing"
    (List.for_all (fun k -> not k.writes) kinds);
  cover "many members" (List.length drawn > 100);
  let members = List.map (fun (kind, seed) -> member kind ~seed) drawn in
  let is_read (name, _) = some (fun k -> k.writes && k.plus = Some name) in
  Engine.run
    ~vars:(List.filter is_read variables)
    (launched ~machine_code members)
    [||];
  List.iter wrote members

(* Between them, they meet every cover of [launch_doubles]. *)
let launch_examples =
  [
    [ (kind 64, 1); (kind 64, 2) ];
    [ (kind ~unread:2 ~inputs:4 ~plus:"v" 3, 1); (kind 8, 2) ];
    [ (kind ~writes:false 3, 1); (kind ~writes:false 8, 2) ];
    [ (kind ~inputs:9 3, 1); (kind 400_000, 2); (kind ~inputs:2 1000, 3) ];
    [ (kind 64, 1); (kind ~row:3000 101, 2); (kind ~inputs:2 1000, 3) ];
    List.init 1000 (fun i -> (kind ~inputs:(1 + (i mod 2)) (1 + (i mod 3)), i));
  ]

let gen_launch =
  let open Gen in
  let few = of_list [ 1; 3; 64; 1000 ] and many = of_list [ 70_000; 200_000 ] in
  let heavy =
    let+ m = int_range 90 300 and+ row = int_range 1001 3000 in
    kind ~row m
  in
  let kind m =
    let* m = m and+ inputs = int_range 1 9 in
    let+ unread = int_range 0 (Int.min 2 (inputs - 1))
    and+ plus = of_list [ None; Some "v"; Some "w" ]
    and+ writes = frequency [ (7, constant true); (1, constant false) ] in
    { m; row = 1; inputs; unread; plus; writes }
  in
  let some kinds =
    let member = pair (of_list kinds) (int_range 0 1000) in
    list ~size:(int_range 1 8) member
  in
  let of_kinds m = bind (list ~size:(int_range 1 3) (kind m)) some in
  one_of
    [
      of_kinds few;
      of_kinds many;
      (let+ before = of_kinds few
       and+ m =
         pair (one_of [ kind (constant 400_000); heavy ]) (int_range 0 1000)
       and+ after = of_kinds few in
       before @ (m :: after));
    ]

(* No schedule makes a launch of a member whose iterations a run says
   ({!Launches}). *)
let launch_of_some () =
  let n = Ops.variable "n" (Dtype.Value.of_int 1) (Dtype.Value.of_int 64) in
  let some = member ~extent:(Sym n) (kind 64) ~seed:1
  and all = member (kind 64) ~seed:2 in
  let refused machine_code () = launched ~machine_code [ some; all ] in
  raises_match (Exn.invalid_arg ?sub:None) (refused true);
  raises_match (Exn.invalid_arg ?sub:None) (refused false)

(* A launch of a member of more operations than bytes, a polynomial of each of
   its floats, and one of more bytes than operations: its loop counts the blocks
   that the engine runs. *)
let launch_of_two_measures machine_code =
  let m = 100_000 in
  let computes =
    let float slot i =
      Ops.index (Shape.placeholder ~slot [ m ] Float32) [ i ]
    in
    let i = Ops.range ~axis_type:Weak (Int m) [ 0 ] in
    let x = float 1 i in
    let step y _ = Ops.O.((y * x) + Ops.float 1.) in
    let value = List.fold_left step x (List.init 16 Fun.id) in
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"polynomial" ())
      [ Ops.end_ (Ops.store (float 0 i) value) [ i ] ]
  in
  let buf () = Ops.new_buffer "CPU" m Float32 in
  let launch =
    compiled_launch ~machine_code
      [
        Ops.call computes [ buf (); buf () ];
        (member (kind 400_000) ~seed:1).call;
      ]
  in
  let blocks, each = launch_split (Ops.body (Ops.nth launch 0)) in
  equal int ~msg:"launches" 1 (List.length (Ops.src launch));
  at_least int ~msg:"blocks" ~than:2 blocks;
  equal int ~msg:"the launch's blocks in one of the engine's" 1 each

(* The blocks of a launch as {!Tolk_engine.link} states them: one for each 2^16
   operations or for each 2^18 bytes, whichever gives more, at least one and at
   most one per iteration, or the next number that divides the iterations. Each
   row is its name, the loop's iterations, operations and bytes, and its blocks
   and the iterations of each. *)
let block_rows =
  [
    ("a small kernel", 1024, 1000, 8192, (1, 1024));
    ("operations just below twice 2^16", 4096, (1 lsl 17) - 1, 0, (1, 4096));
    ("operations at twice 2^16", 4096, 1 lsl 17, 0, (2, 2048));
    ("operations alone", 4096, 1 lsl 20, 0, (16, 256));
    ("operations beyond bytes", 512, 1 lsl 24, 1 lsl 16, (256, 2));
    ("an operation more than bytes", 4096, (1 lsl 20) + 1, 1 lsl 20, (16, 256));
    ("as many operations as bytes", 4096, 1 lsl 20, 1 lsl 20, (16, 256));
    ("an operation fewer than bytes", 4096, 1 lsl 20, (1 lsl 20) + 1, (16, 256));
    ("bytes just below twice 2^18", 4096, 0, (1 lsl 19) - 1, (1, 4096));
    ("bytes at twice 2^18", 4096, 0, 1 lsl 19, (2, 2048));
    ("a copy, bytes alone", 65536, 0, 1 lsl 20, (4, 16384));
    ("bytes beyond operations", 16384, 1 lsl 17, 3 lsl 18, (4, 4096));
    ("bytes alone, many", 65536, 0, 1 lsl 28, (1024, 64));
    ("blocks that do not divide the loop", 10, 4 lsl 16, 0, (5, 2));
    ("a prime loop", 1031, 2 lsl 16, 0, (1031, 1));
    ("at most one per iteration", 3, 1 lsl 30, 1 lsl 30, (3, 1));
  ]

let in_blocks =
  group "host programs in blocks"
    [
      cases
        ~id:(fun (name, _, _, _, _) -> name)
        "a launch runs a block per 2^16 operations or 2^18 bytes, whichever \
         gives more"
        block_rows
        (fun (_, extent, ops, bytes, expected) ->
          equal (pair int int) expected (Engine.blocks ~extent ~ops ~bytes));
      prop ~count:300
        ~examples:[ (10, 4); (1031, 2); (4_294_967_291, 3); (1 lsl 31, 64) ]
        "a launch's grid is its loop, in the fewest blocks from what it is \
         worth"
        gen_grid grid_is_the_loop;
      cases "a loop that no grid ends with is refused" ~id:string_of_int
        [ 0; 1 lsl 32 ]
        (fun extent ->
          raises_match (Exn.invalid_arg ~sub:"iterations") (fun () ->
              Engine.blocks ~extent ~ops:0 ~bytes:0));
      prop ~count:20
        ~examples:[ (3, [ 1031; 10; 1031 ]); (2, [ 0; 17 ]) ]
        "a run writes each of its iterations once" gen_counts
        (writes_each_once false);
      prop ~count:20
        ~examples:[ (3, [ 1031; 10; 1031 ]); (2, [ 0; 17 ]) ]
        "a run writes each of its iterations once, in instructions" gen_counts
        (writes_each_once true);
      prop ~count:12 ~examples:launch_examples
        "a launch's members each write their values" gen_launch
        (launch_doubles false);
      prop ~count:20 ~examples:launch_examples
        "a launch's members each write their values, in instructions" gen_launch
        (launch_doubles true);
      test "a launch of a member of as many iterations as a run says is refused"
        launch_of_some;
      test "a launch counts the blocks that the engine runs" (fun () ->
          launch_of_two_measures false);
      test "a launch counts the blocks that the engine runs, in instructions"
        (fun () -> launch_of_two_measures true);
      prop ~count:60
        ~examples:[ (512, 1, 0); (17, 17, 1); (17, 3, 2); (17, 10, 3) ]
        "a program writes the same bits in any blocks" gen_split
        same_bits_in_any_blocks;
      prop ~count:12
        ~examples:[ (1000, 0); (65536, 1) ]
        "a kernel that moves many bytes for few operations writes its values"
        Gen.(
          pair (of_list [ 1; 1000; 65536; 65537; 262144 ]) (int_range 0 1000))
        doubles_in_blocks;
      test "a run of a large kernel computes its sums" (fun () ->
          let m = 4096 and k = 256 in
          let prg =
            Codegen.to_program (sums ~name:"sums_run" m k) (Lazy.force renderer)
          in
          let a = Array.init (m * k) (fun x -> Float.of_int (x mod 7))
          and b = Array.init k (fun x -> Float.of_int (x mod 5)) in
          let out =
            List.assoc 0 (Run.on_host prg [ (1, floats a); (2, floats b) ])
          in
          let expected =
            Array.init m (fun i ->
                let s = ref 0. in
                for j = 0 to k - 1 do
                  s := !s +. (a.((i * k) + j) *. b.(j))
                done;
                !s)
          in
          equal values (floats expected) out);
    ]

(* Linked schedules

   The recorded programs of the Schedule suite, scheduled, compiled for the
   devices they name and linked with their storage bound to buffers of small
   integers, write what their tensors compute (Tensors), with each variable at
   the value it is run with. *)

let program name = Golden.sink ("../../codegen/schedule/" ^ name ^ ".golden")

let element dtype k : Dtype.value =
  if Dtype.is_float dtype then `Float (float_of_int k)
  else if Dtype.equal dtype Bool then `Bool (k > 0)
  else if Dtype.is_unsigned dtype then `Int (Bigint.of_int (k + 3))
  else `Int (Bigint.of_int k)

let placement (p : Ops.param_arg) =
  match p.device with
  | Some d -> d
  | None -> invalid_arg "storage without a device"

(* The storage a program is given, its parameters and buffers, each with its
   contents before the run and its buffer. *)
type storage = {
  node : Ops.t;
  arg : Ops.param_arg;
  before : Dtype.value array;
  buffer : Buffer.t;
}

(* A buffer of [d] holding [values], a file on the disk. *)
let buffer d dt values =
  if not (Rig.equal d Rig_disk.device) then Run.buffer d dt values
  else
    let file =
      Rig_disk.buffer
        (Result.get_ok
           (Rig_disk.create_file
              (Filename.concat (temp_dir ()) "file")
              (Array.length values * Dtype.itemsize dt)))
    in
    Buffer.copy ~src:(Run.buffer host dt values) ~dst:file;
    file

let storage_of ?(devices = devices) ?(seed = 0) big =
  List.filter_map
    (fun n ->
      match (Ops.op n, Ops.arg n) with
      | (Param | Buffer), Param p when p.addrspace <> Alu ->
          let before =
            Array.init (Shape.max_numel n) (fun j ->
                element p.dtype ((((j * 7) + (p.slot * 3) + seed) mod 11) - 3))
          in
          let buffer = buffer (devices (placement p)) p.dtype before in
          Some { node = n; arg = p; before; buffer }
      | _ -> None)
    (Ops.toposort ~calls:Skip big)

let bound storage =
  List.filter_map
    (fun s -> if Ops.op s.node = Buffer then Some (s.node, s.buffer) else None)
    storage

let slots storage =
  let n =
    List.fold_left
      (fun n s -> if Ops.op s.node = Param then max n (s.arg.slot + 1) else n)
      0 storage
  in
  let slots = Array.make n None in
  List.iter
    (fun s -> if Ops.op s.node = Param then slots.(s.arg.slot) <- Some s.buffer)
    storage;
  slots

let contents s =
  Array.sub (Run.values s.arg.dtype s.buffer) 0 (Shape.max_numel s.node)

let refill storage =
  List.iter
    (fun s ->
      Buffer.copy ~src:(Run.buffer host s.arg.dtype s.before) ~dst:s.buffer)
    storage

let by_slot storage f = List.map (fun s -> (s.arg.slot, f s)) storage

(* [with_values vars big] is [big] with each variable replaced by its value in
   [vars], or its bound value. *)
let with_values vars big =
  Ops.substitute ~calls:Skip ~pass:Fixed_point big
    (List.filter_map
       (fun n ->
         match (Ops.op n, Ops.arg n) with
         | Param, Param { name = Some v; addrspace = Alu; bound; _ } -> (
             match (List.assoc_opt v vars, bound) with
             | Some x, _ -> Some (n, Ops.int ~dtype:(Ops.dtype n) x)
             | None, Some x ->
                 Some (n, Ops.const ~dtype:(Ops.dtype n) (x :> Dtype.const))
             | None, None -> None)
         | _ -> None)
       (Ops.toposort ~calls:Enter big))

(* What [big] leaves in its storage when run with [vars]. *)
let expected ?(vars = []) big storage =
  let buffers = List.map (fun s -> (s.arg.slot, s.before)) storage in
  let writes = Tensors.writes ~buffers (with_values vars big) in
  by_slot storage (fun s ->
      let after = Array.copy s.before in
      List.iter
        (fun (slot, i, v) -> if slot = s.arg.slot then after.(i) <- v)
        writes;
      after)

let schedule ?(devices = devices) big =
  let linear, vars = Realized.create_linear_with_vars ~cores:Cores.host big in
  (compile ~devices linear, vars)

let linked ?(devices = devices) big =
  let compiled, vars = schedule ~devices big in
  let storage = storage_of ~devices big in
  (Engine.link ~devices ~bound:(bound storage) compiled, vars, storage)

let slot_values = list (pair int values)

let writes_what_it_computes name =
  test name (fun () ->
      let big = program name in
      let s, vars, storage = linked big in
      Engine.run ~vars s (slots storage);
      equal slot_values (expected ~vars big storage) (by_slot storage contents))

let recorded =
  [
    "add";
    "add_row_from_self";
    "assign";
    "assign_double_diamond";
    "assign_flipped_from_self";
    "assign_permuted_self";
    "attention";
    "cat";
    "chained_functions";
    "clone";
    "contiguous";
    "conv";
    "copy";
    "copy_computed";
    "copy_one";
    "copy_view";
    "disk_store";
    "disk_to";
    "disk_view_to";
    "double_matmul";
    "embedding";
    "full_invalid";
    "inline_function";
    "layernorm";
    "matmul";
    "precompiled_function";
    "precompiled_scalar";
    "read_then_overwrite";
    "reduce_multiple_paths";
    "roll_from_self";
    "select_no_lane";
    "select_no_lane_rows";
    "select_one_lane";
    "setitem";
    "softmax";
    "sort";
    "split_sum";
    "sum";
    "two_outputs";
    "variable_offset";
    "variable_reduce";
    "variable_same";
    "variable_shrink";
    "variable_two";
    "variable_unused";
  ]

(* Tensors runs no custom kernel, nor a store through a bitcast, so these two
   programs state what they write. *)

let slot storage k = List.find (fun s -> s.arg.slot = k) storage

(* custom_kernel: its kernel stores a + 1 into c, for a the double of slot 3 and
   c slot 2, and slot 4 is c + 1. *)
let runs_a_custom_kernel () =
  let s, vars, storage = linked (program "custom_kernel") in
  Engine.run ~vars s [||];
  let x = Array.map Dtype.Value.to_float (slot storage 3).before in
  equal values
    (floats (Array.map (fun x -> (2. *. x) +. 1.) x))
    (contents (slot storage 2));
  equal values
    (floats (Array.map (fun x -> (2. *. x) +. 2.) x))
    (contents (slot storage 4))

(* A custom kernel that takes the variable [n], bound to 5, among its buffers
   stores a + n + [k] into c, for a the double of slot [a] and c slot [c], and
   slot [out] is c + 1. [k] is a variable of the kernel's own, which the run
   binds. *)
let runs_a_custom_kernel_scalar ?(devices = devices) ?(k = []) ?(c = 2)
    ?(a = 3) ?(out = 4) name () =
  let s, vars, storage = linked ~devices (program name) in
  Engine.run ~vars:(k @ vars) s [||];
  let k = List.fold_left (fun _ (_, v) -> v) 0 k in
  let xs = Array.map Dtype.Value.to_int (slot storage a).before in
  let ints f = Array.map (fun x -> `Int (Bigint.of_int (f x))) xs in
  equal values (ints (fun x -> (2 * x) + 5 + k)) (contents (slot storage c));
  equal values (ints (fun x -> (2 * x) + 6 + k)) (contents (slot storage out))

(* custom_kernel_scalar_with_other_variable: slot 4 is slot 3 plus the
   variable m, bound to 70, beside custom_kernel_scalar's kernel on slots 5 to
   7. *)
let runs_beside_another_variable ?(devices = devices) () =
  runs_a_custom_kernel_scalar ~devices ~c:5 ~a:6 ~out:7
    "custom_kernel_scalar_with_other_variable" ();
  let s, vars, storage =
    linked ~devices (program "custom_kernel_scalar_with_other_variable")
  in
  Engine.run ~vars s [||];
  let xs = Array.map Dtype.Value.to_int (slot storage 3).before in
  equal values
    (Array.map (fun x -> `Int (Bigint.of_int (x + 70))) xs)
    (contents (slot storage 4))

(* Two custom kernels on CPU:1 that add a variable [k] to [a], of [n]
   elements, into their own outputs, [k] bound to [k1] in one and [k2] in the
   other. Independent, one just after the other, they run as one launch,
   and each output takes its own [k]. *)
let custom_kernels_of_one_name ?(devices = devices) ~n (k1, k2) () =
  let k = Ops.variable "k" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8) in
  let add = function
    | [ out; v; src ] ->
        (* One element takes no range, as the schedule's own kernels. *)
        let i, ends =
          if n = 1 then (Ops.int 0, Fun.id)
          else
            let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
            (i, fun st -> Ops.end_ st [ i ])
        in
        let at b = Ops.index b [ i ] in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [ ends (Ops.store (at out) Ops.O.(at src + v)) ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let a = Ops.new_buffer "CPU:1" n Int32 in
  let out v =
    let o = Ops.new_buffer "CPU:1" n Int32 in
    let bound = Shape.bind k (`Int (Bigint.of_int v)) in
    (o, List.hd (Shape.custom_kernel [ o; bound; a ] add))
  in
  let (o1, s1), (o2, s2) = (out k1, out k2) in
  let big = Ops.sink [ s1; s2 ] in
  let calls =
    Ops.src (fst (Realized.create_linear_with_vars ~cores:Cores.host big))
  in
  equal int ~msg:"launches" 1 (List.length calls);
  let s, vars, storage = linked ~devices big in
  equal
    (list (pair string int))
    ~msg:"the run's variables"
    (if k1 = k2 then [ ("k", k1) ] else [])
    vars;
  Engine.run ~vars s [||];
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  let plus v = Array.map (fun x -> `Int (Bigint.of_int (x + v))) xs in
  equal values ~msg:"k bound first" (plus k1) (contents (of_node o1));
  equal values ~msg:"k bound second" (plus k2) (contents (of_node o2))

(* A custom kernel on CPU:1 that adds [k], bound to 3, to [a], one element,
   beside a kernel of the schedule's own that adds [k] to [a] too: they run as
   one kernel, and both read [k], the run's binding or else the 3 their call
   binds. *)
let custom_kernel_beside_one_by_name ?(devices = devices) () =
  let k = Ops.variable "k" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8) in
  let bound = Shape.bind k (`Int (Bigint.of_int 3)) in
  let add = function
    | [ out; v; src ] ->
        let at b = Ops.index b [ Ops.int 0 ] in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [ Ops.store (at out) Ops.O.(at src + v) ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let a = Ops.new_buffer "CPU:1" 1 Int32 in
  let o1 = Ops.new_buffer "CPU:1" 1 Int32
  and o2 = Ops.new_buffer "CPU:1" 1 Int32 in
  let s1 = List.hd (Shape.custom_kernel [ o1; bound; a ] add) in
  let s2 =
    Ops.after o2
      [ Ops.store o2 Ops.O.(a + Shape.reshape (Ops.cast bound Int32) [ Int 1 ]) ]
  in
  let big = Ops.sink [ s1; s2 ] in
  let calls =
    Ops.src (fst (Realized.create_linear_with_vars ~cores:Cores.host big))
  in
  equal int ~msg:"kernels" 1 (List.length calls);
  let s, vars, storage = linked ~devices big in
  equal (list (pair string int)) ~msg:"the run's variables" [ ("k", 3) ] vars;
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  let plus v = Array.map (fun x -> `Int (Bigint.of_int (x + v))) xs in
  List.iter
    (fun (run, v) ->
      Engine.run ~vars:run s [||];
      let msg what = Printf.sprintf "%s, k = %d" what v in
      equal values ~msg:(msg "the custom kernel's") (plus v)
        (contents (of_node o1));
      equal values ~msg:(msg "the schedule's") (plus v) (contents (of_node o2)))
    [ ([ ("k", 7) ], 7); ([], 3) ]

(* A custom kernel on CPU:1 that adds [k], bound to 3, to [a], of four
   elements: a run that binds [k] adds the run's value, and a run that does not
   adds 3. *)
let custom_kernel_rebound ?(devices = devices) () =
  let k = Ops.variable "k" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8) in
  let add = function
    | [ out; v; src ] ->
        let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
        let at b = Ops.index b [ i ] in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [ Ops.end_ (Ops.store (at out) Ops.O.(at src + v)) [ i ] ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let a = Ops.new_buffer "CPU:1" 4 Int32
  and o = Ops.new_buffer "CPU:1" 4 Int32 in
  let bound = Shape.bind k (`Int (Bigint.of_int 3)) in
  let big = Ops.sink [ List.hd (Shape.custom_kernel [ o; bound; a ] add) ] in
  let s, vars, storage = linked ~devices big in
  equal (list (pair string int)) ~msg:"the run's variables" [ ("k", 3) ] vars;
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  let plus v = Array.map (fun x -> `Int (Bigint.of_int (x + v))) xs in
  List.iter
    (fun (run, v) ->
      Engine.run ~vars:run s [||];
      equal values ~msg:(Printf.sprintf "k = %d" v) (plus v)
        (contents (of_node o)))
    [ ([ ("k", 1) ], 1); ([ ("k", 7) ], 7); ([], 3) ]

(* A kernel of the schedule's own on CPU:1 that adds [k], bound to 3, to [a],
   of four elements: its call binds [k], so a run that binds [k] adds the run's
   value, and a run that does not adds 3. *)
let reads_its_variable ?(devices = devices) () =
  let k = Ops.variable "k" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8) in
  let bound = Shape.bind k (`Int (Bigint.of_int 3)) in
  let a = Ops.new_buffer "CPU:1" 4 Int32
  and o = Ops.new_buffer "CPU:1" 4 Int32 in
  let k4 = Shape.reshape (Ops.cast bound Int32) [ Int 1 ] in
  let big = Ops.sink [ Ops.after o [ Ops.store o Ops.O.(a + k4) ] ] in
  let s, vars, storage = linked ~devices big in
  equal (list (pair string int)) ~msg:"the run's variables" [ ("k", 3) ] vars;
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  List.iter
    (fun (run, v) ->
      Engine.run ~vars:run s [||];
      equal values ~msg:(Printf.sprintf "k = %d" v)
        (Array.map (fun x -> `Int (Bigint.of_int (x + v))) xs)
        (contents (of_node o)))
    [ ([ ("k", 7) ], 7); ([], 3) ]

(* A custom kernel on CPU:1 that adds one to the first [k] of eight elements
   of [a], [k] bound to 3, its range [k] long: a run that binds [k] adds to
   the run's number of elements, and a run that does not to 3, leaving the
   others as [o] held them. *)
let custom_kernel_sized_by_variable ?(devices = devices) () =
  let k = Ops.variable "k" (Dtype.Value.of_int 1) (Dtype.Value.of_int 8) in
  let add = function
    | [ out; v; src ] ->
        let i = Ops.range ~axis_type:Weak (Sym v) [ 0 ] in
        let at b = Ops.index b [ i ] in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [
            Ops.end_
              (Ops.store (at out) Ops.O.(at src + Ops.int ~dtype:Int32 1))
              [ i ];
          ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let a = Ops.new_buffer "CPU:1" 8 Int32
  and o = Ops.new_buffer "CPU:1" 8 Int32 in
  let bound = Shape.bind k (`Int (Bigint.of_int 3)) in
  let big = Ops.sink [ List.hd (Shape.custom_kernel [ o; bound; a ] add) ] in
  let s, vars, storage = linked ~devices big in
  equal (list (pair string int)) ~msg:"the run's variables" [ ("k", 3) ] vars;
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  let before = (of_node o).before in
  List.iter
    (fun (run, n) ->
      refill storage;
      Engine.run ~vars:run s [||];
      let want =
        Array.mapi
          (fun j x ->
            if j < n then `Int (Bigint.of_int (x + 1)) else before.(j))
          xs
      in
      equal values ~msg:(Printf.sprintf "k = %d" n) want (contents (of_node o)))
    [ ([ ("k", 5) ], 5); ([], 3) ]

(* A custom kernel on CPU:1 that takes [k], bound to 2, and closes over a
   variable named [closure], bound to 5, storing [a] plus both into [o1],
   beside a kernel of the schedule's own storing [a] plus [k] into [o0]: each
   store with its own values. *)
let custom_kernel_closes ?(devices = devices) closure () =
  let var name x =
    let v = Ops.variable name (`Int Bigint.zero) (`Int (Bigint.of_int 8)) in
    Shape.bind v (`Int (Bigint.of_int x))
  in
  let k = var "k" 2 and m = var closure 5 in
  let add = function
    | [ out; v; src ] ->
        let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
        let at b = Ops.index b [ i ] in
        let sum = Ops.O.(at src + Ops.cast v Int32 + Ops.cast m Int32) in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [ Ops.end_ (Ops.store (at out) sum) [ i ] ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let a = Ops.new_buffer "CPU:1" 4 Int32 in
  let o0 = Ops.new_buffer "CPU:1" 4 Int32
  and o1 = Ops.new_buffer "CPU:1" 4 Int32 in
  let k4 = Shape.reshape (Ops.cast k Int32) [ Int 1 ] in
  let s0 = Ops.after o0 [ Ops.store o0 Ops.O.(a + k4) ] in
  let big = Ops.sink [ s0; List.hd (Shape.custom_kernel [ o1; k; a ] add) ] in
  let s, vars, storage = linked ~devices big in
  Engine.run ~vars s [||];
  let of_node u = List.find (fun s -> s.node == u) storage in
  let xs = Array.map Dtype.Value.to_int (of_node a).before in
  let plus v = Array.map (fun x -> `Int (Bigint.of_int (x + v))) xs in
  equal values ~msg:"the schedule's" (plus 2) (contents (of_node o0));
  equal values ~msg:"the custom kernel's" (plus 7) (contents (of_node o1))

(* precompiled_symbolic: a function of the first [sz] of slot 4's four floats,
   [sz] bound to 3, returns them twice, and slot 5 takes their sum. *)
let returns_each_value () =
  let s, vars, storage = linked (program "precompiled_symbolic") in
  Engine.run ~vars s [||];
  let x = (slot storage 4).before and out = (slot storage 5).before in
  let sum i x =
    if i < 3 then `Float (2. *. Dtype.Value.to_float x) else out.(i)
  in
  equal values (Array.mapi sum x) (contents (slot storage 5))

(* The custom kernels whose variable sits among their buffers. *)
(* [name] leaves in slot [out] the integers [f] computes from what each slot
   held before. *)
let runs_to ?(devices = devices) name out f () =
  let s, vars, storage = linked ~devices (program name) in
  Engine.run ~vars s [||];
  let before k = Array.map Dtype.Value.to_int (slot storage k).before in
  equal values
    (Array.map (fun n -> `Int (Bigint.of_int n)) (f before))
    (contents (slot storage out))

let sum = Array.fold_left ( + ) 0

(* Functions and kernels with stages and sums, each result plus 1:
   custom_kernel_stage and custom_kernel_stage_table stage [r] over [r < 4]
   and read the stage at 2, the element read, or the element 2 of the table
   [10; 20; 30; 40] at that index; reduce_axis_and_range and
   reduce_singleton_axis_and_range sum their input's axes and a range of 3;
   stage_padded_slice stores the rows [r] of the stage of [r] padded by one
   each side, over [r < 2]; stage_free_range_reg reads at 2 a register stage
   of [10 i + j] over [j < 4], and stage_no_range_reg adds 1 to one of
   [10 i], over [i < 3]; after_sum is the sum of slot 2 plus slot 3's element
   ordered after the sum. *)
let stages_and_sums =
  [
    ("custom_kernel_stage", 2, fun _ -> [| 3 |]);
    ("custom_kernel_stage_table", 2, fun _ -> [| 31 |]);
    ("reduce_axis_and_range", 4, fun b -> [| (3 * sum (b 3)) + 1 |]);
    ("reduce_singleton_axis_and_range", 2, fun b -> [| (3 * sum (b 1)) + 1 |]);
    ("stage_padded_slice", 2, fun _ -> [| 1; 1; 1; 1; 1; 2; 2; 1 |]);
    ("stage_free_range_reg", 2, fun _ -> [| 3; 13; 23 |]);
    ("stage_no_range_reg", 2, fun _ -> [| 2; 12; 22 |]);
    ("after_sum", 4, fun b -> [| sum (b 2) + (b 3).(0) |]);
  ]

let custom_kernel_scalars ?(devices = devices) () =
  [
    test "a custom kernel reads the run's binding of its variable"
      (custom_kernel_rebound ~devices);
    test "a custom kernel sized by its variable runs the run's binding"
      (custom_kernel_sized_by_variable ~devices);
    cases "a custom kernel that closes over a bound variable reads its value"
      ~id:Fun.id [ "m"; "k" ]
      (fun closure -> custom_kernel_closes ~devices closure ());
    (* Only a C kernel calls a body. *)
    test "a call in a custom kernel that closes over a bound variable reads it"
      (fun () ->
        Setting.context
          [ B (Setting.machine_code, Some false) ]
          (runs_to ~devices "custom_kernel_captured_scalar" 2 (fun before ->
               Array.map (( + ) 3) (before 3))));
    test
      "custom kernels run as one that read one name at two values read each \
       its own" (custom_kernels_of_one_name ~devices ~n:1 (3, 5));
    test "custom kernels run as one that read one name at one value read it"
      (custom_kernels_of_one_name ~devices ~n:1 (3, 3));
    test "a custom kernel runs as one with a kernel that reads its name"
      (custom_kernel_beside_one_by_name ~devices);
    test
      "custom kernels of many elements run as one that read one name at two \
       values read each its own"
      (custom_kernels_of_one_name ~devices ~n:4 (3, 5));
    test "a custom kernel takes a variable between its buffers"
      (runs_a_custom_kernel_scalar ~devices "custom_kernel_scalar");
    test "a custom kernel takes a variable before its buffers"
      (runs_a_custom_kernel_scalar ~devices "custom_kernel_scalar_first");
    test "a custom kernel takes a variable beside another kernel's"
      (runs_beside_another_variable ~devices);
    test
      "a custom kernel that ignores a buffer takes a variable last and reads \
       its own"
      (runs_a_custom_kernel_scalar ~devices ~k:[ ("k", 10) ] ~c:3 ~a:5 ~out:6
         "custom_kernel_unused_then_variable");
  ]

(* assign_bitcast: slot 2 takes the bits of slot 3 plus one, a float, and slot 4
   that float. *)
let stores_through_a_bitcast () =
  let s, vars, storage = linked (program "assign_bitcast") in
  Engine.run ~vars s [||];
  let sums =
    Array.map (fun x -> Dtype.Value.to_float x +. 1.) (slot storage 3).before
  in
  let bits =
    Array.map (fun x -> `Int (Bigint.of_int32 (Int32.bits_of_float x))) sums
  in
  equal values
    (Array.map (Dtype.truncate Uint32) bits)
    (contents (slot storage 2));
  equal values (floats sums) (contents (slot storage 4))

(* variable_reduce sums the first v rows of its input. *)
let runs_each_binding () =
  let big = program "variable_reduce" in
  let s, _, storage = linked big in
  List.iter
    (fun v ->
      let vars = [ ("v", v) ] in
      refill storage;
      Engine.run ~vars s [||];
      equal slot_values ~msg:(string_of_int v)
        (expected ~vars big storage)
        (by_slot storage contents))
    [ 1; 10; 5 ]

(* Each device [CPU:k] stores twice the window of four of its twelve floats
   that starts at its start [k], plus one; the starts are variables of one
   name. Its kernels differ in their device and start alone, so they are one
   program, which each call launches with its own start. *)
let windows_at starts =
  let window (d, start) =
    let a = Ops.new_buffer d 12 Float32 and c = Ops.new_buffer d 4 Float32 in
    let v =
      Shape.bind
        (Ops.variable "start" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8))
        (`Int (Bigint.of_int start))
    in
    let w = Shape.shrink a [ Some (Sym v, Sym Ops.O.(v + int 4)) ] in
    Ops.after c [ Ops.store c Ops.O.((w * float 2.) + float 1.) ]
  in
  Ops.sink (List.map window starts)

let one_program_per_start () =
  let big = windows_at [ ("CPU:1", 0); ("CPU:2", 5); ("CPU:3", 8) ] in
  let compiled, vars = schedule big in
  equal (list (pair string int)) ~msg:"no run binds the start" [] vars;
  let libs =
    List.filter_map
      (fun u ->
        if Ops.op u <> Program then None
        else Some (Uops.binary_of u))
      (Ops.toposort ~calls:Enter compiled)
  in
  equal int ~msg:"programs" 1 (List.length (List.sort_uniq String.compare libs));
  let s, vars, storage = linked big in
  Engine.run ~vars s [||];
  equal slot_values (expected big storage) (by_slot storage contents)

(* Two kernels on CPU:1 store twice the first [n] of their eight floats, plus
   one, for [n] a variable bound to 3 in one and 6 in the other: their grids
   read the value their calls pass, and at [DEBUG=2] so do their reports'
   throughputs. *)
let sizes_from_calls ?(devices = devices) ?(debug = 0) () =
  let prefix n =
    let a = Ops.new_buffer "CPU:1" 8 Float32
    and c = Ops.new_buffer "CPU:1" 8 Float32 in
    let n =
      Shape.bind
        (Ops.variable "n" (Dtype.Value.of_int 1) (Dtype.Value.of_int 8))
        (`Int (Bigint.of_int n))
    in
    let first b = Shape.shrink b [ Some (Int 0, Sym n) ] in
    Ops.after c [ Ops.store (first c) Ops.O.((first a * float 2.) + float 1.) ]
  in
  let big = Ops.sink (List.map prefix [ 3; 6 ]) in
  let storage =
    Setting.context
      [ B (Setting.debug, debug) ]
      (fun () ->
        let s, vars, storage = linked ~devices big in
        Engine.run ~vars s [||];
        storage)
  in
  equal slot_values (expected big storage) (by_slot storage contents)

(* A kernel on CPU:1 adds two elements of four to two elements of eight,
   each window starting at a variable named [s] bound to 1, of the ranges
   [0, 2] and [0, 6] its buffer allows, the second of type [dtype]. One name
   is one value: a run that binds [s] to 0 moves both windows. *)
let one_name_two_ranges ?(devices = devices) dtype =
  let start ?dtype hi =
    Shape.bind
      (Ops.variable ?dtype "s" (Dtype.Value.of_int 0) (Dtype.Value.of_int hi))
      (`Int Bigint.one)
  in
  let window b s = Shape.shrink b [ Some (Sym s, Sym Ops.O.(s + int 2)) ] in
  let a = Ops.new_buffer "CPU:1" 4 Float32
  and b = Ops.new_buffer "CPU:1" 8 Float32
  and o = Ops.new_buffer "CPU:1" 2 Float32 in
  let x = Ops.O.(window a (start 2) + window b (start ~dtype 6)) in
  let big = Ops.sink [ Ops.after o [ Ops.store o x ] ] in
  let s, vars, storage = linked ~devices big in
  equal (list (pair string int)) ~msg:"the run's variables" [ ("s", 1) ] vars;
  let vars = [ ("s", 0) ] in
  Engine.run ~vars s [||];
  equal slot_values (expected ~vars big storage) (by_slot storage contents)

(* A kernel on CPU:1 stores [s + s * s] for variables named [s] of types
   int32 and int64, bound to 100000, the product read through the int64 one:
   past int32's range, which one value of both types computes in 64 bits,
   whichever variable the sum reads first. *)
let one_name_two_types ?(devices = devices) order =
  let s dtype =
    Shape.bind
      (Ops.variable ~dtype "s" (Dtype.Value.of_int 0)
         (Dtype.Value.of_int 100000))
      (Dtype.Value.of_int 100000)
  in
  let narrow = Ops.cast (s Int32) Int64 and wide = s Int64 in
  let product = Ops.O.(wide * wide) in
  let x =
    if order = "int32 first" then Ops.O.(narrow + product)
    else Ops.O.(product + narrow)
  in
  let o = Ops.new_buffer "CPU:1" 1 Int64 in
  let big =
    Ops.sink [ Ops.after o [ Ops.store o (Shape.reshape x [ Int 1 ]) ] ]
  in
  let s, vars, storage = linked ~devices big in
  Engine.run ~vars s [||];
  equal slot_values (expected ~vars big storage) (by_slot storage contents)

(* The bits of a float64 padded twice, on the outer padding alone: its element
   is invalid in the inner pad, so the kernel's float64 branch folds away and
   the padding's value [v] must keep the float64's width. *)
let bitcast_of_outer_padding v () =
  let x = Shape.reshape (Ops.float ~dtype:Float64 2.) [ Int 1 ] in
  let o = Ops.new_buffer "CPU" 1 Int64 in
  let pad ?value u p = Shape.pad ?value u [ Some (Int p, Int (1 - p)) ] in
  let outer = pad ~value:(`Float v) (pad x 0) 1 in
  let bits = Ops.bitcast (Shape.shrink outer [ Some (Int 0, Int 1) ]) Int64 in
  let big = Ops.sink [ Ops.after o [ Ops.store o bits ] ] in
  let s, vars, storage = linked big in
  Engine.run ~vars s (slots storage);
  equal (list values)
    [ [| `Int (Bigint.of_int64 (Int64.bits_of_float v)) |] ]
    (List.map contents storage)

(* The pad_idiv programs pad integer quotients of their inputs: of the inputs
   themselves, of a stored divisor at least 1, padded twice, and shrunk. Their
   inputs hold no zero: a kernel divides by zero only on the padding, which
   reads zeros and whose quotients the pad drops. *)
let divides_on_padding name () =
  let big = program name in
  let s, vars, storage = linked big in
  let nonzero : Dtype.value -> Dtype.value = function
    | `Int z when Bigint.equal z Bigint.zero -> `Int Bigint.one
    | v -> v
  in
  let storage =
    List.map (fun s -> { s with before = Array.map nonzero s.before }) storage
  in
  refill storage;
  Engine.run ~vars s (slots storage);
  equal slot_values (expected ~vars big storage) (by_slot storage contents)

(* [parameterized name] is the recorded program [name] linked with its buffers
   made parameters of their slots, which each run binds, and the program with
   those parameters. [unbind] drops the values its calls pass their
   variables. *)
let parameterized ?(devices = devices) ?(unbind = false) name =
  let big = program name in
  let parameters =
    List.filter_map
      (fun n ->
        if Ops.op n = Buffer then Some (n, Ops.replace ~op:Param n) else None)
      (Ops.toposort ~calls:Skip big)
  in
  let linear, vars = Realized.create_linear_with_vars ~cores:Cores.host big in
  let unbound =
    if not unbind then []
    else
      List.filter_map
        (fun n ->
          if Shape.is_bound_var n then Some (n, Shape.unbound n) else None)
        (Ops.toposort ~calls:Skip linear)
  in
  let compiled =
    compile ~devices
      (Ops.substitute ~calls:Skip ~pass:Fixed_point linear
         (parameters @ unbound))
  in
  ( Engine.link ~devices compiled,
    vars,
    Ops.substitute ~calls:Skip ~pass:Fixed_point big parameters )

let runs_on_its_slots ?(devices = devices) name () =
  let s, vars, big = parameterized ~devices name in
  List.iter
    (fun storage ->
      Engine.run ~vars s (slots storage);
      equal slot_values (expected ~vars big storage) (by_slot storage contents))
    [ storage_of ~devices big; storage_of ~devices ~seed:5 big ]

(* A copy reads bytes wherever they start: copy runs with the buffer of slot 1,
   which only its copy reads, 4 bytes past a 16-byte boundary, the parameter's
   phase 0. *)
let copies_off_phase () =
  let s, vars, big = parameterized "copy" in
  let storage =
    List.map
      (fun s ->
        if s.arg.slot <> 1 then s
        else { s with buffer = off_phase s.buffer })
      (storage_of big)
  in
  Engine.run ~vars s (slots storage);
  equal slot_values (expected ~vars big storage) (by_slot storage contents)

(* Floats 1 to 8 of sixteen store one more than twice floats 0 to 7, doubled
   into other storage first: the store's kernel reads that storage, which a
   kernel that runs before it fills, and stores into a view of its floats. *)
let stores_rows_read_elsewhere () =
  let buffer = Ops.new_buffer "CPU" 16 Float32
  and other = Ops.new_buffer "CPU" 8 Float32 in
  let run lo = Shape.shrink buffer [ Some (Int lo, Int (lo + 8)) ] in
  let doubled =
    Ops.after other [ Ops.store other Ops.O.(run 0 * float 2.) ]
  in
  let big =
    Ops.sink
      [ Ops.after buffer [ Ops.store (run 1) Ops.O.(doubled + float 1.) ] ]
  in
  let s, vars, storage = linked big in
  Engine.run ~vars s [||];
  equal slot_values (expected big storage) (by_slot storage contents)

(* A range of three trips around a call of a kernel that adds one to four
   floats, each trip on the next four of twelve. *)
(* A kernel that stores its parameter 1 plus one into its parameter 0, four
   floats. *)
let add_one =
  let open Ops.O in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let at slot = Ops.index (Shape.placeholder ~slot [ 4 ] Float32) [ i ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"add_one" ())
    [ Ops.end_ (Ops.store (at 0) (at 1 + Ops.O.float 1.)) [ i ] ]

let runs_once_per_trip () =
  let open Ops.O in
  let one = add_one in
  let out = Ops.new_buffer "CPU" 12 Float32
  and src = Ops.new_buffer "CPU" 12 Float32 in
  let r = Ops.range ~axis_type:Weak (Int 3) [ 7 ] in
  let trip b =
    Shape.shrink b
      [ Some (Sym (r * Ops.int 4), Sym ((r * Ops.int 4) + Ops.int 4)) ]
  in
  let linear =
    Ops.v Op.Linear
      ~src:[ Ops.end_ (Ops.call one [ trip out; trip src ]) [ r ] ]
  in
  let compiled = compile ~devices linear in
  let xs = Array.init 12 Float.of_int in
  let out_buffer = Run.buffer host Float32 (floats (Array.make 12 0.)) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (out, out_buffer); (src, Run.buffer host Float32 (floats xs));
        ]
      compiled
  in
  Engine.run s [||];
  equal values
    (floats (Array.map (fun x -> x +. 1.) xs))
    (Run.values Float32 out_buffer)

(* A scan of three trips, scheduled from its program: a carry [c] of four
   floats, updated in place, and rows of four of [xs] and [ys]. Each trip stores
   [c * 2] into its row of [ys], then adds its row of [xs] to [c]. *)
let scans_with_a_carry () =
  let k = 4 and n = 3 in
  let cpu = "CPU" in
  let p slot = Shape.param ~shape:[ Int k ] ~device:cpu slot Float32 in
  let body =
    Ops.sink
      [
        Ops.store (p 0) Ops.O.(p 0 + p 1);
        Ops.store (p 2) Ops.O.(p 0 * float 2.);
      ]
  in
  let c = Ops.new_buffer cpu k Float32
  and xs = Ops.new_buffer cpu (n * k) Float32
  and ys = Ops.new_buffer cpu (n * k) Float32 in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ] in
  let row b =
    Shape.shrink b
      [ Some (Sym Ops.O.(r * int k), Sym Ops.O.((r * int k) + int k)) ]
  in
  let e =
    Ops.end_ (Ops.call ~precompile:true body [ c; row xs; row ys ]) [ r ]
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after c [ e ]; Ops.after ys [ e ] ])
  in
  let compiled = compile ~devices linear in
  let c0 = [| 1.; 2.; 3.; 4. |] and x = Array.init (n * k) Float.of_int in
  let c_buffer = Run.buffer host Float32 (floats c0)
  and ys_buffer = Run.buffer host Float32 (floats (Array.make (n * k) 0.)) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (c, c_buffer);
          (xs, Run.buffer host Float32 (floats x));
          (ys, ys_buffer);
        ]
      compiled
  in
  Engine.run s [||];
  let carry = Array.copy c0 and y = Array.make (n * k) 0. in
  for t = 0 to n - 1 do
    for j = 0 to k - 1 do
      y.((t * k) + j) <- carry.(j) *. 2.;
      carry.(j) <- carry.(j) +. x.((t * k) + j)
    done
  done;
  equal values ~msg:"the carry" (floats carry) (Run.values Float32 c_buffer);
  equal values ~msg:"the rows" (floats y) (Run.values Float32 ys_buffer)

(* The number of calls in the body of [linear]'s one loop. *)
let calls_in_loop linear =
  match Ops.src linear with
  | [ l ] when Ops.op l = End -> List.length (Ops.src (Ops.nth l 0))
  | entries -> failf "%d entries, not one loop" (List.length entries)

(* Carries of a scan of five trips on [d], each of 64 floats updated in place by
   its function of [updates] from its initial values: the number of calls in the
   scan's body, and each carry's bits after the run. *)
let carried ?(devices = devices) d updates =
  let k = 64 and n = 5 in
  let p slot = Shape.param ~shape:[ Int k ] ~device:d slot Float32 in
  let cs = List.map (fun _ -> Ops.new_buffer d k Float32) updates in
  let body =
    Ops.sink (List.mapi (fun i (f, _) -> Ops.store (p i) (f (p i))) updates)
  in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ] in
  let e = Ops.end_ (Ops.call ~precompile:true body cs) [ r ] in
  let linear, vars =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink (List.map (fun c -> Ops.after c [ e ]) cs))
  in
  let calls = calls_in_loop linear in
  let bufs =
    List.map2
      (fun c (_, init) ->
        (c, Run.buffer (devices d) Float32 (floats (Array.init k init))))
      cs updates
  in
  let s = Engine.link ~devices ~bound:bufs (compile ~devices linear) in
  Engine.run ~vars s [||];
  let bits b =
    Array.map
      (function `Float x -> Int64.bits_of_float x | _ -> fail "a float")
      (Run.values Float32 b)
  in
  (calls, List.map (fun (_, b) -> bits b) bufs)

(* Two independent carries of one domain run as one call each trip, and leave
   the bits each leaves run as a scan of its own. *)
let carries_merged ?(devices = devices) d () =
  let scaled =
    ( (fun c -> Ops.O.((c * float 1.5) + float 0.25)),
      fun j -> Float.of_int j /. 7. )
  and decayed =
    ( (fun c -> Ops.O.(Ops.exp2 (c * float (-0.5)) * float 0.75)),
      fun j -> Float.of_int (j - 30) /. 3. )
  in
  let calls, merged = carried ~devices d [ scaled; decayed ] in
  equal int ~msg:"calls a trip" 1 calls;
  let apart =
    List.concat_map
      (fun u -> snd (carried ~devices d [ u ]))
      [ scaled; decayed ]
  in
  equal (list (array int64)) ~msg:"bits" apart merged

(* [plus j u] is [u] plus a variable [k] of [0, 1] bound to [j]. *)
let plus j u =
  let k = Ops.variable "k" (`Int Bigint.zero) (`Int Bigint.one) in
  Ops.O.(u + Ops.cast (Shape.bind k (`Int (Bigint.of_int j))) Float32)

(* Two carries of a scan whose updates read one name bound to 0 in one and 1
   in the other run as one call each trip, and leave the bits each leaves run
   as a scan of its own. *)
let carries_bound_apart ?(devices = devices) d () =
  let update j =
    ( (fun c -> plus j Ops.O.(c * float 0.5)),
      fun i -> Float.of_int (i - (8 * j)) )
  in
  let calls, merged = carried ~devices d [ update 0; update 1 ] in
  equal int ~msg:"calls a trip" 1 calls;
  let apart =
    List.concat_map
      (fun u -> snd (carried ~devices d [ u ]))
      [ update 0; update 1 ]
  in
  equal (list (array int64)) ~msg:"bits" apart merged

(* Two outputs of a scan of three trips on [d] that share the exponential of
   an input, plus one name bound to 0 in one and 1 in the other, are one
   kernel that stores each with its own value. *)
let stores_bound_apart ?(devices = devices) d () =
  let p slot = Shape.param ~shape:[ Int 4 ] ~device:d slot Float32 in
  let shared = Ops.exp2 (p 2) in
  let body =
    Ops.sink
      [ Ops.store (p 0) (plus 0 shared); Ops.store (p 1) (plus 1 shared) ]
  in
  let bufs = List.init 3 (fun _ -> Ops.new_buffer d 4 Float32) in
  let r = Ops.range ~axis_type:Loop (Int 3) [ 100 ] in
  let e = Ops.end_ (Ops.call ~precompile:true body bufs) [ r ] in
  let outs = [ List.nth bufs 0; List.nth bufs 1 ] in
  let linear, vars =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink (List.map (fun b -> Ops.after b [ e ]) outs))
  in
  equal int ~msg:"calls a trip" 1 (calls_in_loop linear);
  let x = [| -1.; 0.; 2.; 3. |] in
  let given =
    List.map (fun _ -> Run.buffer (devices d) Float32 (floats x)) bufs
  in
  let s =
    Engine.link ~devices ~bound:(List.combine bufs given)
      (compile ~devices linear)
  in
  Engine.run ~vars s [||];
  let stored j = floats (Array.map (fun v -> (2. ** v) +. Float.of_int j) x) in
  equal (list values) [ stored 0; stored 1 ]
    (List.map (Run.values Float32) [ List.nth given 0; List.nth given 1 ])

(* A scan of three trips on [d] whose body stores its input plus [k], bound to
   2, and calls a custom kernel that takes [k] and closes over a variable named
   [closure], bound to 5, storing the input plus both: one kernel a trip, each
   store with its own values, whether [closure] is another name, which a run
   reads by name, or [k] at another value, which the loop's call passes. *)
let custom_kernel_closes_in_loop ?(devices = devices) ~closure d () =
  let p slot = Shape.param ~shape:[ Int 4 ] ~device:d slot Float32 in
  let var name x =
    let v = Ops.variable name (`Int Bigint.zero) (`Int (Bigint.of_int 8)) in
    Shape.bind v (`Int (Bigint.of_int x))
  in
  let k = var "k" 2 and m = var closure 5 in
  let add = function
    | [ out; v; src ] ->
        let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
        let at b = Ops.index b [ i ] in
        Ops.sink
          ~kernel:(Ops.kernel_info ())
          [
            Ops.end_
              (Ops.store (at out)
                 Ops.O.(at src + Ops.cast v Float32 + Ops.cast m Float32))
              [ i ];
          ]
    | _ -> invalid_arg "add takes three arguments"
  in
  let body =
    Ops.sink
      [
        Ops.store (p 0) Ops.O.(p 2 + Ops.cast k Float32);
        List.hd (Shape.custom_kernel [ p 1; k; p 2 ] add);
      ]
  in
  let bufs = List.init 3 (fun _ -> Ops.new_buffer d 4 Float32) in
  let r = Ops.range ~axis_type:Loop (Int 3) [ 100 ] in
  let e = Ops.end_ (Ops.call ~precompile:true body bufs) [ r ] in
  let outs = [ List.nth bufs 0; List.nth bufs 1 ] in
  let linear, vars =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink (List.map (fun b -> Ops.after b [ e ]) outs))
  in
  equal int ~msg:"calls a trip" 1 (calls_in_loop linear);
  let x = [| -1.; 0.; 2.; 3. |] in
  let given =
    List.map (fun _ -> Run.buffer (devices d) Float32 (floats x)) bufs
  in
  let s =
    Engine.link ~devices ~bound:(List.combine bufs given)
      (compile ~devices linear)
  in
  Engine.run ~vars s [||];
  let plus j = floats (Array.map (fun v -> v +. Float.of_int j) x) in
  equal (list values) [ plus 2; plus 7 ]
    (List.map (Run.values Float32) [ List.nth given 0; List.nth given 1 ])

(* A copy of 16 floats of the host stored into rows 2 and 3 of an 8 by 8 grid
   on a software device writes those rows, and leaves the others as they
   were. *)
let copies_into_rows () =
  let dst = Ops.new_buffer "CPU:1" 64 Float32 in
  let src = Ops.new_buffer "CPU" 16 Float32 in
  let rows =
    Shape.shrink (Shape.reshape dst [ Int 8; Int 8 ]) [ Some (Int 2, Int 4); None ]
  in
  let value = Ops.copy_to_device (Shape.reshape src [ Int 2; Int 8 ]) "CPU:1" in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after dst [ Ops.store rows value ] ])
  in
  let before = Array.init 64 (fun i -> -.Float.of_int i) in
  let x = Array.init 16 (fun i -> Float.of_int (i + 1)) in
  let into = Run.buffer (device "CPU:1") Float32 (floats before) in
  let s =
    Engine.link ~devices
      ~bound:[ (dst, into); (src, Run.buffer host Float32 (floats x)) ]
      (compile linear)
  in
  Engine.run s [||];
  let expected = Array.mapi (fun i v -> if i >= 16 && i < 32 then x.(i - 16) else v) before in
  equal values (floats expected) (Run.values Float32 into)

(* [linear] with the flag [f] of its loop first copied from a new buffer of [d],
   which holds the flag's first value, and that buffer. A loop's flag is storage
   the schedule makes, which no run binds. *)
let flag_from d f linear =
  let init = Ops.new_buffer d 1 Bool in
  (init, Ops.v Op.Linear ~src:(Kernel_calls.copy_call f init :: Ops.src linear))

(* A loop of at most [max] trips on the device [d] around a call that adds one
   to a carry [c], from zero, stores the carry it read into its row of [ys], 16
   bytes apart, and stores into the flag [f] whether the new carry is below
   [limit], which the call loads, so that every limit runs one program. The
   flag starts as [0 < limit]. Is the schedule linked, with its carry and its
   rows. *)
let flag_loop ?(devices = devices) d (limit, max) =
  let at = d in
  let p slot dt = Shape.param ~shape:[ Int 1 ] ~device:at slot dt in
  let next = Ops.O.(p 0 Float32 + float 1.) in
  let body =
    Ops.sink
      [
        Ops.store (p 0 Float32) next;
        Ops.store (p 1 Bool) Ops.O.(next < p 3 Float32);
        Ops.store (p 2 Float32) (p 0 Float32);
      ]
  in
  let c = Ops.new_buffer at 1 Float32
  and f = Ops.new_buffer at 1 Bool
  and ys = Ops.new_buffer at (4 * max) Float32
  and lim = Ops.new_buffer at 1 Float32 in
  let r = Ops.range ~axis_type:Loop (Int max) [ 100 ] in
  let row =
    Shape.shrink ys
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 1)) ]
  in
  let e =
    Ops.backedge
      (Ops.call ~precompile:true body [ c; f; row; lim ])
      ~loop:r ~cond:f
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after c [ e ]; Ops.after f [ e ]; Ops.after ys [ e ] ])
  in
  let init, linear = flag_from d f linear in
  let compiled = compile ~devices linear in
  let on = devices d in
  let c_buffer = Run.buffer on Float32 [| `Float 0. |]
  and f_buffer = Run.buffer on Bool [| `Bool (0 < limit) |]
  and ys_buffer = Run.buffer on Float32 (floats (Array.make (4 * max) (-1.)))
  and lim_buffer = Run.buffer on Float32 [| `Float (Float.of_int limit) |] in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (c, c_buffer); (init, f_buffer); (ys, ys_buffer); (lim, lim_buffer);
        ]
      compiled
  in
  (s, c_buffer, ys_buffer)

(* A run of [flag_loop] makes [min max limit] trips, none for a limit of [0]
   or below. *)
let loops_while_a_flag_holds ?devices d (limit, max) =
  let s, c_buffer, ys_buffer = flag_loop ?devices d (limit, max) in
  Engine.run s [||];
  let trips = Int.min max (Int.max limit 0) in
  equal values ~msg:"the carry"
    (floats [| Float.of_int trips |])
    (Run.values Float32 c_buffer);
  equal values ~msg:"the rows"
    (floats
       (Array.init (4 * max) (fun i ->
            if i mod 4 = 0 && i / 4 < trips then Float.of_int (i / 4) else -1.)))
    (Run.values Float32 ys_buffer)

(* A kernel that stores [f] of the one element of its parameter 1, of dtype
   [src], into the one element of its parameter 0, of dtype [dst]. *)
let scalar_kernel name ~dst ~src f =
  let i = Ops.range ~axis_type:Weak (Int 1) [ 0 ] in
  let at slot dt = Ops.index (Shape.placeholder ~slot [ 1 ] dt) [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.end_ (Ops.store (at 0 dst) (f (at 1 src))) [ i ] ]

(* A kernel that stores whether twice the one float of its parameter 1 is
   below the one float of its parameter 2, the limit, into its parameter 0:
   every limit runs one program. *)
let below =
  let i = Ops.range ~axis_type:Weak (Int 1) [ 0 ] in
  let at slot dt = Ops.index (Shape.placeholder ~slot [ 1 ] dt) [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"below" ())
    [
      Ops.end_
        (Ops.store (at 0 Bool) Ops.O.(at 1 Float32 * float 2. < at 2 Float32))
        [ i ];
    ]

(* A buffer of [d] holding [limit]. *)
let limit_buffer d limit =
  Run.buffer d Float32 [| `Float (Float.of_int limit) |]

(* A loop of at most [max] trips on the device [d] around four calls each trip:
   the first stores [c + 1] into [t], and the others read it to store [2 t] into
   the carry [c], whether [2 t] is below [limit] into the flag [f], and [t] into
   its row of [ys], 16 bytes apart. Each call after the first reads what the
   first wrote in the same trip, and the first reads the carry the second wrote
   in the trip before. The flag starts as [0 < limit]. *)
let loops_around_calls ?(devices = devices) d (limit, max) =
  let at = d in
  let k name dst f = scalar_kernel name ~dst ~src:Float32 f in
  let inc = k "inc" Float32 (fun x -> Ops.O.(x + float 1.))
  and twice = k "twice" Float32 (fun x -> Ops.O.(x * float 2.))
  and copy = k "copy" Float32 Fun.id in
  let c = Ops.new_buffer at 1 Float32
  and t = Ops.new_buffer at 1 Float32
  and f = Ops.new_buffer at 1 Bool
  and ys = Ops.new_buffer at (4 * max) Float32
  and lim = Ops.new_buffer at 1 Float32 in
  let r = Ops.range ~axis_type:Loop (Int max) [ 100 ] in
  let row =
    Shape.shrink ys
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 1)) ]
  in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Ops.backedge
            (Ops.v Op.Linear
               ~src:
                 [
                   Ops.call inc [ t; c ];
                   Ops.call twice [ c; t ];
                   Ops.call below [ f; t; lim ];
                   Ops.call copy [ row; t ];
                 ])
            ~loop:r ~cond:f;
        ]
  in
  let init, linear = flag_from d f linear in
  let compiled = compile ~devices linear in
  let on = devices d in
  let c_buffer = Run.buffer on Float32 [| `Float 0. |]
  and ys_buffer = Run.buffer on Float32 (floats (Array.make (4 * max) (-1.))) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (c, c_buffer);
          (t, Run.buffer on Float32 [| `Float (-1.) |]);
          (init, Run.buffer on Bool [| `Bool (0 < limit) |]);
          (ys, ys_buffer);
          (lim, limit_buffer on limit);
        ]
      compiled
  in
  Engine.run s [||];
  (* The carry after [k] trips is [2^(k+1) - 2]; a trip runs while the carry
     before it is below [limit], at most [max] of them. *)
  let carry k = Float.of_int ((1 lsl (k + 1)) - 2) in
  let rec trips k =
    if k < max && carry k < Float.of_int limit then trips (k + 1) else k
  in
  let trips = trips 0 in
  cover "no trip" (trips = 0);
  cover "stops on its flag" (trips > 0 && trips < max);
  cover "stops at its trips" (trips = max);
  equal values ~msg:"the carry"
    (floats [| carry trips |])
    (Run.values Float32 c_buffer);
  equal values ~msg:"the rows"
    (floats
       (Array.init (4 * max) (fun i ->
            if i mod 4 = 0 && i / 4 < trips then carry (i / 4) +. 1. else -1.)))
    (Run.values Float32 ys_buffer)

(* A loop's limit and trips. Limits -1 and 0 run no trip: 2 of 42 values, which
   a uniform draw of 30 misses a quarter of the time, so they are drawn half the
   time. A draw stops on its flag a fifth of the time, which 30 draws miss in
   about one run in 600: an example of each ending holds the covers on every
   run. *)
let loop_bounds =
  Gen.(pair (one_of [ int_range (-1) 0; int_range 1 40 ]) (int_range 1 6))

let loops_around_calls_on_the_host =
  prop ~count:30 ~examples:[ (0, 3); (10, 6); (40, 2) ]
    "a loop runs its calls in order each trip while its flag holds" loop_bounds
    (fun bounds -> loops_around_calls "CPU" bounds)

(* Where a loop of [loops_across_devices] computes its flag. *)
type flag_side = Host_program | Gpu_kernel

(* [loops_around_calls]'s loop with its calls on the GPU [gpu] and on the host:
   a kernel on [gpu] stores [c + 1] into [t], a move copies [t] into [t'] on
   the host, host programs store [2 t'] into [c'] and [t'] into its row of
   [ys], and a move copies [c'] into the carry [c]. The flag [f] holds whether
   [2 t] is below [limit]: a host program stores it from [t'], or a kernel on
   [gpu] from [t]. Each trip's host programs read what its kernel wrote, and
   each trip's kernel what the host programs of the trip before wrote. *)
let loops_across_devices ~devices ~flag gpu (limit, max) =
  let k name dst f = scalar_kernel name ~dst ~src:Float32 f in
  let inc = k "inc" Float32 (fun x -> Ops.O.(x + float 1.))
  and twice = k "twice" Float32 (fun x -> Ops.O.(x * float 2.))
  and copy = k "copy" Float32 Fun.id in
  let flag_device =
    match flag with Host_program -> "CPU" | Gpu_kernel -> gpu
  in
  let on_gpu = gpu and on_host = "CPU" in
  let c = Ops.new_buffer on_gpu 1 Float32
  and t = Ops.new_buffer on_gpu 1 Float32
  and t' = Ops.new_buffer on_host 1 Float32
  and c' = Ops.new_buffer on_host 1 Float32
  and f = Ops.new_buffer flag_device 1 Bool
  and ys = Ops.new_buffer on_host (4 * max) Float32
  and lim = Ops.new_buffer flag_device 1 Float32 in
  let r = Ops.range ~axis_type:Loop (Int max) [ 100 ] in
  let row =
    Shape.shrink ys
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 1)) ]
  in
  let flag_call =
    match flag with
    | Host_program -> Ops.call below [ f; t'; lim ]
    | Gpu_kernel -> Ops.call below [ f; t; lim ]
  in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Ops.backedge
            (Ops.v Op.Linear
               ~src:
                 [
                   Ops.call inc [ t; c ];
                   Kernel_calls.copy_call t' t;
                   Ops.call twice [ c'; t' ];
                   flag_call;
                   Ops.call copy [ row; t' ];
                   Kernel_calls.copy_call c c';
                 ])
            ~loop:r ~cond:f;
        ]
  in
  let init, linear = flag_from flag_device f linear in
  let compiled = compile ~devices linear in
  let on = devices gpu in
  let one d x = Run.buffer d Float32 [| `Float x |] in
  let c_buffer = one on 0.
  and ys_buffer =
    Run.buffer host Float32 (floats (Array.make (4 * max) (-1.)))
  in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (c, c_buffer);
          (t, one on (-1.));
          (t', one host (-1.));
          (c', one host (-1.));
          ( init,
            Run.buffer (devices flag_device) Bool [| `Bool (0 < limit) |] );
          (ys, ys_buffer);
          (lim, limit_buffer (devices flag_device) limit);
        ]
      compiled
  in
  Engine.run s [||];
  (* As in [loops_around_calls]: the carry after [k] trips is [2^(k+1) - 2]. *)
  let carry k = Float.of_int ((1 lsl (k + 1)) - 2) in
  let rec trips k =
    if k < max && carry k < Float.of_int limit then trips (k + 1) else k
  in
  let trips = trips 0 in
  cover "no trip" (trips = 0);
  cover "stops on its flag" (trips > 0 && trips < max);
  cover "stops at its trips" (trips = max);
  equal values ~msg:"the carry"
    (floats [| carry trips |])
    (Run.values Float32 c_buffer);
  equal values ~msg:"the rows"
    (floats
       (Array.init (4 * max) (fun i ->
            if i mod 4 = 0 && i / 4 < trips then carry (i / 4) +. 1. else -1.)))
    (Run.values Float32 ys_buffer)

(* [loops_across_devices] on the GPU [gpu], its flag computed on each side. *)
let loops_across_devices_on ~devices gpu =
  let on (flag, side) =
    prop ~count:30 ~examples:[ (0, 3); (10, 6); (40, 2) ] side loop_bounds
      (loops_across_devices ~devices ~flag gpu)
  in
  group
    "a loop of a kernel and host programs runs them in order each trip while \
     its flag holds"
    (List.map on
       [
         (Host_program, "its flag of a host program");
         (Gpu_kernel, "its flag of a kernel");
       ])

(* A loop's flag is storage of one boolean: a view of one element of wider
   storage is refused, since the engine reads the storage it names. *)
let refuses_a_view_as_flag () =
  let at = "CPU" in
  let p = Shape.param ~shape:[ Int 1 ] ~device:at 0 Float32 in
  let body = Ops.sink [ Ops.store p Ops.O.(p + float 1.) ] in
  let c = Ops.new_buffer at 1 Float32 and f = Ops.new_buffer at 2 Bool in
  let r = Ops.range ~axis_type:Loop (Int 3) [ 100 ] in
  let flag = Shape.shrink f [ Some (Int 1, Int 2) ] in
  let e =
    Ops.backedge (Ops.call ~precompile:true body [ c ]) ~loop:r ~cond:flag
  in
  raises_match
    (function
      | Invalid_argument m ->
          String.starts_with ~prefix:"UOp verification failed" m
          && List.exists
               (String.equal "Ops.BACKEDGE")
               (String.split_on_char ' ' m)
      | _ -> false)
    (fun () ->
      Realized.create_linear_with_vars ~cores:Cores.host
        (Ops.sink [ Ops.after c [ e ] ]))

let loops_on_the_host =
  prop "a loop runs its call while its flag holds, at most its trips"
    Gen.(pair (int_range (-1) 6) (int_range 1 5))
    (fun bounds -> loops_while_a_flag_holds "CPU" bounds)

(* The scalar arguments a loop of [n] trips gives its call, as functions of the
   range and of the trip. *)
let trip_arguments n =
  [
    ("r", Fun.id, Fun.id);
    ("2r + 1", (fun r -> Ops.O.((r * int 2) + int 1)), fun t -> (2 * t) + 1);
    ("n - 1 - r", (fun r -> Ops.O.(int (Int.pred n) - r)), fun t -> n - 1 - t);
  ]

(* A loop of [n] trips of the range [axis] on the device [d] around a call that
   stores its scalar argument, an expression of the range, into its row of [ys],
   16 bytes apart, compiled, with [ys] and the buffer the flag [f] starts from
   ([flag_from]). With [limit], the loop is a back edge, at most [n] trips,
   whose call also stores into [f] whether its argument plus one is below
   [limit]. *)
let trip_loop ?(devices = devices) ?limit ?(axis = 100) d n arg =
  let at = d in
  let index = Shape.param ~addrspace:Alu 2 Int32 in
  let p slot dt = Shape.param ~shape:[ Int 1 ] ~device:at slot dt in
  let flag =
    match limit with
    | None -> []
    | Some limit ->
        [
          Ops.store (p 1 Bool)
            (Shape.reshape Ops.O.(index + int 1 < int limit) [ Int 1 ]);
        ]
  in
  let body =
    Ops.sink (Ops.store (p 0 Int32) (Shape.reshape index [ Int 1 ]) :: flag)
  in
  let f = Ops.new_buffer at 1 Bool and ys = Ops.new_buffer at (4 * n) Int32 in
  let r = Ops.range ~axis_type:Loop (Int n) [ axis ] in
  let row =
    Shape.shrink ys
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 1)) ]
  in
  let call = Ops.call ~precompile:true body [ row; f; arg r ] in
  let e =
    match limit with
    | None -> Ops.end_ call [ r ]
    | Some _ -> Ops.backedge call ~loop:r ~cond:f
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after ys [ e ]; Ops.after f [ e ] ])
  in
  let init, linear = flag_from d f linear in
  (compile ~devices linear, ys, init)

let reads_its_trip ?(devices = devices) ?limit d n (_, arg, expected) =
  let compiled, ys, f = trip_loop ~devices ?limit d n arg in
  let on = devices d in
  let ys_buffer =
    Run.buffer on Int32 (Array.make (4 * n) (`Int Bigint.minus_one))
  in
  (* A trip runs while the flag the trip before stored holds. *)
  let rec trips t =
    match limit with
    | Some l when t > 0 && expected (t - 1) + 1 >= l -> t
    | _ -> if t < n then trips (t + 1) else t
  in
  let trips = trips 0 in
  let s =
    Engine.link ~devices
      ~bound:
        [ (ys, ys_buffer); (f, Run.buffer on Bool [| `Bool true |]) ]
      compiled
  in
  Engine.run s [||];
  equal values
    (Array.init (4 * n) (fun i ->
         if i mod 4 = 0 && i / 4 < trips then
           `Int (Bigint.of_int (expected (i / 4)))
         else `Int Bigint.minus_one))
    (Run.values Int32 ys_buffer)

(* Loops of 5 and 9 trips, of two ranges, around one call of their trip compile
   one program: it names its trip by its slot, whatever the range and its
   trips. *)
let one_program_for_any_loop () =
  let _, arg, _ = List.nth (trip_arguments 5) 1 in
  let programs axis n =
    let compiled, _, _ = trip_loop ~axis "CPU" n arg in
    List.filter_map
      (fun u ->
        if Ops.op u <> Program then None
        else Some (Uops.binary_of u))
      (Ops.toposort ~calls:Enter compiled)
  in
  equal int 1
    (List.length
       (List.sort_uniq String.compare (programs 100 5 @ programs 101 9)))

(* A back edge whose flag is bound to a buffer reads that buffer: trip 0 stores
   [1 < 2] and trip 1 [2 < 2], so two trips of four run. *)
let reads_a_bound_flag () =
  let compiled, ys, init = trip_loop ~limit:2 "CPU" 4 (fun r -> r) in
  let f =
    List.find
      (fun u ->
        Ops.op u = Buffer && u != ys && u != init && Ops.dtype u = Dtype.Bool)
      (Ops.toposort ~calls:Enter compiled)
  in
  let int i = `Int (Bigint.of_int i) in
  let ys_buffer = Run.buffer host Int32 (Array.make 16 (int (-1))) in
  let flag = Run.buffer host Bool [| `Bool true |] in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (f, flag);
          (ys, ys_buffer);
          (init, Run.buffer host Bool [| `Bool true |]);
        ]
      compiled
  in
  Engine.run s [||];
  equal values
    (Array.init 16 (fun i ->
         if i = 0 then int 0 else if i = 4 then int 1 else int (-1)))
    (Run.values Int32 ys_buffer);
  equal values [| `Bool false |] (Run.values Bool flag)

(* Beam searches of loops

   A search times a kernel's candidates on values one of its calls passes. *)

(* A setting no compile reads, which shapes compilation: a process keeps the
   program of each key, so a kernel compiled again under one value takes the
   program it was given and searches nothing. *)
let apart = Setting.int ~reach:Output "TOLK_TEST_ENGINE_SEARCH" 0

(* [linear] compiled for the targets of [devices] with each kernel asking for a
   search of width 1, by [search], under the value [value] of [apart], by
   default one no other compile takes. *)
let compile_searched ?(devices = devices) ?(value = Ops.unique_num ()) ~search
    linear =
  Setting.context
    [
      B (Setting.beam, 1); B (Setting.ignore_beam_cache, true); B (apart, value);
    ]
    (fun () ->
      Compile.compile_linear ~search
        ~targets:(fun n -> Run.target (devices n))
        linear)

(* The target device and samples of each search a compile of [linear] makes, in
   order, each search keeping its kernel. *)
let searches ?devices ?value linear =
  let given = ref [] in
  let search ~(samples : Search.samples) _ k =
    let target = (Postrange.Scheduler.ren k).target.device in
    given := (target, samples.args, samples.vars) :: !given;
    k
  in
  ignore (compile_searched ?devices ?value ~search linear);
  List.rev !given

(* The target devices and samples of searches. *)
let given = list (triple string (list (pair int int)) (list (pair string int)))

let searched_trips =
  Gen.(
    with_pp
      (fun ppf (k, n, back_edge) ->
        Format.fprintf ppf "%s, %d trips, %s"
          (let name, _, _ = List.nth (trip_arguments n) k in
           name)
          n
          (if back_edge then "a back edge" else "an end"))
      (triple (int_range 0 2) (int_range 0 9) bool))

(* The kernel [name] that stores [x] into the one element of its storage. *)
let stores_kernel name x =
  let y = Shape.placeholder ~slot:0 [ 1 ] Int32 in
  Ops.sink ~kernel:(Ops.kernel_info ~name ())
    [ Ops.store (Ops.index y [ Ops.int 0 ]) x ]

(* The kernel that stores its scalar, an [Int32] bounded by its type alone, as a
   loop's trip is. *)
let stores_trip =
  stores_kernel "stores_trip" (Shape.param ~addrspace:Alu 1 Int32)

(* A call on [d] of [kernel], by default [stores_trip], passed [x] past its
   storage, the parameter of slot [y] (default [0]). *)
let stores ?(kernel = stores_trip) ?(y = 0) d x =
  let y = Shape.param ~shape:[ Ops.Int 1 ] ~device:d y Int32 in
  Ops.call kernel [ y; x ]

(* A loop of [n] trips on the host, an end or a back edge, around a call of its
   trip's argument: the search is given the argument at the middle trip of an
   end, [(n - 1) / 2], and at the first trip of a back edge, whose flag is
   tested before each trip, and no search runs where there is no trip. *)
let samples_a_trip (k, n, back_edge) =
  cover "no trip" (n = 0);
  cover "an even count" (n > 0 && n mod 2 = 0);
  cover "an odd count" (n mod 2 = 1);
  cover "a back edge" back_edge;
  let _, arg, at = List.nth (trip_arguments n) k in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ] in
  let call = stores "CPU" (arg r) in
  let loop =
    if not back_edge then Ops.end_ call [ r ]
    else
      let flag = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" 1 Bool in
      Ops.backedge call ~loop:r ~cond:flag
  in
  let linear = Ops.v Op.Linear ~src:[ loop ] in
  let trip = if back_edge then 0 else (n - 1) / 2 in
  let expected = if n = 0 then [] else [ ("CPU", [ (1, at trip) ], []) ] in
  equal given expected (searches linear)

let samples_trips =
  prop ~count:30
    ~examples:
      (List.concat_map
         (fun n -> [ (2, n, false); (2, n, true) ])
         [ 0; 1; 2; 9 ])
    "a search is given the value a loop's call passes at a trip that runs"
    searched_trips samples_a_trip

(* An end of [n] trips of the range of axis [axis] around [f] of the range. *)
let end_of n axis f =
  let r = Ops.range ~axis_type:Loop (Int n) [ axis ] in
  Ops.end_ (f r) [ r ]

(* The variable [k] of [\[0, 8\]], and the kernel that stores it. *)
let var_k =
  Ops.variable ~dtype:Int32 "k" (Dtype.Value.of_int 0) (Dtype.Value.of_int 8)

let stores_k = stores_kernel "stores_k" var_k
let k_bound v = Shape.bind var_k (`Int (Bigint.of_int v))

(* Calls on the host and the samples their searches are given, in order: a
   launch's member is given its own call's values, by its own slots; a variable
   a call binds is given at its value, and one no call binds at the middle of
   its bounds; a loop's count that reads an outer trip is taken at that trip;
   and a key is given the values of its first call that runs. *)
let call_samples =
  let y slot = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" slot Int32 in
  let odd = stores_kernel "stores_odd" (Shape.param ~addrspace:Alu 1 Int32) in
  [
    ( "a launch's members, each at its own call's slots",
      (fun () ->
        [
          end_of 5 100 (fun r ->
              Shape.launch
                [
                  stores "CPU" r;
                  stores ~kernel:odd ~y:1 "CPU" Ops.O.((r * int 2) + int 1);
                ]);
        ]),
      [ ("CPU", [ (1, 2) ], []); ("CPU", [ (1, 5) ], []) ] );
    ( "a bound variable passed in a nameless slot, at its value",
      (fun () -> [ stores "CPU" (k_bound 3) ]),
      [ ("CPU", [ (1, 3) ], []) ] );
    ( "a variable its call binds, at its value",
      (fun () -> [ Ops.call stores_k [ y 0; k_bound 3 ] ]),
      [ ("CPU", [], [ ("k", 3) ]) ] );
    ( "a variable no call binds, at the middle of its bounds",
      (fun () -> [ Ops.call stores_k [ y 0 ] ]),
      [ ("CPU", [], [ ("k", 4) ]) ] );
    ( "an inner loop of r + 1 trips in an outer loop of 5",
      (fun () ->
        [
          end_of 5 100 (fun r ->
              let s =
                Ops.range ~axis_type:Loop (Sym Ops.O.(r + int 1)) [ 101 ]
              in
              Ops.end_ (stores "CPU" Ops.O.((r * int 10) + s)) [ s ]);
        ]),
      [ ("CPU", [ (1, 21) ], []) ] );
    ( "a key whose first call runs no trip, at its second's",
      (fun () -> [ end_of 0 100 (stores "CPU"); end_of 5 101 (stores "CPU") ]),
      [ ("CPU", [ (1, 2) ], []) ] );
  ]

let samples_calls =
  cases "a search is given the values a call passes"
    ~id:(fun (n, _, _) -> n)
    call_samples
    (fun (_, calls, expected) ->
      equal given expected (searches (Ops.v Op.Linear ~src:(calls ()))))

(* A kernel compiled where its loop runs no trip is not searched, and compiled
   again, under the same settings, where its loop runs, is: the first compile
   keeps no program under the key the second searches for. *)
let searched_after_no_trip () =
  let value = Ops.unique_num () in
  let loop n = Ops.v Op.Linear ~src:[ end_of n 100 (stores "CPU") ] in
  equal given ~msg:"no trip" [] (searches ~value (loop 0));
  equal given ~msg:"five trips"
    [ ("CPU", [ (1, 2) ], []) ]
    (searches ~value (loop 5))

(* A loop on [d] around a call that copies row [r] of four floats from [xs], of
   [rows] rows, into [ys], and stores into the flag [f] whether [r + 1] is below
   [rows]: an end of [rows] trips, or a back edge of up to 2^20 trips, which its
   flag stops once every row is copied. Compiled with each kernel searched on
   [d], by a search that first checks it was given a row. *)
let copies_rows ?(devices = devices) loop d =
  let rows = 6 and width = 4 in
  let at slot n dt = Shape.param ~shape:[ Ops.Int n ] ~device:d slot dt in
  let index = Shape.param ~addrspace:Alu 2 Int32 in
  let i = Ops.range ~axis_type:Weak ~dtype:Int32 (Int width) [ 0 ] in
  let element = Ops.O.((index * int width) + i) in
  let ys = Shape.placeholder ~slot:0 [ rows * width ] Float32
  and xs = Shape.placeholder ~slot:1 [ rows * width ] Float32
  and f = Shape.placeholder ~slot:3 [ 1 ] Bool in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"copies_row" ())
      [
        Ops.end_
          (Ops.store (Ops.index ys [ element ]) (Ops.index xs [ element ]))
          [ i ];
        Ops.store (Ops.index f [ Ops.int 0 ]) Ops.O.(index + int 1 < int rows);
      ]
  in
  let trips = match loop with `End -> rows | `Backedge -> 1 lsl 20 in
  let r = Ops.range ~axis_type:Loop (Int trips) [ 100 ] in
  let flag = at 2 1 Bool in
  let call =
    Ops.call kernel
      [ at 0 (rows * width) Float32; at 1 (rows * width) Float32; r; flag ]
  in
  let e =
    match loop with
    | `End -> Ops.end_ call [ r ]
    | `Backedge -> Ops.backedge call ~loop:r ~cond:flag
  in
  let on = devices d in
  let slots = ref None and timed = ref 0 in
  let link call = Engine.link_call ~devices:(fun _ -> on) call in
  let time ~vars s =
    if Option.is_none !slots then slots := Some (Engine.slots s);
    incr timed;
    Engine.time ~vars s (Option.get !slots)
  in
  let search ~(samples : Search.samples) width k =
    List.iter
      (fun (_, row) ->
        at_least int ~msg:"the sampled row" ~than:0 row;
        less int ~msg:"the sampled row" ~than:rows row)
      samples.args;
    Search.beam_search ~part:(Engine.part on) ~link ~time ~samples width k
  in
  let compiled =
    compile_searched ~devices ~search (Ops.v Op.Linear ~src:[ e ])
  in
  let s = Engine.link ~devices compiled in
  let xs = floats (Array.init (rows * width) Float.of_int) in
  let ys_buffer =
    Run.buffer on Float32 (Array.make (rows * width) (`Float (-1.)))
  and xs_buffer = Run.buffer on Float32 xs
  and f_buffer = Run.buffer on Bool [| `Bool true |] in
  Engine.run s [| Some ys_buffer; Some xs_buffer; Some f_buffer |];
  greater int ~msg:"candidates timed" ~than:0 !timed;
  equal values xs (Run.values Float32 ys_buffer)

let searches_rows ?devices d =
  cases "a loop searched on a row copies its rows" ~id:fst
    [
      ("an end", `End);
      ("a back edge whose flag stops at the last row", `Backedge);
    ]
    (fun (_, loop) -> copies_rows ?devices loop d)

(* One kernel called in a loop of 5 trips on the host and of 9 on the GPU [gpu]
   is searched once for each target, on its own call's trip. *)
let searches_per_target ~devices gpu () =
  let loop d n axis =
    let r = Ops.range ~axis_type:Loop (Int n) [ axis ] in
    Ops.end_ (stores d r) [ r ]
  in
  let linear = Ops.v Op.Linear ~src:[ loop "CPU" 5 100; loop gpu 9 101 ] in
  let target d = (Run.target (devices d)).device in
  equal given
    [ (target "CPU", [ (1, 2) ], []); (target gpu, [ (1, 4) ], []) ]
    (searches ~devices linear)

let reads_trips_on ?devices d =
  cases "a loop's call reads its trip as a scalar argument on each trip"
    ~id:(fun (name, _, _) -> name)
    (trip_arguments 5)
    (reads_its_trip ?devices d 5)

let reads_trips_under_a_back_edge ?devices d =
  prop "a back edge's call reads its trip on each trip, at most its trips"
    Gen.(pair (int_range 0 2) (int_range 1 6))
    (fun (k, limit) ->
      reads_its_trip ?devices ~limit d 4 (List.nth (trip_arguments 4) k))

(* Scalar arguments of each width from one byte to eight, signed and unsigned:
   constants, and the variables [a] and [b] a run binds. A kernel that takes
   them all holds some past padding to their width. With the value each holds
   in a run. *)
let mixed_scalars =
  let int dt i = Ops.const ~dtype:dt (`Int (Bigint.of_int i)) in
  let var dt name hi =
    Ops.variable ~dtype:dt name (Dtype.Value.of_int 0) (Dtype.Value.of_int hi)
  in
  let a = 0x12345678 and b = 0x0123456789abcdef in
  ( [ ("a", a); ("b", b) ],
    [
      (Dtype.Int8, int Int8 (-7), -7);
      (Int16, int Int16 (-1234), -1234);
      (Int32, var Int32 "a" 0x7fffffff, a);
      (Uint8, int Uint8 200, 200);
      (Int64, var Int64 "b" max_int, b);
      (Bool, Ops.const ~dtype:Bool (`Bool true), 1);
      (Uint16, int Uint16 0xbeef, 0xbeef);
      (Int64, int Int64 (-0x0fedcba987654321), -0x0fedcba987654321);
      (Int8, int Int8 99, 99);
    ] )

(* A call on [d] of one kernel whose first parameter is [y], then each of
   [mixed_scalars], then [x]: it stores each scalar, widened to 64 bits, plus
   its element of [x] into its element of [y]. *)
let reads_mixed_scalars ?(devices = devices) d () =
  let vars, scalars = mixed_scalars in
  let n = List.length scalars in
  let param slot = Shape.param ~shape:[ Int n ] ~device:d slot Int64 in
  let widened i (dt, _, _) =
    Ops.cast (Shape.param ~addrspace:Alu (i + 1) dt) Int64
  in
  let added = param (n + 1) in
  let sum = Ops.O.(Shape.stack (List.mapi widened scalars) + added) in
  let body = Ops.sink [ Ops.store (param 0) sum ] in
  let y = Ops.new_buffer d n Int64 and x = Ops.new_buffer d n Int64 in
  let call =
    Ops.call ~precompile:true body
      ((y :: List.map (fun (_, v, _) -> v) scalars) @ [ x ])
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after y [ call ] ])
  in
  let compiled = compile ~devices linear in
  let on = devices d in
  let int i = `Int (Bigint.of_int i) in
  let ys = Run.buffer on Int64 (Array.make n (int 0))
  and xs = Run.buffer on Int64 (Array.init n (fun i -> int (1000 * i))) in
  let s = Engine.link ~devices ~bound:[ (y, ys); (x, xs) ] compiled in
  Engine.run ~vars s [||];
  let expected = List.mapi (fun i (_, _, v) -> int (v + (1000 * i))) scalars in
  equal values (Array.of_list expected) (Run.values Int64 ys)

(* Values of the 64-bit variable [v], each with what a cast of it to [Int32]
   holds: its low 32 bits in two's complement. *)
let narrowed_values =
  [
    (5, 5);
    (0x7fff_ffff, 0x7fff_ffff);
    (0x8000_0000, -0x8000_0000);
    (0x1_2345_6789, 0x2345_6789);
    (0x1_8000_0005, -0x7fff_fffb);
  ]

(* A kernel that stores its scalar of type [dt], slot 1, widened to 64 bits,
   into its one element of slot 0. *)
let widening_of dt =
  let y = Shape.placeholder ~slot:0 [ 1 ] Int64 in
  let s = Shape.param ~addrspace:Alu 1 dt in
  Codegen.to_program
    (Ops.sink
       ~kernel:(Ops.kernel_info ~name:"widening" ())
       [ Ops.store (Ops.index y [ Ops.int 0 ]) (Ops.cast s Int64) ])
    (Lazy.force renderer)

let widening = lazy (widening_of Int32)
let widening_u = lazy (widening_of Uint32)

(* The variable [narrowed] of [Int64], from [0] to [max_int]. *)
let narrowed_var =
  Ops.variable ~dtype:Int64 "narrowed" (Dtype.Value.of_int 0)
    (Dtype.Value.of_int max_int)

let int64 v = Ops.const ~dtype:Int64 (`Int (Bigint.of_int v))

(* The schedule of one call on the host of [prg], [widening] by default,
   whose scalar is [arg]. *)
let widened ?(prg = widening) arg =
  let y = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" 0 Int64 in
  Engine.link_call ~devices (Ops.call (Lazy.force prg) [ y; arg ])

(* What a run of [s], a schedule of [widened], stores, with the variable
   [name], [narrowed] by default, bound to [v]. *)
let stored ?(name = "narrowed") ?(v = 0) s =
  let ys = Run.buffer host Int64 [| `Int Bigint.zero |] in
  Engine.run ~vars:[ (name, v) ] s [| Some ys |];
  Run.values Int64 ys

let int_value i = [| `Int (Bigint.of_int i) |]

(* A call whose scalar is the cast of [v] to [Int32], which holds [v]'s low
   32 bits whatever [v] holds. *)
let reads_a_narrowed_scalar (v, low) =
  equal values (int_value low)
    (stored ~v (widened (Ops.cast narrowed_var Int32)))

(* Values of [narrowed], each with what a cast of it to [Uint32] holds: its
   low 32 bits. *)
let narrowed_unsigned =
  [
    (5, 5);
    (0xffff_ffff, 0xffff_ffff);
    (0x1_0000_0000, 0);
    (0x1_8000_0005, 0x8000_0005);
  ]

let reads_an_unsigned_narrowing (v, low) =
  equal values (int_value low)
    (stored ~v (widened ~prg:widening_u (Ops.cast narrowed_var Uint32)))

(* Values of [narrowed], each with the quotient by [2], rounded down, of what
   a cast of it to [Int32] holds: the cast truncates under the division. *)
let halved_values = [ (0x1_0000_0004, 2); (0x1_8000_0006, -0x3fff_fffd) ]

let reads_a_narrowing_under_a_quotient (v, half) =
  let arg = Ops.O.(Ops.cast narrowed_var Int32 // int 2) in
  equal values (int_value half) (stored ~v (widened arg))

(* A cast of a constant keeps its low bits, alone and under a quotient. *)
let reads_a_narrowed_constant () =
  equal values ~msg:"alone" (int_value 5)
    (stored (widened (Ops.cast (int64 0x1_0000_0005) Int32)));
  equal values ~msg:"under a quotient" (int_value 2)
    (stored (widened Ops.O.(Ops.cast (int64 0x1_0000_0004) Int32 // int 2)))

(* The variable [small] of [Int64], from [-10] to [10]. *)
let small_var =
  Ops.variable ~dtype:Int64 "small" (Dtype.Value.of_int (-10))
    (Dtype.Value.of_int 10)

let widening_u64 = lazy (widening_of Uint64)

(* A cast of [small] to [Uint64], which holds [2^64 - 2] of [-2]: alone, as a
   scalar of 8 bytes, it reaches the kernel as those bits, but under a
   quotient by [2^32] its value is past an [int], and the run refuses it. Of
   [6], the quotient is [0]. *)
let refuses_a_wide_unsigned () =
  let wide = Ops.cast small_var Uint64 and two_32 = 1 lsl 32 in
  let alone = widened ~prg:widening_u64 wide
  and divided = widened ~prg:widening_u64 Ops.O.(wide // int two_32) in
  equal values ~msg:"alone" (int_value (-2))
    (stored ~name:"small" ~v:(-2) alone);
  equal values ~msg:"6 divided" (int_value 0)
    (stored ~name:"small" ~v:6 divided);
  raises_match ~msg:"-2 divided"
    (Exn.invalid_arg ~sub:"past an int")
    (fun () -> stored ~name:"small" ~v:(-2) divided)

(* A scalar parameter of type [dt], slot 1, from [lo] to [hi]. *)
let held_param ?(dt = Dtype.Int32) lo hi =
  let vmin_vmax = (Dtype.Value.of_int lo, Dtype.Value.of_int hi) in
  Shape.param ~vmin_vmax ~addrspace:Alu 1 dt

(* A kernel of [on] (default the host), compiled with its loop whole, a [Weak]
   one by default, which a host may split: it stores [value], by default its
   scalar [n] of type [dt], from [least] (default [0]) to 4, slot 1, as an
   [Int32] into the first [n] of four 32-bit elements of slot 0. *)
let prefix_of ?(on = host) ?(least = 0) ?(axis_type = Ops.Axis_type.Weak) ?value
    dt =
  let y = Shape.placeholder ~slot:0 [ 4 ] Int32 in
  let n = held_param ~dt least 4 in
  let value = Option.value value ~default:n in
  let i = Ops.range ~axis_type (Sym n) [ 0 ] in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"prefix" ())
      [ Ops.end_ (Ops.store (Ops.index y [ i ]) (Ops.cast value Int32)) [ i ] ]
  in
  Setting.context
    [ B (Setting.noopt, true) ]
    (fun () -> Codegen.to_program kernel (Run.renderer on))

(* Its count is at least 1, or the host would run its loop whole. *)
let prefix_on_the_host = lazy (prefix_of ~least:1 Int32)
let prefix_u64 = lazy (prefix_of Uint64)

(* Four 32-bit elements of the host, each [-1]. *)
let unwritten () =
  Run.buffer host Int32 (Array.make 4 (`Int Bigint.minus_one))

(* A cast of [small] to [Uint64] read as a number, a loop's trips and a split
   loop's count: of [3] it is [3], and of [-2] it holds [2^64 - 2], past an
   [int], which a run refuses where trips of [-2] would run none. The loop
   stores [r + 1] into row [r] of four for each trip [r] of the call of
   [widening]; the split loop is [prefix_u64]'s. *)
let refuses_a_wide_unsigned_count () =
  let wide = Ops.cast small_var Uint64 in
  let int i = `Int (Bigint.of_int i) in
  let looped =
    let r = Ops.range ~axis_type:Loop (Sym wide) [ 100 ] in
    let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int64 in
    let row = Shape.shrink ys [ Some (Sym r, Sym Ops.O.(r + int 1)) ] in
    let call = Ops.call (Lazy.force widening) [ row; Ops.O.(r + int 1) ] in
    Engine.link ~devices
      (compile (Ops.v Op.Linear ~src:[ Ops.end_ call [ r ] ]))
  in
  let trips v () =
    let buffer = Run.buffer host Int64 (Array.make 4 (int (-1))) in
    Engine.run ~vars:[ ("small", v) ] looped [| Some buffer |];
    Run.values Int64 buffer
  in
  equal values ~msg:"trips of 3" [| int 1; int 2; int 3; int (-1) |] (trips 3 ());
  raises_match ~msg:"trips of -2"
    (Exn.invalid_arg ~sub:"past an int")
    (trips (-2));
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  let split =
    Engine.link_call ~devices (Ops.call (Lazy.force prefix_u64) [ ys; wide ])
  in
  let count v () =
    let buffer = unwritten () in
    Engine.run ~vars:[ ("small", v) ] split [| Some buffer |];
    Run.values Int32 buffer
  in
  equal values ~msg:"a count of 3" [| int 3; int 3; int 3; int (-1) |]
    (count 3 ());
  raises_match ~msg:"a count of -2"
    (Exn.invalid_arg ~sub:"past an int")
    (count (-2))

(* A cast of [small] to [Uint64] as offsets, numbers of bytes into a buffer,
   which a run refuses past an [int]. A call of [widening] that stores [7]
   into element [wide] of four 64-bit elements [ys], given as a view 32 bytes
   into eight: of [3] it stores into element [4 + 3] of the eight, and of
   [-2], refused, it stores nowhere, where the bits of [-2] would store 16
   bytes before [ys]. A copy of four bytes from byte [wide] of sixteen of the
   host into CPU:1: of [3] it copies bytes 3 to 6, and of [-2] it is
   refused. *)
let refuses_a_wide_unsigned_offset () =
  let wide = Ops.cast small_var Uint64 in
  let int i = `Int (Bigint.of_int i) in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int64 in
  let row = Shape.shrink ys [ Some (Sym wide, Sym Ops.O.(wide + int 1)) ] in
  let seven = Ops.const ~dtype:Int32 (int 7) in
  let stores =
    Engine.link_call ~devices (Ops.call (Lazy.force widening) [ row; seven ])
  in
  let store v ys () = Engine.run ~vars:[ ("small", v) ] stores [| Some ys |] in
  let around v =
    let parent = Run.buffer host Int64 (Array.make 8 (int (-1))) in
    let ys = Rig.Buffer.view parent ~first:32 ~length:32 in
    (try store v ys () with Invalid_argument _ -> ());
    Run.values Int64 parent
  in
  equal values ~msg:"a store of 3"
    (Array.init 8 (fun i -> int (if i = 7 then 7 else -1)))
    (around 3);
  equal values ~msg:"the eight elements around a store of -2"
    (Array.make 8 (int (-1)))
    (around (-2));
  raises_match ~msg:"a store of -2"
    (Exn.invalid_arg ~sub:"read as a number")
    (store (-2) (Run.buffer host Int64 (Array.make 4 (int (-1)))));
  let src = Ops.new_buffer "CPU" 16 Uint8
  and dst = Ops.new_buffer "CPU:1" 4 Uint8 in
  let window = Shape.shrink src [ Some (Sym wide, Sym Ops.O.(wide + int 4)) ] in
  let bytes = Array.init 16 int in
  let copied = Run.buffer (device "CPU:1") Uint8 (Array.make 4 (int 0)) in
  let copies =
    Engine.link ~devices
      ~bound:[ (src, Run.buffer host Uint8 bytes); (dst, copied) ]
      (compile (Ops.v Op.Linear ~src:[ Kernel_calls.copy_call dst window ]))
  in
  let copy v () = Engine.run ~vars:[ ("small", v) ] copies [||] in
  copy 3 ();
  equal values ~msg:"a copy of 3" (Array.sub bytes 3 4)
    (Run.values Uint8 copied);
  raises_match ~msg:"a copy of -2"
    (Exn.invalid_arg ~sub:"read as a number")
    (copy (-2))

(* A cast to [Uint64] of the constant [-2], whose number is read past an
   [int], which the link refuses: divided by [2^32], and as the count of
   [prefix_u64]'s split loop. *)
let refuses_a_wide_unsigned_constant () =
  let two_32 = 1 lsl 32 in
  let wide = Ops.cast (int64 (-2)) Uint64 in
  raises_match ~msg:"a quotient by 2^32"
    (Exn.invalid_arg ~sub:"Tolk_engine.link: a cast to u64 of -2")
    (fun () -> widened ~prg:widening_u64 Ops.O.(wide // int two_32));
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  raises_match ~msg:"a split loop's count"
    (Exn.invalid_arg ~sub:"Tolk_engine.link: a cast to u64 of -2")
    (fun () ->
      Engine.link_call ~devices (Ops.call (Lazy.force prefix_u64) [ ys; wide ]))

(* A cast to [Uint64] as a scalar of 4 bytes, [widening]'s [Int32], whose
   number is read. Of [small]: of [3] it reaches the kernel as [3], and of
   [-2] it holds [2^64 - 2], past an [int], which the run refuses. Of the
   constant [-2], the link refuses it. *)
let refuses_a_wide_unsigned_4_byte_scalar () =
  let wide = widened (Ops.cast small_var Uint64) in
  equal values ~msg:"of 3" (int_value 3) (stored ~name:"small" ~v:3 wide);
  raises_match ~msg:"of -2"
    (Exn.invalid_arg ~sub:"Tolk_engine.run: a cast to u64 of -2")
    (fun () -> stored ~name:"small" ~v:(-2) wide);
  raises_match ~msg:"of the constant -2"
    (Exn.invalid_arg ~sub:"Tolk_engine.link: a cast to u64 of -2")
    (fun () -> widened (Ops.cast (int64 (-2)) Uint64))

(* A split loop of [n] iterations, [n] the cast to [Int32] of [x] of
   [Int64], from [-2^40] to [2^40], bound to [-2^32 + 3]: the cast holds [3],
   so the blocks run 3 iterations. Without its truncation the loop would
   count [-2^32 + 3] iterations, a block of one. *)
let splits_a_narrowed_count () =
  let prg = Lazy.force prefix_on_the_host in
  (match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel { split = Some _; _ } -> ()
  | _ -> failf "the kernel does not split");
  let x =
    Ops.variable ~dtype:Int64 "x"
      (Dtype.Value.of_int (-(1 lsl 40)))
      (Dtype.Value.of_int (1 lsl 40))
  in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  let s = Engine.link_call ~devices (Ops.call prg [ ys; Ops.cast x Int32 ]) in
  let int i = `Int (Bigint.of_int i) in
  let buffer = unwritten () in
  Engine.run ~vars:[ ("x", -(1 lsl 32) + 3) ] s [| Some buffer |];
  equal values [| int 3; int 3; int 3; int (-1) |] (Run.values Int32 buffer)

(* The variable [count] of [Int32], from [lo] to [hi]. *)
let count_var lo hi =
  Ops.variable ~dtype:Int32 "count" (Dtype.Value.of_int lo)
    (Dtype.Value.of_int hi)

(* What a run of [s] with [count] bound to [v] stores into sixteen 32-bit
   elements of [on] (default the host), each [-1] before, of its parameter 0,
   which is of at most four: a launch past the parameter's end writes within
   them. *)
let counted_run ?(on = host) s v =
  let buffer = Run.buffer on Int32 (Array.make 16 (`Int Bigint.minus_one)) in
  Engine.run ~vars:[ ("count", v) ] s [| Some buffer |];
  Run.values Int32 buffer

let outside_bounds = Exn.invalid_arg ~sub:"outside its bounds"

(* A kernel compiled for a count from [least] to 4 is launched with no other, a
   constant or a variable of the run, in blocks or whole. *)
let holds_a_count (least, axis_type) =
  let prg = prefix_of ~least ~axis_type Int32 in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  let link n = Engine.link_call ~devices (Ops.call prg [ ys; n ]) in
  let run = counted_run (link (count_var (-10) 10)) in
  for v = least to 4 do
    equal values
      ~msg:(Printf.sprintf "a count of %d" v)
      (Array.init 16 (fun i -> `Int (Bigint.of_int (if i < v then v else -1))))
      (run v)
  done;
  List.iter
    (fun v ->
      raises_match ~msg:(Printf.sprintf "a variable of %d" v) outside_bounds
        (fun () -> run v);
      raises_match ~msg:(Printf.sprintf "a constant of %d" v) outside_bounds
        (fun () -> link (Ops.int ~dtype:Int32 v)))
    [ -2; least - 1; 5; 9 ]

(* A kernel on [d] that stores [7] into the first [n] of its elements, for [n]
   from 2 to 4, reads [n] only as its loop's count, which a host's split takes
   out of its code. It is launched with no other [n], and the refusal names
   [n]. *)
let holds_an_unread_count ?(devices = devices) d () =
  let on = devices d in
  let prg = prefix_of ~on ~least:2 ~value:(Ops.int ~dtype:Int32 7) Int32 in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:d 0 Int32 in
  let link n = Engine.link_call ~devices (Ops.call prg [ ys; n ]) in
  let run = counted_run ~on (link (count_var (-10) 10)) in
  let named =
    let count = Ops.expr (held_param 2 4) in
    Exn.invalid_arg ~sub:(Printf.sprintf "parameter %s is passed" count)
  in
  equal values ~msg:"a count of 3"
    (Array.init 16 (fun i -> `Int (Bigint.of_int (if i < 3 then 7 else -1))))
    (run 3);
  List.iter
    (fun v ->
      raises_match ~msg:(Printf.sprintf "a variable of %d" v) named (fun () ->
          run v);
      raises_match ~msg:(Printf.sprintf "a constant of %d" v) named (fun () ->
          link (Ops.int ~dtype:Int32 v)))
    [ 1; 5; 9; -2 ]

(* Counts [x + y] that wrap at their type, for [x] and [y] from [lo] to [hi],
   whether their loop splits whatever they hold, and runs of [x] and [y] with
   the iterations of each. A sum in uint32 that always passes 2^32 counts from 2
   to 4. One in int32 that reaches 2^31 is negative there, and its loop runs no
   trip. *)
let wrapping_counts =
  let two_30 = 1 lsl 30 and lo = (1 lsl 31) + 1 and hi = (1 lsl 31) + 2 in
  [
    (Dtype.Uint32, lo, hi, true, [ (lo, lo, 2); (lo, hi, 3); (hi, hi, 4) ]);
    (Int32, 1, two_30, false, [ (1, 2, 3); (two_30, two_30, 0) ]);
  ]

let wraps_a_count (dt, lo, hi, splits, runs) =
  let lo = Dtype.Value.of_int lo and hi = Dtype.Value.of_int hi in
  let scalar slot = Shape.param ~vmin_vmax:(lo, hi) ~addrspace:Alu slot dt in
  let y = Shape.placeholder ~slot:0 [ 4 ] Int32 in
  let i = Ops.range ~axis_type:Weak (Sym Ops.O.(scalar 1 + scalar 2)) [ 0 ] in
  let store = Ops.store (Ops.index y [ i ]) (Ops.int ~dtype:Int32 7) in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"wrapped_count" ())
      [ Ops.end_ store [ i ] ]
  in
  let prg =
    Setting.context
      [ B (Setting.noopt, true) ]
      (fun () -> Codegen.to_program kernel (Lazy.force renderer))
  in
  (match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel { split = None; _ } when splits ->
      failf "the kernel does not split"
  | _ -> ());
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  let var name = Ops.variable ~dtype:dt name lo hi in
  let s = Engine.link_call ~devices (Ops.call prg [ ys; var "a"; var "b" ]) in
  List.iter
    (fun (a, b, n) ->
      let buffer = unwritten () in
      Engine.run ~vars:[ ("a", a); ("b", b) ] s [| Some buffer |];
      equal values
        ~msg:(Printf.sprintf "%d + %d" a b)
        (Array.init 4 (fun i -> `Int (Bigint.of_int (if i < n then 7 else -1))))
        (Run.values Int32 buffer))
    runs

(* The kernel's count is [r + 1] of a loop's trip [r], which the loop's own
   trips bound: of four trips it lies in the kernel's bounds, and of nine it
   does not, which no run could tell before its fifth. The kernel's loop runs in
   order: the blocks of a split one are fixed for the run. *)
let holds_a_moving_count () =
  let prg = prefix_of ~least:1 ~axis_type:Loop Int32 in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:"CPU" 0 Int32 in
  let link trips =
    let r = Ops.range ~axis_type:Loop (Int trips) [ 100 ] in
    let call = Ops.call prg [ ys; Ops.O.(r + int 1) ] in
    Engine.link ~devices
      (compile (Ops.v Op.Linear ~src:[ Ops.end_ call [ r ] ]))
  in
  let buffer = unwritten () in
  Engine.run (link 4) [| Some buffer |];
  equal values ~msg:"four trips"
    (Array.make 4 (`Int (Bigint.of_int 4)))
    (Run.values Int32 buffer);
  raises_match ~msg:"nine trips"
    (Exn.invalid_arg ~sub:"from 1 to 9, outside its bounds 1 to 4") (fun () ->
      link 9)

(* A launch of two members that take one argument, of bounds [0, 4] and [2, 6],
   takes what both do. Members of bounds [0, 1] and [2, 6] take no one value. *)
let a_launch_holds_its_members () =
  let member slot lo hi =
    stores
      ~kernel:(stores_kernel (Printf.sprintf "held_%d" slot) (held_param lo hi))
      ~y:slot "CPU" (count_var (-10) 10)
  in
  let launch = Shape.launch [ member 0 0 4; member 1 2 6 ] in
  let s = Engine.link ~devices (compile (Ops.v Op.Linear ~src:[ launch ])) in
  let run v =
    let ys = Array.init 2 (fun _ -> unwritten ()) in
    Engine.run ~vars:[ ("count", v) ] s (Array.map Option.some ys);
    Array.map (fun y -> (Run.values Int32 y).(0)) ys
  in
  List.iter
    (fun v -> equal values (Array.make 2 (`Int (Bigint.of_int v))) (run v))
    [ 2; 3; 4 ];
  List.iter
    (fun v ->
      raises_match ~msg:(string_of_int v) outside_bounds (fun () -> run v))
    [ 1; 5; 9; -2 ];
  raises_match ~msg:"members of no common value"
    (Exn.invalid_arg ~sub:"no value") (fun () ->
      Shape.launch [ member 0 0 1; member 1 2 6 ])

(* Variables of one name, of bounds [0, 8] and [0, 4] in either order, are one
   value, which lies in the bounds of each: read by one kernel, or each by a
   kernel of its own. *)
let one_name_holds_each_bounds (his, apart) =
  let vars = List.map (count_var 0) his in
  let calls =
    if apart then
      let kernel = stores_kernel "held" (held_param 0 8) in
      List.mapi (fun y x -> stores ~kernel ~y "CPU" x) vars
    else
      let x = List.fold_left Ops.O.( + ) (Ops.int ~dtype:Int32 0) vars in
      let y = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" 0 Int32 in
      [ Ops.call (stores_kernel "held_sum" x) [ y ] ]
  in
  let s = Engine.link ~devices (compile (Ops.v Op.Linear ~src:calls)) in
  let run v =
    let ys = Array.init (List.length calls) (fun _ -> unwritten ()) in
    Engine.run ~vars:[ ("count", v) ] s (Array.map Option.some ys);
    Array.map (fun y -> (Run.values Int32 y).(0)) ys
  in
  let stored = if apart then [| 3; 3 |] else [| 6 |] in
  equal values (Array.map (fun i -> `Int (Bigint.of_int i)) stored) (run 3);
  raises_match outside_bounds (fun () -> run 6)

(* The variable [whole] of [Int64], over every [int]. *)
let whole_var =
  Ops.variable ~dtype:Int64 "whole" (Dtype.Value.of_int min_int)
    (Dtype.Value.of_int max_int)

(* Constants and values of [whole] as a 4-byte scalar, uncast: those 32 bits
   hold, signed or unsigned, reach the kernel as their low 32 bits. *)
let held_by_32_bits = [ (-0x8000_0000, -0x8000_0000); (0xffff_ffff, -1) ]
let past_32_bits = [ -0x8000_0001; 0x1_0000_0000 ]

let reads_a_wide_scalar (v, low) =
  equal values ~msg:"a constant" (int_value low) (stored (widened (int64 v)));
  equal values ~msg:"a variable" (int_value low)
    (stored ~name:"whole" ~v (widened whole_var))

(* A link refuses a constant 32 bits do not hold, and a run a value of
   [whole]. *)
let refuses_a_wide_scalar v =
  raises_match ~msg:"a constant" (Exn.invalid_arg ~sub:"4 bytes") (fun () ->
      widened (int64 v));
  let s = widened whole_var in
  raises_match ~msg:"a variable"
    (Exn.invalid_arg ~sub:"which 32 bits hold neither")
    (fun () -> stored ~name:"whole" ~v s)

(* The variable [bounded] of [Int64], from [0] to [2^31 - 1], which a cast to
   [Int32] holds. *)
let bounded_var =
  Ops.variable ~dtype:Int64 "bounded" (Dtype.Value.of_int 0)
    (Dtype.Value.of_int 0x7fff_ffff)

(* Whether a cast narrows is decided by its operand's bounds, so a run
   refuses a binding outside them: [bounded]'s cast to [Int32], halved, is a
   quotient of [bounded] within them, and of [2^32 + 4] the kernel would
   read [2] where the link computes [0x8000_0002]. *)
let refuses_an_unbounded_binding () =
  let s = widened Ops.O.(Ops.cast bounded_var Int32 // int 2) in
  let run v () = stored ~name:"bounded" ~v s in
  equal values ~msg:"within" (int_value 0x3fff_ffff) (run 0x7fff_ffff ());
  raises_match ~msg:"above"
    (Exn.invalid_arg ~sub:"outside its bounds")
    (run ((1 lsl 32) + 4));
  raises_match ~msg:"below" (Exn.invalid_arg ~sub:"outside its bounds") (run (-1))

(* Sums and products of the variable [x] of a type narrower than 64 bits, from
   [0] to [hi], each with [x]'s value and the value a kernel computes, which
   wraps at the type. *)
let wrapped =
  let constant dt i = Ops.const ~dtype:dt (`Int (Bigint.of_int i)) in
  let two_30 = 1 lsl 30 in
  let twice x = Ops.O.(x + x)
  and thrice x = Ops.O.(x + x + x)
  and plus_100 x = Ops.O.(x + constant (Ops.dtype x) 100)
  and by_4 x = Ops.O.(x * constant (Ops.dtype x) 4) in
  [
    ("a sum in int32", Dtype.Int32, two_30, twice, two_30, -(1 lsl 31));
    ("a sum that may wrap and does not", Int32, two_30, twice, 5, 10);
    ("a sum of a wrapped sum", Int32, two_30, thrice, two_30, -two_30);
    ("a product in int32", Int32, two_30, by_4, two_30, 0);
    ("a sum in int8", Int8, 100, plus_100, 100, -56);
    ("a sum in uint8", Uint8, 200, plus_100, 200, 44);
  ]

let widening_64 = lazy (widening_of Int64)

(* Cast to [Int64], a value keeps what its own type holds of it. *)
let reads_a_wrapped_scalar (_, dt, hi, f, v, expected) =
  let x =
    Ops.variable ~dtype:dt "x" (Dtype.Value.of_int 0) (Dtype.Value.of_int hi)
  in
  let s = widened ~prg:widening_64 (Ops.cast (f x) Int64) in
  equal values (int_value expected) (stored ~name:"x" ~v s)

(* The product by [4] of [x] of [Uint64], and a constant, as a scalar of 8
   bytes: one no less than [2^64 - 2^62] reaches the kernel as its bits, those
   of an [int], and one from [2^62] below that, whose bits no [int] holds, is
   refused, as is a constant past 64 bits. *)
let reads_a_wide_product () =
  let x =
    Ops.variable ~dtype:Uint64 "x" (Dtype.Value.of_int 0)
      (Dtype.Value.of_int max_int)
  in
  let four = Ops.const ~dtype:Uint64 (`Int (Bigint.of_int 4)) in
  let s = widened ~prg:widening_u64 Ops.O.(x * four) in
  let read v () = stored ~name:"x" ~v s in
  equal values ~msg:"20" (int_value 20) (read 5 ());
  equal values ~msg:"2^64 - 4" (int_value (-4)) (read max_int ());
  raises_match ~msg:"2^62"
    (Exn.invalid_arg ~sub:"does not fit an int")
    (read (1 lsl 60));
  let constant z =
    widened ~prg:widening_u64 (Ops.const ~dtype:Uint64 (`Int z))
  in
  let two n = Bigint.shift_left Bigint.one n in
  equal values ~msg:"a constant 2^64 - 4" (int_value (-4))
    (stored (constant (Bigint.sub (two 64) (Bigint.of_int 4))));
  raises_match ~msg:"a constant 2^62"
    (Exn.invalid_arg ~sub:"does not fit an int") (fun () -> constant (two 62));
  raises_match ~msg:"a weak constant 2^64 + 5"
    (Exn.invalid_arg ~sub:"does not fit an int") (fun () ->
      widened ~prg:widening_u64
        (Ops.const (`Int (Bigint.add (two 64) (Bigint.of_int 5)))))

(* A loop of [n] trips [r] around a call whose scalar is [r + (2^31 - 2)], in
   [Int32]: of two trips the type holds it, and of three it does not. *)
let refuses_a_moving_wrap () =
  let link n =
    let r = Ops.range ~dtype:Int32 ~axis_type:Loop (Int n) [ 100 ] in
    let y = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" 0 Int64 in
    let last = Ops.const ~dtype:Int32 (`Int (Bigint.of_int 0x7fff_fffe)) in
    let sum = Ops.cast Ops.O.(r + last) Int64 in
    let call = Ops.call (Lazy.force widening_64) [ y; sum ] in
    Engine.link ~devices
      (compile (Ops.v Op.Linear ~src:[ Ops.end_ call [ r ] ]))
  in
  let buffer = Run.buffer host Int64 [| `Int Bigint.zero |] in
  Engine.run (link 2) [| Some buffer |];
  equal values ~msg:"two trips" (int_value 0x7fff_ffff)
    (Run.values Int64 buffer);
  raises_match ~msg:"three trips"
    (Exn.invalid_arg ~sub:"moves with its loop's trips") (fun () -> link 3)

(* A loop of two trips [r] around a call of [widening] whose scalar is the
   cast to [Int32] of [r * 2^32]: a narrowing of a value that moves with the
   trips, which link refuses. *)
let refuses_a_moving_narrowing () =
  let r = Ops.range ~axis_type:Loop (Int 2) [ 100 ] in
  let y = Shape.param ~shape:[ Ops.Int 1 ] ~device:"CPU" 0 Int64 in
  let two_32 = int64 (1 lsl 32) in
  let wide = Ops.O.(Ops.cast r Int64 * two_32) in
  let call = Ops.call (Lazy.force widening) [ y; Ops.cast wide Int32 ] in
  let linear = compile (Ops.v Op.Linear ~src:[ Ops.end_ call [ r ] ]) in
  raises_match
    (Exn.invalid_arg ~sub:"narrows a value that moves")
    (fun () -> Engine.link ~devices linear)

(* Loops of three trips [o] around [o + 1] trips [i], around a call of
   [widening] on the host that stores [4 o + i] into row [4 o + i] of twelve:
   the inner loop's trips move with the outer trip. *)
let moves_inner_trips () =
  let o = Ops.range ~axis_type:Loop (Int 3) [ 100 ] in
  let i = Ops.range ~axis_type:Loop (Sym Ops.O.(o + int 1)) [ 101 ] in
  let at = Ops.O.((o * int 4) + i) in
  let ys = Shape.param ~shape:[ Ops.Int 12 ] ~device:"CPU" 0 Int64 in
  let row = Shape.shrink ys [ Some (Sym at, Sym Ops.O.(at + int 1)) ] in
  let call = Ops.call (Lazy.force widening) [ row; at ] in
  let loops = Ops.end_ (Ops.end_ call [ i ]) [ o ] in
  let s = Engine.link ~devices (compile (Ops.v Op.Linear ~src:[ loops ])) in
  let buffer = Run.buffer host Int64 (Array.make 12 (`Int Bigint.minus_one)) in
  Engine.run s [| Some buffer |];
  let written k = k mod 4 <= k / 4 in
  equal values
    (Array.init 12 (fun k ->
         `Int (Bigint.of_int (if written k then k else -1))))
    (Run.values Int64 buffer)

(* A loop of three trips [r] on the GPU [d] around a call of a kernel that
   stores its scalar [n] into the first [n] of four 32-bit elements, a grid
   [n] wide, for [n = r + 1]: the grid moves with the trips. *)
let moves_a_grid ?(devices = devices) d () =
  let on = devices d in
  let y = Shape.placeholder ~slot:0 [ 4 ] Int32 in
  let n =
    Shape.param
      ~vmin_vmax:(Dtype.Value.of_int 1, Dtype.Value.of_int 4)
      ~addrspace:Alu 1 Int32
  in
  let i = Ops.range ~axis_type:Weak (Sym n) [ 0 ] in
  let prefix =
    Codegen.to_program
      (Ops.sink
         ~kernel:(Ops.kernel_info ~name:"prefix" ())
         [ Ops.end_ (Ops.store (Ops.index y [ i ]) n) [ i ] ])
      (Run.renderer on)
  in
  let r = Ops.range ~axis_type:Loop (Int 3) [ 100 ] in
  let ys = Shape.param ~shape:[ Ops.Int 4 ] ~device:d 0 Int32 in
  let call = Ops.call prefix [ ys; Ops.O.(r + int 1) ] in
  let linear = Ops.v Op.Linear ~src:[ Ops.end_ call [ r ] ] in
  let s = Engine.link ~devices (compile ~devices linear) in
  let int i = `Int (Bigint.of_int i) in
  let buffer = Run.buffer on Int32 (Array.make 4 (int (-1))) in
  Engine.run s [| Some buffer |];
  equal values [| int 3; int 3; int 3; int (-1) |] (Run.values Int32 buffer)

(* A call on [d] of one kernel of [y] and 520 buffers of one element, whose
   addresses take 4,168 bytes of arguments, more than a Metal launch copies
   inline: it stores into [y] the sum of each buffer's element times its
   rank, which a buffer read in another's place changes. *)
let reads_many_buffers ?(devices = devices) d () =
  let n = 520 in
  let int i = `Int (Bigint.of_int i) in
  let param slot = Shape.param ~shape:[ Int 1 ] ~device:d slot Int64 in
  let term i =
    let x = param (i + 1)
    and rank = Shape.stack [ Ops.const ~dtype:Int64 (int (i + 1)) ] in
    Ops.O.(x * rank)
  in
  let sum =
    List.fold_left
      (fun acc i -> Ops.O.(acc + term i))
      (term 0)
      (List.init (n - 1) succ)
  in
  let body = Ops.sink [ Ops.store (param 0) sum ] in
  let y = Ops.new_buffer d 1 Int64 in
  let xs = List.init n (fun _ -> Ops.new_buffer d 1 Int64) in
  let call = Ops.call ~precompile:true body (y :: xs) in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink [ Ops.after y [ call ] ])
  in
  let compiled = compile ~devices linear in
  let on = devices d in
  let element i = (i * i) + 1 in
  let ys = Run.buffer on Int64 [| int 0 |] in
  let bound =
    List.mapi (fun i x -> (x, Run.buffer on Int64 [| int (element i) |])) xs
  in
  let s = Engine.link ~devices ~bound:((y, ys) :: bound) compiled in
  Engine.run s [||];
  let expected = List.init n (fun i -> (i + 1) * element i) in
  equal values
    [| int (List.fold_left ( + ) 0 expected) |]
    (Run.values Int64 ys)

(* A scan of three trips, linked once and run on rows of [xs] and [ys], which
   each run binds to its parameters, and of [zs], linked with the carry [c].
   Each trip stores [c * 2] into its row of [ys] and adds its row of [xs] to
   [c]; a second range then stores each row of [ys] plus one into its row of
   [zs]. Each run starts from the carry the previous one left. *)
let replays_a_scan =
  let k = 4 and n = 3 in
  let cpu = "CPU" in
  let p slot = Shape.param ~shape:[ Int k ] ~device:cpu slot Float32 in
  let step =
    Ops.sink
      [
        Ops.store (p 0) Ops.O.(p 0 + p 1);
        Ops.store (p 2) Ops.O.(p 0 * float 2.);
      ]
  and plus_one = Ops.sink [ Ops.store (p 0) Ops.O.(p 1 + float 1.) ] in
  let c = Ops.new_buffer cpu k Float32
  and xs = Ops.new_buffer cpu (n * k) Float32
  and ys = Ops.new_buffer cpu (n * k) Float32
  and zs = Ops.new_buffer cpu (n * k) Float32 in
  let row r b =
    Shape.shrink b
      [ Some (Sym Ops.O.(r * int k), Sym Ops.O.((r * int k) + int k)) ]
  in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ]
  and r' = Ops.range ~axis_type:Loop (Int n) [ 101 ] in
  let scan =
    Ops.end_ (Ops.call ~precompile:true step [ c; row r xs; row r ys ]) [ r ]
  in
  let rows =
    Ops.end_
      (Ops.call ~precompile:true plus_one
         [ row r' zs; row r' (Ops.after ys [ scan ]) ])
      [ r' ]
  in
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host
      (Ops.sink
         [ Ops.after c [ scan ]; Ops.after ys [ scan ]; Ops.after zs [ rows ] ])
  in
  let slot u =
    match Ops.arg u with Ops.Param p -> p.slot | _ -> assert false
  in
  let parameters =
    [ (xs, Ops.replace ~op:Param xs); (ys, Ops.replace ~op:Param ys) ]
  in
  let compiled =
    lazy
      (compile ~devices
         (Ops.substitute ~calls:Skip ~pass:Fixed_point linear parameters))
  in
  let runs =
    Gen.list ~size:(Gen.int_range 1 4)
      (Gen.array
         ~size:(Gen.constant (n * k))
         (Gen.map Float.of_int (Gen.int_range (-8) 8)))
  in
  prop "a linked scan carries its storage across runs on each run's parameters"
    runs (fun runs ->
      let c0 = [| 1.; 2.; 3.; 4. |] and zeros = Array.make (n * k) 0. in
      let c_buffer = Run.buffer host Float32 (floats c0)
      and zs_buffer = Run.buffer host Float32 (floats zeros) in
      let s =
        Engine.link ~devices
          ~bound:[ (c, c_buffer); (zs, zs_buffer) ]
          (Lazy.force compiled)
      in
      let carry = Array.copy c0 in
      List.iteri
        (fun i x ->
          let ys_buffer = Run.buffer host Float32 (floats zeros) in
          let slots = Array.make (1 + max (slot xs) (slot ys)) None in
          slots.(slot xs) <- Some (Run.buffer host Float32 (floats x));
          slots.(slot ys) <- Some ys_buffer;
          Engine.run s slots;
          let y = Array.make (n * k) 0. in
          for t = 0 to n - 1 do
            for j = 0 to k - 1 do
              y.((t * k) + j) <- carry.(j) *. 2.;
              carry.(j) <- carry.(j) +. x.((t * k) + j)
            done
          done;
          let msg what = Printf.sprintf "run %d: %s" i what in
          equal values ~msg:(msg "the rows of ys") (floats y)
            (Run.values Float32 ys_buffer);
          equal values ~msg:(msg "the rows of zs")
            (floats (Array.map (fun y -> y +. 1.) y))
            (Run.values Float32 zs_buffer);
          equal values ~msg:(msg "the carry") (floats carry)
            (Run.values Float32 c_buffer))
        runs)

(* A memory-planned schedule: z = a + 1; in a range, y = b + 1, into [y] or into
   a view of its first half; then z + 1 and y + 1 into outputs, each kernel on
   the first four elements of its buffers. The range writes y before the call
   that reads it, so the plan does not place y over z, which the range leaves
   for the call after it. The range is an end, or a back edge whose flag holds
   on every trip. *)
let plans_the_buffers_of_a_range ~through_a_view ~loop () =
  let buf n = Ops.new_buffer "CPU" n Float32 in
  let alloc n = Shape.alloc ~device:"CPU" [ Int n ] Float32 in
  let a = buf 4 and b = buf 4 and z = alloc 8 and y = alloc 8 in
  let out_z = buf 4 and out_y = buf 4 in
  let flag = Shape.alloc ~device:"CPU" [ Int 1 ] Bool in
  let r = Ops.range ~axis_type:Loop (Int 2) [ 7 ] in
  let around c =
    match loop with
    | `End -> Ops.end_ c [ r ]
    | `Backedge -> Ops.backedge c ~loop:r ~cond:flag
  in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Ops.call add_one [ z; a ];
          around
            (Ops.call add_one
               [
                 (if through_a_view then Shape.shrink y [ Some (Int 0, Int 4) ]
                  else y);
                 b;
               ]);
          Ops.call add_one [ out_z; z ];
          Ops.call add_one [ out_y; y ];
        ]
  in
  let init, linear = flag_from "CPU" flag linear in
  let compiled = compile ~devices (Memory.memory_plan_rewrite linear) in
  let zeros () = Run.buffer host Float32 (floats [| 0.; 0.; 0.; 0. |]) in
  let result_z = zeros () and result_y = zeros () in
  let bound =
    [
      (a, Run.buffer host Float32 (floats [| 1.; 2.; 3.; 4. |]));
      (b, Run.buffer host Float32 (floats [| 10.; 20.; 30.; 40. |]));
      (out_z, result_z);
      (out_y, result_y);
      (init, Run.buffer host Bool [| `Bool true |]);
    ]
  in
  Engine.run (Engine.link ~devices ~bound compiled) [||];
  equal values (floats [| 3.; 4.; 5.; 6. |]) (Run.values Float32 result_z);
  equal values (floats [| 12.; 22.; 32.; 42. |]) (Run.values Float32 result_y)

(* A kernel that stores false into its parameter 0, one boolean. *)
let set_false =
  let i = Ops.range ~axis_type:Weak (Int 1) [ 0 ] in
  let flag = Ops.index (Shape.placeholder ~slot:0 [ 1 ] Bool) [ i ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"set_false" ())
    [ Ops.end_ (Ops.store flag (Ops.O.bool false)) [ i ] ]

(* A planned flag set to false, then z = a + 1, then a loop on the flag: the
   loop reads the flag after the last call that takes it, so the plan does not
   place z over it, and the loop runs no trip. *)
let plans_a_loop_flag () =
  let buf n = Ops.new_buffer "CPU" n Float32 in
  let a = buf 4 and b = buf 4 and out = buf 4 in
  let z = Shape.alloc ~device:"CPU" [ Int 4 ] Float32 in
  let flag = Shape.alloc ~device:"CPU" [ Int 1 ] Bool in
  let r = Ops.range ~axis_type:Loop (Int 2) [ 7 ] in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Ops.call set_false [ flag ];
          Ops.call add_one [ z; a ];
          Ops.backedge (Ops.call add_one [ out; b ]) ~loop:r ~cond:flag;
        ]
  in
  let compiled = compile ~devices (Memory.memory_plan_rewrite linear) in
  let result = Run.buffer host Float32 (floats [| 0.; 0.; 0.; 0. |]) in
  let bound =
    [
      (a, Run.buffer host Float32 (floats [| 0.1; 0.2; 0.3; 0.4 |]));
      (b, Run.buffer host Float32 (floats [| 10.; 20.; 30.; 40. |]));
      (out, result);
    ]
  in
  Engine.run (Engine.link ~devices ~bound compiled) [||];
  equal values (floats [| 0.; 0.; 0.; 0. |]) (Run.values Float32 result)

(* A copy out of a device, a copy into it, and the copy out again: the last copy
   reads what the second wrote. *)
let copies_in_order () =
  let bytes k =
    Array.init 16 (fun i -> `Int (Bigint.of_int (i * k land 0xff)))
  in
  let node d = Ops.new_buffer d 16 Uint8 in
  let device_side = node "CPU:1" and out = node "CPU" and fresh = node "CPU" in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Kernel_calls.copy_call out device_side;
          Kernel_calls.copy_call device_side fresh;
          Kernel_calls.copy_call out device_side;
        ]
  in
  let compiled = compile ~devices linear in
  let out_buffer = Run.buffer host Uint8 (bytes 0) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (device_side, Run.buffer (device "CPU:1") Uint8 (bytes 3));
          (out, out_buffer);
          (fresh, Run.buffer host Uint8 (bytes 7));
        ]
      compiled
  in
  Engine.run s [||];
  equal values (bytes 7) (Run.values Uint8 out_buffer)

(* A loop whose trip [r] copies row [r] of a buffer of [src_device] into row
   [r] of one of [dst_device], whose ends move with the trips: between
   software devices a copy part, and between a GPU and the host a move of the
   program. *)
let copies_moving_rows ?(devices = devices) src_device dst_device () =
  let n = 4 in
  let bytes k =
    Array.init (4 * n) (fun i ->
        `Int (Bigint.of_int (((i * k) + 1) land 0xff)))
  in
  let node d = Ops.new_buffer d (4 * n) Uint8 in
  let src = node src_device and dst = node dst_device in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ] in
  let row b =
    Shape.shrink b
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 4)) ]
  in
  let linear =
    Ops.v Op.Linear
      ~src:[ Ops.end_ (Kernel_calls.copy_call (row dst) (row src)) [ r ] ]
  in
  let compiled = compile ~devices linear in
  let dst_buffer = Run.buffer (devices dst_device) Uint8 (bytes 0) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (src, Run.buffer (devices src_device) Uint8 (bytes 3));
          (dst, dst_buffer);
        ]
      compiled
  in
  Engine.run s [||];
  equal values (bytes 3) (Run.values Uint8 dst_buffer)

(* A loop whose trip [r] moves row [r] of a buffer of CPU:1, a GPU, into row
   [r] of host storage made at link, which a move then copies whole into a
   buffer of CPU:1: a move's end in memory made at link moves with the
   trips. *)
let moves_rows_into_storage ?(devices = devices) () =
  let n = 4 in
  let bytes k =
    Array.init (4 * n) (fun i ->
        `Int (Bigint.of_int (((i * k) + 1) land 0xff)))
  in
  let node d = Ops.new_buffer d (4 * n) Uint8 in
  let src = node "CPU:1" and made = node "CPU" and out = node "CPU:1" in
  let r = Ops.range ~axis_type:Loop (Int n) [ 100 ] in
  let row b =
    Shape.shrink b
      [ Some (Sym Ops.O.(r * int 4), Sym Ops.O.((r * int 4) + int 4)) ]
  in
  let linear =
    Ops.v Op.Linear
      ~src:
        [
          Ops.end_ (Kernel_calls.copy_call (row made) (row src)) [ r ];
          Kernel_calls.copy_call out made;
        ]
  in
  let compiled = compile ~devices linear in
  let out_buffer = Run.buffer (devices "CPU:1") Uint8 (bytes 0) in
  let s =
    Engine.link ~devices
      ~bound:
        [
          (src, Run.buffer (devices "CPU:1") Uint8 (bytes 3));
          (out, out_buffer);
        ]
      compiled
  in
  Engine.run s [||];
  equal values (bytes 3) (Run.values Uint8 out_buffer)

(* Rows through a gather. [pool], [8; 8], is rows 2 to 9 of a storage of 12, so
   that an access of a row just outside [pool] that ignores its gate reaches the
   storage around it, and no memory of another: on a GPU a stray store shows as
   a wrong value, and never as a fault. *)
let around = 2

let row_buffer device n dt shape =
  Shape.reshape
    (Ops.new_buffer device n dt)
    (List.map (fun d -> Ops.Int d) shape)

let pool_within storage =
  Shape.shrink storage [ Some (Int around, Int (around + 8)); None ]

(* The loaded [slots] as rows of [pool], Invalid where they lie outside it, and
   whether each lies inside. *)
let gathered_rows slots =
  let inside =
    Ops.bitwise_and (Ops.ge slots (Ops.int 0)) (Ops.lt slots (Ops.int 8))
  in
  (Shape.valid (Ops.cast slots Weak_int) inside, inside)

(* [run_gathered ~devices sink targets] runs [sink], one kernel, with the slots
   at [targets], and is the storage of a number of elements. *)
let run_gathered ~devices sink targets =
  let calls =
    Ops.src (fst (Realized.create_linear_with_vars ~cores:Cores.host sink))
  in
  equal ~msg:"kernels" int 1 (List.length calls);
  let s, vars, storage = linked ~devices sink in
  let of_size n = List.find (fun st -> Shape.max_numel st.node = n) storage in
  let targets = Array.map (fun i -> `Int (Bigint.of_int i)) targets in
  Buffer.copy ~src:(Run.buffer host Int32 targets) ~dst:(of_size 4).buffer;
  Engine.run ~vars s (slots storage);
  of_size

(* A store of [rows], [4; 8], into [pool] at the rows [targets]: [pool] holds
   each row at its slot within it, and all else is untouched. *)
let stores_through_a_gather ?(devices = devices) device targets () =
  let storage = row_buffer device 96 Float32 [ 12; 8 ] in
  let slots = row_buffer device 4 Int32 [ 4 ] in
  let rows = row_buffer device 32 Float32 [ 4; 8 ] in
  let pool = pool_within storage and at, _ = gathered_rows slots in
  let store =
    Ops.store (Ops.index pool [ at ]) (Ops.add rows (Ops.float 0.5))
  in
  let of_size =
    run_gathered ~devices (Ops.sink [ Ops.after pool [ store ] ]) targets
  in
  let num v = match v with `Float f -> f | _ -> fail "a float" in
  let rows = of_size 32 and storage = of_size 96 in
  let written i v =
    let row = (i / 8) - around in
    match Array.find_index (Int.equal row) targets with
    | Some r when 0 <= row && row < 8 ->
        `Float (num rows.before.((r * 8) + (i mod 8)) +. 0.5)
    | _ -> v
  in
  equal values (Array.mapi written storage.before) (contents storage)

(* A copy of the rows [targets] of [pool], zeros where one lies outside it. *)
let loads_through_a_gather ?(devices = devices) device targets () =
  let storage = row_buffer device 96 Float32 [ 12; 8 ] in
  let slots = row_buffer device 4 Int32 [ 4 ] in
  let out = row_buffer device 32 Float32 [ 4; 8 ] in
  let at, inside = gathered_rows slots in
  let inside =
    Shape.expand
      (Shape.reshape inside [ Ops.Int 4; Ops.Int 1 ])
      [ Ops.Int 4; Ops.Int 8 ]
  in
  let row = Ops.index (pool_within storage) [ at ] in
  let read = Ops.where inside row (Ops.float 0.) in
  let of_size =
    run_gathered ~devices
      (Ops.sink [ Ops.after out [ Ops.store out read ] ])
      targets
  in
  let storage = of_size 96 in
  let read i =
    let row = targets.(i / 8) in
    if row < 0 || row > 7 then `Float 0.
    else storage.before.(((around + row) * 8) + (i mod 8))
  in
  equal values (Array.init 32 read) (contents (of_size 32))

(* A store of a row of [x @ w] into [pool], [8; 8], through a shrink whose
   bounds are the loaded [slot] carrying its validity: the shrink's size is 1
   where [slot] lies within [pool], and Invalid elsewhere. *)
let store_at_valid_slot device =
  let buffer n dt shape =
    Shape.reshape
      (Ops.new_buffer device n dt)
      (List.map (fun d -> Ops.Int d) shape)
  in
  let pool = buffer 64 Float32 [ 8; 8 ] in
  let slot = buffer 1 Int32 [] in
  let x = buffer 4 Float32 [ 1; 4; 1 ] and w = buffer 32 Float32 [ 1; 4; 8 ] in
  let inside =
    Ops.bitwise_and (Ops.ge slot (Ops.int 0)) (Ops.lt slot (Ops.int 8))
  in
  let at = Shape.valid slot inside in
  let view =
    Shape.shrink pool
      [ Some (Ops.Sym at, Ops.Sym (Ops.add at (Ops.int 1))); None ]
  in
  let row = Shape.rop (Ops.mul x w) Op.Add [ 1 ] in
  Ops.sink [ Ops.after view [ Ops.store view row ] ]

let valid_slot_store =
  test
    "a store through a shrink whose bounds carry a validity is refused, its \
     size holding Invalid" (fun () ->
      raises_match (Exn.invalid_arg ~sub:"Invalid, which is no number")
        (fun () ->
          Realized.create_linear_with_vars ~cores:Cores.host
            (store_at_valid_slot "CPU")))

(* Aranges past 2^31 elements: [(n, start, step, dtype, first)] reads the
   elements [first] to [first + 2] of an arange of [n] elements from [start] by
   [step], about 2^31, 2^32 or at its end, where an index or a value computed
   in 32 bits would wrap. *)
let long_aranges =
  [
    ((1 lsl 31) + 5, 0, 1, None, (1 lsl 31) - 2);
    ((1 lsl 31) + 5, 0, 1, None, (1 lsl 31) + 2);
    (1 lsl 31, 0, 1, None, (1 lsl 31) - 3);
    (3 lsl 30, -(1 lsl 31), 1, Some Dtype.Int32, (3 lsl 30) - 3);
    ((1 lsl 32) + 3, (1 lsl 32) + 2, -1, None, (1 lsl 32) - 2);
    (1 lsl 32, (1 lsl 32) - 1, -1, Some Dtype.Uint32, (1 lsl 31) - 1);
    ((1 lsl 40) + 1, -7, 3, None, (1 lsl 40) - 2);
    ((1 lsl 31) + 5, 0, 1, Some Dtype.Float32, (1 lsl 31) + 2);
    ((1 lsl 32) + 3, -9, 1, Some Dtype.Float64, (1 lsl 32) - 2);
  ]

let long_arange_id (n, start, step, dtype, first) =
  let dtype = Option.fold ~none:"default" ~some:Dtype.name dtype in
  Printf.sprintf "%d from %d by %d in %s, at %d" n start step dtype first

(* What the one kernel storing three of an arange's elements into storage of
   three writes on [device]: it reads no other element, so the arange takes
   no memory. A schedule that stores more fails before it is linked. *)
let arange_window ?(devices = devices) device (n, start, step, dtype, first) =
  let u = Shape.arange ~start ~step ?dtype (start + (n * step)) in
  let dtype' = Ops.dtype u in
  let renderer = Run.renderer (devices device) in
  if not (List.mem dtype' (Renderer.supported_dtypes renderer)) then
    skip ~reason:(Dtype.name dtype' ^ " is not supported") ();
  let out = Ops.new_buffer device 3 dtype' in
  let view = Shape.shrink u [ Some (Int first, Int (first + 3)) ] in
  let big = Ops.sink [ Ops.after out [ Ops.store out view ] ] in
  let linear, _ = Realized.create_linear_with_vars ~cores:Cores.host big in
  equal ~msg:"kernels" int 1 (List.length (Ops.src linear));
  List.iter
    (fun b ->
      if Ops.op b = Op.Buffer then
        at_most ~msg:"stored elements" int ~than:3 (Shape.max_numel b))
    (Ops.toposort ~calls:Skip linear);
  let s, vars, storage = linked ~devices big in
  Engine.run ~vars s (slots storage);
  (* The integer, rounded once to a float type. *)
  let at i : Dtype.value =
    let v = start + (i * step) in
    match dtype' with
    | Float32 ->
        `Float (Int32.float_of_bits (Int32.bits_of_float (Float.of_int v)))
    | Float64 -> `Float (Float.of_int v)
    | _ -> `Int (Bigint.of_int v)
  in
  equal
    (list (array Dtypes.value))
    [ Array.init 3 (fun j -> at (first + j)) ]
    (List.map contents storage)

let arange_windows ?devices device =
  cases "an arange past 2^31 elements holds start + i * step"
    ~id:long_arange_id long_aranges
    (arange_window ?devices device)

(* Rows inside the pool, and rows that lie outside it in its storage. *)
let near_rows = [ [| 0; 3; 7; 5 |]; [| 6; -1; 8; 2 |]; [| -2; 0; 9; 7 |] ]

(* Rows outside the process' memory, where a stray access is a fault: for the
   host alone, where it costs a process and not a device. *)
let far_rows = [ [| 6; 0x7FFFFFFF; -0x80000000; 2 |] ]

let targets_id t =
  String.concat ", " (Array.to_list (Array.map string_of_int t))

let gathered_stores ?devices device rows =
  group "a store through a gather"
    [
      cases "writes each row at its loaded index and drops an invalid one"
        ~id:targets_id rows (fun targets ->
          stores_through_a_gather ?devices device targets ());
    ]

let gathered_loads ?devices device rows =
  group "a load through a gather"
    [
      cases "reads each row at its loaded index and zeros at an invalid one"
        ~id:targets_id rows (fun targets ->
          loads_through_a_gather ?devices device targets ());
    ]

let schedules =
  group "link and run"
    [
      group "each recorded program writes what its tensors compute"
        (List.map writes_what_it_computes recorded);
      test "custom_kernel runs its custom kernel" runs_a_custom_kernel;
      group "custom kernels with variables" (custom_kernel_scalars ());
      test "assign_bitcast stores through a bitcast" stores_through_a_bitcast;
      test
        "a function of a symbolic shape compiled on its own returns each of \
         its values"
        returns_each_value;
      test "a schedule runs with each binding of its variables"
        runs_each_binding;
      test "a kernel reads its variable from the run, or else from its call"
        (reads_its_variable ~devices);
      test
        "one program launched on several devices computes each device's \
         window at its start"
        one_program_per_start;
      test "kernels whose sizes are one name of two values run each its own"
        sizes_from_calls;
      cases "a kernel reads one name of two ranges as one value" ~id:Dtype.name
        [ Dtype.Weak_int; Dtype.Int64 ]
        one_name_two_ranges;
      cases "a kernel reads one name of two types as one value" ~id:Fun.id
        [ "int32 first"; "int64 first" ]
        one_name_two_types;
      test "a copy runs on a buffer off its parameter's phase" copies_off_phase;
      cases "a pad of integer divisions writes what its tensors compute"
        ~id:Fun.id
        [ "pad_idiv"; "pad_idiv_stored"; "pad_idiv_nested"; "pad_idiv_shrunk" ]
        (fun name -> divides_on_padding name ());
      cases "a bitcast of a float64's outer padding reads its bits"
        ~id:string_of_float [ 0.; 1. ] (fun v -> bitcast_of_outer_padding v ());
      cases "a schedule runs on the buffers each run binds to its parameters"
        ~id:Fun.id [ "contiguous"; "copy_view" ] (fun name ->
          runs_on_its_slots name ());
      cases "stages and sums compute what their programs state"
        ~id:(fun (name, _, _) -> name)
        stages_and_sums
        (fun (name, out, f) -> runs_to name out f ());
      test "a range around a call runs it once per trip" runs_once_per_trip;
      test "a scan runs its body once per trip, carrying in place"
        scans_with_a_carry;
      test "a scan's merged calls carry in place as its calls apart do"
        (carries_merged "CPU");
      test "a scan's calls that read one name at two values carry each its own"
        (carries_bound_apart "CPU");
      test "a scan's stores that read one name at two values store each its own"
        (stores_bound_apart "CPU");
      cases
        "a scan's custom kernel that closes over a bound variable runs as one \
         with the scan's own and reads its value"
        ~id:Fun.id [ "m"; "k" ]
        (fun closure -> custom_kernel_closes_in_loop ~closure "CPU" ());
      test "a store into rows of a buffer of a value read through other \
            storage writes what it computes" stores_rows_read_elsewhere;
      test "a copy stored into rows of a buffer writes them alone"
        copies_into_rows;
      replays_a_scan;
      loops_on_the_host;
      loops_around_calls_on_the_host;
      reads_trips_on "CPU";
      reads_trips_under_a_back_edge "CPU";
      test "a call's scalar arguments of mixed widths reach its kernel"
        (reads_mixed_scalars "CPU");
      cases "a narrowing cast's low bits reach the kernel as its scalar"
        ~id:(fun (v, _) -> Printf.sprintf "%#x" v)
        narrowed_values reads_a_narrowed_scalar;
      cases "a cast to an unsigned type keeps its operand's low bits"
        ~id:(fun (v, _) -> Printf.sprintf "%#x" v)
        narrowed_unsigned reads_an_unsigned_narrowing;
      cases "a narrowing cast under a quotient keeps its low bits"
        ~id:(fun (v, _) -> Printf.sprintf "%#x" v)
        halved_values reads_a_narrowing_under_a_quotient;
      test "a narrowing cast of a constant keeps its low bits"
        reads_a_narrowed_constant;
      test
        "a cast to uint64 past an int under another operation is refused at \
         the run"
        refuses_a_wide_unsigned;
      test
        "a cast to uint64 past an int as a loop's trips or a split loop's \
         count is refused at the run"
        refuses_a_wide_unsigned_count;
      test
        "a cast to uint64 past an int as an offset is refused at the run, \
         which writes nothing"
        refuses_a_wide_unsigned_offset;
      test
        "a constant cast to uint64 past an int whose number is read is \
         refused at link"
        refuses_a_wide_unsigned_constant;
      test "a cast to uint64 past an int as a 4-byte scalar is refused"
        refuses_a_wide_unsigned_4_byte_scalar;
      test "a narrowing cast in a split loop's count keeps its low bits"
        splits_a_narrowed_count;
      cases "a kernel is launched only with a count in its parameter's bounds"
        ~id:(fun (least, axis) ->
          Printf.sprintf "from %d, %s" least
            (if axis = Ops.Axis_type.Weak then "a loop that may split"
             else "a loop in order"))
        [ (0, Ops.Axis_type.Weak); (1, Weak); (0, Loop); (1, Loop) ]
        holds_a_count;
      test "a count that only a split loop reads lies in its parameter's bounds"
        (holds_an_unread_count "CPU");
      cases "a loop's count wraps at its type"
        ~id:(fun (dt, _, _, _, _) -> Dtype.name dt)
        wrapping_counts wraps_a_count;
      test
        "a scalar that moves with a loop's trips lies in its parameter's \
         bounds, or its link is refused"
        holds_a_moving_count;
      test "a launch takes only an argument in the bounds of each member"
        a_launch_holds_its_members;
      cases
        "a run binds a name to a value in the bounds of each of its variables"
        ~id:(fun (his, apart) ->
          Printf.sprintf "%s first, %s"
            (if List.hd his = 8 then "the wider" else "the narrower")
            (if apart then "in two kernels" else "in one"))
        [
          ([ 8; 4 ], false);
          ([ 4; 8 ], false);
          ([ 8; 4 ], true);
          ([ 4; 8 ], true);
        ]
        one_name_holds_each_bounds;
      cases "a 4-byte scalar that 32 bits hold reaches the kernel"
        ~id:(fun (v, _) -> string_of_int v)
        held_by_32_bits reads_a_wide_scalar;
      cases "a 4-byte scalar that 32 bits do not hold is refused"
        ~id:string_of_int past_32_bits refuses_a_wide_scalar;
      test "a binding outside its variable's bounds is refused at the run"
        refuses_an_unbounded_binding;
      test "a narrowing of a value that moves with a loop's trips is refused"
        refuses_a_moving_narrowing;
      cases "a scalar's sums and products wrap at their type"
        ~id:(fun (name, _, _, _, _, _) -> name)
        wrapped reads_a_wrapped_scalar;
      test "a uint64 past an int reaches the kernel as its bits, or is refused"
        reads_a_wide_product;
      test
        "a sum that moves with a loop's trips lies in its type, or its link is \
         refused"
        refuses_a_moving_wrap;
      test "a loop's trips move with an outer loop's trip" moves_inner_trips;
      test "a call of 520 buffers reads each from its own address"
        (reads_many_buffers "CPU");
      test "a loop of one trip passes its call the trip as a scalar argument"
        (fun () -> reads_its_trip "CPU" 1 (List.nth (trip_arguments 1) 1));
      test "loops of any range and trips around one call compile one program"
        one_program_for_any_loop;
      samples_trips;
      samples_calls;
      test "a kernel whose loop ran no trip is searched once it runs"
        searched_after_no_trip;
      searches_rows "CPU";
      test "a loop's flag that views wider storage is refused"
        refuses_a_view_as_flag;
      test "a back edge whose flag is bound storage reads that storage"
        reads_a_bound_flag;
      test "a loop's copy part copies the rows its trips name"
        (copies_moving_rows "CPU:1" "CPU:2");
      test "a planned buffer a range writes is not placed over one it leaves"
        (plans_the_buffers_of_a_range ~through_a_view:false ~loop:`End);
      test "a buffer a range writes through a view is not placed over another"
        (plans_the_buffers_of_a_range ~through_a_view:true ~loop:`End);
      test "a planned buffer a loop writes is not placed over one it leaves"
        (plans_the_buffers_of_a_range ~through_a_view:false ~loop:`Backedge);
      test "a loop's planned flag is not placed under a buffer before it"
        plans_a_loop_flag;
      test "copies run in the order of their schedule" copies_in_order;
    ]

(* Refusals *)

let compiled_add = lazy (fst (schedule (program "add")))

let link_refuses what f =
  test ("link refuses " ^ what) (fun () -> raises_match Exn.invalid_arg f)

(* A refusal names the slot. *)
let run_refuses ?(devices = devices) ?(says = Exn.invalid_arg ~sub:"slot") what
    name slots_of =
  test ("run refuses " ^ what) (fun () ->
      let s, vars, big = parameterized ~devices name in
      let storage = storage_of ~devices big in
      raises_match says (fun () -> Engine.run ~vars s (slots_of storage)))

(* [rebound k f storage] is the slots of [storage] with slot [k]'s buffer [b]
   replaced by [f b]. *)
let rebound k f storage =
  let slots = slots storage in
  slots.(k) <- Option.map f slots.(k);
  slots

(* Links the schedule of add with the buffer of its slot [k] replaced by [f] of
   it. *)
let with_bound k f () =
  let storage = storage_of (program "add") in
  let bound =
    List.map
      (fun s -> (s.node, if s.arg.slot = k then f s.buffer else s.buffer))
      storage
  in
  Engine.link ~devices ~bound (Lazy.force compiled_add)

let floats_on d n = Run.buffer (device d) Float32 (Array.make n (`Float 0.))

(* A buffer a take killed. *)
let taken_floats () =
  let b = floats_on "CPU" 16 in
  ignore (require_some ~msg:"a take" (Rig.Buffer.take ~why:"donated" [ b ]));
  b

(* A linked schedule keeps each bound buffer its runs read: a take of one is
   refused. *)
let keeps_bound () =
  let b = floats_on "CPU" 16 in
  let s = with_bound 2 (fun _ -> b) () in
  is_none ~msg:"a take" (Rig.Buffer.take ~why:"taken" [ b ]);
  ignore (Sys.opaque_identity s)

(* A link that raises keeps none of its bound buffers: a take of their memory
   right after it succeeds. *)
let refusal_keeps_nothing () =
  let b = Buffer.create host (64 + 15) in
  raises_match off_its_phase (with_bound 2 (fun _ -> view_at_phase b 4 64));
  is_some ~msg:"a take" (Rig.Buffer.take ~why:"taken" [ b ])

let refusals =
  group "refusals"
    [
      link_refuses "a device the map does not hold" (fun () ->
          Engine.link
            ~devices:(function
              | "CPU" -> host | n -> invalid_arg ("no device is named " ^ n))
            (fst (schedule (program "copy"))));
      link_refuses "a node that is no schedule" (fun () ->
          Engine.link ~devices (Ops.int 1));
      link_refuses "a schedule whose kernels are not compiled" (fun () ->
          Engine.link ~devices
            (fst
               (Realized.create_linear_with_vars ~cores:Cores.host
                  (program "add"))));
      link_refuses "storage bound to a buffer of another device"
        (with_bound 4 (fun _ -> floats_on "CPU:1" 16));
      link_refuses "storage bound to fewer bytes than it holds"
        (with_bound 4 (fun _ -> floats_on "CPU" 15));
      link_refuses "storage a kernel reads bound to a dead buffer"
        (with_bound 2 (fun _ -> taken_floats ()));
      test "compile refuses a buffer that is neither an input nor held"
        (fun () ->
          let x = Ops.new_buffer "CPU" 4 Float32 in
          let out = Ops.new_buffer "CPU" 4 Float32 in
          let sink = Ops.sink [ Ops.store out Ops.O.(x + float 1.) ] in
          raises_match
            (Exn.invalid_arg ~sub:"neither an input nor a held buffer")
            (fun () ->
              Engine.compile ~devices ~held_bufs:[] ~inputs:[ out ] sink));
      test "link keeps the bound buffers its runs read" keeps_bound;
      test "link refuses storage a kernel reads bound off its phase" (fun () ->
          raises_match off_its_phase
            (with_bound 2 (fun _ -> at_phase host 4 64)));
      test "a refused link keeps none of its bound buffers"
        refusal_keeps_nothing;
      link_refuses "a bound node that is no storage" (fun () ->
          let storage = storage_of (program "add") in
          let bound =
            List.map
              (fun s -> (Ops.replace ~op:Param s.node, s.buffer))
              storage
          in
          Engine.link ~devices ~bound (Lazy.force compiled_add));
      run_refuses "a parameter it binds no buffer" "add" (fun _ -> [||]);
      test "run refuses slots that stop before the last parameter" (fun () ->
          let s, vars, big = parameterized "add" in
          let slots = slots (storage_of big) in
          let last = Array.length slots - 1 in
          raises_match
            (Exn.invalid_arg ~sub:(Printf.sprintf "slot %d" last))
            (fun () -> Engine.run ~vars s (Array.sub slots 0 last)));
      run_refuses "a parameter bound to a buffer of another device" "add"
        (fun storage ->
          let k = (List.hd storage).arg.slot in
          rebound k (fun _ -> floats_on "CPU:1" 16) storage);
      run_refuses "a parameter bound to fewer bytes than it holds" "add"
        (fun storage ->
          let k = (List.hd storage).arg.slot in
          rebound k (fun _ -> floats_on "CPU" 15) storage);
      test "run refuses a variable it binds no value" (fun () ->
          let s, _, big = parameterized ~unbind:true "variable_shrink" in
          let storage = storage_of big in
          raises_match Exn.invalid_arg (fun () -> Engine.run s (slots storage)));
    ]

(* Runs

   A linked schedule's runs share its storage, and runs of one schedule are
   serialized: from two domains, runs that each add their own parameter times
   their own variable to [x] land as some order of them, each adding its own
   once. A run allocates and loads nothing, and a linked schedule holds its
   storage while reachable. *)

(* The linked schedule adds parameter 0 times [k] to [x], initially zero. A host
   read racing a run may see different bytes at different moments. Use one byte.
   Even eight sequential calls and five on each domain add at most 18 × 4 × 3 =
   216. *)
let accumulating ?(devices = devices) d =
  let x = Ops.new_buffer d 1 Uint8 and inc = Ops.new_buffer d 1 Uint8 in
  let k =
    Shape.bind
      (Ops.variable ~dtype:Int32 "k" (Dtype.Value.of_int 1)
         (Dtype.Value.of_int 3))
      (`Int Bigint.one)
  in
  let k1 = Shape.reshape (Ops.cast k Uint8) [ Int 1 ] in
  let added = Ops.O.(x + (inc * k1)) in
  let big = Ops.sink [ Ops.after x [ Ops.store x added ] ] in
  let linear, _ = Realized.create_linear_with_vars ~cores:Cores.host big in
  let linear =
    Ops.substitute ~calls:Skip ~pass:Fixed_point linear
      [ (inc, Shape.param ~shape:[ Ops.Int 1 ] ~device:d 0 Uint8) ]
  in
  let xb = Run.buffer (devices d) Uint8 [| Dtype.Value.of_int 0 |] in
  (Engine.link ~devices ~bound:[ (x, xb) ] (compile ~devices linear), xb)

(* Losing a run or taking another run's parameter or variable can leave a sum no
   order of the calls explains. *)
let serialized ?(devices = devices) d =
  let schedule = abstract "s" in
  let a = Gen.int_range 1 4 and k = Gen.int_range 1 3 in
  stateful ~domains:2 ~count:10 ~steps:8
    "runs of one schedule from two domains land as some order of them"
    [
      command "link"
        (Gen.unit @-> makes schedule)
        (fun () -> ref 0)
        (fun () -> accumulating ~devices d);
      command "run"
        (a @-> k @-> schedule ^-> returns unit)
        (fun a k sum -> sum := !sum + (a * k))
        (fun a k (s, _) ->
          let inc = Run.buffer (devices d) Uint8 [| Dtype.Value.of_int a |] in
          Engine.run ~vars:[ ("k", k) ] s [| Some inc |]);
      command "read"
        (schedule ^-> returns values)
        (fun sum -> [| Dtype.Value.of_int !sum |])
        (fun (_, xb) -> Run.values Uint8 xb);
    ]

(* The allocations and loads a profile of [f] records. *)
let allocations_and_loads f =
  let r, events = Rig.Profile.take f in
  let count f = List.length (List.filter f events) in
  ( r,
    count (function Rig.Profile.Allocation _ -> true | _ -> false),
    count (function Rig.Profile.Load _ -> true | _ -> false) )

(* A run's allocations and loads are the profile's Allocation and Load events,
   and a run that allocates nothing leaves every device's allocated bytes as
   they were, or fewer, since the collector may return memory meanwhile. *)
let allocates_nothing ?(devices = devices)
    ?(names = [ "CPU"; "CPU:1"; "CPU:2"; "CPU:3" ]) name () =
  let s, vars, big = parameterized ~devices name in
  let slots = slots (storage_of ~devices big) in
  Engine.run ~vars s slots;
  let allocated () = List.map (fun n -> Rig.allocated (devices n)) names in
  Gc.full_major ();
  let before = allocated () in
  let (), allocations, loads =
    allocations_and_loads (fun () -> Engine.run ~vars s slots)
  in
  equal int ~msg:"allocations" 0 allocations;
  equal int ~msg:"loads" 0 loads;
  List.iter2
    (fun name (b, a) -> at_most int ~msg:name ~than:b a)
    names
    (List.combine before (allocated ()))

(* [d]'s allocated bytes once collected memory has returned. Collected memory
   counts until a rig call moves it, and a buffer that a collected submission
   kept, or the memory of a collected image's code, is collected only once such
   a call has let go of it, so each of four rounds collects, then makes those
   calls. *)
let settled d =
  for _ = 1 to 4 do
    Gc.full_major ();
    ignore (Rig.Buffer.create d 0);
    Rig.free_cache d
  done;
  Rig.allocated d

(* [s] is unreachable after its last use: native code does not keep it longer. A
   first link, dropped uncounted, makes what linking keeps once. *)
let holds_its_storage () =
  let n = 1 lsl 18 in
  let buffer () = Ops.new_buffer "CPU" n Float32 in
  let compiled =
    compile
      (Ops.v Op.Linear
         ~src:
           [
             Ops.call
               (Codegen.to_program
                  (kernel ~name:"axpy_held" ~size:n ())
                  (Lazy.force renderer))
               [ buffer (); buffer (); buffer () ];
           ])
  in
  ignore (Sys.opaque_identity (Engine.link ~devices compiled));
  let before = settled host in
  let s = Engine.link ~devices compiled in
  greater int ~msg:"reachable" ~than:before (settled host);
  ignore (Sys.opaque_identity s);
  at_most int ~msg:"unreachable" ~than:before (settled host)

(* A schedule linked [Per_run] makes its storage, three buffers of a megabyte,
   at each run and returns it once the run's work is done: reachable, it holds
   less than one of them at link and after a run. *)
let storage_per_run () =
  let n = 1 lsl 18 in
  let buffer () = Ops.new_buffer "CPU" n Float32 in
  let compiled =
    compile
      (Ops.v Op.Linear
         ~src:
           [
             Ops.call
               (Codegen.to_program
                  (kernel ~name:"axpy_per_run" ~size:n ())
                  (Lazy.force renderer))
               [ buffer (); buffer (); buffer () ];
           ])
  in
  let before = settled host in
  let s = Engine.link ~devices ~storage:Per_run compiled in
  let one = 4 * n in
  less int ~msg:"linked" ~than:(before + one) (settled host);
  Engine.run ~vars:[ ("n", 2) ] s [||];
  less int ~msg:"after a run" ~than:(before + one) (settled host);
  ignore (Sys.opaque_identity s)

(* Storage made per run, against a model of each buffer's first and last use

   A schedule of calls [x <- y + z] over values of [per_run_size] floats on a
   software device of its own, some of them two calls in a loop of two trips:
   value 0 is parameter 1, the others storage the schedule plans per run
   ({!Memory.memory_plan_rewrite}), and a last call writes parameter 0 from
   the newest value and value 0. A run holds its storage whole: a budget below
   its bytes runs out of memory, and one at them does not. A buffer lives from
   the entry that writes it to the last that reads it, a loop being one entry,
   so no plan holds less than the most buffers live at one entry. *)

let per_run_size = 64
let per_run_bytes = 4 * per_run_size

let per_run_device =
  lazy (Result.get_ok (Rig.software "per-run-model"))

let per_run_add =
  lazy
    (let open Ops.O in
     let buffer slot = Shape.placeholder ~slot [ per_run_size ] Float32 in
     let i = Ops.range ~axis_type:Weak (Int per_run_size) [ 0 ] in
     let at b = Ops.index (buffer b) [ i ] in
     Codegen.to_program
       (Ops.sink ~kernel:(Ops.kernel_info ~name:"per_run_add" ())
          [ Ops.end_ (Ops.store (at 0) (at 1 + at 2)) [ i ] ])
       (Lazy.force renderer))

(* The model: each entry's calls, newest entry first, each call's value and
   the two it reads. *)
type uses = { count : int; reads : (int * int * int) list list }

(* The schedule: each value's node, newest first, and its entries. *)
type calls = { nodes : Ops.t list; calls : Ops.t list }

let per_run_param slot =
  Shape.param ~shape:[ Ops.Int per_run_size ] ~device:"PER_RUN" slot Float32

let pick n k = k mod n

let model_add y z (m : uses) =
  let y = pick m.count y and z = pick m.count z in
  { count = m.count + 1; reads = [ (m.count, y, z) ] :: m.reads }

(* Two values, the second of which may read the first. *)
let model_loop y z y' z' (m : uses) =
  let x = m.count in
  let first = (x, pick x y, pick x z)
  and second = (x + 1, pick (x + 1) y', pick (x + 1) z') in
  { count = x + 2; reads = [ first; second ] :: m.reads }

(* A call of a new value, and the nodes with it. *)
let added y z nodes =
  let n = List.length nodes in
  let node k = List.nth nodes (n - 1 - pick n k) in
  let x = Shape.alloc ~device:"PER_RUN" [ Int per_run_size ] Float32 in
  (Ops.call (Lazy.force per_run_add) [ x; node y; node z ], x :: nodes)

let system_add y z (c : calls) =
  let call, nodes = added y z c.nodes in
  { nodes; calls = call :: c.calls }

let system_loop y z y' z' (c : calls) =
  let first, nodes = added y z c.nodes in
  let second, nodes = added y' z' nodes in
  let r = Ops.range ~axis_type:Loop (Int 2) [ 100 + List.length c.nodes ] in
  let loop = Ops.end_ (Ops.v Op.Linear ~src:[ first; second ]) [ r ] in
  { nodes; calls = loop :: c.calls }

let input_values = Array.init per_run_size (fun i -> Float.of_int (i + 1))

(* The most bytes live at one call, and parameter 0's values. Each call
   takes a step of its own, a loop's in the order of one trip: a value only
   one loop's calls take lives within a trip, from its first use there to
   its last, and a use in a loop that not all of the value's uses lie in
   holds it for the whole loop. *)
let model_peak (m : uses) =
  let entries = List.rev ([ (-1, m.count - 1, 0) ] :: m.reads) in
  let uses = Array.make m.count [] and spans = Hashtbl.create 8 in
  let step = ref 0 in
  List.iteri
    (fun i entry ->
      let loop = List.length entry > 1 and first = !step in
      List.iter
        (fun (x, y, z) ->
          List.iter
            (fun v ->
              if v > 0 then
                uses.(v) <-
                  (!step, if loop then Some i else None) :: uses.(v))
            [ x; y; z ];
          incr step)
        entry;
      if loop then Hashtbl.replace spans i (first, !step - 1))
    entries;
  let life v =
    let within =
      match uses.(v) with
      | (_, Some l) :: rest -> List.for_all (fun (_, l') -> l' = Some l) rest
      | _ -> false
    in
    List.fold_left
      (fun (lo, hi) (s, l) ->
        let a, b =
          match l with
          | Some l when not within -> Hashtbl.find spans l
          | _ -> (s, s)
        in
        (min lo a, max hi b))
      (max_int, -1) uses.(v)
  in
  let lives =
    Array.init m.count (fun v -> if v = 0 then (max_int, -1) else life v)
  in
  let live s =
    Array.fold_left
      (fun n (lo, hi) -> if lo <= s && s <= hi then n + 1 else n)
      0 lives
  in
  let peak = ref 0 in
  for s = 0 to !step - 1 do
    peak := max !peak (live s)
  done;
  let value = Array.make m.count input_values in
  List.iter
    (fun (x, y, z) -> value.(x) <- Array.map2 ( +. ) value.(y) value.(z))
    (List.concat (List.rev m.reads));
  ( !peak * per_run_bytes,
    floats (Array.map2 ( +. ) value.(m.count - 1) value.(0)) )

(* The least budget beyond what the device holds that a run fits in, found by
   bisection, the bytes of the storage the schedule makes, and parameter 0's
   values after a run. *)
let system_run (c : calls) =
  let d = Lazy.force per_run_device in
  let newest = List.hd c.nodes and input = per_run_param 1 in
  let last = Ops.call (Lazy.force per_run_add) [ per_run_param 0; newest; input ] in
  let linear =
    Memory.memory_plan_rewrite
      (Ops.v Op.Linear ~src:(List.rev (last :: c.calls)))
  in
  let storage =
    List.fold_left
      (fun n u ->
        if Ops.op u = Op.Alloc then
          n + (Shape.max_numel u * Dtype.itemsize (Ops.dtype u))
        else n)
      0
      (Ops.toposort ~calls:Skip linear)
  in
  let devices _ = d in
  let s = Engine.link ~devices ~storage:Per_run (compile ~devices linear) in
  let out = Run.buffer d Float32 (floats (Array.make per_run_size 0.)) in
  let slots = [| Some out; Some (Run.buffer d Float32 (floats input_values)) |] in
  (* The memory of earlier cases returns once collected. A run returns what it
     makes, and the device's work is done when it is submitted, so after a run
     its memory is back in the cache. *)
  let held = settled d in
  let fits extra =
    Rig.set_budget d (held + extra);
    let fit =
      match Engine.run s slots with
      | () -> true
      | exception Rig.Out_of_memory _ -> false
    in
    Rig.set_budget d max_int;
    Rig.free_cache d;
    fit
  in
  let rec least lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if fits mid then least lo mid else least (mid + 1) hi
  in
  let peak = least 0 (List.length c.nodes * per_run_bytes) in
  Engine.run s slots;
  (peak, storage, Run.values Float32 out)

(* A run fits its storage's bytes, which hold what is live at once, and
   computes the model's values. *)
let model_run (m : uses) outcome =
  let live, want = model_peak m in
  match outcome with
  | Error e -> raise e
  | Ok (least, storage, got) ->
      equal ~msg:"the least budget, the storage's bytes" int storage least;
      at_least int ~msg:"the most live at once" ~than:live storage;
      equal ~msg:"parameter 0" values want got

let per_run_model =
  let schedule = abstract "s" in
  let k = Gen.int_range 0 63 in
  stateful ~count:40 ~steps:12
    "a run holds its storage whole, no less than its buffers live at once"
    [
      command "start"
        (Gen.unit @-> makes schedule)
        (fun () -> { count = 1; reads = [] })
        (fun () -> { nodes = [ per_run_param 1 ]; calls = [] });
      command "add" (k @-> k @-> schedule ^-> makes schedule) model_add
        system_add;
      command "add" (k @-> k @-> schedule ^-> makes schedule) model_add
        system_add;
      command "loop"
        (k @-> k @-> k @-> k @-> schedule ^-> makes schedule)
        model_loop system_loop;
      command "run"
        (schedule ^-> judges (triple int int values))
        model_run system_run;
    ]

(* Per run and linked

   A schedule of calls [x <- y + z] over two software devices, each value on the
   device its step draws, an operand of the other device copied over first: a
   chain where each call reads the value before it, a diamond where it reads
   older ones. Planned per run, it gives the same work linked either way: the
   same values, the same submissions on each device, and the same images, one
   per device and binary. *)

let per_run_other =
  lazy (Result.get_ok (Rig.software "per-run-other"))

let two_devices name =
  if name = "PER_RUN" then Lazy.force per_run_device
  else Lazy.force per_run_other

let two_names = [| "PER_RUN"; "PER_RUN:1" |]

(* [steps] as a schedule: each step's device and the values it reads, counted
   back from the newest. *)
let two_device_schedule steps =
  let add args = Ops.call (Lazy.force per_run_add) args in
  let calls = ref [] and nodes = ref [ (per_run_param 1, 0) ] in
  (* [u] of device [from] on device [d]: itself, or a copy of it. *)
  let on d (u, from) =
    if from = d then u
    else
      let c = Shape.alloc ~device:two_names.(d) [ Int per_run_size ] Float32 in
      calls := Kernel_calls.copy_call c u :: !calls;
      c
  in
  let back k = List.nth !nodes (k mod List.length !nodes) in
  List.iter
    (fun (d, y, z) ->
      let y = on d (back y) and z = on d (back z) in
      let x = Shape.alloc ~device:two_names.(d) [ Int per_run_size ] Float32 in
      calls := add [ x; y; z ] :: !calls;
      nodes := (x, d) :: !nodes)
    steps;
  let newest = on 0 (List.hd !nodes) in
  calls := add [ per_run_param 0; newest; per_run_param 1 ] :: !calls;
  Memory.memory_plan_rewrite
    (Ops.v Op.Linear ~src:(List.rev !calls))

(* [linear]'s link and one run under a profile: the images loaded, by device
   and binary, each device's submissions in order, and parameter 0's
   values. *)
let linked_and_run storage linear =
  let devices = two_devices in
  let d = Lazy.force per_run_device in
  let compiled = compile ~devices linear in
  let s, linking =
    Rig.Profile.take (fun () -> Engine.link ~devices ~storage compiled)
  in
  let out = Run.buffer d Float32 (floats (Array.make per_run_size 0.)) in
  let slots = [| Some out; Some (Run.buffer d Float32 (floats input_values)) |] in
  let (), running = Rig.Profile.take (fun () -> Engine.run s slots) in
  let loads =
    List.filter_map
      (function
        | Rig.Profile.Load l ->
            Some (Rig.name (Rig.Image.device l.image), Digest.string l.binary)
        | _ -> None)
      linking
  in
  (* The kernels each device ran. *)
  let work =
    List.filter_map
      (function
        | Rig.Profile.Work w -> Some (Rig.name w.device, (w.start, w.name))
        | _ -> None)
      running
  in
  let working = List.sort_uniq compare (List.map fst work) in
  let names n =
    ( n,
      List.map snd
        (List.sort compare
           (List.filter_map
              (fun (n', w) -> if n = n' then Some w else None)
              work)) )
  in
  (List.sort compare loads, List.map names working, Run.values Float32 out)

let pp_steps ppf steps =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
    (fun ppf (d, y, z) -> Format.fprintf ppf "%d: %d + %d" d y z)
    ppf steps

let two_device_steps =
  let step =
    Gen.triple (Gen.int_range 0 1) (Gen.int_range 0 3) (Gen.int_range 0 3)
  in
  Gen.with_pp pp_steps (Gen.list ~size:(Gen.int_range 1 8) step)

let per_run_as_linked steps =
  let linear = two_device_schedule steps in
  let loads, work, got = linked_and_run Per_run linear in
  let loads', work', got' = linked_and_run Linked linear in
  let image = pair string string in
  equal ~msg:"parameter 0" values got' got;
  not_equal ~msg:"the run's submissions" (list (pair string (list string)))
    [] work;
  equal ~msg:"each device's submissions"
    (list (pair string (list string)))
    work' work;
  equal ~msg:"the images" (list image) loads' loads;
  equal ~msg:"an image per device and binary" (list image)
    (List.sort_uniq compare loads) loads;
  cover "a copy between the devices"
    (List.exists (fun (d, _, _) -> d = 1) steps);
  cover "a diamond" (List.exists (fun (_, y, z) -> y > 0 || z > 0) steps)

(* A run keeps none of the buffers it was given: dropped after it, they return
   to their device while the schedule lives. *)
let slots_let_go () =
  let s, vars, big = parameterized "contiguous" in
  let before = settled host in
  (fun () -> Engine.run ~vars s (slots (storage_of big))) ();
  at_most int ~msg:"after a run" ~than:before (settled host);
  ignore (Sys.opaque_identity s)

(* The names of the kernels of [compiled], in order. *)
let kernel_names compiled =
  List.concat_map
    (fun u ->
      if Ops.op u <> Program then []
      else
        match Ops.arg (Ops.nth u 0) with
        | Kernel k -> [ Ops.function_name k ]
        | _ -> [])
    (Ops.toposort ~calls:Enter compiled)

(* The names of the kernels in the work of [events] on the host: a submission's
   work names the functions of its launches, joined by [", "]. *)
let host_kernels events =
  List.concat_map
    (function
      | Rig.Profile.Work w when Rig.equal w.device host ->
          String.split_on_char ',' w.name |> List.map String.trim
      | _ -> [])
    events

(* Under a profile, each kernel of a run is in a span of the host, named after
   the kernel's function. *)
let spans_each_kernel () =
  let big = program "contiguous" in
  let compiled, vars = schedule big in
  let s = Engine.link ~devices ~bound:(bound (storage_of big)) compiled in
  let kernels = kernel_names compiled in
  let (), events = Rig.Profile.take (fun () -> Engine.run ~vars s [||]) in
  not_equal (list string) [] kernels;
  equal (slist string String.compare) kernels (host_kernels events)

(* A kernel on [d] that fills four floats with [x]. *)
let fill d x =
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let out = Shape.placeholder ~slot:0 [ 4 ] Float32 in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"fill" ())
      [ Ops.end_ (Ops.store (Ops.index out [ i ]) (Ops.O.float x)) [ i ] ]
  in
  let y = Ops.new_buffer d 4 Float32 in
  (y, Ops.call kernel [ y ])

(* At [DEBUG=1], a run of a schedule of [n] copies on the host, each a call of
   its own. *)
let run_of_fills n =
  let fills =
    List.init n (fun _ ->
        let y = Ops.new_buffer "CPU" 4 Float32
        and x = Ops.new_buffer "CPU" 4 Float32 in
        ((y, x), Kernel_calls.copy_call y x))
  in
  let bound =
    List.concat_map
      (fun ((y, x), _) ->
        [
          (y, Run.buffer host Float32 a); (x, Run.buffer host Float32 a);
        ])
      fills
  in
  let compiled = compile (Ops.v Op.Linear ~src:(List.map snd fills)) in
  let s = Engine.link ~devices ~bound compiled in
  Setting.context [ B (Setting.debug, 1) ] (fun () -> Engine.run s [||]);
  List.filter
    (String.starts_with ~prefix:"jit execs")
    (String.split_on_char '\n' (output ()))

(* The time a [DEBUG=2] line gives its kernel, in seconds, from its words ["tm";
   "12.30us"]. *)
let seconds_of words =
  let rec time = function
    | "tm" :: t :: _ -> t
    | _ :: rest -> time rest
    | [] -> failwith "the line gives no time"
  in
  let t = time words in
  let digits, scale =
    if String.ends_with ~suffix:"us" t then (String.length t - 2, 1e-6)
    else if String.ends_with ~suffix:"ms" t then (String.length t - 2, 1e-3)
    else (String.length t - 1, 1.)
  in
  float_of_string (String.sub t 0 digits) *. scale

(* The words of each line [DEBUG=2] printed so far. *)
let reported () =
  List.filter_map
    (fun line ->
      if String.starts_with ~prefix:"*** " line then
        Some (List.filter (( <> ) "") (String.split_on_char ' ' line))
      else None)
    (String.split_on_char '\n' (output ()))

(* Each line counts the kernels run before it: one more than the line before. *)
let counts_up lines =
  let counts = List.map (fun words -> int_of_string (List.nth words 2)) lines in
  match counts with
  | [] -> ()
  | first :: _ ->
      equal (list int) ~msg:"counts"
        (List.init (List.length counts) (fun k -> first + k))
        counts

(* At [DEBUG=2], a run of three kernels on [name] prints a line for each, with a
   time where the device records the span of each. *)
let reports_each_kernel ?(devices = devices) name () =
  let fills = List.init 3 (fun k -> fill name (Float.of_int k)) in
  let bound =
    List.map (fun (y, _) -> (y, Run.buffer (devices name) Float32 a)) fills
  in
  Setting.context
    [ B (Setting.debug, 2) ]
    (fun () ->
      let s =
        Engine.link ~devices ~bound
          (compile ~devices (Ops.v Op.Linear ~src:(List.map snd fills)))
      in
      Engine.run s [||]);
  let lines = reported () in
  equal int ~msg:"one line per kernel" 3 (List.length lines);
  counts_up lines;
  List.iter
    (fun words ->
      if List.mem "tm" words then begin
        let t = seconds_of words in
        at_least float_exact ~msg:"time" ~than:0. t
      end)
    lines

(* At [DEBUG=2], two kernels of one name, a fill of one buffer and a copy
   between two, report each its own name and arguments: the copy's line is
   named apart from the fill's and counts its two buffers. *)
let reports_kernels_of_one_name () =
  let y, fill = fill "CPU" 1. in
  let copy =
    let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
    let at slot = Ops.index (Shape.placeholder ~slot [ 4 ] Float32) [ i ] in
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"fill" ())
      [ Ops.end_ (Ops.store (at 0) (at 1)) [ i ] ]
  in
  let z = Ops.new_buffer "CPU" 4 Float32 in
  let bound =
    [ (y, Run.buffer host Float32 a); (z, Run.buffer host Float32 a) ]
  in
  Setting.context
    [ B (Setting.debug, 2) ]
    (fun () ->
      let s =
        Engine.link ~devices ~bound
          (compile (Ops.v Op.Linear ~src:[ fill; Ops.call copy [ z; y ] ]))
      in
      Engine.run s [||]);
  let name_and_args words =
    let rec args = function
      | "arg" :: n :: _ -> n
      | _ :: rest -> args rest
      | [] -> failwith "the line gives no arguments"
    in
    (List.nth words 3, int_of_string (args words))
  in
  equal
    (list (pair string int))
    [ ("fill", 1); ("filln1", 2) ]
    (List.map name_and_args (reported ()))

let runs =
  group "runs"
    [
      serialized "CPU";
      test "a run of kernels allocates and loads nothing"
        (allocates_nothing "contiguous");
      test "a run of copies allocates and loads nothing"
        (allocates_nothing "copy_computed");
      test "a linked schedule holds its storage while it is reachable"
        holds_its_storage;
      test "a schedule linked per run holds no storage between runs"
        storage_per_run;
      per_run_model;
      prop ~count:40
        "a schedule linked per run does the work it does linked"
        two_device_steps per_run_as_linked;
      test "a run keeps none of the buffers it was given" slots_let_go;
      test "each kernel of a run is in a span of the host under a profile"
        spans_each_kernel;
      test "at DEBUG=1, a run of ten calls says how many it runs" (fun () ->
          equal (list string) [ "jit execs 10 calls" ] (run_of_fills 10));
      test "at DEBUG=1, a run of nine calls says nothing" (fun () ->
          equal (list string) [] (run_of_fills 9));
      test "at DEBUG=2, a run prints a timed line per kernel of the host"
        (reports_each_kernel "CPU");
      test
        "at DEBUG=2, a run prints a timed line per kernel of a software device"
        (reports_each_kernel "CPU:1");
      test "at DEBUG=2, kernels of one name report each its own arguments"
        reports_kernels_of_one_name;
    ]

(* Timing *)

(* The devices a time runs on: the host, a software device and each GPU. *)
let timed_on =
  [
    ("the host", "CPU");
    ("a software device", "CPU:1");
    ("Metal", "METAL");
    ("CUDA", "CUDA");
    ("NV", "NV");
    ("AMD", "AMD");
  ]

(* The GPU kind of a device name of [timed_on]. *)
let gpu_kind =
  [ ("METAL", "Metal"); ("CUDA", "CUDA"); ("NV", "NV"); ("AMD", "AMD") ]

(* The devices map and renderer of [name], skipping the test without its
   GPU. *)
let timing_on name =
  match List.assoc_opt name gpu_kind with
  | Some kind ->
      let m = Gpus.gpu kind in
      ((fun _ -> m), Run.renderer m)
  | None -> (devices, Lazy.force renderer)

(* The program of [long_axpy ()] linked on [name], and its slots. *)
let timed name =
  let devices, ren = timing_on name in
  let s =
    Engine.link_call ~devices
      (call_on name ~size:(1 lsl 18) ~slots:3
         (Codegen.to_program (long_axpy ()) ren))
  in
  (s, Engine.slots s)

(* The variable of [long_axpy ()], bound. *)
let n_bound = [ ("n", 3) ]

let span_count name events =
  List.length
    (List.filter
       (function
         | Rig.Profile.Work w -> String.starts_with ~prefix:name w.name
         | _ -> false)
       events)

(* [f ()], whether a profile was still taken after it, and the profile's
   events. *)
let profiled f =
  let (r, taken), events =
    Rig.Profile.take (fun () ->
        let r = f () in
        (r, Rig.Profile.enabled ()))
  in
  (r, taken, events)

(* A profile taken around a time records the run's kernels, and the time is
   the sum of their spans. *)
let time_under_profile name =
  let s, slots = timed name in
  let t, _, events = profiled (fun () -> Engine.time ~vars:n_bound s slots) in
  let ns =
    List.fold_left
      (fun ns -> function
        | Rig.Profile.Work w when String.starts_with ~prefix:"long_axpy" w.name
          ->
            ns + (w.stop - w.start)
        | _ -> ns)
      0 events
  in
  equal ~msg:"the time" (float 1e-12) (Float.of_int ns *. 1e-9) t

(* A schedule's consecutive kernels on one device are one submission, whose
   work names them all. The law: a time is the sum of the durations of the
   run's work that runs a kernel, read from a profile of the same run, and the
   submission of several kernels is among that work. The run's work is the
   host's, between the values the host had submitted before and after the
   time. *)
let counts_grouped_kernels () =
  let big = program "contiguous" in
  let compiled, vars = schedule big in
  let s = Engine.link ~devices ~bound:(bound (storage_of big)) compiled in
  let kernels = kernel_names compiled in
  let before = Rig.submitted host in
  let t, _, events = profiled (fun () -> Engine.time ~vars s [||]) in
  let after = Rig.submitted host in
  let works =
    List.filter_map
      (function
        | Rig.Profile.Work w
          when Rig.equal w.device host
               && Rig.Point.value w.point > before
               && Rig.Point.value w.point <= after ->
            let names = List.map String.trim (String.split_on_char ',' w.name) in
            if List.exists (fun n -> List.mem n kernels) names then
              Some (names, w.stop - w.start)
            else None
        | _ -> None)
      events
  in
  satisfies ~claim:"a submission of several kernels among the run's work"
    (list (pair (list string) int))
    (List.exists (fun (names, _) -> List.length names > 1))
    works;
  let ns = List.fold_left (fun ns (_, d) -> ns + d) 0 works in
  equal ~msg:"the time" (float 1e-12) (Float.of_int ns *. 1e-9) t

(* A run may submit a loop's steps once per trip, so a time refuses a
   schedule with a loop, before its run, whatever its trips: none, one or
   more. *)
let refuses_a_loop limit () =
  let s, c, _ = flag_loop "CPU" (limit, 2) in
  raises_match
    (Exn.invalid_arg ~sub:"Tolk_engine.time: a schedule with a loop")
    (fun () -> Engine.time s [||]);
  equal ~msg:"the carry, untouched" values (floats [| 0. |])
    (Run.values Float32 c)

(* A time is of work the call ran: positive, and within the host's times
   around the call. *)
let within_the_call name =
  let s, slots = timed name in
  let t0 = Rig_clock.now () in
  let t = Engine.time ~vars:n_bound s slots in
  let window = Float.of_int (Rig_clock.now () - t0) *. 1e-9 in
  greater float_exact ~than:0. t;
  at_most float_exact ~msg:"the call's window" ~than:window t

let leaves_the_profile name =
  let s, slots = timed name in
  let _, taken, _ = profiled (fun () -> Engine.time ~vars:n_bound s slots) in
  satisfies ~claim:"a profile still taken" bool Fun.id taken

let runs_once name =
  let s, slots = timed name in
  let runs = 5 in
  let (), _, events =
    profiled (fun () ->
        for _ = 1 to runs do
          ignore (Engine.time ~vars:n_bound s slots)
        done)
  in
  equal int runs (span_count "long_axpy" events)

(* A time's allocations and loads are the profile's Allocation and Load events,
   and a time that allocates nothing leaves the device's allocated bytes as they
   were, or fewer. *)
let time_allocates_nothing name =
  let s, slots = timed name in
  ignore (Engine.time ~vars:n_bound s slots);
  let devices, _ = timing_on name in
  Gc.full_major ();
  let before = Rig.allocated (devices name) in
  let (), allocations, loads =
    allocations_and_loads (fun () -> ignore (Engine.time ~vars:n_bound s slots))
  in
  equal int ~msg:"allocations" 0 allocations;
  equal int ~msg:"loads" 0 loads;
  at_most int ~than:before (Rig.allocated (devices name))

(* Slots and a linked program, timed, hold memory, and dropped, return it. *)
let returns_its_memory name =
  let devices, _ = timing_on name in
  let d = devices name in
  let before = settled d in
  let s, slots = timed name in
  ignore (Engine.time ~vars:n_bound s slots);
  greater int ~msg:"reachable" ~than:before (settled d);
  ignore (Sys.opaque_identity (s, slots));
  at_most int ~msg:"unreachable" ~than:before (settled d)

let prints_nothing name =
  let s, slots = timed name in
  ignore (output ());
  Setting.context
    [ B (Setting.debug, 2) ]
    (fun () -> ignore (Engine.time ~vars:n_bound s slots));
  expect (output ()) @@ __POS_OF__ {||}

(* [kernel] with its parameter 1 moved to the slot 3. *)
let skipping_a_slot () =
  let k = kernel () in
  let moved u =
    match Ops.arg u with
    | Ops.Param ({ slot = 1; _ } as p) when Ops.op u = Op.Param ->
        [ (u, Ops.replace u ~arg:(Param { p with slot = 3 })) ]
    | _ -> []
  in
  Ops.substitute ~calls:Skip ~pass:Fixed_point k
    (List.concat_map moved (Ops.toposort ~calls:Enter k))

(* The slots of the linked schedule of the program [name], which hold a buffer
   where its storage does, and which a run takes. *)
let slots_fit name =
  let s, vars, storage = linked (program name) in
  let fresh = Engine.slots s in
  let held slots = Array.to_list (Array.map Option.is_some slots) in
  equal (list bool) (held (slots storage)) (held fresh);
  Engine.run ~vars s fresh

(* A time with a scrub reads it before the run: the device's work in a
   profile around the time holds the scrub's read, which ends before the timed
   kernel starts, and a time without it holds none. *)
let reads_scrub name =
  let devices, _ = timing_on name in
  let d = devices name in
  if Option.is_none (Rig.cache_bytes d) then
    skip ~reason:"the driver states no cache bytes" ();
  let s, slots = timed name in
  let scrub = Engine.scrub s in
  let spans ?scrub () =
    let _, _, events =
      profiled (fun () -> Engine.time ~vars:n_bound ?scrub s slots)
    in
    let named prefix =
      List.filter_map
        (function
          | Rig.Profile.Work w
            when String.starts_with ~prefix w.name ->
              Some (w.start, w.stop)
          | _ -> None)
        events
    in
    (named "scrub", named "long_axpy")
  in
  let reads, timed = spans ~scrub () in
  equal int ~msg:"reads of the scrub" 1 (List.length reads);
  equal int ~msg:"timed runs" 1 (List.length timed);
  at_most int ~msg:"the read ends before the run starts"
    ~than:(fst (List.hd timed)) (snd (List.hd reads));
  let reads, _ = spans () in
  equal int ~msg:"reads without a scrub" 0 (List.length reads)

(* Footprint

   What a link of a recorded program makes on each device it names and the
   host, the host and the software device CPU:1, whose images' code, which
   [footprint] leaves out, counts in no budget. A first link, uncounted, makes
   whatever the process makes once. *)

let footprint_of_link (name, named) =
  let compiled, _ = schedule (program name) in
  let counted = Engine.footprint ~devices compiled in
  ignore (Sys.opaque_identity (Engine.link ~devices compiled));
  let on = List.map device named in
  (* Four rounds of collection, each returning what it collected to its
     device: a chain of finalisers frees its memory a round late. *)
  let allocated () =
    for _ = 1 to 4 do
      Gc.full_major ();
      List.iter Rig.free_cache on
    done;
    List.map Rig.allocated on
  in
  let before = allocated () in
  let s = Engine.link ~devices compiled in
  let after = allocated () in
  ignore (Sys.opaque_identity s);
  let by_name l =
    List.sort compare (List.map (fun (d, n) -> (Rig.name d, n)) l)
  in
  let made = by_name (List.combine on (List.map2 ( - ) after before)) in
  satisfies ~claim:"some bytes made" (list (pair string int))
    (List.exists (fun (_, n) -> n > 0))
    made;
  equal (list (pair string int)) made (by_name counted)

let footprint_makes_nothing () =
  let compiled, _ = schedule (program "copy") in
  let _, allocations, loads =
    allocations_and_loads (fun () -> Engine.footprint ~devices compiled)
  in
  equal int ~msg:"allocations" 0 allocations;
  equal int ~msg:"loads" 0 loads

let timing =
  let on f = cases "on" ~id:fst timed_on (fun (_, name) -> f name) in
  group "timing"
    [
      cases "footprint is what link makes on each device and the host"
        ~id:fst
        [
          ("add", [ "CPU" ]);
          ("copy", [ "CPU:1"; "CPU" ]);
          ("assign", [ "CPU" ]);
        ]
        footprint_of_link;
      test "footprint makes no memory and loads no image"
        footprint_makes_nothing;
      cases "run takes the slots of a linked schedule" ~id:Fun.id
        [ "add" ] slots_fit;
      test "link_call refuses a name the map does not hold" (fun () ->
          raises_match Exn.invalid_arg (fun () ->
              Engine.link_call ~devices
                (call_on "CPU:9" ~size:4 ~slots:3 (Lazy.force axpy))));
      test "a program whose buffers skip a slot links and runs on its slots"
        (fun () ->
          let prg =
            Codegen.to_program (skipping_a_slot ()) (Lazy.force renderer)
          in
          let s =
            Engine.link_call ~devices (call_on "CPU" ~size:4 ~slots:4 prg)
          in
          let slots = Engine.slots s in
          equal ~msg:"buffers by slot" (list bool) [ true; true; true; true ]
            (Array.to_list (Array.map Option.is_some slots));
          Engine.run ~vars:n_bound s slots);
      group "a profile taken around a time leaves its value"
        [ on time_under_profile ];
      group "a time is positive, within the call" [ on within_the_call ];
      test "a time counts a submission of several kernels"
        counts_grouped_kernels;
      cases "a time refuses a loop of any trips" ~id:string_of_int [ 0; 1; 2 ]
        (fun limit -> refuses_a_loop limit ());
      group "a time under a profile leaves the profile taken"
        [ on leaves_the_profile ];
      group "each time runs its program once" [ on runs_once ];
      group "a time allocates and loads nothing" [ on time_allocates_nothing ];
      group "slots and a linked program, dropped, return their memory"
        [ on returns_its_memory ];
      group "a time prints nothing at DEBUG=2" [ on prints_nothing ];
      group "a time with a scrub reads it before the run"
        [ on reads_scrub ];
      test "a time refuses an unbound variable" (fun () ->
          let s, slots = timed "CPU" in
          raises_match Exn.invalid_arg (fun () -> Engine.time s slots));
    ]

(* Host programs in blocks: a variable named after a block's bounds *)

(* A kernel that fills four floats with the variable [name], whose bounds are
   those a split of its loop would give its block's bounds. *)
let fill_with name d =
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let out = Shape.placeholder ~slot:0 [ 4 ] Float32 in
  let v =
    Ops.variable ~dtype:Int32 name (Dtype.Value.of_int 0) (Dtype.Value.of_int 4)
  in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"fill_with" ())
      [ Ops.end_ (Ops.store (Ops.index out [ i ]) (Ops.cast v Float32)) [ i ] ]
  in
  let y = Ops.new_buffer d 4 Float32 in
  (y, Ops.call kernel [ y ])

(* [fill_with name]'s kernel compiled with its loop whole, which the host
   splits. *)
let unoptimized f = Setting.context [ B (Setting.noopt, true) ] f

(* What a run of [fill_with name] on [d] writes with [name] bound to 3. *)
let filled d name =
  let y, call = fill_with name d in
  let compiled =
    unoptimized (fun () -> compile (Ops.v Op.Linear ~src:[ call ]))
  in
  let out = Run.buffer (devices d) Float32 (floats [| 0.; 0.; 0.; 0. |]) in
  let s = Engine.link ~devices ~bound:[ (y, out) ] compiled in
  Engine.run ~vars:[ (name, 3) ] s [||];
  Run.values Float32 out

let named_as_bounds =
  let case d name =
    test (Printf.sprintf "a variable named %s, run on %s" name d) (fun () ->
        equal values (floats [| 3.; 3.; 3.; 3. |]) (filled d name))
  in
  let splits name =
    test (Printf.sprintf "a kernel with a variable named %s splits" name)
      (fun () ->
        let _, call = fill_with name "CPU" in
        let prg =
          unoptimized (fun () ->
              Codegen.to_program (Ops.body call) (Lazy.force renderer))
        in
        match Ops.arg (Ops.nth prg 0) with
        | Ops.Kernel { split = Some _; _ } -> ()
        | _ -> failf "%s's kernel does not split" name)
  in
  group "a variable named as a block's bounds is a variable like any other"
    (List.map splits [ "block_lo"; "block_hi" ]
    @ List.concat_map
        (fun d -> List.map (case d) [ "n"; "block_lo"; "block_hi" ])
        [ "CPU"; "CPU:1" ])

(* Host programs in blocks: estimates past an int *)

(* Loops bounded by a loaded value *)

(* How a loop over [j] is bounded at row [i]: by the loaded [x], of int64
   clamped at 0, whose estimated operations count [j] up to 2^63 - 1 times on
   each [i], which fits no int; by the loaded [x] of int32 itself; or by
   [i + 1]. *)
type count = Clamped | Bare | Rows

type loop = {
  count : count;
  own : bool;  (** Whether row [i] loads [x[i]], or [x[0]]. *)
  sum : bool;  (** Whether [out[i]] sums [j^2], or is the last [j^2]. *)
  axis_type : Ops.Axis_type.t;  (** The loop's role. *)
}

let loop = { count = Clamped; own = true; sum = false; axis_type = Loop }
let x_dtype l = if l.count = Bare then Dtype.Int32 else Int64

(* [out[i]] over the trips [j] of [l] at [rows] rows [i], four unless given, on
   [d], [opts], if given, being the kernel's optimizations. *)
let counts_to_loaded ?(d = "CPU") ?opts ?(rows = 4) l =
  let x = Shape.placeholder ~slot:1 [ rows ] (x_dtype l)
  and out = Shape.placeholder ~slot:0 [ rows ] Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let count () =
    Ops.load (Ops.index x [ (if l.own then i else Ops.int 0) ]) []
  in
  let range dtype bound = Ops.range ~axis_type:l.axis_type ?dtype bound [ 1 ] in
  let j =
    match l.count with
    | Bare -> range (Some Int32) (Sym (count ()))
    | Rows -> range None (Sym Ops.O.(i + Ops.int 1))
    | Clamped ->
        let clamped = Ops.alu (count ()) Op.Max [ Ops.int ~dtype:Int64 0 ] in
        range None (Sym (Ops.cast clamped Weak_int))
  in
  let jf = Ops.cast j Float32 in
  let at = Ops.index out [ i ] in
  let st =
    if l.sum then Ops.store at (Ops.reduce Ops.O.(jf * jf) Op.Add [ j ])
    else Ops.end_ (Ops.store at Ops.O.(jf * jf)) [ j ]
  in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"counts_to_loaded" ?opts_to_apply:opts ())
      [ Ops.end_ st [ i ] ]
  in
  let y = Ops.new_buffer d rows Float32
  and xs = Ops.new_buffer d rows (x_dtype l) in
  (y, xs, Ops.call kernel [ y; xs ])

let loaded_counts = [| 3; 0; 1; 2 |]

let upcast_rows =
  [ Opt.Split { axis = 0; amount = 4; target = Upcast; top = false } ]

(* What a run of [counts_to_loaded] on [d] of [devices] writes. *)
let counted ?(devices = devices) ?(d = "CPU") ?opts l () =
  let y, xs, call = counts_to_loaded ~d ?opts l in
  let compiled = compile ~devices (Ops.v Op.Linear ~src:[ call ]) in
  let out = Run.buffer (devices d) Float32 (floats [| 0.; 0.; 0.; 0. |])
  and counts =
    Run.buffer (devices d) (x_dtype l)
      (Array.map (fun n -> `Int (Bigint.of_int n)) loaded_counts)
  in
  let s = Engine.link ~devices ~bound:[ (y, out); (xs, counts) ] compiled in
  Engine.run s [||];
  Run.values Float32 out

(* What [counted l] is: at each row, the last [j^2] or their sum, over the
   [n] trips [j < n]. *)
let counted_floats l =
  let trips i =
    match l.count with
    | Rows -> i + 1
    | Clamped | Bare -> loaded_counts.(if l.own then i else 0)
  in
  let value i =
    let n = max 0 (trips i) in
    if l.sum then (n - 1) * n * ((2 * n) - 1) / 6
    else if n = 0 then 0
    else (n - 1) * (n - 1)
  in
  floats (Array.init 4 (fun i -> Float.of_int (value i)))

(* A member of [rows] rows whose estimate counts the greatest trips of their
   type, beside others of more than two blocks of work and of little: each
   writes its values. *)
let launch_of_loaded_trips ?(rows = 4) machine_code count =
  let l = { loop with count; sum = true } in
  let y, xs, call = counts_to_loaded ~rows l in
  let of_rows a = Array.init rows (fun i -> a.(i mod 4)) in
  let counts =
    of_rows (Array.map (fun n -> `Int (Bigint.of_int n)) loaded_counts)
  in
  let loaded =
    {
      out = (y, Run.buffer host Float32 (floats (Array.make rows nan)));
      given = [ (xs, Run.buffer host (x_dtype l) counts) ];
      call;
      doubles = [||];
    }
  in
  let other row m seed = member (kind ~row m) ~seed in
  let others = [ other 2 400_000 1; other 2 3 2 ] in
  Engine.run (launched ~machine_code (loaded :: others)) [||];
  equal values
    (of_rows (counted_floats l))
    (Run.values Float32 (snd loaded.out));
  List.iter wrote others

let counted_name l =
  let row = if l.own then "each row's" else "the first row's" in
  let bound =
    match l.count with
    | Clamped -> row ^ " clamped count"
    | Bare -> row ^ " bare count"
    | Rows -> "its row"
  in
  Printf.sprintf "a %s %s bounded by %s"
    (if l.axis_type = Loop then "serial" else "weak")
    (if l.sum then "sum" else "loop")
    bound

(* [out[j] = j^2] for each [j < x[0]], a weak loop of no row, on [d]: the
   only loop of its kernel, its trips are no launch's count of threads or
   blocks. *)
let writes_loaded_trips ?(devices = devices) ?(d = "CPU") ~optimized () =
  let x = Shape.placeholder ~slot:1 [ 4 ] Int32
  and out = Shape.placeholder ~slot:0 [ 4 ] Float32 in
  let count = Ops.load (Ops.index x [ Ops.int 0 ]) [] in
  let j = Ops.range ~axis_type:Weak ~dtype:Int32 (Sym count) [ 0 ] in
  let jf = Ops.cast j Float32 in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"loaded_trips" ())
      [ Ops.end_ (Ops.store (Ops.index out [ j ]) Ops.O.(jf * jf)) [ j ] ]
  in
  let y = Ops.new_buffer d 4 Float32 and xs = Ops.new_buffer d 4 Int32 in
  let run () =
    compile ~devices (Ops.v Op.Linear ~src:[ Ops.call kernel [ y; xs ] ])
  in
  let compiled = if optimized then run () else unoptimized run in
  let out = Run.buffer (devices d) Float32 (floats [| 0.; 0.; 0.; 0. |])
  and counts =
    Run.buffer (devices d) Int32
      (Array.map (fun n -> `Int (Bigint.of_int n)) loaded_counts)
  in
  let s = Engine.link ~devices ~bound:[ (y, out); (xs, counts) ] compiled in
  Engine.run s [||];
  equal values (floats [| 0.; 1.; 4.; 0. |]) (Run.values Float32 out)

(* At each of four rows [i], a loop writes [i * 10 + k] at [out[i]] for each
   [k < 2], then the sum of [j] over [j < x[i]] is added to it: the sum's loop,
   of a loaded bound, is ordered after the first loop. *)
let follows_a_loop ?(devices = devices) ?(d = "CPU") () =
  let x = Shape.placeholder ~slot:1 [ 4 ] Int32
  and out = Shape.placeholder ~slot:0 [ 4 ] Int32 in
  let i = Ops.range ~axis_type:Weak (Int 4) [ 0 ] in
  let k = Ops.range ~axis_type:Loop ~dtype:Int32 (Int 2) [ 1 ] in
  let at = Ops.index out [ i ] in
  let first =
    let row = Ops.O.(Ops.cast i Int32 * Ops.int ~dtype:Int32 10) in
    Ops.end_ (Ops.store at Ops.O.(row + k)) [ k ]
  in
  let count = Ops.load (Ops.index x [ i ]) [] in
  let j = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym count) [ 2 ] in
  let at' = Ops.index (Ops.after out [ first ]) [ i ] in
  let second =
    Ops.store at' Ops.O.(Ops.load at' [] + Ops.reduce j Op.Add [ j ])
  in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"follows_a_loop" ())
      [ Ops.end_ second [ i ] ]
  in
  let y = Ops.new_buffer d 4 Int32 and xs = Ops.new_buffer d 4 Int32 in
  let compiled =
    compile ~devices (Ops.v Op.Linear ~src:[ Ops.call kernel [ y; xs ] ])
  in
  let ints a = Array.map (fun n -> `Int (Bigint.of_int n)) a in
  let out = Run.buffer (devices d) Int32 (ints [| 0; 0; 0; 0 |])
  and counts = Run.buffer (devices d) Int32 (ints loaded_counts) in
  let s = Engine.link ~devices ~bound:[ (y, out); (xs, counts) ] compiled in
  Engine.run s [||];
  let sum n = n * (n - 1) / 2 in
  equal values
    (ints (Array.mapi (fun i n -> (i * 10) + 1 + sum n) loaded_counts))
    (Run.values Int32 out)

(* [out[i]] the sum of [a[j * 64 + i] * b[j]] over [j < x[i]], for 64 rows
   [i] and at most 4 trips, a product of two operands summed over a loop
   bounded by a load, which the heuristic optimizes on [d]. [a] runs along
   the rows, which a streamed product would upcast. *)
let sums_loaded_products ?(devices = devices) ?(d = "CPU") () =
  let rows = 64 in
  let x = Shape.placeholder ~slot:1 [ rows ] Int32
  and a = Shape.placeholder ~slot:2 [ 4 * rows ] Float32
  and b = Shape.placeholder ~slot:3 [ 4 ] Float32
  and out = Shape.placeholder ~slot:0 [ rows ] Float32 in
  let i = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
  let count = Ops.load (Ops.index x [ i ]) [] in
  let j = Ops.range ~axis_type:Weak (Sym (Ops.cast count Weak_int)) [ 1 ] in
  let ai = Ops.load (Ops.index a [ Ops.O.((j * Ops.int rows) + i) ]) []
  and bj = Ops.load (Ops.index b [ j ]) [] in
  let sum = Ops.reduce Ops.O.(ai * bj) Op.Add [ j ] in
  let kernel =
    Ops.sink
      ~kernel:(Ops.kernel_info ~name:"sums_loaded_products" ())
      [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]
  in
  let buffer n dt = Ops.new_buffer d n dt in
  let y = buffer rows Float32 and xs = buffer rows Int32 in
  let az = buffer (4 * rows) Float32 and bz = buffer 4 Float32 in
  let compiled =
    compile ~devices
      (Ops.v Op.Linear ~src:[ Ops.call kernel [ y; xs; az; bz ] ])
  in
  let counts = Array.init rows (fun i -> i mod 5)
  and av = Array.init (4 * rows) Float.of_int
  and bv = Array.init 4 (fun j -> Float.of_int (j + 1)) in
  let run_buffer dt vs = Run.buffer (devices d) dt vs in
  let out = run_buffer Float32 (floats (Array.make rows 0.)) in
  let ints = Array.map (fun n -> `Int (Bigint.of_int n)) in
  let bound =
    [
      (y, out);
      (xs, run_buffer Int32 (ints counts));
      (az, run_buffer Float32 (floats av));
      (bz, run_buffer Float32 (floats bv));
    ]
  in
  let s = Engine.link ~devices ~bound compiled in
  Engine.run s [||];
  let expected i =
    let total = ref 0. in
    for j = 0 to counts.(i) - 1 do
      total := !total +. (av.((j * rows) + i) *. bv.(j))
    done;
    !total
  in
  equal values (floats (Array.init rows expected)) (Run.values Float32 out)

(* Loops bounded by a loaded value or by their row, unoptimized, as the
   heuristic optimizes them, and with their rows upcast: a loop has one count
   of trips, so rows whose counts differ cannot be one thread's lanes, and
   their upcast is refused. *)
let loaded_bounds ?(devices = devices) ?(d = "CPU") () =
  let one l how =
    let name = counted_name l ^ ", " ^ how in
    let counted ?opts () = counted ~devices ~d ?opts l () in
    match how with
    | "unoptimized" ->
        test name (fun () ->
            equal values (counted_floats l) (unoptimized counted))
    | "optimized" ->
        test name (fun () -> equal values (counted_floats l) (counted ()))
    | _ when l.own || l.count = Rows ->
        test (name ^ ", refused") (fun () ->
            raises
              (Invalid_argument "r0 takes no lanes: a loop's bound reads it")
              (fun () -> counted ~opts:upcast_rows ()))
    | _ ->
        test name (fun () ->
            equal values (counted_floats l) (counted ~opts:upcast_rows ()))
  in
  (* A loop whose trips store at one row in turn is serial; the trips of a
     sum meet only in it, so its loop may be weak. *)
  let loops =
    List.concat_map
      (fun (count, own, sum) ->
        let l = { count; own; sum; axis_type = Ops.Axis_type.Loop } in
        if sum then [ l; { l with axis_type = Weak } ] else [ l ])
      [
        (Clamped, true, false);
        (Clamped, false, false);
        (Bare, true, false);
        (Bare, false, false);
        (Clamped, true, true);
        (Bare, false, true);
        (Rows, true, false);
        (Rows, true, true);
      ]
  in
  List.concat_map
    (fun l -> List.map (one l) [ "unoptimized"; "optimized"; "upcast" ])
    loops
  @ List.map
      (fun optimized ->
        test
          ("a weak loop of no row bounded by a loaded count, "
          ^ if optimized then "optimized" else "unoptimized")
          (writes_loaded_trips ~devices ~d ~optimized))
      [ false; true ]
  @ [
      test "a loop bounded by a loaded count follows a loop"
        (follows_a_loop ~devices ~d);
      test "a sum of products over a loop bounded by a loaded count"
        (sums_loaded_products ~devices ~d);
    ]

let launches_of_loaded_trips =
  let id = function Bare -> "int32" | Clamped -> "int64" | Rows -> "row's" in
  let counts name machine_code =
    cases name ~id [ Bare; Clamped ] (launch_of_loaded_trips machine_code)
  in
  (* A row counts as a block's operations. *)
  let rows = ((1 lsl 32) / Blocks.block_work) + 5 in
  [
    counts "a launch holds a loop bounded by a loaded count" false;
    counts "a launch holds a loop bounded by a loaded count, in instructions"
      true;
    test "a launch of more operations than 32 bits hold" (fun () ->
        launch_of_loaded_trips ~rows false Clamped);
    test "a launch of more operations than 32 bits hold, in instructions"
      (fun () -> launch_of_loaded_trips ~rows true Clamped);
  ]

let estimates_past_an_int =
  group "a kernel whose estimates fit no int"
    [
      test "splits and runs" (fun () ->
          equal values (counted_floats loop) (unoptimized (counted loop)));
      test "splits and runs, its loop bounded by a value loaded outside it"
        (fun () ->
          let l = { loop with own = false } in
          equal values (counted_floats l) (unoptimized (counted l)));
      test "prints a timed line at DEBUG=2" (fun () ->
          ignore (output ());
          let written =
            Setting.context
              [ B (Setting.debug, 2) ]
              (fun () -> unoptimized (counted loop))
          in
          equal values (counted_floats loop) written;
          match reported () with
          | [ words ] -> mem string ~msg:"timed" "GFLOPS" words
          | lines -> failf "%d lines, not one" (List.length lines));
    ]

(* The minor words a run of one kernel on [d] of [devices] allocates on the
   calling domain, the run before it having linked and loaded everything. *)
let run_words ?(devices = devices) d () =
  let y, filled = fill d 7. in
  let compiled = compile ~devices (Ops.v Op.Linear ~src:[ filled ]) in
  let s =
    Engine.link ~devices
      ~bound:[ (y, Run.buffer (devices d) Float32 a) ]
      compiled
  in
  Engine.run s [||];
  let before = Gc.minor_words () in
  Engine.run s [||];
  let words = Gc.minor_words () -. before in
  Float.to_int words

let words =
  group "words"
    [
      test "a run of one kernel on the host allocates at most 400 minor words"
        (fun () -> at_most int ~than:400 (run_words "CPU" ()));
    ]

(* Loops of lanes

   A loop of lanes runs a call's body, a lane's step, over each lane's rows
   until the lane's own flag stops it, or its trips run out, apart from the
   other lanes: one kernel, a thread a lane. *)

let lane_table = 16

(* A lane's step on [d] over rows [width] wide: [s = W x], a product by the
   shared [width] by [width] matrix [W], then [x = x / 2 + s / 10 +
   tab[c mod 16] + k / 1000], a gather from the shared [tab], [c = c + 1],
   and the flag [f = c < lim]. Its parameters are the lane's [x], [c], [f]
   and [lim], the shared [W] and [tab], and the scalar [k]. *)
let lane_step d width =
  let p slot n dt = Shape.param ~shape:[ Int n ] ~device:d slot dt in
  let x = p 0 width Float32 and c = p 1 1 Float32 and f = p 2 1 Bool in
  let lim = p 3 1 Float32 and tab = p 5 lane_table Float32 in
  let square : Ops.sint list = [ Int width; Int width ] in
  let w = Shape.reshape (p 4 (width * width) Float32) square in
  let k = Ops.cast (Shape.param ~addrspace:Alu 6 Int32) Float32 in
  let xs = Shape.expand (Shape.reshape x [ Int 1; Int width ]) square in
  let s = Shape.reshape (Shape.rop Ops.O.(w * xs) Op.Add [ 1 ]) [ Int width ] in
  let at = Ops.cast Ops.O.(Ops.cast c Int32 % int lane_table) Weak_int in
  let g = Ops.O.(Ops.index tab [ at ] + (k * float 1e-3)) in
  let c' = Ops.O.(c + float 1.) in
  Ops.sink
    [
      Ops.store x
        Ops.O.(
          (x * float 0.5) + (s * float 0.1) + Shape.expand g [ Int width ]);
      Ops.store c c';
      Ops.store f Ops.O.(c' < lim);
    ]

(* The blocks each host kernel of the compiled schedule [linear] runs in. *)
let kernel_blocks linear =
  List.filter_map
    (fun c ->
      if Ops.op c = Op.Call && Ops.op (Ops.body c) = Op.Program then
        Some (launch_blocks (Ops.body c))
      else None)
    (Ops.src linear)

(* The schedule of [sink] on [d], [first] of it, linked over [given], each
   buffer holding its values and bound where [first] maps it, and run once:
   the schedule, the blocks of its kernels, and each of the first [n]
   buffers' values after the run. *)
let run_lanes ~devices d ?(first = fun l -> (Fun.id, l)) sink given n =
  let linear, vars = Realized.create_linear_with_vars ~cores:Cores.host sink in
  let bound, linear = first linear in
  let given =
    List.map (fun (b, dt, vs) -> (b, dt, Run.buffer (devices d) dt vs)) given
  in
  let compiled = compile ~devices linear in
  let s =
    Engine.link ~devices
      ~bound:(List.map (fun (b, _, r) -> (bound b, r)) given)
      compiled
  in
  Engine.run ~vars s [||];
  ( linear,
    kernel_blocks compiled,
    List.filteri (fun i _ -> i < n)
      (List.map (fun (_, dt, r) -> Run.values dt r) given) )

(* Row [l] of [b], [n] rows of [k]. *)
let lane_row n l b k =
  Shape.reshape
    (Shape.shrink (Shape.reshape b [ Int n; Int k ])
       [ Some (Sym l, Sym Ops.O.(l + int 1)); None ])
    [ Int k ]

(* The loop of lanes over the weak range [l] of [n] lanes, or over [ranges
   l], of at most [max] trips [t] around a call of [step] on [args l t],
   whose [flag]th argument is each lane's flag. *)
let lanes_loop ?(ranges = fun l -> [ l ]) ~n ~max ~flag step args =
  let l = Ops.range ~axis_type:Weak (Int n) [ 200 ] in
  let t = Ops.range ~axis_type:Loop (Int max) [ 201 ] in
  let args = args l t in
  Ops.end_
    (Ops.backedge (Ops.call ~precompile:true step args) ~loop:t
       ~cond:(List.nth args flag))
    (ranges l)

(* The loop of [n] lanes of at most [max] trips on [d] around [step], over
   rows of buffers [rows], each (elements a lane, type, values at lane [i]),
   the [flag]th of them each lane's flag, then the buffers [shared], each
   (elements, type, values), passed whole, and the scalars [scalars l t] at
   the lane [l] and trip [t]: the loop is one call, and each lane's rows
   after a run but its flag are those of the lane's own loop, over storage
   of that lane alone, whose flag is storage of the loop's ({!flag_from}).
   Is the blocks of its kernels and the rows. *)
let lanes_agree ?(devices = devices) ?(shared = []) ?(scalars = fun _ _ -> [])
    d ~n ~max ~flag ~rows step =
  let given lanes =
    let count = List.length lanes in
    List.map
      (fun (k, dt, vs) ->
        (Ops.new_buffer d (count * k) dt, dt, Array.concat (List.map vs lanes)))
      rows
  in
  let whole () =
    List.map (fun (k, dt, vs) -> (Ops.new_buffer d k dt, dt, vs)) shared
  in
  let bufs = List.map (fun (b, _, _) -> b) in
  let outs given e =
    Ops.sink (List.map (fun (b, _, _) -> Ops.after b [ e ]) given)
  in
  let all = given (List.init n Fun.id) and common = whole () in
  let e =
    lanes_loop ~n ~max ~flag step (fun l t ->
        List.map2 (fun b (k, _, _) -> lane_row n l b k) (bufs all) rows
        @ bufs common @ scalars l t)
  in
  let linear, blocks, got =
    run_lanes ~devices d (outs all e) (all @ common) (List.length rows)
  in
  (match Ops.src linear with
  | [ c ] -> equal ~msg:"one call" bool true (Ops.op c = Op.Call)
  | entries -> failf "%d entries, not one call" (List.length entries));
  let lane i =
    let one = given [ i ] and common = whole () in
    let f = List.nth (bufs one) flag in
    let r = Ops.range ~axis_type:Loop (Int max) [ 100 ] in
    let e =
      Ops.backedge
        (Ops.call ~precompile:true step
           (bufs one @ bufs common @ scalars (Ops.int i) r))
        ~loop:r ~cond:f
    in
    let first linear =
      let init, linear = flag_from d f linear in
      ((fun b -> if b == f then init else b), linear)
    in
    let _, _, got =
      run_lanes ~devices d ~first (outs one e) (one @ common)
        (List.length rows)
    in
    got
  in
  let each = List.init n lane in
  List.iteri
    (fun j got ->
      if j <> flag then
        equal values
          ~msg:(Printf.sprintf "row %d" j)
          (Array.concat (List.map (fun r -> List.nth r j) each))
          got)
    got;
  (blocks, got)

(* The rows of a counter, a flag and a limit, as {!lane_counter} steps
   them, of lanes whose limits are [lims]: each lane's flag starts as
   [0 < lim]. *)
let counter_rows lims =
  [
    (1, Dtype.Float32, fun _ -> floats [| 0. |]);
    (1, Bool, fun i -> [| `Bool (0. < lims.(i)) |]);
    (1, Float32, fun i -> floats [| lims.(i) |]);
  ]

(* A loop of lanes of at most [max] trips on [d] around [lane_step d
   width], its lanes' limits [lims] and its scalar [k] [2 l + t] at the lane
   [l] and trip [t]: each lane runs as its own loop, its counter its trips,
   its flag whether its counter is below its limit. Is the blocks of its
   kernels. *)
let runs_apart ?devices d ~width ~max lims =
  let tenths m i = Float.of_int (i * m mod 10) /. 10. in
  let blocks, got =
    lanes_agree ?devices d ~n:(Array.length lims) ~max ~flag:2
      ~rows:
        ((width, Dtype.Float32, fun l ->
           floats (Array.init width (fun j -> tenths 7 ((l * width) + j))))
        :: counter_rows lims)
      ~shared:
        [
          ( width * width,
            Float32,
            floats
              (Array.init (width * width) (fun i ->
                   (Float.of_int (i * 13 mod 17) /. 17.) -. 0.5)) );
          (lane_table, Float32, floats (Array.init lane_table (tenths 1)));
        ]
      ~scalars:(fun l t -> [ Ops.O.((l * int 2) + t) ])
      (lane_step d width)
  in
  let trips =
    Array.map (fun l -> Float.max 0. (Float.min l (Float.of_int max))) lims
  in
  equal values ~msg:"trips" (floats trips) (List.nth got 1);
  equal values ~msg:"flags"
    (Array.mapi (fun i c -> `Bool (c < lims.(i))) trips)
    (List.nth got 2);
  blocks

(* Lanes whose limits run them 0 to 8 trips, past a workgroup's 128 threads,
   over rows 4 wide. *)
let runs_lanes_apart ?devices d () =
  ignore
    (runs_apart ?devices d ~width:4 ~max:8
       (Array.init 130 (fun i -> Float.of_int (i mod 11))))

(* Lanes over rows 64 wide, whose product by [W] keeps its loop in the lane,
   on the host in 3 blocks or more. *)
let multiplies_rows ?devices d () =
  let blocks =
    runs_apart ?devices d ~width:64 ~max:8
      (Array.init 40 (fun i -> Float.of_int (i mod 11)))
  in
  if d = "CPU" then
    match blocks with
    | [ b ] -> at_least int ~msg:"host blocks" ~than:3 b
    | bs -> failf "%d kernels, not one" (List.length bs)

(* One lane, whose limit runs it [lim] trips, of at most [max]. *)
let runs_one_lane ?devices d (lim, max) =
  ignore (runs_apart ?devices d ~width:4 ~max [| lim |])

(* Lanes of at most 2^31 + 5 trips, which their limits stop first: the
   count of trips is wider than 32 bits. *)
let counts_past_int32 () =
  ignore
    (runs_apart "CPU" ~width:4 ~max:((1 lsl 31) + 5)
       (Array.init 8 (fun i -> Float.of_int (i mod 5))))

(* A loop of 40 lanes on [d] of at most 8 trips, lane [i] running [i mod 11],
   around [step], whose parameters are, in order, each lane's rows of the
   buffers [rows] gives, as (elements a lane, type, values), its counter,
   flag and limit, which it steps as {!lane_counter} does, and [also bufs l]
   at the lane [l] of the rows' buffers [bufs]: the schedule, the rows'
   values after a run, the lanes' limits and the bound of their trips. *)
let lane_rows ?(devices = devices) ?(also = fun _ _ -> []) d step rows =
  let n = 40 and max = 8 in
  let lims = Array.init n (fun i -> Float.of_int (i mod 11)) in
  let given =
    List.map (fun (k, dt, vs) -> (Ops.new_buffer d (n * k) dt, dt, vs)) rows
    @ List.map
        (fun (k, dt, vs) ->
          (Ops.new_buffer d (n * k) dt, dt, Array.concat (List.init n vs)))
        (counter_rows lims)
  in
  let ks = List.map (fun (k, _, _) -> k) rows @ [ 1; 1; 1 ] in
  let bufs = List.map (fun (b, _, _) -> b) given in
  let e =
    lanes_loop ~n ~max ~flag:(List.length rows + 1) step (fun l _ ->
        List.map2 (fun b k -> lane_row n l b k) bufs ks
        @ also (List.filteri (fun i _ -> i < List.length rows) bufs) l)
  in
  let linear, _, got =
    run_lanes ~devices d
      (Ops.sink (List.map (fun b -> Ops.after b [ e ]) bufs))
      given (List.length rows)
  in
  (linear, got, lims, max)

(* The parameters of a step on [d] after its rows of [ks] elements: its
   counter, flag and limit, and the stores that step them. *)
let lane_counter d ks =
  let p slot n dt = Shape.param ~shape:[ Int n ] ~device:d slot dt in
  let at = List.length ks in
  let c = p at 1 Float32 and f = p (at + 1) 1 Bool in
  let lim = p (at + 2) 1 Float32 in
  let c' = Ops.O.(c + float 1.) in
  [ Ops.store c c'; Ops.store f Ops.O.(c' < lim) ]

(* The trips of the lane [i] of {!lane_rows}'s [lims], of at most [max]. *)
let trips_of lims max i = Int.min max (Float.to_int lims.(i))

(* A step that halves its row [y] and stores [x = sum y], listed in [order]:
   each trip's [x] sums the [y] the trip starts from, whatever the order. *)
let orders_carries ?devices d order =
  let p slot n dt = Shape.param ~shape:[ Int n ] ~device:d slot dt in
  let y = p 0 4 Float32 and x = p 1 1 Float32 in
  let stores =
    [
      Ops.store y Ops.O.(y * float 0.5);
      Ops.store x (Shape.reshape (Shape.rop y Op.Add [ 0 ]) [ Int 1 ]);
    ]
  in
  let stores = if order = "x last" then stores else List.rev stores in
  let step = Ops.sink (stores @ lane_counter d [ 4; 1 ]) in
  let y0 i = Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1)) in
  let linear, got, lims, max =
    lane_rows ?devices d step
      [
        (4, Dtype.Float32, floats (Array.concat (List.init 40 y0)));
        (1, Float32, floats (Array.make 40 (-1.)));
      ]
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear));
  let trips = trips_of lims max in
  let halved i = Float.pow 0.5 (Float.of_int (trips i)) in
  equal values ~msg:"y"
    (floats
       (Array.concat
          (List.init 40 (fun i -> Array.map (fun v -> v *. halved i) (y0 i)))))
    (List.nth got 0);
  equal values ~msg:"x"
    (floats
       (Array.init 40 (fun i ->
            if trips i = 0 then -1.
            else Array.fold_left ( +. ) 0. (y0 i) *. 2. *. halved i)))
    (List.nth got 1)

(* A step that passes its row twice, writing [x = 2 x + 1] through the first
   and storing the second, [y], into [o]: the second reads the row as each
   trip starts, as a call's arguments read the states its call starts
   from. *)
let reads_a_row_twice ?devices d () =
  let p slot n dt = Shape.param ~shape:[ Int n ] ~device:d slot dt in
  let x = p 0 2 Float32 and o = p 1 2 Float32 and y = p 5 2 Float32 in
  let step =
    Ops.sink
      ([ Ops.store x Ops.O.((x * float 2.) + float 1.); Ops.store o y ]
      @ lane_counter d [ 2; 2 ])
  in
  let x0 = Array.init 80 Float.of_int in
  let _, got, lims, max =
    lane_rows ?devices d step
      ~also:(fun bufs l -> [ lane_row 40 l (List.hd bufs) 2 ])
      [
        (2, Dtype.Float32, floats x0);
        (2, Float32, floats (Array.make 80 (-1.)));
      ]
  in
  let trips i = trips_of lims max (i / 2) in
  let rec stepped k v =
    if k = 0 then v else stepped (k - 1) ((2. *. v) +. 1.)
  in
  equal values ~msg:"x"
    (floats (Array.mapi (fun i v -> stepped (trips i) v) x0))
    (List.nth got 0);
  equal values ~msg:"o"
    (floats
       (Array.mapi
          (fun i v -> if trips i = 0 then -1. else stepped (trips i - 1) v)
          x0))
    (List.nth got 1)

(* A step on [d] that doubles its row [x] of [width], then reverses the
   doubled row in place, and steps its counter: the reversal reads the
   elements it overwrites. *)
let reversing_step d width =
  let x = Shape.param ~shape:[ Int width ] ~device:d 0 Float32 in
  let doubled = Ops.store x Ops.O.(x * float 2.) in
  Ops.sink
    (doubled
    :: Ops.store x (Shape.flip (Ops.after x [ doubled ]) [ 0 ])
    :: lane_counter d [ width ])

(* The {!reversing_step} reads a copy of the elements it overwrites, each
   lane's own. *)
let reverses_in_place ?devices d () =
  let x0 i = Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1)) in
  let linear, got, lims, max =
    lane_rows ?devices d (reversing_step d 4)
      [ (4, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear));
  let rec stepped k v =
    if k = 0 then v
    else
      stepped (k - 1)
        (Array.of_list (List.rev_map (fun x -> 2. *. x) (Array.to_list v)))
  in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> stepped (trips_of lims max i) (x0 i)))))
    (List.nth got 0)

(* A step that doubles its row, then stores at the trip's place the doubled
   row's next element: the store reads what the trip wrote, at an index the
   trip's count gives, and stages its one value in a register. *)
let writes_at_its_trip ?devices d () =
  let p slot k dt = Shape.param ~shape:[ Int k ] ~device:d slot dt in
  let x = p 0 8 Float32 and f = p 1 1 Bool in
  let k = Ops.cast (Shape.param ~addrspace:Alu 2 Int32) Weak_int in
  let at v o =
    let o = Ops.O.(k + int o) in
    Shape.shrink v [ Some (Sym o, Sym Ops.O.(o + int 1)) ]
  in
  let doubled = Ops.store x Ops.O.(x * float 2.) in
  let step =
    Ops.sink
      [
        doubled;
        Ops.store (at x 0) (at (Ops.after x [ doubled ]) 1);
        Ops.store f
          (Shape.reshape Ops.O.(Ops.cast k Float32 < float 3.) [ Int 1 ]);
      ]
  in
  ignore
    (lanes_agree ?devices d ~n:4 ~max:4 ~flag:1
       ~rows:
         [
           ( 8,
             Dtype.Float32,
             fun i ->
               floats (Array.init 8 (fun j -> Float.of_int ((8 * i) + j))) );
           (1, Bool, fun _ -> [| `Bool true |]);
         ]
       ~scalars:(fun _ t -> [ t ])
       step)

(* A step that doubles its row into scratch storage of its own, then stores
   the scratch reversed, plus one, into its row: each lane's scratch is its
   own, in its registers, and the kernel takes no buffer for it. *)
let keeps_scratch_apart ?devices d () =
  let x = Shape.param ~shape:[ Int 4 ] ~device:d 0 Float32 in
  let tmp = Shape.alloc ~device:d [ Int 4 ] Float32 in
  let doubled = Ops.after tmp [ Ops.store tmp Ops.O.(x * float 2.) ] in
  let step =
    Ops.sink
      (Ops.store x Ops.O.(Shape.flip doubled [ 0 ] + float 1.)
      :: lane_counter d [ 4 ])
  in
  let x0 i = Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1)) in
  let linear, got, lims, max =
    lane_rows ?devices d step
      [ (4, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  (match Ops.src linear with
  | [ c ] -> equal int ~msg:"buffers" 4 (List.length (Ops.src_without_body c))
  | entries -> failf "%d entries, not one call" (List.length entries));
  let rec stepped k v =
    if k = 0 then v
    else stepped (k - 1) (Array.init 4 (fun j -> (2. *. v.(3 - j)) +. 1.))
  in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> stepped (trips_of lims max i) (x0 i)))))
    (List.nth got 0)

(* A step that zeroes scratch storage of its own, a store that reads no
   carry, adds its row to it and stores the sum, plus one, into its row:
   each trip zeroes the scratch again, so the row steps by one. *)
let zeroes_scratch_each_trip ?devices d () =
  let x = Shape.param ~shape:[ Int 4 ] ~device:d 0 Float32 in
  let tmp = Shape.alloc ~device:d [ Int 4 ] Float32 in
  let zeros = Shape.expand (Shape.reshape (Ops.float 0.) [ Int 1 ]) [ Int 4 ] in
  let zeroed = Ops.after tmp [ Ops.store tmp zeros ] in
  let summed = Ops.after tmp [ Ops.store tmp Ops.O.(zeroed + x) ] in
  let step =
    Ops.sink (Ops.store x Ops.O.(summed + float 1.) :: lane_counter d [ 4 ])
  in
  let x0 i = Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1)) in
  let _, got, lims, max =
    lane_rows ?devices d step
      [ (4, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  let stepped i = Float.of_int (trips_of lims max i) in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> Array.map (fun v -> v +. stepped i) (x0 i)))))
    (List.nth got 0)

(* A step that lists its row's last state through a view of it, not by its
   store: the carry takes that state. *)
let lists_its_end_through_a_view ?devices d () =
  let x = Shape.param ~shape:[ Int 4 ] ~device:d 0 Float32 in
  let halved = Ops.after x [ Ops.store x Ops.O.(x * float 0.5) ] in
  let step =
    Ops.sink (Shape.reshape halved [ Int 2; Int 2 ] :: lane_counter d [ 4 ])
  in
  let x0 i = Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1)) in
  let linear, got, lims, max =
    lane_rows ?devices d step
      [ (4, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear));
  let halved i = Float.pow 0.5 (Float.of_int (trips_of lims max i)) in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> Array.map (fun v -> v *. halved i) (x0 i)))))
    (List.nth got 0)

(* A step that halves its row through a call of a step of tensors of its
   own, compiled on its own outside a loop of lanes: the call inlines with
   the step. *)
let inlines_a_nested_call ?devices d () =
  let p slot dt = Shape.param ~shape:[ Int 4 ] ~device:d slot dt in
  let halve =
    let y = p 0 Float32 in
    Ops.sink [ Ops.store y Ops.O.(y * float 0.5) ]
  in
  let x = p 0 Float32 in
  let step =
    Ops.sink
      (Ops.after x [ Ops.call ~precompile:true halve [ x ] ]
      :: lane_counter d [ 4 ])
  in
  let lims = Array.init 40 (fun i -> Float.of_int (i mod 11)) in
  ignore
    (lanes_agree ?devices d ~n:40 ~max:8 ~flag:2
       ~rows:
         ((4, Dtype.Float32, fun i ->
            floats (Array.init 4 (fun j -> Float.of_int ((4 * i) + j + 1))))
         :: counter_rows lims)
       step)

(* Steps that name states

   A step is drawn as its writes, in order, each over the last state of the row
   [x], the row [y] or the step's own storage [t], and reading one state made
   before it or two, by number: [x] and [y] as the trip starts, then what each
   write leaves. The write [k] stores [flip a - b + k], over int32, where [a]
   and [b] are the states it reads, or [a] itself where it reads no other. The
   step lists the last states of [x] and [y] that it does not read. *)

type place = X | Y | T

let state_width = 3

(* [run ~x ~y ~t write into a b k] over [writes]: the last states of [x] and
   [y], by what [write over a b k], the write [k] over the state [over],
   leaves. *)
let run_writes ~x ~y ~t write writes =
  let last = [| x; y; t |] and states = ref [ x; y ] in
  let slot = function X -> 0 | Y -> 1 | T -> 2 in
  List.iteri
    (fun k (into, a, b) ->
      let state = List.nth !states in
      let s = write last.(slot into) (state a) (Option.map state b) k in
      last.(slot into) <- s;
      states := !states @ [ s ])
    writes;
  (last.(0), last.(1))

let write_states d writes =
  let row slot =
    Shape.param ~shape:[ Int state_width ] ~device:d slot Dtype.Int32
  in
  let x = row 0 and y = row 1 in
  let t = Shape.alloc ~device:d [ Int state_width ] Int32 in
  let write over a b k =
    let value =
      match b with
      | None -> a
      | Some b -> Ops.O.(Shape.flip a [ 0 ] - b + int k)
    in
    Ops.after over [ Ops.store over value ]
  in
  let x', y' = run_writes ~x ~y ~t write writes in
  let read_by s s' = s != s' && Ops.reaches ~calls:Skip s' s in
  let listed s = Ops.op s = Op.After && not (read_by s x' || read_by s y') in
  Ops.sink
    (List.filter listed [ x'; y' ] @ lane_counter d [ state_width; state_width ])

(* The states that [writes] read once a write is over them, each by its number
   and its place. *)
let reads_of_the_past writes =
  let made = X :: Y :: List.map (fun (into, _, _) -> into) writes in
  let past k s =
    let place = List.nth made s in
    let over = List.filteri (fun j _ -> s < j && j < k + 2) made in
    if List.mem place over then Some (s, place) else None
  in
  let reads k (_, a, b) = List.filter_map (past k) (a :: Option.to_list b) in
  List.concat (List.mapi reads writes)

let names_states ?devices d writes =
  let past = reads_of_the_past writes in
  cover "a carry's middle state"
    (List.exists (fun (s, p) -> s > 1 && p <> T) past);
  cover "a state of the step's own storage"
    (List.exists (fun (_, p) -> p = T) past);
  let x0 i = Array.init state_width (fun j -> (5 * i) + (j * j)) in
  let y0 i = Array.init state_width (fun j -> (3 * j) - i) in
  let int32s v = Array.map (fun i -> `Int (Bigint.of_int i)) v in
  let row v =
    (state_width, Dtype.Int32, int32s (Array.concat (List.init 40 v)))
  in
  let _, got, lims, max =
    lane_rows ?devices d (write_states d writes) [ row x0; row y0 ]
  in
  let write _ a b k =
    match b with
    | None -> Array.copy a
    | Some b ->
        Array.init state_width (fun j -> a.(state_width - 1 - j) - b.(j) + k)
  in
  let rec stepped n (x, y) =
    if n = 0 then (x, y)
    else stepped (n - 1) (run_writes ~x ~y ~t:[||] write writes)
  in
  let want =
    List.init 40 (fun i -> stepped (trips_of lims max i) (x0 i, y0 i))
  in
  let all f = int32s (Array.concat (List.map f want)) in
  equal values ~msg:"x" (all fst) (List.nth got 0);
  equal values ~msg:"y" (all snd) (List.nth got 1)

(* Three reads in four are of a state written over, where there is one. *)
let writes =
  let open Gen in
  let read made =
    let numbered = List.mapi (fun s p -> (s, p)) made in
    let is_past (s, p) = List.exists (fun (j, q) -> s < j && p = q) numbered in
    let past, last = List.partition is_past numbered in
    let some states = of_list (List.map fst states) in
    if past = [] then some last
    else frequency [ (3, some past); (1, some last) ]
  in
  let rec draw n made =
    if n = 0 then constant []
    else
      let* into = of_list [ X; X; T; T; Y ] in
      let* a = read made in
      let* b = option (read made) in
      let+ rest = draw (n - 1) (made @ [ into ]) in
      (into, a, b) :: rest
  in
  let pp ppf writes =
    let name = function X -> "x" | Y -> "y" | T -> "t" in
    let pp_sep ppf () = Format.fprintf ppf "; " in
    Format.(pp_print_list ~pp_sep)
      (fun ppf (into, a, b) ->
        Format.fprintf ppf "%s <- %d" (name into) a;
        Option.iter (Format.fprintf ppf ", %d") b)
      ppf writes
  in
  with_pp pp (bind (int_range 3 6) (fun n -> draw n [ X; Y ]))

(* A carry's middle state read after the write over it, the step's own storage
   read so, a write that reads a state and the one written over it, and [x] and
   [y] swapped through [t]. *)
let past_reads =
  [
    [ (X, 0, Some 1); (X, 2, Some 0); (Y, 2, Some 2) ];
    [ (T, 0, Some 0); (T, 2, Some 2); (Y, 2, Some 0); (X, 3, Some 3) ];
    [ (X, 0, Some 1); (X, 2, Some 2); (Y, 2, Some 3) ];
    [ (T, 1, None); (X, 2, None); (T, 0, None); (Y, 4, None) ];
  ]

(* A step that stores [sum (y * sum x)] and [sum (x * sum y)]: one loop could
   hold both sums over [x]'s 100 elements, or both over [y]'s 300, and each
   pair's loop would then run before and after the other's. *)
let sums_in_turn ?devices d () =
  let p slot n = Shape.param ~shape:[ Int n ] ~device:d slot Dtype.Float32 in
  let x = p 0 100 and y = p 1 300 in
  let sum v = Shape.reshape (Shape.rop v Op.Add [ 0 ]) [ Int 1 ] in
  let by v s n = Ops.O.(v * Shape.expand (sum s) [ Int n ]) in
  let step =
    Ops.sink
      (Ops.store x Ops.O.(x * float 0.5)
      :: Ops.store y Ops.O.(y * float 0.5)
      :: Ops.store (p 2 1) (sum (by y x 300))
      :: Ops.store (p 3 1) (sum (by x y 100))
      :: lane_counter d [ 100; 300; 1; 1 ])
  in
  let row k =
    ( k,
      Dtype.Float32,
      fun i -> floats (Array.init k (fun j -> Float.of_int ((i + j) mod 4))) )
  in
  let lims = Array.init 6 Float.of_int in
  ignore
    (lanes_agree ?devices d ~n:6 ~max:4 ~flag:5
       ~rows:([ row 100; row 300; row 1; row 1 ] @ counter_rows lims)
       step)

(* A loop of [n] lanes that doubles each lane's [x], then one that adds [x], as
   the first leaves it, to each lane's [y] each trip: two kernels, the second
   after the first. *)
let chains_loops ?(devices = devices) d n =
  let p slot dt = Shape.param ~shape:[ Int 1 ] ~device:d slot dt in
  let x = p 0 Float32 and x' = p 4 Float32 in
  let doubles =
    Ops.sink (Ops.store x Ops.O.(x * float 2.) :: lane_counter d [ 1 ])
  and adds = Ops.sink (Ops.store x Ops.O.(x + x') :: lane_counter d [ 1 ]) in
  let buf dt vs = (Ops.new_buffer d n dt, dt, vs) in
  let per f = Array.init n (fun i -> f (Float.of_int i)) in
  let counter lim =
    [
      buf Dtype.Float32 (floats (per (fun _ -> 0.)));
      buf Bool (per (fun i -> `Bool (0. < lim i)));
      buf Float32 (floats (per lim));
    ]
  in
  let xs = buf Float32 (floats (per (fun i -> i +. 1.)))
  and ys = buf Float32 (floats (per (fun i -> i))) in
  let first = xs :: counter (fun i -> i +. 1.)
  and second = ys :: counter (fun i -> 5. -. i) in
  let bufs = List.map (fun (b, _, _) -> b) in
  let loop step rows =
    lanes_loop ~n ~max:8 ~flag:2 step (fun l _ ->
        List.map (fun b -> lane_row n l b 1) rows)
  in
  let after e b = Ops.after b [ e ] in
  let made = List.map (after (loop doubles (bufs first))) (bufs first) in
  let e = loop adds (bufs second @ [ List.hd made ]) in
  let linear, _, got =
    run_lanes ~devices d
      (Ops.sink (List.map (after e) (bufs second) @ made))
      (xs :: ys :: (List.tl first @ List.tl second))
      2
  in
  equal int ~msg:"entries" 2 (List.length (Ops.src linear));
  let doubled i = (i +. 1.) *. Float.pow 2. (i +. 1.) in
  equal values ~msg:"x" (floats (per doubled)) (List.nth got 0);
  equal values ~msg:"y"
    (floats (per (fun i -> i +. ((5. -. i) *. doubled i))))
    (List.nth got 1)

(* Two loops over one range of lanes whose steps read one row [z]: each adds
   [sqrt (z * z + 1)] to a row of its own. Each loop is a kernel, which computes
   it for its own trips, so the two run as one launch. *)
let loops_apart ?(devices = devices) d () =
  let n = 4 and width = 64 in
  let p slot k dt = Shape.param ~shape:[ Int k ] ~device:d slot dt in
  let step =
    let x = p 0 width Float32 and z = p 4 width Float32 in
    Ops.sink
      (Ops.store x Ops.O.(x + Ops.sqrt ((z * z) + float 1.))
      :: lane_counter d [ width ])
  in
  let buf k dt vs = (Ops.new_buffer d (n * k) dt, dt, vs) in
  let per k f = floats (Array.init (n * k) f) in
  let z = buf width Float32 (per width (fun i -> Float.of_int (i mod 7))) in
  let rows lim =
    [
      buf width Dtype.Float32 (per width (fun _ -> 0.));
      buf 1 Float32 (per 1 (fun _ -> 0.));
      buf 1 Bool (Array.make n (`Bool true));
      buf 1 Float32 (per 1 (fun _ -> lim));
    ]
  in
  let first = rows 1. and second = rows 3. in
  let run rows =
    let view l k (b, _, _) = lane_row n l b k in
    let e =
      lanes_loop ~n ~max:8 ~flag:2 step (fun l _ ->
          List.map2 (view l) [ width; 1; 1; 1; width ] (rows @ [ z ]))
    in
    List.map (fun (b, _, _) -> Ops.after b [ e ]) rows
  in
  let linear, _, got =
    run_lanes ~devices d
      (Ops.sink (run first @ run second))
      ((List.hd first :: List.hd second :: List.tl first)
      @ List.tl second @ [ z ])
      2
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear));
  let sum trips i =
    let z = Float.of_int (i mod 7) in
    let h = Int32.float_of_bits (Int32.bits_of_float (sqrt ((z *. z) +. 1.))) in
    let rec go k s =
      if k = 0 then s
      else go (k - 1) (Int32.float_of_bits (Int32.bits_of_float (s +. h)))
    in
    go trips 0.
  in
  equal values ~msg:"one trip" (per width (sum 1)) (List.nth got 0);
  equal values ~msg:"three trips" (per width (sum 3)) (List.nth got 1)

(* A step that takes its row [x] through a [width] by [width] matrix and stores
   the sum of the product beside it: both read one product, staged in
   registers. *)
let sums_a_product ?devices d width =
  let p slot n = Shape.param ~shape:[ Int n ] ~device:d slot Dtype.Float32 in
  let x = p 0 width and y = p 1 1 in
  let square : Ops.sint list = [ Int width; Int width ] in
  let w = Shape.reshape (p 5 (width * width)) square in
  let xs = Shape.expand (Shape.reshape x [ Int 1; Int width ]) square in
  let m = Shape.reshape (Shape.rop Ops.O.(w * xs) Op.Add [ 1 ]) [ Int width ] in
  let step =
    Ops.sink
      (Ops.store x m
      :: Ops.store y (Shape.reshape (Shape.rop m Op.Add [ 0 ]) [ Int 1 ])
      :: lane_counter d [ width; 1 ])
  in
  let small n = Array.init n (fun i -> Float.of_int ((i mod 3) - 1)) in
  ignore
    (lanes_agree ?devices d ~n:6 ~max:4 ~flag:3
       ~rows:
         ([
            ( width,
              Dtype.Float32,
              fun i -> floats (Array.init width (fun j -> Float.of_int (i + j)))
            );
            (1, Float32, fun _ -> floats [| 0. |]);
          ]
         @ counter_rows (Array.init 6 Float.of_int))
       ~shared:[ (width * width, Float32, floats (small (width * width))) ]
       step)

(* The bytes of a host kernel's frame. *)
let host_frame =
  Option.get (List.assoc "CPU" Cores.host).Heuristic.private_bytes

(* A step that halves its row [x], whose carry and the trip's copy of it
   together pass the bytes of a host kernel's frame lie in rows of storage,
   one a lane, which the kernel takes beside its four buffers. *)
let carries_past_the_frame () =
  let d = "CPU" and width = host_frame / 4 in
  let x = Shape.param ~shape:[ Int width ] ~device:d 0 Float32 in
  let step =
    Ops.sink (Ops.store x Ops.O.(x * float 0.5) :: lane_counter d [ width ])
  in
  let x0 i = Array.init width (fun j -> Float.of_int ((i + j) mod 64)) in
  let linear, got, lims, max =
    lane_rows d step
      [ (width, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  (match Ops.src linear with
  | [ c ] ->
      at_least int ~msg:"buffers" ~than:5
        (List.length (Ops.src_without_body c))
  | entries -> failf "%d entries, not one call" (List.length entries));
  let halved i = Float.pow 0.5 (Float.of_int (trips_of lims max i)) in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> Array.map (fun v -> v *. halved i) (x0 i)))))
    (List.nth got 0)

(* Carries that fill a host kernel's frame but for the count of trips lie
   in rows of storage, past the count. *)
let fits_the_counter () =
  let d = "CPU" and width = 12286 in
  let x = Shape.param ~shape:[ Int width ] ~device:d 0 Float32 in
  let h = Shape.param ~shape:[ Int 1 ] ~device:d 1 Float16 in
  let step =
    Ops.sink
      (Ops.store x Ops.O.(x * float 0.5)
      :: Ops.store h Ops.O.(h + float 1.)
      :: lane_counter d [ width; 1 ])
  in
  let linear, _, _, _ =
    lane_rows d step
      [
        (width, Dtype.Float32, floats (Array.make (40 * width) 1.));
        (1, Float16, floats (Array.make 40 0.));
      ]
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear))

(* The {!reversing_step} of a row of a host kernel's frame, which reads a
   stage of it in a lane's registers: the stage cannot move to storage, and
   the kernel is refused. *)
let refuses_past_the_frame () =
  let d = "CPU" and width = host_frame / 4 in
  raises_match
    (Exn.invalid_arg
       ~sub:
         (Printf.sprintf
            "past the %d its frame holds there: %d of them stage a trip's \
             values, which cannot move to storage"
            host_frame host_frame))
    (fun () ->
      ignore
        (lane_rows d (reversing_step d width)
           [ (width, Dtype.Float32, floats (Array.make (40 * width) 1.)) ]))

(* A step that doubles a row too wide for a host kernel's frame, whose carry
   lies in rows of storage, then reverses its first 640 elements in place:
   the reversal stages the lane's own 640 values, not every lane's. *)
let reverses_a_slice_of_rows () =
  let d = "CPU" and width = 13000 and head_n = 640 in
  let x = Shape.param ~shape:[ Int width ] ~device:d 0 Float32 in
  let head v = Shape.shrink v [ Some (Int 0, Int head_n) ] in
  let doubled = Ops.store x Ops.O.(x * float 2.) in
  let step =
    Ops.sink
      (doubled
      :: Ops.store (head x) (Shape.flip (head (Ops.after x [ doubled ])) [ 0 ])
      :: lane_counter d [ width ])
  in
  let x0 i = Array.init width (fun j -> Float.of_int ((i + j) mod 64)) in
  let linear, got, lims, max =
    lane_rows d step
      [ (width, Dtype.Float32, floats (Array.concat (List.init 40 x0))) ]
  in
  equal int ~msg:"entries" 1 (List.length (Ops.src linear));
  let rec stepped k v =
    if k = 0 then v
    else
      let d = Array.map (fun y -> 2. *. y) v in
      stepped (k - 1)
        (Array.mapi (fun j y -> if j < head_n then d.(head_n - 1 - j) else y) d)
  in
  equal values ~msg:"x"
    (floats
       (Array.concat
          (List.init 40 (fun i -> stepped (trips_of lims max i) (x0 i)))))
    (List.nth got 0)

(* The step of a photon through a slab 32 mean free paths deep, as
   _science/transport/slab.cu takes it: its depth [z], direction [mu],
   flights [n] and fate, the flag [f], that its fate is none yet, and the key
   of its draws. Each flight draws four words from Threefry-2x32 at the
   flight's counter: the distance, by a log, the Henyey-Greenstein deflection
   of [g = 0.75], by a square root and a cosine, and the survival of albedo
   0.993. *)
let photon_step d =
  let p slot dt = Shape.param ~shape:[ Int 1 ] ~device:d slot dt in
  let z = p 0 Float32 and mu = p 1 Float32 and n = p 2 Int32 in
  let fate = p 3 Int32 and f = p 4 Bool in
  let key = p 5 Uint64 in
  let u64 v = Shape.reshape (Ops.int ~dtype:Uint64 v) [ Int 1 ] in
  let tf counter key = Ops.alu counter Op.Threefry [ key ] in
  let s = tf Ops.O.(Ops.cast n Uint64 lsl int 32) key in
  let w01 = tf (u64 0) s and w23 = tf (u64 1) s in
  let unif w =
    Ops.O.(Ops.cast (w land int 0xFFFFFF) Float32 * float 5.9604644775390625e-8)
  in
  let lo w = unif (Ops.cast w Uint32) and hi w = unif Ops.O.(w lsr int 32) in
  let clamp x =
    Ops.minimum (Ops.maximum x Ops.O.(float (-1.))) (Ops.O.float 1.)
  in
  let g = 0.75 in
  let z' =
    Ops.O.(z - (mu * (Ops.log2 (float 1. - lo w01) * float 0.6931471805599453)))
  in
  let r =
    Ops.O.(
      float (1. -. (g *. g)) / (float (1. -. g) + (float (2. *. g) * hi w01)))
  in
  let c = clamp Ops.O.((float ((g *. g) +. 1.) - (r * r)) / float (2. *. g)) in
  let ss = Ops.sqrt Ops.O.((float 1. - (mu * mu)) * (float 1. - (c * c))) in
  let cos x = Ops.alu Ops.O.(x + float 1.5707963267948966) Op.Sin [] in
  let mu' =
    clamp Ops.O.((mu * c) + (ss * cos (lo w23 * float 6.283185307179586)))
  in
  let fate' =
    Ops.where Ops.O.(z' < float 0.) (Ops.O.int 1)
      (Ops.where Ops.O.(z' >= float 32.) (Ops.O.int 2)
         (Ops.where Ops.O.(hi w23 >= float 0.993) (Ops.O.int 3) (Ops.O.int 0)))
  in
  let fate' = Ops.cast fate' Int32 in
  Ops.sink
    [
      Ops.store z z'; Ops.store mu mu'; Ops.store n Ops.O.(n + int 1);
      Ops.store fate fate'; Ops.store f (Ops.eq fate' (Ops.O.int 0));
    ]

(* Photons of at most 100000 flights, each run to its fate, their keys
   apart. *)
let runs_photons ?devices d () =
  let n = 40 in
  let _, got =
    lanes_agree ?devices d ~n ~max:100000 ~flag:4
      ~rows:
        [
          (1, Dtype.Float32, fun _ -> floats [| 0. |]);
          (1, Float32, fun _ -> floats [| 1. |]);
          (1, Int32, fun _ -> [| `Int Bigint.zero |]);
          (1, Int32, fun _ -> [| `Int Bigint.zero |]);
          (1, Bool, fun _ -> [| `Bool true |]);
          (1, Uint64, fun i -> [| `Int (Bigint.of_int (0x5eed + i)) |]);
        ]
      (photon_step d)
  in
  Array.iter
    (function
      | `Int z -> at_least int ~msg:"a fate" ~than:1 (Bigint.to_int z)
      | _ -> fail "a fate is an integer")
    (List.nth got 3);
  equal values ~msg:"flags" (Array.make n (`Bool false)) (List.nth got 4)

(* The van der Pol oscillator of stiffness [m]: [x' = v],
   [v' = m (1 - x^2) v - x]. *)
let van_der_pol m (x, v) = (v, Ops.O.((m * ((float 1. - (x * x)) * v)) - x))

(* A step of tsit5 with jera's controller over [0, 20] from [(x, v)], its
   derivative [k] there, at the fraction [s] of the span, of size [h], the
   last accepted error [prev] and whether the last step was rejected: each
   lane's own step size, accepted or not, and its count of evaluations,
   while [s < 1]. As _science/transport/vdp.cu takes it. *)
let tsit5_step d =
  let p slot dt = Shape.param ~shape:[ Int 1 ] ~device:d slot dt in
  let x = p 0 Float32 and v = p 1 Float32 and kx = p 2 Float32 in
  let kv = p 3 Float32 and s = p 4 Float32 and h = p 5 Float32 in
  let prev = p 6 Float32 and rej = p 7 Bool and ev = p 8 Int32 in
  let f = p 9 Bool and m = p 10 Float32 in
  let open Ops.O in
  let span = 20. in
  let sum cks =
    List.fold_left (fun a (c, k) -> a + (float c * k)) (float 0.) cks
  in
  let along (yx, yv) h cs ks =
    let comb part = sum (List.combine cs (List.map part ks)) in
    (yx + (h * comb fst), yv + (h * comb snd))
  in
  let a =
    [
      [ 0.161 ];
      [ -0.008480655492356989; 0.335480655492357 ];
      [ 2.897153057105493; -6.359448489975075; 4.3622954328695815 ];
      [ 5.325864828439257; -11.748883564062828; 7.4955393428898365;
        -0.09249506636175525 ];
      [ 5.86145544294642; -12.92096931784711; 8.159367898576159;
        -0.071584973281401; -0.028269050394068383 ];
    ]
  and b =
    [ 0.09646076681806523; 0.01; 0.4798896504144996; 1.379008574103742;
      -3.290069515436081; 2.324710524099774 ]
  and e =
    [ -0.00178001105222577714; -0.0008164344596567469; 0.007880878010261995;
      -0.1447110071732629; 0.5823571654525552; -0.45808210592918697;
      1. /. 66. ]
  in
  let ds = h / float span in
  let lands = s + ds >= float 1. in
  let se = Ops.where lands (float 1.) (s + ds) in
  let hh = float span * (se - s) in
  let y = (x, v) in
  let ks =
    List.fold_left
      (fun ks cs -> ks @ [ van_der_pol m (along y hh cs ks) ])
      [ (kx, kv) ] a
  in
  let zx, zv = along y hh b ks in
  let k7 = van_der_pol m (zx, zv) in
  let ex, ev' = along (float 0., float 0.) hh e (ks @ [ k7 ]) in
  let abs q = Ops.maximum q (~-q) in
  let scale q r = float 1e-6 + (float 1e-4 * Ops.maximum (abs q) (abs r)) in
  let ratio q a b = q / scale a b in
  let r =
    Ops.sqrt
      (((ratio ex x zx * ratio ex x zx) + (ratio ev' v zv * ratio ev' v zv))
      / float 2.)
  in
  let ok = r <= float 1. in
  let rr = Ops.maximum r (float 1e-10) in
  let fac =
    Ops.pow rr (float (-0.14)) * Ops.pow prev (float 0.08) * float 0.9
  in
  let fac = Ops.where (fac <> fac) (float 0.2) fac in
  let fac =
    Ops.minimum
      (Ops.where ok (Ops.where rej (float 1.) (float 10.)) (float 1.))
      (Ops.maximum (float 0.2) fac)
  in
  let pick q q' = Ops.where ok q' q in
  let s' = pick s se in
  Ops.sink
    [
      Ops.store x (pick x zx); Ops.store v (pick v zv);
      Ops.store kx (pick kx (fst k7)); Ops.store kv (pick kv (snd k7));
      Ops.store s s';
      Ops.store h (Ops.minimum (float span) (h * fac));
      Ops.store prev (pick prev (Ops.maximum r (float 1e-4)));
      Ops.store rej (Ops.eq ok (bool false));
      Ops.store ev (ev + int 6);
      Ops.store f (s' < float 1.);
    ]

(* Lanes of tsit5's step on van der Pol, of stiffness 0.1 to 3, each to the
   end of its span from [(2, 0)], where [k = (0, -2)] at every stiffness:
   beyond the photons, a second boolean carry, [rej], beside the flag. *)
let runs_tsit5 ?devices d () =
  let n = 16 in
  let m i = 0.1 *. Float.pow 30. (Float.of_int i /. Float.of_int (n - 1)) in
  let one v = floats [| v |] in
  let _, got =
    lanes_agree ?devices d ~n ~max:100000 ~flag:9
      ~rows:
        [
          (1, Dtype.Float32, fun _ -> one 2.);
          (1, Float32, fun _ -> one 0.);
          (1, Float32, fun _ -> one 0.);
          (1, Float32, fun _ -> one (-2.));
          (1, Float32, fun _ -> one 0.);
          (1, Float32, fun _ -> one 1e-3);
          (1, Float32, fun _ -> one 1e-4);
          (1, Bool, fun _ -> [| `Bool false |]);
          (1, Int32, fun _ -> [| `Int (Bigint.of_int 2) |]);
          (1, Bool, fun _ -> [| `Bool true |]);
          (1, Float32, fun i -> one (m i));
        ]
      (tsit5_step d)
  in
  equal values ~msg:"spans" (floats (Array.make n 1.)) (List.nth got 4)

(* The schedule of a loop of 6 lanes on the host, over the ranges [ranges
   l] of the lanes [l], of at most 4 trips, around a call of [step] on [args
   l], whose [flag]th is its flag, whose run [out] holds. *)
let schedule_lanes ?ranges ?(flag = 1) ~step ~args ~out () =
  let e = lanes_loop ?ranges ~n:6 ~max:4 ~flag step (fun l _ -> args l) in
  Realized.create_linear_with_vars ~cores:Cores.host
    (Ops.sink [ Ops.after out [ e ] ])

let host_param slot n dt = Shape.param ~shape:[ Int n ] ~device:"CPU" slot dt

(* A step that adds one to its float and stores into its flag whether its
   float is below 2. *)
let flag_step =
  let x = host_param 0 1 Float32 in
  Ops.sink
    [
      Ops.store x Ops.O.(x + float 1.);
      Ops.store (host_param 1 1 Bool) Ops.O.(x < float 2.);
    ]

(* A kernel named [given] that stores 1 into its one float. *)
let given = function
  | [ o ] ->
      let i = Ops.range ~axis_type:Weak (Int 1) [ 0 ] in
      Ops.sink
        ~kernel:(Ops.kernel_info ~name:"given" ())
        [ Ops.end_ (Ops.store (Ops.index o [ i ]) (Ops.float 1.)) [ i ] ]
  | _ -> invalid_arg "given takes one argument"

let lane_refusals =
  let xs = Ops.new_buffer "CPU" 6 Float32
  and more = Ops.new_buffer "CPU" 7 Float32
  and acc = Ops.new_buffer "CPU" 1 Float32
  and fs = Ops.new_buffer "CPU" 6 Bool
  and wide = Ops.new_buffer "CPU" 12 Bool in
  let row = lane_row 6 in
  let flag l = row l fs 1 in
  (* A step that adds its second float to its first. *)
  let adds =
    let x = host_param 0 1 Float32 and f = host_param 1 1 Bool in
    let y = host_param 2 1 Float32 in
    Ops.sink [ Ops.store x Ops.O.(x + y); Ops.store f Ops.O.(x < float 2.) ]
  in
  let next l =
    Shape.shrink more [ Some (Sym Ops.O.(l + int 1), Sym Ops.O.(l + int 2)) ]
  in
  cases "a loop of lanes is refused, naming what it holds" ~id:fst
    [
      ( "a step that calls a kernel given as code",
        ( "its step calls the kernel given, given as code",
          fun () ->
            let x = host_param 0 1 Float32 in
            let step =
              Ops.sink
                (Shape.custom_kernel [ x ] given
                @ [ Ops.store (host_param 1 1 Bool) Ops.O.(x < float 2.) ])
            in
            schedule_lanes ~step ~args:(fun l -> [ row l xs 1; flag l ])
              ~out:fs () ) );
      ( "a step that holds a loop",
        ( "runs a step of tensors, and its step holds a loop of its own",
          fun () ->
            let x3 = host_param 0 3 Float32 and f3 = host_param 1 3 Bool in
            let f = host_param 2 1 Bool in
            let inner =
              lanes_loop ~n:3 ~max:2 ~flag:1 flag_step (fun l _ ->
                  [ lane_row 3 l x3 1; lane_row 3 l f3 1 ])
            in
            let x3' = Ops.after x3 [ inner ] in
            let step =
              Ops.sink
                [
                  x3';
                  Ops.after f3 [ inner ];
                  Ops.store f
                    (Shape.shrink
                       Ops.O.(x3' < float 2.)
                       [ Some (Int 0, Int 1) ]);
                ]
            in
            let rows = Ops.new_buffer "CPU" 18 Float32
            and flags = Ops.new_buffer "CPU" 18 Bool in
            schedule_lanes ~step ~flag:2
              ~args:(fun l -> [ row l rows 3; row l flags 3; flag l ])
              ~out:fs () ) );
      ( "a store into storage its step is not passed",
        ( "writes storage its step is not passed: pass each lane's row of it",
          fun () ->
            let x = host_param 0 1 Float32 in
            let step =
              Ops.sink
                [
                  Ops.store acc x;
                  Ops.store x Ops.O.(x + float 1.);
                  Ops.store (host_param 1 1 Bool) Ops.O.(x < float 2.);
                ]
            in
            schedule_lanes ~step ~args:(fun l -> [ row l xs 1; flag l ])
              ~out:xs () ) );
      ( "a flag of two booleans a lane",
        ( "stops each lane on its own flag, one boolean, and its flag is 2",
          fun () ->
            let x = host_param 0 1 Float32 in
            let step =
              Ops.sink
                [
                  Ops.store x Ops.O.(x + float 1.);
                  Ops.store (host_param 1 2 Bool)
                    (Shape.expand Ops.O.(x < float 2.) [ Int 2 ]);
                ]
            in
            schedule_lanes ~step
              ~args:(fun l -> [ row l xs 1; row l wide 2 ])
              ~out:wide () ) );
      ( "two ranges of lanes",
        ( "ends over one weak range, and this one over 2",
          fun () ->
            let l2 = Ops.range ~axis_type:Weak (Int 2) [ 202 ] in
            schedule_lanes ~step:flag_step
              ~args:(fun l -> [ row l xs 1; flag l ])
              ~ranges:(fun l -> [ l; l2 ])
              ~out:fs () ) );
      ( "a shared write",
        ( "writes its argument 0, the same for every lane: write each lane's \
           own row",
          fun () ->
            schedule_lanes ~step:flag_step
              ~args:(fun l -> [ acc; flag l ])
              ~out:acc () ) );
      ( "a row written through two arguments",
        ( "writes its argument 0 through its argument 2 too: pass a written \
           row once",
          fun () ->
            let x = host_param 0 1 Float32 and f = host_param 1 1 Bool in
            let y = host_param 2 1 Float32 in
            let step =
              Ops.sink
                [
                  Ops.store x Ops.O.(x + float 1.);
                  Ops.store y Ops.O.(y * float 2.);
                  Ops.store f Ops.O.(x < float 2.);
                ]
            in
            schedule_lanes ~step
              ~args:(fun l -> [ row l xs 1; flag l; row l xs 1 ])
              ~out:xs () ) );
      ( "a whole read of written storage",
        ( "reads the storage its argument 0 writes, through its argument 2",
          fun () ->
            schedule_lanes ~step:adds
              ~args:(fun l ->
                [
                  row l xs 1;
                  flag l;
                  Shape.reshape (Shape.rop xs Op.Add [ 0 ]) [ Int 1 ];
                ])
              ~out:xs () ) );
      ( "a neighbour's row",
        ( "reads the storage its argument 0 writes, through its argument 2",
          fun () ->
            schedule_lanes ~step:adds
              ~args:(fun l ->
                [
                  Shape.shrink more [ Some (Sym l, Sym Ops.O.(l + int 1)) ];
                  flag l;
                  next l;
                ])
              ~out:more () ) );
      ( "a row of floats over bytes",
        ( "writes its argument 0, which is no view of storage",
          fun () ->
            let bytes = Ops.new_buffer "CPU" 24 Uint8 in
            let x = host_param 0 1 Float32 and f = host_param 1 1 Bool in
            let b = host_param 2 1 Uint8 in
            let step =
              Ops.sink
                [
                  Ops.store x Ops.O.(x + Ops.cast b Float32);
                  Ops.store f Ops.O.(x < float 2.);
                ]
            in
            schedule_lanes ~step
              ~args:(fun l ->
                [
                  row l (Ops.bitcast bytes Float32) 1;
                  flag l;
                  Shape.shrink bytes [ Some (Sym l, Sym Ops.O.(l + int 1)) ];
                ])
              ~out:bytes () ) );
      ( "rows that overlap",
        ( "writes its argument 0, whose lanes' elements overlap",
          fun () ->
            let x = host_param 0 2 Float32 in
            let step =
              Ops.sink
                [
                  Ops.store x Ops.O.(x + float 1.);
                  Ops.store (host_param 1 1 Bool)
                    (Shape.reshape
                       (Shape.shrink
                          Ops.O.(x < float 2.)
                          [ Some (Int 0, Int 1) ])
                       [ Int 1 ]);
                ]
            in
            schedule_lanes ~step
              ~args:(fun l ->
                [
                  Shape.shrink more [ Some (Sym l, Sym Ops.O.(l + int 2)) ];
                  flag l;
                ])
              ~out:more () ) );
    ]
    (fun (_, (says, schedule)) ->
      raises_match (Exn.invalid_arg ~sub:says) (fun () -> ignore (schedule ())))

(* A step that reads a state of storage its carry's storage made before the
   loop: no trip writes that state, and the loop schedules. *)
let reads_a_state_before_it () =
  let xs = Ops.new_buffer "CPU" 6 Float32
  and fs = Ops.new_buffer "CPU" 6 Bool
  and pre = Ops.new_buffer "CPU" 6 Float32 in
  let pre' = Ops.after pre [ Ops.store pre Ops.O.(xs * float 2.) ] in
  let x = host_param 0 1 Float32 and f = host_param 1 1 Bool in
  let y = host_param 2 1 Float32 in
  let step =
    Ops.sink [ Ops.store x Ops.O.(x + y); Ops.store f Ops.O.(x < float 2.) ]
  in
  ignore
    (schedule_lanes ~step
       ~args:(fun l ->
         [ lane_row 6 l xs 1; lane_row 6 l fs 1; lane_row 6 l pre' 1 ])
       ~out:xs ())

(* A back edge outside a loop of lanes whose flag moves with its trips. *)
let refuses_a_moving_flag () =
  let xs = Ops.new_buffer "CPU" 1 Float32
  and fs = Ops.new_buffer "CPU" 4 Bool in
  let r = Ops.range ~axis_type:Loop (Int 4) [ 100 ] in
  let flag = Shape.shrink fs [ Some (Sym r, Sym Ops.O.(r + int 1)) ] in
  let e =
    Ops.backedge (Ops.call ~precompile:true flag_step [ xs; flag ]) ~loop:r
      ~cond:flag
  in
  raises_match
    (Exn.invalid_arg
       ~sub:
         "a back edge outside a kernel reads its flag from storage of one \
          boolean, and this flag moves with ranges")
    (fun () ->
      ignore
        (Realized.create_linear_with_vars ~cores:Cores.host
           (Ops.sink [ Ops.after fs [ e ] ])))

(* The source that the renderer of [(device, renderer, arch)], without a
   compiler, gives the one kernel of [sink]'s schedule on the host. *)
let lane_source (device, renderer, arch) sink =
  let target =
    {
      Helpers.Target.device;
      renderer;
      arch;
      interface = "";
      indices = "";
      props = "";
    }
  in
  let linear, _ = Realized.create_linear_with_vars ~cores:Cores.host sink in
  match Ops.src linear with
  | [ c ] ->
      let prg =
        Codegen.to_program (Ops.body c) (Cstyle.without_compiler target)
      in
      Option.get
        (List.find_map
           (fun u ->
             match (Ops.op u, Ops.arg u) with
             | Source, String text -> Some text
             | _ -> None)
           (Ops.toposort ~calls:Enter prg))
  | entries -> failf "%d entries, not one call" (List.length entries)

(* The photon step's loop of 40 lanes rendered for [target]: one kernel, each
   lane a thread that repeats its flights in a loop of its own. *)
let renders_photons target =
  let n = 40 and d = "CPU" in
  let rows = [ Dtype.Float32; Float32; Int32; Int32; Bool; Uint64 ] in
  let bufs = List.map (Ops.new_buffer d n) rows in
  let e =
    lanes_loop ~n ~max:100000 ~flag:4 (photon_step d) (fun l _ ->
        List.map (fun b -> lane_row n l b 1) bufs)
  in
  let source =
    lane_source target (Ops.sink (List.map (fun b -> Ops.after b [ e ]) bufs))
  in
  contains ~sub:"for (;;)" source

(* A trip of a Heun step over a row [x] of 64: its slopes, at [x] and at the
   step's end, each call a square root. The state [x], the error and, with
   [norms], the sums of their squares are carries that read both slopes: one
   loop computes the slopes for the rows, and one for the sums. *)
let shares_slopes ~norms () =
  let n = 40 and width = 64 and h = 0.125 in
  let p slot (k, dt) = Shape.param ~shape:[ Int k ] ~device:"CPU" slot dt in
  let slope y = Ops.O.(Ops.sqrt ((y * y) + float 1.) * float (-0.5)) in
  let x = p 0 (width, Dtype.Float32) in
  let k1 = slope x in
  let k2 = slope Ops.O.(x + (k1 * float h)) in
  let x' = Ops.O.(x + ((k1 + k2) * float (h /. 2.)))
  and err = Ops.O.((k2 - k1) * float (h /. 2.)) in
  let squares v =
    Shape.reshape (Shape.rop Ops.O.(v * v) Op.Add [ 0 ]) [ Int 1 ]
  in
  let row v = ((width, Dtype.Float32), v)
  and one (dt : Dtype.t) v = ((1, dt), v) in
  let carries =
    [ row x'; row err ]
    @ (if norms then [ one Float32 (squares x'); one Float32 (squares err) ]
       else [])
    @ [ one Bool (Shape.reshape (Ops.const (`Bool true)) [ Int 1 ]) ]
  in
  let step =
    Ops.sink (List.mapi (fun i (r, v) -> Ops.store (p i r) v) carries)
  in
  let bufs =
    List.map (fun ((k, dt), _) -> (Ops.new_buffer "CPU" (n * k) dt, k)) carries
  in
  let e =
    lanes_loop ~n ~max:8
      ~flag:(List.length carries - 1)
      step
      (fun l _ -> List.map (fun (b, k) -> lane_row n l b k) bufs)
  in
  let source =
    lane_source ("AMD", "HIP", "gfx1100")
      (Ops.sink (List.map (fun (b, _) -> Ops.after b [ e ]) bufs))
  in
  let loops = List.tl (String.split_all ~sep:"for (" source) in
  equal int
    (if norms then 2 else 1)
    (List.length (List.filter (String.includes ~affix:"sqrt") loops))

(* A loop of 2^22 + 15 lanes whose rows of 1024 floats pass 2^31 elements,
   rendered for CUDA: its rows' indices are 64 bits wide, as a plain
   kernel's over the same buffer are. *)
let indexes_wide_lanes () =
  let n = (1 lsl 22) + 15 and k = 1024 in
  let x = Shape.param ~shape:[ Int k ] ~device:"CPU" 0 Float32 in
  let step =
    Ops.sink (Ops.store x Ops.O.(x + float 1.) :: lane_counter "CPU" [ k ])
  in
  let buf m dt = Ops.new_buffer "CPU" m dt in
  let xs = buf (n * k) Float32 and c = buf n Float32 and f = buf n Bool
  and lim = buf n Float32 in
  let e =
    lanes_loop ~n ~max:8 ~flag:2 step (fun l _ ->
        List.map2 (lane_row n l) [ xs; c; f; lim ] [ k; 1; 1; 1 ])
  in
  contains ~sub:"long alu"
    (lane_source ("CUDA", "CUDA", "sm_89") (Ops.sink [ Ops.after xs [ e ] ]))

let lanes_on ?devices d =
  [
    test "a loop of lanes runs each lane apart, as its own loop"
      (runs_lanes_apart ?devices d);
    test "a lane's product of its row by a matrix keeps its loop in the lane"
      (multiplies_rows ?devices d);
    cases "one lane runs as a loop of lanes does"
      ~id:(fun (l, m) -> Printf.sprintf "%g of %d" l m)
      [ (0., 8); (3., 8); (3., 1); (3., 0) ]
      (runs_one_lane ?devices d);
    cases "a trip's carries read the states it starts from" ~id:Fun.id
      [ "x last"; "x first" ]
      (orders_carries ?devices d);
    test "a row passed twice is one carry, read as each trip starts"
      (reads_a_row_twice ?devices d);
    test "a step that reverses its row in place reads a copy of it"
      (reverses_in_place ?devices d);
    test "a step that writes at its trip's index reads what the trip wrote"
      (writes_at_its_trip ?devices d);
    test "a step's own storage is each lane's own"
      (keeps_scratch_apart ?devices d);
    test "a step's own storage is the trip's own"
      (zeroes_scratch_each_trip ?devices d);
    test "a carry takes the last state its step lists through a view"
      (lists_its_end_through_a_view ?devices d);
    test "a step's call of a step of tensors inlines with it"
      (inlines_a_nested_call ?devices d);
    prop ~count:10 ~examples:past_reads
      "a state is read as its write left it, whatever writes over it" writes
      (names_states ?devices d);
    test "sums that read each other run in turn" (sums_in_turn ?devices d);
    cases "a loop of lanes reads the rows another leaves" ~id:string_of_int
      [ 1; 4 ] (chains_loops ?devices d);
    test "loops over one range of lanes compute what they share apart"
      (loops_apart ?devices d);
    cases "a small product and its sum run in one trip" ~id:string_of_int
      [ 1; 2; 3; 4; 5 ]
      (sums_a_product ?devices d);
    test "photons fly through a slab each to its own fate"
      (runs_photons ?devices d);
    test "lanes of tsit5 each take their own steps to the end of their span"
      (runs_tsit5 ?devices d);
  ]

let lanes =
  group "loops of lanes"
    (lanes_on "CPU"
    @ [
        test "a loop of lanes past 2^31 elements indexes them in 64 bits"
          indexes_wide_lanes;
        test "a loop of lanes past 2^31 trips counts them in 64 bits"
          counts_past_int32;
        cases "the photon step's loop of lanes renders for" ~id:fst
          [
            ("HIP", ("AMD", "HIP", "gfx1100"));
            ("Metal", ("METAL", "METAL", "Apple9"));
          ]
          (fun (_, target) -> renders_photons target);
        test "carries that read one value compute it in one loop"
          (shares_slopes ~norms:false);
        test "sums that read one value compute it in one loop"
          (shares_slopes ~norms:true);
        test "carries past a host kernel's frame lie in rows of storage"
          carries_past_the_frame;
        test "carries that fill a host kernel's frame but for its count of \
              trips lie in rows of storage"
          fits_the_counter;
        test "a stage past a host kernel's frame is refused"
          refuses_past_the_frame;
        test "a stage of a slice of a lane's rows of storage is the lane's own"
          reverses_a_slice_of_rows;
        test "a step that reads a state made before its loop schedules"
          reads_a_state_before_it;
        lane_refusals;
        test "a back edge whose flag moves with its trips is refused"
          refuses_a_moving_flag;
      ])

(* GPUs

   The recorded programs copy from the host into CPU:1, which is a GPU here, and
   compute on it. A GPU's tests skip without one. *)

let on_gpu kind name = match name with "CPU:1" -> Gpus.gpu kind | n -> device n
let gpu_names = [ "CPU"; "CPU:1" ]

let computes_on devices name =
  test name (fun () ->
      let big = program name in
      let s, vars, storage = linked ~devices big in
      Engine.run ~vars s (slots storage);
      equal slot_values (expected ~vars big storage) (by_slot storage contents))

let on_a_gpu kind =
  let devices = on_gpu kind in
  group kind
    [
      test "compiles is Ok iff a kernel compiles for the GPU" (fun () ->
          agrees (Gpus.gpu kind));
      group "custom kernels with variables" (custom_kernel_scalars ~devices ());
      group "loops bounded by a loaded value"
        (loaded_bounds ~devices ~d:"CPU:1" ());
      group "aranges" [ arange_windows ~devices "CPU:1" ];
      test "kernels whose sizes are one name of two values run each its own"
        (sizes_from_calls ~devices);
      cases "a kernel reads one name of two ranges as one value" ~id:Dtype.name
        [ Dtype.Weak_int; Dtype.Int64 ]
        (one_name_two_ranges ~devices);
      cases "a kernel reads one name of two types as one value" ~id:Fun.id
        [ "int32 first"; "int64 first" ]
        (one_name_two_types ~devices);
      test "kernels whose sizes are one name of two values report at DEBUG=2"
        (sizes_from_calls ~devices ~debug:2);
      group "each recorded program writes what its tensors compute"
        (List.map (computes_on devices)
           [
             "add";
             "copy";
             "copy_one";
             "copy_view";
             "copy_computed";
             "variable_shrink";
             "variable_reduce";
           ]);
      cases "a schedule runs on the buffers each run binds to its parameters"
        ~id:Fun.id [ "copy"; "copy_view" ] (fun name ->
          runs_on_its_slots ~devices name ());
      serialized ~devices "CPU:1";
      test "a run allocates and loads nothing"
        (allocates_nothing ~devices ~names:gpu_names "copy");
      test "a run of one kernel allocates at most 400 minor words" (fun () ->
          at_most int ~than:400 (run_words ~devices "CPU:1" ()));
      gathered_stores ~devices "CPU:1" near_rows;
      gathered_loads ~devices "CPU:1" near_rows;
      prop "a loop runs its call while its flag holds, at most its trips"
        Gen.(pair (int_range (-1) 6) (int_range 1 5))
        (fun bounds -> loops_while_a_flag_holds ~devices "CPU:1" bounds);
      prop "a loop runs its calls in order each trip while its flag holds"
        loop_bounds (fun bounds -> loops_around_calls ~devices "CPU:1" bounds);
      loops_across_devices_on ~devices "CPU:1";
      reads_trips_on ~devices "CPU:1";
      test "a call's scalar arguments of mixed widths reach its kernel"
        (reads_mixed_scalars ~devices "CPU:1");
      test "a call of 520 buffers reads each from its own address"
        (reads_many_buffers ~devices "CPU:1");
      test "a call's grid moves with its loop's trips"
        (moves_a_grid ~devices "CPU:1");
      test "a count that only a grid reads lies in its parameter's bounds"
        (holds_an_unread_count ~devices "CPU:1");
      reads_trips_under_a_back_edge ~devices "CPU:1";
      searches_rows ~devices "CPU:1";
      test "one kernel looped on the host and the GPU is searched for each"
        (searches_per_target ~devices "CPU:1");
      test "a scan's merged calls carry in place as its calls apart do"
        (carries_merged ~devices "CPU:1");
      test "a scan's calls that read one name at two values carry each its own"
        (carries_bound_apart ~devices "CPU:1");
      test "a scan's stores that read one name at two values store each its own"
        (stores_bound_apart ~devices "CPU:1");
      cases
        "a scan's custom kernel that closes over a bound variable runs as one \
         with the scan's own and reads its value"
        ~id:Fun.id [ "m"; "k" ]
        (fun closure ->
          custom_kernel_closes_in_loop ~closure ~devices "CPU:1" ());
      test "a loop's move copies the rows its trips name"
        (copies_moving_rows ~devices "CPU:1" "CPU");
      test "a loop's move into storage made at link moves with its trips"
        (moves_rows_into_storage ~devices);
      run_refuses ~devices ~says:off_its_phase
        "a buffer its kernel writes off its phase" "copy"
        (rebound 2 off_phase);
      test "at DEBUG=2, a run prints a line per kernel"
        (reports_each_kernel ~devices "CPU:1");
      group "loops of lanes" (lanes_on ~devices "CPU:1");
    ]

let () =
  Disk_cache.play parts;
  exit
    (Workers.run ~preferred:4 ~one_domain:true "Tolk_engine"
       [
         compiles;
         targets;
         on_the_host;
         in_blocks;
         schedules;
         gathered_stores "CPU" (near_rows @ far_rows);
         gathered_loads "CPU" (near_rows @ far_rows);
         group "a store through a shrink" [ valid_slot_store ];
         group "aranges" [ arange_windows "CPU" ];
         refusals;
         runs;
         timing;
         named_as_bounds;
         estimates_past_an_int;
         group "loops bounded by a loaded value"
           (loaded_bounds () @ launches_of_loaded_trips);
         words;
         lanes;
         group "GPUs" (List.map on_a_gpu Gpus.kinds);
       ])
