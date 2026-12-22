(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module P = Rig_amd_amdgpu
module Gpu = Rig_amd_abi.Gpu

let strf = Printf.sprintf

(* [listed ~root ()] and [counted ~root ()] are the path's GPUs under [root]
   (defaults to ["/"]), which the test requires it lists. *)
let listed ?(root = "/") () =
  require_ok ~pp:Format.pp_print_string (P.buses_under ~root)

let counted ?(root = "/") () =
  require_ok ~pp:Format.pp_print_string (P.count_under ~root)

(* Machines as their files show them. The R9700 (gfx1201) sits behind two
   bridges of its own, with its audio function, as nonnormal's /sys lists
   them. *)

(* A machine's tree names directories by PCI bus address, whose colons Windows
   file names refuse. *)
let rec mkdirs d =
  if Sys.win32 then skip ~reason:"Windows file names hold no PCI address" ();
  if not (Sys.file_exists d) then begin
    mkdirs (Filename.dirname d);
    Sys.mkdir d 0o755
  end

(* [add root files] writes [files], paths from [root] and their contents. *)
let add root files =
  List.iter
    (fun (path, contents) ->
      let file = Filename.concat root path in
      mkdirs (Filename.dirname file);
      Out_channel.with_open_text file (fun oc -> output_string oc contents))
    files

let tree name files =
  let root = temp_dir ~prefix:name () in
  add root files;
  root

let functions fns =
  List.concat_map
    (fun (bus, vendor, cls) ->
      [
        ("sys/bus/pci/devices/" ^ bus ^ "/vendor", vendor ^ "\n");
        ("sys/bus/pci/devices/" ^ bus ^ "/class", cls ^ "\n");
      ])
    fns

let r9700_functions =
  [
    ("0000:00:00.0", "0x8086", "0x060000");
    ("0000:03:00.0", "0x1002", "0x060400");
    ("0000:04:00.0", "0x1002", "0x060400");
    ("0000:05:00.0", "0x1002", "0x030000");
    ("0000:05:00.1", "0x1002", "0x040300");
    ("0000:0a:00.0", "0x8086", "0x020000");
  ]

let nodes = "sys/devices/virtual/kfd/kfd/topology/nodes/"
let discovery = "sys/class/drm/renderD128/device/ip_discovery/die/0/"

let r9700_node =
  [
    (nodes ^ "0/gpu_id", "0\n");
    (nodes ^ "0/properties", "cpu_cores_count 20\nsimd_count 0\n");
    (nodes ^ "1/gpu_id", "56387\n");
    ( nodes ^ "1/properties",
      "simd_count 128\n\
       max_waves_per_simd 16\n\
       lds_size_in_kb 64\n\
       array_count 8\n\
       simd_arrays_per_engine 2\n\
       cu_per_simd_array 8\n\
       simd_per_cu 2\n\
       max_slots_scratch_cu 32\n\
       gfx_target_version 120001\n\
       vendor_id 4098\n\
       location_id 1280\n\
       domain 0\n\
       drm_render_minor 128\n\
       cwsr_size 30699520\n\
       ctl_stack_size 28672\n\
       fw_version 3010\n\
       num_xcc 1\n" );
    ( nodes ^ "1/mem_banks/0/properties",
      "heap_type 2\nsize_in_bytes 34208743424\nflags 0\n" );
    (discovery ^ "11/0/major", "12\n");
    (discovery ^ "11/0/minor", "0\n");
    (discovery ^ "11/0/revision", "1\n");
    (discovery ^ "42/0/major", "7\n");
    (discovery ^ "42/0/minor", "0\n");
    (discovery ^ "42/0/revision", "1\n");
  ]

let r9700 () = tree "r9700" (functions r9700_functions @ r9700_node)

(* A GPU's node [1] and its blocks' versions, at bus [0000:c1:00.0] behind
   render node 129. *)
let node props ~gc:(a, b, c) ~sdma:(a', b', c') =
  let discovery = "sys/class/drm/renderD129/device/ip_discovery/die/0/" in
  let v hwid (x, y, z) =
    [
      (discovery ^ hwid ^ "/0/major", strf "%d\n" x);
      (discovery ^ hwid ^ "/0/minor", strf "%d\n" y);
      (discovery ^ hwid ^ "/0/revision", strf "%d\n" z);
    ]
  in
  functions [ ("0000:c1:00.0", "0x1002", "0x120000") ]
  @ [
      (nodes ^ "0/gpu_id", "0\n");
      (nodes ^ "0/properties", "cpu_cores_count 64\nsimd_count 0\n");
      (nodes ^ "1/gpu_id", "41216\n");
      ( nodes ^ "1/properties",
        String.concat ""
          (List.map
             (fun (k, n) -> strf "%s %d\n" k n)
             (props
             @ [
                 ("vendor_id", 4098);
                 ("location_id", 0xc100);
                 ("domain", 0);
                 ("drm_render_minor", 129);
                 ("lds_size_in_kb", 64);
                 ("max_slots_scratch_cu", 32);
                 ("fw_version", 150);
               ])) );
      ( nodes ^ "1/mem_banks/0/properties",
        "heap_type 1\nsize_in_bytes 206141652992\nflags 0\n" );
    ]
  @ v "11" (a, b, c)
  @ v "42" (a', b', c')

(* An MI300X of eight dies, 38 compute units and 4 shader engines each, which
   the kernel driver reports as 9.4.3. *)
let mi300x () =
  tree "mi300x"
    (node ~gc:(9, 4, 3) ~sdma:(4, 4, 2)
       [
         ("simd_count", 1216);
         ("simd_per_cu", 4);
         ("cu_per_simd_array", 10);
         ("max_waves_per_simd", 8);
         ("array_count", 32);
         ("simd_arrays_per_engine", 1);
         ("gfx_target_version", 90403);
         ("num_xcc", 8);
         ("cwsr_size", 17965000);
         ("ctl_stack_size", 20480);
       ])

(* An MI210, of GFX 9.0.10: 104 compute units in 8 shader engines. *)
let mi210 () =
  tree "mi210"
    (node ~gc:(9, 4, 2) ~sdma:(4, 4, 0)
       [
         ("simd_count", 416);
         ("simd_per_cu", 4);
         ("cu_per_simd_array", 16);
         ("max_waves_per_simd", 8);
         ("array_count", 8);
         ("simd_arrays_per_engine", 1);
         ("gfx_target_version", 90010);
         ("cwsr_size", 9043968);
         ("ctl_stack_size", 20480);
       ])

let gpu =
  Testable.make
    ~pp:(fun ppf (g : Gpu.t) ->
      let v ppf (a, b, c) = Format.fprintf ppf "%d.%d.%d" a b c in
      Format.fprintf ppf
        "{target %a; gc %a; sdma %a; xccs %d; engines %d; units %d; array \
         units %d; slots %d}"
        v g.target v g.gc v g.sdma g.xccs g.shader_engines g.compute_units
        g.array_units g.scratch_slots)
    ~equal:( = )

let result_gpu =
  Testable.make
    ~pp:(fun ppf -> function
      | Ok g -> Format.fprintf ppf "Ok %a" (Testable.pp gpu) g
      | Error e -> Format.fprintf ppf "Error %S" e)
    ~equal:( = )

(* The amdgpu driver lists the functions it drives, by bus address, beside its
   files: each is a GPU of the machine. *)
let amdgpu = "/sys/bus/pci/drivers/amdgpu"

let driven () =
  if not (Sys.file_exists amdgpu) then
    skip ~reason:"the amdgpu driver is not loaded" ();
  let functions =
    Array.to_list (Sys.readdir amdgpu)
    |> List.filter (fun f -> String.contains f ':')
    |> List.sort compare
  in
  let buses = listed () in
  equal (list string) functions
    (List.sort compare (List.filter (fun b -> List.mem b functions) buses))

(* A machine whose functions' directory cannot be read lists no GPU and says
   why, as an open does. A function whose [vendor] file cannot be read is left
   out, as rig.pci leaves it out. The test makes the file unreadable, which a
   process that reads every file cannot test. *)
let unreadable file =
  let root = tree "unreadable" (functions r9700_functions @ r9700_node) in
  let path = Filename.concat root file in
  let mode = (Unix.stat path).st_perm in
  Unix.chmod path 0;
  Fun.protect ~finally:(fun () -> Unix.chmod path mode) @@ fun () ->
  (match open_in_bin path with
  | ic ->
      close_in ic;
      skip ~reason:"the process reads unreadable files" ()
  | exception Sys_error _ -> ());
  if Filename.basename file = "vendor" then
    equal (result (list string) string) (Ok []) (P.buses_under ~root)
  else begin
    let why = require_error (P.buses_under ~root) in
    contains ~msg:"names the file" ~sub:path why;
    equal (result int string) (Error why) (P.count_under ~root);
    let e = require_error (Rig_gpu_support.opened (P.gpu_under ~root 0)) in
    contains ~sub:"reading the machine's GPUs" e;
    contains ~sub:why e
  end

let numbering =
  group "numbering"
    [
      test "a machine's AMD GPUs are its display functions, in bus order"
        (fun () ->
          equal (list string) [ "0000:05:00.0" ] (listed ~root:(r9700 ()) ()));
      test "an accelerator is a GPU, and GPUs come in bus order" (fun () ->
          let root =
            tree "two"
              (functions
                 [
                   ("0000:c1:00.0", "0x1002", "0x120000");
                   ("0000:05:00.0", "0x1002", "0x030000");
                   ("0000:41:00.0", "0x10de", "0x030000");
                 ])
          in
          equal (list string)
            [ "0000:05:00.0"; "0000:c1:00.0" ]
            (listed ~root ());
          equal int 2 (counted ~root ()));
      test "bus order compares a domain of five digits as a number" (fun () ->
          let root =
            tree "domains"
              (functions
                 [
                   ("10000:00:01.0", "0x1002", "0x030000");
                   ("ffff:00:00.0", "0x1002", "0x030000");
                 ])
          in
          equal (list string)
            [ "ffff:00:00.0"; "10000:00:01.0" ]
            (listed ~root ()));
      cases "unreadable files"
        ~id:(fun f ->
          if Filename.basename f = "vendor" then
            "an unreadable vendor file leaves its function out"
          else "an unreadable functions' directory is an Error naming it")
        [ "sys/bus/pci/devices"; "sys/bus/pci/devices/0000:05:00.0/vendor" ]
        unreadable;
      test "a machine without PCI files has no GPU" (fun () ->
          equal (list string) [] (listed ~root:(tree "empty" []) ()));
      test "this machine's GPUs hold every function amdgpu drives" driven;
    ]

(* The GPU at [bus] as the driver describes it under [root]. *)
let gpu_at root bus =
  Result.bind (P.machine_at root) (fun m -> List.assoc bus (P.gpus_of m))

let facts =
  group "facts"
    [
      test "the R9700 is a gfx1201 of 64 compute units" (fun () ->
          let expected =
            {
              Gpu.target = (12, 0, 1);
              gc = (12, 0, 1);
              sdma = (7, 0, 1);
              xccs = 1;
              shader_engines = 4;
              compute_units = 64;
              array_units = 8;
              scratch_slots = 32;
            }
          in
          equal result_gpu (Ok expected) (gpu_at (r9700 ()) "0000:05:00.0"));
      test "an MI300X's partition, reported as 9.4.3, is a gfx942 of 8 dies"
        (fun () ->
          let expected =
            {
              Gpu.target = (9, 4, 2);
              gc = (9, 4, 3);
              sdma = (4, 4, 2);
              xccs = 8;
              shader_engines = 4;
              compute_units = 38;
              array_units = 10;
              scratch_slots = 32;
            }
          in
          equal result_gpu (Ok expected) (gpu_at (mi300x ()) "0000:c1:00.0"));
      test "a GPU the driver holds no node of is refused" (fun () ->
          let root = tree "unheld" (functions r9700_functions) in
          equal result_gpu
            (Error "0000:05:00.0 is not held by the amdgpu driver")
            (gpu_at root "0000:05:00.0"));
    ]

(* The GPU's memory, the path's budget and its capacity's total, is its
   node's heaps of the GPU's own memory, public and private, and no other
   bank (kfd_crat.h's heap types: 0 is system memory). KFD reports what is
   free of it from version 1.9, Linux 6.0, on. The versions below are KFD's
   in Linux 5.17 (1.6), 5.19 (1.8), 6.0 (1.11) and master (1.23), as their
   kfd_ioctl.h states them. *)
let memory =
  let result_int =
    Testable.make
      ~pp:(fun ppf -> function
        | Ok n -> Format.fprintf ppf "Ok %d" n
        | Error e -> Format.fprintf ppf "Error %S" e)
      ~equal:( = )
  in
  let banks =
    let bank (path, _) =
      String.starts_with ~prefix:(nodes ^ "1/mem_banks") path
    in
    List.filter (fun f -> not (bank f)) r9700_node
    @ [
        ( nodes ^ "1/mem_banks/0/properties",
          "heap_type 1\nsize_in_bytes 268435456\nflags 0\n" );
        ( nodes ^ "1/mem_banks/1/properties",
          "heap_type 2\nsize_in_bytes 33940307968\nflags 0\n" );
        ( nodes ^ "1/mem_banks/2/properties",
          "heap_type 0\nsize_in_bytes 68719476736\nflags 0\n" );
      ]
  in
  group "memory"
    [
      test "an R9700's memory is its node's private heap" (fun () ->
          equal result_int (Ok 34208743424)
            (P.memory_at (r9700 ()) "0000:05:00.0"));
      test "an MI300X partition's memory is its node's public heap" (fun () ->
          equal result_int (Ok 206141652992)
            (P.memory_at (mi300x ()) "0000:c1:00.0"));
      test "a GPU's memory is its public and private heaps, not system memory"
        (fun () ->
          let root = tree "banks" (functions r9700_functions @ banks) in
          equal result_int (Ok 34208743424) (P.memory_at root "0000:05:00.0"));
      cases "free memory"
        ~id:(fun (v, reports) ->
          strf "KFD %d.%d %s free memory" (v / 1000) (v mod 1000)
            (if reports then "reports" else "reports no"))
        [
          (1006, false);
          (1008, false);
          (1009, true);
          (1011, true);
          (1023, true);
        ]
        (fun (v, reports) -> equal bool reports (P.reports_free v));
    ]

(* A machine read while the driver held no node of its GPU, as a driver-less
   session leaves it detached: the GPU is looked at again, found once the driver
   holds it, and kept once found. *)
let held =
  group "held"
    [
      test
        "a GPU the driver did not hold is looked at again, and kept once found"
        (fun () ->
          let root = tree "rebound" (functions r9700_functions) in
          let m = require_ok (P.machine_at root) in
          let bus = "0000:05:00.0" in
          equal ~msg:"detached"
            (list (pair string result_gpu))
            [ (bus, Error (bus ^ " is not held by the amdgpu driver")) ]
            (P.gpus_of m);
          add root r9700_node;
          let found = gpu_at root bus in
          is_ok ~msg:"the driver's node" found;
          equal ~msg:"given back"
            (list (pair string result_gpu))
            [ (bus, found) ]
            (P.gpus_of m);
          Sys.rename
            (Filename.concat root "sys/devices")
            (Filename.concat root "detached");
          equal ~msg:"kept"
            (list (pair string result_gpu))
            [ (bus, found) ]
            (P.gpus_of m));
    ]

(* A call inside a lock of its thread's, as from a callback inside one, raises
   naming it, having changed nothing; outside every lock it answers. *)
let inside_lock =
  group "inside a lock"
    [
      cases "a call raises naming it, changing nothing"
        ~id:(fun (fn, _, _) -> fn)
        [
          ( "gpu",
            "error",
            fun () ->
              let root = tree "inside-gpu" (functions r9700_functions) in
              fun () ->
                match Rig_gpu_support.opened (P.gpu_under ~root 1) with
                | Ok _ -> "opened"
                | Error _ -> "error" );
          ( "gpus_of",
            "listed",
            fun () ->
              let root = tree "inside-gpus" (functions r9700_functions) in
              let m = require_ok (P.machine_at root) in
              fun () ->
                ignore (P.gpus_of m);
                "listed" );
        ]
        (fun (fn, outside, prepare) ->
          let call = prepare () in
          let prefix = strf "Rig_amd_amdgpu.%s: called from" fn in
          let answer () =
            match call () with
            | r -> r
            | exception Invalid_argument why when String.starts_with ~prefix why
              ->
                "refused"
          in
          equal ~msg:"inside the lock" string "refused"
            (Rig_support.inside_lock answer);
          equal ~msg:"outside" string outside (answer ()));
    ]

(* The context save area KFD requires (kfd_queue.c): each die's [cwsr_size],
   then a debugger area of 32 bytes per wave rounded up to 64, the whole rounded
   up to a page. Its waves are 32 per compute unit of a die from GFX 10.1;
   before, 40 per compute unit up to 512 per shader engine of the GPU. *)
let save_area =
  let result_int =
    Testable.make
      ~pp:(fun ppf -> function
        | Ok n -> Format.fprintf ppf "Ok %d" n
        | Error e -> Format.fprintf ppf "Error %S" e)
      ~equal:( = )
  in
  let at root = P.save_area_at root "0000:c1:00.0" in
  group "save area"
    [
      test "an R9700's: 2048 waves of 64 compute units" (fun () ->
          equal result_int
            (Ok (30699520 + (2048 * 32)))
            (P.save_area_at (r9700 ()) "0000:05:00.0"));
      test "an MI300X's: 1520 waves on each of its 8 dies, rounded to a page"
        (fun () ->
          let die = 17965000 + (1520 * 32) in
          equal result_int
            (Ok (((8 * die) + 4095) / 4096 * 4096))
            (at (mi300x ())));
      test "an MI210's: 4096 waves, 512 for each of 8 engines" (fun () ->
          equal result_int (Ok (9043968 + (4096 * 32))) (at (mi210 ())));
      test "a GPU the driver holds no node of has none" (fun () ->
          equal result_int
            (Error "0000:05:00.0 is not held by the amdgpu driver")
            (P.save_area_at
               (tree "unheld" (functions r9700_functions))
               "0000:05:00.0"));
    ]

(* The work-group processors of each shader array, engines numbered across dies.
   The render node's bitmap holds the first die's compute units, engine by
   engine (four ints an engine, an int an array); a later die's arrays have
   every one of their compute units set. On GFX10 on a work-group processor is a
   pair of compute units, both active. *)

let bitmap ~bits =
  Gen.with_pp
    (fun ppf cus ->
      Format.fprintf ppf "[%s]"
        (String.concat "; " (Array.to_list (Array.map (strf "0x%x") cus))))
    Gen.(
      map Array.of_list
        (list ~size:(constant 16) (int_range 0 ((1 lsl bits) - 1))))

let wgps =
  Testable.make
    ~pp:(fun ppf a ->
      Format.fprintf ppf "[%s]"
        (String.concat "; "
           (Array.to_list
              (Array.map
                 (fun e ->
                   "["
                   ^ String.concat "; "
                       (Array.to_list (Array.map (strf "0x%x") e))
                   ^ "]")
                 a))))
    ~equal:( = )

let mi300x_gpu =
  {
    Gpu.target = (9, 4, 2);
    gc = (9, 4, 3);
    sdma = (4, 4, 2);
    xccs = 8;
    shader_engines = 4;
    compute_units = 38;
    array_units = 10;
    scratch_slots = 32;
  }

let r9700_gpu =
  {
    Gpu.target = (12, 0, 1);
    gc = (12, 0, 1);
    sdma = (7, 0, 1);
    xccs = 1;
    shader_engines = 4;
    compute_units = 64;
    array_units = 8;
    scratch_slots = 32;
  }

(* Bit [w] of a GFX10 array's processors: compute units [2w] and [2w + 1]. *)
let pairs c =
  List.fold_left
    (fun m w -> if (c lsr (2 * w)) land 3 = 3 then m lor (1 lsl w) else m)
    0 (List.init 16 Fun.id)

let processors =
  group "processors"
    [
      prop "an MI300X's 32 engines: die 0's from the bitmap, the others all set"
        (bitmap ~bits:10) (fun cus ->
          let expected =
            Array.init 32 (fun e ->
                [| (if e < 4 then cus.(4 * e) else 0x3ff) |])
          in
          equal wgps expected (P.wgps_of mi300x_gpu ~arrays:1 ~per_array:10 cus));
      prop "an R9700's processors are its arrays' pairs of active compute units"
        (bitmap ~bits:8) (fun cus ->
          let expected =
            Array.init 4 (fun e ->
                Array.init 2 (fun a -> pairs cus.((4 * e) + a)))
          in
          equal wgps expected (P.wgps_of r9700_gpu ~arrays:2 ~per_array:8 cus));
    ]

let names =
  group "names"
    [
      test "GPUs are named AMD, AMD:1, ..." (fun () ->
          equal (list string)
            [ "AMD"; "AMD:1"; "AMD:12" ]
            (List.map (fun i -> (P.gpu i).name) [ 0; 1; 12 ]));
      test "a negative GPU is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"gpu") (fun () -> P.gpu (-1)));
      test "constructing an opener reads no machine files" (fun () ->
          let o = P.gpu_under ~root:"no-such-directory" max_int in
          equal string ("AMD:" ^ string_of_int max_int) o.name;
          is_error (Rig_gpu_support.opened o));
      test "a GPU past the machine's is refused, naming their number" (fun () ->
          let n = counted () in
          match Rig_gpu_support.opened (P.gpu n) with
          | Ok _ -> fail "opened a GPU past the machine's"
          | Error why ->
              equal string
                (Printf.sprintf "no GPU %d; the machine has %d AMD GPUs" n n)
                why);
    ]

(* A child forked while another thread of its parent opens a GPU waits for
   nothing of that open. The thread reads a machine whose GPU's id is a pipe: it
   is inside the read once the pipe opens for writing, until the pipe closes. *)
let forked_beside () =
  Rig_support.needs_fork ();
  let held = r9700 () and other = r9700 () in
  let id = Filename.concat held (nodes ^ "1/gpu_id") in
  Sys.remove id;
  Unix.mkfifo id 0o600;
  let open_ root () = Rig_gpu_support.opened (P.gpu_under ~root 0) in
  let thread = Thread.create (fun () -> ignore (open_ held ())) () in
  let pipe = Unix.openfile id [ O_WRONLY ] 0 in
  (* The open may read the id again: it is gone by then, so no read waits for a
     writer. *)
  let finally () =
    Sys.remove id;
    Unix.close pipe;
    Thread.join thread
  in
  Fun.protect ~finally @@ fun () ->
  let answer () = Result.map ignore (open_ other ()) in
  contains
    ~sub:(Filename.concat other "dev/kfd")
    (require_error (Rig_support.fork_result ~what:"an open" answer))

(* An open reads the machine's files under its root: the GPUs listed there, read
   at its first open and kept, and the kernel driver's files. *)
let opening =
  let refusal ?(root = "/") i =
    match Rig_gpu_support.opened (P.gpu_under ~root i) with
    | Ok _ -> fail "a GPU opened"
    | Error why -> why
  in
  let display bus = functions [ (bus, "0x1002", "0x030000") ] in
  group "opening"
    [
      test "buses reads the machine's files at each call" (fun () ->
          let root = tree "growing" (display "0000:05:00.0") in
          equal (list string) [ "0000:05:00.0" ] (listed ~root ());
          add root (display "0000:c1:00.0");
          equal (list string)
            [ "0000:05:00.0"; "0000:c1:00.0" ]
            (listed ~root ()));
      test "a GPU the driver does not hold is refused" (fun () ->
          let root = tree "unheld-open" (functions r9700_functions) in
          contains ~sub:"not held by the amdgpu driver" (refusal ~root 0));
      test "a file the open cannot open is named" (fun () ->
          let root = r9700 () in
          contains ~sub:(Filename.concat root "dev/kfd") (refusal ~root 0));
      test "the GPUs under a root are read at its first open and kept"
        (fun () ->
          let root = tree "kept" (display "0000:05:00.0") in
          ignore (refusal ~root 0 : string);
          add root (display "0000:c1:00.0");
          equal int ~msg:"the GPUs listed" 2 (counted ~root ());
          equal string "no GPU 1; the machine has 1 AMD GPUs" (refusal ~root 1));
      test "a child forked while a thread opens a GPU opens one" forked_beside;
    ]

let () =
  exit
    (run "rig_amd_amdgpu"
       [
         numbering;
         facts;
         memory;
         held;
         inside_lock;
         save_area;
         processors;
         names;
         opening;
       ])
