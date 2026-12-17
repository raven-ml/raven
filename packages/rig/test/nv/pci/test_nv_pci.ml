(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GPUs numbered on machines that fixture trees show, and the opens that answer
   before a GPU is touched. *)

open Windtrap

let strf = Printf.sprintf

module Tree = Rig_pci_support.Tree

let mib = Rig_pci_support.mib

(* What [call ()], a call of [Rig_nv_pci]'s [fn], answers: ["error"] for
   [Error], ["refused"] for the [Invalid_argument] of a call inside a lock
   that names [fn]. *)
let answer fn call =
  let prefix = strf "Rig_nv_pci.%s: called from" fn in
  match call () with
  | Ok () -> "ok"
  | Error _ -> "error"
  | exception Invalid_argument why when String.starts_with ~prefix why ->
      "refused"

(* A machine whose NVIDIA GPUs are a display controller and a 3D controller,
   beside an NVIDIA audio function and another vendor's GPU, listed out of bus
   order. *)
let machine () =
  let fn bus vendor class_ = { (Tree.gpu bus) with vendor; class_ } in
  Tree.make
    [
      fn "0000:83:00.0" 0x10de 0x030200;
      fn "0000:03:00.1" 0x10de 0x040300;
      fn "0000:03:00.0" 0x10de 0x030000;
      fn "0000:01:00.0" 0x1002 0x030000;
    ]

(* An open on a machine, refused or not, keeps nothing of the machine once
   the process drops it: the GC takes it. *)
let[@inline never] open_dropped w =
  let machine = Rig_pci.Machine.at (Tree.make []) in
  Weak.set w 0 (Some machine);
  ignore (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))

let test_dropped () =
  let w = Weak.create 1 in
  open_dropped w;
  Gc.full_major ();
  equal ~msg:"the machine still alive" bool false (Weak.check w 0)

let numbering =
  group "numbering"
    [
      test "GPUs are NVIDIA's display and 3D controllers in bus order"
        (fun () ->
          let machine = Rig_pci.Machine.at (machine ()) in
          equal
            (result (list string) string)
            (Ok [ "0000:03:00.0"; "0000:83:00.0" ])
            (Rig_nv_pci.buses ~machine ());
          equal (result int string) (Ok 2) (Rig_nv_pci.count ~machine ()));
      test "a machine with no PCI functions has no GPU" (fun () ->
          let machine = Rig_pci.Machine.at (Tree.make []) in
          equal
            (result (list string) string)
            (Ok []) (Rig_nv_pci.buses ~machine ());
          equal (result int string) (Ok 0) (Rig_nv_pci.count ~machine ()));
      test "a machine whose functions cannot be listed says why" (fun () ->
          let machine = Rig_pci_support.unlisted () in
          equal (result int string) (Error Rig_pci_support.unlisted_why)
            (Rig_nv_pci.count ~machine ());
          let why =
            require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))
          in
          equal string ("NV-PCI: " ^ Rig_pci_support.unlisted_why) why);
      cases "GPUs are named by number" ~id:fst
        [
          ("0", (0, "NV-PCI")); ("1", (1, "NV-PCI:1")); ("12", (12, "NV-PCI:12"));
        ]
        (fun (_, (i, name)) ->
          equal string name (Rig_nv_pci.gpu i).name);
      test "a machine the process dropped is collected after an open on it"
        test_dropped;
    ]

let opening =
  group "opening"
    [
      test "an open past the last GPU names the GPU and the count" (fun () ->
          let machine = Rig_pci.Machine.at (machine ()) in
          match Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 2) with
          | Ok _ -> fail "GPU 2 opened"
          | Error why ->
              equal string "NV-PCI:2: no such function; NV-PCI drives 2 here" why);
      test "a GPU past the last is an error to detach, attach or reset"
        (fun () ->
          let n = require_ok (Rig_nv_pci.count ()) in
          is_error ~msg:"detach" (Rig_nv_pci.detach n);
          is_error ~msg:"attach" (Rig_nv_pci.attach n);
          let machine = Rig_pci.Machine.at (machine ()) in
          is_error ~msg:"reset" (Rig_nv_pci.reset ~machine 2));
      cases "a negative GPU number raises" ~id:fst
        [
          ("gpu", fun () -> ignore (Rig_nv_pci.gpu (-1)));
          ("detach", fun () -> ignore (Rig_nv_pci.detach (-1)));
          ("attach", fun () -> ignore (Rig_nv_pci.attach (-1)));
          ("reset", fun () -> ignore (Rig_nv_pci.reset (-1)));
        ]
        (fun (_, f) -> raises_match Exn.invalid_arg f);
      cases
        "a call inside a lock of its thread's raises naming it, changing \
         nothing"
        ~id:fst
        (let on () = Rig_pci.Machine.at (machine ()) in
         let past () = require_ok (Rig_nv_pci.count ()) in
         [
           ( "gpu",
             fun () ->
               Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine:(on ()) 2)
               |> Result.map ignore );
           ( "detach",
             fun () -> Rig_nv_pci.detach (past ()) |> Result.map ignore );
           ("attach", fun () -> Rig_nv_pci.attach (past ()));
           ("reset", fun () -> Rig_nv_pci.reset ~machine:(on ()) 2);
           ( "report",
             fun () ->
               Rig_nv_pci.report ~firmware:[] ~chip:0 ~vbios:""
               |> Result.map ignore );
         ])
        (fun (fn, call) ->
          let inside = Rig_support.inside_lock (fun () -> answer fn call) in
          equal ~msg:"inside the lock" string "refused" inside;
          equal ~msg:"once it is given back" string "error" (answer fn call));
    ]

(* The pinned firmware, where the NV suites find it ({!Rig_nv_support}): an
   open reaches the GPU's boot only with it. *)
let firmware () =
  match Rig_nv_support.firmware () with
  | Some dirs -> dirs
  | None ->
      skip
        ~reason:
          "needs NVIDIA's firmware: in RIG_NV_PCI_FIRMWARE's directories, \
           rig's firmware directory or /lib/firmware"
        ()

(* Boot reports *)

let rom name =
  In_channel.with_open_bin
    (Filename.concat "fixtures" name)
    In_channel.input_all

(* NV_PMC_BOOT_42: the architecture in bits 29:24, the implementation in bits
   23:20; GA100, AD100 and GB200 are architectures 0x17, 0x19 and 0x1b
   (nv_ref.h). *)
let boot42 ~arch ~impl = (arch lsl 24) lor (impl lsl 20)

let found =
  Testable.contramap
    (fun (i : Rig_nv_pci.image) -> (i.file, i.found))
    (pair string (option string))

(* The files the preamble lists for each family. *)
let gsp = "nvidia/ga102/gsp/gsp-570.144.bin"

let files = function
  | `Ampere ->
      [
        gsp;
        "nvidia/ga102/gsp/bootloader-570.144.bin";
        "nvidia/ga102/gsp/booter_load-570.144.bin";
        "nvidia/ga102/gsp/booter_unload-570.144.bin";
      ]
  | `Ada ->
      [
        gsp;
        "nvidia/ad102/gsp/bootloader-570.144.bin";
        "nvidia/ad102/gsp/booter_load-570.144.bin";
        "nvidia/ad102/gsp/booter_unload-570.144.bin";
      ]
  | `Blackwell ->
      [
        gsp;
        "nvidia/gb202/gsp/bootloader-570.144.bin";
        "nvidia/gb202/gsp/fmc-570.144.bin";
      ]

let report ?(firmware = []) ?(vbios = rom "vbios.rom") ~arch ~impl () =
  Rig_nv_pci.report ~firmware ~chip:(boot42 ~arch ~impl) ~vbios

let reports =
  group "boot reports"
    [
      cases "a listed chip is named, with its family's files, none found"
        ~id:(fun (name, _, _, _) -> name)
        [
          ("GA102", 0x17, 2, `Ampere);
          ("GA107", 0x17, 7, `Ampere);
          ("AD102", 0x19, 2, `Ada);
          ("AD104", 0x19, 4, `Ada);
          ("GB202", 0x1b, 2, `Blackwell);
          ("GB207", 0x1b, 7, `Blackwell);
        ]
        (fun (name, arch, impl, family) ->
          let r = require_ok (report ~arch ~impl ()) in
          equal string name r.chip;
          equal (list found)
            (List.map
               (fun file -> { Rig_nv_pci.file; found = None })
               (files family))
            r.images);
      cases "an unlisted chip is an error naming it"
        ~id:(fun (name, _, _, _) -> name)
        [
          ("GA100", 0x17, 0, "GA100");
          ("GA105", 0x17, 5, "GA105");
          ("GB204", 0x1b, 4, "GB204");
          ("GH100", 0x18, 0, "architecture 0x18");
          ("TU102", 0x16, 2, "architecture 0x16");
        ]
        (fun (_, arch, impl, named) ->
          contains ~sub:named (require_error (report ~arch ~impl ())));
      test "only the architecture and implementation name the chip" (fun () ->
          let noise = 0xc00f_ff00 in
          let r =
            require_ok
              (Rig_nv_pci.report ~firmware:[] ~vbios:(rom "vbios.rom")
                 ~chip:(boot42 ~arch:0x19 ~impl:3 lor noise))
          in
          equal string "AD103" r.chip);
      cases "a VBIOS without what FWSEC needs is an error naming it"
        ~id:(fun (name, _) -> name)
        [
          ("vbios_no_bit.rom", "no BIT table");
          ("vbios_debug.rom", "no production FWSEC");
          ("vbios_no_mapper.rom", "no DMEM mapper");
        ]
        (fun (name, why) ->
          contains ~sub:why
            (require_error (report ~vbios:(rom name) ~arch:0x19 ~impl:2 ())));
      (* fixtures/vbios.py puts FWSEC's descriptor at 0x200 of the extension
         image at 1536, 812 bytes, then 512 bytes of code and 1024 of data. *)
      (let needed = 1536 + 0x200 + 812 + 0x200 + 0x400 in
       let full = rom "vbios.rom" in
       prop "a VBIOS cut before FWSEC's end is an error, never read past"
         (Gen.int_range 0 (String.length full))
         (fun n ->
           cover "cut before" (n < needed);
           cover "cut after" (n >= needed);
           let r = report ~vbios:(String.sub full 0 n) ~arch:0x17 ~impl:2 () in
           equal bool (n >= needed) (Result.is_ok r)));
      test "Blackwell reads no VBIOS" (fun () ->
          ignore (require_ok (report ~vbios:"" ~arch:0x1b ~impl:3 ())));
      test "a file with another digest is not found" (fun () ->
          let dir = Filename.temp_dir "rig_nv_pci" "" in
          let rec remove p =
            if Sys.is_directory p then begin
              Array.iter (fun f -> remove (Filename.concat p f)) (Sys.readdir p);
              Sys.rmdir p
            end
            else Sys.remove p
          in
          Fun.protect ~finally:(fun () -> remove dir) @@ fun () ->
          List.iter
            (fun file ->
              let path = Filename.concat dir file in
              let rec mkdir d =
                if not (Sys.file_exists d) then begin
                  mkdir (Filename.dirname d);
                  Sys.mkdir d 0o755
                end
              in
              mkdir (Filename.dirname path);
              Out_channel.with_open_bin path (fun oc ->
                  output_string oc "not NVIDIA's firmware"))
            (files `Ada);
          let r = require_ok (report ~firmware:[ dir ] ~arch:0x19 ~impl:2 ()) in
          equal (list found)
            (List.map
               (fun file -> { Rig_nv_pci.file; found = None })
               (files `Ada))
            r.images);
      test
        "each file is found in the first directory that holds it with its \
         digest (RIG_NV_PCI_FIRMWARE)" (fun () ->
          let dirs = firmware () in
          let r =
            require_ok
              (report ~firmware:("/nonexistent" :: dirs) ~arch:0x19 ~impl:2 ())
          in
          let holds dir file = Sys.file_exists (Filename.concat dir file) in
          List.iter
            (fun (i : Rig_nv_pci.image) ->
              let first = List.find_opt (fun d -> holds d i.file) dirs in
              equal (option string)
                (Option.map (fun d -> Filename.concat d i.file) first)
                i.found)
            r.images);
    ]

(* Stopping *)

let gpus () =
  Rig_pci.Driver.make ~name:"NV-PCI" ~memory_bar:(Some 1)
    ~siblings:Remove
    ~nodes:(fun ~root:_ _ -> [])
    ~unreleased:(fun ~root:_ _ -> None)
    ~teardown_ms:0 ~reset:Rig_pci.Function.reset
    ~ready:(fun _ -> Ok ())
    (fun (id : Rig_pci.Machine.id) ->
      Rig_nv.is_gpu ~vendor:id.vendor ~class_:id.class_)

let hold g m =
  Rig_pci.Driver.open_ g m 0 (fun h _ ->
      Rig_pci.Driver.set_stop h (fun () -> `Clean);
      Ok h)

let state =
  Testable.contramap
    (function `Stopped -> "`Stopped" | `Unknown -> "`Unknown")
    string

(* Booted GPUs

   A GPU whose GSP runs, its protected region of memory (WPR2) up, is reset by
   an open when no process holds it, however the last one let go of it, and is
   refused while one does. A child of the suite takes the GPU of a fixture tree,
   whose BAR 0 reads an AD102 with WPR2 up. The tree's reset file records a
   reset and clears nothing, so the open answers that the firmware outlived
   it. *)

let gpu_bus = "0000:03:00.0"
let taking = "--take"

(* The GPU's BARs as an NVIDIA GPU's: registers in BAR 0, 16 MiB; memory in BAR
   1, 256 MiB; BAR 3. *)
let bars =
  Tree.
    [
      Mem32 (0xfa00_0000, 16 * mib);
      Mem64 (0x7c_0000_0000, 256 * mib);
      Mem64 (0x7d_0000_0000, 32 * mib);
    ]

(* The window of BAR 0 where the GPU shows its VBIOS (NV_PROM_DATA). *)
let prom = 0x300000

(* [poke root r s] writes [s] at [r] of BAR 0 of the tree [root]'s GPU. *)
let poke root r s =
  let file =
    Filename.concat root (strf "sys/bus/pci/devices/%s/resource0" gpu_bus)
  in
  let fd = Unix.openfile file [ O_WRONLY ] 0 in
  ignore (Unix.lseek fd r SEEK_SET);
  ignore (Unix.write_substring fd s 0 (String.length s));
  Unix.close fd

(* [fixture ~booted ~memory ()] is a tree whose GPU's GSP runs if [booted],
   whose firmware wrote [memory] bytes as its memory size otherwise. *)
let fixture ?(booted = true) ?(memory = 0) () =
  if not Rig_pci_support.on_linux then
    skip ~reason:"flock on a function's file needs Linux" ();
  let root =
    Tree.make
      [ { (Tree.gpu gpu_bus) with vendor = 0x10de; class_ = 0x030000; bars } ]
  in
  let device = strf "sys/bus/pci/devices/%s/" gpu_bus in
  let write = poke root in
  let set32 r x =
    let b = Bytes.create 4 in
    Bytes.set_int32_le b 0 (Int32.of_int x);
    write r (Bytes.to_string b)
  in
  (* NV_PMC_BOOT_42: architecture 0x19 (Ada), implementation 2. *)
  set32 0xa00 ((0x19 lsl 24) lor (2 lsl 20));
  (* NV_PFB_PRI_MMU_WPR2_ADDR_HI *)
  if booted then set32 0x1fa828 0x7ff
  else begin
    (* The GPU's own boot done: its progress unlocked, then completed. Its VBIOS
       in the PROM window. *)
    set32 0x118128 1;
    set32 0x118234 0xff;
    write prom (rom "vbios.rom");
    (* NV_PGC6_AON_SECURE_SCRATCH_GROUP_42: the memory in MiB. *)
    set32 0x1183a4 (memory / mib)
  end;
  Tree.add root (device ^ "reset") "";
  root

let resets root =
  let file =
    Filename.concat root (strf "sys/bus/pci/devices/%s/reset" gpu_bus)
  in
  In_channel.with_open_bin file In_channel.input_all

(* [stop g m] opens GPU 0 of [m] through [g] and stops it. *)
let stop g m = Result.map Rig_pci.Driver.stop (hold g m)

(* With [how] ["kill"] the child dies by SIGKILL holding the GPU, having
   allocated nothing; with ["hold"] it says "holding" and holds it until its
   standard input closes. *)
let take how root =
  let m = Rig_pci.Machine.at root in
  match Rig_pci.Function.take m gpu_bus with
  | Error why ->
      prerr_endline why;
      exit 2
  | Ok _ when how = "kill" -> Unix.kill (Unix.getpid ()) Sys.sigkill
  | Ok _ ->
      print_endline "holding";
      ignore (In_channel.input_all stdin);
      exit 0

(* [child how root] starts [take how root]: its pid, the pipe on its standard
   input and its standard output. *)
let child how root =
  let exe = Sys.executable_name in
  let input, feed = Unix.pipe ~cloexec:true () in
  let said, output = Unix.pipe ~cloexec:true () in
  let pid =
    Unix.create_process exe
      [| exe; taking; how; root |]
      input output Unix.stderr
  in
  Unix.close input;
  Unix.close output;
  (pid, feed, said)

let ended pid =
  let status = ref None in
  let exited () =
    match Unix.waitpid [ WNOHANG ] pid with
    | 0, _ -> false
    | _, s ->
        status := Some s;
        true
  in
  Rig_support.reaping pid (fun () ->
      Rig_pci_support.poll "the child exits" exited);
  Option.get !status

let pp_status ppf = function
  | Unix.WEXITED c -> Format.fprintf ppf "exited %d" c
  | WSIGNALED s -> Format.fprintf ppf "killed by signal %d" s
  | WSTOPPED s -> Format.fprintf ppf "stopped by signal %d" s

let status = Testable.make ~pp:pp_status ~equal:( = )

(* The open after the child let go of the GPU [how] resets it. *)
let test_left how expected () =
  let root = fixture () in
  let pid, feed, said = child how root in
  Unix.close feed;
  Unix.close said;
  equal ~msg:"the child" status expected (ended pid);
  let machine = Rig_pci.Machine.at root in
  let why =
    require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))
  in
  equal ~msg:"reset" string "1" (resets root);
  contains ~msg:"the firmware outlived the reset" ~sub:"after its reset" why

(* The stop gives the GPU back without losing it: this process opens it again,
   and the open resets it. *)
let test_stopped_here () =
  let root = fixture () in
  let g = gpus () and machine = Rig_pci.Machine.at root in
  equal ~msg:"the stop" state `Stopped (require_ok (stop g machine));
  ignore (Rig_pci.Driver.stop (require_ok (hold g machine)));
  let why =
    require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))
  in
  equal ~msg:"reset" string "1" (resets root);
  contains ~msg:"the firmware outlived the reset" ~sub:"after its reset" why

(* A GPU whose WPR2 is still up after the open's reset is refused, and given
   back unlost: the next open resets it again. *)
let test_outlived () =
  let root = fixture () in
  let machine = Rig_pci.Machine.at root in
  let opened () =
    let why =
      require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))
    in
    let reset = resets root in
    Tree.add root (strf "sys/bus/pci/devices/%s/reset" gpu_bus) "";
    (reset, why)
  in
  let reset, why = opened () in
  equal ~msg:"reset" string "1" reset;
  contains ~msg:"refused"
    ~sub:"keeps its protected memory (WPR2) up after its reset" why;
  let reset, why = opened () in
  equal ~msg:"reset again" string "1" reset;
  contains ~msg:"refused again" ~sub:"after its reset" why

(* A reset that leaves WPR2 up fails, so that no driver is handed a GPU it
   cannot boot. *)
let test_reset_up () =
  let root = fixture () in
  let machine = Rig_pci.Machine.at root in
  let why = require_error (Rig_nv_pci.reset ~machine 0) in
  equal ~msg:"reset" string "1" (resets root);
  contains ~msg:"names WPR2"
    ~sub:"keeps its protected memory (WPR2) up after its reset" why

let test_held () =
  let root = fixture () in
  let pid, feed, said = child "hold" root in
  let line = In_channel.input_line (Unix.in_channel_of_descr said) in
  Fun.protect
    ~finally:(fun () ->
      Unix.close feed;
      ignore (ended pid))
    (fun () ->
      equal ~msg:"the child holds" (option string) (Some "holding") line;
      let machine = Rig_pci.Machine.at root in
      let why =
        require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0))
      in
      contains ~msg:"the take's reason" ~sub:"taken already" why;
      equal ~msg:"no reset" string "" (resets root))

(* A GPU whose GSP is down boots without a reset. Its open fails at the memory
   size its firmware should have written, before the GSP's memory is taken: it
   gives the GPU back as found, so the next open does not reset it either. *)
let test_failed_early () =
  let root = fixture ~booted:false () in
  let firmware = firmware () in
  let machine = Rig_pci.Machine.at root in
  for _ = 1 to 2 do
    let why =
      require_error
        (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine ~firmware 0))
    in
    contains ~msg:"refused" ~sub:"wrote no memory size" why
  done;
  equal ~msg:"no reset" string "" (resets root)

(* An open looks for each image in its caller's directories, then in rig's
   ($XDG_DATA_HOME/rig/firmware), then in /lib/firmware, and one that finds an
   image in none names them in that order. A machine whose /lib/firmware holds
   every image the AD102 boots with finds them all. *)
let ad102_images =
  [
    "nvidia/ga102/gsp/gsp-570.144.bin";
    "nvidia/ad102/gsp/bootloader-570.144.bin";
    "nvidia/ad102/gsp/booter_load-570.144.bin";
    "nvidia/ad102/gsp/booter_unload-570.144.bin";
  ]

let test_search () =
  let root = fixture ~booted:false () in
  if
    List.for_all
      (fun f -> Sys.file_exists (Filename.concat "/lib/firmware" f))
      ad102_images
  then skip ~reason:"/lib/firmware holds the AD102's images" ();
  let mine = Filename.concat root "mine" in
  let data = Filename.concat root "data" in
  let xdg = Sys.getenv_opt "XDG_DATA_HOME" in
  Unix.putenv "XDG_DATA_HOME" data;
  let why =
    Fun.protect
      ~finally:(fun () ->
        Unix.putenv "XDG_DATA_HOME" (Option.value xdg ~default:""))
      (fun () ->
        let machine = Rig_pci.Machine.at root in
        require_error
          (Rig_gpu_support.opened
             (Rig_nv_pci.gpu ~machine ~firmware:[ mine ] 0)))
  in
  contains ~msg:"the directories in order"
    ~sub:
      (strf "[%s, %s, /lib/firmware]" mine
         (Filename.concat data "rig/firmware"))
    why

(* A boot that fails once it took its memory

   The tree's GPU states 8 GiB of memory, which BAR 1 reaches the first 256 MiB
   of. Its registers keep what is written, so the falcon's first DMA never
   completes: the open fails at the DMA poll's bound, having taken the boot's
   system memory from the tree's huge pages, at the frames its page map gives
   from 64 GiB on, where this library places it, having written FWSEC to the
   GPU's memory, and having named a page of that system memory as the one the
   GPU reads to flush its writes there. A boot needs NVIDIA's firmware, which a
   test run cannot hold: its licence keeps it out of the repository, so the
   test runs where RIG_NV_PCI_FIRMWARE lists it. *)

let gpu_memory = 8 * 1024 * mib
let system_base = 64 * 1024 * mib
let u32 s off = Int32.to_int (String.get_int32_le s off) land 0xffff_ffff

let device_file root name =
  Filename.concat root (strf "sys/bus/pci/devices/%s/%s" gpu_bus name)

(* FWSEC in the GPU's memory: as fixtures/vbios.py lays it out, 512 bytes of
   code then 1024 of data, byte [k] of its image [k land 0xff], so the first
   page that starts 0, 1, ..., 255 in the first 16 MiB. *)
let imem = 0x200
let fwsec_size = imem + 0x400

let fwsec root =
  let ramp = String.init 256 Char.chr in
  In_channel.with_open_bin (device_file root "resource1") @@ fun ic ->
  let rec find at =
    if at >= 16 * mib then fail "no FWSEC in the GPU's memory"
    else begin
      In_channel.seek ic (Int64.of_int at);
      let s = really_input_string ic fwsec_size in
      if String.sub s 0 256 = ramp then s else find (at + 4096)
    end
  in
  find 0

(* The bus address the GPU flushes its writes to system memory by reading:
   NV_PFB_NISO_FLUSH_SYSMEM_ADDR holds its bits 39:8, _HI its bits 63:40
   (ga100/dev_fb.h). *)
let flush_page root =
  In_channel.with_open_bin (device_file root "resource0") @@ fun ic ->
  let reg r =
    In_channel.seek ic (Int64.of_int r);
    u32 (really_input_string ic 4) 0
  in
  (reg 0x100c40 lsl 40) lor (reg 0x100c10 lsl 8)

let memory_files root =
  Sys.readdir (Filename.concat root "dev/hugepages")
  |> Array.to_list
  |> List.filter (fun f -> not (String.contains f '.'))

(* The FRTS region is the 1 MiB below the 1 MiB VGA workspace at the end of the
   GPU's memory (kgspCalculateFbLayout_TU102). FWSEC's DMEM mapper, at 0x80 of
   its data, takes the FRTS command (0x15) at 0x2c, and its input buffer, at
   0x100 of the data, FWSECLIC_FRTS_CMD: version 1 and size 24 of the VBIOS
   read, from the GPU's ROM (flags 2), then version 1 and size 20 of the region,
   its offset in 4 KiB units, 1 MiB in 4 KiB units (0x100), in the GPU's memory
   (2). The descriptor's last signature, 384 bytes of 0x22, is in place at 0x200
   of the data. *)
let test_failed_boot () =
  let root = fixture ~booted:false ~memory:gpu_memory () in
  let firmware = firmware () in
  let machine = Rig_pci.Machine.at root in
  let page = Rig_pci.Machine.page machine in
  let first_frame = 0x10_0000 in
  let frames = 256 * mib / page in
  Tree.pagemap root ~page system_base
    (List.init frames (fun i -> first_frame + i));
  let why =
    require_error
      (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine ~firmware 0))
  in
  contains ~msg:"the falcon failed" ~sub:"DMA" why;
  let f = fwsec root in
  let frts = gpu_memory - (2 * mib) in
  equal ~msg:"the mapper's command" int 0x15 (u32 f (imem + 0x80 + 0x2c));
  let c = imem + 0x100 in
  equal ~msg:"the FRTS command" (list int)
    [ 1; 24; 2; 1; 20; frts lsr 12; 0x100; 2 ]
    (List.map
       (fun off -> u32 f (c + off))
       [ 0; 4; 0x14; 0x18; 0x1c; 0x20; 0x24; 0x28 ]);
  equal ~msg:"the signature" string (String.make 384 '\x22')
    (String.sub f (imem + 0x200) 384);
  (* A reset leaves the flush page at 0, which the GPU cannot read. *)
  let flush = flush_page root in
  let base = first_frame * page in
  at_least ~msg:"the flush page, in the boot's memory" int ~than:base flush;
  less ~msg:"the flush page, in the boot's memory" int
    ~than:(base + (frames * page))
    flush;
  equal ~msg:"the flush page's offset in its page" int 0 (flush mod page);
  let command =
    In_channel.with_open_bin (device_file root "config") @@ fun ic ->
    In_channel.seek ic 4L;
    Char.code (input_char ic)
  in
  equal ~msg:"bus mastering" int 0 (command land 0x4);
  equal ~msg:"system memory left" (list string) [] (memory_files root);
  (* The next open resets the GPU, then fails at the VBIOS, which the test
     erases: one that found the images, in rig's firmware directory or in
     /lib/firmware, would boot and wait out the falcon's poll again. *)
  equal ~msg:"no reset before the next open" string "" (resets root);
  poke root prom (String.make (String.length (rom "vbios.rom")) '\000');
  ignore (require_error (Rig_gpu_support.opened (Rig_nv_pci.gpu ~machine 0)));
  equal ~msg:"the next open's reset" string "1" (resets root)

let booted =
  group "booted GPUs"
    [
      test
        "a GPU whose holder died before allocating memory is reset by the next \
         open (SIGKILL in a child)"
        (test_left "kill" (WSIGNALED Sys.sigkill));
      test "a GPU this process stopped opens again, its open resetting it"
        test_stopped_here;
      test
        "a GPU whose WPR2 is up after the open's reset is refused, and reset \
         again by the next open"
        test_outlived;
      test "a reset that leaves WPR2 up is an error naming it" test_reset_up;
      test "a GPU another process holds is refused, never reset (a child holds)"
        test_held;
      test
        "an open that fails before the GSP's memory is taken gives the GPU \
         back unreset (RIG_NV_PCI_FIRMWARE)"
        test_failed_early;
      test
        "an open looks for images in its caller's directories, then rig's, \
         then /lib/firmware"
        test_search;
    ]

(* The falcon's DMA poll waits out its bound before the boot fails. *)
let failed_boot =
  group "a failed boot"
    [
      test
        "a boot that fails stops the GPU: FWSEC was set up for its memory, its \
         flush page named, bus mastering is off, its system memory given back, \
         and it is reset by the next open (RIG_NV_PCI_FIRMWARE)"
        test_failed_boot;
    ]

(* A GPU of this machine *)

(* The driver bound to the function at [bus] of this machine, if any. *)
let driver bus =
  match
    Unix.readlink (Filename.concat "/sys/bus/pci/devices" bus ^ "/driver")
  with
  | link -> Some (Filename.basename link)
  | exception Unix.Unix_error _ -> None

(* GPU 0 of this machine, opened by its driver alone, for [f], then stopped. It
   skips without the firmware or a GPU 0 free of its kernel driver: an open
   refuses a GPU a kernel driver holds. *)
let with_gpu f =
  let firmware = firmware () in
  (match Rig_nv_pci.buses () with
  | Error why -> skip ~reason:why ()
  | Ok [] -> skip ~reason:"this machine has no NVIDIA GPU" ()
  | Ok (bus :: _) -> (
      match driver bus with
      | Some d when d <> "vfio-pci" ->
          skip ~reason:(strf "GPU 0 (%s) is bound to %s" bus d) ()
      | _ -> ()));
  let g =
    require_ok ~pp:Format.pp_print_string
      (Rig_gpu_support.opened (Rig_nv_pci.gpu ~firmware 0))
  in
  Fun.protect ~finally:(fun () -> Rig_nv.stop g ~fault:None) (fun () -> f g)

(* An exception at any allocation of a sleep, which handles the GSP's events,
   leaves the GSP's lock free: the stop, whose unload calls the GSP, returns. *)
let test_interrupted_sleep () =
  with_gpu @@ fun g ->
  let sleep () =
    Rig_nv.sleep g ~seen:(Rig_nv_support.signaled g) ~still_ms:1
  in
  let rec from n = if Rig_support.interrupted n sleep then from (n + 1) in
  from 1

let this_machine =
  group "this machine's GPU"
    [
      test
        "an exception at any allocation of a sleep leaves the GSP's lock free \
         (RIG_NV_PCI_FIRMWARE)"
        test_interrupted_sleep;
    ]

let () =
  match Sys.argv with
  | [| _; arg; how; root |] when arg = taking -> take how root
  | _ ->
      exit
        (run "rig_nv_pci"
           [ numbering; opening; reports; booted; failed_boot; this_machine ])
