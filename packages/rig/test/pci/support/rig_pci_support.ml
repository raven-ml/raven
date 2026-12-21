(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let strf = Printf.sprintf

(* Sizes and addresses *)

let kib = 1024
let mib = 1 lsl 20
let gib = 1 lsl 30
let huge = 2 * mib
let round_up n a = (n + a - 1) / a * a
let is_pow2 n = n > 0 && n land (n - 1) = 0

let pow2_floor n =
  let rec go p = if p > n / 2 then p else go (2 * p) in
  go 1

let pp_hex ppf x = Format.fprintf ppf "0x%x" x

let hex =
  Testable.with_compare Int.compare (Testable.make ~pp:pp_hex ~equal:Int.equal)

(* The end of the main thread's stack, which Linux places at the top of the
   process's addresses, less a random gap: from /proc/self/maps, whose lines
   start [START-END ] in hexadecimal. *)
let stack_end () =
  match In_channel.with_open_bin "/proc/self/maps" In_channel.input_all with
  | exception Sys_error _ -> None
  | maps ->
      String.split_on_char '\n' maps
      |> List.find_map (fun line ->
          if not (String.ends_with ~suffix:"[stack]" line) then None
          else
            match (String.index_opt line '-', String.index_opt line ' ') with
            | Some dash, Some space when dash < space ->
                int_of_string_opt
                  ("0x" ^ String.sub line (dash + 1) (space - dash - 1))
            | _ -> None)

(* 1 TiB, or an eighth of the addresses where that is less, as on riscv64's Sv39
   and arm64's 39-bit layouts, whose 256 or 512 GiB end below 1 TiB. *)
let free_base =
  let tib = 0x100_0000_0000 in
  match stack_end () with
  | Some top -> min tib (top / 8 / gib * gib)
  | None -> tib

let largest_gap lo hi live =
  let sorted = List.sort compare live in
  let at, gap =
    List.fold_left
      (fun (at, gap) (a, n) -> (a + n, max gap (a - at)))
      (lo, 0) sorted
  in
  max gap (hi - at)

let fits ~gap ~div n a =
  n <= gap
  && a <= gap - n
  &&
  let m = n + a in
  m <= gap - (m / div)

(* [gap - gap / (div + 1)] is within a few of the answer. *)
let room ~div gap =
  let fits m = m <= gap - (m / div) in
  let rec down m = if fits m then m else down (m - 1) in
  let rec up m = if fits (m + 1) then up (m + 1) else m in
  up (down (gap - (gap / (div + 1))))

let on_linux = Sys.file_exists "/sys/bus/pci/devices"

let needs_take () =
  Option.iter (fun reason -> skip ~reason ()) Rig_pci.Function.refusal

external linux : unit -> bool = "rig_pci_test_linux"

let linux = linux ()
let flocks = not Sys.win32

external ofd_locks : unit -> bool = "rig_pci_test_ofd_locks"

let ofd_locks = ofd_locks ()

let poll_result what f =
  let rec loop () =
    match f () with
    | Some v -> v
    | None ->
        Unix.sleepf 0.0005;
        loop ()
  in
  match loop () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      prerr_endline ("waiting until " ^ what);
      Printexc.raise_with_backtrace e bt

let poll what f = poll_result what (fun () -> if f () then Some () else None)

(* This machine's GPUs *)

let this_gpus () =
  match Rig_pci.Machine.functions Rig_pci.Machine.this with
  | Error why -> failwith why
  | Ok ids ->
      List.filter (fun (id : Rig_pci.Machine.id) -> id.class_ lsr 16 = 0x03) ids

(* Process memory and far machines *)

external memory : int -> int = "rig_pci_test_memory"
external far : int -> int -> int = "rig_pci_test_far"
external break : int -> unit = "rig_pci_test_far_break"
external break_at : int -> int -> unit = "rig_pci_test_far_break_at"
external hold : int -> unit = "rig_pci_test_far_hold"
external waiting : int -> bool = "rig_pci_test_far_waiting"
external let_go : int -> unit = "rig_pci_test_far_let_go"
external log : int -> (bool * int * int) list = "rig_pci_test_far_log"

let unlisted_why = "far: the link broke"

let unlisted () =
  let page = 4096 in
  let tr = far 0 page in
  break tr;
  Rig_pci.Machine.make ~name:"unlisted"
    {
      transport = Rig_pci.Window.unsafe_transport tr;
      page;
      functions = (fun () -> Error unlisted_why);
      take = (fun _ -> Windtrap.fail "unlisted: a take");
      reserve = (fun ~base:_ _ -> Windtrap.fail "unlisted: a reservation");
    }

(* Page tables in a fake format *)

module Tables = struct
  open Rig_pci

  type memory = {
    entries : (int, int64) Hashtbl.t;
    mutable zeroed : (int * int) list;
    mutable unflushed : int;
    mutable touches : int;
    mutable confirms : bool;
  }

  let memory () =
    {
      entries = Hashtbl.create 64;
      zeroed = [];
      unflushed = 0;
      touches = 0;
      confirms = true;
    }

  let shifts = [| 39; 30; 21; 12 |]
  let leaf = 3
  let large l = l >= 1
  let address_mask = 0xF_FFFF_FFFF_F000
  let bit b i = if b then 1 lsl i else 0

  let target_code = function
    | Page_table.Gpu -> 0
    | System -> 4
    | Peer i -> 8 lor ((i land 15) lsl 52)

  let target_of e =
    match e land 12 with
    | 0 -> Page_table.Gpu
    | 4 -> System
    | _ -> Peer ((e lsr 52) land 15)

  let entry_at m table i =
    Option.value ~default:0L (Hashtbl.find_opt m.entries (table + (8 * i)))

  let format m =
    let touch () = m.touches <- m.touches + 1 in
    let set table i e =
      touch ();
      Hashtbl.replace m.entries (table + (8 * i)) (Int64.of_int e);
      m.unflushed <- m.unflushed + 1
    in
    {
      Page_table.levels = [ 12; 21; 30; 39 ];
      bits = 48;
      pa_bits = 52;
      first = 0;
      set_table = (fun ~level:_ ~table i ~child -> set table i (child lor 1));
      set_page =
        (fun ~level:_ ~table i ~pa tg ~uncached ~snooped ~fragment ->
          set table i
            (pa lor 3 lor target_code tg lor bit uncached 4 lor bit snooped 5
            lor ((fragment land 63) lsl 6)));
      clear = (fun ~level:_ ~table i -> set table i 0);
      large = (fun ~level -> large level);
      zero =
        (fun pa n ->
          touch ();
          m.zeroed <- (pa, n) :: m.zeroed;
          Hashtbl.filter_map_inplace
            (fun k e -> if k >= pa && k < pa + n then None else Some e)
            m.entries);
      flush =
        (fun () ->
          touch ();
          m.unflushed <- 0;
          m.confirms);
    }

  type entry = {
    va : int;
    level : int;
    pa : int;
    target : Page_table.target;
    uncached : bool;
    snooped : bool;
    fragment : int;
  }

  let pp_target ppf t =
    Format.pp_print_string ppf
      (match t with
      | Page_table.Gpu -> "gpu"
      | System -> "system"
      | Peer i -> "peer " ^ string_of_int i)

  let target = Testable.make ~pp:pp_target ~equal:( = )

  let pp_entry ppf e =
    Format.fprintf ppf "{va 0x%x; level %d; pa 0x%x; %a%s%s; fragment %d}" e.va
      e.level e.pa pp_target e.target
      (if e.uncached then " uncached" else "")
      (if e.snooped then " snooped" else "")
      e.fragment

  let entry = Testable.make ~pp:pp_entry ~equal:( = )

  let walk m t =
    let pages = ref [] and tables = ref [] in
    let rec go table level va =
      tables := table :: !tables;
      for i = 0 to 511 do
        let e = Int64.to_int (entry_at m table i) in
        let va = va + (i lsl shifts.(level)) in
        if e land 1 = 0 then ()
        else if level = leaf || e land 2 <> 0 then
          pages :=
            {
              va;
              level;
              pa = e land address_mask;
              target = target_of e;
              uncached = e land 16 <> 0;
              snooped = e land 32 <> 0;
              fragment = (e lsr 6) land 63;
            }
            :: !pages
        else go (e land address_mask) (level + 1) va
      done
    in
    go (Page_table.root t) 0 (Page_table.base t);
    (List.rev !pages, List.rev !tables)
end

(* Page tables in a buffer *)

module Buffer_tables = struct
  open Rig_pci

  let memory = gib
  let boot = mib
  let tables_end = boot + (2 * mib)
  let pages = [ (2 * mib, 2 * mib); (4 * kib, 4 * kib) ]

  type entries =
    (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Array1.t

  let entries () : entries =
    let b =
      Bigarray.Array1.create Bigarray.int64 Bigarray.c_layout (tables_end / 8)
    in
    Bigarray.Array1.fill b 0L;
    b

  let set (b : entries) table i e =
    Bigarray.Array1.set b ((table lsr 3) + i) (Int64.of_int e)

  (* Memory past the tables holds no entries and is not kept. *)
  let zero (b : entries) pa n =
    if pa < tables_end then
      for i = pa lsr 3 to ((pa + n) lsr 3) - 1 do
        Bigarray.Array1.set b i 0L
      done

  let large ~level = level >= 2
  let levels = [ 12; 21; 30; 39 ]
  let bits = 48

  let create space =
    let b = entries () in
    let format =
      {
        Page_table.levels;
        bits;
        pa_bits = bits;
        first = 0;
        set_table =
          (fun ~level:_ ~table i ~child -> set b table i (child lor 3));
        set_page =
          (fun ~level:_ ~table i ~pa _ ~uncached:_ ~snooped:_ ~fragment:_ ->
            set b table i (pa lor 1));
        clear = (fun ~level:_ ~table i -> set b table i 0);
        large;
        zero = zero b;
        flush = (fun () -> true);
      }
    in
    let t = Page_table.create ~base:(Space.base space) format space ~memory ~boot ~tables:Pool ~pages in
    Page_table.booted t;
    t
end

(* Machines in a fixture tree *)

let device_parts n =
  let major = (n lsr 8) land 0xfff lor ((n lsr 32) land 0xffff_f000)
  and minor = n land 0xff lor ((n lsr 12) land 0xffff_ff00) in
  (~major, ~minor)

let device_number file =
  let ~major, ~minor = device_parts (Unix.stat file).st_rdev in
  strf "%d:%d" major minor

external stored : string -> int = "rig_pci_test_stored"
external flocked : string -> bool = "rig_pci_test_flocked"
external flocked_fd : Unix.file_descr -> bool = "rig_pci_test_flocked_fd"
external ofd_hold : string -> Unix.file_descr = "rig_pci_test_ofd_hold"
external ofd_held : string -> bool = "rig_pci_test_ofd_held"
external memfd : unit -> Unix.file_descr * string = "rig_pci_test_memfd"
external refuse_writes : Unix.file_descr -> unit = "rig_pci_test_seal_writes"
external close_number : int -> unit = "rig_pci_test_close_number"

(* The numbers of this process's descriptors open on [file], from
   [/proc/self/fd]. A descriptor another thread closes meanwhile is left
   out. *)
let descriptors file =
  let target = Unix.realpath file in
  let entry n =
    match Unix.readlink ("/proc/self/fd/" ^ n) with
    | link when link = target -> Some (int_of_string n)
    | _ -> None
    | exception Unix.Unix_error _ -> None
  in
  List.filter_map entry (Array.to_list (Sys.readdir "/proc/self/fd"))

(* Whether descriptor [n] holds flock's lock on its file, which its entry in
   [/proc/self/fdinfo] lists. *)
let locks n =
  match
    In_channel.with_open_text
      ("/proc/self/fdinfo/" ^ string_of_int n)
      In_channel.input_all
  with
  | info ->
      List.exists
        (fun l ->
          String.starts_with ~prefix:"lock:" l
          && List.mem "FLOCK" (String.split_on_char ' ' l))
        (String.split_on_char '\n' info)
  | exception Sys_error _ -> false

module Tree = struct
  type bar = Mem32 of int * int | Mem64 of int * int | Io of int * int

  type fn = {
    bus : string;
    vendor : int;
    device : int;
    class_ : int;
    driver : string option;
    group : string option;
    enabled : bool;
    reset : string option;
    host : string;
    bridges : string list;
    bars : bar list;
  }

  let gpu ?driver ?group ?(enabled = true) ?(reset = Some "bus")
      ?(host = "pci0000:00") ?(bridges = [ "0000:00:01.0" ]) bus =
    {
      bus;
      host;
      bridges;
      vendor = 0x1002;
      device = 0x744c;
      class_ = 0x030000;
      driver;
      group;
      enabled;
      reset;
      bars =
        [
          Mem64 (0x7c_0000_0000, 256 * mib);
          Mem64 (0xfc00_0000, 2 * mib);
          Io (0xe000, 256);
          Mem32 (0xfcc0_0000, mib);
        ];
    }

  let ( / ) = Filename.concat

  let rec mkdir_p d =
    if not (Sys.file_exists d) then begin
      mkdir_p (Filename.dirname d);
      Sys.mkdir d 0o755
    end

  let rec remove path =
    match Unix.lstat path with
    | { st_kind = S_DIR; _ } ->
        Array.iter (fun f -> remove (path / f)) (Sys.readdir path);
        Unix.rmdir path
    | _ -> Unix.unlink path
    | exception Unix.Unix_error (ENOENT, _, _) -> ()

  let write file s =
    mkdir_p (Filename.dirname file);
    Out_channel.with_open_bin file (fun oc -> output_string oc s)

  external free_files : string -> int = "rig_pci_test_free_files"

  (* The files the trees of rig's pci suites hold at once, at most, when the
     suites run together: about 265 000, and the bound leaves them room to grow.
     A memory file system takes a page and an inode for each. *)
  let tree_files = 300_000

  (* The process's trees are under a new temporary directory of its own, so that
     no two runs, of one suite or of two, share a tree. The process that made it
     removes it at its exit; a child of [fork] leaves it. It is under /dev/shm,
     a memory file system, where the system has one with room for the files the
     trees may hold: a suite makes thousands of trees, which took ten times as
     long on a CI runner whose temporary directory is on disk. On 64 KiB pages,
     as ppc64le's, that room is 18 GiB. *)
  let trees =
    lazy
      (let temp_dir =
         if Sys.file_exists "/dev/shm" && free_files "/dev/shm" >= tree_files
         then "/dev/shm"
         else Filename.get_temp_dir_name ()
       in
       let d = Filename.temp_dir ~temp_dir "rig-pci-trees" "" in
       let maker = Unix.getpid () in
       at_exit (fun () -> if Unix.getpid () = maker then remove d);
       d)

  let count = Atomic.make 0

  (* BAR registers: memory BARs keep their low four bits for flags, a 64-bit one
     has type bits 0b10 and its upper half in the next register, an I/O BAR has
     bit 0 set. *)
  let registers bars =
    List.concat_map
      (function
        | Mem32 (a, _) -> [ a ]
        | Mem64 (a, _) -> [ a land 0xffff_fff0 lor 0b1100; a lsr 32 ]
        | Io (a, _) -> [ a lor 1 ])
      bars

  (* The resource file's lines: a BAR's first and last address, or zeroes for an
     index without one, such as a 64-bit BAR's upper half. *)
  let resource bars =
    let line (a, n) = strf "0x%016x 0x%016x 0x%016x" a (a + n - 1) 0 in
    let zero = strf "0x%016x 0x%016x 0x%016x" 0 0 0 in
    let lines =
      List.concat_map
        (function
          | Mem32 (a, n) | Io (a, n) -> [ line (a, n) ]
          | Mem64 (a, n) -> [ line (a, n); zero ])
        bars
    in
    String.concat "\n"
      (lines @ List.init (13 - List.length lines) (fun _ -> zero))
    ^ "\n"

  (* Configuration space as a reader without CAP_SYS_ADMIN sees it, its first
     64 bytes, or as root does, all 4096. *)
  let config_bytes privileged = if privileged then 4096 else 64

  let config ~privileged fn =
    let b = Bytes.make (config_bytes privileged) '\000' in
    Bytes.set_uint16_le b 0 fn.vendor;
    Bytes.set_uint16_le b 2 fn.device;
    Bytes.set_uint8 b 0x09 (fn.class_ land 0xff);
    Bytes.set_uint8 b 0x0a ((fn.class_ lsr 8) land 0xff);
    Bytes.set_uint8 b 0x0b (fn.class_ lsr 16);
    List.iteri
      (fun i r -> Bytes.set_int32_le b (0x10 + (4 * i)) (Int32.of_int r))
      (registers fn.bars);
    Bytes.to_string b

  (* A bridge above functions: an AMD root port, PCI-to-PCI bridges' class. *)
  let bridge ~privileged d =
    if not (Sys.file_exists (d / "class")) then begin
      write (d / "vendor") "0x1022\n";
      write (d / "device") "0x1483\n";
      write (d / "class") "0x060400\n";
      write (d / "config") (String.make (config_bytes privileged) '\000')
    end

  (* The link at [link] to [target], relative, so that a clone of the tree
     links within itself. *)
  let relative link target =
    let parts p = List.filter (( <> ) "") (String.split_on_char '/' p) in
    let rec drop a b =
      match (a, b) with
      | x :: a', y :: b' when x = y -> drop a' b'
      | _ -> (a, b)
    in
    let from, rest = drop (parts (Filename.dirname link)) (parts target) in
    Unix.symlink
      (String.concat "/" (List.map (fun _ -> "..") from @ rest))
      link

  let build ~lockdown ~groups ~noiommu ~privileged root fns =
    let sys = root / "sys" in
    let devices = sys / "bus/pci/devices" in
    write (sys / "kernel/security/lockdown") (lockdown ^ "\n");
    write (sys / "bus/pci/rescan") "";
    write (sys / "bus/pci/drivers_probe") "";
    List.iter
      (fun fn ->
        (* Linux keeps a function under its host bridge and bridges in
           /sys/devices, and links it from /sys/bus/pci/devices. *)
        let above =
          List.fold_left
            (fun dir b ->
              let d = dir / b in
              bridge ~privileged d;
              d)
            (sys / "devices" / fn.host)
            fn.bridges
        in
        let d = above / fn.bus in
        mkdir_p d;
        mkdir_p devices;
        relative (devices / fn.bus) d;
        write (d / "vendor") (strf "0x%04x\n" fn.vendor);
        write (d / "device") (strf "0x%04x\n" fn.device);
        write (d / "class") (strf "0x%06x\n" fn.class_);
        write (d / "enable") (if fn.enabled then "1\n" else "0\n");
        write (d / "resource") (resource fn.bars);
        write (d / "config") (config ~privileged fn);
        (* A BAR's file is as long as the BAR, as Linux makes it: sparse, so
           it holds no bytes on disk. *)
        let zeroes file n =
          write file "";
          Unix.truncate file n
        in
        List.iteri
          (fun i r ->
            let file = d / strf "resource%d" i in
            match r with
            | `Mem n -> zeroes file n
            | `Prefetchable n ->
                zeroes file n;
                zeroes (file ^ "_wc") n
            | `None -> ())
          (List.concat_map
             (function
               | Mem32 (_, n) -> [ `Mem n ]
               | Mem64 (_, n) -> [ `Prefetchable n; `None ]
               | Io _ -> [ `None ])
             fn.bars);
        write (d / "remove") "";
        write (d / "driver_override") "(null)\n";
        Option.iter
          (fun methods ->
            write (d / "reset") "";
            write (d / "reset_method") (methods ^ "\n"))
          fn.reset;
        Option.iter
          (fun drv ->
            write (sys / "bus/pci/drivers" / drv / "bind") "";
            write (sys / "bus/pci/drivers" / drv / "unbind") "";
            relative (d / "driver") (sys / "bus/pci/drivers" / drv))
          fn.driver;
        Option.iter
          (fun g ->
            relative (d / "iommu_group") (sys / "kernel/iommu_groups" / g);
            let gd = sys / "kernel/iommu_groups" / g in
            write (gd / "devices" / fn.bus) "";
            write (gd / "type")
              (Option.value (List.assoc_opt g groups) ~default:"DMA" ^ "\n"))
          fn.group)
      fns;
    List.iter (fun g -> write (root / "dev/vfio" / ("noiommu-" ^ g)) "") noiommu;
    mkdir_p (root / "proc/self/fd");
    mkdir_p (root / "dev/hugepages");
    write (root / "proc/self/mounts")
      "none /dev/hugepages hugetlbfs rw,relatime,pagesize=2M 0 0\n"

  (* Trees are built once per description and cloned where the file system
     clones a directory in one call, as APFS does: a disk without /dev/shm
     made each tree ten times as slowly. *)
  external clone : string -> string -> bool = "rig_pci_test_clone"

  let templates = Hashtbl.create 16
  let templates_lock = Mutex.create ()

  (* Whether the trees' file system clones a directory. *)
  let clones =
    lazy
      (let probe = Lazy.force trees / "probe" in
       mkdir_p probe;
       clone probe (probe ^ "-clone"))

  let make ?(lockdown = "[none] integrity confidentiality") ?(groups = [])
      ?(noiommu = []) ?(privileged = false) fns =
    if Sys.win32 then skip ~reason:"Windows names no file with a colon" ();
    needs_take ();
    let root =
      Lazy.force trees / string_of_int (Atomic.fetch_and_add count 1)
    in
    let build = build ~lockdown ~groups ~noiommu ~privileged in
    if not (Lazy.force clones) then build root fns
    else begin
      let described = (lockdown, groups, noiommu, privileged, fns) in
      let key =
        Digest.to_hex (Digest.string (Marshal.to_string described []))
      in
      let template =
        Mutex.protect templates_lock @@ fun () ->
        match Hashtbl.find_opt templates key with
        | Some t -> t
        | None ->
            let t = Lazy.force trees / ("template-" ^ key) in
            build t fns;
            Hashtbl.add templates key t;
            t
      in
      if not (clone template root) then build root fns
    end;
    root

  let device_parts = device_parts
  let device_number = device_number
  let stored = stored
  let flocked = flocked
  let flocked_fd = flocked_fd
  let hold = ofd_hold
  let held = ofd_held
  let opened file = List.length (descriptors file)

  let close_lock file =
    match List.find_opt locks (descriptors file) with
    | Some n ->
        close_number n;
        true
    | None -> false

  let add root file s = write (root / file) s

  (* An entry of a page map: bit 63 says the page is present, bits 0-54 hold its
     frame (proc(5), /proc/pid/pagemap). *)
  let pagemap root ~page a frames =
    let file = root / "proc/self/pagemap" in
    mkdir_p (Filename.dirname file);
    let fd = Unix.openfile file [ O_WRONLY; O_CREAT ] 0o644 in
    Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
    let b = Bytes.create (8 * List.length frames) in
    List.iteri
      (fun i frame ->
        Bytes.set_int64_le b (8 * i)
          (Int64.logor (Int64.shift_left 1L 63) (Int64.of_int frame)))
      frames;
    ignore (Unix.lseek fd (Int.div a page * 8) SEEK_SET);
    ignore (Unix.write fd b 0 (Bytes.length b))

  let link root file target =
    mkdir_p (Filename.dirname (root / file));
    Unix.symlink target (root / file)

  (* An open of [/proc/self/fd/N] opens the memfd itself, so a machine's open
     of [file] reaches the copy. *)
  let in_memory root file =
    let path = root / file in
    let s = In_channel.with_open_bin path In_channel.input_all in
    let fd, opens = memfd () in
    let n = Unix.write_substring fd s 0 (String.length s) in
    if n <> String.length s then failwith "in_memory: a short write";
    Unix.unlink path;
    Unix.symlink opens path;
    fd

  let refuse_writes = refuse_writes

  (* Kernels *)

  type change = Bind of string | Unbind of string

  type event = {
    fn : string;
    change : change;
    others : (string * string option) list;
  }

  type kernel = {
    root : string;
    drivers : (string * string) list;
    refuse : int -> bool;
    mutable writes : int;
    mutable events : event list; (* newest first *)
    mutable removed : (string * string) list; (* each with its directory *)
    contents : (string, string) Hashtbl.t;
        (* each attribute's, by its path through no link, which a refused
           write restores: the write's open truncated it *)
  }

  let pci k = k.root / "sys/bus/pci"
  let fn_dir k bus = pci k / "devices" / bus

  let driver root bus =
    match Unix.readlink (root / "sys/bus/pci/devices" / bus / "driver") with
    | target -> Some (Filename.basename target)
    | exception Unix.Unix_error (ENOENT, _, _) -> None

  let driver_of k bus = driver k.root bus

  (* The other functions of [bus]'s device, with their drivers. *)
  let others k bus =
    let prefix = String.sub bus 0 (String.length bus - 1) in
    List.init 8 (fun fn -> prefix ^ string_of_int fn)
    |> List.filter (fun f -> f <> bus && Sys.file_exists (fn_dir k f))
    |> List.map (fun f -> (f, driver_of k f))

  let record k fn change =
    k.events <- { fn; change; others = others k fn } :: k.events

  (* A driver's remove runs while it is bound, so an unbind is recorded
     before the link goes. *)
  let unbind k bus =
    Option.iter
      (fun d ->
        record k bus (Unbind d);
        Unix.unlink (fn_dir k bus / "driver"))
      (driver_of k bus)

  (* The driver a probe may bind to [bus]: the one its [driver_override]
     names, or its own without one. *)
  let named k bus =
    let override = fn_dir k bus / "driver_override" in
    match In_channel.with_open_bin override In_channel.input_all with
    | s when List.mem (String.trim s) [ ""; "(null)" ] ->
        List.assoc_opt bus k.drivers
    | s -> Some (String.trim s)

  (* A probe binds an unbound function to its named driver if that driver is
     loaded. A driver's probe runs while it is bound, so a bind is recorded
     after the link. *)
  let probe k bus =
    if driver_of k bus = None then
      match named k bus with
      | Some d when Sys.file_exists (pci k / "drivers" / d) ->
          relative
            (Unix.realpath (fn_dir k bus) / "driver")
            (Unix.realpath (pci k / "drivers" / d));
          record k bus (Bind d)
      | _ -> ()

  (* Linux unbinds a function it removes. A rescan brings it back as new,
     with no override. *)
  let remove_function k bus =
    unbind k bus;
    let dir = Unix.realpath (fn_dir k bus) in
    let away = k.root / "removed" / bus in
    mkdir_p (Filename.dirname away);
    Unix.rename dir away;
    Unix.unlink (fn_dir k bus);
    k.removed <- (bus, dir) :: k.removed

  let rescan k =
    let back = List.rev k.removed in
    k.removed <- [];
    List.iter
      (fun (bus, dir) ->
        Unix.rename (k.root / "removed" / bus) dir;
        relative (fn_dir k bus) dir;
        write (dir / "driver_override") "(null)\n";
        Hashtbl.replace k.contents (dir / "driver_override") "(null)\n")
      back;
    List.iter (fun (bus, _) -> probe k bus) back

  let act k file s =
    let n = k.writes in
    k.writes <- n + 1;
    if k.refuse n then raise (Unix.Unix_error (EIO, "write", file));
    let named = String.trim s in
    match Filename.basename file with
    | "unbind" ->
        let d = Filename.basename (Filename.dirname (Unix.realpath file)) in
        if driver_of k named <> Some d then
          raise (Unix.Unix_error (ENODEV, "write", file));
        unbind k named
    | "drivers_probe" -> probe k named
    | "remove" -> remove_function k (Filename.basename (Filename.dirname file))
    | "rescan" -> rescan k
    | _ -> ()

  (* Linux leaves an attribute as it was when it refuses a write. *)
  let kernel_write k file s =
    let at = Unix.realpath file in
    let old = Option.value (Hashtbl.find_opt k.contents at) ~default:"" in
    match act k file s with
    | () -> Hashtbl.replace k.contents at s
    | exception (Unix.Unix_error _ as e) ->
        write at old;
        raise e

  let attributes =
    [
      "bind";
      "unbind";
      "drivers_probe";
      "rescan";
      "remove";
      "enable";
      "reset";
      "driver_override";
    ]

  (* The attributes under [dir], read through no link. *)
  let rec snapshot contents dir =
    Array.iter
      (fun name ->
        let f = dir / name in
        match (Unix.lstat f).st_kind with
        | S_DIR -> snapshot contents f
        | S_REG when List.mem name attributes ->
            Hashtbl.replace contents f
              (In_channel.with_open_bin f In_channel.input_all)
        | _ -> ())
      (Sys.readdir dir)

  let make_driver k d =
    write (pci k / "drivers" / d / "bind") "";
    write (pci k / "drivers" / d / "unbind") ""

  (* The root is read through no link, so that the links the kernel makes
     between a function and its driver are relative within the tree. *)
  let kernel ?(refuse = Fun.const false) ?(unloaded = []) ~drivers root =
    let k =
      {
        root = Unix.realpath root;
        drivers;
        refuse;
        writes = 0;
        events = [];
        removed = [];
        contents = Hashtbl.create 64;
      }
    in
    List.iter
      (fun (_, d) -> if not (List.mem d unloaded) then make_driver k d)
      drivers;
    snapshot k.contents (k.root / "sys");
    k

  (* A module's load probes each unbound function the driver may bind. *)
  let load k d =
    make_driver k d;
    Array.iter
      (fun bus -> if named k bus = Some d then probe k bus)
      (Sys.readdir (pci k / "devices"))

  let machine k = Rig_pci.Machine.at ~kernel:(kernel_write k) k.root
  let events k = List.rev k.events
  let writes k = k.writes
end

(* Memory a dead process left *)

let frames root a n =
  let page = Rig_pci.Machine.page Rig_pci.Machine.this in
  let lo = a / huge * huge and hi = round_up (a + n) huge in
  let first block = 0x10_0000 + (block / huge land 0xfff * (huge / page)) in
  let rec give block =
    if block < hi then begin
      Tree.pagemap root ~page block
        (List.init (huge / page) (fun i -> first block + i));
      give (block + huge)
    end
  in
  give lo;
  List.init
    ((n + page - 1) / page)
    (fun i ->
      let p = a + (i * page) in
      (first (p / huge * huge) * page) + (p mod huge))

let memory_files root =
  Sys.readdir (Filename.concat root "dev/hugepages")
  |> Array.to_list
  |> List.filter (fun f ->
      String.starts_with ~prefix:"rig-pci-" f && not (String.contains f '.'))

let fixture_gpus ?(reset = fun _ -> Ok ()) ?(ready = fun _ -> Ok ()) () =
  Rig_pci.Driver.make ~name:"fixture" ~memory_bar:(Some 0)
    ~siblings:Rig_pci.Driver.Remove
    ~nodes:(fun ~root:_ _ -> [])
    ~unreleased:(fun ~root:_ _ -> None)
    ~teardown_ms:0 ~reset ~ready
    (fun (id : Rig_pci.Machine.id) -> id.class_ lsr 16 = 0x03)

let holding = "--hold-memory"
let refused_code = 3

(* These children run outside Windtrap. Only a refusal of memory lets the parent
   skip the test. *)
let child_dma f =
  let open Rig_pci in
  (match Machine.reserve (Function.machine f) ~base:free_base (8 * mib) with
  | Error _ -> exit refused_code
  | Ok () -> ());
  fun va ->
    match Function.alloc_dma ~va f mib with
    | Ok (Some (w, _)) -> w
    | Ok None | Error _ -> exit refused_code

let hold_memory how root bus va =
  let open Rig_pci in
  let m = Machine.at root in
  let die () = Unix.kill (Unix.getpid ()) Sys.sigkill in
  let ok r = require_ok ~pp:Format.pp_print_string r in
  match how with
  | "renew-die" ->
      ok
        (Driver.open_ (fixture_gpus ()) m 0 (fun h f ->
             ignore (child_dma f va : Window.t);
             ok (Driver.renew h);
             die ();
             Ok ()))
  | _ -> (
      let f = ok (Function.take m bus) in
      ignore (child_dma f va : Window.t);
      if String.starts_with ~prefix:"released-" how then Function.release f;
      match how with
      | "die" | "released-die" -> die ()
      | _ ->
          print_endline "holding";
          ignore (In_channel.input_all stdin);
          exit 0)

let holder how root (fn : Tree.fn) =
  let va = free_base + (6 * mib) in
  ignore (frames root va mib);
  let exe = Sys.executable_name in
  let args = [| exe; holding; how; root; fn.bus; string_of_int va |] in
  fun input output -> Unix.create_process exe args input output Unix.stderr

(* Kills the child [pid] and waits for it, unless it has ended. A child that
   ended is reaped here, or was already, which refuses the wait with ECHILD: its
   pid may then name another process, which the kill must spare. *)
let rec reap pid =
  let rec wait () =
    match Unix.waitpid [] pid with
    | _ -> ()
    | exception Unix.Unix_error (Unix.EINTR, _, _) -> wait ()
    | exception Unix.Unix_error (Unix.ECHILD, _, _) -> ()
  in
  match Unix.waitpid [ WNOHANG ] pid with
  | 0, _ ->
      Unix.kill pid Sys.sigkill;
      wait ()
  | _ -> ()
  | exception Unix.Unix_error (Unix.EINTR, _, _) -> reap pid
  | exception Unix.Unix_error (Unix.ECHILD, _, _) -> ()

let reaping pid f =
  match f () with
  | result -> result
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      reap pid;
      Printexc.raise_with_backtrace e bt

let wait_exit pid =
  let exited () =
    match Unix.waitpid [ WNOHANG ] pid with
    | 0, _ -> None
    | _, status -> Some status
  in
  reaping pid @@ fun () ->
  poll_result (Printf.sprintf "the process %d exits" pid) exited

let wait_memory pid =
  match wait_exit pid with
  | WEXITED c when c = refused_code ->
      skip ~reason:"the machine refused the function's memory" ()
  | status -> status

let killed_holder how root fn =
  let mode =
    match how with
    | `Taken -> "die"
    | `Released -> "released-die"
    | `Renewed -> "renew-die"
  in
  let pid = holder mode root fn Unix.stdin Unix.stdout in
  match wait_memory pid with
  | WSIGNALED s when s = Sys.sigkill -> ()
  | _ -> fail "the process holding the function did not die by SIGKILL"

let with_holder ~released root fn f =
  let start = holder (if released then "released-wait" else "wait") root fn in
  (* The child announces its allocation and waits for EOF on the same socket.
     Close its end here so its early exit also gives us EOF. *)
  let parent, child = Unix.socketpair ~cloexec:true PF_UNIX SOCK_STREAM 0 in
  let ic =
    match Unix.in_channel_of_descr parent with
    | ic -> ic
    | exception e ->
        Unix.close parent;
        Unix.close child;
        raise e
  in
  let pid =
    match start child child with
    | pid -> pid
    | exception e ->
        close_in_noerr ic;
        Unix.close child;
        raise e
  in
  let ready =
    reaping pid @@ fun () ->
    Fun.protect ~finally:(fun () -> close_in_noerr ic) @@ fun () ->
    Unix.close child;
    let ready = In_channel.input_line ic = Some "holding" in
    if ready then f ();
    ready
  in
  match wait_memory pid with
  | WEXITED 0 when ready -> ()
  | _ when not ready -> fail "the holder did not hold the function"
  | _ -> fail "the holder did not exit"

let death root (fn : Tree.fn) =
  let open Rig_pci in
  killed_holder `Taken root fn;
  let left = memory_files root in
  equal ~msg:"left by the dead process" int 1 (List.length left);
  let m = Machine.at root in
  Function.release (require_ok (Function.take m fn.bus));
  equal ~msg:"kept through a take and a release" (list string) left
    (memory_files root);
  require_ok (Driver.reset (fixture_gpus ()) m 0);
  equal ~msg:"gone once the GPU is reset" (list string) [] (memory_files root)
