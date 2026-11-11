(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Defs
module Function = Rig_pci.Function
module Machine = Rig_pci.Machine
module Window = Rig_pci.Window
module Page_table = Rig_pci.Page_table
module Memory = Rig_pci.Memory

external reraise : exn -> 'a = "%reraise"

let strf = Printf.sprintf
let ( let* ) = Result.bind

(* Sessions *)

(* The mark names the boot pool's layout: a GPU left by a boot of another layout
   carries another mark, and is not booted partially. *)
let session = 0x5241_0002

let plan ~gc ~mark ~dirty ~fault ~os =
  if mark = session && (gc = (9, 5, 0) || (dirty = 0 && fault = 0)) then
    `Partial
  else if os then `Booted
  else `Full

(* The GPU *)

type t = {
  f : Function.t;
  r : Regs.t;
  gmc : Gmc.t;
  doorbells : Window.t;
  mmio : Window.t;
  tables : Page_table.t;
  memory : Memory.t;
  ih : Ih.t;
  psp : Psp.t;
  smu : Smu.t;
  gfx : Gfx.t;
  sdma : Sdma.t;
  images : Firmware.t;
  fault_page : Window.t; (* the system memory page the hubs' faults reach *)
  fault_bus : int; (* its bus address *)
  vf : bool;
  mutable lease : int; (* a VF's access to give back, 0 if none *)
  fault : string option ref;
      (* the first report, raised again by each sleep: a fault, a hang, or a
         flush the hubs did not confirm *)
  reads : int Atomic.t;
      (* moves each time a sleep consumes entries of the interrupt ring or
         records a fault: [interrupts] *)
  mutable eops : (int * Memory.region) list;
      (* each compute queue's end-of-pipe buffer, by its doorbell index, kept
         from its first queue to the release for every later one *)
  mutable stopped : [ `Clean | `Lost | `Unknown ] option;
  hw : Rig_amd.Lock.t; (* the register sequences and page-table edits *)
  combines : bool; (* the window on the GPU's memory combines *)
}

let space = Rig_pci.Space.create ~base:0x2000_0000_0000 (1 lsl 44)

(* The GPU memory the kernel driver leaves to the firmware at its top: 384 MiB
   on GC 9.4 and 9.5, 64 MiB on the others. *)
let reserved = function 9, (4 | 5), _ -> 384 lsl 20 | _ -> 64 lsl 20

(* The boot pool holds what a partial boot finds where the last one left it. *)
let boot_pool = 3 lsl 20

(* The physical blocks the main pool hands out, largest first: from 4 KiB to 512
   GiB, those of 2 MiB and more aligned on 2 MiB. *)
let main_blocks =
  List.init 28 (fun k ->
      let i = 27 - k in
      (1 lsl (i + 12), if i >= 9 then 2 lsl 20 else 0x1000))

(* The BARs: the GPU's memory, its doorbells and its registers. *)
let vram_bar = 0
let doorbell_bar = 2
let register_bar = 5

(* PCI configuration space: the command register, and the PCI Express
   capability's link control register, whose low two bits enable ASPM (PCI
   Express Base Specification 7.5.3.7). *)
let command = 0x04
let capabilities = 0x34
let pcie_capability = 0x10
let link_control = 0x10
let aspm = 0x3

(* The PCI Express capability. The walk is bounded: a dead link can give back
   pointers for ever. *)
let pcie_at f =
  let rec walk cap seen =
    if cap = 0 || List.mem cap seen then None
    else if Function.config8 f cap = pcie_capability then Some cap
    else walk (Function.config8 f (cap + 1) land 0xfc) (cap :: seen)
  in
  walk (Function.config8 f capabilities land 0xfc) []

(* L1 across retimers makes reads oscillate to all ones; clearing the GPU's end
   is enough, since L1 needs both ends. *)
let disable_aspm f =
  match pcie_at f with
  | Some cap ->
      let at = cap + link_control in
      Function.set_config16 f at (Function.config16 f at land lnot aspm)
  | None -> ()

(* Before the registers' layout is known *)

(* A function's firmware sets bit 31 of MP0's register 33 once it has laid out
   the GPU, within 2 s of its power, as the kernel's
   amdgpu_discovery_read_binary_from_mem waits for. *)
let firmware_ms = 2_000
let ready = 0x8000_0000

(* A virtual function asks its host through the mailbox for access to the GPU,
   which the host grants with a message; the request after a request gives its
   access back. *)
let mailbox_ms = 1_000

(* [posted] runs once the request is posted, before its acknowledgement. *)
let vf_request mmio f ?(ready = true) ?(posted = ignore) req =
  let mb = Window.sub mmio D.nv_maibox_control_trn_offset_byte 2 in
  Window.set8 mb 0 0;
  let* () =
    Function.wait f ~us:(mailbox_ms * 1000) "the VF mailbox's acknowledgement"
      (fun () -> Window.get8 mb 0 land 2 = 0)
  in
  List.iteri
    (fun i w -> Window.set32 mmio ((D.mmmailbox_msgbuf_trn_dw0 + i) * 4) w)
    [ req; 0; 0; 0 ];
  Window.set8 mb 0 1;
  posted ();
  let* () =
    Function.wait f ~us:(D.nv_mailbox_poll_ack_timedout * 1000)
      (strf "the VF mailbox's request 0x%x" req) (fun () ->
        Window.get8 mb 0 land 2 = 2)
  in
  Window.set8 mb 0 0;
  let* () =
    if not ready then Ok ()
    else
      let* () =
        Function.wait f ~us:(D.nv_mailbox_poll_msg_timedout * 1000)
          "the VF's host granting access" (fun () ->
            Window.get32 mmio (D.mmmailbox_msgbuf_rcv_dw0 * 4)
            = D.idh_ready_to_access_gpu)
      in
      Window.set8 mb 1 2;
      Ok ()
  in
  Ok (req + 1)

(* The first [n] bytes of the discovery table, [n] a multiple of 4, read
   through the memory BAR, or a word at a time through the memory index window
   when the BAR is smaller than the GPU's memory: the index's low 31 bits with
   bit 31 set, then its high bits, as the kernel's amdgpu_device_mm_access
   writes them. The window takes three register accesses a word, 5 ms for the
   whole table on an R9700. *)
let read_table ~vram ~mmio ~memory n =
  let at = memory - Discovery.offset in
  if Window.length vram >= memory then Window.read vram at n
  else begin
    let b = Bytes.create n in
    for i = 0 to (n / 4) - 1 do
      let w = at + (4 * i) in
      Window.set32 mmio (D.mmmm_index * 4) (w land 0x7fff_ffff lor 0x8000_0000);
      Window.set32 mmio (D.mmmm_index_hi * 4) (w lsr 31);
      Bytes.set_int32_le b (4 * i)
        (Int32.of_int (Window.get32 mmio (D.mmmm_data * 4)))
    done;
    Bytes.to_string b
  end

(* What a process keeps of a GPU across its boots: the discovery table a boot
   last read whole, with its parse, and the frequencies of each clock the
   power managers of its boots reported. A table's first 12 bytes hold its
   signature, version, size and the checksum of the rest, so a later boot
   reads them alone and keeps the table if they are its first bytes. The
   frequencies are kept by the version of the firmware that reported them,
   which a boot asks in one message, since a partial boot runs whatever
   firmware the last session left; otherwise each boot would ask for them
   again, 16 messages on an R9700, 1 ms. *)
type kept = {
  mutable table : (string * Discovery.t) option;
  levels : Smu.levels;
}

let kept () = { table = None; levels = Smu.levels () }
let header_bytes = 12

let table ?kept ~vram ~mmio ~memory () =
  let known =
    match Option.bind kept (fun k -> k.table) with
    | Some (s, d) ->
        let head = read_table ~vram ~mmio ~memory header_bytes in
        if String.starts_with ~prefix:head s then Some d else None
    | None -> None
  in
  match known with
  | Some d -> Ok d
  | None ->
      let s = read_table ~vram ~mmio ~memory Discovery.bytes in
      let* d = Discovery.of_string s in
      Option.iter (fun k -> k.table <- Some (s, d)) kept;
      Ok d

(* The windows on the GPU's BARs: its memory combined, its doorbells and
   registers uncached. *)
(* [k w] for [w] a new window on BAR [bar] of [f], unmapped if [k] answers
   [Error] or raises: a caller may hold [f] on after a refusal. *)
let with_bar f ~combine bar k =
  let* w = Function.map ~combine f bar in
  match k w with
  | Ok _ as r -> r
  | Error _ as e ->
      Function.unmap f w;
      e
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      Function.unmap f w;
      Printexc.raise_with_backtrace e bt

let unmap_bars f (vram, doorbells, mmio) =
  List.iter (Function.unmap f) [ vram; doorbells; mmio ]

(* A VF's access taken for a survey or a boot that is refused goes back with the
   refusal, which leaves the GPU as it found it. *)
let give_back_lease mmio f lease =
  if lease <> 0 then ignore (vf_request mmio f ~ready:false lease)

let surveyed ?kept f vram doorbells mmio =
  let vf = Window.get32 mmio (D.mmrcc_iov_func_identifier * 4) land 1 = 1 in
  let* lease =
    if vf then vf_request mmio f D.idh_req_gpu_init_access else Ok 0
  in
  let returning r =
    Result.iter_error (fun _ -> give_back_lease mmio f lease) r;
    r
  in
  returning
  @@
  let* () =
    if vf then Ok ()
    else
      Function.wait f ~us:(firmware_ms * 1000)
        "the GPU's firmware laying out its memory" (fun () ->
          let v = Window.get32 mmio (D.mmmp0_smn_c2pmsg_33 * 4) in
          v <> 0xffff_ffff && v land ready <> 0)
  in
  let size = Window.get32 mmio (D.mmrcc_config_memsize * 4) in
  let* memory =
    if size = 0 || size = 0xffff_ffff then Error "the GPU reports no memory"
    else Ok (size lsl 20)
  in
  let* d = table ?kept ~vram ~mmio ~memory () in
  Ok (vram, doorbells, mmio, vf, lease, memory, d)

(* What the GPU says of itself before any block is touched, its BARs unmapped if
   it answers [Error]. A VF asks for access first, as its registers need it. *)
(* A driven GPU's registers and doorbells are written from the process and from
   C: windows a transport reaches but the process does not map are refused
   before the first write, a VF's mailbox's included. A reset writes through
   the transport. *)
let survey ?kept ~driven f =
  with_bar f ~combine:true vram_bar @@ fun vram ->
  with_bar f ~combine:false doorbell_bar @@ fun doorbells ->
  with_bar f ~combine:false register_bar @@ fun mmio ->
  let* () =
    match driven with
    | `Reset -> Ok ()
    | `Driven when Window.mapped mmio && Window.mapped doorbells -> Ok ()
    | `Driven ->
        Error
          "the GPU's registers and doorbells are not mapped into the process, \
           as through a transport"
  in
  surveyed ?kept f vram doorbells mmio

let stuck f =
  match f () with v -> Ok v | exception Regs.Stuck why -> Error why

(* The boot pool *)

(* What a partial boot finds where the last one left it: the boot pool's layout,
   the same in every session. *)
type pool = {
  scratch : int;
  ih_rings : int * int;
  ih_wptr : int;
  psp : Psp.memory;
  smu_table : int;
  mqds : int array;
}

let ih_wptr_bytes = 0x1000
let smu_table_bytes = 0x4000
let psp_ring_bytes = 0x1_0000
let page = 0x1000

let lay_out tables ~vf ~xccs =
  let alloc ?align ?(zero = false) n =
    match Page_table.palloc ?align ~zero ~boot:true tables n with
    | Some pa -> pa
    | None -> raise (Regs.Stuck "the GPU's boot memory is full")
  in
  let scratch = alloc page in
  let ring0 = alloc Ih.bytes in
  let wptr = alloc ih_wptr_bytes in
  let ring1 = alloc Ih.bytes in
  ignore (alloc ih_wptr_bytes);
  let message = alloc ~align:D.psp_1_meg D.psp_1_meg in
  let command = alloc D.psp_cmd_buffer_size in
  let fence = alloc ~zero:true D.psp_fence_buffer_size in
  let ring = alloc psp_ring_bytes in
  let smu_table = alloc smu_table_bytes in
  let mqds = Array.init (if vf then 3 else 2) (fun _ -> alloc (page * xccs)) in
  {
    scratch;
    ih_rings = (ring0, ring1);
    ih_wptr = wptr;
    psp = { Psp.message; command; fence; ring };
    smu_table;
    mqds;
  }

(* Stopping *)

let mark g ~dirty =
  if not g.vf then
    Regs.write ~value:(Bool.to_int dirty) g.r "regSCRATCH_REG6" []

(* The lease goes as the request is posted: a request a signal cut in an
   earlier wait is made again by the next call, and one posted is not, where a
   second request would give access back twice. *)
let give_back_access g =
  if g.lease <> 0 then
    let posted () = g.lease <- 0 in
    ignore (vf_request g.mmio g.f ~ready:false ~posted g.lease)

(* Stops the engines a session runs: the thread trace, the copy queue and the
   compute queues. [false] if a compute queue stayed. *)
let quiet g ~wait =
  Gfx.untrace g.gfx;
  Sdma.stop g.sdma;
  Gfx.dequeue g.gfx ~wait

let stop_locked g =
  if Machine.failed (Function.machine g.f) <> None then `Unknown
  else begin
    (if g.vf && g.lease = 0 then
       match vf_request g.mmio g.f D.idh_req_gpu_fini_access with
       | Ok lease -> g.lease <- lease
       | Error _ -> ());
    let left =
      match quiet g ~wait:(!(g.fault) = None) with
      | left -> left
      | exception Regs.Stuck _ -> false
    in
    (* The GPU reaches no memory outside its own once it masters the bus no
       more, but over a fabric: from here nothing it may still write goes back
       before. A step that fails loses the GPU. *)
    Function.set_bus_master g.f false;
    let failed = ref false in
    let step f = try f () with Regs.Stuck _ -> failed := true in
    if not g.vf then step (fun () -> Smu.clocks g.smu `Lowest);
    step (fun () ->
        ignore (Ih.read g.ih);
        ignore (Ih.consume g.ih : bool));
    step (fun () -> mark g ~dirty:(!(g.fault) <> None || (not left) || !failed));
    let lost = !(g.fault) <> None || (not left) || !failed in
    give_back_access g;
    Function.free_dma g.f g.fault_page;
    if not lost then `Clean
    else if Gmc.hive g.gmc && not left then `Unknown
    else `Lost
  end

(* A stop that raised is recorded as [`Unknown], as rig.pci's hold records
   it ([Driver]), which then releases the function: a sleep reads no window
   after. The answer is stored with no allocation between it and the stop's
   return. *)
let stop g =
  Rig_amd.Lock.protect g.hw @@ fun () ->
  match g.stopped with
  | Some s -> s
  | None -> (
      match stop_locked g with
      | s ->
          (g.stopped <-
             match s with
             | `Clean -> Some `Clean
             | `Lost -> Some `Lost
             | `Unknown -> Some `Unknown);
          s
      | exception e ->
          g.stopped <- Some `Unknown;
          reraise e)

(* Each end-of-pipe buffer leaves [g.eops] before its free, so that a release
   called again after an exception frees none twice: one whose free a cut
   ended stays out until the exit. *)
let rec free_eops g =
  match g.eops with
  | [] -> ()
  | (_, m) :: rest ->
      g.eops <- rest;
      Memory.free g.memory m;
      free_eops g

(* Once the function is released, a free writes no table, so the KIQ's needs
   no invalidation through the KIQ and no free waits for a flush. *)
let release g =
  Rig_amd.Lock.protect g.hw @@ fun () ->
  Gfx.free_kiq g.gfx g.memory;
  free_eops g

(* Starting *)

let boot g ~partial ~pool ~kiq =
  let r = g.r in
  let fabric pa = Gmc.fabric g.gmc pa in
  if partial then mark g ~dirty:true;
  disable_aspm g.f;
  (* The GPU masters the bus only once booted: until then it reaches its own
     memory alone, so that no address a step gets wrong reaches the host's. A
     virtual function's KIQ, in system memory, needs it earlier. *)
  Function.set_bus_master g.f false;
  (* A clean mark is another process's word that its engines stopped, and a
     GC 9.5.0's dirty mark is no such word: they stop again before the hubs
     take this session's tables, so that none reaches this session's memory.
     A compute queue that stays is reset with the MEC below. *)
  if partial then ignore (quiet g ~wait:true);
  (* The GPU masters the bus only while both hubs translate: an untranslated
     address goes to host memory as it stands. *)
  let master () =
    (* A flush the hubs did not confirm loses the boot before the GPU reaches
       host memory. *)
    Option.iter (fun why -> raise (Regs.Stuck why)) !(g.fault);
    List.iter
      (fun hub ->
        match Gmc.translates g.gmc hub g.tables ~fault:g.fault_bus with
        | Ok () -> ()
        | Error why -> raise (Regs.Stuck why))
      [ `Mm; `Gc ];
    Function.set_bus_master g.f true
  in
  (* The hubs as the kernel starts them: the MM hub, and on GC 9 the GC's too,
     before the interrupt handler and the firmware (gmc_v9_0_gart_enable); from
     GC 11 the GC hub once the RLC's autoload is done, since the autoload resets
     it (gfx_v11_0_hw_init, gfx_v12_0_hw_init). The hubs' fault page and the
     handler's dummy read are this session's page. *)
  let start_gc () =
    Gmc.start_hub g.gmc `Gc g.tables ~scratch:(fabric pool.scratch);
    Gmc.fault_page g.gmc `Gc g.fault_bus
  in
  let gc_late = Regs.version (Regs.layout_of r) D.gc_hwid >= (11, 0, 0) in
  if not partial then begin
    Soc.start r;
    Gmc.start_hub g.gmc `Mm g.tables ~scratch:(fabric pool.scratch)
  end;
  Gmc.fault_page g.gmc `Mm g.fault_bus;
  if not gc_late then start_gc ();
  Soc.interrupts r ~dummy:g.fault_bus;
  Ih.start g.ih;
  if not g.vf then begin
    Psp.start g.psp g.images ~partial;
    if not partial then Smu.start g.smu
  end;
  Gfx.wait_autoload g.gfx;
  if gc_late then start_gc ();
  (* No TLB flush here: [start_hub] invalidates a new hub's caches, and the GC
     hub's invalidation engine does not answer before the GC's engines start
     (seen on the R9700). The kernel waits 100 ms for that answer and goes on
     without it (gmc_v12_0_flush_vm_hub); tinygrad flushes the GC hub first on a
     mapping after the GFX start. *)
  Gmc.flush_hdp g.gmc;
  Page_table.booted g.tables;
  if g.vf then master ();
  Gfx.start g.gfx g.memory g.images ~partial;
  if g.vf then kiq := Some g.gfx;
  let xccs = (Regs.gpu (Regs.layout_of r)).xccs in
  (* A GPU of several dies runs them as one partition. *)
  if xccs > 1 && (not g.vf) && not partial then Psp.set_partition g.psp 1;
  Sdma.start g.sdma;
  if not g.vf then begin
    Smu.clocks g.smu `Highest;
    Soc.gate r;
    Gfx.gate g.gfx;
    Regs.write ~value:(Psp.tmr g.psp) r "regSCRATCH_REG5" [];
    Regs.write ~value:session r "regSCRATCH_REG7" [];
    mark g ~dirty:true
  end;
  master ()

let fault_status l =
  if Regs.has l "regGCVM_L2_PROTECTION_FAULT_STATUS_LO32" then
    "regGCVM_L2_PROTECTION_FAULT_STATUS_LO32"
  else "regGCVM_L2_PROTECTION_FAULT_STATUS"

(* The hubs' fault page: one page of system memory, as the kernel's dummy
   page. *)
let alloc_fault_page f =
  match Function.alloc_dma f (Machine.page (Function.machine f)) with
  | Ok (Some (w, (bus, _) :: _)) -> Ok (w, bus)
  | Ok (Some (_, [])) -> Error "the hubs' fault page has no bus address"
  | Ok None ->
      Error
        "the hubs' fault page: the machine has no free system memory; free \
         some, or reserve huge pages (vm.nr_hugepages)"
  | Error why -> Error (strf "the hubs' fault page: %s" why)

(* A flush the hubs do not confirm is the GPU's failure: its bus mastering goes
   off at once, so that no stale translation reaches host memory, the next sleep
   raises it, and the stop leaves the GPU lost. *)
let confirm f fault invalidate () =
  match invalidate () with
  | () -> true
  | exception Regs.Stuck why ->
      Function.set_bus_master f false;
      if !fault = None then fault := Some why;
      false

(* Why a virtual function's clocks cannot be held steady ([stable_power]). *)
let host_clocks = "a virtual function's host holds its clocks"

let start ~gpus ~kept ~started ~steady f first =
  let* vram, doorbells, mmio, vf, lease, memory, d =
    Result.map_error
      (fun why -> `Refused why)
      (survey ~kept ~driven:`Driven f)
  in
  let refused r =
    Result.map_error
      (fun why ->
        give_back_lease mmio f lease;
        `Refused why)
      r
  in
  let* () = refused (if steady && vf then Error host_clocks else Ok ()) in
  let* l, images = refused (first d) in
  let r = Regs.make f mmio l ~vf in
  let gc = Regs.version l D.gc_hwid in
  let* gmc, p =
    refused
    @@ stuck (fun () ->
        let gmc = Gmc.make r vram in
        (* A running OS alone asks for a reset, whatever the power manager
           answers, as the kernel's soc24_need_reset_on_init decides: a full
           boot over it would reload the firmware over a GC whose queues may
           still run. *)
        let os = (not vf) && Psp.running r in
        let read name = Regs.read r name in
        ( gmc,
          plan ~gc ~mark:(read "regSCRATCH_REG7")
            ~dirty:(read "regSCRATCH_REG6") ~fault:(read (fault_status l))
            ~os ))
  in
  let* () =
    match p with
    | `Booted when Gmc.hive gmc ->
        refused
          (Error
             "the GPU is in a fabric left running; reset its GPUs together \
              outside this process")
    | `Booted ->
        (* The caller resets the GPU and starts again, which maps anew and asks
           for access again. *)
        give_back_lease mmio f lease;
        unmap_bars f (vram, doorbells, mmio);
        Error `Running
    | `Partial | `Full -> refused (Gmc.covers gmc ~memory)
  in
  let kiq = ref None and fault = ref None in
  let flush =
    confirm f fault (fun () ->
        Window.flush vram;
        Gmc.flush_hdp gmc;
        match !kiq with
        | Some gfx -> Gfx.invalidate gfx
        | None -> Gmc.invalidate gmc)
  in
  let* tables, pool =
    refused
    @@ stuck (fun () ->
        let tables =
          (* The MMU translates from the start the GMC is given:
             the space's. *)
          Page_table.create ~base:(Rig_pci.Space.base space)
            (Gmc.format gmc ~flush) space
            ~memory:(memory - reserved gc)
            ~boot:boot_pool
            ~tables:
              (if Window.length vram < memory then Page_table.Pool
               else Page_table.Main)
            ~pages:main_blocks
        in
        let pool = lay_out tables ~vf ~xccs:(Regs.gpu l).xccs in
        Option.iter (fun why -> raise (Regs.Stuck why)) !fault;
        (tables, pool))
  in
  let* link = refused (Gmc.link gmc ~gpus) in
  let* fault_page, fault_bus = refused (alloc_fault_page f) in
  let g =
    {
      f;
      r;
      gmc;
      doorbells;
      mmio;
      tables;
      memory = Memory.create ?link f tables ~bar:vram_bar;
      ih = Ih.make r gmc vram ~rings:pool.ih_rings ~wptr:pool.ih_wptr;
      psp = Psp.make r gmc vram tables pool.psp;
      smu = Smu.make r gmc ~table:pool.smu_table ~levels:kept.levels;
      gfx = Gfx.make r gmc vram doorbells ~mqds:pool.mqds;
      sdma = Sdma.make r;
      images;
      fault_page;
      fault_bus;
      vf;
      lease;
      fault;
      reads = Atomic.make 0;
      eops = [];
      stopped = None;
      hw = Rig_amd.Lock.create ();
      combines = Window.combines vram;
    }
  in
  (* From here the GPU's registers are written: a failure stops it as lost. *)
  started g;
  match boot g ~partial:(p = `Partial) ~pool ~kiq with
  | () when !fault = None -> Ok g
  | () ->
      let why = Option.get !fault in
      ignore (stop g);
      Error (`Lost why)
  | exception Regs.Stuck why ->
      g.fault := Some why;
      ignore (stop g);
      Error (`Lost why)
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      g.fault := Some (Printexc.to_string e);
      ignore (stop g);
      Printexc.raise_with_backtrace e bt

(* Facts *)

let gc g = (Regs.discovery (Regs.layout_of g.r)).gc
let mec g = g.images.mec
let wgps g = Rig_amd.Lock.protect g.hw (fun () -> Gfx.wgps g.gfx)

(* A bit of [wgps] is a compute unit on GC 9, a work-group processor of two
   after. *)
let gpu g =
  let gpu = Regs.gpu (Regs.layout_of g.r) in
  let per_bit = if gpu.gc < (10, 0, 0) then 1 else 2 in
  let rec bits n = if n = 0 then 0 else (n land 1) + bits (n lsr 1) in
  let count n masks = Array.fold_left (fun n m -> n + bits m) n masks in
  let on = Array.fold_left count 0 (wgps g) in
  { gpu with compute_units = per_bit * on / gpu.xccs }
let memory g = g.memory
let hive g = Gmc.hive g.gmc
let lock g = g.hw
let host w off = if Window.mapped w then Some (Window.address w + off) else None
let hdp g = host g.mmio (Gmc.hdp g.gmc)
let combines g = g.combines

(* Queues *)

let eop_bytes = 0x1000
let doorbell_bytes = 8

let no_slot = Rig_amd.Full "two queues of the kind run already"

let queue g kind ~ring ~bytes ~read ~write =
  Rig_amd.Lock.protect g.hw @@ fun () ->
  let doorbell index =
    match host g.doorbells (doorbell_bytes * index) with
    | Some a -> Ok a
    | None ->
        Error
          (Rig_amd.Refused
             "the GPU's doorbells are not mapped into the process")
  in
  match kind with
  | `Sdma -> (
      match Sdma.queue g.sdma ~ring ~bytes ~read ~write with
      | Some index -> doorbell index
      | None -> Error no_slot)
  | (`Pm4 | `Aql) as kind -> (
      (* A queue's end-of-pipe buffer stays with its slot, so a queue that
         follows a retired one there allocates nothing. *)
      let eop index =
        match List.assoc_opt index g.eops with
        | Some m -> Ok m
        | None -> (
            match Memory.alloc g.memory Memory.Gpu eop_bytes with
            | Error why -> Error (Rig_amd.Refused why)
            | Ok None ->
                Error
                  (Rig_amd.Lacking
                     "no GPU memory for a queue's end-of-pipe buffer")
            | Ok (Some m) ->
                g.eops <- (index, m) :: g.eops;
                Ok m)
      in
      match Gfx.free g.gfx with
      | None -> Error no_slot
      | Some index -> (
          match eop index with
          | Error _ as e -> e
          | Ok m -> (
              match
                Gfx.queue g.gfx kind ~ring ~bytes ~read ~write
                  ~eop:(Memory.address m)
              with
              | Some index -> doorbell index
              | None -> Error no_slot
              | exception Regs.Stuck why -> Error (Rig_amd.Refused why))))

let retire g bell =
  Rig_amd.Lock.protect g.hw @@ fun () ->
  let index = (bell - Window.address g.doorbells) / doorbell_bytes in
  if List.mem_assoc index g.eops then
    match Gfx.retire g.gfx index with
    | () -> ()
    | exception Regs.Stuck why -> raise (Rig_amd.Fault why)
  else Sdma.retire g.sdma index

(* The most bytes of a ring, from the queues' register fields:
   - an SDMA queue's ring takes 2^RB_SIZE words, and RB_SIZE, bits 1 to 5 of
     SDMA0_QUEUE0_RB_CNTL in the generated tables, holds at most 31: 2^31
     words, 8 GiB;
   - a compute queue's read position is CP_HQD_PQ_RPTR's consumed_offset, of
     32 bits: the Linux kernel's include/asic_reg/gc/gc_11_0_0_sh_mask.h
     gives CP_HQD_PQ_RPTR__CONSUMED_OFFSET_MASK as 0xFFFFFFFF, and its
     amdgpu_amdkfd_gfx_v11.c, hqd_load, masks it by the ring's words, a
     uint32_t ([m->cp_hqd_pq_rptr & (queue_size - 1)]). It addresses 2^32
     words, 16 GiB.
   On SDMA 4 a copy queue keeps the ring Rig_amd opens it with, 16 MiB, as
   this library programs its gfx queue alone ([Sdma.slots]). *)
let most_ring g = function
  | `Sdma -> if Sdma.slots g.sdma = 1 then 16 lsl 20 else 1 lsl 33
  | `Pm4 | `Aql -> 1 lsl 34

(* Sleeping *)

let fault g why =
  g.fault := Some why;
  Atomic.incr g.reads;
  raise (Rig_amd.Fault why)

let faulted g why =
  Rig_amd.Lock.protect g.hw @@ fun () ->
  if !(g.fault) = None then g.fault := Some why

(* The GPU's fatal hardware errors, which NBIO flags outside the interrupt ring,
   with the power manager's machine-check banks: the report, and the flags it
   read, which [clear_fatal] clears. *)
let fatal_flags = "regBIF_BX0_BIF_DOORBELL_INT_CNTL"

let fatal g =
  let r = g.r in
  let athub = Regs.field r fatal_flags "ras_athub_err_event_interrupt_status" in
  let cntlr = Regs.field r fatal_flags "ras_cntlr_interrupt_status" in
  if athub = 0 && cntlr = 0 then None
  else
    let banks = try Smu.banks g.smu with Regs.Stuck why -> why in
    let why =
      strf "fatal hardware error%s%s; machine-check banks: %s"
        (if athub <> 0 then " RAS_ATHUB_ERR_EVENT" else "")
        (if cntlr <> 0 then " RAS_CNTLR" else "")
        banks
    in
    Some (why, (athub, cntlr))

let clear_fatal g (athub, cntlr) =
  Regs.write g.r fatal_flags
    [
      ("ras_cntlr_interrupt_clear", cntlr);
      ("ras_athub_err_event_interrupt_clear", athub);
    ]

(* Records the events a sleep read in [g.fault], then consumes them: the
   interrupt ring's entries, the page fault's status and the fatal error
   flags. An exception before the record consumed nothing, so the next sleep
   reads the events again; one after it leaves the fault, which the next
   sleep raises. The status holds one page fault, reported once, first. *)
let events g reports =
  let page =
    if List.mem Ih.Page_fault reports then Some (Gmc.fault g.gmc) else None
  in
  let fatal = if g.vf then None else fatal g in
  let reports =
    List.filter_map
      (function Ih.Page_fault -> None | Fault why -> Some why)
      reports
  in
  let reports =
    Option.to_list page @ reports @ Option.to_list (Option.map fst fatal)
  in
  if reports <> [] then g.fault := Some (String.concat "; " reports);
  if Option.is_some page then Gmc.clear_fault g.gmc;
  Option.iter (fun (_, flags) -> clear_fatal g flags) fatal;
  if Ih.consume g.ih || reports <> [] then Atomic.incr g.reads;
  Option.iter (fun why -> raise (Rig_amd.Fault why)) !(g.fault)

let interrupts g = Atomic.get g.reads

(* A sleep that a stop overtakes reads nothing more: the stop's release unmaps
   the windows the interrupt ring lies in. Each look at the ring holds the lock
   the stop takes. A sleep consumes every entry it reads, those of releases
   other domains sleep on included: the count moving past [after] wakes them,
   as an eventcount does. *)
let sleep g ~ms ~after =
  (match !(g.fault) with Some why -> raise (Rig_amd.Fault why) | None -> ());
  let stopped () = Option.is_some g.stopped in
  let moved () =
    Atomic.get g.reads <> after
    || Rig_amd.Lock.protect g.hw (fun () -> stopped () || Ih.pending g.ih)
  in
  (* A failed wait is read below, with the ring. *)
  ignore
    (Function.wait g.f ~us:(ms * 1000) "the interrupt ring" moved
      : (unit, string) result);
  Rig_amd.Lock.protect g.hw @@ fun () ->
  match !(g.fault) with
  | Some why -> raise (Rig_amd.Fault why)
  | None when stopped () -> ()
  | None -> (
      match Function.failed g.f with
      | Some why -> fault g why
      | None -> (
          match Ih.read g.ih with
          | exception Regs.Stuck why -> fault g why
          | reports -> events g reports))

(* Resetting *)

let quiesce_us = 100_000

(* The configuration a mode 1 reset clears, which the kernel restores after it
   (amdgpu_device_load_pci_state, pci_restore_state), in its order: the PCI
   Express capability's controls, each resizable BAR's control (extended
   capability 0x15, PCI Express Base Specification 7.8.6), which clears its
   BAR's address when written, then the header's last dwords, the BARs and the
   cache line size, and the command register last. *)
let pcie_controls = [ 0x08; 0x10; 0x28; 0x30 ]
let header = [ 0x3c; 0x30; 0x10; 0x14; 0x18; 0x1c; 0x20; 0x24; 0x0c ]
let extended = 0x100
let rebar_id = 0x15

let writes ~pcie ~rebars =
  let at16 o = (o, 2) and at32 o = (o, 4) in
  (match pcie with
    | Some cap -> List.map (fun o -> at16 (cap + o)) pcie_controls
    | None -> [])
  @ List.map at32 rebars @ List.map at32 header
  @ [ at16 command ]

let rebar_controls f =
  let rec walk at seen =
    if at < extended || List.mem at seen then []
    else
      let v = Function.config32 f at in
      if v = 0 || v = 0xffff_ffff then []
      else if v land 0xffff = rebar_id then
        let bars = (Function.config32 f (at + 8) lsr 5) land 0x7 in
        List.init bars (fun i -> at + 8 + (8 * i))
      else walk ((v lsr 20) land 0xffc) (at :: seen)
  in
  walk extended []

let read f (o, n) =
  if n = 2 then Function.config16 f o else Function.config32 f o

let save f =
  List.map
    (fun w -> (w, read f w))
    (writes ~pcie:(pcie_at f) ~rebars:(rebar_controls f))

let restore f saved =
  List.iter
    (fun ((o, n), v) ->
      if n = 2 then Function.set_config16 f o v else Function.set_config32 f o v)
    saved;
  match
    List.find_opt
      (fun (((o, _) as w), v) -> o <> command && read f w <> v)
      saved
  with
  | None -> Ok ()
  | Some (((o, _) as w), v) ->
      Error
        (strf
           "the GPU's configuration at 0x%x reads 0x%x after its reset, not \
            0x%x"
           o (read f w) v)

let reset f =
  let* vram, doorbells, mmio, vf, lease, _, d = survey ~driven:`Reset f in
  (* The caller may hold [f] on, as a renew does. *)
  Fun.protect ~finally:(fun () -> unmap_bars f (vram, doorbells, mmio))
  @@ fun () ->
  if vf then
    (* A VF's physical function resets it: it gives back its access. *)
    Result.map ignore (vf_request mmio f ~ready:false lease)
  else
    match Regs.layout d with
    | Error _ ->
        (* A GPU of blocks this library does not boot is one it never wrote to:
           it goes back as it is. *)
        Ok ()
    | Ok l ->
        let r = Regs.make f mmio l ~vf in
        stuck (fun () ->
            let gmc = Gmc.make r vram in
            (* A reset runs with the function alone, before a boot, and keeps
               no levels. *)
            let smu = Smu.make r gmc ~table:0 ~levels:(Smu.levels ()) in
            (* A fabric's GPUs reset together, as their kernel driver does when
               it takes them back: a GPU of a fabric is only stopped. *)
            let hive = Gmc.hive gmc in
            (* A GPU is reset when its security processor's OS runs, as the
               kernel's init resets it: a mode 1 reset over engines running at
               full clocks can stall it until it is power cycled, so they are
               stopped first. *)
            if Psp.running r && Smu.alive smu then begin
              Regs.write ~value:0 r "regSCRATCH_REG7" [];
              let gfx = Gfx.make r gmc vram doorbells ~mqds:[||] in
              (* As the clocks below: a GC that does not answer the dequeue does
                 not stop the reset that recovers it. *)
              (try ignore (Gfx.dequeue gfx ~wait:true)
               with Regs.Stuck why ->
                 prerr_endline
                   (strf "rig.amd.pci: dequeuing before a reset: %s" why));
              (* Lowering the clocks is a precaution the kernel does not take
                 before its own mode 1: a power manager that refuses it, as one
                 whose DPM runs without the GC's firmware may, does not stop the
                 reset. The refusal is printed on standard error. *)
              (try Smu.clocks smu `Lowest
               with Regs.Stuck why ->
                 prerr_endline
                   (strf "rig.amd.pci: lowering the clocks before a reset: %s"
                      why));
              Gfx.halt gfx;
              Sdma.halt (Sdma.make r);
              Regs.pause quiesce_us;
              if not hive then begin
                let config = save f in
                Smu.reset smu;
                (match restore f config with
                | Ok () -> ()
                | Error why -> raise (Regs.Stuck why));
                (* As the kernel waits after a mode 1 reset: the security
                   processor's bootloader ready, the memory size readable. *)
                Regs.wait r "the PSP's bootloader after the reset" (fun () ->
                    Psp.bootloader r);
                Regs.wait r "the GPU's memory size after the reset" (fun () ->
                    Window.get32 mmio (D.mmrcc_config_memsize * 4)
                    <> 0xffff_ffff)
              end
            end;
            (* With no OS, the bootloader must be ready for the kernel's first
               command: one that failed a load stays failed until the GPU is
               power cycled, which the kernel, finding no OS, does not reset. *)
            if (not hive) && (not (Psp.running r)) && not (Psp.bootloader r)
            then
              raise
                (Regs.Stuck
                   "the GPU's security processor bootloader is not ready; the \
                    GPU needs a power cycle");
            (* A boot that failed before its firmware ran may have left the
               interrupt rings on. A GPU goes back to its kernel driver with
               neither firmware nor rings running. *)
            if Ih.running r then Ih.halt r;
            if Ih.running r || ((not hive) && Psp.running r) then
              raise
                (Regs.Stuck
                   "the GPU still runs its security processor or interrupt \
                    rings after its reset"))

let give_back g = Rig_amd.Lock.protect g.hw (fun () -> give_back_access g)

(* The boot holds the clocks at their highest; the GC's gating then is all that
   moves them, which the profile modes of the kernel turn off as this does
   (amdgpu_dpm.c). *)
let stable_power g =
  if g.vf then Error host_clocks
  else Ok (Rig_amd.Lock.protect g.hw (fun () -> Gfx.ungate g.gfx))
