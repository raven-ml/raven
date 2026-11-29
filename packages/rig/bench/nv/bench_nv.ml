(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GPU 0, opened through NVIDIA's kernel driver and rig. A row submits through
   Rig.submit and waits with Rig.Point.wait, as a program does. Memory rows call
   the driver. Each case opens its device in its own worker. Without an NVIDIA
   GPU the suite has no rows.

   With GPU 0 detached and the GSP's firmware found ({!Rig_nv_support.path}),
   the suite opens it over PCI and runs its stop rows alone, holding the GPU's
   function awake meanwhile ([awake]), which needs root. Driver-less is another
   configuration of the machine, so its rows are recorded under a machine key of
   their own, the host's with [-pci] appended, which the run sets
   (THUMPER_MACHINE). *)

module N = Rig_nv
module B = Rig.Buffer
module Sub = Rig.Submission
module Abi = Rig_nv_abi
module S = Rig_nv_support
module H = Rig_gpu_support.Host

external no_huge_pages : unit -> unit = "rig_bench_no_huge_pages"

(* On Linux the suite's host memory stays on base pages, 4 KiB on x86-64:
   pages sized by the host's free memory at each fault would make its rows
   measure the host's fragmentation. *)
let () = no_huge_pages ()

let kib = 1024
let mib = 1024 * kib
let get = function Ok x -> x | Error why -> failwith why
let host = S.host
let address = S.address
let at r off = host r + off
let row name setup f = Thumper.bench_with_setup ~setup name f

(* [n] bytes of host pages from a page boundary, a byte of each page written,
   as in memory a program filled: a mapping of pages never written first
   faults each in. *)
let touched n =
  let p = H.pages n in
  for i = 0 to (n / H.page) - 1 do
    H.set8 (p + (i * H.page)) 1
  done;
  p

(* The device: [d] rig's, [g] its driver's. *)

type dev = S.t = { d : Rig.t; g : N.t }

let dev = S.open_
let alloc t kind n = Option.get (N.alloc t.g kind n)

(* A submission of parts on [t], which its row submits, and the values [args]
   of its launches (defaults to none). *)
let submission ?(args = [||]) t ps = (Sub.make t.d ps, args)
let submit (s, args) = Rig.submit s ~buffers:[||] ~args
let run s = Rig.Point.wait (submit s)

(* A host buffer of the ring entry [e], two words. *)
let entry_words e =
  let b = B.create Rig.host 8 in
  B.write b Bigarray.int32 (fun ba ->
      Array.iteri (fun i w -> Bigarray.Array1.set ba i (Int32.of_int w)) e);
  b

(* Launches *)

let cubin =
  lazy
    (In_channel.with_open_bin "../../test/nv/fixtures/kernels_sm89.cubin"
       In_channel.input_all)

let words s =
  Array.init
    (String.length s / 4)
    (fun i -> Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff)

(* [count] launches of the kernel [empty] over one thread, their descriptors and
   constant bank 0 in [Mapped] memory, as compiled code places them, a segment
   scheduling each, all flushed. The result is the loaded image, which stays
   loaded while reachable, and the segments' ring entries, two words each. *)
let launches t count =
  let mapped n = alloc t Mapped n in
  let c = get (Abi.Cubin.of_string (Lazy.force cubin)) in
  let k = Option.get (Abi.Cubin.kernel c "empty") in
  let p = get (Rig.Image.load t.d (Lazy.force cubin)) in
  let entry = Rig.Image.entry (Option.get (Rig.Image.resolve p "empty")) in
  let cap = N.capability t.g in
  let l = get (Abi.Launch.make cap k) in
  get (cap.local (Abi.Launch.local_bytes l));
  let local = Abi.Local_memory.make cap (Abi.Launch.local_bytes l) in
  let bank0 = mapped 4096 in
  let base = entry - k.code in
  let bank (b : Abi.Cubin.bank) =
    let at = if b.index = 0 then address bank0 else base + b.offset in
    (b.index, Abi.Template.Int at)
  in
  let one = Abi.Template.Int 1 in
  let q =
    {
      Abi.Qmd.program = Int entry;
      local = Int local.per_thread;
      banks = List.map bank (Abi.Launch.banks l);
      grid = (one, one, one);
      block = (one, one, one);
      shared = None;
      chain = None;
      releases = [];
    }
  in
  H.write (host bank0) (Abi.Qmd.parameters l q).bytes;
  let stride = 512 in
  let qmds = mapped (count * stride) in
  for i = 0 to count - 1 do
    H.write (at qmds (i * stride)) (Abi.Qmd.make l q).bytes
  done;
  let segment_bytes = 256 in
  let segment = mapped (count * segment_bytes) in
  let entry i =
    let qmd = address qmds + (i * stride) in
    let ws = (Abi.Method.schedule (Int qmd)).bytes in
    H.write (at segment (i * segment_bytes)) ws;
    let start = address segment + (i * segment_bytes) in
    let e =
      Abi.Gpfifo.entry (Int start) ~offset:0 ~words:(String.length ws / 4)
    in
    words e.bytes
  in
  let entries = Array.init count entry in
  N.flush t.g;
  (p, entries)

(* Rows *)

let release_rows =
  let empty () =
    let t = dev () in
    (t, submission t [||])
  in
  let mapped () =
    let t, s = empty () in
    (t, s, B.create ~memory:Mapped t.d 4096)
  in
  let switching () =
    let t, none = empty () in
    (* A copy of no bytes runs on the copy channel: it follows nothing. *)
    let copy =
      let src = B.create t.d 0 and dst = B.create t.d 0 in
      submission t Sub.[| copy ~src:(Buffer src) ~dst:(Buffer dst) |]
    in
    (t, copy, none)
  in
  Thumper.group "release"
    [
      row "driver" empty (fun (_, s) -> run s);
      row "mapped" mapped (fun (_, s, _) -> run s);
      row "switch" switching (fun (t, copy, none) ->
          run (if Rig.submitted t.d land 1 = 0 then copy else none));
      row "no-wait-100" empty (fun (_, s) ->
          for _ = 1 to 99 do
            ignore (submit s)
          done;
          run s);
    ]

(* [count] launches of the kernel [empty] over one thread, as Launch parts of
   one submission on [t]. *)
let launching t count =
  let image = get (Rig.Image.load t.d (Lazy.force cubin)) in
  let fn = Option.get (Rig.Image.resolve image "empty") in
  let work = Sub.launch fn ~params:0 in
  let one =
    Sub.
      {
        groups = (1, 1, 1);
        threads = (1, 1, 1);
        shared = 0;
        params = Bytes.empty;
      }
  in
  submission ~args:(Array.make count one) t (Array.make count work)

(* A run of 64 launches follows the GPU's SM clock, which moves by up to a tenth
   between and within runs and which no unprivileged process pins. Launches are
   Launch parts, which the driver chains on one channel. [64-parts] orders
   launches as ring words of parts of one queue, each scheduled after a wait for
   idle, and [4096-parts] shows what the writer costs per part of a large
   submission. [4096] is 4,096 Launch parts in one submission, more than the
   launch ring holds when the device opens. [submits-64] is 64 launches as 64
   submissions. *)
let launch_rows =
  let launching_as count () =
    let t = dev () in
    let p, es = launches t count in
    let part e = Rig.Submission.words (entry_words e) in
    (t, p, submission t (Array.map part es))
  in
  let launch_parts count () =
    let t = dev () in
    (t, launching t count)
  in
  let submitting () =
    let t = dev () in
    (t, (), Array.init 64 (fun _ -> launching t 1))
  in
  let submit_all (_, _, ss) =
    for i = 0 to Array.length ss - 2 do
      ignore (submit ss.(i))
    done;
    Rig.Point.wait (submit ss.(Array.length ss - 1))
  in
  Thumper.group "launch"
    [
      row "1" (launch_parts 1) (fun (_, s) -> run s);
      row "64" (launch_parts 64) (fun (_, s) -> run s);
      row "64-parts" (launching_as 64) (fun (_, _, s) -> run s);
      row "submits-64" submitting submit_all;
      row "4096-parts" (launching_as 4096) (fun (_, _, s) -> run s);
      row "4096" (launch_parts 4096) (fun (_, s) -> run s);
    ]

(* Uploads *)

let launch_cubin =
  lazy
    (In_channel.with_open_bin "../../test/nv/fixtures/launch_sm89.cubin"
       In_channel.input_all)

(* Where a kernel reads the bytes the host wrote: in [Mapped] memory, through
   its window; in [Device] memory, which a queued copy filled from [Pinned]
   memory the host wrote; or in [Pinned] memory, over the bus. *)
type source = Window | Copy | Bus

(* One step of an upload of [n] bytes: the host writes them through
   Buffer.write, then [count] launches of [twice] each read them and write
   [n] bytes of Device memory, their end waited for. *)
let uploading ?(count = 1) source n () =
  let t = dev () in
  let image = get (Rig.Image.load t.d (Lazy.force launch_cubin)) in
  let fn = Option.get (Rig.Image.resolve image "twice") in
  let memory = match source with Window -> B.Mapped | Copy | Bus -> Pinned in
  let src = B.create ~memory t.d n and out = B.create t.d n in
  let input = match source with Copy -> B.create t.d n | Window | Bus -> src in
  let copy =
    match source with
    | Copy -> [| Sub.copy ~src:(Sub.Buffer src) ~dst:(Sub.Buffer input) |]
    | Window | Bus -> [||]
  in
  let refs = Sub.[| write 0 ~at:0; read 1 ~at:8 |] in
  let work = Sub.launch ~refs fn ~params:20 in
  let params = Bytes.make 20 '\000' in
  Bytes.set_int32_le params 16 1l;
  let twice =
    Sub.
      {
        groups = (n / 4 / 256, 1, 1);
        threads = (256, 1, 1);
        shared = 0;
        params;
      }
  in
  let parts = Array.append copy (Array.make count work) in
  (src, submission ~args:(Array.make count twice) t parts, [| out; input |])

let upload (src, (s, args), buffers) =
  B.write src Bigarray.int32 (fun a -> Bigarray.Array1.fill a 7l);
  Rig.Point.wait (Rig.submit s ~buffers ~args)

(* [mapped-4K] catches a regression of a write through the window, its flush
   or the launch that reads it. The [-64K-16] rows are 16 launches that read
   the same 64 KiB, from each source. *)
let upload_rows =
  let up name ?count source n = row name (uploading ?count source n) upload in
  Thumper.group "upload"
    [
      Thumper.group "nv"
        [
          up "mapped-4K" Window (4 * kib);
          up "copy-4K" Copy (4 * kib);
          up "pinned-4K" Bus (4 * kib);
          up "mapped-64K" Window (64 * kib);
          up "copy-64K" Copy (64 * kib);
          up "pinned-64K" Bus (64 * kib);
          up "mapped-64K-16" ~count:16 Window (64 * kib);
          up "copy-64K-16" ~count:16 Copy (64 * kib);
          up "pinned-64K-16" ~count:16 Bus (64 * kib);
        ];
    ]

let copy_rows =
  let copying n (dst, src) () =
    let t = dev () in
    let dst = B.create ~memory:dst t.d n and src = B.create ~memory:src t.d n in
    B.fill src 'w';
    submission t Sub.[| copy ~src:(Buffer src) ~dst:(Buffer dst) |]
  in
  let copy name n kinds = [ row name (copying n kinds) (fun s -> run s) ] in
  let big = 256 * mib in
  Thumper.group "copy"
    (copy "16B" 16 (B.Device, B.Device)
    @ copy "h2d-256MiB" big (B.Device, B.Pinned)
    @ copy "d2h-256MiB" big (B.Pinned, B.Device)
    @ copy "d2d-256MiB" big (B.Device, B.Device))

(* A device with a live allocation of [kind], which keeps its page tables, as in
   a program's steady state. *)
let live kind () =
  let t = dev () in
  ignore (alloc t kind 4096);
  t

let alloc_rows =
  let alloc name kind n =
    row name (live kind) (fun t -> N.free t.g (alloc t kind n))
  in
  Thumper.group "alloc"
    [
      alloc "64KiB" Device (64 * kib);
      alloc "64MiB" Device (64 * mib);
      alloc "pinned-64KiB" Pinned (64 * kib);
      alloc "pinned-64MiB" Pinned (64 * mib);
    ]

(* 64 KiB of written host pages mapped for the GPU, then freed. The call is
   rig's fixed path, the RM's descriptor and unified memory's range and mapping
   with their frees, plus the driver's work for each of the 16 pages, about 15%
   of it: a regression in either shows, as a mapping made in pieces or pages
   pinned twice would. Larger buffers time mostly that per-page work, whose cost
   follows where the host placed the pages: over 256 MiB it moved from 16.7 to
   27.1 ms between processes of one build. *)
let map_host_rows =
  let n = 64 * kib in
  Thumper.group "map-host"
    [
      row "64KiB"
        (fun () -> (dev (), touched n))
        (fun (t, p) ->
          N.free t.g
            (Option.get (Rig_gpu_support.mapped (N.map_host t.g p n))));
    ]

(* A cubin loaded by the driver over a new code region, then unloaded and the
   region freed. *)
let image_rows =
  Thumper.group "image"
    [
      row "kernels" (live Device) (fun t ->
          match N.image t.g (Lazy.force cubin) with
          | Ok (Place (n, lay)) ->
              let code = alloc t Device n in
              let m, _ = lay code in
              N.unload t.g m;
              N.free t.g code
          | Ok (Loaded _) -> failwith "an image without code"
          | Error why -> failwith why);
    ]

(* A device given up while its kernel runs, as a program gives up work that runs
   too long: the device opens, launches [spin] over one block for [spin_ns],
   then loses the device and closes it, whose stop ends the kernel. The open is
   timed too: each call needs a device whose kernel runs. *)
let given_up_running ~spin_ns () =
  let t = dev () in
  let image = get (Rig.Image.load t.d (Lazy.force cubin)) in
  let fn = Option.get (Rig.Image.resolve image "spin") in
  let flag = B.create t.d 8 in
  B.fill flag '\000';
  let params = Bytes.make 16 '\000' in
  Bytes.set_int64_le params 8 (Int64.of_int spin_ns);
  let one =
    Sub.{ groups = (1, 1, 1); threads = (1, 1, 1); shared = 0; params }
  in
  let s =
    Sub.make t.d [| Sub.launch ~refs:Sub.[| read 0 ~at:0 |] fn ~params:16 |]
  in
  ignore (Rig.submit s ~buffers:[| flag |] ~args:[| one |] : Rig.Point.t);
  Rig.lose t.d "given up";
  S.close t

(* Through NVIDIA's kernel driver the kernel of [running] spins 200 ms: a stop
   that waits for the kernel takes the 200 ms instead, and its 20 calls stay
   within thumper's deadline. *)
let stop_rows =
  (* A device given up while a chain of grids runs, the work nx hands a GPU: the
     device opens, launches [grids] grids of [blocks] blocks that each spin
     [grid_ns], waits for the first, then loses the device and closes it. On an
     RTX 5000 Ada the stop's preempt times out while the second grid runs, and
     the grid ends before the reset: the group, kept off the runlist, has left
     the engine, so the reset finds it idle and takes 0.5 ms. A stop that let
     the group run its next grid would reset the engine that runs it, which
     takes 5.4 ms. Every stop takes that path over grids of 1.3 to 2.7 ms, and
     [grid_ns] sits midway: under that window the preempt answers within its
     wait, and over it a grid runs at the reset in both cases. A row that leaves
     its budget either way may mean its stops left the window: check the path
     they take before a re-bless. *)
  let grid_ns = 2_000_000 and blocks = 100 and grids = 64 in
  let given_up_grids () =
    let t = dev () in
    let image = get (Rig.Image.load t.d (Lazy.force cubin)) in
    let fn = Option.get (Rig.Image.resolve image "copy_after") in
    let params = Bytes.make 32 '\000' in
    Bytes.set_int64_le params 0 (Int64.of_int grid_ns);
    let grid =
      Sub.{ groups = (blocks, 1, 1); threads = (1, 1, 1); shared = 0; params }
    in
    let s = Sub.make t.d [| Sub.launch fn ~params:32 |] in
    let submit () = Rig.submit s ~buffers:[||] ~args:[| grid |] in
    let first = submit () in
    for _ = 2 to grids do
      ignore (submit () : Rig.Point.t)
    done;
    Rig.Point.wait first;
    Rig.lose t.d "given up";
    S.close t
  in
  Thumper.group "stop"
    [
      Thumper.bench "running" (given_up_running ~spin_ns:200_000_000);
      Thumper.bench "grids" given_up_grids;
    ]

(* Over PCI the GSP's free of a channel group still on the runlist waits for the
   group's work, so these rows time the stop that spares those waits, the open
   included. [running] gives up a kernel that would spin [pci_spin_ns], past the
   5 s after which the GSP's free ends it. Its stop finds the kernel running,
   since the disable reaches the GSP by RPC well after the GPU schedules the
   kernel, so a stop that does not reset the kernel waits for the GSP to end it:
   on an RTX 5000 Ada about 4.1 s more than the 3.5 s of a call whose stop
   resets it. [waiting] gives up a device whose queue waits on a word nobody
   writes, as a program gives up a device whose work waits for an event that
   never comes: the device opens, submits the wait, then loses the device and
   closes it. A stop that left the waiting group on the runlist would wait for
   the GSP's free of the group, which then takes 1 s. The rows measure time
   alone. The open waits for the GSP by polling, and each iteration of a poll
   allocates, 6 to 7 words while it waits for an answer. The number of
   iterations follows the GPU's timing: over eight calls on an RTX 5000 Ada the
   polls allocated 2.29 to 2.55 million words, the rest of the call 766 thousand
   each time, a spread wider than the 5% an exact count may grow. *)
let pci_spin_ns = 10_000_000_000

let pci_stop_rows =
  let given_up_waiting () =
    let t = dev () in
    let l = S.launches t.g in
    let w = alloc t Pinned 8 in
    H.set64 (host w) 0;
    let wait = S.segment l (Abi.Method.acquire (Int (address w)) (Int 1)) in
    let s = Sub.make t.d [| S.words wait |] in
    ignore (Rig.submit s ~buffers:[||] ~args:[||] : Rig.Point.t);
    Rig.lose t.d "given up";
    S.close t;
    S.free_launches l;
    N.free t.g w
  in
  Thumper.group
    ~metrics:[ Thumper.Metric.wall_time ]
    "stop"
    [
      Thumper.bench "running" (given_up_running ~spin_ns:pci_spin_ns);
      Thumper.bench "waiting" given_up_waiting;
    ]

(* Over PCI each call opens the GPU, which boots its GSP in about 3 s, so a run
   holds only the stop's rows. A trial makes 15 calls, 11 of them samples: about
   a minute for each row, and about 2 minutes for a [running] whose stop waits
   for the GSP, which the deadline allows. *)
let pci_config = Thumper.Config.(deadline 300. quick)

(* [awake f] is [f ()] with GPU 0's function held awake: its runtime power
   management off ([on] in its [power/control]), then set back as it was, even
   when [f] raises. NVIDIA's udev rule sets [power/control] to [auto] whenever a
   driver binds the function, vfio-pci's bind at the detach included, so over
   PCI the function is under runtime power management unless a run holds it
   awake. Between two calls vfio-pci suspends the function once the first closes
   it, and an open that finds it suspended, or suspending, resumes it first: on
   an RTX 5000 Ada that takes about 0.74 s of the open, and whether the suspend
   lands before the next open depends on the machine's load. A write the system
   refuses raises. *)
let awake f =
  let bus =
    match Rig_nv_pci.buses () with
    | Ok (bus :: _) -> bus
    | Ok [] -> failwith "no NVIDIA GPU over PCI"
    | Error why -> failwith why
  in
  let control = "/sys/bus/pci/devices/" ^ bus ^ "/power/control" in
  let set v =
    Out_channel.with_open_text control (fun oc ->
        Out_channel.output_string oc v;
        Out_channel.flush oc)
  in
  let old =
    String.trim (In_channel.with_open_text control In_channel.input_all)
  in
  set "on";
  Fun.protect ~finally:(fun () -> set old) f

let () =
  match S.path () with
  | Some S.Pci ->
      Unix.putenv "THUMPER_MACHINE" (Thumper.Baseline.machine_key () ^ "-pci");
      exit
      @@ awake (fun () ->
          Thumper.run ~config:pci_config "rig_nv" [ pci_stop_rows ])
  | Some S.Kernel | None ->
      if Result.value (Rig_nv_nvidia.count ()) ~default:0 > 0 then
        exit
        @@ Thumper.run "rig_nv"
             [
               release_rows;
               launch_rows;
               upload_rows;
               copy_rows;
               alloc_rows;
               map_host_rows;
               image_rows;
               stop_rows;
             ]
