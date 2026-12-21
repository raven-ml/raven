(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GPU 0 through the driver, its work submitted through rig, as a program
   submits it. Memory and image rows call the driver. A row waits by spinning on
   the word, except the wake rows.

   Each case opens its device in its own worker: KFD gives a process one address
   space per GPU, kept by the first render node that acquires it, so one process
   cannot hold both. Without an AMD GPU the suite has no rows.

   With RIG_AMD_PCI_FIRMWARE set, the GPU detached, the same rows run with no
   kernel driver ({!Rig_amd_support.open_gpu}), beside the opens of a full and a
   partial boot; the host mappings, which only KFD has, are left out.
   Driver-less is another configuration of the machine, so its rows are
   recorded under a machine key of their own, the host's with [-pci] appended,
   which the run sets (THUMPER_MACHINE): they compare by name with the rows of
   the section KFD's run records. *)

module A = Rig_amd
module B = Rig.Buffer
module Abi = Rig_amd_abi
module Packet = Abi.Packet
module Pm4 = Abi.Pm4

external pages : int -> int = "rig_amd_bench_pages"

let kib = 1024
let mib = 1024 * kib
let get = function Ok x -> x | Error why -> failwith why

(* Whether the rows open the GPU with no kernel driver. *)
let pci = Rig_amd_support.driverless ()

(* A worker ends without the exit's handlers, so each row's teardown closes
   rig's devices: a driver-less GPU left running would go on mastering the bus
   for the next worker. *)
let row name setup f =
  Thumper.bench_with_setup ~setup
    ~teardown:(fun _ -> Rig_amd_support.release ())
    name f

(* The driver *)

(* A device, its word's host address and the value its row last submitted. *)
type dev = { d : Rig.t; g : A.t; word : int; mutable v : int }

(* A device opened through rig. *)
let dev () =
  let { Rig_amd_support.d; g } = Rig_amd_support.open_ () in
  { d; g; word = Option.get (A.locate (A.facts g).word).host; v = 0 }

(* The prepared submission of [parts] on [t] and the values [args] of its
   launches (defaults to none). *)
let prepare ?keep ?fixed ?(args = [||]) t parts =
  (Rig.Submission.make ?keep ?fixed t.d parts, args)

let submit t (s, args) =
  let p = Rig.submit s ~buffers:[||] ~args in
  t.v <- Rig.Point.value p

(* The values of a launch over [groups] (defaults to [1]) groups of [threads]
   work-items, with [params] bytes of parameters, 0. *)
let values ?(groups = 1) ~threads params =
  Rig.Submission.
    {
      groups = (groups, 1, 1);
      threads = (threads, 1, 1);
      shared = 0;
      params = Bytes.make params '\000';
    }

let wait t =
  while Rig_gpu_support.Host.get64 t.word < t.v do
    Domain.cpu_relax ()
  done

let run t s =
  submit t s;
  wait t

(* A submission whose one part, a copy of no bytes on the copy queue, places
   nothing: its value is released by the copy queue. *)
let on_copy t =
  prepare t
    Rig.Submission.
      [| copy ~src:(Buffer (B.create t.d 0)) ~dst:(Buffer (B.create t.d 0)) |]

(* Packets *)

let encode p = Packet.encode Int64.of_int p

(* Kernels *)

(* Read by the rows that run a kernel, so that the others, and a run that
   selects none of them, start without the fixture. *)
let binary =
  lazy
    (In_channel.with_open_bin "../../test/amd/fixtures/kernels_gfx1201.hsaco"
       In_channel.input_all)

let code_object = lazy (get (Abi.Code_object.of_string (Lazy.force binary)))

(* The kernels that read many launch arguments. *)
let args_binary =
  lazy
    (In_channel.with_open_bin "../../test/amd/fixtures/args_gfx1201.hsaco"
       In_channel.input_all)

let kernel name =
  Option.get (Abi.Code_object.kernel (Lazy.force code_object) name)

(* One run of [k] over one workgroup of [threads] work-items, its image at
   [base], its arguments at [args]. *)
let dispatch gpu (k : Abi.Code_object.kernel) ~base ~args ~threads =
  Pm4.run gpu
    (Pm4.dispatch gpu k ~program:(base + k.entry) ~scratch:0 ~args ~packet:0
       ~threads:(threads, 1, 1) ~groups:(1, 1, 1) ())

(* The code object loaded on [t], and the address of its image. *)
let load t =
  let p = get (Rig.Image.load t.d (Lazy.force binary)) in
  let empty = Option.get (Rig.Image.resolve p "empty") in
  (p, Rig.Image.entry empty - (kernel "empty").descriptor)

(* Rows *)

let release_rows =
  let empty () =
    let t = dev () in
    (t, prepare t [||])
  in
  (* Values released by the compute queue and the copy queue in turn. *)
  let switching () =
    let t = dev () in
    (t, on_copy t, prepare t [||])
  in
  Thumper.group "release"
    [
      row "driver" empty (fun (t, s) -> run t s);
      row "switch" switching (fun (t, copy, none) ->
          run t (if t.v land 1 = 0 then copy else none));
      row "no-wait-100" empty (fun (t, s) ->
          for _ = 1 to 100 do
            submit t s
          done;
          wait t);
    ]

let launch_rows =
  (* [n] launches of [empty] over one work-item, a part each. *)
  let launching n () =
    let t = dev () in
    let p, _ = load t in
    let fn = Option.get (Rig.Image.resolve p "empty") in
    let empty = Rig.Submission.launch fn ~params:0 in
    let args = Array.init n (fun _ -> values ~threads:1 0) in
    (t, p, prepare ~args t (Array.make n empty))
  in
  (* Fixed dispatch packets, one words part per launch. *)
  let parts n () =
    let t = dev () in
    let p, base = load t in
    let gpu = (A.capability t.g).gpu in
    let one =
      B.of_string
        (encode (dispatch gpu (kernel "empty") ~base ~args:0 ~threads:1))
    in
    let r = prepare ~keep:p t (Array.make n (Rig.Submission.words one)) in
    (t, p, r)
  in
  (* One launch of [args.cl]'s [name] over [groups] groups of 32 work-items,
     with [params] bytes of parameters, the first the address of a word per
     group, the others as [set] writes them. *)
  let reading name ~params ~groups set () =
    let t = dev () in
    let p = get (Rig.Image.load t.d (Lazy.force args_binary)) in
    let out = B.create t.d (4 * groups) in
    let fn = Option.get (Rig.Image.resolve p name) in
    let refs = Rig.Submission.[| write 0 ~at:0 |] in
    let v = values ~groups ~threads:32 params in
    set v.Rig.Submission.params;
    (t, p, prepare ~args:[| v |] t [| Rig.Submission.launch ~refs fn ~params |],
     [| out |])
  in
  (* [lap]'s 4 KiB, which each group loads as vectors, as a kernel stages a
     block of arguments: the words it checks, so each group finds them. *)
  let lap_args =
    let seq = 1 and groups = 1024 in
    reading "lap" ~params:4096 ~groups (fun b ->
        Bytes.set_int32_le b 8 (Int32.of_int seq);
        Bytes.set_int32_le b 12 (Int32.of_int groups);
        for i = 0 to 1019 do
          let w = (seq lsl 12) lor i in
          Bytes.set_int32_le b (16 + (4 * i)) (Int32.of_int w)
        done)
  in
  let launched (t, _, (s, args), buffers) =
    let p = Rig.submit s ~buffers ~args in
    t.v <- Rig.Point.value p;
    wait t
  in
  Thumper.group "launch"
    [
      row "1" (launching 1) (fun (t, _, s) -> run t s);
      row "64" (launching 64) (fun (t, _, s) -> run t s);
      row "64-parts" (parts 64) (fun (t, _, s) -> run t s);
      row "submits-64" (launching 1) (fun (t, _, s) ->
          for _ = 1 to 64 do
            submit t s
          done;
          wait t);
      row "1024-4KiB-args" lap_args launched;
    ]

let copy_rows =
  let n = 256 * mib in
  let copy t ~dst ~src n =
    let buffer memory = B.create ~memory t.d n in
    let src = buffer src and dst = buffer dst in
    Rig.Submission.(copy ~src:(Buffer src) ~dst:(Buffer dst))
  in
  let copying n (dst, src) () =
    let t = dev () in
    (t, prepare t [| copy t ~dst ~src n |])
  in
  let copy_row name n kinds =
    row name (copying n kinds) (fun (t, s) -> run t s)
  in
  Thumper.group "copy"
    [
      copy_row "h2d-256MiB" n (Rig.Device, Rig.Pinned);
      copy_row "d2h-256MiB" n (Rig.Pinned, Rig.Device);
      copy_row "d2d-256MiB" n (Rig.Device, Rig.Device);
      copy_row "16B" 16 (Rig.Device, Rig.Device);
    ]

(* Boxes within the GPU's memory, as a strided view's copy submits them
   through Buffer.submit_copy: rows of half a matrix's columns, and one
   column of 4-byte values of a matrix of sixteen. *)
let box_rows =
  let boxing ~width ~rows ~pitch () =
    let t = dev () in
    let n = rows * pitch in
    let src = B.create t.d n and dst = B.create t.d n in
    let box =
      {
        B.src_offset = 0;
        dst_offset = 0;
        width;
        rows;
        src_pitch = pitch;
        dst_pitch = pitch;
      }
    in
    (src, dst, [| box |])
  in
  let copy (src, dst, boxes) =
    Rig.Point.wait (B.submit_copy ~src ~dst boxes)
  in
  Thumper.group "box"
    [
      row "4096x256" (boxing ~width:256 ~rows:4096 ~pitch:512) copy;
      row "65536x4" (boxing ~width:4 ~rows:65536 ~pitch:64) copy;
    ]

let alloc_rows =
  let alloc name n =
    row name dev (fun t ->
        A.free t.g (Option.get (A.alloc t.g Rig_edge.Device n)))
  in
  Thumper.group "alloc" [ alloc "64KiB" (64 * kib); alloc "64MiB" (64 * mib) ]

let map_host_rows =
  let n = 256 * mib in
  Thumper.group "map-host"
    [
      row "256MiB"
        (fun () -> (dev (), pages n))
        (fun (t, p) ->
          A.free t.g
            (Option.get (Rig_gpu_support.mapped (A.map_host t.g p n))));
    ]

let image_rows =
  Thumper.group "image"
    [
      (* The code object read, laid over device memory, ended and its memory
         freed. *)
      row "one-object" dev (fun t ->
          match A.image t.g (Lazy.force binary) with
          | Ok (Rig_edge.Place (n, lay)) ->
              let code = Option.get (A.alloc t.g Rig_edge.Device n) in
              A.unload t.g (fst (lay code));
              A.free t.g code
          | Ok (Rig_edge.Loaded _) ->
              failwith "code the device's library placed"
          | Error why -> failwith why);
    ]

(* A release waited by blocking in [sleep], which returns on the interrupt the
   release raises. *)
let wake_rows =
  let rec sleep t =
    let seen = Rig_gpu_support.Host.get64 t.word in
    if seen < t.v then begin
      A.sleep t.g ~seen ~still_ms:1000;
      sleep t
    end
  in
  let empty () =
    let t = dev () in
    (t, prepare t [||])
  in
  let copy () =
    let t = dev () in
    (t, on_copy t)
  in
  Thumper.group "wake"
    [
      row "driver" empty (fun (t, s) ->
          submit t s;
          sleep t);
      row "copy" copy (fun (t, s) ->
          submit t s;
          sleep t);
    ]

(* Opens of the GPU with no kernel driver: a partial boot over the clean mark
   the last stop left, and a full one, which only a GPU reset to its bootloader
   takes, so that row times the reset too. Neither has a KFD twin. *)
let open_rows =
  let open_stop () =
    A.stop (get (Rig_gpu_support.opened (Rig_amd_support.gpu ()))) ~fault:None
  in
  Thumper.group "open"
    [
      row "partial" open_stop (fun () -> open_stop ());
      row "full" open_stop (fun () ->
          get (Rig_amd_pci.reset 0);
          open_stop ());
    ]

(* A full open, a reset included, takes over a second: the trials of the run
   with no kernel driver may take a minute. *)
let pci_deadline = 60.

let () =
  if pci then
    Unix.putenv "THUMPER_MACHINE" (Thumper.Baseline.machine_key () ^ "-pci");
  if Rig_amd_support.gpus () > 0 then
    let config =
      if pci then Thumper.Config.(deadline pci_deadline default)
      else Thumper.Config.default
    in
    exit
    @@ Thumper.run ~config "rig_amd"
         ((if pci then [ open_rows ] else [])
         @ [ release_rows; launch_rows; copy_rows; box_rows; alloc_rows ]
         @ (if pci then [] else [ map_host_rows ])
         @ [ image_rows; wake_rows ])
