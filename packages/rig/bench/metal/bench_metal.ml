(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The Mac's GPU through the driver, its work submitted through rig. A row waits
   as a caller does, through rig's wait. Memory and image rows call the driver.
   Each case opens its device in its own worker, so that no process forks after
   Metal started. *)

module M = Rig_metal
module S = Rig_metal_support
module H = Rig_gpu_support.Host

(* The function an entry answered, which the bench needs. *)
let found : Rig_edge.entry_answer -> Rig_edge.entry = function
  | Entry e -> e
  | Absent -> failwith "no such function"
  | Refused why -> failwith why
  | No_memory n -> failwith (Printf.sprintf "no memory for %d bytes" n)

let metallib = S.fixture ~dir:"../../test/metal/fixtures" "fill"
let kib = 1024
let mib = 1024 * kib

(* A device and [step] as the driver names it and as rig loaded it, which a
   launch writes into the one buffer of [buffers]. *)
type dev = {
  d : Rig.t;
  g : M.t;
  mutable last : Rig.Point.t;
  step : int;
  args : M.region;
  image : Rig.Image.t;
  buffers : Rig.Buffer.t array;
}

let get = function Ok x -> x | Error why -> failwith why
let alloc t n = Option.get (M.alloc t.g Rig_edge.Device n)
let host r = Option.get (M.locate r).host
let address r = Option.get (M.locate r).address
let handle r = (M.locate r).handle

let load d =
  match get (M.image d metallib) with
  | Rig_edge.Loaded i -> i
  | Place _ -> failwith "Metal asked to place its code"

(* The point of an empty submission on [d]: the last point a row waits for
   until it submits. *)
let first_point d =
  Rig.submit (Rig.Submission.make d [||]) ~buffers:[||] ~args:[||]

(* A device opened through rig, whose argument buffer points [step] at a word of
   its own. *)
let dev () =
  let { S.d; g } = S.open_ () in
  let step = (found (S.entry (load g) "step")).code in
  let args = Option.get (M.alloc g Rig_edge.Device 16) in
  let image = get (Rig.Image.load d metallib) in
  let out = Rig.Buffer.create d 16 in
  let t =
    { d; g; last = first_point d; step; args; image; buffers = [| out |] }
  in
  H.set64 (host args) (address (alloc t 16));
  t

let prepare_c_call t f = Rig_gpu_support.prepare t.d [ S.part f ]

let submit t (s, buffers, args) =
  let p = Rig.submit s ~buffers ~args in
  t.last <- p

(* The values of a launch over one thread with [n] bytes of parameters, 0. *)
let one_thread n =
  Rig.Submission.
    {
      groups = (1, 1, 1);
      threads = (1, 1, 1);
      shared = 0;
      params = Bytes.make n '\000';
    }

(* [step] launched [n] times in one submission, each over one thread and writing
   [out]. *)
let launches t n =
  let module Sub = Rig.Submission in
  let fn = Option.get (Rig.Image.resolve t.image "step") in
  let step = Sub.launch ~refs:[| Sub.write 0 ~at:0 |] fn ~params:16 in
  let s = Sub.make t.d (Array.make n step) in
  (s, t.buffers, Array.init n (fun _ -> one_thread 16))

(* The rounds of [spin] a launch of {!spinning} runs: about 0.5 ms of the M1
   Max's GPU. *)
let spin_rounds = 15_000

(* [spin] launched once over one thread for [spin_rounds], writing [out]. *)
let spinning t =
  let module Sub = Rig.Submission in
  let fn = Option.get (Rig.Image.resolve t.image "spin") in
  let spin = Sub.launch ~refs:[| Sub.write 0 ~at:0 |] fn ~params:16 in
  let args = one_thread 16 in
  Bytes.set_int32_le args.params 8 (Int32.of_int spin_rounds);
  (Sub.make t.d [| spin |], t.buffers, [| args |])

let wait t = Rig.Point.wait t.last

let run t s =
  submit t s;
  wait t

(* A part running an indirect command buffer of [n] dispatches of [step]. *)
let indirect t n =
  let dispatch =
    {
      Rig_metal_abi.pipeline = t.step;
      offset = 0;
      groups = (1, 1, 1);
      threads = (1, 1, 1);
    }
  in
  let b =
    get ((M.capability t.g).icb (handle t.args) (Array.make n dispatch))
  in
  prepare_c_call t (S.execute b)

(* A part dispatching [step] once, directly. *)
let step t =
  let f = S.dispatch ~pipeline:t.step t.args ~groups:1 ~threads:1 in
  prepare_c_call t f

let stepping () =
  let t = dev () in
  (t, step t)

let row name setup f = Thumper.bench_with_setup ~setup name f

let launch_rows =
  (* A submission of [n] launches of [step]. *)
  let launched n () =
    let t = dev () in
    (t, launches t n)
  in
  let run_launches (t, s) =
    submit t s;
    wait t
  in
  (* [burst] submissions of a launch of {!spinning}, a wait for the [early]th,
     [host_ns] of the host's own work, then a wait for the last: a program that
     reads its first results while the GPU runs the rest. Once a command buffer
     of these launches completed, the device ends one at 2 ms of their estimated
     work, four launches on the M1 Max, so the [early]th returns at about 3.5 ms
     and the host's work runs beside the GPU's 8 ms. Where the launches after
     the three the backlog commits share one command buffer, the [early]th
     returns with the last, about 8 ms in, and the host's work follows. *)
  let burst = 16 and early = 4 and host_ns = 4_000_000 in
  let early_results (t, s) =
    for _ = 1 to early do
      submit t s
    done;
    let first = t.last in
    for _ = early + 1 to burst do
      submit t s
    done;
    Rig.Point.wait first;
    let until = Rig_clock.now () + host_ns in
    while Rig_clock.now () < until do
      ()
    done;
    wait t
  in
  let live () =
    let t, s = launched 1 () in
    let regions = List.init 4096 (fun _ -> alloc t (64 * kib)) in
    (t, s, regions)
  in
  let recorded n () =
    let t = dev () in
    (t, indirect t n)
  in
  let spun () =
    let t = dev () in
    (t, spinning t)
  in
  Thumper.group "launch"
    [
      row "1" (launched 1) run_launches;
      row "64" (launched 64) run_launches;
      row "early-16" spun early_results;
      row "1-live-4096" live (fun (t, s, _) -> run_launches (t, s));
      row "icb-64" (recorded 64) (fun (t, s) -> run t s);
    ]

let alloc_rows =
  let n_row name n = row name dev (fun t -> M.free t.g (alloc t n)) in
  Thumper.group "alloc"
    [
      n_row "64KiB" (64 * kib);
      n_row "64MiB" (64 * mib);
      row "first-use-64MiB" stepping (fun (t, s) ->
          let r = alloc t (64 * mib) in
          H.set64 (host t.args) (address r);
          run t s;
          M.free t.g r);
    ]

let map_host_rows =
  let n = 64 * mib in
  (* Pages written once, so that no map faults them in. *)
  let written () =
    let p = H.pages n in
    for i = 0 to (n / H.page) - 1 do
      H.set8 (p + (i * H.page)) 0
    done;
    p
  in
  let pages () = (dev (), written ()) in
  Thumper.group "map-host"
    [
      row "64MiB" pages (fun (t, p) ->
          M.free t.g
            (Option.get (Rig_gpu_support.mapped (M.map_host t.g p n))));
    ]

(* rig's load of an image and its first resolve, which waits for Metal's
   asynchronous answer; the image unloads once collected, in whichever later
   call runs the pending releases, so the row pays the unloads amortised. *)
let image_rows =
  let resolved t =
    ignore (Rig.Image.resolve (get (Rig.Image.load t.d metallib)) "fill")
  in
  Thumper.group "image" [ row "load-resolve" dev resolved ]

(* Without Metal the suite skips, as a GPU suite does without its GPU. It looks
   for the framework: counting GPUs would start Metal in this process, and a
   worker forked after that crashes. *)
let () =
  if not (Sys.file_exists "/System/Library/Frameworks/Metal.framework") then
    print_endline "rig_metal: skipped, no Metal"
  else
    exit
    @@ Thumper.run "rig_metal"
         [ launch_rows; alloc_rows; map_host_rows; image_rows ]
