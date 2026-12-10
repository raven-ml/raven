(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GPU 0 through the driver, its work submitted through rig, as a program
   submits it. Memory and image rows call the driver. Each case opens its
   device in its own worker, so that no process forks after CUDA started.
   Without an NVIDIA GPU the suite has no rows. *)

module C = Rig_cuda
module S = Rig_cuda_support
module H = Rig_gpu_support.Host

external no_huge_pages : unit -> unit = "rig_bench_no_huge_pages"

(* On Linux the suite's host memory stays on base pages, 4 KiB on x86-64:
   pages sized by the host's free memory at each fault would make its rows
   measure the host's fragmentation. *)
let () = no_huge_pages ()

let fixtures = "../../test/cuda/fixtures"
let kib = 1024
let mib = 1024 * kib

(* A device and the point of its row's last submit. *)
type dev = { d : Rig.t; g : C.t; mutable v : int; mutable last : Rig.Point.t }

let get = function Ok x -> x | Error why -> failwith why

(* The point of an empty submission on [d]: the last point a row waits for
   until it submits. *)
let first_point d =
  Rig.submit (Rig.Submission.make d [||]) ~buffers:[||] ~args:[||]

(* GPU 0, opened through rig. *)
let dev () =
  let { S.d; g } = S.open_ () in
  { d; g; v = 0; last = first_point d }

(* The prepared submission of [parts] on [t] and the values [args] of its
   launches (defaults to none). *)
let prepare ?(args = [||]) t parts = (Rig.Submission.make t.d parts, args)

let submit t (s, args) =
  let p = Rig.submit s ~buffers:[||] ~args in
  t.last <- p;
  t.v <- Rig.Point.value p

let wait t = Rig.Point.wait t.last

let run t s =
  submit t s;
  wait t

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

(* [n] launches of [kernel] of kernels.ptx (defaults to [empty]) over one
   thread, as parts of COMPUTE:0 loaded by rig, their parameters left 0. *)
let launches ?(kernel = "empty") t n =
  let module Sub = Rig.Submission in
  let bin = S.fixture ~dir:fixtures "kernels.ptx" in
  let image = get (Rig.Image.load t.d bin) in
  let launch =
    Sub.launch (Option.get (Rig.Image.resolve image kernel)) ~params:16
  in
  let one =
    Sub.
      {
        groups = (1, 1, 1);
        threads = (1, 1, 1);
        shared = 0;
        params = Bytes.empty;
      }
  in
  prepare ~args:(Array.make n one) t (Array.make n launch)

(* The layers of a round of [layers-2x20], and the launches of each of its two
   submissions. *)
let layer_count = 15
let layer_launches = 20

(* A round as a model's layer loop submits it: two submissions of 20 launches
   alternating [empty] and [double_index], the first starting with [empty] and
   the second with [double_index], each submitted 15 times a round, then a wait.
   A launch's first 8 bytes of parameters point at a buffer: the even launches'
   at one each submit of the round takes anew, as a layer's activations, and the
   odd ones' at one buffer, as its weights. Each submission plays through its
   own graph, whose even nodes each submit rewrites. *)
let layering () =
  let module Sub = Rig.Submission in
  let t = dev () in
  let bin = S.fixture ~dir:fixtures "kernels.ptx" in
  let image = get (Rig.Image.load t.d bin) in
  let fn k = Option.get (Rig.Image.resolve image k) in
  let one =
    Sub.
      {
        groups = (1, 1, 1);
        threads = (1, 1, 1);
        shared = 0;
        params = Bytes.make 16 '\000';
      }
  in
  let submission first =
    let launch j =
      let kernel = if (first + j) land 1 = 0 then "empty" else "double_index" in
      Sub.launch ~refs:[| Sub.write (j land 1) ~at:0 |] (fn kernel) ~params:16
    in
    ( Sub.make t.d (Array.init layer_launches launch),
      Array.make layer_launches one )
  in
  let buffer () = Rig.Buffer.create t.d 256 in
  let weights = buffer () in
  let buffers =
    Array.init (2 * layer_count) (fun _ -> [| buffer (); weights |])
  in
  (t, [| submission 0; submission 1 |], buffers)

let release_rows =
  let empty () =
    let t = dev () in
    (t, prepare t [||])
  in
  let switching () =
    let t, empty = empty () in
    (* A copy of no bytes runs on the copy stream: it follows nothing. *)
    let copy = Rig.Submission.(copy ~src:(Buffer (Rig.Buffer.create t.d 0))
        ~dst:(Buffer (Rig.Buffer.create t.d 0))) in
    (t, prepare t [| copy |], empty)
  in
  Thumper.group "release"
    [
      row "driver" empty (fun (t, s) -> run t s);
      row "switch" switching (fun (t, copy, empty) ->
          run t (if t.v land 1 = 0 then copy else empty));
      row "no-wait-100" empty (fun (t, s) ->
          for _ = 1 to 100 do
            submit t s
          done;
          wait t);
    ]

(* [n] launches as parts of one submission. A submit of one launches plain; a
   longer one plays through the graph of its functions, which its second play
   made, and rewrites no node, so 31, 32, 33 and 64 time a graph's launch by its
   length. [4096-parts] shows what the driver's ordering costs per part of a
   large submission. [interleaved-8] alternates two submissions of 8 launches of
   different functions, [empty] and [double_index], each played through its own
   graph. *)
let launch_rows =
  let launching n () =
    let t = dev () in
    (t, launches t n)
  in
  let interleaving () =
    let t = dev () in
    (t, launches t 8, launches ~kernel:"double_index" t 8)
  in
  let launch n = row (string_of_int n) (launching n) (fun (t, s) -> run t s) in
  Thumper.group "launch"
    (List.map launch [ 1; 2; 8; 31; 32; 33; 64 ]
    @ [
        row "4096-parts" (launching 4096) (fun (t, s) -> run t s);
        row "submits-64" (launching 1) (fun (t, s) ->
            for _ = 1 to 64 do
              submit t s
            done;
            wait t);
        row "interleaved-8" interleaving (fun (t, even, odd) ->
            run t (if t.v land 1 = 0 then even else odd));
        row "layers-2x20" layering (fun (t, layers, buffers) ->
            for k = 0 to (2 * layer_count) - 1 do
              let s, args = layers.(k land 1) in
              t.last <- Rig.submit s ~buffers:buffers.(k) ~args
            done;
            wait t);
      ])

let copy_rows =
  let n = 256 * mib in
  let copying (dst, src) () =
    let t = dev () in
    let create m = Rig.Buffer.create ~memory:m t.d n in
    let dst = create dst and src = create src in
    Rig.Buffer.fill src 'w';
    (t, prepare t Rig.Submission.[| copy ~src:(Buffer src) ~dst:(Buffer dst) |])
  in
  let copy name kinds = row name (copying kinds) (fun (t, s) -> run t s) in
  Thumper.group "copy"
    [
      copy "h2d-256MiB" (Device, Pinned);
      copy "d2h-256MiB" (Pinned, Device);
      copy "d2d-256MiB" (Device, Device);
    ]

let alloc_rows =
  let alloc name n =
    row name dev (fun t -> C.free t.g (Option.get (C.alloc t.g Device n)))
  in
  Thumper.group "alloc" [ alloc "64KiB" (64 * kib); alloc "64MiB" (64 * mib) ]

let map_host_rows =
  let n = 256 * mib in
  Thumper.group "map-host"
    [
      row "256MiB"
        (fun () -> (dev (), touched n))
        (fun (t, p) ->
          C.free t.g
            (Option.get (Rig_gpu_support.mapped (C.map_host t.g p n))));
    ]

(* Loading an image of 140 kernels, the size of a kernel library's, every
   function's code placed (Rig_cuda.image), then unloading it. *)
let image_rows =
  let loading () =
    ( dev (),
      In_channel.with_open_bin
        (Filename.concat fixtures "many.cubin")
        In_channel.input_all )
  in
  Thumper.group "image"
    [
      row "load-140" loading (fun (t, bin) ->
          match C.image t.g bin with
          | Ok (Loaded m) -> C.unload t.g m
          | Ok (Place _) -> failwith "a CUDA image is placed by CUDA"
          | Error why -> failwith why);
    ]

(* An open of the GPU's device through rig and its close: the device's streams,
   its events and its first measure of the GPU's clock against the host's.
   [first-32] adds an image's load and the device's first submit of 32 launches,
   which launches them plain, as a run's first play does. *)
let open_rows =
  Thumper.group "open"
    [
      row "close" (fun () -> ()) (fun () -> S.close (S.open_ ()));
      row "first-32" (fun () -> ()) (fun () ->
          let t = dev () in
          run t (launches t 32);
          Rig.close t.d);
    ]

let () =
  if Sys.file_exists "/dev/nvidiactl" then
    exit
    @@ Thumper.run "rig_cuda"
         [
           release_rows;
           launch_rows;
           copy_rows;
           alloc_rows;
           map_host_rows;
           image_rows;
           open_rows;
         ]
