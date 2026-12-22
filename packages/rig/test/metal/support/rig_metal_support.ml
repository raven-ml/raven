(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Rig_metal

external virtual_mac : unit -> bool = "rig_metal_test_virtual"
external room_c : nativeint -> nativeint -> int -> int = "rig_metal_test_room"

let room g (e : Rig_edge.entry) ~params =
  match room_c (Rig_metal.facts g).edge e.launch params with
  | 0 -> `Fits
  | 1 -> `Later
  | 2 -> `Never
  | _ -> `Grow

let virtual_mac = virtual_mac ()

include Rig_gpu_support.Make (struct
  module D = Rig_metal

  let class_ = "METAL"

  (* A virtual Mac's paravirtual GPU has no residency sets, which a device
     needs. *)
  let present () =
    Sys.file_exists "/System/Library/Frameworks/Metal.framework"
    && not virtual_mac
  let open_ ~word = (Rig_metal.gpu 0).make ~word
end)

(* Code *)

(* The longest wait of a prepare, rig's slice of a wait. *)
let still_ms = 200

let rec answered i f =
  if not (Rig_metal.prepare i f ~still_ms) then answered i f

let entry i f =
  answered i f;
  Rig_metal.entry i f

(* C calls *)

type arg =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

external failing_arg : int -> arg = "rig_metal_test_failing"
external failing_c_call : unit -> nativeint = "rig_metal_test_failing_c_call"

external dispatch_arg : nativeint -> nativeint -> int -> int -> int -> arg
  = "rig_metal_test_dispatch"

external split_arg : arg -> nativeint -> int -> int -> unit
  = "rig_metal_test_split"

external dispatch_c_call : unit -> nativeint = "rig_metal_test_dispatch_c_call"
external execute_arg : nativeint -> int -> arg = "rig_metal_test_execute"
external execute_c_call : unit -> nativeint = "rig_metal_test_execute_c_call"

type c_call = { fn : nativeint; arg : arg; keep : Rig_gpu_support.kept }

let part f =
  let bytes = String.init (Bigarray.Array1.dim f.arg) (fun i -> f.arg.{i}) in
  let part = Rig.Submission.c_call f.fn ~params:(String.length bytes) in
  let init _ = Some (Rig_gpu_support.c_call_args bytes) in
  {
    Rig_gpu_support.part = (fun _ -> part);
    buffers = [||];
    fixed = [];
    keep = f.keep;
    init;
  }

let failing code =
  { fn = failing_c_call (); arg = failing_arg code; keep = Kept () }

let dispatch ~pipeline ?(offset = 0) args ~groups ~threads =
  let arg =
    dispatch_arg
      (Nativeint.of_int pipeline)
      (Rig_metal.locate args).handle offset groups threads
  in
  { fn = dispatch_c_call (); arg; keep = Kept () }

let split f d k ~times = split_arg f.arg (Rig_metal.capability d).split k times

let execute (b : Rig_metal_abi.icb) =
  {
    fn = execute_c_call ();
    arg = execute_arg b.handle (Array.length b.commands);
    keep = Kept b;
  }

let hold g =
  let b = Bytes.create 8 in
  Bytes.set_int64_ne b 0 (Int64.of_nativeint (Rig_metal.gate_handle g));
  let arg = Bigarray.Array1.create Bigarray.char Bigarray.c_layout 8 in
  Bytes.iteri (fun i c -> arg.{i} <- c) b;
  { fn = Rig_metal.hold; arg; keep = Kept g }

external watching_arg : nativeint -> arg * nativeint = "rig_metal_test_watching"
external watching_c_call : unit -> nativeint = "rig_metal_test_watching_c_call"

let watching () =
  let arg, slot = watching_arg Rig_metal.command_buffer in
  ({ fn = watching_c_call (); arg; keep = Kept () }, slot)

external marking_arg : unit -> arg * nativeint = "rig_metal_test_marking"
external marking_c_call : unit -> nativeint = "rig_metal_test_marking_c_call"
external marked : nativeint -> nativeint = "rig_metal_test_marked"
external unmark : nativeint -> unit = "rig_metal_test_unmark"

let marking () =
  let arg, slot = marking_arg () in
  ({ fn = marking_c_call (); arg; keep = Kept () }, slot)

external resize : nativeint -> groups:int -> threads:int -> unit
  = "rig_metal_test_resize"

(* Probes *)

external macos : unit -> bool = "rig_metal_test_macos"

let macos = macos ()

let fixture ~dir f =
  In_channel.with_open_bin
    (Filename.concat dir (f ^ ".metallib"))
    In_channel.input_all

external weak : nativeint -> nativeint = "rig_metal_test_weak"
external alive : nativeint -> bool = "rig_metal_test_alive"
external uptime : unit -> int = "rig_metal_test_uptime"

(* Conformance *)

let binary () =
  ( fixture ~dir:"../metal/fixtures" "fill",
    [ "fill"; "step"; "spin"; "bump"; "copy" ] )

let second ~word = Some ((Rig_metal.gpu 0).make ~word)
let launch_binary () = Some (fixture ~dir:"../metal/fixtures" "launch")
let wide_binary _ = launch_binary ()
let images = Rig_gpu_support.loader (fun () -> fst (binary ()))

let launching = Rig_gpu_support.launching

(* The kernel [copy] has a thread per word and no bound: the grid is the words,
   in threadgroups of the most threads up to 256 that divide them. *)
let copy_words t ~dst ~src =
  let words = Rig.Buffer.length src / 4 in
  let rec threads k = if words mod k = 0 then k else threads (k - 1) in
  let threads = threads (Int.min words 256) in
  let w =
    launching (images t.d) "copy" ~params:16 ~groups:(words / threads) ~threads
      [| (dst, Rig.Read_write, 0); (src, Rig.Read, 8) |]
      ignore
  in
  w

(* rig_metal.mli: a value's times are its command buffers' [GPUStartTime]
   and [GPUEndTime], on the host's clock. *)
let clock_error _ ~since:_ = 0

(* Times on the host's clock need no measure. *)
let age _ = false

(* The kernel [spin] runs [c] steps of a generator on one thread, then writes
   its state at [out], here a word of its own. A step takes about 29 ns on an M1
   Max: one per 10 ns leaves room for faster GPUs. *)

let spin t ~ns =
  let c = Int.min ((ns / 10) + 1) 0xffff_ffff in
  let out = Rig_gpu_support.arguments t.d (String.make 8 '\000') in
  let w =
    launching (images t.d) "spin" ~params:16 ~groups:1 ~threads:1
      [| (out, Rig.Read_write, 0) |]
      (fun b -> Bytes.set_int32_le b 8 (Int32.of_int c))
  in
  w
