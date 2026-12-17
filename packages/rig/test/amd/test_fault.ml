(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module A = Rig_amd
module S = Rig_amd_support
module Abi = Rig_amd_abi
module Pm4 = Abi.Pm4

let strf = Printf.sprintf

let contains_sub s sub =
  let n = String.length sub in
  let rec at i =
    i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
  in
  at 0

let read_fixture name =
  In_channel.with_open_bin ("fixtures/" ^ name) In_channel.input_all

let words p =
  let s = Abi.Packet.encode Int64.of_int p in
  Array.init
    (String.length s / 4)
    (fun i -> Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff)

let host_buffer s =
  let b = Bigarray.(Array1.create char c_layout (String.length s)) in
  String.iteri (fun i c -> b.{i} <- c) s;
  Rig.Buffer.of_bigarray b

let get b =
  let n = Rig.Buffer.length b in
  let a = Bigarray.(Array1.create char c_layout n) in
  Rig.Buffer.copy ~src:b ~dst:(Rig.Buffer.of_bigarray a);
  String.init n (fun i -> a.{i})

let copy ~dst src = Rig.Submission.(copy ~src:(Buffer src) ~dst:(Buffer dst))

(* A dispatch of [name] of the loaded object [p], one workgroup of 64, which
   reads no arguments. *)
let dispatch g co p name =
  let gpu = (A.capability g).gpu in
  let k = Option.get (Abi.Code_object.kernel co name) in
  let fn = Option.get (Rig.Image.resolve p name) in
  let base = Rig.Image.entry fn - k.descriptor in
  S.words_part
    (words
       (Pm4.run gpu
          (Pm4.dispatch gpu k ~program:(base + k.entry) ~scratch:0 ~args:0
             ~packet:0 ~threads:(64, 1, 1) ~groups:(1, 1, 1) ())))

let page = Rig_gpu_support.Host.page

let lost what f =
  match f () with
  | _ -> failf "%s raised no Lost" what
  | exception Rig.Lost (_, why) -> why

(* GPU [i] in a child, through amdgpu, the path the parent's checks open again,
   handed to rig. The child exits 1 naming the cause if it does not open: it
   runs no test, so it raises nothing for a runner to report. *)
let child_gpu i =
  let raw = ref None in
  let gpu = Rig_amd_amdgpu.gpu i in
  let make ~word =
    Result.map
      (fun g ->
        raw := Some g;
        g)
      (gpu.make ~word)
  in
  let opened =
    Rig.open_ { gpu with make } |> Result.map (fun d -> (d, Option.get !raw))
  in
  match opened with
  | Ok x -> x
  | Error why ->
      prerr_endline why;
      exit 1

(* Submits [wild], which stores to address 0, to the device [c] of a child,
   whose driver is [g]: the value's point. *)
let run_wild (c, g) =
  let bin = read_fixture "kernels_gfx1201.hsaco" in
  let co = Result.get_ok (Abi.Code_object.of_string bin) in
  let p =
    match Rig.Image.load c bin with
    | Ok p -> p
    | Error why ->
        prerr_endline why;
        exit 1
  in
  let wild = Rig.Submission.make c [| dispatch g co p "wild" |] in
  Rig.submit wild ~buffers:[||] ~args:[||]

(* Lets 500 ms of CPU time pass without reading a device, so that the kernel
   driver reports a fault no sleep reads. *)
let spend () =
  let t0 = Sys.time () in
  while Sys.time () -. t0 < 0.5 do
    ()
  done

(* Copies 64 bytes through the device [c]'s memory and back: whether they came
   back. *)
let copies (c, g) =
  let src = Rig.Buffer.create ~memory:Pinned c 64 in
  let dst = Rig.Buffer.create c 64
  and back = Rig.Buffer.create ~memory:Pinned c 64 in
  Rig.Buffer.copy ~src:(host_buffer (String.make 64 'y')) ~dst:src;
  let s = Rig.Submission.make c [| copy ~dst src; copy ~dst:back dst |] in
  let v = Rig.Point.value (Rig.submit s ~buffers:[||] ~args:[||]) in
  while S.signaled g < v do
    A.sleep g ~seen:(S.signaled g) ~still_ms:500
  done;
  get back = String.make 64 'y'

(* After the fault, in a process of its own: the kernel driver schedules no
   queue of a process whose address space of the GPU faulted, so the GPU's use
   after a fault is another process's. The child runs a copy of 64 bytes through
   rig and exits 0 once it holds them, 1 if it does not open or they differ. *)
let after () = exit (if copies (child_gpu 0) then 0 else 1)

(* A fault no sleep read, in a process of its own: the child runs [wild] through
   rig, lets 500 ms of CPU time pass without reading the device, and opens GPU 0
   again. It exits 0 if the open answers Error naming the fault, 1 otherwise. *)
let unread () =
  ignore (run_wild (child_gpu 0));
  spend ();
  match Rig_gpu_support.opened (Rig_amd_amdgpu.gpu 0) with
  | Ok _ ->
      prerr_endline "an open after an unread fault answered a device";
      exit 1
  | Error why ->
      prerr_endline why;
      exit (if contains_sub why "faulted in this process" then 0 else 1)

(* The children below exit 0 once their checks hold, 1 naming the first that
   does not. *)

let check what ok =
  if not ok then begin
    prerr_endline what;
    exit 1
  end

let faulted what v =
  match Rig.Point.wait v with
  | () -> check (what ^ " raised no Lost") false
  | exception Rig.Lost (_, why) ->
      check (strf "%s: %s" what why) (contains_sub why "memory fault at")

(* A sleep of no length raises a fault no sleep read, where an interrupt of
   earlier work, whose wait spun and slept on none, would end it too. *)
let behind_interrupt () =
  let ((c, g) as d) = child_gpu 0 in
  Rig.Point.wait
    (Rig.submit (Rig.Submission.make c [||]) ~buffers:[||] ~args:[||]);
  ignore (run_wild d);
  spend ();
  (match A.sleep g ~seen:(S.signaled g) ~still_ms:0 with
  | () -> check "a sleep of no length after the fault raised no Fault" false
  | exception A.Fault why -> check why (contains_sub why "memory fault at"));
  exit 0

(* GPU 1 faults while GPU 0 works, whose interrupts may wake GPU 1's sleeps, and
   its wait raises the report before that work ends. GPU 0 still runs work
   after, and its sleeps with none to wait for last their bound: the first,
   uncounted, may take the copies' interrupt. *)
let one_of_two () =
  let d0 = child_gpu 0 in
  let d1 = child_gpu 1 in
  check "GPU 0's copy before the fault" (copies d0);
  let c0 = fst d0 in
  let none = Rig.Submission.make c0 [||] in
  let t0 = Unix.gettimeofday () in
  let elapsed () = Unix.gettimeofday () -. t0 in
  let works =
    Domain.spawn @@ fun () ->
    while elapsed () < 5. do
      Rig.Point.wait (Rig.submit none ~buffers:[||] ~args:[||])
    done
  in
  faulted "GPU 1's wait" (run_wild d1);
  let t = elapsed () in
  check (strf "GPU 1's wait lasted %.1f s of GPU 0's 5 s of work" t) (t < 4.);
  Domain.join works;
  check "GPU 0's copy after GPU 1's fault" (copies d0);
  let g = snd d0 in
  let ms = 300 in
  let slept () =
    let t0 = Unix.gettimeofday () in
    A.sleep g ~seen:(S.signaled g) ~still_ms:ms;
    1000. *. (Unix.gettimeofday () -. t0)
  in
  ignore (slept ());
  let t = slept () in
  check
    (strf "GPU 0's sleep of %d ms after GPU 1's fault took %.1f ms" ms t)
    (t >= Float.of_int (ms - 10));
  exit 0

(* Both GPUs fault before a sleep reads either report, and each wait raises its
   own GPU's. *)
let both () =
  let d0 = child_gpu 0 in
  let d1 = child_gpu 1 in
  let v0 = run_wild d0 and v1 = run_wild d1 in
  spend ();
  faulted "GPU 0's wait" v0;
  faulted "GPU 1's wait" v1;
  exit 0

(* Whether the kernel keeps each GPU's page fault at its render node. *)
let keeps_faults () =
  let release =
    In_channel.with_open_bin "/proc/sys/kernel/osrelease" In_channel.input_all
  in
  Scanf.sscanf release "%d.%d" (fun a b -> (a, b)) >= (6, 7)

(* The checks that take a process of their own, by the name [in_child] runs each
   under. *)
let children =
  [
    ("after", after);
    ("unread", unread);
    ("behind_interrupt", behind_interrupt);
    ("one_of_two", one_of_two);
    ("both", both);
  ]

let child_env = "RIG_AMD_FAULT_CHILD"

let in_child name =
  Sys.command
    (strf "%s=%s %s" child_env name (Filename.quote Sys.executable_name))

let test_behind_interrupt () =
  if not (S.present ()) then skip ~reason:"the machine has no AMD GPU" ();
  if S.driverless () then skip ~reason:"the reports are amdgpu's" ();
  equal int ~msg:"the child's exit" 0 (in_child "behind_interrupt")

let need_two () =
  if S.driverless () then skip ~reason:"the reports are amdgpu's" ();
  if S.gpus () < 2 then skip ~reason:"the machine has no two AMD GPUs" ()

let test_one_of_two () =
  need_two ();
  equal int ~msg:"the child's exit" 0 (in_child "one_of_two")

let test_both () =
  need_two ();
  if not (keeps_faults ()) then
    skip ~reason:"Linux before 6.7 keeps the last GPU's page fault alone" ();
  equal int ~msg:"the child's exit" 0 (in_child "both")

(* Value 1 stores to address 0, which no GPU maps; value 2, queued behind it,
   would copy into a watched buffer. The kernel driver reports the fault: the
   device is lost, every wait and use answers at once with the report, nothing
   the device was given after the fault runs, an open of the GPU in a faulted
   process answers Error naming the fault, whether or not a sleep read it, and a
   new process runs work on the GPU. The GPU's render node holds the fault KFD
   reported, at the same address: it names the GPU's fault when KFD's report is
   another GPU's. *)
let faults () =
  let ({ S.d; g } as t) = S.open_ () in
  let bin = read_fixture "kernels_gfx1201.hsaco" in
  let co = Result.get_ok (Abi.Code_object.of_string bin) in
  let p = match Rig.Image.load d bin with Ok p -> p | Error why -> fail why in
  let zeros = String.make 64 '\000' in
  (* The watched bytes are the host's, on a page of their own the device maps,
     so the host reads them whatever became of the device. *)
  let whole = Bigarray.(Array1.create char c_layout (2 * page)) in
  Bigarray.Array1.fill whole '\000';
  let a = Rig_gpu_support.Host.data whole in
  let first = (page - (a land (page - 1))) land (page - 1) in
  let host = Bigarray.Array1.sub whole first 64 in
  let watched =
    Option.get (Rig.Buffer.borrow d (Rig.Buffer.of_bigarray host))
  in
  let src = Rig.Buffer.create ~memory:Pinned d 64 in
  Rig.Buffer.copy ~src:(host_buffer (String.make 64 'x')) ~dst:src;
  let v1 = S.submit t [| dispatch g co p "wild" |] in
  let v2 = S.submit t [| copy ~dst:watched src |] in
  let why =
    lost "the wait for the value after the fault" (fun () -> Rig.Point.wait v2)
  in
  contains ~msg:"the report" ~sub:"memory fault at" why;
  contains ~msg:"the wait for the fault's own value" ~sub:"memory fault at"
    (lost "the wait for the fault's value" (fun () -> Rig.Point.wait v1));
  contains ~msg:"a submit after the fault" ~sub:"memory fault at"
    (lost "a submit after the fault" (fun () -> S.submit t [||]));
  Rig_gpu_support.still ~msg:"the watched bytes (sampled)" string zeros
    (fun () -> String.init 64 (fun i -> host.{i}))
    ~ms:200;
  (match Rig_gpu_support.opened (Rig_amd_amdgpu.gpu 0) with
  | Ok _ -> fail "an open of the GPU in the process its fault lost"
  | Error why ->
      contains ~msg:"an open in this process"
        ~sub:"GPU 0 faulted in this process" why;
      contains ~msg:"an open in this process, the fault" ~sub:"memory fault at"
        why);
  if keeps_faults () then begin
    (* The report up to its address. *)
    let place why = List.hd (String.split_on_char '(' why) in
    match Rig_amd_amdgpu.page_fault 0 with
    | Ok (Some f) ->
        contains ~msg:"the report, with the render node's address"
          ~sub:(place f) why
    | Ok None -> fail "the render node keeps no page fault"
    | Error why -> fail why
  end;
  equal int ~msg:"an open after a fault no sleep read, in a new process" 0
    (in_child "unread");
  equal int ~msg:"a new process's copy" 0 (in_child "after")

let () =
  (match Sys.getenv_opt child_env with
  | Some name -> (List.assoc name children) ()
  | None -> ());
  exit
    (run "rig_amd fault"
       [
         group "fault"
           [
             test "a fault of the work is the kernel driver's report" faults;
             test "a fault is raised behind an interrupt no sleep took"
               test_behind_interrupt;
             test "a GPU's fault leaves another GPU's work and sleeps alone"
               test_one_of_two;
             test "two GPUs' faults each reach their own GPU's waits" test_both;
           ];
       ])
