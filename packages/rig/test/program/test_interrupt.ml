(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Interrupt walks of programs. A run, or a time, is cut once at each poll point
   it reaches, in native code and in bytecode, by a SIGINT whose handler raises
   there ([Rig_support.polling]). The program then holds no lock and none of the
   run's inputs, and its next run is right. *)

open Windtrap
module B = Rig.Buffer
module G = Rig_program

let fixed n = { G.add = n; terms = [||] }
let one = (fixed 1, fixed 1, fixed 1)
let place base = { G.base; offset = fixed 0 }

(* On the host, over the words [x], [y] and [z]: a move of [x] into memory, a
   launch that stores its double and one more at [y], and a move of [y] into
   [z]. *)
let program () =
  let memory = place (Memory 0) and input i = place (Input i) in
  let scalar at n = { G.at; width = W64; value = fixed n } in
  let affine =
    {
      G.image = 0;
      name = "affine";
      label = "affine";
      params = String.make 40 '\000';
      scalars = [| scalar 16 1; scalar 24 2; scalar 32 1 |];
      refs =
        [|
          { G.at = 0; use = Write; place = input 1 };
          { G.at = 8; use = Read; place = memory };
        |];
      groups = one;
      threads = one;
      shared = fixed 0;
    }
  in
  {
    G.devices = [| Rig.arch Rig.host |];
    memory = [| Alloc { device = 0; kind = Device; bytes = 8; init = "" } |];
    images =
      [|
        {
          device = 0;
          binary = Rig_host_support.fixture ~dir:"../fixtures" "affine";
        };
      |];
    inputs = Iarray.init 3 (fun _ -> { G.device = 0; bytes = 8 });
    ints = 0;
    steps =
      [|
        Move { src = input 0; dst = memory; length = 8 };
        Submit { device = 0; parts = [| Launch affine |] };
        Move { src = input 1; dst = input 2; length = 8 };
      |];
  }

let word n =
  let s = Bytes.create 8 in
  Bytes.set_int64_le s 0 n;
  B.of_string (Bytes.to_string s)

let read b =
  let s = Bytes.create 8 in
  B.blit_to_bytes b 0 s 0 8;
  Bytes.get_int64_le s 0

(* [call] on fresh inputs, cut at its [n]-th poll point: whether it reached that
   point, and its inputs, held weakly. Its frame is gone when it returns. *)
let[@inline never] cut n call =
  let inputs = Array.map word [| 3L; 0L; 0L |] in
  let seen = Weak.create 3 in
  Array.iteri (fun i b -> Weak.set seen i (Some b)) inputs;
  let frame = { G.inputs; ints = [||] } in
  let reached = Rig_support.polling ~once:true n (fun () -> call frame) in
  (reached, seen)

(* Cuts [call p]'s use of a loaded program at its [n]-th poll point, in a forked
   child. Is whether it reached that point. *)
let interrupt call n =
  Rig_support.fork_result ~what:(Printf.sprintf ", cut at poll point %d" n)
    (fun () ->
      let p =
        require_ok ~pp:Format.pp_print_string
          (G.load (program ()) [| Rig.host |])
      in
      call p { G.inputs = Array.map word [| 1L; 0L; 0L |]; ints = [||] };
      let reached, inputs = cut n (call p) in
      equal ~msg:"locks held" int 0 (Rig_edge_primitive.holds ());
      Gc.full_major ();
      Gc.full_major ();
      equal ~msg:"inputs the program holds" (list bool) [ false; false; false ]
        (List.init 3 (Weak.check inputs));
      let inputs = Array.map word [| 5L; 0L; 0L |] in
      ignore (G.run p { inputs; ints = [||] } : Rig.Point.t array);
      equal ~msg:"the next run's y and z" (pair int64 int64) (11L, 11L)
        (read inputs.(1), read inputs.(2));
      reached)

let walk call () =
  Rig_support.needs_fork ();
  let rec from n = if interrupt call n then from (n + 1) else n - 1 in
  greater ~msg:"poll points" int ~than:0 (from 1)

(* A callback inside a run that locks a mutex its thread holds raises what
   [Mutex.lock] does, at each allocation of the run, and the program runs again:
   a [Sys_error] of [Mutex.lock]'s is not always the program's own lock's. *)
let test_own_error () =
  let p =
    require_ok ~pp:Format.pp_print_string (G.load (program ()) [| Rig.host |])
  in
  let own = Mutex.create () in
  Mutex.lock own;
  let again () = Mutex.lock own in
  let error = match again () with () -> "none" | exception Sys_error w -> w in
  let frame = { G.inputs = Array.map word [| 1L; 0L; 0L |]; ints = [||] } in
  let call () = ignore (G.run p frame : Rig.Point.t array) in
  let rec from n =
    match Rig_support.interrupted ~landing:(Call again) n call with
    | reached ->
        equal ~msg:(Printf.sprintf "allocation %d reached" n) bool false reached;
        n - 1
    | exception Sys_error w ->
        equal ~msg:(Printf.sprintf "raised at allocation %d" n) string error w;
        call ();
        from (n + 1)
  in
  greater ~msg:"allocations" int ~than:0 (from 1);
  Mutex.unlock own

let () =
  exit
    (Windtrap.run "rig.program interrupts"
       [
         test "a run cut at any poll point leaves its program ready"
           (walk (fun p f -> ignore (G.run p f : Rig.Point.t array)));
         test "a time cut at any poll point leaves its program ready"
           (walk (fun p f -> ignore (G.time p f : int array)));
         test "a callback's own Sys_error leaves a run as it was raised"
           test_own_error;
       ])
