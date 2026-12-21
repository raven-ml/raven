(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.cuda's moves on each rig driver that reaches the machine's NVIDIA GPU 0: a
   scatter Add as nx_cuda.mli states it, at each target x + S, S the sum of the
   position tree over the updates' positions along the axis, bit for bit, for
   axes past one tile, for updates whose positions step 0 along the last axis
   and into its own operand, of no update, target or column, NaNs and infinities
   among the values, operands through strided, permuted and reversed views;
   every move of complex64 arrays aligned to their parts' 4 bytes alone, as
   nx.cpu's; an assembly of more overlapping pieces than one submission
   takes; and the workspace that moves in a loop hold, within nx_cuda.mli's
   bytes. *)

open Windtrap
open Elements
open Move_cases
module Support = Nx_kernels_support

(* Scatter Adds *)

let dtypes =
  D.
    [
      Any Float32;
      Any Float64;
      Any Bfloat16;
      Any Float16;
      Any Float8_e4m3fn;
      Any Float8_e5m2;
      Any Float4_e2m1fn;
      Any Complex64;
      Any Complex128;
    ]

(* The tiles of 1024 positions, and of 256 rows, that sum updates first. *)
let covers (c : Tree_cases.case) =
  cover "an axis past one tile" (c.m > 1024);
  cover "row tiles past one tile" (c.rows && c.m > 256)

(* Draws reach row tiles past one tile, and no update, target or column, too
   rarely for every run (p 0.098 and 0.133 a case, so 100 cases miss them 3e-5
   and 7e-7 of runs): an example each. *)
let examples =
  let c = { Tree_cases.plain_case with cols = 3 } in
  [
    { c with dt = D.Any D.Bfloat16; m = 1500; d = 300; rows = true };
    c;
    { c with m = 40; d = 0 };
    { c with m = 40; cols = 0 };
  ]

(* Nx_kernel: the last piece that holds an index gives its element, and the
   fill where none does, over 700 pieces, past the launches nx.cuda submits
   together, about 18 of them over an index. *)
let test_many_pieces (b : Support.backend) () =
  let module K = (val b.kernels) in
  let n = 48 and rs = Random.State.make [| 11 |] in
  let want = Array.make (n * n) (-1L) in
  let piece i =
    let range () =
      let count = 1 + Random.State.int rs 12 in
      let step = 1 + Random.State.int rs 2 in
      let start = Random.State.int rs (n - 8 - ((count - 1) * step)) in
      if Random.State.bool rs then { M.start; count; step }
      else { M.start = start + ((count - 1) * step); count; step = -step }
    in
    let r = range () in
    let c = range () in
    let at j k = ((r.start + (j * r.step)) * n) + c.start + (k * c.step) in
    let x = Array.init (r.count * c.count) (fun e -> (1000 * i) + e) in
    Array.iteri
      (fun e v -> want.(at (e / c.count) (e mod c.count)) <- Int64.of_int v)
      x;
    (Iarray.of_array [| r; c |], ints b [| r.count; c.count |] x)
  in
  let pieces = Iarray.init 700 piece in
  let dst = A.create b.device D.Int64 (Iarray.of_array [| n; n |]) in
  done_ (K.assemble ~fill:(-1L) ~dst pieces);
  let host = A.create Rig.host D.Int64 (Iarray.of_array [| n; n |]) in
  A.transfer ~src:dst ~dst:host;
  equal (array int64) want (A.to_array host)

(* nx_cuda.mli: a [Set] without [~unique] takes 4 bytes a target while it
   runs, here past the 64 MiB the device keeps: its workspace, a buffer of
   the call's own, which counts in the driver's units ({!Rig.allocation}). *)
let test_loop_set (b : Support.backend) () =
  let module K = (val b.kernels) in
  let n = 1 lsl 25 and d = b.device in
  let into = A.create d D.Uint8 [| n |] and dst = A.create d D.Uint8 [| n |] in
  let idx = A.create d D.Int64 [| 4 |] and u = A.create d D.Uint8 [| 4 |] in
  Kernels_cases.loop_held b ~bound:(Rig.allocation d (4 * n)) (fun () ->
      done_ (K.scatter Set ~unique:false ~axis:0 ~dst ~into idx u);
      Rig.Buffer.wait (A.buffer dst) Read_write)

(* nx_cuda.mli: a [Max] scatter of complex numbers takes 4 bytes a target while
   it runs. These tests read a call's own buffers, past the 64 MiB of moves'
   workspace nx.cuda keeps (nx_cuda.ml), within the 192 MiB nx_cuda.mli allows:
   a device that kept more would show none held. *)
let test_loop_max (b : Support.backend) () =
  let module K = (val b.kernels) in
  let n = 1 lsl 25 and d = b.device in
  let into = A.create d D.Complex64 [| n |] in
  let dst = A.create d D.Complex64 [| n |] in
  let idx = ints b [| 4 |] [| 0; 7; 7; n - 1 |] in
  let u = A.create d D.Complex64 [| 4 |] in
  Kernels_cases.loop_held b
    ~bound:(Rig.allocation d (4 * n))
    (fun () ->
      done_ (K.scatter Max ~unique:false ~axis:0 ~dst ~into idx u);
      Rig.Buffer.wait (A.buffer dst) Read_write)

(* nx_cuda.mli: a float Add takes at most [75 + 2 w] bytes an update, [w] 4 at
   float32, and 21 KiB: 2^16 updates into 2^25 targets, and 2^20 into 1024,
   which tiles sum first, so that their 5.2 and 83 MiB pass the driver's 2 MiB
   granules. *)
let test_loop_add (b : Support.backend) () =
  let module K = (val b.kernels) in
  let d = b.device in
  List.iter
    (fun (t, m) ->
      let into = A.create d D.Float32 [| t |]
      and dst = A.create d D.Float32 [| t |] in
      let idx = ints b [| m |] (Array.init m (fun j -> j * 7 mod t)) in
      let u = A.create d D.Float32 [| m |] in
      let bound = (83 * m) + 21504 in
      Kernels_cases.loop_held b ~bound:(Rig.allocation d bound) (fun () ->
          done_ (K.scatter Add ~unique:false ~axis:0 ~dst ~into idx u);
          Rig.Buffer.wait (A.buffer dst) Read_write))
    [ (1 lsl 25, 1 lsl 16); (1024, 1 lsl 20) ]

(* nx_cuda.mli: a range gather takes 24 bytes a run and 8 for each 4096 runs of
   a row: here one row of 2^22 runs of one element, whose 8 KiB for each 4096
   runs fall within a driver's granule. *)
let test_loop_ranges (b : Support.backend) () =
  let module K = (val b.kernels) in
  let k = 1 lsl 22 and d = b.device in
  let x = A.create d D.Float32 [| k |] and dst = A.create d D.Float32 [| k |] in
  let starts = ints b [| k |] (Array.init k Fun.id) in
  let ends = ints b [| k |] (Array.init k (fun i -> i + 1)) in
  let bound = (24 * k) + (8 * ((k + 4095) / 4096)) in
  Kernels_cases.loop_held b ~bound:(Rig.allocation d bound) (fun () ->
      done_ (K.gather_ranges ~dst ~starts ~ends x);
      Rig.Buffer.wait (A.buffer dst) Read_write)

(* GPU 0 through CUDA and through rig.nv, opened at a test's first call;
   a test skips without its GPU. *)
let cuda () =
  match Support.gpus () with
  | b :: _ -> b
  | [] -> skip ~reason:"CUDA opens no GPU" ()

let nv () =
  match Support.nv () with
  | Some b -> b
  | None -> skip ~reason:"rig.nv opens no GPU" ()

let () =
  exit
    (Windtrap.run "nx.cuda moves"
       (List.map
          (fun (name, b) ->
            let on f x = f (b ()) x in
            group name
              [
                prop ~examples
                  "a float Add is x + S, S the position tree's sum of the \
                   updates"
                  (Tree_cases.cases dtypes)
                  (on (Tree_cases.law ~covers));
                misaligned b;
                test "the last of 700 overlapping pieces gives an element"
                  (on test_many_pieces);
                test
                  "range gathers in a loop hold 24 bytes a run and 8 each 4096 \
                   runs"
                  (on test_loop_ranges);
                test "scatters in a loop hold one scatter's workspace"
                  (on test_loop_set);
                test "complex Max scatters in a loop hold 4 bytes a target"
                  (on test_loop_max);
                test "float adds in a loop hold 83 bytes an update and 21 KiB"
                  (on test_loop_add);
              ])
          [ ("cuda", cuda); ("cuda/nv", nv) ]))
