(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A description on each GPU driver the machine has that runs launches: it
   leaves the bytes the same submission leaves when made by hand, and its time
   lies within the host's times around it. Kernels come from the driver's
   conformance fixtures (Rig_gpu_support.Conformance.launch_binary). *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module G = Rig_program

module type Gpu = Rig_gpu_support.Conformance

let words = 256

let le64 v =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 (Int64.of_int v);
  Bytes.to_string b

let le32 v =
  let b = Bytes.create 4 in
  Bytes.set_int32_le b 0 (Int32.of_int v);
  Bytes.to_string b

let get b =
  let n = B.length b in
  let h = B.create Rig.host n in
  B.copy ~src:b ~dst:h;
  let s = Bytes.create n in
  B.blit_to_bytes h 0 s 0 n;
  Bytes.to_string s

(* [ids] into slot 0 over 4 groups of 64 threads, [a = 5], [b = 3], [f = 2.5]:
   word [k] is [5 + 3k + 2]. Then [twice] from slot 0 into slot 1, [c = 1], its
   parameters padded to 24 bytes, the size of Metal's struct of them. *)
let ids_params =
  le64 0 ^ le64 5 ^ le32 3 ^ le32 (Int32.to_int (Int32.bits_of_float 2.5))

let twice_params = le64 0 ^ le64 0 ^ le32 1 ^ le32 0

let by_hand d image x y =
  let launch kernel params refs =
    let fn = require_some (Rig.Image.resolve image kernel) in
    Sub.launch ~refs fn ~params:(String.length params)
  in
  let s =
    Sub.make d
      [|
        launch "ids" ids_params [| Sub.write 0 ~at:0 |];
        launch "twice" twice_params [| Sub.write 1 ~at:0; Sub.read 0 ~at:8 |];
      |]
  in
  let values params ~groups ~threads =
    {
      Sub.groups = (groups, 1, 1);
      threads = (threads, 1, 1);
      shared = 0;
      params = Bytes.of_string params;
    }
  in
  let args =
    [|
      values ids_params ~groups:4 ~threads:64;
      values twice_params ~groups:words ~threads:1;
    |]
  in
  ignore (Rig.submit s ~buffers:[| x; y |] ~args)

let described d binary =
  let fixed n = { G.add = n; terms = [||] } in
  let input i = { G.base = Input i; offset = fixed 0 } in
  let launch name params refs ~groups ~threads =
    G.Launch
      {
        image = 0;
        name;
        label = name;
        params;
        scalars = [||];
        refs;
        groups = (fixed groups, fixed 1, fixed 1);
        threads = (fixed threads, fixed 1, fixed 1);
        shared = fixed 0;
      }
  in
  {
    G.devices = [| Rig.arch d |];
    ints = 0;
    memory = [||];
    images = [| { G.device = 0; binary } |];
    inputs = Iarray.init 2 (fun _ -> { G.device = 0; bytes = 4 * words });
    steps =
      [|
        G.Submit
          {
            device = 0;
            parts =
              [|
                launch "ids" ids_params
                  [| { G.at = 0; use = Write; place = input 0 } |]
                  ~groups:4 ~threads:64;
                launch "twice" twice_params
                  [|
                    { G.at = 0; use = Write; place = input 1 };
                    { G.at = 8; use = Read; place = input 0 };
                  |]
                  ~groups:words ~threads:1;
              |];
          };
      |];
  }

let launches (module Gpu : Gpu) =
  match Gpu.launch_binary () with
  | Some b -> b
  | None -> skip ~reason:"the driver runs no launch" ()

let same_bytes (module Gpu : Gpu) () =
  Gpu.with_ @@ fun t ->
  let d = t.d in
  let binary = launches (module Gpu) in
  let image = Result.get_ok (Rig.Image.load d binary) in
  let x = B.create d (4 * words) and y = B.create d (4 * words) in
  by_hand d image x y;
  let p =
    require_ok ~pp:Format.pp_print_string (G.load (described d binary) [| d |])
  in
  let x' = B.create d (4 * words) and y' = B.create d (4 * words) in
  ignore (G.run p { inputs = [| x'; y' |]; ints = [||] });
  let le32s f = String.concat "" (List.init words (fun k -> le32 (f k))) in
  equal string ~msg:"ids, by hand" (le32s (fun k -> 7 + (3 * k))) (get x);
  equal string ~msg:"twice, by hand" (le32s (fun k -> 15 + (6 * k))) (get y);
  equal string ~msg:"ids, described" (get x) (get x');
  equal string ~msg:"twice, described" (get y) (get y')

(* A time of the described program has its step's duration, which lies within
   the host's times around the call up to the error its driver states
   (Gpu.clock_error). Each of these drivers times every value rig times, as the
   times sections of rig_cuda.mli, rig_nv.mli, rig_metal.mli and rig_amd.mli
   state, so no time is [-1]. *)
let timed (module Gpu : Gpu) () =
  let opened = Rig_clock.now () in
  Gpu.with_ @@ fun t ->
  let d = t.d in
  let binary = launches (module Gpu) in
  let p =
    require_ok ~pp:Format.pp_print_string (G.load (described d binary) [| d |])
  in
  let time () =
    let inputs = Array.init 2 (fun _ -> B.create d (4 * words)) in
    let t0 = Rig_clock.now () in
    let times = G.time p { inputs; ints = [||] } in
    let t1 = Rig_clock.now () in
    let error = Gpu.clock_error t ~since:(t1 - opened) in
    equal int ~msg:"one per step" 1 (Array.length times);
    at_least int ~msg:"the step's time" ~than:0 times.(0);
    at_most int ~msg:"the step's time" ~than:(t1 - t0 + (2 * error)) times.(0)
  in
  for _ = 1 to 4 do
    time ()
  done

let gpus : (module Gpu) list =
  [
    (module Rig_metal_support);
    (module Rig_cuda_support);
    (module Rig_nv_support);
    (module Rig_amd_support);
  ]

let () =
  exit
    (run "rig.program.gpu"
       (List.map
          (fun (module Gpu : Gpu) ->
            group Gpu.class_
              [
                test "a run leaves the bytes of its submission made by hand"
                  (same_bytes (module Gpu));
                test
                  "a time's step is timed, at least 0 and within the host's \
                   window around the call up to the driver's clock error"
                  (timed (module Gpu));
              ])
          gpus))
