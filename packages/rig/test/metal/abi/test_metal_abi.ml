(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The life of the objects an ICB owns. *)

open Windtrap
module Metal = Rig_metal_abi

let collected () =
  let collections = ref 0 in
  let[@inline never] made () =
    Metal.icb ~handle:17n ~commands:[| 23n; 42n |] ~collect:(fun () ->
        incr collections)
  in
  let b = made () in
  Gc.full_major ();
  equal int ~msg:"the reachable ICB owns its objects" 0 !collections;
  equal nativeint 17n b.handle;
  equal (array nativeint) [| 23n; 42n |] b.commands;
  ignore (Sys.opaque_identity b);
  for round = 1 to 4 do
    Gc.full_major ();
    equal int ~msg:(Printf.sprintf "collection %d" round) 1 !collections
  done

let () =
  exit
  @@ run "rig_metal_abi"
       [ test "an unreachable ICB collects its objects once" collected ]
