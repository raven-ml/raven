(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let device = Nx_support.memory 1

module On = (val Nx.devices [ device ])

let rounds = 4

(* A chain of finalisers can release a buffer one collection late. Wait for the
   work that uses it before returning it to the driver. *)
let settle devices =
  let release d =
    Rig.Point.wait (Rig.Point.submitted d);
    Rig.free_cache d
  in
  for _ = 1 to rounds do
    Gc.full_major ();
    List.iter release devices
  done

let settled d =
  settle [ d ];
  Rig.allocated d

let settled_all devices =
  settle devices;
  List.map Rig.allocated devices

let with_budget devices ~extra f =
  let budgets = List.map Rig.budget devices in
  let held = settled_all devices in
  Fun.protect
    ~finally:(fun () -> List.iter2 Rig.set_budget devices budgets)
    (fun () ->
      List.iter2 (fun d h -> Rig.set_budget d (h + extra d)) devices held;
      f ())

let held f =
  let warm = f () in
  let before = settled device in
  let result = f () in
  let held = settled device - before in
  ignore (Sys.opaque_identity (f, warm, result));
  held

let peak device f =
  if Rig.equal device Rig.host then
    invalid_arg "Memory.peak: the host does not record allocations";
  let before = settled device in
  let result, events = Rig.Profile.take f in
  let top most = function
    | Rig.Profile.Allocation { device = d; allocated; _ }
      when Rig.equal d device ->
        Int.max most allocated
    | _ -> most
  in
  (result, List.fold_left top before events - before, events)
