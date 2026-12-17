(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let device = Nx_support.memory 1

module On = (val Nx.devices [ device ])

let rounds = 4

let settled () =
  for _ = 1 to rounds do
    Gc.full_major ();
    ignore (Rig.Buffer.create device 0);
    Rig.free_cache device
  done;
  Rig.allocated device

let held f =
  f ();
  let before = settled () in
  f ();
  settled () - before

let peak f =
  let before = settled () in
  let (), events = Rig.Profile.take f in
  let top most = function
    | Rig.Profile.Allocation { device = d; allocated; _ }
      when Rig.equal d device ->
        Int.max most allocated
    | _ -> most
  in
  List.fold_left top before events - before
