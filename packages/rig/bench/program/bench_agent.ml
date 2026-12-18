(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Polled runs its queue as work arrives, as a GPU runs beside its host. *)
let () =
  let polled () =
    Ok [ fst (Rig_support.Polled.open_ ~runs:`Itself "POLLED:0") ]
  in
  Rig_bin.Agent.serve ~kinds:[ ("POLLED", polled) ] "127.0.0.1" 0
