(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type answer = string * int array

(* Entering and closing *)

external stale_add : unit -> answer = "rig_pool_test_stale_add"
external late_entry : int -> answer = "rig_pool_test_late_entry"

(* Waiting and waking *)

external caller_sleeps : held:bool -> answer = "rig_pool_test_caller_sleeps"

type wake_order = Bit_first | Decision_first | Asleep

external wake : wake_order -> answer = "rig_pool_test_wake"
external narrow_burst : unit -> answer = "rig_pool_test_narrow_burst"
external narrow_wake : unit -> answer = "rig_pool_test_narrow_wake"
external caller_closes : blocking:bool -> answer = "rig_pool_test_caller_closes"
external worker_parks : unit -> answer = "rig_pool_test_worker_parks"
external take_waits : unit -> answer = "rig_pool_test_take_waits"

(* Waits within a job *)

external lot_wake : counted_first:bool -> answer = "rig_pool_test_lot_wake"

(* Fork *)

external fork_parked : unit -> answer = "rig_pool_test_fork_parked"
external fork_running : unit -> answer = "rig_pool_test_fork_running"
external unmade : unit -> answer = "rig_pool_test_unmade"
external first_cores : unit -> answer = "rig_pool_test_first_cores"
external fork_lot : unit -> answer = "rig_pool_test_fork_lot"
