(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

let create_linear_with_vars ?plan ~cores big_sink =
  let fn, externs = Schedule.export big_sink in
  let linear = Schedule.create_linear ?plan ~cores fn in
  (Schedule.bind_externs externs linear, Schedule.bindings externs)
