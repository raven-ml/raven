(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Scans compiled with a beam search, on any set of devices. *)

val draws : [ `Forward | `Reverse ] -> (module Nx.Devices) -> unit
(** [draws dir s] checks that a scan on [s]'s devices over five rows of a view
    one row into storage of seven, whose step adds its row to its carry and
    scales the sum by a uniform draw in a scope at the row's index, compiled
    with a beam search of width [2], gives the bits it gives compiled without
    one: with [`Forward] its final carry and outputs, its step reading row [r]
    at trip [r]; with [`Reverse] its gradient in the rows, whose reverse scan
    writes row [n - 1 - r] at trip [r]. The search times anew, as with no result
    kept. The bits show what the program computes on the trips it runs: a
    candidate timed on a row outside the storage it is passed reads memory
    unseen, unless the device faults on it. *)
