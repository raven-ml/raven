(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** {!Nx.attention} under {!Nx.causal} on a set's values, for nx's suites and
    those of its GPU kernel libraries.

    A call under [causal] gives [o] and [lse] the bits it gives them under an
    array that holds, at every pair, whether [k <= q + (len - tq)]: for as many
    keys as rows and for more, with lengths and without, at each float dtype
    attention takes. *)

val tests : (unit -> (module Nx.Devices)) -> Windtrap.test list
(** [tests set] is the test above on [set ()], which it calls and which skips it
    ({!Windtrap.skip}) where the set does not open. *)
