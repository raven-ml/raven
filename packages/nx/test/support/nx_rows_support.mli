(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Rows of a batch that other rows never reach, for nx's and rune's suites.

    Each test draws a batch of four rows whose first row is fixed and whose
    other rows hold two fillings, NaN, infinities and [-0.] among them, and
    checks that the first row of the operation's result has the same bits under
    both, as {!Nx.section-alone} states: the operations a decoder runs over a
    batch, at fixed shapes. *)

type compile = {
  compile : 'a 'b 'd. ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> 'b;
}
(** The type for how a test runs an operation: [compile s f] is [f], or [f]
    compiled under the signature [s]. A test calls it once. *)

val tests :
  ?count:int -> compile -> (unit -> (module Nx.Devices)) -> Windtrap.test list
(** [tests c s] is a property for each operation, run through [c] on the set
    [s ()] of one device, which each asks for at its first case. [count] is each
    property's. *)
