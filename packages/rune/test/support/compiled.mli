(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tests of what a compiled call does. *)

val here : ?on:Rig.t -> unit -> unit
(** [here ~on ()] skips the running test where [on] runs a host's programs, as a
    host, a software device or another machine's host does, and they cannot
    compile on this machine ({!Tolk_engine.compiles}), with the reason, as where
    Clang compiles them and is missing or rig links no host code for [on]. A
    GPU's compiler that fails fails the test. [on] defaults to {!Rig.host}.
    [Rune.jit] then raises at the call that compiles, or evaluates the program,
    so what a test asserts of a compiled call does not hold. A test calls it
    before it compiles. *)

val set : 'd Nx.Devices.t -> unit
(** [set s] is {!here} on each device of [s]. *)

val jit : ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> 'b
(** [jit s f] is [Rune.jit s f], each call of which fails the running test
    unless it runs compiled: a call the compiler declines evaluates
    ({!Rune.evaluations}). *)

val evaluated : (unit -> 'a) -> 'a
(** [evaluated f] is [f ()], or raises what it raises, where a declined program
    is evaluated ({!Rune.evaluating}), which raven's tests otherwise forbid. It
    fails the running test unless a call was. *)
