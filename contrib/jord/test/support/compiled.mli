(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Tests of what a compiled call does. *)

val here : unit -> unit
(** [here ()] skips the running test, with the reason, where this machine cannot
    compile the host's programs ({!Tolk_engine.compiles}), as where Clang is
    missing. [Rune.jit] then raises at the call that compiles, or evaluates the
    program, so what a test asserts of a compiled call does not hold. A test
    calls it before it compiles. *)
