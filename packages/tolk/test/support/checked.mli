(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Renderers whose kernels are checked.

    {!Allocation} knows no instruction set. What it asks of each is here, for
    every suite that compiles with it. *)

open Tolk

val isa : Renderer.t -> Isa.t
(** [isa r] is the instruction set of [r].

    Raises [Invalid_argument] if [r] outputs source. *)

val renderer : Renderer.t -> Renderer.t
(** [renderer r] is [r], each of whose kernels is checked once its registers are
    allocated ({!Allocation.checked}).

    Raises [Invalid_argument] if [r] has no instruction set, or one that this
    module says nothing of. *)

val holding_few : Renderer.t -> Renderer.t
(** [holding_few r] is [r], which writes instructions, with its lines listed for
    a processor that holds 8 instructions, starts 2 a cycle and takes 4 cycles
    for each ({!Isa.Holds}). All but the smallest kernels then run chains beside
    each other, as only long blocks do by a processor's own numbers. *)
