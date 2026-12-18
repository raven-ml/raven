(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Instruction sets: how a lowered kernel becomes a target's machine code
    without a compiler.

    Where a renderer has one ({!Renderer.t.isa}), {!Codegen.linearize} replaces
    the nodes of a lowered kernel by the instructions that compute them, and
    {!Codegen.compile} encodes the list of these. The source that
    {!Renderer.t.render} writes is then their listing, to be read. An
    instruction is a call of the native code that names it ({!Op.Native}). *)

type t = {
  pre_isel_matcher : (unit -> int, Ops.t) Ops.Pattern_matcher.t;
      (** The rewrites that ready a kernel for selection. Each call of their
          context is the slot of a new register or stack buffer, below every
          {!Op.Buffer}'s slot and every slot given before. *)
  isel_matcher : (unit, Ops.t) Ops.Pattern_matcher.t;
      (** The rewrites that select instructions, after [pre_isel_matcher]. Both
          see a node before its sources, so that one instruction can take the
          place of several nodes. *)
  asm : Ops.t -> Ops.t -> string;
      (** [asm prg lin] is the machine code of the {!Op.Program} [prg], whose
          instructions are the {!Op.Linear} [lin]. *)
}
(** The type for instruction sets. *)
