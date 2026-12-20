(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Register allocation: the physical register of each value of a list of
    instructions.

    An instruction is given {{!Isa.vreg}virtual registers} for what it returns,
    each with the physical registers it may take. {!allocate} chooses one for
    each where it is written, in one pass over the list, and moves values to the
    kernel's frame where there are more than registers.

    An instruction that {{!Isa.lists}reads constants alone} is not kept in a
    register through the list, nor ever in the frame: it runs again wherever a
    register no longer holds its value, or the instruction that reads it reads
    the constant from memory itself.

    A sum kept in a register buffer is copied out of it, added to and copied
    back. Before any register is chosen, the two registers of each {!Isa.copy}
    become one where they have the same choices and neither is written while the
    other holds another value that is still to be read. The copy leaves the
    list. The register of an instruction's result and that of the operand it
    {{!Isa.Over_first}writes over} then become one by the same rule, where
    either is written more than once. Such a sum is added to in place, whether
    its instructions write over an operand or not. *)

val allocate : Isa.t -> Isa.linear_ctx -> Ops.t list -> Ops.t list
(** [allocate isa ctx lines] is the {{!Isa.lists}ready list} [lines], each
    register an instruction writes or reads replaced by a physical one of its
    {{!Isa.defined}choices}, with the instructions that store registers in the
    frame ({!Isa.t.spill}, {!Isa.t.fill}) among them. An instruction may read
    one operand from memory in place of a register, where the machine has a form
    for it ({!Isa.t.from_memory}). A {!Op.Noop} stands for each copy whose
    registers became one, and for each instruction that only runs again where it
    is read. The frame's size in [ctx] grows by the slots
    ({!Isa.t.assign_spill_slot}).

    Allocation keeps what the list computes:
    - every instruction reads, in its registers and its slot, what it would have
      read in the registers of [lines], whatever the trips each loop runs;
    - what an instruction writes is in registers apart, and where it writes over
      its first operand, in none that another of its operands is read from, nor
      in any operand's where it {{!Isa.Apart}writes apart}. Where an operand is
      the first too, the two may share a register but for
      {!Isa.Over_first_alone};
    - an instruction stays after the compare whose flags it reads, with only
      copies and fills between them.

    A value still to be read leaves its register only where each register that
    could be taken holds one too. It is then stored wherever its register is
    written, unless it is made of constants. The end of a loop fills again the
    registers it started with, but for those that a trip takes before it reads
    them.

    Raises [Invalid_argument] naming the line if no line ends a range's loop, a
    line that ends a loop reads or writes a register, a path reads a virtual
    register before it writes it, or an instruction is left no register to take.
*)
