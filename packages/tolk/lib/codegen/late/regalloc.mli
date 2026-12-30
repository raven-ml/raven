(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Register allocation: the physical register of each value of a list of
    instructions.

    An instruction states, for each register it defines, the physical registers
    that one may take ({!Isa.defined}). The register goes by the instruction, or
    by a {{!Isa.vreg}parameter} where it has a name. {!allocate} chooses one for
    each where it is written, in one pass over the list for each
    {{!Isa.type-file}file} of registers, in turn. Where a file has too few, it
    moves values to where the file {{!Isa.type-overflow}overflows}: the kernel's
    frame, or a register of a later file, which is then allocated with the rest
    of that file.

    A register of several {{!Isa.reg}units} takes as many in a row. Each unit is
    read, written and stored on its own, but where one is fixes where the others
    go.

    An instruction that {{!Isa.lists}reads constants alone} and returns one unit
    is not kept in a register through the list, nor ever in the frame: it runs
    again wherever a register no longer holds its value, or the instruction that
    reads it reads the constant from memory itself. One of several units, or
    whose unit is one of a longer register, is kept as any other value.

    Where a file has several {{!Isa.type-file}banks}, a value of one unit that
    would take a free register takes another free one that the list has named
    already, if the next line to read the value reads fewer registers of that
    one's bank beside it. No value is evicted for a bank, and where every
    register is of one unit the list names no more of them than without banks.
    Beside longer registers, a unit may take one of a row that a later value
    wants whole, which then evicts another or names a higher one.

    A sum kept in a register buffer is copied out of it, added to and copied
    back. Before any register is chosen, the two registers of each {!Isa.copy}
    become one where they have the same choices and neither is written while the
    other holds another value that is still to be read. So does a register with
    a unit of a longer one, the operand of a {!Isa.join}, where it may take that
    unit wherever the longer may be, and the longer has more places than the
    other registers of any line can take: what computes it writes it in place.
    The copy leaves the list. The register of an instruction's result then
    becomes one, by the same rule, with that of an operand it
    {{!Isa.type-writes}may write over}, the first that can, where the operand's
    is written more than once. Where the machine must write over the operand, it
    is enough that the result's is. So a sum keeps one register through its
    steps, unless a value between two of them is read later.

    Of two operands that {{!Isa.Over_either}may trade places}, the result is
    written over the first, or over the second where only that one is read for
    the last time.

    A value in the frame is filled right before the line that reads it. Where a
    thread {{!Isa.Waits}waits} for what a line reads, it is filled as soon as
    the frame holds it and no line before that one names its register, but after
    the last line at which ways part or meet: the lines from there to the reader
    run during the load.

    {b Where ways meet.} A loop's first line is reached from above and from its
    last line, and the line after a branch from its last line and from the jump
    past it. Both ways find the registers as they were at the loop's {!Op.Range}
    or the branch's {!Op.If}:
    - before a loop's last line, what the next trip reads is put back in the
      registers it had, by a copy where another register holds it;
    - what a branch ends with in another register than at its start has left it
      for the lines after. If one of them reads it, each write that may reach
      that read, before the branch or in it, is also stored where its file
      overflows, and the value is read from there.

    So a register may be written before a loop or a branch, written again in it
    and read after, in every file that overflows. *)

val allocate :
  threads:int -> Isa.t -> Isa.linear_ctx -> Ops.t list -> Ops.t list
(** [allocate ~threads isa ctx lines] is the {{!Isa.lists}ready list} [lines],
    each register an instruction writes or reads replaced by a physical one of
    its {{!Isa.defined}choices} that a thread has in a workgroup of [threads]
    ({!Isa.t.files}), with the instructions that store units in the frame
    ({!Isa.t.spill}, {!Isa.t.fill}) or in a later file ({!Isa.copy}) among them.
    An instruction may read one operand from memory in place of a register,
    where the machine has a form for it ({!Isa.t.from_memory}). A {!Op.Noop}
    stands for each copy whose registers became one, and for each instruction
    that only runs again where it is read. The frame's size in [ctx] grows by
    the slots ({!Isa.t.assign_spill_slot}).

    Allocation keeps what the list computes:
    - every instruction reads, in its registers and its slot, what it would have
      read in the registers of [lines], whatever the trips each loop runs;
    - what an instruction writes is in registers apart, and where it writes over
      its first operand, or either of two, in none that another operand is read
      from, nor in any operand's where it {{!Isa.Apart}writes apart}. Where an
      operand is the first too, the two may share a register but for
      {!Isa.Over_first_alone};
    - an instruction stays after the compare whose flags it reads, with only
      copies and fills between them.

    Of the registers that hold no value still to be read, a value takes one that
    no line must write for another value while it is read, if there is one. One
    whose instruction runs again takes any.

    A value still to be read leaves its register only where each register that
    could be taken holds one too, or where ways meet. It is then stored wherever
    its register is written, unless its instruction runs again. The units of a
    register leave together where the line takes a place that one of them would
    take. The end of a loop leaves out of what it puts back the registers that a
    trip takes before it reads them.

    The value that leaves is the one whose register is then free for the most
    lines, up to its next mention, for each instruction that this adds. The last
    line of a loop mentions what its next trip reads. A fill is one. A store is
    another where the innermost loop around the line writes the value, or one
    that shares its register by the rule above, and none of them has left or
    been filled there yet. After the first, each is priced as a fill alone.
    Without a loop, the list stands for it. This is the price of a choice: which
    writes are then stored is said above. A value whose instruction runs again
    needs no store. A register of several units takes the place where the least
    of these prices, over the values there, is greatest. So, but where a loop
    starts, nothing leaves a place while all that another it could take holds is
    next mentioned more than twice as late. What a loop starts with is chosen by
    what that loop writes. The units of a register that it mentions are kept
    together, the registers in the order of the least price in each, lowest
    first, and none leaves for a later one.

    Raises [Invalid_argument] naming the line if no line ends a range's loop, a
    line that ends a loop reads or writes a register, a line before it reads the
    range, a line ends a loop that is not the innermost open one, as where loops
    cross or a line ends two, a path reads a unit of a virtual register before
    it writes it, a line names a part past its register, writes a register that
    no file holds or that its file holds no choice of whole, an instruction is
    left no register to take, or a file that overflows {{!Isa.Refused}nowhere}
    has too few, or must store a register that is in two places where ways meet.
*)

(**/**)

(* For tests. [live ~threads isa lines] is, for each file of [isa], how many
   units are live at each of [lines], as {!allocate} finds them before it takes
   any. *)

val live : threads:int -> Isa.t -> Ops.t list -> int list list

(**/**)
