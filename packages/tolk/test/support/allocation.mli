(** What register allocation must keep.

    The checks know no instruction set, and hold a list against the list it was
    allocated from:
    - {b Values.} Each read finds the value its register held, by every path
      through the loops, each run any number of times, and the branches. A
      register of several units is held to this unit by unit.
    - {b Registers.} A register is one of its choices that the workgroup leaves
      a thread. What an instruction writes is apart, over no operand it has yet
      to read, and in no physical register whose own line comes later.
    - {b Threads.} No line that all threads run together is in a loop that some
      may leave while others run it, nor in a branch that some may skip.
    - {b Flags.} Only copies and fills that set no flag stand between a compare
      and the line that reads its flags. A compare is listed before its readers
      alone, and no other line is listed as one.
    - {b Evictions.} A value still to be read leaves its register, for a
      definition or a fill, only where each register that could be taken holds
      one too, in one of its units if it has several. Fills that end a loop put
      back what it started with, and are left out. They copy what a register
      holds where they begin, and read no other place for it, but for one value
      of each ring, where each stands in the next one's register, and for what
      stood in a register that another file's fill takes on its way. A fill that
      stands early, as where a thread {{!Tolk.Isa.Waits}waits}, is judged where
      it was chosen, at the line that reads its register. In which order the
      fills there were chosen is lost: a register that one of them moves a value
      out of counts neither as evicted nor as free for the others. A needless
      eviction of a value that is filled elsewhere there is thus not found, nor
      one for which only a register that another fill there takes was free.
    - {b Choices.} A value does not leave its register for a definition or a
      fill where another that could leave instead is wanted later, by a line
      that reads it or the end of a loop whose next trip does, and is no dearer
      to put out. Each costs a fill, and one that the innermost loop around the
      line writes, itself or by a register that is one with it, a store too,
      until one of them is put out there. Where no loop is around, the list
      stands for it. One wanted more than twice as late is always the better, as
      a fill and a store are twice a fill. This is judged where one unit is
      placed, as which places a longer run could take instead is not seen, and
      where it is sure: not at the start of a loop, of a value that a line
      writes before one reads it, of a place that another file stores in, nor of
      an operand that its instruction reads from memory.
    - {b Copies.} No copy is left between two registers of one unit each that
      {!Tolk.Regalloc} says are one.
    - {b Slots.} Registers of one unit that are stored in one slot are one, by
      the rule that {!Tolk.Regalloc} states for a result and the operand it is
      written over, and those that are one are stored in no two.
    - {b Finished lists.} A program's list holds {{!Tolk.Isa.is_line}lines}
      alone, and every register that an instruction one reaches defines is
      physical. *)

open Tolk

exception Broken of string
(** Raised on a list that breaks one of these, naming the line, counted from [0]
    in the list before allocation. *)

val checked :
  ?together:(Ops.t -> bool) -> sets_flags:(Ops.t -> bool) -> Isa.t -> Isa.t
(** [checked ~together ~sets_flags isa] is [isa], whose lists are each checked
    once allocated, and once finished. Give it to a renderer to check each
    kernel a suite compiles. A kernel's list is checked on the domain that
    compiles it, which raises {!Broken}. [together] holds for the instructions
    that all threads run together, and defaults to none. [sets_flags] holds for
    those that change the flags a compare sets. *)

val allocate :
  sets_flags:(Ops.t -> bool) -> Isa.t -> Ops.t list -> Ops.t list * Ops.t list
(** [allocate ~sets_flags isa lines] takes [lines], selected instructions,
    through the steps of {!Tolk.Codegen.linearize}, checked. It is the list
    ready for allocation, and the finished one. *)

(** {1:check Checking a list} *)

type source =
  | Slot of int
  | Constants of Ops.t
      (** The instruction of constants that computes the value, which any line
          can run again. *)

type move =
  | Fill of source * Ops.t  (** A value put in a physical register. *)
  | Spill of int * Ops.t  (** A physical register stored in a slot. *)
  | From_memory of source * Ops.t * int
      (** An instruction that reads memory for an operand, as it is on
          registers, and which operand. One instruction may be that of two that
          differ on registers: [a + b] and [b + a], with [a] in memory. *)

val check :
  ?threads:int ->
  ?together:(Ops.t -> bool) ->
  sets_flags:(Ops.t -> bool) ->
  Isa.t ->
  move:(Ops.t -> move list) ->
  Ops.t list ->
  Ops.t list ->
  unit
(** [check ~threads ~together ~sets_flags isa ~move before after] checks the
    allocated list [after] of [before], for workgroups of [threads] (default
    [1]), whose spills, fills from slots and operands read from memory [move]
    names. Of the instructions that one reading memory may be, it is the one
    whose registers hold what is read. An instruction of constants that alone
    writes its register runs where its value is read instead of on its line.
    [together] and [sets_flags] are as for {!checked}.

    Raises {!Broken} if a check fails. *)
