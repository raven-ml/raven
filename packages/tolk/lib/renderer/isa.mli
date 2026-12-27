(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Instruction sets: how a lowered kernel becomes a target's machine code
    without a compiler.

    Where a renderer has one ({!Renderer.t.output}), {!Codegen.linearize}
    replaces the nodes of a lowered kernel by the instructions that compute
    them, lists these and gives each value a register, and {!Codegen.compile}
    encodes the list. The source that {!Renderer.t.render} writes is then their
    listing, to be read.

    An {e instruction} is a call of the native code that names it on its
    operands ({!Ops.ins}): nodes that instructions compute, and constants. One
    that returns a value defines a register, which its readers take it for; it
    may define others. A {e physical register} is one of the machine's, and a
    {e virtual register} stands for one that allocation ({!Regalloc}) chooses
    among those it may take. An instruction of type [Void] defines none: a
    store, a jump, or a {e compare}, which sets the machine's flags. A compare
    is the last operand of each instruction that reads its flags, and stands
    just before it in the list, once for each.

    The instructions {!copy} and {!label} are every machine's. The others are
    the instruction set's own. *)

(** {1:registers Registers}

    A register is a node. A physical one is storage in registers of slot [0] or
    more. A virtual one goes by the instruction that defines it, or by that
    instruction's {!result} after the first. One that several instructions
    define has a name, a parameter in registers of a slot below [0]. Slots below
    [0] are also those of a kernel's register buffers, once {!ready} has placed
    them: such a buffer is the virtual register of its slot, which the
    instructions that store into it define ({!copy}).

    A register is a {e run} of {e units} in a row. A unit is the least that a
    machine's instructions name: 32 bits where a value of 64 takes two
    registers, and a whole register where none takes more, as on every host. A
    machine numbers the units of all its files together. A run of [n] units
    starts at a multiple of {!block}[ n], so that of two that meet, one holds
    the other. *)

val block : int -> int
(** [block n] is the least power of two that is not below [n]. *)

val reg : ?units:int -> int -> Ops.t
(** [reg ~units slot] is the physical register of the [units] (default [1]) from
    [slot] on, which must be [0] or more.

    Raises [Invalid_argument] if [slot] is no multiple of [block units]. *)

val is_physical : Ops.t -> bool
(** [is_physical u] is [true] iff [u] is a register that {!reg} gives. *)

val units : Ops.t -> int
(** [units r] is the units of the physical register [r]. *)

val vreg : int -> Dtype.t -> Ops.t list -> Ops.t
(** [vreg slot dt choices] is the definition of the virtual register [slot],
    below [0], of a value of type [dt], which may take the physical registers
    [choices], each of as many units. It is for {!Ops.ins}'s [regs], and an
    operand only in a list already made. Two registers of one slot and type are
    one, and must have the same [choices].

    Of choices equally free, allocation takes the first, so those that some
    instruction is fixed to go last. *)

val one_of : Ops.t list -> Ops.t
(** [one_of choices] stands for a register of the instruction's own, without a
    name, that may take the physical registers [choices]. It is for {!Ops.ins}'s
    [regs] and for {!copy}'s [reg]. *)

val part : ?units:int -> Ops.t -> int -> Ops.t
(** [part ~units u first] is the [units] (default [1]) from [first] on, counted
    from [0], of the register of [u]'s value, as an operand, or of the register
    [u], as one of {!Ops.ins}'s [regs]. A part of a physical register is the
    physical register, and of a part a part of the whole. Any other is an
    {!Op.Shrink}, which has no shape: units are no axis of the value.

    Raises [Invalid_argument] if the part is past its register, where [u] states
    its units, or if [first] is no multiple of [block units]. *)

val part_of : Ops.t -> (Ops.t * int * int) option
(** [part_of r] is [Some (u, first, units)] iff [r] is the {!Op.Shrink} that
    {!part} makes of [u]. *)

val result : Ops.t -> int -> Ops.t
(** [result u k] is the register that the instruction [u] defines after its
    first [k], as an operand: a carry, a remainder. [result u 0] is [u], its
    value. *)

val regs : Ops.t -> Ops.t list
(** [regs u] is the registers the line [u] defines, as {!Ops.ins} was given
    them: those of an instruction, its value's first, and a physical register
    where it is a line of its own, as an argument's is. A register buffer's line
    defines none, nor does an instruction whose value may take any of
    {!t.choices}, nor a call of an address before it is selected. *)

val vdef : Ops.t -> Ops.t option
(** [vdef u] names the register that holds [u]'s value: the first that an
    instruction defines, or that a {!result} is, physical or {{!vreg}named}, and
    the instruction or the result itself where that register has no name; a
    register buffer's own; and its source's for an {!Op.After}, and for an
    {!Op.Cast} or {!Op.Bitcast} that no instruction replaced. For a {!part}, it
    is that part of the register that holds it. It is [None] for any other node.
*)

val rdef : Ops.t -> Ops.t
(** [rdef u] is [vdef u], for a node of an allocated list.

    Raises [Invalid_argument] if that is no physical register. *)

(** {1:instructions Instructions} *)

val code : Ops.t -> string option
(** [code u] is the name of the instruction [u], and [None] if [u] is no
    instruction. *)

val copy : ?reg:Ops.t -> Ops.t -> Ops.t
(** [copy ~reg u] is the instruction that moves the register of [u], whole and
    whatever its type, into [reg], or without it into any of {!t.choices}.
    Allocation makes the two registers one where it can ({!Regalloc}); an
    instruction set writes the copies that are left as its own move. A copy sets
    no flag. *)

val join : Dtype.t -> reg:Ops.t -> Ops.t list -> Ops.t
(** [join dt ~reg us] is the {!copy} of the registers of [us], which are not
    empty, in turn into the units of [reg], as a value of type [dt]. What
    computes each of [us] can then write it in place ({!Regalloc}). *)

val is_copy : Ops.t -> bool
(** [is_copy u] is [true] iff [u] is a {!copy}. *)

val label : Ops.t -> Ops.t
(** [label u] is the instruction that marks a place in the list, named by the
    node [u]: a jump's first operand is the name of the place it jumps to, such
    as the {!Op.Range} of the loop that it runs again. *)

val is_label : Ops.t -> bool
(** [is_label u] is [true] iff [u] is a {!label}. *)

val compare_of : Ops.t list -> Ops.t option
(** [compare_of operands] is the compare whose flags the instruction on
    [operands] reads, if it reads any. *)

(** {1:lists Lists}

    Selected instructions are listed ({!Linearizer.linearize}), and the list is
    readied for allocation: rewritten by {!before_allocation}, and left with the
    {{!is_line}lines} alone. In a ready list:
    - each line comes after those that it reads, itself or through orders, parts
      and casts, which are no lines;
    - an instruction that returns a value has a register for it, and one that
      reads flags stands just after the compare that sets them, but for the
      {!Op.If} of the branch that a jump starts;
    - a {!copy} is of one unit;
    - a loop is the lines after an {!Op.Range} up to the one line that runs and
      has it as a source, a {!label} apart, which reads and writes no register
      of a {{!type-file}file}. No other line leaves it: it runs once at least;
    - a {{!ranges}branch} is the lines after an {!Op.If} up to its {!Op.Endif}:
      a loop that may run no trip and runs no second. The jump that skips it
      stands before the [If], with what it reads;
    - each unit of a virtual register is written before it is read, on every
      path. A loop or a branch may write a register that a line before it wrote,
      and lines after it read what the way taken wrote last. A branch gives a
      value so: the register holds one value before the [If], and another after
      the [Endif] where the branch is taken;
    - an instruction that returns one value and reads constants alone, or
      registers that no line writes, sets no flag and returns the same value
      wherever in the list it runs;
    - a physical register that a line reads is a result of each line that writes
      it, one of no {{!type-file}file} too, such as the mask of the threads that
      run. A value read from one that changes is then computed on its line
      alone;
    - a physical register on a line of its own, such as an argument's, holds its
      value from the start, so no line before may write it. That line writes it:
      an instruction that reads it runs once, on its own line. One that no line
      writes, such as a stack pointer, is no virtual register's choice. One of
      no file is the instruction set's to keep, such as a predicate that a
      loop's test writes and the jump after it reads;
    - each instruction finds registers enough. Of two registers that it reads,
      or of two that it writes, the choices are apart, or one's are all among
      the other's, counted in units. A register's choices have more units than
      the others among them can take, each counted as the {!block} of the longer
      of the two. Where the instruction
      {{!type-writes}writes over its first operand or apart from all}, its first
      result counts the operands that it may not be written over too.

    Allocation follows one thread. Where threads part, at a loop that some leave
    before others or a branch that some skip, a set whose threads share
    registers also keeps that:
    - the threads that leave wait at the loop's end for the others;
    - a shared register written where threads have parted is read only there;
    - a shared register that overflows into one that each thread has is moved
      there and back by instructions that hold while some threads wait. *)

val is_line : Ops.t -> bool
(** [is_line u] is [true] iff [u] is a line of a ready list: an instruction, a
    buffer, which states a register or memory, a table of bytes, or where a loop
    or a branch starts or ends. Any other node, such as an order, a constant or
    a part of a register, is read by the lines that need it. *)

type linear_ctx = {
  vregs : unit -> int;
      (** The slot of a new virtual register, below every slot the list names.
      *)
  mutable stack_size : int;
      (** The bytes of the frame: stack buffers, spilled registers and the
          caller's registers. *)
}
(** The type for what the steps from a list of selected instructions to an
    allocated one share. *)

val linear_ctx : Ops.t list -> linear_ctx
(** [linear_ctx lines] is the context of the list [lines], its frame empty. *)

val listed :
  choices:(Ops.t -> Ops.t list) -> linear_ctx -> Ops.t -> Ops.t * Ops.t list
(** [listed ~choices ctx u] is the rewrite of {!t.pre_regalloc_matcher} for
    every instruction but a compare, which leaves its own place in the list: the
    instruction [u], and the lines in its place, the compare whose flags it
    reads, if it does, then [u]. A {!copy} of several units or of several
    operands is a copy of each unit instead, and its readers take the register
    after them, which gets a name from [ctx] if it has none. [choices] is
    {!t.choices}.

    Raises [Invalid_argument] on such a copy whose operands have not as many
    units as its register, or one of which is a unit of its register. *)

type lines := (linear_ctx, Ops.t * Ops.t list) Ops.Pattern_matcher.t
(** Rewrites of a list's lines: the node its readers take for the line, and the
    lines in its place ({!Codegen.line_rewrite}). *)

(** {1:sets Instruction sets} *)

(** The type for where a machine may write the first register an instruction
    defines. *)
type writes =
  | Over_any  (** In any register, that of an operand read last there too. *)
  | Over_first
      (** Over its first operand, of as many units, and in the register of no
          other. Where the two are given different registers,
          {!t.post_regalloc_matcher} copies the operand into the result's, a
          unit at a time. *)
  | Over_either
      (** As {!Over_first}, where the first two operands may trade places: over
          the one whose register the result has, or else over the first. *)
  | Over_first_alone
      (** As {!Over_first}, where the machine also refuses the first operand's
          register for another: an operand that is the first too has its own,
          and the first is copied. *)
  | Apart  (** In the register of no operand. *)

val is_over_first : writes -> bool
(** [is_over_first w] is [true] iff [w] is {!Over_first}, {!Over_either} or
    {!Over_first_alone}. *)

type file = {
  registers : Ops.t list;
      (** The units that values may take. A physical register of no file is left
          as it is. *)
  overflow : overflow;
  banks : int;
      (** The banks the units lie in, at least [1]. Units whose slots are equal
          modulo [banks] share one, and an instruction that reads two of one
          bank may wait for the second. {!Regalloc} then prefers registers of
          different banks for what a line reads together. [1] where that costs
          nothing or was not timed. *)
}
(** The type for register files: the units allocated in one pass, which overflow
    to one place. A value's choices say which of them it competes for. Choices
    with a unit outside the file are not the file's. *)

(** The type for where a unit goes that its file has no room for. It is stored
    there wherever it is written, and put back in a register where it is wanted.
    In a file that overflows somewhere, a {!copy} of {!Dtype.Uint64} moves a
    value whole between any two of its choices, whatever its type. *)
and overflow =
  | Frame  (** In the kernel's frame ({!t.spill}, {!t.fill}). *)
  | Into of file
      (** In a register of that file, which is allocated later, by a {!copy}
          each way of {!Dtype.Uint64}, whatever the value's type. *)
  | Refused
      (** Nowhere: a list that needs more registers is refused, and so is one
          with a loop or a branch whose ways leave a register in two places. *)

type selection = {
  isel_matcher : (unit, Ops.t) Ops.Pattern_matcher.t;
      (** The rewrites that select the instructions of all but the kernel's
          {{!ranges}loops and branches}. They see a node before its sources, so
          that one instruction can take the place of several nodes. *)
  jump : holds:bool -> Ops.t -> Ops.t -> Ops.t;
      (** [jump ~holds c place] is the instruction that jumps to the label of
          [place] where the boolean [c], not yet selected, holds, or where it
          fails if not [holds]. *)
}
(** The type for how a set selects the instructions of one kernel. *)

type meeting = {
  enter : Ops.t -> Ops.t;
      (** [enter place] is the line before a loop or a branch, which defines a
          register that keeps which threads came. *)
  leave : Ops.t -> Ops.t;
      (** [leave entry] is the line after it, of its line [entry], where the
          threads wait for each other. The label of [place] comes next. *)
  waits : bool;
      (** Whether they wait there for the threads that [enter]'s register keeps.
          There is then no meeting around a call of a program, whose own loops
          and branches take the same registers. Where they don't wait, [leave]
          only has those run again that a jump turned off. *)
}
(** The type for how the threads of a GPU that run in step meet, after a loop
    that some leave before others or a branch that some skip. A jump may part
    threads only where its range's trips differ between them by
    {!Uniform.varying}: elsewhere there is no meeting. *)

(** The type for how a processor runs a list. A [latency] gives the cycles from
    the start of an instruction that returns a value to that of the first that
    can read it. An instruction whose time isn't fixed, as a load, has a typical
    one. *)
type pace =
  | Waits of {
      latency : Ops.t -> int;
      busy : Ops.t -> int;
      kept : Ops.t -> (int * Ops.t) list;
      room : Ops.t list -> workgroups:int -> threads:int -> int list -> int list;
    }
      (** A thread's that waits for what a line reads and meanwhile starts
          nothing else. {!Linearizer.by_wait} moves lines up into the waits.

          [busy line] is the cycles for which [line] keeps the thread's way to
          memory, [0] if it takes none. The next line that takes it starts there
          after them, so that of loads in a row each ends after the one before
          it.

          [kept line] is sources of [line], each with the place it is read by. A
          source that is also in what the line right before it kept, with the
          same place, is read at no cost.

          [room lines ~workgroups ~threads held] is the most registers of each
          of the set's {!t.files}, in their order, that lets as many groups of
          threads in step run at once as [held] does, of those that a launch of
          [lines] by [workgroups] of [threads] threads brings a processor. *)
  | Holds of { latency : Ops.t -> int; held : int; starts : int }
      (** A processor's that holds [held] instructions, at least [1], until what
          they read is there, and meanwhile starts others that come later in the
          list. Of those it holds it starts [starts] a cycle at most, at least
          [1]: of one kind, as multiply-adds, it may start fewer.
          {!Linearizer.by_need} lists chains of lines beside each other. *)

type t = {
  selection : Ops.t -> selection;
      (** [selection sink] is how the kernel [sink], which {!ready} gives, is
          selected. {!select} applies it, once. *)
  meeting : meeting option;
      (** How threads meet, and [None] where each runs by itself. *)
  reads_lanes : bool;
      (** Whether an operation on vectors can read one lane of a register for
          all of its own. Where none can, a load of a float that fills a
          register is made alone ({!Coalesce.memory_coalescing}). *)
  any_length : bool;
      (** Whether one instruction loads or stores any number of elements up to a
          register. Where it moves a power of two of them, so do the accesses
          that {!Coalesce.memory_coalescing} makes. *)
  pre_regalloc_matcher : lines;
      (** The rewrites that make the list of selected instructions
          {{!lists}ready}, but for its loops and branches: each compare is put
          before its readers ({!listed}), and each stack buffer is its place in
          the frame. {!before_allocation} applies them. *)
  files : int -> file list;
      (** [files n] is the register files that a thread has in a workgroup of
          [n], each before any it overflows into, in the order they are
          allocated. A GPU shares its registers among the threads it holds, and
          starts no workgroup that it cannot hold whole. *)
  guards : bool;
      (** Whether an access of memory takes its gate as an operand. Where none
          does, {!ready} gives a gated access a slot of its own. *)
  choices : Ops.t -> Ops.t list;
      (** The physical registers that may hold the value of an instruction that
          states none. *)
  writes : Ops.t -> writes;  (** Where an instruction may write. *)
  assign_spill_slot : linear_ctx -> Ops.t -> int;
      (** [assign_spill_slot ctx r] makes room in the frame for the physical
          unit [r], whole, and is its offset. *)
  spill : int -> Ops.t -> Ops.t;
      (** [spill slot r] is the instruction that stores the physical unit [r],
          whole, at [slot]. It sets no flag. *)
  fill : int -> Ops.t -> Ops.t;
      (** [fill slot r] is the instruction that reads [slot] into the physical
          unit [r], whole, whatever the type of the value there. It sets no
          flag. *)
  from_memory : Ops.t -> int -> Ops.t -> Ops.t option;
      (** [from_memory u k load] is the instruction [u] with its operand [k]
          read from the memory that [load] fills a register from, a [fill] or
          another instruction that reads no register, if the machine has one. *)
  insert_linearized : linear_ctx -> Ops.t list -> Ops.t list;
      (** [insert_linearized ctx lines] is the allocated list [lines] with the
          instructions that enter and leave its frame, whose size is then known.
      *)
  post_regalloc_matcher : lines;
      (** The rewrites from allocated lines to the machine's instructions: each
          {!copy} becomes a move, or nothing where its two registers are one,
          and each instruction that writes its first operand is preceded by a
          move where it needs one. {!after_allocation} applies them. *)
  pace : pace option;
      (** How a processor runs a list, or [None] where the set doesn't state it,
          and its lines are listed only to hold few values
          ({!Linearizer.by_need}). *)
  joins : Ops.t -> threads:int -> bool;
      (** [joins prg ~threads] is whether a launch of [threads] threads a
          workgroup can run the {!Op.Program} [prg] in some of its workgroups:
          its registers leave room for what the launch gives it, and its threads
          wait for each other only if they are as many. *)
  asm : Ops.t -> Ops.t -> string;
      (** [asm prg lin] is the machine code of the {!Op.Program} [prg], whose
          instructions are the {!Op.Linear} [lin]. *)
}
(** The type for instruction sets. *)

type defined = {
  name : Ops.t;  (** What {!vdef} gives for the lines that read it. *)
  choices : Ops.t list;
      (** The physical registers it may take, of the whole for a part. *)
}
(** The type for the registers an instruction defines. *)

val defined : t -> Ops.t -> defined list
(** [defined isa u] is the registers that the line [u] of a ready list defines,
    that of the value it returns first. *)

val file_of : file list -> Ops.t list -> int option
(** [file_of files choices] is the place in [files] of the first file that holds
    a unit of a register of [choices], the file of a value that may take them,
    or [None] if none does. Apply it to [files] once: the application makes the
    tables it reads. *)

(** {1:ranges Loops and branches}

    A range bounded by [where c 1 0] is a loop of one trip where [c] holds and
    of none elsewhere ({!Branches}). In instructions it is a {e branch}, unless
    something reads its count. A branch counts nothing. Its lines are a compare,
    the jump past the branch, the {!Op.If}, what runs in the branch, the
    {!Op.Endif}, and once allocated the {!label} the jump goes to. The [If]
    reads the place of that label. The [Endif] reads the [If] and, where the
    branch {{!gives_value}gives a value}, a place for the branch's lines
    elsewhere ({!Lines.listing}).

    Any other range is a loop. One of [n] trips:
    - counts in a register buffer of the range's type, zero before the loop and
      one more after each trip's body. That type is [n]'s, so the last count,
      [n], fits. The set selects it as any other value;
    - is one of no type, whose {!Op.Backedge} runs it again while the count is
      below [n]: its label, its body, a compare and the jump back;
    - is in the branch of [0 < n], with its count, unless [n] is a constant
      above zero.

    Where a set has a {!t.meeting}, its lines are around each loop and branch
    whose trips may differ between threads ({!Uniform.varying}). A loop in its
    branch has them once, around the branch. *)

val branch_condition : Ops.t -> Ops.t option
(** [branch_condition r] is [Some c] iff [r] is a range bounded by
    [where c 1 0], whatever the bound is ordered after. *)

val is_branch : Ops.t -> bool
(** [is_branch u] is [true] iff [u] is the range of a branch, in a kernel of
    selected instructions. *)

val listed_again : Ops.t -> Ops.t list
(** [listed_again u] is the lines of a list of selected instructions that stand
    again right before [u] once the list is ready ({!before_allocation}), in
    order: the compare whose flags the instruction [u] reads, and for a branch
    or an {!Op.Backedge} its jump, after the jump's compare. *)

val gives_value : Ops.t -> bool
(** [gives_value u] is [true] iff [u] ends a branch whose last line writes a
    register buffer, selected or not. Such a branch is an operation: what it
    leaves is read through that buffer. *)

(** {1:readying Readying a kernel} *)

val register_of : Ops.t -> Ops.t option
(** [register_of at] is the register buffer that the address [at] reaches, after
    what [at] is ordered after, and [None] if [at] reaches memory or is no
    address. Once {!ready} has placed a kernel's buffers, it is one register. *)

val window : Ops.t -> Ops.t -> (int * int) option
(** [window buf at] is [Some (first, n)] iff the address [at] reaches the [n]
    elements of [buf] from [first] on, whatever the trip, and says so: [at]
    indexes or shrinks [buf] from a constant, or is [buf] itself. *)

val ready : t -> Ops.t -> Ops.t
(** [ready isa sink] is the lowered kernel [sink] as [isa]'s instructions are
    selected for it. Each new register or stack buffer has a slot of its own,
    below every {!Op.Buffer}'s.

    Each buffer in registers is replaced, whatever its slot. One whose loads and
    stores reach disjoint runs of its elements, each from a constant, becomes a
    buffer for each run, which is one register; its accesses reach it from its
    first element. Any other, and one whose address a call takes, becomes a
    buffer in the kernel's frame, in {!Dtype.Private} memory. A register that
    has a gated store is given zeros at the kernel's start, so that none of its
    reads comes before every write. What a buffer in registers holds before its
    first store is unspecified, wherever it is placed.

    Each gated access becomes one that is not, but for those of memory where
    [isa] has [guards]:
    - of memory, at the address [where gate address slot], with [slot] a buffer
      in the frame, which a load finds its alternative in. Loads of one constant
      alternative share theirs, and so do the stores of one type and length. A
      store whose gate has read its place stores there again what it read where
      those clauses fail, if the load runs in the store's loops and no other,
      under no gate, and the kernel has no other store to that storage, no call
      and no barrier;
    - of a register, a load is the selection of its value or the alternative,
      and a store stores the selection of the value or what the register holds
      on that trip of the loops around the store. *)

(** {1:steps From a kernel to its lines}

    {!Codegen.linearize} takes these steps, which add the set's
    {{!ranges}loops and branches} to its own rewrites. *)

val select : t -> Ops.t -> Ops.t
(** [select isa sink] is the lowered kernel [sink] in [isa]'s instructions:
    {!ready}, then rewritten by its {!t.selection}. Each store and call stays in
    the loops and the branches it runs in, whatever the selection folds of what
    it reads ({!Simplify.pinned}). The selection refuses what it has no
    instruction for, a call of a body among it: a body's own nodes are not
    selected. *)

val before_allocation : t -> lines
(** [before_allocation isa] is the rewrites that make the list of a selected
    kernel {{!lists}ready}. They raise [Invalid_argument] on an {!Op.Range}, an
    {!Op.End} or an {!Op.Backedge} that {!t.pre_regalloc_matcher} rewrites: its
    lines are the {!ranges}' alone. *)

val after_allocation : t -> lines
(** [after_allocation isa] is the rewrites from allocated lines to the machine's
    instructions and labels. The bounds of a branch stay among them. They raise
    [Invalid_argument] on an {!Op.Endif} that {!t.post_regalloc_matcher}
    rewrites. *)
