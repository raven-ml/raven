(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The lists of instructions of a set whose instructions are rows
    ({!Listing.row}), from selection to a listing.

    An instruction node ({!Ops.ins}) has its row's name. Its sources are the
    row's operands in their order, but for the registers it defines: the first
    operand of a row stands for the one it returns, and is a source only where
    the row reads it. Sources past the operands are what the instruction waits
    for, as the flags it reads, or state. A jump's first source is the place
    whose label it goes to ({!Isa.label}), wherever its row has the label, and a
    compare that the jump makes itself stands for the registers it reads. *)

(**/**)

val ins :
  ?regs:Ops.t list ->
  Dtype.t ->
  ('operand, 'code) Listing.row ->
  Ops.t list ->
  Ops.t
(** [ins dt row srcs] is the instruction [row] on [srcs], which are not empty.
    It returns a value of type [dt], in [regs] if they are given. *)

val of_width :
  'width ->
  ('width * ('operand, 'code) Listing.row) list ->
  ('operand, 'code) Listing.row
(** [of_width w family] is the row of [family], rows that do one thing on
    several widths, for [w].

    Raises [Invalid_argument], naming the instruction, if there is none. *)

type ('operand, 'code) table
(** The type for rows by their names. *)

val by_name : ('operand, 'code) Listing.row list -> ('operand, 'code) table
(** [by_name rows] is the table of [rows]. *)

val row_of :
  ('operand, 'code) table -> Ops.t -> ('operand, 'code) Listing.row option
(** [row_of table u] is the row that the node [u] is an instruction of, and
    [None] for copies, labels and nodes that are no instruction. Raises
    [Invalid_argument] on an instruction that [table] lacks. *)

(** {1:selection Selection} *)

type ('operand, 'code) selection = {
  name : string;  (** The set's name, for what it refuses. *)
  rows : ('operand, 'code) table;  (** Every row an instruction may be of. *)
  general : Ops.t -> Ops.t;
      (** An integer, an address or a constant, in a general register. *)
  pointer : Ops.t -> Ops.t;  (** An address in memory, as one value. *)
  loaded : Ops.t -> Ops.t;  (** An {!Op.Load}. *)
  stored : Ops.t -> Ops.t;  (** An {!Op.Store}. *)
  indexed : Ops.t -> Ops.t;  (** An {!Op.Index} of a vector. *)
  reinterpreted : Ops.t -> Ops.t;  (** An {!Op.Bitcast} of a value. *)
  computed : Ops.t -> Ops.t option;
      (** An operation on values ({!Op.Set.elementwise}) or a vector of scalars
          ({!Op.Stack}), and [None] if no instruction computes all of it. *)
  select_pointer : Ops.t -> Ops.t -> Ops.t -> Ops.t;
      (** [select_pointer c a b] is the pointer [a] where [c] holds, and [b]
          elsewhere. *)
  bound : Ops.t -> Ops.t;
      (** The bound of a counted loop, as {!field-below} takes it. *)
  jump : holds:bool -> Ops.t -> Ops.t -> Ops.t;
      (** [jump ~holds c place] is the jump to the label of [place] where the
          boolean [c] holds, or where it fails if not [holds]: a loop's jump
          back, and a branch's past what it runs ({!Isa.with_branches}). *)
  arguments : int list;
      (** The general registers of a function's arguments, the kernel's own
          first three being the address of its arguments, then the first trip
          and the end of those it runs. *)
  call : ('operand, 'code) Listing.row;
      (** Calls the function whose address [address] holds. *)
  address : int;  (** A general register that a function may write. *)
  written : int list;  (** The others that it may write, of every kind. *)
}
(** The type for what selection asks of an instruction set. Each function is
    given a node whose sources are not selected, and gives instructions or nodes
    to select in turn. *)

val isel_matcher :
  ('operand, 'code) selection -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [isel_matcher selection] is the rewrites of {!Isa.t.isel_matcher}. An
    operation on vectors that no instruction computes is made of those on their
    lanes. A call of a function at an address ({!Ops.Address}) takes integers
    and addresses.

    Raises [Invalid_argument], naming the set, the operation and its type, on
    one that no instruction computes: another call, one that returns a value or
    has more arguments than [arguments], and a scalar operation that [computed]
    lacks. *)

(** {1:allocation Around allocation} *)

type ('operand, 'code) set = {
  row_of : Ops.t -> ('operand, 'code) Listing.row option;
  general : Ops.t list;  (** The registers a count or an address may take. *)
  choices : 'operand -> Ops.t list;
      (** The registers a value may take that an operand of this kind reads or
          writes. *)
  buffer_choices : Ops.t -> Ops.t list;
      (** The registers a register buffer may take. *)
  is_apart : 'operand -> bool;
      (** Whether an instruction that writes an operand of this kind first must
          write it in no register that it reads, but the one it writes over
          ({!Isa.Apart}, {!Isa.Over_first_alone}). *)
  is_read_in_place : Ops.t -> bool;
      (** Whether the node that reads the instruction puts it in the list: a
          compare, whose flags the next one may change, or a jump. *)
  reserve : Isa.linear_ctx -> int -> int;
      (** Makes room for that many bytes in the frame, at the place it gives. *)
  in_frame : int -> Ops.t list;  (** A place in the frame, as operands. *)
  frame_address : ('operand, 'code) Listing.row;
      (** The address of the place that [in_frame]'s operands are. *)
  table_address : ('operand, 'code) Listing.row;
      (** The address of the {!Op.Binary} that a list holds. *)
  zero : regs:Ops.t list -> Dtype.t -> Ops.t;  (** The start of a count. *)
  add_imm : (int * ('operand, 'code) Listing.row) list;
      (** A register plus a constant, by their width, 32 or 64 bits. *)
  below : Ops.t -> Ops.t -> Ops.t;
      (** The compare of a count with a bound, both signed. *)
  unless : Ops.t -> Ops.t -> Ops.t;
      (** [unless place flags] is the jump to the label of [place] where the
          count that [flags] compares is not below its bound. *)
  back : Ops.t -> Ops.t -> Ops.t;
      (** [back place flags] is the jump to the label of [place] where the count
          that [flags] compares is below its bound. *)
  move : Ops.t -> Ops.t -> Ops.t;
      (** [move x r] is the instruction that moves [x] whole into the register
          [r]. *)
}
(** The type for what allocation's rules ask of an instruction set. *)

val before_allocation :
  ('operand, 'code) set ->
  Isa.linear_ctx ->
  Ops.t ->
  (Ops.t * Ops.t list) option
(** [before_allocation set] is the rule of {!Isa.t.pre_regalloc_matcher}.

    A loop counts from zero, which is set before its label, and is tested at its
    end: it jumps back while its count is below its bound. Where it may run no
    trip it is tested before its label too. A kernel's part with no trip to run
    counts to zero or below. *)

val after_allocation :
  ('operand, 'code) set -> Ops.t -> (Ops.t * Ops.t list) option
(** [after_allocation set] is the rule of {!Isa.t.post_regalloc_matcher} for a
    loop's end, a copy, and an instruction that writes over an operand. *)

val file_of : ('operand, 'code) set -> Ops.t -> Ops.t list
(** [file_of set] is {!Isa.t.choices}: the registers of the operand that the
    instruction writes, and a copy's source's. *)

val writes : ('operand, 'code) set -> Ops.t -> Isa.writes
(** [writes set] is {!Isa.t.writes}: a row that is tied writes over its first
    operand. *)

val each :
  (Isa.linear_ctx -> Ops.t -> (Ops.t * Ops.t list) option) ->
  (Isa.linear_ctx, Ops.t * Ops.t list) Ops.Pattern_matcher.t
(** [each f] is the rewrite of every line by [f]. *)

(** {1:frames Frames laid from their top}

    The stack pointer moves down once, by a multiple of 16 bytes. What is
    reserved first is highest, so what is reserved last, the registers stored
    once all else is, is nearest the stack pointer. A place in the frame is its
    distance below the top until the frame's size is known. *)

val reserve : Isa.linear_ctx -> int -> int
(** [reserve ctx bytes] makes room for [bytes] more in the frame and is their
    place, a multiple of 8, or of 16 from 16 bytes on. *)

val frame_size : Isa.linear_ctx -> int
(** [frame_size ctx] is the bytes of the frame. *)

val in_frame : stack_pointer:Ops.t -> int -> Ops.t list
(** [in_frame ~stack_pointer at] is the operands that stand for the place [at]
    until {!placed} finds them. *)

val placed :
  stack_pointer:Ops.t ->
  size:int ->
  Ops.t ->
  (Ops.t list * int * Ops.t list) option
(** [placed ~stack_pointer ~size u] is the operands of [u] before its place in
    the frame of [size] bytes, the bytes from the stack pointer to that place,
    and the operands after it. It is [None] if [u] has no such place. *)

(** {1:listings Listings} *)

val listing :
  row_of:(Ops.t -> ('operand, 'code) Listing.row option) ->
  arguments:(label:(Ops.t -> int) -> 'operand list -> Ops.t list -> 'arg list) ->
  Ops.t list ->
  ('operand, 'code, 'arg) Listing.line list
(** [listing ~row_of ~arguments lines] is the listing of the allocated [lines],
    with their tables after them. [arguments ~label operands nodes] is the
    arguments of a row, given the nodes that stand for its operands and what it
    waits for, the one it returns first. [label] numbers what a label or a table
    marks. *)

(** {1:renderers Instruction sets and renderers} *)

val isa :
  machine:int ->
  reads_lanes:bool ->
  selection:(Ops.t -> ('operand, 'code) selection) ->
  ?allocated:(Ops.t -> (Ops.t * Ops.t list) option) ->
  ?from_memory:(Ops.t -> int -> Ops.t -> Ops.t option) ->
  assign_spill_slot:(Isa.linear_ctx -> Ops.t -> int) ->
  spill:(int -> Ops.t -> Ops.t) ->
  fill:(int -> Ops.t -> Ops.t) ->
  framed:(Isa.linear_ctx -> Ops.t list -> Ops.t list) ->
  assemble:(Ops.t list -> string) ->
  ('operand, 'code) set ->
  Isa.t
(** [isa ~machine ~reads_lanes ~selection ~allocated ~from_memory
     ~assign_spill_slot ~spill ~fill ~framed ~assemble set] is the instruction
    set of a machine whose kernels have branches ({!Isa.with_branches}):
    - the instructions of a kernel [sink] are those of
      [{!isel_matcher} (selection sink)], a branch's jump among them;
    - [set]'s rules make the list ready and allocated ({!before_allocation},
      {!after_allocation}), after [allocated], the set's own rewrite of an
      allocated line where it has one (defaults to none);
    - [reads_lanes], [from_memory] (defaults to none), [assign_spill_slot],
      [spill], [fill] and [framed] are {!Isa.t}'s [reads_lanes], [from_memory],
      [assign_spill_slot], [spill], [fill] and [insert_linearized];
    - the machine code of the allocated lines is [assemble lines], in an object
      for the ELF machine [machine] ({!Rig_elf.of_code}). *)

val renderer :
  name:string ->
  registers:Renderer.registers option ->
  extra_matcher:(unit, Ops.t) Ops.Pattern_matcher.t ->
  fma:(Dtype.t -> bool) ->
  isa:Isa.t ->
  print:(Ops.t list -> string) ->
  Helpers.Target.t ->
  Renderer.t
(** [renderer ~name ~registers ~extra_matcher ~fma ~isa ~print target] is the
    renderer of the host's kernels that selects [isa]'s instructions, with
    [print] their text. They compute every type but the floats of 8 bits, each
    lane alone if [registers] is [None], and no source is compiled. *)
