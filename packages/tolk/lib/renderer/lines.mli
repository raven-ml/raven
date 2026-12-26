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

val calls_program : Ops.t -> bool
(** [calls_program u] is [true] iff [u] is a call of an {!Op.Program}. *)

val code_of : Ops.t -> Ops.t
(** [code_of u] stands, in a list, for the code of the program that [u] calls: a
    call of it without arguments. An instruction that reads it as a place goes
    to the code, which {!val-listing} puts after the list's own, once. *)

type ('operand, 'code) table
(** The type for rows by their names. *)

val by_name : ('operand, 'code) Listing.row list -> ('operand, 'code) table
(** [by_name rows] is the table of [rows]. *)

val row_of :
  ('operand, 'code) table -> Ops.t -> ('operand, 'code) Listing.row option
(** [row_of table u] is the row that the node [u] is an instruction of, and
    [None] for copies, labels and nodes that are no instruction. Raises
    [Invalid_argument] on an instruction that [table] lacks. *)

val latency :
  row_of:(Ops.t -> ('operand, 'code) Listing.row option) ->
  (int * ('operand, 'code) Listing.row list) list ->
  others:(('operand, 'code) Listing.row -> int) ->
  Ops.t ->
  int
(** [latency ~row_of cycles ~others] is the latency of a set's {!Isa.type-pace}:
    that of each row of [rows] is [n] for [(n, rows)] in [cycles], and that of
    any other [others row]. A copy takes a cycle. Apply it to its first three
    arguments once: the application makes the table it reads. *)

(** {1:selection Selection} *)

type ('operand, 'code) selection = {
  name : string;  (** The set's name, for what it refuses. *)
  as_c : string;
      (** The setting under which kernels of a target that names no renderer are
          compiled as C, for a kernel that calls what only C can. *)
  rows : ('operand, 'code) table;  (** Every row an instruction may be of. *)
  loaded : Ops.t -> Ops.t;
      (** An {!Op.Load}. In a set with {!Isa.t.guards} it may have two sources
          past the place: what it gives where its gate fails, then the gate. *)
  stored : Ops.t -> Ops.t;
      (** An {!Op.Store}, to a register buffer by {!store_register}. In a set
          with {!Isa.t.guards} it may have a source past the value: its gate. *)
  indexed : Ops.t -> Ops.t;  (** An {!Op.Index} of a vector. *)
  reinterpreted : Ops.t -> Ops.t;  (** An {!Op.Bitcast} of a value. *)
  computed : Ops.t -> Ops.t option;
      (** An operation on values ({!Op.Set.elementwise}) or a vector of scalars
          ({!Op.Stack}), and [None] if no instruction computes all of it. It is
          never a cast to a boolean, which is a comparison with zero. In a set
          without {!Isa.t.guards}, a selection ({!Op.Where}) may be of two
          addresses. A set whose compares set flags first calls
          {!Selection.in_turn} on a selection. *)
  jump : holds:bool -> Ops.t -> Ops.t -> Ops.t;  (** {!Isa.selection.jump}. *)
  own : Ops.t -> Ops.t option;
      (** What the machine does its own way: an {!Op.Param}, a table of bytes
          ({!Op.Binary}), an {!Op.Special}, an {!Op.Barrier}, an {!Op.Wmma}, an
          {!Op.Call} that is no instruction or an {!Op.Buffer} in {!Dtype.Local}
          memory. It is [None] for one that the set has not, and the node itself
          where it stays as it is. *)
}
(** The type for what selection asks of an instruction set. Each function is
    given a node whose sources are not selected, and gives instructions or nodes
    to select in turn, which are in the register file of the node they replace.
    An operation among these reads no instruction: to select it is to count its
    lanes, and registers have no shape to count them by.

    What a set would rather be given in another form is rewritten before, by
    {!Renderer.t.extra_matcher}: for a host, {!Host.extra_matcher} makes it. *)

val store_register : Ops.t -> Ops.t list -> Ops.t -> Ops.t
(** [store_register buf choices x] stores [x], in registers, to the register
    buffer [buf], which may take the registers [choices]. The store waits for
    what [buf] waits for ({!Op.After}). *)

val isel_matcher :
  ('operand, 'code) selection -> (unit, Ops.t) Ops.Pattern_matcher.t
(** [isel_matcher selection] is the rewrites of {!Isa.selection.isel_matcher}.
    An operation on vectors that no instruction computes is made of those on
    their lanes.

    Raises [Invalid_argument], naming the set, the operation and its type, on
    one that no instruction computes: a scalar operation that [computed] lacks,
    or one that [own] does. Of a table ({!Op.Binary}) that [own] lacks, it says
    to pass the bytes as an argument. Of a call it says what is called, and
    names [as_c] where that is C code or a kernel compiled on its own. *)

(** {1:allocation Around allocation} *)

type ('operand, 'code) set = {
  row_of : Ops.t -> ('operand, 'code) Listing.row option;
  general : Ops.t list;  (** The registers an address may take. *)
  choices : 'operand -> Ops.t list;
      (** The registers a value may take that an operand of this kind reads or
          writes. *)
  buffer_choices : Ops.t -> Ops.t list;
      (** The registers a register buffer may take. *)
  is_read_in_place : Ops.t -> bool;
      (** Whether the node that reads the instruction puts it in the list: a
          compare, whose flags the next one may change, or a jump. *)
  reserve : Isa.linear_ctx -> int -> int;
      (** Makes room for that many bytes in the frame, at the place it gives. *)
  unit_bytes : Ops.t -> int;
      (** The bytes of a physical unit, all of which are spilled. *)
  frame_address : int -> Ops.t;  (** The address of a place in the frame. *)
  move : Ops.t -> Ops.t -> Ops.t;
      (** [move x r] is the instruction that moves the unit [x] whole into the
          unit [r]. *)
}
(** The type for what allocation's rules ask of an instruction set. *)

val before_allocation :
  ('operand, 'code) set ->
  Isa.linear_ctx ->
  Ops.t ->
  (Ops.t * Ops.t list) option
(** [before_allocation set] is the rule of {!Isa.t.pre_regalloc_matcher}. A
    buffer in {!Dtype.Private} memory is a place in the frame. *)

val after_allocation :
  ('operand, 'code) set -> Ops.t -> (Ops.t * Ops.t list) option
(** [after_allocation set] is the rule of {!Isa.t.post_regalloc_matcher} for a
    copy, and an instruction that writes over an operand. *)

val file_of : ('operand, 'code) set -> Ops.t -> Ops.t list
(** [file_of set] is {!Isa.t.choices}: the registers of the operand that the
    instruction writes, and a copy's source's. *)

val writes : ('operand, 'code) set -> Ops.t -> Isa.writes
(** [writes set] is {!Isa.t.writes}: what the instruction's row says. *)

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

val unread : ('operand, 'code) Listing.row -> Ops.t -> int
(** [unread row u] is how many of [row]'s operands stand for no source of [u],
    an instruction of it: the registers that [u] defines, but one that it reads
    and writes over. *)

val nodes : ('operand, 'code) Listing.row -> Ops.t -> Ops.t list
(** [nodes row u] is the nodes that stand for the operands of [row] in [u], an
    instruction of it, in order: its {!Listing.row.results} first. What [u] is
    ordered after follows. *)

val arguments :
  ('operand -> Ops.t list -> ('arg * Ops.t list) option) ->
  ('operand, 'code) Listing.row ->
  Ops.t list ->
  'arg list
(** [arguments argument row nodes] is the argument of each operand of [row], in
    order. [argument operand nodes] is that of [operand], from the first of
    [nodes], and the nodes left for the next, or [None] if they do not give one.
    The nodes left after the last operand are ignored: a set orders an
    instruction after others by them.

    Raises [Invalid_argument], naming [row], if one has no argument. *)

type jumps = {
  turned : Ops.t -> Ops.t -> Ops.t;
      (** [turned jump place] is the jump to [place] where [jump], an allocated
          line, jumps nowhere. *)
  always : Ops.t -> Ops.t;  (** [always place] is the jump to [place]. *)
}
(** The type for the jumps by which a branch's lines stand elsewhere. *)

val listing :
  ?aside:jumps ->
  ?entered:
    (Ops.t ->
    ('operand, 'code, 'arg) Listing.line list ->
    ('operand, 'code, 'arg) Listing.line list) ->
  row_of:(Ops.t -> ('operand, 'code) Listing.row option) ->
  arguments:
    (label:(Ops.t -> int) ->
    ('operand, 'code) Listing.row ->
    Ops.t list ->
    'arg list) ->
  Ops.t list ->
  ('operand, 'code, 'arg) Listing.line list
(** [listing ~aside ~entered ~row_of ~arguments lines] is the listing of the
    allocated [lines], with their tables after them, then the code of each
    program that they {{!code_of}hold}, listed alike. [entered place code] is
    that code, which [code] starts with its label, as it stands in this list: by
    default at a multiple of {!Rig_elf.code_align}. With [aside], the lines of
    each branch that {{!Isa.gives_value}gives a value} stand after the other
    lines, which end the kernel, and jump back: such a branch is an exception to
    what the kernel has computed already, so a thread that skips it reads on.
    [arguments ~label row nodes] is the arguments of [row], given the {!nodes}
    of an instruction. [label] numbers what a label or a table marks. *)

(** {1:sets Instruction sets} *)

val operations : Op.Set.t
(** [operations] is every operation that {!isel_matcher} selects. *)

val isa :
  reads_lanes:bool ->
  any_length:bool ->
  selection:(Ops.t -> ('operand, 'code) selection) ->
  ?allocated:(Ops.t -> (Ops.t * Ops.t list) option) ->
  ?from_memory:(Ops.t -> int -> Ops.t -> Ops.t option) ->
  ?guards:bool ->
  meeting:Isa.meeting option ->
  files:(int -> Isa.file list) ->
  spill:(int -> Ops.t -> Ops.t) ->
  fill:(int -> Ops.t -> Ops.t) ->
  framed:(Isa.linear_ctx -> Ops.t list -> Ops.t list) ->
  ?pace:Isa.pace ->
  ?joins:(Ops.t -> threads:int -> bool) ->
  asm:(Ops.t -> Ops.t list -> string) ->
  ('operand, 'code) set ->
  Isa.t
(** [isa ~reads_lanes ~any_length ~selection ~allocated ~from_memory ~guards
     ~meeting ~files ~spill ~fill ~framed ~pace ~joins ~asm set] is the
    instruction set of a machine:
    - the instructions of a kernel [sink] are those of
      [{!isel_matcher} (selection sink)], and its jumps [selection sink]'s;
    - [set]'s rules make the list ready and allocated ({!before_allocation},
      {!after_allocation}), after [allocated], the set's own rewrite of an
      allocated line where it has one (defaults to none);
    - [reads_lanes], [any_length], [from_memory] (defaults to none), [guards]
      (defaults to [false]), [meeting], [files], [spill], [fill] and [framed]
      are {!Isa.t}'s [reads_lanes], [any_length], [from_memory], [guards],
      [meeting], [files], [spill], [fill] and [insert_linearized], [pace] is its
      own, [None] if absent, and [joins] is its [joins] (defaults to always);
    - the object of the program [prg] is [asm prg lines], with [lines] its
      allocated lines. *)
