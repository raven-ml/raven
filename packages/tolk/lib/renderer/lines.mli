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
    for, as the flags it reads. *)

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

val is_instruction : ('operand, 'code) table -> Ops.t -> bool
(** [is_instruction table u] is whether [u] is an instruction of a row of
    [table], a {{!Isa.copy}copy} or a {{!Isa.label}label}, where another call is
    of a function. *)

val row_of :
  ('operand, 'code) table -> Ops.t -> ('operand, 'code) Listing.row option
(** [row_of table u] is the row that the node [u] is an instruction of, and
    [None] for copies, labels and nodes that are no instruction. Raises
    [Invalid_argument] on an instruction that [table] lacks. *)

(** {1:calls Calls} *)

val call :
  ('operand, 'code) Listing.row ->
  address:int ->
  arguments:int list ->
  written:int list ->
  held:(Ops.t -> Ops.t) ->
  Ops.t ->
  Ops.t option
(** [call row ~address ~arguments ~written ~held u] is the call [u] of a
    function at an address ({!Ops.Address}) by the instruction [row], which
    takes the function's address in the general register [address] and may write
    it. The function takes its arguments in the first of [arguments] and may
    write the registers [written] too. [held x] is the integer or the address
    [x] in a whole general register. It is [None] if [u] calls something else,
    returns a value, or has an argument of another type or more than
    [arguments]. *)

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
          write it in no register that it reads ({!Isa.Apart}). *)
  is_read_in_place : Ops.t -> bool;
      (** Whether the node that reads the instruction puts it in the list: a
          compare, whose flags the next one may change, or a jump. *)
  stack_buffer : Isa.linear_ctx -> Ops.t -> Ops.t;
      (** The address of a stack buffer, in a new register, given its place in
          the frame. *)
  table : Isa.linear_ctx -> Ops.t -> Ops.t;
      (** The address of the {!Op.Binary} that a list holds, in a new register.
      *)
  zero : regs:Ops.t list -> Dtype.t -> Ops.t;  (** The start of a count. *)
  next : regs:Ops.t list -> Ops.t -> Ops.t;  (** One more than a count. *)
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

val writes : ('operand, 'code) set -> Ops.t -> Isa.writes
(** [writes set] is {!Isa.t.writes}: a row that is tied writes over its first
    operand. *)

val each :
  (Isa.linear_ctx -> Ops.t -> (Ops.t * Ops.t list) option) ->
  (Isa.linear_ctx, Ops.t * Ops.t list) Ops.Pattern_matcher.t
(** [each f] is the rewrite of every line by [f]. *)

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

(** {1:renderers Renderers} *)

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
