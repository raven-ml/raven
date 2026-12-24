(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the instruction sets of hosts share.

    A host's kernel is a function that one thread runs: its arguments are in
    registers, no thread waits for another and none has an index. *)

(**/**)

type ('operand, 'code) calls = {
  arguments : int list;
      (** The general registers of a function's arguments, the kernel's own
          first three being the address of its arguments, then the first trip
          and the end of those it runs. *)
  call : ('operand, 'code) Listing.row;
      (** Calls the function whose address [address] holds. *)
  call_code : ('operand, 'code) Listing.row;
      (** Calls the function that a label is at, which the code holds. *)
  address : int;  (** A general register that a function may write. *)
  written : int list;  (** The others that it may write, of every kind. *)
}
(** The type for how a machine's functions are called. *)

val as_c : string
(** [as_c] is {!Lines.selection.as_c} for a host. *)

val own :
  ('operand, 'code) calls ->
  general:(Ops.t -> Ops.t) ->
  pointer:(Ops.t -> Ops.t) ->
  Ops.t ->
  Ops.t option
(** [own calls ~general ~pointer] is {!Lines.selection.own} for a host, with its
    [general] and its [pointer]. A barrier is what runs before it, and a
    workgroup's shared memory is its thread's own. A call is of a function at an
    address ({!Ops.Address}), or of a compiled program, whose code the caller's
    then holds once, on integers and addresses. It returns nothing and has no
    more arguments than [calls.arguments]. *)

val asm : machine:int -> (Ops.t list -> string) -> Ops.t -> Ops.t list -> string
(** [asm ~machine assemble] is {!Lines.isa}'s [asm] for the ELF machine
    [machine] ({!Rig_elf.of_code}), with [assemble lines] the machine code of
    allocated lines. *)

val extra_matcher :
  emulated:Dtype.t list ->
  own:(unit, Ops.t) Ops.Pattern_matcher.t ->
  shifts:(unit, Ops.t) Ops.Pattern_matcher.t ->
  split:(Ops.t -> Ops.t option) ->
  (unit, Ops.t) Ops.Pattern_matcher.t
(** [extra_matcher ~emulated ~own ~shifts ~split] is {!renderer}'s
    [extra_matcher] for a host that computes the floats of [emulated], none of 8
    bits, in float32. First come the signs of floats: a negation of one of
    [emulated] changes its bits ({!Selection.negate_bits}), and one written so
    of any other is a negation ({!Selection.negation_of_bits}). The host's own
    rewrites [own] come next, then [shifts], which keeps shifts and divisions to
    what its instructions define ({!Decomp_op.pm_defined_shift},
    {!Decomp_op.pm_defined_div_shift}). At last [split u] is the operation [u]
    in vectors that its registers hold ({!Selection.in_registers}), or [None] if
    they hold [u]. *)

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
    renderer of a host's kernels that selects [isa]'s instructions, with [print]
    their text. They compute every type but the floats of 8 bits, each lane
    alone if [registers] is [None], and no source is compiled. *)
