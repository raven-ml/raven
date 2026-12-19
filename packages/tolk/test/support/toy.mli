(** A toy instruction set, and the running of its lists.

    It has what allocation must serve: two register files of any size, whole
    registers of several lanes, instructions of three addresses and instructions
    that write over their first operand, one that writes over none of its own
    ([away], a difference), some that read one from the frame, operands and
    results fixed to one register, an instruction of two results, and flags that
    all but moves, jumps, spills and fills clear. An instruction is named by
    what it computes, an operation's by its {!Tolk.Op.name}, followed by its
    lanes where it has several, as [ADD.4].

    Its lists run before allocation, on virtual registers, and after it. *)

open Tolk

(** {1:machines Machines} *)

type machine = {
  general : int;  (** Registers of integers and addresses: at most [31]. *)
  vector : int;  (** Registers of floats and of several lanes: at most [32]. *)
}
(** The type for the sizes of the two register files. *)

val general : machine -> Ops.t list
(** [general m] is the physical registers of integers, from slot [0] on. *)

val first_vector : int
(** [first_vector] is the slot of the first vector register. *)

val isa : machine -> Isa.t
(** [isa m] is the instruction set on the machine [m]. It selects the integer
    and float arithmetic of kernels, encodes nothing, and takes
    {!Isa.pre_isel_matcher}. *)

val renderer : ?wrap:(Isa.t -> Isa.t) -> machine -> Renderer.t
(** [renderer ~wrap m] is a renderer of the instruction set [wrap (isa m)]
    ([wrap] defaults to the identity). *)

(** {1:instructions Instructions}

    As selection makes them: without registers, but for those they are fixed to.
*)

val imm : Ops.t -> Ops.t
(** [imm u] is [u], made by an instruction if it is a constant. *)

val ins :
  ?dtype:Dtype.t ->
  ?regs:Ops.t list ->
  ?lanes:int ->
  Ops.t ->
  string ->
  Ops.t list ->
  Ops.t
(** [ins ~lanes u name srcs] is the instruction [name] of [lanes] lanes (default
    [1]) on [u] and [srcs], each {!imm}, as {!Tolk.Ops.ins}. *)

val cmp : Ops.t -> Ops.t -> Ops.t
(** [cmp a b] sets the flags to whether [a < b], or for booleans [a <> b]. *)

val select : Ops.t -> Ops.t -> Ops.t -> Ops.t
(** [select a b flags] is [a] if the compare [flags] held and [b] otherwise. It
    writes over [b]. *)

val shift : machine -> Op.t -> Ops.t -> Ops.t -> Ops.t
(** [shift m op a b] is the shift [op] of [a] by [b], which it reads in one
    register alone, over a copy of [a]. *)

val div : machine -> Ops.t -> Ops.t -> Ops.t
(** [div m a b] is the quotient of [a] by [b], truncated, over a copy of [a]. It
    writes the remainder too, each in one register alone. *)

val set : machine -> Ops.t -> Ops.t -> Ops.t
(** [set m buf x] stores [x] in the register buffer [buf]. *)

(** {1:running Running} *)

exception Wrong of string
(** Raised by {!run} on a list the machine would not run as written. *)

type store = { slot : int; element : int; value : Dtype.value }
(** The type for the store of [value] at an element of an argument's storage. *)

val run : ?inputs:(int * Dtype.value array) list -> Ops.t list -> store list
(** [run ~inputs lines] is the stores into arguments that [lines] does, in
    order. [inputs] is the arguments' first contents, by slot (default none).
    [lines] is ready for allocation, or allocated and finished.

    Raises {!Wrong} if an instruction reads a register, a slot of the frame or
    storage that nothing wrote, or the flags of another compare than its own, or
    if an allocated one does not write over the operand it should, or writes
    over one it should not. *)
