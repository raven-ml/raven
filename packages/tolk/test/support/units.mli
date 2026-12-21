(** The units of registers, as a list that is ready for allocation or allocated
    names them. *)

open Tolk

val of_list : Isa.t -> Ops.t list -> Ops.t -> Ops.t list
(** [of_list isa lines r] is the units of [r], a register that {!Isa.vdef} names
    for a node of [lines] or one that a line of [lines] defines: the {!Isa.reg}s
    of a physical one and {!Isa.part}s of a virtual one, in order. A register no
    line defines is its own unit. *)

val offset : Ops.t -> int
(** [offset r] is where the units of [r], a register that a line defines, start
    in each of its choices. *)
