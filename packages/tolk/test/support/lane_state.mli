(** A check of the lanes that riscv64's instructions compute.

    How many lanes an instruction on vectors computes, and how wide, is state
    that another sets ({!Tolk.Riscv64.lanes_read}), so one missing on a path is
    a wrong number there or a trap. The check follows every path of a program
    and runs none, so any machine makes it. *)

open Tolk

val check : vector_bits:int -> Ops.t -> unit
(** [check ~vector_bits prg] fails, naming the line, unless in the program [prg]
    for vector registers of [vector_bits] bits:
    - each instruction on lanes finds as many set as it computes, of its type if
      it has one, on every path to it;
    - the lanes set fit the register, or the half of one that their type names;
    - a vector register is moved only where some type is set, as a processor may
      refuse the move elsewhere. None is at the kernel's entry, nor after a
      call. *)
