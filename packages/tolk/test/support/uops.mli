(** Witnesses of {!Tolk.Ops} nodes, and the comparison of graphs that make new
    storage. *)

open Tolk

val uop : Ops.t Windtrap.testable
(** [uop] compares nodes by identity, which is structural equality, orders them
    by {!Tolk.Ops.compare}, and prints the graph under a node in the graph
    format ({!Graph}). *)

val numbered_like : Ops.t -> Ops.t -> Ops.t
(** [numbered_like like u] is [u] with its call-local storage ({!Tolk.Op.Alloc})
    and its buffers ({!Tolk.Op.Buffer}) in the slots of [like]'s of the same
    kind, paired in the order {!Tolk.Ops.toposort} visits them, call bodies
    included. A pass numbers the storage it makes from a counter that the
    process shares, so the numbers are no property of the pass; this compares a
    graph with a golden up to them. It is [u] if the two graphs make different
    numbers of storage, which a comparison then shows. *)

val binaries_as_sources : Ops.t -> Ops.t
(** [binaries_as_sources u] is [u] with the binary of each compiled program
    ({!Tolk.Op.Program} ending in an {!Tolk.Op.Binary}) replaced by the bytes of
    the program's source ({!Tolk.Op.Source}), call bodies included. The
    generators record programs compiled that way, so that a golden holds no
    machine code; this compares a compiled graph with such a golden. *)

(** {1:programs Compiled programs} *)

val binary_of : Ops.t -> string
(** [binary_of prg] is the binary of the compiled program [prg], its last
    source.

    Raises [Invalid_argument] if [prg] holds no binary. *)

(** {1:vectors Vectors} *)

val gathered : Ops.t -> bool
(** [gathered u] is [true] iff [u] is a stack of the lanes of more than two
    vectors that is not those vectors one after another. *)
