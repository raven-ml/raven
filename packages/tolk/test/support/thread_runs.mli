(** What each thread runs of a linear program.

    A law on memory asks which accesses a thread makes, and where. This module
    lists a program's instructions at chosen trips of its loops, and says which
    of them a thread runs. *)

open Tolk

(** {1:lines Lines} *)

(** What a line runs under. *)
type guard =
  | Holds of Ops.t  (** The condition of an {!Op.If}. *)
  | Trip of Ops.t
      (** A range: its trip is below its bound. A branch is a range that runs
          one trip for some threads and none for others. *)

type line = {
  u : Ops.t;  (** The instruction. *)
  at : int;  (** Its place in the program. *)
  trips : (Ops.t * int) list;
      (** The ranges around it, innermost first, each at its trip. *)
  guards : guard list;  (** What it runs under, innermost first. *)
}

val iter : trips:(Ops.t -> int list) -> Ops.t list -> (line -> unit) -> unit
(** [iter ~trips program f] applies [f] to each instruction of the linear
    [program], in the order a thread meets them, each range [r] at the trips
    [trips r]. The ranges, their ends and the bounds of an {!Op.If} are not
    lines. *)

val extent : Ops.t -> int
(** [extent u] is the most trips of the range [u], or the threads of the
    hardware index [u]. *)

(** {1:threads Threads} *)

val value : (Ops.t * int) list -> Ops.t -> int option
(** [value env u] is the integer or boolean [u], a boolean as [0] or [1], where
    [env] binds each range, hardware index and variable. It is [None] where [u]
    computes from memory, or from what [env] does not bind. *)

val runs : (Ops.t -> int option) -> guard list -> bool option
(** [runs value guards] is whether the thread for which a node is [value]'s runs
    a line under [guards]: [None] where no guard fails and one is unknown. *)
