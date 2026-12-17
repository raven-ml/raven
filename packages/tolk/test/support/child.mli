(** Running a suite's own code in a fresh process. *)

val play : (string list -> unit) -> unit
(** [play f] runs [f args] and exits in a child started with [args]. In the
    parent it returns so the suite can run. *)

type t
(** The type of a child awaiting {!finish}. *)

val start :
  ?env:(string * string option) list -> ?stdin:string -> string list -> t
(** [start ~env ~stdin args] starts the suite again with [args] for {!play},
    even after a change of directory. Each [(name, Some value)] in [env] sets a
    variable and [(name, None)] unsets it. The child reads from file [stdin] if
    given and inherits standard input otherwise. *)

val finish : t -> Unix.process_status * string
(** [finish child] waits for [child] and returns its status and the text it
    wrote to standard output on exit 0 or to standard error otherwise. *)

val output :
  ?env:(string * string option) list -> ?stdin:string -> string list -> string
(** [output ~env ~stdin args] waits for the child {!start} starts, checks that
    it exited with 0 and returns its standard output. *)

val status : Unix.process_status Windtrap.Testable.t
(** [status] compares process statuses, including exit codes and signals. *)
