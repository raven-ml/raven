(** Running a suite in several worker processes. *)

val run :
  preferred:int -> one_domain:bool -> string -> Windtrap.test list -> int
(** [run ~preferred ~one_domain suite tests] is [Windtrap.run suite tests]
    under [-j n], with [n] the smaller of [preferred] and
    {!Domain.recommended_domain_count}.

    With [one_domain] and [n] more than one, [run] sets [PARALLEL] to [1]
    unless it is set, so that each worker compiles on one domain. The workers
    and the processes they start inherit it. On Windows, where windtrap runs
    every test in the calling process, [PARALLEL] keeps its value.

    When the command line holds [-j], [--jobs], [-s], [--stream] or
    [--in-process], or [WINDTRAP_JOBS] or [WINDTRAP_STREAM] is set and not
    empty, [run] is [Windtrap.run suite tests], and [PARALLEL] keeps its
    value. *)
