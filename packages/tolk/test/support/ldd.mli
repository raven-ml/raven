(** Stand-ins for the program [ldd], for the rest of the running test. *)

val states : string list -> unit
(** [states files] makes [ldd] state that any program loads the libraries
    [files]. It skips the test on Windows, as {!fails} does. *)

val fails : string -> unit
(** [fails why] makes [ldd] print [why] on standard error and exit with 1. *)
