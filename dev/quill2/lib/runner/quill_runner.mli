(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Runners: the programs that run a notebook's cells.

    A runner is a bytecode executable that links the OCaml toplevel, this
    library and the libraries its cells may use. quill starts a fresh one for
    each run, in the notebook's directory with an empty standard input, and
    sends it the cells one by one over the wire of {!Quill_protocol}. Cells type
    against interfaces embedded in the runner, which its build generates with
    {!interfaces}, so a cell sees exactly the code linked with it. Killing the
    runner frees everything the cells made.

    A runner's program calls {!init}, then {!serve}. A library [LIB.top] linked
    into it installs its toplevel printers while it initializes, as it does when
    a toplevel loads it, so a runner that links one calls {!init} from a library
    linked before it: the toplevel is then ready when [LIB.top] initializes.

    The program of a runner that offers the libraries [cmarkit] and [nx], with
    [Nx.pp] as a printer, is:
    {[
    let () =
      Quill_runner.init ~interfaces:Embedded.v ~libraries:[ "cmarkit"; "nx" ]
        ~printers:[ "Nx.pp" ];
      Quill_runner.serve ()
    ]} *)

(** {1:serving Serving cells} *)

val started : unit -> bool
(** [started ()] is [true] when quill started this process as a runner: its
    arguments are {!Quill_protocol.child_argument} and a directory. *)

val init :
  interfaces:string -> libraries:string list -> printers:string list -> unit
(** [init ~interfaces ~libraries ~printers] prepares this process to serve cells
    when {!started} holds, and does nothing otherwise. It moves to the directory
    of the command line, takes the channel to quill off the standard
    descriptors, which then read nothing and write to standard error, and sets
    up the toplevel. [interfaces] is the value [v] of the module {!interfaces}
    generated for the runner, [libraries] the findlib names of the libraries it
    offers, which a cell's [#require] may name, and [printers] the values
    installed as toplevel printers, as [#install_printer] does. A printer that
    does not install is reported to quill when {!serve} starts.

    Raises [Invalid_argument] if called twice. *)

val serve : unit -> 'a
(** [serve ()] tells quill the runner is ready, with the libraries it offers,
    then runs each cell quill sends until quill closes the channel, and exits 0.
    When {!started} does not hold, it says how to use the runner and exits 2.

    Raises [Invalid_argument] if {!started} holds and {!init} was not called. *)

(** {1:building Building a runner} *)

val interfaces :
  ?tops:string * string ->
  exe:string ->
  object_file:string ->
  root:string ->
  unit ->
  (string, string) result
(** [interfaces ?tops ~exe ~object_file ~root ()] is the text of the module
    whose value [v] a runner passes to {!init}. [exe] is a bytecode executable
    linked with [-linkall] against exactly the libraries the runner offers.
    [object_file] is the object file the compiler wrote, beside its [.cmt], for
    a module compiled against those libraries and the [LIB.top] libraries the
    runner links, and [root] the directory the relative directories of that
    [.cmt]'s load path start from: the root of the dune workspace that builds
    it.

    [tops] is [(full, runner)], two bytecode executables linked with [-linkall]:
    [full] against the offered libraries and the [LIB.top] libraries, [runner]
    against this library alone. The interfaces [full] imports and [runner] does
    not are embedded too, so that the scripts a [LIB.top] runs as it initializes
    type, and cells do not see the toplevel's own modules unless the runner
    offers them.

    Each interface is taken from the first [.cmi] of its name in that load path,
    and only when its digest is the one the executables record; [Error] names
    the file whose digest differs. A unit whose library installs no [.cmi] is
    left out, as no toplevel could name it, and so are the modules compiled
    beside [object_file], the build's own. The absolute directories of the load
    path are embedded too, so that a [LIB.top] finds the toplevel scripts it
    loads. *)
