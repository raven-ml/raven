(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Runners: the programs that run a notebook's cells.

    A runner is a bytecode executable that links the OCaml toplevel, this
    library and the libraries its cells may use, [quill] among them ({!Quill}).
    quill starts a fresh one for each run, in the notebook's directory with an
    empty standard input, and sends it the cells one by one over the wire of
    {!Quill_protocol}, each with the values of the inputs a reader set
    ({!Quill.Input}). Cells type against interfaces embedded in the runner,
    which its build generates with {!interfaces}, so a cell sees exactly the
    code linked with it, each library as its installed toplevel shows it: the
    library's private modules are unbound, and a type of its interface defined
    as one of theirs is abstract, so answers print its values as [<abstr>]. This
    holds for the libraries the runner offers and for those it links only
    because an offered one requires them.

    When quill is done with a runner it closes the channel, and the runner exits
    0, which runs the [at_exit] functions its cells registered. quill kills a
    runner that has not exited 2 seconds later, such as one whose cell or
    [at_exit] function runs on. quill told to stop, by a signal, kills its
    runner at once. Ending the runner frees everything the cells made.

    A runner's program calls {!init}, then {!serve}. A library [LIB.top] linked
    into it installs its toplevel printers, observers and waits while it
    initializes, as it does when a toplevel loads it, so a runner that links one
    links this library and calls {!init} from a library linked before it: the
    toplevel and its directives are then ready when [LIB.top] initializes.

    The program of a runner that offers the libraries [cmarkit] and [nx], and
    links neither's [.top] library, with [Nx.pp] as a printer, is:
    {[
    let () =
      Quill_runner.init ~interfaces:Embedded.v ~libraries:[ "cmarkit"; "nx" ]
        ~printers:[ "Nx.pp" ];
      Quill_runner.serve ()
    ]}

    A runner that links [LIB.top] libraries is built most simply on
    [quill.runner.boot], whose library calls {!init} as it initializes, with
    interfaces and libraries read from C data the runner links
    ({!interfaces_c}). Its program is [let () = Quill_runner.serve ()], and its
    libraries are [quill.runner.boot] first, then this library, the offered
    libraries and their [.top] libraries. dune links the executable's libraries
    in that order, and so [quill.runner.boot], which no [LIB.top] requires,
    initializes before every one. That order is dune's behaviour, not a rule it
    states: {!serve} refuses a runner whose [LIB.top] initialized before
    {!init}, so a runner linked in another order fails before any cell runs. The
    runners [quill run] builds for a declaration are built this way.

    {b Locations.} A cell compiles as the file its request names, such as
    [nb.md, cell 3], with lines counted from the cell's first. Values that hold
    a location, [__FILE__], [__LINE__], [__LOC__] and the location in
    [Assert_failure], name the cell and its line within the cell, so they do not
    change when text above the cell moves. quill gives the notebook's lines to
    every location in a cell's output written as compiler messages write them,
    [File "nb.md, cell 3", line 2]: compiler messages, and also printed
    [__LOC__] text, while the [__LOC__] value still names the cell.

    {b Stop.} A SIGINT stops the running cell ({!Quill_protocol}). The runner
    calls [Quill_runner__Stop.check] where each phrase's code starts, so that a
    Stop that lands while a phrase is typed raises there. A cell that defines a
    module [Quill_runner__Stop] switches that check off for the phrases after
    it.

    {b Live sessions.} The runner keeps a checkpoint after every cell, so that a
    change to a cell runs only the cells from it down, from a state equal to a
    fresh run's ({!Quill_protocol.Restore}). To tell whether a value changed in
    place, it hashes what toplevel names reach, following their types, and a
    module's values by the types of its signature. For an abstract type whose
    values it cannot read, it takes an {e observer}, as the toplevel takes
    printers for the answers: a function [t -> int] whose result changes exactly
    when the state of the value that results depend on changes. Where a value
    carries no type, below an abstract type without an observer or in a
    closure's environment, the runner reads its representation, and observes
    there the values a type's {e instances} list, a function [unit -> t list]
    that lists values of [t], such as the devices of tensors. Without them, a
    value reaching unreadable state, such as C memory or a weak array, counts as
    changed whenever the runner goes back to an earlier checkpoint. An appended
    cell can use such a value directly unless a previous rewind may have left it
    changed.

    The state equals a fresh run's when only cells change it. A thread a cell
    started that runs on after the cell can write values between cells, which a
    restore may not see: the runner does not detect such threads. While a domain
    a cell spawned runs, the runner cannot read values, and a change that needs
    an earlier checkpoint starts a fresh runner.

    A restore never resets a library's globals, such as a counter or a cache. An
    output that shows one, such as a printer that numbers the objects made so
    far, can differ from a fresh run's after a restore: the fix belongs in the
    printer, which prints a value from the value alone.

    Code that runs work in the background gives a {e wait}, a function
    [unit -> unit] that returns once that work is done and raises its failures,
    each at one call. Every cell ends by calling each wait until it returns, so
    that every failure of the work a cell started belongs to that cell and none
    raises in the next. Once Stop has reached the cell, a wait that raises is
    not called again, and its later failures can raise in a later cell. The cell
    fails with each exception its waits raised, reported in order after the
    failure of its phrase, if one failed. A wait that never returns blocks its
    cell, Stop included.

    Answers name the weak type variables the compiler named [_weak1], [_weak2],
    … in the order the runner first prints them, so a restored session names
    them as a fresh run does. Error messages and [#show] name them as the
    compiler does, from a counter a restore cannot roll back: there the numbers
    can differ from a fresh run's.

    A path through a wrapped library's alias module, [Lib__.M…] or [Lib__M…], is
    written [Lib.M…] when [Lib.M], looked up from the cell, is an alias of that
    module. This holds for every type, value, constructor, field, exception,
    extension and module the compiler prints: answers, [#show], exceptions'
    reports, and the types and paths in errors and warnings. Text made as a
    string stays, such as an installed printer's output or that of a printer
    registered with [Printexc.register_printer]. A private module has no such
    alias, and a cell's own [Lib] shadows the library's, so their paths stay.
    The lookup reads the session's environment, which a restore brings back, so
    a restored session names paths as a fresh run does.

    {b Directives.} The runner's toplevel has three directives besides the
    standard ones, which a cell or a [LIB.top] calls as it calls
    [#install_printer]:
    - [#install_observer M.f] makes [f] the observer of [t], for
      [f : ('a, …) t -> int] with [t] abstract and polymorphic in its
      parameters, none weak, since the walk gives [f] every value of [t] it
      meets. A type has one observer.
    - [#install_instances M.f] makes [f] list instances of [t], for
      [f : unit -> … t list] with [t] a type that has an observer. Each time it
      reads values, at each checkpoint and at each restore point it tries, the
      runner calls [f] first. [f] must change nothing a cell reads, since a
      fresh run does not call it there. The runner observes each block [f]
      returns, by identity, wherever it meets it, typed or not; an immediate
      value has no identity and is never an instance. A value [f] leaves out is
      read by representation, and so is every value of an [f] that raises, which
      lists nothing. A type can have several.
    - [#install_wait M.f] makes [f] a wait, for [f] of a type that
      [unit -> unit] is an instance of.

    Installing a value again does nothing. A directive given a value of another
    type, or naming nothing, fails the cell that runs it; one a [LIB.top] runs
    stops the runner before any cell runs. A restore puts back the observers,
    instances and waits of its checkpoint, and every cell reads what the waits
    read. In other toplevels the directives are absent, so a [LIB.top] calls
    them through [Toploop.get_directive] when it finds them, as [nx.top] does:
    {[
    let () =
      match Toploop.get_directive "install_wait" with
      | Some (Directive_ident install) -> install wait_lid
      | _ -> ()
    ]}
    where [wait_lid] is the [Longident.t] of the wait. *)

(** {1:serving Serving cells} *)

val started : unit -> bool
(** [started ()] is [true] when quill started this process as a runner: its
    arguments are {!Quill_protocol.child_argument}, a directory and the path of
    the capture. *)

val init :
  interfaces:string -> libraries:string list -> printers:string list -> unit
(** [init ~interfaces ~libraries ~printers] sets up the toplevel when {!started}
    holds or the runner links a [LIB.top], and, when {!started} holds, prepares
    this process to serve cells: it moves to the directory of the command line
    and takes the channel to quill off the standard descriptors, which then read
    nothing and write to standard error. [interfaces] is the value [v] of the
    module {!interfaces} generated for the runner, [libraries] the findlib names
    of the libraries it offers, which a cell's [#require] may name, [printers]
    the values installed as toplevel printers, as [#install_printer] does, each
    named by its path. {!serve} reads these values and those the directives
    installed, once every library linked into the runner has initialized, and
    reports to quill each that does not install. When [interfaces] was generated
    with [tops], it also reports a [LIB.top] that initialized before [init]: its
    directives may have found none.

    Raises [Invalid_argument] if called twice. *)

val serve : unit -> 'a
(** [serve ()] tells quill the runner is ready, with the libraries it offers,
    then answers each request quill sends until quill closes the channel, and
    exits 0. A runner that cannot run cells says why and exits 1. When
    {!started} does not hold, it says how to use the runner and exits 2.

    Raises [Invalid_argument] if {!started} holds and {!init} was not called. *)

(** {1:building Building a runner} *)

val interfaces :
  ?tops:string ->
  exe:string ->
  object_file:string ->
  root:string ->
  unit ->
  (string, string) result
(** [interfaces ?tops ~exe ~object_file ~root ()] is the text of the module
    whose value [v] a runner passes to {!init}. [exe] is a bytecode executable
    linked with [-linkall] against exactly the libraries the runner offers, and
    against [quill], which every runner offers: [Error] says when [exe] does not
    link it.

    [object_file] names the [.cmt] of a module compiled against those libraries
    and the [LIB.top] libraries the runner links, or its sibling object file.
    [root] is the directory from which to resolve relative paths in the [.cmt],
    the root of the dune workspace that builds it.

    In dune, pass [%{cmt:module_name}] to depend on the [.cmt]. It records the
    absolute path of the standard library. To keep builds sharing a cache from
    reading another compiler's path, include it in the module's [ocamlc_flags]
    with
    [-set-runtime-default
     standard_library_default=%{ocaml-config:standard_library}]. A rule that
    reads installed libraries must also depend on {!interfaces_deps}.

    [tops] is a bytecode executable linked with [-linkall] against this library,
    the offered libraries and the [LIB.top] libraries. The interfaces it imports
    that [exe] does not, and that the program calling [interfaces] does not
    link, are embedded too, so that the scripts a [LIB.top] runs as it
    initializes type, and cells do not see the toplevel's own modules unless the
    runner offers them. The calling program links this library with [-linkall]
    and nothing a [LIB.top] adds, as [quill-interfaces] does: its units are the
    toplevel's, which a [LIB.top] links against without requiring them. [Error]
    says when the calling program was linked without [-linkall].

    Each interface is taken from the first [.cmi] of its name in that load path,
    and only when its digest is the one the executables record; [Error] names
    the file whose digest differs. A unit whose library installs no [.cmi] is
    left out, as no toplevel could name it, and so are the modules compiled
    beside [object_file], the build's own, and a library's private modules. dune
    builds a library with private modules into a [byte] directory, which holds
    every interface, and copies the public ones to its sibling [public_cmi],
    which is searched first; it installs the private ones in the library's
    [.private]. A unit first found in such a [byte] directory or in a [.private]
    one is private, whether the load path names it visible ([-I]) or hidden
    ([-H]). The absolute directories of the load path are embedded too, so that
    a [LIB.top] finds the toplevel scripts it loads. *)

val interfaces_c :
  ?tops:string ->
  libraries:string list ->
  exe:string ->
  object_file:string ->
  root:string ->
  unit ->
  (string, string) result
(** [interfaces_c ?tops ~libraries ~exe ~object_file ~root ()] is the text of a
    C file that a runner built on [quill.runner.boot] links as a foreign stub.
    It defines one array, the marshalled pair of the value {!interfaces} gives
    the same arguments and the findlib names [libraries] the runner offers, and
    the primitive [quill_runner_boot_data] that returns it as a string. It holds
    no other code and declares nothing another library refers to.
    [quill.runner.boot] passes the pair to {!init}, with no printers. *)

val interfaces_deps : object_file:string -> root:string -> unit -> string
(** [interfaces_deps ~object_file ~root ()] is the text of a dune dependency
    specification: a glob of the [.cmi] files in each installed directory of the
    load path that {!interfaces} reads for the same [object_file] and [root],
    each directory the [.cmt] records as absolute. A rule of {!interfaces} or
    {!interfaces_c} that reads installed libraries must also depend on it,
    written to a file [F] and given as [(deps (include F))]: the executables the
    rule depends on change with every interface they import, but not when an
    installed library's [.cmi] comes after its archive, and without it the
    runner goes on lacking that interface. The build's own directories, which
    the [.cmt] records relative to [root], are left out whatever [root] is: dune
    writes their interfaces before it links the executables. *)

(**/**)

val before_phrase : (unit -> unit) ref
(** [!before_phrase ()] runs before each phrase of a cell is typed, once the
    runner checked for a Stop, so that a test holds the runner there. *)

(**/**)
