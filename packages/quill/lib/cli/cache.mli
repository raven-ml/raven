(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The runners quill builds for declarations.

    The runner for a declaration is a dune project quill generates in
    [$XDG_CACHE_HOME/quill/runners/DIGEST/], or under [~/.cache] when
    [XDG_CACHE_HOME] is unset or relative. [DIGEST] covers the declared
    libraries, the project quill generates for them, the version of the compiler
    quill was built with, the directory of its standard library and [OCAMLPATH].
    The project builds the runner on [quill.runner.boot]
    ({!Quill_runner.interfaces_c}) from three executables: [runner_env.bc],
    which links [quill] and the declared libraries except the [.top] ones, so
    that its imports are what cells see; [runner_full.bc], which adds the runner
    library and the [.top] libraries, so that its imports are what the tops add,
    and whose module's [.cmt] holds the load path of every interface; and the
    runner. The runner links the toplevel, the runner library and
    [quill.runner.boot], each declared library, and [LIB.top] for each library
    [LIB] it links, declared or required by one that is, directly or not, as
    [META] files say, when [LIB.top] is installed: a top belongs to its library,
    and applies wherever the library is linked. [LIB.top] installs its printers
    and observers as the runner starts, and one that does not link with the
    runner library fails the build. Cells see the interfaces of [quill], of the
    declared libraries and of what they link, and those of each [LIB.top],
    declared or not, and what it links but the toplevel's own, which the scripts
    it runs as it starts need.

    The first build of a declaration checks it before generating the project:
    each library must be installed, as [dune installed-libraries] lists them,
    and none may be a preprocessor. It then says on standard error which
    declaration it builds, shows dune's progress, and lists each library linked
    with its installed version.

    Every later use runs [dune build] in the project first, so the runner
    follows the installed libraries: dune rebuilds it when one of them changes,
    an interface installed after its archive included, and does nothing
    otherwise. A [LIB.top] installed or removed changes the project, which quill
    then builds anew. A lock beside the project serializes the quills that build
    it at once. A first build that fails or is interrupted leaves neither the
    project nor its lock, and an interrupted one stops dune. *)

val runner :
  check:(unit -> unit) -> rebuild:bool -> string list -> (string, string) result
(** [runner ~check ~rebuild libraries] is the path of the runner built for the
    declaration [libraries], which is not empty. It calls [check ()] while it
    waits for the lock or a build; [check] stops the wait by raising, and the
    exception passes on once dune is stopped. With [rebuild], the project is
    removed first and built as if for the first time. [Error] is a report ready
    to print: dune is not on [PATH], a declared library is not installed, with
    the installed names a typo away, or is a preprocessor, the build failed, or
    the cache cannot be written. A later build's failure includes dune's output,
    which a first build showed as it ran. *)

(**/**)

val tops : string list -> string list
(** [tops libraries] are the [LIB.top] libraries the runner for the declaration
    [libraries] links besides those it names, in the order met. *)

val locks : Unix.file_descr -> string -> bool
(** [locks fd file] is [true] when [fd], open on [file], is still the file at
    that path: neither removed nor replaced since it was opened. *)
