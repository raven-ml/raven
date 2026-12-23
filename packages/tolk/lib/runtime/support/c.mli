(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Shared libraries of the system.

    A compiler finds its vendor's library when it is made, and making it fails
    without one. *)

val multiarch : string
(** [multiarch] is the name Linux distributions give the host's machine in
    library directories, as in ["x86_64-linux-gnu"]. *)

val findlib : ?extra_paths:string list -> string -> string list -> string option
(** [findlib ~extra_paths name paths] is the file of the library [name], the
    first of:
    - the file that the variable [NAME_PATH] names, where [NAME] is [name] in
      uppercase with its dashes replaced by underscores, if it is a file;
    - for each of [paths] in order: the path itself if it is absolute, when it
      is a file. Otherwise the library of that name in the first of these
      directories that has it: the directory [NAME_PATH] names, then on Windows
      those of [PATH]; elsewhere those of [LD_LIBRARY_PATH], [/usr/lib64],
      [/usr/lib] and [/usr/local/lib], then on macOS [/opt/homebrew/lib] and the
      framework of that name, system or private, and on Linux
      [/usr/lib/wsl/lib], [/lib], [/lib64] and [/lib/]{!multiarch}; then
      [extra_paths] (default [[]]).

    The library [p] in a directory is, on macOS, the first of [libp.dylib],
    [p.dylib] and [p] (a framework's binary is a symbolic link); elsewhere, a
    file [libp.so] or [libp.so.V], with [V] made of digits and dots, that starts
    as an ELF file does, the first in the order of their names. It is [None] if
    there is none. *)

val identity : string -> string
(** [identity file] names the library [file], as {!findlib} finds it: its path,
    inode, size and time of last modification, the time to a fraction of a
    microsecond; its path alone if the system has no status of it, as of a
    library of macOS's shared cache. A library replaced by a rename, or
    rewritten at another size or time, changes its identity, so that what was
    compiled with it can be told from what another compiles. *)

val llvm_libraries : string -> string list
(** [llvm_libraries file] is the files of LLVM's shared libraries that the
    system loads with the program or library [file], as the program [ldd] states
    them. A distribution can replace them while [file], a compiler, stays. A
    library is LLVM's if its file name holds [llvm], [clang] or [lld], in any
    case: another library so named only makes its replacement count, and one of
    LLVM's under another name is left out, so that its replacement goes unseen.

    It is [[]] for a static program, and also where [ldd] is absent, as on
    macOS, or fails, which a line on standard error then says with
    {!Setting.debug} at least 1. *)
