(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Compilation targets, devices, integer and list utilities, terminal text, the
    disk cache and programs. *)

(** {1:targets Compilation targets} *)

(** Compilation targets.

    A target selects, for one device, the renderer that generates its code, the
    architecture to generate for, the interface and device indices to open it
    with, and the device's properties. Empty fields are unspecified. *)
module Target : sig
  type t = {
    device : string;  (** The device, e.g. ["AMD"]. *)
    renderer : string;  (** The renderer, e.g. ["HIP"]. *)
    arch : string;  (** The architecture, e.g. ["gfx1100"]. *)
    interface : string;  (** The interface opening the device. *)
    indices : string;  (** The indices of the devices to open. *)
    props : string;
        (** The device's properties, [KEY=VALUE] pairs separated by [,], e.g.
            ["xccs=2,se=4"]. Compilation reads none, but targets that differ in
            them compile apart ({!key}). *)
  }
  (** The type for targets. *)

  val empty : t
  (** [empty] is the target that specifies nothing: every field is empty. *)

  val of_string : string -> (t, string) result
  (** [of_string s] reads [s], written
      [[INTERFACE[:INDICES]+]DEVICE[:RENDERER[:ARCH[:PROPS]]]]. [DEVICE] and
      [RENDERER] are uppercased; the other fields are kept as written. It is an
      error if [s] has more than one [+], naming [s], or if the part after the
      [+] has more than three [:], naming that part. *)

  val pp : Format.formatter -> t -> unit
  (** [pp] formats a target in the text {!of_string} reads, without trailing
      separators, so two targets can format alike: those read from [a:b:+X]
      and from [a:b+X] both format as [a:b+X], and reading it back gives the
      second. *)

  val key : t -> string
  (** [key t] is a text of [t]'s fields, different for different targets, for
      the keys of what is compiled for a target. *)
end

(** {1:devices Devices} *)

val is_disk_device : string -> bool
(** [is_disk_device d] is [true] iff the device named [d] is a disk: its name,
    up to its first [:], is [DISK] in any case. *)

(** {1:lists Integers and lists}

    A result that [int] cannot hold, as [floordiv min_int (-1)], is unspecified.
*)

val prod : int list -> int
(** [prod l] is the product of the elements of [l], [1] if [l] is empty. *)

val dedup : (module Hashtbl.HashedType with type t = 'a) -> 'a list -> 'a list
(** [dedup (module H) l] is [l] with each element kept only at its first
    occurrence, elements being compared with [H.equal]. *)

val group_by :
  ('a -> 'key) -> ('key -> 'key -> bool) -> 'a list -> ('key * 'a list) list
(** [group_by key equal l] is the elements of [l] by their [key], keys compared
    with [equal]: each key once, in the order of its first element, with its
    elements in order. It compares each element's key with the keys
    before it. *)

val argsort : int list -> int list
(** [argsort l] is the positions of the elements of [l], ordered by increasing
    element; equal elements keep their order. On a permutation it is the inverse
    permutation. *)

val all_same : ('a -> 'a -> bool) -> 'a list -> bool
(** [all_same equal l] is [true] iff every element of [l] is [equal] to the
    first. It is [true] on [[]]. *)

val get_single_element : 'a list -> 'a
(** [get_single_element l] is the element of [l].

    Raises [Invalid_argument] if [l] does not have exactly one element. *)

val ceildiv : int -> int -> int
(** [ceildiv num amt] is [num / amt] rounded up.

    Raises [Division_by_zero] if [amt] is [0]. *)

val round_up : int -> int -> int
(** [round_up num amt] is the smallest multiple of [amt] greater than or equal
    to [num], for positive [amt].

    Raises [Division_by_zero] if [amt] is [0]. *)

val floordiv : int -> int -> int
(** [floordiv x y] is [x / y] rounded down, and [0] if [y] is [0]. *)

val floormod : int -> int -> int
(** [floormod x y] is [x - floordiv x y * y]: the remainder of the division
    rounded down, with the sign of [y]. It is [x] if [y] is [0]. *)

val lo32 : int -> int
(** [lo32 x] is the low 32 bits of [x]. *)

val hi32 : int -> int
(** [hi32 x] is [x] shifted right by 32 bits, keeping its sign. *)

val data64 : int -> int * int
(** [data64 x] is [(hi32 x, lo32 x)]. *)

val data64_le : int -> int * int
(** [data64_le x] is [(lo32 x, hi32 x)]. *)

(** {1:text Terminal text} *)

(** The type for the colors of terminal text. *)
type color =
  | Black
  | Red
  | Green
  | Yellow
  | Blue
  | Magenta
  | Cyan
  | White
  | Bright_black
  | Bright_red
  | Bright_green
  | Bright_yellow
  | Bright_blue
  | Bright_magenta
  | Bright_cyan
  | Bright_white
  | Rgb of int * int * int
      (** Red, green and blue, each from 0 to 255; others are unspecified. *)

val colored : ?background:bool -> color -> string -> string
(** [colored c s] is [s] wrapped in the ANSI escape sequences that paint it, or
    its background if [background] is [true], in [c]: a 24-bit color for
    {!Rgb}. It is [s] itself when {!Setting.no_color} is set. [background]
    defaults to [false]. *)

val time_to_str : ?w:int -> float -> string
(** [time_to_str ~w t] is the duration of [t] seconds right-aligned in [w]
    columns with two decimals, followed by a two-column unit: [s ] above 10
    seconds, [ms] above 10 milliseconds, and [us] otherwise. [w] defaults to
    [8]. *)

val size_to_str : int -> string
(** [size_to_str s] is the size of [s] bytes, with two decimals in the largest
    of [GB], [MB] and [KB] it reaches (powers of 1024), or as [s B] below a
    kilobyte. *)

val ansistrip : string -> string
(** [ansistrip s] is [s] without its ANSI escape sequences that erase a line or
    set graphic attributes. The latter run from the escape character and an
    opening bracket to the first ['m'] on the same line. *)

val ansilen : string -> int
(** [ansilen s] is the number of characters of [ansistrip s], counting UTF-8
    encoded characters once. *)

val ansipad : string -> int -> string
(** [ansipad s w] is [s] followed by the spaces that bring its {!ansilen} to
    [w], none if it has that length already. *)

val strip_parens : string -> string
(** [strip_parens s] is [s] without its first and last characters if they are
    parentheses enclosing the whole of [s], and [s] otherwise. *)

val pluralize : string -> int -> string
(** [pluralize st cnt] is [cnt] followed by [st], with an [s] unless [cnt] is
    [1]. *)

val to_function_name : string -> string
(** [to_function_name s] is [ansistrip s] with each character other than an
    ASCII letter, digit or underscore replaced by its Unicode code point in
    uppercase hexadecimal, at least two digits. The result is a valid C
    identifier unless empty or starting with a digit. *)

(** {1:cache Disk cache} *)

val cache_dir : string
(** [cache_dir] is the directory of the files tolk caches: [tolk] in
    [XDG_CACHE_HOME] if that variable is set, and otherwise in
    [~/Library/Caches] on macOS and [~/.cache] elsewhere. [~] is the home
    directory: on Windows [USERPROFILE], or else [HOMEPATH] after [HOMEDRIVE] if
    that is set; elsewhere [HOME], or else the user's home in the password
    database. Without a home it stays [~]. Paths are joined with the system's
    separator. *)

(** {2:trust Files no other user wrote}

    A file this process reads as its own data, a program to run or a cache
    entry, is trusted only where no other user could have written it. Windows
    has no owners or modes here, and takes every file and directory as this
    user's. Owners are as this process sees them: in a user namespace that
    does not map the system's root, root's files show as the overflow user's,
    the owner it shows for every user it does not map. *)

val safe_dir : string -> bool
(** [safe_dir dir] is [true] iff [dir], as it stands when checked, is a
    directory of this user's or the system's (root's) that no other user can
    write, or whose sticky bit keeps each of its files to its owner, as
    [/tmp]'s. In a user namespace that does not map the system's root, root's
    directories are another user's and are not safe. The check follows links
    and reads none of [dir]'s parents: a user who can write a parent can put
    another directory at [dir] after the check, so what is then opened there
    is checked as it is opened ({!open_owned}). *)

val open_owned : string -> Unix.file_descr option
(** [open_owned path] is the file [path] opened for reading if it is a
    regular file reached through no link, this user's, that no other user
    can write, and [None] if it is not: its last component is a link, or the
    file opened is another's, writable by another user, or not regular, as a
    planted pipe, which opens without waiting for a writer. Each check is of
    the file opened, whatever another process renames to [path] meanwhile.
    The caller closes the descriptor. On Windows, the file is opened shared
    for deletion.

    Raises [Unix.Unix_error] if [path] cannot be opened, as one that does not
    exist. *)

val cachedb : string
(** [cachedb] is the directory of the {!Diskcache}, from the variable [CACHEDB].
    Defaults to [cache] in {!cache_dir}, made absolute against the current
    directory when {!cache_dir} is relative. The cache's files lie at most 101
    characters beneath it: on Windows, where a path holds at most 259, under a
    [cachedb] whose full path is longer than 158, puts after a clear fail
    ({!Diskcache.put}) and gets miss. *)

(** Persistent key-value tables.

    A table maps strings to strings across runs and processes. Entries are
    written atomically, so a reader sees a complete entry or none, and the last
    writer of a key wins. An entry holds the digest of its table, version,
    generation (each {!Diskcache.clear} starts one), key and value, so one
    damaged on disk, cut short or with a byte changed, does not read as
    another value. Tables are versioned with the library: entries written by
    a library whose cached data meant something else are not seen.
    Tables and keys are any strings; entries stay within {!cachedb} whatever
    they hold: a put, a trim or a clear writes or removes nothing through a
    link it finds where a table's directory would be. The cache is
    disabled while {!Setting.cachelevel} is not positive.

    An entry is read only from a file of this user's that no other user can
    write, reached through no link ({!open_owned}), and only as the table,
    version and generation it was written for and the key it binds. So in a
    cache other users can write, each user reads only values they wrote, each
    for its own table and key since the last clear, wherever another moves
    the files. Such another user can still remove or move them, or put back
    an older value this user wrote for the same key, which then reads in
    place of the last writer's; and can swap a link in for a table's
    directory between the check and a write, which then lands where the
    link points. Any other entry reads as none, and a put replaces it. A put
    writes its entry as a new file, made only where no file or link stands
    and readable by this user alone, then renames it into place.

    The files of the cache hold at most {!Setting.cachesize} bytes, or any
    number while it is [0]. A put that would take them past it first removes
    entries of every table and version, the least recently used first, until
    they would hold four fifths of it with the new entry. It removes them before
    it writes, so that its write finds their space even on a full disk. An entry
    is used when it is put or read, at the time its file takes then, so two uses
    within one tick of the file system's clock are unordered. Removing walks
    every entry, so it leaves a fifth of the bound for the puts that follow. It
    also removes the writes in progress last written an hour or more before: a
    process killed while writing leaves one, which goes uncounted until then. A
    put of an entry that alone would take the files past the bound writes
    nothing. An entry that cannot be removed, as on Windows while another
    process has it open, stays for a later removal.

    The puts of all processes count together, in the file
    [f7bd60b75b29d79b660a2859395c1a24_size] of {!cachedb}, named like a table by
    the digest of [size]. A put that lands while another process removes entries
    goes uncounted until the next removal, and the files may hold more than the
    bound until then. *)
module Diskcache : sig
  val get : table:string -> string -> string option
  (** [get ~table key] is the value of [key] in [table], if any. It is [None]
      while the cache is disabled.

      Raises [Failure] if the entry exists but is malformed or damaged. *)

  val put : table:string -> string -> string -> unit
  (** [put ~table key value] binds [key] to [value] in [table]. It does nothing
      while the cache is disabled.

      Raises [Sys_error] if the entry cannot be written, and [Invalid_argument]
      if {!Setting.cachesize} is negative. *)

  val clear : unit -> unit
  (** [clear ()] removes every entry of every table, of every version, and the
      writes in progress last written an hour or more before. An entry that
      cannot be removed, as on Windows while another process has it open,
      stays. The directories of the tables stay, so that a put meanwhile finds
      its table's, and so do the files under {!cachedb} that the cache did not
      write.

      A put or a get that runs during a clear, on any domain or in any process,
      comes wholly before or after it: calls behave as if made one at a time in
      some order. It holds unless the clear cannot write in {!cachedb}, and on
      a file system that shows every process the others' changes as they make
      them, as a local one does. *)
end

(** {1:exec Programs} *)

val system : ?input:string -> string -> string list -> string
(** [system prog args] runs [prog] with one argument per element of [args],
    including empty strings and strings with spaces. It returns standard output
    and standard error together, stripped of leading and trailing ASCII white
    space (tab, line feed, vertical tab, form feed, carriage return, space).
    With [~input], the program reads [input] on standard input. Otherwise it
    inherits the caller's standard input.

    With {!Setting.debug} at least 1, [system] prints how many bytes it returned
    and how long the program took.

    Raises [Failure] with the command, reason and output if the program fails to
    start or exits with a status other than [0]. On Windows, if [prog] is a
    [.bat] or [.cmd] script, {!Unix.create_process} may first raise [Failure]
    naming an argument it cannot pass safely. *)

val cpu_objdump : string -> unit
(** [cpu_objdump lib] prints the instructions of the object file whose bytes are
    [lib], as [objdump -d] prints them.

    Raises [Failure] as {!system} if [objdump] fails. *)

val find_llvm_objdump : unit -> string
(** [find_llvm_objdump ()] is the [llvm-objdump] to run: Homebrew's on macOS,
    and elsewhere the first of ROCm's and those named [llvm-objdump-21],
    [llvm-objdump-20] and [llvm-objdump] on [PATH].

    Raises [Failure] if there is none. *)

val amdgpu_disassemble : string -> unit
(** [amdgpu_disassemble lib] prints the instructions of the AMD GPU code object
    whose bytes are [lib], as {!find_llvm_objdump}'s [llvm-objdump -d] prints
    them, without the padding instructions that end it ([s_nop 0] and
    [s_code_end]).

    Raises [Failure] if there is no [llvm-objdump], or as {!system} if it fails.
*)

(**/**)

val run_program :
  ?stdin:string ->
  stdout:string ->
  stderr:string ->
  string ->
  string list ->
  (Unix.process_status option, string) result
(** [run_program ~stdin ~stdout ~stderr prog args] runs the program [prog] with
    the arguments [args], no shell between, and waits for it: [Ok status], or
    [Ok None] if its status is lost, as when [SIGCHLD] is ignored. Its standard
    input is the file [stdin], or the process's without it, and it writes its
    standard output and standard error to the files [stdout] and [stderr],
    emptied first, in order when they are the same file. The files can be
    removed while another process holds them, which on Windows a process started
    meanwhile does. It starts with no signal blocked, whatever the calling
    thread blocks. Outside Windows, the calling thread's signals are held
    while the program starts and after it ends, and handled only while it is
    waited for: a handler's exception there kills the program and waits for
    it to end before the exception goes on. On Windows, which has no signal
    masks, a handler can run while the program starts or once it has ended;
    only one that runs in the wait kills it.

    It is [Error] naming [prog] with the reason if [prog] cannot start. Raises
    [Unix.Unix_error] if a file cannot be opened, or [Failure] for an unsafe
    Windows script argument as in {!system}. *)

(** Tables that make each value once, for every domain. *)
module Memo : sig
  type ('k, 'a) t
  (** The type for tables from keys of type ['k], compared as [(=)] compares
      them, to values of type ['a]. *)

  val create : unit -> ('k, 'a) t
  (** [create ()] is an empty table. *)

  val get : ('k, 'a) t -> 'k -> (unit -> 'a) -> 'a
  (** [get t key make] is the value of [key] in [t], [make ()] if it has none,
      which then becomes its value. A call that finds [key]'s value being made
      by another domain waits for it, so [make] runs once per key. A [make]
      that raises leaves [key] without a value, and the next call makes it. *)

  val try_get : ('k, 'a) t -> 'k -> (unit -> 'a) -> 'a option
  (** [try_get t key make] is [Some (get t key make)], except that it is [None]
      and waits for nothing when another domain is making [key]'s value. *)
end
