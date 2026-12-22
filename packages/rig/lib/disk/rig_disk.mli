(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Files as an io device.

    The {e disk} is this machine's io device whose memory is files ({!device}).
    {!of_file} and {!create_file} each open a file as one allocation over its
    bytes: {!of_file} gives its buffer, and {!create_file} a {!type-file}, whose
    {!val-buffer} it is. The buffer's views ({!Rig.Buffer.view}) are ranges of
    those bytes, at any offset. The disk runs no work and has no timeline. A
    program reaches a file's bytes through {!Rig.Buffer.copy} and
    {!Rig.Buffer.borrow}, which return when done ({!copies}).

    The life of a file's buffer goes like this:
    {ol
    {- {!of_file} opens a file for reading, or {!create_file} makes a new
       one for reading and writing.}
    {- Copies read and write its bytes ({!copies}), and borrows map them into
       memory that the host and devices address ({!borrows}).}
    {- {!barrier} orders the bytes written before later changes to the file
       system, such as a rename.}
    {- Once the buffers of its allocation are collected, the disk's next call
       closes the file's descriptor, and the collector unmaps its pages.}}

    For instance, this writes the buffer [b] to a new file at [path] and orders
    its bytes before every later change to the file system:
    {[
    let save b path =
      match Rig_disk.create_file path (Rig.Buffer.length b) with
      | Error e -> failwith e
      | Ok f ->
          Rig.Buffer.copy ~src:b ~dst:(Rig_disk.buffer f);
          Rig_disk.barrier f
    ]}
    {!replace} replaces a file whole, so that after a crash its path holds the
    old file or the whole new one.

    A copy or barrier whose access to a file fails raises [Sys_error] naming the
    file, and a borrow raises it or is [None] ({!borrows}). Neither loses the
    disk. {!Rig.fail}, {!Rig.lose} and {!Rig.close} do, for the rest of the
    process: uses of its buffers then raise {!Rig.Lost}, as do {!of_file} and
    {!create_file} where they would otherwise be [Ok]. Every function may be
    called from any domain, concurrently with others, and copies of disk buffers
    from several domains run in parallel. In a forked child, inherited buffers
    and new ones read and write their files as in the parent, whatever a parent
    thread was doing at the fork.

    {b References.}
    {ul
    {- {{:https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html}
       POSIX [mmap]}: private mappings, [SIGBUS] past the end of a file,
       and the unspecified effect of a reference to a part of a file that a
       change of its size removed.}
    {- {{:https://pubs.opengroup.org/onlinepubs/9799919799/functions/fsync.html}
       POSIX [fsync]}, and macOS's fsync(2) on [F_BARRIERFSYNC].}} *)

(** {1:disk The disk} *)

val device : Rig.t
(** [device] is this machine's disk, the io device named ["DISK"]
    ({!Rig.open_io}). Its {!Rig.budget} is [max_int] and its {!Rig.arch} is
    [""]. It neither computes nor reaches other devices' memory
    ({!Rig.computes}, {!Rig.reaches}). {!Rig.Buffer.create} of one byte or
    more raises [Invalid_argument] on it, since its buffers are files. *)

(** {1:files Files}

    On POSIX systems, a file {!create_file} makes has the permissions
    [0o666] less the process's umask. On Windows it has those its directory
    gives new files. *)

type file
(** The type for files {!create_file} made, which a program writes and orders
    ({!barrier}). *)

val buffer : file -> Rig.Buffer.t
(** [buffer f] is [f]'s bytes, as a buffer on {!device}. *)

val of_file : string -> (Rig.Buffer.t, string) result
(** [of_file path] is the bytes of the regular file [path], as a buffer on
    {!device} for reading only ({!Rig.Buffer.val-access}), as long as the file
    was when opened. Each call makes an allocation of its own, so two opens of
    one file do not overlap ({!Rig.Buffer.overlaps}).

    The result is [Error why] if [path] holds a NUL byte, cannot be opened
    for reading, or names no regular file, such as a directory or a FIFO.
    [why] starts with [path]. [of_file] never blocks opening a FIFO.

    Raises [Invalid_argument] from a callback inside a lock
    ({!descriptors}). *)

val create_file : string -> int -> (file, string) result
(** [create_file path n] is a new file at [path] of [n] zero bytes, whose
    buffer holds them for reading and writing.
    [create_file] never replaces what [path] names and never follows a link
    at [path].

    The result is [Error why] if [path] holds a NUL byte or names something,
    or if the file cannot be created or sized. [why] starts with [path].

    Raises [Invalid_argument] if [n < 0], or from a callback inside a lock
    ({!descriptors}). A file the call created is removed if the result is
    [Error] or the call raises, except that a system that creates the file
    before it gives the call a descriptor, as FreeBSD does, can leave it at
    [path] when the result is [Error] for too many open files
    ({!descriptors}). *)

(** {1:copies Copies}

    A copy from a disk buffer reads the file and a copy into one writes it,
    with positional reads and writes of the file. The bytes move straight
    into or out of memory the host addresses, and through the host's staging
    memory otherwise ({!Rig.Buffer.copy}). A copy returns once its bytes are
    in the file, where the system may still hold them in memory.

    A copy from a disk buffer reads its boxes' rows, its {e runs}, in one
    read where no two of them write a byte of memory in common, and one
    after the other, in the boxes' order, where some do
    ({!Rig.Buffer.submit_copy}). Each run is a positional read of its
    bytes, so a copy of a file's scattered ranges reads from storage the
    pages that hold them, whether or not the system holds the file in
    memory. The system may read ahead where runs follow one another in the
    file.

    A copy runs on the calling thread, except, outside Windows, a read of
    several runs or of one of more than 2 MiB:
    {ul
    {- The runs of up to 2 MiB are read at once, up to 128 at a time, by the
       calling thread and blocking workers of the host's pool, each reading
       one run at a time ([rig_pool_run_blocking] in [rig_pool.h]). So
       storage that answers a read in a time [W] serves such a copy at most
       [128 / W] reads a second, 128,000 at 1 ms, such as a network file
       system's, and that only where the storage serves 128 reads at once.}
    {- Then each run of more than 2 MiB is cut into segments of 2 MiB that
       the calling thread and blocking workers read in parallel, at most one
       thread a segment. They run on as many threads in all as the host's
       performance cores ({!Rig_pool.performance_cores}), and at most as many
       as a compute job of the calling thread ({!Rig_pool}), since their
       threads mostly copy the system's cached pages, as a CPU kernel copies
       memory.}}
    These reads neither wait for the host's computations, such as CPU
    kernels on another domain, nor make them wait, and their threads share
    the cores with them. Such a read begun while another thread's, or
    another blocking job of the pool, runs reads on the calling thread
    alone, one run after the other, so a program reads the runs it has in
    parallel in one copy. On
    Windows a copy reads its runs one after the other on the calling
    thread, since the disk opens files for synchronous reads, which Windows
    serializes.

    {!barrier} orders the bytes written before it before every later change
    to the file system. After a crash, a change made after {!barrier}
    returns, such as a rename of the file, is seen only with those bytes. A
    crash may lose both, since {!barrier} does not make the bytes durable.

    Where the file system offers no barrier and no flush of the drive's cache to
    its medium, such as some network file systems on macOS, {!barrier} is the
    system's [fsync] and the ordering is the file system's own. {!barrier}
    returns immediately on an empty file, since nothing writes it.

    A copy also raises [Sys_error] on a read past the end of a file that
    something outside the process cut short. A failed read raises once no
    read of its runs still writes memory, having begun none after the
    failure. The bytes a failed copy was to write, in the file or in memory,
    are then unspecified, and nothing else changes. *)

val barrier : file -> unit
(** [barrier f] returns once the bytes written to [f] before it, by copies or
    through a borrow, are ordered before every later change to the file
    system ({!copies}). It first waits for the device work that writes [f]'s
    buffer through a borrow ({!Rig.Buffer.wait}). A barrier on a file
    {!create_file} made and nothing wrote returns without ordering the file's
    creation or size.

    The disk orders a file's bytes by syncing the file, which asks the system
    to store the bytes written to it. It syncs a file at a barrier, and before
    it closes the descriptor of a file copies wrote since its last sync
    ({!descriptors}). Once the system reports that it could not store bytes
    already written to the file, the file's next barrier raises [Sys_error],
    and so does every later one. The system reports such a failure once, and
    the bytes it could not store may be lost.

    Raises [Invalid_argument] from a callback inside a lock ({!descriptors}).
    Raises [Sys_error] for a failure to store the file's bytes, as above, or if
    the file cannot be reopened ({!descriptors}), and {!Rig.Lost} if work it
    waits for is on a lost device, or if the disk is lost and [f] holds a byte
    or more. *)

(** {1:replacing Replacing a file} *)

val replace : ?perm:int -> string -> (Unix.file_descr -> 'a) -> 'a
(** [replace path f] makes [path] name a new file holding what [f fd] writes to
    [fd], and is [f]'s result. After a crash, [path] names the file it named
    before or the whole new file, never a part of it. Once [replace] returns,
    later changes to the file system holding [path] are ordered after it, where
    [path]'s directory can be opened and synced: a crash that keeps such a
    change keeps the new file. Where the directory cannot be, and on Windows,
    which syncs no directory, the file system alone orders the rename. A crash
    may still lose the replacement itself, as it may lose the bytes a {!barrier}
    ordered.

    The new file is created beside [path], in its directory, under a name no
    file had, so it is never a link or another process's file. Its name is
    [path]'s base name, then a dot, six hexadecimal digits and [.tmp], 11 bytes
    longer: a base name that leaves no room for them fails to be created, with
    [ENAMETOOLONG]. On POSIX systems it has the permissions [perm] (default
    [0o666]) less the process's umask, whatever the file it replaces had, from
    its creation on. On Windows a [perm] without the owner's write bit makes it
    read-only.

    [f] writes through [fd] alone. It may seek, must flush any channel it makes
    over [fd], and must close neither. [f] runs with the caller's signal mask
    and none of rig's locks, so a signal's handler runs while [f] runs, and [f]
    may call rig. Once [f] returns, [replace] orders the file's bytes as
    {!barrier} does, closes [fd], renames the file over [path] and syncs the
    directory, and no signal's handler runs between these steps. On POSIX
    systems signals are blocked from [f]'s return until [replace] returns, and a
    signal that comes meanwhile has its handler run as [replace] returns.
    Windows blocks no signal: a handler may run before the retry of a refused
    rename (below), and an exception it raises removes the new file and leaves
    [path] as it was.

    The rename replaces what [path] names, a link included, never a link's
    target. Readers of the old file keep reading it. On Windows that holds where
    the file system renames with POSIX semantics, as NTFS does on Windows 10 and
    later, for readers whose opens share deletion, as rig's do and
    [Unix.openfile]'s with [O_SHARE_DELETE]. Windows refuses the rename while
    the old file is open on another file system, or open without sharing
    deletion, as [open_in] opens; [replace] then closes the files of collected
    disk buffers ({!descriptors}) and tries once more. A Windows rename holds
    the file it renames open for deletion until it ends, so an open of [path]
    without sharing deletion fails, with [EACCES], if it comes in the instant
    between [path] naming the new file and the rename's end. Concurrent replaces
    of one path each write a whole file, and the last rename wins.

    If [f] raises, an asynchronous exception included, the new file is removed,
    [path] is as it was, and the exception passes unchanged. The other failures
    raise [Unix.Unix_error (e, call, arg)]:
    - [call] ["open"], ["fsync"] or ["close"], [arg] the new file's name: it
      could not be created, synced or closed. The new file is removed, and
      [path] is as it was.
    - [call] ["rename"], [arg] the new file's name: the rename was refused. The
      new file is kept beside [path], with all of [f]'s bytes, for the caller to
      remove or keep, and [path] is as it was. An [f] that itself renames and
      fails raises the same.
    - [call] ["fsync"], [arg] [path]'s directory: its sync failed, with the new
      file at [path].

    Raises [Invalid_argument] if called from a callback inside a lock
    ({!descriptors}), checked as it starts, having changed nothing. *)

val try_replace :
  ?perm:int ->
  string ->
  (Unix.file_descr -> 'a) ->
  ( 'a,
    [ `File of Unix.error * string * string
    | `Rename of Unix.error * string
    | `Directory of Unix.error * string ] )
  result
(** [try_replace path f] is [Ok v] when {!replace}[ path f] returns [v]. It
    reports the file system's errors separately from what [f] or a signal
    handler raises, which passes unchanged.

    - [Error (`File (e, call, file))] gives the arguments of the
      [Unix.Unix_error] creating, syncing or closing the new file. [path] is
      unchanged.
    - [Error (`Rename (e, file))] leaves [path] unchanged and keeps the new file
      at [file].
    - [Error (`Directory (e, dir))] leaves the new file at [path]. The sync of
      its directory [dir] failed. *)

(** {1:borrows Borrows}

    A borrow of a disk buffer on the host, or on a device that addresses the
    host's memory, is the file's pages ({!Rig.Buffer.borrow}). The disk maps
    the whole file into host memory at the first such borrow of its
    allocation, and keeps the mapping while the allocation lives. For a
    device other than the host, the disk asks the system to read the
    borrowed bytes ahead. A borrow is the faster read of a file the system
    holds in memory, since it reads only the pages a program touches.

    The pages of a file {!create_file} made are the file, so copies see
    writes through a borrow, and a borrow sees the copies' writes. A file
    {!of_file} opened admits only reads ({!Rig.Buffer.val-access}).

    Nothing outside the process may change a file while its pages are
    borrowed. What a read of a page that a truncation cut off does is
    unspecified. On Linux it ends the process ([SIGBUS]). On macOS it ends
    the process for a file {!create_file} made. For a file {!of_file} opened,
    on APFS and HFS+ it reads the bytes the page held; on another file system
    it may end the process.
    Windows refuses to truncate a file whose pages are mapped, and to delete
    it or rename another over it without POSIX semantics, until the mapping's
    allocation is collected. Another change may
    show through the pages of a file {!of_file} opened that the process has
    not written.

    A borrow raises [Sys_error] naming the file if the disk cannot map it for
    the moment, such as when the file cannot be reopened ({!descriptors}),
    and a later borrow tries again. It is [None], for that borrow and every
    later one of the same allocation, if the file system can never map the
    file. A device's driver may also refuse some files' pages
    ({!Rig_edge.Io.pages}).

    {1:descriptors Descriptors}

    A buffer names the file it opened, whatever its path names later. If
    anything but the file's buffers changes the file, or moves it from its
    path, while the process holds them, later copies read the change or raise
    [Sys_error] naming the file. A copy never reads or writes another file's
    bytes.

    The disk keeps at most 64 descriptors open, more only while copies or
    barriers use them. It reopens a file by its path when it needs it again,
    once the system confirms that the path still names it: by its file handle
    on Linux, its inode and birth time on macOS's APFS and HFS+, and its file
    ID on Windows. Before it closes the descriptor of a file copies wrote since
    its last sync, it syncs the file ({!barrier}).

    A file whose system gives no such identity keeps its descriptor until its
    buffers are collected, beyond the 64. Such are the files of a Linux file
    system without file handles, of FAT, exFAT or a network file system on
    macOS, and of any other operating system. Holding many of them, or dropping
    many before the collector reclaims their buffers, can exhaust the process's
    descriptors, and then {!of_file} and {!create_file} return [Error] for too
    many open files.

    The disk holds a lock while it opens or closes a descriptor, and a lock of
    the file's while a barrier syncs it, and counts both among its thread's
    locks. {!of_file}, {!create_file}, {!barrier} and {!replace}, called from a
    callback inside a lock ({!Rig.section-domains}), raise [Invalid_argument],
    having changed nothing, and so does a copy or a borrow of a disk buffer. A
    buffer collected meanwhile closes its file's descriptor at a later call. *)

(**/**)

val fault_reads : wait:float -> unit
(** [fault_reads ~wait] makes the first run of a read of runs that begins after
    the call fail with an I/O error without reading, as storage that fails a
    read does, and each other run of that read that began wait until it failed,
    then [wait] seconds, before it reads. So at most one run a thread of the
    read begins before the failure. *)

val restore_reads : unit -> unit
(** [restore_reads ()] undoes {!fault_reads}. A read of runs after the failed
    one reads as without {!fault_reads}. *)
