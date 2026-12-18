(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arrays to and from the files of the system's disk.

    {!load} gives a decoder of {!Nx_io} the bytes of a file and its path, and
    {!save} replaces a file with what an encoder of {!Nx_io} writes. This writes
    a vector to an npy file and reads it back:
    {[
    let x = Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |] in
    Nx_io_unix.save "x.npy" (Nx_io.Npy.encode x) |> Result.error_to_failure;
    Nx_io_unix.load "x.npy" Nx_io.Npy.decode
    |> Result.error_to_failure |> Nx.unpack Nx.float32
    ]}

    {b Loading.} A load reads the file through its buffer on the disk
    ({!Rig_disk}), whose pages the host maps, so a load's mapped values are over
    the file's pages. A mapped value keeps its file mapped while it is
    reachable, and reads the file that was opened, so a save to its path leaves
    it its elements.
    {b The file must not change in place while a mapped value from it is
       reachable}, nor while a value of a format's own type that reads it later
    is, such as an {!Nx_io.Tiff.t}. A change may show in the value's elements,
    and a truncation may end the process. A later copy of such a value to a
    device whose memory the host does not address may then raise [Sys_error]
    naming the file, as may one after a save has replaced the file while over 64
    files are open ({!Rig_disk.section-borrows},
    {!Rig_disk.section-descriptors}).

    {b Saving.} A save replaces what its path names with a new file it renames
    over the path. After a crash, the path holds the old file or the whole new
    one, except on a file system with neither a write barrier nor a flush of the
    drive's cache, such as some network file systems on macOS, where the order
    is the file system's own. A save that fails before the rename leaves the
    path as it was and nothing beside it. A refused rename keeps the new file,
    which the [Error] names. On Windows, a file system without POSIX renames,
    such as FAT, refuses it while the old file is open: while a mapped value
    from it is reachable, or a value of a format's own type that reads it later.
    A failed sync of the directory after the rename is [Error] with the new file
    at the path. On POSIX systems the new file has the permissions [0o666] less
    the umask.

    Domains may load one path concurrently. Concurrent saves to one path each
    write a whole file, and the last rename wins. *)

val load :
  string ->
  (name:string -> Rig.Buffer.t -> ('a, string) result) ->
  ('a, string) result
(** [load path f] is [f ~name:path b], [b] the bytes of the regular file [path]
    on the disk, as long as the file was when opened ({!Rig_disk.of_file}). A
    decoder's errors, and those of the values it returns, then start with
    [path], as in ["w.npy: the file ends inside its header"]. What [f] raises
    passes unchanged.

    It is [Error msg], [msg] starting with [path], if [path] cannot be opened or
    names no regular file, such as a directory or a FIFO. *)

val save : string -> (Nx_io.sink -> unit) -> (unit, string) result
(** [save path f] replaces the file [path] with the bytes [f s] gives the sink
    [s], as the preamble states: written beside [path], synced, renamed over it,
    and its directory synced ({!Rig_disk.replace}). A call of [s] after [save]
    returns raises [Invalid_argument].

    It is [Error msg], [msg] starting with [path], if the new file cannot be
    created, written, synced or renamed, or its directory synced. [path] is then
    as it was, except after a refused rename, which keeps the new file beside it
    and names it in [msg], or a failed sync of the directory, after the rename.
    What [f] raises passes unchanged, leaving [path] as it was and nothing
    beside it. *)

val replace :
  string ->
  (Nx_io.sink -> unit) ->
  (unit, [ `Unchanged of string | `Replaced of string ]) result
(** [replace path f] is {!save}[ path f] with the outcome of the rename on
    error. [Error (`Unchanged msg)] means this call did not replace [path].
    [Error (`Replaced msg)] means it replaced [path] but could not sync the
    directory. In both cases [msg] is the error of {!save}.

    The outcome describes this call alone. A caller coordinating several files
    must exclude concurrent changes. What [f] raises passes unchanged. A signal
    handler that raises as the replacement returns gives no outcome. *)
