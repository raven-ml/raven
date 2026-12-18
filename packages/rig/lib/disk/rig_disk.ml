(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Every function may be called from any domain. The descriptor table is guarded
   by one lock ([locked]). A copy pins its file's descriptor, taking the lock
   only to reopen it (Pins), and moves its bytes outside it, so copies of
   several domains run at once and a pinned descriptor is never closed under a
   transfer.

   Locks nest in one order: a file's sync lock, then the table's lock. Each
   counts among the locks its thread holds ([take]), so a call of rig's or of
   the disk's from a signal handler, finaliser or Gc.Memprof callback inside
   one raises [Invalid_argument] as it starts: rig checks the calls that reach
   [Io], and [of_file], [create_file] and [barrier] check themselves
   ([guarded]).

   The table's lock is held across the system's open and close of a
   descriptor, and a file's sync lock across its sync, which waits for the
   disk: a descriptor half opened, or a sync that two barriers ran at once,
   would lose a failure the file must keep. A call of rig's from a callback
   during one raises. *)

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

type pages =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

(* The stubs raise [Unix.Unix_error] where a system call fails. *)

external open_path : string -> int -> int -> int * int * string
  = "caml_rig_disk_open"

external close : int -> unit = "caml_rig_disk_close"
external remove : string -> bool = "caml_rig_disk_remove"
external sync : int -> unit = "caml_rig_disk_sync"

(* [read_runs fd at dst len] reads the runs of Rig_edge.Io.read: [None], or
   [Some (i, k)] where run [i] found the end of the file after [k] bytes. *)
external read_runs :
  int -> int array -> int array -> int array -> (int * int) option
  = "caml_rig_disk_read_runs"

external pwrite :
  (int[@untagged]) ->
  (int[@untagged]) ->
  (int[@untagged]) ->
  (int[@untagged]) ->
  (int[@untagged]) = "caml_rig_disk_write_byte" "caml_rig_disk_write"

external descr : int -> Unix.file_descr = "caml_rig_disk_descr"

external advise : int -> pages option -> int -> int -> unit
  = "caml_rig_disk_advise"

external msync : pages -> unit = "caml_rig_disk_msync"
external watch_forks : unit -> unit = "caml_rig_disk_watch_forks" [@@noalloc]
external forks : unit -> int = "caml_rig_disk_forks" [@@noalloc]

(* Locks *)

external reraise : exn -> 'a = "%reraise"

(* A function a caller outside rig makes, and that may take a lock, runs as
   [guarded fn g x y]: inside a lock it raises [Invalid_argument] naming
   [fn], having done nothing, since the call comes from a signal handler,
   finaliser or Gc.Memprof callback inside that lock and would wait for it or
   see its section half done. Otherwise it is [g x y] with the thread's
   signals blocked ([rig_mask] and [rig_unmask] in [rig_edge.h]), which only
   the driver's waits unblock. [g] is a toplevel function, so a call makes
   no closure. *)
let guarded fn g x y =
  if Rig_edge_primitive.holds () <> 0 then
    invalid_arg
      ("Rig_disk." ^ fn
     ^ ": called from a signal handler, finaliser or Gc.Memprof callback \
        inside a lock of the calling thread's");
  Rig_edge_primitive.mask ();
  match g x y with
  | r ->
      Rig_edge_primitive.unmask ();
      r
  | exception e ->
      Rig_edge_primitive.unmask ();
      reraise e

(* [take m] takes [m], counted from before the take, so that a signal handler
   that runs inside a contended take sees it held. An exception that ends the
   take gives the count back first, having taken nothing: one a handler
   raised, or the error-checking [Mutex]'s [Sys_error] for a take by the
   thread that holds [m], which only a call that skipped its check makes and
   which raises [Invalid_argument]. *)
let take m =
  Rig_edge_primitive.hold ();
  match Mutex.lock m with
  | () -> ()
  | exception e -> (
      Rig_edge_primitive.unhold ();
      match e with
      | Sys_error why when String.starts_with ~prefix:"Mutex.lock:" why ->
          invalid_arg
            "Rig_disk: a lock taken again by the thread that holds it, from a \
             signal handler, finaliser or Gc.Memprof callback"
      | e -> reraise e)

(* Gives [m] back, then its count, with nothing between that allocates or
   polls. *)
let give m =
  Mutex.unlock m;
  Rig_edge_primitive.unhold ()

(* [protect m g x] is [g x] holding [m], taken as the last step before the
   handler and given back as the first step of both exits. [g] is a toplevel
   function, so a call makes no closure. *)
let protect m g x =
  take m;
  match g x with
  | r ->
      give m;
      r
  | exception e ->
      give m;
      reraise e

(* [open_path]'s modes, and the descriptor it answers for a path that names
   no regular file. *)
let read_mode = 0
let write_mode = 1
let create_mode = 2
let not_regular = -1

(* Files *)

(* A file is named by its path and its identity, bytes that name it exactly and
   that no other file has, or [""] where the system gives none. A file without
   an identity keeps its descriptor until it is freed: nothing could tell its
   path's file apart at a reopen.

   A sync's failure is the file's for good. Linux reports a write it could not
   make to one sync and may then drop the bytes, so a later sync would return
   though they are lost. It may also forget the failure once no descriptor holds
   the file, so a descriptor closed for others' sake syncs the copies' writes
   first ([evict]). Syncs of one file take turns under its sync lock
   ([sync_file]): the system reports the failure to the first only. A file's
   record is the region the disk gives rig. *)
type region = {
  path : string;
  writable : bool;
  size : int;
  identity : string;
  mutable fd : int; [@atomic] (* [-1] while closed *)
  mutable users : int; [@atomic] (* copies using [fd], [-1] while it closes *)
  mutable newer : region; [@atomic]
      (* links in the table's ring, [f] itself out of it *)
  mutable older : region;
  mutable pages : pages option; [@atomic]
      (* its mapping, once a borrow made it: one for good *)
  mutable unsynced : bool; [@atomic] (* written since its last sync *)
  mutable failure : exn; [@atomic]
      (* its first sync's [Unix_error], [No_failure] before one *)
  mutable syncing : int * Mutex.t; [@atomic]
      (* its sync lock and the forks it was made after, [no_lock] before *)
}

exception No_failure

let no_lock = (-1, Mutex.create ())

(* The ring's ends: a file of no path, never open. *)
let rec ring =
  {
    path = "";
    writable = false;
    size = 0;
    identity = "";
    fd = -1;
    users = 0;
    newer = ring;
    older = ring;
    pages = None;
    unsynced = false;
    failure = No_failure;
    syncing = no_lock;
  }

(* A file not yet open, out of the ring. Its links are set to itself after it
   is made, since a [let rec] would allocate the record twice. *)
let file ~path ~writable ~size ~identity =
  let f =
    {
      path;
      writable;
      size;
      identity;
      fd = -1;
      users = 0;
      newer = ring;
      older = ring;
      pages = None;
      unsynced = false;
      failure = No_failure;
      syncing = no_lock;
    }
  in
  f.newer <- f;
  f.older <- f;
  f

let sys_error f why = raise (Sys_error (strf "%s: %s" f.path why))

let unix_error f e = sys_error f (Unix.error_message e)

(* Keeps [x], the [Unix_error] a sync of [f] raised, unless an earlier one is
   kept. It allocates nothing, so no asynchronous exception falls between the
   failure and its keeping. *)
let keep f x =
  ignore (Atomic.Loc.compare_and_set [%atomic.loc f.failure] No_failure x : bool)

(* [f]'s sync lock, made at its first use, and anew in a forked child: a thread
   of its parent may have held it. It is taken before the table's lock, never
   after. *)
let rec sync_lock f =
  let ((made, m) as l) = f.syncing and n = forks () in
  if made = n then m
  else begin
    ignore
      (Atomic.Loc.compare_and_set [%atomic.loc f.syncing] l
         (n, Mutex.create ())
        : bool);
    sync_lock f
  end

(* Descriptors *)

(* The table holds the descriptors of files with an identity: at most
   [max_open], more only while copies pin them, the least recently used unpinned
   one closed to open another. They are in a ring through [ring], from the most
   recently used ([ring.newer]) to the least ([ring.older]). A pin leaves its
   file where it is and [trim] passes over pinned files, so a copy of the most
   recently used file changes no link, and an open or a copy takes the same few
   steps and allocates nothing however full the table is. *)
let max_open = 64
let in_table = Atomic.make 0

(* The table's lock and the forks it was made after. A forked child makes the
   lock anew at its first use: a thread of its parent may have held it. *)
let lock =
  watch_forks ();
  Atomic.make (forks (), Mutex.create ())

let rec table_lock () =
  let ((made, m) as l) = Atomic.get lock and n = forks () in
  if made = n then m
  else begin
    ignore (Atomic.compare_and_set lock l (n, Mutex.create ()));
    table_lock ()
  end

(* [locked g x] is [g x] under the table's lock. *)
let locked g x = protect (table_lock ()) g x

(* Whether the table holds [f]'s descriptor while it is open. *)
let listed f = f.identity <> ""

let unlink f =
  f.older.newer <- f.newer;
  f.newer.older <- f.older;
  f.newer <- f;
  f.older <- f

(* Puts [f], whose descriptor is in the table, at the ring's most recent end. *)
let touch f =
  if ring.newer != f then begin
    unlink f;
    f.older <- ring;
    f.newer <- ring.newer;
    ring.newer.older <- f;
    ring.newer <- f
  end

(* Closes [f]'s descriptor, which no copy pins, and ends an eviction's claim on
   [users]. The file reads as closed before the system's call, which may raise
   an asynchronous exception. *)
let close_fd f =
  let fd = f.fd in
  if fd >= 0 then begin
    f.fd <- -1;
    if listed f then begin
      ignore (Atomic.fetch_and_add in_table (-1));
      unlink f
    end;
    f.users <- 0;
    close fd
  end

(* Closes [f]'s descriptor unless a copy pins it. It claims [users] at 0, so no
   pin, and so no write, starts meanwhile. A file written since its last sync is
   synced first and its failure kept, under the table's lock. It is marked
   synced only then, so a barrier that finds it synced finds the failure. An
   asynchronous exception in the sync leaves it open and unsynced. *)
let evict f =
  if Atomic.Loc.compare_and_set [%atomic.loc f.users] 0 (-1) then
    match
      if f.unsynced then try sync f.fd with Unix.Unix_error _ as x -> keep f x
    with
    | () ->
        f.unsynced <- false;
        close_fd f
    | exception e ->
        f.users <- 0;
        Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* Closes the least recently used unpinned descriptors while more than [keep]
   are open. *)
let close_down keep =
  let f = ref ring.older in
  while Atomic.get in_table > keep && !f != ring do
    let g = !f in
    f := g.newer;
    if g.users = 0 then evict g
  done

(* Brings the table back to its bound, once the pins that took it beyond end. *)
let trim () = close_down max_open

let admit f fd =
  f.fd <- fd;
  if listed f then begin
    ignore (Atomic.fetch_and_add in_table 1);
    touch f
  end

(* Opens [path], closing every unpinned descriptor and trying once more if the
   process or the system has too many open. *)
let open_retrying path mode n =
  let before = Atomic.get in_table in
  match open_path path mode n with
  | r -> r
  | exception (Unix.Unix_error ((EMFILE | ENFILE), _, _) as e) ->
      close_down 0;
      if Atomic.get in_table < before then open_path path mode n else raise e

(* Opens [f]'s path again, which must still name [f]'s file. *)
let reopen f =
  match
    open_retrying f.path (if f.writable then write_mode else read_mode) 0
  with
  | fd, _, _ when fd = not_regular -> sys_error f "not a regular file"
  | fd, _, identity when String.equal identity f.identity -> admit f fd
  | fd, _, _ ->
      close fd;
      sys_error f "the path names another file since its buffers opened it"
  | exception Unix.Unix_error (e, _, _) -> unix_error f e

(* Pins

   A copy pins its file's descriptor, which no eviction closes while [users] is
   above 0. An open descriptor is pinned and unpinned by one step on [users],
   without the table's lock: an eviction closes a descriptor only by claiming
   [users] from 0, and a pin that finds the file closed reopens it under the
   lock. An unpin takes the lock only to make its file the most recently used or
   to bring the table back to its bound. What a pin or an unpin reads without
   the lock ([fd], [ring.newer], [in_table]) is atomic, as [users] is: an
   unpin's read of [in_table] and a trim's read of [users] are never both
   stale, so the table never stays beyond its bound once its pins end. *)

(* [f]'s descriptor, opened again by its path if it was closed, pinned. Holds
   the table's lock. A trim that raises ends the pin, which no caller would
   end: the exception leaves the call before its caller's handler. *)
let pinned f =
  if f.fd < 0 then reopen f;
  ignore (Atomic.Loc.fetch_and_add [%atomic.loc f.users] 1);
  match trim () with
  | () -> f.fd
  | exception e ->
      ignore (Atomic.Loc.fetch_and_add [%atomic.loc f.users] (-1));
      raise e

(* The end of a pin that left [f] unpinned. Holds the table's lock. *)
let unpinned f =
  if f.users = 0 && f.fd >= 0 && listed f then begin
    touch f;
    trim ()
  end

(* [pin f] is [f]'s descriptor, which no eviction closes until [unpin f]. *)
let rec pin f =
  let n = f.users in
  if n < 0 then locked pinned f
  else if not (Atomic.Loc.compare_and_set [%atomic.loc f.users] n (n + 1)) then
    pin f
  else
    let fd = f.fd in
    if fd >= 0 then fd
    else begin
      ignore (Atomic.Loc.fetch_and_add [%atomic.loc f.users] (-1));
      locked pinned f
    end

let unpin f =
  if
    Atomic.Loc.fetch_and_add [%atomic.loc f.users] (-1) = 1
    && listed f
    && (ring.newer != f || Atomic.get in_table > max_open)
  then locked unpinned f

(* [using f fn] is [fn fd] with [f]'s descriptor [fd] pinned. Raises [Sys_error]
   naming [f] if it cannot be reopened. *)
let using f fn =
  let fd = pin f in
  match fn fd with
  | r ->
      unpin f;
      r
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      unpin f;
      Printexc.raise_with_backtrace e bt

(* [moved f transfer at addr len] is [transfer fd at addr len] with [f]'s
   descriptor [fd] pinned: [using] without a closure, for copies. *)
let moved f transfer at addr len =
  let fd = pin f in
  match transfer fd at addr len with
  | k ->
      unpin f;
      k
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      unpin f;
      Printexc.raise_with_backtrace e bt

(* Files as an io library *)

module Io = struct
  type nonrec region = region

  (* Nothing reaches [f]: no pin is held. *)
  let free f = locked close_fd f

  let read f ~at ~dst ~len =
    match
      try moved f read_runs at dst len
      with Unix.Unix_error (e, _, _) -> unix_error f e
    with
    | None -> ()
    | Some (i, k) ->
        sys_error f
          (strf "the file ends at byte %d, before byte %d" (at.(i) + k)
             (at.(i) + len.(i)))

  (* Rig writes no file opened for reading: its memory admits only reads
     ([Rig.Buffer.access]). The write marks [f] unsynced while it pins the
     descriptor, so an eviction after it syncs it, and a barrier's sync that
     began before it leaves it marked. *)
  let write f ~at ~src ~len =
    let fd = pin f in
    match pwrite fd at src len with
    | (_ : int) ->
        f.unsynced <- true;
        unpin f
    | exception e ->
        let bt = Printexc.get_raw_backtrace () in
        f.unsynced <- true;
        unpin f;
        begin match e with
        | Unix.Unix_error (e, _, _) -> unix_error f e
        | e -> Printexc.raise_with_backtrace e bt
        end

  (* Whether a mapping's failure says the file system can never map the file,
     whatever the moment: no mapping for its kind of file, or a file too large
     for the address space. Others, such as a lack of memory or of mappings, may
     pass. [Unix] has no error for macOS's ENOTSUP (45), and gives Windows's
     ERROR_NOT_SUPPORTED (50) and ERROR_FILE_INVALID (1006) negated. *)
  let never_maps = function
    | Unix.ENODEV | EINVAL | EOVERFLOW | EOPNOTSUPP -> true
    | EUNKNOWNERR (45 | -50 | -1006) -> true
    | _ -> false

  (* A file opened for writing maps shared, so the mapping is the file; one
     opened for reading maps copy-on-write. A file that another process cut
     below [f.size] grows back to it if opened for writing, and raises
     otherwise. *)
  let map f fd =
    let open Bigarray in
    Unix.map_file (descr fd) char c_layout f.writable [| f.size |]

  (* A failure that may pass, such as a file that cannot be reopened for the
     moment, raises; [None] says the file system can never map the file. Of the
     mappings that borrows make at once, the first kept is each one's, so that a
     sync flushes the mapping they write and the others unmap once collected. *)
  let pages f =
    match using f (map f) with
    | pages ->
        let pages = Some (Bigarray.array1_of_genarray pages) in
        if Atomic.Loc.compare_and_set [%atomic.loc f.pages] None pages then
          pages
        else f.pages
    | exception Unix.Unix_error (e, _, _) when never_maps e -> None
    | exception Unix.Unix_error (e, _, _) -> unix_error f e

  (* A file that cannot be reopened gets no advice; its pages, mapped already,
     stay valid. *)
  let prefetch f ~at ~len =
    try using f (fun fd -> advise fd f.pages at len) with Sys_error _ -> ()
end

(* Packed once: Io has items the signature lacks, so each pack copies it. *)
let io = (module Io : Rig_edge.Io with type region = region)

(* The disk *)

(* The first open of its name, as the library starts: it answers [Error] only in
   a process that failed before ([Rig.fail]). *)
let device =
  match Rig.open_io "DISK" with
  | Ok d -> d
  | Error why -> failwith (strf "Rig_disk.device: cannot open DISK: %s" why)

(* A file as the disk hands it out: its region, which the descriptor table
   holds, and its buffer, which the table must not hold, so that collecting the
   buffer closes the descriptor. *)
type file = { region : region; buffer : Rig.Buffer.t }

let buffer h = h.buffer

let open_file path mode n =
  if String.contains path '\000' then
    Error (strf "%s: the path holds a NUL byte" path)
  else
    (* The file whose descriptor the table took, [ring] until then. *)
    let taken = ref ring in
    let opened () = open_retrying path mode n in
    match locked opened () with
    | exception Unix.Unix_error (e, _, _) ->
        Error (strf "%s: %s" path (Unix.error_message e))
    | fd, _, _ when fd = not_regular ->
        Error (strf "%s: not a regular file" path)
    | fd, size, identity -> (
        (* From the open on, an exception removes a file the call created,
           which would refuse a later create of its path, and closes the
           descriptor. It may be asynchronous, such as a Gc.Memprof callback's
           that the open's own allocations deferred, or a drain's that [of_io]
           ran, which no buffer of the file survives. Nothing polls between
           the open and the handler, or in the handler before the removal,
           whose wait runs no pending signal's handler, as Sys.remove's would
           on Windows: only its copy of the path can fail there, with
           Out_of_memory. The removal comes first, which Windows admits: the
           disk opens files shared for deletion. *)
        let writable = mode <> read_mode in
        let access = if writable then Rig.Read_write else Read in
        match
          let f = file ~path ~writable ~size ~identity in
          let admitted () =
            admit f fd;
            taken := f;
            trim ()
          in
          locked admitted ();
          let buffer = Rig.Buffer.of_io device io f ~access size in
          Ok { region = f; buffer }
        with
        | b -> b
        | exception e ->
            if mode = create_mode then ignore (remove path : bool);
            let f = !taken in
            if f == ring then close fd else locked close_fd f;
            reraise e)

let open_read path () = open_file path read_mode 0
let of_file path = guarded "of_file" open_read path ()

let open_create path n =
  if n < 0 then invalid_argf "Rig_disk.create_file: %d bytes is negative" n;
  open_file path create_mode n

let create_file path n = guarded "create_file" open_create path n

(* Syncs [f] and keeps a failure before it unpins the descriptor. It marks [f]
   synced while it pins the descriptor, so no eviction falls between the mark
   and the sync. Writes through a shared mapping reach the file by the mapping's
   own flush, which the descriptor's sync does not cover. *)
let synced f =
  let fd = pin f in
  f.unsynced <- false;
  match
    (try
       Option.iter msync f.pages;
       sync fd
     with Unix.Unix_error _ as x -> keep f x)
  with
  | () -> unpin f
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      unpin f;
      Printexc.raise_with_backtrace e bt

(* [synced f] under [f]'s sync lock, unless nothing wrote [f] since its last
   sync. The system reports a failure to one sync of a descriptor, so a
   barrier's sync would return while another's, or an eviction's, has yet to
   keep the failure: it waits for that one to end. A file with a mapping always
   syncs, since nothing marks writes through it. *)
let sync_due f = if f.unsynced || Option.is_some f.pages then synced f
let sync_file f = protect (sync_lock f) sync_due f

let sync_handle h () =
  let f = h.region in
  (* Nothing writes a file opened for reading or a file of no bytes. *)
  if f.writable && f.size > 0 then begin
    (* A device's work writing through a borrow writes the file once done: the
       barrier orders after it, as a copy reading the buffer would. *)
    Rig.Buffer.wait h.buffer Read;
    sync_file f;
    (* Until the descriptor is unpinned: collecting the buffer would close
       it. *)
    ignore (Sys.opaque_identity h);
    match f.failure with Unix.Unix_error (e, _, _) -> unix_error f e | _ -> ()
  end

let barrier h = guarded "barrier" sync_handle h ()

(* Replacing a file *)

external commit : Unix.file_descr -> string -> string -> string -> unit
  = "caml_rig_disk_commit"

external rename : string -> string -> unit = "caml_rig_disk_rename"
external discard : Unix.file_descr -> string -> unit = "caml_rig_disk_discard"

(* A new file's name is its path's base name, a dot, six hexadecimal digits and
   [.tmp]. *)
let tags = Domain.DLS.new_key Random.State.make_self_init

let temp_name path =
  let tag = Random.State.bits (Domain.DLS.get tags) land 0xffffff in
  let name = strf "%s.%06x.tmp" (Filename.basename path) tag in
  Filename.concat (Filename.dirname path) name

(* Created exclusively, a new file is never a link or a file another process put
   at its name. A name taken, as by a crashed run's file, is drawn again. *)
let creation = Unix.[ O_WRONLY; O_CREAT; O_EXCL; O_CLOEXEC ]
let draws = 1000

(* A Windows file system without POSIX renames refuses to replace a file held
   open, and one with them a file held open without sharing deletion. A
   collected buffer's file may hold it: rig closes the file and drops its pages
   at its next call that moves collected memory, and the pages unmap at the
   collection after it. *)
let rename_again temp path =
  Gc.full_major ();
  Rig.free_cache device;
  Gc.full_major ();
  rename temp path

(* [f] runs with the caller's signal mask and none of rig's locks. From its
   return to [replace]'s, signals are blocked and the commit runs no handler, so
   an asynchronous exception lands before the commit or after it, never between
   its steps. [stage] says what the handler undoes: before the commit ([0]) the
   descriptor is open and the file is removed; during it ([1]) the commit closed
   the descriptor, and the file is removed unless the rename was refused, or
   done and the directory's sync failed. Nothing polls between the open and the
   handler, or between [mask] and the commit. *)
let rec replacing perm path dir f left =
  let temp = temp_name path in
  let stage = ref 0 in
  match Unix.openfile temp creation perm with
  | exception Unix.Unix_error (e, call, file) when file == temp ->
      if e = EEXIST && left > 1 then replacing perm path dir f (left - 1)
      else Error (`File (e, call, file))
  | fd -> (
      match
        let v = f fd in
        Rig_edge_primitive.mask ();
        stage := 1;
        (try commit fd temp path dir
         with
         | Unix.Unix_error (_, "rename", src) when Sys.win32 && src == temp ->
           rename_again temp path);
        stage := 2;
        v
      with
      | v ->
          Rig_edge_primitive.unmask ();
          Ok v
      (* The stubs pass our path object back in the error. A writer's exception,
         or a signal handler's as we unmask, must escape even when it names the
         same call and file. *)
      | exception Unix.Unix_error (e, call, arg)
        when !stage = 1 && (arg == temp || arg == dir) ->
          if arg == temp && call <> "rename" then ignore (remove temp : bool);
          Rig_edge_primitive.unmask ();
          if arg == dir then Error (`Directory (e, dir))
          else if call = "rename" then Error (`Rename (e, temp))
          else Error (`File (e, call, temp))
      | exception e ->
          if !stage = 0 then (
            Rig_edge_primitive.mask ();
            discard fd temp)
          else if !stage = 1 then ignore (remove temp : bool);
          Rig_edge_primitive.unmask ();
          reraise e)

let try_replace ?(perm = 0o666) path f =
  if Rig_edge_primitive.holds () <> 0 then
    invalid_arg
      "Rig_disk.replace: called from a signal handler, finaliser or Gc.Memprof \
       callback inside a lock of the calling thread's";
  replacing perm path (Filename.dirname path) f draws

let replace ?perm path f =
  match try_replace ?perm path f with
  | Ok v -> v
  | Error (`File (e, call, file)) -> raise (Unix.Unix_error (e, call, file))
  | Error (`Rename (e, file)) -> raise (Unix.Unix_error (e, "rename", file))
  | Error (`Directory (e, dir)) -> raise (Unix.Unix_error (e, "fsync", dir))

(* For the suite *)

external fault : bool -> float -> unit = "caml_rig_disk_fault_reads"

let fault_reads ~wait = fault true wait
let restore_reads () = fault false 0.
