(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

external reraise : exn -> 'a = "%reraise"

external reserve_at : int -> int -> unit = "caml_rig_pci_reserve"
external map_at : int -> int -> int = "caml_rig_pci_sysmem_map"
external release_at : int -> int -> unit = "caml_rig_pci_sysmem_release"
external unmap_at : int -> int -> unit = "caml_rig_pci_sysmem_unmap"

external map_file : Unix.file_descr -> int -> int -> int -> int
  = "caml_rig_pci_sysmem_map_file"

external punch : Unix.file_descr -> int -> int -> unit
  = "caml_rig_pci_sysmem_punch"

external allocate : Unix.file_descr -> int -> int -> unit
  = "caml_rig_pci_sysmem_allocate"

external region : int -> int = "caml_rig_pci_sysmem_region"

external create : string -> string -> Unix.file_descr
  = "caml_rig_pci_sysmem_create"

external held : Unix.file_descr -> bool = "caml_rig_pci_sysmem_held"
external zero : int -> int -> unit = "caml_rig_pci_sysmem_zero"

let page = Rig_edge_primitive.page_bytes ()
let round_page n = (n + page - 1) / page * page

(* The huge page memory reached physically lies in: one entry of the
   second-level page table of x86-64 and of arm64 with 4 KiB pages maps 512
   pages of 4 KiB. It comes from the machine's hugetlbfs, whose pages must be of
   this size: arm64 with 16 or 64 KiB pages has larger default huge pages, which
   a mount's pagesize=2M option changes. *)
let huge = 2 lsl 20

(* A file of huge pages under a machine's root ("Memory that outlives the
   process", below). *)
type file = {
  root : string;
  fd : Unix.file_descr;
  path : string;
  mutable size : int;
  mutable spare : int list; (* offsets of pages given back *)
  mutable reachers : string list;
}

type block = {
  at : int;
  file : file;
  off : int;
  mutable frame : int; (* the physical address of its first byte *)
  mutable users : int; (* bytes allocations and peers hold in it *)
}

(* A take's count of the [n] bytes at [a]: [whole] takes of them, and [part]
   bytes from [a] of one more under way, counted block by block. *)
type count = { mutable whole : int; mutable part : int }

(* The system memory of a process. [state] guards the files, the blocks, the
   [own] addresses and every store, and [reserving] the ranges reserved.

   Of a parent's, a child of fork keeps the ranges alone: its address space
   holds a copy of each. It leaves its parent's files, blocks and [own]
   addresses, whose pages the parent's GPUs write and its later allocations
   take. *)
type process = {
  state : Lock.t;
  mutable files : file list; (* the live file of each root *)
  blocks : block Tables.Address.t;
  mutable own : Tlsf.t list;
      (* the ranges memory without an address takes its addresses from, each
         reserved without memory *)
  reserving : Lock.t;
  mutable reserved : (int * int) list; (* each its base and length *)
}

let processes =
  Per_process.make (fun parent ->
      {
        state = Lock.create ();
        files = [];
        blocks = Tables.Address.create 16;
        own = [];
        reserving = Lock.create ();
        reserved = Option.fold ~none:[] ~some:(fun p -> p.reserved) parent;
      })

let here () = Per_process.get processes

(* The memory of one take, with its counts of the blocks it holds: by [alloc],
   and by [reach], keyed by (address, bytes). *)
type store = {
  process : process; (* that took it *)
  root : string;
  bus : string;
  allocs : count Tables.Range.t;
  reaches : count Tables.Range.t;
}

(* A request that no range of [own] has room for reserves another, of this many
   bytes or of twice the request and its alignment, more than [Tlsf]'s fit bound
   asks, so the addresses run out only with the process's. *)
let own_length = Atomic.make (1 lsl 30)
let set_own_length n = Atomic.exchange own_length n

(* Reservations *)

let range a n = strf "[0x%x, 0x%x)" a (a + n)

(* The list that records a range is made before the range is reserved, and
   stored with nothing between that allocates or polls, so that no exception
   leaves a range reserved and unrecorded, and no fork one recorded and not
   reserved. A later reservation of a recorded range returns, and [unmap_range]
   releases memory there to it. *)
let reserve ~base n =
  let p = here () in
  Lock.protect p.reserving @@ fun () ->
  let r = (base, n) in
  if not (List.mem r p.reserved) then
    let reserved = r :: p.reserved in
    match
      reserve_at base n;
      p.reserved <- reserved
    with
    | () -> ()
    | exception Unix.Unix_error (EEXIST, _, _) ->
        Fail.fail "addresses %s are in use" (range base n)
    | exception Unix.Unix_error (ENOSYS, _, _) ->
        Fail.fail "reserving addresses %s needs Linux" (range base n)
    | exception Unix.Unix_error (e, _, _) ->
        Fail.fail "reserving addresses %s: %s" (range base n)
          (Unix.error_message e)

(* Whether the [n] bytes at [a] lie in a range the process reserved. *)
let is_reserved a n =
  let p = here () in
  Lock.protect p.reserving @@ fun () ->
  List.exists (fun (base, len) -> a >= base && a + n <= base + len) p.reserved

(* Physical addresses *)

(* The page-map entry of the page at [a], 8 bytes. The kernel walks the page
   tables for what is read: a channel, which reads 64 KiB ahead, would make it
   walk 32 MiB of them to pin one page. *)
let pagemap root a =
  let pagemap_file = Filename.concat root "proc/self/pagemap" in
  let b = Bytes.create 8 in
  let read fd =
    ignore (Unix.lseek fd (a / page * 8) SEEK_SET);
    let rec go got =
      if got < 8 then
        match Unix.read fd b got (8 - got) with
        | 0 -> Fail.fail "reading %s: got %d of 8 bytes" pagemap_file got
        | k -> go (got + k)
    in
    go 0
  in
  match Unix.openfile pagemap_file [ O_RDONLY; O_CLOEXEC ] 0 with
  | exception Unix.Unix_error (e, _, _) ->
      Fail.fail "opening %s: %s" pagemap_file (Unix.error_message e)
  | fd -> (
      Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
      match read fd with
      | () -> Bytes.get_int64_le b 0
      | exception Unix.Unix_error (e, _, _) ->
          Fail.fail "reading %s: %s" pagemap_file (Unix.error_message e))

(* Bit 63 of a page-map entry says the page is present; bits 0-54 are its frame,
   which reads as 0 without the privilege (proc(5)). *)
let present = Int64.shift_left 1L 63
let frame_mask = 0x7F_FFFF_FFFF_FFFFL

(* The physical address of the page at [a]. *)
let physical root a =
  let entry = pagemap root a in
  if Int64.logand entry present = 0L then
    Fail.fail "the page at 0x%x is not in memory" a;
  let frame = Int64.to_int (Int64.logand entry frame_mask) in
  if frame = 0 then
    Fail.fail "reading physical addresses needs CAP_SYS_ADMIN; run as root";
  frame * page

(* Memory *)

(* Maps [n] bytes at [va], which lie in a reservation, as Function checked:
   mapping over anything else would replace the process's own memory. Without
   [va], where the system chooses. *)
let map_bytes ?va n =
  try map_at (Option.value va ~default:0) n
  with Unix.Unix_error (e, _, _) ->
    Fail.fail "allocating %d bytes of system memory: %s" n
      (Unix.error_message e)

(* Returns [n] bytes at [a] to their reservation, or to the system. *)
let unmap_range a n =
  Fail.bug "freeing system memory" (fun () ->
      if is_reserved a n then release_at a n else unmap_at a n)

let map ?va n = map_bytes ?va n
let unmap a n = unmap_range a n

(* Memory that outlives the process

   A GPU that masters the bus without an IOMMU writes physical pages, and keeps
   writing after its process dies, whatever killed it: no exit function runs for
   SIGKILL or a crash. Its memory therefore lies in huge pages of a file under
   the machine's root, [dev/hugepages], named [rig-pci-PID-TIME] for the process
   and the time it made it, so that a file a dead process left is never reused.
   The file keeps its pages when the process dies, and the kernel neither swaps
   nor compacts huge pages.

   Each 2 MiB block of the process's addresses that holds memory maps one huge
   page of the file, which every allocation in the block shares, from any
   function of the machine: memory at an address the caller chose lies in the
   block of that address, and memory without one at addresses a [Tlsf] chooses
   in a range of the process's own. A block's page goes back once no allocation
   holds it and no function maps it as a peer's: it is punched out of the file,
   and the hole's offset serves the next block.

   The file lists the functions that reach it: its reachers, which the process
   keeps in memory and records, for when it dies, as one empty file per bus
   beside it, its marker [<file>.reach-<bus>], made before the function first
   reaches the file. A hugetlbfs refuses write(2), so a list cannot be a file's
   contents; a marker is made and removed in one call each, so no reader meets
   half a list, and two processes that change one file's list lose neither's
   change. [close], [free_all], [forget], [collect_dead] and [exit] in
   sysmem.mli state when a function leaves a list and when a file goes. The
   process holds a read lock of its open file description on its file from
   before the file has a name until it dies (rig_pci_sysmem.c), so a take or
   a reset tells a dead process's file by testing for the lock, which places
   none, and reads its markers only then. A judge then holds no lock, so no
   judge reads another's file as alive, and a child forked meanwhile holds
   nothing.

   Two processes may sweep at once. Only a file's own process adds markers,
   so a dead process's file's markers only go. Each sweep removes its reset
   function's marker first, then lists the markers and deletes the file if
   none is left: whichever of two sweeps lists last sees both removals. *)

let store ~root ~bus =
  {
    process = here ();
    root;
    bus;
    allocs = Tables.Range.create 16;
    reaches = Tables.Range.create 16;
  }
let root s = s.root
let prefix = "rig-pci-"
let hugepages = "dev/hugepages"

(* A memory file's name has no ".", so a marker's name splits at its first. *)
let reach = ".reach-"
let marker path bus = path ^ reach ^ bus

(* The file and the bus a marker's name names, if it is one. *)
let marked name =
  match String.index_opt name '.' with
  | Some i
    when String.starts_with ~prefix:reach
           (String.sub name i (String.length name - i)) ->
      let at = i + String.length reach in
      Some (String.sub name 0 i, String.sub name at (String.length name - at))
  | _ -> None

let hugetlbfs =
  "it must be a hugetlbfs of 2 MiB pages: mount -t hugetlbfs -o pagesize=2M \
   none /dev/hugepages"

(* The machine has no free huge page, or the process no free addresses of its
   own: freeing memory makes room. *)
exception Exhausted

let with_remedy why = function None -> why | Some r -> why ^ "; " ^ r

(* Failures to give a file back leak it, which is safe: they are reported and
   the rest goes on. *)
let unlink path =
  try Unix.unlink path with
  | Unix.Unix_error (ENOENT, _, _) -> ()
  | Unix.Unix_error (e, _, _) ->
      prerr_endline
        (strf "rig.pci: keeping %s, which could not be deleted: %s" path
           (Unix.error_message e))

let mark path bus =
  match
    Unix.openfile (marker path bus) [ O_WRONLY; O_CREAT; O_CLOEXEC ] 0o600
  with
  | fd -> Unix.close fd
  | exception Unix.Unix_error (e, _, _) ->
      Fail.fail "the reachers of %s could not be written: %s" path
        (Unix.error_message e)

(* A marker that is not removed keeps a bus that no longer reaches the file,
   which only leaks it. *)
let unmark path bus = unlink (marker path bus)

(* The buses that markers of the file at [path] name, or [None] if its directory
   cannot be read. *)
let markers path =
  match Sys.readdir (Filename.dirname path) with
  | exception Sys_error _ -> None
  | names ->
      let name = Filename.basename path in
      Some
        (Array.fold_left
           (fun buses n ->
             match marked n with
             | Some (file, bus) when file = name -> bus :: buses
             | _ -> buses)
           [] names)

let has_blocks p f =
  Tables.Address.fold (fun _ b r -> r || b.file == f) p.blocks false

let exit () =
  let p = here () in
  if p.files <> [] then
    Lock.protect p.state @@ fun () ->
    List.iter (fun f -> if f.reachers = [] then unlink f.path) p.files

(* A file that lists no function and holds no block goes. It leaves [files]
   as its descriptor's close returns, with nothing between that allocates or
   polls, so that a collect an exception ended is made again whole and closes
   the descriptor once. Linux frees a descriptor whatever its close answers,
   but for EBADF, which a descriptor that was not open gives (close(2),
   NOTES), and only a bug of this library's closes such a one. *)
let collect p f =
  if f.reachers = [] && not (has_blocks p f) then begin
    let rest = List.filter (( != ) f) p.files in
    unlink f.path;
    match Unix.close f.fd with
    | () -> p.files <- rest
    | exception (Unix.Unix_error (EBADF, _, _) as e) ->
        p.files <- rest;
        Fail.bug ("closing " ^ f.path) (fun () -> raise e)
    | exception Unix.Unix_error _ -> p.files <- rest
  end

(* A hugetlbfs lists its page size among its mount options. *)
let pagesize_2m = "pagesize=2M"
let hugepages_dir = "/" ^ hugepages

let holds_hugepages point =
  point = "/" || point = hugepages_dir
  || String.starts_with ~prefix:(point ^ "/") hugepages_dir

(* The file system, options and mount point of the mount that holds the
   machine's [dev/hugepages], from its [proc/self/mounts]: the last that holds
   it, since a mount covers the earlier ones it holds. A mount point with a
   space, which the file escapes, holds no such path. *)
let hugepages_mount root =
  let file = Filename.concat root "proc/self/mounts" in
  let lines =
    try In_channel.with_open_text file In_channel.input_lines
    with Sys_error why -> Fail.fail "reading the machine's mounts: %s" why
  in
  List.fold_left
    (fun found line ->
      match String.split_on_char ' ' line with
      | _ :: point :: fs :: options :: _ when holds_hugepages point ->
          Some (fs, options, point)
      | _ -> found)
    None lines

(* Only a hugetlbfs of 2 MiB pages gives huge pages that are one block of
   frames each, which no other file system's pages are. *)
let on_hugetlbfs root =
  match hugepages_mount root with
  | Some ("hugetlbfs", options, _)
    when List.mem pagesize_2m (String.split_on_char ',' options) ->
      ()
  | Some (fs, options, point) ->
      Fail.fail "%s lies on a %s (%s) mounted at %s; %s" hugepages_dir fs
        options point hugetlbfs
  | None -> Fail.fail "no mount holds %s; %s" hugepages_dir hugetlbfs

(* The process's file under [root], made with its marker of [bus] before it
   holds a page. It has a name only once locked, and its markers only once
   named: a process that meets a file unlocked with no marker takes it for one
   that died being made. *)
let file_of p ~root bus =
  match List.find_opt (fun (f : file) -> f.root = root) p.files with
  | Some f -> f
  | None ->
      on_hugetlbfs root;
      let name =
        strf "%s%d-%.0f" prefix (Unix.getpid ()) (Unix.gettimeofday () *. 1e6)
      in
      let dir = Filename.concat root hugepages in
      let path = Filename.concat dir name in
      let fd =
        try create dir path
        with Unix.Unix_error (e, _, _) ->
          Fail.fail "%s"
            (with_remedy
               (strf "creating %s for a GPU's memory: %s" path
                  (Unix.error_message e))
               (match e with
               | ENOENT | EOPNOTSUPP -> Some hugetlbfs
               | _ -> None))
      in
      (try mark path bus
       with e ->
         unlink path;
         Unix.close fd;
         raise e);
      let f = { root; fd; path; size = 0; spare = []; reachers = [ bus ] } in
      p.files <- f :: p.files;
      f

(* [bus] joins [f]'s list, on disk first. *)
let join f bus =
  if not (List.mem bus f.reachers) then begin
    mark f.path bus;
    f.reachers <- bus :: f.reachers
  end

let release_range fd off n =
  Fail.bug "punching out a GPU's memory" (fun () -> punch fd off n)

(* [b], which nothing holds, goes. Its page is unmapped and punched out while
   [b] is listed, steps a free called again makes again whole; then [b] leaves
   [blocks] as its offset becomes spare, the list cell made first, with nothing
   between that allocates or polls. An exception before leaves [b] listed with
   no user, for [ready] or [free_unheld] to finish, and never lists its offset
   twice. *)
let free_block p b =
  unmap_range b.at huge;
  let f = b.file in
  release_range f.fd b.off huge;
  let spare = b.off :: f.spare in
  Tables.Address.remove p.blocks b.at;
  f.spare <- spare;
  collect p f

(* A new block at [at] of [root]'s file, its huge page mapped there. The block
   is listed before its page is taken, its offset made its own in the same step,
   with nothing between that allocates or polls: a refusal frees it, and another
   exception, an asynchronous one too, leaves it listed with no user, for
   [ready] or [free_unheld] to free. Its frame is known once the page is
   mapped. *)
let new_block p ~root ~bus at =
  let f = file_of p ~root bus in
  join f bus;
  let off, spare =
    match f.spare with o :: rest -> (o, rest) | [] -> (f.size, [])
  in
  let b = { at; file = f; off; frame = -1; users = 0 } in
  Tables.Address.replace p.blocks at b;
  f.spare <- spare;
  f.size <- Int.max f.size (off + huge);
  (match allocate f.fd off huge with
  | () -> ()
  | exception Unix.Unix_error (ENOSPC, _, _) ->
      free_block p b;
      raise Exhausted
  | exception Unix.Unix_error (e, _, _) ->
      free_block p b;
      Fail.fail "%s"
        (with_remedy
           (strf "giving %s a huge page: %s" f.path (Unix.error_message e))
           (match e with EINVAL -> Some hugetlbfs | _ -> None)));
  (match map_file f.fd off at huge with
  | _ -> ()
  | exception Unix.Unix_error (ENOMEM, _, _) ->
      free_block p b;
      raise Exhausted
  | exception Unix.Unix_error (e, _, _) ->
      free_block p b;
      Fail.fail "%s"
        (with_remedy
           (strf "mapping a huge page of %s: %s" f.path (Unix.error_message e))
           (match e with EINVAL -> Some hugetlbfs | _ -> None)));
  (* A huge page is one block of frames: its first page's frame gives them
     all. *)
  (match physical root at with
  | frame -> b.frame <- frame
  | exception e ->
      free_block p b;
      reraise e);
  b

(* The blocks of the [n] bytes at [a], each with the part of them it holds. *)
let parts a n =
  let rec go acc x =
    if x >= a + n then List.rev acc
    else
      let at = x / huge * huge in
      let next = Int.min (a + n) (at + huge) in
      go ((at, x, next - x) :: acc) next
  in
  go [] a

(* A block counted by no take: one whose count an exception kept from following
   its making, or whose free an exception ended. *)
let free_unheld p =
  Tables.Address.fold
    (fun _ b l -> if b.users = 0 then b :: l else l)
    p.blocks []
  |> List.iter (free_block p)

(* A new range of the process's own addresses that holds [n] bytes aligned
   to [align]. A process out of addresses has no room. *)
let own_range p ~align n =
  let fits = 2 * (n + align) in
  let length =
    (Int.max (Atomic.get own_length) fits + huge - 1) / huge * huge
  in
  let base =
    match region length with
    | base -> base
    | exception Unix.Unix_error (ENOMEM, _, _) -> raise Exhausted
    | exception Unix.Unix_error (e, _, _) ->
        Fail.fail "reserving addresses for system memory: %s"
          (Unix.error_message e)
  in
  Lock.protect p.reserving (fun () ->
      p.reserved <- (base, length) :: p.reserved);
  let t = Tlsf.create ~base length in
  p.own <- t :: p.own;
  t

(* The addresses for [n] bytes without an address asked. *)
let own_addresses p ~align n =
  match List.find_map (fun t -> Tlsf.alloc ~align t n) p.own with
  | Some a -> a
  | None -> (
      match Tlsf.alloc ~align (own_range p ~align n) n with
      | Some a -> a
      | None -> raise Exhausted)

let own_free p a =
  let holds t = a >= Tlsf.base t && a < Tlsf.base t + Tlsf.length t in
  match List.find_opt holds p.own with
  | Some t ->
      (* Function frees only the live windows [alloc] gave. *)
      if not (Tlsf.free t a) then
        failwith (strf "freeing system memory: no addresses at 0x%x" a)
  | None -> ()

(* The physical runs of the [n] bytes at [a], whose blocks exist: one a block,
   merged where frames follow. *)
let runs p a n =
  List.fold_left
    (fun acc (at, x, len) ->
      let pa = (Tables.Address.find p.blocks at).frame + (x - at) in
      match acc with
      | (p, k) :: rest when p + k = pa -> (p, k + len) :: rest
      | _ -> (pa, len) :: acc)
    [] (parts a n)
  |> List.rev

(* Counts

   A take counts the blocks that hold its bytes in its store's count of
   them. Each block's count and the count's [part] change together, with
   nothing between that allocates or polls, and the take ends as [part]
   moves to [whole] the same way. A give-back unwinds [part] from the last
   block, as it was counted. So an exception, an asynchronous one too, leaves
   each block's users the sum of what the counts of the stores record, and a
   store gives back exactly what it counts. *)

(* [table]'s count of the [n] bytes at [a], made before the blocks count. *)
let count_of table a n =
  match Tables.Range.find table (a, n) with
  | c -> c
  | exception Not_found ->
      let c = { whole = 0; part = 0 } in
      Tables.Range.replace table (a, n) c;
      c

(* Gives back [c.part], the bytes of a take under way, last block first. A
   block left with no user goes. *)
let unwind p c a n =
  if c.part > 0 then
    List.iter
      (fun (at, x, len) ->
        if x - a < c.part then
          match Tables.Address.find p.blocks at with
          | b ->
              b.users <- b.users - len;
              c.part <- x - a;
              if b.users = 0 then free_block p b
          | exception Not_found -> c.part <- x - a)
      (List.rev (parts a n))

(* Counts one take of the blocks of the [n] bytes at [a] in [c], each block
   first readied by [ready]. A take an exception cut is given back first. *)
let count p c a n ready =
  unwind p c a n;
  List.iter
    (fun ((_, x, len) as p) ->
      let b = ready p in
      b.users <- b.users + len;
      c.part <- x + len - a)
    (parts a n);
  c.whole <- c.whole + 1;
  c.part <- 0

(* Gives back one take of [c], and drops [c] from [table] once it counts
   none: [true] then. *)
let uncount p table c a n =
  unwind p c a n;
  if c.whole > 0 then begin
    c.whole <- c.whole - 1;
    c.part <- n;
    unwind p c a n
  end;
  c.whole = 0
  && begin
       Tables.Range.remove table (a, n);
       true
     end

(* The block at [at] of [s]'s root, made with its huge page if missing, and
   zeroed where a take of another adds [len] bytes at [x]. A listed block no
   take counts may be one whose making or free an exception ended, its page
   taken or given back part-way: its free is finished first, and the block made
   anew. *)
let ready p s (at, x, len) =
  (match Tables.Address.find_opt p.blocks at with
  | Some b when b.users = 0 -> free_block p b
  | Some _ | None -> ());
  match Tables.Address.find p.blocks at with
  | b when b.file.root <> s.root ->
      Fail.fail "the 2 MiB of addresses at 0x%x hold another machine's memory"
        at
  | b ->
      join b.file s.bus;
      zero x len;
      b
  | exception Not_found -> new_block p ~root:s.root ~bus:s.bus at

(* A refusal gives back what the take counted, and the take's own
   addresses. *)
let alloc ?(contiguous = false) ?va s n =
  let n = round_page n in
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  match
    match va with
    | Some a -> a
    | None ->
        own_addresses p ~align:(if contiguous && n > page then huge else page) n
  with
  | exception Exhausted -> None
  | a -> (
      let c = count_of s.allocs a n in
      match count p c a n (ready p s) with
      | () -> Some (Window.v a n, runs p a n)
      | exception ((Exhausted | Fail.Failed _) as e) ->
          unwind p c a n;
          if c.whole = 0 then begin
            Tables.Range.remove s.allocs (a, n);
            if Option.is_none va then own_free p a
          end;
          if e == Exhausted then None else raise e)

(* The count goes before the process's own addresses: an exception between
   leaks the addresses and frees nobody else's. *)
let free s w =
  let a = Window.address w and n = Window.length w in
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  match Tables.Range.find s.allocs (a, n) with
  | exception Not_found -> ()
  | c -> if uncount p s.allocs c a n then own_free p a

(* The function at [bus] under [root] leaves the lists of the process's
   files, each as its marker goes, and each file of [root] that then lists no
   function and holds no block goes: a leave an exception ended is made again
   whole. *)
let leave p ~root bus =
  List.iter
    (fun (f : file) ->
      if f.root = root then begin
        if List.mem bus f.reachers then begin
          unmark f.path bus;
          f.reachers <- List.filter (( <> ) bus) f.reachers
        end;
        collect p f
      end)
    p.files

(* Gives back every take [table] counts, one at a time. *)
let uncount_all p table ~own =
  Tables.Range.fold (fun k c l -> (k, c) :: l) table []
  |> List.iter (fun ((a, n), c) ->
      unwind p c a n;
      while c.whole > 0 do
        c.whole <- c.whole - 1;
        c.part <- n;
        unwind p c a n
      done;
      Tables.Range.remove table (a, n);
      if own then own_free p a)

let close s =
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  uncount_all p s.reaches ~own:false;
  leave p ~root:s.root s.bus

(* No function leaves a list here: a later take of [s]'s function may have
   joined one, and its marker must stay while the process may die with that
   take's GPU writing the file. *)
let free_all s =
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  uncount_all p s.allocs ~own:true;
  free_unheld p;
  List.iter (fun (f : file) -> if f.root = s.root then collect p f) p.files

(* Every block of the [n] bytes at [a] must be [s]'s root's: memory of the
   process's own, or of another machine, would not outlive the process. A
   block no store counts holds nothing [alloc] gave: an exception that cut
   its free may have punched its page out already. *)
let reach s a n =
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  let held (at, _, _) =
    match Tables.Address.find p.blocks at with
    | b -> b.file.root = s.root && b.users > 0
    | exception Not_found -> false
  in
  let ps = parts a n in
  if not (List.for_all held ps) then None
  else begin
    (* Each file lists the bus before a block counts it: a failed marker
       counts nothing, and a list longer than needed only leaks. *)
    List.iter
      (fun (at, _, _) -> join (Tables.Address.find p.blocks at).file s.bus)
      ps;
    count p (count_of s.reaches a n) a n (fun (at, _, _) ->
        Tables.Address.find p.blocks at);
    Some (runs p a n)
  end

let unreach s a n =
  let p = s.process in
  Lock.protect p.state @@ fun () ->
  match Tables.Range.find s.reaches (a, n) with
  | exception Not_found -> ()
  | c -> ignore (uncount p s.reaches c a n : bool)

(* Whether the process that made the file at [path] died: the lock it held
   while it lived is free. A lock that cannot be tested reads as held. Raises
   Unix_error if the file cannot be opened. *)
let dead path =
  let fd = Unix.openfile path [ O_RDONLY; O_CLOEXEC ] 0 in
  Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
  match held fd with
  | locked -> not locked
  | exception Unix.Unix_error _ -> false

(* [f ()] if the process that made the file at [path] died. *)
let if_dead path f =
  match dead path with
  | true -> f ()
  | false | (exception Unix.Unix_error _) -> ()

(* The memory files under [root] other processes made, and the markers whose
   file is gone: a file is named before its markers and deleted before them, so
   a marker is an orphan only once its file was deleted. [p.state] is held. *)
let others p ~root =
  let mine = List.map (fun (f : file) -> f.path) p.files in
  let dir = Filename.concat root hugepages in
  match Sys.readdir dir with
  | exception Sys_error _ -> ([], [])
  | names ->
      Array.fold_right
        (fun name (files, orphans) ->
          let path = Filename.concat dir name in
          match marked name with
          | Some (file, _) when not (Sys.file_exists (Filename.concat dir file))
            ->
              (files, path :: orphans)
          | Some _ -> (files, orphans)
          | None
            when String.starts_with ~prefix name
                 && (not (String.contains name '.'))
                 && not (List.mem path mine) ->
              (path :: files, orphans)
          | None -> (files, orphans))
        names ([], [])

(* The bus whose GPU was [reset], if any, leaves the lists of the files under
   [root] that processes that died left, and the files no function reaches go.
   A file whose markers cannot be listed stays, which only leaks it. [state] is
   held. *)
let sweep p ~root ~reset =
  let files, orphans = others p ~root in
  List.iter unlink orphans;
  List.iter
    (fun path ->
      if_dead path (fun () ->
          Option.iter (unmark path) reset;
          if markers path = Some [] then unlink path))
    files

let collect_dead ~root =
  let p = here () in
  Lock.protect p.state @@ fun () -> sweep p ~root ~reset:None

let forget ~root ~bus =
  let p = here () in
  Lock.protect p.state @@ fun () -> sweep p ~root ~reset:(Some bus)

(* A file that cannot be opened for another reason than its end might hold the
   GPU's memory: it is no answer. *)
let left ~root ~bus =
  let p = here () in
  Lock.protect p.state @@ fun () ->
  List.exists
    (fun path ->
      match dead path with
      | gone -> gone && Sys.file_exists (marker path bus)
      | exception Unix.Unix_error (ENOENT, _, _) -> false
      | exception Unix.Unix_error (e, _, _) ->
          Fail.fail "reading %s: %s" path (Unix.error_message e))
    (fst (others p ~root))
