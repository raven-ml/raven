(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Def
module Int_map = Map.Make (Int)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* Stamps *)

external stamps_new : unit -> int = "caml_rig_stamps_new"
external stamps_ref : int -> unit = "caml_rig_stamps_ref" [@@noalloc]
external stamps_unref : int -> unit = "caml_rig_stamps_unref" [@@noalloc]
external stamps_followed : int -> int -> bool -> int
  = "caml_rig_stamps_followed"
[@@noalloc]

external stamps_keep : int -> int -> int = "caml_rig_stamps_keep" [@@noalloc]
external stamps_next : int -> int = "caml_rig_stamps_next" [@@noalloc]

(* The point folded into the stamps' head that every access follows, 0 for
   none: a lost write point of an earlier device of a slot, which a walk
   reads after the words. *)
external stamps_folded : int -> int = "caml_rig_stamps_folded"
[@@noalloc]

(* Clears the stamps of a cached entry that a buffer takes, and counts one
   object less on the release list given, where a token of it, which counts
   already, takes the entry: 0 where none does. *)
external stamps_reuse : int -> int -> unit = "caml_rig_stamps_reuse" [@@noalloc]
external stamps_uses : unit -> int = "caml_rig_stamps_uses"

(* The number of use words, of write words and of keep words in a chunk of
   stamps. A walk reads each chunk's words from the first chunk, the stamps
   themselves, on, and ends where [stamps_followed] answers [ended]. A word
   with no point reads 0, a point that is done. *)
let uses = stamps_uses ()
let ended = min_int

(* [f] over the use points of the chunk [c] from its [i]th word on, and of
   the chunks after it. *)
let rec iter_from f c i =
  if c <> 0 then
    if i = uses then iter_from f (stamps_next c) 0
    else
      let p = stamps_followed c i true in
      if p <> ended then begin
        f p;
        iter_from f c (i + 1)
      end

let iter_points f st =
  iter_from f st 0;
  f (stamps_folded st)

(* Waits for the use points of [a]'s stamps if [every], their write points
   otherwise, from the chunk [c]'s [i]th word on, with no closure: the walk
   is a host access's every wait. [a], whose collection frees the stamps, is
   an argument of every step, so it stays reachable through every wait and
   every read. *)
let rec wait_from (a : alloc) every c i =
  if c <> 0 && i = uses then wait_from a every (stamps_next c) 0
  else
    let p = if c = 0 then ended else stamps_followed c i every in
    if p <> ended then begin
      Dev.wait_point a.entry.stamps every p;
      wait_from a every c (i + 1)
    end

(* The walk, then the point folded into the head. *)
let wait_all (a : alloc) every =
  let st = a.entry.stamps in
  wait_from a every st 0;
  Dev.wait_point st every (stamps_folded st);
  ignore (Sys.opaque_identity a)

let wait_points m = wait_all m.alloc true
let wait_write m = wait_all m.alloc false

(* Whether the points [wait_from] waits for are done, from the chunk [c]'s
   [i]th word on, and [ok]: each point is asked, so that each device's work is
   committed and a point a lost device did not reach raises whatever point
   comes before it. *)
let rec reached_from (a : alloc) every c i ok =
  if c = 0 then ok
  else if i = uses then reached_from a every (stamps_next c) 0 ok
  else
    let p = stamps_followed c i every in
    if p = ended then ok
    else
      let ok = Dev.reached_point p && ok in
      reached_from a every c (i + 1) ok

let reached_all (a : alloc) every =
  let st = a.entry.stamps in
  let ok = reached_from a every st 0 true in
  let ok = Dev.reached_point (stamps_folded st) && ok in
  ignore (Sys.opaque_identity a);
  ok

let reached_points m = reached_all m.alloc true
let reached_write m = reached_all m.alloc false

(* Whether [f] holds of each point that follows its uses, of the chunk [c] from
   its [i]th word on and of the chunks after it. *)
let rec all_from f c i =
  c = 0
  ||
  if i = uses then all_from f (stamps_next c) 0
  else
    let p = stamps_followed c i true in
    p = ended || (f p && all_from f c (i + 1))

let uses_done m =
  let st = m.alloc.entry.stamps in
  all_from Dev.is_done st 0 && Dev.is_done (stamps_folded st)

let check_points st = iter_points Dev.check st

(* Raises [Lost] if [m]'s memory, or [m] itself as a borrow, is a lost
   device's. *)
let[@inline] check_owner m =
  let d = m.dev in
  if Dev.is_lost d then Dev.raise_lost d;
  let o = m.alloc.owner in
  if o != d && Dev.is_lost o then Dev.raise_lost o

(* Raises [Lost] for a use of [m] that depends on every point of its stamps. *)
let[@inline] check m =
  check_owner m;
  check_points m.alloc.entry.stamps

(* Whether [f] holds of each keep point of the chunk [c] from its [i]th word
   on, and of the chunks after it: the points of work that uses the memory
   unordered, which no access follows and the memory's return waits for. *)
let rec all_kept f c i =
  c = 0
  ||
  if i = uses then all_kept f (stamps_next c) 0
  else f (stamps_keep c i) && all_kept f c (i + 1)

(* Whether every point of [st] has settled, its keep points included. *)
let reached st = all_from Dev.settled st 0 && all_kept Dev.settled st 0

(* Tokens and release lists *)

(* A token on a release list, or [no_token] if the list's count is zero: its
   device's slot was freed. *)
external token : int -> released -> int -> int -> int -> token
  = "caml_rig_token"

external no_token : unit -> token = "%identity"

(* Under the device's lock: the node at the front of a list's hand, which a
   drain routes next, taking the list into the hand when it is empty, or [0] for
   none; and the front node's free, once its record is routed. The token's count
   is then its record's, for the route to pass on or to take away ({!Dev.paid}).
   A node keeps its record reachable until then. *)
external release_front : int -> int = "caml_rig_release_front" [@@noalloc]
external release_pop : int -> unit = "caml_rig_release_pop" [@@noalloc]

(* Counts one object more among what a list's device owes ({!Dev.section-owed}),
   unless it left its slot: whether it did. *)
external owe : int -> bool = "caml_rig_owe" [@@noalloc]

(* Counts one object less on a list that counts others. *)
external owe_less : int -> unit = "caml_rig_owe_less" [@@noalloc]
external node_record : int -> released = "caml_rig_node_record" [@@noalloc]
external released_any : int -> bool = "caml_rig_released_any" [@@noalloc]

(* The bytes a list's tokens hold that its looks have not found live: those of
   tokens made since the cycle end before its last look. *)
external release_unconfirmed : int -> int = "caml_rig_release_unconfirmed"
[@@noalloc]

(* The bytes a list's tokens hold of those made in the cycle before the ones
   [release_unconfirmed] read, as of its last look. *)
external release_oldest : int -> int = "caml_rig_release_oldest" [@@noalloc]

(* Completes a major cycle if a list's tokens made since a major cycle last
   ended and not yet collected hold the ceiling's multiple of the larger of a
   token's bytes and the bound it paces by: the list, the bytes, the room and
   the live bytes a marking found ([try_token]). It may run the collector, so it
   is never [[@@noalloc]]. *)
external release_complete : int -> int -> int -> int -> unit
  = "caml_rig_release_complete"

(* The ceiling's multiple, and the allocations that completed or joined a major
   cycle for it ("The ceiling" below). *)
external ceiling_set : int -> unit = "caml_rig_ceiling_set" [@@noalloc]
external ceiling_count : unit -> int = "caml_rig_ceiling_cycles" [@@noalloc]

(* Whether either list holds records, or [ended_linked] would answer [true]:
   the conditions of a drain that C holds, read in one call. *)
external lists_due : int -> int -> bool = "caml_rig_lists_due" [@@noalloc]

(* Whether a token was collected onto the list of a device whose stop
   returned, or a stop returned, since the last call that answered [true]. *)
external ended_linked : unit -> bool = "caml_rig_ended_linked" [@@noalloc]

(* Asks the next drain to drain those devices again. *)
external ended_rearm : unit -> unit = "caml_rig_ended_rearm" [@@noalloc]
let no_token = no_token ()
let page = Rig_edge_primitive.page_bytes ()

(* The host's heap *)

external heap_init : int -> int -> unit = "caml_rig_heap_init"
external heap_reserve : int -> int -> bool = "caml_rig_heap_reserve" [@@noalloc]

type bytes_ba =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

(* Smaller ones of a line or more start on one (rig_heap.c), so threads that
   write pieces of whole lines share none: on fudge (Core Ultra 5 235) a 64³
   float32 product, one 16-column sliver a thread, took 2.4 us with its
   output 16 bytes past a line against 1.7 on one. *)
external heap_bytes : int -> int -> bytes_ba = "caml_rig_heap_bytes"
external heap_end : bytes_ba -> unit = "caml_rig_heap_end" [@@noalloc]
external heap_footprint : int -> int = "caml_rig_heap_footprint" [@@noalloc]
external heap_drop : unit -> unit = "caml_rig_heap_drop"
external heap_trim : int -> unit = "caml_rig_heap_trim"
external heap_release : int -> unit = "caml_rig_heap_release" [@@noalloc]
external heap_made : int -> unit = "caml_rig_heap_made" [@@noalloc]
external heap_refuse : int -> unit = "caml_rig_heap_refuse" [@@noalloc]
external heap_held : unit -> int = "caml_rig_heap_held" [@@noalloc]
external heap_live : unit -> int = "caml_rig_heap_live" [@@noalloc]
external heap_confirmed : unit -> int = "caml_rig_heap_confirmed" [@@noalloc]

external ba_address : ('a, 'b, 'c) Bigarray.Array1.t -> int
  = "caml_rig_bigarray_address"
[@@noalloc]

(* Host buffers of at least this many bytes start on a page, so devices can map
   them: a mapping takes whole pages, which another buffer's memory must not
   share. Aligning costs up to a page of slack, at most a quarter of the buffer.
   The heap keeps these for reuse once collected. *)
let aligned_from = Int.max (64 * 1024) (4 * page)

(* The ceiling's multiple until [set_ceiling] changes it ("The ceiling" below),
   set as the heap starts, before any allocation can reach it. *)
let ceiling_bounds = 50
let () = heap_init aligned_from ceiling_bounds

(* Counts a value rig lets go of that may hold memory the collector returns,
   once it is gone: a submission's keep, an image, a borrowed host buffer's
   bytes, a staging half's buffer. Each place that lets one go counts it, so
   that a later round of the out-of-memory ladder collects again
   ([collect]). The finalisers' runs count too (rig_heap.c). A program's
   own drops, such as a [Rig.Buffer.free], count for no round: the ladder's
   first collection follows them. *)
external let_go : unit -> unit = "caml_rig_let_go" [@@noalloc]

external let_go_count : unit -> int = "caml_rig_let_go_count" [@@noalloc]

(* Memory records *)

let is_io_memory (e : entry) =
  match e.backing with
  | Io_memory _ -> true
  | Driver_memory _ | Kept _ -> false

let entry_ids = Atomic.make 0

let entry ?(access = Read_write) ~room owner backing bytes stamps =
  {
    id = Atomic.fetch_and_add entry_ids 1;
    owner;
    backing;
    bytes;
    access;
    stamps;
    maps = [];
    unmaps = 1;
    pages = Unasked;
    proxy = 0;
    reached = false;
    room;
    cached_at = 0;
  }

let no_entry = entry ~room:0 Dev.host (Kept Nothing) 0 0

(* Claim words *)

let outside = 1

(* A generation's low bit is set iff its buffers admit only reads: the first
   one of memory that admits only reads, which no take raises. Each buffer
   carries its generation, so it carries its access in no word of its
   own. *)
let admits g : access = if g land 1 = 1 then Read else Read_write
let first_generation (e : entry) = if e.access = Read then 1 else 0

let one_claim = 2
let one_hold = 1 lsl 32

external claim_retry : buffer -> unit = "caml_rig_claim_add" [@@noalloc]

(* One compare-and-set in OCaml: with one domain running, the runtime's is a
   plain store, which a C take's locked one is not. A retry, after another
   domain's claim beat it or while a take or free holds the word, loops in
   C, since an OCaml loop's back edge polls. *)
let[@poll error] claim_add b =
  let a = b.mem.alloc in
  let w = Atomic.Loc.get [%atomic.loc a.count] in
  if
    not
      (w >= 0
      && Atomic.Loc.compare_and_set [%atomic.loc a.count] w (w + one_claim))
  then claim_retry b;
  (* A claim through a borrow counts on its lease too, which an unborrow
     waits on, as C's claims do ([lease_take] in rig_memory.c). *)
  match b.mem.lease with
  | Lease l ->
      ignore (Atomic.Loc.fetch_and_add [%atomic.loc l.lease_count] 1 : int)
  | Unleased -> ()

external claim_drop : buffer -> unit = "caml_rig_claim_drop" [@@noalloc]

(* The claim word of a new lifetime of [e] that keeps [keep]: outside the
   claims for the caller's bigarray and an io library's region. Only an io
   library's region admits only reads, so no take reaches such memory. *)
let claim_word keep (e : entry) =
  let reached =
    match keep with
    | Bigarray _ -> true
    | Nothing | Heap _ -> (
        match e.backing with
        | Io_memory _ -> true
        | Driver_memory _ | Kept _ -> false)
  in
  if reached then outside else 0

(* A take or free holds the word for one C call: the mark waits it out. *)
let rec mark_outside (a : alloc) =
  let w = Atomic.Loc.get [%atomic.loc a.count] in
  if w < 0 then begin
    Domain.cpu_relax ();
    mark_outside a
  end
  else if
    w land outside = 0
    && not (Atomic.Loc.compare_and_set [%atomic.loc a.count] w (w lor outside))
  then mark_outside a

(* Leases *)

(* The count a lease's end adds, past every count of claims; C's LEASE_END. *)
let lease_end = 1 lsl 40
let lease_ended m =
  match m.lease with
  | Unleased -> false
  | Lease l -> Atomic.Loc.get [%atomic.loc l.lease_count] >= lease_end

(* Host memory's size is its bigarray's, other memory's its entry's:
   [no_entry], of no bytes, for memory of no bytes. *)
let keep_size keep (e : entry) =
  match keep with
  | Heap ba -> Bigarray.Array1.dim ba
  | Bigarray ba -> Bigarray.Array1.size_in_bytes ba
  | Nothing -> e.bytes

let make ?(keep = Nothing) ?(host = -1) ?(address = -1) ?(handle = 0n) dev
    entry =
  let alloc =
    {
      owner = dev;
      host;
      count = claim_word keep entry;
      generation = first_generation entry;
      why = "";
      entry;
      token = no_token;
      keep;
      size = keep_size keep entry;
    }
  in
  { dev; host; address; handle; alloc; lease = Unleased }

let memory_of ~lease alloc dev ~host ~address ~handle =
  { dev; host; address; handle; alloc; lease }

(* Where [r] lies, which its driver made. *)
let locate (Region { m; r; mapped; _ }) =
  let module D = (val m) in
  match (r, mapped) with
  | Some r, _ | None, Maps r -> D.locate r
  | None, (Never | No_room) ->
      invalid_arg "Rig: a region its driver did not make"

(* Whether the driver's call that makes [r] returned it into rig's record. *)
let made (Region { r; mapped; _ }) =
  match (r, mapped) with
  | Some _, _ | None, Maps _ -> true
  | None, (Never | No_room) -> false

(* Allocation events *)

(* The host's buffers reserve against its budget in the heap, which counts
   them; a device's count is its own. *)
let allocated d = if d == Dev.host then heap_held () else d.live.used

let note d =
  if Profile.enabled () then
    Profile.record
      (Allocation
         { device = d; time = Rig_clock.now (); allocated = allocated d })

(* Driver calls *)

type memory_kind = Rig_edge.memory = Device | Pinned | Mapped

(* Gives back a region [d] allocated or mapped, an io region or an image
   ([Dev.give]), and counts it gone. A record whose driver's call made nothing
   gives back nothing and counts nothing. *)
let free_region d (Region { m; h; r; mapped; _ }) =
  match (r, mapped) with
  | None, (Never | No_room) -> Dev.Given
  | Some r, _ | None, Maps r ->
      let module D = (val m) in
      Dev.give d Dev.Any D.free h r

(* [give] calls [Fun.id I.free r], which is [I.free r], with no closure. *)
let free_io d (Io_region (m, r)) =
  let module I = (val m) in
  Dev.give d Dev.Faults Fun.id I.free r

(* The image the driver's calls returned into [l], if any. *)
let image_of l =
  match (l.answer, l.laid) with
  | Ok (Rig_edge.Loaded i), _ | _, Some i -> Some i
  | (Ok (Place _) | Error _), None -> None

(* Linked code is unmapped once its record is collected. The image is read in
   place: nothing allocates between the release's take and the driver's call,
   where an exception would lose the image. *)
let unload_now d = function
  | Loaded l -> (
      let module D = (val l.m) in
      match (l.answer, l.laid) with
      | Ok (Rig_edge.Loaded i), _ | _, Some i ->
          Dev.give d Dev.Any D.unload l.h i
      | (Ok (Place _) | Error _), None -> Dev.gave d)
  | Linked _ -> Dev.gave d

(* The budget memory of [kind] on [d] counts in. Pinned memory is [d]'s own
   where the host addresses [d]'s memory, and host memory elsewhere. *)
type budget = Device_budget | Host_budget | No_budget

let budget_of d = function
  | Device | Mapped -> Device_budget
  | Pinned -> if Dev.reaches Dev.host d then Device_budget else Host_budget

(* The budget [e] counts in: memory a library or a keeper frees counts in
   none, and memory its driver did not make in none, since its allocation gave
   its room back. *)
let entry_budget (e : entry) =
  match e.backing with
  | Driver_memory { memory; region; _ } when made region ->
      budget_of e.owner memory
  | Driver_memory _ | Io_memory _ | Kept _ -> No_budget

let owns (e : entry) = entry_budget e = Device_budget

let account (a : alloc) =
  match entry_budget a.entry with
  | Host_budget -> Dev.host
  | Device_budget | No_budget -> a.owner

(* The bytes of rig's word, by which it orders memory (rig.mli's Order). *)
let word = Dev.word_bytes

(* [n] rounded up to whole words: the bytes rig asks a driver for, so that
   the memory of a buffer of [n] bytes runs on to whole words, and that the
   host's budget counts. [alloc_entry] refuses an [n] within a word of
   [max_int]. *)
let whole n = (n + word - 1) land -word

(* The unit of the last of [granules] from at most [n] bytes, a word if none
   is. *)
let rec unit_of n u = function
  | (from, g) :: gs when from <= n -> unit_of n g gs
  | _ -> u

(* [granted d n] is the bytes [d]'s driver takes for a region of [n] bytes:
   [n] in whole words, then in whole units of its granules ([Rig_edge.facts]).
   A size within a unit of [max_int] takes [max_int], which no budget admits.
   Its walk of the granules polls, so an entry keeps its count ([room]) for
   the steps that must not. *)
let granted (d : device) n =
  let n = whole n in
  let u = unit_of n word d.granules in
  if n > max_int - u then max_int else (n + u - 1) land -u

(* The device whose budget [d]'s memory of [kind] counts in, and the bytes a
   buffer of [n] bytes of it counts there: on the host, what the heap takes
   ([host_buffer]); in a device's, what its driver takes; in the host's,
   whole words ([new_counted]). *)
let budget_device ?(memory = Device) d =
  if d == Dev.host then d
  else
    match budget_of d memory with
    | Host_budget -> Dev.host
    | Device_budget | No_budget -> d

(* The bytes a buffer of [n] bytes of [d]'s memory of [kind] counts in its
   budget ([Rig.allocation]). *)
let counts d kind n =
  if d == Dev.host then heap_footprint n
  else
    match budget_of d kind with
    | Host_budget -> whole n
    | Device_budget | No_budget -> granted d n

let allocation ?(memory = Device) d n =
  if n < 0 then invalid_argf "Rig.allocation: %d bytes is negative" n;
  counts d memory n

(* Gives back [room] bytes of the budget memory of [d] counts in. *)
let give_room d budget room =
  match budget with
  | Device_budget ->
      let l = d.live in
      Lock.hold l.lock;
      l.used <- l.used - room;
      Lock.release l.lock
  | Host_budget -> heap_release room
  | No_budget -> ()

(* Gives back the room taken for memory that was never made. *)
let refuse_room d budget room =
  match budget with
  | Host_budget -> heap_refuse room
  | Device_budget | No_budget -> give_room d budget room

(* Releases *)

(* The queue [q] of releases with [p] at the value [v], after the releases
   of [v] or less. A release at the end, as one at the submitted value
   nearly always is, takes a cons. One before others, such as a release at
   the submitted value after an unmap of a word at the next value
   ([retire_locked]), rebuilds the queue. *)
let insert (front, back) v p =
  let rec last = function
    | [ (v, _) ] -> v
    | _ :: rest -> last rest
    | [] -> min_int
  in
  let latest = match back with (v, _) :: _ -> v | [] -> last front in
  if front == [] then ([ (v, p) ], [])
  else if v >= latest then (front, (v, p) :: back)
  else
    let before, after =
      List.partition (fun (v', _) -> v' <= v) (front @ List.rev back)
    in
    (before @ ((v, p) :: after), [])

(* Puts [p] after the work that may use it without naming it. Reading the
   submitted value under the lock keeps the queue's values ordered. *)
let append_pending (d, p) =
  let l = d.live in
  l.pending <- insert l.pending (Dev.submitted d) p

(* A release may reach a device whose stop returned after that stop's drain: a
   drain took it while the device was live, and the loss then refused its
   driver's call. No call on the device is due, so the next drain of any device
   drains it. The stop's return is read after the release is stored: a stop that
   returns later has its drain to come, which finds the release. *)
let defer d p =
  Dev.protect d append_pending (d, p);
  if Dev.stop_returned d then ended_rearm ()

(* No release: what a take of releases is when it finds none. *)
let no_pending = Free no_entry

(* [waits d p given] is [given], [d]'s release [p] having gone back. One that
   did not waits among [d]'s pending releases, after the others, until [d]
   stopped ([Dev.give]). A caller that makes [p] makes it only for a release
   that did not go back, so a free allocates none. *)
let waits d p (given : Dev.given) =
  (match given with Given -> () | Later -> defer d p);
  given

(* The address [a] if it is off a multiple of [align]. *)
let off align = function
  | Some a when a land (align - 1) <> 0 -> Some a
  | Some _ | None -> None

(* The first address of [l] off a multiple of [align], if any. *)
let misplaced align (l : Rig_edge.location) =
  match off align l.address with Some a -> Some a | None -> off align l.host

(* Why the [n]-byte region at [l] breaks the facts [d]'s driver states, if it
   does. *)
let breaks d kind n (l : Rig_edge.location) =
  if d.host_addresses && l.host = None then
    Some
      "a region without a host address, where its driver states the host \
       addresses its memory"
  else if kind = Mapped && l.host = None then
    Some "Mapped memory without a host address for its window"
  else
    match misplaced d.alignment l with
    | Some a ->
        Some
          (Printf.sprintf
             "%d bytes placed at 0x%x, off the alignment of %d its driver \
              states"
             n a d.alignment)
    | None -> None

(* A new entry of [n] bytes of [d]'s memory of [kind], whose memory is not
   made yet ([make_memory]), and so lies nowhere. An io device's memory has no
   kind. *)
let fresh_entry d (kind : memory_kind) n ~room =
  let backing =
    match d.kind with
    | Driver { m; h; rid } ->
        Driver_memory
          {
            memory = kind;
            region = Region { m; h; rid; r = None; mapped = Never };
            location = { address = None; host = None; handle = 0n };
          }
    | Io -> invalid_arg "Rig: an io device makes no memory"
    | Host -> invalid_arg "Rig: the host's memory has no driver"
  in
  entry ~room d backing n (stamps_new ())

(* Whether [e]'s memory is made: a new entry's is once its driver's call
   returned it into the entry's record. *)
let made_memory (e : entry) =
  match e.backing with
  | Driver_memory { region; _ } -> made region
  | Io_memory _ | Kept _ -> true

(* The driver's call that makes the memory of the new entry [e]. It stores
   the driver's answer in [e]'s record as it is, allocating nothing, then
   where the region lies. A region that breaks the facts its driver states is
   taken out of the record and freed, and faults the device, as a fault of
   its driver's [alloc] does. *)
let make_region (e : entry) =
  match e.backing with
  | Driver_memory ({ memory; region = Region c; _ } as b) -> (
      let module D = (val c.m) in
      c.r <- D.alloc c.h memory (whole e.bytes);
      match c.r with
      | None -> ()
      | Some r -> (
          let l = D.locate r in
          match breaks e.owner memory e.bytes l with
          | None -> b.location <- l
          | Some why ->
              c.r <- None;
              D.free c.h r;
              raise (D.Fault why)))
  | Io_memory _ | Kept _ -> ()

(* Makes the memory of [d]'s new entry [e] in a counted call, so an exception
   once the driver's call returned leaves the memory recorded where [e]'s free
   finds it, and one in [make_region] is one in the driver's call, which loses
   the device with the region still recorded. *)
let make_memory d (e : entry) =
  match e.backing with
  | Driver_memory _ -> Dev.counted d Dev.Any make_region e
  | Io_memory _ | Kept _ -> ()

let drop_stamps (e : entry) = if e.stamps <> 0 then stamps_unref e.stamps

(* Words *)

(* Takes one of [p]'s [n] word unmaps for a mapping about to be made and
   stores [q] as [l]'s pending releases, in one step: whether no other
   change of the count came first. *)
let[@poll error] record_held l q p n =
  Atomic.Loc.compare_and_set [%atomic.loc p.live.word_unmaps] n (n + 1)
  && begin
    l.pending <- q;
    true
  end

(* [record_held] until it takes an unmap: false once [p]'s slot is freed and
   no mapping is left, when its points are done and its word may be gone. *)
let rec hold_word l q p =
  let n = Atomic.Loc.get [%atomic.loc p.live.word_unmaps] in
  n > 0 && (record_held l q p n || hold_word l q p)

(* Takes the first device off {!Dev.unmapped}: the list it headed, or [] once
   the list is empty. *)
let rec take_unmapped () =
  match Atomic.get Dev.unmapped with
  | [] -> []
  | _ :: rest as l ->
      if Atomic.compare_and_set Dev.unmapped l rest then l else take_unmapped ()

let give_word () = function
  | p :: _ ->
      (match p.live.word_region with
      | Some (Region { m; h; r = Some r; _ }) ->
          let module D = (val m) in
          ignore (Dev.give_uncounted p Dev.Any D.free h r : Dev.given)
      | Some (Region { r = None; _ }) | None -> ());
      true
  | [] -> true

(* Gives back the unmapped words one at a time, each taken and freed with the
   thread's signals blocked ([Dev.batch]). A device whose slot was freed has
   stopped, so its driver is called at once, and its word is no object it
   counts. A word is taken off the list before its free, so a free that raises
   reaches the drain's caller and the word is not freed again
   ({!Rig_edge.Driver}); the rest wait for the next drain. *)
let give_words () =
  if Atomic.get Dev.unmapped != [] then
    Dev.batch take_unmapped give_word () ~stop:[]

(* A mapping of a word whose pair is not decided waits among its device's
   pending releases at [at_stop], which only its stop's drain reaches. *)
let at_stop = max_int

(* Under [d]'s lock: records [m], [d]'s mapping of [p]'s word about to be
   made, among [d]'s pending releases until its stop, with one of [p]'s word
   unmaps, unless [p]'s unmaps ended: whether it recorded it. The queue is
   made first, and the unmap's count and the store that records it are one
   step. Raises [Lost] once [d]'s stop returned, as its drain may have given
   back its pending releases. *)
let record_word_locked (d, ((_, p) as m)) =
  let l = d.live in
  if Dev.stop_returned d then Dev.raise_lost d;
  hold_word l (insert l.pending at_stop (Unmap_word m)) p

let record_word d m = Dev.protect d record_word_locked (d, m)

(* The queue [q] without the release [Unmap_word m]. *)
let without (front, back) m =
  let other = function _, Unmap_word m' -> m' != m | _ -> true in
  (List.filter other front, List.filter other back)

(* Under [d]'s lock: takes [m] out of [d]'s pending releases, whether it was
   there. *)
let take_word_map ((d : device), m) =
  let l = d.live in
  let front, back = l.pending in
  let there = function _, Unmap_word m' -> m' == m | _ -> false in
  (List.exists there front || List.exists there back)
  && begin
    let front, back = without l.pending m in
    l.pending <- (if front == [] then (List.rev back, []) else (front, back));
    true
  end

let settled_words d made retired =
  let l = d.live in
  let q = match made with Some m -> without l.pending m | None -> l.pending in
  let q = if fst q == [] then (List.rev (snd q), []) else q in
  match retired with
  | Some r -> insert q (Dev.next_value d) (Unmap_word r)
  | None -> q

external reraise : exn -> 'a = "%reraise"

(* Gives back [d]'s mapping [r] of [p]'s word now, or later ([waits]). A
   free that raises is not run again ([Dev.give]), so [p]'s count drops
   before the exception passes on, with nothing allocated first. *)
let unmap_word d ((r, p) as m) : Dev.given =
  match free_region d r with
  | Given ->
      Dev.word_unmapped p;
      Given
  | Later -> waits d (Unmap_word m) Later
  | exception e ->
      Dev.word_unmapped p;
      reraise e

let word_map_of x = Dev.protect (fst x) take_word_map x

let unmap_taken (d, m) (_ : bool) =
  ignore (unmap_word d m : Dev.given);
  false

(* Gives back [d]'s mapping [m] of a word that [record_word] recorded, if
   [d]'s stop's drain did not take it first, taken and given back with the
   thread's signals blocked ([Dev.batch]). *)
let drop_word d m = Dev.batch word_map_of unmap_taken (d, m) ~stop:false

(* Returns the host memory [keep] to the host's heap now, where its collection
   would: a view that outlives it holds the bytes until its own. The caller's
   bigarray stays the caller's. *)
let end_keep = function Heap ba -> heap_end ba | Nothing | Bigarray _ -> ()

(* Gives [e]'s region back to its driver, and its bytes to their keeper; or
   later ([waits]). *)
let give_back (e : entry) : Dev.given =
  let d = e.owner in
  let given =
    match e.backing with
    | Driver_memory { region; _ } ->
        (* An entry counts from its record on, made or not. *)
        if made region then free_region d region else Dev.gave d
    | Io_memory region -> free_io d region
    | Kept keep ->
        end_keep keep;
        let_go ();
        Dev.gave d
  in
  match given with
  | Given ->
      drop_stamps e;
      let budget = entry_budget e in
      give_room d budget e.room;
      if budget = Device_budget then note d;
      Given
  | Later -> waits d (Give e) Later

(* Releases the mapping [mp] now if its mapper ran all the work submitted so
   far, which is then all that could use it, and is [Later] if not. An
   orphaned device maps its parent's copy of the memory, never the child's:
   the child is done with it without calling its driver. *)
let unmap_now mp : Dev.given =
  let d = mp.on in
  let v = Dev.submitted d in
  if Dev.orphaned d then Given
  else if (Dev.is_lost d && not (Dev.stopped d)) || Dev.word d < v then Later
  else free_region d mp.map

(* Notes one of [e]'s unmaps done, and gives [e] back after the last. *)
let entry_unmapped (e : entry) : Dev.given =
  if Atomic.Loc.fetch_and_add [%atomic.loc e.unmaps] (-1) = 1 then give_back e
  else Given

(* Gives back [d]'s mapping [r] of [e] now, or later ([waits]). Memory counts
   its mappings and goes back to its driver at the last unmap: until then a
   mapper's driver may still name its pages, and a driver that maps host
   memory by its address would hand them to new memory at that address. *)
let give d r e : Dev.given =
  match free_region d r with
  | Given -> entry_unmapped e
  | Later -> waits d (Unmap (r, e)) Later

(* The keys of mappings in their devices' tables. *)
let map_ids = Atomic.make 0

(* Takes the note [id] out of [d]'s mappings. *)
let forget_note (d, id) =
  d.live.mapped <- Int_map.remove id d.live.mapped

(* Releases [maps], the mappings of [e] that [free_entry] took, each once its
   mapper ran the work that could use it, then takes [e] out of the mapper's
   table. The note stays while the unmap runs: a drain that finds it leaves
   the mapping, which [e.maps] no longer holds, to this free. A loop of its
   own, so a free builds no closure. [e] outlives the loop: [free_entry]
   holds its own unmap. *)
let rec release_maps (e : entry) = function
  | [] -> ()
  | mp :: maps ->
      (match unmap_now mp with
      | Given -> ignore (entry_unmapped e : Dev.given)
      | Later ->
          ignore (waits mp.on (Unmap (mp.map, e)) Later : Dev.given));
      Dev.protect mp.on forget_note (mp.on, mp.id);
      release_maps e maps

(* A mapping belongs to whichever call takes it out of [e.maps] under the
   owner's lock: [free_entry] takes them all, a Stopped mapper's drain its own
   ([take_back]). *)
let free_entry (e : entry) =
  (* No mapping is made of dead memory: one seen gone stays gone. *)
  let maps =
    if e.maps == [] then []
    else begin
      let l = e.owner.live in
      Lock.hold l.lock;
      let maps = e.maps in
      e.maps <- [];
      Lock.release l.lock;
      maps
    end
  in
  release_maps e maps;
  entry_unmapped e

(* Under [e]'s owner's lock: ends a hold of [mp], and takes [mp] out of [e]'s
   mappings once no lease holds it and rig does not keep it: whether it took
   it. A mapping that [e]'s free or its device's stop took is [e]'s no
   more. *)
let end_hold_locked ((e : entry), mp) =
  List.memq mp e.maps
  && begin
    mp.holds <- mp.holds - 1;
    mp.holds = 0 && (not mp.kept)
    && begin
      e.maps <- List.filter (fun mp' -> mp' != mp) e.maps;
      true
    end
  end

(* The entry of the lease's mapping [mp], which the hold ended took out of its
   mappings if it was the last, or [no_entry]. *)
let last_hold w mp =
  match Weak.get w 0 with
  | Some (e : entry) when Dev.protect e.owner end_hold_locked (e, mp) -> e
  | Some _ | None -> no_entry

(* Ends a hold of [d]'s mapping [mp] of [e], once [d] ran the work submitted
   before the lease ended, and gives the mapping back after the last ([give]).
   The hold counts apart from the mapping, which may wait. Nothing allocates
   between the mapping's take and its give, where an exception would lose it:
   its note in [d]'s table goes after, as [release_maps]'s does. *)
let end_hold d w mp : Dev.given =
  match last_hold w mp with
  | e when e == no_entry -> Dev.gave d
  | e -> (
      Dev.paid d;
      match give d mp.map e with
      | given ->
          Dev.protect d forget_note (d, mp.id);
          given
      | exception x ->
          Dev.protect d forget_note (d, mp.id);
          reraise x)
  | exception e ->
      Dev.paid d;
      reraise e

let key n kind =
  let k = match kind with Device -> 0 | Pinned -> 1 | Mapped -> 2 in
  (n * 4) + k

(* Memory the cache never takes: io memory, host memory a device borrowed,
   which returns to its keeper once its uses are reached, memory another PCI
   function reaches, which may still write it, and memory its driver did not
   make. *)
let uncached (e : entry) =
  e.reached
  ||
  match e.backing with
  | Driver_memory { region; _ } -> not (made region)
  | Io_memory _ | Kept _ -> true

let mark_reached (e : entry) =
  Dev.protect e.owner (fun (e : entry) -> e.reached <- true) e

let cache_key (e : entry) =
  match e.backing with
  | Driver_memory { memory; _ } -> key e.bytes memory
  | Io_memory _ | Kept _ -> invalid_arg "Rig: io or kept memory in a cache"

(* Bigarrays over memory *)

external proxy_new : unit -> int = "caml_rig_proxy_new"
external proxy_drop : int -> bool = "caml_rig_proxy_drop" [@@noalloc]

let make_proxy (e : entry) =
  if e.proxy = 0 then e.proxy <- proxy_new ();
  e.proxy

let proxy (e : entry) = Dev.protect e.owner make_proxy e

(* Windows *)

let window (a : alloc) =
  match a.entry.backing with
  | Driver_memory { memory = Mapped; location = { host = Some w; _ }; _ } -> w
  | Driver_memory _ | Io_memory _ | Kept _ -> -1

let stored (a : alloc) f x =
  match a.entry.backing with
  | Driver_memory { region = Region { m; h; _ }; _ } ->
      let module D = (val m) in
      Dev.stores a.owner D.flush h f x
  | Io_memory _ | Kept _ -> f x

(* Whether a bigarray over [e]'s memory may be reachable, which keeps the memory
   from reuse and from its free. Once none is, the proxy is freed. *)
let[@poll error] viewed (e : entry) =
  if e.proxy = 0 then false
  else if proxy_drop e.proxy then begin
    e.proxy <- 0;
    false
  end
  else true

(* The major cycles the collector ended so far. *)
external cycles : unit -> int = "caml_rig_cycles" [@@noalloc]

(* The cell of [c]'s [i]th entry from its oldest. *)
let[@inline] place (c : cached) i =
  (c.first + i) land (Array.length c.entries - 1)

let oldest (c : cached) = c.entries.(c.first)

(* Makes [a], which holds [c]'s entries from its first cell, [c]'s array, in one
   step. *)
let[@poll error] regrown (c : cached) a =
  c.entries <- a;
  c.first <- 0

(* The entries of [e]'s key in its owner's cache, with room for one more. A
   key's array allocates only as it grows past the most entries it held, so
   a drain of a size cached before allocates nothing. The owner's lock is
   held. *)
let cache_room (e : entry) =
  let l = e.owner.live and k = cache_key e in
  let c =
    match Int_map.find k l.cache with
    | c -> c
    | exception Not_found ->
        let c = { entries = [||]; first = 0; n = 0 } in
        l.cache <- Int_map.add k c l.cache;
        c
  in
  let n = c.n in
  if n = Array.length c.entries then begin
    let a = Array.make (Int.max 8 (2 * n)) no_entry in
    for i = 0 to n - 1 do
      a.(i) <- c.entries.(place c i)
    done;
    regrown c a
  end;
  c

(* Puts [e], of [w] bytes, in [l]'s cache, at the end of [c], stamped with the
   cycles ended. *)
let[@poll error] put l (c : cached) (e : entry) w =
  e.cached_at <- cycles ();
  c.entries.(place c c.n) <- e;
  c.n <- c.n + 1;
  l.cached <- l.cached + w

(* Puts [e] in its owner's cache, for reuse. The owner's lock is held. *)
let cache (e : entry) =
  let c = cache_room e in
  put e.owner.live c e e.room

(* Under the owner's lock: the oldest entry of [c], which holds one, taken out
   of [l]'s cache, in one step. Its key stays bound. *)
let[@poll error] take_oldest l (c : cached) =
  let e = c.entries.(c.first) in
  c.entries.(c.first) <- no_entry;
  c.first <- place c 1;
  c.n <- c.n - 1;
  l.cached <- l.cached - e.room;
  e

(* Puts [e] among [l]'s retiring memory at [n], its end. *)
let[@poll error] retire l (e : entry) n =
  l.retiring.(n) <- e;
  l.nretiring <- n + 1

(* Puts [e] among its owner's retiring memory. The owner's lock is held. *)
let retire_entry (e : entry) =
  let l = e.owner.live in
  let n = l.nretiring in
  if n = Array.length l.retiring then begin
    let a = Array.make (Int.max 8 (2 * n)) no_entry in
    Array.blit l.retiring 0 a 0 n;
    l.retiring <- a
  end;
  retire l e n

(* Under [e]'s owner's lock: puts an image's code memory in the cache unless the
   owner is lost, whose drain may have emptied its cache already: whether it
   did. *)
let cache_code (e : entry) =
  (not (Dev.is_lost e.owner))
  && begin
    cache e;
    true
  end

(* Whether [d] holds more than its budget in the memory that [e]'s counts in:
   [e] then returns to the driver, so a later allocation the budget refuses
   cannot reuse it. It skips the cache, never the wait: the driver gets [e]
   once every point of it is reached, [d]'s own included. *)
let over_budget d (e : entry) = owns e && d.live.used > d.budget

(* Routing collected records

   A drain routes the records of its device's list one at a time from the
   list's hand ({!release_front}), and judges its retiring memory one entry
   at a time. A record or entry is judged, stored in its home and taken out
   of the hand or the retiring memory in one section under the device's
   lock, so no other drain reads or frees it meanwhile. The store
   allocates first, so an exception leaves the record or the entry for the
   next drain. *)

(* Whether [d]'s collected [e] enters the cache now. *)
let cacheable d (e : entry) =
  (not (Dev.is_lost d))
  && (not (uncached e))
  && reached e.stamps
  && (not (viewed e))
  && not (over_budget d e)

(* Under [d]'s lock: routes the record at the front of [d]'s hand to its home
   and pops it: whether there was one. The record's home takes over the token's
   count, and a record without one gives it up. *)
let route_one d =
  let l = d.live in
  let n = release_front l.release in
  n <> 0
  && begin
    let homed =
      match node_record n with
      | Memory r when !r == no_entry -> false
      | Memory r when cacheable d !r ->
          cache !r;
          true
      | Memory r ->
          retire_entry !r;
          true
      | Image loaded ->
          append_pending (d, Unload loaded);
          true
      | Release h ->
          append_pending (d, Let_go h);
          true
      | Stamps st ->
          stamps_unref st;
          false
      | Unborrow (w, mp) ->
          append_pending (d, Unhold (w, mp));
          true
    in
    release_pop l.release;
    if not homed then Dev.paid d;
    true
  end

let rec route_released d = if Dev.protect d route_one d then route_released d

(* Holds

   The holds of {!Rig.Buffer.keep} go on one list of no device, so that any
   drain releases those collected, under [hold_lock]. Releasing them waits
   for no work: work holds no claim. *)

external release_list : unit -> int = "caml_rig_release_list"

external hold_token : int -> holds -> int -> int -> int -> token
  = "caml_rig_token"

external hold_record : int -> holds = "caml_rig_node_record" [@@noalloc]

(* Releases the hold [i] of [taken] on [a]'s memory if it is taken, in one
   step, so releases that run concurrently, on several domains or in a
   callback that interrupts another at [Weak.get]'s allocation, and a release
   that an asynchronous exception interrupts and a later drain runs again,
   release each hold once, and none returns before the hold has ended. *)
external unhold : Bytes.t -> int -> alloc -> lease -> unit
  = "caml_rig_claim_unhold"
[@@noalloc]

let hold_list = release_list ()
let hold_lock = Lock.create ()
let hold_token h = hold_token hold_list h 0 max_int (-1)

(* The hold of no buffer, which has nothing to release. *)
let no_hold = no_token

let unhold_all (h : holds) =
  for i = 0 to Weak.length h.allocs - 1 do
    match Weak.get h.allocs i with
    | Some a ->
        (* A lease collected is one no buffer can use any more. *)
        let l =
          match Weak.get h.leases i with Some l -> l | None -> Unleased
        in
        unhold h.taken i a l
    | None -> ()
  done

external token_link : token -> unit = "caml_rig_token_link" [@@noalloc]

(* The holds released, the token's record goes on the list now, and the
   next drain only frees its node. It takes no lock, so a callback may run it
   inside one. *)
let release_hold_now t h =
  unhold_all h;
  token_link t

(* Early release *)

(* Under [a]'s owner's lock, which a borrow's first entry takes too: puts
   [a]'s entry on the release list as [a]'s collection would, and lets go of
   the host memory [a] keeps. [kept] becomes [a]'s token: it releases the
   reference [a] took on the stamps once [a] is collected. Every reader of
   [a]'s entry checks its buffer live first, and [a]'s buffers are dead, but
   a walk of the stamps that began before keeps reading them. *)
let[@poll error] release_locked ((a : alloc), kept) =
  token_link a.token;
  a.token <- kept;
  a.keep <- Nothing

(* The token that releases the stamps [st] once collected, or [no_token] if
   [a]'s owner's list is closed: [a]'s memory then returns at its
   collection. *)
let stamps_token (a : alloc) st =
  stamps_ref st;
  match token a.owner.live.release (Stamps st) 0 max_int (-1) with
  | t ->
      if t == no_token then stamps_unref st;
      t
  | exception e ->
      stamps_unref st;
      raise e

(* Memory no device borrowed has no entry to wait for, so it returns at
   once. *)
let release_early (a : alloc) =
  let st = a.entry.stamps in
  if st = 0 then begin
    let keep = a.keep in
    Dev.protect a.owner release_locked (a, no_token);
    end_keep keep
  end
  else
    let kept = stamps_token a st in
    if kept != no_token then Dev.protect a.owner release_locked (a, kept)

(* Staging memory

   A device's staging halves are copy's, in its [live]; memory returns the
   buffers of free halves where it returns cached memory, as collected memory
   returns. *)

external buffer_free : buffer -> string -> int = "caml_rig_buffer_free"

(* Under [l]'s lock: the buffers of [l]'s free halves, taken out of them,
   each half's cursor back at its start, and the list made before the
   stores. *)
let take_free_halves l =
  Array.fold_left
    (fun bs (h : half) ->
      match h.buffer with
      | Some b when not h.held ->
          let bs = b :: bs in
          h.buffer <- None;
          h.names <- [];
          h.cursor <- 0;
          bs
      | Some _ | None -> bs)
    [] l.halves

(* Returns [b], a staging half's buffer that its half no longer holds, as
   [Rig.Buffer.free] returns memory: [b] is dead, and its memory goes back once
   the work that uses it is done, through its device's retiring memory, so a leg
   still queued on it finishes first. A half that a claim holds is left to its
   collection. The caller holds no lock. *)
let return_half b =
  if buffer_free b "freed" = 1 then begin
    release_early b.mem.alloc;
    let_go ()
  end

(* Returns [d]'s free staging halves ([return_half]). *)
let release_staging d =
  if Array.length d.live.halves > 0 then
    List.iter return_half (Dev.protect d take_free_halves d.live)

(* Under [hold_lock]: releases the holds at the front of the list's hand whose
   memory is live and pops them: whether there were any. *)
let release_hold () =
  let n = release_front hold_list in
  n <> 0
  && begin
    unhold_all (hold_record n);
    release_pop hold_list;
    owe_less hold_list;
    true
  end

let rec release_holds () =
  if Lock.protect hold_lock release_hold () then release_holds ()

type fate = Stays | Cached | Freed

(* What becomes of the retiring [e] of [d]. *)
let fate d ~lost ~free_lost (e : entry) =
  if viewed e then Stays
  else if lost then if free_lost && reached e.stamps then Freed else Stays
  else if uncached e || over_budget d e then
    if reached e.stamps then Freed else Stays
  else if reached e.stamps then Cached
  else Stays

(* Takes the retiring entry at [i] out of [l]'s, moving the last into its
   place. *)
let[@poll error] unretire l i =
  let last = l.nretiring - 1 in
  l.retiring.(i) <- l.retiring.(last);
  l.retiring.(last) <- no_entry;
  l.nretiring <- last

(* Moves the retiring entry [e] at [i], of [w] bytes, into [l]'s cache at
   the end of [c], in one step: as [put], then [unretire]. *)
let[@poll error] recache l (c : cached) (e : entry) w i =
  e.cached_at <- cycles ();
  c.entries.(place c c.n) <- e;
  c.n <- c.n + 1;
  l.cached <- l.cached + w;
  let last = l.nretiring - 1 in
  l.retiring.(i) <- l.retiring.(last);
  l.retiring.(last) <- no_entry;
  l.nretiring <- last

(* Under [d]'s lock: from the retiring entry [judged] on, caches each whose
   uses are reached, up to the first to free: whether there is one, at
   [judged]. Its judgement reads [freeing] at each entry, and [d]'s loss, a
   call, once per hold of the lock ([due_free]): both only ever become true,
   and a drain of another domain that restarts the pass meanwhile makes it
   judge entries again, never wrongly. A loss after the read is as one after
   a judgement, which the entry's free or its device's cache then meets. *)
let rec judged_from d lost =
  let l = d.live in
  let i = l.judged in
  i < l.nretiring
  &&
  let e = l.retiring.(i) in
  match fate d ~lost ~free_lost:l.freeing e with
  | Stays ->
      l.judged <- i + 1;
      judged_from d lost
  | Cached ->
      recache l (cache_room e) e e.room i;
      judged_from d lost
  | Freed -> true

let due_free d = judged_from d (Dev.is_lost d)

(* Under [d]'s lock: the first retiring entry to free from [judged] on,
   taken out with the last entry moved into its place, or [no_entry]. *)
let take_freed d =
  if not (due_free d) then no_entry
  else
    let l = d.live in
    let i = l.judged in
    let e = l.retiring.(i) in
    unretire l i;
    e

(* Under [l]'s lock: a pass starts at the first retiring entry, the second
   on a device found lost and Stopped. *)
let start_pass l = l.judged <- 0

let[@poll error] start_freeing l =
  l.freeing <- true;
  l.judged <- 0

let free_one _ e =
  ignore (free_entry e : Dev.given);
  true

let take_judged d = Dev.protect d take_freed d

(* Frees [d]'s retiring memory that is due, one entry at a time, each taken
   and freed with the thread's signals blocked, 64 at most under one mask
   ([Dev.batch]). A driver's free that waits unblocks signals for its wait:
   a signal then runs its handler there, and its exception ends the batch
   with the entry in hand. Otherwise a signal's exception lands between two
   frees, holding no entry. The exception from a wait, and another
   asynchronous one between a take and its free, such as a finaliser's, or
   a signal's on Windows, where no mask blocks it, leak the entry taken, or
   its room in the budget once the driver's free returned, which rig.mli's
   Errors lets them leak as "a region the call was moving to the cache or
   the driver". A pass that finds none to free, having cached what is due,
   blocks no signal. A pass's state is [d]'s, so the pass allocates
   nothing. *)
let judge d =
  if Dev.protect d due_free d then
    Dev.batch take_judged free_one d ~stop:no_entry

(* Releasing the cache *)

let cache_keys l = Int_map.fold (fun k _ ks -> k :: ks) l.cache []

(* A release takes a device's cached entries key by key, the oldest first,
   while its pick holds of them. A key's entries are in the order they entered
   the cache, so a pick of those cached before a cycle takes them all. Entries
   of one key share their owner and their kind of memory, so a pick of their
   kind answers alike for each. *)

(* Whether a release by [pick] takes the oldest entry of [c]. *)
let takes pick (c : cached) = c.n > 0 && pick (oldest c)

(* Under [l]'s lock: takes the oldest entry of [l]'s cache under the key [k] if
   [pick] takes it, or is [no_entry]. An empty key is unbound. *)
let take_picked (l, k, pick) =
  match Int_map.find k l.cache with
  | c when c.n = 0 ->
      l.cache <- Int_map.remove k l.cache;
      no_entry
  | c when takes pick c -> take_oldest l c
  | _ -> no_entry
  | exception Not_found -> no_entry

(* Waits for [d]'s value [v] on behalf of memory, never of [d]'s caller: a loss
   the wait finds is [d]'s alone, whose memory then returns once it stopped. *)
let memory_wait d v =
  try Dev.wait d v with Dev.Lost (d', _) when d' == d -> ()

(* Whether [d]'s work up to [v] is done, or [d] is lost: its frees then wait for
   its stop themselves. *)
let reached_or_lost d v = Dev.is_lost d || Dev.word d >= v

(* A release of the cached memory of [from] that [pick] holds of, once
   [from]'s work up to [upto] is done: the keys of [from]'s cache it has yet
   to walk, from the one it takes entries under. *)
type picking = {
  from : Def.device;
  pick : entry -> bool;
  upto : int;
  mutable keys : int list;
}

(* The next entry of the release [x] to free, or [no_entry]. Each entry
   [pick] holds of before the work is done is deferred on the way. *)
let rec next_picked x =
  match x.keys with
  | [] -> no_entry
  | k :: rest -> (
      let d = x.from in
      let e = Dev.protect d take_picked (d.live, k, x.pick) in
      if e == no_entry then begin
        x.keys <- rest;
        next_picked x
      end
      else if not (reached_or_lost d x.upto) then begin
        defer d (Free e);
        next_picked x
      end
      else e)

(* Frees the cached memory of [d] that [pick] holds of, one entry at a time,
   once [d]'s work up to [v] is done, and defers each free otherwise. Each
   entry is taken and freed or deferred with the thread's signals blocked,
   as [judge]'s are, and another asynchronous exception between the two
   leaks the entry taken, as there. A release from an empty cache blocks no
   signal. *)
let release_picked d pick v =
  match Dev.protect d cache_keys d.live with
  | [] -> ()
  | keys ->
      let x = { from = d; pick; upto = v; keys } in
      Dev.batch next_picked free_one x ~stop:no_entry

let any_picked (l, pick) =
  Int_map.fold (fun _ c found -> found || takes pick c) l.cache false

(* Frees what [pick] holds of in [d]'s cache once the work [d] was handed
   until now is done: at once if it is, after waiting for it when [wait] and
   [pick] holds of some, and otherwise each free is deferred until it is.
   The wait comes before any entry leaves the cache, so an exception in it,
   such as [Sys.Break], loses none. A lost device's cache waits for it to
   count as stopped. *)
let release_cache_if ~wait d pick =
  if (not (Dev.is_lost d)) || Dev.stopped d then begin
    let v = Dev.submitted d in
    if wait && (not (Dev.is_lost d)) && Dev.protect d any_picked (d.live, pick)
    then memory_wait d v;
    release_picked d pick v
  end

let every _ = true

(* [d]'s cached memory, or with [upto] only memory that counts in [d]'s budget
   until [d] holds at most [upto] bytes, the oldest first, freed as
   [release_cache_if] does. A count of what is left goes with the picks, so
   [upto] is for a release that never waits. *)
let release_cache ?upto ~wait d =
  match upto with
  | None -> release_cache_if ~wait d every
  | Some upto ->
      let held = ref d.live.used in
      release_cache_if ~wait d (fun e ->
          owns e && !held > upto
          && begin
            held := !held - e.room;
            true
          end)

(* A release that waits again ([waits]) waits whole: an unload's code memory
   waits inside it for the unload. *)
let run_pending d : pending -> Dev.given = function
  | Free e -> free_entry e
  | Give e -> give_back e
  | Unmap (r, e) as p -> (
      match waits d p (free_region d r) with
      | Given ->
          (* A [Later] from [e]'s owner leaves [e] on the owner's queue, so
             [d]'s walk goes on. *)
          ignore (entry_unmapped e : Dev.given);
          Given
      | Later -> Later)
  | Unload loaded as p -> (
      match waits d p (unload_now d loaded) with
      | Later -> Later
      | Given -> (
          let_go ();
          match loaded with
          | Loaded { code; _ } when !code == no_entry -> Given
          | Loaded { code; _ } when uncached !code || over_budget d !code ->
              free_entry !code
          | Loaded { code; _ } ->
              if Dev.protect !code.owner cache_code !code then Given
              else free_entry !code
          | Linked _ -> Given))
  | Unmap_word m -> unmap_word d m
  | Let_go _ ->
      let_go ();
      Dev.gave d
  | Unhold (w, mp) -> end_hold d w mp

(* A walk of a Stopped device's mappings ([give_maps]): the device, and the
   keys of the entries it maps that the walk has yet to take. *)
type mappings = { by : device; mutable ids : int list }

let undecided = { occupant = -1; way = -1; word_map = None }

(* The first of [pairs] from [i] that holds a mapping, or [-1]. *)
let rec first_mapped pairs i =
  if i >= Array.length pairs then -1
  else if Option.is_some (Array.unsafe_get pairs i).word_map then i
  else first_mapped pairs (i + 1)

(* Under [x.by]'s lock: takes the mapping of its first pair that holds one,
   as a release, emptying its cell, or empties its pairs after the last and
   is [no_pending]. *)
let pop_pair_map x =
  let l = x.by.live in
  match first_mapped l.pairs 0 with
  | -1 ->
      l.pairs <- [||];
      no_pending
  | i ->
      let p = Unmap_word (Option.get l.pairs.(i).word_map) in
      l.pairs.(i) <- undecided;
      p

let mapped_ids l = Int_map.fold (fun id _ ids -> id :: ids) l.mapped []

(* Takes the entry [id] out of those [d] maps, with [d]'s mapping of it, if
   it is there. *)
let pop_mapped (d, id) =
  match Int_map.find_opt id d.live.mapped with
  | Some _ as found ->
      forget_note (d, id);
      found
  | None -> None

(* Takes [mp] back out of [e]'s mappings: whether it was there. *)
let take_back ((e : entry), mp) =
  List.memq mp e.maps
  && begin
    e.maps <- List.filter (fun mp' -> mp' != mp) e.maps;
    true
  end

(* The mapping of the first entry of [x.ids] that [x.by] still maps and
   whose mapping the entry still holds, taken out of both, as a release, or
   [no_pending]. The release is made before the entry's take. *)
let rec take_mapped x =
  match x.ids with
  | [] -> no_pending
  | id :: rest -> (
      x.ids <- rest;
      match Dev.protect x.by pop_mapped (x.by, id) with
      | Some ((e, mp) as taken) ->
          let p = Unmap (mp.map, e) in
          if Dev.protect e.owner take_back taken then p else take_mapped x
      | None -> take_mapped x)

let pairs_of x = Dev.protect x.by pop_pair_map x

let give_mapping x p =
  ignore (run_pending x.by p : Dev.given);
  true

(* Gives back the Stopped [d]'s mappings of words and of memory that
   outlives it, one at a time, each taken and given back with the thread's
   signals blocked ([Dev.batch]): an asynchronous exception the mask holds
   off lands between two, and the next drain finds the rest. A Stopped
   device's pairs change no more ({!Submission}), so the walk over them
   ends. *)
let give_maps d =
  let x = { by = d; ids = [] } in
  Dev.batch pairs_of give_mapping x ~stop:no_pending;
  x.ids <- Dev.protect d mapped_ids d.live;
  Dev.batch take_mapped give_mapping x ~stop:no_pending

(* Moves what became due: retiring memory no bigarray reads and whose uses
   are reached enters the cache, or is freed if [d] is lost and counts as
   stopped, with its mappings and its cache. *)
let due d =
  let free_lost = Dev.is_lost d && Dev.stopped d in
  let l = d.live in
  if l.nretiring > 0 then begin
    Dev.protect d (if free_lost then start_freeing else start_pass) l;
    judge d
  end;
  if free_lost then begin
    give_maps d;
    release_picked d every (Dev.submitted d)
  end

(* Under [d]'s lock: takes the first of [d]'s pending releases if [w]
   reached its value, or is [no_pending]. *)
let take_due ((d : device), w) =
  let l = d.live in
  match l.pending with
  | (v, p) :: front, back when v <= w ->
      l.pending <- (if front == [] then (List.rev back, []) else (front, back));
      p
  | _ -> no_pending

(* The value up to which [d]'s releases are due: [d]'s word, none while it
   is lost and not Stopped, and all once it is Stopped, since it runs
   nothing, also no submit it never gave a value. *)
let due_at d =
  if not (Dev.is_lost d) then Dev.word d
  else if Dev.stopped d then max_int
  else -1

(* Under [d]'s lock: takes the first of [d]'s retired mappings among its
   pending releases whose value [w] reached, and leaves the others in
   order, or is [no_pending]. *)
let take_word ((d : device), w) =
  let l = d.live in
  let front, back = l.pending in
  let rec take before = function
    | (v, _) :: _ when v > w -> no_pending
    | (_, (Unmap_word _ as p)) :: rest ->
        l.pending <- (List.rev_append before rest, []);
        p
    | release :: rest -> take (release :: before) rest
    | [] -> no_pending
  in
  take [] (if back == [] then front else front @ List.rev back)

let due_of x = Dev.protect (fst x) take_due x
let word_of x = Dev.protect (fst x) take_word x

(* Runs [d]'s release [p]: whether it went back, so that a walk of [d]'s
   releases goes on. *)
let run_one ((d : device), _) p =
  match run_pending d p with Given -> true | Later -> false

(* Gives back [d]'s retired mappings of words whose waits its queue passed,
   one at a time, as [run_due] runs releases, and runs none of its other
   releases. A mapping that does not go back ends the walk: it waits again,
   since [d] was lost after [w] was read and nothing more of it goes back
   until its stop. *)
let give_retired d =
  if fst d.live.pending != [] then
    Dev.batch word_of run_one (d, due_at d) ~stop:no_pending

(* Unloads [d]'s image [l] now, then gives back its code memory, or does both
   later ([waits]). *)
let unload d l = ignore (run_pending d (Unload l) : Dev.given)

(* Runs [d]'s pending releases up to the value [w], one at a time, each
   taken and run with the thread's signals blocked ([Dev.batch]): an
   asynchronous exception the mask holds off lands between two. A release
   that does not go back ends the walk: it waits for [d]'s stop, as does the
   rest, since [d] was lost after [w] was read. It may be due at [w] again,
   and the walk would then take it back forever. *)
let run_due d w = Dev.batch due_of run_one (d, w) ~stop:no_pending

(* Runs the pending releases whose value [d] reached. *)
let due_pending d =
  match d.live.pending with
  | [], _ -> ()
  | (v, _) :: _, _ ->
      let w = due_at d in
      if w >= v then run_due d w

(* Drains [d]'s own list and what became due on it. *)
let drain_own d =
  if released_any d.live.release then route_released d;
  due d;
  due_pending d

let is_let_go = function _, Let_go _ -> true | _ -> false

(* Stores [q] as [l]'s pending releases and lets go of a value, in one
   step. *)
let[@poll error] dropped_let_go l q =
  l.pending <- q;
  let_go ()

let drop_let_go l =
  let front, back = l.pending in
  dropped_let_go l
    (List.filter (fun p -> not (is_let_go p)) (front @ List.rev back), [])

(* A forked child keeps nothing for an orphaned device: it routes the records
   the device's list gave and lets go of the values pending on it. Nothing
   else of the device runs, since it would call the parent's driver. *)
let forget d =
  let l = d.live in
  if released_any l.release then route_released d;
  let front, back = l.pending in
  if List.exists is_let_go front || List.exists is_let_go back then
    Dev.protect d drop_let_go l

(* Whether [l] has nothing to drain: no collected memory, nothing waiting for a
   value. A drain of an idle device allocates nothing. *)
let idle l =
  l.nretiring = 0
  && fst l.pending == []
  && not (released_any l.release)

(* The hook the next drain with work calls first, for rig's tests
   ({!Rig.on_drain}). *)
let draining : (unit -> unit) option Atomic.t = Atomic.make None

let on_drain f = Atomic.set draining (Some f)

(* Calls the hook once, unset first, so a drain inside it runs without it. *)
let run_hook () = Option.iter (fun f -> f ()) (Atomic.exchange draining None)

(* A lost device's memory returns once it has stopped, when it also gives up its
   own count: its slot is free once it owes nothing more ({!Dev.paid}). Every
   drain gives back the words that lost their last mapping, and first releases
   the holds collected and drains the devices whose stop returned and that have
   something to drain: no call on them is due, as a program makes none on a
   device it closed. *)
let rec drain d = if has_work d then drain_steps d

(* Whether [drain d] has anything to do: every condition its steps act on,
   [d]'s state for those of a device that is not Live. Most allocations find
   none: on fudge (Core Ultra 5 235) a drain with nothing to do took 147 of
   a host buffer's 968 instructions. *)
and has_work d =
  let l = d.live in
  lists_due hold_list l.release
  || l.nretiring <> 0
  || fst l.pending != []
  || Atomic.get Dev.unmapped != []
  || not (Dev.is_live d)

and drain_steps d =
  if Atomic.get draining != None then run_hook ();
  if released_any hold_list then release_holds ();
  if ended_linked () then drain_every_ended ();
  if Dev.orphaned d then forget d
  else begin
    if Dev.is_lost d && Dev.stopped d then release_staging d;
    if Dev.is_lost d || not (idle d.live) then drain_own d;
    if Dev.stop_returned d then Dev.protect d Dev.vacate d;
    give_words ()
  end

and drain_ended d = if Dev.stop_returned d && not (idle d.live) then drain d

(* The request was taken before the walk, so a drain that raises, at an
   allocation's asynchronous exception or a driver's free, asks again for
   the devices it leaves. The request goes first, as it allocates nothing. *)
and drain_every_ended () =
  match Dev.iter drain_ended with
  | () -> ()
  | exception e ->
      ended_rearm ();
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let () = Dev.answered := drain

(* The cache *)

(* Takes the latest entry [e] of [c], its [n]th, of [w] bytes, out of [l]'s
   cache into [r], in one step, so an exception leaves [e] in one of the two.
   The key then holds [n] entries. Every old use has settled, so [e]'s stamps
   are cleared: the new buffer has no dependencies on its memory's previous
   lifetime, an unordered use included. The token that takes [e], on the list
   [by], counts it from then on; [by] is 0 for an image's code, which counts
   itself. *)
let[@poll error] unput_into l (c : cached) n w (e : entry) r by =
  c.entries.(place c n) <- no_entry;
  c.n <- n;
  l.cached <- l.cached - w;
  stamps_reuse e.stamps by;
  r := e

(* Under [l]'s lock: the latest entry of the key [k] taken out of the cache
   into [r] ([unput_into]), or [no_entry]. *)
let take_cached_key (l, k, r, by) =
  match Int_map.find k l.cache with
  | c when c.n = 0 -> no_entry
  | c ->
      let n = c.n - 1 in
      let e = c.entries.(place c n) in
      unput_into l c n e.room e r by;
      e
  | exception Not_found -> no_entry

let take_cached d kind n (r, t) =
  let l = d.live in
  let by = if t == no_token then 0 else l.release in
  Lock.protect l.lock take_cached_key (l, key n kind, r, by)

(* Epochs

   A cached entry costs upkeep while it waits: the collector marks its records,
   about 40 words in 9 blocks, at every major cycle. On an M1 Max that was about
   120 ns a cycle: freeing a cache of 1,938 entries that a history of FFT sizes
   left saved 85 us a call, at 0.37 cycles a call. Making an entry again costs
   about 50 us: on an RTX 5000 Ada a 64 KiB allocation and free took 42 to 57
   us. Metal's is unmeasured.

   Keeping an entry until its next use is rent or buy. Returning it once its
   upkeep has paid for its remaking, after R / w cycles for a remaking R and an
   upkeep w a cycle, costs at most twice what knowing its next use would
   (Karlin, Manasse, McGeoch and Owicki, "Competitive Randomized Algorithms for
   Non-Uniform Problems", §3.1), and waiting f times as long costs at most
   1+max(f,1/f) times the best. Here R / w is 350 to 470 cycles. An entry that
   no allocation took through an epoch's length of whole cycles, 256, returns
   at the end of the epoch in which it reached that age, 257 to 512 cycles
   after it entered the cache, within twice R / w, so within 3 times the best.
   The clock is the collector's because the upkeep is paid per cycle. The
   host's kept buffers, whose upkeep is their memory alone, follow the same
   rule with two cycles in place of 256, at each cycle's end ([heap_over] in
   rig_heap.c).

   The first allocation once an epoch has ended takes the end, and returns on
   every device, of each key of its cache, the entries that no allocation took
   through the epoch's length of whole cycles ([idle]): the oldest, since reuse
   takes the latest. It looks in its own device's cache first, so an entry of
   its size serves it and does not return to be made again. Memory that
   allocations take within each epoch's length stays. Only allocations look at
   the clock: cycles advance mostly through allocation, and a program that
   submits without allocating keeps its cache until [free_cache]. *)

(* An epoch's cycles. *)
let epoch_cycles = 256

(* The epochs' clock: [length], an epoch's cycles, and [ends], the cycle at
   which the running epoch ends, [max_int] while a call returns what the cache
   held through the last one. The fields are atomic, so that [Atomic.Loc]'s
   primitives update them: [Atomic]'s operations are functions, which a compiler
   may leave as calls, and a call polls. *)
type clock = { mutable length : int; [@atomic] mutable ends : int [@atomic] }

let clock = { length = epoch_cycles; ends = cycles () + epoch_cycles }

(* The next epoch ends [length] cycles from the walk's end, so an entry that
   entered a cache during the walk stays a whole epoch. An end that [set_epoch]
   stored meanwhile stays. *)
let[@poll error] next_epoch () =
  let ends = cycles () + clock.length in
  ignore
    (Atomic.Loc.compare_and_set [%atomic.loc clock.ends] max_int ends : bool)

(* The entries that entered the cache before the last [n] whole cycles of the
   [now] ended: the cycle that ran as one entered is not whole. *)
let idle ~now n e = now - e.cached_at > n

let release_idle pick d =
  if d.live.cached > 0 then release_cache_if ~wait:false d pick

(* Once an epoch ended, returns what no allocation took from every device's
   cache through an epoch's length of whole cycles. The call that ends the
   epoch takes it alone: until [next_epoch], no cycle reaches its end. Nothing
   polls between the take and the handler, nor in [next_epoch], so an
   exception in the walk still starts the next epoch. *)
let return_idle () =
  let ends = clock.ends and now = cycles () in
  if
    now >= ends
    && Atomic.Loc.compare_and_set [%atomic.loc clock.ends] ends max_int
  then
    match Dev.iter (release_idle (idle ~now clock.length)) with
    | () -> next_epoch ()
    | exception e ->
        next_epoch ();
        Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* The running epoch ends [n] cycles from now at the latest. *)
let rec sooner n =
  let ends = clock.ends and by = cycles () + n in
  if
    by < ends
    && not (Atomic.Loc.compare_and_set [%atomic.loc clock.ends] ends by)
  then sooner n

let set_epoch n =
  if n < 1 then invalid_argf "Rig.set_cache_epoch: %d cycles" n;
  let before = Atomic.Loc.exchange [%atomic.loc clock.length] n in
  sooner n;
  before

(* The out-of-memory ladder *)

(* Four tries with a round ([reclaim_round]) between each two, as rig.mli's
   Reclamation states, and the size check before any round in [alloc_entry].
   The collector meanwhile runs at a pace set by each allocation's token,
   against the room left in its device's budget ([pace] in rig_heap.c). *)
let rounds = 4

(* Whether the bytes [e] gives back count in the budget of [pool], the host or a
   device: its own memory's, or those of the host's bigarray it keeps, which a
   device borrowed. *)
let charged pool (e : entry) =
  match (entry_budget e, e.backing) with
  | Device_budget, _ -> e.owner == pool
  | Host_budget, _ | No_budget, Kept (Heap _) -> Dev.is_host pool
  | No_budget, _ -> false

(* What devices hold of the memory charged to a budget: the bytes they cache,
   which return without a wait, and, the newest first, the bytes of each memory
   that work holds back with the points it waits for. *)
type held = { cached : int; back : (int * int list) list }

(* The points of [st] not settled, its keep points included ([reached]). *)
let unsettled st =
  let points = ref [] in
  let add p =
    if not (Dev.settled p) then points := p :: !points;
    true
  in
  ignore (all_from add st 0 && all_kept add st 0 : bool);
  !points

(* Under [d]'s lock: [held] and what [d] holds of [pool]'s memory. It holds back
   the returns deferred until its own work is done, and its collected memory,
   until the points of any device in its stamps settle. Memory a bigarray reads
   waits for a collection, which no work brings. *)
let held_by ((d : device), pool, held) =
  let l = d.live in
  let bytes e =
    match e.backing with Kept _ -> heap_footprint e.bytes | _ -> e.room
  in
  let add back e points =
    if charged pool e then (bytes e, points) :: back else back
  in
  let deferred back (v, p) =
    let points = [ Point.make d.index v ] in
    match p with
    | Free e | Give e | Unmap (_, e) -> add back e points
    | Unload (Loaded { code; _ }) -> add back !code points
    | Unload (Linked _) | Unmap_word _ | Let_go _ | Unhold _ -> back
  in
  let retiring back e =
    if viewed e || not (charged pool e) then back
    else add back e (unsettled e.stamps)
  in
  let cached _ c n =
    if takes (charged pool) c then n + (c.n * (oldest c).room) else n
  in
  let front, rest = l.pending in
  let back = List.fold_left deferred held.back front in
  let back = List.fold_left deferred back (List.rev rest) in
  let back =
    Array.fold_left retiring back (Array.sub l.retiring 0 l.nretiring)
  in
  { cached = Int_map.fold cached l.cache held.cached; back }

let held_of pool =
  let held = ref { cached = 0; back = [] } in
  let look d =
    if (not (Dev.is_lost d)) || Dev.stopped d then
      held := Dev.protect d held_by (d, pool, !held)
  in
  look Dev.host;
  Dev.iter look;
  !held

(* Waits for the points of the memory [back], the oldest first, until [lacking]
   of its bytes wait for no work. Each point is of work already handed over,
   whose own waits are for work handed over before it, so their order is free. A
   device's loss ends its wait: what its points hold returns once it stopped.
   The caller holds no lock. *)
let rec wait_back lacking = function
  | (bytes, points) :: back when lacking > 0 ->
      List.iter
        (fun p ->
          if not (Dev.settled p) then
            let d = Dev.of_index (Point.index p) in
            if not (Dev.is_lost d) then memory_wait d (Point.value p))
        points;
      wait_back (lacking - bytes) back
  | _ -> ()

let room_of pool = pool.budget - allocated pool

(* Waits for work that holds back memory charged to [pool]'s budget: where the
   budget is [short] of [need] bytes, for what brings them, or for nothing if
   all of it would not, and otherwise, the driver having refused, for all. *)
let wait_held pool ~short need =
  let room = room_of pool in
  if not (short && room >= need) then begin
    let { cached; back } = held_of pool in
    let lacking = need - room - cached in
    let all = List.fold_left (fun n (bytes, _) -> n + bytes) 0 back in
    if not short then wait_back max_int (List.rev back)
    else if lacking <= all then wait_back lacking (List.rev back)
  end

(* Drains every device, the host included. *)
let drain_all () =
  drain Dev.host;
  Dev.iter drain

let () = Dev.drain_all := drain_all

(* [collect]'s mark before a ladder's first collection: no count. *)
let never_collected = -1

(* A round's collection, then a drain of every device: always the ladder's
   first, since a program may have dropped buffers since any earlier one,
   and later ones only once rig let go of a value or a finaliser ran
   ([let_go]) since the ladder's last began. Only those make memory
   unreachable that the last collection may have missed, such as a buffer
   that a collected submission's keep held, or one a finaliser held, which
   is unreachable only once the finaliser has run. [seen] is the count read
   before the ladder's last collection, [never_collected] before its first;
   the result is the one for the next round. *)
let collect seen =
  let n = let_go_count () in
  if n = seen then seen
  else begin
    Gc.full_major ();
    drain_all ();
    n
  end

(* Frees every cached memory on any device that is charged to [pool]'s budget
   once its device's handed work is done, waited for; for the host, its kept
   buffers too. *)
let release_charged pool =
  if Dev.is_host pool then heap_drop ();
  Dev.iter (fun d -> release_cache_if ~wait:true d (charged pool))

(* A round of the ladder for [need] bytes of [pool]'s budget, [0] for those its
   driver refused. It first frees the cached memory ([release_charged]). From
   the second round free staging memory returns, a device's pool gives back what
   its queues grew into and the memory its driver's [trim] frees, such as CUDA's
   graphs, which hold the GPU's memory outside any budget, and a collection
   ([collect]) finds the memory unreachable since. The driver's [retire] waits
   for a free_cache, as it may shrink memory that code the driver did not set up
   relies on. Then the round waits for the work that holds memory back
   ([wait_held]), last, so that it finds what the round itself released, and
   every device drains, which returns collected memory to its cache and runs the
   unmaps that hold it. The last round frees that cache too, as no other
   follows. [seen] and the result are [collect]'s. *)
let reclaim_round pool need round seen =
  let short = need > 0 && room_of pool < need in
  release_charged pool;
  let seen =
    if round < 2 then seen
    else begin
      drain_all ();
      release_staging Dev.host;
      Dev.iter release_staging;
      if not (Dev.is_host pool) then Dev.trim_queues pool;
      collect seen
    end
  in
  wait_held pool ~short need;
  drain_all ();
  if round = rounds - 1 then begin
    release_charged pool;
    drain_all ()
  end;
  seen

(* A round may find [d] lost, such as by a fault its wait finds. Its memory
   returns only once its close has stopped it, so the allocation raises the
   loss. What a round's trim gave back that queued work still reads, such as a
   CUDA graph whose launches are queued, returns once that work completes, so
   from the second round the allocation waits for [pool]'s submitted work before
   it tries. Here a loss ends that wait; CUDA's allocation would wait for the
   same memory with nothing to end it. *)
let rec reclaim_from d pool need n f round seen =
  if round >= rounds then raise (Dev.Out_of_memory (d, n));
  let seen = reclaim_round pool need round seen in
  if round >= 2 && (not (Dev.is_host pool)) && not (Dev.is_lost pool) then
    memory_wait pool (Dev.submitted pool);
  if Dev.is_lost d then Dev.raise_lost d;
  match f () with
  | Some x -> x
  | None -> reclaim_from d pool need n f (round + 1) seen

let reclaiming d ~pool ~need n f =
  reclaim_from d pool need n f 1 never_collected

(* A driver's entry raises [Invalid_argument] for a function that needs more
   than the device offers, which loses nothing. *)
let entry_scope = Dev.Any_but [%extension_constructor Invalid_argument]

(* [image] stays reachable until the driver's calls return: its collection
   unloads [i], whose function a driver may still be compiling, as Metal does.
   The driver's prepares make what is slow first, each a wait of at most
   [still_ms] under the scope that loses nothing: a signal's exception there
   ends the resolve with the device kept, and the next resolve waits for what
   they started. The prepare that answers [true] asks for the entry inside its
   count, as a counted call under the entry's scope nested in it, which
   blocks no signal again: a made entry pays one mask. A function the device
   has no memory for is asked again after each round of the ladder. What the
   driver makes for the entry is [i]'s, which [image]'s record holds, so an
   exception once the call returned leaves it to the unload. *)
let kernel_entry image f =
  match image.loaded with
  | Linked c ->
      (* The host knows neither a function's parameters nor a limit on its
         threads. *)
      Option.map
        (fun code ->
          { Rig_edge.code; launch = 0n; params = None; threads = None })
        (Host_code.entry c f)
  | Loaded l ->
      let module D = (val l.m) in
      let i =
        match image_of l with
        | Some i -> i
        | None -> invalid_arg "Rig: an image its driver did not make"
      in
      let d = image.idev in
      let ask () = Dev.counted d entry_scope (fun () -> D.entry i f) () in
      let made still_ms =
        if D.prepare i f ~still_ms then Some (ask ()) else None
      in
      let rec first () =
        match Dev.counted d Dev.Faults made Dev.still_ms with
        | Some answer -> answer
        | None -> first ()
      in
      let again () =
        match ask () with
        | Rig_edge.Entry e -> Some (Some e)
        | Absent -> Some None
        | No_memory _ -> None
      in
      let e =
        match first () with
        | Rig_edge.Entry e -> Some e
        | Absent -> None
        | No_memory n -> reclaiming d ~pool:d ~need:0 n again
      in
      ignore (Sys.opaque_identity image);
      e

(* [image] stays reachable until the driver's call returns, as for an entry.
   What the driver starts is [i]'s, which its unload releases. Only a fault
   loses the device: a prepare changes nothing a launch reads, so an
   exception from it, such as an allocation's, loses nothing. It waits for
   nothing, so its answer is dropped: the resolve waits. *)
let kernel_prepare image f =
  match image.loaded with
  | Linked _ -> ()
  | Loaded l ->
      let module D = (val l.m) in
      let i =
        match image_of l with
        | Some i -> i
        | None -> invalid_arg "Rig: an image its driver did not make"
      in
      let start () = D.prepare i f ~still_ms:0 in
      ignore (Dev.counted image.idev Dev.Faults start () : bool);
      ignore (Sys.opaque_identity image)

(* The growth of [d]'s queues a submission asks at round [round] of the
   ladder, after a Short of [lacked] bytes, or 0. Every answer takes a round,
   so a submission asks at most [rounds] times whatever its room answers. A
   round reclaims the host's budget too: a driver may grow its queues in
   pinned memory, which counts there; its collection is the device's round's
   when that one let go of nothing. Only a driver's room answers that its
   queues grow. [seen] is [collect]'s. *)
let grow_queues d ~round ~lacked ~seen =
  if round > rounds then raise (Dev.Out_of_memory (d, lacked));
  match d.kind with
  | Driver { m; h; _ } -> (
      let module D = (val m) in
      match Dev.counted d Dev.Any D.grow h with
      | Rig_edge.Grown -> (round + 1, lacked, seen)
      | Short n ->
          if round >= rounds then raise (Dev.Out_of_memory (d, n));
          let seen = reclaim_round d 0 round seen in
          let seen = reclaim_round Dev.host 0 round seen in
          (round + 1, n, seen))
  | Io | Host -> invalid_argf "Rig: %s has no queues to grow" d.name

(* Allocation *)

let room d = Int.max 0 (d.budget - d.live.used)

(* Where an allocation's entry is recorded before a try takes it from the
   cache or asks the driver: in a token of the try's own, which gives the
   entry back once collected, or as the code memory of an image, whose unload
   gives it back. *)
type home = Token | Code of entry ref

(* The ceiling

   On several domains, OCaml 5.5 may complete far fewer major cycles than the
   pace asks for: it starts marking only at a minor collection, which domains
   that allocate little OCaml rarely run, and drops the work owed beyond two
   cycles. On fudge, 16 domains each dropping a 32 MiB buffer a call completed
   one cycle in 300 calls, with 200 GiB dropped. One domain may too, where it
   holds below about a tenth of the program's heap, at any size, such as a
   worker beside a main domain that holds a model: the runtime sizes the work
   its buffers bring by its own heap, while a cycle marks every domain's.

   So once a device's buffers made since a major cycle last ended and not yet
   collected hold [ceiling_bounds] times the larger of a buffer's bytes and an
   amount, the allocation completes a cycle first ([release_complete] for
   tokens, [heap_bigarray] in rig_heap.c for host buffers). The amount is the
   pace's bound without the buffers of its size, over bytes a marking found
   live, so that garbage waiting for a sweep under a stall does not raise it.
   Buffers that die young leave the count at the minor collection that returns
   them. Domains due at once join the same cycle, and none waits for another's
   finalisers, which each domain runs at its next poll.

   [ceiling_bounds] sits above what domains loading live buffers leave in the
   count while cycles complete as the pace asks, as the amount trails the load
   by three cycles: up to about 24 amounts for one domain at the 3.4 charges a
   cycle of a main domain, and 36 for two on one device, where the program's
   heap and live buffers set the amount at about a buffer's bytes. 50 is 2.1 and
   1.4 times those. *)

let set_ceiling k =
  if k < 1 then invalid_arg "Rig.set_ceiling: multiple below 1";
  ceiling_set k

let ceiling_cycles = ceiling_count

(* The token of a try at [n] bytes of [d]'s memory of [kind], whose record holds
   the entry the try takes, none yet. It paces the collector by the [n] bytes,
   which a cached entry of the try's key has too, against the budget the memory
   counts in. Memory the host's budget counts, a discrete GPU's [Pinned] memory,
   is the host's: it takes the room the host's budget has left beside the heap,
   and the live bytes host buffers pace by, so a GPU nearly full of its own
   memory does not hold dropped pinned memory back from collection. Memory the
   host shares, [Pinned] memory by its kind and a device's own memory where its
   driver states the host addresses all of it, takes [d]'s room and its live
   bytes: those it holds outside its cache, less those of its tokens that its
   list's last look did not find live ([release_unconfirmed]), as host buffers
   count theirs. Counted as live, a cache of gigabytes would raise the pace's
   bound by a share of them, and dropped results would wait for a cycle while
   fresh ones are allocated. Dropped memory not yet collected would raise it by
   a share of itself: garbage G, up to three bounds of r (heap + live + G),
   could reach 3r / (1 - 3r) times the heap and live bytes, 7.3 at the default
   ratio, where three bounds of r (heap + live) are 0.88. The ceiling
   ([release_complete]) also leaves out the tokens of the cycle before those, as
   host buffers' [heap_confirmed] lags [heap_live] a cycle, so that its amount
   counts only bytes a marking found live: under a stall that cycle's garbage
   waits for a sweep, and counted, the garbage the ceiling lets through would
   raise the ceiling with itself. Read without the lock, the difference may be
   off by what other domains allocate, cache or free between the reads, which
   changes only how soon the collector runs; the floor at 0 keeps the sign that
   says the host shares the memory. A driver that states nothing gives its
   device's memory a host address only for Polled with a transport, which this
   paces as the device's own: the pace then differs from the one the host
   address implies, which changes how soon the collector runs, never a result.
   Raises [Lost] if [d]'s list is closed, as it is once [d] has stopped. *)
let try_token d kind n r =
  let l = d.live in
  let room, live, confirmed =
    if budget_of d kind = Host_budget then
      ( Int.max 0 (Dev.host.budget - heap_held ()),
        heap_live (),
        heap_confirmed () )
    else
      let shared = kind = Pinned || d.host_addresses in
      if not shared then (room d, -1, -1)
      else
        let live = l.used - l.cached - release_unconfirmed l.release in
        (room d, Int.max 0 live, Int.max 0 (live - release_oldest l.release))
  in
  release_complete l.release n room confirmed;
  let t = token l.release (Memory r) n room live in
  if t == no_token then Dev.raise_lost d;
  t

(* Where a try at [n] bytes of [d]'s memory of [kind] records the entry it
   takes, and the token that holds it, [no_token] for an image's code. *)
let slot d kind n = function
  | Token ->
      let r = ref no_entry in
      (r, try_token d kind n r)
  | Code r -> (r, no_token)

(* Records in [r] the new entry [e], which counts among what [d] owes by its
   token [t], or by itself as an image's code, in one step: whether it did. The
   count refuses an image's code once [d] left its slot. *)
let[@poll error] record_new d r t (e : entry) =
  (t != no_token || owe d.live.release)
  && begin
    r := e;
    true
  end

(* Links [t] and takes [e], an image's code that its driver made no memory for,
   out of [r] with its stamps and its count, in one step. The image's own count
   remains. *)
let[@poll error] let_go_unmade r t (e : entry) =
  token_link t;
  r := no_entry;
  owe_less e.owner.live.release;
  if e.stamps <> 0 then stamps_unref e.stamps

(* Lets go of what a try recorded in [r] with [t] and returns to nobody: [t]
   puts its entry on its list now, as its collection would, so the next drain
   gives back what the entry holds and its device frees its slot without
   waiting for a collection. As an image's code, an entry its driver made no
   memory for leaves the image and its stamps go; made code memory is the
   image's. *)
let let_go_try (r, t) =
  let e = !r in
  if t == no_token && e != no_entry && not (made_memory e) then
    let_go_unmade r t e
  else token_link t

(* A memory record over the entry [e] of [d], with its token [t]. [Mapped]
   memory has no host address in it: the host reaches its window only
   inside rig's writes ([window]). *)
let of_entry d (e : entry) t =
  let m =
    match e.backing with
    | Driver_memory { memory = Mapped; location = l; _ } ->
        make ?address:l.address ~handle:l.handle d e
    | Driver_memory { location = l; _ } ->
        make ?host:l.host ?address:l.address ~handle:l.handle d e
    | Io_memory _ | Kept _ -> make d e
  in
  m.alloc.token <- t;
  m

(* A new entry within the budget memory of [kind] counts in, recorded in [r]
   before its memory is made, or [no_entry] if the budget or the driver
   refuses it. Its room is taken before the driver is asked, so two domains'
   allocations never both fit the last room, and given back if the driver
   makes nothing. Once the driver's call returned the memory into the entry's
   record, the room is the entry's, which gives it back with the memory: an
   exception then leaves both to the entry's free. The take of the room and
   the host's count of made memory are each marked by the store after them,
   with nothing that polls between, for the handler. *)
let new_counted d kind n ((r, t) as s) =
  let budget = budget_of d kind in
  let room = ref 0 and taken = ref false and counted = ref false in
  if Dev.is_host d then no_entry
  else
    match
      room := if budget = Device_budget then granted d n else whole n;
      (match budget with
      | Device_budget ->
          let l = d.live in
          Lock.hold l.lock;
          if l.used + !room <= d.budget then begin
            l.used <- l.used + !room;
            taken := true
          end;
          Lock.release l.lock
      | Host_budget -> taken := heap_reserve !room Dev.host.budget
      | No_budget -> taken := true);
      if not !taken then no_entry
      else begin
        let e = fresh_entry d kind n ~room:!room in
        if not (record_new d r t e) then begin
          drop_stamps e;
          Dev.raise_lost d
        end;
        make_memory d e;
        if budget = Host_budget && made_memory e then begin
          heap_made !room;
          counted := true
        end;
        if made_memory e then e
        else begin
          refuse_room d budget !room;
          taken := false;
          no_entry
        end
      end
    with
    | e -> e
    | exception x ->
        (* The handler's first steps: a call there that polls could take a
           second exception first. *)
        let e = !r in
        if not !taken then ()
        else if e == no_entry || not (made_memory e) then
          refuse_room d budget !room
        else if budget = Host_budget && not !counted then heap_made !room;
        let bt = Printexc.get_raw_backtrace () in
        let_go_try s;
        Printexc.raise_with_backtrace x bt

(* One try at [n] bytes of [d]'s memory of [kind], recorded in [home] before it
   takes the memory: from its cache, else from its driver within the budget.
   Idle memory returns ([return_idle]) after the try looks in the cache, so the
   cache keeps for it an entry of its size that stayed idle, and before it asks
   the driver, so the memory returned makes room. A try that takes none lets go
   of its record, as one does whose return of idle memory raises. *)
let try_entry d kind n home () =
  let ((_, t) as s) = slot d kind n home in
  let e = take_cached d kind n s in
  (match return_idle () with
  | () -> ()
  | exception x ->
      let bt = Printexc.get_raw_backtrace () in
      let_go_try s;
      Printexc.raise_with_backtrace x bt);
  if e != no_entry then Some (e, t)
  else
    let e = new_counted d kind n s in
    if e != no_entry then begin
      note d;
      Some (e, t)
    end
    else begin
      let_go_try s;
      None
    end

(* [n] bytes of [d]'s memory of [kind], through the ladder of the budget it
   counts in once refused. *)
let laddered d kind n home =
  match try_entry d kind n home () with
  | Some e -> e
  | None ->
      let pool = if budget_of d kind = Host_budget then Dev.host else d in
      reclaiming d ~pool ~need:(counts d kind n) n (try_entry d kind n home)

let alloc_entry d kind n home =
  let limit =
    match budget_of d kind with
    | Device_budget -> d.budget
    | Host_budget -> Dev.host.budget
    | No_budget -> max_int
  in
  if n > max_int - word || counts d kind n > limit then
    raise (Dev.Out_of_memory (d, n));
  drain d;
  laddered d kind n home

let alloc d kind n =
  let e, t = alloc_entry d kind n Token in
  of_entry d e t

let code_entry d n (l : _ loading) = fst (alloc_entry d Device n (Code l.code))
let reserve n () = if heap_reserve n Dev.host.budget then Some () else None

(* The ladder's attempt at [n] reserved bytes of the heap, stored in [made]
   by the step that makes them. *)
let bytes n made () =
  match made := heap_bytes n Dev.host.budget with
  | () -> Some ()
  | exception Stdlib.Out_of_memory -> None

(* What every host buffer of no bytes keeps: nothing to free. *)
let empty = Bigarray.Array1.create Bigarray.char Bigarray.c_layout 0
let empty_keep = Heap empty

(* The claim word and first generation of host memory: its entry is
   [no_entry] until a device borrows it. *)
let host_count = claim_word empty_keep no_entry
let host_generation = first_generation no_entry

(* A buffer over all of the host memory at [addr] that keeps [keep]: its
   records in one allocation once inlined, beside [keep]'s. *)
let[@inline] host_records keep addr n =
  let alloc =
    {
      owner = Dev.host;
      host = addr;
      count = host_count;
      generation = host_generation;
      why = "";
      entry = no_entry;
      token = no_token;
      keep;
      size = n;
    }
  in
  let mem =
    {
      dev = Dev.host;
      host = addr;
      address = addr;
      handle = 0n;
      alloc;
      lease = Unleased;
    }
  in
  { mem; offset = 0; length = n; generation = host_generation }

let host_buffer n =
  drain Dev.host;
  if n = 0 then host_records empty_keep (ba_address empty) 0
  else begin
    (* What the C library is asked for, up to a page more ([heap_size] in
       rig_heap.c), must fit an [int]. *)
    if n > max_int - page then raise (Dev.Out_of_memory (Dev.host, n));
    return_idle ();
    let footprint = heap_footprint n in
    (* The reservation of what the buffer takes of the heap, whose refusal
       names [n], the allocation's bytes. The finaliser of the bytes' array
       gives it back from the step that makes them, and until then these
       handlers: nothing polls between. A refusal of the C library runs the
       ladder, holding the reservation through its rounds, which stores the
       bytes in [made] as it makes them; [made] is made under a handler
       too, so the first try allocates nothing. *)
    if not (heap_reserve footprint Dev.host.budget) then
      reclaiming Dev.host ~pool:Dev.host ~need:footprint n (reserve footprint);
    let ba =
      match heap_bytes n Dev.host.budget with
      | ba -> ba
      | exception Stdlib.Out_of_memory -> (
          match ref empty with
          | exception x ->
              heap_refuse footprint;
              raise x
          | made -> (
              match
                reclaiming Dev.host ~pool:Dev.host ~need:0 n (bytes n made)
              with
              | () -> !made
              | exception x ->
                  if !made == empty then heap_refuse footprint;
                  raise x))
    in
    host_records (Heap ba) (ba_address ba) n
  end

(* Borrows *)

(* Records the entry [e] and its token [t] in [a], in one step. *)
let[@poll error] set_entry (a : alloc) e t =
  a.entry <- e;
  a.token <- t

let make_entry (a : alloc) =
  if a.entry == no_entry then begin
    let d = a.owner in
    let e = entry ~room:(whole a.size) d (Kept a.keep) a.size (stamps_new ()) in
    let t = token d.live.release (Memory (ref e)) 0 max_int (-1) in
    if t == no_token then begin
      stamps_unref e.stamps;
      Dev.raise_lost d
    end;
    set_entry a e t
  end

let ensure_entry (a : alloc) = Dev.protect a.owner make_entry a

(* [d]'s located mapping among [maps], if any: a loop of its own, so looking
   builds no closure. *)
let rec map_on d = function
  | [] -> None
  | mp :: maps -> if mp.on == d && mp.located then Some mp else map_on d maps

(* [d]'s located mapping of [e], if any. *)
let find_map ((e : entry), d) = map_on d e.maps

(* What takes a mapping: a borrow's lease, which holds it until the lease
   ends, or rig, which keeps it until its memory returns or its device is
   Stopped: one of rig's staging, of its array of timeline words, or of memory
   the host does not page that a copy reaches ([reach_kept]). *)
type purpose = Hold | Keep

(* Takes [mp] for [how], under its memory's owner's lock. *)
let take mp = function
  | Hold -> mp.holds <- mp.holds + 1
  | Keep -> mp.kept <- true

(* [d]'s located mapping of [e] taken for [how], if any. *)
let find_taken ((e : entry), d, how) =
  match map_on d e.maps with
  | Some mp as found ->
      take mp how;
      found
  | None -> None

(* Counts a mapping in [e] and stores [maps] as [e]'s mappings, in one
   step. *)
let[@poll error] counted_map (e : entry) maps =
  ignore (Atomic.Loc.fetch_and_add [%atomic.loc e.unmaps] 1 : int);
  e.maps <- maps

(* Counts [mp] in [e] and adds it to [e]'s mappings. The list is made
   first. *)
let add_map ((e : entry), mp) = counted_map e (mp :: e.maps)

(* Notes [mp], [d]'s mapping of [e], among [d]'s, unless [d]'s stop returned,
   whose drains may have given back its mappings already: whether it noted
   it. *)
let note_mapped (d, (e : entry), mp) =
  (not (Dev.stop_returned d))
  && begin
    d.live.mapped <- Int_map.add mp.id (e, mp) d.live.mapped;
    true
  end

(* What became of a mapping once made: located, beaten by another mapping
   of its device, which it then gives back, or taken out of its memory's
   mappings by its device's drain once Stopped, which gave it back. *)
type settled = Located | Beaten of mapping | Taken

(* Locates [mp] at [at] by [by], taken for [how], in one step. *)
let[@poll error] located mp at by how =
  mp.at <- at;
  mp.by <- by;
  mp.located <- true;
  match how with Hold -> mp.holds <- mp.holds + 1 | Keep -> mp.kept <- true

(* Locates [mp] at [l], unless its device located another mapping of [e]
   first, or its drain took [mp]. The mapping located is taken for [how] in
   the same hold of the lock, so no release of a last hold comes between.
   The answer and the address are made first. *)
let settle_map ((e : entry), mp, (l : Rig_edge.location), how) =
  if not (List.memq mp e.maps) then Taken
  else
    match find_map (e, mp.on) with
    | Some other ->
        let beaten = Beaten other in
        take other how;
        beaten
    | None ->
        located mp (Option.value ~default:(-1) l.address) l.handle how;
        Located

(* A record of a region the counted call [make] makes: it stores the
   driver's answer in the record as it is, allocating nothing, before its
   count ends, which masks signals. The record is made, and kept where the
   frees that give the region back find it, before the call, so that an
   exception once the call returned leaves the region recorded. *)
type making = { region : region; make : unit -> unit }

(* The refusal a driver's answer in [r] holds, [r] not {!made}. *)
let refusal (Region { mapped; _ }) : _ Rig_edge.mapping =
  match mapped with No_room -> No_room | Maps _ | Never -> Never

(* Stores the driver's [answer] in the record [c] of a mapping of [d]'s, and
   counts a mapping made among what [d] owes, in one step. [d] counts itself
   still: the counted call holds its stop off. *)
let[@poll error] answered d (c : (_, _, _) cell) answer =
  (match answer with
  | Rig_edge.Maps _ -> ignore (owe d.live.release : bool)
  | No_room | Never -> ());
  c.mapped <- answer

let host_making d p n =
  match d.kind with
  | Driver { m; h; rid } when d.maps_host ->
      let module D = (val m) in
      let c = { m; h; rid; r = None; mapped = Never } in
      let map () = answered d c (D.map_host h p n) in
      Some { region = Region c; make = Dev.counted d Dev.Any map }
  | Driver _ | Host | Io -> None

(* The region's module types the mapping; the keys' equality types [d]'s
   handle. *)
let peer_making d (Region { m = om; h = oh; r; rid; _ }) =
  match (d.kind, r) with
  | Driver { m = dm; h; _ }, Some r -> (
      let module D = (val dm) in
      let module O = (val om) in
      match Type.Id.provably_equal D.key O.key with
      | Some Type.Equal ->
          let c = { m = om; h; rid; r = None; mapped = Never } in
          let map () = answered d c (O.map_peer h oh r) in
          Some { region = Region c; make = Dev.counted d Dev.Any map }
      | None -> None)
  | (Driver _ | Host | Io), _ -> None

let peer_of d (a : alloc) =
  match a.entry.backing with
  | Driver_memory { region; _ } -> peer_making d region
  | Io_memory _ | Kept _ -> None

(* Whether [d] maps [a] as a peer's memory: memory of a device of [d]'s
   driver. *)
let peer_memory d (a : alloc) =
  match a.owner.kind with
  | Driver _ -> a.owner.key = d.key
  | Host | Io -> false

(* Takes [d]'s note of [mp] out of [d]'s table, then [mp] out of [e]'s
   mappings, as a drain takes them ([take_mapped]): whether [e] still held
   it. A mapping still in [e] goes with [e]'s free; a note left behind would
   keep host memory's bytes from the collector until [d]'s stop. *)
let back_of (d, (e : entry), mp) =
  Dev.protect d forget_note (d, mp.id);
  Dev.protect e.owner take_back (e, mp)

let give_map (d, e, mp) (_ : bool) =
  ignore (give d mp.map e : Dev.given);
  false

(* Takes [d]'s mapping [mp] of [e] out of [d] and [e], and gives it back if
   [e] still held it: a refused mapping, or one that lost the race. The takes
   and the give run with the thread's signals blocked ([Dev.batch]): between
   the take out of [e] and the give, an exception would keep [e]'s memory
   from its driver for good, by [e]'s count of mappings. *)
let drop_map d e mp = Dev.batch back_of give_map (d, e, mp) ~stop:false

(* [d]'s new mapping of the allocation [a], whose host address is [host] or
   [-1], taken for [how], or the driver's refusal. It is recorded before the
   driver's call that makes it: counted in the memory and added to its
   mappings, which the memory's free gives back, then noted on [d] unless
   [d]'s stop returned, which [d]'s drain once it is Stopped gives back. An
   exception from then on leaves it to those. Once made it is located, and
   serves borrows, unless [d]'s stop's drain gave it back meanwhile, which
   loses [d]; of two that [d] made at once, the one located second is given
   back. *)
let map_new d (a : alloc) host how : mapping Rig_edge.mapping =
  let e = a.entry in
  (* Memory of a device of [d]'s driver maps as a peer's; other memory the
     host addresses, as host memory. *)
  let making =
    if peer_memory d a then peer_of d a
    else if host >= 0 then host_making d host a.size
    else peer_of d a
  in
  match making with
  | None -> Never
  | Some { region; make } -> (
      let mp =
        {
          on = d;
          map = region;
          id = Atomic.fetch_and_add map_ids 1;
          at = -1;
          by = 0n;
          located = false;
          holds = 0;
          kept = false;
        }
      in
      Dev.protect a.owner add_map (e, mp);
      if not (Dev.protect d note_mapped (d, e, mp)) then begin
        drop_map d e mp;
        Dev.raise_lost d
      end;
      (match make () with
      | () -> ()
      | exception x ->
          (* A call that made nothing, such as one a loss refused, takes its
             record back now. *)
          let bt = Printexc.get_raw_backtrace () in
          if not (made region) then drop_map d e mp;
          Printexc.raise_with_backtrace x bt);
      if not (made region) then begin
        drop_map d e mp;
        refusal region
      end
      else
        let l = locate region in
        match Dev.protect a.owner settle_map (e, mp, l, how) with
        | Located -> Maps mp
        | Beaten other ->
            drop_map d e mp;
            Maps other
        | Taken -> Dev.raise_lost d)

(* [d]'s mapping of the allocation [a], whose host address is [host] or [-1],
   taken for [how]: the one [d] has, which every lease and keep of the
   allocation on [d] shares, or a new one. *)
let mapping d (a : alloc) host how =
  match Dev.protect a.owner find_taken (a.entry, d, how) with
  | Some mp -> Rig_edge.Maps mp
  | None -> map_new d a host how


(* Keeps [got] as [e]'s pages, unless a call kept some first. *)
let set_pages ((e : entry), got) =
  match e.pages with Unasked -> e.pages <- got | Pages _ | No_pages -> ()

(* The host address of the io memory [a]'s pages, or [-1] if it maps none:
   the first result from its device, kept. A call that raises leaves it to
   ask again. Which pages a driver refuses to map is its own: each driver's
   .mli states it, from NVIDIA's os-mlock.c and Linux's mm/gup.c
   ([writable_file_mapping_allowed]) for CUDA and NV, and from amdgpu_hmm.c
   for AMD. *)
let pages (a : alloc) =
  let e = a.entry in
  (match e.pages with
  | Unasked -> (
      match e.backing with
      | Io_memory (Io_region (im, r)) ->
          let module I = (val im) in
          let got =
            match Dev.counted a.owner Dev.Faults I.pages r with
            | Some ba -> Pages ba
            | None -> No_pages
          in
          Dev.protect a.owner set_pages (e, got)
      | Driver_memory _ | Kept _ -> ())
  | Pages _ | No_pages -> ());
  match e.pages with Pages ba -> ba_address ba | Unasked | No_pages -> -1

(* How [d] reaches the allocation [a] whose host address is [host]: constant
   answers, so asking builds nothing. *)
type reach =
  | Cannot (* [d] cannot map it *)
  | Itself (* [a] is [d]'s *)
  | At_host (* [d] is the host, which addresses it *)
  | Addressed (* [d] addresses host memory as the host does *)
  | Empty (* no bytes to map *)
  | Map (* through [d]'s mapping of it *)

let[@inline] reach d (a : alloc) host =
  let o = a.owner in
  if o == d then Itself
  else if Dev.is_io d || (Dev.is_io o && host < 0) then Cannot
  else if (not (Dev.same_machine o d)) && not (Dev.is_io o) then Cannot
  else if a.size = 0 then
    (* Before the host's answer: memory of no bytes has no host address. *)
    Empty
  else if Dev.is_host d then if host >= 0 then At_host else Cannot
  else if d.software && host >= 0 then Addressed
  else if host >= 0 && host mod page <> 0 && not (peer_memory d a) then
    (* [mapping] maps it as host memory, which a driver maps from a page
       ([map_host]). *)
    Cannot
  else Map

(* Whether [a] is io memory of no bytes, which every other device borrows over
   no pages. *)
let[@inline] empty_io d (a : alloc) =
  is_io_memory a.entry && a.size = 0 && a.owner != d

let[@inline] host_of (a : alloc) =
  if is_io_memory a.entry then pages a else a.host

(* [a]'s owner's record, for a borrow on the owner of another device's: where
   its driver locates the memory, host memory at its host address, and no
   address for io memory and [0] for no bytes, as their records were made. *)
let owned (a : alloc) =
  let dev = a.owner and host = a.host in
  match a.entry.backing with
  | Driver_memory { location = l; _ } ->
      let address = Option.value ~default:(-1) l.address in
      memory_of ~lease:Unleased a dev ~host ~address ~handle:l.handle
  | Io_memory _ ->
      memory_of ~lease:Unleased a dev ~host ~address:(-1) ~handle:0n
  | Kept _ ->
      memory_of ~lease:Unleased a dev ~host
        ~address:(if host >= 0 then host else 0)
        ~handle:0n

(* A borrow's lease of the [n] bytes from byte [at] of its memory, ended by
   [t]'s collection or link. *)
let lease ?(t = no_token) at n =
  Lease
    {
      lease_count = 0;
      lease_why = "";
      lease_token = t;
      lease_offset = at;
      lease_length = n;
    }

(* A borrow's lease of [d]'s mapping [mp] of [a], held for it: its token, on
   [d]'s list, ends the hold once the lease is collected or ended. Its
   record, a root from now on, holds [a]'s entry weakly, so that the entry's
   host bytes return with the memory, on whichever device drains, never at
   a drain of [d]. A closed list is a stopped [d]'s, whose stop took the
   mapping back. *)
let mapped_lease d (a : alloc) mp at n =
  let w = Weak.create 1 in
  Weak.set w 0 (Some a.entry);
  let t = token d.live.release (Unborrow (w, mp)) 0 max_int (-1) in
  if t == no_token then Dev.raise_lost d;
  lease ~t at n

let pinned (e : entry) =
  match e.backing with
  | Driver_memory { memory = Pinned; _ } -> true
  | Driver_memory _ | Io_memory _ | Kept _ -> false

(* Returns what may hold the room a mapping was refused for, a limit on
   locked memory or on mappings, which the process's devices share, such as
   a machine's memlock limit, a VFIO container's mappings, or the pages
   CUDA locks: on every device of this machine, the mappings of leases
   collected or ended, and those of memory returning, staging memory no copy
   holds among it, which the devices that copy through it map; and cached
   [Pinned] memory, which such a limit counts too. Each goes once the work
   that may use it is done, so each busy device is waited for once the
   returns are routed. It frees no other cached memory. *)
let make_room () =
  Gc.full_major ();
  release_staging Dev.host;
  Dev.iter (fun d -> if Dev.same_machine d Dev.host then release_staging d);
  drain_all ();
  Dev.iter (fun d ->
      if Dev.same_machine d Dev.host then begin
        if not (reached_or_lost d (Dev.submitted d)) then
          memory_wait d (Dev.submitted d);
        release_cache_if ~wait:true d pinned
      end);
  drain_all ()

(* [d]'s mapping of [a] taken for [how]. A refusal for room returns memory
   ([make_room]) and asks once more, then raises [Out_of_memory] if [ladder],
   and is [None] otherwise, as a refusal for good is. *)
let rec mapped d (a : alloc) host how ~ladder ~retried =
  match mapping d a host how with
  | Maps mp -> Some mp
  | Never -> None
  | No_room when not ladder -> None
  | No_room when retried -> raise (Dev.Out_of_memory (d, a.size))
  | No_room ->
      make_room ();
      if Dev.is_lost d then Dev.raise_lost d;
      mapped d a host how ~ladder ~retried:true

(* It builds the buffer itself, so a borrow allocates no option of its
   memory record. *)
let borrow d b =
  let m = b.mem and at = b.offset and n = b.length in
  let a = m.alloc in
  if empty_io d a then
    let addr = ba_address empty in
    let lease = lease at n in
    Some
      { b with mem = memory_of ~lease a d ~host:addr ~address:addr ~handle:0n }
  else
    let host = host_of a in
    match reach d a host with
    | Cannot -> None
    | Itself -> if m.dev == d then Some b else Some { b with mem = owned a }
    | At_host ->
        let lease = lease at n in
        Some
          { b with mem = memory_of ~lease a d ~host ~address:host ~handle:0n }
    | Addressed ->
        let lease = lease at n and handle = Nativeint.of_int host in
        Some { b with mem = memory_of ~lease a d ~host ~address:host ~handle }
    | Empty ->
        let lease = lease at n in
        Some { b with mem = memory_of ~lease a d ~host ~address:0 ~handle:0n }
    | Map -> (
        if a.entry == no_entry then ensure_entry a;
        (* A borrow of host memory keeps its host address: it is host memory,
           which the host copies. *)
        match mapped d a host Hold ~ladder:true ~retried:false with
        | None -> None
        | Some mp ->
            let lease = mapped_lease d a mp at n in
            Some
              {
                b with
                mem = memory_of ~lease a d ~host ~address:mp.at ~handle:mp.by;
              })

(* [d]'s reach of [m]'s allocation through a mapping rig keeps until the
   memory returns, made if [d] has none: [None] where [d] cannot map it, or
   its driver refuses, with the ladder's raise for room if [ladder]. *)
let kept_reach d m ~ladder =
  let a = m.alloc in
  let host = host_of a in
  match reach d a host with
  | Cannot -> None
  | Itself -> Some (if m.dev == d then m else owned a)
  | At_host ->
      Some (memory_of ~lease:Unleased a d ~host ~address:host ~handle:0n)
  | Addressed ->
      let handle = Nativeint.of_int host in
      Some (memory_of ~lease:Unleased a d ~host ~address:host ~handle)
  | Empty -> Some (memory_of ~lease:Unleased a d ~host ~address:0 ~handle:0n)
  | Map -> (
      if a.entry == no_entry then ensure_entry a;
      match mapped d a host Keep ~ladder ~retried:false with
      | None -> None
      | Some mp ->
          Some
            (memory_of ~lease:Unleased a d ~host ~address:mp.at ~handle:mp.by))

let end_lease t = token_link t

let reach_kept d m = kept_reach d m ~ladder:false
let staging d m = kept_reach d m ~ladder:true

(* Whether the host pages [a]'s memory: the host's own, and a memory
   device's, which it allocates from the host's. *)
let paged (a : alloc) = Dev.is_host a.owner || a.owner.software

(* Asks an io library to read ahead the bytes that a borrow on [d], a device
   other than the host, reaches through its pages. It is a hint, so its
   system errors are dropped. *)
let prefetch d (m : memory) ~at ~len =
  match m.alloc.entry.backing with
  | Io_memory (Io_region (im, r)) when not (Dev.is_host d) -> (
      let module I = (val im) in
      try Dev.masked (fun () -> I.prefetch r ~at ~len) with Sys_error _ -> ())
  | _ -> ()

let of_io d r ~access n =
  if Dev.is_lost d then Dev.raise_lost d;
  drain d;
  let e = entry ~access ~room:(whole n) d (Io_memory r) n (stamps_new ()) in
  let m = make d e in
  m.alloc.token <- token d.live.release (Memory (ref e)) n max_int (-1);
  if m.alloc.token == no_token then begin
    stamps_unref e.stamps;
    Dev.raise_lost d
  end;
  m

let set_device_budget (d, n) =
  if d.budget <> n then begin
    d.budget <- n;
    d.budgets <- d.budgets + 1
  end

let set_budget d n =
  Dev.check_held "set_budget";
  if n < 0 then invalid_argf "Rig.set_budget: budget %d is negative" n;
  Dev.protect d set_device_budget (d, n);
  if Dev.is_host d then heap_trim n else release_cache ~upto:n ~wait:false d;
  if allocated d > n then release_staging d

external trim_calls : unit -> unit = "caml_rig_calls_trim" [@@noalloc]

(* [d]'s free staging halves go first, then its drain returns what was collected
   since its last call, the halves among it once their legs are done, and a
   Stopped device's cache with it. The host's also frees the arrays of the calls
   no submit holds, which submits of every device share. *)
let free_cache d =
  Dev.check_held "free_cache";
  release_staging d;
  drain d;
  if Dev.is_host d then begin
    heap_drop ();
    trim_calls ()
  end
  else release_cache ~wait:false d;
  Dev.trim d
