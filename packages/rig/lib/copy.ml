(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The routes are copy.mli's. Where two devices could copy, [direct] picks
   [dst]'s device when only [src] is memory the host addresses, and [src]'s
   otherwise. A route returns the point of its last transfer, [0] where the
   host made it, which the public calls turn into a point of the host. *)

open Def

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

external memmove : int -> int -> int -> unit = "caml_rig_memmove"
external reraise : exn -> 'a = "%reraise"

let local m = Dev.same_machine m.dev Dev.host && m.host >= 0

(* Whether [m] is memory an io device owns: its own, or a borrow of its
   pages. *)
let io_owned m = Dev.is_io m.alloc.owner

let host_address b = b.mem.host + b.offset

(* Where the host writes [b]'s bytes: its window for [Mapped] memory. *)
let dst_address b =
  if b.mem.host >= 0 then host_address b
  else Memory.window b.mem.alloc + b.offset

(* A driver's device of another machine, which has no staging memory of its
   own: it reaches the host's only from a side the host moves ([hosted]). *)
let far d = (not (Dev.same_machine d Dev.host)) && not (Dev.is_io d)

(* The profiles a copy asked now is recorded in, as a submit is: those taken
   when it is asked. With none, the copy reads no clock. *)
let asking () = if Profile.enabled () then Profile.active () else []

(* The host clock when a copy recorded in [ps] is asked, and [0] for one that
   no profile records. *)
let asked ps = match ps with [] -> 0 | _ -> Profile.now ()

(* Records in [ps] the host's transfer of [bytes] from [src] to [dst] asked at
   [start], which it sees done now, between the devices their memory counts
   in, as a submit records a copy part. *)
let record ps src dst bytes start =
  match ps with
  | [] -> ()
  | ps ->
      Profile.add ps
        (Copy
           {
             src = Memory.account src.mem.alloc;
             dst = Memory.account dst.mem.alloc;
             bytes;
             point = None;
             start;
             stop = Profile.now ();
           })

(* Boxes *)

let row ?(src_offset = 0) ?(dst_offset = 0) n =
  { src_offset; dst_offset; width = n; rows = 1; src_pitch = n; dst_pitch = n }

let has_bytes x = x.width > 0 && x.rows > 0
let box_bytes x = x.width * x.rows
let total boxes = Array.fold_left (fun n x -> n + box_bytes x) 0 boxes

(* Whether the rows of [x] are one run of bytes on both sides. *)
let one_run x = x.rows = 1 || (x.src_pitch = x.width && x.dst_pitch = x.width)

(* Whether the last row of [x], from [off] at [pitch] on a side of [len]
   bytes, ends within it, without overflow: [pitch] is at least the width,
   which is positive. *)
let ends_within x ~off ~pitch len =
  off <= len && x.width <= len - off
  && x.rows - 1 <= (len - off - x.width) / pitch

(* [Invalid_argument] for box [i], [x], unless it fits [src] and [dst]. *)
let fits fn ~src ~dst i x =
  if
    x.src_offset < 0 || x.dst_offset < 0 || x.width < 0 || x.rows < 0
    || x.src_pitch < x.width || x.dst_pitch < x.width
  then
    invalid_argf "Rig.%s: box %d has a negative field or a pitch under its \
                  width"
      fn i;
  if
    has_bytes x
    && not
         (ends_within x ~off:x.src_offset ~pitch:x.src_pitch
            (Buffer.length src)
         && ends_within x ~off:x.dst_offset ~pitch:x.dst_pitch
              (Buffer.length dst))
  then invalid_argf "Rig.%s: box %d ends past a buffer" fn i

(* The boxes of [boxes] that have bytes, read once into a copy of the array,
   or [Invalid_argument] for one that does not fit [src] and [dst]. The copy
   is the result unless a box has no bytes. *)
let fitting fn ~src ~dst boxes =
  let boxes = Array.copy boxes in
  let empty = ref 0 in
  for i = 0 to Array.length boxes - 1 do
    let x = Array.unsafe_get boxes i in
    fits fn ~src ~dst i x;
    if not (has_bytes x) then incr empty
  done;
  if !empty = 0 then boxes
  else Array.of_list (List.filter has_bytes (Array.to_list boxes))

(* The bytes of [b] from [at], [n] of them, as memory [m] holds them, [m]
   being [b]'s memory or a borrow of it: [b] itself when they are all of it
   in its own memory. *)
let sub b m at n =
  if m == b.mem && at = 0 && n = Buffer.length b then b
  else { b with mem = m; offset = b.offset + at; length = n }

(* Transfers *)

(* An io library's read or write of memory its device owns, a borrow of its
   pages included, is a counted call of that device, which a close waits for.
   A read moves runs from the bytes [at] of [src]'s memory into the host
   addresses [dst] (Rig_edge.Io.read), and a write [n] bytes from byte [s] of
   [src] to byte [t] of [dst]. *)
let io_reads fn src ~at ~dst ~len =
  match src.mem.alloc.entry.backing with
  | Io_memory (Io_region (m, r)) ->
      let module I = (val m) in
      Dev.counted src.mem.alloc.owner Dev.Faults
        (fun () -> I.read r ~at ~dst ~len)
        ()
  | Driver_memory _ | Kept _ ->
      invalid_argf "Rig.%s: the source is no io memory" fn

let io_read fn src s dst t n =
  io_reads fn src
    ~at:[| src.offset + s |]
    ~dst:[| host_address dst + t |]
    ~len:[| n |]

let io_write fn src s dst t n =
  match dst.mem.alloc.entry.backing with
  | Io_memory (Io_region (m, r)) ->
      let module I = (val m) in
      Dev.counted dst.mem.alloc.owner Dev.Faults
        (fun () ->
          I.write r ~at:(dst.offset + t) ~src:(host_address src + s) ~len:n)
        ()
  | Driver_memory _ | Kept _ ->
      invalid_argf "Rig.%s: the destination is no io memory" fn

(* How the host moves bytes: between memory it addresses, or by an io device's
   read or write. *)
type host = Move | Io_read | Io_write

(* How one transfer copies between two buffers: the host, a device's copy
   engine ([Queued]), or none, where an io device owns one side and the other
   is memory the host does not address ([Staged]). Each is a constant, so
   choosing allocates nothing. *)
type transfer = Host of host | Queued | Staged

(* Memory an io device owns moves only through that device's read or write,
   never through a borrow of its pages, so a file cut short raises in the read
   where a read of its pages would end the process, and no device maps the
   pages for a copy. The host writes the window of [Mapped] memory and never
   reads it, so a copy out of it runs on a copy engine. *)
let transfer src dst =
  let si = io_owned src.mem and di = io_owned dst.mem in
  if local src.mem && (local dst.mem || Buffer.windowed dst) && not (si || di)
  then Host Move
  else if si && (not di) && local dst.mem then Host Io_read
  else if di && (not si) && local src.mem then Host Io_write
  else if si || di then Staged
  else Queued

let move_run fn transfer src s dst t n =
  match transfer with
  | Move -> memmove (dst_address dst + t) (host_address src + s) n
  | Io_read -> io_read fn src s dst t n
  | Io_write -> io_write fn src s dst t n

(* The host's move of [x]'s rows, in one call where they are one run. *)
let move_box fn transfer src dst x =
  if one_run x then
    move_run fn transfer src x.src_offset dst x.dst_offset (box_bytes x)
  else
    for i = 0 to x.rows - 1 do
      move_run fn transfer src
        (x.src_offset + (i * x.src_pitch))
        dst
        (x.dst_offset + (i * x.dst_pitch))
        x.width
    done

(* The rows of [boxes], each a run of bytes, as [src]'s io library reads
   them: positions in [src]'s memory, host addresses of [dst] and lengths, in
   the boxes' order. A box whose rows are one run gives one. *)
let box_runs src dst boxes =
  let count n x = if one_run x then n + 1 else n + x.rows in
  let n = Array.fold_left count 0 boxes in
  let at = Array.make n 0 and to_ = Array.make n 0 and len = Array.make n 0 in
  let k = ref 0 in
  let add s t w =
    at.(!k) <- src.offset + s;
    to_.(!k) <- host_address dst + t;
    len.(!k) <- w;
    incr k
  in
  Array.iter
    (fun x ->
      if one_run x then add x.src_offset x.dst_offset (box_bytes x)
      else
        for i = 0 to x.rows - 1 do
          add
            (x.src_offset + (i * x.src_pitch))
            (x.dst_offset + (i * x.dst_pitch))
            x.width
        done)
    boxes;
  (at, to_, len)

(* Whether no two of the ranges [dst.(i)] to [dst.(i) + len.(i) - 1] share a
   byte: one pass where they increase, as a copy of a file's ranges into
   memory of its own lays them, and a sort of their starts otherwise. *)
let disjoint dst len =
  let n = Array.length dst in
  let apart order =
    let rec from k =
      k >= n
      || dst.(order (k - 1)) + len.(order (k - 1)) <= dst.(order k)
         && from (k + 1)
    in
    from 1
  in
  apart Fun.id
  ||
  let order = Array.init n Fun.id in
  Array.sort (fun i j -> Int.compare dst.(i) dst.(j)) order;
  apart (Array.get order)

(* The host's read of [boxes] from io memory: one read of all their runs,
   which the io library may read at once, unless two write a byte of [dst]
   in common, which then read one after the other, so the later box's byte
   lands. *)
let read_boxes fn src dst boxes =
  let at, to_, len = box_runs src dst boxes in
  if Array.length at > 0 then
    if disjoint to_ len then io_reads fn src ~at ~dst:to_ ~len
    else
      for i = 0 to Array.length at - 1 do
        io_reads fn src ~at:[| at.(i) |] ~dst:[| to_.(i) |] ~len:[| len.(i) |]
      done

(* The host's moves of [boxes]. *)
let move_boxes fn transfer src dst boxes =
  match transfer with
  | Io_read -> read_boxes fn src dst boxes
  | Move | Io_write ->
      for i = 0 to Array.length boxes - 1 do
        move_box fn transfer src dst (Array.unsafe_get boxes i)
      done

(* The host's moves into [dst]'s window and the owner's flush after them are
   one counted call ([Memory.stored]), so its stop, which may unmap the
   window, waits for both, and later work sees the bytes. *)
let move_run_into fn transfer src s dst t n =
  if Buffer.windowed dst then
    Memory.stored dst.mem.alloc
      (fun () -> move_run fn transfer src s dst t n)
      ()
  else move_run fn transfer src s dst t n

let move_boxes_into fn transfer src dst boxes =
  if Buffer.windowed dst then
    Memory.stored dst.mem.alloc
      (fun () -> move_boxes fn transfer src dst boxes)
      ()
  else move_boxes fn transfer src dst boxes

(* The host's transfer's point, made once. *)
let on_host_done = Some 0

(* The host's waits before it moves bytes from [src] to [dst]: the work it
   follows. Into a staging half ([into_half]) it waits for nothing on [dst]: no
   unfinished work uses the bytes it writes ([through]). *)
let host_waits ~into_half src dst =
  Buffer.wait_points src Buffer.Read;
  if not into_half then Buffer.wait_points dst Buffer.Read_write

(* The host's copy of [boxes] from [src] to [dst], after [host_waits]. *)
let on_host fn ~into_half transfer src dst boxes =
  let ps = asking () in
  let start = asked ps in
  host_waits ~into_half src dst;
  move_boxes_into fn transfer src dst boxes;
  record ps src dst (total boxes) start;
  on_host_done

(* [on_host] of the run of [n] bytes from byte [s] of [src] to byte [t] of
   [dst]. *)
let on_host_run fn ~into_half transfer src s dst t n =
  let ps = asking () in
  let start = asked ps in
  host_waits ~into_half src dst;
  move_run_into fn transfer src s dst t n;
  record ps src dst n start;
  on_host_done

(* [m] as [d]'s copy engine takes it, or [None] for a copy through staging
   memory. A device of another machine takes this process's memory as it is, its
   driver carrying the bytes. Another device takes memory on it, its own or a
   borrow on it, and memory the host does not page, which it maps for copies
   until the memory returns. Memory the host pages it takes only through a
   borrow the copy names, so a copy locks none of it. *)
let mine d m =
  if (not (Dev.same_machine d Dev.host)) && local m then Some m
  else if m.dev == d then Some m
  else if Memory.paged m.alloc then None
  else Memory.reach_kept d m

(* A copy of the run of [n] bytes from byte [s] of [src] to byte [t] of [dst] on
   [d]'s copy engine, which maps both, as [d]'s cached copy of one run. Its
   submit records it. *)
let on_queue_run d src s dst t n =
  match (d.live.copy_engine, mine d src.mem, mine d dst.mem) with
  | Some _, Some sm, Some tm ->
      Some (Submission.run_copy d ~src:(sub src sm s n) ~dst:(sub dst tm t n))
  | _ -> None

(* [boxes] on [d]'s copy engine as one submission, or, where [d]'s driver takes
   no submission that large, as several in order: the boxes halved, then a box's
   rows halved. Device order runs them one after the other, so a byte two boxes
   write holds the later box's. Is the last one's point. A box of one row that
   never fits raises as a submit does. *)
let rec run_boxes d src dst boxes =
  match Submission.run_boxes d ~src ~dst boxes with
  | p -> p
  | exception Submission.Never why ->
      let n = Array.length boxes in
      if n > 1 then begin
        let h = n / 2 in
        ignore (run_boxes d src dst (Array.sub boxes 0 h) : int);
        run_boxes d src dst (Array.sub boxes h (n - h))
      end
      else
        let x = boxes.(0) in
        if x.rows < 2 then invalid_arg why
        else
          let h = x.rows / 2 in
          let rest =
            {
              x with
              rows = x.rows - h;
              src_offset = x.src_offset + (h * x.src_pitch);
              dst_offset = x.dst_offset + (h * x.dst_pitch);
            }
          in
          ignore (run_boxes d src dst [| { x with rows = h } |] : int);
          run_boxes d src dst [| rest |]

(* A copy of [boxes] on [d]'s copy engine between buffers [d] maps, as
   [run_boxes], or [on_queue_run] for a box of one run. *)
let on_queue d src dst boxes =
  match boxes with
  | [| x |] when one_run x ->
      on_queue_run d src x.src_offset dst x.dst_offset (box_bytes x)
  | _ -> (
      match (d.live.copy_engine, mine d src.mem, mine d dst.mem) with
      | Some _, Some s, Some t ->
          let src = { src with mem = s } and dst = { dst with mem = t } in
          Some (run_boxes d src dst boxes)
      | _ -> None)

(* The device whose copy engine runs a transfer to or from [b]: [b]'s
   device's, or, for a borrow on a device that runs no copy, its memory's own
   device's. *)
let runner b =
  match b.mem.dev.live.copy_engine with
  | Some _ -> b.mem.dev
  | None -> b.mem.alloc.owner

(* The side of a queued copy between [src] and [dst] whose [runner] runs it. *)
let queue_side src dst = if local src.mem then dst else src

(* Copies [boxes] from [src] to [dst] in one transfer, where one runs it: the
   host between memory it addresses or with an io device's, or a device's copy
   queue between memory it maps ([transfer]). What reads or writes the
   buffers later follows a queued copy by their stamps. The host records its
   transfer, a submit a queued one. Is the transfer's point, [0] for the
   host's, or [None] where no transfer runs it. *)
let direct fn ~into_half src dst boxes =
  match transfer src dst with
  | Host t -> on_host fn ~into_half t src dst boxes
  | Staged -> None
  | Queued ->
      let d = runner (queue_side src dst) in
      if Dev.is_io d then None else on_queue d src dst boxes

(* [direct] of the run of [n] bytes from byte [s] of [src] to byte [t] of
   [dst], which builds no box. *)
let direct_run fn ~into_half src s dst t n =
  match transfer src dst with
  | Host h -> on_host_run fn ~into_half h src s dst t n
  | Staged -> None
  | Queued ->
      let d = runner (queue_side src dst) in
      if Dev.is_io d then None else on_queue_run d src s dst t n

(* One leg of a staged copy, which a device's queue runs without the host
   waiting. A leg runs in one transfer by construction: one that finds none,
   such as into a device that runs no copy, goes no further. *)
let leg_of fn src dst = function
  | Some p -> p
  | None ->
      invalid_argf "Rig.%s: no device copies between %s and %s" fn
        src.mem.dev.name dst.mem.dev.name

let leg fn ~into_half src dst boxes =
  leg_of fn src dst (direct fn ~into_half src dst boxes)

let leg_run fn ~into_half src s dst t n =
  leg_of fn src dst (direct_run fn ~into_half src s dst t n)

(* Staging memory

   As copy.mli states it. A half's [cursor] is the byte from which no
   unfinished work uses its buffer, so the host writes a piece there without
   waiting, and the leg that drains it follows the host's write by the
   stamps, as work after a host write does. A device's write of a half
   follows every use of the whole allocation (rule 3), so a piece a device
   writes takes a half whose uses are done, or a new one: packed, a device's
   leg into a half would follow another device's drain of it, and the two
   devices' copies would chain. Nor is a piece the host writes packed behind
   a device's write: the host's write adds no point to the stamps, so the
   half's last write stays the device's leg, and the drain of the host's
   piece would follow that unrelated work, and its device's loss. A half a
   device wrote goes back with its cursor at its end, and its lap restarts at
   its start once its work is done, which asks nothing more of a take. Pieces
   start at multiples of [piece_align] bytes in their half. *)

let piece_align = 256

(* The most bytes of a piece, and of a half. *)
let piece_bytes = 32 * 1024 * 1024

let round n = (n + piece_align - 1) land lnot (piece_align - 1)

(* The bytes of a half made for pieces of at most [size] bytes: the least power
   of two that holds them, from [Memory.aligned_from], so that a half of the
   host's starts on a page and each device maps it whole. [size] is at most
   [piece_bytes], a power of two. *)
let rec fitted size n = if n >= size then n else fitted size (2 * n)
let sized size = fitted size Memory.aligned_from

(* Who writes the pieces of a staged copy into its halves: the host, or a
   device's leg. *)
type writer = Host | Device

let names_lost b =
  match Memory.check_points b.mem.alloc.entry.stamps with
  | () -> false
  | exception Dev.Lost _ -> true

(* Under [l]'s lock: the index of the free half that [ok size] takes, the one
   [better] prefers among them, from [i], or [-1]. *)
let rec find l ok better size i found =
  if i = Array.length l.halves then found
  else
    let h = l.halves.(i) in
    let found =
      if (not h.held) && ok size h && (found < 0 || better h l.halves.(found))
      then i
      else found
    in
    find l ok better size (i + 1) found

let has_room need h = h.buffer <> None && h.cursor + need <= h.bytes

let uses_done h =
  match h.buffer with None -> true | Some b -> Memory.uses_done b.mem

(* Whether [h] has a buffer that holds pieces of [size] bytes. *)
let big_enough size h = h.buffer <> None && h.bytes >= size

(* Whether [h] holds pieces of [size] bytes from its start, its uses done. Only
   an allocation is one whose work is done: a half without a buffer, which a
   release or a raising creation left, is a new half to its take. *)
let done_fitting size h = big_enough size h && uses_done h

(* Whether [h] has no buffer, whatever [size]. *)
let bare _ h = h.buffer = None
let later a b = a.lap > b.lap
let earlier a b = a.lap < b.lap

(* Prefers none: [find] keeps the first half it finds. *)
let first_found _ _ = false

(* Under [l]'s lock: the most bytes of a free half with a buffer, from [i], or
   [big]. *)
let rec largest l i big =
  if i = Array.length l.halves then big
  else
    let h = l.halves.(i) in
    let big =
      if (not h.held) && h.buffer <> None then Int.max big h.bytes else big
    in
    largest l (i + 1) big

(* The bytes of a half [writer] makes for pieces of at most [size] bytes, where
   the free halves with a buffer hold at most [big]: those [size] needs, and for
   the host twice [big] where that is more, up to [piece_bytes]. The host then
   makes a half where it would wait for a smaller one's work, so a run of copies
   the host writes ahead of their legs grows staging memory up to halves of
   [piece_bytes] before any waits. *)
let grown writer size big =
  match writer with
  | Host -> Int.min piece_bytes (Int.max (sized size) (2 * big))
  | Device -> sized size

(* [find] of the free half with room for [need] bytes after its cursor whose
   lap started last, a loop of its own so that a take makes no closure. *)
let rec find_room l need i found =
  if i = Array.length l.halves then found
  else
    let h = l.halves.(i) in
    let found =
      if
        (not h.held) && has_room need h
        && (found < 0 || later h l.halves.(found))
      then i
      else found
    in
    find_room l need (i + 1) found

(* Under [l]'s lock: [h] held from now, its lap restarted at byte 0 if
   [restart], its holder waiting for its uses first if [waits]; is [h]. *)
let[@poll error] hold l ~restart ~waits h =
  h.held <- true;
  h.waits <- waits;
  if restart then begin
    l.laps <- l.laps + 1;
    h.lap <- l.laps;
    h.cursor <- 0
  end;
  h

(* Under [l]'s lock: publishes [halves], whose last is the new half [h],
   held; is [h]. *)
let[@poll error] publish l halves h =
  l.halves <- halves;
  h

(* Under [d]'s lock: a half of [d]'s staging memory for pieces of at most [size]
   bytes that [writer] writes, held now. A piece of [pack] bytes that the host
   writes, [pack] positive, takes the free half with room after its cursor whose
   lap started last, from its start if its uses are seen done: no work uses any
   of it, and the last copy left those bytes in the caches, where past the
   cursor each of a run of copies would write bytes that no copy touched for a
   lap of the half. Otherwise a half of [size] bytes or more is taken at its
   start: a free one whose uses are done; for the host, once a free half has
   [piece_bytes], else the free half whose lap started first, whose uses its
   holder waits for; else a new half of [grown] bytes, a free one without a
   buffer where there is one, so no copy waits for a hold. The half is held, and
   a new half published, by the step that returns it, and its holder stores it
   in its cell with nothing between that polls ([holding]). It makes no buffer,
   whose creation can run the out-of-memory ladder, which takes every device's
   lock. *)
let take_locked d writer ~pack ~size =
  let l = d.live in
  let packed =
    if writer = Host && pack > 0 then find_room l pack 0 (-1) else -1
  in
  if packed >= 0 then
    let h = l.halves.(packed) in
    hold l ~restart:(uses_done h) ~waits:false h
  else
    let i = find l done_fitting first_found size 0 (-1) in
    if i >= 0 then hold l ~restart:true ~waits:false l.halves.(i)
    else
      let big = largest l 0 0 in
      let i =
        if writer = Host && big >= piece_bytes then
          find l big_enough earlier size 0 (-1)
        else -1
      in
      if i >= 0 then hold l ~restart:true ~waits:true l.halves.(i)
      else
        let bytes = grown writer size big in
        let i = find l bare first_found size 0 (-1) in
        if i >= 0 then begin
          let h = l.halves.(i) in
          h.bytes <- bytes;
          hold l ~restart:true ~waits:false h
        end
        else begin
          l.laps <- l.laps + 1;
          let h =
            {
              buffer = None;
              held = true;
              names = [];
              bytes;
              cursor = 0;
              lap = l.laps;
              waits = false;
              stage = d;
            }
          in
          publish l (Array.append l.halves [| h |]) h
        end

(* The half that a holder's cell names until a take stores the half it
   took there. No take takes it. *)
let no_half =
  {
    buffer = None;
    held = false;
    names = [];
    bytes = 0;
    cursor = max_int;
    lap = 0;
    waits = false;
    stage = Dev.host;
  }

(* Under their stage's lock: gives back [h0] and [h1], either [no_half],
   their cursors set by their holder, which reads them no more, in one
   step. *)
let[@poll error] give_halves h0 h1 =
  if h0 != no_half then h0.held <- false;
  if h1 != no_half then h1.held <- false

(* The buffer of [h], made where it is missing or names a lost device's work,
   outside every lock. A half whose take did not see its uses done ([waits])
   waits for them first; a loss meanwhile replaces it. The uses a take saw
   done stay so: no use of a free half is added until a holder gives it
   back. *)
let ready h =
  let make () =
    let d = h.stage in
    (* A device's staging memory is memory both it and the host address:
       its Pinned memory, or its own where the host addresses that. *)
    let b =
      if Buffer.host_addresses d then Buffer.create d h.bytes
      else Buffer.create ~memory:Pinned d h.bytes
    in
    h.names <- [];
    h.buffer <- Some b;
    b
  in
  match h.buffer with
  | Some b when not (names_lost b) -> (
      if not h.waits then b
      else
        match Buffer.wait b Buffer.Read_write with
        | () -> b
        | exception Dev.Lost _ -> make ())
  | _ -> make ()

(* The buffer [b] of a half of [stage]'s staging memory as [d], which runs
   legs through it, names it: [d]'s mapping of the host's half, kept until the
   half returns, or a device's half, its own Pinned memory, which another
   device maps as a peer's or not at all. A host half [d] cannot map is
   memory [d] cannot give ([Memory.staging]); a device's is no copy between
   the two. *)
let half_on fn stage d b =
  match Memory.staging d b.mem with
  | Some m -> { b with mem = m }
  | None when Dev.is_host stage -> raise (Dev.Out_of_memory (d, b.length))
  | None ->
      invalid_argf "Rig.%s: no device copies between %s and %s" fn d.name
        stage.name

(* Whether the host moves [b]'s bytes into or out of staging memory: memory
   it addresses or an io device's. Only such a side reaches a device of
   another machine, through the host's staging memory. *)
let hosted b = local b.mem || io_owned b.mem

(* Whether a device of this machine runs the legs of a staged copy to or from
   [b]; another machine's reaches no staging memory. *)
let runs b = not (local b.mem || Dev.is_io b.mem.dev)

(* The name of [b] among [names] on [d], or [b]: a loop of its own, so looking
   builds no closure. *)
let rec named_on d b = function
  | [] -> b
  | n :: names -> if n.mem.dev == d then n else named_on d b names

(* The buffer [b] of the half [h] of [stage]'s staging memory as the leg to or
   from [side] names it: as the device that runs [side]'s legs names it
   ([half_on]), where one of this machine does, kept among [h]'s names for the
   copies after, and as the host does otherwise. The holder of [h] sets its
   names, as it sets its buffer. *)
let half_for fn stage side (h : half) b =
  match side with
  | Some s when runs s && Dev.same_machine s.mem.dev Dev.host ->
      let d = runner s in
      let n = named_on d b h.names in
      if n != b then n
      else begin
        let n = half_on fn stage d b in
        h.names <- n :: h.names;
        n
      end
  | Some _ | None -> b

(* Whether [b]'s legs run on a device of this machine that maps no host memory,
   which then stages through its own memory. *)
let needs_own b =
  let d = runner b in
  runs b && Dev.same_machine d Dev.host && not d.maps_host

(* The device whose staging memory a transfer between the host's values and
   [b] goes through: [b]'s runner where it needs its own, and the host
   otherwise. *)
let stage_with b = if needs_own b then runner b else Dev.host

(* The device whose staging memory a copy between [src] and [dst] goes
   through, where one serves both. *)
let stage_for src dst = if needs_own src then stage_with src else stage_with dst

(* Whether a staged copy between [src] and [dst] goes through two stages: two
   devices that need their own share no staging memory. *)
let two_stages src dst =
  needs_own src && needs_own dst && runner src != runner dst

(* Pieces

   A staged copy's boxes go through staging memory in pieces of at most
   [piece_bytes]. A piece holds whole rows, of one box or of several, packed one
   after the other, where a row fits a piece, and a range of one row's bytes
   otherwise, so each leg of a piece is one box per part of a box it holds. Each
   part [boxes.(i)] is a box of the copy's geometry, whose rows start at byte
   [ats.(i)] of the piece. *)
type piece = { bytes : int; boxes : box array; ats : int array }

(* The byte at which each of [boxes] starts, packed one after the other. *)
let starts boxes =
  let ats = Array.make (Array.length boxes) 0 in
  for i = 1 to Array.length boxes - 1 do
    ats.(i) <- ats.(i - 1) + box_bytes boxes.(i - 1)
  done;
  ats

let split boxes =
  let out = ref [] and parts = ref [] and fill = ref 0 in
  let close () =
    if !parts <> [] then begin
      let ps = Array.of_list (List.rev !parts) in
      out :=
        { bytes = !fill; boxes = Array.map fst ps; ats = Array.map snd ps }
        :: !out;
      parts := [];
      fill := 0
    end
  in
  let add x =
    parts := (x, !fill) :: !parts;
    fill := !fill + box_bytes x
  in
  let wide x =
    close ();
    for i = 0 to x.rows - 1 do
      let c = ref 0 in
      while !c < x.width do
        let w = Int.min piece_bytes (x.width - !c) in
        add
          {
            src_offset = x.src_offset + (i * x.src_pitch) + !c;
            dst_offset = x.dst_offset + (i * x.dst_pitch) + !c;
            width = w;
            rows = 1;
            src_pitch = w;
            dst_pitch = w;
          };
        close ();
        c := !c + w
      done
    done
  in
  let rows x =
    let r = ref 0 in
    while !r < x.rows do
      let fit = (piece_bytes - !fill) / x.width in
      if fit = 0 then close ()
      else begin
        let k = Int.min fit (x.rows - !r) in
        add
          {
            x with
            src_offset = x.src_offset + (!r * x.src_pitch);
            dst_offset = x.dst_offset + (!r * x.dst_pitch);
            rows = k;
          };
        r := !r + k
      end
    done
  in
  Array.iter (fun x -> if x.width > piece_bytes then wide x else rows x) boxes;
  close ();
  Array.of_list (List.rev !out)

(* The parts of a piece of one box. *)
let at_start = [| 0 |]

(* A row of [n] bytes past [piece_bytes], from [src_offset] and [dst_offset], in
   pieces of [piece_bytes] of it each, as [split] would make them. *)
let wide_row ~src_offset ~dst_offset n =
  Array.init
    ((n + piece_bytes - 1) / piece_bytes)
    (fun k ->
      let at = k * piece_bytes in
      let x =
        row ~src_offset:(src_offset + at) ~dst_offset:(dst_offset + at)
          (Int.min piece_bytes (n - at))
      in
      { bytes = x.width; boxes = [| x |]; ats = at_start })

(* Boxes of at most [piece_bytes] are one piece of them whole, over the copy's
   own array, and a single row past it, as a copy of a buffer makes it, is its
   pieces, each as [split] would make it. *)
let pieces boxes =
  let n = total boxes in
  match boxes with
  | _ when n <= piece_bytes ->
      let ats = if Array.length boxes = 1 then at_start else starts boxes in
      [| { bytes = n; boxes; ats } |]
  | [| { rows = 1; src_offset; dst_offset; width; _ } |] ->
      wide_row ~src_offset ~dst_offset width
  | _ -> split boxes

(* The boxes of the leg that moves [p] from the copy's source into a half
   from byte [base], and out of it into the destination. *)
let into_half base p =
  let xs = Array.copy p.boxes in
  for i = 0 to Array.length xs - 1 do
    let x = xs.(i) in
    xs.(i) <- { x with dst_offset = base + p.ats.(i); dst_pitch = x.width }
  done;
  xs

let out_of_half base p =
  let xs = Array.copy p.boxes in
  for i = 0 to Array.length xs - 1 do
    let x = xs.(i) in
    xs.(i) <- { x with src_offset = base + p.ats.(i); src_pitch = x.width }
  done;
  xs

(* The leg that moves the piece [p] from [src] into the half [h] from byte
   [base], and the one out of [h] into [dst]: a run where [p] is one box of
   one run, which builds no box. *)
let leg_into fn src h base p =
  match p.boxes with
  | [| x |] when one_run x ->
      leg_run fn ~into_half:true src x.src_offset h base p.bytes
  | _ -> leg fn ~into_half:true src h (into_half base p)

let leg_out_of fn h base dst p =
  match p.boxes with
  | [| x |] when one_run x ->
      leg_run fn ~into_half:false h base dst x.dst_offset p.bytes
  | _ -> leg fn ~into_half:false h dst (out_of_half base p)

(* The bytes of the half [h] from its piece's start past which [writer]'s pieces
   [ps] leave nothing to pack behind: those of one piece the host writes, and
   the whole half for more pieces or a device's. With a half's base, its cursor
   once the copy gives it back. *)
let extent writer ps (h : half) =
  if writer = Host && Array.length ps = 1 then round ps.(0).bytes else h.bytes

(* The bytes of [writer]'s pieces [ps] that a take packs behind others' in a
   half: those of one piece the host writes, and [0] otherwise. *)
let packs writer ps =
  if writer = Host && Array.length ps = 1 then round ps.(0).bytes else 0

(* The most bytes of [ps] from [i], or [w]: the least a half that holds each of
   them has. *)
let rec widest ps i w =
  if i = Array.length ps then w
  else widest ps (i + 1) (Int.max w (round ps.(i).bytes))

(* The half of piece [k] of a copy through the halves [h0] and [h1], which
   take the pieces in turn, and the byte of its half where the piece goes:
   the first from the cursor [base0], the others from their half's start. *)
let alternate h0 h1 k = if k land 1 = 0 then h0 else h1
let piece_base base0 k = if k = 0 then base0 else 0

(* [f h0 h1] on two halves of [d]'s staging memory for pieces of at most [size]
   bytes that [writer] writes, the first packing [pack] bytes, or one, [h0] and
   [h1] the same, unless [two]; the halves given back once it returns or raises,
   their buffers kept for the copies after. A half [f] returns normally has its
   cursor set by [f]; one it raises from goes back with its uses unknown, so no
   piece is packed into it until its lap restarts. *)
let holding d writer ~pack ~size ~two f =
  let lock = d.live.lock in
  let c0 = ref no_half and c1 = ref no_half and locked = ref false in
  match
    (* The sections under [d]'s lock end in this handler, which reads
       [locked], stored right after each take of the lock and right before
       each give. Each half goes into its cell as its take returns, and
       leaves it as its give returns, with nothing between that polls. The
       cells are local, so in native code they allocate nothing. *)
    Lock.hold lock;
    locked := true;
    c0 := take_locked d writer ~pack ~size;
    if two then c1 := take_locked d writer ~pack:0 ~size;
    locked := false;
    Lock.release lock;
    let p = f !c0 (if two then !c1 else !c0) in
    Lock.hold lock;
    locked := true;
    give_halves !c0 !c1;
    c0 := no_half;
    c1 := no_half;
    locked := false;
    Lock.release lock;
    p
  with
  | p -> p
  | exception e ->
      (* The handler's first steps, in line: a call there could take a
         second exception first. [Lock.hold] polls nowhere in native code. *)
      if not !locked then Lock.hold lock;
      let h0 = !c0 and h1 = !c1 in
      if h0 != no_half then begin
        h0.cursor <- h0.bytes;
        h0.held <- false
      end;
      if h1 != no_half then begin
        h1.cursor <- h1.bytes;
        h1.held <- false
      end;
      Lock.release lock;
      reraise e

(* The point [p] of a leg of a copy of [n] pieces, committed on its device
   if a device runs it and the copy has more: the host waits for such a leg
   while later legs are queued, and a commit made at the wait would let the
   device hold the leg until they are done too. *)
let pipelined n p =
  if n > 1 && p <> 0 then
    Dev.commit (Dev.of_index (Point.index p)) (Point.value p);
  p

(* [into]'s move of piece [k] of [ps] into its half of [b0] and [b1] from
   [base0] for the first, after the drain of the half's last piece where
   the host fills it. *)
let fill_piece ~writer ~into b0 b1 base0 ps k =
  let b = alternate b0 b1 k in
  if writer = Host && k >= 2 then Buffer.wait b Buffer.Read_write;
  let n = Array.length ps in
  ignore (pipelined n (into b (piece_base base0 k) ps.(k)) : int)

(* Moves [ps] through halves of [d]'s staging memory: [into b base p] moves
   the piece [p] into the half buffer [b] from byte [base], and [out_of b base
   p] out of it, each the point of its transfer. One piece goes through one
   half, from its cursor where the host writes it; more alternate between two
   halves from their start, so one fills while the other drains, and the host
   waits for a half's last drain before it fills it again. [into] gets the
   halves as the legs to or from [src_side] name them, and [out_of] as those
   of [dst_side] ([half_for]), each side [None] where the host runs its legs.
   With [ahead], the leg into a half runs one piece ahead of the leg out of
   it, as when a device fills and the host drains; otherwise the host's leg
   into a half fills one while a device drains the other. Is the point of the
   last leg out. *)
let through fn d ps ~writer ~src_side ~dst_side ~ahead ~into ~out_of =
  let n = Array.length ps in
  let pack = packs writer ps and size = widest ps 0 0 in
  holding d writer ~pack ~size ~two:(n > 1) (fun h0 h1 ->
      let b0 = ready h0 in
      let b1 = if n > 1 then ready h1 else b0 in
      let base0 = h0.cursor in
      let i0 = half_for fn d src_side h0 b0
      and o0 = half_for fn d dst_side h0 b0 in
      let i1 = if b1 == b0 then i0 else half_for fn d src_side h1 b1
      and o1 = if b1 == b0 then o0 else half_for fn d dst_side h1 b1 in
      let last = ref 0 in
      if ahead then fill_piece ~writer ~into i0 i1 base0 ps 0;
      for k = 0 to n - 1 do
        if not ahead then fill_piece ~writer ~into i0 i1 base0 ps k
        else if k + 1 < n then fill_piece ~writer ~into i0 i1 base0 ps (k + 1);
        last :=
          pipelined n (out_of (alternate o0 o1 k) (piece_base base0 k) ps.(k))
      done;
      h0.cursor <- base0 + extent writer ps h0;
      h1.cursor <- base0 + extent writer ps h1;
      !last)

(* Copying out

   A device whose driver copies out of it fills a host-drained half beside its
   queues: [out_start] starts a piece's copy and its wait ([out_wait]) ends it,
   so the driver fills one half while the host moves the other on, as a queue's
   legs do. Each started piece holds a count on its device from its start to its
   wait, so the stop never runs while the driver writes a half, and is pending
   in [outs]: a bit a half, set before the start's mask ends, and its ticket,
   the 64-bit word of its half. An exception, a signal's landing between the
   calls included, waits for every pending piece before the halves go back
   ([settle_out]). *)

external c_copies_out : c -> bool = "caml_rig_copies_out" [@@noalloc]

external c_copy_out :
  c ->
  buffer ->
  buffer ->
  box array ->
  int array ->
  int ->
  Bytes.t ->
  int ->
  bool = "caml_rig_copy_out_byte" "caml_rig_copy_out"

external c_copy_out_wait : c -> Bytes.t -> int -> bool
  = "caml_rig_copy_out_wait"

type outs = { tickets : Bytes.t; mutable pending : int }

(* Whether [src]'s device is of this machine and its driver copies out of
   [src]'s memory. *)
let copies_out src =
  let d = runner src in
  Dev.same_machine d Dev.host
  && c_copies_out d.live.c
  && (src.mem.dev == d || mine d src.mem <> None)

(* [src] as its device [d] names it. *)
let out_named d src =
  if src.mem.dev == d then src
  else
    match mine d src.mem with
    | Some m when m != src.mem -> { src with mem = m }
    | Some _ | None -> src

(* Starts the copy out of the piece [p] of [src], named [named], into the half
   [h] from byte [base], as half [i] of [o], after the work that writes
   [src]. *)
let out_start d src named h base p o i =
  host_waits ~into_half:true src h;
  Dev.enter d;
  Rig_edge_primitive.mask ();
  match c_copy_out d.live.c named h p.boxes p.ats base o.tickets i with
  | true ->
      o.pending <- o.pending lor (1 lsl i);
      Rig_edge_primitive.unmask ()
  | false ->
      Dev.leave d;
      Rig_edge_primitive.unmask ();
      Dev.raise_lost d
  | exception e ->
      Dev.leave d;
      Rig_edge_primitive.unmask ();
      reraise e

(* Waits for half [i]'s pending piece of [o] and ends its count. *)
let out_wait d o i =
  Rig_edge_primitive.mask ();
  let ran = c_copy_out_wait d.live.c o.tickets i in
  o.pending <- o.pending land lnot (1 lsl i);
  Dev.leave d;
  Rig_edge_primitive.unmask ();
  if not ran then Dev.raise_lost d

(* Waits for half [i]'s piece of [o] if it is pending. *)
let settle_half d o i =
  if o.pending land (1 lsl i) <> 0 then begin
    ignore (c_copy_out_wait d.live.c o.tickets i : bool);
    o.pending <- o.pending land lnot (1 lsl i);
    Dev.leave d
  end

(* Waits for every pending piece of [o], masked, so no signal cuts it, on a lost
   device too: the driver's wait returns once the copy writes no more. The two
   halves are written out, since a loop's back-edge is a poll point, where a
   finaliser, a Memprof callback or, on Windows, a signal could raise between
   the waits and leave a piece unwaited. *)
let settle_out d o =
  Rig_edge_primitive.mask ();
  settle_half d o 0;
  settle_half d o 1;
  Rig_edge_primitive.unmask ()

(* [through] with [ahead], for [ps] out of [src], which [copies_out]: the driver
   of [src]'s device fills the halves of [stage]'s staging memory, a piece ahead
   of the host, which moves each on by [out_of]. A half's uses are done, since a
   device's piece takes such a half ([take_locked]), so the copy waits for the
   work that writes [src] and no other, later work on the device included. The
   host records each piece as its own transfer. *)
let out_through fn stage src ps ~dst_side ~out_of =
  let d = runner src in
  let named = out_named d src in
  let n = Array.length ps in
  let size = widest ps 0 0 in
  let prof = asking () in
  holding stage Device ~pack:0 ~size ~two:(n > 1) (fun h0 h1 ->
      let b0 = ready h0 in
      let b1 = if n > 1 then ready h1 else b0 in
      let base0 = h0.cursor in
      let i0 = half_for fn stage (Some src) h0 b0
      and o0 = half_for fn stage dst_side h0 b0 in
      let i1 = if b1 == b0 then i0 else half_for fn stage (Some src) h1 b1
      and o1 = if b1 == b0 then o0 else half_for fn stage dst_side h1 b1 in
      let o = { tickets = Bytes.create 16; pending = 0 } in
      let last = ref 0 and t0 = ref (asked prof) and t1 = ref 0 in
      (match
         out_start d src named i0 base0 ps.(0) o 0;
         for k = 0 to n - 1 do
           if k + 1 < n then begin
             let t = asked prof in
             out_start d src named
               (alternate i0 i1 (k + 1))
               0
               ps.(k + 1)
               o
               ((k + 1) land 1);
             if k land 1 = 0 then t1 := t else t0 := t
           end;
           out_wait d o (k land 1);
           let b = alternate b0 b1 k in
           record prof src b ps.(k).bytes (if k land 1 = 0 then !t0 else !t1);
           last := out_of (alternate o0 o1 k) (piece_base base0 k) ps.(k)
         done
       with
      | () -> ()
      | exception e ->
          settle_out d o;
          reraise e);
      h0.cursor <- base0 + extent Device ps h0;
      h1.cursor <- base0 + extent Device ps h1;
      !last)

(* Copies *)

(* Through staging memory, from a device's or the host's side into the other's.
   Where the host drains the halves a device fills, the device's driver fills
   them by its copy out if it has one ([out_through]). *)
let rec staged fn src dst boxes =
  let ps = pieces boxes in
  if two_stages src dst then between fn src dst ps
  else if runs src && hosted dst && copies_out src then
    out_through fn (stage_for src dst) src ps ~dst_side:(Some dst)
      ~out_of:(fun h base p -> leg_out_of fn h base dst p)
  else
    through fn (stage_for src dst) ps
      ~writer:(if runs src then Device else Host)
      ~src_side:(Some src) ~dst_side:(Some dst) ~ahead:(runs src)
      ~into:(fun h base p -> leg_into fn src h base p)
      ~out_of:(fun h base p -> leg_out_of fn h base dst p)

(* Between two devices that each stage through their own memory: [src]'s
   device fills a half of its stage, the host moves the half's bytes into a
   half of [dst]'s device's stage, and that device drains it. The leg into the
   next half runs while the host moves the last. *)
and between fn src dst ps =
  let n = Array.length ps in
  let pack = packs Host ps and size = widest ps 0 0 in
  holding (runner src) Device ~pack:0 ~size ~two:(n > 1) (fun a0 a1 ->
      holding (runner dst) Host ~pack ~size ~two:(n > 1) (fun b0 b1 ->
          let ha0 = ready a0 and hb0 = ready b0 in
          let ha1 = if n > 1 then ready a1 else ha0 in
          let hb1 = if n > 1 then ready b1 else hb0 in
          let base0 = b0.cursor in
          (* Each stage is its runner's own memory, which its legs name as
             it is. *)
          let into k =
            let p = leg_into fn src (alternate ha0 ha1 k) 0 ps.(k) in
            ignore (pipelined n p : int)
          in
          let last = ref 0 in
          into 0;
          for k = 0 to n - 1 do
            if k + 1 < n then into (k + 1);
            let ha = alternate ha0 ha1 k and hb = alternate hb0 hb1 k in
            if k >= 2 then Buffer.wait hb Buffer.Read_write;
            let base = piece_base base0 k in
            ignore (leg_run fn ~into_half:true ha 0 hb base ps.(k).bytes : int);
            last := pipelined n (leg_out_of fn hb base dst ps.(k))
          done;
          a0.cursor <- a0.bytes;
          a1.cursor <- a1.bytes;
          b0.cursor <- base0 + extent Host ps b0;
          b1.cursor <- base0 + extent Host ps b1;
          !last))

(* Copies [boxes] from [src] to [dst] through the staging memory, where no
   transfer copies them directly, recording each transfer that ran, and is
   the point of the last. *)
let undirected fn src dst boxes =
  let sd = src.mem.dev and dd = dst.mem.dev in
  if (far sd || far dd) && not (hosted src || hosted dst) then
    invalid_argf "Rig.%s: no device copies between %s and %s" fn sd.name
      dd.name
  else staged fn src dst boxes

(* [undirected]'s copy, directly where one transfer runs it. *)
let route fn src dst boxes =
  match direct fn ~into_half:false src dst boxes with
  | Some p -> p
  | None -> undirected fn src dst boxes

(* The checks of a copy that need no claim. An io device's write of its memory
   from a borrow of its own pages, or its read into them, can wait on itself
   in the system for good: a file's write from its own mapping on macOS's
   APFS. *)
let check fn src dst =
  if Buffer.share_byte src dst then
    invalid_argf "Rig.%s: the buffers overlap" fn;
  if
    Dev.is_io src.mem.dev <> Dev.is_io dst.mem.dev
    && src.mem.alloc == dst.mem.alloc
  then
    invalid_argf "Rig.%s: one buffer is a borrow of the other's io memory" fn;
  if Buffer.access dst = Read then
    invalid_argf "Rig.%s: the destination admits only reads" fn

(* Under read claims on both sides, which keep a take from writing either
   while the copy routes and the host moves bytes. The claims' release after
   it keeps the buffers reachable: a read, a write or a move hands over
   addresses only, and a collection could otherwise free their memory under
   it. Is the copy's last point, [0] for the host's. *)
let prepare src dst =
  let sd = src.mem.dev and dd = dst.mem.dev in
  Memory.check_owner src.mem;
  Memory.check_owner dst.mem;
  Memory.drain sd;
  if dd != sd then Memory.drain dd

(* A point of the host for [p], the point of a copy's last transfer, [0] for the
   host's, whose copy is done. *)
let point p = if p = 0 then Submission.mark () else p

(* [submit_copy] under its claims, a top-level function, so that taking them
   builds no closure. *)
let queue src dst boxes =
  prepare src dst;
  if Array.length boxes = 0 then 0 else route "Buffer.submit_copy" src dst boxes

let submit_copy ~src ~dst boxes =
  let fn = "Buffer.submit_copy" in
  Dev.check_held fn;
  let boxes = fitting fn ~src ~dst boxes in
  check fn src dst;
  point (Claim.reading2 fn src dst queue boxes)

(* [copy]'s transfer of its [n] bytes on [d]'s queue, as [direct] picks [d], as
   [d]'s cached copy of one run, or through staging memory where [d] does not
   map both sides. *)
let queued_run fn d src dst n =
  match (d.live.copy_engine, mine d src.mem, mine d dst.mem) with
  | Some _, Some s, Some t ->
      Submission.run_copy d ~src:(sub src s 0 n) ~dst:(sub dst t 0 n)
  | _ -> undirected fn src dst [| row n |]

(* [copy] under its claims, through its wait. The host's copy of one run builds
   no box, so it allocates nothing but an io read's arrays of one, and a queue's
   builds no box either. *)
let copied src dst n =
  let fn = "Buffer.copy" in
  prepare src dst;
  if n > 0 then
    match transfer src dst with
    | Host t ->
        let ps = asking () in
        let start = asked ps in
        Buffer.wait_points src Buffer.Read;
        Buffer.wait_points dst Buffer.Read_write;
        move_run_into fn t src 0 dst 0 n;
        record ps src dst n start
    | Queued ->
        let d = runner (queue_side src dst) in
        let p =
          if Dev.is_io d then undirected fn src dst [| row n |]
          else queued_run fn d src dst n
        in
        if p <> 0 then Dev.wait_point 0 true p
    | Staged ->
        let p = route fn src dst [| row n |] in
        if p <> 0 then Dev.wait_point 0 true p

let copy ~src ~dst =
  let fn = "Buffer.copy" in
  Dev.check_held fn;
  let n = Buffer.length src in
  if n <> Buffer.length dst then
    invalid_argf "Rig.%s: %d bytes into %d" fn n (Buffer.length dst);
  check fn src dst;
  Claim.reading2 fn src dst copied n

(* The host's values *)

let writable fn b =
  if Buffer.access b = Read then
    invalid_argf "Rig.%s: the buffer admits only reads" fn

(* The bytes of [dst], which the host does not address, through staging
   memory, holding a read claim on it as a copy does, and waiting for its
   last leg: [put h base at len] writes the [len] bytes from [dst]'s byte [at]
   into the half [h] from byte [base]. *)
let upload fn dst put =
  Claim.reading fn dst (fun () ->
      Memory.check_owner dst.mem;
      Memory.drain dst.mem.dev;
      let n = Buffer.length dst in
      if n > 0 then
        let p =
          through fn (stage_with dst) (pieces [| row n |]) ~writer:Host
            ~src_side:None ~dst_side:(Some dst) ~ahead:false
            ~into:(fun h base p ->
              for i = 0 to Array.length p.boxes - 1 do
                let x = p.boxes.(i) in
                put h (base + p.ats.(i)) x.dst_offset x.width
              done;
              0)
            ~out_of:(fun h base p -> leg_out_of fn h base dst p)
        in
        if p <> 0 then Dev.wait_point 0 true p)

(* The bytes of [src], which the host does not address, through staging
   memory, holding a read claim on it: [take h base at len] reads the [len]
   bytes from [src]'s byte [at] out of the half [h] from byte [base], after
   the leg that wrote it. *)
let download fn src take =
  Claim.reading fn src (fun () ->
      Memory.check_owner src.mem;
      Memory.drain src.mem.dev;
      let n = Buffer.length src in
      if n > 0 then begin
        let stage = stage_with src and ps = pieces [| row n |] in
        let out_of h base p =
          Buffer.wait h Buffer.Read;
          for i = 0 to Array.length p.boxes - 1 do
            let x = p.boxes.(i) in
            take h (base + p.ats.(i)) x.src_offset x.width
          done;
          0
        in
        if copies_out src then
          ignore (out_through fn stage src ps ~dst_side:None ~out_of : int)
        else
          ignore
            (through fn stage ps ~writer:Device ~src_side:(Some src)
               ~dst_side:None ~ahead:true
               ~into:(fun h base p -> leg_into fn src h base p)
               ~out_of
              : int)
      end)

(* Whether the host moves the bytes of [b] for a blit or a fill itself: [b]'s
   memory is addressed by the host and no io device owns it, whose memory
   moves through its read or write, as in [direct]. *)
let host_moved b = Buffer.host_addressed b && not (io_owned b.mem)

(* Where the host moves the buffer's bytes, the blits and [fill] claim and
   wait, move the bytes, and drop the claim, which a handler drops too: the
   move polls in bytecode, where an applied OCaml function does. Into a
   window, the stores and the owner's flush are one counted call, and the
   claim ends after them ([Claim.stored]). *)
let blit_from_string s i b j n =
  let fn = "Buffer.blit_from_string" in
  Dev.check_held fn;
  Buffer.check_range fn "string" (String.length s) i n;
  Buffer.check_range fn "buffer" (Buffer.length b) j n;
  writable fn b;
  if host_moved b then begin
    Claim.wait fn Buffer.Read_write b;
    match Buffer.blit_string s i b j n with
    | () -> Memory.claim_drop b
    | exception e ->
        Memory.claim_drop b;
        reraise e
  end
  else if Buffer.windowed b then
    Claim.stored fn b
      (fun () -> Buffer.blit_string s i (Buffer.at_window b) j n)
      ()
  else begin
    (* The view would otherwise name itself for a dead buffer; the check that
       counts runs under the claim. *)
    Buffer.check_live fn b;
    upload fn (Buffer.view b ~first:j ~length:n) (fun h base at len ->
        Buffer.blit_string s (i + at) h base len)
  end

let blit_to_bytes b i s j n =
  let fn = "Buffer.blit_to_bytes" in
  Dev.check_held fn;
  Buffer.check_range fn "buffer" (Buffer.length b) i n;
  Buffer.check_range fn "bytes" (Bytes.length s) j n;
  if host_moved b then begin
    Claim.wait fn Buffer.Read b;
    match Buffer.blit_bytes b i s j n with
    | () -> Memory.claim_drop b
    | exception e ->
        Memory.claim_drop b;
        reraise e
  end
  else begin
    Buffer.check_live fn b;
    download fn (Buffer.view b ~first:i ~length:n) (fun h base at len ->
        Buffer.blit_bytes h base s (j + at) len)
  end

(* Fills *)

(* The bytes an io device's fill writes at a time, from host memory holding
   the byte. *)
let io_fill_bytes = 1 lsl 20

(* Fills [b], memory an io device owns, with [c] through the io device's
   writes, after the work it follows. *)
let fill_io fn b c =
  let n = Buffer.length b in
  let k = Int.min n io_fill_bytes in
  let h = Buffer.create Dev.host k in
  Buffer.set_bytes h 0 k c;
  Buffer.wait_points b Buffer.Read_write;
  let rec go at =
    if at < n then begin
      let len = Int.min k (n - at) in
      io_write fn h 0 b at len;
      go (at + len)
    end
  in
  go 0

(* Fills [b] with [c] on the copy engine of the device that runs its legs
   ([runner]), reading no memory: the fill's point. *)
let fill_on_engine fn b c =
  let d = runner b in
  match (d.live.copy_engine, mine d b.mem) with
  | Some _, Some m when not (Dev.is_io d) ->
      Submission.run_set d ~dst:{ b with mem = m } c
  | _ -> invalid_argf "Rig.%s: no device sets the bytes of %s" fn b.mem.dev.name

(* A fill of [b], which the host does not move, under a read claim on it: the io
   device writes an io device's memory, and a copy engine sets any other. Is its
   point, [0] for the host's. *)
let filled fn b c =
  Memory.check_owner b.mem;
  Memory.drain b.mem.dev;
  if Buffer.length b > 0 && not (io_owned b.mem) then fill_on_engine fn b c
  else begin
    if Buffer.length b > 0 then fill_io fn b c;
    0
  end

(* Where the host addresses [b] or writes its window, the host sets its bytes
   after the work it follows, holding a read claim on [b]. *)
let fill_host fn b c =
  if Buffer.windowed b then
    Claim.stored fn b
      (fun () -> Buffer.set_bytes (Buffer.at_window b) 0 (Buffer.length b) c)
      ()
  else begin
    Claim.wait fn Buffer.Read_write b;
    match Buffer.set_bytes b 0 (Buffer.length b) c with
    | () -> Memory.claim_drop b
    | exception e ->
        Memory.claim_drop b;
        reraise e
  end

(* Whether the host sets [b]'s bytes for a fill. *)
let host_filled b = host_moved b || Buffer.windowed b

let submit_fill b c =
  let fn = "Buffer.submit_fill" in
  Dev.check_held fn;
  writable fn b;
  if host_filled b then begin
    fill_host fn b c;
    Submission.mark ()
  end
  else begin
    Buffer.check_live fn b;
    point (Claim.reading fn b (fun () -> filled fn b c))
  end

let fill b c =
  let fn = "Buffer.fill" in
  Dev.check_held fn;
  writable fn b;
  if host_filled b then fill_host fn b c
  else begin
    Buffer.check_live fn b;
    Claim.reading fn b (fun () ->
        let p = filled fn b c in
        if p <> 0 then Dev.wait_point 0 true p)
  end
