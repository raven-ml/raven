(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external reraise : exn -> 'a = "%reraise"

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let ( let* ) = Result.bind

type kind = Gpu | Bar | Host
type link = { fabric : int64; node : int }

type reach = {
  machine : Machine.t;
  bus : string; (* the GPU's, which names it on its machine *)
  space : Space.t;
  addressing : Machine.addressing;
  small_bar : bool;
  link : link option;
  route : Sysfs.route option option Atomic.t;
      (* its way up the bus, without a transport: [None] until its first use
         reads it *)
}

(* The memory a GPU addresses: the facts [reaches] and errors read, the GPU's
   function, and every mapping it holds by GPU address, so that a free or a map
   of memory it does not hold is refused. What the regions hold is counted by
   the function as a holder: its memory, pins and addresses, which its give-back
   takes back whole once it masters the bus no more, or, after a give-back that
   kept the memory, once no region is out. A request that began before the
   release may record its region after it.

   A region of system memory whose unmap the GPU did not confirm waits in
   [unconfirmed] until a free after the function's release, or the give-back. A
   mapping whose last region was freed while other GPUs map its memory waits in
   [parked], with its memory and addresses, until none does: [due] is set, under
   [lock], once one may have none left, and the owner's next call gives back
   those that have none. Once the function is released, other GPUs hold what
   they map themselves, and nothing parks. [release] empties [tables], which
   only a live GPU's requests use: a free after it writes no table.

   Another GPU's [map_peer] and [free] read [regions] and write their [peers]
   and [reached] while this GPU's owner makes its calls: those reads and every
   write of them take [lock], which holds no other lock, so no two GPUs' calls
   wait for each other in a cycle. [ties] lists the GPU's mappings of other
   GPUs' memory that count there, so that its release ends each. *)
type t = {
  reach : reach;
  bar : int;
  bar_base : int;
  bar_size : int;
  fn : Function.t; (* the GPU's function, which lends ([enter]) *)
  lock : Lock.t;
  regions : shared Tables.Address.t;
  mutable unconfirmed : region list;
  mutable parked : shared list;
  due : bool Atomic.t;
  mutable writing : writing list;
  mutable tables : Page_table.t option; (* [None] once released *)
  mutable given : int list;
      (* the GPU addresses of the mappings [bus] gave another function, which
         nothing gives back *)
  mutable ties : ties;
}

(* A region maps [mapping] for [owner]'s GPU. Its first byte lies [off] bytes
   into the mapping, as [map_host]'s does for memory that does not start on a
   page. [pinned] is the range [owner]'s function pinned for it, and [space]
   the function's hold on the mapping's addresses. *)
and region = {
  owner : t;
  mapping : Page_table.mapping;
  off : int;
  host : Window.t option;
  source : source;
  pinned : (int * int) option;
  space : Space.hold;
}

and source = Allocated | Borrowed of int | Peer of region

(* A mapping of another GPU's memory that a [map_peer] wrote or is writing:
   [over] is the origin it maps. [counted] is set while it counts there, and
   the mapping is on its GPU's [ties] as long, both in the section that
   changes the count: [prev] and [next] link it, through [self], made with
   it, so that linking allocates nothing. Once the tables hold it, [made] is
   set and [made_mapping] is the mapping, with nothing allocated between, so
   that an exception before its region is recorded leaves it for the next
   [map_peer] of [over] to adopt. The GPU holds [over]'s addresses from
   before the count. *)
and writing = {
  over : region;
  space : Space.hold; (* the GPU's hold on [over]'s addresses *)
  mutable counted : bool;
  mutable made : bool;
  mutable made_mapping : Page_table.mapping;
  self : ties;
  mutable prev : ties;
  mutable next : ties;
}

(* A list of mappings that count at their origins. *)
and ties = No_tie | Tie of writing

(* A mapping and the regions out over it: [holder] made it and holds what it
   took, and each [map_peer] of memory the GPU maps already adds a region to
   [out]. The last free gives back [holder]'s. [peers] counts other GPUs'
   mappings of [holder]'s memory that are out, and [reached] is whether
   another GPU freed one that it may still reach: its GPU did not confirm
   the unmap, or its function was released and may still master the bus.
   Such memory never goes back. A mapping of another GPU's memory counts
   there through [tie]. *)
and shared = {
  holder : region;
  mutable out : region list;
  mutable peers : int;
  mutable reached : bool;
  tie : writing option;
}

(* The GPU's page is 4 KiB, the page every format's leaf level maps
   (Page_table.format). Its large page is 2 MiB, what the level above maps: a
   leaf table is a 4 KiB page of 512 8-byte entries. Allocations of [large]
   bytes or more round to large pages, so that their tail maps with them; the
   rounding then costs at most a quarter of the allocation. *)
let page = 0x1000
let large_page = 2 lsl 20
let large = 4 * large_page
let granules = [ (0, page); (large, large_page) ]
let round_up n a = (n + a - 1) / a * a

(* Whether [n] rounded up to [a] passes [max_int]: no memory holds it. *)
let wraps n a = n > max_int - a + 1

let create ?link fn tables ~bar =
  let bar_base, bar_size =
    match Function.bar fn bar with
    | Some b -> b
    | None ->
        invalid_argf "Memory.create: %s has no BAR %d" (Function.bus fn) bar
  in
  Function.set_dma_bits fn (Page_table.pa_bits tables);
  Function.retain fn;
  {
    reach =
      {
        machine = Function.machine fn;
        bus = Function.bus fn;
        space = Page_table.space tables;
        addressing = Function.addressing fn;
        small_bar = bar_size < Page_table.memory tables;
        link;
        route = Atomic.make None;
      };
    bar;
    bar_base;
    bar_size;
    fn;
    lock = Lock.create ();
    regions = Tables.Address.create 64;
    unconfirmed = [];
    parked = [];
    due = Atomic.make false;
    writing = [];
    tables = Some tables;
    given = [];
    ties = No_tie;
  }

(* Once the function is released and no region is out, the function's memory
   no longer retains it ([Function.unretain]), here for a free whose last
   region went before the release. A request that began before the release
   and records its region after it retains it again ([keep]). *)
let settle m =
  if Function.released m.fn then
    Lock.protect m.lock (fun () ->
        if Tables.Address.length m.regions = 0 then Function.unretain m.fn)

let source r = r.source
let address r = r.mapping.va + r.off

let pages r =
  let rec from off = function
    | (_, n) :: rest when off >= n -> from (off - n) rest
    | (a, n) :: rest -> (a + off, n - off) :: rest
    | [] -> []
  in
  (r.mapping.target, from r.off r.mapping.pages)

let rec host r =
  match r.source with
  | Peer origin -> host origin
  | Allocated | Borrowed _ -> r.host

let reach m = m.reach

(* A route is read from the machine's files when a peer or another function
   first needs it, which a session that reaches neither never does: 4 ms of an
   open on an R9700. The read takes no lock, as a peer's check must not
   ([Rig_edge.Driver.peer]): checks at once, a callback's inside one
   included, each read the same files, and the first store stays. An
   exception that ends a read stores nothing, so the next check reads
   again. *)
let route (r : reach) =
  match Atomic.get r.route with
  | Some route -> route
  | None ->
      let route =
        Option.bind (Machine.files r.machine) (fun files ->
            Sysfs.route files r.bus)
      in
      ignore (Atomic.compare_and_set r.route None (Some route));
      route

let linked (r : reach) (o : reach) =
  match (r.link, o.link) with
  | Some l, Some l' -> Int64.equal l.fabric l'.fabric
  | _ -> false

(* Whether the bus carries [r]'s requests to [o]'s BAR, which only a machine
   reached without a transport tells. *)
let carried (r : reach) (o : reach) =
  match (route r, route o) with
  | Some client, Some provider -> Sysfs.forwards ~provider ~client
  | _ -> false

(* A GPU maps its own memory already. A link's entries name the peer's own
   memory, which crosses no IOMMU; a BAR's name its bus address, which the
   IOMMU translates. *)
let reaches (r : reach) (o : reach) =
  r.machine == o.machine
  && r.bus <> o.bus
  && r.space == o.space
  && (linked r o
     || r.addressing = Machine.Physical
        && o.addressing = Machine.Physical
        && (not o.small_bar) && carried r o)

(* Errors *)

let beyond m tables runs =
  let bits = Page_table.pa_bits tables in
  match List.find_opt (fun (pa, n) -> pa > (1 lsl bits) - n) runs with
  | None -> None
  | Some (pa, _) ->
      Some
        (strf
           "the peer's memory lies at 0x%x, past the %d bits of address %s's \
            page tables hold"
           pa bits m.reach.bus)

(* Allocating *)

let allocated m x mapping =
  {
    owner = m;
    mapping;
    off = 0;
    host = None;
    source = Allocated;
    pinned = None;
    space = x;
  }

(* System memory at the same address for the process and the GPU. The
   function holds the addresses from their take, so an exception, whatever
   it is, leaves them to its give-back, as it leaves the memory that may lie
   there: a refusal of the addresses comes first, before anything is
   taken. *)
let system m tables n =
  let page = Machine.page m.reach.machine in
  if wraps n page then Ok None
  else
    let n = round_up n page in
    match Space.alloc ~align:page m.reach.space (Function.holder m.fn) n with
    | None -> Ok None
    | Some x -> (
        let va = Space.address x in
        if not (Function.placed m.fn ~va n) then begin
          Space.free x;
          invalid_argf
            "Memory.alloc: %d bytes at 0x%x lie in no range Machine.reserve \
             reserved"
            n va
        end;
        let give_back view =
          Option.iter (Function.free_dma m.fn) view;
          Space.free x
        in
        match Function.alloc_dma m.fn ~va n with
        | Error _ as e ->
            give_back None;
            e
        | Ok None ->
            give_back None;
            Ok None
        | Ok (Some (view, runs)) -> (
            match
              Page_table.map ~snooped:true ~uncached:true tables ~va System
                runs
            with
            | Some mapping ->
                Ok (Some { (allocated m x mapping) with host = Some view })
            | None ->
                give_back (Some view);
                Ok None))

(* The GPU's memory, one block the process reaches through the BAR when [bar],
   placed under the BAR's end before anything is written, or [None] if no block
   fits there. *)
let gpu m tables ~uncached ~bar n =
  let unit = if n >= large then large_page else page in
  if wraps n unit then Ok None
  else
    let n = round_up n unit in
    let below = if bar then Some m.bar_size else None in
    match
      Page_table.alloc ~uncached ~contiguous:bar ?below tables
        (Function.holder m.fn) n
    with
    | None -> Ok None
    | Some (x, mapping) when not bar -> Ok (Some (allocated m x mapping))
    | Some (x, mapping) -> (
        let pa = fst (List.hd mapping.pages) in
        match Function.map ~off:pa ~length:mapping.size m.fn m.bar with
        | Ok host -> Ok (Some { (allocated m x mapping) with host = Some host })
        | Error why ->
            (* Memory the GPU may still reach stays: the GPU is lost then. *)
            ignore (Page_table.free tables x mapping : bool);
            Error why)

let positive fn n =
  if n <= 0 then invalid_argf "Memory.%s: %d bytes, expected more than 0" fn n

(* The tables of a GPU not released. A released GPU may be another instance's:
   no request writes its tables. *)
let live fn m =
  match m.tables with
  | Some tables when not (Function.released m.fn) -> tables
  | _ -> invalid_argf "Memory.%s: %s is released" fn m.reach.bus

let capacity m =
  let tables = live "capacity" m in
  {
    Rig_edge.total = Page_table.main_pool tables;
    free = Page_table.main_free tables;
  }

(* Gives back what [r] holds but its entries, with the GPU's [tables] while it
   is live: once the function is released the GPU may be another instance's, so
   a free gives back system memory, pins and addresses only, of which the
   function's give-back took back what it gave back already. The addresses go
   back last: the vendor's GPUs share the space, and another GPU's system memory
   there would be mapped over this one's. A released function that may still
   reach its memory ([Function.reaching]) keeps the memory, and so its
   addresses. *)
let give_back m tables r =
  let map = r.mapping in
  (match (r.source, map.target, r.host, tables) with
  | Allocated, System, Some view, _ -> Function.free_dma m.fn view
  | Allocated, _, Some view, Some _ -> Function.unmap_used m.fn view
  | _ -> ());
  Option.iter (fun (a, n) -> Function.unpin m.fn a n) r.pinned;
  (match (r.source, map.target, tables) with
  | Allocated, Gpu, Some tables ->
      List.iter (fun (pa, _) -> Page_table.pfree tables pa) map.pages
  | _ -> ());
  if not (Function.reaching m.fn) then Space.free r.space

(* [r]'s entry, out or parked. *)
let entry_of m r =
  match Tables.Address.find_opt m.regions r.mapping.va with
  | Some e when e.holder == r -> Some e
  | Some _ | None -> List.find_opt (fun e -> e.holder == r) m.parked

(* Under [m]'s lock: the parked mappings no other GPU maps now, taken off
   [parked], those that one may still reach dropped, which never go back. *)
let take_due m =
  Atomic.set m.due false;
  let gone, left = List.partition (fun e -> e.peers = 0) m.parked in
  m.parked <- left;
  List.filter (fun e -> not e.reached) gone

(* Whether a mapping of [r]'s memory lends its owner's function: GPU memory,
   which a reset of the owner would give out. *)
let lent r = r.mapping.target <> System

(* Links [w] first on [m]'s ties, and unlinks it, allocating nothing. Only
   [m]'s calls change [m]'s ties, each inside the section that changes [w]'s
   count, under the lock of [w]'s origin's owner. *)
let link m w =
  w.prev <- No_tie;
  w.next <- m.ties;
  (match m.ties with Tie f -> f.prev <- w.self | No_tie -> ());
  m.ties <- w.self

let unlink m w =
  (match w.prev with Tie p -> p.next <- w.next | No_tie -> m.ties <- w.next);
  (match w.next with Tie n -> n.prev <- w.prev | No_tie -> ());
  w.prev <- No_tie;
  w.next <- No_tie

(* Uncounts [w], a mapping of its origin that [m]'s GPU gave back, or never
   made, and ends its lend: [w]'s mark, its link on [m]'s ties, the origin's
   count and, for GPU memory, the lend change in one section with nothing
   between that allocates or polls, so it is uncounted once and its lend ends
   with it. Unless [gone], [m]'s GPU may still write the memory, which then
   stays reached, and the lend lasts until [m]'s function is released and
   quiet, through a record made before the section. Only the settling of the
   owner's function, which may give back its take, runs after it. The last
   one of a parked mapping makes it due, for its owner's next call. Once the
   owner's function is released, its give-back has taken back what the
   mapping held. *)
let leave m w ~gone =
  let r = w.over in
  let o = r.owner in
  let lends = lent r in
  let still = if lends && not gone then Some (Function.writer m.fn) else None in
  let section () =
    if not w.counted then false
    else
      let found = entry_of o r in
      w.counted <- false;
      unlink m w;
      (match found with
      | Some e ->
          e.peers <- e.peers - 1;
          if not gone then e.reached <- true;
          if e.peers = 0 && e.out = [] then Atomic.set o.due true
      | None -> ());
      if lends then Function.unlend_held o.fn still;
      true
  in
  if Lock.protect o.lock section && lends then Function.settle o.fn

(* Unmaps [e], a mapping no region is out over and no other GPU maps, and
   gives back its holder's, or leaves it to a free after the release if the
   GPU does not confirm the unmap. A mapping of another GPU's memory is
   uncounted there once unmapped. *)
let release_entry m tables e =
  let r = e.holder in
  let confirmed =
    match tables with
    | None -> true
    | Some tables -> Page_table.unmap tables ~va:r.mapping.va r.mapping.size
  in
  Option.iter
    (fun w -> leave m w ~gone:(confirmed && not (Function.reaching m.fn)))
    e.tie;
  (* Memory the GPU may still reach stays until the GPU is released. *)
  if confirmed then give_back m tables r
  else m.unconfirmed <- r :: m.unconfirmed

(* Gives back the parked mappings that no other GPU maps any more, on the
   owner's call, [tables] as that call has them. Each is taken off [parked]
   under [m]'s lock, so it goes back once. *)
let give_due m tables =
  if Atomic.get m.due then
    List.iter (release_entry m tables)
      (Lock.protect m.lock (fun () -> take_due m))

(* The GPU's maps of other GPUs' memory end with it, as does what its parked
   and unconfirmed mappings hold, which its function's give-back takes back,
   once the function masters the bus no more, or, if the give-back kept the
   memory, [Function.give_memory] once no region is out. *)
let release m =
  Function.release m.fn;
  m.tables <- None;
  let gone = not (Function.reaching m.fn) in
  let rec listed acc = function
    | No_tie -> acc
    | Tie w -> listed (w :: acc) w.next
  in
  List.iter (fun w -> leave m w ~gone) (listed [] m.ties);
  Lock.protect m.lock (fun () -> m.parked <- []);
  m.unconfirmed <- [];
  settle m;
  Function.give_memory m.fn

(* [using fn m f] is [f tables] for [m]'s GPU's tables, run as a use of its
   function: its tables lie behind the function's BAR windows, which a
   release that begins meanwhile leaves mapped until the use ends. The use's
   handler is the next step after its count. *)
let using fn m f =
  let tables = live fn m in
  if not (Function.use m.fn) then
    invalid_argf "Memory.%s: %s is released" fn m.reach.bus;
  match
    give_due m (Some tables);
    f tables
  with
  | r ->
      Function.unuse m.fn;
      r
  | exception e ->
      Function.unuse m.fn;
      reraise e

(* Records [r], which retains the function's memory ([Function.retain]) while
   it is out. A request that began before the release may record its region
   after [settle] let go of the memory: the give-back at the request's end
   then keeps it for the region's free. *)
let keep ?tie m r =
  let e = { holder = r; out = [ r ]; peers = 0; reached = false; tie } in
  Lock.protect m.lock (fun () ->
      Tables.Address.replace m.regions r.mapping.va e;
      Function.retain m.fn)

let alloc ?(uncached = false) m kind n =
  using "alloc" m @@ fun tables ->
  positive "alloc" n;
  let r =
    match kind with
    | Host -> system m tables n
    | Gpu -> gpu m tables ~uncached ~bar:false n
    | Bar -> gpu m tables ~uncached ~bar:true n
  in
  (match r with Ok (Some r) -> keep m r | Ok None | Error _ -> ());
  r

(* Mapping *)

(* Pinned pages map at [va], with what [r] needs to give them back. *)
let map_pinned ?writing m tables ~space ~source ~host a n =
  let va = Space.address space in
  match Function.pin m.fn a n with
  | (Error _ | Ok None) as r -> r
  | Ok (Some runs) -> (
      match
        Page_table.map ~snooped:true ~uncached:true tables ~va System runs
      with
      | None ->
          Function.unpin m.fn a n;
          Ok None
      | Some mapping ->
          (* No allocation between the table write and its record. *)
          (match writing with
          | Some w ->
              w.made_mapping <- mapping;
              w.made <- true
          | None -> ());
          Ok
            (Some
               {
                 owner = m;
                 mapping;
                 off = 0;
                 host;
                 source;
                 pinned = Some (a, n);
                 space;
               }))

(* Borrowed memory goes at addresses of the GPU's space, wherever it lies for
   the process: a process's heap and stacks lie far above the addresses a GPU's
   rings take. *)
let map_host m a n =
  using "map_host" m @@ fun tables ->
  positive "map_host" n;
  let page = Machine.page m.reach.machine in
  if n > max_int - a || wraps (a + n) page then
    Error
      (strf "%d bytes at 0x%x pass the last address of %s's machine" n a
         m.reach.bus)
  else
    let first = a / page * page in
    let bytes = round_up (a + n) page - first in
    match
      Space.alloc ~align:page m.reach.space (Function.holder m.fn) bytes
    with
    | None -> Ok None
    | Some x -> (
        let host = Some (Machine.window m.reach.machine a n) in
        match
          map_pinned m tables ~space:x ~source:(Borrowed a) ~host first bytes
        with
        | (Error _ | Ok None) as r ->
            Space.free x;
            r
        | Ok (Some r) ->
            let r = { r with off = a - first } in
            keep m r;
            Ok (Some r))

let rec origin r = match r.source with Peer o -> origin o | _ -> r

let holds m r =
  match Tables.Address.find_opt m.regions r.mapping.va with
  | Some e -> List.memq r e.out
  | None -> false

(* Refuses [r] unless it is a region of [m]'s. *)
let mine fn m r =
  if not (holds m r) then
    invalid_argf "Memory.%s: the memory at 0x%x is not %s's, or was given back"
      fn r.mapping.va m.reach.bus

(* [mine], called by another GPU's request, as its owner may be in a call. *)
let theirs fn m r = Lock.protect m.lock (fun () -> mine fn m r)

(* Peers

   Whether a region's memory may go back at its last free depends on the
   other GPUs that map it, which their owners' calls change: each change is
   one section under the owner's lock, the only lock it holds. *)

(* The refusal of [r], memory of a released GPU, with its reason: GPU memory,
   which another open may have reset and given out, or system memory that the
   GPU may still write, its bus mastering not turned off, or that its function
   holds no more. *)
let released_error r =
  let bus = r.owner.reach.bus in
  if lent r then
    Error
      (strf
         "%s was released, and another open may have reset it and given its \
          memory out"
         bus)
  else if Function.reaching r.owner.fn then
    Error (strf "%s was released, and may still write its system memory" bus)
  else Error (strf "%s was released, and holds its system memory no more" bus)

(* Counts a new mapping of the origin [r] by another GPU, under [r]'s owner's
   lock, if [r] is still out, and for GPU memory as a lend of the owner's
   function, which keeps its release from giving its take back
   ({!Function.lend}). A release begun first refuses it. The counts are its
   last steps. *)
let enter fn m r w =
  let o = r.owner in
  let counted =
    Lock.protect o.lock @@ fun () ->
    mine fn o r;
    let e = Tables.Address.find o.regions r.mapping.va in
    if lent r && not (Function.lend o.fn) then false
    else begin
      e.peers <- e.peers + 1;
      w.counted <- true;
      link m w;
      true
    end
  in
  (* A refused lend settles the owner's function outside the lock, since
     that may give back its take ({!Function.lend_refused}). *)
  if not counted then Function.lend_refused o.fn;
  counted

(* Records, with no allocation, that the tables hold [w]'s mapping. *)
let made w mapping =
  w.made_mapping <- mapping;
  w.made <- true

let no_mapping =
  {
    Page_table.va = -1;
    size = 0;
    pages = [];
    target = System;
    uncached = false;
    snooped = false;
  }

let unwrite m w = m.writing <- List.filter (fun w' -> w' != w) m.writing

(* [f w], the mapping [w] lists, of the origin's memory, counted there. A
   refusal, which takes nothing, and no room uncount it. Only an
   [Invalid_argument] before the tables hold the mapping is a refusal: one
   after, as from a callback, is not. Another exception, such as an
   asynchronous one, whose handler would meet it again at its first
   allocation, leaves [w] and the count to the next [map_peer] of the origin,
   or to the GPU's release: the next [map_peer] adopts the mapping if the
   tables hold it whole ([made]), and otherwise discards what they hold of it
   and writes it again. *)
let refused m w =
  leave m w ~gone:true;
  unwrite m w;
  Space.free w.space

let write_counted m w f =
  match f w with
  | exception (Invalid_argument _ as e) when not w.made ->
      refused m w;
      reraise e
  | (Ok None | Error _) as e ->
      refused m w;
      e
  | Ok (Some p) -> Ok (Some (p, w))

(* [f w], a new mapping of the origin [r]'s memory for another GPU, counted from
   before it writes the tables and listed in [m.writing] as [w], or the mapping
   [again] an exception left, counted unless the exception came first. [w] and
   [f] are made before the count, and the count is the last step before the
   handler. *)
let counted_map ?again m r f =
  let w =
    match again with
    | Some _ -> again
    | None -> (
        match Space.share (Function.holder m.fn) r.space with
        | None -> None
        | Some space ->
            let rec w =
              {
                over = r;
                space;
                counted = false;
                made = false;
                made_mapping = no_mapping;
                self = Tie w;
                prev = No_tie;
                next = No_tie;
              }
            in
            m.writing <- w :: m.writing;
            Some w)
  in
  match w with
  | None ->
      (* The origin's owner was given back since [map_peer] checked it. *)
      released_error r
  | Some w -> (
      w.made <- false;
      if w.counted then write_counted m w f
      else
        (* An exception before the count, [mine]'s refusal included, leaves
           [w] uncounted, and a next [map_peer] counts it. *)
        match enter "map_peer" m r w with
        | exception e ->
            unwrite m w;
            Space.free w.space;
            reraise e
        | false ->
            unwrite m w;
            Space.free w.space;
            released_error r
        | true -> write_counted m w f)

(* The region of [m] over [w]'s mapping of the origin [r]. *)
let peer_region m r w =
  let map = r.mapping in
  let pinned =
    match map.target with
    | System -> Some (Option.value r.pinned ~default:(map.va, map.size))
    | Gpu | Peer _ -> None
  in
  {
    owner = m;
    mapping = w.made_mapping;
    off = r.off;
    host = None;
    source = Peer r;
    pinned;
    space = w.space;
  }

(* A new mapping, for [m]'s GPU, of [r], another GPU's memory, at its owner's
   address. *)
let map_new ?again m tables r =
  let o = r.owner in
  let map = r.mapping in
  let mapped = function
    | Ok (Some (p, w)) ->
        let p = { p with off = r.off } in
        keep ~tie:w m p;
        unwrite m w;
        Ok (Some p)
    | (Ok None | Error _) as e -> e
  in
  if m.reach.machine != o.reach.machine then
    Error "the GPUs are on different machines"
  else if m.reach.space != o.reach.space then
    Error
      (strf
         "%s and %s address different spaces: a peer's memory maps at its \
          owner's address, which is that memory only in a space both share"
         m.reach.bus o.reach.bus)
  else
    match map.target with
    | System ->
        (* Borrowed memory is pinned where the process holds it, allocated
           memory at its own address. *)
        let a, n = Option.value r.pinned ~default:(map.va, map.size) in
        mapped
          (counted_map ?again m r (fun w ->
               map_pinned ~writing:w m tables ~space:w.space ~source:(Peer r)
                 ~host:None a n))
    | (Gpu | Peer _) when not (reaches m.reach o.reach) ->
        Error
          (strf
             "%s does not reach %s's memory: it needs a link of one fabric, or \
              both GPUs off an IOMMU, a memory BAR as large as the memory, \
              which Resizable BAR in the firmware settings gives, and a bus \
              that carries requests between them, as Linux's p2pdma decides"
             m.reach.bus o.reach.bus)
    | Gpu | Peer _ -> (
        let target, pages =
          match (m.reach.link, o.reach.link) with
          | Some _, Some l when linked m.reach o.reach ->
              (Page_table.Peer l.node, map.pages)
          | _ ->
              ( Page_table.System,
                List.map (fun (pa, n) -> (pa + o.bar_base, n)) map.pages )
        in
        match beyond m tables pages with
        | Some why -> Error why
        | None -> (
            let uncached = Some map.uncached in
            mapped
              (counted_map ?again m r (fun w ->
                   match
                     Page_table.map ~snooped:true ?uncached tables ~va:map.va
                       target pages
                   with
                   | None -> Ok None
                   | Some mapping ->
                       made w mapping;
                       Ok
                         (Some
                            {
                              owner = m;
                              mapping;
                              off = 0;
                              host = None;
                              source = Peer r;
                              pinned = None;
                              space = w.space;
                            })))))

(* Misuse is refused before anything is pinned or written: a region freed, or
   its origin freed. A released GPU's GPU memory is refused, since another open
   may have reset that GPU and given it out, and so is its system memory unless
   a stop keeps it for the regions out and turns the bus mastering off
   ([Function.keeps_dma]). Memory the GPU maps already, its own or a peer's it
   mapped, lies at its owner's address, so a new region there shares that
   mapping. *)
let map_peer m r =
  using "map_peer" m @@ fun tables ->
  theirs "map_peer" r.owner r;
  let r = origin r in
  theirs "map_peer" r.owner r;
  let gone =
    m.reach.machine == r.owner.reach.machine
    && Function.released r.owner.fn
    && (lent r || not (Function.keeps_dma r.owner.fn))
  in
  let left = List.find_opt (fun w -> w.over == r) m.writing in
  match Tables.Address.find_opt m.regions r.mapping.va with
  | _ when gone -> released_error r
  | None -> (
      match left with
      | Some w when w.made ->
          (* An exception left the tables holding this mapping, counted at
             [r]'s owner, before its region was recorded. *)
          let p = peer_region m r w in
          keep ~tie:w m p;
          unwrite m w;
          Ok (Some p)
      | Some w ->
          (* An exception left part of it, or none, in the tables. *)
          ignore
            (Page_table.discard tables ~va:r.mapping.va r.mapping.size : bool);
          map_new ~again:w m tables r
      | None -> map_new m tables r)
  | Some e when origin e.holder != r ->
      invalid_argf "Memory.map_peer: %s maps other memory at 0x%x" m.reach.bus
        r.mapping.va
  | Some e ->
      (* A region recorded after an exception left [w] keeps it. *)
      Option.iter (unwrite m) left;
      let p =
        {
          e.holder with
          off = r.off;
          host = None;
          source = Peer r;
          pinned = None;
        }
      in
      Lock.protect m.lock (fun () -> e.out <- p :: e.out);
      Ok (Some p)

(* Giving memory to another function

   Another function of the machine, such as a network adapter, reaches GPU
   memory at its bus address through the memory BAR, as a peer GPU does
   ([map_new]), and system memory at its physical address. Neither request
   may cross an IOMMU that translates it, and a BAR request must take a route
   Linux's p2pdma allows (drivers/pci/p2pdma.c). The function's writes go to
   the memory itself, whatever the GPU's tables say, and nothing tells this
   library when they stop: so the memory is never given back, and the GPU's
   function stays the process's ([Function.keep]). *)

let refuse fmt = Printf.ksprintf (fun s -> Error s) fmt

let reach_check m files ~client =
  let gpu = m.reach.bus in
  if m.reach.addressing = Machine.Iommu then
    refuse
      "%s is behind an IOMMU, which translates its requests and not another \
       function's"
      gpu
  else if Sysfs.translates files client then
    refuse "%s is behind an IOMMU, which translates its requests" client
  else Ok ()

let bar_check m files ~client =
  let gpu = m.reach.bus in
  if m.reach.small_bar then
    refuse
      "%s's memory BAR is smaller than its memory; Resizable BAR in the \
       firmware settings makes it as large"
      gpu
  else
    match (route m.reach, Sysfs.route files client) with
    | Some provider, Some client when Sysfs.forwards ~provider ~client -> Ok ()
    | _ ->
        refuse
          "the bus does not carry %s's requests to %s's memory BAR, as Linux's \
           p2pdma decides"
          client gpu

let known m client =
  match Machine.functions m.reach.machine with
  | Error why ->
      refuse "listing the functions of %s's machine: %s" m.reach.bus why
  | Ok ids when List.exists (fun (id : Machine.id) -> id.bus = client) ids ->
      Ok ()
  | Ok _ -> refuse "%s names no PCI function of %s's machine" client m.reach.bus

let bus m r ~client =
  ignore (live "bus" m : Page_table.t);
  mine "bus" m r;
  if r.source <> Allocated then
    invalid_argf "Memory.bus: the memory at 0x%x is not memory alloc gave"
      r.mapping.va;
  let* () =
    if Option.is_none (Bus_address.numbers client) then
      refuse "%S is no PCI bus address, expected DDDD:BB:DD.F" client
    else Ok ()
  in
  let* files =
    match Machine.files m.reach.machine with
    | Some files -> Ok files
    | None ->
        refuse
          "%s's machine is reached through a transport, which no other \
           function's requests cross"
          m.reach.bus
  in
  let* () = known m client in
  let* () = reach_check m files ~client in
  let map = r.mapping in
  let* runs =
    match map.target with
    | Page_table.System -> Ok map.pages
    | Gpu | Peer _ ->
        let* () = bar_check m files ~client in
        Ok (List.map (fun (pa, n) -> (pa + m.bar_base, n)) map.pages)
  in
  if not (List.mem map.va m.given) then m.given <- map.va :: m.given;
  Function.keep m.fn;
  Ok runs

(* Freeing *)

(* What a free leaves of a mapping: other regions out over it, nothing,
   nothing with memory that another GPU maps, or nothing with memory that
   never goes back: another GPU may still reach it, or another function was
   given it ({!bus}). *)
type left = Others | Last | Parked | Kept

(* Takes [r] off its entry [e] of [m], under [m]'s lock. The last region of a
   mapping whose memory another GPU maps parks it, with its memory and
   addresses, in the same section, so that [leave] finds it, while the GPU is
   [live]. Once its release has begun, the other GPU's counts keep what it
   maps, and the owner's go back. The last region out of a released GPU
   lets go of its function in the step that takes it off, with nothing
   between that allocates or polls, so that no exception leaves the function
   retained with no region out. [released] is read in the section: a free
   that began as a use before the release has [live] set. *)
let take_off m e r ~live =
  let given = List.mem r.mapping.va m.given in
  Lock.protect m.lock @@ fun () ->
  let out = List.filter (fun r' -> r' != r) e.out in
  e.out <- out;
  if out <> [] then Others
  else begin
    Tables.Address.remove m.regions r.mapping.va;
    if Function.released m.fn && Tables.Address.length m.regions = 0 then
      Function.unretain m.fn;
    if e.reached || given then Kept
    else if e.peers > 0 && live then begin
      m.parked <- e :: m.parked;
      Parked
    end
    else Last
  end

(* Gives back the regions whose unmap the GPU did not confirm, each taken
   off [unconfirmed] before its give-back, with nothing between that
   allocates or polls, so that an exception leaves the rest to the next
   free and gives none back twice. *)
let rec give_unconfirmed m =
  match m.unconfirmed with
  | [] -> ()
  | r :: rest ->
      m.unconfirmed <- rest;
      give_back m None r;
      give_unconfirmed m

(* The last region out over a mapping gives the mapping back, or parks it
   while another GPU maps its memory. [tables] are the GPU's while the free
   counts as a use of the function. *)
let free_with m r tables =
  let e = Tables.Address.find m.regions r.mapping.va in
  (match take_off m e r ~live:(Option.is_some tables) with
  | Others | Parked | Kept -> ()
  | Last -> release_entry m tables e);
  give_due m tables;
  if Option.is_none tables then give_unconfirmed m;
  settle m

(* A free that writes the GPU's tables, through its BAR windows, counts as a
   use of the function, as [using]'s requests do, so that a release that
   begins meanwhile leaves the function's give-back, which unmaps them, to
   the free's end. The use's handler is the next step after its count. Once
   a release has begun the free writes no table, and the last region's free
   gives back what a give-back kept ([Function.give_memory]). *)
let free m r =
  mine "free" m r;
  if Function.use m.fn then (
    match free_with m r m.tables with
    | () -> Function.unuse m.fn
    | exception e ->
        Function.unuse m.fn;
        reraise e)
  else begin
    free_with m r None;
    Function.give_memory m.fn
  end
