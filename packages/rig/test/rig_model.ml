(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* rig's public API against a reference written from rig.mli, over every kind of
   device the machine has: the host, software devices, Polled devices in several
   configurations, the disk and the GPUs present.

   The reference holds what rig.mli names: devices and whether they are lost,
   memories with their bytes, stamps, claims and kept values, and the buffers
   over them. Every call takes effect in the reference at once, in program
   order. The system observes bytes only through rig's own order (Buffer.wait,
   Buffer.copy), so a correct rig shows the reference's bytes whenever its
   devices ran the work. Polled devices run only when the program runs them or a
   wait sleeps, which keeps that window open.

   Buffers, submissions and kept values live in cells: a creation fills a cell,
   a drop empties it, and a call may use its operand for the last time, emptying
   its cell before the call, so the operand is unreachable during it. A
   collection is a command, so a counterexample shows where it fell. Outcomes
   rig.mli leaves open are judged: whether a faulted device's loss shows yet, a
   borrow a driver may refuse, a budget's refusal while memory may be cached.

   The caller's own exclusion is a lock per memory, taken by the calls that
   access bytes on the host and by submits: rig orders a host access after the
   work submitted before it, and leaves to its caller the work submitted while
   one runs (rig.mli, Host access). *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled
module S = Rig_support

let strf = Printf.sprintf

(* Devices *)

type config = {
  label : string;
  capacity : int;
  copies : bool;
  visible : bool;
  transport : bool;
  peers : bool;
  stores : bool;
  waits : bool;
  unknown : bool;
  maps_host : bool;
  itself : bool;
  may_block : bool;
  lag : int;
}

let polled =
  {
    label = "polled";
    capacity = 1024;
    copies = true;
    visible = true;
    transport = false;
    peers = true;
    stores = false;
    waits = false;
    unknown = false;
    maps_host = true;
    itself = false;
    may_block = false;
    lag = 1;
  }

(* Whether the host addresses every region of a Polled device of [c]: its
   [host_addresses] fact (rig_support.mli). *)
let host_addresses c = c.visible && not c.transport

(* Polled's configurations and the weight each is drawn with: memory the host
   does not address is what a device's queue copies, so it weighs most. Only the
   host copies the memory of a device that runs no copy: [copies = false] keeps
   [visible]. A device whose queue stores its word keeps a word of its own: rig
   spins a still interval, 200 ms, on such a word in its array before it sleeps
   in the driver, which is where Polled runs its queue. *)
let configs =
  [
    (1, polled);
    (5, { polled with label = "polled-hidden"; visible = false });
    ( 1,
      {
        polled with
        label = "polled-hidden-tight";
        visible = false;
        capacity = 2;
      } );
    (* A copy's submission is two parts: the copy and the C call that names the
       submit's slots ({!named}). *)
    (1, { polled with label = "polled-tight"; capacity = 2 });
    (1, { polled with label = "polled-transport"; transport = true });
    ( 1,
      {
        polled with
        label = "polled-stores";
        stores = true;
        waits = true;
        transport = true;
      } );
    (1, { polled with label = "polled-waits"; waits = true });
    (1, { polled with label = "polled-copyless"; copies = false });
    (1, { polled with label = "polled-unknown"; unknown = true });
    (1, { polled with label = "polled-alone"; peers = false });
    (1, { polled with label = "polled-mapless"; maps_host = false });
    (* A submit that blocks for room waits for the driver's own thread to run
       the queue, as the program's thread is inside that submit. *)
    ( 1,
      {
        polled with
        label = "polled-blocking";
        may_block = true;
        capacity = 2;
        itself = true;
      } );
  ]

type gpu = Metal | Cuda | Nv | Amd
type kind = Host | Memory | Disk | Polled of config | Gpu of gpu

let kind_name = function
  | Host -> "host"
  | Memory -> "memory"
  | Disk -> "disk"
  | Polled c -> c.label
  | Gpu Metal -> "metal"
  | Gpu Cuda -> "cuda"
  | Gpu Nv -> "nv"
  | Gpu Amd -> "amd"

let opened_gpu g =
  let get = function Ok d -> d | Error e -> failwith e in
  match g with
  | Metal -> get (Rig.open_ (Rig_metal.gpu 0))
  | Cuda -> get (Rig.open_ (Rig_cuda.gpu 0))
  | Nv -> get (Rig.open_ (Rig_nv_support.opener 0))
  | Amd -> get (Rig.open_ (Rig_amd_support.gpu ()))

(* A GPU opens once per process, on first use, and again once a program lost it:
   its queue may wait on a lost Polled device's work. *)
let gpu_lock = Mutex.create ()
let gpus_opened = ref []

let gpu_device g =
  Mutex.protect gpu_lock @@ fun () ->
  match List.assoc_opt g !gpus_opened with
  | Some d when Rig.lost d = None -> d
  | _ ->
      let d = opened_gpu g in
      gpus_opened := (g, d) :: List.remove_assoc g !gpus_opened;
      d

(* The GPUs present, each with whether it makes [Mapped] memory: Metal does,
   CUDA makes none (rig_cuda.mli), NV and AMD make it where their path offers it
   (Rig.offers). Probed at the first draw of a device, so that the reference
   reads facts and opens nothing. *)
let gpus =
  lazy
    (List.concat
       [
         (if Rig_metal_support.present () then [ (Metal, true) ] else []);
         (if Rig_cuda_support.present () then [ (Cuda, false) ] else []);
         (if Rig_nv_support.present () then
            [ (Nv, Rig.offers (gpu_device Nv) Rig.Mapped) ]
          else []);
         (if Rig_amd_support.present () then
            [ (Amd, Rig.offers (gpu_device Amd) Rig.Mapped) ]
          else []);
       ])

let present () = List.map fst (Lazy.force gpus)

(* Files *)

let file_count = Atomic.make 0

(* Bytes *)

(* A pattern repeats every 251 bytes, a prime, so that no power-of-two offset
   repeats it. *)
let period = 251

(* The byte at [j], below [period], of [seed]'s pattern. *)
let pattern_byte seed j = ((seed * 131) + (j * 7)) land 255

(* [n] bytes of [seed]'s pattern; with [from], its bytes from that offset on. *)
let pattern ?(from = 0) seed n =
  let b = Bytes.create n in
  let k = min n period in
  for i = 0 to k - 1 do
    let j = (from + i) mod period in
    Bytes.unsafe_set b i (Char.unsafe_chr (pattern_byte seed j))
  done;
  let filled = ref k in
  while !filled < n do
    let m = min !filled (n - !filled) in
    Bytes.blit b 0 b !filled m;
    filled := !filled + m
  done;
  b

(* The reference *)

(* A device: lost once the system showed its loss, [Faulting] while it may show
   it (a fault or a failure armed, or work that waited on such a device). *)
type state = Fine | Faulting | Lost

(* Where a buffer's bytes are for a copy: memory the host addresses, an io
   device's, a window the host writes and a device reads ([Mapped] memory of a
   device whose memory the host does not address), or none of these. *)
type locality = Local | Io | Remote | Window

type rdev = {
  id : int;
  kind : kind;
  mutable state : state;
  mutable budget : int;
  mutable seen : int;  (** The last value the system showed assigned. *)
  mutable made : rmem list;  (** Memories the device allocated. *)
  mutable followers : rdev list;
      (** Devices whose queue may wait on this device's work. *)
  mutable kept : int;
      (** The bytes of the largest staged fill or read through its own staging
          memory that ended on one domain since that memory last may have
          returned ({!staged}). *)
}

(* A memory's stamps as the reference knows them: the device of its last write
   and those of its uses, where the reference knows them, and the devices that
   may have made them, where a copy's route leaves it open. *)
and rstamps = {
  mutable writer : rdev option;
  mutable writers : rdev list;
  mutable users : rdev list;
  mutable maybe : rdev list;
}

and mkind = Heap | Array | Owned of Rig.memory | File of bool

(* Bytes a call wrote at once: a pattern, one byte or unknown. *)
and part =
  | Pattern of { seed : int; from : int }  (** [pattern ~from seed], known. *)
  | Filled of char  (** Known bytes, each this one. *)
  | Unknown

(* The [len] bytes of a memory from offset [at]. *)
and run = { at : int; len : int; part : part }

and rmem = {
  owner : rdev;
  mkind : mkind;
  size : int;
  mutable runs : run list;
      (** Its bytes from offset 0 on. A call's write replaces the runs it
          covers, so a replay of the reference allocates for the calls, never
          for a memory's size: copies of up to 68 KiB per memory, made in each
          replay, were most of the two-domain law's collections. *)
  stamps : rstamps;
  mutable readers : int;  (** Read claims. *)
  mutable holds : int;  (** Submissions in cells that hold it. *)
  mutable dropped : bool;
      (** Whether a submission that held it was dropped: its hold goes once it
          is collected, which the model does not see. *)
  mutable generation : int;
  mutable home : locality;  (** Its owner's buffers' locality. *)
}

and rkept = { kstamps : rstamps }

type rbuf = {
  mem : rmem;
  first : int;
  length : int;
  on : rdev;
  gen : int;
  local : locality;
}

type rworld = {
  two : bool;  (** Calls may run on two domains at once. *)
  forks : bool;  (** Calls fork children, whose own demands are the run's. *)
  mutable devs : rdev list;
  mutable next_dev : int;
  mutable subs : rsub list;
  mutable cells : rcell list;  (** In the order they were made. *)
}

and rcell = { w : rworld; mutable rb : rbuf option }
and rsub = { subw : rworld; mutable sub : sub option }

and sub = {
  dev : rdev;
  copy : (rbuf * rbuf) option;  (** A copy part, or a fill. *)
  held : rkept option;
  words : bool;
      (** Words that use the read slot and write the write slot, and move no
          byte. *)
}

(* Whether a submission on a device of [kind] has a read and a write slot: a
   GPU's copy has none, since no part of it names them. *)
let slotted = function Gpu _ -> false | _ -> true

type rkcell = { kw : rworld; mutable k : rkept option; mutable dropped : bool }

let empty_stamps () = { writer = None; writers = []; users = []; maybe = [] }

let new_dev w kind =
  let r =
    {
      id = w.next_dev;
      kind;
      state = Fine;
      budget = 1 lsl 30;
      seen = 0;
      made = [];
      followers = [];
      kept = 0;
    }
  in
  w.next_dev <- w.next_dev + 1;
  w.devs <- w.devs @ [ r ];
  r

let new_world two forks =
  let w = { two; forks; devs = []; next_dev = 0; subs = []; cells = [] } in
  ignore (new_dev w Host);
  ignore (new_dev w Disk);
  w

let host w = List.nth w.devs 0
let disk w = List.nth w.devs 1

let new_mem owner mkind size part =
  let m =
    {
      owner;
      mkind;
      size;
      runs = (if size = 0 then [] else [ { at = 0; len = size; part } ]);
      stamps = empty_stamps ();
      readers = 0;
      holds = 0;
      dropped = false;
      generation = 0;
      home = Local;
    }
  in
  owner.made <- m :: owner.made;
  m

let whole m local on =
  m.home <- local;
  { mem = m; first = 0; length = m.size; on; gen = 0; local }

let dead b = b.gen < b.mem.generation
let spans b = b.first = 0 && b.length = b.mem.size

(* Memory outside the claims, or [Read] memory, is never taken. *)
let never_taken m = match m.mkind with Array | File _ -> true | _ -> false
let read_only m = m.mkind = File false

let overlaps a b =
  a.mem == b.mem && a.length > 0 && b.length > 0
  && a.first < b.first + b.length
  && b.first < a.first + a.length

(* Whether one of [a] and [b] is a file and the other a borrow of its pages,
   which a copy refuses whatever their bytes. *)
let own_pages a b = a.mem == b.mem && a.on.kind = Disk <> (b.on.kind = Disk)
let is_polled r = match r.kind with Polled _ -> true | _ -> false

let runs_on_host r =
  match r.kind with Host | Memory | Polled _ -> true | _ -> false

(* Verdicts *)

(* What a call may answer besides its result: [invalid], [Invalid_argument]
   required; [must], devices of which a loss is reported if one is lost; [may],
   those whose loss the call may report; [oom], an [Out_of_memory]. *)
type verdict = {
  mutable invalid : bool;
  mutable must : rdev list;
  mutable may : rdev list;
  mutable oom : [ `No | `May | `Must ];
  mutable waited : rdev list;  (** Every device the call may wait for. *)
}

let verdict () =
  { invalid = false; must = []; may = []; oom = `No; waited = [] }

(* The call uses [devs]; with [maybe], it may. *)
let uses ?(maybe = false) v devs =
  List.iter
    (fun r ->
      v.waited <- r :: v.waited;
      match r.state with
      | Lost when not maybe -> v.must <- r :: v.must
      | Lost | Faulting -> v.may <- r :: v.may
      | Fine -> ())
    devs

(* The call waits for [st]'s last write, or with [all], for every point. A lost
   device's point raises its loss only if the device had not reached it when
   lost, which the reference does not know. *)
let waits ?(all = false) v (st : rstamps) =
  if all then
    uses ~maybe:true v
      (Option.to_list st.writer @ st.users @ st.writers @ st.maybe)
  else uses ~maybe:true v (Option.to_list st.writer @ st.writers)

(* The call uses the buffer [b]: memory a lost device allocated, and a lost
   device's borrow, raise its loss. *)
let owned v b = uses v [ b.on; b.mem.owner ]

(* The call reads memory [m]: it waits for its last write. *)
let reads v m = waits v m.stamps

(* The call writes memory [m]: it waits for every point of it. *)
let waits_all v m = waits ~all:true v m.stamps
let invalid_if v c = if c then v.invalid <- true

(* [r] may be lost, and so may the devices whose queue may wait on its work. *)
let rec faulting r =
  if r.state = Fine then begin
    r.state <- Faulting;
    List.iter faulting r.followers
  end

(* A device whose queue waits on others' work, which a GPU's and Polled's do,
   may be lost with a device whose point its work follows, now or once that
   device faults. *)
let follows dev v =
  let waits_in_queue =
    match dev.kind with
    | Polled _ | Gpu _ -> true
    | Host | Memory | Disk -> false
  in
  if waits_in_queue then begin
    List.iter
      (fun r ->
        if r != dev && not (List.memq dev r.followers) then
          r.followers <- dev :: r.followers)
      v.waited;
    if List.exists (fun r -> r.state <> Fine && r != dev) (v.must @ v.may) then
      faulting dev
  end

exception Empty

(* A device's loss, by its index in the program, [-1] for a device of no
   program, and its message. *)
exception Lost_at of int * string
exception Oom_at of int
exception Skipped

(* [r] showed its loss: the devices whose queue may wait on its work may be lost
   with it. *)
let lost_dev r =
  r.state <- Lost;
  List.iter faulting r.followers

let lose w k = List.iter (fun r -> if r.id = k then lost_dev r) w.devs

(* A demand that a case reached [label], on one domain: on two, whether a case
   reaches it is the scheduler's. *)
let seen w label c = if not (w.two || w.forks) then cover label c

(* Staging memory that no copy holds may have returned ({!staged}): [r]'s, or
   every device's, as reclamation's second round returns it. *)
let returned r = r.kept <- 0
let all_returned w = List.iter returned w.devs

(* Judges the system's [outcome] by [v], applying [ok] to a result. A loss the
   call may report runs [lost]: the call's work may have run in part. A call
   whose allocation the budget may refuse may reclaim, which returns staging
   memory. *)
let judge ?(lost = ignore) w v outcome ok =
  if v.oom <> `No then all_returned w;
  let losable k =
    List.exists (fun r -> r.id = k && r.state <> Fine) (v.must @ v.may)
  in
  seen w "a call reports a loss it must"
    (v.must <> [] && Result.is_error outcome);
  match outcome with
  | Error (Invalid_argument _) when v.invalid -> ()
  | Error (Lost_at (k, _)) when losable k ->
      seen w "a call reports a device's loss" true;
      lose w k;
      lost ()
  | Error (Oom_at _) when v.oom <> `No ->
      seen w "an allocation the budget refuses" true
  | Error e -> raise e
  | Ok x -> (
      if v.invalid then fail "returned where Invalid_argument is required";
      if v.oom = `Must then fail "returned where Out_of_memory is required";
      match List.find_opt (fun r -> r.state = Lost) v.must with
      | Some r -> failf "returned though %s is lost" (kind_name r.kind)
      | None -> ok x)

(* Stamps *)

let add x l = if List.memq x l then l else x :: l
let use st d = st.users <- add d st.users
let maybe_use st d = st.maybe <- add d st.maybe

let write st d =
  st.writer <- Some d;
  st.writers <- [];
  use st d

let maybe_write st d =
  st.writers <- add d st.writers;
  maybe_use st d

let device_work r = match r.kind with Host | Disk -> false | _ -> true

(* The stamps a copy leaves, by its route (rig.mli, Buffer.copy): the host
   copies between memory it addresses and through io devices, and from memory it
   addresses into a window; otherwise the destination's device when only the
   source is the host's, the source's otherwise, directly or through staging
   memory, whose legs run on each side's device. A copy out of a window is a
   device's. *)
let copy_stamps src dst =
  let sd = src.on and dd = dst.on in
  let st = src.mem.stamps and dt = dst.mem.stamps in
  let on d f = if device_work d then f d in
  match (src.local, dst.local) with
  | (Local | Io), (Local | Io) | Local, Window -> ()
  | Local, Remote ->
      on dd (maybe_use st);
      on dd (write dt)
  | Io, Remote -> on dd (write dt)
  (* Through staging, whose leg into the window the host or the device runs. *)
  | Io, Window -> on dd (maybe_write dt)
  | (Remote | Window), (Local | Io) ->
      on sd (use st);
      on sd (maybe_write dt)
  | (Remote | Window), (Remote | Window) ->
      on sd (use st);
      on dd (maybe_use st);
      on sd (maybe_write dt);
      on dd (maybe_write dt)

(* [r]'s bytes from [k] bytes in on. *)
let run_from k r =
  let part =
    match r.part with
    | Pattern p -> Pattern { p with from = p.from + k }
    | (Filled _ | Unknown) as other -> other
  in
  { at = r.at + k; len = r.len - k; part }

(* The parts of [runs] from offset [first], [length] bytes of them. *)
let runs_of first length runs =
  let last = first + length in
  List.filter_map
    (fun r ->
      let lo = max r.at first and hi = min (r.at + r.len) last in
      if lo >= hi then None
      else Some { (run_from (lo - r.at) r) with len = hi - lo })
    runs

(* [rs], runs from offset [first], [length] bytes of them, over [m]'s. *)
let overwrite m first length rs =
  let last = first + length in
  m.runs <- runs_of 0 first m.runs @ rs @ runs_of last (m.size - last) m.runs

(* [part] over [b]'s bytes. *)
let set_part b part =
  if b.length > 0 then
    overwrite b.mem b.first b.length [ { at = b.first; len = b.length; part } ]

(* [src]'s bytes into [dst]'s. *)
let blit src dst =
  let shift r = { r with at = r.at - src.first + dst.first } in
  overwrite dst.mem dst.first src.length
    (List.map shift (runs_of src.first src.length src.mem.runs))

(* Bytes a call may have written in part. *)
let unknown b = set_part b Unknown
let set_pattern b seed = set_part b (Pattern { seed; from = 0 })
let set_byte b c = set_part b (Filled c)

(* The first [i] below [len] at which [s.[o + i]] is not byte [i] of [pattern
   ~from seed], or [len]. *)
let pattern_differs ~from seed s o len =
  let rec go i j =
    if i >= len then len
    else if Char.code (String.unsafe_get s (o + i)) <> pattern_byte seed j then
      i
    else go (i + 1) (if j = period - 1 then 0 else j + 1)
  in
  go 0 (from mod period)

(* Whether [s] is [pattern ~from seed (String.length s)]. *)
let is_pattern ?(from = 0) seed s =
  let n = String.length s in
  pattern_differs ~from seed s 0 n = n

let check_bytes b s =
  if String.length s <> b.length then
    failf "read %d bytes of a %d-byte buffer" (String.length s) b.length;
  let differs i expected =
    failf "byte %d of %d is %#x, the reference's %#x" i b.length
      (Char.code s.[i])
      expected
  in
  List.iter
    (fun r ->
      let o = r.at - b.first in
      match r.part with
      | Unknown -> ()
      | Filled c ->
          for i = o to o + r.len - 1 do
            if s.[i] <> c then differs i (Char.code c)
          done
      | Pattern { seed; from } ->
          let i = pattern_differs ~from seed s o r.len in
          if i < r.len then
            differs (o + i) (pattern_byte seed ((from + i) mod period)))
    (runs_of b.first b.length b.mem.runs)

(* Budgets *)

(* Whether [m] counts in its owner's budget for sure. *)
let counts m =
  match (m.owner.kind, m.mkind) with
  | Polled c, Owned _ when host_addresses c -> true
  | Polled _, Owned (Rig.Device | Rig.Mapped) -> true
  | _ -> false

(* Whether an allocation of [n] bytes on [d] may be refused: past what [d]'s
   memories may hold; on two domains, where the other domain's allocations and
   budgets change what [d] holds at the same time; and under a lowered budget,
   which memory a pooled device kept from earlier programs may fill, such as
   memory whose stamps name a lost device. *)
let may_refuse w d made n = made + n > d.budget || w.two || d.budget < 1 lsl 30

(* The bytes of [d]'s budget that live buffers hold for sure: those of cells and
   of submissions' parts. *)
let live_bytes w d =
  let live =
    List.filter_map (fun c -> c.rb) w.cells
    @ List.concat_map
        (fun s ->
          match s.sub with
          | Some { copy = Some (a, b); _ } -> [ a; b ]
          | _ -> [])
        w.subs
  in
  List.fold_left
    (fun n m ->
      if counts m && List.exists (fun b -> b.mem == m) live then n + m.size
      else n)
    0 d.made

(* The bytes of [d]'s budget its memories may hold. *)
let made_bytes d =
  List.fold_left (fun n m -> if counts m then n + m.size else n) 0 d.made

(* Staging memory *)

(* A copy that no device runs in one transfer goes through staging memory:
   allocations of at most 32 MiB, each made at the first copy whose bytes need
   it, and kept until free_cache, set_budget, reclamation or a mapping without
   room returns it (rig.mli, Buffer copying). A copy takes an allocation large
   enough whose work is done before it makes one. The model's sizes are under a
   piece, so a copy needs one allocation, of at most [half_bytes]. *)
let half_bytes = 32 * 1024 * 1024

(* How a copy meets a buffer: as its source, or as its destination from memory
   of the given locality. *)
type side = Out_of | Into of locality

(* The device whose own staging memory a copy that meets [b] on [side] may go
   through, where its halves count in that device's budget. Memory the host
   addresses the host copies, and the host writes a window from memory it
   addresses. A copy of other memory, out of a window included, runs on [b]'s
   device, or on its memory's where [b]'s runs no copy, and a device that maps
   no host memory stages through memory of its own that the host addresses,
   which counts in its budget where the host addresses its memory (rig.mli,
   Buffer.copy, Rig.Mapped and budgets). *)
let own_stage side b =
  let by_device =
    match (b.local, side) with
    | Remote, _ | Window, (Out_of | Into (Io | Remote | Window)) -> true
    | (Local | Io), _ | Window, Into Local -> false
  in
  if not by_device then None
  else
    let runner =
      match b.on.kind with
      | Polled { copies = false; _ } -> b.mem.owner
      | _ -> b.on
    in
    match runner.kind with
    | Polled ({ maps_host = false; _ } as c) when host_addresses c ->
        Some runner
    | _ -> None

(* The devices whose own staging memory a copy of [a] into [b] may go
   through. *)
let copy_stages a b =
  List.filter_map Fun.id [ own_stage Out_of a; own_stage (Into a.local) b ]

(* A copy of [n] bytes through [r]'s own staging memory: the budget may refuse
   the allocation it makes, unless an allocation of [n] bytes or more is known
   kept with its work done. A loss replaces an allocation whose stamps name the
   lost device's unfinished work, so none is known kept while a device may be
   lost. *)
let stages w v r n =
  let kept =
    if List.exists (fun d -> d.state <> Fine) w.devs then 0 else r.kept
  in
  if v.oom = `No && n > kept && may_refuse w r (made_bytes r) half_bytes then
    v.oom <- `May

(* A staged fill or read of [n] bytes through [r]'s own staging memory ended: on
   one domain, its allocation is kept, its work done, until that memory may
   return. On two, the other domain's copies may hold it. *)
let staged w n r = if not w.two then r.kept <- Int.max r.kept n

(* The system *)

type sdev = { d : Rig.t; skind : kind; p : P.t option; mutable spoiled : bool }

(* Polled and software devices go back to a pool when their program ends, unless
   a fault or a failure was armed on them, they are lost, or the drain of their
   work fails: a budgeted device's queues may need room to grow. Those close: a
   Polled device that runs itself keeps its thread until its stop. *)
let pool_lock = Mutex.create ()
let pool : sdev list ref = ref []
let opened = Atomic.make 0

let fresh kind =
  let name () =
    strf "model:%s-%d" (kind_name kind) (Atomic.fetch_and_add opened 1)
  in
  let device d = { d; skind = kind; p = None; spoiled = false } in
  match kind with
  | Host -> device Rig.host
  | Disk -> device Rig_disk.device
  | Gpu g -> device (gpu_device g)
  | Memory -> device (Result.get_ok (Rig.software (name ())))
  | Polled c ->
      let d, p =
        P.open_ ~capacity:c.capacity ~copies:c.copies ~host_visible:c.visible
          ~transport:c.transport ~peers:c.peers ~maps_host:c.maps_host
          ~completion:(if c.stores then `Store else `Host)
          ~waits:c.waits
          ~answer:(if c.unknown then `Unknown else `Stopped)
          ~runs:(if c.itself then `Itself else `When_slept)
          ~may_block:c.may_block ~lag:c.lag (name ())
      in
      { d; skind = kind; p = Some p; spoiled = false }

let take_device kind =
  let pooled =
    Mutex.protect pool_lock (fun () ->
        match List.partition (fun s -> s.skind = kind) !pool with
        | s :: rest, others ->
            pool := rest @ others;
            Some s
        | [], _ -> None)
  in
  match pooled with Some s -> s | None -> fresh kind

(* Waits for [d]'s work: an empty submission follows every earlier value. The
   host and the disk run no submitted work, and their copies return done. *)
let drain d =
  if not (Rig.equal d Rig.host || Rig.equal d Rig_disk.device) then
    Rig.Point.wait (Rig.submit (Sub.make d [||]) ~buffers:[||] ~args:[||])

let give_device s =
  match s.skind with
  | Host | Disk | Gpu _ -> ()
  | Memory | Polled _ ->
      let pooled =
        (not s.spoiled)
        && Rig.lost s.d = None
        &&
        match drain s.d with
        | () -> true
        | exception (Rig.Lost _ | Rig.Out_of_memory _) -> false
      in
      if not pooled then Rig.close s.d
      else begin
        if s.p <> None then Rig.set_budget s.d (1 lsl 30);
        Mutex.protect pool_lock (fun () -> pool := s :: !pool)
      end

(* What a call uses, as the covers of two domains judge it ([shared]): a device,
   by its index in the program, or a memory, by its lock's id. *)
type use = [ `Device of int | `Memory of int ]

(* A call of a program on two domains. Cells and submissions go by the ids of
   their locks. *)
type scall = {
  domain : int;
  seq : int;  (** Its place among its domain's calls. *)
  locks : int list;  (** The model's locks it takes. *)
  reaches : (int * use list) list;
      (** What it uses through each cell or submission it names, as the prefix
          left them. *)
  changes : int list;  (** The cells and submissions it may change. *)
  mutable notes : use list;  (** What it uses otherwise. *)
}

(* Each submit passes its own values, a fill's arguments included. *)
type work = Copy | C_call | Launch | Words

type sworld = {
  mutable sdevs : (Rig.t * int) list;
  mutable next : int;
  mems : int Atomic.t;
  mutable scells : scell list;  (** In the order they were made. *)
  mutable ssubs : sscell list;
  mutable gpus : (kind * sdev) list;  (** One device per GPU in a program. *)
  parallel : bool;  (** Calls may run on two domains at once. *)
  home_domain : int;  (** The domain that runs the prefix and the suffix. *)
  calls : scall list Atomic.t;  (** On two domains, the program's calls. *)
  dir : string;  (** The program's files, removed as it ends. *)
}

(* A memory as the caller sees it: the lock it takes around host accesses. *)
and smem = {
  lock : Mutex.t;
  sid : int;
  claims : B.t list Atomic.t;
      (** The buffer of each read claim the program took from C and has not
          released: a release from C ends one only through the buffer the caller
          claimed. *)
  file : Rig_disk.file option;  (** The file whose bytes it is. *)
}

and sbuf = { b : B.t; m : smem }

(* A cell's lock: a call holds the locks of the cells it names, so that the
   program's own variables change as some order of the calls says. *)
and scell = {
  cell : sbuf option Atomic.t;
  sw : sworld;
  cl : smem;
  mutable left : (int * int) option;
      (** Its buffer's memory and device as the home domain's calls left them:
          on two domains, as the prefix left them while the branches run. *)
}

and ssub = {
  s : Sub.t;
  sd : Rig.t;
  work : work;
  slotted : bool;
  mems : smem list;
      (** The memories of its copy's buffers, which submits lock. *)
}

and sscell = {
  ss : ssub option Atomic.t;
  ssw : sworld;
  scl : smem;
  mutable sleft : (int * int list) option;
      (** Its submission's device and its copy's memories, as [left]. *)
}

type skcell = {
  ksw : sworld;
  kcl : smem;
  sk : unit ref option Atomic.t;
  used : bool Atomic.t;  (** A cell holds one value in its life. *)
  runs : int Atomic.t;  (** Collections of the value. *)
}

let file_path w =
  Filename.concat w.dir (strf "f%d" (Atomic.fetch_and_add file_count 1))

(* Windows refuses to delete a file a buffer not yet collected still maps: the
   runner removes what stays when the test ends. *)
let remove_files w =
  let remove f = try Sys.remove f with Sys_error _ -> () in
  Array.iter (fun f -> remove (Filename.concat w.dir f)) (Sys.readdir w.dir);
  try Sys.rmdir w.dir with Sys_error _ -> ()

let index w d =
  match List.find_opt (fun (d', _) -> Rig.equal d d') w.sdevs with
  | Some (_, i) -> i
  | None -> -1

(* Runs [f], answering rig's device exceptions by the devices' indices in the
   program, which the reference names them by. *)
let guard w f =
  try f () with
  | Rig.Lost (d, why) ->
      raise (Lost_at (index w d, strf "%s lost: %s" (Rig.name d) why))
  | Rig.Out_of_memory (d, _) -> raise (Oom_at (index w d))

let new_smem ?file w =
  {
    lock = Mutex.create ();
    sid = Atomic.fetch_and_add w.mems 1;
    claims = Atomic.make [];
    file;
  }

(* The call each domain runs on two domains, while [recording] runs it. *)
let current : scall option ref Domain.DLS.key =
  Domain.DLS.new_key (fun () -> ref None)

(* Records a call of the calling domain, after those it recorded before. *)
let rec push w ~locks ~reaches ~changes ~notes =
  let domain = (Domain.self () :> int) in
  let l = Atomic.get w.calls in
  let seq = List.length (List.filter (fun c -> c.domain = domain) l) in
  let c = { domain; seq; locks; reaches; changes; notes } in
  if Atomic.compare_and_set w.calls l (c :: l) then c
  else push w ~locks ~reaches ~changes ~notes

(* Runs [f] as a call that takes [locks], reaches [reaches] and may change
   [changes], recorded on two domains. *)
let recording w ~locks ~reaches ~changes f =
  if not w.parallel then f ()
  else begin
    let c = push w ~locks ~reaches ~changes ~notes:[] in
    let cur = Domain.DLS.get current in
    cur := Some c;
    Fun.protect ~finally:(fun () -> cur := None) f
  end

(* Records that the calling domain's call uses [u]. Outside [recording] the call
   is one of its own, which holds no lock. *)
let note w u =
  if w.parallel then
    match !(Domain.DLS.get current) with
    | Some c -> c.notes <- u :: c.notes
    | None ->
        ignore (push w ~locks:[] ~reaches:[] ~changes:[] ~notes:[ u ] : scall)

let on_device ((s : sdev), w) = note w (`Device (index w s.d))

(* Whether the calling domain runs a branch of a program on two domains, where
   the other branch's calls may run beside its own: the home domain runs the
   prefix and the suffix alone. *)
let in_branch w = w.parallel && (Domain.self () :> int) <> w.home_domain

(* Records, after each call on the home domain, what each cell and submission
   holds. On two domains the prefix runs there before the branches, so while
   they run the records say what the prefix left, whatever the schedule. *)
let leave w =
  if w.parallel && not (in_branch w) then begin
    List.iter
      (fun c ->
        c.left <-
          Option.map
            (fun sb -> (sb.m.sid, index w (B.device sb.b)))
            (Atomic.get c.cell))
      w.scells;
    List.iter
      (fun c ->
        c.sleft <-
          Option.map
            (fun s -> (index w s.sd, List.map (fun m -> m.sid) s.mems))
            (Atomic.get c.ss))
      w.ssubs
  end

(* What a call uses through a cell or a submission as the prefix left it
   ([leave]), by its lock's id: a buffer's memory and device, a file's memory, a
   submission's device and its copy's memories. *)
let buffer_of c =
  ( c.cl.sid,
    match c.left with Some (m, d) -> [ `Memory m; `Device d ] | None -> [] )

let file_of c =
  (c.cl.sid, match c.left with Some (m, _) -> [ `Memory m ] | None -> [])

let work_of c =
  ( c.scl.sid,
    match c.sleft with
    | Some (d, ms) -> `Device d :: List.map (fun m -> `Memory m) ms
    | None -> [] )

let get c = match Atomic.get c.cell with Some sb -> sb | None -> raise Empty

(* A cell's buffer, its cell emptied first when [last]. *)
let take ~last c =
  match if last then Atomic.exchange c.cell None else Atomic.get c.cell with
  | Some sb -> sb
  | None -> raise Empty

(* Runs [f] holding the locks of [ms], taken in one order. *)
let locked ms f =
  let ms = List.sort_uniq (fun a b -> Int.compare a.sid b.sid) ms in
  List.iter (fun m -> Mutex.lock m.lock) ms;
  Fun.protect ~finally:(fun () -> List.iter (fun m -> Mutex.unlock m.lock) ms) f

let on_host b = Rig.equal (B.device b) Rig.host

let host_bytes b =
  B.read b Bigarray.char (fun ba ->
      let s = Bytes.create (Bigarray.Array1.dim ba) in
      for i = 0 to Bytes.length s - 1 do
        Bytes.unsafe_set s i (Bigarray.Array1.unsafe_get ba i)
      done;
      Bytes.unsafe_to_string s)

(* Writes [pattern seed] over the bytes of [ba]: its first period, then copies
   of what is written, as [pattern] makes it. *)
let fill_pattern ba seed =
  let n = Bigarray.Array1.dim ba in
  let first = pattern seed (min n period) in
  Bytes.iteri (Bigarray.Array1.unsafe_set ba) first;
  let filled = ref (Bytes.length first) in
  while !filled < n do
    let m = min !filled (n - !filled) in
    Bigarray.Array1.blit
      (Bigarray.Array1.sub ba 0 m)
      (Bigarray.Array1.sub ba !filled m);
    filled := !filled + m
  done

let host_pattern seed n =
  let h = B.create Rig.host n in
  B.write h Bigarray.char (fun ba -> fill_pattern ba seed);
  h

(* Bytes print by their length and digest past a line. *)
let octets =
  let pp ppf s =
    let n = String.length s in
    if n <= 32 then Format.fprintf ppf "%S" s
    else
      Format.fprintf ppf "%d bytes, md5 %s" n (Digest.to_hex (Digest.string s))
  in
  Testable.make ~pp ~equal:String.equal

(* The first bytes of two buffers, as many in each; of one buffer, its two
   halves. *)
let prefixes a b =
  if a == b then
    let n = a.length / 2 in
    ({ a with length = n }, { a with first = a.first + n; length = n })
  else
    let n = min a.length b.length in
    ({ a with length = n }, { b with length = n })

let prefixes_sys a b =
  if a == b then
    let n = B.length a / 2 in
    (B.view a ~first:0 ~length:n, B.view a ~first:n ~length:n)
  else
    let n = min (B.length a) (B.length b) in
    (B.view a ~first:0 ~length:n, B.view b ~first:0 ~length:n)

(* As [prefixes], except that of one buffer they are its bytes from the start
   and those [at] eighths in, up to its end: they overlap where the second
   starts before the middle. *)
let within at a b =
  if a != b then prefixes a b
  else
    let f = a.length * at / 8 in
    let n = a.length - f in
    ({ a with length = n }, { a with first = a.first + f; length = n })

let within_sys at a b =
  if a != b then prefixes_sys a b
  else
    let f = B.length a * at / 8 in
    let n = B.length a - f in
    (B.view a ~first:0 ~length:n, B.view a ~first:f ~length:n)

(* Generators *)

(* Sizes at the edges rig.mli names: none, a page, a host buffer that starts on
   a page from [Rig.Buffer.paged_from] bytes; a megabyte now and then, whose
   bytes cost every call that touches them. A copy larger than a staging slot is
   test_buffer.ml's. Two domains' programs make no megabyte: each runs 50 times
   and the judge replays its prefix, and the bytes of megabytes made that often
   pace collections that stop every domain. *)
let size ~two =
  let pp = Format.pp_print_int in
  Gen.frequency
    ([
       ( 8,
         Gen.of_list ~pp
           [
             0;
             1;
             8;
             24;
             4096;
             B.paged_from - 1;
             B.paged_from;
             B.paged_from + 4096;
           ] );
     ]
    @ if two then [] else [ (1, Gen.of_list ~pp [ 1 lsl 20 ]) ])

let seed = Gen.int_range 0 255

(* A call uses its operand for the last time one time in four: a cell it empties
   starves the calls after it. *)
let last =
  Gen.frequency
    [
      (3, Gen.of_list ~pp:Format.pp_print_bool [ false ]);
      (1, Gen.of_list ~pp:Format.pp_print_bool [ true ]);
    ]

let eighth = Gen.int_range 0 8

let pp_memory ppf = function
  | Rig.Device -> Format.pp_print_string ppf "Device"
  | Rig.Pinned -> Format.pp_print_string ppf "Pinned"
  | Rig.Mapped -> Format.pp_print_string ppf "Mapped"

let memory_kind =
  Gen.of_list ~pp:pp_memory
    [ Rig.Device; Rig.Device; Rig.Device; Rig.Pinned; Rig.Mapped ]

let pp_access ppf = function
  | Rig.Read -> Format.pp_print_string ppf "Read"
  | Rig.Read_write -> Format.pp_print_string ppf "Read_write"

let access = Gen.of_list ~pp:pp_access [ Rig.Read; Rig.Read_write ]

(* Polled runs its work only when the host sleeps on it, where rig.mli has a
   [`Host] completion's word written as the work completes. A GPU whose queue
   waits on such words then waits until rig's still interval, 200 ms, ends and
   rig sleeps on the producer, and CUDA's hand-over, which may block on that
   work, waits forever: with such a GPU, Polled devices run their own work. *)
let polled_itself () =
  List.exists (function Cuda | Nv | Amd -> true | Metal -> false) (present ())

(* Polled configurations that run their own work. *)
let itself configs =
  List.map
    (fun (k, c) -> (k, { c with label = c.label ^ "-itself"; itself = true }))
    configs

(* Each configuration also as a driver that commits on its own every four
   values, which runs only committed work: every wait the model makes must
   commit what it waits for. *)
let lagged configs =
  configs
  @ List.map
      (fun (k, c) -> (k, { c with label = c.label ^ "-lag4"; lag = 4 }))
      configs

(* The kinds of device a program opens. On two domains each program runs 50
   times, and a GPU whose queue waits on Polled work that only a sleep on Polled
   runs spins rig's still interval, 200 ms, every time: there too Polled devices
   run their own work. The GPUs are probed at the first draw. *)
let kinds ~two =
  let pp ppf k = Format.pp_print_string ppf (kind_name k) in
  let kinds =
    lazy
      (let configs =
         if two || polled_itself () then itself configs else configs
       in
       let configs = lagged configs in
       Gen.frequency
         ([
            (1, Gen.of_list ~pp [ Host ]);
            (2, Gen.of_list ~pp [ Memory; Disk ]);
            ( 6,
              Gen.frequency
                (List.map
                   (fun (k, c) -> (k, Gen.of_list ~pp [ Polled c ]))
                   configs) );
          ]
         @
         match present () with
         | [] -> []
         | gpus -> [ (3, Gen.of_list ~pp (List.map (fun g -> Gpu g) gpus)) ]))
  in
  Gen.bind Gen.unit (fun () -> Lazy.force kinds)

(* On two domains each program runs 50 times, and an allocation the budget
   refuses runs the out-of-memory ladder, whose full collection stops every
   domain several times. Each stop waits until every domain's thread runs: on
   one processor, or a loaded machine, a collection there took 80 ms, against
   1.5 ms on one domain. There a budget leaves room for every allocation, and
   refusals are one domain's case. *)
let budgets ~two =
  Gen.of_list ~pp:Format.pp_print_int
    (if two then [ 1 lsl 30 ] else [ 0; 4096; 65536; 1 lsl 20; 1 lsl 30 ])

(* Values *)

(* The cases two domains need, judged as a program ends: calls of the two
   branches that hold no lock of the model in common, so that they may run at
   once, and use one memory, or one device that runs work, which the host and
   the disk do not. A pair counts only where neither branch changes, before its
   call, a cell or submission the two reach: in the schedule that runs both
   calls at once, they reach those as the prefix left them ([leave]). The
   program decides each case, whatever the schedule. *)
let shared w =
  if w.parallel then begin
    let branches =
      List.filter (fun c -> c.domain <> w.home_domain) (Atomic.get w.calls)
    in
    (* Each branch's first call that changes each cell or submission. *)
    let first = Hashtbl.create 16 in
    List.iter
      (fun c ->
        List.iter
          (fun x ->
            match Hashtbl.find_opt first (c.domain, x) with
            | Some s when s <= c.seq -> ()
            | _ -> Hashtbl.replace first (c.domain, x) c.seq)
          c.changes)
      branches;
    let unchanged c x =
      match Hashtbl.find_opt first (c.domain, x) with
      | Some s -> s >= c.seq
      | None -> true
    in
    let fresh c c' =
      List.for_all (fun (x, _) -> unchanged c x && unchanged c' x) c.reaches
    in
    let uses c = c.notes @ List.concat_map snd c.reaches in
    let pairs =
      List.concat_map
        (fun c ->
          List.filter_map
            (fun c' ->
              if c.domain <> c'.domain && fresh c c' && fresh c' c then
                Some ((c, uses c), (c', uses c'))
              else None)
            branches)
        branches
    in
    let apart c c' = not (List.exists (fun l -> List.mem l c'.locks) c.locks) in
    let share p ((c, us), (c', us')) =
      apart c c' && List.exists (fun u -> p u && List.mem u us') us
    in
    cover "calls on two domains with no lock in common use one device"
      (List.exists
         (share (function `Device i -> i >= 2 | `Memory _ -> false))
         pairs);
    cover "calls on two domains with no lock in common use one memory"
      (List.exists
         (share (function `Memory _ -> true | `Device _ -> false))
         pairs)
  end

let world =
  abstract
    ~release:(fun w ->
      shared w;
      remove_files w)
    "w"

type rdevv = { dw : rworld; r : rdev }

let device =
  abstract
    ~pp:(fun ppf v -> Format.fprintf ppf "%s#%d" (kind_name v.r.kind) v.r.id)
    ~release:(fun (s, _) -> give_device s)
    "d"

let cell = abstract ~release:(fun c -> Atomic.set c.cell None) "b"

let pairs =
  abstract
    ~release:(fun (a, b) ->
      Atomic.set a.cell None;
      Atomic.set b.cell None)
    "p"

let subs = abstract ~release:(fun c -> Atomic.set c.ss None) "s"

(* A kept value is collected at most once, and only once neither its cell nor a
   submission that keeps it is reachable. *)
let check_kept r s =
  let runs = Atomic.get s.runs in
  seen r.kw "a kept value was collected" (runs = 1);
  at_most ~msg:"collections of the value" int ~than:1 runs;
  if runs = 1 then begin
    let reachable =
      (not r.dropped)
      || List.exists
           (fun c ->
             match c.sub with
             | Some { held = Some k; _ } -> Option.equal ( == ) (Some k) r.k
             | _ -> false)
           r.kw.subs
    in
    if reachable then fail "a kept value was collected while it was reachable"
  end

let keeps =
  abstract ~invariant:check_kept ~release:(fun c -> Atomic.set c.sk None) "k"

(* Commands *)

(* The world and its devices *)

(* The cases the laws need, each demanded of every run on one domain: a label is
   demanded once registered, so each program registers them all. *)
let demands =
  [
    "an allocation the budget refuses";
    "a call reports a loss it must";
    "a call reports a device's loss";
    "a kept value was collected";
    "a driver's device borrows host memory";
    "a device borrows a file's pages";
    "a device borrows another device's memory";
    "a fill whose buffer is unreachable during it";
    "a copy the host makes";
    "a copy a device runs";
    "a copy between two devices";
    "a copy whose source is unreachable during it";
    "a submit whose slots are unreachable during it";
    "a submission's copy whose buffers overlap";
    "a C call copies its read slot into its write slot";
    "two memories taken";
    "a memory taken";
  ]

let start_ref two forks () =
  let w = new_world two forks in
  List.iter (fun label -> seen w label false) demands;
  w

let start_sys parallel () =
  let w =
    {
      sdevs = [];
      next = 2;
      mems = Atomic.make 0;
      scells = [];
      ssubs = [];
      gpus = [];
      parallel;
      home_domain = (Domain.self () :> int);
      calls = Atomic.make [];
      dir = temp_dir ~prefix:"rig-model" ();
    }
  in
  w.sdevs <- [ (Rig.host, 0); (Rig_disk.device, 1) ];
  w

let open_ref kind w =
  let r =
    match kind with
    | Host -> host w
    | Disk -> disk w
    | Gpu _ -> (
        match List.find_opt (fun r -> r.kind = kind) w.devs with
        | Some r -> r
        | None -> new_dev w kind)
    | Memory | Polled _ -> new_dev w kind
  in
  { dw = w; r }

let open_sys kind w =
  let s =
    match (kind, List.assoc_opt kind w.gpus) with
    | Gpu _, Some s -> s
    | Gpu _, None ->
        let s = take_device kind in
        w.gpus <- (kind, s) :: w.gpus;
        s
    | _ -> take_device kind
  in
  if index w s.d < 0 then begin
    w.sdevs <- w.sdevs @ [ (s.d, w.next) ];
    w.next <- w.next + 1
  end;
  (s, w)

(* A cell starts with a host buffer of [n] bytes of the pattern [seed]. *)
let new_cell_ref n seed w =
  let m = new_mem (host w) Heap n (Pattern { seed; from = 0 }) in
  let c = { w; rb = Some (whole m Local (host w)) } in
  w.cells <- w.cells @ [ c ];
  c

let new_cell_sys n seed w =
  let c =
    {
      cell = Atomic.make (Some { b = host_pattern seed n; m = new_smem w });
      sw = w;
      cl = new_smem w;
      left = None;
    }
  in
  w.scells <- w.scells @ [ c ];
  leave w;
  c

(* A cell that starts as a view of the whole of [src]'s buffer, or empty where
   [src] holds nothing or a dead buffer. Two calls through the two cells reach
   one memory, each under its own cell's lock. The view is a buffer of its own,
   and the model tells buffers apart by identity. *)
let new_view_ref src =
  let w = src.w in
  let rb =
    match src.rb with
    | Some b when not (dead b) -> Some { b with first = b.first }
    | _ -> None
  in
  let c = { w; rb } in
  w.cells <- w.cells @ [ c ];
  c

let new_view_sys src =
  let w = src.sw in
  let view sb =
    match B.view sb.b ~first:0 ~length:(B.length sb.b) with
    | b -> Some { sb with b }
    | exception Invalid_argument _ -> None
  in
  let cell = Option.bind (Atomic.get src.cell) view in
  let c = { cell = Atomic.make cell; sw = w; cl = new_smem w; left = None } in
  w.scells <- w.scells @ [ c ];
  leave w;
  c

(* Two cells of views of the whole of [src]'s buffer, which only calls that
   leave them as they are name: two domains' calls on the two reach one memory
   at once, each under its own cell's lock. *)
let new_pair_ref src =
  let a = new_view_ref src in
  let b = new_view_ref src in
  (a, b)

let new_pair_sys src =
  let a = new_view_sys src in
  let b = new_view_sys src in
  (a, b)

let new_sub_ref w =
  let c = { subw = w; sub = None } in
  w.subs <- c :: w.subs;
  c

let new_sub_sys w =
  let c = { ss = Atomic.make None; ssw = w; scl = new_smem w; sleft = None } in
  w.ssubs <- c :: w.ssubs;
  c

let new_kept_ref w = { kw = w; k = None; dropped = false }

let new_kept_sys w =
  {
    ksw = w;
    kcl = new_smem w;
    sk = Atomic.make None;
    used = Atomic.make false;
    runs = Atomic.make 0;
  }

(* Creation *)

(* Where the bytes of [memory] that [d] creates are for a copy. *)
let created d memory =
  match d.kind with
  | Polled cfg when memory = Rig.Device && not cfg.visible -> Remote
  | Polled cfg when memory = Rig.Mapped && not (host_addresses cfg) -> Window
  | Gpu (Cuda | Nv | Amd) when memory = Rig.Device -> Remote
  | Gpu (Nv | Amd) when memory = Rig.Mapped -> Window
  | Disk -> Io
  | _ -> Local

(* Whether the host addresses all of [d]'s memory, which so has no [Pinned]
   memory (rig.mli, Rig.Pinned). *)
let addressed_all d =
  match d.kind with
  | Host | Memory | Gpu Metal -> true
  | Polled c -> host_addresses c
  | Disk | Gpu (Cuda | Nv | Amd) -> false

(* Whether [d] makes no [Mapped] memory, as the probe of the GPUs found
   ({!gpus}); every other kind makes it. *)
let refuses_mapped d =
  match d.kind with Gpu g -> not (List.assoc g (Lazy.force gpus)) | _ -> false

let create_ref (v : rdevv) memory n c outcome =
  let d = v.r and w = c.w in
  let vd = verdict () in
  uses vd [ d ];
  invalid_if vd (d.kind = Disk && n > 0);
  invalid_if vd (memory = Rig.Pinned && addressed_all d);
  invalid_if vd (memory = Rig.Mapped && refuses_mapped d);
  let budgeted =
    match (d.kind, memory) with
    | Polled c, _ when host_addresses c -> n > 0
    | Polled _, (Rig.Device | Rig.Mapped) -> n > 0
    | _ -> false
  in
  (* On two domains the other's budgets and allocations change what [d] may hold
     meanwhile. *)
  if w.two && is_polled d && n > 0 then vd.oom <- `May
  else if budgeted then
    if n > d.budget then vd.oom <- `Must
    else if may_refuse w d (made_bytes d) n then vd.oom <- `May;
  judge w vd outcome (fun () ->
      let local = created d memory in
      let mkind = if d.kind = Host then Heap else Owned memory in
      if budgeted && (not w.two) && live_bytes w d + n > d.budget then
        failf "%s holds %d bytes and %d more in a budget of %d"
          (kind_name d.kind) (live_bytes w d) n d.budget;
      let m = new_mem d mkind n Unknown in
      c.rb <- Some (whole m local d))

let create_sys ((s : sdev), w) memory n c =
  on_device (s, w);
  guard w @@ fun () ->
  let b = B.create ~memory s.d n in
  Atomic.set c.cell (Some { b; m = new_smem w })

let array_ref (v : rdevv) n seed c outcome =
  let w = v.dw in
  judge w (verdict ()) outcome (fun () ->
      let m = new_mem (host w) Array n (Pattern { seed; from = 0 }) in
      c.rb <- Some (whole m Local (host w)))

let array_sys (_, w) n seed c =
  let ba = Bigarray.Array1.create Bigarray.char Bigarray.c_layout n in
  fill_pattern ba seed;
  Atomic.set c.cell (Some { b = B.of_bigarray ba; m = new_smem w })

(* A file the disk creates, of zeros, or one written here and opened for
   reading. *)
let file_ref (v : rdevv) n seed writable c outcome =
  let w = v.dw in
  judge w (verdict ()) outcome (fun () ->
      let made =
        if writable then Filled '\000' else Pattern { seed; from = 0 }
      in
      let m = new_mem (disk w) (File writable) n made in
      c.rb <- Some (whole m Io (disk w)))

let file_sys (_, w) n seed writable c =
  let path = file_path w in
  let get = function Ok v -> v | Error e -> failwith e in
  let b, file =
    if writable then
      let f = get (Rig_disk.create_file path n) in
      (Rig_disk.buffer f, Some f)
    else begin
      Out_channel.with_open_bin path (fun oc ->
          Out_channel.output_bytes oc (pattern seed n));
      (get (Rig_disk.of_file path), None)
    end
  in
  Atomic.set c.cell (Some { b; m = new_smem ?file w })

(* Borrows *)

type borrowed = [ `Some | `None | `Either ]

(* Whether [d] maps [b]'s memory (rig.mli, Buffer.borrow). *)
let maps d b : borrowed =
  let m = b.mem in
  let heap_page = m.mkind = Heap && m.size >= B.paged_from in
  if b.on == d || m.owner == d then `Some
  else
    match (d.kind, m.mkind) with
    | Disk, _ -> `None
    | _ when m.size = 0 -> `Either
    (* The host addresses a window only inside rig's writes. *)
    | (Host | Memory), Owned Rig.Mapped when m.home = Window -> `None
    | (Host | Memory), (Heap | Array) -> `Some
    | Polled { maps_host = false; _ }, (Heap | Array | File _) -> `None
    (* A GPU maps a file's pages where its kernel driver lets it: NVIDIA's maps
       no file held for writing (rig.mli, Io.pages). *)
    | Gpu _, File _ -> `Either
    | (Host | Memory | Polled _), File _ -> `Some
    (* A host buffer of fewer than [Rig.Buffer.paged_from] bytes may start on a
       page. *)
    | Polled _, Heap -> if heap_page then `Some else `Either
    | Polled cfg, Owned _ when is_polled m.owner ->
        if cfg.peers then `Some else `Either
    | _ -> `Either

(* [b] borrowed on [d]: the same memory, and where its bytes are for [d]. *)
let borrowed d b =
  if b.on == d then b
  else if b.mem.owner == d then { b with on = d; local = b.mem.home }
  else
    let local =
      match (d.kind, b.mem.owner.kind, b.mem.mkind) with
      | (Host | Memory), _, _ -> Local
      | _, _, File _ -> Local
      | _ when b.local = Local -> Local
      | _ when b.local = Window -> Window
      | Polled _, Polled cfg, _ when cfg.visible -> Local
      | _ -> Remote
    in
    { b with on = d; local }

let borrow_ref (v : rdevv) src dst outcome =
  let d = v.r and w = dst.w in
  match src.rb with
  | None -> (
      match outcome with Error Empty -> () | _ -> fail "an empty cell")
  | Some b ->
      let vd = verdict () in
      invalid_if vd (dead b);
      uses vd [ d ];
      owned vd b;
      waits_all vd b.mem;
      let predicted = maps d b in
      judge w vd outcome (fun got ->
          match (predicted, got) with
          | `Some, false -> fail "a borrow rig.mli promises answered None"
          | `None, true -> fail "a borrow rig.mli refuses answered Some"
          | _, false -> dst.rb <- None
          | _, true ->
              seen w "a driver's device borrows host memory"
                ((is_polled d || match d.kind with Gpu _ -> true | _ -> false)
                && b.mem.mkind = Heap);
              seen w "a device borrows a file's pages"
                (match b.mem.mkind with File _ -> d.kind <> Disk | _ -> false);
              seen w "a device borrows another device's memory"
                (is_polled d && is_polled b.mem.owner && b.mem.owner != d);
              dst.rb <- Some (borrowed d b))

let borrow_sys ((s : sdev), w) src dst =
  on_device (s, w);
  guard w @@ fun () ->
  let sb = get src in
  match B.borrow s.d sb.b with
  | Some b ->
      Atomic.set dst.cell (Some { b; m = sb.m });
      true
  | None ->
      Atomic.set dst.cell None;
      false

let view_bounds length a l =
  let first = length * a / 8 in
  (first, (length - first) * l / 8)

let view_ref a l src dst outcome =
  match src.rb with
  | None -> (
      match outcome with Error Empty -> () | _ -> fail "an empty cell")
  | Some b ->
      let vd = verdict () in
      invalid_if vd (dead b);
      judge dst.w vd outcome (fun () ->
          let first, length = view_bounds b.length a l in
          dst.rb <- Some { b with first = b.first + first; length })

let view_sys a l src dst =
  let sb = get src in
  let first, length = view_bounds (B.length sb.b) a l in
  Atomic.set dst.cell (Some { sb with b = B.view sb.b ~first ~length })

(* Host access *)

let with_buf c outcome k =
  match c.rb with
  | None -> (
      match outcome with Error Empty -> () | _ -> fail "an empty cell")
  | Some b -> k b

let drop_if last c = if last then c.rb <- None

(* A fill writes through the buffer's bytes on the host, or copies from a host
   buffer of the pattern. *)
let fill_ref seed last c outcome =
  with_buf c outcome @@ fun b ->
  if read_only b.mem then
    match outcome with
    | Error Skipped -> drop_if last c
    | _ -> fail "a fill of memory that admits only reads ran"
  else
    let vd = verdict () in
    invalid_if vd (dead b);
    owned vd b;
    if b.on.kind = Host then waits_all vd b.mem
    else if b.length > 0 then waits_all vd b.mem;
    let stage = if b.length > 0 then own_stage (Into Local) b else None in
    Option.iter (fun r -> stages c.w vd r b.length) stage;
    let lost () =
      unknown b;
      if device_work b.on then maybe_write b.mem.stamps b.on
    in
    judge ~lost c.w vd outcome (fun () ->
        Option.iter (staged c.w b.length) stage;
        seen c.w "a fill whose buffer is unreachable during it" last;
        if b.on.kind <> Host && b.local = Remote && b.length > 0 then begin
          follows b.on vd;
          if device_work b.on then write b.mem.stamps b.on
        end;
        set_pattern b seed);
    drop_if last c

(* Memory that admits only reads is never written: the host would write it only
   by breaking that, through Buffer.export. *)
let fill_sys seed last c =
  let sb = take ~last c in
  if B.access sb.b = Rig.Read then raise Skipped;
  guard c.sw @@ fun () ->
  locked [ sb.m ] @@ fun () ->
  let b = sb.b in
  if on_host b then begin
    B.write b Bigarray.char (fun ba -> fill_pattern ba seed)
  end
  else B.copy ~src:(host_pattern seed (B.length b)) ~dst:b

(* A queued fill: the host sets the bytes it addresses, an io device writes its
   memory, and a copy engine sets any other, staging nothing. *)
let queued_fill_ref seed last c outcome =
  with_buf c outcome @@ fun b ->
  if read_only b.mem then
    match outcome with
    | Error Skipped -> drop_if last c
    | _ -> fail "a fill of memory that admits only reads ran"
  else
    let vd = verdict () in
    invalid_if vd (dead b);
    owned vd b;
    (* A fill is a write to the memory. Even an empty view borrowed on another
       device can see a loss in its stamps. *)
    waits_all vd b.mem;
    let lost () =
      unknown b;
      if device_work b.on then maybe_write b.mem.stamps b.on
    in
    judge ~lost c.w vd outcome (fun () ->
        if b.on.kind <> Host && b.local = Remote && b.length > 0 then begin
          follows b.on vd;
          if device_work b.on then write b.mem.stamps b.on
        end;
        set_byte b (Char.chr (seed land 255)));
    drop_if last c

let queued_fill_sys seed last c =
  let sb = take ~last c in
  if B.access sb.b = Rig.Read then raise Skipped;
  guard c.sw @@ fun () ->
  locked [ sb.m ] @@ fun () ->
  ignore (B.submit_fill sb.b (Char.chr (seed land 255)) : Rig.Point.t)

let read_ref last c outcome =
  with_buf c outcome @@ fun b ->
  let vd = verdict () in
  invalid_if vd (dead b);
  owned vd b;
  if b.on.kind = Host || b.length > 0 then reads vd b.mem;
  let stage = if b.length > 0 then own_stage Out_of b else None in
  Option.iter (fun r -> stages c.w vd r b.length) stage;
  let lost () = if device_work b.on then maybe_use b.mem.stamps b.on in
  judge ~lost c.w vd outcome (fun s ->
      Option.iter (staged c.w b.length) stage;
      if
        b.on.kind <> Host
        && (b.local = Remote || b.local = Window)
        && device_work b.on && b.length > 0
      then begin
        follows b.on vd;
        use b.mem.stamps b.on
      end;
      check_bytes b s);
  drop_if last c

let read_sys last c =
  let sb = take ~last c in
  guard c.sw @@ fun () ->
  locked [ sb.m ] @@ fun () ->
  let b = sb.b in
  if on_host b then begin
    B.wait b Rig.Read;
    host_bytes b
  end
  else begin
    let h = B.create Rig.host (B.length b) in
    B.copy ~src:b ~dst:h;
    host_bytes h
  end

(* A copy of [a] into [b], [src]'s buffer and [dst]'s, which [invalid] says rig
   refuses. *)
let copy_judge ~invalid last src a b outcome =
  let vd = verdict () in
  invalid_if vd invalid;
  invalid_if vd (read_only b.mem);
  owned vd a;
  owned vd b;
  let w = src.w in
  if a.length > 0 then begin
    reads vd a.mem;
    waits_all vd b.mem;
    (* Whether the copy stages depends on what the runner maps of the other
       side: the allowance holds whichever route it takes. *)
    List.iter (fun r -> stages w vd r a.length) (copy_stages a b)
  end;
  let lost () =
    unknown b;
    List.iter
      (fun d ->
        if device_work d then begin
          maybe_use a.mem.stamps d;
          maybe_write b.mem.stamps d
        end)
      [ a.on; b.on ]
  in
  judge ~lost w vd outcome (fun () ->
      if a.length > 0 then begin
        let device_side l = l = Remote || l = Window in
        seen w "a copy the host makes"
          ((not (device_side a.local))
          && b.local <> Remote
          && not (a.local = Io && b.local = Io));
        seen w "a copy a device runs" (device_side a.local || b.local = Remote);
        seen w "a copy between two devices"
          (device_work a.on && device_work b.on && a.on != b.on);
        seen w "a copy whose source is unreachable during it" last;
        follows a.on vd;
        follows b.on vd;
        copy_stamps a b;
        blit a b
      end);
  drop_if last src

let copy_ref last src dst outcome =
  with_buf src outcome @@ fun a ->
  with_buf dst outcome @@ fun b ->
  copy_judge
    ~invalid:
      (dead a || dead b || a.length <> b.length || overlaps a b || own_pages a b)
    last src a b outcome

(* A queued copy of the first bytes of [src]'s buffer into the first of [dst]'s,
   as many in each: one box of one row, refused as a copy of the whole buffers
   is. *)
let queued_copy_ref last src dst outcome =
  with_buf src outcome @@ fun a ->
  with_buf dst outcome @@ fun b ->
  let invalid = dead a || dead b || overlaps a b || own_pages a b in
  List.iter returned (copy_stages a b);
  if invalid then copy_judge ~invalid last src a b outcome
  else
    let a', b' = prefixes a b in
    copy_judge ~invalid last src a' b' outcome

let queued_copy_sys last src dst =
  let b = get dst in
  let a = take ~last src in
  guard src.sw @@ fun () ->
  locked [ a.m; b.m ] @@ fun () ->
  let n = if a.b == b.b then 0 else min (B.length a.b) (B.length b.b) in
  ignore (B.submit_copy ~src:a.b ~dst:b.b [| B.row n |] : Rig.Point.t)

(* A copy between the first bytes of two buffers, as many in each: views, made
   only of live buffers. *)
let copy_prefix_ref last src dst outcome =
  with_buf src outcome @@ fun a ->
  with_buf dst outcome @@ fun b ->
  if dead a || dead b then
    match outcome with
    | Error (Invalid_argument _) -> drop_if last src
    | _ -> fail "a view of a dead buffer"
  else
    let a, b = prefixes a b in
    copy_judge ~invalid:(overlaps a b || own_pages a b) last src a b outcome

let copy_prefix_sys last src dst =
  let b = get dst in
  let a = take ~last src in
  guard src.sw @@ fun () ->
  locked [ a.m; b.m ] @@ fun () ->
  let a, b = prefixes_sys a.b b.b in
  B.copy ~src:a ~dst:b

let copy_sys last src dst =
  let b = get dst in
  let a = take ~last src in
  guard src.sw @@ fun () ->
  locked [ a.m; b.m ] @@ fun () -> B.copy ~src:a.b ~dst:b.b

(* A transfer: [n] bytes of a pattern written into new memory of one device,
   copied into new memory of another and read back, whatever the two devices:
   the copy routes between every pair of the machine's kinds. *)
let transfer_ref (v : rdevv) (v' : rdevv) n seed outcome =
  let vd = verdict () in
  uses vd [ v.r; v'.r ];
  let asked = if v.r == v'.r then 2 * n else n in
  List.iter
    (fun d ->
      match d.kind with
      | Polled _ when n > 0 ->
          if may_refuse v.dw d (made_bytes d) asked then vd.oom <- `May
      | _ -> ())
    [ v.r; v'.r ];
  judge v.dw vd outcome (fun s ->
      seen v.dw "a copy between two devices"
        (device_work v.r && device_work v'.r && v.r != v'.r && n > 0);
      seen v.dw "a copy a device runs"
        (n > 0
        && List.exists (fun d -> created d Rig.Device = Remote) [ v.r; v'.r ]);
      if not (String.length s = n && is_pattern seed s) then
        failf "a transfer from %s to %s read other bytes" (kind_name v.r.kind)
          (kind_name v'.r.kind))

let transfer_sys ((s : sdev), w) ((s' : sdev), _) n seed =
  on_device (s, w);
  on_device (s', w);
  guard w @@ fun () ->
  let make (d : sdev) =
    if d.skind = Disk then
      match Rig_disk.create_file (file_path w) n with
      | Ok f -> Rig_disk.buffer f
      | Error e -> failwith e
    else B.create d.d n
  in
  let a = make s and b = make s' in
  B.copy ~src:(host_pattern seed n) ~dst:a;
  B.copy ~src:a ~dst:b;
  let h = B.create Rig.host n in
  B.copy ~src:b ~dst:h;
  host_bytes h

(* Submissions *)

(* A submission holds its parts' buffers while it is reachable. Once its cell
   lets it go, the hold goes at a collection, which the model sees only where
   the collect command forces one ([undrop]). *)
let undrop w =
  List.iter
    (fun d -> List.iter (fun (m : rmem) -> m.dropped <- false) d.made)
    w.devs

let unhold_sub sc =
  match sc.sub with
  | Some { copy = Some (a, b); _ } ->
      List.iter
        (fun m ->
          m.holds <- m.holds - 1;
          m.dropped <- true)
        [ a.mem; b.mem ]
  | Some { copy = None; _ } | None -> ()

(* A copy part, or a C call that copies its read slot into its write slot where
   both are memory the host runs work on. *)
let make_ref ?keep (v : rdevv) pair sc outcome =
  let d = v.r and w = sc.subw in
  let held = Option.bind keep (fun (c : rkcell) -> c.k) in
  let vd = verdict () in
  let skipped = match (pair, d.kind) with None, Gpu _ -> true | _ -> false in
  invalid_if vd (d.kind = Host || d.kind = Disk);
  (match pair with
  | Some (a, b) ->
      let copies =
        match d.kind with
        | Polled cfg -> cfg.copies
        | Gpu Metal -> false
        | _ -> true
      in
      invalid_if vd (not copies);
      seen w "a submission's copy whose buffers overlap" (overlaps a b);
      invalid_if vd (dead a || dead b || a.length <> b.length || overlaps a b);
      invalid_if vd (a.on != d || b.on != d || read_only b.mem)
  | None -> ());
  uses vd [ d ];
  if skipped then
    match outcome with
    | Error Skipped -> ()
    | _ -> fail "a submission the model does not make was made"
  else
    judge w vd outcome (fun () ->
        unhold_sub sc;
        Option.iter
          (fun (a, b) ->
            a.mem.holds <- a.mem.holds + 1;
            b.mem.holds <- b.mem.holds + 1)
          pair;
        sc.sub <- Some { dev = d; copy = pair; held; words = false })

(* The parts of a submission whose submits pass a read slot and a write slot: a
   copy names neither, so a C call that does nothing names them. A GPU of the
   model runs no C call: its copy has no slots ({!slotted}). *)
let named (s : sdev) part = function
  | Copy -> (
      match s.skind with
      | Gpu _ -> [| part |]
      | _ -> [| part; S.touching [| Sub.read; Sub.write |] |])
  | C_call | Launch | Words -> [| part |]

let make_sys ?keep ?at ((s : sdev), w) pair sc =
  on_device (s, w);
  guard w @@ fun () ->
  let keep =
    Option.map
      (fun c -> match Atomic.get c.sk with Some v -> v | None -> raise Empty)
      keep
  in
  let part, work, mems =
    match pair with
    | Some (src, dst) ->
        let src = get src and dst = get dst in
        let a, b =
          match at with
          | None -> prefixes_sys src.b dst.b
          | Some at -> within_sys at src.b dst.b
        in
        (Sub.(copy ~src:(Buffer a) ~dst:(Buffer b)), Copy, [ src.m; dst.m ])
    | None ->
        (match s.skind with Gpu _ -> raise Skipped | _ -> ());
        ( Sub.c_call
            ~refs:[| Sub.write 1 ~at:0; Sub.read 0 ~at:8 |]
            S.carry ~params:24,
          C_call,
          [] )
  in
  let sub = Sub.make ?keep s.d (named s part work) in
  let slotted = slotted s.skind in
  Atomic.set sc.ss (Some { s = sub; sd = s.d; work; slotted; mems })

(* A copy between two buffers of [n] bytes that the submission alone holds. *)
let make_own_ref (v : rdevv) n sc outcome =
  let d = v.r and w = sc.subw in
  let vd = verdict () in
  let copies =
    match d.kind with
    | Polled cfg -> cfg.copies
    | Gpu Metal | Host | Disk -> false
    | _ -> true
  in
  invalid_if vd (d.kind = Disk && n > 0);
  invalid_if vd (not copies);
  uses vd [ d ];
  (match d.kind with
  | Polled _ when n > 0 ->
      if n > d.budget && not w.two then vd.oom <- `Must
      else if may_refuse w d (made_bytes d) (2 * n) then vd.oom <- `May
  | _ -> ());
  judge w vd outcome (fun () ->
      let local =
        match d.kind with
        | Polled cfg when not cfg.visible -> Remote
        | Gpu (Cuda | Nv | Amd) -> Remote
        | _ -> Local
      in
      let part () =
        let m = new_mem d (Owned Rig.Device) n Unknown in
        maybe_write m.stamps d;
        whole m local d
      in
      let a = part () in
      let b = part () in
      unhold_sub sc;
      a.mem.holds <- 1;
      b.mem.holds <- 1;
      sc.sub <- Some { dev = d; copy = Some (a, b); held = None; words = false })

let make_own_sys ((s : sdev), w) n sc =
  on_device (s, w);
  guard w @@ fun () ->
  let src = B.create s.d n and dst = B.create s.d n in
  let part = Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst)) in
  let sub = Sub.make s.d (named s part Copy) in
  let slotted = slotted s.skind in
  Atomic.set sc.ss (Some { s = sub; sd = s.d; work = Copy; slotted; mems = [] })

(* A launch of Polled's "copy" over its read slot and its write slot, which runs
   as a C call that copies them (rig_support.mli), or words that use the read
   slot and write the write slot ([Rig.Submission.words]'s [uses]), which
   Polled's queue passes over. Only a Polled device launches, and only Polled
   loads the host functions: the model makes neither elsewhere. *)
let make_launch_ref ?(words = false) (v : rdevv) sc outcome =
  let d = v.r and w = sc.subw in
  if not (is_polled d) then
    match outcome with
    | Error Skipped -> ()
    | _ -> fail "a launch or words the model does not make was made"
  else
    let vd = verdict () in
    uses vd [ d ];
    judge w vd outcome (fun () ->
        unhold_sub sc;
        sc.sub <- Some { dev = d; copy = None; held = None; words })

(* The ref'd words: the read slot's offset, the write slot's, and the bytes to
   copy. *)
let launch_refs = [| Sub.read 0 ~at:0; Sub.write 1 ~at:8 |]
let launch_params = 24

let make_launch_sys ((s : sdev), w) sc =
  if Option.is_none s.p then raise Skipped;
  on_device (s, w);
  guard w @@ fun () ->
  let image =
    match Rig.Image.load s.d "functions" with
    | Ok i -> i
    | Error why -> failwith why
  in
  let copy = require_some (Rig.Image.resolve image "copy") in
  let part = Sub.launch ~refs:launch_refs copy ~params:launch_params in
  let sub = Sub.make s.d [| part |] in
  Atomic.set sc.ss
    (Some { s = sub; sd = s.d; work = Launch; slotted = true; mems = [] })

let make_words_sys ((s : sdev), w) sc =
  if Option.is_none s.p then raise Skipped;
  on_device (s, w);
  guard w @@ fun () ->
  let uses = [| (0, Rig.Read); (1, Rig.Read_write) |] in
  let sub = Sub.make s.d [| Sub.words ~uses (B.create Rig.host 4) |] in
  Atomic.set sc.ss
    (Some { s = sub; sd = s.d; work = Words; slotted = true; mems = [] })

let submit_ref last rc wc sc outcome =
  match sc.sub with
  | None -> (
      match outcome with Error Empty -> () | _ -> fail "an empty cell")
  | Some sub -> (
      with_buf rc outcome @@ fun r ->
      with_buf wc outcome @@ fun wb ->
      let d = sub.dev in
      let vd = verdict () in
      let slots = slotted d.kind in
      let parts = match sub.copy with Some (a, b) -> [ a; b ] | None -> [] in
      let named = if slots then r :: wb :: parts else parts in
      invalid_if vd (List.exists dead named);
      (* A slot not on the device is borrowed on it first, which waits for every
         point of its memory (rig.mli, Buffer.borrow). *)
      let slot b = if b.on == d then `Some else maps d b in
      if slots then begin
        invalid_if vd (slot r = `None || slot wb = `None || read_only wb.mem);
        uses ~maybe:true vd [ r.on; wb.on ];
        uses vd [ r.mem.owner; wb.mem.owner ];
        List.iter (fun b -> if b.on != d then waits_all vd b.mem) [ r; wb ]
      end;
      uses vd [ d ];
      if slots then begin
        reads vd r.mem;
        waits_all vd wb.mem
      end;
      (match sub.copy with
      | Some (a, b) ->
          owned vd a;
          owned vd b;
          reads vd a.mem;
          waits_all vd b.mem
      | None -> ());
      let w = sc.subw in
      let lost () =
        List.iter
          (fun b ->
            maybe_write b.mem.stamps d;
            unknown b)
          (if slots then wb :: parts else parts);
        if slots then maybe_use r.mem.stamps d;
        Option.iter (fun k -> maybe_use k.kstamps d) sub.held
      in
      match outcome with
      | Error (Invalid_argument _)
        when slots && (slot r = `Either || slot wb = `Either) ->
          drop_if last rc;
          drop_if last wc
      | _ ->
          let r, wb =
            if slots then (borrowed d r, borrowed d wb) else (r, wb)
          in
          (* The system reads [submitted] just before its submit: on one domain
             the value is one more (rig.mli, submit); on two the other domain's
             submits may come between. *)
          judge ~lost w vd outcome (fun (before, value) ->
              seen w "a submit whose slots are unreachable during it" last;
              if not w.two then
                equal ~msg:"value after submitted d" int (before + 1) value
              else if value <= before then
                failf "value %d after submitted %d" value before;
              if value <= d.seen then
                failf "value %d after the device's %d" value d.seen;
              d.seen <- value;
              follows d vd;
              if slots then begin
                use r.mem.stamps d;
                write wb.mem.stamps d
              end;
              Option.iter (fun k -> use k.kstamps d) sub.held;
              match sub.copy with
              | Some (a, b) ->
                  use a.mem.stamps d;
                  write b.mem.stamps d;
                  blit a b
              | None when sub.words ->
                  seen w "words that use their slots are submitted" true
              | None ->
                  seen w "a C call copies its read slot into its write slot"
                    (runs_on_host r.on && runs_on_host wb.on && r.length > 0
                   && wb.length > 0);
                  if runs_on_host r.on && runs_on_host wb.on then
                    blit
                      { r with length = min r.length wb.length }
                      { wb with length = min r.length wb.length });
          drop_if last rc;
          drop_if last wc)

let submit_sys last rc wc sc =
  let sub = match Atomic.get sc.ss with Some s -> s | None -> raise Empty in
  let r = get rc and wb = get wc in
  if last then begin
    Atomic.set rc.cell None;
    Atomic.set wc.cell None
  end;
  let w = rc.sw in
  guard w @@ fun () ->
  locked (r.m :: wb.m :: sub.mems) @@ fun () ->
  (* The submit's buffers are on the device: a borrow where they are not. *)
  let onto b =
    if Rig.equal (B.device b) sub.sd then b
    else Option.value (B.borrow sub.sd b) ~default:b
  in
  (* A copy's values are those of the C call that names its slots, if it has one
     ({!named}). A C call or a launch, of one thread, takes the count of bytes
     it copies; its entry refs write the two addresses. *)
  let args =
    match sub.work with
    | Copy -> if sub.slotted then S.zeros 1 else [||]
    | Words -> [||]
    | C_call | Launch ->
        let params = Bytes.make 24 '\000' in
        let n = min (B.length r.b) (B.length wb.b) in
        Bytes.set_int64_le params 16 (Int64.of_int n);
        let one = (1, 1, 1) in
        [| { Sub.groups = one; threads = one; shared = 0; params } |]
  in
  let buffers = if sub.slotted then [| onto r.b; onto wb.b |] else [||] in
  let before = Rig.submitted sub.sd in
  (before, Rig.Point.value (Rig.submit sub.s ~buffers ~args))

(* Kept values *)

(* A kept value holds no memory: making one changes nothing but the cell. *)
let keep_ref kc outcome =
  match kc.k with
  | Some _ -> (
      match outcome with
      | Error Skipped -> ()
      | _ -> fail "a second value in a cell")
  | None when kc.dropped -> (
      match outcome with
      | Error Skipped -> ()
      | _ -> fail "a value in a dropped cell")
  | None ->
      judge kc.kw (verdict ()) outcome (fun () ->
          kc.k <- Some { kstamps = empty_stamps () })

let keep_sys kc =
  if Atomic.get kc.used then raise Skipped;
  let runs = kc.runs in
  let v = ref () in
  Gc.finalise (fun _ -> Atomic.incr runs) v;
  Atomic.set kc.used true;
  Atomic.set kc.sk (Some v)

(* Claims *)

let claim_ref c outcome =
  with_buf c outcome @@ fun b ->
  let vd = verdict () in
  invalid_if vd (dead b);
  owned vd b;
  waits_all vd b.mem;
  judge c.w vd outcome (fun () -> b.mem.readers <- b.mem.readers + 1)

let rec push a b =
  let held = Atomic.get a in
  if not (Atomic.compare_and_set a held (b :: held)) then push a b

let claim_sys c =
  let sb = get c in
  guard c.sw @@ fun () ->
  S.Reader.read sb.b;
  push sb.m.claims sb.b

(* A release of no claim the program holds is skipped: from C it would end
   another reader's claim (rig.h). *)
let release_ref c outcome =
  with_buf c outcome @@ fun b ->
  if b.mem.readers = 0 then
    match outcome with
    | Error Skipped -> ()
    | _ -> fail "a release with no claim held"
  else
    judge c.w (verdict ()) outcome (fun () ->
        b.mem.readers <- b.mem.readers - 1)

let rec release_sys c =
  let sb = get c in
  match Atomic.get sb.m.claims with
  | [] -> raise Skipped
  | b :: bs as held ->
      if Atomic.compare_and_set sb.m.claims held bs then
        guard c.sw @@ fun () -> S.Reader.release b
      else release_sys c

(* Whether a take finds [b]'s memory free: [b] spans it, and nothing claims or
   keeps it or puts it outside the claims. *)
let free_to_take b =
  spans b && b.mem.readers = 0 && b.mem.holds = 0 && not (never_taken b.mem)

(* Whether, on two domains, a call of the other branch may hold a claim on the
   memory of one of [bs] while a take of [bs] in a branch, which names the cells
   [cs], runs: a cell besides [cs] holds a buffer over that memory, dead or not,
   since a call claims the memory before it finds its buffer dead. The reference
   does not know which branch names a cell, so any such cell counts. *)
let contended w cs bs =
  let over b c =
    (not (List.memq c cs))
    && match c.rb with Some b' -> b'.mem == b.mem | None -> false
  in
  w.two && List.exists (fun b -> List.exists (over b) w.cells) bs

(* The verdict of a take of [bs], which names the cells [cs] and takes every
   memory where [takes]: [Invalid_argument] for a dead buffer, and where it
   takes, the losses of a use that writes the memory. A claim or a hold refuses
   the take before any loss, so the take may report those losses either way
   where a hold the model does not see may remain ([dropped]), where another
   domain's call may hold a claim ([contended]), and on two domains where the
   model expects no take. A contended take that ran outside the branches is held
   to the losses by [check_take]. *)
let take_verdict w cs bs ~dropped takes =
  let vd = verdict () in
  invalid_if vd (List.exists dead bs);
  let strict = takes && (not dropped) && not (contended w cs bs) in
  List.iter
    (fun b ->
      let devs = [ b.on; b.mem.owner ] in
      if strict then owned vd b
      else if takes || w.two then uses ~maybe:true vd devs;
      if takes || w.two then waits_all vd b.mem)
    bs;
  vd

(* Whether a take of [b] uses a device the model knows lost. *)
let lost_use b = List.exists (fun r -> r.state = Lost) [ b.on; b.mem.owner ]

(* A take's answer, and whether it ran in a branch of a program on two domains
   ([in_branch]), beside the other branch's calls. *)
type took = { got : bool; beside : bool }

let took =
  let pp ppf t =
    Format.fprintf ppf "%b%s" t.got (if t.beside then " in a branch" else "")
  in
  Testable.make ~pp ~equal:( = )

(* A take that the model expects and the system refuses is a fault, unless it
   ran in a branch while another domain's call may hold a claim its whole length
   ([contended]), which no order of whole calls shows. The prefix and the suffix
   run alone on the test's domain: there a refusal is a fault, and where a lost
   device's use reaches the memory, a refusal hides the loss the take must
   raise. A take that a lost device's use reaches raises, whatever holds
   remain. *)
let check_take w cs bs ~label ~expected ~dropped ~lost t =
  seen w label t.got;
  if t.got && not expected then fail "a take against its claims";
  if t.got && lost then fail "a take of memory a lost device uses";
  let raced = t.beside && contended w cs bs in
  if expected && (not t.got) && (not raced) && not dropped then
    fail
      (if lost then "a take refused where a lost device's use requires its loss"
       else "a take refused with no claim")

(* Puts in [c] the live buffer a take of [b] gave. *)
let taken_into c b =
  b.mem.generation <- b.mem.generation + 1;
  c.rb <- Some { b with gen = b.mem.generation }

let take_two_ref r d outcome =
  with_buf r outcome @@ fun a ->
  with_buf d outcome @@ fun b ->
  let expected = a.mem != b.mem && free_to_take a && free_to_take b in
  let dropped = a.mem.dropped || b.mem.dropped in
  let vd = take_verdict r.w [ r; d ] [ a; b ] ~dropped expected in
  judge r.w vd outcome (fun t ->
      check_take r.w [ r; d ] [ a; b ] ~label:"two memories taken" ~expected
        ~dropped
        ~lost:(lost_use a || lost_use b)
        t;
      if t.got then begin
        taken_into r a;
        taken_into d b
      end)

let take_two_sys r d =
  let beside = in_branch r.sw in
  guard r.sw @@ fun () ->
  let sa = get r and sb = get d in
  match B.take ~why:"taken" [ sa.b; sb.b ] with
  | Some [ a; b ] ->
      Atomic.set r.cell (Some { sa with b = a });
      Atomic.set d.cell (Some { sb with b });
      { got = true; beside }
  | Some bs -> failf "a take of two buffers gave %d" (List.length bs)
  | None -> { got = false; beside }

let take_ref src dst outcome =
  with_buf src outcome @@ fun b ->
  let expected = free_to_take b in
  let dropped = b.mem.dropped in
  let vd = take_verdict src.w [ src; dst ] [ b ] ~dropped expected in
  judge src.w vd outcome (fun t ->
      check_take src.w [ src; dst ] [ b ] ~label:"a memory taken" ~expected
        ~dropped ~lost:(lost_use b) t;
      if t.got then taken_into dst b)

let take_sys src dst =
  let sb = get src in
  let beside = in_branch src.sw in
  guard src.sw @@ fun () ->
  match B.take ~why:"taken" [ sb.b ] with
  | Some [ b ] ->
      Atomic.set dst.cell (Some { sb with b });
      { got = true; beside }
  | Some bs -> failf "a take of one buffer gave %d" (List.length bs)
  | None -> { got = false; beside }

(* Waits *)

let wait_ref access c outcome =
  with_buf c outcome @@ fun b ->
  let vd = verdict () in
  invalid_if vd (dead b);
  owned vd b;
  if access = Rig.Read_write then waits_all vd b.mem else reads vd b.mem;
  judge c.w vd outcome Fun.id

let wait_sys access c = guard c.sw @@ fun () -> B.wait (get c).b access

let wait_device_ref (v : rdevv) outcome =
  let vd = verdict () in
  uses vd [ v.r ];
  judge v.dw vd outcome Fun.id

let wait_device_sys ((s : sdev), w) =
  on_device (s, w);
  guard w @@ fun () -> drain s.d

(* A device's facts answer, lost or not: its last value assigned, its word's,
   and whether it is lost. *)
let facts_ref (v : rdevv) outcome =
  let r = v.r in
  judge v.dw (verdict ()) outcome (fun (submitted, signaled, lost) ->
      if submitted < r.seen then failf "submitted %d after %d" submitted r.seen;
      if signaled > submitted then
        failf "signaled %d past submitted %d" signaled submitted;
      r.seen <- submitted;
      match (lost, r.state) with
      | true, Fine -> fail "a device lost with no fault"
      | true, _ -> lost_dev r
      | false, Lost -> fail "a lost device answers it is not"
      | false, _ -> ())

(* The word first: it never passes the value assigned before. *)
let facts_sys ((s : sdev), w) =
  on_device (s, w);
  guard w @@ fun () ->
  let signaled = Rig.signaled s.d in
  let submitted = Rig.submitted s.d in
  (submitted, signaled, Rig.lost s.d <> None)

(* Polled's seams *)

let polled_cmd f ((s : sdev), _) =
  match s.p with
  | Some p ->
      s.spoiled <- true;
      f p
  | None -> ()

let arm_ref (v : rdevv) = if is_polled v.r then faulting v.r

let run_sys ((s : sdev), _) =
  match s.p with Some p -> ignore (P.run p) | None -> ()

let budget_ref n (v : rdevv) outcome =
  judge v.dw (verdict ()) outcome (fun () ->
      if is_polled v.r then begin
        v.r.budget <- n;
        returned v.r
      end)

let budget_sys n ((s : sdev), w) =
  match s.p with
  | Some _ ->
      on_device (s, w);
      Rig.set_budget s.d n
  | None -> ()

let free_cache_ref (v : rdevv) outcome =
  let vd = verdict () in
  uses ~maybe:true vd [ v.r ];
  returned v.r;
  judge v.dw vd outcome Fun.id

let free_cache_sys ((s : sdev), w) =
  on_device (s, w);
  guard w @@ fun () -> Rig.free_cache s.d

(* A barrier of the file whose memory the cell holds: a view or a borrow of a
   file's buffer reaches its file. The barrier takes the file and reads its
   buffer, on the disk, so it uses neither the cell's buffer nor a device that
   borrowed it: a lost borrower's loss reaches it only through the file's last
   write (rig_disk.mli). A cell of other memory reaches no file, and the call
   does nothing: a [~pre] that refused it would keep the command to the prefix
   on two domains, which most programs leave before a file's buffer is made. *)
let barrier_ref last c outcome =
  with_buf c outcome @@ fun b ->
  let vd = verdict () in
  (* A barrier returns at once on a file of no bytes (rig_disk.mli). A file
     opened for reading has no barrier. *)
  (match b.mem.mkind with
  | File true when b.mem.size > 0 -> reads vd b.mem
  | _ -> ());
  judge c.w vd outcome Fun.id;
  drop_if last c

let barrier_sys last c =
  let sb = take ~last c in
  match sb.m.file with
  | Some f -> guard c.sw @@ fun () -> Rig_disk.barrier f
  | None -> ()

(* The command list *)

let unit_ref _ = ()

(* Forks *)

(* What a forked child sees of a cell: nothing, a loss, an exception, or its
   bytes read on the host. *)
type seen = Empty_cell | Lost_cell | Raised of string | Read of string

let pp_seen ppf = function
  | Empty_cell -> Format.pp_print_string ppf "empty"
  | Lost_cell -> Format.pp_print_string ppf "lost"
  | Raised e -> Format.fprintf ppf "raised %s" e
  | Read s -> Format.fprintf ppf "%d bytes" (String.length s)

type forked = {
  cells_seen : seen list;
  devices_lost : bool list;  (** Each device's loss, in the world's order. *)
  parent_file : bool;
      (** A long file read in the parent while the child runs read its bytes. *)
}

let forked =
  let pp ppf f =
    Format.fprintf ppf "@[{ cells = [%a]; lost = [%a]; parent's file %b }@]"
      (Format.pp_print_list
         ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
         pp_seen)
      f.cells_seen
      (Format.pp_print_list
         ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
         Format.pp_print_bool)
      f.devices_lost f.parent_file
  in
  Testable.make ~pp ~equal:( = )

(* A run of more than 2 MiB, which the disk cuts into segments that the host
   pool's blocking workers read (rig_disk.mli, Reading). *)
let long_file = (2 lsl 20) + 4096

(* Writes and reads back a long file, then removes it. *)
let file_reads w seed =
  let n = long_file and path = file_path w in
  let f =
    match Rig_disk.create_file path n with
    | Ok f -> Rig_disk.buffer f
    | Error e -> failwith e
  in
  B.copy ~src:(host_pattern seed n) ~dst:f;
  let h = B.create Rig.host n in
  B.copy ~src:f ~dst:h;
  (try Sys.remove path with Sys_error _ -> ());
  String.equal (host_bytes h) (Bytes.unsafe_to_string (pattern seed n))

(* In the child every driver's device is lost (rig.mli, Stops and forks), so
   every use of its memory through any buffer and of a borrow on it raises its
   loss (rig.mli, Memory after a loss); an io device stays live, and memory no
   driver met reads its bytes. The parent's files read as before the fork while
   the child runs (rig_disk.mli). *)
let fork_ref w outcome =
  match outcome with
  | Error Skipped when Sys.win32 -> ()
  | Error e -> raise e
  | Ok f ->
      cover "a child sees a device lost" (List.exists Fun.id f.devices_lost);
      cover "a child reads a buffer's bytes"
        (List.exists (function Read s -> s <> "" | _ -> false) f.cells_seen);
      (* Rare here (0.6% of cases at 1000): test_fork.ml states it on every
         run. *)
      classify "a child finds a host buffer over a driver's memory lost"
        (List.exists2
           (fun c seen ->
             match (c.rb, seen) with
             | Some b, Lost_cell ->
                 (not (dead b))
                 && (not (device_work b.on))
                 && device_work b.mem.owner
             | _ -> false)
           w.cells f.cells_seen);
      if not f.parent_file then
        fail "a long file read in the parent beside the child read other bytes";
      List.iter2
        (fun r lost ->
          let driver = device_work r && r.kind <> Disk in
          if lost <> driver then
            failf "in the child, %s is %slost" (kind_name r.kind)
              (if lost then "" else "not "))
        w.devs f.devices_lost;
      List.iter2
        (fun c seen ->
          match (c.rb, seen) with
          | None, Empty_cell -> ()
          | None, _ -> fail "an empty cell read in the child"
          | Some b, _ when dead b -> (
              match seen with
              | Raised "Invalid_argument" -> ()
              | _ -> fail "a dead buffer read in the child")
          | Some b, Lost_cell when device_work b.on || device_work b.mem.owner
            ->
              ()
          | Some b, _ when device_work b.on || device_work b.mem.owner ->
              failf "a buffer on %s over memory of %s read in the child"
                (kind_name b.on.kind)
                (kind_name b.mem.owner.kind)
          | Some b, seen -> (
              let points (st : rstamps) =
                Option.to_list st.writer @ st.writers @ st.users @ st.maybe
              in
              let drivers = List.exists device_work (points b.mem.stamps) in
              match seen with
              | (Lost_cell | Read _) when drivers -> ()
              | Read s -> check_bytes b s
              | Raised e -> failf "a read in the child raised %s" e
              | Lost_cell ->
                  fail "a read in the child lost a device its memory never met"
              | Empty_cell -> fail "a full cell empty in the child"))
        w.cells f.cells_seen

(* The child reads every cell on the host and checks its devices' losses while
   the parent reads a long file, then leaves without this process's exit. *)
let fork_sys w =
  if Sys.win32 then raise Skipped;
  let r, wr = Unix.pipe () in
  S.needs_fork ();
  match Unix.fork () with
  | 0 ->
      Unix.close r;
      let see c =
        match Atomic.get c.cell with
        | None -> Empty_cell
        | Some sb -> (
            let b = sb.b in
            match
              guard w (fun () ->
                  if on_host b then begin
                    B.wait b Rig.Read;
                    host_bytes b
                  end
                  else begin
                    let h = B.create Rig.host (B.length b) in
                    B.copy ~src:b ~dst:h;
                    host_bytes h
                  end)
            with
            | s -> Read s
            | exception Lost_at _ -> Lost_cell
            | exception e -> Raised (Printexc.exn_slot_name e))
      in
      let f =
        try
          Ok
            {
              cells_seen = List.map see w.scells;
              devices_lost = List.map (fun (d, _) -> Rig.lost d <> None) w.sdevs;
              parent_file = true;
            }
        with e -> Error (Printexc.to_string e)
      in
      let oc = Unix.out_channel_of_descr wr in
      Marshal.to_channel oc f [];
      close_out oc;
      Unix._exit 0
  | pid -> (
      Unix.close wr;
      let parent_file = file_reads w 2 in
      let ic = Unix.in_channel_of_descr r in
      let f : (forked, string) result =
        match Marshal.from_channel ic with
        | f -> f
        | exception End_of_file -> (
            match Unix.waitpid [] pid with
            | _, Unix.WSIGNALED n ->
                Error (strf "the child died of %s" (Sys.signal_to_string n))
            | _, Unix.WEXITED n -> Error (strf "the child exited %d" n)
            | _, Unix.WSTOPPED n ->
                Error (strf "the child stopped on %s" (Sys.signal_to_string n)))
      in
      close_in ic;
      (try ignore (Unix.waitpid [] pid) with Unix.Unix_error _ -> ());
      match f with
      | Ok f -> { f with parent_file }
      | Error e -> failwith ("the forked child raised " ^ e))

(* Leaks *)

(* A program that makes every kind of call on every kind of device, without
   faults, and drops what it made, so that what it leaves behind is a leak. A
   call the API refuses here, such as a copy part on a device that runs no copy,
   makes nothing. With [fork], it forks a child that reads its buffers before it
   drops them. *)
let exercise ~fork =
  let step f = try f () with Empty | Skipped | Invalid_argument _ -> () in
  let w = start_sys false () in
  let kinds =
    [ Host; Memory; Disk ]
    @ List.filter_map
        (fun (_, c) ->
          if List.mem c.label [ "polled"; "polled-hidden"; "polled-copyless" ]
          then Some (Polled { c with itself = polled_itself () })
          else None)
        configs
    @ List.map (fun g -> Gpu g) (present ())
  in
  let devs = List.map (fun k -> open_sys k w) kinds in
  (* A copy staged from hidden memory of a Polled device that runs its work only
     when the host sleeps on it, to a GPU, waits on the GPU's leg, which waits
     on Polled's, for rig's still interval, 200 ms, before rig sleeps on the
     producer. Such copies are left to the commands; transfers between GPUs
     stage through GPU legs here. *)
  let transfer ((s, _) as v) ((s', _) as v') j =
    match (s.skind, s'.skind) with
    | Polled { visible = false; itself = false; _ }, Gpu _ -> ()
    | _ -> ignore (transfer_sys v v' 4096 j)
  in
  let cells = Array.init 4 (fun i -> new_cell_sys B.paged_from i w) in
  let c i = cells.(i mod 4) in
  List.iteri
    (fun i v ->
      step (fun () -> create_sys v Rig.Device B.paged_from (c i));
      step (fun () -> fill_sys i false (c i));
      step (fun () -> ignore (read_sys false (c i)));
      List.iteri (fun j v' -> step (fun () -> transfer v v' j)) devs;
      step (fun () -> ignore (borrow_sys v (c (i + 1)) (c (i + 2))));
      step (fun () -> copy_prefix_sys false (c i) (c (i + 1)));
      let own = new_sub_sys w and c_call = new_sub_sys w in
      step (fun () -> make_own_sys v 4096 own);
      step (fun () -> ignore (submit_sys false (c i) (c (i + 1)) own));
      step (fun () -> make_sys v None c_call);
      step (fun () -> ignore (submit_sys false (c i) (c (i + 1)) c_call));
      step (fun () -> claim_sys (c i));
      step (fun () -> release_sys (c i));
      step (fun () -> ignore (take_two_sys (c i) (c (i + 1))));
      step (fun () -> wait_sys Rig.Read_write (c i)))
    devs;
  let disk = List.nth devs 2 in
  step (fun () -> file_sys disk 69632 1 true (c 0));
  step (fun () -> barrier_sys false (c 0));
  step (fun () -> file_sys disk 4096 2 false (c 1));
  step (fun () -> array_sys disk 4096 3 (c 2));
  step (fun () -> keep_sys (new_kept_sys w));
  if fork then step (fun () -> ignore (fork_sys w));
  Array.iter (fun c -> Atomic.set c.cell None) cells;
  List.iter (fun (s, _) -> give_device s) devs;
  remove_files w

(* Returns what a program left to its devices: four rounds of a full collection,
   then a wait for every device's work and its cache given back, since a chain
   of finalisers frees its memory one round late. Then the runtime gives back
   its tables of pointers to the minor heap, up to 800 KB each: it makes each at
   its first use, whichever program that is, and frees them when the minor
   heap's size changes. *)
let settle () =
  for _ = 1 to 4 do
    Gc.full_major ();
    let pooled = Mutex.protect pool_lock (fun () -> !pool) in
    let gpus = Mutex.protect gpu_lock (fun () -> List.map snd !gpus_opened) in
    List.iter
      (fun d ->
        (* An allocation of no bytes drains the device: what was collected
           returns to its library, a file's descriptor closed. *)
        (match
           drain d;
           ignore (B.create d 0)
         with
        | () -> ()
        | exception Rig.Lost _ -> ());
        Rig.free_cache d)
      ((Rig.host :: Rig_disk.device :: List.map (fun s -> s.d) pooled) @ gpus)
  done;
  let control = Gc.get () in
  Gc.set { control with minor_heap_size = control.minor_heap_size / 2 };
  Gc.set control

(* The C heap's bytes and the open descriptors after [n] programs, settled. *)
let census ~fork n =
  for _ = 1 to n do
    exercise ~fork
  done;
  settle ();
  match (S.heap_bytes (), S.descriptors ()) with
  | Some bytes, Some files -> (bytes, files)
  | _ -> skip ~reason:"the system counts no C heap or descriptors" ()

(* Bytes the C heap's own bookkeeping may grow by over eight programs. A leak
   below 2 KiB a program stays under them. *)
let slack = 16 * 1024

(* The process makes what lasts it over its first programs (devices, the staging
   memory, queues grown to their longest): the law runs eight programs
   uncounted, then counts the heap and the descriptors after eight more and
   again after eight after those. A leak grows the heap over every run. *)
let leaves_nothing ~fork =
  if fork && Sys.win32 then skip ~reason:"Windows has no fork" ();
  ignore (census ~fork 8);
  let bytes, files = census ~fork 8 in
  let bytes', files' = census ~fork 8 in
  equal ~msg:"open descriptors" int files files';
  at_most ~msg:"bytes the C heap grew by over eight programs" int ~than:slack
    (bytes' - bytes)

(* Values of two worlds of one program never meet: a call naming both does
   nothing. *)
let one_world ws outcome k =
  match ws with
  | w :: rest when List.exists (fun w' -> w' != w) rest -> (
      match outcome with
      | Error Skipped -> ()
      | _ -> fail "a call on two worlds' values ran")
  | _ -> k ()

let one_world_sys ws =
  match ws with
  | w :: rest when List.exists (fun w' -> w' != w) rest -> raise Skipped
  | _ -> ()

(* Runs [f] holding the locks of the cells [ls] names, after checking their
   worlds [ws]. On two domains it is a call the covers judge ([shared]): it uses
   [reaches], may change the cells and submissions whose locks [changes] lists,
   and with [memories] takes the locks of the memories it reaches. *)
let cells ~ws ?(reaches = []) ?(changes = []) ?(memories = false) ls f =
  one_world_sys ws;
  let w = List.hd ws in
  let memory = function `Memory m -> Some m | `Device _ -> None in
  let memories =
    if memories then
      List.concat_map (fun (_, us) -> List.filter_map memory us) reaches
    else []
  in
  let locks = List.map (fun m -> m.sid) ls @ memories in
  let changes = List.map (fun m -> m.sid) changes in
  Fun.protect ~finally:(fun () -> leave w) @@ fun () ->
  recording w ~locks ~reaches ~changes (fun () -> locked ls f)

let commands ~two ~fork =
  let dw (v : rdevv) = v.dw in
  (* The locks of the cells [cs], when a call empties them ([last]). *)
  let emptied last cs = if last then List.map (fun c -> c.cl) cs else [] in
  (* A call on [c]'s buffer. *)
  let one ?memories ?(last = false) c f =
    cells ~ws:[ c.sw ]
      ~reaches:[ buffer_of c ]
      ?memories ~changes:(emptied last [ c ]) [ c.cl ] f
  in
  (* A copy from [a]'s buffer into [b]'s. *)
  let copies last a b f =
    cells ~ws:[ a.sw; b.sw ]
      ~reaches:[ buffer_of a; buffer_of b ]
      ~memories:true ~changes:(emptied last [ a ]) [ a.cl; b.cl ] f
  in
  let size = size ~two in
  let start =
    command "start"
      (Gen.unit @-> makes world)
      (start_ref two fork) (start_sys two)
  in
  let open_ =
    command "open" (kinds ~two @-> world ^-> makes device) open_ref open_sys
  in
  let new_cell =
    command "cell"
      (size @-> seed @-> world ^-> makes cell)
      new_cell_ref new_cell_sys
  in
  let new_view =
    command "cell of a view" (cell ^-> makes cell) new_view_ref new_view_sys
  in
  let new_pair =
    command "pair of views" (cell ^-> makes pairs) new_pair_ref new_pair_sys
  in
  let new_sub =
    command "submission" (world ^-> makes subs) new_sub_ref new_sub_sys
  in
  let new_kept =
    command "kept cell" (world ^-> makes keeps) new_kept_ref new_kept_sys
  in
  let create =
    command "create"
      (device ^-> memory_kind @-> size @-> cell ^-> judges unit)
      (fun v m n c o ->
        one_world [ dw v; c.w ] o (fun () -> create_ref v m n c o))
      (fun v m n c ->
        cells
          ~ws:[ snd v; c.sw ]
          ~changes:[ c.cl ] [ c.cl ]
          (fun () -> create_sys v m n c))
  in
  let create_host =
    command "create on host"
      (size @-> cell ^-> judges unit)
      (fun n c o -> create_ref { dw = c.w; r = host c.w } Rig.Device n c o)
      (fun n c ->
        cells ~ws:[ c.sw ] ~changes:[ c.cl ] [ c.cl ] (fun () ->
            create_sys
              ({ d = Rig.host; skind = Host; p = None; spoiled = false }, c.sw)
              Rig.Device n c))
  in
  let of_bigarray =
    command "of_bigarray"
      (device ^-> size @-> seed @-> cell ^-> judges unit)
      (fun v n k c o ->
        one_world [ dw v; c.w ] o (fun () -> array_ref v n k c o))
      (fun v n k c ->
        cells
          ~ws:[ snd v; c.sw ]
          ~changes:[ c.cl ] [ c.cl ]
          (fun () -> array_sys v n k c))
  in
  let file =
    command "file"
      (device ^-> size @-> seed @-> Gen.bool @-> cell ^-> judges unit)
      (fun v n k wr c o ->
        one_world [ dw v; c.w ] o (fun () -> file_ref v n k wr c o))
      (fun v n k wr c ->
        cells
          ~ws:[ snd v; c.sw ]
          ~changes:[ c.cl ] [ c.cl ]
          (fun () -> file_sys v n k wr c))
  in
  let borrow_r v a b o =
    one_world [ dw v; a.w; b.w ] o (fun () -> borrow_ref v a b o)
  in
  let borrow_s v a b =
    cells
      ~ws:[ snd v; a.sw; b.sw ]
      ~reaches:[ buffer_of a ]
      ~changes:[ b.cl ] [ a.cl; b.cl ]
      (fun () -> borrow_sys v a b)
  in
  let borrow =
    command "borrow"
      (device ^-> cell ^-> cell ^-> judges bool)
      borrow_r borrow_s
  in
  (* The host's borrows of a device's memory, which only a device the program
     opened as the host would make otherwise. *)
  let borrow_host =
    command "borrow on host"
      (cell ^-> cell ^-> judges bool)
      (fun a b o -> borrow_r { dw = a.w; r = host a.w } a b o)
      (fun a b ->
        borrow_s
          ({ d = Rig.host; skind = Host; p = None; spoiled = false }, a.sw)
          a b)
  in
  let view =
    command "view"
      (eighth @-> eighth @-> cell ^-> cell ^-> judges unit)
      (fun x y a b o -> one_world [ a.w; b.w ] o (fun () -> view_ref x y a b o))
      (fun x y a b ->
        cells ~ws:[ a.sw; b.sw ]
          ~reaches:[ buffer_of a ]
          ~changes:[ b.cl ] [ a.cl; b.cl ]
          (fun () -> view_sys x y a b))
  in
  let fill_s k l c = one ~memories:true ~last:l c (fun () -> fill_sys k l c) in
  let fill =
    command "fill" (seed @-> last @-> cell ^-> judges unit) fill_ref fill_s
  in
  let read_s l c = one ~memories:true ~last:l c (fun () -> read_sys l c) in
  let read = command "read" (last @-> cell ^-> judges octets) read_ref read_s in
  let copy =
    command "copy"
      (last @-> cell ^-> cell ^-> judges unit)
      (fun l a b o -> one_world [ a.w; b.w ] o (fun () -> copy_ref l a b o))
      (fun l a b -> copies l a b (fun () -> copy_sys l a b))
  in
  let copy_prefix =
    command "copy prefix"
      (last @-> cell ^-> cell ^-> judges unit)
      (fun l a b o ->
        one_world [ a.w; b.w ] o (fun () -> copy_prefix_ref l a b o))
      (fun l a b -> copies l a b (fun () -> copy_prefix_sys l a b))
  in
  let queued_copy =
    command "queued copy"
      (last @-> cell ^-> cell ^-> judges unit)
      (fun l a b o ->
        one_world [ a.w; b.w ] o (fun () -> queued_copy_ref l a b o))
      (fun l a b -> copies l a b (fun () -> queued_copy_sys l a b))
  in
  let queued_fill_s k l c =
    one ~memories:true ~last:l c (fun () -> queued_fill_sys k l c)
  in
  let queued_fill =
    command "queued fill"
      (seed @-> last @-> cell ^-> judges unit)
      queued_fill_ref queued_fill_s
  in
  let transfer =
    command "transfer"
      (device ^-> device ^-> size @-> seed @-> judges octets)
      (fun v v' n k o ->
        one_world [ dw v; dw v' ] o (fun () -> transfer_ref v v' n k o))
      (fun v v' n k ->
        one_world_sys [ snd v; snd v' ];
        transfer_sys v v' n k)
  in
  let make_copy =
    command "make copy"
      (device ^-> eighth @-> cell ^-> cell ^-> subs ^-> judges unit)
      (fun v at a b sc o ->
        one_world [ dw v; a.w; b.w; sc.subw ] o @@ fun () ->
        with_buf a o @@ fun x ->
        with_buf b o @@ fun y -> make_ref v (Some (within at x y)) sc o)
      (fun v at a b sc ->
        cells
          ~ws:[ snd v; a.sw; b.sw; sc.ssw ]
          ~reaches:[ buffer_of a; buffer_of b ]
          ~changes:[ sc.scl ] [ a.cl; b.cl; sc.scl ]
        @@ fun () -> make_sys ~at v (Some (a, b)) sc)
  in
  let make_own =
    command "make own copy"
      (device ^-> size @-> subs ^-> judges unit)
      (fun v n sc o ->
        one_world [ dw v; sc.subw ] o (fun () -> make_own_ref v n sc o))
      (fun v n sc ->
        cells
          ~ws:[ snd v; sc.ssw ]
          ~changes:[ sc.scl ] [ sc.scl ]
          (fun () -> make_own_sys v n sc))
  in
  let make_c_call =
    command "make C call"
      (device ^-> subs ^-> judges unit)
      (fun v sc o ->
        one_world [ dw v; sc.subw ] o (fun () -> make_ref v None sc o))
      (fun v sc ->
        cells
          ~ws:[ snd v; sc.ssw ]
          ~changes:[ sc.scl ] [ sc.scl ]
          (fun () -> make_sys v None sc))
  in
  let make_launch =
    command "make launch"
      (device ^-> subs ^-> judges unit)
      (fun v sc o ->
        one_world [ dw v; sc.subw ] o (fun () -> make_launch_ref v sc o))
      (fun v sc ->
        cells
          ~ws:[ snd v; sc.ssw ]
          ~changes:[ sc.scl ] [ sc.scl ]
          (fun () -> make_launch_sys v sc))
  in
  let make_words =
    command "make words"
      (device ^-> subs ^-> judges unit)
      (fun v sc o ->
        one_world
          [ dw v; sc.subw ]
          o
          (fun () -> make_launch_ref ~words:true v sc o))
      (fun v sc ->
        cells
          ~ws:[ snd v; sc.ssw ]
          ~changes:[ sc.scl ] [ sc.scl ]
          (fun () -> make_words_sys v sc))
  in
  let make_held =
    command "make held copy"
      (device ^-> cell ^-> cell ^-> keeps ^-> subs ^-> judges unit)
      (fun v a b k sc o ->
        one_world [ dw v; a.w; b.w; k.kw; sc.subw ] o @@ fun () ->
        with_buf a o @@ fun x ->
        with_buf b o @@ fun y ->
        match k.k with
        | Some _ when not k.dropped ->
            make_ref ~keep:k v (Some (prefixes x y)) sc o
        | _ -> ( match o with Error Empty -> () | _ -> fail "an empty cell"))
      (fun v a b k sc ->
        cells
          ~ws:[ snd v; a.sw; b.sw; k.ksw; sc.ssw ]
          ~reaches:[ buffer_of a; buffer_of b ]
          ~changes:[ sc.scl ]
          [ a.cl; b.cl; k.kcl; sc.scl ]
        @@ fun () -> make_sys ~keep:k v (Some (a, b)) sc)
  in
  let submit =
    command "submit"
      (last @-> cell ^-> cell ^-> subs ^-> judges (pair int int))
      (fun l a b sc o ->
        one_world [ a.w; b.w; sc.subw ] o (fun () -> submit_ref l a b sc o))
      (fun l a b sc ->
        cells ~ws:[ a.sw; b.sw; sc.ssw ]
          ~reaches:[ buffer_of a; buffer_of b; work_of sc ]
          ~memories:true
          ~changes:(emptied l [ a; b ])
          [ a.cl; b.cl; sc.scl ]
          (fun () -> submit_sys l a b sc))
  in
  let keep =
    command "keep"
      (keeps ^-> judges unit)
      (fun k o -> keep_ref k o)
      (fun k -> cells ~ws:[ k.ksw ] [ k.kcl ] (fun () -> keep_sys k))
  in
  let claim_s c = one c (fun () -> claim_sys c) in
  let claim = command "claim" (cell ^-> judges unit) claim_ref claim_s in
  let release_s c = one c (fun () -> release_sys c) in
  let release =
    command "release" (cell ^-> judges unit) release_ref release_s
  in
  let take_two =
    command "take two"
      (cell ^-> cell ^-> judges took)
      (fun a b o -> one_world [ a.w; b.w ] o (fun () -> take_two_ref a b o))
      (fun a b ->
        cells ~ws:[ a.sw; b.sw ]
          ~reaches:[ buffer_of a; buffer_of b ]
          ~changes:[ a.cl; b.cl ] [ a.cl; b.cl ]
          (fun () -> take_two_sys a b))
  in
  let take =
    command "take"
      (cell ^-> cell ^-> judges took)
      (fun a b o -> one_world [ a.w; b.w ] o (fun () -> take_ref a b o))
      (fun a b ->
        cells ~ws:[ a.sw; b.sw ]
          ~reaches:[ buffer_of a ]
          ~changes:[ b.cl ] [ a.cl; b.cl ]
          (fun () -> take_sys a b))
  in
  let wait_s x c = one c (fun () -> wait_sys x c) in
  let wait = command "wait" (access @-> cell ^-> judges unit) wait_ref wait_s in
  (* On two domains, calls on one side of a pair, which none replaces: a use of
     a side is never its last. *)
  let side = Gen.int_range 0 1 in
  let on s (a, b) = if s = 0 then a else b in
  let sided =
    [
      command "fill a side"
        (seed @-> side @-> pairs ^-> judges unit)
        (fun k s p -> fill_ref k false (on s p))
        (fun k s p -> fill_s k false (on s p));
      command "read a side"
        (side @-> pairs ^-> judges octets)
        (fun s p -> read_ref false (on s p))
        (fun s p -> read_s false (on s p));
      command "queued fill of a side"
        (seed @-> side @-> pairs ^-> judges unit)
        (fun k s p -> queued_fill_ref k false (on s p))
        (fun k s p -> queued_fill_s k false (on s p));
      command "claim a side"
        (side @-> pairs ^-> judges unit)
        (fun s p -> claim_ref (on s p))
        (fun s p -> claim_s (on s p));
      command "release a side"
        (side @-> pairs ^-> judges unit)
        (fun s p -> release_ref (on s p))
        (fun s p -> release_s (on s p));
      command "wait on a side"
        (access @-> side @-> pairs ^-> judges unit)
        (fun x s p -> wait_ref x (on s p))
        (fun x s p -> wait_s x (on s p));
      command "borrow a side"
        (device ^-> side @-> pairs ^-> cell ^-> judges bool)
        (fun v s p -> borrow_r v (on s p))
        (fun v s p -> borrow_s v (on s p));
    ]
  in
  let wait_device =
    command "wait device"
      (device ^-> judges unit)
      wait_device_ref wait_device_sys
  in
  let facts =
    command "facts"
      (device ^-> judges (triple int int bool))
      facts_ref facts_sys
  in
  let run = command "run" (device ^-> returns unit) unit_ref run_sys in
  (* A fault or a failure arms on one draw in eight: a device lost early leaves
     the rest of its program little to do. *)
  let arms = Gen.int_range 0 7 in
  let arm f k v = if k = 0 then f v in
  let fault =
    command "fault"
      (arms @-> device ^-> returns unit)
      (arm arm_ref)
      (arm (polled_cmd (fun p -> P.fault p "the model's fault")))
  in
  let fail_ =
    command "fail"
      (arms @-> device ^-> returns unit)
      (arm arm_ref)
      (arm (polled_cmd P.fail))
  in
  let budget =
    command "budget"
      (budgets ~two @-> device ^-> judges unit)
      budget_ref budget_sys
  in
  let free_cache =
    command "free cache" (device ^-> judges unit) free_cache_ref free_cache_sys
  in
  let barrier =
    command "barrier"
      (last @-> cell ^-> judges unit)
      barrier_ref
      (fun l c ->
        cells ~ws:[ c.sw ]
          ~reaches:[ file_of c ]
          ~changes:(emptied l [ c ]) [ c.cl ]
          (fun () -> barrier_sys l c))
  in
  let drop =
    command "drop"
      (cell ^-> returns unit)
      (fun c -> c.rb <- None)
      (fun c ->
        cells ~ws:[ c.sw ] ~changes:[ c.cl ] [ c.cl ] (fun () ->
            Atomic.set c.cell None))
  in
  let drop_sub =
    command "drop submission"
      (subs ^-> returns unit)
      (fun c ->
        unhold_sub c;
        c.sub <- None)
      (fun c ->
        cells ~ws:[ c.ssw ] ~changes:[ c.scl ] [ c.scl ] (fun () ->
            Atomic.set c.ss None))
  in
  let drop_kept =
    command "drop kept value"
      (keeps ^-> returns unit)
      (fun c -> c.dropped <- true)
      (fun c ->
        cells ~ws:[ c.ksw ] [ c.kcl ] (fun () ->
            Atomic.set c.used true;
            Atomic.set c.sk None))
  in
  (* A major collection marks the whole heap: it costs most of a program's time,
     so one draw in four collects. It collects every value dropped before it,
     and the drain after it releases the holds of the submissions among them:
     memory such a submission held is taken again. Two domains' programs make
     none. Each runs 50 times, and a full collection stops every domain, the
     idle ones included: on a loaded machine each stop waits for a domain the
     system has descheduled while the others spin. *)
  let collects = Gen.int_range 0 3 in
  let collect =
    command "collect"
      (collects @-> world ^-> returns unit)
      (fun k w -> if k = 0 then undrop w)
      (fun k _ ->
        if k = 0 then begin
          Gc.full_major ();
          ignore (Sys.opaque_identity (B.create Rig.host 0))
        end)
  in
  (* A command listed [n] times is drawn [n] times as often. On two domains
     values are made in the prefix only, a program's first calls, and nearly
     every command takes a device, a cell or a submission: the makers weigh
     twice there, so that every command is called in some case of a run. *)
  let times n c = List.init n (fun _ -> c) in
  let makes n c = times (if two then 2 * n else n) c in
  List.concat
    [
      [ start ];
      makes 2 new_kept;
      makes 2 new_sub;
      (* On one domain a borrow of a Polled device's memory on another needs two
         of them in one program: devices and borrows weigh more there. *)
      times (if two then 4 else 5) open_;
      makes 3 new_cell;
      (* Two domains' calls reach one memory at once only through two cells that
         hold it, which the prefix rarely leaves as they were made. About half
         of two domains' programs make a pair of such cells that no call
         replaces, and calls on its sides weigh a third of the rest, so that
         most of those programs run two at once. *)
      (if two then makes 3 new_view else []);
      (if two then makes 3 new_pair else []);
      (if two then List.concat_map (times 7) sided else []);
      times 8 create;
      times 3 create_host;
      (if two then [] else times 3 borrow_host);
      times 4 of_bigarray;
      times 4 file;
      times (if two then 5 else 8) borrow;
      times 2 view;
      times 3 fill;
      times 4 read;
      times 3 copy;
      times 4 copy_prefix;
      times 4 queued_copy;
      times 2 queued_fill;
      times 2 transfer;
      times 5 make_copy;
      times 4 make_own;
      times 3 make_c_call;
      times 3 make_launch;
      times 2 make_words;
      (* A held copy takes six values, more than two domains' prefix makes. *)
      (if two then [] else times 6 make_held);
      times 6 submit;
      times 5 keep;
      List.concat_map (times 2) [ claim; wait; facts ];
      (* Two memories free to take at once are rare: takes of two weigh more. *)
      times 4 take_two;
      List.concat_map (times 3) [ release; take; wait_device ];
      times 2 run;
      List.concat_map (times 2) [ fault; fail_; budget; free_cache; barrier ];
      times 3 drop;
      times 2 drop_sub;
      times 2 drop_kept;
      (if two then [] else times 2 collect);
      (if fork then
         times 2
           (command "fork"
              (world ^-> judges forked)
              fork_ref
              (fun w -> cells ~ws:[ w ] [] (fun () -> fork_sys w)))
       else []);
    ]
