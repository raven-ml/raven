(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Def

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

exception Lost of device * string
exception Out_of_memory of device * int

(* The C record *)

external reraise : exn -> 'a = "%reraise"
external c_new : int -> string -> bool -> nativeint -> int -> c
  = "caml_rig_device_new"

external c_io_new : int -> string -> int -> c = "caml_rig_io_new"
external c_host_new : string -> c = "caml_rig_host_new"
external c_slot_word : int -> nativeint = "caml_rig_slot_word"

external c_edge_measures : nativeint -> bool = "caml_rig_edge_measures"
[@@noalloc]
(* Publishes a device's record and marks the slot its open took published,
   negating it, in one call: the open's end gives back only an unpublished
   slot. *)
external c_publish : c -> int Atomic.t -> unit = "caml_rig_publish"
external c_committed : c -> int = "caml_rig_committed" [@@noalloc]
external c_commit : c -> int = "caml_rig_commit"
external c_settle : c -> int -> int = "caml_rig_settle"
external c_trim : c -> int = "caml_rig_trim"
external c_wait_room : c -> int = "caml_rig_wait_room"

external c_measures :
  c -> int -> (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Array1.t -> int
  = "caml_rig_measures"

external c_measures_free : c -> int -> int = "caml_rig_measures_free"
external c_done : int -> bool = "caml_rig_done" [@@noalloc]
external c_lost : int -> bool = "caml_rig_lost" [@@noalloc]

(* The device whose lost range of its slot holds a point, if one does. *)
external c_range_device : int -> device option = "caml_rig_range_device"

(* The timeline of the device of a slot and an [opened] id, read from the
   slot's line while the line names it: the word and the last value given
   are -1 and the state Ended once a later device's record wrote the line,
   and [c_final] of its record answers the values. *)
external c_word : int -> int -> int = "caml_rig_word" [@@noalloc]
external c_submitted : int -> int -> int = "caml_rig_submitted" [@@noalloc]
external c_state : int -> int -> int = "caml_rig_state" [@@noalloc]
external c_final : c -> int = "caml_rig_final" [@@noalloc]
external c_why : c -> string = "caml_rig_why"
external c_base : c -> int = "caml_rig_base" [@@noalloc]

(* Gives a device that nothing knows yet the host address of the word of its
   driver's own. *)
external c_set_own : c -> int -> unit = "caml_rig_set_own" [@@noalloc]

(* Raises a device's slot's word to the word of its driver's own, while the
   device holds the slot. *)
external c_read_own : c -> unit = "caml_rig_read_own"

(* The first point of the stamps [st] that a lost device did not reach, among
   their uses' if [every] and every device's last write's otherwise, [0] for
   none. *)
external c_stamps_lost : int -> bool -> int = "caml_rig_stamps_lost"
[@@noalloc]
(* Loses a device, the process's failure if [counts] and a fault of a
   counted call if [fault]: whether this call lost it. *)
external c_lose : c -> string -> counts:bool -> fault:bool -> bool
  = "caml_rig_lose"

(* [caml_rig_raised] reads a scope as [Faults] 0, [Any] 1, or [Any_but]'s
   block. *)
type scope = Faults | Any | Any_but of Obj.Extension_constructor.t

external c_raised : c -> exn -> Obj.Extension_constructor.t -> scope -> bool
  = "caml_rig_raised"

external c_faulted : c -> bool = "caml_rig_faulted" [@@noalloc]
external c_stopped : c -> unit = "caml_rig_stopped"
external c_await_stop : c -> int -> bool = "caml_rig_await_stop"

(* What a device owes its driver ([rig_stubs.h]'s [struct release_list]): one
   object less, which frees the slot at zero, and its own count, given up. Each
   answers whether it freed the slot. *)
external c_paid : c -> bool = "caml_rig_paid"
external c_vacate : c -> device -> bool = "caml_rig_vacate"
external c_next_value : c -> int = "caml_rig_next_value"
external c_claim_own : c -> bool = "caml_rig_claim_own"
external c_unclaim : c -> unit = "caml_rig_unclaim"
external c_fail : string -> bool = "caml_rig_fail"
external c_failed : unit -> string option = "caml_rig_failed"
external c_first : unit -> int = "caml_rig_first" [@@noalloc]
external c_enter : c -> int = "caml_rig_enter"
external c_in_driver_call : unit -> bool = "caml_rig_in_driver_call"
[@@noalloc]
external c_exit : c -> unit = "caml_rig_exit"
external c_spin : c -> int -> int -> int = "caml_rig_spin"
external c_producers : c -> int array = "caml_rig_producers"
external c_waits_in_queue : c -> bool = "caml_rig_waits_in_queue"
external release_list : unit -> int = "caml_rig_release_list"
external c_release : c -> int = "caml_rig_device_release" [@@noalloc]
external c_host_cache : unit -> int = "caml_rig_host_cache_bytes"

(* The bytes of the host's largest cache, as the system states it
   ([rig_processor.c]). *)
let host_cache_bytes () = match c_host_cache () with 0 -> None | n -> Some n

(* The most threads a host launch runs on, the pool's performance cores
   ([rig_host_code.c]), which rig.pool counts as the program starts. *)
let host_compute_units = Rig_pool.performance_cores

(* [c_next i] is the least index from [i] on of a published device, 0 for
   none. *)
external c_next : int -> int = "caml_rig_next" [@@noalloc]

(* The C line's states: [rig_stubs.h]'s enum. *)
let live_state = 0
let owed_state = 2
let ended_state = 4
let orphaned_state = 5

external still : unit -> int = "caml_rig_still_ms" [@@noalloc]

(* How long a device's word stands still, by its still clock ([observe]),
   before a wait blocks in the driver and looks at its producers, and the
   longest a blocking call of a wait lasts: each returns to OCaml within it,
   where a pending [Sys.Break] raises. [rig_device.c]'s STILL_MS. *)
let still_ms = still ()

(* How long a wait reads a word the device writes before it releases the
   domain lock to spin: past a submission's round trip on the GPUs measured
   (3.5 us on kimchi's RTX 5000), so that a wait for work about to complete
   costs no release; the domain's other threads wait at most this long. It
   polls, so other domains' collections never wait on it. *)
let held_ns = 4_000

(* Tables by device index *)

(* Values by device index, from 0 to [Point.max_index], read without a lock:
   chunks of [chunk] entries, each replaced whole when one of its entries is
   set. A set copies one chunk, however many devices the process made, and a
   chunk left with only [empty] entries goes, so a table holds chunks only
   around the indices it has values for. *)
module Table = struct
  let bits = 8
  let chunk = 1 lsl bits

  type 'a t = { empty : 'a; chunks : 'a array Atomic.t array }

  let make empty =
    let n = (Point.max_index lsr bits) + 1 in
    { empty; chunks = Array.init n (fun _ -> Atomic.make [||]) }

  let get t i =
    let c = Atomic.get t.chunks.(i lsr bits) in
    if Array.length c = 0 then t.empty else c.(i land (chunk - 1))

  let rec set t i v =
    let a = t.chunks.(i lsr bits) in
    let c = Atomic.get a in
    let c' =
      if Array.length c = 0 then Array.make chunk t.empty else Array.copy c
    in
    c'.(i land (chunk - 1)) <- v;
    let c' = if Array.for_all (fun x -> x == t.empty) c' then [||] else c' in
    if not (Atomic.compare_and_set a c c') then set t i v
end

module Strings = Map.Make (String)
module Int_map = Map.Make (Int)

let no_waits = { Rig_edge.stores = false; hosts = false }

let make_device ~index ~name ~machine ~kind ~c ~arch ~bus ~queues ~copy_engine
    ~completion ~waits ~hang_ms ~maps_host ~alignment ~granules ~cache_bytes
    ~compute_units ~host_addresses ~mapped_memory ~word ~own ~word_region ~key
    ~software ~fault ~capability ~counters ~budget ~opened =
  let live =
    {
      c;
      queues;
      copy_engine;
      completion;
      waits;
      hang_ms;
      progress = { seen = 0; idle = true; since = 0 };
      seen = -1;
      since = 0;
      word;
      own;
      word_region;
      word_unmaps = 1;
      fault;
      release = c_release c;
      lock = Lock.create ();
      used = 0;
      cached = 0;
      cache = Int_map.empty;
      retiring = [||];
      nretiring = 0;
      judged = 0;
      freeing = false;
      pending = ([], []);
      pairs = [||];
      mapped = Int_map.empty;
      halves = [||];
      laps = 0;
    }
  in
  {
    index;
    name;
    machine;
    kind;
    arch;
    maps_host;
    alignment;
    granules;
    cache_bytes;
    compute_units;
    host_addresses;
    mapped_memory;
    key;
    software;
    capability;
    counters;
    budget;
    budgets = 0;
    closing = 0;
    locals = [];
    live;
    base = c_base c;
    opened;
    bus;
  }

(* The host's fault, which nothing raises. *)
exception No_fault

(* The alignment of the C library's [malloc] on every 64-bit host, which a host
   buffer starts on at least ([rig_heap.c]). *)
let malloc_alignment = 16

(* The bytes of rig's word, the least unit a driver takes memory in
   ({!Rig.word}). *)
let word_bytes = 4

(* The host runs launches of linked code ([rig_host_code.c]) on its one queue,
   and waits on the host for other devices' points. *)
let host =
  let queues = [| { Rig_edge.name = "COMPUTE:0"; runs = [ Launch ] } |] in
  let d =
    make_device ~index:0 ~name:"CPU" ~machine:Here ~kind:Host
      ~c:(c_host_new "CPU") ~arch:Cpu.host_arch ~bus:None ~queues
      ~copy_engine:None ~completion:Rig_edge.Host ~waits:no_waits ~hang_ms:None
      ~maps_host:false ~alignment:malloc_alignment ~granules:[ (0, word_bytes) ]
      ~cache_bytes:(host_cache_bytes ()) ~compute_units:None
      ~host_addresses:false ~mapped_memory:false
      ~word:(Nativeint.to_int (c_slot_word 0)) ~own:false
      ~word_region:None ~key:(-1)
      ~software:false
      ~fault:[%extension_constructor No_fault]
      ~capability:None ~counters:[] ~budget:max_int ~opened:0
  in
  d

(* The table of devices *)

(* Every device by its slot: the last device that took the slot, which keeps
   it until a later one does; the host for a slot no device took. *)
let devices = Table.make host

let of_index i = Table.get devices i
let register d = Table.set devices d.index d

(* Whether [d] is the device of the point [p]: [p] lies on [d]'s slot, after
   the value [d]'s timeline started after. *)
let[@inline] owns d p = d.index = Point.index p && Point.value p > d.base

let iter f =
  let rec from i =
    match c_next i with
    | 0 -> ()
    | i ->
        f (of_index i);
        from (i + 1)
  in
  from 1

let () =
  Printexc.register_printer (function
    | Lost (d, why) -> Some (strf "%s lost: %s" d.name why)
    | Out_of_memory (d, n) -> Some (strf "%s cannot allocate %d bytes" d.name n)
    | _ -> None)

(* Facts *)

let is_host d = match d.kind with Host -> true | _ -> false
let is_io d = match d.kind with Io -> true | _ -> false

let compute_units d =
  match d.kind with
  | Host -> Some (host_compute_units ())
  | Driver _ | Io -> d.compute_units

(* Whether [d] is lost. The host is never lost: a use of its memory reads no C
   record. *)
let[@inline] state (d : device) = c_state d.index d.opened
let[@inline] is_lost d = d.index <> 0 && state d <> live_state
let[@inline] is_live d = state d = live_state
let orphaned d = state d = orphaned_state

let why d = c_why d.live.c
let lost d = if is_lost d then Some (why d) else None
let raise_lost d = raise (Lost (d, why d))

(* [d]'s loss as {!Lost} prints it. *)
let printed d = strf "%s lost: %s" d.name (why d)

let submitted (d : device) =
  let v = c_submitted d.index d.opened in
  if v >= 0 then v else c_final d.live.c

(* [d]'s slot word, or its record's final value once its slot passed on. *)
let slot_word (d : device) =
  let w = c_word d.index d.opened in
  if w >= 0 then w else c_final d.live.c

(* [d]'s word. One of its driver's own moves its slot's word as rig reads
   it. *)
let word d =
  if d.live.own then c_read_own d.live.c;
  slot_word d

let committed d = c_committed d.live.c

(* One past [d]'s last value, read under its C mutex: a value that every
   submit whose waits were checked before it took, or will take ([+ 1] covers
   the submit between its check and its value). *)
let next_value d = c_next_value d.live.c

(* Locks *)

let protect d f x = Lock.protect d.live.lock f x

(* Signals

   Every call below rig's core runs with the thread's signals blocked
   ([rig_mask] and [rig_unmask] of [rig_edge.h]): a driver unblocks them only
   inside its waits, so a Ctrl-C lands in a driver only there. Each bracket
   gives the mask back after the call's outcome is recorded, so that a
   [Sys.Break] raised at the next poll point is the program's, and never
   taken for the driver's. *)

(* Gives the thread its mask back and raises [e] again. *)
let unmask_raise e =
  let bt = Printexc.get_raw_backtrace () in
  Rig_edge_primitive.unmask ();
  Printexc.raise_with_backtrace e bt

let masked f =
  Rig_edge_primitive.mask ();
  match f () with
  | r ->
      Rig_edge_primitive.unmask ();
      r
  | exception e -> unmask_raise e

(* The steps of a batch that one mask covers. *)
let batch_steps = 64

(* Takes and frees values of [x] until a take is [stop], a free is [false]
   or [n] were freed: whether [n] were. *)
let rec steps take free x ~stop n =
  n = 0
  ||
  let v = take x in
  v != stop && free x v && steps take free x ~stop (n - 1)

let rec batch take free x ~stop =
  Rig_edge_primitive.mask ();
  match steps take free x ~stop batch_steps with
  | false -> Rig_edge_primitive.unmask ()
  | true ->
      Rig_edge_primitive.unmask ();
      (* Outside every pair, [block] blocks nothing: it runs what a poll
         point runs, the handlers of the signals pending included. *)
      Rig_edge_primitive.block ();
      batch take free x ~stop
  | exception e -> unmask_raise e

let refuse_held fn =
  invalid_arg
    ("Rig." ^ fn
   ^ ": called from a signal handler, finaliser or Gc.Memprof callback \
      inside a lock of the calling thread's")

let[@inline] check_held fn =
  if Rig_edge_primitive.holds () <> 0 then refuse_held fn

(* The host of each other machine named so far: a machine has one for its
   life. *)
let machines : device Strings.t ref = ref Strings.empty
let table_lock = Lock.create ()

let host_of (d : device) =
  match d.machine with Here -> host | Hosts _ -> d | On h -> h
let same_machine d d' = host_of d == host_of d'

let machine_of = function
  | None -> Here
  | Some d ->
      let h = host_of d in
      if h == host then Here else On h

(* The name of machine [m], [None] for this one. *)
let rec machine_name = function
  | Here -> None
  | Hosts m -> Some m
  | On h -> machine_name h.machine

(* Values per device *)

(* A key's value on a device lies in the device's [locals], under the key's id,
   so a later device of its slot starts with none and an init that runs past its
   device's stop finds no other device's value. [locals] is replaced whole under
   the device's lock, so a get that finds its value reads it without the lock. A
   store on a lost device keeps nothing and raises, and the device's end empties
   [locals] after the loss ([end_lost]), so no value outlives it. *)
type 'a key = { init : device -> 'a; id : 'a Type.Id.t }

let new_key init = { init; id = Type.Id.make () }

let rec find : type a. a key -> local list -> a option =
 fun k -> function
  | [] -> None
  | Local (id, v) :: l -> (
      match Type.Id.provably_equal k.id id with
      | Some Equal -> Some v
      | None -> find k l)

(* [k]'s value on [d], storing [v] unless a value came first: [None] if [d]
   is lost. *)
let store_locked (k, d, v) =
  match find k d.locals with
  | Some _ as kept -> kept
  | None when is_lost d -> None
  | None ->
      d.locals <- Local (k.id, v) :: d.locals;
      Some v

let store k d v =
  match protect d store_locked (k, d, v) with
  | Some v -> v
  | None -> raise_lost d

(* [k]'s value among [l], made if absent. It finds a value without
   allocating. *)
let rec value_in : type a. a key -> device -> local list -> a =
 fun k d -> function
  | [] ->
      check_held "Local.get";
      store k d (k.init d)
  | Local (id, v) :: l -> (
      match Type.Id.provably_equal k.id id with
      | Some Equal -> v
      | None -> value_in k d l)

let local k d =
  if is_lost d then raise_lost d;
  value_in k d d.locals

let drop_locked d = d.locals <- []
let drop_values d = protect d drop_locked d

(* The table of names *)

(* An open of a name: its slot in the table of names is [k], the machine's
   name and the device's. [thread] is the number of the thread that runs it.
   [opening] says whether the slot reads [Opening] for it, [index] holds the
   device slot it took, [0] for none and negated once its device is
   published, which the C stubs that take, give back and publish store,
   [ended] says that an exception ended it, and [id] is unique for the
   process, [-1] until the open took its slot. *)
type request = {
  fn : string;
  machine : machine;
  k : string option * string;
  full : string;
  key : int;
  thread : int;
  mutable opening : bool;
  index : int Atomic.t;
  mutable ended : bool; [@atomic]
  mutable id : int;
}

(* Takes a device slot and stores it in [a] ([0] if every slot is held), and
   gives [a]'s back, zeroing it. Each runs no OCaml code, so no asynchronous
   exception comes between the move of the slot and its record. *)
external c_take : int Atomic.t -> int = "caml_rig_take"
external c_give : int Atomic.t -> unit = "caml_rig_give"

(* The calling thread's number, which no other thread of the process has. *)
external c_thread : unit -> int = "caml_rig_thread" [@@noalloc]

(* Whether a thread's number is one of this process's threads, as every number
   is but, in a forked child, those of the parent's other threads; and the forks
   between rig's start and this process. *)
external c_thread_here : int -> bool = "caml_rig_thread_here" [@@noalloc]
external c_forks : unit -> int = "caml_rig_forks" [@@noalloc]

(* Drains every device ({!Memory.drain_all}), which may free slots. *)
let drain_all : (unit -> unit) ref = ref ignore

type slot = Opening of request | Open of device

module Names = Map.Make (struct
  type t = string option * string

  let compare (m, n) (m', n') =
    match String.compare n n' with
    | 0 -> Option.compare String.compare m m'
    | c -> c
end)

let table : slot Names.t ref = ref Names.empty
let opens = Atomic.make 1

(* The opens an exception ended, counted as each marks itself ended and
   uncounted once ended, so that an open reads the table for them only while
   there are some: a table of thousands of open devices costs every open a
   walk of it otherwise. *)
let interrupted = Atomic.make 0

(* [c_forks] as it stood when the opens that a fork left to no thread were last
   ended, under the table's lock ([end_interrupted]). *)
let forks_ended = ref 0

(* Under the table's lock: removes [d]'s names, so an open of them makes a new
   device. The end of a lost device removes them last ([end_lost]), so the table
   holds the devices that are live or whose end has not finished. *)
let forget_locked d =
  let other _ = function Open d' -> d' != d | Opening _ -> true in
  table := Names.filter other !table

(* Loss and stops *)

let answered : (device -> unit) ref = ref ignore

let stop_returned (d : device) = state d >= ended_state

(* Whether the stop of [d] returned and its word shows its last submitted
   value: no work of it runs. An orphaned device's work is its parent's. *)
let stopped (d : device) =
  state d = ended_state && word d >= submitted d

(* What a device owes *)

(* The devices whose words of their drivers' own lost their last mapping, which
   the next drain gives back: a submit gives back mappings of words, and must
   not wait for a free, which CUDA's does for the GPU's running work. A device
   enters once, after its slot was freed, and a drain that raises nothing
   empties the list. *)
let unmapped : device list Atomic.t = Atomic.make []

let rec push_unmapped p =
  let l = Atomic.get unmapped in
  if not (Atomic.compare_and_set unmapped l (p :: l)) then push_unmapped p

let word_unmapped p =
  if
    Atomic.Loc.fetch_and_add [%atomic.loc p.live.word_unmaps] (-1) = 1
    && p.live.own
  then push_unmapped p

(* The call that frees [d]'s slot lets go of its word. *)
let paid (d : device) = if c_paid d.live.c then word_unmapped d

(* [stopped] raises the slot's word to a word of the driver's own, which the C
   call then reads. *)
let vacate (d : device) =
  if stopped d && c_vacate d.live.c d then word_unmapped d

(* Runs [d]'s stop if it is owed and no counted call runs on [d]. Only a close
   and an open of [d]'s name call it ([end_lost]), outside the calls that lost
   [d], so an exception that cut such a call short, and may land again in its
   handlers, never lands in the stop.

   One handler covers the stop from its claim to the move of the state, and
   [called], made before the claim so that no allocation parts the claim from
   the handler, and stored with the thread's signals blocked right before the
   driver's stop, tells it which way to go: an exception before the store owes
   the stop again; from the driver's stop on, the state moves on whatever else
   the stop did, since the device must count as stopped or not. The move follows
   the handler's end with nothing between that polls, so no exception leaves the
   stop claimed. From the claim to that move or the give-back, the thread counts
   the stop in C, so a close from a callback inside it refuses ([check_close]).
   A stop that raised may have left the device's work running, which asks
   nothing more of rig: its memory returns once it is Stopped, as its word shows
   its last value, which a driver writes only once no work of the device
   runs. *)
let own_stop d =
  let called = ref false in
  if state d = owed_state && c_claim_own d.live.c then
    match
      let fault = if c_faulted d.live.c then Some (why d) else None in
      match d.kind with
      | Driver { m; h; _ } -> (
          let module D = (val m) in
          Rig_edge_primitive.mask ();
          called := true;
          match D.stop h ~fault with
          | () -> Rig_edge_primitive.unmask ()
          | exception D.Fault _ -> Rig_edge_primitive.unmask ()
          | exception e -> unmask_raise e)
      | Io | Host -> called := true
    with
    | () -> c_stopped d.live.c
    | exception e ->
        if !called then c_stopped d.live.c else c_unclaim d.live.c;
        Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* Ends the lost [d], for a close or an open of its name: runs its stop if it is
   owed and claimable, and once the stop returned, whichever call ran it, drops
   its values, drains it and removes its names. Whether the stop returned.

   Each step may raise: the driver's stop, its free in the drain, or an
   asynchronous exception. Each can run again, and each call runs them all, so
   the next close or open of the name finishes what an exception cut short. The
   names go last, since an open of the name and a close of the machine's host
   find [d] by them. Two calls may end [d] at once, as two drains may run at
   once.

   An orphan keeps its values: its driver is the parent's to call, and a value's
   finaliser may call it. *)
let end_lost d =
  own_stop d;
  stop_returned d
  && begin
    if not (orphaned d) then drop_values d;
    !answered d;
    Lock.protect table_lock forget_locked d;
    true
  end

(* A hang a wait found: loses [d] for [why], as a fault, and raises its
   loss. *)
let hung d why =
  ignore (c_lose d.live.c why ~counts:true ~fault:true);
  raise_lost d

let lose d why =
  match d.kind with
  | Host -> invalid_arg "Rig.lose: the host is never lost"
  | Driver _ | Io -> ignore (c_lose d.live.c why ~counts:true ~fault:false)

(* Ends the counted call on [d] that raised [e], which ran masked. Its first
   step is one C call that loses [d] for a fault or an exception in [scope]
   and ends the count, and nothing allocates or polls before it: a second
   exception landing in this handler finds both done. It then gives the
   thread its mask back, and returns for a fault and raises another exception
   again. *)
let raised d scope e =
  let fault = c_raised d.live.c e d.live.fault scope in
  let bt = Printexc.get_raw_backtrace () in
  Rig_edge_primitive.unmask ();
  if not fault then Printexc.raise_with_backtrace e bt

(* A sleep's fault loses [d], and another exception passes through. The thread
   gets its mask back once [d]'s count has ended. *)
let slept d e =
  let fault = c_raised d.live.c e d.live.fault Faults in
  let bt = Printexc.get_raw_backtrace () in
  Rig_edge_primitive.unmask ();
  if fault then raise_lost d else Printexc.raise_with_backtrace e bt

let counted d scope f x =
  match c_enter d.live.c with
  | 0 -> (
      Rig_edge_primitive.mask ();
      match f x with
      | r ->
          c_exit d.live.c;
          Rig_edge_primitive.unmask ();
          r
      | exception e ->
          raised d scope e;
          raise_lost d)
  | _ -> raise_lost d

(* [f] runs unmasked inside the count, as the caller's code, so a close from
   it refuses as any close inside a count does ([check_close]); the flush
   runs masked as [counted]'s call does. Nothing polls between [f]'s end and
   the mask, so a signal pending as [f] returns or raises lands after the
   count ended. A flush that raises after [f] raised loses [d] as [counted]
   loses it, and [f]'s exception passes. In a child forked inside [f], [d] is
   the parent's, Orphaned: the child calls no driver on it, and the end of
   the count, which the fork forgot, ends nothing. *)
let stores d flush h f x =
  if c_enter d.live.c <> 0 then raise_lost d;
  match f x with
  | r when orphaned d ->
      c_exit d.live.c;
      r
  | r -> (
      Rig_edge_primitive.mask ();
      match flush h with
      | () ->
          c_exit d.live.c;
          Rig_edge_primitive.unmask ();
          r
      | exception e ->
          raised d Any e;
          raise_lost d)
  | exception e when orphaned d ->
      let bt = Printexc.get_raw_backtrace () in
      c_exit d.live.c;
      Printexc.raise_with_backtrace e bt
  | exception e ->
      Rig_edge_primitive.mask ();
      let bt = Printexc.get_raw_backtrace () in
      (match flush h with
      | () -> c_exit d.live.c
      | exception lost -> ignore (c_raised d.live.c lost d.live.fault Any));
      Rig_edge_primitive.unmask ();
      Printexc.raise_with_backtrace e bt

type given = Given | Later

(* On a stopped device a failure of the call, its fault or its memory's, gives
   back nothing more. On a live one a fault loses the device, which its caller
   never sees: a give is no use of the device. An object that did not go back
   is still in the caller's hand, which puts it back where the drain after
   [d]'s stop finds it, ahead of what waits behind it, such as an image's
   code memory behind its unload. *)
let give_uncounted d scope f x y =
  if orphaned d then Given
  else if stopped d then begin
    Rig_edge_primitive.mask ();
    match f x y with
    | () ->
        Rig_edge_primitive.unmask ();
        Given
    | exception Sys_error _ ->
        Rig_edge_primitive.unmask ();
        Given
    | exception e when Obj.Extension_constructor.of_val e == d.live.fault ->
        Rig_edge_primitive.unmask ();
        Given
    | exception e -> unmask_raise e
  end
  else if c_enter d.live.c <> 0 then Later
  else begin
    Rig_edge_primitive.mask ();
    match f x y with
    | () ->
        c_exit d.live.c;
        Rig_edge_primitive.unmask ();
        Given
    | exception e ->
        raised d scope e;
        Given
  end

let gave d =
  paid d;
  Given

(* The driver had its call, so an exception from it counts the object gone too,
   before it passes on, with nothing allocated first. Nothing polls between the
   call's return and the count, so no signal's exception lands there. *)
let give d scope f x y =
  match give_uncounted d scope f x y with
  | Given -> gave d
  | Later -> Later
  | exception e ->
      paid d;
      reraise e

(* A fail runs no stop: each device's runs at its close. *)
let fail why = ignore (c_fail why : bool)

let failure () =
  match c_first () with
  | 0 -> None
  | -1 -> c_failed ()
  | i -> Some (printed (of_index i))

(* The timeline *)

(* How long a sleep may watch the word [w] under [d]'s hang bound [hang], or a
   loss of [d] once the bound passed. The clock restarts when the word moved or
   [d] was idle at this look or the last, and runs on while the same committed
   value stays above the word. A device whose queue waits for a producer's
   unreached value counts as idle: its own work may not have started. The word
   is read again here: [w] was read before a commit that may have waited for
   the turn as long as the still interval. The clock runs in ns, so the loss
   comes no sooner than [hang] ms after the restart, and the sleep is rounded
   up to whole ms, so it does not wake just short of the bound. A bound beyond
   [max_int] ns, about 146 years, counts as [max_int] ns. A restart another
   waiter stored after this one read the clock counts as no time passed: the
   time since it would be negative, and the time left would wrap past
   [max_int] and lose [d] at once. *)
let bounded (d : device) w ~still_ms hang =
  let w = Int.max w (word d) in
  let l = d.live in
  let now = Rig_clock.now () and p = l.progress in
  let idle = committed d <= w || c_waits_in_queue l.c in
  if idle || p.idle || p.seen <> w then begin
    l.progress <- { seen = w; idle; since = now };
    if idle then still_ms else Int.min still_ms hang
  end
  else
    let hang_ns =
      if hang > max_int / 1_000_000 then max_int else hang * 1_000_000
    in
    let left = hang_ns - Int.max 0 (now - p.since) in
    if left <= 0 then hung d (strf "no progress for %d ms" hang);
    Int.min still_ms (((left - 1) / 1_000_000) + 1)

(* A counted call, written out so that a wait's sleep without a hang bound
   allocates nothing. *)
let sleep d ~seen ~still_ms =
  match d.kind with
  | Driver { m; h; _ } -> (
      let module D = (val m) in
      let l = d.live in
      let still_ms =
        match l.hang_ms with
        | None -> still_ms
        | Some hang -> bounded d seen ~still_ms hang
      in
      if c_enter l.c <> 0 then raise_lost d;
      Rig_edge_primitive.mask ();
      match D.sleep h ~seen ~still_ms with
      | () ->
          c_exit l.c;
          Rig_edge_primitive.unmask ()
      | exception e -> slept d e)
  | _ -> ()

module Answer = struct
  let ok = 0
  let busy = 1
  let no_room = 2
  let never = 3
  let producer_lost = 6
  let failed = 7
  let no_memory = 8
  let grow = 9
end

(* Commits [d]'s submitted work if [d]'s turn frees within the still interval:
   whether it did, or found [d] lost. A commit that fails has lost [d], whose
   stop is then owed. *)
let commit_once d = c_commit d.live.c <> Answer.busy

let rec commit d v =
  if committed d < v && c_commit d.live.c = Answer.busy then commit d v

let rec settle d v =
  let r = c_settle d.live.c v in
  if r = Answer.busy then settle d v else r = Answer.ok

let rec measures d v out =
  let r = c_measures d.live.c v out in
  if r = Answer.busy then measures d v out else r = Answer.ok

let rec forget_measures d v =
  let r = c_measures_free d.live.c v in
  if r = Answer.busy then forget_measures d v else r = Answer.ok

(* The driver's retire, a counted call written out so that it allocates nothing.
   A fault loses [d], which the caller never sees, as at [give]; the loss of
   another exception passes it on. A child forked from the device's process
   calls nothing: the device's work is its parent's. *)
let retire d =
  match d.kind with
  | Driver { m; h; _ } when not (orphaned d) ->
      let module D = (val m) in
      let l = d.live in
      if c_enter l.c = 0 then begin
        Rig_edge_primitive.mask ();
        match D.retire h with
        | () ->
            c_exit l.c;
            Rig_edge_primitive.unmask ()
        | exception e -> raised d Any e
      end
  | _ -> ()

let rec trim_queues d = if c_trim d.live.c = Answer.busy then trim_queues d

let trim d =
  trim_queues d;
  retire d

let wait_room d = c_wait_room d.live.c

(* Raises [l.since] to [now], never lowers it: of two restarts that race, the
   later [now] stays. *)
let rec raise_since (l : live) now =
  let s = l.since in
  if now > s && not (Atomic.Loc.compare_and_set [%atomic.loc l.since] s now)
  then raise_since l now

(* Restarts [l]'s still clock, in one step: stores [m] as [seen] if it still
   reads [seen], and then tries once to raise [since] to [now]. Whether
   [seen] took [m]. *)
let[@poll error] restart (l : live) seen m now =
  Atomic.Loc.compare_and_set [%atomic.loc l.seen] seen m
  && begin
    let s = l.since in
    if now > s then
      ignore (Atomic.Loc.compare_and_set [%atomic.loc l.since] s now : bool);
    true
  end

(* How long, in whole ms, [d]'s word has stood at [w] as of [now], a time
   of [Rig_clock], by [d]'s still clock. The clock runs in
   ns, so it reads [still_ms] only once that much time has passed. A read
   above the clock's restarts it: the word moved, or work came to a device
   whose word had reached all its work. A read at or below it, the same
   stillness or a stale read, leaves it. [restart] stores [seen] and tries
   [since] in one step, which no exception cuts; [raise_since] retries only
   if a racing restart moved [since] first, so an exception there leaves
   that restart's time. A reader on another domain between the two stores
   sees the clock long for a round, and a reader whose [now] predates
   another's restart reads 0 for a round, as a time below 0 counts as
   none. *)
let rec observe d w now =
  let l = d.live in
  let m = if committed d > w then (2 * w) + 1 else 2 * w in
  let seen = l.seen in
  if m <= seen then Int.max 0 (now - l.since) / 1_000_000
  else if restart l seen m now then begin
    raise_since l now;
    0
  end
  else observe d w now

(* A device whose unreached work waits in its queue on another's surfaces that
   producer's recorded fault: a sleep of no length raises it, and the loss
   spreads. A producer is the device its slot holds, as no entry of an
   earlier device's points is unreached. It is judged by its own clock, at a
   fresh [now]: one whose word moved, or that took new work, within the still
   interval is left alone. *)
let look_at_producers d =
  Array.iter
    (fun i ->
      let p = of_index i in
      if not (is_lost p) then
        try
          let w = word p in
          if observe p w (Rig_clock.now ()) >= still_ms then
            sleep p ~seen:w ~still_ms:0
        with Lost _ -> ())
    (c_producers d.live.c)

(* Reads [d]'s word until it reaches [v] or the clock [until]: the word. *)
let rec spin_held (d : device) v until =
  let w = slot_word d in
  if w >= v || Rig_clock.now () >= until then w
  else begin
    Domain.cpu_relax ();
    spin_held d v until
  end

(* Waits for [d]'s value [v] until the word reads it, [d] is lost, or the
   clock passes [until], a time of [Rig_clock]: whether
   it ended before [until]. Until [v] is committed, each round commits [d]'s
   work unless another holds [d]'s turn throughout the still interval, such
   as a submit blocked in its driver, whose earlier work runs without another
   call, so the turn frees and a later round commits. Each round then reads
   [d]'s still clock, the read that finds [v] included, and once the clock
   passed the still interval looks at [d]'s producers. Both come before the
   deadline's check, so a loop of short waits commits what it waits for and
   surfaces a producer's fault. A sleep or a spin lasts at most the time
   left, rounded up to whole ms, so the wait never answers before [until].
   Top level, so a wait that finds its value reached allocates nothing. *)
let rec wait_from d v until =
  let w = word d in
  if is_lost d then true
  else if w >= v then begin
    ignore (observe d w (Rig_clock.now ()) : int);
    true
  end
  else begin
    if committed d < v then ignore (commit_once d : bool);
    let still = observe d w (Rig_clock.now ()) in
    if still >= still_ms then look_at_producers d;
    let left = until - Rig_clock.now () in
    if left <= 0 then false
    else begin
      let ms = Int.min still_ms (((left - 1) / 1_000_000) + 1) in
      let l = d.live in
      (match l.completion with
      | Rig_edge.Host -> sleep d ~seen:w ~still_ms:ms
      | Store when l.own || still >= still_ms ->
          sleep d ~seen:w ~still_ms:ms
      | Store ->
          let held = Int.min until (Rig_clock.now () + held_ns) in
          if spin_held d v held < v then
            ignore (c_spin l.c v (Int.min (still_ms - still) ms)));
      wait_from d v until
    end
  end

(* How a wait blocks depends on who writes the word. A word the host writes
   ([Host]), or a word of its driver's own, changes only on an event the driver
   sees, so the wait sleeps in the driver from its first read. A word a queue
   writes is read with the domain lock held for [held_ns], then spun on with
   the lock released, and once the device's still clock passed [still_ms]
   the wait sleeps in the driver between reads. *)
let wait_value d v =
  let w = word d in
  if w < v && not (is_lost d) then ignore (wait_from d v max_int : bool);
  if is_lost d then raise_lost d

let wait d v =
  let s = submitted d in
  if v > s then invalid_argf "Rig: %d is beyond %s's last value %d" v d.name s;
  wait_value d v

(* Waits for [d]'s value [v] until [d] is lost or the clock passes [until]:
   whether it ended before [until]. A loss its sleep raises is judged by the
   caller. *)
let wait_until_lost d v until =
  try wait_from d v until with Lost (d', _) when d' == d -> true

(* Points

   A point's slot answers it from its line ([rig_point_done],
   [rig_point_lost]) whatever device the slot holds now. Only the device that
   owns a point ([owns]) is asked for it. *)

(* Raises [Lost] for the point [p] that a lost device did not reach: the
   device of [p]'s slot, or the earlier one whose lost range holds [p]. A lost
   point of an earlier device lies in a range: the free leaves one for every
   value it dropped. *)
let raise_point_lost p =
  let d = of_index (Point.index p) in
  if owns d p then raise_lost d
  else
    match c_range_device p with
    | Some d -> raise_lost d
    | None -> invalid_arg "Rig: an earlier device's lost point lies in no range"

(* Most points of a walk of stamps are 0, which no device lost, so it answers
   before any call to C. *)
let check p = if p <> 0 && c_lost p then raise_point_lost p

(* A lost device's point is done if its word reached it before the loss: its
   stop raises the word whatever ran. The word is read before the loss is, so a
   word the stop raised shows the loss. Before it blocks, it raises the loss of
   any point of the stamps [st] a lost device did not reach, so that it waits
   out no work ahead of a loss. *)
let wait_point_by st every p until =
  let d = of_index (Point.index p) in
  if not (owns d p) then begin
    check p;
    true
  end
  else
    let v = Point.value p in
    let w = word d in
    let ended =
      if w >= v || is_lost d then true
      else begin
        let q = c_stamps_lost st every in
        if q <> 0 then raise_point_lost q;
        wait_until_lost d v until
      end
    in
    if is_lost d then begin
      check p;
      true
    end
    else ended

(* Most points of a walk of stamps are 0, so it answers before any read. *)
let wait_point st every p =
  if p <> 0 then ignore (wait_point_by st every p max_int : bool)

(* The word is read before the loss is, as [wait_point] reads them. *)
let is_done p =
  p = 0
  ||
  let d = of_index (Point.index p) in
  if not (owns d p) then c_done p
  else
    let w = word d in
    if is_lost d then c_done p else w >= Point.value p

(* [wait_point]'s reads and commit without its wait: a done point answers
   before any commit, and a point not done raises [Lost] once its device is
   lost. *)
let reached_point p =
  if is_done p then true
  else
    let d = of_index (Point.index p) in
    if owns d p && committed d < Point.value p && not (is_lost d) then
      ignore (commit_once d : bool);
    if is_done p then true
    else (
      check p;
      false)

let settled p =
  let d = of_index (Point.index p) in
  (not (owns d p)) || orphaned d || word d >= Point.value p

(* Closing *)

(* Ends [d], waiting for a stop that another call runs or that a counted call
   holds back, and returning to OCaml every still interval. *)
let rec await_end d =
  if not (end_lost d) then begin
    ignore (c_await_stop d.live.c still_ms : bool);
    await_end d
  end

let close_one d =
  (match d.kind with
  | Driver _ when not (is_lost d) -> (
      try wait d (submitted d) with Lost (d', _) when d' == d -> ())
  | _ -> ());
  ignore (c_lose d.live.c "closed" ~counts:false ~fault:false);
  await_end d

(* Opening *)

(* The device [r] published, if any: [r]'s slot holds a device of [r]'s open,
   which may have stopped and given the slot to a later one. *)
let made r =
  let i = abs (Atomic.get r.index) in
  if i <> 0 && c_next i = i && (of_index i).opened = r.id then Ok (of_index i)
  else Error ""

(* Under the table's lock: ends [r]'s open with [result]. The name's slot
   changes last: until then it reads [Opening], so no other host of [r]'s
   machine opens, and ending [r] again after an exception ends it as once. *)
let end_open (r, result) =
  (match result with
  | Ok d ->
      (match r.machine with
      | Hosts m -> machines := Strings.add m d !machines
      | Here | On _ -> ());
      table := Names.add r.k (Open d) !table
  | Error _ ->
      c_give r.index;
      table := Names.remove r.k !table);
  Lock.broadcast table_lock

(* Under the table's lock: ends the opens an exception ended, as they stand: a
   device one published stays open under its name, and otherwise its name is
   free. An open counts itself after it marks itself ended, so the walk after a
   read of the count sees every open the count held. The count goes down by what
   it read only once those are ended, so that an exception before leaves them to
   the next call.

   In a forked child, the first call also ends the opens that the parent's other
   threads were running: no thread of the child runs them, so nothing else ends
   them. Each ends as it stood at the fork, whatever step it was at.

   One that had published no device, its opener perhaps still running, frees its
   name, its machine's and its slot. The handle its opener was making is the
   parent's, which no device of the child holds. The slot's word is the child's
   copy, which the parent's device does not write.

   One that had published its device gives it its name, and its machine's if it
   is a host. A driver's device is Orphaned, so an open of the name makes
   another, but on its machine, whose one host is lost. An io device is live in
   the child, as any it inherits.

   One that the forking thread runs goes on in the child, which keeps that
   thread, and is left to it. *)
let end_interrupted () =
  let n = Atomic.get interrupted and forks = c_forks () in
  if n > 0 || !forks_ended <> forks then begin
    let ended _ slot rs =
      match slot with
      | Opening r when r.ended || not (c_thread_here r.thread) -> r :: rs
      | Opening _ | Open _ -> rs
    in
    List.iter (fun r -> end_open (r, made r)) (Names.fold ended !table []);
    ignore (Atomic.fetch_and_add interrupted (-n));
    forks_ended := forks
  end

(* A machine has one host, open or opening. *)
let check_host r =
  match r.machine with
  | Hosts m ->
      (match Strings.find_opt m !machines with
      | Some h when h.name <> r.full && not (is_lost h) ->
          invalid_argf "Rig.%s: machine %s's host is %s" r.fn m h.name
      | _ -> ());
      Names.iter
        (fun _ slot ->
          match slot with
          | Opening { machine = Hosts m'; full; _ }
            when m' = m && full <> r.full ->
              invalid_argf "Rig.%s: machine %s's host is opening as %s" r.fn m
                full
          | Opening _ | Open _ -> ())
        !table
  | Here | On _ -> ()

(* A machine whose host is lost or closing opens nothing more, its host
   included: it has one for its life. *)
let host_down machine =
  let down h =
    if is_lost h then Some (printed h)
    else if h.closing > 0 then Some (strf "%s lost: closed" h.name)
    else None
  in
  match machine with
  | Here -> None
  | On h -> down h
  | Hosts m -> Option.bind (Strings.find_opt m !machines) down

(* A failed process opens nothing, not calling [make]. A lost device is [`Lost],
   for the open to end it. An open of a name another thread is opening is
   [`Wait]; one of a name that [r]'s own thread is opening, from its opener or a
   callback inside that open, would wait for good: it raises. *)
let rec find r =
  match (c_failed (), host_down r.machine, Names.find_opt r.k !table) with
  | Some why, _, _ | None, Some why, _ -> `Error why
  | None, None, Some (Opening o) when o.ended ->
      end_open (o, made o);
      find r
  | None, None, Some (Opening o) when o.thread = r.thread ->
      invalid_argf "Rig.%s: %s is opening on the calling thread" r.fn r.full
  | None, None, Some (Opening _) -> `Wait
  | None, None, Some (Open d) when not (is_lost d) ->
      if d.key <> r.key then
        invalid_argf "Rig.%s: %s is open as another driver's device" r.fn
          r.full;
      `Open d
  | None, None, Some (Open d) -> `Lost d
  | None, None, None -> `Make

(* Under the table's lock: the device open under [r]'s name, or the slot
   claimed for [r], or [None] while another thread opens the name. *)
let claim r =
  end_interrupted ();
  check_host r;
  match find r with
  | `Wait -> None
  | `Make ->
      r.opening <- true;
      table := Names.add r.k (Opening r) !table;
      Some `Make
  | (`Open _ | `Lost _ | `Error _) as found -> Some found

(* [claim] of [r], after ending a lost device that holds its name. The end calls
   the driver and takes the table's lock, so it runs holding none. *)
let rec claimed r =
  match Lock.await table_lock claim r with
  | `Lost d when end_lost d -> claimed r
  | `Lost _ -> `Error (strf "%s is lost and its stop has not answered" r.full)
  | (`Open _ | `Error _ | `Make) as found -> found

(* Opens the device [name] on [machine] with [make], which builds it from its
   index and full name, once no open of that name runs. From the moment the
   slot may read [Opening], an exception, such as one a signal handler raises
   at an allocation, ends the open as it stands: a device it published stays
   open under the name, and otherwise the name is free. [make] ends what it
   made and did not publish. *)
let open_named ~fn ~machine ~name ~key make =
  check_held fn;
  let m = machine_name machine in
  let full = match m with None -> name | Some m -> name ^ "@" ^ m in
  let r =
    {
      fn;
      machine;
      k = (m, name);
      full;
      key;
      thread = c_thread ();
      opening = false;
      index = Atomic.make 0;
      ended = false;
      id = -1;
    }
  in
  let finish result =
    Lock.protect table_lock end_open (r, result);
    result
  in
  match
    match claimed r with
    | `Open d -> Ok d
    | `Error e -> Error e
    | `Make ->
        let index =
          match c_take r.index with
          | 0 ->
              (* Every slot is held: a collection may return the last
                 memory of stopped devices, whose drains then free their
                 slots. *)
              Gc.full_major ();
              !drain_all ();
              c_take r.index
          | i -> i
        in
        if index = 0 then
          finish
            (Error
               (strf "%s: %d devices hold every device slot" full
                  Point.max_index))
        else begin
          (* Taken after the slot, so that a slot's later device has a larger
             id: one that took an id before waiting for the slot would not. *)
          r.id <- Atomic.fetch_and_add opens 1;
          finish (make ~index ~slot:r.index ~opened:r.id ~name:full)
        end
  with
  | result -> result
  | exception e when r.opening ->
      (* Marks [r] ended, then counts it, for the next open or close to end,
         with no call to an OCaml function, where a second exception may
         arise. The table's lock is not taken: a waiter reads [ended] when it
         wakes, at least every 200 ms. *)
      r.ended <- true;
      ignore (Atomic.fetch_and_add interrupted 1);
      Lock.broadcast table_lock;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* Publishes the C record of [d], which is in the tables: spreads, failures and
   the fork handler walk it for good. A device lost at birth by a failure of the
   process owes its stop, which its close runs. *)
let publish d slot = c_publish d.live.c slot

(* The device of the driver's handle [h], in the tables and not published.
   Every fact is read before the C record is published: a fault reading one
   leaves nothing made. *)
let driver_device (type a) (module D : Rig_edge.Driver with type t = a)
    (h : a) ~index ~opened ~name ~machine ~software =
  let m : (a, D.region, D.image) dm = (module D) in
  let rid : D.region Type.Id.t = Type.Id.make () in
  let f = D.facts h in
  Option.iter
    (fun n ->
      if n < 1 then
        invalid_argf "Rig.open_: %s's hang bound is %d ms, expected at least 1"
          name n)
    f.hang_ms;
  if f.alignment < 1 || f.alignment land (f.alignment - 1) <> 0 then
    invalid_argf
      "Rig.open_: %s's regions start on multiples of %d, expected a power of \
       two"
      name f.alignment;
  let rec granules last unit = function
    | [] -> true
    | (from, g) :: gs ->
        from > last && g >= unit && g land (g - 1) = 0 && granules from g gs
  in
  (match f.granules with
  | (0, _) :: _ when granules (-1) word_bytes f.granules -> ()
  | gs ->
      let pair (from, g) = Printf.sprintf "(%d, %d)" from g in
      invalid_argf
        "Rig.open_: %s takes memory in units [%s], expected units from 0, \
         each a power of two of at least %d bytes and none below the one \
         before"
        name
        (String.concat "; " (List.map pair gs))
        word_bytes);
  Option.iter
    (fun n ->
      if n < 1 then
        invalid_argf
          "Rig.open_: %s's last-level cache is %d bytes, expected at least 1"
          name n)
    f.cache_bytes;
  Option.iter
    (fun n ->
      if n < 1 then
        invalid_argf "Rig.open_: %s has %d compute units, expected at least 1"
          name n)
    f.compute_units;
  List.iter
    (fun (counter, n) ->
      if n < 1 then
        invalid_argf "Rig.open_: %s's counter %s has %d values, expected at \
                      least 1"
          name counter n)
    f.counters;
  (match (f.counters, c_edge_measures f.edge) with
  | [], true ->
      invalid_argf "Rig.open_: %s's driver gives measures but lists no counters"
        name
  | _ :: _, false ->
      invalid_argf "Rig.open_: %s lists counters but its driver gives no \
                    measures"
        name
  | [], false | _ :: _, true -> ());
  let queues = Array.of_list f.queues in
  Option.iter
    (fun i ->
      if i < 0 || i >= Array.length queues
         || not (List.mem Rig_edge.Copy queues.(i).runs)
      then
        invalid_argf
          "Rig.open_: %s's copy engine is queue %d, which runs no copies" name
          i)
    f.copy_engine;
  let word =
    match (D.locate f.word).host with
    | Some at -> at
    | None -> invalid_argf "Rig.open_: %s's word has no host address" name
  in
  (* A word other than the one [make] was given is the driver's own. *)
  let own = word <> Nativeint.to_int (c_slot_word index) in
  (* A bus address names a PCI function of this machine: another machine's
     is none of this one's. *)
  let bus = match machine with Here -> f.bus | Hosts _ | On _ -> None in
  let c = c_new index name f.may_block f.edge opened in
  if own then c_set_own c word;
  let d =
    make_device ~index ~name ~machine
      ~kind:(Driver { m; h; rid })
      ~c ~arch:f.arch ~bus ~queues ~copy_engine:f.copy_engine
      ~completion:f.completion
      ~waits:f.waits ~hang_ms:f.hang_ms ~maps_host:f.maps_host
      ~alignment:f.alignment ~granules:f.granules ~cache_bytes:f.cache_bytes
      ~compute_units:f.compute_units ~host_addresses:f.host_addresses
      ~mapped_memory:f.mapped ~word ~own
      ~word_region:(Some (Region { m; h; rid; r = Some f.word; mapped = Never }))
      ~key:(Type.Id.uid D.key) ~software
      ~fault:[%extension_constructor D.Fault]
      ~capability:(Some f.capability) ~counters:f.counters ~budget:f.budget
      ~opened
  in
  register d;
  d

let open_driver (type a) ?(software = false)
    (module D : Rig_edge.Driver with type t = a) ~machine ~name make =
  let fn = if software then "software" else "open_" in
  open_named ~fn ~machine ~name ~key:(Type.Id.uid D.key)
  @@ fun ~index ~slot ~opened ~name:full ->
  (* Stops the handle once, marking it first: made before the handle, so that
     no allocation comes between the handle's return and a handler's stop
     but the fault's own, which a second handler covers. *)
  let stopped = ref false in
  let stop_once h fault =
    if not !stopped then begin
      stopped := true;
      match D.stop h ~fault with () -> () | exception D.Fault _ -> ()
    end
  in
  masked @@ fun () ->
  match make ~word:(c_slot_word index) with
  | Error e -> Error e
  | Ok h -> (
      (* Until the device is published, a failure stops the handle: a fault is
         a loss, and any other exception, such as facts that break the
         contract, is raised again. An exception that lands again in a handler
         before its stop began stops the handle there, with nothing allocated
         first. *)
      match
        driver_device (module D) h ~index ~opened ~name:full ~machine
          ~software
      with
      | d ->
          publish d slot;
          Ok d
      | exception D.Fault why ->
          (match stop_once h (Some why) with
          | () -> ()
          | exception e ->
              stop_once h None;
              reraise e);
          Error (strf "%s: %s" full why)
      | exception e ->
          (* [reraise] keeps the backtrace only where the stop raised
             nothing: keeping it always would allocate before the stop. *)
          stop_once h None;
          reraise e)

(* The key every io device shares: an io device holds no library of its own,
   so an io open of a name answers the io device open under it, and only a
   driver's device refuses it. *)
let io_key = Type.Id.uid (Type.Id.make () : unit Type.Id.t)

let open_io ~machine name =
  open_named ~fn:"open_io" ~machine ~name ~key:io_key
  @@ fun ~index ~slot ~opened ~name:full ->
  masked @@ fun () ->
  let c = c_io_new index full opened in
  let d =
    make_device ~index ~name:full ~machine ~kind:Io ~c ~arch:""
      ~bus:None ~queues:[||] ~copy_engine:None ~completion:Rig_edge.Host
      ~waits:no_waits ~hang_ms:None ~maps_host:false ~alignment:1
      ~granules:[ (0, word_bytes) ] ~cache_bytes:None ~compute_units:None
      ~host_addresses:false ~mapped_memory:false ~word:0 ~own:false
      ~word_region:None
      ~key:io_key ~software:false ~fault:[%extension_constructor No_fault]
      ~capability:None ~counters:[] ~budget:max_int ~opened
  in
  register d;
  publish d slot;
  Ok d

(* Closing *)

(* The open devices of machine [m] but [h]. Holds the table's lock. *)
let devices_of m h =
  Names.fold
    (fun (m', _) slot acc ->
      match slot with Open d when m' = Some m && d != h -> d :: acc | _ -> acc)
    !table []

(* Whether an open on machine [m] is in flight. Raises [Invalid_argument]
   for one the calling thread runs: a close of [m]'s host from its opener
   or from a callback inside it would wait for good. An open an exception
   ended is no longer run by its thread, which may close [m]'s host before
   that open's slot is ended. *)
let opening_on m =
  let self = c_thread () in
  Names.fold
    (fun (m', _) slot acc ->
      match slot with
      | Opening r when m' = Some m ->
          if r.thread = self && not r.ended then
            invalid_argf "Rig.close: %s is opening on the calling thread"
              r.full;
          true
      | Opening _ | Open _ -> acc)
    !table false

(* Under the table's lock: [m]'s devices other than its host [d] once no
   open is in flight on [m], ending those an exception ended, or [None]. *)
let opens_ended ((d : device), m) =
  end_interrupted ();
  if opening_on m then None else Some (devices_of m d)

(* Marks the host [d] of machine [m] closing, waits for the opens in flight
   on [m], and is [m]'s other devices. An exception before it returns, such
   as [Sys.Break] in a wait, takes the close back by its handler's first
   step, an atomic one: a call there could take a second exception first.
   Another close of [d] under way keeps its own. *)
let start_close (d : device) m =
  match
    ignore (Atomic.Loc.fetch_and_add [%atomic.loc d.closing] 1);
    Lock.await table_lock opens_ended (d, m)
  with
  | devices -> devices
  | exception e ->
      ignore (Atomic.Loc.fetch_and_add [%atomic.loc d.closing] (-1));
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let open_timeouts () = Lock.timeouts table_lock

(* A close inside a counted call or a claimed stop of its thread, such as
   from a signal's handler in a wait, from [stores]'s function or from a
   finaliser in a stop, would wait for that call or stop to end, which comes
   only after the close returns: it refuses instead, whatever [d], since the
   thread's counts do not say whose they are. A host's close from an open on
   its machine, on the same thread, would wait for that open. *)
let check_close d =
  check_held "close";
  if c_in_driver_call () then
    invalid_arg
      "Rig.close: called inside a driver call, which the close would wait \
       for; Rig.lose ends a device from there";
  if is_host d then invalid_arg "Rig.close: the host is never closed";
  match d.machine with
  | Hosts m -> ignore (Lock.protect table_lock opening_on m : bool)
  | Here | On _ -> ()

(* A machine's devices end before its host, so [host_of] of an open device is
   never closed: the machine stops taking opens, the opens in flight finish,
   then its devices close. *)
let close (d : device) =
  match d.machine with
  | Here | On _ -> close_one d
  | Hosts m -> (
      let devices = start_close d m in
      match
        List.iter close_one devices;
        close_one d
      with
      | () -> ignore (Atomic.Loc.fetch_and_add [%atomic.loc d.closing] (-1))
      | exception e ->
          ignore (Atomic.Loc.fetch_and_add [%atomic.loc d.closing] (-1));
          Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ()))

(* Reach *)

let peer d d' =
  match (d.kind, d'.kind) with
  | Driver { m; h; _ }, Driver { m = m'; h = h'; _ } -> (
      let module D = (val m) in
      let module D' = (val m') in
      match Type.Id.provably_equal D.key D'.key with
      | Some Type.Equal -> D.peer h h'
      | None -> false)
  | _ -> false

let reaches d d' =
  d == d'
  || same_machine d d'
     &&
     match (d.kind, d'.kind) with
     | Io, _ | _, Io -> false
     | Host, Host -> false
     | Host, Driver _ -> d'.host_addresses
     | Driver _, Host -> d.maps_host
     | Driver _, Driver _ -> (d'.software && d.maps_host) || peer d d'
