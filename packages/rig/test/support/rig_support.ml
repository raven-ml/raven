(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type polled

external polled_new : int -> bool -> int -> polled = "rig_test_polled_new"
external polled_edge : polled -> nativeint = "rig_test_polled_edge"
external polled_grows : polled -> int -> unit = "rig_test_polled_grows"
external polled_untimed : polled -> unit = "rig_test_polled_untimed"
external polled_counts : polled -> int -> unit = "rig_test_polled_counts"
external polled_untrimmed : polled -> unit = "rig_test_polled_untrimmed"

external polled_limit_rows : polled -> int -> unit
  = "rig_test_polled_limit_rows"
external polled_grow : polled -> bool -> bool = "rig_test_polled_grow"
external polled_fail : polled -> unit = "rig_test_polled_fail"
external polled_fail_commit : polled -> unit = "rig_test_polled_fail_commit"
external polled_fail_settle : polled -> unit = "rig_test_polled_fail_settle"
external polled_run : polled -> int = "rig_test_polled_run"
external polled_drive : polled -> int = "rig_test_polled_drive"
external polled_start : polled -> unit = "rig_test_polled_start"
external polled_queued : polled -> int = "rig_test_polled_queued"
external polled_submits : polled -> int = "rig_test_polled_submits"
external polled_stopping : polled -> unit = "rig_test_polled_stopping"
[@@noalloc]
external polled_stops : polled -> int = "rig_test_polled_stops" [@@noalloc]
external polled_trims : polled -> int = "rig_test_polled_trims" [@@noalloc]
external polled_blocked : polled -> int = "rig_test_polled_blocked"
external polled_step : polled -> int = "rig_test_polled_step" [@@noalloc]
external polled_steps : polled -> int = "rig_test_polled_steps"

external polled_fail_at : polled -> int -> int -> string -> unit
  = "rig_test_polled_fail_at"

external polled_last_times : polled -> int = "rig_test_polled_last_times"
external polled_last_waits : polled -> int array
  = "rig_test_polled_last_waits"

external polled_room_waits : polled -> int = "rig_test_polled_room_waits"

external polled_layout : polled -> int array = "rig_test_polled_layout"

external polled_copies :
  polled -> (int * bool * int * int * int * int * bool * int) array
  = "rig_test_polled_copies"

external polled_kernel : string -> nativeint = "rig_test_polled_kernel"

external polled_launches : polled -> string array
  = "rig_test_polled_launches"

external rig_local : unit -> int * int * int = "rig_test_rig_local"
external polled_word_at : polled -> int = "rig_test_polled_word_at"
external polled_word : polled -> int = "rig_test_polled_word"
external polled_stop : polled -> unit = "rig_test_polled_stop"
external polled_set_word : polled -> int -> unit = "rig_test_polled_set_word"
external polled_free_word : polled -> int = "rig_test_polled_free_word"

external polled_mapped : polled -> int -> int -> unit
  = "rig_test_polled_mapped"

external polled_unmapped : polled -> int -> int -> unit
  = "rig_test_polled_unmapped"

external polled_gate_room : polled -> bool -> unit = "rig_test_polled_gate_room"
external polled_room_waiters : polled -> int = "rig_test_polled_room_waiters"
external polled_gate_settle : polled -> bool -> unit
  = "rig_test_polled_gate_settle"

external polled_settle_waiters : polled -> int
  = "rig_test_polled_settle_waiters"
external polled_broke : int -> unit = "rig_test_polled_broke"
external polled_broken : unit -> int array = "rig_test_polled_broken"
external polled_bind : polled -> nativeint -> int -> bool -> unit
  = "rig_test_polled_bind"
external host_alloc : int -> int = "rig_test_alloc"
external host_free : int -> int -> unit = "rig_test_free"
external noop : unit -> nativeint = "rig_test_noop"
external bump : unit -> nativeint = "rig_test_bump"
external waiting : unit -> nativeint = "rig_test_waiting"
external poke : unit -> nativeint = "rig_test_poke"
external far : unit -> nativeint = "rig_test_far"
external carry : unit -> nativeint = "rig_test_carry"
external countdown : unit -> nativeint = "rig_test_countdown"
external ready : unit -> nativeint = "rig_test_ready"
external interrupt : unit -> unit = "rig_test_interrupt" [@@noalloc]

external interrupt_after_ms : int -> unit = "rig_test_interrupt_after"
external interrupt_join : unit -> unit = "rig_test_interrupt_join"
external park : unit -> unit = "rig_test_park"
external parked : unit -> bool = "rig_test_parked"
external unpark : unit -> unit = "rig_test_unpark"
external sees_waits : unit -> bool = "rig_test_sees_waits"
external interrupter_start : int -> bool -> unit
  = "rig_test_interrupter_start"
external interrupter_stop : unit -> bool = "rig_test_interrupter_stop"
external thread_self : unit -> int = "rig_test_thread_self"
external waits_for_lock : int -> bool = "rig_test_waits_for_lock"
external waits_in_condition : int -> bool = "rig_test_waits_in_condition"
external set_address_space : int -> int = "rig_test_set_address_space"

external shares : ('a, 'b, 'c) Bigarray.Array1.t -> int = "rig_test_shares"
[@@noalloc]

external heap_bytes : unit -> int = "rig_test_heap_bytes"
external gcc_asan : unit -> bool = "rig_test_gcc_asan" [@@noalloc]
external load : int -> int = "rig_test_load"
external store : int -> int -> unit = "rig_test_store"

external load64 :
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t ->
  int ->
  int64 = "rig_test_load64"
external move : dst:int -> src:int -> int -> unit = "rig_test_move"

let noop = noop ()
let bump = bump ()
let waiting = waiting ()
let poke = poke ()
let far = far ()
let carry = carry ()
let countdown = countdown ()
let ready = ready ()

let zero =
  {
    Rig.Submission.groups = (0, 0, 0);
    threads = (0, 0, 0);
    shared = 0;
    params = Bytes.empty;
  }

let zeros n = Array.make n zero

(* The counted calls the calling thread is inside ([rig_counted] in
   [rig.h]). *)
external counted : unit -> int = "caml_rig_counted"

module Driver = struct
  (* Locks

     A device's lock counts among the locks its thread holds, as a driver's
     must (Rig_edge's drivers section), so rig refuses a callback's call
     inside it. No section takes a second lock. *)

  external reraise : exn -> 'a = "%reraise"

  (* [Mutex]'s own primitives: in bytecode an application of [Mutex.lock] or
     [Mutex.unlock] polls before it takes or gives. *)
  external lock : Mutex.t -> unit = "caml_ml_mutex_lock"
  external unlock : Mutex.t -> unit = "caml_ml_mutex_unlock"

  (* [protect m f] is [f ()] with [m] taken, counted from before the take, so
     that a signal handler that runs inside a contended take sees it held. An
     exception that ends the take gives the count back, having taken nothing:
     one a handler raised, or the error-checking mutex's [Sys_error] for a take
     by the thread that holds [m], which only a call that skipped its check
     makes and which raises [Invalid_argument]. However [f] ends, [m] goes back,
     then its count, with nothing before or between that polls: in bytecode the
     end of a [match] polls, inside its handler, and [taken] tells the handler
     whether the take returned. *)
  let protect m f =
    let taken = ref false in
    Rig_edge_primitive.hold ();
    match
      lock m;
      taken := true;
      f ()
    with
    | x ->
        unlock m;
        Rig_edge_primitive.unhold ();
        x
    | exception e when !taken ->
        unlock m;
        Rig_edge_primitive.unhold ();
        reraise e
    | exception e -> (
        Rig_edge_primitive.unhold ();
        match e with
        | Sys_error why when String.starts_with ~prefix:"Mutex.lock:" why ->
            invalid_arg
              "Polled: a lock taken again by the thread that holds it, from a \
               signal handler, finaliser or Gc.Memprof callback"
        | e -> reraise e)

  let rec push a x =
    let l = Atomic.get a in
    if not (Atomic.compare_and_set a l (x :: l)) then push a x

  type t = {
    c : polled;
    arch : string;
    mutable word_at : int;  (** The word's host address. *)
    copies : bool;
    host_visible : bool;
    makes_mapped : bool;
    addresses : bool;
    transport : bool;
    peers : bool;
    maps_host : bool;
    alignment : int;
    granules : (int * int) list;
    cache_bytes : int option;
    compute_units : int option;
    counters : (string * int) list;
    budget : int;
    limits : Rig_edge.memory -> int;
    may_block : bool;
    stores : bool;
    waits : bool;
    hang_ms : int option;
    answer : [ `Stopped | `Unknown ];
    capability : Rig_edge.capability;
    bus : string option;
    lock : Mutex.t;
    opened : Condition.t;
    mutable calls : string list;
    mutable sleeps : int;
    frees : (int * int) list Atomic.t;
    mutable allocs : (Rig_edge.memory * int * bool) list;
    mutable maps : (int * int) list;
    never_maps : bool Atomic.t;
    mutable held : (Rig_edge.memory * int) list;
    mutable mapped : int list;
    mutable images : int;  (** The images it holds loaded. *)
    failure : string Atomic.t;
    mutable fault : string option;
    mutable interrupt_next : bool;
    broken_sleeps : int Atomic.t;
    mutable stalls : int;
    mutable gated : bool;
    mutable sleepers : int;
    mutable frees_gated : bool;
    mutable freers : int;
    mutable locates_gated : bool;
    mutable locaters : int;
    mutable stop_fault : string option;  (** What its stop was given. *)
    before : (string * (unit -> unit)) list Atomic.t;
        (** Functions to run at the next call of each name. *)
  }

  (* A region the driver allocated has a kind; a mapping has none, and names
     the device that made it; the word has neither. *)
  type region = {
    at : int;
    kind : Rig_edge.memory option;
    bytes : int;
    visible : bool;
    addressed : bool;
    mapper : t option;
  }

  (* An image's code is in a region of the device, or, loaded by the driver,
     nowhere: its functions are the host's. *)
  type image = { code : region option; owner : t }

  exception Fault of string

  let note d call = protect d.lock (fun () -> d.calls <- call :: d.calls)
  let log d = protect d.lock (fun () -> List.rev d.calls)
  let sleeps d = protect d.lock (fun () -> d.sleeps)
  let key : t Type.Id.t = Type.Id.make ()

  (* Counts a fallible call: the call [fail_at] fails raises, and the one it
     refuses answers [true]. [d]'s lock is not held. *)
  let countdown d =
    match polled_step d.c with
    | 2 -> raise (Fault (Atomic.get d.failure))
    | s -> s = 1

  (* A counted call or a fact: a faulted device's raises its fault. *)
  let step d =
    match protect d.lock (fun () -> d.fault) with
    | Some why -> raise (Fault why)
    | None -> countdown d

  let capability_key : unit Type.Id.t = Type.Id.make ()
  let entry_scratch = 1 lsl 16

  (* Its queues run C calls and, with copies, copies; its compute queue also
     runs launches and words. The facts are one call, which goes on whether or
     not it refuses. *)
  let facts d =
    ignore (step d : bool);
    let runs = Rig_edge.(if d.copies then [ C_call; Copy ] else [ C_call ]) in
    let compute =
      { Rig_edge.name = "COMPUTE:0"; runs = Launch :: Words :: runs }
    in
    {
      Rig_edge.arch = d.arch;
      budget = d.budget;
      queues =
        (if d.copies then [ compute; { name = "COPY:0"; runs } ]
         else [ compute ]);
      copy_engine = (if d.copies then Some 1 else None);
      completion = (if d.stores then Store else Host);
      waits = d.waits;
      may_block = d.may_block;
      hang_ms = d.hang_ms;
      maps_host = d.maps_host;
      host_addresses = d.host_visible && not d.transport;
      mapped = d.makes_mapped;
      alignment = d.alignment;
      granules = d.granules;
      cache_bytes = d.cache_bytes;
      compute_units = d.compute_units;
      counters = d.counters;
      capability = d.capability;
      word =
        {
          at = d.word_at;
          kind = None;
          bytes = 8;
          visible = true;
          addressed = true;
          mapper = None;
        };
      bus = d.bus;
      edge = polled_edge d.c;
    }

  (* Runs the functions {!before} set for [call], taking no lock. *)
  let rec run_before d call =
    let all = Atomic.get d.before in
    match List.partition (fun (c, _) -> c = call) all with
    | [], _ -> ()
    | mine, rest ->
        if Atomic.compare_and_set d.before all rest then
          List.iter (fun (_, f) -> f ()) mine
        else run_before d call

  let counted d call =
    note d call;
    run_before d call;
    step d

  let holding d kind =
    List.fold_left (fun n (k, b) -> if k = kind then n + b else n) 0 d.held

  let alloc d kind n =
    let refused = counted d "alloc" in
    let fits =
      protect d.lock (fun () ->
          let fits = (not refused) && holding d kind + n <= d.limits kind in
          d.allocs <- (kind, n, fits) :: d.allocs;
          if fits then d.held <- (kind, n) :: d.held;
          fits)
    in
    if not fits then None
    else
      let at = host_alloc n in
      let visible = d.host_visible || kind <> Device in
      let addressed = d.addresses || kind <> Device in
      Some
        { at; kind = Some kind; bytes = n; visible; addressed; mapper = None }

  let rec remove x = function
    | [] -> []
    | y :: l -> if y = x then l else y :: remove x l

  (* What rig must not do, in [rig_support_stubs.c]'s order of [BROKE_*]. *)
  let broken =
    [|
      "Polled: a freed word was read";
      "Polled: a word was freed twice";
      "Polled: a wait read a mapping rig gave back";
      "Polled: rig freed a word in its array";
      "Polled: a time record went to a value before the one it timed settled";
    |]

  let broke what =
    polled_broke what;
    failwith broken.(what)

  let violations () =
    Array.to_list (Array.map (fun w -> broken.(w)) (polled_broken ()))

  let is_word r = r.kind = None && r.mapper = None

  (* rig frees only a word outside its array, which is the driver's own,
     once. *)
  let free_word d r =
    note d "free";
    let w = polled_word d.c in
    push d.frees (r.at, w);
    (match polled_free_word d.c with -1 -> () | what -> broke what);
    run_before d "free"

  (* A free waits at the free gate while it is shut. A mapping's is logged as
     ["unmap"]. *)
  let free_region d r =
    protect d.lock (fun () ->
        if d.frees_gated then begin
          d.freers <- d.freers + 1;
          while d.frees_gated do
            Condition.wait d.opened d.lock
          done;
          d.freers <- d.freers - 1
        end);
    let call = if r.kind = None then "unmap" else "free" in
    note d call;
    run_before d call;
    let w = polled_word d.c in
    push d.frees (r.at, w);
    protect d.lock (fun () ->
        match r.kind with
        | Some k -> d.held <- remove (k, r.bytes) d.held
        | None -> d.mapped <- remove r.bytes d.mapped);
    if r.kind <> None then host_free r.at r.bytes
    else polled_unmapped d.c r.at r.bytes

  (* A faulted device's free gives the region back, then raises. *)
  let free d r =
    if is_word r then free_word d r else free_region d r;
    match protect d.lock (fun () -> d.fault) with
    | Some why -> raise (Fault why)
    | None -> ()

  (* Its memory where its [Device] memory is bounded: its budget, as a
     driver's capacity starts the budget, and what its regions leave of it. *)
  let capacity d =
    ignore (counted d "capacity" : bool);
    if d.limits Device = max_int then None
    else
      Some
        {
          Rig_edge.total = d.budget;
          free = d.budget - protect d.lock (fun () -> holding d Device);
        }

  (* A locate of a mapping waits at its mapper's locate gate while it is
     shut. *)
  let locate r =
    Option.iter
      (fun d ->
        protect d.lock (fun () ->
            if d.locates_gated then begin
              d.locaters <- d.locaters + 1;
              while d.locates_gated do
                Condition.wait d.opened d.lock
              done;
              d.locaters <- d.locaters - 1
            end))
      r.mapper;
    {
      Rig_edge.address = (if r.addressed then Some r.at else None);
      host = (if r.visible then Some r.at else None);
      handle = Nativeint.of_int r.at;
    }

  let peer d _ = d.peers

  let mapping d m =
    protect d.lock (fun () -> d.mapped <- m.bytes :: d.mapped);
    polled_mapped d.c m.at m.bytes;
    Rig_edge.Maps m

  (* A refused map has no room, as on a device short of memory, unless the
     device never maps ([never_map]). *)
  let refused d : _ Rig_edge.mapping =
    if Atomic.get d.never_maps then Never else No_room

  let map_peer d _ r =
    let refusing = counted d "map_peer" in
    if not d.peers then Rig_edge.Never
    else if refusing || Atomic.get d.never_maps then refused d
    else mapping d { r with kind = None; mapper = Some d }

  let map_host d p n =
    if counted d "map_host" || Atomic.get d.never_maps then refused d
    else begin
      protect d.lock (fun () -> d.maps <- (p, n) :: d.maps);
      mapping d
        {
          at = p;
          kind = None;
          bytes = n;
          visible = true;
          addressed = true;
          mapper = Some d;
        }
    end

  (* Its windows are host memory, which needs no flush. *)
  let flush d =
    note d "flush";
    run_before d "flush"

  (* Its memory reaches a function at its own addresses. *)
  let dma d r ~fn:_ =
    if counted d "dma" then Error "Polled: dma refused"
    else Ok (Rig_edge.Bus [ (r.at, r.bytes) ])

  let image d b =
    if counted d "image" then Error "refused"
    else
      match String.split_on_char ':' b with
      | [ "code"; n ] ->
          let n = int_of_string n in
          Ok
            (Rig_edge.Place
               ( n,
                 fun r ->
                   run_before d "place";
                   let code = String.make n 'c' in
                   protect d.lock (fun () -> d.images <- d.images + 1);
                   ({ code = Some r; owner = d }, code) ))
      | [ "functions" ] ->
          let i = { code = None; owner = d } in
          protect d.lock (fun () -> d.images <- d.images + 1);
          Ok (Rig_edge.Loaded i)
      | _ -> Error "not a polled binary"

  (* Its functions are Polled's host functions of that name. *)
  let entry i f =
    let launch = polled_kernel f in
    if counted i.owner "entry" then Rig_edge.No_memory entry_scratch
    else if f = "vast" then Refused "it needs more than 1 TiB"
    else if launch = 0n then Absent
    else
      let code = match i.code with Some r -> r.at | None -> 0 in
      let params =
        match f with "fill" -> Some 16 | "copy" -> Some 24 | _ -> None
      in
      Entry { code; launch; params; threads = Some 1024 }

  let prepare _ _ ~still_ms:_ = true

  let unload d _ =
    protect d.lock (fun () -> d.images <- d.images - 1);
    ignore (counted d "unload" : bool)

  let grow d =
    let refused = counted d "grow" in
    if polled_grow d.c refused then Rig_edge.Grown else Short 4096

  let retire d = ignore (counted d "retire" : bool)

  (* What a sleep does once its gate opens. *)
  (* Blocks at [d]'s gate while it is shut. [d]'s lock is held. *)
  let at_gate d =
    if d.gated then begin
      d.sleepers <- d.sleepers + 1;
      while d.gated do
        Condition.wait d.opened d.lock
      done;
      d.sleepers <- d.sleepers - 1
    end

  let next d =
    at_gate d;
    match d.fault with
    | Some why -> `Fault why
    | None when d.stalls > 0 ->
        d.stalls <- d.stalls - 1;
        `Stall
    | None when polled_step d.c = 2 -> `Fault (Atomic.get d.failure)
    | None when d.interrupt_next ->
        d.interrupt_next <- false;
        `Interrupt
    | None -> `Run

  (* Consecutive sleeps are one entry of the log: two domains' waits sleep
     without bound, and a device the program keeps would hold every one.
     With no function set by {!before}, a sleep counts and steps under one
     lock, as bench rows time rig's waits through it. *)
  let sleep d ~seen ~still_ms =
    let step =
      protect d.lock (fun () ->
          d.sleeps <- d.sleeps + 1;
          (match d.calls with
          | "sleep" :: _ -> ()
          | calls -> d.calls <- "sleep" :: calls);
          if Atomic.get d.before == [] then next d else `Hooked)
    in
    let step =
      match step with
      | `Hooked ->
          run_before d "sleep";
          protect d.lock (fun () -> next d)
      | (`Fault _ | `Interrupt | `Stall | `Run) as step -> step
    in
    match step with
    | `Fault why -> raise (Fault why)
    | `Interrupt -> (
        (* The signal comes inside the sleep's wait, whose nap runs its
           handler, as a Ctrl-C does in a driver's wait. *)
        Rig_edge_primitive.unblock ();
        match
          interrupt ();
          Thread.delay 0.
        with
        | () -> Rig_edge_primitive.block ()
        | exception e ->
            Rig_edge_primitive.block ();
            Atomic.incr d.broken_sleeps;
            raise e)
    | `Stall -> Thread.delay (float still_ms /. 1000.)
    | `Run ->
        if polled_drive d.c < 0 && polled_word d.c = seen then
          failwith "Polled: nothing committed"

  let stop d ~fault =
    polled_stopping d.c;
    note d "stop";
    run_before d "stop";
    protect d.lock (fun () -> d.stop_fault <- fault);
    protect d.lock (fun () -> at_gate d);
    if d.answer = `Stopped then polled_stop d.c
end

module Polled = struct
  include Driver

  let make ?(capacity = 1024) ?grows ?(trim = true) ?(copies = true)
      ?(host_visible = true) ?(mapped = true) ?(addresses = true)
      ?(transport = false) ?(peers = true) ?(maps_host = true)
      ?(alignment = 4096) ?(granules = [ (0, 4) ]) ?cache_bytes ?compute_units
      ?(counters = []) ?(budget = 1 lsl 30) ?(memory = max_int)
      ?(window = max_int) ?(may_block = false) ?(completion = `Host)
      ?(waits = false) ?(answer = `Stopped) ?(runs = `When_slept) ?(lag = 1)
      ?(timed = true) ?hang_ms
      ?(capability = Rig_edge.Capability (capability_key, ())) ?bus
      ?(arch = "polled") () =
    if lag < 1 then invalid_arg "Polled.make: lag is below 1";
    let limits = function
      | Rig_edge.Device -> memory
      | Mapped -> window
      | Pinned -> max_int
    in
    let c = polled_new capacity may_block lag in
    let d =
      {
        c;
        arch;
        word_at = polled_word_at c;
        copies;
        host_visible;
        makes_mapped = mapped;
        addresses;
        transport;
        peers;
        maps_host;
        alignment;
        granules;
        cache_bytes;
        compute_units;
        counters;
        budget;
        limits;
        may_block;
        stores = completion = `Store;
        waits;
        hang_ms;
        answer;
        capability;
        bus;
        lock = Mutex.create ();
        opened = Condition.create ();
        calls = [];
        sleeps = 0;
        frees = Atomic.make [];
        allocs = [];
        maps = [];
        never_maps = Atomic.make false;
        held = [];
        mapped = [];
        images = 0;
        failure = Atomic.make "";
        fault = None;
        interrupt_next = false;
        broken_sleeps = Atomic.make 0;
        stalls = 0;
        gated = false;
        sleepers = 0;
        frees_gated = false;
        freers = 0;
        locates_gated = false;
        locaters = 0;
        stop_fault = None;
        before = Atomic.make [];
      }
    in
    if runs = `Itself then polled_start d.c;
    Option.iter (polled_grows d.c) grows;
    if not trim then polled_untrimmed d.c;
    if not timed then polled_untimed d.c;
    polled_counts d.c (List.fold_left (fun a (_, n) -> a + n) 0 counters);
    d

  let bind ?(start = 0) d ~word =
    polled_bind d.c word start d.transport;
    d.word_at <- polled_word_at d.c;
    d

  let opener ?start name d =
    {
      Rig_edge.name;
      driver = (module Driver : Rig_edge.Driver with type t = t);
      make = (fun ~word -> Ok (bind ?start d ~word));
    }

  let open_ ?capacity ?grows ?trim ?copies ?host_visible ?mapped ?addresses
      ?transport ?peers ?maps_host ?alignment ?granules ?cache_bytes
      ?compute_units ?counters ?budget ?memory ?window ?may_block ?completion
      ?waits ?answer ?runs ?lag ?timed ?hang_ms ?bus ?arch name =
    let p =
      make ?capacity ?grows ?trim ?copies ?host_visible ?mapped ?addresses
        ?transport ?peers ?maps_host ?alignment ?granules ?cache_bytes
        ?compute_units ?counters ?budget ?memory ?window ?may_block ?completion
        ?waits ?answer ?runs ?lag ?timed ?hang_ms ?bus ?arch ()
    in
    match Rig.open_ (opener name p) with
    | Ok d -> (d, p)
    | Error e -> failwith e

  let run d = polled_run d.c
  let limit_rows d n = polled_limit_rows d.c n
  let queued d = polled_queued d.c
  let submits d = polled_submits d.c
  let fail d = polled_fail d.c
  let fail_commit d = polled_fail_commit d.c
  let fail_settle d = polled_fail_settle d.c
  let fault d why = protect d.lock (fun () -> d.fault <- Some why)

  let before d call f = push d.before (call, f)

  let never_map d on = Atomic.set d.never_maps on

  let fail_at d n how =
    match how with
    | `Fault why ->
        Atomic.set d.failure why;
        polled_fail_at d.c n (-1) why
    | `Refuse k ->
        if k < 0 then invalid_arg "Polled.fail_at: negative count";
        polled_fail_at d.c n k ""

  let steps d = polled_steps d.c

  let outstanding d =
    protect d.lock (fun () -> List.map snd d.held @ d.mapped)

  let set_word d v = polled_set_word d.c v
  let word_at d = d.word_at
  let stop_fault d = protect d.lock (fun () -> d.stop_fault)
  let stops d = polled_stops d.c
  let trims d = polled_trims d.c
  let blocked d = polled_blocked d.c

  let last_times d = polled_last_times d.c

  let last_waits d =
    let a = polled_last_waits d.c in
    List.init (Array.length a / 2) (fun i -> (a.(2 * i), a.((2 * i) + 1)))

  let room_waits d = polled_room_waits d.c


  let layout d =
    let a = polled_layout d.c in
    let rec parts i =
      if i >= Array.length a then []
      else
        let n = a.(i + 1) in
        (a.(i), Array.to_list (Array.sub a (i + 2) n)) :: parts (i + 2 + n)
    in
    parts 0

  type copy = {
    local : [ `None | `Src | `Dst ];
    device_memory : bool;
    width : int;
    rows : int;
    src_pitch : int;
    dst_pitch : int;
    fill : char option;
  }

  let copies d =
    let none, src, dst = rig_local () in
    let side k =
      if k = none then `None
      else if k = src then `Src
      else if k = dst then `Dst
      else invalid_arg "Polled.copies: an unknown copy_local"
    in
    let copy (local, device_memory, width, rows, src_pitch, dst_pitch, fill, c)
        =
      {
        local = side local;
        device_memory;
        width;
        rows;
        src_pitch;
        dst_pitch;
        fill = (if fill then Some (Char.chr c) else None);
      }
    in
    List.map copy (Array.to_list (polled_copies d.c))

  type launch = {
    groups : int * int * int;
    threads : int * int * int;
    shared : int;
    params : string;
  }

  (* Each block: [rig_edge.h]'s struct rig_block, 32 bytes of header, then the
     parameters. *)
  let launch b =
    let u32 at = Int32.to_int (String.get_int32_le b at) land 0xffff_ffff in
    let axes k = (u32 k, u32 (k + 4), u32 (k + 8)) in
    {
      groups = axes 0;
      threads = axes 12;
      shared = u32 24;
      params = String.sub b 32 (String.length b - 32);
    }

  let launches d = Array.to_list (Array.map launch (polled_launches d.c))
  let frees d = List.rev (Atomic.get d.frees)

  let word_frees d =
    List.length (List.filter (fun (a, _) -> a = d.word_at) (frees d))
  let allocs d = protect d.lock (fun () -> List.rev d.allocs)
  let host_maps d = protect d.lock (fun () -> List.rev_map snd d.maps)
  let host_mapped_at d = protect d.lock (fun () -> List.rev_map fst d.maps)
  let allocated d kind = protect d.lock (fun () -> holding d kind)
  let mapped d = protect d.lock (fun () -> List.length d.mapped)
  let images d = protect d.lock (fun () -> d.images)
  let interrupt d = protect d.lock (fun () -> d.interrupt_next <- true)
  let broken_sleeps d = Atomic.get d.broken_sleeps
  let stall d n = protect d.lock (fun () -> d.stalls <- n)
  let gate d = protect d.lock (fun () -> d.gated <- true)
  let sleepers d = protect d.lock (fun () -> d.sleepers)

  let open_gate d =
    protect d.lock (fun () ->
        d.gated <- false;
        Condition.broadcast d.opened)

  let gate_frees d = protect d.lock (fun () -> d.frees_gated <- true)
  let freers d = protect d.lock (fun () -> d.freers)

  let open_frees d =
    protect d.lock (fun () ->
        d.frees_gated <- false;
        Condition.broadcast d.opened)

  let gate_locates d =
    protect d.lock (fun () -> d.locates_gated <- true)

  let gate_room d =
    if not d.may_block then
      invalid_arg "Polled.gate_room: a device that does not block";
    polled_gate_room d.c true

  let open_room d = polled_gate_room d.c false
  let in_room d = polled_room_waiters d.c

  let gate_settle d =
    if not d.may_block then
      invalid_arg "Polled.gate_settle: a device that does not block";
    polled_gate_settle d.c true

  let open_settle d = polled_gate_settle d.c false
  let settlers d = polled_settle_waiters d.c

  let locaters d = protect d.lock (fun () -> d.locaters)

  let open_locates d =
    protect d.lock (fun () ->
        d.locates_gated <- false;
        Condition.broadcast d.opened)
end

(* Census *)

type system = Linux | Macos | Other

external system : unit -> system = "rig_test_system" [@@noalloc]

let system = system ()
let heap_bytes () = match heap_bytes () with -1 -> None | n -> Some n

(* Whether /dev/fd lists this process's descriptors: Windows has none, and
   FreeBSD's lists 0, 1 and 2 alone unless fdescfs is mounted on it. Read once,
   at start: it is the system's, and a lazy value forced from two domains at
   once raises. *)
let lists_descriptors =
  (not Sys.win32)
  &&
  let listed () = Array.length (Sys.readdir "/dev/fd") in
  let before = listed () in
  let fd = Unix.openfile "/dev/null" [ Unix.O_RDONLY; Unix.O_CLOEXEC ] 0 in
  Fun.protect
    ~finally:(fun () -> Unix.close fd)
    (fun () -> listed () = before + 1)

let descriptors () =
  if lists_descriptors then Some (Array.length (Sys.readdir "/dev/fd"))
  else None

(* Forks *)

(* A process whose threads it cannot count may run several. *)
let threaded () =
  match Sys.readdir "/proc/self/task" with
  | tasks -> Array.length tasks > 1
  | exception Sys_error _ -> true

let needs_fork () =
  if Sys.win32 then Windtrap.skip ~reason:"Windows has no fork" ();
  if gcc_asan () && threaded () then
    Windtrap.skip
      ~reason:"GCC's AddressSanitizer holds no allocator lock across fork" ()

let rec waitpid flags pid =
  try Unix.waitpid flags pid
  with Unix.Unix_error (Unix.EINTR, _, _) -> waitpid flags pid

(* Kills the child [pid] and waits for it, unless it has ended. A child that
   ended is reaped here, or was already, which refuses the wait with ECHILD: its
   pid may then name another process, which the kill must spare. *)
let reap pid =
  try
    match waitpid [ WNOHANG ] pid with
    | 0, _ ->
        (* On Windows a child can exit between the poll and the kill. The wait
           still has to close its process handle. *)
        (try Unix.kill pid Sys.sigkill
         with Unix.Unix_error (ESRCH, _, _) -> ());
        ignore (waitpid [] pid)
    | _ -> ()
  with Unix.Unix_error (Unix.ECHILD, _, _) -> ()

let reaping pid f =
  match f () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      reap pid;
      Printexc.raise_with_backtrace e bt

let process_status =
  let pp ppf = function
    | Unix.WEXITED n -> Format.fprintf ppf "exited %d" n
    | Unix.WSIGNALED n ->
        Format.fprintf ppf "killed by %s" (Sys.signal_to_string n)
    | Unix.WSTOPPED n ->
        Format.fprintf ppf "stopped by %s" (Sys.signal_to_string n)
  in
  Windtrap.Testable.make ~pp ~equal:( = )

let capture start =
  let r, w = Unix.pipe ~cloexec:true () in
  match start w with
  | pid -> ((r, w), pid)
  | exception e ->
      Unix.close r;
      Unix.close w;
      raise e

(* The test's timeout can interrupt either the read or the wait after EOF. *)
let collect (r, w) pid read =
  if pid < 0 then begin
    Unix.close r;
    Unix.close w;
    Windtrap.fail "the callback did not fork"
  end;
  reaping pid @@ fun () ->
  let ic =
    try
      Unix.close w;
      Unix.in_channel_of_descr r
    with e ->
      Unix.close r;
      raise e
  in
  Fun.protect ~finally:(fun () -> close_in_noerr ic) @@ fun () ->
  let out = read ic in
  (out, snd (waitpid [] pid))

let exe =
  let e = Sys.executable_name in
  if Filename.is_relative e then Filename.concat (Sys.getcwd ()) e else e

let with_child exe args read =
  let argv = Array.of_list (exe :: args) in
  let pipe, pid =
    capture (fun w -> Unix.create_process exe argv Unix.stdin w Unix.stderr)
  in
  collect pipe pid read

let child args =
  if args = [] then invalid_arg "a child needs an argument";
  with_child exe args In_channel.input_all

(* Automake's exit code for a skipped test. *)
let skip_exit = 77

let skipped why =
  print_string why;
  exit skip_exit

let child_output args =
  match child args with
  | why, Unix.WEXITED c when c = skip_exit -> Windtrap.skip ~reason:why ()
  | out, status ->
      if status <> Unix.WEXITED 0 then print_string out;
      Windtrap.equal ~msg:"the child" process_status (Unix.WEXITED 0) status;
      out

(* Drain the child's notes as it runs. A separate pipe read only at exit can
   fill and block the child before it can answer. *)
type 'a report = Note of string | Returned of 'a | Raised of string

let reports = ref None

let child_note s =
  match !reports with
  | None -> ()
  | Some oc ->
      Marshal.to_channel oc (Note s) [];
      flush oc

let fork_result (type a) ?(what = "") (f : unit -> a) : a =
  needs_fork ();
  let ((r, w) as pipe), pid = capture (fun _ -> Unix.fork ()) in
  (if pid = 0 then
     (* A failure to send the answer must also end the forked worker. *)
     try
       Unix.close r;
       let oc = Unix.out_channel_of_descr w in
       reports := Some oc;
       let answer =
         match f () with
         | v -> Returned v
         | exception e -> Raised (Printexc.to_string e)
       in
       Marshal.to_channel oc answer [];
       close_out oc;
       Unix._exit 0
     with _ -> Unix._exit 1);
  (* Keep the buffer on the OCaml heap across interruptible reads.
     Marshal.from_channel holds a C allocation while it waits for the body. *)
  let report ic : a report =
    let n = Marshal.header_size in
    let header = Bytes.create n in
    really_input ic header 0 n;
    let size = Marshal.data_size header 0 in
    let bytes = Bytes.extend header 0 size in
    really_input ic bytes n size;
    Marshal.from_bytes bytes 0
  in
  let last = ref "" in
  let rec read ic =
    match report ic with
    | Note s ->
        last := s;
        read ic
    | Returned v -> Ok v
    | Raised why -> Error why
    | exception End_of_file -> Error "the child ended without answering"
  in
  let answer, status =
    match collect pipe pid read with
    | result -> result
    | exception e ->
        let bt = Printexc.get_raw_backtrace () in
        prerr_endline ("waiting for the child" ^ what ^ !last);
        Printexc.raise_with_backtrace e bt
  in
  Windtrap.equal
    ~msg:("the child" ^ what ^ !last)
    process_status (Unix.WEXITED 0) status;
  match answer with
  | Ok v -> v
  | Error why -> Windtrap.failf "%s%s%s" why what !last

let after_fork (r, w) pid child =
  match pid with
  | 0 ->
      Unix.close r;
      let lines = try child () with e -> [ Printexc.to_string e ] in
      let oc = Unix.out_channel_of_descr w in
      List.iter (fun l -> output_string oc (l ^ "\n")) lines;
      close_out oc;
      Unix._exit 0
  | pid ->
      let lines, status = collect (r, w) pid In_channel.input_lines in
      Windtrap.equal ~msg:"the child" process_status (Unix.WEXITED 0) status;
      lines

let in_child child =
  needs_fork ();
  let pipe, pid = capture (fun _ -> Unix.fork ()) in
  after_fork pipe pid child

(* The system's refusal of a socket bound to the loopback, if it refuses one:
   EPERM or EACCES, where any other answer leaves the test to fail. *)
let refused () =
  let s = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Fun.protect ~finally:(fun () -> Unix.close s) @@ fun () ->
  match Unix.bind s (Unix.ADDR_INET (Unix.inet_addr_loopback, 0)) with
  | () -> None
  | exception Unix.Unix_error (((Unix.EPERM | Unix.EACCES) as e), _, _) ->
      Some (Unix.error_message e)

let needs_loopback () =
  match refused () with
  | None -> ()
  | Some why ->
      Windtrap.skip
        ~reason:("the system refuses a socket on the loopback: " ^ why)
        ()

external descriptor_limit : unit -> int = "rig_test_descriptor_limit"

external set_descriptor_limit : int -> int = "rig_test_set_descriptor_limit"
external set_file_size : int -> int = "rig_test_set_file_size"

let limit_file_size n =
  match set_file_size n with
  | 0 -> ()
  | -1 -> skipped "Windows has no file size limit"
  | e -> failwith (Printf.sprintf "file size limit: errno %d" e)

external set_process_limit : int -> int = "rig_test_set_process_limit"

external resident : unit -> int = "rig_test_resident"

(* Waiting for a signal *)

let sees_waits = sees_waits ()

type thread = int

let self = thread_self
let waits_for_lock = waits_for_lock
let waits_in_condition = waits_in_condition
let interrupt_after s = interrupt_after_ms (int_of_float (s *. 1000.))

let interrupt_in_wait ?thread ?(timed = false) f =
  let t = match thread with Some t -> t | None -> thread_self () in
  interrupter_start t timed;
  let raised = ref false in
  let r = Fun.protect ~finally:(fun () -> raised := interrupter_stop ()) f in
  (r, !raised)

type landing = Raise | Signal | Call of (unit -> unit)

(* Only the calling thread's allocations count, from [f]'s start: callbacks
   the profile's start deferred run in a [Gc.minor] before. Once [f] ends, a
   [Gc.minor] lands a signal still pending, before the profile stops, so
   nothing of the walk's own meets the landing. *)
let interrupted ?(stacks = true) ?(from = fun _ -> true) ?(landing = Raise) n f
    =
  let me = Thread.id (Thread.self ()) in
  let left = ref n and armed = ref false in
  let alloc a =
    if !armed && Thread.id (Thread.self ()) = me && from a then begin
      decr left;
      match landing with
      | Raise -> if !left <= 0 then raise Exit
      | Signal -> if !left = 0 then interrupt ()
      | Call g -> if !left = 0 then g ()
    end;
    None
  in
  let tracker =
    { Gc.Memprof.null_tracker with alloc_minor = alloc; alloc_major = alloc }
  in
  let breaks = match landing with Signal -> true | Raise | Call _ -> false in
  let previous =
    if not breaks then Sys.Signal_default
    else Sys.signal Sys.sigint (Sys.Signal_handle (fun _ -> raise Sys.Break))
  in
  let ended profile =
    armed := false;
    (try Gc.minor () with Sys.Break -> ());
    Gc.Memprof.stop ();
    Gc.Memprof.discard profile;
    if breaks then Sys.set_signal Sys.sigint previous
  in
  let callstack_size = if stacks then max_int else 0 in
  let profile = Gc.Memprof.start ~sampling_rate:1. ~callstack_size tracker in
  Gc.minor ();
  armed := true;
  match f () with
  | () ->
      ended profile;
      !left <= 0
  | exception (Exit | Sys.Break) when !left <= 0 ->
      ended profile;
      true
  | exception e ->
      ended profile;
      raise e

(* Poll walks *)

exception Injected

let blocked () = Thread.sigmask SIG_BLOCK []
let bytecode = Sys.backend_type <> Native

(* The handler counts the poll points: it sends the signal again each time it
   runs, which the runtime blocks until the handler returns, so the next poll
   point runs it once more.

   In bytecode the exit from a handler runs pending handlers again until none is
   pending, so a handler that sends its signal again would run there for good. A
   run at the call stack of the run before it is such a repeat, or the next turn
   of a loop whose body neither applies nor allocates. It sends nothing, and the
   next allocation counts and sends again, from a memory profile: the walk lands
   at the exit once, then at the allocation. The poll points between them,
   applications, go unwalked: a poll runs a pending signal's handler, a
   finaliser or a memory profile's callback, and a signal pending at the exit
   runs there, a finaliser after a collection, a callback at an allocation, so
   none runs first at the next application. Native code polls every turn of such
   a loop. *)
let polling ?(once = bytecode) n f =
  let me = Thread.id (Thread.self ()) in
  let left = ref n and armed = ref true in
  (* Counts a poll point and sends the signal for the next, or raises at the
     [n]-th. *)
  let reach () =
    if !left > 1 then begin
      decr left;
      interrupt ()
    end
    else begin
      left := 0;
      if once then armed := false else interrupt ();
      raise Injected
    end
  in
  (* The handler's call stack when it last ran, its own frame first, and whether
     it sent nothing since. *)
  let last = ref [||] and paused = ref false in
  let handle _ =
    if !armed then
      if Thread.id (Thread.self ()) <> me then interrupt ()
      else if bytecode then begin
        let here =
          Printexc.raw_backtrace_entries (Printexc.get_callstack max_int)
        in
        if here = !last then paused := true
        else begin
          last := here;
          reach ()
        end
      end
      else reach ()
  in
  (* An allocation where a Ctrl-C could land resumes: neither the handler's own,
     of its call stack, which [last] begins with while paused, nor one under
     rig's mask, as within a call of a driver. *)
  let resume (a : Gc.Memprof.allocation) =
    let s = Printexc.raw_backtrace_entries a.callstack in
    if
      !paused && !armed
      && Thread.id (Thread.self ()) = me
      && (not (Array.length s > 0 && s.(0) = !last.(0)))
      && not (List.mem Sys.sigint (blocked ()))
    then begin
      paused := false;
      last := [||];
      reach ()
    end;
    None
  in
  let profile =
    if not bytecode then None
    else
      let tracker =
        {
          Gc.Memprof.null_tracker with
          alloc_minor = resume;
          alloc_major = resume;
        }
      in
      Some (Gc.Memprof.start ~sampling_rate:1. ~callstack_size:1 tracker)
  in
  let stop () =
    Option.iter
      (fun p ->
        Gc.Memprof.stop ();
        Gc.Memprof.discard p)
      profile
  in
  Sys.set_signal Sys.sigint (Sys.Signal_handle handle);
  interrupt ();
  (* [armed] is cleared first, in line: in bytecode the application of [stop]
     polls. *)
  match f () with
  | () ->
      armed := false;
      stop ();
      !left = 0
  | exception e ->
      armed := false;
      stop ();
      if e != Injected then raise e;
      true

(* Calls inside a lock *)

let inside_lock f =
  Rig_edge_primitive.hold ();
  Fun.protect ~finally:Rig_edge_primitive.unhold f

type seen = { mutable inside : int; mutable between : int }

let seen () = { inside = 0; between = 0 }

(* Whether the thread held a lock as the callback ran, what the call
   answered, and the change in the locks it holds across the call. *)
type landed = (bool * string * int) option ref

let landing seen prefix call =
  let landed = ref None in
  let call () =
    let before = Rig_edge_primitive.holds () in
    if before > 0 then seen.inside <- seen.inside + 1
    else seen.between <- seen.between + 1;
    let got =
      match call () with
      | () -> "returned"
      | exception Invalid_argument why when String.starts_with ~prefix why ->
          "refused"
      | exception e -> Printexc.to_string e
    in
    landed := Some (before > 0, got, Rig_edge_primitive.holds () - before)
  in
  (Call call, landed)

(* Fails unless the call answered [expected held], with its thread's locks
   as they were. *)
let landed_as expected what (landed : landed) =
  match !landed with
  | None -> None
  | Some (held, got, drift) ->
      let where = if held then "inside a lock" else "between locks" in
      let expected = expected held in
      Windtrap.equal
        ~msg:(Printf.sprintf "%s, a call %s" what where)
        Windtrap.string expected got;
      Windtrap.equal
        ~msg:(Printf.sprintf "%s, the locks held across the call" what)
        Windtrap.int 0 drift;
      Some held

let answered = landed_as (fun held -> if held then "refused" else "returned")
let returned = landed_as (fun _ -> "returned")

let covered seen =
  Windtrap.greater ~msg:"landings inside a lock" Windtrap.int ~than:0
    seen.inside;
  Windtrap.greater ~msg:"landings between locks" Windtrap.int ~than:0
    seen.between

let naming what f =
  match f () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      prerr_endline what;
      Printexc.raise_with_backtrace e bt

let await what f =
  naming ("waiting for " ^ what) @@ fun () ->
  while not (f ()) do
    Thread.yield ()
  done

(* Each count of the heap allocates its own result, the same bytes each time:
   the second count measures the first, and the third is less by it. *)
let allocated_bytes f =
  let b0 = Gc.allocated_bytes () in
  let b1 = Gc.allocated_bytes () in
  f ();
  let b2 = Gc.allocated_bytes () in
  int_of_float (b2 -. b1 -. (b1 -. b0))

let donated b = Option.map List.hd (Rig.Buffer.take ~why:"donated" [ b ])

(* Io devices and machines *)

module Empty = struct
  type region = unit

  let free () = ()
  let read () ~at:_ ~dst:_ ~len:_ = ()
  let write () ~at:_ ~src:_ ~len:_ = ()
  let pages () = None
  let prefetch () ~at:_ ~len:_ = ()
end

let io name = match Rig.open_io name with Ok d -> d | Error e -> failwith e
let io_buffer ?(access = Rig.Read_write) d n =
  Rig.Buffer.of_io d (module Empty) () ~access n

let machine m =
  let make ~word =
    Ok
      (Polled.bind ~word
         (Polled.make ~host_visible:false ~peers:false ~maps_host:false ()))
  in
  match
    Rig.open_host ~machine:m { name = "CPU"; driver = (module Polled); make }
  with
  | Ok d -> d
  | Error e -> failwith e

(* Readers *)

module Reader = struct
  external host : Rig.Buffer.t -> int = "rig_test_reader_host"
  external bytes : Rig.Buffer.t -> int = "rig_test_reader_bytes"

  external borrowed : Rig.Buffer.t -> bool = "rig_test_reader_borrowed"
  [@@noalloc]
  external why : Rig.Buffer.t -> string option = "rig_test_reader_why"

  type answer = Claimed | Wait | Lost | Dead | Read_only

  let pp_answer ppf a =
    Format.pp_print_string ppf
      (match a with
      | Claimed -> "Claimed"
      | Wait -> "Wait"
      | Lost -> "Lost"
      | Dead -> "Dead"
      | Read_only -> "Read_only")

  external claim : Rig.Buffer.t -> Rig.access -> answer
    = "rig_test_reader_claim"
  [@@noalloc]

  external wait : Rig.Buffer.t -> Rig.access -> unit
    = "rig_test_reader_wait"

  external release : Rig.Buffer.t -> unit = "rig_test_reader_release"
  [@@noalloc]

  type outcome = All of answer array | Refused of int * answer

  external claim_all : Rig.Buffer.t array -> Rig.access array -> outcome
    = "rig_test_reader_claim_all"

  external release_all : Rig.Buffer.t array -> unit
    = "rig_test_reader_release_all"
  [@@noalloc]

  external span : Rig.Buffer.t -> int * int = "rig_test_reader_span"

  external overlap :
    Rig.Buffer.t -> int -> int -> Rig.Buffer.t -> int -> int -> bool
    = "rig_test_reader_overlap_byte" "rig_test_reader_overlap"
  [@@noalloc]

  type cache = L1d | L2 | Last

  external cache_bytes : cache -> int = "rig_test_reader_cache_bytes"
  [@@noalloc]

  let read b =
    match claim b Rig.Read with
    | Claimed | Wait -> ()
    | Lost -> (
        match wait b Rig.Read with
        | () -> ()
        | exception e ->
            release b;
            raise e)
    | (Dead | Read_only) as a ->
        invalid_arg (Format.asprintf "a read claim answered %a" pp_answer a)
end

(* Telling memory apart *)

let at b =
  match Reader.host b with
  | 0 -> Nativeint.to_int (Rig.Buffer.handle b) + Rig.Buffer.offset b
  | h -> h

let shared () = Rig.Buffer.create Rig.host Rig.Buffer.paged_from

let fixing d uses =
  let on (b, access) =
    match Rig.Buffer.borrow d b with
    | Some b -> (b, access)
    | None -> failwith ("Rig_support.fixing: no borrow on " ^ Rig.name d)
  in
  Rig.Submission.make ~fixed:(List.map on uses) d [||]

let touching uses =
  let refs = Array.mapi (fun i r -> r i ~at:(8 * i)) uses in
  Rig.Submission.c_call ~refs noop ~params:(8 * Array.length uses)
