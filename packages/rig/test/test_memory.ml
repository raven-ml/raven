(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Reclamation: how collected memory waits, enters the cache and returns, what a
   budget counts, how buffers pace the collector, and what a refused allocation
   does. Polled logs what its driver allocates and frees. *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled
module Support = Rig_support

let submit ?(buffers = [||]) ?(args = [||]) s = Rig.submit s ~buffers ~args

(* The values of a submission's one C call, which reads none. *)
let one = Support.zeros 1
let kib = 1024
let mib = kib * kib

let out_of_memory d n = function
  | Rig.Out_of_memory (d', n') -> Rig.equal d d' && n = n'
  | _ -> false

let lost d = function Rig.Lost (d', _) -> Rig.equal d d' | _ -> false

(* A buffer of [n] bytes on [d] that is unreachable once this returns: its
   address. *)
let[@inline never] dropped ?memory d n = Support.at (B.create ?memory d n)

(* Collects, then drains [d], as an allocation on it does first: of no bytes,
   which no budget refuses. *)
let collect d =
  Gc.full_major ();
  Gc.full_major ();
  ignore (Sys.opaque_identity (B.create d 0))

(* Runs [k] major cycles: a check that a kept host buffer is reused runs fewer
   than the three cycle ends after which the host returns it. *)
let majors k =
  for _ = 1 to k do
    Gc.major ()
  done

(* A buffer of [n] bytes on [d] that the submission [s], of one write, writes
   once, and that is unreachable once this returns: its address. Its return
   waits for that work. *)
let[@inline never] dropped_written ?memory s d n =
  let b = B.create ?memory d n in
  ignore (Rig.submit s ~buffers:[| b |] ~args:one);
  Support.at b

(* How many times [p]'s driver freed the region at [at]. *)
let frees p at = List.length (List.filter (fun (a, _) -> a = at) (P.frees p))

(* Collects, then frees the cache of each of [ds], which first drains it: a
   closed device's memory collected after its stop returns so. *)
let settle ds =
  Gc.full_major ();
  List.iter Rig.free_cache ds

(* Runs [f] with the host's budget [n], then restores it. *)
let with_host_budget n f =
  let before = Rig.budget Rig.host in
  Rig.set_budget Rig.host n;
  Fun.protect ~finally:(fun () -> Rig.set_budget Rig.host before) f

let allocs =
  Testable.make
    ~pp:
      (Format.pp_print_list (fun ppf (k, n, ok) ->
           Format.fprintf ppf "%s %d %b"
             (match k with
             | Rig.Device -> "device"
             | Rig.Pinned -> "pinned"
             | Rig.Mapped -> "mapped")
             n ok))
    ~equal:( = )

(* The host's three kinds of buffer, by where their bytes start (Buffer.create):
   under a line of 128 bytes, on a line, and on a page from [paged_from], which
   the host keeps for reuse; and the bounds between them. *)
let line = 128
let paged = B.paged_from

let host_sizes =
  Gen.with_pp
    (fun ppf n -> Format.fprintf ppf "%d bytes" n)
    (Gen.one_of
       [
         Gen.of_list
           [ 0; 1; line - 1; line; line + 1; paged - 1; paged; paged + 1 ];
         Gen.int_range 0 (line - 1);
         Gen.int_range line (paged - 1);
         Gen.int_range paged (paged + (4 * line));
       ])

let cover_sizes n =
  cover ~share:0.1 "under a line" (n < line);
  cover ~share:0.1 "on a line" (line <= n && n < paged);
  cover ~share:0.1 "kept" (paged <= n)

(* Collection *)

(* An array {!B.export} made keeps its buffer's memory, which counts in the
   host's allocated bytes while the array is reachable, once its buffer is
   collected too, and leaves once the array is collected. *)
let test_host_exported () =
  let n = 512 * kib and k = 64 in
  let settle () =
    Gc.full_major ();
    Gc.full_major ();
    ignore (B.create Rig.host 0);
    Gc.full_major ();
    Rig.allocated Rig.host
  in
  let before = settle () in
  let arrays =
    ref (Array.init k (fun _ -> B.export (B.create Rig.host n) Bigarray.char))
  in
  at_least ~msg:"with the arrays, their buffers collected" int
    ~than:(before + (k * n))
    (settle ());
  ignore (Sys.opaque_identity !arrays);
  arrays := [||];
  equal ~msg:"once the arrays are collected" int before (settle ())

(* A collected buffer's memory serves the next buffer of the buffer's size,
   whichever array over it is collected last: a float32 view that outlives its
   buffer keeps the memory from reuse, and once it is collected too, the next
   buffer of the buffer's size takes it. *)
let test_host_keeps_size () =
  let n = mib in
  Gc.full_major ();
  Rig.free_cache Rig.host;
  let at = ref 0 in
  let view =
    ref
      (Some
         ((fun () ->
            let b = B.create Rig.host n in
            at := Support.at b;
            B.export b Bigarray.float32)
            ()))
  in
  Gc.full_major ();
  Gc.full_major ();
  let other = B.create Rig.host n in
  not_equal ~msg:"while the view lives" int !at (Support.at other);
  ignore (Sys.opaque_identity !view);
  view := None;
  majors 3;
  equal ~msg:"once it is collected" int !at (Support.at (B.create Rig.host n));
  ignore (Sys.opaque_identity other)

(* An exported array keeps its memory alive while it is reachable
   ([Rig.Buffer.export]): the buffer collected, a buffer of its size made and
   written after it leaves the array's bytes as they were, and once the array is
   collected a buffer of the size holds what is written. *)
let fill c b = B.write b Bigarray.char (fun a -> Bigarray.Array1.fill a c)
let chars a = String.init (Bigarray.Array1.dim a) (Bigarray.Array1.get a)

let export_law n =
  cover_sizes n;
  let array =
    ref
      (Some
         ((fun () ->
            let b = B.create Rig.host n in
            fill 'a' b;
            B.export b Bigarray.char)
            ()))
  in
  Gc.full_major ();
  Gc.full_major ();
  let other = B.create Rig.host n in
  fill 'b' other;
  equal ~msg:"the array's bytes" string (String.make n 'a')
    (chars (Option.get !array));
  array := None;
  Gc.full_major ();
  Gc.full_major ();
  let again = B.create Rig.host n in
  fill 'c' again;
  equal ~msg:"a buffer after the array" string (String.make n 'c')
    (B.read again Bigarray.char chars);
  ignore (Sys.opaque_identity other)

(* Waiting *)

(* Memory queued work reads returns to the driver over the budget only once that
   work ran: an over-budget return skips the cache, never the wait. *)
let test_over_budget_queued () =
  let d, p = P.open_ "memory:over-budget-queued" in
  let reads = Sub.make d [| Support.touching [| Sub.read |] |] in
  let[@inline never] [@local never] queued () =
    let b = B.create d 64 in
    ignore (submit ~args:one reads ~buffers:[| b |]);
    Support.at b
  in
  let at = queued () in
  Rig.set_budget d 0;
  collect d;
  equal ~msg:"frees before the read ran" int 0 (frees p at);
  ignore (P.run p);
  collect d;
  equal ~msg:"frees once it ran" int 1 (frees p at)

(* Memory another device used enters its owner's cache once that use is
   reached. *)
let test_foreign_use () =
  let a, pa = P.open_ "memory:owner" in
  let b, pb = P.open_ "memory:reader" in
  let at =
    (fun () ->
      let m = B.create a (4 * kib) in
      let s = Sub.make b [| Support.touching [| Sub.read |] |] in
      ignore (submit ~args:one s ~buffers:[| require_some (B.borrow b m) |]);
      Support.at m)
      ()
  in
  let cached () =
    collect a;
    Rig.free_cache a;
    collect a;
    frees pa at
  in
  equal ~msg:"frees while the read is unreached" int 0 (cached ());
  ignore (P.run pb);
  equal ~msg:"frees once it is reached" int 1 (cached ())

(* Host memory a device borrowed returns only once that device's work on it is
   done: until then no host buffer reuses it. *)
let test_borrowed_host () =
  let d, p = P.open_ "memory:borrowed-host" in
  let n = paged in
  let[@inline never] [@local never] written () =
    let h = B.create Rig.host n in
    let src = B.create d n in
    let dst = require_some (B.borrow d h) in
    ignore
      (submit (Sub.make d [| Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst)) |]));
    Support.at h
  in
  let at = written () in
  Gc.full_major ();
  Gc.full_major ();
  let other = B.create Rig.host n in
  not_equal ~msg:"while the work is queued" int at (Support.at other);
  ignore (P.run p);
  ignore (B.create Rig.host 0);
  majors 2;
  equal ~msg:"once it ran" int at (Support.at (B.create Rig.host n));
  ignore (Sys.opaque_identity other)

(* A bigarray a device borrowed through of_bigarray stays reachable until that
   device's queued work on it ran. *)
let test_borrowed_bigarray () =
  let d, p = P.open_ "memory:borrowed-bigarray" in
  let n = paged in
  let collected = Atomic.make 0 in
  let[@inline never] [@local never] written () =
    let ba = B.export (B.create Rig.host n) Bigarray.char in
    Gc.finalise (fun _ -> Atomic.incr collected) ba;
    let src = B.create d n in
    let dst = require_some (B.borrow d (B.of_bigarray ba)) in
    ignore
      (submit (Sub.make d [| Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst)) |]))
  in
  let settle () =
    Gc.full_major ();
    ignore (B.create Rig.host 0);
    Gc.full_major ();
    Gc.full_major ()
  in
  written ();
  settle ();
  equal ~msg:"collections while the work is queued" int 0 (Atomic.get collected);
  ignore (P.run p);
  settle ();
  equal ~msg:"collections once it ran" int 1 (Atomic.get collected)

(* Release *)

(* Memory collected while its device holds more than its budget returns to the
   driver: an allocation the budget refuses finds none of it to reuse, and the
   live buffers stay within the budget. *)
let test_over_budget_cache () =
  let d, _ = P.open_ "memory:over-budget-cache" in
  ignore (dropped d (4 * kib));
  let live = B.create d 1 in
  Rig.set_budget d (4 * kib);
  raises_match (out_of_memory d (4 * kib)) (fun () -> B.create d (4 * kib));
  ignore (Sys.opaque_identity live)

(* A closed device's cache returns its memory to the driver once the device
   stopped. Buffers of 40 sizes fill 40 keys of the cache, which grows. *)
let test_closed_cache () =
  let d, p = P.open_ "memory:closed-cache" in
  let sizes = List.init 40 (fun k -> (k + 1) * 64) in
  let[@inline never] [@local never] drop () =
    List.iter (fun n -> ignore (Sys.opaque_identity (B.create d n))) sizes
  in
  drop ();
  collect d;
  let cached = List.fold_left ( + ) 0 sizes in
  greater ~msg:"bytes in the cache" int ~than:(cached - 1) (Rig.allocated d);
  Rig.close d;
  settle [ d ];
  equal ~msg:"regions left with the driver" (list int) []
    (List.filter (fun n -> n = 8 || List.mem n sizes) (P.outstanding p))

(* A closed device's memory collected after its close returns to its driver at a
   call on any device: a program makes none on a device it closed. *)
let[@inline never] held_buffer d n held =
  let b = B.create d n in
  held := Some b;
  Support.at b

let test_closed_collected () =
  let d, p = P.open_ "memory:closed-collected" in
  let held = ref None in
  let at = held_buffer d (4 * kib) held in
  Rig.close d;
  equal ~msg:"frees at the close" int 0 (frees p at);
  held := None;
  Gc.full_major ();
  ignore (Sys.opaque_identity (B.create Rig.host 8));
  equal ~msg:"frees after a call on the host" int 1 (frees p at)

(* A drain of closed devices that raises in one device's free leaves the others'
   collected memory to the next call, which returns it. The first free either
   device starts raises. *)
let test_closed_drain_raises () =
  let d, p = P.open_ "memory:closed-raise-0" in
  let e, q = P.open_ "memory:closed-raise-1" in
  let held = ref None and held' = ref None in
  let at = held_buffer d (4 * kib) held in
  let at' = held_buffer e (4 * kib) held' in
  Rig.close d;
  Rig.close e;
  let raised = ref None in
  let raise_once name () =
    if Option.is_none !raised then begin
      raised := Some name;
      raise Exit
    end
  in
  P.before p "free" (raise_once "first");
  P.before q "free" (raise_once "second");
  held := None;
  held' := None;
  Gc.full_major ();
  raises ~msg:"the drain's free" Exit (fun () -> B.create Rig.host 8);
  ignore (Sys.opaque_identity (B.create Rig.host 8));
  let left = if !raised = Some "first" then frees q at' else frees p at in
  equal ~msg:"frees of the other device's memory" int 1 left

(* A buffer dropped by a domain that then blocks returns to its device. *)
let test_blocked_domain () =
  let d, p = P.open_ "memory:blocked" in
  let lock = Mutex.create () and at = Atomic.make 0 in
  Mutex.lock lock;
  let blocked =
    Domain.spawn (fun () ->
        Atomic.set at (dropped d (4 * kib));
        Mutex.lock lock;
        Mutex.unlock lock)
  in
  Support.await "a dropped buffer" (fun () -> Atomic.get at <> 0);
  collect d;
  Rig.free_cache d;
  collect d;
  let returned = frees p (Atomic.get at) in
  Mutex.unlock lock;
  Domain.join blocked;
  equal ~msg:"frees while its domain blocks" int 1 returned

(* Host memory borrowed on another domain returns through a host buffer's
   creation on this one, which first moves the host's collected memory. *)
let test_borrowed_host_elsewhere () =
  let d, p = P.open_ "memory:borrowed-host-elsewhere" in
  let n = paged in
  let written () =
    let h = B.create Rig.host n in
    let src = B.create d n in
    let dst = require_some (B.borrow d h) in
    ignore
      (submit (Sub.make d [| Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst)) |]));
    Support.at h
  in
  let at = Domain.join (Domain.spawn written) in
  ignore (P.run p);
  majors 3;
  ignore (B.create Rig.host 0);
  majors 2;
  equal ~msg:"its memory, reused" int at (Support.at (B.create Rig.host n))

(* A keep collected after its domain ended lasts until a host buffer's creation
   on this one, which ends it: a take of its memory then succeeds. *)
let test_keep_elsewhere () =
  let a = B.create Rig.host 64 in
  let keep () = ignore (Sys.opaque_identity (B.keep [ a ])) in
  let taken () = Option.map List.length (B.take ~why:"taken" [ a ]) in
  Domain.join (Domain.spawn keep);
  Gc.full_major ();
  Gc.full_major ();
  equal ~msg:"a take, collected, before a call that moves memory" (option int)
    None (taken ());
  ignore (Sys.opaque_identity (B.create Rig.host 8));
  equal ~msg:"a take after a host buffer's creation" (option int) (Some 1)
    (taken ())

(* rig.mli, Reclamation: "{!Buffer.create}, {!Buffer.of_string},
   {!Buffer.of_io}, {!Buffer.submit_copy} and {!Buffer.copy} first move the
   collected memory ... and let go of the values that collected submissions on
   those devices keep". A collected submission's kept value goes at the first
   such call on its device once its work is done, and no collection alone lets
   it go. An io device runs no submission, so [of_io] has no row. *)
type mover = Create | Of_string | Submit_copy | Copy

let mover_name = function
  | Create -> "create"
  | Of_string -> "of_string"
  | Submit_copy -> "submit_copy"
  | Copy -> "copy"

let test_mover mover =
  let d, p = P.open_ ("memory:mover-" ^ mover_name mover) in
  let on = if mover = Of_string then Rig.host else d in
  let src = B.create Rig.host 8 and dst = B.create d 8 in
  let runs = Atomic.make 0 in
  let[@inline never] [@local never] kept () =
    let v = ref () in
    Gc.finalise (fun _ -> Atomic.incr runs) v;
    ignore (submit (Sub.make ~keep:v on [||]))
  in
  kept ();
  ignore (P.run p);
  Gc.full_major ();
  equal ~msg:"collections of the value before the call" int 0 (Atomic.get runs);
  (match mover with
  | Create -> ignore (Sys.opaque_identity (B.create d 8))
  | Of_string -> ignore (Sys.opaque_identity (B.of_string "x"))
  | Submit_copy -> Rig.Point.wait (B.submit_copy ~src ~dst [| B.row 8 |])
  | Copy -> B.copy ~src ~dst);
  Gc.full_major ();
  equal ~msg:"collections of the value after the call" int 1 (Atomic.get runs)

(* A drain that returns collected memory to the driver of a device another
   domain loses meanwhile: its first free waits at Polled's free gate while the
   loss is recorded. The drain's allocation raises the loss, the device stops at
   its close, and each memory is freed once. *)
let test_drain_beside_loss () =
  let d, p = P.open_ "memory:drain-loss" in
  let ats = List.map (fun _ -> dropped d (4 * kib)) [ 1; 2; 3 ] in
  Rig.set_budget d 8;
  Gc.full_major ();
  Gc.full_major ();
  P.gate_frees p;
  let drainer =
    Domain.spawn (fun () ->
        match B.create d 8 with
        | _ -> "returned"
        | exception Rig.Lost (_, why) -> "lost: " ^ why)
  in
  Support.await "the drain's first free at the gate" (fun () -> P.freers p = 1);
  P.fail p;
  (try ignore (submit (Sub.make d [||])) with Rig.Lost _ -> ());
  equal ~msg:"stops while the free waits" int 0 (P.stops p);
  P.open_frees p;
  equal ~msg:"the drain's allocation" string "lost: the submission failed"
    (Domain.join drainer);
  equal ~msg:"stops before the close" int 0 (P.stops p);
  Rig.close d;
  Gc.full_major ();
  ignore (B.create Rig.host 8);
  equal ~msg:"stops" int 1 (P.stops p);
  equal ~msg:"frees of the collected memory" (list int) [ 1; 1; 1 ]
    (List.map (frees p) ats)

(* Drains [d], whose collected memory goes to its cache as the first of its
   size, and runs [f] where the drain makes that size's room, inside [d]'s
   lock. *)
let drain_holding d f =
  let held _ = Rig_edge_primitive.holds () > 0 in
  equal ~msg:"the drain allocated inside a lock" bool true
    (Support.interrupted ~stacks:false ~from:held ~landing:(Call f) 1 (fun () ->
         ignore (Sys.opaque_identity (B.create d 0))))

(* Two drains of one device judge a retiring buffer one at a time. While the
   first moves a buffer whose work ran to the cache, a drain on another domain
   waits for it. The buffer enters the cache once, so it goes back once. *)
let test_judged_once () =
  if not Support.sees_waits then skip ~reason:"no view of lock waits" ();
  let d, p = P.open_ "memory:judged-once" in
  let s = Sub.make d [| Support.touching [| Sub.write |] |] in
  let at = dropped_written s d (4 * kib) in
  collect d;
  ignore (P.run p);
  let judging = Atomic.make false and second = Atomic.make None in
  let drained = Atomic.make false and drained_inside = ref true in
  let other =
    Domain.spawn (fun () ->
        Support.await "the first drain's lock" (fun () -> Atomic.get judging);
        Atomic.set second (Some (Support.self ()));
        ignore (Sys.opaque_identity (B.create d 0));
        Atomic.set drained true)
  in
  drain_holding d (fun () ->
      Atomic.set judging true;
      Support.await "the second drain" (fun () ->
          Atomic.get drained
          ||
          match Atomic.get second with
          | Some t -> Support.waits_for_lock t
          | None -> false);
      drained_inside := Atomic.get drained);
  Domain.join other;
  equal ~msg:"the second drain returned inside the first" bool false
    !drained_inside;
  Rig.free_cache d;
  equal ~msg:"frees of the buffer" int 1 (frees p at);
  equal ~msg:"bytes held" int 0 (P.allocated p Rig.Device)

(* Two drains of one device over its budget, at the same time, return its
   collected memory once each. *)
let test_drains_together () =
  let d, p = P.open_ "memory:drains-together" in
  let s = Sub.make d [| Support.touching [| Sub.write |] |] in
  let n = 32 and rounds = 256 in
  for _ = 1 to rounds do
    Rig.set_budget d (n * 4 * kib);
    for _ = 1 to n do
      ignore (dropped_written s d (4 * kib) : int)
    done;
    Rig.set_budget d 0;
    (* The memory waits for its work until both drain. *)
    collect d;
    ignore (P.run p);
    let ready = Atomic.make 0 in
    let drain () =
      Atomic.incr ready;
      while Atomic.get ready < 2 do
        Domain.cpu_relax ()
      done;
      ignore (Sys.opaque_identity (B.create d 0))
    in
    let other = Domain.spawn drain in
    drain ();
    Domain.join other
  done;
  equal ~msg:"frees" int (n * rounds) (List.length (P.frees p));
  equal ~msg:"bytes held" int 0 (P.allocated p Rig.Device)

(* A drain that judges collected memory whose work is still queued allocates no
   more than one with nothing to judge: [B.create d 0] drains [d]. *)
let test_due_words () =
  let d, _ = P.open_ "memory:due-words" in
  let drains () =
    ignore (B.create d 0);
    Support.allocated_bytes (fun () ->
        for _ = 1 to 100 do
          ignore (B.create d 0)
        done)
  in
  let idle = drains () in
  let s = Sub.make d [| Support.touching [| Sub.write |] |] in
  let[@inline never] [@local never] queued () =
    ignore (submit ~args:one s ~buffers:[| B.create d 64 |])
  in
  queued ();
  Gc.full_major ();
  equal ~msg:"bytes with collected memory queued" int idle (drains ())

(* A drain that caches collected buffers whose work is done, into a cache that
   held as many of their size before their creates took them, allocates no more
   than a drain with nothing to cache: [B.create d 0] drains [d]. *)
let test_drain_words () =
  let d, _ = P.open_ "memory:drain-words" in
  let[@inline never] [@local never] dropped n =
    for _ = 1 to n do
      ignore (Sys.opaque_identity (B.create d 4096))
    done
  in
  let drain n =
    dropped n;
    Gc.full_major ();
    Support.allocated_bytes (fun () -> ignore (B.create d 0))
  in
  ignore (drain 100);
  let idle = drain 0 in
  equal ~msg:"bytes of a drain of 100 buffers" int idle (drain 100)

(* Memory goes back to its driver after every other device's mapping of it,
   whichever ends first. The mapper's close gives back its mapping in another
   domain, held at Polled's free gate while the memory is collected and its
   owner's cache emptied. *)
let test_free_after_maps () =
  let o, po = P.open_ "memory:mapped-owner" in
  let d, pd = P.open_ "memory:mapper" in
  let[@inline never] [@local never] mapped () =
    let m = B.create o (4 * kib) in
    let s = Sub.make d [| Support.touching [| Sub.read |] |] in
    let buffers = [| Option.get (B.borrow d m) |] in
    Rig.Point.wait (submit ~args:one s ~buffers);
    (Support.at m, ref (Some m))
  in
  let at, held = mapped () in
  mem ~msg:"the mapper's calls" string "map_peer" (P.log pd);
  P.gate_frees pd;
  let mapper = Domain.spawn (fun () -> Rig.close d) in
  Support.await "the mapper's unmap at the gate" (fun () -> P.freers pd = 1);
  held := None;
  collect o;
  Rig.set_budget o 0;
  equal ~msg:"frees while it is mapped" int 0 (frees po at);
  P.open_frees pd;
  Domain.join mapper;
  settle [ o; d ];
  equal ~msg:"frees once unmapped" int 1 (frees po at);
  equal ~msg:"the mapper's regions" (list int) [] (P.outstanding pd)

(* Memory goes back to its driver once, when its last mapping goes after its
   device was lost and before its stop returned. The mapper's work keeps the
   mapping until the memory is freed; then, while a free of other memory waits
   at Polled's free gate in another domain, the owner is lost and the mapper's
   drain gives the mapping back. The owner's close then stops it. *)
let test_give_beside_stop () =
  let o, po = P.open_ "memory:give-owner" in
  let c, pc = P.open_ "memory:give-mapper" in
  let[@inline never] [@local never] mapped () =
    let m = B.create o (4 * kib) in
    let s = Sub.make c [| Support.touching [| Sub.read |] |] in
    let buffers = [| Option.get (B.borrow c m) |] in
    Rig.Point.wait (submit ~args:one s ~buffers);
    (Support.at m, ref (Some m))
  in
  let at, held = mapped () in
  ignore (submit (Sub.make c [||]) : Rig.Point.t);
  held := None;
  collect o;
  Rig.set_budget o 0;
  equal ~msg:"frees of the memory while it is mapped" int 0 (frees po at);
  Rig.set_budget o (1 lsl 30);
  let other = dropped o (4 * kib) in
  collect o;
  P.gate_frees po;
  let freer = Domain.spawn (fun () -> Rig.set_budget o 0) in
  Support.await "the other memory's free at the gate" (fun () ->
      P.freers po = 1);
  P.fail po;
  (try ignore (submit (Sub.make o [||])) with Rig.Lost _ -> ());
  ignore (P.run pc : int);
  collect c;
  P.open_frees po;
  Domain.join freer;
  Rig.close o;
  settle [ o; c ];
  equal ~msg:"the other memory's frees" int 1 (frees po other);
  equal ~msg:"the mapped memory's frees" int 1 (frees po at)

(* Two borrows on one device that race to map the same memory leave one mapping,
   and the memory goes back to its driver after the other is given back. The
   second borrow runs inside the first one's map, at Polled's probe of it. *)
let test_raced_maps () =
  let o, po = P.open_ "memory:raced-owner" in
  let c, pc = P.open_ "memory:raced-mapper" in
  let[@inline never] [@local never] mapped () =
    let m = B.create o (4 * kib) in
    P.before pc "map_peer" (fun () -> ignore (Option.get (B.borrow c m)));
    ignore (Option.get (B.borrow c m));
    (Support.at m, ref (Some m))
  in
  let at, held = mapped () in
  equal ~msg:"the maps, raced" int 2
    (List.length (List.filter (( = ) "map_peer") (P.log pc)));
  held := None;
  collect o;
  Rig.set_budget o 0;
  equal ~msg:"frees of the memory" int 1 (frees po at);
  equal ~msg:"the mapper's regions once it went back" (list int) []
    (P.outstanding pc)

(* A device closed while a borrow on another domain maps memory for it gives the
   mapping back, and the memory goes back to its driver once. The borrow's
   locate of the mapping waits at Polled's locate gate while the close runs. *)
let test_close_beside_borrow () =
  let o, po = P.open_ "memory:borrow-owner" in
  let d, pd = P.open_ "memory:borrow-mapper" in
  let[@inline never] [@local never] made () =
    let m = B.create o (4 * kib) in
    (Support.at m, ref (Some m))
  in
  let at, held = made () in
  P.gate_locates pd;
  let borrower =
    Domain.spawn (fun () ->
        match B.borrow d (Option.get !held) with
        | Some _ -> "borrowed"
        | None -> "none"
        | exception Rig.Lost _ -> "lost")
  in
  Support.await "the borrow's locate at the gate" (fun () -> P.locaters pd = 1);
  Rig.close d;
  settle [ d ];
  P.open_locates pd;
  equal ~msg:"the borrow" string "lost" (Domain.join borrower);
  held := None;
  collect o;
  Rig.set_budget o 0;
  settle [ d; o ];
  equal ~msg:"the mapper's regions" (list int) [] (P.outstanding pd);
  equal ~msg:"the memory's frees" int 1 (frees po at)

(* Memory two devices map is freed in another domain, whose give-back of one
   mapping waits at that mapper's free gate while it holds the other's mapping
   too. Both gates close first and the other's opens once one holds, so the test
   needs no order of the two. The other mapper meanwhile closes: nothing raises
   its loss, every region goes back, and the memory is freed once. *)
let test_mapper_beside_free () =
  let o, po = P.open_ "memory:outlived-owner" in
  let a, pa = P.open_ "memory:outlived-a" in
  let b, pb = P.open_ "memory:outlived-b" in
  let map d m =
    let s = Sub.make d [| Support.touching [| Sub.read |] |] in
    Rig.Point.wait (submit ~args:one s ~buffers:[| Option.get (B.borrow d m) |])
  in
  let[@inline never] [@local never] mapped () =
    let m = B.create o (4 * kib) in
    map a m;
    map b m;
    (Support.at m, ref (Some m))
  in
  let at, held = mapped () in
  P.gate_frees pa;
  P.gate_frees pb;
  let freer =
    Domain.spawn (fun () ->
        held := None;
        match
          collect o;
          Rig.set_budget o 0
        with
        | () -> "freed"
        | exception Rig.Lost (d', _) -> Rig.name d' ^ " lost")
  in
  Support.await "an unmap at a gate" (fun () -> P.freers pa + P.freers pb = 1);
  let gated, other, po' =
    if P.freers pa = 1 then (pa, b, pb) else (pb, a, pa)
  in
  P.open_frees po';
  Rig.close other;
  settle [ other ];
  P.open_frees gated;
  equal ~msg:"the memory's free" string "freed" (Domain.join freer);
  settle [ o; a; b ];
  equal ~msg:"the closed mapper's regions" (list int) [] (P.outstanding po');
  mem ~msg:"the held mapping's calls" string "unmap" (P.log gated);
  equal ~msg:"the memory's frees" int 1 (frees po at)

(* Idle memory *)

(* Cached memory that no allocation takes through an epoch's length of whole
   major cycles of the collector returns at the allocation that ends the epoch
   in which it reached that age (Rig.set_cache_epoch): more than one and at
   most two epochs after it entered the cache, when an allocation runs at every
   cycle. A tick ends a cycle with [Gc.major],
   then allocates on the host. A pass ends cycles and allocates nothing, so the
   take after it can be the allocation that ends an epoch. The collector also
   ends cycles on its own now and then, after which an allocation may not run at
   once: the bound on how long memory stays then holds only for memory cached
   once every cycle since has been a tick's. *)

let epoch = 3
let idle_sizes = [ 4 * kib; 8 * kib ]
let cycles () = (Gc.quick_stat ()).major_collections

(* The cycles that ticks ended, in every world. *)
let ticked = ref 0

(* The cycles ended when the last call that may allocate returned, in every
   world. *)
let allocated_at = ref 0

(* What a call saw: the cycles ended when it began and when it returned, the
   cycles ended that no tick ended at those two times, the cycles ended since
   the last call that may allocate when it began, the regions the driver freed
   since the world's last call and before this one, those it freed in this one,
   the address of the memory a take took and whether the driver made it, and the
   world's allocated bytes after it. An allocation on any device returns every
   device's idle memory, so a world's driver also frees between the world's
   calls, in other worlds' allocations. *)
type seen = {
  from : int;
  until : int;
  unticked : int * int;
  quiet : int;
  earlier : int list;
  freed : int list;
  taken : (int * bool) option;
  bytes : int;
}

let pp_regions =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
    (fun ppf at -> Format.fprintf ppf "%#x" at)

let pp_seen ppf s =
  Format.fprintf ppf
    "cycles %d to %d, unticked %d to %d, quiet %d, freed [%a] before and [%a] \
     in it%a, %d bytes"
    s.from s.until (fst s.unticked) (snd s.unticked) s.quiet pp_regions
    s.earlier pp_regions s.freed
    (Format.pp_print_option (fun ppf (at, made) ->
         Format.fprintf ppf ", took %#x%s" at (if made then " made" else "")))
    s.taken s.bytes

let seen = Testable.make ~pp:pp_seen ~equal:( = )

(* A world's device, with the count of its driver's frees at the end of the
   world's last call. *)
type idle_system = {
  dev : Rig.t;
  polled : P.t;
  base : int;
  restore : int;
  mutable held : B.t list;
  mutable frees : int;
}

let idle_names = Atomic.make 0

let open_idle () =
  let dev, polled =
    P.open_
      (Printf.sprintf "memory:idle-%d" (Atomic.fetch_and_add idle_names 1))
  in
  let restore = Rig.set_cache_epoch epoch in
  allocated_at := cycles ();
  {
    dev;
    polled;
    base = Rig.allocated dev;
    restore;
    held = [];
    frees = List.length (P.frees polled);
  }

let close_idle w =
  Rig.close w.dev;
  ignore (Rig.set_cache_epoch w.restore : int)

(* The regions of [frees], the driver's frees in order, from the [first]th to
   before the [last]th. *)
let regions frees first last =
  List.filteri (fun i _ -> first <= i && i < last) frees |> List.map fst

let observe w ~allocates f =
  let from = cycles () in
  let unticked = from - !ticked in
  let quiet = from - !allocated_at in
  let known = List.length (P.frees w.polled) in
  let taken = f () in
  let until = cycles () in
  if allocates then allocated_at := until;
  let frees = P.frees w.polled in
  let last = List.length frees in
  let earlier = regions frees w.frees known in
  w.frees <- last;
  {
    from;
    until;
    unticked = (unticked, until - !ticked);
    quiet;
    earlier;
    freed = regions frees known last;
    taken;
    bytes = Rig.allocated w.dev - w.base;
  }

let tick_system w n =
  let seen = ref [] in
  for _ = 1 to n do
    let tick () =
      Gc.major ();
      ignore (Sys.opaque_identity (B.create Rig.host 64));
      incr ticked;
      None
    in
    seen := observe w ~allocates:true tick :: !seen
  done;
  List.rev !seen

let pass_system w n =
  observe w ~allocates:false (fun () ->
      for _ = 1 to n do
        Gc.major ()
      done;
      None)

let take_system w n =
  observe w ~allocates:true (fun () ->
      let made = List.length (P.allocs w.polled) in
      let b = B.create w.dev n in
      w.held <- b :: w.held;
      Some (Support.at b, List.length (P.allocs w.polled) > made))

(* Frees the buffer over [at], then drains its device, which caches the
   memory. *)
let give_system w at =
  observe w ~allocates:false (fun () ->
      let b = List.find (fun b -> Support.at b = at) w.held in
      w.held <- List.filter (fun b' -> b' != b) w.held;
      equal ~msg:"the free" bool true (B.free b);
      ignore (Sys.opaque_identity (B.create w.dev 0));
      None)

let use_system w n =
  let take = take_system w n in
  [ take; give_system w (fst (Option.get take.taken)) ]

(* The reference: the cached memory, with the cycles of the call that cached it,
   the buffers held, the cycle at which the driver made each address, the
   unticked cycles after the last call, and the cycle from which every cycle has
   been a tick's. *)
type kept = { at : int; size : int; entered : int * int }

type idle = {
  mutable cached : kept list;
  mutable live : (int * int) list;
  mutable made : (int * int) list;
  mutable last : int option;
  mutable steady : int;
}

let idle_world : (idle, idle_system) abstract = abstract "w" ~release:close_idle
let held = among int idle_world (fun m -> List.map fst m.live)

let idle_bytes m =
  List.fold_left (fun n (_, size) -> n + size) 0 m.live
  + List.fold_left (fun n e -> n + e.size) 0 m.cached

(* Each region the driver freed by cycle [by] was cached memory that stayed
   through an epoch's length of whole cycles: the cycle it entered in, then
   [epoch] more, ended. A key's memory that entered the cache later may stay. *)
let returned m ~by ats =
  let sizes =
    List.map
      (fun at ->
        match List.find_opt (fun e -> e.at = at) m.cached with
        | None -> failf "the driver freed %#x, which is not cached" at
        | Some e ->
            at_least ~msg:"cycles a returned region stayed cached" int
              ~than:(epoch + 1)
              (by - fst e.entered);
            m.cached <- List.filter (fun e -> e.at <> at) m.cached;
            e.size)
      ats
  in
  classify "memory of a size returned while some stays"
    (List.exists (fun n -> List.exists (fun e -> e.size = n) m.cached) sizes)

(* What the driver freed between the world's calls, by the call's first cycle. A
   cycle that no tick ended, before the call or in it, may leave a cycle up to
   the call's end with no allocation. *)
let follow m s =
  let before, after = s.unticked in
  if m.last <> Some before || before <> after then m.steady <- s.until + 1;
  m.last <- Some after;
  cover "cached memory returned between a world's calls" (s.earlier <> []);
  returned m ~by:s.from s.earlier

(* What the driver freed in an allocation, by its last cycle. *)
let follow_in m s =
  cover "cached memory returned in an allocation" (s.freed <> []);
  returned m ~by:s.until s.freed

(* A call that allocates nothing returns nothing. *)
let returns_none s =
  equal ~msg:"regions a call that allocates nothing freed" (list int) [] s.freed

(* After an allocation at the end of [s], memory cached once every cycle had
   been a tick's has stayed less than two epochs. *)
let not_late m s =
  let bound = List.filter (fun e -> snd e.entered >= m.steady) m.cached in
  cover "cached memory bound to two epochs" (bound <> []);
  List.iter
    (fun e ->
      less ~msg:"cycles a region stays cached" int ~than:(2 * epoch)
        (s.until - snd e.entered))
    bound

let check_bytes m s =
  equal ~msg:"the allocated bytes" int (idle_bytes m) s.bytes

(* A take reuses cached memory of its size if there is any when it begins, which
   the driver does not make, and otherwise the driver makes it: a take that ends
   an epoch looks in the cache before memory returns. Past an epoch of cycles
   since the last allocation, the take ends one. *)
let take_model m n s =
  follow m s;
  let at, made = Option.get s.taken in
  let ready = List.filter (fun e -> e.size = n) m.cached in
  let born = List.assoc_opt at m.made in
  cover "memory cached over two epochs ago taken again"
    (ready <> []
    && match born with Some c -> s.until - c >= 2 * epoch | None -> false);
  cover "cached memory taken by an allocation that ends an epoch"
    (ready <> [] && s.quiet >= epoch);
  if ready = [] then begin
    equal ~msg:"the driver made the memory" bool true made;
    m.made <- (at, s.until) :: List.remove_assoc at m.made
  end
  else begin
    equal ~msg:"the driver made the memory" bool false made;
    mem ~msg:"the memory taken" int at (List.map (fun e -> e.at) ready);
    m.cached <- List.filter (fun e -> e.at <> at) m.cached
  end;
  m.live <- (at, n) :: m.live;
  follow_in m s;
  not_late m s;
  check_bytes m s

(* A give caches the memory. *)
let give_model m at s =
  follow m s;
  returns_none s;
  let size = List.assoc at m.live in
  m.live <- List.remove_assoc at m.live;
  m.cached <- { at; size; entered = (s.from, s.until) } :: m.cached;
  check_bytes m s

let tick_model m s =
  follow m s;
  follow_in m s;
  not_late m s;
  check_bytes m s

let pass_model m s =
  follow m s;
  returns_none s;
  check_bytes m s

let outcome = function Ok x -> x | Error e -> raise e

let idle_commands =
  let sizes =
    Gen.with_pp
      (fun ppf n -> Format.fprintf ppf "%d bytes" n)
      (Gen.of_list idle_sizes)
  in
  let ticks =
    Gen.with_pp
      (fun ppf n -> Format.fprintf ppf "%d ticks" n)
      (Gen.int_range 1 (2 * epoch))
  in
  let cycles_drawn =
    Gen.with_pp
      (fun ppf n -> Format.fprintf ppf "%d cycles" n)
      (Gen.int_range 1 (2 * epoch))
  in
  (* Listed twice, to be drawn twice as often: a take of memory cached over an
     epoch ago needs a use, cycles, and another use of its size. *)
  let use =
    command "use"
      (idle_world ^-> sizes @-> judges (list seen))
      (fun m n r ->
        match outcome r with
        | [ take; give ] ->
            take_model m n take;
            give_model m (fst (Option.get take.taken)) give
        | calls -> failf "a use saw %d calls" (List.length calls))
      use_system
  in
  [
    command "open"
      (Gen.unit @-> makes idle_world)
      (fun () ->
        { cached = []; live = []; made = []; last = None; steady = max_int })
      open_idle;
    command "take"
      (idle_world ^-> sizes @-> judges seen)
      (fun m n r -> take_model m n (outcome r))
      take_system;
    command "give"
      (idle_world ^-> held ^-> judges seen)
      (fun m at r -> give_model m at (outcome r))
      give_system;
    use;
    use;
    command "tick"
      (idle_world ^-> ticks @-> judges (list seen))
      (fun m n r ->
        let calls = outcome r in
        equal ~msg:"the ticks seen" int n (List.length calls);
        List.iter (tick_model m) calls)
      tick_system;
    command "pass"
      (idle_world ^-> cycles_drawn @-> judges seen)
      (fun m _ r -> pass_model m (outcome r))
      pass_system;
  ]

(* Runs [f d p] on a new device [d] with its driver [p], under epochs of one
   cycle. Only allocations end epochs, so the tests below do not depend on when
   the collector ends cycles of its own. *)
let with_short_epochs name f =
  let d, p = P.open_ name in
  let restore = Rig.set_cache_epoch 1 in
  let finally () =
    Rig.close d;
    ignore (Rig.set_cache_epoch restore : int)
  in
  Fun.protect ~finally (fun () -> f d p)

(* Frees [b], then drains its device [d], which caches the memory. *)
let cache_buffer d b =
  equal ~msg:"the free" bool true (B.free b);
  ignore (Sys.opaque_identity (B.create d 0))

(* Under epochs of one cycle, ends one: [Gc.major], then an allocation. *)
let end_epoch () =
  Gc.major ();
  ignore (Sys.opaque_identity (B.create Rig.host 64))

(* Of a size's cached memory, what no allocation took through an epoch's length
   of whole cycles returns at the allocation that ends the epoch, and what
   entered the cache during the epoch stays. *)
let test_idle_oldest () =
  with_short_epochs "memory:idle-oldest" @@ fun d p ->
  let a = B.create d (4 * kib) and b = B.create d (4 * kib) in
  let at_a = Support.at a in
  cache_buffer d a;
  end_epoch ();
  cache_buffer d b;
  let known = List.length (P.frees p) in
  end_epoch ();
  let frees = P.frees p in
  equal ~msg:"regions the epoch's end freed" (list int) [ at_a ]
    (regions frees known (List.length frees))

(* An allocation that ends an epoch takes the memory of its size that no
   allocation took through the epoch's length, which then neither returns nor
   is made again. *)
let test_idle_taken () =
  with_short_epochs "memory:idle-taken" @@ fun d p ->
  let a = B.create d (4 * kib) in
  let at_a = Support.at a in
  cache_buffer d a;
  end_epoch ();
  Gc.major ();
  let allocs = List.length (P.allocs p) and frees = List.length (P.frees p) in
  let b = B.create d (4 * kib) in
  equal ~msg:"the memory taken" int at_a (Support.at b);
  equal ~msg:"the driver's allocations" int allocs (List.length (P.allocs p));
  equal ~msg:"the driver's frees" int frees (List.length (P.frees p))

(* Budgets *)

(* A host buffer counts its whole words of the C library's memory, at least 16
   bytes where it is not empty, and up to 112 more where it starts on 128 bytes;
   on Windows one that starts on a page, from [paged_from], counts a page of 4
   KiB less 16 more. Once collected it counts nothing: the host keeps a large
   one for reuse, which {!Rig.allocated} leaves out. *)
let host_slack n = if Sys.win32 && n >= paged then (4 * kib) - 16 else 112

let whole n =
  if n = 0 then 0 else Int.max 16 ((n + Rig.word - 1) / Rig.word * Rig.word)

let held_law n =
  cover_sizes n;
  Gc.full_major ();
  let before = Rig.allocated Rig.host in
  let held =
    (fun () ->
      let b = B.create Rig.host n in
      let held = Rig.allocated Rig.host in
      ignore (Sys.opaque_identity b);
      held)
      ()
  in
  at_least ~msg:"live" int ~than:(before + whole n) held;
  at_most ~msg:"live" int ~than:(before + whole n + host_slack n) held;
  Gc.full_major ();
  Gc.full_major ();
  equal ~msg:"collected" int before (Rig.allocated Rig.host)

(* On a device whose memory the host does not address, pinned memory is host
   memory: it counts in the host's budget, not the device's. *)
let test_pinned () =
  let d, p = P.open_ ~host_visible:false "memory:pinned" in
  Rig.set_budget d 0;
  equal int (4 * kib) (B.length (B.create ~memory:Pinned d (4 * kib)));
  equal allocs [ (Rig.Pinned, 4 * kib, true) ] (P.allocs p);
  raises_match (out_of_memory d 1) (fun () -> B.create d 1);
  let n = 1 lsl 40 in
  with_host_budget n (fun () ->
      raises_match
        (out_of_memory d (n + 1))
        (fun () -> B.create ~memory:Pinned d (n + 1)));
  equal ~msg:"asked of the driver" int 1 (List.length (P.allocs p))

(* Mapped memory counts in its device's budget: a buffer of it adds its bytes to
   the device's allocated bytes, and one past the budget raises Out_of_memory,
   asking the driver nothing. *)
let test_mapped_budget () =
  let d, _ = P.open_ ~host_visible:false "memory:mapped-budget" in
  let before = Rig.allocated d in
  let b = B.create ~memory:Mapped d (4 * kib) in
  equal ~msg:"the device's allocated bytes" int
    (before + (4 * kib))
    (Rig.allocated d);
  ignore (Sys.opaque_identity b);
  let d', p' = P.open_ ~host_visible:false "memory:mapped-over" in
  Rig.set_budget d' (4 * kib);
  raises_match
    (out_of_memory d' (8 * kib))
    (fun () -> B.create ~memory:Mapped d' (8 * kib));
  equal ~msg:"asked of the driver" allocs [] (P.allocs p')

(* A budget counts each buffer by its whole words of 4 bytes ({!Rig.word}): a
   5-byte buffer holds 8 bytes, 5 bytes do not fit in 7, and 9 bytes of Mapped
   memory, 12 in words, do not fit in a budget of 10. *)
let test_budget_words () =
  let d, p = P.open_ ~host_visible:false "memory:budget-words" in
  let before = Rig.allocated d in
  let b = B.create d 5 in
  equal ~msg:"a 5-byte buffer" int (before + 8) (Rig.allocated d);
  equal allocs [ (Rig.Device, 8, true) ] (P.allocs p);
  ignore (Sys.opaque_identity b);
  let d', _ = P.open_ ~host_visible:false "memory:budget-words-7" in
  Rig.set_budget d' 7;
  raises_match (out_of_memory d' 5) (fun () -> B.create d' 5);
  let d'', p'' = P.open_ ~host_visible:false "memory:budget-words-10" in
  Rig.set_budget d'' 10;
  raises_match (out_of_memory d'' 9) (fun () -> B.create ~memory:Mapped d'' 9);
  equal ~msg:"asked of the driver" allocs [] (P.allocs p'')

(* Two allocations race for a budget's last room: one is held inside its
   driver's alloc, on another domain, while this domain asks for the same room.
   The held one took the room before it asked the driver, so this one is
   refused. A library that took the room only after the driver answered would
   let this one in: Polled's hook runs once, so it would not hang. A held
   allocation that returns without asking the driver fails the test with its
   outcome. *)
let per = 4 * kib

let test_last_room () =
  let d, p = P.open_ "memory:last-room" in
  Rig.set_budget d (2 * per);
  let first = B.create d per in
  let lock = Mutex.create () and moved = Condition.create () in
  let inside = ref false and go = ref false in
  P.before p "alloc" (fun () ->
      Mutex.protect lock (fun () ->
          inside := true;
          Condition.broadcast moved;
          while not !go do
            Condition.wait moved lock
          done));
  let returned = ref false in
  let held =
    Domain.spawn (fun () ->
        let outcome =
          match B.create d per with
          | b -> Ok (B.length b)
          | exception e -> Error (Printexc.to_string e)
        in
        Mutex.protect lock (fun () ->
            returned := true;
            Condition.broadcast moved);
        outcome)
  in
  let reached =
    Mutex.protect lock (fun () ->
        while not (!inside || !returned) do
          Condition.wait moved lock
        done;
        !inside)
  in
  if not reached then
    failf "the held allocation returned %s without asking the driver"
      (match Domain.join held with
      | Ok n -> Printf.sprintf "a buffer of %d bytes" n
      | Error e -> e);
  let release () =
    Mutex.protect lock (fun () ->
        go := true;
        Condition.broadcast moved)
  in
  Fun.protect ~finally:release (fun () ->
      raises_match ~msg:"the racing allocation" (out_of_memory d per) (fun () ->
          B.create d per));
  equal ~msg:"the held allocation" (result int string) (Ok per)
    (Domain.join held);
  ignore (Sys.opaque_identity first)

(* Pace *)

(* Dropped buffers of many budgets never force a collection: the collector is
   paced by the device's memory and finds them before the budget runs out.
   Beside a live heap of 64 MiB, the runtime's own pace, [custom_major_ratio] /
   150 of the heap, would bring a cycle once per about 19 MiB of buffers, more
   than four budgets: only a pace by the device's room collects in time. The
   pace holds once the collector runs. A fresh process's heap is small, and
   OCaml's runtime starts marking only after [small_heap_limit] words of work
   since its last sweep, while a buffer brings at most one cycle's work of that
   heap: the first budget may fill before the first cycle marks, and a ladder's
   round collects. One uncounted run takes that start. *)
let forced () = (Gc.quick_stat ()).forced_major_collections

let unforced ?heap d =
  let budget = 4 * mib in
  Rig.set_budget d budget;
  let run () =
    for _ = 1 to 20 * 16 do
      ignore (Sys.opaque_identity (B.create d (budget / 16)))
    done
  in
  run ();
  let before = forced () in
  run ();
  ignore (Sys.opaque_identity heap);
  equal ~msg:"forced collections" int 0 (forced () - before)

let test_paced () =
  let heap = Array.make (8 * mib) 0. in
  unforced ~heap (fst (P.open_ "memory:paced"))

(* A software device nearing its budget still collects in time: dropped buffers
   of 20 budgets of 4 MiB, a budget no larger than the floor of host memory's
   pace, never force a collection. One uncounted run takes a fresh heap's start,
   as in [test_paced]. *)
let test_paced_memory_budget () =
  unforced (Result.get_ok (Rig.software "memory:paced-budget"))

(* A device whose memory the host does not address paces at its room alone:
   dropped buffers of 20 budgets of 4 MiB never force a collection. *)
let test_paced_hidden () =
  unforced (fst (P.open_ ~host_visible:false "memory:paced-hidden"))

(* Major cycles over [k] dropped buffers of a MiB on [d], the host by default,
   each held across a minor collection that promotes it, as a buffer that
   outlives the minor heap is. *)
let promoted_cycles ?(d = Rig.host) k =
  let before = (Gc.quick_stat ()).major_collections in
  for _ = 1 to k do
    let b = B.create d mib in
    Gc.minor ();
    ignore (Sys.opaque_identity b)
  done;
  Float.of_int ((Gc.quick_stat ()).major_collections - before)

(* The least work, in words, a major cycle of OCaml 5.5's runtime does before it
   marks: [small_heap_limit]. *)
let small_heap_limit = 262_144

(* The margin a cycle-per-bound assertion allows: the runtime's work per cycle
   varies with what its heap holds. *)
let margin = 1.5

(* The collector's share of the heap's bytes and [live] more:
   [custom_major_ratio] / 150 of them. *)
let share live =
  let words = (Gc.quick_stat ()).heap_words in
  let bytes = Float.of_int ((words * (Sys.word_size / 8)) + live) in
  bytes *. Float.of_int (Gc.get ()).custom_major_ratio /. 150.

(* The floor of the major pace: the larger of 4 MiB and half the host's
   last-level cache. *)
let pace_floor () =
  let cache = Option.value (Rig.cache_bytes Rig.host) ~default:0 in
  Float.of_int (Int.max (cache / 2) (4 * mib))

(* The bound of the major pace at the current heap for buffers of [f] bytes, 0
   by default, with [live] bytes of buffers: the collector's share of both, at
   least [pace_floor] and three buffers. *)
let pace_bound ?(f = 0) live =
  Float.max (Float.max (pace_floor ()) (share live)) (3. *. Float.of_int f)

(* The cycles a count of [cycles_per_mib] spans. *)
let counted_cycles = 4

(* Major cycles per MiB of dropped buffers of [size] bytes, a MiB by default, on
   [d], the host by default, each MiB of them promoted, from a compacted heap
   beside [small_heap_limit] live words and [live] bytes of buffers held live, 0
   by default. The runtime estimates a cycle's work from the heap's size, as if
   [space_overhead] said its live share, and a cycle does the work of its live
   blocks only: a heap that earlier tests left mostly free ends cycles sooner.
   One of 2 million words, a 64th of them live, ended one per two buffers on the
   M1 Max. Compacted, the heap holds its live blocks alone. The live words keep
   the least work from dominating a cycle, which would hide a pace too fast.

   The count runs from the end of one cycle to the end of [counted_cycles] more,
   so no cycle is under way at either end. A fixed run of buffers counts 0 or 1
   cycles where it spans about one bound, as 256 MiB does on a host whose
   last-level cache is 480 MiB, by where the first cycle starts. The drops stop
   after [margin] times the bytes the count would span at a cycle per
   [pace_bound live]: a pace that slow gives the cycles ended by then. *)
let cycles_per_mib ?(d = Rig.host) ?(size = mib) ?(live = 0) () =
  let words = Array.make small_heap_limit 0 in
  Gc.compact ();
  let per = pace_bound live in
  let spans = Float.of_int (counted_cycles + 1) *. per /. Float.of_int mib in
  let most = Float.to_int (Float.ceil (margin *. spans)) in
  let ended () = (Gc.quick_stat ()).major_collections in
  let dropped = ref 0 in
  let drop_until stop =
    while (not (stop ())) && !dropped < most do
      let b = Array.init (mib / size) (fun _ -> B.create d size) in
      Gc.minor ();
      ignore (Sys.opaque_identity b);
      incr dropped
    done
  in
  let start = ended () in
  drop_until (fun () -> ended () > start);
  let first = ended () and from = !dropped in
  drop_until (fun () -> ended () - first >= counted_cycles);
  ignore (Sys.opaque_identity words);
  if !dropped = from then 0.
  else Float.of_int (ended () - first) /. Float.of_int (!dropped - from)

(* The message of a count of [cycles_per_mib], with the heap it ran beside. *)
let rate_msg () =
  Printf.sprintf "cycles per MiB, beside a heap of %d words"
    (Gc.quick_stat ()).heap_words

(* Runs [f] with [custom_major_ratio] at 1, then restores it. At a ratio of 1
   the heap's own pace would bring a cycle per few buffers. *)
let at_ratio_one f =
  let was = (Gc.get ()).custom_major_ratio in
  Gc.set { (Gc.get ()) with custom_major_ratio = 1 };
  Fun.protect
    ~finally:(fun () -> Gc.set { (Gc.get ()) with custom_major_ratio = was })
    f

(* At a small heap, compacted, dropped host buffers bring a major cycle at most
   once per 4 MiB, the least that half the last-level cache is. *)
let test_paced_host () =
  let rate = cycles_per_mib () in
  at_most ~msg:(rate_msg ()) float_exact ~than:(margin /. 4.) rate

(* A software device's memory is the host's: with a budget that leaves it room,
   beside a compacted heap, its dropped buffers bring a major cycle at most once
   per half the host's last-level cache or 4 MiB, whichever is more, as host
   buffers do, whatever [custom_major_ratio] says of the heap. At a ratio of 1,
   the heap's and the device's share would bring a cycle per buffer. *)
let test_paced_software () =
  let d = Result.get_ok (Rig.software "memory:paced-floor") in
  let floor = pace_floor () in
  let rate = at_ratio_one (fun () -> cycles_per_mib ~d ()) in
  at_most ~msg:(rate_msg ()) float_exact
    ~than:(margin *. Float.of_int mib /. floor)
    rate

(* A device's cache is not live memory: dropped buffers of a software device
   bring major cycles beside 512 MiB of other sizes in its cache as often as
   beside none, give or take half again. Counted as live, the cache would raise
   the pace's bound by [custom_major_ratio] / 150 of its bytes, about 150 MiB at
   the default, and bring them several times less often, so that dropped results
   wait while new ones are allocated afresh. *)
let test_paced_beside_cache () =
  let d = Result.get_ok (Rig.software "memory:paced-cache") in
  let usual = cycles_per_mib ~d () in
  let held, beside =
    Fun.protect ~finally:(fun () -> Rig.free_cache d) @@ fun () ->
    for i = 1 to 64 do
      ignore (Sys.opaque_identity (B.create d ((8 * mib) + (i * 16 * kib))))
    done;
    Gc.full_major ();
    ignore (Sys.opaque_identity (B.create d 0));
    let beside = cycles_per_mib ~d () in
    (Rig.allocated d, beside)
  in
  at_least ~msg:"the bytes free_cache returned" int ~than:(512 * mib)
    (held - Rig.allocated d);
  at_least ~msg:"cycles per MiB beside the cache" float_exact
    ~than:(usual /. margin) beside

(* Small dropped host buffers that reach the major heap pace cycles as large
   ones do: at a small heap, compacted, at most once per 4 MiB, whatever
   [custom_major_ratio] says of the heap. Buffers of 8 KiB, each MiB of them
   held across a minor collection that promotes it, counted as [cycles_per_mib]
   counts. *)
let test_paced_host_small () =
  let rate = at_ratio_one (fun () -> cycles_per_mib ~size:(8 * kib) ()) in
  at_most ~msg:(rate_msg ()) float_exact ~than:(margin /. 4.) rate

(* A larger minor heap leaves the major pace as it was: promoted dropped buffers
   of a MiB bring cycles at a minor heap of 64 MiB, past half the last-level
   cache, as often as at the default, give or take half again. A bound raised to
   the minor heap would bring them several times less often. *)
let test_paced_minor_heap () =
  let cycles () = cycles_per_mib () in
  let usual = cycles () in
  let was = (Gc.get ()).minor_heap_size in
  Gc.set { (Gc.get ()) with minor_heap_size = 8 * mib };
  let raised =
    Fun.protect
      ~finally:(fun () -> Gc.set { (Gc.get ()) with minor_heap_size = was })
      cycles
  in
  at_least ~msg:"cycles per MiB at a minor heap of 64 MiB" float_exact
    ~than:(usual /. margin) raised

(* A refused allocation leaves the pace as it was: its bytes were never a
   buffer's, so they count in no bound, and dropped buffers bring cycles after
   it as often as before it. *)
let test_paced_refused () =
  let usual = cycles_per_mib () in
  let refused = 1 lsl 60 in
  raises_match (out_of_memory Rig.host refused) (fun () ->
      B.create Rig.host refused);
  at_least ~msg:"cycles per MiB dropped after the refusal" float_exact
    ~than:(usual /. margin) (cycles_per_mib ())

(* Live host buffers raise the bound as heap bytes do: beside 256 MiB of them
   and a compacted heap, dropped buffers bring a cycle at most once per
   [custom_major_ratio] / 150 of the heap's and their bytes, about 75 MiB.
   Without the live term, cycles would come once per half the last-level cache,
   more often on any host whose last level is under about 100 MiB. *)
let test_paced_host_live () =
  let held = 256 * mib in
  let live = B.create Rig.host held in
  let rate = cycles_per_mib ~live:held () in
  let share = share held in
  ignore (Sys.opaque_identity live);
  at_most ~msg:(rate_msg ()) float_exact
    ~than:(margin *. Float.of_int mib /. share)
    rate

(* At a large heap, compacted, cycles come at most once per the collector's
   share of the heap, [custom_major_ratio] / 150 of its bytes. *)
let test_paced_host_heap () =
  let heap = Array.make (16 * mib) 0. in
  let rate = cycles_per_mib () in
  let share = share 0 in
  ignore (Sys.opaque_identity heap);
  at_most ~msg:(rate_msg ()) float_exact
    ~than:(margin *. Float.of_int mib /. share)
    rate

(* Buffers of a MiB whose bytes are 8 [bound]s, and at least 256: a test that
   asks for a cycle per bound counts the cycles that end, so its drops span
   several bounds. The floor of a host whose last-level cache is large is large:
   half of the 480 MiB that a CI runner's processor states. *)
let mibs_over bound =
  Int.max 256 (Float.to_int (Float.ceil (8. *. bound /. Float.of_int mib)))

(* A large dropped host buffer the minor heap still holds returns at a minor
   collection and brings an eighth of a major cycle's work: beside 64 MiB live,
   256 dropped buffers of a MiB bring cycles at about an eighth of their bytes
   over the bound, give or take [margin], and one more under way at the start.
   The minor collection that the buffer crossing each bound brings runs before
   its birth, so none is promoted; a buffer in the major heap from birth would
   bring eight times that. The bytes held of them stay within the bound. *)
let test_paced_host_young () =
  let heap = Array.make (8 * mib) 0. in
  Gc.full_major ();
  let bound = pace_bound 0 in
  let mib' = Float.of_int mib in
  let made = 256. *. mib' in
  let base = Rig.allocated Rig.host in
  let before = (Gc.quick_stat ()).major_collections in
  let peak = ref 0 in
  for _ = 1 to 256 do
    ignore (Sys.opaque_identity (B.create Rig.host mib));
    peak := Int.max !peak (Rig.allocated Rig.host - base)
  done;
  let cycles = (Gc.quick_stat ()).major_collections - before in
  ignore (Sys.opaque_identity heap);
  at_most ~msg:"major cycles over 256 MiB dropped young" float_exact
    ~than:((margin *. made /. bound /. 8.) +. 1.)
    (Float.of_int cycles);
  at_most ~msg:"bytes of dropped buffers held at once" float_exact
    ~than:((margin *. bound) +. (2. *. mib'))
    (Float.of_int !peak)

(* A [custom_minor_max_size] of 0 keeps every buffer out of the minor heap: a
   buffer of a MiB then brings its whole bytes to the major pace at birth, a
   cycle per bound's bytes at least, give or take a factor of two. *)
let test_paced_host_major () =
  let heap = Array.make (8 * mib) 0. in
  let was = (Gc.get ()).custom_minor_max_size in
  Gc.set { (Gc.get ()) with custom_minor_max_size = 0 };
  let cycles, k, bound =
    Fun.protect
      ~finally:(fun () ->
        Gc.set { (Gc.get ()) with custom_minor_max_size = was })
      (fun () ->
        Gc.full_major ();
        let bound = pace_bound 0 in
        let k = mibs_over bound in
        let before = (Gc.quick_stat ()).major_collections in
        for _ = 1 to k do
          ignore (Sys.opaque_identity (B.create Rig.host mib))
        done;
        (Float.of_int ((Gc.quick_stat ()).major_collections - before), k, bound))
  in
  ignore (Sys.opaque_identity heap);
  at_least
    ~msg:
      (Printf.sprintf "major cycles over %d MiB in the major heap from birth" k)
    float_exact
    ~than:(Float.of_int (k * mib) /. bound /. 2.)
    cycles

(* A large host buffer that the minor heap promotes still counts in full: beside
   64 MiB live, promoted dropped buffers of a MiB bring at least one cycle per
   bound's bytes, give or take a factor of two. Counting less of them than their
   bytes would bring cycles later or never, and hold more memory unreturned. *)
let test_paced_host_promoted () =
  let heap = Array.make (8 * mib) 0. in
  Gc.full_major ();
  let bound = pace_bound 0 in
  let k = mibs_over bound in
  let cycles = promoted_cycles k in
  ignore (Sys.opaque_identity heap);
  at_least
    ~msg:(Printf.sprintf "major cycles over %d MiB promoted and dropped" k)
    float_exact
    ~than:(Float.of_int (k * mib) /. bound /. 2.)
    cycles

(* A host buffer found live by a cycle and dropped afterwards returns although
   what follows dies young: nothing but a major cycle returns it, and each young
   buffer brings an eighth of its share of one, so churn past eight bounds,
   twice over, brings it back. *)
let test_paced_host_returns () =
  let n = 64 * mib in
  Gc.full_major ();
  let before = Rig.allocated Rig.host in
  let[@inline never] [@local never] hold () =
    let b = B.create Rig.host n in
    Gc.full_major ();
    ignore (Sys.opaque_identity b)
  in
  hold ();
  let churn = 4 * 8 * int_of_float (pace_bound n) / mib in
  for _ = 1 to churn do
    ignore (Sys.opaque_identity (B.create Rig.host mib))
  done;
  Gc.minor ();
  at_most ~msg:"host bytes held after churn past the dropped buffer" int
    ~than:(before + (n / 2))
    (Rig.allocated Rig.host)

(* The garbage law of memory the host shares, from three of rig.mli's
   statements, on one domain, where the ceiling never completes a cycle: dropped
   bytes that reach the major heap bring one cycle's work once they reach the
   bound ([pace_bound] over the bytes held live and the buffers' size), a buffer
   counting at most the bound, a dropped buffer there returns with the sweep
   after the marking that finds it, and the bytes of buffers the minor heap
   holds bring a minor collection, which returns the dropped ones, before they
   would pass the bound. A buffer reaches the major heap only once a minor
   collection its birth did not bring finds it live. Dropped buffers then hold
   at most three bounds in the major heap, or three buffers where a buffer is
   more (the one charged toward the next cycle, the one dropped while a cycle
   marks, which survives it, and the one found and waiting for the next sweep),
   one bound in the minor heap, or one buffer where that is more, and one buffer
   that a minor collection returned and no allocation has taken again. For
   buffers of f bytes and a bound B that is 3 max(B,f) + max(B,f) + f, and 4B +
   f where the bound holds three buffers. Counted as live, dropped bytes would
   raise the bound by [custom_major_ratio] / 150 of themselves, and garbage G
   would obey only G <= 3r (heap + live + G): up to 7.3 times the heap and live
   bytes at the default ratio, and without bound from twice it; the cases at
   twice the ratio are the ones that tell such a pace from this one. Each case
   holds live memory of eight floors, so that the bound is the share of the
   program's memory or three buffers, and drops buffers of a share of that
   program's share over 24 of its bounds of churn, beside a heap of 0 or 2M
   words, at the ratio or twice it. From a third of it, three buffers set the
   bound.

   The ceiling's debt holds the buffers made since a cycle last ended that no
   collection has returned, so buffers that die young leave it at the minor
   collection their bytes bring: it stays near the minor bound, three of the
   ceiling's amounts for buffers at the bound. A third kind of case drops 100
   amounts of buffers at the bound under a ceiling of 16. The eighths those
   buffers count at birth, a 24th of a cycle's work each where three buffers set
   the bound, bring a cycle per 24 c of them, c the charges a cycle takes, about
   1.3 at a large heap: a debt of every buffer made since the last cycle would
   pass 16 amounts between cycles. *)
let garbage_device = lazy (Result.get_ok (Rig.software "memory:garbage"))
let garbage_shares = [| 0.125; 0.5; 1. |]

type garbage_mode = At_ratio | Twice_ratio | At_ceiling

let garbage_cases =
  Gen.with_pp
    (fun ppf (share, words, mode) ->
      Format.fprintf ppf "buffers of %g bounds beside %d words%s"
        garbage_shares.(share) words
        (match mode with
        | At_ratio -> ""
        | Twice_ratio -> ", twice the ratio"
        | At_ceiling -> ", under a ceiling of 16"))
    Gen.(
      map
        (fun (share, words, mode) ->
          let share =
            if mode = At_ceiling then Array.length garbage_shares - 1 else share
          in
          (share, words, mode))
        (triple
           (int_range 0 (Array.length garbage_shares - 1))
           (of_list [ 0; 2 * kib * kib ])
           (of_list [ At_ratio; Twice_ratio; At_ceiling ])))

let garbage_churn d ~live ~amounts share =
  let held = B.create d live in
  let n = kib * Int.max 1 (int_of_float (share *. pace_bound live) / kib) in
  let f = Float.of_int n in
  for i = 1 to int_of_float (amounts /. share) do
    ignore (Sys.opaque_identity (dropped d n));
    let slot = Float.max (pace_bound ~f:n live) f in
    at_most
      ~msg:(Printf.sprintf "bytes dropped after %d buffers of %d" i n)
      float_exact
      ~than:((3. *. slot) +. slot +. f)
      (Float.of_int (Rig.allocated d - live))
  done;
  ignore (Sys.opaque_identity held)

let garbage_law (share, words, mode) =
  let share = garbage_shares.(share) in
  cover ~share:0.1 "below a third of the bound" (share < 1. /. 3.);
  cover ~share:0.2 "where three buffers set the bound" (share > 1. /. 3.);
  cover ~share:0.2 "beside a heap" (words > 0);
  cover ~share:0.2 "at twice the ratio" (mode = Twice_ratio);
  cover ~share:0.2 "under a ceiling of 16" (mode = At_ceiling);
  let d = Lazy.force garbage_device in
  let heap = Array.make words 0. in
  let cache = Option.value (Rig.cache_bytes Rig.host) ~default:0 in
  let live = 8 * Int.max (cache / 2) (4 * kib * kib) in
  collect d;
  Rig.free_cache d;
  let was = (Gc.get ()).custom_major_ratio in
  if mode = Twice_ratio then
    Gc.set { (Gc.get ()) with custom_major_ratio = 2 * was };
  let k, amounts = if mode = At_ceiling then (16, 100.) else (50, 24.) in
  Rig.set_ceiling k;
  let cycles = Rig.ceiling_cycles () in
  Fun.protect
    ~finally:(fun () ->
      Gc.set { (Gc.get ()) with custom_major_ratio = was };
      Rig.set_ceiling 50)
    (fun () -> garbage_churn d ~live ~amounts share);
  equal ~msg:"cycles the ceiling completed on one domain" int cycles
    (Rig.ceiling_cycles ());
  ignore (Sys.opaque_identity heap)

(* A software device's buffer that dies young costs an eighth of its share of a
   major cycle, at any heap and any size, as a host buffer does: it starts in
   the minor heap, counts an eighth of its bytes at birth, and returns at a
   minor collection, which runs before the birth of a buffer whose bytes would
   pass the bound, so that none is promoted. Over 24 of the program's bounds of
   churn, cycles stay within an eighth of the bounds, give or take [margin], and
   one more under way at the start. A buffer of a bound in the major heap from
   birth, or promoted by the minor collection its birth brings, would bring a
   third of a cycle's work each, 8 against the law's 2.5; the cases there tell
   the paces apart. The heaps are none and 2M words, compacted: a heap that
   earlier tests left mostly free ends cycles sooner ([cycles_per_mib]). *)
let young_shares = [| 1. /. 32.; 0.125; 0.5; 1. |]

let young_cases =
  Gen.with_pp
    (fun ppf (share, words) ->
      Format.fprintf ppf "buffers of %g bounds beside %d words"
        young_shares.(share) words)
    Gen.(
      pair
        (int_range 0 (Array.length young_shares - 1))
        (of_list [ 0; 2 * kib * kib ]))

let young_law (share, words) =
  let share = young_shares.(share) in
  cover ~share:0.2 "at an eighth of the bound or less" (share <= 0.125);
  cover ~share:0.2 "where three buffers set the bound" (share > 1. /. 3.);
  cover ~share:0.2 "beside a heap" (words > 0);
  let d = Lazy.force garbage_device in
  let heap = Array.make words 0. in
  collect d;
  Rig.free_cache d;
  Gc.compact ();
  let n = kib * Int.max 1 (int_of_float (share *. pace_bound 0) / kib) in
  let bound = pace_bound ~f:n 0 in
  let calls = int_of_float (24. /. share) in
  let before = (Gc.quick_stat ()).major_collections in
  for _ = 1 to calls do
    ignore (Sys.opaque_identity (B.create d n))
  done;
  let cycles = (Gc.quick_stat ()).major_collections - before in
  ignore (Sys.opaque_identity heap);
  let made = Float.of_int (calls * n) in
  at_most ~msg:"major cycles over 24 bounds dropped young" float_exact
    ~than:((margin *. made /. bound /. 8.) +. 1.)
    (Float.of_int cycles)

(* A loop that replaces its result keeps each result until the next of its size
   exists, so the minor collection that a birth brings finds the last one live
   and promotes it. The bound B holds three buffers of the size f being made,
   from rig.mli's statement, so N results bring at most N / floor(B/f) minor
   collections, beside the two that each major cycle runs, one more for a cycle
   under way at an end, and one for each minor heap of words the loop allocates
   and one more. Each minor collection promotes at most the result held, which
   counts f/B of a cycle's work, and each birth an eighth of that: major cycles
   stay within that work, give or take [margin], and one more under way at the
   start. Results near the bound without the three buffers would bring a minor
   collection at each birth and a cycle's work nearly each. Each case makes 96
   results of a share of the program's bound, beside a compacted heap of 0 or 2M
   words. From a third of it, three buffers set the bound. *)
let chain_shares = [| 0.125; 0.5; 1. |]
let chained = 96

let chain_cases =
  Gen.with_pp
    (fun ppf (share, words) ->
      Format.fprintf ppf "results of %g bounds beside %d words"
        chain_shares.(share) words)
    Gen.(
      pair
        (int_range 0 (Array.length chain_shares - 1))
        (of_list [ 0; 2 * kib * kib ]))

(* [calls] results of [n] bytes on [d], each kept until the next exists: the
   minor heaps of words it allocated, and the most [d] held after a birth. The
   last result is read after the next one's birth, as a step that combines them
   would: a result only stored over is dead at the call, so the compiler drops
   it, and the minor collection a birth brings finds nothing to promote. *)
let chain d n calls =
  let words = Gc.minor_words () in
  let last = ref (B.create d n) in
  let peak = ref (Rig.allocated d) in
  for _ = 2 to calls do
    let next = B.create d n in
    ignore (Sys.opaque_identity !last);
    last := next;
    peak := Int.max !peak (Rig.allocated d)
  done;
  ignore (Sys.opaque_identity !last);
  let heaps =
    (Gc.minor_words () -. words) /. Float.of_int (Gc.get ()).minor_heap_size
  in
  (heaps, !peak)

(* The bounds of the chain's laws for [domains] chains of [calls] results of [f]
   bytes against a bound [bound], which ran [minors] minor collections, [cycles]
   major cycles and, on each domain, [heaps] minor heaps of words: the minor
   collections, then the major cycles. Each minor collection promotes at most
   one result a domain. *)
let chain_bounds ~bound ~f ~domains ~calls ~cycles ~minors ~heaps =
  let d = Float.of_int domains and calls = Float.of_int calls in
  let per = Float.max 1. (Float.of_int (Float.to_int (bound /. f))) in
  let words =
    Array.fold_left (fun sum h -> sum +. Float.ceil h +. 1.) 0. heaps
  in
  let most_minors =
    (d *. calls /. per) +. (2. *. Float.of_int (cycles + 1)) +. words
  in
  let most_cycles =
    (margin *. f /. bound *. d *. (Float.of_int minors +. (calls /. 8.))) +. 1.
  in
  (most_minors, most_cycles)

let chain_law (share, words) =
  let share = chain_shares.(share) in
  cover ~share:0.2 "below a third of the bound" (share < 1. /. 3.);
  cover ~share:0.2 "where three buffers set the bound" (share > 1. /. 3.);
  cover ~share:0.2 "beside a heap" (words > 0);
  let d = Lazy.force garbage_device in
  let heap = Array.make words 0. in
  collect d;
  Rig.free_cache d;
  Gc.compact ();
  let n = kib * Int.max 1 (int_of_float (share *. pace_bound 0) / kib) in
  let bound = pace_bound ~f:n 0 in
  let s = Gc.quick_stat () in
  let heaps = fst (chain d n chained) in
  let s' = Gc.quick_stat () in
  ignore (Sys.opaque_identity heap);
  let minors = s'.minor_collections - s.minor_collections in
  let cycles = s'.major_collections - s.major_collections in
  let most_minors, most_cycles =
    chain_bounds ~bound ~f:(Float.of_int n) ~domains:1 ~calls:chained ~cycles
      ~minors ~heaps:[| heaps |]
  in
  at_most
    ~msg:(Printf.sprintf "minor collections over %d results" chained)
    float_exact ~than:most_minors (Float.of_int minors);
  at_most
    ~msg:(Printf.sprintf "major cycles over %d results" chained)
    float_exact ~than:most_cycles (Float.of_int cycles)

(* The laws above on one domain and on one a core, up to 16, each domain making
   buffers on a software device of its own, below the bound and past it. More
   domains than cores make each stop-the-world pause wait for a descheduled
   domain while the others spin. A minor collection stops every domain and
   empties every domain's young shares, so on several domains a domain's dropped
   buffers return no later than on one, and its held results are promoted no
   more often. N buffers of f bytes dropped young on each of d domains bring at
   most [margin] d N f / 8B major cycles and one more under way at the start. d
   chains of N results bring at most d N / floor(B/f) minor collections, with
   the cycles' and the words' as on one domain; each promotes at most one result
   a domain, so cycles stay within d times one chain's work for the minor
   collections counted. One domain's dropped buffers hold at most 3 max(B,f) +
   max(B,f) + f. On several domains OCaml 5.5 may complete far fewer cycles than
   the pace asks for, so the ceiling bounds the garbage, as rig.mli states: at a
   multiple k of 2, a device that d = 1 domain allocates on holds at most 3 (k
   max(B,f) + d f). At a ratio of 1 the bound is the device's room over 150, at
   most 1 MiB under a budget of 150 MiB, below the floor of the program's
   memory, 4 MiB at least, so that buffers past it stay small on any host: three
   buffers never set it. B is the room at the device's peak over 150 for the
   collections, and 1 MiB for the bytes held. Each run starts from a collection,
   and each domain makes 24 bounds of buffers in it, 8 under the ceiling at 2,
   so that up to 16 domains hold at most 384 MiB and the ceiling at 50 never
   completes a cycle. *)
let spread_budget = 150 * mib
let spread_domains = Int.min 16 (Domain.recommended_domain_count ())

let spread_devices =
  lazy
    (Array.init spread_domains (fun i ->
         let d =
           Result.get_ok (Rig.software (Printf.sprintf "memory:spread-%d" i))
         in
         Rig.set_budget d spread_budget;
         d))

let spread_shares = [| 0.125; 2. |]

let spread_cases =
  Gen.with_pp
    (fun ppf (share, domains, words) ->
      Format.fprintf ppf "buffers of %g bounds on %d domains beside %d words"
        spread_shares.(share) domains words)
    Gen.(
      triple
        (int_range 0 (Array.length spread_shares - 1))
        (of_list [ 1; spread_domains ])
        (of_list [ 0; 2 * kib * kib ]))

(* Runs [work d] for each of [ds] at once, the first on this domain and each
   other on a domain of its own: their results, and the major cycles and minor
   collections from the moment all began to the moment all ended. The other
   domains wait at both moments, blocked, so that their start and end, whose
   termination empties every minor heap, run no collection inside the count, and
   a domain that waits takes no core from one that works. *)
let on_domains ds work =
  let others = Array.length ds - 1 in
  let m = Mutex.create () and c = Condition.create () in
  let began = ref 0 and ended = ref 0 in
  let go = ref false and counted = ref false in
  let signal f =
    Mutex.protect m (fun () ->
        f ();
        Condition.broadcast c)
  in
  let wait p =
    Mutex.protect m (fun () ->
        while not (p ()) do
          Condition.wait c m
        done)
  in
  let run d () =
    signal (fun () -> incr began);
    wait (fun () -> !go);
    Fun.protect
      ~finally:(fun () ->
        signal (fun () -> incr ended);
        wait (fun () -> !counted))
      (fun () -> work d)
  in
  let spawned =
    Array.map (fun d -> Domain.spawn (run d)) (Array.sub ds 1 others)
  in
  let first, s, s' =
    Fun.protect
      ~finally:(fun () ->
        signal (fun () ->
            go := true;
            counted := true))
      (fun () ->
        wait (fun () -> !began = others);
        let s = Gc.quick_stat () in
        signal (fun () -> go := true);
        let first = work ds.(0) in
        wait (fun () -> !ended = others);
        (first, s, Gc.quick_stat ()))
  in
  let results = Array.append [| first |] (Array.map Domain.join spawned) in
  ( results,
    s'.major_collections - s.major_collections,
    s'.minor_collections - s.minor_collections )

(* [calls] buffers of [n] bytes dropped on [d]: the most it held after a
   drop. *)
let spread_churn n calls d =
  let peak = ref 0 in
  for _ = 1 to calls do
    ignore (Sys.opaque_identity (dropped d n));
    peak := Int.max !peak (Rig.allocated d)
  done;
  !peak

(* The bound a device of the spread law paces by at [peak] bytes held. *)
let spread_low peak = Float.of_int ((spread_budget - peak) / 150)

(* Drains and frees the cache of each spread device after a collection, in 4
   rounds, since a chain of finalisers frees its memory a round late, so that a
   run starts with no dropped buffer and none made since the last cycle. A
   collected buffer's record waits on its device's list until a call on that
   device moves its memory: left on the devices a run does not use by the
   domains of an earlier run, a few dozen records kept their pools and the heap
   at 25 to 30 times its live words, and one domain's 12 buffers past the bound
   ran 2 to 6 cycles, against 1 drained. *)
let spread_settle () =
  for _ = 1 to 4 do
    Gc.full_major ();
    Array.iter
      (fun d ->
        ignore (Sys.opaque_identity (B.create d 0));
        Rig.free_cache d)
      (Lazy.force spread_devices)
  done

let spread_law (share, domains, words) =
  let share = spread_shares.(share) in
  cover ~share:0.2 "below the bound" (share < 1.);
  cover ~share:0.2 "past the bound" (share >= 1.);
  cover ~share:0.2 "on a domain a core" (domains = spread_domains);
  cover ~share:0.2 "beside a heap" (words > 0);
  let ds = Array.sub (Lazy.force spread_devices) 0 domains in
  let heap = Array.make words 0. in
  let high = Float.of_int (spread_budget / 150) in
  let n = kib * (int_of_float (share *. high) / kib) in
  let f = Float.of_int n in
  let calls = int_of_float (24. /. share) in
  let slot = Float.max high f in
  let was = (Gc.get ()).custom_major_ratio in
  Gc.set { (Gc.get ()) with custom_major_ratio = 1 };
  let (peaks, cycles, _), (chains, chain_cycles, minors), ceiled =
    Fun.protect
      ~finally:(fun () ->
        Gc.set { (Gc.get ()) with custom_major_ratio = was };
        Rig.set_ceiling 50;
        Array.iter Rig.free_cache ds)
      (fun () ->
        spread_settle ();
        let dropped = on_domains ds (spread_churn n calls) in
        spread_settle ();
        let chains = on_domains ds (fun d -> chain d n calls) in
        if domains = 1 then (dropped, chains, [||])
        else begin
          spread_settle ();
          Rig.set_ceiling 2;
          let peaks, _, _ = on_domains ds (spread_churn n (calls / 3)) in
          (dropped, chains, peaks)
        end)
  in
  ignore (Sys.opaque_identity heap);
  if domains = 1 then
    at_most ~msg:"bytes held on one domain's device" float_exact
      ~than:((3. *. slot) +. slot +. f)
      (Float.of_int peaks.(0));
  Array.iteri
    (fun i peak ->
      at_most
        ~msg:(Printf.sprintf "bytes held on domain %d's device at k = 2" i)
        float_exact
        ~than:(3. *. ((2. *. slot) +. f))
        (Float.of_int peak))
    ceiled;
  let low = spread_low (Array.fold_left Int.max 0 peaks) in
  let made = domains * calls in
  at_most
    ~msg:(Printf.sprintf "major cycles over %d buffers of %d bytes" made n)
    float_exact
    ~than:((margin *. Float.of_int made *. f /. (8. *. low)) +. 1.)
    (Float.of_int cycles);
  let bound =
    spread_low (Array.fold_left (fun m (_, peak) -> Int.max m peak) 0 chains)
  in
  let most_minors, most_cycles =
    chain_bounds ~bound ~f ~domains ~calls ~cycles:chain_cycles ~minors
      ~heaps:(Array.map fst chains)
  in
  at_most
    ~msg:(Printf.sprintf "minor collections over %d chained results" made)
    float_exact ~than:most_minors (Float.of_int minors);
  at_most
    ~msg:(Printf.sprintf "major cycles over %d chained results" made)
    float_exact ~than:most_cycles
    (Float.of_int chain_cycles)

(* The ceiling, from rig.mli's statement: once the buffers a device made since a
   major cycle last ended that no collection has returned hold k times the
   larger of an allocation's bytes and the pace's bound without its three
   buffers ([pace_bound] of no size), the allocation completes one, and dropped
   memory stays under [ceiling_bound]. Each buffer is held across a minor
   collection, which promotes it, and then dropped, so it waits for a major
   cycle. At k = 1 or 2 the pace alone lets up to three bounds of them pass
   between cycles, so the ceiling completes cycles. With two domains, the second
   drops young buffers and allocates OCaml between them, whose minor collections
   can start a marking early in an interval, the case in which a buffer waits
   three cycles. The device is a software device or the host. Each case holds
   live memory of four floors, whose share, 1.17 floors at the default
   [custom_major_ratio], sets the bound, and drops buffers of a share of the
   bound over 24 bounds of churn on each domain: below the bound, where the
   bound sets the amount, and at or past it, where the buffer does. A case's
   bytes grow with the floor, half the host's last-level cache. *)
let ceiling_device = lazy (Result.get_ok (Rig.software "memory:ceiling"))
let ceiling_shares = [| 0.125; 1.; 2. |]

let ceiling_cases =
  Gen.with_pp
    (fun ppf (k, domains, share, host) ->
      Format.fprintf ppf "k = %d, %d domains, %s buffers of %g bounds" k domains
        (if host then "host" else "a device's")
        ceiling_shares.(share))
    Gen.(
      quad (int_range 1 2) (int_range 1 2)
        (int_range 0 (Array.length ceiling_shares - 1))
        bool)

(* A buffer of [n] bytes on [d] that a minor collection promoted, and that is
   unreachable once this returns: its address. *)
let[@inline never] dropped_promoted d n =
  let b = B.create d n in
  Gc.minor ();
  Support.at b

(* [calls] buffers of [n] bytes dropped on [d], with OCaml allocated between
   them, some of it kept for 64 buffers so that it reaches the major heap: the
   minor collections it ran. *)
let ocaml_churn d n calls =
  let minors = (Gc.quick_stat ()).minor_collections in
  let ring = Array.make 64 [||] in
  for i = 1 to calls do
    ignore (Sys.opaque_identity (dropped d n));
    ring.(i land 63) <- Array.init (16 * kib) (fun j -> ref j);
    ignore (Sys.opaque_identity (List.init (16 * kib) Fun.id))
  done;
  ignore (Sys.opaque_identity ring);
  (Gc.quick_stat ()).minor_collections - minors

(* rig.mli's bound on the dropped memory of a device that [domains] domains
   allocate buffers of [f] bytes on, at a multiple [k] of [amount]: three times
   the sum of k amounts and a buffer a domain, plus the buffers once live, which
   hold at most 150 / [custom_major_ratio] amounts. *)
let ceiling_bound ~k ~domains ~f amount =
  let ratio = Float.of_int (Gc.get ()).custom_major_ratio in
  (3. *. ((Float.of_int k *. amount) +. Float.of_int (domains * f)))
  +. (150. /. ratio *. amount)

let ceiling_law (k, domains, share, host) =
  let share = ceiling_shares.(share) in
  cover ~share:0.2 "two domains" (domains = 2);
  cover ~share:0.2 "at a multiple of 2" (k = 2);
  cover ~share:0.1 "buffers below the bound" (share < 1.);
  cover ~share:0.1 "buffers at the bound or past it" (share >= 1.);
  cover ~share:0.2 "host buffers" host;
  let d = if host then Rig.host else Lazy.force ceiling_device in
  let cache = Option.value (Rig.cache_bytes Rig.host) ~default:0 in
  let live = 4 * Int.max (cache / 2) (4 * kib * kib) in
  let held = B.create d live in
  let n = kib * Int.max 1 (int_of_float (share *. pace_bound live) / kib) in
  let calls = int_of_float (24. /. share) in
  ignore (Sys.opaque_identity (dropped d n));
  collect d;
  Rig.free_cache d;
  (* What the device holds live: [held], and on the host what else the program
     holds there. *)
  let base = Rig.allocated d in
  cover ~share:1. "the live memory sets the bound"
    (pace_bound base > pace_floor ());
  let cycles = Rig.ceiling_cycles () in
  Rig.set_ceiling k;
  Fun.protect
    ~finally:(fun () -> Rig.set_ceiling 50)
    (fun () ->
      let other =
        if domains = 1 then None
        else Some (Domain.spawn (fun () -> ocaml_churn d n calls))
      in
      for i = 1 to calls do
        ignore (Sys.opaque_identity (dropped_promoted d n));
        let amount = Float.max (pace_bound base) (Float.of_int n) in
        at_most
          ~msg:(Printf.sprintf "bytes dropped after %d buffers of %d" i n)
          float_exact
          ~than:(ceiling_bound ~k ~domains ~f:n amount)
          (Float.of_int (Rig.allocated d - base))
      done;
      let minors = Option.fold ~none:0 ~some:Domain.join other in
      cover ~share:0.1 "the OCaml domain ran minor collections" (minors > 0);
      cover ~share:0.5 "the ceiling completed cycles"
        (Rig.ceiling_cycles () > cycles));
  ignore (Sys.opaque_identity held)

(* The ceiling under a stall, from rig.mli's statement. Beside this domain,
   which waits, a domain a core but one, from 2 to 16, makes results on one
   device, each keeping its result until the next exists, and allocates almost
   no OCaml: the runtime sizes the work a domain's buffers bring by its own
   small heap, and completes few cycles. More domains than cores make each
   stop-the-world pause wait for a descheduled domain while the others spin. The
   ceiling then holds the device's dropped memory under [ceiling_bound], the
   amount taken from the live memory the program holds: its heap, what the
   device held before, and two results a domain. Under a stall a cycle's garbage
   waits for a sweep; the amount counts only bytes a marking found live, so the
   garbage the ceiling lets through does not raise it. k = 4 puts k times
   [custom_major_ratio] / 150 above one, 1.17 at the default ratio, where an
   amount that counted that garbage would grow with it. The device is the host
   or a software device with no budget, whose room no share caps.

   A minor collection comes once the young results hold the pace's bound, and
   promotes at most the one result each domain holds, which only a cycle
   returns. So at u results a bound, D domains, at most u, reach the ceiling
   once they have made k u^2 / D results: 72 for two at u = 6, whatever the
   host's last-level cache, which sets the bound. With one stalled domain, other
   cycles can return the garbage before it reaches the ceiling. The domains
   share [stall_results], as each pause costs more on more domains. *)
let stall_device = lazy (Result.get_ok (Rig.software "memory:stall"))
let stall_k = 4
let stall_domains =
  Int.max 2 (Int.min 16 (Domain.recommended_domain_count () - 1))

let stall_per_bound = 6
let stall_results = 600

let stall_cases =
  Gen.with_pp
    (fun ppf host ->
      Format.pp_print_string ppf
        (if host then "host buffers" else "a software device's buffers"))
    Gen.bool

let stall_law host =
  cover ~share:0.3 "host buffers" host;
  let d = if host then Rig.host else Lazy.force stall_device in
  collect d;
  Rig.free_cache d;
  let base = Rig.allocated d in
  let n = kib * (int_of_float (pace_bound base) / (stall_per_bound * kib)) in
  let cycles = Rig.ceiling_cycles () in
  Rig.set_ceiling stall_k;
  let lanes = Array.init (stall_domains + 1) (fun i -> i > 0) in
  let peaks, _, _ =
    Fun.protect
      ~finally:(fun () -> Rig.set_ceiling 50)
      (fun () ->
        on_domains lanes (fun lane ->
            if lane then snd (chain d n (stall_results / stall_domains)) else 0))
  in
  cover "the ceiling completed cycles" (Rig.ceiling_cycles () > cycles);
  let held = 2 * stall_domains * n in
  let amount = Float.max (Float.of_int n) (pace_bound (base + held)) in
  let peak = Array.fold_left Int.max 0 peaks in
  at_most
    ~msg:
      (Printf.sprintf "bytes dropped on the device by %d domains" stall_domains)
    float_exact
    ~than:(ceiling_bound ~k:stall_k ~domains:stall_domains ~f:n amount)
    (Float.of_int (peak - base - held))

(* A second domain drops buffers past the ceiling until a finaliser of its own
   runs, which then blocks on a mutex this domain holds. This domain, holding
   it, drops buffers past the ceiling too: each completes a cycle and returns,
   though the other domain's finaliser cannot end. *)
let test_ceiling_finaliser () =
  let d = Result.get_ok (Rig.software "memory:ceiling-finaliser") in
  let n = 2 * int_of_float (pace_bound 0) in
  let m = Mutex.create () in
  let started = Atomic.make false and ran = Atomic.make false in
  Rig.set_ceiling 1;
  Fun.protect
    ~finally:(fun () -> Rig.set_ceiling 50)
    (fun () ->
      Mutex.lock m;
      let other =
        Domain.spawn (fun () ->
            Gc.finalise
              (fun _ ->
                Atomic.set started true;
                Mutex.protect m ignore;
                Atomic.set ran true)
              (ref 0);
            while not (Atomic.get started) do
              ignore (Sys.opaque_identity (dropped d n))
            done)
      in
      while not (Atomic.get started) do
        Domain.cpu_relax ()
      done;
      let cycles = Rig.ceiling_cycles () in
      for _ = 1 to 16 do
        ignore (Sys.opaque_identity (dropped d n))
      done;
      let forced = Rig.ceiling_cycles () - cycles in
      Mutex.unlock m;
      Domain.join other;
      at_least ~msg:"cycles this domain completed" int ~than:1 forced;
      equal ~msg:"the other domain's finaliser ended" bool true (Atomic.get ran))

(* The runtime's parameters ([Gc.control]) that the pace reads or that a library
   could tune, by name. *)
let parameters () =
  let c = Gc.get () in
  [
    ("minor_heap_size", c.minor_heap_size);
    ("space_overhead", c.space_overhead);
    ("max_overhead", c.max_overhead);
    ("stack_limit", c.stack_limit);
    ("allocation_policy", c.allocation_policy);
    ("window_size", c.window_size);
    ("custom_major_ratio", c.custom_major_ratio);
    ("custom_minor_ratio", c.custom_minor_ratio);
    ("custom_minor_max_size", c.custom_minor_max_size);
  ]

(* Opening devices, making buffers of each kind of host buffer and of a device,
   and returning them leave the runtime's parameters as they were. *)
let test_sets_none () =
  let before = parameters () in
  let d, _ = P.open_ ~host_visible:false "memory:sets-none" in
  let s = Result.get_ok (Rig.software "memory:sets-none-software") in
  List.iter
    (fun n -> ignore (Sys.opaque_identity (B.create Rig.host n)))
    [ 1; line; paged; 4 * mib ];
  ignore (Sys.opaque_identity (B.create ~memory:Pinned d (4 * kib)));
  ignore (Sys.opaque_identity (B.create s mib));
  collect Rig.host;
  List.iter Rig.free_cache [ Rig.host; d; s ];
  equal (list (pair string int)) before (parameters ())

(* Kept host buffers *)

(* The host keeps a collected buffer of [Rig.Buffer.paged_from] bytes or more
   for the next buffer of its size, unless a bigarray of it lives, which keeps
   its bytes. The test starts from an empty cache, with the buffers of earlier
   tests collected: one collected during it would enter the cache after its
   buffer, and at a cycle's end could push it out as the least recently kept. *)
let test_host_cache () =
  Gc.full_major ();
  Gc.full_major ();
  Rig.free_cache Rig.host;
  let n = paged + 4093 in
  let first = dropped Rig.host n in
  majors 3;
  equal ~msg:"reused" int first (Support.at (B.create Rig.host n));
  let at, view =
    (fun () ->
      let b = B.create Rig.host n in
      let ba = B.export b Bigarray.char in
      Bigarray.Array1.fill ba 'a';
      (Support.at b, ba))
      ()
  in
  Gc.full_major ();
  Gc.full_major ();
  let b = B.create Rig.host n in
  not_equal ~msg:"the viewed memory" int at (Support.at b);
  B.write b Bigarray.char (fun a -> Bigarray.Array1.fill a 'b');
  equal ~msg:"the view keeps its bytes" char 'a' view.{n - 1}

(* Refusals *)

(* An allocation over the budget raises at once: the cache stays. *)
let test_over_budget () =
  let d, p = P.open_ "memory:over-budget" in
  Rig.set_budget d (8 * kib);
  let at = dropped d (4 * kib) in
  collect d;
  raises_match
    (out_of_memory d ((8 * kib) + 1))
    (fun () -> B.create d ((8 * kib) + 1));
  equal ~msg:"frees of the cached memory" int 0 (frees p at);
  at_least int ~than:(4 * kib) (P.allocated p Rig.Device)

(* A host buffer its budget refuses raises Out_of_memory for its own bytes: the
   112 more it counts where it starts on 128 bytes are not the allocation's. *)
let test_host_budget_refused () =
  Gc.full_major ();
  Gc.full_major ();
  let n = 1000 in
  with_host_budget
    (Rig.allocated Rig.host + n)
    (fun () ->
      raises_match (out_of_memory Rig.host n) (fun () -> B.create Rig.host n))

(* An allocation the driver refuses releases the cache, then raises. *)
let test_refused () =
  let d, p = P.open_ ~memory:(8 * kib) "memory:refused" in
  let live = B.create d (4 * kib) in
  let at = dropped d (4 * kib) in
  collect d;
  raises_match (out_of_memory d (8 * kib)) (fun () -> B.create d (8 * kib));
  equal ~msg:"frees of the cached memory" int 1 (frees p at);
  equal ~msg:"frees of the live memory" int 0 (frees p (Support.at live))

(* Memory collected over the budget while queued work reads it, its return to
   the driver waiting for that work. *)
let queued_over_budget name =
  let d, p = P.open_ name in
  let reads = Sub.make d [| Support.touching [| Sub.read |] |] in
  let[@inline never] [@local never] queued () =
    let b = B.create d (64 * kib) in
    ignore (submit ~args:one reads ~buffers:[| b |]);
    Support.at b
  in
  let at = queued () in
  Rig.set_budget d (32 * kib);
  collect d;
  (d, p, at)

(* An allocation the budget refuses waits for the work that holds back collected
   memory's return, then reuses its room. *)
let test_refused_waits () =
  let d, p, at = queued_over_budget "memory:refused-waits" in
  equal int (32 * kib) (B.length (B.create d (32 * kib)));
  equal ~msg:"frees of the queued memory" int 1 (frees p at)

(* The wait finds the loss of a device that faulted with that work queued. *)
let test_refused_lost () =
  let d, p, _ = queued_over_budget "memory:refused-lost" in
  P.fault p "the engine hung";
  raises_match (lost d) (fun () -> B.create d (32 * kib))

(* A device whose budget is [4 * n] and another of its driver that borrows its
   memory, with their drivers. *)
let lender name n =
  let open_ ?budget s = P.open_ ~host_visible:false ?budget (name ^ s) in
  (open_ ~budget:(4 * n) ":lender", open_ ":borrower")

(* Hands [e] work that writes a buffer of [n] bytes of [d] through a borrow,
   then frees the buffer, or drops it with [free] false. [e] gets other work
   after, which its mapping of the buffer also waits for. *)
let[@inline never] lent ?(free = true) d e n =
  let b = B.create d n in
  let s = Sub.make e [| Support.touching [| Sub.write |] |] in
  ignore (submit s ~buffers:[| require_some (B.borrow e b) |] ~args:one);
  ignore (submit (Sub.make e [||]));
  if free then ignore (B.free ~why:"replaced" b)

(* An allocation the budget refuses waits for the work that holds back its
   device's memory, the device's own or another's, then uses its room, whatever
   its size: memory freed, or dropped, which the ladder's collection finds. *)
let test_refused_waits_work (own, free) =
  let n = 64 * kib in
  let name = Printf.sprintf "memory:refused-work-%b-%b" own free in
  let (d, _), (e, _) = lender name n in
  let live = B.create d n in
  lent ~free d (if own then d else e) (2 * n);
  equal int (3 * n) (B.length (B.create d (3 * n)));
  ignore (Sys.opaque_identity live)

(* A refused allocation waits for no more work than brings its room: here, for
   the first borrower's, while the second's would never end. *)
let test_refused_waits_enough () =
  let n = 64 * kib in
  let (d, _), (e, _) = lender "memory:refused-enough" n in
  let stuck, ps = P.open_ ~host_visible:false "memory:refused-enough:stuck" in
  lent d e (2 * n);
  lent d stuck n;
  P.gate ps;
  equal int (3 * n) (B.length (B.create d (3 * n)));
  P.open_gate ps

(* A loss of the device that holds the memory back ends the wait: the allocation
   raises Out_of_memory for its own device, which stays live. *)
let test_refused_borrower_lost () =
  let n = 64 * kib in
  let (d, _), (e, pe) = lender "memory:refused-borrower-lost" n in
  lent d e (3 * n);
  P.fault pe "the engine hung";
  raises_match (out_of_memory d (2 * n)) (fun () -> B.create d (2 * n));
  equal ~msg:"the borrower" (option string) (Some "the engine hung")
    (Rig.lost e);
  equal ~msg:"the device" (option string) None (Rig.lost d)

(* An allocation that what other devices hold back would not make room for
   raises without waiting for them: here the borrower's work would never end. *)
let test_refused_unwaited () =
  let n = 64 * kib in
  let (d, _), (e, pe) = lender "memory:refused-unwaited" n in
  let live = B.create d (2 * n) in
  lent d e n;
  raises_match (out_of_memory d (3 * n)) (fun () -> B.create d (3 * n));
  equal ~msg:"the borrower's sleeps" int 0 (P.sleeps pe);
  ignore (Sys.opaque_identity live)

(* A host allocation the host's budget refuses waits for the work of a device
   that holds back host memory it borrowed. *)
let test_refused_waits_host () =
  let d, _ = P.open_ "memory:refused-host" in
  let n = mib in
  with_host_budget
    (Rig.allocated Rig.host + n + (n / 2))
    (fun () ->
      lent Rig.host d n;
      equal int n (B.length (B.create Rig.host n)))

(* A reclamation round waits for a device whose lock another thread holds: the
   device's cached memory charged to the host's budget returns to a host
   allocation the budget refused. The other thread holds the lock while its
   drain moves a buffer to the cache, until the round waits for the lock. The
   round's domain starts before that drain, whose memory profile it would
   inherit. *)
let test_round_waits_for_lock () =
  if not Support.sees_waits then skip ~reason:"no view of lock waits" ();
  let d, p = P.open_ ~host_visible:false "memory:round-busy" in
  let n = 64 * kib in
  let at = dropped ~memory:Pinned d n in
  let s = Sub.make d [| Support.touching [| Sub.write |] |] in
  ignore (dropped_written s d kib);
  collect d;
  ignore (P.run p);
  let held = Atomic.make false and round = Atomic.make None in
  let returned = Atomic.make false in
  let hold () =
    Atomic.set held true;
    Support.await "the round's wait for the lock" (fun () ->
        Atomic.get returned
        ||
        match Atomic.get round with
        | Some t -> Support.waits_for_lock t
        | None -> false)
  in
  let allocated =
    with_host_budget (Rig.allocated Rig.host) (fun () ->
        let allocation =
          Domain.spawn (fun () ->
              Support.await "the device's lock held" (fun () ->
                  Atomic.get held);
              Atomic.set round (Some (Support.self ()));
              let r =
                match B.create Rig.host (n / 2) with
                | b -> string_of_int (B.length b)
                | exception e -> Printexc.to_string e
              in
              Atomic.set returned true;
              r)
        in
        let holder = Thread.create (fun () -> drain_holding d hold) () in
        let r = Domain.join allocation in
        Thread.join holder;
        r)
  in
  equal ~msg:"the host allocation" string (string_of_int (n / 2)) allocated;
  equal ~msg:"frees of the cached memory" int 1 (frees p at)

(* A Ctrl-C in a reclamation round's wait for the device's work loses none of
   its cache: the cache the round would have freed returns at the next
   free_cache, and only the live buffer stays. *)
let test_break_in_round () =
  let d, p = P.open_ "memory:break-round" in
  Rig.set_budget d (8 * kib);
  let live = B.create d (4 * kib) in
  let at = dropped d (4 * kib) in
  Gc.full_major ();
  ignore (B.create d 0);
  ignore (submit (Sub.make d [||]));
  P.interrupt p;
  Sys.catch_break true;
  let broke =
    Fun.protect
      ~finally:(fun () -> Sys.catch_break false)
      (fun () ->
        match B.create d (2 * kib) with
        | _ -> "allocated"
        | exception Sys.Break -> "broke")
  in
  equal ~msg:"the round's wait" string "broke" broke;
  ignore (P.run p);
  Rig.free_cache d;
  equal ~msg:"frees of the cached memory" int 1 (frees p at);
  equal ~msg:"bytes held" int (4 * kib) (Rig.allocated d);
  ignore (Sys.opaque_identity live)

(* An allocation the driver refuses collects unreachable buffers and tries
   again: memory finalisers hold, two deep, returns. *)
let test_collects () =
  let d, _ = P.open_ ~memory:(4 * kib) "memory:collects" in
  (fun () ->
    let b = B.create d (4 * kib) in
    let inner = ref 0 and outer = ref 0 in
    Gc.finalise (fun _ -> ignore (Sys.opaque_identity b)) inner;
    Gc.finalise (fun _ -> ignore (Sys.opaque_identity inner)) outer)
    ();
  equal int (4 * kib) (B.length (B.create d (4 * kib)))

(* A buffer that only a collected submission's keep holds returns to an
   allocation its budget refuses: the second round's collection finds the
   submission, the drain after it lets go of the keep, and the third round
   collects again. *)
let test_refused_kept () =
  let d, p = P.open_ "memory:refused-kept" in
  Rig.set_budget d (4 * kib);
  let[@inline never] [@local never] kept () =
    let b = B.create d (4 * kib) in
    ignore (submit (Sub.make ~keep:b d [||]))
  in
  kept ();
  ignore (P.run p);
  equal int (4 * kib) (B.length (B.create d (4 * kib)))

(* As [test_refused_kept], for memory the cache refuses, its device over its
   budget, while the third round's collection runs a finaliser that submits
   work: the memory returns to the allocation once that work is done. *)
let test_refused_busy () =
  let d, p = P.open_ "memory:refused-busy" in
  Rig.set_budget d (8 * kib);
  let s = Sub.make d [||] in
  let[@inline never] [@local never] kept () =
    let b = B.create d (8 * kib) and held = ref 0 in
    Gc.finalise (fun _ -> ignore (submit s)) held;
    ignore (submit (Sub.make ~keep:(b, held) d [||]))
  in
  kept ();
  ignore (P.run p);
  Rig.set_budget d (4 * kib);
  P.before p "sleep" (fun () -> ignore (P.run p));
  equal int (4 * kib) (B.length (B.create d (4 * kib)))

(* As [test_refused_busy], for pinned memory another PCI function reached, which
   counts in the host's budget. *)
let test_refused_busy_pinned () =
  let d, p = P.open_ ~host_visible:false "memory:refused-busy-pinned" in
  let n = 64 * kib in
  let s = Sub.make d [||] in
  Gc.full_major ();
  Gc.full_major ();
  let[@inline never] [@local never] kept () =
    let b = B.create ~memory:Pinned d n and held = ref 0 in
    ignore (B.dma b ~fn:"0000:41:00.0" : (Rig_edge.dma, string) result);
    Gc.finalise (fun _ -> ignore (submit s)) held;
    ignore (submit (Sub.make ~keep:(b, held) d [||]))
  in
  kept ();
  ignore (P.run p);
  P.before p "sleep" (fun () -> ignore (P.run p));
  with_host_budget (Rig.allocated Rig.host) (fun () ->
      equal int n (B.length (B.create ~memory:Pinned d n)))

(* A refusal that no collection can answer collects once when no finaliser runs
   and rig lets go of nothing meanwhile. *)
let test_refused_collects_once () =
  let d, _ = P.open_ "memory:refused-once" in
  Rig.set_budget d (4 * kib);
  let live = B.create d (4 * kib) in
  Gc.full_major ();
  let before = forced () in
  raises_match (out_of_memory d (4 * kib)) (fun () -> B.create d (4 * kib));
  equal ~msg:"collections" int 1 (forced () - before);
  ignore (Sys.opaque_identity live)

(* Pinned memory charged to the host's budget that another device keeps in its
   cache returns when a pinned allocation the host's budget refuses reclaims:
   the allocation is made. *)
let test_pinned_reclaims () =
  let a, _ = P.open_ ~host_visible:false "memory:pinned-asker" in
  let b, _ = P.open_ ~host_visible:false "memory:pinned-keeper" in
  let n = 64 * kib in
  ignore (dropped ~memory:Pinned b n);
  collect b;
  with_host_budget (Rig.allocated Rig.host) (fun () ->
      equal int n (B.length (B.create ~memory:Pinned a n)))

(* A host buffer a device borrowed, dropped, returns its bytes when a pinned
   allocation the host's budget refuses reclaims: the reclaim drains the host,
   whose list holds the buffer, and the allocation is made. *)
let test_borrowed_reclaimed () =
  let d, _ = P.open_ ~host_visible:false "memory:borrowed-reclaim" in
  let n = 64 * kib in
  let[@inline never] [@local never] borrowed () =
    ignore (Sys.opaque_identity (B.borrow d (B.create Rig.host n)))
  in
  borrowed ();
  with_host_budget (Rig.allocated Rig.host) (fun () ->
      equal int n (B.length (B.create ~memory:Pinned d n)))

(* Host memory an idle device borrowed returns to a host allocation that needs
   its room once the device's work ran, though nothing waited for it. *)
let test_idle_borrower () =
  let d, p = P.open_ "memory:idle-borrower" in
  let n = mib in
  let[@inline never] [@local never] written () =
    let h = B.create Rig.host n in
    let src = B.create d n in
    let dst = require_some (B.borrow d h) in
    ignore
      (submit (Sub.make d [| Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst)) |]))
  in
  Gc.full_major ();
  Rig.free_cache Rig.host;
  written ();
  ignore (P.run p);
  let room = Rig.allocated Rig.host + (n / 2) in
  with_host_budget room (fun () -> equal int n (B.length (B.create Rig.host n)))

(* A host allocation the C library refuses raises Out_of_memory for the host,
   and gives its bytes back to the host's budget: a later buffer under a budget
   below the refused size, beyond what the host holds, is made. *)
let test_host_refused () =
  let n = 1 lsl 60 in
  raises_match (out_of_memory Rig.host n) (fun () -> B.create Rig.host n);
  with_host_budget
    (Rig.allocated Rig.host + (64 * mib))
    (fun () -> equal int (32 * mib) (B.length (B.create Rig.host (32 * mib))))

(* A growth of a device's queues short of memory reclaims the host's budget too,
   which the device's pinned memory counts in: its cached pinned memory returns
   before the submit raises Out_of_memory. *)
let test_growth_reclaims_pinned () =
  let d, p =
    P.open_ ~host_visible:false ~capacity:4 ~grows:8 "memory:growth-pinned"
  in
  let at = dropped ~memory:Pinned d (64 * kib) in
  collect d;
  let s = Sub.make d (Array.make 9 (Support.touching [||])) in
  raises_match (out_of_memory d 4096) (fun () ->
      submit ~args:(Support.zeros 9) s);
  equal ~msg:"frees of its cached pinned memory" int 1 (frees p at)

(* The host's out-of-memory ladder waits for a device whose work holds back host
   memory, and a fault that wait finds is that device's loss, never the
   allocation's: the host allocation raises Out_of_memory for itself. *)
let test_ladder_beside_fault () =
  let d, p = P.open_ ~host_visible:false "memory:ladder-fault" in
  let s = Sub.make d [| Support.touching [| Sub.write |] |] in
  ignore (Sys.opaque_identity (dropped_written s ~memory:Pinned d (64 * kib)));
  collect Rig.host;
  P.fault p "the engine hung";
  let raised =
    with_host_budget (Rig.allocated Rig.host) (fun () ->
        match B.create Rig.host (32 * kib) with
        | _ -> "allocated"
        | exception Rig.Out_of_memory (d', _) when Rig.equal d' Rig.host ->
            "out of memory"
        | exception e -> Printexc.to_string e)
  in
  equal ~msg:"the host allocation" string "out of memory" raised;
  equal ~msg:"the device" (option string) (Some "the engine hung") (Rig.lost d)

(* budget *)

(* rig.mli, budget: "It starts at [max_int] for {!host} and an io device". *)
let test_budget_max_int (_, d) = equal int max_int (Rig.budget (Lazy.force d))

(* A driver's device's budget starts at its driver's [budget]. *)
let test_budget_driver () =
  let d, _ = P.open_ ~budget:(64 * kib) "memory:budget-driver" in
  equal int (64 * kib) (Rig.budget d)

(* capacity *)

(* [d]'s capacity as (total, free). *)
let capacity d =
  Option.map (fun (c : Rig.capacity) -> (c.total, c.free)) (Rig.capacity d)

let reported = option (pair int int)

(* The host, a software device and an io device report none, their memory being
   the machine's, and so does a driver that states none. *)
let test_capacity_none (_, d) = equal reported None (capacity (Lazy.force d))

(* A driver's report at each call, which asks the driver: its total, and a free
   that its buffers and cache lower and that returns once rig returns the
   cache. *)
let test_capacity () =
  let d, p = P.open_ ~memory:(64 * kib) ~budget:(64 * kib) "memory:capacity" in
  equal ~msg:"at open" reported (Some (64 * kib, 64 * kib)) (capacity d);
  let b = B.create d (16 * kib) in
  equal ~msg:"a buffer held" reported (Some (64 * kib, 48 * kib)) (capacity d);
  satisfies ~msg:"its free" ~claim:"freed" bool Fun.id (B.free b);
  collect d;
  equal ~msg:"in the cache" reported (Some (64 * kib, 48 * kib)) (capacity d);
  Rig.free_cache d;
  equal ~msg:"returned" reported (Some (64 * kib, 64 * kib)) (capacity d);
  equal ~msg:"the driver's reports" int 4
    (List.length (List.filter (( = ) "capacity") (P.log p)))

(* A fault in the report loses the device, whose later reports raise its loss
   without asking the driver: rig_edge.mli has rig start no counted call on a
   lost device. *)
let test_capacity_fault () =
  let d, p = P.open_ ~memory:(64 * kib) "memory:capacity-fault" in
  P.fail_at p 1 (`Fault "no report");
  raises_match ~msg:"the faulting report" (lost d) (fun () -> Rig.capacity d);
  equal ~msg:"the device's loss" (option string) (Some "no report") (Rig.lost d);
  raises_match ~msg:"a report once lost" (lost d) (fun () -> Rig.capacity d);
  equal ~msg:"the driver's reports" int 1
    (List.length (List.filter (( = ) "capacity") (P.log p)))

(* charged *)

(* rig.mli, charged: "[d] for its [Device] and [Mapped] memory, and for [Pinned]
   memory where the host addresses [d]'s memory; {!host} for other [Pinned]
   memory". *)
type place = Host | Software | Addressed | Hidden

let charged_rows =
  [
    ("the host's Device memory", Host, Rig.Device, `Host);
    ("the host's Pinned memory", Host, Rig.Pinned, `Host);
    ("a software device's Device memory", Software, Rig.Device, `Itself);
    ("a software device's Pinned memory", Software, Rig.Pinned, `Itself);
    ("a software device's Mapped memory", Software, Rig.Mapped, `Itself);
    ("an addressed device's Pinned memory", Addressed, Rig.Pinned, `Itself);
    ("a hidden device's Device memory", Hidden, Rig.Device, `Itself);
    ("a hidden device's Mapped memory", Hidden, Rig.Mapped, `Itself);
    ("a hidden device's Pinned memory", Hidden, Rig.Pinned, `Host);
  ]

let test_charged (row, place, memory, expected) =
  let name =
    "memory:charged-" ^ String.map (function ' ' -> '-' | c -> c) row
  in
  let d =
    match place with
    | Host -> Rig.host
    | Software -> Result.get_ok (Rig.software name)
    | Addressed -> fst (P.open_ name)
    | Hidden -> fst (P.open_ ~host_visible:false name)
  in
  let expected = match expected with `Host -> Rig.host | `Itself -> d in
  equal string (Rig.name expected) (Rig.name (Rig.charged ~memory d))

(* allocated *)

(* Two domains allocate on one device under a budget the allocations of one
   program cannot pass: [allocated] counts each allocation once, as some order
   of the calls explains. A prefix and suffix make at most 10 calls and each
   branch 5, so at most 19 allocations. *)
type budgeted = {
  d : Rig.t;
  at_open : int;
  live : B.t list ref;
  lock : Mutex.t;
}

type budgeted_model = { mutable held : int }

let budgeted_opened = Atomic.make 0

let make_budgeted () =
  let n = Atomic.fetch_and_add budgeted_opened 1 in
  let d, _ = P.open_ (Printf.sprintf "memory:budgeted-%d" n) in
  Rig.set_budget d (20 * per);
  { d; at_open = Rig.allocated d; live = ref []; lock = Mutex.create () }

let alloc_budgeted t =
  let b = B.create t.d per in
  Mutex.protect t.lock (fun () -> t.live := b :: !(t.live))

let budgeted =
  abstract
    ~pp:(fun ppf r -> Format.fprintf ppf "held %d" r.held)
    ~release:(fun t -> Rig.close t.d)
    "b"

let budget_commands =
  [
    command "open"
      (Gen.unit @-> makes budgeted)
      (fun () -> { held = 0 })
      make_budgeted;
    command "alloc"
      (budgeted ^-> returns unit)
      (fun r -> r.held <- r.held + 1)
      alloc_budgeted;
    command "allocated"
      (budgeted ^-> returns int)
      (fun r -> r.held * per)
      (fun t -> Rig.allocated t.d - t.at_open);
  ]

(* [d]'s allocated bytes once its collected memory returned to its driver. *)
let settled d =
  for _ = 1 to 4 do
    Gc.full_major ();
    ignore (B.create d 0);
    Rig.free_cache d
  done;
  Rig.allocated d

let software =
  fixture (fun () -> Result.get_ok (Rig.software "memory:allocated"))

type held = On_host | Software_device | Software_mapped

let held_places =
  Gen.of_list
    ~pp:(fun ppf p ->
      Format.pp_print_string ppf
        (match p with
        | On_host -> "the host"
        | Software_device -> "a software device's Device memory"
        | Software_mapped -> "a software device's Mapped memory"))
    [ On_host; Software_device; Software_mapped ]

let allocated_sizes =
  Gen.with_pp
    (fun ppf n -> Format.fprintf ppf "%d bytes" n)
    (Gen.one_of
       [
         Gen.of_list
           [ 0; 1; 3; 4; 5; 127; 128; 129; 4095; 4096; paged - 1; paged; mib ];
         Gen.int_range 0 (2 * paged);
       ])

(* A buffer adds {!Rig.allocation}'s bytes to its device's allocated bytes. *)
let allocated_law (place, n) =
  cover ~share:0.1 "the host" (place = On_host);
  cover ~share:0.1 "Mapped memory" (place = Software_mapped);
  cover ~share:0.1 "under a line" (n < line);
  cover ~share:0.1 "a buffer the host keeps" (paged <= n);
  let d, memory =
    match place with
    | On_host -> (Rig.host, Rig.Device)
    | Software_device -> (software (), Rig.Device)
    | Software_mapped -> (software (), Rig.Mapped)
  in
  let before = settled d in
  let b = B.create ~memory d n in
  let added = settled d - before in
  ignore (Sys.opaque_identity b);
  equal int (Rig.allocation ~memory d n) added

let allocated_examples =
  List.concat_map
    (fun n -> [ (On_host, n); (Software_device, n) ])
    [ 0; 1; 3; 4; 5; 127; 128; 129; 256; 4095; 4096; 32768; mib ]
  @ [ (Software_mapped, 200) ]

(* allocation *)

(* A device whose driver takes its memory in units of 64 KiB below 2 MiB and 2
   MiB from there, as NVIDIA's RM takes video memory. *)
let granules = [ (0, 64 * kib); (2 * mib, 2 * mib) ]

let granular =
  fixture (fun () ->
      fst (P.open_ ~host_visible:false ~granules "memory:granules"))

let granule_rows =
  [
    (1, 64 * kib);
    (64 * kib, 64 * kib);
    ((64 * kib) + 1, 128 * kib);
    ((2 * mib) - 4, 2 * mib);
    (2 * mib, 2 * mib);
    ((2 * mib) + 1, 4 * mib);
    (3 * mib, 4 * mib);
  ]

let test_granules (n, taken) =
  let d = granular () in
  equal ~msg:"the device's granules"
    (list (pair int int))
    granules (Rig.granules d);
  equal ~msg:"allocation" int taken (Rig.allocation d n);
  let before = settled d in
  let[@inline never] [@local never] held () =
    let b = B.create d n in
    let added = settled d - before in
    ignore (Sys.opaque_identity b);
    added
  in
  equal ~msg:"allocated while it lives" int taken (held ());
  equal ~msg:"allocated once it returned" int before (settled d)

(* rig.mli, allocation: "on {!host}, ... at least 16 bytes where [n > 0]". *)
let test_allocation_host_byte () = equal int 16 (Rig.allocation Rig.host 1)

(* rig.mli, allocation: "in the host's budget, its whole words": 5 bytes of a
   hidden device's Pinned memory are two words. *)
let test_allocation_pinned () =
  let d, _ = P.open_ ~host_visible:false "memory:allocation-pinned" in
  equal int 8 (Rig.allocation ~memory:Rig.Pinned d 5)

let test_allocation_negative () =
  raises_match (Exn.invalid_arg ~sub:"negative") (fun () ->
      Rig.allocation Rig.host (-1))

(* set_budget *)

let test_set_budget () =
  let d, p = P.open_ ~host_visible:false "memory:set-budget" in
  let live = B.create d (8 * kib) in
  List.iter (fun _ -> ignore (dropped d (4 * kib))) [ 1; 2; 3 ];
  collect d;
  Rig.set_budget d (12 * kib);
  equal int (12 * kib) (Rig.budget d);
  collect d;
  at_most ~msg:"held after" int ~than:(12 * kib) (P.allocated p Rig.Device);
  Rig.set_budget d 0;
  collect d;
  equal ~msg:"frees of the live memory" int 0 (frees p (Support.at live));
  raises_match Exn.invalid_arg (fun () -> Rig.set_budget d (-1))

(* A budget set while another domain loses the device raises nothing, and the
   cache it took returns once the device's close stopped it, each memory once.
   The first free of the cache waits at Polled's free gate while the loss
   runs. *)
let test_budget_beside_loss () =
  let d, p = P.open_ "memory:budget-loss" in
  let ats = List.map (fun _ -> dropped d (4 * kib)) [ 1; 2; 3 ] in
  collect d;
  P.gate_frees p;
  let setter =
    Domain.spawn (fun () ->
        match Rig.set_budget d 0 with
        | () -> "returned"
        | exception e -> Printexc.to_string e)
  in
  Support.await "the cache's first free at the gate" (fun () -> P.freers p = 1);
  P.fail p;
  (try ignore (submit (Sub.make d [||])) with Rig.Lost _ -> ());
  P.open_frees p;
  equal ~msg:"the budget" string "returned" (Domain.join setter);
  Rig.close d;
  Gc.full_major ();
  ignore (B.create Rig.host 8);
  equal ~msg:"frees of the cached memory" (list int) [ 1; 1; 1 ]
    (List.map (frees p) ats)

(* The C heap's allocated bytes, for a test that needs them: the C library says
   on macOS and glibc. *)
let heap_bytes () =
  match Support.heap_bytes () with
  | Some n -> n
  | None -> skip ~reason:"the C library does not count its heap" ()

(* A loop that drops each result reuses the memory of those it dropped: once
   the pace has brought its first collections, each buffer holds the mark an
   earlier one was given. Memory new
   from the C library holds none: at this size it is the system's. *)
let test_host_reuses_large () =
  Gc.full_major ();
  Gc.full_major ();
  Rig.free_cache Rig.host;
  let n = 40 * mib and mark = "kept by the host" in
  let k = String.length mark in
  let marked () =
    let b = B.create Rig.host n and held = Bytes.create k in
    B.blit_to_bytes b (n - k) held 0 k;
    B.blit_from_string mark 0 b (n - k) k;
    Bytes.to_string held = mark
  in
  for _ = 1 to 8 do
    ignore (marked () : bool)
  done;
  let reused = List.length (List.filter marked (List.init 24 (fun _ -> ()))) in
  equal ~msg:"of 24 buffers, those reused" int 24 reused

(* set_budget on the host gives back the memory it keeps until it holds at most
   the new budget: of four freed buffers of 1 MiB, under a budget 2.5 MiB
   above its live bytes, it gives back at least 1.5 MiB and keeps the rest that
   fits. *)
let test_host_set_budget () =
  Gc.full_major ();
  Rig.free_cache Rig.host;
  List.iter
    (fun b -> equal ~msg:"freed" bool true (B.free b))
    (List.init 4 (fun _ -> B.create Rig.host mib));
  let kept = heap_bytes () in
  with_host_budget
    (Rig.allocated Rig.host + (5 * mib / 2))
    (fun () ->
      let given = kept - heap_bytes () in
      at_least ~msg:"given back" int ~than:(3 * mib / 2) given;
      at_most ~msg:"what fits stays" int ~than:(3 * mib) given)

(* free_cache *)

let test_free_cache () =
  let d, p = P.open_ "memory:free-cache" in
  let at = dropped d (4 * kib) in
  collect d;
  equal ~msg:"frees while cached" int 0 (frees p at);
  Rig.free_cache d;
  equal ~msg:"frees after free_cache" int 1 (frees p at)

(* Bytes the C heap's count may grow by across a call and two full cycles, with
   what the runtime allocates for itself and does not free by the count: 144
   once in thirteen runs on Ubuntu 24.04, after the tests before this one. *)
let heap_slack = 4 * kib

(* free_cache on the host gives back the memory it keeps: the C heap shrinks by
   a freed buffer's bytes, short of [heap_slack] at most, which no buffer kept
   would give. The counts follow two full cycles, which free what the runtime
   allocated for the cycles before them, and run no cycle between them. *)
let test_host_free_cache () =
  let n = 4 * mib in
  Gc.full_major ();
  Gc.full_major ();
  Rig.free_cache Rig.host;
  equal ~msg:"freed" bool true (B.free (B.create Rig.host n));
  let kept = heap_bytes () in
  Rig.free_cache Rig.host;
  at_least ~msg:"bytes given back" int ~than:(n - heap_slack)
    (kept - heap_bytes ())

(* The host keeps a buffer that allocations of its size take: of two kept
   buffers of a size, where an allocation of that size takes one and frees it
   again each cycle, the one taken stays across any number of cycles, and the
   other, never taken, returns to the C library. *)
let test_host_idle_taken () =
  let n = 4 * mib in
  Gc.full_major ();
  Gc.full_major ();
  Rig.free_cache Rig.host;
  let idle = B.create Rig.host n and taken = B.create Rig.host n in
  let at = Support.at taken in
  equal ~msg:"freed" bool true (B.free idle);
  equal ~msg:"freed" bool true (B.free taken);
  let kept = heap_bytes () in
  for _ = 1 to 8 do
    majors 1;
    let b = B.create Rig.host n in
    equal ~msg:"the taken one" int at (Support.at b);
    equal ~msg:"freed" bool true (B.free b)
  done;
  at_least ~msg:"the idle one given back" int ~than:(n - heap_slack)
    (kept - heap_bytes ())

(* A kept buffer that no allocation takes returns to the C library once two
   whole major cycles ended after it was kept: the cycle that runs as it is
   kept ends first, so it stays through two cycle ends and returns at the
   third, and a full_major, three, returns it. A host buffer's creation looks
   at the cycles ended. *)
let test_host_idle_returns () =
  let n = 4 * mib in
  let after run =
    run ();
    ignore (Sys.opaque_identity (B.create Rig.host 64));
    heap_bytes ()
  in
  let kept_by run =
    Gc.full_major ();
    Gc.full_major ();
    Rig.free_cache Rig.host;
    let before = heap_bytes () in
    equal ~msg:"freed" bool true (B.free (B.create Rig.host n));
    (before, after run)
  in
  let before, kept = kept_by (fun () -> majors 2) in
  at_least ~msg:"kept through two cycle ends" int
    ~than:(before + n - heap_slack) kept;
  at_least ~msg:"given back at the third" int ~than:(n - heap_slack)
    (kept - after (fun () -> majors 1));
  for cycles = 0 to 2 do
    let before, kept = kept_by (fun () -> majors cycles; Gc.full_major ()) in
    at_least
      ~msg:(Printf.sprintf "given back by a full_major after %d cycles" cycles)
      int ~than:(n - heap_slack)
      (before + n - kept)
  done

let tests =
  [
    group "collection"
      [
        test "an exported array's memory counts until it is collected"
          test_host_exported;
        test "a buffer's memory serves its size once a view outliving it goes"
          test_host_keeps_size;
        prop "an exported array keeps its bytes past its buffer's collection"
          ~count:60 host_sizes export_law;
      ];
    group "waiting"
      [
        test "memory queued work reads is freed over the budget once it ran"
          test_over_budget_queued;
        test "memory another device used is cached once that use is reached"
          test_foreign_use;
        test "host memory a device borrowed returns once its work ran"
          test_borrowed_host;
        test "a bigarray a device borrowed lives until its work ran"
          test_borrowed_bigarray;
      ];
    group "release"
      [
        test "memory collected over the budget is not reused past it"
          test_over_budget_cache;
        test "a closed device's cache returns to its driver" test_closed_cache;
        stateful ~count:100
          "cached memory no allocation takes for an epoch returns within two"
          idle_commands;
        test "of a size's cached memory, what stayed an epoch's length returns"
          test_idle_oldest;
        test "an allocation that ends an epoch takes its size's idle memory"
          test_idle_taken;
        test "a closed device's memory collected later returns at any call"
          test_closed_collected;
        test
          "a drain of closed devices that raises leaves the others' memory to \
           the next call"
          test_closed_drain_raises;
        test "a buffer dropped by a domain that then blocks returns"
          test_blocked_domain;
        test "host memory borrowed on another domain returns at a host creation"
          test_borrowed_host_elsewhere;
        test "a keep collected from another domain ends at a host creation"
          test_keep_elsewhere;
        cases
          "each call that moves memory lets go of the values collected \
           submissions keep"
          ~id:mover_name
          [ Create; Of_string; Submit_copy; Copy ]
          test_mover;
        test "a drain beside a loss frees each memory once, then stops"
          test_drain_beside_loss;
        test "two drains of one device judge its retiring memory in turn"
          test_judged_once;
        test "two drains of one device at the same time free its memory once"
          test_drains_together;
        test "a drain that judges queued memory allocates nothing more"
          test_due_words;
        test "a drain allocates nothing for each buffer it caches"
          test_drain_words;
        test
          "memory goes back after every mapping of it, a closed mapper's \
           included"
          test_free_after_maps;
        test "memory whose last mapping goes before its stop goes back once"
          test_give_beside_stop;
        test "memory two raced maps share goes back after both" test_raced_maps;
        test "a borrow beside its mapper's close goes back with the memory"
          test_close_beside_borrow;
        test "a mapper closed beside the free of memory it maps raises nothing"
          test_mapper_beside_free;
      ];
    group "budgets"
      [
        prop "a host buffer holds its bytes in the budget until collected"
          ~count:60
          ~examples:[ 16; 4 * kib; 128 * kib; mib ]
          host_sizes held_law;
        test "pinned memory of hidden device memory counts in the host's budget"
          test_pinned;
        test "mapped memory counts in its device's budget" test_mapped_budget;
        test "a budget counts each buffer by its whole words" test_budget_words;
        test
          "an allocation racing another's driver call for the last room is \
           refused"
          test_last_room;
      ];
    group "pace"
      [
        test "a large host buffer dropped young brings an eighth of its cycle"
          test_paced_host_young;
        test "a custom_minor_max_size of 0 keeps host buffers in the major heap"
          test_paced_host_major;
        test "a large buffer the minor heap promotes paces cycles by its bytes"
          test_paced_host_promoted;
        test "small dropped host buffers bring a cycle per 4 MiB at most"
          test_paced_host_small;
        test
          "at a small heap, dropped host buffers bring a cycle per 4 MiB at \
           most"
          test_paced_host;
        test "a large heap's cycles come once per its share at most"
          test_paced_host_heap;
        test "live host buffers raise the bound as heap bytes do"
          test_paced_host_live;
        test "a refused host allocation leaves the collector's pace as it was"
          test_paced_refused;
        test "a larger minor heap leaves the major pace as it was"
          test_paced_minor_heap;
        test "a buffer dropped after a cycle returns under young churn"
          test_paced_host_returns;
        test
          "opening devices and making and returning buffers leave the \
           runtime's parameters as they were"
          test_sets_none;
        test
          "dropped buffers of a host-addressed device's many budgets never \
           force a collection"
          test_paced;
        test
          "a software device's dropped buffers bring a cycle per half the \
           last-level cache at most"
          test_paced_software;
        test
          "a software device's dropped buffers bring cycles as often beside \
           its cache as beside none"
          test_paced_beside_cache;
        prop
          "a software device's dropped buffers hold at most three bounds, a \
           bound or one larger buffer, and a buffer"
          ~count:18 garbage_cases garbage_law;
        prop
          "a software device's buffer that dies young brings an eighth of its \
           cycle at any heap and size"
          ~count:10 young_cases young_law;
        prop
          "a result kept until the next is promoted at most once per three \
           births"
          ~count:8 chain_cases chain_law;
        prop
          "dropped buffers and chained results pace collections on one domain \
           as on one a core"
          ~count:8 spread_cases spread_law;
        prop
          "a device's dropped buffers stay under three ceilings on one or two \
           domains"
          ~count:64 ceiling_cases ceiling_law;
        prop
          "dropped buffers of stalled domains stay under three ceilings of the \
           live memory"
          ~count:6 stall_cases stall_law;
        test
          "an allocation past the ceiling waits for no other domain's finaliser"
          test_ceiling_finaliser;
        test
          "a software device's dropped buffers of many budgets never force a \
           collection"
          test_paced_memory_budget;
        test
          "a hidden device's dropped buffers of many budgets never force a \
           collection"
          test_paced_hidden;
      ];
    group "kept host buffers"
      [
        test "the host keeps a collected buffer's memory for its size"
          test_host_cache;
        test "a loop that drops large results reuses their memory"
          test_host_reuses_large;
      ];
    group "refusals"
      [
        test "an allocation over the budget raises at once and keeps the cache"
          test_over_budget;
        test "a host allocation its budget refuses raises for its own bytes"
          test_host_budget_refused;
        test "an allocation the driver refuses releases the cache, then raises"
          test_refused;
        test
          "an allocation the budget refuses waits for the work collected \
           memory waits for"
          test_refused_waits;
        test "an allocation the budget refuses raises the loss of that work"
          test_refused_lost;
        cases
          "an allocation the budget refuses waits for the work that holds back \
           its device's memory"
          ~id:(fun (own, free) ->
            Printf.sprintf "%s by %s work"
              (if free then "freed" else "dropped")
              (if own then "its device's" else "another device's"))
          [ (true, true); (true, false); (false, true); (false, false) ]
          test_refused_waits_work;
        test "a refused allocation waits for no more work than it needs"
          test_refused_waits_enough;
        test "the loss of a device a refused allocation waits for ends the wait"
          test_refused_borrower_lost;
        test
          "an allocation no other device's work makes room for raises without \
           waiting for it"
          test_refused_unwaited;
        test "a refused host allocation waits for work on borrowed host memory"
          test_refused_waits_host;
        test "a round waits for a device whose lock another thread holds"
          test_round_waits_for_lock;
        test "a Ctrl-C in a reclamation round's wait loses none of the cache"
          test_break_in_round;
        test "an allocation the driver refuses collects unreachable buffers"
          test_collects;
        test "a buffer a collected submission kept returns to a refusal"
          test_refused_kept;
        test "memory a busy device over its budget keeps returns to a refusal"
          test_refused_busy;
        test
          "pinned memory a busy device keeps for a function returns to a \
           refusal"
          test_refused_busy_pinned;
        test "a refusal that lets go of nothing collects once"
          test_refused_collects_once;
        test "pinned memory another device keeps returns to a refused one"
          test_pinned_reclaims;
        test
          "a dropped host buffer a device borrowed returns to a pinned \
           allocation"
          test_borrowed_reclaimed;
        test "host memory an idle device borrowed returns to an allocation"
          test_idle_borrower;
        test "a host allocation the C library refuses raises for the host"
          test_host_refused;
        test "a growth short of memory reclaims the host's budget"
          test_growth_reclaims_pinned;
        test
          "the host's out-of-memory ladder raises a device's fault it finds as \
           that device's loss, never the allocation's"
          test_ladder_beside_fault;
      ];
    group "budget"
      [
        cases "the budget of the host and of an io device is max_int" ~id:fst
          [
            ("the host", lazy Rig.host);
            ( "an io device",
              lazy (Result.get_ok (Rig.open_io "memory:budget-io")) );
          ]
          test_budget_max_int;
        test "a driver's device's budget starts at its driver's budget"
          test_budget_driver;
      ];
    group "capacity"
      [
        cases "capacity is None where a device's memory is the machine's"
          ~id:fst
          [
            ("the host", lazy Rig.host);
            ( "a software device",
              lazy (Result.get_ok (Rig.software "memory:capacity-software")) );
            ( "an io device",
              lazy (Result.get_ok (Rig.open_io "memory:capacity-io")) );
            ( "a driver that reports none",
              lazy (fst (P.open_ "memory:capacity-unbounded")) );
          ]
          test_capacity_none;
        test "capacity is the driver's report at the call" test_capacity;
        test "a fault in a capacity report loses the device" test_capacity_fault;
      ];
    group "charged"
      [
        cases "charged is the device whose budget a kind counts in"
          ~id:(fun (row, _, _, _) -> row)
          charged_rows test_charged;
      ];
    group "allocated"
      [
        prop "allocated grows by a buffer's allocation" ~count:60
          ~examples:allocated_examples
          (Gen.pair held_places allocated_sizes)
          allocated_law;
        stateful ~count:40 ~steps:10 ~domains:2
          "allocated counts each of two domains' allocations once"
          budget_commands;
      ];
    group "allocation"
      [
        cases "allocation counts in whole units of the driver's granules"
          ~id:(fun (n, _) -> Printf.sprintf "%d bytes" n)
          granule_rows test_granules;
        test "a non-empty host buffer counts at least 16 bytes"
          test_allocation_host_byte;
        test "in the host's budget a buffer counts its whole words"
          test_allocation_pinned;
        test "allocation of a negative size raises" test_allocation_negative;
      ];
    group "set_budget"
      [
        test "set_budget returns cached memory, never live memory"
          test_set_budget;
        test
          "set_budget while another domain loses the device raises nothing and \
           returns its cache once"
          test_budget_beside_loss;
        test "set_budget on the host gives back what it keeps beyond the budget"
          test_host_set_budget;
      ];
    group "free_cache"
      [
        test "free_cache with no work in flight returns the cache at once"
          test_free_cache;
        test "free_cache on the host gives back what it keeps"
          test_host_free_cache;
      ];
    group "host idle buffers"
      [
        test "a kept host buffer that its size's allocations take stays"
          test_host_idle_taken;
        test "a kept host buffer that nothing takes for two cycles returns"
          test_host_idle_returns;
      ];
  ]

let () = exit (run "rig.memory" tests)
