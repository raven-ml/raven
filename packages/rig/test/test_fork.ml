(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A forked child of a process that opened devices. *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled
module Support = Rig_support

let submit ?(buffers = [||]) ?(args = [||]) s = Rig.submit s ~buffers ~args

let empty d = Sub.make d [||]

let raised f =
  match f () with _ -> "returned" | exception Rig.Lost _ -> "Lost"

(* The child sees the device lost, calls no driver function and reads no word:
   memory dropped in it stays, even once the word reads every submitted value,
   which would free it in a process that read it. A device lost before the fork
   keeps its reason. *)
let test_child () =
  Support.needs_fork ();
  let d, p = P.open_ "fork:child" in
  let given_up, _ = P.open_ "fork:given-up" in
  Rig.lose given_up "given up";
  let b = ref (Some (B.create d 64)) in
  let pt = submit (empty d) in
  let v = Rig.Point.value pt in
  let calls = P.log p in
  let lines =
    Support.in_child (fun () ->
        let lost = Rig.lost d in
        let submit = raised (fun () -> submit (empty d)) in
        let wait = raised (fun () -> Rig.Point.wait pt) in
        b := None;
        Gc.full_major ();
        ignore (B.create Rig.host 8);
        P.set_word p v;
        Gc.full_major ();
        ignore (B.create Rig.host 8);
        [
          Option.value ~default:"not lost" lost;
          "a submit: " ^ submit;
          "a wait: " ^ wait;
          Printf.sprintf "driver calls since the fork: %s"
            (String.concat " "
               (List.filteri (fun i _ -> i >= List.length calls) (P.log p)));
          Option.value ~default:"not lost" (Rig.lost given_up);
        ])
  in
  equal (list string)
    [
      "forked";
      "a submit: Lost";
      "a wait: Lost";
      "driver calls since the fork: ";
      "given up";
    ]
    lines;
  equal (option string) None (Rig.lost d);
  Rig.Point.wait pt;
  ignore (Sys.opaque_identity !b)

let page_bytes = B.paged_from

(* An io library whose regions are host bytes on a page, and which counts the
   regions it holds. Its reads wait while [parked] is set. Each application is a
   library of its own, with counts of its own. *)
module Make () = struct
  (* A host buffer of at least a page, which starts on one. *)
  type region = B.t

  let held = Atomic.make 0
  let parked = Atomic.make false
  let inside = Atomic.make 0

  let make n =
    Atomic.incr held;
    B.create Rig.host (Int.max n page_bytes)

  let free _ = Atomic.decr held

  let read _ ~at:_ ~dst:_ ~len:_ =
    Atomic.incr inside;
    while Atomic.get parked do
      Thread.yield ()
    done;
    Atomic.decr inside

  let write _ ~at:_ ~src:_ ~len:_ = ()
  let pages r = Some (B.export r Bigarray.char)
  let prefetch _ ~at:_ ~len:_ = ()
end

module Store = Make ()

let open_io name = require_ok ~pp:Format.pp_print_string (Rig.open_io name)

(* A buffer of [io] over [n] bytes of a new region of [Store]. *)
let store io n = B.of_io io (module Store) (Store.make n) ~access:Read_write n

(* An io device's memory is its library's, which decides what a fork does to it:
   rig leaves the device usable in the child, where a driver's device is
   lost. *)
let test_io_child () =
  Support.needs_fork ();
  let io = open_io "fork:io" in
  let d, _ = P.open_ "fork:beside-io" in
  let lines =
    Support.in_child (fun () ->
        [
          Option.value ~default:"not lost" (Rig.lost io);
          Printf.sprintf "bytes made: %d" (B.length (store io 8));
          Option.value ~default:"not lost" (Rig.lost d);
        ])
  in
  equal (list string) [ "not lost"; "bytes made: 8"; "forked" ] lines

(* A forked child frees the io memory it drops, as its parent does: a child that
   makes and drops io buffers in a loop holds a bounded number of them. *)
let test_io_loop () =
  Support.needs_fork ();
  let io = open_io "fork:io-loop" in
  let lines =
    Support.in_child (fun () ->
        let base = Atomic.get Store.held and most = ref 0 in
        for _ = 1 to 100 do
          ignore (Sys.opaque_identity (store io 8));
          Gc.full_major ();
          most := Int.max !most (Atomic.get Store.held - base)
        done;
        [ Printf.sprintf "most held: %d" !most ])
  in
  equal (list string) [ "most held: 1" ] lines

(* A parent's device works on the parent's copy of io memory: the child frees
   its own copy once dropped, whatever work the device still has on it. *)
let test_io_used () =
  Support.needs_fork ();
  let io = open_io "fork:io-used" in
  let d, p = P.open_ "fork:io-user" in
  let m = ref (Some (store io page_bytes)) in
  let s = Sub.make d [| Support.touching [| Sub.read |] |] in
  let buffers = [| require_some (B.borrow d (Option.get !m)) |] in
  ignore (submit s ~buffers ~args:(Support.zeros 1));
  let before = Atomic.get Store.held in
  let lines =
    Support.in_child (fun () ->
        m := None;
        Gc.full_major ();
        Gc.full_major ();
        ignore (B.create io 0);
        [ Printf.sprintf "freed: %d" (before - Atomic.get Store.held) ])
  in
  equal (list string) [ "freed: 1" ] lines;
  ignore (P.run p);
  ignore (Sys.opaque_identity !m)

(* An io device closed while a buffer of it lives has stopped and still holds
   that memory: a child that drops the buffer gives the memory back at the
   device's free_cache, as its parent would. *)
let test_io_closed () =
  Support.needs_fork ();
  let io = open_io "fork:io-closed" in
  let m = ref (Some (store io 8)) in
  Rig.close io;
  let lines =
    Support.in_child (fun () ->
        Rig.free_cache io;
        let before = Atomic.get Store.held in
        m := None;
        Gc.full_major ();
        Rig.free_cache io;
        [ Printf.sprintf "freed: %d" (before - Atomic.get Store.held) ])
  in
  equal (list string) [ "freed: 1" ] lines;
  ignore (Sys.opaque_identity !m)

(* An io device closed while a thread of the parent is inside a call of it, so
   that its stop is owed at the fork: the child runs no stop of it, in a close
   or a fail, and frees none of its memory, since the stop is the parent's,
   which the closing thread runs once the call returns. *)
let test_io_owed () =
  Support.needs_fork ();
  let module Store = Make () in
  let io = open_io "fork:io-owed" in
  let buffer n =
    B.of_io io (module Store) (Store.make n) ~access:Read_write n
  in
  let m = buffer 8 and other = ref (Some (buffer 8)) in
  let read b () = B.copy ~src:b ~dst:(B.create Rig.host 8) in
  Atomic.set Store.parked true;
  let reader = Thread.create (read m) () in
  Support.await "a read inside the device" (fun () ->
      Atomic.get Store.inside = 1);
  let closer = Thread.create Rig.close io in
  Support.await "the close's loss" (fun () -> Rig.lost io <> None);
  let held = Atomic.get Store.held in
  let lines =
    Support.in_child (fun () ->
        other := None;
        Gc.full_major ();
        Rig.close io;
        Rig.fail "the child fails";
        [ Printf.sprintf "freed: %d" (held - Atomic.get Store.held) ])
  in
  Atomic.set Store.parked false;
  Thread.join reader;
  Thread.join closer;
  equal (list string) [ "freed: 0" ] lines;
  equal ~msg:"the parent's close" (option string) (Some "closed") (Rig.lost io);
  ignore (Sys.opaque_identity !other)

(* A Polled device whose values start past [2^40], which no other slot of the
   process reaches. *)
let marked = 1 lsl 40

(* Opens devices with [open_] until one takes the slot whose last value is [v],
   no other slot's near it, and closes the others: a device that opens takes a
   free slot, which rig.mli does not name, and its values go on past every value
   the slot's earlier devices were given. *)
let on_slot v open_ =
  let rec go others =
    let d = open_ () in
    if Rig.submitted d >= v then begin
      List.iter Rig.close others;
      d
    end
    else go (d :: others)
  in
  go []

let slot_opens = Atomic.make 0

let numbered what =
  Printf.sprintf "fork:%s-%d" what (Atomic.fetch_and_add slot_opens 1)

(* The last value, past [marked], of a closed device named [name], which left
   its slot. *)
let leave_marked name =
  let m =
    require_ok ~pp:Format.pp_print_string
      (Rig.open_ (P.opener ~start:marked name (P.make ())))
  in
  let v = Rig.Point.value (submit (empty m)) in
  Rig.close m;
  Rig.free_cache m;
  v

(* A device that takes the slot a closed io device left is a driver's device: a
   forked child sees it lost. The io device and the Polled device are those that
   took the slot of a device whose last value is past [marked]. *)
let test_slot_of_io () =
  Support.needs_fork ();
  let v = leave_marked "fork:before-io" in
  let io = on_slot v (fun () -> open_io (numbered "io-slot")) in
  Rig.close io;
  Rig.free_cache io;
  let d = on_slot v (fun () -> fst (P.open_ (numbered "after-io"))) in
  let lines =
    Support.in_child (fun () ->
        [ Option.value ~default:"not lost" (Rig.lost d) ])
  in
  equal (list string) [ "forked" ] lines

(* A buffer of [n] bytes on [d] that is unreachable once this returns: its
   address. *)
let[@inline never] dropped d n = Support.at (B.create d n)

(* A device a child opens is its own: memory it drops returns to its cache as in
   any process, while the devices it inherited stay lost. *)
let test_own_device () =
  Support.needs_fork ();
  let inherited, _ = P.open_ "fork:inherited" in
  let lines =
    Support.in_child (fun () ->
        let d, _ = P.open_ "fork:own" in
        let at = dropped d 4096 in
        Gc.full_major ();
        Gc.full_major ();
        ignore (B.create d 0);
        [
          Option.value ~default:"not lost" (Rig.lost d);
          Printf.sprintf "reused: %b" (Support.at (B.create d 4096) = at);
          Option.value ~default:"not lost" (Rig.lost inherited);
        ])
  in
  equal (list string) [ "not lost"; "reused: true"; "forked" ] lines

(* A part that holds one unit of a Polled queue. *)
let one_part d =
  let fill = Support.noop in
  let s = Sub.make d [| Sub.fill fill ~params:0 |] in
  s

let submit_part s = Rig.submit s ~buffers:[||] ~args:(Support.zeros 1)

(* A thread of the parent blocked in a hand-over at the fork, holding its
   device's turn and its submission, with a profile being taken, leaves the
   child a working rig: devices the child opens submit, and the parent's are
   lost at once. A child that waits for what the thread holds hangs, and the
   test times out. *)
let test_locks () =
  Support.needs_fork ();
  let io = open_io "fork:io-locked" in
  let d, p = P.open_ ~capacity:1 ~may_block:true "fork:blocked" in
  let s = one_part d in
  ignore (submit_part s);
  let blocked () =
    try ignore (Rig.Profile.take (fun () -> submit_part s))
    with Rig.Lost _ -> ()
  in
  let holder = Thread.create blocked () in
  Support.await "a blocked submit" (fun () -> P.blocked p = 1);
  let lines =
    Support.in_child (fun () ->
        let made = B.length (store io 8) in
        let e, _ = P.open_ ~capacity:1 ~may_block:true "fork:opened-in-child" in
        let v = Rig.Point.value (submit_part (one_part e)) in
        Rig.Profile.span "child" (fun () -> ());
        [
          Printf.sprintf "bytes made: %d" made;
          Printf.sprintf "submitted: %d" v;
          Option.value ~default:"not lost" (Rig.lost d);
          "a submit: " ^ raised (fun () -> submit_part s);
        ])
  in
  ignore (P.run p);
  Thread.join holder;
  equal (list string)
    [ "bytes made: 8"; "submitted: 1"; "forked"; "a submit: Lost" ]
    lines

(* In a forked child, a buffer over an inherited device's memory raises the
   device's loss, read by the host directly or through a borrow on the host: the
   child may not map that memory, as it maps no Metal buffer on macOS. *)
let test_child_memory () =
  Support.needs_fork ();
  let d, _ = P.open_ ~copies:false "fork:memory" in
  let m = B.create d 64 in
  let h = require_some (B.borrow Rig.host m) in
  let outcome f =
    match f () with
    | _ -> "returned"
    | exception Rig.Lost (d', why) when Rig.equal d d' -> why
  in
  let lines =
    Support.in_child (fun () ->
        let dst = B.create Rig.host 64 in
        [
          outcome (fun () -> B.wait h Rig.Read_write);
          outcome (fun () -> B.read h Bigarray.char ignore);
          outcome (fun () -> B.read m Bigarray.char ignore);
          outcome (fun () -> B.blit_to_bytes m 0 (Bytes.create 1) 0 1);
          outcome (fun () -> B.copy ~src:h ~dst);
          outcome (fun () -> B.borrow Rig.host m);
        ])
  in
  equal (list string) (List.init 6 (fun _ -> "forked")) lines;
  B.wait h Rig.Read_write

(* A child of a process whose thread holds a half of the host's staging memory
   at the fork, and whose queued copies no device ran, copies through staging
   memory of its own. Host memory a parent's device wrote through a borrow, with
   the copy still queued, is lost in the child. *)
let test_staging () =
  Support.needs_fork ();
  Rig.free_cache Rig.host;
  let d, p = P.open_ ~host_visible:false "fork:staging" in
  let src = B.create d 64 in
  B.fill src 's';
  let filled c =
    let b = B.create Rig.host 64 in
    B.write b Bigarray.char (fun a -> Bigarray.Array1.fill a c);
    b
  in
  ignore (B.submit_copy ~src:(filled 'q') ~dst:(B.create d 64) [| B.row 64 |]);
  let paged = B.create Rig.host B.paged_from in
  let on_d = require_some (B.borrow d paged) in
  ignore (B.submit_copy ~src ~dst:on_d [| B.row 64 |]);
  P.gate p;
  let holder =
    Thread.create (fun () -> B.copy ~src ~dst:(B.create Rig.host 64)) ()
  in
  Support.await "a copy holding a half" (fun () -> P.sleepers p = 1);
  let lines =
    Support.in_child (fun () ->
        let e, _ = P.open_ ~host_visible:false "fork:staging-child" in
        let on_e = B.create e 64 and back = B.create Rig.host 64 in
        B.copy ~src:(filled 'c') ~dst:on_e;
        B.copy ~src:on_e ~dst:back;
        [
          B.read back Bigarray.char (fun a -> String.make 1 a.{0});
          (match B.read paged Bigarray.char ignore with
          | () -> "read"
          | exception Rig.Lost (d', why) when Rig.equal d d' -> why);
        ])
  in
  P.open_gate p;
  Thread.join holder;
  equal (list string) [ "c"; "forked" ] lines;
  equal ~msg:"the queued copy in the parent" string "s"
    (B.read paged Bigarray.char (fun a -> String.make 1 a.{0}));
  ignore (Sys.opaque_identity on_d)

(* A drain on [d], also on a lost [d], whose {!B.create} then raises. *)
let drain d =
  match B.create d 8 with
  | b -> ignore (Sys.opaque_identity b)
  | exception Rig.Lost _ -> ()

(* A value whose collection counts in [runs]. *)
let counted runs =
  let v = ref () in
  Gc.finalise (fun _ -> Atomic.incr runs) v;
  v

(* Drops the submission [h] holds in a forked child, drains the devices [on]
   there, its own and the host unless given, and checks that its value is
   collected in the child, then in the parent once its work is done. *)
let collected_in_child ?on d p runs h =
  let on = Option.value on ~default:[ d; Rig.host ] in
  let lines =
    Support.in_child (fun () ->
        h := None;
        Gc.full_major ();
        Gc.full_major ();
        List.iter drain on;
        Gc.full_major ();
        [ Printf.sprintf "collected: %d" (Atomic.get runs) ])
  in
  equal (list string) ~msg:"in the child" [ "collected: 1" ] lines;
  ignore (Sys.opaque_identity !h);
  h := None;
  ignore (P.run p);
  Gc.full_major ();
  Gc.full_major ();
  drain d;
  Gc.full_major ();
  equal ~msg:"in the parent" int 1 (Atomic.get runs)

(* A submission made and submitted before a fork keeps its value in the child no
   longer, though its work is not done. *)
let test_keep () =
  Support.needs_fork ();
  let runs = Atomic.make 0 in
  let d, p = P.open_ "fork:keep" in
  let h = ref (Some (Sub.make ~keep:(counted runs) d [||])) in
  ignore (submit (Option.get !h));
  collected_in_child d p runs h

(* The child makes no call on an orphaned device, so a call on any device lets
   go of the value a submission on it keeps, here one on the host. *)
let test_keep_any_call () =
  Support.needs_fork ();
  let runs = Atomic.make 0 in
  let d, p = P.open_ "fork:keep-any-call" in
  let h = ref (Some (Sub.make ~keep:(counted runs) d [||])) in
  ignore (submit (Option.get !h));
  collected_in_child ~on:[ Rig.host ] d p runs h

(* A value whose submission the parent collected and drained before the fork,
   and whose work is not done, is kept in the child no longer. *)
let[@inline never] kept_and_drained d runs =
  ignore (submit (Sub.make ~keep:(counted runs) d [||]));
  Gc.full_major ();
  Gc.full_major ();
  drain d

let test_keep_drained () =
  Support.needs_fork ();
  let runs = Atomic.make 0 in
  let d, p = P.open_ "fork:keep-drained" in
  kept_and_drained d runs;
  equal ~msg:"in the parent before the fork" int 0 (Atomic.get runs);
  collected_in_child d p runs (ref None)

(* A child gives back nothing of a word its parent's devices hold: neither a
   consumer's mapping of a producer's word of its own nor the word, of a
   producer whose slot was freed before the fork. The parent gives the word back
   once, after its consumer closed. *)
let test_word_maps () =
  Support.needs_fork ();
  let consumer, c = P.open_ ~waits_on:[ `Host ] "fork:word-consumer" in
  let d, p = P.open_ ~transport:true "fork:word-producer" in
  let m = Support.shared () in
  ignore (submit (Support.fixing d [ (m, Rig.Read_write) ]));
  let w = submit (Support.fixing consumer [ (m, Rig.Read) ]) in
  equal ~msg:"the consumer's waits in its queue" int 1
    (List.length (P.last_waits c));
  ignore (P.run p);
  Rig.Point.wait w;
  Rig.close d;
  (* [d]'s borrow of [m] goes back once collected: [d] then leaves its slot. *)
  Gc.full_major ();
  Rig.free_cache d;
  let since calls p =
    String.concat " " (List.filteri (fun i _ -> i >= calls) (P.log p))
  in
  let calls_c = List.length (P.log c) and calls_p = List.length (P.log p) in
  let lines =
    Support.in_child (fun () ->
        Rig.free_cache d;
        Rig.free_cache consumer;
        Rig.close consumer;
        Gc.full_major ();
        Rig.free_cache consumer;
        [
          Printf.sprintf "consumer calls: %s" (since calls_c c);
          Printf.sprintf "producer calls: %s" (since calls_p p);
        ])
  in
  equal (list string) [ "consumer calls: "; "producer calls: " ] lines;
  equal ~msg:"the word's frees while the consumer is open" int 0
    (P.word_frees p);
  Rig.close consumer;
  equal ~msg:"the word's frees once the consumer closed" int 1 (P.word_frees p);
  equal ~msg:"Polled's violations" (list string) [] (P.violations ())

(* A child reads no word of its parent's drivers' own: it reports the value the
   word showed before the fork, whatever its copy of the word holds. *)
let test_own_word () =
  Support.needs_fork ();
  let d, p = P.open_ ~transport:true "fork:own-word" in
  Rig.Point.wait (submit (empty d));
  let seen = Rig.signaled d in
  let lines =
    Support.in_child (fun () ->
        P.set_word p (seen + 1);
        [ string_of_int (Rig.signaled d) ])
  in
  equal (list string) [ string_of_int seen ] lines;
  equal ~msg:"in the parent" int seen (Rig.signaled d)

(* A child forked inside the function of a write of Mapped memory makes no
   driver call on the device, which is the parent's, and ends the write with its
   counts at 0, so it closes a device of its own. The parent's write flushes
   once. *)
let test_mapped_write () =
  Support.needs_fork ();
  let d, p = P.open_ ~host_visible:false "fork:mapped-write" in
  let m = B.create ~memory:Mapped d 64 in
  let calls = P.log p in
  let pipe = Unix.pipe ~cloexec:true () in
  let pid =
    B.write m Bigarray.char (fun a ->
        a.{0} <- 'w';
        Unix.fork ())
  in
  let lines =
    Support.after_fork pipe pid (fun () ->
        let n = List.length calls in
        let since = List.filteri (fun i _ -> i >= n) (P.log p) in
        let counted = Support.counted () in
        let own = Result.get_ok (Rig.software "fork:mapped-own") in
        Rig.close own;
        [
          Printf.sprintf "driver calls since the fork: %s"
            (String.concat " " since);
          Printf.sprintf "counted calls: %d" counted;
          "its own device: " ^ Option.value ~default:"not lost" (Rig.lost own);
        ])
  in
  equal (list string)
    [
      "driver calls since the fork: ";
      "counted calls: 0";
      "its own device: closed";
    ]
    lines;
  equal ~msg:"the parent's flushes" (list string) [ "flush" ]
    (List.filter (String.equal "flush") (P.log p))

(* A child forked inside the function of a write of Mapped memory is inside no
   call of rig's, its fork having forgotten the parent's: a close there, before
   the function returns, ends a device of its own. *)
let test_close_in_write () =
  Support.needs_fork ();
  let d, _ = P.open_ ~host_visible:false "fork:close-in-write" in
  let m = B.create ~memory:Mapped d 64 in
  let pipe = Unix.pipe ~cloexec:true () in
  let closed = ref "" in
  let pid =
    B.write m Bigarray.char (fun _ ->
        match Unix.fork () with
        | 0 ->
            let own = Result.get_ok (Rig.software "fork:close-in-write-own") in
            (closed :=
               match Rig.close own with
               | () -> Option.value ~default:"open" (Rig.lost own)
               | exception Invalid_argument why -> why);
            0
        | pid -> pid)
  in
  let lines = Support.after_fork pipe pid (fun () -> [ !closed ]) in
  equal ~msg:"its own device's close" (list string) [ "closed" ] lines

(* A child forked by a callback inside a driver's counted call, here an
   allocation's, ends that call with its counts at 0, so it closes a device of
   its own. *)
let test_counted_call () =
  Support.needs_fork ();
  let d, p = P.open_ ~host_visible:false "fork:counted-call" in
  let pipe = Unix.pipe ~cloexec:true () in
  let pid = ref (-1) in
  P.before p "alloc" (fun () -> pid := Unix.fork ());
  let made =
    match B.create d 64 with
    | b ->
        ignore (Sys.opaque_identity b);
        "made"
    | exception Rig.Lost _ -> "lost"
  in
  let lines =
    Support.after_fork pipe !pid (fun () ->
        let counted = Support.counted () in
        let own = Result.get_ok (Rig.software "fork:counted-own") in
        Rig.close own;
        [
          Printf.sprintf "counted calls: %d" counted;
          "its own device: " ^ Option.value ~default:"not lost" (Rig.lost own);
        ])
  in
  equal (list string) [ "counted calls: 0"; "its own device: closed" ] lines;
  equal ~msg:"the parent's allocation" string "made" made;
  equal ~msg:"the parent's counted calls" int 0 (Support.counted ())

(* Opens in flight at a fork *)

let opened r = require_ok ~pp:Format.pp_print_string r
let live d = Option.value ~default:"live" (Rig.lost d)
let outcome = function Ok d -> live d | Error why -> "Error: " ^ why

(* The opener of a Polled device named [name] whose [make] runs [inside] once it
   bound the device. *)
let making ?(inside = ignore) name =
  let p = P.make () in
  let make ~word =
    let p = P.bind p ~word in
    inside ();
    Ok p
  in
  { (P.opener name p) with make }

let parking name = making ~inside:Support.park name

(* [beside_open open_ child] is the answer of [child], run in a child forked
   while another thread of the parent is inside [open_], whose opener parks, and
   the device that [open_] then made in the parent. *)
let beside_open open_ child =
  Support.needs_fork ();
  let made = ref (Error "not returned") in
  let opener = Thread.create (fun () -> made := open_ ()) () in
  let lines =
    Fun.protect
      ~finally:(fun () ->
        Support.unpark ();
        Thread.join opener)
      (fun () ->
        Support.await "the opener" Support.parked;
        Support.in_child child)
  in
  (lines, opened !made)

(* The name is free in the child, and so is the slot that the open had taken:
   the last value of the slot's last device is past [marked], and the child
   finds the slot among the free ones. *)
let test_opening () =
  Support.needs_fork ();
  let v = leave_marked "fork:before-opening" in
  let slot name = opened (Rig.open_ (making name)) in
  (* The marked slot is freed last: the parent's open takes it, as checked
     below. *)
  Rig.close (on_slot v (fun () -> slot (numbered "before-opening")));
  let lines, d =
    beside_open
      (fun () -> Rig.open_ (parking "fork:opening"))
      (fun () ->
        let d = slot "fork:opening" in
        let name = live d in
        let first = ref (Some d) in
        let on_marked =
          on_slot v (fun () ->
              match !first with
              | Some d ->
                  first := None;
                  d
              | None -> slot (numbered "opening"))
        in
        [ name; live on_marked ])
  in
  at_least ~msg:"the parent's device took the marked slot" int ~than:v
    (Rig.submitted d);
  equal (list string) [ "live"; "live" ] lines;
  equal ~msg:"the parent's device" string "live" (live d)

(* The machine has no host in the child, which opens one under another name. *)
let test_opening_host () =
  let machine = "fork-opening-host" in
  let lines, d =
    beside_open
      (fun () -> Rig.open_host ~machine (parking "A"))
      (fun () -> [ outcome (Rig.open_host ~machine (making "B")) ])
  in
  equal (list string) [ "live" ] lines;
  equal ~msg:"the parent's device" string "live" (live d)

(* A close of a machine's host waits for the opens in flight on the machine: the
   parent's is none of the child's. *)
let test_opening_on_host () =
  let far = Support.machine "fork-opening-on" in
  let lines, d =
    beside_open
      (fun () -> Rig.open_ ~machine:far (parking "fork:opening-on"))
      (fun () ->
        Rig.close far;
        [ live far ])
  in
  equal (list string) [ "forked" ] lines;
  equal ~msg:"the parent's device" string "live" (live d)

(* An open whose opener forks goes on in the child: it keeps its name and its
   slot there while the opener opens another device, and an open of its name on
   another thread of the child waits for it and answers its device. *)
let test_open_forks () =
  Support.needs_fork ();
  let name = "fork:open-forks" in
  let pipe = Unix.pipe () in
  let pid = ref (-1) and again = ref (Error "not returned") in
  let beside = ref None and opener = ref None in
  let inside () =
    pid := Unix.fork ();
    if !pid = 0 then begin
      beside := Some (opened (Rig.open_ (making "fork:opened-in-open")));
      opener :=
        Some (Thread.create (fun () -> again := Rig.open_ (making name)) ())
    end
  in
  let d = opened (Rig.open_ (making ~inside name)) in
  let lines =
    Support.after_fork pipe !pid (fun () ->
        Thread.join (Option.get !opener);
        let other = Option.get !beside in
        [
          live d;
          Printf.sprintf "one device under the name: %b"
            (Rig.equal d (opened !again));
          (Rig.Point.wait (submit (empty d));
           Rig.Point.wait (submit (empty other));
           "each ran work of its own");
        ])
  in
  equal (list string)
    [ "live"; "one device under the name: true"; "each ran work of its own" ]
    lines;
  equal ~msg:"the parent's device" string "live" (live d)

(* [held_at n hold f] is [f ()] with [hold ()] run once, at the [n]-th point
   where the calling thread polls: whether [f] reached it. The handler of a
   signal that every other thread blocks runs [hold], sending the signal again
   at each point before. A memory profile's callback would not do: the runtime
   of a child forked while another thread runs one frees that thread's profile
   and then writes to it. The handler stays in place, for a signal still to
   land. *)
let held_at n hold f =
  let left = ref n in
  let handle _ =
    decr left;
    if !left > 0 then Support.interrupt () else if !left = 0 then hold ()
  in
  Sys.set_signal Sys.sigint (Signal_handle handle);
  ignore (Thread.sigmask SIG_UNBLOCK [ Sys.sigint ]);
  Support.interrupt ();
  f ();
  let reached = !left <= 0 in
  left := 0;
  reached

(* [wait_until what m c f] returns once [f ()] holds, waiting on [c] under [m]:
   the thread polls only when [c] wakes it. *)
let wait_until what m c f =
  Support.naming ("waiting for " ^ what) @@ fun () ->
  Mutex.protect m (fun () ->
      while not (f ()) do
        Condition.wait c m
      done)

(* [held_at_each ~open_ ~met start] runs the call [start name ()] on another
   thread once for each point where it polls, held there while this thread
   forks: the child's open of [name] returns a live device. Against the one
   their open answered, the device of the name that a child inherited is
   ["none"], ["the same"] or ["another"], and the walk meets each of [met]. *)
let held_at_each ~open_ ~met start () =
  Support.needs_fork ();
  let fork name =
    Support.in_child (fun () ->
        let inherited =
          List.find_opt (fun d -> Rig.name d = name) (Rig.devices ())
        in
        let d = opened (open_ name) in
        let made =
          match inherited with
          | None -> "none"
          | Some d' when Rig.equal d d' -> "the same"
          | Some _ -> "another"
        in
        [ live d; made ])
  in
  (* This thread, which blocks SIGINT, sleeps until the call is held or has
     returned. A thread that blocks it and polls while it waits takes the domain
     at the thread switch that may end a run of the handler, after the handler's
     signal came: its poll then takes the domain's interrupt and leaves the
     signal, whose handler waits for the caller's next C call or minor
     collection, past its next point, or past the call's end. *)
  let rec from n seen =
    let name = numbered "held" in
    let call = start name in
    let m = Mutex.create () and c = Condition.create () in
    let held = ref false and walked = ref None and go = Atomic.make false in
    let tell f =
      Mutex.protect m (fun () ->
          f ();
          Condition.signal c)
    in
    let hold () =
      tell (fun () -> held := true);
      Support.await "the fork" (fun () -> Atomic.get go)
    in
    let caller =
      Thread.create
        (fun () ->
          let reached = held_at n hold call in
          tell (fun () -> walked := Some reached))
        ()
    in
    let answer =
      Fun.protect
        ~finally:(fun () ->
          Atomic.set go true;
          Thread.join caller)
        (fun () ->
          wait_until "the call" m c (fun () -> !held || !walked <> None);
          if !held then Some (fork name) else None)
    in
    Rig.close (opened (open_ name));
    match answer with
    | None -> seen
    | Some lines -> (
        let at = Printf.sprintf "at poll point %d" n in
        match lines with
        | [ "live"; made ] -> from (n + 1) (made :: seen)
        | lines -> failf "%s: %s" at (String.concat ", " lines))
  in
  let blocked = Thread.sigmask SIG_BLOCK [ Sys.sigint ] in
  let seen =
    Fun.protect
      ~finally:(fun () -> ignore (Thread.sigmask SIG_SETMASK blocked))
      (fun () -> from 1 [])
  in
  equal ~msg:"the inherited devices the child's opens met" (list string) met
    (List.filter (fun m -> List.mem m seen) met)

(* Once the open had made its device, the child inherited it: a live io device
   stays so, and a driver's device is lost. *)
let test_open_held ~met open_ =
  held_at_each ~open_ ~met (fun name () -> ignore (opened (open_ name)))

(* The closing device has memory in its cache. A child inherits none once the
   device left its slot, at the close's last points, which not every run
   meets. *)
let test_close_held =
  held_at_each ~open_:Rig.software ~met:[ "another" ] (fun name ->
      let d = opened (Rig.software name) in
      ignore (dropped d 4096 : int);
      Gc.full_major ();
      ignore (B.create d 0);
      fun () -> Rig.close d)

(* A thread of the parent is inside the first free of its close: the child's
   open of the name makes a device and calls the parent's driver for none of the
   memory left. *)
let test_fork_in_close () =
  Support.needs_fork ();
  let name = "fork:in-close" in
  let d, p = P.open_ name in
  ignore (dropped d 4096 : int);
  ignore (dropped d 8192 : int);
  Gc.full_major ();
  ignore (B.create d 0);
  let freeing = ref false and go = ref false in
  P.before p "free" (fun () ->
      freeing := true;
      Support.await "the child" (fun () -> !go));
  let closer = Thread.create Rig.close d in
  let lines =
    Fun.protect
      ~finally:(fun () ->
        go := true;
        Thread.join closer)
      (fun () ->
        Support.await "the close's free" (fun () -> !freeing);
        let calls = List.length (P.log p) in
        Support.in_child (fun () ->
            let d' = opened (Rig.open_ (making name)) in
            let since = List.filteri (fun i _ -> i >= calls) (P.log p) in
            [ live d'; "driver calls: " ^ String.concat " " since ]))
  in
  equal (list string) [ "live"; "driver calls: " ] lines;
  equal ~msg:"the regions left in the parent" (list int) [] (P.outstanding p)

(* The closing thread forks inside its device's stop: the child returns from the
   stop too, and calls the parent's driver for none of the memory left. *)
let test_fork_in_stop () =
  Support.needs_fork ();
  let d, p = P.open_ "fork:in-stop" in
  ignore (dropped d 4096 : int);
  Gc.full_major ();
  ignore (B.create d 0);
  let pipe = Unix.pipe () in
  let pid = ref (-1) and calls = ref 0 in
  P.before p "stop" (fun () ->
      calls := List.length (P.log p);
      pid := Unix.fork ());
  Rig.close d;
  let lines =
    Support.after_fork pipe !pid (fun () ->
        Rig.close d;
        let since = List.filteri (fun i _ -> i >= !calls) (P.log p) in
        [ "driver calls: " ^ String.concat " " since ])
  in
  equal (list string) [ "driver calls: " ] lines;
  equal ~msg:"the regions left in the parent" (list int) [] (P.outstanding p)

let tests =
  [
    group "forks"
      [
        test "a forked child's devices are lost for good" test_child;
        test "a forked child's io devices stay usable" test_io_child;
        test "a forked child loses a device on a closed io device's slot"
          test_slot_of_io;
        test "a forked child frees the io memory it drops" test_io_loop;
        test "a forked child frees io memory a parent's device uses"
          test_io_used;
        test "a forked child frees the memory of an io device closed before"
          test_io_closed;
        test "a forked child runs no stop its parent owed" test_io_owed;
        test "a device a forked child opens drains as in any process"
          test_own_device;
        test "a forked child uses rig while a parent's thread held a turn"
          test_locks;
        test "a forked child's host borrow of a lost device's memory is lost"
          test_child_memory;
        test "a forked child stages through halves its parent did not hold"
          test_staging;
        test "a submission made before a fork keeps nothing in the child"
          test_keep;
        test "a forked child's call on the host lets go of an orphan's value"
          test_keep_any_call;
        test "a kept value drained before a fork is let go in the child"
          test_keep_drained;
        test "a forked child gives back no word its parent's devices hold"
          test_word_maps;
        test "a forked child reads no word of its parent's drivers' own"
          test_own_word;
        test "a child forked inside a write of Mapped memory calls no driver"
          test_mapped_write;
        test "a child forked inside a write of Mapped memory closes in it"
          test_close_in_write;
        test "a child forked inside a driver's counted call ends no count"
          test_counted_call;
        test "a name another thread was opening is free in a forked child"
          test_opening;
        test "a machine whose host was opening has none in a forked child"
          test_opening_host;
        test "a forked child's close of a host waits for no open of its parent"
          test_opening_on_host;
        test "an open whose opener forks goes on in the child" test_open_forks;
        test "a forked child opens a name at each step of the parent's open"
          (test_open_held ~met:[ "another"; "none" ] Rig.software);
        test "a forked child opens an io name at each step of its open"
          (test_open_held ~met:[ "none"; "the same" ] Rig.open_io);
        test "a forked child opens a name at each step of its parent's close"
          test_close_held;
        test "a forked child opens a name whose close was freeing memory"
          test_fork_in_close;
        test "a child forked inside its parent's stop calls no driver"
          test_fork_in_stop;
      ];
  ]

let () = exit (run "rig.fork" tests)
