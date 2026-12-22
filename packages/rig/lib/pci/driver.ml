(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external reraise : exn -> 'a = "%reraise"

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let ( let* ) = Result.bind

type siblings = Remove | Keep

(* The buses lost on each machine, by an ephemeron on the machine, so that a
   driver keeps no machine the process dropped: the GC frees an entry once
   its machine goes, and the table drops the entry's cell as it grows.
   Machines that no transport names hash alike. A table is changed only as a
   copy, published with one store ([mark]): the stdlib's growth stores its
   new buckets before it moves the bindings into them, so an exception there
   would drop other machines' marks. *)
module Spent = Ephemeron.K1.Make (struct
  type t = Machine.t

  let equal = ( == )
  let hash m = Hashtbl.hash (Machine.name m)
end)

type t = {
  name : string;
  memory_bar : int option;
  siblings : siblings;
  nodes : root:string -> string -> string list;
  unreleased : root:string -> string -> string option;
  teardown_ms : int;
  reset : Function.t -> (unit, string) result;
  ready : Function.t -> (unit, string) result;
  matches : Machine.id -> bool;
  processes : process Per_process.t;
}

(* A driver's functions in a process. [mutex] serializes opens, resets and
   changes, the driver's own work included, and guards [exits], whether the exit
   hook is registered. Only opens add holds and only renewals clear lost
   functions, so what they check stays true while they run. [holds] guards the
   functions held, from the start of their open, and those lost, which their
   next open renews; it is held briefly, so that stopping a function waits for
   no open. A function is named by its machine and bus address.

   A child of fork inherits its parent's exit hook and the functions lost, which
   stay as the parent left them. The functions held stay the parent's. *)
and process = {
  mutex : Lock.t;
  mutable exits : bool;
  holds : Lock.t;
  mutable held : hold list;
  mutable spent : string list Spent.t; (* under [holds] *)
}

(* [process] is the process that opened it. [lock] makes the first [stop] the
   only one to call the driver's: [stopped] is its answer, and [lost] whether it
   loses the function. The hold is listed in [held] until a stop's release of
   its function and the driver's release after it return, so that an exception
   that ended the first stop before leaves them to the next. A renewal that
   failed leaves the function lost whatever stops it. *)
and hold = {
  driver : t;
  process : process;
  machine : Machine.t;
  bus : string;
  fn : Function.t;
  lock : Lock.t;
  mutable vendor_stop : (unit -> [ `Clean | `Lost | `Unknown ]) option;
  mutable vendor_release : (unit -> unit) option;
  mutable unrenewed : bool;
  mutable stopped : [ `Stopped | `Unknown ] option;
  mutable lost : bool;
  mutable opened : bool;
      (* whether its open returned it: one listed in [held] with this unset
         while no open runs is a failed open's, whose bracket an exception
         ended *)
  mutable leaving : bool;
      (* whether its stop began, under [lock]: a hold leaving, still listed,
         whose lock is free is one whose stop an exception cut, and the next
         open, reset or change ends it *)
}

let process parent =
  let exits, spent =
    match parent with
    | None -> (false, Spent.create 1)
    | Some p -> (p.exits, p.spent)
  in
  { mutex = Lock.create (); exits; holds = Lock.create (); held = []; spent }

let here g = Per_process.get g.processes

let make ~name ~memory_bar ~siblings ~nodes ~unreleased ~teardown_ms ~reset
    ~ready matches =
  {
    name;
    memory_bar;
    siblings;
    nodes;
    unreleased;
    teardown_ms;
    reset;
    ready;
    matches;
    processes = Per_process.make process;
  }

(* Work no kernel driver bounds is hung once it has not advanced for 30 s. *)
let hang_ms = 30_000

let index fn i =
  if i < 0 then invalid_argf "Driver.%s: function %d is negative" fn i

let name g i =
  index "name" i;
  if i = 0 then g.name else strf "%s:%d" g.name i

(* Allocates nothing for [Ok], so that an open marked returned reaches its
   caller with nothing that polls between. *)
let named g i = function
  | Ok _ as r -> r
  | Error why -> Error (name g i ^ ": " ^ why)

let buses g m =
  Result.map
    (List.filter_map (fun (id : Machine.id) ->
         if g.matches id then Some id.bus else None))
    (Machine.functions m)

(* Checks *)

(* The bus of function [i] of [m], which the process does not hold. *)
let nth g m i =
  let* all = buses g m in
  let p = here g in
  let held bus =
    Lock.protect p.holds (fun () ->
        List.exists (fun h -> h.machine == m && h.bus = bus) p.held)
  in
  match List.nth_opt all i with
  | None when all = [] ->
      Error (strf "no such function; %s drives none here" g.name)
  | None ->
      Error
        (strf "no such function; %s drives %d here" g.name (List.length all))
  | Some bus ->
      if held bus then Error (bus ^ " is open in this process") else Ok bus

(* Renewals *)

let spent p m = Option.value (Spent.find_opt p.spent m) ~default:[]
let lost p m bus = Lock.protect p.holds (fun () -> List.mem bus (spent p m))

(* Records whether the function at [bus] of [m] is lost, under [holds]. An
   exception before the store leaves the mark as it was. *)
let mark p m bus ~lost =
  let others = List.filter (( <> ) bus) (spent p m) in
  let buses = if lost then bus :: others else others in
  (* The copy shares the table's bindings: [m]'s is removed from the copy and
     a new one added, so that the table published stays as it was. *)
  let t = Spent.copy p.spent in
  Spent.remove t m;
  if buses <> [] then Spent.add t m buses;
  p.spent <- t

(* Resets the taken function [fn] as its vendor does: it reaches none of the
   memory processes that died left then, which goes before the driver asks
   whether the function is ready, whatever it answers. The function is
   marked lost before the reset's first write and unmarked once it is ready,
   so that one whose reset failed or raised, or an exception ended
   anywhere, or that is not ready, stays lost, and its next open renews
   it. *)
let renew_taken g m bus fn =
  let p = here g in
  Lock.protect p.holds (fun () -> mark p m bus ~lost:true);
  let r =
    Function.set_bus_master fn false;
    let* () = g.reset fn in
    let* () = Function.forget fn in
    g.ready fn
  in
  if Result.is_ok r then
    Lock.protect p.holds (fun () -> mark p m bus ~lost:false);
  r

let renew h =
  match renew_taken h.driver h.machine h.bus h.fn with
  | Ok () -> Ok ()
  | Error _ as e ->
      h.unrenewed <- true;
      e
  | exception e ->
      h.unrenewed <- true;
      reraise e

(* Stopping *)

let halted h = Function.released h.fn && not (Function.reaching h.fn)

(* Releases [h]'s function once its stop recorded its answer, under [holds]:
   no open or reset sees the function free while still taken, or lost before
   it is marked. An open that returned releases keeping the memory its
   regions hold, which rig reads and frees after the stop; a failed open's
   regions are gone with it. A release an exception ended is Function's to
   finish (Function.finish_releases). The driver's release follows, outside
   [holds], in which no vendor's lock nests. [h] stays listed until both
   return, so that an exception that ends either, as one from a callback
   inside [holds] on the same thread does, leaves them to the next stop, or
   the next open, reset or change, which ends the stop; each may run
   again. *)
let give_once h =
  let p = h.process in
  let listed =
    Lock.protect p.holds @@ fun () ->
    List.memq h p.held
    && begin
      if h.lost then mark p h.machine h.bus ~lost:true;
      if h.opened then Function.release_keeping_dma h.fn
      else Function.release h.fn;
      true
    end
  in
  if listed then begin
    Option.iter (fun release -> release ()) h.vendor_release;
    Lock.protect p.holds (fun () ->
        p.held <- List.filter (fun h' -> h' != h) p.held)
  end

(* The first call stops the function. A failed open's bracket releases a
   function no write reached as it found it, and loses one its driver started,
   whatever the driver's stop answers. A driver's stop that raises leaves the
   function lost. The answer is recorded with no allocation between the driver's
   stop and its store, so no asynchronous exception has a later stop call it
   again. It runs under [h.lock]. *)
let finish_locked h ~failed =
  match h.stopped with
  | Some s ->
      give_once h;
      s
  | None ->
      let ended =
        match h.vendor_stop with
        | None -> `Clean
        | Some stop -> (
            match stop () with
            | s -> s
            | exception e ->
                h.lost <- true;
                h.stopped <- Some `Unknown;
                let bt = Printexc.get_raw_backtrace () in
                give_once h;
                Printexc.raise_with_backtrace e bt)
      in
      let started = Option.is_some h.vendor_stop in
      h.lost <- h.unrenewed || ended <> `Clean || (failed && started);
      let s =
        match ended with `Unknown -> `Unknown | `Clean | `Lost -> `Stopped
      in
      (h.stopped <-
         match s with `Unknown -> Some `Unknown | `Stopped -> Some `Stopped);
      give_once h;
      s

(* The stop's first step under [h.lock] marks the hold leaving, with nothing
   allocated between the take and the store: a hold found listed and leaving
   under the lock is one whose stop an exception cut. *)
let finish h ~failed =
  Lock.take h.lock;
  h.leaving <- true;
  match finish_locked h ~failed with
  | s ->
      Lock.give h.lock;
      s
  | exception e ->
      Lock.give h.lock;
      reraise e

(* A child of fork inherits its parent's hold, whose function its parent still
   runs. *)
let stop h =
  if h.process != here h.driver then
    invalid_argf "Driver.stop: %s was opened by another process" h.bus;
  finish h ~failed:false

let set_stop h stop =
  Lock.protect h.lock @@ fun () ->
  if Option.is_some h.stopped then
    invalid_argf "Driver.set_stop: %s was stopped" h.bus;
  if Option.is_some h.vendor_stop then
    invalid_argf "Driver.set_stop: %s has a stop already" h.bus;
  h.vendor_stop <- Some stop

let set_release h release =
  Lock.protect h.lock @@ fun () ->
  if Option.is_some h.stopped then
    invalid_argf "Driver.set_release: %s was stopped" h.bus;
  if Option.is_some h.vendor_release then
    invalid_argf "Driver.set_release: %s has a release already" h.bus;
  h.vendor_release <- Some release

(* At exit the process stops the functions it holds. The hook is registered at
   the first open, after the one that turns physical takes' bus mastering off,
   which registers when the library loads: hooks run newest first, so a function
   stops while it still reaches memory. The holds are read without their lock,
   which a stop that gives its function back takes. An exit from a callback
   inside a lock may hold a lock a stop takes: that take raises, and is printed
   as any stop's exception, and the other functions stop. *)
let stop_held g =
  let stop h =
    try ignore (stop h)
    with e ->
      prerr_endline
        (strf "stopping %s at exit: %s" h.bus (Printexc.to_string e))
  in
  List.iter stop (here g).held

(* The thread's signals blocked, its waits included ([rig_shield] and
   [rig_unshield] in [rig_edge.h]): the stops at exit take no signal, whose
   exception would skip the exit handlers after this one. *)
let register_exit g =
  let p = here g in
  if not p.exits then begin
    Stdlib.at_exit (fun () ->
        Rig_edge_primitive.shield ();
        match stop_held g with
        | () -> Rig_edge_primitive.unshield ()
        | exception e ->
            Rig_edge_primitive.unshield ();
            reraise e);
    p.exits <- true
  end

(* Opening *)

(* An unbound function whose kernel driver has not let go of it yet is not
   taken, to open, reset or attach it: the kernel driver's release, which
   writes to it, would race the take's writes. *)
let released g l =
  let bus = Sysfs.bus l in
  if Sysfs.driver l <> None then Ok ()
  else
    match g.unreleased ~root:(Sysfs.root (Sysfs.files l)) bus with
    | None -> Ok ()
    | Some why ->
        Error
          (strf
             "its kernel driver has not let go of %s yet, and writes to it when \
              it does: %s"
             bus why)

(* Takes [fn], vacant ([Function.vacant]). The check and the take hold one lock,
   so that no change comes between them. Through a transport the far machine's
   take locks the function. *)
let take_into g m fn =
  let* () = Function.takeable m (Function.bus fn) in
  match Machine.files m with
  | None -> Function.take_into fn
  | Some files ->
      Sysfs.locked files (Function.bus fn) (fun l ->
          let* () = released g l in
          Function.take_locked_into fn l)

(* Ends what exceptions cut in this process before an open, a reset or a change,
   which all pass here, as a detach passes no take. First the holds of its opens
   of [g] that are no longer live, as their bracket would have: a hold listed
   but never returned, which under [mutex], where no open runs, is one an
   exception ended before its bracket ran, and one found under its lock leaving,
   whose stop an exception cut. The function is renewed where no stop recorded
   an answer, since the open may have written to it before it recorded its stop.
   A hold whose lock another thread holds is live, a stop or a [set_stop] or
   [set_release] running: it is left, never waited for, so that an open never
   waits for a stop, which may itself wait for that open. Then every function of
   any driver released and not given back, which waits for its uses and
   give-back on other threads: none of them takes a lock an open holds, and the
   entries' check refuses a call from inside one on this thread. An exception
   here passes to the caller. One a driver's stop raised leaves its hold stopped
   and released, unlisted once the driver's release returns, as at any stop
   (finish_locked), so that no later open calls that stop again; one that cut a
   release, the function's or the driver's, leaves it to the next. *)
let ended g =
  let p = here g in
  List.iter
    (fun h ->
      if Lock.try_take h.lock then begin
        let dead = (not h.opened) || h.leaving in
        if dead && Option.is_none h.stopped then h.unrenewed <- true;
        match if dead then ignore (finish_locked h ~failed:true) with
        | () -> Lock.give h.lock
        | exception e ->
            Lock.give h.lock;
            reraise e
      end)
    (Lock.protect p.holds (fun () -> p.held));
  Function.finish_held ()

(* A function this process lost, or one a process that died left reaching
   memory, is renewed before the driver starts; one whose renewal fails is
   lost. The exit hook is registered and the hold listed, its function
   vacant, before the take: from the take's first step on, an exception
   leaves the hold for the next open or the exit to end. *)
let open_ g m i f =
  Lock.check "Driver.open_";
  index "open_" i;
  named g i
  @@ Lock.protect (here g).mutex
  @@ fun () ->
  register_exit g;
  ended g;
  let* bus = nth g m i in
  let fn = Function.vacant m bus in
  let p = here g in
  let h =
    {
      driver = g;
      process = p;
      machine = m;
      bus;
      fn;
      lock = Lock.create ();
      vendor_stop = None;
      vendor_release = None;
      unrenewed = false;
      stopped = None;
      lost = false;
      opened = false;
      leaving = false;
    }
  in
  Lock.protect p.holds (fun () -> p.held <- h :: p.held);
  (* A driver's stop that raises here replaces [f]'s answer: the function is
     lost either way. *)
  let failed () = ignore (finish h ~failed:true) in
  match
    let* _ = take_into g m fn in
    let* () =
      if lost p m bus || Function.inherited fn then renew h else Ok ()
    in
    f h fn
  with
  | Ok _ when Option.is_none h.vendor_stop ->
      failed ();
      invalid_argf "Driver.open_: the driver of %s answered Ok with no stop" bus
  | Ok _ as r ->
      (* The last store before the open returns: nothing allocates after it,
         in [Lock.protect]'s give or in [named]. *)
      h.opened <- true;
      r
  | Error _ as e ->
      failed ();
      e
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      failed ();
      Printexc.raise_with_backtrace e bt

(* Changes to the machine *)

(* [f l] for function [i] of [m], which no process takes while it runs: [l] is
   the lock a take holds. *)
let change g fn m i (f : 's. 's Sysfs.lock -> 'a) =
  Lock.check ("Driver." ^ fn);
  index fn i;
  named g i
  @@ Lock.protect (here g).mutex
  @@ fun () ->
  ended g;
  match Machine.files m with
  | None ->
      Error
        (strf "%s is reached through a transport; change its functions there"
           (Option.value (Machine.name m) ~default:"the machine"))
  | Some files ->
      let* bus = nth g m i in
      Sysfs.locked files bus (fun l -> Fail.result (fun () -> f l))

(* What of this process holds the function at [bus]: a device open or mapped,
   or a file of its DRM device the kernel still holds for it. *)
let own files bus nodes =
  match Sysfs.held files bus nodes with
  | Some _ as file -> file
  | None ->
      let me = Unix.getpid () in
      if List.exists (fun (pid, _) -> pid = me) (Sysfs.drm_clients files bus)
      then Some "a file of its DRM device"
      else None

(* A file of the function at [bus] another process holds open or mapped: no
   bound holds its wait, so it is refused at once, naming the process's
   command, as for a daemon of the vendor's such as nvidia-persistenced, which
   must be stopped first. *)
let refuse_held files bus nodes =
  Option.iter
    (fun (pid, file) ->
      let who =
        match Sysfs.command files pid with
        | Some c -> strf "process %d (%s)" pid c
        | None -> strf "process %d" pid
      in
      Fail.fail "%s holds %s open, a file of %s; stop it first" who file bus)
    (Sysfs.held_elsewhere files bus nodes)

(* Why the kernel driver has not let go of the function at [bus], once no
   process holds a file of it: a file of its DRM device the kernel still holds
   for a process, or, unbound, the driver's reason. *)
let kernel_holds g files bus ~bound =
  let me = Unix.getpid () in
  match
    List.find_opt (fun (pid, _) -> pid <> me) (Sysfs.drm_clients files bus)
  with
  | Some (0, command) ->
      Some
        (strf
           "a process of another PID namespace (%s) holds a file of its DRM \
            device"
           command)
  | Some (pid, command) ->
      Some
        (strf "the kernel holds a file of its DRM device for process %d (%s)"
           pid command)
  | None when bound -> None
  | None -> g.unreleased ~root:(Sysfs.root files) bus

(* Waits up to [g.teardown_ms] until the kernel lets go, reading every [poll_s]
   and refusing a process that opens a file meanwhile. Each round reads the
   clock before the kernel's holds, so a release by the deadline counts however
   late the round reads it. *)
let poll_s = 0.1

let let_go g files bus nodes ~bound =
  let deadline = Rig_clock.now () + (g.teardown_ms * 1_000_000) in
  let rec go () =
    refuse_held files bus nodes;
    let late = Rig_clock.now () >= deadline in
    match kernel_holds g files bus ~bound with
    | None -> ()
    | Some why when late -> Fail.fail "%s after %d ms: %s" bus g.teardown_ms why
    | Some _ ->
        Machine.nap poll_s;
        go ()
  in
  go ()

type progress = Detached | Unreleased of string | Part_way of string

(* A kernel driver lets go of a function, writing to it as it does, once the
   last file of its devices goes: a DRM driver's unbind returns first. So
   detach unbinds a kernel driver only once no file remains, refusing at once a
   file a process holds, this one's included, which it would wait for itself,
   and the kernel driver lets go inside the unbind; [unreleased] confirms it
   after. A function on vfio-pci stays as it is, and an unbound one waits for
   [unreleased]. A failure before [keep_off]'s write leaves the machine as it
   was, and one after it part-way. *)
let detach g m i =
  change g "detach" m i (fun l ->
      let files = Sysfs.files l and bus = Sysfs.bus l in
      let nodes = g.nodes ~root:(Sysfs.root files) bus in
      Option.iter
        (Fail.fail "%s is open in this process, through %s" bus)
        (own files bus nodes);
      let remove = g.siblings = Remove in
      let bound =
        match Sysfs.driver l with
        | Some d when d = Sysfs.vfio_pci -> false
        | driver ->
            Option.iter (Fail.fail "%s") (Sysfs.refusal l ~remove);
            let bound = Option.is_some driver in
            let_go g files bus nodes ~bound;
            bound
      in
      Sysfs.keep_off l ~remove;
      (* Behind a translating IOMMU, the memory BAR is resized while every
         function of the device is unbound, before vfio-pci takes them. *)
      let finish () =
        Sysfs.detach l ~remove;
        match
          if bound then g.unreleased ~root:(Sysfs.root files) bus else None
        with
        | Some why -> Unreleased why
        | None ->
            Option.iter (Sysfs.resize l) g.memory_bar;
            Sysfs.bind l ~remove;
            Detached
      in
      match Fail.result finish with Ok d -> d | Error why -> Part_way why)

(* Resets *)

(* Takes the function at [bus] of [m] into a vacant one by [take] and renews it,
   releasing it whatever the take or the reset answers or raises. The handler is
   installed as the vacant function returns, and its release is its first step:
   a release an exception ended is finished by the next open, reset or change,
   and the exception passes as raised. *)
let renew_once g m bus take =
  let fn = Function.vacant m bus in
  match
    let* _ = take fn in
    renew_taken g m bus fn
  with
  | r ->
      Function.release fn;
      r
  | exception e ->
      Function.release fn;
      reraise e

let reset g m i =
  Lock.check "Driver.reset";
  index "reset" i;
  named g i
  @@ Lock.protect (here g).mutex
  @@ fun () ->
  ended g;
  let* bus = nth g m i in
  renew_once g m bus (take_into g m)

(* A kernel driver's probe expects the function as its vendor's reset leaves
   it, whatever ran on it before, in this process or another: a function on no
   kernel driver, or on vfio-pci, is reset first, through a take, while the
   process can take it. The take holds the change's lock, so no other comes
   between.

   On Linux 6.12, an AMD GPU given back to amdgpu after a detach serves its
   render node, but KFD refuses every process until the amdgpu module reloads:
   the unbind left KFD locked. *)
let attach g m i =
  change g "attach" m i (fun l ->
      let siblings = g.siblings = Remove in
      match Sysfs.driver l with
      | Some d when d <> Sysfs.vfio_pci -> Sysfs.attach l ~siblings
      | _ ->
          (* Behind a translating IOMMU an unbound function, as a detach that
             stopped part-way leaves it, is taken through vfio-pci, once its
             kernel driver has let go. *)
          Result.iter_error (Fail.fail "%s") (released g l);
          Sysfs.bind l ~remove:false;
          Result.iter_error (Fail.fail "%s")
            (renew_once g m (Sysfs.bus l) (fun fn ->
                 Function.take_locked_into fn l));
          Sysfs.attach l ~siblings)
