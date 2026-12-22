(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Def

let strf = Printf.sprintf

type event =
  | Work of {
      point : int;
      device : device;
      lane : string;
      name : string;
      start : int;
      stop : int;
    }
  | Span of {
      device : device;
      lane : string;
      name : string;
      start : int;
      stop : int;
    }
  | Allocation of { device : device; time : int; allocated : int }
  | Load of { image : image; binary : string; time : int }
  | Counters of {
      device : device;
      name : string;
      start : int;
      stop : int;
      counters : (string * int array) list;
    }
  | Trace of {
      device : device;
      name : string;
      start : int;
      stop : int;
      part : int;
      data : string;
    }
  | Unmeasured of { device : device; time : int; runs : int }
  | Copy of {
      src : device;
      dst : device;
      bytes : int;
      point : int option;
      start : int;
      stop : int;
    }

(* Taking *)

type t = {
  mutable events : (int * event) list option; [@atomic]
      (* [None] is closed. Closing detaches history from pending callbacks. *)
  pending : intake Atomic.t;
}

(* A profile's entries: it takes them while [take]'s function runs, then only
   gives up those it took to [take]'s reads, until its stop. The count is of the
   entries that closes read ([read_closing]), out of the list until each read
   ends, which [take]'s reads wait for. *)
and intake =
  | Open of pending list * int
  | Reading of pending list * int
  | Closed

and pending = {
  device : device;
  value : int;
  read : t -> unit;
  drop : unit -> unit;
}

let profiles : t list Atomic.t = Atomic.make []
(* Numbers events in the order they are recorded, which orders events of equal
   time. *)
let numbers = Atomic.make 0
let is_open p = Option.is_some (Atomic.Loc.get [%atomic.loc p.events])

let recording () =
  match Atomic.get profiles with
  | [] -> []
  | ps -> if List.exists is_open ps then ps else []

let enabled () = match recording () with [] -> false | _ -> true

(* Drops [p]'s pending entries one at a time, then takes no more. Each entry
   leaves [p] before its drop, with nothing between that allocates or, in native
   code, polls, so an exception between two drops leaves the rest in [p] and
   none is dropped twice. Bytecode polls as it applies the drop: an exception
   raised there loses that drop. *)
let rec close p =
  match Atomic.get p.pending with
  | (Open ([], _) | Reading ([], _)) as before ->
      if not (Atomic.compare_and_set p.pending before Closed) then close p
  | (Open (e :: l, n) | Reading (e :: l, n)) as before ->
      if Atomic.compare_and_set p.pending before (Reading (l, n)) then e.drop ();
      close p
  | Closed -> ()

let close_stopped p = if not (is_open p) then close p

(* Sets the list to [f] of it without the stopped profiles, once their
   entries are dropped: a stop that an exception ended leaves its profile in
   the list with the entries it did not drop. *)
let rec change f =
  let ps = Atomic.get profiles in
  List.iter close_stopped ps;
  if not (Atomic.compare_and_set profiles ps (f (List.filter is_open ps))) then
    change f

let start () =
  let p = { events = Some []; pending = Atomic.make (Open ([], 0)) } in
  change (fun ps -> ps @ [ p ]);
  p

(* Ends [p], stopped by the exchange of its [events], and is the events it
   took. The exchange is the stop, written in line where [p] stops: in
   bytecode the application of a function polls before its first step. An
   exception that ends the call after it, at an allocation or a poll, leaves
   [p] in the list stopped, with the entries it did not drop, and the next
   change drops them and [p]. *)
let finish p events =
  close p;
  change Fun.id;
  Option.value ~default:[] events

let rec pend_one p e =
  match Atomic.get p.pending with
  | Open (l, n) as before ->
      if not (Atomic.compare_and_set p.pending before (Open (e :: l, n))) then
        pend_one p e
  | Reading _ | Closed -> e.drop ()

(* A loop of its own, so that a submit's hand-over builds no closure. *)
let rec pend ps e =
  match ps with
  | [] -> ()
  | p :: ps ->
      pend_one p e;
      pend ps e

(* Takes no more entries into [p]: [take]'s function returned. *)
let rec seal p =
  match Atomic.get p.pending with
  | Open (l, n) as before ->
      if not (Atomic.compare_and_set p.pending before (Reading (l, n))) then
        seal p
  | Reading _ | Closed -> ()

let rec push p x =
  match Atomic.Loc.get [%atomic.loc p.events] with
  | None -> ()
  | Some l as before ->
      if
        not
          (Atomic.Loc.compare_and_set [%atomic.loc p.events] before
             (Some (x :: l)))
      then push p x

let rec push_all ps x =
  match ps with
  | [] -> ()
  | p :: ps ->
      push p x;
      push_all ps x

(* The numbered event is made once and pushed by a loop of its own, so that
   a submit's events build no closure. *)
let add ps e = push_all ps (Atomic.fetch_and_add numbers 1, e)

let record e = match recording () with [] -> () | ps -> add ps e

(* Events *)

let time = function
  | Work w -> w.start
  | Span s -> s.start
  | Allocation a -> a.time
  | Load l -> l.time
  | Counters c -> c.start
  | Trace t -> t.start
  | Unmeasured o -> o.time
  | Copy c -> c.start

let duration = function
  | Work w -> w.stop - w.start
  | Span s -> s.stop - s.start
  | Counters c -> c.stop - c.start
  | Trace t -> t.stop - t.start
  | Copy c -> c.stop - c.start
  | Allocation _ | Load _ | Unmeasured _ -> 0

(* Time order; at equal times longest first. *)
let order e e' =
  match Int.compare (time e) (time e') with
  | 0 -> Int.compare (duration e') (duration e)
  | c -> c

let recorded_order (n, e) (n', e') =
  match order e e' with 0 -> Int.compare n n' | c -> c

(* What [find] answers when [p] has no entry it looks for. *)
let no_pending = { device = Dev.host; value = 0; read = ignore; drop = ignore }

(* The number of [p]'s entries that closes read. *)
let held p =
  match Atomic.get p.pending with
  | Open (_, n) | Reading (_, n) -> n
  | Closed -> 0

(* The takes waiting for an entry a close reads, for {!Rig.profile_waits}. *)
let waiting = Atomic.make 0
let waits () = Atomic.get waiting

(* Waits while a close reads one of [p]'s entries, which its read moves into [p]
   or gives back. The read runs with its signals blocked and waits for no work
   ([read_held]), so the wait is short. *)
let await_closes p =
  Atomic.incr waiting;
  match
    while held p > 0 do
      Domain.cpu_relax ()
    done
  with
  | () -> Atomic.decr waiting
  | exception x ->
      Atomic.decr waiting;
      Printexc.raise_with_backtrace x (Printexc.get_raw_backtrace ())

(* Waits for [e]'s value and reads its events into [p], raising [Lost] if its
   device is lost before they are read. [e] is dropped however its read ends. *)
let read_one p e =
  match
    Dev.wait e.device e.value;
    e.read p
  with
  | () -> e.drop ()
  | exception x ->
      e.drop ();
      Printexc.raise_with_backtrace x (Printexc.get_raw_backtrace ())

(* Reads the entries [p] took into it, newest first, which waits for the last
   value first. An entry leaves [p] as its wait starts, so an exception, such as
   [Lost] or [Sys.Break] in the wait, leaves the rest in [p] for [finish] to
   drop. With none left, it waits for those that closes read, which may give one
   back. Each step decides from one read of [p]'s entries, so that an entry a
   close gives back between a look at the list and one at the count is still
   read. *)
let rec read_all p =
  match Atomic.get p.pending with
  | Reading (e :: l, n) as before ->
      if Atomic.compare_and_set p.pending before (Reading (l, n)) then
        read_one p e;
      read_all p
  | Reading ([], n) when n > 0 ->
      await_closes p;
      read_all p
  | Open _ | Reading ([], _) | Closed -> ()

(* [p]'s first entry that [mine] holds of, which stays in [p], or [no_pending]
   if none, or once [p] is closed. *)
let find p mine =
  match Atomic.get p.pending with
  | Closed -> no_pending
  | Open (l, _) | Reading (l, _) -> (
      match List.find mine l with exception Not_found -> no_pending | e -> e)

(* [l] without its entry [e], which shares [l]'s tail after [e]. *)
let rec without e = function
  | [] -> []
  | e' :: l -> if e' == e then l else e' :: without e l

(* Moves [e] out of [p]'s list into its count of entries that closes read:
   whether [e] was in the list, which another read may have taken it from. *)
let rec hold p e =
  match Atomic.get p.pending with
  | Closed -> false
  | (Open (l, n) | Reading (l, n)) as before ->
      List.memq e l
      &&
      let rest = without e l in
      let after =
        match before with
        | Open _ -> Open (rest, n + 1)
        | _ -> Reading (rest, n + 1)
      in
      Atomic.compare_and_set p.pending before after || hold p e

(* Ends a close's read of [e], held, and with [back] gives [e] back to [p],
   whose [take] then reads it, or drops it once [p] is closed. *)
let rec release p e back =
  match Atomic.get p.pending with
  | Closed -> if back then e.drop ()
  | (Open (l, n) | Reading (l, n)) as before ->
      let l = if back then e :: l else l in
      let after =
        match before with Open _ -> Open (l, n - 1) | _ -> Reading (l, n - 1)
      in
      if not (Atomic.compare_and_set p.pending before after) then
        release p e back

(* A close's read of [p]'s entry [e], whose value is reached: whether the close
   reads on. Held, [e] leaves [p] for its read, which [take]'s reads wait for,
   and is dropped, or goes back to [p] if its device is lost, for its [take] to
   raise. An entry [take] took meanwhile is its own. *)
let read_held p e =
  if not (hold p e) then true
  else
    match e.read p with
    | () ->
        release p e false;
        e.drop ();
        true
    | exception Dev.Lost _ ->
        release p e true;
        false
    | exception x ->
        release p e false;
        e.drop ();
        Printexc.raise_with_backtrace x (Printexc.get_raw_backtrace ())

(* Reads [p]'s entries that [mine] holds of for a close, one at a time. Each
   waits for its value while it stays in [p], where [take] may read it, then,
   with the thread's signals blocked, is read ([read_held]). A device lost in
   the wait or the read leaves the entry in [p] for its [take] to raise, and
   ends the reads; an exception, such as [Sys.Break] in a wait, leaves the entry
   and the rest in [p]. *)
let rec read_mine p mine =
  let e = find p mine in
  if e != no_pending then
    match Dev.wait e.device e.value with
    | exception Dev.Lost _ -> ()
    | () -> if Dev.masked (fun () -> read_held p e) then read_mine p mine

(* Whether [e] is of [d], or of a device of the machine whose host [d] is,
   which [d]'s close closes. *)
let closed_by d e =
  e.device == d
  || match d.machine with Hosts _ -> Dev.same_machine e.device d | _ -> false

let read_closing d =
  if not (Dev.is_host d) then
    List.iter (fun p -> read_mine p (closed_by d)) (recording ())

let take f =
  Dev.check_held "Profile.take";
  let p = start () in
  match
    let r = f () in
    seal p;
    read_all p;
    r
  with
  | r ->
      let events = Atomic.Loc.exchange [%atomic.loc p.events] None in
      let events = finish p events in
      (r, List.map snd (List.stable_sort recorded_order events))
  | exception e ->
      (* Stopped first, before the backtrace is taken, whose allocation an
         asynchronous exception may interrupt. *)
      let events = Atomic.Loc.exchange [%atomic.loc p.events] None in
      ignore (finish p events);
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let span name f =
  match recording () with
  | [] -> f ()
  | ps ->
      let lane = strf "domain %d" (Domain.self () :> int) in
      let start = Rig_clock.now () in
      let finish () =
        let stop = Rig_clock.now () in
        add ps (Span { device = Dev.host; lane; name; start; stop })
      in
      Fun.protect ~finally:finish f

(* Chrome's trace event format *)

(* [s] as a JSON string; malformed UTF-8 becomes U+FFFD. *)
let string oc s =
  output_char oc '"';
  let rec go i =
    if i < String.length s then begin
      let d = String.get_utf_8_uchar s i in
      let n = Uchar.utf_decode_length d in
      (if not (Uchar.utf_decode_is_valid d) then output_string oc "\u{FFFD}"
       else
         match s.[i] with
         | '"' -> output_string oc "\\\""
         | '\\' -> output_string oc "\\\\"
         | '\n' -> output_string oc "\\n"
         | '\r' -> output_string oc "\\r"
         | '\t' -> output_string oc "\\t"
         | c when Char.code c < 0x20 ->
             Printf.fprintf oc "\\u%04x" (Char.code c)
         | _ -> output_substring oc s i n);
      go (i + n)
    end
  in
  go 0;
  output_char oc '"'

(* [ns] nanoseconds in microseconds. *)
let micros oc ns =
  if ns < 0 then output_char oc '-';
  Printf.fprintf oc "%d.%03d" (abs ns / 1000) (abs ns mod 1000)

let device_of = function
  | Work w -> w.device
  | Span s -> s.device
  | Allocation a -> a.device
  | Load l -> l.image.idev
  | Counters c -> c.device
  | Trace t -> t.device
  | Unmeasured o -> o.device
  | Copy c -> c.src

let output_chrome_trace oc events =
  let events = List.stable_sort order events in
  let origin = match events with [] -> 0 | e :: _ -> time e in
  let pids = Hashtbl.create 8 and tids = Hashtbl.create 8 in
  let first = ref true in
  let next () = if !first then first := false else output_string oc ",\n" in
  let meta ~pid ~tid what name =
    next ();
    Printf.fprintf oc
      "{\"ph\":\"M\",\"pid\":%d,\"tid\":%d,\"name\":\"%s\",\"args\":{\"name\":"
      pid tid what;
    string oc name;
    output_string oc "}}"
  in
  let pid d =
    match Hashtbl.find_opt pids d.opened with
    | Some pid -> pid
    | None ->
        let pid = Hashtbl.length pids + 1 in
        Hashtbl.add pids d.opened pid;
        meta ~pid ~tid:0 "process_name" d.name;
        pid
  in
  let tid d pid lane =
    match Hashtbl.find_opt tids (d.opened, lane) with
    | Some tid -> tid
    | None ->
        let tid = Hashtbl.length tids + 1 in
        Hashtbl.add tids (d.opened, lane) tid;
        meta ~pid ~tid "thread_name" lane;
        tid
  in
  output_string oc "{\"traceEvents\":[\n";
  List.iter
    (fun e ->
      let d = device_of e in
      let pid = pid d in
      let tid =
        match e with
        | Work w -> tid d pid w.lane
        | Span s -> tid d pid s.lane
        | Counters _ -> tid d pid "counters"
        | Copy _ -> tid d pid "copy"
        | Allocation _ | Load _ | Trace _ | Unmeasured _ -> 0
      in
      next ();
      let ph =
        match e with
        | Work _ | Span _ | Counters _ | Copy _ -> "X"
        | Allocation _ -> "C"
        | Load _ | Trace _ | Unmeasured _ -> "i"
      in
      Printf.fprintf oc "{\"ph\":\"%s\",\"pid\":%d,\"tid\":%d,\"ts\":" ph pid
        tid;
      micros oc (time e - origin);
      (match e with
      | Work { start; stop; name; _ } | Span { start; stop; name; _ } ->
          output_string oc ",\"dur\":";
          micros oc (stop - start);
          output_string oc ",\"name\":";
          string oc name
      | Counters c ->
          output_string oc ",\"dur\":";
          micros oc (c.stop - c.start);
          output_string oc ",\"name\":";
          string oc c.name;
          output_string oc ",\"args\":{";
          List.iteri
            (fun i (name, values) ->
              if i > 0 then output_char oc ',';
              string oc name;
              Printf.fprintf oc ":%d" (Array.fold_left ( + ) 0 values))
            c.counters;
          output_char oc '}'
      | Copy c ->
          output_string oc ",\"dur\":";
          micros oc (c.stop - c.start);
          output_string oc ",\"name\":\"copy\",\"args\":{\"to\":";
          string oc c.dst.name;
          Printf.fprintf oc ",\"bytes\":%d}" c.bytes
      | Trace t ->
          output_string oc ",\"s\":\"p\",\"name\":";
          string oc t.name;
          Printf.fprintf oc ",\"args\":{\"part\":%d,\"bytes\":%d}" t.part
            (String.length t.data)
      | Unmeasured o ->
          Printf.fprintf oc
            ",\"s\":\"p\",\"name\":\"unmeasured\",\"args\":{\"runs\":%d}"
            o.runs
      | Allocation a ->
          Printf.fprintf oc ",\"name\":\"memory\",\"args\":{\"allocated\":%d}"
            a.allocated
      | Load _ -> output_string oc ",\"s\":\"p\",\"name\":\"load\"");
      output_char oc '}')
    events;
  output_string oc "\n]}\n"
