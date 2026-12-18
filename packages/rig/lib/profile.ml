(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Def

let strf = Printf.sprintf

type event = Def.event =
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

(* A profile's entries: it takes them while [take]'s function runs, then
   only gives up those it took to [take]'s reads, until its stop. *)
and intake = Open of pending list | Reading of pending list | Closed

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

(* Drops [p]'s pending entries one at a time, then takes no more. Each
   entry leaves [p] before its drop, with nothing that allocates or polls
   between, so an exception between two drops leaves the rest in [p] and
   none is dropped twice. *)
let rec close p =
  match Atomic.get p.pending with
  | (Open [] | Reading []) as before ->
      if not (Atomic.compare_and_set p.pending before Closed) then close p
  | (Open (e :: l) | Reading (e :: l)) as before ->
      if Atomic.compare_and_set p.pending before (Reading l) then e.drop ();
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
  let p = { events = Some []; pending = Atomic.make (Open []) } in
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
  | Open l as before ->
      if not (Atomic.compare_and_set p.pending before (Open (e :: l))) then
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
  | Open l as before ->
      if not (Atomic.compare_and_set p.pending before (Reading l)) then seal p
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

(* What [take_one] answers when [p] has no entry it looks for. *)
let no_pending = { device = Dev.host; value = 0; read = ignore; drop = ignore }

(* [l] without its entry [e], which shares [l]'s tail after [e]. *)
let rec without e = function
  | [] -> []
  | e' :: l -> if e' == e then l else e' :: without e l

(* Takes out of [p] its first entry that [mine] holds of: it, or
   [no_pending] if none, or once [p] is closed. *)
let rec take_one p mine =
  match Atomic.get p.pending with
  | Closed -> no_pending
  | (Open l | Reading l) as before -> (
      match List.find mine l with
      | exception Not_found -> no_pending
      | e ->
          let rest = without e l in
          let after =
            match before with Open _ -> Open rest | _ -> Reading rest
          in
          if Atomic.compare_and_set p.pending before after then e
          else take_one p mine)

(* Gives [e] back to [p], whose [take] then reads it, or drops it once [p] is
   closed. *)
let rec restore p e =
  match Atomic.get p.pending with
  | Closed -> e.drop ()
  | (Open l | Reading l) as before ->
      let after =
        match before with Open _ -> Open (e :: l) | _ -> Reading (e :: l)
      in
      if not (Atomic.compare_and_set p.pending before after) then restore p e

(* What a read does with an entry whose device is lost before its events are
   read: raise [Lost], or give the entry back to its profile, for its [take] to
   raise, and end the reads. *)
type on_lost = Raise | Give_back

(* Reads [p]'s entries that [mine] holds of, newest first, which waits for the
   last value first. Each waits for its value and reads its events. An entry
   leaves [p] as its wait starts and is dropped however its read ends, except as
   [on_lost] gives it back, so an exception, such as [Sys.Break] in the wait,
   leaves the rest in [p]. *)
let rec read on_lost p mine =
  let e = take_one p mine in
  if e != no_pending then
    match
      Dev.wait e.device e.value;
      e.read p
    with
    | () ->
        e.drop ();
        read on_lost p mine
    | exception Dev.Lost _ when on_lost = Give_back -> restore p e
    | exception x ->
        e.drop ();
        Printexc.raise_with_backtrace x (Printexc.get_raw_backtrace ())

let all _ = true

(* Whether [e] is of [d], or of a device of the machine whose host [d] is,
   which [d]'s close closes. *)
let closed_by d e =
  e.device == d
  || match d.machine with Hosts _ -> Dev.same_machine e.device d | _ -> false

let read_closing d =
  if not (Dev.is_host d) then
    List.iter (fun p -> read Give_back p (closed_by d)) (recording ())

let take f =
  Dev.check_held "Profile.take";
  let p = start () in
  match
    let r = f () in
    seal p;
    read Raise p all;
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
