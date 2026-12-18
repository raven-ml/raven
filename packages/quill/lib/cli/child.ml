(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The runner's replies are read from their descriptor into [pending], not
   through a channel, so that a run can wait for them and for the capture to
   grow at once: [Unix.select] cannot see what a channel buffered. *)
type t = {
  pid : int;
  requests : out_channel;
  replies : Unix.file_descr;
  mutable pending : Bytes.t;
  mutable length : int; (* The bytes of [pending] read and not yet taken. *)
  capture : Unix.file_descr; (* Open for reading and emptying. *)
  libraries : string list;
  reaping : Mutex.t;
      (* Held to signal or reap [pid], so that no signal reaches a process that
         reused it once reaped. *)
  mutable reaped : bool;
}

let libraries t = t.libraries

let environment () =
  Unix.environment () |> Array.to_list
  |> List.filter (fun v -> not (String.starts_with ~prefix:"OCAMLRUNPARAM=" v))
  |> Array.of_list

let describe = function
  | Unix.WEXITED n -> Printf.sprintf "exited with code %d" n
  | WSIGNALED s -> Printf.sprintf "was killed by signal %d" s
  | WSTOPPED s -> Printf.sprintf "was stopped by signal %d" s

(* How often [reap] looks for the end of a runner. *)
let reap_interval = 0.01

(* The seconds a runner has, once its requests closed, to exit, which runs its
   [at_exit] functions, before it is killed. *)
let exit_grace = 2.

(* [look t] is whether [t] runs, ended, or was reaped by another thread. It
   holds [t.reaping] only for the look, so that a Stop can still signal a runner
   that closed its replies and runs on. *)
let look t =
  Mutex.protect t.reaping @@ fun () ->
  if t.reaped then `Reaped
  else
    match Unix.waitpid [ WNOHANG ] t.pid with
    | 0, _ -> `Running
    | _, status ->
        t.reaped <- true;
        `Ended status
    | exception Unix.Unix_error (ECHILD, _, _) ->
        t.reaped <- true;
        `Reaped

(* [reap ?check ?by t] waits until [by] for [t] to end. It is [None] if another
   thread reaped it or the deadline passed. Between looks another thread can
   still signal the runner. *)
let rec reap ?check ?(by = infinity) t =
  Option.iter (fun f -> f ()) check;
  match look t with
  | `Ended status -> Some status
  | `Reaped -> None
  | `Running when Unix.gettimeofday () >= by -> None
  | `Running ->
      Unix.sleepf reap_interval;
      reap ?check ~by t

(* [died ?check t] waits for [t], whose replies ended, and says how it died. *)
let died ?check t =
  match reap ?check t with
  | Some status -> describe status
  | None -> "was killed"

let signal t s =
  Mutex.protect t.reaping @@ fun () ->
  if not t.reaped then try Unix.kill t.pid s with Unix.Unix_error _ -> ()

(* Windows cannot send SIGINT to one process: there [Unix.kill] sends only
   SIGKILL and raises [Invalid_argument] otherwise. Live sessions, which
   interrupt, are not supported there. *)
let interrupt t = signal t Sys.sigint
let abort t = signal t Sys.sigkill

let close_fd fd = try Unix.close fd with Unix.Unix_error _ -> ()

let kill t =
  close_out_noerr t.requests;
  close_fd t.replies;
  close_fd t.capture;
  abort t;
  ignore (reap t : Unix.process_status option)

(* A runner that reads the end of its requests exits 0. The replies stay open
   while it exits, so that what its [at_exit] functions write breaks no pipe.
   The kill comes last however the wait ends, so that a [check] that raises
   leaves no runner behind. *)
let close ?check t =
  close_out_noerr t.requests;
  Fun.protect ~finally:(fun () -> kill t) @@ fun () ->
  ignore
    (reap ?check t ~by:(Unix.gettimeofday () +. exit_grace)
      : Unix.process_status option)

(* Replies *)

let chunk = 65536

(* [read t] reads what the replies hold, and is [false] at their end. *)
let read t =
  if Bytes.length t.pending - t.length < chunk then begin
    let grown = Bytes.create (t.length + chunk) in
    Bytes.blit t.pending 0 grown 0 t.length;
    t.pending <- grown
  end;
  match Unix.read t.replies t.pending t.length chunk with
  | 0 -> false
  | n ->
      t.length <- t.length + n;
      true
  | exception Unix.Unix_error (EINTR, _, _) -> true

(* [receive ?check t ~timeout] waits at most [timeout] seconds, or without end
   when it is negative, for the replies to hold a byte, then reads every byte
   they hold. It is [false] at their end. *)
let receive ?check t ~timeout =
  let rec more timeout =
    Option.iter (fun f -> f ()) check;
    match Unix.select [ t.replies ] [] [] timeout with
    | [], _, _ -> true
    | _ -> read t && more 0.
    | exception Unix.Unix_error (EINTR, _, _) -> true
  in
  more timeout

let drop t n =
  Bytes.blit t.pending n t.pending 0 (t.length - n);
  t.length <- t.length - n

(* [take t] is the next whole reply read, if any. *)
let take t : Quill_protocol.reply option =
  if t.length < Marshal.header_size then None
  else
    let size = Marshal.total_size t.pending 0 in
    if t.length < size then None
    else
      let reply = Marshal.from_bytes t.pending 0 in
      drop t size;
      Some reply

(* [line t] is the first line read, without its newline, if a whole one is. *)
let line t =
  let rec find i =
    if i >= t.length then None
    else if Bytes.get t.pending i = '\n' then Some i
    else find (i + 1)
  in
  Option.map
    (fun i ->
      let s = Bytes.sub_string t.pending 0 i in
      drop t (i + 1);
      s)
    (find 0)

(* How often a wait calls its [check]. A signal can come just before the wait
   blocks, and interrupt nothing. *)
let check_interval = 0.05

(* [wait check] is how long a wait for replies blocks: without a [check], until
   they come. *)
let wait check = if Option.is_some check then check_interval else -1.

(* [next ?check t get] waits for what [get] takes, and is [None] at the replies'
   end. *)
let rec next ?check t get =
  match get t with
  | Some v -> Some v
  | None ->
      let open_ = receive ?check t ~timeout:(wait check) in
      if open_ then next ?check t get else get t

(* Starting *)

(* [ready ~check ~exe t] reads the version line and the ready reply. *)
let ready ~check ~exe t =
  let fail e = Error (Printf.sprintf "the runner %s %s" exe e) in
  let ended () = fail (died ~check t ^ " before it was ready") in
  match next ~check t line with
  | None -> ended ()
  | Some l -> (
      match Quill_protocol.check_version l with
      | Error e -> fail e
      | Ok () -> (
          match next ~check t take with
          | None -> ended ()
          | Some (Ready (Ok libraries)) -> Ok { t with libraries }
          | Some (Ready (Error e)) -> fail ("cannot run cells: " ^ e)
          | Some (Mark _ | Input _ | Ran _ | Restored _ | Replace _ | Forgot) ->
              fail "answered before it was ready"))

(* Without accept4, as on macOS, [Unix.accept] sets the accepted socket's
   close-on-exec flag only once accept returned and the runtime lock is taken
   again, and a process another thread starts in between inherits the socket. A
   runner that inherits a page's socket keeps the page from ever reading the end
   of its answer. [descriptors] keeps accepts and process starts apart.
   [Unix.pipe] and [Unix.socket] set the flag without releasing the lock, so
   they need no such care; holding [descriptors] while making them costs
   nothing. *)
let descriptors = Mutex.create ()
let creating f = Mutex.protect descriptors f

(* Until ownership passes to the caller, undo each acquisition if the next one
   fails. The child's pipe ends always close here. *)
let on_failure undo f =
  match f () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      undo ();
      Printexc.raise_with_backtrace e bt

let launch ~exe ~dir path =
  creating @@ fun () ->
  let capture = Unix.openfile path [ O_RDWR; O_CLOEXEC ] 0 in
  on_failure (fun () -> close_fd capture) @@ fun () ->
  let replies, output = Unix.pipe ~cloexec:true () in
  Fun.protect ~finally:(fun () -> close_fd output) @@ fun () ->
  on_failure (fun () -> close_fd replies) @@ fun () ->
  let input, write = Unix.pipe ~cloexec:true () in
  Fun.protect ~finally:(fun () -> close_fd input) @@ fun () ->
  let requests =
    on_failure
      (fun () -> close_fd write)
      (fun () -> Unix.out_channel_of_descr write)
  in
  on_failure (fun () -> close_out_noerr requests) @@ fun () ->
  let pending = Bytes.create chunk and reaping = Mutex.create () in
  let pid =
    Unix.create_process_env exe
      [| exe; Quill_protocol.child_argument; dir; path |]
      (environment ()) input output Unix.stderr
  in
  {
    pid;
    requests;
    replies;
    pending;
    length = 0;
    capture;
    libraries = [];
    reaping;
    reaped = false;
  }

(* Remove the capture's name once the runner has opened it. An interruption
   before its first reply must also stop the runner. *)
let spawn ~check ~dir exe =
  check ();
  let fail e = Error (Printf.sprintf "the runner %s: %s" exe e) in
  try
    let path = Filename.temp_file "quill" ".out" in
    Fun.protect ~finally:(fun () ->
        try Sys.remove path with Sys_error _ -> ())
    @@ fun () ->
    let t = launch ~exe ~dir path in
    match on_failure (fun () -> kill t) (fun () -> ready ~check ~exe t) with
    | Ok _ as ready -> ready
    | Error _ as error ->
        kill t;
        error
  with
  | Sys_error e -> fail e
  | Unix.Unix_error (e, _, _) -> fail (Unix.error_message e)

(* Running *)

(* How often a run reads the capture of a cell whose outputs stream. *)
let stream_interval = 0.1

(* [read_capture t cut ~fed size] feeds [cut] the capture's bytes from [fed] to
   [size], and is how many it has fed. *)
let read_capture t cut ~fed size =
  let missing = size - fed in
  if missing <= 0 then fed
  else begin
    let b = Bytes.create missing in
    ignore (Unix.lseek t.capture fed SEEK_SET);
    let rec fill off =
      if off >= missing then off
      else
        match Unix.read t.capture b off (missing - off) with
        | 0 -> off
        | n -> fill (off + n)
    in
    let n = fill 0 in
    Quill_protocol.feed cut (Bytes.sub_string b 0 n);
    fed + n
  end

let capture_size t = (Unix.fstat t.capture).st_size

(* [send t request] sends [request], and is [false] when the runner is gone. *)
let send t request =
  match Quill_protocol.write_request t.requests request with
  | () -> true
  | exception Sys_error _ -> false

type shown = {
  outputs : Quill_protocol.output list;
  inputs : Quill_protocol.input list;
}

(* Each round reads the capture's size before the replies, so every mark at an
   offset below that size was sent before the replies were read, and is among
   them: a cut at that size never shows a display's text as plain text. *)
let run ?check ?progress ~unstop ~values t cell =
  Unix.ftruncate t.capture 0;
  let sent = send t (Run { cell; unstop; values }) in
  let inputs = ref [] in
  let cut = Quill_protocol.cut () in
  let fed = ref 0 and grew = ref true in
  let feed size =
    let now = read_capture t cut ~fed:!fed size in
    if now > !fed then grew := true;
    fed := now
  in
  let outputs size =
    feed size;
    { outputs = Quill_protocol.shown cut; inputs = List.rev !inputs }
  in
  let rec decoded () =
    match take t with
    | Some (Mark m) ->
        Quill_protocol.mark cut m;
        grew := true;
        decoded ()
    | Some (Ran ended) -> `Ran ended
    | Some (Input i) ->
        inputs := i :: !inputs;
        grew := true;
        decoded ()
    | Some (Ready _ | Restored _ | Replace _ | Forgot) -> `Out_of_turn
    | None -> `More
  in
  let shown = ref { outputs = []; inputs = [] } in
  let rec loop () =
    let size = capture_size t in
    let open_ = sent && receive ?check t ~timeout:0. in
    match decoded () with
    | `Ran ended -> (outputs (capture_size t), Ok ended)
    | `Out_of_turn ->
        (outputs size, Error "the cell's process answered out of turn")
    | `More when not open_ ->
        let why = died ?check t in
        (outputs (capture_size t), Error ("the cell's process " ^ why))
    | `More ->
        (match progress with
        | None -> ignore (receive ?check t ~timeout:(wait check))
        | Some f ->
            feed size;
            if !grew then begin
              grew := false;
              let now = outputs size in
              if now <> !shown then begin
                shown := now;
                f now
              end
            end;
            ignore (receive ?check t ~timeout:stream_interval));
        loop ()
  in
  loop ()

let restore t ~cell ~cells =
  let sent = send t (Restore { cell; cells }) in
  match if sent then next t take else None with
  | Some ((Restored _ | Replace _) as reply) -> Ok reply
  | Some (Ready _ | Mark _ | Input _ | Ran _ | Forgot) ->
      Error "the runner answered out of turn"
  | None -> Error ("the runner " ^ died t)
