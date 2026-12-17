(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Wire = Rig_remote_proxy.Wire
module Link = Rig_remote_proxy.Link

let fail why =
  print_endline why;
  exit 1

(* Crowding *)

(* The descriptors a crowded agent may hold: more than it opens to serve. *)
let crowd = 256

(* Descriptors past select's FD_SETSIZE, 1024 on Linux and macOS, and the
   limit of descriptors that holds them and the job's. *)
let past = 1100
let high = 4096

(* Holds [past] descriptors, its limit raised to [high]. *)
let hold_high () =
  let e = Rig_support.set_descriptor_limit high in
  if e <> 0 then fail (Printf.sprintf "raising descriptors: %d" e);
  List.init past (fun _ -> Unix.dup ~cloexec:true Unix.stdout)

(* Runs the commands of mode "crowded" from stdin until its end. *)
let crowding () =
  let rec fill held =
    match Unix.dup ~cloexec:true Unix.stdout with
    | fd -> fill (fd :: held)
    | exception Unix.Unix_error (Unix.EMFILE, _, _) -> held
    | exception Unix.Unix_error (e, _, _) ->
        fail ("filling descriptors: " ^ Unix.error_message e)
  in
  let rec take held =
    match In_channel.input_line stdin with
    | Some "fill" ->
        let held = fill held in
        print_endline "full";
        take held
    | Some "free" ->
        List.iter Unix.close held;
        print_endline "freed";
        take []
    | Some _ | None -> ()
  in
  take []

(* The devices the openers made. *)
let opened = ref []

let mem () =
  let open_ i = Result.get_ok (Rig.software (Printf.sprintf "MEM:%d" i)) in
  match (open_ 0, open_ 1) with
  | a, b ->
      opened := a :: b :: !opened;
      Ok [ a; b ]
  | exception Failure e -> Error e

let polled () =
  let open_ i = fst (Rig_support.Polled.open_ (Printf.sprintf "POLLED:%d" i)) in
  let a = open_ 0 in
  let b = open_ 1 in
  opened := a :: b :: !opened;
  Ok [ a; b ]

let tight () =
  let d, _ = Rig_support.Polled.open_ ~capacity:3 "TIGHT:0" in
  opened := d :: !opened;
  Ok [ d ]

let hidden () =
  let d, _ = Rig_support.Polled.open_ ~host_visible:false "HIDDEN:0" in
  opened := d :: !opened;
  Ok [ d ]

(* GATED's Polled device, for mode "gated"'s commands. The host does not address
   its memory, so a fill of it runs on its queue and sleeps. *)
let gated_dev = Atomic.make None

let gated () =
  let d, p = Rig_support.Polled.open_ ~host_visible:false "GATED:0" in
  Atomic.set gated_dev (Some p);
  opened := d :: !opened;
  Ok [ d ]

(* Runs the commands of mode "gated" from stdin until its end, each on GATED's
   device, which must be open. *)
let gating () =
  let module P = Rig_support.Polled in
  let dev () =
    match Atomic.get gated_dev with
    | Some p -> p
    | None -> fail "GATED is not open"
  in
  let rec blocked calls p =
    if calls p = 0 then begin
      Thread.delay 0.001;
      blocked calls p
    end
  in
  let rec take () =
    let run f reply =
      f (dev ());
      print_endline reply;
      take ()
    in
    match In_channel.input_line stdin with
    | Some "gate" -> run P.gate "gated"
    | Some "asleep" -> run (blocked P.sleepers) "asleep"
    | Some "open" -> run P.open_gate "opened"
    | Some "gate locates" -> run P.gate_locates "locates gated"
    | Some "locating" -> run (blocked P.locaters) "locating"
    | Some "open locates" -> run P.open_locates "locates opened"
    | Some _ | None -> ()
  in
  take ()

let mapless () =
  let d, _ = Rig_support.Polled.open_ ~maps_host:false "MAPLESS:0" in
  opened := d :: !opened;
  Ok [ d ]

let untimed () =
  let d, _ = Rig_support.Polled.open_ ~timed:false "UNTIMED:0" in
  opened := d :: !opened;
  Ok [ d ]

(* BOUNDED's bytes, which the suites state too. *)
let bounded_bytes = 1 lsl 20

let bounded () =
  let d, _ =
    Rig_support.Polled.open_ ~budget:bounded_bytes ~memory:bounded_bytes
      "BOUNDED:0"
  in
  opened := d :: !opened;
  Ok [ d ]

let faulty () =
  let d, p = Rig_support.Polled.open_ "FAULTY:0" in
  Rig_support.Polled.fail_at p 1 (`Fault "the agent's device faulted");
  opened := d :: !opened;
  Ok [ d ]

let metal () =
  Result.map
    (fun d ->
      opened := d :: !opened;
      [ d ])
    (Rig.open_ (Rig_metal.gpu 0))

let kinds =
  [
    ("MEM", mem);
    ("POLLED", polled);
    ("TIGHT", tight);
    ("DISK", fun () -> Ok [ Rig_disk.device ]);
    ("FAULTY", faulty);
    ("HIDDEN", hidden);
    ("GATED", gated);
    ("MAPLESS", mapless);
    ("UNTIMED", untimed);
    ("BOUNDED", bounded);
    ("METAL", metal);
    ("NONE", fun () -> Error "no such hardware");
    ("RAISE", fun () -> failwith "the opener raised");
    ( "COLLECT",
      fun () ->
        Gc.full_major ();
        Ok [] );
    ( "LOUD",
      fun () ->
        print_endline "opening LOUD";
        Ok [] );
  ]

(* Prints how a served job ended. *)
let report = function
  | Ok () ->
      print_endline "closed";
      List.iter
        (fun d ->
          if Rig.lost d <> Some "closed" then
            Printf.printf "open: %s\n%!" (Rig.name d))
        (List.rev !opened);
      opened := []
  | Error why ->
      Printf.printf "failed: %s\n%!" why;
      exit 2

let serve a = report (Rig_remote.serve a kinds)

let listen key port =
  match Rig_remote.listen ~key "127.0.0.1" port with
  | Error why -> fail why
  | Ok a ->
      Printf.printf "%d\n%!" (Rig_remote.port a);
      a

(* Copies [src]'s bytes to [dst] until [src] ends, then ends [dst]'s. *)
let relay src dst =
  let b = Bytes.create 65536 in
  let rec put n at = if at < n then put n (at + Unix.write dst b at (n - at)) in
  let rec go () =
    match Unix.read src b 0 (Bytes.length b) with
    | 0 | (exception Unix.Unix_error _) -> (
        try Unix.shutdown dst Unix.SHUTDOWN_SEND with Unix.Unix_error _ -> ())
    | n -> ( match put n 0 with () -> go () | exception Unix.Unix_error _ -> ())
  in
  go ()

(* Relays each connection to [port] both ways on threads of the process, so
   what the agent sends last, its close, leaves only once the relay has passed
   it. [relayed port] is a function that returns once every relay has ended:
   the process must not exit before, or its relays end with it. *)
let relayed port =
  let running = ref 0 and m = Mutex.create () and ended = Condition.create () in
  let finished () =
    Mutex.protect m (fun () ->
        decr running;
        Condition.broadcast ended)
  in
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 8;
  (match Unix.getsockname l with
  | Unix.ADDR_INET (_, p) -> Printf.printf "%d\n%!" p
  | Unix.ADDR_UNIX _ -> fail "no port");
  let lock = Mutex.create () and opened = Condition.create () in
  let go = ref false in
  ignore
    (Thread.create
       (fun () ->
         ignore (In_channel.input_line stdin);
         Mutex.protect lock (fun () ->
             go := true;
             Condition.broadcast opened))
       ());
  let pass first fd =
    Fun.protect ~finally:finished @@ fun () ->
    (* Printed under [lock]: the threads of several dials print at once, and
       print_endline writes a line's text and its newline separately, so two
       of them could leave "dialleddialled". *)
    if not first then
      Mutex.protect lock (fun () ->
          print_endline "dialled";
          while not !go do
            Condition.wait opened lock
          done);
    let up = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
    Unix.connect up (Unix.ADDR_INET (Unix.inet_addr_loopback, port));
    let down = Thread.create (fun () -> relay fd up) () in
    relay up fd;
    Thread.join down
  in
  let rec loop first =
    let fd, _ = Unix.accept ~cloexec:true l in
    Mutex.protect m (fun () -> incr running);
    ignore (Thread.create (pass first) fd);
    loop false
  in
  ignore (Thread.create loop true);
  fun () ->
    Mutex.protect m @@ fun () ->
    while !running > 0 do
      Condition.wait ended m
    done

let deaf key =
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 1;
  (match Unix.getsockname l with
  | Unix.ADDR_INET (_, p) -> Printf.printf "%d\n%!" p
  | Unix.ADDR_UNIX _ -> fail "no port");
  let fd, _ = Unix.accept ~cloexec:true l in
  Unix.close l;
  match Wire.accept fd ~key ~admit:(fun _ -> Ok ()) with
  | Error why -> fail why
  | Ok _ ->
      let j = Link.job () in
      let l = Link.make j fd ~name:"controller" ~peer:Wire.Controller in
      let rec drain () =
        match Link.next l with
        | Ok Wire.Close -> print_endline "closed"
        | Ok _ -> drain ()
        | Error why ->
            Printf.printf "failed: %s\n%!" why;
            exit 2
      in
      drain ()

let main () =
  if Sys.argv.(1) = "helper" then begin
    print_endline "helper ready";
    ignore (In_channel.input_line stdin);
    exit 0
  end;
  let key =
    match Rig_remote.read_key Sys.argv.(1) with
    | Ok k -> k
    | Error why -> fail why
  in
  let mode = if Array.length Sys.argv > 2 then Sys.argv.(2) else "" in
  if mode = "deaf" then
    deaf (In_channel.with_open_bin Sys.argv.(1) In_channel.input_all)
  else begin
    if mode = "crowded" then begin
      let e = Rig_support.set_descriptor_limit crowd in
      if e <> 0 then fail (Printf.sprintf "limiting descriptors: %d" e)
    end;
    let held = if mode = "high" then hold_high () else [] in
    let a, relays_end =
      if mode <> "held" then (listen key 0, ignore)
      else
        match Rig_remote.listen ~key "127.0.0.1" 0 with
        | Error why -> fail why
        | Ok a -> (a, relayed (Rig_remote.port a))
    in
    if mode = "crowded" then ignore (Thread.create crowding ());
    if mode = "gated" then ignore (Thread.create gating ());
    let helper =
      if mode <> "helper" then None
      else
        let exe = Sys.executable_name in
        Some
          (Unix.create_process exe [| exe; "helper" |] Unix.stdin Unix.stdout
             Unix.stderr)
    in
    if mode = "together" then begin
      (* Two domains serve [a] at once: one raises, the other serves. Reported
         once both ended, the raise first: the domain that raises may start
         after the job closed. *)
      let attempt () =
        match Rig_remote.serve a kinds with
        | r -> Some r
        | exception Invalid_argument _ -> None
      in
      let other = Domain.spawn attempt in
      let here = attempt () in
      let results = [ here; Domain.join other ] in
      if List.mem None results then print_endline "serve raised";
      List.iter (Option.iter report) results
    end
    else serve a;
    relays_end ();
    if mode = "again" then serve (listen key (Rig_remote.port a));
    if mode = "linger" then Unix.sleepf 2.;
    Option.iter
      (fun pid ->
        match snd (Unix.waitpid [] pid) with
        | Unix.WEXITED 0 -> print_endline "helper exited"
        | _ -> fail "helper failed")
      helper;
    List.iter Unix.close held;
    if mode = "twice" then
      match Rig_remote.serve a kinds with
      | _ -> print_endline "serve returned"
      | exception Invalid_argument _ -> print_endline "serve raised"
  end;
  exit 0
