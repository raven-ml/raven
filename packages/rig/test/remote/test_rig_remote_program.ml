(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Programs of rig.program loaded and run on an agent's devices: they leave the
   bytes they leave on this machine's. *)

open Windtrap
open Remote_job
open Remote_program
module G = Rig_program
module P = Rig_support.Polled

(* Four runs' ints [(groups, trips)]. The last's trips are negative: no
   trip. *)
let frames = [ (8, 1); (3, 0); (5, 4); (3, -1) ]

(* The inputs' bytes after each of [frames], by the description's own
   account: memory 0 keeps what each run's fill leaves. *)
let model () =
  let memory = Array.make 8 0 in
  List.map
    (fun (groups, trips) ->
      for i = 0 to groups - 1 do
        memory.(i) <- 100 + (10 * trips) + i
      done;
      (words 8 (fun i -> memory.(i)), le64 (max 0 trips)))
    frames

(* [frames]' runs of the description on [ds], their inputs' bytes after
   each. *)
let runs ds =
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load
         (description (archs (with_host ds)))
         (Iarray.of_array (with_host ds)))
  in
  List.map
    (fun (groups, trips) ->
      let x = far_of_string ds.(1) (String.make size '\000') in
      let c = far_of_string ds.(0) (le64 0) in
      ignore
        (G.run p
           {
             inputs = [| x; c |];
             ints = [| groups; trips |];
           });
      (read x, read c))
    frames

let here () =
  let open_ i =
    fst (P.open_ (Printf.sprintf "program-here:%d-%d" i (Unix.getpid ())))
  in
  [| open_ 0; open_ 1 |]

(* A program loaded here and on an agent leaves equal bytes. *)
let same_bytes () =
  let local = runs (here ()) in
  equal ~msg:"here, by the description's own account"
    (list (pair string string))
    (model ()) local;
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let far = runs (Array.of_list (polled h)) in
  equal ~msg:"on the agent" (list (pair string string)) local far

(* A run over an input of no bytes, whether memory of none or a view of none,
   leaves the bytes it leaves here, and the job goes on. *)
let empty_input () =
  let runs ds =
    let p =
      require_ok ~pp:Format.pp_print_string
        (G.load
           (reading ~bytes:0 (archs (with_host ds)))
           (Iarray.of_array (with_host ds)))
    in
    let run empty =
      let x = far_of_string ds.(1) (String.make size '\000') in
      let c = far_of_string ds.(0) (le64 0) in
      let groups, trips = List.hd frames in
      Array.iter Rig.Point.wait
        (G.run p { inputs = [| x; c; empty |]; ints = [| groups; trips |] });
      (read x, read c)
    in
    let none = run (Rig.Buffer.create ds.(0) 0) in
    let some = Rig.Buffer.create ds.(0) 8 in
    [ none; run (Rig.Buffer.view some ~first:8 ~length:0) ]
  in
  let expected = List.hd (model ()) in
  let same ~msg =
    equal ~msg (list (pair string string)) [ expected; expected ]
  in
  same ~msg:"here" (runs (here ()));
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  same ~msg:"on the agent" (runs (Array.of_list (polled h)));
  equal ~msg:"the job's failure" (option string) None (Rig_remote.failed j)

(* Uploads *)

let gated_device h =
  List.hd (require_ok ~pp:Format.pp_print_string (Rig_remote.devices h "GATED"))

(* Holds the agent's order at the gate, with a fill of a GATED buffer. *)
let hold_order held tell =
  tell "gate" "gated";
  ignore (Rig.Buffer.submit_fill held 'g');
  tell "asleep" "asleep"

let start_copy src dst =
  let n = Rig.Buffer.length src in
  ignore
    (Rig.Buffer.submit_copy ~src ~dst
       [|
         {
           Rig.Buffer.src_offset = 0;
           dst_offset = 0;
           width = n;
           rows = 1;
           src_pitch = n;
           dst_pitch = n;
         };
       |])

(* A copy from this process's memory returns while work it follows on the
   machine is held: the work of another device on its destination, and a copy of
   its own device into other bytes of the memory it reads. One that reads bytes
   a held copy writes here sends those bytes. *)
let upload () =
  with_gated @@ fun j tell ->
  let h = List.hd (Rig_remote.hosts j) in
  let ds = Array.of_list (polled h) in
  let x = far_of_string ds.(0) (String.make 8 'x') in
  let y = Rig.Buffer.create ds.(0) 8 and z = Rig.Buffer.create ds.(0) 8 in
  let y' = require_some (Rig.Buffer.borrow ds.(1) y) in
  let here = Rig.Buffer.of_string (String.make 8 '-' ^ String.make 8 'u') in
  let part first = Rig.Buffer.view here ~first ~length:8 in
  let held = Rig.Buffer.create (gated_device h) 8 in
  hold_order held tell;
  ignore (Rig.Buffer.submit_fill y' 'f');
  start_copy x (part 0);
  start_copy (part 8) y;
  let reached = Rig.Buffer.reached y Read in
  let follows = Thread.create (fun () -> start_copy (part 0) z) () in
  tell "open" "opened";
  Thread.join follows;
  equal ~msg:"reached while the order is held" bool false reached;
  equal ~msg:"over the fill" string (String.make 8 'u') (read y);
  equal ~msg:"through this process" string (String.make 8 'x') (read z)

(* The stamps of a run on an agent *)

(* "A later access to an input follows the run's whole work where the run writes
   the input, and a later write follows it where the run reads it": a gated fill
   of another device holds the agent's order before a run, whose inputs are then
   reached by their access. A run borrows an input on each device that a step of
   it names the input on, a round trip the held order would hold, so the inputs
   are borrowed on the host before. *)
let stamped () =
  with_gated @@ fun j tell ->
  let h = List.hd (Rig_remote.hosts j) in
  let ds = with_host (Array.of_list (polled h)) in
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load (reading ~bytes:8 (archs ds)) (Iarray.of_array ds))
  in
  let x = far_of_string ds.(1) (String.make size '\000') in
  let c = far_of_string ds.(0) (le64 0) in
  let r = far_of_string ds.(0) (le64 7) in
  let inputs = [| x; c; r |] in
  Array.iter (fun b -> ignore (Rig.Buffer.borrow h b)) inputs;
  Array.iter (fun b -> Rig.Buffer.wait b Rig.Read_write) inputs;
  hold_order (Rig.Buffer.create (gated_device h) 8) tell;
  let groups, trips = List.hd frames in
  let ends = G.run p { inputs; ints = [| groups; trips |] } in
  let reached =
    [
      ("the run's point", Rig.Point.reached ends.(0));
      ("input 0, written, for reads", Rig.Buffer.reached x Read);
      ("input 1, written, for reads", Rig.Buffer.reached c Read);
      ("input 2, read, for reads", Rig.Buffer.reached r Read);
      ("input 2, read, for writes", Rig.Buffer.reached r Read_write);
    ]
  in
  tell "open" "opened";
  equal ~msg:"reached while the order is held"
    (list (pair string bool))
    [
      ("the run's point", false);
      ("input 0, written, for reads", false);
      ("input 1, written, for reads", false);
      ("input 2, read, for reads", true);
      ("input 2, read, for writes", false);
    ]
    reached;
  equal ~msg:"the inputs' bytes" (pair string string)
    (List.hd (model ()))
    (read x, read c)

(* A run and a time read their inputs once: one replaced in the frame meanwhile
   is neither used nor in the stamps, and the one they read is in both. Their
   first borrow of input 1 asks the agent, where it is held once they read input
   0, and then their work is held. *)
let read_once call () =
  with_gated @@ fun j tell ->
  let h = List.hd (Rig_remote.hosts j) in
  let d = List.hd (polled h) and g = gated_device h in
  let copy =
    {
      G.devices = archs [| g; d |];
      memory = [||];
      images = [| { G.device = 0; binary = "functions" } |];
      inputs = [| { G.device = 0; bytes = 8 }; { G.device = 1; bytes = 8 } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 0;
              slots = [| G.Input 0; G.Input 1 |];
              parts =
                [|
                  launch ~image:0 ~groups:(fixed 1) "copy"
                    (le64 0 ^ le64 0 ^ le64 8)
                    [| ref_ Read 0 1; ref_ Write 8 0 |];
                |];
            };
        |];
    }
  in
  let p = require_ok ~pp:Format.pp_print_string (G.load copy [| g; d |]) in
  let x = far_of_string g (le64 1) and y = far_of_string g (le64 2) in
  let inputs = [| x; far_of_string d (le64 3) |] in
  let on_host = Rig.Buffer.create h 8 in
  tell "gate" "gated";
  tell "gate locates" "locates gated";
  let running = Thread.create (fun () -> call p { G.inputs; ints = [||] }) () in
  tell "locating" "locating";
  inputs.(0) <- y;
  tell "open locates" "locates opened";
  tell "asleep" "asleep";
  (* The submit the agent runs holds the host's turn until it raised its stamps,
     and this one takes the turn after it. *)
  ignore (Rig.Buffer.submit_fill on_host 'h');
  let reached = (Rig.Buffer.reached x Read, Rig.Buffer.reached y Read) in
  tell "open" "opened";
  Thread.join running;
  equal ~msg:"the inputs read and not, reached meanwhile" (pair bool bool)
    (false, true) reached;
  equal ~msg:"their bytes" (pair string string) (le64 3, le64 2) (read x, read y)

(* A loop of steps that each write a new buffer and give up the step before's,
   freed or dropped, runs in a budget that holds two of them, though their runs
   are still to come as the next is made. *)
let step_loop free () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d =
    List.hd
      (require_ok ~pp:Format.pp_print_string (Rig_remote.devices h "BOUNDED"))
  in
  let n = 400_000 in
  let fill =
    {
      G.devices = archs [| d |];
      memory = [||];
      images = [| { G.device = 0; binary = "functions" } |];
      inputs = [| { G.device = 0; bytes = n } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 0;
              slots = [| G.Input 0 |];
              parts =
                [|
                  launch ~image:0
                    ~groups:(fixed (n / 8))
                    "fill"
                    (le64 0 ^ le64 5)
                    [| ref_ Write 0 0 |];
                |];
            };
        |];
    }
  in
  let p = require_ok ~pp:Format.pp_print_string (G.load fill [| d |]) in
  let last = ref (Rig.Buffer.create d n) in
  for _ = 1 to 200 do
    let b = Rig.Buffer.create d n in
    ignore (G.run p { inputs = [| b |]; ints = [||] });
    if free then ignore (Rig.Buffer.free ~why:"replaced" !last);
    last := b
  done;
  equal ~msg:"the last step's bytes" string
    (words (n / 8) (fun i -> 5 + i))
    (read !last)

(* A run's answer is the host's point, reached once the run's work there is
   done. *)
let host_point () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let ds = Array.of_list (polled h) in
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load
         (description (archs (with_host ds)))
         (Iarray.of_array (with_host ds)))
  in
  let x = Rig.Buffer.create ds.(1) size and c = Rig.Buffer.create ds.(0) 8 in
  let ends = G.run p { inputs = [| x; c |]; ints = [| 1; 0 |] } in
  equal ~msg:"the host's point" (list string)
    [ Rig.name h ]
    (List.map
       (fun p -> Option.fold ~none:"" ~some:Rig.name (Rig.Point.device p))
       (Array.to_list ends));
  Rig.Point.wait ends.(0)

(* Times *)

(* [unlooped] on [h]'s Polled devices and [h], and a frame of it whose run
   leaves [expected] in its inputs. *)
let timed_on h =
  let ds = with_host (Array.of_list (polled h)) in
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load (unlooped (archs ds)) (Iarray.of_array ds))
  in
  let frame () =
    let x = far_of_string ds.(1) (String.make size '\000') in
    let c = far_of_string ds.(0) (le64 0) in
    { G.inputs = [| x; c |]; ints = [| 8; 0 |] }
  in
  (p, frame)

let inputs_of (f : G.frame) = (read f.inputs.(0), read f.inputs.(1))

(* A time on an agent has each step's duration there, and its run leaves the
   bytes a run leaves. A program with a loop raises before any work. *)
let times () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let p, frame = timed_on h in
  let f = frame () in
  let t0 = Rig_clock.now () in
  let times = G.time p f in
  window_law times (Rig_clock.now () - t0);
  equal ~msg:"the inputs" (pair string string) expected (inputs_of f);
  let ds = with_host (Array.of_list (polled h)) in
  let looped =
    require_ok ~pp:Format.pp_print_string
      (G.load (description (archs ds)) (Iarray.of_array ds))
  in
  let before = Rig.submitted h in
  raises_match (Exn.invalid_arg ~sub:"Rig_program.time: a program with a loop")
    (fun () -> G.time looped (frame ()));
  equal ~msg:"no work for a loop" int before (Rig.submitted h)

(* A time on an agent's device that times no work has [-1] for a step of
   parts, as the agent read it, and [0] for a submission of no parts. *)
let untimed () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d =
    match Rig_remote.devices h "UNTIMED" with
    | Ok ds -> List.hd ds
    | Error why -> failf "devices: %s" why
  in
  let t =
    {
      G.devices = [| Rig.arch d |];
      memory = [||];
      images =
        [| { G.device = 0; binary = "functions" } |];
      inputs = [| { G.device = 0; bytes = size } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 0;
              slots = [| G.Input 0 |];
              parts =
                [|
                  launch ~image:0 ~groups:(fixed 8) "fill"
                    (le64 0 ^ le64 100) [| ref_ Write 0 0 |];
                |];
            };
          G.Submit { device = 0; slots = [||]; parts = [||] };
        |];
    }
  in
  let p = require_ok ~pp:Format.pp_print_string (G.load t [| d |]) in
  let x = far_of_string d (String.make size '\000') in
  equal ~msg:"its times" (array int) [| -1; 0 |]
    (G.time p { inputs = [| x |]; ints = [||] });
  equal ~msg:"the fill" string (words 8 (fun i -> 100 + i)) (read x)

(* A time of a program of no [Submit] step on an agent has only [0]s, and its
   load made no memory there, where a load of one with a [Submit] step makes
   8 bytes per step for its times. *)
let no_submit () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d = List.hd (polled h) in
  let move =
    G.Move
      {
        src = G.Input 0;
        src_offset = fixed 0;
        dst = G.Input 1;
        dst_offset = fixed 0;
        length = 8;
      }
  in
  let program steps =
    {
      G.devices = [| Rig.arch d |];
      memory = [||];
      images = [||];
      inputs = [| { G.device = 0; bytes = 8 }; { G.device = 0; bytes = 8 } |];
      ints = 0;
      steps;
    }
  in
  let made steps =
    let before = Rig.allocated h in
    let p =
      require_ok ~pp:Format.pp_print_string (G.load (program steps) [| d |])
    in
    (p, Rig.allocated h - before)
  in
  let p, bytes = made [| move |] in
  equal ~msg:"memory made at load" int 0 bytes;
  let y = far_of_string d (le64 0) in
  equal ~msg:"its times" (array int) [| 0 |]
    (G.time p { inputs = [| far_of_string d (le64 7); y |]; ints = [||] });
  equal ~msg:"the move's bytes" string (le64 7) (read y);
  let none =
    G.Submit { device = 0; slots = [||]; parts = [||] }
  in
  let _, bytes = made [| move; none |] in
  equal ~msg:"memory made at load, with a Submit step" int
    (Rig.allocation h 16) bytes

(* A binary that is no program is the agent's refusal. *)
let refused_binary () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  match Rig.Image.load h "no program" with
  | Ok _ -> fail "the agent loaded no program"
  | Error why -> contains ~sub:"not a program" why

(* Rails *)

let host_record h =
  match Rig.capability h Rig_remote_abi.key with
  | Some (Rig_remote_abi.Host r) -> r
  | _ -> failf "%s has no host record" (Rig.name h)

(* The 64-bit word at byte [at] of [a], read with acquire order. *)
let word_at (a : Rig_remote_abi.area) at = Int64.to_int (Rig_support.load64 a at)

(* On [h]: the run's int 0 moved into the outbound area of rail [id], then a
   send of the transfer of count 1. *)
let rail_sender h id =
  {
    G.devices = [| Rig.arch h |];
    memory = [| G.Rail { rail = id; area = Outbound } |];
    images = [||];
    inputs = [||];
    ints = 1;
    steps =
      [|
        G.Move
          {
            src = G.Ints;
            src_offset = fixed 0;
            dst = G.Memory { memory = 0; offset = 0; length = 8 };
            dst_offset = fixed 0;
            length = 8;
          };
        G.Send { rail = id; count = fixed 1 };
      |];
  }

let named_rail h id =
  {
    G.devices = [| Rig.arch h |];
    memory = [| G.Rail { rail = id; area = Outbound } |];
    images = [||];
    inputs = [||];
    ints = 0;
    steps = [||];
  }

let rail_is_dropped h id =
  let why = require_error (G.load (named_rail h id) [| h |]) in
  contains ~msg:"the load's refusal" ~sub:"no rail" why

(* An agent's program writes a word into its end of a TCP rail and sends it;
   the word arrives at this process's end, where a program here reads it. *)
let rail_end_to_end () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let r =
    require_ok ~pp:Format.pp_print_string
      ((host_record h).rail None
         ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
         ~receive:[||])
  in
  let local = require_some r.local in
  let fill = rail_sender h r.id in
  raises_match ~msg:"rails for another machine" Exn.invalid_arg (fun () ->
      G.load ~rails:(fun _ -> None) fill [| h |]);
  let far = require_ok ~pp:Format.pp_print_string (G.load fill [| h |]) in
  let pt =
    (G.run far
       { inputs = [||]; ints = [| 42 |] }).(0)
  in
  Rig.Point.wait pt;
  (* [arrived] is the word at byte 256 of the counts. *)
  until ~what:"the transfer's arrival" (fun () -> word_at local.counts 256 >= 1);
  let read_inbound =
    {
      G.devices = [| Rig.arch Rig.host |];
      memory = [| G.Rail { rail = r.id; area = Inbound } |];
      images = [||];
      inputs = [| { G.device = 0; bytes = 8 } |];
      ints = 0;
      steps =
        [|
          G.Move
            {
              src = G.Memory { memory = 0; offset = 0; length = 8 };
              src_offset = fixed 0;
              dst = G.Input 0;
              dst_offset = fixed 0;
              length = 8;
            };
        |];
    }
  in
  let rails id = if id = r.id then Some local else None in
  let here =
    require_ok ~pp:Format.pp_print_string
      (G.load ~rails read_inbound [| Rig.host |])
  in
  let x = Rig.Buffer.create Rig.host 8 in
  ignore
    (G.run here
       { inputs = [| x |]; ints = [||] });
  equal ~msg:"the word, here" string (le64 42) (read_host x);
  ignore (Sys.opaque_identity (r, far, here))

(* Only the agent knows a rail area's size. It accepts a view of the whole
   area, and refuses one past it. *)
let rail_view () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d = List.hd (polled h) in
  let r =
    require_ok ~pp:Format.pp_print_string
      ((host_record h).rail None
         ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
         ~receive:[||])
  in
  let load length =
    let t =
      {
        (named_rail d r.id) with
        memory =
          [| G.Rail { rail = r.id; area = Counts } |];
        inputs = [| { G.device = 0; bytes = 8 } |];
        steps =
          [|
            G.Move
              {
                src = G.Memory { memory = 0; offset = 0; length };
                src_offset = fixed 0;
                dst = G.Input 0;
                dst_offset = fixed 0;
                length = 8;
              };
          |];
      }
    in
    G.load t [| d |]
  in
  is_ok ~msg:"the whole counts area" ~pp:Format.pp_print_string (load 384);
  contains ~msg:"past the counts area" ~sub:"outside"
    (require_error (load 385));
  ignore (Sys.opaque_identity r)

(* A reachable rail still names both agents' ends after collection. *)
let retained_rail () =
  with_job ~n:2 @@ fun j _ ->
  let hs = Array.of_list (Rig_remote.hosts j) in
  let[@inline never] make () =
    require_ok ~pp:Format.pp_print_string
      ((host_record hs.(0)).rail
         (Some (host_record hs.(1)))
         ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
         ~receive:[||])
  in
  let r = make () in
  Gc.full_major ();
  Array.iter
    (fun h ->
      is_ok ~pp:Format.pp_print_string (G.load (named_rail h r.id) [| h |]))
    hs;
  ignore (Sys.opaque_identity r)

(* Keeping only the local end keeps the remote end available for new loads. *)
let retained_local_end () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let[@inline never] make () =
    let r =
      require_ok ~pp:Format.pp_print_string
        ((host_record h).rail None
           ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
           ~receive:[||])
    in
    (r.id, require_some r.local)
  in
  let id, local = make () in
  Gc.full_major ();
  is_ok ~pp:Format.pp_print_string (G.load (named_rail h id) [| h |]);
  ignore (Sys.opaque_identity local)

(* Dropping the controller's rail prevents further loads naming it. Programs
   already loaded on both agents keep their ends and can still transfer. *)
let loaded_rail_ends () =
  with_job ~n:2 @@ fun j _ ->
  let hs = Array.of_list (Rig_remote.hosts j) in
  let sender = hs.(0) and receiver = hs.(1) in
  let[@inline never] load () =
    let rail =
      require_ok ~pp:Format.pp_print_string
        ((host_record sender).rail
           (Some (host_record receiver))
           ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
           ~receive:[||])
    in
    let send =
      require_ok ~pp:Format.pp_print_string
        (G.load (rail_sender sender rail.id) [| sender |])
    in
    let read_end =
      {
        G.devices = [| Rig.arch receiver |];
        memory =
          [|
            G.Rail { rail = rail.id; area = Counts };
            G.Rail { rail = rail.id; area = Inbound };
          |];
        images = [| host_image 0 "arrival" |];
        inputs = [| { G.device = 0; bytes = 8 }; { G.device = 0; bytes = 8 } |];
        ints = 0;
        steps =
          [|
            (* test/fixtures' [arrival] stores [arrived], read with acquire
               order, in input 0 and, once the transfer arrived, its bytes in
               input 1. *)
            G.Submit
              {
                device = 0;
                slots =
                  [|
                    G.Input 0;
                    G.Memory { memory = 0; offset = 256; length = 8 };
                    G.Input 1;
                    G.Memory { memory = 1; offset = 0; length = 8 };
                  |];
                parts =
                  [|
                    launch ~image:0 ~groups:(fixed 1) "arrival"
                      (String.make 32 '\000')
                      [|
                        ref_ Write 0 0;
                        ref_ Read 8 1;
                        ref_ Write 16 2;
                        ref_ Read 24 3;
                      |];
                  |];
              };
          |];
      }
    in
    let receive =
      require_ok ~pp:Format.pp_print_string (G.load read_end [| receiver |])
    in
    (rail.id, send, receive)
  in
  let id, send, receive = load () in
  Gc.full_major ();
  rail_is_dropped sender id;
  rail_is_dropped receiver id;
  Array.iter
    (fun h ->
      let opened = require_ok (Rig_remote.devices h "COLLECT") in
      equal ~msg:"collection opens no device" int 0 (List.length opened))
    hs;
  Array.iter Rig.Point.wait
    (G.run send
       { inputs = [||]; ints = [| 42 |] });
  let arrived = Rig.Buffer.create receiver 8 in
  let bytes = Rig.Buffer.create receiver 8 in
  until ~what:"the retained rail's transfer" (fun () ->
      Array.iter Rig.Point.wait
        (G.run receive
           {
             inputs = [| arrived; bytes |];
             ints = [||];
           });
      String.get_int64_le (read arrived) 0 >= 1L);
  equal ~msg:"the received word" string (le64 42) (read bytes)

(* Two machines' runs that wait for each other's bytes end though a copy from
   this process's memory lies between them: the first machine's run waits for
   the word the second's sends, its output is copied here and its next input
   from here, all before the second's run is submitted. *)
let crossed_runs () =
  with_job ~n:2 @@ fun j _ ->
  let hs = Array.of_list (Rig_remote.hosts j) in
  let receiver = hs.(0) and sender = hs.(1) in
  let rail =
    require_ok ~pp:Format.pp_print_string
      ((host_record sender).rail
         (Some (host_record receiver))
         ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 16 } |]
         ~receive:[||])
  in
  (* test/fixtures' [waiting] spins until the inbound area's first word is set,
     for longer than the test takes, so that a run the sender's never reaches
     ends and leaves 0 in input 0. *)
  let receiving =
    {
      G.devices = [| Rig.arch receiver |];
      memory = [| G.Rail { rail = rail.id; area = Inbound } |];
      images = [| host_image 0 "waiting" |];
      inputs = [| { G.device = 0; bytes = 8 }; { G.device = 0; bytes = 8 } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 0;
              slots = [| G.Memory { memory = 0; offset = 0; length = 16 } |];
              parts =
                [|
                  launch ~image:0 ~groups:(fixed 1) "waiting"
                    (le64 0 ^ le64 (1 lsl 36))
                    [| ref_ Write 0 0 |];
                |];
            };
          G.Move
            {
              src = G.Memory { memory = 0; offset = 0; length = 8 };
              src_offset = fixed 0;
              dst = G.Input 0;
              dst_offset = fixed 0;
              length = 8;
            };
        |];
    }
  in
  let load t h = require_ok ~pp:Format.pp_print_string (G.load t [| h |]) in
  let receive = load receiving receiver in
  let send = load (rail_sender sender rail.id) sender in
  let out = far_of_string receiver (le64 0) in
  let next = far_of_string receiver (le64 0) in
  let here = Rig.Buffer.of_string (le64 0) in
  ignore (G.run receive { inputs = [| out; next |]; ints = [||] });
  start_copy out here;
  start_copy (Rig.Buffer.of_string (le64 7)) next;
  ignore (G.run send { inputs = [||]; ints = [| 42 |] });
  Rig.Buffer.wait here Read;
  equal ~msg:"the word the second sent" string (le64 42) (read_host here);
  equal ~msg:"the next input" string (le64 7) (read next);
  ignore (Sys.opaque_identity rail)

(* An end that nothing reaches has no reader: a transfer that arrives at it is
   discarded, and the job goes on. Here the agent's program keeps its end and
   sends after this process's end was collected. Once the agent reads its [sent]
   count at 1, the transfer came here before the read's answer. *)
let collected_end () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let[@inline never] load () =
    let rail =
      require_ok ~pp:Format.pp_print_string
        ((host_record h).rail None
           ~send:[| { Rig_remote_abi.src = 0; dst = 0; length = 8 } |]
           ~receive:[||])
    in
    let send =
      require_ok ~pp:Format.pp_print_string
        (G.load (rail_sender h rail.id) [| h |])
    in
    let read_sent =
      {
        G.devices = [| Rig.arch h |];
        memory = [| G.Rail { rail = rail.id; area = Counts } |];
        images = [||];
        inputs = [| { G.device = 0; bytes = 8 } |];
        ints = 0;
        steps =
          [|
            G.Move
              {
                src = G.Memory { memory = 0; offset = 128; length = 8 };
                src_offset = fixed 0;
                dst = G.Input 0;
                dst_offset = fixed 0;
                length = 8;
              };
          |];
      }
    in
    let sent =
      require_ok ~pp:Format.pp_print_string (G.load read_sent [| h |])
    in
    (rail.id, send, sent)
  in
  let id, send, sent = load () in
  Gc.full_major ();
  rail_is_dropped h id;
  Array.iter Rig.Point.wait
    (G.run send
       { inputs = [||]; ints = [| 42 |] });
  let count = Rig.Buffer.create h 8 in
  until ~what:"the transfer's send" (fun () ->
      let points =
        G.run sent
          {
            inputs = [| count |];
            ints = [||];
          }
      in
      Array.iter Rig.Point.wait points;
      String.get_int64_le (read count) 0 >= 1L);
  equal ~msg:"the job's failure" (option string) None (Rig_remote.failed j);
  ignore (Sys.opaque_identity send)

(* A program whose memory the agent's device cannot hold is the load's [Error],
   and the agent goes on: a program that fits loads after it. *)
let too_large () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let ds = with_host (Array.of_list (polled h)) in
  let t = description (archs ds) in
  let huge =
    {
      t with
      memory =
        [|
          G.Alloc
            {
              device = 0;
              kind = Rig.Buffer.Device;
              bytes = 1 lsl 50;
              init = "";
            };
        |];
    }
  in
  let why = require_error (G.load huge (Iarray.of_array ds)) in
  contains ~msg:"names the memory" ~sub:"no memory" why;
  is_ok ~pp:Format.pp_print_string ~msg:"a program that fits, after"
    (G.load t (Iarray.of_array ds))

(* A run raises at the call on a frame the agent would refuse, and the job goes
   on: here input 0, a host buffer, is named by a Polled device that maps no
   host memory, so it cannot borrow it. *)
let refused_frame () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d =
    match Rig_remote.devices h "MAPLESS" with
    | Ok [ d ] -> d
    | Ok _ -> fail "MAPLESS is one device"
    | Error why -> failf "devices: %s" why
  in
  let t =
    {
      G.devices = archs [| h; d |];
      memory = [||];
      images = [| { G.device = 1; binary = "functions" } |];
      inputs = [| { G.device = 0; bytes = 8 } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 1;
              slots = [| G.Input 0 |];
              parts =
                [|
                  launch ~image:0 ~groups:(fixed 1) "copy"
                    (le64 0 ^ le64 0 ^ le64 0)
                    [| ref_ G.Write 0 0; ref_ G.Write 8 0 |];
                |];
            };
        |];
    }
  in
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load t (Iarray.of_array [| h; d |]))
  in
  let x = Rig.Buffer.create h 8 in
  raises_match Exn.invalid_arg (fun () ->
      G.run p { inputs = [| x |]; ints = [||] });
  equal ~msg:"the job's failure" (option string) None (Rig_remote.failed j)

(* A run raises at the call on an input the agent's host does not address that
   a launch on that host names, and the job goes on. *)
let unaddressed_input () =
  with_job @@ fun j _ ->
  let h = List.hd (Rig_remote.hosts j) in
  let d =
    match Rig_remote.devices h "HIDDEN" with
    | Ok [ d ] -> d
    | Ok _ -> fail "HIDDEN is one device"
    | Error why -> failf "devices: %s" why
  in
  let t =
    {
      G.devices = archs (with_host [| d |]);
      memory = [||];
      images = [| host_image 1 "affine" |];
      inputs = [| { G.device = 0; bytes = 8 } |];
      ints = 0;
      steps =
        [|
          G.Submit
            {
              device = 1;
              slots = [| G.Input 0 |];
              parts =
                [|
                  launch ~image:0 ~groups:(fixed 1) "affine"
                    (le64 0 ^ le64 0 ^ le64 1 ^ le64 1 ^ le64 1)
                    [| ref_ Write 0 0; ref_ Read 8 0 |];
                |];
            };
        |];
    }
  in
  let p =
    require_ok ~pp:Format.pp_print_string
      (G.load t (Iarray.of_array (with_host [| d |])))
  in
  let x = Rig.Buffer.create d 8 in
  raises_match Exn.invalid_arg (fun () ->
      G.run p { inputs = [| x |]; ints = [||] });
  equal ~msg:"the job's failure" (option string) None (Rig_remote.failed j)

(* Polled's main runs at most 1024 threads a group. The agent refuses a launch
   of more as it loads it where its threads are constant, and the job goes on.
   A run whose ints set more is refused at its step, which fails the job with
   the launch's name, the most and the threads. *)
let too_many_threads () =
  with_agents @@ fun agents ->
  let agent = List.hd agents in
  let j = connect agents in
  let d = List.hd (polled (List.hd (Rig_remote.hosts j))) in
  let load threads =
    G.load
      {
        G.devices = archs [| d |];
        memory = [||];
        images = [| { G.device = 0; binary = "functions" } |];
        inputs = [||];
        ints = 1;
        steps =
          [|
            G.Submit
              {
                device = 0;
                slots = [||];
                parts =
                  [|
                    G.Launch
                      {
                        image = 0;
                        name = "main";
                        label = "main";
                        params = "";
                        scalars = [||];
                        refs = [||];
                        groups = (fixed 1, fixed 1, fixed 1);
                        threads;
                        shared = fixed 0;
                      };
                  |];
              };
          |];
      }
      (Iarray.of_array [| d |])
  in
  contains ~msg:"constant threads" ~sub:"main runs at most 1024 threads"
    (require_error (load (fixed 513, fixed 2, fixed 1)));
  let p =
    require_ok ~pp:Format.pp_print_string
      (load (int_at 0, fixed 2, fixed 1))
  in
  let run x = G.run p { inputs = [||]; ints = [| x |] } in
  Array.iter Rig.Point.wait (run 512);
  equal ~msg:"before the refused run" (option string) None
    (Rig_remote.failed j);
  let cause =
    at agent (Rig.name d)
    ^ " aborted: Rig.submit: main runs at most 1024 threads per group; \
       args.(0) sets 513x2x1"
  in
  raises_match ~msg:"513x2x1 threads"
    (fun e -> lost_why e = Some cause)
    (fun () -> Array.iter Rig.Point.wait (run 513));
  equal ~msg:"the job's failure" (option string) (Some cause)
    (Rig_remote.failed j)

let () =
  exit
    (run "rig_remote.program"
       [
         test "a program leaves the same bytes on an agent's devices as here"
           same_bytes;
         test "a run on an agent takes an input of no bytes, as one here"
           empty_input;
         test
           "a copy from this process's memory waits only for copies into the \
            bytes it reads"
           upload;
         test
           "runs that wait for each other's bytes end with a copy from this \
            process between them"
           crossed_runs;
         test "a run on an agent is a point of its machine's host" host_point;
         test "a run on an agent is in its inputs' stamps, by their access"
           stamped;
         cases "a call on an agent reads its inputs once"
           ~id:(fun (name, _) -> name)
           [
             ("run", fun p f -> ignore (G.run p f));
             ("time", fun p f -> ignore (G.time p f));
           ]
           (fun (_, call) -> read_once call ());
         cases "a loop of steps on an agent runs in a small budget"
           ~id:(fun free -> if free then "freed" else "dropped")
           [ true; false ]
           (fun free -> step_loop free ());
         test
           "a time on an agent has each step's duration there, and refuses a \
            loop"
           times;
         test "a time on an agent's device that times nothing has -1 for a step"
           untimed;
         test
           "a time of no Submit step on an agent has 0s, its load no memory \
            for them"
           no_submit;
         test "an agent refuses a binary that is no program" refused_binary;
         test "an agent answers a program its devices cannot hold, and goes on"
           too_large;
         test
           "a program's send carries a word on a rail, which a program reads \
            at its other end"
           rail_end_to_end;
         test "an agent checks a rail view against its area" rail_view;
         test "a reachable rail keeps both agent ends" retained_rail;
         test "a reachable local end keeps the agent end" retained_local_end;
         test
           "loaded programs keep their ends after the controller drops a rail"
           loaded_rail_ends;
         test "a transfer to a collected end is discarded, and the job goes on"
           collected_end;
         test "a run raises at the call on a frame the agent would refuse"
           refused_frame;
         test
           "a run raises at the call on an input its host step cannot address"
           unaddressed_input;
         test
           "threads past a function's most refuse a load, and fail the job of \
            a run that sets them"
           too_many_threads;
       ])
