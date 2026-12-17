(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module S = Rig_metal_support
module H = Rig_gpu_support.Host

let maps = Rig_gpu_support.mapped
module B = Rig.Buffer

let strf = Printf.sprintf

(* The function an entry answered, which the test needs. *)
let found : Rig_edge.entry_answer -> Rig_edge.entry = function
  | Entry e -> e
  | Absent -> fail "no such function"
  | Refused why -> failwith why
  | No_memory n -> failf "no memory for %d bytes" n

(* The refusal an entry answered, if it answered one. *)
let refusal : Rig_edge.entry_answer -> string = function
  | Refused why -> why
  | Entry _ | Absent | No_memory _ -> ""

(* The ring

   A model of the ring of a device's command buffers: slots taken in commit
   order, completed in any order, released in commit order. The word is the last
   value released before the first failed slot, and after stop, once no slot is
   taken, the last value taken. Completions go on after stop; commits and waits
   do not. *)

module Ring = struct
  type state = Taken | Done | Failed
  type slot = { index : int; k : int; v : int; mutable state : state }

  type t = {
    n : int;
    mutable taken : slot list;
    mutable tail : int;
    mutable values : int;
    mutable commits : int;
    mutable completed : int list;
    mutable word : int;
    mutable held : bool;
    mutable drain : bool;
    mutable failure : string option;
    mutable over : bool;
  }

  let make n =
    {
      n;
      taken = [];
      tail = 0;
      values = 0;
      commits = 0;
      completed = [];
      word = 0;
      held = false;
      drain = false;
      failure = None;
      over = false;
    }

  let commit m ~last =
    cover "a slot is taken again" (m.tail >= m.n);
    let v = if last then m.values + 1 else 0 in
    let s = { index = m.tail mod m.n; k = m.commits; v; state = Taken } in
    if last then m.values <- v;
    m.taken <- m.taken @ [ s ];
    m.tail <- m.tail + 1;
    m.commits <- m.commits + 1;
    s.index

  let rec release m = function
    | s :: rest when s.state <> Taken ->
        if s.state = Failed then m.held <- true;
        cover "a value completes after a failed slot" (m.held && s.v > 0);
        if s.v > 0 && not m.held then m.word <- s.v;
        release m rest
    | rest -> rest

  let complete m i ~failed =
    let s = List.find (fun s -> s.index = i) m.taken in
    cover "a slot completes before an earlier one" (s != List.hd m.taken);
    s.state <- (if failed then Failed else Done);
    m.completed <- s.k :: m.completed;
    if failed && m.failure = None then
      m.failure <- Some (strf "command buffer %d failed" s.k);
    m.taken <- release m m.taken;
    if m.drain && m.taken = [] then begin
      cover "the last slot completes after stop" true;
      m.word <- m.values
    end

  let stop m =
    m.over <- true;
    if m.taken = [] then m.word <- m.values else m.drain <- true;
    m.taken = []

  let pending m =
    List.filter_map
      (fun s -> if s.state = Taken then Some s.index else None)
      m.taken

  let times m k =
    if List.mem k m.completed then ((10 * k) + 1, (10 * k) + 2) else (0, 0)
end

module R = Rig_metal.Ring

let ring_invariant (m : Ring.t) r =
  equal int ~msg:"word" m.word (R.word r);
  equal (option string) ~msg:"failure" m.failure (R.failure r);
  for k = 0 to m.commits - 1 do
    equal (pair int int)
      ~msg:(strf "times of commit %d" k)
      (Ring.times m k) (R.times r k)
  done

let ring = abstract "r" ~invariant:ring_invariant
let slot = among int ring Ring.pending
let open_ (m : Ring.t) = not m.over

let ring_commands =
  [
    command "ring" (Gen.int_range 1 6 @-> makes ring) Ring.make R.make;
    command "commit"
      ~pre:(fun (m : Ring.t) _ -> open_ m && List.length m.taken < m.n)
      (ring ^-> Gen.bool @-> returns int)
      (fun m last -> Ring.commit m ~last)
      (fun r last -> R.commit r ~last);
    command "complete"
      (ring ^-> slot ^-> Gen.bool @-> returns unit)
      (fun m i failed -> Ring.complete m i ~failed)
      (fun r i failed -> R.complete r i ~failed);
    command "sleep" ~pre:open_
      (ring ^-> returns (option string))
      (fun (m : Ring.t) -> m.failure)
      R.sleep;
    command "stop" ~pre:open_ (ring ^-> returns bool) Ring.stop R.stop;
  ]

let ring_tests =
  group "ring"
    [
      stateful ~count:500 ~steps:40
        "releases in commit order whatever order slots complete in"
        ring_commands;
    ]

(* Devices

   Work reaches a device through rig, which opens it: [d] is the device there,
   [g] the driver's. One device serves the tests that leave it healthy; a test
   that fails a submission opens its own, which the next shared use replaces. So
   does a test that rests on where command buffers end: the shared device's
   estimate of its work, which moves them, is what the tests before left. The
   tests of the driver's own stop open a device that rig never takes
   ([S.driver]), and the tests of two devices a second one. *)

type dev = { d : Rig.t; g : Rig_metal.t; fill : Rig_metal.image }

(* The image of the fixture [fill], which Metal places itself. *)
let load g =
  match require_ok (Rig_metal.image g (S.fixture ~dir:"fixtures" "fill")) with
  | Rig_edge.Loaded i -> i
  | Place (n, _) -> failf "the device asked to place %d bytes of code" n

let dev_of { S.d; g } = { d; g; fill = load g }

(* The shared device, opened again once a test's own replaced it. *)
let dev =
  let lock = Mutex.create () and shared = ref None in
  fun () ->
    Mutex.protect lock @@ fun () ->
    match !shared with
    | Some t when Option.is_none (Rig.lost t.d) -> t
    | _ ->
        let t = dev_of (S.open_ ()) in
        shared := Some t;
        t

(* A second device of the GPU, beside the fixture's: Metal opens a GPU as often
   as asked. The test stops it. *)
let second () =
  if not (S.present ()) then skip ~reason:"the machine has no METAL GPU rig drives" ();
  require_ok (Rig_gpu_support.opened (Rig_metal.gpu 0))

let pipeline t f = (found (S.entry t.fill f)).code

let submit t fills =
  let s, buffers, args =
    Rig_gpu_support.prepare t.d (Array.to_list (Array.map S.part fills))
  in
  Rig.submit s ~buffers ~args

let wait _ p = Rig.Point.wait p
let alloc_on g n = require_some (Rig_metal.alloc g Rig_edge.Device n)
let alloc t n = alloc_on t.g n
let host r = require_some (Rig_metal.locate r).host
let gpu r = require_some (Rig_metal.locate r).address
let handle r = (Rig_metal.locate r).handle

(* The arguments of the fill kernels, [{ out; c }], at byte [at] of [args]. *)
let set_args args ~at ~out ~c =
  H.set64 (host args + at) out;
  H.set32 (host args + at + 8) c

let args_bytes = 16

(* A dispatch of [fill] writing [3i + c] at the 32-bit words [0, n) of the GPU
   address [out], its arguments at byte [at] of [args]. *)
let fill_dispatch t ~args ~at ~out ~c n =
  set_args args ~at ~out ~c;
  S.dispatch ~pipeline:(pipeline t "fill") ~offset:at args ~groups:1 ~threads:n

let filled out ?(at = 0) ~c n =
  Array.init n (fun i -> H.get32 (host out + (4 * (at + i))) = (3 * i) + c)
  |> Array.for_all Fun.id

let dispatch ?(offset = 0) ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1)) p =
  { Rig_metal_abi.pipeline = p; offset; groups; threads }

let icb_on g args ds = (Rig_metal.capability g).icb (handle args) ds
let icb t args ds = icb_on t.g args ds

(* Work *)

let gen_submission = Gen.list ~size:(Gen.int_range 0 3) (Gen.int_range 0 3)

let prefix_completion parts =
  let t = dev () in
  let n = List.length parts in
  let chunk = 64 in
  let out = alloc t (n * 4 * chunk * 4)
  and args = alloc t (n * 4 * args_bytes) in
  let first = Rig.submitted t.d + 1 in
  cover "an empty submission" (List.mem [] parts);
  cover "a submission of several fills"
    (List.exists (fun p -> List.length p > 1) parts);
  cover "a fill that splits" (List.exists (List.exists (fun k -> k > 0)) parts);
  let c s p = (16 * s) + p + 1 in
  let fills s ps =
    List.mapi
      (fun p k ->
        let at = ((4 * s) + p) * args_bytes in
        let out = gpu out + (((4 * s) + p) * chunk * 4) in
        let f = fill_dispatch t ~args ~at ~out ~c:(c s p) chunk in
        S.split f t.g k ~times:0;
        f)
      ps
    |> Array.of_list
  in
  List.iteri (fun s ps -> ignore (submit t (fills s ps))) parts;
  let complete w =
    List.iteri
      (fun s ps ->
        if first + s <= w then
          List.iteri
            (fun p _ ->
              let at = ((4 * s) + p) * chunk in
              if not (filled out ~at ~c:(c s p) chunk) then
                failf "value %d is signaled, part %d of it unwritten"
                  (first + s) p)
            ps)
      parts
  in
  let rec poll seen =
    let w = S.signaled t.g in
    at_least int ~than:seen w;
    complete w;
    if w < Rig.submitted t.d then poll w
  in
  poll (first - 1);
  Rig_metal.free t.g out;
  Rig_metal.free t.g args

(* Splits [k] times, recording times; [(before, times, after)]: the host clock
   before the submission and after its value was signaled. *)
let split_times k =
  let t = dev () in
  let out = alloc t 256
  and args = alloc t args_bytes
  and times = alloc t (16 * k) in
  let f = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:1 64 in
  S.split f t.g k ~times:(host times);
  let before = S.uptime () in
  let v = submit t [| f |] in
  wait t v;
  let after = S.uptime () in
  let at i = H.get64 (host times + (8 * i)) in
  let r =
    (before, Array.init k (fun i -> (at (2 * i), at ((2 * i) + 1))), after)
  in
  List.iter (Rig_metal.free t.g) [ out; args; times ];
  r

let times_between k =
  let before, times, after = split_times k in
  Array.iteri
    (fun i (start, end_) ->
      let msg = strf "split %d" i in
      at_least int ~msg ~than:before start;
      at_least int ~msg ~than:start end_;
      at_most int ~msg ~than:after end_)
    times

let many_splits () =
  let t = dev () in
  let out = alloc t 256 and args = alloc t args_bytes in
  let f = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:5 64 in
  S.split f t.g 1100 ~times:0;
  wait t (submit t [| f |]);
  equal bool true (filled out ~c:5 64);
  List.iter (Rig_metal.free t.g) [ out; args ]

let fresh_allocation () =
  let t = dev () in
  let out = alloc t (1 lsl 20) and args = alloc t args_bytes in
  let f = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:9 256 in
  wait t (submit t [| f |]);
  equal bool true (filled out ~c:9 256);
  List.iter (Rig_metal.free t.g) [ out; args ]

let several_fills () =
  let t = dev () in
  let out = alloc t 1024 and args = alloc t (2 * args_bytes) in
  let first = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:1 1 in
  let step =
    S.dispatch ~pipeline:(pipeline t "step") ~offset:0 args ~groups:1 ~threads:1
  in
  wait t (submit t [| first; step; step; step |]);
  equal int 4 (H.get32 (host out));
  List.iter (Rig_metal.free t.g) [ out; args ]

(* A submission's fills, after one that writes [3i + c] at each word of a
   region: [`Direct k] bumps every byte of the region and splits [k] times,
   bumping again after each split; [`Icb n] runs an indirect command buffer of
   [n] bumps. Each bump of the region dispatches 1,024 threadgroups. *)
let gen_fills =
  Gen.list ~size:(Gen.int_range 1 6)
    (Gen.one_of
       [
         Gen.map (fun k -> `Direct k) (Gen.int_range 0 2);
         Gen.map (fun n -> `Icb n) (Gen.int_range 1 3);
       ])

let bumps_counted fills =
  let t = dev () in
  let words = 65536 and c = 7 in
  let bytes = 4 * words in
  let out = alloc t bytes and args = alloc t (2 * args_bytes) in
  set_args args ~at:0 ~out:(gpu out) ~c;
  set_args args ~at:args_bytes ~out:(gpu out) ~c:bytes;
  let seed =
    S.dispatch ~pipeline:(pipeline t "fill") args ~groups:(words / 256)
      ~threads:256
  in
  let bump = pipeline t "bump" in
  let bumps k =
    Array.make k
      (dispatch ~offset:args_bytes
         ~groups:(bytes / 256, 1, 1)
         ~threads:(256, 1, 1) bump)
  in
  let fill = function
    | `Direct k ->
        let f =
          S.dispatch ~pipeline:bump ~offset:args_bytes args
            ~groups:(bytes / 256) ~threads:256
        in
        S.split f t.g k ~times:0;
        f
    | `Icb n ->
        let b = require_ok (icb t args (bumps n)) in
        S.execute b
  in
  let rec pairs = function
    | a :: (b :: _ as rest) -> (a, b) :: pairs rest
    | _ -> []
  in
  let follows p q = List.exists (fun (a, b) -> p a && q b) (pairs fills) in
  let direct = function `Direct _ -> true | `Icb _ -> false in
  let icb_fill f = not (direct f) in
  let splits = function `Direct k -> k > 0 | `Icb _ -> false in
  cover "an icb fill after a direct fill" (follows direct icb_fill);
  cover "a direct fill after an icb fill" (follows icb_fill direct);
  cover "a fill after one that splits" (follows splits (fun _ -> true));
  wait t (submit t (Array.of_list (seed :: List.map fill fills)));
  let k =
    List.fold_left
      (fun k -> function `Direct s -> k + s + 1 | `Icb n -> k + n)
      0 fills
  in
  let byte w i = (((w lsr (8 * i)) + k) land 255) lsl (8 * i) in
  for i = 0 to words - 1 do
    let w = (3 * i) + c in
    let want = byte w 0 lor byte w 1 lor byte w 2 lor byte w 3 in
    let got = H.get32 (host out + (4 * i)) in
    if got <> want then
      failf "word %d reads %#x, not %#x after %d bumps" i got want k
  done;
  List.iter (Rig_metal.free t.g) [ out; args ]

(* Waits until [f ()] holds. A wait that the test's timeout ends prints the
   state the test waited on then, as [what ()] describes it. *)
let await what f =
  match
    while not (f ()) do
      Domain.cpu_relax ()
    done
  with
  | () -> ()
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      prerr_endline (what ());
      Printexc.raise_with_backtrace e bt

(* Waits for [d]'s word to show [v]. *)
let await_word d v =
  await
    (fun () -> strf "the word shows %d, not %d" (Rig.signaled d) v)
    (fun () -> Rig.signaled d >= v)

(* Metal hands a command buffer to its completion handler before the word moves
   and releases it, with the objects it holds, once the handler returned: no
   signal marks that, so a test waits for the weak reference [w] to empty,
   collecting and draining [d] meanwhile. *)
let await_release d w =
  await
    (fun () -> "the weak reference still holds")
    (fun () ->
      Gc.full_major ();
      Rig.free_cache d;
      not (S.alive w))

let released_buffer () =
  let t = dev () in
  let f, w = S.watching () in
  wait t (submit t [| f |]);
  await_release t.d w

(* rig stops a lost device only at its close: until then the driver's sleep
   raises the failure it kept, and from then on it refuses. *)
let failing_fill () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let out = alloc t 256 and args = alloc t args_bytes in
  let ok = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:2 64 in
  let reached = Rig.Point.value (submit t [| ok |]) in
  let why = "running a fill: it returned 7" in
  raises_match
    (function Rig.Lost (_, w) -> String.equal w why | _ -> false)
    (fun () -> submit t [| ok; S.failing 7 |]);
  let sleep () = Rig_metal.sleep t.g ~seen:reached ~still_ms:10 in
  raises (Rig_metal.Fault why) sleep;
  S.close s;
  raises (Invalid_argument "Rig_metal.sleep: the device stopped") sleep;
  await_word t.d (reached + 1)

(* Waits until [n] devices' run states live: a device stopped with work in
   flight gives its own back as that work ends. *)
let await_runs n =
  await
    (fun () -> strf "%d run states live, not %d" (Rig_metal.runs ()) n)
    (fun () -> Rig_metal.runs () = n)

(* A failed fill drops its command buffer uncommitted, which Metal frees:
   the device's run state lives until its close stops it. [S.with_] closed
   the other devices. *)
let dropped_buffer () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  await_runs 1;
  raises_match
    (function Rig.Lost _ -> true | _ -> false)
    (fun () -> submit t [| S.failing 7 |]);
  equal int ~msg:"run states after the failed fill" 1 (Rig_metal.runs ());
  S.close s;
  equal int ~msg:"run states after the close" 0 (Rig_metal.runs ())

(* Metal states no free memory, so the device reports no capacity, and its
   budget is Metal's recommendation. *)
let no_capacity () =
  S.with_ @@ fun { S.d; _ } ->
  is_none ~msg:"capacity" (Rig.capacity d);
  greater int ~msg:"budget" ~than:0 (Rig.budget d)

(* The GPUs that Apple's report of the machine lists, and the cores it states of
   them, by the report's keys, which the system's language does not change. *)
let stated_gpus () =
  let ic =
    Unix.open_process_args_in "/usr/sbin/system_profiler"
      [| "system_profiler"; "-json"; "SPDisplaysDataType" |]
  in
  let lines = List.map String.trim (In_channel.input_lines ic) in
  ignore (Unix.close_process_in ic : Unix.process_status);
  let gpus = List.filter (String.starts_with ~prefix:{|"sppci_model"|}) lines in
  let cores l = Scanf.sscanf_opt l {|"sppci_cores" : "%d"|} Fun.id in
  (List.length gpus, List.filter_map cores lines)

(* The device's compute units are its GPU's cores as system_profiler states them
   on a Mac of one GPU, and none where it states none. *)
let compute_units () =
  S.with_ @@ fun { S.d; _ } ->
  match stated_gpus () with
  | 1, [ n ] ->
      equal ~msg:"the GPU's cores" (option int) (Some n) (Rig.compute_units d)
  | 1, [] ->
      equal ~msg:"no cores stated" (option int) None (Rig.compute_units d)
  | _ -> skip ~reason:"system_profiler lists other than one GPU" ()

let work =
  group "work"
    [
      test "reports no capacity" no_capacity;
      test "states its GPU's cores as the machine's report does" compute_units;
      prop ~count:50
        "a signaled value's submissions and every earlier one are written"
        (Gen.list ~size:(Gen.int_range 1 50) gen_submission)
        prefix_completion;
      test "fills of a submission run in order" several_fills;
      prop ~count:50
        "every bump of every fill is counted, across indirect command buffers \
         and splits"
        gen_fills bumps_counted;
      test "a kernel writes an allocation in the submission after it"
        fresh_allocation;
      cases "times"
        ~id:(strf "a split's times lie in the work's span (%d splits)")
        [ 1; 5; 64 ] times_between;
      test "a fill splitting more often than the queue holds completes"
        many_splits;
      test "a submission's command buffer is released once it completed"
        released_buffer;
      test
        "a failed fill loses the device with its reason, and stop brings the \
         word to its value"
        failing_fill;
      test
        "a failed fill's dropped command buffer leaves the device's run state \
         to its stop"
        dropped_buffer;
    ]

(* Commits *)

(* Three command buffers, each one dispatch of [spin] that runs long enough for
   the work submitted after them to wait in the open command buffer: the regions
   to free once they completed. *)
let busy t =
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:5_000_000;
  let f = S.dispatch ~pipeline:(pipeline t "spin") args ~groups:1 ~threads:1 in
  for _ = 1 to 3 do
    ignore (submit t [| f |])
  done;
  [ out; args ]

(* [n] values behind three running command buffers, each one dispatch of [step],
   on a device of its own: none of its command buffers completed, so only the
   256 ends the open one. With no commit and no wait, the word reaches the last
   and [step] counted each. *)
let uncommitted n =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let held = busy t in
  let out = alloc t 256 and args = alloc t args_bytes in
  H.set32 (host out) 0;
  set_args args ~at:0 ~out:(gpu out) ~c:0;
  let f = S.dispatch ~pipeline:(pipeline t "step") args ~groups:1 ~threads:1 in
  let last = ref 0 in
  for _ = 1 to n do
    last := Rig.Point.value (submit t [| f |])
  done;
  await_word t.d !last;
  equal int n (H.get32 (host out));
  List.iter (Rig_metal.free t.g) (out :: args :: held)

(* The device commits its work on its own: after [n] submissions of one dispatch
   each and nothing more, no wait and no commit through rig, the word reaches
   the last value. The device is its own, so no earlier test's work sets where
   its command buffers end. *)
let progress n =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:0;
  let f = S.dispatch ~pipeline:(pipeline t "step") args ~groups:1 ~threads:1 in
  let last = ref 0 in
  for _ = 1 to n do
    last := Rig.Point.value (submit t [| f |])
  done;
  await_word t.d !last;
  List.iter (Rig_metal.free t.g) [ out; args ]

(* A region allocated between two submits whose work shares a command buffer is
   written by the second. The device is its own: none of its command buffers
   completed, so the two submits' work shares the open one. *)
let allocated_between () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let held = busy t in
  let first = alloc t 256 and args = alloc t (2 * args_bytes) in
  let f = fill_dispatch t ~args ~at:0 ~out:(gpu first) ~c:3 64 in
  ignore (submit t [| f |]);
  let second = alloc t (1 lsl 20) in
  let f = fill_dispatch t ~args ~at:args_bytes ~out:(gpu second) ~c:4 64 in
  wait t (submit t [| f |]);
  equal bool ~msg:"the first region" true (filled first ~c:3 64);
  equal bool ~msg:"the second region" true (filled second ~c:4 64);
  List.iter (Rig_metal.free t.g) (first :: second :: args :: held)

(* The bumps of the submissions of two domains, each submission [k] bumps of
   every byte of one region. *)
let gen_bumps =
  let bumps = Gen.list ~size:(Gen.int_range 0 20) (Gen.int_range 1 3) in
  Gen.pair bumps bumps

let bumps_across (mine, theirs) =
  let t = dev () in
  let bytes = 4096 in
  let out = alloc t bytes and args = alloc t args_bytes in
  H.write (host out) (String.make bytes '\000');
  set_args args ~at:0 ~out:(gpu out) ~c:bytes;
  let bump =
    S.dispatch ~pipeline:(pipeline t "bump") args ~groups:(bytes / 256)
      ~threads:256
  in
  let submits = List.map (fun k -> submit t (Array.make k bump)) in
  cover "both domains submit" (mine <> [] && theirs <> []);
  let other = Domain.spawn (fun () -> submits theirs) in
  let points = submits mine in
  List.iter Rig.Point.wait (points @ Domain.join other);
  let k = List.fold_left ( + ) 0 (mine @ theirs) in
  for i = 0 to bytes - 1 do
    let got = H.get8 (host out + i) in
    if got <> k then failf "byte %d reads %d, not %d" i got k
  done;
  List.iter (Rig_metal.free t.g) [ out; args ]

(* Runs [f g] with [g] a closed gate of [t] ({!Rig_metal.hold}), which opens as
   [f] returns or raises, so no work stays held. *)
let gated t f =
  let g = Rig_metal.gate t.g in
  Fun.protect (fun () -> f g) ~finally:(fun () -> Rig_metal.open_gate g)

(* A command buffer in flight when a loss stops the device completes and writes
   its memory, and the word reaches the last value: the buffer keeps the
   device's run state, with the command queue the stop releases, until it ends.
   The buffer holds its fill behind a gate, which opens once the close returned,
   so it is in flight at the stop. [S.with_] closed the other devices. *)
let stop_in_flight () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  await_runs 1;
  let page = H.pages H.page in
  let out = require_some (maps (Rig_metal.map_host t.g page H.page)) in
  let args = alloc t args_bytes in
  let fill = fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:7 1 in
  gated t @@ fun g ->
  let held = Rig.Point.value (submit t [| S.hold g; fill |]) in
  raises_match
    (function Rig.Lost _ -> true | _ -> false)
    (fun () -> submit t [| S.failing 7 |]);
  S.close s;
  equal ~msg:"the held work, at the stop" bool false (Rig.signaled t.d >= held);
  equal ~msg:"run states, the held work in flight" int 1 (Rig_metal.runs ());
  Rig_metal.open_gate g;
  await_word t.d (Rig.submitted t.d);
  await_runs 0;
  equal ~msg:"the held fill's write" int 7 (H.get32 page);
  List.iter (Rig_metal.free t.g) [ out; args ]

(* A loss that finds work waiting in the open command buffer drops it, and the
   stop brings the word to the last value. *)
let lost_open () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  ignore (busy t);
  let out = alloc t 256 and args = alloc t args_bytes in
  let last =
    Rig.Point.value (submit t [| fill_dispatch t ~args ~at:0 ~out:(gpu out) ~c:2 64 |]) + 1
  in
  raises_match
    (function Rig.Lost _ -> true | _ -> false)
    (fun () -> submit t [| S.failing 7 |]);
  S.close s;
  await_word t.d last

let commits =
  group "commits"
    [
      cases "uncommitted"
        ~id:
          (strf
             "%d values behind three running command buffers run with no commit")
        [ 2; 257 ] uncommitted;
      cases "progress"
        ~id:(strf "%d values reach the word with no later submission")
        [ 1; 2; 3; 4; 255; 256; 257; 1024 ]
        progress;
      test
        "a region allocated between two submits of one command buffer is \
         written"
        allocated_between;
      prop ~count:20 "every bump of two domains' submissions is counted"
        gen_bumps bumps_across;
      test
        "a loss drops the open command buffer, and the stop brings the word to \
         the last value"
        lost_open;
      test
        "a command buffer in flight at a loss's stop completes, writes its \
         memory and keeps the device's run state until it ends"
        stop_in_flight;
    ]

(* Cadence

   Where the device ends a command buffer on its own. A mark is a part that
   encodes nothing and keeps the encoder of the command buffer it lands in
   ([S.marking]), one encoder a buffer: two marks keep one encoder iff they
   landed in one command buffer. *)

(* rig_metal.mli: a submit commits the open command buffer once the device
   estimates its GPU work at 2 ms, or once it holds 256 values. *)
let cadence_ns = 2_000_000
let open_bound = 256

(* A dispatch of [spin] for [rounds] on [t], with the regions to free once it
   ran. *)
let spinning t rounds =
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:rounds;
  let f = S.dispatch ~pipeline:(pipeline t "spin") args ~groups:1 ~threads:1 in
  (f, [ out; args ])

(* The GPU time of [fills] submitted as one timed value on [t]: its command
   buffer's [GPUEndTime] less its [GPUStartTime]. *)
let timed t fills =
  let s, buffers, args =
    Rig_gpu_support.prepare t.d (Array.to_list (Array.map S.part fills))
  in
  let timer = Rig.Timer.make 1 in
  ignore (Rig.Timer.submit timer 0 s ~buffers ~args : Rig.Point.t);
  (Rig.Timer.read timer).(0)

(* The rounds of [spin] that take about [ns] of this GPU, from a timed run of
   2^16 rounds on the shared device. *)
let rounds =
  let per_round =
    lazy
      (let t = dev () and c = 1 lsl 16 in
       let f, regions = spinning t c in
       let span = timed t [| f |] in
       List.iter (Rig_metal.free t.g) regions;
       Float.of_int span /. Float.of_int c)
  in
  fun ns -> Int.max 1 (Float.to_int (Float.of_int ns /. Lazy.force per_round))

(* Waits until no completion handler of [t]'s runs, nor will: every command
   buffer [t] opened has completed and Metal released its handler. [t] holds no
   open command buffer. *)
let await_handlers t =
  await
    (fun () -> strf "%d holds of the run state, not 1" (Rig_metal.holds t.g))
    (fun () -> Rig_metal.holds t.g = 1)

(* Runs [f ()] while no command buffer of [t] completes. Once [t]'s work and its
   handlers are done, a value holds the GPU at a closed gate and two values with
   parts wait behind it, so the three fill the backlog and no handler runs
   before the gate opens, after [f]: no submit of [f] commits for the backlog or
   finds the estimate changed. Values with no parts would not wait: their
   command buffers have no encoder. Then waits for [t]'s work. *)
let held t f =
  wait t (submit t [||]);
  await_handlers t;
  let r =
    gated t @@ fun g ->
    ignore (submit t [| S.hold g |]);
    for _ = 1 to 2 do
      ignore (submit t [| fst (S.watching ()) |])
    done;
    f ()
  in
  wait t (submit t [||]);
  r

(* Submits values of [sizes] marks each on [t], each [1] or more, and is the
   values each command buffer they landed in holds, in order. Fails if the marks
   of a value landed in two command buffers. *)
let buffers t sizes =
  let values = List.map (fun k -> List.init k (fun _ -> S.marking ())) sizes in
  List.iter
    (fun ms -> ignore (submit t (Array.of_list (List.map fst ms))))
    values;
  let encoders = List.map (List.map (fun (_, m) -> S.marked m)) values in
  List.iter (List.iter (fun (_, m) -> S.unmark m)) values;
  List.iteri
    (fun i es ->
      if List.exists (( <> ) (List.hd es)) es then
        failf "value %d's marks landed in two command buffers" i)
    encoders;
  let add (counts, last) es =
    let e = List.hd es in
    match counts with
    | n :: rest when last = e -> ((n + 1) :: rest, e)
    | _ -> (1 :: counts, e)
  in
  List.rev (fst (List.fold_left add ([], 0n) encoders))

(* The values each command buffer holds by rig_metal.mli, for values of [sizes]
   parts behind a completed command buffer of [per] nanoseconds a part, [0] for
   none: a buffer ends at the value after which its parts times [per] reach
   [cadence_ns], or at its 256th value. *)
let ends ~per sizes =
  let rec go counts values parts = function
    | [] -> List.rev (if values > 0 then values :: counts else counts)
    | k :: rest ->
        let values = values + 1 and parts = parts + k in
        if values = open_bound || (per > 0 && parts * per >= cadence_ns) then
          go (values :: counts) 0 0 rest
        else go counts values parts rest
  in
  go [] 0 0 sizes

(* After a command buffer of [work] ns of [spin] and a part that encodes
   nothing, the values of [sizes] marks each end their command buffers where
   [ends] says. A handler stores its buffer's time before it completes the
   buffer's slot, so once the wait before it returned no earlier handler stores
   a time, and once [timed] returned the time stored is its buffer's. No command
   buffer completes after it before the values are submitted ([held]). *)
let estimated (work, sizes) =
  let t = dev () in
  wait t (submit t [||]);
  let spin, regions = spinning t (rounds work) in
  let per = timed t [| fst (S.watching ()); spin |] / 2 in
  List.iter (Rig_metal.free t.g) regions;
  let alone k = k * per >= cadence_ns in
  let rec several = function
    | [] | [ _ ] -> false
    | n :: rest -> n > 1 || several rest
  in
  let rec followed = function
    | [] | [ _ ] -> false
    | k :: rest -> alone k || followed rest
  in
  let want = ends ~per sizes in
  cover "a command buffer of several values ends at its estimate" (several want);
  cover "a value estimated alone at 2 ms or more, then another" (followed sizes);
  cover "a value of several parts estimated alone at 2 ms or more"
    (List.exists (fun k -> k > 1 && alone k) sizes);
  equal (list int)
    ~msg:(strf "values a command buffer, at %d ns a part" per)
    want
    (held t (fun () -> buffers t sizes))

(* Before a command buffer with parts completed, the device has no estimate, and
   a command buffer ends at its 256th value. [S.with_] opened the device. *)
let bounded () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let sizes = List.init ((2 * open_bound) + 1) (fun i -> 1 + (i mod 3)) in
  equal (list int)
    [ open_bound; open_bound; 1 ]
    (held t (fun () -> buffers t sizes))

(* The first example's 513 values of one part each fill command buffers of
   several values at any estimate under 2 ms a part, up to 256 a buffer. Its
   work of 0.25 ms over two parts keeps the estimate near 125 us, so its cover
   holds whatever [per] the run measures. *)
let cadence =
  let works = [ cadence_ns / 2; cadence_ns; 4 * cadence_ns ] in
  group "cadence"
    [
      prop ~count:20
        "a command buffer ends at the first value that brings its estimated \
         work to 2 ms, never inside a value"
        ~examples:
          [
            (cadence_ns / 8, List.init ((2 * open_bound) + 1) (fun _ -> 1));
            (cadence_ns / 2, [ 1; 5; 1; 2 ]);
            (4 * cadence_ns, [ 1; 2; 1 ]);
          ]
        (Gen.pair (Gen.of_list works)
           (Gen.list ~size:(Gen.int_range 1 30) (Gen.int_range 1 5)))
        estimated;
      test
        "with no command buffer completed, a command buffer ends at 256 values"
        bounded;
    ]

(* Indirect command buffers *)

let run_icb t b = wait t (submit t [| S.execute b |])

let chain n =
  let t = dev () in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:0;
  let step = pipeline t "step" in
  let b = require_ok (icb t args (Array.make n (dispatch step))) in
  run_icb t b;
  equal int n (H.get32 (host out));
  List.iter (Rig_metal.free t.g) [ out; args ]

let prepared_icb () =
  let t = dev () in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:0;
  let step = pipeline t "step" in
  let weak = ref 0n in
  let[@inline never] made () =
    let b = require_ok (icb t args [| dispatch step; dispatch step |]) in
    weak := S.weak b.handle;
    Rig_gpu_support.prepare t.d [ S.part (S.execute b) ]
  in
  let s, buffers, vs = made () in
  (* A kept value's release and the ICB's finalizer each need a collection. *)
  for round = 1 to 4 do
    Gc.full_major ();
    ignore (Rig.Buffer.create t.d 0);
    equal bool
      ~msg:(strf "the submission keeps its ICB after collection %d" round)
      true (S.alive !weak)
  done;
  Rig.Point.wait (Rig.submit s ~buffers ~args:vs);
  equal int ~msg:"both commands ran"2 (H.get32 (host out));
  List.iter (Rig_metal.free t.g) [ out; args ]

let resized () =
  let t = dev () in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:4;
  let fill = pipeline t "fill" in
  let b = require_ok (icb t args [| dispatch ~threads:(4, 1, 1) fill |]) in
  run_icb t b;
  equal bool true (filled out ~c:4 4);
  equal int 0 (H.get32 (host out + (4 * 4)));
  S.resize b.commands.(0) ~groups:2 ~threads:4;
  run_icb t b;
  equal bool true (filled out ~c:4 8);
  List.iter (Rig_metal.free t.g) [ out; args ]

let icb_refusals () =
  let t = dev () in
  let args = alloc t args_bytes in
  let fill = pipeline t "fill" in
  let align = (Rig_metal.capability t.g).align in
  let invalid ds = raises_match Exn.invalid_arg (fun () -> icb t args ds) in
  is_error (icb t args [| dispatch ~threads:(1025, 1, 1) fill |]);
  is_error
    (icb t args [| dispatch ~threads:(1 lsl 21, 1 lsl 21, 1 lsl 21) fill |]);
  invalid [| dispatch ~offset:args_bytes fill |];
  invalid [| dispatch ~offset:(-align) fill |];
  if align > 1 then invalid [| dispatch ~offset:(align / 2) fill |];
  invalid [| dispatch ~groups:(0, 1, 1) fill |];
  invalid [| dispatch ~threads:(1, 1, 0) fill |];
  is_ok (icb t args [||]);
  Rig_metal.free t.g args

(* A pipeline that no entry of a loaded image gave: an address of nothing, and
   one its image's unload released. *)
let foreign_pipelines () =
  let t = dev () in
  let args = alloc t args_bytes in
  let i = load t.g in
  let step = (found (S.entry i "step")).code in
  Rig_metal.unload t.g i;
  let invalid p =
    raises_match Exn.invalid_arg (fun () -> icb t args [| dispatch p |])
  in
  invalid 1;
  invalid step;
  Rig_metal.free t.g args

(* An argument buffer that is no live allocation or mapping of the device: an
   address of nothing, and one its free released. *)
let foreign_buffers () =
  let t = dev () in
  let step = pipeline t "step" in
  let freed = alloc t args_bytes in
  Rig_metal.free t.g freed;
  let invalid handle =
    raises_match Exn.invalid_arg (fun () ->
        (Rig_metal.capability t.g).icb handle [| dispatch step |])
  in
  invalid 1n;
  invalid (Rig_metal.locate freed).handle

(* The objects of an icb live while the value is reachable, and the driver
   releases them once it is not. *)
let released_objects () =
  let t = dev () in
  let args = alloc t args_bytes in
  let step = pipeline t "step" in
  let[@inline never] made () =
    let b = require_ok (icb t args [| dispatch step; dispatch step |]) in
    (b, Array.map S.weak (Array.append [| b.handle |] b.commands))
  in
  let b, weaks = made () in
  Gc.full_major ();
  Array.iteri
    (fun k w ->
      equal bool ~msg:(strf "object %d, reachable" k) true (S.alive w))
    weaks;
  ignore (Sys.opaque_identity b);
  Gc.full_major ();
  Array.iteri
    (fun k w ->
      equal bool ~msg:(strf "object %d, unreachable" k) false (S.alive w))
    weaks;
  Rig_metal.free t.g args

let released_after_stop () =
  let g = S.driver () in
  let args = alloc_on g args_bytes in
  let i = load g in
  let step = (found (S.entry i "step")).code in
  let[@inline never] made () =
    let b = require_ok (icb_on g args [| dispatch step |]) in
    let objects =
      Array.append [| b.handle; Nativeint.of_int step |] b.commands
    in
    (b, Array.map S.weak objects)
  in
  let b, weaks = made () in
  Rig_metal.unload g i;
  S.stop_driver g;
  Gc.full_major ();
  Array.iteri
    (fun k w ->
      equal bool
        ~msg:(strf "object %d, reachable after stop" k)
        true (S.alive w))
    weaks;
  ignore (Sys.opaque_identity b);
  for round = 1 to 4 do
    Gc.full_major ();
    Array.iteri
      (fun k w ->
        equal bool
          ~msg:(strf "object %d, unreachable after collection %d" k round)
          false (S.alive w))
      weaks
  done;
  Rig_metal.free g args

let after_unload () =
  let t = dev () in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:0;
  let i = load t.g in
  let step = (found (S.entry i "step")).code in
  let b = require_ok (icb t args [| dispatch step; dispatch step |]) in
  Rig_metal.unload t.g i;
  Gc.full_major ();
  run_icb t b;
  equal int 2 (H.get32 (host out));
  List.iter (Rig_metal.free t.g) [ out; args ]

let stopped_icb = "the device was stopped"

(* An icb call after a stop retains no pipeline: it answers the stop. *)
let after_stop () =
  let g = S.driver () in
  let args = alloc_on g args_bytes in
  let step = (found (S.entry (load g) "step")).code in
  S.stop_driver g;
  equal (result pass string) ~msg:"after the stop" (Error stopped_icb)
    (Result.map ignore (icb_on g args [| dispatch step |]));
  Rig_metal.free g args

(* An icb call beside a stop: each answers as if made before the stop or after
   it, never with a pipeline released under it. A device of its own per program,
   as its stop ends it. *)
type stop = { mutable stopped : bool }

let icb_model s = if s.stopped then Error stopped_icb else Ok ()

let icb_sys (g, args, step, _) =
  match icb_on g args (Array.make 64 (dispatch step)) with
  | Ok _ -> Ok ()
  | Error e -> Error e

(* The device's one stop: a second call returns once the first did. *)
let stop_once (g, args, _, (lock, stopped)) =
  Mutex.protect lock @@ fun () ->
  if not !stopped then begin
    Rig_metal.stop g ~fault:None;
    Rig_metal.free g args;
    stopped := true
  end

let stop_commands =
  let dev = abstract "d" ~release:stop_once in
  [
    command "open"
      (Gen.unit @-> makes dev)
      (fun () -> { stopped = false })
      (fun () ->
        let g = second () in
        let step = (found (S.entry (load g) "step")).code in
        (g, alloc_on g args_bytes, step, (Mutex.create (), ref false)));
    command "icb" (dev ^-> returns (result unit string)) icb_model icb_sys;
    command "stop" (dev ^-> returns unit) (fun s -> s.stopped <- true) stop_once;
  ]

(* An icb call beside writes to its dispatch array, each slot holding the loaded
   pipeline or one no image gave: the call checks and records the dispatches one
   read gave, so it answers as before or after each write, and never records a
   pipeline it did not check. *)
let slots = 4
let written_icb valid = Array.for_all Fun.id valid

let written_sys (t, args, _, ds) =
  match icb t args ds with
  | Ok _ -> true
  | exception Invalid_argument _ -> false
  | Error why -> failf "the icb call answered %S" why

let write_commands =
  let held =
    abstract "ds" ~release:(fun (t, args, _, _) -> Rig_metal.free t.g args)
  in
  [
    command "dispatches"
      (Gen.unit @-> makes held)
      (fun () -> Array.make slots true)
      (fun () ->
        let t = dev () in
        let step = pipeline t "step" in
        (t, alloc t args_bytes, step, Array.make slots (dispatch step)));
    command "write"
      (held ^-> Gen.int_range 0 (slots - 1) @-> Gen.bool @-> returns unit)
      (fun valid k b -> valid.(k) <- b)
      (fun (_, _, step, ds) k b -> ds.(k) <- dispatch (if b then step else 1));
    command "icb" (held ^-> returns bool) written_icb written_sys;
  ]

(* An icb call inside a lock of its thread's, as from a callback inside one,
   raises naming it, having made nothing; one after makes the icb. *)
let icb_inside_lock () =
  let t = dev () in
  let args = alloc t args_bytes in
  let made =
    Rig_support.inside_lock @@ fun () ->
    match icb t args [||] with
    | _ -> "made"
    | exception Invalid_argument why
      when String.starts_with ~prefix:"Rig_metal_abi.icb: called from" why ->
        "refused"
  in
  equal ~msg:"inside the lock" string "refused" made;
  is_ok (icb t args [||]);
  Rig_metal.free t.g args

let icbs =
  group "indirect command buffers"
    [
      cases "chain"
        ~id:(strf "a chain of %d dispatches runs each after the one before")
        [ 0; 1; 2; 17; 64 ] chain;
      test "a command runs with the sizes set before its run" resized;
      test "refuses what it cannot record" icb_refusals;
      test "an icb call inside a lock of its thread's raises naming it"
        icb_inside_lock;
      test "refuses a pipeline no loaded image gave" foreign_pipelines;
      test "refuses a buffer that is no live region of the device"
        foreign_buffers;
      test "a prepared fill keeps its indirect command buffer" prepared_icb;
      test "an icb's buffer and commands live until it is unreachable"
        released_objects;
      test "a stopped device's icb releases its buffer, commands and pipelines"
        released_after_stop;
      test "runs after its image is unloaded" after_unload;
      test "an icb call after the stop answers the stop" after_stop;
      stateful ~domains:2 ~count:20
        "an icb call beside a stop answers as before or after it" stop_commands;
      stateful ~domains:2 ~count:50
        "an icb call beside writes to its dispatches answers as before or \
         after each"
        write_commands;
    ]

(* Bytes *)

(* Bytes print by their length and digest past a line. *)
let octets =
  let pp ppf s =
    let n = String.length s in
    if n <= 48 then Format.fprintf ppf "%S" s
    else
      Format.fprintf ppf "%d bytes, md5 %s" n (Digest.to_hex (Digest.string s))
  in
  Testable.make ~pp ~equal:String.equal

let random_bytes ~seed n =
  let r = Random.State.make [| seed |] in
  String.init n (fun _ -> Char.unsafe_chr (Random.State.bits r land 255))

let bumped s =
  String.map (fun c -> Char.unsafe_chr ((Char.code c + 1) land 255)) s

let host_buffer s =
  let a =
    Bigarray.Array1.create Bigarray.char Bigarray.c_layout (String.length s)
  in
  String.iteri (Bigarray.Array1.set a) s;
  B.of_bigarray a

(* The bytes of [b], copied to the host. *)
let contents b =
  let h = B.create Rig.host (B.length b) in
  B.copy ~src:b ~dst:h;
  B.read h Bigarray.char (fun a ->
      String.init (Bigarray.Array1.dim a) (Bigarray.Array1.get a))

(* Launches

   What Metal adds to the launch laws of the conformance suite: threadgroup
   memory, launches beside fills in one encoder, the most parameter bytes, and
   the limits the room refuses. Kernels of the fixture [launch] run as parts
   through rig, and each case compares what they wrote with the host's own
   computation of the kernel (launch.metal). *)

module Sub = Rig.Submission

let launch_image =
  Rig_gpu_support.loader (fun () -> S.fixture ~dir:"fixtures" "launch")

let launch image kernel ~params refs =
  let fn = require_some (Rig.Image.resolve image kernel) in
  Sub.launch ~refs:(Array.of_list refs) fn ~params

(* The unsigned 32-bit words of [b]. *)
let words b =
  let s = contents b in
  Array.init
    (String.length s / 4)
    (fun i -> Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff)

(* Submits [s] with [args] over [buffers], and waits for its writes. *)
let run_wait s args buffers =
  ignore (Rig.submit s ~buffers ~args);
  Array.iter (fun b -> B.wait b Read) buffers

let zeroed d n =
  let b = B.create d n in
  B.copy ~src:(B.of_string (String.make n '\000')) ~dst:b;
  b

(* A grid: its groups and the threads of a group, along x, y and z. *)
type grid = { groups : int * int * int; threads : int * int * int }

let pp_grid ppf { groups = gx, gy, gz; threads = tx, ty, tz } =
  Format.fprintf ppf "%dx%dx%d groups of %dx%dx%d threads" gx gy gz tx ty tz

let count (x, y, z) = x * y * z

(* Up to 64 groups of up to 256 threads, the most [neighbours]' threadgroup
   memory holds at 1 KiB. A group of one thread and one of 256 each come in one
   draw in six. *)
let gen_grid =
  let triple n =
    let axis = Gen.int_range 1 n in
    Gen.triple axis axis axis
  in
  let threads =
    Gen.frequency
      [
        (1, Gen.of_list [ (1, 1, 1) ]);
        (1, Gen.of_list [ (256, 1, 1); (16, 16, 1); (4, 8, 8) ]);
        ( 4,
          Gen.map
            (fun (tx, ty, tz) ->
              (tx, ty, Int.max 1 (Int.min tz (256 / (tx * ty)))))
            (triple 16) );
      ]
  in
  Gen.map
    (fun (groups, threads) -> { groups; threads })
    (Gen.pair (triple 4) threads)
  |> Gen.with_pp pp_grid

let one = { groups = (1, 1, 1); threads = (1, 1, 1) }

(* The values of a launch over [grid] (defaults to one thread), with [shared]
   bytes of threadgroup memory and [params] bytes of parameters, 0. *)
let launch_args ?(shared = 0) ?(grid = one) params =
  {
    Sub.groups = grid.groups;
    threads = grid.threads;
    shared;
    params = Bytes.make params '\000';
  }

(* [neighbours] reads, through threadgroup memory of one word per thread, the
   index of the thread after each in its group. *)
let shared_law grid =
  let t = dev () in
  let image = launch_image t.d in
  let per = count grid.threads in
  let n = count grid.groups * per in
  cover "one thread a group" (per = 1);
  cover "256 threads a group" (per = 256);
  let out = zeroed t.d (4 * n) in
  let s =
    Sub.make t.d
      [| launch image "neighbours" ~params:16 [ Sub.write 0 ~at:0 ] |]
  in
  let v = launch_args ~shared:(4 * per) ~grid 16 in
  Bytes.set_int32_le v.Sub.params 8 7l;
  run_wait s [| v |] [| out |];
  equal (array int)
    (Array.init n (fun i -> 7 + (((i mod per) + 1) mod per)))
    (words out)

(* A chain of parts that each add 1 to one word: launches of [step], fills that
   dispatch the fixture [fill]'s [step] directly, and fills that run it from an
   indirect command buffer. The count holds only if each part runs after the one
   before, whatever state the part before left in the encoder. *)
let gen_chain =
  Gen.list ~size:(Gen.int_range 1 12) (Gen.of_list [ `Launch; `Direct; `Icb ])

let chained parts =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d 4 in
  let args = alloc t args_bytes in
  let step = pipeline t "step" in
  let direct = S.part (S.dispatch ~pipeline:step args ~groups:1 ~threads:1) in
  let b = require_ok (icb t args [| dispatch step |]) in
  let icb_part = S.part (S.execute b) in
  let launch_part =
    {
      Rig_gpu_support.part =
        (fun base -> launch image "step" ~params:8 [ Sub.write base ~at:0 ]);
      buffers = [| out |];
      fixed = [];
      keep = Kept ();
      init = (fun _ -> Some (launch_args 8));
    }
  in
  let pairs =
    List.combine (List.rev (List.tl (List.rev parts))) (List.tl parts)
  in
  cover "a launch after a fill"
    (List.exists (fun (p, q) -> p <> `Launch && q = `Launch) pairs);
  cover "a fill after a launch"
    (List.exists (fun (p, q) -> p = `Launch && q <> `Launch) pairs);
  let part = function
    | `Launch -> launch_part
    | `Direct -> direct
    | `Icb -> icb_part
  in
  let s, buffers, vs =
    Rig_gpu_support.prepare
      ~fixed:[ (out, Rig.Read_write) ]
      t.d (List.map part parts)
  in
  set_args args ~at:0 ~out:(Sub.address s out) ~c:0;
  run_wait s vs buffers;
  equal int (List.length parts) (words out).(0);
  Rig_metal.free t.g args

(* A launch of no parameters binds none, and runs. *)
let no_params () =
  let t = dev () in
  let image = launch_image t.d in
  let s = Sub.make t.d [| launch image "empty" ~params:0 [] |] in
  let p = Rig.submit s ~buffers:[||] ~args:[| launch_args 0 |] in
  wait t p;
  equal int (Rig.Point.value p) (S.signaled t.g)

(* 4,096 bytes of parameters: [last] sums the 1,022 words before its ref,
   the last 8 bytes. *)
let widest () =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d 4 in
  let s =
    Sub.make t.d
      [| launch image "last" ~params:4096 [ Sub.write 0 ~at:4088 ] |]
  in
  let v = launch_args 4096 in
  for w = 0 to 1021 do
    Bytes.set_int32_le v.Sub.params (4 * w) (Int32.of_int (w + 1))
  done;
  Bytes.set_int64_le v.Sub.params 4088 0L;
  run_wait s [| v |] [| out |];
  equal int (1022 * 1023 / 2) (words out).(0)

(* 4,097 bytes of parameters, a length off a multiple of 8: [last] reads its
   first 4,096. *)
let odd_length () =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d 4 in
  let s =
    Sub.make t.d
      [| launch image "last" ~params:4097 [ Sub.write 0 ~at:4088 ] |]
  in
  let v = launch_args 4097 in
  for w = 0 to 1021 do
    Bytes.set_int32_le v.Sub.params (4 * w) (Int32.of_int (w + 1))
  done;
  Bytes.set_int64_le v.Sub.params 4088 0L;
  run_wait s [| v |] [| out |];
  equal int (1022 * 1023 / 2) (words out).(0)

(* A fresh device, whose arena is empty, fits a launch of no parameters and
   grows its arena for one of 8 bytes. *)
let first_growth () =
  let g = second () in
  Fun.protect ~finally:(fun () -> Rig_metal.stop g ~fault:None) @@ fun () ->
  let image =
    match require_ok (Rig_metal.image g (S.fixture ~dir:"fixtures" "launch")) with
    | Rig_edge.Loaded i -> i
    | Place (n, _) -> failf "the device asked to place %d bytes of code" n
  in
  let where = found (S.entry image "where") in
  let room params =
    match S.room g where ~params with
    | `Fits -> "fits"
    | `Later -> "later"
    | `Never -> "never"
    | `Grow -> "grow"
  in
  equal ~msg:"no parameters" string "fits" (room 0);
  equal ~msg:"8 bytes" string "grow" (room 8);
  Rig_metal.unload g image

(* Submissions of launches of parameters from 8 bytes, a ref's, to 8 KiB:
   short ones of up to 300 launches, mostly below 4 KiB with the shortest
   drawn often, and wide ones of 250 to 300 launches past 4 KiB, which take
   more than 1 MiB of the arena. *)
let gen_submissions =
  let short =
    Gen.list ~size:(Gen.int_range 1 300)
      (Gen.frequency
         [
           (4, Gen.int_range 8 4095);
           (1, Gen.of_list [ 8; 9; 15; 16; 17; 255; 256; 257 ]);
         ])
  in
  let wide =
    Gen.list ~size:(Gen.int_range 250 300) (Gen.int_range 4097 8192)
  in
  Gen.list ~size:(Gen.int_range 1 4) (Gen.frequency [ (2, short); (1, wide) ])

(* The arena bytes of parameters of [n] bytes: from a multiple of 256. *)
let slot n = (n + 255) / 256 * 256

(* Whether each submission grows the arena, by [rig_metal.mli]'s rule: a
   submission whose parameters exceed the empty arena grows it to the least
   power of two of at least 1 MiB that holds twice them. *)
let growths subs =
  let size = ref 0 in
  List.map
    (fun lengths ->
      let need = List.fold_left (fun a l -> a + slot l) 0 lengths in
      let grows = need > !size in
      if grows then begin
        let n = ref (1 lsl 20) in
        while !n < 2 * need do
          n := 2 * !n
        done;
        size := !n
      end;
      grows)
    subs

(* Every launch's parameters start on 256 bytes: [where] stores the address
   of its parameters' first byte, for the launches of each submission in
   turn on a fresh device, whose arena some of them grow. *)
let aligned subs =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let image = launch_image t.d in
  let later = List.tl (growths subs) in
  cover "a later submission grows the arena" (List.mem true later);
  cover "a later submission fits the arena it finds" (List.mem false later);
  cover "a length off a multiple of 8"
    (List.exists (List.exists (fun l -> l mod 8 <> 0)) subs);
  let where params = launch image "where" ~params [ Sub.write 0 ~at:0 ] in
  let run_one lengths =
    let lengths = Array.of_list lengths in
    let n = Array.length lengths in
    let out = zeroed t.d (8 * n) in
    let s = Sub.make t.d (Array.map where lengths) in
    let vs = Array.map (fun l -> launch_args l) lengths in
    Array.iteri
      (fun i v -> Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (8 * i)))
      vs;
    run_wait s vs [| out |];
    let w = words out in
    Array.init n (fun i -> (w.(2 * i) lor (w.((2 * i) + 1) lsl 32)) mod 256)
  in
  List.iteri
    (fun j lengths ->
      equal (array int)
        ~msg:(strf "submission %d" j)
        (Array.make (List.length lengths) 0)
        (run_one lengths))
    subs

(* Launches of [wide] with 8 KiB of parameters on a fresh device: 200 values
   of one launch, more than its first parameter arena, of 1 MiB, holds at
   once, then one value of 160 launches, more than it holds at all. Each
   launch stores its own two words, as the arena's bytes come back, wrap and
   grow. *)
let arena () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let image = launch_image t.d in
  let values = 200 and together = 160 in
  let n = values + together in
  let out = zeroed t.d (8 * n) in
  let set v i =
    Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (8 * i));
    Bytes.set_int32_le v.Sub.params 4096 (Int32.of_int i);
    Bytes.set_int32_le v.Sub.params 8188 (Int32.of_int (1000 + i))
  in
  let wide = launch image "wide" ~params:8192 [ Sub.write 0 ~at:0 ] in
  let s = Sub.make t.d [| wide |] in
  let args = [| launch_args 8192 |] in
  for i = 0 to values - 1 do
    set args.(0) i;
    ignore (Rig.submit s ~buffers:[| out |] ~args)
  done;
  let s = Sub.make t.d (Array.make together wide) in
  let vs =
    Array.init together (fun j ->
        let v = launch_args 8192 in
        set v (values + j);
        v)
  in
  run_wait s vs [| out |];
  equal (array int)
    (Array.init (2 * n) (fun w -> if w mod 2 = 0 then w / 2 else 1000 + (w / 2)))
    (words out)

(* A launch crosses the arena's end while the work before it is in flight, and
   every launch reads its own parameters. On a fresh device, launches of 12 KiB
   of parameters, which do not divide the 1 MiB arena, run in three submissions:
   [a] behind one gate, then [b] behind a second, both held on the GPU and
   filling the arena to 16 KiB short of its end. Once the first gate opens and
   [a] completes, [c] takes the arena's last 12 KiB, then crosses its end into
   the bytes [a] gave back, while [b] waits behind the second gate. Even
   launches run [where], which stores its parameters' address; odd ones [wide],
   which stores two words of its own. *)
let arena_crossing () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let image = launch_image t.d in
  let params = 12 * 1024 and a = 40 and b = 44 and c = 20 in
  gated t @@ fun g0 ->
  gated t @@ fun g1 ->
  let n = a + b + c in
  let out = zeroed t.d (8 * n) in
  let kernel i = if i mod 2 = 0 then "where" else "wide" in
  (* The launches [first] to [first + count - 1], in one submission. *)
  let launches first count =
    let parts =
      Array.init count (fun j ->
          launch image (kernel (first + j)) ~params [ Sub.write 0 ~at:0 ])
    in
    let s = Sub.make t.d parts in
    let vs =
      Array.init count (fun j ->
          let i = first + j and v = launch_args params in
          Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (8 * i));
          Bytes.set_int32_le v.Sub.params 4096 (Int32.of_int i);
          Bytes.set_int32_le v.Sub.params 8188 (Int32.of_int (1000 + i));
          v)
    in
    Rig.submit s ~buffers:[| out |] ~args:vs
  in
  ignore (submit t [| S.hold g0 |]);
  let first = launches 0 a in
  ignore (submit t [| S.hold g1 |]);
  ignore (launches a b);
  Rig_metal.open_gate g0;
  Rig.Point.wait first;
  ignore (launches (a + b) c);
  Rig_metal.open_gate g1;
  B.wait out Read;
  let w = words out in
  let word i = w.(2 * i) lor (w.((2 * i) + 1) lsl 32) in
  (* A [wide] launch's two words; a [where] launch's address modulo 256,
     and whether it stored one. *)
  let read i =
    if kernel i = "wide" then (w.(2 * i), w.((2 * i) + 1))
    else (word i mod 256, Bool.to_int (word i <> 0))
  in
  let own i = if kernel i = "wide" then (i, 1000 + i) else (0, 1) in
  equal ~msg:"a launch of [c] crossed the arena's end" bool true
    (word (a + b + 2) < word (a + b));
  equal ~msg:"each launch's own words, or its address modulo 256"
    (array (pair int int))
    (Array.init n own) (Array.init n read)

(* Two growths of the parameter arena beside each other keep the larger,
   whichever is made last: the rooms of a launch of 1 MiB and, on another
   domain, of one of 128 KiB answer RIG_GROW, then the 1 MiB launch's growth
   runs, then the 128 KiB one's. Both launches then fit. *)
let growths_keep_larger () =
  let g = second () in
  Fun.protect ~finally:(fun () -> Rig_metal.stop g ~fault:None) @@ fun () ->
  let image =
    match require_ok (Rig_metal.image g (S.fixture ~dir:"fixtures" "launch")) with
    | Rig_edge.Loaded i -> i
    | Place (n, _) -> failf "the device asked to place %d bytes of code" n
  in
  let wide = found (S.entry image "wide") in
  let large = 1 lsl 20 and small = 128 * 1024 in
  let name = function
    | `Fits -> "fits"
    | `Later -> "later"
    | `Never -> "never"
    | `Grow -> "grow"
  in
  let room params = name (S.room g wide ~params) in
  equal ~msg:"the large launch's room" string "grow" (room large);
  let asked = Atomic.make false and go = Atomic.make false in
  let other =
    Domain.spawn (fun () ->
        let first = room small in
        Atomic.set asked true;
        while not (Atomic.get go) do
          Domain.cpu_relax ()
        done;
        let grown = Rig_metal.grow g in
        (first, grown, room small))
  in
  while not (Atomic.get asked) do Domain.cpu_relax () done;
  let grown = Rig_metal.grow g in
  Atomic.set go true;
  let small_room, small_grown, small_after = Domain.join other in
  equal ~msg:"the small launch's room" string "grow" small_room;
  equal ~msg:"the growths" bool true
    (grown = Rig_edge.Grown && small_grown = Rig_edge.Grown);
  equal ~msg:"the small launch after both growths" string "fits" small_after;
  equal ~msg:"the large launch after both growths" string "fits" (room large);
  Rig_metal.unload g image

(* The values of a launch of [wide] that stores the words [i] and [1000 + i] at
   the 8 bytes [at] of its buffer. *)
let wide_args ~at i =
  let v = launch_args 8192 in
  Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (8 * at));
  Bytes.set_int32_le v.Sub.params 4096 (Int32.of_int i);
  Bytes.set_int32_le v.Sub.params 8188 (Int32.of_int (1000 + i));
  v

(* The words that launches [first] to [first + n - 1] of [wide] store, each at
   its own 8 bytes of a buffer from the first. *)
let wide_words first n =
  Array.init (2 * n) (fun w ->
      if w mod 2 = 0 then first + (w / 2) else 1000 + first + (w / 2))

(* 160 launches of 8 KiB of parameters, more than the first arena of 1 MiB
   holds, so their submission grows it. *)
let widest_run = 160

(* After a submission that grew the arena, free_cache gives the arena back: the
   device holds none, and Metal releases the buffer once its command buffers are
   released. A submission after it grows a new arena, and each of its launches
   reads its own parameters. *)
let arena_freed () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let image = launch_image t.d in
  let n = widest_run in
  let wide = launch image "wide" ~params:8192 [ Sub.write 0 ~at:0 ] in
  let s = Sub.make t.d (Array.make n wide) in
  let run first =
    let out = zeroed t.d (8 * n) in
    run_wait s (Array.init n (fun j -> wide_args ~at:j (first + j))) [| out |];
    words out
  in
  equal (array int) ~msg:"the first submission" (wide_words 0 n) (run 0);
  let a = Rig_metal.arena t.g in
  not_equal nativeint ~msg:"the arena it grew" 0n a;
  let w = S.weak a in
  Rig.free_cache t.d;
  equal nativeint ~msg:"the arena after free_cache" 0n (Rig_metal.arena t.g);
  await_release t.d w;
  equal (array int) ~msg:"a submission after it" (wide_words n n) (run n)

(* A free_cache while launches that read the arena wait behind a gate on the GPU
   leaves the arena to them: the device holds none after it, the launches'
   command buffers keep the buffer alive, and each launch reads its own
   parameters once the gate opens. A submission between the free_cache and the
   gate's opening grows a new arena and writes its own parameters there. *)
let arena_freed_queued () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let image = launch_image t.d in
  let n = widest_run in
  gated t @@ fun g ->
  let out = zeroed t.d (8 * 2 * n) in
  let wide = launch image "wide" ~params:8192 [ Sub.write 0 ~at:0 ] in
  let s = Sub.make t.d (Array.make n wide) in
  let launches first =
    let vs = Array.init n (fun j -> wide_args ~at:(first + j) (first + j)) in
    Rig.submit s ~buffers:[| out |] ~args:vs
  in
  ignore (submit t [| S.hold g |]);
  let queued = launches 0 in
  let w = S.weak (Rig_metal.arena t.g) in
  Rig.free_cache t.d;
  equal nativeint ~msg:"the arena after free_cache" 0n (Rig_metal.arena t.g);
  equal bool ~msg:"the launches, still behind the gate" false
    (Rig.Point.reached queued);
  equal bool ~msg:"the queued launches' arena, alive" true (S.alive w);
  ignore (launches n);
  Rig_metal.open_gate g;
  B.wait out Read;
  let all = wide_words 0 (2 * n) in
  equal (array int) ~msg:"each launch's own words" all (words out);
  await_release t.d w

(* Geometry beyond a function's limits is refused at submit, before any
   hand-over, and the device runs on: an empty axis of groups or threads,
   more threads in a threadgroup than its pipeline holds along one axis or
   in all, and threadgroup memory beyond the GPU's. *)
let refused_geometry () =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d (4 * 4096) in
  let s =
    Sub.make t.d
      [| launch image "neighbours" ~params:16 [ Sub.write 0 ~at:0 ] |]
  in
  let refused ?(shared = 4) groups threads =
    let args = [| launch_args ~shared ~grid:{ groups; threads } 16 |] in
    raises_match Exn.invalid_arg (fun () ->
        Rig.submit s ~buffers:[| out |] ~args);
    equal (option string) None (Rig.lost t.d)
  in
  refused (0, 1, 1) (1, 1, 1);
  refused (1, 1, 1) (1, 0, 1);
  refused (1, 1, 1) (2048, 1, 1);
  refused (1, 1, 1) (32, 32, 2);
  refused ~shared:(1 lsl 20) (1, 1, 1) (1, 1, 1);
  let p = submit t [||] in
  wait t p;
  equal int (Rig.Point.value p) (S.signaled t.g)

(* Under a profile, each submission's span holds the GPU's times of its work, in
   its own command buffers: named after its launches, within the host's times
   around it, and each after the one before, as the device runs them in
   order. *)
let spans_in_order n =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d 4 in
  let s =
    Sub.make t.d
      [|
        launch image "step" ~params:8 [ Sub.write 0 ~at:0 ];
        launch image "step" ~params:8 [ Sub.write 0 ~at:0 ];
      |]
  in
  let args = [| launch_args 8; launch_args 8 |] in
  let before = Rig_clock.now () in
  let (), events =
    Rig.Profile.take (fun () ->
        for _ = 1 to n do
          ignore (Rig.submit s ~buffers:[| out |] ~args)
        done;
        B.wait out Read)
  in
  let after = Rig_clock.now () in
  let spans =
    List.filter_map
      (function
        | Rig.Profile.Work s when Rig.equal s.device t.d ->
            Some (s.lane, s.name, s.start, s.stop)
        | _ -> None)
      events
  in
  equal int ~msg:"spans" n (List.length spans);
  equal int ~msg:"steps" (2 * n) (words out).(0);
  ignore
    (List.fold_left
       (fun last (lane, name, start, stop) ->
         equal (pair string string) ("COMPUTE:0", "step, step") (lane, name);
         at_least ~msg:"a start" int ~than:last start;
         at_least ~msg:"a stop" int ~than:start stop;
         at_most ~msg:"a stop" int ~than:after stop;
         stop)
       before spans)

(* A warm submit of a launch allocates nothing on the OCaml heap, nor does a
   write into its values. *)
let no_allocation () =
  let t = dev () in
  let image = launch_image t.d in
  let out = zeroed t.d 4 in
  let s =
    Sub.make t.d
      [| launch image "step" ~params:8 [ Sub.write 0 ~at:0 ] |]
  in
  let buffers = [| out |] and args = [| launch_args 8 |] in
  let go () =
    Bytes.set_int64_le args.(0).Sub.params 0 0L;
    ignore (Rig.submit s ~buffers ~args)
  in
  go ();
  B.wait out Read;
  let bytes =
    Rig_support.allocated_bytes (fun () ->
        for _ = 1 to 100 do
          go ()
        done)
  in
  B.wait out Read;
  equal int 0 bytes

let launches =
  group "launches"
    [
      prop ~count:50 "a launch's threadgroup memory holds a word per thread"
        gen_grid shared_law;
      prop ~count:50
        "launches and fills of one submission each run after the part before"
        gen_chain chained;
      test "a launch of no parameters runs" no_params;
      test "a launch reads 4,096 bytes of parameters, a ref in the last 8"
        widest;
      test "a launch of 4,097 bytes of parameters reads its first 4,096"
        odd_length;
      test "a fresh device grows its arena for 8 bytes of parameters"
        first_growth;
      prop ~count:50 "every launch's parameters start on 256 bytes"
        gen_submissions aligned;
      test
        "launches of 8 KiB of parameters each read their own as the arena's \
         bytes come back, wrap and grow"
        arena;
      test
        "a launch crosses the arena's end while the work before it runs, \
         and every launch reads its own parameters"
        arena_crossing;
      test "two growths of the parameter arena keep the larger"
        growths_keep_larger;
      test "free_cache gives back the arena a submission grew" arena_freed;
      test
        "free_cache leaves the arena to the launches queued on it, which read \
         their own parameters"
        arena_freed_queued;
      test
        "geometry beyond a function's limits is refused, and the device runs on"
        refused_geometry;
      test "a warm launch submit allocates nothing" no_allocation;
      cases "spans"
        ~id:(strf "a profile holds %d submissions' spans, in order")
        [ 1; 3; 300 ] spans_in_order;
    ]

(* Memory *)

let page = 16384

let aligned_256 n =
  let t = dev () in
  let r = alloc t n in
  equal int 0 (host r mod 256);
  equal int 0 (gpu r mod 256);
  Rig_metal.free t.g r

let empty_regions () =
  let t = dev () in
  let invalid f = raises_match Exn.invalid_arg f in
  invalid (fun () -> Rig_metal.alloc t.g Rig_edge.Device 0);
  invalid (fun () -> Rig_metal.map_host t.g (H.pages page) 0)

let no_peer () =
  let t = dev () in
  let other = second () in
  Fun.protect ~finally:(fun () -> Rig_metal.stop other ~fault:None) @@ fun () ->
  let o = alloc_on other 64 in
  equal bool false (Rig_metal.peer t.g other);
  equal string "Never"
    (Rig_gpu_support.refusal (Rig_metal.map_peer t.g other o));
  Rig_metal.free other o

(* No other function reaches a Metal buffer, which has no bus address. *)
let no_dma () =
  let t = dev () in
  let r = alloc t 64 in
  equal (result pass string)
    (Error "Metal gives no other device DMA to its buffers")
    (Rig_metal.dma t.g r ~fn:"0000:41:00.0");
  equal (option string) None (Rig.bus t.d);
  Rig_metal.free t.g r

let given_back () =
  let t = dev () in
  let r = alloc t 64 in
  let m = require_some (maps (Rig_metal.map_host t.g (H.pages page) page)) in
  let wr = S.weak (handle r) and wm = S.weak (handle m) in
  wait t (submit t [||]);
  Rig_metal.free t.g r;
  Rig_metal.free t.g m;
  equal bool ~msg:"allocation" false (S.alive wr);
  equal bool ~msg:"mapping" false (S.alive wm)

(* A mapping wraps the pages that hold its bytes: its host address is the page
   of its first byte. *)
let mapped_pages () =
  let t = dev () in
  let p = H.pages (2 * H.page) in
  let a = p + H.page - 8 in
  let m = require_some (maps (Rig_metal.map_host t.g a 16)) in
  equal int ~msg:"the host address" p (host m);
  Rig_metal.free t.g m;
  H.free_pages p (2 * H.page)

(* Major cycles a MiB over 256 dropped buffers of a MiB on [d], each held
   across a minor collection that promotes it. *)
let cycles_per_mib d =
  Gc.full_major ();
  let before = (Gc.quick_stat ()).major_collections in
  for _ = 1 to 256 do
    let b = B.create d (1 lsl 20) in
    Gc.minor ();
    ignore (Sys.opaque_identity b)
  done;
  Float.of_int ((Gc.quick_stat ()).major_collections - before) /. 256.

(* Metal's memory is the host's, and its cache is not live memory: dropped
   buffers bring major cycles beside 512 MiB of other sizes in the cache as
   often as beside none, give or take half again. Counted as live, the cache
   would raise the pace's bound by [custom_major_ratio] / 150 of its bytes and
   bring them several times less often, so that each dropped result waits
   while the next is allocated afresh. *)
let paced_beside_cache () =
  let t = dev () in
  let mib = 1 lsl 20 in
  Rig.free_cache t.d;
  let usual = cycles_per_mib t.d in
  let held, beside =
    Fun.protect ~finally:(fun () -> Rig.free_cache t.d) @@ fun () ->
    for i = 1 to 64 do
      ignore (Sys.opaque_identity (B.create t.d ((8 * mib) + (i * 16384))))
    done;
    Gc.full_major ();
    ignore (Sys.opaque_identity (B.create t.d 0));
    let beside = cycles_per_mib t.d in
    (Rig.allocated t.d, beside)
  in
  at_least ~msg:"the bytes free_cache returned" int ~than:(512 * mib)
    (held - Rig.allocated t.d);
  at_least ~msg:"cycles per MiB beside the cache" float_exact
    ~than:(usual /. 1.5) beside

let memory =
  group "memory"
    [
      prop "an allocation starts at a multiple of 256 bytes"
        ~examples:[ 1; 2; 255; 256; 257; 4095; 4096; page; page + 1 ]
        (Gen.int_range 1 (64 lsl 20))
        aligned_256;
      test "alloc and map_host refuse no bytes" empty_regions;
      test "another device of the GPU maps none of its memory" no_peer;
      test "no other function reaches its memory, and it has no bus" no_dma;
      test "free releases an allocation's or a mapping's buffer" given_back;
      test "a mapping's host address is its first byte's page" mapped_pages;
      test
        "dropped buffers bring cycles as often beside the cache as beside \
         none"
        paced_beside_cache;
    ]

(* Files

   Files of the disk, written under this test's directory in _build and removed
   as the tests end. *)

let files = "files"

let clear_files () =
  if not (Sys.file_exists files) then Sys.mkdir files 0o755
  else
    Array.iter
      (fun f -> Sys.remove (Filename.concat files f))
      (Sys.readdir files)

let file_names = Atomic.make 0

(* [with_path f] is [f p], [p] a path under [files] that names nothing, removed
   after [f]. *)
let with_path f =
  let n = Atomic.fetch_and_add file_names 1 in
  let p = Filename.concat files (string_of_int n) in
  let remove () = if Sys.file_exists p then Sys.remove p in
  Fun.protect ~finally:remove (fun () -> f p)

let write_file p s = Out_channel.with_open_bin p (fun oc -> output_string oc s)
let read_file p = In_channel.with_open_bin p In_channel.input_all
(* The buffers of the file [p] opened, and of a file made at [p]. *)
let of_file p =
  Rig_disk.buffer (require_ok ~pp:Format.pp_print_string (Rig_disk.of_file p))

let create_file p n =
  Rig_disk.buffer
    (require_ok ~pp:Format.pp_print_string (Rig_disk.create_file p n))

(* Work on [t]'s device that adds 1 to each byte of [b], a buffer on it that the
   run writes; it returns once the work is done. *)
let bump t b =
  let n = B.length b and args = alloc t args_bytes in
  let f =
    S.dispatch ~pipeline:(pipeline t "bump") args
      ~groups:((n + 255) / 256)
      ~threads:256
  in
  let s, buffers, vs =
    Rig_gpu_support.prepare ~fixed:[ (b, Read_write) ] t.d [ S.part f ]
  in
  set_args args ~at:0 ~out:(Sub.address s b) ~c:n;
  ignore (Rig.submit s ~buffers ~args:vs);
  B.wait b Read;
  Rig_metal.free t.g args

let buffer =
  let pp ppf b =
    Format.fprintf ppf "%d bytes on %a" (B.length b) Rig.pp (B.device b)
  in
  Testable.make ~pp ~equal:( == )

(* The bytes of a file from byte [at_file] copy into the device's memory from
   byte [at] and back into a new file. The host addresses the device's memory:
   the copies are the host's, with no value on the device's timeline. *)
let file_round_trip (n, at_file, at) =
  let t = dev () in
  let v = Rig.submitted t.d in
  cover "no bytes" (n = 0);
  cover "one byte" (n = 1);
  cover "a page or more" (n >= page);
  cover "a file range off a page" (at_file mod page <> 0);
  with_path @@ fun src ->
  with_path @@ fun dst ->
  let into s =
    write_file src (String.make at_file 'x' ^ s);
    let file = B.view (of_file src) ~first:at_file ~length:n in
    let mem = B.view (B.create t.d (at + n)) ~first:at ~length:n in
    B.copy ~src:file ~dst:mem;
    mem
  in
  let out mem =
    B.copy ~src:mem ~dst:(create_file dst n);
    read_file dst
  in
  Law.round_trip octets buffer into out (random_bytes ~seed:n n);
  equal int ~msg:"values submitted" v (Rig.submitted t.d)

(* A length is no bytes, one byte, a page's edges, or up to a MiB. Each of the
   first three is drawn in about one case in five, so a property's 100 cases
   cover each whatever its seed (a miss less than once in a billion seeds). *)
let gen_file_range =
  let lengths =
    Gen.frequency
      [
        (1, Gen.of_list [ 0 ]);
        (1, Gen.of_list [ 1 ]);
        (1, Gen.of_list [ page - 1; page; page + 1 ]);
        (2, Gen.int_range 0 (1 lsl 20));
      ]
  in
  Gen.triple lengths (Gen.int_range 0 (2 * page)) (Gen.int_range 0 256)

(* A file [of_file] opened admits only reads: the device borrows its pages, and
   work that writes them is refused, so the file and its copies stay its own
   bytes. *)
let opened_file_borrow () =
  let t = dev () in
  with_path @@ fun path ->
  let n = (1 lsl 20) + 4099 and at = 4 in
  let s = random_bytes ~seed:13 n in
  write_file path s;
  let file = B.view (of_file path) ~first:at ~length:(n - at) in
  let b = require_some (B.borrow t.d file) in
  equal (pair bool string)
    (true, Rig.name t.d)
    (B.is_borrowed b, Rig.name (B.device b));
  raises_match Exn.invalid_arg (fun () -> bump t b);
  let s' = String.sub s at (n - at) in
  equal octets ~msg:"a copy of the file" s' (contents file);
  equal octets ~msg:"the file" s (read_file path)

(* The pages of a file [create_file] made are the file. *)
let created_file_borrow () =
  let t = dev () in
  with_path @@ fun path ->
  let n = (1 lsl 20) + 4099 in
  let s = random_bytes ~seed:17 n in
  let file = create_file path n in
  let b = require_some (B.borrow t.d file) in
  B.copy ~src:(host_buffer s) ~dst:file;
  bump t b;
  equal octets ~msg:"a copy of the file" (bumped s) (contents file);
  equal octets ~msg:"the file" (bumped s) (read_file path)

let file_tests =
  group "files"
    [
      prop
        ~examples:[ ((3 lsl 20) + 12345, 5, 16) ]
        "a file's bytes copy into the device's memory and back, with no work \
         on its timeline"
        gen_file_range file_round_trip;
      test
        "a borrow of an opened file is its pages, which the device's work \
         never writes"
        opened_file_borrow;
      test
        "a borrow of a created file is its pages: the device reads a copy's \
         writes, and its own reach the file"
        created_file_borrow;
    ]

(* Images *)

let no_kernel () =
  let t = dev () in
  match Rig_metal.image t.g (S.fixture ~dir:"fixtures" "vertex") with
  | Ok _ -> failf "a vertex function loaded as an image"
  | Error why ->
      equal string "the function \"position\" is no compute kernel" why

(* A prepare that starts a compile and waits for nothing. *)
let start i f = ignore (Rig_metal.prepare i f ~still_ms:0 : bool)

(* An image loads whatever its kernels need; the entry of one that needs more
   than the GPU has answers Metal's reason, each time it is asked, from the
   refusal the image keeps, and the others' entries work. *)
let beyond_limits () =
  let t = dev () in
  let i =
    match
      require_ok (Rig_metal.image t.g (S.fixture ~dir:"fixtures" "threadgroup"))
    with
    | Rig_edge.Loaded i -> i
    | Place _ -> failf "Metal asked to place its code"
  in
  ignore (found (S.entry i "small")).code;
  let refused () = contains ~sub:"no pipeline: " (refusal (S.entry i "wide")) in
  refused ();
  refused ();
  equal int ~msg:"functions with an entry or a build, the refusal kept" 2
    (Rig_metal.held i);
  Rig_metal.unload t.g i

(* Images prepared and entered from two domains: whatever the order, every
   [entry] of one function answers the address the first answered, and every
   function prepared or entered keeps its build or entry. *)

(* An image, with the first address any domain got for each function. *)
type held = {
  i : Rig_metal.image;
  first : (string, int) Hashtbl.t;
  m : Mutex.t;
}

let entry_system h f =
  match S.entry h.i f with
  | Absent | Refused _ | No_memory _ -> false
  | Entry { code = p; _ } -> (
      Mutex.protect h.m @@ fun () ->
      match Hashtbl.find_opt h.first f with
      | Some q -> p = q
      | None ->
          Hashtbl.add h.first f p;
          true)

let loaded_image =
  abstract "i" ~release:(fun h -> Rig_metal.unload (dev ()).g h.i)

let functions =
  Gen.of_list ~pp:Format.pp_print_string [ "fill"; "step"; "spin"; "bump" ]

(* The functions prepared or entered. *)
let made m f = if not (List.mem f !m) then m := f :: !m

let entry_commands =
  [
    command "image"
      (Gen.unit @-> makes loaded_image)
      (fun () -> ref [])
      (fun () ->
        { i = load (dev ()).g; first = Hashtbl.create 4; m = Mutex.create () });
    command "prepare"
      (loaded_image ^-> functions @-> returns unit)
      made
      (fun h f -> start h.i f);
    command "entry"
      (loaded_image ^-> functions @-> returns bool)
      (fun m f ->
        made m f;
        true)
      entry_system;
    command "held"
      (loaded_image ^-> returns int)
      (fun m -> List.length !m)
      (fun h -> Rig_metal.held h.i);
  ]

(* Prepares, entries and unloads of images of [threadgroup], against a model
   of each image's [small]: Metal makes its pipeline, refuses [wide]'s for
   its threadgroup memory, and [none] is no function. An entry answers the
   same pipeline each time, prepared or not, and refuses [wide] each time.
   An unload releases [small]'s pipeline once it was prepared or entered,
   whether an entry took it or not: the drop in {!Rig_metal.pipelines}
   across it, Metal's answers settled on both sides. An unload at once
   follows a prepare of [small] with no settle, while Metal may still
   compile: the drop across both, settled before the prepare and after the
   unload, is as large. An entry at once follows a prepare of [small] the
   same way, on an image whose [small] no entry took: each of its calls
   enters a prepared function, which a prepare and an entry drawn apart
   reach in few cases. *)

type small = Unmade | Prepared | Entered

type model = { mutable small : small; mutable unloaded : bool }
type system = { si : Rig_metal.image; mutable code : int; mutable gone : bool }

let threadgroup g =
  match
    require_ok (Rig_metal.image g (S.fixture ~dir:"fixtures" "threadgroup"))
  with
  | Rig_edge.Loaded i -> i
  | Place _ -> failf "Metal asked to place its code"

let small_image =
  abstract "i" ~release:(fun s ->
      if not s.gone then Rig_metal.unload (dev ()).g s.si)

let small_functions =
  Gen.of_list ~pp:Format.pp_print_string [ "small"; "wide"; "none" ]

let entry_model m = function
  | "small" ->
      cover "an entry of a prepared function" (m.small = Prepared);
      m.small <- Entered;
      "entry"
  | "wide" -> "refused"
  | _ -> "absent"

let entry_answer s f =
  match S.entry s.si f with
  | Entry { code; _ } ->
      if s.code = 0 then s.code <- code;
      if code = s.code then "entry" else "another pipeline"
  | Absent -> "absent"
  | Refused why when String.starts_with ~prefix:"no pipeline: " why -> "refused"
  | Refused why -> why
  | No_memory n -> strf "no memory for %d bytes" n

let unload_model m =
  m.unloaded <- true;
  if m.small = Unmade then 0 else 1

let unload_drop s =
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  Rig_metal.unload (dev ()).g s.si;
  s.gone <- true;
  Rig_metal.settle ();
  before - Rig_metal.pipelines ()

let loaded_only m _ = not m.unloaded

let small_commands =
  [
    command "image"
      (Gen.unit @-> makes small_image)
      (fun () -> { small = Unmade; unloaded = false })
      (fun () -> { si = threadgroup (dev ()).g; code = 0; gone = false });
    command "prepare" ~pre:loaded_only
      (small_image ^-> small_functions @-> returns unit)
      (fun m f -> if f = "small" && m.small = Unmade then m.small <- Prepared)
      (fun s f -> start s.si f);
    command "entry" ~pre:loaded_only
      (small_image ^-> small_functions @-> returns string)
      entry_model entry_answer;
    command "entry at once"
      ~pre:(fun m -> (not m.unloaded) && m.small <> Entered)
      (small_image ^-> returns string)
      (fun m ->
        m.small <- Prepared;
        entry_model m "small")
      (fun s ->
        start s.si "small";
        entry_answer s "small");
    command "unload"
      ~pre:(fun m -> not m.unloaded)
      (small_image ^-> returns int)
      unload_model unload_drop;
    command "unload at once"
      ~pre:(fun m -> not m.unloaded)
      (small_image ^-> returns int)
      unload_model
      (fun s ->
        Rig_metal.settle ();
        let before = Rig_metal.pipelines () in
        start s.si "small";
        Rig_metal.unload (dev ()).g s.si;
        s.gone <- true;
        Rig_metal.settle ();
        before - Rig_metal.pipelines ());
  ]

(* An unload while the gate holds a prepare's start returns at once, and the
   pipeline, built once the gate opens, is released: the process holds as
   many pipelines as before the load. Metal compiles from the library the
   unload released and the start keeps; a library released while Metal
   compiles is reached only by timing, by the stateful test's unload at once
   and by test_interrupt's prepares. *)
let unload_unstored () =
  let t = dev () in
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  Rig_metal.hold_builds true;
  Fun.protect ~finally:(fun () -> Rig_metal.hold_builds false) (fun () ->
      let i = threadgroup t.g in
      start i "small";
      equal int ~msg:"prepared" 1 (Rig_metal.held i);
      Rig_metal.unload t.g i;
      equal int ~msg:"while held" before (Rig_metal.pipelines ()));
  Rig_metal.settle ();
  equal int ~msg:"once answered" before (Rig_metal.pipelines ())

let unloaded_releases () =
  let t = dev () in
  let weaks =
    List.init 60 (fun _ ->
        let i = load t.g in
        let w =
          S.weak (Nativeint.of_int (found (S.entry i "fill")).code)
        in
        Rig_metal.unload t.g i;
        w)
  in
  Gc.full_major ();
  List.iteri
    (fun k w -> equal bool ~msg:(strf "image %d" k) false (S.alive w))
    weaks;
  several_fills ()

(* An entry's parameters are the bytes of the struct its function reads as
   buffer 0, trailing padding included; [Some 0] with no buffer 0, and [None]
   where buffer 0 points to words. *)
let entry_params () =
  let t = dev () in
  let l = launch_image t.d in
  let params f = Rig.Image.params (require_some (Rig.Image.resolve l f)) in
  equal (option int) ~msg:"twice: two pointers and a word" (Some 24)
    (params "twice");
  equal (option int) ~msg:"neighbours: a pointer and a word" (Some 16)
    (params "neighbours");
  equal (option int) ~msg:"last" (Some 4096) (params "last");
  equal (option int) ~msg:"empty, of no buffer 0" (Some 0) (params "empty");
  let i =
    match
      require_ok (Rig_metal.image t.g (S.fixture ~dir:"fixtures" "threadgroup"))
    with
    | Rig_edge.Loaded i -> i
    | Place _ -> failf "Metal asked to place its code"
  in
  equal (option int) ~msg:"small: words at buffer 0" None
    (found (S.entry i "small")).params;
  Rig_metal.unload t.g i

(* A resolve whose build has not started, as when Metal blocks a build's start,
   returns to OCaml at least every 200 ms, where a signal's handler runs: a
   Ctrl-C's Sys.Break ends it, the device stays, and the next resolve takes the
   pipeline of the same build. The gate holds the build's start, before Metal
   sees the function, for as long as the test needs. A watchdog parked outside
   OCaml opens it once unparked or once its park ends at its bound, so a prepare
   or resolve that blocks returns rather than hangs; the watchdog, still parked
   as the resolve returns, shows that the gate held the start throughout. The
   prepare queues the start before the interrupter watches, so the resolve's
   only timed wait is the build's. The handler raises Sys.Break on the resolving
   thread alone. *)
let break_resolve () =
  if not Rig_support.sees_waits then
    skip ~reason:"the system shows no thread's blocking call" ();
  let t = dev () in
  let image =
    require_ok ~pp:Format.pp_print_string
      (Rig.Image.load t.d (S.fixture ~dir:"fixtures" "threadgroup"))
  in
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  let waiting = Thread.id (Thread.self ()) and taken = ref "nowhere" in
  let handle _ =
    if Thread.id (Thread.self ()) = waiting then raise Sys.Break
    else taken := "on another thread"
  in
  let resolve () =
    match Rig.Image.resolve image "small" with
    | Some _ -> "resolved, the signal taken " ^ !taken
    | None -> "None"
    | exception Sys.Break -> "Sys.Break"
  in
  Rig_metal.hold_builds true;
  let watchdog = ref None and handler = ref None in
  let got, raised, gated, held =
    Fun.protect
      ~finally:(fun () ->
        Option.iter (Sys.set_signal Sys.sigint) !handler;
        Rig_support.unpark ();
        Option.iter Thread.join !watchdog;
        Rig_metal.hold_builds false)
      (fun () ->
        let open_gate () =
          Rig_support.park ();
          Rig_metal.hold_builds false
        in
        watchdog := Some (Thread.create open_gate ());
        Rig_support.await "the watchdog" Rig_support.parked;
        handler := Some (Sys.signal Sys.sigint (Sys.Signal_handle handle));
        Rig.Image.prepare image "small";
        let got, raised = Rig_support.interrupt_in_wait ~timed:true resolve in
        (got, raised, Rig_support.parked (), Rig_metal.pipelines ()))
  in
  equal ~msg:"the resolve waited" bool true raised;
  equal ~msg:"the waiting resolve" string "Sys.Break" got;
  equal ~msg:"the start held as the resolve returned" bool true gated;
  equal ~msg:"pipelines while the start is held" int before held;
  equal ~msg:"the loss" (option string) None (Rig.lost t.d);
  Rig_metal.settle ();
  is_some ~msg:"the next resolve" (Rig.Image.resolve image "small");
  equal ~msg:"pipelines once answered" int (before + 1) (Rig_metal.pipelines ())

let images =
  group "images"
    [
      test
        "a resolve whose build's start is held ends at a signal, keeping the \
         device and the build"
        break_resolve;
      test "a function that is no compute kernel is an error" no_kernel;
      test "an entry beyond the GPU's limits raises, each time" beyond_limits;
      stateful ~domains:2 ~count:30
        "an image prepared and entered from two domains makes one pipeline \
         a function"
        entry_commands;
      stateful ~count:100
        "a prepared function's entry is its pipeline, and an unload releases \
         it"
        small_commands;
      test
        "an unload before a compile's start releases the pipeline once \
         built"
        unload_unstored;
      test "unloaded images release their pipelines" unloaded_releases;
      test "an entry's parameters are its buffer 0's struct" entry_params;
    ]

(* Specialised images

   A specialised metallib is the bytes "RMSC", a count, that many
   little-endian 32-bit words, then a metallib (rig_metal.mli's Code
   section). The kernels of the fixture [constants] write their constants'
   values, and each case compares them with the values the words give at
   the types the kernel declares (constants.metal, narrow.metal). *)

let constants = S.fixture ~dir:"fixtures" "constants"

(* The specialised metallib of [lib] whose values are the words [ws]. *)
let specialised ?(lib = constants) ws =
  let b = Buffer.create (8 + (4 * List.length ws) + String.length lib) in
  Buffer.add_string b "RMSC";
  Buffer.add_int32_le b (Int32.of_int (List.length ws));
  List.iter (fun w -> Buffer.add_int32_le b (Int32.of_int w)) ws;
  Buffer.add_string b lib;
  Buffer.contents b

let load_on d binary =
  require_ok ~pp:Format.pp_print_string (Rig.Image.load d binary)

(* The signed 32-bit words of [b]'s first [n]. *)
let signed b n =
  let s = contents b in
  List.init n (fun i -> Int32.to_int (String.get_int32_le s (4 * i)))

(* [f] of [image] run once over one thread, writing into [out]. *)
let run_once d image f out =
  let s = Sub.make d [| launch image f ~params:8 [ Sub.write 0 ~at:0 ] |] in
  run_wait s [| launch_args 8 |] [| out |]

(* The first [n] words [f] of [binary] writes, or the reason of the
   refusal, which every resolve raises again. *)
let written d binary f n =
  let image = load_on d binary in
  match Rig.Image.resolve image f with
  | exception Invalid_argument why ->
      raises (Invalid_argument why) (fun () -> Rig.Image.resolve image f);
      let from = strf "Rig.Image.resolve: %s cannot run %s: " (Rig.name d) f in
      let n = String.length from in
      equal string ~msg:"the refusal's start" from (String.sub why 0 n);
      Error (String.sub why n (String.length why - n))
  | _ ->
      let out = zeroed d 32 in
      run_once d image f out;
      Ok (signed out n)

type spec = {
  f : string;
  words : int list option; (* [None] for the metallib alone *)
  expect : (int list, string) result;
}

let pp_words = Format.(pp_print_list ~pp_sep:pp_print_space pp_print_int)

let spec_id { f; words; _ } =
  match words with
  | None -> f ^ " of the metallib alone"
  | Some ws -> Format.asprintf "%s of [%a]" f pp_words ws

let refusal_prefix = "no pipeline: "

(* Words for constants 0 to 8 of [typed], from 3 on [ws]. *)
let typed ws = Some ([ 0; 0; 0 ] @ ws)

(* The refusal of [f] whose constant [c] (index [k]) reads its word as [x],
   a value its type cannot hold. *)
let out_of_range f x c k ws =
  {
    f;
    words = ws;
    expect =
      Error
        (refusal_prefix
        ^ strf "the value %d lies outside the type of its constant %s (%d)" x c
            k);
  }

let specs =
  [
    { f = "pair"; words = Some [ 5; 9 ]; expect = Ok [ 5; 9 ] };
    { f = "pair"; words = Some [ 0xffff_ffff; 0 ]; expect = Ok [ -1; 0 ] };
    { f = "pair"; words = Some [ 5; 9; 1 ]; expect = Ok [ 5; 9 ] };
    {
      f = "pair";
      words = Some [ 5 ];
      expect =
        Error
          (refusal_prefix
          ^ "its required constant b (1) is past the image's 1 value");
    };
    { f = "fixed"; words = None; expect = Ok [ 42 ] };
    { f = "fixed"; words = Some [ 1; 2; 3; 4 ]; expect = Ok [ 42 ] };
    { f = "optional"; words = None; expect = Ok [ 7 ] };
    { f = "optional"; words = Some [ 5; 9 ]; expect = Ok [ 7 ] };
    { f = "optional"; words = Some [ 5; 9; 3 ]; expect = Ok [ 3 ] };
    { f = "narrow"; words = Some [ 5; 9 ]; expect = Ok [ 5 ] };
    { f = "narrow"; words = Some [ 0xffff_8000 ]; expect = Ok [ -32768 ] };
    { f = "pair"; words = Some [ 40000; 9 ]; expect = Ok [ 40000; 9 ] };
    out_of_range "narrow" 40000 "s" 0 (Some [ 40000; 9 ]);
    {
      f = "typed";
      words = typed [ 1; 0xffff_ff80; 255; 0xffff_8000; 65535; 0x8000_0000 ];
      expect = Ok [ 1; -128; 255; -32768; 65535; -0x8000_0000 ];
    };
    {
      f = "typed";
      words = typed [ 0; 127; 0; 32767; 0; 0x7fff_ffff ];
      expect = Ok [ 0; 127; 0; 32767; 0; 0x7fff_ffff ];
    };
    out_of_range "typed" 2 "t_bool" 3 (typed [ 2; 0; 0; 0; 0; 0 ]);
    out_of_range "typed" 128 "t_char" 4 (typed [ 0; 128; 0; 0; 0; 0 ]);
    out_of_range "typed" (-129) "t_char" 4
      (typed [ 0; 0xffff_ff7f; 0; 0; 0; 0 ]);
    out_of_range "typed" 256 "t_uchar" 5 (typed [ 0; 0; 256; 0; 0; 0 ]);
    out_of_range "typed" 32768 "t_short" 6 (typed [ 0; 0; 0; 32768; 0; 0 ]);
    out_of_range "typed" (-32769) "t_short" 6
      (typed [ 0; 0; 0; 0xffff_7fff; 0; 0 ]);
    out_of_range "typed" 65536 "t_ushort" 7 (typed [ 0; 0; 0; 0; 65536; 0 ]);
    out_of_range "typed" 0xffff_ffff "t_ushort" 7
      (typed [ 0; 0; 0; 0; 0xffff_ffff; 0 ]);
    {
      f = "real";
      words = typed [ 0; 0; 0; 0; 0; 0 ];
      expect = Ok [ Int32.to_int (Int32.bits_of_float 1.5) ];
    };
    {
      f = "real";
      words = typed [ 0; 0; 0; 0; 0; 0; 0 ];
      expect =
        Error
          (refusal_prefix
          ^ "its constant f (9) is of a type the image's values do not carry");
    };
  ]

let specialises { f; words; expect } =
  let t = dev () in
  let binary =
    match words with None -> constants | Some ws -> specialised ws
  in
  let n = match expect with Ok ws -> List.length ws | Error _ -> 0 in
  equal
    (result (list int) string)
    expect (written t.d binary f n)

(* A function whose required constant has no value is refused, whatever the
   image gives the others: the metallib alone, or a header of no words. *)
let required_missing () =
  let t = dev () in
  let missing binary =
    match written t.d binary "pair" 2 with
    | Ok ws -> failf "made a pipeline, which wrote %a" pp_words ws
    | Error why ->
        equal string ~msg:"the reason's start" refusal_prefix
          (String.sub why 0 (String.length refusal_prefix));
        why
  in
  let required n = strf "is past the image's %d values" n in
  let ends why s =
    equal string s (String.sub why (String.length why - String.length s)
                      (String.length s))
  in
  ends (missing constants) (required 0);
  ends (missing (specialised [])) (required 0)

(* A header that breaks the format is the load's error, and a metallib that
   follows a header loads as Metal loads it. *)
let malformed () =
  let t = dev () in
  let le32 w =
    let b = Bytes.create 4 in
    Bytes.set_int32_le b 0 (Int32.of_int w);
    Bytes.to_string b
  in
  let load b =
    match Rig_metal.image t.g b with
    | Ok (Rig_edge.Loaded i) ->
        Rig_metal.unload t.g i;
        Ok ()
    | Ok (Place _) -> Error "Metal asked to place its code"
    | Error why -> Error why
  in
  let refused msg b why =
    equal ~msg (result unit string) (Error why) (load b)
  in
  let short = "the specialised metallib ends inside its count" in
  refused "the magic alone" "RMSC" short;
  refused "half a count" "RMSC\001\000" short;
  refused "a value short" ("RMSC" ^ le32 2 ^ le32 5)
    "the specialised metallib's 2 values pass its 12 bytes";
  refused "the most values"
    ("RMSC" ^ le32 0xffff_ffff ^ constants)
    (strf "the specialised metallib's %d values pass its %d bytes" 0xffff_ffff
       (8 + String.length constants));
  refused "no metallib" ("RMSC" ^ le32 1 ^ le32 5)
    "no metallib follows the specialised metallib's 1 value";
  equal ~msg:"no values" (result unit string) (Ok ())
    (load (specialised []));
  match load (specialised [ 5 ] ~lib:"no metallib") with
  | Ok () -> fail "bytes that are no metallib loaded"
  | Error why ->
      let prefix = "loading the image: " in
      equal string ~msg:"bytes that are no metallib" prefix
        (String.sub why 0 (min (String.length why) (String.length prefix)))

(* Collects what is unreachable, then makes a call on [d] that unloads the
   images it finds collected, whose work is done. *)
let drain d =
  Gc.full_major ();
  Gc.full_major ();
  ignore (B.create d 0 : B.t)

(* rig_metal's refusal of an image's values comes from the start, which asks
   Metal for the function's constants on the queue the gate holds: a prepare
   that waits for nothing finds it unanswered while the gate is closed, and
   answered once it opens, with the refusal the entry answers. The image
   [specialised [ 5 ]] gives [pair] no value for its required constant b. *)
let refusal_held () =
  let t = dev () in
  let i =
    match require_ok (Rig_metal.image t.g (specialised [ 5 ])) with
    | Rig_edge.Loaded i -> i
    | Place _ -> failf "Metal asked to place its code"
  in
  Rig_metal.settle ();
  Rig_metal.hold_builds true;
  Fun.protect ~finally:(fun () -> Rig_metal.hold_builds false) (fun () ->
      equal bool ~msg:"answered while held" false
        (Rig_metal.prepare i "pair" ~still_ms:0));
  Rig_metal.settle ();
  equal bool ~msg:"answered once open" true
    (Rig_metal.prepare i "pair" ~still_ms:0);
  equal string
    (refusal_prefix ^ "its required constant b (1) is past the image's 1 value")
    (refusal (Rig_metal.entry i "pair"));
  Rig_metal.unload t.g i

(* A specialised function's start waits behind the gate: a prepare finds the
   function unanswered while the gate holds it, and an unload before the
   start returns at once. Once the gate opens, the start specialises the
   function from the library the unload released, the compile follows on
   the queue, and the pipeline it builds is released; settling waits for
   both. *)
let chained_unstored () =
  let t = dev () in
  let loaded () =
    match require_ok (Rig_metal.image t.g (specialised [ 3; 4 ])) with
    | Rig_edge.Loaded i -> i
    | Place _ -> failf "Metal asked to place its code"
  in
  drain t.d;
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  Rig_metal.hold_builds true;
  Fun.protect ~finally:(fun () -> Rig_metal.hold_builds false) (fun () ->
      let i = loaded () in
      equal bool ~msg:"answered while held" false
        (Rig_metal.prepare i "pair" ~still_ms:100);
      equal int ~msg:"prepared" 1 (Rig_metal.held i);
      Rig_metal.unload t.g i;
      equal int ~msg:"while held" before (Rig_metal.pipelines ()));
  Rig_metal.settle ();
  equal int ~msg:"once answered" before (Rig_metal.pipelines ());
  let i = loaded () in
  S.answered i "pair";
  equal int ~msg:"an entry's" (before + 1) (Rig_metal.pipelines ());
  ignore (found (Rig_metal.entry i "pair")).code;
  Rig_metal.unload t.g i;
  equal int ~msg:"unloaded" before (Rig_metal.pipelines ())

let keys = 8

(* Images of one metallib under [keys] headers each compute with their own
   constants, and each releases its pipeline once unreachable. *)
let released_keys () =
  let t = dev () in
  drain t.d;
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  let key k () =
    equal
      (result (list int) string)
      ~msg:(strf "key %d" k)
      (Ok [ k; 100 + k ])
      (written t.d (specialised [ k; 100 + k ]) "pair" 2)
  in
  for k = 1 to keys do
    key k ()
  done;
  drain t.d;
  Rig_metal.settle ();
  equal int ~msg:"pipelines once collected" before (Rig_metal.pipelines ())

(* A kept submission over a specialised image keeps it, so it runs with the
   image's constants after its other references went, and releases the
   pipeline once unreachable itself. *)
let kept_submission () =
  let t = dev () in
  drain t.d;
  Rig_metal.settle ();
  let before = Rig_metal.pipelines () in
  let make () =
    let image = load_on t.d (specialised [ 21; 22 ]) in
    Sub.make t.d [| launch image "pair" ~params:8 [ Sub.write 0 ~at:0 ] |]
  in
  let runs () =
    let s = make () in
    drain t.d;
    for round = 1 to 2 do
      let out = zeroed t.d 32 in
      run_wait s [| launch_args 8 |] [| out |];
      equal (list int) ~msg:(strf "round %d" round) [ 21; 22 ] (signed out 2)
    done;
    equal int ~msg:"pipelines while kept" (before + 1) (Rig_metal.pipelines ())
  in
  runs ();
  drain t.d;
  Rig_metal.settle ();
  equal int ~msg:"pipelines once collected" before (Rig_metal.pipelines ())

let specialised_images =
  group "specialised images"
    [
      cases ~id:spec_id "a function computes with the values its header gives"
        specs specialises;
      test "a function without a required constant's value is refused"
        required_missing;
      test "a header that breaks the format is an error" malformed;
      test
        "a refusal of the image's values waits behind the gate with its \
         start"
        refusal_held;
      test
        "a specialised function's start waits behind the gate, and an \
         unload before it releases the pipeline once built"
        chained_unstored;
      test
        "each key's image computes with its constants and releases its \
         pipeline"
        released_keys;
      test "a kept submission keeps its specialised image" kept_submission;
    ]

(* Timeline and loss *)

(* A loss that finds work running stops the device, the work runs to its end,
   and its indirect command buffer is released after. *)
let stopped_running () =
  S.with_ @@ fun s ->
  let t = dev_of s in
  let out = alloc t 256 and args = alloc t args_bytes in
  set_args args ~at:0 ~out:(gpu out) ~c:5_000_000;
  let spin = pipeline t "spin" in
  let b = require_ok (icb t args [| dispatch spin |]) in
  let w = S.weak b.handle in
  ignore (submit t [| S.execute b |]);
  raises_match
    (function Rig.Lost _ -> true | _ -> false)
    (fun () -> submit t [| S.failing 7 |]);
  S.close s;
  (* The submission's hold of the ICB goes at a drain that finds the device
     Stopped, which the word shows once the completion handler has run. *)
  await_word t.d (Rig.submitted t.d);
  await_release t.d w

(* Images still loaded when the device stops stay loaded: their unload after the
   stop releases them. *)
let unload_after_stop () =
  let g = S.driver () in
  let i = load g in
  let weak f = S.weak (Nativeint.of_int (found (S.entry i f)).code) in
  let weaks = [ weak "fill"; weak "step"; weak "bump" ] in
  S.stop_driver g;
  List.iteri
    (fun k w ->
      equal bool ~msg:(strf "pipeline %d after the stop" k) true (S.alive w))
    weaks;
  Rig_metal.unload g i;
  List.iteri
    (fun k w ->
      equal bool ~msg:(strf "pipeline %d after the unload" k) false (S.alive w))
    weaks

let timeline =
  group "timeline"
    [
      test
        "a loss while work runs: the work runs to its end, and its indirect \
         command buffer is released after"
        stopped_running;
      test "an image a stop left loaded is released by its unload"
        unload_after_stop;
    ]

(* Interrupts *)

(* An exception at any allocation of an alloc, a free, an entry or an unload
   leaves the device's guard free: the driver's next calls and its stop run. *)
let interrupted_calls () =
  let fill = S.fixture ~dir:"fixtures" "fill" in
  S.with_driver @@ fun g ->
  let calls () =
    Rig_metal.free g (alloc_on g 64);
    match require_ok (Rig_metal.image g fill) with
    | Rig_edge.Loaded i ->
        ignore (found (S.entry i "fill"));
        Rig_metal.unload g i
    | Place (n, _) -> failf "the device asked to place %d bytes of code" n
  in
  let rec from n =
    let raised = Rig_support.interrupted n calls in
    calls ();
    if raised then from (n + 1)
  in
  from 1

let interrupts =
  group "interrupts"
    [
      test "an exception at any allocation of a call leaves the guard free"
        interrupted_calls;
    ]

(* Opening and misuse *)

let two_devices () =
  let b = second () in
  Fun.protect ~finally:(fun () -> Rig_metal.stop b ~fault:None) @@ fun () ->
  S.with_ @@ fun a ->
  let base = Rig.submitted a.d in
  Rig.Point.wait (S.submit a [||]);
  equal int (base + 1) (S.signaled a.g);
  equal int 0 (S.signaled b)

(* rig finds the record the device's facts declare, and none on the host. *)
let declared () =
  let t = dev () in
  (match Rig.capability t.d Rig_metal_abi.key with
  | Some c -> equal bool ~msg:"the record" true (c == Rig_metal.capability t.g)
  | None -> fail "no record under the key");
  is_none ~msg:"the host" (Rig.capability Rig.host Rig_metal_abi.key)

(* Every buffer starts on a multiple of 256 bytes, as rig_metal.mli states. *)
let alignment () =
  let t = dev () in
  equal int 256 (Rig.alignment t.d)

let apple_align () =
  let t = dev () in
  if not (String.starts_with ~prefix:"Apple" (Rig_metal.facts t.g).arch) then
    skip ~reason:"the GPU is of a Mac family" ();
  equal int 4 (Rig_metal.capability t.g).align

(* The reasons a GPU without residency sets opens no device: an Apple family
   below Apple6, or a set Metal does not make. *)
let no_residency =
  [
    "the GPU's Apple family is below Apple6, which residency sets need";
    "Metal made no residency set";
  ]

let opening =
  group "opening"
    [
      test "a device other than 0 is an error" (fun () ->
          is_error (Rig_gpu_support.opened (Rig_metal.gpu 1)));
      test "an open inside a lock of its thread's raises naming it" (fun () ->
          let opened () =
            match Rig_gpu_support.opened (Rig_metal.gpu 1) with
            | Ok _ -> "opened"
            | Error _ -> "error"
            | exception Invalid_argument why
              when String.starts_with ~prefix:"Rig_metal.gpu: called from" why
              ->
                "refused"
          in
          equal ~msg:"inside the lock" string "refused"
            (Rig_support.inside_lock opened);
          equal ~msg:"outside" string "error" (opened ()));
      test "a negative device is misuse" (fun () ->
          raises_match Exn.invalid_arg (fun () ->
              Rig_gpu_support.opened (Rig_metal.gpu (-1)));
          raises_match Exn.invalid_arg (fun () -> (Rig_metal.gpu (-1)).name));
      test "device names" (fun () ->
          equal (list string)
            [ "METAL"; "METAL:1"; "METAL:7" ]
            (List.map (fun i -> (Rig_metal.gpu i).name) [ 0; 1; 7 ]));
      test "two opens are two devices, each with its own word" two_devices;
      test "an Apple GPU aligns arguments to 4 bytes" apple_align;
      test "rig finds its record" declared;
      test "the device states an alignment of 256" alignment;
      test "off macOS no device opens" (fun () ->
          if S.macos then skip ~reason:"macOS" ();
          equal (result int string) (Ok 0) (Rig_metal.count ());
          equal (result pass string) (Error "Metal exists on macOS only")
            (Rig_gpu_support.opened (Rig_metal.gpu 0)));
      test "a virtual Mac's GPU opens no device, for want of residency sets"
        (fun () ->
          if not S.virtual_mac then skip ~reason:"no virtual Mac" ();
          mem (result pass string)
            (Rig_gpu_support.opened (Rig_metal.gpu 0))
            (List.map Result.error no_residency));
    ]

let () =
  clear_files ();
  exit
    (run "rig_metal"
       [
         ring_tests;
         work;
         commits;
         cadence;
         icbs;
         launches;
         memory;
         file_tests;
         images;
         specialised_images;
         timeline;
         interrupts;
         opening;
       ])
