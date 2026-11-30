(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Sub = Rig.Submission

type bigbytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

type slot =
  | Operand of int
  | Workspace
  | Tickets
  | Fresh of int
  | Constant of { key : string; length : int; bytes : unit -> bigbytes }
  | Uploaded of string

let kept_workspace = 64 * 1024 * 1024
let kept_tickets = 4 * 1024 * 1024
let kept_constants = 64 * 1024 * 1024
let kept_constant_count = 16

(* The count of changes to a bound a plan reads. *)
let epoch_count = Atomic.make 0
let epoch () = Atomic.get epoch_count
let renew () = Atomic.incr epoch_count

(* The bounds {!finish} applies, below the kept sizes in tests. *)
let workspace_bound = Atomic.make kept_workspace
let tickets_bound = Atomic.make kept_tickets

let bound_fresh ~workspace ~tickets =
  if workspace < 0 || workspace > kept_workspace then
    invalid_arg "Nx_metal.bound_fresh: workspace";
  if tickets < 0 || tickets > kept_tickets then
    invalid_arg "Nx_metal.bound_fresh: tickets";
  Atomic.set workspace_bound workspace;
  Atomic.set tickets_bound tickets;
  renew ()

(* The most launches of a call {!finish} keeps, below every count in tests. *)
let kept_bound = Atomic.make max_int

let bound_kept ~launches =
  if launches < 0 then invalid_arg "Nx_metal.bound_kept: launches";
  Atomic.set kept_bound launches;
  renew ()

type ref = { word : int; slot : int; write : bool }
type cost = { bytes : int; lone : int; lones : int; ops : int; chain : int }

(* A launch {!traced} saw. *)
type traced = {
  kernel : Kernels.t;
  constants : int array;
  groups : int * int * int;
  threads : int;
  resident : int;
  cost : cost;
  tickets : bool;
  words : Bytes.t;
}

type launch = {
  kernel : Kernels.t;
  constants : int array;
  groups : int * int * int;
  threads : int * int * int;
  shared : int;
  resident : int;
  cost : cost;
  words : Bytes.t;
  refs : ref array;
}

type run = { launches : launch array; times : int }

type part = {
  runs : run array;
  binds : int array;
  local : int array;
  kept : bool;
  commits : bool;
}

type t = {
  runs : run array;
  slots : slot array;
  workspace : int;
  tickets : int;
  parts : part array;
  zeroing : int;
  tickets_slot : int;
}

(* Time budget

   The M1 of 7 GPU cores is taken to be the slowest GPU nx.metal computes on. By
   Apple's specifications, every Mac GPU of a later family has at least 8 cores
   and 100 GB/s. Its clock, the rates below measured on the M1 Max, its dispatch
   cost and the groups a core holds are taken to be at least the M1's, and its
   watchdog at least Apple7's. The M1's rates: 0.85 of its LPDDR4X's 68.25 GB/s,
   since the M1 Max reaches 0.93 of its own 400 GB/s in a copy, and 1.8 counted
   in whole lines from a source strided by a line; 0.91 of a float32 operation a
   lane and a cycle, 128 lanes a core, at a nominal 1.278 GHz, the best case:
   128 independent fmas a step, written out, reach 0.91 of one a lane and a
   cycle in a full grid of the M1 Max, and the M1 is taken to reach the same
   fraction; a dependent chain's 35.5 ns a link and a dependent device read's
   472 ns, measured on the M1 Max at 1.296 GHz in a lone thread, rounded to 25e6
   links a second and 16 links a read.

   A read that hits cache takes at most 2.3 links in eig's products, two reads a
   term, in a group alone on its core, rounded to 3.

   The rates hold at the GPU's sustained clock. A launch issued after idle
   starts lower, at down to about 0.3 of it, so its work can take up to about 3
   times its estimate. The budget leaves that margin: 50 ms is a tenth of the
   0.5 s after which Apple7's watchdog has ended a command buffer. A larger
   budget must keep it.

   A launch takes the time of its most loaded core, which runs [q] of its
   groups, [q = ceil (g / cores)] on the GPU the call is planned for: on the M1
   Max, the 4 groups of a launch's last wave took a whole wave's time. A device
   is planned for at the M1's 7 cores, the fewest of the GPUs nx.metal computes
   on, so that no GPU runs more groups a core. That core reads its groups' bytes
   at its share of the bandwidth, a launch of fewer groups than cores included,
   so that the estimate does not fall as groups grow at any cores. On the M1
   Max, a lone group of 256 threads copying with one load in flight a thread
   moved 19.9 GB/s, and a core of a full wave 11.0 to 11.7. The least share
   among the M1 to M4 GPUs, base, Pro, Max and Ultra, is the 18-core M3 Pro's:
   0.85 of 150 GB/s over 18 cores, 7.1 GB/s, against the 8-core M1's 7.25. The
   0.85 is the M1's fraction above, assumed of every GPU. The share bounds
   traffic; a group that waits on its reads counts the waits in its chain.

   A launch has a fixed cost, the command processor's, which no count of the
   launch's states. It bounds microseconds: a choice between plans of different
   launch counts. Measured on the M1 Max, scaled to the M1 by the clock alone
   (1.296/1.278), as no M1 is at hand to show its command processor's cost
   differs, and taken 1.48 times: a dispatch of an empty kernel in a chain of
   dependent dispatches takes 1.24 to 1.37 us. *)

let line = 128
let bandwidth = 0.85 *. 68.25e9
let fewest_cores = 7
let core_share = 0.85 *. 150.0e9 /. 18.
let lanes = 128
let most_threads = 1024
let nominal_clock = 1.278e9
let op_rate = 0.91 *. nominal_clock
let lane_rate = 25.0e6
let read_links = 16
let fetch_links = 3
let divide_ops = 16
let wide_divide_ops = 96
let native_divide_ops = 4096
let core_threads = 3072
let core_memory = 64 * 1024
let budget = 0.05
let most_refs = Kernels.loop_buffers + 1
let part_budget = 10.0
let part_launches = 100_000

(* rig_metal commits a command buffer once 256 values have joined it. *)
let commit_after = part_budget /. 256.
let margin = 1.48 *. (1.296 /. 1.278)
let dispatch = margin *. 1.37e-6

type gpu = {
  cores : int;
  ranked : Kernels.t -> int array -> int;
  granted : Kernels.t -> int array -> int;
}

let gpu ~cores ?ranked ~granted () =
  if cores < 1 then invalid_arg "Plan.gpu: cores";
  { cores; ranked = Option.value ranked ~default:granted; granted }

let cores g = g.cores
let ranked g = g.ranked
let granted g = g.granted
let probing g = { g with granted = g.ranked }

(* {!estimate} and {!seconds} without their optional argument, inlined, so that
   a caller here that compares or sums the result boxes no float and no option.
   The most loaded core runs [q] groups, each a group's share of [c], and
   [c.lone] for each of them that moves it. A share is exact where [c] is
   [groups] times a group's, so the estimate does not fall as [groups] grows by
   an ulp either. *)
let[@inline] rated ~share ~cores ~op_rate ~threads ~groups:(x, y, z) ~resident c
    =
  let groups = x * y * z in
  let wave = resident * cores in
  let chain =
    float ((groups + wave - 1) / wave) *. float c.chain /. lane_rate
  in
  let q = (groups + cores - 1) / cores in
  let filled = Int.min lanes (Int.min q resident * threads) in
  let lone = float (Int.min q c.lones * c.lone) in
  let q = float q and g = float groups in
  (((q *. (float c.bytes /. g)) +. lone) /. share)
  +. (q *. (float c.ops /. g) /. (float filled *. op_rate))
  +. chain

let[@inline] time ~gpu ~threads ~groups ~resident c =
  dispatch
  +. rated ~share:core_share ~cores:gpu.cores ~op_rate ~threads ~groups
       ~resident c

let estimate ~bandwidth ?share ~cores ~op_rate ~threads ~groups ?(resident = 1)
    c =
  let share =
    match share with Some s -> s | None -> bandwidth /. float cores
  in
  rated ~share ~cores ~op_rate ~threads ~groups ~resident c

let seconds ~gpu ~threads ~groups ?(resident = 1) c =
  time ~gpu ~threads ~groups ~resident c

(* rig rounds threadgroup memory to 16 bytes. *)
let holds ~threads shared =
  let by_threads = core_threads / threads in
  if shared = 0 then by_threads
  else Int.min by_threads (core_memory / ((shared + 15) land lnot 15))

let resident_of k ~granted ~shared =
  let threads = Kernels.threads k in
  Int.min (holds ~threads shared) (granted / threads)

let resident ~gpu k ~shared =
  resident_of k ~granted:(gpu.granted k [||]) ~shared

let most ~fits groups =
  if fits groups then Some groups
  else if not (fits 1) then None
  else
    (* [lo] fits, [hi] does not. *)
    let rec go lo hi =
      if hi - lo <= 1 then lo
      else
        let m = (lo + hi) / 2 in
        if fits m then go m hi else go lo m
    in
    Some (go 1 groups)

(* The most seconds of a launch, below {!budget} in tests. *)
let budget_bound = Atomic.make budget
let allowed () = Atomic.get budget_bound

let bound_budget s =
  if not (s > 0. && s <= budget) then invalid_arg "Nx_metal.bound_budget";
  Atomic.set budget_bound s;
  renew ()

(* The most launches and seconds of a part, below {!part_launches} and
   {!part_budget} in tests. *)
let part_launches_bound = Atomic.make part_launches
let part_bound = Atomic.make part_budget
let part_allowed () = Atomic.get part_bound

let bound_parts ~launches ~seconds =
  if launches < 1 || launches > part_launches then
    invalid_arg "Nx_metal.bound_parts: launches";
  if not (seconds > 0. && seconds <= part_budget) then
    invalid_arg "Nx_metal.bound_parts: seconds";
  Atomic.set part_launches_bound launches;
  Atomic.set part_bound seconds;
  renew ()

(* Building

   Slots get indices in the order the plan first names them. The workspace is
   carved as a stack: a call's launches run in order, each after the last, so a
   piece is free once the launches that use it are planned. A ticket word is
   zero at each launch's start, since the launch before left it zero, so every
   launch takes its tickets from the slot's start.

   [launched] holds the launches since the last repeat, [runs] the runs before
   them, the latest first. *)

type builder = {
  gpu : gpu;
  mutable launched : launch list;
  mutable runs : run list;
  mutable repeating : bool;
  mutable named : slot list;
  mutable count : int;
  mutable workspace_slot : int;
  mutable tickets_slot : int;
  mutable top : int;
  mutable peak : int;
  mutable ticket_bytes : int;
}

let make ~gpu =
  {
    gpu;
    launched = [];
    runs = [];
    repeating = false;
    named = [];
    count = 0;
    workspace_slot = -1;
    tickets_slot = -1;
    top = 0;
    peak = 0;
    ticket_bytes = 0;
  }

let gpu_of b = b.gpu

let add b s =
  b.named <- s :: b.named;
  b.count <- b.count + 1;
  b.count - 1

let rec find k i = function
  | [] -> -1
  | Operand j :: _ when j = k -> i
  | _ :: rest -> find k (i - 1) rest

let slot b k =
  if k < 0 then invalid_arg "Plan.slot: operand";
  match find k (b.count - 1) b.named with -1 -> add b (Operand k) | i -> i

let rec find_key key i = function
  | [] -> None
  | Constant c :: _ when String.equal c.key key -> Some (i, c.length)
  | _ :: rest -> find_key key (i - 1) rest

let constant b ~key ~length bytes =
  if length < 0 then invalid_arg "Plan.constant: length";
  match find_key key (b.count - 1) b.named with
  | None -> add b (Constant { key; length; bytes })
  | Some (i, l) when l = length -> i
  | Some _ -> invalid_arg (Printf.sprintf "Plan.constant: %S's length" key)

let rec find_bytes bytes i = function
  | [] -> -1
  | Uploaded s :: _ when String.equal s bytes -> i
  | _ :: rest -> find_bytes bytes (i - 1) rest

let uploaded b bytes =
  match find_bytes bytes (b.count - 1) b.named with
  | -1 -> add b (Uploaded bytes)
  | i -> i

let workspace b =
  if b.workspace_slot < 0 then b.workspace_slot <- add b Workspace;
  b.workspace_slot

let take b n =
  let at = (b.top + 255) land lnot 255 in
  b.top <- at + n;
  b.peak <- Int.max b.peak b.top;
  at

let mark b = b.top
let release b m = b.top <- m

let tickets_slot b =
  if b.tickets_slot < 0 then b.tickets_slot <- add b Tickets;
  b.tickets_slot

let tickets b n =
  b.ticket_bytes <- Int.max b.ticket_bytes (4 * n);
  0

(* Division by an invariant integer (Granlund and Montgomery, 1994): for [s =
   ⌈log₂ d⌉], [m = ⌊2³² (2^s - d) / d⌋ + 1] fits 32 bits, and [⌊n m / 2³²⌋ + n],
   shifted right by [s], is [n / d] for every [n] below 2³². The divisor of a
   number past 32 bits is 0, which no kernel reads. The word is m with s above
   it, an int, so that no plan boxes it; m's quotient is taken 16 bits at a
   time, since (2^s - d) 2³² passes 63 bits. *)
let divisor d =
  if d < 1 || d >= 1 lsl 32 then 0
  else
    let rec log2_up s = if 1 lsl s >= d then s else log2_up (s + 1) in
    let s = log2_up 0 in
    let a = ((1 lsl s) - d) lsl 16 in
    let r = (a mod d) lsl 16 in
    let m = ((a / d) lsl 16) + (r / d) + 1 in
    m lor (s lsl 32)

let words k = Bytes.make (8 * Kernels.words k) '\000'
let set w i v = Bytes.set_int64_le w (8 * i) (Int64.of_int v)
let group_memory = 32 * 1024
let most_groups = (1 lsl 32) - 1

(* The launches the domain planned since {!traced} began, the latest first. *)
let trace : traced list option Domain.DLS.key =
  Domain.DLS.new_key (fun () -> None)

let traced f =
  Domain.DLS.set trace (Some []);
  let taken () =
    let l = Option.value (Domain.DLS.get trace) ~default:[] in
    Domain.DLS.set trace None;
    List.rev l
  in
  match f () with
  | x -> (x, taken ())
  | exception e ->
      ignore (taken ());
      raise e

let unseen f =
  let seen = Domain.DLS.get trace in
  Domain.DLS.set trace None;
  Fun.protect ~finally:(fun () -> Domain.DLS.set trace seen) f

let record traced =
  match Domain.DLS.get trace with
  | None -> ()
  | Some l -> Domain.DLS.set trace (Some (traced :: l))

let axis_fits n = n > 0 && n <= most_groups

(* Each kernel's threads a group, by {!Kernels.index}, made once so that a
   launch's values take none of their own. *)
let group_threads = Array.map (fun k -> (Kernels.threads k, 1, 1)) Kernels.all

let specialised k =
  let f = Kernels.family k in
  f = Kernels.family_fft_steps
  || f = Kernels.family_tape_map
  || f = Kernels.family_tape_reduce
  || f = Kernels.family_tape_scan
  || f = Kernels.family_tape_network

let launch b kernel ~groups ?(shared = 0) ?(resident = 1) ?threads
    ?(constants = [||]) ~cost words refs =
  let x, y, z = groups in
  if not (axis_fits x && axis_fits y && axis_fits z) then
    invalid_arg "Plan.launch: groups";
  if shared < 0 || shared > group_memory then invalid_arg "Plan.launch: shared";
  if specialised kernel <> (Array.length constants > 0) then
    invalid_arg "Plan.launch: constants";
  let most = Kernels.threads kernel in
  let threads = Option.value threads ~default:most in
  if threads < 1 || threads > most then invalid_arg "Plan.launch: threads";
  if resident < 1 || resident > holds ~threads shared then
    invalid_arg "Plan.launch: resident";
  if cost.bytes < 0 || cost.ops < 0 || cost.chain < 0 then
    invalid_arg "Plan.launch: cost";
  if time ~gpu:b.gpu ~threads ~groups ~resident cost > allowed () then
    invalid_arg "Plan.launch: past the time budget";
  let n = Kernels.words kernel in
  if Bytes.length words <> 8 * n then invalid_arg "Plan.launch: words";
  if Array.exists (fun r -> r.word < 0 || r.word >= n) refs then
    invalid_arg "Plan.launch: a ref past the words";
  if Array.length refs > most_refs then invalid_arg "Plan.launch: refs";
  if Option.is_some (Domain.DLS.get trace) then begin
    let ticket r = r.slot = b.tickets_slot in
    let tickets = b.tickets_slot >= 0 && Array.exists ticket refs in
    record
      { kernel; constants; groups; threads; resident; cost; tickets; words }
  end;
  let threads =
    if threads = most then group_threads.(Kernels.index kernel)
    else (threads, 1, 1)
  in
  b.launched <-
    { kernel; constants; groups; threads; shared; resident; cost; words; refs }
    :: b.launched

(* A zeroing thread's work: its index and a store, at most what a copy's thread
   takes before its axes, measured at 101 operations. *)
let zero_ops = 128

(* The cost of zeroing in [groups] groups of [per] threads: each group's words,
   a line at each end of the launch, and each thread's work. *)
let zero_cost ~per ~groups =
  {
    bytes = 4 * per * groups;
    lone = 2 * line;
    lones = 1;
    ops = zero_ops * per * groups;
    chain = 0;
  }

(* The launches that zero the [bytes] of the slot [slot], one word a thread,
   each of as many whole groups as fit {!allowed} by {!seconds}, and at least
   one. *)
let zeroing ~gpu ?(at = 0) slot bytes =
  let per = Kernels.threads Kernels.Zero in
  let count = bytes / 4 in
  let fits g =
    time ~gpu ~threads:per ~groups:(g, 1, 1) ~resident:1
      (zero_cost ~per ~groups:g)
    <= allowed ()
  in
  let top = Int.max 1 (Int.min ((count + per - 1) / per) most_groups) in
  let most = per * Option.value (most ~fits top) ~default:1 in
  let piece first =
    let n = Int.min most (count - first) in
    let words = words Kernels.Zero in
    let groups = (n + per - 1) / per in
    set words Kernels.zero_dst (at + (4 * first));
    set words Kernels.zero_count n;
    {
      kernel = Kernels.Zero;
      constants = [||];
      threads = group_threads.(Kernels.index Kernels.Zero);
      groups = (groups, 1, 1);
      shared = 0;
      resident = 1;
      cost = zero_cost ~per ~groups;
      words;
      refs = [| { word = Kernels.zero_dst; slot; write = true } |];
    }
  in
  List.init ((count + most - 1) / most) (fun i -> piece (i * most))

let zero b ~slot ~at bytes =
  if at < 0 || at mod 4 <> 0 || bytes < 0 || bytes mod 4 <> 0 then
    invalid_arg "Plan.zero";
  let threads = Kernels.threads Kernels.Zero in
  List.fold_left
    (fun s (l : launch) ->
      launch b l.kernel ~groups:l.groups ~cost:l.cost l.words l.refs;
      s +. time ~gpu:b.gpu ~threads ~groups:l.groups ~resident:1 l.cost)
    0.
    (zeroing ~gpu:b.gpu ~at slot bytes)

(* Ends [b]'s run of the launches since the last repeat. *)
let flush b =
  match b.launched with
  | [] -> ()
  | l ->
      b.runs <- { launches = Array.of_list (List.rev l); times = 1 } :: b.runs;
      b.launched <- []

(* The trace's entries before [rest], the latest first. *)
let rec since rest l =
  if l == rest then []
  else match l with [] -> [] | x :: l -> x :: since rest l

(* [f]'s launches are planned once, and traced once for each time they run. *)
let repeat b ~times f =
  if times < 1 then invalid_arg "Plan.repeat: times";
  if b.repeating then invalid_arg "Plan.repeat: within a repeat";
  let before = b.launched and seen = Domain.DLS.get trace in
  b.launched <- [];
  b.repeating <- true;
  match f () with
  | exception e ->
      b.repeating <- false;
      b.launched <- before;
      raise e
  | () -> (
      b.repeating <- false;
      let unit = b.launched in
      b.launched <- before;
      match unit with
      | [] -> ()
      | _ when times = 1 -> b.launched <- unit @ before
      | _ -> (
          flush b;
          b.runs <-
            { launches = Array.of_list (List.rev unit); times } :: b.runs;
          match (seen, Domain.DLS.get trace) with
          | Some rest, Some l ->
              let once = since rest l in
              let l = ref l in
              for _ = 2 to times do
                l := once @ !l
              done;
              Domain.DLS.set trace (Some !l)
          | (None | Some _), _ -> ()))

(* The count of dispatches of [runs]. *)
let dispatches runs =
  Array.fold_left (fun n r -> n + (r.times * Array.length r.launches)) 0 runs

(* [f] of each launch of [runs] as they run: each run's launches mapped once,
   then copied for its later repetitions, into the one array the result is. *)
let expand runs f =
  let n = dispatches runs in
  if n = 0 then [||]
  else begin
    let lead = ref 0 in
    while runs.(!lead).times = 0 || Array.length runs.(!lead).launches = 0 do
      incr lead
    done;
    let first = f runs.(!lead).launches.(0) in
    let out = Array.make n first and at = ref 0 in
    for j = 0 to Array.length runs - 1 do
      let r = runs.(j) in
      let m = if r.times = 0 then 0 else Array.length r.launches in
      let start = !at in
      for i = 0 to m - 1 do
        if start + i > 0 then out.(start + i) <- f r.launches.(i)
      done;
      for k = 1 to r.times - 1 do
        Array.blit out start out (start + (k * m)) m
      done;
      at := start + (r.times * m)
    done;
    out
  end

let unroll runs = expand runs Fun.id

(* Refuses a slot of [slots] no launch's ref names, a ref that names no slot,
   and a ref that writes a constant. A key ({!key}) holds refs alone, so the
   submission of a call that named one more slot than its refs would take fewer
   buffers than the call binds. *)
let check_named slots runs =
  let n = Array.length slots in
  let named = Array.make n false in
  let name r =
    if r.slot < 0 || r.slot >= n then
      invalid_arg (Printf.sprintf "Plan.finish: no slot %d" r.slot);
    (match slots.(r.slot) with
    | (Constant _ | Uploaded _) when r.write ->
        invalid_arg (Printf.sprintf "Plan.finish: slot %d is written" r.slot)
    | Constant _ | Uploaded _ | Operand _ | Workspace | Tickets | Fresh _ -> ());
    named.(r.slot) <- true
  in
  Array.iter
    (fun r -> Array.iter (fun l -> Array.iter name l.refs) r.launches)
    runs;
  Array.iteri
    (fun i named ->
      if not named then
        invalid_arg
          (Printf.sprintf "Plan.finish: slot %d is in no launch's refs" i))
    named

(* Parts

   A launch's parameters take its words rounded up to 256 bytes of the device's
   parameter arena, and a submit's blocks 32 bytes and twice its words for its
   values (Rig.submit). A part after the first stays within the first's of both,
   so that its submit grows neither: the arena grows only for a submission past
   the empty arena, and then to hold twice it. *)

let arena_bytes l = (Bytes.length l.words + 255) land lnot 255
let block_bytes l = 32 + (2 * Bytes.length l.words)

let[@inline] launch_seconds ~gpu l =
  time ~gpu ~threads:(Kernels.threads l.kernel) ~groups:l.groups
    ~resident:l.resident l.cost

(* A cut's state: the position of the next launch, launch [i] of repetition
   [rep] of run [j], and the part's launches, seconds and bytes so far. *)
type cursor = {
  mutable j : int;
  mutable rep : int;
  mutable i : int;
  mutable n : int;
  mutable secs : float;
  mutable a : int;
  mutable g : int;
}

(* Moves [c] past its launch. *)
let step runs c =
  let r = runs.(c.j) in
  c.i <- c.i + 1;
  if c.i = Array.length r.launches then begin
    c.i <- 0;
    c.rep <- c.rep + 1;
    if c.rep = r.times then begin
      c.rep <- 0;
      c.j <- c.j + 1
    end
  end

(* Adds [l] to [c]'s part where the part holds no launch yet or [l] keeps it
   within [most] launches, [allowed] seconds and [arena] and [blocks] bytes. *)
let take_one ~gpu c ~most ~allowed ~arena ~blocks l =
  let s = c.secs +. launch_seconds ~gpu l in
  let a = c.a + arena_bytes l and g = c.g + block_bytes l in
  let fits =
    c.n = 0 || (c.n < most && s <= allowed && a <= arena && g <= blocks)
  in
  if fits then begin
    c.n <- c.n + 1;
    c.secs <- s;
    c.a <- a;
    c.g <- g
  end;
  fits

(* Adds a repetition of [u] to [c]'s part where it keeps the part within its
   bounds, its launches' seconds summed in order. *)
let take_whole ~gpu c ~most ~allowed ~arena ~blocks u =
  let s = ref c.secs and a = ref c.a and g = ref c.g in
  for k = 0 to Array.length u - 1 do
    let l = u.(k) in
    s := !s +. launch_seconds ~gpu l;
    a := !a + arena_bytes l;
    g := !g + block_bytes l
  done;
  let m = Array.length u in
  let fits = c.n + m <= most && !s <= allowed && !a <= arena && !g <= blocks in
  if fits then begin
    c.n <- c.n + m;
    c.secs <- !s;
    c.a <- !a;
    c.g <- !g
  end;
  fits

(* Cuts the part from [c]'s position, leaving [c] at the next part's first
   launch with the part's sums: as many launches as keep it within its bounds
   and [arena] and [blocks] bytes, at least one, and in a run that repeats,
   whole repetitions, but where the part holds no launch and one repetition does
   not fit. *)
let cut ~gpu runs c ~arena ~blocks =
  let most = Atomic.get part_launches_bound and allowed = part_allowed () in
  c.n <- 0;
  c.secs <- 0.;
  c.a <- 0;
  c.g <- 0;
  let fits = ref true in
  while !fits && c.j < Array.length runs do
    let r = runs.(c.j) in
    let whole = r.times > 1 && c.i = 0 in
    let took =
      whole && take_whole ~gpu c ~most ~allowed ~arena ~blocks r.launches
    in
    if took then begin
      c.rep <- c.rep + 1;
      if c.rep = r.times then begin
        c.rep <- 0;
        c.j <- c.j + 1
      end
    end
    else if whole && c.n > 0 then fits := false
    else if take_one ~gpu c ~most ~allowed ~arena ~blocks r.launches.(c.i) then
      step runs c
    else fits := false
  done

(* The runs of [runs] from launch [i0] of repetition [rep0] of run [j0] to
   before launch [i1] of repetition [rep1] of run [j1]: whole repetitions keep
   their run's launches, with their count. *)
let slice runs ~j0 ~rep0 ~i0 ~j1 ~rep1 ~i1 =
  let out = ref [] in
  let add u first last times =
    if last > first then
      let launches =
        if first = 0 && last = Array.length u then u
        else Array.sub u first (last - first)
      in
      out := { launches; times } :: !out
  in
  for j = j0 to Int.min j1 (Array.length runs - 1) do
    let r = runs.(j) in
    let m = Array.length r.launches in
    let rep_a, i_a = if j = j0 then (rep0, i0) else (0, 0) in
    let rep_b, i_b = if j = j1 then (rep1, i1) else (r.times, 0) in
    if rep_a = 0 && i_a = 0 && rep_b = r.times then out := r :: !out
    else if rep_a = rep_b then add r.launches i_a i_b 1
    else begin
      let whole = if i_a > 0 then rep_a + 1 else rep_a in
      if i_a > 0 then add r.launches i_a m 1;
      if rep_b > whole then add r.launches 0 m (rep_b - whole);
      add r.launches 0 i_b 1
    end
  done;
  Array.of_list (List.rev !out)

(* The part of [runs], whose slots number the call's [n] slots in the order its
   launches first name them. *)
let part ~n ~kept ~secs runs =
  let local = Array.make n (-1) and binds = ref [] and count = ref 0 in
  let name r =
    if local.(r.slot) < 0 then begin
      local.(r.slot) <- !count;
      binds := r.slot :: !binds;
      incr count
    end
  in
  Array.iter
    (fun r -> Array.iter (fun l -> Array.iter name l.refs) r.launches)
    runs;
  {
    runs;
    binds = Array.of_list (List.rev !binds);
    local;
    kept;
    commits = secs > commit_after;
  }

(* Whether [p] holds [runs]' launches: one run of whole repetitions of a call's
   run, or the whole of it, in both. A part of a run's whole repetitions alone
   holds that run's launches, and every other part its own. *)
let alike (p : part) runs =
  match (p.runs, runs) with
  | [| r |], [| s |] -> r.launches == s.launches && r.times = s.times
  | _ -> false

(* The parts of a call of [n] slots after [first], which [c] ends, each within
   the first's bytes. A part that holds the launches of the one before is that
   part ({!alike}). A part that a bound ends within a run of several times is
   taken again, uncut, by every later part that starts at the same launch of a
   repetition and would end before the run's end: every such part starts on
   nothing and walks the same launches. So a run's parts are as few as the
   positions in a repetition at which its parts start. *)
let later ~gpu runs c first ~n ~zeroing ~kept_most =
  let arena = c.a and blocks = c.g in
  let parts = ref [ first ] and d = ref c.n and seen = Hashtbl.create 4 in
  while c.j < Array.length runs do
    let j0 = c.j and rep0 = c.rep and i0 = c.i in
    let r = runs.(j0) in
    match Hashtbl.find_opt seen (j0, i0) with
    | Some (dr, i1, count, p) when rep0 + dr < r.times ->
        c.rep <- rep0 + dr;
        c.i <- i1;
        d := !d + count;
        parts := p :: !parts
    | Some _ | None ->
        cut ~gpu runs c ~arena ~blocks;
        let runs' = slice runs ~j0 ~rep0 ~i0 ~j1:c.j ~rep1:c.rep ~i1:c.i in
        let p =
          match !parts with
          | q :: _ when alike q runs' -> q
          | _ ->
              let own = !d + c.n - Int.max !d zeroing in
              part ~n ~kept:(own <= kept_most) ~secs:c.secs runs'
        in
        d := !d + c.n;
        parts := p :: !parts;
        if r.times > 1 && c.j = j0 then
          Hashtbl.replace seen (j0, i0) (c.rep - rep0, c.i, c.n, p)
  done;
  List.rev !parts

let finish ?(most = max_int) b =
  let runs =
    match (b.launched, b.runs) with
    | [], [] -> invalid_arg "Plan.finish: no launch"
    | [], runs -> runs
    | l, runs -> { launches = Array.of_list (List.rev l); times = 1 } :: runs
  in
  let runs = Array.of_list (List.rev runs) in
  let slots = Array.of_list (List.rev b.named) in
  check_named slots runs;
  let tickets, zeroes =
    if b.tickets_slot < 0 || b.ticket_bytes <= Atomic.get tickets_bound then
      (b.ticket_bytes, [||])
    else begin
      slots.(b.tickets_slot) <- Fresh b.ticket_bytes;
      (0, Array.of_list (zeroing ~gpu:b.gpu b.tickets_slot b.ticket_bytes))
    end
  in
  let zeroing = Array.length zeroes in
  let runs =
    if zeroing = 0 then runs
    else if runs.(0).times = 1 then begin
      runs.(0) <-
        { launches = Array.append zeroes runs.(0).launches; times = 1 };
      runs
    end
    else Array.append [| { launches = zeroes; times = 1 } |] runs
  in
  let c = { j = 0; rep = 0; i = 0; n = 0; secs = 0.; a = 0; g = 0 } in
  cut ~gpu:b.gpu runs c ~arena:max_int ~blocks:max_int;
  let several = c.j < Array.length runs in
  let workspace =
    if
      b.workspace_slot < 0
      || ((not several) && b.peak <= Atomic.get workspace_bound)
    then b.peak
    else begin
      slots.(b.workspace_slot) <- Fresh b.peak;
      0
    end
  in
  let kept_most = Int.min most (Atomic.get kept_bound) in
  let n = Array.length slots in
  let parts =
    if not several then
      let ids = Array.init n Fun.id in
      [|
        {
          runs;
          binds = ids;
          local = ids;
          kept = dispatches runs - zeroing <= kept_most;
          commits = c.secs > commit_after;
        };
      |]
    else
      let first =
        part ~n
          ~kept:(c.n - zeroing <= kept_most)
          ~secs:c.secs
          (slice runs ~j0:0 ~rep0:0 ~i0:0 ~j1:c.j ~rep1:c.rep ~i1:c.i)
      in
      Array.of_list (later ~gpu:b.gpu runs c first ~n ~zeroing ~kept_most)
  in
  {
    runs;
    slots;
    workspace;
    tickets;
    parts;
    zeroing;
    tickets_slot = b.tickets_slot;
  }

let finish_some ?most b =
  match (b.launched, b.runs) with [], [] -> None | _ -> Some (finish ?most b)

(* A group's threads in launch [l]. *)
let launch_threads (l : launch) =
  let x, y, z = l.threads in
  x * y * z

let replay (c : t) =
  if Option.is_some (Domain.DLS.get trace) then begin
    let d = ref 0 in
    let ticket r = r.slot = c.tickets_slot in
    let replayed l =
      if !d >= c.zeroing then begin
        let tickets = c.tickets_slot >= 0 && Array.exists ticket l.refs in
        record
          {
            kernel = l.kernel;
            constants = l.constants;
            groups = l.groups;
            threads = launch_threads l;
            resident = l.resident;
            cost = l.cost;
            tickets;
            words = l.words;
          }
      end;
      incr d
    in
    Array.iter
      (fun r ->
        for _ = 1 to r.times do
          Array.iter replayed r.launches
        done)
      c.runs
  end

(* Submissions

   A key is the count of launches, then each one's kernel, count of constants
   and its constants, count of refs and its refs, each a word, the part's slot
   and 1 if written: of every dispatch, so that a part's key is its launches'
   whatever runs hold them. *)

let key (p : part) =
  let size n l = n + 3 + Array.length l.constants + (3 * Array.length l.refs) in
  let n =
    Array.fold_left
      (fun n r -> n + (r.times * Array.fold_left size 0 r.launches))
      1 p.runs
  in
  let k = Array.make n (dispatches p.runs) in
  let at = ref 1 in
  let put l =
    let m = Array.length l.constants in
    k.(!at) <- Kernels.index l.kernel;
    k.(!at + 1) <- m;
    Array.blit l.constants 0 k (!at + 2) m;
    at := !at + 2 + m;
    k.(!at) <- Array.length l.refs;
    at := !at + 1;
    Array.iter
      (fun r ->
        k.(!at) <- r.word;
        k.(!at + 1) <- p.local.(r.slot);
        k.(!at + 2) <- Bool.to_int r.write;
        at := !at + 3)
      l.refs
  in
  Array.iter
    (fun r ->
      for _ = 1 to r.times do
        Array.iter put r.launches
      done)
    p.runs;
  k

let rec same_refs local k at refs j =
  j = Array.length refs
  ||
  let r = refs.(j) in
  k.(at) = r.word
  && k.(at + 1) = local.(r.slot)
  && k.(at + 2) = Bool.to_int r.write
  && same_refs local k (at + 3) refs (j + 1)

let rec same_constants k at cs j =
  j = Array.length cs
  || (k.(at) = cs.(j) && same_constants k (at + 1) cs (j + 1))

(* Whether [p]'s launches from launch [i] of repetition [rep] of run [j] match
   [k] from [at]. *)
let rec same k at (p : part) j rep i =
  if j = Array.length p.runs then at = Array.length k
  else
    let r = p.runs.(j) in
    if i = Array.length r.launches then
      if rep + 1 = r.times then same k at p (j + 1) 0 0
      else same k at p j (rep + 1) 0
    else
      let l = r.launches.(i) in
      let c = Array.length l.constants and m = Array.length l.refs in
      let refs = at + 2 + c in
      refs + 1 + (3 * m) <= Array.length k
      && k.(at) = Kernels.index l.kernel
      && k.(at + 1) = c
      && same_constants k (at + 2) l.constants 0
      && k.(refs) = m
      && same_refs p.local k (refs + 1) l.refs 0
      && same k (refs + 1 + (3 * m)) p j rep (i + 1)

let matches k (p : part) =
  Array.length k > 0 && k.(0) = dispatches p.runs && same k 1 p 0 0 0

let label k constants =
  String.concat " "
    (Kernels.name k :: Array.to_list (Array.map string_of_int constants))

(* A run's launches are made once, and each of its repetitions takes them. *)
let parts fs (p : part) =
  let sub l =
    let refs =
      Array.map
        (fun r ->
          let slot = p.local.(r.slot) in
          if r.write then Sub.write slot ~at:(8 * r.word)
          else Sub.read slot ~at:(8 * r.word))
        l.refs
    in
    let label =
      if Array.length l.constants = 0 then None
      else Some (label l.kernel l.constants)
    in
    Sub.launch ~refs ?label (fs l) ~params:(8 * Kernels.words l.kernel)
  in
  expand p.runs sub

let launch_args l =
  {
    Sub.groups = l.groups;
    threads = l.threads;
    shared = l.shared;
    params = l.words;
  }

let args (p : part) = expand p.runs launch_args
