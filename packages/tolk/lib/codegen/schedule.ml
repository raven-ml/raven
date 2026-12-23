(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let rule = Pattern_matcher.rule
let ops = Op.Set.of_list
let var = Upat.var
let setting = Setting.value

(* Whether the end [k] closes a loop, whose trips a schedule runs. *)
let ends_loop k = List.exists is_loop_range (List.tl (src k))

(* Ordered tables: the keys in the order they were first added. *)
module Ordered = struct
  type 'a t = { tbl : 'a Tbl.t; mutable keys : Ops.t list }

  let create () = { tbl = Tbl.create 16; keys = [] }
  let find_opt t k = Tbl.find_opt t.tbl k

  let replace t k x =
    if not (Tbl.mem t.tbl k) then t.keys <- k :: t.keys;
    Tbl.replace t.tbl k x

  (* What [k] holds, or else [make i], which it then holds, [i] its position. *)
  let find_or_add t k make =
    match find_opt t k with
    | Some x -> x
    | None ->
        let x = make (Tbl.length t.tbl) in
        replace t k x;
        x

  let bindings t = List.rev_map (fun k -> (k, Tbl.find t.tbl k)) t.keys
end

(* Kernels *)

(* The walk of a kernel graph enters no kernel, and enters a loop's linear of
   calls, which copies it makes as each trip starts precede: a linear of a
   precompiled call is the call's body, which the walk skips. *)
let in_graph u = not (is_kernel_sink u)

(* A loop around a call: a range's end, or a back edge. *)
let is_loop k = op k = Op.End || op k = Op.Backedge

(* The calls a kernel runs: itself, or the calls a loop runs each trip, its call
   or a linear of calls. *)
let calls_of k =
  if not (is_loop k) then [ k ]
  else
    let b = nth k 0 in
    let calls = if op b = Op.Linear then src b else [ b ] in
    if List.exists (fun c -> op c <> Op.Call) calls then
      invalid_arg "a loop of a kernel loops over a call";
    calls

(* [k] running [calls] in place of its own. *)
let with_calls k calls =
  match calls with
  | [ c ] when not (is_loop k) -> c
  | [ c ] -> with_first k c
  | _ -> with_first k (v Op.Linear ~src:calls)

(* A scalar argument of a precompiled call is no state: a weak integer
   expression of the loops around the call, which its body's scalar parameter
   holds on each trip. *)
let scalar_argument k s =
  (match arg k with Call c -> c.precompile | _ -> false)
  && match addrspace s with Some Dtype.Alu -> true | _ -> false

(* The positions of the call [c]'s arguments that its body writes, or [None]
   where the body does not show them. *)
let written_positions c = written_params (body c)

(* States

   A buffer's state is the storage, or an after that writes it. A join is none:
   what reads it reads the state under it, and waits for what the join does. *)

(* Whether the parameter [p] is a view of the storage {!Ops.whole} names. *)
let is_view p = whole p != p

(* What the argument [s] names: a state, a join or a view of storage. *)
let rec unwrap_src s =
  match (op s, src s) with
  | (Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param), _ | _, [] -> s
  | _, x :: _ -> unwrap_src x

(* The state that the argument [s] reads. *)
let rec state_of s =
  let s = whole (unwrap_src s) in
  if is_join s then state_of (nth s 0) else s

(* [state_of s], which must be a state, and what the joins on the way to it wait
   for. *)
let value_state s =
  let rec go deps s =
    let s = whole (unwrap_src s) in
    if is_join s then go (List.rev_append (List.tl (src s)) deps) (nth s 0)
    else
      match op s with
      | Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param ->
          (s, List.rev deps)
      | o ->
          invalid_arg
            (Format.asprintf "a kernel's input is a buffer state, not %a" Op.pp
               o)
  in
  go [] s

(* The argument [d] reading [c] where it reads the state [s], which it reaches
   by the path {!state_of} follows. *)
let rec swap s c d =
  if d == s then c
  else if is_join d then with_first d (swap s c (nth d 0))
  else
    match (op d, src d) with
    | (Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param), _ | _, [] -> d
    | _, x :: _ -> with_first d (swap s c x)

(* Whether the call [c] reads the state [s] through an argument its body does
   not write while it writes [s] through another: as [memmove] does, it reads
   [s] as it was before the call. [None] where its body does not show its writes
   and it takes [s] twice: it has no such reading. *)
let reads_written c s =
  let holds (_, a) = (not (scalar_argument c a)) && fst (value_state a) == s in
  let args = List.mapi (fun i a -> (i, a)) (src_without_body c) in
  match List.filter holds args with
  | [] | [ _ ] -> Some false
  | taken ->
      let mixed written =
        let is_written (i, _) = List.mem i written in
        List.exists is_written taken && not (List.for_all is_written taken)
      in
      Option.map mixed (written_positions c)

(* [reads_written c s] for a call [c] that writes [s]. *)
let aliases c s =
  match reads_written c s with
  | Some b -> b
  | None ->
      invalid_arg
        (Format.asprintf
           "a call whose writes do not show takes %a twice: pass it distinct \
            storage"
           pp (buf_uop s))

(* Writes *)

(* An After over a state of a storage: the state it makes, the After itself, the
   kernels that write it, and the Afters it waits for. *)
type write = { made : t; kernels : t list; deps : t list }

let write_of made =
  let kernels, rest =
    List.partition (fun s -> op s = Op.Call || is_loop s) (List.tl (src made))
  in
  let deps, rest = List.partition (fun s -> op s = Op.After) rest in
  (match rest with
  | s :: _ ->
      invalid_arg
        (Format.asprintf
           "an after orders a call, a loop or an after, not %a, which would \
            never run"
           Op.pp (op s))
  | [] -> ());
  { made; kernels; deps }

let writes_of nodes =
  List.filter_map
    (fun u ->
      if op u = Op.After && not (is_join u) then Some (write_of u) else None)
    nodes

(* Copies before overwrites

   A kernel that reads a state and waits, through a value computed after it, for
   a kernel that overwrites it, runs neither before nor after the overwrite. It
   reads instead a copy of the state, which a kernel of its own makes before. *)

(* The kernel [reader] reads [state]: a write over it comes after. *)
type read = { reader : t; state : t }

let same_read a b = a.reader == b.reader && a.state == b.state

let add_read r reads =
  if List.exists (same_read r) reads then reads else r :: reads

let made = Atomic.make 0
let copies () = Atomic.get made

(* The next free slot of the graph's storage. *)
let next_slot sink =
  let slot u =
    match (op u, arg u) with
    | (Op.Alloc | Op.Buffer | Op.Extern | Op.Param), Param p -> p.slot
    | _ -> -1
  in
  let above n u = Int.max n (slot u + 1) in
  List.fold_left above 0 (toposort ~calls:Skip sink)

(* New storage of slot [slot], starting at [start], and the kernel that copies
   the state [s] into it. *)
let copy_call ~slot ~start:(align, phase) s =
  let buf = buf_uop s in
  (* Storage of no device, a body's parameter, is copied on the device its
     call's arguments are on, as call-local storage is made. *)
  let n = max_numel buf in
  let arg = param_arg ~slot ?device:(device buf) ~phase ~align (dtype buf) in
  let dst = v Op.Alloc ~src:[ size_src (Some n) ] ~arg:(Param arg) in
  let r = range ~axis_type:Weak (Int n) [ 0 ] in
  let into = Rangeify.storage_param dst 0
  and from = Rangeify.storage_param buf 1 in
  let body =
    sink ~kernel:(kernel_info ())
      [ end_ (store (index into [ r ]) (index from [ r ])) [ r ] ]
  in
  (dst, call body [ dst; s ])

(* Where a copy of [s] starts for the reader [c] at argument [i]: as [s]'s
   storage does, which the reader's kernel reads it at; or where new storage
   starts, for a parameter that [s], read off its start from storage [c] writes,
   can be given only through this copy. *)
let copy_start c i s =
  let start = storage_phase (buf_uop s) in
  match param_start (body c) i with
  | Some param when (not (fits_start ~param start)) && reads_storage_written c i
    ->
      allocated_start
  | _ -> start

(* The call [c] reading [copy ~start s] for the state [s] through each argument
   it does not write, and a copy of its own run through a view of [s], since the
   body names no run of a copy of the whole state. *)
let reread s copy c =
  let written = Option.value (written_positions c) ~default:[] in
  let read i a =
    let copied x = swap x (copy ~start:(copy_start c i x) x) a in
    let named = unwrap_src a in
    if List.mem i written then a
    else if is_view named && state_of named == s then copied named
    else if state_of a == s then copied s
    else a
  in
  replace c ~src:(body c :: List.mapi read (src_without_body c))

(* [sink] with the reader of each read of [reads], each with whether the reader
   writes over the state too, reading a copy of the state. A loop whose call
   writes the state through one argument and reads it through another copies as
   each trip starts, in the loop, and only what a call reads; any other kernel
   reads one copy, which a kernel of its own makes before it. *)
let copy_before_overwrites sink reads =
  let slot = ref (next_slot sink) in
  (* The copy of [s] from [start] in [copies], made on first use: a state has
     one per start its readers need. *)
  let copy copies ~start s =
    let is_it (s', start', _, _) = s' == s && start' = start in
    match List.find_opt is_it !copies with
    | Some (_, _, dst, call) -> (dst, call)
    | None ->
        let dst, call = copy_call ~slot:!slot ~start s in
        incr slot;
        Atomic.incr made;
        copies := (s, start, dst, call) :: !copies;
        (dst, call)
  in
  let once = ref [] in
  let copied_once ~start s =
    let dst, call = copy once ~start s in
    after dst [ call ]
  in
  let rebuilt = Ordered.create () in
  let rebuild ({ reader; state }, overwrites) =
    let k = Option.value (Ordered.find_opt rebuilt reader) ~default:reader in
    let calls = calls_of k in
    let reads_own_write c = reads_written c state = Some true in
    let calls =
      if is_loop k && overwrites && List.exists reads_own_write calls then begin
        let trip = ref [] in
        let copied_each_trip ~start s = fst (copy trip ~start s) in
        let calls = List.map (reread state copied_each_trip) calls in
        List.rev_map (fun (_, _, _, call) -> call) !trip @ calls
      end
      else List.map (reread state copied_once) calls
    in
    Ordered.replace rebuilt reader (with_calls k calls)
  in
  List.iter rebuild reads;
  (* A rebuilt kernel may read another, directly or through the copy of a state:
     each is replaced wherever it appears, in rebuilt kernels and copies too. *)
  substitute ~calls:Skip ~pass:Fixed_point sink (Ordered.bindings rebuilt)

(* Whether storage's start is known to be on a 16-byte boundary: the start a
   parameter is most often given, found without allocating. *)
let rec on_boundary a =
  match op a with
  | Op.After -> on_boundary (nth a 0)
  | Op.Param | Op.Buffer | Op.Alloc | Op.Extern ->
      let p = param_arg_of a in
      p.align >= 16 && p.phase = 0
  | _ -> false

(* The arguments of the call [c] that read storage it writes, off the start
   their parameter takes. No kernel can take the storage there, whether or not
   the orders form a cycle, and a copy where new storage starts can stand for
   it. *)
let off_start_arguments c =
  let refused i a =
    let start = storage_phase a in
    (not (fits_start ~param:allocated_start start))
    &&
    match param_start (body c) i with
    | Some param ->
        (not (fits_start ~param start)) && fits_start ~param allocated_start
    | None -> false
  in
  List.filteri
    (fun i a ->
      (not (on_boundary a || scalar_argument c a || is_bound_var a))
      && refused i a && reads_storage_written c i)
    (src_without_body c)

(* The reads that the calls of [nodes] make through such arguments, each with
   [true]: its reader writes over the state. *)
let off_start_reads writes nodes =
  let kernel_of c =
    let runs k = List.memq c (calls_of k) in
    List.find_map (fun w -> List.find_opt runs w.kernels) writes
  in
  let reads_of c =
    if op c <> Op.Call then []
    else
      match off_start_arguments c with
      | [] -> []
      | args -> (
          match kernel_of c with
          | None -> []
          | Some reader ->
              List.map (fun a -> { reader; state = state_of a }) args)
  in
  List.fold_right add_read (List.concat_map reads_of nodes) []
  |> List.map (fun r -> (r, true))

(* Relation

   The order of the kernels that their states ask for. A kernel that reads a
   state through one argument while writing over it through another reads it as
   it was: a cycle of one kernel, which a copy cuts as it does any other. *)

(* [next] runs after [first], which makes the read [read] if [next] writes over
   what it reads: a copy of the state then frees the two. *)
type edge = { first : t; next : t; read : read option }

type relation = {
  writes : write list;
  order : t list; (* The kernels, as the walk of the graph meets them. *)
  edges : edge list;
  over : t list Tbl.t; (* Of each state, the kernels of the write over it. *)
}

(* The arguments through which the kernel [k] reads states. A kernel alone in
   its writes runs after the state its write is over already, so that only a
   view it stores through, which names storage and no state, is left out. One
   that [shares] a write leaves out every argument it writes. *)
let read_arguments ~shares k =
  let reads c =
    let written = lazy (Option.value (written_positions c) ~default:[]) in
    let is_written i s =
      (shares || is_view (unwrap_src s)) && List.mem i (Lazy.force written)
    in
    List.filteri
      (fun i s -> not (scalar_argument c s || is_written i s))
      (src_without_body c)
  in
  List.concat_map reads (calls_of k)

(* Records that [kernels] write over [state]. Two writes over one state of a
   tensor graph are refused when it is sequenced ({!Prepare.sequence}); a kernel
   graph given to {!create_schedule} has its own. *)
let write_over over state kernels =
  (match Tbl.find_opt over state with
  | Some ks when not (List.equal ( == ) ks kernels) ->
      invalid_arg
        (Format.asprintf
           "two writes over one state of the storage in slot %d: list one over \
            the After of the other, or list both in one After"
           (param_arg_of (buf_uop state)).slot)
  | _ -> ());
  Tbl.replace over state kernels

let relation writes =
  let order = ref [] and edges = ref [] and reads = ref [] in
  let edge ?read first next = edges := { first; next; read } :: !edges in
  (* The kernels that write over each state, and those that write each. *)
  let over = Tbl.create 64 and writers = Tbl.create 8 in
  (* The states that a write marked disjoint is over. *)
  let disjoint = Tbl.create 8 in
  (* The storage that the writes met so far list each kernel over. *)
  let written = Tbl.create 16 in
  let sharing = Tbl.create 16 in
  List.iter
    (fun w ->
      if List.compare_length_with w.kernels 1 > 0 then
        List.iter (fun k -> Tbl.replace sharing k ()) w.kernels)
    writes;
  (* The kernels that a reader of [x] waits for: the last writers of its state,
     and what the joins on the way wait for. *)
  let waited = Tbl.create 16 in
  let rec waits x =
    match Tbl.find_opt waited x with
    | Some ks -> ks
    | None ->
        let state, deps = value_state x in
        let last =
          match Tbl.listed writers state with
          | [] when op state = Op.After -> waits (nth state 0)
          | ks -> ks
        in
        let ks = dedup_nodes (last @ List.concat_map waits deps) in
        Tbl.replace waited x ks;
        ks
  in
  let visit { made; kernels; deps } =
    let storage = storage_base made in
    let prev = fst (value_state (nth made 0)) in
    (* A kernel listed over an earlier state of the storage writes nothing
       here. *)
    let wrote k = List.memq storage (Tbl.listed written k) in
    let fresh = List.filter (fun k -> not (wrote k)) kernels in
    if fresh <> [] then begin
      write_over over prev fresh;
      Tbl.replace writers made fresh;
      if is_disjoint made then Tbl.replace disjoint prev ()
    end;
    List.iter
      (fun k ->
        let met = Tbl.mem written k in
        Tbl.push written k storage;
        let args =
          if met then [] else read_arguments ~shares:(Tbl.mem sharing k) k
        in
        if not met then order := k :: !order;
        List.iter
          (fun a -> reads := { reader = k; state = state_of a } :: !reads)
          args;
        (* Read after write, and write after write. *)
        let overwritten =
          if List.memq k fresh && op prev = Op.After then waits prev else []
        in
        List.concat_map waits args @ List.concat_map waits deps @ overwritten
        |> dedup_nodes
        |> List.iter (fun first -> if first != k then edge first k))
      kernels
  in
  List.iter visit writes;
  let write_after_read ({ reader; state } as read) =
    let ks = Tbl.listed over state in
    let overwrites = List.memq reader ks in
    if overwrites && List.exists (fun c -> aliases c state) (calls_of reader)
    then edge ~read reader reader;
    if not (overwrites && Tbl.mem disjoint state) then
      List.iter (fun next -> if next != reader then edge ~read reader next) ks
  in
  List.iter write_after_read (List.rev !reads);
  { writes; order = List.rev !order; edges = List.rev !edges; over }

let refuse_cycle () = invalid_arg "cycle detected in assign graph"

(* What copies of the states of [reads] cost beside the states [copied] already:
   the storage that cannot be copied, then the bytes. *)
let copy_cost copied reads =
  let add (fixed, bytes) s =
    let b = buf_uop s in
    match device b with
    | Some _ when not (on_disk b) ->
        (fixed, bytes + (max_numel b * element_size b))
    | _ -> (fixed + 1, bytes)
  in
  dedup_nodes (List.map (fun r -> r.state) reads)
  |> List.filter (fun s -> not (List.memq s copied))
  |> List.fold_left add (0, 0)

(* The cheapest to copy of [steps], each the reads that hold one kernel before
   another, the states of [cut] being copied already. *)
let cheapest cut steps =
  let cost = copy_cost (List.map (fun r -> r.state) cut) in
  let cheaper a b = if Stdlib.compare (cost b) (cost a) < 0 then b else a in
  match steps with
  | [] -> refuse_cycle ()
  | step :: steps -> List.fold_left cheaper step steps

(* The edges of the cycle that a walk back from the kernel [k] meets, by the
   first of the edges [into] holds into each kernel: those between, on a walk
   that meets a kernel twice. *)
let cycle into k =
  let met = Tbl.create 16 in
  let rec back path k =
    match Tbl.find_opt met k with
    | Some i -> List.filteri (fun j _ -> j >= i) (List.rev path)
    | None ->
        Tbl.replace met k (Tbl.length met);
        let e = List.hd (Tbl.listed into k) in
        back (e :: path) e.first
  in
  back [] k

(* The reads that alone hold the kernel [e.next] after [e.first], of the edges
   [into] holds. The two run in either order only once each is cut, and in none
   where an edge between them is no read. *)
let step into e =
  let between =
    List.filter (fun e' -> e'.first == e.first) (Tbl.listed into e.next)
  in
  let reads = List.filter_map (fun e -> e.read) between in
  if List.compare_lengths reads between = 0 then Some reads else None

(* The reads to copy so that the kernels of the relation run in some order: of
   each cycle, those of its cheapest step. *)
let cuts { order; edges; _ } =
  (* The edges that stand into each kernel, last first, and those out of it. An
     edge stands until the kernel before it runs or its read is cut, and a
     kernel runs once none stands into it. *)
  let into = Tbl.create 64 and out = Tbl.create 64 in
  List.iter
    (fun e ->
      Tbl.push into e.next e;
      Tbl.push out e.first e)
    edges;
  let waits k = not (List.is_empty (Tbl.listed into k)) in
  let rec run k = List.iter release (Tbl.listed out k)
  and release e =
    if waits e.next then begin
      let others = List.filter (( != ) e) (Tbl.listed into e.next) in
      Tbl.replace into e.next others;
      if List.is_empty others then run e.next
    end
  in
  let rec cut_cycles cut =
    match List.find_opt waits order with
    | None -> List.rev cut
    | Some k ->
        let reads = cheapest cut (List.filter_map (step into) (cycle into k)) in
        let is_cut r = List.exists (same_read r) reads in
        let frees e = Option.fold ~none:false ~some:is_cut e.read in
        List.iter release (List.filter frees edges);
        cut_cycles (List.fold_right add_read reads cut)
  in
  List.iter run (List.filter (Fun.negate waits) order);
  cut_cycles []

(* Ordering *)

(* A kernel as the schedule runs it: a call of its storage, in a loop where it
   runs in one. *)
let scheduled rk =
  (* A call's argument is the storage it reads, or a view of it that moves with
     the loops the call runs in, or a run of it ({!Shape.run_of_storage}). *)
  let rec argument s =
    if is_movement s && (Indexing.moves_with_loop s || run_of_storage s) then
      with_first s (argument (nth s 0))
    else buf_uop (unwrap_src s)
  in
  let call k =
    if op k <> Op.Call then invalid_arg "a scheduled kernel is a call";
    let passed s =
      if is_bound_var s then None
      else if scalar_argument k s then Some s
      else Some (argument s)
    in
    replace k ~src:(body k :: List.filter_map passed (src_without_body k))
  in
  let calls = List.map call (calls_of rk) in
  (* A loop around a call, or a linear of calls, stays, a back edge's condition
     read from the storage it names. *)
  match op rk with
  | Op.End when ends_loop rk -> with_calls rk calls
  | Op.Backedge ->
      let rk = with_calls rk calls in
      replace rk ~src:[ nth rk 0; nth rk 1; buf_uop (unwrap_src (nth rk 2)) ]
  | _ -> List.hd calls

(* [tagged writes] is [scheduled], with the call of each kernel of a write
   marked disjoint tagged with the write's number and each position at which the
   call writes the state's storage, directly or through a view of it. A kernel
   that is a loop of calls takes no tag: its calls then join a launch by their
   bytes alone. *)
let tagged writes =
  let marks = Tbl.create 16 in
  List.iteri
    (fun number w ->
      let mark = (number + 1, whole (storage_base w.made)) in
      List.iter (fun k -> Tbl.push marks k mark) w.kernels)
    (List.filter (fun w -> is_disjoint w.made) writes);
  fun rk ->
    let c = scheduled rk in
    match (op c, arg c, Tbl.listed marks rk) with
    | Op.Call, Call info, (_ :: _ as marks) ->
        let args = Array.of_list (src_without_body c) in
        let written = Option.value (written_positions c) ~default:[] in
        let tags (number, storage) =
          List.filter_map
            (fun i ->
              if whole (storage_base args.(i)) == storage then Some (number, i)
              else None)
            written
        in
        replace c ~arg:(Call { info with write = List.concat_map tags marks })
    | _ -> c

module Iset = Set.Make (Int)

(* The kernels of the relation in order, each the call [entry] makes of it, or
   [None] where they form a cycle. A kernel's number is its place in [order].

   Counting storage by the buffer, a kernel that writes one of eight pieces of a
   buffer through a view makes the buffer, and the seven others make nothing.

   A set makes what its kernels take that is not yet made, so it makes at least
   what the set of each kernel in it does. The sets that make no more than the
   next kernel are then found forward from the ready kernels: past a kernel
   whose set makes more, none fits.

   A pick looks at each ready kernel, then walks whole each set that fits:
   [O(k^2)] for [k] kernels, so [O(k^3)] for a schedule at worst, as where a
   long chain of small kernels waits behind large ones and never frees all it
   makes. *)
let storage_order ~makes ~frees ~entry { writes; order; edges; _ } =
  let entries = Array.of_list (List.map entry order) in
  let count = Array.length entries in
  let number = Tbl.create count in
  List.iteri (fun i k -> Tbl.replace number k i) order;
  (* The edges left into each kernel, and the kernels before and after it. *)
  let left = Array.make count 0 in
  let prevs = Array.make count [] and nexts = Array.make count [] in
  List.iter
    (fun e ->
      let i = Tbl.find number e.first and j = Tbl.find number e.next in
      left.(j) <- left.(j) + 1;
      prevs.(j) <- i :: prevs.(j);
      nexts.(i) <- j :: nexts.(i))
    edges;
  (* The buffers each entry takes that the order counts, each once: two views of
     one buffer are that buffer, and a view of a given parameter is given. *)
  let written = Tbl.create 16 in
  List.iter (fun w -> Tbl.replace written (whole (buf_uop w.made)) ()) writes;
  let given b = op b = Op.Extern || op b = Op.Param in
  (* Whether the schedule makes the buffer [b], and whether it frees it: its
     caller says so of a parameter. *)
  let told slots b =
    (not (given b)) || (op b = Op.Param && List.mem (param_arg_of b).slot slots)
  in
  let makes_it = told makes and frees_it = told frees in
  let is_counted b =
    (not (on_disk b))
    && if given b then makes_it b || frees_it b else Tbl.mem written b
  in
  let counted e =
    dedup_nodes (List.filter is_counted (List.map whole (Memory.taken e)))
  in
  let taken = Array.map counted entries in
  (* Those buffers and their devices by number. *)
  let buffers = dedup_nodes (List.concat (Array.to_list taken)) in
  let buffer_number = Tbl.create count in
  List.iteri (fun i b -> Tbl.replace buffer_number b i) buffers;
  let storage = Array.map (List.map (Tbl.find buffer_number)) taken in
  let buffers = Array.of_list buffers in
  let bytes = Array.map (fun b -> max_numel b * element_size b) buffers in
  let device_name b = Option.value (device b) ~default:"" in
  let devices =
    List.sort_uniq String.compare (List.map device_name (Array.to_list buffers))
  in
  let device_number b =
    Option.get (List.find_index (String.equal (device_name b)) devices)
  in
  let device_of = Array.map device_number buffers in
  (* The kernels left to take each buffer, the caller among them where it keeps
     it, and the buffers made so far. *)
  let takers = Array.map (fun b -> Bool.to_int (not (frees_it b))) buffers in
  Array.iter (List.iter (fun b -> takers.(b) <- takers.(b) + 1)) storage;
  let is_made = Array.map (Fun.negate makes_it) buffers in
  let has_run = Array.make count false in
  (* The last set walked: its kernels, what it makes and frees on each device,
     and how many of its kernels take each buffer. A mark holds for the walk
     whose number it is. *)
  let kernels = ref [] in
  let makes = Array.make (List.length devices) 0 in
  let frees = Array.make (List.length devices) 0 in
  let takes = Array.make (Array.length buffers) 0 in
  let walk = ref 0 in
  let met = Array.make count 0 in
  let met_buffer = Array.make (Array.length buffers) 0 in
  (* Walks the set of [k], the kernel with all it waits for, until it makes more
     than [most] on a device: whether it never does. *)
  let walk_set ~most k =
    incr walk;
    kernels := [];
    Array.fill makes 0 (Array.length makes) 0;
    Array.fill frees 0 (Array.length frees) 0;
    let take b =
      let d = device_of.(b) in
      if met_buffer.(b) <> !walk then begin
        met_buffer.(b) <- !walk;
        takes.(b) <- 0;
        if not is_made.(b) then makes.(d) <- makes.(d) + bytes.(b)
      end;
      takes.(b) <- takes.(b) + 1;
      (* Storage that only its maker takes is never freed. *)
      if takes.(b) = takers.(b) && (is_made.(b) || takers.(b) > 1) then
        frees.(d) <- frees.(d) + bytes.(b);
      makes.(d) <= most.(d)
    in
    let rec add k =
      has_run.(k)
      || met.(k) = !walk
      || begin
        met.(k) <- !walk;
        kernels := k :: !kernels;
        List.for_all take storage.(k) && List.for_all add prevs.(k)
      end
    in
    add k
  in
  let at_most (made : int) bound = made <= bound in
  (* The better of [best] and the set just walked, that of [k]: one that makes
     no more than it frees on each device, that makes the least, and of equals
     the lowest-numbered kernel's. *)
  let better best k =
    if not (Array.for_all2 at_most makes frees) then best
    else
      let total = Array.fold_left ( + ) 0 makes in
      match best with
      | Some (t, i, _) when t < total || (t = total && i < k) -> best
      | _ -> Some (total, k, !kernels)
  in
  let no_bound = Array.make (List.length devices) max_int in
  let ready_alone k best =
    match best with
    | Some (0, _, _) -> best
    | _ ->
        ignore (walk_set ~most:no_bound k);
        better best k
  in
  (* The best set that makes no more than [next] does. A set holds those of the
     kernels before its own, so a kernel is walked once theirs all fit. *)
  let before next ready =
    ignore (walk_set ~most:no_bound next);
    let most = Array.copy makes and waits = Array.copy left in
    let rec visit best k =
      if walk_set ~most k then List.fold_left reach (better best k) nexts.(k)
      else best
    and reach best j =
      waits.(j) <- waits.(j) - 1;
      if waits.(j) = 0 then visit best j else best
    in
    Iset.fold (fun k best -> visit best k) ready None
  in
  let pick ready =
    match Iset.fold ready_alone ready None with
    | Some (_, _, ks) -> ks
    | None -> (
        let next = Iset.min_elt ready in
        match before next ready with Some (_, _, ks) -> ks | None -> [ next ])
  in
  let release ready j =
    left.(j) <- left.(j) - 1;
    if left.(j) = 0 then Iset.add j ready else ready
  in
  let take b =
    is_made.(b) <- true;
    takers.(b) <- takers.(b) - 1
  in
  (* Runs the kernel [k]: its entry, a call of a body told which of the buffers
     it takes it makes, and which it frees. *)
  let take_storage k =
    let made = List.filter (fun b -> not is_made.(b)) storage.(k) in
    List.iter take storage.(k);
    let freed = List.filter (fun b -> takers.(b) = 0) storage.(k) in
    let e = entries.(k) in
    match arg e with
    | Call info when op (body e) = Op.Sink && not (is_kernel_sink (body e)) ->
        let holds bs a =
          match Tbl.find_opt buffer_number (whole (storage_base a)) with
          | Some b -> List.mem b bs
          | None -> false
        in
        let positions bs =
          let at i a = if holds bs a then Some i else None in
          List.filter_map Fun.id (List.mapi at (src_without_body e))
        in
        let makes = positions made and frees = positions freed in
        replace e ~arg:(Call { info with makes; frees })
    | _ -> e
  in
  (* Runs the kernels [set], each once it is ready, the lowest number first. *)
  let rec run_set set (ready, ran) =
    match Seq.find (fun k -> Iset.mem k set) (Iset.to_seq ready) with
    | None -> (ready, ran)
    | Some k ->
        has_run.(k) <- true;
        let e = take_storage k in
        let ready = List.fold_left release (Iset.remove k ready) nexts.(k) in
        run_set (Iset.remove k set) (ready, e :: ran)
  in
  let rec run (ready, ran) =
    if Iset.is_empty ready then List.rev ran
    else run (run_set (Iset.of_list (pick ready)) (ready, ran))
  in
  let is_ready k = left.(k) = 0 in
  let linear =
    run (Iset.of_list (List.filter is_ready (List.init count Fun.id)), [])
  in
  if List.compare_length_with linear count < 0 then None
  else Some (v Op.Linear ~src:linear)

(* [copies] is off for a graph whose cycles copies have cut. *)
let rec schedule ~makes ~frees ~copies sched_sink =
  let nodes = toposort ~calls:Skip ~gate:in_graph sched_sink in
  let writes = writes_of nodes in
  match if copies then off_start_reads writes nodes else [] with
  | _ :: _ as reads ->
      schedule ~makes ~frees ~copies (copy_before_overwrites sched_sink reads)
  | [] -> (
      let relation = relation writes in
      match storage_order ~makes ~frees ~entry:(tagged writes) relation with
      | Some linear -> linear
      | None when not copies -> refuse_cycle ()
      | None ->
          let cut r =
            (r, List.memq r.reader (Tbl.listed relation.over r.state))
          in
          let reads = List.map cut (cuts relation) in
          schedule ~makes ~frees ~copies:false
            (copy_before_overwrites sched_sink reads))

let create_schedule ?(makes = []) ?(frees = []) sched_sink =
  schedule ~makes ~frees ~copies:true sched_sink

(* Parameters and call-local storage *)

let slot_of u = (param_arg_of u).slot

(* The call-local storage [b] in a slot of its own, on its device or else the
   first that [args] are on. *)
let fresh_storage args b =
  let device =
    match List.find_map device (b :: args) with
    | Some d -> d
    | None ->
        invalid_arg
          "storage a schedule makes needs a device: give its Alloc one"
  in
  let p = param_arg_of b in
  replace b ~arg:(Param { p with slot = unique_num (); device = Some device })

(* The linear [linear] with [args] in the slots its kernels' calls read. *)
let with_arguments args linear =
  graph_rewrite ~calls:Skip ~pass:Once
    ~ctx:(Array.of_list (List.map Option.some args))
    linear (After_sources pm_resolve_params)

(* The linear [c] calls, on [c]'s arguments. Every call of a body makes storage
   of its own. *)
let resolve_linear_call c =
  let args = src_without_body c in
  let made =
    List.filter_map
      (fun b ->
        if op b = Op.Alloc then Some (b, fresh_storage args b) else None)
      (toposort ~calls:Skip (body c))
  in
  with_arguments args (substitute ~calls:Skip ~pass:Once (body c) made)

let pm_resolve_linear_call =
  Pattern_matcher.append
    (Pattern_matcher.v (fun () ->
         [
           rule
             (Upat.op Op.Call ~name:"c" ~allow_any_len:true
                ~src:[ Upat.op Op.Linear ])
             (fun m -> Some (resolve_linear_call (m "c")));
         ]))
    pm_flatten_linear

(* Scheduling calls *)

let schedule_cache : (string, t) Helpers.Memo.t = Helpers.Memo.create ()

(* Each range and each storage of [fn], with a placeholder numbered by its order
   in [fn]. A placeholder is no node that a schedule makes: ranges are numbered
   below [0], storage below every slot of [fn] and below [-1], the slot of a
   variable. *)
let in_order fn =
  let nodes = toposort ~calls:Enter fn in
  let slot u = match arg u with Param p -> p.slot | _ -> -1 in
  let lowest = List.fold_left (fun m u -> Int.min m (slot u)) (-1) nodes in
  let ranges = List.filter (fun u -> op u = Op.Range) nodes in
  let storage =
    List.filter
      (fun u -> (op u = Op.Buffer || op u = Op.Alloc) && slot u >= 0)
      nodes
  in
  let range k r =
    (r, replace r ~arg:(Range { axis_id = [ -1 - k ]; axis_type = axis_type r }))
  in
  let buffer k b =
    let p = param_arg_of b in
    (b, replace b ~arg:(Param { p with slot = lowest - 1 - k }))
  in
  List.mapi range ranges @ List.mapi buffer storage

type numbering = { key : string; place : t -> t; restore : t -> t }

(* The key of a schedule, which is all it is a function of: the body, by the key
   of its numbering; the parameters it makes and frees, which its order reads
   and the body does not show; the settings and variables that shape
   compilation; what each device's workgroups, threads and tensor cores hold,
   which decides the products that share no kernel, the values computed where
   they are read and where a loop of lanes keeps its carries; and this library's
   sources. *)
let schedule_key ~makes ~frees ~cores fn_key =
  let slots l = String.concat "," (List.map string_of_int l) in
  let core (tc : Tc.t) =
    Dtype.name tc.dtype_in ^ ">" ^ Dtype.name tc.dtype_out
  in
  let device (d, (c : Heuristic.cores)) =
    let stated = Option.fold ~none:"-" ~some:string_of_int in
    let workgroup =
      Printf.sprintf "threads=%d/%d shared=%d registers=%s private=%s fill=%d"
        c.local_threads c.simd_threads c.shared_bytes
        (stated c.thread_registers)
        (stated c.private_bytes) c.fill
    in
    String.concat " "
      ((d :: List.map core c.tensor)
      @ (if c.at_once then [ "at-once" ] else [])
      @ [ workgroup ])
  in
  String.concat "\n"
    ([ Source_digest.digest; fn_key; slots makes; slots frees ]
    @ List.map (fun (k, v) -> k ^ "=" ^ v) (Setting.shaping ())
    @ List.map device cores)

(* [fn] with its placeholders is keyed without being built, so that a hit builds
   no graph but what it reads. A placeholder keeps its node's sources, so where
   a placed node reaches another, such as a range whose bound reads a range,
   [key_with], which would place that one too, is not the key of the placed
   graph: it is built. *)
let numbered fn =
  let placed = in_order fn in
  let replaced pairs g = substitute ~calls:Enter ~pass:Once g pairs in
  let place = replaced placed in
  let restore = replaced (List.map (fun (u, p) -> (p, u)) placed) in
  let placeholder = Tbl.create 64 in
  List.iter (fun (u, p) -> Tbl.replace placeholder u (arg p)) placed;
  let reaches_placed (u, _) =
    List.exists
      (fun s -> s != u && Tbl.mem placeholder s)
      (toposort ~calls:Enter u)
  in
  let key =
    if List.exists reaches_placed placed then Ops.key (place fn)
    else key_with ~arg:(Tbl.find_opt placeholder) fn
  in
  { key; place; restore }

let bodies_made = Atomic.make 0
let schedules () = Atomic.get bodies_made

(* The schedule of the function [fn], which makes and frees the parameters
   [makes] and [frees], made anew. Its effects are sequenced before the check of
   its form, as at the top level, so that a mistake of its maker is refused as
   there. *)
let schedule_body ~cores ~makes ~frees fn =
  if setting Setting.spec <> 0 then begin
    ignore (Prepare.sequence fn);
    Spec.type_verify ~calls:Skip Spec.tensor fn
  end;
  let prepared = Prepare.prepare_rangeify ~cores fn in
  let graph = Rangeify.get_kernel_graph ~cores prepared in
  let linear = create_schedule ~makes ~frees graph in
  Atomic.incr bodies_made;
  linear

(* [call] with its body scheduled. *)
let lower_sink_to_linear ~cores call =
  let fn = body call in
  match (op fn, arg fn, arg call) with
  | Op.Sink, Kernel _, _ -> None
  | Op.Sink, _, Call { precompile = true; makes; frees; _ } ->
      let start = Rig_clock.now () in
      let numbering = numbered fn in
      let cache_key =
        Digest.BLAKE256.string (schedule_key ~makes ~frees ~cores numbering.key)
      in
      (* Whether neither memory nor disk had the schedule. *)
      let made = ref false in
      let make () =
        made := true;
        numbering.place (schedule_body ~cores ~makes ~frees fn)
      in
      let read_or_make () =
        if setting Setting.scache < 2 then make ()
        else fst (Graph.cached ~table:"schedule_cache" ~key:cache_key make)
      in
      let linear =
        if setting Setting.scache < 1 then read_or_make ()
        else Helpers.Memo.get schedule_cache cache_key read_or_make
      in
      let n = List.length (src linear) and debug = setting Setting.debug in
      if (debug >= 1 && n > 1) || debug >= 3 then
        Format.printf "scheduled %5d kernels in %8.2f ms | %s %s@." n
          (Float.of_int (Rig_clock.now () - start) *. 1e-6)
          (if !made then "CACHE MISS" else " cache hit")
          (String.sub (Digest.BLAKE256.to_hex cache_key) 0 8);
      Some (with_first call (numbering.restore linear))
  | _ -> None

(* A call is scheduled before its body's calls, whose storage it orders and
   tells them of. *)
let pm_schedule =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Call ~name:"call") (fun cores m ->
            lower_sink_to_linear ~cores (m "call"));
      ])

(* Copies *)

(* A kernel's parameters name no device: its call's arguments do. *)
let assert_all_same_devices call =
  match
    Helpers.dedup
      (module String)
      (List.filter_map device (src_without_body call))
  with
  | [] | [ _ ] -> ()
  | devices ->
      invalid_arg
        (Format.asprintf "all buffers must be on the same device: %a"
           (Format.pp_print_list
              ~pp_sep:(fun ppf () -> Format.fprintf ppf ", ")
              pp_device)
           devices)

(* A kernel whose arguments [dst] and [src] lie on two devices, or [dst] on a
   disk, is a copy. *)
let is_copy dst src =
  (not (Option.equal String.equal (device dst) (device src))) || on_disk dst

(* [dst[r + a] = src[r + b]] for every [r] of a range of constant size, or for
   one element, is a copy between runs of the arguments of [call], counted in
   elements of the kernel's parameters. *)
let copy_kernel_to_store call ?range dst src i j =
  let arg p = nth call (1 + slot_of p) in
  let size, start =
    match range with
    | None -> (Int 1, ssimplify)
    | Some r -> (ssimplify (nth r 0), fun i -> ssimplify Ops.O.(i - r))
  in
  match (size, start i, start j) with
  | Int n, Int a, Int b when is_copy (arg dst) (arg src) ->
      let run p start =
        shrink (bitcast (arg p) (dtype p)) [ Some (Int start, Int (start + n)) ]
      in
      let dst = run dst a and src = run src b in
      let param = Rangeify.storage_param in
      Some (replace call ~src:[ store (param dst 0) (param src 1); dst; src ])
  | _ -> None

let pm_copy_kernel =
  let element name at = Upat.index (Upat.op Op.Param ~name) [ var at ] in
  let copy = Upat.store (element "dst" "i") [ element "src" "j" ] in
  let copy_call body =
    Upat.op Op.Call ~name:"call" ~allow_any_len:true ~src:[ Upat.sink [ body ] ]
  in
  let to_store ?range m =
    copy_kernel_to_store (m "call") ?range (m "dst") (m "src") (m "i") (m "j")
  in
  Pattern_matcher.v (fun () ->
      [
        (* The range of a copy of one element is folded. *)
        rule (copy_call copy) to_store;
        rule
          (copy_call (Upat.end_ copy [ Upat.op Op.Range ~name:"r" ]))
          (fun m -> to_store ~range:(m "r") m);
      ])

(* A kernel between devices or onto a disk is a copy when its simplified body is
   one; any other kernel goes to codegen as it is. *)
let simplify_copy_kernel call ast dst src =
  if is_virtual dst || is_virtual src || not (is_copy dst src) then None
  else
    let sink =
      graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:(Tbl.create 8) ast
        (After_sources
           (Pattern_matcher.concat
              [
                with_ctx Symbolic.sym;
                with_ctx Prepare.pm_mops;
                with_ctx Simplify.pm_flatten_range;
                Simplify.pm_simplify_ranges;
              ]))
    in
    Pattern_matcher.rewrite pm_copy_kernel () (with_first call sink)

let pm_copy_from_store =
  Pattern_matcher.concat
    [
      Pattern_matcher.v (fun () ->
          [
            rule
              (Upat.op Op.Call ~name:"call"
                 ~src:[ Upat.op Op.Sink ~name:"ast"; var "dst"; var "src" ])
              (fun m ->
                simplify_copy_kernel (m "call") (m "ast") (m "dst") (m "src"));
          ]);
      pm_copy_kernel;
      Pattern_matcher.v (fun () ->
          [
            (* Any other kernel stays on one device. *)
            rule
              (Upat.op Op.Call ~name:"call" ~allow_any_len:true
                 ~src:[ Upat.op Op.Sink ])
              (fun m ->
                assert_all_same_devices (m "call");
                None);
          ]);
    ]

(* Exports *)

type exporting = {
  externs : t Ordered.t; (* The extern of each node, for the whole function. *)
  allocs : t Ordered.t; (* The storage of one body. *)
  bodies : (int * (t list * t)) list Tbl.t;
      (* Of each body, by the number of arguments its calls pass: what it reads
         from around it, and the body that takes that as arguments. *)
  rules : exporting rules; (* [pm_export]. *)
}

let to_extern ctx x = Ordered.find_or_add ctx.externs x (as_extern x)

(* A negative slot is its scope's already. *)
let canonicalize_alloc ctx b =
  let p = param_arg_of b in
  let numbered i = replace b ~arg:(Param { p with slot = -1 - i }) in
  if p.slot < 0 then None else Some (Ordered.find_or_add ctx.allocs b numbered)

let export_graph ctx g = graph_rewrite ~calls:Skip ~pass:Once ~ctx g ctx.rules

(* A body is a scope of its own for the storage it makes, and reads nothing from
   around it: the externs and free variables it names are arguments, each in a
   slot past the call's own, so that bodies that differ in those alone are
   one. *)
let export_body ctx fn count =
  let fn = export_graph { ctx with allocs = Ordered.create () } fn in
  let is_free u =
    op u = Op.Extern || (is_variable u && (param_arg_of u).slot = -1)
  in
  let free = List.filter is_free (toposort ~calls:Skip fn) in
  let params = List.mapi (fun i u -> (u, param_like u (count + i))) free in
  (free, substitute ~calls:Skip ~pass:Once fn params)

(* The body of the call [c], exported, with what it reads from around it, or
   [None] for a body that is code already, which takes its arguments as it
   is. *)
let exported_body ctx c =
  let fn = body c and count = List.length (src_without_body c) in
  if op fn = Op.Program || op fn = Op.Native then None
  else
    match List.assoc_opt count (Tbl.listed ctx.bodies fn) with
    | Some _ as exported -> exported
    | None ->
        let exported = export_body ctx fn count in
        Tbl.push ctx.bodies fn (count, exported);
        Some exported

(* One pass: externs are numbered in the order the pass meets them, a call's
   body before its arguments, and no node is made again for what replaces it. *)
let pm_export =
  let gradient = ops Op.[ Detach; Contiguous_backward ] in
  let before =
    Pattern_matcher.v (fun () ->
        [
          rule_ctx
            (Upat.v ~op:(ops Op.[ Buffer; Param ]) ~name:"x" ())
            (fun ctx m ->
              let x = m "x" in
              let runtime_state =
                is_bound_var x
                || (op x = Op.Buffer && addrspace x = Some Dtype.Global)
              in
              if runtime_state then Some (to_extern ctx x) else None);
          rule_ctx (Upat.op Op.Call ~name:"c") (fun ctx m ->
              ignore (exported_body ctx (m "c"));
              None);
          (* Checked while the storage a step names is no argument yet. *)
          rule (Upat.op Op.End ~name:"e" ~allow_any_len:true) (fun m ->
              if Prepare.loop_of_lanes (m "e") then
                Prepare.check_lane_writes (m "e");
              None);
        ])
  in
  let after =
    Pattern_matcher.v (fun () ->
        [
          rule_ctx (Upat.op Op.Alloc ~name:"b") (fun ctx m ->
              canonicalize_alloc ctx (m "b"));
          rule_ctx (Upat.op Op.Call ~name:"c") (fun ctx m ->
              let c = m "c" in
              let pass (free, fn) =
                replace c ~src:((fn :: src_without_body c) @ free)
              in
              Option.map pass (exported_body ctx c));
          (* What marks a value for its gradient alone. *)
          rule (Upat.v ~op:gradient ~name:"x" ()) (fun m ->
              Some (nth (m "x") 0));
        ])
  in
  Around_sources { before; after }

let export big_sink =
  let ctx =
    {
      externs = Ordered.create ();
      allocs = Ordered.create ();
      bodies = Tbl.create 8;
      rules = pm_export;
    }
  in
  let fn = export_graph ctx big_sink in
  (fn, Array.of_list (List.map fst (Ordered.bindings ctx.externs)))

let bind_externs externs linear =
  let bound u =
    if op u = Op.Extern then Some (u, externs.(slot_of u)) else None
  in
  substitute ~calls:Skip ~pass:Once linear
    (List.filter_map bound (toposort ~calls:Skip linear))

let bindings externs =
  let bound =
    List.map
      (fun x ->
        let v, value = unbind x in
        (expr v, Dtype.Value.to_int value))
      (List.filter is_bound_var (Array.to_list externs))
  in
  let by_name = List.sort_uniq Stdlib.compare bound in
  let other_value (name, value) (name', value') =
    String.equal name name' && value <> value'
  in
  List.filter (fun b -> not (List.exists (other_value b) by_name)) by_name

(* Views of storage

   A run of storage that a copy or a stage reads, or a store stores into, is a
   buffer of its own to a kernel, which then does not depend on where the run
   starts: the schedule's own function takes it as a parameter, and the call of
   the function passes the view. *)

type views = {
  written : unit Tbl.t; (* The storage the function's stores write. *)
  seen : t Tbl.t;
      (* Each view of storage or of a state found, and the run of storage it
         stands for: itself where it names the storage. *)
  passed : t Ordered.t; (* The parameter of each view passed. *)
}

(* The parameter for the view [v], the run [run] of storage: a slot of its own,
   and a second source naming the storage ({!Ops.whole}), so that every use
   names one storage whichever view it goes through. Runs of two states are two
   parameters, though one run of the storage: the stores into them stay two. *)
let view_param ctx v ~run =
  let passed i =
    let p = param_like run i in
    replace p ~src:(src p @ [ storage_base run ])
  in
  Ordered.find_or_add ctx.passed v passed

(* Storage that a call can pass a view of. *)
let is_buffer u = op u = Op.Buffer || op u = Op.Extern || op u = Op.Alloc

(* The run of a buffer the movements and bitcasts [src] select, as [c] takes it:
   the buffer and the run's first element. *)
let run_of c src =
  if not (all_known (shape c)) then None
  else
    (* A store's run may start at bound variables, which its call knows: its
       kernel then knows the start modulo what they move it by. *)
    let at = function Int _ -> true | Sym _ -> op c = Op.Store in
    match Prepare.contiguous_view src with
    | Some (buf, offset) when is_buffer buf && at offset -> Some (buf, offset)
    | _ -> None

(* The run [(buf, offset)] that [src] selects as a shrink of [x], the buffer or
   a state of it. *)
let shrunk x src (buf, offset) =
  let n = max_numel src * element_size src / element_size buf in
  bitcast (shrink x [ Some (offset, Sint.(offset + Int n)) ]) (dtype src)

(* What the movements and bitcasts [a] read: storage or a state of it. *)
let rec named a =
  let b = base a in
  if op b = Op.Bitcast then named (nth b 0) else b

(* [a], movements and bitcasts of storage or of states of it, with the states
   gone: the same elements, named by the storage alone. *)
let rec without_states a =
  if op a = Op.After then without_states (nth a 0)
  else if is_movement a || op a = Op.Bitcast then
    with_first a (without_states (nth a 0))
  else a

(* Movements and bitcasts of a buffer are a view of it when they select a
   contiguous range of its elements: [c] of the view in place of [src], the view
   and the run of storage it stands for. [written] tells the storage the
   function writes. *)
let view_of ~written c src =
  (* A store stores into its storage as the store runs, whichever state its
     destination names: the states order the store, not its elements. *)
  let state = named src in
  let src = if op c = Op.Store then without_states src else src in
  let buf = named src in
  (* A store's value that reads its buffer keeps the buffer's identity, by which
     the kernel split stages it before the store. Its kernel reads other storage
     at a stored state, an after, which ends the walk: each store walks its own
     kernel's values, and a chain of outputs, each reading the last, costs its
     length. *)
  let reads_target () =
    let walked u = op u <> Op.After || storage_base u == buf in
    op c = Op.Store && reaches ~gate:walked ~calls:Skip (nth c 1) buf
  in
  (* A copy or a stage of a buffer the call writes reads the state it was taken
     of, which a view, read when its reader runs, would not hold. *)
  let overwritten () = op c <> Op.Store && written buf in
  (* A store's view is a run of the state its destination names: stores of one
     value into one run over two states stay two stores, which the run of the
     storage alone would make one node. Its parameter stands for the run of the
     storage. A state of another shape than its storage's has no run. *)
  let over =
    if op c <> Op.Store || op state <> Op.After then Some buf
    else if List.length (shape state) = 1 && max_numel state = max_numel buf
    then Some state
    else None
  in
  if (not (is_buffer buf)) || reads_target () || overwritten () then None
  else
    match (over, run_of c src) with
    | None, _ | _, None -> None
    | Some over, Some found ->
        let view = shrunk over src found in
        let run = shrunk (fst found) src found in
        let shaped = reshape view (shape c) in
        let c =
          if op c = Op.Copy || op c = Op.Store then with_first c shaped
          else shaped
        in
        Some (c, view, run)

let contiguous_mops_to_view c src =
  Option.map (fun (c, _, _) -> c) (view_of ~written:(Fun.const false) c src)

let pm_contiguous_views =
  let run =
    Upat.v
      ~op:(Op.Set.union Op.Set.movement (ops [ Op.Bitcast ]))
      ~name:"src" ()
  in
  let to_view ctx m =
    Option.map
      (fun (c, view, run) ->
        Tbl.replace ctx.seen view run;
        c)
      (view_of ~written:(Tbl.mem ctx.written) (m "c") (m "src"))
  in
  Pattern_matcher.v (fun () ->
      [
        (* A copy or a stage of a run of a buffer reads a view of it. *)
        rule_ctx
          (Upat.v
             ~op:(ops Op.[ Copy; Stage ])
             ~name:"c" ~allow_any_len:true ~src:[ run ] ())
          to_view;
        (* A store into one stores into a view: stores of one shape into runs of
           one buffer at other offsets are then one program. *)
        rule_ctx
          (Upat.op Op.Store ~name:"c" ~allow_any_len:true
             ~src:[ run; Upat.wild ])
          to_view;
      ])

let pm_view_params =
  Pattern_matcher.v (fun () ->
      [
        (* The views of storage found above become parameters, wherever they are
           read. *)
        rule_ctx
          (Upat.v ~op:(ops Op.[ Shrink; Bitcast ]) ~name:"b" ())
          (fun ctx m ->
            let b = m "b" in
            match Tbl.find_opt ctx.seen b with
            | Some run when run == b -> Some (view_param ctx b ~run)
            | _ -> None);
        (* A view of a state becomes one where a store stores into it alone: a
           read of the same run reads the state. *)
        rule_ctx (Upat.op Op.Store ~name:"c" ~allow_any_len:true) (fun ctx m ->
            let c = m "c" in
            let d = nth c 0 in
            let v = if op d = Op.Reshape then nth d 0 else d in
            let into run =
              let p = view_param ctx v ~run in
              with_first c (if d == v then p else with_first d p)
            in
            Option.map into (Tbl.find_opt ctx.seen v));
      ])

(* The call of the exported function [fn], its effects sequenced, that passes
   the views of storage its stores and copies go through. *)
let own_call fn =
  let fn = Prepare.sequence fn in
  if setting Setting.spec <> 0 then Spec.type_verify ~calls:Skip Spec.tensor fn;
  let ctx =
    { written = Tbl.create 8; seen = Tbl.create 8; passed = Ordered.create () }
  in
  let states g =
    List.filter (fun u -> op u = Op.After) (toposort ~calls:Skip g)
  in
  (* What the effects write is known before any view is made. *)
  List.iter (fun u -> Tbl.replace ctx.written (storage_base u) ()) (states fn);
  let rewritten rules g =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx g rules
  in
  let viewed =
    rewritten (After_sources pm_contiguous_views) (Prepare.trip_reads fn)
  in
  (* An effect runs whatever names its state, and though nothing reads it. *)
  let fn = rewritten (Before_sources pm_view_params) (sink (states viewed)) in
  let run (v, _) = Tbl.find ctx.seen v in
  call ~precompile:true fn (List.map run (Ordered.bindings ctx.passed))

(* Schedules *)

let storage_externs g =
  List.filter
    (fun u -> op u = Op.Extern && addrspace u = Some Dtype.Global)
    (toposort ~calls:Skip g)

let create_linear ?(plan = true) ~cores fn =
  let own =
    graph_rewrite ~calls:Enter ~pass:Fixed_point ~ctx:cores (own_call fn)
      (Before_sources pm_schedule)
  in
  (* The views the call passes may be of storage its body makes: they are bound
     first, so that the storage is renamed in them too. *)
  let own =
    replace own ~src:[ with_arguments (src_without_body own) (body own) ]
  in
  let rewritten pm linear =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() linear
      (After_sources pm)
  in
  (* Linear calls are resolved at any depth; the storage they make stays unbound
     until a program is linked. *)
  let linear =
    rewritten pm_resolve_linear_call own
    |> rewritten pm_copy_from_store
    |> Launches.group ~held:(storage_externs fn)
  in
  if plan then Memory.memory_plan_rewrite linear else linear
