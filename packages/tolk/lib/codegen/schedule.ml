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

(* Linearizing *)

(* Whether the parameter [p] is a view of the storage {!Ops.whole} names. *)
let is_view p = whole p != p

(* The data source a kernel reads: a kernel's output or a buffer. *)
let rec unwrap_src s =
  match (op s, src s) with
  | (Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param), _ | _, [] -> s
  | _, x :: _ -> unwrap_src x

(* The state [s] reads, as {!value_state} gives it without the joins'
   dependencies. *)
let rec state_of s =
  let s = whole (unwrap_src s) in
  if is_join s then state_of (nth s 0) else s

(* A buffer's state is an after or the storage. A join is none: read through
   joins, a source reads the state under them, with the joins' dependencies,
   which its reader waits for. *)
let value_state s =
  let rec go deps s =
    let s = whole (unwrap_src s) in
    if is_join s then go (List.rev_append (List.tl (src s)) deps) (nth s 0)
    else
      match op s with
      | Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param -> (s, List.rev deps)
      | o ->
          invalid_arg
            (Format.asprintf "a kernel's input is a buffer state, not %a" Op.pp
               o)
  in
  go [] s

(* A scalar argument of a precompiled call is no state: a weak integer
   expression of the loops around the call, which its body's scalar parameter
   holds on each trip. *)
let scalar_argument k s =
  (match arg k with Call c -> c.precompile | _ -> false)
  && match addrspace s with Some Dtype.Alu -> true | _ -> false

(* The walk of a kernel graph enters no kernel, and enters a loop's linear of
   calls, which copies it makes as each trip starts precede: a linear of a
   precompiled call is the call's body, which the walk skips. *)
let in_graph u =
  match (op u, arg u) with Op.Sink, Kernel _ -> false | _ -> true

(* A loop around a call: a range's end, or a back edge. *)
let is_loop k = op k = Op.End || op k = Op.Backedge

let split_after after =
  let effects = List.tl (src after) in
  let kernels, rest =
    List.partition (fun s -> op s = Op.Call || is_loop s) effects
  in
  let deps, rest = List.partition (fun s -> op s = Op.After) rest in
  (match List.find_opt (fun s -> op s <> Op.Store) rest with
  | Some s ->
      invalid_arg
        (Format.asprintf
           "an after orders a call, a loop, a store or an after, not %a" Op.pp
           (op s))
  | None -> ());
  (kernels, deps)

(* The calls a kernel runs: itself, or the calls a loop runs each trip, its
   call or a linear of calls. *)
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
  if not (is_loop k) then List.hd calls
  else
    let b = match calls with [ c ] -> c | cs -> v Op.Linear ~src:cs in
    replace k ~src:(b :: List.tl (src k))

(* The positions of the call [c]'s arguments its body writes, or [None] where
   the body does not show them ({!Shape.written_params}). *)
let written_positions c = Shape.written_params (body c)

(* The positions of [c]'s arguments that hold the state [s]. *)
let positions c s =
  List.concat
    (List.mapi
       (fun i a ->
         if (not (scalar_argument c a)) && fst (value_state a) == s then [ i ]
         else [])
       (List.tl (src c)))

(* Whether the call [c] reads the state [s] through an argument its body does
   not write while it writes [s] through another: as [memmove] does, it reads
   [s] as it was before the call. [None] where its body does not show its
   writes and it takes [s] twice: it has no such reading. *)
let reads_written c s =
  match positions c s with
  | [] | [ _ ] -> Some false
  | at ->
      Option.map
        (fun w ->
          List.exists (fun i -> List.mem i w) at
          && List.exists (fun i -> not (List.mem i w)) at)
        (written_positions c)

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

(* Copies before overwrites

   A kernel that reads a state and waits, through a value computed after it, for
   a kernel that overwrites it, as [b + (a * 3)] does where [b] read [a] before
   [a] was assigned, runs neither before nor after the overwrite. It reads
   instead a copy of the state into storage of its own, which a kernel makes
   before the overwrite. *)

(* The copies made, for tests. *)
let made = Atomic.make 0
let copies () = Atomic.get made

(* The bodies scheduled anew, for tests. *)
let bodies_made = Atomic.make 0
let schedules () = Atomic.get bodies_made

(* The next free slot of the graph's storage. *)
let next_slot sink =
  let slot u =
    match (op u, arg u) with
    | (Op.Alloc | Op.Buffer | Op.Extern | Op.Param), Param p -> p.slot
    | _ -> -1
  in
  let slots = List.map slot (toposort ~calls:Skip sink) in
  1 + List.fold_left max (-1) slots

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
  (* The kernel's parameters name no device: its call's arguments do. *)
  let param u slot =
    let align, phase = Shape.storage_phase u in
    Shape.param ?shape:(shape_opt u) ~phase ~align slot (dtype u)
  in
  let into = param dst 0 and from = param buf 1 in
  let body =
    sink ~kernel:(kernel_info ())
      [ end_ (store (index into [ r ]) (index from [ r ])) [ r ] ]
  in
  (dst, call body [ dst; s ])

(* Where a copy of [s] starts for the reader [c] at argument [i]: as [s]'s
   storage does, which the reader's kernel reads it at; or where new storage
   starts, for a parameter that [s], read off its start from storage [c]
   writes, can be given only through this copy. *)
let copy_start c i s =
  let start = Shape.storage_phase (buf_uop s) in
  match Shape.param_start (body c) i with
  | Some param
    when (not (Shape.fits_start ~param start))
         && Shape.reads_storage_written c i ->
      Shape.allocated_start
  | _ -> start

(* [d], a source of a kernel, reading [c] where it reads the state [s]: its
   path to the state is the one {!value_state} follows. *)
let rec swap s c d =
  if d == s then c
  else if is_join d then replace d ~src:(swap s c (nth d 0) :: List.tl (src d))
  else
    match (op d, src d) with
    | (Op.After | Op.Buffer | Op.Alloc | Op.Extern | Op.Param), _ | _, [] -> d
    | _, x :: rest -> replace d ~src:(swap s c x :: rest)

(* [sink] with each kernel of [hazards], each a kernel, a state it reads and
   whether the kernel writes over that state, reading a copy through the
   arguments its calls do not write: of the state, or of its own run where it
   reads through a view. A loop whose call writes the state through one
   argument and reads it through another copies as each trip starts, in the
   loop; any other kernel reads one copy, which a kernel of its own makes
   before it. *)
let copy_before_overwrites sink hazards =
  let slot = ref (next_slot sink) and copies = ref [] in
  let fresh ~start s =
    let c = copy_call ~slot:!slot ~start s in
    incr slot;
    Atomic.incr made;
    c
  in
  (* Copies made so far, a state having one per start its readers need. *)
  let find found s start =
    List.find_map
      (fun (s', start', x) -> if s' == s && start' = start then Some x else None)
      found
  in
  let copy ~start s =
    match find !copies s start with
    | Some c -> c
    | None ->
        let dst, c = fresh ~start s in
        let c = after dst [ c ] in
        copies := (s, start, c) :: !copies;
        c
  in
  (* [c] reading [state ()] for the state [s], and a view of it reading
     [run] of the view: the body names no run of a copy of the whole state. *)
  let reread s state run c =
    let w = Option.value (written_positions c) ~default:[] in
    let read i a =
      let r = unwrap_src a in
      if is_view r && state_of r == s then
        swap r (run ~start:(copy_start c i r) r) a
      else if state_of a == s then swap s (state ~start:(copy_start c i s)) a
      else a
    in
    replace c
      ~src:
        (body c
        :: List.mapi (fun i a -> if List.mem i w then a else read i a)
             (List.tl (src c)))
  in
  let rebuilt =
    List.fold_left
      (fun acc (k, s, overwrites) ->
        let k' = Option.value (List.assq_opt k acc) ~default:k in
        let calls = calls_of k' in
        let calls =
          if
            is_loop k'
            && overwrites
            && List.exists (fun c -> reads_written c s = Some true) calls
          then
            (* Each is copied once a trip, and only if a call reads it. *)
            let trip = ref [] in
            let per_trip ~start u =
              match find !trip u start with
              | Some (d, _) -> d
              | None ->
                  let d, c = fresh ~start u in
                  trip := (u, start, (d, c)) :: !trip;
                  d
            in
            let state ~start = per_trip ~start s in
            let calls = List.map (reread s state per_trip) calls in
            List.rev_map (fun (_, _, (_, c)) -> c) !trip @ calls
          else
            let state ~start = copy ~start s in
            List.map (reread s state copy) calls
        in
        (k, with_calls k' calls) :: List.remove_assq k acc)
      [] hazards
  in
  (* A rebuilt kernel may read another, directly or through the copy of a
     state: each is replaced wherever it appears, in rebuilt kernels and
     copies too. *)
  substitute ~calls:Skip ~pass:Fixed_point sink rebuilt

(* A kernel as the schedule runs it: a call of its storage, in a loop where it
   runs in one. *)
let scheduled rk =
  (* A call's argument is the storage it reads, or a view of it that moves with
     the loops the call runs in, or a run of it ({!Shape.run_of_storage}). *)
  let rec argument s =
    if
      Op.Set.mem (op s) Op.Set.movement
      && (Indexing.moves_with_loop s || Shape.run_of_storage s)
    then replace s ~src:(argument (nth s 0) :: List.tl (src s))
    else buf_uop (unwrap_src s)
  in
  let call k =
    if op k <> Op.Call then invalid_arg "a scheduled kernel is a call";
    let args =
      List.filter_map
        (fun s ->
          if is_bound_var s then None
          else if scalar_argument k s then Some s
          else Some (argument s))
        (List.tl (src k))
    in
    replace k ~src:(body k :: args)
  in
  let calls = List.map call (calls_of rk) in
  (* A loop around a call, or a linear of calls, stays, a back edge's
     condition read from the storage it names. *)
  match op rk with
  | Op.End when List.exists is_loop_range (List.tl (src rk)) ->
      with_calls rk calls
  | Op.Backedge ->
      let rk = with_calls rk calls in
      replace rk ~src:[ nth rk 0; nth rk 1; buf_uop (unwrap_src (nth rk 2)) ]
  | _ -> List.hd calls

module Iset = Set.Make (Int)

type scope = Own | Loop_body | Call_body

(* Raised by the orders where the kernels form a cycle. *)
exception Cycle

(* The kernels in an order of the graph [children], [in_degree] counting the
   kernels each waits for and numbering them in the order the walk of the sink
   meets them, the toposort that numbers a kernel after the kernels whose
   storage it reads.

   Storage is counted by the buffer, bytes unrounded: the first kernel that
   takes a buffer a kernel writes ([written]) makes all of it and the last frees
   it, through whichever views ({!Memory.taken}, {!Ops.whole}). A kernel that
   writes one of eight pieces of a buffer through a view makes the buffer, and
   the seven others make nothing. Other storage lives throughout: storage that
   kernels only read, and the parameters the graph is given, as [scope] says,
   whichever kernels write them. No kernel makes or frees it.

   Of the ready kernels, where the graph is the schedule's own ([Own]), the
   first by number that makes no storage runs: it holds nothing new, and the
   storage it reads last is freed. Else the first that frees storage and makes
   none; else the first that frees storage and on no device makes more than it
   frees; else the first by number. So where the walk reaches a value's readers
   right after it, the value is made just before them, a closing that slices a
   partial for each device sums each slice before it makes the next, and the
   last reader of a gathered value runs before the kernels that make more.

   A body keeps the first rule off: a parameter it writes may be a result its
   caller holds for the whole call or a temporary of one trip, which the body
   cannot tell apart. A pick walks the ready kernels: [O(k²)] for [k] kernels at
   worst. *)
let storage_order ~scope ~entry ~written ~children in_degree =
  let kernels = Array.of_list (List.map fst (Ordered.bindings in_degree)) in
  let count = Array.length kernels in
  let number = Tbl.create count in
  Array.iteri (fun i k -> Tbl.replace number k i) kernels;
  let entries = Array.map entry kernels in
  let top, given =
    match (scope : scope) with
    | Own -> (true, fun b -> op b = Op.Extern)
    | Loop_body -> (false, fun b -> op b = Op.Param)
    | Call_body -> (false, fun _ -> false)
  in
  let made_here b = Tbl.mem written b && (not (on_disk b)) && not (given b) in
  (* The buffers an entry takes that the order counts, each once: two views of
     one buffer are that buffer, and a view of a given parameter is given. *)
  let counted e =
    let add acc b =
      let b = whole b in
      if made_here b && not (List.memq b acc) then b :: acc else acc
    in
    List.fold_left add [] (Memory.taken e)
  in
  let storage = Array.map counted entries in
  (* The kernels left to take each storage, and the storage made so far. *)
  let users = Tbl.create count and made = Tbl.create count in
  Array.iter
    (List.iter (fun b ->
         Tbl.replace users b (1 + Option.value (Tbl.find_opt users b) ~default:0)))
    storage;
  let bytes b = max_numel b * element_size b in
  let net = Hashtbl.create 4 in
  (* Whether kernel [i] frees storage and, where [~makes] is false, makes
     none, else makes on no device more than it frees. *)
  let frees ~makes i =
    Hashtbl.reset net;
    let add b n =
      let d = Option.value (device b) ~default:"" in
      Hashtbl.replace net d (n + Option.value (Hashtbl.find_opt net d) ~default:0)
    in
    let freed = ref false and making = ref false in
    List.iter
      (fun b ->
        if not (Tbl.mem made b) then begin
          add b (bytes b);
          making := true
        end
        else if Tbl.find users b = 1 then begin
          add b (-bytes b);
          freed := true
        end)
      storage.(i);
    !freed
    && (if makes then Hashtbl.fold (fun _ n ok -> ok && n <= 0) net true
        else not !making)
  in
  let makes_none i = List.for_all (Tbl.mem made) storage.(i) in
  let ready = ref Iset.empty in
  Array.iteri
    (fun i k ->
      if Ordered.find_opt in_degree k = Some 0 then ready := Iset.add i !ready)
    kernels;
  (* A kernel holds what it makes beside what it reads: one that only frees runs
     before one that makes storage too. At the top, [makes_none] finds every
     kernel the first [frees] would. *)
  let pick () =
    let seq = Iset.to_seq !ready in
    let first = if top then makes_none else frees ~makes:false in
    match Seq.find first seq with
    | Some i -> i
    | None -> (
        match Seq.find (frees ~makes:true) seq with
        | Some i -> i
        | None -> Iset.min_elt !ready)
  in
  let linearized = ref [] in
  while not (Iset.is_empty !ready) do
    let i = pick () in
    ready := Iset.remove i !ready;
    List.iter
      (fun b ->
        Tbl.replace made b ();
        Tbl.replace users b (Tbl.find users b - 1))
      storage.(i);
    linearized := entries.(i) :: !linearized;
    List.iter
      (fun x ->
        let d = Option.get (Ordered.find_opt in_degree x) - 1 in
        Ordered.replace in_degree x d;
        if d = 0 then ready := Iset.add (Tbl.find number x) !ready)
      (List.rev (Option.value (Tbl.find_opt children kernels.(i)) ~default:[]))
  done;
  if List.exists (fun (_, d) -> d <> 0) (Ordered.bindings in_degree) then
    raise Cycle;
  v Op.Linear ~src:(List.rev !linearized)

let linearize ~scope ~entry ~children sched_sink in_degree =
  (* The storage the kernels write. *)
  let written = Tbl.create 16 in
  List.iter
    (fun u ->
      if op u = Op.After && not (is_join u) then
        Tbl.replace written (whole (buf_uop u)) ())
    (toposort ~calls:Skip ~gate:in_graph sched_sink);
  storage_order ~scope ~entry ~written ~children in_degree

(* A read that a write over its state must follow: the kernel [reader] reads
   [state]. *)
type war = { reader : t; state : t }

let same_war a b = a.reader == b.reader && a.state == b.state

(* What a copy of the state [s] costs: storage that cannot be copied last,
   then the bytes, none for a state copied already. *)
let copy_cost copied s =
  let b = buf_uop s in
  let copyable =
    match device b with Some _ -> not (on_disk b) | None -> false
  in
  ( (if copyable then 0 else 1),
    if List.memq s copied then 0 else max_numel b * element_size b )

(* The reads to copy so that the kernels [order], related by [edges], each an
   edge from a kernel to one that must run after it through the read it orders
   if any, run in some order. *)
let cuts ~copies ~order edges =
  let deg = Tbl.create 64 and finished = Tbl.create 64 in
  let children = Tbl.create 64 and parents = Tbl.create 64 in
  let push tbl key x =
    Tbl.replace tbl key (x :: Option.value (Tbl.find_opt tbl key) ~default:[])
  in
  List.iter (fun k -> Tbl.replace deg k 0) order;
  List.iter
    (fun (t, k, war) ->
      push children t (k, war);
      push parents k (t, war);
      Tbl.replace deg k (Tbl.find deg k + 1))
    edges;
  let queue = Queue.create () in
  List.iter (fun k -> if Tbl.find deg k = 0 then Queue.push k queue) order;
  let cut = ref [] in
  let is_cut = function
    | Some w -> List.exists (same_war w) !cut
    | None -> false
  in
  let release k =
    let d = Tbl.find deg k - 1 in
    Tbl.replace deg k d;
    if d = 0 then Queue.push k queue
  in
  let rec run () =
    while not (Queue.is_empty queue) do
      let k = Queue.pop queue in
      Tbl.replace finished k ();
      List.iter
        (fun (x, war) -> if not (is_cut war) then release x)
        (Option.value (Tbl.find_opt children k) ~default:[])
    done;
    match List.find_opt (fun k -> not (Tbl.mem finished k)) order with
    | None -> List.rev !cut
    | Some _ when not copies -> invalid_arg "cycle detected in assign graph"
    | Some k ->
        (* Walk back to a kernel met twice: the reads between are a cycle. *)
        let met = Tbl.create 16 in
        let rec back path k =
          match Tbl.find_opt met k with
          | Some i -> List.filteri (fun j _ -> j >= i) (List.rev path)
          | None ->
              Tbl.replace met k (List.length path);
              let p, war =
                List.find
                  (fun (p, war) -> (not (Tbl.mem finished p)) && not (is_cut war))
                  (Tbl.find parents k)
              in
              back (war :: path) p
        in
        let reads = List.filter_map Fun.id (back [] k) in
        if reads = [] then invalid_arg "cycle detected in assign graph";
        let copied = List.map (fun w -> w.state) !cut in
        let cheapest =
          List.fold_left
            (fun best w ->
              if Stdlib.compare (copy_cost copied w.state)
                   (copy_cost copied best.state) < 0
              then w
              else best)
            (List.hd reads) (List.tl reads)
        in
        cut := cheapest :: !cut;
        (* Its reader no longer waits for the overwrites it ran before. *)
        Tbl.iter
          (fun c ps ->
            if not (Tbl.mem finished c) then
              List.iter
                (fun (p, war) ->
                  match war with
                  | Some w when same_war w cheapest && not (Tbl.mem finished p) ->
                      release c
                  | _ -> ())
                ps)
          parents;
        run ()
  in
  run ()

(* [scheduled] tagging each call of a kernel of a write marked disjoint in
   [sink] with that write's number and the state's position: each position it
   writes of the state's storage, directly or through a view of it. A kernel
   that is a loop of calls takes no tag: its calls then join by their bytes
   alone. *)
let marked_entry nodes =
  let marks = Tbl.create 16 and count = ref 0 in
  let push tbl k x =
    Tbl.replace tbl k (x :: Option.value (Tbl.find_opt tbl k) ~default:[])
  in
  List.iter
    (fun u ->
      if op u = Op.After && not (is_join u) then begin
        let kernels = fst (split_after u) in
        if is_disjoint u then begin
          incr count;
          let number = !count and state = whole (storage_base u) in
          List.iter (fun k -> push marks k (number, state)) kernels
        end
      end)
    nodes;
  fun rk ->
    let c = scheduled rk in
    match (op c, arg c, Tbl.find_opt marks rk) with
    | Op.Call, Call info, Some marks ->
        let written = Option.value (written_positions c) ~default:[] in
        let args = src_without_body c in
        let positions state =
          List.filter
            (fun i -> whole (storage_base (List.nth args i)) == state)
            written
        in
        let write =
          List.concat_map
            (fun (number, state) ->
              List.map (fun i -> (number, i)) (positions state))
            marks
        in
        replace c ~arg:(Call { info with write })
    | _ -> c

let tagged nodes =
  if List.exists is_disjoint nodes then marked_entry nodes else scheduled

(* The Afters of [nodes] over a storage's state, with their kernels. *)
let writes_of nodes =
  List.filter_map
    (fun u ->
      if op u = Op.After && not (is_join u) then Some (u, fst (split_after u))
      else None)
    nodes

(* Whether storage's start is known to be on a 16-byte boundary: the start a
   parameter is most often given, found without allocating. *)
let rec on_boundary a =
  match op a with
  | Op.After -> on_boundary (nth a 0)
  | Op.Param | Op.Buffer | Op.Alloc | Op.Extern ->
      let p = param_arg_of a in
      p.align >= 16 && p.phase = 0
  | _ -> false

(* [sink] with each read of storage its call writes, off its parameter's start,
   given a copy at new storage's start: no kernel can take the storage there,
   whether or not a cut would copy it. *)
let copy_off_start_reads nodes sink =
  let off_start c i a =
    (not (on_boundary a))
    && (not (scalar_argument c a))
    && (not (is_bound_var a))
    && (not
          (Shape.fits_start ~param:Shape.allocated_start (Shape.storage_phase a)))
    && Option.fold ~none:false
         ~some:(fun param ->
           (not (Shape.fits_start ~param (Shape.storage_phase a)))
           && Shape.fits_start ~param Shape.allocated_start)
         (Shape.param_start (body c) i)
    && Shape.reads_storage_written c i
  in
  let rec reads c i acc = function
    | [] -> acc
    | a :: rest ->
        reads c (i + 1) (if off_start c i a then (c, a) :: acc else acc) rest
  in
  let found acc n = if op n = Op.Call then reads n 0 acc (List.tl (src n)) else acc in
  match List.fold_left found [] nodes with
  | [] -> None
  | off ->
      let writes = writes_of nodes in
      let kernel_of c =
        let has k = List.memq c (calls_of k) in
        List.find_map (fun (_, ks) -> List.find_opt has ks) writes
      in
      let add hazards (c, a) =
        match kernel_of c with
        | Some k when not (List.mem (k, state_of a, true) hazards) ->
            (k, state_of a, true) :: hazards
        | _ -> hazards
      in
      match List.fold_left add [] off with
      | [] -> None
      | hazards -> Some (copy_before_overwrites sink hazards)

let rec schedule ~scope ~copies sched_sink =
  let nodes = toposort ~calls:Skip ~gate:in_graph sched_sink in
  match if copies then copy_off_start_reads nodes sched_sink else None with
  | Some sink -> schedule ~scope ~copies sink
  | None -> kernels ~scope ~copies nodes sched_sink

(* The relation over chains

   Each storage's states form a chain ({!sequence}): an After over a state
   lists the kernels that write the next. A kernel reads the states its
   arguments name, except where its call writes: there it reads the state its
   write is over. It runs after the kernels that write the states it reads,
   after those that wrote the state its write is over, and before the kernels
   of the write over each state it reads. A kernel reading a state through one
   argument while writing over it through another reads it as it was: a
   cycle of one kernel. Where these orders form a cycle, one read on it reads
   a copy. *)
and kernels ~scope ~copies nodes sched_sink =
  let children = Tbl.create 64 and in_degree = Ordered.create () in
  let edges = ref [] in
  let add_child ?war t k =
    Tbl.replace children t
      (k :: Option.value (Tbl.find_opt children t) ~default:[]);
    edges := (t, k, war) :: !edges;
    Ordered.replace in_degree k (Option.get (Ordered.find_opt in_degree k) + 1)
  in
  (* Each state with the kernels of the write over it, the states a marked
     write is over, and each read of a state, last first. *)
  let writes = Tbl.create 64 and marked = ref [] and reads = ref [] in
  let own = Tbl.create 8 and listed = Tbl.create 16 in
  (* The kernels a reader of [x] waits for: the last writers of its state,
     and what the joins on the way wait for. *)
  let waited = Tbl.create 16 in
  (* The kernels that share a write with others. *)
  let shared =
    List.concat_map
      (fun u ->
        if op u <> Op.After || is_join u then []
        else
          let kernel s = op s = Op.Call || is_loop s in
          let count n s = if kernel s then n + 1 else n in
          if List.fold_left count 0 (src u) < 2 then []
          else List.filter kernel (src u))
      nodes
  in
  let rec waits x =
    match Tbl.find_opt waited x with
    | Some w -> w
    | None ->
        let st, deps = value_state x in
        let mine = Option.value (Tbl.find_opt own st) ~default:[] in
        let mine =
          if mine = [] && op st = Op.After then waits (nth st 0) else mine
        in
        let w = dedup_nodes (mine @ List.concat_map waits deps) in
        Tbl.replace waited x w;
        w
  in
  List.iter
    (fun u ->
      if op u = Op.After && not (is_join u) then begin
        let kernels, after_deps = split_after u in
        let storage = storage_base u in
        let seen k = Option.value (Tbl.find_opt listed k) ~default:[] in
        let fresh = List.filter (fun k -> not (List.memq storage (seen k))) kernels in
        let prev = fst (value_state (nth u 0)) in
        if fresh <> [] then begin
          (* Two writes over one state: a tensor graph's are refused when it
             is sequenced ({!Prepare.sequence}), a kernel graph given to
             {!create_schedule} has its own. *)
          (match Tbl.find_opt writes prev with
          | Some ks when not (List.equal ( == ) ks fresh) ->
              invalid_arg
                (Format.asprintf
                   "two writes over one state of the storage in slot %d: \
                    list one over the After of the other, or list both in \
                    one After"
                   (param_arg_of (buf_uop prev)).slot)
          | _ -> ());
          Tbl.replace writes prev fresh;
          Tbl.replace own u fresh;
          if is_disjoint u then marked := prev :: !marked
        end;
        List.iter
          (fun k ->
            let first = not (Tbl.mem listed k) in
            Tbl.replace listed k (storage :: seen k);
            if Ordered.find_opt in_degree k = None then
              Ordered.replace in_degree k 0;
            let read_args =
              if not first then []
              else
                List.concat_map
                  (fun c ->
                    (* A kernel alone in its writes reads, through what it
                       writes, the state its write is over, which it already
                       runs after: only a kernel sharing a write needs its
                       written arguments told apart. A view it stores through
                       names its storage, no state it reads. *)
                    let w =
                      lazy (Option.value (written_positions c) ~default:[])
                    in
                    let alone = not (List.memq k shared) in
                    let written i s =
                      (if alone then is_view (unwrap_src s) else true)
                      && List.mem i (Lazy.force w)
                    in
                    List.filteri
                      (fun i s -> not (scalar_argument c s || written i s))
                      (List.tl (src c)))
                  (calls_of k)
            in
            reads :=
              List.rev_append
                (List.map (fun s -> (k, state_of s)) read_args)
                !reads;
            (* Read after write, and write after write. *)
            let before =
              List.concat_map waits read_args
              @ List.concat_map waits after_deps
              @ (if List.memq k fresh && op prev = Op.After then waits prev
                 else [])
            in
            List.iter (fun t -> if t != k then add_child t k) (dedup_nodes before))
          kernels
      end)
    nodes;
  (* Write after read. *)
  List.iter
    (fun (k, s) ->
      match Tbl.find_opt writes s with
      | None -> ()
      | Some ks ->
          let war = { reader = k; state = s } in
          if List.memq k ks && List.exists (fun c -> aliases c s) (calls_of k)
          then add_child ~war k k;
          let exempt = List.memq k ks && List.memq s !marked in
          if not exempt then
            List.iter (fun t -> if t != k then add_child ~war k t) ks)
    (List.rev !reads);
  let order = List.rev in_degree.Ordered.keys in
  let entry = tagged nodes in
  match linearize ~scope ~entry ~children sched_sink in_degree with
  | linear -> linear
  | exception Cycle -> (
      match cuts ~copies ~order (List.rev !edges) with
      | [] -> invalid_arg "cycle detected in assign graph"
      | cut ->
          let overwrites w =
            match Tbl.find_opt writes w.state with
            | Some ks -> List.memq w.reader ks
            | None -> false
          in
          schedule ~scope ~copies:false
            (copy_before_overwrites sched_sink
               (List.map (fun w -> (w.reader, w.state, overwrites w)) cut)))

let create_schedule scope sched_sink = schedule ~scope ~copies:true sched_sink

(* Parameters and call-local storage *)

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
  let args = List.tl (src c) in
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

let schedule_cache : t Helpers.Memo.t = Helpers.Memo.create ()

(* [in_order fn] is the pairs that take each range and each storage of [fn] to a
   placeholder numbered by its order in it. Whoever makes a loop numbers its
   range, and whoever makes storage, such as a staged loop's carry or
   call-local storage that inlining renames, takes its slot, from a counter
   whose value depends on what the process did before, such as making a
   schedule or reading one back: the key is [fn] with its placeholders, and so
   is the schedule kept, in memory and on disk, so that one schedule serves
   every numbering of a function, each given back its own. A placeholder is no
   node a schedule makes: ranges are numbered below [0], storage below every
   slot of [fn] and below [-1], the slot of a variable. *)
let in_order fn =
  let nodes = toposort ~calls:Enter fn in
  let slot u = match arg u with Param p -> Some p.slot | _ -> None in
  let lowest =
    List.fold_left
      (fun m u -> min m (Option.value ~default:0 (slot u)))
      (-1) nodes
  in
  let ranges = List.filter (fun u -> op u = Op.Range) nodes in
  let storage =
    List.filter
      (fun u ->
        (op u = Op.Buffer || op u = Op.Alloc)
        && match slot u with Some s -> s >= 0 | None -> false)
      nodes
  in
  List.mapi
    (fun k r ->
      ( r,
        replace r ~arg:(Range { axis_id = [ -1 - k ]; axis_type = axis_type r })
      ))
    ranges
  @ List.mapi
      (fun k u ->
        let p = param_arg_of u in
        (u, replace u ~arg:(Param { p with slot = lowest - 1 - k })))
      storage

type numbering = {
  key : string;
  place : t -> t;
  restore : t -> t;
}

(* The key of a schedule, in memory and, with the setting scache at 2 or more,
   on disk: [fn_key], the key of the function with its placeholders
   ([in_order]), where it is scheduled ([scope]), which its order reads
   ({!storage_order}) and the function does not show, every setting and variable
   that shapes what compilation makes ([Setting.shaping]), the types of each
   device's tensor cores, whether its kernels run their points at once, the
   threads, shared memory and registers of its workgroups and the private memory
   of its threads ([cores]), which decide the products that share no kernel, the
   values computed where they are read and where a loop of lanes keeps its
   carries, and the digest of this library's sources, of which a schedule is a
   function. *)
let schedule_key ~scope ~cores fn_key =
  let core (tc : Tc.t) =
    Dtype.name tc.dtype_in ^ ">" ^ Dtype.name tc.dtype_out
  in
  let scope =
    match (scope : scope) with
    | Own -> "own"
    | Loop_body -> "loop"
    | Call_body -> "call"
  in
  String.concat "\n"
    ([ Source_digest.digest; fn_key; scope ]
    @ List.map (fun (k, v) -> k ^ "=" ^ v) (Setting.shaping ())
    @ List.map
        (fun (d, (c : Heuristic.cores)) ->
          let stated = Option.fold ~none:"-" ~some:string_of_int in
          String.concat " "
            ((d :: List.map core c.tensor)
            @ (if c.at_once then [ "at-once" ] else [])
            @ [
                Printf.sprintf "threads=%d/%d shared=%d registers=%s private=%s"
                  c.local_threads c.simd_threads c.shared_bytes
                  (stated c.thread_registers) (stated c.private_bytes);
              ]))
        cores)

(* [fn]'s numbering by its own order ({!numbering}): [fn] with its placeholders
   is keyed without being built, so that a hit builds no graph but what it
   reads. A placeholder keeps its node's sources, so where a placed node reaches
   another, such as a range whose bound reads a range, [key_with], which would
   place that one too, is not the key of the placed graph: it is built. *)
let numbered fn =
  let placed = in_order fn in
  let place g = substitute ~calls:Enter ~pass:Once g placed in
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
  {
    key;
    place;
    restore =
      (fun g ->
        substitute ~calls:Enter ~pass:Once g
          (List.map (fun (u, p) -> (p, u)) placed));
  }

(* [call] with its body scheduled in [scope]. *)
let lower_sink_to_linear ~cores ~scope call =
  let fn = body call in
  let precompile = match arg call with Call c -> c.precompile | _ -> false in
  match (op fn, arg fn) with
  | Op.Sink, Kernel _ -> None
  | Op.Sink, _ when precompile ->
      let start = Rig_clock.now () in
      let numbering = numbered fn in
      let cache_key =
        Digest.BLAKE256.string (schedule_key ~scope ~cores numbering.key)
      in
      (* Whether neither memory nor disk had the schedule. *)
      let made = ref false in
      (* Its effects are sequenced before the check of its form, as at the
         top level, so that a mistake of its maker is refused as there. *)
      let make () =
        made := true;
        if setting Setting.spec <> 0 then (
          ignore (Prepare.sequence fn);
          Spec.type_verify ~calls:Skip Spec.tensor fn);
        let linear =
          numbering.place
            (schedule ~scope ~copies:true
               (Rangeify.get_kernel_graph ~cores
                  (Prepare.prepare_rangeify ~cores fn)))
        in
        Atomic.incr bodies_made;
        linear
      in
      let read_or_make () =
        if setting Setting.scache < 2 then make ()
        else
          fst
            (Graph.cached ~table:"schedule_cache" ~key:cache_key
               ~valid:(fun l -> op l = Op.Linear)
               make)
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
      let linear = numbering.restore linear in
      Some (replace call ~src:(linear :: List.tl (src call)))
  | _ -> None

(* A call an end over loop ranges holds, one of one trip included, is marked
   ([loop]) before the rewrite reaches its body, whose scheduled calls rebuild
   it; then each call is scheduled once its body's calls are, a loop's body as
   one, any other as a call's. The call a loop of lanes holds is inlined into
   the lanes' kernel ({!Prepare.prepare_rangeify}), and so is every tensor
   call it reaches: none is a call of its own. *)
let pm_schedule =
  let pm_inlined =
    Pattern_matcher.v (fun () ->
        [
          rule (Upat.op Op.Call ~name:"c") (fun m ->
              let c = m "c" in
              match (arg c, op (body c), arg (body c)) with
              | Call ({ precompile = true; _ } as a), Op.Sink, No_arg ->
                  Some (replace c ~arg:(Call { a with precompile = false }))
              | _ -> None);
        ])
  in
  let inlined e =
    graph_rewrite ~calls:Enter ~pass:Fixed_point ~ctx:() e
      (Before_sources pm_inlined)
  in
  Around_sources
    {
      before =
        Pattern_matcher.v (fun () ->
            [
              rule (Upat.op Op.End ~name:"k" ~allow_any_len:true) (fun m ->
                  let k = m "k" in
                  match arg (nth k 0) with
                  | _ when Prepare.loop_of_lanes k ->
                      let k' = inlined k in
                      if k' == k then None else Some k'
                  | Call c
                    when (not c.loop)
                         && List.exists is_loop_range (List.tl (src k)) ->
                      let c =
                        replace (nth k 0) ~arg:(Call { c with loop = true })
                      in
                      Some (replace k ~src:(c :: List.tl (src k)))
                  | _ -> None);
            ]);
      after =
        Pattern_matcher.v (fun () ->
            [
              rule_ctx (Upat.op Op.Call ~name:"call") (fun cores m ->
                  let call = m "call" in
                  let scope =
                    match arg call with
                    | Call { loop = true; _ } -> Loop_body
                    | _ -> Call_body
                  in
                  lower_sink_to_linear ~cores ~scope call);
            ]);
    }

(* Copies *)

(* A kernel's parameters name no device: its call's arguments do. *)
let assert_all_same_devices call =
  let devices =
    List.fold_left
      (fun acc x ->
        match device x with
        | Some d when not (List.exists (String.equal d) acc) -> acc @ [ d ]
        | Some _ | None -> acc)
      [] (List.tl (src call))
  in
  if List.length devices >= 2 then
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

(* The element a copy kernel's index [i] of its range [r] starts at: [0] for
   [r], [c] for [r + c]. *)
let run_start r i =
  if i == r then Some 0
  else
    match (op i, Ops.src i) with
    | Op.Add, [ a; c ] when a == r -> (
        match arg c with Const (`Int z) -> Some (Bigint.to_int z) | _ -> None)
    | _ -> None

(* The copy kernel [call] of the [n] elements of [src] from [s] into those of
   [dst] from [d], a copy between the call's arguments where each run is its
   argument whole, and between views of them otherwise, as a copy into a run of
   storage is ({!Prepare}). *)
let copy_runs call dst src ~n ~d ~s =
  let args = Array.of_list (List.tl (Ops.src call)) in
  let flat p = ndim args.((param_arg_of p).slot) = 1 in
  let whole p start = start = 0 && max_numel p = n in
  let arg p = args.((param_arg_of p).slot) in
  if not (is_copy (arg dst) (arg src)) then None
  else if not ((whole dst d || flat dst) && (whole src s || flat src)) then
    None
  else
    let run p start =
      if whole p start then p
      else begin
        let k = (param_arg_of p).slot in
        args.(k) <- shrink args.(k) [ Some (Int start, Int (start + n)) ];
        replace p ~src:[ Ops.const ~dtype:(dtype (nth p 0)) (`Int (Bigint.of_int n)) ]
      end
    in
    let dst = run dst d and src = run src s in
    Some (replace call ~src:(store dst src :: Array.to_list args))

(* The copy kernels are code for copy engines. *)
(* A kernel of a variable is no copy, though the variable has no device. *)
(* Copy kernels become bulk stores. A copy of one element indexes each side at
   its element. *)
let pm_copy_kernel =
  let const name = Upat.op Op.Const ~name in
  let param name = Upat.op Op.Param ~name in
  let copy_call body =
    Upat.op Op.Call ~name:"call" ~allow_any_len:true ~src:[ Upat.sink [ body ] ]
  in
  Pattern_matcher.v
    (fun () -> [
      rule
        (copy_call
           (Upat.store
              (Upat.index (param "dst") [ const "di" ])
              [ Upat.index (param "src") [ const "si" ] ]))
        (fun m ->
          match (arg (m "di"), arg (m "si")) with
          | Const (`Int d), Const (`Int s) ->
              copy_runs (m "call") (m "dst") (m "src") ~n:1
                ~d:(Bigint.to_int d) ~s:(Bigint.to_int s)
          | _ -> None);
      rule
        (copy_call
           (Upat.end_
              (Upat.store
                 (Upat.index (param "dst") [ var "di" ])
                 [ Upat.index (param "src") [ var "si" ] ])
              [ Upat.op Op.Range ~name:"r" ]))
        (fun m ->
          let r = m "r" in
          match
            (run_start r (m "di"), run_start r (m "si"), arg (nth r 0))
          with
          | Some d, Some s, Const (`Int n) ->
              copy_runs (m "call") (m "dst") (m "src") ~n:(Bigint.to_int n) ~d
                ~s
          | _ -> None);
    ])

(* A kernel between devices or onto a disk is a copy when its simplified body
   is one; any other kernel goes to codegen as it is. *)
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
    Pattern_matcher.rewrite pm_copy_kernel ()
      (replace call ~src:(sink :: List.tl (Ops.src call)))

let pm_copy_from_store =
  Pattern_matcher.concat
    [
      Pattern_matcher.v (fun () -> [
          rule
            (Upat.op Op.Call ~name:"call"
               ~src:[ Upat.op Op.Sink ~name:"ast"; var "dst"; var "src" ])
            (fun m ->
              simplify_copy_kernel (m "call") (m "ast") (m "dst") (m "src"));
        ]);
      pm_copy_kernel;
      Pattern_matcher.v (fun () -> [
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
  rules : (exporting, t) Pattern_matcher.t; (* [pm_export]. *)
}

let to_extern ctx x = Ordered.find_or_add ctx.externs x (as_extern x)

(* A negative slot is its scope's already. *)
let canonicalize_alloc ctx b =
  let p = param_arg_of b in
  let numbered i = replace b ~arg:(Param { p with slot = -1 - i }) in
  if p.slot < 0 then None else Some (Ordered.find_or_add ctx.allocs b numbered)

let export_graph ctx g =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx g (Before_sources ctx.rules)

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

(* A body that is code already takes its arguments as it is. *)
let export_call ctx c =
  let fn = body c and args = List.tl (src c) in
  if op fn = Op.Program || op fn = Op.Native then c
  else
    let count = List.length args in
    let known = Option.value (Tbl.find_opt ctx.bodies fn) ~default:[] in
    let free, fn =
      match List.assoc_opt count known with
      | Some exported -> exported
      | None ->
          let exported = export_body ctx fn count in
          Tbl.replace ctx.bodies fn ((count, exported) :: known);
          exported
    in
    replace c ~src:((fn :: args) @ free)

let pm_export =
  let gradient = ops Op.[ Detach; Contiguous_backward ] in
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
        rule_ctx (Upat.op Op.Alloc ~name:"b") (fun ctx m ->
            canonicalize_alloc ctx (m "b"));
        rule_ctx (Upat.op Op.Call ~name:"c") (fun ctx m ->
            Some (export_call ctx (m "c")));
        (* What marks a value for its gradient alone. *)
        rule (Upat.v ~op:gradient ~name:"x" ()) (fun m -> Some (nth (m "x") 0));
      ])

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
    if op u = Op.Extern then Some (u, externs.((param_arg_of u).slot)) else None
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
  (* A name bound to several values is no run's: its calls pass them. *)
  let by_name = List.sort_uniq Stdlib.compare bound in
  List.filter
    (fun (name, _) ->
      match List.find_all (fun (n, _) -> n = name) by_name with
      | [ _ ] -> true
      | _ -> false)
    by_name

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

(* The run of a buffer the movements and bitcasts [src] select, as [c] takes
   it: the buffer and the run's first element. *)
let run_of c src =
  if not (all_known (shape c)) then None
  else
    (* A store's run may start at bound variables, which its call knows: its
       kernel then knows the start modulo what they move it by. *)
    let at = function
      | Int _ -> true
      | Sym _ -> op c = Op.Store
    in
    match Prepare.contiguous_view src with
    | Some (buf, offset) when is_buffer buf && at offset -> Some (buf, offset)
    | _ -> None

(* The run [(buf, offset)] that [src] selects as a shrink of [x], the buffer
   or a state of it. *)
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
  else if Op.Set.mem (op a) Op.Set.movement || op a = Op.Bitcast then
    replace a ~src:(without_states (nth a 0) :: List.tl (src a))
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
  (* A store's value that reads its buffer keeps the buffer's identity, by
     which the kernel split stages it before the store. Its kernel reads
     other storage at a stored state, an after, which ends the walk: each
     store walks its own kernel's values, and a chain of outputs, each
     reading the last, costs its length. *)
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
    else if
      List.length (shape state) = 1 && max_numel state = max_numel buf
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
          if op c = Op.Copy || op c = Op.Store then
            replace c ~src:(shaped :: List.tl (Ops.src c))
          else shaped
        in
        Some (c, view, run)

let contiguous_mops_to_view c src =
  Option.map (fun (c, _, _) -> c) (view_of ~written:(Fun.const false) c src)

let is_store_after u =
  op u = Op.After
  && (op (base (nth u 0)) <> Op.Alloc || op (nth u 1) = Op.Store)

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
              let d =
                if d == v then p else replace d ~src:(p :: List.tl (src d))
              in
              replace c ~src:(d :: List.tl (src c))
            in
            Option.map into (Tbl.find_opt ctx.seen v));
      ])

(* The call of the exported function [fn], its effects sequenced, that passes the
   views of storage its stores and copies go through. *)
let own_call fn =
  let fn = Prepare.sequence fn in
  if setting Setting.spec <> 0 then Spec.type_verify ~calls:Skip Spec.tensor fn;
  let ctx =
    { written = Tbl.create 8; seen = Tbl.create 8; passed = Ordered.create () }
  in
  (* What the stores write is known before any view is made. *)
  List.iter
    (fun u ->
      if is_store_after u then Tbl.replace ctx.written (storage_base u) ())
    (toposort ~calls:Skip fn);
  let rewritten rules g =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx g rules
  in
  let viewed =
    rewritten (After_sources pm_contiguous_views) (Prepare.trip_reads fn)
  in
  (* A store runs whatever names its state. *)
  let stores = List.filter is_store_after (toposort ~calls:Skip viewed) in
  let fn = rewritten (Before_sources pm_view_params) (sink stores) in
  let run (v, _) = Tbl.find ctx.seen v in
  call ~precompile:true fn (List.map run (Ordered.bindings ctx.passed))

(* Launches

   A launch runs calls of one device at once, one dispatch, so that no call
   pays a launch of its own. Its members keep no order, and a group is safe to
   run at once exactly when none of them accesses bytes another writes: two
   calls interfere when one writes a byte the other reads or writes. A write
   marked disjoint ({!Ops.after_disjoint}) is the only exception: its kernels
   write regions its maker proved apart, which their byte ranges cannot show
   when a region is no run of the storage (a column of a matrix, a piece
   starting at a variable), so they do not interfere on that state. The mark
   counts only on the state, for a pair that both write it there: a kernel of
   the write that also touches other storage interferes there as any call.

   One scan over each scope of the finished schedule decides: the top level,
   and each loop's body. Calls are weighed in order, and a call joins only a
   group of its device that starts after every position it interferes with,
   so it moves up only past calls it does not interfere with. A call moved
   up makes its storage earlier, and the two scopes weigh that apart.

   At the top level the schedule is the one each kernel is a call of, and it
   stays that one but for launches of the stores of one state, which are
   what a launch of many elements is for, and of calls of one element: a
   call of many elements joins only a group
   writing storage it writes, and no call moves past the first use of
   storage it takes, unless the storage is given to the schedule or holds
   one element.

   A loop's body runs its calls every trip, so each launch it saves is saved
   every trip, and the memory plan holds the body's own storage within a
   trip, the most a step holds for the whole loop ({!Memory}). There a call
   joins the earliest group at whose start no step up to the call would hold
   more of the body's own storage than the trip's peak: a launch costs the
   trip no byte. A buffer of one element does not count, as at the top level:
   a scalar's block of the arena moved up is what a launch of calls of one
   element costs. Storage the schedule gives, or that entries outside the
   body take, lives through every trip and does not count.

   Target limits are no part of this: every subset of a launch is a launch, and
   {!Compile.lower_and_compile} splits one its target cannot run. *)

(* The bytes of its storage the view [a] holds, from [(0, max_int)] for
   storage, or [None] where the bytes are not constants or the view is no run
   of them: such a view counts as the whole storage. *)
let rec view_range a =
  match op a with
  | Op.Buffer | Op.Alloc | Op.Extern | Op.Param -> Some (0, max_int)
  | Op.Bitcast -> view_range (nth a 0)
  | Op.Shrink -> (
      match (view_range (nth a 0), marg a) with
      | Some (start, _), Shrink [ (Int lo, Int n) ] ->
          let size = element_size a in
          Some (start + (lo * size), start + ((lo + n) * size))
      | _ -> None)
  | _ -> None

(* An argument of a call: the bytes of [base] it takes, whether it writes
   them, and the disjoint writes it is in the state of. *)
type access = { base : t; lo : int; hi : int; written : bool; marks : int list }

let interferes a b =
  (a.written || b.written)
  && a.lo < b.hi && b.lo < a.hi
  && not (List.exists (fun m -> List.mem m b.marks) a.marks)

(* The storage an entry takes, without the values it is passed. *)
let storage_taken e =
  List.filter (fun b -> addrspace b <> Some Dtype.Alu) (Memory.taken e)

(* The storage of an entry that a plan may place: a parameter is its caller's. *)
let buffers_taken e = List.filter (fun b -> op b <> Op.Param) (storage_taken e)

(* A kernel call's arguments as accesses; any other entry, a copy or a loop,
   writes its storage whole, a loop being one entry. *)
let accesses e =
  let whole base = { base; lo = 0; hi = max_int; written = true; marks = [] } in
  let is_kernel_call =
    op e = Op.Call && op (body e) = Op.Sink
    && match arg (body e) with Kernel _ -> true | _ -> false
  in
  let taken = storage_taken e in
  if not is_kernel_call then List.map whole taken
  else
    let writes = written_positions e in
    let marks_of i =
      match arg e with
      | Call c ->
          List.filter_map (fun (m, p) -> if p = i then Some m else None) c.write
      | _ -> []
    in
    let access i a =
      let base = storage_base a in
      if addrspace a = Some Dtype.Alu || not (List.memq base taken) then None
      else
        let lo, hi = Option.value (view_range a) ~default:(0, max_int) in
        let written =
          match writes with None -> true | Some w -> List.mem i w
        in
        Some { base; lo; hi; written; marks = marks_of i }
    in
    List.filter_map Fun.id (List.mapi access (src_without_body e))

(* A body's facts for {!launch_device}, which every call of it shares. *)
type facts = { constant_sizes : bool; one_element : bool }

(* A serial loop runs within a thread, and on the host within a block, whatever
   its count: any other range may become a launch dimension, or on the host the
   loop its blocks split. *)
let body_facts u =
  let ranges = List.filter (fun x -> op x = Op.Range) (toposort ~calls:Skip u) in
  {
    constant_sizes =
      List.for_all (fun r -> is_loop_range r || op (nth r 0) = Op.Const) ranges;
    one_element = ranges = [];
  }

(* The device of a call that can be a member of a launch, [taken] its
   storage: a call of a kernel, not compiled on its own, whose ranges but its
   serial loops have constant sizes, whose storage all lies on one device that
   is no disk. A launch lays its members' workgroups, or blocks, end to end, so
   it must know their counts when it is compiled. *)
let launch_device facts e taken =
  let of_kernel =
    op e = Op.Call && op (body e) = Op.Sink
    && (match arg (body e) with Kernel _ -> true | _ -> false)
    && match arg e with Call c -> not c.precompile | _ -> false
  in
  if not of_kernel then None
  else
    let f =
      match Tbl.find_opt facts (body e) with
      | Some f -> f
      | None ->
          let f = body_facts (body e) in
          Tbl.replace facts (body e) f;
          f
    in
    match List.sort_uniq String.compare (List.filter_map device taken) with
    | [ d ]
      when f.constant_sizes
           && List.for_all (fun b -> device b <> None) taken
           && not (Helpers.is_disk_device d) ->
        Some (d, f)
    | _ -> None

(* A group: the position of its first call, its calls, last first. *)
type group = { first : int; mutable members : t list; mutable writes : t list }

(* The last index of [gs], ordered by position of their first calls, whose
   group starts at or after [bound], or their length. *)
let at_or_after gs bound =
  let rec go lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if (Dynarray.get gs mid).first < bound then go (mid + 1) hi else go lo mid
  in
  go 0 (Dynarray.length gs)

(* The bytes each step of a schedule or a loop's body holds of its own
   storage on one device, from each buffer's first use to its last, and the
   most a step held before any call joined a launch. *)
type lane = { live : int array; peak : int }

(* Whether the entry [e] is a loop over a body of calls. *)
let loops e = is_loop e && op (nth e 0) = Op.Linear

(* The storage of a schedule or of a loop's body whose bytes grouping moves:
   a buffer the memory plan places, which the schedule is not given and, in a
   loop's body, no entry outside the body takes. Storage that one loop alone
   takes is that loop's, which the plan places within a trip, so it counts at
   no step: no call that it would weigh on joins a launch across a loop
   ({!launched_entries}). Each one's uses, at the positions their entries run
   at, and each device's lane. *)
let own_storage ~fixed entries =
  let n = Array.length entries in
  let taken = Array.map buffers_taken entries in
  let takers = Tbl.create n in
  Array.iteri
    (fun i bs ->
      List.iter
        (fun b ->
          Tbl.replace takers b
            (i :: Option.value (Tbl.find_opt takers b) ~default:[]))
        bs)
    taken;
  let own b us =
    (not (Tbl.mem fixed b))
    && (match us with [ i ] -> not (loops entries.(i)) | _ -> true)
    &&
    match device b with
    | Some d -> not (Helpers.is_disk_device d)
    | None -> false
  in
  let uses = Tbl.create n in
  Tbl.iter (fun b us -> if own b us then Tbl.replace uses b us) takers;
  let live = Hashtbl.create 4 in
  let lane b =
    let d = Option.get (device b) in
    match Hashtbl.find_opt live d with
    | Some l -> l
    | None ->
        let l = Array.make n 0 in
        Hashtbl.replace live d l;
        l
  in
  (* Each buffer adds its bytes at its first use and takes them back past its
     last, and a lane is the running sum. *)
  Tbl.iter
    (fun b us ->
      let l = lane b in
      let lo = List.fold_left min n us and hi = List.fold_left max (-1) us in
      l.(lo) <- l.(lo) + Memory.bytes b;
      if hi + 1 < n then l.(hi + 1) <- l.(hi + 1) - Memory.bytes b)
    uses;
  let lanes = Hashtbl.create 4 in
  Hashtbl.iter
    (fun d l ->
      for s = 1 to n - 1 do
        l.(s) <- l.(s) + l.(s - 1)
      done;
      Hashtbl.replace lanes d { live = l; peak = Array.fold_left max 0 l })
    live;
  (taken, uses, lanes)

(* The entries [entries] with the calls that can run as one launched. [held]
   is the storage the schedule is given, which outlives it; [fixed], where
   the entries are a loop's body, is that storage and the storage entries
   outside the body take; [facts] holds the bodies met. *)
let launched_entries ~facts ~held ?fixed entries =
  let n = Array.length entries in
  let own = own_storage ~fixed:(Option.value fixed ~default:held) entries in
  (* The earliest of the device's groups [gs], back from its last, or with
     [latest] the last alone, that call [i] joins: one that starts after
     [conflict], the last call [i] interferes with, at whose start every step
     up to [i] still holds no more than its lane's peak with the buffers [i]
     makes. Only the entries' own storage counts: what the schedule is given,
     and in a loop's body what it shares outside the body, lives through
     every entry. A call that joins frees its last reads earlier, which the
     check leaves out. *)
  let peaked ~latest (taken, uses, lanes) gs i conflict =
    let made = Hashtbl.create 2 in
    List.iter
      (fun b ->
        match Tbl.find_opt uses b with
        | Some us
          when List.for_all (fun u -> u >= i) us && Shape.max_numel b > 1 ->
            let d = Option.get (device b) in
            let k = Option.value (Hashtbl.find_opt made d) ~default:0 in
            Hashtbl.replace made d (k + Memory.bytes b)
        | _ -> ())
      taken.(i);
    (* The most each lane holds from a step on, the scan's running maximum. *)
    let most = Hashtbl.create 2 in
    let holds s =
      Hashtbl.fold
        (fun d k ok ->
          let l = Hashtbl.find lanes d in
          let before = Option.value (Hashtbl.find_opt most d) ~default:0 in
          let m = max l.live.(s) before in
          Hashtbl.replace most d m;
          ok && m + k <= l.peak)
        made true
    in
    let rec back j from best =
      if j < 0 then best
      else
        let g = Dynarray.get gs j in
        let rec down s =
          s < g.first || Hashtbl.length made = 0 || (holds s && down (s - 1))
        in
        if g.first <= conflict || not (down from) then best
        else if latest then Some g
        else back (j - 1) (g.first - 1) (Some g)
    in
    back (Dynarray.length gs - 1) (i - 1) None
  in
  (* Call [i] runs at [p]: its own buffers' uses move with it. *)
  let move (taken, uses, lanes) i p =
    List.iter
      (fun b ->
        match Tbl.find_opt uses b with
        | None -> ()
        | Some us ->
            let l = (Hashtbl.find lanes (Option.get (device b))).live in
            let span us =
              (List.fold_left min n us, List.fold_left max (-1) us)
            in
            let at = List.map (fun u -> if u = i then p else u) us in
            let add (lo, hi) k =
              for s = lo to min hi (n - 1) do
                l.(s) <- l.(s) + k
              done
            in
            add (span us) (-Memory.bytes b);
            add (span at) (Memory.bytes b);
            Tbl.replace uses b at)
      taken.(i)
  in
  let reads = Tbl.create n and writes = Tbl.create n in
  let first_use = Tbl.create n in
  let log tbl b x =
    Tbl.replace tbl b (x :: Option.value (Tbl.find_opt tbl b) ~default:[])
  in
  (* The groups of each device, by their first call, the groups writing each
     storage, last first by their first calls, and the last loop. *)
  let groups = Hashtbl.create 4 and writers = Tbl.create n in
  let last_loop = ref (-1) in
  (* The group of each call that runs in one, which it opened where the group
     starts at it. *)
  let member_of = Array.make n None in
  let add_writer g b =
    let rec insert = function
      | x :: rest when x.first > g.first -> x :: insert rest
      | x :: _ as l when x == g -> l
      | l -> g :: l
    in
    Tbl.replace writers b
      (insert (Option.value (Tbl.find_opt writers b) ~default:[]))
  in
  let join g e written =
    g.members <- e :: g.members;
    List.iter
      (fun b ->
        if not (List.memq b g.writes) then begin
          g.writes <- b :: g.writes;
          add_writer g b
        end)
      written
  in
  (* The earliest group from [bound] on writing storage of [written], or
     none: [writers] are by first call, last first, so the walk of each
     storage's stops at the first earlier than [bound]. *)
  let writing written bound =
    let earlier g best =
      match best with Some b when b.first <= g.first -> best | _ -> Some g
    in
    let rec go best = function
      | g :: rest when g.first >= bound -> go (earlier g best) rest
      | _ -> best
    in
    List.fold_left
      (fun best b ->
        go best (Option.value (Tbl.find_opt writers b) ~default:[]))
      None written
  in
  for i = 0 to n - 1 do
    let e = entries.(i) in
    let acc = accesses e in
    let taken = storage_taken e in
    if loops e then last_loop := i;
    let conflict =
      List.fold_left
        (fun c a ->
          (* A read interferes only with writes; [reads] logs every access. *)
          let against tbl =
            List.fold_left
              (fun c (b, pos) -> if interferes a b then max c pos else c)
              c
              (Option.value (Tbl.find_opt tbl a.base) ~default:[])
          in
          if a.written then against reads else against writes)
        (-1) acc
    in
    let bound =
      List.fold_left
        (fun lo b ->
          if Tbl.mem held b || Shape.max_numel b = 1 then lo
          else max lo (Option.value (Tbl.find_opt first_use b) ~default:i))
        (conflict + 1) taken
    in
    let written =
      List.filter_map (fun a -> if a.written then Some a.base else None) acc
    in
    let pos =
      match launch_device facts e taken with
      | None -> i
      | Some (d, f) -> (
          let gs =
            match Hashtbl.find_opt groups d with
            | Some gs -> gs
            | None ->
                let gs = Dynarray.create () in
                Hashtbl.replace groups d gs;
                gs
          in
          (* Where the peak decides, a call joins no launch before the last
             loop, whose trip storage counts at no step. *)
          let past_loops = max conflict !last_loop in
          let picked =
            match fixed with
            | Some _ -> peaked ~latest:false own gs i past_loops
            | None when f.one_element ->
                let j = at_or_after gs bound in
                if j < Dynarray.length gs then Some (Dynarray.get gs j)
                else None
            | None -> (
                (* Groups of other devices write other storage. *)
                match writing written bound with
                | Some g -> Some g
                | None -> (
                    (* The launch of the call just before, its device's
                       latest. *)
                    match if i > 0 then member_of.(i - 1) else None with
                    | Some g
                      when Dynarray.length gs > 0
                           && Dynarray.get gs (Dynarray.length gs - 1) == g ->
                        peaked ~latest:true own gs i past_loops
                    | _ -> None))
          in
          match picked with
          | Some g ->
              move own i g.first;
              join g e written;
              member_of.(i) <- Some g;
              g.first
          | None ->
              let g = { first = i; members = []; writes = [] } in
              join g e written;
              Dynarray.add_last gs g;
              member_of.(i) <- Some g;
              i)
    in
    List.iter
      (fun a ->
        log reads a.base (a, pos);
        if a.written then log writes a.base (a, pos);
        if not (Tbl.mem first_use a.base) then Tbl.replace first_use a.base pos)
      acc
  done;
  List.filter_map
    (fun i ->
      match member_of.(i) with
      | Some g when g.first <> i -> None
      | Some g when List.compare_length_with g.members 1 > 0 ->
          Some (Shape.launch (List.rev g.members))
      | _ -> Some entries.(i))
    (List.init n Fun.id)

(* [linear] with its calls launched, in its loops' bodies too. [fixed], in
   a loop's body, is the storage whose life the body does not decide. *)
let rec launch_linear ~facts ~held ?fixed linear =
  let es = Array.of_list (src linear) in
  let taken = Array.map buffers_taken es in
  let count = Tbl.create 16 in
  Array.iter
    (List.iter (fun b ->
         let k = Option.value (Tbl.find_opt count b) ~default:0 in
         Tbl.replace count b (k + 1)))
    taken;
  let entries =
    Array.mapi
      (fun j e ->
        match op e with
        | (Op.End | Op.Backedge) when op (nth e 0) = Op.Linear ->
            (* What the scope gives the loop, and what its other entries
               take, lives through the loop's trips. *)
            let inner = Tbl.copy (Option.value fixed ~default:held) in
            Tbl.iter
              (fun b k ->
                if k > (if List.memq b taken.(j) then 1 else 0) then
                  Tbl.replace inner b ())
              count;
            let body = launch_linear ~facts ~held ~fixed:inner (nth e 0) in
            replace e ~src:(body :: List.tl (src e))
        | _ -> e)
      es
  in
  let src =
    if Array.length entries < 2 then Array.to_list entries
    else launched_entries ~facts ~held ?fixed entries
  in
  replace linear ~src

let launches ~held linear =
  let tbl = Tbl.create 16 in
  List.iter (fun b -> Tbl.replace tbl b ()) held;
  launch_linear ~facts:(Tbl.create 16) ~held:tbl linear

(* Schedules *)

(* [call], which a schedule makes of the values it realizes, with the calls of
   its body scheduled by the rewrite, then its body, outside the rewrite, as the
   schedule's own: no call in the body is scheduled as one. Preparing the body
   compiles on its own a call that a loop or a back edge holds
   ({!Prepare.prepare_rangeify}), so the rewrite then reaches the schedule and
   schedules those calls' bodies, as a rewrite to a fixed point reaches what a
   rule made; [call], whose body is no longer a sink, stays as it is. *)
let schedule_own ~cores call =
  let rewrite g =
    graph_rewrite ~calls:Enter ~pass:Fixed_point ~ctx:cores g pm_schedule
  in
  let call = replace call ~src:(rewrite (body call) :: List.tl (src call)) in
  match lower_sink_to_linear ~cores ~scope:Own call with
  | None -> call
  | Some call -> rewrite call

let storage_externs g =
  List.filter
    (fun u -> op u = Op.Extern && addrspace u = Some Dtype.Global)
    (toposort ~calls:Skip g)

let create_linear ?(plan = true) ~cores fn =
  let own = schedule_own ~cores (own_call fn) in
  (* The views the call passes may be of storage its body makes: they are bound
     first, so that the storage is renamed in them too. *)
  let own =
    replace own ~src:[ with_arguments (List.tl (src own)) (body own) ]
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
    |> launches ~held:(storage_externs fn)
  in
  if plan then Memory.memory_plan_rewrite linear else linear

let create_linear_with_vars ?plan ~cores big_sink =
  let fn, externs = export big_sink in
  (bind_externs externs (create_linear ?plan ~cores fn), bindings externs)
