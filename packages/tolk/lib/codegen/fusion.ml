(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
open Indexing

(* Work *)

let transcendental = Op.Set.of_list Op.[ Exp2; Log2; Sin; Pow ]

(* Whether [x] does work. Positions are weak integers and their comparisons on
   no device; a node on a device, as a position loaded from storage, or of
   another type does work. *)
let does_work x =
  let positional =
    Option.is_none (device x)
    && List.exists (Dtype.equal (dtype x)) Dtype.[ Weak_int; Bool ]
  in
  (Op.Set.mem (op x) Op.Set.elementwise || List.mem (op x) Op.[ Reduce; Call ])
  && not positional

(* The operation counts of the spelled forms below, computed once; domains that
   race compute the same counts. *)
let threefry_ops = Atomic.make (-1)
let exp2_ops = Atomic.make (-1)

(* What a node weighs, for the operations the scheduler keeps whole and code
   generation spells out after it: a Threefry as its spelled form
   ({!threefry_work}), a transcendental operation as tolk's float32 exponential
   ({!transcendental_work}); a multiply-add as its product and its sum; any
   other node as one. *)
let rec spelled x =
  match op x with
  | Op.Threefry -> threefry_work ()
  | Op.Mulacc -> 2
  | o when Op.Set.mem o transcendental -> transcendental_work ()
  | _ -> 1

(* The operations [nodes] compute. *)
and work nodes =
  List.fold_left (fun n x -> if does_work x then n + spelled x else n) 0 nodes

(* The work of the form [spell ()] gives over its parameters, simplified by
   [pass]. Counted once into [ops]. *)
and spelled_work ops pass spell =
  let n = Atomic.get ops in
  if n >= 0 then n
  else
    let params, t = spell () in
    let t =
      graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() t (After_sources pass)
    in
    let reads u =
      let below = toposort ~calls:Skip u in
      List.exists (fun p -> List.memq p below) params
    in
    let n = work (List.filter reads (toposort ~calls:Skip t)) in
    Atomic.set ops n;
    n

(* The work of tolk's Threefry-2x32 ({!Decomp_op.threefry2x32}), spelled as code
   generation spells it, after its last symbolic pass. *)
and threefry_work () =
  spelled_work threefry_ops Shape.symbolic_simple (fun () ->
      let x = param ~device:"CPU" 0 Dtype.Uint64
      and key = param ~device:"CPU" 1 Dtype.Uint64 in
      ([ x; key ], Decomp_op.threefry2x32 x key))

(* The work of tolk's float32 exponential ({!Transcendental.xexp2}) of a value
   on a device, simplified as the graphs it is compared with are, where a
   frontend's own spelling meets {!Shape.symbolic}: the least a transcendental
   function computes spelled in elementwise operations. *)
and transcendental_work () =
  spelled_work exp2_ops Shape.symbolic (fun () ->
      let x = param ~device:"CPU" 0 Float32 in
      ([ x ], Transcendental.xexp2 x))

(* The nodes [nodes] stand for, each as it weighs. *)
let weight nodes = List.fold_left (fun n x -> n + spelled x) 0 nodes

(* Reads *)

(* The ranges of the stage [st]. *)
let stage_ranges st = List.filter (fun r -> op r = Op.Range) (List.tl (src st))

(* Whether [u] is a stage of one element whose storage is yet to be decided
   ({!store_scalars}). *)
let is_scalar_stage u = op u = Op.Stage && is_removable u && stage_ranges u = []

(* Whether [x] reads storage, searched until the first read: a stage's value is
   new to the graph a question is asked of, so a memo over its whole slice would
   be built for one question. *)
let storage x =
  let gate u =
    if kernel_boundary u || (op u = Op.Stage && not (is_scalar_stage u)) then
      raise_notrace Exit
    else true
  in
  match toposort ~calls:Skip ~gate x with _ -> false | exception Exit -> true

(* Whether the sum [red] over one range is computed at one trip
   ({!Simplify.load_collapse}). Only the part of the sum that runs in its range
   is rebuilt: each value it reads from outside stands for a variable bounded as
   that value is. *)
let collapses red =
  match src red with
  | [ u; r ] when op r = Op.Range -> (
      let inside x = Nodes.mem r (ranges x) in
      let included = toposort ~calls:Skip ~gate:inside u in
      let local = Tbl.create 64 in
      List.iter (fun x -> Tbl.replace local x ()) included;
      let subs = Tbl.create 16 in
      let stand_for s =
        if
          not
            (Tbl.mem local s || Tbl.mem subs s
            || op s = Op.Const
            || op s = Op.Range
            || Op.Set.mem (op s) Op.Set.defines)
        then
          let name = Printf.sprintf "in%d" (Tbl.length subs) in
          Tbl.replace subs s (variable ~dtype:(dtype s) name (vmin s) (vmax s))
      in
      List.iter (fun x -> List.iter stand_for (src x)) included;
      (* Over the variables, a reduction nested in the sum can rewrite without
         end, as an int64 fold of rune's over a padded window does; it raises
         [Invalid_argument], and the sum then counts its trips. *)
      match
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
          (substitute ~calls:Skip ~pass:Fixed_point u
             (List.of_seq (Tbl.to_seq subs)))
          (After_sources
             (Pattern_matcher.concat
                [ Shape.symbolic; Simplify.pm_reduce_simplify ]))
      with
      | exception Invalid_argument _ -> false
      | body ->
          Option.is_some (Simplify.load_collapse (replace red ~src:[ body; r ]))
      )
  | _ -> false

(* The product of the largest sizes of the ranges among [rs], a float since it
   can pass [max_int]. *)
let extent rs =
  let size n r =
    if op r <> Op.Range then n else n *. Dtype.Value.to_float (vmax (nth r 0))
  in
  List.fold_left size 1. rs

(* The ranges the indices [xs] run in, each once. *)
let read_ranges xs =
  let add r rs = if List.memq r rs then rs else r :: rs in
  List.fold_left (fun rs x -> Nodes.fold add (ranges x) rs) [] xs

(* Whether [x] reads [r] through floor divisions and remainders by positive
   constants alone, each dividing the size of what it is applied to: [(r / 16)
   mod 4] of a range of 1024. *)
let rec digit_of r x =
  x == r
  ||
  match op x with
  | (Op.Div | Op.Mod) when op (nth x 1) = Op.Const -> (
      let size = Bigint.succ (Dtype.Value.to_z (vmax (nth x 0))) in
      match Ops.value (nth x 1) with
      | `Int c when Bigint.sign c > 0 ->
          Bigint.divisible size c && digit_of r (nth x 0)
      | _ -> false)
  | _ -> false

(* The copies a read makes: [no] where its sum over the range [sum] is computed
   at every trip, [yes] where at one, [no] alone where it reads no such sum or
   the answer is known. [cover] is the times the read computes each element of
   the stage, unfloored, under the answer that computes more: [0.5] for a read
   of half the elements, infinite where a reduction runs it. *)
type share = {
  no : float;
  yes : float;
  sum : Ops.t option;
  cover : float;
  once : bool; (* Whether the read's index reaches each element once at most. *)
}

(* What reads the stages of a graph, and the reductions their reads run in.
   [readers] gives each node's readers, [closing] the reduction that closes each
   range a reduction closes, [selections] the ranges each such reduction's sum
   is computed at when it selects one trip, and [collapses] whether it does,
   each once asked. [shares] holds the copies each stage's reads make of its
   value once inlined ({!read_copies}), and [across] the most outputs at which a
   reduction reads a stage again, where its reads do not count them
   ({!mark_across}). [threads] holds the devices whose kernels run their points
   at once. *)
type reads = {
  readers : t -> t list;
  closing : t Tbl.t;
  selections : t list Tbl.t;
  collapses : bool Tbl.t;
  shares : share list Tbl.t;
  across : float Tbl.t;
  threads : device list;
}

let reduced reads r = Tbl.mem reads.closing r

(* The ranges the sum over [r] is computed at when it selects one trip, if a
   reduction closes [r]: those its conditions that compare [r] with a value of
   other ranges read besides it, from which the index it selects is computed,
   or, with no such condition, every range it runs in. A condition of [r] alone,
   as a padding gate's, selects nothing. [where (ids (j) = e) (v (e, d) * y (m))
   0] summed over [e] is computed at [v (ids (j), d)], once a point of [j] and
   [d]: [y (m)] broadcasts it along [m], as it would a read at that index. *)
let selected reads r =
  match (Tbl.find_opt reads.selections r, Tbl.find_opt reads.closing r) with
  | (Some _ as s), _ -> s
  | None, None -> None
  | None, Some red ->
      let inside x = Nodes.mem r (ranges x) in
      let selecting x =
        let c = nth x 0 in
        let other = Nodes.fold (fun y found -> found || y != r) (ranges c) in
        if op x = Op.Where && inside c && other false then Some c else None
      in
      let conditions =
        List.filter_map selecting
          (toposort ~calls:Skip ~gate:inside (nth red 0))
      in
      let s =
        if conditions = [] then Nodes.to_list (ranges red)
        else List.filter (fun x -> x != r) (read_ranges conditions)
      in
      Tbl.replace reads.selections r s;
      Some s

(* Whether the sum over [r], which a reduction closes, is computed at one trip
   ({!Simplify.load_collapse}). *)
let collapsed reads r =
  match Tbl.find_opt reads.collapses r with
  | Some c -> c
  | None ->
      let c = collapses (Tbl.find reads.closing r) in
      Tbl.replace reads.collapses r c;
      c

(* The axes of the stage [idx] reads: each range with the index it is read
   at. *)
let axes_read idx =
  let st = nth idx 0 in
  List.filter
    (fun (r, _) -> op r = Op.Range)
    (List.combine (List.tl (src st)) (List.tl (src idx)))

(* The ranges the read [idx] runs in whose sums may select one trip, each with
   the ranges its sum is then computed at. *)
let selecting reads idx =
  let sum r = Option.map (fun at -> (r, at)) (selected reads r) in
  List.filter_map sum (read_ranges (List.map snd (axes_read idx)))

(* Whether the read [idx] runs in a sum that selects one trip. *)
let selects reads idx =
  List.exists (fun (r, _) -> collapsed reads r) (selecting reads idx)

(* The copies the read [idx] of the stage [buf] makes of the stage's value once
   inlined: one, or one per trip of the reductions its index runs in, as a
   running sum's windows of [w] compute each element they read [w] times. A trip
   is counted only where it computes an element again, which storing would save,
   so the count is at most the trips of the index per element: a sum that reads
   each element once computes each once. A read whose index runs in no
   reduction, as a broadcast through an expand, a reshape or padding, copies the
   value once. Trips in padding count, since only the inlined value's loads are
   gated there. A sum that selects one trip, where an index equals its range, is
   computed at that index alone ({!Simplify.load_collapse}), once for each point
   of the ranges the index runs in: its range counts as those ranges, the ranges
   its selecting conditions read besides it, as a read at the selected index
   would, and a factor over another range inside the sum broadcasts the selected
   value as it would that read. A coordinate the value does not vary along
   counts neither elements nor trips: substituting its index leaves the value as
   it is. An output range of constant size that each component reading it reads
   through one chain of floor divisions and remainders by constants dividing
   what they apply to ({!digit_of}), in components reading no other range,
   repeats the value across the outputs that differ only in the digits the
   chains drop, which read it at one index: [r / 16] of the rows of 16-row
   blocks, or [r mod n] of rows merged with [n] columns. The codegen splits a
   range at a remainder by a constant dividing it and shares a quotient's
   repeats in its tiles, as it shares a broadcast, so that reuse, the extent of
   such ranges over the extent of the axes their components index, is no copy,
   unless another component, or a sum computed at one trip, also runs in the
   range. Reduction ranges keep their count. A symbolic size counts at its
   largest.

   A read of one such range leaves the test pending, with its copies either way,
   for the stage's decision to ask only where the answer changes it; a read of
   several asks it now. With the copies come the ranges of the sums the read
   runs in that may select one trip. *)
let read_copies reads idx =
  let live = axes_read idx in
  let rs = read_ranges (List.map snd live) in
  let elements = extent (List.map fst live) in
  let chained (_, x) =
    match Nodes.to_list (ranges x) with
    | [ r ] ->
        x != r
        && op (nth r 0) = Op.Const
        && (not (reduced reads r))
        && digit_of r x
    | _ -> false
  in
  let pure, others = List.partition chained live in
  let digits = read_ranges (List.map snd pure) in
  let counted = read_ranges (List.map snd others) in
  let digit d = List.memq d digits in
  let reuse = Float.max 1. (extent digits /. extent (List.map fst pure)) in
  (* The copies and the cover when the sums over the ranges of [collapsing] are
     computed at one trip, each range then counting as its sum's [selected]. *)
  let count collapsing =
    let add rs r = if List.memq r rs then rs else r :: rs in
    let read =
      List.fold_left
        (fun rs r ->
          match List.assq_opt r collapsing with
          | None -> add rs r
          | Some selected -> List.fold_left add rs selected)
        [] rs
    in
    let reduce = List.filter (reduced reads) read in
    let shared =
      if List.exists digit counted then 1.
      else if List.exists (fun (_, o) -> List.exists digit o) collapsing then 1.
      else reuse
    in
    if elements <= 0. then (1., 0., true)
    else
      let cover = extent read /. elements /. shared in
      ( Float.max 1. (Float.min (extent reduce) cover),
        (if reduce = [] then cover else Float.infinity),
        cover <= 1. )
  in
  let known (c, cover, once) = { no = c; yes = c; sum = None; cover; once } in
  match selecting reads idx with
  | [] -> known (count [])
  | [ ((r, _) as sum) ] ->
      let no, c0, once = count [] and yes, c1, once' = count [ sum ] in
      let cover = Float.max c0 c1 and once = once && once' in
      if no = yes then known (no, cover, once)
      else { no; yes; sum = Some r; cover; once }
  | sums -> known (count (List.filter (fun (r, _) -> collapsed reads r) sums))

(* The nodes the value [v] computes in its kernel, each after its sources, and
   the number of storages and variables they read: the walk stops at storage, a
   state of it and a stage stored before the kernel. A stage of one element may
   yet be computed here ({!store_scalars}), and is walked. *)
let computed_and_buffers v =
  let read = Tbl.create 8 in
  let gate x =
    let stored =
      kernel_boundary x || (op x = Op.Stage && not (is_scalar_stage x))
    in
    if stored || is_variable x then Tbl.replace read x ();
    not stored
  in
  let computed = toposort ~calls:Skip ~gate v in
  (computed, Tbl.length read)

(* Whether one of the nodes [computed] reduces storage. *)
let reduces_storage computed =
  List.exists (fun x -> op x = Op.Reduce && storage (nth x 0)) computed

(* Whether every output of a reduction reads a stage at [idx], as a
   matrix-vector product reads its vector: the index runs only along ranges that
   reductions close. *)
let read_by_every_output reads idx =
  let read = read_ranges (List.tl (src idx)) in
  read <> [] && List.for_all (reduced reads) read

let is_broadcast st =
  match arg st with Stage { keep = Broadcast; _ } -> true | _ -> false

(* The reads of the stage [st]. *)
let reads_of reads st =
  List.filter (fun p -> op p = Op.Index && nth p 0 == st) (reads.readers st)

(* Whether every read of the stage [st] is computed in a value stored as it is,
   which no decision inlines: one that a store or a stage kept whole holds. *)
let stored_readers reads st =
  let seen = Tbl.create 16 in
  let rec up u =
    Tbl.mem seen u
    ||
    (Tbl.replace seen u ();
     match op u with
     | Op.Store | Op.Sink -> true
     | Op.Stage -> is_kept u
     | _ -> List.for_all up (reads.readers u))
  in
  List.for_all up (reads.readers st)

(* Values read again

   A product's tiles along its output columns read its rows, so a stage the rows
   read is computed again at each tile: its reads run along the ranges the
   product closes and not along its columns, which their copies do not count. *)

(* The reads of stages on the data path of [root]: not those that compute a
   load's position or a selection's condition, which are computed once a
   position however many outputs read [root]. The walk stops at stages and at
   storage after its writes, whose values other kernels compute. *)
let data_reads root =
  let seen = Tbl.create 64 and found = ref [] in
  let rec visit x =
    if not (Tbl.mem seen x) then begin
      Tbl.replace seen x ();
      match op x with
      | Op.Index when op (nth x 0) = Op.Stage -> found := x :: !found
      | Op.Index -> visit (nth x 0)
      | Op.Stage | Op.After -> ()
      | Op.Where -> List.iter visit (List.tl (src x))
      | _ -> List.iter visit (src_without_body x)
    end
  in
  visit root;
  !found

(* The outputs of the reduction [red] at which it reads again the read [u] of a
   stage, in its value and on its data path, if it does: [u] runs along a range
   [red] closes, whose sum does not select one trip, and [red]'s outputs run
   along ranges [u] does not, the extent of those. *)
let reread_across reads red u =
  let read = read_ranges (List.tl (src u)) in
  let closed = List.tl (src red) in
  let outputs =
    List.filter
      (fun o -> op o = Op.Range && not (List.memq o read))
      (Nodes.to_list (ranges red))
  in
  let summed r = List.memq r closed && not (collapsed reads r) in
  if outputs <> [] && List.exists summed read then Some (extent outputs)
  else None

(* Records in [reads.across] the stages that a reduction of [nodes] reads again.
   Once such a stage is inlined, a read in its value is read again with it, at
   its outputs, as the stage it reads is inlined in turn: so is each stage read
   on the data path of the value of a marked stage that may be inlined, through
   an index that runs over at least as many points as the stage holds, as a read
   of every element does. A stage that stays stored runs its reads once: one
   kept whole, one that reduces storage, and one of more than one storage that
   every output of a reduction reads at each of its reads ({!stays_stored}):
   inlining a stage it reads brings that stage's storages, at least one where a
   mark matters. A read of fewer points, as of a row of a running count, reads
   only those again. *)
let mark_across reads nodes =
  (* Whether marking [st] at [outputs] raised its count. *)
  let mark st outputs =
    match Tbl.find_opt reads.across st with
    | Some o when o >= outputs -> false
    | _ ->
        Tbl.replace reads.across st outputs;
        true
  in
  let mark_reads red =
    List.iter
      (fun u ->
        Option.iter
          (fun outputs -> ignore (mark (nth u 0) outputs))
          (reread_across reads red u))
      (data_reads (nth red 0))
  in
  List.iter (fun u -> if op u = Op.Reduce then mark_reads u) nodes;
  let stays_stored st =
    let computed, buffers = computed_and_buffers (nth st 0) in
    reduces_storage computed
    || is_broadcast st && buffers > 1
       && List.for_all (read_by_every_output reads) (reads_of reads st)
  in
  let stages =
    List.filter
      (fun st ->
        op st = Op.Stage
        && is_removable st
        && (not (is_scalar_stage st))
        && not (stays_stored st))
      nodes
  in
  let whole u =
    extent (read_ranges (List.tl (src u))) >= extent (stage_ranges (nth u 0))
  in
  (* A count only grows, to one of finitely many, so the spread ends. *)
  let rec spread () =
    let spread_from st =
      match Tbl.find_opt reads.across st with
      | None -> false
      | Some outputs ->
          List.fold_left
            (fun grew u ->
              let marked =
                stage_ranges (nth u 0) <> []
                && whole u
                && mark (nth u 0) outputs
              in
              marked || grew)
            false
            (data_reads (nth st 0))
    in
    if List.fold_left (fun grew st -> spread_from st || grew) false stages then
      spread ()
  in
  spread ()

let reads ~threads tsink =
  let nodes = toposort ~calls:Skip tsink in
  let reads =
    {
      readers = readers nodes;
      closing = Tbl.create 16;
      selections = Tbl.create 16;
      collapses = Tbl.create 16;
      shares = Tbl.create 16;
      across = Tbl.create 16;
      threads;
    }
  in
  List.iter
    (fun u ->
      if op u = Op.Reduce then
        List.iter
          (fun r -> if op r = Op.Range then Tbl.replace reads.closing r u)
          (List.tl (src u)))
    nodes;
  mark_across reads nodes;
  List.iter
    (fun st ->
      if op st = Op.Stage then
        Tbl.replace reads.shares st
          (List.map (read_copies reads) (reads_of reads st)))
    nodes;
  reads

(* The copies of a stage *)

let total f shares = List.fold_left (fun n c -> n +. f c) 0. shares

(* The times the reads of a stage compute each of its elements, in all. *)
let cover shares = total (fun c -> c.cover) shares

(* Whether [test] holds of the copies the reads [shares] make of a stage's
   value, one at least. [test] changes at most once as the copies grow, so the
   sums the reads leave pending ({!share}) are asked only where the least and
   the most copies answer differently: asking rebuilds a sum. *)
let on_copies reads shares test =
  let copies f = Float.max 1. (total f shares) in
  let lo = test (copies (fun c -> Float.min c.no c.yes))
  and hi = test (copies (fun c -> Float.max c.no c.yes)) in
  if lo = hi then lo
  else
    let asked c =
      match c.sum with Some r when collapsed reads r -> c.yes | _ -> c.no
    in
    test (copies asked)

(* Decisions

   A removable stage is computed where it is read unless one of the rules below
   keeps it stored. The walk decides each stage after those its value reads, so
   the costs are of the value as the kernels that read it would compute it. *)

(* The nodes that inlining a stage may compute again: the nodes of its value
   that its ranges reach, which the inlining copies, times the copies its reads
   make beyond the one storing computes. Taken as operations, it also bounds
   what computing a value again at each output of a reduction may add
   ([reread]), and what several kernels computing a value of one element do
   ({!store_scalars}). Copies compound: [k] values each reading the one before
   at two positions are [2^k] copies of the first. Bounded so, the kernels of a
   program grow at most linearly in it. *)
let inline_budget = 360.

(* The most times a device whose points run at once may compute each element of
   an expansion inlined, and the work of an element up to which it may compute
   it that often: about where storing it, once at 4 bytes an element, and
   reading it again is as fast as decoding it at each read. A Q4_K weight's
   decode does 46 operations an element. Inlined, a decoded Q4_K matrix of 4096
   by 4096 read by 32 to 64 float32 rows on an RTX 5000 Ada took 15-56% less
   time than stored, by 96 rows 15% more, and by 128 to 512 1.5 to 2.6 times as
   long; with the matrix past the GPU's L2, 64 rows took less time inlined and
   128 more. A heavier element is computed proportionally fewer times. *)
let expansion_copies = 64.
let expansion_work = 46.

(* The bytes the loads among [computed] read from storage: of each storage, the
   most points one of its loads runs over, at most its size, at its type. A
   lower bound where loads read disjoint parts. *)
let read_bytes computed =
  let per = Tbl.create 8 in
  let load x =
    let b = nth x 0 in
    let n = extent (read_ranges (List.tl (src x))) in
    let n = Float.min n (float_of_int (max_numel b)) in
    let bytes = n *. float_of_int (Dtype.itemsize (dtype b)) in
    let key = if op b = Op.Stage then b else buf_uop b in
    let old = Option.value (Tbl.find_opt per key) ~default:0. in
    Tbl.replace per key (Float.max old bytes)
  in
  List.iter (fun x -> if op x = Op.Index then load x) computed;
  Tbl.fold (fun _ b n -> n +. b) per 0.

(* A stage to decide, its value as the kernels that read it would compute it. *)
type candidate = {
  st : t; (* The stage in the graph its reads were taken from. *)
  uses : t list; (* Its reads. *)
  shares : share list; (* The copies they make. *)
  cover : float; (* The times they compute each element, in all. *)
  across : float;
      (* The outputs at which a reduction reads it again, 0 if none does. *)
  value : t;
  computed : t list; (* The nodes its value computes. *)
  buffers : int; (* The storages they read. *)
}

let candidate (reads : reads) st x =
  let shares = Option.value (Tbl.find_opt reads.shares st) ~default:[] in
  let computed, buffers = computed_and_buffers (nth x 0) in
  {
    st;
    uses = reads_of reads st;
    shares;
    cover = cover shares;
    across = Option.value (Tbl.find_opt reads.across st) ~default:0.;
    value = nth x 0;
    computed;
    buffers;
  }

(* Consumers that all read the value at one index share the loops that compute
   it: where each element is computed once, storing saves nothing. *)
let read_at_one_index c =
  match (c.uses, c.shares) with
  | [ i ], [ { once; _ } ] ->
      once && c.across = 0.
      && (not (is_broadcast c.st))
      && Nodes.cardinal (ranges i) > 0
  | _ -> false

(* A value of more than three storages is inlined only where every reader is
   stored as it is and its reads compute each of its elements at most once in
   all, none in a reduction: inlined, it then loads no storage more often than
   storing it does, and the storages it brings change no decision taken for a
   reader, which could be pushed past the limit and stored in its place, once
   for each reader. *)
let reads_many reads c =
  c.buffers > 3
  && not
       ((not (is_broadcast c.st)) && c.cover <= 1. && stored_readers reads c.st)

let runs_transcendental c =
  List.exists (fun u -> Op.Set.mem (op u) transcendental) c.computed

(* An expansion, a value that reads storage, runs no reduction and holds more
   bytes than it reads, as a decode of packed weights does, costs its work once
   and its held bytes twice stored, written and read again, and inlined its work
   at each time its reads compute an element, reading fewer bytes. On a device
   whose points run at once it is inlined where its reads compute each element
   at most [expansion_copies] times in all, and at most [expansion_copies] times
   [expansion_work] operations: the copies its reads make, each at the outputs a
   reduction reads it again at and, gathered, at its reads' cover, times the
   [work] of an element. *)
let expands reads c ~work ~held ~read =
  (not (List.exists (fun u -> op u = Op.Reduce) c.computed))
  && (not (runs_transcendental c))
  && read > 0. && held > read
  &&
  let gathered = if Float.is_finite c.cover then Float.max c.cover 1. else 1. in
  on_copies reads c.shares (fun copies ->
      let n = copies *. Float.max 1. c.across *. gathered in
      n <= expansion_copies && n *. work <= expansion_copies *. expansion_work)

(* Inlined where it is broadcast, the value is computed again for each element
   of the ranges it does not vary along: one that runs a transcendental
   operation, or does at least the work of tolk's exponential inside its ranges,
   as rune's restatement of nx's exponential does, stays stored, unless its
   device runs a kernel's points at once, as a GPU's threads, and each point
   computes it once. There a kernel computes it once a thread, or once for the
   loops that only broadcast it, which costs far less than the launch storing it
   does. The work test is left to the budget for a read that runs in a sum that
   selects one trip, whose copies count at the selected index. *)
let recomputed reads c ~at_once ~work =
  is_broadcast c.st
  && (runs_transcendental c
     || work >= float_of_int (transcendental_work ())
        && not (List.for_all (selects reads) c.uses))
  && not (at_once && c.cover <= 1. && c.across <= 0.)

(* Whether the stage [x], the stage [st] of the graph [reads] was taken from
   over the sources decided before it, is stored. *)
let stays_stored (reads : reads) st x =
  let c = candidate reads st x in
  if read_at_one_index c then false
  else if reads_many reads c || reduces_storage c.computed then true
  else
    let over = stage_ranges st in
    let inside =
      List.filter
        (fun u -> List.exists (fun r -> Nodes.mem r (ranges u)) over)
        c.computed
    in
    let work = float_of_int (work inside) in
    let elements = extent over in
    let held =
      elements *. float_of_int (Dtype.itemsize (dtype (stored_value x)))
    in
    let read = read_bytes c.computed in
    let at_once =
      match device x with Some d -> List.mem d reads.threads | None -> false
    in
    (* A view of storage, whose index computes only positions, is loaded where
       it is read however many copies its reads make: stored, it would be a copy
       of storage its readers can load in place. *)
    let view =
      op c.value = Op.Index && not (List.exists does_work c.computed)
    in
    let exceeds copies =
      (copies -. 1.) *. float_of_int (weight inside) > inline_budget
    in
    (* The budget bounds an expansion's copies at distinct indices, the code its
       inlining adds: a read counts once there, whatever its trips. *)
    if at_once && (not view) && expands reads c ~work ~held ~read then
      exceeds (float_of_int (List.length c.shares))
    else
      let reloads = is_broadcast st && c.buffers > 1 in
      (* Read by every output of a reduction, as a matrix-vector product reads
         its vector, the value would be computed again for each output and each
         of its storages loaded again. *)
      let read_by_outputs =
        reloads && List.exists (read_by_every_output reads) c.uses
      in
      (* Read in a reduction again at outputs its index does not count, as a
         product's tiles along its output columns read its rows, the value would
         be computed again at each such tile and each of its storages loaded
         again; stored, a tile loads one. Storing costs a launch, which the
         schedule does not price: a value whose whole work is within the budget
         is inlined, since computing it again adds to each output of its reader
         no more than an inlining may add, as a decode step's rotated query. *)
      let reread =
        reloads && (not view) && c.across > 0. && held <= read
        && elements *. work > inline_budget
      in
      recomputed reads c ~at_once ~work
      || read_by_outputs || reread
      || ((not view) && on_copies reads c.shares exceeds)

(* The sources that compute of a node that reads as many storages as a kernel
   takes ({!Setting.max_kernel_buffers}), stored before it. [storages] holds
   those each node reads. *)
let limit_storages last storages x =
  let limit = Setting.value Setting.max_kernel_buffers in
  let computes u = Op.Set.mem (op u) Op.Set.elementwise || op u = Op.Stack in
  let read u = Option.value (Tbl.find_opt storages u) ~default:[] in
  let of_source s =
    if kernel_boundary s || is_variable s then [ s ] else read s
  in
  if limit = 0 then x
  else
    let bufs = dedup_nodes (List.concat_map of_source (src_without_body x)) in
    let x', bufs =
      if computes x && List.length bufs >= limit then
        let source s =
          if computes s && not (is_virtual s) then
            stage_apart ?device:(device x) last s
          else s
        in
        let x' = replace x ~src:(List.map source (src x)) in
        let of_split s s' = if s == s' then of_source s else [ nth s' 0 ] in
        (x', dedup_nodes (List.concat (List.map2 of_split (src x) (src x'))))
      else (x, bufs)
    in
    Tbl.replace storages x' bufs;
    x'

let fuse ~threads last tsink =
  let reads = reads ~threads tsink in
  let inlined = Tbl.create 16 and storages = Tbl.create 16 in
  rebuild
    (fun u x ->
      match op u with
      | Op.Stage when is_removable u && stage_ranges u <> [] ->
          if not (stays_stored reads u x) then Tbl.replace inlined u ();
          x
      | Op.Index when Tbl.mem inlined (nth u 0) ->
          inline (nth x 0) (List.tl (src x))
      | _ -> limit_storages last storages x)
    tsink

(* Values of one element

   A value of no range is computed in each kernel that reads it, or stored once,
   in one element. One that holds a reduction is stored where a broadcast reads
   it, since each element would reduce it again, and where two kernels read it:
   its work grows with what it reads, and each kernel may combine a float sum's
   terms in its own order, which would give its readers different bits. Any
   other is stored where the nodes its [k] kernels compute again past the first,
   [(k - 1) n] for the [n] nodes of its value, and those computed again for the
   values that read it, exceed {!inline_budget} in all: a chain of values that
   [m] kernels read at [m] steps is stored once in a while. Values are decided
   from the kernels down: one that is not stored is computed in its readers'
   kernels, and so are those it reads. *)

(* The kernels, by number, of two sorted lists. Past the budget's worth, how
   many more there are changes no decision. *)
let rec union_kernels ?(n = 0) a b =
  if float_of_int n > inline_budget +. 1. then []
  else
    match (a, b) with
    | [], l | l, [] -> l
    | x :: a', y :: b' ->
        if x < y then x :: union_kernels ~n:(n + 1) a' b
        else if y < x then y :: union_kernels ~n:(n + 1) a b'
        else x :: union_kernels ~n:(n + 1) a' b'

(* Where a value is computed: the kernels, and the nodes they compute again for
   the values that read it. *)
type computed_in = { kernels : int list; again : float }

let join_computed a b =
  {
    kernels = union_kernels a.kernels b.kernels;
    again = Float.max a.again b.again;
  }

(* Where the scalar stage [st], read in [at], is computed, or [None] if it is
   stored. *)
let computed_again at st =
  let computed = region (nth st 0) in
  let computes u =
    (Op.Set.mem (op u) Op.Set.elementwise || op u = Op.Reduce)
    && Option.is_some (device u)
  in
  let reduces = List.exists (fun u -> op u = Op.Reduce) computed in
  let copies = List.length at.kernels - 1 in
  let n = weight (List.filter computes computed) in
  let again = at.again +. float_of_int (copies * n) in
  if
    (copies > 0 && (reduces || again > inline_budget))
    || (is_broadcast st && reduces_storage computed)
  then None
  else Some { at with again }

let store_scalars tsink =
  let computed_in = Tbl.create 256 and stored = Tbl.create 8 in
  let at u =
    let nowhere = { kernels = []; again = 0. } in
    Option.value (Tbl.find_opt computed_in u) ~default:nowhere
  in
  let visit k u =
    let own = { kernels = [ k ]; again = 0. } in
    let at_sources =
      match op u with
      | Op.Sink | Op.Call | Op.After -> { own with kernels = [] }
      | Op.End -> own
      | Op.Store when (at u).kernels = [] -> own
      | Op.Stage when is_scalar_stage u -> (
          match computed_again (at u) u with
          | Some at -> at
          | None ->
              Tbl.replace stored u ();
              own)
      | Op.Stage -> own
      | _ -> at u
    in
    if at_sources.kernels <> [] then
      List.iter
        (fun s -> Tbl.replace computed_in s (join_computed at_sources (at s)))
        (dedup_nodes (src u))
  in
  List.iteri visit (List.rev (toposort ~calls:Skip tsink));
  let one_element st = index (replace st ~src:[ nth st 0; int 0 ]) [ int 0 ] in
  rebuild
    (fun u x ->
      match op u with
      | Op.Index when is_scalar_stage (nth u 0) -> nth x 0
      | Op.Stage when is_scalar_stage u ->
          if Tbl.mem stored u then one_element x else nth x 0
      | _ -> x)
    tsink
