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
  (is_elementwise x || op x = Op.Reduce || op x = Op.Call) && not positional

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

let is_free x =
  Option.is_none (device x)
  &&
  let computed = toposort ~calls:Skip x in
  weight computed < transcendental_work ()
  && not (List.exists (fun u -> op u = Op.Reduce) computed)

(* Reads *)

(* The ranges of the stage [st]. *)
let stage_ranges st = List.filter (fun r -> op r = Op.Range) (List.tl (src st))

let is_broadcast st =
  match arg st with Stage { keep = Broadcast; _ } -> true | _ -> false

(* Whether [u] is the stage of a value of one element, whose storage is yet to
   be decided: it has no index, and stands for the element itself. *)
let is_scalar_stage u =
  op u = Op.Stage && is_removable u && List.is_empty (List.tl (src u))

(* The element of the stage [st] of one element, read from storage. *)
let stored_scalar st = index (replace st ~src:[ nth st 0; int 0 ]) [ int 0 ]

(* Whether a kernel loads [x] where it reads it: storage, a state of it, or a
   stage, but one of one element, which the kernel may yet compute. *)
let is_loaded x =
  kernel_boundary x || (op x = Op.Stage && not (is_scalar_stage x))

(* Whether [x] reads storage, searched until the first read: a stage's value is
   new to the graph a question is asked of, so a memo over its whole slice would
   be built for one question. *)
let storage x =
  let gate u = if is_loaded u then raise_notrace Exit else true in
  match toposort ~calls:Skip ~gate x with _ -> false | exception Exit -> true

(* Whether one of the nodes [computed] reduces storage. *)
let reduces_storage computed =
  List.exists (fun x -> op x = Op.Reduce && storage (nth x 0)) computed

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

(* The ranges the indices [xs] run in, each once. *)
let read_ranges xs =
  let add r rs = if List.memq r rs then rs else r :: rs in
  List.fold_left (fun rs x -> Nodes.fold add (ranges x) rs) [] xs

(* Sums

   Inside a sum that selects one trip, where an index equals the range it
   closes, a value is computed at that trip alone. *)

(* The sums of a graph: the reduction that closes each range a reduction closes,
   and, once asked, the ranges it is computed at if it selects one trip
   ({!selected}) and whether it does ({!collapsed}). *)
type sums = {
  closing : t Tbl.t;
  selections : t list Tbl.t;
  collapses : bool Tbl.t;
}

let sums nodes =
  let closing = Tbl.create 16 in
  let close u r = if op r = Op.Range then Tbl.replace closing r u in
  List.iter
    (fun u -> if op u = Op.Reduce then List.iter (close u) (List.tl (src u)))
    nodes;
  { closing; selections = Tbl.create 16; collapses = Tbl.create 16 }

let reduced sums r = Tbl.mem sums.closing r

(* The ranges the sum over [r] is computed at when it selects one trip, if a
   reduction closes [r]: those its conditions that compare [r] with a value of
   other ranges read besides it, from which the index it selects is computed,
   or, with no such condition, every range it runs in. A condition of [r] alone,
   as a padding gate's, selects nothing. [where (ids (j) = e) (v (e, d) * y (m))
   0] summed over [e] is computed at [v (ids (j), d)], once a point of [j] and
   [d]: [y (m)] broadcasts it along [m], as it would a read at that index. *)
let selected sums r =
  match (Tbl.find_opt sums.selections r, Tbl.find_opt sums.closing r) with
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
      Tbl.replace sums.selections r s;
      Some s

(* Whether the sum over [r], which a reduction closes, is computed at one trip
   ({!Simplify.load_collapse}). *)
let collapsed sums r =
  match Tbl.find_opt sums.collapses r with
  | Some c -> c
  | None ->
      let c = collapses (Tbl.find sums.closing r) in
      Tbl.replace sums.collapses r c;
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
let selecting sums idx =
  let sum r = Option.map (fun at -> (r, at)) (selected sums r) in
  List.filter_map sum (read_ranges (List.map snd (axes_read idx)))

(* Whether the read [idx] runs in a sum that selects one trip. *)
let selects sums idx =
  List.exists (fun (r, _) -> collapsed sums r) (selecting sums idx)

(* Copies

   Once inlined, a read computes the stage's value: one copy, or one per trip of
   the reductions its index runs in, as a running sum's windows of [w] compute
   each element they read [w] times. *)

(* The copies a read makes: [no] where its sum over the range [sum] is computed
   at every trip, [yes] where at one, until the sum is asked. *)
type copies =
  | Known of float
  | If_selected of { sum : t; no : float; yes : float }

type share = {
  read : t;
  copies : copies;
  cover : float;
      (* The times the read computes each element of the stage, unfloored, under
         the answer that computes more: [0.5] for a read of half of them. *)
  reduced : bool; (* Whether a reduction runs the read. *)
}

(* The copies the read [read] of a stage makes. A read whose index runs in no
   reduction, as a broadcast through an expand, a reshape or padding, makes one.
   Trips in padding count, since only the inlined value's loads are gated there.
   A symbolic size counts at its largest.

   Whether a sum selects one trip is asked by rebuilding it. A read in one such
   range leaves the question to the stage's decision, which asks only where the
   answer changes it; a read in several asks it now. *)
let share sums read =
  (* A coordinate the value does not vary along counts neither elements nor
     trips: substituting its index leaves the value as it is. *)
  let live = axes_read read in
  let rs = read_ranges (List.map snd live) in
  let elements = extent (List.map fst live) in
  (* An output range read through its digits alone ({!Indexing.digit}) repeats
     the value across the outputs that differ in the digits dropped, as [r / 16]
     across 16-row blocks: they read one element. Codegen shares that repeat in
     its tiles, as it shares a broadcast, so it is no copy. Reduction ranges
     keep their count. *)
  let chained (_, x) =
    match digit x with
    | Some r -> x != r && op (nth r 0) = Op.Const && not (reduced sums r)
    | None -> false
  in
  let pure, others = List.partition chained live in
  let digits = read_ranges (List.map snd pure) in
  let counted = read_ranges (List.map snd others) in
  let digit d = List.memq d digits in
  let reuse = Float.max 1. (extent digits /. extent (List.map fst pure)) in
  (* The copies, the cover and whether a reduction runs the read, when the sums
     over the ranges of [collapsing] are computed at one trip: each range then
     counts as the ranges its sum is computed at, as a read there would. *)
  let count collapsing =
    let add rs r = if List.memq r rs then rs else r :: rs in
    let run =
      List.fold_left
        (fun rs r ->
          match List.assq_opt r collapsing with
          | None -> add rs r
          | Some selected -> List.fold_left add rs selected)
        [] rs
    in
    let reductions = List.filter (reduced sums) run in
    (* No repeat where another component, or a sum computed at one trip, runs in
       the same range. *)
    let shared =
      if
        List.exists digit counted
        || List.exists (fun (_, at) -> List.exists digit at) collapsing
      then 1.
      else reuse
    in
    if elements <= 0. then (1., 0., false)
    else
      let cover = extent run /. elements /. shared in
      (* A trip counts only where it computes an element again, which storing
         would save: a sum that reads each element once computes each once. *)
      let copies = Float.max 1. (Float.min (extent reductions) cover) in
      (copies, cover, reductions <> [])
  in
  match selecting sums read with
  | [ ((sum, _) as one) ] ->
      let no, cover, reduced = count []
      and yes, cover', reduced' = count [ one ] in
      let copies =
        if no = yes then Known no else If_selected { sum; no; yes }
      in
      let cover = Float.max cover cover' and reduced = reduced || reduced' in
      { read; copies; cover; reduced }
  | several ->
      let collapsing = List.filter (fun (r, _) -> collapsed sums r) several in
      let copies, cover, reduced = count collapsing in
      { read; copies = Known copies; cover; reduced }

(* What the kernel that computes a value reads: storages and variables, registers
   apart, and values of one element that read storage, each one however many it
   reads: stored or not, the kernel reads them once, before its loops, and no
   element of the value loads them again. *)
type inputs = { storages : int; elements : int }

(* The nodes the value [v] computes in its kernel, each after its sources, and
   what they read: the walk stops at what the kernel loads. *)
let computed_and_inputs v =
  let inside x = not (is_loaded x) in
  let computed = toposort ~calls:Skip ~gate:inside v in
  let read = Tbl.create 8 and elements = ref 0 in
  let gate x =
    let one = is_scalar_stage x && storage (nth x 0) in
    let loaded = is_loaded x in
    if one then incr elements
    else if (loaded && not (is_register x)) || is_variable x then
      Tbl.replace read x ();
    not (one || loaded)
  in
  ignore (toposort ~calls:Skip ~gate v);
  (computed, { storages = Tbl.length read; elements = !elements })

(* Whether a value that reads [i] reads several storages, its values of one
   element counting as one. *)
let several_storages i = i.storages + Int.min 1 i.elements > 1

(* Whether every output of a reduction reads a stage at [idx], as a
   matrix-vector product reads its vector: the index runs only along ranges that
   reductions close. *)
let read_by_every_output sums idx =
  let read = read_ranges (List.tl (src idx)) in
  read <> [] && List.for_all (reduced sums) read

(* The reads of the stage [st]. *)
let reads_of readers st =
  List.filter (fun p -> op p = Op.Index && nth p 0 == st) (readers st)

(* Whether every read of the stage [st] is computed in a value stored as it is,
   which no decision inlines: one that a store or a stage kept whole holds. *)
let stored_readers readers st =
  let seen = Tbl.create 16 in
  let rec up u =
    Tbl.mem seen u
    ||
    (Tbl.replace seen u ();
     match op u with
     | Op.Store | Op.Sink -> true
     | Op.Stage -> is_kept u
     | _ -> List.for_all up (readers u))
  in
  List.for_all up (readers st)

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

(* The points of the range [r] at which the read [u] of a stage reads one
   element: all of them where [u]'s index does not run along [r], and where it
   does through digits of [r] alone ({!Indexing.digit}), as [r / 2] reads a
   batch's vector at rows joined to their batch, those that differ in the digits
   dropped. A stage with one read counts none of these: the tiles of its reader
   share them, as [share] says. *)
let repeats ~several u r =
  let of_digit (_, x) = match digit x with Some d -> d == r | None -> false in
  let digits, others = List.partition of_digit (axes_read u) in
  let dropped = extent [ r ] /. extent (List.map fst digits) in
  if not (List.memq r (read_ranges (List.tl (src u)))) then extent [ r ]
  else if several && not (List.memq r (read_ranges (List.map snd others))) then
    Float.max 1. dropped
  else 1.

(* The outputs of the reduction [red] at which it reads again the read [u] of a
   stage, in its value and on its data path, if it does: [u] runs along a range
   [red] closes, whose sum does not select one trip, and reads one element at
   several of [red]'s outputs, that many. [several] is whether the stage has
   other reads. *)
let reread_across sums ~several red u =
  let closed = List.tl (src red) in
  let summed r = List.memq r closed && not (collapsed sums r) in
  let outputs =
    List.filter (fun r -> op r = Op.Range) (Nodes.to_list (ranges red))
  in
  let n = List.fold_left (fun n r -> n *. repeats ~several u r) 1. outputs in
  if n > 1. && List.exists summed (read_ranges (List.tl (src u))) then Some n
  else None

(* The most outputs at which a reduction of [nodes] reads each stage again, of
   the stages one does. Once such a stage is inlined, a read in its value is
   read again with it, at its outputs, as the stage it reads is inlined in turn:
   so is each stage read on the data path of the value of a marked stage that
   may be inlined, through an index that runs over at least as many points as
   the stage holds, as a read of every element does. A read of fewer points, as
   of a row of a running count, reads only those again. *)
let mark_across sums readers nodes =
  let across = Tbl.create 16 in
  (* Whether marking [st] at [outputs] raised its count. *)
  let mark st outputs =
    match Tbl.find_opt across st with
    | Some o when o >= outputs -> false
    | _ ->
        Tbl.replace across st outputs;
        true
  in
  let several st = List.compare_length_with (reads_of readers st) 1 > 0 in
  let mark_reads red =
    List.iter
      (fun u ->
        Option.iter
          (fun outputs -> ignore (mark (nth u 0) outputs))
          (reread_across sums ~several:(several (nth u 0)) red u))
      (data_reads (nth red 0))
  in
  List.iter (fun u -> if op u = Op.Reduce then mark_reads u) nodes;
  (* A stage that stays stored runs its reads once. Of the rules that decide it
     ({!stays_stored}), two hold before any stage is inlined: it reduces
     storage, or each of its reads is one that every output of a reduction
     makes, and it reads several storages: inlining a stage it reads brings that
     stage's, at least one where a mark matters. *)
  let surely_stored st =
    let computed, inputs = computed_and_inputs (nth st 0) in
    reduces_storage computed
    || is_broadcast st && several_storages inputs
       && List.for_all (read_by_every_output sums) (reads_of readers st)
  in
  let stages =
    List.filter
      (fun st ->
        op st = Op.Stage
        && is_removable st
        && stage_ranges st <> []
        && not (surely_stored st))
      nodes
  in
  let whole u =
    extent (read_ranges (List.tl (src u))) >= extent (stage_ranges (nth u 0))
  in
  (* A count only grows, to one of finitely many, so the spread ends. *)
  let rec spread () =
    let spread_from st =
      match Tbl.find_opt across st with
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
  spread ();
  across

let outputs across st = Option.value (Tbl.find_opt across st) ~default:0.

(* Whether consumers all read the stage [st] at one index, its one [share]'s:
   they share the loops that compute it, so where each element is computed once,
   storing saves nothing. *)
let read_at_one_index ~across st = function
  | [ { read; cover; _ } ] ->
      cover <= 1.
      && outputs across st = 0.
      && (not (is_broadcast st))
      && Nodes.cardinal (ranges read) > 0
  | _ -> false

(* The reads of each stage of [nodes], as the kernels that compute their values
   make them, with their copies, and the range that each range of a stage
   computed at one index becomes. A stage read at one index is computed there,
   so a read in its value is one at that index: two values of one loop that each
   read a third then read it at one index too, as the steps of a search read the
   bounds before them. Readers come first, so that each index is placed in the
   loops that end up computing it. The ranges that stand for one index become
   one, so that inlining a chain of stages renames each once, where it would
   rename what each holds in turn. *)
let place_reads sums ~across readers nodes =
  let shares = Tbl.create 16 and loops = Tbl.create 16 in
  let at = Tbl.create 16 and standing = Tbl.create 16 in
  let place_range (r, x) =
    Tbl.replace at r x;
    if op x = Op.Range then Tbl.replace loops r x
    else
      match Tbl.find_opt standing x with
      | Some s -> Tbl.replace loops r s
      | None -> Tbl.replace standing x r
  in
  let placed i =
    let place idx =
      let moved r = Option.map (fun x -> (r, x)) (Tbl.find_opt at r) in
      match List.filter_map moved (Nodes.to_list (ranges idx)) with
      | [] -> idx
      | subs -> with_ranges idx subs
    in
    replace i ~src:(nth i 0 :: List.map place (List.tl (src i)))
  in
  let visit st =
    let placed = dedup_nodes (List.map placed (reads_of readers st)) in
    let own = List.map (share sums) placed in
    Tbl.replace shares st own;
    match own with
    | [ { read; _ } ] when is_removable st && read_at_one_index ~across st own
      ->
        List.iter place_range (axes_read read)
    | _ -> ()
  in
  List.iter visit (List.filter (fun u -> op u = Op.Stage) (List.rev nodes));
  (shares, loops)

(* What reads the stages of a graph, each made from those before it. *)
type reads = {
  readers : t -> t list; (* Each node's readers. *)
  sums : sums;
  across : float Tbl.t; (* {!mark_across}. *)
  shares : share list Tbl.t;
  loops : t Tbl.t; (* {!place_reads}, as the shares. *)
}

let reads tsink =
  let nodes = toposort ~calls:Skip tsink in
  let readers = readers nodes and sums = sums nodes in
  let across = mark_across sums readers nodes in
  let shares, loops = place_reads sums ~across readers nodes in
  { readers; sums; across; shares; loops }

(* The copies of a stage *)

(* The times the reads of a stage compute each of its elements, in all: without
   bound where a reduction runs one. *)
let cover shares =
  if List.exists (fun (s : share) -> s.reduced) shares then Float.infinity
  else List.fold_left (fun n (s : share) -> n +. s.cover) 0. shares

(* Whether [test] holds of the copies the reads [shares] make of a stage's
   value, one at least. [test] changes at most once as the copies grow, so the
   sums the reads leave pending ({!copies}) are asked only where the least and
   the most copies answer differently. *)
let on_copies sums shares test =
  let copies f =
    Float.max 1. (List.fold_left (fun n s -> n +. f s.copies) 0. shares)
  in
  let pending pick = function
    | Known n -> n
    | If_selected { no; yes; _ } -> pick no yes
  in
  let least = test (copies (pending Float.min)) in
  if least = test (copies (pending Float.max)) then least
  else
    test
      (copies (function
        | Known n -> n
        | If_selected { sum; no; yes } -> if collapsed sums sum then yes else no))

(* Decisions

   A removable stage is computed where it is read unless one of the rules below
   keeps it stored. The walk decides each stage after those its value reads, so
   the costs are of the value as the kernels that read it would compute it. *)

(* The nodes that inlining a stage may compute again: the nodes of its value
   that its ranges reach, which the inlining copies, times the copies its reads
   make beyond the one storing computes. Taken as operations, it also bounds
   what computing a value again at each output of a reduction may add
   ([reread]), and what several kernels computing a value of one element do
   ({!store_shared}). Copies compound: [k] values each reading the one before at
   two positions are [2^k] copies of the first. Bounded so, the kernels of a
   program grow at most linearly in it. *)
let inline_budget = 360.

(* The most times a device whose points run in parallel may compute each element
   of an expansion inlined, and the work of an element up to which it may
   compute it that often: about where storing it, once at 4 bytes an element,
   and reading it again is as fast as decoding it at each read. A Q4_K weight's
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
  shares : share list; (* Its reads, and the copies they make. *)
  cover : float; (* The times they compute each element, in all. *)
  outputs : float;
      (* The outputs at which a reduction reads it again, 0 if none does. *)
  value : t;
  computed : t list; (* The nodes its value computes. *)
  inputs : inputs; (* What they read. *)
}

let candidate (reads : reads) st x shares =
  let computed, inputs = computed_and_inputs (nth x 0) in
  {
    st;
    shares;
    cover = cover shares;
    outputs = outputs reads.across st;
    value = nth x 0;
    computed;
    inputs;
  }

(* A value of more than three storages, its values of one element counted each
   where its reads compute its elements again, since each is work to repeat, and
   together where they do not, is inlined only where every reader is
   stored as it is and its reads compute each of its elements at most once in
   all, none in a reduction: inlined, it then loads no storage more often than
   storing it does, and the storages it brings change no decision taken for a
   reader, which could be pushed past the limit and stored in its place, once
   for each reader. *)
let reads_many (reads : reads) c =
  let elements =
    if is_broadcast c.st then c.inputs.elements else Int.min 1 c.inputs.elements
  in
  c.inputs.storages + elements > 3
  && not
       ((not (is_broadcast c.st))
       && c.cover <= 1.
       && stored_readers reads.readers c.st)

let runs_transcendental c =
  List.exists (fun u -> Op.Set.mem (op u) transcendental) c.computed

(* An expansion, a value that reads storage, runs no reduction and holds more
   bytes than it reads, as a decode of packed weights does, costs its work once
   and its held bytes twice stored, written and read again, and inlined its work
   at each time its reads compute an element, reading fewer bytes. On a device
   whose points run in parallel it is inlined where its reads compute each
   element at most [expansion_copies] times in all, and at most
   [expansion_copies] times [expansion_work] operations: the copies its reads
   make, each at the outputs a reduction reads it again at and, gathered, at its
   reads' cover, times the [work] of an element. *)
let expands sums c ~work ~held ~read =
  (not (List.exists (fun u -> op u = Op.Reduce) c.computed))
  && (not (runs_transcendental c))
  && read > 0. && held > read
  &&
  let gathered = if Float.is_finite c.cover then Float.max c.cover 1. else 1. in
  on_copies sums c.shares (fun copies ->
      let n = copies *. Float.max 1. c.outputs *. gathered in
      n <= expansion_copies && n *. work <= expansion_copies *. expansion_work)

(* Inlined where it is broadcast, the value is computed again for each element
   of the ranges it does not vary along: one that runs a transcendental
   operation, or does at least the work of tolk's exponential inside its ranges,
   as rune's restatement of nx's exponential does, stays stored, unless its
   device runs a kernel's points in parallel, as a GPU's threads, and each point
   computes it once. There a kernel computes it once a thread, or once for the
   loops that only broadcast it, which costs far less than the launch storing it
   does. The work test is left to the budget for a read that runs in a sum that
   selects one trip, whose copies count at the selected index. *)
let recomputed sums c ~at_once ~work =
  is_broadcast c.st
  && (runs_transcendental c
     || work >= float_of_int (transcendental_work ())
        && not (List.for_all (fun s -> selects sums s.read) c.shares))
  && not (at_once && c.cover <= 1. && c.outputs <= 0.)

(* Whether the stage [x], the stage [st] of the graph [reads] was taken from
   over the sources decided before it, is stored. *)
let stays_stored ~cores (reads : reads) st x =
  let shares = Tbl.listed reads.shares st in
  (not (read_at_one_index ~across:reads.across st shares))
  &&
  let c = candidate reads st x shares in
  reads_many reads c || reduces_storage c.computed
  ||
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
    match Heuristic.find_cores cores x with
    | Some c -> c.at_once
    | None -> false
  in
  (* A view of storage, whose index computes only positions, is loaded where it
     is read however many copies its reads make: stored, it would be a copy of
     storage its readers can load in place. *)
  let view = op c.value = Op.Index && not (List.exists does_work c.computed) in
  let exceeds copies =
    (copies -. 1.) *. float_of_int (weight inside) > inline_budget
  in
  (* The budget bounds an expansion's copies at distinct indices, the code its
     inlining adds: a read counts once there, whatever its trips. *)
  if at_once && (not view) && expands reads.sums c ~work ~held ~read then
    exceeds (float_of_int (List.length c.shares))
  else
    let reloads = is_broadcast st && several_storages c.inputs in
    (* Read by every output of a reduction, as a matrix-vector product reads its
       vector, the value would be computed again for each output and each of its
       storages loaded again. *)
    let read_by_outputs =
      reloads
      && List.exists (fun s -> read_by_every_output reads.sums s.read) c.shares
    in
    (* Read in a reduction again at outputs its index does not count, as a
       product's tiles along its output columns read its rows, the value would
       be computed again at each such tile and each of its storages loaded
       again; stored, a tile loads one. Storing costs a launch, which the
       schedule does not price: a value whose whole work is within the budget is
       inlined, since computing it again adds to each output of its reader no
       more than an inlining may add, as a decode step's rotated query. *)
    let reread =
      reloads && (not view) && c.outputs > 0. && held <= read
      && elements *. work > inline_budget
    in
    recomputed reads.sums c ~at_once ~work
    || read_by_outputs || reread
    || ((not view) && on_copies reads.sums c.shares exceeds)

(* [x] with its sources that compute stored before it where it reads as many
   storages as a kernel takes ({!Setting.max_kernel_buffers}). [storages] holds
   those each node asked for reads: a stage that stays stored is one. Nothing a
   back edge repeats can be stored before it: {!Rangeify} refuses a kernel of
   one that takes too many. *)
let limit_storages fresh storages x =
  let limit = Setting.value Setting.max_kernel_buffers in
  let computes u = is_elementwise u || op u = Op.Stack in
  let rec read u =
    match Tbl.find_opt storages u with
    | Some bufs -> bufs
    | None ->
        let loaded = is_loaded u || is_variable u in
        let bufs = if loaded then [ u ] else read_by (src_without_body u) in
        Tbl.replace storages u bufs;
        bufs
  and read_by us = dedup_nodes (List.concat_map read us) in
  if
    limit = 0
    || not (computes x && (not (in_backedge x)) && List.length (read x) >= limit)
  then x
  else
    let source s =
      if computes s && not (is_virtual s) then
        stage_apart ?device:(device x) fresh s
      else s
    in
    replace x ~src:(List.map source (src x))

(* Leaves the nodes of its context whole. *)
let pm_not_simple =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.v ~op:Op.Set.all ~name:"x" ())
          (fun simple m ->
            if Tbl.mem simple (m "x") then raise Bottom_up_gate else None);
      ])

(* [x] simplified down to the nodes of [simple], which are simple already.
   Inlining a value gives its arithmetic the indices it is read at, and its
   reader the value: read at [i = 256 * o + k], [i % 2] is [k % 2]. *)
let pm_to_simple =
  let after = Pattern_matcher.with_ctx Shape.symbolic in
  Around_sources { before = pm_not_simple; after }

let simplify simple x =
  let stands () =
    List.for_all (Tbl.mem simple) (src x)
    && Option.is_none (Pattern_matcher.rewrite Shape.symbolic () x)
  in
  if stands () then x
  else graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:simple x pm_to_simple

(* [tsink] with the stages of several elements that cost less computed where
   they are read computed there. *)
let fuse_elements ~cores fresh tsink =
  let reads = reads tsink in
  let inlined = Tbl.create 16 and storages = Tbl.create 16 in
  let simple = Tbl.create 64 in
  let rebuilt u x =
    match op u with
    | Op.Range -> Option.value (Tbl.find_opt reads.loops u) ~default:x
    | Op.Stage when is_removable u && stage_ranges u <> [] ->
        if not (stays_stored ~cores reads u x) then Tbl.replace inlined u ();
        x
    | Op.Index when Tbl.mem inlined (nth u 0) ->
        inline (nth x 0) (List.tl (src x))
    | _ -> limit_storages fresh storages x
  in
  rebuild
    (fun u x ->
      let y = rebuilt u x in
      let y = if y == u then y else simplify simple y in
      Tbl.replace simple y ();
      y)
    tsink

(* Values of one element

   A value of no range is stored once, in one element, or computed in each
   kernel that reads it. *)

(* [tsink] with each value of one element that reduces storage and that a
   broadcast reads stored: each element of the broadcast would reduce it again.
   A value of one element that reduces nothing is computed where it is read, so
   a broadcast of it reads its sources as often. *)
let store_broadcast tsink =
  let broadcast = Tbl.create 8 in
  let visit st =
    if is_scalar_stage st && (is_broadcast st || Tbl.mem broadcast st) then begin
      Tbl.replace broadcast st ();
      let read = region (nth st 0) in
      if not (List.exists (fun u -> op u = Op.Reduce) read) then
        List.iter
          (fun s -> if is_scalar_stage s then Tbl.replace broadcast s ())
          (List.concat_map src read)
    end
  in
  List.iter visit (List.rev (toposort ~calls:Skip tsink));
  let store u x =
    if Tbl.mem broadcast u && reduces_storage (region (nth x 0)) then
      stored_scalar x
    else x
  in
  if Tbl.length broadcast = 0 then tsink else rebuild store tsink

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

(* Whether the scalar stage [st], which [kernels] read, is stored. The work of a
   reduction grows with what it reads, and each kernel may combine a float sum's
   terms in its own order, which would give its readers different bits. For any
   other, [k] kernels compute [(k - 1) n] nodes again, of the [n] of its
   value. *)
let stored_once kernels st =
  let computed = region (nth st 0) in
  let computes u =
    (is_elementwise u || op u = Op.Reduce) && Option.is_some (device u)
  in
  let copies = List.length kernels - 1 in
  copies > 0
  && (List.exists (fun u -> op u = Op.Reduce) computed
     || float_of_int (copies * weight (List.filter computes computed))
        > inline_budget)

(* [tsink] with each stage of one element stored or computed in its readers'
   kernels. Decided from the kernels down: one that is not stored is computed in
   its readers' kernels, and so are those it reads, so that a chain of values
   that [m] kernels read at [m] steps is stored once in a while. *)
let store_shared tsink =
  let nodes = toposort ~calls:Skip tsink in
  let computed_in = Tbl.create 64 and stored = Tbl.create 8 in
  let at u = Option.value (Tbl.find_opt computed_in u) ~default:[] in
  let visit k u =
    let at_sources =
      match op u with
      | Op.After when runs_inside u -> at u
      | Op.Sink | Op.Call | Op.After -> []
      | (Op.End | Op.Store) when at u = [] -> [ k ]
      | Op.Stage when is_scalar_stage u ->
          if stored_once (at u) u then begin
            Tbl.replace stored u ();
            [ k ]
          end
          else at u
      | Op.Stage -> [ k ]
      | _ -> at u
    in
    if at_sources <> [] then
      List.iter
        (fun s -> Tbl.replace computed_in s (union_kernels at_sources (at s)))
        (dedup_nodes (src u))
  in
  let decided u x =
    if Tbl.mem stored u then stored_scalar x
    else if is_scalar_stage u then nth x 0
    else x
  in
  if not (List.exists is_scalar_stage nodes) then tsink
  else begin
    List.iteri visit (List.rev nodes);
    rebuild decided tsink
  end

let fuse ~cores fresh tsink =
  store_broadcast tsink |> fuse_elements ~cores fresh |> store_shared
