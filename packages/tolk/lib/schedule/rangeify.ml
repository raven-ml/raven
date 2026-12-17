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
let is_range_of_size u = op u = Op.Range && op (nth u 0) <> Op.Const

let opts u =
  match arg u with
  | Bufferize o -> o
  | _ -> invalid_arg "a stage needs its buffer's options"

(* Whether the stage [b] stays as it is: no pass removes it or narrows it. *)
let kept_whole b =
  match (opts b).keep with Whole | Argument -> true | Removable | Broadcast -> false

let sorted_ranges rs = List.sort_uniq compare_range_arg rs

let rec zip l0 l1 =
  match (l0, l1) with x :: r0, y :: r1 -> (x, y) :: zip r0 r1 | _ -> []

(* Cleanups *)

let transcendental = ops Op.[ Exp2; Log2; Sin; Pow ]

(* Whether an axis dies is only known once an expand to its left is seen. *)
let cleanup_dead_axes b =
  let value = nth b 0 in
  (* An after is storage: its ranges say how consumers read it. *)
  if kept_whole b || op value = Op.After then None
  else
    let axes = zip (shape b) (List.tl (src b)) in
    let dead rng =
      op rng = Op.Const
      || (op rng = Op.Range && not (Nodes.mem rng (ranges value)))
    in
    if List.exists (fun (_, r) -> is_range_of_size r) axes then None
    else if not (List.exists (fun (_, r) -> dead r) axes) then None
    else
      let live = List.filter (fun (_, r) -> not (dead r)) axes in
      let reshape = List.map (fun (s, r) -> if dead r then Int 1 else s) axes in
      Some
        (expand
           (Shape.reshape (replace b ~src:(value :: List.map snd live)) reshape)
           (shape b))

let pm_gate_substitute =
  Pattern_matcher.v
    (fun () -> [
      rule_ctx (Upat.v ~op:Op.Set.all ~name:"b" ()) (fun ctx m ->
          let rs = ranges (m "b") in
          if Tbl.to_seq_keys ctx |> Seq.exists (fun r -> Nodes.mem r rs) then
            None
          else raise Bottom_up_gate);
    ])

(* The value [src] of the stage [buf] at the index [idx], which replaces the
   stage's ranges. A constant range is not replaced. *)
let inlined src buf idx =
  let replaced =
    List.filter
      (fun (k, _) -> op k <> Op.Const)
      (zip (List.tl (Ops.src buf)) (List.tl (Ops.src idx)))
  in
  substitute ~calls:Skip ~pass:Fixed_point ~extra_pm:pm_gate_substitute src
    replaced

(* Whether [x] reads storage, searched until the first read: a stage's value
   is new to the graph a question is asked of, so a memo over its whole slice
   would be built for one question. *)
let storage x =
  let reads_storage n =
    match op n with Op.Param | Op.Stage | Op.After -> true | _ -> false
  in
  let gate n = if reads_storage n then raise_notrace Exit else true in
  match toposort ~calls:Skip ~gate x with _ -> false | exception Exit -> true

(* Whether the sum [red] over one range is computed at one trip
   ({!Simplify.load_collapse}) as its kernel holds it: with its reads of stages
   a later pass may inline whose values read no storage, as a range's positions
   do, computed in place and simplified as the cleanups simplify them, so that a
   selection by one of them compares with the range itself. Only the part of
   the sum that runs in its range is rebuilt: each value it reads from outside
   stands for a variable bounded as that value is. *)
let collapses red =
  match src red with
  | [ u; r ] when op r = Op.Range ->
      let inside x = Nodes.mem r (ranges x) in
      let included = toposort ~calls:Skip ~gate:inside u in
      let local = Tbl.create 64 in
      List.iter (fun x -> Tbl.replace local x ()) included;
      let index_function x =
        op x = Op.Index
        && op (nth x 0) = Op.Stage
        && not (kept_whole (nth x 0))
        && not (storage (nth (nth x 0) 0))
      in
      let subs = Tbl.create 16 in
      let stand_for s =
        if
          not
            (Tbl.mem local s || Tbl.mem subs s || op s = Op.Const
           || op s = Op.Range
            || Op.Set.mem (op s) Op.Set.defines)
        then
          let name = Printf.sprintf "in%d" (Tbl.length subs) in
          Tbl.replace subs s (variable ~dtype:(dtype s) name (vmin s) (vmax s))
      in
      List.iter
        (fun x ->
          if index_function x then
            Tbl.replace subs x (inlined (nth (nth x 0) 0) (nth x 0) x)
          else List.iter stand_for (src x))
        included;
      (* Over the variables, a reduction nested in the sum can rewrite without
         end, as an int64 fold of rune's over a padded window does; it raises
         [Invalid_argument], and the sum then counts its trips. *)
      (match
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
          (substitute ~calls:Skip ~pass:Fixed_point u
             (List.of_seq (Tbl.to_seq subs)))
          (After_sources
             (Pattern_matcher.concat
                [ Shape.symbolic; Simplify.pm_reduce_simplify ]))
      with
      | exception Invalid_argument _ -> false
      | body ->
          Option.is_some (Simplify.load_collapse (replace red ~src:[ body; r ])))
  | _ -> false

(* The product of the largest sizes of the ranges among [rs], a float since it
   can pass [max_int]. *)
let extent rs =
  let size n r =
    if op r <> Op.Range then n
    else n *. Dtype.Value.to_float (vmax (nth r 0))
  in
  List.fold_left size 1. rs

(* The ranges the indices [xs] run in, each once. *)
let read_ranges xs =
  let add r rs = if List.memq r rs then rs else r :: rs in
  List.fold_left (fun rs x -> Nodes.fold add (ranges x) rs) [] xs

(* Whether [x] reads [r] through floor divisions and remainders by positive
   constants alone, each dividing the size of what it is applied to:
   [(r / 16) mod 4] of a range of 1024. *)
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
type share = { no : float; yes : float; sum : Ops.t option; cover : float }

(* The copies of the reads over an axis: [lo] and [hi] their sums over the
   answers of the tests they leave pending, [cover] the sum of their covers.
   [shares] holds the reads latest first; every sum adds them earliest first,
   the order of the reads, so a sum with no test pending is the same float
   whatever is asked. *)
type axis_copies = {
  lo : float;
  hi : float;
  shares : share list;
  cover : float;
}

(* The copies the read [idx] of the stage [buf] makes of the stage's value once
   inlined: one, or one per trip of the reductions its index runs in, as a
   running sum's windows of [w] compute each element they read [w] times. A
   trip is counted only where it computes an element again, which storing would
   save, so the count is at most the trips of the index per element: a sum that
   reads each element once computes each once. A read whose index runs in no
   reduction, as a broadcast through an expand, a reshape or padding, copies
   the value once. Trips in padding count, since only the inlined value's loads
   are gated there. A sum that selects one trip, where an index equals its
   range, is computed at that index alone ({!Simplify.load_collapse}), once for
   each point of the ranges the index runs in: its range counts as those
   ranges, the ranges its selecting conditions read besides it, as a read at
   the selected index would, and a factor over another range inside the sum
   broadcasts the selected value as it would that read. That holds but for a
   stage that reads no storage, which the sum's test sees as its
   value ({!collapses}), as a one-hot gather's positions. A coordinate the
   value does not vary along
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

   [selected r] is the ranges the sum over [r] is computed at when it selects
   one trip, if a reduction closes [r], and [collapses r] whether that sum is
   computed at one trip. A read of one
   such range leaves the test pending, with its copies either way, for the
   stage's decision to ask only where the answer changes it; a read of several
   asks it now. With the copies come the ranges of the sums the read runs in
   that may select one trip. *)
let read_copies ~reduced ~selected ~collapses buf idx =
  let live =
    List.filter
      (fun (r, _) -> op r = Op.Range && Nodes.mem r (ranges (nth buf 0)))
      (zip (List.tl (src buf)) (List.tl (src idx)))
  in
  let rs = read_ranges (List.map snd live) in
  let elements = extent (List.map fst live) in
  let chained (_, x) =
    match Nodes.to_list (ranges x) with
    | [ r ] ->
        x != r && op (nth r 0) = Op.Const && (not (reduced r)) && digit_of r x
    | _ -> false
  in
  let pure, others = List.partition chained live in
  let digits = read_ranges (List.map snd pure) in
  let counted = read_ranges (List.map snd others) in
  let digit d = List.memq d digits in
  let reuse = Float.max 1. (extent digits /. extent (List.map fst pure)) in
  (* The copies and the cover when the sums over the ranges of [collapsing] are
     computed at one trip, each range then counting as its sum's
     [selected]. *)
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
    let reduce = List.filter reduced read in
    let shared =
      if List.exists digit counted then 1.
      else if List.exists (fun (_, o) -> List.exists digit o) collapsing then 1.
      else reuse
    in
    if elements <= 0. then (1., 0.)
    else
      let cover = extent read /. elements /. shared in
      ( Float.max 1. (Float.min (extent reduce) cover),
        if reduce = [] then cover else Float.infinity )
  in
  (* A value that reads no storage is seen as itself by the test of a sum
     that selects one trip, which then compares the index it selects with
     the range: its reads count the sum's own trips, as one that does not
     select, so that it is inlined as that test assumes. *)
  let sums =
    List.filter_map (fun r -> Option.map (fun o -> (r, o)) (selected r)) rs
  in
  let sums = if sums <> [] && not (storage (nth buf 0)) then [] else sums in
  let known (c, cover) = { no = c; yes = c; sum = None; cover } in
  let share =
    match sums with
    | [] -> known (count [])
    | [ ((r, _) as sum) ] ->
        let no, c0 = count [] and yes, c1 = count [ sum ] in
        let cover = Float.max c0 c1 in
        if no = yes then known (no, cover) else { no; yes; sum = Some r; cover }
    | _ -> known (count (List.filter (fun (r, _) -> collapses r) sums))
  in
  (share, List.map fst sums)

(* A range's axis: its type and identity, which name it while the cleanups
   rebuild the nodes around it. *)
let axis r = (axis_type r, axis_id r)

(* Whether some stage of [tsink] has a range of the axis [a], and every read of
   each such stage is computed in a value stored as it is, which no decision
   inlines: one that a store, the sink or a stage kept whole holds. A read is
   computed in the value of the nearest stage, store or sink above it. The
   axes of a stage's ranges name it while the cleanups rebuild it, its dead
   axes dropped. The graph's consumers are found at the first question, and
   each axis's answer once asked. *)
let stored_readers tsink =
  let parents =
    lazy
      (let parents = Tbl.create 256 in
       List.iter
         (fun u ->
           List.iter
             (fun s ->
               let ps = Option.value (Tbl.find_opt parents s) ~default:[] in
               Tbl.replace parents s (u :: ps))
             (src_without_body u))
         (toposort ~calls:Skip tsink);
       parents)
  in
  let parents_of v =
    Option.value (Tbl.find_opt (Lazy.force parents) v) ~default:[]
  in
  let stored stage =
    let seen = Tbl.create 16 in
    let rec up = function
      | [] -> true
      | v :: rest when Tbl.mem seen v -> up rest
      | v :: rest ->
          Tbl.replace seen v ();
          if v == tsink || op v = Op.Store then up rest
          else if op v = Op.Stage then kept_whole v && up rest
          else up (List.rev_append (parents_of v) rest)
    in
    let read p = op p = Op.Index && nth p 0 == stage && up (parents_of p) in
    List.for_all read (parents_of stage)
  in
  let memo = Hashtbl.create 8 in
  fun a ->
    match Hashtbl.find_opt memo a with
    | Some b -> b
    | None ->
        let over u =
          op u = Op.Stage
          && List.exists
               (fun r -> op r = Op.Range && axis r = a)
               (List.tl (src u))
        in
        let found, all =
          Tbl.fold
            (fun u _ (found, all) ->
              if over u then (true, all && stored u) else (found, all))
            (Lazy.force parents) (false, true)
        in
        Hashtbl.replace memo a (found && all);
        found && all

(* The copies the reads of the stages of a graph make of their values once
   inlined ({!read_copies}): [by_axis] those of the stages over each range axis.
   Reads at several distinct indices copy the value at each. The axes of a
   stage's ranges are its own and name it while the cleanups rebuild it on its
   rewritten value. [reduce_axes] holds the axes of the ranges a reduction
   closes, with the reduction, [selections] the ranges each reduction's sum is
   computed at when it selects one trip, and [collapsed] whether it does, each
   once asked. [stored] tells, by an axis of their ranges, whether the readers
   of the stages are stored as they are ({!stored_readers}). [across] holds, by
   the axes of the ranges of the stages that a reduction reads again at outputs
   their reads do not count, the most such outputs ({!mark_across}). [threads]
   holds the devices whose kernels run their points at once. *)
type reads = {
  by_axis : (Axis_type.t * int list, axis_copies) Hashtbl.t;
  reduce_axes : (Axis_type.t * int list, Ops.t) Hashtbl.t;
  selections : (Axis_type.t * int list, Ops.t list) Hashtbl.t;
  collapsed : (Axis_type.t * int list, bool) Hashtbl.t;
  stored : Axis_type.t * int list -> bool;
  across : (Axis_type.t * int list, float) Hashtbl.t;
  threads : Ops.device list;
}

(* Whether the range [r] is one a reduction of the graph [reads] was taken from
   closes. *)
let reduced reads r = op r = Op.Range && Hashtbl.mem reads.reduce_axes (axis r)

(* The ranges the sum over [r] is computed at when it selects one trip, if [r]
   is a range that a reduction of the graph [reads] was taken from closes:
   those its conditions that compare [r] with a value of other ranges read
   besides it, from which the index it selects is computed, or, with no such
   condition, every range it runs in. A condition of [r] alone, as a padding
   gate's, selects nothing.
   [where (ids (j) = e) (v (e, d) * y (m)) 0] summed over [e] is computed at
   [v (ids (j), d)], once a point of [j] and [d]: [y (m)] broadcasts it along
   [m], as it would a read at that index. *)
let selected reads r =
  if op r <> Op.Range then None
  else
    let k = axis r in
    match Hashtbl.find_opt reads.selections k with
    | Some s -> Some s
    | None ->
        Option.map
          (fun red ->
            let inside x = Nodes.mem r (ranges x) in
            let conditions =
              List.filter_map
                (fun x ->
                  let c = nth x 0 in
                  let others =
                    Nodes.fold (fun y found -> found || y != r) (ranges c) false
                  in
                  if op x = Op.Where && inside c && others then Some c
                  else None)
                (toposort ~calls:Skip ~gate:inside (nth red 0))
            in
            let s =
              if conditions = [] then
                Nodes.fold (fun x rs -> x :: rs) (ranges red) []
              else List.filter (fun x -> x != r) (read_ranges conditions)
            in
            Hashtbl.replace reads.selections k s;
            s)
          (Hashtbl.find_opt reads.reduce_axes k)

(* Whether the sum over [r], a range that a reduction of the graph [reads] was
   taken from closes, is computed at one trip ({!Simplify.load_collapse}). *)
let collapsed reads r =
  let k = axis r in
  match Hashtbl.find_opt reads.collapsed k with
  | Some c -> c
  | None ->
      let c = collapses (Hashtbl.find reads.reduce_axes k) in
      Hashtbl.replace reads.collapsed k c;
      c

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

(* The ranges of the stage [b]. *)
let stage_ranges b = List.filter (fun r -> op r = Op.Range) (List.tl (src b))

(* The most outputs at which a reduction reads the stage [b] again
   ({!mark_across}), if one does: the least over the axes of its ranges, as
   stages over one range share that axis. *)
let across reads b =
  let rs = stage_ranges b in
  if rs = [] then None
  else
    List.fold_left
      (fun n r ->
        match (n, Hashtbl.find_opt reads.across (axis r)) with
        | Some n, Some o -> Some (Float.min n o)
        | _ -> None)
      (Some Float.infinity) rs

(* The outputs of the reduction [red] at which it reads again the read [u] of a
   stage, in its value and on its data path, if it does: [u] runs along a range
   [red] closes, whose sum does not select one trip, and [red]'s outputs run
   along ranges [u] does not, the extent of those. A product's tiles along its
   output columns read its rows so: each tile computes them again. *)
let reread_across reads red u =
  let read = read_ranges (List.tl (src u)) in
  let closed = List.tl (src red) in
  let outputs =
    Nodes.fold
      (fun o os ->
        if op o = Op.Range && not (List.memq o read) then o :: os else os)
      (ranges red) []
  in
  if
    outputs <> []
    && List.exists (fun r -> List.memq r closed && not (collapsed reads r)) read
  then Some (extent outputs)
  else None

(* Whether the value [v] runs a reduction that reads storage: such a stage
   stays stored ({!remove_bufferize}), so the reads in its value run at its
   own elements, however often it is read. The walk stops at stages and at
   storage after its writes. *)
let reduces_storage v =
  let inside x = x == v || not (List.mem (op x) Op.[ Stage; After ]) in
  List.exists
    (fun x ->
      op x = Op.Reduce
      && op_in_backward_slice_with_self ~calls:Skip (nth x 0)
           Op.[ Param; Stage; After ])
    (toposort ~calls:Skip ~gate:inside v)

(* The nodes the value [v] computes, and the number of buffers it reads: its
   walk stops at storage after its writes and at stages stored to global
   memory, each a buffer, and does not enter stores. *)
let computed_and_buffers v =
  let accessed = Tbl.create 8 in
  let access u = Tbl.replace accessed u () in
  let gate x =
    match op x with
    | Op.After ->
        access (buf_uop x);
        false
    | Op.Stage when (opts x).addrspace = Dtype.Global ->
        access x;
        false
    | Op.Store -> false
    | Op.Param ->
        access x;
        true
    | _ -> true
  in
  let computed = toposort ~calls:Skip ~gate v in
  (computed, Tbl.length accessed)

(* Whether every output of a reduction reads the stage [buf] at [idx], as a
   matrix-vector product reads its vector: the index runs only along ranges
   that reductions close. *)
let read_by_every_output reads buf idx =
  (opts buf).keep = Broadcast
  &&
  let read = read_ranges (List.tl (src idx)) in
  read <> [] && List.for_all (reduced reads) read

(* The axes of the stages a reduction reads again at outputs their reads do not
   count ({!reread_across}), into [across] with the most such outputs. Once such
   a stage is inlined, a read in its value is read again with it, at its
   outputs, as the stage it reads is inlined in turn: so is each stage read on
   the data path of the value of a marked stage that may be inlined, through an
   index that runs over at least as many points as the stage holds, as a read of
   every element does. A stage stays stored, so its reads run once, when it is
   kept whole, reduces storage, or reads more than one buffer, counted on the
   graph before the cleanups, and every output of a reduction reads it at each
   of its reads ({!remove_bufferize}): inlining a stage it reads brings that
   stage's buffers, at least one where a mark matters. A read of fewer points,
   as of a row of a running count, reads only those again. *)
let mark_across reads nodes =
  (* Whether marking [b] at [outputs] raised a count. *)
  let mark b outputs =
    List.fold_left
      (fun grew r ->
        let k = axis r in
        match Hashtbl.find_opt reads.across k with
        | Some o when o >= outputs -> grew
        | _ ->
            Hashtbl.replace reads.across k outputs;
            true)
      false (stage_ranges b)
  in
  List.iter
    (fun red ->
      if op red = Op.Reduce then
        List.iter
          (fun u ->
            Option.iter
              (fun outputs -> ignore (mark (nth u 0) outputs))
              (reread_across reads red u))
          (data_reads (nth red 0)))
    nodes;
  let every = Tbl.create 16 in
  List.iter
    (fun u ->
      if op u = Op.Index && op (nth u 0) = Op.Stage then
        let b = nth u 0 in
        let all = Option.value (Tbl.find_opt every b) ~default:true in
        Tbl.replace every b (all && read_by_every_output reads b u))
    nodes;
  let stays_stored c =
    kept_whole c
    || reduces_storage (nth c 0)
    || Tbl.find_opt every c = Some true
       && snd (computed_and_buffers (nth c 0)) > 1
  in
  let stages =
    List.filter (fun c -> op c = Op.Stage && not (stays_stored c)) nodes
  in
  let whole u b =
    extent (read_ranges (List.tl (src u))) >= extent (stage_ranges b)
  in
  (* A count only grows, to one of finitely many, so the spread ends. *)
  let rec spread () =
    let grew = ref false in
    List.iter
      (fun c ->
        Option.iter
          (fun outputs ->
            List.iter
              (fun u ->
                let b = nth u 0 in
                if b != c && stage_ranges b <> [] && whole u b && mark b outputs
                then grew := true)
              (data_reads (nth c 0)))
          (across reads c))
      stages;
    if !grew then spread ()
  in
  spread ()

(* The reads of the stages of [tsink]. A read through a stack is not counted: by
   now every stage has a device, so the cleanups never turn it into a read of
   the stage. *)
let stage_reads ~threads tsink =
  let by_axis = Hashtbl.create 16 and seen = Tbl.create 64 in
  let reduce_axes = Hashtbl.create 16 in
  let count c r =
    if op r = Op.Range then
      let k = axis r in
      let a =
        Option.value
          (Hashtbl.find_opt by_axis k)
          ~default:{ lo = 0.; hi = 0.; shares = []; cover = 0. }
      in
      Hashtbl.replace by_axis k
        {
          lo = a.lo +. Float.min c.no c.yes;
          hi = a.hi +. Float.max c.no c.yes;
          shares = c :: a.shares;
          cover = a.cover +. c.cover;
        }
  in
  (* Each node is pushed once, outside call bodies, in no order. *)
  let push stack u =
    if Tbl.mem seen u then stack
    else begin
      Tbl.replace seen u ();
      u :: stack
    end
  in
  let rec gather nodes = function
    | [] -> nodes
    | u :: rest ->
        if op u = Op.Reduce then
          List.iter
            (fun r ->
              if op r = Op.Range then Hashtbl.replace reduce_axes (axis r) u)
            (List.tl (src u));
        gather (u :: nodes) (List.fold_left push rest (src_without_body u))
  in
  let nodes = gather [] (push [] tsink) in
  let reads =
    {
      by_axis;
      reduce_axes;
      selections = Hashtbl.create 16;
      collapsed = Hashtbl.create 16;
      stored = stored_readers tsink;
      across = Hashtbl.create 16;
      threads;
    }
  in
  mark_across reads nodes;
  List.iter
    (fun u ->
      if op u = Op.Index && op (nth u 0) = Op.Stage then begin
        let buf = nth u 0 in
        let c, _ =
          read_copies ~reduced:(reduced reads) ~selected:(selected reads)
            ~collapses:(collapsed reads) buf u
        in
        List.iter (count c) (List.tl (src buf))
      end)
    nodes;
  reads

(* The least over the axes of the stage [buf]'s ranges of the copies [f] takes
   of each axis's reads: each read of a stage counts at every axis of its
   ranges, and other stages can share an axis or one a symbolic size names, so
   the least count bounds the stage's copies from above. *)
let least_copies f reads buf =
  let least n r =
    if op r <> Op.Range then n
    else
      match Hashtbl.find_opt reads.by_axis (axis r) with
      | None -> Float.min n 0.
      | Some a -> Float.min n (f a)
  in
  List.fold_left least Float.infinity (List.tl (src buf))

(* The copies of a least count [n]: a stage of no ranges, whose least is
   infinite, is read at one index, once. *)
let copies_of n = if n = Float.infinity then 1. else Float.max n 1.

(* The copies of the stage [buf], asking the tests its reads leave pending on
   an axis only where the bounds of that axis differ. *)
let stage_copies reads buf =
  let share c =
    match c.sum with Some r when collapsed reads r -> c.yes | _ -> c.no
  in
  let exact a =
    if a.lo = a.hi then a.lo
    else List.fold_right (fun c n -> n +. share c) a.shares 0.
  in
  copies_of (least_copies exact reads buf)

(* The least and most copies of the stage [buf] over the answers of the tests
   its reads leave pending, if the copies are finite: a sum of reads and a least
   of sums grow with each read's copies. A read of an infinite extent over
   infinitely many elements counts NaN copies and makes both bounds NaN; a
   finite [hi] rules it out. *)
let stage_bounds reads buf =
  let hi = least_copies (fun a -> a.hi) reads buf in
  if not (Float.is_finite hi) then None
  else
    let lo = least_copies (fun a -> a.lo) reads buf in
    Some (copies_of lo, copies_of hi)

(* Whether the read [idx] of the stage [buf] runs in a sum that selects one
   trip ({!collapsed}), where the budget counts the value's copies at the
   selected index ({!read_copies}). *)
let read_selected reads buf idx =
  let _, sums =
    read_copies ~reduced:(reduced reads) ~selected:(selected reads)
      ~collapses:(collapsed reads) buf idx
  in
  List.exists (collapsed reads) sums

(* The nodes that inlining a stage may compute again: the nodes of its value
   that its ranges reach, which the inlining copies, times the copies its reads
   make beyond the one storing computes. Taken as operations, it also bounds
   what computing a value again at each output of a reduction may add
   ({!remove_bufferize}'s [reread]). *)
let inline_budget = 360.

(* The most times a device whose points run at once may compute each element of
   an expansion inlined ({!remove_bufferize}), and the work of an element up to
   which it may compute it that often: about where storing it, once at 4 bytes
   an element, and reading it again is as fast as decoding it at each read. A
   Q4_K weight's decode does 46 operations an element. Inlined, a decoded Q4_K
   matrix of 4096 by 4096 read by 32 to 64 float32 rows on an RTX 5000 Ada took
   15-56% less time than stored, by 96 rows 15% more, and by 128 to 512 1.5 to
   2.6 times as long; with the matrix past the GPU's L2, 64 rows took less time
   inlined and 128 more. A heavier element is computed proportionally fewer
   times. *)
let expansion_copies = 64.
let expansion_work = 46.

(* The nodes of [computed] that inlining [buf] copies: those inside its ranges,
   which the substitution of the read's indices rebuilds. *)
let copied_nodes buf computed =
  let rs = List.filter (fun r -> op r = Op.Range) (List.tl (src buf)) in
  let inside x =
    let xs = ranges x in
    List.exists (fun r -> Nodes.mem r xs) rs
  in
  List.filter inside computed

(* Whether [x] does work. Positions are weak integers and their comparisons
   on no device; a node on a device, as a position loaded from storage, or of
   another type does work. *)
let does_work x =
  let positional =
    Option.is_none (device x)
    && List.exists (Dtype.equal (dtype x)) Dtype.[ Weak_int; Bool ]
  in
  (Op.Set.mem (op x) Op.Set.elementwise || List.mem (op x) Op.[ Reduce; Call ])
  && not positional

(* The operation counts of the spelled forms below, computed once; domains
   that race compute the same counts. *)
let threefry_ops = Atomic.make (-1)
let exp2_ops = Atomic.make (-1)

(* What a node weighs, for the operations the scheduler keeps whole and code
   generation spells out after it: a Threefry as its spelled form
   ({!threefry_work}), a transcendental operation as tolk's float32
   exponential ({!transcendental_work}); a multiply-add as its product and its
   sum; any other node as one. *)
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

(* The work of tolk's Threefry-2x32 ({!Decomp_op.threefry2x32}), spelled as
   code generation spells it, after its last symbolic pass. *)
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
let copied buf computed = weight (copied_nodes buf computed)

(* Whether a reduction reads the stage [buf] again at outputs its reads do
   not count ({!mark_across}). *)
let read_across reads buf = Option.is_some (across reads buf)

(* The bytes the loads among [computed] read from storage: of each buffer, the
   most points one of its loads runs over, at most its size, at its type. A
   lower bound where loads read disjoint parts. *)
let read_bytes computed =
  let per = Tbl.create 8 in
  let load x =
    let b = nth x 0 in
    let b = if op b = Op.After then buf_uop b else b in
    let storage =
      match op b with
      | Op.Param | Op.Buffer -> true
      | Op.Stage -> (opts b).addrspace = Dtype.Global
      | _ -> false
    in
    if storage then
      let n = extent (read_ranges (List.tl (src x))) in
      let n = Float.min n (float_of_int (max_numel b)) in
      let bytes = n *. float_of_int (Dtype.itemsize (dtype b)) in
      let old = Option.value (Tbl.find_opt per b) ~default:0. in
      Tbl.replace per b (Float.max old bytes)
  in
  List.iter (fun x -> if op x = Op.Index then load x) computed;
  Tbl.fold (fun _ b n -> n +. b) per 0.

(* The bytes the stage [buf] of the value [v] holds, at the type it is stored
   at: a widening's narrow source ({!bufferize_to_store}). *)
let held_bytes buf v =
  let dt =
    if (not (kept_whole buf)) && widens v then commit_dtype (nth v 0)
    else commit_dtype buf
  in
  extent (stage_ranges buf) *. float_of_int (Dtype.itemsize dt)

(* A buffer stored only to be read through movements is removed: the indices of
   the read are expressed in terms of the stored value's. *)
let remove_bufferize ~reads src buf idx =
  if List.compare_lengths (Ops.src buf) (Ops.src idx) <> 0 then
    invalid_arg "an index of a stage has one index per range";
  if
    not
      (List.for_all
         (fun x -> op x = Op.Range || op x = Op.Const)
         (List.tl (Ops.src buf)))
  then invalid_arg "a stage's ranges are ranges or constants";
  (* A user's materialisation is never removed. *)
  if kept_whole buf then None
  else
    (* The cost: the buffers the value reads, and whether a reduction reads
       one. *)
    let computed, buffers = computed_and_buffers src in
    let reduces = List.filter (fun x -> op x = Op.Reduce) computed in
    (* Inlined where it is broadcast, the value is computed again for each
       element of the ranges it does not vary along: one whose computing runs
       a transcendental operation, or does at least the work of tolk's
       exponential inside its ranges, as rune's restatement of nx's
       exponential does, stays stored, unless its device runs a kernel's
       points at once, as a GPU's threads, and each point computes it once.
       There a kernel computes it once a thread, or once for the loops that
       only broadcast it, which costs each thread the work of one element, far
       less than the launch storing it costs. A thread computes it again in
       turn where its reads compute an element more than once, at each trip of
       a reduction, as each output of a product computes every element it
       reads, or at more positions than it holds, as gathers read a table, or
       where a reduction reads again a stage that may inline it
       ([read_across]): there it stays stored. A stage it is inlined into is
       weighed with its work, or, read at several indices, bounded by the
       budget below. The work test is not taken for this read where it runs in
       a sum that selects one trip, whose copies the budget below counts at
       the selected index. Its producers are already stored or inlined, so the
       walk sees what inlining would compute. *)
    let at_once =
      match (opts buf).device with
      | Some d -> List.mem d reads.threads
      | None -> false
    in
    let runs_transcendental =
      List.exists (fun x -> Op.Set.mem (op x) transcendental) computed
    in
    let recomputes =
      (opts buf).keep = Broadcast
      && (runs_transcendental
         || work (copied_nodes buf computed) >= transcendental_work ()
            && not (read_selected reads buf idx))
      && ((not at_once)
         || (not (least_copies (fun a -> a.cover) reads buf <= 1.))
         || read_across reads buf)
    in
    (* Read by every output of a reduction, as a matrix-vector product reads its
       vector, the value would be computed again for each output and each of its
       buffers loaded again: one that reads more than one buffer stays
       stored. *)
    let read_by_every_output =
      read_by_every_output reads buf idx && buffers > 1
    in
    (* Inlined, the value is copied to each position it is read at, and
       computed again at each trip of a reduction over a window. Its producers
       are inlined already, so the copies compound: [k] values each reading the
       one before at two positions are [2^k] copies of the first. A value whose
       copies beyond the first exceed the budget stays stored, so that an
       inlining adds at most the budget to the work of its readers, and to
       their code, which each copy at a distinct index adds to and a trip does
       not; the kernels of a program then grow at most linearly in it. A view
       of storage, a read whose index computes only positions, is loaded where
       it is read however many copies its reads make: stored, it would be a
       copy of storage its readers can load in place ({!does_work}). *)
    let view = op src = Op.Index && not (List.exists does_work computed) in
    (* Read in a reduction again at outputs its index does not count, as a
       product's tiles along its output columns read its rows, the value would
       be computed again at each such tile and each of its buffers loaded
       again; stored, a tile loads one buffer. One that reads more than one
       buffer, does work and holds no more bytes than it reads stays stored, at
       every read: inlined at one, it would bring its buffers to the
       reductions that read the stages it reads. Storing costs a launch, which
       the schedule does not price: one whose whole work, its elements times
       the work of each, is within the budget below is inlined, since computing
       it again adds to each output of its reader no more than an inlining
       may add, as a decode step's rotated query. *)
    let reread =
      (opts buf).keep = Broadcast
      && buffers > 1
      && (not view) && read_across reads buf
      && held_bytes buf src <= read_bytes computed
      && extent (stage_ranges buf)
         *. float_of_int (work (copied_nodes buf computed))
         > inline_budget
    in
    (* The copied nodes are among the computed ones, so most values are under
       the budget before their copies are counted. *)
    let exceeds =
      let n = float_of_int (weight computed) in
      let copied = lazy (float_of_int (copied buf computed)) in
      fun c ->
        n *. (c -. 1.) > inline_budget
        && Lazy.force copied *. (c -. 1.) > inline_budget
    in
    let copies () =
      (* [exceeds] grows with the copies: where the bounds agree, no pending
         test is asked. *)
      match stage_bounds reads buf with
      | Some (lo, hi) when exceeds lo = exceeds hi -> exceeds lo
      | _ -> exceeds (stage_copies reads buf)
    in
    (* An expansion, a value that reads storage, runs no reduction and holds
       more bytes than it reads, as a decode of packed weights does, costs its
       work once and its held bytes twice stored, written and read again, and
       inlined its work at each time its reads compute an element, reading fewer
       bytes. On a device whose points run at once it is inlined where its reads
       compute each element at most [expansion_copies] times in all, and at most
       [expansion_copies] times [expansion_work] operations: the copies its
       reads make ({!stage_copies}), each at the outputs a reduction reads it
       again at ({!across}) and, gathered, at its reads' cover, times the work
       of an element. The work test, the reads again at outputs and the times a
       read computes each element, which store a value otherwise, are these
       bounds' to weigh. One that runs a transcendental operation stays stored
       as before, and the budget still bounds its copies at distinct indices,
       the code its inlining adds: a read counts once there, whatever its
       trips. *)
    let expansion () =
      at_once && (not view) && reduces = [] && (not runs_transcendental)
      &&
      let read = read_bytes computed in
      read > 0.
      && held_bytes buf src > read
      &&
      let across = Option.value (across reads buf) ~default:1. in
      (* A gather outside a reduction counts one copy a read and computes each
         element its cover's times; inside one the cover is infinite and the
         trips count. *)
      let gathered =
        let c = least_copies (fun a -> a.cover) reads buf in
        if Float.is_finite c then Float.max c 1. else 1.
      in
      let w = float_of_int (work (copied_nodes buf computed)) in
      let within c =
        let n = c *. across *. gathered in
        n <= expansion_copies && n *. w <= expansion_copies *. expansion_work
      in
      (* [within] falls as the copies grow: where the bounds agree, no pending
         test is asked. *)
      match stage_bounds reads buf with
      | Some (lo, hi) when within lo = within hi -> within lo
      | _ -> within (stage_copies reads buf)
    in
    let indices () =
      exceeds
        (copies_of
           (least_copies
              (fun a -> float_of_int (List.length a.shares))
              reads buf))
    in
    (* A value that reads more than three buffers stays stored, unless every
       reader is stored as it is and its reads compute each of its elements at
       most once in all, none in a reduction: inlined, it loads no buffer more
       often than storing it does, and no decision is taken for its readers
       that the buffers it brings could change. A reader that is a stage to
       decide could be pushed past the limit by them and stored in its place,
       once for each reader. A [Broadcast] stage is computed again along the
       ranges its index does not count, or at the positions its gathers read
       again, and stays stored. *)
    let limited =
      buffers > 3
      && not
           ((opts buf).keep = Removable
           && least_copies (fun a -> a.cover) reads buf <= 1.
           && List.for_all
                (fun r -> op r <> Op.Range || reads.stored (axis r))
                (List.tl (Ops.src buf)))
    in
    let stored =
      limited
      ||
      if expansion () then indices ()
      else
        recomputes || read_by_every_output || reread || ((not view) && copies ())
    in
    if stored then None
    else
      (* A call returns no value here: a reduction reaches one only through the
         [After] it orders, so the operations kept outside call bodies answer as
         a walk into them does. *)
      let reads_buffer r =
        op_in_backward_slice_with_self ~calls:Skip (nth r 0)
          Op.[ Param; Stage; After ]
      in
      let dead =
        List.exists
          (fun v -> op v = Op.Const && is_invalid v)
          (List.tl (Ops.src idx))
      in
      if List.exists reads_buffer reduces then None
      else if dead then
        (* A read at an invalid index is dead, and reads 0 as a load at one
           does. The value inlined there would keep the stage's ranges, which
           no index replaces and no kernel ends. *)
        Some (const_like idx (`Int Bigint.zero))
      else Some (inlined src buf idx)

let remove_noop_bufferize idx b2 =
  if not (List.equal ( == ) (List.tl (src idx)) (List.tl (src b2))) then None
  else
    match shape b2 with
    | [] -> Some (nth idx 0)
    | s -> Some (shrink (nth idx 0) (List.map (fun s -> Some (Int 0, s)) s))

let after_all_invalid after =
  let buf = buf_uop (nth after 0) in
  let all_invalid s =
    op s = Op.End
    &&
    let st = nth s 0 in
    let ended = ended_ranges s in
    op st = Op.Store
    && is_invalid (base (nth st 1))
    && buf_uop (nth st 0) == buf
    && List.for_all (fun r -> Nodes.mem r (ranges (nth st 0))) ended
    && resolve ~default:false
         (eq
            (List.fold_left (fun p r -> mul p (nth r 0)) (int 1) ended)
            (sint_to_uop (numel buf)))
  in
  List.for_all all_invalid (List.tl (src after))

let pm_const_buffer_folding =
  Pattern_matcher.append (with_ctx Prepare.pm_mops)
    (Pattern_matcher.v
       (fun () -> [
         rule (Upat.op Op.Stage ~name:"b") (fun m -> cleanup_dead_axes (m "b"));
         (* A stage of an index by the stage's own ranges is the storage. *)
         rule
           (Upat.f
              (Upat.op Op.Index ~name:"idx")
              Op.Stage ~allow_any_len:true ~name:"b2")
           (fun m -> remove_noop_bufferize (m "idx") (m "b2"));
         (* A constant needs no buffer, in either spelling. *)
         rule
           (Upat.f
              (Upat.or_casted (Upat.cvar "c"))
              Op.Stage ~allow_any_len:true ~name:"b")
           (fun m -> Some (const_like (m "b") (value (m "c"))));
         (* An index of a constant is the constant. *)
         rule
           (Upat.op Op.Index ~src:[ Upat.or_casted ~name:"c" (Upat.cvar "k") ])
           (fun m -> Some (m "c"));
         (* An index of storage whose every store is invalid is invalid. *)
         rule
           (Upat.op Op.Index ~name:"idx" ~allow_any_len:true
              ~src:[ Upat.op Op.After ~name:"after" ])
           (fun m ->
             if after_all_invalid (m "after") then
               Some (const_like (m "idx") `Invalid)
             else None);
       ]))

(* The store of [value] at [idx] of the stage [buf] of [src], into [src]'s
   storage. A user's materialisation is written as asked. *)
let destination src buf idx value =
  let dead () =
    List.exists
      (fun v -> op v = Op.Const && is_invalid v)
      (List.tl (Ops.src idx))
  in
  if (opts buf).keep = Whole || dead () then None
  else Some (store (inlined src buf idx) value)

let pm_remove_bufferize =
  Pattern_matcher.v
    (fun () -> [
      rule_ctx
        (Upat.f
           (Upat.f (var "src") Op.Stage ~allow_any_len:true ~name:"buf")
           Op.Index ~allow_any_len:true ~name:"idx")
        (fun reads m -> remove_bufferize ~reads (m "src") (m "buf") (m "idx"));
      (* A store writes its destination's storage. Indexing stages a view that
         several stores write through, as it stages any value its consumers
         index differently; kept, the stage would take the stores and the
         storage would hold what it held. So a stage a store writes through is
         inlined whatever its copies cost. *)
      rule
        (Upat.store
           (Upat.f
              (Upat.f (var "src") Op.Stage ~allow_any_len:true ~name:"buf")
              Op.Index ~allow_any_len:true ~name:"idx")
           [ var "v" ])
        (fun m -> destination (m "src") (m "buf") (m "idx") (m "v"));
      (* A store of a value into itself does nothing. *)
      rule (Upat.store (var "x") [ var "x" ]) (fun _ -> Some (v Op.Noop));
      rule
        (Upat.op Op.End ~allow_any_len:true ~src:[ Upat.op Op.Noop ~name:"x" ])
        (fun m -> Some (m "x"));
    ])

let strip_zero_offset_shrink x =
  match op x with
  | Op.Shrink -> (
      match marg x with
      | Shrink b when List.for_all (fun (s, _) -> Sint.equal s (Int 0)) b ->
          nth x 0
      | _ -> x)
  | _ -> x

(* A call's arguments that have consumers can be indexed; the call reads its
   storage. *)
let no_indexing_calls u =
  let arg x =
    match op x with
    | Op.Index -> nth x 0
    | Op.Shrink -> strip_zero_offset_shrink x
    | _ -> x
  in
  replace u ~src:(List.map arg (src u))

let pm_no_indexing_calls =
  Pattern_matcher.v
    (fun () -> [
      rule (Upat.op Op.Call ~name:"u") (fun m ->
          Some (no_indexing_calls (m "u")));
    ])

let loop_range r = Axis_type.equal (axis_type r) Axis_type.Loop

(* The kernel graph is what runs: it has no views, and a value's storage is the
   storage. A view that moves with a range is what a call in that range reads on
   each trip, and stays, as does a run of storage ({!Shape.run_of_storage}),
   which a call takes where it starts. *)
let pm_no_views =
  Pattern_matcher.v
    (fun () -> [
      rule
        (Upat.v
           ~op:(ops Op.[ Reshape; Shrink ])
           ~name:"v" ~allow_any_len:true
           ~src:
             [
               Upat.v
                 ~op:(Op.Set.union Op.Set.defines (ops [ Op.After ]))
                 ();
             ]
           ())
        (fun m ->
          let v = m "v" in
          if
            List.exists loop_range (Nodes.to_list (ranges v))
            || Shape.run_of_storage v
          then None
          else Some (nth v 0));
    ])

module Bufs = Set.Make (struct
  type t = Ops.t

  let compare = Ops.compare
end)

type limit_bufs_ctx = { buf_cache : Bufs.t Tbl.t; mutable range_idx : int }

(* [s] stored first, over fresh weak ranges of its ranges [kept], and read
   back at them ({!Indexing.stage_over}). *)
let stage ctx s kept =
  let fresh r =
    let n = ctx.range_idx in
    ctx.range_idx <- n + 1;
    replace r ~arg:(Range { axis_type = Axis_type.Weak; axis_id = [ n ] })
  in
  let ends = List.map fresh kept in
  index
    (Indexing.stage_over ~keep:Removable
       (substitute ~calls:Skip ~pass:Fixed_point s (List.combine kept ends))
       ends)
    kept

(* Whether [u] runs inside a loop a back edge repeats in a kernel, which a
   stage would split into a kernel per trip. *)
let in_backedge u =
  List.exists (fun r -> Dtype.equal (dtype r) Dtype.Void)
    (Nodes.to_list (ranges u))

(* Whether the effect [d] runs in the kernel being made: a range of it, a
   store, end or back edge under a range it leaves open, which no kernel of
   its own can run, or a state of storage over one. Another kernel's effect
   closes all its ranges. *)
let rec own_effect d =
  match op d with
  | Op.Range -> true
  | Op.Store | Op.End | Op.Backedge -> Nodes.cardinal (ranges d) > 0
  | Op.After -> List.exists own_effect (List.tl (src d))
  | _ -> false

let limit_bufs ctx root =
  let max_bufs = Setting.value Setting.max_kernel_buffers in
  (* Without a device, the node computes indices. *)
  if Option.is_none (device root) || max_bufs = 0 then None
  else
    (* A thread's storage is no buffer of the kernel's, and a state of
       storage the kernel makes is its storage's one buffer. *)
    let thread_storage u =
      match (op u, arg u) with
      | Op.Stage, Bufferize o -> o.addrspace = Dtype.Reg
      | _ -> addrspace u = Some Dtype.Reg
    in
    let visitor u =
      match (op u, src u) with
      | (Op.Stage | Op.After | Op.Param), _ when not (thread_storage u) ->
          if op u = Op.After && own_effect u then Bufs.singleton (buf_uop u)
          else Bufs.singleton u
      | _, [ s ] -> Tbl.find ctx.buf_cache s
      | _, srcs ->
          List.fold_left
            (fun acc s -> Bufs.union acc (Tbl.find ctx.buf_cache s))
            Bufs.empty srcs
    in
    (* One buffer is the output. *)
    let n = Bufs.cardinal (topovisit root visitor ctx.buf_cache) in
    if n <= max_bufs - 1 then None
    else if in_backedge root then
      invalid_arg
        (Printf.sprintf
           "a loop a back edge repeats runs in one kernel, and its trips read \
            %d buffers, with its output, past MAX_KERNEL_BUFFERS, %d: pass it \
            fewer buffers, or raise MAX_KERNEL_BUFFERS"
           (n + 1) max_bufs)
    else
      let each s =
        if Op.Set.mem (op s) Op.Set.elementwise && Option.is_some (device s)
        then stage ctx s (Nodes.to_list (ranges s))
        else s
      in
      Some (replace root ~src:(List.map each (src root)))

(* A store whose value reads its destination at another index than the one it
   writes stores a stage of the value over the ranges the store closes,
   [closed]: the store would overwrite elements the value reads. A stage or a
   store behind an [After] is read whole already. *)
let reads_of dst value =
  let gate u = not (op u = Op.Stage || op u = Op.After) in
  List.filter
    (fun u -> op u = Op.Index && buf_uop u == buf_uop dst)
    (toposort ~calls:Skip ~gate value)

let fix_store_hazard ctx ~closed dst value =
  let at = get_idx (nth dst 1) in
  if List.exists (fun u -> get_idx (nth u 1) != at) (reads_of dst value) then
    let kept =
      List.filter (fun r -> List.memq r closed) (Nodes.to_list (ranges value))
    in
    Some (store dst (stage ctx value kept))
  else None

(* An end's stores, each of its group's and of the ends it holds, with the
   hazards fixed over the ranges those ends close, [outer]'s and its own. *)
let rec fix_ended_hazards ctx ?(outer = []) e =
  let own = List.tl (src e) in
  let closed = outer @ own in
  let fix st =
    match (op st, src st) with
    | Op.Store, [ dst; value ] when op dst = Op.Index ->
        fix_store_hazard ctx ~closed dst value
    | Op.End, _ -> fix_ended_hazards ctx ~outer:closed st
    | _ -> None
  in
  let x = nth e 0 in
  let fixed =
    if is_group x then
      let stores = List.tl (src x) in
      let stores' =
        List.map (fun s -> Option.value (fix s) ~default:s) stores
      in
      if List.for_all2 ( == ) stores stores' then None
      else Some (replace x ~src:(nth x 0 :: stores'))
    else fix x
  in
  Option.map (fun x -> replace e ~src:(x :: own)) fixed

(* A store's hazard is fixed from its end, which closes its ranges, before
   the store is reached: an end is rewritten before its sources. A store no
   end holds closes no range, so its stage over none is exact. Indexing ends
   each store over the ranges its elements span
   ({!Indexing.bufferize_and_index}): directly, through the group of stores
   that share them ({!Indexing.end_shared}), or through the ends nested in an
   end, which {!fix_ended_hazards} walks; an end of no ranges is the store
   itself. The ranges such a store runs in are an enclosing loop's, as a
   loop of lanes' lane and trip, each of whose steps writes the store's one
   element once, after its value is read. *)
let pm_limit_bufs =
  Around_sources
    {
      before =
        Pattern_matcher.v (fun () -> [
            rule_ctx (Upat.op Op.End ~name:"e" ~allow_any_len:true)
              (fun ctx m -> fix_ended_hazards ctx (m "e"));
            rule_ctx
              (Upat.op Op.Store
                 ~src:[ Upat.op Op.Index ~name:"dst"; Upat.var "src" ])
              (fun ctx m ->
                fix_store_hazard ctx ~closed:[] (m "dst") (m "src"));
          ]);
      after =
        Pattern_matcher.v (fun () -> [
            rule_ctx
              (Upat.v ~op:(Op.Set.union Op.Set.binary Op.Set.ternary)
                 ~name:"root" ())
              (fun ctx m -> limit_bufs ctx (m "root"));
          ]);
    }

(* Buffers *)

(* A stage that an output of the graph stores whole, in the stage's order and
   type, into storage nothing else reads or writes is stored there: stored
   apart, the output would be a copy of it. A stage stored narrow keeps its
   own storage, which its readers read at half the bytes. [homes] maps the
   value of each such stage to its output's storage, and [copies] holds the
   stores of the copies spared. *)
type buffers = { slot : int ref; homes : t Tbl.t; copies : unit Tbl.t }

let buffers ~slot tsink =
  let ctx = { slot; homes = Tbl.create 4; copies = Tbl.create 4 } in
  let items = src tsink in
  let flat stage rs =
    Indexing.apply_movement_op [ numel stage ] (Reshape (shape stage)) rs
  in
  (* The store [st] of [stage], read at [rs], into [b] at [at], which the item
     [item] makes. *)
  let home item b st at stage rs =
    let value = nth stage 0 in
    let others () = Ops.sink (List.filter (fun o -> o != item) items) in
    if
      (op b = Op.Param || op b = Op.Buffer)
      (* A stage of storage ends that storage's writes and takes no home
         ({!bufferize_to_store}). *)
      && op value <> Op.After
      && (opts stage).addrspace = Dtype.Global
      && Option.equal String.equal (opts stage).device (device b)
      && max_numel stage = max_numel b
      && Dtype.equal (commit_dtype stage) (Ops.dtype b)
      && not ((not (kept_whole stage)) && widens value)
      && List.equal ( == ) at (flat stage rs)
      && (not (Tbl.mem ctx.homes value))
      && (not (reaches ~calls:Skip value b))
      &&
      (* Another item reads the stage: dropped, the copy would take with it
         the store of a stage no other item reads. *)
      let others = others () in
      reaches ~calls:Skip others stage && not (reaches ~calls:Skip others b)
    then begin
      Tbl.replace ctx.homes value b;
      Tbl.replace ctx.copies st ()
    end
  in
  let item u =
    match src u with
    | [ b; e ] when op u = Op.After -> (
        let st = if op e = Op.End then nth e 0 else e in
        match (op st, src st) with
        | Op.Store, [ dst; x ]
          when op dst = Op.Index
               && nth dst 0 == b
               && op x = Op.Index
               && op (nth x 0) = Op.Stage ->
            home u b st (List.tl (src dst)) (nth x 0) (List.tl (src x))
        | _ -> ())
    | _ -> ()
  in
  List.iter item items;
  ctx

let bufferize_to_store ctx x idx =
  let dtype = commit_dtype x in
  let rngs = sorted_ranges (Nodes.to_list (ranges idx)) in
  (match numel x with
  | Int n when (n > 0) [@mutate off "Prepare removes empty values"] -> ()
  | _ -> invalid_arg "a stage has no elements or a symbolic size");
  let value = nth x 0 in
  if op value = Op.After then
    (* The stores of the storage end over the stage's ranges, and the storage is
       read after them. *)
    let buf = base (buf_uop (nth value 0)) in
    let stores =
      List.filter
        (fun s -> op s = Op.Store && op (nth s 0) = Op.Index)
        (List.tl (src value))
    in
    if stores = [] then Some buf
    else
      let end_store st =
        let target = nth st 0 in
        (* A stage of an index stores through the underlying index. *)
        let target =
          if
            op (nth target 0) = Op.Stage && op (nth (nth target 0) 0) = Op.Index
          then nth (nth target 0) 0
          else target
        in
        if nth st 1 == target then None
        else
          let ends = sorted_ranges (Nodes.to_list (ranges target) @ rngs) in
          Some (end_ (store target (nth st 1)) ends)
      in
      (* The rebuilt write keeps its mark ({!Ops.after_disjoint}). *)
      match List.filter_map end_store stores with
      | [] -> Some buf
      | ends -> Some (v Op.After ~src:(buf :: ends) ~arg:(arg value))
  else
    match opts x with
    | { addrspace = Dtype.Global; device; _ } ->
        (* A value its kernels read widened from a narrower type is stored
           narrow, and each read widens it: the stores and reads move half the
           bytes of bfloat16 widened to float32, and a reader's float32 product
           of such values is one of bfloat16 values, which a tensor core
           multiplies. A value stored whole keeps its type. *)
        let home = Tbl.find_opt ctx.homes value in
        let value, dtype =
          if (not (kept_whole x)) && widens value then
            (nth value 0, commit_dtype (nth value 0))
          else (value, dtype)
        in
        let buf =
          match home with
          | Some t -> t
          | None ->
              let slot = !(ctx.slot) in
              incr ctx.slot;
              alloc ~slot ?device [ Int (max_numel x) ] dtype
        in
        let do_store =
          end_ (store (index buf [ idx ]) (cast value dtype)) rngs
        in
        Some (cast (after buf [ do_store ]) (Ops.dtype x))
    | _ -> None

(* A stage over several ranges is a stage over their flat index, reshaped. *)
let flatten_bufferize x =
  match src x with
  | [ _; _ ] -> None
  | value :: rngs ->
      let flat =
        Helpers.get_single_element
          (Indexing.apply_movement_op [ numel x ] (Reshape (shape x)) rngs)
      in
      let ret = reshape (replace x ~src:[ value; flat ]) (shape x) in
      if List.exists is_range_of_size rngs then
        let size r = if op r = Op.Const then Int 1 else Sym (nth r 0) in
        Some (shrink ret (List.map (fun r -> Some (Int 0, size r)) rngs))
      else Some ret
  | [] -> None

(* Whether an effect an After waits on does nothing: a noop, the empty stack
   that a group of stores leaves once each store is dropped, as a store of a
   value into itself is, or an end of one or an After of one on ranges
   alone. *)
let rec is_noop_after_dep x =
  (op x = Op.Noop && src x = []) [@mutate off "a noop has no sources"]
  || (op x = Op.Stack && src x = [])
  || (op x = Op.End || op x = Op.After)
     && is_noop_after_dep (nth x 0)
     && List.for_all (fun s -> op s = Op.Range) (List.tl (src x))

let remove_noop_afters x =
  match src x with
  | first :: deps ->
      let kept = List.filter (fun s -> not (is_noop_after_dep s)) deps in
      if List.compare_lengths kept deps = 0 then None
      else if kept = [] then Some first
      else Some (replace x ~src:(first :: kept))
  | [] -> None

let pm_add_buffers =
  Pattern_matcher.concat
    [
      with_ctx Prepare.pm_mops;
      Pattern_matcher.v
        (fun () -> [
          rule (Upat.op Op.Stage ~name:"x") (fun m -> flatten_bufferize (m "x"));
        ]);
      Pattern_matcher.v
        (fun () -> [
          rule_ctx
            (Upat.op Op.Stage ~name:"x" ~src:[ Upat.wild; Upat.var "idx" ])
            (fun ctx m -> bufferize_to_store ctx (m "x") (m "idx"));
          (* An index of a buffer through the weak cast added above indexes the
             buffer and casts the value read. This must run in the rewrite that
             adds the cast, or the expander expands the whole cast buffer into
             one vector. *)
          rule
            (Upat.op Op.Index ~name:"u" ~allow_any_len:true
               ~src:[ Upat.op Op.Cast ~dtype:Dtype.weaks ~src:[ var "buf" ] ])
            (fun m ->
              let u = m "u" in
              Some
                (cast (replace u ~src:(m "buf" :: List.tl (src u))) (dtype u)));
          (* So does an index of a narrow store through its widening. *)
          rule
            (Upat.op Op.Index ~name:"u" ~allow_any_len:true
               ~src:[ Upat.op Op.Cast ~src:[ Upat.op Op.After ~name:"buf" ] ])
            (fun m ->
              let u = m "u" in
              Some
                (cast (replace u ~src:(m "buf" :: List.tl (src u))) (dtype u)));
          (* A kernel's arguments lose their reshapes. *)
          rule (Upat.op Op.Call ~name:"k") (fun m ->
              let k = m "k" in
              Some
                (replace k
                   ~src:
                     (List.map
                        (fun x -> if op x = Op.Reshape then nth x 0 else x)
                        (src k))));
          (* A store that copies a stage into the storage holding it, and
             invalid writes, are dropped. *)
          rule_ctx (Upat.op Op.Store ~name:"s") (fun ctx m ->
              if Tbl.mem ctx.copies (m "s") then Some (v Op.Noop) else None);
          rule
            (Upat.op Op.Store
               ~src:[ Upat.wild; Upat.op Op.Const ~arg:(Const `Invalid) ])
            (fun _ -> Some (v Op.Noop));
          rule (Upat.op Op.After ~name:"x") (fun m ->
              remove_noop_afters (m "x"));
        ]);
    ]

(* An output that holds a stage loses the copy its item stored, and the item
   is left as the bare storage, its state before any write. The sink names
   instead the state the stage's store leaves, the one After over that
   storage, as nothing else writes it ({!buffers}). *)
let name_held ctx tsink =
  let held = Tbl.create 4 in
  Tbl.iter (fun _ b -> Tbl.replace held b ()) ctx.homes;
  if Tbl.length held = 0 then tsink
  else
    let stored = Tbl.create 4 in
    List.iter
      (fun u ->
        if op u = Op.After && Tbl.mem held (nth u 0) then begin
          (* [buffers] gives a home only to storage nothing else writes. *)
          assert (not (Tbl.mem stored (nth u 0)));
          Tbl.replace stored (nth u 0) u
        end)
      (toposort ~calls:Skip tsink);
    let name u = Option.value ~default:u (Tbl.find_opt stored u) in
    replace tsink ~src:(List.map name (src tsink))

(* Kernels *)

(* A kernel's storage, each with the argument its call passes, and its ranges,
   in the order the kernel reaches them. *)
type local_ctx = {
  map : t Tbl.t;
  mutable order : t list; (* The keys of [map], last first. *)
  params : t Tbl.t; (* The key of [map] standing for each state. *)
  joined : t list Tbl.t;
      (* What the joins the kernel reads a state through wait for, by key. *)
  ranges : (Axis_type.t * int list, unit) Hashtbl.t;
  mutable range_order : (Axis_type.t * int list) list; (* last first *)
}

let add_arg ctx buf value =
  if not (Tbl.mem ctx.map buf) then begin
    Tbl.replace ctx.map buf value;
    ctx.order <- buf :: ctx.order
  end

(* A kernel takes a parameter per state of storage it reads or writes, the
   argument its call passes being that state. Storage stands for the state it
   is; any other state of it, an {!Op.After}, for a node of its own, storage
   in a slot of no storage's, which [debuf] makes a parameter as it makes
   storage one. A kernel taking two states of one storage reads one before an
   overwrite it waits for: the schedule cuts it, and passes it a copy of that
   state. *)
let stand_in ctx state =
  match Tbl.find_opt ctx.params state with
  | Some p -> p
  | None ->
      let buf = buf_uop state in
      let p =
        match arg buf with
        | Param a when state != buf ->
            replace buf
              ~arg:(Param { a with slot = min_int + Tbl.length ctx.params })
        | _ -> buf
      in
      Tbl.replace ctx.params state p;
      add_arg ctx p state;
      p

(* Storage is a parameter of the kernel: its slot is set once the kernel's
   storage is all known, and its sources are not the kernel's. *)
let add_buf ctx buf =
  ignore (stand_in ctx buf);
  raise Bottom_up_gate

let debuf slot buf =
  let align, phase = storage_phase buf in
  let param =
    Shape.param ~shape:[ Int (max_numel buf) ] ?addrspace:(addrspace buf)
      ~phase ~align slot (dtype buf)
  in
  let ret = reshape param (List.map (fun n -> Int n) (max_shape buf)) in
  (* A buffer of symbolic shape is its greatest view, shrunk. *)
  if
    List.equal Sint.equal (List.map (fun n -> Int n) (max_shape buf)) (shape buf)
  then ret
  else shrink ret (List.map (fun s -> Some (Int 0, s)) (shape buf))

(* The state under the joins [u] reads through, and what they wait for. *)
let unjoin u =
  let rec go deps u =
    if is_join u then go (List.rev_append (List.tl (src u)) deps) (nth u 0)
    else (u, List.rev deps)
  in
  go [] u

(* A group of stores is no state of a buffer. A join is none either: the
   kernel reads the state under it, and its call's argument waits for what the
   join waits for. A state of a thread's or a workgroup's storage is one of
   the kernel's own, as that storage is, and so is a state that waits on the
   kernel's own effects or ranges, such as a lane's rows of storage its trips
   write: the kernel takes the storage, and the state orders its reads. *)
let handle_after ctx after =
  if
    List.mem (addrspace after) Dtype.[ Some Local; Some Reg ]
    || is_group after || own_effect after
  then None
  else if addrspace after = Some Dtype.Alu then
    invalid_arg
      "a value ordered after effects is stored outside a kernel: order the \
       store instead, listing the effects in the After that lists it"
  else
    let state, deps = unjoin after in
    let p = stand_in ctx state in
    if deps <> [] then
      Tbl.replace ctx.joined p
        (Option.value (Tbl.find_opt ctx.joined p) ~default:[] @ deps);
    Some p

let add_range ctx r =
  let key = (axis_type r, axis_id r) in
  if not (Hashtbl.mem ctx.ranges key) then begin
    Hashtbl.replace ctx.ranges key ();
    ctx.range_order <- key :: ctx.range_order
  end

(* A kernel's ranges are renumbered from 0 in the order it reaches them, so
   equal kernels dedupe. *)
let pm_renumber_range =
  Pattern_matcher.v
    (fun () -> [
      rule_ctx (Upat.op Op.Range ~name:"r") (fun numbers m ->
          let r = m "r" in
          let axis_type = axis_type r in
          Option.map
            (fun n ->
              replace r
                ~arg:(Range { axis_type; axis_id = n :: List.tl (axis_id r) }))
            (Hashtbl.find_opt numbers (axis_type, axis_id r)));
    ])

let to_define_global =
  Pattern_matcher.v
    (fun () -> [
      rule_ctx
        (Upat.v ~op:(ops Op.[ Buffer; Alloc ]) ~name:"buf" ())
        (fun ctx m ->
          let buf = m "buf" in
          match arg buf with
          | Param ({ addrspace = Dtype.Reg; _ } as p) ->
              (* A thread's storage is the kernel's own, and names no
                 device. *)
              if p.device = None then None
              else Some (replace buf ~arg:(Param { p with device = None }))
          | _ -> add_buf ctx buf);
      (* Only storage parameters get kernel-local slots; scalar parameters keep
         the slots of their enclosing call. *)
      rule_ctx (Upat.op Op.Param ~name:"buf") (fun ctx m ->
          let buf = m "buf" in
          if addrspace buf = Some Dtype.Alu then None else add_buf ctx buf);
      (* Scalar parameters are values, not buffers. *)
      rule_ctx
        (Upat.op Op.Index ~src:[ Upat.op Op.Param ~name:"v" ])
        (fun _ m ->
          if addrspace (m "v") = Some Dtype.Alu then Some (m "v") else None);
      rule_ctx (Upat.op Op.After ~name:"after") (fun ctx m ->
          handle_after ctx (m "after"));
      rule_ctx (Upat.op Op.Range ~name:"r") (fun ctx m ->
          add_range ctx (m "r");
          None);
    ])

(* Whether the store or end [x] is a kernel of its own: its ranges are all
   closed, and it is no loop around a call, which runs that call. *)
let is_kernel x =
  Nodes.cardinal (ranges x) = 0
  && not
       (op x = Op.End
       && op (nth x 0) = Op.Call
       && List.exists loop_range (List.tl (src x)))

(* [x] as a kernel of its own, a row kernel ({!Ops.kernel_info}) where it
   computes a reduction of a stage computed where it is read, one closing a
   range whose identity is in [rows], and, as the optimiser will see it, its
   layout fits on its device's [cores] ({!Heuristic.kernel_row}). A kernel a
   later step changed so that the layout no longer fits is left unmarked, to the
   optimiser's other rules. *)
let split_store (rows, cores) x =
  if not (is_kernel x) then None
  else
    let lctx =
      {
        map = Tbl.create 8;
        order = [];
        params = Tbl.create 8;
        joined = Tbl.create 8;
        ranges = Hashtbl.create 8;
        range_order = [];
      }
    in
    let ret =
      graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:lctx x
        (Before_sources
           (Pattern_matcher.append to_define_global
              (with_ctx Simplify.pm_flatten_range)))
    in
    let bufs = List.rev lctx.order in
    let ret =
      substitute ~calls:Skip ~pass:Once ret
        (List.mapi (fun slot b -> (b, debuf slot b)) bufs)
    in
    let numbers = Hashtbl.create 8 in
    List.iteri
      (fun n key -> Hashtbl.replace numbers key n)
      (List.rev lctx.range_order);
    let ret =
      graph_rewrite ~calls:Skip ~pass:Once ~ctx:numbers ret
        (After_sources pm_renumber_range)
    in
    (* Buffers can be on different devices here: the schedule compiles such
       kernels to copies. *)
    let args =
      List.map
        (fun b ->
          let a = Tbl.find lctx.map b in
          match Tbl.find_opt lctx.joined b with
          | Some deps -> after a (dedup_nodes deps)
          | None -> a)
        bufs
    in
    (* Its own nodes: those of the kernels it reads lie past an After. *)
    let own = toposort ~calls:Skip ~gate:(fun u -> op u <> Op.After) x in
    let inlined u =
      op u = Op.Reduce
      && List.exists
           (fun r -> op r = Op.Range && Hashtbl.mem rows (axis_id r))
           (List.tl (src u))
    in
    (* The kernel as the optimiser sees it, whose parameters name no device: the
       device is its store's. *)
    let fits () =
      match Option.bind (device x) (fun d -> List.assoc_opt d cores) with
      | Some c -> Option.is_some (Heuristic.kernel_row c ret)
      | None -> false
    in
    let row = List.exists inlined own && fits () in
    Some (call (sink ~kernel:(kernel_info ~row ()) [ ret ]) args)

let split_kernels =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx
          (Upat.v ~op:(ops Op.[ Store; End ]) ~name:"x" ())
          (fun ctx m -> split_store ctx (m "x"));
      ])

(* Cleanups for speed and runnability. *)
let pm_cleanups =
  Pattern_matcher.concat
    [
      with_ctx Shape.symbolic;
      with_ctx Simplify.pm_reduce_simplify;
      with_ctx pm_const_buffer_folding;
      pm_remove_bufferize;
    ]

(* Values that several kernels compute

   Each kernel computes the values it reads that are not stored, so a value of
   no range that [k] kernels read is computed [k] times. One that holds a
   reduction is stored once on each device where two of its kernels or more
   compute it, in one element: its work grows with what it reads, and each
   kernel may combine a float sum's terms in its own order, which would give the
   kernels that read it different bits. One without a reduction is stored when
   the nodes computed again past the first copy, [(k - 1) n] for the [n]
   computed nodes of its value, exceed [inline_budget], the bound that stages
   within a kernel keep: a value of [n] nodes that 3 kernels read is stored past
   180 nodes. A value of no device, computed from constants and positions alone,
   is stored as one rangeify stores, on the device of the kernels that read it,
   and computed in the kernel of a device where one kernel reads it. A value
   with ranges is computed in several kernels only through a range they share,
   which no kernel graph makes yet, and storing it would hold its extent alive
   between its kernels. *)

(* Where a kernel's walk of its values stops: storage, a later state, a stage
   stored whole and a call. *)
let kernel_boundary u =
  match op u with
  | Op.Stage -> (opts u).addrspace = Dtype.Global
  | Op.After | Op.Call -> true
  | o -> Op.Set.mem o Op.Set.defines

(* An elementwise operation or a reduction. *)
let computing u = Op.Set.mem (op u) Op.Set.elementwise || op u = Op.Reduce

(* A node that computes on a device. *)
let computes u = computing u && Option.is_some (device u)

(* A weak value has no storage: it takes the width of the values it meets,
   which differ between its readers. *)
let is_weak u = List.exists (Dtype.equal (dtype u)) Dtype.weaks

(* The kernels that compute a node: their count, exact up to [saturated], past
   [saturated - 1] of which any computed node passes the budget, and as many of
   their numbers, in increasing order; and for each device the numbers of its
   first two, the most that decide whether two kernels of the device compute the
   node. *)
type kernels = {
  ids : int list;
  count : int;
  pairs : (device option * int list) list;
}

let saturated = int_of_float inline_budget + 2
let no_kernels = { ids = []; count = 0; pairs = [] }

(* The first [cap] numbers of [a] and [b] together, increasing, and their
   count. *)
let merge cap a b =
  let rec go n acc a b =
    if n = cap then (n, acc)
    else
      match (a, b) with
      | [], [] -> (n, acc)
      | x :: a', [] | [], x :: a' -> go (n + 1) (x :: acc) a' []
      | x :: a', y :: b' ->
          if x = y then go (n + 1) (x :: acc) a' b'
          else if x < y then go (n + 1) (x :: acc) a' b
          else go (n + 1) (y :: acc) a b'
  in
  let n, acc = go 0 [] a b in
  (n, List.rev acc)

let union a b =
  if a == b || b.count = 0 then a
  else if a.count = 0 then b
  else
    let count, ids = merge saturated a.ids b.ids in
    let add pairs (d, ids) =
      match List.assoc_opt d pairs with
      | None -> (d, ids) :: pairs
      | Some ids' -> (d, snd (merge 2 ids ids')) :: List.remove_assoc d pairs
    in
    { ids; count; pairs = List.fold_left add a.pairs b.pairs }

(* The least [n] whose [(k - 1) n] passes the budget. *)
let past_budget k = (int_of_float inline_budget / (k - 1)) + 1

(* The computed nodes of [v]'s value, each as it weighs, counted to [cap] at
   most, its walk stopping at kernel boundaries and at the nodes [stop]
   accepts, which it returns. *)
let computed_nodes ~stop v cap =
  let seen = Tbl.create 64 in
  let rec go n below = function
    | [] -> (n, below)
    | _ when n >= cap -> (n, below)
    | x :: rest when Tbl.mem seen x -> go n below rest
    | x :: rest ->
        Tbl.replace seen x ();
        if x != v && stop x then go n (x :: below) rest
        else if x != v && kernel_boundary x then go n below rest
        else
          let n = if computes x then n + spelled x else n in
          go n below (List.rev_append (src x) rest)
  in
  go 0 [] [ v ]

(* Whether [v]'s value runs a reduction, its walk stopping where
   {!computed_nodes}' does. *)
let holds_reduce ~stop v =
  let seen = Tbl.create 64 in
  let rec go = function
    | [] -> false
    | x :: rest when Tbl.mem seen x -> go rest
    | x :: rest ->
        Tbl.replace seen x ();
        if x != v && (stop x || kernel_boundary x) then go rest
        else op x = Op.Reduce || go (List.rev_append (src x) rest)
  in
  go [ v ]

(* Whether each node holds a reduction, as {!holds_reduce} finds without stops,
   from one pass over [nodes], sources first. *)
let holding nodes =
  let holds = Tbl.create 256 in
  List.iter
    (fun x ->
      let below s = (not (kernel_boundary s)) && Tbl.mem holds s in
      if op x = Op.Reduce || List.exists below (src x) then
        Tbl.replace holds x ())
    nodes;
  holds

(* The values stored, with the kernels each is computed in and the devices it is
   stored on. One walk over [nodes], consumers first: a node is computed in the
   kernels of its consumers, a kernel computing its root, so its kernels are
   known when the walk reaches it. Each kernel lives on its root's device, a
   store to a disk on [home]. A candidate is a computed value of no range, not
   weak, of a device or holding a reduction ([holds]), that two kernels or more
   of one device compute. [choose x ~k ~fewest] says whether it is stored, [k]
   its kernels and [fewest] the fewest of its consumers' kernels. A value stored
   is a kernel of its own on each device where two of its kernels or more
   compute it, and the kernels of its other devices still compute it, so the
   values below it move with it. Under a node that is no candidate, as a weak
   value or a load several kernels share, the fewest kernels of its consumers
   pass down, so the value below it is weighed in its place. *)
let stored ~home ~holds ~choose nodes =
  let kernels = Tbl.create 256 and least = Tbl.create 256 in
  let where = Hashtbl.create 256 in
  let on x =
    match device x with
    | Some d when not (Helpers.is_disk_device d) -> Some d
    | _ -> home
  in
  let next = ref 0 in
  let fresh d =
    incr next;
    Hashtbl.replace where !next d;
    { ids = [ !next ]; count = 1; pairs = [ (d, [ !next ]) ] }
  in
  let push s ks k =
    if not (Op.Set.mem (op s) Op.Set.irreducible) then begin
      let cur = Option.value (Tbl.find_opt kernels s) ~default:no_kernels in
      Tbl.replace kernels s (union cur ks);
      match Tbl.find_opt least s with
      | Some m when m <= k -> ()
      | _ -> Tbl.replace least s k
    end
  in
  let chosen = ref [] in
  let visit x =
    if op x = Op.Stage && kernel_boundary x then push (nth x 0) (fresh (on x)) 1
    else if not (kernel_boundary x) then begin
      let ks =
        if (op x = Op.Store || op x = Op.End) && is_kernel x then fresh (on x)
        else Option.value (Tbl.find_opt kernels x) ~default:no_kernels
      in
      let k = ks.count in
      let fewest = Option.value (Tbl.find_opt least x) ~default:k in
      let eligible =
        computing x
        && (not (is_weak x))
        && Nodes.cardinal (ranges x) = 0
        && (Tbl.mem holds x || Option.is_some (device x))
      in
      let devices =
        if not eligible then []
        else
          List.filter_map
            (fun (d, ids) -> if List.length ids >= 2 then Some d else None)
            ks.pairs
      in
      let ks =
        if devices <> [] && choose x ~k ~fewest then begin
          chosen := (x, k, devices) :: !chosen;
          let off id = not (List.mem (Hashtbl.find where id) devices) in
          let ids = List.filter off ks.ids in
          let pairs =
            List.filter (fun (d, _) -> not (List.mem d devices)) ks.pairs
          in
          let rest = { ids; count = List.length ids; pairs } in
          List.fold_left (fun ks d -> union ks (fresh d)) rest devices
        end
        else ks
      in
      let passed = if eligible then ks.count else fewest in
      if ks.count > 0 then List.iter (fun s -> push s ks passed) (src x)
    end
  in
  List.iter visit nodes;
  List.rev !chosen

(* The candidates to weigh: each that some consumer computes in fewer kernels
   than it, and that holds a reduction or whose nodes, counted to storage, pass
   the budget. *)
let candidates ~home ~holds nodes =
  let never _ = false in
  let choose x ~k ~fewest =
    fewest < k
    && (Tbl.mem holds x
       || (k - 1) * fst (computed_nodes ~stop:never x (past_budget k))
          > int_of_float inline_budget)
  in
  List.map (fun (x, k, _) -> (x, k)) (stored ~home ~holds ~choose nodes)

(* The candidates [chosen], consumers first, without those that, down to the
   candidates kept below them, hold no reduction and whose nodes are within the
   budget: each is computed again in its kernels, whose count the candidates
   below it then take on. *)
let kept chosen =
  let keep = Tbl.create 64 and count = Tbl.create 64 in
  List.iter
    (fun (x, k) ->
      Tbl.replace keep x ();
      Tbl.replace count x k)
    chosen;
  List.iter
    (fun (y, _) ->
      let k = Tbl.find count y in
      let stop = Tbl.mem keep in
      let n, below = computed_nodes ~stop y (past_budget k) in
      if (k - 1) * n <= int_of_float inline_budget && not (holds_reduce ~stop y)
      then begin
        Tbl.remove keep y;
        List.iter
          (fun z -> Tbl.replace count z (Tbl.find count z + k - 1))
          below
      end)
    chosen;
  keep

(* [tsink] with each value that several kernels of a device compute and that
   holds a reduction or passes the budget stored once there, read by those
   kernels. The values kept are decided first; a second walk then gives each its
   devices from the kernels that compute it once the others are computed
   again. *)
let store_shared ctx tsink =
  let nodes = toposort ~calls:Skip tsink in
  let home = device tsink and holds = holding nodes in
  match candidates ~home ~holds (List.rev nodes) with
  | [] -> tsink
  | chosen ->
      let keep = kept chosen in
      let choose x ~k:_ ~fewest:_ = Tbl.mem keep x in
      let devices = Tbl.create 16 in
      List.iter
        (fun (x, _, ds) -> Tbl.replace devices x ds)
        (stored ~home ~holds ~choose (List.rev nodes));
      (* The stages of values of no device, with the devices they are stored on.
         A kernel of no device, which only a sink of no device has, keeps its
         stage on every device. *)
      let stores = ref [] and deviceless = ref false in
      let image = Tbl.create 64 in
      let rebuilt u =
        let srcs = src u in
        let srcs' =
          List.map
            (fun s -> Option.value (Tbl.find_opt image s) ~default:s)
            srcs
        in
        let u' =
          if List.for_all2 ( == ) srcs srcs' then u else replace u ~src:srcs'
        in
        let u' =
          match Tbl.find_opt devices u with
          | None -> u'
          | Some ds ->
              let s = stage ctx u' (Nodes.to_list (ranges u')) in
              if Option.is_none (device u) then begin
                deviceless := true;
                if not (List.mem None ds) then
                  stores := (nth s 0, List.filter_map Fun.id ds) :: !stores
              end;
              s
        in
        if u' != u then Tbl.replace image u u'
      in
      List.iter rebuilt nodes;
      let tsink = Option.value (Tbl.find_opt image tsink) ~default:tsink in
      if !deviceless then Indexing.fix_deviceless ~stores:!stores tsink
      else tsink

(* Parts stored mapped

   A value [d] that runs a reduction and that several kernels read is stored,
   and each reader reads it there. Where every reader reads a box of [d], the
   boxes pairwise disjoint, and a box is read through a map of it alone, [d] is
   stored with each such box holding its map's value,

   m = where in_1 (f_1 d) (where in_2 (f_2 d) d)

   and each map's readers read its box of [m], as does a box read raw. [d] then
   has one reader, at its own elements, and computes in [m]'s kernel, and each
   map runs there once an element of [d], where its readers would compute it
   again at each of their elements or store it apart.

   A map is the elementwise nodes of its box's shape computed from the box and
   constants alone, each a scalar or of the box's shape, read elsewhere through
   one node, of [d]'s type. [m] computes every map at every element of [d] and
   keeps its value only inside its box: an elementwise operation gives a value
   at every operand, a committed integer's quotient by [0] included. A box read
   otherwise, raw and through a map at once, or through a map that fails these,
   is read raw. *)

let elementwise u = Op.Set.mem (op u) Op.Set.elementwise

(* What the graph of [nodes], in order, holds: whether each node reads no array
   (constants, their stacks, as a movement's shape, and what moves or computes
   from them), and whether it runs a reduction of its own, the walk stopping
   where another kernel's work begins. *)
type graph_facts = { constant : Ops.t -> bool; reduces : Ops.t -> bool }

let graph_facts nodes =
  let constant = Tbl.create 256 and reduces = Tbl.create 256 in
  let holds t x = Option.value ~default:false (Tbl.find_opt t x) in
  let boundary x = List.mem (op x) Op.[ Stage; After; Store; Call; Copy ] in
  List.iter
    (fun u ->
      let leaf = op u = Op.Const in
      let moves =
        elementwise u || Op.Set.mem (op u) Op.Set.movement || op u = Op.Stack
      in
      Tbl.replace constant u
        (leaf || (moves && List.for_all (holds constant) (src u)));
      Tbl.replace reduces u
        (op u = Op.Reduce
        || ((not (boundary u)) && List.exists (holds reduces) (src u))))
    nodes;
  let reduces d = op d = Op.Reduce || List.exists (holds reduces) (src d) in
  { constant = holds constant; reduces }

(* The box the shrink [s] reads, each axis's start and end, where they are
   integers. *)
let box s =
  match marg s with
  | Shrink b ->
      List.fold_right
        (fun (lo, n) acc ->
          match (lo, n, acc) with
          | Int lo, Int n, Some acc -> Some ((lo, lo + n) :: acc)
          | _ -> None)
        b (Some [])
  | _ -> None

let disjoint a b = List.exists2 (fun (l, h) (l', h') -> h <= l' || h' <= l) a b

(* A box of a value, the shrink that reads it, and its map's nodes in order, the
   shrink first: the last is the node its readers read. *)
type part = { shrink : Ops.t; box : (int * int) list; nodes : Ops.t list }

let read_raw p = List.compare_length_with p.nodes 1 = 0
let read_node p = List.nth p.nodes (List.length p.nodes - 1)

(* The part of [d] the shrink [s] reads, raw unless it is read through a map
   alone. *)
let part g readers d s box =
  let inside = Tbl.create 8 in
  Tbl.replace inside s ();
  let order = ref [ s ] in
  let fits x = List.is_empty (shape x) || equal_shape (shape x) (shape s) in
  let joins c =
    (not (Tbl.mem inside c))
    && elementwise c
    && equal_shape (shape c) (shape s)
    && List.for_all
         (fun x -> Tbl.mem inside x || (g.constant x && fits x))
         (src c)
  in
  (* A node joins once every source it reads from the map is in it, so [order]
     lists each after its sources. *)
  let rec grow = function
    | [] -> ()
    | x :: rest ->
        let added = List.filter joins (readers x) in
        List.iter
          (fun c ->
            Tbl.replace inside c ();
            order := c :: !order)
          added;
        grow (added @ rest)
  in
  grow [ s ];
  let nodes = List.rev !order in
  let elsewhere x = List.exists (fun c -> not (Tbl.mem inside c)) (readers x) in
  let mapped =
    match List.filter elsewhere nodes with
    | [ f ] -> f != s && Dtype.equal (dtype f) (dtype d)
    | _ -> false
  in
  { shrink = s; box; nodes = (if mapped then nodes else [ s ]) }

(* The parts of [d], where it is stored mapped. *)
let mapped_parts g readers d =
  let rs = readers d in
  let shrink r =
    if op r = Op.Shrink && nth r 0 == d then
      Option.map (fun b -> (r, b)) (box r)
    else None
  in
  let boxes = List.filter_map shrink rs in
  let rec apart = function
    | [] -> true
    | (_, b) :: rest ->
        List.for_all (fun (_, b') -> disjoint b b') rest && apart rest
  in
  if
    List.compare_length_with rs 2 < 0
    || List.compare_lengths boxes rs <> 0
    || (not (apart boxes))
    || not (g.reduces d)
  then None
  else
    let parts = List.map (fun (s, b) -> part g readers d s b) boxes in
    if List.for_all read_raw parts then None else Some parts

(* The padding that places the part [p] in [d]. *)
let padding d p =
  List.map2 (fun (lo, hi) n -> Some (Int lo, Sint.(n - Int hi))) p.box (shape d)

(* The constant [c], a scalar or of the part [p]'s shape, at [d]'s shape: a
   scalar, which broadcasts, as it is; a scalar broadcast to [p]'s shape
   broadcast to [d]'s; any other [c] padded, its padding read only outside [p]'s
   box. *)
let widened d p c =
  let scalar u = List.is_empty (shape u) in
  if scalar c then c
  else if op c = Op.Expand && scalar (nth c 0) then expand (nth c 0) (shape d)
  else pad c (padding d p)

(* [d] with each mapped part's map in its box. *)
let mapped_value d parts =
  let over acc p =
    if read_raw p then acc
    else
      let image = Tbl.create 8 in
      Tbl.replace image p.shrink d;
      let at x =
        match Tbl.find_opt image x with Some y -> y | None -> widened d p x
      in
      List.iter
        (fun x -> Tbl.replace image x (replace x ~src:(List.map at (src x))))
        (List.tl p.nodes);
      let inside =
        pad ~value:(`Bool false)
          (const_like ~dtype:Dtype.Bool p.shrink (`Bool true))
          (padding d p)
      in
      where inside (Tbl.find image (read_node p)) acc
  in
  List.fold_left over d parts

let store_mapped sink =
  let nodes = toposort ~calls:Skip sink in
  let consumers = Tbl.create 256 in
  List.iter
    (fun u ->
      List.iter
        (fun x ->
          (* [u]'s sources come together, so a second read of [x] finds [u]
             first. *)
          match Tbl.find_opt consumers x with
          | Some (v :: _) when v == u -> ()
          | l -> Tbl.replace consumers x (u :: Option.value ~default:[] l))
        (src u))
    nodes;
  let readers x = Option.value ~default:[] (Tbl.find_opt consumers x) in
  let g = graph_facts nodes in
  (* Each part's read node, with its value, the part and the value's parts. *)
  let reads = Tbl.create 16 in
  List.iter
    (fun d ->
      Option.iter
        (fun parts ->
          List.iter
            (fun p -> Tbl.replace reads (read_node p) (d, p, parts))
            parts)
        (mapped_parts g readers d))
    nodes;
  if Tbl.length reads = 0 then sink
  else
    let image = Tbl.create 256 in
    let at x = Option.value ~default:x (Tbl.find_opt image x) in
    let values = Tbl.create 16 in
    let value d parts =
      match Tbl.find_opt values d with
      | Some v -> v
      | None ->
          let v = mapped_value (at d) parts in
          Tbl.replace values d v;
          v
    in
    let rebuilt u =
      match Tbl.find_opt reads u with
      | Some (d, p, parts) ->
          let bounds = List.map (fun (lo, hi) -> Some (Int lo, Int hi)) p.box in
          Tbl.replace image u (shrink (value d parts) bounds)
      | None ->
          let s = src u in
          let s' = List.map at s in
          if not (List.for_all2 ( == ) s s') then
            Tbl.replace image u (replace u ~src:s')
    in
    List.iter rebuilt nodes;
    at sink

(* Rows

   A stage that reduces rows, as a norm's sum of squares or a softmax's maximum,
   is computed where it is read when each kernel reading it, with it computed in
   place, is a row kernel whose layout fits ({!Heuristic.row}): the kernel's
   threads then share the row's reductions, computed once a row, where the stage
   would take a launch and a round trip through memory. Each round inlines the
   stages that read no stage inlined in the same round, so that a softmax's
   maximum first joins the stage of its sum, then both join the division. The
   ranges an inlined stage's reductions close are recorded in [rows]: the kernel
   that computes such a reduction, whichever pass placed it there, is a row
   kernel where its layout still fits ({!split_store}). Without optimisations
   ({!Setting.noopt}) a row kernel would reduce its row again at each output, so
   no stage is inlined. *)

(* The kernels reading [x], each once, as the stage or store of their value:
   [None] where [x] reaches one other than as its value, as through an index or
   a range's bound. *)
let readers parents =
  let memo = Tbl.create 256 in
  let rec go x =
    match Tbl.find_opt memo x with
    | Some r -> r
    | None ->
        Tbl.replace memo x None;
        let union a b = a @ List.filter (fun c -> not (List.memq c a)) b in
        let one p =
          match op p with
          | Op.Stage when nth p 0 == x -> Some [ p ]
          | Op.Store when nth p 1 == x -> Some [ p ]
          | Op.Reduce when nth p 0 == x -> go p
          | Op.Stage | Op.Store | Op.Reduce | Op.Index | Op.Range | Op.Call
          | Op.Sink | Op.After | Op.End ->
              None
          | _ -> go p
        in
        let r =
          List.fold_left
            (fun acc p ->
              match (acc, one p) with
              | Some a, Some b -> Some (union a b)
              | _ -> None)
            (Some []) (parents x)
        in
        Tbl.replace memo x r;
        r
  in
  go

let rec inline_rows ~cores ~rows tsink =
  let nodes = toposort ~calls:Skip tsink in
  let parents = Tbl.create 256 in
  List.iter
    (fun u ->
      List.iter
        (fun s ->
          Tbl.replace parents s
            (u :: Option.value (Tbl.find_opt parents s) ~default:[]))
        (src_without_body u))
    nodes;
  let parents x = Option.value (Tbl.find_opt parents x) ~default:[] in
  let readers = readers parents in
  let local v x = x == v || not (List.mem (op x) Op.[ Stage; After ]) in
  let reduces v =
    List.exists
      (fun x -> op x = Op.Reduce)
      (toposort ~calls:Skip ~gate:(local v) v)
  in
  let device st =
    Option.bind (opts st).device (fun d -> List.assoc_opt d cores)
  in
  (* The reads inlined this round, each with its value. *)
  let inlined_reads = Tbl.create 16 in
  let taken = ref [] in
  let with_reads v =
    let memo = Tbl.create 64 in
    let rec go x =
      match Tbl.find_opt inlined_reads x with
      | Some y -> y
      | None when not (local v x) -> x
      | None -> (
          match Tbl.find_opt memo x with
          | Some y -> y
          | None ->
              let y = replace x ~src:(List.map go (src x)) in
              Tbl.replace memo x y;
              y)
    in
    go v
  in
  let row c kernel =
    match op kernel with
    | Op.Stage ->
        Heuristic.row c (List.tl (src kernel)) (with_reads (nth kernel 0))
    | _ ->
        Heuristic.row c
          (List.tl (src (nth kernel 0)))
          (with_reads (nth kernel 1))
  in
  let try_stage st =
    let reads = parents st in
    let read p = op p = Op.Index && nth p 0 == st in
    let reads_taken =
      List.exists
        (fun x -> op x = Op.Index && List.memq (nth x 0) !taken)
        (toposort ~calls:Skip ~gate:(local (nth st 0)) (nth st 0))
    in
    match device st with
    | Some (c : Heuristic.cores)
      when c.at_once
           && (not (kept_whole st))
           && reads <> [] && List.for_all read reads && (not reads_taken)
           && reduces (nth st 0) -> (
        let kernels =
          List.fold_left
            (fun acc u ->
              match (acc, readers u) with
              | Some a, Some b ->
                  Some (a @ List.filter (fun k -> not (List.memq k a)) b)
              | _ -> None)
            (Some []) reads
        in
        match kernels with
        | None | Some [] -> ()
        | Some kernels ->
            List.iter
              (fun u -> Tbl.replace inlined_reads u (inlined (nth st 0) st u))
              reads;
            if List.for_all (fun k -> Option.is_some (row c k)) kernels then begin
              taken := st :: !taken;
              List.iter
                (fun u ->
                  if op u = Op.Reduce then
                    List.iter
                      (fun r ->
                        if op r = Op.Range then
                          Hashtbl.replace rows (axis_id r) ())
                      (List.tl (src u)))
                (toposort ~calls:Skip ~gate:(local (nth st 0)) (nth st 0))
            end
            else List.iter (Tbl.remove inlined_reads) reads)
    | _ -> ()
  in
  List.iter (fun x -> if op x = Op.Stage then try_stage x) nodes;
  if !taken = [] then tsink
  else
    let pm =
      Pattern_matcher.v (fun () ->
          [
            rule
              (Upat.f
                 (Upat.f (var "src") Op.Stage ~allow_any_len:true ~name:"buf")
                 Op.Index ~allow_any_len:true ~name:"idx")
              (fun m ->
                if List.memq (m "buf") !taken then
                  Some (inlined (m "src") (m "buf") (m "idx"))
                else None);
          ])
    in
    inline_rows ~cores ~rows
      (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
         (Before_sources pm))

let get_kernel_graph ~cores tsink =
  let threads =
    List.filter_map
      (fun (d, (c : Heuristic.cores)) -> if c.at_once then Some d else None)
      cores
  in
  let setting = Setting.value in
  let tsink = Indexing.run_rangeify ~cores (store_mapped tsink) in
  (* An argument of a call that another kernel reads is indexed by that
     kernel's ranges, which would reach every value that reads the call's
     results: a stage of such a value would index its storage by them. *)
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
      (After_sources pm_no_indexing_calls)
  in
  (* The identities of the ranges the reductions of stages computed where they
     are read close: a kernel computing one is a row kernel. *)
  let rows = Hashtbl.create 4 in
  let cleanups tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point
      ~ctx:(stage_reads ~threads tsink) tsink
      (After_sources pm_cleanups)
  in
  let tsink = cleanups tsink in
  let tsink =
    if setting Setting.noopt || not (setting Setting.rows) then tsink
    else
      let inlined = inline_rows ~cores ~rows tsink in
      if inlined == tsink then tsink else cleanups inlined
  in
  let ranges =
    List.filter (fun x -> op x = Op.Range) (toposort ~calls:Skip tsink)
  in
  let next_range =
    1 + List.fold_left (fun m r -> max m (List.hd (axis_id r))) (-1) ranges
  in
  let ctx = { buf_cache = Tbl.create 64; range_idx = next_range } in
  let tsink = store_shared ctx tsink in
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx tsink
      pm_limit_bufs
  in
  let slots =
    List.filter_map
      (fun x ->
        match (op x, arg x) with Op.Alloc, Param p -> Some p.slot | _ -> None)
      (toposort ~calls:Skip tsink)
  in
  let slot = ref (1 + List.fold_left max (-1) slots) in
  let held = buffers ~slot tsink in
  let tsink =
    name_held held
      (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:held tsink
         (Before_sources pm_add_buffers))
  in
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
      (After_sources pm_no_indexing_calls)
  in
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:(rows, cores) tsink
      (Before_sources split_kernels)
  in
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
      (After_sources pm_no_views)
  in
  if setting Setting.spec <> 0 then
    Spec.type_verify ~calls:Skip Spec.kernel_graph tsink;
  tsink
