(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Indexing

let closed u = List.tl (src u)
let sizes rs = List.map (fun r -> nth r 0) rs

(* The values the graph of [nodes] stores or may store. *)
let stored_values nodes =
  List.filter_map
    (fun u ->
      match op u with
      | Op.Store -> Some (nth u 1)
      | Op.Stage -> Some (nth u 0)
      | _ -> None)
    nodes

(* Reductions stored apart *)

let size x = Dtype.Value.to_int (vmax x) + 1

(* What the factor [u] of the product [r] reads of [r]'s output ranges: each
   range, or each of the digits ({!Indexing.digit}) it reads of one that merges
   rows with outputs, as a result stored flat does. *)
let outputs_of r u =
  let own o = Nodes.mem o (ranges u) && not (List.memq o (closed r)) in
  let within x =
    Option.is_none (digit x) && not (kernel_boundary x || op x = Op.Stage)
  in
  let read x = Option.map (fun o -> (o, x)) (digit x) in
  toposort ~calls:Skip ~gate:within u
  |> List.concat_map src |> dedup_nodes |> List.filter_map read
  |> List.filter (fun (o, _) -> own o)

(* The value the factor [u] reads, through stages that may be computed there. *)
let rec factor u =
  if op u = Op.Index && is_removable (nth u 0) then factor (nth (nth u 0) 0)
  else u

(* The points of the digits [us] that the digits [vs] do not read: one is apart
   from another of its range where they are its quotient and its remainder. *)
let alone us vs =
  let apart (o, x) (o', y) =
    o != o' || size x * size y <= Dtype.Value.to_int (vmax (nth o 0))
  in
  List.fold_left
    (fun n u -> if List.for_all (apart u) vs then n * size (snd u) else n)
    1 us

(* Whether the reduction [r] is a matrix product that one of [cores] computes:
   an addition of products, through at most one cast, whose factors each read a
   range of [r]'s output that the other does not, and a core that multiplies
   them into [r]'s type ({!Tc.takes}) fits its shape as the heuristic asks
   before it takes one ({!Heuristic.core_fits_shape}): its rows the ranges only
   one factor reads, its outputs those only the other reads, and its block the
   ranges [r] closes, a symbolic extent counting at its largest, each factor
   asked as it is or decoded ({!Stage.decoded}). *)
let core_product cores r =
  match (arg r, nth r 0) with
  | Reduce { op = Op.Add; _ }, x -> (
      let x = if op x = Op.Cast then nth x 0 else x in
      match src x with
      | [ a; b ] when op x = Op.Mul ->
          let da = outputs_of r a and db = outputs_of r b in
          let rows = alone da db
          and outputs = alone db da
          and block = Float.to_int (extent (closed r)) in
          let a = factor a and b = factor b in
          let decoded = (Stage.decoded a, Stage.decoded b) in
          rows > 1 && outputs > 1
          && List.exists
               (fun tc ->
                 Tc.takes tc ~acc:(dtype r) a b
                 && Heuristic.core_fits_shape tc ~decoded ~rows ~outputs ~block)
               cores
      | _ -> false)
  | _ -> false

(* The node a product [p] is stored as: the first narrowing cast its one reader
   reads it through, past casts and the addition of a value that computes no
   reduction, its initial value, or [p] itself where there is none. *)
let stored_as readers p =
  let rec up u =
    match readers u with
    | [ c ] when op c = Op.Cast ->
        if Dtype.itemsize (dtype c) < Dtype.itemsize (dtype u) then Some c
        else up c
    | [ c ] when op c = Op.Add ->
        let init = if nth c 0 == u then nth c 1 else nth c 0 in
        if op_in_backward_slice_with_self ~calls:Skip init [ Op.Reduce ] then
          None
        else up c
    | _ -> None
  in
  Option.value (up p) ~default:p

(* The matrix products of [nodes] stored apart from the others their kernels
   compute, of which neither reads the other: a core computes one product a
   kernel, and none inside a loop a back edge repeats. The first of a kernel
   stays. Each is kept whole: its one reader would take it back into its
   kernel. *)
let products ~cores nodes =
  let cores_of u =
    match Heuristic.find_cores cores u with Some c -> c.tensor | None -> []
  in
  let readers = readers nodes in
  let apart = Tbl.create 4 in
  let rec split value =
    let product u =
      op u = Op.Reduce
      && (not (in_backedge u))
      && match cores_of u with [] -> false | cs -> core_product cs u
    in
    let keep kept p =
      let reads = region p in
      let p' = stored_as readers p in
      if List.for_all (fun k -> List.memq k reads) kept then p :: kept
      else begin
        if not (Tbl.mem apart p') then begin
          Tbl.replace apart p' ();
          split p'
        end;
        kept
      end
    in
    ignore (List.fold_left keep [] (List.filter product (region value)))
  in
  List.iter split (stored_values nodes);
  apart

(* Adds to [apart] the reductions that a kernel of too few outputs to fill its
   device runs inside another's loop. There one thread or few run them, where
   apart each element of theirs is an output. On an RTX 5000 Ada the sum of the
   squared row sums of 2048 x 2048 takes 816 us inlined and 21 stored; on a host
   529 and 25.

   A kernel that fills its device keeps them, and so does one that writes them
   out, as Q8_0's sums of blocks of 32 codes: stored, they took gpt-oss's
   512-token prefill from 86 ms to 250. A reduction in a loop that a back edge
   repeats stays in its kernel.

   The kernel of a reduction that is cut is itself one that others may be cut
   from, by its own outputs. *)
let nested ~cores apart nodes =
  let is_loop u =
    op u = Op.Reduce
    && (not (in_backedge u))
    && extent (closed u) > Float.of_int Heuristic_host.unroll_whole
  in
  let is_starved value outputs =
    match Heuristic.find_cores cores value with
    | Some c -> extent (Nodes.to_list outputs) < Float.of_int c.fill
    | None -> false
  in
  let rec cut value =
    let outputs = ranges value in
    let is_output r = Nodes.mem r outputs in
    let goes u =
      is_loop u
      && (not (Tbl.mem apart u))
      && not (List.for_all is_output (Nodes.to_list (ranges u)))
    in
    let stays u =
      (not (kernel_boundary u || is_removable u))
      && (u == value || not (Tbl.mem apart u || goes u))
    in
    let store u =
      if goes u then begin
        Tbl.replace apart u ();
        cut u
      end
    in
    if is_starved value outputs then
      toposort ~calls:Skip ~gate:stays value
      |> List.concat_map src |> dedup_nodes |> List.iter store
  in
  let products = List.filter (Tbl.mem apart) nodes in
  List.iter cut (stored_values nodes @ products)

let store_reductions ~cores fresh tsink =
  let nodes = toposort ~calls:Skip tsink in
  let has_tensor (_, (c : Heuristic.cores)) = c.tensor <> [] in
  let apart =
    if List.exists has_tensor cores then products ~cores nodes else Tbl.create 4
  in
  nested ~cores apart nodes;
  let store u x =
    if Tbl.mem apart u then stage_apart ?device:(device tsink) fresh x else x
  in
  if Tbl.length apart = 0 then tsink else rebuild store tsink

(* Whether [goal] holds of the group [g], or of one it reads, through others
   too: [reads] lists the groups one reads, and [first] is a group's first
   member, which names it. *)
let reaches ~first ~reads g goal =
  let seen = Tbl.create 8 in
  let rec go = function
    | [] -> false
    | g :: rest when Tbl.mem seen (first g) -> go rest
    | g :: rest ->
        goal g
        || begin
          Tbl.replace seen (first g) ();
          go (List.rev_append (reads g) rest)
        end
  in
  go [ g ]

(* Stores that share their loops *)

(* A store over a loop of its own: the end [e] of a store, with what its kernel
   computes. *)
type store = {
  e : t;
  at : int; (* Its place in the graph. *)
  state : t; (* The state of storage it writes over. *)
  listed : t option;
      (* The state of its storage, written through a view too, that the
         {!Op.After} listing it is over. *)
  stages : t list;
      (* The removable stages it reads, through one another, that compute. *)
  reductions : t list; (* Those it and the stages it reads compute. *)
  reads : t list; (* Its own reads of stages. *)
  slice : Nodes.t Lazy.t; (* All it waits for. *)
}

(* What the store of end [e], over the state [listed], runs after. *)
let runs_after e listed = Ops.sink (e :: Option.to_list listed)

let store_of ~listed at e =
  let st = nth e 0 in
  let value = nth st 1 in
  let reached =
    toposort ~calls:Skip ~gate:(fun u -> not (kernel_boundary u)) value
  in
  let listed = Tbl.find_opt listed e in
  (* A stage of a load computes nothing to share. *)
  let is_shared u = is_removable u && op (nth u 0) <> Op.Index in
  {
    e;
    at;
    state = nth (nth st 0) 0;
    listed;
    stages = List.filter is_shared reached;
    reductions = List.filter (fun u -> op u = Op.Reduce) reached;
    reads =
      List.filter
        (fun u -> op u = Op.Index && is_removable (nth u 0))
        (region value);
    slice = lazy (backward_slice ~calls:Skip (runs_after e listed));
  }

(* [u], a node of [b]'s, over [a]'s ranges. *)
let in_loops_of a b u = with_ranges u (List.combine (closed b.e) (closed a.e))

(* Whether [a] and [b] read each stage they both read at the same indices, so
   that one loop computes it once. Read apart, as two slices of one product are,
   its elements would all be live at once. *)
let read_alike a b =
  let theirs = List.map (in_loops_of a b) b.reads in
  let both us vs =
    List.filter (fun u -> List.exists (fun v -> nth v 0 == nth u 0) vs) us
  in
  let within us vs = List.for_all (fun u -> List.memq u vs) us in
  within (both a.reads theirs) theirs && within (both theirs a.reads) a.reads

(* Whether the state of some storage puts [a] before or after [b]: [a] reads the
   state [b] writes over, or waits for a write over storage that [b] reads as it
   was. Whether it waits for [b] itself, [reaches] tells of their groups. *)
let ordered a b =
  let sa = Lazy.force a.slice and sb = Lazy.force b.slice in
  let overwrites =
    Nodes.fold
      (fun w found ->
        found
        || (op w = Op.After && (not (Nodes.mem w sb)) && Nodes.mem (nth w 0) sb))
      sa false
  in
  let reads_listed =
    match b.listed with
    | Some p ->
        (not (Option.equal ( == ) a.listed b.listed))
        && Nodes.mem p (backward_slice ~calls:Skip a.e)
    | None -> false
  in
  Nodes.mem b.state sa || overwrites || reads_listed

let joinable a b =
  let dst s = nth (nth s.e 0) 0 in
  let same us vs =
    List.for_all (fun u -> List.memq u vs) us
    && List.for_all (fun v -> List.memq v us) vs
  in
  List.equal ( == ) (sizes (closed a.e)) (sizes (closed b.e))
  && same (Nodes.to_list (ranges a.e)) (Nodes.to_list (ranges b.e))
  && Option.equal String.equal (device (dst a)) (device (dst b))
  && buf_uop (dst a) != buf_uop (dst b)
  && same a.reductions b.reductions
  && read_alike a b
  && not (ordered a b || ordered b a)

let join_stores tsink =
  let nodes = toposort ~calls:Skip tsink in
  let is_store u =
    op u = Op.End && op (nth u 0) = Op.Store && op (nth (nth u 0) 0) = Op.Index
  in
  let listed = Tbl.create 16 in
  let storage u = whole (buf_uop u) in
  (* Another storage's state may wait for a store too, as a carry's for every
     write of its trip: it lists none of them. *)
  let note_listing st d =
    if is_store d && storage (nth (nth d 0) 0) == storage st then
      Tbl.replace listed d st
  in
  List.iter
    (fun u ->
      if op u = Op.After && not (is_join u) then
        List.iter (note_listing (nth u 0)) (List.tl (src u)))
    nodes;
  let stores = List.mapi (store_of ~listed) (List.filter is_store nodes) in
  (* Each store's group, by its members in order. *)
  let groups = Tbl.create 16 in
  List.iter (fun s -> Tbl.replace groups s.e [ s ]) stores;
  let group s = Tbl.find groups s.e in
  (* The other stores each store waits for, listed once. The walk stops at them:
     what they wait for in turn, [reaches] finds through their groups. *)
  let waits = Tbl.create 16 in
  let waits_for s =
    match Tbl.find_opt waits s.e with
    | Some ends -> ends
    | None ->
        let other u = u != s.e && Tbl.mem groups u in
        let ends =
          toposort ~calls:Skip
            ~gate:(fun u -> not (other u))
            (runs_after s.e s.listed)
          |> List.concat_map src_without_body
          |> List.filter other |> dedup_nodes
        in
        Tbl.replace waits s.e ends;
        ends
  in
  let reads g =
    List.concat_map (fun s -> List.map (Tbl.find groups) (waits_for s)) g
  in
  let reaches g h =
    reaches ~first:(fun g -> (List.hd g).e) ~reads g (( == ) h)
  in
  (* Pairs of groups that cannot join, by their first stores. A group only grows
     and keeps its first store, or stops being a group, so a pair that failed
     fails again: two stores are checked once, not at each stage they share. *)
  let apart = Hashtbl.create 16 in
  let join a b =
    let ga = group a and gb = group b in
    let i = (List.hd ga).at and j = (List.hd gb).at in
    let pair = (min i j, max i j) in
    if i <> j && not (Hashtbl.mem apart pair) then
      if
        List.for_all (fun s -> List.for_all (joinable s) gb) ga
        && not (reaches ga gb || reaches gb ga)
      then
        let g = List.merge (fun s t -> Int.compare s.at t.at) ga gb in
        List.iter (fun s -> Tbl.replace groups s.e g) g
      else Hashtbl.replace apart pair ()
  in
  let first_reader = Tbl.create 64 in
  List.iter
    (fun s ->
      List.iter
        (fun st ->
          match Tbl.find_opt first_reader st with
          | None -> Tbl.replace first_reader st [ s ]
          | Some readers ->
              List.iter (fun t -> join t s) readers;
              Tbl.replace first_reader st (s :: readers))
        s.stages)
    stores;
  if List.for_all (fun s -> List.compare_length_with (group s) 1 = 0) stores
  then tsink
  else
    let image = Tbl.create 256 in
    let rec at u =
      match Tbl.find_opt image u with
      | Some x -> x
      | None ->
          let x =
            match Tbl.find_opt groups u with
            | Some (a :: _ :: _ as g) when a.e == u ->
                let store s = in_loops_of a s (at (nth s.e 0)) in
                end_ (Ops.group (List.map store g)) (closed a.e)
            | Some (a :: _ :: _) -> at a.e
            | _ -> replace u ~src:(List.map at (src u))
          in
          Tbl.replace image u x;
          x
    in
    at tsink

(* Reductions that share their loops *)

(* Reductions that close the same ranges index their sources alike, so the nodes
   they share are computed once and their accumulators add in one loop. Reverse
   mode makes such reductions: the cotangent of a value that operations
   broadcast sums one reduction per operation, each over the same cotangent
   computation. Readers come first: two sums that close the same ranges give
   those their sources reduce the same outputs. A loop that a back edge repeats
   is one kernel, so its reductions are weighed together, whichever of its
   stores computes them. *)
let share_reductions tsink =
  let nodes = toposort ~calls:Skip tsink in
  let taken = Tbl.create 8 and merged = Tbl.create 8 in
  let at r = Option.value (Tbl.find_opt merged r) ~default:r in
  let outputs x = List.map at (Nodes.to_list (ranges x)) in
  let within rs rs' = List.for_all (fun r -> List.memq r rs') rs in
  (* Shares loops among [reductions], each after those it reads. *)
  let share reductions =
    let join groups x =
      let over = outputs x in
      let waits_for m =
        List.exists (fun (_, s) -> Nodes.mem m (Lazy.force s))
      in
      let reads g =
        List.filter (List.exists (fun (m, _) -> waits_for m g)) groups
      in
      let first g = fst (List.hd g) in
      let fits group =
        let apart (m, _) =
          let over' = outputs m in
          let runs_in rs y =
            List.exists (fun r -> List.memq (at r) rs) (closed y)
          in
          (within over over' || within over' over)
          && not (runs_in over m || runs_in over' x)
        in
        List.equal ( == ) (sizes (closed (first group))) (sizes (closed x))
        && List.for_all apart group
        && not (reaches ~first ~reads group (waits_for x))
      in
      let own = (x, lazy (backward_slice ~calls:Skip x)) in
      let rec go = function
        | [] -> [ [ own ] ]
        | group :: groups when fits group ->
            let rs = closed (first group) in
            Tbl.replace taken x rs;
            List.iter2 (Tbl.replace merged) (closed x) rs;
            (group @ [ own ]) :: groups
        | group :: groups -> group :: go groups
      in
      go groups
    in
    ignore (List.fold_left join [] (List.rev reductions))
  in
  let reduction u = op u = Op.Reduce && closed u <> [] in
  let computed value =
    List.filter (fun u -> reduction u && not (in_backedge u)) (region value)
  in
  List.iter (fun v -> share (computed v)) (stored_values nodes);
  let run_in loop u = reduction u && Nodes.mem loop (ranges u) in
  List.iter
    (fun u ->
      if op u = Op.Backedge then share (List.filter (run_in (nth u 1)) nodes))
    nodes;
  if Tbl.length taken = 0 then tsink
  else
    rebuild
      (fun u x ->
        match Tbl.find_opt taken u with
        | Some rs ->
            let value = with_ranges (nth x 0) (List.combine (closed x) rs) in
            replace x ~src:(value :: rs)
        | None -> x)
      tsink
