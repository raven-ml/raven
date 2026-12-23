(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Indexing

(* Computed in a row kernel, a stage's reductions are shared by the kernel's
   threads and computed once a row, where the stage would take a launch and a
   round trip through memory. A softmax takes two rounds: its maximum joins the
   stage of its sum, then both join the division. *)

let union a b = a @ List.filter (fun x -> not (List.memq x a)) b

(* The union of what [f] gives for each of [us], [None] where it gives [None]
   for one. *)
let union_all f us =
  let add acc u = Option.bind acc (fun ks -> Option.map (union ks) (f u)) in
  List.fold_left add (Some []) us

(* The kernels reading [x], each once, as the stage or store of their value:
   [None] where [x] reaches one other than as its value, as through an index or
   a range's bound. *)
let kernels_reading readers =
  let memo = Tbl.create 256 in
  let rec go x =
    match Tbl.find_opt memo x with
    | Some r -> r
    | None ->
        Tbl.replace memo x None;
        let through p =
          match op p with
          | Op.Stage when nth p 0 == x -> Some [ p ]
          | Op.Store when nth p 1 == x -> Some [ p ]
          | Op.Reduce when nth p 0 == x -> go p
          | Op.Stage | Op.Store | Op.Reduce | Op.Index | Op.Range | Op.Call
          | Op.Sink | Op.After | Op.End ->
              None
          | _ -> go p
        in
        let r = union_all through (readers x) in
        Tbl.replace memo x r;
        r
  in
  go

(* Whether the kernel of the value [v] computes [x], a node of [v]'s. *)
let inside v x = x == v || not (op x = Op.Stage || op x = Op.After)

(* The value [v] as its kernel computes it: a value computed where it is read
   takes the read's index, and the two simplify together. The ranges [v] shares
   with the rest of the graph are settled: the graph was simplified whole, and
   no read is held here. *)
let simplified v =
  let opaque =
    Pattern_matcher.v (fun () ->
        [
          Pattern_matcher.rule
            (Upat.v ~op:(Op.Set.of_list Op.[ Stage; After ]) ())
            (fun _ -> raise Bottom_up_gate);
        ])
  in
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() v
    (Around_sources { before = opaque; after = Shape.symbolic })

let is_read_of st u = op u = Op.Index && nth u 0 == st

(* [v] with the reads of the stages [taken] computed in place. *)
let in_place ?gate taken v =
  rebuild ?gate
    (fun u x ->
      if op u = Op.Index && List.memq (nth u 0) taken then
        inline (nth x 0) (List.tl (src x))
      else x)
    v

(* The most nodes a thread's copies of a row's value past the first may hold. A
   thread that holds several of the row's elements computes the value at each in
   code of its own ({!Heuristic.row}), and a compiler's time grows with that
   code: a Dirichlet draw's rows of 8, 16,834 nodes an element, made a source of
   758 KB that NVRTC compiled in 5.6 s of processor time, for 0.5 s with the
   draws stored first.

   The bound lies below the break-even, measured on an RTX 5000 Ada over 4096
   rows. A softmax over Gumbel noise in rows of 8, 7,805 copied nodes, takes 10
   us so and 23 stored; a softmax plus three noises in rows of 16, 13,275, takes
   16 either way; plus five, 20,415, it takes 29 so and 18 stored. NVRTC takes
   up to 1 s of processor time for a kernel at the bound, and as much for the
   three kernels that store its value. The softmaxes and norms of the suites and
   benches hold 2,865 at most, and the least of the Dirichlet draws 31,773. *)
let copies_max = 8192

(* Whether [kernel], a stage or a store, is a row kernel whose layout fits with
   the stages [taken] computed in it, within {!copies_max}. *)
let is_row cores taken kernel =
  let over, value =
    if op kernel = Op.Stage then (List.tl (src kernel), nth kernel 0)
    else (List.tl (src (nth kernel 0)), nth kernel 1)
  in
  let value = simplified (in_place ~gate:(inside value) taken value) in
  match Heuristic.row cores over value with
  | None -> false
  | Some { n; threads; _ } ->
      let nodes = toposort ~calls:Skip ~gate:(inside value) value in
      ((n / threads) - 1) * Fusion.weight nodes <= copies_max

(* The stages one round inlines. *)
let round ~cores tsink =
  let nodes = toposort ~calls:Skip tsink in
  let readers = readers nodes in
  let kernels_of = kernels_reading readers in
  let reduces_row c taken st =
    let reads = readers st and computed = region (nth st 0) in
    let reads_taken x = op x = Op.Index && List.memq (nth x 0) taken in
    Nodes.cardinal (ranges st) = 0
    && List.for_all (is_read_of st) reads
    && List.exists (fun x -> op x = Op.Reduce) computed
    && (not (List.exists reads_taken computed))
    &&
    match union_all kernels_of reads with
    | None | Some [] -> false
    | Some (_ :: _ :: _) when Nodes.cardinal (ranges (nth st 0)) = 0 -> false
    | Some kernels -> List.for_all (is_row c (st :: taken)) kernels
  in
  List.fold_left
    (fun taken u ->
      match Heuristic.find_cores cores u with
      | Some c when is_removable u && c.at_once && reduces_row c taken u ->
          u :: taken
      | _ -> taken)
    [] nodes

let closed_in st =
  List.concat_map
    (fun u -> if op u = Op.Reduce then List.tl (src u) else [])
    (region (nth st 0))

let inline ~cores tsink =
  let rec go rows tsink =
    match round ~cores tsink with
    | [] -> (tsink, rows)
    | taken ->
        go (List.concat_map closed_in taken @ rows) (in_place taken tsink)
  in
  if List.exists (fun (_, (c : Heuristic.cores)) -> c.at_once) cores then
    go [] tsink
  else (tsink, [])
