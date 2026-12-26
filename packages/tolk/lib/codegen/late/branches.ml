(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Threads each run a range at a number of their own, which is no loop. *)
let is_loop r = Axis_type.is_serial (axis_type r)

(* Whether [u] runs on each trip of [r], where that is a loop. *)
let runs_in u r = (not (is_loop r)) || Nodes.mem r (ranges u)
let runs_in_all rs u = Nodes.fold (fun r all -> all && runs_in u r) rs true
let is_branch u = is Op.Range u && Option.is_some (Isa.branch_condition u)

(* Effects *)

(* The effects that [u], the body of a loop or a kernel's sink, runs. *)
let rec effects u =
  if is Op.Sink u then List.concat_map effects (src u)
  else if is_group u then List.concat_map effects (List.tl (src u))
  else [ u ]

let meet = function
  | [] -> []
  | c :: cs -> List.filter (fun x -> List.for_all (List.memq x) cs) c

(* The clauses that hold wherever an effect writes memory and that are known
   before it starts. *)
let held nodes =
  let held = Tbl.create 16 in
  let visit e =
    match (op e, src e) with
    | Op.Store, [ at; _; gate ] when addrspace at <> Some Dtype.Reg ->
        Tbl.replace held e (split_uop gate Op.And)
    | Op.End, [ body; r ] ->
        meet (List.map (Tbl.listed held) (effects body))
        |> List.filter (fun c -> not (Nodes.mem r (ranges c)))
        |> Tbl.replace held e
    | _ -> ()
  in
  List.iter visit nodes;
  Tbl.listed held

(* What a branch takes in *)

(* [members], effects of one loop or of the kernel, run where [clauses] hold.
   [owned] holds for them and for what computes for them alone, and [skipped]
   for the part of it that runs as often as they do, which the branch is
   around. *)
type branch = {
  members : t list;
  clauses : t list;
  owned : t -> bool;
  skipped : t -> bool;
}

let is_load u = is Op.Load u
let is_store u = is Op.Store u
let ends_loop u = is Op.End u && List.for_all is_loop (ended_ranges u)
let is_gated u = List.compare_length_with (src u) 2 > 0
let register_at u = Option.map without_after (Isa.register_of (nth u 0))

(* How a kernel's nodes reach its registers: the loads and the stores of each
   buffer, and the place of each node in their order, in which one follows all
   that it reads. *)
type registers = { accesses : t -> t list; place : t -> int }

let registers nodes =
  let accesses = Tbl.create 16 and places = Tbl.create 256 in
  let visit k u =
    Tbl.replace places u k;
    if is_load u || is_store u then
      Option.iter (fun buf -> Tbl.push accesses buf u) (register_at u)
  in
  List.iteri visit nodes;
  { accesses = Tbl.listed accesses; place = Tbl.find places }

(* Whether [u] reads [x], directly or through other nodes, which are between the
   two in the kernel's order. *)
let reads { place; _ } u x =
  let seen = Tbl.create 16 in
  let rec reaches y =
    y == x
    || place y > place x
       && (not (Tbl.mem seen y))
       && begin
         Tbl.replace seen y ();
         List.exists reaches (src_without_body y)
       end
  in
  reaches u

(* Whether the register buffer [buf] carries nothing from one trip of the ranges
   [within] to the next: what a load finds there, and what a store leaves there
   where its gate fails, was stored earlier in the same trip. *)
let is_private registers within buf =
  let accesses = registers.accesses buf in
  let keeps u = is_load u || is_gated u in
  let is_stored_before u =
    let covers st =
      match (Isa.window buf (nth st 0), Isa.window buf (nth u 0)) with
      | Some (first, n), Some (first', n') ->
          first <= first' && first' + n' <= first + n
      | _ -> false
    in
    let is_before st =
      (not (keeps st))
      && runs_in_all within st
      && runs_in_all (ranges st) u
      && covers st && reads registers u st
    in
    List.exists is_before accesses
  in
  List.for_all (fun u -> (not (keeps u)) || is_stored_before u) accesses

(* The branch of [members] where [clauses] hold, or none if a loop among them
   runs for others too. What outlives its trip stays outside: a store of memory,
   or of a register that another trip or another node reads, a loop that a node
   outside runs in, and what the threads that skip the branch must run with
   those that take it. What such a node reads then stays with it. *)
let branch nodes uses registers members clauses =
  let within = ranges (List.hd members) in
  let rec run e =
    e :: (if is Op.End e then List.concat_map run (effects (nth e 0)) else [])
  in
  let run = Nodes.of_list (List.concat_map run members) in
  let privates = Tbl.create 16 in
  let is_private buf =
    match Tbl.find_opt privates buf with
    | Some is_private -> is_private
    | None ->
        let is_private = is_private registers within buf in
        Tbl.replace privates buf is_private;
        is_private
  in
  (* The ranges that a node which is not [owned] runs in. *)
  let ranges_outside owned =
    let found = Tbl.create 16 in
    let add x = Nodes.fold (fun r () -> Tbl.replace found r ()) (ranges x) () in
    List.iter (fun x -> if not (owned x) then add x) nodes;
    found
  in
  let outlives owned ranges_outside u =
    Uniform.is_collective u
    ||
    match op u with
    | Op.Store when Nodes.mem u run -> false
    | Op.Store -> (
        match register_at u with
        | Some buf -> not (owned buf && is_private buf)
        | None -> true)
    | Op.End -> Tbl.mem (Lazy.force ranges_outside) (nth u 1)
    | _ -> dtype u = Dtype.Void && not (is_group u)
  in
  let rec settle outside =
    let stays u = List.memq u outside in
    let alone = Linearizer.read_only_by ~stays ~uses (Nodes.to_list run) in
    let owned u = Nodes.mem u alone in
    let outlives = outlives owned (lazy (ranges_outside owned)) in
    match List.filter outlives (Nodes.to_list alone) with
    | [] ->
        let skipped u = owned u && runs_in_all within u in
        Some { members; clauses; owned; skipped }
    | us when List.exists (Fun.flip Nodes.mem run) us -> None
    | us -> settle (us @ outside)
  in
  settle clauses

(* Whether no node outside the branch reads one of its members and is read by
   another. *)
let is_whole nodes { members; owned; _ } =
  let slices = List.map (backward_slice ~calls:Skip) members in
  let after = Tbl.create 16 in
  let visit u =
    if List.memq u members || List.exists (Tbl.mem after) (src u) then
      Tbl.replace after u ()
  in
  List.iter visit nodes;
  let is_between u =
    Tbl.mem after u && (not (owned u)) && List.exists (Nodes.mem u) slices
  in
  not (List.exists is_between nodes)

(* When a branch pays *)

(* The operations a core does in the time that a wrong prediction takes. On a
   Core Ultra 5 235, a store whose gate holds for half the trips at random takes
   4 ns a trip in a branch. Selecting its address costs as much once 40
   operations that wait for each other compute the value, or 110 that do not. *)
let misprediction = 64

(* The ranges that tell the runs of [us] apart: their innermost loop, or, in no
   loop, every axis that the threads of a group lie on, or else those of the
   groups. What is the same along each of them decides alike on every trip, or
   for every thread, and a group's threads then skip work together. *)
let told_apart_by us =
  let ranges =
    List.filter (Fun.negate is_branch) (Nodes.to_list (ranges (group us)))
    |> List.sort (fun r0 r1 -> compare_range_arg r1 r0)
  in
  let is_thread r = List.mem (axis_type r) Axis_type.[ Local; Warp ] in
  match (List.find_opt is_loop ranges, List.filter is_thread ranges) with
  | Some loop, _ -> [ loop ]
  | None, [] -> ranges
  | None, threads -> threads

(* Whether a node decides, for one point of the ranges [apart], what those that
   read it are. Two say when they run and nothing of a value. What is in a
   branch waits for the branch's range, and so for all that the branch is in.
   What reads memory after a loop over one of [apart], or after a group's
   threads, reads what all of its points left. A register read after the threads
   is each thread's own, and is taken to be the same in all: a wrong guess costs
   time alone, as the stores keep their gates. *)
let decides apart u =
  let closes_apart () =
    is Op.End u && List.exists (fun r -> List.memq r apart) (List.tl (src u))
  in
  not (is_branch u || closes_apart ())

(* The loads that any of [us] is or computes from. *)
let loads apart us =
  toposort ~calls:Skip ~gate:(decides apart) (group us) |> List.filter is_load

(* Whether a node may differ between two points of [apart]. Apply it to [apart]
   once: the application makes the table it reads. *)
let changes apart =
  let seen = Tbl.create 64 in
  let visit u =
    List.memq u apart
    || (decides apart u && List.exists (Tbl.find seen) (src_without_body u))
  in
  fun u -> topovisit u visit seen

(* What says where the place [at] is in its storage. *)
let rec offsets at =
  match (op at, src at) with
  | (Op.Cast | Op.Bitcast), at :: _ -> offsets at
  | (Op.Index | Op.Shrink), _ :: offsets -> offsets
  | _ -> []

(* The clauses of the branch that pay for it: all of them, where a wrong
   prediction on each trip costs less than the work that the branch skips, and
   else those for which none is expected. Such a clause is the same on each trip
   of the innermost loop, follows from its count, or tells whether the place
   stored to is in bounds, which it is as a rule. These pay where the branch
   spares more accesses of global memory than its jump costs: the loads that it
   skips, and the stores that it leaves without a gate. One of any other memory,
   as a workgroup's shared memory, stays on the processor: it is an operation
   among those weighed against a wrong prediction, and pays for no jump by
   itself. Threads that part at the jump wait for each other after it, which
   takes about as long as a store to global memory with its gate. A branch made
   before is no loop, else the clauses left to a gate would make a branch around
   it. *)
let paying ~may_part nodes { members; clauses; skipped; _ } =
  let apart = told_apart_by members in
  let places =
    List.filter (fun u -> is_store u && skipped u) nodes
    |> List.concat_map (fun st -> offsets (nth st 0))
    |> loads apart
  in
  let changes = changes apart in
  let is_unforeseen x = changes x && not (List.memq x places) in
  let is_operation u =
    Op.Set.mem (op u) Op.Set.elementwise || is_load u || is_store u
  in
  let count u = if is_operation u && skipped u then 1 else 0 in
  let is_foreseen c = not (List.exists is_unforeseen (loads apart [ c ])) in
  let is_ungated st =
    is_gated st
    && List.for_all (Fun.flip List.memq clauses) (split_uop (nth st 2) Op.And)
  in
  let is_global u = addrspace (nth u 0) = Some Dtype.Global in
  let is_spared u =
    skipped u && (is_load u || (is_store u && is_ungated u)) && is_global u
  in
  let spares_the_jump () =
    let jump = if List.exists (Lazy.force may_part) clauses then 1 else 0 in
    List.length (List.filter is_spared nodes) > jump
  in
  let ends_branch u = List.exists is_branch (ended_ranges u) in
  let leaves_out u = ends_loop u && (not (ends_branch u)) && skipped u in
  if
    List.exists leaves_out nodes
    || List.fold_left (fun n u -> n + count u) 0 nodes >= misprediction
  then clauses
  else
    match List.partition is_foreseen clauses with
    | _, [] when not (spares_the_jump ()) -> []
    | foreseen, _ -> foreseen

(* The branches of [sink] to choose from, each by the clauses that pay for it.
   First those of the effects of one loop, or of the kernel, that run as often,
   the outermost first: of them all, under the clauses that they share, then of
   those under the same clauses. Then that of each store by itself. *)
let candidates sink nodes =
  let held = held nodes and uses = Linearizer.uses nodes in
  let registers = registers nodes in
  let may_part =
    lazy
      (if Uniform.one_thread sink then Fun.const false else Uniform.varying sink)
  in
  let as_often d0 d1 =
    runs_in_all (ranges d0) d1 && runs_in_all (ranges d1) d0
  in
  let alike d0 d1 = List.equal ( == ) (held d0) (held d1) in
  let groups same effects =
    List.map snd (Helpers.group_by Fun.id same effects)
  in
  let sharing effects =
    match groups alike effects with
    | [ _ ] as all -> all
    | several -> effects :: several
  in
  let rec by clauses members =
    let paid b =
      let kept = paying ~may_part nodes b in
      if List.compare_lengths kept clauses = 0 then Some b else by kept members
    in
    if clauses = [] then None
    else Option.bind (branch nodes uses registers members clauses) paid
  in
  let branch members = by (meet (List.map held members)) members in
  let of_body u =
    let body = if is Op.End u then Some (nth u 0) else None in
    let body = if u == sink then Some sink else body in
    Option.fold body ~none:[] ~some:effects
    |> groups as_often |> List.concat_map sharing
  in
  let alone = List.filter is_store nodes |> List.map (fun st -> [ st ]) in
  List.concat_map of_body (List.rev nodes) @ alone
  |> List.to_seq |> Seq.filter_map branch

(* Making a branch *)

(* The range that runs once where [clauses] hold, in the loops [within], after
   the nodes [before]. *)
let once axis clauses within ~before =
  let i32 n = cconst Dtype.Int32 (`Int (Bigint.of_int n)) in
  let trips = where (conj clauses) (i32 1) (i32 0) in
  let trips = after trips (Nodes.to_list within @ before) in
  range ~dtype:Dtype.Int32 (Sym trips) [ axis ]

(* What the selection [w] selects by, one value for all of its lanes if they
   have one. *)
let condition w =
  let c = nth w 0 in
  Option.value (Lanes.uniform c) ~default:c

(* The value [x] in the lanes of the selection [w], for all of which it may be
   one. *)
let in_lanes w x =
  let lanes = max_numel w in
  if lanes > 1 && max_numel x = 1 then stack (List.init lanes (Fun.const x))
  else x

(* The clauses of [gate] besides [clauses], if any, each its own by [remade]. *)
let left clauses ~remade gate =
  let is_left c = not (List.memq c clauses) in
  match List.filter is_left (split_uop gate Op.And) with
  | [] -> None
  | cs -> Some (conj (List.map remade cs))

(* The node [u] on the sources [srcs], without what clauses that hold where it
   runs decide. [left gate] is what [gate] has besides them. *)
let given ~left u srcs =
  match (op u, src u, srcs) with
  | Op.Store, [ _; _; gate ], at :: v :: _ -> store ?gate:(left gate) at v
  | Op.Load, [ _; _; gate ], at :: alt :: _ ->
      load at (Option.fold (left gate) ~none:[] ~some:(fun g -> [ alt; g ]))
  | Op.Where, _, [ _; a; b ] ->
      let by c = where (in_lanes u c) a b in
      Option.fold (left (condition u)) ~none:(in_lanes u a) ~some:by
  | _ -> replace u ~src:srcs

(* [sink] with the branch made: its loops and its accesses outside them start
   after it does. It starts after what the threads run together for it, which
   would be listed in the branch if that alone read it
   ({!Linearizer.linearize}). *)
let apply sink nodes axis { members; clauses; owned; skipped } =
  let member = List.hd members in
  (* Few kernels have any, and a slice is a walk of the kernel. *)
  let before =
    match List.filter Uniform.is_collective nodes with
    | [] -> []
    | collectives ->
        let slices = List.map (backward_slice ~calls:Skip) members in
        let is_before u =
          runs_in_all (ranges u) member && List.exists (Nodes.mem u) slices
        in
        List.filter is_before collectives
  in
  let once = once axis clauses (ranges member) ~before in
  let loops =
    List.filter (fun u -> ends_loop u && skipped u) nodes
    |> List.concat_map ended_ranges
  in
  let in_loop u = List.exists (fun r -> Nodes.mem r (ranges u)) loops in
  let made = Tbl.create 256 in
  let remade u = Option.value (Tbl.find_opt made u) ~default:u in
  let left = left clauses ~remade in
  let make u =
    let srcs = List.map remade (src u) in
    if List.memq u loops then replace u ~src:[ after (List.hd srcs) [ once ] ]
    else if not (skipped u) then replace u ~src:srcs
    else
      let u' = given ~left u srcs in
      if (is_load u || is_store u) && not (in_loop u) then
        with_first u' (at_storage (fun s -> after s [ once ]) (nth u' 0))
      else u'
  in
  List.iter (fun u -> if owned u then Tbl.replace made u (make u)) nodes;
  let branch = end_ (group (List.map remade members)) [ once ] in
  let in_branch = List.map (fun m -> (m, branch)) members in
  substitute ~calls:Skip ~pass:Once sink in_branch

(* Stores of a selection *)

(* The least operations, loads included, that the stores of the two sides of the
   selections in a loop must leave out to be worth a store of each. *)
let worthwhile = 8

(* Whether [u] may stop the process where it runs: a load by its place, and an
   integer quotient or remainder by its divisor. *)
let may_trap u =
  match op u with Op.Load | Op.Truncdiv | Op.Truncmod -> true | _ -> false

(* What [u] is computed from that one side of a selection may be chosen in. What
   [u] only runs after is not, and the trips of a loop are its own, which every
   store in it shares. What may trap keeps its operands whole, for the
   selections in them guard it: if it is the same on every trip of the loop, it
   runs outside the store's branch. So does what other threads read the operands
   of. *)
let operands u =
  match op u with
  | Op.After -> [ nth u 0 ]
  | Op.Range -> []
  | _ when may_trap u || Uniform.is_collective u || dtype u = Dtype.Void -> []
  | _ -> src u

(* The clauses of what the selection [w] selects by. *)
let clauses_of w = split_uop (condition w) Op.And

(* [v] where [clauses] all hold, if [holds], or where one does not: each
   selection is the side they decide. *)
let chosen clauses ~holds v =
  let made = Tbl.create 64 in
  let rec go u =
    match Tbl.find_opt made u with
    | Some x -> x
    | None ->
        let read = operands u in
        let srcs = List.map go read @ List.drop (List.length read) (src u) in
        let is_decided () =
          let selected = clauses_of u in
          List.for_all (fun c -> List.memq c selected) clauses
        in
        let x =
          if not (is Op.Where u) then replace u ~src:srcs
          else if holds then given ~left:(left clauses ~remade:go) u srcs
          else if is_decided () then in_lanes u (List.nth srcs 2)
          else replace u ~src:srcs
        in
        Tbl.replace made u x;
        x
  in
  go v

(* The nodes of the value of the store [st] that a side may be chosen in. *)
let values_of st =
  let values = Tbl.create 64 in
  let rec visit u =
    if not (Tbl.mem values u) then begin
      Tbl.replace values u ();
      List.iter visit (operands u)
    end
  in
  visit (nth st 1);
  values

let is_memory st = is_store st && addrspace (nth st 0) <> Some Dtype.Reg

(* Tables by the clauses that a selection selects by. *)
module By_clauses = Hashtbl.Make (struct
  type t = Ops.t list

  let equal = List.equal ( == )
  let hash = List.fold_left (fun h c -> (31 * h) + Ops.hash c) 0
end)

(* Those of the stores [sts], whose runs the ranges [apart] tell apart, that
   select in their value by some clauses that are the same along those ranges,
   each with these clauses, if a store of each side leaves enough work out of
   these stores together. Of several, by those that leave out most. *)
let splitting uses nodes apart sts =
  let changes = changes apart in
  let is_fixed c = shape c = [] && (not (is_literal c)) && not (changes c) in
  let fixed u =
    if is Op.Where u then List.filter is_fixed (clauses_of u) else []
  in
  (* The selections in the value of [st], each with its clauses. *)
  let choices st =
    let values = values_of st in
    List.filter (Tbl.mem values) nodes
    |> List.map (fun u -> (fixed u, u))
    |> List.filter (fun (clauses, _) -> clauses <> [])
  in
  let sts = List.map (fun st -> (st, choices st)) sts in
  let all = List.concat_map snd sts in
  (* The selections by each clauses, and the number of the clauses. *)
  let selections = By_clauses.create 64 in
  let add (clauses, u) =
    let number, us =
      Option.value
        (By_clauses.find_opt selections clauses)
        ~default:(By_clauses.length selections, [])
    in
    By_clauses.replace selections clauses (number, u :: us)
  in
  List.iter add all;
  (* The work that the sides of the selections by some clauses leave out, and
     the opposite of the number of the clauses. If all of these selections are
     in what computes for others alone, they leave out less than those, and a
     store that selects by them selects by those too: their work counts as none.
     A chain of selections, each a side of the next, is then walked once, and
     [inside] says for which clauses a node was first met. *)
  let work = By_clauses.create 64 and inside = Tbl.create 256 in
  let are_inside us =
    match List.map (Tbl.find_opt inside) us with
    | Some _ :: _ as others -> Helpers.all_same (Option.equal ( == )) others
    | _ -> false
  in
  let is_work u =
    (is_load u || Op.Set.mem (op u) Op.Set.elementwise)
    && List.for_all (runs_in u) apart
  in
  let left_out clauses us =
    (* The clauses are computed for either side, and no branch skips a store to
       memory, whose value selects for itself, or what the threads run
       together. *)
    let stays u =
      List.memq u clauses || is_memory u || Uniform.is_collective u
    in
    let enter u n =
      if not (Tbl.mem inside u) then Tbl.replace inside u clauses;
      if is_work u then n + 1 else n
    in
    let uses = Lazy.force uses in
    Nodes.fold enter (Linearizer.read_only_by ~stays ~uses us) 0
  in
  let weigh (clauses, _) =
    if not (By_clauses.mem work clauses) then
      let number, us = By_clauses.find selections clauses in
      let n = if are_inside us then 0 else left_out clauses us in
      By_clauses.replace work clauses (n, -number)
  in
  (* Those that read others come before them. *)
  List.iter weigh (List.rev all);
  (* Of clauses that leave out alike, the first: the stores that select by them
     all are split alike, and can share a branch. *)
  let split (st, choices) =
    let most (best, chosen) (clauses, _) =
      let found = By_clauses.find work clauses in
      if found > best then (found, Some clauses) else (best, chosen)
    in
    let _, chosen = List.fold_left most ((worthwhile - 1, 0), None) choices in
    Option.map (fun clauses -> (st, clauses)) chosen
  in
  List.filter_map split sts

(* The stores of the kernel of [nodes] to split by a selection, each with the
   clauses that tell its two sides. *)
let selections nodes =
  let uses = lazy (Linearizer.uses nodes) in
  (* A store that runs once has no trips to spare work on. *)
  let of_ranges (apart, sts) =
    if apart = [] then [] else splitting uses nodes apart sts
  in
  let selects st =
    is_memory st
    && op_in_backward_slice_with_self ~calls:Skip (nth st 1) [ Op.Where ]
  in
  List.filter selects nodes
  |> Helpers.group_by (fun st -> told_apart_by [ st ]) (List.equal ( == ))
  |> List.concat_map of_ranges

(* The store [st] as one where [clauses] all hold and one where one does not. *)
let both (st, clauses) =
  let store_where gate ~holds =
    let own = match src st with [ _; _; g ] -> [ g ] | _ -> [] in
    store
      ~gate:(conj (own @ gate))
      (nth st 0)
      (chosen clauses ~holds (nth st 1))
  in
  let fails = eq (conj clauses) (cconst Dtype.Bool (`Bool false)) in
  let stores =
    [ store_where clauses ~holds:true; store_where [ fails ] ~holds:false ]
  in
  (st, group stores)

let unswitch sink =
  selections (toposort ~calls:Skip sink)
  |> List.map both
  |> substitute ~calls:Skip ~pass:Fixed_point sink

(* Kernels *)

let splits sink =
  let nodes = toposort ~calls:Skip sink in
  List.exists (fun u -> is_memory u && is_gated u) nodes
  || selections nodes <> []

let split sink =
  (* A store that must wait for a load reads it, so that the load, which each of
     two stores may read for the other, stays outside their branches. *)
  let sink = Order.loads_first (unswitch sink) in
  let last a u = if is Op.Range u then Int.max a (List.hd (axis_id u)) else a in
  let rec go axis sink =
    let nodes = toposort ~calls:Skip sink in
    match Seq.find (is_whole nodes) (candidates sink nodes) with
    | None -> sink
    | Some b -> go (axis + 1) (apply sink nodes axis b)
  in
  go (List.fold_left last (-1) (toposort ~calls:Skip sink) + 1) sink
