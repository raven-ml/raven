(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let srcs u = List.tl (src u)

(* Chains

   A float sum adds at most [chain] terms into one running sum before that sum
   is added into another: a sum's error bound grows with the longest chain of
   roundings a term passes, and a running sum of [n] terms passes one fewer.
   After the kernel's optimisations, which fix how many terms each thread's
   accumulator takes, a float [Add] reduce whose serial ranges, its unrolled
   lanes counted, take more than [chain] terms becomes an inner reduce over its
   innermost ranges, at most [chain] terms from [+0], inside an outer one over
   the rest, which adds the inner sums in order. Where the innermost ranges that
   fit leave room, the next range splits at its greatest divisor that fits:
   [4096] trips of [4] lanes are [64] blocks of [64] trips; where none fills
   half the room, at the room, its last block short ({!split}).

   A term so passes at most [chain] additions in its block, a tensor core's
   step, which adds its products at once by aligning and truncating them,
   counting [5/4] a product; then one per later block of its thread, a block at
   least half the room, so at most [⌈t / 128⌉] blocks; then one per later
   partial of its workgroup's [G] threads, at most [256], which a group adds in
   order; then, where the scheduler splits a long sum into two kernels, those of
   the second kernel's reduce of the partials, itself in blocks. With [t] terms
   a thread, that is at most [⌈5 min(t, 256) / 4⌉ + ⌈t / 128⌉ + G - 2] before
   the split, within [β(t G) = ⌈5 min(t G, 256) / 4⌉ + ⌈t G / 128⌉], the bound
   the kernel contract states, for every [t] up to [2{^20}] and [G] up to [256],
   and beyond, where [t G / 128] grows faster than [t / 128 + G]; with a split's
   [s - 1] more, its [8] to [256] partials added in order, for the [32768] terms
   and more the scheduler splits. Staging reads the same blocks ({!block}). *)

let chain = 256

(* A GPU thread's registers hold its accumulators, a nested sum two of each:
   past [held] bytes of them a thread's registers spill. On CUDA (255 a thread),
   a staged core's 128 float32 accumulators take 228 registers alone and spilled
   560 bytes nested; a core's 80 took 240 nested, a blocked float32 tile's 64
   took 207. Such a sum keeps its one running sum, and its bound is a single
   chain's. *)
let held = 320

(* Whether the range [u] runs its trips in one thread, one after another. *)
let serial u =
  let a = axis_type u in
  Axis_type.is_serial a || a = Axis_type.Upcast

let innermost rs =
  List.filter serial rs
  |> List.sort (fun a b ->
      let c = Axis_type.compare (axis_type b) (axis_type a) in
      if c <> 0 then c else Stdlib.compare (axis_id b) (axis_id a))

(* Where a sum whose trips add [lanes] terms each, over ranges of [trips] trips
   innermost first ([None] for a count no literal states), passes [chain]: [Some
   (k, room)] where its [k] innermost ranges fit and the next fits [room] trips
   of theirs, [None] where they all fit. *)
let cut ~lanes trips =
  let rec go p k = function
    | [] -> None
    | Some n :: rest when p * n <= chain -> go (p * n) (k + 1) rest
    | _ -> Some (k, chain / p)
  in
  go lanes 0 trips

let greatest_divisor n most =
  let rec go d = if n mod d = 0 then d else go (d - 1) in
  go (min n most)

(* The trips of a block of a range of [n] trips whose blocks take at most
   [room]: [n]'s greatest divisor that fits where it is not 1 and fills at least
   half the room, else the room, the last block short. *)
let divisor n room =
  let d = greatest_divisor n room in
  if d > 1 && 2 * d >= room then d else room

let block ~lanes n =
  match cut ~lanes [ Some n ] with
  | None -> n
  | Some (_, room) -> if room < 2 then 1 else divisor n room

(* Nesting *)

(* The trips [r]'s bound states: a literal's, or those of each arm of a
   selection between literals, as a uniform gate lifted onto a loop bounds it
   ([where g n 0] runs [n] trips or none, {!Codegen}), or a split range's blocks
   bound theirs ({!split}). Empty where it states none, or more than an
   [int]. *)
let counts r =
  let bound = nth r 0 in
  let arms = if is Op.Where bound then List.tl (src bound) else [ bound ] in
  let count c =
    if not (is_literal c) then None
    else
      let n = Dtype.Value.to_z (vmax c) in
      if Bigint.fits_int n then Some (Bigint.to_int n) else None
  in
  let ns = List.filter_map count arms in
  if List.compare_lengths ns arms = 0 then ns else []

(* The most trips [r]'s bound states. *)
let trips r =
  match counts r with [] -> None | n :: ns -> Some (List.fold_left max n ns)

(* The trips of [r] where it runs them all or, under a gate, none. *)
let gated_trips r =
  match List.filter (( <> ) 0) (counts r) with [ n ] -> Some n | _ -> None

(* The products a core adds into its accumulator at once. *)
let rec core_terms x =
  match (op x, arg x) with
  | Op.Wmma, Wmma w ->
      let _, _, k = w.dims in
      k
  | (Op.Reshape | Op.Permute | Op.Cast), _ -> core_terms (nth x 0)
  | _ -> 1

(* The terms one trip of [r]'s ranges adds: its unrolled lanes, which it reduces
   in place, each a core's products where it is a core's. *)
let lane_terms r =
  let _, num_axes = reduce_arg r in
  let lanes = List.take num_axes (max_shape (nth r 0)) in
  List.fold_left ( * ) (core_terms (nth r 0)) lanes

(* Whether [r] is a float sum whose running sums a thread holds on [ren]. *)
let caps (ren : Renderer.t) r =
  let op, _ = reduce_arg r in
  let bytes =
    List.fold_left
      (fun n -> function Int k -> n * k | Sym _ -> n)
      (Dtype.itemsize (dtype r))
      (shape r)
  in
  Op.equal op Op.Add
  && Dtype.is_float (dtype r)
  && ((not ren.has_local) || bytes <= held)

(* The innermost ranges of [r] whose trips fit [chain] with its lanes', and the
   range after them with the trips left to fit, where there is one: [None] where
   they all fit ([cut]). *)
let inner r =
  let rs = innermost (srcs r) in
  match cut ~lanes:(lane_terms r) (List.map trips rs) with
  | None -> None
  | Some (k, room) -> Some (List.take k rs, List.nth rs k, room)

(* The range of a block's [trips] of [x]: [x]'s identity with [chain] after it.
   It nests just inside the blocks, outside the ranges after them, so that the
   terms keep the order of their memory. *)
let block_range x trips =
  range ~axis_type:(axis_type x) ~dtype:(dtype x) trips (axis_id x @ [ chain ])

let is_block x =
  match List.rev (axis_id x) with c :: _ :: _ -> c = chain | _ -> false

(* Each range a capped reduce must split, as [(range, trips, amount)]. Every
   reduce over a range splits it alike, so that siblings still share a loop, at
   the least room any of them leaves: a core's sum beside a plain one over the
   same range takes the core's. A range splits at its greatest divisor that fits
   where that is not 1 and fills at least half the room, else at the room. A
   range of trips no literal states, as one a loaded count bounds, stays whole;
   one a gate selects splits at its trips. A kernel that holds a block was split
   whole, and no range of it splits again. *)
let splits ren sink =
  let all = toposort ~calls:Skip sink in
  let split_before = List.exists (fun u -> is Op.Range u && is_block u) all in
  let wanted = ref [] in
  List.iter
    (fun r ->
      if is Op.Reduce r && caps ren r then
        match inner r with
        | Some (_, x, room) when room >= 2 && gated_trips x <> None -> (
            match List.assq_opt x !wanted with
            | Some least when least <= room -> ()
            | _ -> wanted := (x, room) :: List.remove_assq x !wanted)
        | _ -> ())
    (if split_before then [] else all);
  List.rev_map
    (fun (x, room) ->
      let n = Option.get (gated_trips x) in
      (x, n, divisor n room))
    !wanted

(* [sink] with the range [x] of [n] trips read in blocks of [d], at [o d + b]
   for a range [o] of [⌈n / d⌉] trips and [b] of [d]. Where [d] does not divide
   [n] the last block is short, [75] trips in blocks of [64] being [64] and
   [11]. On the host [b]'s bound is the trips of its block, so that every block
   runs the body of a full one. On a GPU such a bound took up to 1.4 times the
   time (float32 sums of one output a thread, sm_89): [b] runs [d] trips there,
   those past [x]'s bound idle, unless an effect over [x] has no gate. *)
let split_range (ren : Renderer.t) sink (x, n, d) =
  let bound = nth x 0 in
  let blocks t = const_like bound (`Int (Bigint.of_int ((t + d - 1) / d))) in
  let count =
    match counts x with
    | [ _ ] -> blocks n
    | ns -> replace bound ~src:(nth bound 0 :: List.map blocks ns)
  in
  let o = replace x ~src:[ count ] in
  let full = n / d and left = n mod d in
  let start = O.(o * int d) in
  let padded =
    if left = 0 || not ren.has_local then None
    else
      let inside = O.(start + block_range x (Int d) < bound) in
      Result.to_option (Padding.idle sink x ~inside)
  in
  let trips =
    if left = 0 || Option.is_some padded then Int d
    else Sym O.(where (o < int full) (int d) (int left))
  in
  rerun
    (Option.value padded ~default:sink)
    [ split_loop x ~outer:[ o ] ~start (block_range x trips) ]

let split ren sink = List.fold_left (split_range ren) sink (splits ren sink)

(* Where a trip's lanes leave no room for a range, past [chain / 2], the sum of
   a block takes no range: each trip's lanes sum from [+0], in blocks of [chain]
   ({!Unrolled}), and the outer reduce adds them. *)
let nested ren r =
  if not (caps ren r) then None
  else
    match inner r with
    | Some (taken, _, room) when taken <> [] || room < 2 ->
        let outer = List.filter (fun x -> not (List.memq x taken)) (srcs r) in
        Some (replace r ~src:(nth r 0 :: taken), outer)
    | _ -> None

(* The order of lanes

   A reduce combines its lanes in turn on each trip. Two lanes in turn are two
   by halves, so lanes by halves are reduces of two lanes, one inside another:
   of 12, [6 a + 3 b + c], the two of [a], then the two of [b], then the three
   of [c] in turn. Lanes inside the loop's reduce combine on each trip; lanes
   outside it have a running value each. *)

(* An integer's or a boolean's combine to the same bits in any order. *)
let any_order r = not (Dtype.is_float (dtype r))
let computed_bytes dt = max 4 (Dtype.itemsize dt)

let halves (ren : Renderer.t) r =
  Renderer.fills_vectors ren && shape r = [] && any_order r

(* Running values of a vector register's worth cost one register, whatever they
   are the running values of, and a loop waits for each one's last operation. So
   where [r]'s outputs leave a register part empty its lanes have one each, up
   to those a core keeps in flight; outputs that fill registers keep it busy by
   themselves. Where no order changes the bits a compiler does so itself, with
   as many lanes as it finds fit, and is left to. It may not reorder a float
   sum, whose order is tolk's to state ({!Codegen}). It keeps its order where
   the file states no [chains], as without a multiply-add: each lane's is a call
   of a function, around which its running values are packed and unpacked. An
   integer's lanes need no such fact. An extremum of floats keeps its order: it
   may give either of two operands of which neither is less. *)
let apart (ren : Renderer.t) ~outputs ~lanes rs =
  match ren.registers with
  | Some file when lanes > 1 ->
      let bytes r = outputs * computed_bytes (dtype r) in
      let ours r =
        if any_order r then Renderer.fills_vectors ren
        else Op.equal (fst (reduce_arg r)) Op.Add && Option.is_some file.chains
      in
      let held = List.fold_left (fun n r -> n + (lanes * bytes r)) 0 rs in
      List.for_all (fun r -> ours r && bytes r < file.bytes) rs
      && held <= Renderer.accumulators file * file.bytes
  | _ -> false

(* The [lanes] of [x], along its first axes, combined by halves while at least 4
   are left and their number is even, and the rest in turn: as one axis, the
   values that a lane has. *)
let rec by_halves op lanes x =
  let first = if lanes >= 4 && lanes mod 2 = 0 then 2 else lanes in
  let x = reshape x [ Int first; Int (max_numel x / first) ] in
  let x = v Op.Reduce ~src:[ x ] ~arg:(Reduce { op; num_axes = 1 }) in
  if first = lanes then x else by_halves op (lanes / first) x

(* [x], [lanes] by [outputs], reduced by [each], which keeps its elements apart,
   as one run of them, so that the running values fill registers: a run of its
   own for each output took a maximum of flags over 4 rows 1.9 times as long.
   The longer of the two varies fastest, as in {!Unrolled.widest}. *)
let as_one_run each ~lanes ~outputs x =
  let run x = reshape x [ Int (lanes * outputs) ] in
  if lanes <= outputs then each (run x)
  else
    let by_output = permute (reshape x [ Int lanes; Int outputs ]) [ 1; 0 ] in
    let held = reshape (each (run by_output)) [ Int outputs; Int lanes ] in
    permute held [ 1; 0 ]

(* [r] with its lanes in the order that [ren] combines them in. *)
let in_order ren r =
  let op, num_axes = reduce_arg r and ranges = srcs r and x = nth r 0 in
  let dims = max_shape x in
  let lanes = Helpers.prod (List.take num_axes dims)
  and outputs = Helpers.prod (List.drop num_axes dims) in
  let over_trips x = if ranges = [] then x else reduce x op ranges
  and over_lanes x = reshape (by_halves op lanes x) (shape r) in
  if lanes = 1 then r
  else if ranges <> [] && apart ren ~outputs ~lanes [ r ] then
    over_lanes (as_one_run over_trips ~lanes ~outputs x)
  else if halves ren r then over_trips (over_lanes x)
  else r

let nest ren sink =
  let sink = split ren sink in
  let nest r =
    match nested ren r with
    | None -> in_order ren r
    | Some (block, outer) ->
        reduce (in_order ren block) (fst (reduce_arg r)) outer
  in
  let reduces = List.filter (is Op.Reduce) (toposort ~calls:Skip sink) in
  let nested = List.map (fun r -> (r, nest r)) reduces in
  match List.filter (fun (r, r') -> r != r') nested with
  | [] -> sink
  | subs ->
      (* A sum's terms may hold another, which nests too. *)
      substitute ~calls:Skip ~pass:Fixed_point sink subs

(* The expander leaves reshapes and permutes between an outer sum and its
   blocks. *)
let rec under x =
  match op x with
  | Op.Reduce -> Some x
  | Op.Reshape | Op.Permute -> under (nth x 0)
  | _ -> None

let unblocked ren sink =
  let long r =
    let outer =
      match under (nth r 0) with Some x -> caps ren x | None -> false
    in
    let rngs = List.filter serial (srcs r) in
    let stated x =
      if is_block x || gated_trips x <> None then trips x else None
    in
    let ts = List.map stated rngs in
    let lanes = lane_terms r and plain = core_terms (nth r 0) = 1 in
    caps ren r && (not outer)
    && List.for_all Option.is_some ts
    &&
    if rngs = [] && plain then false
    else List.fold_left (fun n t -> n * Option.get t) lanes ts > chain
  in
  List.filter (fun r -> is Op.Reduce r && long r) (toposort ~calls:Skip sink)
