(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let ops = Op.Set.of_list
let upto n = List.init n Fun.id

(* Cores *)

(* A sum's identity is the zero accumulator a WMMA starts from: the running sum
   replaces it, so no addition of +0. stays in the loop. A core of another
   accumulator, which only a hand-built core has, keeps it. *)
let accumulate wmma add =
  let acc = nth wmma 2 in
  let lane s = if is Op.Cast s then nth s 0 else s in
  let zero s =
    is Op.Const s
    &&
    match value s with
    | #Dtype.value as v -> Dtype.Value.(v = of_int 0)
    | `Invalid -> false
  in
  if not (is Op.Stack acc && List.for_all (fun s -> zero (lane s)) (src acc))
  then None
  else Some (v Op.Wmma ~arg:(arg wmma) ~src:[ nth wmma 0; nth wmma 1; add ])

(* A running sum [add] added to a core's value [x], which the expander leaves
   behind reshapes and permutes of the core's lanes, enters the core as its
   accumulator: [m w + add = m w'], [w'] the core of accumulator [m^-1 add].
   Anything else stays an addition. *)
let rec into_core x add =
  match op x with
  | Op.Wmma -> accumulate x add
  | Op.Reshape ->
      let s = nth x 0 in
      into_core s (reshape add (shape s))
      |> Option.map (fun c -> reshape c (shape x))
  | Op.Permute ->
      let o = permute_arg x in
      into_core (nth x 0) (permute add (Helpers.argsort o))
      |> Option.map (fun c -> permute c o)
  | _ -> None

(* [x] at position [k] of its axis [a], kept at size 1, computed by a core of
   that position alone: a core's batch axes are independent cores, so taking one
   position of the core's sources takes that core. [None] unless [a] reaches a
   batch axis of a core whole through [x]'s reshapes and permutes. *)
let rec core_at x a k =
  let one s i = List.mapi (fun j d -> if j = i then Int 1 else d) s in
  if List.nth (max_shape x) a = 1 then Some x
  else
    match op x with
    | Op.Wmma ->
        let nb = ndim x - 1 in
        let pick s =
          let j = a - (nb - (ndim s - 1)) in
          if j < 0 || Sint.equal (List.nth (shape s) j) (Int 1) then s
          else
            let others = List.filter (( <> ) j) (List.init (ndim s) Fun.id) in
            reshape
              (index (permute s (j :: others)) [ int k ])
              (one (shape s) j)
        in
        if a >= nb then None else Some (replace x ~src:(List.map pick (src x)))
    | Op.Reshape -> (
        (* The source's axis of [a]'s size after as many elements as [a]. *)
        let s = nth x 0
        and out = max_shape x in
        let below l i =
          List.fold_left ( * ) 1 (List.filteri (fun j _ -> j < i) l)
        in
        let at i d =
          d = List.nth out a && below (max_shape s) i = below out a
        in
        match List.find_index Fun.id (List.mapi at (max_shape s)) with
        | Some i ->
            core_at s i k |> Option.map (fun c -> reshape c (one (shape x) a))
        | None -> None)
    | Op.Permute ->
        let o = permute_arg x in
        core_at (nth x 0) (List.nth o a) k |> Option.map (fun c -> permute c o)
    | _ -> None

(* The reduce [r] of cores' values: each unrolled lane's core, at the positions
   [lanes], adds its term in order, the running sum [into] entering the first
   and each one's sum the next. [None] where [r] is no sum, or a lane to add is
   no core's. *)
let through_cores ?into ~lanes r =
  let ( let* ) = Option.bind in
  let op, num_axes = reduce_arg r and inp = nth r 0 in
  let rest = List.drop num_axes (shape inp) in
  let term lane =
    let at x (a, k) = Option.bind x (fun x -> core_at x a k) in
    let axes = List.mapi (fun a k -> (a, k)) lane in
    let* x = List.fold_left at (Some inp) axes in
    Some (reshape x rest)
  in
  let add sum x =
    let* sum = sum in
    let* x = x in
    if equal_shape (broadcast_shape [ rest; shape sum ]) rest then
      into_core x (expand sum rest)
    else None
  in
  if not (Op.equal op Op.Add && (num_axes > 0 || Option.is_some into)) then None
  else
    match lanes with
    | [] -> None
    | first :: others ->
        let start =
          match into with None -> term first | Some _ -> add into (term first)
        in
        List.fold_left (fun sum at -> add sum (term at)) start others

(* Runs *)

(* The fewest lanes of a sum of products' run that code generation computes
   through a bitcast and from a value's lanes ([slicer]): 16 bytes of float32,
   the narrowest vector every host computes whole. A narrower run put together
   from a wider vector costs more than its lanes computed apart: in runs of 3
   rows, a dense MXFP4 product of 5760 by 2880 took 96 ms reading runs of its
   decoded vector, against 20 ms reading its lanes apart. *)
let least_run = 4

(* The lanes of [dt] a vector register of [ren] holds, at least [least_run]. *)
let register_lanes (ren : Renderer.t) dt =
  match ren.registers with
  | Some file -> max least_run (file.bytes / Dtype.itemsize dt)
  | None -> least_run

(* Whether a sum in runs of [width] lanes, [width] of the sum's type filling a
   register of [ren] or not, computes the bitcast [u] one run at a time. A run
   narrower than a register computes each operation at part of its width. Where
   [u]'s lanes fill whole registers of its type, it is computed whole and each
   run takes its lanes. This is fitted to one, the GGUF layout's MXFP4 product
   of 4096 by 4096 (64 codes), 4 rows at a time: on one core of a Core Ultra 5
   235 it takes 1.15 times as long decoding each run in machine code, and 1.50
   in C. It costs kaun's Q6_K product, which would take 0.86 and 0.92 in runs.
   Where the lanes leave a register part empty, the bitcast stays in runs,
   fitted to the routed MXFP4 product of 3 tokens: 12 codes, 59.1 ms in runs
   against 64.1 whole when the rule was made, and not timed since. *)
let in_runs (ren : Renderer.t) ~width dt u =
  width >= register_lanes ren dt
  || (not (all_known (shape u)))
  ||
  let n = Helpers.prod (Lanes.sizes (shape u)) in
  n mod register_lanes ren (dtype u) <> 0

(* A view that keeps each element it shows one element of its source. A pad
   shows values its source does not hold. *)
let view u =
  Op.Set.mem (op u) (ops [ Op.Reshape; Op.Expand; Op.Permute; Op.Shrink ])
  && all_known (shape u)
  && all_known (shape (nth u 0))
  && match marg u with Shrink b -> all_known (List.map fst b) | _ -> true

(* [x]'s element at the index [idx], under [x]'s views. *)
let rec element memo x idx =
  if not (view x) then index x idx
  else
    let src = nth x 0 in
    element memo src (Indexing.apply_movement_op ~memo (shape src) (marg x) idx)

(* [slicer ~lanes ~narrow ~bitcasts x idx] is the slice of [x] at the leading
   indices [idx], computed in its own lanes: the slice of an elementwise
   operation is the operation on its sources' slices, a scalar source as it is.
   So is the slice of a view of one (reshapes, expansions, permutations and
   shrinks), on its sources viewed alike, where the slice's lanes are distinct
   elements of the operation, decided once for the view: a conversion that a
   product's rows share converts each run in the run's order, which is its
   loads' order where its value is stored along the run, where computed whole it
   would take the order of every lane axis it reads and be taken apart again for
   each run. Lanes that repeat one, as a broadcast along the slice repeats it,
   read the operation computed whole, which computes no lane twice. A pad is no
   such view: it shows values the operation does not compute. A bitcast [u] that
   keeps its lane count is one where [bitcasts u], each lane's bits its source
   lane's. Where [lanes], any other node's slice is the stack of its lanes,
   which a vector operation reads in order; elsewhere it is indexed out of it,
   read lane by lane. A bitcast that changes the lane count is such a node: its
   lanes are no lanes of its source. In slices [narrow]er than a register, so is
   an operation computed from a load whose lanes are no neighbours: it gathers
   them once for whole registers. This is fitted to reductions of flags over 4
   rows of float64 values, which on a Core Ultra 5 235 take up to 2.1 times as
   long without it ([host/rows_flagged] in bench/bench_tolk.ml). It costs two
   log densities of rows of 8 float64 values, which would take 0.64 and 0.68
   were both this and [in_runs] gone: [host/log_prob_or_inf], and the same with
   a location that is no product. A slicer keeps the slices it has computed,
   which a sum's runs share. *)
let slicer ~lanes ~narrow ~bitcasts =
  let memo = Tbl.create 64 and gathering = Tbl.create 64 in
  let whole s = is_invalid s || shape s = [] in
  let full s sh =
    if whole s || equal_shape (shape s) sh then s else expand s sh
  in
  let lanewise u =
    is_elementwise u
    && (not (Lanes.is_shape_changing_bitcast u))
    && shape u <> []
    && List.for_all
         (fun s -> whole s || List.compare_lengths (shape s) (shape u) = 0)
         (src u)
  in
  let elementwise u = lanewise u && ((not (is Op.Bitcast u)) || bitcasts u) in
  let under = element (Indexing.memo ()) in
  (* Whether [x] views an elementwise operation whose lanes in the slice at
     [idx] are distinct elements of it. *)
  let rec base x = if view x then base (nth x 0) else x in
  let distinct x idx =
    view x
    && elementwise (base x)
    &&
    let block = Lanes.sizes (List.drop (List.length idx) (shape x)) in
    let element i = under x (List.map int (idx @ i)) in
    let lanes = List.map element (Lanes.positions block) in
    let at l = List.for_all is_literal (List.tl (src l)) in
    let seen = Tbl.create 64 in
    List.iter (fun l -> Tbl.replace seen l ()) lanes;
    lanes <> [] && List.for_all at lanes && Tbl.length seen = List.length lanes
  in
  (* [x], views of an elementwise operation, as the operation on its sources
     viewed alike. *)
  let rec moved x =
    if not (view x) then x
    else
      let e = moved (nth x 0) in
      let viewed s = if whole s then s else mop (full s (shape e)) (marg x) in
      replace e ~src:(List.map viewed (src e))
  in
  let rec slice x idx =
    let in_lanes x = not (narrow && gathers x idx) in
    let seen = Tbl.listed memo x in
    match List.assoc_opt idx seen with
    | Some sl -> sl
    | None ->
        let sl =
          if idx = [] then x
          else if distinct x idx && in_lanes (moved x) then parts (moved x) idx
          else if elementwise x && in_lanes x then parts x idx
          else
            let block = List.drop (List.length idx) (shape x) in
            if block = [] then under x (List.map int idx)
            else if lanes && all_known block then
              let lane i = Lanes.at x (idx @ i) in
              reshape
                (stack (List.map lane (Lanes.positions (Lanes.sizes block))))
                block
            else Lanes.at x idx
        in
        Tbl.replace memo x ((idx, sl) :: seen);
        sl
  (* The operation [x] on its sources' slices at [idx], which the caller has
     decided to compute in its own lanes. *)
  and parts x idx =
    let part s = if whole s then s else slice (full s (shape x)) idx in
    replace x ~src:(List.map part (src x))
  (* Whether [x] is computed in its slice at [idx] from a load whose lanes are
     from places that are no neighbours. *)
  and gathers x idx =
    let seen = Tbl.listed gathering x in
    match List.assoc_opt idx seen with
    | Some gathers -> gathers
    | None ->
        let e = if lanewise (base x) then moved x else x in
        let reads s = (not (whole s)) && gathers (full s (shape e)) idx in
        let found =
          if lanewise e then List.exists reads (src e) else scattered x idx
        in
        Tbl.replace gathering x ((idx, found) :: seen);
        found
  (* A slice's lanes run along the last axis of its block, so the places of the
     first two tell the step between all of them. *)
  and scattered x idx =
    let place i =
      match src (under x (List.map int (idx @ i))) with
      | e :: at when is Op.Index e -> (
          match (src e, List.map ssimplify at) with
          | [ buf; i ], at when all_known at ->
              Some (buf, get_idx (slice i (Lanes.sizes at)))
          | _ -> None)
      | _ -> None
    in
    let block = Lanes.sizes (List.drop (List.length idx) (shape x)) in
    match List.map place (List.take 2 (Lanes.positions block)) with
    | [ Some (x, i); Some (y, j) ] -> (
        x != y
        ||
        match ssimplify O.(j - i) with
        | Int n -> n <> 0 && n <> 1
        | Sym _ -> true)
    | _ -> false
  in
  slice

(* The last and the widest output axes with more than one lane. The last wins a
   tie. Both are zero when no axis has more than one lane. *)
let wide_axes out =
  let rec loop i last widest width = function
    | [] -> (last, widest)
    | n :: ns when n <= 1 -> loop (i + 1) last widest width ns
    | n :: ns when n >= width -> loop (i + 1) i i n ns
    | _ :: ns -> loop (i + 1) i widest width ns
  in
  loop 0 0 0 1 out

(* The gates of the elements of storage that the lane [at] of [inp] reads. *)
let gates inp =
  let slice = slicer ~lanes:false ~narrow:false ~bitcasts:(Fun.const true)
  and under = element (Indexing.memo ()) in
  let gate u =
    if not (is Op.Index u && shape u = []) then None
    else
      match src (under (nth u 0) (List.tl (src u))) with
      | x :: at when is Op.Index x -> (
          match (src x, List.map ssimplify at) with
          | [ _; i ], at when all_known at ->
              Some (get_valid (slice i (Lanes.sizes at)))
          | _ -> None)
      | _ -> None
  in
  fun at -> List.filter_map gate (toposort ~calls:Skip (slice inp at))

(* Whether the reduce [r] combines runs along its widest output axis, a vector a
   run, on [ren], or its lanes one by one. On a renderer that computes on
   vectors a sum of products does, and so does any reduce where tolk fills
   vector registers, since no compiler makes vectors of its lanes. The lanes of
   a running sum leave out of the elements they read those past their own:
   combined one by one, each goes on from the one before. *)
let in_vectors (ren : Renderer.t) r =
  let _, num_axes = reduce_arg r and inp = nth r 0 in
  let dims = max_shape inp in
  let axis = num_axes + snd (wide_axes (List.drop num_axes dims)) in
  let width = if axis < List.length dims then List.nth dims axis else 1 in
  let alike () =
    let gates = gates inp in
    let at k = gates (List.mapi (fun a _ -> if a = axis then k else 0) dims) in
    List.equal ( == ) (at 0) (at (width - 1))
  in
  ren.vector_lanes > 1
  && (Option.is_some (Mulacc.factors ren r)
     || (Renderer.fills_vectors ren && width >= least_run && alike ()))

(* A reduce in runs has them along its widest lane axis, the last of them on a
   tie, whose lanes a conversion that differs along it computes at once
   ({!Heuristic_host.conversion_lanes}). Where that is not its last wide axis,
   [r] reduces a source whose output axes put it last, its running values held
   in that order and permuted back once reduced. *)
let widest (ren : Renderer.t) r =
  let _, num_axes = reduce_arg r and inp = nth r 0 in
  let out = List.drop num_axes (max_shape inp) in
  let last, axis = wide_axes out in
  if axis = last || not (in_vectors ren r) then None
  else
    let rest = List.filter (( <> ) axis) (upto (List.length out)) in
    let order = rest @ [ axis ] in
    let src = permute inp (upto num_axes @ List.map (( + ) num_axes) order) in
    Some (permute (with_first r src) (Helpers.argsort order))

(* Reducing *)

(* Whether the reduce [r] gives the same bits in any order of its lanes. *)
let any_order r =
  (not (Dtype.is_float (dtype r)))
  && Op.Set.mem (fst (reduce_arg r)) (ops Op.[ Add; Mul; Max; And; Or; Xor ])

(* Whether the lanes of the reduce [r] are combined by halves: on vectors, where
   no compiler does it, to a scalar, and in any order with the same result. A
   vector register holds more than one lane, so [ren] computes on vectors where
   tolk fills them. *)
let halves (ren : Renderer.t) r =
  Renderer.fills_vectors ren && shape r = [] && any_order r

let computed_bytes dt = max 4 (Dtype.itemsize dt)

let rec blocks n = function
  | [] -> []
  | l -> List.take n l :: blocks n (List.drop n l)

let combine f = function
  | x :: rest -> List.fold_left f x rest
  | [] -> assert false

(* [lanes], scalars that are terms of [outputs] values each, one term after the
   other, combined by [alu] into one term, a vector where it has several values:
   the halves of the terms as two vectors, until fewer than 4 are left or their
   number is odd. *)
let rec halved alu ~outputs lanes =
  let n = List.length lanes in
  let terms = n / outputs in
  if terms < 4 || terms mod 2 <> 0 then
    let term = function [ x ] -> x | xs -> stack xs in
    combine alu (List.map term (blocks outputs lanes))
  else
    let low = stack (List.take (n / 2) lanes)
    and high = stack (List.drop (n / 2) lanes) in
    let both = alu low high in
    halved alu ~outputs (List.init (n / 2) (fun i -> Lanes.at both [ i ]))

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
        if Dtype.is_float (dtype r) then
          Op.equal (fst (reduce_arg r)) Op.Add && Option.is_some file.chains
        else any_order r && Renderer.fills_vectors ren
      in
      let held = List.fold_left (fun n r -> n + (lanes * bytes r)) 0 rs in
      List.for_all (fun r -> ours r && bytes r < file.bytes) rs
      && held <= Renderer.accumulators file * file.bytes
  | _ -> false

let by_lanes ren r =
  let op, num_axes = reduce_arg r and ranges = List.tl (src r) in
  let dims = max_shape (nth r 0) in
  let lanes = Helpers.prod (List.take num_axes dims)
  and outputs = Helpers.prod (List.drop num_axes dims) in
  if ranges = [] || not (apart ren ~outputs ~lanes [ r ]) then None
  else
    (* The running values are one run, so that they fill registers: a run of its
       own for each output took a maximum of flags over 4 rows 1.9 times as
       long. The longer of the outputs and the lanes varies fastest, as in
       {!widest}. *)
    let split = lanes > outputs in
    let x = reshape (nth r 0) [ Int lanes; Int outputs ] in
    let x = if split then permute x [ 1; 0 ] else x in
    let each = reduce (reshape x [ Int (lanes * outputs) ]) op ranges in
    let at i =
      let lane = i / outputs and output = i mod outputs in
      let j = if split then (output * lanes) + lane else i in
      Lanes.at each [ j ]
    in
    let sum =
      halved
        (fun x y -> alu x op [ y ])
        ~outputs
        (List.init (lanes * outputs) at)
    in
    Some (reshape sum (shape r))

(* A term of a reduce: its value, and it combined into a running value. *)
type term = { alone : Ops.t; onto : Ops.t -> Ops.t }

let reduce ?into (ren : Renderer.t) r =
  let op, num_axes = reduce_arg r and inp = nth r 0 in
  let dims = max_shape inp in
  let lanes = Lanes.positions (List.take num_axes dims) in
  let alu x y = Ops.alu x op [ y ] in
  let factors = Mulacc.factors ren r in
  (* A term that [lane] takes of the source: of a sum of products, the product
     of the lanes of its factors, which is added as one multiply-add. *)
  let term =
    match factors with
    | None ->
        fun lane ->
          let x = lane inp in
          { alone = x; onto = (fun acc -> alu acc x) }
    | Some (a, b) ->
        let full x =
          if shape x = [] || equal_shape (shape x) (shape inp) then x
          else expand x (shape inp)
        in
        let a = full a and b = full b in
        fun lane ->
          let lane x = if shape x = [] then x else lane x in
          let a = lane a and b = lane b in
          {
            alone = Ops.alu a Op.Mul [ b ];
            onto = (fun acc -> Ops.alu a Op.Mulacc [ b; acc ]);
          }
  in
  (* A float sum adds its lanes in blocks, each from its first lane, then the
     blocks' sums in order. *)
  let combined terms =
    let block = function
      | t :: rest -> List.fold_left (fun acc t -> t.onto acc) t.alone rest
      | [] -> assert false
    in
    if Op.equal op Op.Add && Dtype.is_float (dtype r) then
      combine alu (List.map block (blocks Chains.chain terms))
    else block terms
  in
  (* The running value combined with the terms of a trip: with none unrolled,
     its one term, else the lanes' value. *)
  let onto acc terms =
    match (acc, terms) with
    | None, _ -> combined terms
    | Some acc, [ t ] when num_axes = 0 -> t.onto acc
    | Some acc, _ -> alu acc (combined terms)
  in
  (* A sum of products on a renderer that computes on vectors sums each run of
     its last wide axis, the widest ([widest]), with the axes of one lane after
     it, as one vector: each unrolled lane's products of a run are one vector of
     the run's lanes, in their order, which the multiply-adds add into the run's
     running sums. So a matrix product holds its block of the output as rows of
     vectors, each step a rank-1 update of a broadcast by a vector (Van Zee and
     van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS
     Functionality", ACM TOMS 41(3), 2015, Figure 11). *)
  let by_runs () =
    let out = List.drop num_axes dims in
    let last_wide, _ = wide_axes out in
    let width = Helpers.prod (List.drop last_wide out) in
    let wide = width >= least_run in
    (* A fused product under no selection gathers nothing: its runs convert its
       narrow floats in their own lanes. This is fitted to products of bfloat16
       and of float16 for 1024 by 3 outputs, which gathered take 1.03 and 1.04
       times as long in machine code on a Core Ultra 5 235, and 1.21 and 1.13 by
       Clang. One under a selection gathers. This is fitted to 65536 sums of 8
       float32 squares under a mask, whose stored flags are else compared one at
       a time, with 28 multiply-adds for 7. A selection inside a factor doesn't
       count. *)
    let plain = Option.is_some factors && is Op.Mul (base inp) in
    let slice =
      slicer ~lanes:wide
        ~narrow:(wide && (not plain) && width < register_lanes ren (dtype r))
        ~bitcasts:(fun u -> wide && in_runs ren ~width (dtype r) u)
    in
    let run acc j =
      onto acc (List.map (fun k -> term (fun x -> slice x (k @ j))) lanes)
    in
    let stacked f runs =
      reshape (stack (List.map f runs)) (List.drop num_axes (shape inp))
    in
    match Lanes.positions (List.take last_wide out) with
    | [ [] ] -> run into []
    | runs ->
        let held j = Option.map (fun acc -> slice acc j) into in
        stacked (fun j -> run (held j) j) runs
  in
  match through_cores ?into ~lanes r with
  | Some x -> x
  | None when halves ren r ->
      let x = halved alu ~outputs:1 (List.map (Lanes.at inp) lanes) in
      Option.fold ~none:x ~some:(fun acc -> alu acc x) into
  | None when in_vectors ren r -> by_runs ()
  | None when num_axes = 0 -> onto into [ term Fun.id ]
  | None -> onto into (List.map (fun k -> term (fun x -> Lanes.at x k)) lanes)

let accumulated ~slot r combined =
  let inp = nth r 0 and op, _ = reduce_arg r in
  let closed u = List.memq u (List.tl (src r)) in
  let around = List.filter (Fun.negate closed) (Nodes.to_list (ranges inp)) in
  let acc = alloc_like ~slot ~addrspace:Dtype.Reg r in
  let init = store (after acc around) (const (identity_element op (dtype r))) in
  load (after acc [ combined acc init ]) []
