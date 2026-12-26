(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
open Heuristic_common

(* The host

   On the host ([CPU] device) a kernel's lanes are counted in its target's
   vector registers: a register of [bytes] holds [bytes / e] lanes of a type
   that computes in [e] bytes. C computes a type narrower than 4 bytes as an
   [int] or a [float], so its lanes take 4 bytes each. A host renderer that does
   not know its registers, as riscv64's, keeps the host's vectors but takes
   tinygrad's upcasts and unroll. *)

(* The powers of two from the largest at most [cap] down to 2. *)
let pow2s_within cap =
  let rec largest p = if 2 * p > cap then p else largest (2 * p) in
  let rec down p = if p < 2 then [] else p :: down (p / 2) in
  down (largest 1)

let rec down_from n = if n < 2 then [] else n :: down_from (n - 1)

(* Upcasts [axis] by the first of [amounts] that divides it and [keep]
   admits. *)
let tile_split k axis amounts ~keep =
  match
    List.find_opt (fun n -> divisible (shape_at k axis) n && keep n) amounts
  with
  | Some n -> ignore (try_split k axis n Opt.Upcast)
  | None -> ()

let on_host k = (K.ren k).target.device = "CPU"
let registers k = if on_host k then (K.ren k).registers else None
let budgeted k = Option.is_some (registers k)
let computed_bytes = Unrolled.computed_bytes

(* The accumulators a kernel holds at once take at most {!Renderer.accumulators}
   of the registers: 8 of AVX2's 16, a tile of 16 floats by 4 rows. The operands
   they read take the rest. Past them they spill a loop-carried value into the
   chain it delays. Every reduce holds one accumulator for each output lane, as
   many to a register as fit and as its stores write at consecutive addresses,
   since Clang packs registers as wide as the stores. The unrolled lanes that
   have running values of their own ({!Unrolled.by_lanes}) are left out:
   [unrolled_lanes] counts those of a loop. Counted here beside the sums around
   their loop, they keep one kernel's 32 lanes from unrolling, which take it
   from 13.6 us to 1.0 on a Core Ultra 5 235. *)

(* The longest reduce axis that the unroll takes whole, which no group pads. *)
let unroll_whole = 32

(* Whether the reduces [a] and [b] hold their accumulators at once: they close a
   common range, as two sums of one loop, one runs inside a loop the other
   closes, or one's value is a source of the other's body, which holds that
   value's lanes through its loop. A sum whose loop runs after another's, as the
   remainder of a product summed after its main loop, holds its accumulators
   once the other's are done. *)
let together a b =
  let inside a b =
    List.exists (fun r -> Nodes.mem r (ranges a)) (ended_ranges b)
  in
  let feeds a b = Nodes.mem a (backward_slice ~calls:Skip b) in
  a == b
  || List.exists (fun r -> List.memq r (ended_ranges b)) (ended_ranges a)
  || inside a b || inside b a || feeds a b || feeds b a

(* On a host that knows its registers, the last unrollable axis of [k]'s
   contraction where the kernel's last unrollable axis is a sum's that does not
   run at once with the contraction and sums fewer terms, as the remainder of a
   product summed in a loop after its main loop: unrolled, the remainder would
   leave the product's loop, which holds the kernel's work, one dependency chain
   an accumulator. A sum of at least the contraction's terms keeps the unroll:
   lorenz's r_32_3_2_4_3_400, a contraction of 3 terms beside a sum of 400, ran
   2.6 times slower with its contraction unrolled. *)
let contraction_unroll k =
  let rngs = K.rngs k and dims = List.rev (K.upcastable_dims ~reduce:true k) in
  let closing r =
    List.find_opt (fun u -> List.memq r (ended_ranges u)) (K.reduceops k)
  in
  (* The terms [u] sums: the product of the extents of the ranges it closes. *)
  let terms u =
    List.fold_left
      (fun n r ->
        match List.find_index (fun x -> x == r) rngs with
        | Some i -> Bigint.mul n (size_at k i)
        | None -> n)
      Bigint.one (ended_ranges u)
  in
  match (contracted k, dims) with
  | [], _ | _, [] -> None
  | _ when not (budgeted k) -> None
  | over, last_axis :: _ -> (
      match (closing (List.nth rngs last_axis), closing (List.hd over)) with
      | Some sum, Some product
        when (not (together sum product))
             && Bigint.gt (terms product) (terms sum) ->
          List.find_opt (fun axis -> List.memq (List.nth rngs axis) over) dims
      | _ -> None)

(* The axis the unroll of [k] takes whole if it unrolls it: the last unrollable
   axis, of at most [unroll_whole], where the contraction does not take the
   unroll ({!contraction_unroll}). A contraction's axis is unrolled whole only
   where that fits, and by 4 otherwise. *)
let whole_unroll k =
  match (contraction_unroll k, List.rev (K.upcastable_dims ~reduce:true k)) with
  | None, axis :: _ -> (
      match known_size (shape_at k axis) with
      | Some n when Bigint.(leq n (of_int unroll_whole)) -> Some axis
      | _ -> None)
  | _ -> None

(* The registers the accumulators of [k]'s reduces take once [upcast], if any,
   upcasts an axis by [n] lanes: the most that a reduce and the reduces it runs
   at once with take. *)
let held ?upcast ?unroll k (file : Renderer.registers) =
  let rngs = K.rngs k and shape = K.full_shape k in
  let lanes = match upcast with Some (_, n) -> n | None -> 1 in
  let axis_size r =
    match List.find_index (fun x -> x == r) rngs with
    | Some i -> Option.map Bigint.to_int (known_size (List.nth shape i))
    | None -> Some 1
  in
  let output =
    List.fold_left
      (fun n i -> n * Bigint.to_int (size_at k i))
      lanes
      (K.axes_of ~reduce:false k [ Upcast ])
  in
  (* The lanes a store writes at consecutive addresses, the upcast [upcast]
     among them: Clang packs a register with no more of them. *)
  let stride r i = Option.map Bigint.to_int (stride r i) in
  let run i =
    let upcast_terms =
      List.filter_map
        (fun (axis, r) ->
          let size =
            match upcast with
            | Some (a, n) when a = axis -> Some n
            | _ when axis_type r = Upcast -> axis_size r
            | _ -> None
          in
          match (size, stride r i) with
          | Some n, Some s -> Some (s, n)
          | _ -> None)
        (List.mapi (fun axis r -> (axis, r)) rngs)
    in
    let rec extend c =
      match List.assoc_opt c upcast_terms with
      | Some n when n > 1 -> extend (c * n)
      | _ -> c
    in
    extend 1
  in
  let stored = stored_addresses k in
  let packed =
    List.fold_left
      (fun c b -> if List.memq b stored then max c (run (idx b)) else c)
      1 (K.bufs k)
  in
  let taken u =
    let per = min (max 1 (file.bytes / computed_bytes (dtype u))) packed in
    (output + per - 1) / per
  in
  let reduces = K.reduceops k in
  (* A sum whose ranges the unroll takes whole, or will ({!whole_unroll}), has
     no loop: it runs as straight-line code beside the results of the sums it is
     combined with. *)
  let whole r =
    axis_type r = Upcast
    ||
    match unroll with
    | Some (a, n) when List.nth rngs a == r -> n = 0 || axis_size r = Some n
    | _ -> false
  in
  let last =
    if unroll = None then Option.map (List.nth rngs) (whole_unroll k) else None
  in
  let ahead r = Option.fold ~none:false ~some:(( == ) r) last in
  let straight u =
    List.for_all (fun r -> whole r || ahead r) (ended_ranges u)
  in
  let at_once u v = together u v || straight u || straight v in
  List.fold_left
    (fun most u ->
      List.fold_left
        (fun n v -> if at_once u v then n + taken v else n)
        0 reduces
      |> max most)
    0 reduces

(* A conversion computes as one vector the lanes upcast of every axis its value
   reads, and on the host the number of them decides whether a product unrolls
   its sum: gpt-oss's key and value projection, with a bfloat16 matrix of 512
   columns, takes 1.9 times as long unrolled by 4, 128 lanes, as with no unroll.
   So on the host a conversion takes at most [converted_lanes]. Its lanes are
   those holding distinct values: [n] lanes of an axis read as a quotient by [d]
   hold [n / gcd n d], as a block of rows reads its expert once, and a reduce's
   lanes are summed before it. A float sum of products computes a conversion
   that differs along its widest output axis one run at a time
   ({!conversion_lanes}): MXFP4's decode, in gpt-oss's routed product, so takes
   4 experts by 16 rows unrolled by 8 codes, within this budget, and ran 2-3
   times as fast as in 4 experts by 3 rows unrolled by 4. *)
let converted_lanes = 64

(* The most lanes a conversion of [k] computes at once once [upcast] and
   [unroll] are applied. *)
let conversion_lanes ?upcast ?unroll k =
  let lanes axis r =
    let size () = Bigint.to_int (size_at k axis) in
    match (upcast, unroll) with
    | Some (a, n), _ when a = axis -> n
    | _, Some (a, n) when a = axis -> if n = 0 then size () else n
    | _ -> if axis_type r = Upcast then size () else 1
  in
  let upcasts =
    List.filter_map
      (fun (axis, r) ->
        let n = lanes axis r in
        if n > 1 then Some (r, n) else None)
      (List.mapi (fun axis r -> (axis, r)) (K.rngs k))
  in
  let merge a b =
    List.fold_left
      (fun acc (r, n) ->
        match List.assq_opt r acc with
        | Some m when m >= n -> acc
        | _ -> (r, n) :: List.remove_assq r acc)
      a b
  in
  (* The lanes of each upcast axis along which [u]'s value differs. *)
  let known = Tbl.create 64 in
  let rec spread u =
    match Tbl.find_opt known u with
    | Some s -> s
    | None ->
        let s =
          match List.assq_opt u upcasts with
          | Some n -> [ (u, n) ]
          | None when op u = Op.Reduce ->
              List.filter
                (fun (r, _) -> not (List.memq r (List.tl (src u))))
                (spread (nth u 0))
          | None -> (
              let s =
                List.fold_left (fun acc x -> merge acc (spread x)) [] (src u)
              in
              let divisor =
                if op u = Op.Div then int_literal (nth u 1) else None
              in
              match divisor with
              | Some d ->
                  List.map (fun (r, n) -> (r, n / gcd_with n (Bigint.abs d))) s
              | None -> s)
        in
        Tbl.replace known u s;
        s
  in
  (* A float sum of products on a renderer that computes on vectors computes its
     product one run of its widest output axis at a time, for each unrolled lane
     ([Unrolled.reduce]), through elementwise operations and views of them that
     read distinct lanes in a run: a conversion that differs along that axis
     with all its lanes computes a run's lanes, and one that a broadcast repeats
     along it computes its own lanes whole. Of widest axes of one width the run
     takes one, so a conversion is counted by runs only where it differs along
     each. *)
  let reduced r =
    List.exists (fun red -> List.memq r (List.tl (src red))) (K.reduceops k)
  in
  let by_runs =
    if (K.ren k).vector_lanes <= 1 then []
    else
      List.filter_map
        (fun red ->
          match arg red with
          | Reduce { op = Op.Add; _ }
            when op (nth red 0) = Op.Mul
                 && Dtype.mem (dtype red) Dtype.[ Float32; Float64 ] ->
              Some (backward_slice_with_self ~calls:Skip (nth red 0))
          | _ -> None)
        (K.reduceops k)
  in
  let widest =
    List.fold_left (fun w (r, n) -> if reduced r then w else max w n) 1 upcasts
  in
  let in_runs s =
    List.for_all
      (fun (r, n) -> reduced r || n < widest || List.assq_opt r s = Some n)
      upcasts
  in
  let converted u =
    let s = spread u in
    if List.exists (Nodes.mem u) by_runs && in_runs s then widest
    else List.fold_left (fun n (_, l) -> n * l) 1 s
  in
  List.fold_left
    (fun most u -> if op u <> Op.Cast then most else max most (converted u))
    1
    (toposort ~calls:Skip (K.ast k))

(* An iteration computes the lanes of every upcast axis, those of an unrolled
   reduce among them, and the C compiler's time grows much faster than its lanes
   where they put together vectors gathered from apart: rune's contraction of 8
   groups of rows read at indices read from memory, which multiplies its output
   lanes by its 16 rows unrolled, compiles in 0.04 s at 64 lanes, 0.23 s at 256,
   0.9-1.1 s at 512 and 5.3 s at 1024. Past 512 an unroll ran no faster: a
   product of 64 output lanes summed over 32 values unrolled whole, 2048 lanes,
   took 605-629 us, and 517-533 us with 16 output lanes. So on the host an
   iteration computes at most [iteration_lanes], and an output upcast leaves
   room for an unroll ([unroll_lanes]), as tinygrad's 32 output lanes leave room
   below its 64 for it: that contraction then takes 32 output lanes and keeps
   its rows unrolled, loaded outside its output loop. *)
let iteration_lanes = 512

(* The fewest lanes the unroll of [k] would take: an axis it takes whole
   ({!whole_unroll}) whole, 4 otherwise. *)
let unroll_lanes k =
  match (whole_unroll k, K.upcastable_dims ~reduce:true k) with
  | Some axis, _ -> Bigint.to_int (size_at k axis)
  | None, [] -> 1
  | None, _ -> 4

(* The lanes an iteration of [k] computes once [upcast] and [unroll] are
   applied, those the unroll would take after an upcast alone among them, if its
   upcast axes' sizes are known. *)
let lanes_after ?upcast ?unroll k =
  let by = function
    | Some (_, n) when n > 0 -> n
    | Some (axis, _) -> Bigint.to_int (size_at k axis)
    | None -> 1
  in
  let room =
    if Option.is_some upcast && Option.is_none unroll then unroll_lanes k else 1
  in
  Option.map
    (fun n -> Bigint.to_int n * by upcast * by unroll * room)
    (known_size (K.upcast_size k))

(* Whether [k] stays within the host's budget once [upcast] and [unroll] are
   applied: its accumulators take at most {!Renderer.accumulators}, a conversion
   takes at most [converted_lanes] and an iteration at most [iteration_lanes];
   always off the host. *)
let within_file ?upcast ?unroll k =
  match registers k with
  | None -> true
  | Some file -> (
      held ?upcast ?unroll k file <= Renderer.accumulators file
      && conversion_lanes ?upcast ?unroll k <= converted_lanes
      &&
      match lanes_after ?upcast ?unroll k with
      | Some n -> n <= iteration_lanes
      | None -> false)

(* A thread's registers

   On a target that states a thread's registers
   ({!Renderer.t.thread_registers}), an upcast or an unroll is taken only where
   the kernel's values, each in the lanes it then has, hold at most that many
   32-bit registers at once, counted in the order the linearizer lists the
   kernel ({!live_registers}). A compiler schedules the values otherwise, so the
   count is no register count: it overstates where the compiler shortens what is
   live, as a map of 3905 operations counts 258 where ptxas allocates 28, and
   understates a transcendental, one operation before it is decomposed. The
   bound is a threshold measured against ptxas's spills to local memory, which
   make a kernel run many times slower.

   Counted serially ([Serial]), a value no reduce reads takes its registers in
   one lane: the compiler runs what a contraction stores through, a map of each
   output, one lane at a time. Qwen4's 260-output projections, stored through
   silu and a sigmoid, count 301 and 274 at 16 lanes where ptxas allocates 104
   and 80. *)

let words dt =
  if Dtype.mem dt Dtype.weaks then 1 else max 1 ((Dtype.itemsize dt + 3) / 4)

(* The lanes of [u]: the product of the bounds of the upcast ranges it runs
   inside. *)
let value_lanes u =
  let bound r =
    match src r with
    | b :: _ when is_literal b -> (
        match value b with
        | #Dtype.value as v -> Dtype.Value.to_int v
        | `Invalid -> 1)
    | _ -> invalid_arg "Heuristic.live_registers: an upcast range's bound"
  in
  Nodes.fold
    (fun r n -> if Axis_type.equal (axis_type r) Upcast then n * bound r else n)
    (ranges u) 1

(* A kernel's nodes in the order the linearizer lists them, where [last.(i)] is
   the position of the last node that reads node [i], [holds.(i)] whether node
   [i] is a value that holds registers, [stored.(i)] whether, in a kernel that
   reduces, node [i] is a value other than a load that no reduce reads, directly
   or through other values: what the kernel computes from its reduces' results
   to store; and [tail.(i)] the position of the last such value that reads node
   [i], directly or through other values, or [-1]. *)
type values = {
  order : t array;
  last : int array;
  holds : bool array;
  stored : bool array;
  tail : int array;
}

let values sink =
  let order = to_array (Linearizer.linearize sink) in
  let n = Array.length order in
  let position = Tbl.create n in
  Array.iteri (fun i u -> Tbl.replace position u i) order;
  let last = Array.init n Fun.id and read = Array.make n false in
  Array.iteri
    (fun i u ->
      let elementwise = is_elementwise u in
      List.iter
        (fun s ->
          match Tbl.find_opt position s with
          | None -> ()
          | Some j ->
              last.(j) <- max last.(j) i;
              if elementwise then read.(j) <- true)
        (src_without_body u))
    order;
  let holds =
    Array.mapi
      (fun i u ->
        match op u with
        | Op.Const -> false
        | Op.Load -> true
        | o -> Op.Set.mem o Op.Set.elementwise || read.(i))
      order
  in
  (* Readers follow what they read, so a sweep from the end sees each node's
     readers first. *)
  let reduces = Array.exists (fun u -> op u = Op.Reduce) order in
  let reduced = Array.make n false
  and stored = Array.make n false
  and tail = Array.make n (-1) in
  for i = n - 1 downto 0 do
    let u = order.(i) in
    let reduce = op u = Op.Reduce in
    stored.(i) <- reduces && (not reduce) && op u <> Op.Load && not reduced.(i);
    if stored.(i) then tail.(i) <- max tail.(i) i;
    List.iter
      (fun s ->
        match Tbl.find_opt position s with
        | Some j ->
            if reduce || reduced.(i) then reduced.(j) <- true;
            tail.(j) <- max tail.(j) tail.(i)
        | None -> ())
      (src_without_body u)
  done;
  { order; last; holds; stored; tail }

(* A sweep of what each place takes less what it frees. *)
let peak n ~last weight =
  let change = Array.make (n + 1) 0 in
  for i = 0 to n - 1 do
    let w = weight i and free = last i + 1 in
    change.(i) <- change.(i) + w;
    change.(free) <- change.(free) - w
  done;
  let live = ref 0 and most = ref 0 in
  for i = 0 to n do
    live := !live + change.(i);
    if !live > !most then most := !live
  done;
  !most

(* The most registers [v] holds at once, a value taking [weight] of its node
   from its node to its last reader, or the position [until] gives it. *)
let held_at_once ?(until = fun v i -> v.last.(i)) v weight =
  peak (Array.length v.order) ~last:(until v) (fun i ->
      if v.holds.(i) then weight i v.order.(i) else 0)

let live_registers sink =
  held_at_once (values sink) (fun _ u -> words (dtype u) * value_lanes u)

type thread = { budget : int; values : values }

let thread k =
  Option.map
    (fun budget -> { budget; values = values (K.ast k) })
    (K.ren k).thread_registers

type count = All | Serial | Stores

let within_thread ?(count = All) t splits k =
  match t with
  | None -> true
  | Some { budget; values } ->
      let grown (axis, n) =
        let n = if n > 0 then n else Bigint.to_int (size_at k axis) in
        (List.nth (K.rngs k) axis, n)
      in
      let splits = List.map grown splits in
      let lanes u =
        let inside = ranges u in
        List.fold_left
          (fun w (r, n) -> if Nodes.mem r inside then w * n else w)
          (words (dtype u) * value_lanes u)
          splits
      in
      let weight i u =
        match count with
        | (Serial | Stores) when values.stored.(i) -> words (dtype u)
        | Stores when op u <> Op.Reduce -> 0
        | All | Serial | Stores -> lanes u
      in
      (* Counted a lane at a time, what is stored still holds each reduce's
         results in their lanes until its last value that reads them. *)
      let until v i =
        match count with
        | (Serial | Stores) when op v.order.(i) = Op.Reduce ->
            max v.last.(i) v.tail.(i)
        | All | Serial | Stores -> v.last.(i)
      in
      held_at_once ~until values weight <= budget

let fits t ?count ?upcast ?unroll k =
  within_file ?upcast ?unroll k
  && within_thread ?count t (List.filter_map Fun.id [ upcast; unroll ]) k

(* Whether [k] sums products. *)
let sums_products k = List.exists sums_product (K.reduceops k)

(* The fewest terms of a block of a sum that an access reading an output axis
   apart may read once ({!stored_contiguous}): 16, the float32 lanes of the 64
   bytes a sum unrolls at most at once ({!unroll_vector}), so that such an
   access is loaded apart at most once an unrolled step. *)
let block_terms = 16

(* On the host, the first output upcast of a reduce kernel takes the axis its
   stores write at unit stride to a host vector of the accumulators' type
   ([host_vector_bytes]), the largest power of two that divides it and fits: as
   the target's vector width splits a contiguous dimension, its stores fill each
   register. Every access that reads the axis must read it at unit stride, or,
   in a kernel that sums products, read it apart in one of two ways. It may
   gather it as a transpose: read at unit stride the last reduce axis it reads,
   past which every reduce axis is short enough to unroll whole, as the rows of
   a matrix stored [out; in] are read by a product summed along [in], or a row
   of MXFP4 codes, two codes a byte, by its bytes. Such an access's lanes along
   the axis are the columns of the rows it loads along the sum, which code
   generation computes by an in-register transpose ({!Codegen}) for the
   products' vectors, and the axis is said to be gathered. Or it may read the
   sum only in blocks of at least [block_terms] consecutive terms, as a row's
   scales are read once a block of its codes: its lanes are loaded apart once a
   block. A block is the run of the last reduce axis the access reads times the
   terms of the reduce axes after it whose loops run around the access, so an
   access read on every term of its own sum is no block of a sibling sum's. *)
let stored_contiguous k =
  let stored = stored_addresses k in
  let unit r i = List.exists (fun t -> t == r) (split_uop i Op.Add) in
  (* The reduce axes, the last first, in a kernel that sums products. *)
  let summed =
    if not (sums_products k) then []
    else
      List.rev_map
        (fun a -> (List.nth (K.rngs k) a, known_size (shape_at k a)))
        (K.upcastable_dims ~reduce:true k)
  in
  (* The last reduce axis [b] reads, and the reduce axes after it. *)
  let rec innermost b after = function
    | [] -> None
    | (s, _) :: _ when reads s b -> Some (s, after)
    | a :: rest -> innermost b (a :: after) rest
  in
  let short (_, n) =
    match n with Some n -> Bigint.(leq n (of_int 3)) | None -> false
  in
  let gathers r b =
    (not (unit r (idx b)))
    &&
    match innermost b [] summed with
    | Some (s, after) -> unit s (idx b) && List.for_all short after
    | None -> false
  in
  (* The reduce axes whose loops run around [b]: those of each reduce whose
     value reads it. A sibling reduce's loop runs apart. *)
  let around b =
    List.concat_map
      (fun u ->
        if Nodes.mem b (backward_slice ~calls:Skip (nth u 0)) then
          List.tl (src u)
        else [])
      (K.reduceops k)
  in
  (* An axis of unknown size counts 1. *)
  let blocked b =
    match innermost b [] summed with
    | Some (s, after) ->
        let around = around b in
        let terms t (a, n) =
          if List.memq a around then
            Bigint.mul t (Option.value n ~default:Bigint.one)
          else t
        in
        let n = List.fold_left terms (run (idx b) s) after in
        Bigint.(geq n (of_int block_terms))
    | None -> false
  in
  List.find_map
    (fun axis ->
      let r = List.nth (K.rngs k) axis in
      let readers = List.filter (reads r) (K.bufs k) in
      if
        List.exists (fun b -> List.memq b stored && unit r (idx b)) (K.bufs k)
        && List.for_all
             (fun b -> unit r (idx b) || gathers r b || blocked b)
             readers
      then Some (axis, List.filter (gathers r) readers)
      else None)
    (List.rev (K.upcastable_dims k))

(* On the host, a kernel without a reduce computes its upcast lanes as vectors,
   and its output axis is upcast until one value spans [host_vector_bytes]: the
   lanes give the core independent work while each lane waits on the latency of
   its chain. A kernel whose own operations already hold [host_ilp] independent
   operations for each step of its longest chain gains nothing from lanes and
   pays for them in compile time, which grows with lanes times operations: it
   takes no upcast after its masked axes. A kernel of several stores takes lanes
   where any value it computes would alone: a sine or a sum of eight terms, each
   with lanes in a loop of its own, loses nothing by sharing one with a value of
   many independent operations. *)
let host_vector_bytes = 64
let host_ilp = 5
let host_elementwise k = on_host k && K.reduceops k = []

(* The operations of each value [k] stores, the addresses aside. *)
let stored_operations k =
  let operations v =
    List.filter is_elementwise
      (toposort ~calls:Skip ~gate:(fun u -> op u <> Op.Index) v)
  in
  List.filter_map
    (fun u -> if op u = Op.Store then Some (operations (nth u 1)) else None)
    (toposort ~calls:Skip (K.ast k))

(* The arithmetic operations of [operations] for each of their longest chain: a
   conversion of a value is no step of it. *)
let parallel_operations operations =
  let depth = Tbl.create 64 in
  let step u = if Op.Set.mem (op u) Op.Set.alu then 1 else 0 in
  let longest =
    List.fold_left
      (fun longest u ->
        let d =
          step u
          + List.fold_left
              (fun d s ->
                max d (Option.value (Tbl.find_opt depth s) ~default:0))
              0 (src u)
        in
        Tbl.replace depth u d;
        max longest d)
      0 operations
  in
  let count = List.fold_left (fun n u -> n + step u) 0 operations in
  if longest = 0 then 0 else count / longest

(* The types [k] reads, writes or computes, but addresses'. *)
let value_dtypes k operations =
  List.filter
    (fun dt -> not (Dtype.mem dt Dtype.weaks))
    (List.map (fun b -> dtype (nth b 0)) (K.bufs k) @ List.map dtype operations)

(* The bytes of the widest of the types [k] stores, reads to store or computes
   them in. *)
let widest_bytes k =
  let types = value_dtypes k (List.concat (stored_operations k)) in
  List.fold_left (fun w dt -> max w (Dtype.itemsize dt)) 1 types

let split_lanes = 16

(* The registers a trip of a light kernel fills: a copy's loop costs as much as
   one of them. *)
let light_registers = 4

(* The vectors of a block of a cut axis: the loops of each block cost its
   setup. *)
let cut_vectors = 8

(* Whether the axis [r] of [k] may be cut ({!K.cut}): each axis is an output's,
   none has taken lanes, and no loop over [r] waits for another over it. *)
let cuts k r =
  let runs_in_turn () =
    let ends =
      toposort ~calls:Skip (K.ast k)
      |> List.filter (fun u -> is Op.End u && List.memq r (ended_ranges u))
    in
    let waits u =
      List.exists (fun v -> v != u && reaches ~calls:Skip u v) ends
    in
    List.exists waits ends
  in
  List.compare_lengths (K.upcastable_dims k) (K.rngs k) = 0
  && List.is_empty (K.reduceops k)
  && not (runs_in_turn ())

(* The last output axis that a power of two of lanes divides is upcast by the
   largest that fits the vector beside the lanes already upcast, and again while
   the vector has room: a split upcasts at most [split_lanes].

   Clang makes vectors of the loops left without lanes, and instructions are
   selected for what they are given. So where a renderer selects them, a kernel
   of many independent operations takes the lanes of one register, and one whose
   values are each a chain, or copies, those of [light_registers], unless it
   reads at positions it loads, lane by lane: the loop costs a copy as much as
   its vector. An axis they hold is taken whole, as 7 columns, and the next
   fills the rest: the rows would else wait for one another, each as long as its
   chain. Not where it would cost a loop within it its vectors
   ({!Store_lanes.takes_within}). Another is cut where the most lanes it is
   longer than do not divide it: 1026 would else take 2, and 64 rows of 1027 the
   rows of a column. *)
let upcast_vectors k =
  let values = stored_operations k in
  let dtypes = value_dtypes k (List.concat values) in
  let emulated = Decomp_dtype.emulates (K.ren k) in
  let selects = Renderer.selects (K.ren k) in
  let widest = widest_bytes k in
  let rec upcast room =
    let most = min room split_lanes in
    let take axis =
      let size = shape_at k axis in
      let is_longer n =
        match known_size size with
        | Some size -> Bigint.(gt size (of_int n))
        | None -> false
      in
      let take_lanes n () =
        ignore (split k axis n Opt.Upcast);
        upcast (room / n)
      in
      let r = List.nth (K.rngs k) axis in
      if
        selects && is_longer 1
        && (not (is_longer most))
        && not (Store_lanes.takes_within (K.ren k) (K.ast k) r)
      then Some (take_lanes (Bigint.to_int (size_at k axis)))
      else
        match List.find_opt is_longer (pow2s_within room) with
        | Some lanes when selects && (not (divisible size lanes)) && cuts k r ->
            Some (fun () -> K.cut k r ~lanes ~vectors:cut_vectors)
        | _ ->
            Option.map take_lanes
              (List.find_opt (divisible size) (pow2s_within most))
    in
    List.find_map take (List.rev (K.upcastable_dims k))
    |> Option.iter (fun take -> take ())
  in
  let parallel = List.map parallel_operations values in
  let ilp =
    match List.filter (( < ) 0) parallel with
    | [] -> 0
    | n :: ns -> List.fold_left Int.min n ns
  in
  let is_light =
    let looks_up b =
      op_in_backward_slice_with_self ~calls:Skip (idx b) [ Op.Index ]
    in
    List.for_all (( >= ) 1) parallel && not (List.exists looks_up (K.bufs k))
  in
  if debug () >= 4 then
    Format.eprintf "host vectors: %d values, %d operations per step, %d bytes@."
      (List.length values) ilp widest;
  let bytes =
    match registers k with
    | _ when List.exists emulated dtypes -> 0
    | Some file when selects && is_light -> light_registers * file.bytes
    | _ when ilp < host_ilp -> host_vector_bytes
    | Some file when selects -> file.bytes
    | _ -> 0
  in
  match known_size (K.upcast_size k) with
  | Some upcast_size -> upcast (bytes / widest / Bigint.to_int upcast_size)
  | None -> ()

(* The most a pad of a stored axis to 16 bytes of lanes may add, a third of its
   extent ({!upcast_contiguous}): the largest waste measured, every measured one
   winning. *)
let pad_waste = (1, 3)

(* Pads the axis [axis] of [k] to a multiple [up] of [m] where [m] does not
   divide its extent [n], [within n up] admits the pad, and the budget holds [m]
   of it. *)
let padded ~within k axis m =
  match known_size (shape_at k axis) with
  | Some n when Bigint.fits_int n ->
      let n = Bigint.to_int n in
      let up = (n + m - 1) / m * m in
      if n mod m <> 0 && within n up && within_file ~upcast:(axis, m) k then
        ignore (K.apply_opt k (Opt.Padto { axis; amount = m }))
  | _ -> ()

(* The axis the stores write at unit stride, if an upcast may take it whole and
   its lanes and those of the unroll, taken whole too, then decide a gate that
   reads both. A running operation's chunk is one: of the [n²] terms its [n]
   elements reduce, the [n (n - 1) / 2] past an element go, and the others are
   loaded ungated. The reads may have any stride: the chunk's lanes share the
   [n] loads left.

   Such a gate chooses the terms a lane reduces. One that reads the axis alone
   chooses what a lane computes, as the pieces of a stack, and is left: X86
   computes unlike lanes one by one. A sum of 2 terms stored in 10 lanes of two
   pieces took 1.34 times as long as in 5 trips of 2, though by Clang 0.78. *)
let gated_whole k =
  let rngs = K.rngs k and stored = stored_addresses k in
  let gates =
    List.filter_map
      (fun u ->
        if op u = Op.Where && not (reaches_access (nth u 0)) then
          Some (ranges (nth u 0))
        else None)
      (Nodes.to_list (backward_slice ~calls:Skip (K.ast k)))
  in
  let takes unrolled axis =
    let r = List.nth rngs axis and u = List.nth rngs unrolled in
    let decided gate =
      Nodes.mem r gate && Nodes.mem u gate
      && List.for_all
           (fun x -> x == r || x == u || Ops.axis_type x = Upcast)
           (Nodes.to_list gate)
    in
    let is_unit b = List.memq r (split_uop (idx b) Op.Add) in
    List.exists is_unit stored && List.exists decided gates
    &&
    match known_size (shape_at k axis) with
    | Some n when Bigint.(leq n (of_int K.upcast_max)) ->
        within_file ~upcast:(axis, Bigint.to_int n) ~unroll:(unrolled, 0) k
    | _ -> false
  in
  Option.bind (whole_unroll k) (fun unrolled ->
      List.find_opt (takes unrolled) (List.rev (K.upcastable_dims k)))

let upcast_stored ~packed k =
  match (stored_contiguous k, registers k) with
  | None, _ | _, None -> ()
  | Some (axis, gathering), Some file -> (
      if debug () >= 4 then
        Format.eprintf "host contiguous axis : %d of %s@." axis
          (K.colored_shape k);
      let bytes =
        List.fold_left
          (fun b u -> max b (computed_bytes (dtype u)))
          1 (K.reduceops k)
      in
      (* A gathered axis takes one register: the transpose's shuffles grow with
         the registers of a column, which every row of the tile shares. The rows
         then fill the accumulators' budget: the output axis the gathering
         accesses do not read, or read only as a quotient by [d], as a block of
         [d] routed rows reads its expert's matrix, by the largest power of two
         that fits and divides each [d], as BLIS's micro-tile holds [mr] rows of
         [nr] lanes.

         Read from a panel, whose lanes lie together however its operand's do,
         the axis takes a vector, and the rows the output axis that no operand
         along it reads. *)
      let vector = host_vector_bytes / bytes in
      let sharing, lanes, multiple =
        if packed then
          let stored = stored_addresses k and r = List.nth (K.rngs k) axis in
          let operand b = reads r b && not (List.memq b stored) in
          (List.filter operand (K.bufs k), vector, vector)
        else
          let lanes = if gathering = [] then vector else file.bytes / bytes in
          (gathering, lanes, 16 / bytes)
      in
      let rows =
        List.filter_map
          (fun a ->
            let r = List.nth (K.rngs k) a in
            let runs =
              List.filter_map
                (fun b -> if reads r b then Some (run (idx b) r) else None)
                sharing
            in
            if
              sharing = [] || a = axis
              || List.exists (Bigint.equal Bigint.one) runs
            then None
            else Some (r, runs))
          (K.upcastable_dims k)
      in
      (* In a kernel that sums products, an axis longer than 16 bytes of lanes
         whose largest power-of-two divisor holds fewer of them, as a head of
         110 dimensions (2), is padded to a multiple of 16 bytes where the
         padding adds at most [pad_waste] of its extent and the budget holds 16
         bytes of it: its upcast would otherwise stop at that divisor, and runs
         of 1 or 2 floats leave a register mostly empty. 16 bytes is the
         narrowest vector every host computes whole (SSE's, NEON's, half of
         AVX2's): on fudge, x [3328; 440] by 110, 50, 22 and 6 outputs ran 1.6
         to 2.7 times as fast padded to 4 floats, by 9 and 25, odd, 1.2 to 1.5
         times, while padding 36, 44 or 100, runs of 4 already, to 8 ran no
         faster. The padded lanes are computed and never stored. Read from a
         panel, the axis is padded to whole vectors: one thread of mochi ran 12
         products of 40 to 512 rows by 132 to 1000 columns that 16 does not
         divide in 0.94 of the time of the shorter runs. *)
      (if sums_products k then
         (* A sum of weak integers counts more bytes a value than a vector. *)
         let multiple = max 1 multiple and num, den = pad_waste in
         padded k axis multiple ~within:(fun n up ->
             n > multiple && (up - n) * den <= n * num));
      tile_split k axis
        (pow2s_within (min lanes split_lanes))
        ~keep:(fun n -> within_file ~upcast:(axis, n) k);
      match List.rev rows with
      | [] -> ()
      | (r, runs) :: _ -> (
          match List.find_index (fun x -> x == r) (K.rngs k) with
          | None -> ()
          | Some a ->
              let divides n =
                List.for_all
                  (fun d -> Bigint.(equal (rem d (of_int n)) zero))
                  runs
              in
              (* Rows that no access reads as a quotient, more than half the
                 most the budget holds and not a multiple of it, are first
                 padded to a multiple of it: each tile of rows reads the
                 gathered operand again, and the upcasts after take 3, 2 or 1
                 rows where 4 does not divide them and 4 rows by 16 columns
                 where it does, twice the passes of the budget's 8 by 8. A
                 padded row reads its operands at the last real row, ungated
                 (Postrange's pad on the host), and costs its multiply-adds
                 alone: on fudge a bfloat16 product of 5, 7, 17 and 57 rows by
                 [5120; 2880] ran 2.5, 3.5, 2.9 and 1.45 times as fast, of 12
                 rows, which 4 divides, 1.19 times, and AION's CPU embed and
                 generate 1.24 and 1.20 times. Rows half a tile or fewer take
                 one pass already, which a pad would only add work to: 3 rows
                 padded to 8 ran 1.1 times slower (untimed). The padded rows are
                 computed and never stored. *)
              (if runs = [] then
                 match
                   List.find_opt
                     (fun n -> within_file ~upcast:(a, n) k)
                     (pow2s_within split_lanes)
                 with
                 | Some most ->
                     padded k a most ~within:(fun n _ -> 2 * n > most)
                 | None -> ());
              tile_split k a (pow2s_within split_lanes) ~keep:(fun n ->
                  divides n && within_file ~upcast:(a, n) k)))

(* A panel's lanes are a vector's, so an axis read from one is never taken
   whole. *)
let upcast_contiguous ~packed k =
  match if packed then None else gated_whole k with
  | Some axis -> ignore (split k axis 0 Opt.Upcast)
  | None -> upcast_stored ~packed k

(* On the host, a reduce whose last axis unrolls [unrolled] lanes of at most 3
   fills the rest of a vector of [host_vector_bytes] of its type with lanes of
   the next axis [axis], by the largest power of two that divides it: the
   unrolled lanes compute as one vector, and one iteration's work outweighs its
   loop and the loads its unrolled lanes share. A byte of uint4 codes holds two
   lanes, and MXFP4's product unrolls 8 bytes of them beside their pairs. *)
let unroll_vector k ~fits unrolled axis =
  let reduce = List.hd (K.reduceops k) in
  let room = host_vector_bytes / Dtype.itemsize (dtype reduce) / unrolled in
  tile_split k axis (pow2s_within room) ~keep:fits

let unrolled_lanes k r =
  match (registers k, known_size (K.upcast_size k)) with
  | Some file, Some outputs ->
      (* Lanes that another reduce axis has already count as outputs too: a trip
         has as many running values. *)
      let outputs = Bigint.to_int outputs and ren = K.ren k in
      let over_r u = List.memq r (ended_ranges u) in
      let reduces = List.filter over_r (K.reduceops k) in
      let takes lanes =
        let apart = Unrolled.apart ren ~outputs ~lanes in
        (* Integers with no running value a lane, whose outputs fill registers
           or whose lanes don't fit, as 16 of 5 to 7 int32 outputs on AVX2,
           combine two registers of lanes within a trip. By 4 lanes, 7 of 18
           kernels whose outputs fill registers took 1.10 to 1.16 times as long
           on a Core Ultra 5 235. *)
        let in_trip u = Unrolled.halves ren u && not (apart [ u ]) in
        lanes = 4 || apart reduces || List.for_all in_trip reduces
      in
      let most = min (2 * file.bytes / widest_bytes k) K.unroll_max in
      List.filter (fun n -> n >= 4 && takes n) (pow2s_within most)
  | _ -> [ 4 ]

let cut_long_reduce k =
  let is_cut lanes size =
    let is_longer n = Bigint.(gt n (of_int unroll_whole)) in
    Option.fold (known_size size) ~none:false ~some:is_longer
    && not (List.exists (divisible size) lanes)
  in
  match (K.reduceops k, List.rev (K.upcastable_dims ~reduce:true k)) with
  | [ u ], axis :: _ when Unrolled.halves (K.ren k) u ->
      let r = List.nth (K.rngs k) axis in
      let lanes = unrolled_lanes k r in
      if is_cut lanes (shape_at k axis) then
        K.cut_reduce k r ~lanes:(List.hd lanes)
  | _ -> ()

(* An unroll needs fewer than 64 lanes upcast: 16 registers at four lanes a
   register. On the host, fewer registers of lanes than the target has, a
   register holding as many lanes of the reduces' widest type as fit. *)
let unroll_room k =
  match (registers k, known_size (K.upcast_size k)) with
  | None, _ -> holds Sint.(K.upcast_size k < Int 64)
  | Some file, Some lanes ->
      let bytes =
        List.fold_left
          (fun b u -> max b (computed_bytes (dtype u)))
          4 (K.reduceops k)
      in
      ((Bigint.to_int lanes * bytes) + file.bytes - 1) / file.bytes < file.count
  | Some _, None -> false

(* Decodes on the host

   On the host, which streams no contraction, an operand decoded from integer
   codes is decoded again for each of its uses that a tile's lanes do not share.
   Along an output axis that it does not read, or reads only as its quotient by
   [d], [f] outputs read each of its values at one index: every row of a product
   reads its matrix, a block of [d] rows its expert's. That axis is upcast
   first, by the largest amount up to [upcast_max] that divides the axis and one
   such operand's [f] and keeps the kernel within the budget, so the tile's rows
   share one decode of each value (BLIS's fusing factor: as many uses of a value
   loaded into registers as the register set holds). On AVX2, 64 rows by an
   MXFP4 matrix of 1024 by 1024 take 8 rows, their stores apart, and 4 columns
   beside them, where 4 rows decoded each value 16 times; the tiles' 8 trips
   then share a panel of its decoded values ({!Stage.panels}). A prompt's routed
   product in blocks of 16 rows decodes its block's matrix twice. A host that
   does not know its registers takes at most [unbudgeted_rows], upcast_more's
   largest amount. *)
let unbudgeted_rows = 4

let share_decodes k m =
  let operands = List.filter Stage.decoded (src m) in
  let cap = if budgeted k then K.upcast_max else unbudgeted_rows in
  (* The outputs along [axis], of [n], that read one value of [o]. *)
  let shared axis n o =
    let r = List.nth (K.rngs k) axis in
    if Nodes.mem r (ranges o) then run o r else n
  in
  let share axis =
    match known_size (shape_at k axis) with
    | None -> ()
    | Some n ->
        let divides f a = Bigint.(equal (rem f (of_int a)) zero) in
        let shares a =
          List.exists (fun o -> divides (shared axis n o) a) operands
        in
        tile_split k axis (down_from cap) ~keep:(fun a ->
            shares a && within_file ~upcast:(axis, a) k)
  in
  (* later axes first, as an upcast of a whole axis removes it *)
  if operands <> [] then List.iter share (List.rev (K.upcastable_dims k))

(* The rows [share_decodes] takes along an axis whose stores lie apart, as a
   block of routed rows: each row's accumulators then take a register of their
   own, which {!Renderer.accumulators} bounds before [upcast_max] does. *)
let tile_rows (ren : Renderer.t) =
  if ren.target.device <> "CPU" then None
  else
    match ren.registers with
    | Some file -> Some (min K.upcast_max (Renderer.accumulators file))
    | None -> Some unbudgeted_rows

(* The outputs of a reduce of [dt] whose accumulators fill
   {!Renderer.accumulators}, as many lanes to a register as [held] counts: the
   most a tile of the host holds, 8 rows of 8 float32 lanes on AVX2. A host that
   does not know its registers bounds no tile. *)
let tile_outputs (ren : Renderer.t) dt =
  if ren.target.device <> "CPU" then None
  else
    Option.map
      (fun (file : Renderer.registers) ->
        Renderer.accumulators file * max 1 (file.bytes / computed_bytes dt))
      ren.registers

(* A tile enters a value it computes, a narrow float it converts or a value it
   loads at a computed address, into its lanes by shuffles: an insert to gather
   the value and a broadcast of its lane across the run, where the load of a
   stored value broadcasts it. Those take at least the time memory streams a
   byte to a core: counted on Arrow Lake's ports, a bfloat16's entry into an 8
   by 8 tile takes 0.36 to 0.52 cycles, where two cores stream 2.8 bytes a cycle
   each (gpt-oss-20b's head read at 27 GB/s, at 4.8 GHz). A copy of a value
   stored at [dt] moves twice [dt]'s bytes past the value read in place: its
   store, and its reader's load of [dt] in place of the source's, which the copy
   reads instead. So it costs at most an entry a byte, 8 for float32. *)
let copy_entries dt = 2 * Dtype.itemsize dt
let held_registers k file = held k file
