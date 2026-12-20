(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
module V = Dtype.Value

let strf = Printf.sprintf

(* An optimisation that does not apply to a kernel refuses with a reason, which
   [Scheduler.apply_opt] returns. A search refuses most of what it tries and
   reads no reason, so one is written once it is read. *)
exception Refused of string Lazy.t

let refuse why = raise_notrace (Refused why)
let check cond msg = if not cond then refuse (Lazy.from_val msg)

let role : Opt.target -> Axis_type.t = function
  | Global -> Global
  | Upcast -> Upcast
  | Local -> Local

let split_targets : Opt.target -> Axis_type.t list = function
  | Global -> [ Global ]
  | Upcast -> [ Global; Local; Weak ]
  | Local -> [ Global; Weak ]

let pp_types ppf ts =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
    Axis_type.pp ppf ts

(* The size of a range, its greatest value plus one, exactly: it may exceed an
   int. *)
let size r = Bigint.succ (V.to_z (vmax r))
let z n = const (`Int n)
let sint_of_z n = if Bigint.fits_int n then Int (Bigint.to_int n) else Sym (z n)
let mem_ranges r u = Nodes.mem r (ranges u)
let special_name u = match arg u with String s -> s | _ -> ""

(* [r :: acc] unless [acc] holds [r]. *)
let add_new r acc = if List.memq r acc then acc else r :: acc

(* The argument of the kernel [ast], the default one where its sink has none. *)
let info ast = match arg ast with Kernel i -> i | _ -> kernel_info ()

let misses r e =
  match (op e, src e) with
  | Op.Store, at :: _ -> not (mem_ranges r at)
  | _ -> not (List.exists (mem_ranges r) (src_without_body e))

(* Lanes and threads

   Which ranges take no lanes, because lanes share their thread's registers, and
   which weak ranges take no threads, because threads run unordered with the
   code outside them (the Rewriting section of postrange.mli). *)

let names_storage u =
  match op u with Op.Param | Op.Buffer | Op.Alloc -> true | _ -> false

let is_storage u =
  match arg u with
  | Param { addrspace = Alu; _ } -> false
  | Param _ -> names_storage u
  | _ -> false

let is_reg u =
  match arg u with
  | Param { addrspace = Reg; _ } -> names_storage u
  | _ -> false

(* The ranges [roots] depend on in data. A register cell holds what the same
   step stored, so a load of one depends on its offsets and gate alone. *)
let rec data_ranges roots =
  let seen = Tbl.create 64 and acc = ref [] in
  let add r = acc := add_new r !acc in
  let rec go u =
    if not (Tbl.mem seen u) then begin
      Tbl.add seen u ();
      match (op u, src u) with
      | Op.Range, s ->
          add u;
          List.iter go s
      | Op.Index, _ :: offsets when is_reg (buf_uop u) -> List.iter go offsets
      | Op.After, first :: _ when not (is_group u) -> go first
      | Op.Reduce, value :: closed ->
          List.iter
            (fun r -> if not (List.memq r closed) then add r)
            (data_ranges [ value ])
      | _ -> List.iter go (src_without_body u)
    end
  in
  List.iter go roots;
  !acc

(* Whether [u] is a stage in registers: a register store to be, whose cells hold
   each lane of the value but are numbered by one lane's indices. *)
let in_registers u =
  match arg u with Stage { addrspace = Reg; _ } -> true | _ -> false

(* The ranges a register store's cells, value or gate depend on, a register
   stage's cells, or the condition that repeats a loop: none of them takes
   lanes, nor do those a loop's bound reads ({!Scheduler.read_by_bounds}). *)
let lane_bound slice =
  let roots =
    List.fold_left
      (fun acc u ->
        match (op u, src u) with
        | Op.Store, at :: rest when op at = Op.Index && is_reg (buf_uop at) ->
            List.tl (src at) @ rest @ acc
        | Op.Stage, _ :: cells when in_registers u -> cells @ acc
        | Op.Backedge, [ _; _; cond ] -> cond :: acc
        | _ -> acc)
      [] slice
  in
  data_ranges roots

(* The storage the pointer [a] points into, if it is one. *)
let pointee a =
  match op a with
  | Op.Index | Op.After | Op.Param | Op.Buffer | Op.Alloc ->
      let s = buf_uop a in
      if is_storage s then Some s else None
  | _ -> None

let is_effect u = match op u with Op.Store | Op.Call -> true | _ -> false

(* The storage each of [effects] writes. A call writes the arguments its body
   writes ({!Shape.written_params}), and code in the target's language every
   pointer it is passed. *)
let writers effects =
  List.concat_map
    (fun u ->
      let by a = Option.map (fun s -> (s, u)) (pointee a) in
      match (op u, src u) with
      | Op.Store, at :: _ -> Option.to_list (by at)
      | Op.Call, _ ->
          let args = src_without_body u in
          let written =
            match written_params (body u) with
            | Some w -> List.filteri (fun i _ -> List.mem i w) args
            | None -> args
          in
          List.filter_map by written
      | _ -> [])
    effects

(* The storage among [stored] that the effect [e] reads in data: through a load
   or a pointer it passes, following an [After]'s first source. *)
let reads stored e =
  let seen = Tbl.create 16 and acc = ref [] in
  let note s = if List.memq s stored then acc := add_new s !acc in
  let rec go u =
    if not (Tbl.mem seen u) then begin
      Tbl.add seen u ();
      match (op u, src u) with
      | Op.Index, _ :: offsets ->
          note (buf_uop u);
          List.iter go offsets
      | Op.After, first :: _ when not (is_group u) -> go first
      | (Op.Param | Op.Buffer | Op.Alloc), _ -> if is_storage u then note u
      | _ -> List.iter go (src_without_body u)
    end
  in
  (match (op e, src e) with
  | Op.Store, at :: rest ->
      if op at = Op.Index then List.iter go (List.tl (src at));
      List.iter go rest
  | _ -> List.iter go (src_without_body e));
  !acc

(* The ranges inside a loop a back edge repeats: those an operation running in
   the loop ends. *)
let in_backedges slice =
  let loops =
    List.filter_map
      (fun u -> if op u = Op.Backedge then Some (nth u 1) else None)
      slice
  in
  List.concat_map
    (fun u ->
      if List.exists (fun l -> mem_ranges l u) loops then
        List.filter (fun r -> op r = Op.Range) (ended_ranges u)
      else [])
    slice

(* The weak ranges among [rngs] that take no threads: an effect that depends on
   one and an effect that does not access one storage, one of them writing it;
   for a register, the one that does not reads what the other writes. *)
let thread_bound slice rngs =
  let effects = List.filter is_effect slice in
  (* Only a range that some effects depend on and others do not stays serial. *)
  let parts r =
    axis_type r = Axis_type.Weak
    && List.exists (mem_ranges r) effects
    && not (List.for_all (mem_ranges r) effects)
  in
  let weak = List.filter parts rngs in
  let writes = if weak = [] then [] else writers effects in
  if writes = [] then []
  else
    let stored = List.map fst writes in
    let read x = op x = Op.Index && List.memq (buf_uop x) stored in
    (* Effects' reads are walked only where stored storage is read. *)
    let read_in u =
      match (op u, src u) with
      | Op.Call, _ -> true
      | Op.Store, _ :: rest -> List.exists read rest
      | _, s -> List.exists read s
    in
    let reads =
      if not (List.exists read_in slice) then []
      else
        List.concat_map
          (fun e -> List.map (fun s -> (s, e)) (reads stored e))
          effects
    in
    let meets r (s, w) =
      let shared = not (is_reg s) and dep = mem_ranges r w in
      let across (s', e) = s' == s && mem_ranges r e <> dep in
      (shared && List.exists across writes)
      || ((shared || dep) && List.exists across reads)
    in
    List.filter (fun r -> List.exists (meets r) writes) weak

module Scheduler = struct
  let upcast_max = 16
  let unroll_max = 32

  (* What the axis queries read of a kernel. The heuristic and the search ask
     them many times between two rewrites of the kernel, so they are computed
     once per kernel. *)
  type view = {
    of_ast : Ops.t;
    slice : Ops.t list;
    reduceops : Ops.t list;
    reduce_ranges : Ops.t list;
    rngs : Ops.t list;
    read_by_bounds : Ops.t list;
    opaque : Ops.t list;
    read_by_opaque : Ops.t list;
    unread_by_opaque : Ops.t list;
    lane_bound : Ops.t list;
    in_backedges : Ops.t list;
    threadless : Ops.t list Lazy.t;
    full_shape : sint list Lazy.t;
  }

  type t = {
    mutable ast : Ops.t;
    ren : Renderer.t;
    mutable next_range : int;
    mutable view : view option;
  }

  (* Whether the ranges each reduction and end of [ast] closes are distinct
     ranges, which {!Simplify.pm_flatten_range} leaves as they are: checking
     costs a copy less than rewriting its kernel. *)
  let flat ast =
    let rec distinct = function
      | [] -> true
      | r :: rest ->
          op r = Op.Range && (not (List.memq r rest)) && distinct rest
    in
    let closes_ranges u =
      match op u with
      | Op.Reduce | Op.End ->
          distinct (List.drop (Option.get (range_start (op u))) (src u))
      | _ -> true
    in
    Nodes.fold
      (fun u ok -> ok && closes_ranges u)
      (backward_slice ~calls:Skip ast)
      true

  let v ast ren =
    let ast =
      if flat ast then ast
      else
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() ast
          (After_sources Simplify.pm_flatten_range)
    in
    let ast = replace ast ~arg:(Kernel (info ast)) in
    let ids =
      List.filter_map
        (fun u -> if op u = Op.Range then Some (List.hd (axis_id u)) else None)
        (Nodes.to_list (backward_slice ~calls:Skip ast))
    in
    let last = match ids with [] -> 0 | i :: is -> List.fold_left max i is in
    { ast; ren; next_range = last + 1; view = None }

  (* A copy of the same kernel answers the axis queries as [k] does. *)
  let copy k =
    let c = v k.ast k.ren in
    if c.ast == k.ast then { c with view = k.view } else c

  let ast k = k.ast
  let ren k = k.ren
  let applied_opts k = (info k.ast).applied_opts

  let view_of ast =
    let slice = Nodes.to_list (backward_slice ~calls:Skip ast) in
    let reduceops = List.filter (fun u -> op u = Op.Reduce) slice in
    (* The ranges the reductions close: their sources, which the scheduler keeps
       flat. *)
    let red =
      Helpers.dedup
        (module Ops)
        (List.concat_map (fun u -> List.tl (src u)) reduceops)
    in
    let axis u =
      op u = Op.Range
      && (not (Dtype.equal (dtype u) Dtype.Void))
      && V.(vmax u > of_int 0)
    in
    (* Keep WEAK/UPCAST reduction axes last, deriving their role from REDUCE
       rather than the axis type. void RANGEs are loops, not opt axes. *)
    let last u = List.memq u red && List.mem (axis_type u) [ Weak; Upcast ] in
    let rngs =
      List.stable_sort
        (fun a b ->
          match Bool.compare (last a) (last b) with
          | 0 -> compare_range_arg a b
          | c -> c)
        (List.filter axis slice)
    in
    (* The ranges a loop's bound reads, as [i] in [j < x[i]]: a loop has one
       count of trips, so none of them can become lanes. *)
    let read_by_bounds =
      List.fold_left
        (fun acc u ->
          if op u = Op.Range && src u <> [] then
            Nodes.fold add_new (ranges (nth u 0)) acc
          else acc)
        [] slice
    in
    (* The calls, of code in the target's language among them, and the ranges
       the sources of each read, as [i] in [f(&x[i])]: each takes one pointer or
       value for each source, so none of them can become lanes. Every thread
       runs a call, so a range one of them does not read cannot take threads. *)
    let opaque = List.filter (fun u -> op u = Op.Call) slice in
    let read_by_opaque =
      List.fold_left
        (fun acc u ->
          List.fold_left
            (fun acc a -> Nodes.fold add_new (ranges a) acc)
            acc (src_without_body u))
        [] opaque
    in
    let unread_by_opaque =
      if opaque = [] then []
      else
        List.filter
          (fun r -> op r = Op.Range && List.exists (misses r) opaque)
          slice
    in
    let lane_bound =
      let binds u = is_reg u || in_registers u || op u = Op.Backedge in
      if List.exists binds slice then lane_bound slice else []
    in
    let in_backedges = in_backedges slice in
    {
      of_ast = ast;
      slice;
      reduceops;
      reduce_ranges = red;
      rngs;
      read_by_bounds;
      opaque;
      read_by_opaque;
      unread_by_opaque;
      lane_bound;
      in_backedges;
      (* Computed when a split into threads asks. *)
      threadless =
        lazy (unread_by_opaque @ in_backedges @ thread_bound slice rngs);
      full_shape = lazy (List.map (fun r -> ssimplify (nth r 0)) rngs);
    }

  let view k =
    match k.view with
    | Some w when w.of_ast == k.ast -> w
    | _ ->
        let w = view_of k.ast in
        k.view <- Some w;
        w

  let slice k = (view k).slice
  let of_op k o = List.filter (fun u -> op u = o) (slice k)
  let reduceops k = (view k).reduceops
  let reduce_ranges k = (view k).reduce_ranges
  let rngs k = (view k).rngs
  let read_by_bounds k = (view k).read_by_bounds
  let opaque k = (view k).opaque
  let read_by_opaque k = (view k).read_by_opaque
  let unread_by_opaque k = (view k).unread_by_opaque
  let lane_bound k = (view k).lane_bound
  let threadless k = Lazy.force (view k).threadless

  (* Why [r] takes no lanes, if it takes none. *)
  let laneless k r =
    if List.memq r (read_by_bounds k) then Some "a loop's bound reads it"
    else if List.memq r (read_by_opaque k) then
      Some "a call or custom code reads it"
    else if List.memq r (lane_bound k) then
      Some "a register store or a loop's condition depends on it"
    else None

  (* Why [r] takes no threads, if it takes none. *)
  let no_threads k r =
    if not (List.memq r (threadless k)) then None
    else if List.memq r (unread_by_opaque k) then
      Some "a call or custom code does not read it"
    else if List.memq r (view k).in_backedges then
      Some "it runs inside a back edge's loop"
    else Some "code outside it shares storage with its steps"

  let shape_len k = List.length (rngs k)
  let full_shape k = Lazy.force (view k).full_shape

  let positions p l =
    List.concat (List.mapi (fun i x -> if p x then [ i ] else []) l)

  let axes_of ?reduce k types =
    let red = reduce_ranges k in
    let wanted r =
      (types = [] || List.mem (axis_type r) types)
      && match reduce with None -> true | Some b -> List.memq r red = b
    in
    positions wanted (rngs k)

  let reduceop k = match reduceops k with r :: _ -> Some r | [] -> None
  let bufs k = List.rev (of_op k Op.Index)

  let upcast_size k =
    let shape = full_shape k in
    Sint.prod (List.map (List.nth shape) (axes_of k [ Upcast ]))

  let upcastable_dims ?(reduce = false) k =
    let shape = full_shape k in
    let rngs = rngs k in
    List.filter
      (fun i ->
        let r = List.nth rngs i in
        Option.is_some (known_size (List.nth shape i))
        && Option.is_none (laneless k r))
      (axes_of ~reduce k (split_targets Upcast))

  let group_for_reduces k = List.length (axes_of ~reduce:true k [ Warp; Local ])

  (* Grouping

     A local split of a reduce axis groups the reductions that close it: each
     thread of the workgroup reduces its part of the axis into a buffer in
     shared memory, which every thread then reduces. *)

  let closers k rng =
    List.filter (fun u -> List.memq rng (List.tl (src u))) (reduceops k)

  let grouped_reduces k =
    let thread r = List.mem (axis_type r) Axis_type.[ Warp; Local ] in
    List.filter (fun u -> List.exists thread (List.tl (src u))) (reduceops k)

  let union us vs = us @ List.filter (fun v -> not (List.memq v us)) vs

  (* The bytes of shared memory the buffers of [grouped] take once the axes
     [split] are split by [amt] into threads or lanes, unrolled lanes if
     [unrolled]. [grown] is [(r, n)] where a pad grows the axis [r] to [n]
     threads. A reduction's buffer holds a value for each thread and lane of the
     warp, local and upcast axes it reads, but not of an unrolled axis it
     closes, whose lanes it combines before the buffer: a row's sum beside an
     output axis of 16 lanes takes one value a thread, and a maximum inside a
     sum whose axis is unrolled by 4 takes 4. The sizes may exceed an int, so
     the product is a node. *)
  let smem ?grown ?(split = []) ?(unrolled = false) k amt grouped =
    let shape = full_shape k and rngs = rngs k in
    let width a =
      match grown with
      | Some (r, n) when List.nth rngs a == r -> z n
      | _ -> sint_to_uop (List.nth shape a)
    in
    let held = axes_of k [ Upcast; Warp; Local ] in
    let closes u r = List.memq r (List.tl (src u)) in
    let holds ~unrolled u r =
      (mem_ranges r u || closes u r) && not (unrolled && closes u r)
    in
    let buffer u =
      let split =
        if List.exists (holds ~unrolled u) split then z amt else z Bigint.one
      in
      let lanes =
        List.fold_left
          (fun p a ->
            let r = List.nth rngs a in
            if holds ~unrolled:(axis_type r = Axis_type.Upcast) u r then
              mul p (width a)
            else p)
          split held
      in
      mul lanes (int (Dtype.itemsize (dtype u)))
    in
    List.fold_left (fun n u -> add n (buffer u)) (int 0) grouped

  let smem_fits k split amt grouped =
    to_bool O.(smem ~split k amt grouped <= int k.ren.shared_max)

  (* prevents METAL compiler hangs *)
  let check_smem ?grown ?split ?unrolled k amt grouped =
    let bytes = smem ?grown ?split ?unrolled k amt grouped in
    if not (to_bool O.(bytes <= int k.ren.shared_max)) then
      refuse
        (lazy
          (strf "exceeds maximum shared memory size: needs %s, max %d"
             (Render.render bytes) k.ren.shared_max))

  (* A workgroup runs the threads of its warp and local axes together, and a
     target launches at most [local_threads_max] of them. A group adds its
     threads' partials of a reduction into one running sum, and a float sum's
     running sum takes at most {!Chains.chain} terms: past them a term passes
     more roundings than a float sum's error bound admits.

     [check_workgroup k amt sums] refuses a split that multiplies [k]'s threads
     by [amt] past the target's bound, or the partials of a float sum of [sums]
     past the running sum's. [grown] is [(r, n)] where a pad grows the axis [r]
     to [n] threads. *)
  let check_workgroup ?grown k amt sums =
    let sized r =
      match grown with Some (g, n) when g == r -> n | _ -> size r
    in
    let threads rs =
      List.fold_left
        (fun n r ->
          if List.mem (axis_type r) Axis_type.[ Warp; Local ] then
            Bigint.mul n (sized r)
          else n)
        amt rs
    in
    let total = threads (rngs k) in
    if not Bigint.(leq total (of_int k.ren.local_threads_max)) then
      refuse
        (lazy
          (strf "a workgroup holds at most %d threads, not %s"
             k.ren.local_threads_max (Bigint.to_string total)));
    let float_sum r =
      Dtype.is_float (dtype r)
      && match arg r with Reduce { op = Op.Add; _ } -> true | _ -> false
    in
    let fits r =
      (not (float_sum r))
      || Bigint.(leq (threads (List.tl (src r))) (of_int Chains.chain))
    in
    if not (List.for_all fits sums) then
      refuse
        (lazy (strf "a group adds at most %d partials into a sum" Chains.chain))

  (* The reductions no reduce axis of the kernel encloses. *)
  let outermost k =
    let red = List.map (List.nth (rngs k)) (axes_of ~reduce:true k []) in
    List.filter
      (fun u -> not (List.exists (fun r -> mem_ranges r u) red))
      (reduceops k)

  (* [siblings k rng amt grouped] is the axes that a group of [rng] by [amt]
     splits besides [rng], so that its threads share the kernel's other
     outermost reductions, as a check of many values combines many, or a
     softmax's sum reads its maximum: without them each thread runs the others
     whole. [rng]'s reductions must be outermost. Each other outermost reduction
     gives its first reduce axis that can take threads, that [amt] divides and
     that only outermost reductions close, while the buffers fit in shared
     memory along with [grouped]'s. A reduction that reads another reads the
     other's final value, which every thread combines from the shared buffer
     before its own partial: the final reductions run in turn, one loop each.
     The first output axis of [rng]'s size that no reduction reads, as a norm's
     output along the row it sums, takes the threads last: its points then read
     the reductions every thread combined, once a workgroup, where a workgroup
     for each point would reduce the row again. *)
  let siblings k rng amt grouped =
    let top = outermost k in
    let red = reduce_ranges k in
    let axis_of u =
      List.find_opt
        (fun r ->
          axis_type r = Axis_type.Weak
          && List.memq r red
          && List.memq r (List.tl (src u))
          && (is_literal (nth r 0) || known_at_launch r)
          && (not (List.memq r (threadless k)))
          && Option.is_some (divides (nth r 0) amt)
          && List.for_all (fun c -> List.memq c top) (closers k r))
        (rngs k)
    in
    let take (axes, grouped) u =
      match axis_of u with
      | Some r when not (List.memq u grouped || List.memq r axes) ->
          let joined = union grouped (closers k r) in
          if smem_fits k (rng :: r :: axes) amt joined then (r :: axes, joined)
          else (axes, grouped)
      | _ -> (axes, grouped)
    in
    let along r =
      List.mem (axis_type r) Axis_type.[ Global; Weak ]
      && (not (List.memq r red))
      && is_literal (nth r 0)
      && Bigint.equal (size r) (size rng)
      && (not (List.memq r (threadless k)))
      && (not (List.memq r (unread_by_opaque k)))
      && List.for_all (fun u -> not (mem_ranges r u)) (reduceops k)
    in
    if not (List.for_all (fun u -> List.memq u top) (closers k rng)) then []
    else
      List.rev (fst (List.fold_left take ([], grouped) top))
      @ Option.to_list (List.find_opt along (rngs k))

  (* Printing *)

  let colored rngs =
    List.map
      (fun r ->
        Helpers.colored
          (Axis_type.color (axis_type r))
          (strf "%4s" (Render.render (nth r 0))))
      rngs
    |> String.concat " "

  let colored_shape k = colored (rngs k)

  (* Rewriting *)

  let convert_weak_to_global k =
    if k.ren.has_local then begin
      let red = reduce_ranges k in
      let weak =
        List.concat_map
          (fun s ->
            if op s = Op.End then
              List.filter
                (fun r ->
                  axis_type r = Weak
                  && (not (List.memq r red))
                  && known_at_launch r)
                (List.tl (src s))
            else [])
          (src k.ast)
      in
      (* exclude any output ranges from global that don't appear in all STAGE,
         or that take no threads *)
      let globalizable =
        List.fold_left
          (fun ret x -> List.filter (fun r -> mem_ranges r x) ret)
          weak (of_op k Op.Stage)
      in
      let globalizable =
        List.filter (fun r -> not (List.memq r (threadless k))) globalizable
      in
      let global r =
        (r, replace r ~arg:(Range { axis_type = Global; axis_id = axis_id r }))
      in
      k.ast <-
        substitute ~calls:Skip ~pass:Fixed_point k.ast
          (List.map global
             (List.filter (fun r -> List.memq r globalizable) (rngs k)))
    end

  let new_range k amount dtype t =
    let n = k.next_range in
    k.next_range <- n + 1;
    range ~axis_type:(role t) ~dtype (sint_of_z amount) [ n ]

  (* The size of [rng] divided by [amount], refusing unless [rng] can be split
     for [target]. *)
  let split_size k rng amount target =
    if not (List.mem (axis_type rng) (split_targets target)) then
      refuse
        (lazy
          (Format.asprintf "a %a axis comes from a %a axis, not a %a one"
             Axis_type.pp (role target) pp_types (split_targets target)
             Axis_type.pp (axis_type rng)));
    (* Lanes and threads share one count of trips, known when the kernel
       launches: a bound that reads memory or another range, as [j < 4 (i + 1)],
       is not. *)
    if not (is_literal (nth rng 0) || known_at_launch rng) then
      refuse
        (lazy
          (strf "the trips of %s are not known at launch: it stays serial"
             (Render.render rng)));
    let why =
      match target with
      | Upcast -> Option.map (strf "takes no lanes: %s") (laneless k rng)
      | Local -> Option.map (strf "takes no threads: %s") (no_threads k rng)
      | Global -> None
    in
    Option.iter
      (fun why -> refuse (lazy (strf "%s %s" (Render.render rng) why)))
      why;
    match divides (nth rng 0) amount with
    | Some s -> s
    | None ->
        let shape = rngs k in
        refuse
          (lazy
            (strf "%s does not divide %s in %s" (Bigint.to_string amount)
               (Render.render (nth rng 0))
               (colored shape)))

  let flatten = Pattern_matcher.with_ctx Simplify.pm_flatten_range

  (* [split ~top ~new_rng k rng amount target] splits the axis [rng] into
     [(quotient, made)]: [rng] becomes [quotient * amount + made], or [made *
     size quotient + quotient] if [top], where [made], of [target]'s role, is
     [new_rng] or a new range. It refuses where it cannot split. *)
  let split ?(top = false) ?new_rng k rng amount target =
    let old_sz = split_size k rng amount target in
    let new_rng =
      match new_rng with
      | Some r -> r
      | None -> new_range k amount (dtype rng) target
    in
    let replaced_rng = replace rng ~src:[ old_sz ] in
    let sub_axis =
      if top then O.((new_rng * old_sz) + replaced_rng)
      else O.((replaced_rng * z amount) + new_rng)
    in
    k.ast <-
      substitute ~extra_pm:flatten ~calls:Skip ~pass:Fixed_point k.ast
        [ (rng, sub_axis) ];
    (replaced_rng, new_rng)

  (* A launch splits one loop among its threads, so the axis stays one: it runs
     in blocks of [vectors] vectors, the last shorter. Each is a loop of its
     vectors, and one of the lanes left over, whose one trip only the last
     has. *)
  let cut k rng ~lanes ~vectors =
    let n = Bigint.to_int (size rng) and per_block = lanes * vectors in
    let blocks = n / per_block in
    let vectors_left = n mod per_block / lanes in
    let block = replace rng ~src:[ O.int (blocks + 1) ] in
    let loop ~each ~last =
      let trips = where O.(block < int blocks) (O.int each) (O.int last) in
      let id = k.next_range in
      k.next_range <- id + 1;
      range ~axis_type:Axis_type.Loop ~dtype:(dtype rng) (Sym trips) [ id ]
    in
    let upcast n = new_range k (Bigint.of_int n) (dtype rng) Upcast in
    let vector = loop ~each:vectors ~last:vectors_left in
    let lane = upcast lanes in
    let rest = loop ~each:0 ~last:1 in
    let lane_left = upcast (n mod lanes) in
    let run body ranges at =
      let at = O.((block * int per_block) + at) in
      let here = substitute ~calls:Skip ~pass:Fixed_point body [ (rng, at) ] in
      end_ here ranges
    in
    let closes e = List.memq rng (List.tl (src e)) in
    let ends = List.filter closes (of_op k Op.End) in
    let in_vectors e =
      run (nth e 0) [ vector; lane ] O.((vector * int lanes) + lane)
    in
    let vectors = List.map in_vectors ends in
    (* The lanes left over are loaded and stored in their loop, which no index
       names, and after the vectors, which may store what they load. What every
       lane reads is loaded before both. *)
    let in_rest =
      let at_lane u = is Op.Index u && mem_ranges rng u in
      let after_vectors u =
        replace u ~src:(after (nth u 0) (rest :: vectors) :: List.tl (src u))
      in
      List.map (fun u -> (u, after_vectors u)) (List.filter at_lane (slice k))
    in
    let in_blocks e in_vectors =
      let body = substitute ~calls:Skip ~pass:Fixed_point (nth e 0) in_rest in
      let at = O.(int Stdlib.(vectors_left * lanes) + lane_left) in
      let left = run body [ rest; lane_left ] at in
      let outer r = if r == rng then block else r in
      (e, end_ (group [ in_vectors; left ]) (List.map outer (List.tl (src e))))
    in
    let cut = List.map2 in_blocks ends vectors in
    k.ast <- substitute ~calls:Skip ~pass:Fixed_point k.ast cut

  (* The axis kept is the last, which the heuristics unroll. *)
  let cut_reduce k rng ~lanes =
    let n = Bigint.to_int (size rng) in
    let kept = n / lanes * lanes in
    let axis trips =
      let id = k.next_range in
      k.next_range <- id + 1;
      range ~axis_type:(axis_type rng) ~dtype:(dtype rng) (Int trips) [ id ]
    in
    let rest = axis (n - kept) in
    let whole = axis kept in
    let over u r at =
      let here x =
        if x == rng then r
        else substitute ~calls:Skip ~pass:Fixed_point x [ (rng, at) ]
      in
      replace u ~src:(List.map here (src u))
    in
    let closes u = List.memq rng (List.tl (src u)) in
    let in_two u =
      let op, _ = reduce_arg u in
      (u, alu (over u whole whole) op [ over u rest O.(int kept + rest) ])
    in
    let cut = List.map in_two (List.filter closes (reduceops k)) in
    k.ast <- substitute ~calls:Skip ~pass:Fixed_point k.ast cut

  (* Whether [u] reads the range [r] only in whole tiles of [dim]: as [r / d]
     for a multiple [d] of [dim]. A tile of [r]'s values then reads one value of
     [u], as an operand reads the axis the core's other operand runs along: the
     weight [W[owner[row / 16]]] of the rows [x[row]] is block 0's for rows 0 to
     15 and block 1's for rows 16 to 31, so with [dim] 16 the core takes 16 rows
     of [x] against one block's matrix. *)
  let in_tiles u r dim =
    let readers =
      List.filter
        (fun x -> List.memq r (src x))
        (Nodes.to_list (backward_slice_with_self ~calls:Skip u))
    in
    let tile x =
      op x = Op.Div
      && is_literal (nth x 1)
      &&
      match value (nth x 1) with
      | `Int d -> Bigint.(equal (rem d (of_int dim)) zero)
      | _ -> false
    in
    readers <> [] && List.for_all tile readers

  let axis_rng k axis =
    let n = shape_len k in
    if not (0 <= axis && axis < n) then
      refuse (lazy (strf "axis %d is not one of the kernel's %d axes" axis n));
    List.nth (rngs k) axis

  (* A split of the axis [axis] of [k], and of a group's siblings. *)
  let split_axis k ~axis ~amount ~(target : Opt.target) ~top =
    let rng = axis_rng k axis in
    if not (amount = 0 || amount > 1) then
      refuse (lazy (strf "a split takes 0 or more than 1, not %d" amount));
    if target = Local then check k.ren.has_local "locals needed for opt";
    let amt = if amount = 0 then size rng else Bigint.of_int amount in
    let is_reduce = List.memq rng (reduce_ranges k) in
    if target = Upcast && is_reduce then
      check Bigint.(leq amt (of_int unroll_max)) "don't unroll more than 32";
    if target = Upcast && not is_reduce then
      check Bigint.(leq amt (of_int upcast_max)) "don't upcast more than 16";
    let groups = target = Local && is_reduce in
    (* A group's threads meet at barriers, which threads running a loop of a
       different count of trips would not all reach. *)
    if groups then
      check
        (List.is_empty (read_by_bounds k))
        "groups need loops whose bounds read no axis";
    let grouped = grouped_reduces k in
    let grouped = if groups then union grouped (closers k rng) else grouped in
    if groups || group_for_reduces k > 0 then begin
      let unrolled = target = Upcast && is_reduce in
      check_smem ~split:[ rng ] ~unrolled k amt grouped
    end;
    if groups then begin
      let red = reduce_ranges k in
      (* An enclosing reduce runs its iterations in turn, each storing and
         reading the shared buffer between barriers; an unrolled one would need
         a buffer per lane. *)
      check
        (not
           (List.exists
              (fun u -> List.memq u red && axis_type u = Axis_type.Upcast)
              (Nodes.to_list (ranges (List.hd (closers k rng))))))
        "cannot have a group inside an unrolled reduce"
    end;
    let shared = if groups then siblings k rng amt grouped else [] in
    if target = Local then
      check_workgroup k amt
        (if groups then List.concat_map (closers k) (rng :: shared) else []);
    let replaced, new_rng = split ~top k rng amt target in
    List.iter (fun r -> ignore (split ~top ~new_rng k r amt target)) shared;
    [ replaced; new_rng ]

  (* [padto k rng amount] pads the axis [rng] of [k] to a multiple of [amount],
     and is the grown axis. *)
  let padto k rng amount =
    if amount <= 1 then
      refuse (lazy (strf "padto arg is a multiple > 1, not %d" amount));
    check (is_literal (nth rng 0)) "only pad const axes";
    check
      (not (List.mem (axis_type rng) [ Axis_type.Upcast; Warp ]))
      "cannot pad upcasted or warp";
    let amount = Bigint.of_int amount in
    let sz = size rng in
    let new_sz = Bigint.(ceildiv sz amount * amount) in
    check
      Bigint.(gt sz (floordiv new_sz (of_int 4)))
      "pad adds more than quadruple the work";
    (* A local axis padded runs more threads, and a group's more partials and
       buffers. *)
    if axis_type rng = Local then begin
      let grown = (rng, new_sz) in
      check_workgroup ~grown k Bigint.one (closers k rng);
      if group_for_reduces k > 0 then
        check_smem ~grown k Bigint.one (grouped_reduces k)
    end;
    let replaced_rng =
      replace rng ~src:[ const_like (nth rng 0) (`Int new_sz) ]
    in
    let valid_ = O.(replaced_rng < z sz) in
    let gate b =
      let i = nth b 1 in
      replace b ~src:[ nth b 0; valid (get_idx i) O.(valid_ land get_valid i) ]
    in
    (* On the host, where no reduce sums the padded range, a load reads its
       padded steps at the range's last real index instead of under the gate:
       the values reach only padded outputs, whose stores {!pad_effect} gates,
       and a gated load is a select of each lane in every step of the reduce
       around it, about a third of a padded product's time. A load of an index a
       store writes keeps the gate. So does every load where a reduce sums the
       range, which selects its factors under the gate already, or a loop's
       bound reads it, and a load whose index an effect is ordered into: the
       substitution would rebuild the loop or the effect. *)
    let stores =
      List.filter_map
        (fun u ->
          match (op u, src u) with
          | Op.Store, i :: _ when op i = Op.Index -> Some i
          | _ -> None)
        (slice k)
    in
    let clamps =
      k.ren.target.device = "CPU"
      && (not (List.memq rng (read_by_bounds k)))
      && not
           (List.exists
              (fun r -> List.memq rng (List.tl (src r)))
              (reduceops k))
    in
    let ordered b =
      List.exists
        (fun u -> op u = Op.After)
        (Nodes.to_list (backward_slice ~calls:Skip (nth b 1)))
    in
    let last =
      O.(where (replaced_rng < z sz) replaced_rng (z Bigint.(pred sz)))
    in
    let clamp b =
      replace b
        ~src:
          [
            nth b 0; substitute ~calls:Skip ~pass:Once (nth b 1) [ (rng, last) ];
          ]
    in
    let pad_buf b =
      if not (mem_ranges rng (nth b 1)) then []
      else if clamps && not (List.memq b stores || ordered b) then
        [ (b, clamp b) ]
      else [ (b, gate b) ]
    in
    (* The padded steps are no-ops: an indexed store's index and a loop's back
       edge are gated; any other effect but a barrier cannot be gated. *)
    let pad_effect u =
      if not (mem_ranges rng u) then []
      else
        match (op u, src u) with
        | Op.Store, i :: rest when op i = Op.Index ->
            [ (u, replace u ~src:(gate i :: rest)) ]
        | Op.Backedge, [ x; loop; cond ] ->
            [ (u, replace u ~src:[ x; loop; O.(valid_ land cond) ]) ]
        | Op.Barrier, _ -> []
        | o, _ ->
            if Op.Set.mem o Op.Set.effectful then
              refuse
                (lazy
                  (Format.asprintf "cannot gate %a in a padded range" Op.pp o))
            else []
    in
    (* A padded step adds the reduction's identity. A sum of products multiplies
       its factors gated to [0] instead, each below its widenings, where a
       tensor core reads its operand: [0 * 0] is [+0] whatever the factors'
       producers give on the padding, and the step keeps its multiply-add, so a
       padded sum computes the bits of the sum of its factors with zeros
       appended. *)
    let pad_reduce r =
      if List.memq rng (List.tl (src r)) then
        let rop = match arg r with Reduce { op; _ } -> op | _ -> Op.Add in
        let rec gated x =
          if Ops.widens x then replace x ~src:[ gated (nth x 0) ]
          else where valid_ x (const ~dtype:(dtype x) (`Int Bigint.zero))
        in
        let factors m = replace m ~src:(List.map gated (src m)) in
        let source =
          let s = nth r 0 in
          match (rop, op s) with
          | Op.Add, Op.Mul -> factors s
          | Op.Add, Op.Cast when op (nth s 0) = Op.Mul ->
              replace s ~src:[ factors (nth s 0) ]
          | _ ->
              where valid_ s
                (const ~dtype:(dtype r) (identity_element rop (dtype r)))
        in
        [ (r, with_first r source) ]
      else []
    in
    k.ast <-
      substitute ~calls:Skip ~pass:Fixed_point k.ast
        (((rng, replaced_rng) :: List.concat_map pad_buf (bufs k))
        @ List.concat_map pad_effect (slice k)
        @ List.concat_map pad_reduce (reduceops k));
    replaced_rng

  let swap k ~axis ~with_axis =
    let rng = axis_rng k axis in
    let altrng = axis_rng k with_axis in
    check
      (axis_type rng = Global && axis_type altrng = Global)
      "swap only for globals";
    let renamed r other =
      replace r
        ~arg:(Range { axis_type = axis_type r; axis_id = axis_id other })
    in
    k.ast <-
      substitute ~calls:Skip ~pass:Once k.ast
        [ (rng, renamed rng altrng); (altrng, renamed altrng rng) ]

  let use_wmma k (tc : Tc.t) ~swapped axes ne =
    let ne_of c = snd (List.find (fun (b, _) -> Tc.equal_bit b c) ne) in
    let reduceop =
      match
        List.filter
          (fun x -> List.memq axes.(2) (List.tl (src x)))
          (reduceops k)
      with
      | [ r ] -> r
      | rs ->
          refuse
            (lazy
              (strf "%d reductions run over the tensor core's K axis, not one"
                 (List.length rs)))
    in
    let r0 = nth reduceop 0 in
    let mul = if op r0 = Op.Cast then nth r0 0 else r0 in
    (* An operand read in whole tiles of the other's axis (see [in_tiles]) is
       one value over a tile: its reads of the other's bits, which stay below
       the tile, are read at 0. A reads no N bit, and B no M bit. [try_core]
       found both operands factors of the core ([Tc.takes]). Its pads and splits
       since keep each operand's dtype, the only thing [Tc.factor] reads. *)
    let own bit x =
      substitute ~calls:Skip ~pass:Fixed_point
        (Option.get (Tc.factor tc x))
        (List.filter_map
           (fun (c, r) ->
             if bit c then Some (r, const ~dtype:(dtype r) (`Int Bigint.zero))
             else None)
           ne)
    in
    let a, b =
      match src mul with
      | [ x; y ] -> if swapped then (y, x) else (x, y)
      | _ -> invalid_arg "a multiply has two operands"
    in
    let ins =
      [
        own (function Tc.N _ -> true | _ -> false) a;
        own (function Tc.M _ -> true | _ -> false) b;
      ]
    in
    let relabel_a, relabel_b = Tc.relabel tc in
    let srcs =
      List.map2
        (fun x rl ->
          substitute ~calls:Skip ~pass:Once x
            (List.map (fun (a, b) -> (ne_of a, ne_of b)) rl))
        ins [ relabel_a; relabel_b ]
    in
    (* get upcast axes for the tensor cores *)
    let base_upcast_axes =
      List.map
        (fun c ->
          let r = ne_of c in
          (axis_type r, axis_id r))
        (Tc.base_upcast_axes tc)
    in
    let cnt (f : Tc.fragment) = List.length f.elements in
    let ca = cnt tc.frag_a and cb = cnt tc.frag_b and cc = cnt tc.frag_c in
    (* each operand upcasts its first upcast_cnt axes, the axes only A or B
       upcast are size 1 so the operands broadcast *)
    let upcast c =
      List.filteri (fun j _ -> j < max c (max ca cb)) base_upcast_axes
      |> List.mapi (fun j a -> (a, if j < c then 2 else 1))
    in
    let acc =
      consts ~dtype:tc.dtype_out (List.init (1 lsl cc) (fun _ -> `Float 0.))
    in
    let tc_uop =
      wmma
        ~upcast_axes:(upcast ca, upcast cb, upcast cc)
        (List.nth srcs 0) (List.nth srcs 1) ~acc ~dims:(Tc.dims tc)
        ~threads:(Tc.threads tc)
    in
    (* preserve extra reduces *)
    let k_ranges =
      List.filter_map (function Tc.K _, r -> Some r | _ -> None) ne
    in
    let reduce_ranges =
      List.filter (fun x -> not (List.memq x k_ranges)) (List.tl (src reduceop))
    in
    let tc_uop =
      match reduce_ranges with
      | [] -> tc_uop
      | rs ->
          Ops.v Op.Reduce ~src:(tc_uop :: rs)
            ~arg:(Reduce { op = Op.Add; num_axes = 0 })
    in
    k.ast <-
      substitute ~calls:Skip ~pass:Fixed_point k.ast [ (reduceop, tc_uop) ]

  let try_core k use_tc axis opt_level reduceop mul (tc : Tc.t) =
    let in0 = nth mul 0 and in1 = nth mul 1 in
    if not (Renderer.takes_core k.ren tc) then None
    else if not (Tc.takes tc ~acc:(dtype reduceop) in0 in1) then None
    else
      (* tensor cores have three ranges. X, Y, and REDUCE *)
      let by_id_desc rs =
        List.stable_sort (fun a b -> compare_range_arg b a) rs
      in
      let n_dim, m_dim, _ = Tc.dims tc in
      let only a b dim =
        by_id_desc
          (List.filter
             (fun u ->
               List.memq u (rngs k)
               && ((not (mem_ranges u b)) || in_tiles b u dim))
             (Nodes.to_list (ranges a)))
      in
      let red_ranges = by_id_desc (List.tl (src reduceop)) in
      (* pick ranges: the core's A runs along M and its B along N, [Tc.dims]
         being (N, M, K). Either operand may be A: [in0] first, then [in1],
         whose ranges then run along M. *)
      let roles swapped a b =
        let a_ranges = only a b m_dim and b_ranges = only b a n_dim in
        if Setting.value Setting.debug >= 3 then begin
          let show rs =
            String.concat ", "
              (List.map
                 (fun r ->
                   strf "((%s), %s)"
                     (String.concat ", " (List.map string_of_int (axis_id r)))
                     (Bigint.to_string (size r)))
                 rs)
          in
          Format.eprintf "TC(%d): [%s] [%s] [%s]@." axis (show a_ranges)
            (show b_ranges) (show red_ranges)
        end;
        List.concat_map
          (fun n ->
            List.concat_map
              (fun m -> List.map (fun r -> (swapped, [| n; m; r |])) red_ranges)
              a_ranges)
          b_ranges
      in
      let choices = roles false in0 in1 @ roles true in1 in0 in
      if axis >= List.length choices then None
      else
        let swapped, axes = List.nth choices axis in
        let red = reduce_ranges k in
        check
          (not (List.memq axes.(0) red || List.memq axes.(1) red))
          "tensor core N and M can't be contracted";
        (* A core's instruction runs across its warp's threads together, and
           they may leave a loop a back edge repeats at different trips. *)
        let k_axis = axes.(2) in
        if List.memq k_axis (view k).in_backedges then
          refuse
            (lazy
              (strf "%s runs inside a back edge's loop, so no tensor core"
                 (Render.render k_axis)));
        (* The core's threads join the workgroup the kernel already has. *)
        check_workgroup k (Bigint.of_int (Tc.threads tc)) [];
        (* do optimizations and save the ranges *)
        let saved = k.ast in
        let warp = range ~axis_type:Warp (Int (Tc.threads tc)) [ -1 ] in
        let dims = match Tc.dims tc with n, m, d -> [| n; m; d |] in
        let shape () =
          Array.iteri
            (fun i a ->
              if
                not
                  (Bigint.equal
                     (Bigint.rem (size a) (Bigint.of_int dims.(i)))
                     Bigint.zero)
              then begin
                check (opt_level >= 2) "tc padding requires opt_level >= 2";
                (* A range missing from [rngs k] has one trip. *)
                check (List.memq a (rngs k)) "cannot pad a range of one";
                axes.(i) <- padto k a dims.(i)
              end)
            axes;
          (* we create the warp as a whole thing, in case some of these ranges
             are moved/removed later *)
          List.map
            (fun c ->
              let d = match c with Tc.N _ -> 0 | M _ -> 1 | K _ -> 2 in
              let replaced, r =
                match List.find_index (Tc.equal_bit c) tc.frag_c.lanes with
                | Some j ->
                    split k axes.(d) (Bigint.of_int 2) Local
                      ~new_rng:
                        (let p = 1 lsl j in
                         O.(warp // int p % int 2))
                | None -> split k axes.(d) (Bigint.of_int 2) Upcast
              in
              axes.(d) <- replaced;
              (c, r))
            (Tc.axis_coords tc)
        in
        match shape () with
        | exception Refused _ ->
            k.ast <- saved;
            None
        | ne ->
            (* Outside the handler: several reductions closing K refuse every
               core alike, so the next is not tried. *)
            if use_tc <> 2 then use_wmma k tc ~swapped axes ne;
            Some (Array.to_list axes)

  let apply_tc_opt k use_tc axis tc_select opt_level =
    let reduceop =
      match reduceops k with
      | r :: _ -> r
      | [] -> refuse (lazy "no reduce ops for TensorCore")
    in
    let mul =
      let s = nth reduceop 0 in
      if op s = Op.Cast then nth s 0 else s
    in
    match arg reduceop with
    | Reduce { op = Op.Add; _ } when op mul = Op.Mul ->
        let cores =
          if tc_select = -1 then k.ren.tensor_cores
          else [ List.nth k.ren.tensor_cores tc_select ]
        in
        List.find_map (try_core k use_tc axis opt_level reduceop mul) cores
    | _ -> None

  let tensor_core k ~axis ~tc_select ~tc_opt ~use_tc =
    check (applied_opts k = []) "tensor core opts must be first";
    check
      (List.is_empty (read_by_bounds k))
      "tensor cores need loops whose bounds read no axis";
    check
      (List.is_empty (opaque k))
      "tensor cores need a kernel without calls or custom code";
    check (axis >= 0) "tensor core opts must have an axis";
    check
      (-1 <= tc_select && tc_select < List.length k.ren.tensor_cores)
      "tensor core opts must have valid tc_select";
    check (0 <= tc_opt && tc_opt <= 2) "tensor core opts must have valid tc_opt";
    check (0 < use_tc && use_tc <= 2) "use_tensor_cores value is not valid";
    match apply_tc_opt k use_tc axis tc_select tc_opt with
    | Some axes -> axes
    | None -> refuse (lazy "no tensor core available")

  let apply_opt k (opt : Opt.t) =
    let saved = k.ast in
    let run = function
      | Opt.Split { axis; amount; target; top } ->
          split_axis k ~axis ~amount ~target ~top
      | Tc { axis; tc_select; tc_opt; use_tc } ->
          tensor_core k ~axis ~tc_select ~tc_opt ~use_tc
      | Padto { axis; amount } -> [ padto k (axis_rng k axis) amount ]
      | Swap { axis; with_axis } ->
          swap k ~axis ~with_axis;
          []
    in
    match run opt with
    | exception Refused why ->
        k.ast <- saved;
        Error why
    | axes ->
        let i = info k.ast in
        k.ast <-
          replace k.ast
            ~arg:(Kernel { i with applied_opts = i.applied_opts @ [ opt ] });
        Ok axes

  let get_optimized_ast ?name_override k =
    let name =
      match name_override with
      | Some n -> n
      | None ->
          let k_type = if Option.is_some (reduceop k) then "r" else "E" in
          let special_uops =
            List.stable_sort
              (fun a b -> String.compare (special_name a) (special_name b))
              (of_op k Op.Special)
          in
          (* A program's name holds no colour: colour is how a name is shown,
             and a program kept on disk must not depend on the display of the
             process that made it. *)
          let special_ops =
            List.map (fun x -> Bigint.to_string (size x)) special_uops
          in
          let axes = List.map (fun x -> Render.render (nth x 0)) (rngs k) in
          k_type ^ String.concat "_" (("" :: special_ops) @ axes)
    in
    replace k.ast
      ~arg:
        (Kernel
           (kernel_info ~name ~applied_opts:(applied_opts k) ~optimized:true ()))
end

(* Whether a loop of [ast], or of a body it calls, runs as many trips as memory
   holds, as [j < x[i]]: its time depends on data a search does not have. *)
let bound_by_memory ast =
  List.exists
    (fun u -> op u = Op.Range && bound_loads u)
    (toposort ~calls:Enter ast)

(* Whether [u] was made for its builder's threads: shared memory sized for one
   workgroup, a barrier every thread must reach, a matrix multiply-accumulate on
   a warp's lanes, or code in the target's language. A split of an axis into
   threads or lanes would leave each of them as the builder made it, for threads
   it did not make. Registers are each thread's own at any split: the ranges
   their cells, values and readers depend on take no lanes or threads
   ({!split_size}). *)
let fixes_threads u =
  match (op u, arg u) with
  | (Op.Param | Op.Buffer | Op.Alloc), Param p -> p.addrspace = Dtype.Local
  | (Op.Barrier | Op.Wmma), _ -> true
  | Op.Call, _ -> (
      match arg (body u) with
      | Native { code = Format _; _ } -> true
      | _ -> false)
  | _ -> false

(* Whether the builder of [ast], or of a body it calls, fixed its threads. *)
let threads_fixed ast = List.exists fixes_threads (toposort ~calls:Enter ast)

(* Weak ranges

   A weak range is its builder's promise that two points of the kernel whose
   values of it differ never meet at a cell of global or shared memory that one
   of them writes ({!Ops.Axis_type.Weak}). A store breaks it where it can be
   counted: it names fewer cells than it has points along a set of its weak
   ranges, the other ranges fixed, and neither its validity nor its gate reads
   the set, so two of those points write one cell. The sets are each weak range
   alone and all of them together: [C[r + s]] names 7 cells for 16 points of [r]
   and [s], 4 for 4 of each. Only a range whose bound is a constant or a
   variable is counted: the greatest value of another bound, as [j < i + 1] or
   [j < n (4 - n)], need not be reached, so its size need not count points. A
   range whose trips are not known at launch stays serial
   ([Scheduler.split_size]). *)

(* The constant factor of [t], if it is [c * x]: its values are multiples of
   it. *)
let factor t =
  let literal u =
    if is_literal u then
      match value u with `Int c -> Some (Bigint.abs c) | _ -> None
    else None
  in
  match (op t, src t) with
  | Op.Mul, [ a; b ] -> (
      match literal b with
      | Some c -> c
      | None -> Option.value (literal a) ~default:Bigint.one)
  | _ -> Bigint.one

(* The cells the offset [o] names along the ranges [set], the others fixed: at
   most the multiples of [g] between the least and the greatest sum of its terms
   that read [set], [g] the greatest common divisor of their constant factors.
   [C[16 (r // 8)]] names 2 cells, not 17. *)
let cells set o =
  let reads u = List.exists (fun r -> mem_ranges r u) set in
  let rec sum ((lo, hi, g) as acc) t =
    if op t = Op.Add then sum (sum acc (nth t 0)) (nth t 1)
    else if not (reads t) then acc
    else
      ( Bigint.add lo (V.to_z (vmin t)),
        Bigint.add hi (V.to_z (vmax t)),
        Bigint.gcd g (factor t) )
  in
  let lo, hi, g = sum (Bigint.zero, Bigint.zero, Bigint.zero) o in
  if Bigint.equal g Bigint.zero then Bigint.one
  else Bigint.(succ (div (sub hi lo) g))

let weak_store st =
  let idx = nth st 0 in
  let stored_in = addrspace (buf_uop (nth idx 0)) in
  (* A bound that is a constant or a variable reaches its greatest value at some
     launch, every such bound at one launch: then the product of the ranges'
     sizes counts points that one launch runs. *)
  let exact r =
    let b = without_after (nth r 0) in
    is_literal b
    ||
    match (op b, arg b) with
    | Op.Param, Param p -> p.addrspace = Dtype.Alu
    | _ -> false
  in
  let weak r =
    axis_type r = Axis_type.Weak
    && (not (Dtype.equal (dtype r) Dtype.Void))
    && exact r
    && Bigint.gt (size r) Bigint.one
  in
  (* A store inside a range of no trip never runs. *)
  let runs = Nodes.fold (fun r ok -> ok && Bigint.gt (size r) Bigint.zero) in
  let weak =
    if
      (stored_in = Some Dtype.Global || stored_in = Some Dtype.Local)
      && runs (ranges st) true
    then
      Nodes.fold (fun r acc -> if weak r then r :: acc else acc) (ranges st) []
    else []
  in
  let offsets = List.tl (src idx) in
  let gate = match src st with [ _; _; g ] -> Some g | _ -> None in
  let refute set =
    let reads u = List.exists (fun r -> mem_ranges r u) set in
    let points =
      List.fold_left (fun p r -> Bigint.mul p (size r)) Bigint.one set
    in
    let named =
      List.fold_left
        (fun p o -> Bigint.mul p (cells set (get_idx o)))
        Bigint.one offsets
    in
    if
      (not (List.exists (fun o -> reads (get_valid o)) offsets))
      && (not (Option.fold ~none:false ~some:reads gate))
      && Bigint.lt named points
    then
      invalid_arg
        (strf
           "the store to %s names %s cells for %s points of %s: a range whose \
            points meet at a cell must not be Weak"
           (Render.render idx) (Bigint.to_string named)
           (Bigint.to_string points)
           (String.concat " and " (List.map Render.render set)))
  in
  List.iter (fun r -> refute [ r ]) weak;
  match weak with _ :: _ :: _ -> refute weak | _ -> ()

(* Raises if a store of [k] breaks a weak range's promise where it can be
   counted. *)
let refute_weak k =
  List.iter
    (fun u -> if op u = Op.Store && op (nth u 0) = Op.Index then weak_store u)
    (Scheduler.slice k)

let apply_opts ?beam ~hand_coded ast ren =
  let info = info ast in
  if info.optimized then ast
  else
    let k = Scheduler.v ast ren in
    refute_weak k;
    Scheduler.convert_weak_to_global k;
    let fixed = lazy (threads_fixed ast) in
    let k =
      match (info, beam) with
      | { opts_to_apply = Some opts; _ }, _ ->
          let apply o =
            match Scheduler.apply_opt k o with
            | Ok _ -> ()
            | Error why -> invalid_arg (Lazy.force why)
          in
          List.iter apply opts;
          k
      (* A row kernel takes its row layout, which no search would find: rangeify
         computed its rows where they are read for that layout. *)
      | { row = true; applied_opts = []; _ }, _ -> hand_coded k
      | _, Some search when not (bound_by_memory ast || Lazy.force fixed) ->
          search k
      | _ when (not (Setting.value Setting.noopt)) && info.applied_opts = [] ->
          (* NOTE: hand_coded_optimizations doesn't support multiblock opts
             yet *)
          (* A kernel staging to shared memory keeps its layout; a stage
             in registers is each thread's own at any split, its ranges kept
             serial (D340). *)
          let workgroup_stage u =
            match (op u, arg u) with
            | Op.Stage, Stage o -> o.addrspace = Dtype.Local
            | _ -> false
          in
          if
            List.exists workgroup_stage (toposort ~calls:Skip ast)
            || Lazy.force fixed
          then k
          else hand_coded k
      | _ -> k
    in
    let name_override = if info.name <> "test" then Some info.name else None in
    Scheduler.get_optimized_ast ?name_override k
