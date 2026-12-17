(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let ops l = Op.Set.of_list l
let sint = sint_to_uop
let zero = `Int Bigint.zero

(* A shape as Python prints a tuple. *)
let pp_shape ppf = function
  | [ s ] -> Format.fprintf ppf "(%a,)" Sint.pp s
  | s ->
      Format.fprintf ppf "(%a)"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
           Sint.pp)
        s

(* Indexing context *)

type ctx = {
  realize_map : unit Tbl.t;  (* The nodes stored whole. *)
  non_removable : unit Tbl.t;
  broadcast : unit Tbl.t;
      (* The values stored because a broadcast reads them, their gathers
         read more elements than they hold, or a reduction reduces over them
         ({!nested}): their stores are kept. *)
  range_map : (t list * t list) Tbl.t;
      (* Each node's ranges: those that index its sources, then its output. *)
  mutable range_idx : int;
  shares : t list Tbl.t;
      (* Each store that shares its loops with others: the stores of its group,
         in order. *)
  loops : t list Tbl.t; (* A group's loops, by its first store. *)
  ends : t Tbl.t; (* A group's end, by its first store. *)
  mutable siblings : siblings list;
      (* The reductions that share their loops, newest group first: every
         reduction is in one, so their ranges are every range reduced. *)
}

and siblings = {
  sizes : sint list; (* The sizes of the axes they reduce. *)
  outer : t list; (* The ranges that index their outputs. *)
  reduced : t list; (* The ranges they reduce. *)
  reached : unit Tbl.t; (* What the members reach, but the pending ones. *)
  mutable pending : t list; (* The members whose reach is not walked yet. *)
}

(* A range of size 1 only ever takes the value 0. *)
let new_range ctx (s : sint) =
  match s with
  | Sym r when op r = Op.Range -> r
  | _ when Sint.(resolve (s <> Int 1)) ->
      let r = range ~axis_type:Weak s [ ctx.range_idx ] in
      ctx.range_idx <- ctx.range_idx + 1;
      r
  | _ -> int 0

let new_ranges ctx shape =
  List.rev (List.fold_left (fun acc s -> new_range ctx s :: acc) [] shape)

let always_contiguous =
  Op.Set.union Op.Set.defines (ops Op.[ After; Const; Load; Call ])

let realize ctx u = Tbl.replace ctx.realize_map u ()
let storage = Op.Set.union Op.Set.defines (ops [ Op.After ])

(* A gather is an index by an integer value with axes: its source is read at
   loaded positions, so it is stored whole unless it is storage. A view of
   storage is stored too, and the stage, which reads one buffer, is inlined
   back. *)
let is_gather_src src = List.exists (fun i -> ndim i > 0) (List.tl src)
let is_gather u = op u = Op.Index && is_gather_src (src u)

let realize_gathered ctx g =
  let x = nth g 0 in
  if is_gather g && not (Op.Set.mem (op x) storage) then realize ctx x

(* Arguments of calls compiled on their own *)

let loops s =
  List.exists
    (fun r -> Axis_type.equal (axis_type r) Axis_type.Loop)
    (Nodes.to_list (ranges s))

let rec strip_reshape s =
  if op s = Op.Reshape then strip_reshape (nth s 0) else s

let pp_start ppf (align, phase) =
  if phase = 0 then Format.fprintf ppf "on a %d-byte boundary" align
  else Format.fprintf ppf "%d bytes past a %d-byte boundary" phase align

(* Whether the argument [a] of the call [c] is one [c] takes as it is:
   storage or a state of it, a run of storage ({!Shape.run_of_storage}), a
   call's result or a load, and a scalar of a precompiled call. A run through
   other movements is one shrink of the storage by then: preparing the graph
   makes it one ({!Prepare.prepare_rangeify}). *)
let passed c a =
  let precompiled = match arg c with Call i -> i.precompile | _ -> false in
  has_buffer_identity ~after_ok:true a
  || op a = Op.Load
  || op a = Op.Call
  || (precompiled && addrspace a = Some Dtype.Alu && shape a = [])
  || Shape.run_of_storage a

(* A call compiled on its own, a kernel given as code or a precompiled call,
   takes flat storage at each argument: storage or a state of it, a run of
   storage, a call's result or a load, and a scalar of a precompiled call are
   passed as they are, where they start as their parameter assumes
   ({!Ops.type-param_arg}). Any other argument is stored whole first, so the
   call reads a copy of it; one the call writes, or may write where its body
   does not show its writes, is refused, since the write would land in the copy:
   given [a[::2]], the call would write every other element of [a] into storage
   of its own. A constant, which needs no storage, and another value loops move
   along, which a store before the call cannot hold, are refused. An argument
   that starts elsewhere than its parameter assumes is stored whole, as
   {!Prepare.prepare_rangeify} stores storage the call only reads, where the
   call only reads it outside loops and new storage starts where the parameter
   assumes; it is refused otherwise: given rows 20 bytes apart, a kernel that
   loads four floats at once would load them off their boundary. *)
let realize_custom_kernel_srcs ctx c =
  let written, verb =
    match Shape.written_params (nth c 0) with
    | Some w ->
        let mem i = List.mem i w in
        (mem, fun i -> if mem i then "writes" else "reads")
    | None -> ((fun _ -> true), fun _ -> "may write")
  in
  let refuse i a why =
    invalid_arg
      (Format.asprintf "a call %s its argument %d, of shape %a, %s" (verb i) i
         pp_shape (shape a) why)
  in
  let reads_storage u =
    List.exists (fun n -> Op.Set.mem (op n) storage) (toposort ~calls:Skip u)
  in
  let starts = Shape.param_starts (nth c 0) in
  List.iteri
    (fun i a ->
      let s = strip_reshape a in
      let param = List.assoc_opt i starts in
      let fits start =
        Option.fold ~none:true
          ~some:(fun param -> Shape.fits_start ~param start)
          param
      in
      let start = Shape.storage_phase s in
      let off_start why =
        refuse i a
          (Format.asprintf
             "which starts %a, where its parameter assumes a start %a: %s"
             pp_start start pp_start (Option.get param) why)
      in
      let passed = passed c s in
      if passed && fits start then ()
      else if written i && passed then
        off_start "the call cannot take it as it is, and would write a copy"
      else if written i then
        refuse i a
          "which is neither storage nor a run of its elements: the write \
           would land in a copy"
      else if not (reads_storage s) then
        refuse i a "a constant: store it into storage first"
      else if loops s && passed then
        off_start
          "the call cannot take it as it is, and no store before the call can \
           hold a value a loop moves along"
      else if loops s then
        refuse i a
          "which moves with a loop and is no row of storage it can take: store \
           it into storage first"
      else if not (fits Shape.allocated_start) then
        refuse i a
          (Format.asprintf
             "which would be stored whole %a, where its parameter assumes a \
              start %a"
             pp_start Shape.allocated_start pp_start (Option.get param))
      else if
        passed
        && has_buffer_identity ~after_ok:true s
        && Shape.reads_storage_written c i
      then
        (* Scheduling reads a copy, one made each trip in a loop: stored here,
           it would be made once. *)
        ()
      else begin
        realize ctx s;
        Tbl.replace ctx.non_removable s ()
      end)
    (List.tl (src c))

let pm_generate_realize_map =
  let mark f ctx m =
    f ctx m;
    None
  in
  Pattern_matcher.v (fun () ->
      [
        rule_ctx
          (Upat.op Op.Call ~name:"c" ~allow_any_len:true
             ~src:[ Upat.v ~op:(ops [ Op.Sink; Op.Program; Op.Linear ]) () ])
          (mark (fun ctx m -> realize_custom_kernel_srcs ctx (m "c")));
        rule_ctx
          (Upat.op Op.Store ~name:"tr")
          (mark (fun ctx m -> realize ctx (m "tr")));
        rule_ctx
          (Upat.op Op.Index ~name:"g" ~allow_any_len:true)
          (mark (fun ctx m -> realize_gathered ctx (m "g")));
      ])

(* Applying ranges *)

(* The ranges of [x] as its source [s] sees them: without the axes [s] lacks,
   and [0] on the axes [x] broadcasts it over. *)
let broadcast_rngs x s rngs =
  if not (Op.Set.mem (op x) Op.Set.broadcastable) then rngs
  else
    let baxes = broadcast_axes (shape s) (shape x)
    and nleft = ndim x - ndim s in
    List.concat
      (List.mapi
         (fun j r ->
           if j < nleft then []
           else if List.mem j baxes then [ const_like r zero ]
           else [ r ])
         rngs)

(* The operations whose sources hold no data, and those whose first alone
   does. *)
let no_data = Op.Set.union Op.Set.defines (ops Op.[ Range; Special ])

let first_data =
  Op.Set.union Op.Set.movement
    (ops Op.[ Index; Stage; Reduce; After; End; Backedge; Copy ])

(* The sources that hold data, as opposed to shapes, bounds and ranges. *)
let data_srcs u =
  let op = op u and src = src u in
  let first = match src with s :: _ -> [ s ] | [] -> [] in
  if Op.Set.mem op no_data then []
  else if op = Op.Index && is_gather_src src then src
  else if is_group u then (* every store is data *) src
  else if Op.Set.mem op first_data then first
  else src

(* [s], a source of an indexed node read at [src_rngs] if [indexed]: storage
   indexed, a source stored whole staged over its own ranges and indexed, and
   any other source as it is. *)
(* The end of a group of stores: one end of all of them over their loops. *)
let end_shared ctx members =
  let first = List.hd members in
  match Tbl.find_opt ctx.ends first with
  | Some e -> e
  | None ->
      let closed = snd (Tbl.find ctx.range_map first) in
      List.iter (Tbl.remove ctx.realize_map) members;
      let e =
        end_ (group members) (List.filter (fun r -> op r = Op.Range) closed)
      in
      Tbl.replace ctx.ends first e;
      e

(* A stage the graph already holds, as a function's builder writes one, is
   read as storage too: staged again, its index would be read as data. *)
let read_as_storage = Op.Set.union storage (ops [ Op.Stage ])

let stage_over ~keep s closed =
  let open_ =
    List.exists (fun r -> not (List.memq r closed)) (Nodes.to_list (ranges s))
  in
  let addrspace = if open_ then Dtype.Reg else Dtype.Global in
  bufferize ~opts:{ device = device s; addrspace; keep } s closed

let bufferize_and_index ctx ~indexed s src_rngs =
  if Op.Set.mem (op s) read_as_storage then
    if indexed then index s src_rngs else s
  else if Tbl.mem ctx.shares s then end_shared ctx (Tbl.find ctx.shares s)
  else if not (Tbl.mem ctx.realize_map s) then s
  else if op s = Op.Store then begin
    let closed = snd (Tbl.find ctx.range_map s) in
    Tbl.remove ctx.realize_map s;
    end_ s (List.filter (fun r -> op r = Op.Range) closed)
  end
  else
    let closed = snd (Tbl.find ctx.range_map s) in
    let keep =
      if Op.Set.mem (op s) always_contiguous then Whole
      else if Tbl.mem ctx.non_removable s then Argument
      else if Tbl.mem ctx.broadcast s then Broadcast
      else Removable
    in
    let staged = stage_over ~keep s closed in
    if indexed then index staged src_rngs else staged

let create_bufferize_and_index_srcs ctx x =
  let data_src_count = List.length (data_srcs x) in
  let rngs = Option.map fst (Tbl.find_opt ctx.range_map x) in
  List.mapi
    (fun i s ->
      let src_rngs =
        match rngs with Some r -> broadcast_rngs x s r | None -> []
      in
      let indexed =
        Option.is_some rngs
        && (i < data_src_count || not (Op.Set.mem (op s) read_as_storage))
      in
      bufferize_and_index ctx ~indexed s src_rngs)
    (src x)

(* A gather reads its source at the loaded index, then at its own trailing
   ranges. *)
let convert_gather ctx x =
  match (Tbl.find_opt ctx.range_map x, src x) with
  | Some (rngs, _), [ g; l ] when is_gather x ->
      let n = ndim l in
      let l = bufferize_and_index ctx ~indexed:true l (List.take n rngs) in
      Some (bufferize_and_index ctx ~indexed:true g (l :: List.drop n rngs))
  | Some _, _ when is_gather x -> invalid_arg "a gather takes one index"
  | _ -> None

(* An index of a value by scalars, which select its leading axes. A gather
   indexes by a value with axes, and an index of a stage is already the read of
   its storage. *)
let scalar_index x =
  op x = Op.Index && (not (is_gather x)) && op (nth x 0) <> Op.Stage

(* A group, like a sink, ends each of its stores over the ranges the store
   closes, and each store indexes its sources as any node does. The group of
   stores that share their loops is ended as one ({!end_shared}). *)
let create_bufferize_and_index_based_on_ranges ctx x =
  let shared s = op s <> Op.Store || Tbl.mem ctx.shares s in
  if is_group x && List.for_all shared (List.tl (src x)) then None
  else Some (replace x ~src:(create_bufferize_and_index_srcs ctx x))

(* The first source is taken from the list: rebuilding [x] on an indexed source
   would give it a shape its argument does not fit. An index by scalars reads
   its source where they select, which is that source indexed, unless it is
   already the index ([scalar_index]). *)
let convert_pad_to_where_to_keep_behavior_local ctx x =
  match Tbl.find_opt ctx.range_map x with
  | None -> None
  | Some (rngs, out)
    when op x = Op.Index
         && ((not (scalar_index x)) || List.compare_lengths rngs out = 0) ->
      None
  | Some (rngs, _) ->
      let s = List.hd (create_bufferize_and_index_srcs ctx x) in
      if s == x then None
      else
        let valid = uprod (bool true) (List.map get_valid rngs) in
        Some (where valid s (const (Dtype.const (dtype x) zero)))

let convert_reduce_to_reduce_with_ranges ctx x =
  match arg x with
  | Reduce { op = rop; num_axes } when num_axes <> 0 -> (
      match Tbl.find_opt ctx.range_map x with
      | None -> invalid_arg "a reduction of leading axes has no ranges"
      | Some (rngs, _) ->
          (* The leading axes it reduces loop beside its own ranges, but those
             of one element, which take no range. *)
          let srcs = create_bufferize_and_index_srcs ctx x in
          let popped =
            List.filter (fun r -> op r = Op.Range) (List.take num_axes rngs)
          in
          Some
            (v Op.Reduce
               ~src:((List.hd srcs :: popped) @ List.tl srcs)
               ~arg:(Reduce { op = rop; num_axes = 0 })))
  | _ -> None

(* A tree of selections on the bits of [r0], the most significant first. *)
let rec stack_select r0 srcs =
  match srcs with
  | [] -> invalid_arg "stack_select: no lanes"
  | [ x ] -> x
  | _ ->
      let n = List.length srcs in
      let half = 1 lsl (Bigint.numbits (Bigint.of_int (n - 1)) - 1) in
      let lo = List.filteri (fun i _ -> i < half) srcs
      and hi = List.filteri (fun i _ -> i >= half) srcs in
      where
        (lt (mod_ r0 (int (2 * half))) (int half))
        (stack_select r0 lo) (stack_select r0 hi)

(* A stack of shapes has no ranges. The sources are taken from the list, since a
   stack of them may not fit its shape. *)
let convert_stack_to_where ctx x =
  match Tbl.find_opt ctx.range_map x with
  | Some (_, r0 :: _) ->
      Some (stack_select r0 (create_bufferize_and_index_srcs ctx x))
  | _ -> None

let remove_movement_op_after_rangeify ctx x =
  if Tbl.mem ctx.range_map x || op (nth x 0) = Op.Index then Some (nth x 0)
  else None

let pm_apply_rangeify =
  let on o f =
    rule_ctx (Upat.v ~op:o ~name:"x" ()) (fun ctx m -> f ctx (m "x"))
  in
  Pattern_matcher.v (fun () ->
      [
        on (ops [ Op.Reduce ]) convert_reduce_to_reduce_with_ranges;
        on
          (ops [ Op.Pad; Op.Index ])
          convert_pad_to_where_to_keep_behavior_local;
        on (ops [ Op.Stack ]) convert_stack_to_where;
        on (ops [ Op.Index ]) convert_gather;
        on
          (Op.Set.diff Op.Set.all (ops [ Op.Stage; Op.Index ]))
          create_bufferize_and_index_based_on_ranges;
        on Op.Set.movement remove_movement_op_after_rangeify;
      ])

let pm_fix_deviceless =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Stage ~name:"b") (fun device m ->
            let b = m "b" in
            match arg b with
            | Bufferize ({ device = None; _ } as o) ->
                Some (replace b ~arg:(Bufferize { o with device }))
            | _ -> None);
      ])

let deviceless_stage u =
  match (op u, arg u) with
  | Op.Stage, Bufferize { device = None; _ } -> true
  | _ -> false

(* A stored value of no device, an arange or a table of constants, lives where
   the kernel that reads it computes: on the device of the nearest node above it
   that has one. A sink over several devices, each kernel on one, gives each
   device that reads the value a stage of its own: [exp2 (arange 4)] read by
   sums on CPU and CPU:1 is stored once on each. A value read by no node with a
   device, or by a store to a disk alone, lives on the sink's. On a sink of
   one device both rules place it there, and the walk that finds the readers
   is all the rule adds. *)
let fix_deviceless ?(stores = []) tsink =
  let computed b d =
    match List.assq_opt b stores with
    | Some ds -> not (List.mem d ds)
    | None -> false
  in
  (* The nodes of no device that reach a stage of no device, and the devices
     of the nodes that read them. *)
  let pending = Tbl.create 16 and readers = ref [] in
  List.iter
    (fun u ->
      match device u with
      | None ->
          if deviceless_stage u || List.exists (Tbl.mem pending) (src u) then
            Tbl.replace pending u ()
      | Some d ->
          if
            List.exists (Tbl.mem pending) (src u)
            && not (List.exists (String.equal d) !readers)
          then readers := d :: !readers)
    (toposort ~calls:Skip tsink);
  (* A stage of no range listed in [stores] without [d] is read on [d] as its
     value, which each kernel reading it there computes. *)
  let unstaged d u =
    let pm =
      Pattern_matcher.v (fun () ->
          [
            rule_ctx (Upat.op Op.Index ~name:"x") (fun () m ->
                let x = m "x" in
                match src x with
                | [ b ] when deviceless_stage b && computed b d ->
                    Some (nth b 0)
                | _ -> None);
          ])
    in
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u (After_sources pm)
  in
  let on_sink u =
    let u = match device tsink with Some d -> unstaged d u | None -> u in
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:(device tsink) u
      (After_sources pm_fix_deviceless)
  in
  (* A reader on a disk computes nothing: what it stores is computed where
     the sink computes. *)
  let reader d = not (Helpers.is_disk_device d) in
  let elsewhere d = reader d && Some d <> device tsink in
  if not (List.exists elsewhere !readers) then on_sink tsink
  else
    let placed = Hashtbl.create 4 in
    let place d u =
      let memo =
        match Hashtbl.find_opt placed d with
        | Some m -> m
        | None ->
            let m = Tbl.create 16 in
            Hashtbl.replace placed d m;
            m
      in
      match Tbl.find_opt memo u with
      | Some p -> p
      | None ->
          let p =
            graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:(Some d)
              (unstaged d u) (After_sources pm_fix_deviceless)
          in
          Tbl.replace memo u p;
          p
    in
    let pm =
      Pattern_matcher.v (fun () ->
          [
            rule_ctx (Upat.v ~op:Op.Set.all ~name:"x" ()) (fun () m ->
                let x = m "x" in
                match device x with
                | Some d when reader d && List.exists (Tbl.mem pending) (src x)
                  ->
                    let src =
                      List.map
                        (fun s -> if Tbl.mem pending s then place d s else s)
                        (src x)
                    in
                    Some (replace x ~src)
                | _ -> None);
          ])
    in
    on_sink
      (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
         (After_sources pm))

(* Movements *)

let apply_reshape in_shape out_shape urngs =
  let _, axes_in =
    List.fold_left2
      (fun (acc, axes) s r -> (Sint.(acc * s), mul (sint acc) r :: axes))
      (Int 1, []) (List.rev out_shape)
      (List.rev (src urngs))
  in
  let combined = usum (int 0) (List.rev axes_in) in
  let _, axes_out =
    List.fold_left
      (fun (c, axes) s -> (O.(c // sint s), O.(c % sint s) :: axes))
      (combined, []) (List.rev in_shape)
  in
  (* Simplifying merges what reshapes of reshapes would otherwise stack. *)
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() (Ops.sink axes_out)
    (After_sources
       (Pattern_matcher.concat
          Symbolic.[ symbolic; pm_simplify_valid; pm_drop_and_clauses ]))

let pad_valid = Pattern_matcher.concat Symbolic.[ symbolic; pm_simplify_valid ]

(* Memos of movements on indices: a devectorized kernel moves the same lane
   index through the same movement of many sources, and the reshape of an index
   is a symbolic simplification. Keys compare nodes by [==], as hash-consing
   allows. *)
module Moved = Hashtbl.Make (struct
  type t = sint list * movement * Ops.t list

  let equal_pair (a, b) (c, d) = equal_sint a c && equal_sint b d

  let equal_movement m0 m1 =
    match (m0, m1) with
    | Reshape a, Reshape b | Expand a, Expand b -> equal_shape a b
    | Pad a, Pad b | Shrink a, Shrink b -> List.equal equal_pair a b
    | Permute a, Permute b -> List.equal Int.equal a b
    | _ -> false

  let equal (s0, m0, r0) (s1, m1, r1) =
    equal_shape s0 s1 && equal_movement m0 m1 && List.equal ( == ) r0 r1

  let hash_sint = function Int n -> Hashtbl.hash n | Sym u -> Ops.hash u
  let hash_sints h l = List.fold_left (fun h s -> (h * 31) + hash_sint s) h l

  let hash_pairs h l =
    List.fold_left
      (fun h (a, b) -> (((h * 31) + hash_sint a) * 31) + hash_sint b)
      h l

  let hash (s, m, r) =
    let h =
      match m with
      | Reshape a -> hash_sints 1 a
      | Expand a -> hash_sints 2 a
      | Pad a -> hash_pairs 3 a
      | Shrink a -> hash_pairs 4 a
      | Permute a -> List.fold_left (fun h p -> (h * 31) + p) 5 a
    in
    let h = hash_sints h s in
    Hashtbl.hash (List.fold_left (fun h u -> (h * 31) + Ops.hash u) h r)
end)

type memo = Ops.t list Moved.t

let memo () = Moved.create 16

let move in_shape m rngs =
  match m with
  | Shrink b ->
      List.map2
        (fun a (off, _) ->
          if Sint.equal off (Int 0) then a else add a (sint off))
        rngs b
  | Permute p -> List.map (List.nth rngs) (Helpers.argsort p)
  | Expand added -> List.drop (List.length added) rngs
  | Pad b ->
      (* The validity is simplified on its own, so that the pad's selection
         wraps the new validity alone. *)
      List.map2
        (fun (r, sh) (off, sz) ->
          if Sint.equal sz sh && Sint.equal off (Int 0) then r
          else
            let inside =
              bitwise_and (ge r (sint off)) (lt r (sint Sint.(sh + off)))
            in
            valid
              (sub r (sint off))
              (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() inside
                 (After_sources pad_valid)))
        (List.combine rngs in_shape)
        b
  | Reshape out_shape ->
      (* Simplifying first puts the ranges in their canonical order. *)
      let sink = simplify (Ops.sink rngs) in
      let sub_array =
        List.mapi
          (fun i r ->
            ( r,
              replace r
                ~arg:
                  (Range { axis_type = Axis_type.Placeholder; axis_id = [ i ] })
            ))
          (Nodes.to_list (ranges sink))
      in
      let reshaped =
        apply_reshape in_shape out_shape
          (substitute ~calls:Skip ~pass:Fixed_point sink sub_array)
      in
      src
        (substitute ~calls:Skip ~pass:Fixed_point reshaped
           (List.map (fun (r, p) -> (p, r)) sub_array))

let apply_movement_op ?memo in_shape m rngs =
  match memo with
  | None -> move in_shape m rngs
  | Some memo -> (
      let key = (in_shape, m, rngs) in
      match Moved.find_opt memo key with
      | Some moved -> moved
      | None ->
          let moved = move in_shape m rngs in
          Moved.replace memo key moved;
          moved)

(* Rangeify *)

let rec transpose = function
  | [] -> []
  | ls when List.exists List.is_empty ls -> []
  | ls -> List.map List.hd ls :: transpose (List.map List.tl ls)

(* A node that consumers index differently gets new ranges on every axis;
   otherwise it takes theirs, valid where any of theirs is. *)
let merge_consumer_rngs rctx x consumer_rngs =
  let axes = transpose consumer_rngs in
  let locals = List.map (List.map get_idx) axes in
  if List.for_all (Helpers.all_same Ops.equal) locals then
    List.map2
      (fun local rngs ->
        let minimum_valid = usum (bool false) (List.map get_valid rngs) in
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
          (valid (List.hd local) minimum_valid)
          (After_sources Shape.symbolic))
      locals axes
  else begin
    Tbl.replace rctx.realize_map x ();
    new_ranges rctx (List.take (List.length axes) (shape x))
  end

(* Stores that share their loops

   Stored values of one shape and device share their loops when the nodes each
   computes before it reads storage or another stored value share a computed
   node, the two read no computed node through different views, as two slices
   of one reduction are, neither reads what the other writes, and neither
   waits for a write over storage the other reads as it was. Each then indexes the shared nodes
   alike, which are computed once, and the stores end as one kernel that writes
   them all: a double word's high and low parts, the two ends of one chain, are
   one kernel. A reduction of one of them alone keeps them apart, since a
   kernel of two reductions can lose the optimisations each would take.

   Two groups join only when neither reads the other through the stores of a
   third: where [b] reads [c] and [d] reads [a], the groups {a, b} and {c, d}
   would each run before and after the other. *)

let computing = Op.Set.union Op.Set.elementwise (ops [ Op.Reduce ])
let computed u = Op.Set.mem (op u) computing

(* Whether [s] computes [u] in its own kernel, as its value or a node that is
   neither stored nor always contiguous. *)
let fused rctx s u =
  u == nth s 1
  || not (Tbl.mem rctx.realize_map u || Op.Set.mem (op u) always_contiguous)

(* The nodes [s]'s value reaches before storage or a stored value, each after
   its sources. *)
let reached rctx s =
  let value = nth s 1 in
  if Tbl.mem rctx.realize_map value then []
  else toposort ~calls:Skip ~gate:(fused rctx s) value

(* The computed nodes of {!reached}. *)
let region topo = List.filter computed topo

(* The views of computed nodes among [topo], the nodes a store reaches
   ({!reached}): each movement over a computed node that [s] computes, by the
   computed node behind it. *)
let views rctx s topo =
  let movement u = Op.Set.mem (op u) Op.Set.movement in
  let rec behind u = if movement u then behind (nth u 0) else u in
  let by = Tbl.create 4 in
  List.iter
    (fun u ->
      if movement u then
        let c = behind (nth u 0) in
        if computed c && fused rctx s c then
          Tbl.replace by c (u :: Option.value (Tbl.find_opt by c) ~default:[]))
    topo;
  by

(* Whether the store [b], of backward slice [slice], is read through anything:
   its value or where it stores, which may be storage another store wrote. *)
let reads slice b = Nodes.mem b slice || Nodes.mem (base (nth b 0)) slice

(* Whether a store of backward slice [sa] waits for a write over storage that
   one of [sb] reads in a state before it. One kernel of both would run
   neither before nor after the write, as for [v + a] and [v * v + a'], where
   [a'] is [a] once assigned. *)
let waits_over sa sb =
  Nodes.fold
    (fun w found ->
      found
      || op w = Op.After
         && (not (Nodes.mem w sb))
         && Nodes.mem (base (nth w 0)) sb)
    sa false

(* The checks of a pair of stores, for tests. *)
let checks = Atomic.make 0
let store_checks () = Atomic.get checks

let joinable regions ~crossed ~reads_over slice a b =
  Atomic.incr checks;
  let reductions s =
    List.filter (fun u -> op u = Op.Reduce) (Tbl.find regions s)
  in
  let within s t =
    List.for_all (fun r -> List.memq r (Tbl.find regions t)) (reductions s)
  in
  let apart () =
    let sa = slice a and sb = slice b in
    reads sa b || reads sb a || reads_over a b || reads_over b a
    || waits_over sa sb || waits_over sb sa
  in
  List.equal Sint.equal (shape (nth a 0)) (shape (nth b 0))
  && Option.equal String.equal (device (nth a 0)) (device (nth b 0))
  && base (nth a 0) != base (nth b 0)
  && within a b && within b a
  && (not (crossed a b))
  && not (apart ())

let share_loops rctx topo =
  (* A store of no loop ends nothing, so it stays alone. *)
  let looped u = List.exists (fun s -> Sint.(resolve (s <> Int 1))) (shape u) in
  let stores =
    List.filter
      (fun u -> op u = Op.Store && Tbl.mem rctx.realize_map u && looped u)
      topo
  in
  (* A region holds each node once, so a store enters each node's list once. *)
  let regions = Tbl.create 16 and by_node = Tbl.create 64 in
  let views_of = Tbl.create 16 in
  List.iter
    (fun s ->
      let topo = reached rctx s in
      let r = region topo in
      Tbl.replace regions s r;
      Tbl.replace views_of s (lazy (views rctx s topo));
      List.iter
        (fun u ->
          let ss = Option.value (Tbl.find_opt by_node u) ~default:[] in
          Tbl.replace by_node u (s :: ss))
        r)
    stores;
  (* Whether [a] and [b] read one computed node through different views, as
     two slices of it are: indexed alike, they would compute none of it
     once. *)
  let crossed a b =
    let va = Lazy.force (Tbl.find views_of a)
    and vb = Lazy.force (Tbl.find views_of b) in
    let same us us' =
      List.for_all (fun u -> List.memq u us') us
      && List.for_all (fun u -> List.memq u us) us'
    in
    Tbl.fold
      (fun c us found ->
        found
        ||
        match Tbl.find_opt vb c with
        | Some us' -> not (same us us')
        | None -> false)
      va false
  in
  (* The state each store is listed over: the stores that made it run
     before, as the store's own reads do. *)
  let prior = Tbl.create 16 in
  let rec list_over p d =
    match op d with
    | Op.Store -> Tbl.replace prior d p
    | Op.End -> list_over p (nth d 0)
    | _ -> ()
  in
  List.iter
    (fun u ->
      if op u = Op.After && not (is_join u) then
        List.iter (list_over (nth u 0)) (List.tl (src u)))
    topo;
  (* Each store's backward slice, with the state it is listed over, made
     once. *)
  let slices = Tbl.create 16 in
  let slice s =
    match Tbl.find_opt slices s with
    | Some sl -> sl
    | None ->
        let root =
          match Tbl.find_opt prior s with
          | Some p -> sink [ s; p ]
          | None -> s
        in
        let sl = backward_slice ~calls:Skip root in
        Tbl.replace slices s sl;
        sl
  in
  (* Whether [a] reads the state [b] is listed over, which [b] writes as it
     runs: a store into a view of storage names no state of it. A store
     listed over that state too reads it through its listing alone. *)
  let own = Tbl.create 4 in
  let reads_over a b =
    match Tbl.find_opt prior b with
    | None -> false
    | Some p ->
        (match Tbl.find_opt prior a with Some q -> q != p | None -> true)
        && Nodes.mem p (slice a)
        &&
        let sl =
          match Tbl.find_opt own a with
          | Some sl -> sl
          | None ->
              let sl = backward_slice ~calls:Skip a in
              Tbl.replace own a sl;
              sl
        in
        Nodes.mem p sl
  in
  (* The stores each store reads through anything. *)
  let reads_of = Tbl.create 16 in
  let read s =
    match Tbl.find_opt reads_of s with
    | Some r -> r
    | None ->
        let sl = slice s in
        let r = List.filter (fun t -> Nodes.mem t sl) stores in
        Tbl.replace reads_of s r;
        r
  in
  (* A group's members, in the order of [stores]: two groups merge by the
     stores' positions there. *)
  let position = Tbl.create 16 in
  List.iteri (fun i s -> Tbl.replace position s i) stores;
  let rec merge a b =
    match (a, b) with
    | [], l | l, [] -> l
    | x :: a', y :: b' ->
        if Tbl.find position x < Tbl.find position y then x :: merge a' b
        else y :: merge a b'
  in
  (* Groups by their first store, each store's group by its first store. *)
  let groups = Tbl.create 16 and first = Tbl.create 16 in
  List.iter
    (fun s ->
      Tbl.replace groups s [ s ];
      Tbl.replace first s s)
    stores;
  (* Whether a store of the group of [fa] reads one of the group of [fb],
     through anything and the stores of other groups. *)
  let reaches fa fb =
    let seen = Tbl.create 8 in
    let rec go = function
      | [] -> false
      | f :: _ when f == fb -> true
      | f :: rest when Tbl.mem seen f -> go rest
      | f :: rest ->
          Tbl.replace seen f ();
          let next =
            List.concat_map
              (fun s -> List.map (Tbl.find first) (read s))
              (Tbl.find groups f)
          in
          go (List.rev_append next rest)
    in
    go [ fa ]
  in
  (* Pairs of groups that cannot join, by their first stores' positions [i <
     j] as [i * n + j]. A group only grows and keeps its first store, or stops
     being a group, so a pair that failed fails again: two stores are checked
     once, not at each node they share. *)
  let apart = Hashtbl.create 16 and n = List.length stores in
  let join a b =
    let fa = Tbl.find first a and fb = Tbl.find first b in
    let i = Tbl.find position fa and j = Tbl.find position fb in
    let pair = (min i j * n) + max i j in
    if fa != fb && not (Hashtbl.mem apart pair) then
      let ga = Tbl.find groups fa and gb = Tbl.find groups fb in
      if
        List.for_all
          (fun s ->
            List.for_all (joinable regions ~crossed ~reads_over slice s) gb)
          ga
        && not (reaches fa fb || reaches fb fa)
      then begin
        let members = merge ga gb in
        let f = List.hd members in
        Tbl.remove groups fa;
        Tbl.remove groups fb;
        Tbl.replace groups f members;
        List.iter (fun s -> Tbl.replace first s f) members
      end
      else Hashtbl.replace apart pair ()
  in
  List.iter
    (fun u ->
      match Tbl.find_opt by_node u with
      | Some (s :: rest) -> List.iter (join s) rest
      | _ -> ())
    topo;
  Tbl.iter
    (fun _ members ->
      if List.length members > 1 then
        List.iter (fun s -> Tbl.replace rctx.shares s members) members)
    groups

(* A realized node's loops: new ones, or its group's. *)
let loops_of rctx x =
  match Tbl.find_opt rctx.shares x with
  | None -> new_ranges rctx (shape x)
  | Some members -> (
      let f = List.hd members in
      match Tbl.find_opt rctx.loops f with
      | Some r -> r
      | None ->
          let r = new_ranges rctx (shape x) in
          Tbl.replace rctx.loops f r;
          r)

(* Reductions that share their loops

   A reduction reduces its source over ranges of its own. Reductions whose
   outputs are indexed by the same ranges and that reduce axes of the same sizes
   take the same ranges instead when neither reads the other: their sources are
   then indexed alike, so the nodes they share are computed once, and their
   accumulators add in one loop. Reverse mode makes such reductions: the
   cotangent of a value that operations broadcast sums one reduction per
   operation, each over the same cotangent computation.

   The walk meets a reduction before those it reads, so a reduction joins the
   first group of its key whose members do not reach it. A group walks what its
   members reach only once a second reduction asks to join it. *)

let reaches g x =
  let unseen u = not (Tbl.mem g.reached u) in
  List.iter
    (fun m ->
      List.iter
        (fun u -> Tbl.replace g.reached u ())
        (toposort ~calls:Skip ~gate:unseen (nth m 0)))
    g.pending;
  g.pending <- [];
  Tbl.mem g.reached x

let reduce_loops rctx x sizes outer =
  let fits g =
    List.equal Sint.equal g.sizes sizes
    && List.equal Ops.equal g.outer outer
    && not (reaches g x)
  in
  match List.find_opt fits rctx.siblings with
  | Some g ->
      g.pending <- x :: g.pending;
      g.reduced
  | None ->
      let reduced = new_ranges rctx sizes in
      let g =
        { sizes; outer; reduced; reached = Tbl.create 64; pending = [ x ] }
      in
      rctx.siblings <- g :: rctx.siblings;
      reduced

(* A reduction of [nested_terms] terms or more that another reduction reads
   inside the ranges it reduces is stored. Inlined, its terms run inside the
   enclosing reduction's loop, which no thread split, tile or tensor core
   takes: on an RTX 5000 Ada the sum of a weighted 4096 x 512 x 4096 float32
   contraction took 46.8 ms inlined and 1.0 stored, the sum of the squared row
   sums of 4096 x 4096 5.4 and 0.12. Storing costs a kernel and a buffer of
   the result's shape; [2{^21}] terms at the inlined rate take about a launch's
   10 us. A reduction of at most [inline_terms] terms an element costs little
   inside the other's loop and stays: Q8_0's sum of each block of 32 codes,
   stored, took gpt-oss's 512-token prefill from 86 ms to 250. On a
   host, whose few threads lose less inside the loop, storing gained 4x on the
   row sums of 2048 x 2048 and lost 1.4x on a sum over 64 of 4096 x 64 x 64. *)
let nested_terms = 1 lsl 21

let inline_terms = 32

(* Whether a reduction over axes of sizes [sizes] sums more than
   [inline_terms] terms an element, a symbolic size counting as more. *)
let long sizes =
  let rec over n = function
    | [] -> false
    | Int k :: rest -> n * k > inline_terms || over (n * k) rest
    | Sym _ :: _ -> true
  in
  over 1 sizes

(* The ranges another reduction reduces that [x] is read inside ([rngs], its
   consumers' ranges), where [x] is a reduction of at least [nested_terms]
   terms, a symbolic size counting at its largest, and of more than
   [inline_terms] terms an element ({!long}); none otherwise. *)
let nested rctx x rngs =
  let reduced r =
    List.exists (fun g -> List.exists (Ops.equal r) g.reduced) rctx.siblings
  in
  if
    max_numel (nth x 0) >= nested_terms
    &&
    match arg x with
    | Reduce { num_axes; _ } -> long (List.take num_axes (shape (nth x 0)))
    | _ -> false
  then List.filter reduced (Nodes.to_list (ranges (Ops.sink rngs)))
  else []

(* The fewest elements [u] holds, a symbolic size counting at its least. *)
let least_numel u =
  List.fold_left
    (fun n (s : sint) ->
      match s with
      | Int k -> n *. float_of_int k
      | Sym s -> n *. Dtype.Value.to_float (vmin s))
    1. (shape u)

(* The fewest trips the distinct ranges [rs] make together. *)
let least_trips rs =
  List.fold_left
    (fun n r -> n *. Dtype.Value.to_float (vmin (nth r 0)))
    1.
    (List.sort_uniq Ops.compare rs)

(* Kernels are internal, and an after carries no ranges, as a sink does not. *)
let no_ranges = ops Op.[ Call; After ]

let assign_ranges rctx ~consumer_map ~ending_ranges x =
  let consumers = List.rev (Tbl.find consumer_map x) in
  let ended_above u = Option.value (Tbl.find_opt ending_ranges u) ~default:[] in
  (* The ranges that end above this node, which its consumers do not count. *)
  let ending = ref (List.concat_map ended_above consumers) in
  (* The ranges the consumers iterate that this node is broadcast over. *)
  let ended =
    List.concat_map
      (fun c ->
        match Tbl.find_opt rctx.range_map c with
        | Some (rngs, _) when Op.Set.mem (op c) Op.Set.broadcastable ->
            List.map (List.nth rngs) (broadcast_axes (shape x) (shape c))
        | _ -> [])
      consumers
  in
  let broadcast_ended = Nodes.to_list (ranges (Ops.sink ended)) in
  let broadcast_ending_ranges = broadcast_ended <> [] in
  (* The fusion decision: a reduction is stored before it is broadcast. *)
  if op x = Op.Reduce then ending := broadcast_ended @ !ending;
  (* A gather's source sees all its ranges, and its index the leading ones,
     which the index shapes. *)
  let consumer_rngs =
    List.concat_map
      (fun c ->
        match Tbl.find_opt rctx.range_map c with
        | None -> []
        | Some (rngs, _) when is_gather c ->
            List.concat
              (List.mapi
                 (fun j s ->
                   if s != x then []
                   else if j = 0 then [ rngs ]
                   else [ List.take (ndim x) rngs ])
                 (src c))
        | Some _ when shape_opt x = Some [] ->
            (* A scalar broadcast by a store or a cast has no axis of its
               own: the consumer's ranges are not its. *)
            [ [] ]
        | Some (rngs, _) -> [ broadcast_rngs c x rngs ])
      consumers
  in
  (* The other fusion decision: a large reduction is stored before another
     reduces over it. *)
  if op x = Op.Reduce then
    ending := nested rctx x (List.concat consumer_rngs) @ !ending;
  let out_rngs =
    if Tbl.mem rctx.realize_map x then begin
      (* A value stored already, as a gather's source is, is read where it is
         broadcast when its consumers broadcast it, or when its gathers,
         inlined, would compute more elements than it holds: each element a
         gather reads, again at each trip of the ranges that end above it. A
         few rows of a larger table broadcast along a few rows stay unmarked.
         The work inlined counts at its least and the elements held at their
         most, so a symbolic size leans toward inlining. *)
      let gathers =
        List.filter (fun c -> is_gather c && nth c 0 == x) consumers
      in
      let computed_inlined =
        List.fold_left
          (fun n c -> n +. (least_numel c *. least_trips (ended_above c)))
          0. gathers
      in
      if
        broadcast_ending_ranges || computed_inlined > float_of_int (max_numel x)
      then Tbl.replace rctx.broadcast x ();
      ending := [];
      Some (loops_of rctx x)
    end
    else
      match consumer_rngs with
      | [] -> None
      | [ rngs ] -> Some rngs
      | _ ->
          let rngs = merge_consumer_rngs rctx x consumer_rngs in
          (* Stored for consumers that read it at different indices, a value
             they broadcast is read where it is broadcast. *)
          if Tbl.mem rctx.realize_map x && broadcast_ending_ranges then
            Tbl.replace rctx.broadcast x ();
          Some rngs
  in
  Option.iter
    (fun out_rngs ->
      let out_rngs =
        if !ending <> [] && computed x then begin
          ending := [];
          (* A value of no axes that computes a reduction is stored too, as one
             element: inlined where it is broadcast, each element of the
             consumer would compute the reduction whole. Without a reduction it
             is scalar arithmetic, which may be an offset. *)
          if
            List.is_empty out_rngs
            && not (op_in_backward_slice_with_self ~calls:Skip x [ Op.Reduce ])
          then out_rngs
          else begin
            Tbl.replace rctx.realize_map x ();
            Tbl.replace rctx.broadcast x ();
            new_ranges rctx (List.take (List.length out_rngs) (shape x))
          end
        end
        else out_rngs
      in
      ending := broadcast_ended @ !ending;
      let rngs =
        if Op.Set.mem (op x) Op.Set.movement then
          apply_movement_op (shape (nth x 0)) (marg x) out_rngs
        else if op x = Op.Stack then List.drop 1 out_rngs
          (* an index whose scalars and output ranges address every axis of its
             source: the scalars select the leading axes *)
        else if
          scalar_index x
          && List.length (src x) - 1 + List.length out_rngs = ndim (nth x 0)
        then List.tl (src x) @ out_rngs
        else out_rngs
      in
      (* An expand that injects a range does not end it. Ending the others is
         why convolutions are stored. *)
      (if op x = Op.Expand then
         match marg x with
         | Expand added
           when List.for_all
                  (function Int _ -> true | Sym s -> op s <> Op.Range)
                  (shape x) ->
             let injected = List.take (List.length added) out_rngs in
             ending := Nodes.to_list (ranges (Ops.sink injected)) @ !ending
         | _ -> ());
      let rngs =
        match arg x with
        | Reduce { num_axes; _ } ->
            reduce_loops rctx x (List.take num_axes (shape (nth x 0))) out_rngs
            @ out_rngs
        | _ -> rngs
      in
      Tbl.replace rctx.range_map x (rngs, out_rngs))
    out_rngs;
  Tbl.replace ending_ranges x (List.sort_uniq Ops.compare !ending)

(* Products that share no kernel

   A matrix product is a sum of products whose factors each read an output
   axis the other does not read, as [x·W] reads [x]'s rows and [W]'s
   columns. A tensor core computes one product a kernel: in a kernel of
   several, as reverse mode makes of a cotangent read by several products,
   [dY₁·W₁ᵀ + dY₂·W₂ᵀ + dY₃·W₃ᵀ], each product runs without a core. So
   where a core of the device takes them, its types and its shape as the
   heuristic asks before it takes one, two products of which neither reads
   the other never share a kernel, whatever their sums' lengths: the later
   one in the walk is stored, at the first narrowing cast its consumer reads
   it through past its own initial value, or as the sum itself where there
   is none. The stored value is the one the kernel computed, and the cast
   stores it at the width its consumer reads: the bits equal the fused
   kernel's at the same optimisations, and against a schedule without the
   split, where a core then takes each product in its own order, they move
   within the contraction's bound. A product read inside another's sum is {!nested}'s to decide. The
   decision is taken before stores share their loops, over each stored
   value's kernel as the stores so far make it, and the values stored later
   only split kernels further. *)

(* [u] behind the movements over it. *)
let rec behind u =
  if Op.Set.mem (op u) Op.Set.movement then behind (nth u 0) else u

(* The ranges of [idx], an index of [u]'s axes, that [u] reads: [idx] moved
   through each movement and into the sources of each elementwise node down
   to the nodes that are neither, or that are stored, as rangeify moves a
   node's ranges to its sources; a constant reads none. *)
let read_ranges rctx u idx =
  let found = Tbl.create 8 and seen = Tbl.create 16 in
  let rec walk u idx =
    let at = Option.value (Tbl.find_opt seen u) ~default:[] in
    if not (List.exists (List.equal ( == ) idx) at) then begin
      Tbl.replace seen u (idx :: at);
      if Op.Set.mem (op u) Op.Set.movement then
        walk (nth u 0) (apply_movement_op (shape (nth u 0)) (marg u) idx)
      else if
        Op.Set.mem (op u) Op.Set.elementwise
        && not (Tbl.mem rctx.realize_map u)
      then List.iter (fun s -> walk s (broadcast_rngs u s idx)) (src u)
      else if op u <> Op.Const then
        List.iter
          (fun r -> Tbl.replace found r ())
          (Nodes.to_list (ranges (Ops.sink idx)))
    end
  in
  walk u idx;
  found

(* Whether [u] converts integer codes into floats, by a cast or a bitcast
   outside memory, as {!Stage.decoded} asks of a kernel's operand: integers
   that memory gives (storage, a stored value, a load or a call's result),
   through integer arithmetic alone. A variable, which the kernel reads
   from no memory, gives no codes, nor does a cast that is stored. *)
let decoded rctx u =
  let variable v =
    match arg v with Param { slot = -1; _ } -> true | _ -> false
  in
  let memory v =
    op v <> Op.Const
    && (not (variable v))
    && (Tbl.mem rctx.realize_map v || Op.Set.mem (op v) always_contiguous)
  in
  let coded = Tbl.create 16 in
  let rec codes v =
    match Tbl.find_opt coded v with
    | Some b -> b
    | None ->
        let b =
          Dtype.is_int (dtype v) && (memory v || List.exists codes (src v))
        in
        Tbl.add coded v b;
        b
  in
  let converts v =
    (op v = Op.Cast || op v = Op.Bitcast)
    && (not (memory v))
    && Dtype.is_float (dtype v)
    && codes (nth v 0)
  in
  List.exists converts
    (toposort ~calls:Skip ~gate:(fun v -> not (memory v)) u)

(* Whether the reduction [r] is a matrix product that one of [cores]
   computes: an addition of products, through movements and at most one
   cast, whose factors each read an axis of [r]'s output that the other does
   not, and a core that multiplies them into [r]'s type ({!Tc.takes}) fits
   its shape as the heuristic asks before it takes one
   ({!Heuristic.core_fits_shape}): its rows the axes only one factor reads,
   its outputs those only the other reads, and its block the axes [r]
   reduces, a symbolic extent counting at its largest, each factor asked
   as {!decoded} or stored. *)
let core_product rctx cores r =
  let rec product casts u idx =
    match op u with
    | Op.Mul -> Some (u, idx)
    | Op.Cast when casts = 0 -> product 1 (nth u 0) idx
    | o when Op.Set.mem o Op.Set.movement ->
        product casts (nth u 0)
          (apply_movement_op (shape (nth u 0)) (marg u) idx)
    | _ -> None
  in
  match arg r with
  | Reduce { op = Op.Add; num_axes } -> (
      let x = nth r 0 in
      let takes m tc =
        Tc.takes tc ~acc:(dtype r) (behind (nth m 0)) (behind (nth m 1))
      in
      (* A range for each axis of [x], an axis of one element read at [0]:
         the first [num_axes] are the reduced ones. Their numbers, below
         every range's, name no range of the graph. *)
      let axes =
        List.mapi
          (fun i (s : sint) ->
            match s with
            | Int 1 -> int 0
            | s -> range ~axis_type:Axis_type.Weak s [ -1; i ])
          (shape x)
      in
      let extent u =
        List.fold_left2
          (fun n a (s : sint) ->
            if a != u then n
            else
              match s with
              | Int k -> k
              | Sym v -> Dtype.Value.to_int (vmax v) + 1)
          1 axes (shape x)
      in
      match product 0 x axes with
      | Some (m, idx) when List.exists (takes m) cores ->
          let reduced = List.take num_axes axes in
          let a = nth m 0 and b = nth m 1 in
          let ra = read_ranges rctx a (broadcast_rngs m a idx)
          and rb = read_ranges rctx b (broadcast_rngs m b idx) in
          (* The elements of the axes [reads] reads alone. *)
          let own reads other =
            Tbl.fold
              (fun r () n ->
                if List.memq r reduced || Tbl.mem other r then n
                else n * extent r)
              reads 1
          in
          let rows = own ra rb and outputs = own rb ra in
          let decoded = (decoded rctx a, decoded rctx b) in
          let block =
            List.fold_left (fun n u -> n * extent u) 1 reduced
          in
          rows > 1 && outputs > 1
          && List.exists
               (fun tc ->
                 takes m tc
                 && Heuristic.core_fits_shape tc ~decoded ~rows ~outputs ~block)
               cores
      | _ -> false)
  | _ -> false

(* The nodes a kernel computes from [u] up, each after its sources: [u] and
   what it reads short of storage and stored values. *)
let computes rctx u =
  let inside v =
    v == u
    || not (Tbl.mem rctx.realize_map v || Op.Set.mem (op v) always_contiguous)
  in
  toposort ~calls:Skip ~gate:inside u

(* The nodes the kernel of the stored value [x] computes ({!computes}): a
   store's value's, or [x]'s own. *)
let kernel_nodes rctx x =
  if op x <> Op.Store then computes rctx x
  else if Tbl.mem rctx.realize_map (nth x 1) then []
  else computes rctx (nth x 1)

(* The node a product [p] is stored as: the first narrowing cast its one
   consumer reads it through, past casts and the addition of a value that
   computes no reduction, its initial value, or [p] itself where there is
   none. *)
let stored_as consumers p =
  let rec up u =
    match Tbl.find_opt consumers u with
    | Some [ c ] when op c = Op.Cast ->
        if Dtype.itemsize (dtype c) < Dtype.itemsize (dtype u) then Some c
        else up c
    | Some [ c ] when op c = Op.Add ->
        let init = if nth c 0 == u then nth c 1 else nth c 0 in
        if op_in_backward_slice_with_self ~calls:Skip init [ Op.Reduce ] then
          None
        else up c
    | _ -> None
  in
  Option.value (up p) ~default:p

let split_products rctx ~cores topo =
  let cores_of u =
    match device u with
    | Some d -> (
        match List.assoc_opt d cores with
        | Some (c : Heuristic.cores) -> c.tensor
        | None -> [])
    | None -> []
  in
  if List.exists (fun (_, (c : Heuristic.cores)) -> c.tensor <> []) cores
  then begin
    let consumers = Tbl.create 256 in
    List.iter
      (fun c ->
        List.iter
          (fun x ->
            let cs = Option.value (Tbl.find_opt consumers x) ~default:[] in
            if not (List.memq c cs) then Tbl.replace consumers x (c :: cs))
          (data_srcs c))
      topo;
    let split root =
      let products =
        List.filter
          (fun u ->
            op u = Op.Reduce
            && match cores_of u with
               | [] -> false
               | cs -> core_product rctx cs u)
          (kernel_nodes rctx root)
      in
      let stored = ref [] in
      ignore
        (List.fold_left
           (fun kept p ->
             let reads = computes rctx p in
             let x = stored_as consumers p in
             if
               List.exists (fun k -> not (List.memq k reads)) kept
               && not (Tbl.mem rctx.realize_map x)
             then begin
               realize rctx x;
               stored := x :: !stored;
               kept
             end
             else p :: kept)
           [] products);
      List.rev !stored
    in
    (* Each stored value's kernel, those this pass stores included. *)
    let rec go = function
      | [] -> ()
      | x :: rest -> go (split x @ rest)
    in
    go (List.filter (Tbl.mem rctx.realize_map) topo)
  end

let run_rangeify ~cores tsink =
  let tsink_toposort = toposort ~calls:Skip ~gate:gate_kernel_sink tsink in
  let rctx =
    {
      realize_map = Tbl.create 64;
      non_removable = Tbl.create 8;
      broadcast = Tbl.create 8;
      range_map = Tbl.create 256;
      range_idx = 0;
      shares = Tbl.create 8;
      loops = Tbl.create 8;
      ends = Tbl.create 8;
      siblings = [];
    }
  in
  ignore
    (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:rctx tsink
       (After_sources pm_generate_realize_map));
  split_products rctx ~cores tsink_toposort;
  share_loops rctx tsink_toposort;
  let consumer_map = Tbl.create 256 in
  List.iter (fun x -> Tbl.replace consumer_map x []) tsink_toposort;
  List.iter
    (fun c ->
      List.iter
        (fun x ->
          match Tbl.find_opt consumer_map x with
          | Some (c' :: _) when c' == c -> ()
          | Some cs -> Tbl.replace consumer_map x (c :: cs)
          | None -> ())
        (data_srcs c))
    tsink_toposort;
  let ending_ranges = Tbl.create 256 in
  List.iter
    (fun x ->
      if not (Op.Set.mem (op x) no_ranges) then
        assign_ranges rctx ~consumer_map ~ending_ranges x)
    (List.rev tsink_toposort);
  let tsink =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:rctx tsink
      (Before_sources pm_apply_rangeify)
  in
  fix_deviceless tsink
