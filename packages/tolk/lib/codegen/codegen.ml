(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let rule = Pattern_matcher.rule
let pm = Pattern_matcher.v
let ( ++ ) = Pattern_matcher.append
let lift = Pattern_matcher.with_ctx
let ops l = Op.Set.of_list l
let setting = Setting.value
let upto n = List.init n Fun.id
let srcs u = List.tl (src u)
let without_last l = List.rev (List.tl (List.rev l))
let last l = List.hd (List.rev l)
let others dims n = List.filter (fun i -> not (List.mem i dims)) (upto n)

(* The columns of [rows], which are of one length. *)
let rec transposed rows =
  if List.for_all List.is_empty rows then []
  else List.map List.hd rows :: transposed (List.map List.tl rows)

(* The bounds of each name's variables in [sink]: what all of them hold. *)
let name_bounds sink =
  let bounds = Hashtbl.create 8 in
  List.iter
    (fun u ->
      match arg u with
      | Param { slot = -1; name; vmin_vmax = Some (lo, hi); _ } ->
          let lo, hi =
            match Hashtbl.find_opt bounds name with
            | Some (lo', hi') -> Dtype.Value.(max lo' lo, min hi' hi)
            | None -> (lo, hi)
          in
          Hashtbl.replace bounds name (lo, hi)
      | _ -> ())
    (toposort ~calls:Skip sink);
  bounds

(* After the parameters, one slot per name, and one parameter: a run binds a
   name to one value, which lies in the bounds of each variable of the name, so
   each is the first one met, of the bounds all of them hold, cast to its own
   type. *)
let pm_number_params =
  pm (fun () ->
      [
        rule_ctx (Upat.op Op.Param ~name:"x") (fun (first, bounds, names) m ->
            match arg (m "x") with
            | Param p when p.slot = -1 -> (
                match Hashtbl.find_opt names p.name with
                | Some x when Dtype.equal (dtype x) (dtype (m "x")) -> Some x
                | Some x -> Some (cast x (dtype (m "x")))
                | None ->
                    let slot = first + Hashtbl.length names in
                    let vmin_vmax = Hashtbl.find_opt bounds p.name in
                    let x =
                      replace (m "x") ~arg:(Param { p with slot; vmin_vmax })
                    in
                    Hashtbl.add names p.name x;
                    Some x)
            | _ -> None);
      ])

(* Expanding vector axes *)

(* The position of each vector axis in the shapes the expander gives. Where tolk
   fills vector registers, the axes of a kernel without a reduce stand by how
   far a step of each moves the store that it moves least, the farthest first: a
   vector then holds lanes that are stored together. A C compiler finds them in
   any order. An axis that moves no store by a constant comes before the others.
   A reduce may read its operands along another axis. *)
let build_range_map (ren : Renderer.t) sink =
  let nodes = toposort ~calls:Skip sink in
  let lanes =
    List.filter (fun x -> is Op.Range x && axis_type x = Axis_type.Upcast) nodes
  in
  let places u =
    if is Op.Store u && is Op.Index (nth u 0) then
      List.map get_idx (List.tl (src (nth u 0)))
    else []
  in
  let stored = List.concat_map places nodes in
  let distance r =
    List.filter_map (Heuristic_common.stride r) stored
    |> List.map Bigint.abs |> List.sort Bigint.compare
    |> Fun.flip List.nth_opt 0
  in
  let farthest_first (_, d) (_, d') =
    Option.compare (Fun.flip Bigint.compare) d d'
  in
  let lanes =
    if Renderer.fills_vectors ren && not (List.exists (is Op.Reduce) nodes) then
      List.map (fun r -> (r, distance r)) lanes
      |> List.stable_sort farthest_first
      |> List.map fst
    else lanes
  in
  let ctx = Hashtbl.create 8 in
  List.iteri (fun i x -> Hashtbl.replace ctx (axis_type x, axis_id x) i) lanes;
  ctx

(* The greatest or the product of booleans that a loop carries, as the greatest
   of bytes. Its running value is storage, which holds bytes ([byte_access]):
   joined to it as a mask, each trip would turn it into one and back. A product
   is true if the opposite of no byte is. *)
let bytes_in_loop r =
  let op, num_axes = reduce_arg r in
  let is_carried = List.exists (is Op.Range) (srcs r) in
  if not (is_carried && Dtype.is_bool (dtype r)) then None
  else
    let bytes = cast (nth r 0) Dtype.Uint8 in
    let finds u =
      let arg = Reduce { op = Op.Max; num_axes } in
      cast (replace r ~src:(u :: srcs r) ~arg) Dtype.Bool
    in
    match op with
    | Op.Max -> Some (finds bytes)
    | Op.Mul -> Some (logical_not (finds (bitwise_xor bytes (int 1))))
    | _ -> None

(* A value's axes are those of the lanes, one for each range in lanes, and then
   its own. A result without lanes has its own alone, as a value that reads none
   has: the count and the condition of a loop are scalars. *)
let expand_reduce r =
  let range_srcs, expanded = List.partition (is Op.Range) (srcs r) in
  let wide u =
    let s = shape u in
    List.filter (fun i -> Sint.(resolve (List.nth s i > Int 1))) (upto (ndim u))
  in
  match List.concat_map wide expanded with
  | [] -> None
  | new_axes ->
      let op, num_axes = reduce_arg r and x = nth r 0 in
      assert (num_axes = 0);
      (* permute so new_axes come to front, then reduce *)
      let perm = new_axes @ others new_axes (ndim x) in
      let out_shape =
        List.mapi
          (fun i s -> if List.mem i new_axes then Int 1 else s)
          (shape x)
      in
      let lanes = ndim (List.hd expanded) in
      let is_one = List.for_all (Sint.equal (Int 1)) in
      let out_shape =
        if is_one (List.take lanes out_shape) then List.drop lanes out_shape
        else out_shape
      in
      let num_axes = List.length new_axes in
      let arg = Reduce { op; num_axes } in
      Some
        (reshape
           (v Op.Reduce ~src:(permute x perm :: range_srcs) ~arg)
           out_shape)

let contract_axis u dims =
  flatten ~start:(-List.length dims) (permute u (others dims (ndim u) @ dims))

let unroll_axis u dims sizes =
  let out = unflatten u (-1) (List.map (fun n -> Int n) sizes) in
  permute out (Helpers.argsort (others dims (ndim out) @ dims))

let expand_wmma ctx u =
  match arg u with
  | Wmma ({ upcast_axes = Some (a0, a1, a2); _ } as w) ->
      let axes l = List.map (fun (rn, _) -> Hashtbl.find ctx rn) l in
      let wmma =
        replace u
          ~src:
            [
              contract_axis (nth u 0) (axes a0);
              contract_axis (nth u 1) (axes a1);
              nth u 2;
            ]
          ~arg:(Wmma { w with upcast_axes = None })
      in
      Some (unroll_axis wmma (axes a2) (List.map snd a2))
  | _ -> None

let expand_range ctx r =
  Hashtbl.find_opt ctx (axis_type r, axis_id r)
  |> Option.map (fun axis ->
      let n = Dtype.Value.to_int (vmax r) + 1 in
      let c =
        consts ~dtype:(dtype r)
          (List.map (fun i -> `Int (Bigint.of_int i)) (upto n))
      in
      reshape c
        (List.map
           (fun i -> Int (if i = axis then n else 1))
           (upto (Hashtbl.length ctx))))

(* A store of lanes ends no loop over them. *)
let end_loops e =
  let runs r = Nodes.cardinal (ranges r) > 0 in
  Some (replace e ~src:(nth e 0 :: List.filter runs (srcs e)))

let expander =
  pm (fun () ->
      [
        rule (Upat.op Op.Reduce ~name:"r") (fun m -> bytes_in_loop (m "r"));
        rule (Upat.op Op.Reduce ~name:"r") (fun m -> expand_reduce (m "r"));
        rule_ctx (Upat.op Op.Range ~name:"r") (fun ctx m ->
            expand_range ctx (m "r"));
        rule (Upat.op Op.End ~name:"e") (fun m -> end_loops (m "e"));
        rule_ctx (Upat.op Op.Wmma ~name:"u") (fun ctx m ->
            expand_wmma ctx (m "u"));
      ])
  ++ lift Shape.mop_cleanup

(* Broadcasting and devectorizing *)

let expand_broadcast x =
  let shapes = List.filter_map shape_opt (src x) in
  let shapeless = List.compare_lengths shapes (src x) <> 0 in
  if shapeless || Helpers.all_same equal_shape shapes then None
  else
    let s = broadcast_shape shapes in
    Some (replace x ~src:(List.map (fun u -> expand u s) (src x)))

let broadcast_and_devec_wmma b =
  let shapes = List.map (fun u -> without_last (shape u)) (src b) in
  if List.for_all List.is_empty shapes then None
  else
    let s = broadcast_shape shapes in
    let expanded =
      List.map (fun u -> expand u (s @ [ last (shape u) ])) (src b)
    in
    let lane idx =
      replace b ~src:(List.map (fun x -> Lanes.at x idx) expanded)
    in
    let lanes = Lanes.positions (Lanes.sizes (without_last (shape b))) in
    Some (reshape (stack (List.map lane lanes)) (shape b))

let pm_expand_broadcast =
  pm (fun () ->
      [
        rule
          (Upat.v
             ~op:
               (Op.Set.union Op.Set.binary
                  (Op.Set.union Op.Set.ternary (ops [ Op.Store ])))
             ~name:"x" ())
          (fun m -> expand_broadcast (m "x"));
        rule (Upat.op Op.Wmma ~name:"b") (fun m ->
            broadcast_and_devec_wmma (m "b"));
      ])

(* The lanes of [x] in the flat order of its shape, each the element of the node
   that [x] views through reshapes, which keep that order, expansions, which
   repeat the lanes, and permutations. *)
let rec index_lanes x =
  if max_numel x = 0 then []
  else
    match op x with
    | Op.Reshape when all_known (shape (nth x 0)) -> index_lanes (nth x 0)
    | Op.Expand ->
        let front = match marg x with Expand s -> s | _ -> assert false in
        let lanes = index_lanes (nth x 0) in
        List.concat
          (List.init (Helpers.prod (Lanes.sizes front)) (fun _ -> lanes))
    | Op.Permute ->
        Lanes.permuted
          (index_lanes (nth x 0))
          (max_shape (nth x 0))
          (permute_arg x)
    | _ when shape x = [] -> [ x ]
    | _ -> List.map (Lanes.at x) (Lanes.positions (Lanes.sizes (shape x)))

(* An operation of several lanes computes each lane apart, but for what the
   renderer computes on vectors. *)
let do_devectorize vectors b =
  let s = shape b in
  if s = [] || not (List.for_all (fun x -> equal_shape (shape x) s) (src b))
  then None
  else
    match Vectors.operation vectors b with
    | Some _ as whole -> whole
    | None ->
        let lanes =
          List.map
            (fun src -> replace b ~src)
            (transposed (List.map index_lanes (src b)))
        in
        Some (if is Op.Store b then group lanes else reshape (stack lanes) s)

(* A tensor core reads each operand as the stack of its lanes. A bitcast that
   changes the lane count stays whole: no lane of it is a lane of its source, so
   its stack of lanes is only itself again. *)
let do_stack_wmma u =
  let whole x = is Op.Stack x || Lanes.is_shape_changing_bitcast x in
  if List.for_all (fun x -> whole x || is Op.Wmma x) (src u) then None
  else begin
    assert (ndim u = 1);
    let unpack b =
      if whole b then b
      else stack (List.map (fun i -> Lanes.at b [ i ]) (upto (max_numel b)))
    in
    Some (replace u ~src:(List.map unpack (src u)))
  end

(* The lane of the vector [a] at the index [i], and 0 where [i] is masked. A
   STACK's is selected from its lanes, since renderers extract a vector's lane
   at any index and a STACK's at a constant alone. Places are valid lane by
   lane. Storage keeps its index. *)
let selected_lane a i =
  let at = get_idx i in
  let lane x =
    if is_invalid (base x) then base x
    else if shape x = [] then x
    else index x [ i ]
  in
  if shape i <> [] || ndim a <> 1 then None
  else if is Op.Where a && is_invalid (base (nth a 2)) then
    Some (replace a ~src:(List.map lane (src a)))
  else if is Op.Stack a then
    Some (Indexing.gated [ i ] (Indexing.stack_select at (src a)))
  else if in_storage a || at == i then None
  else Some (Indexing.gated [ i ] (index a [ at ]))

(* Its context is what the renderer computes on vectors, and the movement rules'
   memo. *)
let devectorizer2 =
  Prepare.pm_mops_in snd
  ++ pm (fun () ->
      [
        (* unpack broadcasting *)
        rule_ctx
          (Upat.v
             ~op:(Op.Set.union Op.Set.elementwise (ops [ Op.Load; Op.Store ]))
             ~name:"b" ())
          (fun (vectors, _) m -> do_devectorize vectors (m "b"));
        (* an access reads or writes each lane at an address of its own *)
        rule_ctx
          (Upat.op Op.Index
             ~src:
               [
                 Upat.v
                   ~op:(Op.Set.union Op.Set.defines (ops [ Op.After ]))
                   ~name:"b" ();
                 Upat.var "i";
               ])
          (fun (vectors, _) m ->
            let b = m "b" in
            if Op.Set.mem (op (Simplify.unpinned b)) Op.Set.defines then
              Vectors.index vectors b (m "i")
            else None);
        (* INDEX without src is nothing *)
        rule (Upat.op Op.Index ~src:[ Upat.var "x" ]) (fun m -> Some (m "x"));
        (* unpack WMMA *)
        rule (Upat.op Op.Wmma ~name:"u") (fun m -> do_stack_wmma (m "u"));
        (* reshape of a single element shaped value to scalar is an index *)
        rule (Upat.op Op.Reshape ~name:"x") (fun m ->
            let x = m "x" in
            match (marg x, shape (nth x 0)) with
            | Reshape [], [ Int 1 ] -> Some (Lanes.at (nth x 0) [ 0 ])
            | _ -> None);
        rule
          (Upat.op Op.Index ~src:[ Upat.var "a"; Upat.var "i" ])
          (fun m -> selected_lane (m "a") (m "i"));
      ])

(* The access [x] of boolean storage through bytes. A boolean is a byte that is
   not 0, and its storage can hold any byte: it is stored as a uint8 cast from
   it, and loaded as a uint8 cast to it. *)
let byte_access x =
  let at = Renderer.with_storage (nth x 0) Dtype.Uint8 in
  let src =
    match srcs x with
    | [] -> [ at ]
    | v :: rest -> at :: cast v Dtype.Uint8 :: rest
  in
  let x' = replace x ~src in
  if is Op.Store x then x' else cast x' Dtype.Bool

(* The accesses are restated while they are vectors, so that a renderer that
   computes on vectors converts a vector. A load of a view is the view of a
   load, so that a byte that fills several lanes is converted once. *)
let pm_byte_access =
  let views = ops [ Op.Reshape; Op.Expand; Op.Permute ] in
  pm (fun () ->
      [
        rule
          (Upat.op Op.Load
             ~src:[ Upat.v ~op:views ~dtype:[ Dtype.Bool ] ~name:"at" () ])
          (fun m ->
            let at = m "at" in
            Some (with_first at (load (nth at 0) [])));
        rule
          (Upat.v
             ~op:(ops [ Op.Load; Op.Store ])
             ~src:[ Upat.var ~dtype:[ Dtype.Bool ] "at" ]
             ~allow_any_len:true ~name:"x" ())
          (fun m -> Some (byte_access (m "x")));
      ])

(* Once no access goes through boolean storage, what is left of it, a define or
   a view that is a call's argument, is restated as bytes. *)
let pm_bool_storage =
  pm (fun () ->
      [
        rule
          (Upat.v
             ~op:(Op.Set.union Op.Set.defines (ops [ Op.Bitcast ]))
             ~dtype:[ Dtype.Bool ] ~name:"x" ())
          (fun m ->
            let x = m "x" in
            if in_storage x then Some (Renderer.with_storage x Dtype.Uint8)
            else None);
      ])

(* Reductions *)

let fix_group_for_reduce x =
  let threads = Axis_type.[ Warp; Local ] in
  let thread u = is Op.Range u && List.mem (axis_type u) threads in
  match List.partition thread (srcs x) with
  | [], _ -> None
  | reduce_gfr, reduce_r ->
      (* do only the non grouped reduces early *)
      let ret = replace x ~src:(nth x 0 :: reduce_r) in
      let reduce_loop =
        List.map
          (fun r ->
            match axis_id r with
            | a :: rest ->
                replace r
                  ~arg:(Range { axis_type = Weak; axis_id = (a + 100) :: rest })
            | [] -> assert false)
          reduce_gfr
      in
      let opts = { device = None; addrspace = Dtype.Local; keep = Removable } in
      let buf = index (stage ~opts ret reduce_gfr) reduce_loop in
      (* do the final reduce (if/barrier are added in gpudims step) *)
      (* NOTE: we remove all horizontal reduces here, they remain in the first reduce *)
      Some (reduce buf (fst (reduce_arg x)) reduce_loop)

(* The ends that run as one loop ({!Own_ranges.loops}) merge. *)
let merge_reduce_ends sink =
  let merge us =
    match List.filter (is Op.End) us with
    | [] | [ _ ] -> []
    | e :: _ as ends ->
        let merged = end_ (group (List.map (fun e -> nth e 0) ends)) (srcs e) in
        List.map (fun e -> (e, merged)) ends
  in
  match List.concat_map merge (Own_ranges.loops sink) with
  | [] -> None
  | subs -> Some (substitute ~calls:Skip ~pass:Fixed_point sink subs)

(* The type of storage of weak integers in [(lo, hi)], and the bounds it states:
   its reads keep them, and so does what is computed from its reads. *)
let held (lo, hi) =
  let dt = Dtype.commit_int (Dtype.Value.to_z lo) (Dtype.Value.to_z hi) in
  (dt, if exact dt [ lo; hi ] then Some (lo, hi) else None)

(* [r] at the type of its accumulator, and what that states. *)
let accumulated r =
  if not (Dtype.equal (dtype r) Dtype.Weak_int) then (r, None)
  else
    let op, num_axes = reduce_arg r and x = nth r 0 in
    let lanes = Helpers.prod (List.take num_axes (max_shape x)) in
    let dt, stated = held (running_bounds ~lanes r) in
    let from_least (_, hi) = (Dtype.min dt, hi) in
    let stated = if op = Op.Max then Option.map from_least stated else stated in
    (replace r ~src:(cast x dt :: srcs r), stated)

(* A reduction is read from an accumulator, which each trip of the loops around
   it sets to the operation's identity. *)
let lower_reduce (slots, ren) weak =
  let r, vmin_vmax = accumulated weak in
  let op, _ = reduce_arg r and rngs = srcs r in
  let is_around u = not (List.memq u rngs) in
  let around = List.filter is_around (Nodes.to_list (ranges (nth r 0))) in
  let acc = alloc_like ~slot:(slots ()) ~addrspace:Dtype.Reg ?vmin_vmax r in
  let init = store (after acc around) (const (identity_element op (dtype r))) in
  let running = after acc (init :: rngs) in
  let combined = store running (Unrolled.reduce ~into:running ren r) in
  Some (cast (load (after acc [ end_ combined rngs ]) []) (dtype weak))

(* What leaves a loop for each reduction that is left. The reductions of lanes
   alone are lowered: only what they become tells which ranges a reader of some
   of their values reads, those of the lanes behind these. *)
let pm_reduce_lanes =
  let closes_none r = srcs r = [] in
  pm (fun () ->
      [
        (* fix group for reduce *)
        rule (Upat.op Op.Reduce ~name:"x") (fun m ->
            fix_group_for_reduce (m "x"));
        rule_ctx (Upat.op Op.Reduce ~name:"r") (fun ren m ->
            Unrolled.widest ren (m "r"));
        rule_ctx (Upat.op Op.Reduce ~name:"r") (fun ren m ->
            let r = m "r" in
            if closes_none r then Some (Unrolled.reduce ren r) else None);
      ])

(* A reduction of lanes that combines the values of one by its own operation, as
   {!Chains.nest} writes an order, is lowered before the one it reads: it takes
   lanes of that value, and computes none of them again. Any other comes after,
   as a sum that fuses the product it reads ({!Mulacc}). *)
let pm_reduce_nests =
  let nests r =
    let op r = fst (reduce_arg r) in
    let reads x = Op.equal (op x) (op r) in
    srcs r = [] && Option.fold ~none:false ~some:reads (Chains.under (nth r 0))
  in
  pm (fun () ->
      [
        rule_ctx (Upat.op Op.Reduce ~name:"r") (fun ren m ->
            let r = m "r" in
            if nests r then Pattern_matcher.rewrite pm_reduce_lanes ren r
            else None);
      ])

let pm_reduce_local =
  pm (fun () ->
      [
        (* remove reduces *)
        rule_ctx (Upat.op Op.Reduce ~name:"r") (fun ctx m ->
            lower_reduce ctx (m "r"));
        rule (Upat.op Op.Sink ~name:"sink") (fun m ->
            merge_reduce_ends (m "sink"));
      ])
  ++ lift Symbolic.pm_clean_up_group_sink

(* Loads and local buffers *)

let maybe_load u = if in_storage u then load u [] else u

let pm_add_loads =
  pm (fun () ->
      [
        rule
          (Upat.v
             ~op:(Op.Set.union Op.Set.elementwise (ops [ Op.Wmma; Op.Stack ]))
             ~name:"x" ())
          (fun m ->
            let x = m "x" in
            if Lanes.is_shape_changing_bitcast x then None
            else Some (replace x ~src:(List.map maybe_load (src x))));
        rule (Upat.op Op.Store ~name:"x") (fun m ->
            match src (m "x") with
            | p :: x :: rest ->
                Some (replace (m "x") ~src:(p :: maybe_load x :: rest))
            | _ -> None);
        rule (Upat.op Op.Index ~name:"x") (fun m ->
            let x = m "x" in
            Some (replace x ~src:(nth x 0 :: List.map maybe_load (srcs x))));
      ])

(* A bitcast of memory that changes the shape reinterprets the pointer; of a
   value, it is expanded here, since a hand-written kernel reaches codegen
   without the scheduler's expansion. *)
let pm_expand_value_bitcast =
  pm (fun () ->
      [
        rule (Upat.op Op.Bitcast ~name:"bc") (fun m ->
            let bc = m "bc" in
            if in_storage bc then None else Prepare.expand_bitcast bc);
      ])

(* A local buffer is shared by the threads of a group: each of the hardware
   indices it is computed under, which its own indices leave out, gives it a
   dimension of its own. *)
let add_local_buffer slots x =
  let addrspace =
    match arg x with Stage o -> o.addrspace | _ -> assert false
  in
  let locals =
    if addrspace <> Dtype.Local then []
    else
      List.filter
        (fun u -> List.mem (axis_type u) Axis_type.[ Warp; Local ])
        (Nodes.to_list (ranges x))
  in
  let extent u = Int (Dtype.Value.to_int (vmax u) + 1) in
  let dt, vmin_vmax =
    if Dtype.equal (dtype x) Dtype.Weak_int then held (vmin x, vmax x)
    else (commit_dtype x, None)
  in
  let buf =
    alloc ~slot:(slots ()) ~addrspace ?vmin_vmax
      (List.map extent locals @ List.map (fun n -> Int n) (max_shape x))
      dt
  in
  let stored =
    end_ (store (index buf (locals @ srcs x)) (nth x 0)) (ended_ranges x)
  in
  Some (cast (index (after buf [ stored ]) locals) (dtype x))

let pm_add_local_buffers =
  pm (fun () ->
      [
        rule_ctx (Upat.op Op.Stage ~name:"x") (fun slots m ->
            add_local_buffer slots (m "x"));
        (* storage allocated and storage of a buffer are lowered alike *)
        rule_ctx (Upat.op Op.Alloc ~name:"x") (fun slots m ->
            let x = m "x" in
            let arg = Param { (param_arg_of x) with slot = slots () } in
            Some (replace x ~op:Op.Buffer ~arg));
      ])
  ++ lift Prepare.pm_mops

(* A target leaves an integer division by 0 undefined, and both arms of a
   selection are computed: [u] divides by 1 where its divisor is 0, and its
   value there, a quotient of 0 or a remainder of its dividend, is selected. The
   constants have the operation's lanes: a selection that folds to one takes the
   place of a vector, whose lanes are read. *)
let guard_zero_divisor u =
  let lanes like n = vconst_like like (`Int (Bigint.of_int n)) in
  let a = nth u 0 and b = nth u 1 in
  let lo, hi = operand_bounds u b and zero = Dtype.Value.of_int 0 in
  if not Dtype.Value.(lo <= zero && zero <= hi) then None
  else
    let is_zero = eq b (lanes b 0) in
    let divisor = where is_zero (lanes b 1) b in
    let at_zero =
      if List.mem (op u) Op.[ Mod; Truncmod ] then a else lanes u 0
    in
    Some (where is_zero at_zero (replace u ~src:[ a; divisor ]))

(* The operands an operation needs before it is decomposed. *)
let pm_prepare_alu =
  pm (fun () ->
      [
        rule
          (Upat.v
             ~op:(ops [ Op.Div; Op.Mod; Op.Truncdiv; Op.Truncmod ])
             ~name:"u" ())
          (fun m -> guard_zero_divisor (m "u"));
        (* a float operation needs a float operand: the decompositions of a
           sine, a logarithm and an exponential into polynomials assert one *)
        rule
          (Upat.v
             ~op:(ops [ Op.Sin; Op.Log2; Op.Exp2; Op.Sqrt; Op.Recip ])
             ~src:[ Upat.var "x" ]
             ~name:"u" ())
          (fun m ->
            let u = m "u" and x = m "x" in
            if Dtype.equal (dtype x) (dtype u) then None
            else Some (replace u ~src:[ cast x (dtype u) ]));
      ])

(* Barriers *)

let is_local access x = is access x && addrspace (nth x 0) = Some Dtype.Local

(* The shared buffers [x] accesses through [access], a load or a store: its own,
   or a call's shared arguments where its body, or a body that body calls, makes
   such an access. A call's body is lowered alone, so its barriers order only
   its own accesses: to order those it makes through its shared arguments
   against its caller's, the caller counts the call as an access of each of
   them. *)
let local_buffers access x =
  if is_local access x then [ buf_uop x ]
  else if
    is Op.Call x
    && List.exists (is_local access) (toposort ~calls:Enter (Ops.body x))
  then
    src_without_body x
    |> List.filter (fun a -> addrspace a = Some Dtype.Local)
    |> List.map buf_uop
  else []

(* Loads from a shared buffer that depend, through an AFTER, on stores to shared
   memory need a workgroup barrier. One that lists ranges alone keeps an access
   in their loops, whatever store their bounds were loaded after. *)
let add_raw_barrier after =
  let follows_ranges = List.for_all (is Op.Range) (srcs after) in
  if follows_ranges || addrspace after <> Some Dtype.Local then None
  else
    (* one toposort over all the deps *)
    let deps =
      toposort ~calls:Skip
        ~gate:(fun x -> not (is Op.Barrier x))
        (sink (srcs after))
    in
    if List.for_all (fun x -> local_buffers Op.Store x = []) deps then None
    else Some (Ops.after (nth after 0) [ barrier (srcs after) ])

(* A shared buffer stored and loaded in the same loop needs a barrier at the end
   of the loop's body, after the loads of the condition that repeats it: a
   thread that goes on would store over what another has yet to read. *)
let add_war_barrier end_ =
  let repeats r =
    Axis_type.is_serial (axis_type r) && Dtype.Value.(vmax r > of_int 0)
  in
  let rngs = List.filter repeats (ended_ranges end_) and body = nth end_ 0 in
  if rngs = [] then None
  else
    let slice u = backward_slice_with_self ~calls:Skip u in
    let in_body = slice body in
    let condition =
      if is Op.Backedge end_ then
        Nodes.to_list (slice (nth end_ 2))
        |> List.filter (fun x -> not (Nodes.mem x in_body))
      else []
    in
    let sl = Nodes.to_list in_body in
    (* only stores that are inside this loop body (not in the backward slice
       through AFTER chains from other loops) *)
    let inside x = List.exists (fun r -> Nodes.mem r (ranges x)) rngs in
    let stored =
      List.concat_map
        (fun x -> if inside x then local_buffers Op.Store x else [])
        (sl @ condition)
    in
    let reads_back x =
      List.exists (fun b -> List.memq b stored) (local_buffers Op.Load x)
    in
    let late = List.filter reads_back condition in
    let ends_after u = Some (replace end_ ~src:(barrier u :: srcs end_)) in
    match (is Op.Barrier body, late) with
    | true, [] -> None
    | true, _ -> ends_after (src body @ late)
    | false, [] when not (List.exists reads_back sl) -> None
    | false, _ -> ends_after (body :: late)

let pm_implicit_barriers =
  pm (fun () ->
      [
        rule (Upat.op Op.After ~name:"after") (fun m ->
            add_raw_barrier (m "after"));
        rule
          (Upat.v ~op:(ops [ Op.End; Op.Backedge ]) ~name:"end" ())
          (fun m -> add_war_barrier (m "end"));
      ])

(* Lowering *)

(* Passes over a kernel, outside the bodies it calls. *)
let rewrite ctx m sink =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx sink (After_sources m)

let rewrite_once ctx m sink =
  graph_rewrite ~calls:Skip ~pass:Once ~ctx sink (After_sources m)

let rewrite_around ctx ~before ~after sink =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx sink
    (Around_sources { before; after })

let rewrite_down ctx m sink =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx sink (Before_sources m)

let concat = Pattern_matcher.concat

let kernel_info u =
  match arg u with
  | Kernel k -> k
  | _ -> invalid_arg "a kernel's sink needs kernel information"

type samples = { args : (int * int) list; vars : (string * int) list }

type search =
  samples:samples -> int -> Postrange.Scheduler.t -> Postrange.Scheduler.t

let apply_opts ?beam ?samples sink ren =
  let k = kernel_info sink in
  let missing what _ =
    invalid_argf
      "kernel %s asks for a beam search of width %d, and no %s is given" k.name
      k.beam what
  in
  (* A search times its candidates on storage of unspecified contents: a loop
     whose trips memory holds would be timed on other trips than it runs. *)
  let beam =
    if k.beam < 1 || Uniform_gates.by_memory sink then None
    else
      match (beam, samples) with
      | None, _ -> Some (missing "search")
      | Some _, None -> Some (missing "sample")
      | Some beam, Some samples -> Some (beam ~samples k.beam)
  in
  Postrange.apply_opts ?beam ~hand_coded:Heuristic.hand_coded_optimizations sink
    ren

let verify spec sink =
  if setting Setting.spec <> 0 then (
    try Spec.type_verify ~calls:Skip spec sink
    with Invalid_argument _ as e when setting Setting.dbgtv <> "" ->
      print_endline (Uir.render sink);
      raise e)

(* [sink]'s loops simplified for the optimisations. *)
let simplified sink =
  let rows =
    match arg sink with
    | Kernel { row = true; _ } -> Simplify.pm_split_row_ranges
    | _ -> pm (fun () -> [])
  in
  sink
  (* collapse loads reduce (indexing by a tensor) *)
  |> rewrite () Simplify.pm_load_collapse
  |> rewrite (Tbl.create 8) (rows ++ Simplify.pm_split_ranges)
  (* [pm_simplify_ranges] reads a store's guards off its index, where these laws
     put them, and merges ranges only where the quotient and remainder fold.
     They run once ranges are split: [(2 o + i) * 64] distributes only then, and
     beside the split [r // 23 * 23 + r % 23] would split [r] for its remainder
     before the sum folds to [r] *)
  |> rewrite () Symbolic.sym
  |> rewrite (Tbl.create 8) Simplify.pm_simplify_ranges

(* [ast] with its movements and value bitcasts lowered, its effects pinned: they
   keep their ranges until the expander. *)
let preprocessed ast =
  if setting Setting.debug >= 5 then print_endline (Uir.render ast);
  verify Spec.tensor ast;
  rewrite_down () (Prepare.pm_mops ++ pm_expand_value_bitcast) ast
  |> Simplify.pin_effects

let prepared ast = simplified (preprocessed ast)

(* [ast] lowered up to its reductions, each float sum in blocks. *)
let blocked_sums ?(optimize = true) ?beam ?samples ast ren =
  let sink = preprocessed ast in
  (* A kernel whose optimisations are applied, as a search's candidate, is
     lowered from here as the kernel they were chosen for: its program is the
     one the search times. *)
  let sink =
    if not optimize then sink
    else
      let sink =
        match arg ast with
        | Kernel { optimized = true; _ } -> sink
        | _ ->
            (* do postrange optimization, BEAM or hand_coded_optimizations *)
            apply_opts ?beam ?samples (simplified sink) ren
      in
      Stage.panels ren (Stage.operands ren sink)
  in
  Stage.check_frame ren sink;
  let sink = Uniform_gates.lift (Simplify.optimized sink) in
  let sink = Store_lanes.take ren sink in
  let sink = rewrite (build_range_map ren sink) expander sink in
  Chains.nest ren sink

let unblocked = Chains.unblocked

(* A float32's power of two from the processor's estimate, if it has one. *)
let pm_exp2 =
  let of_estimate (ren : Renderer.t) m =
    let exp2 = Option.bind ren.seeds (fun seeds -> seeds.exp2) in
    Option.map (fun exp2 -> Transcendental.exp2_from exp2 (m "d")) exp2
  in
  let d = Upat.var "d" in
  pm (fun () ->
      [
        Pattern_matcher.rule_ctx
          (Upat.op ~dtype:[ Dtype.Float32 ] ~src:[ d ] Op.Exp2)
          of_estimate;
      ])

(* [sink]'s operations and types decomposed into those [ren] has, its last
   rewrites the renderer's own. *)
let decomposed (ren : Renderer.t) sink =
  let selects = Renderer.selects ren in
  let supported_ops = ren.operations in
  (* A target with seeds has these two from [Exact], and its integer quotients,
     which no decomposition asks for. *)
  let supported_ops =
    if Option.is_none ren.seeds then supported_ops
    else Op.Set.union supported_ops (ops [ Op.Fdiv; Op.Sqrt ])
  in
  (* floordiv+mod / dtype decomp (early) *)
  let early =
    Shape.symbolic_simple ++ Decomp_op.simplifying_patterns supported_ops
  in
  (* A compiler divides by a constant its own way, and a renderer without one
     would issue a division. *)
  let late =
    concat
      [
        lift early;
        Decomp_op.late_patterns ~fast_idiv:selects supported_ops;
        pm_exp2;
        lift (Transcendental.patterns supported_ops);
      ]
  in
  let folds = if selects then [ lift Decomp_op.uncompiled_patterns ] else [] in
  sink |> rewrite () early |> rewrite ren late
  (* the transcendental decompositions can make types the target lacks, as the
     uint64 of Payne-Hanek's reduction *)
  |> rewrite ren (Decomp_dtype.pm_dtype_decomps ++ lift Uop_weak.pm_commit_weak)
  |> Option.fold ~none:Fun.id ~some:Exact.lower ren.seeds
  (* an access takes the gate of its index: no target computes [Invalid] *)
  |> rewrite () Gater.pm_move_gates_from_index
  (* final rules for the renderer. [late]'s laws fold the comparisons of
     constants that [folds] makes, whose weak type fits no register. Beside
     [Symbolic.sym] they loop on some kernels *)
  |> rewrite ren
       (concat
          ([ lift Uop_weak.pm_commit_weak; late ]
          @ folds
          @ [
              lift ren.extra_matcher;
              lift Vectors.pm_constants;
              lift Linearizer.pm_split_ends;
              (* a store's gate may have folded since the lanes merged *)
              lift Symbolic.pm_clean_up_group_sink;
            ]))
  |> if selects then rewrite_down () Decomp_op.pm_select_max else Fun.id

(* [sink]'s values and accesses in the operations and types that [ren] has, each
   lane by itself or in the vectors [ren] computes on. *)
let computed (ren : Renderer.t) sink =
  let sink =
    sink
    |> rewrite ()
         (concat
            [
              (* these write a cast to a boolean as comparisons with constants,
                 which are broadcast here or not at all *)
              Shape.symbolic_simple;
              pm_expand_broadcast;
              pm_add_loads;
              pm_byte_access;
            ])
    |> rewrite
         (Vectors.v ren, Indexing.memo ())
         (concat
            [
              lift Shape.symbolic_simple;
              devectorizer2;
              lift Coalesce.indexing_simplify;
            ])
    (* accesses merge where their indices are one node plus constants, a form
       that these laws give them *)
    |> rewrite ()
         (concat
            [
              Symbolic.sym;
              Shape.pm_multiples;
              Coalesce.pm_drop_outside;
              pm_bool_storage;
            ])
  in
  verify Spec.accesses sink;
  (* do memory coalescing (late) *)
  let sink =
    Coalesce.memory_coalescing sink ren
    (* a stored constant takes the type of its storage, before the next rewrite
       gives what is still weak a type that its storage may not have.
       [Symbolic.sym] leaves an index that loads as it is under its gate: here
       the gate it simplified folds the index, while this is weak *)
    |> rewrite ()
         (concat
            [
              Symbolic.sym; Coalesce.indexing_simplify; Uop_weak.pm_commit_weak;
            ])
    (* the boundary: required compute dtypes settle here; derivable const edges
       may stay bare. An index computes in 64 bits where its bounds need them,
       and [indexing_simplify] drops those that its gate shows it does not.
       [Shape.symbolic_simple] cannot run beside them: it moves a cast into a
       gated index, [pm_lower_weak] takes it out, and the two never end *)
    |> rewrite () (Uop_weak.pm_lower_weak ++ Coalesce.indexing_simplify)
    (* final symbolic before decomp *)
    |> rewrite () Shape.symbolic
    (* after the last full symbolic, whose fold of nested selections would strip
       a divisor's guard, and before the decompositions, whose correction of a
       quotient must see the guarded divisor. Once: a guarded divisor's bounds
       still span 0 *)
    |> rewrite_once () pm_prepare_alu
    |> rewrite ren Mulacc.pm_round_once
  in
  (* a compiler makes these vectors itself, and a renderer's own rewrites cut
     them to its registers *)
  let sink = if Renderer.fills_vectors ren then Vectors.masks sink else sink in
  let sink = decomposed ren sink in
  let sink = if ren.vector_lanes > 1 then Vectors.transposes sink else sink in
  (* commit every const still bare so no renderer reads one *)
  rewrite_once () Uop_weak.pm_cast_const sink

(* [sink] with its branches ({!Branches.split}). A side taken of a selection
   leaves constants to compute with, which a compiler folds. What folds in every
   lane at once is a scalar in each, which its readers then read as one. The
   lanes of transposes stay as they were made because [pm_cast_const] has cast
   the constants that number them, and a fold takes a lane by a bare one: this
   comes after it. *)
let branched sink =
  let split = Branches.split sink in
  if split == sink then sink
  else
    rewrite () (Shape.symbolic_simple ++ Vectors.pm_constants) split
    |> rewrite_once () Uop_weak.pm_cast_const

(* The kernel [ast] as its builder gave it: each loop has an identity of its own
   and something closes it, and two over one range that runs in order have an
   order where one loads what the other stores. An axis of lanes is no loop: a
   tensor core folds one that it names in its argument alone. *)
let check_loops ast =
  Option.iter
    (reject ast "%s: give each loop a number of its own")
    (Own_ranges.clash ast);
  Option.iter
    (reject ast
       "%s: store after the loop that loads (Ops.after), and where each loads \
        what the other stores, load a copy")
    (Own_ranges.unordered ast);
  let is_loop r = axis_type r <> Axis_type.Upcast in
  match List.find_opt is_loop (Nodes.to_list (ranges ast)) with
  | None -> ()
  | Some r -> reject ast "nothing closes the loop %s: end it" (range_str r)

let lowerings_made = Atomic.make 0
let lowerings () = Atomic.get lowerings_made

let full_rewrite_to_sink ?(optimize = true) ?beam ?samples ast ren =
  Atomic.incr lowerings_made;
  check_loops ast;
  let sink = blocked_sums ~optimize ?beam ?samples ast ren in
  let next = ref (free_slot Op.[ Buffer; Alloc ] (toposort ~calls:Skip sink)) in
  let slots () =
    let slot = !next in
    incr next;
    slot
  in
  let sink =
    sink
    |> rewrite_around ren ~before:pm_reduce_nests
         ~after:(lift Shape.mop_cleanup ++ pm_reduce_lanes)
    |> Own_ranges.give
    |> rewrite (slots, ren) (lift Shape.mop_cleanup ++ pm_reduce_local)
    |> Trips.run_together ren
    |> rewrite slots pm_add_local_buffers
    (* group GPU dimensions early so their index arithmetic goes through normal
       lowering *)
    |> rewrite_once ren Gpudims.pm_group_gpudims
  in
  (* optimizations are done, now we lower to actual code *)
  let sink = Simplify.pinned (computed ren) sink in
  let sink =
    if optimize && ren.target.device = "CPU" then Blocks.split sink else sink
  in
  (* add implicit barriers (stores/loads through shared memory ordered by AFTER
     or across loop iterations need workgroup barriers) *)
  let sink = rewrite () pm_implicit_barriers sink in
  (* every barrier exists and every range keeps its role: a barrier or a matrix
     multiply-accumulate in a loop whose trips differ between threads hangs the
     workgroup or reads memory not yet written *)
  Uniform.check sink;
  (* after the loops that blocks and barriers depend on are known, and before
     they are chained, which puts the branches in their order. A compiler does
     not move a loop under the condition of the several stores that read it *)
  let sink =
    if Branches.splits sink then Simplify.pinned branched sink else sink
  in
  Option.iter (refuse sink "%s") (Own_ranges.check sink);
  (* hardware ranges are no longer loops; preserve their already lowered
     bounds *)
  let sink = rewrite () Gpudims.pm_range_to_special sink in
  (* from here on only dependences order the accesses, and the loops are not yet
     chained: a chain would hide a load that lost its write *)
  if setting Setting.spec <> 0 then Order.check sink;
  let sink = Order.loads_first sink |> Linearizer.add_control_flow in
  (* put the variables in slots, past every slot a PARAM takes: the slots can
     skip some, and a split's bounds take the first two past the others *)
  let num_params = free_slot [ Op.Param ] (toposort ~calls:Skip sink) in
  let sink =
    rewrite_once
      (num_params, name_bounds sink, Hashtbl.create 8)
      pm_number_params sink
  in
  verify Spec.program sink;
  sink

(* Linearizing *)

(* inject IF/ENDIF. only needed if device doesn't support gated stores *)
let pm_linearize_cleanups =
  Pattern_matcher.fold (fun () ->
      [
        (* if statements are not allowed in graph *)
        rule
          (Upat.v ~op:(ops [ Op.If; Op.Endif ]) ())
          (fun _ -> invalid_arg "if not allowed in graph");
        (* gated STORE becomes IF-STORE-ENDIF, and so does a branch.
           Instructions have no gated store left, and their branches jump: they
           become IF-ENDIF after this *)
        rule
          (Upat.op Op.Store ~name:"u"
             ~src:
               [
                 Upat.or_casted (Upat.v ~op:(ops [ Op.Index; Op.Shrink ]) ());
                 Upat.wild;
                 Upat.var ~dtype:[ Dtype.Bool ] "gate";
               ])
          (fun m ->
            let u = m "u" in
            let st = replace u ~src:[ nth u 0; nth u 1 ] in
            let mif = v Op.If ~src:[ m "gate"; nth u 0 ] in
            Some (st, [ mif; st; v Op.Endif ~src:[ mif ] ]));
        (* a branch counts no trips: what reads its count reads zero, a constant
           that the list may hold already *)
        rule (Upat.op Op.Range ~name:"r") (fun m ->
            let start c =
              let zero = cconst (dtype (m "r")) (`Int Bigint.zero) in
              let branch = v Op.If ~src:[ c ] in
              let count = after zero [ branch ] in
              (count, [ nth zero 0; zero; branch; count ])
            in
            Option.map start (Isa.branch_condition (m "r")));
        rule
          (Upat.op Op.End
             ~src:
               [
                 Upat.wild;
                 Upat.op Op.After ~src:[ Upat.wild; Upat.op Op.If ~name:"if" ];
               ])
          (fun m ->
            let e = v Op.Endif ~src:[ m "if" ] in
            Some (e, [ e ]));
      ])

let line_rewrite lst m ctx =
  let replaced = Tbl.create 64 in
  let find x = Option.value (Tbl.find_opt replaced x) ~default:x in
  let rewrite u =
    let nu = replace u ~src:(List.map find (src u)) in
    let ret, lines =
      Option.value (Pattern_matcher.rewrite m ctx nu) ~default:(nu, [ nu ])
    in
    Tbl.replace replaced u ret;
    lines
  in
  List.concat_map rewrite lst

(* [lines] without the values that none of them reads. A call may write, whether
   or not its value is read. *)
let without_unread lines =
  let read = Tbl.create 256 in
  let is_value u = dtype u <> Dtype.Void && not (is Op.Call u) in
  let keep u lines =
    if is_value u && not (Tbl.mem read u) then lines
    else begin
      List.iter (fun s -> Tbl.replace read s ()) (src u);
      u :: lines
    end
  in
  List.fold_right keep lines []

(* An [If] reads the condition of a branch, not the number of trips made of it,
   and few kernels read the branch's count. *)
let linearize_cleanups lst =
  let is_branch u = Option.is_some (Isa.branch_condition u) in
  let lines = line_rewrite lst pm_linearize_cleanups () in
  if List.exists is_branch lst then without_unread lines else lines

let lines_of sink = linearize_cleanups (Linearizer.linearize sink)

(* Calls inside a kernel

   A call of a sink or of a program inside a kernel runs its body as code of the
   kernel's program: the body, its own calls lowered first, becomes the list of
   its lines, a sink's lowered alone and unoptimised, which the renderer writes
   as a function of the kernel's program. The function is named as its body,
   numbered where other bodies of the kernel take that name: [names] holds each
   name's bodies in the order the kernel meets them. A program already compiled
   to a binary has no instructions to inline, and is refused. *)

type lower_ctx = {
  ren : Renderer.t;
  launch : bool; (* whether the kernel is the one that runs a launch *)
  names : (string, t list) Hashtbl.t;
  rules : (lower_ctx, t) Pattern_matcher.t; (* [pm_lower_calls] *)
}

let numbered ctx name b =
  let bodies = Option.value (Hashtbl.find_opt ctx.names name) ~default:[] in
  let i =
    match List.find_index (( == ) b) bodies with
    | Some i -> i
    | None ->
        Hashtbl.replace ctx.names name (bodies @ [ b ]);
        List.length bodies
  in
  if i = 0 then name else Printf.sprintf "%s_%d" name i

let body_of_lines name lines = v Op.Linear ~src:lines ~arg:(String name)

(* [b] with the bodies it calls lowered. *)
let lower_calls ctx b = rewrite_once ctx ctx.rules b

let lower_call ctx call b =
  let linearized = is Op.Program b in
  if linearized && List.exists (is Op.Binary) (src b) then
    invalid_arg "a call inside a kernel of a compiled program";
  let k =
    match arg (if linearized then nth b 0 else b) with
    | Kernel k -> k
    | _ -> invalid_arg "a call inside a kernel needs a body with a name"
  in
  if linearized && ctx.ren.packed_args && k.kernel then
    invalid_arg
      "a call inside a kernel of a program linearized for a launch, whose \
       arguments are packed (kernel_info.kernel)";
  let name = numbered ctx (function_name k) b in
  let b = lower_calls ctx b in
  let lines =
    if linearized then src (nth b 1)
    else lines_of (full_rewrite_to_sink ~optimize:false b ctx.ren)
  in
  replace call ~src:(body_of_lines name lines :: src_without_body call)

let pm_lower_calls =
  let body = Upat.v ~op:(ops [ Op.Sink; Op.Program ]) ~name:"b" () in
  pm (fun () ->
      [
        rule_ctx
          (Upat.op Op.Call ~name:"call" ~allow_any_len:true ~src:[ body ])
          (fun ctx m ->
            (* A launch in instructions calls its members' programs as they are
               ({!pack_calls}). *)
            if ctx.launch && is Op.Program (m "b") then None
            else Some (lower_call ctx (m "call") (m "b")));
      ])

let lower_ctx ?(launch = false) ren =
  { ren; launch; names = Hashtbl.create 8; rules = pm_lower_calls }

(* Steps of a program *)

let pp_opts ppf = function
  | [ o ] -> Format.fprintf ppf "(%a,)" Opt.pp o
  | opts ->
      Format.fprintf ppf "(%a)"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.fprintf ppf ", ")
           Opt.pp)
        opts

(* [sink] with the estimates of its linear order, unless it has some. *)
let with_estimates sink =
  let k = kernel_info sink in
  if Option.is_some k.estimates then sink
  else
    let estimates = Blocks.estimates k (Linearizer.linearize sink) in
    replace sink ~arg:(Kernel { k with estimates = Some estimates })

(* A kernel that takes its arguments as bytes reads them from one parameter,
   [args], where each lies at its offset ({!Renderer.Tiny_elf.iter_sig}): a
   scalar is the value loaded there, and a buffer the address loaded there, read
   as the buffer ({!Op.Refparam}). Its estimates are taken before, while its
   loads read its buffers. Machine code is entered with the trips of a split
   loop to run as arguments of its own, the first and the end, both within the
   loop's count: they take the place of the two packed. *)
let pack_args ?split sink params =
  let args =
    Shape.param ~shape:[ Int (8 * List.length params) ] ~name:"args" 0 Uint8
  in
  let load (offset, dt) =
    let at = offset / Dtype.itemsize dt in
    let offset = cconst Int32 (`Int (Bigint.of_int at)) in
    Ops.load (index (bitcast args dt) [ offset ]) []
  in
  let entered p slot name =
    let bounds = (vmin p, vmax p) in
    let trip = Shape.param ~vmin_vmax:bounds ~addrspace:Alu ~name slot Int64 in
    cast trip (dtype p)
  in
  let trips p v =
    let slot = (param_arg_of p).slot in
    match split with
    | Some { lo; _ } when slot = lo -> entered p 1 "first"
    | Some { hi; _ } when slot = hi -> entered p 2 "end"
    | _ -> v
  in
  let read p v =
    if addrspace p = Some Dtype.Alu then (p, trips p v)
    else (p, Ops.v Op.Refparam ~src:[ nth p 0; v ] ~arg:(arg p))
  in
  let loads = List.map load (Renderer.Tiny_elf.layout params) in
  substitute ~calls:Skip ~pass:Fixed_point sink (List.map2 read params loads)

(* A program takes its arguments as bytes and its trips as arguments of its own
   ({!pack_args}). A call of one, in the loop [trips] that runs it once or not
   at all, writes the bytes in the frame, where every call of the kernel writes
   its own, one after the other. *)
let pack_call block call trips =
  let prg = body call and args = Array.of_list (src_without_body call) in
  let params = kernel_params prg and split = (kernel_info (nth prg 0)).split in
  let passed p =
    let x = args.((param_arg_of p).slot) in
    if is Op.Refparam x then nth x 1 else x
  in
  let at = after block trips in
  let write p (offset, dt) =
    let k = Bigint.of_int (offset / Dtype.itemsize dt) in
    let at = index (bitcast at dt) [ cconst Int32 (`Int k) ] in
    let slot = (param_arg_of p).slot in
    (* The trips are arguments of their own, and no program reads them here. *)
    match split with
    | Some s when slot = s.lo || slot = s.hi -> None
    | _ -> Some (store at (cast (passed p) dt))
  in
  let writes =
    List.map2 write params (Renderer.Tiny_elf.layout params)
    |> List.filter_map Fun.id
  in
  let bounds (s : split) =
    List.map (fun slot -> cast args.(slot) Dtype.Int64) [ s.lo; s.hi ]
  in
  let bounds = Option.fold split ~none:[] ~some:bounds in
  replace call ~src:(prg :: after at writes :: bounds)

let pm_pack_calls =
  let call =
    Upat.op Op.Call ~name:"call" ~allow_any_len:true
      ~src:[ Upat.v ~op:(ops [ Op.Program ]) () ]
  in
  pm (fun () ->
      [
        rule_ctx (Upat.op Op.End ~name:"e" ~allow_any_len:true ~src:[ call ])
          (fun block m ->
            let e = m "e" in
            Some (with_first e (pack_call block (m "call") (List.tl (src e)))));
      ])

let pack_calls sink =
  (* A program that reads nothing, as one whose stores all fold, still takes an
     address. *)
  let words u =
    if is Op.Call u && is Op.Program (body u) then
      Int.max 1 (List.length (kernel_params (body u)))
    else 0
  in
  let most u n = Int.max n (words u) in
  match List.fold_right most (toposort ~calls:Skip sink) 0 with
  | 0 -> sink
  | n ->
      let block = Shape.placeholder ~slot:0 ~addrspace:Private [ n ] Uint64 in
      rewrite_once block pm_pack_calls sink

(* An order or a part that stayed a line would keep, in the program, the
   instructions as they were before allocation. After it, a [Noop] stands for
   each copy and constant that left the list. *)
let allocate_registers ~threads (isa : Isa.t) lines =
  let ctx = Isa.linear_ctx lines in
  let lines = line_rewrite lines (Isa.before_allocation isa) ctx in
  let lines = List.filter Isa.is_line lines in
  let lines = Regalloc.allocate ~threads isa ctx lines in
  let lines = isa.insert_linearized ctx lines in
  let lines = List.filter Isa.is_line lines in
  line_rewrite lines (Isa.after_allocation isa) ctx

(* The most workgroups that the program [info] runs. *)
let workgroups (info : program_info) =
  Helpers.prod (to_max_shape info.global_size)

(* The threads of a workgroup of the program [info]. *)
let threads (info : program_info) =
  let on_axis = function
    | Int n -> n
    | Sym _ -> invalid_arg "a workgroup of symbolic threads"
  in
  Helpers.prod (List.map on_axis info.local_size)

let do_linearize (ren : Renderer.t) info sink =
  let k = kernel_info sink in
  if setting Setting.debug >= 3 && k.applied_opts <> [] then
    Format.printf "%-25s opts: %a@." (function_name k) pp_opts k.applied_opts;
  let lines = lines_of sink in
  let sink, lines =
    match ren.output with
    | Source _ -> (last lines, lines)
    | Instructions isa ->
        let threads = threads info and workgroups = workgroups info in
        let listed = Linearizer.order ~workgroups ~threads isa lines in
        let lines = allocate_registers ~threads isa listed in
        (* Allocated lines reach nothing of the kernel as it was selected, which
           the sink alone would keep with the program. *)
        (replace (last listed) ~src:[], lines)
  in
  v Op.Program ~src:[ sink; v Op.Linear ~src:lines ] ~arg:(Program info)

let with_stage prg stage = replace prg ~src:(src prg @ [ stage ])

let do_render (ren : Renderer.t) prg =
  let source = ren.render (src (nth prg 1)) in
  with_stage prg (v Op.Source ~arg:(String source))

let show_source prg =
  match arg (nth prg 2) with
  | String source when setting Setting.debug >= 4 -> print_endline source
  | _ -> ()

let with_binary prg lib = with_stage prg (v Op.Binary ~arg:(Bytes lib))

let with_compiled compiler prg lib =
  if setting Setting.debug >= 7 then Renderer.Compiler.disassemble compiler lib;
  with_binary prg lib

(* The rendered program [prg] with its binary: its instructions encoded, or its
   text compiled by [compile]. *)
let do_compile (ren : Renderer.t) compile prg =
  show_source prg;
  match ren.output with
  | Instructions isa -> with_binary prg (isa.asm prg (nth prg 1))
  | Source compiler ->
      with_compiled compiler prg (compile compiler (Compiled_text.v ren prg))

(* Linearized programs *)

type lowered = Lowered.t

let lowered = Lowered.create

let kernel_of ast =
  match (op ast, arg ast) with
  | Op.Sink, Kernel k -> k
  | _ -> invalid_arg "a program is made of a sink with kernel information"

(* The kernel [ast] lowered, the bodies it calls first, or the lowering
   [lowered] keeps of it, which is the one made where [optimize] is absent. *)
let lower_kernel ?beam ?samples ?optimize ?lowered ctx ast =
  let kept =
    match (optimize, lowered) with
    | None, Some l -> Lowered.take l ctx.ren ast
    | _ -> None
  in
  match kept with
  | Some low -> low
  | None ->
      let optimize =
        Option.value optimize ~default:(not (kernel_of ast).optimized)
      in
      full_rewrite_to_sink ~optimize ?beam ?samples (lower_calls ctx ast)
        ctx.ren

(* The samples of the launch's [samples] that its member's call [c] passes, by
   the member's slots: each of its scalar arguments is a parameter of the
   launch, and its variables are the launch's. *)
let member_samples c samples =
  let passed i a =
    match arg a with
    | Param { addrspace = Dtype.Alu; slot; _ } ->
        Option.map (fun x -> (i, x)) (List.assoc_opt slot samples.args)
    | _ -> None
  in
  let args = List.filter_mapi passed (src_without_body c) in
  { samples with args }

(* Whether a launch's members are programs that its kernel calls: in
   instructions. *)
let calls_programs = Renderer.selects

(* The kernel that runs the launch [ast], and what it takes
   ({!Launcher.program}). Members of one kernel are lowered once, each from the
   kernel its own program is made from, searched on the samples of its first
   call. *)
let launch_kernel ?beam ?samples ?lowered ~program ren ast =
  let ctx = lower_ctx ren and members = Tbl.create 8 in
  let member c =
    let ast = Program_key.kernel (Ops.body c)
    and nargs = List.length (src_without_body c) in
    match Tbl.find_opt members ast with
    | Some (n, m) when n = nargs -> m
    | _ ->
        let samples = Option.map (member_samples c) samples in
        let m =
          if calls_programs ren then
            Launcher.of_program ~nargs (program ?beam ?samples ?lowered ast ren)
          else
            let low = lower_kernel ?beam ?samples ?lowered ctx ast in
            let indexed = Launcher.indexed ~nargs low in
            let sink = Launcher.sink indexed in
            let name = numbered ctx "member" sink in
            let body = body_of_lines name (lines_of sink) in
            Launcher.member indexed body
        in
        Tbl.replace members ast (nargs, m);
        m
  in
  Launcher.program ren ast (List.map member (src ast))

let linearized ?beam ?samples ?optimize ?lowered ~program ast (ren : Renderer.t)
    =
  let launch = Shape.is_launch ast in
  let ast, taken =
    if launch then launch_kernel ?beam ?samples ?lowered ~program ren ast
    else (ast, None)
  in
  let low =
    lower_kernel ?beam ?samples ?optimize ?lowered
      (lower_ctx ~launch:(launch && calls_programs ren) ren)
      ast
  in
  let info = program_info_of_sink ~target:ren.target low in
  let low = with_estimates low in
  let low, info =
    let k = kernel_info low in
    match taken with
    | Some taken ->
        let { global_size; local_size; target; _ } = info in
        (low, { taken with global_size; local_size; target })
    | None when ren.packed_args && k.kernel ->
        let split = if Renderer.selects ren then k.split else None in
        (pack_calls (pack_args ?split low info.params), info)
    | None -> (low, info)
  in
  do_linearize ren info
    (match ren.output with
    | Instructions isa -> Isa.select isa low
    | Source _ -> low)

let compile prg ren =
  match List.map op (src prg) with
  | [ Op.Sink; Op.Linear ] when is Op.Program prg ->
      do_compile ren Renderer.Compiler.compile (do_render ren prg)
  | _ -> invalid_arg "compile needs a program linearize made"

(* Kept programs *)

let program_key = Program_key.v
let program_kernel = Program_key.kernel

let searched_width ast =
  let k = kernel_of ast in
  if not (Shape.is_launch ast) then k.beam
  else
    List.fold_left (fun w m -> max w (kernel_of (body m)).beam) k.beam (src ast)

(* A program is kept on disk up to its source, only while its compiler's
   binaries are, under a table that names the compiler: its binary is the
   compiler's entry for that source, so each binary is stored once. A kernel
   that asks for a beam search is not kept, since its program is what the search
   found. *)
let kept_on_disk ast (ren : Renderer.t) =
  searched_width ast = 0
  && Setting.value Setting.ccache
  && Option.is_some (Renderer.cachekey ren)

(* Raised by a making that only reads ([only_read]) and finds no program or no
   binary kept on disk. *)
exception Unkept

(* The program of [ast] up to its source, made or read back from disk.
   [only_read] raises [Unkept] where it would render. *)
let rendered_program ?beam ?samples ?lowered ~program ~only_read ast ren =
  let render () =
    if only_read then raise_notrace Unkept;
    do_render ren
      (linearized ?beam ?samples ?lowered ~program (Program_key.kernel ast) ren)
  in
  if not (kept_on_disk ast ren) then render ()
  else
    let key = Program_key.v ast ren in
    fst (Graph.cached ~table:"to_program" ~key render)

let programs_made = Atomic.make 0
let programs () = Atomic.get programs_made
let to_program_cache : (string, Ops.t) Helpers.Memo.t = Helpers.Memo.create ()

(* A program read back is compiled, or assembled, as a made one is, so it shows
   its source from DEBUG 4 and its instructions from 7. [only_read] makes the
   program from what the disk keeps alone, and raises [Unkept] for want of it,
   before it shows anything. *)
let rec made_program ?beam ?samples ?lowered ~only_read ast (ren : Renderer.t) =
  let prg =
    rendered_program ?beam ?samples ?lowered ~program:program_of ~only_read ast
      ren
  in
  let compile =
    match ren.output with
    | Source compiler when only_read -> (
        match Renderer.Compiler.kept compiler (Compiled_text.v ren prg) with
        | Some lib -> fun _ _ -> lib
        | None -> raise_notrace Unkept)
    | Source _ | Instructions _ -> Renderer.Compiler.compile_cached
  in
  let prg = do_compile ren compile prg in
  Atomic.incr programs_made;
  prg

(* Each kernel's program is made once: a domain that asks for one being made
   waits for it rather than making it again. *)
and program_of ?beam ?samples ?lowered ast ren =
  Helpers.Memo.get to_program_cache (Program_key.v ast ren) (fun () ->
      made_program ?beam ?samples ?lowered ~only_read:false ast ren)

let to_program ?beam ?samples ast ren = program_of ?beam ?samples ast ren

let linearize ?optimize ast ren =
  linearized ?optimize ~program:program_of ast ren

let read ast ren =
  try
    Helpers.Memo.try_get to_program_cache (Program_key.v ast ren) (fun () ->
        made_program ~only_read:true ast ren)
  with Unkept -> None

(* Workgroups *)

(* The renderers align each array of shared memory to 16 bytes. *)
let workgroup_align = 16

(* The threads and shared bytes of the lowered kernel [low]. *)
let threads_and_bytes (ren : Renderer.t) low =
  let bytes u =
    if is Op.Buffer u && addrspace u = Some Dtype.Local then
      Helpers.round_up (max_numel u * Dtype.itemsize (dtype u)) workgroup_align
    else 0
  in
  let info = program_info_of_sink ~target:ren.target low in
  ( threads info,
    List.fold_left (fun n u -> n + bytes u) 0 (toposort ~calls:Enter low) )

(* The two as the disk keeps them, a sink of two constants. *)
let pair_of u =
  match List.map arg (src u) with
  | [ Const (`Int threads); Const (`Int bytes) ] when is Op.Sink u ->
      (Bigint.to_int threads, Bigint.to_int bytes)
  | _ -> invalid_arg "a workgroup is a sink of two constants"

(* [only_read] raises [Unkept] where the disk keeps none. [lowered] keeps a
   lowering that reads nothing but its kernel: that of one that calls nothing
   and asks for no search. *)
let workgroup_of ?lowered ~only_read ast ren =
  let make () =
    if only_read then raise_notrace Unkept;
    let ast = Program_key.kernel ast in
    let k = kernel_of ast and called = lower_calls (lower_ctx ren) ast in
    let low = full_rewrite_to_sink ~optimize:(not k.optimized) called ren in
    if called == ast && k.beam = 0 then
      Option.iter (fun l -> Lowered.keep l ren ast low) lowered;
    let threads, bytes = threads_and_bytes ren low in
    sink [ int threads; int bytes ]
  in
  let key = Program_key.v ast ren in
  pair_of (fst (Graph.cached ~table:"workgroup" ~key make))

let workgroup ?lowered ast ren = workgroup_of ?lowered ~only_read:false ast ren

(* As {!to_programs}, what the disk keeps is read on the calling domain, which
   spawns none for a schedule whose kernels are all kept. *)
let workgroups ?lowered kernels =
  let read (ast, ren) =
    try Either.Left (workgroup_of ~only_read:true ast ren)
    with Unkept -> Either.Right (ast, ren)
  in
  let read = List.map read kernels in
  let made =
    Worker.map
      (fun (ast, ren) -> workgroup ?lowered ast ren)
      (List.filter_map Either.find_right read)
  in
  let next made = function
    | Either.Left w -> (made, w)
    | Either.Right _ -> (List.tl made, List.hd made)
  in
  snd (List.fold_left_map next made read)

(* Several programs at once *)

(* A program up to its source, and the text that [compiler] compiles for it. *)
type pending = {
  compiler : Renderer.Compiler.t;
  key : string;
  prg : Ops.t;
  text : string;
}

(* A kernel in instructions leaves nothing to compile: it is made whole. *)
let render_pending ?lowered (ast, (ren : Renderer.t)) =
  match ren.output with
  | Instructions _ ->
      ignore (program_of ?lowered ast ren);
      None
  | Source compiler ->
      let prg =
        rendered_program ?lowered ~program:program_of ~only_read:false ast ren
      in
      show_source prg;
      let key = Program_key.v ast ren and text = Compiled_text.v ren prg in
      Some { compiler; key; prg; text }

let keep_program (p, lib) =
  let made () =
    let prg = with_compiled p.compiler p.prg lib in
    Atomic.incr programs_made;
    prg
  in
  ignore (Helpers.Memo.get to_program_cache p.key made)

(* Each of up to [PARALLEL] workers takes kernels to render until none is left,
   then compiles its sources, each compiler's in one call, which starts its
   toolchain once for them. A worker that starts once the kernels are taken does
   nothing. *)
let make_together ?lowered kernels =
  let kernels = Array.of_list kernels and next = Atomic.make 0 in
  let rec take rendered =
    let i = Atomic.fetch_and_add next 1 in
    if i >= Array.length kernels then List.rev rendered
    else take (Option.to_list (render_pending ?lowered kernels.(i)) @ rendered)
  in
  let shared = Shared_compiles.create () in
  let work _ =
    let pending = take [] in
    let texts = List.map (fun p -> (p.compiler, p.text)) pending in
    List.combine pending (Shared_compiles.compile shared texts)
  in
  let workers =
    min (max 1 (Setting.value Setting.parallel)) (Array.length kernels)
  in
  List.init workers Fun.id |> Worker.map work |> List.concat
  |> List.iter keep_program

let to_programs ?beam ?(samples = []) ?lowered kernels =
  let seen = Hashtbl.create 64 in
  let is_missing (ast, ren) =
    let key = Program_key.v ast ren in
    let missing =
      (not (Hashtbl.mem seen key)) && Option.is_none (read ast ren)
    in
    Hashtbl.replace seen key ();
    missing
  in
  let kernels = List.filter is_missing kernels in
  let make (ast, ren) =
    let samples = List.assoc_opt (Program_key.v ast ren) samples in
    ignore (program_of ?beam ?samples ?lowered ast ren)
  in
  (* A beam search times its candidates, which concurrent compiles would
     disturb: kernels then make their programs one at a time, in order. *)
  if List.exists (fun (ast, _) -> searched_width ast > 0) kernels then
    List.iter make kernels
  else
    (* The programs that a launch calls are made first, on several domains: the
       launch would make them in turn. *)
    let members (ast, ren) =
      if Shape.is_launch ast && calls_programs ren then
        List.map (fun c -> (Ops.body c, ren)) (src ast)
      else []
    in
    let members = List.filter is_missing (List.concat_map members kernels) in
    make_together ?lowered members;
    make_together ?lowered kernels
