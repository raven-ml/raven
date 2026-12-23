(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Sizes *)

(* The most a loop of size [d] runs: [d], or a symbolic size's upper bound. *)
let dim_max = function
  | Int d -> Bigint.of_int d
  | Sym u -> Dtype.Value.to_z (vmax u)

let cannot_limit dims max_sizes =
  let pp_list pp =
    Format.pp_print_list
      ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
      pp
  in
  invalid_arg
    (Format.asprintf "cannot limit dim dims=(%a), max_sizes=(%a)"
       (pp_list Sint.pp) dims
       (pp_list Format.pp_print_int)
       max_sizes)

(* Merging *)

let rec group_dims dims max_sizes =
  let rec fit ds ms =
    match (ds, ms) with
    | d :: ds, m :: ms -> Bigint.leq (dim_max d) (Bigint.of_int m) && fit ds ms
    | [], _ -> true
    | _ :: _, [] -> false
  in
  let rec merge ds ms =
    match (ds, ms) with
    | d0 :: (d1 :: rest as ds), m :: ms ->
        if Bigint.leq Bigint.(dim_max d0 * dim_max d1) (Bigint.of_int m) then
          Some (Sint.(d0 * d1) :: rest)
        else Option.map (List.cons d0) (merge ds ms)
    | _ -> None
  in
  if fit dims max_sizes then Some dims
  else
    Option.bind (merge dims max_sizes) (fun dims -> group_dims dims max_sizes)

(* Splitting *)

(* Sizes as a split computes them: exact integers, whose products may pass
   [int], or nodes. *)
type size = N of Bigint.t | U of t

let size = function Int n -> N (Bigint.of_int n) | Sym u -> U u
let node = function N z -> const (`Int z) | U u -> u
let is_one = function N z -> Bigint.equal z Bigint.one | U _ -> false

let ( *! ) a b =
  match (a, b) with N x, N y -> N Bigint.(x * y) | _ -> U O.(node a * node b)

let prod = List.fold_left ( *! ) (N Bigint.one)

let fits m = function
  | N d -> Bigint.leq d (Bigint.of_int m)
  | U u -> Bigint.leq (Dtype.Value.to_z (vmax (simplify u))) (Bigint.of_int m)

(* A split lays sizes on at least three axes, a launch's x, y and z, padding
   with 1. *)
let min_axes = 3

(* The least divisor of [d] from 2 to the ceiling of its square root, if any,
   and none if [d] rounds to no finite float. *)
let least_divisor d =
  let root = Float.sqrt (Bigint.to_float d) in
  if not (Float.is_finite root) then None
  else
    let last = Bigint.of_float (Float.ceil root) in
    let rec from k =
      if Bigint.gt k last then None
      else if Bigint.divisible d k then Some k
      else from (Bigint.succ k)
    in
    from (Bigint.of_int 2)

let split_dims dims max_sizes =
  let rec fit ds ms =
    match (ds, ms) with d :: ds, m :: ms -> fits m d && fit ds ms | _ -> true
  in
  let sizes = List.map size dims in
  if fit sizes max_sizes then sizes
  else
    let pad =
      List.init (max 0 (min_axes - List.length dims)) (fun _ -> N Bigint.one)
    in
    let a = Array.of_list (sizes @ pad) in
    let n = Array.length a in
    let rec limit i m =
      match a.(i) with
      | d when fits m d -> ()
      | U _ -> cannot_limit dims max_sizes
      | N d -> (
          match least_divisor d with
          | None -> cannot_limit dims max_sizes
          | Some div ->
              let next = (i + 1) mod n in
              a.(i) <- N (Bigint.div d div);
              a.(next) <- a.(next) *! N div;
              limit i m)
    in
    for i = 0 to n - 1 do
      match List.nth_opt max_sizes i with
      | Some m -> limit i m
      | None -> cannot_limit dims max_sizes
    done;
    (* Axes from the third on go only if all are 1: dropping one of another size
       would leave its iterations unrun. *)
    match Array.to_list a with
    | x :: y :: rest when List.for_all is_one rest -> [ x; y ]
    | sizes -> sizes

(* Indices *)

(* The product of the sizes after each size. *)
let rec suffix_prods = function
  | [] -> []
  | _ :: rest -> prod rest :: suffix_prods rest

(* The sizes of the hardware axes that loops of sizes [dims] take. *)
let launch dims max_sizes =
  match max_sizes with
  | None -> List.map size dims
  | Some max_sizes -> (
      (* A merge shortens the sizes, which then fit. *)
      match group_dims dims max_sizes with
      | Some grouped when List.compare_lengths grouped dims < 0 ->
          List.map size grouped
      | _ when List.compare_lengths dims max_sizes > 0 ->
          cannot_limit dims max_sizes
      | _ -> split_dims dims max_sizes)

(* The index of each loop of sizes [dims] in terms of the hardware indices of
   [axis] on axes of sizes [limited]. *)
let indices axis dims limited =
  (* The hardware indices stay ranges through index lowering, identified by
     their axis. *)
  let axis_type =
    match axis with `Global -> Axis_type.Global | `Local -> Axis_type.Local
  in
  let hw =
    List.mapi (fun i s -> range ~axis_type (ssimplify (node s)) [ i ]) limited
  in
  let flat =
    List.fold_left2
      (fun acc idx p -> O.(acc + (idx * node p)))
      (int 0) hw (suffix_prods limited)
  in
  let sizes = List.map size dims in
  List.mapi
    (fun i (d, p) ->
      let q = O.(flat // node p) in
      simplify (if i = 0 then q else O.(q % node d)))
    (List.combine sizes (suffix_prods sizes))

let rec grouped_dims ?(reverse = false) axis dims max_sizes =
  if reverse then List.rev (grouped_dims axis (List.rev dims) max_sizes)
  else indices axis dims (launch dims max_sizes)

(* Kernels *)

(* A tensor core's lanes are numbered as the hardware numbers a warp's threads,
   which only a warp of its threads on the first thread axis gives: threads of
   other ranges are numbered as those ranges are split and laid on the axes, and
   the product would read other lanes' elements. *)
let check_lanes s_topo locals local_shape =
  let warp =
    match (locals, local_shape) with
    | l :: _, Int n :: _ when axis_type l = Axis_type.Warp -> n
    | _ -> 0
  in
  let check u =
    match arg u with
    | Wmma { threads; _ } when op u = Op.Wmma && threads > 1 && warp <> threads
      ->
        invalid_arg
          (Printf.sprintf
             "a tensor core of %d threads needs a warp range of %d threads"
             threads threads)
    | _ -> ()
  in
  List.iter check s_topo

(* The most workgroups on each axis: [r.global_max], and where [r] bounds
   workgroups times their threads ([global_prod_max]), at most that bound over
   the [threads] of a workgroup on the axis. *)
let global_bounds (r : Renderer.t) threads =
  match r.global_prod_max with
  | None -> r.global_max
  | Some prod_max ->
      let rec mins gs ps ls =
        match (gs, ps, ls) with
        | g :: gs, p :: ps, l :: ls -> min g (p / l) :: mins gs ps ls
        | _ -> []
      in
      let global_max = if r.global_max = [] then prod_max else r.global_max in
      mins global_max prod_max (threads @ [ 1; 1; 1 ])

(* [store] and the same with its index masked to the points where each of [axes]
   it does not read, validity included, is 0, if [store] writes global memory
   and misses one. A load through that index stays whole: every point reads it.
   A store that no range holds then runs once, and one that a range holds writes
   one cell from each of its points: a repeat would read another's write, as
   [n[0] = n[0] + 1] beside a store over workgroups does. *)
let mask_store axes store =
  let idx = nth store 0 in
  match src idx with
  | buf :: rest when addrspace buf = Some Dtype.Global -> (
      let is_zero r = eq r (int 0) in
      match (List.filter (fun r -> Postrange.misses r store) axes, rest) with
      | [], _ -> None
      | m :: ms, [ i ] ->
          let mask = uprod (is_zero m) (List.map is_zero ms) in
          let masked = replace idx ~src:[ buf; valid i mask ] in
          Some (store, with_first store masked)
      | _ :: _, _ ->
          invalid_arg
            "a global store that misses a launch index must have exactly one \
             index")
  | _ -> None

let group (r : Renderer.t) s s_topo =
  (* One range of each identity, the last in [s_topo]. *)
  let ranges = Hashtbl.create 8 in
  List.iter
    (fun x -> if op x = Op.Range then Hashtbl.replace ranges (arg x) x)
    s_topo;
  let of_types types =
    Hashtbl.fold
      (fun _ x acc -> if List.mem (axis_type x) types then x :: acc else acc)
      ranges []
  in
  let globals = List.sort compare_range_arg (of_types [ Axis_type.Global ]) in
  (* A warp takes the first thread axis, whatever the nesting order. *)
  let locals =
    let order x = (axis_type x <> Axis_type.Warp, axis_id x) in
    List.sort
      (fun a b -> Stdlib.compare (order a) (order b))
      (of_types [ Axis_type.Warp; Axis_type.Local ])
  in
  match (globals, locals) with
  | [], [] -> None
  | _ ->
      let shape = List.map (fun x -> ssimplify (nth x 0)) in
      let local_shape = shape locals in
      check_lanes s_topo locals local_shape;
      (* A warp keeps its own axis: its size bounds the first, so no other loop
         merges into it. *)
      let local_max =
        match (locals, local_shape, r.local_max) with
        | w :: _, size :: _, _ :: rest when axis_type w = Axis_type.Warp ->
            Bigint.to_int (dim_max size) :: rest
        | _ -> r.local_max
      in
      let thread_axes = launch local_shape (Some local_max) in
      let local_idxs = indices `Local local_shape thread_axes in
      let threads =
        List.map (fun s -> Bigint.to_int (dim_max (Sym (node s)))) thread_axes
      in
      let global_idxs =
        grouped_dims ~reverse:true `Global (shape globals)
          (Some (global_bounds r threads))
      in
      let axes = globals @ locals in
      let idx_of = Hashtbl.create 8 in
      List.iter2
        (fun x idx -> Hashtbl.replace idx_of (arg x) idx)
        axes (global_idxs @ local_idxs);
      let masks =
        List.filter_map
          (fun x -> if op x = Op.Store then mask_store axes x else None)
          s_topo
      in
      let subs =
        List.filter_map
          (fun x ->
            if op x <> Op.Range then None
            else
              Option.map (fun idx -> (x, idx)) (Hashtbl.find_opt idx_of (arg x)))
          s_topo
      in
      (* A hardware index may be the same node as a loop: replace every loop at
         once, those in the masks included. *)
      let masked = substitute ~calls:Skip ~pass:Fixed_point s masks in
      Some (substitute ~calls:Skip ~pass:Once masked subs)

let group_gpudims r s =
  match arg s with
  | Kernel _ ->
      let s_topo = toposort ~calls:Skip s in
      if List.exists (fun x -> op x = Op.Special) s_topo then None
      else group r s s_topo
  | _ -> None

(* Rewrites *)

let pm_group_gpudims =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.op Op.Sink ~name:"s") (fun r m ->
            group_gpudims r (m "s"));
      ])

let special r =
  let name prefix =
    let id = original_id r in
    prefix ^ string_of_int (List.nth id (List.length id - 1))
  in
  match axis_type r with
  | Axis_type.Global ->
      Some (replace r ~op:Op.Special ~arg:(String (name "gidx")))
  | Local -> Some (replace r ~op:Op.Special ~arg:(String (name "lidx")))
  | _ -> None

let pm_range_to_special =
  Pattern_matcher.append
    (Pattern_matcher.v (fun () ->
         [
           Pattern_matcher.rule (Upat.op Op.Range ~name:"r") (fun m ->
               special (m "r"));
         ]))
    Linearizer.pm_split_ends
