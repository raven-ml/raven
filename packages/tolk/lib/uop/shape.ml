(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
module Value = Dtype.Value

(* Lists *)

(* Every list of one element of each list, as itertools.product: the first list
   varies slowest. *)
let rec cartesian = function
  | [] -> Seq.return []
  | xs :: rest ->
      Seq.flat_map
        (fun x -> Seq.map (List.cons x) (cartesian rest))
        (List.to_seq xs)

(* Simplification *)

(* The rules of [simplify], [symbolic] below: they read shapes, which read
   [simplify]. The end of this module sets them. *)
let simplify_rules = ref (Pattern_matcher.v (fun () -> []))

(* A range of one value is that constant. A bound that is no constant may be 0,
   and then the loop runs no trip. *)
let range_of_one_value =
  Pattern_matcher.rule
    (Upat.op Op.Range ~src:[ Upat.or_casted (Upat.op Op.Const) ] ~name:"r")
    (fun m ->
      let r = m "r" in
      if Value.(vmin r = vmax r) then
        Some (const ~dtype:(dtype r) (vmin r :> Dtype.const))
      else None)

(* A loop is one loop wherever it is read: a range whose bound is simplified for
   one reader is another. *)
let pm_whole_ranges =
  Pattern_matcher.(
    v (fun () ->
        [
          range_of_one_value;
          rule (Upat.op Op.Range) (fun _ -> raise Bottom_up_gate);
        ]))

(* The rules leave a graph of constants as it is: a constant, and a sink of
   constants and of stacks of constants, are themselves without a rewrite. *)
let simplify ?rules u =
  let constant s =
    op s = Op.Const
    || (op s = Op.Stack && List.for_all (fun c -> op c = Op.Const) (src s))
  in
  if op u = Op.Const || (op u = Op.Sink && List.for_all constant (src u)) then u
  else
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() u
      (Around_sources
         {
           before = pm_whole_ranges;
           after = Option.value rules ~default:!simplify_rules;
         })

(* The least and the greatest value of [u]'s simplification. *)
let simplified_bounds u =
  let s = simplify u in
  (vmin s, vmax s)

let resolve ?(default = true) u =
  if not (Dtype.equal (dtype u) Dtype.Bool) then
    invalid_argf "only a boolean resolves, not a %s" (repr_dtype (dtype u));
  let lo, hi = simplified_bounds u in
  if Value.( = ) lo hi then Value.to_bool lo else default

let sint_of_const (c : Dtype.const) =
  match c with
  | `Int z when Bigint.fits_int z -> Some (Int (Bigint.to_int z) : sint)
  | `Bool b -> Some (Int (Bool.to_int b))
  | _ -> None

let ssimplify u : sint =
  let r = simplify u in
  let known =
    match (op r, src r) with
    | Op.Cast, [ c ] when op c = Op.Const ->
        sint_of_const (Dtype.const (dtype r) (value c))
    | Op.Const, _ -> sint_of_const (value r)
    | _ -> None
  in
  match known with Some s -> s | None -> Sym r

let ssimplify_sint = function Int n -> Int n | Sym u -> ssimplify u

let eval u ~kinds ~what =
  if not (Dtype.mem (dtype u) kinds) then
    invalid_argf "a %s is not %s" (repr_dtype (dtype u)) what;
  let lo, hi = simplified_bounds u in
  if not (Value.( = ) lo hi) then
    invalid_argf "the value ranges from %s to %s" (repr_const lo)
      (repr_const hi);
  lo

let to_bool u =
  match eval u ~kinds:[ Dtype.Bool ] ~what:"a boolean" with
  | `Bool b -> b
  | v -> invalid_argf "%s is not a boolean" (repr_const v)

let to_z u =
  match eval u ~kinds:(Dtype.Weak_int :: Dtype.ints) ~what:"an integer" with
  | (`Int _ | `Bool _) as v -> Value.to_z v
  | v -> invalid_argf "%s is not an integer" (repr_const v)

(* Symbolic integers *)

(* The exact product of [ns]. *)
let z_prod ns =
  List.fold_left (fun z n -> Bigint.mul z (Bigint.of_int n)) Bigint.one ns

(* The symbolic sizes of [ss] and the integer ones, each in order. *)
let split_sints ss =
  List.partition_map
    (function Sym u -> Either.Left u | Int n -> Either.Right n)
    ss

module Sint = struct
  type node = t
  type t = sint

  let node : t -> node = function Int n -> int n | Sym u -> u

  (* Integers compute exactly, as Python's do, and a result past [int] raises
     rather than wraps. *)
  let of_z z =
    if Bigint.fits_int z then Int (Bigint.to_int z)
    else invalid_argf "%s is larger than an int" (Bigint.to_string z)

  let arith fz fu a b =
    match (a, b) with
    | Int x, Int y -> of_z (fz (Bigint.of_int x) (Bigint.of_int y))
    | _ -> Sym (fu (node a) (node b))

  let ( + ) = arith Bigint.add add
  let ( - ) = arith Bigint.sub sub
  let ( * ) = arith Bigint.mul mul

  let ( // ) =
    arith
      (fun x y -> Value.to_z Value.(`Int x // `Int y))
      (div ~rounding:`Floor)

  let ( % ) = arith (fun x y -> Value.to_z Value.(`Int x % `Int y)) mod_
  let neg = function Int n -> Int 0 - Int n | Sym u -> Sym (neg u)

  (* A product of integers is taken whole, so that a zero makes it zero past
     partial products that do not fit. *)
  let prod l =
    match split_sints l with
    | [], ints -> of_z (z_prod ints)
    | _ -> List.fold_left ( * ) (Int 1) l

  type cond = Known of bool | Cond of node

  let compare fi fu a b =
    match (a, b) with
    | Int x, Int y -> Known (fi x y)
    | _ -> Cond (fu (node a) (node b))

  let ( < ) = compare Stdlib.( < ) lt
  let ( <= ) = compare Stdlib.( <= ) le
  let ( > ) = compare Stdlib.( > ) gt
  let ( >= ) = compare Stdlib.( >= ) ge
  let ( <> ) = compare Stdlib.( <> ) ne
  let resolve ?default = function Known b -> b | Cond u -> resolve ?default u

  (* The truth of a condition that must be decidable. *)
  let truth = function Known b -> b | Cond u -> to_bool u
  let equal = equal_sint
  let pp ppf s = Format.pp_print_string ppf (repr_sint s)
end

(* The symbolic operands combined, then the extreme of the integer ones. *)
let smax_smin ~name ~combine ~pick ss =
  let syms, ints = split_sints ss in
  let extreme =
    match ints with
    | [] -> None
    | n :: rest -> Some (List.fold_left pick n rest)
  in
  match (syms, extreme) with
  | [], None -> invalid_argf "%s of nothing" name
  | [], Some n -> Int n
  | u :: rest, n ->
      ssimplify
        (List.fold_left combine u (rest @ List.map int (Option.to_list n)))

let smax ss = smax_smin ~name:"smax" ~combine:maximum ~pick:Stdlib.max ss
let smin ss = smax_smin ~name:"smin" ~combine:minimum ~pick:Stdlib.min ss

(* The number of elements of a shape of known sizes. *)
let size_of shape =
  if List.mem 0 shape then 0
  else
    List.fold_left
      (fun acc n ->
        if abs acc > max_int / abs n then
          invalid_argf "a shape of %s elements is larger than an int"
            (Bigint.to_string (z_prod shape))
        else acc * n)
      1 shape

(* Shapes *)

let as_shape u : sint list =
  let known s =
    match sint_of_const (value s) with
    | Some n -> n
    | None -> invalid_argf "%s is not a size" (repr_const (value s))
  in
  match op u with
  | Op.Const -> [ known u ]
  | Op.Stack ->
      List.map
        (fun s -> if op s = Op.Const then known s else ssimplify s)
        (src u)
  | _ -> [ ssimplify u ]

let compute_marg u =
  let shape_src i = as_shape (nth u i) in
  match op u with
  | Op.Reshape -> Reshape (shape_src 1)
  | Op.Expand -> Expand (shape_src 1)
  | Op.Pad -> Pad (List.combine (shape_src 1) (shape_src 2))
  | Op.Shrink -> Shrink (List.combine (shape_src 1) (shape_src 2))
  | Op.Permute ->
      let axis = function
        | Int n -> n
        | Sym _ -> invalid_arg "a permutation of a symbolic axis"
      in
      Permute (List.map axis (shape_src 1))
  | op -> invalid_argf "%s is not a movement" (Op.name op)

let marg u = memoized_movement ~compute:compute_marg u

let broadcast_axes src out =
  let nleft = List.length out - List.length src in
  if nleft < 0 then
    invalid_argf "cannot broadcast %s into %s" (repr_shape src) (repr_shape out);
  (* An axis of size 1 expands unless its size in [out] is known to be 1. *)
  let expands i s =
    let o = List.nth out (nleft + i) in
    equal_sint s (Int 1) && Sint.resolve Sint.(o <> Int 1)
  in
  List.init nleft Fun.id
  @ List.filter_map Fun.id
      (List.mapi
         (fun i s -> if expands i s then Some (nleft + i) else None)
         src)

let rec shape_opt u = memoized_shape ~compute:compute_shape u

and shape u =
  match shape_opt u with
  | Some s -> s
  | None -> invalid_argf "%s has no shape" (Op.name (op u))

and compute_shape u : sint list option =
  let src0 () = first (op u) (src u) in
  match op u with
  | Op.If | Op.Barrier | Op.Sink | Op.Endif | Op.Backedge | Op.Linear
  | Op.Program | Op.Source | Op.Noop ->
      None
  | Op.Native -> ( match src u with s :: _ -> shape_opt s | [] -> Some [])
  | Op.Index ->
      let buf = src0 () and idxs = List.drop 1 (src u) in
      Some
        (List.concat_map shape idxs @ List.drop (List.length idxs) (shape buf))
  | Op.Stack -> (
      match src u with
      | [] -> Some []
      | s :: _ -> Some (Int (List.length (src u)) :: shape s))
  | Op.Const | Op.Getaddr | Op.Range | Op.Special -> Some []
  | Op.Binary -> (
      match arg u with
      | Bytes b -> Some [ Int (String.length b) ]
      | _ -> invalid_arg "binary needs bytes")
  | Op.Buffer | Op.Alloc | Op.Extern | Op.Param | Op.Refparam -> (
      match as_shape (src0 ()) with
      | ([] | [ _ ]) as s -> Some s
      | _ -> invalid_arg "storage has one axis")
  | Op.Stage ->
      let rs = List.drop 1 (src u) in
      Some
        (List.map
           (fun r ->
             Int (Value.to_int (Value.( + ) (vmax r) (`Int Bigint.one))))
           rs
        @ shape (src0 ()))
  | Op.Wmma -> (
      match src u with
      | [ a; b; acc ] ->
          let init s = List.take (List.length s - 1) s in
          let last s = List.nth s (List.length s - 1) in
          Some
            (broadcast_shape
               [ init (shape a); init (shape b); init (shape acc) ]
            @ [ last (shape acc) ])
      | _ -> invalid_arg "wmma needs three sources")
  | Op.Detach | Op.Contiguous_backward | Op.After | Op.Load | Op.Copy | Op.Store
  | Op.End | Op.Call ->
      shape_opt (src0 ())
  | Op.Bitcast -> (
      let out_sz = Dtype.itemsize (dtype u)
      and in_sz = Dtype.itemsize (dtype (src0 ())) in
      match shape_opt (src0 ()) with
      | None -> None
      | Some ps when out_sz = in_sz -> Some ps
      | Some [] -> invalid_arg "a bitcast of a scalar cannot change its size"
      | Some ps ->
          let n = List.length ps in
          let last = List.nth ps (n - 1) in
          (match last with
          | Int l when l * in_sz mod out_sz <> 0 ->
              invalid_argf "a bitcast cannot resize an axis of %d" l
          | _ -> ());
          Some
            (List.take (n - 1) ps
            @ [ ssimplify_sint Sint.(last * Int in_sz // Int out_sz) ]))
  | op when Op.Set.mem op Op.Set.movement || op = Op.Reduce ->
      let ps =
        match shape_opt (src0 ()) with
        | Some ps -> ps
        | None ->
            invalid_argf "%s needs a shape, and %s has none" (Op.name op)
              (Op.name (Ops.op (src0 ())))
      in
      Some (movement_shape u ps)
  | op when Op.Set.mem op Op.Set.unary || op = Op.Cast ->
      if List.compare_length_with (src u) 1 <> 0 then
        invalid_argf "%s needs one source" (Op.name op);
      shape_opt (src0 ())
  | op when Op.Set.mem op Op.Set.broadcastable ->
      let shapes =
        List.map
          (fun s ->
            match shape_opt s with
            | Some sh -> sh
            | None -> invalid_argf "%s of a node without a shape" (Op.name op))
          (src u)
      in
      if List.is_empty shapes then invalid_argf "%s needs sources" (Op.name op);
      Some (broadcast_shape shapes)
  | op -> invalid_argf "%s has no shape rule" (Op.name op)

and movement_shape u ps =
  let bad what =
    invalid_argf "invalid %s %s for %s" (Op.name (op u)) what (repr_shape ps)
  in
  let holds c = Sint.resolve c in
  (* A size is a number: one that holds Invalid, such as the size of a shrink
     whose bounds carry a validity, evaluates to none. *)
  let numbers s =
    List.iter
      (function
        | Sym d when List.exists is_invalid (toposort ~calls:Skip d) ->
            invalid_argf
              "%s of sizes %s, one holding Invalid, which is no number"
              (Op.name (op u))
              (repr_shape s)
        | _ -> ())
      s;
    s
  in
  (* A bound in a loop of no trips is never reached, and has no value to be
     outside an axis. *)
  let never_runs (o, _) =
    let is_empty r = Dtype.Value.(vmax r < vmin r) in
    match o with
    | Int _ -> false
    | Sym o -> List.exists is_empty (Nodes.to_list (ranges o))
  in
  (* The sizes of a pad or shrink whose bounds each [fits] an axis of [ps]. *)
  let within what bounds fits =
    if
      List.compare_lengths ps bounds <> 0
      || not (List.for_all2 fits ps bounds || List.exists never_runs bounds)
    then bad what;
    numbers (List.map snd bounds)
  in
  match op u with
  | Op.Reduce -> (
      match arg u with
      | Reduce { num_axes; _ } when num_axes >= 0 && num_axes <= List.length ps
        ->
          List.drop num_axes ps
      | _ -> invalid_argf "invalid reduction axes for %s" (repr_shape ps))
  | _ -> (
      match marg u with
      | Reshape s ->
          if not (List.for_all (fun x -> holds Sint.(x >= Int 0)) s) then
            invalid_argf "a shape cannot hold negative sizes: %s" (repr_shape s);
          if Sint.resolve ~default:false Sint.(prod ps <> prod s) then
            invalid_argf "cannot reshape %s to %s" (repr_shape ps)
              (repr_shape s);
          numbers s
      | Expand s -> numbers s @ ps
      | Permute order ->
          if List.sort Int.compare order <> List.init (List.length ps) Fun.id
          then bad (repr_tuple (List.map string_of_int order));
          List.map (List.nth ps) order
      | Pad bounds ->
          within "padding" bounds (fun s (o, sz) ->
              holds Sint.(sz >= Int 0)
              && holds Sint.(o >= Int 0)
              && holds Sint.(o + s <= sz))
      | Shrink bounds ->
          within "bounds" bounds (fun s (o, sz) ->
              holds Sint.(o >= Int 0)
              && holds Sint.(sz >= Int 0)
              && holds Sint.(o + sz <= s)))

let ndim u = List.length (shape u)
let numel u = Sint.prod (shape u)
let max_shape u = to_max_shape (shape u)
let max_numel u = size_of (max_shape u)

(* Movement *)

let shape_to_shape_arg (arg : sint list) =
  let src = List.map Sint.node arg in
  List.iter
    (fun x ->
      if not (Dtype.is_int (dtype x)) then
        invalid_argf "a shape holds integers, not %s" (repr_dtype (dtype x)))
    src;
  match src with [ x ] -> x | src -> v Op.Stack ~src

let mop u (m : movement) =
  let moved o args =
    v o ~src:(u :: src (simplify (sink (List.map shape_to_shape_arg args))))
  in
  let bounded o b = moved o [ List.map fst b; List.map snd b ] in
  let drop_noop ret =
    let at_zero = List.for_all (fun (o, _) -> Sint.equal o (Int 0)) in
    let offsets_zero =
      match marg ret with Pad b | Shrink b -> at_zero b | _ -> true
    in
    if equal_shape (shape ret) (shape u) && offsets_zero then u else ret
  in
  match m with
  | Pad [] | Shrink [] ->
      if not (List.is_empty (shape u)) then
        invalid_arg "an empty pad or shrink needs a scalar";
      u
  | Permute l when l = List.init (ndim u) Fun.id -> u
  | Permute l -> moved Op.Permute [ List.map (fun i -> Int i) l ]
  | Reshape s -> drop_noop (moved Op.Reshape [ s ])
  | Expand s -> drop_noop (moved Op.Expand [ s ])
  | Pad b -> drop_noop (bounded Op.Pad b)
  | Shrink b -> drop_noop (bounded Op.Shrink b)

let resolve_dim ?(extra = 0) u dim =
  let total = ndim u + extra in
  let bound = max 1 total in
  if dim < -bound || dim > bound - 1 then
    invalid_argf "axis %d is out of range [%d, %d]" dim (-bound) (bound - 1);
  if dim < 0 then dim + total else dim

let reshape u new_shape =
  let old = shape u in
  let inferred = List.length (List.filter (Sint.equal (Int (-1))) new_shape) in
  if inferred > 1 then
    invalid_argf "only one size can be inferred, in %s" (repr_shape new_shape);
  let new_shape =
    if inferred = 0 then new_shape
    else
      let known = Sint.prod new_shape in
      List.map
        (fun s ->
          if Sint.equal s (Int (-1)) then Sint.(neg (prod old) // known) else s)
        new_shape
  in
  if Sint.truth Sint.(prod old <> prod new_shape) then
    invalid_argf "cannot reshape %s to %s" (repr_shape old)
      (repr_shape new_shape);
  mop u (Reshape new_shape)

let permute u order =
  let order = List.map (resolve_dim u) order in
  if List.sort Int.compare order <> List.init (ndim u) Fun.id then
    invalid_argf "%s is not a permutation"
      (repr_tuple (List.map string_of_int order));
  mop u (Permute order)

(* Shapes align right, and an axis one shape lacks is a 1. The source's axes of
   1 that grow are squeezed out, the grown axes expanded in front, and the
   permutation puts each axis back in place. *)
let rec broadcast_to u new_shape =
  let old = shape u in
  let aligned = align_left [ old; new_shape ] in
  if equal_shape old new_shape then u
  else if List.length old > List.length new_shape then
    reshape (broadcast_to u (List.nth aligned 1)) new_shape
  else begin
    let from = List.hd aligned in
    if
      not
        (List.for_all2
           (fun s ns -> equal_sint s ns || equal_sint s (Int 1))
           from new_shape)
    then
      invalid_argf "cannot broadcast %s to %s" (repr_shape old)
        (repr_shape new_shape);
    let expand_at = broadcast_axes old new_shape in
    let kept =
      List.filter
        (fun i -> not (List.mem i expand_at))
        (List.init (List.length new_shape) Fun.id)
    in
    let squeezed = reshape u (List.map (List.nth from) kept) in
    let expanded =
      mop squeezed (Expand (List.map (List.nth new_shape) expand_at))
    in
    let order = expand_at @ kept in
    (* The inverse of [order]: where each axis moved, to move it back. *)
    let place i = Option.get (List.find_index (Int.equal i) order) in
    permute expanded (List.init (List.length order) place)
  end

let expand u new_shape =
  let aligned = align_left [ shape u; new_shape ] in
  broadcast_to u
    (List.map2
       (fun from to_ -> if Sint.equal to_ (Int (-1)) then from else to_)
       (List.nth aligned 0) (List.nth aligned 1))

let check_rank u what l =
  if ndim u <> List.length l then
    invalid_argf "%s of %d axes for a node of %d" what (List.length l) (ndim u)

let shrink u bounds =
  check_rank u "bounds" bounds;
  mop u
    (Shrink
       (List.map2
          (fun b s ->
            match b with
            | Some (lo, hi) -> (lo, Sint.(hi - lo))
            | None -> (Int 0, s))
          bounds (shape u)))

let shrink_to u new_shape =
  shrink u (List.map (Option.map (fun ns -> (Int 0, ns))) new_shape)

(* [None] for each axis of [u] but [axis], which is [Some p]. *)
let at_axis u axis p =
  List.init (ndim u) (fun i -> if i = axis then Some p else None)

let movement_pad u pads =
  check_rank u "padding" pads;
  mop u
    (Pad
       (List.map2
          (fun (before, after) s -> (before, Sint.(s + before + after)))
          pads (shape u)))

let const_like ?dtype u c =
  let ret = const ~dtype:(Option.value dtype ~default:(Ops.dtype u)) c in
  match shape_opt u with Some (_ :: _ as s) -> mop ret (Expand s) | _ -> ret

let pad ?(value = `Int Bigint.zero) u padding =
  let pads = List.map (Option.value ~default:(Int 0, Int 0)) padding in
  check_rank u "padding" pads;
  (* Negative padding shrinks first, then the rest pads. *)
  let negative p = not (Sint.resolve Sint.(p >= Int 0)) in
  let has_neg = List.exists (fun (b, a) -> negative b || negative a) pads in
  let x, pads =
    if not has_neg then (u, pads)
    else
      ( shrink u
          (List.map2
             (fun (b, a) s ->
               Some (Sint.neg (smin [ b; Int 0 ]), smin [ Sint.(a + s); s ]))
             pads (shape u)),
        List.map (fun (b, a) -> (smax [ b; Int 0 ], smax [ a; Int 0 ])) pads )
  in
  let padded = movement_pad x pads in
  (* The padding's own zeros are a fill of [+0.] in [u]'s type, and a fill of
     any zero where nothing is padded; a [-0.] float fill is not. *)
  let zero =
    match value with #Dtype.value as v -> Value.(v = of_int 0) | _ -> false
  in
  if Dtype.is_pos_zero (dtype u) value || (zero && padded == x) then padded
  else
    where
      (movement_pad (const_like ~dtype:Dtype.Bool x (`Bool true)) pads)
      padded (const value)

let pad_to ?(value = `Int Bigint.zero) u new_shape =
  let to_pad x =
    if List.length new_shape <> ndim x then
      invalid_argf "%d sizes for a node of %d axes" (List.length new_shape)
        (ndim x);
    mop x
      (Pad
         (List.map2
            (fun s ns -> (Int 0, Option.value ns ~default:s))
            (shape x) new_shape))
  in
  let ret = to_pad u in
  if ret == u || Dtype.is_pos_zero (dtype u) value then ret
  else
    where
      (to_pad (const_like ~dtype:Dtype.Bool u (`Bool true)))
      ret (const value)

let flatten ?(start = 0) ?(stop = -1) u =
  let start = resolve_dim u start and stop = resolve_dim u stop in
  let s = shape u in
  reshape u
    (List.take start s
    @ [ Sint.prod (List.take (stop - start + 1) (List.drop start s)) ]
    @ List.drop (stop + 1) s)

let unflatten u axis sizes =
  let axis = resolve_dim u axis in
  let s = shape u in
  reshape u (List.take axis s @ sizes @ List.drop (axis + 1) s)

let squeeze ?axis u =
  match axis with
  | None ->
      reshape u (List.filter (fun s -> Sint.truth Sint.(s <> Int 1)) (shape u))
  | Some axis ->
      let axis = resolve_dim u axis in
      if ndim u = 0 || Sint.truth Sint.(List.nth (shape u) axis <> Int 1) then u
      else reshape u (List.filteri (fun i _ -> i <> axis) (shape u))

let unsqueeze u axis =
  let axis = resolve_dim ~extra:1 u axis in
  reshape u (List.take axis (shape u) @ (Int 1 :: List.drop axis (shape u)))

let transpose u a b =
  let a = resolve_dim u a and b = resolve_dim u b in
  permute u
    (List.init (ndim u) (fun i -> if i = a then b else if i = b then a else i))

(* A flip of an axis of size n is made of the other movements. The axis is moved
   to the front; its n values are padded and reshaped so that value i lies at
   row i, column n - 1 - i of an m x m square; the square is transposed and its
   anti-diagonal read back, which puts value i at n - 1 - i. Index arithmetic
   folds the result to that index. An axis whose size may be below 2 is taken as
   m = n + 2 and cropped back, and so is an axis of the rest whose size may be
   0, so that every reshape keeps its elements. *)
let flip u axes =
  let axes = List.map (resolve_dim u) axes in
  if ndim u = 0 && axes <> [] then invalid_arg "a scalar has no axis to flip";
  if List.length (List.sort_uniq Int.compare axes) <> List.length axes then
    invalid_argf "an axis appears twice in %s"
      (repr_tuple (List.map string_of_int axes));
  let known c = Sint.resolve ~default:false c in
  let flip1 ret axis =
    let n = List.nth (shape ret) axis in
    if known Sint.(n <= Int 1) then ret
    else
      let x = transpose ret 0 axis in
      let rest = List.tl (shape x) in
      let whole = List.map (fun _ -> None) rest in
      let tail =
        List.map
          (fun s -> if known Sint.(s > Int 0) then s else Sint.(s + Int 1))
          rest
      in
      let m = if known Sint.(n >= Int 2) then n else Sint.(n + Int 2) in
      let tail_pad = List.map (fun s -> (Int 0, s)) tail in
      let m1 = Sint.(m - Int 1) in
      let x =
        reshape (mop x (Pad ((Int 0, m) :: tail_pad))) (m :: Int 1 :: tail)
      in
      let x =
        reshape
          (mop x (Pad ((Int 0, m) :: (Int 0, m1) :: tail_pad)))
          (Sint.(m * m1) :: tail)
      in
      let x =
        reshape (mop x (Pad ((m1, Sint.(m * m)) :: tail_pad))) (m :: m :: tail)
      in
      let x = reshape (transpose x 0 1) (Sint.(m * m) :: tail) in
      let x =
        reshape
          (mop x (Shrink ((m1, Sint.(m * m1)) :: tail_pad)))
          (m :: m1 :: tail)
      in
      let x =
        reshape (shrink x (None :: Some (Int 0, Int 1) :: whole)) (m :: tail)
      in
      let crop = List.map (fun s -> Some (Int 0, s)) rest in
      transpose (shrink x (Some (Sint.(m - n), m) :: crop)) 0 axis
  in
  List.fold_left flip1 u axes

let split ?(axis = 0) u sizes =
  let axis = resolve_dim u axis in
  let n =
    match List.nth (shape u) axis with
    | Int n -> n
    | Sym _ -> invalid_arg "a split along an axis of symbolic size"
  in
  let total = List.fold_left ( + ) 0 sizes in
  if total <> n then
    invalid_argf "sizes that sum to %d split an axis of %d elements" total n;
  let cut (lo, pieces) k =
    (lo + k, shrink u (at_axis u axis (Int lo, Int (lo + k))) :: pieces)
  in
  List.rev (snd (List.fold_left cut (0, []) sizes))

let repeat u repeats =
  if List.exists (fun r -> r < 0) repeats then
    invalid_argf "repeats are not negative, in %s"
      (repr_tuple (List.map string_of_int repeats));
  let base =
    List.hd (align_left [ shape u; List.map (fun _ -> Int 1) repeats ])
  in
  let pairs = List.combine repeats base in
  let unsqueezed =
    List.concat_map (fun (r, s) -> if r = 1 then [ s ] else [ Int 1; s ]) pairs
  in
  let expanded =
    List.concat_map (fun (r, s) -> if r = 1 then [ s ] else [ Int r; s ]) pairs
  in
  reshape
    (expand (reshape u unsqueezed) expanded)
    (List.map (fun (r, s) -> Sint.(Int r * s)) pairs)

(* A pooled axis: its kernel's size, stride and dilation, the input's [size],
   the number of [windows] along it, and the factor that [scale]s the input so
   that a stride can be cut from it. *)
type pooled = {
  kernel : int;
  stride : int;
  dilation : int;
  size : sint;
  windows : sint;
  scale : sint;
}

let pool ?stride ?dilation u kernel =
  let n = List.length kernel in
  let given = function Some l -> l | None -> List.init n (fun _ -> 1) in
  let stride = given stride and dilation = given dilation in
  if ndim u < n then
    invalid_argf "cannot pool %s with %d kernel axes" (repr_shape (shape u)) n;
  if List.length stride <> n || List.length dilation <> n then
    invalid_arg "one stride and one dilation per kernel axis";
  if List.exists (fun s -> s < 1) (stride @ dilation) then
    invalid_arg "a stride and a dilation are at least 1";
  let lead = ndim u - n in
  let noop = List.take lead (shape u)
  and keep = List.init lead (fun _ -> None) in
  let dims =
    List.combine
      (List.combine kernel stride)
      (List.combine dilation (List.drop lead (shape u)))
  in
  let reach k d = d * (k - 1) in
  List.iter
    (fun ((k, _), (d, i)) ->
      let need = reach k d + 1 in
      if not (Sint.resolve Sint.(Int need <= i)) then
        invalid_arg "kernel size cannot be greater than actual input size")
    dims;
  let ceildiv a b = Sint.((a + b - Int 1) // b) in
  let pooled ((kernel, stride), (dilation, size)) =
    let windows =
      ceildiv Sint.(size - Int (reach kernel dilation)) (Int stride)
    in
    let scale =
      smax [ Int 1; ceildiv Sint.((windows * Int stride) - Int dilation) size ]
    in
    { kernel; stride; dilation; size; windows; scale }
  in
  let axes = List.map pooled dims in
  let row a = Sint.((a.size * a.scale) + Int a.dilation) in
  let span a = Sint.(Int a.kernel * row a) in
  let repeats a =
    match ceildiv (span a) a.size with
    | Int r -> r
    | Sym _ -> invalid_arg "a symbolic pool needs a concrete repeat"
  in
  let x = repeat u (List.map (fun _ -> 1) noop @ List.map repeats axes) in
  let x = shrink_to x (keep @ List.map (fun a -> Some (span a)) axes) in
  let x =
    reshape x (noop @ List.concat_map (fun a -> [ Int a.kernel; row a ]) axes)
  in
  let x =
    shrink_to x
      (keep
      @ List.concat_map
          (fun a ->
            [ Some (Int a.kernel); Some Sint.(a.windows * Int a.stride) ])
          axes)
  in
  let x =
    reshape x
      (noop
      @ List.concat_map
          (fun a -> [ Int a.kernel; a.windows; Int a.stride ])
          axes)
  in
  let x =
    shrink_to x
      (keep
      @ List.concat_map
          (fun a -> [ Some (Int a.kernel); Some a.windows; Some (Int 1) ])
          axes)
  in
  let x =
    reshape x
      (noop @ List.concat_map (fun a -> [ Int a.kernel; a.windows ]) axes)
  in
  permute x
    (List.init lead Fun.id
    @ List.init n (fun a -> lead + (2 * a) + 1)
    @ List.init n (fun a -> lead + (2 * a)))

let stack ?(axis = 0) us =
  match us with
  | [] -> invalid_arg "stack needs a node"
  | first :: _ ->
      let axis = resolve_dim ~extra:1 first axis in
      let s = shape first in
      if not (List.for_all (fun u -> equal_shape (shape u) s) us) then
        invalid_argf "stacked shapes differ: %s"
          (String.concat ", " (List.map (fun u -> repr_shape (shape u)) us));
      let dt = dtype_of Op.Stack us No_arg in
      let ret =
        v Op.Stack
          ~src:
            (List.map
               (fun u -> if is_invalid (base u) then u else ccast u dt)
               us)
      in
      permute ret
        (List.init axis (fun i -> i + 1)
        @ [ 0 ]
        @ List.init (ndim ret - axis - 1) (fun i -> axis + 1 + i))

let consts ?dtype cs =
  let dtype = match dtype with Some dt -> dt | None -> Dtype.of_consts cs in
  stack (List.map (const ~dtype) cs)

let valid u cond = where cond u invalid
let vconst_like u c = broadcast (const ~dtype:(dtype u) c) (max_numel u)

let rop u op axes =
  let axes = List.sort Int.compare axes in
  if List.length (List.sort_uniq Int.compare axes) <> List.length axes then
    invalid_arg "rop reduces each axis once";
  let s = shape u in
  let reduce_axes =
    List.filter (fun a -> Sint.resolve Sint.(List.nth s a <> Int 1)) axes
  in
  let kept = List.filteri (fun i _ -> not (List.mem i axes)) s in
  if List.is_empty reduce_axes then reshape u kept
  else
    let perm =
      reduce_axes
      @ List.filter
          (fun i -> not (List.mem i reduce_axes))
          (List.init (List.length s) Fun.id)
    in
    let ret =
      v Op.Reduce
        ~src:[ permute u perm ]
        ~arg:(Reduce { op; num_axes = List.length reduce_axes })
    in
    if axes <> reduce_axes then reshape ret kept else ret

let cat ?(axis = 0) u rest =
  let axis = resolve_dim u axis in
  let s = shape u in
  let off_axis = List.filteri (fun i _ -> i <> axis) in
  List.iter
    (fun x ->
      let sx = shape x in
      if
        List.compare_lengths sx s <> 0
        || not (equal_shape (off_axis sx) (off_axis s))
      then
        invalid_argf "cannot concatenate %s and %s" (repr_shape s)
          (repr_shape sx))
    rest;
  let dim x = List.nth (shape x) axis in
  if List.for_all (fun x -> equal_sint (dim x) (dim u)) rest then
    flatten ~start:axis ~stop:(axis + 1) (stack ~axis (u :: rest))
  else
    let all = u :: rest in
    let starts =
      List.rev
        (List.fold_left
           (fun acc x -> Sint.(List.hd acc + dim x) :: acc)
           [ Int 0 ] all)
    in
    let total = List.nth starts (List.length all) in
    let padded =
      List.mapi
        (fun i x ->
          let next = List.nth starts (i + 1) in
          pad x (at_axis x axis (List.nth starts i, Sint.(total - next))))
        all
    in
    usum (List.hd padded) (List.tl padded)

(* Data types *)

let nbytes u =
  let n = match numel u with Int n -> n | Sym s -> Bigint.to_int (to_z s) in
  n * element_size u

(* Running operations *)

(* Chunks of 16: each element reduces a window of at most 16 elements, and each
   factor of 16 in the axis's length adds a stage. *)
let split_cumalu = 16

let running_size u axis =
  match List.nth (shape u) axis with
  | Int n -> n
  | Sym _ -> invalid_arg "a running operation along an axis of symbolic size"

(* The running [op] along the last axis of [u]: over each element's window of
   the elements up to it, the axis padded before with [op]'s identity. *)
let pooled_cumalu u op =
  let last = ndim u - 1 in
  let n = running_size u last in
  let value = identity_element op (dtype u) in
  rop
    (pool (pad ~value u (at_axis u last (Int (n - 1), Int 0))) [ n ])
    op
    [ last + 1 ]

let combiner = function
  | Op.Add -> add
  | Op.Mul -> mul
  | Op.Max -> maximum
  | op -> invalid_argf "%s has no running form" (Op.name op)

(* The running [op] along the last axis of [t], past 16 elements: chunks of 16
   from the axis's first element, each combined with the running [op] of the
   chunks' last elements before it. Chunks start at the axis's first element so
   that an element's chunk, and the order of its operations, depend on its index
   alone. *)
let rec scan ~dense t op =
  let last = ndim t - 1 in
  let s = running_size t last in
  if s <= split_cumalu then pooled_cumalu t op
  else
    let value = identity_element op (dtype t) in
    let along x lo hi = shrink x (at_axis x last (Int lo, Int hi)) in
    let combine = combiner op in
    let q = s / split_cumalu and r = s mod split_cumalu in
    let span = q * split_cumalu in
    (* Dense, the first stage runs over the axis's full chunks alone, whose
       loads are those of whole rows, and the tail joins after; otherwise the
       last chunk is padded after, which the later stages, 16 times smaller, can
       afford. *)
    let body, n =
      if r = 0 then (t, q)
      else if dense then (along t 0 span, q)
      else (pad ~value t (at_axis t last (Int 0, Int (split_cumalu - r))), q + 1)
    in
    let chunks =
      pooled_cumalu (unflatten body last [ Int n; Int split_cumalu ]) op
    in
    let ends =
      squeeze ~axis:(last + 1)
        (shrink chunks
           (at_axis chunks (last + 1)
              (Int (split_cumalu - 1), Int split_cumalu)))
    in
    let sums = scan ~dense:false ends op in
    let base = pad ~value sums (at_axis sums last (Int 1, Int (-1))) in
    let whole =
      flatten ~start:last
        (combine chunks (reshape base (shape base @ [ Int 1 ])))
    in
    if r = 0 then whole
    else if not dense then along whole 0 s
    else
      (* The tail runs as a chunk of its own and joins the full chunks by [op]
         with its identity, which changes only a zero sum's sign or a maximum's
         result at a NaN. *)
      let tail = along t span s in
      let tail =
        pad ~value tail (at_axis tail last (Int 0, Int (split_cumalu - r)))
      in
      let tail =
        combine (along (pooled_cumalu tail op) 0 r) (along sums (q - 1) q)
      in
      combine
        (pad ~value whole (at_axis whole last (Int 0, Int r)))
        (pad ~value tail (at_axis tail last (Int span, Int 0)))

let cumalu u axis op =
  let axis = resolve_dim u axis and last = ndim u - 1 in
  (* A symbolic axis raises, even where another axis is empty. *)
  ignore (running_size u axis);
  if List.exists (fun d -> equal_sint d (Int 0)) (shape u) then u
  else transpose (scan ~dense:true (transpose u axis last) op) axis last

let full dt c k = expand (const ~dtype:dt (`Int (Bigint.of_int c))) [ Int k ]

(* The longest run built as a pooled running sum: its pool repeats the [2n - 1]
   padded steps to [(n + 1)(2n - 1)] elements, which fit an int up to here. *)
let pooled_run = 1518500249

(* The longest arange: its rows, of [b <= 2^30] elements since [b² <= n], pad
   the last one by fewer than [2^30] within an int. *)
let longest_arange = max_int - (1 lsl 30)

(* The [n] elements [start + i * step], of type [dt]. Past [pooled_run] they are
   laid out in rows of [b] elements, [b] the power of two with [b² <= n < 4b²]:
   a row's first element is an element of the run by [b * step], to which the
   run by [step] of the offsets along the row is added. The first elements are
   elements of the arange, and the offsets, fewer than [b <= √n] steps, are far
   within [dt], so every element is exact in an integer type, an unsigned one
   wrapping as it does in the running sum. *)
let rec run ~start ~step dt n =
  if n <= pooled_run then
    let before = Bigint.(sub (of_int start) (of_int step)) in
    add (pooled_cumalu (full dt step n) Op.Add) (const (`Int before))
  else
    let rec side b = if b <= n / (4 * b) then side (2 * b) else b in
    let b = side 1 in
    let a = Helpers.ceildiv n b in
    let grid = [ Int a; Int b ] in
    let firsts = reshape (run ~start ~step:(b * step) dt a) [ Int a; Int 1 ] in
    let offsets = reshape (run ~start:0 ~step dt b) [ Int 1; Int b ] in
    let rows = add (expand firsts grid) (expand offsets grid) in
    shrink (reshape rows [ Sint.(Int a * Int b) ]) [ Some (Int 0, Int n) ]

let arange ?(start = 0) ?(step = 1) ?dtype stop =
  if step = 0 then invalid_arg "an arange of step 0";
  let z = Bigint.of_int in
  let count = Bigint.(ceildiv (sub (z stop) (z start)) (z step)) in
  if Bigint.(gt count (z longest_arange)) then
    invalid_argf "an arange [%d, %d) by %d has more than %d elements" start stop
      step longest_arange;
  let n = if Bigint.sign count <= 0 then 0 else Bigint.to_int count in
  (* The bounds of the elements, [start] and the last; an empty arange's are
     tinygrad's, [start] and [stop - step]. *)
  let lo, hi =
    let last =
      if n > 0 then Bigint.add (z start) (Bigint.mul (z (n - 1)) (z step))
      else Bigint.sub (z stop) (z step)
    in
    if step > 0 then (z start, last) else (last, z start)
  in
  let dt = match dtype with Some dt -> dt | None -> Dtype.commit_int lo hi in
  if Value.(`Int lo < Dtype.min dt) || Value.(Dtype.max dt < `Int hi) then
    invalid_argf "arange [%d, %d) is not representable in %s" start stop
      (repr_dtype dt);
  if n = 0 then full dt 0 0
  else
    (* Rows of a float type are laid out in [Int64], which holds the integers
       exactly, so that each element is rounded once. *)
    let acc =
      if not (Dtype.is_float dt) then dt
      else if n > pooled_run then Int64
      else Dtype.least_upper [ dt; Float32 ]
    in
    cast (run ~start ~step acc n) dt

(* Variables *)

let alu_param u =
  (op u = Op.Param || op u = Op.Extern) && addrspace u = Some Dtype.Alu

let is_variable u =
  (op u = Op.Param || op u = Op.Extern)
  && (match arg u with
    | Param { vmin_vmax = Some _; addrspace = Dtype.Alu; _ } -> true
    | _ -> false)
  && match shape_opt u with Some [] -> true | _ -> false

(* Divisibility *)

let rec divides u (n : Bigint.t) =
  if Bigint.equal n Bigint.one then Some u
  else if is_literal u then
    let x = as_value (Dtype.const (dtype u) (value u)) and n = `Int n in
    if Value.(x % n = of_int 0) then
      Some (const_like u (Value.(x // n) :> Dtype.const))
    else None
  else
    match op u with
    | Op.Add -> (
        match (divides (nth u 0) n, divides (nth u 1) n) with
        | Some d0, Some d1 -> Some (add d0 d1)
        | _ -> None)
    | Op.Mul -> (
        match divides (nth u 0) n with
        | Some d0 -> Some (mul d0 (nth u 1))
        | None -> Option.map (fun d1 -> mul (nth u 0) d1) (divides (nth u 1) n))
    | _ -> None

(* Multisets of nodes, in order of first insertion. *)
let add_count k counts t =
  match List.assq_opt t counts with
  | Some _ ->
      List.map (fun (u, m) -> if u == t then (u, m + k) else (u, m)) counts
  | None -> counts @ [ (t, k) ]

let count_terms terms = List.fold_left (add_count 1) [] terms
let subtract counts terms = List.fold_left (add_count (-1)) counts terms

let elements counts =
  List.concat_map (fun (u, n) -> List.init (max 0 n) (fun _ -> u)) counts

let product start terms = List.fold_left mul start terms

let gcd us =
  let pop u = pop_const ~op:Op.Mul u in
  let factor_counts u = count_terms (split_uop (fst (pop u)) Op.Mul) in
  match us with
  | [] -> invalid_arg "gcd of nothing"
  | u0 :: rest ->
      let common =
        List.fold_left
          (fun acc u ->
            let c = factor_counts u in
            List.filter_map
              (fun (u, n) ->
                match List.assq_opt u c with
                | Some m when min n m > 0 -> Some (u, min n m)
                | _ -> None)
              acc)
          (factor_counts u0) rest
      in
      let factors =
        if List.is_empty common then List.map const_factor us
        else List.map (fun u -> integer (snd (pop u))) us
      in
      (* The coefficient is a number, a scalar whatever the shape of [us]: a
         broadcast 1 would not read as 1, and divides no term. *)
      let coefficient =
        const ~dtype:(dtype u0)
          (`Int (List.fold_left Bigint.gcd Bigint.zero factors))
      in
      product coefficient (elements common)

let rec divide_exact u d =
  if u == d then Some (const_like u (`Int Bigint.one))
  else if op d = Op.Const then divides u (Value.to_z (as_value (value d)))
  else
    match op u with
    | Op.Add -> (
        match (divide_exact (nth u 0) d, divide_exact (nth u 1) d) with
        | Some s0, Some s1 -> Some (add s0 s1)
        | _ -> None)
    | Op.Mul ->
        let fac, c = pop_const ~op:Op.Mul u
        and dfac, dc = pop_const ~op:Op.Mul d in
        let c = as_value c and dc = as_value dc in
        let counts =
          subtract (count_terms (split_uop fac Op.Mul)) (split_uop dfac Op.Mul)
        in
        if
          Value.(c % dc = of_int 0)
          && List.for_all (fun (_, n) -> n >= 0) counts
        then
          Some
            (product
               (const_like u (Value.(c // dc) :> Dtype.const))
               (elements counts))
        else None
    | _ -> None

(* Evaluation *)

(* [v] as the kernel holds it in [dt]: an integer of a committed width wraps at
   it; a weak integer and a float are exact. *)
let in_type dt v = if Dtype.mem dt Dtype.ints then Dtype.truncate dt v else v

(* A cast converts without truncating; [in_type] wraps it where a kernel's value
   is computed. *)
let sym_cast dt x : Dtype.value =
  if Dtype.is_float dt then `Float (Value.to_float x)
  else if Dtype.equal dt Dtype.Bool then `Bool (Value.to_bool x)
  else `Int (Value.to_z x)

let sym_alu op dt xs =
  as_value
    (exec_alu ~truncate_output:false op dt
       (List.map (fun x -> (x :> Dtype.const)) xs))

(* The integer operations [sym_compile] computes on [int]s. Each raises
   [Inexact] where the result may not be an [int], and the operation is then
   computed exactly. *)

exception Inexact

(* Whether [x] times a value of the same bound fits an [int]. *)
let small x = x > -0x4000_0000 && x < 0x4000_0000

let int_add x y =
  let s = x + y in
  if x >= 0 = (y >= 0) && s >= 0 <> (x >= 0) then raise Inexact else s

let int_mul x y = if small x && small y then x * y else raise Inexact

(* A division by zero is zero, and its remainder the dividend. *)
let int_quotient ~toward_zero x y =
  if y = 0 then 0
  else if x = min_int then raise Inexact
  else
    let q = x / y in
    if toward_zero || x mod y = 0 || x < 0 = (y < 0) then q else q - 1

let int_remainder ~toward_zero x y =
  int_add x (-int_mul (int_quotient ~toward_zero x y) y)

let int_binary = function
  | Op.Add -> Some int_add
  | Op.Sub ->
      Some (fun x y -> int_add x (if y = min_int then raise Inexact else -y))
  | Op.Mul -> Some int_mul
  | Op.Max -> Some Int.max
  | Op.Truncdiv -> Some (int_quotient ~toward_zero:true)
  | Op.Truncmod -> Some (int_remainder ~toward_zero:true)
  | Op.Div -> Some (int_quotient ~toward_zero:false)
  | Op.Mod -> Some (int_remainder ~toward_zero:false)
  | _ -> None

(* [x] as an integer of [dt] holds it, on [int]s. A 64-bit value within an [int]
   is its own; an unsigned one below 0 is computed exactly. *)
let int_in_type dt =
  if not (Dtype.mem dt Dtype.ints) then None
  else
    let bits = Dtype.bitsize dt and unsigned = Dtype.is_unsigned dt in
    if bits >= 64 then
      if unsigned then Some (fun x -> if x < 0 then raise Inexact else x)
      else None
    else
      let size = 1 lsl bits in
      let half = size lsr 1 in
      Some
        (fun x ->
          let r = x land (size - 1) in
          if (not unsigned) && r >= half then r - size else r)

(* Whether the [dt] value [v] bitcast to [dt'] loses its bits: a Bool holds
   whether its byte is zero, and a bitcast back reads the byte, so a byte
   neither 0 nor 1 has no Bool value. *)
let loses_byte dt dt' v =
  Dtype.equal dt' Dtype.Bool
  && Bigint.gt (Dtype.Value.to_z (Dtype.bitcast dt Dtype.Uint8 v)) Bigint.one

(* [s]'s value in an environment, and the same on [int]s, which raises
   [Inexact], if [s] is an integer of integer operations. Where [wraps], each
   node's value is a kernel's, in its type ([in_type]); elsewhere integers are
   exact, as counts are, and a bitcast reads the bits its operand's type holds
   of its value. *)
let compiled ~wraps (s : sint) var =
  let typed dt v = if wraps then in_type dt v else v in
  match s with
  | Int n -> ((fun _ -> `Int (Bigint.of_int n)), Some (fun _ -> n))
  | Sym u ->
      let s = simplify u in
      let memo tbl f n =
        match Tbl.find_opt tbl n with
        | Some g -> g
        | None ->
            let g = f n in
            Tbl.replace tbl n g;
            g
      in
      (* Each node's value, computed exactly. *)
      let values = Tbl.create 16 in
      let rec compute n = memo values exact n
      and exact n =
        match op n with
        | Op.Const ->
            let v = as_value (value n) in
            fun _ -> v
        | _ when alu_param n ->
            let read = var n in
            fun env -> `Int (Bigint.of_int (read env))
        (* An after is its first source: the rest only order it. *)
        | Op.After -> compute (first (op n) (src n))
        | Op.Cast ->
            let x = compute (first (op n) (src n)) in
            fun env -> typed (dtype n) (sym_cast (dtype n) (x env))
        | Op.Bitcast ->
            let src = first (op n) (src n) in
            let x = compute src in
            fun env ->
              let v = x env in
              if loses_byte (dtype src) (dtype n) v then
                invalid_argf "a bitcast of %s to a boolean has no value"
                  (repr_const v);
              Dtype.bitcast (dtype src) (dtype n) (in_type (dtype src) v)
        | op when Op.Set.mem op Op.Set.alu ->
            let xs = List.map compute (src n) in
            fun env ->
              typed (dtype n)
                (sym_alu op (dtype n) (List.map (fun x -> x env) xs))
        | op -> fun _ -> invalid_argf "%s cannot be evaluated" (Op.name op)
      in
      (* An integer node of integer sources, computed on [int]s. *)
      let ints = Tbl.create 16 in
      let rec int n = memo ints in_width n
      and in_width n =
        match (native n, int_in_type (dtype n)) with
        | Some f, Some wrap when wraps -> Some (fun env -> wrap (f env))
        | f, _ -> f
      and native n =
        if not (Dtype.is_int (dtype n)) then None
        else
          match (op n, src n) with
          | Op.Const, _ -> (
              match as_value (value n) with
              | `Int z when Bigint.fits_int z ->
                  let c = Bigint.to_int z in
                  Some (fun _ -> c)
              | _ -> None)
          | _ when alu_param n -> Some (var n)
          | Op.After, x :: _ -> int x
          | Op.Neg, [ x ] ->
              Option.map
                (fun x env ->
                  let v = x env in
                  if v = min_int then raise Inexact else -v)
                (int x)
          | o, [ x; y ] -> (
              match (int_binary o, int x, int y) with
              | Some f, Some x, Some y -> Some (fun env -> f (x env) (y env))
              | _ -> None)
          | _ -> None
      in
      (compute s, int s)

let sym_compile s var =
  match compiled ~wraps:true s var with
  | exact, None -> fun env -> Value.to_int (exact env)
  | exact, Some f -> (
      fun env -> try f env with Inexact -> Value.to_int (exact env))

let sym_compile_z s var =
  match compiled ~wraps:false s var with
  | exact, None -> fun env -> Value.to_z (exact env)
  | exact, Some f -> (
      fun env ->
        try Bigint.of_int (f env) with Inexact -> Value.to_z (exact env))

let sym_infer s vars =
  let var n vars =
    let name = expr n in
    match List.assoc_opt name vars with
    | Some x -> x
    | None -> invalid_argf "the variable %s has no value" name
  in
  sym_compile s var vars

(* Symbolic rules *)

(* Rule vocabulary *)

(* A rule that reads the value of [`Invalid] declines: [number] raises
   [Not_a_number] on it. *)
exception Not_a_number

let number : Dtype.const -> Value.t = function
  | #Dtype.value as v -> v
  | `Invalid -> raise_notrace Not_a_number

let rule p f =
  Pattern_matcher.rule p (fun m -> try f m with Not_a_number -> None)

let rule_ctx = Pattern_matcher.rule_ctx
let with_ctx = Pattern_matcher.with_ctx
let pm = Pattern_matcher.v
let ops = Op.Set.of_list
let zero = Value.of_int 0
let one = Value.of_int 1
let num u = number (value u)

let equals u v =
  match value u with #Dtype.value as x -> Value.(x = v) | _ -> false

let pop_num ?op u =
  let x, c = pop_const ?op u in
  (x, number c)

let const_v u (v : Value.t) = const_like u (v :> Dtype.const)
let zero_like u = const_v u zero

(* Python's integers in node arithmetic: [lit n] is the weak literal an integer
   becomes, and [sum] starts from the integer 0, as Python's does. *)
let lit (n : Value.t) = const (n :> Dtype.const)
let sum us = List.fold_left add (lit zero) us
let sum_of = function u :: us -> usum u us | [] -> invalid_arg "empty sum"

let conj = function
  | u :: us -> uand u us
  | [] -> invalid_arg "empty conjunction"

(* A NaN or an infinity has no value in an integer type: a rule that would
   convert one does not apply. *)
let convertible dt : Value.t -> bool = function
  | `Float f -> Float.is_finite f || Dtype.is_float dt || Dtype.is_bool dt
  | _ -> true

(* [v] as a machine holds it in [dt]: converted, then wrapped to [dt]'s
   width. *)
let at dt v =
  if not (convertible dt v) then raise_notrace Not_a_number;
  Dtype.truncate dt (number (Dtype.const dt v))

(* The [n] low bits. *)
let low_bits n = Bigint.(pred (shift_left one n))

(* The types rules match on. *)
let boolean = [ Dtype.Bool ]
let signed = Dtype.Weak_int :: Dtype.sints
let int_like = Dtype.Weak_int :: Dtype.ints
let int_or_bool = Dtype.Bool :: int_like

(* Weak constants *)

(* A size is known when it is an integer, which a constant beyond an int also
   is. *)
let known_size = function
  | Int n -> Some (Bigint.of_int n)
  | Sym u when is_literal u -> (
      match value u with `Int n -> Some n | _ -> None)
  | Sym _ -> None

let is_weak dt = Dtype.mem dt Dtype.weaks
let weak u = is_weak (dtype u)
let is_const u = op u = Op.Const
let unchanged src u = List.equal ( == ) src (Ops.src u)

let derived_dtype u src =
  if not (Op.Set.mem (op u) Op.Set.broadcastable) then None
  else
    let meet = promo_dtype src in
    if is_weak meet || is_weak (dtype_of (op u) src (arg u)) then None
    else Some meet

(* Drop the cast off a committed constant where the consumer derives it anyway,
   so rules keyed on bare constants keep matching. The drop must not change the
   operands' meet, and with it the node's own type. *)
let uncast_const u =
  (* A weak cast over a constant is not a commit: it is still resolving. The
     literal left is the constant at the width it was committed to, as a machine
     holds it. A NaN or an infinity has no integer value: its literal is left as
     it is written, and the consumer's derived type keeps the cast. *)
  let uncast s =
    let committed =
      op s = Op.Cast && (not (weak s)) && is_const (nth s 0) && weak (nth s 0)
    in
    if not committed then s
    else
      let dt = dtype s in
      match value s with
      | #Dtype.value as v when not (convertible dt v) -> nth s 0
      | c -> (
          match Dtype.const dt c with
          | #Dtype.value as v -> const (Dtype.truncate dt v :> Dtype.const)
          | `Invalid -> s)
  in
  let src = List.map uncast (Ops.src u) in
  if unchanged src u then None
  else
    match derived_dtype u src with
    | Some meet when Dtype.equal meet (promo_dtype (Ops.src u)) ->
        Some (replace ~src u)
    | _ -> None

let pm_uncast_const =
  pm (fun () ->
      [
        rule (Upat.v ~op:Op.Set.broadcastable ~name:"u" ()) (fun m ->
            uncast_const (m "u"));
      ])

(* Division and remainder *)

(* The number of nodes [u] is made of. *)
let size u = Nodes.cardinal (backward_slice ~calls:Skip u)

(* [first_rule rules] is the result of the first rule that applies. *)
let first_rule = List.find_map (fun rule -> rule ())

(* Memoised on index nodes, for as long as the node lives; compilation runs on
   domains, so the table is locked. *)
module Memo = Ephemeron.K1.Make (struct
  type nonrec t = t

  let equal = ( == )
  let hash = hash
end)

let memo = Memo.create 64
let memo_lock = Mutex.create ()

(* The constant factor of each of [us], and what it multiplies. *)
let factored us =
  let split u =
    let f = const_factor u in
    (`Int f, Option.get (divides u f))
  in
  List.split (List.map split us)

(* The sum [x] as [factored] terms, none by 0, and a constant. *)
let linear x =
  let varying, const = pop_const x in
  let by_zero u = Bigint.equal (const_factor u) Bigint.zero in
  let us = List.filter (Fun.negate by_zero) (split_uop varying Op.Add) in
  (factored us, number const)

(* The expressions congruent modulo [c] to the sum of [factors] times [terms]
   and [const], each as its factors with its least and greatest value: a term
   takes the remainder r or r - c of the smaller magnitude, keeping the range
   narrow. Both are tried for a lone term, and for the only varying term with r
   = c / 2 (two such terms span c and never fold). *)
let residues factors terms const c =
  let lone = List.length terms = 1 in
  let tie f v = Value.(f % c * of_int 2 = c) && Value.(vmin v <> vmax v) in
  let one_tie =
    List.length (List.filter Fun.id (List.map2 tie factors terms)) = 1
  in
  let choices f v =
    (* r is in [0, c), so r is the smaller in magnitude iff r <= c - r *)
    let r = Value.(f % c) in
    if lone || (one_tie && tie f v) then [ r; Value.(r - c) ]
    else [ (if Value.(r <= c - r) then r else Value.(r - c)) ]
  in
  let ranged rems =
    let lo, hi =
      List.fold_left2
        (fun (lo, hi) r v ->
          let a = Value.(r * vmin v) and b = Value.(r * vmax v) in
          Value.(lo + min a b, hi + max a b))
        Value.(const % c, const % c)
        rems terms
    in
    (rems, lo, hi)
  in
  Seq.map ranged (cartesian (List.map2 choices factors terms))

(* The expression of factors [rems] on [terms], plus [const]. *)
let residue rems terms const =
  O.(sum (List.map2 (fun r v -> lit r * v) rems terms) + lit const)

(* Whether the constant [c] divides [x], as the equality of the terms of an
   expression congruent to [x], those it adds and those it takes away, if the
   expression has one multiple of [c] in its range: of i and j below 16, 17
   divides 16 i + j where j is i. *)
let divided_by x c =
  let (factors, terms), const = linear x in
  let one_multiple (rems, lo, hi) =
    let multiple = Value.(((lo // c) + one) * c) in
    if Value.(lo <= multiple - c || multiple + c <= hi) then None
    else
      let side sign =
        let scaled r v = O.(lit (Value.max zero Value.(sign * r)) * v) in
        let const = Value.(sign * ((const % c) - multiple)) in
        O.(sum (List.map2 scaled rems terms) + lit (Value.max zero const))
      in
      Some (eq (side one) (side (Value.of_int (-1))))
  in
  if Value.(c > zero) then
    Seq.find_map one_multiple (residues factors terms const c)
  else None

let rec fold_divmod_general d =
  match Mutex.protect memo_lock (fun () -> Memo.find_opt memo d) with
  | Some ret -> ret
  | None ->
      let ret = fold d in
      Mutex.protect memo_lock (fun () -> Memo.replace memo d ret);
      ret

and fold d =
  let x = nth d 0 and y = nth d 1 and is_mod = op d = Op.Mod in
  if Value.(vmin y = zero && vmax y = zero) then raise Division_by_zero;
  (* x % y is x - q * y where x // y is a constant q *)
  let constant_quotient () =
    if not is_mod then None
    else
      let q = O.(x // y) in
      if Value.(vmin q = vmax q) then Some O.(x - (lit (vmin q) * y)) else None
  in
  let x_peeled, const = pop_const x in
  let const = number const and uops_no_const = split_uop x_peeled Op.Add in
  (* Constant denominator rules, for a constant c > 0 *)
  let c = if op y = Op.Const then num y else zero in
  (* nested_div: (x % (k * c)) // c is (x // c) % k for k > 0; the mod case is
     remove_nested_mod's *)
  let nested_div () =
    if is_mod || op x <> Op.Mod then None
    else
      match divides (nth x 1) (Value.to_z c) with
      | Some k when Value.(vmin k > zero) -> Some O.(nth x 0 // y % k)
      | _ -> None
  in
  (* remove_nested_mod in a sum: (a % 4 + b) % 2 is (a + b) % 2 *)
  let remove_nested_mod () =
    let unnest u =
      if op u = Op.Mod && Option.is_some (divides (nth u 1) (Value.to_z c)) then
        nth u 0
      else u
    in
    let xs = List.map unnest uops_no_const in
    if (not is_mod) || List.equal ( == ) xs uops_no_const then None
    else Some O.((sum_of xs + lit const) % y)
  in
  (* exact division keeps the structure of x: (q * c + k) // c is q + k // c *)
  let exact_division () =
    if is_mod then None
    else
      Option.map
        (fun q -> O.(q + lit Value.(const // c)))
        (divides x_peeled (Value.to_z c))
  in
  let folds () =
    let factors, terms = factored uops_no_const in
    (* fold_divmod_congruence: fold if x is congruent to an expression whose
       range is within one period of c *)
    let congruence () =
      let fold (rems, lo, hi) =
        let q = Value.(lo // c) in
        if Value.(q <> hi // c) then None
        else if is_mod then
          Some O.(residue rems terms Value.(const % c) - lit Value.(q * c))
        else
          let quotient (f, r) v = O.(lit Value.((f - r) // c) * v) in
          let quotients =
            List.map2 quotient (List.combine factors rems) terms
          in
          Some O.(sum quotients + lit Value.(const // c) + lit q)
      in
      Seq.find_map fold (residues factors terms const c)
    in
    (* nest_by_factor: x // c is (x // f) // (c // f), and x % c is (x // f % (c
       // f)) * f + x % f, for f a term's factor dividing c or the gcd of every
       factor and c. The division holds for x of any sign; the remainder's
       reconstruction needs x >= 0 *)
    let nest_by_factor () =
      let divisor f =
        let f = Value.(max f (-f)) in
        if Value.(of_int 1 < f && f < c && c % f = zero) then Some f else None
      in
      let g =
        `Int
          (List.fold_left
             (fun g f -> Bigint.gcd g (Value.to_z f))
             (Value.to_z c) factors)
      in
      let divs =
        List.sort_uniq Value.compare (List.filter_map divisor (g :: factors))
      in
      let remainder newxs div =
        let part f t =
          if Value.(f % div = zero) then [] else [ O.(lit Value.(f % div) * t) ]
        in
        let parts = List.concat (List.map2 part factors terms) in
        let parts =
          if Value.(const % div = zero) then parts
          else parts @ [ const_like x (Value.(const % div) :> Dtype.const) ]
        in
        let b = match parts with [] -> zero_like x | b :: bs -> usum b bs in
        if Value.(zero <= vmin b && vmax b < div) then
          let r = O.((newxs % lit Value.(c // div) * lit div) + b) in
          Some (size r, r)
        else None
      in
      let result div =
        match fold_divmod_general O.(x // lit div) with
        | Some newxs when not is_mod ->
            Some (size newxs, O.(newxs // lit Value.(c // div)))
        | Some newxs when Value.(vmin x >= zero && vmin newxs >= zero) ->
            remainder newxs div
        | _ -> None
      in
      let smaller (n0, r0) (n1, r1) = if n1 < n0 then (n1, r1) else (n0, r0) in
      match List.filter_map result divs with
      | [] -> None
      | r :: rs -> Some (snd (List.fold_left smaller r rs))
    in
    first_rule [ congruence; nest_by_factor ]
  in
  (* Variable denominator and fallback rules *)
  let all_uops = split_uop x Op.Add in
  (* divide_by_gcd: x // y is (x // gcd) // (y // gcd) *)
  let divide_by_gcd () =
    let g = simplify (gcd (all_uops @ [ y ])) in
    if is_const g && Value.(num g = one) then None
    else
      let ret =
        alu
          (Option.get (divide_exact x g))
          (op d)
          [ Option.get (divide_exact y g) ]
      in
      Some (if is_mod then O.(ret * g) else ret)
  in
  (* factor_remainder: (d * x + y) // d is x + y // d *)
  let factor_remainder () =
    let split u (quo, rem) =
      let f = `Int (const_factor u) in
      match divide_exact u y with
      | Some q -> (q :: quo, rem)
      | None when op y = Op.Const && Value.(f % c <> f) ->
          let t = Option.get (divides u (Value.to_z f)) in
          let q = if is_mod then zero_like u else O.(t * lit Value.(f // c)) in
          (q :: quo, O.(t * lit Value.(f % c)) :: rem)
      | None -> (quo, u :: rem)
    in
    match List.fold_right split all_uops ([], []) with
    | [], _ -> None
    | quo, rem ->
        let new_x = O.(sum rem + zero_like x) in
        if Value.(vmin new_x < zero) then None
        else Some (if is_mod then O.(new_x % y) else O.((new_x // y) + sum quo))
  in
  let fallback () =
    if Value.(vmin y < zero || vmin x < zero) then None else factor_remainder ()
  in
  let constant_rules =
    if Value.(c > zero) then
      [ nested_div; remove_nested_mod; exact_division; folds ]
    else []
  in
  first_rule
    ((constant_quotient :: constant_rules) @ [ divide_by_gcd; fallback ])

let floor_ops = Op.Set.of_list [ Op.Div; Op.Mod ]

let div_and_mod_symbolic =
  Pattern_matcher.v (fun () ->
      [
        (* Fast inline rules *)
        (* (x // c + a) // d is (x + a * c) // (c * d) for d > 0, on index
         arithmetic, which never wraps *)
        rule
          Upat.(
            ((var ~dtype:[ Dtype.Weak_int ] "x" // cvar "c") + cvar "a")
            // cvar "d")
          (fun m ->
            let x = m "x" and c = m "c" and a = m "a" and d = m "d" in
            if Value.(vmin d > zero) then Some O.((x + (a * c)) // (c * d))
            else None);
        (* (x + c) // d is (x + c % d) // d + c // d, and (x + c) % d is (x + c
           % d) % d: the multiple of d leaves the constant, for any d <> 0 *)
        rule
          (Upat.v ~op:floor_ops
             ~src:
               [
                 Upat.(var "x" ~dtype:[ Dtype.Weak_int ] + cvar "c");
                 Upat.cvar "d";
               ]
             ~name:"n" ())
          (fun m ->
            let x = m "x" and c = num (m "c") and d = m "d" in
            let dv = num d in
            if Value.(dv = zero || c % dv = c) then None
            else if op (m "n") = Op.Div then
              Some O.(((x + lit Value.(c % dv)) // d) + lit Value.(c // dv))
            else Some O.((x + lit Value.(c % dv)) % d));
        (* Slow rules *)
        rule (Upat.v ~op:floor_ops ~dtype:[ Dtype.Weak_int ] ~name:"d" ())
          (fun m -> fold_divmod_general (m "d"));
      ])

let pm_multiples =
  Pattern_matcher.v (fun () ->
      let x = Upat.var ~dtype:[ Dtype.Weak_int ] "x" and c = Upat.cvar "c" in
      let divides m = divided_by (m "x") (num (m "c")) in
      [
        rule Upat.(x % c < int 1) divides;
        rule (Upat.eq Upat.(x % c) (Upat.int 0)) divides;
      ])

(* Cleaning up movements *)

let shrink_arg u =
  match marg u with Shrink arg -> arg | _ -> invalid_arg "not a shrink"

let permute_arg u =
  match marg u with Permute arg -> arg | _ -> invalid_arg "not a permute"

let mop_cleanup =
  pm (fun () ->
      [
        (* Merge adjacent shrinks. *)
        rule
          (Upat.f
             (Upat.op Op.Shrink ~name:"x")
             Op.Shrink ~allow_any_len:true ~name:"s")
          (fun m ->
            let x = m "x" and s = m "s" in
            let merge (o, _) (p, n) = (Sint.(o + p), n) in
            Some
              (mop (nth x 0)
                 (Shrink (List.map2 merge (shrink_arg x) (shrink_arg s)))));
        (* Merge adjacent reshapes. *)
        rule
          (Upat.op Op.Reshape ~name:"x"
             ~src:[ Upat.op Op.Reshape ~name:"x2"; Upat.wild ])
          (fun m ->
            let x = m "x" in
            Some (replace ~src:[ nth (m "x2") 0; nth x 1 ] x));
        (* Remove no-op reshapes. *)
        rule
          (Upat.op Op.Reshape ~name:"x" ~src:[ Upat.var "x2"; Upat.wild ])
          (fun m ->
            let x2 = m "x2" in
            match shape_opt x2 with
            | Some s when List.equal Sint.equal s (shape (m "x")) -> Some x2
            | _ -> None);
        (* Merge permutes. *)
        rule
          (Upat.op Op.Permute ~name:"x"
             ~src:[ Upat.op Op.Permute ~name:"x2"; Upat.wild ])
          (fun m ->
            let x2 = m "x2" in
            let order =
              List.map (List.nth (permute_arg x2)) (permute_arg (m "x"))
            in
            Some (permute (nth x2 0) order));
        (* A stack of the elements 0, 1, ... of [src], of its shape, is
           [src]. *)
        rule
          (Upat.op Op.Stack ~name:"stk"
             ~each:(Upat.op Op.Index ~src:[ Upat.var "src"; Upat.op Op.Const ]))
          (fun m ->
            let stk = m "stk" and src = m "src" in
            let in_order i x = equals (nth x 1) (Value.of_int i) in
            if
              List.equal Sint.equal (shape stk) (shape src)
              && List.for_all Fun.id (List.mapi in_order (Ops.src stk))
            then Some src
            else None);
        (* A constant index into a stack is that stack's source. *)
        rule
          (Upat.op Op.Index ~name:"idx" ~allow_any_len:true
             ~src:[ Upat.op Op.Stack ~name:"a"; Upat.cvar "i" ])
          (fun m ->
            let x = index (m "a") [ m "i" ] in
            match List.drop 2 (src (m "idx")) with
            | [] -> Some x
            | rest -> Some (index x rest));
        (* An index into a stack past its first axis indexes each lane, then
           selects. *)
        rule
          (Upat.op Op.Index ~name:"idx" ~allow_any_len:true
             ~src:[ Upat.op Op.Stack ~name:"a"; Upat.var "i" ])
          (fun m ->
            let a = m "a" in
            match List.drop 2 (src (m "idx")) with
            | [] -> None
            | rest ->
                let lane x = index x rest in
                Some (index (replace a ~src:(List.map lane (src a))) [ m "i" ]));
        (* An index of an index is one index. *)
        rule
          (Upat.op Op.Index ~name:"idx2" ~allow_any_len:true
             ~src:[ Upat.op Op.Index ~name:"idx1" ~allow_any_len:true ])
          (fun m ->
            let idx1 = m "idx1" in
            let idxs = List.tl (src idx1) @ List.tl (src (m "idx2")) in
            if List.for_all (fun x -> List.is_empty (shape x)) idxs then
              Some (index (nth idx1 0) idxs)
            else None);
        (* Indexing [index b [i]], with an index for each axis of [i] first, is
           indexing [b] by the element of [i] those select, then by the rest. *)
        rule
          (Upat.op Op.Index ~name:"idx2" ~allow_any_len:true
             ~src:
               [ Upat.op Op.Index ~src:[ Upat.var "buf"; Upat.var "idx1_arg" ] ])
          (fun m ->
            let idx1_arg = m "idx1_arg"
            and idxs = List.drop 1 (src (m "idx2")) in
            let n = ndim idx1_arg in
            if n = 0 || List.compare_length_with idxs n < 0 then None
            else
              let at = index idx1_arg (List.take n idxs) in
              Some (index (m "buf") (at :: List.drop n idxs)));
      ])

(* Phase 1: the most generic folding rules *)

(* The reciprocal overflows only where a power of magnitude at least 1 does, and
   [sqrt] gives -0. and NaN at -0. and -inf, where a half-integer power is +0.
   and +inf. *)
let simplify_pow x c =
  let c = num c and pow x v = pow x (lit v) in
  let h = Value.(c - `Float 0.5) in
  (* A power of weak constants past what can be computed exactly stays one, for
     a commitment to give it a width: its squares would compute it anyway. *)
  let too_large =
    is_const x && weak x
    &&
    match (value x, c) with
    | ((`Int _ | `Bool _) as b), ((`Int _ | `Bool _) as e) ->
        not (exact_power b e)
    | _ -> false
  in
  match c with
  | _ when too_large -> None
  | `Float f when not (Float.is_finite f) -> None
  | _ when Value.(c < zero) && Dtype.is_int (dtype x) -> None
  | _ when Value.(c <= `Float (-1.)) -> Some (pow (reciprocal x) Value.(-c))
  | _ when Value.(c < zero) -> None
  | _ when Value.(c = zero) -> Some (const_v x one)
  | _ when Value.(h < c && `Float (Float.trunc (to_float h) +. 0.5) = c) ->
      let p = mul (pow x h) (sqrt x) in
      if not (Dtype.is_float (dtype x)) then Some p
      else
        let special v r =
          where O.(x <> float v) r (const_like x (`Float (Float.abs v)))
        in
        Some (special Float.neg_infinity (special 0. p))
  | _ when Value.(`Int (to_z c) = c) ->
      let y = pow x Value.(c // of_int 2) in
      Some O.(y * y * if Value.(c % of_int 2 = one) then x else int 1)
  | _ -> None

let fold_bitcast root c =
  let dt = dtype c in
  (* The value is read as [dt] stores it: an integer is mathematical and may not
     fit, so it wraps to the stated width, and a NaN keeps its bits, which a
     conversion would quiet. *)
  let v =
    if Dtype.is_float dt then number (Dtype.const dt (num c))
    else Dtype.truncate dt (num c)
  in
  if loses_byte dt (dtype root) v then None
  else Some (const_v root (Dtype.bitcast dt (dtype root) v))

(* A committed integer holds its type's value, so a fold reads a committed
   operand at its width and writes a committed integer result at its width;
   floats re-round in the mint. A stack folds lane by lane. A shift by a
   negative count has no value, and does not fold; nor does a left shift at no
   width by a count no integer holds, or a power at no width whose exact value
   is too large to compute. *)
let fold_const_alu a =
  let alu args = exec_alu (op a) (dtype a) args in
  let read s =
    match (op s, value s) with
    (* A float constant is its bits: a NaN operand keeps them for a selection or
       a negation to move. *)
    | Op.Cast, (#Dtype.value as v) when Dtype.is_float (dtype s) ->
        Dtype.const (dtype s) v
    | Op.Cast, (#Dtype.value as v) -> (at (dtype s) v :> Dtype.const)
    | _, c -> c
  in
  let defined args =
    match (op a, args) with
    | Op.Pow, [ ((`Int _ | `Bool _) as b); ((`Int _ | `Bool _) as e) ]
      when not (Dtype.mem (dtype a) Dtype.ints) ->
        exact_power b e
    | Op.Shl, [ _; (#Dtype.value as n) ]
      when not (Dtype.mem (dtype a) Dtype.ints) ->
        Value.(n >= zero && n <= of_int max_exact_shift)
    | (Op.Shl | Op.Shr), [ _; (#Dtype.value as n) ] -> Value.(n >= zero)
    | _ -> true
  in
  let stack s = op s = Op.Stack in
  match List.filter stack (src a) with
  | [] ->
      let args = List.map read (src a) in
      if defined args then Some (const_like a (alu args)) else None
  | stacks ->
      let count =
        List.fold_left (fun n s -> max n (List.length (src s))) 0 stacks
      in
      let lane l s = read (if stack s then nth s l else s) in
      let lanes = List.init count (fun l -> List.map (lane l) (src a)) in
      if List.for_all defined lanes then
        Some (consts ~dtype:(dtype a) (List.map alu lanes))
      else None

(* A fold makes a signed constant only where it fits [x]'s type: wrapping it at
   the width would keep the value, but tinygrad, which takes signed overflow to
   be undefined, refuses the fold. Unsigned operations wrap. *)
let fits x (v : Dtype.value) =
  let dt = dtype x in
  (not (Dtype.mem dt Dtype.sints))
  ||
  match v with
  | `Int _ -> Value.(Dtype.min dt <= v && v <= Dtype.max dt)
  | _ -> true

(* Like terms combine into one product where its factor fits the type of [x]:
   [factor_sum x c0 c1] is [x * (c0 + c1)], from [x * c0 + x * c1], and
   [factor_succ x c] is [x * (c + 1)], from [x + x * c]. *)
let factor_sum x c0 c1 =
  if fits x Value.(vmin c0 + vmin c1) then Some O.(x * (c0 + c1)) else None

let factor_succ x c =
  if fits x Value.(vmin c + one) then Some O.(x * (c + int 1)) else None

(* [plus y t] is [Some (y + t')] where [t] is [Some t']. *)
let plus y = Option.map (fun t -> O.(y + t))

(* The [b] with [q = b // div] and [b % div = base % div], if any: recombining
   needs only that congruence. Canonical forms move constants freely, so [q] may
   be merged or shifted. For a positive [div], [(x // c + a) // div] is the
   merged [(x + a * c) // (c * div)], and [(y + k * div) // div] is the shifted
   [y // div + k]. *)
let quotient_base q base div =
  let (q, s), (n, a) = (pop_num q, pop_num base) in
  if op q <> Op.Div || not (is_const (nth q 1)) then None
  else
    let qd = num (nth q 1) in
    let merged =
      if Value.(div > zero) && op n = Op.Div && is_const (nth n 1) then
        let c = num (nth n 1) in
        if Value.(qd = c * div) then
          Some (nth n 0, Value.(a * c), Value.(c * div))
        else None
      else None
    in
    let found =
      match merged with
      | None when Value.(qd = div) -> Some (n, a, div)
      | found -> found
    in
    Option.bind found (fun (n, a, d) ->
        let (x, xa), (p, pa) = (pop_num n, pop_num (nth q 0)) in
        let t = Value.(xa + a - pa) in
        if p != x || Value.(t % d <> zero) then None
        else
          let k = Value.((t // d) - s) in
          Some
            (if Value.(k = zero) then base else sub base (lit Value.(k * div))))

(* A scaled remainder [(base % div) * mul] recombines with a partner, the term
   [q * (div * mul)] for [q] a quotient of some [b] congruent to [base] modulo
   [div]. If [q = b // div], the two make [b * mul], and if [q = (b // div) % d]
   for a positive [d], they make [(b % (div * d)) * mul]. *)
let fold_add_divmod_recombine x =
  let terms = List.mapi (fun i t -> (i, t)) (split_uop x Op.Add) in
  let rest i j =
    List.filter_map
      (fun (k, t) -> if k = i || k = j then None else Some t)
      terms
  in
  terms
  |> List.find_map (fun (i, u) ->
      let md, mul = pop_num ~op:Op.Mul u in
      if op md <> Op.Mod || not (is_const (nth md 1)) then None
      else
        let base = nth md 0 and div = num (nth md 1) in
        terms
        |> List.find_map (fun (j, v) ->
            let q, scale = pop_num ~op:Op.Mul v in
            if i = j || Value.(scale <> div * mul) then None
            else
              let recombine b = Some (usum O.(b * lit mul) (rest i j)) in
              match quotient_base q base div with
              | Some b -> recombine b
              | None when op q = Op.Mod && is_const (nth q 1) ->
                  let d = num (nth q 1) in
                  if Value.(d <= zero) then None
                  else
                    Option.bind
                      (quotient_base (nth q 0) base div)
                      (fun b -> recombine O.(b % lit Value.(div * d)))
              | None -> None))

(* An invalid value poisons what is computed from it: operations move inside its
   gate, so that it reaches the load or store and folds there. [symbolic_simple]
   runs these rules first, so that [0 * x], with [x] maybe invalid, does not
   become [0]. *)
let invalid_pat = Upat.op Op.Const ~arg:(Const `Invalid) ~name:"i"
let invalid_gate = Upat.(where (var "cond") (var "x") invalid_pat)

(* A constant is spelled bare, with no width, or cast to one, alone or in a
   stack. The invalid value has no width and is bare in either. *)
let bare_const = Upat.(any [ op Op.Const; op Op.Stack ~each:(op Op.Const) ])

let casted_const =
  let p = Upat.(op Op.Cast ~src:[ op Op.Const ]) in
  Upat.(
    any [ p; op Op.Stack ~each:(any [ p; op Op.Const ~arg:(Const `Invalid) ]) ])

(* The clauses of the gate on a reduction's operand that read none of its ranges
   invalidate every lane at once, and gate the reduction instead. Those that
   read its ranges invalidate single lanes, which hold the reduction's
   identity. *)
let lift_reduce_gate red cond x i =
  match arg red with
  | Reduce { num_axes = 0; op = rop } -> (
      let ranges = List.tl (src red) in
      let in_reduce c =
        let crs = Ops.ranges c in
        List.exists
          (fun r ->
            List.exists
              (fun rr -> Nodes.mem rr crs)
              (Nodes.to_list (Ops.ranges r)))
          ranges
      in
      let keep, lift = List.partition in_reduce (split_uop cond Op.And) in
      let identity () = const_like x (identity_element rop (dtype red)) in
      let inner =
        match keep with
        | [] -> x
        | k :: ks -> where (uprod k ks) x (identity ())
      in
      let ret = replace red ~src:(inner :: ranges) in
      match lift with
      | [] -> Some ret
      | l :: ls -> Some (where (uprod l ls) ret i))
  | _ -> None

let unary_or_cast = Op.Set.union Op.Set.unary (ops [ Op.Cast; Op.Bitcast ])

(* Where an access reaches nothing: an invalid index, or, where lanes have
   merged, a shrink at one. *)
let nowhere =
  Upat.v
    ~op:(ops [ Op.Index; Op.Shrink ])
    ~src:[ Upat.wild; invalid_pat ] ~allow_any_len:true ()
  |> Upat.or_casted

(* The effects that [srcs] wait for, the last of each chain. Those that made a
   state of storage that [srcs] read are there as that state: listed apart, they
   would be read as writers of the storage that what follows names. *)
let awaited srcs =
  let silent = ops [ Op.Range; Op.Noop; Op.Stack; Op.After ] in
  let is_void u = dtype u = Dtype.Void && op u <> Op.Range in
  let is_effect u = is_void u && not (Op.Set.mem (op u) silent) in
  let is_state u =
    op u = Op.After
    && addrspace u = Some Dtype.Global
    && List.for_all is_void (List.tl (src u))
  in
  let seen = Tbl.create 16 and found = ref [] in
  let rec visit u =
    if not (Tbl.mem seen u) then begin
      Tbl.replace seen u ();
      if is_effect u || is_state u then found := u :: !found
      else List.iter visit (src_without_body u)
    end
  in
  List.iter visit srcs;
  List.rev !found

(* Where [srcs] are read: after the effects they wait for, in the trips they run
   in. Their loads are no part of it: what waited for them would keep them in
   the kernel. *)
let place srcs =
  awaited srcs @ List.concat_map (fun s -> Nodes.to_list (ranges s)) srcs

(* [deps] without the trips that an effect among them runs in. *)
let without_implied deps =
  let is_implied r =
    List.exists (fun e -> op e <> Op.Range && Nodes.mem r (ranges e)) deps
  in
  List.filter (Fun.negate is_implied) deps

let no_op_at place = after (v Op.Noop) (without_implied (dedup_nodes place))
let idle srcs = no_op_at (place srcs)

(* Whether [u] does nothing: a no-op, or the group of no effects. *)
let is_nothing u =
  match (op u, src u) with Op.Noop, _ | Op.Stack, [] -> true | _ -> false

(* What [u] waits for, if it does nothing: a no-op, or a group of them. *)
let rec idle_deps u =
  match (op u, src u) with
  | Op.Noop, _ | Op.Stack, [] -> Some []
  | Op.After, n :: deps when op n = Op.Noop -> Some deps
  | Op.After, n :: us when is_nothing n ->
      let deps = List.filter_map idle_deps us in
      if List.compare_lengths deps us = 0 then Some (List.concat deps) else None
  | _ -> None

(* The end [e] of a no-op after [deps], over those alone of its ranges that an
   effect it waits for runs in: the loop of another does nothing. *)
let dead_end e deps =
  let closed = closed_ranges e in
  let is_outside s = not (List.memq s closed) in
  let deps = List.filter is_outside (deps @ place (List.tl (src e))) in
  let left = no_op_at deps in
  match List.filter (fun r -> Nodes.mem r (ranges left)) closed with
  | [] -> Some left
  | used when List.compare_lengths used closed = 0 -> None
  | used -> Some (end_ left used)

let pm_data_invalid =
  pm (fun () ->
      [
        (* A stack of invalid lanes is one invalid value, expanded to its
           width. *)
        rule (Upat.broadcast ~name:"s" invalid_pat) (fun m ->
            match src (m "s") with
            | [] -> None
            | i :: _ -> Some (expand i (shape (m "s"))));
        rule (Upat.v ~op:unary_or_cast ~src:[ invalid_pat ] ()) (fun m ->
            Some (m "i"));
        rule (Upat.v ~op:unary_or_cast ~src:[ invalid_gate ] ~name:"op" ())
          (fun m ->
            Some (where (m "cond") (replace (m "op") ~src:[ m "x" ]) (m "i")));
        (* A binary operation moves inside its operand's gate. *)
        rule
          (Upat.v ~op:Op.Set.binary
             ~src:[ invalid_gate; Upat.var "y" ]
             ~name:"alu" ())
          (fun m ->
            Some
              (where (m "cond") (alu (m "x") (op (m "alu")) [ m "y" ]) (m "i")));
        rule
          (Upat.v ~op:Op.Set.binary
             ~src:[ Upat.var "y"; invalid_gate ]
             ~name:"alu" ())
          (fun m ->
            Some
              (where (m "cond") (alu (m "y") (op (m "alu")) [ m "x" ]) (m "i")));
        rule
          (Upat.v
             ~op:(Op.Set.diff Op.Set.binary Op.Set.comparison)
             ~perm:[ invalid_pat; Upat.wild ] ())
          (fun m -> Some (m "i"));
        (* A multiply-add moves inside the gate of each operand in turn, and an
           invalid operand makes it invalid, as a binary operation. *)
        rule
          (Upat.v ~op:(ops [ Op.Mulacc ]) ~name:"alu" ())
          (fun m ->
            let a = m "alu" in
            let gated s = op s = Op.Where && is_invalid (nth s 2) in
            match List.find_opt (fun s -> is_invalid s || gated s) (src a) with
            | None -> None
            | Some s when is_invalid s -> Some s
            | Some g ->
                let inner s = if s == g then nth g 1 else s in
                Some
                  (where (nth g 0)
                     (replace a ~src:(List.map inner (src a)))
                     (nth g 2)));
        rule (Upat.reduce ~name:"red" ~allow_any_len:true invalid_gate [])
          (fun m -> lift_reduce_gate (m "red") (m "cond") (m "x") (m "i"));
        (* An invalid condition makes the selection invalid, and a gated
           condition lifts its gate out. *)
        rule Upat.(where invalid_pat wild wild) (fun m -> Some (m "i"));
        rule
          Upat.(where invalid_gate (var "a") (var "b"))
          (fun m ->
            Some (where (m "cond") (where (m "x") (m "a") (m "b")) (m "i")));
        (* [where c invalid v] is [where (not c) v invalid]. *)
        rule
          Upat.(where (var "cond") invalid_pat (var "val"))
          (fun m ->
            let v = m "val" and i = m "i" in
            Some
              (if is_invalid v then i else where (logical_not (m "cond")) v i));
        (* A gated branch lifts its gate out: [where a (where g x invalid) c] is
           [where (not a lor g) (where a x c) invalid], and the false branch
           alike. *)
        rule
          Upat.(where (var "a") invalid_gate (var "c"))
          (fun m ->
            let a = m "a" and c = m "c" in
            if is_invalid c then None
            else
              Some
                (where
                   O.(logical_not a lor m "cond")
                   (where a (m "x") c)
                   (m "i")));
        rule
          Upat.(where (var "a") (var "b") invalid_gate)
          (fun m ->
            let a = m "a" and b = m "b" in
            if is_invalid b then None
            else Some (where O.(a lor m "cond") (where a b (m "x")) (m "i")));
        (* A store of an invalid value, or to an invalid index, does nothing,
           and a load from one is its alternative, or 0. *)
        rule
          (Upat.op Op.Store ~name:"x" ~src:[ Upat.wild; invalid_pat ])
          (fun m -> Some (idle (src (m "x"))));
        rule
          (Upat.op Op.Store ~name:"x" ~src:[ nowhere; Upat.wild ])
          (fun m -> Some (idle (src (m "x"))));
        (* The end of nothing is what it and its length wait for, and nothing
           waits for nothing. *)
        rule (Upat.op Op.End ~name:"x") (fun m ->
            Option.bind (idle_deps (nth (m "x") 0)) (dead_end (m "x")));
        rule (Upat.op Op.After ~name:"x") (fun m ->
            let x = m "x" in
            let deps = List.tl (src x) in
            if not (List.exists is_nothing deps) then None
            else
              let deps = List.filter (Fun.negate is_nothing) deps in
              Some (after (nth x 0) deps));
        rule (Upat.op Op.Load ~allow_any_len:true ~name:"x" ~src:[ nowhere ])
          (fun m ->
            let x = m "x" in
            Some
              (match src x with
              | _ :: alt :: _ -> alt
              | _ -> vconst_like x (`Int Bigint.zero)));
      ])

let in_shape_of w u =
  if equal_shape (shape u) (shape w) then u else expand u (shape w)

(* A selection by a constant is the branch it picks; a weak branch picked by a
   committed selection is committed to the selection's type. *)
let fold_const_where gate c0 c1 w =
  let ret = if Value.to_bool (num gate) then c0 else c1 in
  in_shape_of w (if weak ret && not (weak w) then ccast ret (dtype w) else ret)

(* A scalar computed from values ordered after effects is computed from the
   values, after the effects: a fold of the computation, such as [x * 0] to [0],
   would drop them. A selection of an invalid value stays. *)
let lift_value_after x =
  let afters = List.filter (fun s -> op s = Op.After) (src x) in
  let value a =
    Op.Set.mem (op (nth a 0)) Op.Set.alu || addrspace (nth a 0) = Some Dtype.Alu
  in
  if shape x <> [] || is_invalid (List.nth (src x) (List.length (src x) - 1))
  then None
  else if not (List.for_all value afters) then None
  else
    let unwrap s = if op s = Op.After then nth s 0 else s in
    let deps =
      dedup_nodes (List.concat_map (fun a -> List.tl (src a)) afters)
    in
    Some (after (replace x ~src:(List.map unwrap (src x))) deps)

(* The number that the integer [u] is, in every lane, by its bounds. *)
let known u = if Value.(vmin u = vmax u) then Some (vmin u) else None

(* [y] and the bits of it that [u] keeps, where [u] only clears the others: [y
   land c], or a conversion to fewer bits, unsigned, and back. *)
let clearing u =
  let kept c = Value.to_z (at (dtype u) c) in
  match (op u, src u) with
  | Op.And, [ a; b ] -> (
      match (known a, known b) with
      | _, Some c -> Some (a, kept c)
      | Some c, None -> Some (b, kept c)
      | None, None -> None)
  | Op.Cast, [ n ] when op n = Op.Cast && Dtype.is_unsigned (dtype n) ->
      let y = nth n 0 in
      if Dtype.equal (dtype y) (dtype u) then
        Some (y, low_bits (Dtype.bitsize (dtype n)))
      else None
  | _ -> None

(* [u] without the operation that only clears bits, where none of them is set in
   the operand, by its bounds, and [read] by what reads [u]. *)
let uncleared ?(read = Bigint.minus_one) u =
  let settable y =
    if Value.(vmin y < zero) then Bigint.minus_one
    else low_bits (Bigint.numbits (Value.to_z (vmax y)))
  in
  match clearing u with
  | Some (y, kept) ->
      let lost = Bigint.(logand (logand read (settable y)) (lognot kept)) in
      if Bigint.equal lost Bigint.zero then
        Some (in_shape_of u (if weak y then ccast y (dtype u) else y))
      else None
  | None -> None

(* The bits of its first operand that [u] reads, where it drops some: those a
   shift by a constant moves out, or those a narrower type lacks. *)
let bits_read u =
  let x = nth u 0 in
  let w = Dtype.bitsize (dtype x) in
  let by_count f =
    match known (nth u 1) with
    | Some k when Value.(zero <= k && k < of_int w) ->
        Some (f (Bigint.to_int (Value.to_z k)))
    | _ -> None
  in
  match op u with
  | Op.Shr -> by_count (fun k -> Bigint.lognot (low_bits k))
  (* A weak integer has no top bits to drop. *)
  | _ when not (Dtype.mem (dtype x) Dtype.ints) -> None
  | Op.Shl -> by_count (fun k -> low_bits (w - k))
  | Op.Cast when Dtype.bitsize (dtype u) < w ->
      Some (low_bits (Dtype.bitsize (dtype u)))
  | _ -> None

let symbolic_simple =
  Pattern_matcher.concat
    [
      pm_data_invalid;
      pm (fun () ->
          [
            rule
              (Upat.v
                 ~op:(Op.Set.union Op.Set.alu (ops [ Op.Cast ]))
                 ~early_reject:[ Op.After ] ~name:"x" ())
              (fun m -> lift_value_after (m "x"));
            (* Self folding *)
            (* A float [x + 0] is [x] only for -0., since [-0. + +0.] is +0. *)
            rule
              (Upat.v
                 ~op:(ops [ Op.Add; Op.Xor; Op.Or ])
                 ~perm:Upat.[ var "x"; named "c" (int 0) ]
                 ~name:"a" ())
              (fun m ->
                let a = m "a" in
                let negative_zero =
                  match value (m "c") with
                  | `Float z -> Float.sign_bit z
                  | _ -> false
                in
                if
                  op a = Op.Add && Dtype.is_float (dtype a) && not negative_zero
                then None
                else Some (m "x"));
            rule
              (Upat.v
                 ~op:(ops [ Op.Shl; Op.Shr ])
                 ~src:Upat.[ var "x"; int 0 ]
                 ())
              (fun m -> Some (m "x"));
            rule Upat.(var "x" * int 1) (fun m -> Some (m "x"));
            (* [x // x] is 1, but for a committed [x] at 0, where it is 0; a
               weak [x] is assumed not 0. *)
            rule
              Upat.(var "x" // var "x")
              (fun m ->
                let x = m "x" in
                if (not (weak x)) && Value.(vmin x <= zero && zero <= vmax x)
                then None
                else Some (const_v x one));
            rule
              (Upat.v
                 ~op:(ops [ Op.Div; Op.Truncdiv ])
                 ~src:Upat.[ var "x"; int 1 ]
                 ())
              (fun m -> Some (m "x"));
            rule
              Upat.(var ~dtype:signed "x" // int (-1))
              (fun m -> Some (neg (m "x")));
            (* [(x lxor y) lxor y] is [x] for a weak [y]: a committed [y] would
               commit a weak [x]. *)
            rule
              Upat.(var "x" lxor var ~dtype:[ Dtype.Weak_int ] "y" lxor var "y")
              (fun m -> Some (m "x"));
            (* [(x % y) % y] is the inner [x % y]. *)
            rule
              Upat.(named "base" (wild % var "y") % var "y")
              (fun m -> Some (m "base"));
            (* Variations of [x % c + (x // c) * c = x]. *)
            rule (Upat.op Op.Add ~dtype:[ Dtype.Weak_int ] ~name:"x") (fun m ->
                fold_add_divmod_recombine (m "x"));
            (* A constant that decides takes the lanes of what it decides. *)
            rule
              Upat.(named "b" (var ~dtype:boolean "x" land cvar "c"))
              (fun m ->
                Some
                  (if Value.to_bool (num (m "c")) then m "x"
                   else in_shape_of (m "b") (m "c")));
            rule
              Upat.(named "b" (var ~dtype:boolean "x" lor cvar "c"))
              (fun m ->
                Some
                  (if Value.to_bool (num (m "c")) then
                     in_shape_of (m "b") (m "c")
                   else m "x"));
            rule
              Upat.(
                eq (var ~dtype:boolean "x") (const ~dtype:boolean (`Bool true)))
              (fun m -> Some (m "x"));
            rule
              (Upat.v ~op:Op.Set.idempotent ~src:Upat.[ var "x"; var "x" ] ())
              (fun m -> Some (m "x"));
            rule
              Upat.(logical_not (logical_not (var ~dtype:boolean "x")))
              (fun m -> Some (m "x"));
            rule
              Upat.(
                where (var ~dtype:boolean "x")
                  (const ~dtype:boolean (`Bool true))
                  (const ~dtype:boolean (`Bool false)))
              (fun m -> Some (m "x"));
            rule
              Upat.(
                where (var ~dtype:boolean "x")
                  (const ~dtype:boolean (`Bool false))
                  (const ~dtype:boolean (`Bool true)))
              (fun m -> Some (logical_not (m "x")));
            (* A boolean cast to an integer is 1 or 0, so its equality to a
               constant is the boolean, its negation, or false. *)
            rule
              Upat.(
                eq
                  (f ~dtype:int_like (var ~dtype:boolean "x") Op.Cast)
                  (cvar "c"))
              (fun m ->
                let x = m "x" and c = m "c" in
                Some
                  (if equals c zero then logical_not x
                   else if equals c one then x
                   else const_like x (`Bool false)));
            rule
              Upat.(trunc (var ~dtype:int_or_bool "x"))
              (fun m -> Some (m "x"));
            (* Zero folding *)
            rule
              Upat.(var "x" < var "x")
              (fun m ->
                Some (const_like ~dtype:Dtype.Bool (m "x") (`Bool false)));
            rule Upat.(var "x" % var "x") (fun m -> Some (const_v (m "x") zero));
            rule
              Upat.(var "x" lxor var "x")
              (fun m -> Some (const_v (m "x") zero));
            rule
              Upat.(var "x" land int 0)
              (fun m -> Some (const_v (m "x") zero));
            (* What only clears bits is its operand, where they are clear
               already or its reader drops them. *)
            rule
              (Upat.v
                 ~op:(ops [ Op.And; Op.Cast ])
                 ~dtype:int_like ~name:"u" ())
              (fun m -> uncleared (m "u"));
            rule
              (Upat.v
                 ~op:(ops [ Op.Shl; Op.Shr; Op.Cast ])
                 ~dtype:int_like ~name:"u" ())
              (fun m ->
                let u = m "u" in
                let x = nth u 0 in
                let without read =
                  let of_operand y = replace u ~src:(y :: List.tl (src u)) in
                  Option.map of_operand (uncleared ~read x)
                in
                Option.bind (bits_read u) without);
            (* [x = x] is true for integers and booleans. *)
            rule
              Upat.(eq (var ~dtype:int_or_bool "x") (var "x"))
              (fun m ->
                Some (const_like ~dtype:Dtype.Bool (m "x") (`Bool true)));
            (* Constant folding *)
            (* A cast of a constant is the constant of the cast's type. *)
            rule
              (Upat.op Op.Cast ~dtype:Dtype.all ~name:"root"
                 ~src:[ Upat.cvar "c" ])
              (fun m ->
                let root = m "root" in
                match value (m "c") with
                | #Dtype.value as v when not (convertible (dtype root) v) ->
                    None
                | c -> Some (const_like root c));
            (* Two casts of a constant are one, the inner one read at its
               width. *)
            rule
              (Upat.op Op.Cast ~dtype:Dtype.all ~name:"root"
                 ~src:
                   [
                     Upat.op Op.Cast ~dtype:Dtype.all ~name:"inner"
                       ~src:[ Upat.op Op.Const ];
                   ])
              (fun m ->
                let root = m "root" in
                let v = at (dtype (m "inner")) (num (m "inner")) in
                if convertible (dtype root) v then Some (const_v root v)
                else None);
            (* One rule per spelling: bare constants have no width, cast ones
               compute at the width they state, and a mix commits the bare ones
               to the promoted type. Threefry of constants folds through its
               decomposition. *)
            rule
              (Upat.v
                 ~op:(Op.Set.diff Op.Set.alu (ops [ Op.Threefry ]))
                 ~each:bare_const ~name:"a" ())
              (fun m -> fold_const_alu (m "a"));
            rule
              (Upat.v
                 ~op:(Op.Set.diff Op.Set.alu (ops [ Op.Threefry ]))
                 ~each:casted_const ~name:"a" ())
              (fun m -> fold_const_alu (m "a"));
            rule
              (Upat.v
                 ~op:(Op.Set.diff Op.Set.binary (ops [ Op.Threefry ]))
                 ~perm:[ casted_const; bare_const ]
                 ~name:"a" ())
              (fun m ->
                let a = m "a" in
                let dt = promo_dtype (src a) in
                let commit s = if weak s then ccast s dt else s in
                if is_number a 1 && weak (nth a 1) then fold_const_alu a
                else if is_weak dt then None
                else Some (replace a ~src:(List.map commit (src a))));
          ]
          (* [(x o c1) o c2] is [x o (c1 o c2)] for an associative [o], where
             the constant it makes fits; sums, products and maxima for integers
             only: in floats each step rounds, and a maximum keeps a NaN only as
             its first operand. *)
          @ List.map
              (fun o ->
                let dtype =
                  if o = Op.Add || o = Op.Mul || o = Op.Max then
                    Some int_or_bool
                  else None
                in
                let x = Upat.var ?dtype "x" in
                rule
                  Upat.(alu (alu x o [ cvar "c1" ]) o [ cvar "c2" ])
                  (fun m ->
                    let bound c = (vmin (m c) :> Dtype.const) in
                    let fit =
                      match
                        exec_alu o Dtype.Weak_int [ bound "c1"; bound "c2" ]
                      with
                      | #Dtype.value as v -> fits (m "x") v
                      | _ -> true
                    in
                    if fit then
                      Some (alu (m "x") o [ alu (m "c1") o [ m "c2" ] ])
                    else None))
              (Op.Set.to_list Op.Set.associative)
          @ [
              (* A boolean product is [land], and a boolean sum or maximum
                 [lor], before the rules for numbers rewrite them. *)
              rule
                Upat.(var ~dtype:boolean "x" * var ~dtype:boolean "y")
                (fun m -> Some O.(m "x" land m "y"));
              rule
                Upat.(var ~dtype:boolean "x" + var ~dtype:boolean "y")
                (fun m -> Some O.(m "x" lor m "y"));
              rule
                Upat.(maximum (var ~dtype:boolean "x") (var ~dtype:boolean "y"))
                (fun m -> Some O.(m "x" lor m "y"));
              (* Div rules *)
              rule
                Upat.(cvar ~arg:(`Int Bigint.zero) "x" / int 0)
                (fun m -> Some (const_like (m "x") (`Float Dtype.nan)));
              (* [x * 0] is 0 for integers and booleans: a float product by zero
                 is NaN at an infinity or a NaN, and -0. at a negative [x]. *)
              rule
                Upat.(var ~dtype:int_or_bool "x" * int 0)
                (fun m -> Some (const_v (m "x") zero));
              (* Cast/bitcast *)
              rule
                (Upat.v ~op:(ops [ Op.Cast; Op.Bitcast ]) ~name:"root" ())
                (fun m ->
                  let root = m "root" in
                  if Dtype.equal (dtype root) (dtype (nth root 0)) then
                    Some (nth root 0)
                  else None);
              (* A bitcast reads its operand at the width it states, which a
                 weak constant lacks: the only bare constant it folds is a
                 boolean. *)
              rule
                (Upat.op Op.Bitcast ~name:"root"
                   ~src:
                     [
                       Upat.(
                         any
                           [
                             op Op.Const ~dtype:boolean ~name:"c";
                             op Op.Cast ~src:[ op Op.Const ] ~name:"c";
                           ]);
                     ])
                (fun m -> fold_bitcast (m "root") (m "c"));
              (* [cast (cast x a) b] is [x] when [x] is of type [b] and [a]
                 holds every value of [b]. *)
              rule
                Upat.(f ~name:"b" (f ~name:"a" (var "x") Op.Cast) Op.Cast)
                (fun m ->
                  let x = m "x" and b = dtype (m "b") in
                  if
                    Dtype.equal (dtype x) b
                    && Dtype.can_lossless_cast b (dtype (m "a"))
                  then Some x
                  else None);
              (* Two bitcasts are one. *)
              rule
                (Upat.op Op.Bitcast ~name:"b"
                   ~src:[ Upat.bitcast (Upat.var "x") ])
                (fun m -> Some (bitcast (m "x") (dtype (m "b"))));
              rule
                Upat.(cast (var "x") Dtype.Bool)
                (fun m -> Some O.(m "x" <> int 0));
              (* Pow *)
              rule
                Upat.(alu (var "x") Op.Pow [ cvar "c" ])
                (fun m -> simplify_pow (m "x") (m "c"));
              (* [c ** x] for a positive constant [c], and [1 ** x], which is 1
                 of the power's type at every [x], NaN included. *)
              rule
                Upat.(named "p" (alu (cvar "c") Op.Pow [ var "x" ]))
                (fun m ->
                  let cv = num (m "c") in
                  if Value.(cv = one) then Some (const_v (m "p") one)
                  else if
                    Value.(cv > zero && cv < `Float Float.infinity)
                    && Dtype.is_float (dtype (m "x"))
                  then
                    let log2c =
                      exec_alu ~truncate_output:false Op.Log2 Float64
                        [ (cv :> Dtype.const) ]
                    in
                    Some
                      (exp2 O.(m "x" * float (Value.to_float (as_value log2c))))
                  else None);
              (* A uint64 packed from two uint32 halves, as threefry does, and
                 unpacked. *)
              rule
                Upat.(
                  cast
                    ((v ~dtype:[ Dtype.Uint64 ] () lsl int 32)
                    lor cast (var ~dtype:[ Dtype.Uint32 ] "y") Dtype.Uint64)
                    Dtype.Uint32)
                (fun m -> Some (m "y"));
              rule
                Upat.(
                  ((var ~dtype:[ Dtype.Uint64 ] "x" lsl int 32)
                  lor cast (v ~dtype:[ Dtype.Uint32 ] ()) Dtype.Uint64)
                  lsr int 32)
                (fun m -> Some (cast (cast (m "x") Dtype.Uint32) Dtype.Uint64));
              (* Selections *)
              (* A selection between equal values is that value, and one by a
                 constant the branch it picks. *)
              rule
                Upat.(named "w" (where wild (var "val") (var "val")))
                (fun m -> Some (in_shape_of (m "w") (m "val")));
              rule
                Upat.(named "w" (where (cvar "gate") (var "c0") (var "c1")))
                (fun m ->
                  Some (fold_const_where (m "gate") (m "c0") (m "c1") (m "w")));
              (* A comparison, division, remainder or variable whose bounds meet
                 is that constant. *)
              rule
                (Upat.v
                   ~op:
                     (ops
                        [
                          Op.Cmplt;
                          Op.Cmpeq;
                          Op.Div;
                          Op.Mod;
                          Op.Truncdiv;
                          Op.Truncmod;
                          Op.Param;
                          Op.Extern;
                          Op.Special;
                        ])
                   ~name:"x" ())
                (fun m ->
                  let x = m "x" in
                  if
                    (not (Dtype.equal (dtype x) Dtype.Void))
                    && Value.(vmin x = vmax x)
                  then Some (const_v x (vmin x))
                  else None);
              (* An end or a reduction closes only the ranges that are left: a
                 loop of one trip around a call is that call. *)
              range_of_one_value;
              rule
                (Upat.v ~op:(ops [ Op.End; Op.Reduce ]) ~name:"x" ())
                (fun m ->
                  let x = m "x" in
                  let ranged =
                    List.filter (Fun.negate is_literal) (List.tl (src x))
                  in
                  Some (replace x ~src:(nth x 0 :: ranged)));
            ]);
      mop_cleanup;
    ]

(* Phase 2: rules that match deeper *)

(* Write [x] as [d * y + p], with [d] the greatest common divisor of the
   coefficients other than 1 and [p] the terms of coefficient 1. Then [x < c] is
   [y < ceildiv (c - p) d], which folds when that bound is the same at [p]'s
   least and greatest values. *)
let lt_folding x c =
  let coefficient u =
    let u, f = pop_const ~op:Op.Mul u in
    (u, Value.to_z (as_value f))
  in
  let p, np =
    List.partition
      (fun (_, f) -> Bigint.equal f Bigint.one)
      (List.map coefficient (split_uop x Op.Add))
  in
  let d = List.fold_left (fun d (_, f) -> Bigint.gcd d f) Bigint.zero np in
  let bound f =
    let s = List.fold_left (fun s (u, _) -> Value.(s + f u)) zero p in
    Bigint.ceildiv (Bigint.sub c (Value.to_z s)) d
  in
  match np with
  | (n, f) :: ns when Bigint.gt d Bigint.one ->
      let t = bound vmin in
      if not (Bigint.equal t (bound vmax)) then None
      else
        let term (u, f) = O.(u * lit (`Int (Bigint.floordiv f d))) in
        Some O.(usum (term (n, f)) (List.map term ns) < lit (`Int t))
  | _ -> None

(* For integers, [a0 * x0 + a1 * x1 + ... > 0] is [x0 + x1 + ... > 0] when each
   [xi >= 0] and each [ai > 0]: [canonicalize_simplex x] is that sum, when [x]
   has a coefficient to drop. A coefficient is a product's last source. *)
let canonicalize_simplex x =
  let strip u =
    if op u = Op.Mul && is_const (nth u 1) && Value.(num (nth u 1) > zero) then
      (true, nth u 0)
    else (false, u)
  in
  let terms = List.map strip (split_uop x Op.Add) in
  let atom (_, u) =
    Op.Set.mem (op u) Op.Set.irreducible && Value.(vmin u >= zero)
  in
  if List.for_all atom terms && List.exists fst terms then
    Some (sum_of (List.map snd terms))
  else None

let commutative =
  pm (fun () ->
      [
        (* A commutative weak integer operation orders its operands. It can keep
           vector arithmetic from merging when it flips only some lanes. *)
        rule
          (Upat.v ~op:Op.Set.commutative ~dtype:[ Dtype.Weak_int ] ~name:"x" ())
          (fun m ->
            let x = m "x" in
            if compare_structure (nth x 1) (nth x 0) < 0 then
              Some (replace x ~src:(List.rev (src x)))
            else None);
      ])

(* The operand C leaves [u] undefined for some values of: a float converted to
   an integer, outside the integer's range. *)
let partial_operand u =
  match op u with
  | Op.Cast when Dtype.is_int (dtype u) && Dtype.is_float (dtype (nth u 0)) ->
      Some (nth u 0)
  | _ -> None

let partial_ops = Op.[ Cast ]

(* Whether [u] holds an undefined-prone operation whose operand reads [cond]: a
   selection by [cond] may be its guard. *)
let guards_partial cond u =
  op_in_backward_slice_with_self ~calls:Skip u partial_ops
  && List.exists
       (fun n ->
         match partial_operand n with
         | Some o -> reaches ~calls:Skip o cond
         | None -> false)
       (toposort ~calls:Skip u)

(* [u], or the branch it picks where it is a selection by [cond] and [cond] is
   [b]. *)
let picked cond b u =
  match (op u, src u) with
  | Op.Where, [ c; t; f ] when c == cond -> fold_const_where (bool b) t f u
  | _ -> u

(* In [where cond t f], [cond] is true within [t] and false within [f]. *)
let fold_where_closure cond t f =
  let t' = picked cond true t and f' = picked cond false f in
  if not (Dtype.equal (dtype cond) Dtype.Bool) then None
  else if
    (* A constant condition, broadcast or not, assumes nothing: the same node is
       every other use of that constant. *)
    is_const (base cond)
  then None
  else if t' != t || f' != f then
    (* Whatever they read: a branch takes its selection's place, and no address
       changes. *)
    Some (where cond t' f')
  else if
    (* The gates of accesses belong to the rules of valids and of coalesced
       stores. Asked before the search below, which walks the branches. *)
    List.exists reaches_access [ cond; t; f ]
  then None
  else if not (reaches ~calls:Enter t cond || reaches ~calls:Enter f cond) then
    None
  else if
    (* A conversion that the selection keeps from an operand it is undefined for
       stays guarded: C computes it in every lane of a vector, and a selection
       of vectors keeps an undefined lane it discards. *)
    guards_partial cond t || guards_partial cond f
  then None
  else
    let assume b u = assuming u [ (cond, const_like cond (`Bool b)) ] in
    let t' = assume true t and f' = assume false f in
    if t' == t && f' == f then None else Some (where cond t' f')

let both_const u0 u1 = is_const u0 && is_const u1

(* The nodes an after waits on directly; it waits on any other through its
   sources. *)
let waited_on =
  Op.Set.union Op.Set.effectful
    (ops [ Op.Range; Op.End; Op.Backedge; Op.Linear; Op.Stage; Op.Load ])

let symbolic =
  Pattern_matcher.concat
    [
      symbolic_simple;
      commutative;
      pm (fun () ->
          [
            (* Boolean algebra *)
            (* [(not x lor y) land x] is [y land x]. *)
            rule
              Upat.(
                logical_not (var ~dtype:boolean "x") lor var "y" land var "x")
              (fun m -> Some O.(m "y" land m "x"));
            rule
              Upat.(
                var ~dtype:boolean "x" lor logical_not (var ~dtype:boolean "x"))
              (fun m -> Some (const_like (m "x") (`Bool true)));
            (* Combine terms *)
            (* Like terms combine for integers: in floats each product and sum
               rounds. *)
            rule
              Upat.(
                (var ~dtype:int_like "x" * cvar "c0") + (var "x" * cvar "c1"))
              (fun m -> factor_sum (m "x") (m "c0") (m "c1"));
            rule
              Upat.(
                var "y"
                + (var ~dtype:int_like "x" * cvar "c0")
                + (var "x" * cvar "c1"))
              (fun m -> plus (m "y") (factor_sum (m "x") (m "c0") (m "c1")));
            rule
              Upat.(var ~dtype:int_like "x" + (var "x" * cvar "c"))
              (fun m -> factor_succ (m "x") (m "c"));
            rule
              Upat.(var "y" + var ~dtype:int_like "x" + (var "x" * cvar "c"))
              (fun m -> plus (m "y") (factor_succ (m "x") (m "c")));
            rule
              Upat.(var "y" + (var ~dtype:int_like "x" * cvar "c") + var "x")
              (fun m -> plus (m "y") (factor_succ (m "x") (m "c")));
            rule Upat.(var "x" + var "x") (fun m -> Some O.(m "x" * int 2));
            rule
              Upat.(named "a" (var "y" + var ~dtype:int_like "x" + var "x"))
              (fun m ->
                let a = m "a" and x = m "x" in
                let two v = Value.(of_int 2 * v) in
                if fits a (two (vmin x)) && fits a (two (vmax x)) then
                  Some O.(m "y" + (x * int 2))
                else None);
            rule
              Upat.(cvar "y" * (var ~dtype:[ Dtype.Weak_int ] "x" + cvar "c"))
              (fun m ->
                let y = m "y" in
                Some O.((y * m "x") + (y * m "c")));
            (* Selections *)
            rule
              Upat.(
                where
                  (logical_not (var ~dtype:boolean "cond"))
                  (var "t") (var "f"))
              (fun m ->
                let f = m "f" in
                if is_invalid f then None else Some (where (m "cond") f (m "t")));
            (* Within [where cond t f], [cond] folds to true in [t] and false in
               [f]. *)
            rule
              Upat.(where (var ~dtype:boolean "cond") (var "t") (var "f"))
              (fun m -> fold_where_closure (m "cond") (m "t") (m "f"));
            rule
              Upat.(where (var "gate") (var "x") (int 0) <> int 0)
              (fun m -> Some O.(m "gate" land (m "x" <> int 0)));
            (* [where a (where b c d) d] is [where (a land b) c d]. *)
            rule
              Upat.(
                where (var "a") (where (var "b") (var "c") (var "d")) (var "d"))
              (fun m -> Some (where O.(m "a" land m "b") (m "c") (m "d")));
            (* [where a (where b c d) c] is [where (a land not b) d c]. *)
            rule
              Upat.(
                where (var "a") (where (var "b") (var "c") (var "d")) (var "c"))
              (fun m ->
                Some (where O.(m "a" land logical_not (m "b")) (m "d") (m "c")));
            (* [where a c (where b c d)] is [where (a lor b) c d]. *)
            rule
              Upat.(
                where (var "a") (var "c") (where (var "b") (var "c") (var "d")))
              (fun m -> Some (where O.(m "a" lor m "b") (m "c") (m "d")));
            (* An operation on two selections by one condition is the selection
               of the operations on their branches, where one pair of branches
               is constant. *)
            rule
              (Upat.v ~op:Op.Set.binary ~name:"alu"
                 ~src:
                   Upat.
                     [
                       where (var "c") (var "t") (var "f");
                       where (var "c") (var "tt") (var "ff");
                     ]
                 ())
              (fun m ->
                let o = op (m "alu")
                and t = m "t"
                and tt = m "tt"
                and f = m "f"
                and ff = m "ff" in
                if both_const t tt || both_const f ff then
                  Some (where (m "c") (alu t o [ tt ]) (alu f o [ ff ]))
                else None);
            (* The same as the last two terms of an integer sum, which it
               reassociates. *)
            rule
              Upat.(
                var ~dtype:int_like "y"
                + where (var "c") (var "t") (var "f")
                + where (var "c") (var "tt") (var "ff"))
              (fun m ->
                let t = m "t" and tt = m "tt" and f = m "f" and ff = m "ff" in
                if both_const t tt || both_const f ff then
                  Some O.(m "y" + where (m "c") (t + tt) (f + ff))
                else None);
            (* Complementary zero branches under one condition select directly,
               for integers: a float [t + 0] is +0. at [t = -0.]. *)
            rule
              Upat.(
                where (var "c") (var ~dtype:int_or_bool "t") (int 0)
                + where (var "c") (int 0) (var "f"))
              (fun m -> Some (where (m "c") (m "t") (m "f")));
            (* Maxima, for integers: a float selection keeps IEEE's NaN and
               signed zeros where a maximum does not. *)
            rule
              Upat.(
                where
                  (cvar "a" < var ~dtype:int_or_bool "b")
                  (var "b") (cvar "c"))
              (fun m ->
                if Value.(num (m "a") = num (m "c")) then
                  Some (maximum (m "a") (m "b"))
                else None);
            (* [where (a < b) c (a + (c - b))] is the maximum of [a + (c - b)]
               and [c], for a signed [a] whose shifted arm does not wrap. *)
            rule
              Upat.(
                where
                  (var ~dtype:int_or_bool "a" < cvar "b")
                  (cvar "c") (var "y"))
              (fun m ->
                let a = m "a" and y = m "y" and c = m "c" in
                let d = Value.(num c - num (m "b")) in
                if
                  (y == a && Value.(d = zero))
                  || Dtype.is_int (dtype a)
                     && (not (Dtype.is_unsigned (dtype a)))
                     && exact (dtype a) Value.[ d; vmin a + d; vmax a + d ]
                     && y == O.(a + lit d)
                then Some (maximum y c)
                else None);
            (* A maximum of operands whose bounds do not overlap is the greater,
               for integers: a float's bounds leave out NaN and the order of
               zeros. *)
            rule
              Upat.(named "m" (maximum (var ~dtype:int_or_bool "x") (var "y")))
              (fun m ->
                let mx = m "m" and x = m "x" in
                let lo = fst (operand_bounds mx x) in
                if Value.(lo < snd (operand_bounds mx (m "y"))) then None
                else
                  (* The operand kept is committed to the maximum's type. *)
                  Some (if weak x then ccast x (dtype mx) else x));
            (* [(x // c1) // c2] is [x // (c1 * c2)] for [c2 > 0], where the
               product of the constants does not wrap. *)
            rule
              Upat.(var "x" // cvar "c1" // cvar "c2")
              (fun m ->
                let c1 = vmin (m "c1") and c2 = vmin (m "c2") in
                if
                  Value.(c2 > zero)
                  && exact (dtype (m "x")) Value.[ c1; c2; c1 * c2 ]
                then Some O.(m "x" // (m "c1" * m "c2"))
                else None);
            (* Comparisons *)
            (* [c0 + x < c1] is [x < c1 - c0] for a signed [x], where neither
               side wraps: an unsigned sum that wraps moves past [c1]. *)
            rule
              Upat.(cvar "c0" + var ~dtype:signed "x" < cvar "c1")
              (fun m ->
                let x = m "x" and c0 = vmin (m "c0") and c1 = vmin (m "c1") in
                if
                  exact (dtype x)
                    Value.[ c0; c1; vmin x + c0; vmax x + c0; c1 - c0 ]
                then Some O.(x < m "c1" - m "c0")
                else None);
            (* [x // d < c] is [x < c * d] for [d > 0]. *)
            rule
              Upat.(var ~dtype:[ Dtype.Weak_int ] "x" // cvar "d" < cvar "c")
              (fun m ->
                let d = num (m "d") in
                if Value.(d > zero) then
                  Some O.(m "x" < lit Value.(num (m "c") * d))
                else None);
            (* Constants move to the end of integer sums, which this
               reassociates. *)
            rule
              Upat.(var ~dtype:int_like "x" + cvar "c1" + var "y")
              (fun m ->
                let y = m "y" in
                if is_const y then None else Some O.(m "x" + y + m "c1"));
            (* Constants move to the end of integer products, and -1 of float
               ones: a float product by -1 is the negation, which commutes with
               the other product's rounding. *)
            rule
              Upat.(var "x" * cvar "c1" * var "y")
              (fun m ->
                let x = m "x" and y = m "y" and c1 = m "c1" in
                if is_const y then None
                else if
                  Dtype.mem (dtype x) int_like || Value.(num c1 = of_int (-1))
                then Some O.(x * y * c1)
                else None);
            (* Generic less-than folding. *)
            rule
              Upat.(var ~dtype:[ Dtype.Weak_int ] "x" < cvar "c")
              (fun m ->
                match num (m "c") with
                | `Int c -> lt_folding (m "x") c
                | _ -> None);
            (* [-x < -y] is [y < x], and [-x < c] is [-c < x], where no negation
               wraps at the width the comparison computes at: at int8, [-(-128)]
               is -128. A weak constant is read at that width. *)
            rule
              Upat.(
                named "cmp"
                  (var ~dtype:signed "x" * int (-1) < var "y" * int (-1)))
              (fun m ->
                let x = m "x" and y = m "y" in
                let dt = promo_dtype (src (m "cmp")) in
                if exact dt Value.[ -vmin x; -vmin y ] then Some O.(y < x)
                else None);
            rule
              Upat.(named "cmp" (var ~dtype:signed "x" * int (-1) < cvar "c"))
              (fun m ->
                let x = m "x" and c = m "c" in
                let dt = promo_dtype (src (m "cmp")) in
                if Value.(num c <> Dtype.min dt) && exact dt Value.[ -vmin x ]
                then Some O.(neg c < x)
                else None);
            (* [not (x < 1)], which is [x > 0], drops the positive coefficients
               of a simplex. *)
            rule
              Upat.(logical_not (var ~dtype:[ Dtype.Weak_int ] "x" < int 1))
              (fun m ->
                Option.map
                  (fun x -> logical_not O.(x < int 1))
                  (canonicalize_simplex (m "x")));
            (* A range modulo its end is the range, and divided by it 0. *)
            rule
              Upat.(op Op.Range ~each:(var "end") ~name:"r" % var "end")
              (fun m -> Some (m "r"));
            rule
              Upat.(op Op.Range ~each:(var "end") ~name:"r" // var "end")
              (fun m -> Some (const_v (m "r") zero));
            (* Casts *)
            (* A bitcast between integers that keeps the value is a cast, which
               folds with the casts around it. *)
            rule
              (Upat.op Op.Bitcast ~dtype:Dtype.ints ~name:"b"
                 ~src:[ Upat.var ~dtype:Dtype.ints "x" ])
              (fun m ->
                let x = m "x" and dt = dtype (m "b") in
                let sized = Dtype.itemsize (dtype x) = Dtype.itemsize dt in
                if sized && not (overflows x dt) then Some (cast x dt) else None);
            (* Two casts are one where the intermediate type holds every value
               of the operand. *)
            rule
              Upat.(f ~name:"b" (f ~name:"a" (var "x") Op.Cast) Op.Cast)
              (fun m ->
                let x = m "x" in
                if Dtype.can_lossless_cast (dtype x) (dtype (m "a")) then
                  Some (cast x (dtype (m "b")))
                else None);
            rule
              Upat.(f ~name:"b" (op Op.Cast ~name:"a") Op.Cast)
              (fun m ->
                let to_b x = ccast x (dtype (m "b")) in
                Option.map to_b (uncast_int (m "a")));
            (* A binary operation on int64 operands, one of which may be weak,
               whose values fit 32 bits computes in int32; a weak constant
               operand stays weak. *)
            rule
              (Upat.v ~op:Op.Set.binary ~name:"u"
                 ~src:
                   Upat.
                     [
                       var ~dtype:[ Dtype.Int64; Dtype.Weak_int ] "x";
                       var ~dtype:[ Dtype.Int64; Dtype.Weak_int ] "y";
                     ]
                 ())
              (fun m ->
                let u = m "u" and x = m "x" and y = m "y" in
                let narrow w =
                  if is_const w then lit (num w) else cast w Dtype.Int32
                in
                (* An int32 shift by 32 or more, and the least int32's remainder
                   by -1, have no value, where the int64 ones do. *)
                let undefined =
                  match op u with
                  | Op.Shr -> Value.(vmax y >= of_int 32)
                  | Op.Mod | Op.Truncmod ->
                      Value.(vmin x <= Dtype.min Dtype.Int32)
                      && Value.(vmin y <= of_int (-1) && of_int (-1) <= vmax y)
                  | _ -> false
                in
                let int64 w = Dtype.equal (dtype w) Dtype.Int64 in
                let past_int32 w = overflows w Dtype.Int32 in
                if
                  List.exists int64 [ x; y ]
                  && (not (List.exists past_int32 [ u; x; y ]))
                  && not undefined
                then Some (cast (alu (narrow x) (op u) [ narrow y ]) (dtype u))
                else None);
            rule
              Upat.(
                f ~dtype:Dtype.sints ~name:"cast"
                  (var ~dtype:[ Dtype.Weak_int ] "x" + cvar "c")
                  Op.Cast)
              (fun m ->
                let c = m "cast" in
                Some O.(cast (m "x") (dtype c) + const_like c (value (m "c"))));
            (* An after waits only on the nodes [waited_on] holds, any other is
               replaced by its sources. An after of global storage it waits on
               stays: read through a join, it holds a state whose writers its
               reader waits for. *)
            rule (Upat.op Op.After ~name:"x") (fun m ->
                let x = m "x" in
                let state y =
                  op y = Op.After && addrspace y = Some Dtype.Global
                in
                (* A reduction waited on is its source, with its ranges
                   ended. *)
                let deps y =
                  if Op.Set.mem (op y) waited_on || state y then [ y ]
                  else if op y = Op.Reduce then
                    [ end_ (after (v Op.Noop) [ nth y 0 ]) (List.tl (src y)) ]
                  else src y
                in
                (* An effect listed twice lands at its first place. *)
                let kept =
                  dedup_nodes (List.concat_map deps (List.tl (src x)))
                in
                (* A group beside what is left of a store holds its effects. *)
                let kept = if is_group x then without_implied kept else kept in
                Some (replace x ~src:(nth x 0 :: kept)));
            (* An after or an end of one source is that source. *)
            rule
              (Upat.v ~op:(ops [ Op.After; Op.End ]) ~src:[ Upat.var "s" ] ())
              (fun m -> Some (m "s"));
          ]);
      div_and_mod_symbolic;
      (* The rules above key on bare constants, so a committed constant that
         need not be is uncast in the same fixed point. *)
      pm_uncast_const;
    ]

let () = simplify_rules := symbolic

(* Storage *)

let of_ints sizes = List.map (fun n -> Int n) sizes

let all_known sizes =
  List.for_all (function Int _ -> true | Sym _ -> false) sizes

let pp_shape ppf = function
  | [ s ] -> Format.fprintf ppf "(%a,)" Sint.pp s
  | s ->
      Format.fprintf ppf "(%a)"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
           Sint.pp)
        s

let store ?gate p x =
  let x =
    if Option.is_some (shape_opt x) then broadcast_to x (shape p) else x
  in
  Ops.store ?gate p x

let view_as u new_shape =
  let new_shape = List.map ssimplify_sint new_shape in
  let sizes = of_ints (to_max_shape new_shape) in
  let ret = if List.is_empty new_shape then u else reshape u sizes in
  if List.equal Sint.equal sizes new_shape then ret
  else shrink_to ret (List.map Option.some new_shape)

(* A slot given by hand is taken: a later fresh slot would repeat it, and
   storage of the same size and type in that slot would be the same node. *)
let take_slot = function
  | None -> unique_num ()
  | Some s ->
      take_unique s;
      s

let alloc ?slot ?(addrspace = Dtype.Global) ?device new_shape dt =
  let slot = take_slot slot in
  let ret =
    v Op.Alloc
      ~src:[ size_src (Some (size_of (to_max_shape new_shape))) ]
      ~arg:(Param (param_arg ~slot ~addrspace ?device (Dtype.strong dt)))
  in
  if List.is_empty new_shape then reshape ret [] else view_as ret new_shape

let alloc_like ?slot ?addrspace u =
  alloc ?slot ?addrspace (of_ints (max_shape u)) (dtype u)

let placeholder ?slot ?(addrspace = Dtype.Global) ?phase ?align new_shape dt =
  let dt = Dtype.strong dt in
  let slot = take_slot slot in
  let src = [ size_src (Some (size_of new_shape)) ] in
  let kind =
    match addrspace with
    | Dtype.Global -> Op.Param
    | Dtype.Local | Dtype.Private | Dtype.Reg -> Op.Buffer
    | Dtype.Alu -> invalid_arg "a placeholder cannot be a scalar variable"
  in
  let ret =
    v kind ~src ~arg:(Param (param_arg ~slot ~addrspace ?phase ?align dt))
  in
  if List.length new_shape > 1 then reshape ret (of_ints new_shape) else ret

let placeholder_like ?phase ?align u slot =
  if not (all_known (shape u)) then
    invalid_arg "a placeholder needs a shape of known sizes";
  placeholder ~slot ?phase ?align (max_shape u) (dtype u)

let param ?shape:new_shape ?device ?vmin_vmax ?name ?(addrspace = Dtype.Global)
    ?(volatile = false) ?phase ?align slot dt =
  weak_storage dt;
  let make size =
    v Op.Param
      ~src:[ size_src size ]
      ~arg:
        (Param
           (param_arg ?vmin_vmax ?name ~addrspace ?device ~volatile ?phase
              ?align ~slot dt))
  in
  match new_shape with
  | None | Some [] -> make None
  | Some s -> view_as (make (Some (size_of (to_max_shape s)))) s

(* Phases of storage *)

let allocated_start = (16, 0)

(* Where a stage's view of a buffer, through movements and bitcasts, starts if
   it can be a contiguous run of the buffer: the buffer's alignment and the byte
   its first element lies at, an index taken through each movement to its
   source's. A run's last element lies as many elements past its first as the
   view has elements less one; a view whose first or last element is padding, or
   whose ends lie otherwise, is no run. *)
type view_start =
  | Start of int * int
  | Unknown (* A size or a bound is symbolic. *)
  | No_view (* No buffer is viewed, or the view is no run of it. *)

let rec view_start u =
  let exception Stop of view_start in
  let int = function Int n -> n | Sym _ -> raise_notrace (Stop Unknown) in
  let dims u = List.map int (shape u) in
  let flat idx shape =
    List.fold_left2 (fun acc i n -> (acc * n) + i) 0 idx shape
  in
  let unflat k shape =
    fst
      (List.fold_right
         (fun n (idx, k) -> ((k mod n) :: idx, k / n))
         shape ([], k))
  in
  let rec go u idx =
    match (op u, src u) with
    | (Op.Buffer | Op.Extern | Op.Alloc), _ ->
        let p = param_arg_of u in
        (p.align, p.phase + (flat idx (dims u) * element_size u))
    | Op.Detach, x :: _ -> go x idx
    | Op.Bitcast, x :: _ ->
        let bytes = flat idx (dims u) * element_size u
        and size = element_size x in
        let align, start = go x (unflat (bytes / size) (dims x)) in
        (align, start + (bytes mod size))
    | o, x :: _ when Op.Set.mem o Op.Set.movement ->
        let src = dims x in
        let idx =
          match marg u with
          | Reshape _ -> unflat (flat idx (dims u)) src
          | Expand added -> List.drop (List.length added) idx
          | Shrink b -> List.map2 (fun i (off, _) -> i + int off) idx b
          | Pad b ->
              List.map2
                (fun (i, n) (off, _) ->
                  let j = i - int off in
                  if j < 0 || j >= n then raise_notrace (Stop No_view) else j)
                (List.combine idx src) b
          | Permute p ->
              let moved = Array.make (List.length p) 0 in
              List.iter2 (fun i a -> moved.(a) <- i) idx p;
              Array.to_list moved
        in
        go x idx
    | Op.Stage, x :: _ when view_start x <> No_view ->
        raise_notrace (Stop Unknown)
    | _ -> raise_notrace (Stop No_view)
  in
  match
    let shape = dims u in
    let n = List.fold_left ( * ) 1 shape in
    if n = 0 then raise_notrace (Stop No_view);
    let align, first = go u (List.map (fun _ -> 0) shape) in
    let _, last = go u (List.map (fun d -> d - 1) shape) in
    if last - first <> (n - 1) * element_size u then
      raise_notrace (Stop No_view);
    (align, first)
  with
  | align, start -> Start (align, start mod align)
  | exception Stop s -> s
  | exception Division_by_zero -> No_view

let is_run s =
  let rec run = function
    | (e, _) :: rest when Sint.equal e (Ops.Int 1) -> run rest
    | _ :: rest -> List.for_all (fun (e, f) -> Sint.equal e f) rest
    | [] -> true
  in
  op s = Op.Shrink && run (List.combine (shape s) (shape (nth s 0)))

(* A shrink of no storage, as one of a value Spec judges, may have bounds that
   its shape refuses: [is_run] reads the shape, so it comes last. *)
let run_of_storage s =
  op s = Op.Shrink && has_buffer_identity ~after_ok:true (nth s 0) && is_run s

(* The start [(align, phase)] moved by [first] bytes and by multiples of [by]
   bytes: known modulo the largest power of two up to [align] that divides
   [by]. *)
let moved (align, phase) ~by first =
  let rec known a =
    if a < align && Bigint.divisible by (Bigint.of_int (2 * a)) then
      known (2 * a)
    else a
  in
  let a = known 1 in
  (a, (((phase + first) mod a) + a) mod a)

(* A shrink of storage seen whole starts where its storage does, moved by the
   bytes it skips, and known modulo fewer bytes when its start is symbolic.
   Other views start where their storage does, unless a symbolic start moves
   them. A stage of a view of a buffer is that view when the view is contiguous,
   which scheduling decides ([Schedule.contiguous_mops_to_view]), and storage of
   its own, allocated on a boundary, otherwise: its start is what the two agree
   on. *)
let rec storage_phase u =
  let rec seen_whole v =
    match (op v, src v) with
    | (Op.Buffer | Op.Param | Op.Alloc | Op.Extern | Op.Stage), _ -> true
    | (Op.Bitcast | Op.Reshape | Op.After), v :: _ -> seen_whole v
    | _ -> false
  in
  match (op u, src u) with
  | _ when on_disk u -> (16, 0)
  | (Op.Buffer | Op.Param | Op.Alloc | Op.Extern), _ ->
      let p = param_arg_of u in
      (p.align, p.phase)
  | Op.Shrink, x :: _ -> (
      let start = storage_phase x in
      let bytes = element_size x in
      match marg u with
      | Shrink bounds when seen_whole x && all_known (shape x) -> (
          (* The element the shrink starts at, by the row-major strides of [x]'s
             shape: a constant, and multiples of a constant that move. *)
          let offset =
            List.fold_left2
              (fun acc (first, _) size -> Sint.((acc * size) + first))
              (Int 0) bounds (shape x)
          in
          match offset with
          | Int n -> moved start ~by:Bigint.zero (n * bytes)
          | Sym e ->
              let rest, c = pop_const (simplify e) in
              moved start
                ~by:(Bigint.mul (const_factor rest) (Bigint.of_int bytes))
                (Bigint.to_int (integer c) * bytes))
      | Shrink bounds when not (all_known (List.map fst bounds)) ->
          (* A symbolic start into a view that reorders or pads its storage
             moves by bytes unknown here: only the element's size holds. *)
          moved start ~by:(Bigint.of_int bytes) 0
      | _ -> start)
  | (Op.Bitcast | Op.After), x :: _ -> storage_phase x
  | o, x :: _ when Op.Set.mem o Op.Set.movement -> storage_phase x
  | Op.Stage, x :: _ when op x = Op.Bitcast || is_movement x -> (
      match view_start x with
      | No_view -> allocated_start
      | Unknown -> (1, 0)
      | Start (align, phase) ->
          (* The largest power of two up to [align] that [phase] is a multiple
             of: storage on a boundary starts there too. *)
          let rec known a = if phase mod a = 0 then a else known (a / 2) in
          (known align, 0))
  | _ -> (16, 0)

let fits_start ~param:(align, phase) (a, p) = a >= align && p mod align = phase

let param_starts body =
  List.filter_map
    (fun u ->
      match (op u, arg u) with
      | Op.Param, Param p when p.addrspace = Dtype.Global ->
          Some (p.slot, (p.align, p.phase))
      | _ -> None)
    (toposort ~calls:Skip body)

let param_start body slot = List.assoc_opt slot (param_starts body)

let param_like u slot =
  if alu_param u then
    let p = param_arg_of u in
    replace u ~op:Op.Param
      ~arg:(Param { p with slot; name = None; bound = None })
  else
    let align, phase = storage_phase u in
    param ?shape:(shape_opt u) ?device:(device u) ~phase ~align slot (dtype u)

let as_extern u slot =
  let p = param_arg_of u in
  replace u ~op:Op.Extern
    ~arg:(Param { p with slot; name = None; bound = None })

(* Variables *)

let is_bound_var u =
  is_variable u
  && match arg u with Param { bound = Some _; _ } -> true | _ -> false

let bind var x =
  if op var <> Op.Param || (not (is_variable var)) || is_bound_var var then
    invalid_argf "only an unbound variable binds, not %s" (Op.name (op var));
  let c = const (x :> Dtype.const) in
  if not (Value.( <= ) (vmin var) (vmin c) && Value.( <= ) (vmax c) (vmax var))
  then
    invalid_argf "%s is out of [%s, %s]" (repr_const x)
      (repr_const (vmin var))
      (repr_const (vmax var));
  let p = param_arg_of var in
  replace var ~arg:(Param { p with bound = Some x })

let unbound var =
  if not (is_variable var) then
    invalid_argf "%s is not a variable" (Op.name (op var));
  replace var ~arg:(Param { (param_arg_of var) with bound = None })

let unbind var =
  match arg var with
  | Param { bound = Some x; _ } when is_variable var -> (unbound var, x)
  | _ -> invalid_arg "only a bound variable unbinds"

let variables u =
  let found =
    dedup_nodes
      (List.filter_map
         (fun x ->
           if alu_param x then Some (if is_variable x then unbound x else x)
           else None)
         (Nodes.to_list (backward_slice_with_self ~calls:Skip u)))
  in
  let key x =
    let p = param_arg_of x in
    (Option.value p.name ~default:"", p.slot)
  in
  List.stable_sort (fun a b -> Stdlib.compare (key a) (key b)) found

(* Calls *)

let pm_resolve_params : (t option array, t) Pattern_matcher.t =
  Pattern_matcher.(
    v (fun () ->
        [
          rule_ctx (Upat.op Op.Param ~name:"p") (fun params m ->
              let slot = (param_arg_of (m "p")).slot in
              if slot >= 0 then params.(slot) else None);
        ]))

(* The storage parameter [u] reaches through its first sources, if any. *)
let rec param_under u =
  match op u with
  | Op.Param -> if addrspace u = Some Dtype.Alu then None else Some u
  | _ -> ( match src u with x :: _ -> param_under x | [] -> None)

let rec written_params body =
  let slot u =
    match param_under u with
    | Some p when (param_arg_of p).slot >= 0 -> [ (param_arg_of p).slot ]
    | _ -> []
  in
  (* A call writes its arguments at the positions its body writes, or every
     argument where the body does not show them. *)
  let call c =
    let args = Array.of_list (src_without_body c) in
    match written_params (nth c 0) with
    | Some w ->
        List.concat_map
          (fun i -> if i < Array.length args then slot args.(i) else [])
          w
    | None -> List.concat_map slot (Array.to_list args)
  in
  let write u =
    match op u with Op.Store -> slot (nth u 0) | Op.Call -> call u | _ -> []
  in
  (* A schedule's calls, or a kernel's lines: a body lowered inside a kernel
     holds its stores and calls. *)
  let rec line e =
    match op e with
    | Op.End | Op.Backedge -> line (nth e 0)
    | Op.Linear -> List.concat_map line (src e)
    | _ -> write e
  in
  let shown visit nodes =
    Some (List.sort_uniq Int.compare (List.concat_map visit nodes))
  in
  match op body with
  | Op.Sink -> shown write (toposort ~calls:Skip body)
  | Op.Linear -> shown line (src body)
  | Op.Store -> shown write [ body ]
  | Op.Native -> ( match arg body with Native n -> n.writes | _ -> None)
  | _ -> None

(* Launches *)

let reads_storage_written c i =
  let storage a = whole (storage_base a) in
  let args = src_without_body c in
  match written_params (body c) with
  | Some w when i < List.length args && not (List.mem i w) ->
      let read = storage (List.nth args i) in
      List.exists
        (fun j -> j < List.length args && storage (List.nth args j) == read)
        w
  | _ -> false

let is_kernel_sink u =
  op u = Op.Sink && match arg u with Kernel _ -> true | _ -> false

let is_kernel_call ~precompile c =
  op c = Op.Call
  && is_kernel_sink (nth c 0)
  && match arg c with Call i -> i.precompile = precompile | _ -> false

let is_launch u =
  is_kernel_sink u
  && src u <> []
  && List.for_all (is_kernel_call ~precompile:true) (src u)

(* The launch's parameters are its calls' arguments, each once, storage first:
   members then read one parameter where they share storage. *)
let launch calls =
  if not (List.for_all (is_kernel_call ~precompile:false) calls) then
    invalid_arg "a launch's member is a call of a kernel";
  let seen = Tbl.create 16 and order = ref [] in
  List.iter
    (fun c ->
      List.iter
        (fun a ->
          if not (Tbl.mem seen a) then begin
            Tbl.replace seen a ();
            order := a :: !order
          end)
        (src_without_body c))
    calls;
  let scalar a = addrspace a = Some Dtype.Alu in
  let scalars, storage = List.partition scalar (List.rev !order) in
  let args = storage @ scalars in
  (* A member's variable its call binds is read from the call's argument, in its
     slot: a launch binds each name once, and members may bind one name to two
     values. *)
  let nameless c =
    let b = nth c 0 and nargs = List.length (src_without_body c) in
    let unnamed =
      List.filter_map
        (fun u ->
          match arg u with
          | Param p
            when op u = Op.Param
                 && p.name <> None && p.slot >= 0 && p.slot < nargs
                 && is_variable u ->
              Some (u, replace u ~arg:(Param { p with name = None }))
          | _ -> None)
        (toposort ~calls:Skip b)
    in
    if unnamed = [] then b else substitute ~calls:Skip ~pass:Once b unnamed
  in
  let scalar_param i a =
    if op a = Op.Param then param_like a i
    else
      param
        ~vmin_vmax:(vmin a, vmax a)
        ~addrspace:Dtype.Alu i
        (Dtype.strong (dtype a))
  in
  let params = Tbl.create 16 and start_wanted = Tbl.create 16 in
  let first = List.length storage in
  List.iteri
    (fun i a -> Tbl.replace params a (scalar_param (first + i) a))
    scalars;
  (* A launch's storage parameter starts where its members take it to: an
     argument may be a view moving with a trip, whose known start is weaker than
     the start a member's body was compiled for. A scalar parameter keeps those
     of its bounds that lie in the bounds each member was compiled for. *)
  let narrow a (lo, hi) =
    let p = Tbl.find params a in
    let lo = Value.max (vmin p) lo and hi = Value.min (vmax p) hi in
    if Value.(vmin p <= vmax p && hi < lo) then
      invalid_arg "no value of a launch's scalar suits its members";
    let arg = Param { (param_arg_of p) with vmin_vmax = Some (lo, hi) } in
    Tbl.replace params a (replace p ~arg)
  in
  List.iter
    (fun c ->
      let passed = Array.of_list (src_without_body c) in
      List.iter
        (fun u ->
          match arg u with
          | Param p
            when op u = Op.Param
                 && p.addrspace = Dtype.Global && p.slot >= 0
                 && p.slot < Array.length passed -> (
              let a = passed.(p.slot) in
              match Tbl.find_opt start_wanted a with
              | Some (align, _) when align >= p.align -> ()
              | _ -> Tbl.replace start_wanted a (p.align, p.phase))
          | Param { addrspace = Dtype.Alu; slot; vmin_vmax = Some stated; _ }
            when op u = Op.Param && slot >= 0 && slot < Array.length passed ->
              narrow passed.(slot) stated
          | _ -> ())
        (toposort ~calls:Skip (nth c 0)))
    calls;
  List.iteri
    (fun i a ->
      (* A kernel's parameters name no device: its call's arguments do. *)
      let p = param_like a i in
      let p =
        match arg p with
        | Param q ->
            let align, phase =
              Option.value
                (Tbl.find_opt start_wanted a)
                ~default:(q.align, q.phase)
            in
            replace p ~arg:(Param { q with device = None; align; phase })
        | _ -> p
      in
      Tbl.replace params a p)
    storage;
  let member c =
    call ~precompile:true (nameless c)
      (List.map (Tbl.find params) (src_without_body c))
  in
  call
    (sink
       ~kernel:(kernel_info ~name:"launch" ~optimized:true ())
       (List.map member calls))
    args

let launch_members c =
  if op c <> Op.Call || not (is_launch (nth c 0)) then
    invalid_arg "launch_members takes a call of a launch";
  let args = Array.of_list (src_without_body c) in
  let passed p =
    match (op p, arg p) with
    | Op.Param, Param q when q.slot >= 0 && q.slot < Array.length args ->
        args.(q.slot)
    | _ -> invalid_arg "a launch's member is passed its parameters"
  in
  List.map
    (fun m -> call (nth m 0) (List.map passed (src_without_body m)))
    (src (nth c 0))

let custom_kernel args f =
  (* A variable stays a variable of the kernel, unbound, in its own slot. Other
     storage starts where its argument does, so that the kernel reads and writes
     the argument where it lies: a view one float into a buffer is a placeholder
     4 bytes past 16. Another view, which scheduling may store whole on a
     16-byte boundary first, takes the start the view and that copy share: a
     transpose of storage 4 bytes past 16 starts on 4 bytes. A start the
     placeholder's elements cannot take, through a bitcast to wider elements,
     stays on the boundary. *)
  let start s =
    let align, phase = storage_phase s in
    if phase mod Int.min (Dtype.itemsize (dtype s)) align <> 0 then
      allocated_start
    else if has_buffer_identity ~after_ok:true s || run_of_storage s then
      (align, phase)
    else
      (* The lowest bit set in [align], [16] and [phase]: the largest power of
         two up to 16 that both [align] and [phase] are multiples of. *)
      let d = align lor 16 lor phase in
      let align = d land -d in
      (align, phase mod align)
  in
  let placeholder i s =
    if is_variable s then
      replace s ~arg:(Param { (param_arg_of s) with slot = i; bound = None })
    else
      let align, phase = start s in
      match placeholder_like ~phase ~align s i with
      | p -> p
      | exception Invalid_argument _ -> placeholder_like s i
  in
  let placeholders = List.mapi placeholder args in
  let body = f placeholders in
  let kernel = call body args in
  (* An argument the kernel only reads is no state the kernel leaves. *)
  let written i =
    match written_params body with Some w -> List.mem i w | None -> true
  in
  List.mapi (fun i s -> if written i then after s [ kernel ] else s) args

(* Programs *)

(* How the load or store [u] accesses a buffer parameter, and its slot. *)
let accessed u =
  match op u with
  | Op.Store | Op.Load ->
      let buf = buf_uop (nth u 0) in
      if op buf <> Op.Param then None
      else
        let how = if op u = Op.Store then `Write else `Read in
        Some (how, (param_arg_of buf).slot)
  | _ -> None

(* The slots of the buffer parameters of its caller that the call [c] writes and
   reads, through the loads and stores of its body, an instruction list or a
   sink, and of the calls the body makes, or as the program it calls states. *)
let rec call_accesses c =
  let b = nth c 0 in
  let nodes =
    match op b with
    | Op.Linear -> src b
    | Op.Sink -> toposort ~calls:Skip b
    | _ -> []
  in
  let args = Array.of_list (src_without_body c) in
  let passed slot =
    if slot < 0 || slot >= Array.length args then []
    else
      match param_under args.(slot) with
      | Some p -> [ (param_arg_of p).slot ]
      | None -> []
  in
  match arg b with
  | Program info ->
      (List.concat_map passed info.outs, List.concat_map passed info.ins)
  | _ ->
      List.fold_left
        (fun (w, r) u ->
          match accessed u with
          | Some (`Write, slot) -> (passed slot @ w, r)
          | Some (`Read, slot) -> (w, passed slot @ r)
          | None when op u = Op.Call ->
              let cw, cr = call_accesses u in
              (List.concat_map passed cw @ w, List.concat_map passed cr @ r)
          | None -> (w, r))
        ([], []) nodes

(* The launch size [size] with each named variable it reads in slot [-1], as the
   launch binds it by name; a nameless scalar is its call's argument in its
   slot. *)
let bound_by_name size =
  let named =
    List.filter_map
      (fun v ->
        if is_variable v && (param_arg_of v).name <> None then
          Some (v, replace v ~arg:(Param { (param_arg_of v) with slot = -1 }))
        else None)
      (toposort ~calls:Skip size)
  in
  ssimplify (substitute ~calls:Skip ~pass:Once size named)

let program_info_of_sink ?(target = Helpers.Target.empty) sink =
  let params = ref [] and globals = ref [] and outs = ref [] and ins = ref [] in
  let global_size = Array.make 3 (Int 1)
  and local_size = Array.make 3 (Int 1) in
  (match arg sink with
  | Kernel { split = Some s; _ } -> global_size.(0) <- s.iterations
  | _ -> ());
  let visit u =
    match op u with
    | Op.Param ->
        params := u :: !params;
        if addrspace u <> Some Dtype.Alu then
          globals := (param_arg_of u).slot :: !globals
    | Op.Load | Op.Store -> (
        match accessed u with
        | Some (`Write, slot) -> outs := slot :: !outs
        | Some (`Read, slot) -> ins := slot :: !ins
        | None -> ())
    | Op.Call ->
        (* A call writes and reads its arguments where its body does. *)
        let w, r = call_accesses u in
        outs := w @ !outs;
        ins := r @ !ins
    | Op.Special -> (
        match arg u with
        | String name ->
            (* [gidx1] sizes the global launch's axis 1, [lidx0] the local
               launch's axis 0. *)
            let axis =
              Char.code name.[String.length name - 1] - Char.code '0'
            in
            let sizes = if name.[0] = 'l' then local_size else global_size in
            sizes.(axis) <- bound_by_name (nth u 0)
        | _ -> invalid_arg "a hardware index needs a name")
    | _ -> ()
  in
  List.iter visit (toposort ~calls:Skip sink);
  let sorted l = List.sort_uniq Int.compare l in
  let outs, ins =
    if List.is_empty !outs && List.is_empty !ins then (!globals, !globals)
    else (!outs, !ins)
  in
  let params =
    List.stable_sort
      (fun a b -> Int.compare (param_arg_of a).slot (param_arg_of b).slot)
      (List.rev !params)
  in
  {
    global_size = Array.to_list global_size;
    local_size = Array.to_list local_size;
    params;
    globals = sorted !globals;
    outs = sorted outs;
    ins = sorted ins;
    target;
  }

let kernel_params prg =
  match (op prg, arg prg, src prg) with
  | Op.Program, Program info, _ :: linear :: _ ->
      let slot u = (param_arg_of u).slot in
      (* The linear holds each of the program's instructions: its parameters are
         told by their operation before the lookup. *)
      let is_param u = op u = Op.Param && List.memq u info.params in
      let listed = List.filter is_param (src linear) in
      let taken = List.map slot listed in
      List.filter
        (fun p -> List.memq p listed || not (List.mem (slot p) taken))
        info.params
  | _ -> invalid_arg "kernel_params takes a linearized program"
