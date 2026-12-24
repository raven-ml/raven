(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let rule = Pattern_matcher.rule
let ops = Op.Set.of_list
let ints = List.map (fun n -> Int n)
let reaches = Ops.reaches ~calls:Skip
let has_empty_axis = List.exists (Sint.equal (Int 0))
let same_device u0 u1 = Option.equal String.equal (device u0) (device u1)

(* [shape]'s sizes, if each is known. *)
let known_shape shape =
  List.fold_right
    (fun s acc ->
      match (s, acc) with Int n, Some l -> Some (n :: l) | _ -> None)
    shape (Some [])

let pad_to_max u = pad_to u (List.map (fun n -> Some (Int n)) (max_shape u))

(* Whether the shrink [u] keeps the start of each axis. *)
let from_start u =
  match marg u with
  | Shrink bounds ->
      List.for_all (fun (start, _) -> Sint.equal start (Int 0)) bounds
  | _ -> false

(* Outputs *)

(* The store that the item [item] of a function's sink is: [item] itself, or the
   one effect of an After over the store's target. *)
let stored item =
  match (op item, src item) with
  | Op.Store, _ -> Some item
  | Op.After, [ x; st ] when op st = Op.Store && nth st 0 == x -> Some st
  | _ -> None

let forward_call_outputs sink =
  let placed = Tbl.create 8 in
  let nodes = lazy (toposort ~calls:Skip sink) in
  (* Storage a parameter views is an argument of the call that runs [sink],
     which no rewrite of the body reaches: it stays where it is. *)
  let is_viewed b =
    List.exists (fun u -> whole u == b && u != b) (Lazy.force nodes)
  in
  (* An output that another effect writes too, as a loop writes the storage its
     first state lies in, does not keep what is placed there. *)
  let is_rewritten item out =
    let writes u = op u = Op.After && u != item && storage_base u == out in
    List.exists writes (Lazy.force nodes)
  in
  (* Storage written again past the state that [value] names would leave the
     output what the later write does. *)
  let is_written_past value b =
    let before = backward_slice ~calls:Skip value in
    let past u =
      op u = Op.After
      && storage_base u == b
      && u != value
      && not (Nodes.mem u before)
    in
    List.exists past (Lazy.force nodes)
  in
  (* The output's storage, or state, that takes the place of [src], a stage or
     storage made for the [value] that [item] stores into [target]. *)
  let placement item target value src =
    let base = storage_base src and out = storage_base target in
    if op src = Op.Stage then Some (after target [ store target (nth src 0) ])
    else if
      op base = Op.Alloc
      && has_buffer_identity target
      && has_buffer_identity ~after_ok:true src
      && Sint.equal (numel base) (numel out)
      && (not (is_viewed base))
      && (not (is_rewritten item out))
      && not (is_written_past value base)
    then Some (reshape out (shape base))
    else None
  in
  let forward item =
    match stored item with
    | None -> item
    | Some st -> (
        let target = nth st 0 and value = nth st 1 in
        let src = without_after value in
        let base = storage_base src in
        if item != st && op base <> Op.Alloc then item
        else
          (* The allocation is placed rather than one view of it, so that saved
             values and other aliases follow the same placement. *)
          let key = if op base = Op.Alloc then base else src in
          let free =
            (not (Tbl.mem placed key))
            && not (reaches value (storage_base target))
          in
          match if free then placement item target value src else None with
          | None -> after target [ st ]
          | Some p ->
              Tbl.replace placed key p;
              if item != st then Tbl.replace placed item value;
              value)
  in
  let items = List.map forward (Ops.src sink) in
  (* What takes a node's place may name others placed, as an output's value does
     the storage of another's. *)
  substitute ~calls:Skip ~pass:Fixed_point (Ops.sink items)
    (List.of_seq (Tbl.to_seq placed))

(* Movements on an index *)

(* The conditions the index [i] is valid under. The gates inside its arithmetic
   are lifted out first: an element at an Invalid index is Invalid. *)
let conditions i =
  let inner = Nodes.to_list (backward_slice ~calls:Skip (get_idx i)) in
  let i = if List.exists is_invalid inner then simplify i else i in
  split_uop (get_valid i) Op.And

(* The conditions of [idxs] that [moved], the same index moved through a
   movement, no longer holds. *)
let dropped_conditions idxs moved =
  let kept = bool true :: List.concat_map conditions moved in
  dedup_nodes
    (List.filter
       (fun c -> not (List.memq c kept))
       (List.concat_map conditions idxs))

(* [idxs] moved through the movement [m] of a source of [in_shape], the reads in
   it held, and its conditions that the movement drops. *)
let move_index ?memo in_shape m idxs =
  let moved idxs = Indexing.apply_movement_op ?memo in_shape m idxs in
  (* Literals hold no read and no condition to look for. *)
  if List.for_all (fun i -> is_literal i && not (is_invalid i)) idxs then
    (moved idxs, [])
  else
    let held, restored = Indexing.hold_reads idxs in
    let moved = moved held in
    let conditional =
      List.exists is_invalid (toposort ~calls:Skip (sink held))
    in
    let dropped = if conditional then dropped_conditions held moved else [] in
    (restored moved, restored dropped)

(* [x] where [conditions] hold, else a literal 0, which the rules of a store
   through a selection match. *)
let mask conditions x =
  match conditions with
  | [] -> x
  | c :: cs ->
      let zero = const ~dtype:(Dtype.weak (dtype x)) (`Int Bigint.zero) in
      where (uprod c cs) x zero

(* What [n] indices of the movement [r] index: the axes of its source they
   address, and the movement on those axes. Indices of a reshape's leading axes
   are indices of its source's, where the reshape leaves the trailing axes
   alone. *)
let indexed_axes r n =
  let x = nth r 0 in
  if n = ndim r then Some (shape x, marg r)
  else if op r <> Op.Reshape then None
  else
    let rest = List.drop n (shape r) in
    let lead = ndim x - List.length rest in
    if lead < 0 || not (equal_shape (List.drop lead (shape x)) rest) then None
    else Some (List.take lead (shape x), Reshape (List.take n (shape r)))

let mop_index ?memo idx =
  let r = nth idx 0 and idxs = List.tl (src idx) in
  let x = nth r 0 and n = List.length idxs in
  let move (in_shape, m) =
    let moved, dropped = move_index ?memo in_shape m idxs in
    let ret = index x moved in
    if n <> ndim r && not (equal_shape (shape ret) (shape idx)) then None
    else Some (mask dropped ret)
  in
  Option.bind (indexed_axes r n) move

let pm_views =
  let zero = Upat.O.int 0 in
  Pattern_matcher.v (fun () ->
      [
        (* A store through a padded view gates the destination index, not its
           loaded value. *)
        rule
          (Upat.store
             (Upat.where (Upat.var "a")
                (Upat.where (Upat.var "b") (Upat.var "dst") zero)
                (Upat.var "pad"))
             [ Upat.var "val" ])
          (fun m ->
            if not (is_invalid (m "pad")) then None
            else
              let gate = bitwise_and (m "a") (m "b") in
              Some (store (where gate (m "dst") (int 0)) (m "val")));
        rule
          (Upat.store
             (Upat.where (Upat.var "cond")
                (Upat.index (Upat.var "buf") [ Upat.var "idx" ])
                zero)
             [ Upat.var "val" ])
          (fun m ->
            let idx = valid (m "idx") (m "cond") in
            Some (store (Ops.index (m "buf") [ idx ]) (m "val")));
        (* Movements and indices of storage move after the effects they are
           ordered after. *)
        rule
          (Upat.after ~name:"a" ~allow_any_len:true
             (Upat.v
                ~op:(Op.Set.union Op.Set.movement (ops [ Op.Index ]))
                ~name:"r" ())
             [])
          (fun m ->
            let r = m "r" and a = m "a" in
            if addrspace r = Some Dtype.Alu then None
            else Some (with_first r (with_first a (nth r 0))));
        (* An index of a value keeps the value's after outside it. *)
        rule
          (Upat.op Op.Index ~allow_any_len:true ~name:"x"
             ~src:[ Upat.op Op.After ~allow_any_len:true ~name:"a" ])
          (fun m ->
            let a = m "a" and x = m "x" in
            if addrspace a <> Some Dtype.Alu then None
            else
              Some
                (after
                   (Ops.index (nth a 0) (List.tl (src x)))
                   (List.tl (src a))));
      ])

(* An index of a movement, moved to the movement's source. *)
let index_moves move =
  let movement = Upat.v ~op:Op.Set.movement ~name:"r" () in
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.f movement Op.Index ~allow_any_len:true ~name:"idx")
          (fun ctx m -> move ctx (m "idx"));
      ])

let pm_mops =
  Pattern_matcher.append pm_views (index_moves (fun () idx -> mop_index idx))

let pm_mops_in memo_of =
  Pattern_matcher.append
    (Pattern_matcher.with_ctx pm_views)
    (index_moves (fun ctx idx -> mop_index ~memo:(memo_of ctx) idx))

(* Stores into broadcasts *)

(* Whether [u] views a broadcast that stretches an axis of one element to more:
   several of its elements are then one cell, which a store through [u] would
   write once per element, in no order. In [row[c] = y[4r + c]], [y]'s four rows
   land on [row]. A broadcast that only adds axes of one, or empties one,
   stretches none. An index of a view keeps its axes after those it selects. *)
let rec broadcast u =
  let stretches x =
    let added = ndim u - ndim x in
    let stretched f t = Sint.equal f (Int 1) && not (Sint.equal t (Int 1)) in
    let from = List.init added (fun _ -> Int 1) @ shape x in
    List.exists2 stretched from (shape u)
    && not (List.exists (Sint.equal (Int 0)) (shape u))
  in
  (* A constant is no cell. *)
  let from x = (not (is_literal (base x))) && (stretches x || broadcast x) in
  match (op u, src u) with
  | Op.Expand, x :: _ -> from x
  (* A selection broadcasts its branches. *)
  | Op.Where, [ _; x; y ] -> from x || from y
  | (Op.Index | Op.Bitcast | Op.After), x :: _ -> broadcast x
  | _, x :: _ -> is_movement u && broadcast x
  | _, [] -> false

let refuse_broadcast_store dest =
  if broadcast dest then
    invalid_arg
      (Format.asprintf
         "a store into a broadcast of shape %a writes several elements into \
          one cell; store into the storage it views"
         pp_shape (shape dest));
  None

(* Large reductions *)

(* The axes of [x], a movement chain of shape [xs], that [x] is not expanded
   along, each with its size: those whose ranges reach the index into its
   base. *)
let unexpanded xs x =
  let rngs = List.mapi (fun i n -> range ~axis_type:Weak (Int n) [ i ]) xs in
  let rec through idxs u =
    if not (is_movement u) then idxs
    else
      let x = nth u 0 in
      through (Indexing.apply_movement_op (shape x) (marg u) idxs) x
  in
  let reached = ranges (sink (through rngs x)) in
  List.combine rngs (List.mapi (fun dim n -> (dim, n)) xs)
  |> List.filter_map (fun (r, axis) ->
      if Nodes.mem r reached then Some axis else None)

(* The fewest elements of a reduction that is split. *)
let split_threshold = 32768

(* The most elements the first reduction of a split outputs, enough to occupy a
   device with locals and upcasts. *)
let split_outputs = 1 lsl 22

(* A reduction smaller than this is not worth a kernel of its own. *)
let least_split = 8

(* A larger split would leave a second reduction that costs something. *)
let greatest_split = 256

(* A large reduction over few outputs is split into two kernels, to turn some of
   the reduction into outputs. The split axis moves last, so the second
   reduction reads it with the most locality. Where no divisor divides a reduced
   axis, the longest, if at least 8 times the largest split, is padded with the
   reduction's identity to a multiple of that split, an eighth more of the
   reduction at most: whisper's vocabulary of 51866, twice a prime, took 111 to
   244 us a row's maximum or sum in one workgroup of 32 threads, and takes about
   6 us in two kernels on an RTX 5000 Ada. *)
let split_reduceop reduce x =
  match (arg reduce, known_shape (shape x), known_shape (shape reduce)) with
  | Reduce { op = reduce_op; num_axes }, Some xs, Some rs
    when Helpers.prod rs > 0
         && Helpers.prod (List.take num_axes xs) >= split_threshold ->
      let limit = min greatest_split (split_outputs / Helpers.prod rs) in
      (* The reduced axes a split may cut, each with its size. *)
      let axes =
        List.filter (fun (dim, _) -> dim < num_axes) (unexpanded xs x)
      in
      (* [x] read as [divisor] runs of its axis [dim], [n] long. *)
      let split (x, dim, n, divisor) =
        let others = List.filter (( <> ) dim) (List.init (ndim x + 1) Fun.id) in
        let splitted =
          permute
            (unflatten x dim [ Int divisor; Int (n / divisor) ])
            (others @ [ dim ])
        in
        if Setting.value Setting.debug >= 3 then
          Format.printf "split %d: %a -> %a -> %a@." divisor pp_shape (shape x)
            pp_shape (shape splitted) pp_shape (shape reduce);
        let first =
          contiguous (rop splitted reduce_op (List.init num_axes Fun.id))
        in
        rop first reduce_op [ ndim reduce ]
      in
      let divided =
        let divisors =
          List.init (max 0 (limit - least_split + 1)) (fun k -> limit - k)
        in
        List.find_map
          (fun (dim, n) ->
            List.find_opt (fun d -> n mod d = 0) divisors
            |> Option.map (fun d -> (x, dim, n, d)))
          axes
      in
      let padded () =
        let long (_, n) = limit >= least_split && n >= 8 * limit in
        let longest a b = if snd b > snd a then b else a in
        match List.filter long axes with
        | [] -> None
        | axis :: rest ->
            let dim, n = List.fold_left longest axis rest in
            let extra = (limit - (n mod limit)) mod limit in
            let bounds =
              List.mapi
                (fun i _ -> if i = dim then Some (Int 0, Int extra) else None)
                xs
            in
            let value = identity_element reduce_op (dtype x) in
            Some (pad ~value x bounds, dim, n + extra, limit)
      in
      let cut = match divided with Some _ -> divided | None -> padded () in
      Option.map split cut
  | _ -> None

(* Inline calls *)

(* The greatest number of elements of [a], and [a] viewed as flat storage of
   them. A shrink from the start of storage of [a]'s greatest shape is that
   storage. *)
let flat_storage a =
  let sizes = max_shape a in
  let is_storage =
    op a = Op.Shrink
    && equal_shape (shape (nth a 0)) (ints sizes)
    && from_start a
  in
  let a = if is_storage then nth a 0 else a in
  let n = Helpers.prod sizes in
  ( n,
    if equal_shape (shape a) [ Int n ] then a
    else reshape (pad_to_max a) [ Int n ] )

(* What the parameter [p] of a body stands for, given the arguments [args]: the
   argument in its slot, viewed as flat storage if [p] holds storage, which the
   body views in its logical shape. A weak scalar takes the type of [p], as a
   weak value takes its use's. *)
let argument args p =
  let slot = (param_arg_of p).slot in
  let a = args.(slot) in
  let refuse fmt = Format.kasprintf invalid_arg ("argument %d " ^^ fmt) slot in
  let bound =
    match shape p with
    | [ Int size ] ->
        let n, flat = flat_storage a in
        if size = n then flat
        else refuse "of shape %a is not of size %d" pp_shape (shape a) size
    | _ when shape a <> [] ->
        refuse "has the shape %a, not a scalar's" pp_shape (shape a)
    | _ when Dtype.equal (dtype a) (Dtype.weak (dtype p)) -> cast a (dtype p)
    | _ -> a
  in
  if Dtype.equal (dtype p) (dtype bound) then bound
  else refuse "is a %a, not a %a" Dtype.pp (dtype a) Dtype.pp (dtype p)

(* What the parameters and the local storage of the body [b] of a call of [args]
   stand for in it, input and output alike: an argument that no parameter names
   is dropped. Local storage leaves the call's scope, so it takes fresh
   identities. *)
let bindings b args =
  let args = Array.of_list args in
  let bind u =
    match (op u, arg u) with
    | Op.Param, Param p when p.slot >= 0 -> Some (u, argument args u)
    | Op.Alloc, Param p ->
        Some (u, replace u ~arg:(Param { p with slot = unique_num () }))
    | _ -> None
  in
  List.filter_map bind (toposort ~calls:Skip b)

(* The body of the inline call [c] on its arguments. *)
let resolve_function c =
  if not (is_inline_call c) then None
  else
    let b = body c in
    Some (substitute ~calls:Skip ~pass:Once b (bindings b (List.tl (src c))))

(* Bitcasts *)

(* A bitcast that changes the element size is shifts on unsigned integers. *)
let expand_bitcast bc =
  let x = nth bc 0 in
  let ns = Dtype.itemsize (dtype bc) and os = Dtype.itemsize (dtype x) in
  if ns = os || on_disk x then None
  else
    let new_uint = Dtype.unsigned (dtype bc) in
    let tmp = bitcast x (Dtype.unsigned (dtype x)) in
    if (ns > os) [@mutate off "equal sizes are left alone above"] then
      let rate = ns / os in
      let lead = List.take (ndim x - 1) (shape x)
      and last = List.nth (shape x) (ndim x - 1) in
      let tmp = reshape tmp (lead @ [ Sint.(last // Int rate); Int rate ]) in
      let part i =
        let slice =
          List.init (ndim tmp) (fun a ->
              if a = ndim tmp - 1 then Some (Int i, Int (i + 1)) else None)
        in
        shl (cast (shrink tmp slice) new_uint) (int (8 * i * os))
      in
      let parts = List.init rate part in
      Some
        (bitcast
           (squeeze ~axis:(-1) (usum (List.hd parts) (List.tl parts)))
           (dtype bc))
    else
      let parts = List.init (os / ns) (fun i -> shr tmp (int (8 * i * ns))) in
      Some
        (bitcast
           (cast (flatten ~start:(-2) (stack ~axis:(-1) parts)) new_uint)
           (dtype bc))

(* Contiguous views *)

let strides_for_shape shape =
  fst
    (List.fold_right
       (fun s (strides, p) ->
         ((if Sint.equal s (Int 1) then Int 0 else p) :: strides, Sint.(p * s)))
       shape ([], Int 1))

(* The effects storage is ordered after decide nothing of where its elements
   lie: the rewrite of a view's index stops at them, a void node, and leaves the
   graphs they compute, which hold gathers and arithmetic on tensors that the
   index rules do not apply to, as they are. *)
let pm_stop_at_effects =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.v ~op:Op.Set.all ~dtype:[ Dtype.Void ] ()) (fun _ ->
            raise Bottom_up_gate);
      ])

(* The node that [u]'s elements are read from through its movements, and the
   flat index there of the element [rng]. *)
let flat_index u rng =
  let out =
    graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
      (index (flatten u) [ rng ])
      (Around_sources
         {
           before = pm_stop_at_effects;
           after = Pattern_matcher.concat [ pm_mops; Shape.symbolic ];
         })
  in
  if op out <> Op.Index then None
  else
    let b = nth out 0 and idxs = List.tl (src out) in
    if List.length idxs <> ndim b then None
    else
      let along acc i stride = add acc (mul i (sint_to_uop stride)) in
      let strides = strides_for_shape (shape b) in
      Some (b, List.fold_left2 along (int 0) idxs strides)

(* Whether [u] is a scalar parameter, which in a call's body stands for a bound
   variable. A variable has a name, and an unbound one leaves an index
   symbolic. *)
let is_scalar_param u =
  (op u = Op.Param || op u = Op.Extern)
  && addrspace u = Some Dtype.Alu
  && (param_arg_of u).name = None

(* Whether [u] is a number computed from constants and variables its call binds
   alone: it reads no storage, range or unbound variable. *)
let is_bound u =
  let known v =
    match op v with
    | Op.Param | Op.Extern -> is_bound_var v || is_scalar_param v
    | Op.Buffer | Op.Alloc | Op.Binary | Op.Range -> false
    | _ -> not (is_invalid v)
  in
  List.for_all known (toposort ~calls:Skip u)

(* The run of [n] elements of the bitcast [bc] from [first], viewed in its
   source, where it starts and ends on whole elements of it. *)
let run_in_source bc first n =
  let size = Int (element_size bc) and whole = Int (element_size (nth bc 0)) in
  let on_whole s =
    Sint.equal (ssimplify (sint_to_uop Sint.(s * size % whole))) (Int 0)
  in
  if not (on_whole first && on_whole n) then None
  else
    let start = Sint.(first * size // whole) in
    let count = ssimplify (sint_to_uop Sint.(n * size // whole)) in
    Some (shrink (flatten (nth bc 0)) [ Some (start, Sint.(start + count)) ])

(* The terms of the sum [u] that read [rng], a constant multiple of a sum taken
   term by term: of [(s + r / 8) * 8 + r % 8], [r / 8 * 8] and [r % 8]. *)
let rec terms_of rng u =
  if not (List.memq rng (toposort ~calls:Skip u)) then []
  else
    match (op u, src u) with
    | Op.Add, us -> List.concat_map (terms_of rng) us
    | Op.Mul, [ x; c ] when op c = Op.Const ->
        List.map (fun t -> mul t c) (terms_of rng x)
    | _ -> [ u ]

(* [u]'s elements are a run of the node they are read from when the flat index
   there is the range over them plus an offset that reads no range. The terms
   that read the range hold the variables it meets in a division, so the test
   holds at every value of them: a window of rows with a gap between them can be
   a run at one start and cross the gap at another.

   A bitcast's run is also a run of its source when it starts and ends on whole
   elements of the source at every value of the variables it reads. *)
let rec contiguous_view u =
  let numel = ssimplify (sint_to_uop (numel u)) in
  let rng = range ~axis_type:Weak numel [ 0 ] in
  let run (b, flat) =
    let first =
      ssimplify (substitute ~calls:Skip ~pass:Once flat [ (rng, int 0) ])
    in
    let offset = ssimplify (sub (usum (int 0) (terms_of rng flat)) rng) in
    match offset with
    | Int _ when is_bound (sint_to_uop first) -> (
        if op b <> Op.Bitcast then Some (b, first)
        else
          match (run_in_source b first numel, first) with
          | Some run, _ -> contiguous_view run
          | None, Int _ -> Some (b, first)
          | None, Sym _ -> None)
    | Int _ | Sym _ -> None
  in
  Option.bind (flat_index u rng) run

(* [x] broadcast to [s], the elements a store into a target of [s] writes. *)
let expand_to x s =
  if equal_shape (shape x) s then x
  else
    let ones = List.init (List.length s - ndim x) (fun _ -> Int 1) in
    expand (reshape x (ones @ shape x)) s

(* A run of [n] elements of the bitcast [bc] from [first] that starts or ends
   inside an element of [bc]'s source: a store of [x] into it stores the
   source's elements it touches, their bytes the run covers from [x] and the
   others as they were. *)
let store_into_cut bc first n x =
  let src0 = nth bc 0 in
  let per = element_size src0 / element_size bc in
  let start = first / per and stop = (first + n + per - 1) / per in
  let whole = shrink (flatten src0) [ Some (Int start, Int stop) ] in
  let word = Dtype.unsigned (dtype bc) in
  let words = bitcast whole word in
  let lo = first - (start * per) and m = (stop - start) * per in
  let kept a b =
    if a = b then [] else [ shrink words [ Some (Int a, Int b) ] ]
  in
  let parts = kept 0 lo @ [ bitcast x word ] @ kept (lo + n) m in
  store whole (bitcast (cat (List.hd parts) (List.tl parts)) (dtype src0))

(* A store through movements and bitcasts of storage, or of a state of it, whose
   elements are a run of whole elements of the storage stores the value's bits
   into that run: indexed through a bitcast that changes the element size, the
   target would be shifts of loaded values. A run at a constant start that cuts
   elements of the storage stores the whole elements it touches. A store into a
   bitcast of the storage itself is left to the rule that bitcasts its value, as
   is one whose only bitcast that changes the element size is the outermost. Any
   other target of storage through such a bitcast is refused. *)
let store_into_run dst x =
  let rec through_bitcast u =
    op u = Op.Bitcast || (is_movement u && through_bitcast (nth u 0))
  in
  let rec resizes u =
    match op u with
    | Op.Bitcast ->
        element_size u <> element_size (nth u 0) || resizes (nth u 0)
    | _ -> is_movement u && resizes (nth u 0)
  in
  let of_storage u = has_buffer_identity ~after_ok:true u in
  if not (through_bitcast dst) then None
  else if op dst = Op.Bitcast && of_storage (nth dst 0) then None
  else
    let n b =
      Sint.(numel dst * Int (element_size dst) // Int (element_size b))
    in
    (* The value's elements, one for each of the target's, as [b]'s type. *)
    let value b = bitcast (flatten (expand_to x (shape dst))) (dtype b) in
    (* A bitcast left once the outermost moves to the value. *)
    let left = if op dst = Op.Bitcast then nth dst 0 else dst in
    let refused () =
      if
        resizes left
        && has_buffer_identity (storage_base dst)
        && not (on_disk dst)
      then
        invalid_arg
          "a store through a bitcast to a type of another size writes a run of \
           its storage's bytes, which begins and ends on whole elements of the \
           storage where a bound variable places either end; these bytes are \
           no such run: store each run apart, or whole elements"
      else None
    in
    match contiguous_view dst with
    | Some (b, first) when of_storage b ->
        let run = shrink (flatten b) [ Some (first, Sint.(first + n b)) ] in
        Some (store run (value b))
    | Some (b, Int first) when op b = Op.Bitcast -> (
        match n b with
        | Int n -> Some (store_into_cut b first n (value b))
        | Sym _ -> refused ())
    | _ -> refused ()

(* Whether a copy stored into [u] lands in place: [u] is storage, or views a run
   of its elements at a constant start, which {!Schedule} lowers to a copy. *)
let takes_copy u =
  has_buffer_identity ~after_ok:true u
  || all_known (shape u)
     &&
     match contiguous_view u with
     | Some (b, Int _) -> has_buffer_identity ~after_ok:true b
     | _ -> false

(* Arguments of calls compiled on their own *)

let viewing = Op.Set.union Op.Set.movement (ops Op.[ Bitcast; After ])

(* Whether [a] is movements, bitcasts and states of storage, or of a stage,
   which rangeify stores. *)
let rec views_storage a =
  Indexing.kernel_boundary a
  || (Op.Set.mem (op a) viewing && views_storage (nth a 0))

(* [a] as one shrink of storage, or of a state of it, where its elements are a
   run of the storage's, of its type ({!contiguous_view}), through any
   movements: the form a call takes as it is ({!Indexing.run_of_stored}). *)
let as_run a =
  if
    Indexing.kernel_boundary a
    || (op a = Op.Shrink && Indexing.kernel_boundary (nth a 0))
    || not (views_storage a)
  then a
  else
    match contiguous_view a with
    | Some (b, first)
      when Indexing.kernel_boundary b && Dtype.equal (dtype b) (dtype a) ->
        shrink (flatten b) [ Some (first, Sint.(first + numel a)) ]
    | _ -> a

(* Whether the call [c] only reads its argument [i], the run [a] of storage,
   outside loops, and [a] starts elsewhere than its parameter assumes, where new
   storage, on a 16-byte boundary, starts as it does: rune's jit makes storage
   at its inputs' phases, and a kernel's placeholder takes the boundary. Storage
   the call also writes is not such an argument: {!Schedule} copies it, in the
   loop where the call runs in one, and a copy made here would be made once. *)
let reads_off_start c ~written ~starts i a =
  let only_reads =
    match written with Some w -> not (List.mem i w) | None -> false
  in
  only_reads
  &&
  match List.assoc_opt i (Lazy.force starts) with
  | None -> false
  | Some param ->
      (not (Indexing.moves_with_loop a))
      && (not (fits_start ~param (storage_phase a)))
      && fits_start ~param allocated_start
      && not (reads_storage_written c i)

(* What the call [c], compiled on its own, takes for its argument [i], [a],
   where [a] is a run of storage's elements: a copy of the run in new storage,
   where the storage's start does not suit the parameter; the storage, where the
   run is its leading elements, which the call finds there by its parameter's
   shape; else one shrink of the storage. Any other argument stays, for
   {!Rangeify.get_kernel_graph} to store whole. *)
let call_argument c ~written ~starts i a =
  let a = as_run a in
  let of_storage = Indexing.kernel_boundary a in
  if not (of_storage || Indexing.run_of_stored a) then a
  else if reads_off_start c ~written ~starts i a then
    let buf = alloc ?device:(device a) (shape a) (dtype a) in
    after buf [ store buf a ]
  else if (not of_storage) && from_start a then nth a 0
  else a

let call_storage c =
  if is_inline_call c || not (Indexing.compiled_on_its_own c) then None
  else
    let args = List.tl (src c) in
    let written = Shape.written_params (body c) in
    let starts = lazy (Shape.param_starts (body c)) in
    let args' = List.mapi (call_argument c ~written ~starts) args in
    if List.for_all2 ( == ) args args' then None
    else Some (replace c ~src:(nth c 0 :: args'))

(* Copies and stages *)

(* Copies always cross devices, and read a whole buffer: SDMA engines cannot
   copy from an offset. *)
let copy_to_anon_store x copy =
  let x = pad_to_max x in
  let buf = alloc ?device:(device copy) [ Int (max_numel x) ] (dtype copy) in
  let buf = reshape buf (ints (max_shape x)) in
  shrink_to (after buf [ store buf x ]) (List.map Option.some (shape copy))

(* A copy across devices reads a whole buffer. *)
let materialize_cross_device_src dest src =
  if
    Option.is_none (device src)
    || same_device dest src
    || has_buffer_identity ~after_ok:true src
  then None
  else Some (store dest (contiguous src))

(* Rules *)

let pm_inline_calls =
  Pattern_matcher.v (fun () ->
      [ rule (Upat.op Op.Call ~name:"c") (fun m -> resolve_function (m "c")) ])

(* A loop runs its call once a trip, each trip reading what the trips before
   wrote. Inlined, the call's stores would each run once over every trip, so the
   call stays a call, compiled on its own. A loop of lanes' call is marked too,
   and inlined whole by {!lane_kernel}. An end of an end of a call is one end
   over both ranges, the outer end's first. *)
let pm_loop_calls =
  let loop = Upat.v ~op:(ops Op.[ End; Backedge ]) ~name:"e" () in
  Pattern_matcher.v (fun () ->
      [
        rule loop (fun m ->
            let e = m "e" in
            let x = nth e 0 and rest = List.tl (src e) in
            match (op e, op x, arg x) with
            | Op.End, Op.End, _ when op (nth x 0) = Op.Call ->
                Some (end_ (nth x 0) (rest @ List.tl (src x)))
            | _, Op.Call, Call info when is_inline_call x ->
                let x = replace x ~arg:(Call { info with precompile = true }) in
                Some (replace e ~src:(x :: rest))
            | _ -> None);
      ])

let pm_disk_copy =
  let movement =
    Upat.v ~op:(Op.Set.union Op.Set.movement (ops [ Op.Bitcast ])) ~name:"x" ()
  in
  Pattern_matcher.v (fun () ->
      [
        (* A disk copy reads its source without materialising its movements and
           bitcasts. *)
        rule
          (Upat.f (Upat.f movement Op.Stage) Op.Copy ~name:"copy")
          (fun m ->
            let x = m "x" in
            if on_disk x then Some (replace (m "copy") ~src:[ x ]) else None);
        (* The movements and bitcasts move to the copy's result: views exposed
           here are no longer normalised into parameters, and a shrink or
           reshape left behind would store a temporary on the disk. *)
        rule (Upat.f movement Op.Copy ~name:"copy") (fun m ->
            let x = m "x" in
            if not (on_disk x) then None
            else
              let copy = replace (m "copy") ~src:[ nth x 0 ] in
              Some (with_first x copy));
      ])

(* An effect without the movements, indices and bitcasts over it. *)
let rec walk_mop u =
  match op u with
  | Op.Index | Op.Bitcast -> walk_mop (nth u 0)
  | Op.After ->
      let x = walk_mop (nth u 0) in
      if x == nth u 0 then u else with_first u x
  | _ -> if is_movement u then walk_mop (nth u 0) else u

let earliest_rewrites =
  let var = Upat.var in
  let buf_store_src = Upat.store (var "buf") [ var "src" ] in
  Pattern_matcher.append Shape.mop_cleanup
    (Pattern_matcher.v (fun () ->
         [
           rule
             (Upat.op Op.Store ~allow_any_len:true
                ~src:[ var "dest"; Upat.wild ])
             (fun m -> refuse_broadcast_store (m "dest"));
           rule (Upat.op Op.Call ~name:"c") (fun m -> call_storage (m "c"));
           rule
             (Upat.op Op.Reduce ~name:"reduce" ~src:[ var "x" ])
             (fun m -> split_reduceop (m "reduce") (m "x"));
           (* Copies *)
           (* A copy to the device of its source is a no-op: a stage
            materialises on the same device. *)
           rule
             (Upat.op Op.Copy ~name:"copy" ~allow_any_len:true ~src:[ var "x" ])
             (fun m ->
               let x = m "x" in
               if same_device x (m "copy") then Some x else None);
           (* A store to storage on another device is a copy, so a copy stored
              into storage on its device, or into a run of its elements, is the
              store: the copy lands in place, where a copy into storage of its
              own and a store of that would hold both. *)
           rule
             (Upat.op Op.Store
                ~src:
                  [
                    var "dst";
                    Upat.op Op.Copy ~name:"cpy" ~allow_any_len:true
                      ~src:[ var "x" ];
                  ])
             (fun m ->
               let dst = m "dst" in
               if same_device dst (m "cpy") && takes_copy dst then
                 Some (store dst (m "x"))
               else None);
           (* Any other copy stores into new call-local storage on its
              device. *)
           rule
             (Upat.op Op.Copy ~name:"copy" ~allow_any_len:true ~src:[ var "x" ])
             (fun m -> Some (copy_to_anon_store (m "x") (m "copy")));
           (* Stages *)
           (* A stage of a materialised value, or of a copy, which materialises
            itself, is a no-op. *)
           rule
             (Upat.op Op.Stage ~src:[ var "x" ])
             (fun m ->
               let x = m "x" in
               if has_buffer_identity ~after_ok:true x || op x = Op.Copy then
                 Some x
               else None);
           rule
             (Upat.op Op.Store
                ~src:
                  [
                    Upat.op Op.Reshape ~allow_any_len:true ~src:[ var "dst" ];
                    Upat.op Op.Reshape ~allow_any_len:true ~src:[ var "src" ];
                  ])
             (fun m ->
               let dst = m "dst" and src = m "src" in
               if equal_shape (shape dst) (shape src) then Some (store dst src)
               else None);
           (* Stores *)
           (* The store across devices is the copy: its value materialises on
            its own device first. *)
           rule
             (Upat.op Op.Store ~src:[ var "dest"; var "src" ])
             (fun m -> materialize_cross_device_src (m "dest") (m "src"));
           (* A store of a storage's own contents into itself. *)
           rule
             (Upat.after (var "buf")
                [
                  Upat.store (var "buf")
                    [ Upat.after ~name:"a1" (var "buf") [ buf_store_src ] ];
                ])
             (fun m -> Some (m "a1"));
           (* A store into a reshape over a bitcast reshapes the value
              instead. *)
           rule
             (Upat.op Op.Store
                ~src:[ Upat.op Op.Reshape ~name:"dst"; var "src" ])
             (fun m ->
               let dst = m "dst" in
               if op (base dst) <> Op.Bitcast then None
               else
                 let view = nth dst 0 in
                 let value = expand_to (m "src") (shape dst) in
                 Some (store view (reshape value (shape view))));
           rule
             (Upat.op Op.Store ~src:[ var "dst"; var "src" ])
             (fun m -> store_into_run (m "dst") (m "src"));
           (* A store into a bitcast of storage bitcasts the value instead. *)
           rule
             (Upat.op Op.Store
                ~src:[ Upat.op Op.Bitcast ~src:[ var "target" ]; var "src" ])
             (fun m ->
               let target = m "target" in
               Some (store target (bitcast (m "src") (dtype target))));
           rule (Upat.op Op.Bitcast ~name:"bc") (fun m ->
               expand_bitcast (m "bc"));
           (* Empty values *)
           rule
             (Upat.op Op.Reduce ~name:"reduce" ~src:[ var "x" ])
             (fun m ->
               let reduce = m "reduce" in
               match arg reduce with
               | Reduce { op; _ }
                 when has_empty_axis (shape (m "x"))
                      && not (has_empty_axis (shape reduce)) ->
                   Some (const_like reduce (identity_element op (dtype reduce)))
               | _ -> None);
           rule
             (Upat.v
                ~op:(Op.Set.diff Op.Set.all (ops [ Op.Sink ]))
                ~name:"x" ())
             (fun m ->
               let x = m "x" in
               match shape_opt x with
               | Some s when has_empty_axis s ->
                   Some (const_like x (`Int Bigint.zero))
               | _ -> None);
           (* Effects lose their movements. *)
           rule (Upat.op Op.Sink ~name:"s") (fun m ->
               let s = m "s" in
               let kept = List.filter (fun u -> op u <> Op.Noop) (src s) in
               Some (replace s ~src:(List.map walk_mop kept)));
           rule (Upat.op Op.After ~name:"s") (fun m ->
               let s = m "s" in
               let kept =
                 List.filter (fun u -> op u <> Op.Noop) (List.tl (src s))
               in
               Some (replace s ~src:(nth s 0 :: List.map walk_mop kept)));
         ]))

(* Sequencing

   A graph's effects run once each, ordered by the states they name
   ({!Ops.after}). [sequence] states that order in the graph: each storage's
   states become one chain, each state over the one before, listing the one
   effect (or the stores of one disjoint write) that makes it; every read names
   the state of the chain it reads, and every effect the state it writes over.
   Joins and writes over one state disappear: the schedule orders a chain. *)

let is_storage u =
  match op u with
  | Op.Buffer | Op.Alloc -> true
  | Op.Param | Op.Extern -> addrspace u <> Some Dtype.Alu
  | _ -> false

let rec state_node u =
  if is_storage u then Some u
  else
    match op u with
    | Op.After when is_join u -> state_node (nth u 0)
    | Op.After -> Some u
    | Op.Bitcast | Op.Index -> state_node (nth u 0)
    | _ when is_movement u -> state_node (nth u 0)
    | _ -> None

(* [s], movements of a bitcast of one element size, as the same movements of the
   bitcast's source. *)
let rec same_size_bitcast s =
  match op s with
  | Op.Bitcast when Dtype.itemsize (dtype s) = Dtype.itemsize (dtype (nth s 0))
    ->
      Some (nth s 0)
  | _ when is_movement s ->
      Option.map (fun x -> with_first s x) (same_size_bitcast (nth s 0))
  | _ -> None

(* Storage and effects as a refusal names them. *)
let pp_storage ppf s =
  Format.fprintf ppf "the storage in slot %d" (param_arg_of s).slot

let describe e =
  match (op e, arg e) with
  | Op.Store, _ -> (
      let dst = nth e 0 in
      match contiguous_view dst with
      | Some (b, Int lo) when Dtype.equal (dtype b) (dtype dst) ->
          Printf.sprintf "the store into elements %d to %d" lo
            (lo + max_numel dst - 1)
      | _ -> Format.asprintf "a store of shape %a" pp_shape (shape dst))
  | Op.Call, _ -> "a call"
  | _ -> "a loop"

(* An inlined body lists its effects in a sink. *)
let rec listed_effects d =
  if op d = Op.Sink then List.concat_map listed_effects (src d) else [ d ]

(* Whether the effects of [sink], of nodes [nodes], are one chain per storage
   already, which [sequence] leaves as it is: each is a store into storage, or a
   view of it, listed alone by an After over that storage, the only write of the
   storage that [key] names; no join, no value ordered after effects, and the
   sink, or a sink it lists, lists no effect. *)
let chained ~key nodes sink =
  let written = Tbl.create 4 in
  let rec viewed u = if is_movement u then viewed (nth u 0) else u in
  let plain u =
    match (op u, src u) with
    | Op.After, [ x; d ] -> (
        op d = Op.Store
        && is_storage x
        && viewed (nth d 0) == x
        &&
        match key u with
        | Some s when not (Tbl.mem written s) ->
            Tbl.replace written s ();
            true
        | _ -> false)
    | (Op.After | Op.Call | Op.End | Op.Backedge | Op.Linear), _ -> false
    | _ -> true
  in
  let runs x =
    Op.Set.mem (op x) (ops Op.[ Store; Call; End; Backedge; Linear ])
  in
  List.for_all plain nodes
  && not (List.exists runs (List.concat_map listed_effects (src sink)))

(* Loops of lanes ({!Ops.end_}) *)

(* A range of lanes: a weak range, or the [0] that a range of one point
   simplifies to. *)
let lane_range r =
  (op r = Op.Const && arg r = Const (`Int Bigint.zero))
  || (op r = Op.Range && Axis_type.equal (axis_type r) Axis_type.Weak)

let loop_of_lanes e =
  op e = Op.End
  && op (nth e 0) = Op.Backedge
  && op (nth (nth e 0) 0) = Op.Call
  && List.for_all lane_range (List.tl (src e))

let lane_steps nodes =
  List.filter_map
    (fun u -> if loop_of_lanes u then Some (nth u 0) else None)
    nodes

(* The storage [a] views and the index of its element [i], or [None] where [a]
   is no view of storage whose elements its index places, as through a bitcast
   that changes the element's size, whose index counts other elements. *)
let placed a i =
  if not (views_storage a) then None
  else
    match flat_index a i with
    | Some (b, e) when has_buffer_identity ~after_ok:true b ->
        Some (whole (storage_base b), simplify e)
    | _ -> None

(* The index of [a]'s elements that {!same_view} and {!check_lanes} place, one
   range for each size. *)
let element_range a = range ~axis_type:Weak (numel a) [ -1 ]

(* Whether [a] and [b] view the same elements of one storage, through whatever
   states: one carry. *)
let same_view a b =
  Sint.equal (numel a) (numel b)
  &&
  let i = element_range a in
  match (placed a i, placed b i) with
  | Some (s, e), Some (s', e') -> s == s' && e == e'
  | _ -> false

(* Whether [u] calls code, which no lane runs inline. *)
let given_as_code u =
  op u = Op.Call && not (op (body u) = Op.Sink && arg (body u) = No_arg)

(* Whether [u] is a loop of calls: an end or a back edge around a call or
   another loop. *)
let holds_loop u =
  (op u = Op.End || op u = Op.Backedge)
  && List.mem (op (nth u 0)) Op.[ Call; Backedge; Linear; End ]

let check_lane_writes e =
  let writes_buffer u =
    op u = Op.Store && op (storage_base (nth u 0)) = Op.Buffer
  in
  let step = body (nth (nth e 0) 0) in
  if List.exists writes_buffer (toposort ~calls:Enter step) then
    invalid_arg
      "a loop of lanes writes storage its step is not passed: pass each lane's \
       row of it"

(* The loop of lanes [e] checked: the slot of its flag's carry, and the slots of
   its other carries. *)
let check_lanes e =
  let fail fmt = Format.kasprintf invalid_arg ("a loop of lanes " ^^ fmt) in
  let be = nth e 0 in
  let c = nth be 0 and trips = nth be 1 and flag = nth be 2 in
  let l =
    match List.tl (src e) with
    | [ l ] -> l
    | rs ->
        fail "ends over one weak range, and this one over %d" (List.length rs)
  in
  (match op trips with
  | Op.Const when arg trips = Const (`Int Bigint.zero) -> ()
  | Op.Range when Axis_type.equal (axis_type trips) Axis_type.Loop -> ()
  | Op.Range ->
      fail "counts its trips in a Loop range, and its back edge's is %a"
        Axis_type.pp (axis_type trips)
  | o ->
      fail "counts its trips in a Loop range, and its back edge's is %a" Op.pp o);
  (* The step runs inline in the lanes' kernel, and so does every call its body
     reaches: none holds a loop, and none is code. *)
  let reached = c :: toposort ~calls:Enter (body c) in
  if List.exists holds_loop reached then
    fail "runs a step of tensors, and its step holds a loop of its own";
  (match List.find_opt given_as_code reached with
  | Some u ->
      let name =
        match arg (body u) with
        | Kernel { name; _ } -> "the kernel " ^ name
        | _ -> "a kernel"
      in
      if u == c then
        fail "runs a step of tensors, and its step is %s, given as code" name
      else
        fail "runs a step of tensors, and its step calls %s, given as code" name
  | None -> ());
  let written =
    match Shape.written_params (body c) with
    | Some w -> w
    | None ->
        fail
          "runs a step whose body shows the storage it writes, and its step's \
           body hides it"
  in
  let args = Array.of_list (src_without_body c) in
  let at l' e = substitute ~calls:Skip ~pass:Once e [ (l, l') ] in
  (* A written argument is a view of storage that moves with the lanes, a fixed
     step between two lanes' first elements and a lane's elements within less
     than it. *)
  let carry k a =
    let i = element_range a in
    match placed a i with
    | _ when Nodes.mem trips (ranges a) ->
        fail
          "writes its argument %d, which moves with the trips: a carry is each \
           lane's own row, the same at every trip"
          k
    | None -> fail "writes its argument %d, which is no view of storage" k
    | Some (s, _) when Dtype.Value.to_int (vmax l) = 0 -> s
    | Some (s, e) -> (
        let refuse_row fmt =
          fail
            ("writes its argument %d, " ^^ fmt ^^ ": write each lane's own row")
            k
        in
        match ssimplify (sub (at (add l (int 1)) e) e) with
        | Int 0 -> refuse_row "the same for every lane"
        | Sym _ -> refuse_row "whose lanes lie no fixed step apart"
        | Int step ->
            let within =
              simplify
                (sub e (substitute ~calls:Skip ~pass:Once e [ (i, int 0) ]))
            in
            let span =
              Dtype.Value.to_int (vmax within)
              - Dtype.Value.to_int (vmin within)
            in
            if span >= abs step then refuse_row "whose lanes' elements overlap";
            s)
  in
  let carries = List.map (fun k -> (k, carry k args.(k))) written in
  List.iter
    (fun (k, _) ->
      List.iter
        (fun (j, _) ->
          if k < j && same_view args.(k) args.(j) then
            fail
              "writes its argument %d through its argument %d too: pass a \
               written row once"
              k j)
        carries)
    carries;
  (* What an argument reads, its effects apart: a state of storage made before
     the loop is no write of it. *)
  let reads a s =
    Ops.reaches ~calls:Skip
      ~gate:(fun n -> not (Dtype.equal (dtype n) Dtype.Void))
      a s
  in
  Array.iteri
    (fun j a ->
      List.iter
        (fun (k, s) ->
          if j <> k && reads a s && not (same_view args.(k) a) then
            fail
              "reads the storage its argument %d writes, through its argument \
               %d: pass each lane's own row, once"
              k j)
        carries)
    args;
  if not (Dtype.equal (dtype flag) Dtype.Bool && max_numel flag = 1) then
    fail
      "stops each lane on its own flag, one boolean, and its flag is %d of %a"
      (max_numel flag) Dtype.pp (dtype flag);
  match List.partition (fun (k, _) -> same_view args.(k) flag) carries with
  | [ (f, _) ], others -> (f, List.map fst others)
  | _ -> fail "stops each lane on its own flag, a view its call writes"

(* A loop outside a kernel runs one call each trip: an end of a call over loop
   ranges, an end of such an end, or a back edge of a call over a loop range,
   which reads its flag from storage of one boolean. An end of a store, nested
   or not, is a kernel's; an end of a group runs several effects, whatever they
   are. *)
let check_loop e =
  if op e = Op.Backedge && Nodes.cardinal (ranges (nth e 2)) > 0 then
    invalid_arg
      "a back edge outside a kernel reads its flag from storage of one \
       boolean, and this flag moves with ranges: a flag at each lane is a loop \
       of lanes', an end over the lanes of the back edge";
  let rec innermost u = if op u = Op.End then innermost (nth u 0) else u in
  let rec runs u =
    match op u with
    | Op.Call | Op.Backedge | Op.Linear -> true
    | Op.End -> runs (innermost u)
    | Op.Sink -> List.exists runs (src u)
    | _ -> is_group u
  in
  let x = nth e 0 in
  let ranges = if op e = Op.End then List.tl (src e) else [ nth e 1 ] in
  let name u =
    match op u with
    | Op.Backedge -> "a back edge"
    | Op.End -> "an end"
    | Op.Linear -> "a linear of calls"
    | Op.Store -> "a store"
    | _ when is_group u -> "a group of effects"
    | o -> Format.asprintf "%a" Op.pp o
  in
  let calls = op (innermost x) = Op.Call && (op e = Op.End || op x = Op.Call) in
  if (not calls) && (op e = Op.Backedge || runs x) then
    invalid_arg
      (Printf.sprintf
         "a loop outside a kernel runs one call each trip, and this %s runs \
          %s: make it the body of a call (Ops.call), and loop that call"
         (if op e = Op.End then "end" else "back edge")
         (name (if op e = Op.End then innermost x else x)));
  let other r = op r = Op.Range && not (is_loop_range r) in
  match List.find_opt other ranges with
  | Some r when calls ->
      invalid_arg
        (Format.asprintf
           "a loop of a call runs over ranges of axis type %a, and its range \
            %s is %a: make the range with ~axis_type:Loop"
           Axis_type.pp Axis_type.Loop
           (String.concat "," (List.map string_of_int (axis_id r)))
           Axis_type.pp (axis_type r))
  | _ -> ()

(* The storage a node is, or is a state or view of. Parameters of one slot are
   one storage, named by the first met. *)
let storage_key () =
  let by_slot = Hashtbl.create 1 in
  let of_slot s =
    let slot = (op s, (param_arg_of s).slot) in
    match Hashtbl.find_opt by_slot slot with
    | Some first -> first
    | None ->
        Hashtbl.replace by_slot slot s;
        s
  in
  fun u ->
    match Option.map (fun st -> whole (storage_base st)) (state_node u) with
    | Some s when is_storage s -> (
        match op s with Op.Param | Op.Extern -> Some (of_slot s) | _ -> Some s)
    | _ -> None

(* The calls an effect runs, or its store. *)
let rec accesses e =
  match op e with
  | Op.Store | Op.Call -> [ e ]
  | Op.Linear -> List.concat_map accesses (src e)
  | Op.End | Op.Backedge -> accesses (nth e 0)
  | _ -> []

(* What an access writes, unless it is a call whose body does not show it. *)
let written_args access =
  if op access = Op.Store then Some [ nth access 0 ]
  else
    let args = src_without_body access in
    Option.map
      (fun written -> List.filteri (fun i _ -> List.mem i written) args)
      (Shape.written_params (body access))

(* Whether [a] runs after [b]: [b] is among what [a] reads or waits for. *)
let depends a b = Nodes.mem b (backward_slice ~calls:Skip a)
let listed_by after = List.concat_map listed_effects (List.tl (src after))

(* Whether the state [p] has the effect [e] in its chain. *)
let rec in_chain p e =
  match state_node p with
  | Some x when op x = Op.After ->
      List.memq e (listed_by x) || in_chain (nth x 0) e
  | _ -> false

(* An effect in the list of an After over a state of [storage], behind the
   effects [earlier], the closest first. *)
type listing = { storage : Ops.t; state : Ops.t; earlier : Ops.t list }

type effects = {
  key : Ops.t -> Ops.t option;
      (* The storage a node is, or is a state or view of. *)
  inner : unit Tbl.t;
      (* The nodes a loop runs, which are no effects of their own. *)
  listings : listing list Tbl.t; (* Each effect's listings, last first. *)
  disjoint : Ops.t Tbl.t;
      (* The disjoint write that each of its effects is part of. *)
}

let is_effect fx u =
  (not (Tbl.mem fx.inner u))
  &&
  match op u with
  | Op.Store | Op.Call -> true
  | Op.End | Op.Backedge -> (
      match op (nth u 0) with
      | Op.Call | Op.Linear | Op.Store | Op.End | Op.Backedge -> true
      | _ -> false)
  | _ -> false

let effects_of ~key nodes =
  let inner = Tbl.create 4 in
  let rec mark_inner u =
    Tbl.replace inner u ();
    match op u with
    | Op.Linear -> List.iter mark_inner (src u)
    | Op.End | Op.Backedge -> mark_inner (nth u 0)
    | _ -> ()
  in
  let steps = lane_steps nodes in
  let visit_loop u =
    if op u = Op.End || op u = Op.Backedge then (
      if loop_of_lanes u then ignore (check_lanes u)
      else if not (List.memq u steps) then check_loop u;
      mark_inner (nth u 0))
  in
  List.iter visit_loop nodes;
  let listings = Tbl.create 4 and disjoint = Tbl.create 4 in
  let visit_after u =
    if op u = Op.After && not (is_join u) then (
      let listed = listed_by u in
      if is_disjoint u then List.iter (fun e -> Tbl.replace disjoint e u) listed;
      let list_over storage earlier e =
        let listing = { storage; state = u; earlier } in
        Tbl.push listings e listing;
        e :: earlier
      in
      Option.iter
        (fun s -> ignore (List.fold_left (list_over s) [] listed))
        (key u))
  in
  List.iter visit_after nodes;
  { key; inner; listings; disjoint }

(* The storage an effect writes: its destinations, or, where its body shows
   none, the storage of the Afters that list it. *)
let writes fx e =
  let destinations c =
    List.filter_map fx.key (Option.value (written_args c) ~default:[])
  in
  match List.concat_map destinations (accesses e) with
  | [] -> dedup_nodes (List.map (fun l -> l.storage) (Tbl.listed fx.listings e))
  | written -> dedup_nodes written

(* How far the walk has come with a node. *)
type mark = Visiting | Done

(* The nodes of [sink] in the order they run: sources in order, and an effect
   after the state that each After listing it is over, and after the effects
   listed before it there, where it writes that After's storage. [after x1 [k]]
   puts [k] over [x1] wherever the walk first reaches [k], so no item of the
   sink, group or value reached first decides its place. A listing again on a
   state that already holds [k] orders nothing. *)
let run_order fx sink =
  let marks = Tbl.create 4 and order = ref [] in
  let rec visit u =
    match Tbl.find_opt marks u with
    | Some Done -> ()
    | Some Visiting ->
        invalid_arg "an effect is listed over a state that needs it"
    | None ->
        Tbl.replace marks u Visiting;
        (if is_effect fx u then
           let written = writes fx u in
           List.iter (visit_before u written)
             (List.rev (Tbl.listed fx.listings u)));
        List.iter visit (if op u = Op.Call then List.tl (src u) else src u);
        Tbl.replace marks u Done;
        order := u :: !order
  and visit_before u written { storage; state; earlier } =
    let over = nth state 0 in
    if
      List.memq storage written
      && (not (in_chain over u))
      && not (List.memq u earlier)
    then (
      visit over;
      let visit_earlier e =
        if Tbl.find_opt marks e <> Some Done && List.memq storage (writes fx e)
        then visit e
      in
      List.iter visit_earlier (List.rev earlier))
  in
  visit sink;
  List.rev !order

(* A disjoint write under way: the After that marks it, the state it is over,
   and its effects so far. *)
type group = { mark : Ops.t; over : Ops.t; stores : Ops.t list }

(* The effect that made a state, and the state's place in its chain. *)
type maker = { by : Ops.t; place : int }

type chains = {
  fx : effects;
  rebuilt : Ops.t Tbl.t; (* What each node becomes, where it changes. *)
  last : Ops.t Tbl.t; (* The last state of each storage written so far. *)
  groups : group Tbl.t; (* The disjoint write under way on each storage. *)
  made : (Ops.t * Ops.t) list Tbl.t;
      (* The states each effect makes, by storage. *)
  makers : maker Tbl.t; (* What made each state. *)
  mutable started : Ops.t list; (* The storage written so far, last first. *)
  mutable bare : Ops.t list; (* The effects that write no storage, last first. *)
}

let rebuilt ch x = Option.value (Tbl.find_opt ch.rebuilt x) ~default:x
let last_state ch s = Option.value (Tbl.find_opt ch.last s) ~default:s

(* The disjoint write on [s] under way that [e] is part of. *)
let group_of ch e s =
  match (Tbl.find_opt ch.fx.disjoint e, Tbl.find_opt ch.groups s) with
  | Some mark, Some g when g.mark == mark -> Some g
  | _ -> None

(* The state of [s] that [e] writes over. *)
let state_under ch e s =
  match group_of ch e s with Some g -> g.over | None -> last_state ch s

(* [x], movements of a state, over the state [st] instead. A view of the
   storage, as a body's parameter of a run, stays. *)
let rec reroot ch x st =
  if is_storage x then
    if shape_opt x = shape_opt st && Dtype.equal (dtype x) (dtype st) then st
    else x
  else
    match op x with
    | Op.After -> reroot ch (nth x 0) st
    | Op.Bitcast -> with_first x (reroot ch (nth x 0) st)
    | _ when is_movement x -> with_first x (reroot ch (nth x 0) st)
    | _ -> rebuilt ch x

(* Refuses two writes over one state: the effect [e] writes each storage [s]
   over a state [t], which each listing of [e] must name, through the state it
   is over, an effect listed before [e] or [e]'s written arguments, unless [e]
   reads what the write that made [t] left. A listing that names an older state
   lists [e] beside that write, and which of the two lands last would be the
   walk's choice. A write that no After of its storage lists is over the state
   its destination names. Storage that nothing has written has no maker, and no
   write over it a sibling. *)
let refuse_siblings ch e written =
  let names s t x =
    match state_node (rebuilt ch x) with
    | Some x -> (if is_storage x then s else x) == t
    | None -> false
  in
  let written_names s t access =
    List.exists
      (fun a -> Option.equal ( == ) (ch.fx.key a) (Some s) && names s t a)
      (Option.value (written_args access) ~default:[])
  in
  let refuse_unordered s t =
    match Tbl.find_opt ch.makers t with
    | Some { by; _ }
      when not (List.exists (written_names s t) (accesses e) || depends e by) ->
        invalid_arg
          (Format.asprintf
             "two writes over one state of %a: %s and %s are each over it; \
              list one over the After of the other, or list both in one After"
             pp_storage s (describe e) (describe by))
    | _ -> ()
  in
  let listings = Tbl.listed ch.fx.listings e in
  let check_listing { storage = s; state; earlier } =
    let over = nth state 0 and t = state_under ch e s in
    let makes_it d =
      List.exists (fun (s', st) -> s' == s && st == t) (Tbl.listed ch.made d)
    in
    if
      List.memq s written
      && Option.is_none (group_of ch e s)
      && not (names s t over || List.exists makes_it earlier || in_chain over e)
    then refuse_unordered s t
  in
  let check_unlisted s =
    if not (List.exists (fun l -> l.storage == s) listings) then
      refuse_unordered s (state_under ch e s)
  in
  List.iter check_listing listings;
  List.iter check_unlisted written

(* The part [u] of the effect [e], which writes [written], on the states it
   reads and writes over. *)
let rec rebuild_effect ch e written u =
  (* A destination, or an argument a call writes, is the storage as the effect
     runs: the state its write is over. *)
  let destination a =
    match ch.fx.key a with
    | Some s when List.memq s written -> reroot ch a (state_under ch e s)
    | _ -> rebuilt ch a
  in
  match op u with
  | Op.Store -> (
      let dst = destination (nth u 0) in
      let rest = List.map (rebuilt ch) (List.tl (src u)) in
      (* A store through a bitcast of a state, of one element size, stores the
         value's bits into the state. *)
      match (same_size_bitcast dst, rest) with
      | Some x, v :: gate when op v <> Op.Copy ->
          (* A weak value takes the view's type first: a bitcast reads its
             operand at a stated width. *)
          let weak = Dtype.mem (dtype v) Dtype.weaks in
          let v = if weak then cast v (dtype dst) else v in
          replace u ~src:(x :: bitcast v (dtype x) :: gate)
      | _ -> replace u ~src:(dst :: rest))
  | Op.Call ->
      let params = Option.value (Shape.written_params (body u)) ~default:[] in
      let arg i a = if List.mem i params then destination a else rebuilt ch a in
      replace u ~src:(body u :: List.mapi arg (src_without_body u))
  | Op.Linear -> replace u ~src:(List.map (rebuild_effect ch e written) (src u))
  | Op.End | Op.Backedge ->
      let trips = List.map (rebuilt ch) (List.tl (src u)) in
      replace u ~src:(rebuild_effect ch e written (nth u 0) :: trips)
  | _ -> rebuilt ch u

(* The state of [s] that [e], rebuilt as [e'], makes. *)
let next_state ch e e' s =
  let extend g =
    let g = { g with stores = g.stores @ [ e' ] } in
    Tbl.replace ch.groups s g;
    after_disjoint g.over g.stores
  in
  match (group_of ch e s, Tbl.find_opt ch.fx.disjoint e) with
  | Some g, _ -> extend g
  | None, Some mark -> extend { mark; over = last_state ch s; stores = [] }
  | None, None ->
      Tbl.remove ch.groups s;
      after (last_state ch s) [ e' ]

let run_effect ch e =
  let written = writes ch.fx e in
  refuse_siblings ch e written;
  let e' = rebuild_effect ch e written e in
  Tbl.replace ch.rebuilt e e';
  if written = [] then ch.bare <- e' :: ch.bare;
  let write s =
    if not (Tbl.mem ch.last s) then ch.started <- s :: ch.started;
    let st = next_state ch e e' s in
    Tbl.replace ch.last s st;
    Tbl.push ch.made e (s, st);
    Tbl.replace ch.makers st { by = e; place = Tbl.length ch.makers }
  in
  List.iter write written

(* The state of [s] that the After [u] reads: the latest of the state under it,
   the states the writes it lists make, and the states the effects it lists
   read, which leave it no older. *)
let latest_state ch u s =
  let stamped x =
    match state_node (rebuilt ch x) with
    | Some st when Tbl.mem ch.makers st -> Some st
    | _ -> None
  in
  let place st = (Tbl.find ch.makers st).place in
  let later best st =
    match best with Some b when place b >= place st -> best | _ -> Some st
  in
  let listed = listed_by u in
  let best =
    List.filter_map (fun e -> List.assq_opt s (Tbl.listed ch.made e)) listed
    |> List.fold_left later (stamped (nth u 0))
  in
  (* Only a state older than the chain's last can be passed by one the effects
     read. *)
  if Option.value best ~default:s == last_state ch s then best
  else
    let read x best =
      if op x <> Op.After || is_join x then best
      else
        match (ch.fx.key x, stamped x) with
        | Some k, Some st when k == s -> later best st
        | _ -> best
    in
    List.fold_left
      (fun best e -> Nodes.fold read (backward_slice ~calls:Skip e) best)
      best listed

let rebuild_after ch u =
  let x = nth u 0 in
  if is_join u then rebuilt ch x
  else
    match Option.bind (ch.fx.key u) (latest_state ch u) with
    | Some st -> reroot ch x st
    | None -> rebuilt ch x

(* A node none of whose sources changed stays. *)
let rebuild_node ch u =
  let srcs = src u in
  let srcs' = List.map (rebuilt ch) srcs in
  if not (List.for_all2 ( == ) srcs srcs') then
    Tbl.replace ch.rebuilt u (replace u ~src:srcs')

(* [sink] listing the last state of each chain, then the effects that write no
   storage, then the sources it kept, whose views of a last state list it. *)
let list_chains ch sink =
  let kept =
    List.concat_map listed_effects (src sink)
    |> List.filter (fun x ->
        not (is_effect ch.fx x || op x = Op.After || op x = Op.Store))
    |> List.map (rebuilt ch)
  in
  let viewed = List.filter_map state_node kept in
  let ends =
    List.rev_map (last_state ch) ch.started
    |> List.filter (fun st -> not (List.memq st viewed))
  in
  let items = dedup_nodes (ends @ List.rev ch.bare @ kept) in
  if List.equal ( == ) items (src sink) then sink else replace sink ~src:items

let sequence sink =
  let nodes = toposort ~calls:Skip sink in
  let key = storage_key () in
  if chained ~key nodes sink then sink
  else
    let fx = effects_of ~key nodes in
    let ch =
      {
        fx;
        rebuilt = Tbl.create 4;
        last = Tbl.create 4;
        groups = Tbl.create 4;
        made = Tbl.create 4;
        makers = Tbl.create 4;
        started = [];
        bare = [];
      }
    in
    let run u =
      if Tbl.mem fx.inner u || u == sink then ()
      else if is_effect fx u then run_effect ch u
      else if op u = Op.After then Tbl.replace ch.rebuilt u (rebuild_after ch u)
      else rebuild_node ch u
    in
    List.iter run (run_order fx sink);
    list_chains ch sink

(* Reads of a loop's call, each trip

   A loop's call reads the state its write is over as each trip starts. Its
   arguments are evaluated before the loop, so a value among them that reads
   that state moves into the body of a call that wraps the loop's: [w x], where
   [w p] is [f (p, g p)], takes the place of [f (x, g x)]. *)

let loop_row u =
  op u = Op.Shrink
  && has_buffer_identity ~after_ok:true (nth u 0)
  && Indexing.moves_with_loop u

let taken u = has_buffer_identity ~after_ok:true u || loop_row u
let storage_ops = Op.Set.union Op.Set.defines (ops [ Op.After ])

(* Whether [u] reads a state [trip] holds, through values and no other state. *)
let reads_trip ~trip =
  let seen = Tbl.create 8 in
  let rec go n =
    match Tbl.find_opt seen n with
    | Some r -> r
    | None ->
        let r =
          (Op.Set.mem (op n) storage_ops && trip n)
          || (op n <> Op.After && List.exists go (src_without_body n))
        in
        Tbl.replace seen n r;
        r
  in
  go

let wrap_trip_values c ~written ~trip =
  let args = src_without_body c in
  let reads_trip = reads_trip ~trip in
  let moved =
    List.filteri
      (fun i a -> (not (List.mem i written)) && (not (taken a)) && reads_trip a)
      args
  in
  if moved = [] then None
  else
    let is_moved a = List.memq a moved in
    let kept = List.filter (fun a -> not (is_moved a)) args in
    (* The wrapper's parameter for [n] at [slot]: a variable, a scalar of the
       loops, storage, a state or a row, or new storage holding a value. *)
    let param_of n slot =
      if is_variable n || taken n then Shape.param_like n slot
      else if shape n = [] && addrspace n = Some Dtype.Alu then
        Shape.param ~addrspace:Dtype.Alu slot (dtype n)
      else
        Shape.param ~shape:(shape n)
          ?device:(device (storage_base n))
          slot (dtype n)
    in
    let next = ref (List.length kept) and reads = ref [] in
    let params = Tbl.create 8 in
    let leaf n =
      match Tbl.find_opt params n with
      | Some p -> p
      | None ->
          if Indexing.moves_with_loop n && not (loop_row n) then
            invalid_arg
              "a call in a loop reads a value that moves with a loop and is no \
               row of storage it can take: store it into storage first";
          let p = param_of n !next in
          incr next;
          reads := n :: !reads;
          Tbl.replace params n p;
          p
    in
    (* Whether [u] computes from variables and constants alone. *)
    let computed u =
      not
        (List.exists
           (fun n ->
             (Op.Set.mem (op n) storage_ops && not (is_variable n))
             || op n = Op.Range)
           (toposort ~calls:Skip u))
    in
    let rebuilt = Tbl.create 16 in
    let rec value n =
      match Tbl.find_opt rebuilt n with
      | Some v -> v
      | None ->
          let v =
            if is_variable n || taken n || not (computed n || reads_trip n) then
              leaf n
            else
              let body = if op n = Op.Call then [ nth n 0 ] else [] in
              replace n ~src:(body @ List.map value (src_without_body n))
          in
          Tbl.replace rebuilt n v;
          v
    in
    (* A kept argument keeps the body's parameter, at the wrapper's slot. *)
    let params_of_body = toposort ~calls:Skip (body c) in
    let body_param i a slot =
      let at u = op u = Op.Param && (param_arg_of u).slot = i in
      match List.find_opt at params_of_body with
      | Some p -> replace p ~arg:(Param { (param_arg_of p) with slot })
      | None -> param_of a slot
    in
    let slot = ref 0 in
    let inner_args =
      List.mapi
        (fun i a ->
          if is_moved a then value a
          else begin
            let s = !slot in
            incr slot;
            body_param i a s
          end)
        args
    in
    let inner =
      match (op (body c), arg (body c)) with
      | Op.Sink, Kernel _ -> replace c ~src:(body c :: inner_args)
      | Op.Sink, _ -> call (body c) inner_args
      | Op.Store, _ -> call (sink [ body c ]) inner_args
      | _ -> replace c ~src:(body c :: inner_args)
    in
    let wrote =
      List.map (fun i -> after (List.nth inner_args i) [ inner ]) written
    in
    let wrapper = sink (if wrote = [] then [ inner ] else wrote) in
    Some (replace c ~src:((wrapper :: kept) @ List.rev !reads))

(* A stage of a value a loop moves, left among a call's arguments, would be
   stored before the loop, over ranges no store before it holds. *)
let refuse_moving_stage c =
  let moving_stage a =
    (not (has_buffer_identity ~after_ok:true a))
    && List.exists
         (fun n -> op n = Op.Stage && Indexing.moves_with_loop (nth n 0))
         (toposort ~calls:Skip a)
  in
  if List.exists moving_stage (src_without_body c) then
    invalid_arg
      "a call in a loop reads a stored value that moves with a loop: store it \
       in the call's body"

(* Whether [k] is a loop around a call: an end over loop ranges, or a back
   edge. *)
let loop_of_call k =
  (op k = Op.Backedge
  || (op k = Op.End && List.exists is_loop_range (List.tl (src k))))
  && op (nth k 0) = Op.Call

(* The loop [k] with its call reading its values each trip, if they need it. *)
let wrap_loop k =
  let c = nth k 0 in
  match Shape.written_params (body c) with
  | None -> None
  | Some written ->
      let priors =
        List.filter_map state_node
          (List.filteri (fun i _ -> List.mem i written) (src_without_body c))
      in
      let c' =
        wrap_trip_values c ~written ~trip:(fun n -> List.memq n priors)
      in
      refuse_moving_stage (Option.value c' ~default:c);
      Option.map (fun c' -> with_first k c') c'

(* The body a call runs that is no kernel. *)
let callee u =
  if op u <> Op.Call || op (body u) <> Op.Sink then None
  else match arg (body u) with Kernel _ -> None | _ -> Some (body u)

let trip_reads sink =
  let loops = Tbl.create 16 and bodies = Tbl.create 16 in
  (* Whether [g], or a body it calls at any depth, has a loop of a call. *)
  let rec has_loop g =
    match Tbl.find_opt loops g with
    | Some l -> l
    | None ->
        let l =
          List.exists
            (fun u ->
              loop_of_call u
              || Option.fold ~none:false ~some:has_loop (callee u))
            (toposort ~calls:Skip g)
        in
        Tbl.replace loops g l;
        l
  in
  (* [g], sequenced, with its bodies' loops wrapped, then its own: a value a
     loop moves into its wrapper holds the calls' wrapped bodies. *)
  let rec scope g =
    let with_body u =
      match callee u with
      | None -> None
      | Some b ->
          let b' = of_body b in
          if b' == b then None else Some (u, with_first u b')
    in
    let substituted g f =
      match List.filter_map f (toposort ~calls:Skip g) with
      | [] -> g
      | changed -> substitute ~calls:Skip ~pass:Fixed_point g changed
    in
    let g = substituted g with_body in
    (* A loop of lanes is inlined, its trips reading their carries' states as
       they start ({!lane_kernel}). *)
    let lanes = lane_steps (toposort ~calls:Skip g) in
    substituted g (fun u ->
        if loop_of_call u && not (List.memq u lanes) then
          Option.map (fun k -> (u, k)) (wrap_loop u)
        else None)
  (* A body keeps its form unless a loop in one of its scopes needs a wrap. *)
  and of_body b =
    match Tbl.find_opt bodies b with
    | Some b' -> b'
    | None ->
        let b' =
          if not (has_loop b) then b
          else
            let s = sequence b in
            let s' = scope s in
            if s' == s then b else s'
        in
        Tbl.replace bodies b b';
        b'
  in
  if has_loop sink then scope sink else sink

(* Preparation *)

let pm_normalised =
  Pattern_matcher.concat [ pm_views; pm_inline_calls; pm_disk_copy ]

(* [sink] with its calls inlined, its loops' calls compiled on their own, its
   views and disk copies normalised, and its effects sequenced. *)
let sequenced sink =
  sequence
    (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
       (forward_call_outputs sink)
       (Around_sources { before = pm_loop_calls; after = pm_normalised }))

(* Loops of lanes, inlined

   A lane runs its trips under a guard of at most one trip, which tests [0 <
   bound] and the flag's first value; the back edge repeats while the count of
   trips is below [bound] and the flag holds. The carries go back under the
   guard, so a range of one lane folds to one kernel still.

   A trip reads each carry as it starts, and writes copies. Where a state it
   writes over is read by another effect, nothing orders the read before the
   write, and the read may need what the write leaves: the write is over a copy
   of the state ([run_step]). The carries take their last states once every
   write of the trip is done. *)

(* The states of the step [b] that a write is over, each with its writes. *)
let overwritten b =
  let over = Tbl.create 8 in
  List.iter
    (fun u ->
      if op u = Op.After then Tbl.replace over (nth u 0) (List.tl (src u)))
    (toposort ~calls:Skip b);
  over

(* The states of the step [b] that a store reads and another, by [over], writes
   over. *)
let read_apart ~over b =
  let value u = op u <> Op.After in
  let reads store =
    toposort ~calls:Skip ~gate:value store
    |> List.concat_map src
    |> List.filter (fun s ->
        op s = Op.After
        &&
        match Tbl.find_opt over s with
        | Some writes -> not (List.memq store writes)
        | None -> false)
  in
  toposort ~calls:Skip b
  |> List.filter (fun u -> op u = Op.Store)
  |> List.concat_map reads |> dedup_nodes

(* The step [b] as a trip runs it: [start p] is what [p], a parameter or storage
   of the step's own, is as the trip starts, and a write over a state that
   [copied] holds of is over a copy of it, in the storage [room p]. Maps a state
   of [b] to the trip's. *)
let run_step ~start ~room ~copied =
  let memo = Tbl.create 64 and copies = Tbl.create 8 in
  let rec read u =
    match Tbl.find_opt memo u with
    | Some x -> x
    | None ->
        let x =
          match op u with
          | Op.Store | Op.After ->
              replace u ~src:(write (nth u 0) :: List.map read (List.tl (src u)))
          | _ -> (
              match start u with
              | Some x -> x
              | None when src u = [] -> u
              | None -> replace u ~src:(List.map read (src u)))
        in
        Tbl.replace memo u x;
        x
  (* [u], a view of a state that a write is over, as the write's destination. *)
  and write u =
    if copied u then copy u
    else if op u = Op.After || is_storage u then read u
    else replace u ~src:(write (nth u 0) :: List.map read (List.tl (src u)))
  and copy s =
    match Tbl.find_opt copies s with
    | Some t -> t
    | None ->
        let t = room (storage_base s) in
        let t = after t [ store t (read s) ] in
        Tbl.replace copies s t;
        t
  in
  read

(* [lane_storage ?bytes l rooms] makes new flat storage, a lane's own, of the
   loop of lanes over [l]: [lane_storage ?bytes l rooms x] is a room that holds
   the value [x]. [rooms] is the value of each room the lane takes in all. One
   value's rooms lie together: in the lane's registers while they fit the
   [bytes] a thread has left, if it has a limit, the smallest first, and past
   them in the lane's row of storage over the lanes. *)
let lane_storage ?bytes l rooms =
  let size x =
    let count = List.length (List.filter (( == ) x) rooms) in
    count * max_numel x * Dtype.itemsize (dtype x)
  in
  let in_registers =
    match bytes with
    | None -> rooms
    | Some bytes ->
        let fit (left, held) (x, n) =
          if n <= left then (left - n, x :: held) else (left, held)
        in
        dedup_nodes rooms
        |> List.map (fun x -> (x, size x))
        |> List.stable_sort (fun (_, m) (_, n) -> Int.compare m n)
        |> List.fold_left fit (bytes, [])
        |> snd
  in
  fun x ->
    let n = max_numel x and device = device x in
    if List.memq x in_registers then
      alloc ~addrspace:Dtype.Reg ?device [ Int n ] (dtype x)
    else
      let rows =
        if op l = Op.Range then Dtype.Value.to_int (vmax l) + 1 else 1
      in
      let g =
        alloc ~addrspace:Dtype.Global ?device [ Int (rows * n) ] (dtype x)
      in
      let row = Some (Sym l, Sym (add l (int 1))) in
      reshape (shrink (reshape g [ Int rows; Int n ]) [ row; None ]) [ Int n ]

(* A carry of a loop of lanes, as a lane holds it. *)
type carry = {
  row : t; (* The lane's row, an argument of the step. *)
  held : t; (* The lane's storage, once the row is copied in. *)
  start : t; (* The state of [held] as a trip starts. *)
}

(* Every call that a lane's step reaches runs inline, one compiled on its own
   elsewhere too. *)
let pm_inline_steps =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op Op.Call ~name:"c") (fun m ->
            let c = m "c" in
            match arg c with
            | Call ({ precompile = true; _ } as info) ->
                Some (replace c ~arg:(Call { info with precompile = false }))
            | _ -> None);
      ])

let lane_kernel ~cores e =
  let k_flag, others = check_lanes e in
  let be = nth e 0 and l = nth e 1 in
  let c = nth be 0 and trips = nth be 1 and flag = nth be 2 in
  let first x = index x [ int 0 ] in
  (* The guard and the loop are this loop's own: another over the same lanes
     runs trips of its own. Ranges nest by type and identity: the guard, then
     the loop. *)
  let number = unique_num () in
  let id n = [ number; n ] in
  let loop =
    replace (Ops.loop 0) ~arg:(Range { axis_type = Loop; axis_id = id 2 })
  in
  let bound = if op trips = Op.Range then nth trips 0 else int 1 in
  let counted = commit_dtype bound in
  let args = Array.of_list (src_without_body c) in
  let step =
    graph_rewrite ~calls:Enter ~pass:Once ~ctx:() (body c)
      (After_sources pm_inline_steps)
  in
  let b = sequenced step in
  let over = overwritten b in
  let apart = read_apart ~over b in
  (* The value a room of the state [s] of the step holds: the argument, or the
     step's own storage, that [s] is a state of. *)
  let value_of s =
    let p = storage_base s in
    if op p = Op.Param then args.((param_arg_of p).slot) else p
  in
  let room =
    let rows = List.map (Array.get args) (k_flag :: others)
    and own = List.filter (fun u -> op u = Op.Alloc) (toposort ~calls:Skip b) in
    let cores = Heuristic.find_cores cores flag in
    let bytes = Option.bind cores (fun c -> c.private_bytes) in
    lane_storage l
      ?bytes:(Option.map (fun n -> n - Dtype.itemsize counted) bytes)
      (* Each carry, the copy a trip writes of it, the step's own storage, and a
         copy of each state read apart. *)
      (rows @ rows @ own @ List.map value_of apart)
  in
  let carry k =
    let row = args.(k) in
    let r = room row in
    let held = after r [ store r (snd (flat_storage row)) ] in
    { row; held; start = after held [ loop ] }
  in
  let flag_carry = carry k_flag in
  let carries = flag_carry :: List.map carry others in
  (* The carry that each argument views. *)
  let viewed =
    Array.map (fun a -> List.find_opt (fun c -> same_view c.row a) carries) args
  in
  let carry_of s =
    let p = storage_base s in
    if op p = Op.Param then viewed.((param_arg_of p).slot) else None
  in
  let runs =
    where
      (bitwise_and (lt (int 0) bound) (first flag_carry.held))
      (int 1) (int 0)
  in
  let guard = range ~axis_type:Loop (Sym runs) (id 1) in
  (* The count of trips run, from [0] in the guard, at the start of each. *)
  let count =
    let cnt =
      alloc ~addrspace:Dtype.Reg ?device:(device flag) [ Int 1 ] counted
    in
    let cnt = after cnt [ guard ] in
    after (after cnt [ store cnt (const_like cnt (`Int Bigint.zero)) ]) [ loop ]
  in
  let at_trip =
    if op trips <> Op.Range then args
    else
      let trip = [ (trips, cast (first count) (dtype trips)) ] in
      Array.map (fun a -> substitute ~calls:Skip ~pass:Once a trip) args
  in
  let room_of s = reshape (room (value_of s)) (shape s) in
  (* What the step reads as a trip starts: an argument that views a carry reads
     the carry's state, and a lane's own storage is the trip's. *)
  let started = Tbl.create 8 in
  List.iter
    (fun (p, x) ->
      let start =
        match carry_of p with
        | Some c -> c.start
        | None when op p = Op.Param -> x
        | None -> after (room_of p) [ loop ]
      in
      Tbl.replace started p start)
    (bindings b (Array.to_list at_trip));
  let step =
    run_step ~start:(Tbl.find_opt started) ~room:room_of ~copied:(fun s ->
        op s = Op.Param || List.memq s apart)
  in
  (* Each carry the step writes, with its last state, which no write is over. *)
  let finals =
    let last u =
      if op u <> Op.After || Tbl.mem over u then None
      else Option.map (fun c -> (c, step u)) (carry_of u)
    in
    List.filter_map last (toposort ~calls:Skip b)
  in
  let lasts = List.map snd finals in
  let commit (c, last) = store (after c.start lasts) last in
  let trip =
    group
      (store (after count lasts)
         (add count (const_like count (`Int Bigint.one)))
      :: List.map commit finals)
  in
  let more =
    bitwise_and
      (lt (first (after count [ trip ])) bound)
      (first (after flag_carry.start [ trip ]))
  in
  let ran = backedge trip ~loop ~cond:more in
  let back c = store (snd (flat_storage c.row)) (after c.held [ ran ]) in
  end_ (end_ (group (List.map back carries)) [ guard ]) [ l ]

(* Each loop of lanes as its kernel, after the loops whose effects its arguments
   wait for. The context is the device's cores. *)
let pm_inline_lanes =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.op Op.End ~name:"e" ~allow_any_len:true)
          (fun cores m ->
            let e = m "e" in
            if loop_of_lanes e then Some (lane_kernel ~cores e) else None);
      ])

(* Most graphs hold no back edge, and so no loop of lanes. *)
let inline_lanes ~cores sink =
  if op_in_backward_slice_with_self ~calls:Skip sink [ Op.Backedge ] then
    graph_rewrite ~calls:Skip ~pass:Once ~ctx:cores sink
      (After_sources pm_inline_lanes)
  else sink

let pm_prepared = Pattern_matcher.append pm_views earliest_rewrites

let prepare_rangeify ~cores sink =
  let tsink = inline_lanes ~cores (sequenced sink) in
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() tsink
    (Before_sources pm_prepared)
