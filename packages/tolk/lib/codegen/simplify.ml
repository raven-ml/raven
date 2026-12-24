(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
module V = Dtype.Value

(* Ranges *)

let flatten_range r =
  let off = Option.get (range_start (op r)) in
  let flat =
    List.concat_map
      (fun s -> if op s = Op.Range then [ s ] else Nodes.to_list (ranges s))
      (List.drop off (src r))
  in
  Some (replace r ~src:(List.take off (src r) @ dedup_nodes flat))

let pm_flatten_range =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.v ~op:(Op.Set.of_list [ Op.Reduce; Op.End ]) ~name:"r" ())
          (fun m -> flatten_range (m "r"));
      ])

let rec data_ranges roots =
  let seen = Tbl.create 64 in
  let add acc r = if List.memq r acc then acc else r :: acc in
  let rec go acc u =
    if Tbl.mem seen u then acc
    else begin
      Tbl.add seen u ();
      match (op u, src u) with
      | Op.Range, size -> List.fold_left go (add acc u) size
      | Op.Index, _ :: offsets when addrspace u = Some Dtype.Reg ->
          List.fold_left go acc offsets
      | Op.After, first :: _ when not (is_group u) -> go acc first
      | Op.Reduce, value :: closed ->
          let is_open r = not (List.memq r closed) in
          List.fold_left add acc (List.filter is_open (data_ranges [ value ]))
      | _ -> List.fold_left go acc (src_without_body u)
    end
  in
  List.fold_left go [] roots

let merge_rewrite =
  Pattern_matcher.concat
    [
      pm_substitute;
      Pattern_matcher.with_ctx Shape.symbolic;
      Pattern_matcher.with_ctx pm_flatten_range;
    ]

(* The operations that compute a value and nothing else: merging two ranges
   around them changes nothing but their indices. *)
let pure_ops =
  Op.Set.union Op.Set.elementwise
    (Op.Set.union Op.Set.irreducible (Op.Set.of_list Op.[ Index; Load; Stack ]))

let rec pairwise = function
  | r0 :: (r1 :: _ as rest) -> (r0, r1) :: pairwise rest
  | _ -> []

let permutations rs =
  List.concat_map
    (fun r0 ->
      List.filter_map (fun r1 -> if r0 == r1 then None else Some (r0, r1)) rs)
    rs

(* The pairs of ranges the node [x] closes that may merge. A reduction whose
   value has no effect merges any two; an end, or a reduction with effects, runs
   its ranges as loops nested by axis type, then identity, whatever order it
   lists them in, so only neighbours in that order merge. *)
let mergeable_pairs x =
  let pure () =
    Nodes.fold
      (fun y ok -> ok && (Op.Set.mem (op y) pure_ops || op y = Op.Reduce))
      (backward_slice ~calls:Skip x)
      true
  in
  match (op x, ended_ranges x) with
  | (Op.End | Op.Reduce), ([] | [ _ ]) -> []
  | Op.Reduce, ended when pure () -> permutations ended
  | (Op.End | Op.Reduce), ended ->
      pairwise (List.stable_sort compare_range_arg ended)
  | _ -> []

(* Whether the product of the sizes of [r0] and [r1] is the number of steps of
   the two nested. Two negative sizes would make steps where there are none; a
   range known to have none would leave [n mod 0], which folds to a constant and
   so no range at all; and a greatest product past the type that computes it, or
   past 64 bits, would wrap. A single negative size makes no step either way: it
   keeps the ranges apart only so that each size is a count. *)
let counts_steps r0 r1 =
  let s0 = nth r0 0 and s1 = nth r1 0 in
  let most = V.(vmax s0 * vmax s1) in
  V.(vmin s0 >= of_int 0 && vmin s1 >= of_int 0 && most > of_int 0)
  && exact Dtype.Int64 [ most ]
  && exact (dtype O.(s0 * s1)) [ most ]

(* [merge_ranges u] merges, in the sink [u], two ranges [r0] and [r1] into one
   [n] of their sizes' product, [r0] becoming [n / size r1] and [r1] [n mod size
   r1], when that product {!counts_steps}, each node that closes either may
   merge them, each node that is not pure runs inside both or neither, so that
   it runs as often as before, and the quotient and remainder fold away. Each
   rewrite makes one merge, so that the next pairs the new ranges, not stale
   ones. *)
let merge_ranges u =
  let slice = Nodes.to_list (backward_slice ~calls:Skip u) in
  let enders =
    List.filter_map
      (fun x ->
        if Option.is_some (range_start (op x)) then
          Some (ended_ranges x, mergeable_pairs x)
        else None)
      slice
  in
  let impure =
    lazy (List.filter (fun x -> not (Op.Set.mem (op x) pure_ops)) slice)
  in
  let same (a0, a1) (b0, b1) = a0 == b0 && a1 == b1 in
  let candidates =
    List.fold_left
      (fun acc p -> if List.exists (same p) acc then acc else p :: acc)
      []
      (List.concat_map snd enders)
  in
  let merges (r0, r1) =
    Axis_type.equal (axis_type r0) (axis_type r1)
    && counts_steps r0 r1
    && (not (Nodes.mem r0 (ranges r1)))
    && (not (Nodes.mem r1 (ranges r0)))
    && List.for_all
         (fun (ended, pairs) ->
           (not (List.memq r0 ended || List.memq r1 ended))
           || List.exists (same (r0, r1)) pairs)
         enders
    && List.for_all
         (fun x -> Nodes.mem r0 (ranges x) = Nodes.mem r1 (ranges x))
         (Lazy.force impure)
  in
  let merge (r0, r1) =
    let s1 = nth r1 0 in
    let n = replace r0 ~src:[ simplify O.(nth r0 0 * s1) ] in
    (* Where [r1] runs one trip, [n] is [r0], and substituting [n / size r1] for
       it never ends: the ranges stay apart. *)
    if n == r0 then None
    else
      let q = O.(n // s1) and m = O.(n % s1) in
      let subs = Tbl.create 2 in
      Tbl.replace subs r0 q;
      Tbl.replace subs r1 m;
      let ret =
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:subs u
          (After_sources merge_rewrite)
      in
      let left = backward_slice ~calls:Skip ret in
      if Nodes.mem q left || Nodes.mem m left then None else Some ret
  in
  List.find_map
    (fun p -> if merges p then merge p else None)
    (List.rev candidates)

(* [whole ctx r] records that the range [r] keeps its size. *)
let whole ctx r = Tbl.replace ctx r (nth r 0)

(* The guards [r < c] of the effect [u], by range: the comparisons of a range
   with a constant among the conjuncts of the validity of its index's offset,
   the last one for a range compared twice. Only a store's guards count: a call
   runs at every step of its ranges, whatever the validities of the indices it
   takes. *)
let guards u =
  let guards = Tbl.create 4 in
  let guard g =
    match src g with
    | [ r; c ] when op g = Op.Cmplt && op r = Op.Range && is_literal c ->
        Tbl.replace guards r c
    | _ -> ()
  in
  (match (op u, src u) with
  | Op.Store, idx :: _ when op idx = Op.Index -> (
      match src idx with
      | _ :: v :: _ when op v = Op.Where ->
          List.iter guard (split_uop (get_valid v) Op.And)
      | _ -> ())
  | _ -> ());
  guards

(* [mark_gated ctx u] records in [ctx] the size each range may shrink to, for an
   effect [u]: the greatest bound [c] over the guards [r < c], within the
   range's size, which may be a variable, but the whole range where [u] runs
   unguarded at it. Only an effect makes a step observable: a read is gated by
   what consumes it. *)
let mark_gated ctx u =
  let guards = guards u in
  Tbl.iter
    (fun r c ->
      match Tbl.find_opt ctx r with
      | Some b when not V.(vmax b < vmax c) -> ()
      | _ -> Tbl.replace ctx r (minimum c (nth r 0)))
    guards;
  List.iter
    (fun r -> if not (Tbl.mem guards r) then whole ctx r)
    (Nodes.to_list (ranges u))

let do_substitute ctx x sub =
  match arg x with
  (* Only the kernel's root: rewriting a nested sink would leave the binders of
     its enclosing end unchanged. *)
  | No_arg -> None
  | _ ->
      (* The context keeps what earlier rounds recorded, since the nodes a round
         leaves are not visited again; a range it no longer holds is left. *)
      let within = backward_slice ~calls:Skip x in
      let ret =
        substitute ~calls:Skip ~pass:Fixed_point x
          (Tbl.fold
             (fun k v acc ->
               if Nodes.mem k within then (k, sub k v) :: acc else acc)
             ctx [])
      in
      if ret == x then None
      else
        (* A pass over the whole kernel: every reader of a range changes with
           it, so the new ranges' bounds simplify too. *)
        Some
          (graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() ret
             (After_sources Shape.symbolic))

let pm_simplify_ranges =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op Op.Sink ~name:"u") (fun m -> merge_ranges (m "u"));
        rule_ctx (Upat.v ~op:Op.Set.effectful ~name:"u" ()) (fun ctx m ->
            mark_gated ctx (m "u");
            None);
        (* The ranges a reduction or a stage closes cannot shrink, nor those
           their sizes read. *)
        rule_ctx
          (Upat.v ~op:(Op.Set.of_list [ Op.Reduce; Op.Stage ]) ~name:"x" ())
          (fun ctx m ->
            List.iter
              (fun e -> List.iter (whole ctx) (Nodes.to_list (ranges e)))
              (ended_ranges (m "x"));
            None);
        rule_ctx (Upat.op Op.Sink ~name:"x") (fun ctx m ->
            do_substitute ctx (m "x") (fun r c -> replace r ~src:[ c ]));
      ])

let mark_range_mod ctx r c =
  (* A range that is not looped over cannot be split. *)
  match value c with
  | `Int n
    when (not (Tbl.mem ctx r))
         && axis_type r <> Axis_type.Warp
         && is_literal (nth r 0)
         && Option.is_some (divides (nth r 0) n) ->
      Tbl.replace ctx r c
  | _ -> ()

let split k v =
  let axis_id = axis_id k and axis_type = axis_type k in
  let part i size =
    replace k ~src:[ size ]
      ~arg:(Range { axis_id = axis_id @ [ i ]; axis_type })
  in
  O.((part 0 (nth k 0 // v) * v) + part 1 v)

let pm_split_ranges =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx
          Upat.O.(Upat.op Op.Range ~name:"r" % Upat.cvar "c")
          (fun ctx m ->
            mark_range_mod ctx (m "r") (m "c");
            None);
        rule_ctx (Upat.op Op.Sink ~name:"x") (fun ctx m ->
            do_substitute ctx (m "x") split);
      ])

(* [split_rows ctx red] marks for splitting each range that the reduction [red]
   reads as its quotient [r / n] without closing it, where [n] is the constant
   size of a range [red] closes. *)
let split_rows ctx red =
  let closed = List.filter (fun r -> op r = Op.Range) (List.tl (src red)) in
  let closes_size c =
    List.exists
      (fun r ->
        is_literal (nth r 0) && Dtype.equal_const (value (nth r 0)) (value c))
      closed
  in
  let mark x =
    match src x with
    | [ r; c ]
      when op x = Op.Div
           && op r = Op.Range
           && is_literal c && closes_size c
           && not (List.memq r closed) ->
        mark_range_mod ctx r c
    | _ -> ()
  in
  List.iter mark (toposort ~calls:Skip (nth red 0))

let pm_split_row_ranges =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Reduce ~name:"red") (fun ctx m ->
            split_rows ctx (m "red");
            None);
      ])

(* Effects *)

(* An effect runs once per step of the ranges it depends on, and a rewrite that
   keeps every value can still drop a range from what it reads: [r // 8] over [r
   < 8] is [0], and a guard [r < 8] holds everywhere once [r] shrinks to 8
   steps. So while values fold, an effect reads its storage through an [After]
   of the ranges it runs inside, whatever these fold to. A load of that storage
   keeps its ranges too: the effect it reads may run at each step. The passes
   that ask what a store's place depends on read effects without these. *)

let effects = Op.Set.of_list [ Op.Store; Op.Call ]

(* The nodes through which a store or a load reaches an element or a run. *)
let places = Op.Set.of_list [ Op.Index; Op.Shrink ]

(* What the ranges of an effect are held on: the place it stores to, or for a
   call the first storage it takes, or its first value where it takes none. *)
let held_on u =
  let args = src_without_body u in
  match List.find_opt in_storage args with
  | None -> List.nth_opt args 0
  | storage -> storage

(* [with_held u at at'] is [u] taking [at'] where it takes [at]. *)
let with_held u at at' =
  if u == at then at'
  else replace u ~src:(List.map (fun s -> if s == at then at' else s) (src u))

(* The storage [s] before the ranges it is read after, and those ranges. *)
let rec split_pin s =
  let deps = List.drop 1 (src s) in
  if op s = Op.After && List.for_all (fun d -> op d = Op.Range) deps then
    let storage, rs = split_pin (nth s 0) in
    (storage, rs @ deps)
  else (s, [])

let unpinned s = fst (split_pin s)

(* [pin rs u at] is [u] with the storage of [at], a source of its own or itself,
   read after the ranges [rs] too, in one order: two places in one storage that
   run inside the same ranges read one node, and their accesses can merge. *)
let pin rs u at =
  let rs = List.sort compare_range_arg rs in
  let read_after s =
    let storage, held = split_pin s in
    after storage (dedup_nodes (held @ rs))
  in
  if rs = [] then None else Some (with_held u at (at_storage read_after at))

(* [pin_place stored x] is the place [x] in storage that an effect may write,
   among [stored], read after the ranges its offsets read. *)
let pin_place stored x =
  let storage = nth x 0 in
  let offsets = List.concat_map (fun s -> Nodes.to_list (ranges s)) in
  if in_storage storage && List.memq (buf_uop storage) stored then
    pin (offsets (List.tl (src x))) x x
  else None

let pin_effect u =
  Option.bind (held_on u) (fun at ->
      let rs = Nodes.to_list (ranges u) in
      let held r = in_storage at && Nodes.mem r (ranges at) in
      pin (List.filter (Fun.negate held) rs) u at)

let pm_pin_effects =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.v ~op:places ~name:"x" ()) (fun stored m ->
            pin_place stored (m "x"));
        rule (Upat.v ~op:effects ~name:"u" ()) (fun m -> pin_effect (m "u"));
      ])

(* The storage an effect may write: that of each place it takes. *)
let effect_storage u =
  let taken =
    match op u with
    | Op.Store -> [ nth u 0 ]
    | Op.Call -> List.filter in_storage (src_without_body u)
    | _ -> []
  in
  List.map buf_uop taken

let pin_effects sink =
  let written u stored = effect_storage u @ stored in
  let stored = Nodes.fold written (backward_slice ~calls:Skip sink) [] in
  graph_rewrite ~calls:Skip ~pass:Once ~ctx:(dedup_nodes stored) sink
    (After_sources pm_pin_effects)

(* [unpin u at] is [u] with the storage of [at], a source of its own or itself,
   read after those of its ranges alone that [u] does not run inside without
   them. *)
let unpin u at =
  let bare = with_held u at (at_storage unpinned at) in
  if bare == u then None
  else
    let rs = ranges bare in
    let keep_lost s =
      let storage, held = split_pin s in
      after storage (List.filter (fun r -> not (Nodes.mem r rs)) held)
    in
    let at' = at_storage keep_lost at in
    if at' == at then None else Some (with_held u at at')

(* An instruction reads its operands where it runs, and an order after some as
   well. What another node computes reads by itself, in the ranges it names: it
   has no order here to loosen. *)
let unpin_operands u =
  let loosen u at =
    if is Op.After at then Option.value ~default:u (unpin u at) else u
  in
  let operands =
    match op u with
    | Op.After -> List.tl (src u)
    | Op.Call -> (
        match arg (body u) with
        | Native { code = Symbol _; _ } -> src_without_body u
        | _ -> [])
    | _ -> []
  in
  let u' = List.fold_left loosen u operands in
  if u' == u then None else Some u'

let pm_unpin_effects =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.v ~op:(Op.Set.of_list [ Op.Call; Op.After ]) ~name:"u" ())
          (fun m -> unpin_operands (m "u"));
        rule (Upat.v ~op:places ~name:"x" ()) (fun m -> unpin (m "x") (m "x"));
        rule (Upat.v ~op:effects ~name:"u" ()) (fun m ->
            let u = m "u" in
            Option.bind (held_on u) (unpin u));
      ])

let pinned f sink =
  graph_rewrite ~calls:Skip ~pass:Once ~ctx:()
    (f (pin_effects sink))
    (After_sources pm_unpin_effects)

(* Reductions *)

let no_range u = not (op_in_backward_slice_with_self ~calls:Skip u [ Op.Range ])

(* The number of steps of the range [r]: none where its size is negative. It is
   a weak integer, a number of no width: a reduction folded by it stays in its
   own type, where the size's could be wider. *)
let steps r =
  let n = cast (nth r 0) Weak_int in
  if V.(vmin n >= of_int 0) then n else maximum n (int 0)

(* [folded], what [n] steps of a reduction by [rop] make of a value, or the
   reduction's identity where there is no step: the sum of an infinity would be
   NaN, and the maximum the value. *)
let over_steps rop n folded =
  let identity = identity_element rop (dtype folded) in
  where O.(int 0 < n) folded (const_like folded identity)

(* The {!steps} of the ranges [rs], one count for all the constant sizes and one
   for each other: the product of sizes read from memory could pass every
   integer type. *)
let counts rs =
  let fixed, read = List.partition is_const (List.map steps rs) in
  match fixed with [] -> read | n :: ns -> uprod n ns :: read

(* Refuses to count the lanes [r] of [value] where a register that it waits for
   is stored from [r]: the lanes share it, and each would hold its own. *)
let check_shared value r =
  let is_stored u =
    is Op.Store u
    && addrspace (nth u 0) = Some Dtype.Reg
    && List.memq r (data_ranges (src u))
  in
  if List.exists is_stored (Nodes.to_list (backward_slice ~calls:Skip value))
  then
    invalid_arg
      (Printf.sprintf
         "lanes of range %s sum a value that waits for a register each stores"
         (range_str r))

(* A reduction over ranges its value ignores folds the value once per step of
   them, a count [n] of {!counts} at a time: a sum multiplies it by [n], a
   product raises it to [n], and a maximum, or a bool sum or product (an or, an
   and), which are idempotent, is the value. An [After] puts a value in a loop,
   but lanes run at once: they repeat a value that is not computed from them. *)
let reduce_unparented red =
  let value = nth red 0 and rngs = List.tl (src red) in
  if not (List.for_all (fun x -> op x = Op.Range) rngs) then
    invalid_arg "some reduce srcs aren't ranges";
  match arg red with
  | Reduce { op = (Op.Add | Op.Max | Op.Mul) as rop; _ } ->
      let within = ranges value in
      let is_within r = Nodes.mem r within in
      let read = lazy (data_ranges [ value ]) in
      let is_parent r =
        is_within r
        && (axis_type r <> Axis_type.Upcast || List.memq r (Lazy.force read))
      in
      let parented, unparented = List.partition is_parent rngs in
      List.iter (check_shared value) (List.filter is_within unparented);
      let fold u n =
        over_steps rop n
          (match rop with
          | _ when Dtype.equal (dtype red) Dtype.Bool -> u
          | Op.Add -> O.(u * n)
          | Op.Mul -> pow u n
          | _ -> u)
      in
      if List.is_empty unparented then None
      else
        let ret =
          if List.is_empty parented then value
          else replace red ~src:(value :: parented)
        in
        Some (List.fold_left fold ret (counts unparented))
  | _ -> None

let pm_reduce_unparented =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op Op.Reduce ~name:"red") (fun m ->
            reduce_unparented (m "red"));
      ])

(* The sum of [value] over the part of [r] within [lower, upper), counted as
   {!steps} are. *)
let sum_between ?lower ?upper r value =
  if not (no_range value) then None
  else
    let number u = cast u Dtype.Weak_int in
    let size = number (nth r 0) in
    let hi =
      match upper with Some u -> minimum (number u) size | None -> size
    in
    let lo =
      match lower with Some l -> maximum (number l) (int 0) | None -> int 0
    in
    let count = maximum O.(hi - lo) (int 0) in
    (* An integer times no term is 0 already. *)
    match dtype value with
    | Dtype.Bool -> Some (over_steps Op.Add count value)
    | dt when Dtype.is_int dt -> Some O.(count * value)
    | _ -> Some (over_steps Op.Add count O.(count * value))

(* Solving [x + y] against [c] for [x] computes [x + y] and [c - y], which is
   exact for integers where neither wraps. *)
let solves_sum x y c =
  Dtype.is_int (dtype y)
  && exact (dtype y)
       V.[ vmin x + vmin y; vmax x + vmax y; vmin c - vmax y; vmax c - vmin y ]

let pm_reduce_collapse =
  let var = Upat.var and zero = Upat.O.int 0 in
  let range = Upat.op Op.Range ~name:"r" in
  let sum p = Upat.reduce ~op:Op.Add p [ var "r" ] in
  let sum_any p = Upat.reduce ~name:"r" ~op:Op.Add ~allow_any_len:true p [] in
  let over r x = reduce x Op.Add (List.tl (src r)) in
  Pattern_matcher.concat
    [
      pm_reduce_unparented;
      Pattern_matcher.v (fun () ->
          [
            (* Lift x + y out of a reduction on a comparison, where x + y does
               not wrap: an unsigned sum wraps, so the rule is for signed
               ones. *)
            rule
              Upat.O.(
                Upat.op Op.Add
                  ~dtype:(Dtype.Weak_int :: Dtype.sints)
                  ~perm:[ var "x"; var "y" ]
                < var "c")
              (fun m ->
                let x = m "x" and y = m "y" and c = m "c" in
                if no_range y && no_range c && solves_sum x y c then
                  Some O.(x < c - y)
                else None);
            (* Lift x * y out of a reduction, where nothing wraps, as for x +
               y. *)
            rule
              Upat.O.(
                Upat.op Op.Mul
                  ~dtype:(Dtype.Weak_int :: Dtype.sints)
                  ~perm:[ var "x"; var "y" ]
                < var "c")
              (fun m ->
                let x = m "x" and y = m "y" and c = m "c" in
                let products =
                  List.concat_map
                    (fun a -> V.[ a * vmin y; a * vmax y ])
                    [ vmin x; vmax x ]
                and ceilings =
                  V.[ vmin c + vmin y - of_int 1; vmax c + vmax y - of_int 1 ]
                in
                if
                  no_range y && no_range c
                  && V.(vmin y > of_int 0)
                  && exact (dtype y) (products @ ceilings)
                then Some O.(x < (c + y - int 1) // y)
                else None);
            (* The sum over r in [0, n) of [lower <= r < upper] * value is max
               (min upper n - max lower 0) 0 * value. *)
            rule
              (sum (Upat.where Upat.O.(range < var "upper") (var "val") zero))
              (fun m -> sum_between ~upper:(m "upper") (m "r") (m "val"));
            rule
              (sum (Upat.where Upat.O.(range < var "lower") zero (var "val")))
              (fun m -> sum_between ~lower:(m "lower") (m "r") (m "val"));
            rule
              (sum
                 (Upat.where
                    Upat.O.(
                      Upat.logical_not (var "r" < var "lower")
                      land (range < var "upper"))
                    (var "val") zero))
              (fun m ->
                sum_between ~lower:(m "lower") ~upper:(m "upper") (m "r")
                  (m "val"));
            rule
              (sum_any Upat.O.(var "x" + var "y"))
              (fun m ->
                let r = m "r" in
                Some O.(over r (m "x") + over r (m "y")));
            (* A conjunct without the range moves out of a sum on a selection as
               a selection: the product by its cast is -0. at a negative sum and
               NaN at an infinite one. *)
            rule
              (sum_any
                 (Upat.where
                    Upat.O.(Upat.op Op.Param ~name:"x" land var "y")
                    (var "c") zero))
              (fun m ->
                let inner = over (m "r") (where (m "y") (m "c") (int 0)) in
                Some (where (m "x") inner (int 0)));
            (* A multiplication by a boolean cast, for integers: a float product
               by 0 is NaN at an infinity and -0. at a negative x. *)
            rule
              Upat.O.(
                var ~dtype:(Dtype.Bool :: Dtype.Weak_int :: Dtype.ints) "x"
                * Upat.f (var ~dtype:[ Dtype.Bool ] "gate") Op.Cast)
              (fun m -> Some (where (m "gate") (m "x") (int 0)));
          ]);
      Shape.symbolic;
    ]

let pm_reduce_load_collapse =
  let var = Upat.var in
  Pattern_matcher.concat
    [
      pm_reduce_collapse;
      Pattern_matcher.v (fun () ->
          [
            (* Lift x + y out of a reduction on an equality, where no cast
               narrows. *)
            rule
              (Upat.eq
                 Upat.O.(Upat.or_casted ~name:"s" (var "x" + var "y"))
                 (var "c"))
              (fun m ->
                let x = m "x" and y = m "y" and c = m "c" in
                let dt = dtype y in
                if
                  no_range y && no_range c
                  && (not (no_range x))
                  && solves_sum x y c
                  && Dtype.can_lossless_cast dt (dtype (m "s"))
                  && exact dt [ vmin c; vmax c ]
                then Some (eq x O.(cast c dt - y))
                else None);
            (* A sum of a load gated on its integer index equal to the range is
               the load at that index, where the index does not depend on the
               range and a cast of the range keeps its values. An index read at
               the range, as [b.(r) = r], selects any number of trips. *)
            rule
              (Upat.reduce ~op:Op.Add
                 (Upat.where
                    (Upat.eq
                       (var ~dtype:(Dtype.Weak_int :: Dtype.ints) "idx")
                       (Upat.or_casted ~name:"rc" (Upat.op Op.Range ~name:"r")))
                    (var "expr") (Upat.O.int 0))
                 [ var "r" ])
              (fun m ->
                let r = m "r" and expr = m "expr" in
                if
                  overflows r (dtype (m "rc"))
                  || reaches ~calls:Skip (m "idx") r
                then None
                else
                  let idx = cast (m "idx") (dtype r) in
                  let v = O.((idx >= int 0) land (idx < nth r 0)) in
                  Some
                    (where v
                       (substitute ~calls:Skip ~pass:Fixed_point expr
                          [ (r, valid idx v) ])
                       (int 0)));
          ]);
    ]

(* A sum's ranges are flattened as it is computed: a range that a source of the
   sum holds would leave it unresolved. *)
let collapse_rewrite =
  Pattern_matcher.append pm_flatten_range pm_reduce_collapse

let load_collapse_rewrite =
  Pattern_matcher.append pm_flatten_range pm_reduce_load_collapse

let running_in over x =
  let closes u = if op u = Op.Reduce then List.tl (src u) else [] in
  let rec grow known =
    let runs u = List.exists (fun r -> Nodes.mem r (ranges u)) known in
    let running = toposort ~calls:Skip ~gate:runs x in
    let closed = over @ List.concat_map closes running in
    if List.compare_lengths closed known = 0 then running else grow closed
  in
  grow over

(* The nodes of the sum [red] that run in the ranges it closes. *)
let running_in_sum red = running_in (List.tl (src red)) (nth red 0)

(* The values that what runs in the sum [red] reads from outside it, held.
   Constants and definitions stay themselves. *)
let hold_outside red =
  let running = running_in_sum red in
  let inside = Tbl.create 64 in
  List.iter (fun x -> Tbl.replace inside x ()) running;
  let itself s =
    (op s = Op.Const
    || Op.Set.mem (op s) Op.Set.defines)
    [@mutate off "a constant or parameter held is released unchanged"]
  in
  let outside s = not (Tbl.mem inside s || itself s) in
  List.concat_map src running
  |> List.filter outside |> dedup_nodes
  |> List.map (fun s -> (s, (vmin s, vmax s)))
  |> hold red

(* The range's own size may be one of the values: they are replaced in the sum,
   whose reduction closes the range its value reads. *)
let substitute_held red held = substitute ~calls:Skip ~pass:Fixed_point red held
let hold_around red = substitute_held red (hold_outside red)

(* [collapse_range pm u r] is [u] summed over the range [r] without it, by the
   closed forms of [pm], with the values its part of the graph reads from
   outside it held while [pm] runs. It is [None] where that part holds an effect
   or a reduction, or a range is left. *)
let collapse_range pm u r =
  let red = reduce u Op.Add [ r ] in
  let blocks x = Op.Set.mem (op x) Op.Set.effectful || op x = Op.Reduce in
  if List.exists blocks (running_in_sum red) then None
  else
    let held = hold_outside red in
    let sum =
      graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:()
        (substitute_held red held) (After_sources pm)
    in
    if not (no_range sum) then None else Some (release sum held)

let reduce_collapse pm red u =
  List.fold_left
    (fun u r -> Option.bind u (fun u -> collapse_range pm u r))
    (Some u)
    (List.tl (src red))

(* Remove a reduction without loads: arange and indexing. *)
let pm_reduce_simplify =
  Pattern_matcher.concat
    [
      pm_reduce_unparented;
      Pattern_matcher.v (fun () ->
          [
            rule
              (Upat.op Op.Reduce ~name:"red" ~allow_any_len:true
                 ~arg:(Reduce { op = Op.Add; num_axes = 0 })
                 ~src:[ Upat.var "u" ])
              (fun m -> reduce_collapse collapse_rewrite (m "red") (m "u"));
          ]);
    ]

(* Remove a reduction on a load, from indexing a tensor with another. *)
let load_collapse red =
  match (arg red, src red) with
  | Reduce { op = Op.Add; num_axes = 0 }, [ u; _ ] ->
      reduce_collapse load_collapse_rewrite red u
  | _ -> None

(* The trips of the range [r] from which a comparison in [u] gives another
   value, if [u] reads [r] by comparisons of its count with constants alone. *)
let turns r u =
  let rec counts x =
    x == r || Option.fold ~none:false ~some:counts (uncast_int x)
  in
  let turn x =
    match (op x, src x) with
    | Op.Cmplt, [ a; c ] when counts a && is_literal c -> Some [ vmin c ]
    | Op.Cmplt, [ c; a ] when counts a && is_literal c ->
        Some V.[ vmin c + of_int 1 ]
    | (Op.Cmpeq | Op.Cmpne), [ a; c ] when counts a && is_literal c ->
        Some V.[ vmin c; vmin c + of_int 1 ]
    | _ -> None
  in
  let gate x = Nodes.mem r (ranges x) && turn x = None in
  let between = toposort ~calls:Skip ~gate u in
  let is_elementwise x = Op.Set.mem (op x) Op.Set.elementwise in
  if List.exists (fun x -> counts x || not (is_elementwise x)) between then None
  else
    Some (List.concat (List.filter_map turn (u :: List.concat_map src between)))

(* Whether [u] is invalid somewhere, past what gates its indices. A reduction
   skips its invalid trips, where an operation on two values is invalid if one
   of them is. *)
let holds_invalid u =
  let gate x = op x <> Op.Index in
  List.exists is_invalid (toposort ~calls:Skip ~gate u)

(* The most pieces a range is cut in. Pieces never outnumber trips, so more
   would run no slower: it bounds the code, as each piece computes the value
   again. *)
let most_pieces = 4

(* The reduction [red] with a range cut where the value turns, if the value only
   compares it with constants: in a piece every trip gives the value of the
   first. A float product keeps its loop: a piece raised to its size overflows
   at ordinary values, 2 in 128 trips of float32, and times another piece's 0 is
   NaN where the loop gives 0. A float sum's piece overflows only next to the
   type's greatest value, as the sum of a block of its terms does. *)
let cut_at_turns red =
  let cut o u r turns =
    let n = vmin (nth r 0) in
    let inside t = V.(of_int 0 < t && t < n) in
    let turns = List.sort_uniq V.compare (List.filter inside turns) in
    let piece (first, next) =
      let at i = const_like r (i : V.t :> Dtype.const) in
      let value = substitute ~calls:Skip ~pass:Once u [ (r, at first) ] in
      reduce value o [ replace r ~src:[ at V.(next - first) ] ]
    in
    match List.map piece (pairwise ((V.of_int 0 :: turns) @ [ n ])) with
    | first :: rest when List.length rest < most_pieces ->
        Some (List.fold_left (fun v v' -> alu v o [ v' ]) first rest)
    | _ -> None
  in
  let overflows_early o = Op.equal o Op.Mul && Dtype.is_float (dtype red) in
  match (arg red, src red) with
  | Reduce { op = o; num_axes = 0 }, u :: rs
    when not (overflows_early o || holds_invalid u) ->
      let without r =
        let others = List.filter (( != ) r) rs in
        let whole v =
          if others = [] then v else replace red ~src:(v :: others)
        in
        if op r = Op.Range && is_literal (nth r 0) && Nodes.mem r (ranges u)
        then Option.map whole (Option.bind (turns r u) (cut o u r))
        else None
      in
      List.find_map without rs
  | _ -> None

let pm_load_collapse =
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.op Op.Reduce ~name:"red") (fun m -> load_collapse (m "red"));
        rule (Upat.op Op.Reduce ~name:"red") (fun m -> cut_at_turns (m "red"));
        (* No arithmetic on a loaded index, since it can overflow: this undoes
           the lifting of pm_reduce_load_collapse. *)
        rule
          Upat.O.(
            Upat.var ~dtype:[ Dtype.Weak_int ] "x" + Upat.var "y" < Upat.var "c")
          (fun m ->
            let x = m "x" and y = m "y" and c = m "c" in
            if reaches_access x && not (reaches_access y || reaches_access c)
            then Some O.(x < c - y)
            else None);
      ])

(* Optimised kernels *)

let optimized sink =
  let pm =
    Pattern_matcher.concat
      [
        Symbolic.sym;
        Symbolic.pm_move_where_on_load;
        pm_flatten_range;
        (* A reduce whose source folded to a constant, as [x * 0], has no
           parented ranges: it collapses before the expander. *)
        pm_reduce_unparented;
        pm_unpin_effects;
      ]
  in
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink (After_sources pm)
