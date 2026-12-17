(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Widths *)

(* [committed u] is [commit_dtype u] with Int32 as the default integer, but an
   expression whose bounds no 64-bit integer holds, bounds of one value
   included, commits at Int64 and wraps there: bounds read a weak operand
   wrapped at a committed operation's width, so an expression can be one such
   value. Only such a constant raises. *)
let committed u =
  if (not (is_const u)) && Dtype.equal (dtype u) Dtype.Weak_int && fits_no_int u
  then Dtype.Int64
  else commit_dtype ~default_int:Dtype.Int32 u

(* The operations whose result reads their operands' signedness. *)
let reads_sign =
  Op.Set.of_list
    Op.[ Cmplt; Cmpne; Cmpeq; Max; Truncdiv; Truncmod; Div; Mod; Shr ]

(* [machine_width u operands] is the 64-bit integer type the integer node [u]
   computes at where its widths meet only at a float, as a 64-bit unsigned and a
   signed integer do. A node that reads its operands' signedness, a comparison,
   a maximum, a division, a remainder or a right shift, computes at Uint64 where
   Uint64 holds every one of [operands] and Int64 does not, and at Int64
   otherwise, its operands past it wrapping. Any other node computes at the
   64-bit type of its own width's signedness, which keeps its bits and its
   value. *)
let machine_width u operands =
  let holds dt = List.for_all (fun s -> not (overflows s dt)) operands in
  let unsigned =
    if Op.Set.mem (op u) reads_sign then
      holds Dtype.Uint64 && not (holds Dtype.Int64)
    else Dtype.equal (committed u) Dtype.Uint64
  in
  if unsigned then Dtype.Uint64 else Dtype.Int64

(* [in_integers u operands widths dt] is [dt], the type [u] computes at, unless
   [dt] is a float and none of [widths], the types [u] meets, is one. It is then
   [machine_width u operands], since an integer node never computes in a
   float. *)
let in_integers u operands widths dt =
  if Dtype.is_float dt && not (List.exists Dtype.is_float widths) then
    machine_width u operands
  else dt

(* The sources of [u] that are values: a shift's count and a power's exponent
   are numbers. *)
let values u = List.filteri (fun i _ -> not (is_number u i)) (src u)

(* [derived_dtype u src] is the committed type [u] commits its sources [src] at,
   their meet, if [u] derives a committed type from them. *)
let derived_dtype u src = Option.map fst (derived_dtypes u src)

(* Committing at a peer or a cast *)

(* The decompositions and float emulation commit bare constants at a type
   another source already states. *)
let commit_weak_consts u = function
  | None -> u
  | Some dt ->
      let commit s = if is_const s && weak s then ccast s dt else s in
      replace ~src:(List.map commit (src u)) u

(* [count_at s dt] is the weak shift count [s] made to fit [dt], its shift's
   type, with the value it has as a number of bits. A count at or past [dt]'s
   width shifts every bit out, whatever its value, so a literal at or past it is
   the width. An expression [dt] holds stays as it is. Of the others, one whose
   bounds are all at or past the width is the width, one that no machine integer
   holds is refused, since wrapped it would shift by the wrong number, and the
   rest saturate at the width in their own committed type. *)
let count_at s dt =
  let width = Bigint.of_int (Dtype.bitsize dt) in
  if is_const s then
    match value s with
    | `Int z when Bigint.geq z width -> const (`Int width)
    | _ -> s
  else if not (overflows s dt) then s
  else if Dtype.Value.(vmin s >= `Int width) then const (`Int width)
  else if fits_no_int s then
    invalid_arg "a weak shift count past 64 bits has no machine value"
  else
    let n = cast s (committed s) in
    let cap = const_like n (`Int width) in
    where O.(n < cap) n cap

let commit_srcs_at u dt =
  (* A constant stays bare where the node derives its type from a committed
     sibling. *)
  let bare = Option.is_some (derived_dtype u (src u)) in
  let commit i s =
    (* An exponent has no width to saturate at: it stays weak, whole. *)
    if (not (weak s)) || (op u = Op.Pow && is_number u i) then s
    else
      let s = if is_number u i then count_at s dt else s in
      if bare && is_const s then const (Dtype.const dt (value s))
      else ccast s dt
  in
  let ret = replace ~src:(List.mapi commit (src u)) u in
  if ret == u then None else Some ret

let commit_weak_srcs u =
  if not (List.exists weak (src u)) then None
  else
    let dt = Dtype.least_upper (List.map dtype (src u)) in
    if is_weak dt then None else commit_srcs_at u dt

(* A committed cast over a weak node states the width the value will live at, as
   a floor. *)
let cast_weak_srcs c u =
  (* Only within the kind: an integer cast of a weak float node converts the
     value, and says nothing of the node's width. *)
  if weak c || not (Dtype.equal (Dtype.weak (dtype c)) (dtype u)) then None
  else
    (* The node's bounds and each weak source's join the floor, since an
       intermediate can need more bits than the cast's result. A shift's count
       and a power's exponent are numbers ([values]) and stay out of it. *)
    let weak_values =
      List.filteri (fun i s -> weak s && not (is_number u i)) (src u)
    in
    let widths = committed u :: List.map committed weak_values in
    let dt = Dtype.least_upper (dtype c :: widths) in
    (* An integer cast never computes in a float. *)
    let dt =
      if Dtype.is_int (dtype c) && Dtype.is_float dt then
        machine_width u (values u)
      else dt
    in
    Option.map (fun ret -> cast ret (dtype c)) (commit_srcs_at u dt)

(* Rides every rewrite that can build a weak constant, and must reach its fixed
   point before pm_lower_weak gives one its default. *)
let pm_commit_weak =
  Pattern_matcher.(
    v
      (fun () -> [
        rule (Upat.v ~op:Op.Set.broadcastable ~name:"u" ()) (fun m ->
            commit_weak_srcs (m "u"));
        rule
          (Upat.op Op.Store
             ~src:[ Upat.var "dst"; Upat.var "x" ~dtype:Dtype.weaks ]
             ~allow_any_len:true ~name:"u")
          (fun m ->
            let u = m "u" and dst = m "dst" in
            let x = ccast (m "x") (dtype dst) in
            Some (replace ~src:(dst :: x :: List.drop 2 (src u)) u));
        (* No constant arm: a committed cast over a weak constant is already
           committed, built that way by Ops.const. A stack of them, which a
           cast of host vector lanes reads, commits as each would: a
           conversion of narrower constants would quiet a signalling NaN. *)
        rule
          (Upat.op Op.Cast ~name:"c"
             ~src:
               [
                 Upat.v
                   ~op:Op.Set.(union alu (of_list [ Op.Stack ]))
                   ~dtype:Dtype.weaks ~name:"u" ();
               ])
          (fun m -> cast_weak_srcs (m "c") (m "u"));
      ]))

(* Lowering to defaults *)

(* The operations that resolve whole at one type once their weak sources are
   lowered. A weak float unary must resolve before the transcendental
   decomposition. *)
let lower_weak_ops =
  Op.Set.(
    union (union binary unary)
      (of_list [ Op.Where; Op.Range; Op.Stack; Op.Special ]))

(* A weak cast states a width, which the consumer restates. A weak integer cast
   of a boolean or a float is a conversion: it commits here. *)
let absorb_weak_src s =
  if op s <> Op.Cast || not (weak s) then s
  else
    let x = nth s 0 in
    if Dtype.equal (dtype s) Dtype.Weak_int && not (Dtype.is_int (dtype x)) then
      cast x (committed s)
    else x

(* [resolve u src] is [u] computed at one committed type over its lowered
   sources [src], none a weak expression, and cast back to its own type. A
   binary node widens from its own bounds too; a derivable constant stays weak,
   its type given by its peers. *)
let resolve u src =
  (* A Where's condition is a boolean, never part of the width. *)
  let start = if op u = Op.Where then 1 else 0 in
  let operands = List.drop start src in
  let dt =
    if Op.Set.mem (op u) Op.Set.binary then
      let widths = committed u :: List.map dtype src in
      in_integers u (values u) widths (Dtype.least_upper widths)
    else if op u = Op.Where || op u = Op.Stack then
      let widths = List.map dtype operands in
      in_integers u operands widths (dtype_of (op u) src (arg u))
    else dtype_of (op u) src (arg u)
  in
  let dt = Dtype.strong dt in
  let commit s = if is_invalid (base s) || weak s then s else ccast s dt in
  let src = List.take start src @ List.map commit operands in
  cast (replace ~src u) (dtype u)

(* A consumer absorbs the weak casts off its sources and gives its constants
   their default where it derives no committed type from its sources. Once no
   source is a weak expression, a node of [lower_weak_ops] resolves. *)
let lower_weak_node u =
  (* A cast of a constant is a constant. *)
  if op u = Op.Cast && is_const (nth u 0) then None
  else
    let src = List.map absorb_weak_src (Ops.src u) in
    let default s = if is_const s && weak s then ccast s (committed s) else s in
    let src =
      if Option.is_some (derived_dtype u src) then src else List.map default src
    in
    let weak_expr s = weak s && not (is_const s) in
    if unchanged src u then None
    else if
      (not (Op.Set.mem (op u) lower_weak_ops)) || List.exists weak_expr src
    then Some (replace ~src u)
    else Some (resolve u src)

let pm_lower_weak =
  Pattern_matcher.(
    v
      (fun () -> [
        (* A guarded long index into small storage narrows: the values outside
           the guard are discarded. *)
        rule
          (Upat.v
             ~op:(Op.Set.of_list [ Op.Index; Op.Shrink ])
             ~src:
               [
                 Upat.var "buf";
                 Upat.where (Upat.var "gate")
                   (Upat.var "idx" ~dtype:[ Dtype.Int64 ])
                   (Upat.const `Invalid);
               ]
             ~allow_any_len:true ~name:"u" ())
          (fun m ->
            let u = m "u" and buf = m "buf" in
            let last = Dtype.Value.of_int (max_numel buf - 1) in
            if Dtype.Value.(last <= Dtype.max Dtype.Int32) then
              let idx = valid (cast (m "idx") Dtype.Int32) (m "gate") in
              Some (replace ~src:(buf :: idx :: List.drop 2 (src u)) u)
            else None);
        (* Two stacked weak casts are two conversions of kind: each resolves at
           its own kind's default. *)
        rule
          (Upat.op Op.Cast ~dtype:Dtype.weaks ~name:"u"
             ~src:[ Upat.op Op.Cast ~dtype:Dtype.weaks ~src:[ Upat.var "x" ] ])
          (fun m ->
            let u = m "u" and x = m "x" in
            if weak x then None
            else
              Some
                (cast
                   (cast (cast x (committed (nth u 0))) (committed u))
                   (dtype u)));
        rule
          (Upat.op Op.Param ~dtype:[ Dtype.Weak_int ] ~name:"u")
          (fun m ->
            let u = m "u" in
            match (addrspace u, arg u) with
            | Some Dtype.Alu, Param p ->
                let arg = Param { p with dtype = committed u } in
                Some (cast (replace ~arg u) Dtype.Weak_int)
            | _ -> None);
        (* A define's size stays a bare weak constant. *)
        rule
          (Upat.v ~op:(Op.Set.diff Op.Set.all Op.Set.defines) ~name:"u" ())
          (fun m -> lower_weak_node (m "u"));
      ]))

(* Casting constants *)

(* Commit every remaining bare constant, keyed on the consumer, since being bare
   is a property of the edge. *)
let cast_consts u =
  (* A committed constant's literal is its value. *)
  if op u = Op.Cast then None
  else
    let u = commit_weak_consts u (derived_dtype u (src u)) in
    (* [cconst] keeps the cast even for a boolean, where [const] folds it.
       Invalid never commits. *)
    let commit s =
      if is_const s && not (is_invalid s) then cconst (committed s) (value s)
      else s
    in
    Some (replace ~src:(List.map commit (src u)) u)

let pm_cast_const =
  Pattern_matcher.(
    v
      (fun () -> [
        rule
          (Upat.v
             ~op:(Op.Set.diff Op.Set.all Op.Set.defines)
             ~name:"u" ~early_reject:[ Op.Const ] ())
          (fun m -> cast_consts (m "u"));
      ]))
