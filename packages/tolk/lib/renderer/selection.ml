(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Values *)

let lanes = Shape.max_numel
let bits dt = 8 * Dtype.itemsize dt
let signed dt = Dtype.mem dt Dtype.sints
let uint_of w = List.find (fun dt -> bits dt = w) Dtype.uints
let sint_of w = List.find (fun dt -> bits dt = w) Dtype.sints
let is_bool u = Dtype.is_bool (dtype u)
let is_register at = Option.is_some (Isa.register_of at)

let rec literal u =
  match (op u, src u) with
  | Op.Stack, [ x ] -> literal x
  | _ when not (is_literal u) -> None
  | _ -> (
      let of_bits z =
        (* The two halves: a bit pattern of 64 bits may be past [int64]. *)
        let half z =
          Bigint.to_int64 (Bigint.logand z (Bigint.of_int 0xffff_ffff))
        in
        let high = half (Bigint.shift_right z 32) in
        Int64.logor (Int64.shift_left high 32) (half z)
      in
      let extended v =
        let unused = 64 - bits (dtype u) in
        Some Int64.(shift_right (shift_left v unused) unused)
      in
      match value u with
      | `Invalid -> None
      (* A float constant may hold an integer, whose bits are the float's. *)
      | `Int z when (not (Dtype.is_float (dtype u))) && Bigint.numbits z < 64 ->
          extended (Bigint.to_int64 z)
      | #Dtype.value as v -> extended (of_bits (Dtype.to_bits (dtype u) v)))

let integer u =
  match literal u with
  | Some v -> v
  | None -> invalid_arg "an instruction's immediate is no constant"

let imm64 v = cconst Int64 (`Int (Bigint.of_int64 v))
let imm n = imm64 (Int64.of_int n)

let within least most x =
  let z v = Dtype.Value.to_z v in
  Bigint.leq least (z (vmin x)) && Bigint.lt (z (vmax x)) most

let fits w x = within Bigint.zero (Bigint.shift_left Bigint.one w) x

let fits_signed w x =
  let beyond = Bigint.shift_left Bigint.one (w - 1) in
  within (Bigint.neg beyond) beyond x

(* Addresses *)

let in_memory u =
  match addrspace u with Some (Global | Local | Private) -> true | _ -> false

(* An index is summed in its type, where the sum may wrap, and reaches one of
   the [n] elements of its storage. A machine adds [c] at 64 bits, where it does
   not wrap. A signed sum of [w] bits that wraps is negative where [c] is not,
   and reaches nothing. Where [c] is negative it is [2^(w-1) + c] at least, past
   the storage unless [c] is below [n - 2^(w-1)]. *)
let terms at =
  let n = Int64.of_int (Shape.max_numel (nth at 0)) in
  let is_exact dt c =
    let least = Int64.(sub n (shift_left 1L (bits dt - 1))) in
    signed dt && Int64.(compare c 0L >= 0 || compare c least >= 0)
  in
  let rec split i =
    match (op i, src i) with
    | Op.After, x :: deps ->
        let i, c, deps' = split x in
        (i, c, deps @ deps')
    | _ when is_literal i -> (None, integer i, [])
    | Op.Add, [ x; c ] when is_literal c && is_exact (dtype i) (integer c) ->
        (Some x, integer c, [])
    | _ -> (Some i, 0L, [])
  in
  split (nth at 1)

let wide x =
  let dt = dtype x in
  if is_bool x || bits dt >= 32 then x
  else
    let dt' = if signed dt then Dtype.Int32 else Uint32 in
    if is_literal x then cconst dt' (value x) else cast x dt'

let extended i = cast (Option.value (uncast_int i) ~default:i) Dtype.Int64

(* Machines that clear the upper half *)

module Upper_cleared = struct
  let rec fills_register x =
    match op x with
    | Op.Range -> true
    | Op.Load -> not (is_register (nth x 0))
    | Op.Cast | Op.Bitcast ->
        let y = nth x 0 in
        Dtype.mem (dtype y) Dtype.[ Int32; Uint32 ] && fills_register y
    | o -> Op.Set.mem o Op.Set.alu

  let extended_index i =
    let is_natural = Dtype.Value.(of_int 0 <= vmin i) in
    if bits (dtype i) = 32 && fills_register i && is_natural then i
    else extended i
end

let ordered x = function [] -> x | deps -> after x deps

(* Comparisons *)

let compares u = Op.Set.mem (op u) Op.Set.comparison

let compared u =
  let x = nth u 0 in
  dtype (if is_literal x then nth u 1 else x)

let at_most c =
  let below_or_equal a b =
    is Op.Cmplt a && is Op.Cmpeq b
    && Dtype.is_float (compared a)
    && List.for_all2 ( == ) (src a) (src b)
  in
  match (op c, src c) with
  | Op.Or, [ a; b ] when below_or_equal a b || below_or_equal b a ->
      Some (nth a 0, nth a 1)
  | _ -> None

let inverted u =
  let unlike = if is Op.Cmpeq u then 0L else 1L in
  match src u with
  | [ x; y ]
    when (is Op.Cmpeq u || is Op.Cmpne u)
         && is_bool x
         && literal (Option.value (Lanes.uniform y) ~default:y) = Some unlike ->
      Some x
  | _ -> None

let less = 1
let equal = 2
let greater = 4
let unordered = 8

type comparison = { dt : Dtype.t; a : Ops.t; b : Ops.t; holds : int }

let complement c =
  let ordered = less + equal + greater in
  let any = if Dtype.is_float c.dt then ordered + unordered else ordered in
  { c with holds = any - c.holds }

let rec comparison u =
  match (at_most u, inverted u) with
  | Some (a, b), _ -> { dt = compared (nth u 0); a; b; holds = less + equal }
  | None, Some x -> complement (comparison x)
  | None, None when compares u -> (
      let c = { dt = compared u; a = nth u 0; b = nth u 1; holds = equal } in
      match op u with
      | Op.Cmplt -> { c with holds = less }
      | Op.Cmpeq -> c
      | _ -> complement c)
  | None, None ->
      let b = cconst Dtype.Bool (`Bool false) in
      complement { dt = Bool; a = u; b; holds = equal }

let readers sink =
  let counts =
    lazy
      (let counts = Tbl.create 256 in
       let count x =
         let n = Option.value (Tbl.find_opt counts x) ~default:0 in
         Tbl.replace counts x (n + 1)
       in
       let note u = List.iter count (dedup_nodes (src u)) in
       List.iter note (toposort ~calls:Skip sink);
       counts)
  in
  fun x -> Option.value (Tbl.find_opt (Lazy.force counts) x) ~default:0

let in_turn ~by_flags sink =
  let readers = readers sink in
  let rec are_by_flags u c =
    by_flags u c
    ||
    match op c with
    | Op.And | Op.Or -> is_bool c && List.for_all (are_by_flags u) (src c)
    | _ -> false
  in
  let in_turn u c a b =
    let is_held =
      let runs_inside r = not (Nodes.mem r (ranges c)) in
      List.exists runs_inside (Nodes.to_list (ranges u))
    in
    (* What [u]'s sides are made of can decide the file it is computed in, and
       its readers have taken it from the one it had. *)
    let by_first p u' = if are_by_flags u' p then Some u' else None in
    if by_flags u c || (not (are_by_flags u c)) || is_held || readers c <> 1
    then None
    else
      match (op c, src c) with
      | Op.And, [ p; q ] -> by_first p (where p (where q a b) b)
      | Op.Or, [ p; q ] -> by_first p (where p a (where q a b))
      | _ -> None
  in
  fun u ->
    match (op u, src u) with
    | Op.Where, [ c; a; b ] -> in_turn u c a b
    | _ -> None

(* Lanes *)

let below n =
  let rec go p = if 2 * p < n then go (2 * p) else p in
  go 1

let uniform x = Option.value (Lanes.uniform x) ~default:x

type extremum = Least | Greatest

let extremum u =
  match src u with
  | [ c; a; b ] when is Op.Cmplt c ->
      let same x y = uniform x == uniform y in
      let x = nth c 0 and y = nth c 1 in
      if same x a && same y b then Some Least
      else if same x b && same y a then Some Greatest
      else None
  | _ -> None

let rotation u =
  let w = bits (dtype u) in
  let shifted o x =
    match src x with
    | [ v; k ] when is o x -> Option.map (fun k -> (v, k)) (literal k)
    | _ -> None
  in
  let by (left, right) =
    match (shifted Op.Shl left, shifted Op.Shr right) with
    | Some (v, k), Some (v', k')
      when v == v'
           && Int64.(
                add k k' = of_int w && compare k 0L > 0 && compare k' 0L > 0) ->
        Some (v, Int64.to_int k')
    | _ -> None
  in
  match (op u, src u) with
  | (Op.Add | Op.Or | Op.Xor), [ a; b ]
    when w >= 32 && Dtype.is_unsigned (dtype u) ->
      List.find_map by [ (a, b); (b, a) ]
  | _ -> None

let lane k x =
  if lanes x = 1 then x else if is Op.Stack x then nth x k else Lanes.at x [ k ]

let indexed lane n k =
  let at i = Shape.const_like k (`Int (Bigint.of_int i)) in
  let pick rest i = where (eq k (at i)) (lane i) rest in
  List.fold_left pick (lane 0) (List.init (n - 1) succ)

type lane = Lane of t * int | Scalar of t | Bits of int64

let same l l' =
  match (l, l') with
  | Lane (v, k), Lane (v', k') -> v == v' && k = k'
  | Scalar x, Scalar x' -> x == x'
  | Bits a, Bits b -> Int64.equal a b
  | _ -> false

let narrowed_from w v k =
  let is_int x = Dtype.mem (dtype x) Dtype.ints in
  (* [at]: the first of the bits, in each lane of [v]. *)
  let rec from v at =
    let here = (v, ((k * bits (dtype v)) + at) / w) in
    match src v with
    | [ x ]
      when is Op.Cast v && is_int v && is_int x
           && bits (dtype x) > bits (dtype v) ->
        from x at
    | [ x; count ] when is Op.Shr v && is_int v -> (
        match literal (uniform count) with
        | Some c
          when Int64.(rem c (of_int w)) = 0L
               && at + w + Int64.to_int c <= bits (dtype v) ->
            from x (at + Int64.to_int c)
        | _ -> here)
    | _ -> here
  in
  from v 0

let rec paired w = function
  | [] -> Some []
  | a :: b :: rest ->
      let pair =
        match (a, b) with
        | Lane (v, k), Lane (v', k') when v == v' && k mod 2 = 0 && k' = k + 1
          ->
            Some (Lane (v, k / 2))
        | Bits a, Bits b ->
            let low = Int64.(logand a (sub (shift_left 1L w) 1L)) in
            Some (Bits Int64.(logor (shift_left b w) low))
        | _ -> None
      in
      Option.bind pair (fun p ->
          Option.map (fun rest -> p :: rest) (paired w rest))
  | [ _ ] -> None

(* Accesses of vectors *)

type memory = { base : t; index : t option; scale : int; disp : int64 }

let whole base = { base; index = None; scale = 1; disp = 0L }

let on_bare f m =
  let base, deps = with_deps m.base in
  ordered (f { m with base }) deps

let rec address ~pointer at =
  match op at with
  | Op.Bitcast -> address ~pointer (nth at 0)
  | Op.After ->
      let m = address ~pointer (nth at 0) in
      { m with base = ordered m.base (List.tl (src at)) }
  | Op.Index | Op.Shrink ->
      let scale = Dtype.itemsize (dtype at) in
      let index, c, deps = terms at in
      let base =
        match address ~pointer (nth at 0) with
        | { base; index = None; disp = 0L; _ } -> base
        | m -> on_bare pointer m
      in
      {
        base = ordered base deps;
        index;
        scale;
        disp = Int64.(mul c (of_int scale));
      }
  | Op.Binary -> whole (pointer (whole at))
  | _ -> whole at

let is_power_of_two n = n land (n - 1) = 0
let past m b = { m with disp = Int64.(add m.disp (of_int (b / 8))) }

let rec load_parts ~load ~join b m =
  if is_power_of_two b then load b m
  else
    let first = below b in
    let low = load_parts ~load ~join first m in
    join first low (load_parts ~load ~join (b - first) (past m first))

let store_parts ~store ~drop b m x =
  let rec parts b m x =
    if is_power_of_two b then [ store b m x ]
    else
      let first = below b in
      store first m x :: parts (b - first) (past m first) (drop first x)
  in
  group (parts b m x)

(* Masks *)

(* The operations through which what booleans are compared from is looked for.
   Each node of a kernel is asked, so without a bound a chain would take the
   square of its length. *)
let followed = 16

(* The bits of what the booleans [u] are compared from, or of memory's, if their
   masks have a width of their own: those of the first vector they are computed
   from, looked for through [left] operations. *)
let rec compared_width ?(left = followed) ~in_vector u =
  let from = function
    | Some x when left > 0 -> compared_width ~left:(left - 1) ~in_vector x
    | _ -> None
  in
  match op u with
  | Op.Load -> if is_register (nth u 0) then None else Some 8
  | _ when compares u && not (is_bool (nth u 0)) -> Some (bits (compared u))
  | Op.Cast -> Some (bits (dtype (nth u 0)))
  | Op.Stack -> from (Option.map fst (List.find_map Lanes.lane_of (src u)))
  | _ ->
      let is_whole x = lanes x = lanes u && in_vector x in
      from (List.find_opt is_whole (src u))

let mask_width ~in_vector register u =
  let fitting n = register / below ((2 * n) - 1) in
  let vectors =
    if is Op.Stack u then List.filter_map Lanes.lane_of (src u) else []
  in
  let width = Option.value (compared_width ~in_vector u) ~default:32 in
  let narrowest w (v, _) = min w (fitting (lanes v)) in
  List.fold_left narrowest (min width (fitting (lanes u))) vectors

(* Legalization *)

let negate_bits u =
  let dt = dtype u in
  let w = bits dt in
  let sign = cconst (uint_of w) (`Int (Bigint.shift_left Bigint.one (w - 1))) in
  bitcast O.(bitcast (nth u 0) (uint_of w) lxor sign) dt

let negation_of_bits u =
  let w = bits (dtype u) in
  let is_sign x =
    let x = uniform x in
    is_literal x
    &&
    match value x with
    | `Int z ->
        Bigint.equal (Bigint.extract z 0 w)
          (Bigint.shift_left Bigint.one (w - 1))
    | _ -> false
  in
  match src (nth u 0) with
  | [ y; sign ]
    when is Op.Xor (nth u 0)
         && is Op.Bitcast y
         && Dtype.equal (dtype (nth y 0)) (dtype u)
         && lanes (nth y 0) = lanes u
         && is_sign sign ->
      Some (alu (nth y 0) Op.Neg [])
  | _ -> None

let multiply_add u =
  let operand x =
    if is Op.Neg x && Dtype.is_float (dtype x) then (true, nth x 0)
    else (false, x)
  in
  match List.map operand (src u) with
  | [ (na, a); (nb, b); (nc, c) ] -> ((na <> nb, nc), (a, b, c))
  | _ -> invalid_arg "a multiply-add of other than three operands"

let in_registers ~in_vector ~joins_masks register u =
  let reads_masks = is Op.Cast u || (is Op.Where u && not (is_bool u)) in
  let width x =
    if Shape.weak x || (joins_masks && reads_masks && is_bool x) then 0
    else if is_bool x then Option.value (compared_width ~in_vector x) ~default:8
    else bits (dtype x)
  in
  let widest = List.fold_left (fun w x -> max w (width x)) (width u) (src u) in
  let n = lanes u in
  if
    n = 1 || Shape.weak u
    || n * widest <= register
    || Lanes.is_shape_changing_bitcast u
  then None
  else Some (Vectors.split_lanes (register / widest) u (src u) n)

let pm_stacked_lanes =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op Op.Index
             ~src:[ Upat.op ~name:"lanes" Op.Stack; Upat.var "k" ])
          (fun m ->
            let k = m "k" in
            if not (is_literal k) then None
            else Some (nth (m "lanes") (Dtype.Value.to_int (vmax k))));
      ])
