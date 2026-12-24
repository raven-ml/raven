(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let z_const z = const (`Int z)

(* Integer division *)

(* The m and s with x // d = (x * m) >> s for 0 <= x <= vmax and d > 0, from
   Hacker's Delight, chapter 10. *)
let magicgu ?(from = 0) vmax d =
  let nc = Bigint.(pred (succ vmax / d * d)) in
  let rec search s =
    if s > max from (2 * Bigint.numbits vmax) then assert false
    else
      let p = Bigint.shift_left Bigint.one s in
      let r = Bigint.rem (Bigint.pred p) d in
      if Bigint.gt p Bigint.(nc * (d - one - r)) then
        (Bigint.((p + d - one - r) / d), s)
      else search (s + 1)
  in
  search from

(* The next integer type that holds x * m. *)
let widen : Dtype.t -> Dtype.t option = function
  | Int8 -> Some Int16
  | Int16 -> Some Int32
  | Int32 -> Some Int64
  | Int64 -> Some Uint64
  | Uint8 -> Some Uint16
  | Uint16 -> Some Uint32
  | Uint32 -> Some Uint64
  | _ -> None

(* -1 where [x] is negative, else 0. *)
let sign x =
  let last = Dtype.bitsize (dtype x) - 1 in
  O.(x lsr int last)

(* [x], from 0 to [vmax], divided by [d] as a product and a shift in the type
   [dt], if [r] has [dt] and [dt] holds the product. *)
let product r x vmax d dt =
  let m, s = magicgu vmax d in
  let known = dt = dtype x || Dtype.mem dt (Renderer.supported_dtypes r)
  and holds = Bigint.leq Bigint.(m * vmax) (Dtype.Value.to_z (Dtype.max dt)) in
  if known && holds then
    Some (cast O.((cast x dt * z_const m) lsr int s) (dtype x))
  else None

(* [x], from 0 to [vmax], divided by [d], which [vmax] reaches. *)
let rec positive_idiv ~dont_cast r x vmax d =
  let product = product r x vmax d in
  match product (dtype x) with
  | Some q -> Some q
  | None -> (
      (* Before computing in a wider type, which is slow, shift the powers of
         two out of [d] to make [x] smaller. *)
      let k = Bigint.trailing_zeros d in
      let shifted =
        if k = 0 then None
        else
          positive_idiv ~dont_cast:true r
            O.(x lsr int k)
            (Bigint.shift_right vmax k)
            (Bigint.shift_right d k)
      in
      match shifted with
      | None when not dont_cast -> Option.bind (widen (dtype x)) product
      | shifted -> shifted)

(* [x], that can be negative, times [m] and shifted right by [s], and one more
   for a negative [x]. [high m] is [x * m] shifted right by [k], where [takes
   m]. Elsewhere [m - 2^k] is multiplied: the rest of the product is [x * 2^k],
   so [x] is added after the shift. *)
let signed_product ~high ~takes x (m, s) k =
  let rest = s - k and less = Bigint.(m - shift_left one k) in
  let shifted h = O.((h lsr int rest) - sign x) in
  if takes m then Some (shifted (high m))
  else if takes less then Some (shifted O.(high less + x))
  else None

(* [x], of magnitudes up to [reach], divided by [d], which they reach. The shift
   rounds down, so the quotient of a negative [x] is one more, where [m > 2^s /
   d]: for [x = -y], [y * m / 2^s] is then above [y / d] and at most the next
   integer. A power of two has [m = 2^s / d]. *)
let signed_idiv r x reach d =
  let dt = dtype x in
  let y = if Dtype.bitsize dt < 32 then cast x Dtype.Int32 else x in
  let takes most m = Bigint.leq Bigint.(abs m * reach) most in
  let whole () =
    let ((m, s) as by) = magicgu reach d in
    let takes = takes (Dtype.Value.to_z (Dtype.max (dtype y))) in
    let k = if takes m then s else Bigint.numbits m in
    signed_product ~takes y by k ~high:(fun m -> O.((y * z_const m) lsr int k))
  in
  (* The high half of a product in 64 bits, by a signed integer of 32. No signed
     integer of 64 bits is shifted, which AVX2 does not do. The multiplier is
     the one for the greatest int32, and serves the least, of magnitude 2^31:
     they differ only where [d] divides 2^31 + 1, whose multiplier (2^32 + 2) /
     d takes 2^31 to the next integer itself. *)
  let high_half () =
    let high m =
      let product = O.(cast y Dtype.Int64 * z_const m) in
      cast O.(cast product Dtype.Uint64 lsr int 32) Dtype.Int32
    in
    let most = Dtype.Value.to_z (Dtype.max Dtype.Int32) in
    let takes m = Bigint.leq (Bigint.abs m) most in
    signed_product ~high ~takes y
      (magicgu ~from:32 (Bigint.min reach most) d)
      32
  in
  let has dt = Dtype.mem dt (Renderer.supported_dtypes r) in
  if Bigint.popcount d = 1 then None
  else
    match whole () with
    | None when dt = Dtype.Int32 && has Int64 && has Uint64 -> high_half ()
    | q -> Option.map (fun q -> cast q dt) q

let fast_idiv r x d =
  let dt = dtype x in
  let least =
    Bigint.max (Dtype.Value.to_z (vmin x)) (Dtype.Value.to_z (Dtype.min dt))
  and most =
    Bigint.min (Dtype.Value.to_z (vmax x)) (Dtype.Value.to_z (Dtype.max dt))
  in
  let reach = Bigint.(max (neg least) most) in
  if Bigint.sign d <= 0 then None
  else if Bigint.lt reach d then Some (const_like x (`Int Bigint.zero))
  else if Bigint.sign least >= 0 then positive_idiv ~dont_cast:false r x most d
  else if dt = Dtype.Weak_int then None
  else signed_idiv r x reach d

(* Threefry *)

let threefry2x32 x key =
  let u32 u = cast u Dtype.Uint32 in
  let x0 = u32 x and x1 = u32 O.(x lsr int 32) in
  let key0 = u32 key and key1 = u32 O.(key lsr int 32) in
  let rotations = [| [ 13; 15; 26; 6 ]; [ 17; 29; 16; 24 ] |] in
  let ks = [| key1; O.(key0 lxor key1 lxor int 0x1BD11BDA); key0 |] in
  (* One mix: the sum of the words, and that sum xor the second word rotated
     left by [r]. *)
  let mix (a, b) r =
    let sum = O.(a + b) and r' = 32 - r in
    (sum, O.(sum lxor ((b lsl int r) + (b lsr int r'))))
  in
  (* Round [i]: four mixes, then the key schedule's injection. *)
  let round words i =
    let a, b = List.fold_left mix words rotations.(i mod 2) in
    let ka = ks.(i mod 3) and kb = ks.((i + 1) mod 3) in
    (O.(a + ka), O.(b + kb + int i + int 1))
  in
  let lo, hi =
    List.fold_left round O.(x0 + ks.(2), x1 + ks.(0)) [ 0; 1; 2; 3; 4 ]
  in
  O.((cast hi Dtype.Uint64 lsl int 32) lor cast lo Dtype.Uint64)

(* Patterns *)

(* Both operands have one sign, so truncating and flooring agree. *)
let same_sign a b =
  Dtype.Value.(
    (vmin a >= of_int 0 && vmin b >= of_int 0)
    || (vmax a <= of_int 0 && vmax b <= of_int 0))

let sign_differs a b = O.(a < int 0 <> (b < int 0))

let floordiv_to_idiv a b =
  if same_sign a b then alu a Truncdiv [ b ]
  else
    O.(
      alu a Truncdiv [ b ]
      - ((alu a Truncmod [ b ] <> int 0) land sign_differs a b))

let floormod_to_mod a b =
  if same_sign a b then alu a Truncmod [ b ]
  else
    let r = alu a Truncmod [ b ] in
    O.(
      r
      + where
          ((r <> int 0) land sign_differs a b)
          b
          (const_like b (`Int Bigint.zero)))

(* The exponent of a constant that is 2^i, 0 <= i < 64: a constant under an
   operation on [x] holds the value it has there, so no shift by [x]'s width or
   more, which C leaves undefined, computes it. A product reads it modulo
   2^bits, so that the least int32 is 2^31, and a quotient in [x]'s type, where
   it is no power of two. *)
let power_of_two reading x c =
  match value c with
  | `Int z ->
      let z =
        match reading with
        | `Product when Bigint.sign z < 0 && Dtype.mem (dtype x) Dtype.ints ->
            Bigint.(z + shift_left one (Dtype.bitsize (dtype x)))
        | _ -> z
      in
      if Bigint.sign z > 0 && Bigint.popcount z = 1 && Bigint.numbits z <= 64
      then Some (Bigint.numbits z - 1)
      else None
  | _ -> None

(* As {!power_of_two}, 1 <= i: a shift by 0 is left as it is. *)
let shift_of reading x c =
  match power_of_two reading x c with Some v when v > 0 -> Some v | _ -> None

(* What [x] gains so that a quotient by [c], a power of two, that rounds down
   rounds towards zero: [c - 1] where [x] is negative. [None] if it never is. A
   choice of weak constants is made in int32, which costs a compiler nothing;
   where [in_type], it is made in [x]'s type, so that no lane is widened. *)
let bias ~in_type x c =
  let number u = if in_type then cast u (dtype x) else u in
  if Dtype.Value.(vmin x >= of_int 0) then None
  else Some (where O.(x < int 0) (number O.(c - int 1)) (number (int 0)))

(* Whether [x] divided by [c] is zero, so that the remainder is [x]. *)
let is_below x c =
  let q = alu x Truncdiv [ c ] in
  Dtype.Value.(vmin q >= of_int 0 && vmax q <= of_int 0)

(* The quotient or remainder [o] of [x] by the magnitude of a negative [c],
   unless [c] is the least value of [x]'s type, which holds no such
   magnitude. *)
let by_magnitude x o c =
  let least = Dtype.Value.to_z (Dtype.min (dtype x)) in
  match value c with
  | `Int z when Bigint.sign z < 0 && Bigint.lt least z ->
      Some (alu x o [ z_const (Bigint.neg z) ])
  | _ -> None

let rule = Pattern_matcher.rule

(* [rules] where [cond] holds, and otherwise none. *)
let only cond rules = if cond then rules else []

(* The matchers made, each under its arguments' key, so that a target's rules
   compile once in the process rather than for each kernel. Domains share the
   matchers, whose lazy state is atomic ({!Ops.Pattern_matcher.v}). Making a
   matcher builds none of its rules, so a rule that domains first try at once
   compiles on each of them. *)
let simplifying_made = Helpers.Memo.create ()

let simplifying_patterns ops =
  Helpers.Memo.get simplifying_made ops @@ fun () ->
  let has op = Op.Set.mem op ops in
  let x_int = Upat.var ~dtype:Dtype.ints "x" and c = Upat.cvar "c" in
  let a = Upat.var "a" and b = Upat.var "b" in
  Pattern_matcher.v (fun () ->
      List.concat
        [
          only (has Shr)
            [
              rule
                Upat.O.(x_int // c)
                (fun m ->
                  Option.map
                    (fun v -> O.(m "x" lsr int v))
                    (shift_of `Quotient (m "x") (m "c")));
            ];
          [
            rule
              Upat.O.(a // b)
              (fun m -> Some (floordiv_to_idiv (m "a") (m "b")));
          ];
          only (has And)
            [
              rule
                Upat.O.(x_int % c)
                (fun m ->
                  Option.map
                    (fun v ->
                      O.(m "x" land z_const Bigint.(pred (shift_left one v))))
                    (power_of_two `Quotient (m "x") (m "c")));
            ];
          [
            rule
              Upat.O.(a % b)
              (fun m -> Some (floormod_to_mod (m "a") (m "b")));
          ];
          only
            (not (has Threefry))
            [
              rule
                (Upat.op Threefry ~src:[ Upat.var "x"; Upat.var "key" ])
                (fun m -> Some (threefry2x32 (m "x") (m "key")));
            ];
        ])

(* Divisions and shifts past what a target defines *)

(* C leaves a signed division of the least value by -1 undefined, and x86 traps
   on it, on a vector lane of any width too. The least value's quotient by -1
   wraps to it and its remainder is 0. A division whose operands' bounds reach
   the least value and -1 computes on magnitudes in the unsigned type and takes
   its sign after: -2^31 / -1 is 2^31 / 1, negated to -2^31. *)
let pm_defined_div =
  let reaches v (lo, hi) = Dtype.Value.(lo <= v && v <= hi) in
  (* [x] on its operands' magnitudes in the unsigned type, its sign taken after:
     a quotient's is negative where exactly one operand is, a remainder's where
     the dividend is. *)
  let on_magnitudes x =
    let a = nth x 0 and b = nth x 1 in
    let negative v = O.(v < int 0) and minus v = alu v Op.Neg [] in
    let magnitude v =
      let w = cast v (Dtype.unsigned (dtype x)) in
      where (negative v) (minus w) w
    in
    let r = alu (magnitude a) (op x) [ magnitude b ] in
    let sign =
      if Op.equal (op x) Op.Truncdiv then
        alu (negative a) Op.Cmpne [ negative b ]
      else negative a
    in
    cast (where sign (minus r) r) (dtype x)
  in
  let division x =
    let bounds i = operand_bounds x (nth x i) in
    if
      reaches (Dtype.min (dtype x)) (bounds 0)
      && reaches (Dtype.Value.of_int (-1)) (bounds 1)
    then Some (on_magnitudes x)
    else None
  in
  let op = Op.Set.of_list Op.[ Truncdiv; Truncmod ] in
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.v ~op ~dtype:Dtype.sints ~name:"x" ()) (fun m ->
            division (m "x"));
      ])

(* A shift by a count at or past the width of its operand, or of its lane, is
   undefined in C, and a machine takes part of the count's bits. It is the exact
   shift wrapped: 0, or -1 for a negative value shifted right. A shift whose
   count's bounds leave the width shifts by the count's low bits and selects the
   result past it. *)
let pm_defined_shift =
  let shift x =
    let a = nth x 0 and k = nth x 1 and dt = dtype x in
    let w = Dtype.bitsize dt in
    if Dtype.Value.(of_int 0 <= vmin k && vmax k < of_int w) then None
    else
      let last = O.int (w - 1) in
      let inside = O.(k < int w) and low n = O.(n land last) in
      if Op.equal (op x) Op.Shr && List.mem dt Dtype.sints then
        Some (replace x ~src:[ a; low (where inside k last) ])
      else
        Some
          (where inside
             (replace x ~src:[ a; low k ])
             (vconst_like x (`Int Bigint.zero)))
  in
  let op = Op.Set.of_list Op.[ Shl; Shr ] in
  Pattern_matcher.v (fun () ->
      [
        rule (Upat.v ~op ~dtype:Dtype.ints ~name:"x" ()) (fun m ->
            shift (m "x"));
      ])

let pm_defined_div_shift =
  Pattern_matcher.concat [ pm_defined_div; pm_defined_shift ]

(* Nested extremes *)

(* Answers of {!holds}, a table of nodes per float type. *)
type memo = (Dtype.t * bool Ops.Tbl.t) list ref

let answers (memo : memo) dt =
  match List.find_opt (fun (d, _) -> Dtype.equal d dt) !memo with
  | Some (_, t) -> t
  | None ->
      let t = Ops.Tbl.create 16 in
      memo := (dt, t) :: !memo;
      t

(* Whether every value of the float node [u] is a value of the float type [dt]:
   a value of a type [dt] holds, a constant [dt] holds, a selection or a maximum
   of such values, or such a value converted without change. Each node's answer
   is kept, so a graph costs its size however its nodes are shared. *)
let rec holds memo dt u =
  let t = answers memo dt in
  match Ops.Tbl.find_opt t u with
  | Some b -> b
  | None ->
      let b =
        Dtype.equal (dtype u) dt
        || Dtype.can_lossless_cast (dtype u) dt
        ||
        match op u with
        | Const -> (
            match value u with
            | `Float x when Float.is_nan x -> true
            | `Float _ as v -> Dtype.equal_const (Dtype.truncate dt v) v
            | _ -> false)
        | Where -> holds memo dt (nth u 1) && holds memo dt (nth u 2)
        | Max -> List.for_all (holds memo dt) (src u)
        | Cast -> keeps memo u && holds memo dt (nth u 0)
        | _ -> false
      in
      Ops.Tbl.replace t u b;
      b

(* Whether the cast [u] keeps its float operand's value: it widens to a type
   that holds all of its operand's type, or narrows a value its type holds. *)
and keeps memo u =
  let s = nth u 0 in
  Dtype.is_float (dtype s)
  && Dtype.is_float (dtype u)
  && (Dtype.can_lossless_cast (dtype s) (dtype u) || holds memo (dtype u) s)

(* [u] without the casts that keep its value. LLVM's InstCombine narrows a
   float32 selection of widened float16 values to a float16 selection, which
   keeps every value, and folds through a widening that keeps it, so a float16
   selection widened to float32 and narrowed back, as rune computes one, nests
   as the selection does. *)
let unwrapped u =
  let memo = ref [] in
  let rec go u =
    if Op.equal (op u) Cast && keeps memo u then go (nth u 0) else u
  in
  go u

(* Whether [a] and [b] are one value: one node once unwrapped, or float
   constants of the same bits. *)
let same a b =
  let a = unwrapped a and b = unwrapped b in
  a == b
  || Op.equal (op a) Const
     && Op.equal (op b) Const
     && Dtype.is_float (dtype a)
     && Dtype.is_float (dtype b)
     && Dtype.equal_const (value a) (value b)

(* [u] as a selection of [v] and [c] by their comparison, [(v < c) ? v : c] or
   [(c < v) ? c : v] a minimum, [(v < c) ? c : v] or [(c < v) ? v : c] a
   maximum, each up to casts that keep values: [v], whether it is a minimum,
   whether it picks [c] where the comparison is false, at a tie or a NaN, the
   comparison's [c] and the selection. *)
let extreme_of c u =
  let u = unwrapped u in
  if not (Op.equal (op u) Where) then None
  else
    match src u with
    | [ cond; t; f ] when Op.equal (op cond) Cmplt -> (
        match src cond with
        | [ p; q ]
          when ((same t p && same f q) || (same t q && same f p))
               && not (same p q) ->
            if same p c || same q c then
              let v, c' = if same p c then (q, p) else (p, q) in
              Some (v, same t p, same f c, c', u)
            else None
        | _ -> None)
    | _ -> None

(* A minimum of a minimum against one [c], or a maximum of a maximum, is one
   selection: the inner one where it picks [c] at a tie or the two pick alike,
   and otherwise the one of [v] that picks [c] there, [(v < c) ? v : c] or [(c <
   v) ? v : c], cast to the outer one's type, which holds its values. LLVM's
   InstCombine folds the outer into the inner one whatever they pick: with [m =
   (0.0 < v) ? 0.0 : v], [(m < 0.0) ? m : 0.0] becomes [m], -0.0 at v = -0.0
   where the selection gives 0.0, from -O1 on every target in clang 19, and in
   NVRTC 13.4. Made one here, LLVM finds no such nest to fold, up to the casts
   {!unwrapped} sees through. *)
let nested_extreme o =
  match src o with
  | [ cond; _; _ ] when Op.equal (op cond) Cmplt ->
      List.find_map
        (fun m ->
          let c = if m == nth cond 0 then nth cond 1 else nth cond 0 in
          match (extreme_of c o, extreme_of c m) with
          | Some (v_o, min_o, keeps_o, _, _), Some (v, min_i, keeps_i, c, inner)
            when same v_o m && min_o = min_i ->
              let r =
                if keeps_i || keeps_o = keeps_i then inner
                else if min_i then where O.(v < c) v c
                else where O.(c < v) v c
              in
              Some
                (if Dtype.equal (dtype r) (dtype o) then r else cast r (dtype o))
          | _ -> None)
        (src cond)
  | _ -> None

(* The greatest or the least of two values as a selection, the form that
   instructions are selected from: [a] unless [b] is greater, or less. A
   constant is second, and a conditional move then leaves its register. *)
let greatest a b = where O.(a < b) b a
let least a b = where O.(b < a) b a

(* Late patterns *)

(* The constant every lane of [u] is, if it is one. *)
let constant u =
  let x = Option.value (Lanes.uniform u) ~default:u in
  if is_literal x then Some x else None

(* A division by a power of two is the product by its reciprocal, where that is
   a float of the type: both round one number. *)
let exact_reciprocal a b =
  let dt = dtype a in
  let product c =
    let x = Dtype.Value.to_float (vmin c) in
    let r = `Float (1. /. x) in
    let is_power = Float.abs (fst (Float.frexp x)) = 0.5 in
    let is_held = Dtype.Value.(Dtype.truncate dt r = r) in
    if is_power && is_held && Float.is_finite (1. /. x) then
      Some (mul a (const_like a r))
    else None
  in
  Option.bind (constant b) product

let late_made = Helpers.Memo.create ()

let late_patterns ~fast_idiv:divides ops =
  Helpers.Memo.get late_made (divides, ops) @@ fun () ->
  let has op = Op.Set.mem op ops in
  let var = Upat.var and cvar = Upat.cvar in
  let x_int = var ~dtype:Dtype.ints "x" in
  let c = cvar "c" in
  let cdiv x d = Upat.op Truncdiv ~src:[ x; d ]
  and cmod x d = Upat.op Truncmod ~src:[ x; d ] in
  let int_value u = match value u with `Int z -> Some z | _ -> None in
  let fast ctx m = Option.bind (int_value (m "d")) (fast_idiv ctx (m "x")) in
  let boolean name = var ~dtype:[ Bool ] name in
  let bias = bias ~in_type:divides in
  Pattern_matcher.v (fun () ->
      List.concat
        [
          [
            rule
              (Upat.op Bitcast ~dtype:[ Bool ]
                 ~src:[ var ~dtype:[ Int8; Uint8 ] "x" ])
              (fun m -> Some (cast (m "x") Bool));
            rule
              (Upat.op Bitcast ~dtype:[ Int8; Uint8 ]
                 ~src:[ boolean "x" ]
                 ~name:"b")
              (fun m -> Some (cast (m "x") (dtype (m "b"))));
          ];
          [ rule (Upat.op Where ~name:"o") (fun m -> nested_extreme (m "o")) ];
          only
            (has Cmplt && not (has Max))
            [
              rule (Upat.op Max ~name:"m") (fun m ->
                  Some (greatest (nth (m "m") 0) (nth (m "m") 1)));
            ];
          only (has Or)
            [
              rule
                Upat.O.(
                  Upat.logical_not (boolean "x")
                  land Upat.logical_not (boolean "y"))
                (fun m -> Some (logical_not O.(m "x" lor m "y")));
            ];
          only (has Shl)
            [
              rule
                Upat.O.(x_int * c)
                (fun m ->
                  Option.map
                    (fun v -> O.(m "x" lsl int v))
                    (shift_of `Product (m "x") (m "c")));
            ];
          only divides
            [
              rule
                (cmod (var ~dtype:Dtype.sints "x") c)
                (fun m -> by_magnitude (m "x") Truncmod (m "c"));
              rule
                (cdiv (var ~dtype:Dtype.sints "x") c)
                (fun m ->
                  Option.map O.( ~- ) (by_magnitude (m "x") Truncdiv (m "c")));
            ];
          only
            (divides && has And)
            [
              rule (cmod x_int c) (fun m ->
                  let x = m "x" and c = m "c" in
                  let low x = O.(x land (c - int 1)) in
                  let remainder _ =
                    if is_below x c then x
                    else
                      match bias x c with
                      | None -> low x
                      | Some b -> O.(low (x + b) - b)
                  in
                  Option.map remainder (shift_of `Quotient x c));
            ];
          only (has Shr)
            (List.concat
               [
                 [
                   rule
                     (cdiv (var ~dtype:Dtype.uints "x") c)
                     (fun m ->
                       Option.map
                         (fun v -> O.(m "x" lsr int v))
                         (shift_of `Quotient (m "x") (m "c")));
                   rule (cdiv x_int c) (fun m ->
                       Option.map
                         (fun v ->
                           match bias (m "x") (m "c") with
                           | None -> O.(m "x" lsr int v)
                           | Some b -> O.((m "x" + b) lsr int v))
                         (shift_of `Quotient (m "x") (m "c")));
                 ];
                 only divides
                   [
                     rule_ctx (cdiv x_int (cvar "d")) fast;
                     rule_ctx
                       (cmod x_int (cvar "d"))
                       (fun ctx m ->
                         Option.map
                           (fun q -> O.(m "x" - (m "d" * q)))
                           (fast ctx m));
                   ];
               ]);
          only (has Neg)
            (rule
               Upat.O.(var "x" * c)
               (fun m ->
                 match
                   ( value (m "c"),
                     Dtype.const (dtype (m "x")) (`Int Bigint.minus_one) )
                 with
                 | (#Dtype.value as c), (#Dtype.value as minus_one)
                   when Dtype.Value.(c = minus_one) ->
                     Some (alu (m "x") Neg [])
                 | _ -> None)
            :: only (has Sub)
                 [
                   rule
                     Upat.O.(var "x" + Upat.alu (var "y") Neg [])
                     (fun m -> Some (alu (m "x") Sub [ m "y" ]));
                 ]);
          only (has Cmplt)
            [
              (* Not [x < c] is [c - 1 < x], and not [c < x] is [x < c + 1],
                 unless [c - 1] or [c + 1] wraps. *)
              rule
                (Upat.logical_not Upat.O.(x_int < c))
                (fun m ->
                  if Dtype.Value.(vmin (m "c") = Dtype.min (dtype (m "x"))) then
                    None
                  else Some O.(m "c" - int 1 < m "x"));
              rule
                (Upat.logical_not Upat.O.(c < x_int))
                (fun m ->
                  if Dtype.Value.(vmin (m "c") = Dtype.max (dtype (m "x"))) then
                    None
                  else Some O.(m "x" < m "c" + int 1));
              rule
                Upat.O.((cvar "c1" < x_int) land (x_int < cvar "c2"))
                (fun m ->
                  match (value (m "c1"), value (m "c2")) with
                  | (#Dtype.value as c1), (#Dtype.value as c2)
                    when Dtype.Value.(c1 + of_int 1 = c2 - of_int 1) ->
                      Some (eq (m "x") O.(m "c1" + int 1))
                  | _ -> None);
            ];
          only (has Cmpne)
            [
              rule
                (Upat.logical_not (Upat.eq (var "x") (var "y")))
                (fun m -> Some (alu (m "x") Cmpne [ m "y" ]));
            ];
          (* A reciprocal is [1 / x], the same value rounded once. A product by
             one stays a product: [a / b] would round once where [a * (1 / b)]
             rounds twice, and change its value. *)
          only (has Fdiv)
            [
              rule
                (Upat.reciprocal (var "x"))
                (fun m -> Some (alu (float 1.0) Fdiv [ m "x" ]));
            ];
          only
            (divides && has Fdiv)
            [
              rule
                (Upat.op Fdiv ~name:"u" ~src:[ var "a"; var "b" ])
                (fun m ->
                  Option.map
                    (in_shape_of (m "u"))
                    (exact_reciprocal (m "a") (m "b")));
            ];
        ])

(* What a compiler folds

   No compiler reads a kernel whose instructions are selected here, so what one
   folds in C is folded before. *)

let is_int u = Dtype.mem (dtype u) Dtype.ints

(* The bitwise complement of the integer [u] where no instruction computes it:
   of a constant, of a complement, and of a selection, a conversion or the
   greatest of them, [left] deep at most. *)
let rec complement ?(left = 3) u =
  let complement x = if left = 0 then None else complement ~left:(left - 1) x in
  let dt = dtype u in
  let ones =
    if Dtype.is_unsigned dt then Dtype.max dt else `Int Bigint.minus_one
  in
  let is_ones c = Dtype.Value.(vmin c = ones) in
  match (constant u, op u, src u) with
  | Some c, _, _ ->
      Some (const ~dtype:dt (Dtype.Value.(ones - vmin c) :> Dtype.const))
  | _, Op.Xor, [ x; y ] when Option.fold (constant y) ~none:false ~some:is_ones
    ->
      Some x
  | _, Op.Where, [ c; a; b ] -> (
      match (complement a, complement b) with
      | Some a, Some b -> Some (where c a b)
      | _ -> None)
  | _, Op.Max, [ a; b ] -> (
      match (complement a, complement b) with
      | Some a, Some b -> Some (least a b)
      | _ -> None)
  | _, Op.Cast, [ x ]
    when Dtype.is_int (dtype x)
         && ((not (Dtype.is_unsigned (dtype x)))
            || Dtype.itemsize dt <= Dtype.itemsize (dtype x)) ->
      Option.map (fun x -> cast x dt) (complement x)
  | _ -> None

let complement_of ops =
  Upat.op Op.Xor ~name:"u" ~src:[ Upat.v ~op:ops (); Upat.wild ]

(* The complement [u] of an integer as what it complements twice. *)
let complemented_twice u =
  let a = nth u 0 in
  match complement u with
  | Some y when y == a && is_int u -> complement a
  | _ -> None

(* The low bits of the shift [x] of wider lanes are the shift in lanes of their
   own width, which a register holds more of. [u] converts [x] to them. *)
let narrow_shift u x =
  let dt = dtype u and wide = nth x 0 in
  let w = Dtype.bitsize dt in
  let in_width c = Dtype.Value.(of_int 0 <= vmin c && vmin c < of_int w) in
  let is_held v =
    is_int v
    && Dtype.bitsize (dtype v) <= w
    && (is Op.Shl x || (Dtype.is_unsigned (dtype v) && Dtype.is_unsigned dt))
  in
  match constant (nth x 1) with
  | Some c
    when max_numel u > 1
         && w < Dtype.bitsize (dtype x)
         && is Op.Cast wide
         && is_held (nth wide 0)
         && in_width c ->
      let v = cast (nth wide 0) dt in
      Some (alu v (op x) [ const_like v (vmin c :> Dtype.const) ])
  | _ -> None

(* The elementwise operation [x] on constants alone, one a lane of a vector at
   least, as the stack of its lanes' operations, each of which folds. *)
let on_lanes x =
  let is_lanes s = is Op.Stack s && List.for_all is_literal (src s) in
  let is_constant s = is_literal s || is_lanes s in
  let lane i s = if is_lanes s then nth s i else s in
  if
    List.exists is_lanes (src x)
    && List.for_all is_constant (src x)
    && not (Lanes.is_shape_changing_bitcast x)
  then
    let at i = replace x ~src:(List.map (lane i) (src x)) in
    Some (stack (List.init (max_numel x) at))
  else None

(* The lane [k] of the operation [x] on vectors of one lane, as that of its
   operands' lanes: no instruction of scalars reads a vector, and what cancels
   in scalars folds. On arm64 and riscv64 a register holds two int64, so of
   three one is left over, a vector of one lane; the kernels tested on x86-64
   leave none. *)
let lone_lane x k =
  let lane s =
    if shape s = [] then s else if is Op.Stack s then nth s 0 else index s [ k ]
  in
  if
    Op.Set.mem (op x) Op.Set.elementwise
    && shape x = [ Int 1 ]
    && not (Lanes.is_shape_changing_bitcast x)
  then Some (replace x ~src:(List.map lane (src x)))
  else None

(* The lane [k] of the bits [x] of a stack of scalars, as the scalar's. *)
let lane_bits x k =
  match src x with
  | [ s ] when is Op.Bitcast x && is Op.Stack s && is_literal k ->
      let lane = nth s (Dtype.Value.to_int (vmax k)) in
      if shape lane = [] && not (Lanes.is_shape_changing_bitcast x) then
        Some (bitcast lane (dtype x))
      else None
  | _ -> None

(* The comparison [x] of a constant with a selection, or with a boolean's
   integer, as the selection of what each arm compares to. The arms are
   constants or such selections, whose comparisons fold. Where [x] is an
   equality of integers, one constant arm is enough, and the other is compared
   once, as the selection was. An order would split clamps, whose one value
   others read too, and a float's equality the [<=] it is half of. *)
let on_choice x =
  let is_constant s = constant s <> None in
  let halves = (not (is Op.Cmplt x)) && is_int (nth x 0) in
  let is_bit s = is Op.Cast s && Dtype.is_bool (dtype (nth s 0)) && is_int s in
  let rec is_known s =
    is_constant s || is_bit s
    || (is Op.Where s && is_known (nth s 1) && is_known (nth s 2))
  in
  let choice s =
    match src s with
    | [ c; a; b ]
      when is Op.Where s
           && (is_known s || (halves && (is_constant a || is_constant b))) ->
        Some (c, a, b)
    | [ c ] when is_bit s ->
        let bit n = cconst (dtype s) (`Int (Bigint.of_int n)) in
        Some (c, bit 1, bit 0)
    | _ -> None
  in
  let select (c, a, b) compare =
    let arm s = compare (Option.value (constant s) ~default:s) in
    Some (where c (arm a) (arm b))
  in
  let compare a b = alu a (op x) [ b ] in
  match src x with
  | [ a; b ] -> (
      match (choice a, constant b, constant a, choice b) with
      | Some chosen, Some k, _, _ -> select chosen (fun a -> compare a k)
      | _, _, Some k, Some chosen -> select chosen (fun b -> compare k b)
      | _ -> None)
  | _ -> None

let pm_select_max =
  Pattern_matcher.v (fun () ->
      [
        (* One whose lanes were its constants' alone stays: nothing after these
           rules reads a scalar expanded to lanes. *)
        rule
          (complement_of (Op.Set.of_list [ Op.Max ]))
          (fun m ->
            let u = m "u" in
            match complemented_twice u with
            | Some x as least when equal_shape (shape x) (shape u) -> least
            | _ -> None);
        rule
          (Upat.op Op.Max ~src:[ Upat.var "a"; Upat.var "b" ])
          (fun m -> Some (greatest (m "a") (m "b")));
      ])

(* The maximum of [c] and a maximum [m] of [c] and another, up to casts that
   keep values. A maximum gives its first operand unless the second is greater,
   so [max m c] is [m], zeros and NaN included, and so is [max c m] where [m]
   has [c] first. Where [m] has it second, a float's is [max c] of the other. A
   bfloat16 that a target narrows by its bits is not seen through. *)
let repeated_max x =
  let within m c =
    match src (unwrapped m) with
    | [ a; b ] when is Op.Max (unwrapped m) ->
        if same a c then Some (`First, b)
        else if same b c then Some (`Second, a)
        else None
    | _ -> None
  in
  let a = nth x 0 and b = nth x 1 in
  match (within a b, within b a) with
  | Some _, _ -> Some a
  | None, Some (`First, _) -> Some b
  | None, Some (`Second, _) when is_int x -> Some b
  | None, Some (`Second, other) -> Some (alu a Op.Max [ cast other (dtype x) ])
  | None, None -> None

let uncompiled_patterns =
  let shift = Upat.v ~op:(Op.Set.of_list [ Op.Shl; Op.Shr ]) ~name:"x" () in
  let var = Upat.var in
  (* Each result takes the shape of the node [u] it rewrites. A rule reads a
     constant of lanes as the constant, and builds on the other operand, which
     may be a scalar. *)
  let rule p f = rule p (fun m -> Option.map (in_shape_of (m "u")) (f m)) in
  Pattern_matcher.v (fun () ->
      [
        rule
          (complement_of (Op.Set.of_list [ Op.Where; Op.Cast ]))
          (fun m -> complemented_twice (m "u"));
        rule (Upat.op Op.Max ~name:"u") (fun m -> repeated_max (m "u"));
        rule (Upat.op Op.Cast ~name:"u" ~dtype:Dtype.ints ~src:[ shift ])
          (fun m -> narrow_shift (m "u") (m "x"));
        rule (Upat.v ~op:Op.Set.elementwise ~name:"u" ()) (fun m ->
            on_lanes (m "u"));
        rule (Upat.v ~op:Op.Set.comparison ~name:"u" ()) (fun m ->
            on_choice (m "u"));
        rule
          (Upat.op Op.Index ~name:"u" ~src:[ var "x"; var "k" ])
          (fun m ->
            match lane_bits (m "x") (m "k") with
            | None -> lone_lane (m "x") (m "k")
            | bits -> bits);
      ])
