(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let shl = Transcendental.shl
let shr = Transcendental.shr
let rule = Pattern_matcher.rule
let ops l = Op.Set.of_list l
let uint = Dtype.Uint32
let longs = Dtype.[ Int64; Uint64 ]
let narrow_floats = Dtype.(fp8s @ [ Bfloat16; Float16 ])
let is_long dt = Dtype.mem dt longs

(* Rounding *)

let exact x to_ =
  let src = dtype x in
  let limit = Bigint.shift_left Bigint.one (1 + snd (Dtype.finfo to_)) in
  Dtype.equal src Dtype.Bool
  || Dtype.is_int src
     && Dtype.Value.(`Int (Bigint.neg limit) <= vmin x && vmax x <= `Int limit)

(* The cast [y] lands on one of the two values of [to_] around [x], and its
   exact conversion back says which: where [y] lies past [x], away from zero,
   its bits step back towards zero, and where [y] is not [x] its last bit is
   set. An integer whose [y] is the power of two past its type's range cannot be
   converted back; it rounded up, so it reads as the value below. *)
let narrow x to_ =
  let src = dtype x in
  let more_precise =
    match to_ with
    | Dtype.Float32 ->
        Dtype.mem src Dtype.[ Float64; Int32; Uint32; Int64; Uint64 ]
    | Float64 -> is_long src
    | _ -> false
  in
  if (not more_precise) || exact x to_ then cast x to_
  else
    let word = Dtype.unsigned to_ in
    let y = cast x to_ in
    let or_top, back =
      if Dtype.is_float src then (Fun.id, cast y src)
      else
        let k = Dtype.bitsize src - if Dtype.is_unsigned src then 0 else 1 in
        let precision = 1 + snd (Dtype.finfo to_) in
        let edge = Float.ldexp 1. k in
        let top = O.(float edge <= y) in
        let below = float (edge -. Float.ldexp 1. (k - precision)) in
        ((fun c -> O.(top lor c)), cast (where top below y) src)
    in
    let zero = const_like x (`Int Bigint.zero) in
    let away =
      or_top O.((x < back) land (zero < x) lor ((back < x) land (x < zero)))
    in
    let bits = bitcast y word in
    let truncated = where away O.(bits - int 1) bits in
    bitcast O.(truncated lor cast (or_top (back <> x)) word) to_

(* A source more precise than float32 reaches it rounded to odd. *)
let pm_through_float32 dts =
  let rule = Pattern_matcher.rule in
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op ~dtype:dts ~src:[ Upat.var "x" ] ~name:"y" Op.Cast)
          (fun m ->
            let x = m "x" in
            if Dtype.equal (dtype x) Float32 || is Op.Const x then None
            else Some (cast (narrow x Float32) (dtype (m "y"))));
        rule
          (Upat.op ~src:[ Upat.var ~dtype:dts "y" ] ~name:"x" Op.Cast)
          (fun m ->
            let x = m "x" in
            if Dtype.equal (dtype x) Float32 then None
            else Some (cast (cast (m "y") Float32) (dtype x)));
      ])

(* Floats a target has no arithmetic for *)

let create_non_native_float_pats ?(casting = true) dts =
  let computing =
    Pattern_matcher.v (fun () ->
        (* An operation whose operands meet at an emulated type computes in
           float32: each operand is committed to that type, a weak constant
           included, then widened, and the result is cast back to the
           operation's type. *)
        [
          rule
            (Upat.v
               ~op:(Op.Set.diff Op.Set.alu (ops [ Op.Where ]))
               ~name:"x" ())
            (fun m ->
              let x = m "x" in
              let dt = promo_dtype (src x) in
              if not (Dtype.mem dt dts) then None
              else
                let widened s = cast (ccast s dt) Dtype.Float32 in
                let wide = replace x ~src:(List.map widened (src x)) in
                Some (cast wide (dtype x)));
        ])
  in
  if casting then Pattern_matcher.concat [ computing; pm_through_float32 dts ]
  else computing

(* bfloat16 is float32's top 16 bits, so a narrowing rounds the low 16 away, to
   nearest with ties to even. A carry past the fraction moves the exponent, as
   it must. A NaN sets its quiet bit first, since the bits that made it a NaN
   may be among those dropped. *)
let cast_float_to_bf16 x =
  let bits = bitcast x Dtype.Uint32 in
  let rounded =
    O.(
      where (x <> x)
        (bits lor int 0x400000)
        (bits + ((bits lsr int 16) land int 1) + int 0x7fff))
  in
  bitcast (cast O.(rounded lsr int 16) Dtype.Uint16) Dtype.Bfloat16

(* Conversions between float32 and bfloat16 on their bits, which need no
   compiler intrinsic. *)
let pm_manual_bf16_cast =
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op ~dtype:[ Dtype.Float32 ]
             ~src:[ Upat.var ~dtype:[ Dtype.Bfloat16 ] "x" ]
             Op.Cast)
          (fun m ->
            let bits = cast (bitcast (m "x") Dtype.Uint16) Dtype.Uint32 in
            Some (bitcast O.(bits lsl int 16) Dtype.Float32));
        rule
          (Upat.op ~dtype:[ Dtype.Bfloat16 ]
             ~src:[ Upat.var ~dtype:[ Dtype.Float32 ] "x" ]
             Op.Cast)
          (fun m -> Some (cast_float_to_bf16 (m "x")));
      ])

(* Long as two ints *)

let l2i_dt : Dtype.t -> Dtype.t = function
  | Int64 -> Int32
  | Uint64 -> Uint32
  | dt -> invalid_arg (Format.asprintf "%a is not a long" Dtype.pp dt)

(* [abs x] is the float [x] times its sign, which is 0 at 0. *)
let abs x =
  let c v = const_like x (`Float v) in
  O.(x * where (x <> int 0) (where (x < int 0) (c (-1.)) (c 1.)) (c 0.))

let unpack32 v =
  let u = bitcast v uint in
  (O.(u land int 0xFFFF), shr u 16)

let reindex ?(mul = 1) idx off =
  match (op idx, src idx) with
  | Op.Shrink, buf :: i :: _ ->
      if mul <> 1 then invalid_arg "can't reindex SHRINK with mul != 1";
      replace idx ~op:Op.Index
        ~src:[ buf; O.(unwrapped ~dtype:Int32 i + int off) ]
  | _, buf :: i :: rest ->
      replace idx
        ~src:(buf :: O.((unwrapped ~dtype:Int32 i * int mul) + int off) :: rest)
  | _ -> invalid_arg "reindex needs a buffer and an index"

(* A long as its two words, low first. [dt], where an operation takes it, is the
   words' type, [Int32] or [Uint32]. Section 4.3.1 of TAOCP. *)
module Long = struct
  let unsupported op =
    invalid_arg
      (Printf.sprintf "long decomposition of %s unsupported" (Op.name op))

  let zero dt = const ~dtype:dt (`Int Bigint.zero)
  let reinterpret dt (a0, a1) = (bitcast a0 dt, bitcast a1 dt)
  let select c (a0, a1) (b0, b1) = (where c a0 b0, where c a1 b1)
  let logic op (a0, a1) (b0, b1) = (v op ~src:[ a0; b0 ], v op ~src:[ a1; b1 ])

  let add (a0, a1) (b0, b1) =
    let low = O.(a0 + b0) in
    (low, O.(a1 + b1 + (bitcast low uint < bitcast a0 uint)))

  let sub (a0, a1) (b0, b1) =
    (O.(a0 - b0), O.(a1 - b1 - (bitcast a0 uint < bitcast b0 uint)))

  let neg dt a = sub (zero dt, zero dt) a

  let mul dt (a0, a1) (b0, b1) =
    let a00, a01 = unpack32 a0 and b00, b01 = unpack32 b0 in
    (* [c] times 2^16, as a long. *)
    let scaled c = (bitcast (shl c 16) dt, bitcast (shr c 16) dt) in
    let mid = add (scaled O.(a00 * b01)) (scaled O.(a01 * b00)) in
    add mid
      ( bitcast O.(a00 * b00) dt,
        O.(bitcast (a01 * b01) dt + (a0 * b1) + (a1 * b0)) )

  let cmplt (a0, a1) (b0, b1) =
    O.((a1 < b1) lor (eq a1 b1 land (bitcast a0 uint < bitcast b0 uint)))

  let cmp op ((a0, a1) as a) ((b0, b1) as b) =
    match op with
    | Op.Cmplt -> cmplt a b
    | Op.Cmpeq -> O.(eq a0 b0 land eq a1 b1)
    | Op.Cmpne -> O.((a0 <> b0) lor (a1 <> b1))
    | op -> unsupported op

  let max a b = select (cmplt a b) b a

  (* [within b x past] is [x] where the count [b] is below 64 and [past]
     elsewhere: the count is read whole, as the renderer's own shifts read
     theirs. A count whose bounds lie below 64 needs no check, and its low word
     alone decides the shift. *)
  let within ((b0, b1) as b) x past =
    let below_64 =
      Dtype.Value.(
        vmin b1 = of_int 0
        && vmax b1 = of_int 0
        && of_int 0 <= vmin b0
        && vmax b0 < of_int 64)
    in
    if below_64 then x
    else
      let limit =
        ( const_like b0 (`Int (Bigint.of_int 64)),
          const_like b1 (`Int Bigint.zero) )
      in
      where (cmplt b limit) x past

  let shift_left dt (a0, a1) ((b0, _) as b) =
    let a0u = bitcast a0 uint and a1u = bitcast a1 uint in
    let n = cast O.(b0 land int 31) uint in
    let lo = bitcast O.(a0u lsl n) dt in
    let hi =
      bitcast O.((a1u lsl n) lor ((a0u lsr int 1) lsr (int 31 - n))) dt
    in
    let far = O.(b0 >= int 32) and zero = zero dt in
    (within b (where far zero lo) zero, within b (where far lo hi) zero)

  let shift_right dt (a0, a1) ((b0, _) as b) =
    let a0u = bitcast a0 uint and a1u = bitcast a1 uint in
    let n = cast O.(b0 land int 31) uint in
    let lo =
      bitcast O.((a0u lsr n) lor ((a1u lsl int 1) lsl (int 31 - n))) dt
    in
    let hi = O.(a1 lsr (b0 land int 31)) in
    (* The vacated high word: sign bits when signed, else 0. *)
    let fill = if Dtype.equal dt Int32 then O.(a1 lsr int 31) else zero dt in
    let far = O.(b0 >= int 32) in
    (within b (where far hi lo) fill, within b (where far fill hi) fill)

  (* TAOCP's Algorithm 4.3.1D could be faster, but it must be parameterised over
     the width of the divisor. *)
  let div op dt a b =
    let z = zero uint in
    (* A signed long's sign, and the words of its magnitude. *)
    let magnitude ((_, w1) as w) =
      let u = reinterpret uint w in
      let negative = O.(w1 < zero dt) in
      (negative, select negative (neg uint u) u)
    in
    let signs, a, b =
      if Dtype.equal dt Int32 then
        let a_neg, a = magnitude a and b_neg, b = magnitude b in
        (Some (a_neg, b_neg), a, b)
      else (None, a, b)
    in
    let count n = (const ~dtype:uint (`Int (Bigint.of_int n)), z) in
    (* Bit [i] of the quotient, from the top: the remainder takes the dividend's
       bit [i], and loses the divisor where it holds it. *)
    let step ((q0, q1), r) i =
      let r0, r1 = shift_left uint r (count 1) in
      let bit = fst (shift_right uint a (count i)) in
      let r = (O.(r0 lor (bit land int 1)), r1) in
      let holds = logical_not (cmplt r b) in
      let set w = O.(w lor shl (cast holds uint) (i mod 32)) in
      let q = if i < 32 then (set q0, q1) else (q0, set q1) in
      (q, select holds (sub r b) r)
    in
    let q, r =
      List.fold_left step ((z, z), (z, z)) (List.init 64 (fun k -> 63 - k))
    in
    match signs with
    | None -> if op = Op.Truncmod then r else q
    | Some (a_neg, b_neg) ->
        (* A quotient is negative where one operand is, a remainder where the
           dividend is. *)
        let signed w = (reinterpret dt (neg uint w), reinterpret dt w) in
        if op = Op.Truncmod then
          let nr, r = signed r in
          select a_neg nr r
        else
          let nq, q = signed q in
          select O.(a_neg lxor b_neg) nq q

  (* [of_value x dt] is [x], of a type other than a long, cast to the long
     [dt]. *)
  let of_value x dt =
    let wdt = l2i_dt dt in
    if not (Dtype.is_float (dtype x)) then
      (* The high word is the sign extension; unsigned and bool sources zero
         extend. *)
      let lo = cast x wdt in
      let zero = const_like lo (`Int Bigint.zero) in
      if Dtype.equal (dtype x) Bool || Dtype.mem (dtype x) Dtype.uints then
        (lo, zero)
      else
        let negative = O.(x < const_like x (`Int Bigint.zero)) in
        (lo, where negative (const_like lo (`Int Bigint.minus_one)) zero)
    else
      (* The words of |trunc x|, exact in the float; a negative x negates the
         pair. A float narrower than a float32 holds no 2^32, so it widens
         first. *)
      let x = if Dtype.equal (dtype x) Float64 then x else cast x Float32 in
      let a = abs (trunc x) in
      let hi = trunc O.(a / int 0x1_0000_0000) in
      let word v = bitcast (cast v uint) wdt in
      let w = (word O.(a - (hi * int 0x1_0000_0000)), word hi) in
      select O.(x < int 0) (neg wdt w) w

  (* [to_value a dt] is the long [a] cast to [dt], a type other than a long. *)
  let to_value ((a0, a1) as a) (dt : Dtype.t) =
    match dt with
    | Float64 ->
        O.((cast a1 dt * int 0x1_0000_0000) + cast (bitcast a0 uint) dt)
    | Float32 ->
        (* 24-bit chunks are exact in a float32, so only their sum rounds;
           outside [-2^47, 2^47) they are of x >> 16, with a sticky last bit. *)
        let wdt = dtype a0 in
        let small = eq O.(a1 lsr int 15) O.(a1 lsr int 31) in
        let shifted n =
          let n = const_like a0 (`Int (Bigint.of_int n)) in
          fst (shift_right wdt a (n, const_like a0 (`Int Bigint.zero)))
        in
        let hi = where small (shifted 24) O.(a1 lsr int 8) in
        let sticky = cast O.(a0 land int 0xffff <> int 0) wdt in
        let lo = O.(where small a0 (shifted 16 lor sticky) land int 0xffffff) in
        let scale = where small (float 1.) (float 65536.) in
        cast
          O.(((cast hi Float32 * int 0x1000000) + cast lo Float32) * scale)
          dt
    | dt when Dtype.is_float dt ->
        (* Through a float32 rounded to nearest, a narrower float rounds
           twice. *)
        invalid_arg
          (Format.asprintf "a long casts to %a through a float32 rounded to odd"
             Dtype.pp dt)
    | dt -> cast (bitcast a0 uint) dt
end

let l2i_define x =
  (* A variable cannot be decomposed. *)
  match arg x with
  | Param p when addrspace x = Some Dtype.Alu ->
      invalid_arg
        (Printf.sprintf "long decomposition of variable %s unsupported"
           (Option.value p.name ~default:"None"))
  | Param p ->
      let size =
        if shape x = [] then nth x 0 else size_src (Some (2 * max_numel x))
      in
      replace x
        ~arg:(Param { p with dtype = l2i_dt p.dtype; vmin_vmax = None })
        ~src:(size :: List.tl (src x))
  | _ -> invalid_arg "a long definition needs a parameter argument"

(* The pair of a long is the long bitcast to two words; its words are the pair's
   lanes. *)
let l2i_pair x =
  Upat.op Op.Bitcast ~name:"p" ~src:[ Upat.op Op.Stack ~src:[ x ] ]

let l2i_words x =
  let p = bitcast (v Op.Stack ~src:[ x ]) (l2i_dt (dtype x)) in
  (index p [ int 0 ], index p [ int 1 ])

(* A shift's count: a long, or a [Uint32] whose bits are the count's low word.
   [dt] is the words' type. *)
let count dt n =
  if is_long (dtype n) then l2i_words n else (bitcast n dt, Long.zero dt)

let pm_long_decomp =
  let long = Upat.var ~dtype:longs in
  Pattern_matcher.v (fun () ->
      [
        (* The decomposition's own rewrite can mint bare constants: they commit
           at the long sibling's type. *)
        rule (Upat.v ~op:Op.Set.all ~name:"x" ()) (fun m ->
            let x = m "x" in
            Some
              (Uop_weak.commit_weak_consts x
                 (List.find_map
                    (fun s ->
                      if is_long (dtype s) then Some (dtype s) else None)
                    (src x))));
        rule (Upat.v ~op:Op.Set.defines ~dtype:longs ~name:"x" ()) (fun m ->
            Some (l2i_define (m "x")));
        (* A store, a comparison and a cast out of a long consume the words of
           their long sources; a stored word is no longer a long. *)
        rule
          (Upat.op Op.Store ~name:"st" ~src:[ long "idx"; long "val" ])
          (fun m ->
            let st = m "st" and idx = m "idx" in
            let lo, hi = l2i_words (m "val") in
            Some
              (group
                 (List.mapi
                    (fun w x -> replace st ~src:[ reindex ~mul:2 idx w; x ])
                    [ lo; hi ])));
        rule
          (Upat.v ~op:Op.Set.comparison
             ~perm:[ long "a"; Upat.wild ]
             ~name:"x" ())
          (fun m ->
            let x = m "x" in
            let a = l2i_words (nth x 0) and b = l2i_words (nth x 1) in
            Some (Long.cmp (op x) a b));
        rule
          (Upat.op Op.Cast ~src:[ long "a" ] ~name:"x")
          (fun m ->
            let x = m "x" and a = m "a" in
            let dt = dtype x in
            if is_long dt then None
            else if Dtype.mem dt narrow_floats then
              (* A float32 rounded to odd, which the cast rounds once. *)
              Some (cast (narrow a Float32) dt)
            else Some (Long.to_value (l2i_words a) dt));
        (* A pair becomes the stack of the long's two words. *)
        rule
          (l2i_pair (Upat.op Op.Load ~src:[ Upat.var "idx" ]))
          (fun m ->
            let idx = m "idx" in
            Some
              (v Op.Stack
                 ~src:(List.init 2 (fun w -> load (reindex ~mul:2 idx w) []))));
        (* A constant splits by value; the general cast rule below would drop
           its high word. *)
        rule
          (l2i_pair (Upat.op Op.Cast ~src:[ Upat.op Op.Const ~name:"c" ]))
          (fun m ->
            let dt = dtype (m "p") in
            match value (m "c") with
            | #Dtype.value as c ->
                let word w =
                  let n = Bigint.shift_right (Dtype.Value.to_z c) (32 * w) in
                  const ~dtype:dt (Dtype.truncate dt (`Int n) :> Dtype.const)
                in
                Some (v Op.Stack ~src:[ word 0; word 1 ])
            | _ -> None);
        rule
          (l2i_pair (Upat.op Op.Cast ~src:[ Upat.var "a" ] ~name:"x"))
          (fun m ->
            let a = m "a" in
            if is_long (dtype a) then None
            else
              let lo, hi = Long.of_value a (dtype (m "x")) in
              Some (v Op.Stack ~src:[ lo; hi ]));
        (* A cast between long types reinterprets the words; a bare constant
           source commits at the long type. *)
        rule
          (l2i_pair (Upat.v ~op:Op.Set.elementwise ~name:"x" ()))
          (fun m ->
            let x = m "x" and dt = dtype (m "p") in
            let w = l2i_words in
            let lo, hi =
              match
                (op x, src (Uop_weak.commit_weak_consts x (Some (dtype x))))
              with
              | Op.Neg, [ a ] -> Long.neg dt (w a)
              | (Op.Cast | Op.Bitcast), [ a ] when is_long (dtype a) ->
                  Long.reinterpret dt (w a)
              | Op.Add, [ a; b ] -> Long.add (w a) (w b)
              | Op.Sub, [ a; b ] -> Long.sub (w a) (w b)
              | Op.Mul, [ a; b ] -> Long.mul dt (w a) (w b)
              | Op.Mulacc, [ a; b; c ] ->
                  Long.add (Long.mul dt (w a) (w b)) (w c)
              | ((Op.Truncdiv | Op.Truncmod) as op), [ a; b ] ->
                  Long.div op dt (w a) (w b)
              | ((Op.Xor | Op.Or | Op.And) as op), [ a; b ] ->
                  Long.logic op (w a) (w b)
              | Op.Max, [ a; b ] -> Long.max (w a) (w b)
              | Op.Shl, [ a; n ] -> Long.shift_left dt (w a) (count dt n)
              | Op.Shr, [ a; n ] -> Long.shift_right dt (w a) (count dt n)
              | Op.Where, [ c; a; b ] -> Long.select c (w a) (w b)
              | op, _ -> Long.unsupported op
            in
            Some (v Op.Stack ~src:[ lo; hi ]));
      ])

(* Floats *)

(* [v >> s], rounded to nearest, ties to even. *)
let rne v s =
  let low = int ((1 lsl (s - 1)) - 1)
  and q = shr v s
  and half = shr v (s - 1) in
  O.(q + (half land int 1 land ((v land low <> int 0) lor (q land int 1))))

(* The context of the float decomposition: the emulated float, and the rewrites
   of nodes within rules ({!f2f_rewrite}). *)
type float_ctx = { fr : Dtype.t; kept : Ops.t Tbl.t }

let f2f v fr to_ =
  let is_narrow dt = Dtype.mem dt narrow_floats in
  if
    not
      ((Dtype.equal fr Float32 && is_narrow to_)
      || (Dtype.equal to_ Float32 && is_narrow fr))
  then
    invalid_arg
      (Format.asprintf "unsupported decomp %a -> %a" Dtype.pp fr Dtype.pp to_);
  let fs = Dtype.bitsize fr and fb = Transcendental.exponent_bias fr in
  let fe, fm = Dtype.finfo fr in
  let ts = Dtype.bitsize to_ and tb = Transcendental.exponent_bias to_ in
  let te, tm = Dtype.finfo to_ in
  let ones n = int ((1 lsl n) - 1) and bit n = int (1 lsl n) in
  let tdt = Dtype.unsigned to_ in
  let sign_bit = bit (fs - 1) and magnitude = ones (fs - 1) in
  let exp_ones = int (((1 lsl te) - 1) lsl tm) in
  let rebias = int ((tb - fb) lsl tm) and unbias = int ((fb - tb) lsl tm) in
  if Dtype.equal to_ Float32 then begin
    let sign = shl (cast O.(v land sign_bit) tdt) (ts - fs) in
    let nosign = cast O.(v land magnitude) tdt in
    let exp = shr nosign fm and widened = shl nosign (tm - fm) in
    let norm = O.(widened + rebias) and nan = O.(widened lor exp_ones) in
    (* A subnormal of a format with float32's exponent keeps its bits; any other
       is mantissa * 2^(1 - bias - m), a float32 normal, built from the mantissa
       converted exactly. *)
    let subnormal =
      if fb = tb then widened
      else
        let exponent_shift = int ((fb + fm - 1) lsl tm) in
        let scaled = O.(bitcast (cast nosign Float32) tdt - exponent_shift) in
        where (eq nosign (int 0)) (int 0) scaled
    in
    let finite = where (eq exp (int 0)) subnormal norm in
    if Dtype.mem fr Dtype.fp8_fnuz then
      let fnuz_nan = O.((sign <> int 0) land eq nosign (int 0)) in
      let qnan = int ((((1 lsl te) - 1) lsl tm) lor (1 lsl (tm - 1))) in
      bitcast (where fnuz_nan qnan O.(sign lor finite)) to_
    else
      (* e4m3 has one NaN. *)
      let is_nan =
        if Dtype.equal fr Fp8e4m3 then eq nosign (ones (fm + fe))
        else eq exp (ones fe)
      in
      bitcast O.(sign lor where is_nan nan finite) to_
  end
  else begin
    let dropped = fm - tm and shift = fs - ts and to_sign = bit (ts - 1) in
    let sign = O.(shr v shift land to_sign) in
    let nosign = O.(v land magnitude) in
    let exp = O.(shr v fm land ones fe) in
    (* One past the greatest finite code: the infinity, or the NaN of a format
       without one, which saturates below it. *)
    let top =
      if Dtype.equal to_ Fp8e4m3 then int 0x7f
      else if Dtype.mem to_ Dtype.fp8_fnuz then int 0x80
      else exp_ones
    in
    let inf = int (((1 lsl fe) - 1) lsl fm) in
    let no_infinity = Dtype.mem to_ (Dtype.Fp8e4m3 :: Dtype.fp8_fnuz) in
    let limit = if no_infinity then O.(top - int 1) else top in
    let norm = minimum O.(rne nosign dropped - unbias) limit in
    (* A NaN is the format's quiet NaN, of its sign. *)
    let nan =
      let low = if Dtype.mem to_ Dtype.fp8s then ones tm else bit (tm - 1) in
      O.(top lor low)
    in
    (* Below [to_]'s least exponent, the significand shifted right by [k] and
       rounded to nearest even is the subnormal's mantissa; one that rounds up
       to the least normal is its code too. A format with float32's exponent
       rounds its subnormals as its normals. *)
    let finite =
      if fb = tb then norm
      else
        let least = int (1 + fb - tb) and far = int (fm + 2) in
        let first = int (1 + fb - tb + dropped) and implicit = bit fm in
        let sig_ = O.(v land ones fm lor implicit) in
        (* The shift, from 1 to [far], also where the value is normal and the
           result goes unused, so that no count reaches the width. *)
        let underflow = O.(exp < least) and k = O.(first - exp) in
        let k = where underflow (where O.(k < far) k far) (int 1) in
        let q = O.(sig_ lsr k)
        and half = O.((sig_ lsr (k - int 1)) land int 1) in
        let sticky = O.(sig_ land ((int 1 lsl (k - int 1)) - int 1) <> int 0) in
        let sub = O.(q + (half land (sticky lor (q land int 1)))) in
        where underflow sub norm
    in
    let code =
      if Dtype.mem to_ Dtype.fp8_fnuz then
        (* An fnuz format has one NaN, the code of negative zero, and no
           negative zero. *)
        where
          O.(inf <= nosign)
          top
          (where (eq finite (int 0)) (int 0) O.(sign lor finite))
      else
        let special = where (eq nosign inf) limit finite in
        O.(sign lor where (inf < nosign) nan special)
    in
    cast code tdt
  end

let f2f_store st idx value fr =
  let narrowed x = f2f (bitcast x uint) Float32 fr in
  match max_numel value with
  | 1 -> replace st ~src:[ idx; narrowed value ]
  | n ->
      group
        (List.init n (fun i ->
             replace st ~src:[ reindex idx i; narrowed (index value [ int i ]) ]))

(* [x], a float32, rounded to the emulated float [fr]: its bits encoded as
   [fr]'s, decoded back. *)
let rounded fr x = f2f (f2f (bitcast x uint) Float32 fr) fr Float32

(* [f2f_load ctx x] is the load [x] of [ctx.fr], widened to float32, one load
   per lane. *)
let rec f2f_load ctx x =
  let storage_idx = f2f_rewrite ctx (nth x 0) in
  let rest = List.tl (src x) in
  let widened idx = f2f (load idx rest) ctx.fr Float32 in
  match max_numel x with
  | 1 -> widened storage_idx
  | n ->
      v Op.Stack ~src:(List.init n (fun i -> widened (reindex storage_idx i)))

(* The bits that [x], a value of the emulated float, moves from storage without
   arithmetic: a load, a constant, a bit reinterpretation of an integer, a
   selection between such values, and stacks and lanes of them. A move keeps
   every code, a signalling NaN's included, where converting through the
   emulating float would quiet it. *)
and moved ctx x =
  let all xs =
    List.fold_right
      (fun x acc ->
        match (x, acc) with Some x, Some xs -> Some (x :: xs) | _ -> None)
      xs (Some [])
  in
  let fr = ctx.fr in
  let tdt = Dtype.unsigned fr in
  match (op x, src x) with
  | (Op.Const | Op.Cast), _
    when Dtype.equal (dtype x) fr || Dtype.equal (dtype x) Dtype.Weak_float -> (
      (* A constant the float holds exactly, as its bits. *)
      match value x with
      | #Dtype.value as c when Dtype.equal_const (Dtype.const fr c) c ->
          Some (const ~dtype:tdt (Dtype.bitcast fr tdt c :> Dtype.const))
      | _ -> None
      | exception Invalid_argument _ -> None)
  | _ when not (Dtype.equal (dtype x) fr) -> None
  | Op.Load, [ idx ] -> Some (load (f2f_rewrite ctx idx) [])
  | Op.Bitcast, [ y ] when not (Dtype.is_float (dtype y)) ->
      let y = f2f_rewrite ctx y in
      Some (if Dtype.equal (dtype y) tdt then y else bitcast y tdt)
  | Op.Where, [ c; a; b ] -> (
      match (moved ctx a, moved ctx b) with
      | Some a, Some b -> Some (where c a b)
      | _ -> None)
  | Op.Stack, xs ->
      Option.map (fun xs -> v Op.Stack ~src:xs) (all (List.map (moved ctx) xs))
  | Op.Index, lanes :: at when addrspace x = Some Dtype.Alu ->
      Option.map (fun lanes -> index lanes at) (moved ctx lanes)
  | _ -> None

(* A node's rewrite within a rule, kept for the pass: an address reaches through
   shared memory's stores to loads whose addresses are rewritten within it
   again, and a CUDA kernel of bfloat16 attention for sm_75, its loads 7 to 9
   such rewrites deep, did not render in 8 minutes. The table is here, not in
   [graph_rewrite]: no other rule of tolk's rewrites a node by its own rules
   within a pass, and the engine cannot tell that a nested call's rules and
   context are its caller's. *)
and f2f_rewrite ctx x =
  match Tbl.find_opt ctx.kept x with
  | Some r -> r
  | None ->
      let r =
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx x
          (Before_sources (Lazy.force pm_float_decomp))
      in
      Tbl.replace ctx.kept x r;
      r

and pm_float_decomp =
  lazy
    (let emulated ctx x = Dtype.equal (dtype x) ctx.fr in
     let storage ctx idx = Dtype.equal (dtype idx) (Dtype.unsigned ctx.fr) in
     let floats = Dtype.floats in
     Pattern_matcher.v (fun () ->
         [
           rule_ctx (Upat.v ~op:Op.Set.defines ~name:"x" ()) (fun ctx m ->
               let x = m "x" in
               match arg x with
               | Param p when emulated ctx x ->
                   Some
                     (replace x
                        ~arg:(Param { p with dtype = Dtype.unsigned ctx.fr }))
               | _ -> None);
           (* An index into a load or a stack selects a lane of a value already
              converted, which the load rules below own. *)
           rule_ctx
             (Upat.v
                ~op:(ops [ Op.Index; Op.Shrink ])
                ~allow_any_len:true
                ~src:
                  [
                    Upat.v
                      ~op:(Op.Set.diff Op.Set.all (ops [ Op.Load; Op.Stack ]))
                      ();
                  ]
                ~name:"x" ())
             (fun ctx m ->
               let x = m "x" in
               if not (emulated ctx x) then None
               else
                 let idx = f2f_rewrite ctx (nth x 0) in
                 Some (with_first x idx));
           rule_ctx (Upat.op Op.Load ~dtype:floats ~name:"x") (fun ctx m ->
               let x = m "x" in
               if emulated ctx x then Some (f2f_load ctx x) else None);
           (* A bitcast of a load loads the bits. *)
           rule_ctx
             (Upat.op Op.Bitcast ~src:[ Upat.op Op.Load ~name:"ld" ] ~name:"bc")
             (fun ctx m ->
               let ld = m "ld" in
               if not (emulated ctx ld) then None
               else
                 Some
                   (bitcast
                      (load (f2f_rewrite ctx (nth ld 0)) (List.tl (src ld)))
                      (dtype (m "bc"))));
           (* A bitcast from the emulating float. *)
           rule_ctx
             (Upat.op Op.Bitcast ~src:[ Upat.var ~dtype:floats "x" ] ~name:"bc")
             (fun ctx m ->
               let x = m "x" and bc = m "bc" in
               if
                 Dtype.equal (dtype x) Float32
                 && Dtype.bitsize (dtype bc) = Dtype.bitsize ctx.fr
               then
                 Some (replace bc ~src:[ f2f (bitcast x uint) Float32 ctx.fr ])
               else None);
           (* A bitcast to the emulated float. *)
           rule_ctx
             (Upat.op Op.Bitcast ~src:[ Upat.var "x" ] ~name:"bc")
             (fun ctx m ->
               if Dtype.equal (dtype (m "bc")) ctx.fr then
                 Some
                   (f2f
                      (bitcast (m "x") (Dtype.unsigned ctx.fr))
                      ctx.fr Float32)
               else None);
           rule_ctx
             (Upat.op Op.Cast ~dtype:floats ~src:[ Upat.var "val" ] ~name:"x")
             (fun ctx m ->
               if emulated ctx (m "x") then
                 Some (rounded ctx.fr (narrow (m "val") Float32))
               else None);
           rule_ctx
             (Upat.v
                ~op:(Op.Set.union Op.Set.alu (ops [ Op.Stack; Op.Index ]))
                ~dtype:floats ~name:"x" ())
             (fun ctx m ->
               let x = m "x" in
               let widened s = if emulated ctx s then cast s Float32 else s in
               if emulated ctx x then
                 Some (replace x ~src:(List.map widened (src x)))
               else None);
           (* A store of a move stores the bits moved. *)
           rule_ctx
             (Upat.v ~op:(ops [ Op.Store ]) ~allow_any_len:true
                ~src:[ Upat.var "idx"; Upat.var "val" ]
                ~name:"st" ())
             (fun ctx m ->
               let st = m "st" and value = m "val" in
               if not (emulated ctx value) then None
               else
                 Option.map
                   (fun bits ->
                     replace st
                       ~src:
                         (f2f_rewrite ctx (m "idx")
                         :: bits
                         :: List.tl (List.tl (src st))))
                   (moved ctx value));
           rule_ctx
             (Upat.op Op.Store ~name:"st"
                ~src:
                  [
                    Upat.or_casted (Upat.var "idx");
                    Upat.var ~dtype:floats "val";
                  ])
             (fun ctx m ->
               let idx = m "idx" and value = m "val" in
               if Dtype.equal (dtype value) Float32 && storage ctx idx then
                 Some (f2f_store (m "st") idx value ctx.fr)
               else None);
         ]))

(* Forced as the module initialises, on one domain: the compilers' domains would
   race to force it first, and a lazy value that two domains force at once
   raises. *)
let pm_float_decomp = Lazy.force pm_float_decomp

(* Passes *)

let emulable = narrow_floats @ longs

let computes r =
  let supported = Renderer.supported_dtypes r in
  List.filter
    (fun dt -> Dtype.mem dt supported || Dtype.mem dt emulable)
    Dtype.all

(* [as_signed dt] is [dt], but [Int64] for [Uint64]: unsigned 64-bit integers
   are emulated with signed ones. *)
let as_signed dt = if Dtype.equal dt Uint64 then Dtype.Int64 else dt

let emulates r =
  let supported = Renderer.supported_dtypes r in
  fun dt ->
    let dt = as_signed dt in
    Dtype.mem dt emulable && not (Dtype.mem dt supported)

(* Each type the kernel uses and the target emulates, in promotion order, is
   rewritten by its own pass. *)
let do_dtype_decomps r sink =
  let emulated = emulates r in
  let types =
    Nodes.to_list (backward_slice ~calls:Skip sink)
    |> List.map (fun u -> as_signed (dtype u))
    |> List.filter emulated
    |> List.sort_uniq Dtype.compare
  in
  List.fold_left
    (fun sink fr ->
      if Setting.value Setting.debug >= 2 then
        Format.eprintf "emulating %a as %a@." Dtype.pp fr Dtype.pp
          (if Dtype.is_float fr then Dtype.Float32 else Int32);
      if Dtype.is_float fr then
        graph_rewrite ~calls:Skip ~pass:Fixed_point
          ~ctx:{ fr; kept = Tbl.create 64 }
          sink (Before_sources pm_float_decomp)
      else
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink
          (Before_sources pm_long_decomp))
    sink types

let pm_dtype_decomps =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Sink ~name:"sink") (fun r m ->
            Some (do_dtype_decomps r (m "sink")));
      ])
