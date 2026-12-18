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
let is_long dt = Dtype.mem dt longs

(* Rounding *)

(* The unsigned integer of a float's width, which holds its bits. *)
let f2f_dt dt =
  match Dtype.bitsize dt with
  | 8 -> Dtype.Uint8
  | 16 -> Uint16
  | 32 -> Uint32
  | 64 -> Uint64
  | _ ->
      invalid_arg
        (Format.asprintf "%a has no unsigned integer of its width" Dtype.pp dt)

(* [x] as a float32 or a double rounded to odd: towards zero, with the last bit
   set if bits were dropped. A float of at least two bits less precision
   rounded to nearest from it is [x] rounded to nearest once. Only a source
   more precise than [to_] needs it, and an integer whose bounds lie within
   2^p, [p] being [to_]'s precision, is exact in one. The conversion to [to_]
   need only land on one of the two values around [x], as C11 6.3.1.4p2 and
   6.3.1.5p1 promise: its exact conversion back says which. An integer that
   lands on the power of two past its type's range cannot be cast back, and
   rounded up. *)
(* [x]'s bounds lie within 2^p, [p] being [to_]'s precision: every value is
   exact in [to_]. A bool's bounds are 0 and 1. *)
let exact x to_ =
  let src = dtype x in
  let limit = Bigint.shift_left Bigint.one (1 + snd (Dtype.finfo to_)) in
  Dtype.equal src Dtype.Bool
  || Dtype.is_int src
     && Dtype.Value.(`Int (Bigint.neg limit) <= vmin x && vmax x <= `Int limit)

let narrow x to_ =
  let src = dtype x in
  let more_precise =
    match to_ with
    | Dtype.Float32 ->
        Dtype.mem src Dtype.[ Float64; Int32; Uint32; Int64; Uint64 ]
    | Float64 -> is_long src
    | _ -> false
  in
  let precision () = 1 + snd (Dtype.finfo to_) in
  if (not more_precise) || exact x to_ then cast x to_
  else
    let word = f2f_dt to_ in
    let y = cast x to_ in
    let or_top, back =
      if Dtype.is_float src then (Fun.id, cast y src)
      else
        let k = Dtype.bitsize src - if Dtype.is_unsigned src then 0 else 1 in
        let edge = Float.ldexp 1. k in
        let top = O.(float edge <= y) in
        let below = float (edge -. Float.ldexp 1. (k - precision ())) in
        ((fun c -> O.(top lor c)), cast (where top below y) src)
    in
    let zero = const_like x (`Int Bigint.zero) in
    let away =
      or_top O.((x < back) land (zero < x) lor ((back < x) land (x < zero)))
    in
    let bits = bitcast y word in
    let truncated = where away O.(bits - int 1) bits in
    bitcast O.(truncated lor cast (or_top (back <> x)) word) to_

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
      replace idx ~op:Op.Index ~src:[ buf; O.(i + int off) ]
  | _, buf :: i :: rest ->
      replace idx ~src:(buf :: O.((i * int mul) + int off) :: rest)
  | _ -> invalid_arg "reindex needs a buffer and an index"

let pair = function [ a; b ] -> (a, b) | _ -> invalid_arg "expected two words"

(* Section 4.3.1 of TAOCP. The result is the two words of a long, low first, or
   one value for a comparison or a cast to another type. *)
let rec l2i op dt uops =
  let zero = const ~dtype:dt (`Int Bigint.zero) in
  let bin () =
    match uops with
    | [ a0; a1; b0; b1 ] -> (a0, a1, b0, b1)
    | _ ->
        invalid_arg
          (Printf.sprintf "long %s needs two long operands" (Op.name op))
  in
  (* A shift's operands: its count is a long, or a Uint32, whose bits are the
     count's low word; the words it computes in stay [dt]. *)
  let shift () =
    match uops with
    | [ a0; a1; b0; b1 ] -> (a0, a1, b0, b1)
    | [ a0; a1; b ] -> (a0, a1, bitcast b dt, zero)
    | _ ->
        invalid_arg
          (Printf.sprintf "long %s needs a long operand and a count"
             (Op.name op))
  in
  (* [within b0 b1 x past] is [x] where the count is below 64 and [past]
     elsewhere: the count is read whole, as the renderer's own shifts read
     theirs. A count whose bounds lie below 64 needs no check, and its low word
     alone decides the shift. *)
  let within b0 b1 x past =
    let below_64 =
      Dtype.Value.(
        vmin b1 = of_int 0
        && vmax b1 = of_int 0
        && of_int 0 <= vmin b0
        && vmax b0 < of_int 64)
    in
    if below_64 then x
    else
      let inside =
        List.hd
          (l2i Op.Cmplt dt
             [
               b0;
               b1;
               const_like b0 (`Int (Bigint.of_int 64));
               const_like b1 (`Int Bigint.zero);
             ])
      in
      where inside x past
  in
  let words a0 a1 = [ a0; a1 ] in
  match op with
  | Op.Neg -> l2i Op.Sub dt (zero :: zero :: uops)
  | Op.Cast when is_long dt && not (Dtype.is_float (dtype (List.hd uops))) ->
      (* The high word is the sign extension; unsigned and bool sources zero
         extend. *)
      let x = List.hd uops in
      let lo = cast x (l2i_dt dt) in
      let zero = const_like lo (`Int Bigint.zero) in
      if Dtype.equal (dtype x) Bool || Dtype.mem (dtype x) Dtype.uints then
        words lo zero
      else
        words lo
          (where
             O.(x < const_like x (`Int Bigint.zero))
             (const_like lo (`Int Bigint.minus_one))
             zero)
  | Op.Cast when is_long dt ->
      (* The words of |trunc x|, exact in the float; a negative x negates the
         pair. A float narrower than a float32 holds no 2^32, so it widens
         first. *)
      let x = List.hd uops in
      let x = if Dtype.equal (dtype x) Float64 then x else cast x Float32 in
      let a = abs (trunc x) in
      let hi = trunc O.(a / int 0x1_0000_0000) in
      let word v = bitcast (cast v uint) (l2i_dt dt) in
      let w = [ word O.(a - (hi * int 0x1_0000_0000)); word hi ] in
      List.map2
        (fun n p -> where O.(x < int 0) n p)
        (l2i Op.Neg (l2i_dt dt) w)
        w
  | Op.Cast when Dtype.equal dt Float64 ->
      let a0, a1 = pair uops in
      [ O.((cast a1 dt * int 0x1_0000_0000) + cast (bitcast a0 uint) dt) ]
  | Op.Cast when Dtype.equal dt Float32 ->
      (* 24-bit chunks are exact in a float32, so only their sum rounds; outside
         [-2^47, 2^47) they are of x >> 16, with a sticky last bit. *)
      let a0, a1 = pair uops in
      let wdt = dtype a0 in
      let small = eq O.(a1 lsr int 15) O.(a1 lsr int 31) in
      let shifted n =
        List.hd
          (l2i Op.Shr wdt
             [
               a0;
               a1;
               const_like a0 (`Int (Bigint.of_int n));
               const_like a0 (`Int Bigint.zero);
             ])
      in
      let hi = where small (shifted 24) O.(a1 lsr int 8) in
      let sticky = cast O.(a0 land int 0xffff <> int 0) wdt in
      let lo = O.(where small a0 (shifted 16 lor sticky) land int 0xffffff) in
      let scale = where small (float 1.) (float 65536.) in
      [
        cast
          O.(((cast hi Float32 * int 0x1000000) + cast lo Float32) * scale)
          dt;
      ]
  | Op.Cast when Dtype.is_float dt ->
      (* Through a float32 rounded to nearest, a narrower float rounds twice. *)
      invalid_arg
        (Format.asprintf "a long casts to %a through a float32 rounded to odd"
           Dtype.pp dt)
  | Op.Cast -> [ cast (bitcast (List.hd uops) uint) dt ]
  | Op.Bitcast ->
      let a0, a1 = pair uops in
      words (bitcast a0 dt) (bitcast a1 dt)
  | Op.Shl ->
      let a0, a1, b0, b1 = shift () in
      let a0u = bitcast a0 uint and a1u = bitcast a1 uint in
      let n = cast O.(b0 land int 31) uint in
      let lo = bitcast O.(a0u lsl n) dt in
      let hi =
        bitcast O.((a1u lsl n) lor ((a0u lsr int 1) lsr (int 31 - n))) dt
      in
      let far = O.(b0 >= int 32) in
      words
        (within b0 b1 (where far zero lo) zero)
        (within b0 b1 (where far lo hi) zero)
  | Op.Shr ->
      let a0, a1, b0, b1 = shift () in
      let a0u = bitcast a0 uint and a1u = bitcast a1 uint in
      let n = cast O.(b0 land int 31) uint in
      let lo =
        bitcast O.((a0u lsr n) lor ((a1u lsl int 1) lsl (int 31 - n))) dt
      in
      let hi = O.(a1 lsr (b0 land int 31)) in
      (* The vacated high word: sign bits when signed, else 0. *)
      let fill = if Dtype.equal dt Int32 then O.(a1 lsr int 31) else zero in
      let far = O.(b0 >= int 32) in
      words
        (within b0 b1 (where far hi lo) fill)
        (within b0 b1 (where far fill hi) fill)
  | Op.Add ->
      let a0, a1, b0, b1 = bin () in
      let low = O.(a0 + b0) in
      words low O.(a1 + b1 + (bitcast low uint < bitcast a0 uint))
  | Op.Sub ->
      let a0, a1, b0, b1 = bin () in
      words O.(a0 - b0) O.(a1 - b1 - (bitcast a0 uint < bitcast b0 uint))
  | Op.Mul ->
      let a0, a1, b0, b1 = bin () in
      let a00, a01 = unpack32 a0 and b00, b01 = unpack32 b0 in
      let cross0 = O.(a00 * b01) and cross1 = O.(a01 * b00) in
      let mid =
        l2i Op.Add dt
          [
            bitcast (shl cross0 16) dt;
            bitcast (shr cross0 16) dt;
            bitcast (shl cross1 16) dt;
            bitcast (shr cross1 16) dt;
          ]
      in
      l2i Op.Add dt
        (mid
        @ [
            bitcast O.(a00 * b00) dt;
            O.(bitcast (a01 * b01) dt + (a0 * b1) + (a1 * b0));
          ])
  | Op.Truncdiv | Op.Truncmod -> long_division op dt (bin ())
  | Op.Cmplt ->
      let a0, a1, b0, b1 = bin () in
      [ O.((a1 < b1) lor (eq a1 b1 land (bitcast a0 uint < bitcast b0 uint))) ]
  | Op.Cmpeq ->
      let a0, a1, b0, b1 = bin () in
      [ O.(eq a0 b0 land eq a1 b1) ]
  | Op.Cmpne ->
      let a0, a1, b0, b1 = bin () in
      [ O.((a0 <> b0) lor (a1 <> b1)) ]
  | Op.Xor | Op.Or | Op.And ->
      let a0, a1, b0, b1 = bin () in
      words (v op ~src:[ a0; b0 ]) (v op ~src:[ a1; b1 ])
  | Op.Where -> (
      match uops with
      | [ c; a0; a1; b0; b1 ] -> words (where c a0 b0) (where c a1 b1)
      | _ -> invalid_arg "long WHERE needs a condition and two longs")
  | Op.Max ->
      let a0, a1, b0, b1 = bin () in
      l2i Op.Where dt (l2i Op.Cmplt dt uops @ [ b0; b1; a0; a1 ])
  | Op.Mulacc -> (
      match uops with
      | [ a0; a1; b0; b1; c0; c1 ] ->
          l2i Op.Add dt (l2i Op.Mul dt [ a0; a1; b0; b1 ] @ [ c0; c1 ])
      | _ -> invalid_arg "long MULACC needs three longs")
  | op ->
      invalid_arg
        (Printf.sprintf "long decomposition of %s unsupported" (Op.name op))

(* TAOCP's Algorithm 4.3.1D could be faster, but it must be parameterised over
   the width of the divisor. *)
and long_division op dt (a0, a1, b0, b1) =
  let zero = const ~dtype:dt (`Int Bigint.zero) in
  let signed = Dtype.equal dt Int32 in
  let negate a0 a1 = pair (l2i Op.Neg uint [ a0; a1 ]) in
  let magnitude w0 w1 =
    let u0 = bitcast w0 uint and u1 = bitcast w1 uint in
    let neg = O.(w1 < zero) in
    let n0, n1 = negate u0 u1 in
    (neg, where neg n0 u0, where neg n1 u1)
  in
  let a_neg, a0, a1, b_neg, b0, b1 =
    if signed then
      let a_neg, a0, a1 = magnitude a0 a1 and b_neg, b0, b1 = magnitude b0 b1 in
      (Some a_neg, a0, a1, Some b_neg, b0, b1)
    else (None, a0, a1, None, b0, b1)
  in
  let z = const ~dtype:uint (`Int Bigint.zero) in
  let q = ref (z, z) and r = ref (z, z) in
  for i = 63 downto 0 do
    let r0, r1 = !r in
    let r0, r1 =
      pair (l2i Op.Shl uint [ r0; r1; const ~dtype:uint (`Int Bigint.one); z ])
    in
    let bit =
      List.hd
        (l2i Op.Shr uint
           [ a0; a1; const ~dtype:uint (`Int (Bigint.of_int i)); z ])
    in
    let r0 = O.(r0 lor (bit land int 1)) in
    let cond = logical_not (List.hd (l2i Op.Cmplt uint [ r0; r1; b0; b1 ])) in
    let d0, d1 = pair (l2i Op.Sub uint [ r0; r1; b0; b1 ]) in
    let set w = O.(w lor shl (cast cond uint) (i mod 32)) in
    (q := match !q with q0, q1 -> if i < 32 then (set q0, q1) else (q0, set q1));
    r := pair (l2i Op.Where uint [ cond; d0; d1; r0; r1 ])
  done;
  (* No remainder is below a divisor of 0, so every quotient bit is set: the
     quotient by 0 is 0. The remainder is already the dividend. *)
  let nonzero = O.(b0 lor b1 <> int 0) in
  let (q0, q1), (r0, r1) =
    ((match !q with q0, q1 -> (where nonzero q0 z, where nonzero q1 z)), !r)
  in
  match (a_neg, b_neg) with
  | Some a_neg, Some b_neg ->
      let as_dt (w0, w1) = pair (l2i Op.Bitcast dt [ w0; w1 ]) in
      let nq0, nq1 = as_dt (negate q0 q1) in
      let nr0, nr1 = as_dt (negate r0 r1) in
      let q0, q1 = as_dt (q0, q1) and r0, r1 = as_dt (r0, r1) in
      if op = Op.Truncmod then [ where a_neg nr0 r0; where a_neg nr1 r1 ]
      else
        let s = O.(a_neg lxor b_neg) in
        [ where s nq0 q0; where s nq1 q1 ]
  | _ -> if op = Op.Truncmod then [ r0; r1 ] else [ q0; q1 ]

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
        ~arg:(Param { p with dtype = l2i_dt p.dtype })
        ~src:(size :: List.tl (src x))
  | _ -> invalid_arg "a long definition needs a parameter argument"

(* The pair of a long is the long bitcast to two words; its words are the pair's
   lanes. *)
let l2i_pair x =
  Upat.op Op.Bitcast ~name:"p" ~src:[ Upat.op Op.Stack ~src:[ x ] ]

let l2i_words uops =
  List.concat_map
    (fun u ->
      if not (is_long (dtype u)) then [ u ]
      else
        let p = bitcast (v Op.Stack ~src:[ u ]) (l2i_dt (dtype u)) in
        [ index p [ int 0 ]; index p [ int 1 ] ])
    uops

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
            Some
              (group
                 (List.mapi
                    (fun w x -> replace st ~src:[ reindex ~mul:2 idx w; x ])
                    (l2i_words [ m "val" ]))));
        rule
          (Upat.v ~op:Op.Set.comparison
             ~perm:[ long "a"; Upat.wild ]
             ~name:"x" ())
          (fun m ->
            let x = m "x" and dt = l2i_dt (dtype (m "a")) in
            Some (List.hd (l2i (op x) dt (l2i_words (src x)))));
        rule
          (Upat.op Op.Cast ~src:[ long "a" ] ~name:"x")
          (fun m ->
            let x = m "x" and a = m "a" in
            let dt = dtype x in
            if is_long dt then None
            else if Dtype.is_float dt && Dtype.bitsize dt < 32 then
              (* A float32 rounded to odd, which the cast rounds once. *)
              Some (cast (narrow a Float32) dt)
            else Some (List.hd (l2i Op.Cast dt (l2i_words [ a ]))));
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
            else Some (v Op.Stack ~src:(l2i Op.Cast (dtype (m "x")) [ a ])));
        (* A cast between long types reinterprets the words; a bare constant
           source commits at the long type. *)
        rule
          (l2i_pair (Upat.v ~op:Op.Set.elementwise ~name:"x" ()))
          (fun m ->
            let x = m "x" in
            let op = if op x = Op.Cast then Op.Bitcast else op x in
            let srcs = src (Uop_weak.commit_weak_consts x (Some (dtype x))) in
            Some (v Op.Stack ~src:(l2i op (dtype (m "p")) (l2i_words srcs))));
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
type floats = { fr : Dtype.t; kept : Ops.t Tbl.t }

let rec f2f ?(sat = true) v fr to_ =
  let is_narrow dt = Dtype.mem dt Dtype.(Float16 :: Bfloat16 :: fp8s) in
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
  let tdt = f2f_dt to_ in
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
    let limit = if sat && no_infinity then O.(top - int 1) else top in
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

(* Emulating [ctx.fr] as a float32. *)
and f2f_load ctx x =
  let storage_idx = f2f_rewrite ctx (nth x 0) in
  let rest = List.tl (src x) in
  let widened idx = f2f (load idx rest) ctx.fr Float32 in
  match max_numel x with
  | 1 -> widened storage_idx
  | n ->
      v Op.Stack ~src:(List.init n (fun i -> widened (reindex storage_idx i)))

and f2f_store st idx value fr =
  let narrowed x = f2f (bitcast x uint) Float32 fr in
  match max_numel value with
  | 1 -> replace st ~src:[ idx; narrowed value ]
  | n ->
      group
        (List.init n (fun i ->
             replace st ~src:[ reindex idx i; narrowed (index value [ int i ]) ]))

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
  let tdt = f2f_dt fr in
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

(* [x], a float32, rounded to the emulated float [fr]: its bits encoded as
   [fr]'s, decoded back. *)
and rounded fr x = f2f (f2f (bitcast x uint) Float32 fr) fr Float32

(* A node's rewrite within a rule, kept for the pass: an address reaches through
   workgroup memory's stores to loads whose addresses are rewritten within it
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
     let storage ctx idx = Dtype.equal (dtype idx) (f2f_dt ctx.fr) in
     let floats = Dtype.floats in
     Pattern_matcher.v (fun () ->
         [
           rule_ctx (Upat.v ~op:Op.Set.defines ~name:"x" ()) (fun ctx m ->
               let x = m "x" in
               match arg x with
               | Param p when emulated ctx x ->
                   Some
                     (replace x ~arg:(Param { p with dtype = f2f_dt ctx.fr }))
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
                 Some (replace x ~src:(idx :: List.tl (src x))));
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
                 Some (f2f (bitcast (m "x") (f2f_dt ctx.fr)) ctx.fr Float32)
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

let emulable = Dtype.(fp8s @ [ Bfloat16; Float16; Int64; Uint64 ])

let computes r =
  let among l dt = Dtype.mem dt l in
  let supported = Renderer.supported_dtypes r in
  List.filter (fun dt -> among supported dt || among emulable dt) Dtype.all

let emulates r =
  let named = Renderer.emulated () in
  let supported = Renderer.supported_dtypes r in
  (* Unsigned 64-bit integers are emulated with signed ones. *)
  fun dt ->
    let dt = if Dtype.equal dt Uint64 then Dtype.Int64 else dt in
    Dtype.mem dt emulable && (Dtype.mem dt named || not (Dtype.mem dt supported))

let do_dtype_decomps r sink =
  let present =
    Nodes.fold
      (fun u acc ->
        let dt = match dtype u with Uint64 -> Dtype.Int64 | dt -> dt in
        if Dtype.mem dt emulable && not (Dtype.mem dt acc) then dt :: acc
        else acc)
      (backward_slice ~calls:Skip sink)
      []
  in
  List.fold_left
    (fun sink fr ->
      let to_ = if Dtype.equal fr Int64 then Dtype.Int32 else Float32 in
      if Setting.value Setting.debug >= 2 then
        Format.eprintf "emulating %a as %a@." Dtype.pp fr Dtype.pp to_;
      if Dtype.is_float fr then
        graph_rewrite ~calls:Skip ~pass:Fixed_point
          ~ctx:{ fr; kept = Tbl.create 64 }
          sink (Before_sources pm_float_decomp)
      else
        graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink
          (Before_sources pm_long_decomp))
    sink
    (List.sort Dtype.compare (List.filter (emulates r) present))

let pm_dtype_decomps =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.op Op.Sink ~name:"sink") (fun r m ->
            Some (do_dtype_decomps r (m "sink")));
      ])
