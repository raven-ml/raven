(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* Constants *)

type value = [ `Bool of bool | `Int of Bigint.t | `Float of float ]
type const = [ value | `Invalid ]

let nan = Int64.float_of_bits 0x7FF8_0000_0000_0000L

let equal_const (c0 : [< const ]) (c1 : [< const ]) =
  match ((c0 :> const), (c1 :> const)) with
  | `Bool b0, `Bool b1 -> Bool.equal b0 b1
  | `Int n0, `Int n1 -> Bigint.equal n0 n1
  | `Float x0, `Float x1 ->
      Int64.equal (Int64.bits_of_float x0) (Int64.bits_of_float x1)
  | `Invalid, `Invalid -> true
  | _ -> false

(* Hashtbl.hash would hash every NaN alike, and -0.0 like 0.0. *)
let hash_const (c : [< const ]) =
  match (c :> const) with
  | `Float x -> Hashtbl.hash (Int64.bits_of_float x)
  | c -> Hashtbl.hash c

(* A positive finite float [x] as [(m, e)], [x = m * 2^e] with [m] its
   significand. *)
let significand x =
  let bits = Int64.bits_of_float x in
  let biased = Int64.to_int (Int64.shift_right_logical bits 52) land 0x7ff in
  let fraction = Int64.logand bits 0xF_FFFF_FFFF_FFFFL in
  if biased = 0 then (fraction, -1074)
  else (Int64.logor fraction 0x10_0000_0000_0000L, biased - 1075)

(* The fewest significant digits that read back as [x], a positive finite float,
   the nearest such to [x], and where their decimal point goes: [x] reads as
   0.[digits] times 10 to the [point]. Burger and Dybvig's free-format algorithm
   ("Printing Floating-Point Numbers Quickly and Accurately", 1996), on
   integers: [r / s] is [x], and [m_plus / s] and [m_minus / s] are the
   distances to the midpoints with its neighbours, which read as [x] iff its
   significand is even. Just above a power of two the float below is twice as
   close. The C library's conversions are not used: they round wrongly on some
   systems. *)
let shortest_digits x =
  let module Z = Bigint in
  let m, e = significand x in
  let inclusive = Int64.equal (Int64.logand m 1L) 0L in
  let power_of_two = Int64.equal m 0x10_0000_0000_0000L && e > -1074 in
  let m = Z.of_int64 m and ten = Z.of_int 10 in
  let two_to n = Z.shift_left Z.one n in
  let r, s, m_plus, m_minus =
    match (e >= 0, power_of_two) with
    | true, false -> (Z.shift_left m (e + 1), Z.of_int 2, two_to e, two_to e)
    | true, true ->
        (Z.shift_left m (e + 2), Z.of_int 4, two_to (e + 1), two_to e)
    | false, false -> (Z.shift_left m 1, two_to (1 - e), Z.one, Z.one)
    | false, true -> (Z.shift_left m 2, two_to (2 - e), Z.of_int 2, Z.one)
  in
  (* [k] estimates the exponent of the first digit, within one: [x < 10^k]. *)
  let k = int_of_float (Float.ceil (Float.log10 x -. 1e-10)) in
  let r, s, m_plus, m_minus =
    if k >= 0 then (r, Z.mul s (Z.pow ten k), m_plus, m_minus)
    else
      let p = Z.pow ten (-k) in
      (Z.mul r p, s, Z.mul m_plus p, Z.mul m_minus p)
  in
  let above a b = if inclusive then Z.geq a b else Z.gt a b in
  let below a b = if inclusive then Z.leq a b else Z.lt a b in
  (* The upper midpoint is below [10^k], and the lower one is not below
     [10^(k-1)]. *)
  let rec fix k s r m_plus m_minus =
    if above (Z.add r m_plus) s then fix (k + 1) (Z.mul s ten) r m_plus m_minus
    else if not (above (Z.mul ten (Z.add r m_plus)) s) then
      fix (k - 1) s (Z.mul ten r) (Z.mul ten m_plus) (Z.mul ten m_minus)
    else (k, s, r, m_plus, m_minus)
  in
  let k, s, r, m_plus, m_minus = fix k s r m_plus m_minus in
  let digits = Buffer.create 17 in
  let add d = Buffer.add_char digits (Char.chr (Char.code '0' + d)) in
  (* Each digit, until one leaves [x] the nearest float: the last is rounded to
     the nearer of its two candidates, ties to an even digit. *)
  let rec generate r m_plus m_minus =
    let r = Z.mul ten r
    and m_plus = Z.mul ten m_plus
    and m_minus = Z.mul ten m_minus in
    let d = Z.to_int (Z.div r s) in
    let r = Z.sub r (Z.mul (Z.of_int d) s) in
    match (below r m_minus, above (Z.add r m_plus) s) with
    | false, false ->
        add d;
        generate r m_plus m_minus
    | true, false -> add d
    | false, true -> add (d + 1)
    | true, true ->
        let c = Z.compare (Z.shift_left r 1) s in
        add (if c < 0 || (c = 0 && d land 1 = 0) then d else d + 1)
  in
  generate r m_plus m_minus;
  (Buffer.contents digits, k)

let float_repr x =
  if Float.is_nan x then "nan"
  else if not (Float.is_finite x) then
    if Float.sign_bit x then "-inf" else "inf"
  else
    let sign = if Float.sign_bit x then "-" else "" in
    if Float.is_integer x && Float.abs x < 1e16 then
      sign ^ Bigint.to_string (Bigint.of_float (Float.abs x)) ^ ".0"
    else
      let digits, point = shortest_digits (Float.abs x) in
      let n = String.length digits in
      if point > 16 || point < -3 then
        let exponent = point - 1 and rest = String.sub digits 1 (n - 1) in
        strf "%s%c%s%se%+03d" sign digits.[0]
          (if rest = "" then "" else ".")
          rest exponent
      else if point <= 0 then
        strf "%s0.%s%s" sign (String.make (-point) '0') digits
      else
        strf "%s%s.%s" sign
          (String.sub digits 0 point)
          (String.sub digits point (n - point))

let pp_const ppf (c : [< const ]) =
  match c with
  | `Bool b -> Format.pp_print_string ppf (if b then "True" else "False")
  | `Int n -> Bigint.pp_print ppf n
  | `Float x -> Format.pp_print_string ppf (float_repr x)
  | `Invalid -> Format.pp_print_string ppf "Invalid"

(* Address spaces *)

type addr_space = Global | Local | Reg | Alu

let addr_space_name = function
  | Global -> "GLOBAL"
  | Local -> "LOCAL"
  | Reg -> "REG"
  | Alu -> "ALU"

let pp_addr_space ppf space =
  Format.fprintf ppf "AddrSpace.%s" (addr_space_name space)

let addr_space_of_string s =
  match
    List.find_opt
      (fun space -> addr_space_name space = s)
      [ Global; Local; Reg; Alu ]
  with
  | Some space -> Ok space
  | None -> Error (strf "%S is not an address space" s)

(* Data types *)

type t =
  | Void
  | Weak_int
  | Bool
  | Int8
  | Uint8
  | Int16
  | Uint16
  | Int32
  | Uint32
  | Int64
  | Uint64
  | Weak_float
  | Fp8e4m3
  | Fp8e5m2
  | Fp8e4m3fnuz
  | Fp8e5m2fnuz
  | Float16
  | Bfloat16
  | Float32
  | Float64

type info = { priority : int; bitsize : int; name : string; fmt : char option }

let info = function
  | Void -> { priority = -1; bitsize = 0; name = "void"; fmt = None }
  | Weak_int -> { priority = 0; bitsize = 800; name = "weakint"; fmt = None }
  | Bool -> { priority = 0; bitsize = 1; name = "bool"; fmt = Some '?' }
  | Int8 -> { priority = 1; bitsize = 8; name = "i8"; fmt = Some 'b' }
  | Uint8 ->
      { priority = 2; bitsize = 8; name = "u8"; fmt = Some 'B' }
  | Int16 -> { priority = 3; bitsize = 16; name = "i16"; fmt = Some 'h' }
  | Uint16 ->
      { priority = 4; bitsize = 16; name = "u16"; fmt = Some 'H' }
  | Int32 -> { priority = 5; bitsize = 32; name = "i32"; fmt = Some 'i' }
  | Uint32 ->
      { priority = 6; bitsize = 32; name = "u32"; fmt = Some 'I' }
  | Int64 -> { priority = 7; bitsize = 64; name = "i64"; fmt = Some 'q' }
  | Uint64 ->
      { priority = 8; bitsize = 64; name = "u64"; fmt = Some 'Q' }
  | Weak_float ->
      { priority = 9; bitsize = 800; name = "weakfloat"; fmt = None }
  | Fp8e4m3 -> { priority = 10; bitsize = 8; name = "fp8e4m3"; fmt = None }
  | Fp8e5m2 -> { priority = 11; bitsize = 8; name = "fp8e5m2"; fmt = None }
  | Fp8e4m3fnuz ->
      { priority = 10; bitsize = 8; name = "fp8e4m3fnuz"; fmt = None }
  | Fp8e5m2fnuz ->
      { priority = 11; bitsize = 8; name = "fp8e5m2fnuz"; fmt = None }
  | Float16 -> { priority = 12; bitsize = 16; name = "f16"; fmt = Some 'e' }
  | Bfloat16 -> { priority = 13; bitsize = 16; name = "bf16"; fmt = None }
  | Float32 -> { priority = 14; bitsize = 32; name = "f32"; fmt = Some 'f' }
  | Float64 -> { priority = 15; bitsize = 64; name = "f64"; fmt = Some 'd' }

let priority dt = (info dt).priority
let bitsize dt = (info dt).bitsize
let itemsize dt = (bitsize dt + 7) / 8
let name dt = (info dt).name
let fmt dt = (info dt).fmt
let equal (d0 : t) d1 = d0 = d1

let compare d0 d1 =
  let i0 = info d0 and i1 = info d1 in
  match Int.compare i0.priority i1.priority with
  | 0 -> (
      match Int.compare i0.bitsize i1.bitsize with
      | 0 -> String.compare i0.name i1.name
      | c -> c)
  | c -> c

let hash (dt : t) = Hashtbl.hash dt

(* The names of each data type: its own, then the older ones it is still read
   by. *)
let names =
  [
    (Void, [ "void" ]);
    (Weak_int, [ "weakint" ]);
    (Bool, [ "bool" ]);
    (Int8, [ "i8"; "int8"; "char" ]);
    (Uint8, [ "u8"; "uint8"; "uchar" ]);
    (Int16, [ "i16"; "int16"; "short" ]);
    (Uint16, [ "u16"; "uint16"; "ushort" ]);
    (Int32, [ "i32"; "int32"; "int" ]);
    (Uint32, [ "u32"; "uint32"; "uint" ]);
    (Int64, [ "i64"; "int64"; "long" ]);
    (Uint64, [ "u64"; "uint64"; "ulong" ]);
    (Weak_float, [ "weakfloat" ]);
    (Fp8e4m3, [ "fp8e4m3" ]);
    (Fp8e5m2, [ "fp8e5m2" ]);
    (Fp8e4m3fnuz, [ "fp8e4m3fnuz" ]);
    (Fp8e5m2fnuz, [ "fp8e5m2fnuz" ]);
    (Float16, [ "f16"; "float16"; "half" ]);
    (Bfloat16, [ "bf16"; "bfloat16" ]);
    (Float32, [ "f32"; "float32"; "float" ]);
    (Float64, [ "f64"; "float64"; "double" ]);
  ]

let pp ppf dt = Format.fprintf ppf "dtypes.%s" (name dt)

(* Predicates and groups *)

let fp8_ocp = [ Fp8e4m3; Fp8e5m2 ]
let fp8_fnuz = [ Fp8e4m3fnuz; Fp8e5m2fnuz ]
let fp8s = fp8_ocp @ fp8_fnuz
let floats = fp8s @ [ Float16; Bfloat16; Float32; Float64 ]
let uints = [ Uint8; Uint16; Uint32; Uint64 ]
let sints = [ Int8; Int16; Int32; Int64 ]
let ints = uints @ sints
let weaks = [ Weak_int; Weak_float ]
let all = floats @ ints @ [ Bool ]

(* [List.mem] would compare through the runtime's generic structural equality,
   a C call per element; data types compare as integers. *)
let rec mem dt = function [] -> false | d :: l -> equal dt d || mem dt l

let is_float = function
  | Weak_float | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz | Float16
  | Bfloat16 | Float32 | Float64 ->
      true
  | _ -> false

let is_int = function
  | Weak_int | Int8 | Uint8 | Int16 | Uint16 | Int32 | Uint32 | Int64 | Uint64
    ->
      true
  | _ -> false

let is_unsigned = function
  | Uint8 | Uint16 | Uint32 | Uint64 -> true
  | _ -> false

let is_bool dt = dt = Bool

let finfo dt =
  match dt with
  | Float16 -> (5, 10)
  | Bfloat16 -> (8, 7)
  | Float32 -> (8, 23)
  | Float64 -> (11, 52)
  | Fp8e4m3 | Fp8e4m3fnuz -> (4, 3)
  | Fp8e5m2 | Fp8e5m2fnuz -> (5, 2)
  | _ -> invalid_arg (Format.asprintf "%a is not a float of known width" pp dt)

(* Conversions *)

(* A value as an integer. A float has none: rounding it is the caller's. *)
let integer : value -> Bigint.t = function
  | `Bool b -> Bigint.of_int (Bool.to_int b)
  | `Int n -> n
  | `Float x ->
      invalid_arg (strf "%s is a float, not an integer" (float_repr x))

(* Arithmetic on values *)

module Value = struct
  type t = value

  let of_int n = `Int (Bigint.of_int n)

  let to_float : t -> float = function
    | `Bool b -> if b then 1. else 0.
    | `Int n -> Bigint.to_float n
    | `Float x -> x

  let to_z : t -> Bigint.t = function
    | `Float x when not (Float.is_finite x) ->
        invalid_arg (strf "%s has no integer value" (float_repr x))
    | `Float x -> Bigint.of_float x
    | v -> integer v

  let to_int v =
    let n = to_z v in
    if Bigint.fits_int n then Bigint.to_int n
    else invalid_arg (strf "%s does not fit an int" (Bigint.to_string n))

  let to_bool : t -> bool = function
    | `Bool b -> b
    | `Int n -> not (Bigint.equal n Bigint.zero)
    | `Float x -> x <> 0.

  (* A value as a number: a [`Bool] counts as [0] or [1]. *)
  let number : t -> [ `Int of Bigint.t | `Float of float ] = function
    | `Bool b -> `Int (Bigint.of_int (Bool.to_int b))
    | (`Int _ | `Float _) as v -> v

  (* The order of the integer [n] and the float [x], exactly, or [None] if [x]
     is NaN. *)
  let compare_int_float n x =
    if Float.is_nan x then None
    else if not (Float.is_finite x) then Some (if x > 0. then -1 else 1)
    else
      let floor = Float.floor x in
      match Bigint.compare n (Bigint.of_float floor) with
      | 0 -> Some (if x > floor then -1 else 0)
      | c -> Some c

  (* The order of two values, or [None] if either is NaN. *)
  let order v0 v1 =
    match (number v0, number v1) with
    | `Int n0, `Int n1 -> Some (Bigint.compare n0 n1)
    | `Int n, `Float x -> compare_int_float n x
    | `Float x, `Int n -> Option.map Int.neg (compare_int_float n x)
    | `Float x0, `Float x1 ->
        if Float.is_nan x0 || Float.is_nan x1 then None
        else Some (Float.compare x0 x1)

  let compare v0 v1 =
    match order v0 v1 with
    | Some c -> c
    | None -> (
        let is_nan = function `Float x -> Float.is_nan x | _ -> false in
        match (is_nan v0, is_nan v1) with
        | true, true -> 0
        | true, false -> -1
        | false, _ -> 1)

  let arith int_op float_op v0 v1 =
    match (number v0, number v1) with
    | `Int n0, `Int n1 -> `Int (int_op n0 n1)
    | v0, v1 -> `Float (float_op (to_float (v0 :> t)) (to_float (v1 :> t)))

  (* A finite float [x] as [(m, e)], [x = m * 2^e] with [m] an integer. *)
  let exact x =
    let f, e = Float.frexp x in
    (Bigint.of_float (Float.ldexp f 53), e - 53)

  (* [m * 2^e] rounded once to a double, for a value that a double holds exactly
     or that is normal. [m] is rounded to odd at 64 bits first, which keeps its
     rounding to 53 bits the one rounding. *)
  let scaled m e =
    let a = Bigint.abs m in
    let s = Bigint.numbits a - 64 in
    let x =
      if s <= 0 then Float.ldexp (Bigint.to_float a) e
      else
        let t = Bigint.shift_right a s in
        let t =
          if Bigint.equal (Bigint.shift_left t s) a then t
          else Bigint.logor t Bigint.one
        in
        Float.ldexp (Bigint.to_float t) (e + s)
    in
    if Bigint.sign m < 0 then -.x else x

  (* Floats divide as real numbers: the floor [q] of the exact quotient and the
     remainder [x - q * y] are computed exactly, on significands brought to a
     common exponent, and each rounds once. A remainder below the least normal
     is a multiple of the least subnormal, so a double holds it. By an infinite
     [y] a finite [x] has the limits: [q] is 0, or -1 where the signs differ. A
     zero quotient has the sign of [x /. y], and a zero remainder [y]'s. *)
  let float_divmod x y =
    if y = 0. then raise Division_by_zero;
    if Float.is_nan x || Float.is_nan y then (x +. y, x +. y)
    else if not (Float.is_finite x) then (nan, nan)
    else if not (Float.is_finite y) then
      if x = 0. || Bool.equal (Float.sign_bit x) (Float.sign_bit y) then
        (Float.copy_sign 0. (x /. y), if x = 0. then Float.copy_sign 0. y else x)
      else (-1., y)
    else
      let (mx, ex), (my, ey) = (exact x, exact y) in
      let e = Int.min ex ey in
      let a = Bigint.shift_left mx (ex - e)
      and b = Bigint.shift_left my (ey - e) in
      let q = Bigint.fdiv a b in
      let r = Bigint.sub a (Bigint.mul q b) in
      let zero n = Bigint.equal n Bigint.zero in
      ( (if zero q then Float.copy_sign 0. (x /. y) else Bigint.to_float q),
        if zero r then Float.copy_sign 0. y else scaled r e )

  let ( = ) v0 v1 = match order v0 v1 with Some 0 -> true | _ -> false
  let ( <> ) v0 v1 = not (v0 = v1)
  let ( < ) v0 v1 = match order v0 v1 with Some c -> c < 0 | None -> false
  let ( <= ) v0 v1 = match order v0 v1 with Some c -> c <= 0 | None -> false
  let ( > ) v0 v1 = v1 < v0
  let ( >= ) v0 v1 = v1 <= v0
  let min v0 v1 = if v1 < v0 then v1 else v0
  let max v0 v1 = if v1 > v0 then v1 else v0

  let ( ~- ) v =
    match number v with
    | `Int n -> `Int (Bigint.neg n)
    | `Float x -> `Float (-.x)

  let ( + ) = arith Bigint.add ( +. )
  let ( - ) = arith Bigint.sub ( -. )
  let ( * ) = arith Bigint.mul ( *. )
  let ( // ) = arith Bigint.fdiv (fun x y -> fst (float_divmod x y))

  let ( % ) =
    arith
      (fun n0 n1 -> Bigint.sub n0 (Bigint.mul n1 (Bigint.fdiv n0 n1)))
      (fun x y -> snd (float_divmod x y))
end

let int_min dt =
  if is_unsigned dt then Bigint.zero
  else Bigint.neg (Bigint.shift_left Bigint.one (bitsize dt - 1))

let int_max dt =
  Bigint.add
    (Bigint.pred (Bigint.shift_left Bigint.one (bitsize dt)))
    (int_min dt)

(* Narrow floats *)

(* What follows a format's greatest finite value: an infinity then NaNs, NaNs
   only, or nothing, the one NaN taking negative zero's code. *)
type specials = Ieee | Nan_only | Fnuz

(* A float format narrower than float32: [bits] wide with [mant] explicit
   mantissa bits and exponent bias [bias]. [top] is the magnitude code of its
   greatest finite value and [nan] the code of its positive NaN. *)
type float_format = {
  bits : int;
  mant : int;
  bias : int;
  top : int;
  nan : int;
  specials : specials;
}

let float_format dt =
  let f bits mant bias top nan specials =
    { bits; mant; bias; top; nan; specials }
  in
  match dt with
  | Float16 -> f 16 10 15 0x7BFF 0x7E00 Ieee
  | Bfloat16 -> f 16 7 127 0x7F7F 0x7FC0 Ieee
  | Fp8e4m3 -> f 8 3 7 0x7E 0x7F Nan_only
  | Fp8e5m2 -> f 8 2 15 0x7B 0x7E Ieee
  | Fp8e4m3fnuz -> f 8 3 8 0x7F 0x80 Fnuz
  | Fp8e5m2fnuz -> f 8 2 16 0x7F 0x80 Fnuz
  | dt -> invalid_arg (Format.asprintf "%a is not a narrow float" pp dt)

(* A NaN's bits: the double NaN of sign [negative] whose leading [mant] mantissa
   bits, quiet bit first, are [payload], and back. The bits move by hand, since
   the hardware's conversions between floats and doubles set the quiet bit of a
   signalling NaN. *)
let nan_of_payload ~mant ~negative payload =
  let bits =
    Int64.(
      logor 0x7FF0_0000_0000_0000L (shift_left (of_int payload) (52 - mant)))
  in
  Int64.float_of_bits
    (if negative then Int64.logor Int64.min_int bits else bits)

(* A payload whose leading bits are all zero is the quiet NaN's. *)
let nan_payload ~mant x =
  let p =
    Int64.(
      to_int
        (shift_right_logical
           (logand (bits_of_float x) 0xF_FFFF_FFFF_FFFFL)
           (52 - mant)))
  in
  if p = 0 then 1 lsl (mant - 1) else p

let decode_format f code =
  let negative = code lsr (f.bits - 1) = 1 in
  let sign = if negative then -1. else 1. in
  let q = code land ((1 lsl (f.bits - 1)) - 1) in
  if f.specials = Fnuz && code = f.nan then nan
  else if f.specials = Ieee && q = f.top + 1 then
    Float.copy_sign Float.infinity sign
  else if f.specials = Ieee && q > f.top then
    nan_of_payload ~mant:f.mant ~negative (q land ((1 lsl f.mant) - 1))
  else if q > f.top then Float.copy_sign nan sign
  else
    let exp = q lsr f.mant and m = q land ((1 lsl f.mant) - 1) in
    let v =
      if exp = 0 then Float.ldexp (Float.of_int m) (1 - f.bias - f.mant)
      else
        Float.ldexp (Float.of_int (m lor (1 lsl f.mant))) (exp - f.bias - f.mant)
    in
    Float.copy_sign v sign

(* [x] rounded to nearest, ties to even, to [mant] mantissa bits, subnormal
   below 2^[emin], with no upper exponent bound. The scaling by a power of two,
   the floor and the difference are exact. *)
let nearest ~mant ~emin x =
  if x = 0. || not (Float.is_finite x) then x
  else
    let _, e = Float.frexp x in
    let q = Int.max (e - 1) emin - mant in
    let s = Float.ldexp x (-q) in
    let fl = Float.floor s in
    let d = s -. fl in
    let r =
      if d > 0.5 || (d = 0.5 && Float.rem fl 2. <> 0.) then fl +. 1. else fl
    in
    Float.copy_sign (Float.ldexp r q) x

(* Past the greatest finite value, a rounded value or an infinity is the
   infinity of a format that has one, and saturates to the greatest finite
   value in Fp8e4m3, which has none. An fnuz format saturates a finite value
   and makes an infinity its NaN. A NaN of a format with infinities keeps its
   sign and the leading bits of its payload, so that a bitcast through the
   format keeps every word; Fp8e4m3's is its NaN of its sign, and an fnuz
   format's its one NaN. *)
let encode_format f x =
  let sign = if Float.sign_bit x then 1 lsl (f.bits - 1) else 0 in
  if Float.is_nan x && f.specials = Ieee then
    sign lor (f.top + 1) lor nan_payload ~mant:f.mant x
  else if Float.is_nan x || (f.specials = Fnuz && not (Float.is_finite x)) then
    if f.specials = Fnuz then f.nan else sign lor f.nan
  else
    let emin = 1 - f.bias in
    let a = Float.abs (nearest ~mant:f.mant ~emin x) in
    let q =
      if a > decode_format f f.top then
        if f.specials = Ieee then f.top + 1 else f.top
      else if a = 0. then 0
      else
        (* Subnormals share the least normal exponent, whose field is 1: the
           field and the mantissa's leading bit add up alike for both. *)
        let _, e = Float.frexp a in
        let exp = Int.max (e - 1) emin in
        ((exp + f.bias - 1) lsl f.mant)
        + Float.to_int (Float.ldexp a (f.mant - exp))
    in
    if f.specials = Fnuz && q = 0 then 0 else sign lor q

let decode dt code = decode_format (float_format dt) code
let encode dt x = encode_format (float_format dt) x
let round dt x = decode dt (encode dt x)

(* Casts *)

let storage_fmt dt =
  match dt with
  | Bfloat16 -> Some 'H'
  | Bool | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz -> Some 'B'
  | dt -> fmt dt

(* An integer as a double rounded to odd: towards zero, with the last bit set if
   bits were dropped. A float of fewer bits rounded to nearest from it is the
   integer rounded to nearest once. An integer past every double is the greatest
   double, which every narrower float overflows as it would. *)
let float_of_integer z =
  let a = Bigint.abs z in
  let shift = Bigint.numbits a - 53 in
  if shift <= 0 then Bigint.to_float z
  else
    let q = Bigint.shift_right a shift in
    let q =
      if Bigint.equal (Bigint.shift_left q shift) a then q
      else Bigint.logor q Bigint.one
    in
    let x = Float.ldexp (Bigint.to_float q) shift in
    let x = if Float.is_finite x then x else Float.max_float in
    if Bigint.sign z < 0 then -.x else x

(* [v] as a float to round to [dt]: an integer reaches a float narrower than a
   double once, so exactly or rounded to odd. *)
let float_value dt (v : value) =
  match (dt, v) with
  | (Float64 | Weak_float), _ -> Value.to_float v
  | _, `Int z -> float_of_integer z
  | _ -> Value.to_float v

let to_storage_scalar dt (v : value) : value =
  match dt with
  | Float16 -> `Float (round Float16 (float_value dt v))
  | Bfloat16 | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz ->
      `Int (Bigint.of_int (encode dt (float_value dt v)))
  | _ -> v

let from_storage_scalar dt (s : value) : value =
  match dt with
  | Bfloat16 | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz -> (
      match s with
      | `Int n ->
          `Float (decode dt (Bigint.to_int (Bigint.extract n 0 (bitsize dt))))
      | `Bool _ | `Float _ ->
          invalid_arg
            (Format.asprintf "%a is not a storage of %a" pp_const s pp dt))
  | Bool -> `Bool (Value.to_bool s)
  | _ -> s

(* A float32's bits and back, a NaN's moved by hand to keep a signalling one. *)
let float32_bits x =
  if Float.is_nan x then
    (if Float.sign_bit x then 0x8000_0000 else 0)
    lor 0x7F80_0000 lor nan_payload ~mant:23 x
  else Int32.to_int (Int32.bits_of_float x) land 0xFFFF_FFFF

let float32_of_bits b =
  if b land 0x7F80_0000 = 0x7F80_0000 && b land 0x7F_FFFF <> 0 then
    nan_of_payload ~mant:23 ~negative:(b lsr 31 = 1) (b land 0x7F_FFFF)
  else Int32.float_of_bits (Int32.of_int b)

(* A conversion to [dt]'s precision. It quiets a signalling NaN and keeps its
   sign and payload, as IEEE conversions do; a float32 NaN's bits move by hand,
   since RISC-V converts every NaN to its canonical one, positive and of no
   payload. The weak float and the doubles keep every other value. *)
let truncate_float dt x =
  let x =
    if Float.is_nan x then
      Int64.(float_of_bits (logor (bits_of_float x) 0x0008_0000_0000_0000L))
    else x
  in
  match dt with
  | Float16 | Bfloat16 | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz ->
      round dt x
  | Float32 when Float.is_nan x -> float32_of_bits (float32_bits x)
  | Float32 -> Int32.float_of_bits (Int32.bits_of_float x)
  | _ -> x

let truncate dt (v : value) : value =
  match dt with
  | Void -> invalid_arg "void has no value"
  | Weak_int | Weak_float -> v
  | Bool -> `Bool (Value.to_bool v)
  | dt when is_float dt -> `Float (truncate_float dt (float_value dt v))
  | dt when is_unsigned dt -> `Int (Bigint.extract (integer v) 0 (bitsize dt))
  | dt -> `Int (Bigint.signed_extract (integer v) 0 (bitsize dt))

(* The integer data type whose storage stores [dt]'s. *)
let storage_int dt =
  match dt with
  | Bfloat16 -> Uint16
  | Bool | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz -> Uint8
  | dt -> dt

(* The bits that store [s], a value of [dt]'s storage format. *)
let pack dt (s : value) =
  match dt with
  | Float16 -> Bigint.of_int (encode Float16 (Value.to_float s))
  | Float32 -> Bigint.of_int (float32_bits (Value.to_float s))
  | Float64 ->
      Bigint.extract
        (Bigint.of_int64 (Int64.bits_of_float (Value.to_float s)))
        0 64
  | Void | Weak_int | Weak_float ->
      invalid_arg (Format.asprintf "%a has no storage" pp dt)
  | dt ->
      let dt = storage_int dt and n = integer s in
      if Bigint.lt n (int_min dt) || Bigint.gt n (int_max dt) then
        invalid_arg
          (Format.asprintf "%a is out of the range of %a" Bigint.pp_print n pp
             dt);
      Bigint.extract n 0 (bitsize dt)

(* The value of [dt]'s storage format that [bits] store. *)
let unpack dt bits : value =
  match dt with
  | Float16 -> `Float (decode Float16 (Bigint.to_int bits))
  | Float32 -> `Float (float32_of_bits (Bigint.to_int bits))
  | Float64 ->
      `Float
        (Int64.float_of_bits
           (Bigint.to_int64 (Bigint.signed_extract bits 0 64)))
  | dt ->
      let dt = storage_int dt in
      `Int
        (if is_unsigned dt then bits
         else Bigint.signed_extract bits 0 (bitsize dt))

let bitcast d0 d1 v =
  if itemsize d0 <> itemsize d1 then
    invalid_arg (Format.asprintf "%a and %a differ in size" pp d0 pp d1);
  from_storage_scalar d1 (unpack d1 (pack d0 (to_storage_scalar d0 v)))

(* Bounds and constants *)

let float_max dt =
  match dt with
  | Fp8e4m3 | Fp8e4m3fnuz | Fp8e5m2fnuz -> decode dt (float_format dt).top
  | _ -> Float.infinity

let min dt : value =
  if is_int dt then `Int (int_min dt)
  else if is_float dt then `Float (-.float_max dt)
  else `Bool false

let max dt : value =
  if is_int dt then `Int (int_max dt)
  else if is_float dt then `Float (float_max dt)
  else `Bool true

(* A NaN constant is the NaN [dt] stores for it, a signalling one included: a
   bitcast of the constant reveals its bits, which a conversion would quiet. *)
let const dt (c : [< const ]) : const =
  match c with
  | `Invalid -> `Invalid
  | `Float x when Float.is_nan x && is_float dt -> (
      match dt with
      | Float32 -> `Float (float32_of_bits (float32_bits x))
      | Float64 | Weak_float -> `Float x
      | dt -> `Float (round dt x))
  | #value as v ->
      if is_float dt then `Float (truncate_float dt (float_value dt v))
      else if is_bool dt then `Bool (Value.to_bool v)
      else if mem dt ints then (
        match v with
        | `Float x when Float.is_nan x -> `Int Bigint.zero
        | `Float x when not (Float.is_finite x) ->
            ((if x > 0. then max dt else min dt) :> const)
        | v -> (truncate dt (`Int (Value.to_z v)) :> const))
      else `Int (Value.to_z v)

let is_pos_zero dt (c : [< const ]) =
  match (c :> const) with
  | `Invalid -> false
  | #value as v -> (
      Value.(v = `Int Bigint.zero)
      && match const dt v with `Float x -> not (Float.sign_bit x) | _ -> true)

(* Names and defaults *)

(* Each name's data type, looked up by hashing: a graph read back names a data
   type at each of its nodes. *)
let by_name =
  let t = Hashtbl.create 64 in
  List.iter
    (fun (dt, ns) ->
      List.iter (fun n -> if not (Hashtbl.mem t n) then Hashtbl.add t n dt) ns)
    names;
  t

let of_name s = Hashtbl.find_opt by_name s

(* The data type a setting names, of the kind [is_kind] accepts. *)
let setting_dtype setting ~kind is_kind =
  let value = Setting.value setting in
  match of_name (String.lowercase_ascii value) with
  | Some dt when is_kind dt -> dt
  | _ -> invalid_arg (strf "%s=%s is not %s" (Setting.key setting) value kind)

let default_float () =
  setting_dtype Setting.default_float ~kind:"a float of known width" (fun dt ->
      mem dt floats)

let default_int () =
  setting_dtype Setting.default_int ~kind:"an integer of known width" (fun dt ->
      mem dt ints)

let of_string s =
  match String.lowercase_ascii s with
  | "default_float" -> Ok (default_float ())
  | "default_int" -> Ok (default_int ())
  | name -> (
      match of_name name with
      | Some dt -> Ok dt
      | None -> Error (strf "%S is not a data type" s))

let strong dt =
  match dt with
  | Weak_int -> default_int ()
  | Weak_float -> default_float ()
  | dt -> dt

let commit_int ?default_int:first lo hi =
  if
    Bigint.equal lo hi
    && (Bigint.lt lo (int_min Int64) || Bigint.gt lo (int_max Uint64))
  then invalid_arg (strf "%s does not fit any integer" (Bigint.to_string lo));
  let first = match first with Some dt -> dt | None -> default_int () in
  if not (mem first ints) then
    invalid_arg (Format.asprintf "%a is not an integer of known width" pp first);
  let holds dt = Bigint.leq (int_min dt) lo && Bigint.leq hi (int_max dt) in
  Option.value
    (List.find_opt holds [ first; Int32; Int64; Uint64 ])
    ~default:Int64

let weak dt =
  if is_float dt then Weak_float else if is_int dt then Weak_int else dt

(* Literals *)

let of_const (c : [< const ]) =
  match c with
  | `Bool _ | `Invalid -> Bool
  | `Int _ -> Weak_int
  | `Float _ -> Weak_float

let of_consts (cs : [< const ] list) =
  let greatest d0 d1 = if compare d1 d0 > 0 then d1 else d0 in
  match List.map of_const cs with
  | [] -> strong Weak_float
  | dt :: dts -> (
      match List.fold_left greatest dt dts with
      | Weak_int ->
          let integral (c : [< const ]) =
            match c with
            | (`Int _ | `Bool _) as v -> Some (integer v)
            | `Float _ | `Invalid -> None
          in
          let ns = List.filter_map integral cs in
          let lo = List.fold_left Bigint.min (List.hd ns) ns in
          let hi = List.fold_left Bigint.max (List.hd ns) ns in
          commit_int lo hi
      | dt -> strong dt)

(* Promotion *)

let promo_lattice = function
  | Bool -> [ Weak_int ]
  | Weak_int -> [ Int8; Uint8 ]
  | Int8 -> [ Int16 ]
  | Int16 -> [ Int32 ]
  | Int32 -> [ Int64 ]
  | Int64 -> [ Weak_float ]
  | Uint8 -> [ Int16; Uint16 ]
  | Uint16 -> [ Int32; Uint32 ]
  | Uint32 -> [ Int64; Uint64 ]
  | Uint64 -> [ Weak_float ]
  | Weak_float -> fp8s
  | Fp8e4m3 | Fp8e5m2 | Fp8e4m3fnuz | Fp8e5m2fnuz -> [ Float16; Bfloat16 ]
  | Float16 | Bfloat16 -> [ Float32 ]
  | Float32 -> [ Float64 ]
  | Float64 | Void -> []

(* Data types by their order of declaration, from 0. *)
let index = function
  | Void -> 0
  | Weak_int -> 1
  | Bool -> 2
  | Int8 -> 3
  | Uint8 -> 4
  | Int16 -> 5
  | Uint16 -> 6
  | Int32 -> 7
  | Uint32 -> 8
  | Int64 -> 9
  | Uint64 -> 10
  | Weak_float -> 11
  | Fp8e4m3 -> 12
  | Fp8e5m2 -> 13
  | Fp8e4m3fnuz -> 14
  | Fp8e5m2fnuz -> 15
  | Float16 -> 16
  | Bfloat16 -> 17
  | Float32 -> 18
  | Float64 -> 19

let count = 20

(* Each data type's sorted list of the data types it promotes to, itself
   included, by {!index}; [Void]'s is empty. *)
let recursive_parents =
  let rec parents dt = dt :: List.concat_map parents (promo_lattice dt) in
  let table = Array.make count [] in
  List.iter
    (fun dt -> table.(index dt) <- List.sort_uniq compare (parents dt))
    (weaks @ all);
  table

let parents dt =
  if dt = Void then invalid_arg "void does not promote"
  else recursive_parents.(index dt)

let rec common p = function
  | [] -> true
  | dt :: dts -> List.memq p (parents dt) && common p dts

(* [parents dt] is sorted, and the top of the lattice is common. *)
let rec first_common dts = function
  | [] -> raise Not_found
  | p :: ps -> if common p dts then p else first_common dts ps

let least_upper_of dt dts = first_common dts (parents dt)

(* The least upper bound of each pair of data types other than [Void], at
   [index a * count + index b]. Most promotions are of two operands. *)
let pairs =
  let table = Array.make (count * count) Void in
  List.iter
    (fun a ->
      List.iter
        (fun b -> table.((index a * count) + index b) <- least_upper_of a [ b ])
        (weaks @ all))
    (weaks @ all);
  table

let least_upper = function
  | [] -> invalid_arg "no data type to promote"
  | [ a; b ] when a <> Void && b <> Void -> pairs.((index a * count) + index b)
  | dt :: dts -> least_upper_of dt dts

let least_upper_float dt =
  if dt = Weak_int then Weak_float
  else if is_float dt then dt
  else least_upper [ dt; default_float () ]

let can_lossless_cast d0 d1 =
  if d0 = d1 || d0 = Bool then true
  else if is_int d1 then
    is_int d0
    && Value.( <= ) (min d1) (min d0)
    && Value.( <= ) (max d0) (max d1)
  else if not (mem d1 floats) then false
  else
    let e1, m1 = finfo d1 in
    if is_int d0 then bitsize d0 - Bool.to_int (mem d0 sints) <= m1 + 1
    else if not (mem d0 floats) then false
    else
      let e0, m0 = finfo d0 in
      e0 <= e1 && m0 <= m1 && (e0, m0) <> (e1, m1)

