(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type notation = Plain | Exponent | Si | Percent
type precision = Decimals of int | Significant of int

type t = {
  notation : notation;
  precision : precision;
  trim : bool;
  group : bool;
}

let v ?(trim = false) ?(group = false) notation precision =
  (match precision with
  | Decimals d when d < 0 -> invalid_arg "Number.v: negative decimals"
  | Significant s when s < 1 ->
      invalid_arg "Number.v: fewer than 1 significant digit"
  | Decimals _ | Significant _ -> ());
  { notation; precision; trim; group }

(* Writing decimals *)

let superscript_digits = [| "⁰"; "¹"; "²"; "³"; "⁴"; "⁵"; "⁶"; "⁷"; "⁸"; "⁹" |]

let superscript n =
  String.fold_left
    (fun s c -> s ^ superscript_digits.(Char.code c - 48))
    (if n < 0 then "\u{207B}" else "")
    (string_of_int (Int.abs n))

(* [grouped locale s] is the integer digits [s] separated into the groups of
   [locale]. *)
let grouped locale s =
  let rec split n sizes parts =
    match sizes with
    | size :: rest when size < n ->
        let rest = if rest = [] then sizes else rest in
        split (n - size) rest (String.sub s (n - size) size :: parts)
    | _ -> String.sub s 0 n :: parts
  in
  String.concat (Locale.group locale)
    (split (String.length s) (Locale.grouping locale) [])

(* [positional locale f (d, n)] writes [d], a multiple of [10^-n], in positional
   digits with [n] decimals, or as many as it needs if [f] trims. *)
let positional locale f ((d : Decimal.t), n) =
  let n = if f.trim then Int.max 0 (-d.exp) else n in
  let digits = d.digits ^ String.make (d.exp + n) '0' in
  let zeros = String.make (Int.max 0 (n + 1 - String.length digits)) '0' in
  let digits = zeros ^ digits in
  let point = String.length digits - n in
  let int = String.sub digits 0 point in
  let int = if f.group then grouped locale int else int in
  let int = if d.neg then Locale.minus locale ^ int else int in
  if n = 0 then int else int ^ Locale.decimal locale ^ String.sub digits point n

(* [round_after n d] is the nonzero [d] rounded to its first digit and the [n]
   next ones. *)
let round_after n (d : Decimal.t) =
  let n = Int.min n (String.length d.digits) in
  Decimal.round Nearest (Decimal.mag d - n) d

(* [rounded p d] is [d] rounded to the precision [p] and the number of decimals
   to write it with. *)
let rounded p d =
  match p with
  | Decimals n -> (Decimal.round Nearest (-n) d, n)
  | Significant n when Decimal.is_zero d -> (d, n - 1)
  | Significant n ->
      let r = round_after (n - 1) d in
      (r, Int.max 0 (n - 1 - Decimal.mag r))

(* The SI prefixes of [1000^-10] to [1000^10]. *)
let prefixes =
  [|
    "q";
    "r";
    "y";
    "z";
    "a";
    "f";
    "p";
    "n";
    "\u{00B5}";
    "m";
    "";
    "k";
    "M";
    "G";
    "T";
    "P";
    "E";
    "Z";
    "Y";
    "R";
    "Q";
  |]

let thousand = Decimal.pow10 false 3

let write locale f d =
  match f.notation with
  | Exponent when not (Decimal.is_zero d) ->
      let n =
        match f.precision with Decimals n -> n | Significant n -> n - 1
      in
      let r = round_after n d in
      let e = Decimal.mag r in
      let mantissa = Decimal.shift (-e) (Decimal.abs r) in
      let sign = if r.neg then Locale.minus locale else "" in
      let power = "10" ^ superscript e in
      let digits = positional locale f (mantissa, n) in
      if digits = "1" then sign ^ power else sign ^ digits ^ "×" ^ power
  | Si when not (Decimal.is_zero d) ->
      let quotient k = rounded f.precision (Decimal.shift (-3 * k) d) in
      let k =
        Int.max (-10) (Int.min 10 (Decimal.floor_div (Decimal.mag d) 3))
      in
      (* Rounding may carry the quotient to 1000. *)
      let carries = Decimal.compare_mag (fst (quotient k)) thousand >= 0 in
      let k = if k < 10 && carries then k + 1 else k in
      positional locale f (quotient k) ^ prefixes.(k + 10)
  | Percent ->
      positional locale f (rounded f.precision (Decimal.shift 2 d)) ^ "%"
  | Plain | Exponent | Si -> positional locale f (rounded f.precision d)

let to_string ?(locale = Locale.default) f x =
  if Float.is_nan x then "NaN"
  else if x = Float.infinity then "\u{221E}"
  else if x = Float.neg_infinity then Locale.minus locale ^ "\u{221E}"
  else write locale f (Decimal.of_float x)

(* Decimals of a dtype *)

(* The format of the float dtype [dt], read from its facts: [emin] is the
   exponent of its least normal value. A format without infinities stores a
   value past its largest finite one as that value. *)
let float_format dt : Decimal.format =
  let f = Nx.Dtype.float_format dt in
  {
    precision = f.fraction_bits + 1;
    emin = snd (Float.frexp f.min_normal) - 1;
    max = f.max_finite;
    saturates = not f.infinities;
  }

let format (type a b) (dtype : (a, b) Nx.dtype) : Decimal.format option =
  match Nx.Dtype.kind dtype with
  | Float -> Some (float_format dtype)
  | Signed | Unsigned -> None
  | Complex | Boolean -> invalid_arg "Number.decimals: not a real dtype"

let decimals dtype x =
  match format dtype with
  | None -> 0
  | Some f ->
      if (not (Float.is_finite x)) || Float.is_integer x then 0
      else
        let y = Decimal.round_to_format f x in
        if not (Float.is_finite y) then 0
        else
          let d = Decimal.of_float x in
          let rec loop n =
            if Decimal.rounds_to f (Decimal.round Nearest (-n) d) y then n
            else loop (n + 1)
          in
          loop 0

let notation_name = function
  | Plain -> "plain"
  | Exponent -> "exponent"
  | Si -> "si"
  | Percent -> "percent"

let pp_notation ppf n = Format.pp_print_string ppf (notation_name n)

let equal f f' =
  f.notation = f'.notation && f.precision = f'.precision
  && Bool.equal f.trim f'.trim
  && Bool.equal f.group f'.group

let pp ppf f =
  let n, unit =
    match f.precision with
    | Decimals n -> (n, "decimals")
    | Significant n -> (n, "significant")
  in
  Format.fprintf ppf "%s %d %s%s%s" (notation_name f.notation) n unit
    (if f.trim then " trim" else "")
    (if f.group then " group" else "")
