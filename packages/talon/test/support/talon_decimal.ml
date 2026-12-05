(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let normalize d e =
  let n = String.length d in
  let lead = ref 0 and stop = ref n in
  while !lead < n && d.[!lead] = '0' do
    incr lead
  done;
  while !stop > !lead && d.[!stop - 1] = '0' do
    decr stop
  done;
  if !lead = !stop then ("", 0)
  else (String.sub d !lead (!stop - !lead), e + n - !stop)

(* [times ds f] is the little-endian decimal digits [ds] times [f], below
   [2^20], without zero digits on top. *)
let times ds f =
  let n = Array.length ds in
  let r = Array.make (n + 7) 0 and carry = ref 0 in
  for i = 0 to n + 6 do
    let t = (if i < n then ds.(i) * f else 0) + !carry in
    r.(i) <- t mod 10;
    carry := t / 10
  done;
  let top = ref (n + 7) in
  while !top > 0 && r.(!top - 1) = 0 do
    decr top
  done;
  Array.sub r 0 !top

let dyadic n k =
  let rec digits n = if n = 0 then [] else (n mod 10) :: digits (n / 10) in
  let ds = ref (Array.of_list (digits n)) in
  let base, step = if k >= 0 then (2, 19) else (5, 8) in
  let left = ref (Int.abs k) in
  while !left > 0 do
    let j = Int.min step !left in
    let rec pow k = if k = 0 then 1 else base * pow (k - 1) in
    ds := times !ds (pow j);
    left := !left - j
  done;
  let d = !ds in
  let n = Array.length d in
  normalize
    (String.init n (fun i -> Char.chr (48 + d.(n - 1 - i))))
    (Int.min k 0)

let decimal x =
  let f, e = Float.frexp (Float.abs x) in
  dyadic (Float.to_int (Float.ldexp f 53)) (e - 53)

let decimal_of_text s =
  let mantissa, exp =
    match String.index_opt s 'e' with
    | None -> (s, 0)
    | Some i ->
        ( String.sub s 0 i,
          int_of_string (String.sub s (i + 1) (String.length s - i - 1)) )
  in
  let int, frac =
    match String.index_opt mantissa '.' with
    | None -> (mantissa, "")
    | Some i ->
        ( String.sub mantissa 0 i,
          String.sub mantissa (i + 1) (String.length mantissa - i - 1) )
  in
  normalize (int ^ frac) (exp - String.length frac)

let compare_decimal (d0, e0) (d1, e1) =
  match (d0, d1) with
  | "", "" -> 0
  | "", _ -> -1
  | _, "" -> 1
  | _ ->
      let m0 = String.length d0 + e0 and m1 = String.length d1 + e1 in
      if m0 <> m1 then Int.compare m0 m1 else String.compare d0 d1

let increment d =
  let b = Bytes.of_string d in
  let rec carry i =
    if i < 0 then "1" ^ Bytes.to_string b
    else if Bytes.get b i = '9' then begin
      Bytes.set b i '0';
      carry (i - 1)
    end
    else begin
      Bytes.set b i (Char.chr (Char.code (Bytes.get b i) + 1));
      Bytes.to_string b
    end
  in
  carry (String.length d - 1)

let format_e p negative (d, e) =
  let n = p + 1 and len = String.length d in
  let kept, exp =
    if d = "" then (String.make n '0', 0)
    else if len <= n then (d ^ String.make (n - len) '0', len - 1 + e)
    else
      let head = String.sub d 0 n and tail = String.sub d n (len - n) in
      (* [tail] has no trailing zero: it is half a unit exactly iff it is
         [5]. *)
      let odd = (Char.code head.[n - 1] - 48) land 1 = 1 in
      let up = tail.[0] > '5' || (tail.[0] = '5' && (len - n > 1 || odd)) in
      let head = if up then increment head else head in
      if String.length head > n then (String.sub head 0 n, len + e)
      else (head, len - 1 + e)
  in
  Printf.sprintf "%s%c%se%c%02d"
    (if negative then "-" else "")
    kept.[0]
    (if p > 0 then "." ^ String.sub kept 1 p else "")
    (if exp < 0 then '-' else '+')
    (Int.abs exp)

(* [round (d, e) k] is the decimal [(d, e)] rounded to a multiple of [10^k], to
   nearest, ties to even. *)
let round (d, e) k =
  let len = String.length d in
  let cut = len + e - k in
  if d = "" || e >= k then (d, e)
  else if cut < 0 then ("", 0)
  else
    let head = String.sub d 0 cut and tail = String.sub d cut (len - cut) in
    (* [tail] has no trailing zero: it is half a unit exactly iff it is [5]. *)
    let odd = cut > 0 && (Char.code head.[cut - 1] - 48) land 1 = 1 in
    let up = tail.[0] > '5' || (tail.[0] = '5' && (len - cut > 1 || odd)) in
    normalize (if up then increment head else head) k

let format_f p negative x =
  let d, e = round x (-p) in
  let digits = if d = "" then "0" else d ^ String.make (e + p) '0' in
  let pad = String.make (Int.max 0 (p + 1 - String.length digits)) '0' in
  let digits = pad ^ digits in
  let whole = String.length digits - p in
  (if negative then "-" else "")
  ^ String.sub digits 0 whole
  ^ if p > 0 then "." ^ String.sub digits whole p else ""
