(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'kind operand = { kind : 'kind; places : (int * int) list }
type 'time code = { bytes : int; fixed : (int * int * int) list; time : 'time }
type ('kind, 'time) row = ('kind operand, 'time code) Listing.row

(* Bits *)

let rec put word (at, n) v =
  if n > 0 then begin
    let byte = at / 8 and shift = at mod 8 in
    let here = min n (8 - shift) in
    let mask = (1 lsl here) - 1 in
    let others = Bytes.get_uint8 word byte land lnot (mask lsl shift) in
    Bytes.set_uint8 word byte (others lor ((v land mask) lsl shift));
    put word (at + here, n - here) (v lsr here)
  end

let rec get word (at, n) =
  if n = 0 then 0
  else
    let shift = at mod 8 in
    let here = min n (8 - shift) in
    let bits = String.get_uint8 word (at / 8) lsr shift in
    bits land ((1 lsl here) - 1) lor (get word (at + here, n - here) lsl here)

let width { places; _ } = List.fold_left (fun bits (_, n) -> bits + n) 0 places

let put_places word places v =
  let put_place v ((_, n) as place) =
    put word place v;
    v lsr n
  in
  ignore (List.fold_left put_place v places)

let get_places word places =
  List.fold_right
    (fun ((_, n) as place) high -> (high lsl n) lor get word place)
    places 0

let signed row operand v =
  let half = 1 lsl (width operand - 1) in
  if v < -half || v >= half then
    Listing.refuse row (Printf.sprintf "%d has no place" v);
  v land ((2 * half) - 1)

let of_signed operand bits =
  let half = 1 lsl (width operand - 1) in
  if bits < half then bits else bits - (2 * half)

(* Words *)

let blank (row : _ row) =
  let word = Bytes.make row.code.bytes '\000' in
  List.iter (fun (at, n, v) -> put word (at, n) v) row.code.fixed;
  word

let write (row : _ row) to_bits args =
  let word = blank row in
  let add () operand arg =
    let v = to_bits operand arg in
    if v < 0 || v lsr width operand <> 0 then
      Listing.refuse row (Printf.sprintf "%#x has no place" v);
    put_places word operand.places v
  in
  Listing.fold_args add () row args;
  word

(* A word is a row's if it has the row's fixed bits where no operand stands.
   [reader] holds each row with the bits its operands leave and what they are
   there, so most rows are passed at their first bytes. *)
let reader rows =
  let of_row (row : _ row) =
    let operands = Bytes.make row.code.bytes '\000' in
    let cover { places; _ } = put_places operands places (-1) in
    List.iter cover row.operands;
    (row, Bytes.unsafe_to_string operands, Bytes.unsafe_to_string (blank row))
  in
  let rows = List.map of_row rows in
  fun code at ->
    let rec is_row operands blank i =
      i = String.length blank
      || Char.code code.[at + i] land lnot (Char.code operands.[i])
         = Char.code blank.[i]
         && is_row operands blank (i + 1)
    in
    let matches (row, operands, blank) =
      let bytes = String.length blank in
      if at + bytes > String.length code || not (is_row operands blank 0) then
        None
      else
        let word = String.sub code at bytes in
        let bits o = get_places word o.places in
        Some (row, List.map bits row.Listing.operands)
    in
    List.find_map matches rows
