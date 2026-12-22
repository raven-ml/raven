(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let err fn fmt =
  Printf.ksprintf (fun m -> invalid_arg ("Nx_ragged." ^ fn ^ ": " ^ m)) fmt

let pp_shape = Format.asprintf "%a" Nx.pp_shape

(* [offsets] is 1-D with at least one entry, never decreases, and lies in [0,
   dim 0 values]; row [r] is [values] from [offsets.{r}] to [offsets.{r + 1}]
   along axis 0. Neither is a donated value: functions read each of them several
   times, and a program calls several, so a function that makes a ragged array
   lends it its values ({!Nx.Prim.lent}). A walk of this type would have to keep
   the donated values it is given until an operation reads them, as [Nx_wide]'s
   does: a compiled call finds what it may write in place by them. *)
type ('v, 's, 'd) t = { offsets : 'd Nx.int64_t; values : ('v, 's, 'd) Nx.t }

(* Reads *)

(* [host by x f] is [f b], [b] the elements of the vector [x] read on the host
   for the function [by] ({!Nx.Repr.read}), for the extent of [f]: in place
   where they lie in C order, from a copy otherwise. *)
let host by x f =
  Nx.Repr.read ~by x @@ fun a -> Nx_array.read (Nx_array.contiguous a) f

(* [ints by xs] reads the 0-D int64 values [xs] in one read, for the function
   [by]. *)
let ints by xs =
  let x = Nx.concatenate ~axis:0 (List.map (Nx.reshape [| 1 |]) xs) in
  Nx.Repr.read ~by x Nx_array.to_array

let first o = Nx.slice [ R (0, 1) ] o
let last o = Nx.slice [ R (-1, Nx.dim 0 o) ] o
let starts o = Nx.slice [ R (0, -1) ] o
let ends o = Nx.slice [ R (1, Nx.dim 0 o) ] o

(* Making *)

let check_values fn x =
  if Nx.ndim x = 0 then err fn "0-D values, not at least 1-D"

let pair () = Nx.Ptree.(pair tensor tensor)

(* Monotone offsets lie in [0, rows] when the first is at least 0 and the last
   at most [rows], so each entry is checked against both bounds and its
   predecessor, [0] before the first. *)
let v ~offsets values =
  check_values "v" values;
  if Nx.ndim offsets <> 1 || Nx.dim 0 offsets = 0 then
    err "v" "offsets of shape %s, not 1-D with an entry"
      (pp_shape (Nx.shape offsets));
  let by = "Nx_ragged.v" in
  let offsets = Nx.Prim.lent ~by offsets and values = Nx.Prim.lent ~by values in
  let rows = Nx.dim 0 values in
  let before = Nx.pad [| (1, 0) |] 0L (starts offsets) in
  let ok =
    Nx.logical_and
      (Nx.greater_equal offsets before)
      (Nx.less_equal_s offsets (Int64.of_int rows))
  in
  Nx.check (pair ()) ok (offsets, before) (fun i (o, p) ->
      let o = Nx.item [] o and p = Nx.item [] p and i = i.(0) in
      let m =
        if o > Int64.of_int rows then
          Printf.sprintf "offset %d is %Ld, past the %d rows of the values" i o
            rows
        else if i = 0 then Printf.sprintf "offsets start at %Ld, below 0" o
        else Printf.sprintf "offset %d is %Ld, below the %Ld before it" i o p
      in
      Invalid_argument ("Nx_ragged.v: " ^ m));
  { offsets; values }

(* With every length in [0, 2^63), the first running total past int64's range is
   negative. *)
let of_lengths lengths values =
  check_values "of_lengths" values;
  if Nx.ndim lengths <> 1 then
    err "of_lengths" "lengths of shape %s, not 1-D"
      (pp_shape (Nx.shape lengths));
  let by = "Nx_ragged.of_lengths" in
  let lengths = Nx.Prim.lent ~by lengths and values = Nx.Prim.lent ~by values in
  let rows = Nx.dim 0 values in
  let sums = Nx.cumsum lengths in
  let ok =
    Nx.logical_and
      (Nx.logical_and
         (Nx.greater_equal_s lengths 0L)
         (Nx.greater_equal_s sums 0L))
      (Nx.less_equal_s sums (Int64.of_int rows))
  in
  Nx.check (pair ()) ok (lengths, sums) (fun i (l, s) ->
      let l = Nx.item [] l and s = Nx.item [] s and i = i.(0) in
      let m =
        if l < 0L then Printf.sprintf "length %d is %Ld, negative" i l
        else if s < 0L then
          Printf.sprintf "the lengths to %d sum past int64's range" i
        else
          Printf.sprintf
            "the lengths to %d sum to %Ld, past the %d rows of the values" i s
            rows
      in
      Invalid_argument ("Nx_ragged.of_lengths: " ^ m));
  { offsets = Nx.pad [| (1, 0) |] 0L sums; values }

(* Every id out of range becomes [segments], which the counts drop and the
   stable sort places last. *)
let of_ids ~segments ids x =
  check_values "of_ids" x;
  if segments < 0 then err "of_ids" "%d segments, not at least 0" segments;
  if Nx.ndim ids <> 1 || Nx.dim 0 ids <> Nx.dim 0 x then
    err "of_ids" "ids of shape %s for values of shape %s"
      (pp_shape (Nx.shape ids))
      (pp_shape (Nx.shape x));
  (* One operation reads [x], so a donated one is not lent. *)
  let ids = Nx.Prim.lent ~by:"Nx_ragged.of_ids" ids in
  let s = Int64.of_int segments in
  let inside = Nx.logical_and (Nx.greater_equal_s ids 0L) (Nx.less_s ids s) in
  let ids = Nx.where inside ids (Nx.scalar_like ids s) in
  let counts = Nx.reduce_segments Add ~segments ids (Nx.ones_like ids) in
  {
    offsets = Nx.pad [| (1, 0) |] 0L (Nx.cumsum counts);
    values = Nx.take ~axis:0 (Nx.argsort ids) x;
  }

(* The offsets and bytes are host arrays ({!Nx_array.host}), filled under
   write claims, which become the values with no copy. *)
let of_strings ss =
  let n = Array.length ss in
  let offsets = Nx_array.host Nx.int64 [| n + 1 |] in
  let total =
    Nx_array.write offsets @@ fun o ->
    o.{0} <- 0L;
    for i = 0 to n - 1 do
      o.{i + 1} <- Int64.add o.{i} (Int64.of_int (String.length ss.(i)))
    done;
    Int64.to_int o.{n}
  in
  let values = Nx_array.host Nx.uint8 [| total |] in
  (Nx_array.write values @@ fun b ->
   let at = ref 0 in
   for i = 0 to n - 1 do
     let s = ss.(i) in
     for k = 0 to String.length s - 1 do
       Bigarray.Array1.unsafe_set b (!at + k)
         (Char.code (String.unsafe_get s k))
     done;
     at := !at + String.length s
   done);
  let value a = Nx.Repr.unsafe_of_array Nx.Host.v a in
  { offsets = value offsets; values = value values }

(* Observing *)

let offsets r = r.offsets
let values r = r.values
let length r = Nx.dim 0 r.offsets - 1
let lengths r = Nx.sub (ends r.offsets) (starts r.offsets)

(* Only the bytes from the first offset to the last are read, so the strings of
   a [sub] of a long array copy only its own bytes. *)
let to_strings r =
  if Nx.ndim r.values <> 1 then
    err "to_strings" "values of shape %s, not 1-D"
      (pp_shape (Nx.shape r.values));
  host "Nx_ragged.to_strings" r.offsets @@ fun o ->
  let at i = Int64.to_int (Bigarray.Array1.unsafe_get o i) in
  let n = length r and lo = at 0 in
  let values = Nx.slice [ R (lo, at n) ] r.values in
  host "Nx_ragged.to_strings" values @@ fun bytes ->
  Array.init n (fun i ->
      let start = at i - lo in
      let s = Bytes.create (at (i + 1) - at i) in
      for k = 0 to Bytes.length s - 1 do
        Bytes.unsafe_set s k
          (Char.unsafe_chr (Bigarray.Array1.unsafe_get bytes (start + k)))
      done;
      Bytes.unsafe_to_string s)

(* Transforming *)

let sub r ~offset ~length:k =
  let l = length r in
  if offset < 0 || k < 0 || offset + k > l then
    err "sub" "rows %d to %d of %d rows" offset (offset + k) l;
  { r with offsets = Nx.slice [ R (offset, offset + k + 1) ] r.offsets }

(* Each index's row is one run of the values, from its start, ending in the
   result at the running sum of the rows' lengths: a range gather of the
   values, which copies each row's elements once. An index outside the rows
   takes a start and an end of zero from {!Nx.take}, an empty row. *)
let take ~indices r =
  if Nx.ndim indices <> 1 then
    err "take" "indices of shape %s, not 1-D" (pp_shape (Nx.shape indices));
  let bounds =
    Nx.take ~axis:0 indices (Nx.sliding_window ~axis:0 ~window:2 r.offsets)
  in
  let starts = Nx.slice [ A; I 0 ] bounds in
  let sums = Nx.cumsum (Nx.sub (Nx.slice [ A; I 1 ] bounds) starts) in
  let offsets = Nx.pad [| (1, 0) |] 0L sums in
  let total =
    if Nx.dim 0 indices = 0 then 0
    else
      (* With every length in [0, 2^63), the first running total past int64's
         range is negative. *)
      match
        ints "Nx_ragged.take" [ Nx.reshape [||] (last sums); Nx.min sums ]
      with
      | [| _; least |] when least < 0L ->
          err "take" "the rows' lengths sum past int64's range"
      | read when read.(0) > Int64.of_int Int.max_int ->
          err "take" "the rows' lengths sum to %Ld, past OCaml's int range"
            read.(0)
      | read -> Int64.to_int read.(0)
  in
  let values =
    Nx.Prim.eval ~by:"Nx_ragged.take"
      (Gather_ranges { size = total; starts; ends = sums; x = r.values })
  in
  { offsets; values }

let cells r = Array.sub (Nx.shape r.values) 1 (Nx.ndim r.values - 1)

(* Part [i] keeps its rows' values, [lo] to [hi], and its offsets move by [base
   - lo], [base] being the values of the parts before it. *)
let concat = function
  | [] -> err "concat" "no ragged array"
  | [ r ] -> r
  | r :: _ as rs ->
      List.iter
        (fun r' ->
          if cells r' <> cells r then
            err "concat" "cells of shape %s and %s"
              (pp_shape (cells r))
              (pp_shape (cells r')))
        rs;
      let bound o = Nx.reshape [||] o in
      let bounds =
        Array.map Int64.to_int
          (ints "Nx_ragged.concat"
             (List.concat_map
                (fun r -> [ bound (first r.offsets); bound (last r.offsets) ])
                rs))
      in
      (* The parts' cells, each [hi - lo], summed short of [max_int] before any
         part is moved. *)
      let total = ref 0 in
      for i = 0 to List.length rs - 1 do
        let cells = bounds.((2 * i) + 1) - bounds.(2 * i) in
        if cells > max_int - !total then
          err "concat" "the rows hold more than max_int cells";
        total := !total + cells
      done;
      let rebase (i, base, parts) r =
        let lo = bounds.(2 * i) and hi = bounds.((2 * i) + 1) in
        let o = Nx.add_s r.offsets (Int64.of_int (base - lo)) in
        let o = if i = 0 then o else ends o in
        let v = Nx.slice [ R (lo, hi) ] r.values in
        (i + 1, base + hi - lo, (o, v) :: parts)
      in
      let _, _, parts = List.fold_left rebase (0, 0, []) rs in
      let parts = List.rev parts in
      {
        offsets = Nx.concatenate ~axis:0 (List.map fst parts);
        values = Nx.concatenate ~axis:0 (List.map snd parts);
      }

let map f r =
  let values = Nx.Prim.lent ~by:"Nx_ragged.map" (f r.values) in
  if Nx.ndim values = 0 || Nx.dim 0 values <> Nx.dim 0 r.values then
    err "map" "f maps values of shape %s to shape %s"
      (pp_shape (Nx.shape r.values))
      (pp_shape (Nx.shape values));
  { offsets = r.offsets; values }

(* Summarizing rows *)

(* The elements of [r]'s values in C order, and its offsets in elements: a row
   of cells of [c] elements is [c] times as long. *)
let elements r =
  let n = Nx.dim 0 r.values in
  let c = if n = 0 then 1 else Nx.numel r.values / n in
  let flat = Nx.reshape [| Nx.numel r.values |] r.values in
  if c = 1 then (flat, r.offsets)
  else (flat, Nx.mul_s r.offsets (Int64.of_int c))

(* [interpolate a b f] is [a + f (b - a)] between the order statistics [a] and
   [b], [(1 - f) a + f b] where finite ends' difference overflows, [a + b]
   beside an infinity or a NaN, and [a] itself where [f], rounded to their
   format, is zero or [a] equals [b]: [Nx.quantile]'s interpolation, the narrow
   floats at float32 and rounded once. *)
let interpolate (type s d) (a : (float, s, d) Nx.t) b (f : d Nx.float64_t) =
  let lerp a b =
    let f = Nx.cast (Nx.dtype a) f in
    let exact = Nx.logical_or (Nx.equal_s f 0.) (Nx.equal a b) in
    let d = Nx.sub b a in
    let rest = Nx.sub (Nx.ones_like f) f in
    let apart = Nx.add (Nx.mul rest a) (Nx.mul f b) in
    let ends = Nx.logical_and (Nx.isfinite a) (Nx.isfinite b) in
    let apart = Nx.where ends apart (Nx.add a b) in
    let lerp = Nx.where (Nx.isfinite d) (Nx.add a (Nx.mul f d)) apart in
    Nx.where exact a lerp
  in
  match Nx.dtype a with
  | Float32 | Float64 -> lerp a b
  | Float16 | Bfloat16 | Float8_e4m3fn | Float8_e5m2 | Float4_e2m1fn ->
      let wide x = Nx.cast Nx.float32 x in
      Nx.cast (Nx.dtype a) (lerp (wide a) (wide b))

(* One sort of the values by row, then value, puts row [r]'s values at
   [offsets.{r}] onwards, least first. A value's row is [-1] before the first
   offset and [n] from the last on. *)
let quantile qs r =
  Array.iter
    (fun q ->
      if not (q >= 0. && q <= 1.) then
        err "quantile" "probability %h is outside [0, 1]" q)
    qs;
  let values, offsets = elements r in
  let n = length r and k = Array.length qs in
  let here = Nx.beside values in
  if k = 0 then
    (* No probability: a gather of no position, beside [values]. *)
    Nx.reshape [| 0; n |] (Nx.take (Nx.zeros_at here Nx.int64 [| 0 |]) values)
  else
    let marks =
      Nx.scatter ~combine:Add ~axis:0 offsets (Nx.ones_like offsets)
        (Nx.zeros_at here Nx.int64 [| Nx.dim 0 values |])
    in
    let row = Nx.sub_s (Nx.cumsum marks) 1L in
    let key x = Nx.order_key Nx.uint64 x in
    let sorted =
      Nx.take (Nx.lexsort (Nx.stack ~axis:1 [ key row; key values ])) values
    in
    let lens = lengths { offsets; values } in
    let last = Nx.sub_s (Nx.cast Nx.float64 lens) 1. in
    let at = Nx.stack ~axis:0 (List.map (Nx.mul_s last) (Array.to_list qs)) in
    let below = Nx.floor at in
    let statistic i =
      Nx.reshape [| k; n |]
        (Nx.take (Nx.reshape [| k * n |] (Nx.add (starts offsets) i)) sorted)
    in
    let lo = Nx.cast Nx.int64 below in
    let hi = Nx.minimum (Nx.add_s lo 1L) (Nx.sub_s lens 1L) in
    let y = interpolate (statistic lo) (statistic hi) (Nx.sub at below) in
    Nx.where (Nx.equal_s lens 0L) (Nx.full_like y Float.nan) y

(* Ids and ranks of rows *)

(* [keys by x] is the order keys of [x]'s elements at their own width, for the
   function [by]: an unsigned integer is its own. *)
let keys (type v s d) by (x : (v, s, d) Nx.t) : d Nx.packed =
  match Nx.dtype x with
  | Complex128 | Complex64 -> invalid_arg (by ^ ": complex values have no order")
  | Uint8 | Uint16 | Uint32 | Uint64 -> P x
  | dt -> (
      match Nx.Dtype.bits dt with
      | 64 -> P (Nx.order_key Nx.uint64 x)
      | 32 -> P (Nx.order_key Nx.uint32 x)
      | 16 -> P (Nx.order_key Nx.uint16 x)
      | _ -> P (Nx.order_key Nx.uint8 x))

(* [row_keys by r] is the order keys of [r]'s elements and [r]'s offsets in
   keys, for the function [by]. Where the cells hold no element, a row is a run
   of empty cells, which orders by its number of cells (a row of one empty cell
   is a prefix of a row of two): each row is then the one key of its length. *)
let row_keys by r =
  let values, offsets = elements r in
  let keyed = keys by values in
  if Nx.dim 0 r.values = 0 || Nx.numel r.values > 0 then (keyed, offsets)
  else
    let len = lengths r in
    (keys by len, Nx.arange_at (Nx.beside len) Nx.int64 0 (length r + 1) 1)

(* Rows are told apart by words: a row's keys read as uint64 words, [q = 8 / w]
   keys of [w] bytes to a word, the keys past its end zero, in rounds of
   [round_words] words that double from one round to the next, so that rows
   sharing a prefix of [p] keys take about log2 of [p / (round_words * q)]
   rounds. A round reads as many words as its longest row left needs. A row in a
   later round has more keys than the rounds before it read, which are at least
   half its round's width, so a round after the first holds less than twice its
   rows' keys. *)
let round_words = 8

(* The rows of a ragged array as [unique] and [rank] tell them apart, for the
   function [by]: their [keys], [q] to a word, padded so that every window of a
   round from an element of a row lies in them; each row's [start] and [len]
   among them; the [longest] and [shortest] row; and [masks]. Where [ordered], a
   word holds its first key in its most significant bytes, so that words order
   as their rows do. *)
type 'd rows =
  | Rows : {
      by : string;
      ordered : bool;
      keys : ('v, 's, 'd) Nx.t;
      q : int;
      start : 'd Nx.int64_t;
      len : 'd Nx.int64_t;
      longest : int;
      shortest : int;
      masks : 'd Nx.uint64_t;
    }
      -> 'd rows

(* [packed ~ordered q x] is the [b] words of [q] keys in each row of [x] as one
   row of [b] words. An element wider than a byte is stored little-endian, so
   [ordered] reverses each word's keys before they join into it. *)
let packed ~ordered q x =
  let m = Nx.dim 0 x and b = Nx.dim 1 x / q in
  let x = Nx.reshape [| m; b; q |] x in
  let x = if ordered then Nx.flip ~axes:[ -1 ] x else x in
  Nx.reshape [| m; b |] (Nx.bitcast Nx.uint64 x)

(* [rows by ~ordered r] is [r]'s rows. It reads the lengths of the longest and
   shortest, unless there are none. *)
let rows by ~ordered r =
  let P keys, offsets = row_keys by r in
  let dt = Nx.dtype keys in
  let q = 64 / Nx.Dtype.bits dt in
  let start = starts offsets and len = Nx.sub (ends offsets) (starts offsets) in
  let here = Nx.beside len in
  let read =
    if length r = 0 then [| 0L; 0L |] else ints by [ Nx.max len; Nx.min len ]
  in
  let longest = Int64.to_int read.(0) and shortest = Int64.to_int read.(1) in
  (* A round is as wide as the longest row, in whole words, at most. *)
  let widest = q * Int.max round_words ((longest + q - 1) / q) in
  let keys = Nx.pad [| (0, widest) |] (Nx.Dtype.zero dt) keys in
  (* Row [c] of [masks] holds the words of [c] keys of ones, then zeros, so a
     gather of each row's masks and an and clear the keys past it. It is made
     once for a round of [round_words] words; a narrower round reads its
     corner. *)
  let masks =
    let e = round_words * q in
    let c =
      Nx.reshape [| e + 1; 1 |] (Nx.arange_at here Nx.int64 0 (e + 1) 1)
    in
    let p = Nx.reshape [| 1; e |] (Nx.arange_at here Nx.int64 0 e 1) in
    let none = Nx.zeros_at here dt [| e + 1; e |] in
    packed ~ordered q (Nx.where (Nx.less p c) (Nx.bitwise_not none) none)
  in
  Rows { by; ordered; keys; q; start; len; longest; shortest; masks }

(* The [b] words of keys from [at], each row's keys past its [rem] zero: where
   the [least] of [rem] fills the words, none is past, and where it is the
   [most] too, one row of masks clears every row's. A round wider than [masks]
   compares each key's position with its row's [rem]. *)
let words (Rows w) ~at ~rem ~least ~most b =
  let e = b * w.q in
  let chunk = Nx.take ~axis:0 at (Nx.sliding_window ~window:e w.keys) in
  if least >= e then packed ~ordered:w.ordered w.q chunk
  else if b > round_words then
    let m = Nx.dim 0 rem in
    let position = Nx.arange_at (Nx.beside rem) Nx.int64 0 e 1 in
    let inside =
      Nx.less (Nx.reshape [| 1; e |] position) (Nx.reshape [| m; 1 |] rem)
    in
    packed ~ordered:w.ordered w.q (Nx.where inside chunk (Nx.zeros_like chunk))
  else if least = most then
    Nx.bitwise_and
      (packed ~ordered:w.ordered w.q chunk)
      (Nx.slice [ R (least, least + 1); R (0, b) ] w.masks)
  else
    let corner = Nx.slice [ R (0, e + 1); R (0, b) ] w.masks in
    let rows = Nx.take ~axis:0 (Nx.minimum_s rem (Int64.of_int e)) corner in
    Nx.bitwise_and (packed ~ordered:w.ordered w.q chunk) rows

let column x = Nx.reshape [| Nx.dim 0 x; 1 |] (Nx.bitcast Nx.uint64 x)

(* The key of the rows [active], every row where [None], from their key [seen]
   on: their [own] code, where they have one, then as many words as the
   [longest] row left needs, up to [width]; with the rows' keys left and the
   keys the round covers. Rows whose lengths may differ are told apart by them.
   Unordered, the first round keys each row's length before its words, so that
   rows of one code have one length from then on. Ordered, a round keys the
   number of keys each row holds in it, where some row ends within it, after its
   words, which puts a row before the rows it is a prefix of. *)
let key (Rows w as rows) ~width ~seen ~active ~longest ~least ~own =
  let b = Int.min width ((longest + w.q - 1) / w.q) in
  let e = b * w.q in
  let rem, at =
    match active with
    | None -> (w.len, w.start)
    | Some a ->
        let seen = Int64.of_int seen in
        (Nx.sub_s (Nx.take a w.len) seen, Nx.add_s (Nx.take a w.start) seen)
  in
  let words = words rows ~at ~rem ~least ~most:longest b in
  let columns =
    match (own, w.ordered) with
    | Some own, false -> [ column own; words ]
    | None, false ->
        if least = longest then [ words ] else [ column rem; words ]
    | own, true ->
        let count =
          if least > e || least = longest then []
          else [ column (Nx.minimum_s rem (Int64.of_int (e + 1))) ]
        in
        Option.to_list (Option.map column own) @ (words :: count)
  in
  match columns with
  | [ key ] -> (rem, e, key)
  | columns -> (rem, e, Nx.concatenate ~axis:1 columns)

(* [rounds rows ~number] is a code for each row of [rows], equal for equal rows,
   told apart in rounds. A round keys its rows and [number] numbers their [key]:
   it gives the order of the rows its codes are in, where that is not theirs,
   each one's code, and whether it ties with another. A row is done once it ties
   with none or has no keys left; the others go on to the next round, keyed by
   their code. A round that leaves a row with keys reads the count and lengths
   of the rows left. *)
let rounds (Rows w as rows) ~number =
  let n = Nx.dim 0 w.len in
  if n = 0 || w.longest = 0 then Nx.zeros_at (Nx.beside w.len) Nx.int64 [| n |]
  else
    (* [past] holds, after the first round, the rows left and every row's
       code. *)
    let rec round ~width ~seen ~longest ~least past =
      let active, own =
        match past with
        | None -> (None, None)
        | Some (a, code) -> (Some a, Some (Nx.take a code))
      in
      let rem, e, key = key rows ~width ~seen ~active ~longest ~least ~own in
      let order, fresh, tied = number ~active ~own key in
      let moved =
        match (order, active) with
        | None, active -> active
        | Some p, None -> Some p
        | Some p, Some a -> Some (Nx.take p a)
      in
      let code =
        match (moved, past) with
        | None, _ -> fresh
        | Some p, None -> Nx.scatter ~axis:0 p fresh (Nx.zeros_like fresh)
        | Some p, Some (_, code) -> Nx.scatter ~axis:0 p fresh code
      in
      if longest <= e then code
      else
        let rem = match order with None -> rem | Some p -> Nx.take p rem in
        let left = Nx.sub_s rem (Int64.of_int e) in
        let keep = Nx.logical_and (Nx.greater_s left 0L) tied in
        let kept fill = Nx.where keep left (Nx.full_like left fill) in
        let read =
          ints w.by
            [ Nx.count keep; Nx.max (kept 0L); Nx.min (kept Int64.max_int) ]
        in
        let m = Int64.to_int read.(0) in
        if m = 0 then code
        else
          let next = Nx.positions ~size:m keep in
          let active =
            match moved with None -> next | Some p -> Nx.take next p
          in
          round ~width:(2 * width) ~seen:(seen + e)
            ~longest:(Int64.to_int read.(1))
            ~least:(Int64.to_int read.(2))
            (Some (active, code))
    in
    round ~width:round_words ~seen:0 ~longest:w.longest ~least:w.shortest None

(* [rank]'s numbering: each code is the first position of the row's class in the
   order of every row, and a class holds the positions from its code on: before
   the first round, the one class of every row, at [0]. A round sorts its rows
   by their key, so a class splits into runs of equal rows, and the run that
   starts [j] positions into its class has the code [j] more than the class. A
   row ties while its run holds another; a run's rows end in the same round, so
   a class still to tell apart is whole in the next. *)
let sorted ~active:_ ~own key =
  let m = Nx.dim 0 key in
  let perm = Nx.lexsort key in
  (* Whether each entry starts a run: the first, and each that differs from the
     one before it in some column. *)
  let differs across x =
    Nx.pad
      [| (1, 0) |]
      true
      (across
         (Nx.not_equal (Nx.slice [ R (1, m) ] x) (Nx.slice [ R (0, -1) ] x)))
  in
  let runs = differs (Nx.any ~axes:[ 1 ]) (Nx.take ~axis:0 perm key) in
  let at = Nx.arange_at (Nx.beside key) Nx.int64 0 m 1 in
  let first_of starts = Nx.cummax (Nx.where starts at (Nx.zeros_like at)) in
  let fresh =
    match own with
    | None -> first_of runs
    | Some own ->
        let own = Nx.take perm own in
        Nx.add own (Nx.sub (first_of runs) (first_of (differs Fun.id own)))
  in
  let alone =
    Nx.logical_and runs (Nx.pad [| (0, 1) |] true (Nx.slice [ R (1, m) ] runs))
  in
  (Some perm, fresh, Nx.logical_not alone)

(* The codes of distinct rows, marked at their positions, count the distinct
   rows before each. *)
let rank r =
  let code = rounds (rows "Nx_ragged.rank" ~ordered:true r) ~number:sorted in
  let marks =
    Nx.scatter ~axis:0 code (Nx.ones_like code) (Nx.zeros_like code)
  in
  Nx.sub_s (Nx.take code (Nx.cumsum marks)) 1L

(* [unique]'s numbering: {!Nx.unique} of the rows' keys, each row's code the
   first row of its group so far, so that a group is numbered by its first row
   and the codes rank groups by first appearance. A row ties while its group
   holds another. A round sizes its numbering, so that it reads nothing. *)
let hashed ~active ~own:_ key =
  let g = Nx.unique ~size:(Nx.dim 0 key) key in
  let first = Nx.take g.ids g.first in
  let first = match active with None -> first | Some a -> Nx.take first a in
  (None, first, Nx.greater_s (Nx.take g.ids g.counts) 1L)

(* The groups of the rows [rows] by their [code], the first row of each row's
   group: a group opens at the row whose code is itself, and the groups
   opened up to a row number it. The openings' positions are the groups'
   first rows and a segment sum of ones their counts, of the number of
   groups read without [size]; [size] 0 asks for the ids alone, which skips
   both. [Nx.unique] of the codes gives the same groups, at 12% more
   instructions where every row is its own group. *)
let opened ?size rows code =
  let opens = Nx.equal code rows in
  let rank = Nx.sub_s (Nx.cumsum (Nx.cast Nx.int64 opens)) 1L in
  let count = Nx.add_s (Nx.reshape [||] (last rank)) 1L in
  let ids = Nx.take code rank in
  match size with
  | Some 0 ->
      let none = Nx.zeros_at (Nx.beside ids) Nx.int64 [| 0 |] in
      { Nx.ids; first = none; counts = none; count }
  | _ ->
      let k =
        match size with
        | Some k -> k
        | None -> Int64.to_int (ints "Nx_ragged.unique" [ count ]).(0)
      in
      {
        Nx.ids;
        first = Nx.positions ~size:k opens;
        counts = Nx.reduce_segments Add ~segments:k ids (Nx.ones_like ids);
        count;
      }

(* Where one numbering tells every row apart, it gives the groups: a row of at
   most 7 bytes of keys is one word, its length in its last key, which its keys
   leave free (["a"] and ["a\000"] differ there), and rows that one round covers
   are their key in it. Rows of one length need no length, as their words alone
   tell them apart. *)
let unique ?size r =
  (match size with
  | Some k when k < 0 -> err "unique" "size %d, not at least 0" k
  | _ -> ());
  let (Rows w as rows) = rows "Nx_ragged.unique" ~ordered:false r in
  let n = Nx.dim 0 w.len and here = Nx.beside w.len in
  if n = 0 then Nx.unique ?size (Nx.zeros_at here Nx.uint64 [| 0 |])
  else if w.longest * (8 / w.q) <= 7 then
    let word =
      Nx.reshape [| n |]
        (words rows ~at:w.start ~rem:w.len ~least:w.shortest ~most:w.longest 1)
    in
    if w.shortest = w.longest then Nx.unique ?size word
    else
      (* Row [c] of [tags] is the word whose last key is [c]. *)
      let dt = Nx.dtype w.keys and q = w.q in
      let k = Nx.arange_at here Nx.int64 0 q 1 in
      let last = Nx.equal_s k (Int64.of_int (q - 1)) in
      let tags =
        Nx.where
          (Nx.reshape [| 1; q |] last)
          (Nx.cast dt (Nx.reshape [| q; 1 |] k))
          (Nx.zeros_at here dt [| q; q |])
      in
      let tag = Nx.take ~axis:0 w.len (packed ~ordered:false q tags) in
      Nx.unique ?size (Nx.bitwise_or word (Nx.reshape [| n |] tag))
  else if w.longest <= round_words * w.q then
    let _, _, key =
      key rows ~width:round_words ~seen:0 ~active:None ~longest:w.longest
        ~least:w.shortest ~own:None
    in
    Nx.unique ?size key
  else
    let all = Nx.arange_at here Nx.int64 0 n 1 in
    opened ?size all (rounds rows ~number:hashed)
