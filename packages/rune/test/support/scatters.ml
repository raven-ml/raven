(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Operand
open Witness

type positions = Full | Trailing | Leading | Transposed

type operands = { pos : int64 array; into : Operand.t; updates : Operand.t }

type t = {
  dtype : Nx.Dtype.any;
  combine : Nx.combine;
  into_shape : int array;
  updates_shape : int array;
  positions : positions;
  donated : bool;
  operands : unit -> operands;
}

let combine_name : Nx.combine -> string = function
  | Set -> "set"
  | Add -> "add"
  | Max -> "max"
  | Min -> "min"

let positions_name = function
  | Full -> "full"
  | Trailing -> "trailing"
  | Leading -> "leading"
  | Transposed -> "transposed"

let pp ppf c =
  let (Nx.Dtype.Any dt) = c.dtype in
  let { pos; into; updates } = c.operands () in
  let values ppf (o : Operand.t) =
    Format.pp_print_array
      ~pp_sep:(fun ppf () -> Format.pp_print_char ppf ' ')
      pp_value ppf o.values
  in
  Format.fprintf ppf "%s %a%s %a into %a [%a] updates %a [%a] pos %s [%s]"
    (combine_name c.combine) Nx.pp_dtype dt
    (if c.donated then " donated" else "")
    pp_shape c.into_shape pp_view into.view values into pp_view updates.view
    values updates
    (positions_name c.positions)
    (String.concat ";" (Array.to_list (Array.map Int64.to_string pos)))

(* Dtypes *)

let dtypes =
  Nx.Dtype.
    [
      Any Nx.float32;
      Any Nx.float64;
      Any Nx.float16;
      Any Nx.bfloat16;
      Any Nx.complex64;
      Any Nx.int8;
      Any Nx.int32;
      Any Nx.uint64;
      Any Nx.bool;
    ]

let is_bool (Nx.Dtype.Any dt) =
  match Nx.Dtype.kind dt with Boolean -> true | _ -> false

let is_floating (Nx.Dtype.Any dt) =
  match Nx.Dtype.kind dt with Float | Complex -> true | _ -> false

let is_complex (Nx.Dtype.Any dt) =
  match Nx.Dtype.kind dt with Complex -> true | _ -> false

let is_narrow (Nx.Dtype.Any dt as d) =
  is_floating d && (not (is_complex d)) && Nx.Dtype.bits dt < 32

let combines d : Nx.combine list =
  if is_bool d then [ Set; Max; Min ] else [ Set; Add; Max; Min ]

(* [exactly d c] is whether the case's values are halves, which an Add of
   floats sums exactly in any order. *)
let exactly d (c : Nx.combine) = c = Add && is_floating d

(* Positions *)

(* The shape the positions of [t] = [[p; k; q]] are drawn at. *)
let drawn kind t =
  let p = t.(0) and k = t.(1) and q = t.(2) in
  match kind with
  | Full -> [| p; k; q |]
  | Trailing -> [| p; k; 1 |]
  | Leading -> [| 1; k; q |]
  | Transposed -> [| 1; k; p |]

(* The drawn positions [i] at [t], inside the traced function. *)
let shaped kind t i =
  match kind with
  | Full -> i
  | Trailing | Leading -> Nx.broadcast_to t i
  | Transposed ->
      let wide = Nx.broadcast_to [| t.(2); t.(1); t.(0) |] i in
      Nx.transpose ~axes:[ 2; 1; 0 ] wide

(* Generated cases *)

let half =
  Gen.frequency
    [
      (8, Gen.map (fun h -> Float.of_int h /. 2.) (Gen.int_range (-16) 16));
      (1, Gen.constant (-0.));
    ]

(* [o] of halves, a complex number's real part [-0] throughout where [still]. *)
let halved ~still d (o : Operand.t) =
  let open Gen in
  let value =
    if is_complex d then
      let* re = if still then constant (-0.) else half in
      let+ im = half in
      C (re, im)
    else map (fun x -> F x) half
  in
  let+ values = array ~size:(constant (Array.length o.values)) value in
  { o with values }

(* The complex number of the parts [re] and [im], or [re] where either is no
   float. *)
let complex re im = match (re, im) with F re, F im -> C (re, im) | _ -> re

(* [o] with the imaginary parts of complex numbers drawn, which [draw] makes
   [+0]. *)
let parted d (o : Operand.t) =
  let open Gen in
  if not (is_complex d) then constant o
  else
    let part = map (Array.get pool) (int_range 0 (Array.length pool - 1)) in
    let+ ims = array ~size:(constant (Array.length o.values)) part in
    { o with values = Array.map2 complex o.values ims }

(* [quiet d o] is [o] with its stored values past the first [exact_terms]
   made zero, so that with its target's at most 16 halves of at most 8 sum at
   an element: every partial sum, at most 128, is a half that a bfloat16
   holds. *)
let exact_terms = 15

let quiet d (o : Operand.t) =
  let zero = if is_complex d then C (0., 0.) else F 0. in
  let value j v = if j >= exact_terms then zero else v in
  { o with values = Array.mapi value o.values }

let gen =
  let open Gen in
  let* d = of_list dtypes in
  let* combine = of_list (combines d) in
  let* p = int_range 1 2 in
  let* q = int_range 1 3 in
  (* A quarter of the cases scatter many updates into few targets, and an
     eighth many more into a thousand, which a GPU's threads take in chunks
     of runs of several positions. *)
  let* family =
    frequency
      [ (5, constant `Some); (2, constant `Few); (1, constant `Many) ]
  in
  let* n =
    match family with
    | `Few -> frequency [ (1, int_range 1 2); (1, int_range 17 20) ]
    | `Many -> int_range 1000 1100
    | `Some -> int_range 33 40
  in
  (* A donated target is updated in place, so it also draws few updates. *)
  let* donated = bool in
  let* k =
    match family with
    | `Few -> int_range 1800 2400
    | `Many -> int_range 34_000 40_000
    | `Some -> if donated then int_range 1 48 else int_range 33 48
  in
  let s = [| p; n; q |] and t = [| p; k; q |] in
  let* positions = of_list [ Full; Trailing; Leading; Transposed ] in
  let at =
    frequency
      [
        (8, map Int64.of_int (int_range 0 (n - 1)));
        (1, of_list [ -1L; Int64.of_int n; Int64.max_int; Int64.min_int ]);
      ]
  in
  let* pos = array ~size:(constant (numel (drawn positions t))) at in
  let* into = draw s in
  let* updates = draw t in
  let exact = exactly d combine in
  let* still = bool in
  let settled = if exact then halved ~still d else parted d in
  let* into = settled into in
  let+ updates = settled updates in
  let updates =
    if exact && family <> `Some && is_narrow d then quiet d updates
    else updates
  in
  {
    dtype = d;
    combine;
    into_shape = s;
    updates_shape = t;
    positions;
    donated;
    operands = (fun () -> { pos; into; updates });
  }

(* Examples *)

(* The [j]th position of an example along [n]: a few positions in and out of
   the axis, or past 1000 positions every one of them and [n], outside. *)
let position n j =
  let ps = [| 0L; 0L; 2L; -1L; 33L; 1L; Int64.max_int; 32L; Int64.min_int |] in
  if n < 1000 then ps.(j mod Array.length ps)
  else Int64.of_int (j * 7919 mod (n + 1))

let example i (d, (combine : Nx.combine), positions, offset, donated, n, k) =
  let s = [| 2; n; 3 |] and t = [| 2; k; 3 |] in
  let operand view m : Operand.t =
    let value j =
      if not (exactly d combine) then
        let nth j = pool.((i + j) mod Array.length pool) in
        if is_complex d then complex (nth j) (nth (5 * j)) else nth j
      else
        let x = Float.of_int ((j mod 9) - 4) /. 2. in
        if is_complex d then C (x, -.x) else F x
    in
    { view; values = Array.init m value }
  in
  let operands () =
    let updates =
      if offset then operand (Offset 2) (numel t + 2)
      else operand Plain (numel t)
    in
    let updates =
      if exactly d combine && k >= 1800 && is_narrow d then quiet d updates
      else updates
    in
    let m = numel (drawn positions t) in
    { pos = Array.init m (position n); into = operand Plain (numel s); updates }
  in
  {
    dtype = d;
    combine;
    into_shape = s;
    updates_shape = t;
    positions;
    donated;
    operands;
  }

(* Integer extremes of 98, 99 and 2000 updates into one target a lane, every
   value on the side of [0] away from the extreme's direction: positive for
   [Min], negative for [Max], so that an extreme started from [0] rather than
   from the first update gives [0]. The updates are a permutation, their
   extreme mid-walk. *)
let one_signed =
  let case (d, (combine : Nx.combine), k) =
    let sign = if combine = Min then 1. else -1. in
    let v x = F (sign *. Float.of_int x) in
    let s = [| 2; 1; 3 |] and t = [| 2; k; 3 |] in
    let operands () =
      let value j = v (100 + (j * 37 mod numel t)) in
      {
        pos = Array.make (numel (drawn Trailing t)) 0L;
        into = { view = Plain; values = Array.make (numel s) (v 1_000_000) };
        updates = { view = Plain; values = Array.init (numel t) value };
      }
    in
    {
      dtype = d;
      combine;
      into_shape = s;
      updates_shape = t;
      positions = Trailing;
      donated = false;
      operands;
    }
  in
  List.concat_map
    (fun (d, c) -> List.map (fun k -> case (d, c, k)) [ 98; 99; 2000 ])
    Nx.Dtype.
      [
        (Any Nx.int32, Min);
        (Any Nx.int32, Max);
        (Any Nx.int64, Min);
        (Any Nx.int64, Max);
      ]

(* 2000 updates into eight targets a lane, which threads take in chunks, by a
   combine and the value [e] it leaves unchanged. Targets 1 and 2 take only [e]
   and target 3 only NaNs, or [e] where [d] has no NaN. Targets 4 and 5, each
   [-0], take one update, [-0] and [+0], and target 6, [e], one of [2]. No
   update reaches target 7. A complex number has these values in both parts, or
   in one, the other holding [e] throughout. *)
let neutral =
  let case (d, (combine : Nx.combine), e, parts) =
    let v x =
      match (parts, e) with
      | `Real, F e when is_complex d -> C (x, e)
      | `Imaginary, F e when is_complex d -> C (e, x)
      | _ -> if is_complex d then C (x, x) else F x
    in
    let e = match e with F x -> v x | e -> e in
    let s = [| 2; 8; 3 |] and t = [| 2; 2000; 3 |] in
    let target j =
      match j mod 2000 with
      | 700 -> (4, v (-0.))
      | 1100 -> (5, v 0.)
      | 1500 -> (6, v 2.)
      | j -> (
          match j mod 4 with
          | 0 -> (0, v (if combine = Min then 3. else -3.))
          | 1 -> (1, e)
          | 2 -> (2, e)
          | _ -> (3, if is_floating d then v Float.nan else e))
    in
    let into = [| v 1.5; v 1.5; e; v 1.5; v (-0.); v (-0.); e; v (-0.) |] in
    let element j = into.(j / 3 mod 8) in
    let operands () =
      let update j = snd (target (j / 3)) in
      let pos j = Int64.of_int (fst (target j)) in
      {
        pos = Array.init (numel (drawn Trailing t)) pos;
        into = { view = Plain; values = Array.init (numel s) element };
        updates = { view = Plain; values = Array.init (numel t) update };
      }
    in
    {
      dtype = d;
      combine;
      into_shape = s;
      updates_shape = t;
      positions = Trailing;
      donated = false;
      operands;
    }
  in
  let extremes ?(parts = `Both) d =
    Nx.
      [
        (d, Max, F Float.neg_infinity, parts); (d, Min, F Float.infinity, parts);
      ]
  in
  let sum ?(parts = `Both) d = (d, Nx.Add, F (-0.), parts) in
  let floats =
    Nx.Dtype.
      [ Any Nx.float32; Any Nx.float16; Any Nx.bfloat16; Any Nx.complex64 ]
  in
  let bounded =
    Nx.Dtype.[ Any Nx.float8_e4m3fn; Any Nx.int8; Any Nx.uint8; Any Nx.bool ]
  in
  let bounds d = Nx.[ (d, Max, Least, `Both); (d, Min, Greatest, `Both) ] in
  let one_part parts =
    let d = Nx.Dtype.Any Nx.complex64 in
    sum ~parts d :: extremes ~parts d
  in
  List.map case
    (List.map sum floats
    @ List.concat_map extremes floats
    @ List.concat_map one_part [ `Real; `Imaginary ]
    @ List.concat_map bounds bounded)

let examples =
  List.mapi example
    Nx.Dtype.
      [
        (Any Nx.float32, Set, Full, false, true, 33, 40);
        (Any Nx.float64, Add, Trailing, false, false, 33, 40);
        (Any Nx.float16, Add, Leading, false, true, 33, 40);
        (Any Nx.bfloat16, Add, Transposed, true, false, 33, 40);
        (Any Nx.complex64, Add, Full, true, true, 33, 40);
        (Any Nx.complex64, Max, Trailing, false, false, 33, 40);
        (Any Nx.complex64, Min, Leading, false, true, 33, 40);
        (Any Nx.int8, Set, Transposed, false, false, 33, 40);
        (Any Nx.int32, Max, Full, true, false, 33, 40);
        (Any Nx.uint64, Min, Trailing, false, true, 33, 40);
        (Any Nx.bool, Set, Leading, false, false, 33, 40);
        (Any Nx.bool, Max, Transposed, false, true, 33, 40);
        (Any Nx.float32, Min, Trailing, true, true, 33, 40);
        (Any Nx.bfloat16, Set, Trailing, false, true, 33, 1);
        (Any Nx.int32, Add, Full, false, true, 33, 3);
        (Any Nx.float32, Add, Full, false, false, 17, 2000);
        (Any Nx.float16, Add, Trailing, true, true, 2, 1999);
        (Any Nx.complex64, Max, Leading, false, false, 2, 2001);
        (Any Nx.int32, Set, Transposed, false, true, 17, 2000);
        (Any Nx.uint64, Min, Full, false, false, 1, 1800);
        (Any Nx.bool, Set, Trailing, false, false, 2, 1900);
        (Any Nx.float32, Add, Full, false, false, 200, 2000);
        (Any Nx.int32, Set, Trailing, false, true, 200, 2000);
        (Any Nx.float32, Add, Full, false, false, 1050, 36_000);
        (Any Nx.bfloat16, Add, Trailing, false, false, 1050, 36_000);
        (Any Nx.float32, Add, Full, false, false, 6000, 41_000);
        (Any Nx.int32, Max, Leading, false, false, 6000, 41_000);
      ]
  @ one_signed @ neutral

(* The plan *)

let plan (module S : Nx.Devices) ~p ~n ~q ~k =
  let d = List.hd (Nx.Devices.to_list S.v) in
  let ren = Tolk_engine.renderer d in
  Rune.Lower.scatter_plan ~host:(Rig.runs_on_host d) ren ~p ~n ~q ~k

let cover_plan (module S : Nx.Devices) c =
  let s = c.into_shape and k = c.updates_shape.(1) in
  let n = s.(1) in
  let runs, chunks = plan (module S) ~p:s.(0) ~n ~q:s.(2) ~k in
  let in_chunks = chunks > 1 in
  cover "updates in chunks" in_chunks;
  if not (Rig.runs_on_host (List.hd (Nx.Devices.to_list S.v))) then begin
    cover "chunks, a thread to each position" (in_chunks && runs = n);
    cover "chunks, a thread to several positions" (in_chunks && runs < n)
  end

(* The law *)

(* The value of [p], a float's code or a complex number's part's. *)
let value_of p = Int64.float_of_bits (Int64.of_string ("0x" ^ p))

(* The codes of the parts of [e], a float's or a complex number's code. *)
let parts e = String.split_on_char ',' e

(* Whether codes [k] hold a nonzero value below float32's least normal. *)
let subnormal ((_, c) : codes) =
  let tiny p =
    let x = value_of p in
    x <> 0. && Float.abs x < 0x1p-126
  in
  Array.exists (fun e -> List.exists tiny (parts e)) c

(* [k] with each zero and each value below float32's least normal read as
   [+0]. Where an operand or the result is such a value, a device that
   flushes float32's subnormals gives [±0] or the value, the sign of a zero
   that a flushed operand of an extreme no longer decides. *)
let flushed ((s, c) : codes) : codes =
  let part p = if Float.abs (value_of p) < 0x1p-126 then "0" else p in
  (s, Array.map (fun e -> String.concat "," (List.map part (parts e))) c)

(* The codes [k] of complex numbers, with those that have a NaN part read as one
   NaN where [landed]: which one an extreme gives there is unspecified. *)
let any_nan landed ((s, c) : codes) : codes =
  let is_nan p = Float.is_nan (value_of p) in
  let shown o e =
    if landed.(o) && List.exists is_nan (parts e) then "nan" else e
  in
  (s, Array.mapi shown c)

let check ~flushes (module S : Nx.Devices) c =
  let (Nx.Dtype.Any dt) = c.dtype in
  let { pos; into; updates } = c.operands () in
  List.iter
    (fun k -> cover (combine_name k) (c.combine = k))
    [ Set; Add; Max; Min ];
  cover "a float" (is_floating c.dtype && not (is_complex c.dtype));
  cover "a complex number" (is_complex c.dtype);
  cover "a boolean" (is_bool c.dtype);
  cover "an integer" (not (is_floating c.dtype || is_bool c.dtype));
  cover "a narrow float's add" (is_narrow c.dtype && c.combine = Add);
  List.iter
    (fun k ->
      let complex = is_complex c.dtype && c.combine = k in
      cover ("a complex " ^ combine_name k) complex)
    [ Add; Max; Min ];
  cover "a donated target" c.donated;
  cover "a donated target of a few updates"
    (c.donated && c.updates_shape.(1) < 16);
  cover "an offset view of the updates"
    (match updates.view with Offset _ -> true | _ -> false);
  List.iter
    (fun k -> cover (positions_name k ^ " positions") (c.positions = k))
    [ Full; Trailing; Leading; Transposed ];
  let q = c.into_shape.(2) in
  let trailing = c.positions = Trailing || c.positions = Transposed in
  cover "positions broadcast along the trailing axes" (trailing && q > 1);
  cover "positions not broadcast along the trailing axes"
    ((not trailing) && q > 1);
  cover_plan (module S) c;
  let n = c.into_shape.(1) in
  cover "many updates into few targets" (n <= 20 && c.updates_shape.(1) >= 1800);
  cover "many updates into a thousand targets or more"
    (n >= 1000 && c.updates_shape.(1) >= 34_000);
  let integer = not (is_floating c.dtype || is_bool c.dtype) in
  let one_sign =
    Array.for_all (function F x -> x > 0. | _ -> false) updates.values
    || Array.for_all (function F x -> x < 0. | _ -> false) updates.values
  in
  cover "an integer extreme of updates of one sign into one target"
    (integer && n = 1 && (c.combine = Min || c.combine = Max) && one_sign);
  cover "a position outside the axis"
    (Array.exists (fun p -> p < 0L || p >= Int64.of_int n) pos);
  let t = c.updates_shape in
  let x = make dt c.into_shape into and u = make dt t updates in
  let i = Nx.create Nx.int64 (drawn c.positions t) pos in
  let by combine i u x =
    Nx.scatter ~combine ~axis:1 (shaped c.positions t i) u x
  in
  let f i u x = by c.combine i u x in
  let eager = outcome (fun () -> codes (f i u x)) in
  let relaxed =
    flushes && is_floating c.dtype
    && (subnormal (codes x) || subnormal (codes u)
       || match eager with Value k -> subnormal k | Raised _ -> false)
  in
  let any_nan =
    if not (is_complex c.dtype && (c.combine = Max || c.combine = Min)) then
      Fun.id
    else
      let ones = Nx.full Nx.bool t true in
      any_nan (Nx.to_array (by Set i ones (Nx.zeros Nx.bool c.into_shape)))
  in
  let settled = function
    | Value k -> Value (any_nan (if relaxed then flushed k else k))
    | Raised _ as o -> o
  in
  let put y = Nx.place S.on y in
  let x = if c.donated then Nx.donate (put (Nx.copy x)) else put x in
  let refused = match eager with Raised _ -> true | Value _ -> false in
  Batch.check ~alone:refused
    (Batch.call
       Nx.Ptree.(triple tensor tensor tensor)
       (put i, put u, x)
       Nx.Ptree.tensor
       (fun (i, u, x) -> f i u x)
       (fun y -> codes (Nx.place Nx.Host.on y)))
    (fun y -> equal (outcome_t codes_t) (settled eager) (settled (outcome y)))

let laws ?(flushes = false) (module S : Nx.Devices) cs =
  Batch.checks (List.map (check ~flushes (module S)) cs)

let law ?flushes s c = laws ?flushes s [ c ]
