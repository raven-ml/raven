(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Gathers, scatters, folds, assemblies and sorts lowered, against nx's eager
   result on the same operands: bit for bit where the lowering moves elements
   or computes exactly, within the bound Lower_index states elsewhere. *)

open Windtrap
module D = Nx_array.Dtype
module P = Nx.Prim
module K = Nx_kernel

(* Elements

   A case's elements are int64 raws: a float's bits, an integer's value modulo
   its width, a boolean's low bit, and a complex number's two parts as float64
   bits. *)

let numel s = Array.fold_left ( * ) 1 s

let format (type s) (dt : (float, s) D.t) =
  match dt with
  | D.Float64 -> (11, 52)
  | D.Float32 -> (8, 23)
  | D.Float16 -> (5, 10)
  | D.Bfloat16 -> (8, 7)
  | D.Float8_e4m3fn -> (4, 3)
  | D.Float8_e5m2 -> (5, 2)
  | D.Float4_e2m1fn -> (2, 1)

let width (type v s) (dt : (v, s) D.t) =
  match dt with
  | D.Int64 | D.Uint64 -> 64
  | D.Int32 | D.Uint32 -> 32
  | D.Int16 | D.Uint16 -> 16
  | D.Int8 | D.Uint8 -> 8
  | D.Int4 | D.Uint4 -> 4
  | _ -> 1

let low w r = Int64.to_int r land ((1 lsl w) - 1)

let signed w r =
  let v = low w r in
  if v >= 1 lsl (w - 1) then v - (1 lsl w) else v

let complex raws n =
  let part i = Int64.float_of_bits raws.(i) in
  Array.init n (fun i -> { Complex.re = part (2 * i); im = part ((2 * i) + 1) })

let value (type v s) (dt : (v, s) D.t) shape (raws : int64 array) :
    (v, s, Nx.host) Nx.t =
  let ints : type w r. (w, r) D.t -> (int64 -> w) -> (w, r, Nx.host) Nx.t =
   fun d f -> Nx.create d shape (Array.map f raws)
  in
  match dt with
  | D.Float64 -> Nx.bitcast dt (ints D.Int64 Fun.id)
  | D.Float32 -> Nx.bitcast dt (ints D.Int32 Int64.to_int32)
  | D.Float16 | D.Bfloat16 -> Nx.bitcast dt (ints D.Uint16 (low 16))
  | D.Float8_e4m3fn | D.Float8_e5m2 -> Nx.bitcast dt (ints D.Uint8 (low 8))
  | D.Float4_e2m1fn -> Nx.bitcast dt (ints D.Uint4 (low 4))
  | D.Int64 -> ints dt Fun.id
  | D.Uint64 -> ints dt Fun.id
  | D.Int32 -> ints dt Int64.to_int32
  | D.Uint32 -> ints dt Int64.to_int32
  | D.Int16 -> ints dt (signed 16)
  | D.Uint16 -> ints dt (low 16)
  | D.Int8 -> ints dt (signed 8)
  | D.Uint8 -> ints dt (low 8)
  | D.Int4 -> ints dt (signed 4)
  | D.Uint4 -> ints dt (low 4)
  | D.Bool -> ints dt (fun r -> Int64.logand r 1L = 1L)
  | D.Bit -> ints dt (fun r -> Int64.logand r 1L = 1L)
  | D.Complex128 -> Nx.create dt shape (complex raws (numel shape))
  | D.Complex64 -> Nx.create dt shape (complex raws (numel shape))

let raws_of (D.Any dt) n = if D.is D.Complex dt then 2 * n else n
let name (D.Any d) = D.name d
let is_float (D.Any d) = D.is D.Float d
let is_complex (D.Any d) = D.is D.Complex d
let is_bool (D.Any d) = D.is D.Boolean d
let is_narrow (D.Any d) = D.is D.Float d && D.bits d < 32

(* Float classes *)

type cls = Number | Zero | Inf | Nan | Subnormal

let float_class (type s) (dt : (float, s) D.t) r =
  let e, f = format dt in
  let ex = low e (Int64.shift_right_logical r f) in
  let fr = Int64.logand r (Int64.pred (Int64.shift_left 1L f)) in
  let top = (1 lsl e) - 1 in
  let zero () = if fr = 0L then Zero else Subnormal in
  match dt with
  | D.Float4_e2m1fn -> if ex = 0 then zero () else Number
  | D.Float8_e4m3fn ->
      if ex = top && fr = 7L then Nan else if ex = 0 then zero () else Number
  | _ ->
      if ex = top then if fr = 0L then Inf else Nan
      else if ex = 0 then zero ()
      else Number

let negative (type s) (dt : (float, s) D.t) r =
  let e, f = format dt in
  Int64.logand r (Int64.shift_left 1L (e + f)) <> 0L

(* The classes of a case's float raws, a complex one's parts as float64. *)
let classes (D.Any dt) raws =
  let of_ f = Array.to_list (Array.map f raws) in
  match D.kind dt with
  | D.Float -> of_ (fun r -> (float_class dt r, negative dt r))
  | D.Complex ->
      of_ (fun r -> (float_class D.Float64 r, negative D.Float64 r))
  | _ -> []

let cover_floats d raws =
  let cs = classes d raws in
  cover "a NaN" (List.exists (fun (c, _) -> c = Nan) cs);
  cover "both zeros"
    (List.mem (Zero, true) cs && List.mem (Zero, false) cs);
  cover "an infinity" (List.exists (fun (c, _) -> c = Inf) cs)

(* Generators *)

let among xs = Gen.one_of (List.map Gen.constant xs)

(* A float of [dt] within [2^±4], with zeros, infinities and NaNs of any sign
   and payload, and subnormals. *)
let float_raw (type s) (dt : (float, s) D.t) =
  let open Gen in
  let e, f = format dt in
  let bias = (1 lsl (e - 1)) - 1 and top = (1 lsl e) - 1 in
  let mask = Int64.pred (Int64.shift_left 1L f) in
  let field sign ex fr =
    let s = if sign then Int64.shift_left 1L (e + f) else 0L in
    Int64.(logor s (logor (shift_left (of_int ex) f) fr))
  in
  let* cls =
    frequency
      [
        (10, constant Number);
        (3, constant Zero);
        (1, constant Inf);
        (2, constant Nan);
        (1, constant Subnormal);
      ]
  in
  let* sign = bool in
  let* ex = int_range (max 1 (bias - 4)) (min (top - 1) (bias + 4)) in
  let+ fr = map (Int64.logand mask) int64 in
  let some fr = if fr = 0L then 1L else fr in
  match (cls, dt) with
  | Number, _ | (Inf | Nan), D.Float4_e2m1fn | Inf, D.Float8_e4m3fn ->
      field sign ex fr
  | Zero, _ -> field sign 0 0L
  | Subnormal, _ -> field sign 0 (some fr)
  | Inf, _ -> field sign top 0L
  | Nan, D.Float8_e4m3fn -> field sign top mask
  | Nan, _ -> field sign top (some fr)

let int_raw (type v s) (dt : (v, s) D.t) =
  let open Gen in
  let w = width dt in
  let lo, hi =
    match (w, D.is D.Signed dt) with
    | 64, true -> (Int64.min_int, Int64.max_int)
    | 64, false -> (0L, -1L)
    | w, true ->
        (Int64.of_int (-(1 lsl (w - 1))), Int64.of_int ((1 lsl (w - 1)) - 1))
    | w, false -> (0L, Int64.of_int ((1 lsl w) - 1))
  in
  if w = 1 then map Int64.of_int (int_range 0 1)
  else
    frequency
      [
        (1, among [ lo; hi ]);
        (3, map Int64.of_int (int_range (-3) 3));
        (1, int64);
      ]

let raw (D.Any dt) =
  match D.kind dt with
  | D.Float -> float_raw dt
  | D.Complex -> float_raw D.Float64
  | _ -> int_raw dt

(* [raws d n] draws the raws of [n] elements of [d], from a pool of three raws
   half the time, so that equal elements are frequent. *)
let raws d n =
  let open Gen in
  let n = raws_of d n in
  let* pooled = bool in
  if not pooled then array ~size:(constant n) (raw d)
  else
    let* pool = list ~size:(constant 3) (raw d) in
    array ~size:(constant n) (among pool)

(* [redrawn examples data] draws a case of the form of one of [examples], each
   as likely, its elements drawn by [data]: a run lowers and compiles each form
   once and draws its cases' elements anew. *)
let redrawn examples data = Gen.bind (among examples) data

(* Views *)

type view = Plain | Transposed | Flipped | Broadcast

let views = [ Plain; Transposed; Flipped; Broadcast ]

let view_name = function
  | Plain -> "plain"
  | Transposed -> "transposed"
  | Flipped -> "flipped"
  | Broadcast -> "broadcast"

(* The shape of the array a view of shape [s] reads. *)
let base view s =
  match view with
  | Plain | Flipped -> s
  | Transposed -> Array.of_list (List.rev (Array.to_list s))
  | Broadcast -> Array.mapi (fun i n -> if i = 0 then 1 else n) s

let viewed view s x =
  match view with
  | Plain -> x
  | Transposed -> Nx.transpose x
  | Flipped -> Nx.flip x
  | Broadcast -> Nx.broadcast_to s x

let operand (type v s) (dt : (v, s) D.t) view s raws : (v, s, Nx.host) Nx.t =
  viewed view s (value dt (base view s) raws)

let operand_gen d view s = raws d (numel (base view s))

(* [computed x] is [x] where its index's first coordinate is below its last,
   [x] flipped elsewhere: a value of [x]'s elements that a kernel computes. *)
let computed (type v s) (x : (v, s, _) Nx.t) =
  let dt = Nx.dtype x and s = Nx.shape x in
  let r = Array.length s in
  let prog =
    K.Prog.v
      ~ins:(Iarray.of_list [ D.Any dt; D.Any dt ])
      (Iarray.of_list
         K.Prog.
           [
             In 0;
             In 1;
             Coord 0;
             Coord (r - 1);
             Op2 (Compare Less, 2, 3);
             Op3 (Where, 4, 0, 1);
           ])
      ~outs:(Iarray.of_list [ 5 ])
  in
  let y, () =
    P.eval ~by:"t"
      (P.Map
         {
           layout = Nx_array.Layout.contiguous (Iarray.of_array s);
           prog;
           outs = [ dt ];
           loads = Iarray.of_list [ P.Plain x; P.Plain (Nx.flip x) ];
           at = None;
         })
  in
  y

(* Comparisons *)

let hex dt v =
  let b = K.Prog.bits dt v in
  let n = String.length b in
  String.concat ""
    (List.init n (fun i -> Printf.sprintf "%02x" (Char.code b.[n - 1 - i])))

let bits_of it f =
  let shown xs = Array.map (hex it) xs in
  (shown (Nx.to_array (f ())), shown (Lowered.run f))

(* [exact dt op] is the bits of each element of [op ()], eager's then the
   lowered graph's. A float of fewer than 64 bits is read through a bitcast to
   an integer of its width: reading it as an OCaml float quiets a signalling
   NaN. The bitcast is in the lowered graph, so it ends in an integer store:
   a lowering that quieted a NaN only when it stores a float would pass. *)
type read = Read : ('w, 'r) D.t * (unit -> ('w, 'r, Nx.host) Nx.t) -> read

(* [read dt op] is the dtype [exact] reads [op]'s elements as, and the graph
   that reads them. *)
let read (type v s) (dt : (v, s) D.t) (op : unit -> (v, s, Nx.host) Nx.t) =
  let as_ it = Read (it, fun () -> Nx.bitcast it (op ())) in
  match dt with
  | D.Float32 -> as_ D.Int32
  | D.Complex64 -> as_ D.Int64
  | D.Float16 | D.Bfloat16 -> as_ D.Uint16
  | D.Float8_e4m3fn | D.Float8_e5m2 -> as_ D.Uint8
  | _ -> Read (dt, op)

let exact dt op =
  let (Read (it, f)) = read dt op in
  bits_of it f

(* The graph [exact dt op] computes. *)
let exact_graph dt op =
  let (Read (_, f)) = read dt op in
  Lowered.One f

let same_bits dt op =
  let e, l = exact dt op in
  equal (array string) e l

(* [exact_pair dt op] is [exact] of [op]'s first result, eager's then the
   lowered graph's, and its second result, eager's then the lowered graph's,
   computed by one graph. *)
type ('b, 't) pair =
  | Pair :
      ('w, 'r) D.t * (unit -> ('w, 'r, Nx.host) Nx.t * ('b, 't, Nx.host) Nx.t)
      -> ('b, 't) pair

(* [pair dt op] is the dtype [exact_pair] reads [op]'s first result as, and the
   graph that reads both. *)
let pair (type v s b t) (dt : (v, s) D.t)
    (op : unit -> (v, s, Nx.host) Nx.t * (b, t, Nx.host) Nx.t) =
  let as_ (type w r) (it : (w, r) D.t)
      (cast : (v, s, Nx.host) Nx.t -> (w, r, Nx.host) Nx.t) =
    Pair
      ( it,
        fun () ->
          let y, z = op () in
          (cast y, z) )
  in
  match dt with
  | D.Float32 -> as_ D.Int32 (Nx.bitcast D.Int32)
  | D.Complex64 -> as_ D.Int64 (Nx.bitcast D.Int64)
  | D.Float16 | D.Bfloat16 -> as_ D.Uint16 (Nx.bitcast D.Uint16)
  | D.Float8_e4m3fn | D.Float8_e5m2 -> as_ D.Uint8 (Nx.bitcast D.Uint8)
  | _ -> as_ dt Fun.id

let exact_pair dt op =
  let (Pair (it, both)) = pair dt op in
  let bits = Lowered.run (fun () -> fst (both ()))
  and second = Lowered.run (fun () -> snd (both ())) in
  let y, z = both () in
  let shown xs = Array.map (hex it) xs in
  ((shown (Nx.to_array y), shown bits), (Nx.to_array z, second))

(* The graphs [exact_pair dt op] computes, one a result. *)
let pair_graphs dt op =
  let (Pair (_, both)) = pair dt op in
  Lowered.[ One (fun () -> fst (both ())); One (fun () -> snd (both ())) ]

(* [nan_of dt h] is whether the bits [h] of a float of [dt], as [exact] shows
   them, are a NaN, and whether a signalling one: its fraction's top bit
   clear. *)
let nan_of (type s) (dt : (float, s) D.t) h =
  let r = Int64.of_string ("0x" ^ h) and _, f = format dt in
  let quiet = Int64.logand r (Int64.shift_left 1L (f - 1)) <> 0L in
  match (float_class dt r, dt) with
  | Nan, D.Float8_e4m3fn -> Some `Quiet
  | Nan, _ -> Some (if quiet then `Quiet else `Signalling)
  | _ -> None

(* The NaNs among the parts of the element of [dt] whose bits are [h]. *)
let nans (type v s) (dt : (v, s) D.t) h =
  let halves f =
    let w = String.length h / 2 in
    List.filter_map (nan_of f) [ String.sub h 0 w; String.sub h w w ]
  in
  match (dt, D.kind dt) with
  | D.Complex64, _ -> halves D.Float32
  | D.Complex128, _ -> halves D.Float64
  | _, D.Float -> Option.to_list (nan_of dt h)
  | _ -> []

let is_nan (type v s) (dt : (v, s) D.t) (v : v) =
  match D.kind dt with
  | D.Float -> Float.is_nan v
  | D.Complex -> Float.is_nan v.Complex.re || Float.is_nan v.im
  | _ -> false

let float_kind x =
  if Float.is_nan x then "nan"
  else if x = Float.infinity then "+inf"
  else if x = Float.neg_infinity then "-inf"
  else if x = 0. && Float.sign_bit x then "-0"
  else if x = 0. then "+0"
  else "number"

(* [near ~bound e l] checks [l] against [e]: a NaN where [e] is one, the same
   infinity, the same zero, and otherwise within [bound], inclusive. *)
let near ~bound e l =
  let msg = Printf.sprintf "%h against %h" e l in
  let k = float_kind e and kl = float_kind l in
  let number k = k = "number" || k = "+0" || k = "-0" in
  if not (number k && number kl && (k = "number" || kl = "number")) then
    equal ~msg string k kl
  else less ~msg float_exact ~than:(Float.succ bound) (Float.abs (e -. l))

(* [γ(k) = k u / (1 - k u)] for the carrier's unit roundoff [u]. *)
let gamma (D.Any dt) k =
  let u =
    match dt with
    | D.Float64 | D.Complex128 -> Float.ldexp 1. (-53)
    | _ -> Float.ldexp 1. (-24)
  in
  let k = Float.of_int (max 0 k) in
  k *. u /. (1. -. (k *. u))

(* A narrow float's result rounds once more on each side: its unit roundoff
   of each and half a subnormal step. *)
let rounding (type s) (dt : (float, s) D.t) e l =
  match dt with
  | D.Float64 | D.Float32 -> 0.
  | _ ->
      let ex, f = format dt in
      let tiny = Float.ldexp 1. (2 - (1 lsl (ex - 1)) - f) in
      (Float.ldexp 1. (-(f + 1)) *. (Float.abs e +. Float.abs l)) +. tiny

(* The float or complex elements [xs] of [dt] as float arrays: [[xs]], or their
   real parts then their imaginary parts. *)
let parts (type v s) (dt : (v, s) D.t) (xs : v array) : float array list =
  match D.kind dt with
  | D.Float -> [ xs ]
  | D.Complex ->
      [
        Array.map (fun z -> z.Complex.re) xs;
        Array.map (fun z -> z.Complex.im) xs;
      ]
  | _ -> invalid_arg "parts: not a float"

let parts64 (type v s) (x : (v, s, Nx.host) Nx.t) =
  match D.kind (Nx.dtype x) with
  | D.Float -> [ Nx.to_array (Nx.cast D.Float64 x) ]
  | D.Complex ->
      [ Nx.to_array (Nx.real D.Float64 x); Nx.to_array (Nx.imag D.Float64 x) ]
  | _ -> invalid_arg "parts64: not a float"

let rounding_of (type v s) (dt : (v, s) D.t) =
  match D.kind dt with D.Float -> rounding dt | _ -> fun _ _ -> 0.

(* [sums dt ~mags ~terms e l] checks each part of the eager and the lowered
   float sums [e] and [l] against each other, for elements of [n + 1] terms,
   [n] in [terms], whose magnitudes sum to [m], each part's in [mags]: the
   lowered sum is within [γ(n) m] of the exact sum and eager's within
   [γ(n + 1) m]. *)
let sums (type v s) (dt : (v, s) D.t) ~mags ~terms (e : v array) (l : v array)
    =
  let round = rounding_of dt in
  let g n = gamma (D.Any dt) n in
  List.iter2
    (fun (e, l) mags ->
      Array.iteri
        (fun o e ->
          let l = l.(o) in
          let n = terms.(o) in
          let bound = ((g n +. g (n + 1)) *. mags.(o)) +. round e l in
          near ~bound e l)
        e)
    (List.combine (parts dt e) (parts dt l))
    mags

let ints s = String.concat ";" (List.map string_of_int (Array.to_list s))

let raws_text a =
  String.concat ";" (Array.to_list (Array.map (Printf.sprintf "%Lx") a))

let dtype_covers ?(booleans = true) d =
  cover "a float" (is_float d);
  cover "a complex number" (is_complex d);
  if booleans then cover "a boolean" (is_bool d);
  cover "an integer" (not (is_float d || is_complex d || is_bool d))

(* Positions

   A position along an axis of [n] elements: inside it, its neighbours outside
   it, or an int64 extreme. *)

let position n =
  let n = Int64.of_int n in
  Gen.frequency
    [
      (8, Gen.map Int64.of_int (Gen.int_range 0 (max 0 (Int64.to_int n - 1))));
      (2, among [ -1L; n; Int64.add n 1L ]);
      (1, among [ Int64.min_int; Int64.max_int ]);
    ]

let positions n m = Gen.array ~size:(Gen.constant m) (position n)
let outside n p = p < 0L || p >= Int64.of_int n

(* Examples

   Every run takes one example of each dtype, its elements cycling through
   [specials]: both zeros, NaNs of both signs, a signalling one among them,
   infinities, numbers and their repeats; an integer's extremes. *)

let float_specials (type s) (dt : (float, s) D.t) =
  let e, f = format dt in
  let top = (1 lsl e) - 1 and bias = (1 lsl (e - 1)) - 1 in
  let mask = Int64.pred (Int64.shift_left 1L f) in
  let field sign ex fr =
    let s = if sign then Int64.shift_left 1L (e + f) else 0L in
    Int64.(logor s (logor (shift_left (of_int ex) f) fr))
  in
  let nan sign fr =
    match dt with
    | D.Float8_e4m3fn -> field sign top mask
    | D.Float4_e2m1fn -> field sign top 1L
    | _ -> field sign top fr
  in
  let quiet = Int64.logor (Int64.shift_left 1L (f - 1)) 1L in
  let one = field false bias 0L in
  [
    field false 0 0L;
    field true 0 0L;
    one;
    nan false 1L;
    field true bias 1L;
    field false top 0L;
    field true top 0L;
    nan true quiet;
    one;
    field true 0 0L;
  ]

(* The least and the greatest raw of the integer dtype [dt]. *)
let int_ends (type v s) (dt : (v, s) D.t) =
  match (width dt, D.is D.Signed dt) with
  | 64, true -> (Int64.min_int, Int64.max_int)
  | 64, false -> (0L, -1L)
  | w, true ->
      (Int64.of_int (-(1 lsl (w - 1))), Int64.of_int ((1 lsl (w - 1)) - 1))
  | w, false -> (0L, Int64.of_int ((1 lsl w) - 1))

let specials (D.Any dt as d) =
  match D.kind dt with
  | D.Float -> float_specials dt
  | D.Complex ->
      let b = Int64.bits_of_float in
      List.concat_map
        (fun (re, im) -> [ b re; b im ])
        [
          (1., 2.);
          (1., 2.);
          (-0., 0.);
          (0., -0.);
          (Float.nan, 0.);
          (Float.infinity, 1.);
          (1., Int64.float_of_bits 0xfff4000000000001L);
          (Float.neg_infinity, -0.);
        ]
  | _ when is_bool d -> [ 0L; 1L; 1L; 0L ]
  | _ ->
      let lo, hi = int_ends dt in
      [ lo; hi; 0L; 1L; -1L; 0L ]

(* The raws of [n] elements of [d], cycling through its specials from [i]. *)
let cycled ?(i = 0) d n =
  let sp = Array.of_list (specials d) in
  Array.init (raws_of d n) (fun j -> sp.((i + j) mod Array.length sp))

(* Positions along an axis of [n], with repeats and three outside it. *)
let example_positions n m =
  let ps =
    Int64.
      [| 0L; 0L; 2L; -1L; of_int n; 1L; max_int; of_int (n - 1) |]
  in
  Array.init m (fun j -> ps.(j mod Array.length ps))

(* Gathers *)

type gather = {
  g_dt : D.any;
  g_shape : int array;
  g_view : view;
  g_axis : int;
  g_idx : int array;  (** The positions' shape. *)
  g_pos : int64 array;
  g_raws : int64 array;
  g_computed : bool;  (** Whether a kernel computes the operand. *)
}

let pp_gather ppf c =
  Format.fprintf ppf "%s [%s] %s%s axis %d idx [%s] pos [%s] raws [%s]"
    (name c.g_dt) (ints c.g_shape) (view_name c.g_view)
    (if c.g_computed then " computed" else "")
    c.g_axis
    (ints c.g_idx) (raws_text c.g_pos) (raws_text c.g_raws)

(* A gather of the form of [c], its positions and elements drawn. *)
let gather_data c =
  let open Gen in
  let* pos = positions c.g_shape.(c.g_axis) (numel c.g_idx) in
  let+ raws = operand_gen c.g_dt c.g_view c.g_shape in
  { c with g_pos = pos; g_raws = raws }

let gather_example i d s axis m =
  let t = Array.mapi (fun j n -> if j = axis then m else n) s in
  let view = List.nth views (i mod 4) in
  {
    g_dt = d;
    g_shape = s;
    g_view = view;
    g_axis = axis;
    g_idx = t;
    g_pos = example_positions s.(axis) (numel t);
    g_raws = cycled ~i d (numel (base view s));
    g_computed = i mod 3 = 1;
  }

let gather_examples =
  gather_example 0 (D.Any D.Float32) [| 3; 4 |] 1 0
  :: gather_example 0 (D.Any D.Float32) [| 1 |] 0 1
  :: gather_example 2 (D.Any D.Int16) [| 2; 3; 2 |] 1 3
  :: gather_example 3 (D.Any D.Float16) [| 0; 3 |] 1 2
  :: gather_example 1 (D.Any D.Uint8) [| 5 |] 0 4
  :: List.mapi (fun i d -> gather_example i d [| 3; 4 |] (i mod 2) 5) D.all

(* The gather of [c]. *)
let gather_op (type v s) (dt : (v, s) D.t) c =
  let x = operand dt c.g_view c.g_shape c.g_raws in
  let idx = Nx.create D.Int64 c.g_idx c.g_pos in
  fun () ->
    let x = if c.g_computed then computed x else x in
    P.eval ~by:"t" (P.Gather { axis = c.g_axis; idx; x })

let gathers =
  let graphs c =
    let (D.Any dt) = c.g_dt in
    [ exact_graph dt (gather_op dt c) ]
  in
  prop ~count:40 ~examples:gather_examples "gathers give eager's bits"
    (Gen.with_pp pp_gather (redrawn gather_examples gather_data))
    (Lowered.primed graphs gather_examples (fun c ->
         let (D.Any dt) = c.g_dt in
         dtype_covers c.g_dt;
         cover_floats c.g_dt c.g_raws;
         cover "a strided or broadcast view" (c.g_view <> Plain);
         cover "a computed operand" c.g_computed;
         cover "a position outside the axis"
           (Array.exists (outside c.g_shape.(c.g_axis)) c.g_pos);
         cover "an empty result" (numel c.g_idx = 0);
         cover "a one-element result" (numel c.g_idx = 1);
         same_bits dt (gather_op dt c)))

(* Scatters *)

type scatter = {
  s_dt : D.any;
  s_combine : K.combine;
  s_unique : bool;
  s_shape : int array;
  s_view : view;
  s_axis : int;
  s_idx : int array;
  s_pos : int64 array;
  s_into : int64 array;
  s_updates : int64 array;
}

let combine_name : K.combine -> string = function
  | Set -> "set"
  | Add -> "add"
  | Max -> "max"
  | Min -> "min"

let pp_scatter ppf c =
  Format.fprintf ppf
    "%s %s%s [%s] %s axis %d idx [%s] pos [%s] into [%s] updates [%s]"
    (combine_name c.s_combine) (name c.s_dt)
    (if c.s_unique then " unique" else "")
    (ints c.s_shape) (view_name c.s_view) c.s_axis (ints c.s_idx)
    (raws_text c.s_pos) (raws_text c.s_into) (raws_text c.s_updates)

(* [distinct n t axis pos] is [pos] with each position inside the axis that an
   earlier update of its slice holds moved outside it. *)
let distinct n t axis pos =
  let pos = Array.copy pos in
  let k = t.(axis) in
  let inner = numel (Array.sub t (axis + 1) (Array.length t - axis - 1)) in
  for o = 0 to (Array.length pos / max 1 (k * inner)) - 1 do
    for i = 0 to inner - 1 do
      let seen = Hashtbl.create 8 in
      for a = 0 to k - 1 do
        let j = (((o * k) + a) * inner) + i in
        let p = pos.(j) in
        if not (outside n p) then
          if Hashtbl.mem seen p then pos.(j) <- Int64.of_int (n + a)
          else Hashtbl.add seen p ()
      done
    done
  done;
  pos

let few_targets = 20

let host_renderer =
  lazy
    (Rune_support.Compiled.here ();
     Tolk_engine.renderer Rig.host)

(* A scatter of the form of [c], its positions, target and updates drawn; a
   unique scatter's positions made distinct. *)
let scatter_data c =
  let open Gen in
  let n = c.s_shape.(c.s_axis) in
  let* pos = positions n (numel c.s_idx) in
  let pos = if c.s_unique then distinct n c.s_idx c.s_axis pos else pos in
  let* into = operand_gen c.s_dt c.s_view c.s_shape in
  let+ updates = raws c.s_dt (numel c.s_idx) in
  { c with s_pos = pos; s_into = into; s_updates = updates }

(* [landings c f] applies [f j o] to each update [j] of [c] that lands, [o] the
   element of the result it lands on. *)
let landings c f =
  let s = c.s_shape and t = c.s_idx and axis = c.s_axis in
  let n = s.(axis) and k = t.(axis) in
  let inner = numel (Array.sub t (axis + 1) (Array.length t - axis - 1)) in
  Array.iteri
    (fun j p ->
      if not (outside n p) then
        let o = j / (k * inner) and i = j mod inner in
        f j ((((o * n) + Int64.to_int p) * inner) + i))
    c.s_pos

(* The number of updates of [c] that land on each element of its result. *)
let landed c =
  let count = Array.make (numel c.s_shape) 0 in
  landings c (fun _ o -> count.(o) <- count.(o) + 1);
  count

let collide c = Array.exists (fun m -> m > 1) (landed c)

(* [untouched c (e, l)] is the bits [e] and [l] where no update of [c]
   lands. *)
let untouched c (e, l) =
  let count = landed c in
  let keep a = List.filteri (fun o _ -> count.(o) = 0) (Array.to_list a) in
  (keep e, keep l)

let cover_untouched c (e, _) =
  let (D.Any dt) = c.s_dt in
  let count = landed c in
  cover "a signalling NaN where no update lands"
    (List.exists
       (fun o -> count.(o) = 0 && List.mem `Signalling (nans dt e.(o)))
       (List.init (Array.length e) Fun.id))

let scattered (type v s) (dt : (v, s) D.t) c =
  let into = operand dt c.s_view c.s_shape c.s_into in
  let updates = value dt c.s_idx c.s_updates in
  let idx = Nx.create D.Int64 c.s_idx c.s_pos in
  let op () =
    P.eval ~by:"t"
      (P.Scatter
         {
           combine = c.s_combine;
           unique = c.s_unique;
           axis = c.s_axis;
           idx;
           updates;
           into;
         })
  in
  (into, updates, op)

(* Whether the host's plan, which Lowered compiles for, takes [c]'s updates in
   chunks. *)
let chunked c =
  let s = c.s_shape and axis = c.s_axis in
  let n = s.(axis) and k = c.s_idx.(axis) in
  let p = numel (Array.sub s 0 axis) in
  let q = numel (Array.sub s (axis + 1) (Array.length s - axis - 1)) in
  let plan = Rune.Lower.scatter_plan ~host:true (Lazy.force host_renderer) in
  numel c.s_idx > 0 && n * p * q > 0 && snd (plan ~p ~n ~q ~k) > 1

let cover_scatter ?booleans c =
  dtype_covers ?booleans c.s_dt;
  cover_floats c.s_dt (Array.append c.s_into c.s_updates);
  cover "a strided or broadcast view" (c.s_view <> Plain);
  cover "a position outside the axis"
    (Array.exists (outside c.s_shape.(c.s_axis)) c.s_pos);
  cover "two updates on one element" (collide c);
  cover "unique" c.s_unique;
  cover "no update" (numel c.s_idx = 0);
  let n = c.s_shape.(c.s_axis) and k = c.s_idx.(c.s_axis) in
  let some = numel c.s_idx > 0 in
  cover "one target" (n = 1 && some);
  cover "one or two targets under many updates" (n <= 2 && k >= 1800 && some);
  cover "17 to 20 targets under many updates"
    (n >= 17 && n <= few_targets && k >= 1800 && some);
  cover "updates taken in chunks" (chunked c);
  cover "an axis between two others, past 32 positions and updates"
    (c.s_axis > 0
    && c.s_axis < Array.length c.s_shape - 1
    && n > 32 && k > 32 && some)

let scatter_example ?(s = [| 3; 4 |]) ?axis ?(m = 6) i d combine =
  let axis = Option.value axis ~default:(i mod 2) in
  let t = Array.mapi (fun j n -> if j = axis then m else n) s in
  let unique = i mod 4 = 1 in
  let pos = example_positions s.(axis) (numel t) in
  let view = List.nth views (i mod 4) in
  {
    s_dt = d;
    s_combine = combine;
    s_unique = unique;
    s_shape = s;
    s_view = view;
    s_axis = axis;
    s_idx = t;
    s_pos = (if unique then distinct s.(axis) t axis pos else pos);
    s_into = cycled ~i d (numel (base view s));
    s_updates = cycled ~i:(i + 3) d (numel t);
  }

(* A float32 target of both zeros, a signalling NaN and a number, under [-0]
   updates: two on the [-0], two on the [+0], none on the others. *)
let zero_example combine =
  {
    s_dt = D.Any D.Float32;
    s_combine = combine;
    s_unique = false;
    s_shape = [| 4 |];
    s_view = Plain;
    s_axis = 0;
    s_idx = [| 4 |];
    s_pos = [| 0L; 0L; 1L; 1L |];
    s_into = [| 0x80000000L; 0L; 0x7f800001L; 0x3f800000L |];
    s_updates = Array.make 4 0x80000000L;
  }

(* Each dtype, the combines in turn, an example without updates, one of zeros
   for each combine, and two along the axis of a shape of three and of one. *)
let scatter_examples dts combines =
  let none = scatter_example 1 (List.hd dts) (List.hd combines) in
  let last = List.nth dts (List.length dts - 1) in
  { none with s_idx = [| 3; 0 |]; s_pos = [||]; s_updates = [||] }
  :: scatter_example ~s:[| 2; 3; 2 |] ~axis:2 ~m:4 2 last (List.hd combines)
  :: scatter_example ~s:[| 5 |] ~axis:0 ~m:3 1 (List.nth dts 2)
       (List.nth combines (1 mod List.length combines))
  :: List.map zero_example combines
  @ List.mapi
      (fun i d ->
        scatter_example i d (List.nth combines (i mod List.length combines)))
      dts

(* The graph [exact] computes of [c]'s scatter, and where [own] and the scatter
   is a float's or a complex number's, the scatter's own. *)
let scatter_graphs ~own c =
  let (D.Any dt) = c.s_dt in
  let _, _, op = scattered dt c in
  let floats = is_float c.s_dt || is_complex c.s_dt in
  exact_graph dt op :: (if own && floats then [ Lowered.One op ] else [])

let moved combines c =
  let (D.Any dt) = c.s_dt in
  cover_scatter c;
  List.iter (fun k -> cover (combine_name k) (c.s_combine = k)) combines;
  let _, _, op = scattered dt c in
  let e, l = exact dt op in
  cover_untouched c (e, l);
  (* A NaN where an update lands under Max or Min may be any NaN. *)
  let count = landed c in
  let shown o h =
    if c.s_combine <> Set && count.(o) > 0 && nans dt h <> [] then "nan"
    else h
  in
  equal (array string) (Array.mapi shown e) (Array.mapi shown l)

(* Each dtype along an axis between two others of 33 positions under 40 updates,
   and into 2 positions under 1900, the combines in turn; a float32 target of
   both zeros and a signalling NaN under [-0] updates, all on its first two
   elements, 40 of them and 1900, and of 20 positions under 1900, for each
   combine; a target of one element, a signalling NaN, under 6 updates and under
   1900; and a target without elements. *)
let kind_examples dts combines =
  let example ~n ~k i d =
    let s = [| 2; n; 3 |] and t = [| 2; k; 3 |] in
    let view = List.nth views (i mod 4) in
    {
      s_dt = d;
      s_combine = List.nth combines (i mod List.length combines);
      s_unique = false;
      s_shape = s;
      s_view = view;
      s_axis = 1;
      s_idx = t;
      s_pos = example_positions n (numel t);
      s_into = cycled ~i d (numel (base view s));
      s_updates = cycled ~i:(i + 3) d (numel t);
    }
  in
  let zeros ~n ~k combine =
    let z = zero_example combine in
    let into = Array.make n 0x3f800000L in
    into.(0) <- 0x80000000L;
    into.(1) <- 0L;
    into.(2) <- 0x7f800001L;
    {
      z with
      s_shape = [| n |];
      s_idx = [| k |];
      s_pos = Array.init k (fun j -> Int64.of_int (j mod 2));
      s_into = into;
      s_updates = Array.make k 0x80000000L;
    }
  in
  let none =
    let e = example ~n:33 ~k:40 0 (List.hd dts) in
    {
      e with
      s_shape = [| 0; 33; 3 |];
      s_view = Plain;
      s_idx = [| 0; 40; 3 |];
      s_pos = [||];
      s_into = [||];
      s_updates = [||];
    }
  in
  let one =
    {
      (zero_example (List.hd combines)) with
      s_shape = [| 1 |];
      s_idx = [| 6 |];
      s_pos = example_positions 1 6;
      s_into = [| 0x7f800001L |];
      s_updates = Array.make 6 0x80000000L;
    }
  in
  let many =
    {
      one with
      s_idx = [| 1900 |];
      s_pos = example_positions 1 1900;
      s_updates = Array.make 1900 0x80000000L;
    }
  in
  (none :: one :: many :: List.map (zeros ~n:33 ~k:40) combines)
  @ List.map (zeros ~n:3 ~k:1900) combines
  @ List.map (zeros ~n:few_targets ~k:1900) combines
  @ List.mapi (example ~n:33 ~k:40) dts
  @ List.mapi (example ~n:2 ~k:1900) dts

let scatters_moved =
  let examples =
    scatter_examples D.all [ Set; Max; Min ]
    @ kind_examples D.all [ Set; Max; Min ]
  in
  prop ~count:60 ~examples "a scatter by Set, Max or Min gives eager's bits"
    (Gen.with_pp pp_scatter (redrawn examples scatter_data))
    (Lowered.primed
       (scatter_graphs ~own:false)
       examples
       (moved [ Set; Max; Min ]))

let addable = List.filter (fun d -> not (is_bool d)) D.all

(* The sum of the magnitudes of the terms of each element of [c]'s result, each
   part's. *)
let magnitudes c into updates =
  let mags = List.map (Array.map Float.abs) (parts64 into) in
  let us = parts64 updates in
  landings c (fun j o ->
      Rune_support.Compiled.here ();
      List.iter2 (fun m u -> m.(o) <- m.(o) +. Float.abs u.(j)) mags us);
  mags

(* Whether a part of an element of [c]'s result is a zero of [into], [-0]
   where [negative] and [+0] otherwise, whose landing updates are all
   [-0]. *)
let zero_target ~negative c into updates =
  let count = landed c in
  let neg0 v = v = 0. && Float.sign_bit v in
  List.exists2
    (fun x u ->
      let all = Array.make (Array.length x) true in
      landings c (fun j o -> if not (neg0 u.(j)) then all.(o) <- false);
      let hit o =
        count.(o) > 0 && all.(o) && x.(o) = 0.
        && Float.sign_bit x.(o) = negative
      in
      List.exists hit (List.init (Array.length x) Fun.id))
    (parts64 into) (parts64 updates)

let added c =
  let (D.Any dt) = c.s_dt in
  cover_scatter ~booleans:false c;
  cover "a narrow float" (is_narrow c.s_dt);
  let into, updates, op = scattered dt c in
  let floats = is_float c.s_dt || is_complex c.s_dt in
  let zero negative = floats && zero_target ~negative c into updates in
  cover "a -0 target whose landing updates are all -0" (zero true);
  cover "a +0 target with -0 updates" (zero false);
  let bits = exact dt op in
  cover_untouched c bits;
  if not (floats || is_bool c.s_dt) then begin
    let lo, hi = int_ends dt in
    let ends r = r = lo || r = hi in
    cover "an integer at an end of its dtype"
      (Array.exists ends c.s_into || Array.exists ends c.s_updates)
  end;
  if not floats then equal (array string) (fst bits) (snd bits)
  else begin
    let keep_e, keep_l = untouched c bits in
    equal ~msg:"where no update lands" (list string) keep_e keep_l;
    let e = Nx.to_array (op ()) and l = Lowered.run op in
    sums dt ~mags:(magnitudes c into updates) ~terms:(landed c) e l
  end

let scatter_adds =
  let examples =
    scatter_examples addable [ Add ] @ kind_examples addable [ Add ]
  in
  prop ~count:60 ~examples
    "a scatter by Add wraps integers and holds its float bound"
    (Gen.with_pp pp_scatter (redrawn examples scatter_data))
    (Lowered.primed (scatter_graphs ~own:true) examples added)

(* Elements no update lands on

   Whatever its form, a scatter keeps the bits of each element no update lands
   on ([nx_kernel.mli]'s [scatter]): a selection or a copy of a narrow float
   through [float32] quiets a signalling NaN. *)

(* A float of [dt] that a move keeps bit for bit and a computation may not:
   a signalling NaN of either sign, where [dt] has them, and [-0], each two
   times in five, or a subnormal of either sign. *)
let delicate (type s) (dt : (float, s) D.t) =
  let e, f = format dt in
  let top = (1 lsl e) - 1 and mask = Int64.pred (Int64.shift_left 1L f) in
  let field sign ex fr =
    let s = if sign then Int64.shift_left 1L (e + f) else 0L in
    Int64.(logor s (logor (shift_left (of_int ex) f) fr))
  in
  let zero = (2, Gen.constant (field true 0 0L)) in
  let subnormal = (1, among [ field false 0 1L; field true 0 mask ]) in
  match dt with
  | D.Float8_e4m3fn | D.Float4_e2m1fn -> Gen.frequency [ zero; subnormal ]
  | _ ->
      let nan = among [ field false top 1L; field true top 1L ] in
      Gen.frequency [ (2, nan); zero; subnormal ]

(* A raw of [d], three times in four a delicate float or part. *)
let marked (D.Any dt as d) =
  match D.kind dt with
  | D.Float -> Gen.frequency [ (3, delicate dt); (1, raw d) ]
  | D.Complex -> Gen.frequency [ (3, delicate D.Float64); (1, raw d) ]
  | _ -> raw d

(* [eager_bits dt x] is the bits of each element of [x], read as [exact] reads
   them, eagerly. *)
let eager_bits (type v s) (dt : (v, s) D.t) (x : (v, s, Nx.host) Nx.t) =
  let as_ it = Array.map (hex it) (Nx.to_array (Nx.bitcast it x)) in
  match dt with
  | D.Float32 -> as_ D.Int32
  | D.Complex64 -> as_ D.Int64
  | D.Float16 | D.Bfloat16 -> as_ D.Uint16
  | D.Float8_e4m3fn | D.Float8_e5m2 -> as_ D.Uint8
  | _ -> Array.map (hex dt) (Nx.to_array x)

(* The dtypes that hold signalling NaNs. A [complex64] made from [float64] parts
   holds none. *)
let signalling =
  D.
    [
      Any Float64;
      Any Float32;
      Any Float16;
      Any Bfloat16;
      Any Float8_e5m2;
      Any Complex128;
    ]

(* A scatter of the form of [c], its target's elements three times in four
   delicate. *)
let unreached_data c =
  let open Gen in
  let* c = scatter_data c in
  let n = raws_of c.s_dt (numel (base c.s_view c.s_shape)) in
  let+ into = array ~size:(constant n) (marked c.s_dt) in
  { c with s_into = into }

(* For each 16-bit float and each combine, a target of [[4; 4; 4]] read
   transposed, its elements cycling through signalling NaNs of both signs, a
   quiet NaN, both zeros, subnormals of both signs and [1], whose updates all
   land on its first row: a narrow float's [Add] selected each element in
   [float32] here, which quieted a signalling NaN. *)
let unreached_examples =
  let example (d, pool, update) combine =
    let s = [| 4; 4; 4 |] in
    {
      s_dt = d;
      s_combine = combine;
      s_unique = false;
      s_shape = s;
      s_view = Transposed;
      s_axis = 0;
      s_idx = s;
      s_pos = Array.make 64 0L;
      s_into = Array.init 64 (fun j -> pool.(j mod Array.length pool));
      s_updates = Array.make 64 update;
    }
  in
  List.concat_map
    (fun d -> List.map (example d) [ K.Set; Add; Max; Min ])
    [
      ( D.Any D.Float16,
        [| 0x7c01L; 0xfc15L; 0x7e01L; 0x8000L; 0L; 1L; 0x83ffL; 0x3c00L |],
        0x3400L );
      ( D.Any D.Bfloat16,
        [| 0x7f81L; 0xff95L; 0x7fc1L; 0x8000L; 0L; 1L; 0x807fL; 0x3f80L |],
        0x3e80L );
    ]

(* Whether the element [h] of [dt] is [-0], or a part of it is. *)
let negative_zero (type v s) (dt : (v, s) D.t) h =
  match D.kind dt with
  | D.Float ->
      let e, f = format dt in
      Int64.of_string ("0x" ^ h) = Int64.shift_left 1L (e + f)
  | D.Complex ->
      let w = String.length h / 2 in
      let z = "8" ^ String.make (w - 1) '0' in
      String.sub h 0 w = z || String.sub h w w = z
  | _ -> false

(* Beside them, each dtype that holds signalling NaNs along an axis between two
   others ({!kind_examples}), and each dtype's {!scatter_examples}, the combines
   in turn, a boolean's [Add] a [Set]. *)
let unreached_kinds =
  let combines = [ K.Set; Add; Max; Min ] in
  let settled c =
    if is_bool c.s_dt && c.s_combine = Add then { c with s_combine = Set }
    else c
  in
  List.filter
    (fun c -> Array.length c.s_shape = 3)
    (kind_examples signalling combines)
  @ List.map settled (scatter_examples D.all combines)

let unreached =
  let examples = unreached_examples @ unreached_kinds in
  prop ~count:60 ~examples
    "a scatter keeps the bits of each element no update lands on"
    (Gen.with_pp pp_scatter (redrawn examples unreached_data))
    (Lowered.primed (scatter_graphs ~own:false) examples (fun c ->
         let (D.Any dt) = c.s_dt in
         List.iter
           (fun k -> cover (combine_name k) (c.s_combine = k))
           [ K.Set; Add; Max; Min ];
         cover "updates taken in chunks" (chunked c);
         cover "a strided or broadcast view" (c.s_view <> Plain);
         let into, _, op = scattered dt c in
         let count = landed c in
         let alone a =
           List.filteri (fun o _ -> count.(o) = 0) (Array.to_list a)
         in
         let kept = alone (eager_bits dt into) and _, l = exact dt op in
         cover "a signalling NaN where no update lands"
           (List.exists (fun h -> List.mem `Signalling (nans dt h)) kept);
         cover "a -0 where no update lands"
           (List.exists (negative_zero dt) kept);
         equal (list string) kept (alone l)))

(* Folds *)

module M = Nx_array.Move

type fold = {
  f_dt : D.any;
  f_shape : int array;
  f_pad : K.pad;
  f_padded : int array;
  f_raws : int64 array;
}

let pp_fold ppf c =
  let a x = ints (Iarray.to_array x) in
  let w (w : M.window) =
    Printf.sprintf "%d:%d/%d*%d" w.axis w.size w.step w.dilation
  in
  Format.fprintf ppf
    "%s [%s] lo [%s] hi [%s] interior [%s] windows [%s] raws [%s]"
    (name c.f_dt) (ints c.f_shape) (a c.f_pad.lo) (a c.f_pad.hi)
    (a c.f_pad.interior)
    (String.concat ";" (List.map w (Iarray.to_list c.f_pad.windows)))
    (raws_text c.f_raws)

(* A float dtype's fraction bits. *)
let fraction (D.Any dt) =
  match D.kind dt with D.Float -> Some (snd (format dt)) | _ -> None

(* A fold of the form of [c], its elements drawn. *)
let fold_data c =
  Gen.map
    (fun raws -> { c with f_raws = raws })
    (raws c.f_dt (numel c.f_padded))

let folded (type v s) (x : (v, s, Nx.host) Nx.t) c =
  P.eval ~by:"t"
    (P.Fold { shape = Iarray.of_array c.f_shape; pad = c.f_pad; x })

let cover_fold c =
  let pad = c.f_pad in
  let exists f a = Iarray.exists f a in
  dtype_covers ~booleans:false c.f_dt;
  cover_floats c.f_dt c.f_raws;
  cover "a cropping end"
    (exists (fun n -> n < 0) pad.lo || exists (fun n -> n < 0) pad.hi);
  cover "a padding end"
    (exists (fun n -> n > 0) pad.lo || exists (fun n -> n > 0) pad.hi);
  cover "interior padding" (exists (fun n -> n > 0) pad.interior);
  cover "overlapping windows"
    (exists (fun (w : M.window) -> w.size > 1 && w.step < w.size) pad.windows);
  cover "an empty operand" (numel c.f_padded = 0);
  cover "an empty result" (numel c.f_shape = 0)

let foldable = List.filter (fun d -> not (is_bool d)) D.all

(* Each dtype with ends that pad and crop, interior padding and overlapping
   windows; folds of no element; windows of steps and dilations of 2 over one
   axis and three. *)
let fold_examples =
  let a = Iarray.of_list in
  let pad =
    {
      K.lo = a [ 1; -1 ];
      hi = a [ -1; 2 ];
      interior = a [ 1; 0 ];
      windows = a [ { M.axis = 1; size = 2; step = 1; dilation = 1 } ];
    }
  in
  let s = [| 3; 4 |] in
  let out = Result.get_ok (K.Shape.padded pad s) in
  (* Folds whose elements no term reaches, a constant [0]. *)
  let reached =
    {
      K.lo = a [ 2; 0; 0 ];
      hi = a [ -1; 0; 0 ];
      interior = a [ 0; 0; 0 ];
      windows = a [ { M.axis = 2; size = 1; step = 1; dilation = 1 } ];
    }
  in
  let r = [| 1; 2; 2 |] in
  let r_out = Result.get_ok (K.Shape.padded reached r) in
  let unreached d =
    {
      f_dt = d;
      f_shape = r;
      f_pad = reached;
      f_padded = r_out;
      f_raws = cycled d (numel r_out);
    }
  in
  (* A float32 fold of [-0] terms. *)
  let negative =
    {
      f_dt = D.Any D.Float32;
      f_shape = s;
      f_pad = pad;
      f_padded = out;
      f_raws = Array.make (numel out) 0x80000000L;
    }
  in
  (* A float64 fold of a negative term beside an element no term reaches,
     which is [+0]. *)
  let beside =
    let pad =
      {
        K.lo = a [ 1 ];
        hi = a [ 0 ];
        interior = a [ 0 ];
        windows = a [ { M.axis = 0; size = 1; step = 2; dilation = 1 } ];
      }
    in
    let s = [| 2 |] in
    {
      f_dt = D.Any D.Float64;
      f_shape = s;
      f_pad = pad;
      f_padded = Result.get_ok (K.Shape.padded pad s);
      f_raws = [| 0xbfb0000000000000L; 0x3fb0000000000000L |];
    }
  in
  (* A fold of no element, of an operand of none. *)
  let empty =
    let pad =
      {
        K.lo = a [ 0; 0 ];
        hi = a [ 0; 0 ];
        interior = a [ 0; 0 ];
        windows = a [];
      }
    in
    let s = [| 2; 0 |] in
    {
      f_dt = D.Any D.Int32;
      f_shape = s;
      f_pad = pad;
      f_padded = Result.get_ok (K.Shape.padded pad s);
      f_raws = [||];
    }
  in
  (* Windows of a step and a dilation of 2, of one axis and of three. *)
  let spaced d s pad =
    let out = Result.get_ok (K.Shape.padded pad s) in
    {
      f_dt = d;
      f_shape = s;
      f_pad = pad;
      f_padded = out;
      f_raws = cycled ~i:2 d (numel out);
    }
  in
  let line =
    spaced (D.Any D.Bfloat16) [| 4 |]
      {
        K.lo = a [ -2 ];
        hi = a [ 2 ];
        interior = a [ 2 ];
        windows = a [ { M.axis = 0; size = 3; step = 1; dilation = 2 } ];
      }
  in
  let cube =
    spaced (D.Any D.Uint16) [| 2; 3; 5 |]
      {
        K.lo = a [ 0; 2; -1 ];
        hi = a [ 1; -2; 2 ];
        interior = a [ 2; 0; 1 ];
        windows =
          a
            [
              { M.axis = 0; size = 2; step = 2; dilation = 1 };
              { M.axis = 2; size = 3; step = 2; dilation = 2 };
            ];
      }
  in
  (* Windows whose step, or dilation, or both, put several over an element:
     a step that divides neither the window nor the dilation, one that divides
     the dilation, and a dilation at step 1. *)
  let along n size step dilation =
    spaced (D.Any D.Float32) [| n; 2 |]
      {
        K.lo = a [ 0; 0 ];
        hi = a [ 0; 0 ];
        interior = a [ 0; 0 ];
        windows = a [ { M.axis = 0; size; step; dilation } ];
      }
  in
  (* Ends that crop past a whole axis, whose other end pads it back. *)
  let past =
    spaced (D.Any D.Float32) [| 2 |]
      { K.lo = a [ -3 ]; hi = a [ 5 ]; interior = a [ 0 ]; windows = a [] }
  in
  unreached (D.Any D.Int64)
  :: unreached (D.Any D.Float32)
  :: negative :: beside :: empty :: line :: cube :: past
  :: along 12 5 2 1 :: along 17 5 2 3 :: along 11 3 2 2 :: along 13 4 1 3
  :: along 20 4 6 1
  :: List.mapi
       (fun i d ->
         {
           f_dt = d;
           f_shape = s;
           f_pad = pad;
           f_padded = out;
           f_raws = cycled ~i d (numel out);
         })
       foldable

(* The fold of [c]. *)
let fold_op (type v s) (dt : (v, s) D.t) c =
  let x = value dt c.f_padded c.f_raws in
  (x, fun () -> folded x c)

let folds =
  let graphs c =
    let (D.Any dt) = c.f_dt in
    let _, op = fold_op dt c in
    match D.kind dt with
    | D.Float | D.Complex -> [ Lowered.One op ]
    | _ -> [ exact_graph dt op ]
  in
  prop ~count:40 ~examples:fold_examples
    "a fold wraps integers and holds its float bound"
    (Gen.with_pp pp_fold (redrawn fold_examples fold_data))
    (Lowered.primed graphs fold_examples (fun c ->
         let (D.Any dt) = c.f_dt in
         cover_fold c;
         let x, op = fold_op dt c in
         let floats = is_float c.f_dt || is_complex c.f_dt in
         (* Each element's terms and, each part's, its terms other than [-0], by
            eager folds of ones and of marks. *)
         let count marks =
           Array.map Float.to_int
             (Nx.to_array (folded (Nx.create D.Float64 c.f_padded marks) c))
         in
         let terms = count (Array.make (numel c.f_padded) 1.) in
         let elements = List.init (Array.length terms) Fun.id in
         let all_neg0 p =
           let other v = if v = 0. && Float.sign_bit v then 0. else 1. in
           let others = count (Array.map other p) in
           List.exists (fun o -> terms.(o) > 0 && others.(o) = 0) elements
         in
         cover "an element whose terms are all -0"
           (floats && List.exists all_neg0 (parts64 x));
         cover "a float element no term reaches"
           (floats && List.exists (fun o -> terms.(o) = 0) elements);
         match D.kind dt with
         | D.Float | D.Complex ->
             let e = Nx.to_array (op ()) and l = Lowered.run op in
             let mags =
               List.map
                 (fun p ->
                   Nx.to_array
                     (folded (Nx.abs (Nx.create D.Float64 c.f_padded p)) c))
                 (parts64 x)
             in
             (* Eager rounds a narrow float's sum at each addition: its [terms -
                1] roundings of the dtype add to the bound. *)
             let narrow o =
               match fraction c.f_dt with
               | Some f when is_narrow c.f_dt ->
                   Float.ldexp 1. (-f) *. Float.of_int terms.(o)
               | _ -> 0.
             in
             List.iter2
               (fun (e, l) mags ->
                 Array.iteri
                   (fun o e ->
                     let n = max 0 (terms.(o) - 1) in
                     let bound =
                       (((2. *. gamma c.f_dt n) +. narrow o) *. mags.(o))
                       +. rounding_of dt e l.(o)
                     in
                     near ~bound e l.(o))
                   e)
               (List.combine (parts dt e) (parts dt l))
               mags
         | _ -> same_bits dt op))

(* An element of a fold reads one term of each window that reaches it, however
   long the window: windows of 400 every 160 elements, as a spectrogram's
   frames are summed, reach each at most 3 times. *)
let fold_reads =
  test "a fold reads an element once a window that reaches it" (fun () ->
      let frames = Nx.zeros D.Float32 [| 98; 400 |] in
      let pad : K.pad =
        {
          lo = Iarray.of_list [ 0 ];
          hi = Iarray.of_list [ 0 ];
          interior = Iarray.of_list [ 0 ];
          windows =
            Iarray.of_list
              [ { M.axis = 0; size = 400; step = 160; dilation = 1 } ];
        }
      in
      let n = (97 * 160) + 400 in
      let shape = Iarray.of_list [ n ] in
      let _, bytes =
        Lowered.work (fun () ->
            P.eval ~by:"t" (P.Fold { shape; pad; x = frames }))
      in
      (* The terms of the sum, those of its mark of [-0] and the element. *)
      let words = 3 + 3 + 1 in
      at_most int ~than:(words * 4 * n) bytes)

(* Assemblies *)

type assembly = {
  a_dt : D.any;
  a_shape : int array;
  a_fill : int64 array;
  a_pieces : (M.range array * view * int64 array) list;
}

let pp_range (r : M.range) = Printf.sprintf "%d+%d*%d" r.start r.count r.step

let pp_assembly ppf c =
  Format.fprintf ppf "%s [%s] fill [%s] %s" (name c.a_dt) (ints c.a_shape)
    (raws_text c.a_fill)
    (String.concat " "
       (List.map
          (fun (rs, v, raws) ->
            Printf.sprintf "(%s %s [%s])"
              (String.concat ";" (Array.to_list (Array.map pp_range rs)))
              (view_name v) (raws_text raws))
          c.a_pieces))

let region_shape rs = Array.map (fun (r : M.range) -> r.count) rs

(* An assembly of the form of [c], its fill and pieces' elements drawn. *)
let assembly_data c =
  let open Gen in
  let piece (rs, v, _) =
    map (fun raws -> (rs, v, raws)) (operand_gen c.a_dt v (region_shape rs))
  in
  let rec each = function
    | [] -> constant []
    | p :: ps ->
        let* p = piece p in
        let+ ps = each ps in
        p :: ps
  in
  let* fill = raws c.a_dt 1 in
  let+ pieces = each c.a_pieces in
  { c with a_fill = fill; a_pieces = pieces }

(* Whether two pieces of [c] share an element. *)
let overlap c =
  let holds (rs : M.range array) idx =
    Array.for_all2
      (fun (r : M.range) i ->
        let o = i - r.start in
        o mod r.step = 0 && o / r.step >= 0 && o / r.step < r.count)
      rs idx
  in
  let n = numel c.a_shape in
  let idx k =
    let a = Array.make (Array.length c.a_shape) 0 in
    let k = ref k in
    for i = Array.length c.a_shape - 1 downto 0 do
      a.(i) <- !k mod c.a_shape.(i);
      k := !k / c.a_shape.(i)
    done;
    a
  in
  List.exists
    (fun k ->
      List.length (List.filter (fun (rs, _, _) -> holds rs (idx k)) c.a_pieces)
      > 1)
    (List.init n Fun.id)

(* Each dtype with a reversed and a strided piece that overlap, an example with
   an empty piece and one without pieces, and three pieces into one axis and
   into three. *)
let assembly_examples =
  let r start count step = { M.start; count; step } in
  let s = [| 3; 4 |] in
  let piece i d v rs =
    (rs, v, cycled ~i d (numel (base v (region_shape rs))))
  in
  let each i d =
    {
      a_dt = d;
      a_shape = s;
      a_fill = cycled ~i:(i + 1) d 1;
      a_pieces =
        [
          piece i d (List.nth views (i mod 4)) [| r 0 3 1; r 3 2 (-1) |];
          piece (i + 5) d Plain [| r 2 2 (-1); r 0 2 2 |];
        ];
    }
  in
  let f32 = D.Any D.Float32 in
  (* Signalling NaN fills of both parts of a complex number, beside a piece. *)
  let snan =
    {
      a_dt = D.Any D.Complex128;
      a_shape = [| 2 |];
      a_fill = [| 0x7ff0000000000001L; 0x7ff0000000000001L |];
      a_pieces =
        [ ([| r 0 1 (-1) |], Plain, [| 0x3fb0000000000000L; 1L |]) ];
    }
  in
  (* A signalling NaN fill beside a piece. *)
  let snan64 =
    {
      a_dt = D.Any D.Float64;
      a_shape = [| 2 |];
      a_fill = [| 0x7ff0000000000001L |];
      a_pieces = [ ([| r 0 1 (-1) |], Plain, [| 0x3fb0000000000000L |]) ];
    }
  in
  let empty = [ piece 0 f32 Plain [| r 0 0 1; r 1 2 1 |] ] in
  (* 22 pieces of one element into 64, each selected at every element. *)
  let spots =
    {
      a_dt = f32;
      a_shape = [| 64 |];
      a_fill = cycled ~i:1 f32 1;
      a_pieces = List.init 22 (fun i -> piece i f32 Plain [| r (2 * i) 1 1 |]);
    }
  in
  (* Three pieces of strides of 2 and 3, into one axis and three. *)
  let line =
    let d = D.Any D.Int8 in
    {
      a_dt = d;
      a_shape = [| 7 |];
      a_fill = cycled ~i:2 d 1;
      a_pieces =
        [
          piece 2 d Flipped [| r 0 3 3 |];
          piece 3 d Plain [| r 6 3 (-2) |];
          piece 4 d Broadcast [| r 1 2 1 |];
        ];
    }
  in
  let cube =
    let d = D.Any D.Uint32 in
    {
      a_dt = d;
      a_shape = [| 2; 3; 4 |];
      a_fill = cycled ~i:3 d 1;
      a_pieces =
        [
          piece 5 d Transposed [| r 1 1 1; r 2 3 (-1); r 0 2 3 |];
          piece 6 d Broadcast [| r 0 2 1; r 0 2 2; r 3 2 (-3) |];
          piece 7 d Flipped [| r 0 2 1; r 1 0 1; r 0 4 1 |];
        ];
    }
  in
  snan :: snan64 :: spots :: line :: cube
  :: { (each 0 f32) with a_pieces = empty }
  :: { (each 0 f32) with a_pieces = [] }
  :: List.mapi each D.all

let assemblies =
  prop ~count:40 ~examples:assembly_examples "an assembly gives eager's bits"
    (Gen.with_pp pp_assembly (redrawn assembly_examples assembly_data))
    (fun c ->
      Rune_support.Compiled.here ();
      let (D.Any dt) = c.a_dt in
      dtype_covers c.a_dt;
      cover_floats c.a_dt
        (Array.concat (c.a_fill :: List.map (fun (_, _, r) -> r) c.a_pieces));
      cover "a reversed region"
        (List.exists
           (fun (rs, _, _) ->
             Array.exists (fun (r : M.range) -> r.step < 0 && r.count > 1) rs)
           c.a_pieces);
      cover "a strided region"
        (List.exists
           (fun (rs, _, _) ->
             Array.exists
               (fun (r : M.range) -> abs r.step > 1 && r.count > 1)
               rs)
           c.a_pieces);
      cover "an empty region"
        (List.exists
           (fun (rs, _, _) -> numel (region_shape rs) = 0)
           c.a_pieces);
      cover "overlapping pieces" (overlap c);
      cover "no piece" (c.a_pieces = []);
      let fill = (Nx.to_array (value dt [| 1 |] c.a_fill)).(0) in
      let pieces =
        List.map
          (fun (rs, v, raws) ->
            (Iarray.of_array rs, operand dt v (region_shape rs) raws))
          c.a_pieces
      in
      let op () =
        P.eval ~by:"t"
          (P.Assemble
             { dtype = dt; shape = Iarray.of_array c.a_shape; fill; pieces })
      in
      same_bits dt op)

(* Sorts *)

type sort = {
  o_dt : D.any;
  o_shape : int array;
  o_view : view;
  o_axis : int;
  o_descending : bool;
  o_k : int option;
  o_raws : int64 array;
}

let pp_sort ppf c =
  Format.fprintf ppf "%s [%s] %s axis %d%s%s raws [%s]" (name c.o_dt)
    (ints c.o_shape) (view_name c.o_view) c.o_axis
    (if c.o_descending then " descending" else "")
    (match c.o_k with None -> "" | Some k -> Printf.sprintf " k %d" k)
    (raws_text c.o_raws)

(* A sort of the form of [c], its elements drawn. *)
let sort_data c =
  Gen.map
    (fun raws -> { c with o_raws = raws })
    (operand_gen c.o_dt c.o_view c.o_shape)

(* Whether two elements of a slice along [c]'s axis are equal, as the sort
   orders them. *)
let ties c =
  let (D.Any dt) = c.o_dt in
  let x = operand dt c.o_view c.o_shape c.o_raws in
  let xs = Nx.to_array x in
  let s = c.o_shape and axis = c.o_axis in
  let n = s.(axis) in
  let inner = numel (Array.sub s (axis + 1) (Array.length s - axis - 1)) in
  let seen = Hashtbl.create 8 in
  let found = ref false in
  Array.iteri
    (fun j v ->
      let slice = (j / (n * inner), j mod inner) in
      let k = (slice, if is_nan dt v then "nan" else hex dt v) in
      if Hashtbl.mem seen k then found := true else Hashtbl.add seen k ())
    xs;
  !found

(* Each dtype, whose specials repeat, an empty slice, slices of 17 and 9
   elements, whose networks have 5 and 4 stages, a first k by rounds, of 2 and
   of a whole slice, a first 16 of 17 that the network takes, being fewer
   steps than rounds and fewer comparisons than the ranks, a first 0 of one
   axis, and a first 3 along the middle of three axes. *)
let sort_examples =
  let each i d =
    let s = [| 3; 4 |] and view = List.nth views (i mod 4) in
    {
      o_dt = d;
      o_shape = s;
      o_view = view;
      o_axis = i mod 2;
      o_descending = i mod 3 = 0;
      o_k = (if i mod 4 = 1 then Some 2 else None);
      o_raws = cycled ~i d (numel (base view s));
    }
  in
  let empty =
    {
      (each 0 (D.Any D.Float32)) with
      o_shape = [| 2; 0 |];
      o_axis = 1;
      o_raws = [||];
      o_view = Plain;
    }
  in
  let shaped i d s axis =
    let c = each i d in
    let raws = cycled ~i d (numel (base c.o_view s)) in
    { c with o_shape = s; o_axis = axis; o_raws = raws }
  in
  let long d s axis =
    let c = each 1 d in
    let raws = cycled d (numel (base c.o_view s)) in
    { c with o_shape = s; o_axis = axis; o_raws = raws }
  in
  empty
  :: long (D.Any D.Float32) [| 2; 17 |] 1
  :: long (D.Any D.Float16) [| 17; 256 |] 0
  :: { (long (D.Any D.Float32) [| 2; 17 |] 1) with o_k = Some 17 }
  :: { (long (D.Any D.Int8) [| 400; 10 |] 1) with o_k = Some 10 }
  :: { (long (D.Any D.Int64) [| 9; 2 |] 0) with o_descending = true }
  :: { (long (D.Any D.Uint32) [| 240; 17 |] 1) with o_k = Some 16 }
  :: { (shaped 2 (D.Any D.Int32) [| 7 |] 0) with o_k = Some 0 }
  :: { (shaped 3 (D.Any D.Uint16) [| 2; 9; 2 |] 1) with o_k = Some 3 }
  :: List.mapi each D.all

(* A first k of keys of at most 32 bits takes the cheapest form, a launch
   costing the host's [2^10] comparisons: the ranks, two launches and [n + k]
   comparisons an element, or [k] rounds, or the network's [s(s+1)/2] compare
   steps for [n <= 2^s], whichever are fewer, each a launch and a comparison
   an element. [first c] is the path [c] takes, if either of the first two. *)
let launch = 1 lsl 10

let first c =
  let n = c.o_shape.(c.o_axis) and size = numel c.o_shape in
  let wide =
    List.mem c.o_dt
      D.[ Any Float64; Any Int64; Any Uint64; Any Complex64; Any Complex128 ]
  in
  let rec bits m = if m = 0 then 0 else 1 + bits (m lsr 1) in
  let s = bits (n - 1) in
  match c.o_k with
  | Some k when k > 0 && n > 1 && size > 0 && not wide ->
      let steps = s * (s + 1) / 2 in
      let passes = min k steps in
      if (2 * launch) + (size * (n + k)) < passes * (launch + size) then
        Some `Selection
      else if k <= steps then Some `Rounds
      else None
  | _ -> None

(* The sort of [c]. *)
let sort_op (type v s) (dt : (v, s) D.t) c =
  let x = operand dt c.o_view c.o_shape c.o_raws in
  fun () ->
    P.eval ~by:"t"
      (P.Sort { axis = c.o_axis; descending = c.o_descending; k = c.o_k; x })

let sorts =
  let graphs c =
    let (D.Any dt) = c.o_dt in
    pair_graphs dt (sort_op dt c)
  in
  prop ~count:40 ~examples:sort_examples
    "sorts give eager's values and positions"
    (Gen.with_pp pp_sort (redrawn sort_examples sort_data))
    (Lowered.primed graphs sort_examples (fun c ->
         let (D.Any dt) = c.o_dt in
         dtype_covers c.o_dt;
         cover_floats c.o_dt c.o_raws;
         cover "descending" c.o_descending;
         cover "equal elements" (ties c);
         cover "a first k" (c.o_k <> None);
         cover "a strided or broadcast view" (c.o_view <> Plain);
         cover "an empty slice" (c.o_shape.(c.o_axis) = 0);
         cover "a network of 3 or more stages" (c.o_shape.(c.o_axis) > 4);
         cover "a 64-bit key"
           (List.mem c.o_dt
              D.[ Any Float64; Any Int64; Any Uint64; Any Complex64 ]);
         cover "complex128" (c.o_dt = D.Any D.Complex128);
         cover "a first k by ranks" (first c = Some `Selection);
         cover "a first k by ranks over equal elements"
           (first c = Some `Selection && ties c);
         cover "k = n by ranks"
           (first c = Some `Selection && c.o_k = Some c.o_shape.(c.o_axis));
         cover "a first k by rounds" (first c = Some `Rounds);
         cover "k = n by rounds"
           (first c = Some `Rounds && c.o_k = Some c.o_shape.(c.o_axis));
         let (e, l), (ep, lp) = exact_pair dt (sort_op dt c) in
         equal (array string) e l;
         equal (array int64) ep lp))

(* The ranks' comparisons overflow an OCaml integer past [2^62]: a first k of
   that many keeps the network, whose kernels stay few enough to schedule. *)
let selection_wide =
  test "a first k whose comparisons overflow keeps the network" (fun () ->
      let x = Nx.broadcast_to [| 1 lsl 47; 32 |] (Nx.scalar D.Float32 0.) in
      let ids () =
        snd
          (P.eval ~by:"t"
             (P.Sort { axis = 1; descending = true; k = Some 32; x }))
      in
      at_least int ~than:3 (Lowered.kernels ids))

(* Workgroups *)

(* The most threads a workgroup holds on every GPU target: a CUDA block's
   1024 (the CUDA guide's "Maximum number of threads per block"), an AMD
   workgroup's (HIP's hardware features) and an Apple threadgroup's (Metal's
   feature set tables). *)
let block_threads = 1024

(* The GPU targets, lowered and rendered without a device or its
   toolchain. *)
let gpu_targets =
  List.map
    (fun t -> Result.get_ok (Tolk.Helpers.Target.of_string t))
    [
      "CUDA:CUDA:sm_89"; "METAL:METAL:Apple9"; "AMD:HIP:gfx1201";
      "AMD:HIP:gfx942";
    ]

(* The threads of a workgroup of the kernel [ast]: the product of its local
   ranges' sizes. *)
let workgroup_threads ast =
  List.fold_left
    (fun n u ->
      if
        Tolk.Ops.op u = Tolk.Op.Range
        && Tolk.Ops.axis_type u = Tolk.Ops.Axis_type.Local
      then
        match Tolk.Ops.vmax u with
        | `Int m -> n * (Tolk.Bigint.to_int m + 1)
        | _ -> failf "a local range of no constant bound"
      else n)
    1
    (Tolk.Ops.toposort ~calls:Skip ast)

(* A scatter of [w_k] updates into [w_n] targets on [w_target]. *)
type workgroup_case = {
  w_combine : K.combine;
  w_unique : bool;
  w_n : int;
  w_k : int;
  w_target : Tolk.Helpers.Target.t;
}

let pp_workgroup_case ppf c =
  Format.fprintf ppf "%s%s of %d updates into %d on %s:%s"
    (combine_name c.w_combine)
    (if c.w_unique then " unique" else "")
    c.w_k c.w_n c.w_target.device c.w_target.arch

(* Updates from one to past 2^21, a power of two or a few past one: from
   2^18 threads, the workgroups that leave a target's 256 hold more than a
   block. *)
let workgroup_case =
  let open Gen in
  let* w_combine = among [ K.Set; Add; Max ] in
  let* w_unique = bool in
  let* w_n = frequency [ (1, int_range 1 2); (2, int_range 3 64) ] in
  let* e = frequency [ (1, int_range 0 17); (2, int_range 18 21) ] in
  let* past = frequency [ (2, constant 0); (1, int_range 1 7) ] in
  let+ w_target = among gpu_targets in
  { w_combine; w_unique; w_n; w_k = (1 lsl e) + past; w_target }

(* A scatter's kernels number their threads in workgroups of at most a
   block's threads, whatever its updates. *)
(* One example on each target, of 2^21 updates. *)
let workgroup_examples =
  List.mapi
    (fun i w_target ->
      {
        w_combine = List.nth [ K.Set; Add; Max ] (i mod 3);
        w_unique = i mod 2 = 1;
        w_n = 3 + i;
        w_k = 1 lsl 21;
        w_target;
      })
    gpu_targets

let scatter_workgroups =
  prop "a scatter's workgroups hold at most a block's threads on every GPU"
    ~count:60 ~examples:workgroup_examples
    (Gen.with_pp pp_workgroup_case workgroup_case)
    (fun c ->
      let idx = Nx.broadcast_to [| c.w_k |] (Nx.scalar D.Int64 0L) in
      let updates = Nx.broadcast_to [| c.w_k |] (Nx.scalar D.Float32 1.) in
      let into = Nx.zeros D.Float32 [| c.w_n |] in
      let op () =
        P.eval ~by:"t"
          (P.Scatter
             {
               combine = c.w_combine;
               unique = c.w_unique;
               axis = 0;
               idx;
               updates;
               into;
             })
      in
      let most =
        List.fold_left
          (fun m (_, ast, _) -> max m (workgroup_threads ast))
          1
          (Lowered.sources ~target:c.w_target op)
      in
      cover "a workgroup of a block's threads" (most = block_threads);
      cover "a workgroup of fewer threads" (most < block_threads);
      List.iter
        (fun (t : Tolk.Helpers.Target.t) ->
          cover (t.device ^ " " ^ t.arch) (t = c.w_target))
        gpu_targets;
      at_most int ~than:block_threads most)

(* A GPU's scatter plan for [into] of [p·n·q] elements under [p·k·q]
   updates. *)
type plan_case = {
  l_p : int;
  l_n : int;
  l_q : int;
  l_k : int;
  l_target : Tolk.Helpers.Target.t;
}

let pp_plan_case ppf c =
  Format.fprintf ppf "%d updates into %d, p %d q %d, on %s:%s" c.l_k c.l_n c.l_p
    c.l_q c.l_target.device c.l_target.arch

let plan_case =
  let open Gen in
  let* l_p = frequency [ (1, constant 1); (2, int_range 1 64) ] in
  let* l_q = frequency [ (1, constant 1); (2, int_range 1 64) ] in
  let* l_n = frequency [ (1, int_range 1 32); (2, int_range 33 10_000) ] in
  let* l_k = frequency [ (1, int_range 1 2048); (2, int_range 2049 400_000) ] in
  let+ l_target = among gpu_targets in
  { l_p; l_n; l_q; l_k; l_target }

(* A spectrum model's banded gather transposed: 8 rows of 287,896 updates
   into 4899 targets, more elements than a GPU's [stream_threads]. *)
let band_examples =
  List.map
    (fun l_target -> { l_p = 8; l_n = 4899; l_q = 1; l_k = 287_896; l_target })
    gpu_targets

let isqrt k =
  let rec root r = if (r + 1) * (r + 1) <= k then root (r + 1) else r in
  root 0

(* A GPU's chunks hold their partials in at most [stream_threads] elements or
   the updates', whichever is more, a chunk takes about [√k] updates or more,
   and the runs are at most the positions and the updates. *)
let scatter_plans =
  prop "a GPU's scatter chunks within the updates' storage" ~count:200
    ~examples:band_examples
    (Gen.with_pp pp_plan_case plan_case)
    (fun c ->
      let ren = Tolk.Cstyle.without_compiler c.l_target in
      let s = ren.stream_threads and m = c.l_p * c.l_n * c.l_q in
      let runs, chunks =
        Rune.Lower.scatter_plan ~host:false ren ~p:c.l_p ~n:c.l_n ~q:c.l_q
          ~k:c.l_k
      in
      cover "chunks into more elements than the threads" (chunks > 1 && m > s);
      cover "chunks into fewer elements" (chunks > 1 && m <= s);
      cover "one chunk" (chunks = 1);
      at_least int ~than:1 runs;
      at_most int ~than:(Int.min c.l_n c.l_k) runs;
      at_least int ~than:1 chunks;
      at_most int ~than:(isqrt c.l_k) chunks;
      if chunks > 1 then
        at_most int ~than:(Int.max s (c.l_p * c.l_k * c.l_q)) (chunks * m))

(* The band takes chunks on every GPU, where one chunk walks 287,896 updates a
   thread. *)
let band_chunks =
  test "a band's transposed gather takes chunks on every GPU" (fun () ->
      List.iter
        (fun c ->
          let ren = Tolk.Cstyle.without_compiler c.l_target in
          let _, chunks =
            Rune.Lower.scatter_plan ~host:false ren ~p:c.l_p ~n:c.l_n ~q:c.l_q
              ~k:c.l_k
          in
          at_least int ~than:2 chunks)
        band_examples)

(* Numbering *)

(* A numbering of [n] rows of keys of no columns, which hold no element, so
   that it is compiled without memory. *)
let unique_rows n () =
  let keys = Nx.zeros D.Int64 [| n; 0 |] in
  let ids, _, _, _ = P.eval ~by:"t" (P.Unique { size = 1; keys }) in
  ids

(* A numbering of up to [2^31] rows is lowered, and of more is not. *)
let wide_unique =
  [
    test "a Unique of 2^31 rows is lowered" (fun () ->
        at_least int ~than:1 (Lowered.kernels (unique_rows (1 lsl 31))));
    test "a Unique of more than 2^31 rows is not lowered" (fun () ->
        raises
          (Rune.Lower_arith.Unlowered
             "Rune.Lower.op: a Unique of more than 2^31 rows is not lowered")
          (fun () -> ignore (Lowered.kernels (unique_rows ((1 lsl 31) + 1)))));
  ]

let () =
  exit
    (run "Lower_index"
       [
         group "gathers and scatters"
           [ gathers; scatters_moved; scatter_adds; unreached ];
         group "workgroups" [ scatter_workgroups ];
         group "plans" [ scatter_plans; band_chunks ];
         group "folds and assemblies" [ folds; fold_reads; assemblies ];
         group "sorts" [ sorts; selection_wide ];
         group "numbering" wide_unique;
       ])
