(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.mli's Creation: host values made from numbers, each against the elements
   its doc states, at every dtype; their [_at] forms at their placements; the
   forms beside a reference; and creations on a set without kernels. *)

open Windtrap
open Nx_support
module D = Nx_array.Dtype

let m = Nx_support.memory

module S2 = (val Nx_support.devices [ m 0; m 1 ])
module C = Nx_support.Counting
module Count = (val Nx.devices ~kernels:(module C) [ m 2 ])

let invalid ~by f = raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) f

(* The value an int64 [i] stores as in [dt], by the cast rule. *)
let of_int64 (type v s) (dt : (v, s) D.t) i : v =
  (Nx.to_array (Nx.cast dt (Nx.create Nx.int64 [||] [| Int64.of_int i |]))).(0)

let of_float64 (type v s) (dt : (v, s) D.t) f : v =
  (Nx.to_array (Nx.cast dt (Nx.create Nx.float64 [||] [| f |]))).(0)

let dtype = Gen.of_list ~pp:(fun ppf (D.Any dt) -> D.pp ppf dt) D.all

(* The float dtypes, as [(float, 's) D.t]. *)
type float_dt = F : (float, 's) D.t -> float_dt

let float_dts =
  [
    F D.Float64;
    F D.Float32;
    F D.Float16;
    F D.Bfloat16;
    F D.Float8_e4m3fn;
    F D.Float8_e5m2;
    F D.Float4_e2m1fn;
  ]

let float_dtype = Gen.of_list ~pp:(fun ppf (F dt) -> D.pp ppf dt) float_dts

let narrow_dtype =
  Gen.of_list
    ~pp:(fun ppf (F dt) -> D.pp ppf dt)
    (List.filter (fun (F dt) -> D.bits dt < 64) float_dts)

let shape =
  Gen.array ~size:(Gen.int_range 0 3)
    (Gen.frequency
       [ (1, Gen.constant 0); (1, Gen.constant 1); (4, Gen.int_range 2 4) ])
  |> Gen.with_pp pp_ints

let numel s = Array.fold_left ( * ) 1 s

(* A raise in nx's words: the message starts with the function the user called
   and names no function of the layers below it. *)
let named ~by f =
  match f () with
  | () -> failf "%s raised nothing" by
  | exception Invalid_argument m ->
      starts_with ~prefix:(by ^ ": ") m;
      List.iter
        (fun sub -> not_contains ~sub m)
        [ "Nx_array"; "Nx_kernel"; "Layout."; "Move."; "Prog." ]

(* Raises, each row the function, a reason and a call. *)
let raise_rows rows =
  cases "raises naming itself"
    ~id:(fun (by, why, _) -> by ^ ", " ^ why)
    rows
    (fun (by, _, f) -> named ~by f)

let r by why f = (by, why, fun () -> ignore (f ()))

(* Past the array layer's limits: 33 axes, and extents other than 0 whose
   product is 2^54. *)
let ranked = Array.make 33 1
let huge = [| 0; 1 lsl 27; 1 lsl 27 |]

(* Fills *)

let law_zeros_ones (D.Any dt, s) =
  cover "no element" (numel s = 0);
  cover "rank 0" (s = [||]);
  let x = Nx.zeros dt s and y = Nx.ones dt s in
  equal ~msg:"zeros' shape" (array int) s (Nx.shape x);
  equal_elements dt (Array.make (numel s) (D.zero dt)) (Nx.to_array x);
  equal ~msg:"ones' shape" (array int) s (Nx.shape y);
  equal_elements dt (Array.make (numel s) (D.one dt)) (Nx.to_array y)

(* One value of [dt] from drawn bytes: any of the format's, NaN, signed zeros,
   infinities and extremes among them. *)
let drawn (type v s) (dt : (v, s) D.t) : v Gen.t =
  let open Gen in
  let+ data = string_of ~size:(constant (D.bytes dt 1)) char in
  let data =
    match dt with
    | D.Bool | D.Bit -> String.map (fun c -> Char.chr (Char.code c land 1)) data
    | D.Int4 | D.Uint4 | D.Float4_e2m1fn ->
        String.map (fun c -> Char.chr (Char.code c land 15)) data
    | _ -> data
  in
  Nx_array.get
    (Nx_array.v dt
       (Nx_array.Layout.contiguous [||])
       (Rig.Buffer.of_string data))
    [||]

type filled = Filled : ('v, 's) D.t * int array * 'v -> filled

let filled =
  Gen.with_pp
    (fun ppf (Filled (dt, s, v)) ->
      Format.fprintf ppf "%a %a %a" D.pp dt pp_ints s (D.pp_value dt) v)
    (let open Gen in
     let* (D.Any dt) = dtype in
     let* s = shape in
     let+ v = drawn dt in
     Filled (dt, s, v))

let law_full (Filled (dt, s, v)) =
  cover "no element" (numel s = 0);
  equal_elements dt (Array.make (numel s) v) (Nx.to_array (Nx.full dt s v))

let test_full_stores () =
  let x = Nx.full Nx.float16 [| 2 |] 0.1 in
  equal (array float_exact)
    (Array.make 2 (D.of_float D.Float16 0.1))
    (Nx.to_array x);
  equal (array float_exact) [| 448.; 448. |]
    (Nx.to_array (Nx.full Nx.float8_e4m3fn [| 2 |] 1e6))

(* float8_e5m2's stores about its largest finite value, 57344: the value past it
   is 65536, so 61440 is the tie, which rounds to the even code, infinity. *)
let e5m2_overflow =
  [
    (57344., 57344.);
    (61439., 57344.);
    (61440., infinity);
    (65536., infinity);
    (1e6, infinity);
    (infinity, infinity);
  ]
  |> List.concat_map (fun (x, v) -> [ (x, v); (-.x, -.v) ])

(* Each way a float becomes an element of float8_e5m2 stores [x] as [v]. *)
let e5m2_stores =
  let e5m2 = Nx.float8_e5m2 in
  let cast dt x = Nx.cast e5m2 (Nx.create dt [| 1 |] [| x |]) in
  [
    ("full", fun x -> Nx.full e5m2 [| 1 |] x);
    ("scalar", fun x -> Nx.reshape [| 1 |] (Nx.scalar e5m2 x));
    ("create", fun x -> Nx.create e5m2 [| 1 |] [| x |]);
    ("a cast from float32", cast Nx.float32);
    ("a cast from float64", cast Nx.float64);
  ]

let test_e5m2_store (_, store) =
  List.iter
    (fun (x, v) ->
      equal ~msg:(Printf.sprintf "%h" x) (array float_exact) [| v |]
        (Nx.to_array (store x)))
    e5m2_overflow

let zeros_ones =
  group "zeros and ones"
    [
      prop "are zero and one at every element" (Gen.pair dtype shape)
        law_zeros_ones;
      raise_rows
        [
          r "Nx.ones" "a negative extent" (fun () ->
              Nx.ones Nx.float32 [| 2; -1 |]);
          r "Nx.zeros" "a negative extent" (fun () ->
              Nx.zeros Nx.float32 [| -1 |]);
          r "Nx.zeros" "33 axes" (fun () -> Nx.zeros Nx.float32 ranked);
          r "Nx.zeros" "extents past 2^53" (fun () -> Nx.zeros Nx.float32 huge);
        ];
    ]

let full =
  group "full"
    [
      prop "is its value at every element" filled law_full;
      test "stores a float as Dtype.of_float does" test_full_stores;
      cases
        "stores float8_e5m2's overflow as infinity, however a float becomes one"
        ~id:fst e5m2_stores test_e5m2_store;
      raise_rows
        [
          r "Nx.full" "an int above uint8" (fun () ->
              Nx.full Nx.uint8 [| 2 |] 256);
          r "Nx.full" "an int below int4" (fun () ->
              Nx.full Nx.int4 [| 2 |] (-9));
          r "Nx.full" "33 axes" (fun () -> Nx.full Nx.uint8 ranked 0);
          r "Nx.full" "extents past 2^53" (fun () -> Nx.full Nx.uint8 huge 0);
        ];
    ]

let scalar =
  group "scalar"
    [
      raise_rows
        [
          r "Nx.scalar" "an int above uint8" (fun () -> Nx.scalar Nx.uint8 256);
        ];
    ]

(* Ranges *)

type ranged = Ranged : ('v, 's) D.t * int * int * int -> ranged

(* Bounds a dtype holds, small enough for every integer dtype: start and stop in
   [0, 7], steps from -3 to 3 but 0. A quarter of these are booleans, one dtype
   among many. Beside them, one case in five descends a boolean from above 1, a
   range it can't hold, so that every run reaches one. *)
let ranged =
  Gen.with_pp
    (fun ppf (Ranged (dt, a, b, c)) ->
      Format.fprintf ppf "%a %d %d %d" D.pp dt a b c)
    (let open Gen in
     let held =
       let* (D.Any dt) =
         frequency [ (3, dtype); (1, constant (D.Any D.Bool)) ]
       in
       let* start = int_range 0 7 in
       let* stop = int_range 0 7 in
       let+ step = one_of [ int_range 1 3; int_range (-3) (-1) ] in
       Ranged (dt, start, stop, step)
     in
     let past_bool =
       let* start = int_range 2 7 in
       let+ stop = int_range 0 1 and+ step = int_range (-3) (-1) in
       Ranged (D.Bool, start, stop, step)
     in
     frequency [ (4, held); (1, past_bool) ])

let rec values start stop step =
  if (step > 0 && start >= stop) || (step < 0 && start <= stop) then []
  else start :: values (start + step) stop step

let law_arange (Ranged (dt, start, stop, step)) =
  let vs = values start stop step in
  cover "empty" (vs = []);
  cover "one value" (List.length vs = 1);
  cover "descending" (step < 0 && vs <> []);
  let in_range =
    match D.kind dt with
    | D.Boolean -> List.for_all (fun v -> v <= 1) vs
    | _ -> true
  in
  cover "out of a boolean's range" (not in_range);
  if not in_range then
    invalid ~by:"Nx.arange" (fun () -> Nx.arange dt start stop step)
  else
    equal_elements dt
      (Array.of_list (List.map (of_int64 dt) vs))
      (Nx.to_array (Nx.arange dt start stop step))

let test_arange_bounds () =
  equal (array int) [| 253; 254; 255 |]
    (Nx.to_array (Nx.arange Nx.uint8 253 256 1));
  equal (array int) [| -8; 7 |] (Nx.to_array (Nx.arange Nx.int4 (-8) 8 15));
  equal (array int64)
    [| Int64.of_int (max_int - 1) |]
    (Nx.to_array (Nx.arange Nx.int64 (max_int - 1) max_int 1));
  equal (array int64)
    [| Int64.of_int max_int |]
    (Nx.to_array (Nx.arange Nx.int64 max_int (max_int - 1) (-1)));
  (* Across the whole range, where [stop - start] overflows [int], in either
     direction. *)
  equal (array int64)
    (Array.map Int64.of_int [| min_int; -(1 lsl 61); 0; 1 lsl 61 |])
    (Nx.to_array (Nx.arange Nx.int64 min_int max_int (1 lsl 61)));
  equal (array int64)
    (Array.map Int64.of_int [| max_int; max_int - (1 lsl 62) |])
    (Nx.to_array (Nx.arange Nx.int64 max_int min_int (-(1 lsl 62))))

let law_arange_f (F dt, (start, (stop, (sign, step)))) =
  let start = Float.of_int start /. 4. and stop = Float.of_int stop /. 4. in
  let step = Float.of_int (if sign then step else -step) /. 8. in
  let n = Stdlib.max 0 (Float.to_int (Float.ceil ((stop -. start) /. step))) in
  cover "empty" (n = 0);
  let expected =
    Array.init n (fun i ->
        of_float64 dt (Float.fma (Float.of_int i) step start))
  in
  equal_elements dt expected (Nx.to_array (Nx.arange_f dt start stop step))

(* The ends are [start] and [stop] as stored, the value at [i] between them is
   [start + i d] by one fma, [d = (stop - start) / div] rounded, and every value
   lies between the ends. *)
let law_linspace (F dt, (n, (start, (stop, endpoint)))) =
  let start = Float.of_int start /. 3. and stop = Float.of_int stop /. 7. in
  let x = Nx.to_array (Nx.linspace dt ~endpoint start stop n) in
  cover "no value" (n = 0);
  cover "one value" (n = 1);
  cover "without the end" (not endpoint);
  equal ~msg:"count" int n (Array.length x);
  let lo = D.of_float dt (Float.min start stop)
  and hi = D.of_float dt (Float.max start stop) in
  Array.iter
    (fun v ->
      at_least ~msg:"above the lower end" float_exact ~than:lo v;
      at_most ~msg:"below the upper end" float_exact ~than:hi v)
    x;
  let div = Float.of_int (if endpoint then n - 1 else n) in
  let reference i =
    if i = 0 then start
    else if endpoint && n >= 2 && i = n - 1 then stop
    else Float.fma (Float.of_int i) ((stop -. start) /. div) start
  in
  equal_elements dt (Array.init n (fun i -> of_float64 dt (reference i))) x

(* Into a dtype other than a float's, each float64 value is stored as cast
   stores it: integers truncate, a boolean is true where non-zero. *)
let test_linspace_into () =
  equal ~msg:"int32" (array int32)
    (Nx.to_array (Nx.cast Nx.int32 (Nx.linspace Nx.float64 0. 10. 5)))
    (Nx.to_array (Nx.linspace Nx.int32 0. 10. 5));
  equal ~msg:"int32's values" (array int32) [| 0l; 2l; 5l; 7l; 10l |]
    (Nx.to_array (Nx.linspace Nx.int32 0. 10. 5));
  equal ~msg:"uint8 from -1." (array int)
    (Nx.to_array (Nx.cast Nx.uint8 (Nx.linspace Nx.float64 (-1.) 3. 5)))
    (Nx.to_array (Nx.linspace Nx.uint8 (-1.) 3. 5));
  equal ~msg:"bool" (array bool)
    (Nx.to_array (Nx.cast Nx.bool (Nx.linspace Nx.float64 0. 1. 3)))
    (Nx.to_array (Nx.linspace Nx.bool 0. 1. 3));
  equal_elements Nx.complex64
    (Nx.to_array (Nx.cast Nx.complex64 (Nx.linspace Nx.float64 (-1.) 0.5 4)))
    (Nx.to_array (Nx.linspace Nx.complex64 (-1.) 0.5 4))

(* The values linspace's doc states: the first is [start], bits included, and
   the value at [i] is [start + i d] by one fma, [d] the difference rounded,
   divided by [div] and rounded again, as if float64 had no overflow. *)
let linspace_rows =
  let m = max_float in
  [
    ("-0. to 1., 3 values", (true, -0., 1., 3), [ -0.; 0.5; 1. ]);
    ("-0. to 1., 1 value", (true, -0., 1., 1), [ -0. ]);
    ( "1. to infinity, 3 values",
      (true, 1., infinity, 3),
      [ 1.; infinity; infinity ] );
    ("-max_float to max_float, 3 values", (true, -.m, m, 3), [ -.m; 0.; m ]);
    ( "-max_float to max_float, 4 values without the end",
      (false, -.m, m, 4),
      [ -.m; -.m /. 2.; 0.; m /. 2. ] );
    (* Rounded once from the exact quotient, value 1 would end in d57. *)
    ( "-0.1 to 1292132180748160.5, 4 values, d rounded twice",
      (true, -0.1, 1292132180748160.5, 4),
      [ -0.1; 0x1.87baa7e0f7d56p+48; 0x1.87baa7e0f7d57p+49; 1292132180748160.5 ]
    );
  ]

let test_linspace_row (_, (endpoint, start, stop, n), want) =
  equal (elements Nx.float64) want
    (Array.to_list
       (Nx.to_array (Nx.linspace Nx.float64 ~endpoint start stop n)))

let test_logspace () =
  equal (array float_exact) [| 1.; 10.; 100. |]
    (Nx.to_array (Nx.logspace Nx.float32 0. 2. 3));
  equal (array float_exact) [| 1.; 2.; 4.; 8. |]
    (Nx.to_array (Nx.logspace Nx.float64 ~base:2. 0. 3. 4));
  equal (array float_exact) [| 1.; 2.; 4. |]
    (Nx.to_array (Nx.logspace Nx.bfloat16 ~endpoint:false ~base:2. 0. 3. 3))

(* Below float64, the ends are [start] and [stop] as stored, and each value is
   [start (stop / start)^(i / div)] stored once: within one float of [dt] of the
   float64 value [exp (log start + e (log stop - log start))] stored, whose own
   error, a few thousand float64 roundings at most, lies far below one float of
   float32 or narrower. Far ends put [stop / start] past float64's range.
   float64 is held to its bound against exact rows below. *)
let law_geomspace (F dt, (n, ((far, flip), ((m1, m2), ((a, b), endpoint))))) =
  let ea, eb =
    if far then (-(600 + a), 600 + b) else ((a mod 41) - 20, (b mod 41) - 20)
  in
  let start = Float.ldexp (Float.of_int m1) ea
  and stop = Float.ldexp (Float.of_int m2) eb in
  let start, stop = if flip then (stop, start) else (start, stop) in
  cover "a ratio past float64's range" far;
  cover "one value" (n = 1);
  let x = Nx.to_array (Nx.geomspace dt ~endpoint start stop n) in
  equal ~msg:"count" int n (Array.length x);
  if n >= 1 then equal_elements dt [| D.of_float dt start |] [| x.(0) |];
  if endpoint && n >= 2 then
    equal_elements dt [| D.of_float dt stop |] [| x.(n - 1) |];
  let div = if endpoint then n - 1 else n in
  let f = D.float_format dt in
  let lo = Float.log start in
  Array.iteri
    (fun i v ->
      let e = if div > 0 then Float.of_int i /. Float.of_int div else 0. in
      let r = D.of_float dt (Float.exp (lo +. (e *. (Float.log stop -. lo)))) in
      (* An infinite reference, a store past the dtype's range, allows no
         distance: the value must be that infinity. *)
      let bound =
        if Float.is_finite r then
          (f.epsilon *. Float.abs r) +. (f.min_normal *. f.epsilon)
        else 0.
      in
      at_most
        ~msg:(Printf.sprintf "value %d of %g" i r)
        float_exact ~than:bound (gap v r))
    x

(* geomspace's bound, [(7 + 10 |ln r|) u] of the exact value, relative, before
   its store, [r = stop / start] and [u] float64's unit roundoff. A row of
   gen/geomspace.py holds the exact value rounded to float64, one more [u] away:
   the distance to it is within [(8 + 10 |ln r|) u] of the row's value, and the
   factor [1 + 2u] covers [1 / (1 - u)]. *)
let test_geomspace_bound () =
  let u = Float.ldexp 1. (-53) in
  List.iter
    (fun (row : Nx_support.row) ->
      let start = row.args.(0) and stop = row.args.(1) in
      let n = Float.to_int row.args.(2) and i = Float.to_int row.args.(3) in
      let endpoint = row.args.(4) = 1. in
      let v =
        (Nx.to_array (Nx.geomspace Nx.float64 ~endpoint start stop n)).(i)
      in
      let ln_r = Float.abs (Float.log stop -. Float.log start) in
      let bound =
        (8. +. (10. *. ln_r)) *. u *. Float.abs row.value *. (1. +. (2. *. u))
      in
      at_most
        ~msg:
          (Printf.sprintf "geomspace %h %h %d, value %d%s" start stop n i
             (if endpoint then "" else " without the end"))
        float_exact ~than:bound (gap v row.value))
    (Nx_support.golden "geomspace" Nx.float64)

let test_geomspace () =
  equal (array float_exact) [| 1.; 10.; 100.; 1000. |]
    (Nx.to_array (Nx.geomspace Nx.float32 1. 1000. 4));
  equal (array float_exact) [| 1.; 2.; 4.; 8. |]
    (Nx.to_array (Nx.geomspace Nx.float32 ~endpoint:false 1. 16. 4));
  equal (array float_exact) [| 3. |]
    (Nx.to_array (Nx.geomspace Nx.float64 3. 10. 1));
  equal (array float_exact) [||]
    (Nx.to_array (Nx.geomspace Nx.float64 3. 10. 0))

let arange =
  group "arange"
    [
      prop
        "is start, start + step, ... before stop, stored as cast stores an \
         int64"
        ~examples:[ Ranged (D.Int32, 3, 4, 1) ]
        ranged law_arange;
      test "reaches its dtype's bounds" test_arange_bounds;
      raise_rows
        [
          r "Nx.arange" "step 0" (fun () -> Nx.arange Nx.int32 0 4 0);
          r "Nx.arange" "a value above uint8" (fun () ->
              Nx.arange Nx.uint8 0 300 1);
          r "Nx.arange" "a value below uint8" (fun () ->
              Nx.arange Nx.uint8 2 (-2) (-1));
          r "Nx.arange" "a boolean past 1" (fun () -> Nx.arange Nx.bool 0 3 1);
          r "Nx.arange" "more than max_int values" (fun () ->
              Nx.arange Nx.int64 min_int max_int 1);
          r "Nx.arange" "more than max_int values, descending" (fun () ->
              Nx.arange Nx.int64 max_int min_int (-1));
          r "Nx.arange" "more than 2^53 values" (fun () ->
              Nx.arange Nx.int64 0 (1 lsl 54) 1);
        ];
    ]

let arange_f =
  group "arange_f"
    [
      prop "is start + i step rounded once, then stored"
        (Gen.pair float_dtype
           (Gen.pair (Gen.int_range (-8) 8)
              (Gen.pair (Gen.int_range (-8) 8)
                 (Gen.pair Gen.bool (Gen.int_range 1 5)))))
        law_arange_f;
      raise_rows
        [
          r "Nx.arange_f" "step 0" (fun () -> Nx.arange_f Nx.float32 0. 1. 0.);
          r "Nx.arange_f" "an infinite count" (fun () ->
              Nx.arange_f Nx.float32 0. infinity 1.);
          r "Nx.arange_f" "a NaN count" (fun () ->
              Nx.arange_f Nx.float32 nan 1. 1.);
          r "Nx.arange_f" "more than 2^53 values" (fun () ->
              Nx.arange_f Nx.float64 0. 0x1p54 1.);
        ];
    ]

let linspace =
  group "linspace"
    [
      prop "keeps its ends, steps by one fma and lies between its ends"
        ~examples:
          [
            (F D.Float64, (0, (3, (7, true))));
            (F D.Float32, (1, (-6, (14, true))));
            (F D.Float64, (5, (0, (70, false))));
          ]
        (Gen.pair float_dtype
           (Gen.pair (Gen.int_range 0 7)
              (Gen.pair (Gen.int_range (-20) 20)
                 (Gen.pair (Gen.int_range (-20) 20) Gen.bool))))
        law_linspace;
      cases "is start, then start + i d by one fma, past float64's range"
        ~id:(fun (id, _, _) -> id)
        linspace_rows test_linspace_row;
      test "stores into other dtypes as cast stores a float64"
        test_linspace_into;
      raise_rows
        [
          r "Nx.linspace" "a negative count" (fun () ->
              Nx.linspace Nx.float32 0. 1. (-1));
          r "Nx.linspace" "more than 2^53 values" (fun () ->
              Nx.linspace Nx.float32 0. 1. (1 lsl 54));
        ];
    ]

let logspace =
  group "logspace"
    [
      test "is exact at exact powers" test_logspace;
      raise_rows
        [
          r "Nx.logspace" "a negative count" (fun () ->
              Nx.logspace Nx.float32 0. 1. (-1));
          r "Nx.logspace" "more than 2^53 values" (fun () ->
              Nx.logspace Nx.float32 0. 1. (1 lsl 54));
        ];
    ]

let geomspace =
  group "geomspace"
    [
      prop "keeps its ends and is one float of its ratio's power, below float64"
        ~examples:
          [ (F D.Float32, (1, ((false, false), ((3, 5), ((10, 30), true))))) ]
        (Gen.pair narrow_dtype
           (Gen.pair (Gen.int_range 0 7)
              (Gen.pair
                 (Gen.pair Gen.bool Gen.bool)
                 (Gen.pair
                    (Gen.pair (Gen.int_range 1 7) (Gen.int_range 1 7))
                    (Gen.pair
                       (Gen.pair (Gen.int_range 0 400) (Gen.int_range 0 400))
                       Gen.bool)))))
        law_geomspace;
      test "is within its bound of the exact value at float64"
        test_geomspace_bound;
      test "is exact at exact powers, of one value and of none" test_geomspace;
      raise_rows
        [
          r "Nx.geomspace" "a zero start" (fun () ->
              Nx.geomspace Nx.float32 0. 1. 3);
          r "Nx.geomspace" "negative ends" (fun () ->
              Nx.geomspace Nx.float32 (-1.) (-2.) 3);
          r "Nx.geomspace" "an infinite end" (fun () ->
              Nx.geomspace Nx.float32 1. infinity 3);
          r "Nx.geomspace" "a negative count" (fun () ->
              Nx.geomspace Nx.float32 1. 2. (-1));
        ];
    ]

(* Eye *)

let law_eye (D.Any dt, (n, (m, k))) =
  let x = Nx.to_array (Nx.eye ~m ~k dt n) in
  cover "no element" (n * m = 0);
  cover "off the matrix" (k >= m || -k >= n);
  equal_elements dt
    (Array.init (n * m) (fun j ->
         if (j mod m) - (j / m) = k then D.one dt else D.zero dt))
    x

(* Whole on both devices, on one, and split along each axis. *)
let eye_placements =
  [ S2.on; Nx.Placement.device S2.v (m 1); S2.split ~axis:0; S2.split ~axis:1 ]

(* [eye_at] at each placement lies there and holds the host value's elements,
   where a split cuts an odd extent and where the diagonal leaves the matrix
   too. *)
let law_eye_at (D.Any dt, (n, (m, k))) =
  let host = Array.to_list (Nx.to_array (Nx.eye ~m ~k dt n)) in
  cover "no element" (n * m = 0);
  cover "off the matrix" (k >= m || -k >= n);
  cover "an odd extent" (n mod 2 = 1 || m mod 2 = 1);
  List.iter
    (fun p ->
      let y = Nx.eye_at ~m ~k p dt n in
      let msg = Format.asprintf "%a" Nx.Placement.pp p in
      equal ~msg (placement ()) p (Nx.placement y);
      equal ~msg (elements dt) host (Array.to_list (Nx.to_array y)))
    eye_placements

let eye =
  group "eye"
    [
      prop "is one where column - row = k"
        (Gen.pair dtype
           (Gen.pair (Gen.int_range 0 4)
              (Gen.pair (Gen.int_range 0 4) (Gen.int_range (-5) 5))))
        law_eye;
      prop "holds its elements at eye_at wherever it lies"
        (Gen.pair dtype
           (Gen.pair (Gen.int_range 0 5)
              (Gen.pair (Gen.int_range 0 5) (Gen.int_range (-7) 7))))
        law_eye_at;
      test "defaults to the square main diagonal" (fun () ->
          equal (array int32) [| 1l; 0l; 0l; 1l |]
            (Nx.to_array (Nx.eye Nx.int32 2)));
      raise_rows
        [
          r "Nx.eye" "a negative n" (fun () -> Nx.eye Nx.float32 (-1));
          r "Nx.eye" "a negative m" (fun () -> Nx.eye ~m:(-2) Nx.float32 2);
          r "Nx.eye" "extents past 2^53" (fun () ->
              Nx.eye Nx.float32 (1 lsl 27));
        ];
    ]

(* Placements *)

(* A creation's host form and its [_at] form: [lies p] is where the [_at] form
   at [p] lies, [p] itself but for a 0-d value. *)
type pair =
  | Pair : {
      name : string;
      dtype : ('v, 's) D.t;
      host : unit -> ('v, 's, Nx.host) Nx.t;
      at : 'd. 'd Nx.Placement.t -> ('v, 's, 'd) Nx.t;
      lies : 'd. 'd Nx.Placement.t -> 'd Nx.Placement.t;
    }
      -> pair

(* An [_at] form, polymorphic in its brand. *)
type ('v, 's) at = { f : 'd. 'd Nx.Placement.t -> ('v, 's, 'd) Nx.t }

let pair name dtype host at =
  Pair { name; dtype; host; at = at.f; lies = Fun.id }

let pairs =
  let f32 = Nx.float32 in
  [
    pair "zeros" f32
      (fun () -> Nx.zeros f32 [| 4; 3 |])
      { f = (fun p -> Nx.zeros_at p f32 [| 4; 3 |]) };
    pair "ones" Nx.int8
      (fun () -> Nx.ones Nx.int8 [| 4; 3 |])
      { f = (fun p -> Nx.ones_at p Nx.int8 [| 4; 3 |]) };
    pair "full" f32
      (fun () -> Nx.full f32 [| 4; 3 |] 2.5)
      { f = (fun p -> Nx.full_at p f32 [| 4; 3 |] 2.5) };
    Pair
      {
        name = "scalar";
        dtype = Nx.int32;
        host = (fun () -> Nx.scalar Nx.int32 7l);
        at = (fun p -> Nx.scalar_at p Nx.int32 7l);
        lies = Nx.Placement.uncut;
      };
    pair "arange" Nx.int64
      (fun () -> Nx.arange Nx.int64 3 19 2)
      { f = (fun p -> Nx.arange_at p Nx.int64 3 19 2) };
    pair "arange_f" f32
      (fun () -> Nx.arange_f f32 0.5 4.5 0.5)
      { f = (fun p -> Nx.arange_f_at p f32 0.5 4.5 0.5) };
    pair "linspace" Nx.float64
      (fun () -> Nx.linspace Nx.float64 (-1.) 2. 7)
      { f = (fun p -> Nx.linspace_at p Nx.float64 (-1.) 2. 7) };
    pair "logspace" f32
      (fun () -> Nx.logspace f32 ~base:2. 0. 5. 6)
      { f = (fun p -> Nx.logspace_at p f32 ~base:2. 0. 5. 6) };
    pair "geomspace" Nx.float64
      (fun () -> Nx.geomspace Nx.float64 1. 1000. 5)
      { f = (fun p -> Nx.geomspace_at p Nx.float64 1. 1000. 5) };
    pair "eye" Nx.uint8
      (fun () -> Nx.eye ~m:5 ~k:1 Nx.uint8 4)
      { f = (fun p -> Nx.eye_at ~m:5 ~k:1 p Nx.uint8 4) };
    pair "fftfreq" Nx.float64
      (fun () -> Nx.fftfreq Nx.float64 ~d:0.5 9)
      { f = (fun p -> Nx.fftfreq_at p Nx.float64 ~d:0.5 9) };
    pair "rfftfreq" f32
      (fun () -> Nx.rfftfreq f32 8)
      { f = (fun p -> Nx.rfftfreq_at p f32 8) };
    pair "hann" Nx.float64
      (fun () -> Nx.hann Nx.float64 6)
      { f = (fun p -> Nx.hann_at p Nx.float64 6) };
  ]

(* The host form lies on the host; the [_at] form at a split lies there, each
   device holding its window, and holds the host form's elements. *)
let test_pair (Pair { dtype; host; at; lies; _ }) =
  let h = host () in
  equal ~msg:"host form" (placement ()) Nx.Host.on (Nx.placement h);
  let p = S2.split ~axis:0 in
  let y = at p in
  equal ~msg:"_at form" (placement ()) (lies p) (Nx.placement y);
  (* A split of [n] elements over two devices gives the first [n / 2] rounded
     up; a 0-d value lies whole on each. *)
  let window j =
    let s = Array.copy (Nx.shape y) in
    if Array.length s > 0 then begin
      let n = s.(0) in
      s.(0) <- (if j < n mod 2 then (n / 2) + 1 else n / 2)
    end;
    s
  in
  Iarray.iteri
    (fun j a ->
      equal
        ~msg:(Printf.sprintf "device %d's window" j)
        (array int) (window j)
        (Iarray.to_array (Nx_array.Layout.shape (Nx_array.layout a))))
    (Nx.Repr.shards ~by:"test" y);
  equal_elements dtype (Nx.to_array h) (Nx.to_array y)

(* Placements over two devices, and shapes of up to three axes: an [_at] form
   lies at its placement where the shape has every axis it cuts, and raises
   naming itself elsewhere. *)
let placement_gen =
  Gen.of_list ~pp:Nx.Placement.pp
    [
      S2.on;
      S2.split ~axis:0;
      S2.split ~axis:1;
      S2.split ~axis:2;
      Nx.Placement.device S2.v (m 1);
    ]

let law_at (p, (s, v)) =
  let cut = not (Nx.Placement.equal Nx.Placement.(closed (uncut p)) p) in
  let lacks =
    List.exists
      (fun a -> Nx.Placement.equal p (S2.split ~axis:a) && a >= Array.length s)
      [ 0; 1; 2 ]
  in
  cover "cuts an axis the shape lacks" lacks;
  cover "cuts an axis the shape has" (cut && not lacks);
  if lacks then invalid ~by:"Nx.full_at" (fun () -> Nx.full_at p Nx.float32 s v)
  else
    let y = Nx.full_at p Nx.float32 s v in
    equal (placement ()) p (Nx.placement y);
    let stored = D.of_float D.Float32 v in
    equal_elements D.Float32 (Array.make (numel s) stored) (Nx.to_array y)

let test_scalar_at_uncut () =
  let mesh = Nx.Mesh.v S2.v [ ("x", 2) ] in
  List.iter
    (fun p ->
      let y = Nx.scalar_at p Nx.float32 1.5 in
      equal (placement ()) S2.on (Nx.placement y);
      equal (array float_exact) [| 1.5 |] (Nx.to_array y))
    [
      S2.split ~axis:0;
      S2.split ~axis:3;
      Nx.Placement.mesh mesh [ (1, [ "x" ]) ];
    ]

let at_forms =
  group "_at forms"
    [
      cases
        "each holds its host form's elements at a split, each device its window"
        ~id:(fun (Pair { name; _ }) -> name)
        pairs test_pair;
      prop
        "full_at lies at its placement, or raises naming itself where it cuts \
         an axis the shape lacks"
        (Gen.pair placement_gen (Gen.pair shape (Gen.float_range (-4.) 4.)))
        law_at;
      test "scalar_at lies whole on each device however its placement cuts"
        test_scalar_at_uncut;
      raise_rows
        [
          r "Nx.zeros_at" "a cut of an axis the shape lacks" (fun () ->
              Nx.zeros_at (S2.split ~axis:1) Nx.float32 [| 4 |]);
          r "Nx.arange_at" "a cut of an axis the shape lacks" (fun () ->
              Nx.arange_at (S2.split ~axis:1) Nx.int32 0 4 1);
          r "Nx.eye_at" "a cut of an axis the shape lacks" (fun () ->
              Nx.eye_at (S2.split ~axis:2) Nx.float32 3);
          r "Nx.hann_at" "a cut of an axis the shape lacks" (fun () ->
              Nx.hann_at (S2.split ~axis:1) Nx.float32 8);
          r "Nx.ones_at" "a negative extent, as ones" (fun () ->
              Nx.ones_at S2.on Nx.float32 [| -1 |]);
          r "Nx.full_at" "an int above uint8, as full" (fun () ->
              Nx.full_at S2.on Nx.uint8 [| 2 |] 256);
        ];
    ]

(* Beside a reference *)

let test_like_placement () =
  let s = [| 4; 2 |] in
  let x = Nx.place (S2.split ~axis:0) (Nx.zeros Nx.float32 s) in
  let at y = Nx.placement y in
  equal (placement ()) (S2.split ~axis:0) (at (Nx.zeros_like x));
  equal (placement ()) (S2.split ~axis:0) (at (Nx.ones_like x));
  equal (placement ()) (S2.split ~axis:0) (at (Nx.full_like x 2.));
  equal (placement ()) S2.on (at (Nx.scalar_like x 2.));
  equal (array float_exact) (Array.make 8 0.) (Nx.to_array (Nx.zeros_like x));
  equal (array float_exact) (Array.make 8 2.) (Nx.to_array (Nx.full_like x 2.));
  equal (array float_exact) (Array.make 8 1.) (Nx.to_array (Nx.ones_like x));
  equal (array float_exact) [| 2. |] (Nx.to_array (Nx.scalar_like x 2.))

(* [beside x] is [x]'s placement uncut, and a value of another shape made there
   combines with [x] however [x] is cut. *)
let law_beside p =
  let cut = not (Nx.Placement.equal Nx.Placement.(closed (uncut p)) p) in
  cover "a cut placement" cut;
  cover "an uncut placement" (not cut);
  let x =
    Nx.place p (Nx.arange_f Nx.float32 0. 24. 1. |> Nx.reshape [| 2; 3; 4 |])
  in
  equal (placement ()) Nx.Placement.(closed (uncut p)) (Nx.beside x);
  let k = Nx.arange_f_at (Nx.beside x) Nx.float32 0. 4. 1. in
  let want = Array.init 24 (fun i -> Float.of_int (i + (i mod 4))) in
  equal (array float_exact) want (Nx.to_array (Nx.add x k))

(* A sub-byte reference on a set with kernels: full_like holds its value at
   every element, an odd count of them. *)
let test_like_sub_byte () =
  let check (type v s) (dt : (v, s) D.t) (v : v) =
    let x = Nx.place Count.on (Nx.zeros dt [| 13 |]) in
    equal_elements dt (Array.make 13 v) (Nx.to_array (Nx.full_like x v))
  in
  check D.Int4 (-7);
  check D.Uint4 11;
  check D.Float4_e2m1fn (-3.);
  check D.Bit true

let test_like_host () =
  let x = Nx.create Nx.bool [| 2 |] [| false; false |] in
  equal (placement ()) Nx.Host.on (Nx.placement (Nx.ones_like x));
  equal (array bool) [| true; true |] (Nx.to_array (Nx.ones_like x))

let like =
  group "_like forms"
    [
      test "of a split reference are split, scalar_like whole on each device"
        test_like_placement;
      test "of a host reference are host values" test_like_host;
      test "hold a sub-byte value at every element" test_like_sub_byte;
      raise_rows
        [
          r "Nx.full_like" "an int above uint4" (fun () ->
              Nx.full_like (Nx.zeros Nx.uint4 [| 1 |]) 16);
          r "Nx.scalar_like" "an int above int8" (fun () ->
              Nx.scalar_like (Nx.zeros Nx.int8 [| 1 |]) 128);
        ];
    ]

let beside =
  group "beside"
    [
      prop "is the uncut placement, where a value of another shape combines"
        placement_gen law_beside;
      raise_rows
        [
          (* The doc's example: at [placement x], a vector is cut along its own
             axis, which [add x] reads along axis 1. *)
          r "Nx.add" "a vector made at a split value's placement" (fun () ->
              let x =
                Nx.place (S2.split ~axis:0) (Nx.zeros Nx.float32 [| 4; 3 |])
              in
              Nx.add x (Nx.arange_at (Nx.placement x) Nx.float32 0 3 1));
        ];
    ]

(* Without kernels *)

(* A set no kernel library computes on, as a GPU set is outside a compiler: a
   software device and a device that does not run on the host. *)
let off = Nx_array_support.off_host ()

module Bare = (val Nx.devices [ m 3; off ])

(* [Bare]'s placements: whole on each device, cut along an axis, and each device
   alone. *)
let bare_placements =
  [
    ("on", Bare.on);
    ("split ~axis:0", Bare.split ~axis:0);
    ("software device", Nx.Placement.device Bare.v (m 3));
    ("off the host", Nx.Placement.device Bare.v off);
  ]

(* Each device's window of [x], as its array's shape. *)
let windows x =
  List.map
    (fun a -> Iarray.to_array (Nx_array.Layout.shape (Nx_array.layout a)))
    (Iarray.to_list (Nx.Repr.shards ~by:"test" x))

(* [y] lies where [want] lies, holding [want]'s windows and elements. *)
let same_as ~msg dt want y =
  equal ~msg:(msg ^ ": placement") (placement ()) (Nx.placement want)
    (Nx.placement y);
  equal ~msg:(msg ^ ": windows") (list (array int)) (windows want) (windows y);
  equal ~msg:(msg ^ ": elements") (elements dt)
    (Array.to_list (Nx.to_array want))
    (Array.to_list (Nx.to_array y))

(* Each [_at] form on [Bare] is its host form placed there. *)
let test_bare (Pair { dtype; host; at; lies; _ }) =
  let h = host () in
  List.iter
    (fun (msg, p) -> same_as ~msg dtype (Nx.place (lies p) h) (at p))
    bare_placements

let bare_gen =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    (("split ~axis:1", Bare.split ~axis:1) :: bare_placements)

(* The fills and the forms beside a reference, at every dtype and at [Bare]'s
   placements, are their host values placed there: on no element, on one, and
   over windows a cut leaves uneven or empty. *)
let law_bare ((name, p), (D.Any dt, s)) =
  let axis = if name = "split ~axis:0" then 0 else 1 in
  let cut = String.starts_with ~prefix:"split" name in
  let lacks = cut && Array.length s <= axis in
  cover "cuts an axis the shape lacks" lacks;
  cover "no element" ((not lacks) && numel s = 0);
  cover "one element" ((not lacks) && numel s = 1);
  cover "uneven windows" (cut && (not lacks) && s.(axis) mod 2 = 1);
  cover "an empty window" (cut && (not lacks) && s.(axis) < 2);
  if lacks then invalid ~by:"Nx.zeros_at" (fun () -> Nx.zeros_at p dt s)
  else begin
    let one = D.one dt in
    let zeros = Nx.place p (Nx.zeros dt s) in
    let ones = Nx.place p (Nx.ones dt s) in
    let scalar = Nx.place Nx.Placement.(closed (uncut p)) (Nx.scalar dt one) in
    same_as ~msg:"zeros_at" dt zeros (Nx.zeros_at p dt s);
    same_as ~msg:"ones_at" dt ones (Nx.ones_at p dt s);
    same_as ~msg:"full_at" dt ones (Nx.full_at p dt s one);
    same_as ~msg:"scalar_at" dt scalar (Nx.scalar_at p dt one);
    same_as ~msg:"zeros_like" dt zeros (Nx.zeros_like ones);
    same_as ~msg:"ones_like" dt ones (Nx.ones_like zeros);
    same_as ~msg:"full_like" dt ones (Nx.full_like zeros one);
    same_as ~msg:"scalar_like" dt scalar (Nx.scalar_like zeros one)
  end

(* eye_at, which reads its coordinates, at every dtype and at [Bare]'s
   placements, is its host form placed there, at odd extents among them. *)
let law_bare_eye ((name, p), (D.Any dt, (n, (m, k)))) =
  cover "an odd count of elements" (n * m mod 2 = 1);
  cover "a sub-byte dtype" (D.bits dt < 8);
  same_as ~msg:name dt (Nx.place p (Nx.eye ~m ~k dt n)) (Nx.eye_at ~m ~k p dt n)

let mib = 1 lsl 20

(* [f ()] with the host's budget at what it holds plus [extra] bytes, once its
   collected memory has returned. One round of collection can leave memory that
   a later cycle collects, which an allocation in [f] then reclaims and fits
   in. *)
let under_host_budget extra f =
  for _ = 1 to 4 do
    Gc.full_major ();
    Rig.free_cache Rig.host
  done;
  let budget = Rig.budget Rig.host in
  Rig.set_budget Rig.host (Rig.allocated Rig.host + extra);
  Fun.protect ~finally:(fun () -> Rig.set_budget Rig.host budget) f

(* [x], off the host, holds [want]'s elements: compared on the host. *)
let equal_on_host ~msg want x =
  equal ~msg (array bool) [| true |]
    (Nx.to_array (Nx.array_equal want (Nx.place Nx.Host.on x)))

(* The last byte of [x]'s one array. *)
let last_byte x =
  let b = Nx_array.buffer (Iarray.get (Nx.Repr.shards ~by:"test" x) 0) in
  let last = Bytes.create 1 in
  Rig.Buffer.blit_to_bytes b (Rig.Buffer.length b - 1) last 0 1;
  Char.code (Bytes.get last 0)

(* A creation of more than a slab off the host, 32 MiB a slab, holds its host
   form's bits: slabs that cut rows of every axis, and float4 runs that start
   inside a byte and end on an odd count, whose last byte keeps its spare bits
   zero. *)
let test_bare_slabs () =
  let p = Nx.Placement.device Bare.v off in
  let key = Nx.Rng.key 7 in
  let draw f = Nx.Rng.with_key key f in
  let s = [| 2; 5; 1_000_001 |] in
  equal_on_host ~msg:"bits_at int32"
    (draw (fun () -> Nx.Rng.bits s))
    (draw (fun () -> Nx.Rng.bits_at p s));
  let f4 = Nx.float4_e2m1fn and s = [| 3; 5; 7_000_001 |] in
  let y = draw (fun () -> Nx.Rng.uniform_at p f4 s) in
  equal_on_host ~msg:"uniform_at float4"
    (draw (fun () -> Nx.Rng.uniform f4 s))
    y;
  equal ~msg:"spare bits" int 0 (last_byte y lsr 4)

(* A creation larger than the host may hold lies on the device: off the host the
   host holds a slab and its staging, about 64 MiB, of a 128 MiB window, and on
   a software device, whose memory the host addresses, none. *)
let test_bare_budget () =
  let n = 128 * mib / 4 in
  let want = Nx.arange Nx.int32 0 n 1 in
  let off_host = Nx.Placement.device Bare.v off in
  let y =
    under_host_budget (100 * mib) (fun () ->
        Nx.arange_at off_host Nx.int32 0 n 1)
  in
  equal_on_host ~msg:"off the host" want y;
  let soft = Nx.Placement.device Bare.v (m 3) in
  let y = under_host_budget 0 (fun () -> Nx.arange_at soft Nx.int32 0 n 1) in
  equal_on_host ~msg:"software device" want y

(* A creation whose bytes are all one byte sets them on the device, with no host
   memory: under a host budget of no more than the host holds, each holds its
   host form's elements, a sub-byte one's spare bits zero, and float8's -0, the
   one byte 0x80, its own bits; while a value of other bytes, computed on the
   host, raises: 1.5, and -0 of float32, float16 and bfloat16, whose zero bytes
   are not all of them. *)
let test_bare_fill () =
  let p = Nx.Placement.device Bare.v off in
  let made =
    under_host_budget 0 (fun () ->
        ( Nx.zeros_at p Nx.float32 [| 1000 |],
          Nx.full_at p Nx.int32 [| 3; 5 |] (-1l),
          Nx.ones_at p Nx.int8 [| 7 |],
          Nx.full_at p Nx.int4 [| 7 |] (-3),
          Nx.ones_at p Nx.bool [| 0 |],
          Nx.full_at p Nx.float8_e4m3fn [| 5 |] (-0.) ))
  in
  let zeros, ones32, ones8, int4, empty, f8 = made in
  same_as ~msg:"float8 -0" Nx.float8_e4m3fn
    (Nx.place p (Nx.full Nx.float8_e4m3fn [| 5 |] (-0.)))
    f8;
  equal_on_host ~msg:"zeros" (Nx.zeros Nx.float32 [| 1000 |]) zeros;
  equal_on_host ~msg:"int32 -1" (Nx.full Nx.int32 [| 3; 5 |] (-1l)) ones32;
  equal_on_host ~msg:"int8 ones" (Nx.ones Nx.int8 [| 7 |]) ones8;
  equal_on_host ~msg:"int4 -3" (Nx.full Nx.int4 [| 7 |] (-3)) int4;
  equal ~msg:"int4 spare bits" int 0 (last_byte int4 lsr 4);
  equal_on_host ~msg:"no element" (Nx.ones Nx.bool [| 0 |]) empty;
  let raises msg dt v =
    raises_match ~msg
      (function Rig.Out_of_memory _ -> true | _ -> false)
      (fun () ->
        under_host_budget 0 (fun () -> ignore (Nx.full_at p dt [| 1000 |] v)))
  in
  raises "float32 1.5" Nx.float32 1.5;
  raises "float32 -0" Nx.float32 (-0.);
  raises "float16 -0" Nx.float16 (-0.);
  raises "bfloat16 -0" Nx.bfloat16 (-0.)

(* The operations an extent receives while [f] runs, each as its name and its
   count of operands: one of no operands computes, and the first that reads an
   operand ends [f]. *)
exception Reads

let staged f =
  let seen = ref [] in
  let rule (type r) _ ~by (op : r Nx.Prim.t) : r =
    let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
    seen := (Nx.Prim.name op, List.length xs) :: !seen;
    match xs with [] -> Nx.Prim.eval ~by op | _ :: _ -> raise Reads
  in
  (match Nx.Prim.interpret ~name:"test.staged" Extent rule (fun _ -> f ()) with
  | () -> ()
  | exception Reads -> ());
  List.rev !seen

let test_bare_computes () =
  let x = Nx.zeros_at Bare.on Nx.float32 [| 2 |] in
  raises_match (Exn.invalid_arg ~sub:"has no kernels to compute Map") (fun () ->
      Nx.add x x);
  named ~by:"Nx.add" (fun () -> ignore (Nx.add x x))

(* On [Bare], an extent that stages eye_at stages no operation that reads an
   operand there. *)
let test_bare_staged () =
  let ops = staged (fun () -> ignore (Nx.eye_at Bare.on Nx.float32 3)) in
  equal
    (list (Windtrap.pair string int))
    []
    (List.filter (fun (_, n) -> n > 0) ops)

(* [f ()] under an interpretation of [reach] whose rule computes what it
   receives now, as a staged program evaluated at once does. *)
let under reach f =
  let rule (type r) _ ~by (op : r Nx.Prim.t) : r = Nx.Prim.eval ~by op in
  Nx.Prim.interpret ~name:"test.now" reach rule (fun _ -> f ())

(* Each [_at] form on [Bare] is its host form placed there under an
   interpretation that reaches its values alone, and under an extent that
   computes what it receives. *)
let test_bare_interpreted (Pair { dtype; host; at; lies; _ }) =
  let p = Bare.on in
  let want = Nx.place (lies p) (host ()) in
  same_as ~msg:"Values" dtype want (under Values (fun () -> at p));
  same_as ~msg:"Extent" dtype want (under Extent (fun () -> at p))

(* An operation whose result needs no element of its operands, as [f] of values
   placed at a placement. *)
type shortcut =
  | Shortcut : {
      name : string;
      dtype : ('w, 'r) D.t;
      f : 'd. 'd Nx.Placement.t -> ('w, 'r, 'd) Nx.t;
    }
      -> shortcut

let shortcut name dtype (f : ('w, 'r) at) = Shortcut { name; dtype; f = f.f }

let shortcuts =
  let f64 = Nx.float64 in
  let ints p =
    Nx.place p (Nx.create Nx.int32 [| 2; 2 |] [| 1l; 2l; 3l; 4l |])
  in
  let zeros p s = Nx.place p (Nx.zeros f64 s) in
  [
    shortcut "isnan of int32" Nx.bool { f = (fun p -> Nx.isnan (ints p)) };
    shortcut "isinf of int32" Nx.bool { f = (fun p -> Nx.isinf (ints p)) };
    shortcut "isfinite of bool" Nx.bool
      { f = (fun p -> Nx.isfinite (Nx.place p (Nx.ones Nx.bool [| 3 |]))) };
    shortcut "pad of no element" f64
      { f = (fun p -> Nx.pad [| (1, 2) |] 5. (zeros p [| 0 |])) };
    shortcut "matrix_power a 0" f64
      { f = (fun p -> Nx.matrix_power (zeros p [| 2; 3; 3 |]) 0) };
    shortcut "pinv of an empty matrix" f64
      { f = (fun p -> Nx.pinv (zeros p [| 0; 3 |])) };
    shortcut "matrix_rank of empty matrices" Nx.int64
      { f = (fun p -> Nx.matrix_rank (zeros p [| 2; 3; 0 |])) };
    shortcut "lstsq of an empty matrix" f64
      {
        f =
          (fun p ->
            let a = zeros p [| 3; 0 |] and b = zeros p [| 3 |] in
            let x, _, _, _ = Nx.lstsq f64 a b in
            x);
      };
    shortcut "conv with no tap" f64
      { f = (fun p -> Nx.conv (zeros p [| 1; 4; 3 |]) (zeros p [| 2; 0; 3 |])) };
    shortcut "lexsort of rows of no column" Nx.int64
      { f = (fun p -> Nx.lexsort (zeros p [| 3; 0 |])) };
    shortcut "array_equal of two shapes" Nx.bool
      { f = (fun p -> Nx.array_equal (zeros p [| 2 |]) (zeros p [| 3 |])) };
    shortcut "searchsorted among no key" Nx.int64
      {
        f =
          (fun p ->
            Nx.searchsorted ~side:`Left (zeros p [| 0 |]) (zeros p [| 3 |]));
      };
    shortcut "searchsorted_along_axis among no key" Nx.int64
      {
        f =
          (fun p ->
            Nx.searchsorted_along_axis ~axis:1 ~side:`Left
              (zeros p [| 2; 0 |])
              (zeros p [| 2; 3 |]));
      };
  ]

(* Each raises on [Bare], naming itself and the missing kernels, and on a set
   with kernels is its host result placed there. *)
let test_shortcut (Shortcut { name; dtype; f }) =
  let by = "Nx." ^ List.hd (String.split_on_char ' ' name) in
  raises_match (Exn.invalid_arg ~sub:"has no kernels to compute") (fun () ->
      f Bare.on);
  named ~by (fun () -> ignore (f Bare.on));
  same_as ~msg:"with kernels" dtype (Nx.place S2.on (f Nx.Host.on)) (f S2.on)

(* Over operands cut along an axis or read through strided and broadcast views,
   on a set with kernels, each holds its host result's elements and lies where
   the routing rule puts it: a cut of an axis the result keeps cuts it alike,
   and one the result drops closes whole on each device. *)
let test_shortcut_views () =
  let f64 = Nx.float64 in
  let split a x = Nx.place (S2.split ~axis:a) x in
  let whole x = Nx.place S2.on x in
  let cut x = split 0 x in
  let check msg dt at host y =
    equal ~msg:(msg ^ ": placement") (placement ()) at (Nx.placement y);
    equal ~msg (elements dt)
      (Array.to_list (Nx.to_array host))
      (Array.to_list (Nx.to_array y))
  in
  let z s = Nx.zeros f64 s in
  let a = Nx.create f64 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let row = Nx.create f64 [| 5 |] [| 1.; 2.; 3.; 4.; 5. |] in
  let ints = Nx.create Nx.int32 [| 2; 3 |] [| 1l; 2l; 3l; 4l; 5l; 6l |] in
  let rows = S2.split ~axis:0 in
  check "array_equal, a split operand" Nx.bool S2.on
    (Nx.array_equal (z [| 4 |]) (z [| 3 |]))
    (Nx.array_equal (cut (z [| 4 |])) (cut (z [| 3 |])));
  check "array_equal, uneven windows" Nx.bool S2.on
    (Nx.array_equal (z [| 3 |]) (z [| 2 |]))
    (Nx.array_equal (cut (z [| 3 |])) (cut (z [| 2 |])));
  check "matrix_rank, a split batch" Nx.int64 rows
    (Nx.matrix_rank (z [| 2; 3; 0 |]))
    (Nx.matrix_rank (cut (z [| 2; 3; 0 |])));
  check "pinv, a split batch" f64 rows
    (Nx.pinv (z [| 2; 0; 3 |]))
    (Nx.pinv (cut (z [| 2; 0; 3 |])));
  check "lexsort, split rows of no column" Nx.int64 rows
    (Nx.lexsort (z [| 4; 0 |]))
    (Nx.lexsort (cut (z [| 4; 0 |])));
  let widths = [| (0, 0); (1, 1); (0, 0) |] in
  check "pad of no element, a cut of a kept axis" f64 (S2.split ~axis:2)
    (Nx.pad widths 5. (z [| 2; 0; 5 |]))
    (Nx.pad widths 5. (split 2 (z [| 2; 0; 5 |])));
  (* The channels, which a convolution sums: their cut closes, as with taps,
     though the result has as many channels. *)
  let x = z [| 1; 4; 3 |] and w = z [| 3; 0; 3 |] in
  check "conv with no tap, cut channels" f64 S2.on (Nx.conv x w)
    (Nx.conv (split 2 x) (whole w));
  check "array_equal, a transposed operand" Nx.bool S2.on
    (Nx.array_equal (Nx.transpose a) (z [| 3; 3 |]))
    (Nx.array_equal (Nx.transpose (whole a)) (whole (z [| 3; 3 |])));
  check "array_equal, a broadcast operand" Nx.bool S2.on
    (Nx.array_equal (Nx.broadcast_to [| 4; 5 |] row) row)
    (Nx.array_equal (Nx.broadcast_to [| 4; 5 |] (whole row)) (whole row));
  check "isinf, a split transposed operand" Nx.bool (S2.split ~axis:1)
    (Nx.isinf (Nx.transpose ints))
    (Nx.isinf (Nx.transpose (cut ints)))

(* A shortcut whose result's shape is not its operand's loops over one position
   per lane it keeps, however large the operand: here a broadcast view of 10^8
   elements. *)
let test_shortcut_cost () =
  let row = Nx.place Count.on (Nx.ones Nx.float32 [| 10_000 |]) in
  let big = Nx.broadcast_to [| 10_000; 10_000 |] row in
  C.reset ();
  let y = Nx.array_equal big row in
  less ~msg:"positions" int ~than:10 (C.positions ());
  equal (array bool) [| false |] (Nx.to_array y)

(* Under an extent, a shortcut over a concrete operand on [Bare] reaches the
   interpretation with its operand. *)
let test_shortcut_received () =
  let a = Nx.zeros_at Bare.on Nx.float64 [| 3; 3 |] in
  equal
    (list (Windtrap.pair string int))
    [ ("Map", 1) ]
    (staged (fun () -> ignore (Nx.matrix_power a 0)))

(* A donated value another operation consumed is dead: a predicate of an integer
   value, which reads no element of it, still raises, naming itself. *)
let test_predicate_dead () =
  let dead () =
    let x = Nx.create Nx.int32 [| 2 |] [| 1l; 2l |] in
    let _ = Nx.neg (Nx.donate x) in
    x
  in
  invalid ~by:"Nx.isinf" (fun () -> Nx.isinf (dead ()));
  invalid ~by:"Nx.isfinite" (fun () -> Nx.isfinite (dead ()))

let bare =
  group "a set without kernels"
    [
      cases "each _at form is its host form placed"
        ~id:(fun (Pair { name; _ }) -> name)
        pairs test_bare;
      prop "fills and forms beside a reference are host values placed"
        ~examples:
          [
            (("split ~axis:1", Bare.split ~axis:1), (D.Any D.Float32, [| 3 |]));
            (("on", Bare.on), (D.Any D.Int4, [| 2; 0 |]));
            ( ("off the host", Nx.Placement.device Bare.v off),
              (D.Any D.Bit, [||]) );
            (("split ~axis:0", Bare.split ~axis:0), (D.Any D.Uint8, [| 3 |]));
            (("split ~axis:0", Bare.split ~axis:0), (D.Any D.Bool, [| 1; 2 |]));
          ]
        (Gen.pair bare_gen (Gen.pair dtype shape))
        law_bare;
      prop "eye_at is its host form placed"
        ~examples:
          [
            ( ("off the host", Nx.Placement.device Bare.v off),
              (D.Any D.Int4, (3, (5, 1))) );
            ( ("split ~axis:1", Bare.split ~axis:1),
              (D.Any D.Float4_e2m1fn, (1, (7, 0))) );
          ]
        (Gen.pair bare_gen
           (Gen.pair dtype
              (Gen.pair (Gen.int_range 0 5)
                 (Gen.pair (Gen.int_range 0 9) (Gen.int_range (-3) 3)))))
        law_bare_eye;
      test "a creation of many slabs holds its host form's bits" test_bare_slabs;
      test "a creation larger than the host's budget lies on the device"
        test_bare_budget;
      test "a creation of one repeated byte sets it on the device"
        test_bare_fill;
      cases "an operation needing no element raises"
        ~id:(fun (Shortcut { name; _ }) -> name)
        shortcuts test_shortcut;
      test "a shortcut over cut and strided operands holds its elements"
        test_shortcut_views;
      test "a shortcut's work does not grow with its operand" test_shortcut_cost;
      test "under an extent, a shortcut is received with its operand"
        test_shortcut_received;
      test "a predicate of a dead integer value raises" test_predicate_dead;
      test "a computation raises naming the set's missing kernels"
        test_bare_computes;
      test "under an extent, eye_at stages no operation reading an operand"
        test_bare_staged;
      cases "each _at form under an interpretation is its host form placed"
        ~id:(fun (Pair { name; _ }) -> name)
        pairs test_bare_interpreted;
    ]

(* Shapes the values section refuses, for the functions of other sections that
   make a shape from numbers. *)
let other_shapes =
  group "shapes past the layout's limits"
    [
      raise_rows
        [
          r "Nx.create" "33 axes" (fun () ->
              Nx.create Nx.float32 ranked [| 0. |]);
          r "Nx.create" "extents past 2^53" (fun () ->
              Nx.create Nx.float32 huge [||]);
          r "Nx.init" "33 axes" (fun () ->
              Nx.init Nx.float32 ranked (fun _ -> 0.));
          r "Nx.init" "extents past 2^53" (fun () ->
              Nx.init Nx.float32 huge (fun _ -> 0.));
          r "Nx.Rng.uniform" "33 axes" (fun () ->
              Nx.Rng.uniform Nx.float32 ranked);
          r "Nx.Rng.uniform" "extents past 2^53" (fun () ->
              Nx.Rng.uniform Nx.float32 huge);
        ];
    ]

let () =
  exit
    (run "nx creation"
       [
         zeros_ones;
         full;
         scalar;
         arange;
         arange_f;
         linspace;
         logspace;
         geomspace;
         eye;
         at_forms;
         like;
         beside;
         bare;
         other_shapes;
       ])
