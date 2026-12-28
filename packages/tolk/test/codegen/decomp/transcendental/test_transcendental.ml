(* Tests of Tolk.Transcendental: each value's arithmetic and the graph it
   builds, the special values and accuracy of exp2, log2 and sin, and the
   patterns that rewrite the operations into them. *)

open Windtrap
open Tolk
open Dtypes
module T = Transcendental

let rejects f = raises_match (Exn.invalid_arg ?sub:None) f

(* [x ~slot dt] is the scalar parameter [slot], an input nothing folds. *)
let x ?(slot = 0) dt = Shape.param slot dt

(* [at dt f v] is the value of [f] applied to a [dt] input holding [v]. *)
let at dt f v = Interpreter.eval ~params:[ (0, `Float v) ] (f (x dt))

let as_float v =
  match (v :> Dtype.const) with
  | `Float f -> f
  | v -> failf "%a is not a float" (Testable.pp const) v

let as_z v =
  match (v :> Dtype.const) with
  | `Int n -> n
  | v -> failf "%a is not an integer" (Testable.pp const) v

let round dt f = as_float (Dtype.truncate dt (`Float f))

(* Floats and their bits *)

let floats = Dtype.[ Float16; Float32; Float64 ]
let wide = Dtype.[ Float32; Float64 ]

(* The names the goldens give the floats. *)
let name = function
  | Dtype.Float16 -> "half"
  | Float32 -> "float"
  | Float64 -> "double"
  | Bfloat16 -> "bfloat16"
  | dt -> alias dt

(* [named s] is the float a golden's cell [s] names. *)
let named s =
  match List.find_opt (fun dt -> name dt = s) Dtype.(Bfloat16 :: floats) with
  | Some dt -> dt
  | None -> invalid_arg (Printf.sprintf "%S names no float" s)

let width dt = Dtype.bitsize dt
let mantissa dt = snd (Dtype.finfo dt)
let greatest_exponent dt = (1 lsl fst (Dtype.finfo dt)) - 2

(* [of_bits dt z] is the float of [dt] whose bits are [z], and [bits_of dt v]
   the bits of [v]; {!Dtype.bitcast} moves a NaN's bits by hand. *)
let of_bits dt z = as_float (Dtype.bitcast (Dtype.unsigned dt) dt (`Int z))
let bits_of dt v = as_z (Dtype.bitcast dt (Dtype.unsigned dt) (`Float v))

(* [drawn dt ~exponents:(lo, hi)] draws a float of [dt], of either sign, whose
   exponent field is in [lo, hi] and whose mantissa bits are drawn alike. *)
let drawn dt ~exponents:(lo, hi) =
  let open Gen in
  let+ negative = bool and+ e = int_range lo hi and+ m = int64 in
  let m = Bigint.extract (Bigint.of_int64_unsigned m) 0 (mantissa dt) in
  let top = if negative then Bigint.one else Bigint.zero in
  let w = width dt - 1 and p = mantissa dt in
  of_bits dt Bigint.(shift_left top w + shift_left (of_int e) p + m)

(* [rank dt v] is [v]'s place on the ordered line of [dt]'s values: [-0.] lies
   one below [0.], an infinity one past the greatest value. *)
let rank dt v =
  let magnitude = Bigint.extract (bits_of dt v) 0 (width dt - 1) in
  if Float.sign_bit v then Bigint.sub Bigint.minus_one magnitude else magnitude

(* [ulps dt expected actual] is the distance between two values of [dt] on its
   ordered line. A NaN is at no distance from a NaN, and at [max_int] from any
   number. *)
let ulps dt expected actual =
  if Float.is_nan expected || Float.is_nan actual then
    if Float.is_nan expected && Float.is_nan actual then 0 else max_int
  else
    let d = Bigint.abs (Bigint.sub (rank dt expected) (rank dt actual)) in
    if Bigint.fits_int d then Bigint.to_int d else max_int

(* [within_ulp dt u v expected] checks that [u], at the input [v], is within an
   ulp of the correctly rounded [expected]. *)
let within_ulp dt u v expected =
  let actual = as_float (Interpreter.eval ~params:[ (0, `Float v) ] u) in
  at_most int ~than:1
    ~msg:(Printf.sprintf "at %h: %h, correctly rounded %h" v actual expected)
    (ulps dt expected actual)

(* Bit manipulation *)

let exponent_bias =
  group "exponent_bias"
    [
      group "is the bias its golden states"
        [
          Golden.cases "exponent_biases.golden" (fun cell ->
              let dt = dtype_of_cell (cell "dtype") in
              match cell "exponent_bias" with
              | s when String.starts_with ~prefix:"raises" s ->
                  rejects (fun () -> T.exponent_bias dt)
              | s -> equal int (int_of_string s) (T.exponent_bias dt));
        ];
    ]

(* A shift of an integer of a type by a count below its width, or of a finite
   float32 by a count below 31. *)
let shift_case =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp Dtype.[ Int32; Uint32; Int64; Float32 ] in
  let value =
    if Dtype.is_float dt then
      map (fun f -> `Float f) (drawn dt ~exponents:(0, greatest_exponent dt))
    else value_of dt
  in
  let limit = if Dtype.is_float dt then 30 else width dt - 1 in
  let+ v = value and+ n = int_range 0 limit in
  (dt, v, n)

let pp_shift_case ppf (dt, v, n) =
  Format.fprintf ppf "%a %a by %d" Dtype.pp dt Dtype.pp_const v n

let shifted f (dt, v, n) = Interpreter.eval ~params:[ (0, v) ] (f (x dt) n)
let int32s = List.map (fun (v, n) -> (Dtype.Int32, `Int (Bigint.of_int v), n))

let shl =
  group "shl"
    [
      prop "shl x n is x * 2^n, an integer's wrapped at its width"
        ~examples:
          (int32s
             [ (5, 0); (5, 1); (-5, 1); (-1, 3); (7, 3); (1, 31); (-1, 31) ])
        (Gen.with_pp pp_shift_case shift_case)
        (fun ((dt, v, n) as c) ->
          cover (alias dt) true;
          let expected =
            match v with
            | `Float f -> `Float (round dt (Float.ldexp f n))
            | v -> Dtype.truncate dt (`Int Bigint.(shift_left (as_z v) n))
          in
          equal const (expected :> Dtype.const) (shifted T.shl c));
      test "shl raises on a negative count" (fun () ->
          rejects (fun () -> T.shl (x Dtype.Int32) (-1)));
      group "builds the graphs its golden states, with shr's"
        [
          Golden.graph "shifts.golden" (fun () ->
              let i = x Dtype.Int32 and f = x ~slot:1 Dtype.Float32 in
              Ops.sink
                [
                  T.shl i 3;
                  T.shr i 3;
                  T.shl i 0;
                  T.shr i 0;
                  T.shl f 2;
                  T.shr f 2;
                ]);
        ];
    ]

let shr =
  group "shr"
    [
      (* At int32's width less one the divisor is -2^31, so its least value
         gives 1; a float32 quotient of -2^-150 rounds to -0., which floors to
         -0. *)
      prop
        "shr x n is x // 2^n, the divisor read in x's type and a float's \
         quotient rounded before the floor"
        ~examples:
          ((Dtype.Float32, `Float (-.Float.ldexp 1. (-149)), 1)
          :: int32s
               [
                 (5, 0);
                 (5, 1);
                 (-5, 1);
                 (-1, 3);
                 (7, 3);
                 (-7, 3);
                 (-2147483648, 31);
                 (5, 31);
               ])
        (Gen.with_pp pp_shift_case shift_case)
        (fun ((dt, v, n) as c) ->
          cover (alias dt) true;
          let expected =
            match v with
            | `Float f -> `Float (Float.floor (round dt (Float.ldexp f (-n))))
            | v ->
                let d =
                  Dtype.truncate dt (`Int (Bigint.shift_left Bigint.one n))
                in
                `Int (Bigint.floordiv (as_z v) (as_z d))
          in
          equal const expected (shifted T.shr c));
      test "shr raises on a negative count" (fun () ->
          rejects (fun () -> T.shr (x Dtype.Int32) (-1)));
    ]

(* Functions *)

let graphs prefix f =
  group "builds the graph its golden states"
    (List.map
       (fun dt ->
         Golden.graph
           (prefix ^ "_" ^ name dt ^ ".golden")
           (fun () -> Ops.sink [ f (x dt) ]))
       wide)

let xsin =
  group "xsin"
    [
      cases
        "an angle whose bounds lie below the switch-over takes the fast form"
        ~id:name wide (fun dt ->
          let angle lo hi =
            Ops.variable ~dtype:dt "a" (`Float lo) (`Float hi)
          in
          let bounded = angle (-29.) 29. and unbounded = angle (-31.) 31. in
          equal ~msg:"below" Uops.uop
            (T.xsin ~fast:true bounded)
            (T.xsin bounded);
          not_equal ~msg:"across" Uops.uop
            (T.xsin ~fast:true unbounded)
            (T.xsin unbounded));
      graphs "xsin" T.xsin;
      group "builds the fast graph its golden states"
        [ graphs "xsin_fast" (T.xsin ~fast:true) ];
      group "builds the graph its golden states over 100"
        [ graphs "xsin_switch_over" (T.xsin ~switch_over:100.) ];
    ]

let xexp2 =
  group "xexp2"
    [
      cases "xexp2 of a float32 is inf from 128 and 0 below -149"
        ~id:(fun (v, _) -> Printf.sprintf "%g" v)
        [ (128., Float.infinity); (-149., Float.ldexp 1. (-149)); (-151., 0.) ]
        (fun (v, expected) ->
          equal const (`Float expected)
            (at Dtype.Float32 (T.xexp2 ~fused:false) v));
      graphs "xexp2" (T.xexp2 ~fused:false);
    ]

(* Estimates as wrong as [Renderer.seeds] allows: two units from the right
   power, the float64's rounded once, and either bound where it is no normal
   number. At a whole number, past the greatest power and at a NaN they are
   right. *)
let exp2_from =
  let dt = Dtype.Float32 in
  let wrong error d =
    let y = Ops.cast (T.xexp2 ~fused:false (Ops.cast d Dtype.Float64)) dt in
    let off = Ops.bitcast Ops.O.(Ops.bitcast y Int32 + int error) dt in
    let is_whole = Ops.eq d (Ops.alu d Op.Trunc []) in
    let is_finite = Ops.O.(y < float Float.infinity) in
    let small = if error < 0 then 0. else 0x1p-126 in
    Ops.where
      Ops.O.(d < float (-126.))
      (Shape.const_like d (`Float small))
      (Ops.where is_whole y (Ops.where is_finite off y))
  in
  let of_error error = (error, T.exp2_from (wrong error) (x dt)) in
  let built = List.map of_error [ -2; 2 ] in
  let near = Gen.map (round dt) (Gen.float_range (-152.) 130.) in
  let whole = Gen.map Float.of_int (Gen.int_range (-152) 130) in
  let any = drawn dt ~exponents:(0, greatest_exponent dt + 1) in
  let bounds =
    Gen.of_list
      [
        -126.; Float.pred (-126.); -149.; -150.; 0.; -0.; 128.; -174.; 0x1p-149;
      ]
  in
  group "exp2_from"
    [
      prop
        "is within 2 units of the power, and exact at whole numbers, from an \
         estimate no better"
        (Gen.pair
           (Gen.of_list [ -2; 2 ])
           (Gen.one_of [ near; whole; any; Gen.map (round dt) bounds ]))
        (fun (error, v) ->
          let power = round dt (Float.exp2 v) in
          let is_subnormal = 0. < power && power < 0x1p-126 in
          cover "a subnormal power" is_subnormal;
          cover "a normal power" (0x1p-126 <= power && power < Float.infinity);
          let actual =
            Interpreter.eval ~params:[ (0, `Float v) ] (List.assoc error built)
          in
          let is_whole = Float.is_integer v in
          cover "a whole number" is_whole;
          let is_exact = is_whole || power = Float.infinity in
          at_most int
            ~than:(if is_exact then 0 else 2)
            (ulps dt power (as_float actual)));
    ]

let xlog2 =
  group "xlog2"
    [
      test "xlog2 of the least subnormal float32 is -149" (fun () ->
          equal const (`Float (-149.))
            (at Dtype.Float32 T.xlog2 (Float.ldexp 1. (-149))));
      cases "xlog2 of a negative number whose reciprocal overflows is NaN"
        ~id:(fun (dt, _) -> name dt)
        Dtype.[ (Float32, -130); (Float64, -1030) ]
        (fun (dt, e) ->
          equal const (`Float Float.nan) (at dt T.xlog2 (-.Float.ldexp 1. e)));
      cases "xlog2 of -0. is -inf" ~id:name wide (fun dt ->
          equal const (`Float Float.neg_infinity) (at dt T.xlog2 (-0.)));
      graphs "xlog2" T.xlog2;
    ]

let unary = function
  | "xsin" -> T.xsin ?fast:None ?switch_over:None
  | "xsin_fast" -> T.xsin ~fast:true ?switch_over:None
  | "xexp2" -> T.xexp2 ~fused:false
  | "xlog2" -> T.xlog2
  | f -> invalid_arg f

let functions =
  group "functions"
    [
      group "compute each value their golden states"
        [
          Golden.cases ~key:[ "function"; "dtype"; "x" ] "values.golden"
            (fun cell ->
              let dt = named (cell "dtype") in
              equal const
                (const_of_cell (cell "result"))
                (at dt
                   (unary (cell "function"))
                   (as_float (value_of_cell (cell "x")))));
        ];
    ]

let xpow =
  let pow b e =
    as_float
      (Interpreter.eval
         ~params:[ (0, `Float b); (1, `Float e) ]
         (T.xpow (x Dtype.Float32) (x ~slot:1 Dtype.Float32)))
  in
  let negative =
    Gen.map (fun b -> -.Float.abs b) (drawn Dtype.Float32 ~exponents:(117, 137))
  in
  group "xpow"
    [
      cases "anything to the power 0 is 1" ~id:string_of_float
        [ 0.; -0.; 1.; -2.; 0.5; Float.infinity; Float.neg_infinity; Float.nan ]
        (fun b -> equal float_exact 1. (pow b 0.));
      cases "a negative base to a non-integer power is NaN"
        ~id:(fun (b, e) -> Printf.sprintf "%g ^ %g" b e)
        [ (-2., 0.5); (-8., -1.5) ]
        (fun (b, e) -> equal float_exact Float.nan (pow b e));
      test "negative infinity to a non-integer power is not NaN" (fun () ->
          equal float_exact Float.infinity (pow Float.neg_infinity 0.5));
      prop
        "a negative base to an integer power is the power of its magnitude, \
         negated for an odd exponent"
        ~examples:[ (-2., 3); (-2., 2); (-2., -1); (-0.5, 3) ]
        Gen.(
          with_pp
            (fun ppf (b, e) -> Format.fprintf ppf "%h ^ %d" b e)
            (pair negative (int_range (-20) 20)))
        (fun (b, e) ->
          let odd = e land 1 = 1 in
          cover "an odd exponent" odd;
          cover "an even exponent" (not odd);
          let magnitude = pow (-.b) (float_of_int e) in
          equal float_exact
            (if odd then -.magnitude else magnitude)
            (pow b (float_of_int e)));
      (* The greatest odd value of a float is 2^p - 1, for its precision p, and
         every greater one is even, an infinity included. An infinite power of
         -1 is NaN here, as one of 1 is. *)
      cases
        "a negative base is NaN, and has a sign, where the C library's power \
         is and has"
        ~id:name floats (fun dt ->
          let odd = Float.ldexp 1. (mantissa dt + 1) -. 1. in
          let greatest = as_float (Dtype.max dt) in
          let exponents =
            [ 0x1p-14; 0.5; 1.; 1.5; 2.; 3.; odd -. 1.; odd; odd +. 1. ]
            @ [ (odd +. 1.) *. 2.; greatest; Float.infinity; Float.nan ]
          in
          let power = T.xpow (x dt) (x ~slot:1 dt) in
          let special b e f =
            Printf.sprintf "%h ^ %h is %s" b e
              (if Float.is_nan f then "nan"
               else if Float.sign_bit f then "negative"
               else "positive")
          in
          let compare b e =
            if not (b = -1. && Float.abs e = Float.infinity) then
              Interpreter.eval ~params:[ (0, `Float b); (1, `Float e) ] power
              |> as_float |> special b e
              |> equal string (special b e (Float.pow b e))
          in
          List.iter
            (fun b ->
              List.iter
                (fun e ->
                  compare b e;
                  compare b (-.e))
                exponents)
            [ -0.5; -1.; -2.; -3.; Float.neg_infinity ]);
      group "computes each power its golden states"
        [
          Golden.cases
            ~key:[ "dtype"; "base"; "exponent" ]
            ~differs:
              [
                ( "D757",
                  "dtype=half base=-inf exponent=inf"
                  :: "dtype=half base=-inf exponent=-inf"
                  :: List.concat_map
                       (fun dt ->
                         List.concat_map
                           (fun b ->
                             List.map
                               (Printf.sprintf "dtype=%s base=%s exponent=%s"
                                  (name dt) b)
                               [ "inf"; "-inf" ])
                           [
                             "-0x1.0000000000000p+1";
                             "-0x1.0000000000000p-1";
                             "-0x1.8000000000000p+1";
                           ])
                       floats );
              ]
            "pow_values.golden"
            (fun cell ->
              let dt = named (cell "dtype") in
              let params =
                [
                  (0, value_of_cell (cell "base"));
                  (1, value_of_cell (cell "exponent"));
                ]
              in
              equal const
                (const_of_cell (cell "result"))
                (Interpreter.eval ~params (T.xpow (x dt) (x ~slot:1 dt))));
        ];
      test "xpow takes the other floats" (fun () ->
          let others = Dtype.[ Bfloat16; Fp8e4m3; Float16 ] in
          equal (list dtype) others
            (List.map
               (fun dt -> Ops.dtype (T.xpow (x dt) (x ~slot:1 dt)))
               others));
      group "builds the graph its golden states"
        (List.map
           (fun dt ->
             Golden.graph
               ("xpow_" ^ name dt ^ ".golden")
               (fun () -> Ops.sink [ T.xpow (x dt) (x ~slot:1 dt) ]))
           floats);
    ]

(* [int_power dt b e] is [b] to the power [e] in [dt]: [e] factors of [b],
   wrapped at [dt]'s width, for [e >= 0]; [0] for a negative [e], but [1] for a
   base of [1] and [-1] or [1] by the parity of [e] for [-1]. *)
let int_power dt b e =
  let modulus = Bigint.shift_left Bigint.one (width dt) in
  let rec power e =
    if e = 0 then Bigint.one
    else
      let h = power (e / 2) in
      let h = Bigint.rem (Bigint.mul h h) modulus in
      if e mod 2 = 0 then h else Bigint.rem (Bigint.mul h b) modulus
  in
  let z =
    if e >= 0 then power e
    else if Bigint.equal b Bigint.one then Bigint.one
    else if Bigint.equal b Bigint.minus_one then
      if e mod 2 = 0 then Bigint.one else Bigint.minus_one
    else Bigint.zero
  in
  (Dtype.truncate dt (`Int z) :> Dtype.const)

let integers =
  Dtype.[ Int8; Uint8; Int16; Uint16; Int32; Uint32; Int64; Uint64 ]

(* A type, a base of either sign, 1 and -1 among them, and an exponent that is
   negative, small, or past the width, within the range of OCaml's int. *)
let power_case =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp integers in
  let w = width dt and unsigned = Dtype.is_unsigned dt in
  let lo, hi =
    if unsigned then (0, (1 lsl min 62 w) - 1)
    else
      let half = 1 lsl min 62 (w - 1) in
      (-half, half - 1)
  in
  let small = if unsigned then [ 0; 1; 2 ] else [ -1; 0; 1 ] in
  let negative = if unsigned then 0 else 2 in
  let+ b = frequency [ (1, of_list small); (3, int_range lo hi) ]
  and+ e =
    frequency
      [
        (negative, int_range (-9) (-1));
        (1, int_range 0 3);
        (2, int_range w (w + 9));
        (2, int_range 0 hi);
      ]
  in
  (dt, b, e)

let xpow_int =
  let signed = List.filter (fun dt -> not (Dtype.is_unsigned dt)) integers in
  let base =
    Ops.variable ~dtype:Dtype.Uint8 "b" (`Int Bigint.zero)
      (`Int (Bigint.of_int 255))
  in
  let w =
    Ops.variable "w" (`Int Bigint.zero) (`Int (Bigint.shift_left Bigint.one 40))
  in
  let power_at e =
    Interpreter.eval
      ~vars:[ ("b", `Int (Bigint.of_int 3)); ("w", `Int (Bigint.of_int 5)) ]
      (require_some (T.xpow_int base e Dtype.Uint8))
  in
  group "xpow_int"
    [
      prop "a power wraps as repeated products do"
        ~examples:
          (List.concat_map
             (fun dt -> [ (dt, 1, -3); (dt, -1, -3); (dt, -1, -4) ])
             signed
          @ List.map
              (fun dt -> (dt, 3, width dt + 1))
              (List.filter Dtype.is_unsigned integers))
        (Gen.with_pp
           (fun ppf (dt, b, e) ->
             Format.fprintf ppf "%a %d ^ %d" Dtype.pp dt b e)
           power_case)
        (fun (dt, b, e) ->
          cover (alias dt) true;
          cover "a negative exponent" (e < 0);
          cover "1 or -1 to a negative power" (e < 0 && abs b = 1);
          cover "a power that wraps" (abs b >= 2 && e >= width dt);
          let int n = `Int (Bigint.of_int n) in
          let p = require_some (T.xpow_int (x dt) (x ~slot:1 dt) dt) in
          equal const
            (int_power dt (Bigint.of_int b) e)
            (Interpreter.eval ~params:[ (0, int b); (1, int e) ] p));
      cases "refuses a type that is no committed integer" ~id:alias
        Dtype.[ Float32; Weak_int; Bool ]
        (fun dt -> is_none (T.xpow_int (Ops.int 2) (Ops.int 3) dt));
      group "an exponent's bounds"
        [
          test "a weak expression no 64-bit integer holds is refused" (fun () ->
              raises_match (Exn.invalid_arg ~sub:"exponent past 64 bits")
                (fun () -> T.xpow_int base Ops.O.(w * w) Dtype.Uint8));
          (* 3^(5 + 3) = 6561, which is 161 modulo 256 *)
          test "a weak expression a 64-bit integer holds is computed" (fun () ->
              equal const
                (`Int (Bigint.of_int 161))
                (power_at Ops.O.(w + int 3)));
          (* 3 has order 64 modulo 256, which divides 2^70 *)
          test "a literal exponent is computed at any size" (fun () ->
              equal const (`Int Bigint.one)
                (power_at (Ops.const (`Int (Bigint.shift_left Bigint.one 70)))));
        ];
    ]

(* Rewriting *)

let sin d = Ops.alu d Sin []
let all_ops = Op.[ Exp2; Log2; Sin; Sqrt ]

let transcendentals dt =
  let d = x dt in
  Ops.sink [ Ops.exp2 d; Ops.log2 d; sin d; Ops.sqrt d ]

let rewrite ops sink =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() sink
    (After_sources (T.patterns (Op.Set.of_list ops)))

(* [rewritten ~has op dt] is [op] of a [dt] input, rewritten by the patterns of
   a target that has only the operations [has], none by default. *)
let rewritten ?(has = []) op dt =
  match Ops.src (rewrite has (Ops.sink [ op (x dt) ])) with
  | [ u ] -> u
  | _ -> invalid_arg "a sink of one node"

let every_float =
  Dtype.[ Float16; Float32; Float64; Bfloat16; Fp8e4m3; Fp8e5m2fnuz ]

let narrow_floats =
  Dtype.[ Float16; Bfloat16; Fp8e4m3; Fp8e5m2; Fp8e4m3fnuz; Fp8e5m2fnuz ]

let fp8s = Dtype.[ Fp8e4m3; Fp8e5m2; Fp8e4m3fnuz; Fp8e5m2fnuz ]

let transcendental_functions =
  [
    ("exp2", Ops.exp2, T.xexp2 ~fused:false);
    ("log2", Ops.log2, T.xlog2);
    ("sin", sin, T.xsin ?fast:None ?switch_over:None);
  ]

(* Each function's rewrite at each narrow float, and its float32 function. *)
let narrow_rewrites =
  lazy
    (List.concat_map
       (fun (f, op, _) ->
         List.map (fun dt -> ((f, dt), rewritten op dt)) narrow_floats)
       transcendental_functions)

let float32_of =
  lazy
    (List.map
       (fun (f, _, t) -> (f, t (x Dtype.Float32)))
       transcendental_functions)

(* [float32_value f v] is the float32 function [f] at [v], computed once for
   each pair: the 8-bit floats share most of their values. *)
let float32_value =
  let seen = Hashtbl.create 1024 in
  fun f v ->
    let key = (f, Int64.bits_of_float v) in
    match Hashtbl.find_opt seen key with
    | Some y -> y
    | None ->
        let y =
          as_float
            (Interpreter.eval
               ~params:[ (0, `Float v) ]
               (List.assoc f (Lazy.force float32_of)))
        in
        Hashtbl.add seen key y;
        y

(* [decode dt c] is the value of [dt]'s code [c]. *)
let decode dt c =
  as_float (Dtype.bitcast (Dtype.unsigned dt) dt (`Int (Bigint.of_int c)))

(* The rewrite on a narrow float is the float32 function at its widening,
   rounded once to the narrow float: the law checks that composition, at every
   code of each 8-bit float and at drawn codes of the 16-bit ones. It checks no
   accuracy: accuracy.golden holds the 16-bit floats' and none at the values the
   8-bit codes widen to. *)
let narrow_law =
  let functions = List.map (fun (f, _, _) -> f) transcendental_functions in
  let every_8_bit_code =
    List.concat_map
      (fun f ->
        List.concat_map (fun dt -> List.init 256 (fun c -> (f, dt, c))) fp8s)
      functions
  in
  prop
    "on a narrow float, an operation is its float32 function at the widened \
     value, rounded once"
    ~examples:every_8_bit_code
    Gen.(
      with_pp
        (fun ppf (f, dt, c) ->
          Format.fprintf ppf "%s %s 0x%x (%h)" f (alias dt) c (decode dt c))
        (let+ f = of_list functions
         and+ dt = of_list Dtype.[ Float16; Bfloat16 ]
         and+ c = int_range 0 0xffff in
         (f, dt, c)))
    (fun (f, dt, c) ->
      cover f true;
      cover (alias dt) true;
      let v = decode dt c in
      let in_float32 = float32_value f v in
      equal ~msg:(Printf.sprintf "at %h" v) const
        (Dtype.truncate dt (`Float in_float32) :> Dtype.const)
        (Interpreter.eval
           ~params:[ (0, `Float v) ]
           (List.assoc (f, dt) (Lazy.force narrow_rewrites))))

let patterns =
  let same =
    Testable.make
      ~pp:(fun ppf _ -> Format.pp_print_string ppf "<matcher>")
      ~equal:( == )
  in
  let first ops = rewrite ops (transcendentals Dtype.Float32) in
  group "patterns"
    [
      group "rewrite each graph as its golden states"
        (List.map
           (fun dt ->
             Golden.graph
               ("patterns_none_" ^ name dt ^ ".golden")
               (fun () -> rewrite [] (transcendentals dt)))
           every_float
        @ [
            Golden.graph "patterns_all_float.golden" (fun () ->
                rewrite all_ops (transcendentals Float32));
            Golden.graph "patterns_exp2_log2_float.golden" (fun () ->
                rewrite Op.[ Exp2; Log2 ] (transcendentals Float32));
            Golden.graph "patterns_sqrt_bfloat16.golden" (fun () ->
                rewrite Op.[ Exp2; Log2; Sin ] (transcendentals Bfloat16));
          ]);
      test "a target with every operation keeps the graph" (fun () ->
          let sink = transcendentals Dtype.Float32 in
          equal Uops.uop sink (rewrite all_ops sink));
      cases "a target without the operations is left none of them" ~id:name
        every_float (fun dt ->
          equal (list Uops.uop) []
            (List.filter
               (fun u -> List.mem (Ops.op u) all_ops)
               (Ops.toposort ~calls:Enter (rewrite [] (transcendentals dt)))));
      narrow_law;
      cases "an exp2 is fused where the target has a multiply-add" ~id:name
        Dtype.[ Float32; Float64 ]
        (fun dt ->
          equal Uops.uop
            (T.xexp2 ~fused:true (x dt))
            (rewritten ~has:[ Op.Mulacc ] Ops.exp2 dt));
      test "equal arguments give one matcher" (fun () ->
          equal same
            (T.patterns (Op.Set.of_list Op.[ Exp2; Sqrt ]))
            (T.patterns (Op.Set.of_list Op.[ Sqrt; Exp2 ])));
      test "a set gets its own rules after another's" (fun () ->
          let exp2 = first Op.[ Exp2 ] in
          let none = first [] in
          equal Uops.uop exp2 (first Op.[ Exp2 ]);
          equal Uops.uop none (first []));
    ]

(* Special values

   Exact, through the rewrite of each operation, in every float the patterns
   rewrite: IEEE's values at infinities, NaN and zeros, a zero's sign kept by
   the sine, and the sine of a subnormal, which rounds to the subnormal. *)

let sixteen_up = Dtype.[ Float16; Bfloat16; Float32; Float64 ]
let tiny dt = Float.ldexp 1. (1 - T.exponent_bias dt - mantissa dt)

let greatest dt =
  Float.ldexp (2. -. Float.ldexp 1. (-mantissa dt)) (T.exponent_bias dt)

let specials =
  let nan = Float.nan and inf = Float.infinity in
  let c v _ = v in
  let special claim op rows =
    cases claim
      ~id:(fun (dt, v, _) -> Printf.sprintf "%s %h" (alias dt) v)
      (List.concat_map
         (fun dt -> List.map (fun (v, e) -> (dt, v dt, e dt)) rows)
         sixteen_up)
      (fun (dt, v, expected) ->
        equal const (`Float expected)
          (Interpreter.eval ~params:[ (0, `Float v) ] (rewritten op dt)))
  in
  group "special values"
    [
      special
        "sin is NaN at the infinities and NaN, and a zero or a subnormal itself"
        sin
        [
          (c inf, c nan);
          (c (-.inf), c nan);
          (c nan, c nan);
          (c 0., c 0.);
          (c (-0.), c (-0.));
          (tiny, tiny);
          ((fun dt -> -.tiny dt), fun dt -> -.tiny dt);
        ];
      special
        "exp2 is IEEE's at the infinities, NaN, zeros and ±1, and past the \
         greatest value"
        Ops.exp2
        [
          (c inf, c inf);
          (c (-.inf), c 0.);
          (c nan, c nan);
          (c 0., c 1.);
          (c (-0.), c 1.);
          (c 1., c 2.);
          (c (-1.), c 0.5);
          (greatest, c inf);
          ((fun dt -> -.greatest dt), c 0.);
        ];
      special
        "log2 is IEEE's at the infinities, NaN, zeros, 1, 2, 0.5 and below 0"
        Ops.log2
        [
          (c inf, c inf);
          (c 0., c (-.inf));
          (c (-0.), c (-.inf));
          (c (-1.), c nan);
          (c (-.inf), c nan);
          (c nan, c nan);
          (c 1., c 0.);
          (c 2., c 1.);
          (c 0.5, c (-1.));
          ((fun dt -> -.tiny dt), c nan);
        ];
    ]

(* Accuracy

   Each function is within one unit in the last place of the correctly rounded
   result, counted on the ordered line of its type. [accuracy.golden] holds the
   results, mpmath's rounded once to the type, at values drawn from the bits of
   the type (every magnitude, the subnormals, the zeros, the infinities and
   NaN), from the range where the result is neither 0, 1 nor infinite, and for
   the sine near multiples of a quarter turn, where it cancels. *)

let accuracy_of = [ ("exp2", Ops.exp2); ("log2", Ops.log2); ("sin", sin) ]

let accuracy =
  let rewrites =
    lazy
      (List.concat_map
         (fun (f, op) ->
           List.map (fun dt -> ((f, alias dt), rewritten op dt)) sixteen_up)
         accuracy_of)
  and fused =
    List.map
      (fun dt -> (alias dt, lazy (rewritten ~has:[ Op.Mulacc ] Ops.exp2 dt)))
      sixteen_up
  in
  let fast = Dtype.[ Float32; Float64 ] in
  let row cell =
    let f = cell "function" and dname = cell "dtype" in
    let dt = named dname in
    let v = as_float (value_of_cell (cell "x"))
    and expected = as_float (value_of_cell (cell "result")) in
    within_ulp dt (List.assoc (f, alias dt) (Lazy.force rewrites)) v expected;
    if f = "exp2" then
      within_ulp dt (Lazy.force (List.assoc (alias dt) fused)) v expected;
    (* below 30, the fast sine too, defined in float32 and float64 *)
    if f = "sin" && Float.abs v < 30. && List.mem dt fast then
      within_ulp dt (T.xsin ~fast:true (x dt)) v expected
  in
  group "accuracy"
    [
      group
        "exp2, log2 and sin are within an ulp of the values their golden states"
        [ Golden.cases ~key:[ "function"; "dtype"; "x" ] "accuracy.golden" row ];
    ]

(* Errors *)

let errors =
  let refuse ?(also = []) name f =
    cases
      (name ^ " refuses a node of another type")
      ~id:alias
      (also @ Dtype.[ Int32; Bfloat16; Fp8e4m3; Bool ])
      (fun dt -> rejects (fun () -> f (x dt)))
  in
  let float16 = [ Dtype.Float16 ] in
  group "errors"
    [
      refuse ~also:float16 "xsin" (T.xsin ?fast:None ?switch_over:None);
      refuse ~also:float16 "xsin ~fast" (T.xsin ~fast:true ?switch_over:None);
      refuse ~also:float16 "xexp2" (T.xexp2 ~fused:false);
      refuse ~also:float16 "xlog2" T.xlog2;
    ]

let () =
  exit
    (run "Tolk.Transcendental"
       [
         exponent_bias;
         shl;
         shr;
         xsin;
         xexp2;
         exp2_from;
         xlog2;
         functions;
         xpow;
         xpow_int;
         patterns;
         specials;
         accuracy;
         errors;
       ])
