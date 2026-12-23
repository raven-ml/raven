(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Hugin_kit

let invalid f = raises_match (Exn.invalid_arg ?sub:None) f

(* An extent per UTF-8 character with a clearance, as a 10 pt sans face with 2
   pt either side would measure. *)
let measure l =
  let n = ref 0 in
  String.iter (fun c -> if Char.code c land 0xC0 <> 0x80 then incr n) l;
  (6. *. Float.of_int !n) +. 4.

let ticks_w = Testable.make ~pp:Ticks.pp ~equal:Ticks.equal
let labels t = List.map (fun (k : Ticks.tick) -> k.label) t.Ticks.major
let contexts t = List.map (fun (k : Ticks.tick) -> k.context) t.Ticks.major
let positions t = List.map (fun (k : Ticks.tick) -> k.position) t.Ticks.major
let linear a b = Scale.linear ~domain:(a, b) ()
let at d t = Time.of_date_time (d, t)

let french () =
  Locale.v ~decimal:"," ~group:"\u{202F}"
    ~months:
      [|
        "janv.";
        "févr.";
        "mars";
        "avr.";
        "mai";
        "juin";
        "juil.";
        "août";
        "sept.";
        "oct.";
        "nov.";
        "déc.";
      |]
    ()

(* A scale of any kind, for the laws of [choose]. None clamps, so a position in
   [0;1] is a value in the domain. *)
type axis = Axis : 'd Scale.t -> axis

let gen_scale =
  let domain ends =
    Gen.map
      (fun (a, b) -> if a <= b then (a, b) else (b, a))
      (Gen.such_that (fun (a, b) -> a <> b) (Gen.pair ends ends))
  in
  let moderate = Gen.float_range (-1e4) 1e4 in
  let gen_domain = domain (Gen.frequency [ (3, moderate); (1, Gen.float) ]) in
  (* The transforms of pow and custom scales are checked over moderate domains,
     where their searches stay short. *)
  let moderate = domain moderate in
  let positive =
    Gen.map
      (fun (a, b) -> (Float.min a b, Float.max a b))
      (Gen.such_that
         (fun (a, b) -> a <> b)
         (Gen.pair (Gen.float_range 1e-6 1e6) (Gen.float_range 1e-6 1e6)))
  in
  let instants =
    Gen.map
      (fun (s, w) ->
        let a = Time.v S (Int64.of_int s) in
        (a, Time.add (Time.milliseconds 1) w a))
      (Gen.pair
         (Gen.int_range (-4_000_000_000) 4_000_000_000)
         (Gen.frequency
            [
              (2, Gen.int_range 1 100_000);
              (3, Gen.int_range 1 1_000_000_000_000);
            ]))
  in
  let quantities f gen = Gen.map (fun d -> Axis (f d)) gen in
  Gen.one_of
    [
      quantities (fun d -> Scale.linear ~domain:d ()) gen_domain;
      quantities (fun d -> Scale.symlog ~domain:d ()) gen_domain;
      quantities (fun d -> Scale.log ~domain:d ()) positive;
      quantities (fun d -> Scale.log ~base:2. ~domain:d ()) positive;
      quantities (fun d -> Scale.linear ~reverse:true ~domain:d ()) gen_domain;
      quantities (fun d -> Scale.pow ~exponent:0.5 ~domain:d ()) moderate;
      quantities
        (fun d ->
          Scale.custom ~transform:"asinh" ~forward:Float.asinh
            ~inverse:Float.sinh ~domain:d ())
        moderate;
      Gen.map
        (fun (d, reverse) -> Axis (Scale.time ~reverse ~domain:d ()))
        (Gen.pair instants Gen.bool);
      Gen.map
        (fun (n, reverse) ->
          Axis
            (Scale.band ~reverse
               ~domain:(Labels (Array.init n (fun i -> "c" ^ string_of_int i)))
               ()))
        (Gen.pair (Gen.int_range 1 40) Gen.bool);
    ]
  |> Gen.with_pp (fun ppf (Axis s) -> Scale.pp ppf s)

let custom transform forward inverse domain =
  Scale.custom ~transform ~forward ~inverse ~domain ()

(* Axes from short to billions of points long, as an aspect panel with very
   unequal spans asks for. *)
let gen_length =
  Gen.frequency
    [ (4, Gen.float_range 20. 2000.); (1, Gen.float_range 1e6 1e12) ]

let gen_axis = Gen.pair gen_scale gen_length

(* [after x n] is the [n]th float above [x]. *)
let rec after x n = if n = 0 then x else after (Float.succ x) (n - 1)

(* Domains of 1 to 40 floats at every magnitude, a power of two inside a third
   of them: a start, and how many floats above it the end is. *)
let gen_narrow =
  let open Gen in
  let signed x negative = if negative then -.x else x in
  let anywhere =
    map
      (fun (x, e, negative) -> signed (Float.ldexp x e) negative)
      (triple (float_range 1. 2.) (int_range (-1074) 1022) bool)
  in
  let before_power =
    map
      (fun (e, n, negative) ->
        let p = signed (Float.ldexp 1. e) negative in
        Float.neg (after (Float.neg p) n))
      (triple (int_range (-1020) 1022) (int_range 1 20) bool)
  in
  frequency
    [
      (2, pair anywhere (int_range 1 40));
      (1, pair before_power (int_range 21 40));
    ]

let tick_extent measure (k : Ticks.tick) =
  match k.context with
  | None -> measure k.label
  | Some c -> Float.max (measure k.label) (measure c)

let check_no_overlap ?(measure = measure) length (t : Ticks.t) =
  let extent = tick_extent measure in
  let rec loop = function
    | (k : Ticks.tick) :: (k' :: _ as rest) ->
        at_least float_exact
          ~than:((extent k +. extent k') /. 2.)
          ((k'.position -. k.position) *. length);
        loop rest
    | _ -> ()
  in
  loop t.major

(* [fits length t] is [true] iff no two adjacent labels of [t] overlap on an
   axis [length] long. *)
let fits length (t : Ticks.t) =
  let extent = tick_extent measure in
  let rec loop = function
    | (k : Ticks.tick) :: (k' :: _ as rest) ->
        (k'.position -. k.position) *. length >= (extent k +. extent k') /. 2.
        && loop rest
    | _ -> true
  in
  loop t.major

let check_increasing ps =
  let rec loop = function
    | a :: (b :: _ as rest) ->
        less float_exact ~than:b a;
        loop rest
    | _ -> ()
  in
  loop ps

(* Labels shown with the context they are read in, the last one set. *)
let read (t : Ticks.t) =
  let _, acc =
    List.fold_left
      (fun (ctx, acc) (k : Ticks.tick) ->
        let ctx = match k.context with Some _ -> k.context | None -> ctx in
        (ctx, (k.label, ctx) :: acc))
      (None, []) t.major
  in
  List.rev acc

(* Ticks *)

let ticks =
  group "ticks"
    [
      prop "major positions increase" gen_axis (fun (Axis s, length) ->
          check_increasing (positions (Ticks.choose ~length ~measure s)));
      prop "minor positions increase" gen_axis (fun (Axis s, length) ->
          check_increasing (Ticks.choose ~length ~measure s).minor);
      prop "no minor position is a major one" gen_axis (fun (Axis s, length) ->
          let t = Ticks.choose ~length ~measure s in
          let majors = positions t in
          equal (list float_exact) []
            (List.filter (fun p -> List.mem p majors) t.minor));
    ]

(* Making ticks *)

(* Axes of every kind, one line each: the labels, with their contexts and note,
   and the number of minor ticks. *)
type row = Row : string * 'd Scale.t * float -> row

let axis_line (Row (name, s, length)) =
  let t = Ticks.choose ~length ~measure s in
  let tick (k : Ticks.tick) =
    match k.context with None -> k.label | Some c -> k.label ^ " (" ^ c ^ ")"
  in
  Printf.sprintf "%s: %s%s, %d minor" name
    (String.concat " " (List.map tick t.major))
    (match t.note with Some n -> " [" ^ n ^ "]" | None -> "")
    (List.length t.minor)

let axes () =
  let log ?(base = 10.) a b = Scale.log ~base ~domain:(a, b) () in
  let sym ?(constant = 1.) a b = Scale.symlog ~constant ~domain:(a, b) () in
  let time ?(tz_offset_s = 0) a b = Scale.time ~tz_offset_s ~domain:(a, b) () in
  let band n =
    Scale.band
      ~domain:(Labels (Array.init n (fun i -> "c" ^ string_of_int i)))
      ()
  in
  let day d = at d (0, 0, 0) in
  let march h m s = at (2026, 3, 2) (h, m, s) in
  expect
    (String.concat "\n"
       (List.map axis_line
          [
            Row ("linear [0;1] at 300", linear 0. 1., 300.);
            Row ("linear [0;100] at 120", linear 0. 100., 120.);
            Row ("linear [-1;1] at 600", linear (-1.) 1., 600.);
            Row ("linear [1;4] at 100", linear 1. 4., 100.);
            Row ("linear [-25;25] at 30", linear (-25.) 25., 30.);
            Row ("linear [0.62;0.97] at 180", linear 0.62 0.97, 180.);
            Row ("log [1;1000] at 300", log 1. 1000., 300.);
            Row ("log [1;1000] at 3000", log 1. 1000., 3000.);
            Row ("log [1;1e6] at 200", log 1. 1e6, 200.);
            Row ("log [0.01;100] at 500", log 0.01 100., 500.);
            Row ("log [2;8] at 300", log 2. 8., 300.);
            Row ("log [10;1e9] at 150", log 10. 1e9, 150.);
            Row ("log [1;1e9] at 800", log 1. 1e9, 800.);
            Row ("log [1;1e12] at 300", log 1. 1e12, 300.);
            Row ("log [1e-300;1e300] at 500", log 1e-300 1e300, 500.);
            Row ("log [1;10] at 300", log 1. 10., 300.);
            Row ("log [1;100] at 1500", log 1. 100., 1500.);
            Row ("log 2 [1;1024] at 300", log ~base:2. 1. 1024., 300.);
            Row ("log 2 [0.5;64] at 120", log ~base:2. 0.5 64., 120.);
            Row ("log 3 [1;81] at 300", log ~base:3. 1. 81., 300.);
            Row ("log 3 [1;81] at 1500", log ~base:3. 1. 81., 1500.);
            Row ("log 16 [1;4096] at 300", log ~base:16. 1. 4096., 300.);
            Row ("log 16 [1;256] at 800", log ~base:16. 1. 256., 800.);
            Row ("log 16 [1;256] at 4000", log ~base:16. 1. 256., 4000.);
            Row ("log e [1;100] at 300", log ~base:(Float.exp 1.) 1. 100., 300.);
            Row ("symlog [-1;1] at 60", sym (-1.) 1., 60.);
            Row ("symlog [-10;10] at 100", sym (-10.) 10., 100.);
            Row ("symlog [-1000;1000] at 300", sym (-1000.) 1000., 300.);
            Row ("symlog [0;1e4] at 300", sym 0. 1e4, 300.);
            Row ("symlog [-1e4;0] at 200", sym (-1e4) 0., 200.);
            Row ("symlog [-1e5;1e3] at 500", sym (-1e5) 1e3, 500.);
            Row
              ("symlog [-0.00776;83771] at 172.6", sym (-0.00776) 83771., 172.6);
            Row ("symlog 10 [-50;50] at 300", sym ~constant:10. (-50.) 50., 300.);
            Row
              ("symlog 10 [-1e6;1e6] at 400", sym ~constant:10. (-1e6) 1e6, 400.);
            Row
              ( "a year at 400",
                time (day (2026, 1, 1)) (day (2026, 12, 31)),
                400. );
            Row
              ( "three days at 300",
                time (day (2026, 3, 2)) (day (2026, 3, 5)),
                300. );
            Row
              ( "an hour at 200",
                time ~tz_offset_s:3600 (march 10 0 0) (march 11 0 0),
                200. );
            Row
              ( "ten years at 300",
                time (day (2020, 1, 1)) (day (2030, 1, 1)),
                300. );
            Row
              ( "five seconds at 600",
                time ~tz_offset_s:(-18000) (march 10 0 0) (march 10 0 5),
                600. );
            Row
              ( "two weeks at 500",
                time (day (2026, 3, 1)) (day (2026, 3, 15)),
                500. );
            Row
              ( "half a day ending at midnight at 300",
                time (at (2026, 3, 4) (12, 0, 0)) (day (2026, 3, 5)),
                300. );
            Row ("two minutes at 300", time (march 10 0 7) (march 10 2 7), 300.);
            Row
              ( "ninety seconds at 200",
                time (march 10 0 0) (march 10 1 30),
                200. );
            Row ("seven hours at 250", time (march 9 30 0) (march 16 30 0), 250.);
            Row
              ( "forty days at 300",
                time (day (2026, 3, 2)) (day (2026, 4, 11)),
                300. );
            Row
              ( "three months at 300",
                time (day (2026, 3, 2)) (day (2026, 6, 2)),
                300. );
            Row ("seven categories at 100", band 7, 100.);
            Row ("ten categories at 400", band 10, 400.);
            Row ("ten categories at 2000", band 10, 2000.);
            Row ("thirty categories at 300", band 30, 300.);
            Row ("one category at 50", band 1, 50.);
          ]))
  @@ __POS_OF__
       {|
    linear [0;1] at 300: 0.0 0.2 0.4 0.6 0.8 1.0, 15 minor
    linear [0;100] at 120: 0 50 100, 8 minor
    linear [-1;1] at 600: −1.0 −0.8 −0.6 −0.4 −0.2 0.0 0.2 0.4 0.6 0.8 1.0, 30 minor
    linear [1;4] at 100: 1 2 3 4, 12 minor
    linear [-25;25] at 30: −25 25, 1 minor
    linear [0.62;0.97] at 180: 0.65 0.75 0.85 0.95, 3 minor
    log [1;1000] at 300: 1 2 5 10 20 50 100 200 500 1000, 18 minor
    log [1;1000] at 3000: 1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100 200 300 400 500 600 700 800 900 1000, 0 minor
    log [1;1e6] at 200: 10⁰ 10³ 10⁶, 4 minor
    log [0.01;100] at 500: 0.01 0.02 0.05 0.1 0.2 0.5 1 2 5 10 20 50 100, 24 minor
    log [2;8] at 300: 2 3 4 5 6 7 8, 24 minor
    log [10;1e9] at 150: 10³ 10⁶ 10⁹, 6 minor
    log [1;1e9] at 800: 10⁰ 10¹ 10² 10³ 10⁴ 10⁵ 10⁶ 10⁷ 10⁸ 10⁹, 72 minor
    log [1;1e12] at 300: 10⁰ 10² 10⁴ 10⁶ 10⁸ 10¹⁰ 10¹², 6 minor
    log [1e-300;1e300] at 500: 10⁻³⁰⁰ 10⁻²⁰⁰ 10⁻¹⁰⁰ 10⁰ 10¹⁰⁰ 10²⁰⁰ 10³⁰⁰, 24 minor
    log [1;10] at 300: 1 2 3 4 5 6 7 8 9 10, 36 minor
    log [1;100] at 1500: 1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100, 0 minor
    log 2 [1;1024] at 300: 2⁰ 2¹ 2² 2³ 2⁴ 2⁵ 2⁶ 2⁷ 2⁸ 2⁹ 2¹⁰, 0 minor
    log 2 [0.5;64] at 120: 2⁰ 2³ 2⁶, 5 minor
    log 3 [1;81] at 300: 3⁰ 3¹ 3² 3³ 3⁴, 4 minor
    log 3 [1;81] at 1500: 1 6 11 16 21 26 31 36 41 46 51 56 61 66 71 76 81, 64 minor
    log 16 [1;4096] at 300: 16⁰ 16¹ 16² 16³, 42 minor
    log 16 [1;256] at 800: 16⁰ 16¹ 16², 28 minor
    log 16 [1;256] at 4000: 16⁰ 2×16⁰ 3×16⁰ 4×16⁰ 5×16⁰ 6×16⁰ 7×16⁰ 8×16⁰ 9×16⁰ 10×16⁰ 11×16⁰ 12×16⁰ 13×16⁰ 14×16⁰ 15×16⁰ 16¹ 2×16¹ 3×16¹ 4×16¹ 5×16¹ 6×16¹ 7×16¹ 8×16¹ 9×16¹ 10×16¹ 11×16¹ 12×16¹ 13×16¹ 14×16¹ 15×16¹ 16², 0 minor
    log e [1;100] at 300: e⁰ e¹ e² e³ e⁴, 0 minor
    symlog [-1;1] at 60: −1 0 1, 8 minor
    symlog [-10;10] at 100: −10 0 10, 2 minor
    symlog [-1000;1000] at 300: −1000 −100 −10 0 10 100 1000, 2 minor
    symlog [0;1e4] at 300: 0 10 100 1,000 10,000, 1 minor
    symlog [-1e4;0] at 200: −10,000 −100 0, 3 minor
    symlog [-1e5;1e3] at 500: −10⁵ −10⁴ −10³ −10² −10¹ 0 10¹ 10² 10³, 2 minor
    symlog [-0.00776;83771] at 172.6: 0 100 10,000, 3 minor
    symlog 10 [-50;50] at 300: −40 −20 0 20 40, 16 minor
    symlog 10 [-1e6;1e6] at 400: −10⁶ −10⁵ −10⁴ −10³ −10² 0 10² 10³ 10⁴ 10⁵ 10⁶, 2 minor
    a year at 400: Jan (2026) Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec, 0 minor
    three days at 300: 2 (Mar 2026) 3 4 5, 9 minor
    an hour at 200: 11:00 (2 Mar) 11:30 12:00, 10 minor
    ten years at 300: 2020 2022 2024 2026 2028 2030, 15 minor
    five seconds at 600: .0 (05:00:00) .5 .0 (05:00:01) .5 .0 (05:00:02) .5 .0 (05:00:03) .5 .0 (05:00:04) .5 .0 (05:00:05), 40 minor
    two weeks at 500: 1 (Mar 2026) 2 3 4 5 6 7 8 9 10 11 12 13 14 15, 42 minor
    half a day ending at midnight at 300: 12:00 (4 Mar) 15:00 18:00 21:00 00:00 (5 Mar), 20 minor
    two minutes at 300: :15 (10:00) :30 :45 :00 (10:01) :15 :30 :45 :00 (10:02), 16 minor
    ninety seconds at 200: :00 (10:00) :30 :00 (10:01) :30, 15 minor
    seven hours at 250: 10:00 (2 Mar) 12:00 14:00 16:00, 3 minor
    forty days at 300: 2 (Mar 2026) 9 16 23 30 6 (Apr 2026), 35 minor
    three months at 300: 9 (Mar 2026) 23 6 (Apr 2026) 20 4 (May 2026) 18 1 (Jun 2026), 7 minor
    seven categories at 100: c0 c2 c4 c6, 0 minor
    ten categories at 400: c0 c1 c2 c3 c4 c5 c6 c7 c8 c9, 0 minor
    ten categories at 2000: c0 c1 c2 c3 c4 c5 c6 c7 c8 c9, 0 minor
    thirty categories at 300: c0 c5 c10 c15 c20 c25, 0 minor
    one category at 50: c0, 0 minor
    |}

let choose =
  group "choose"
    [
      prop "every tick lies in the domain"
        ~examples:
          [
            (* [inverse] rounds a place by the last end to 1000., outside. *)
            ( Axis
                (Scale.custom ~transform:"negated cube"
                   ~forward:(fun x -> -.(x *. x *. x))
                   ~inverse:(fun y -> -.Float.cbrt y)
                   ~domain:(1., Float.pred 1000.)
                   ()),
              400. );
          ]
        gen_axis
        (fun (Axis s, length) ->
          let t = Ticks.choose ~length ~measure s in
          List.iter
            (fun p ->
              at_least float_exact ~than:0. p;
              at_most float_exact ~than:1. p)
            (positions t @ t.minor));
      prop "chosen labels never overlap"
        ~examples:
          [
            ( Axis
                (Scale.time
                   ~domain:
                     (Time.of_date (2051, 1, 1), Time.of_date (2099, 12, 31))
                   ()),
              30. );
            (Axis (linear 1. (Float.succ (Float.succ (Float.succ 1.)))), 2000.);
          ]
        gen_axis
        (fun (Axis s, length) ->
          check_no_overlap length (Ticks.choose ~length ~measure s));
      prop "chosen labels are distinct in their context" gen_axis
        (fun (Axis s, length) ->
          let r = read (Ticks.choose ~length ~measure s) in
          equal
            (list (pair string (option string)))
            (List.sort_uniq compare r) (List.sort compare r));
      prop "a choice is deterministic" gen_axis (fun (Axis s, length) ->
          equal ticks_w
            (Ticks.choose ~length ~measure s)
            (Ticks.choose ~length ~measure s));
      prop "measure is called once per distinct string" gen_axis
        (fun (Axis s, length) ->
          let seen = Hashtbl.create 16 in
          let measure l =
            if Hashtbl.mem seen l then failf "measured %S twice" l;
            Hashtbl.add seen l ();
            measure l
          in
          ignore (Ticks.choose ~length ~measure s));
      prop "band ticks are labelled as of_values labels them"
        (Gen.pair (Gen.int_range 1 300) gen_length)
        (fun (n, length) ->
          let s =
            Scale.band
              ~domain:
                (Indices (Array.init n (fun i -> (i, "c" ^ string_of_int i))))
              ()
          in
          let t = Ticks.choose ~length ~measure s in
          let vs =
            List.map (fun p -> Option.get (Scale.invert s p)) (positions t)
          in
          equal (list string) (labels t)
            (labels (Ticks.of_values s (Array.of_list vs))));
      test "chosen ticks are labelled as of_values labels them" (fun () ->
          let s = linear 0. 10000. in
          let t = Ticks.choose ~length:300. ~measure s in
          equal (list string)
            (labels (Ticks.of_values s [| 0.; 2500.; 5000.; 7500.; 10000. |]))
            (labels t));
      test "a constant domain has one tick" (fun () ->
          let t = Ticks.choose ~length:100. ~measure (linear 3. 3.) in
          equal (list string) [ "3" ] (labels t);
          let t0 = Time.v S 7L in
          let t =
            Ticks.choose ~length:100. ~measure (Scale.time ~domain:(t0, t0) ())
          in
          equal
            (list (pair string (option string)))
            [ (":07", Some "00:00") ]
            (List.combine (labels t) (contexts t)));
      test "a band without categories has no tick" (fun () ->
          equal ticks_w
            (Ticks.of_values (Scale.band ()) [||])
            (Ticks.choose ~length:100. ~measure (Scale.band ())));
      test "a scale that normalises nothing has no tick" (fun () ->
          let logit =
            Scale.custom ~transform:"logit"
              ~forward:(fun p -> Float.log (p /. (1. -. p)))
              ~inverse:(fun x -> 1. /. (1. +. Float.exp (-.x)))
              ()
          in
          let ln =
            Scale.custom ~transform:"ln" ~forward:Float.log ~inverse:Float.exp
              ()
          in
          equal ticks_w
            (Ticks.of_values logit [||])
            (Ticks.choose ~length:200. ~measure logit);
          equal ticks_w (Ticks.of_values ln [||])
            (Ticks.choose ~length:200. ~measure ln));
      test "two seconds far from the epoch have the ticks they have near it"
        (fun () ->
          let positions_at base =
            let s =
              Scale.time
                ~domain:
                  ( Time.v S (Int64.add base 511L),
                    Time.v S (Int64.add base 513L) )
                ()
            in
            positions (Ticks.choose ~length:300. ~measure s)
          in
          equal (list float_exact) (positions_at 0L)
            (positions_at (Int64.shift_left 1L 62)));
      test "the length must be finite and positive" (fun () ->
          invalid (fun () -> Ticks.choose ~length:0. ~measure (linear 0. 1.));
          invalid (fun () ->
              Ticks.choose ~length:Float.nan ~measure (linear 0. 1.));
          invalid (fun () ->
              Ticks.choose ~length:Float.infinity ~measure (linear 0. 1.)));
      test "the spacing must be finite and non-negative" (fun () ->
          let choose spacing =
            Ticks.choose ~spacing ~length:100. ~measure (linear 0. 1.)
          in
          invalid (fun () -> choose (-1.));
          invalid (fun () -> choose Float.nan);
          invalid (fun () -> choose Float.infinity));
      test "extents must be finite and positive" (fun () ->
          let choose e =
            Ticks.choose ~length:100. ~measure:(fun _ -> e) (linear 0. 1.)
          in
          invalid (fun () -> choose 0.);
          invalid (fun () -> choose (-1.));
          invalid (fun () -> choose Float.nan);
          invalid (fun () -> choose Float.infinity));
      test "a notation is refused on a scale that is not quantitative"
        (fun () ->
          invalid (fun () ->
              Ticks.choose ~notation:Si ~length:100. ~measure (Scale.time ())));
      test "chosen ticks of axes of every kind match their baseline" axes;
      test "a wide symlog axis labels every power past its linear part"
        (fun () ->
          let s = Scale.symlog ~domain:(-1e6, 1e9) () in
          expect
            (Format.asprintf "%a" Ticks.pp
               (Ticks.choose ~length:600. ~measure s))
          @@ __POS_OF__
               {|
            (ticks (0 "−10⁶") (0.0666664 "−10⁵") (0.13333 "−10⁴") (0.199971 "−10³")
             (0.266379 "−10²") (0.330574 "−10¹") (0.4 "0") (0.469426 "10¹")
             (0.533621 "10²") (0.600029 "10³") (0.66667 "10⁴") (0.733334 "10⁵")
             (0.8 "10⁶") (0.866667 "10⁷") (0.933333 "10⁸") (1 "10⁹")
             (minor 0.379931 0.420069))
            |});
      test "a day takes ticks six hours apart" (fun () ->
          let s =
            Scale.time
              ~domain:(Time.of_date (2026, 3, 3), Time.of_date (2026, 3, 4))
              ()
          in
          expect
            (Format.asprintf "%a" Ticks.pp
               (Ticks.choose ~length:300. ~measure s))
          @@ __POS_OF__
               {|
            (ticks (0 "00:00" "3 Mar") (0.25 "06:00") (0.5 "12:00") (0.75 "18:00")
             (1 "00:00" "4 Mar")
             (minor 0.0416667 0.0833333 0.125 0.166667 0.208333 0.291667 0.333333 0.375
              0.416667 0.458333 0.541667 0.583333 0.625 0.666667 0.708333 0.791667
              0.833333 0.875 0.916667 0.958333))
            |});
    ]

let of_values =
  group "of_values"
    [
      test "values outside the domain or missing are dropped" (fun () ->
          let t =
            Ticks.of_values (linear 0. 10.)
              [| -1.; Float.nan; 5.; 11.; Float.infinity |]
          in
          equal (list string) [ "5" ] (labels t);
          let t =
            Ticks.of_values (Scale.log ~domain:(1., 100.) ()) [| 0.; -1.; 10. |]
          in
          equal (list string) [ "10" ] (labels t));
      test "instants outside the domain are dropped" (fun () ->
          let s = Scale.time ~domain:(Time.v S 10L, Time.v S 20L) () in
          let t =
            Ticks.of_values s [| Time.v S 5L; Time.v S 15L; Time.v S 25L |]
          in
          equal (list string) [ ":15" ] (labels t));
      test "each value is labelled once" (fun () ->
          let t = Ticks.of_values (linear 0. 10.) [| 5.; 1.; 5.; 3. |] in
          equal (list string) [ "1"; "3"; "5" ] (labels t));
      test "ticks are in increasing order of their positions" (fun () ->
          let s = Scale.linear ~reverse:true ~domain:(0., 10.) () in
          let t = Ticks.of_values s [| 5.; 1.; 3. |] in
          equal (list string) [ "5"; "3"; "1" ] (labels t);
          equal (list float_exact)
            (List.map (Scale.normalize s) [ 5.; 3.; 1. ])
            (positions t));
      test "of_values has no minor ticks" (fun () ->
          equal (list float_exact) []
            (Ticks.of_values (linear 0. 1.) [| 0.; 1. |]).minor);
      test "a notation is refused on a scale that is not quantitative"
        (fun () ->
          invalid (fun () ->
              Ticks.of_values ~notation:Plain (Scale.band ()) [||]));
    ]

(* Candidates *)

(* The steps between the values of a linear axis's major ticks, each with the
   bound on its error: a value inverted from its position is within [8 ε (|x| +
   |u| (|a| + |b|))] of itself, the bound test_scale derives for a linear
   inversion. *)
let steps s (a, b) (t : Ticks.t) =
  let value p =
    let x = Option.get (Scale.invert s p) in
    ( x,
      8. *. Float.epsilon
      *. (Float.abs x +. (Float.abs p *. (Float.abs a +. Float.abs b))) )
  in
  let rec loop = function
    | (x, e) :: ((y, e') :: _ as rest) -> (y -. x, e +. e') :: loop rest
    | _ -> []
  in
  loop (List.map value (positions t))

(* What the labels of a linear axis across zero may hold, best first. *)
type held = Zero_and_another | Two | One

let held =
  Testable.make ~equal:( = ) ~pp:(fun ppf h ->
      Format.pp_print_string ppf
        (match h with
        | Zero_and_another -> "zero and another label"
        | Two -> "two labels"
        | One -> "one label"))

(* The best that fits an axis [length] long over [[a;b]], by trying every
   decimal step of at most a hundred multiples, with every skip up to ten that
   makes it another such step, from every offset. *)
let best_held s (a, b) length =
  let mantissa n =
    let rec go n = if n mod 10 = 0 then go (n / 10) else n in
    go n
  in
  let top =
    Float.to_int
      (Float.floor (Float.log10 (Float.max (Float.abs a) (Float.abs b))))
    + 1
  in
  let best = ref One in
  let consider vs =
    let t = Ticks.of_values s vs in
    if List.length t.major > 1 && fits length t then
      if List.mem (Scale.normalize s 0.) (positions t) then
        best := Zero_and_another
      else if !best = One then best := Two
  in
  let step m k =
    let q = float_of_string (Printf.sprintf "%de%d" m k) in
    let i0 = Float.to_int (Float.ceil (a /. q))
    and i1 = Float.to_int (Float.floor (b /. q)) in
    let n = i1 - i0 + 1 in
    if n <= 100 then
      for j = 1 to 10 do
        if List.mem (mantissa (j * m)) [ 1; 2; 5; 25 ] then
          for r = 0 to j - 1 do
            consider
              (Array.init
                 (Int.max 0 ((n - r + j - 1) / j))
                 (fun i ->
                   float_of_string
                     (Printf.sprintf "%de%d" ((i0 + r + (i * j)) * m) k)))
          done
      done
  in
  for k = top downto top - 5 do
    List.iter
      (fun (m, dk) -> step m (k + dk))
      [ (1, 0); (5, 0); (2, 0); (25, -1) ]
  done;
  !best

let held_law ((lo, hi), length) =
  let s = linear (-.lo) hi in
  let t = Ticks.choose ~length ~measure s in
  let chosen =
    match positions t with
    | [ _ ] -> One
    | ps when List.mem (Scale.normalize s 0.) ps -> Zero_and_another
    | _ -> Two
  in
  let best = best_held s (-.lo, hi) length in
  cover "zero and another label fit" (best = Zero_and_another);
  cover "only two others fit" (best = Two);
  cover "one label fits" (best = One);
  equal held best chosen

(* The exponents of the ticks of a log axis over many decades. *)
let exponents s t =
  List.map
    (fun p ->
      Float.to_int (Float.round (Float.log10 (Option.get (Scale.invert s p)))))
    (positions t)

let exponents_law ((e, decades), length) =
  let s = Scale.log ~domain:(10. ** e, 10. ** (e +. decades)) () in
  match exponents s (Ticks.choose ~length ~measure s) with
  | e0 :: (e1 :: _ as rest) ->
      let k = e1 - e0 in
      greater int ~than:0 k;
      cover "every power" (k = 1);
      cover "a step of tens" (k >= 10);
      let rec mantissa k = if k mod 10 = 0 then mantissa (k / 10) else k in
      mem int (mantissa k) [ 1; 2; 3; 4; 5; 6 ];
      equal int 0 (e0 mod k);
      ignore
        (List.fold_left
           (fun e e' ->
             equal int (e + k) e';
             e')
           e0 rest)
  | _ -> ()

let candidates =
  group "candidates"
    [
      prop "two labels come first, and zero is one of them if it fits"
        ~examples:[ ((25., 25.), 30.); ((25., 25.), 60.); ((25., 25.), 15.) ]
        (Gen.pair
           (Gen.map
              (fun (e, (a, b)) -> (a *. (10. ** e), b *. (10. ** e)))
              (Gen.pair (Gen.float_range (-3.) 4.)
                 (Gen.pair (Gen.float_range 0.01 1.) (Gen.float_range 0.01 1.))))
           (Gen.float_range 15. 80.))
        held_law;
      (* A length at which ten decades have no room for three labels each. *)
      prop
        "the exponents of a long log axis are multiples of 1 to 6 times a \
         power of ten"
        (Gen.pair
           (Gen.one_of
              [
                Gen.pair (Gen.float_range (-12.) 0.) (Gen.float_range 10. 14.);
                Gen.pair (Gen.float_range (-300.) 0.) (Gen.float_range 12. 300.);
              ])
           (Gen.float_range 80. 600.))
        exponents_law;
      test "a short log axis has labels near both its ends" (fun () ->
          (* A small panel's y axis: a label is 16 high, and [ρt] is [72 / 16 /
             2 - 1 = 1.25] intervals. The step [6] covers all but a decade, and
             the step [10] leaves out three. *)
          let s = Scale.log ~domain:(1e-13, 1.) () in
          equal (list string)
            [ "10⁻¹²"; "10⁻⁶"; "10⁰" ]
            (labels
               (Ticks.choose ~length:72. ~spacing:35. ~measure:(fun _ -> 16.) s)));
      test "the minor ticks of a symlog axis are powers" (fun () ->
          (* The ends and zero are multiples of a million too, whose fifths
             would crowd at the ends. *)
          let s = Scale.symlog ~domain:(-1e6, 1e6) () in
          let t = Ticks.choose ~length:70. ~measure s in
          equal (list string) [ "−10⁶"; "0"; "10⁶" ] (labels t);
          let powers = [ 1.; 10.; 100.; 1e3; 1e4; 1e5 ] in
          equal (list float_exact)
            (List.map (Scale.normalize s)
               (List.rev_map Float.neg powers @ powers))
            t.minor);
      cases "the minor ticks of a short symlog axis of many decades are powers:"
        ~id:(fun (hi, _) -> Printf.sprintf "to %g" hi)
        [
          (1e9, List.init 9 Fun.id);
          (1e12, [ 0; 2; 4; 6; 8; 10 ]);
          (1e90, List.init 9 (fun i -> 10 * i));
        ]
        (fun (hi, exponents) ->
          let s = Scale.symlog ~domain:(-.hi, hi) () in
          let t = Ticks.choose ~length:70. ~measure s in
          equal int 3 (List.length t.major);
          let powers =
            List.map
              (fun i -> float_of_string (Printf.sprintf "1e%d" i))
              exponents
          in
          equal (list float_exact)
            (List.map (Scale.normalize s)
               (List.rev_map Float.neg powers @ powers))
            t.minor);
      test "a symlog axis labels no power of its linear part" (fun () ->
          let s = Scale.symlog ~domain:(-100., 100.) () in
          let t = Ticks.choose ~length:400. ~measure s in
          equal (list string) [ "−100"; "−10"; "0"; "10"; "100" ] (labels t);
          equal (list float_exact)
            [ Scale.normalize s (-1.); Scale.normalize s 1. ]
            t.minor);
      test "a bent axis has round labels along its whole length" (fun () ->
          let axis name s =
            let t = Ticks.choose ~length:400. ~measure s in
            (* Equal steps leave from a third to all of these axes bare. *)
            let ps = (0. :: positions t) @ [ 1. ] in
            List.iter2
              (fun p q -> at_most float_exact ~than:0.25 (q -. p))
              ps
              (List.tl ps @ [ 1. ]);
            Printf.sprintf "%s: %s\n" name (String.concat " " (labels t))
          in
          let logit p = Float.log p -. Float.log1p (-.p) in
          let expit x = 1. /. (1. +. Float.exp (-.x)) in
          let inv x = 1. /. x in
          expect
            (axis "1/x" (custom "1/x" inv inv (0.1, 10.))
            ^ axis "asinh" (custom "asinh" Float.asinh Float.sinh (-50., 1000.))
            ^ axis "logit" (custom "logit" logit expit (0.0001, 0.9999))
            ^ axis "pow" (Scale.pow ~exponent:0.1 ~domain:(0., 100.) ()))
          @@ __POS_OF__
               {|
                 1/x: 0.1 0.11 0.12 0.15 0.2 0.25 0.3 0.5 1 10
                 asinh: −50 −10 −2 0 2 10 50 200 1000
                 logit: 0.0001 0.001 0.01 0.1 0.5 0.9 0.99 0.999 0.9999
                 pow: 0 2×10⁻⁸ 10⁻⁵ 0.0005 0.01 0.1 0.5 2 10 50
               |});
      cases "a bent axis keeps equal steps that leave no part of it bare"
        ~id:(fun (e, (a, b), _) -> Printf.sprintf "pow %g over [%g;%g]" e a b)
        [
          (2., (0., 10.), [ "0"; "2"; "4"; "6"; "8"; "10" ]);
          (2., (-3., 40.), [ "0"; "10"; "20"; "30"; "40" ]);
          (3., (-10., 10.), [ "−10"; "−5"; "0"; "5"; "10" ]);
        ]
        (fun (exponent, domain, expected) ->
          let s = Scale.pow ~exponent ~domain () in
          equal (list string) expected
            (labels (Ticks.choose ~spacing:40. ~length:400. ~measure s)));
      test "a bent axis keeps equal steps where round values leave more bare"
        (fun () ->
          (* 0.27 of the axis lies before 2, so round values are tried: 1.2, 2,
             5 and 10, which leave 0.38 between 2 and 5. Steps leave 0.29. *)
          let s = custom "ln" Float.log Float.exp (1.04, 11.8) in
          equal (list string)
            [ "2"; "4"; "6"; "8"; "10" ]
            (labels (Ticks.choose ~spacing:120. ~length:400. ~measure s)));
      prop "every step of a linear axis is 1, 2, 2.5 or 5 times a power of ten"
        (Gen.quad
           (Gen.float_range (-1e4) 1e4)
           (Gen.float_range 1e-3 1e4)
           (Gen.float_range 20. 2000.)
           (Gen.float_range 0. 100.))
        (fun (a, w, length, spacing) ->
          let s = linear a (a +. w) in
          let t = Ticks.choose ~spacing ~length ~measure s in
          List.iter
            (fun (d, e) ->
              (* The mantissa in \[[1];[10]\], with 10 for a step rounded up to
                 the next power. *)
              let mantissa = d /. Float.pow 10. (Float.floor (Float.log10 d)) in
              let in_q m =
                List.exists
                  (fun q -> Float.abs (m -. q) <= q *. e /. d)
                  [ 1.; 2.; 2.5; 5.; 10. ]
              in
              satisfies ~claim:"a mantissa of 1, 2, 2.5 or 5" float_exact in_q
                mantissa)
            (steps s (a, a +. w) t));
      test "a step finer than the floats gives the decimals of their floats"
        (fun () ->
          let t =
            Ticks.choose ~length:300. ~measure (linear 1e17 (1e17 +. 32.))
          in
          equal (list float_exact) [ 0.; 0.5; 1. ] (positions t);
          equal (list string) [ "0"; "20"; "30" ] (labels t);
          equal (option string) (Some "+10¹⁷") t.note);
      test "an axis ten floats long has a tick at each, its ends included"
        (fun () ->
          let a = 0x1.f333333333333p+1 in
          let b = a +. (10. *. (Float.succ a -. a)) in
          let t =
            Ticks.choose ~length:400. ~measure (Scale.linear ~domain:(a, b) ())
          in
          equal (list float_exact)
            (List.init 11 (fun i -> Float.of_int i /. 10.))
            (positions t));
      prop "an axis a few floats wide has ticks, all in its domain"
        ~examples:
          [
            (* A step of 2.5e-16 is a 28th of the gap between these floats. 25
               times its index there passes the greatest int. *)
            ((48.93441177594989, 1), 100.);
          ]
        (Gen.pair gen_narrow (Gen.float_range 30. 2000.))
        (fun ((a, floats), length) ->
          let b = after a floats in
          cover "a power of two inside"
            (snd (Float.frexp a) <> snd (Float.frexp b));
          let holds s =
            let ps = positions (Ticks.choose ~length ~measure s) in
            at_least int ~than:1 (List.length ps);
            List.iter
              (fun p ->
                at_least float_exact ~than:0. p;
                at_most float_exact ~than:1. p)
              ps
          in
          holds (linear a b);
          if a > 0. then holds (Scale.log ~domain:(a, b) ()));
      cases "a log axis whose base is one float above 1 has ticks"
        ~id:(fun (a, b) -> Printf.sprintf "[%g;%g]" a b)
        [ (1e-150, 1e150); (1., 1e300); (5e-324, Float.max_float) ]
        (fun domain ->
          let s = Scale.log ~base:(Float.succ 1.) ~domain () in
          at_least int ~than:1
            (List.length (Ticks.choose ~length:400. ~measure s).major));
      prop "a candidate is always chosen"
        ~examples:
          [
            ( Axis
                (Scale.time
                   ~domain:
                     (Time.of_date (2051, 1, 1), Time.of_date (2099, 12, 31))
                   ()),
              30.,
              None );
            ( Axis (linear 1. (Float.succ (Float.succ (Float.succ 1.)))),
              2000.,
              None );
            (Axis (linear 0. 1.), 1000., Some 0.5);
            (Axis (linear 0. 1.), 50., Some 100.);
          ]
        (Gen.triple gen_scale gen_length
           (Gen.option (Gen.float_range 0.5 500.)))
        (fun (Axis s, length, extent) ->
          let measure = Option.fold ~none:measure ~some:Fun.const extent in
          at_least int ~than:1
            (List.length (Ticks.choose ~length ~measure s).major));
      cases "a step of 1e307 gives eleven ticks"
        ~id:(fun (a, b) -> Printf.sprintf "%g to %g" a b)
        [ (0., 1e308); (-1e308, 0.) ]
        (fun (a, b) ->
          (* Eleven labels fill half the axis. The step 1e307 gives exactly that
             density, covers the domain and includes zero. *)
          let t =
            Ticks.choose ~length:220. ~measure:(fun _ -> 10.) (linear a b)
          in
          equal
            (list (float 1e-14))
            (List.init 11 (fun i -> Float.of_int i /. 10.))
            (positions t));
      test "a step below the least positive float gives three ticks" (fun () ->
          (* At a target density of 1.45, two intervals score higher than one.
             The multiples of 1e-324 round to all three floats. *)
          let t =
            Ticks.choose ~length:145. ~spacing:100.
              ~measure:(fun _ -> 1.)
              (linear 0. (Float.succ (Float.succ 0.)))
          in
          equal (list float_exact) [ 0.; 0.5; 1. ] (positions t));
      test "labels exactly as wide as their gap do not overlap" (fun () ->
          let t =
            Ticks.choose ~length:100. ~measure:(fun _ -> 100.) (linear 0. 1.)
          in
          equal (list string) [ "0"; "1" ] (labels t));
      test "a band takes the least stride whose labels have room" (fun () ->
          (* Six tokens, each label at most 22 long: a sixth of 150 holds one, a
             sixth of 75 does not, and a third of 75 does. *)
          let tokens = [| "the"; "cat"; "sat"; "on"; "the"; "mat" |] in
          let s =
            Scale.band
              ~domain:(Indices (Array.mapi (fun i t -> (i, t)) tokens))
              ()
          in
          equal (list string)
            [ "the"; "cat"; "sat"; "on"; "the"; "mat" ]
            (labels (Ticks.choose ~length:150. ~measure s));
          equal (list string) [ "the"; "sat"; "the" ]
            (labels (Ticks.choose ~length:75. ~measure s)));
      test "128 tokens on 180 points take a stride of 50" (fun () ->
          (* A category is 180 / 128 = 1.41 long. Labels "tokN" are 28 to 40
             long: 20 categories, 28, are less than two of 34, and 50, 70, hold
             any two. *)
          let s =
            Scale.band
              ~domain:
                (Indices
                   (Array.init 128 (fun i -> (i, "tok" ^ string_of_int i))))
              ()
          in
          equal (list string)
            [ "tok0"; "tok50"; "tok100" ]
            (labels (Ticks.choose ~length:180. ~measure s)));
      prop "an axis has at most a hundred ticks" gen_axis
        (fun (Axis s, length) ->
          let n = List.length (Ticks.choose ~length ~measure s).major in
          cover ~share:0.05 "more than fifty ticks" (n > 50);
          at_most int ~than:100 n);
      cases "a band shows at most a hundred ticks on any axis"
        ~id:(fun (n, k) -> Printf.sprintf "%d categories, a stride of %d" n k)
        [ (100, 1); (101, 2); (400, 5); (1001, 20) ]
        (fun (n, k) ->
          let names = Array.init n (fun i -> "c" ^ string_of_int i) in
          let s = Scale.band ~domain:(Labels names) () in
          equal (list string)
            (List.init ((n + k - 1) / k) (fun i -> names.(i * k)))
            (labels (Ticks.choose ~length:1e7 ~measure s)));
      test "a log axis across 1 has a tick there" (fun () ->
          let t =
            Ticks.choose ~length:900.
              ~measure:(fun l -> (8. *. Float.of_int (String.length l)) +. 4.)
              (Scale.log ~domain:(0.48, 2.3) ())
          in
          equal (list string)
            [ "0.6"; "0.8"; "1.0"; "1.2"; "1.4"; "1.6"; "1.8"; "2.0"; "2.2" ]
            (labels t));
      test "an axis of billions of points aims for fifty ticks" (fun () ->
          (* [m] is [50], so [ρt = 49]: the step [0.02] has [ρ = 50], a density
             of [2 - 50/49], the tick [0] and full coverage. The step [0.01]
             makes 101 ticks, more than an axis has, and the step [0.025] has a
             lower simplicity and density. *)
          let t = Ticks.choose ~length:1e10 ~measure (linear 0. 1.) in
          equal (list string)
            (List.init 51 (fun i ->
                 Printf.sprintf "%.2f" (Float.of_int i /. 50.)))
            (labels t));
      test "a long log axis from 1 to 403 has its powers and their multiples"
        (fun () ->
          (* [m] is [50], so [ρt = 49]. The odd integers, 202 ticks, are more
             than an axis has. The powers with their multiples by [2] to [9], 22
             ticks, have a simplicity of [-1], full coverage and a density of [2
             - 49/21.03], and score [-0.22]. Every fifth integer from [1] has a
             simplicity of [-4] and scores [-0.62]. Every other multiple of
             [2.5] from [2.5] leaves out [1]. *)
          let t =
            Ticks.choose ~length:1e6 ~measure (Scale.log ~domain:(1., 403.) ())
          in
          equal (list string)
            (String.split_on_char ' '
               "1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100 200 300 400")
            (labels t));
      test "a long symlog axis from 0.5 to 5010 has at most a hundred ticks"
        (fun () ->
          (* [m] is [50], so [ρt = 49]. Every fifth multiple of [10] from [10],
             101 ticks, has a simplicity of [-4], a coverage of [-2.01] and a
             density of [2 - 132.55/49], and scores [-1.756]. It would beat
             every candidate of at most a hundred ticks, the best of which,
             every fifth multiple of [20] from [20], scores [-1.768]. *)
          let t =
            Ticks.choose ~length:1e6 ~measure
              (Scale.symlog ~domain:(0.5, 5010.) ())
          in
          at_most int ~than:100 (List.length t.major));
      prop "a spacing below twice every extent changes nothing"
        (Gen.triple gen_scale gen_length (Gen.float_range 0. 20.))
        (fun (Axis s, length, spacing) ->
          (* Every extent is at least [10], so twice the mean is at least
             [20]. *)
          equal ticks_w
            (Ticks.choose ~length ~measure s)
            (Ticks.choose ~spacing ~length ~measure s));
      test "a spacing of a fifth of the axis aims for five steps" (fun () ->
          (* [ρt] is [500 / 100 = 5] intervals: the step [0.2] has [ρ = 5], a
             density of [1], the tick [0] and full coverage, and beats the step
             [0.25], of density [0.75] and lower simplicity. Without the spacing
             the step is [0.1]. *)
          let s = linear 0. 1. in
          equal (list string)
            [ "0.0"; "0.2"; "0.4"; "0.6"; "0.8"; "1.0" ]
            (labels (Ticks.choose ~spacing:100. ~length:500. ~measure s));
          equal int 11
            (List.length (Ticks.choose ~length:500. ~measure s).major));
      test "three ticks that fit at the spacing beat two" (fun () ->
          (* A facet panel's x axis: [ρt] is [120 / 50 = 2.4] intervals, so [0],
             [5], [10], of density [0.8], beat [0], [10], of density [-0.4],
             whose step is simpler. *)
          equal (list string) [ "0"; "5"; "10" ]
            (labels
               (Ticks.choose ~spacing:50. ~length:120. ~measure (linear 0. 10.))));
      test "contexts take no room from the labels" (fun () ->
          (* The labels of a day or a month, at most 22 here, would fill half
             the axis with more than the three ticks that fit at the spacing.
             [Jan] and [Apr] alone would do if [Jan 2025], 52, counted as a
             label. *)
          let s =
            Scale.time
              ~domain:(Time.of_date (2025, 1, 1), Time.of_date (2025, 4, 21))
              ()
          in
          let t = Ticks.choose ~spacing:50. ~length:150. ~measure s in
          equal (list string) [ "Jan"; "Feb"; "Mar"; "Apr" ] (labels t));
      test "a repeated context counts as two more ticks" (fun () ->
          (* Two weeks apart, thirteen ticks 41 apart would name five months
             again. *)
          let a = Time.of_date (2018, 11, 5) in
          let s = Scale.time ~domain:(a, Time.add (Time.days 1) 171 a) () in
          let t = Ticks.choose ~spacing:50. ~length:495. ~measure s in
          equal (list string) [ "Dec"; "Jan"; "Feb"; "Mar"; "Apr" ] (labels t));
      prop "ticks of time are at multiples of a round step"
        ~examples:[ (0, 6_900_000, 116.); (0, 141_125_738, 60.) ]
        (Gen.triple
           (Gen.int_range 0 2_000_000_000)
           (Gen.frequency
              [
                (2, Gen.int_range 10_000 86_400_000);
                (1, Gen.int_range 86_400_000 2_332_800_000);
              ])
           (Gen.float_range 60. 600.))
        (fun (start, ms, length) ->
          (* Labels of one extent, so that what overlaps depends on the step
             alone. *)
          let measure _ = 30. in
          let a = Time.v S (Int64.of_int start) in
          let s =
            Scale.time ~domain:(a, Time.add (Time.milliseconds 1) ms a) ()
          in
          let ps = positions (Ticks.choose ~spacing:50. ~length ~measure s) in
          cover "two ticks or more" (List.compare_length_with ps 1 > 0);
          match ps with
          | p :: p' :: _ ->
              let ms_at p = Float.to_int (Float.round (p *. Float.of_int ms)) in
              let gap = ms_at p' - ms_at p in
              let sixtieths = [ 1; 2; 3; 4; 5; 6; 10; 12; 15; 20; 30 ] in
              let times unit = List.map (fun k -> k * unit) in
              let day = 86_400_000 in
              (* At most a hundred ticks over ten seconds or more, and less than
                 a month. *)
              mem int gap
                ([ 100; 200; 250; 500 ] @ times 1_000 sixtieths
               @ times 60_000 sixtieths
                @ times 3_600_000 [ 1; 2; 3; 4; 6; 8; 12 ]
                @ times day [ 1; 2; 3; 4; 5; 6; 7; 14 ]);
              let start = 1_000 * start in
              let multiples =
                ((start + ms) / gap) - ((start + gap - 1) / gap) + 1
              in
              cover "the domain holds two multiples" (multiples > 1);
              (* Days are counted from any of them, and hours from midnight. *)
              let apart = Float.of_int gap /. Float.of_int ms *. length in
              (* Where labels just touch, rounding decides at each place whether
                 they overlap. *)
              if multiples > 1 && apart > 30.001 then
                equal int 0 ((start + ms_at p) mod Int.min gap day)
          | _ -> ());
      test "of candidates that score the same, the coarsest step is chosen"
        (fun () ->
          (* Only one label fits, and 0 alone is the multiple of every step from
             100: the coarsest of them has no minor tick, the step of 100 would
             have -20 and 20. *)
          let t =
            Ticks.choose ~length:30. ~measure:(fun _ -> 40.) (linear (-25.) 25.)
          in
          equal (list string) [ "0" ] (labels t);
          equal (list float_exact) [] t.minor);
      test
        "of calendar candidates that score the same, the coarsest interval is \
         chosen" (fun () ->
          (* Only one label fits. The day, the month and the year, each the
             least multiple of its unit, have one boundary in the domain, the
             first of 2026, and score the same; the hour has several. The year
             is chosen, whose quarters hold no other minor tick there; the day's
             six hours would be 12:00, 18:00, 06:00 and 12:00. *)
          let s =
            Scale.time
              ~domain:(at (2025, 12, 31) (12, 0, 0), at (2026, 1, 1) (12, 0, 0))
              ()
          in
          let t = Ticks.choose ~length:300. ~measure:(fun _ -> 1000.) s in
          equal (list string) [ "2026" ] (labels t);
          equal (list float_exact) [] t.minor);
      prop "past room for fifty ticks, a longer axis only lifts overlaps"
        (Gen.pair gen_scale
           (Gen.pair (Gen.float_range 1e6 1e12) (Gen.float_range 1. 1e6)))
        (fun (Axis s, (length, factor)) ->
          (* From [1e6] on, [m] is fifty for the labels of these scales, so [ρt]
             and every score are the same at both lengths, and the longer axis
             only admits candidates whose labels overlap on the shorter: its
             choice is the shorter axis's if its labels fit there. *)
          let long = Ticks.choose ~length:(length *. factor) ~measure s in
          let fit = fits length long in
          cover ~share:0.5 "the longer axis's ticks fit the shorter" fit;
          if fit then equal ticks_w long (Ticks.choose ~length ~measure s));
    ]

(* Labels *)

(* Quantities over a domain that holds every value drawn. *)
let quantities ?notation vs =
  Ticks.of_values ?notation (linear (-1e300) 1e300) vs

let reads expected note t =
  equal (pair (list string) (option string)) (expected, note) (labels t, t.note)

(* The multiples [i × m × 10^k] of a step, for [i] from [i0] to [i1]. *)
let multiples (m, k) (i0, i1) =
  Array.init
    (i1 - i0 + 1)
    (fun i -> float_of_string (Printf.sprintf "%de%d" ((i0 + i) * m) k))

let quantity_labels =
  group "quantities"
    [
      test "values a quarter apart share two decimals" (fun () ->
          reads [ "0.00"; "0.25"; "0.50" ] None (quantities [| 0.; 0.25; 0.5 |]));
      test "a large narrow range reads against an offset" (fun () ->
          reads
            [ "0.1"; "0.2"; "0.3"; "0.4"; "0.5" ]
            (Some "+10⁶")
            (quantities
               [| 1000000.1; 1000000.2; 1000000.3; 1000000.4; 1000000.5 |]));
      test "an offset of zero is no offset" (fun () ->
          reads
            [ "0.10000000000000000"; "0.30000000000000004" ]
            None
            (quantities [| 0.1; 0.1 +. 0.2 |]));
      test "values of both signs take no offset" (fun () ->
          reads
            [ "−1.0000001"; "1.0000001" ]
            (Some "×10⁶")
            (quantities [| -1000000.1; 1000000.1 |]));
      test "one value takes no offset" (fun () ->
          reads [ "1.23456789" ] (Some "×10⁶") (quantities [| 1234567.89 |]));
      test "seven digits take no offset" (fun () ->
          reads
            [ "12,345.67"; "12,345.68" ]
            None
            (quantities [| 12345.67; 12345.68 |]));
      test "an offset is cut from the value nearest zero" (fun () ->
          reads [ "0.9"; "1.1" ] (Some "+10⁶")
            (quantities [| 1000000.9; 1000001.1 |]));
      test "a negative offset is cut from the value nearest zero" (fun () ->
          reads [ "−1.1"; "−0.9" ] (Some "−10⁶")
            (quantities [| -1000001.1; -1000000.9 |]));
      test "negative values take a negative offset" (fun () ->
          reads
            [ "−0.5"; "−0.3"; "−0.1" ]
            (Some "−10⁶")
            (quantities [| -1000000.5; -1000000.3; -1000000.1 |]));
      test "a reversed scale reads against the same offset" (fun () ->
          let s = Scale.linear ~reverse:true ~domain:(1000000., 1000001.) () in
          reads [ "0.3"; "0.1" ] (Some "+10⁶")
            (Ticks.of_values s [| 1000000.1; 1000000.3 |]));
      test "millions read against a factor" (fun () ->
          reads
            [ "0.0"; "0.5"; "1.0"; "1.5"; "2.0" ]
            (Some "×10⁶")
            (quantities [| 0.; 500000.; 1000000.; 1500000.; 2000000. |]));
      test "small values take a factor" (fun () ->
          reads [ "10"; "20" ] (Some "×10⁻⁶")
            (quantities [| 0.00001; 0.00002 |]));
      test "10^-4 takes no factor" (fun () ->
          reads [ "0.0001"; "0.0002" ] None (quantities [| 0.0001; 0.0002 |]));
      test "10^5 takes no factor" (fun () ->
          reads [ "100,000"; "200,000" ] None
            (quantities [| 100000.; 200000. |]));
      test "zero alone reads 0" (fun () ->
          reads [ "0" ] None (quantities [| 0. |]));
      test "the least subnormal reads as its shortest decimal" (fun () ->
          reads [ "0"; "5" ] (Some "×10⁻³²⁴") (quantities [| 0.; 5e-324 |]));
      test "years stay ungrouped" (fun () ->
          reads [ "2000"; "2005"; "2010" ] None
            (quantities [| 2000.; 2005.; 2010. |]));
      test "ten thousands are grouped" (fun () ->
          reads [ "0"; "5,000"; "10,000" ] None
            (quantities [| 0.; 5000.; 10000. |]));
      (* The floats there are 4 apart, and 18014398509482010 is the midpoint of
         the first, whose mantissa is even, and the second, whose is odd. *)
      test "a midpoint is the decimal of the even float only" (fun () ->
          reads [ "0"; "2" ] (Some "+1.801439850948201×10¹⁶")
            (quantities [| 18014398509482008.; 18014398509482012. |]));
      (* 2^50 + 0.75 reads back from 1125899906842624.7 and .8, which are
         equally near it: the shortest decimal takes the even last digit. *)
      test "a value between two shortest decimals reads as the even one"
        (fun () ->
          let x = 0x1.0000000000003p+50 in
          equal (list string)
            [ "1,125,899,906,842,624.8" ]
            (labels
               (Ticks.of_values ~notation:Plain (linear 0. 0x1p51) [| x |])));
      prop "distinct values have distinct labels"
        (Gen.list ~size:(Gen.int_range 1 12) Gen.float)
        (fun vs ->
          let t =
            Ticks.of_values
              (linear (-.Float.max_float) Float.max_float)
              (Array.of_list vs)
          in
          let ls = labels t in
          equal (list string) (List.sort_uniq compare ls) (List.sort compare ls));
      test "an offset below a million is written plain and grouped" (fun () ->
          reads
            [ "0.001"; "0.002"; "0.003" ]
            (Some "+12,345")
            (quantities [| 12345.001; 12345.002; 12345.003 |]));
      test "a factor and an offset share the note" (fun () ->
          reads [ "1"; "2"; "3" ] (Some "×10⁻⁶ +2.5×10⁹")
            (quantities
               [| 2500000000.000001; 2500000000.000002; 2500000000.000003 |]));
      test "an offset of 10^-4 is written plain" (fun () ->
          reads [ "10"; "20" ] (Some "×10⁻¹² +0.0001")
            (quantities [| 0.00010000001; 0.00010000002 |]));
      test "an offset below 10^-4 is written as an exponent" (fun () ->
          reads [ "1"; "2" ] (Some "×10⁻¹² +1.234567×10⁻⁵")
            (quantities [| 0.000012345671; 0.000012345672 |]));
      test "plain labels share decimals" (fun () ->
          reads [ "0.00"; "0.25"; "0.50" ] None
            (quantities ~notation:Plain [| 0.; 0.25; 0.5 |]));
      test "plain labels take no offset" (fun () ->
          reads
            [ "1,000,000.1"; "1,000,000.2" ]
            None
            (quantities ~notation:Plain [| 1000000.1; 1000000.2 |]));
      test "percentages share decimals" (fun () ->
          reads [ "19.2%"; "20.0%" ] None
            (quantities ~notation:Percent [| 0.192; 0.2 |]));
      test "exponents take the decimals of the step" (fun () ->
          reads
            [ "0"; "1.5×10³"; "3×10³" ]
            None
            (quantities ~notation:Exponent [| 0.; 1500.; 3000. |]));
      test "exponents take the decimals of a fine step" (fun () ->
          reads
            [ "1.5×10⁻³"; "3×10⁻³" ]
            None
            (quantities ~notation:Exponent [| 0.0015; 0.003 |]));
      test "SI labels take the decimals of the step" (fun () ->
          reads
            [ "0"; "500"; "1k"; "1.5k" ]
            None
            (quantities ~notation:Si [| 0.; 500.; 1000.; 1500. |]));
      test "labels follow the locale" (fun () ->
          let locale = Locale.v ~decimal:"," ~group:"\u{202F}" ~minus:"-" () in
          let t =
            Ticks.of_values ~locale (linear (-1e9) 1e9)
              [| -12345.5; 0.; 12345.5 |]
          in
          equal (list string)
            [ "-12\u{202F}345,5"; "0,0"; "12\u{202F}345,5" ]
            (labels t));
      (* Rows from d3-scale's tickFormat-test.js: the label of one value among
         the multiples of a step, in a linear domain, by notation. *)
      cases "a value among multiples of a step reads as d3 writes it"
        ~id:(fun (n, _, _, _, _, _) -> n)
        [
          ("[0;1] by 0.1", None, (0., 1.), multiples (1, -1) (0, 10), 0.2, "0.2");
          ( "[0;1] by 0.05",
            None,
            (0., 1.),
            multiples (5, -2) (0, 20),
            0.2,
            "0.20" );
          ( "[-100;100] by 20",
            None,
            (-100., 100.),
            multiples (2, 1) (-5, 5),
            -20.,
            "−20" );
          ( "[0;1] by 0.1 in percent",
            Some Number.Percent,
            (0., 1.),
            multiples (1, -1) (0, 10),
            0.2,
            "20%" );
          ( "[0.19;0.21] by 0.002 in percent",
            Some Number.Percent,
            (0.19, 0.21),
            multiples (2, -3) (95, 105),
            0.2,
            "20.0%" );
        ]
        (fun (_, notation, (a, b), vs, x, expected) ->
          let t = Ticks.of_values ?notation (linear a b) vs in
          let i = Option.get (Array.find_index (Float.equal x) vs) in
          equal string expected (List.nth (labels t) i));
    ]

let uneven_labels =
  let reads expected vs =
    let s = Scale.pow ~exponent:0.5 ~domain:(0., 1e7) () in
    let t = Ticks.of_values s vs in
    equal (list string) expected (labels t);
    equal (option string) None t.note
  in
  group "uneven quantities"
    [
      test "equally far apart, they share their decimals" (fun () ->
          reads [ "0.0"; "0.5"; "1.0" ] [| 0.; 0.5; 1. |]);
      test "otherwise each is written alone" (fun () ->
          reads [ "0"; "0.05"; "1"; "20" ] [| 0.; 0.05; 1.; 20. |];
          reads
            [ "9×10⁻⁵"; "0.0001"; "50,000"; "10⁶" ]
            [| 9e-5; 1e-4; 5e4; 1e6 |]);
    ]

let log_labels =
  let reads expected s vs =
    equal (list string) expected (labels (Ticks.of_values s vs))
  in
  group "logarithms"
    [
      test "values that are not all powers are quantities" (fun () ->
          reads [ "2.0"; "3.0"; "4.5" ]
            (Scale.log ~domain:(1., 10.) ())
            [| 2.; 3.; 4.5 |]);
      test "a base above 16 labels its multiples as quantities" (fun () ->
          let s = Scale.log ~base:17. ~domain:(1., 1e4) () in
          reads [ "17"; "34" ] s [| 17.; 34. |];
          reads [ "17¹"; "17²" ] s [| 17.; 289. |]);
      test "base 10 within [10^-3;10^4] is plain" (fun () ->
          reads
            [ "0.01"; "0.1"; "1"; "10" ]
            (Scale.log ~domain:(1e-3, 1e5) ())
            [| 0.01; 0.1; 1.; 10. |]);
      test "base 10 at 10^-3 is plain" (fun () ->
          reads [ "0.001"; "0.01" ]
            (Scale.log ~domain:(1e-4, 1.) ())
            [| 0.001; 0.01 |]);
      test "base 10 groups ten thousand" (fun () ->
          reads
            [ "1"; "10"; "100"; "1,000"; "10,000" ]
            (Scale.log ~domain:(1., 1e5) ())
            [| 1.; 10.; 100.; 1000.; 10000. |]);
      test "base 10 beyond the range is in exponents" (fun () ->
          reads
            [ "10⁻⁵"; "2×10⁻⁵"; "10⁻⁴" ]
            (Scale.log ~domain:(1e-6, 1.) ())
            [| 1e-5; 2e-5; 1e-4 |]);
      test "every label takes the exponent form together" (fun () ->
          reads [ "10⁰"; "10⁵" ] (Scale.log ~domain:(1., 1e6) ()) [| 1.; 1e5 |]);
      test "10^i is the float nearest it" (fun () ->
          reads [ "10⁻⁵"; "10³" ]
            (Scale.log ~domain:(1e-6, 1e4) ())
            [| 1e-5; 1000. |]);
      test "symlog powers are signed" (fun () ->
          reads
            [ "−10"; "−1"; "0"; "1"; "10" ]
            (Scale.symlog ~domain:(-100., 100.) ())
            [| -10.; -1.; 0.; 1.; 10. |]);
      test "symlog beyond the range is in exponents" (fun () ->
          reads
            [ "−10⁵"; "0"; "10⁵" ]
            (Scale.symlog ~domain:(-1e6, 1e6) ())
            [| -1e5; 0.; 1e5 |]);
      test "base 2 is written as powers" (fun () ->
          reads
            [ "2⁰"; "2¹"; "2²"; "2³" ]
            (Scale.log ~base:2. ~domain:(1., 8.) ())
            [| 1.; 2.; 4.; 8. |]);
      test "multiples in base 16 are written n×16ⁱ" (fun () ->
          reads [ "16²"; "3×16²" ]
            (Scale.log ~base:16. ~domain:(1., 1000.) ())
            [| 256.; 768. |]);
      test "a fractional base is written plain" (fun () ->
          reads
            [ "1.5⁰"; "1.5¹"; "1.5²" ]
            (Scale.log ~base:1.5 ~domain:(1., 3.) ())
            [| 1.; 1.5; 2.25 |]);
      test "base e is written e" (fun () ->
          let e = Float.exp 1. in
          reads [ "e⁰"; "e¹"; "e²" ]
            (Scale.log ~base:e ~domain:(1., 10.) ())
            (Array.init 3 (fun i -> Float.pow e (Float.of_int i))));
      test "a notation writes each logarithm alone" (fun () ->
          let s = Scale.log ~domain:(1e-3, 10.) () in
          equal (list string) [ "10m"; "100m"; "1" ]
            (labels (Ticks.of_values ~notation:Si s [| 0.01; 0.1; 1. |]));
          equal (list string)
            [ "10⁻²"; "2×10⁻¹" ]
            (labels (Ticks.of_values ~notation:Exponent s [| 0.01; 0.2 |])));
      test "an SI prefix beyond quecto keeps its decimals" (fun () ->
          let s = Scale.log ~domain:(1e-33, 1e-30) () in
          equal (list string) [ "0.02q" ]
            (labels (Ticks.of_values ~notation:Si s [| 2e-32 |])));
    ]

(* The labels and contexts of instants, on a scale whose domain holds every year
   from -29000 to 33000. *)
let time_labels ?tz_offset_s ?locale vs =
  let s =
    Scale.time ?tz_offset_s
      ~domain:(Time.v S (-1_000_000_000_000L), Time.v S 1_000_000_000_000L)
      ()
  in
  let t = Ticks.of_values ?locale s (Array.of_list vs) in
  List.combine (labels t) (contexts t)

let label_context = list (pair string (option string))
let ns t k = Time.add (Time.nanoseconds 1) k t

let time_labels_group =
  group "time"
    [
      test "year starts are labelled by the year alone" (fun () ->
          equal label_context
            [ ("2024", None); ("2026", None) ]
            (time_labels
               [ at (2024, 1, 1) (0, 0, 0); at (2026, 1, 1) (0, 0, 0) ]));
      test "month starts read the month, the year on change" (fun () ->
          equal label_context
            [ ("Dec", Some "2025"); ("Jan", Some "2026"); ("Feb", None) ]
            (time_labels
               [
                 at (2025, 12, 1) (0, 0, 0);
                 at (2026, 1, 1) (0, 0, 0);
                 at (2026, 2, 1) (0, 0, 0);
               ]));
      test "day starts read the day, then the month and year" (fun () ->
          equal label_context
            [ ("3", Some "Mar 2026"); ("4", None) ]
            (time_labels
               [ at (2026, 3, 3) (0, 0, 0); at (2026, 3, 4) (0, 0, 0) ]));
      test "minute starts read the time, then the day and month" (fun () ->
          equal label_context
            [ ("14:05", Some "3 Mar"); ("14:10", None) ]
            (time_labels
               [ at (2026, 3, 3) (14, 5, 0); at (2026, 3, 3) (14, 10, 0) ]));
      test "second starts read the second, then the time to the minute"
        (fun () ->
          equal label_context
            [ (":09", Some "14:05"); (":10", None) ]
            (time_labels
               [ at (2026, 3, 3) (14, 5, 9); at (2026, 3, 3) (14, 5, 10) ]));
      test "year starts and a fraction are fractions" (fun () ->
          equal label_context
            [ (".5", Some "00:00:00"); (".5", None) ]
            (time_labels
               [
                 ns (at (2025, 1, 1) (0, 0, 0)) 500_000_000;
                 ns (at (2026, 1, 1) (0, 0, 0)) 500_000_000;
               ]));
      test "fractions take the fewest digits that write every value" (fun () ->
          equal label_context
            [ (".25", Some "14:05:09"); (".50", None) ]
            (time_labels
               [
                 ns (at (2026, 3, 3) (14, 5, 9)) 250_000_000;
                 ns (at (2026, 3, 3) (14, 5, 9)) 500_000_000;
               ]));
      test "a fraction has at least one digit" (fun () ->
          equal label_context
            [ (".0", Some "14:05:09"); (".5", None) ]
            (time_labels
               [
                 at (2026, 3, 3) (14, 5, 9);
                 ns (at (2026, 3, 3) (14, 5, 9)) 500_000_000;
               ]));
      test "nanoseconds take nine digits" (fun () ->
          equal label_context
            [ (".000000001", Some "00:00:00"); (".000000002", None) ]
            (time_labels
               [
                 ns (at (2026, 3, 3) (0, 0, 0)) 1;
                 ns (at (2026, 3, 3) (0, 0, 0)) 2;
               ]));
      test "a fraction takes the locale's decimal separator" (fun () ->
          equal label_context
            [ (",0", Some "00:00:00"); (",5", None) ]
            (time_labels ~locale:(french ())
               [
                 at (2026, 2, 1) (0, 0, 0);
                 ns (at (2026, 2, 1) (0, 0, 0)) 500_000_000;
               ]));
      test "labels are read at the scale's offset" (fun () ->
          equal label_context
            [ ("3", Some "Mar 2026") ]
            (time_labels ~tz_offset_s:3600
               [ Time.of_date ~tz_offset_s:3600 (2026, 3, 3) ]));
      test "months are named by the locale" (fun () ->
          equal label_context
            [ ("déc.", Some "2025"); ("janv.", Some "2026") ]
            (time_labels ~locale:(french ())
               [ at (2025, 12, 1) (0, 0, 0); at (2026, 1, 1) (0, 0, 0) ]));
      test "years of five digits are not grouped" (fun () ->
          equal label_context
            [ ("10000", None); ("10001", None) ]
            (time_labels
               [ at (10000, 1, 1) (0, 0, 0); at (10001, 1, 1) (0, 0, 0) ]));
      test "a negative year takes the locale's minus" (fun () ->
          equal label_context
            [ ("−500", None); ("0", None) ]
            (time_labels [ at (-500, 1, 1) (0, 0, 0); at (0, 1, 1) (0, 0, 0) ]));
    ]

let category_labels =
  group "categories"
    [
      test "a category is labelled by its label or its integer's text"
        (fun () ->
          let s = Scale.band ~domain:(Labels [| "a"; "b" |]) () in
          equal (list string) [ "a"; "b" ]
            (labels (Ticks.of_values s [| "b"; "a"; "z" |]));
          let s =
            Scale.band ~domain:(Indices [| (3, "the"); (7, "the") |]) ()
          in
          equal (list string) [ "the"; "the" ]
            (labels (Ticks.of_values s [| "7"; "3" |])));
    ]

(* Minor ticks *)

(* Rows [(q, b, length, ticks, minor)]: on [[0;b]] at [length], the step [q] is
   chosen, with the [ticks], and cuts into the parts its minor rule states, the
   [minor] values. *)
let q_minors =
  [
    ("1", 1., 60., [ "0"; "1" ], [ 0.2; 0.4; 0.6; 0.8 ]);
    ("5", 6., 60., [ "0"; "5" ], [ 1.; 2.; 3.; 4.; 6. ]);
    ( "2.5",
      7.5,
      80.,
      [ "0.0"; "2.5"; "5.0"; "7.5" ],
      [ 0.5; 1.; 1.5; 2.; 3.; 3.5; 4.; 4.5; 5.5; 6.; 6.5; 7. ] );
    ("2", 2., 60., [ "0"; "2" ], [ 0.5; 1.; 1.5 ]);
  ]

(* [minor_at s t vs] states that the minor ticks of [t] are at the values [vs]
   of [s]. *)
let minor_at s (t : Ticks.t) vs =
  equal (list float_exact) (List.map (Scale.normalize s) vs) t.minor

let minor_ticks =
  group "minor"
    [
      cases "a step cuts into its parts, beyond the outer ticks to the ends"
        ~id:(fun (q, _, _, _, _) -> "q = " ^ q)
        q_minors
        (fun (_, b, length, ticks, minor) ->
          let s = linear 0. b in
          let t = Ticks.choose ~length ~measure s in
          equal (list string) ticks (labels t);
          minor_at s t minor);
      test "a skip leaves its multiples as minor ticks" (fun () ->
          let s = linear 0.62 0.97 in
          let t = Ticks.choose ~notation:Percent ~length:180. ~measure s in
          equal (list string) [ "65%"; "75%"; "85%"; "95%" ] (labels t);
          minor_at s t [ 0.7; 0.8; 0.9 ]);
      test "a log axis takes the multiples its powers leave out" (fun () ->
          let s = Scale.log ~domain:(0.0123, 4.2) () in
          let t = Ticks.choose ~length:180. ~measure s in
          equal (list string) [ "0.1"; "1" ] (labels t);
          minor_at s t
            [
              0.02;
              0.03;
              0.04;
              0.05;
              0.06;
              0.07;
              0.08;
              0.09;
              0.2;
              0.3;
              0.4;
              0.5;
              0.6;
              0.7;
              0.8;
              0.9;
              2.;
              3.;
              4.;
            ]);
      test "a day cuts into six hours" (fun () ->
          let s =
            Scale.time
              ~domain:(at (2026, 3, 2) (23, 0, 0), at (2026, 3, 6) (1, 0, 0))
              ()
          in
          let t = Ticks.choose ~length:300. ~measure s in
          equal (list string) [ "3"; "4"; "5"; "6" ] (labels t);
          minor_at s t
            (List.concat_map
               (fun d ->
                 List.map (fun h -> at (2026, 3, d) (h, 0, 0)) [ 6; 12; 18 ])
               [ 3; 4; 5 ]));
      test "a week cuts into days" (fun () ->
          let a = Time.of_date (2026, 3, 2) in
          let s = Scale.time ~domain:(a, Time.add (Time.days 1) 21 a) () in
          let t = Ticks.choose ~length:150. ~measure s in
          equal (list string) [ "2"; "9"; "16"; "23" ] (labels t);
          (* The days from the 2nd to the 23rd that start no week. *)
          let days =
            List.filter (fun d -> (d - 2) mod 7 <> 0) (List.init 22 (( + ) 2))
          in
          minor_at s t (List.map (fun d -> Time.of_date (2026, 3, d)) days));
      test "two weeks cut into the weeks the skip leaves out" (fun () ->
          let a = Time.of_date (2026, 3, 2) in
          let s = Scale.time ~domain:(a, Time.add (Time.days 1) 56 a) () in
          let t = Ticks.choose ~length:250. ~measure s in
          equal (list string) [ "2"; "16"; "30"; "13"; "27" ] (labels t);
          minor_at s t
            [
              Time.of_date (2026, 3, 9);
              Time.of_date (2026, 3, 23);
              Time.of_date (2026, 4, 6);
              Time.of_date (2026, 4, 20);
            ]);
    ]

let equal_tests =
  group "equal"
    [
      test "equal holds iff major ticks, minor positions and notes are equal"
        (fun () ->
          let s = linear 0. 10. in
          equal ticks_w
            (Ticks.of_values s [| 1.; 2. |])
            (Ticks.of_values s [| 2.; 1. |]);
          not_equal ticks_w
            (Ticks.of_values s [| 1.; 2. |])
            (Ticks.of_values s [| 1.; 3. |]);
          not_equal ticks_w
            (Ticks.of_values s [| 1.; 2. |])
            (Ticks.of_values s [| 1. |]);
          not_equal ticks_w
            (Ticks.of_values s [| 1.; 2. |])
            (Ticks.of_values ~notation:Percent s [| 1.; 2. |]);
          let s = linear 0. 2. in
          let chosen = Ticks.choose ~length:200. ~measure:(fun _ -> 40.) s in
          not_equal ticks_w (Ticks.of_values s [| 0.; 1.; 2. |]) chosen);
    ]

let () =
  exit
    (run "Ticks"
       [
         ticks;
         choose;
         of_values;
         candidates;
         quantity_labels;
         uneven_labels;
         log_labels;
         time_labels_group;
         category_labels;
         minor_ticks;
         equal_tests;
       ])
