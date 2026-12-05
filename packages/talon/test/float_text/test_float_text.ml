(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The decimal digits talon writes a column's floats with. The laws compare a
   decimal with a float exactly, in integers, so that no C library takes
   part. *)

open Windtrap
module F = Talon_float_text.Float_text

let digits = pair string int

(* Exact comparison *)

(* Naturals in limbs of 24 bits, least significant first. [mul a m c] is [a m +
   c] for [m] and [c] below 2^24, so every product stays below 2^48. *)
let mul a m c =
  let carry = ref c in
  let r =
    Array.map
      (fun l ->
        let t = (l * m) + !carry in
        carry := t lsr 24;
        t land 0xFF_FFFF)
      a
  in
  if !carry = 0 then r else Array.append r [| !carry |]

let rec times a ~twos ~tens =
  if twos > 0 then times (mul a (1 lsl min twos 23) 0) ~twos:(twos - 23) ~tens
  else if tens > 0 then times (mul a 10 0) ~twos ~tens:(tens - 1)
  else a

let compare_nat a b =
  let top a =
    let n = ref (Array.length a) in
    while !n > 0 && a.(!n - 1) = 0 do
      decr n
    done;
    !n
  in
  let n = top a and m = top b in
  if n <> m then Int.compare n m
  else
    let i = ref (n - 1) in
    while !i >= 0 && a.(!i) = b.(!i) do
      decr i
    done;
    if !i < 0 then 0 else Int.compare a.(!i) b.(!i)

(* [compare_dec (d, e) n q] compares [d 10^e] with [n 2^q], for [n] below 2^62,
   by multiplying both by [10^-e] and [2^-q] where those are whole. *)
let compare_dec (d, e) n q =
  let digit a c = mul a 10 (Char.code c - Char.code '0') in
  let dec = String.fold_left digit [| 0 |] d in
  let bin = [| n land 0xFF_FFFF; (n lsr 24) land 0xFF_FFFF; n lsr 48 |] in
  compare_nat
    (times dec ~twos:(max 0 (-q)) ~tens:(max 0 e))
    (times bin ~twos:(max 0 q) ~tens:(max 0 (-e)))

(* [decode x] is [(c, q)] with [|x| = c 2^q] and [q] at least the subnormals'
   exponent. *)
let decode x =
  let x = Float.abs x in
  let q = if x = 0. then -1074 else max (snd (Float.frexp x) - 53) (-1074) in
  (Float.to_int (Float.ldexp x (-q)), q)

(* [near (s, t) c q] is whether [c 2^q] is not the decimal [(s, t)], of at most
   17 digits, but lies within half a unit of its 17th significant digit: a
   printer that keeps 17 digits reads it as [(s, t)]. *)
let near (s, t) c q =
  let pad = 17 - String.length s in
  pad >= 0
  &&
  let v = int_of_string (s ^ String.make pad '0') * 10 in
  let at = t - pad - 1 in
  compare_dec (s, t) c q <> 0
  && compare_dec (string_of_int (v - 5), at) c q < 0
  && compare_dec (string_of_int (v + 5), at) c q > 0

(* [nearest x de ~down ~up ~even] checks that [|x|] lies between [down] and
   [up], the midpoints from the decimal [de] to the multiples beside it on its
   grid (no [down] below zero), and on a midpoint only if [de] is the even
   multiple: [de] is the multiple nearest [|x|], ties to even. *)
let nearest x de ~down ~up ~even =
  let c, q = decode x in
  let o_up = compare_dec up c q in
  let o_down = match down with None -> -1 | Some d -> compare_dec d c q in
  cover "a tie" (o_up = 0 || o_down = 0);
  satisfies
    ~claim:(Printf.sprintf "the multiple nearest %h, ties to even" x)
    digits
    (fun _ ->
      (o_up > 0 || (o_up = 0 && even)) && (o_down < 0 || (o_down = 0 && even)))
    de

(* Inputs *)

let bits lo hi = Gen.map Int64.float_of_bits (Gen.int64_range lo hi)
let signed gen = Gen.(map (fun (x, s) -> if s then -.x else x) (pair gen bool))

(* [k] units in the last place from [x], positive and finite. *)
let ulps x k = Int64.float_of_bits (Int64.add (Int64.bits_of_float x) k)

let double =
  let open Gen in
  signed
    (frequency
       [
         (4, map Float.abs float);
         (1, bits 1L 0xF_FFFF_FFFF_FFFFL);
         ( 2,
           let+ e = int_range (-1022) 1023 and+ k = int_range (-2) 2 in
           ulps (Float.ldexp 1. e) (Int64.of_int k) );
         ( 2,
           let+ d = int_range 1 999 and+ j = int_range (-323) 305 in
           float_of_string (Printf.sprintf "%de%d" d j) );
         (1, map (fun k -> ulps max_float (Int64.of_int (-k))) (int_range 0 3));
       ])

(* Finite doubles, and multiples of 1/8 whose digits end in 5 at some grid. *)
let finite =
  Gen.(
    frequency
      [
        (3, double);
        (2, map (fun k -> float_of_int k /. 8.) (int_range (-80_000) 80_000));
      ])
  |> Gen.with_pp (fun ppf x -> Format.fprintf ppf "%h" x)

(* [fives] is the float nearest a decimal of [n + 1] digits ending in 5, and
   [n]: rounding it to [n] digits is often near a tie. *)
let fives =
  let open Gen in
  let* n = int_range 1 15 in
  let rec pow10 k = if k = 0 then 1 else 10 * pow10 (k - 1) in
  let+ m = int_range (pow10 (n - 1)) (pow10 n - 1)
  and+ j = int_range (-300) 290
  and+ neg = bool in
  let x = float_of_string (Printf.sprintf "%d5e%d" m j) in
  ((if neg then -.x else x), n)

(* 5^1074, the digits of 2^-1074 = 5^1074 10^-1074, by schoolbook multiplication
   in base 10. *)
let pow5_1074 () =
  let a = Array.make 800 0 in
  a.(0) <- 1;
  for _ = 1 to 1074 do
    let carry = ref 0 in
    for i = 0 to Array.length a - 1 do
      let t = (a.(i) * 5) + !carry in
      a.(i) <- t mod 10;
      carry := t / 10
    done
  done;
  let top = ref (Array.length a - 1) in
  while a.(!top) = 0 do
    decr top
  done;
  String.init (!top + 1) (fun i -> Char.chr (48 + a.(!top - i)))

(* Laws *)

let significant =
  group "significant"
    [
      prop "rounds |x| to n significant digits, ties to even" ~count:2000
        Gen.(frequency [ (3, pair finite (int_range 1 16)); (1, fives) ])
        (fun (x, n) ->
          let d, e = F.significant n x in
          if x <> 0. then begin
            at_most int ~than:n (String.length d);
            (* [d 10^e] is [m] multiples of [10^k], [k] its [n]-th digit's
               place. Below a power of ten, [d] = 1, the multiple next down is
               on the grid one digit finer, where it is even. *)
            let k = String.length d - n + e in
            let m = int_of_string (d ^ String.make (e - k) '0') in
            let down =
              if d = "1" then (string_of_int ((100 * m) - 5), k - 2)
              else (string_of_int ((10 * m) - 5), k - 1)
            in
            let up = (string_of_int ((10 * m) + 5), k - 1) in
            let c, q = decode x in
            cover "near a tie" (near up c q || near down c q);
            nearest x (d, e) ~down:(Some down) ~up
              ~even:(d = "1" || m land 1 = 0)
          end);
      cases "gives the stated digits"
        ~id:(fun (n, x, _) -> Printf.sprintf "%d %h" n x)
        [
          (3, 135.5625, ("136", 0));
          (2, 0.125, ("12", -2));
          (6, 1e16, ("1", 16));
          (1, 0., ("0", 0));
          (1, -0., ("0", 0));
          ( max_int,
            0.005,
            ("5000000000000000104083408558608425664715468883514404296875", -60)
          );
        ]
        (fun (n, x, de) -> equal digits de (F.significant n x));
      test "gives 5e-324 at max_int digits as 5^1074 10^-1074" (fun () ->
          equal digits (pow5_1074 (), -1074) (F.significant max_int 5e-324));
      cases "raises for n below 1, or x not finite" ~id:fst
        [
          ("n 0", (0, 1.));
          ("n min_int", (min_int, 1.));
          ("nan", (3, Float.nan));
          ("inf", (3, Float.infinity));
          ("-inf", (3, Float.neg_infinity));
        ]
        (fun (_, (n, x)) ->
          raises_match Exn.invalid_arg (fun () -> F.significant n x));
    ]

let decimals =
  group "decimals"
    [
      prop "rounds |x| to a multiple of 10^-n, ties to even" ~count:2000
        Gen.(
          pair
            (frequency
               [
                 (1, float_range (-1e6) 1e6);
                 ( 1,
                   map (fun k -> float_of_int k /. 8.) (int_range (-8000) 8000)
                 );
               ])
            (int_range (-3) 10))
        (fun (x, n) ->
          (* [d 10^e] is [m] multiples of [10^-n]. *)
          let d, e = F.decimals n x in
          let m =
            if d = "0" then 0 else int_of_string (d ^ String.make (e + n) '0')
          in
          let down = (string_of_int ((10 * m) - 5), -n - 1) in
          nearest x (d, e)
            ~down:(if m = 0 then None else Some down)
            ~up:(string_of_int ((10 * m) + 5), -n - 1)
            ~even:(m land 1 = 0));
      cases "gives the stated digits"
        ~id:(fun (n, x, _) -> Printf.sprintf "%d %h" n x)
        [
          (2, 0.125, ("12", -2));
          (0, 0.5, ("0", 0));
          (0, 1.5, ("2", 0));
          (0, 2.5, ("2", 0));
          (-2, 1250., ("12", 2));
          (2, -0.001, ("0", 0));
          (6, 5e-324, ("0", 0));
          (max_int, 1.5, ("15", -1));
          (min_int, 1.5, ("0", 0));
        ]
        (fun (n, x, de) -> equal digits de (F.decimals n x));
      cases "raises for x not finite" ~id:(Printf.sprintf "%h")
        [ Float.nan; Float.infinity; Float.neg_infinity ] (fun x ->
          raises_match Exn.invalid_arg (fun () -> F.decimals 2 x));
    ]

let () = exit (run "talon float text" [ significant; decimals ])
