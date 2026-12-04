(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Nx.Rng: Threefry's known answers, the laws between keys and draws, each
   sampler's bits as nx.mli states them, and its distribution within the bound
   of a stated inequality, over drawn keys. *)

open Windtrap
open Nx_support
module A = Nx_array
module Rng = Nx.Rng

let m = Nx_support.memory

module S2 = (val Nx.devices [ m 0; m 1 ])
module S4 = (val Nx.devices [ m 0; m 1; m 2; m 3 ])
module Count = (val Nx.devices ~kernels:(module Nx_support.Counting) [ m 3 ])

let message f =
  match f () with _ -> "no exception" | exception Invalid_argument m -> m

(* [x]'s elements in row-major order, computed on the host. *)
let read x =
  A.to_array (Option.get (Nx.Repr.array ~by:"test" (Nx.place Nx.Host.on x)))

(* [x]'s elements on the first device of its set. *)
let shard x = A.to_array (Iarray.get (Nx.Repr.shards ~by:"test" x) 0)

let host_of dt s xs =
  Nx.Repr.of_array Nx.Host.v (A.of_array dt (Iarray.of_array s) xs)

let words k = read (Rng.to_tensor k)

(* An int32 word as the unsigned 32-bit value it holds. *)
let u32 w = Int64.logand (Int64.of_int32 w) 0xFFFF_FFFFL
let word = Int32.of_int
let numel s = Array.fold_left ( * ) 1 s

(* Block [i] of the words [ws] of [split_batch]: a uint64, the first word
   low. *)
let block ws i =
  Int64.logor (u32 ws.(2 * i)) (Int64.shift_left (u32 ws.((2 * i) + 1)) 32)

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

(* Shapes up to rank 6, half of them of rank 5 or 6 with no extent below 2,
   whose positions weigh every axis. *)
let shapes =
  Gen.one_of
    [
      Gen.array ~size:(Gen.int_range 0 6) (Gen.int_range 0 4);
      Gen.array ~size:(Gen.int_range 5 6) (Gen.int_range 2 3);
    ]
  |> Gen.with_pp pp_shape

let seeds = Gen.int

(* Indices [fold_in] takes, int32's and the wider: an OCaml [int]. *)
let indices =
  Gen.one_of
    [
      Gen.map Int64.of_int32 Gen.int32;
      Gen.int64_range (Int64.of_int min_int) (Int64.of_int max_int);
    ]

(* The key of any two words. *)
let keys =
  Gen.map
    (fun (w0, w1) -> Rng.of_tensor (host_of Nx.int32 [| 2 |] [| w0; w1 |]))
    (Gen.pair Gen.int32 Gen.int32)

type float_dtype = F : (float, 's) A.Dtype.t -> float_dtype

let pp_dtype ppf (F dt) = Format.pp_print_string ppf (A.Dtype.name dt)
let wide = Gen.of_list ~pp:pp_dtype [ F Nx.float32; F Nx.float64 ]

(* Each float dtype with its uniform draw's precision [p], from its format: its
   significand's width, and 1 for float4_e2m1fn, whose values below 1 are 0 and
   1/2. *)
let float_dtypes =
  [
    (F Nx.float32, 24);
    (F Nx.float64, 53);
    (F Nx.bfloat16, 8);
    (F Nx.float16, 11);
    (F Nx.float8_e4m3fn, 4);
    (F Nx.float8_e5m2, 3);
    (F Nx.float4_e2m1fn, 1);
  ]

let floats = Gen.of_list ~pp:(fun ppf (dt, _) -> pp_dtype ppf dt) float_dtypes
let pp_float ppf x = Format.fprintf ppf "%h" x
let floats_of xs = Gen.of_list ~pp:pp_float xs

(* A parameter: a value, or the least positive value of the dtype it is given
   in. *)
type param = Least | V of float

(* [x] as [dt] holds it. *)
let at (type s) (dt : (float, s) A.Dtype.t) = function
  | Least ->
      let f = A.Dtype.float_format dt in
      f.min_normal *. f.epsilon
  | V x -> A.Dtype.of_float dt x

(* Statistics

   Every statistical check fails draws of the distribution it states with
   probability below [delta], by the inequality it names, and no test makes more
   than 10^4 checks in a run: a test fails a correct sampler in a run with
   probability below 1e-9. A check sees a distribution's CDF or a mean to within
   its bound. A wrong bit, or another formula of the same distribution, is for
   the exact laws beside it to catch. *)

let delta = 1e-13
let level = log (2. /. delta)

(* Draws per check. *)
let n = 1 lsl 15
let mean xs = Array.fold_left ( +. ) 0. xs /. Float.of_int (Array.length xs)

(* A float32 draw lies within a few units in its last place of the exact value
   it rounds, which moves the CDF by that error times the density: below 2^-13
   for every distribution here, [|x| f(x)] being below 2^11. *)
let float32_slack = 0x1p-13

(* The Dvoretzky-Kiefer-Wolfowitz inequality with Massart's constant: the
   empirical CDF of [m] independent draws of any distribution lies within [ε] of
   it everywhere but with probability [2 e^(-2 m ε²)], so within [√(L / 2m)], [L
   = ln (2 / δ)], but with probability [δ]. [slack] adds what the check knows of
   its own error. The CDF is read at the ends of each distinct draw's cell, in
   increasing order: [below x] is the chance of a draw below [x], [through x] of
   one at most [x]. *)
let dkw ?msg ?(slack = 0.) ~below ~through xs =
  Array.iteri
    (fun j x ->
      if Float.is_nan x then
        failf "%sdraw %d is NaN"
          (Option.fold ~none:"" ~some:(fun m -> m ^ ": ") msg)
          j)
    xs;
  let xs = Array.copy xs in
  Array.sort Float.compare xs;
  let m = Array.length xs in
  let mf = Float.of_int m in
  let d = ref 0. and i = ref 0 in
  while !i < m do
    let x = xs.(!i) and j = ref (!i + 1) in
    while !j < m && Float.equal xs.(!j) x do
      incr j
    done;
    d := Float.max !d (gap (Float.of_int !i /. mf) (below x));
    d := Float.max !d (gap (Float.of_int !j /. mf) (through x));
    i := !j
  done;
  at_most ?msg float_exact ~than:(sqrt (level /. (2. *. mf)) +. slack) !d

(* Bernstein's inequality: the mean of [m] independent values within [range] of
   their mean, of variance at most [var], lies within [√(2 var L / m) + 2 range
   L / 3m] of it but with probability [δ]. *)
let within ~var ~range m =
  let mf = Float.of_int m in
  sqrt (2. *. var *. level /. mf) +. (2. *. range *. level /. (3. *. mf))

let bernstein ?msg ?(slack = 0.) ~var ~range want xs =
  at_most ?msg float_exact
    ~than:(within ~var ~range (Array.length xs) +. slack)
    (gap (mean xs) want)

(* [hits] of [total] draws, each a hit with probability [p]: Bernstein's bound
   on indicators. *)
let frequency ?msg ?(slack = 0.) ~p hits total =
  at_most ?msg float_exact
    ~than:
      (within ~var:(p *. (1. -. p)) ~range:(Float.max p (1. -. p)) total
      +. slack)
    (Float.abs ((Float.of_int hits /. Float.of_int total) -. p))

(* A sampler that takes another distribution's draw in about one element of
   [10^9] (a fallback past its last round) holds three such draws in [n] with
   probability below 10^-16, which moves its CDF by [3 / n]. *)
let fallbacks = 3. /. Float.of_int n

(* The CDF of a distribution on the integers from the ratio [r k = pmf (k + 1) /
   pmf k], over [[lo, hi]], which holds all but [10^-300] of its mass: the pmf
   from its mode outward, normalised. Its rounding errors add below [10^-9]. *)
let integer_cdf ~mode ~lo ~hi ratio =
  let w = Array.make (hi - lo + 1) 0. in
  w.(mode - lo) <- 1.;
  for k = mode to hi - 1 do
    w.(k + 1 - lo) <- w.(k - lo) *. ratio k
  done;
  for k = mode - 1 downto lo do
    w.(k - lo) <- w.(k + 1 - lo) /. ratio k
  done;
  let total = Array.fold_left ( +. ) 0. w in
  let acc = ref 0. in
  let c =
    Array.map
      (fun x ->
        acc := !acc +. (x /. total);
        !acc)
      w
  in
  fun x ->
    let k = Float.to_int (Float.floor x) in
    if k < lo then 0. else if k > hi then 1. else c.(k - lo)

(* A count's DKW check against [cdf]: below [x] is the CDF at [x - 1]. *)
let counts_follow ?msg ?(slack = 0.) cdf xs =
  dkw ?msg ~slack:(slack +. 1e-9)
    ~below:(fun x -> cdf (x -. 1.))
    ~through:cdf xs

(* Two keys' draws are uncorrelated: the mean product of their centred float64
   uniform draws, each product within 1/4 of 0 and of variance 1/144, is within
   Bernstein's bound of 0. *)
let uncorrelated k k' =
  let a = read (Rng.uniform ~key:k Nx.float64 [| n |]) in
  let b = read (Rng.uniform ~key:k' Nx.float64 [| n |]) in
  bernstein ~var:(1. /. 144.) ~range:0.25 0.
    (Array.map2 (fun x y -> (x -. 0.5) *. (y -. 0.5)) a b)

(* Keys as a description *)

(* A key's words, int32's extremes among them. *)
let key_words =
  Gen.frequency
    [
      (1, Gen.of_list [ Int32.min_int; Int32.max_int; 0l; -1l ]); (3, Gen.int32);
    ]

(* One key, an empty batch, a batch of one key, of [n] keys and of [a; b]
   keys. *)
let key_shapes =
  Gen.one_of
    [
      Gen.constant [| 2 |];
      Gen.constant [| 0; 2 |];
      Gen.constant [| 1; 2 |];
      Gen.map (fun n -> [| n; 2 |]) (Gen.int_range 2 5);
      Gen.map
        (fun (a, b) -> [| a; b; 2 |])
        (Gen.pair (Gen.int_range 0 3) (Gen.int_range 1 3));
    ]

let batches =
  (let open Gen in
   let* s = key_shapes in
   let+ ws = array ~size:(constant (numel s)) key_words in
   Rng.of_tensor (host_of Nx.int32 s ws))
  |> Gen.with_pp (fun ppf k ->
      Format.fprintf ppf "%a [%s]" pp_shape
        (Nx.shape (Rng.to_tensor k))
        (String.concat "; "
           (Array.to_list (Array.map Int32.to_string (words k)))))

let pp_visits s k =
  List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) (Nx.Ptree.visits s k)

(* [Rng.ptree] walks what [Nx.Ptree.v Rng.walk] walks. *)
let ptree_law k =
  let s = Nx.shape (Rng.to_tensor k) in
  let extreme w = Int32.equal w Int32.min_int || Int32.equal w Int32.max_int in
  cover "one key" (Array.length s = 1);
  cover "an empty batch" (numel s = 0);
  cover "a batch of one key" (s = [| 1; 2 |]);
  cover "a batch of rank 3" (Array.length s = 3);
  cover "an int32 extreme word" (Array.exists extreme (words k));
  equal ~msg:"visits" (list string) [ "the root: a leaf" ]
    (pp_visits Rng.ptree k);
  equal ~msg:"Nx.Ptree.v Rng.walk's visits" (list string)
    (pp_visits (Nx.Ptree.v Rng.walk) k)
    (pp_visits Rng.ptree k);
  let leaves, _ = Nx.Ptree.flatten Rng.ptree k in
  equal ~msg:"rebuild of flatten" (array int32) (words k)
    (words (Nx.Ptree.rebuild Rng.ptree ~like:k leaves))

(* Bound once, as a user binds it: a description of keys at every set. *)
let described = Rng.ptree

(* [k]'s words, mapped by [described] at [D]'s set, a brand that exists only
   where [D] is unpacked. *)
let mapped_on (module D : Nx.Devices) k =
  words (Nx.Ptree.map described (fun _ a -> a) (Rng.place D.on k))

(* Draws *)

(* Each sampler at fixed parameters, its draw of a shape read as floats. *)
let sampler_list =
  let of_ints xs = Array.map Int32.to_float xs in
  let full dt s v = host_of dt s (Array.make (numel s) v) in
  let counts s = host_of Nx.int32 s (Array.make (numel s) 40l) in
  [
    ("bits", fun k s -> of_ints (read (Rng.bits ~key:k s)));
    ("uniform", fun k s -> read (Rng.uniform ~key:k Nx.float16 s));
    ("normal", fun k s -> read (Rng.normal ~key:k Nx.float32 s));
    ("exponential", fun k s -> read (Rng.exponential ~key:k Nx.float64 s));
    ("gumbel", fun k s -> read (Rng.gumbel ~key:k Nx.float32 s));
    ( "randint",
      fun k s ->
        of_ints
          (read
             (Rng.randint ~key:k ~low:(full Nx.int32 s (-9l))
                (full Nx.int32 s 1000l))) );
    ( "bernoulli",
      fun k s ->
        Array.map Bool.to_float
          (read (Rng.bernoulli ~key:k (full Nx.float32 s 0.3))) );
    ("gamma", fun k s -> read (Rng.gamma ~key:k (full Nx.float32 s 0.7)));
    ( "beta",
      fun k s ->
        read (Rng.beta ~key:k (full Nx.float64 s 2.) (full Nx.float64 s 0.5)) );
    ("von_mises", fun k s -> read (Rng.von_mises ~key:k (full Nx.float32 s 3.)));
    ( "poisson",
      fun k s -> of_ints (read (Rng.poisson ~key:k (full Nx.float64 s 30.))) );
    ( "binomial",
      fun k s ->
        of_ints (read (Rng.binomial ~key:k (counts s) (full Nx.float32 s 0.25)))
    );
    ( "truncated_normal",
      fun k s ->
        read
          (Rng.truncated_normal ~key:k (full Nx.float32 s (-1.))
             (full Nx.float32 s 2.)) );
    ( "dirichlet",
      fun k s ->
        let a = full Nx.float64 (Array.append s [| 3 |]) 0.7 in
        read (Rng.dirichlet ~key:k a) );
    ( "categorical",
      fun k s ->
        let logits = full Nx.float32 (Array.append s [| 4 |]) 0. in
        Array.map Int64.to_float (read (Rng.categorical ~key:k logits)) );
    ( "permutation",
      fun k s ->
        Array.map Int64.to_float (read (Rng.permutation ~key:k (numel s))) );
  ]

let samplers =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    sampler_list

(* The samplers with array parameters of the draw's shape, and dirichlet and
   categorical, whose parameters add an axis of components or categories. *)
let rows = [ "dirichlet"; "categorical" ]

let shape_only =
  [ "bits"; "uniform"; "normal"; "exponential"; "gumbel"; "permutation" ]

let sampled names =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    (List.filter (fun (name, _) -> names name) sampler_list)

let elementwise =
  sampled (fun n -> not (List.mem n rows || List.mem n shape_only))

let rowwise = sampled (fun n -> List.mem n rows)

(* A shape of rank up to 3 with no empty axis, and the axes that share a key.
   One time in four no axis shares one, and one time in four some axes of extent
   2 or 3 share one and others do not, the two cases "a key broadcast with the
   parameters" covers. *)
let sharing =
  let open Gen in
  let any =
    let* s = array ~size:(int_range 0 3) (int_range 1 3) in
    let+ shared = array ~size:(constant (Array.length s)) bool in
    (s, shared)
  in
  let per_element =
    let+ s = array ~size:(int_range 1 3) (int_range 2 3) in
    (s, Array.make (Array.length s) false)
  in
  (* The bits of [mask] mark the shared axes; it is neither 0 nor all ones. *)
  let mixed =
    let* s = array ~size:(int_range 2 3) (int_range 2 3) in
    let r = Array.length s in
    let+ mask = int_range 1 ((1 lsl r) - 2) in
    (s, Array.init r (fun a -> mask land (1 lsl a) <> 0))
  in
  frequency [ (2, any); (1, per_element); (1, mixed) ]
  |> with_pp (fun ppf (s, _) -> pp_shape ppf s)

(* Keys of batch shape [ks]: row [i] of [split_batch] of [k] at the [i]th place
   in C order. *)
let keyed k ks =
  Rng.of_tensor
    (Nx.reshape (Array.append ks [| 2 |])
       (Rng.to_tensor (Rng.split_batch ~n:(numel ks) k)))

(* [n] keys of batch shape [[n; 1; 1; 1]]. *)
let leading n k = keyed k [| n; 1; 1; 1 |]

(* The place in C order of the index [at] of shape [s]. *)
let flat s at =
  let p = ref 0 in
  Array.iteri (fun a x -> p := (!p * s.(a)) + x) at;
  !p

(* The words [w] at their uniform's precision [p] of 24 or less: their low [p]
   bits scaled by [2^-p]. *)
let low_bits p w =
  Float.ldexp (Int32.to_float (Int32.logand w (word ((1 lsl p) - 1)))) (-p)

(* 53 bits of block [i] of [ws]: its first word's low 21 bits over its
   second. *)
let bits53 ws i =
  Int64.logor
    (Int64.shift_left (Int64.logand (u32 ws.(2 * i)) 0x1F_FFFFL) 32)
    (u32 ws.((2 * i) + 1))

(* [⌊w r / 2^128⌋] for the 128-bit [w] whose high and low halves are the uint64
   [hi] and [lo], and the uint64 [r]: schoolbook multiplication of base-2^16
   digits, its product's digits 8 to 11. *)
let mul_shift ~hi ~lo r =
  let digits x =
    Array.init 4 (fun i ->
        Int64.to_int
          (Int64.logand (Int64.shift_right_logical x (16 * i)) 0xFFFFL))
  in
  let w = Array.append (digits lo) (digits hi) and r = digits r in
  let p = Array.make 12 0 in
  Array.iteri
    (fun i a -> Array.iteri (fun j b -> p.(i + j) <- p.(i + j) + (a * b)) r)
    w;
  let carry = ref 0 in
  for k = 0 to 11 do
    let v = p.(k) + !carry in
    p.(k) <- v land 0xFFFF;
    carry := v lsr 16
  done;
  Array.fold_right
    (fun d acc -> Int64.logor (Int64.shift_left acc 16) (Int64.of_int d))
    (Array.sub p 8 4) 0L

(* Draw [j] of [\[low, high)] from the blocks of [ws]: [low] plus the
   multiply-shift of blocks [2j] and [2j + 1] by the range, all modulo 2^64. *)
let below64 ws ~low ~high j =
  let r = Int64.sub high low in
  Int64.add low
    (mul_shift ~hi:(block ws (2 * j)) ~lo:(block ws ((2 * j) + 1)) r)

(* A range [low, high) inside int32: small ones, ones at its extremes, and the
   whole of it. *)
let ranges =
  let open Gen in
  let fits v = v >= -0x8000_0000 && v <= 0x7FFF_FFFF in
  let pp ppf (l, h) = Format.fprintf ppf "[%d, %d)" l h in
  one_of
    [
      (let+ low = int_range (-0x8000_0000) 0x7FFF_FFFE
       and+ width = int_range 1 64 in
       (low, min (low + width) 0x7FFF_FFFF));
      (let+ a = int_range (-0x8000_0000) 0x7FFF_FFFF
       and+ b = int_range (-0x8000_0000) 0x7FFF_FFFF in
       if a = b then (a, a + 1) else (min a b, max a b));
      of_list [ (-0x8000_0000, 0x7FFF_FFFF); (-0x8000_0000, -0x7FFF_FFFF) ];
    ]
  |> such_that (fun (l, h) -> fits l && fits h && l < h)
  |> with_pp pp

(* Each integer dtype, with the order of its values. *)
type int_dtype = I : ('v, 's) A.Dtype.t * ('v -> 'v -> int) -> int_dtype

let integer_dtypes =
  Gen.of_list
    ~pp:(fun ppf (I (dt, _)) -> Format.pp_print_string ppf (A.Dtype.name dt))
    [
      I (Nx.int64, Int64.compare);
      I (Nx.uint64, Int64.unsigned_compare);
      I (Nx.int32, Int32.compare);
      I (Nx.uint32, Int32.unsigned_compare);
      I (Nx.int16, Int.compare);
      I (Nx.uint16, Int.compare);
      I (Nx.int8, Int.compare);
      I (Nx.uint8, Int.compare);
      I (Nx.int4, Int.compare);
      I (Nx.uint4, Int.compare);
    ]

(* A range [low, high) of int64: widths of 1, 2^k and 2^k + 1, the whole of
   int64, its other extremes, and any. A width of 1 and one of 2^k come 2 times
   in 9 each, so that 100 cases cover each but with probability below 10^-10. *)
let ranges64 =
  let open Gen in
  let pp ppf (l, h) = Format.fprintf ppf "[%Ld, %Ld)" l h in
  let from_low width =
    let+ low = int64 in
    let high = Int64.add low width in
    if Int64.compare high low > 0 then (low, high)
    else (Int64.sub Int64.max_int width, Int64.max_int)
  in
  frequency
    [
      (4, from_low 1L);
      ( 4,
        let* k = int_range 1 62 in
        from_low (Int64.shift_left 1L k) );
      ( 2,
        let* k = int_range 1 62 in
        from_low (Int64.succ (Int64.shift_left 1L k)) );
      (4, constant (Int64.min_int, Int64.max_int));
      ( 2,
        of_list
          [
            (Int64.min_int, Int64.succ Int64.min_int);
            (Int64.pred Int64.max_int, Int64.max_int);
            (Int64.min_int, 0L);
            (-1L, Int64.max_int);
            (0L, Int64.shift_left 1L 62);
          ] );
      ( 2,
        let+ a = int64 and+ b = int64 in
        if a = b then (Int64.pred a, a) else (min a b, max a b) );
    ]
  |> such_that (fun (l, h) -> Int64.compare l h < 0)
  |> with_pp pp

let probabilities =
  let open Gen in
  one_of
    [
      of_list [ 0.; 1.; 0.5 ];
      float_range 0. 1.;
      map (fun e -> Float.ldexp 1. e) (int_range (-60) (-1));
    ]

(* Dirichlet rows

   A case draws rows of 1, 2, a drawn length in [3, 40] and one past nx.cuda's
   and nx.amd's tile of 1024 terms, four rows of each: tiny concentrations,
   log-uniform from the dtype's least positive value to 0.05, whose gamma draws
   fall so far below their row's largest that quotients underflow to zero;
   ordinary ones in [0.05, 5]; a dominant one, the row's first, beside
   concentrations 2^-63 of it, or 2^-17 at float16, whose range holds no more;
   and equal ones, log-uniform in [1, 2^20], or [1, 2^3] at float16, whose terms
   lie near each other. *)
let longest = 1500

(* The uniform draws a case's rows come from, from a seed so that a failing case
   shrinks to few values. *)
let dirichlet_case k dt m l seed =
  let st = Random.State.make [| seed |] in
  let us = Array.init ((4 * longest) + 1) (fun _ -> Random.State.float st 1.) in
  (k, dt, [ 1; 2; m; l ], us)

let dirichlet_cases_of dts =
  Gen.(
    let+ k = keys
    and+ dt = of_list ~pp:pp_dtype dts
    and+ m = int_range 3 40
    and+ l = int_range 1025 longest
    and+ seed = int in
    dirichlet_case k dt m l seed)

let dirichlet_cases =
  dirichlet_cases_of [ F Nx.float16; F Nx.bfloat16; F Nx.float32; F Nx.float64 ]

(* The four rows of [len] at [dt], from the uniform draws [us]. *)
let dirichlet_rows (type s) (dt : (float, s) A.Dtype.t) len us =
  let f = A.Dtype.float_format dt in
  let top, rest, most =
    if f.max_finite > 0x1p80 then (0x1p80, 0x1p17, 20.) else (0x1p15, 0x1p-2, 3.)
  in
  let tiny = log (f.min_normal *. f.epsilon) in
  let equal = Float.pow 2. (us.(4 * longest) *. most) in
  let conc i =
    let u = us.(i) in
    match i / len with
    | 0 -> exp (tiny +. (u *. (log 0.05 -. tiny)))
    | 1 -> 0.05 +. (4.95 *. u)
    | 2 -> if i mod len = 0 then top else rest *. (0.5 +. u)
    | _ -> equal
  in
  host_of dt [| 4; len |] (Array.init (4 * len) conc)

(* [Σ xs - 1] by Neumaier's sum, which keeps each addition's error: within [2u]
   of it plus [n u²] of [Σ |x|], far below the bounds it is held to. *)
let sum_less_one xs =
  let hi = ref (-1.) and lo = ref 0. in
  Array.iter
    (fun x ->
      let t = !hi +. x in
      let e =
        if Float.abs !hi >= Float.abs x then !hi -. t +. x else x -. t +. !hi
      in
      hi := t;
      lo := !lo +. e)
    xs;
  !hi +. !lo

let float_bits xs = Array.map Int64.bits_of_float xs

(* Placed draws *)

(* A sampler without a parameter as its host form and its [_at] form, each
   drawing a shape read as floats; the [_at] form also says whether its draw
   lies at its placement. *)
type placed_sampler = {
  host : ?key:Nx.host Rng.key -> int array -> float array;
  at :
    'd. 'd Nx.Placement.t -> ?key:'d Rng.key -> int array -> bool * float array;
}

let placed_samplers =
  let of_ints xs = Array.map Int32.to_float xs in
  let of_int64s xs = Array.map Int64.to_float xs in
  let lies p x f = (Nx.Placement.equal p (Nx.placement x), f (read x)) in
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    [
      ( "bits",
        {
          host = (fun ?key s -> of_ints (read (Rng.bits ?key s)));
          at = (fun p ?key s -> lies p (Rng.bits_at p ?key s) of_ints);
        } );
      ( "uniform",
        {
          host = (fun ?key s -> read (Rng.uniform ?key Nx.float16 s));
          at =
            (fun p ?key s -> lies p (Rng.uniform_at p ?key Nx.float16 s) Fun.id);
        } );
      ( "normal",
        {
          host = (fun ?key s -> read (Rng.normal ?key Nx.float32 s));
          at =
            (fun p ?key s -> lies p (Rng.normal_at p ?key Nx.float32 s) Fun.id);
        } );
      ( "exponential",
        {
          host = (fun ?key s -> read (Rng.exponential ?key Nx.float64 s));
          at =
            (fun p ?key s ->
              lies p (Rng.exponential_at p ?key Nx.float64 s) Fun.id);
        } );
      ( "gumbel",
        {
          host = (fun ?key s -> read (Rng.gumbel ?key Nx.float32 s));
          at =
            (fun p ?key s -> lies p (Rng.gumbel_at p ?key Nx.float32 s) Fun.id);
        } );
      ( "permutation",
        {
          host =
            (fun ?key s -> of_int64s (read (Rng.permutation ?key (numel s))));
          at =
            (fun p ?key s ->
              lies p (Rng.permutation_at p ?key (numel s)) of_int64s);
        } );
    ]

(* Placements over [S2], each with an axis-0 cut or none. *)
let placements =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    [
      ("on", S2.on);
      ("split ~axis:0", S2.split ~axis:0);
      ("device 1", Nx.Placement.device S2.v (m 1));
    ]

(* Shapes of rank 1 to 3, which an axis-0 cut fits, empty ones included. *)
let cuttable =
  Gen.array ~size:(Gen.int_range 1 3) (Gen.int_range 0 5)
  |> Gen.with_pp pp_shape

(* The operations a rule receives while [f] runs under an extent, each as its
   name, its count of operands and whether it lies at [p]. *)
let received p f =
  let seen = ref [] in
  let observe (type r) _ ~by (op : r Nx.Prim.t) : r =
    let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
    let at =
      match op with
      | Nx.Prim.Map { at = Some q; _ } -> Nx.Placement.equal q p
      | _ -> false
    in
    seen := (Nx.Prim.name op, List.length xs, at) :: !seen;
    Nx.Prim.eval ~by op
  in
  let x = Nx.Prim.interpret ~name:"test.ops" Extent observe (fun _ -> f ()) in
  (x, List.rev !seen)

(* A set no kernel library computes on, as a GPU set is outside a compiler: a
   software device and a device that does not run on the host. *)
let off = Nx_array_support.off_host ()

module Bare = (val Nx.devices [ m 2; off ])

let bare_placements =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    [
      ("on", Bare.on);
      ("split ~axis:0", Bare.split ~axis:0);
      ("software device", Nx.Placement.device Bare.v (m 2));
      ("off the host", Nx.Placement.device Bare.v off);
    ]

(* [f ()] under an interpretation of [reach] whose rule computes what it
   receives now, as a staged program evaluated at once does. *)
let under reach f =
  let rule (type r) _ ~by (op : r Nx.Prim.t) : r = Nx.Prim.eval ~by op in
  Nx.Prim.interpret ~name:"test.now" reach rule (fun _ -> f ())

(* A key's placement *)

(* The placements of [placements] that keep a single key's words whole. *)
let whole =
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    [ ("on", S2.on); ("device 1", Nx.Placement.device S2.v (m 1)) ]

(* A key or a batch of [batches], and a placement over [S2] that keeps its words
   whole: a batch's may cut axis 0. *)
let placed_keys =
  (let open Gen in
   let* k = batches in
   let single = Nx.ndim (Rng.to_tensor k) = 1 in
   let+ name, p = if single then whole else placements in
   (k, name, p))
  |> Gen.with_pp (fun ppf (k, name, _) ->
      Format.fprintf ppf "%a at %s" pp_shape (Nx.shape (Rng.to_tensor k)) name)

let law_placed (k, name, p) =
  let r = Nx.ndim (Rng.to_tensor k) in
  cover "one key" (r = 1);
  cover "a cut batch" (name = "split ~axis:0");
  cover "a batch on one device" (r > 1 && name = "device 1");
  equal (placement ()) p (Rng.placement (Rng.place p k))

(* A single key's placement cuts no axis, so a constant of the draw's trailing
   axes made there adds to the key's draw as on the host. *)
let law_single (seed, (_, p), shape) =
  cover "a 0-d constant" (Array.length shape = 1);
  let k = Rng.place p (Rng.key seed) in
  let at = Rng.placement k in
  let tail = Array.sub shape 1 (Array.length shape - 1) in
  let draw = Rng.normal_at at ~key:k Nx.float32 shape in
  let host = Rng.normal ~key:(Rng.key seed) Nx.float32 shape in
  equal ~msg:"cuts no axis" (placement ()) (Nx.Placement.uncut at) at;
  equal ~msg:"a constant added" (array float_exact)
    (read (Nx.add host (Nx.full Nx.float32 tail 0.5)))
    (read (Nx.add draw (Nx.full_at at Nx.float32 tail 0.5)))

(* A batch of [n] keys cut along axis 0 draws at its placement, each device from
   its own keys, and a constant of a key's draw shape made at the uncut
   placement adds to the draws as on the host. *)
let law_cut_batch (seed, n, w) =
  cover "a device holds no key" (n < 2);
  let batch = Rng.split_batch ~n (Rng.key seed) in
  let cut = S2.split ~axis:0 in
  let k = Rng.place cut batch in
  let at = Rng.placement k in
  let draw = Rng.normal_at at ~key:k Nx.float32 [| w |] in
  let host = Rng.normal ~key:batch Nx.float32 [| w |] in
  let beside =
    Nx.full_at Nx.Placement.(closed (uncut at)) Nx.float32 [| w |] 0.5
  in
  equal ~msg:"the draws' placement" (placement ()) cut (Nx.placement draw);
  equal ~msg:"a constant added" (array float_exact)
    (read (Nx.add host (Nx.full Nx.float32 [| w |] 0.5)))
    (read (Nx.add draw beside))

let full dt v = host_of dt [| n |] (Array.make n v)

(* The modified Bessel function of the first kind [I_k(x)], by its series. *)
let bessel k x =
  let rec go m term acc =
    if m > 200 then acc
    else
      let acc = acc +. term in
      let m' = m + 1 in
      go m' (term *. (x /. 2.) *. (x /. 2.) /. Float.of_int (m' * (m' + k))) acc
  in
  let rec fact i = if i <= 1 then 1. else Float.of_int i *. fact (i - 1) in
  go 0 (((x /. 2.) ** Float.of_int k) /. fact k) 0.

(* [log Γ(x)] for [x > 0], by Lanczos' approximation of [g = 7] and nine terms,
   of relative error below 10^-15, and below 1/2 by the reflection [Γ(x) Γ(1 -
   x) = π / sin (π x)]. *)
let rec log_gamma x =
  if x < 0.5 then log (Float.pi /. sin (Float.pi *. x)) -. log_gamma (1. -. x)
  else
    let c =
      [|
        0.99999999999980993;
        676.5203681218851;
        -1259.1392167224028;
        771.32342877765313;
        -176.61502916214059;
        12.507343278686905;
        -0.13857109526572012;
        9.9843695780195716e-6;
        1.5056327351493116e-7;
      |]
    in
    let x = x -. 1. in
    let t = x +. 7.5 in
    let sum = ref c.(0) in
    for i = 1 to 8 do
      sum := !sum +. (c.(i) /. (x +. Float.of_int i))
    done;
    (0.5 *. log (2. *. Float.pi)) +. ((x +. 0.5) *. log t) -. t +. log !sum

(* The regularized lower incomplete gamma [P(a, x)], the CDF of a gamma of
   concentration [a] at [x > 0] given with its logarithm [lx], so that [x] may
   lie below the least float: below [a + 1] by its series [x^a e^-x / Γ(a + 1) Σ
   x^k / ((a + 1) … (a + k))], above as [1 - Q(a, x)], [Q]'s continued fraction
   evaluated by Lentz's method, each to the float64's epsilon. *)
let gamma_p a x lx =
  let eps = epsilon_float in
  if x < a +. 1. then begin
    let term = ref 1. and sum = ref 1. and k = ref 1. in
    while Float.abs !term > Float.abs !sum *. eps do
      term := !term *. x /. (a +. !k);
      sum := !sum +. !term;
      k := !k +. 1.
    done;
    !sum *. exp ((a *. lx) -. x -. log_gamma (a +. 1.))
  end
  else begin
    let tiny = 1e-300 in
    let b = ref (x +. 1. -. a) in
    let c = ref (1. /. tiny) and d = ref (1. /. !b) in
    let h = ref !d and i = ref 1. and fin = ref false in
    while not !fin do
      let an = -. !i *. (!i -. a) in
      b := !b +. 2.;
      d := (an *. !d) +. !b;
      if Float.abs !d < tiny then d := tiny;
      c := !b +. (an /. !c);
      if Float.abs !c < tiny then c := tiny;
      d := 1. /. !d;
      let del = !d *. !c in
      h := !h *. del;
      i := !i +. 1.;
      fin := Float.abs (del -. 1.) <= eps
    done;
    1. -. exp (log !h -. x +. (a *. lx) -. log_gamma a)
  end

(* Gamma draws rounded to floats of [bits] bits, 32 or 64, follow the gamma's
   CDF rounded too: a draw [x] holds the mass between the midpoints to its
   neighbours, from 0 for the least. A float64 draw's cell is taken as the draw
   itself, but 0's, which ends at half the least float64, [2^-1075]. [gamma_ends
   ~bits a] is the CDF of concentration [a] at a cell's ends, below and through,
   read in increasing order. The check has power at every concentration: at [a =
   0.01] a draw of [a = 0.012] moves the CDF by about 0.07 near 0, three times
   DKW's bound.

   The ends increase, so above a concentration of 100, where the series and the
   continued fraction take [O(√a)] terms each, the CDF at each end is the last
   one's plus Simpson's rule for the density over the step between them: draws
   lie about [√a / 2000] apart, and the density varies on the scale of its
   standard deviation [√a]. *)
let gamma_ends ~bits a =
  let next x d = Int32.float_of_bits (Int32.add (Int32.bits_of_float x) d) in
  let lg = log_gamma a in
  let density t = exp (((a -. 1.) *. log t) -. t -. lg) in
  (* The CDF at an end [x] given with its logarithm, after the last end [prev]
     where it was [cdf]. *)
  let prev = ref 0. and cdf = ref 0. in
  let at x lx =
    (if x = 0. && lx = neg_infinity then cdf := 0.
     else if a <= 100. || !prev = 0. then cdf := gamma_p a x lx
     else
       let h = x -. !prev in
       cdf :=
         !cdf
         +. h /. 6.
            *. (density !prev
               +. (4. *. density (!prev +. (h /. 2.)))
               +. density x));
    prev := x;
    !cdf
  in
  let p x = if x = 0. then at 0. neg_infinity else at x (log x) in
  let below x =
    if bits = 32 && x > 0. then p ((next x (-1l) +. x) /. 2.) else p x
  in
  let through x =
    if bits = 32 then p ((x +. next x 1l) /. 2.)
    else if x = 0. then at 0. (log (Float.ldexp 1. (-1074)) -. log 2.)
    else p x
  in
  (below, through)

(* A gamma of concentration [a] has Laplace transform [E e^(-sx) = (1 + s)^-a].
   Each [e^(-sx)] lies in [0, 1], of variance [(1 + 2s)^-a - (1 + s)^-2a], so
   Bernstein's bound holds their mean: a check of the whole distribution that no
   few large draws upset, at [s = 1 / (1 + a)] and [4 / (1 + a)], where the
   transform is between [e^-4] and 1. The variance takes [10^-15] for its own
   rounding. *)
let gamma_laplace ~msg a xs =
  List.iter
    (fun s ->
      let want = (1. +. s) ** -.a in
      let var =
        ((1. +. (2. *. s)) ** -.a) -. ((1. +. s) ** (-2. *. a)) +. 1e-15
      in
      bernstein ~msg ~slack:fallbacks ~var ~range:1. want
        (Array.map (fun x -> exp (-.s *. x)) xs))
    [ 1. /. (1. +. a); 4. /. (1. +. a) ]

(* A draw of two parameters, beta's or binomial's, has more operands than an
   nx.cpu map holds and runs node by node, at 20 to 60 times the cost of a draw
   of one: its laws run on [few] cases. *)
let few = 25

(* The truncated normal *)

(* [erfc (x / sqrt 2)] to the relative precision of [Float.erfc]: [x / sqrt 2]
   is held as [th + tl], and [erfc (th + tl)] taken to first order in [tl],
   since rounding [x / sqrt 2] alone moves the mass by [x^2] units of its last
   place. *)
let inv_sqrt2 = 0x1.6a09e667f3bcdp-1
let inv_sqrt2_lo = -4.833646656726457e-17

let erfc_over_sqrt2 x =
  let th = x *. inv_sqrt2 in
  let tl = Float.fma x inv_sqrt2 (-.th) +. (x *. inv_sqrt2_lo) in
  let e = Float.erfc th in
  if e = 0. || not (Float.is_finite x) then e
  else e -. (2. /. Float.sqrt Float.pi *. Float.exp (-.th *. th) *. tl)

(* The standard normal's masses below and above [x], each to its relative
   precision. *)
let below x = 0.5 *. erfc_over_sqrt2 (-.x)
let above x = 0.5 *. erfc_over_sqrt2 x

(* The inverse of Mills' ratio, [pdf x / Q x] for [x >= 5], from Laplace's
   continued fraction [x + 1 / (x + 2 / (x + 3 / ...))], which has converged to
   the float64 roundoff by 30 terms there. *)
let inverse_mills x =
  let t = ref x in
  for k = 30 downto 1 do
    t := x +. (Float.of_int k /. !t)
  done;
  !t

(* [Q x / Q a] for [5 <= a <= x], which keeps its digits where [Q] underflows
   and where [x + a] would overflow. *)
let tail_ratio a x =
  if x = Float.infinity then 0.
  else
    Float.exp (-.(x -. a) *. ((0.5 *. x) +. (0.5 *. a)))
    *. inverse_mills a /. inverse_mills x

(* The CDF of the standard normal conditioned on [[a, b]], [a <= b], from the
   masses on the side of 0 that keeps their digits. From 5 standard deviations
   out, where the masses reach the subnormals, it is formed from their ratios,
   the left tail as the mirror of the right. *)
let truncated a b =
  let right = a >= 0. in
  let z = if right then above a -. above b else below b -. below a in
  let inside x =
    if a >= 5. then (1. -. tail_ratio a x) /. (1. -. tail_ratio a b)
    else if b <= -5. then
      (tail_ratio (-.b) (-.x) -. tail_ratio (-.b) (-.a))
      /. (1. -. tail_ratio (-.b) (-.a))
    else if right then (above a -. above x) /. z
    else (below x -. below a) /. z
  in
  fun x -> if x <= a then 0. else if x >= b then 1. else inside x

let pp_bounds ppf (a, b) = Format.fprintf ppf "[%g, %g]" a b

let intervals =
  [
    (Float.neg_infinity, Float.infinity);
    (0., Float.infinity);
    (-1., 2.);
    (3., -1.);
    (-0.5, 0.5);
    (2., 3.);
    (5., Float.infinity);
    (Float.neg_infinity, -6.);
    (15., 16.);
    (-40., -38.);
  ]

(* [xs] as rows of [k]. *)
let rows_of k xs =
  Array.init (Array.length xs / k) (fun i -> Array.sub xs (i * k) k)

(* Tails

   Intervals from 5 standard deviations out to the dtype's largest float, on
   either side, their bounds in either order, the far one unbounded, up to 3
   wide, or 128 to 512 units in the last place of the near one, where the law
   spans more than an ulp: each draw lies in its interval and inverts its own
   uniform, within the bound nx.mli states, against the exact solution found in
   float64 and rounded to the dtype. Past the square root of the largest float
   [x^2] overflows while the tail's log mass is still finite, up to the square
   root of twice it: that band and the last decade are drawn on their own. A
   bound is a scalar in half the cases, since a bound's masses are computed at
   its own shape. *)

(* The [x] in [[a, b]] with [Q x / Q a = r], [r] at least [2^-53], by bisection
   to adjacent floats. The mass beyond [a + 40 / a] is below [2^-53] of [Q
   a]. *)
let tail_quantile a b r =
  let lo = ref a and hi = ref (Float.min b (a +. (40. /. a))) in
  let fin = ref false in
  while not !fin do
    let m = !lo +. ((!hi -. !lo) *. 0.5) in
    if m <= !lo || m >= !hi then fin := true
    else if tail_ratio a m > r then lo := m
    else hi := m
  done;
  !lo

type tail = {
  dtype : float_dtype;
  near : float;
  far : float;
  left : bool;
  swapped : bool;
  scalar : bool;
}

let pp_tail ppf t =
  Format.fprintf ppf "%a, %s side, %h to %h%s%s" pp_dtype t.dtype
    (if t.left then "left" else "right")
    t.near t.far
    (if t.swapped then ", swapped" else "")
    (if t.scalar then ", scalar upper" else "")

let log_uniform lo hi =
  Gen.map
    (fun e -> 10. ** e)
    (Gen.float_range (Float.log10 lo) (Float.log10 hi))

(* The unit in the last place of [x] at a precision of [eps], [x]'s spacing at
   1. *)
let ulp_at eps x = Float.ldexp eps (snd (Float.frexp x) - 1)

(* The position of [x] among the values of [f], float32's or float64's, in
   order, [+0.] at 0 and [-0.] at -1. *)
let rank (f : A.Dtype.float_format) x =
  let f32 = f.fraction_bits = 23 in
  let b =
    if f32 then
      Int64.logand (Int64.of_int32 (Int32.bits_of_float x)) 0xffff_ffffL
    else Int64.bits_of_float x
  in
  let sign = Int64.shift_left 1L (if f32 then 31 else 63) in
  if Int64.logand b sign = 0L then b
  else Int64.(sub (neg (logand b (sub sign 1L))) 1L)

(* The value of [f] at position [k], [rank]'s inverse. *)
let of_rank (f : A.Dtype.float_format) k =
  let f32 = f.fraction_bits = 23 in
  let sign = Int64.shift_left 1L (if f32 then 31 else 63) in
  let b =
    if Int64.compare k 0L >= 0 then k else Int64.(logor (neg (succ k)) sign)
  in
  if f32 then Int32.float_of_bits (Int64.to_int32 b) else Int64.float_of_bits b

(* The ulps by which [x] lies past [w] of [r], both values of [f]: the floats
   [x] steps through toward [r] until within [w] of it, so that a bound of [w]
   plus [k] ulps holds where this is at most [k]. Past 64 it is the whole
   distance in floats. *)
let ulps_past f ~w r x =
  let rx = rank f x in
  let d = Int64.sub (rank f r) rx in
  let dir = if Int64.compare d 0L > 0 then 1L else -1L in
  let rec go n =
    let y = of_rank f Int64.(add rx (mul dir (of_int n))) in
    if Float.abs (y -. r) <= w then n
    else if n = 64 then Int64.to_int (Int64.abs d)
    else go (n + 1)
  in
  go 0

(* The ulps within which nx.mli holds a [truncated_normal] draw of a value
   within [6ε] of the exact solution rounded to the dtype: 2 at float32, 3 at
   float64. *)
let draw_ulps (f : A.Dtype.float_format) = if f.fraction_bits = 23 then 2 else 3

let tails_gen =
  let open Gen in
  with_pp pp_tail
  @@ let* (F dt as dtype) = wide in
     let f = A.Dtype.float_format dt in
     let top = f.max_finite in
     (* The band where [x^2] overflows comes one time in four, so that 100 cases
        cover it but with probability below 10^-11. *)
     let* near =
       frequency
         [
           (3, log_uniform 5. 1e3);
           (2, log_uniform 1e3 (top /. 10.));
           (2, log_uniform (Float.sqrt top) (Float.sqrt 2. *. Float.sqrt top));
           (1, log_uniform (top /. 10.) top);
         ]
     in
     let near = A.Dtype.of_float dt (Float.min near top) in
     let ulp = ulp_at f.epsilon near in
     let* far =
       frequency
         [
           (1, constant Float.infinity);
           (2, map (fun w -> near +. w) (log_uniform 1e-3 3.));
           ( 2,
             map (fun k -> near +. (Float.of_int k *. ulp)) (int_range 128 512)
           );
         ]
     in
     let+ left = bool and+ swapped = bool and+ scalar = bool in
     { dtype; near; far = A.Dtype.of_float dt far; left; swapped; scalar }

let tails =
  prop
    "truncated_normal 5 standard deviations out to the largest float lands in \
     its interval and inverts its uniform"
    (Gen.pair keys tails_gen)
    (fun (k, ({ dtype = F dt; near; far; left; swapped; scalar } as t)) ->
      let f = A.Dtype.float_format dt in
      let top = f.max_finite in
      cover "float32 past 1e3 standard deviations"
        (f.epsilon > 1e-10 && near > 1e3);
      cover "float64 past 38 standard deviations"
        (f.epsilon < 1e-10 && near > 38.);
      cover "a near bound where x^2 overflows"
        (near > Float.sqrt top && near < Float.sqrt 2. *. Float.sqrt top);
      cover "an unbounded side" (far = Float.infinity);
      cover "a width of 128 to 512 units in the last place"
        (far > near && far -. near <= 512. *. ulp_at f.epsilon near);
      cover "the left side" left;
      cover "swapped bounds" swapped;
      cover "a scalar bound" scalar;
      let draws = 256 in
      let sign = if left then -1. else 1. in
      let l, h = if swapped then (far, near) else (near, far) in
      let lower = host_of dt [| draws |] (Array.make draws (sign *. l)) in
      let upper =
        if scalar then host_of dt [||] [| sign *. h |]
        else host_of dt [| draws |] (Array.make draws (sign *. h))
      in
      let xs = read (Rng.truncated_normal ~key:k lower upper) in
      let us = read (Rng.uniform ~key:k dt [| draws |]) in
      let rl = tail_ratio near l and rh = tail_ratio near h in
      let worst = ref 0 in
      Array.iteri
        (fun i x ->
          let x = sign *. x in
          if not (x >= near && x <= far) then
            failf "draw %d, %h, outside %a" i (sign *. x) pp_tail t;
          let u = Float.max (0.5 *. f.epsilon) us.(i) in
          let want = tail_quantile near far (((1. -. u) *. rl) +. (u *. rh)) in
          let r = A.Dtype.of_float dt want in
          worst := Int.max !worst (ulps_past f ~w:(6. *. f.epsilon) r x))
        xs;
      at_most int ~than:(draw_ulps f) !worst)

(* A parameter's shape, whether it is also checked split over [S2] along its
   first axis, doubled to divide evenly, and two flat positions in it, which may
   coincide. *)
let bad_params =
  Gen.triple
    (Gen.array ~size:(Gen.int_range 0 4) (Gen.int_range 1 4))
    Gen.bool (Gen.pair Gen.nat Gen.nat)
  |> Gen.map (fun (s, split, (i, j)) ->
      let split = split && Array.length s > 0 in
      let s =
        if split then Array.mapi (fun a e -> if a = 0 then 2 * e else e) s
        else s
      in
      let n = numel s in
      (s, split, (i mod n, j mod n)))

let split x = Nx.place (S2.split ~axis:0) x

(* The message naming position [i] of shape [s] for [name]'s value [v]. *)
let refusal by name s i v text =
  Format.asprintf "%s: %s at %a is %s, not in %s" by name pp_shape (index s i) v
    text

(* The scope *)

(* An interpretation that traces every operation it reaches. *)
type ('v, 's, 'd) Nx.Prim.payload += Traced : ('v, 's, 'd) Nx.Prim.payload

let tracing i ~by op =
  Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Traced) op

(* [f i] under [i], an interpretation of the values it owns that computes each
   operation it receives on their values, and the count it received. A key it
   owns ({!traced_key}) is traced, and the operations on it give values. *)
type ('v, 's, 'd) Nx.Prim.payload +=
  | Value : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.Prim.payload

let evaluating f =
  let received = ref 0 in
  let rule i ~by op =
    incr received;
    let value x =
      match Nx.Prim.payload i x with Some (Value v) -> v | _ -> x
    in
    Nx.Prim.eval ~by (Nx.Prim.map value op)
  in
  let x = Nx.Prim.interpret ~name:"test.eval" Values rule f in
  (x, !received)

let traced_key i k =
  let t = Rng.to_tensor k in
  Rng.of_tensor (Nx.Prim.traced i (Nx.Prim.form t) (Value t))

(* A sampler that draws at [p], from [~key] or keyless: one without a parameter
   by its [_at] form, one with parameters from parameters made at [p]. Its draws
   are read on the host as floats. *)
type scoped_sampler = {
  draw : 'd. 'd Nx.Placement.t -> ?key:'d Rng.key -> int array -> float array;
}

let scoped_samplers =
  let of_ints xs = Array.map Int32.to_float xs in
  let of_int64s xs = Array.map Int64.to_float xs in
  let of_bools xs = Array.map Bool.to_float xs in
  Gen.of_list
    ~pp:(fun ppf (name, _) -> Format.pp_print_string ppf name)
    [
      ( "bits",
        { draw = (fun p ?key s -> of_ints (read (Rng.bits_at p ?key s))) } );
      ( "normal",
        { draw = (fun p ?key s -> read (Rng.normal_at p ?key Nx.float32 s)) } );
      ( "randint",
        {
          draw =
            (fun p ?key s ->
              of_ints (read (Rng.randint ?key (Nx.full_at p Nx.int32 s 9l))));
        } );
      ( "permute",
        {
          draw =
            (fun p ?key s ->
              let i = Nx.full_at p Nx.int64 s 3L in
              of_int64s (read (Rng.permute ?key ~n:7 i)));
        } );
      ( "permutation",
        {
          draw =
            (fun p ?key s ->
              of_int64s (read (Rng.permutation_at p ?key (numel s))));
        } );
      ( "bernoulli",
        {
          draw =
            (fun p ?key s ->
              of_bools
                (read (Rng.bernoulli ?key (Nx.full_at p Nx.float32 s 0.3))));
        } );
      ( "gamma",
        {
          draw =
            (fun p ?key s ->
              read (Rng.gamma ?key (Nx.full_at p Nx.float64 s 0.7)));
        } );
      ( "categorical",
        {
          draw =
            (fun p ?key s ->
              let logits =
                Nx.full_at p Nx.float32 (Array.append s [| 4 |]) 0.
              in
              of_int64s (read (Rng.categorical ?key logits)));
        } );
    ]

(* Where a scope's root lies: a host key, one traced by {!evaluating}, or a key
   on [S2]. *)
type root = Host_root | Traced_root | Device_root

let roots =
  Gen.of_list
    ~pp:(fun ppf r ->
      Format.pp_print_string ppf
        (match r with
        | Host_root -> "host"
        | Traced_root -> "traced"
        | Device_root -> "device"))
    [ Host_root; Traced_root; Device_root ]

let scope_shapes =
  Gen.of_list ~pp:pp_shape [ [||]; [| 3 |]; [| 0 |]; [| 2; 0 |]; [| 2; 3 |] ]

(* The draws [ss] of shape [s] at [p], keyless in a scope at [k], traced by
   {!evaluating} where [traced], against each draw from [fold_in k n]. *)
let scoped_as_folded (type d) (p : d Nx.Placement.t) (k : d Rng.key) ~traced ss
    s =
  let want =
    List.mapi (fun n (_, sm) -> sm.draw p ~key:(Rng.fold_in k n) s) ss
  in
  let got, received =
    evaluating (fun i ->
        let root = if traced then traced_key i k else k in
        Rng.with_key root (fun () -> List.map (fun (_, sm) -> sm.draw p s) ss))
  in
  equal (list (array float_exact)) want got;
  if traced then
    equal ~msg:"the scope's keys reached the interpretation" bool (ss <> [])
      (received > 0)

let scope_draws = Gen.list ~size:(Gen.int_range 0 3) scoped_samplers
let draw_count = Gen.int_range 0 2

(* Keys on a set without kernels *)

(* Each derivation, by its name, as the keys it gives of a key on [Bare]. *)
let derivations : (string * (Bare.d Rng.key -> Bare.d Rng.key list)) list =
  [
    ("Nx.Rng.split", fun k -> Array.to_list (Rng.split k));
    ("Nx.Rng.split_batch", fun k -> [ Rng.split_batch ~n:3 k ]);
    ("Nx.Rng.fold_in", fun k -> [ Rng.fold_in k 5 ]);
    ( "Nx.Rng.fold_in_tensor",
      fun k ->
        let p = Nx.placement (Rng.to_tensor k) in
        [ Rng.fold_in_tensor k (Nx.scalar_at p Nx.int64 5L) ] );
  ]

(* A key's placements on [Bare]: copies on both its devices, and the one off the
   host alone. *)
let bare_key_placements =
  [ ("on", Bare.on); ("off the host", Nx.Placement.device Bare.v off) ]

let bare_rows =
  List.concat_map
    (fun d -> List.map (fun p -> (d, p)) bare_key_placements)
    derivations

let bare_id ((by, _), (at, _)) = by ^ " at " ^ at

(* Names *)

(* The [by]s a rule receives while [f] runs under it, each once, sorted. *)
let observed_names f =
  let names = ref [] in
  let observe _ ~by op =
    if not (List.mem by !names) then names := by :: !names;
    Nx.Prim.eval ~by op
  in
  Nx.Prim.interpret ~name:"test.names" Extent observe (fun _ -> ignore (f ()));
  List.sort String.compare !names

(* The last value {!kill} killed, as messages name it: [float64 [2]]. *)
let killed = ref ""

(* [x] dead: donated. *)
let kill x =
  let s = List.map string_of_int (Array.to_list (Nx.shape x)) in
  killed :=
    Printf.sprintf "%s [%s]" (A.Dtype.name (Nx.dtype x)) (String.concat "; " s);
  ignore (Nx.copy (Nx.donate x));
  x

(* Each sampler as [name, (operands, make)]: [make ~dead] makes its operands,
   the first dead when [dead], and gives the draw from a key, or keyless at
   [None]. *)
let calls =
  let f64 = Nx.float64 in
  let arg ~dead x = if dead then kill x else x in
  let floats ~dead xs = arg ~dead (host_of f64 [| Array.length xs |] xs) in
  let pos ~dead = floats ~dead [| 0.5; 2. |] in
  let unit ~dead = floats ~dead [| 0.25; 0.75 |] in
  let none f = (0, fun ~dead:_ -> f) in
  [
    ("bits", none (fun key -> ignore (Rng.bits ?key [| 3 |])));
    ("uniform", none (fun key -> ignore (Rng.uniform ?key f64 [| 3 |])));
    ("normal", none (fun key -> ignore (Rng.normal ?key f64 [| 3 |])));
    ("exponential", none (fun key -> ignore (Rng.exponential ?key f64 [| 3 |])));
    ("gumbel", none (fun key -> ignore (Rng.gumbel ?key f64 [| 3 |])));
    ( "randint",
      ( 2,
        fun ~dead ->
          let low = arg ~dead (host_of Nx.int64 [| 2 |] [| 0L; 1L |]) in
          let high = host_of Nx.int64 [| 2 |] [| 5L; 6L |] in
          fun key -> ignore (Rng.randint ?key ~low high) ) );
    ( "permute",
      ( 1,
        fun ~dead ->
          let i = arg ~dead (host_of Nx.int64 [| 2 |] [| 0L; 3L |]) in
          fun key -> ignore (Rng.permute ?key ~n:4 i) ) );
    ("permutation", none (fun key -> ignore (Rng.permutation ?key 4)));
    ( "bernoulli",
      ( 1,
        fun ~dead ->
          let p = unit ~dead in
          fun key -> ignore (Rng.bernoulli ?key p) ) );
    ( "gamma",
      ( 1,
        fun ~dead ->
          let a = pos ~dead in
          fun key -> ignore (Rng.gamma ?key a) ) );
    ( "beta",
      ( 2,
        fun ~dead ->
          let a = pos ~dead and b = pos ~dead:false in
          fun key -> ignore (Rng.beta ?key a b) ) );
    ( "von_mises",
      ( 1,
        fun ~dead ->
          let k = pos ~dead in
          fun key -> ignore (Rng.von_mises ?key k) ) );
    ( "poisson",
      ( 1,
        fun ~dead ->
          let rate = pos ~dead in
          fun key -> ignore (Rng.poisson ?key rate) ) );
    ( "binomial",
      ( 2,
        fun ~dead ->
          let n = arg ~dead (host_of Nx.int32 [| 2 |] [| 3l; 5l |]) in
          let p = unit ~dead:false in
          fun key -> ignore (Rng.binomial ?key n p) ) );
    ( "truncated_normal",
      ( 2,
        fun ~dead ->
          let lower = floats ~dead [| -1.; 0. |] in
          let upper = floats ~dead:false [| 1.; 2. |] in
          fun key -> ignore (Rng.truncated_normal ?key lower upper) ) );
    ( "dirichlet",
      ( 1,
        fun ~dead ->
          let a = pos ~dead in
          fun key -> ignore (Rng.dirichlet ?key a) ) );
    ( "categorical",
      ( 1,
        fun ~dead ->
          let logits = pos ~dead in
          fun key -> ignore (Rng.categorical ?key logits) ) );
  ]

(* Keyless, unscoped and in a scope, and with a key: each as [name, under]. A
   scope's key is read on the host, which no rule receives. *)
let keyings =
  let k = Rng.key 301 in
  let placed = Rng.place Nx.Host.on k in
  [
    ("unscoped", fun draw -> draw None);
    ("scoped", fun draw -> Rng.with_key k (fun () -> draw None));
    ("keyed", fun draw -> draw (Some placed));
  ]

(* [f by keying operands make under] for each sampler [by] and keying. *)
let each_sampler f =
  List.iter
    (fun (name, (operands, make)) ->
      List.iter
        (fun (keying, under) -> f ("Nx.Rng." ^ name) keying operands make under)
        keyings)
    calls

let refused by =
  Invalid_argument
    (by ^ ": no key inside test.step, which refuses keyless draws")

let refusing f = Rng.refusing "test.step" f

let rounds n =
  let rec bits b v = if v = 0 then b else bits (b + 1) (v lsr 1) in
  6 * bits 0 (n - 1)

let pp_n = Format.pp_print_int

(* Domains of 1 and 2 elements, powers of two, others with primes among them,
   and any up to 2000. Each of the first three comes one time in four, so that
   100 cases cover each but with probability below 10^-12. *)
let small_ns =
  Gen.frequency
    [
      (2, Gen.constant 1);
      (2, Gen.constant 2);
      (2, Gen.of_list [ 4; 8; 16; 64; 128; 1024; 4096 ]);
      (1, Gen.of_list [ 3; 5; 7; 13; 17; 101; 1009; 4093 ]);
      (1, Gen.int_range 1 2000);
    ]
  |> Gen.with_pp pp_n

(* Domains past int32: [max_int], 2^62's neighbours, the Mersenne prime 2^61 -
   1, the prime 10^12 + 39, TESSERA-sized ones, and any. *)
let large_ns =
  Gen.one_of
    [
      Gen.of_list ~pp:pp_n
        [
          max_int;
          (1 lsl 61) - 1;
          1 lsl 40;
          (1 lsl 40) + 1;
          1_000_000_000_039;
          465_000_000;
          14_000_000_000;
        ];
      Gen.int_range (1 lsl 31) max_int;
    ]
  |> Gen.with_pp pp_n

let positions xs = host_of Nx.int64 [| Array.length xs |] xs
let order k n = read (Rng.permute ~key:k ~n (Nx.arange Nx.int64 0 n 1))

(* The swap-or-not shuffle as [Nx.Rng.permute] states it, from the key's split
   keys through [randint], [fold_in] and [bits]: round [j]'s [K] is draw [j]
   below [n] from the first, and its bit for the pair's larger element [m] the
   low bit of block [m] of [fold_in] of the second by [j], word [2m]. *)
let swap_or_not k n =
  let ks = Rng.split k in
  let r = rounds n in
  let below = host_of Nx.int64 [| r |] (Array.make r (Int64.of_int n)) in
  let offsets = read (Rng.randint ~key:ks.(0) below) in
  let x = Array.init n Fun.id in
  for j = 0 to r - 1 do
    let ws = read (Rng.bits ~key:(Rng.fold_in ks.(1) j) [| 2 * n |]) in
    let offset = Int64.to_int offsets.(j) in
    Array.iteri
      (fun i v ->
        let v' = (offset - v + n) mod n in
        if Int32.logand ws.(2 * max v v') 1l = 1l then x.(i) <- v')
      x
  done;
  Array.map Int64.of_int x

(* The orders of [count] keys of [n] each, as rows: a batch of keys of shape
   [[count; 1]] over the positions [0, n). *)
let orders k ~count n =
  let batch =
    Rng.of_tensor
      (Nx.reshape [| count; 1; 2 |]
         (Rng.to_tensor (Rng.split_batch ~n:count k)))
  in
  let xs = read (Rng.permute ~key:batch ~n (Nx.arange Nx.int64 0 n 1)) in
  Array.init count (fun c ->
      Array.init n (fun j -> Int64.to_int xs.((c * n) + j)))

(* The Poisson CDF of rate [l] and the binomial CDF of [t] trials of probability
   [p], over [±40] standard deviations and 40 counts. *)
let poisson_cdf l =
  let mode = Float.to_int (Float.floor l)
  and w = Float.to_int (40. *. sqrt l) in
  integer_cdf ~mode
    ~lo:(max 0 (mode - w - 40))
    ~hi:(mode + w + 40)
    (fun k -> l /. Float.of_int (k + 1))

let binomial_cdf t p =
  let tf = Float.of_int t and q = 1. -. p in
  let mode = min t (Float.to_int (Float.floor ((tf +. 1.) *. p))) in
  let w = Float.to_int (40. *. sqrt (tf *. p *. q)) in
  integer_cdf ~mode
    ~lo:(max 0 (mode - w - 40))
    ~hi:(min t (mode + w + 40))
    (fun k -> Float.of_int (t - k) /. Float.of_int (k + 1) *. (p /. q))

(* Narrow floats *)

let narrow_dtypes =
  [
    F Nx.float16;
    F Nx.bfloat16;
    F Nx.float8_e4m3fn;
    F Nx.float8_e5m2;
    F Nx.float4_e2m1fn;
  ]

(* [xs] repeated over 64 elements at [dt]: values every narrow float holds,
   float4_e2m1fn's among them. *)
let repeated dt xs =
  host_of dt [| 64 |] (Array.init 64 (fun i -> xs.(i mod Array.length xs)))

let concentrations = [| 0.5; 1.; 1.5; 2.; 3.; 4.; 6. |]

(* A float sampler's draw of 64 elements at [dt], from parameters at [dt]. *)
type float_draw = {
  draw :
    's. Nx.host Rng.key -> (float, 's) A.Dtype.t -> (float, 's, Nx.host) Nx.t;
}

let float_draws =
  [
    ("normal", { draw = (fun k dt -> Rng.normal ~key:k dt [| 64 |]) });
    ("exponential", { draw = (fun k dt -> Rng.exponential ~key:k dt [| 64 |]) });
    ("gumbel", { draw = (fun k dt -> Rng.gumbel ~key:k dt [| 64 |]) });
    ( "gamma",
      { draw = (fun k dt -> Rng.gamma ~key:k (repeated dt concentrations)) } );
    ( "von_mises",
      { draw = (fun k dt -> Rng.von_mises ~key:k (repeated dt concentrations)) }
    );
    ( "truncated_normal",
      {
        draw =
          (fun k dt ->
            Rng.truncated_normal ~key:k
              (repeated dt [| -2.; -1.; 0.; 0.5 |])
              (repeated dt [| 1.; 2.; 3.; 4. |]));
      } );
    ( "dirichlet",
      {
        draw =
          (fun k dt ->
            Rng.dirichlet ~key:k
              (Nx.reshape [| 8; 8 |] (repeated dt concentrations)));
      } );
  ]

(* A sampler of float parameters whose draws are no float, read as floats. *)
type count_draw = {
  counts : 's. Nx.host Rng.key -> (float, 's) A.Dtype.t -> float array;
}

let count_draws =
  [
    ( "bernoulli",
      {
        counts =
          (fun k dt ->
            Array.map Bool.to_float
              (read (Rng.bernoulli ~key:k (repeated dt [| 0.; 0.5; 1. |]))));
      } );
    ( "poisson",
      {
        counts =
          (fun k dt ->
            Array.map Int32.to_float
              (read
                 (Rng.poisson ~key:k (repeated dt [| 0.; 0.5; 1.; 4.; 6. |]))));
      } );
    ( "binomial",
      {
        counts =
          (fun k dt ->
            let t =
              host_of Nx.int32 [| 64 |]
                (Array.init 64 (fun i -> [| 0l; 3l; 40l; 1000l |].(i mod 4)))
            in
            Array.map Int32.to_float
              (read (Rng.binomial ~key:k t (repeated dt [| 0.; 0.5; 1. |]))));
      } );
    ( "categorical",
      {
        counts =
          (fun k dt ->
            let logits = repeated dt [| 0.; 1.; 2.; -1. |] in
            Array.map Int64.to_float
              (read (Rng.categorical ~key:k (Nx.reshape [| 8; 8 |] logits))));
      } );
  ]

(* [x] moved inside (0, 1) at [dt]: [0.] to the least positive value, [1.] to
   the largest below 1. *)
let inside (type s) (dt : (float, s) A.Dtype.t) x =
  let f = A.Dtype.float_format dt in
  let least = f.min_normal *. f.epsilon in
  if x = 0. then least
  else if x = 1. then
    if f.min_normal >= 1. then 1. -. least else 1. -. (f.epsilon /. 2.)
  else x

let as_float64 x = read (Nx.cast Nx.float64 x)

(* A scope's fiber yields to a handler outside it. *)
type _ Effect.t += Pause : unit Effect.t

(* Random numbers *)

(* Threefry-2x32-20, Random123's known answers: [fold_in k d] encrypts the
   counter [(d asr 32, d)] under [k]'s words [(seed asr 32, seed)]. *)
let known =
  cases "known answers"
    ~id:(fun (s, d, _) -> Printf.sprintf "seed %x data %x" s d)
    [
      (0, 0, [| 0x6b200159; 0x99ba4efe |]);
      (-1, -1, [| 0x1cb996fc; 0xbb002be7 |]);
      ( (0x13198a2e lsl 32) lor 0x03707344,
        (0x243f6a88 lsl 32) lor 0x85a308d3,
        [| 0xc4923a9c; 0x483df7a0 |] );
    ]
    (fun (seed, data, want) ->
      equal (array int32) (Array.map word want)
        (words (Rng.fold_in (Rng.key seed) data)))

(* Each sampler's first draws under key 0, as exact bits: a baseline that a
   change to the generator's layout or a sampler's arithmetic moves. *)
let goldens =
  test "each sampler's first draws under key 0 are the same on every host"
    (fun () ->
      let k = Rng.key 0 and s = [| 4 |] in
      let full dt v = host_of dt s (Array.make 4 v) in
      let counts v = host_of Nx.int32 s (Array.make 4 v) in
      let floats name xs =
        Printf.printf "%s:%s\n" name
          (String.concat ""
             (Array.to_list (Array.map (Printf.sprintf " %h") xs)))
      in
      let ints name xs =
        Printf.printf "%s:%s\n" name
          (String.concat ""
             (Array.to_list (Array.map (Printf.sprintf " %ld") xs)))
      in
      ints "bits" (read (Rng.bits ~key:k s));
      floats "uniform f16" (read (Rng.uniform ~key:k Nx.float16 s));
      floats "uniform f32" (read (Rng.uniform ~key:k Nx.float32 s));
      floats "uniform f64" (read (Rng.uniform ~key:k Nx.float64 s));
      floats "normal f32" (read (Rng.normal ~key:k Nx.float32 s));
      floats "normal f64" (read (Rng.normal ~key:k Nx.float64 s));
      floats "exponential f32" (read (Rng.exponential ~key:k Nx.float32 s));
      floats "exponential f64" (read (Rng.exponential ~key:k Nx.float64 s));
      ints "randint"
        (read (Rng.randint ~key:k ~low:(counts (-9l)) (counts 1000l)));
      Printf.printf "bernoulli:%s\n"
        (String.concat ""
           (Array.to_list
              (Array.map
                 (fun b -> if b then " 1" else " 0")
                 (read (Rng.bernoulli ~key:k (full Nx.float32 0.3))))));
      floats "gamma f32" (read (Rng.gamma ~key:k (full Nx.float32 0.7)));
      floats "gamma f64" (read (Rng.gamma ~key:k (full Nx.float64 2.5)));
      floats "beta f64"
        (read (Rng.beta ~key:k (full Nx.float64 2.) (full Nx.float64 0.5)));
      floats "von_mises f32" (read (Rng.von_mises ~key:k (full Nx.float32 3.)));
      ints "poisson f32" (read (Rng.poisson ~key:k (full Nx.float32 4.)));
      ints "poisson f64" (read (Rng.poisson ~key:k (full Nx.float64 30.)));
      ints "binomial f32"
        (read (Rng.binomial ~key:k (counts 40l) (full Nx.float32 0.25)));
      ints "binomial f64"
        (read (Rng.binomial ~key:k (counts 10l) (full Nx.float64 0.3)));
      floats "truncated_normal f32"
        (read
           (Rng.truncated_normal ~key:k (full Nx.float32 (-1.))
              (full Nx.float32 2.)));
      floats "truncated_normal f64"
        (read
           (Rng.truncated_normal ~key:k (full Nx.float64 5.)
              (full Nx.float64 Float.infinity)));
      floats "dirichlet f64" (read (Rng.dirichlet ~key:k (full Nx.float64 0.5)));
      let positions name xs =
        Printf.printf "%s:%s\n" name
          (String.concat ""
             (Array.to_list (Array.map (Printf.sprintf " %Ld") xs)))
      in
      let logits = host_of Nx.float32 [| 4; 3 |] (Array.make 12 0.) in
      positions "categorical" (read (Rng.categorical ~key:k logits));
      positions "permutation" (read (Rng.permutation ~key:k 8));
      expect (output ())
      @@ __POS_OF__
           {|
        bits: 1797259609 -1715843330 1351547692 -1059176654
        uniform f16: 0x1.59p-3 0x1.bf8p-1 0x1.96p-2 0x1.cc8p-1
        uniform f32: 0x1.000ac8p-3 0x1.749dfcp-1 0x1.1df658p-1 0x1.bc7e64p-1
        uniform f64: 0x1.5999ba4efep-13 0x1.df65981bc7e64p-2 0x1.89bb3f05795ccp-3 0x1.789a20a6fd70cp-2
        normal f32: -0x1.22c006p-2 -0x1.027b5cp+1 0x1.7595cap-1 -0x1.9733b4p-1
        normal f64: -0x1.05cdacf43155ap+2 0x1.a8abde6ea3f96p-1 -0x1.397a40a15a62ep+0 0x1.574fd27204757p+0
        exponential f32: 0x1.11853ap-3 0x1.4d14e4p+0 0x1.a29f72p-1 0x1.03576p+1
        exponential f64: 0x1.59a104c24e8a4p-13 0x1.4348c112b2bcdp-1 0x1.b541fa2f2a75dp-3 0x1.d583d0aa77246p-2
        randint: 596 984 651 668
        bernoulli: 1 0 1 0
        gamma f32: 0x1.00f66cp-1 0x1.8618a8p-2 0x1.121b52p-2 0x1.34a13cp+2
        gamma f64: 0x1.d0cc931992a18p+1 0x1.339beb47338d6p+1 0x1.15078c6b06a44p-1 0x1.130a3f54a8a4bp+1
        beta f64: 0x1.8e9a8ced5c868p-1 0x1.d346b21cc65a2p-3 0x1.c9ec7abf3da78p-1 0x1.9faa399316489p-2
        von_mises f32: 0x1.b5cdd6p-4 0x1.5b2948p+0 0x1.aaf66ep-2 0x1.8a843ap-1
        poisson f32: 2 1 6 4
        poisson f64: 29 37 35 24
        binomial f32: 12 4 13 10
        binomial f64: 0 2 2 5
        truncated_normal f32: -0x1.47d256p-1 0x1.607708p-1 0x1.2db01ap-2 0x1.1f88c4p+0
        truncated_normal f64: 0x1.400085479d28p+2 0x1.47b476d59b514p+2 0x1.429fe288808d7p+2 0x1.459cab42bf8a3p+2
        dirichlet f64: 0x1.31936afa5218ep-6 0x1.b6c005bb54a9cp-2 0x1.e60e2452158e3p-9 0x1.192d53a63104cp-1
        categorical: 2 1 1 2
        permutation: 3 5 7 0 4 6 1 2
        |})

(* Every draw on a set of software devices has the host's bits (Nx_rng_support),
   as on the GPUs' sets of nx's suites for their kernel libraries: its key and
   arguments whole on each device, its arguments cut along their last axis, and
   cut over one axis of a mesh and copied along the other. *)
let on_a_set =
  let mesh = Nx.Mesh.v S4.v [ ("x", 2); ("y", 2) ] in
  let last r = max 0 (r - 1) in
  let laws where r =
    List.map
      (fun s ->
        prop ~count:5
          (Nx_rng_support.name s ^ " has the host's bits, " ^ where)
          (Nx_rng_support.gen s)
          Nx_rng_support.(
            law r
              ~dtypes:[ Float16; Bfloat16; Float32; Float64 ]
              ~shapes:[ Zero; One; Block; Row ] s))
      Nx_rng_support.samplers
  in
  group "on another set"
    (laws "whole on each device" (Nx_rng_support.placed (module S2))
    @ laws "cut along the last axis"
        (Nx_rng_support.at S2.on (fun r -> S2.split ~axis:(last r)))
    @ laws "cut over a mesh axis"
        (Nx_rng_support.at S4.on (fun r ->
             Nx.Placement.mesh mesh [ (last r, [ "x" ]) ])))

let bare_keys =
  group "keys on a set without kernels"
    [
      cases ~id:bare_id "an eager derivation raises naming the host's place"
        bare_rows (fun ((by, derive), (_, p)) ->
          let k = Rng.place p (Rng.key 1) in
          raises_match
            (Exn.invalid_arg ~sub:(by ^ ": the key lies on "))
            (fun () -> derive k);
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.place Nx.Host.on key")
            (fun () -> derive k));
      test "an eager keyless draw in a scope at such a key raises so" (fun () ->
          let k = Rng.place Bare.on (Rng.key 2) in
          in_order
            ~subs:[ "Nx.Rng.bits_at: "; "Nx.Rng.place Nx.Host.on key" ]
            (message (fun () ->
                 Rng.with_key k (fun () -> Rng.bits_at Bare.on [| 3 |]))));
      cases ~id:bare_id "a derivation under a tracing extent is staged"
        bare_rows (fun ((by, derive), (_, p)) ->
          let k = Rng.place p (Rng.key 3) in
          Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun i ->
              let summary k =
                let t = Rng.to_tensor k in
                ( Nx.Placement.equal p (Nx.placement t),
                  Option.is_some (Nx.Prim.payload i t) )
              in
              let got = List.map summary (derive k) in
              equal ~msg:by
                (list (pair bool bool))
                (List.map (fun _ -> (true, true)) got)
                got));
      prop
        ~examples:[ (0, 0); (1, -1); (-1, max_int); (max_int, min_int) ]
        "a host key placed on the set and back keeps its words"
        (Gen.pair seeds Gen.int)
        (fun (seed, i) ->
          let k = Rng.fold_in (Rng.key seed) i in
          equal (array int32) (words k)
            (words (Rng.place Nx.Host.on (Rng.place Bare.on k))));
    ]

(* Keys *)

let keys_group =
  group "keys"
    [
      prop "a seed's words are its high and low halves" seeds (fun s ->
          equal (array int32) [| word (s asr 32); word s |] (words (Rng.key s)));
      test "a key is a host value" (fun () ->
          equal
            (Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal)
            Nx.Host.on
            (Nx.placement (Rng.to_tensor (Rng.key 7))));
      prop "of_tensor undoes to_tensor" keys (fun k ->
          let k = Rng.split_batch ~n:3 k in
          equal (array int32) (words k)
            (words (Rng.of_tensor (Rng.to_tensor k))));
      test "of_tensor refuses a last axis other than 2" (fun () ->
          let t = host_of A.Dtype.Int32 [| 3 |] [| 0l; 1l; 2l |] in
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.of_tensor: ") (fun () ->
              Rng.of_tensor t));
      test "of_tensor refuses words whose placement cuts their last axis"
        (fun () ->
          let p = S2.split ~axis:1 in
          let words = Rng.to_tensor (Rng.split_batch ~n:2 (Rng.key 1)) in
          let t = Nx.place p words in
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.of_tensor: ") (fun () ->
              Rng.of_tensor t));
      prop "reshape keeps the keys in C order"
        (Gen.pair keys (Gen.int_range 1 6))
        (fun (k, n) ->
          let k = Rng.split_batch ~n:(2 * n) k in
          List.iter
            (fun b ->
              let r = Rng.reshape b k in
              let msg = Format.asprintf "%a" pp_shape b in
              equal ~msg (array int) (Array.append b [| 2 |])
                (Nx.shape (Rng.to_tensor r));
              equal ~msg (array int32) (words k) (words r))
            [ [| 2; n |]; [| n; 1; 2 |]; [| 1; 2 * n |]; [| 2 * n |] ]);
      test "reshape makes a batch of one key and back" (fun () ->
          let k = Rng.key 3 in
          let one = Rng.reshape [| 1; 1 |] k in
          equal (array int) [| 1; 1; 2 |] (Nx.shape (Rng.to_tensor one));
          equal (array int32) (words k) (words (Rng.reshape [||] one)));
      test "reshape refuses another number of keys, and a negative extent"
        (fun () ->
          let k = Rng.split_batch ~n:6 (Rng.key 1) in
          List.iter
            (fun b ->
              raises_match (Exn.invalid_arg ~sub:"Nx.Rng.reshape: ") (fun () ->
                  Rng.reshape b k))
            [ [| 4; 2 |]; [| -2; -3 |] ]);
      test "place refuses a placement that cuts a key's words" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.place: ") (fun () ->
              Rng.place (S2.split ~axis:0) (Rng.key 1)));
      test "place and of_tensor keep a batch cut along a batch axis" (fun () ->
          let batch = Rng.split_batch ~n:3 (Rng.key 1) in
          let p = S2.split ~axis:0 in
          let placed = Rng.place p batch in
          equal ~msg:"where it lies" (placement ()) p
            (Nx.placement (Rng.to_tensor placed));
          equal ~msg:"its words" (array int32) (words batch)
            (words (Rng.of_tensor (Rng.to_tensor placed))));
    ]

let key_placement =
  group "a key's placement"
    [
      prop "is where place put the key or batch" placed_keys law_placed;
      prop
        "a single key's cuts no axis, and a constant made there adds to its \
         draws"
        (Gen.triple seeds whole cuttable)
        law_single;
      prop
        "a batch cut along axis 0 draws there, and a constant at its uncut \
         placement adds to the draws"
        (Gen.triple seeds (Gen.int_range 1 5) (Gen.int_range 0 4))
        law_cut_batch;
      test
        "a constant made at a cut batch's placement raises added to its draws"
        (fun () ->
          let batch = Rng.split_batch ~n:4 (Rng.key 1) in
          let k = Rng.place (S2.split ~axis:0) batch in
          let at = Rng.placement k in
          let draw = Rng.normal_at at ~key:k Nx.float32 [| 3 |] in
          let bias = Nx.full_at at Nx.float32 [| 3 |] 0.1 in
          raises_match (Exn.invalid_arg ~sub:"Nx.add: ") (fun () ->
              Nx.add draw bias));
      prop "split and fold_in of a placed key lie at its placement"
        (Gen.pair seeds whole) (fun (seed, (_, p)) ->
          let k = Rng.place p (Rng.key seed) in
          equal ~msg:"split" (placement ()) p (Rng.placement (Rng.split k).(0));
          equal ~msg:"split_batch" (placement ()) p
            (Rng.placement (Rng.split_batch ~n:3 k));
          equal ~msg:"fold_in" (placement ()) p
            (Rng.placement (Rng.fold_in k 7)));
    ]

let ptree_group =
  group "ptree"
    [
      prop "Rng.ptree walks a key as Nx.Ptree.v Rng.walk does"
        ~examples:
          [
            Rng.of_tensor
              (host_of Nx.int32 [| 2; 2 |]
                 [| Int32.min_int; Int32.max_int; 0l; -1l |]);
          ]
        batches ptree_law;
      test "Rng.ptree rebuilds through of_tensor's checks" (fun () ->
          let batch = Rng.split_batch ~n:3 (Rng.key 1) in
          raises_match ~msg:"a reshape"
            (Exn.invalid_arg ~sub:"Nx.Rng.of_tensor: ") (fun () ->
              Nx.Ptree.map Rng.ptree (fun _ a -> Nx.reshape [| 6 |] a) batch);
          let p = S2.split ~axis:0 in
          raises_match ~msg:"a placement"
            (Exn.invalid_arg ~sub:"Nx.Rng.of_tensor: ") (fun () ->
              Nx.Ptree.map Rng.ptree
                (fun _ a -> Nx.place p a)
                (Rng.place S2.on (Rng.key 1)));
          let m =
            message (fun () ->
                Nx.Ptree.rebuild Rng.ptree ~like:(Rng.key 1)
                  [ Nx.P (Nx.zeros Nx.float32 [| 2 |]) ])
          in
          starts_with ~msg:"a dtype" ~prefix:"Nx.Ptree.rebuild: " m;
          contains ~msg:"a dtype" ~sub:"int32" m;
          contains ~msg:"a dtype" ~sub:"float32" m);
      test "a binding of Rng.ptree describes keys at every set" (fun () ->
          let k = Rng.split_batch ~n:2 (Rng.key 3) in
          let same k = Nx.Ptree.map described (fun _ a -> a) k in
          equal ~msg:"the host" (array int32) (words k) (words (same k));
          equal ~msg:"another set" (array int32) (words k)
            (words (same (Rng.place S2.on k)));
          equal ~msg:"a set unpacked in a function" (array int32) (words k)
            (mapped_on (Nx.devices [ m 2 ]) k));
    ]

let split_group =
  group "split"
    [
      prop "split's keys are split_batch's rows"
        (Gen.pair keys (Gen.int_range 1 6))
        (fun (k, n) ->
          let rows = words (Rng.split_batch ~n k) in
          let each =
            Array.concat (Array.to_list (Array.map words (Rng.split ~n k)))
          in
          equal (array int32) rows each);
      prop "split keys are distinct and differ from their key"
        (Gen.pair keys (Gen.int_range 1 16))
        (fun (k, n) ->
          let split = Array.to_list (Array.map words (Rng.split ~n k)) in
          let all = words k :: split in
          equal int (n + 1) (List.length (List.sort_uniq compare all)));
      prop "split keys draw uncorrelated values" keys (fun k ->
          let ks = Rng.split k in
          uncorrelated ks.(0) ks.(1));
      test "a key carried through splits costs a draw what one split does"
        (fun () ->
          let half = Nx.full_at Count.on Nx.float32 [| 4 |] 0.5 in
          let draw k = Rng.bernoulli ~key:(Rng.place Count.on k) half in
          let rec carried n k =
            if n = 0 then k else carried (n - 1) (Rng.split k).(0)
          in
          let calls n =
            let k = carried n (Rng.key 3) in
            Nx_support.Counting.reset ();
            ignore (draw k);
            Nx_support.Counting.calls ()
          in
          equal ~msg:"kernel calls" int (calls 1) (calls 1000);
          (* The same keys, placed once and split where they lie. *)
          let rec placed n k =
            if n = 0 then k else placed (n - 1) (Rng.split k).(0)
          in
          let on_count = placed 1000 (Rng.place Count.on (Rng.key 3)) in
          equal ~msg:"bits" (array int32) (words on_count)
            (words (carried 1000 (Rng.key 3)));
          equal ~msg:"draws" (array bool)
            (read (Rng.bernoulli ~key:on_count half))
            (read (draw (carried 1000 (Rng.key 3)))));
      cases "split and split_batch refuse n below 1 and a batch"
        ~id:(fun (id, _, _) -> id)
        [
          ( "split of n = 0",
            (fun () -> ignore (Rng.split ~n:0 (Rng.key 1))),
            "Nx.Rng.split: " );
          ( "split of a batch",
            (fun () -> ignore (Rng.split (Rng.split_batch ~n:2 (Rng.key 1)))),
            "Nx.Rng.split: " );
          ( "split_batch of n = 0",
            (fun () -> ignore (Rng.split_batch ~n:0 (Rng.key 1))),
            "Nx.Rng.split_batch: " );
          ( "split_batch of a batch",
            (fun () ->
              ignore (Rng.split_batch ~n:2 (Rng.split_batch ~n:2 (Rng.key 1)))),
            "Nx.Rng.split_batch: " );
        ]
        (fun (_, f, by) -> raises_match (Exn.invalid_arg ~sub:by) f);
    ]

let fold_in_group =
  group "fold_in"
    [
      prop "fold_in of distinct indices gives distinct keys"
        (Gen.triple keys Gen.int Gen.int) (fun (k, i, i') ->
          assume (i <> i');
          not_equal (array int32)
            (words (Rng.fold_in k i))
            (words (Rng.fold_in k i')));
      prop "fold_in keys draw uncorrelated values"
        (Gen.triple keys Gen.int Gen.int) (fun (k, i, i') ->
          assume (i <> i');
          uncorrelated (Rng.fold_in k i) (Rng.fold_in k i'));
      (* fold_in k i encrypts the counter (i's high word, i's low word), and
         block b the counter (b's low word, b's high word). *)
      prop "fold_in k 0 and fold_in k 2^32 are blocks 0 and 1, split's keys"
        keys (fun k ->
          let split = Rng.split k in
          equal ~msg:"fold_in k 0" (array int32)
            (words split.(0))
            (words (Rng.fold_in k 0));
          equal ~msg:"fold_in k 2^32" (array int32)
            (words split.(1))
            (words (Rng.fold_in k (1 lsl 32))));
      prop "fold_in of a batch is each key's fold_in"
        (Gen.triple keys (Gen.int_range 1 4) indices)
        (fun (k, b, i) ->
          let i = Int64.to_int i in
          let each =
            Array.concat
              (Array.to_list
                 (Array.map
                    (fun k -> words (Rng.fold_in k i))
                    (Rng.split ~n:b k)))
          in
          equal (array int32) each
            (words (Rng.fold_in (Rng.split_batch ~n:b k) i)));
      test "a placed batch carried through fold_in costs a draw what one does"
        (fun () ->
          let half = Nx.full_at Count.on Nx.float32 [| 3 |] 0.5 in
          let draw k = Rng.bernoulli ~key:k half in
          let batch = Rng.split_batch ~n:3 (Rng.key 3) in
          let rec carried n k =
            if n = 0 then k else carried (n - 1) (Rng.fold_in k n)
          in
          let calls n =
            let k = carried n (Rng.place Count.on batch) in
            Nx_support.Counting.reset ();
            ignore (draw k);
            Nx_support.Counting.calls ()
          in
          equal ~msg:"kernel calls" int (calls 1) (calls 1000);
          equal ~msg:"bits" (array int32)
            (words (carried 1000 batch))
            (words (carried 1000 (Rng.place Count.on batch))));
    ]

let fold_in_tensor_group =
  group "fold_in_tensor"
    [
      prop "fold_in_tensor of [n] is fold_in of n"
        ~examples:
          (List.map
             (fun i -> (Rng.key 3, i))
             [
               Int64.of_int min_int;
               Int64.of_int32 Int32.min_int;
               -1L;
               0L;
               Int64.of_int32 Int32.max_int;
               0x8000_0000L;
               Int64.of_int max_int;
             ])
        (Gen.pair keys indices)
        (fun (k, n) ->
          cover "past int32" (Int64.of_int32 (Int64.to_int32 n) <> n);
          let i = host_of A.Dtype.Int64 [||] [| n |] in
          equal (array int32)
            (words (Rng.fold_in k (Int64.to_int n)))
            (words (Rng.fold_in_tensor k i)));
      test "fold_in_tensor of a batch of indices is a batch of keys" (fun () ->
          let k = Rng.key 5 in
          let i = host_of A.Dtype.Int64 [| 3 |] [| 0L; 1L; -4L |] in
          let each =
            Array.concat
              (List.map (fun n -> words (Rng.fold_in k n)) [ 0; 1; -4 ])
          in
          equal (array int32) each (words (Rng.fold_in_tensor k i)));
      test "fold_in_tensor joins a key batch and indices that both broadcast"
        (fun () ->
          let ks = Rng.split ~n:2 (Rng.key 5) in
          let batch =
            Rng.of_tensor
              (Nx.reshape [| 2; 1; 2 |]
                 (Rng.to_tensor (Rng.split_batch ~n:2 (Rng.key 5))))
          in
          let i = host_of A.Dtype.Int64 [| 3 |] [| 0L; 7L; -4L |] in
          let each =
            Array.concat
              (List.concat_map
                 (fun k ->
                   List.map (fun n -> words (Rng.fold_in k n)) [ 0; 7; -4 ])
                 (Array.to_list ks))
          in
          let y = Rng.fold_in_tensor batch i in
          equal (array int) [| 2; 3; 2 |] (Nx.shape (Rng.to_tensor y));
          equal (array int32) each (words y));
      prop
        "fold_in_tensor of a cut index lies cut as the index, each key whole, \
         and its words walk back to it"
        (Gen.pair keys (Gen.array ~size:(Gen.int_range 2 5) indices))
        (fun (k, ns) ->
          let i = host_of A.Dtype.Int64 [| Array.length ns |] ns in
          let at = S2.split ~axis:0 in
          let y = Rng.fold_in_tensor (Rng.place S2.on k) (Nx.place at i) in
          let each = words (Rng.fold_in_tensor k i) in
          equal ~msg:"where it lies" (placement ()) at
            (Nx.placement (Rng.to_tensor y));
          equal ~msg:"its keys" (array int32) each (words y);
          equal ~msg:"of_tensor of its words" (array int32) each
            (words (Rng.of_tensor (Rng.to_tensor y)));
          equal ~msg:"a walk of it" (array int32) each
            (words (Nx.Ptree.map Rng.ptree (fun _ a -> a) y)));
      test "a key carried through fold_in_tensor costs a draw what one does"
        (fun () ->
          let half = Nx.full_at Count.on Nx.float32 [| 4 |] 0.5 in
          let draw k = Rng.bernoulli ~key:(Rng.place Count.on k) half in
          let seven = Nx.scalar Nx.int64 7L in
          let rec carried n k =
            if n = 0 then k else carried (n - 1) (Rng.fold_in_tensor k seven)
          in
          let calls n =
            let k = carried n (Rng.key 3) in
            Nx_support.Counting.reset ();
            ignore (draw k);
            Nx_support.Counting.calls ()
          in
          equal ~msg:"kernel calls" int (calls 1) (calls 1000);
          let rec folded n k =
            if n = 0 then k else folded (n - 1) (Rng.fold_in k 7)
          in
          equal ~msg:"bits" (array int32)
            (words (folded 1000 (Rng.key 3)))
            (words (carried 1000 (Rng.key 3))));
      test
        "fold_in_tensor refuses a key batch and indices that do not broadcast"
        (fun () ->
          let batch = Rng.split_batch ~n:3 (Rng.key 5) in
          let i = host_of A.Dtype.Int64 [| 2 |] [| 0L; 1L |] in
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.fold_in_tensor: ")
            (fun () -> Rng.fold_in_tensor batch i));
    ]

(* Samplers *)

let samplers_group =
  group "samplers"
    [
      prop "equal keys give equal draws" (Gen.triple seeds samplers shapes)
        (fun (seed, (_, draw), s) ->
          let k = Rng.key seed in
          let k' = Rng.of_tensor (host_of Nx.int32 [| 2 |] (words k)) in
          equal (array float_exact) (draw k s) (draw k' s));
      prop "a draw is its flat draw reshaped" (Gen.pair keys shapes)
        (fun (k, s) ->
          cover "rank 5 or more, no extent below 2"
            (Array.length s >= 5 && Array.for_all (fun d -> d >= 2) s);
          equal (array int32)
            (read (Rng.bits ~key:k [| numel s |]))
            (read (Rng.bits ~key:k s)));
      (* A narrow float's draw computes at float32 and rounds once: it is the
         draw at float32 from the parameters' float32 values, rounded to the
         narrow dtype, and a beta draw that rounds to 0 or 1 is then moved
         inside. A sampler whose draws are counts draws from narrow parameters
         what it draws from their float32 values. *)
      prop ~count:10 "a narrow float draw is its float32 draw rounded once" keys
        (fun k ->
          List.iter
            (fun (F dt) ->
              let at name = name ^ " at " ^ A.Dtype.name dt in
              List.iter
                (fun (name, s) ->
                  equal ~msg:(at name) (array float_exact)
                    (as_float64 (Nx.cast dt (s.draw k Nx.float32)))
                    (as_float64 (s.draw k dt)))
                float_draws;
              let beta dt =
                Rng.beta ~key:k
                  (repeated dt concentrations)
                  (repeated dt [| 2.; 0.5; 6. |])
              in
              equal ~msg:(at "beta") (array float_exact)
                (Array.map (inside dt)
                   (as_float64 (Nx.cast dt (beta Nx.float32))))
                (as_float64 (beta dt));
              List.iter
                (fun (name, s) ->
                  equal ~msg:(at name) (array float_exact)
                    (s.counts k Nx.float32) (s.counts k dt))
                count_draws)
            narrow_dtypes);
      prop "a batch of keys draws each key's draw"
        (Gen.triple keys (Gen.int_range 1 4) shapes)
        (fun (k, n, s) ->
          let batch =
            read (Rng.uniform ~key:(Rng.split_batch ~n k) Nx.float64 s)
          in
          let each =
            Array.concat
              (Array.to_list
                 (Array.map
                    (fun k -> read (Rng.uniform ~key:k Nx.float64 s))
                    (Rng.split ~n k)))
          in
          equal (array float_exact) each batch);
      (* Keys of shape [n; 1; 1; 1] lead every draw here, a sampler's parameters
         having at most three axes. *)
      prop "a batch of keys that leads draws each key's draw, for every sampler"
        (Gen.triple keys (Gen.int_range 1 3) samplers)
        (fun (k, n, (_, draw)) ->
          let s = [| 2; 3 |] in
          let each =
            Array.concat
              (Array.to_list (Array.map (fun k -> draw k s) (Rng.split ~n k)))
          in
          equal (array float_exact) each (draw (leading n k) s));
      prop
        "a key broadcast with the parameters draws, over the elements it \
         reaches, what it alone draws there"
        (Gen.triple keys elementwise sharing)
        (fun (k, (_, draw), (s, shared)) ->
          let ks = Array.mapi (fun a d -> if shared.(a) then 1 else d) s in
          let over = Array.mapi (fun a d -> if shared.(a) then d else 1) s in
          cover "a key per element" (ks = s && numel s > 1);
          cover "a key along some axes"
            (Array.exists (( < ) 1) ks && Array.exists (( < ) 1) over);
          (* Element [i]'s key is [i] with the shared axes at 0, and its draw is
             that key's alone over the shared axes, at [i]'s place there. *)
          let alone =
            Array.map (fun k -> draw k over) (Rng.split ~n:(numel ks) k)
          in
          let want =
            Array.init (numel s) (fun i ->
                let at = index s i in
                let part keep =
                  Array.mapi (fun a x -> if shared.(a) = keep then x else 0) at
                in
                alone.(flat ks (part false)).(flat over (part true)))
          in
          equal (array float_exact) want (draw (keyed k ks) s));
      prop
        "a key per row draws dirichlet's and categorical's rows as it alone \
         does" (Gen.triple keys rowwise sharing) (fun (k, (_, draw), (s, _)) ->
          let n = numel s in
          let each =
            Array.map (fun k -> draw k [||]) (Rng.split ~n k)
            |> Array.to_list |> Array.concat
          in
          equal (array float_exact) each
            (draw (keyed k (Array.append s [| 1 |])) s));
      cases "parameters and keys that do not broadcast raise naming the sampler"
        ~id:(fun (by, _) -> by)
        [
          ( "Nx.Rng.bernoulli",
            fun () ->
              let keys = Rng.split_batch ~n:3 (Rng.key 216) in
              ignore
                (Rng.bernoulli ~key:keys (Nx.full Nx.float32 [| 2; 5 |] 0.5)) );
          ( "Nx.Rng.randint",
            fun () ->
              ignore
                (Rng.randint
                   ~low:(Nx.zeros Nx.int32 [| 2 |])
                   (Nx.full Nx.int32 [| 3 |] 5l)) );
          ( "Nx.Rng.binomial",
            fun () ->
              ignore
                (Rng.binomial
                   (Nx.full Nx.int32 [| 2 |] 5l)
                   (Nx.full Nx.float32 [| 3 |] 0.5)) );
          ( "Nx.Rng.beta",
            fun () ->
              ignore
                (Rng.beta
                   (Nx.full Nx.float32 [| 2 |] 1.)
                   (Nx.full Nx.float32 [| 3 |] 1.)) );
        ]
        (fun (by, f) -> raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) f);
      test "a placed key draws where it lies" (fun () ->
          let k = Rng.place S2.on (Rng.key 9) in
          let p = Nx.full_at S2.on Nx.float32 [| 5 |] 0.5 in
          let x = Rng.bernoulli ~key:k p in
          equal bool true (Nx.Placement.equal S2.on (Nx.placement x));
          equal (array bool)
            (read
               (Rng.bernoulli ~key:(Rng.key 9) (Nx.full Nx.float32 [| 5 |] 0.5)))
            (shard x));
      (* A cut of an inner axis has no contiguous image in a draw flattened to
         rows: a draw keeps its parameters' shape, and their placement. *)
      test "a draw over a split parameter is split as it is" (fun () ->
          let p =
            host_of Nx.float32 [| 4; 6 |]
              (Array.init 24 (fun i -> Float.of_int i /. 24.))
          in
          let k = Rng.key 3 in
          let at = S2.split ~axis:1 in
          let x = Rng.bernoulli ~key:(Rng.place S2.on k) (Nx.place at p) in
          equal bool true (Nx.Placement.equal at (Nx.placement x));
          equal (array bool) (read (Rng.bernoulli ~key:k p)) (read x));
      test "a draw from a donated key is the key's draw" (fun () ->
          let p = Nx.full Nx.float32 [| 6 |] 0.5 in
          let k = Rng.key 215 in
          let donated = Rng.of_tensor (Nx.donate (Nx.copy (Rng.to_tensor k))) in
          equal (array bool)
            (read (Rng.bernoulli ~key:k p))
            (read (Rng.bernoulli ~key:donated p)));
      cases "a negative extent raises naming the sampler" ~id:fst
        [
          ("Nx.Rng.bits", fun s -> ignore (Rng.bits s));
          ("Nx.Rng.bits_at", fun s -> ignore (Rng.bits_at Nx.Host.on s));
          ("Nx.Rng.uniform", fun s -> ignore (Rng.uniform Nx.float32 s));
          ( "Nx.Rng.uniform_at",
            fun s -> ignore (Rng.uniform_at Nx.Host.on Nx.float32 s) );
          ("Nx.Rng.normal", fun s -> ignore (Rng.normal Nx.float32 s));
          ( "Nx.Rng.normal_at",
            fun s -> ignore (Rng.normal_at Nx.Host.on Nx.float32 s) );
          ("Nx.Rng.exponential", fun s -> ignore (Rng.exponential Nx.float32 s));
          ( "Nx.Rng.exponential_at",
            fun s -> ignore (Rng.exponential_at Nx.Host.on Nx.float32 s) );
          ("Nx.Rng.gumbel", fun s -> ignore (Rng.gumbel Nx.float32 s));
          ( "Nx.Rng.gumbel_at",
            fun s -> ignore (Rng.gumbel_at Nx.Host.on Nx.float32 s) );
        ]
        (fun (by, draw) ->
          raises_match
            (Exn.invalid_arg ~sub:(by ^ ": "))
            (fun () -> draw [| 2; -1 |]));
    ]

let placed_draws =
  group "placed draws"
    [
      prop
        "a keyless _at draw in a scope on a set without kernels is the host \
         draw at its placement"
        (Gen.quad seeds placed_samplers bare_placements cuttable)
        (fun (seed, (_, s), (name, p), shape) ->
          cover "cut" (name = "split ~axis:0");
          let k = Rng.key seed in
          equal
            (pair bool (array float_exact))
            (true, Rng.with_key k (fun () -> s.host shape))
            (Rng.with_key k (fun () -> s.at p shape)));
      test
        "a keyless _at draw outside every scope on a set without kernels lies \
         at its placement" (fun () ->
          let p = Bare.split ~axis:0 in
          let u = Rng.uniform_at p Nx.float64 [| 5 |] in
          equal ~msg:"uniform: placement" (placement ()) p (Nx.placement u);
          Array.iter
            (fun x ->
              greater ~msg:"uniform: at least 0" float_exact
                ~than:(Float.pred 0.) x;
              less ~msg:"uniform: below 1" float_exact ~than:1. x)
            (read u);
          let q = Rng.permutation_at p 7 in
          equal ~msg:"permutation: placement" (placement ()) p (Nx.placement q);
          let sorted = Array.copy (read q) in
          Array.sort compare sorted;
          equal ~msg:"permutation: a permutation" (array int64)
            (Array.init 7 Int64.of_int)
            sorted);
      test "a keyed _at draw on a set without kernels raises naming with_key"
        (fun () ->
          let key = Rng.place Bare.on (Rng.key 1) in
          let names by f =
            raises_match (Exn.invalid_arg ~sub:(by ^ ": the key lies on ")) f;
            raises_match
              (Exn.invalid_arg ~sub:"draw without ~key in Nx.Rng.with_key")
              f
          in
          names "Nx.Rng.uniform_at" (fun () ->
              Rng.uniform_at Bare.on ~key Nx.float32 [| 4 |]);
          names "Nx.Rng.bits_at" (fun () -> Rng.bits_at Bare.on ~key [| 4 |]);
          names "Nx.Rng.permutation_at" (fun () ->
              Rng.permutation_at Bare.on ~key 4));
      test
        "a keyless _at draw in a scope on a set without kernels is the draw \
         from fold_in key 0" (fun () ->
          let k = Rng.key 5 and p = Nx.Placement.device Bare.v off in
          let x =
            Rng.with_key k (fun () -> Rng.normal_at p Nx.float32 [| 6 |])
          in
          let y = Rng.normal ~key:(Rng.fold_in k 0) Nx.float32 [| 6 |] in
          equal ~msg:"placement" (placement ()) p (Nx.placement x);
          equal (array float_exact) (read y) (read x));
      test
        "under an interpretation, a keyless permutation_at on a set without \
         kernels is the host draw placed" (fun () ->
          let p = Bare.split ~axis:0 and k = Rng.key 3 in
          let draw () = Rng.with_key k (fun () -> Rng.permutation_at p 5) in
          let want = Rng.with_key k (fun () -> read (Rng.permutation 5)) in
          List.iter
            (fun (msg, y) ->
              equal ~msg (placement ()) p (Nx.placement y);
              equal ~msg (array int64) want (read y))
            [ ("Values", under Values draw); ("Extent", under Extent draw) ]);
      prop
        "an _at draw from a key on its devices is the host draw at its \
         placement" (Gen.quad seeds placed_samplers placements cuttable)
        (fun (seed, (_, s), (name, p), shape) ->
          cover "cut" (name = "split ~axis:0");
          let k = Rng.key seed in
          equal
            (pair bool (array float_exact))
            (true, s.host ~key:k shape)
            (s.at p ~key:(Rng.place S2.on k) shape));
      prop "a keyless _at draw in a scope is the host draw at its placement"
        (Gen.quad seeds placed_samplers placements cuttable)
        (fun (seed, (_, s), (name, p), shape) ->
          cover "cut" (name = "split ~axis:0");
          let k = Rng.key seed in
          equal
            (pair bool (array float_exact))
            (true, Rng.with_key k (fun () -> s.host shape))
            (Rng.with_key k (fun () -> s.at p shape)));
      test "a keyless normal_at at a split placement in a scope moves no bytes"
        (fun () ->
          let p = S2.split ~axis:0 and k = Rng.key 11 and s = [| 4; 3 |] in
          let x, ops =
            received p (fun () ->
                Rng.with_key k (fun () -> Rng.normal_at p Nx.float32 s))
          in
          equal ~msg:"operations"
            (list (triple string int bool))
            [ ("Map", 0, true) ]
            ops;
          let whole =
            Rng.with_key k (fun () -> read (Rng.normal Nx.float32 s))
          in
          let shards = Nx.Repr.shards ~by:"test" x in
          equal ~msg:"device 0" (array float_exact) (Array.sub whole 0 6)
            (A.to_array (Iarray.get shards 0));
          equal ~msg:"device 1" (array float_exact) (Array.sub whole 6 6)
            (A.to_array (Iarray.get shards 1)));
      test
        "a keyed _at draw raises where a device of its placement lacks the key"
        (fun () ->
          let d0 = Nx.Placement.device S2.v (m 0) in
          let key = Rng.place d0 (Rng.key 1) in
          List.iter
            (fun p ->
              in_order
                ~subs:
                  [ "Nx.Rng.uniform_at: "; "Nx.Rng.place (Placement.on s) key" ]
                (message (fun () -> Rng.uniform_at p ~key Nx.float32 [| 4 |])))
            [ S2.on; S2.split ~axis:0 ]);
      test "an _at draw raises where its placement cuts an axis it lacks"
        (fun () ->
          let p = S2.split ~axis:1 and key = Rng.place S2.on (Rng.key 1) in
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.bits_at: ") (fun () ->
              Rng.bits_at p [| 4 |]);
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.bits_at: ") (fun () ->
              Rng.bits_at p ~key [| 4 |]));
    ]

let checks =
  group "parameter checks"
    [
      prop "bernoulli names its first p outside [0, 1]"
        (Gen.triple floats bad_params (floats_of [ -1.; 1.5; 4. ]))
        (fun ((F dt, _), (s, on_s2, (i, j)), v) ->
          cover "split" on_s2;
          cover "two outside" (i <> j);
          cover "rank 0" (Array.length s = 0);
          cover "rank above 1" (Array.length s > 1);
          let p =
            host_of dt s
              (Array.init (numel s) (fun k ->
                   A.Dtype.of_float dt (if k = i || k = j then v else 0.5)))
          in
          let want =
            refusal "Nx.Rng.bernoulli" "p" s (Int.min i j)
              (Printf.sprintf "%g" v) "[0, 1]"
          in
          equal string want (message (fun () -> Rng.bernoulli p));
          if on_s2 then begin
            let x = Rng.bernoulli (split p) in
            equal string want (message (fun () -> Nx.sync x))
          end);
      prop "randint names its first high not above its low" bad_params
        (fun (s, on_s2, (i, j)) ->
          cover "split" on_s2;
          let at k = if k = i || k = j then 3L else 9L in
          let high = host_of Nx.int64 s (Array.init (numel s) at) in
          let low = Nx.full Nx.int64 [||] 3L in
          let want =
            Format.asprintf "Nx.Rng.randint: high at %a is 3, not above low 3"
              pp_shape
              (index s (Int.min i j))
          in
          equal string want (message (fun () -> Rng.randint ~low high));
          let zero =
            Format.asprintf "Nx.Rng.randint: high at %a is 0, not above low 0"
              pp_shape
              (index s (Int.min i j))
          in
          equal ~msg:"no low" string zero
            (message (fun () -> Rng.randint (Nx.sub_s high 3L)));
          if on_s2 then begin
            let low = split (Nx.full_like high 3L) in
            let x = Rng.randint ~low (split high) in
            equal string want (message (fun () -> Nx.sync x))
          end);
      prop "binomial names its first negative n" bad_params
        (fun (s, on_s2, (i, j)) ->
          cover "split" on_s2;
          cover "two outside" (i <> j);
          let n =
            host_of Nx.int32 s
              (Array.init (numel s) (fun k ->
                   if k = i || k = j then -2l else 3l))
          in
          let p = host_of Nx.float32 s (Array.make (numel s) 0.5) in
          let want =
            refusal "Nx.Rng.binomial" "n" s (Int.min i j) "-2" "[0, inf)"
          in
          equal string want (message (fun () -> Rng.binomial n p));
          if on_s2 then begin
            let x = Rng.binomial (split n) (split p) in
            equal string want (message (fun () -> Nx.sync x))
          end);
      cases "a host parameter outside its domain raises at the call, naming it"
        ~id:(fun (id, _, _) -> id)
        [
          ( "bernoulli's p of 1.5",
            (fun () ->
              Rng.bernoulli
                (host_of Nx.float64 [| 4 |] [| 0.5; 1.; 1.5; Float.nan |])
              |> ignore),
            "Nx.Rng.bernoulli: p at [2] is 1.5, not in [0, 1]" );
          ( "gamma's a of -1",
            (fun () ->
              Rng.gamma
                (host_of Nx.float64 [| 3 |] [| 1.; -1.; Float.infinity |])
              |> ignore),
            "Nx.Rng.gamma: a at [1] is -1, not in (0, inf)" );
          ( "von_mises' k of inf",
            (fun () ->
              Rng.von_mises
                (host_of Nx.float64 [| 2 |] [| 0.; Float.infinity |])
              |> ignore),
            "Nx.Rng.von_mises: k at [1] is inf, not in [0, inf)" );
          ( "poisson's rate of 2^31",
            (fun () ->
              Rng.poisson (host_of Nx.float64 [| 2 |] [| 1.; 2147483648. |])
              |> ignore),
            "Nx.Rng.poisson: rate at [1] is 2147483648, not in [0, 2^31)" );
          ( "binomial's n of -2",
            (fun () ->
              Rng.binomial
                (host_of Nx.int32 [| 2 |] [| 3l; -2l |])
                (Nx.full Nx.float32 [| 2 |] 0.5)
              |> ignore),
            "Nx.Rng.binomial: n at [1] is -2, not in [0, inf)" );
          ( "binomial's p of 1.5",
            (fun () ->
              Rng.binomial
                (Nx.full Nx.int32 [| 2 |] 3l)
                (host_of Nx.float32 [| 2 |] [| 0.5; 1.5 |])
              |> ignore),
            "Nx.Rng.binomial: p at [1] is 1.5, not in [0, 1]" );
        ]
        (fun (_, f, want) -> equal string want (message f));
      (let on xs = Nx.place S2.on (host_of Nx.float32 [| 2 |] xs) in
       (* The draw returns; the wait on its set raises. *)
       let waits x () = Nx.sync x in
       let good = on [| 0.5; 0.5 |] in
       cases "a draw on another set checks its parameters at the next wait"
         ~id:(fun (name, _, _) -> name)
         [
           ( "bernoulli",
             (fun () -> waits (Rng.bernoulli (on [| 0.5; 2. |]))),
             "Nx.Rng.bernoulli: p at [1] is 2, not in [0, 1]" );
           ( "gamma",
             (fun () -> waits (Rng.gamma (on [| 1.; 0. |]))),
             "Nx.Rng.gamma: a at [1] is 0, not in (0, inf)" );
           ( "beta",
             (fun () -> waits (Rng.beta good (on [| -1.; 1. |]))),
             "Nx.Rng.beta: b at [0] is -1, not in (0, inf)" );
           ( "von_mises",
             (fun () -> waits (Rng.von_mises (on [| Float.nan; 1. |]))),
             "Nx.Rng.von_mises: k at [0] is nan, not in [0, inf)" );
           ( "poisson",
             (fun () -> waits (Rng.poisson (on [| 1.; -3. |]))),
             "Nx.Rng.poisson: rate at [1] is -3, not in [0, 2^31)" );
           ( "binomial",
             (fun () ->
               let n = host_of Nx.int32 [| 2 |] [| -1l; 2l |] in
               let n = Nx.place S2.on n in
               waits (Rng.binomial n good)),
             "Nx.Rng.binomial: n at [0] is -1, not in [0, inf)" );
           ( "truncated_normal",
             (fun () ->
               waits (Rng.truncated_normal good (on [| 1.; Float.nan |]))),
             "Nx.Rng.truncated_normal: upper at [1] is nan, not in [-inf, inf]"
           );
           ( "dirichlet",
             (fun () -> waits (Rng.dirichlet (on [| 1.; -2. |]))),
             "Nx.Rng.dirichlet: a at [1] is -2, not in (0, inf)" );
           ( "categorical",
             (fun () -> waits (Rng.categorical (on [| 0.; Float.infinity |]))),
             "Nx.Rng.categorical: the largest logit at [] is inf, not in \
              (-inf, inf)" );
         ]
         (fun (_, draw, want) ->
           let wait = draw () in
           equal string want (message wait)));
      test "under an interpretation a parameter's check is a Check operation"
        (fun () ->
          let seen = ref [] in
          let observe _ ~by op =
            seen := Nx.Prim.name op :: !seen;
            Nx.Prim.eval ~by op
          in
          let p = host_of Nx.float32 [| 2 |] [| 0.5; 2. |] in
          raises_match
            (Exn.invalid_arg
               ~sub:"Nx.Rng.bernoulli: p at [1] is 2, not in [0, 1]") (fun () ->
              Nx.Prim.interpret ~name:"test.ops" Extent observe (fun _ ->
                  Nx.sync (Rng.bernoulli p)));
          mem string "Check" !seen);
    ]

let names =
  group "names"
    [
      test "every operation a sampler makes reaches a rule as the sampler"
        (fun () ->
          each_sampler (fun by keying _ make under ->
              let draw = make ~dead:false in
              equal
                ~msg:(by ^ ", " ^ keying)
                (list string) [ by ]
                (observed_names (fun () -> under draw))));
      test "a dead first operand names the sampler" (fun () ->
          each_sampler (fun by keying operands make under ->
              if operands > 0 then
                let draw = make ~dead:true in
                let want = by ^ ": " ^ !killed ^ " was donated" in
                raises
                  ~msg:(by ^ ", " ^ keying)
                  (Invalid_argument want)
                  (fun () -> under draw)));
    ]

let bits_group =
  group "bits"
    [
      prop "bits are split_batch's words in order"
        (Gen.pair keys
           (Gen.frequency
              [
                (1, Gen.constant ~pp:Format.pp_print_int 0);
                (3, Gen.int_range 1 9);
              ]))
        (fun (k, n) ->
          cover "odd" (n mod 2 = 1);
          cover "none" (n = 0);
          let blocks = words (Rng.split_batch ~n:(((n + 1) / 2) + 1) k) in
          equal (array int32) (Array.sub blocks 0 n)
            (read (Rng.bits ~key:k [| n |])));
    ]

let uniform_group =
  group "uniform"
    [
      prop "a narrow float uniform is the low p bits of bits, scaled"
        (Gen.pair keys
           (Gen.of_list
              ~pp:(fun ppf (dt, _) -> pp_dtype ppf dt)
              (List.filter (fun (_, p) -> p <= 24) float_dtypes)))
        (fun (k, (F dt, p)) ->
          let want = Array.map (low_bits p) (read (Rng.bits ~key:k [| 64 |])) in
          equal (array float_exact) want (read (Rng.uniform ~key:k dt [| 64 |])));
      prop "float64 uniform is 53 bits of each block, scaled" keys (fun k ->
          let ws = words (Rng.split_batch ~n:64 k) in
          let want =
            Array.init 64 (fun i ->
                Float.ldexp (Int64.to_float (bits53 ws i)) (-53))
          in
          equal (array float_exact) want
            (read (Rng.uniform ~key:k Nx.float64 [| 64 |])));
      (* Each dtype's draws are multiples of 2^-p in [0, 1), and their empirical
         CDF is the uniform one on those multiples, within DKW's bound. A bit
         missing or biased below the top few moves that CDF by less than the
         bound: the two laws above, which read every bit, catch it. *)
      prop ~count:2
        "uniform draws are equally likely multiples of 2^-p in [0, 1)" keys
        (fun k ->
          List.iter
            (fun (F dt, p) ->
              let msg = A.Dtype.name dt in
              let xs = read (Rng.uniform ~key:k dt [| n |]) in
              Array.iter
                (fun x ->
                  let scaled = Float.ldexp x p in
                  let whole = Float.equal scaled (Float.round scaled) in
                  if not (x >= 0. && x < 1. && whole) then
                    failf "%s: %h is not a multiple of 2^-%d in [0, 1)" msg x p)
                xs;
              let step = Float.ldexp 1. (-p) in
              dkw ~msg ~below:Fun.id ~through:(fun x -> x +. step) xs)
            float_dtypes);
    ]

let normal_group =
  group "normal"
    [
      (* Draws 2q and 2q + 1 are r cos θ and r sin θ, r = √(-2 log u1) and θ =
         2π u2, of the uniform draws u1 = 2q and u2 = 2q + 1 at the compute
         dtype, u1 floored at 2^-p. At float64 they lie within 2^-46 of the
         transform computed here, 8 ulps of the radius's bound √(-2 log 2^-53) <
         9. At float32, by nx.mli's bounds: log within 1 ulp and a correctly
         rounded sqrt hold r, at most √(2 · 16.64) = 5.77, within 1.25 · 2^-23
         of itself; 2π and the angle's product round twice, 7.5e-7; cos and sin
         lie within 2 ulps, 3e-7; the product rounds by 3.4e-7. In all 5.77
         (7.5e-7 + 3e-7) + 5.77 · 1.25 · 2^-23 + 3.4e-7 = 7.3e-6, below
         2^-17. *)
      prop "normal is the Box-Muller transform of uniform pairs"
        (Gen.pair keys wide) (fun (k, F dt) ->
          let wide64 = (A.Dtype.float_format dt).fraction_bits = 52 in
          let p, bound = if wide64 then (53, 0x1p-46) else (24, 0x1p-17) in
          let u = read (Rng.uniform ~key:k dt [| 64 |]) in
          let want =
            Array.init 64 (fun j ->
                let q = j / 2 * 2 in
                let u1 = Float.max u.(q) (Float.ldexp 1. (-p)) in
                let r = sqrt (-2. *. log u1) in
                let angle = 2. *. Float.pi *. u.(q + 1) in
                if j mod 2 = 0 then r *. cos angle else r *. sin angle)
          in
          equal
            (array (float bound))
            want
            (read (Rng.normal ~key:k dt [| 64 |])));
      prop ~count:2 "normal draws are finite and follow the normal CDF" keys
        (fun k ->
          List.iter
            (fun (F dt, slack) ->
              let msg = A.Dtype.name dt in
              let xs = read (Rng.normal ~key:k dt [| n |]) in
              Array.iter
                (fun x ->
                  if not (Float.is_finite x) then failf "%s: draw %g" msg x)
                xs;
              let cdf x = 0.5 *. Float.erfc (-.x /. Float.sqrt 2.) in
              dkw ~msg ~slack ~below:cdf ~through:cdf xs)
            [ (F Nx.float32, float32_slack); (F Nx.float64, 0.) ]);
    ]

let exponential_group =
  group "exponential"
    [
      (* Key 443's float32 uniform draw is 0 at index 646, where the exponential
         is -log 1: +0, never -0. *)
      test "exponential of a zero uniform draw is +0" (fun () ->
          let k = Rng.key 443 in
          equal float_exact 0.
            (read (Rng.uniform ~key:k Nx.float32 [| 4096 |])).(646);
          let x = (read (Rng.exponential ~key:k Nx.float32 [| 4096 |])).(646) in
          equal (pair float_exact bool) (0., false) (x, Float.sign_bit x));
      (* nx.mli's log is within 1 ulp at float32: draw j lies within 1.5 ulps of
         -log (1 - u) computed here in float64, whose own error is below 2^-50
         of it. Key 443 holds the draw of u = 0. *)
      prop "float32 exponential draw j is -log (1 - u), u uniform's draw j"
        ~examples:[ Rng.key 443 ]
        keys
        (fun k ->
          let us = read (Rng.uniform ~key:k Nx.float32 [| 1024 |]) in
          let xs = read (Rng.exponential ~key:k Nx.float32 [| 1024 |]) in
          Array.iteri
            (fun j x ->
              let r = -.log (1. -. us.(j)) in
              let bound =
                (1.5 *. ulp_at 0x1p-23 r) +. (Float.abs r *. 0x1p-50)
              in
              if not (Float.abs (x -. r) <= bound) then
                failf "draw %d is %h, not within %h of -log (1 - %h) = %h" j x
                  bound us.(j) r)
            xs);
      (* At float64 nx.mli's log is within 2 ulps, and so is the reference, [0 -
         log (1 - u)] taken by nx's own operations: draw j lies within 4 floats
         of it. *)
      prop "float64 exponential draw j is -log (1 - u), u uniform's draw j" keys
        (fun k ->
          let m = 1024 in
          let u = Rng.uniform ~key:k Nx.float64 [| m |] in
          let one_less = Nx.sub (Nx.ones Nx.float64 [| m |]) u in
          let r =
            read (Nx.sub (Nx.zeros Nx.float64 [| m |]) (Nx.log one_less))
          in
          let xs = read (Rng.exponential ~key:k Nx.float64 [| m |]) in
          Array.iteri
            (fun j x ->
              at_most
                ~msg:(Printf.sprintf "draw %d" j)
                float_exact ~than:4.
                (Nx_support.ulps Nx.float64 r.(j) x))
            xs);
      prop ~count:2
        "exponential draws are finite, never negative and follow 1 - e^-x" keys
        (fun k ->
          List.iter
            (fun (F dt, slack) ->
              let msg = A.Dtype.name dt in
              let xs = read (Rng.exponential ~key:k dt [| n |]) in
              Array.iter
                (fun x ->
                  if not (x >= 0. && Float.is_finite x && not (Float.sign_bit x))
                  then failf "%s: draw %g" msg x)
                xs;
              let cdf x = -.Float.expm1 (-.x) in
              dkw ~msg ~slack ~below:cdf ~through:cdf xs)
            [ (F Nx.float32, float32_slack); (F Nx.float64, 0.) ]);
    ]

let gumbel_group =
  group "gumbel"
    [
      (* Added to logits, the argmax of Gumbel draws draws from the distribution
         they describe: the Gumbel-max identity, which follows from this
         distribution and the draws' independence. *)
      prop ~count:2 "gumbel draws are finite and follow exp (-exp (-x))" keys
        (fun k ->
          List.iter
            (fun (F dt, slack) ->
              let msg = A.Dtype.name dt in
              let xs = read (Rng.gumbel ~key:k dt [| n |]) in
              Array.iter
                (fun x ->
                  if not (Float.is_finite x) then failf "%s: draw %g" msg x)
                xs;
              let cdf x = Float.exp (-.Float.exp (-.x)) in
              dkw ~msg ~slack ~below:cdf ~through:cdf xs)
            [ (F Nx.float32, float32_slack); (F Nx.float64, 0.) ]);
    ]

let randint_group =
  group "randint"
    [
      (* As uint64, bounds whose bits are the int64 bounds' with the top bit
         flipped keep their order and their difference, so draw j is the int64
         draw's with the top bit flipped. The whole of uint64 is the range a
         signed reading would fold; it and the whole of int64 run as
         examples. *)
      prop "randint is the 128-bit multiply-shift of blocks 2j and 2j + 1"
        ~examples:
          [
            (Rng.key 7, (Int64.min_int, Int64.max_int), 16, false);
            (Rng.key 7, (Int64.min_int, Int64.max_int), 16, true);
          ]
        (Gen.quad keys ranges64 (Gen.int_range 0 64) Gen.bool)
        (fun (k, (low, high), n, unsigned) ->
          let r = Int64.sub high low in
          let whole = low = Int64.min_int && high = Int64.max_int in
          cover "a width of 1" (r = 1L);
          cover "a power of two" (r > 1L && Int64.logand r (Int64.pred r) = 0L);
          cover "the whole of int64" (whole && not unsigned);
          cover "the whole of uint64" (whole && unsigned);
          let ws = words (Rng.split_batch ~n:(max 1 (2 * n)) k) in
          let flip v = if unsigned then Int64.logxor v Int64.min_int else v in
          let want = Array.init n (fun j -> flip (below64 ws ~low ~high j)) in
          let draw (type s) (dt : (int64, s) A.Dtype.t) =
            let b v = host_of dt [| n |] (Array.make n (flip v)) in
            read (Rng.randint ~key:k ~low:(b low) (b high))
          in
          equal (array int64) want
            (if unsigned then draw Nx.uint64 else draw Nx.int64));
      prop "an int32 randint draws as int64 does"
        (Gen.triple keys ranges (Gen.int_range 0 64))
        (fun (k, (low, high), n) ->
          let b dt v = host_of dt [| n |] (Array.make n v) in
          let wide =
            read
              (Rng.randint ~key:k
                 ~low:(b Nx.int64 (Int64.of_int low))
                 (b Nx.int64 (Int64.of_int high)))
          in
          equal (array int32)
            (Array.map Int64.to_int32 wide)
            (read
               (Rng.randint ~key:k
                  ~low:(b Nx.int32 (Int32.of_int low))
                  (b Nx.int32 (Int32.of_int high)))));
      prop "a range of 2^k is the top k bits of block 2j"
        (Gen.pair keys (Gen.int_range 0 63))
        (fun (k, bits) ->
          let n = 16 in
          let ws = words (Rng.split_batch ~n:(2 * n) k) in
          let b v = host_of Nx.int64 [| n |] (Array.make n v) in
          let low = Int64.min_int in
          let high = Int64.add low (Int64.shift_left 1L bits) in
          let want =
            Array.init n (fun j ->
                if bits = 0 then low
                else
                  Int64.add low
                    (Int64.shift_right_logical (block ws (2 * j)) (64 - bits)))
          in
          equal (array int64) want
            (read (Rng.randint ~key:k ~low:(b low) (b high))));
      prop "each element draws from its own bounds"
        (Gen.pair keys (Gen.array ~size:(Gen.int_range 0 16) ranges64))
        (fun (k, rs) ->
          let n = Array.length rs in
          let lows = host_of Nx.int64 [| n |] (Array.map fst rs) in
          let highs = host_of Nx.int64 [| n |] (Array.map snd rs) in
          let each =
            Array.mapi
              (fun j (low, high) ->
                let b v = host_of Nx.int64 [| n |] (Array.make n v) in
                (read (Rng.randint ~key:k ~low:(b low) (b high))).(j))
              rs
          in
          equal (array int64) each (read (Rng.randint ~key:k ~low:lows highs)));
      prop "randint without low draws from 0"
        (Gen.triple keys ranges (Gen.int_range 0 16))
        (fun (k, (_, high), n) ->
          let high = max 1 high in
          let h = host_of Nx.int32 [| n |] (Array.make n (Int32.of_int high)) in
          equal (array int32)
            (read (Rng.randint ~key:k ~low:(Nx.zeros_like h) h))
            (read (Rng.randint ~key:k h)));
      prop "randint draws inside its bounds at every integer dtype"
        (Gen.pair keys integer_dtypes) (fun (k, I (dt, compare)) ->
          let lo = A.Dtype.min_value dt and hi = A.Dtype.max_value dt in
          let n = 64 in
          let low = host_of dt [| n |] (Array.make n lo) in
          let high = host_of dt [| n |] (Array.make n hi) in
          let xs = read (Rng.randint ~key:k ~low high) in
          Array.iter
            (fun x ->
              if compare x lo < 0 || compare x hi >= 0 then
                let pp = A.Dtype.pp_value dt in
                failf "%s: the draw %a outside [%a, %a)" (A.Dtype.name dt) pp x
                  pp lo pp hi)
            xs);
      test "randint refuses a float dtype" (fun () ->
          equal string "Nx.Rng.randint: float32 is not an integer dtype"
            (message (fun () -> Rng.randint (Nx.full Nx.float32 [| 1 |] 1.))));
    ]

let bernoulli_group =
  group "bernoulli"
    [
      (* The probability follows from uniform's: each multiple of 2^-53 below p
         rounded up is one of its equally likely draws. *)
      prop
        "bernoulli is true where uniform's float64 draw is below p rounded up"
        (Gen.triple keys wide
           (Gen.array ~size:(Gen.int_range 0 64) probabilities))
        (fun (k, F dt, ps) ->
          let ps = Array.map (A.Dtype.of_float dt) ps in
          let p = host_of dt [| Array.length ps |] ps in
          let us = read (Rng.uniform ~key:k Nx.float64 [| Array.length ps |]) in
          let up p = Float.ldexp (Float.ceil (Float.ldexp p 53)) (-53) in
          let want = Array.mapi (fun j p -> us.(j) < up p) ps in
          equal (array bool) want (read (Rng.bernoulli ~key:k p)));
    ]

let gamma_group =
  group "gamma"
    [
      (* The CDF the gamma law checks against, to 10^-8 of mpmath's values at 40
         digits. *)
      cases "gamma's CDF is the regularized lower incomplete gamma"
        ~id:(fun (a, x, _) -> Printf.sprintf "P(%g, %g)" a x)
        [
          (0.01, 1e-30, 0.50404727285999545286);
          (0.01, 0.5, 0.99437324380603281585);
          (0.01, 3., 0.99986702864342984452);
          (0.25, 0.1, 0.60833884572896606698);
          (1., 1., 0.6321205588285576784);
          (2.5, 2., 0.45058404864721976739);
          (30., 25., 0.1821039159774551098);
          (30., 40., 0.95677131784826443307);
          (1e6, 999000., 0.15865521357430365246);
          (1e6, 1001500., 0.93313889576410223751);
        ]
        (fun (a, x, want) ->
          at_most float_exact ~than:1e-8 (gap (gamma_p a x (log x)) want));
      (* Every row draws on every run. The CDF's own error is within 10^-8 (the
         rows above), and ten rounds leave one element in about 10^13 to the
         fallback. *)
      prop ~count:1 "gamma draws follow the gamma's CDF and Laplace transform"
        keys (fun k ->
          List.iter
            (fun (F dt) ->
              List.iter
                (fun a ->
                  let a = at dt a in
                  let msg = Printf.sprintf "%s, a = %h" (A.Dtype.name dt) a in
                  let xs = read (Rng.gamma ~key:k (full dt a)) in
                  Array.iter
                    (fun x ->
                      if not (x >= 0. && Float.is_finite x) then
                        failf "%s: draw %g" msg x)
                    xs;
                  gamma_laplace ~msg a xs;
                  let below, through = gamma_ends ~bits:(A.Dtype.bits dt) a in
                  dkw ~msg ~slack:(fallbacks +. 1e-8) ~below ~through xs)
                [ Least; V 1e-30; V 0.01; V 0.25; V 1.; V 2.5; V 30.; V 1e6 ])
            [ F Nx.float32; F Nx.float64 ]);
    ]

let beta_group =
  group "beta"
    [
      (* beta's draw j is x = 1 / (1 + exp d), d = log G(b) - log G(a), for the
         gammas 2j and 2j + 1 its key draws from a and b interleaved. d is a sum
         of logarithms, each rounded, so its error is a few ulps of their
         magnitudes, and x moves by x (1 - x) per unit of d: the draw lies
         within 16 ε x (1 - x) (2 + |log G(a)| + |log G(b)|), plus 4 ulps for
         the exponential, the sum, the quotient and the reference's own two
         roundings, of the gammas' ratio formed in float64 from their draws. *)
      prop ~count:few "beta is the gammas' ratio"
        (Gen.pair keys
           (Gen.of_list
              ~pp:(fun ppf (a, b) -> Format.fprintf ppf "(%g, %g)" a b)
              [ (0.5, 0.5); (0.3, 4.); (2., 3.); (9., 0.7); (40., 25.) ]))
        (fun (k, (a, b)) ->
          let ab = Array.init (2 * n) (fun i -> if i mod 2 = 0 then a else b) in
          let g = read (Rng.gamma ~key:k (host_of Nx.float64 [| 2 * n |] ab)) in
          let ga = Array.init n (fun i -> g.(2 * i)) in
          let gb = Array.init n (fun i -> g.((2 * i) + 1)) in
          let xs =
            read (Rng.beta ~key:k (full Nx.float64 a) (full Nx.float64 b))
          in
          (* The error of each draw as a fraction of its bound, each draw and
             its reference inside (0, 1). *)
          let share i x =
            let r = ga.(i) /. (ga.(i) +. gb.(i)) in
            if not (x > 0. && x < 1. && r > 0. && r < 1.) then
              failf "draw %d is %h, its gammas' ratio %h" i x r;
            let logs = 2. +. Float.abs (log ga.(i)) +. Float.abs (log gb.(i)) in
            let bound =
              (16. *. epsilon_float *. r *. (1. -. r) *. logs)
              +. (4. *. (Float.succ r -. r))
            in
            gap x r /. bound
          in
          let worst = ref 0. in
          Array.iteri (fun i x -> worst := Float.max !worst (share i x)) xs;
          at_most float_exact ~than:1. !worst);
      (* Beta(a, b) has mean a / (a + b) and variance a b / ((a + b)² (a + b +
         1)), its draws in (0, 1): Bernstein's bound holds their mean, widened
         by three gamma fallbacks. At the least positive concentrations both
         gammas underflow and a draw is the least positive value or the largest
         below 1, each with probability 1/2, from the logarithms of their
         shifts. *)
      prop ~count:2 "beta draws lie in (0, 1) with mean a / (a + b)" keys
        (fun k ->
          List.iter
            (fun (F dt) ->
              List.iter
                (fun (a, b) ->
                  let a = at dt a and b = at dt b in
                  let msg =
                    Printf.sprintf "%s, (%h, %h)" (A.Dtype.name dt) a b
                  in
                  let xs = read (Rng.beta ~key:k (full dt a) (full dt b)) in
                  Array.iter
                    (fun x ->
                      if not (x > 0. && x < 1.) then failf "%s: draw %h" msg x)
                    xs;
                  let s = a +. b in
                  let var = a /. s *. (b /. s) /. (s +. 1.) in
                  bernstein ~msg ~slack:fallbacks ~var ~range:1. (a /. s) xs)
                [
                  (Least, Least);
                  (V 0.01, V 0.01);
                  (V 0.5, V 0.5);
                  (V 2., V 3.);
                  (V 1e-3, V 1e3);
                  (V 1e6, V 1e6);
                ])
            [ F Nx.float32; F Nx.float64 ]);
      (* At float32 about one Beta(4.5, 0.5) draw in 1800 lay within half an ulp
         of 1, and rounded to it: each draw lies inside (0, 1), as does each of
         its mirror Beta(0.5, 4.5), at every narrow format too, whose draws
         round to 1 far more often. *)
      prop ~count:3 "beta never draws 0 or 1" keys (fun k ->
          List.iter
            (fun (F dt) ->
              let xs = read (Rng.beta ~key:k (full dt 4.5) (full dt 0.5)) in
              let ys = read (Rng.beta ~key:k (full dt 0.5) (full dt 4.5)) in
              Array.iter
                (fun x ->
                  if not (x > 0. && x < 1.) then
                    failf "%s: draw %h" (A.Dtype.name dt) x)
                (Array.append xs ys))
            (F Nx.float32 :: narrow_dtypes));
      test "beta over parameters that both broadcast is beta over their join"
        (fun () ->
          let a = host_of Nx.float64 [| 2; 1 |] [| 0.5; 4. |] in
          let b = host_of Nx.float64 [| 1; 3 |] [| 1.; 2.; 9. |] in
          let k = Rng.key 309 in
          equal (array float_exact)
            (read
               (Rng.beta ~key:k
                  (Nx.broadcast_to [| 2; 3 |] a)
                  (Nx.broadcast_to [| 2; 3 |] b)))
            (read (Rng.beta ~key:k a b)));
    ]

let von_mises_group =
  group "von_mises"
    [
      (* E cos θ = I1(κ) / I0(κ), E cos 2θ = I2(κ) / I0(κ) and E sin θ = 0, so
         cos θ has variance (1 + I2/I0) / 2 - (I1/I0)² and sin θ (1 - I2/I0) /
         2, each value within 2 of its mean: Bernstein's bound holds both means,
         widened by three envelope draws. The variances take 10^-12 for the
         series' error. π is the dtype's, which at float32 lies above
         float64's. *)
      (* At 2^20 draws Bernstein's bound on E cos θ at κ = 2 is 0.0032, so a
         concentration 5% off, which moves E cos θ by 0.016, fails every run.
         Six envelope draws widen it: seven come with probability below
         10^-26. *)
      prop ~count:1 "von_mises' E cos θ resolves a concentration 5% off" keys
        (fun k ->
          let m = 1 lsl 20 in
          let kappa = host_of Nx.float64 [| m |] (Array.make m 2.) in
          let xs = read (Rng.von_mises ~key:k kappa) in
          let i0 = bessel 0 2. in
          let i1 = bessel 1 2. /. i0 and i2 = bessel 2 2. /. i0 in
          bernstein
            ~slack:(12. /. Float.of_int m)
            ~var:(((1. +. i2) /. 2.) -. (i1 *. i1) +. 1e-12)
            ~range:2. i1 (Array.map cos xs));
      prop ~count:2 "von_mises draws lie in [-π, π] with E cos = I1/I0" keys
        (fun k ->
          List.iter
            (fun (F dt) ->
              List.iter
                (fun kappa ->
                  let kappa = at dt kappa in
                  let msg =
                    Printf.sprintf "%s, k = %h" (A.Dtype.name dt) kappa
                  in
                  let xs = read (Rng.von_mises ~key:k (full dt kappa)) in
                  let pi = A.Dtype.of_float dt Float.pi in
                  Array.iter
                    (fun x ->
                      if not (x >= -.pi && x <= pi) then
                        failf "%s: draw %h" msg x)
                    xs;
                  let i0 = bessel 0 kappa in
                  let i1 = bessel 1 kappa /. i0 and i2 = bessel 2 kappa /. i0 in
                  let slack = 2. *. fallbacks in
                  bernstein ~msg ~slack
                    ~var:(((1. +. i2) /. 2.) -. (i1 *. i1) +. 1e-12)
                    ~range:2. i1 (Array.map cos xs);
                  bernstein ~msg ~slack
                    ~var:(((1. -. i2) /. 2.) +. 1e-12)
                    ~range:2. 0. (Array.map sin xs))
                [ V 0.; Least; V 1e-8; V 0.5; V 1.; V 2.; V 50. ])
            [ F Nx.float32; F Nx.float64 ]);
      prop "von_mises of a huge concentration stays in [-π, π]"
        (Gen.pair keys wide) (fun (k, F dt) ->
          let xs = read (Rng.von_mises ~key:k (full dt 1e30)) in
          let pi = A.Dtype.of_float dt Float.pi in
          Array.iter
            (fun x -> if not (x >= -.pi && x <= pi) then failf "draw %h" x)
            xs);
    ]

let poisson_group =
  group "poisson"
    [
      (* Counts follow the Poisson CDF within DKW's bound, widened by three
         fallback counts. A count shifted by one moves the CDF by the largest
         pmf: 0.125 at rate 10 and 0.065 at 37, past the bound, but 0.013 at
         1000. *)
      prop ~count:2 "poisson counts follow the Poisson CDF" keys (fun k ->
          let check (F dt) l =
            let msg = Printf.sprintf "%s, rate %h" (A.Dtype.name dt) l in
            let xs =
              read (Rng.poisson ~key:k (full dt l)) |> Array.map Int32.to_float
            in
            counts_follow ~msg ~slack:fallbacks (poisson_cdf l) xs
          in
          List.iter (check (F Nx.float64))
            [
              Float.ldexp 1. (-1074); 1e-3; 0.5; 4.; 9.99; 10.; 37.; 1000.; 1e6;
            ];
          List.iter (check (F Nx.float32)) [ 10.; 37.; 1000. ]);
      prop "poisson of rate 0 is 0" (Gen.triple keys floats shapes)
        (fun (k, (F dt, _), s) ->
          let rate = host_of dt s (Array.make (numel s) 0.) in
          equal (array int32)
            (Array.make (numel s) 0l)
            (read (Rng.poisson ~key:k rate)));
      prop "poisson near int32's bound counts within [0, 2^31)"
        (Gen.pair keys (floats_of [ 2147483647.; 2147400000. ]))
        (fun (k, l) ->
          let rate = host_of Nx.float64 [| 64 |] (Array.make 64 l) in
          let xs = read (Rng.poisson ~key:k rate) in
          Array.iter (fun x -> if x < 0l then failf "count %ld" x) xs);
      (* A narrow float's largest finite value is a rate like any other: the
         domain is checked at the compute dtype, where 2^31 is a value. *)
      cases "narrow rates"
        ~id:(fun (n, _) -> "poisson accepts " ^ n ^ "'s largest rate")
        [
          ( "float4_e2m1fn",
            fun () -> Rng.poisson (host_of Nx.float4_e2m1fn [| 1 |] [| 6. |]) );
          ( "float8_e4m3fn",
            fun () -> Rng.poisson (host_of Nx.float8_e4m3fn [| 1 |] [| 448. |])
          );
          ( "float8_e5m2",
            fun () -> Rng.poisson (host_of Nx.float8_e5m2 [| 1 |] [| 57344. |])
          );
        ]
        (fun (_, f) -> equal int 1 (Array.length (read (f ()))));
    ]

let binomial_group =
  group "binomial"
    [
      (* Counts lie in [0, n] and follow the binomial CDF within DKW's bound,
         widened by three fallback counts; p of 0 or 1 gives 0 or n. A count
         shifted by one moves the CDF by the largest pmf: 0.27 at (10, 0.3),
         0.08 at (100, 0.5) and 0.042 at (1000, 0.9), past the bound. *)
      prop ~count:1 "binomial counts follow the binomial CDF" keys (fun k ->
          let check (F dt) (t, p) =
            let p = A.Dtype.of_float dt p in
            let msg = Printf.sprintf "%s, (%d, %h)" (A.Dtype.name dt) t p in
            let count =
              host_of Nx.int32 [| n |] (Array.make n (Int32.of_int t))
            in
            let xs =
              read (Rng.binomial ~key:k count (full dt p))
              |> Array.map Int32.to_float
            in
            let tf = Float.of_int t in
            Array.iter
              (fun x -> if x < 0. || x > tf then failf "%s: count %g" msg x)
              xs;
            if p = 0. || p = 1. then
              equal ~msg (array float_exact) (Array.make n (tf *. p)) xs
            else counts_follow ~msg ~slack:fallbacks (binomial_cdf t p) xs
          in
          List.iter (check (F Nx.float64))
            [
              (0, 0.5);
              (7, 0.);
              (7, 1.);
              (1, 0.3);
              (10, 0.3);
              (100, 0.5);
              (1000, 0.9);
              (0x7FFF_FFFF, 1e-12);
              (0x7FFF_FFFF, 0.5);
              (40, Float.ldexp 1. (-1074));
            ];
          List.iter (check (F Nx.float32)) [ (100, 0.5); (1000, 0.9) ]);
      test
        "binomial over parameters that both broadcast is binomial over their \
         join" (fun () ->
          let t = host_of Nx.int32 [| 2; 1 |] [| 5l; 400l |] in
          let p = host_of Nx.float64 [| 1; 3 |] [| 0.1; 0.5; 0.95 |] in
          let k = Rng.key 310 in
          equal (array int32)
            (read
               (Rng.binomial ~key:k
                  (Nx.broadcast_to [| 2; 3 |] t)
                  (Nx.broadcast_to [| 2; 3 |] p)))
            (read (Rng.binomial ~key:k t p)));
    ]

let truncated_normal_group =
  group "truncated_normal"
    [
      prop "truncated_normal draws lie in their interval"
        (Gen.triple keys floats
           (Gen.of_list ~pp:pp_bounds
              [
                (Float.neg_infinity, Float.infinity);
                (-1., 2.);
                (2., -1.);
                (0.5, 0.5);
                (40., Float.infinity);
                (Float.neg_infinity, -40.);
                (30., 30.5);
              ]))
        (fun (k, (F dt, _), (a, b)) ->
          let a = A.Dtype.of_float dt a and b = A.Dtype.of_float dt b in
          let lo = Float.min a b and hi = Float.max a b in
          let xs =
            read
              (Rng.truncated_normal ~key:k (host_of dt [||] [| a |])
                 (host_of dt [| n |] (Array.make n b)))
          in
          Array.iter
            (fun x -> if not (x >= lo && x <= hi) then failf "draw %h" x)
            xs);
      (* Each interval's draws follow the conditioned normal's CDF within DKW's
         bound, on both sides and far out, where float32's masses underflow. At
         float32 a draw lies within 8 ulps of the exact solution (nx.mli's 6ε
         and 2 ulps), which moves the CDF by at most 2^-20 |x| f(x), below 2^-8
         at these intervals' largest |x| f(x), 1600 at [-40, -38]; at float64
         below 10^-10, which also bounds the reference's error. *)
      prop ~count:2 "truncated_normal draws follow the conditioned normal CDF"
        keys (fun k ->
          List.iter
            (fun (F dt, slack) ->
              List.iter
                (fun (a, b) ->
                  let msg =
                    Format.asprintf "%s, %a" (A.Dtype.name dt) pp_bounds (a, b)
                  in
                  let bound v = host_of dt [| n |] (Array.make n v) in
                  let xs =
                    read (Rng.truncated_normal ~key:k (bound a) (bound b))
                  in
                  let lo = Float.min a b and hi = Float.max a b in
                  Array.iter
                    (fun x ->
                      if not (x >= lo && x <= hi) then failf "%s: draw %h" msg x)
                    xs;
                  let cdf = truncated lo hi in
                  dkw ~msg ~slack ~below:cdf ~through:cdf xs)
                intervals)
            [ (F Nx.float32, 0x1p-8); (F Nx.float64, 1e-10) ]);
      (* A draw against the quantile of its own uniform [u], floored at 2^-p,
         found by bisection on the smaller of the masses below and above it,
         which keep their relative precision in float64, and rounded to the
         dtype: within [draw_ulps] ulps of a value within 6 ε of it. *)
      (* The examples run every interval at both dtypes on each run. Key
         443's float32 draw 646 is u = 0, floored, and key 3635's draw 530 is
         u = 1 - 2^-24, the largest: both ends of the inversion. *)
      (let bounds =
         [
           (Float.neg_infinity, Float.infinity);
           (0., Float.infinity);
           (-1., 2.);
           (-0.5, 0.5);
           (2., 3.);
           (5., Float.infinity);
           (Float.neg_infinity, -6.);
           (15., 16.);
         ]
       in
       let at key dt = List.map (fun b -> (Rng.key key, dt, b)) bounds in
       prop ~count:40 "a truncated_normal draw inverts its uniform"
         ~examples:
           (at 443 (F Nx.float32) @ at 443 (F Nx.float64)
          @ at 3635 (F Nx.float32))
         (Gen.triple keys wide (Gen.of_list ~pp:pp_bounds bounds))
         (fun (k, F dt, (a, b)) ->
           let draws = 1024 in
           let full v = host_of dt [| draws |] (Array.make draws v) in
           let xs = read (Rng.truncated_normal ~key:k (full a) (full b)) in
           let f = A.Dtype.float_format dt in
           let eps = f.epsilon in
           let us = read (Rng.uniform ~key:k dt [| draws |]) in
           let us = Array.map (Float.max (0.5 *. eps)) us in
           let right u = ((1. -. u) *. above a) +. (u *. above b) in
           let left u = ((1. -. u) *. below a) +. (u *. below b) in
           (* A draw lies within 40 of 0, where the masses are below 2^-53. *)
           let quantile u =
             let lo = ref (Float.max (Float.min a b) (-40.)) in
             let hi = ref (Float.min (Float.max a b) 40.) in
             (* Whether [m] lies below the quantile. *)
             let short m =
               if right u < left u then above m > right u else below m < left u
             in
             let fin = ref false in
             while not !fin do
               let m = !lo +. ((!hi -. !lo) *. 0.5) in
               if m <= !lo || m >= !hi then fin := true
               else if short m then lo := m
               else hi := m
             done;
             !lo
           in
           let worst = ref 0 in
           Array.iteri
             (fun i x ->
               let r = A.Dtype.of_float dt (quantile us.(i)) in
               worst := Int.max !worst (ulps_past f ~w:(6. *. eps) r x))
             xs;
           at_most int ~than:(draw_ulps f) !worst));
      tails;
      cases
        "truncated_normal refuses a NaN bound and bounds that do not broadcast"
        ~id:(fun (name, _, _) -> name)
        [
          ( "a NaN bound",
            (fun () ->
              Rng.truncated_normal
                (host_of Nx.float64 [| 2 |] [| 0.; Float.nan |])
                (host_of Nx.float64 [||] [| 1. |])),
            "Nx.Rng.truncated_normal: lower at [1] is nan, not in [-inf, inf]"
          );
          ( "bounds that do not broadcast",
            (fun () ->
              Rng.truncated_normal
                (host_of Nx.float64 [| 2 |] [| 0.; 1. |])
                (host_of Nx.float64 [| 3 |] [| 1.; 2.; 3. |])),
            "Nx.Rng.truncated_normal: " );
        ]
        (fun (_, f, want) ->
          starts_with ~prefix:want (message (fun () -> ignore (f ()))));
    ]

let dirichlet_group =
  group "dirichlet"
    [
      (* Its integer row sums are the same in any order of addition, so the draw
         is the same over devices, its rows whole on each, split between them,
         cut along the last axis, or cut over one axis of a mesh and copied
         along the other. The tiny rows of 1025 terms and more hold a zero
         quotient in most cases. The example's float32 row of 1025 holds a
         subnormal quotient; float64's, in about 10% of its cases, are not
         claimed. *)
      prop ~count:50 "dirichlet has the host's bits at every placement"
        ~examples:[ dirichlet_case (Rng.key 0) (F Nx.float32) 3 1025 0 ]
        dirichlet_cases
        (fun (k, F dt, lens, us) ->
          let f = A.Dtype.float_format dt in
          let zero = ref false and subnormal = ref false in
          let at (type d) (whole : d Nx.Placement.t) (p : d Nx.Placement.t) a =
            read (Rng.dirichlet ~key:(Rng.place whole k) (Nx.place p a))
          in
          let mesh = Nx.Mesh.v S4.v [ ("x", 2); ("y", 2) ] in
          List.iter
            (fun len ->
              let a = dirichlet_rows dt len us in
              let whole = read (Rng.dirichlet ~key:k a) in
              if Array.exists (fun w -> w = 0.) whole then zero := true;
              if Array.exists (fun w -> w > 0. && w < f.min_normal) whole then
                subnormal := true;
              List.iter
                (fun (name, draw) ->
                  equal
                    ~msg:(Printf.sprintf "rows of %d, %s" len name)
                    (array int64) (float_bits whole)
                    (float_bits (draw a)))
                [
                  ("whole on each device", at S2.on S2.on);
                  ("split between devices", at S2.on (S2.split ~axis:0));
                  ("cut along the last axis", at S2.on (S2.split ~axis:1));
                  ( "cut over a mesh axis and copied along the other",
                    at S4.on (Nx.Placement.mesh mesh [ (1, [ "x" ]) ]) );
                ])
            lens;
          cover "a float narrower than float32" (f.fraction_bits < 23);
          cover "a zero quotient" !zero;
          cover "a subnormal quotient at a dtype drawn at float32"
            (f.fraction_bits < 52 && !subnormal));
      (* nx.mli's bound, before the rounding to the dtype: a row sums to 1
         within 4u, [u] the unit roundoff of the dtype the draw computes at, and
         its greatest element is at least (1 - 8u) / n. A narrower float rounds
         each element once more, by at most its unit roundoff of the rounded
         value, or half its least subnormal. *)
      prop
        "a dirichlet row's elements lie in [0, 1] and sum to 1 within 4u, the \
         greatest at least (1 - 8u) / n"
        dirichlet_cases (fun (k, F dt, lens, us) ->
          let f = A.Dtype.float_format dt in
          let narrow = f.fraction_bits < 23 in
          let u = if f.fraction_bits = 52 then 0x1p-53 else 0x1p-24 in
          let r x =
            if narrow then
              Float.max (f.epsilon /. 2. *. x) (f.min_normal *. f.epsilon /. 2.)
            else 0.
          in
          cover "a float narrower than float32" narrow;
          List.iter
            (fun len ->
              let xs = read (Rng.dirichlet ~key:k (dirichlet_rows dt len us)) in
              Array.iter
                (fun row ->
                  Array.iter
                    (fun x ->
                      if not (x >= 0. && x <= 1.) then failf "element %h" x)
                    row;
                  let slack = Array.fold_left (fun a x -> a +. r x) 0. row in
                  at_most float_exact
                    ~than:((4. *. u) +. slack)
                    (Float.abs (sum_less_one row));
                  let least = (1. -. (8. *. u)) /. Float.of_int len in
                  at_least float_exact
                    ~than:(least *. (1. -. (f.epsilon /. 2.)))
                    (Array.fold_left Float.max 0. row))
                (rows_of len xs))
            lens);
      (* At limbs from 9 bits to a row's own width, a row takes from one limb
         (rows of 1 and 2 at their own width) to 8 (rows past 1024 at 9 bits,
         float64), as rows too long to draw do. Each width keeps the draw's bits
         where its rows are cut and its bounds, and at the row's own width it is
         dirichlet's draw. At another, its divisor and the one at the row's own
         width are each within [2u + u/4] of the row's sum and a little more,
         and each quotient rounds by [u], or half the least subnormal: so the
         two draws are within [7u] of the larger of each pair of elements, and
         one least subnormal more. *)
      prop ~count:40
        "dirichlet at narrower limbs keeps its bits, its bounds and its draw"
        (dirichlet_cases_of [ F Nx.float32; F Nx.float64 ])
        (fun (k, F dt, lens, us) ->
          let f = A.Dtype.float_format dt in
          let u = f.epsilon /. 2. and eta = f.min_normal *. f.epsilon in
          List.iter
            (fun len ->
              let a = dirichlet_rows dt len us in
              let own = read (Rng.dirichlet ~key:k a) in
              (* A row's own width, [62 - ⌈log₂ n⌉]. *)
              let rec bits v = if v = 0 then 0 else 1 + bits (v lsr 1) in
              let most = 62 - bits (len - 1) in
              List.iter
                (fun w ->
                  let msg = Printf.sprintf "rows of %d at %d bits" len w in
                  let x = read (Rng.dirichlet_width w ~key:k a) in
                  let cut =
                    Rng.dirichlet_width w ~key:(Rng.place S2.on k)
                      (Nx.place (S2.split ~axis:1) a)
                  in
                  equal ~msg (array int64) (float_bits x)
                    (float_bits (read cut));
                  Array.iter
                    (fun row ->
                      Array.iter
                        (fun x ->
                          if not (x >= 0. && x <= 1.) then
                            failf "%s: element %h" msg x)
                        row;
                      at_most ~msg float_exact ~than:(4. *. u)
                        (Float.abs (sum_less_one row));
                      at_least ~msg float_exact
                        ~than:((1. -. (8. *. u)) /. Float.of_int len)
                        (Array.fold_left Float.max 0. row))
                    (rows_of len x);
                  if w = most then
                    equal ~msg:(msg ^ ", the row's own") (array int64)
                      (float_bits own) (float_bits x)
                  else
                    Array.iteri
                      (fun i y ->
                        at_most ~msg float_exact
                          ~than:((7. *. u *. Float.max x.(i) y) +. eta)
                          (gap x.(i) y))
                      own)
                (List.filter (fun w -> w <= most) [ 9; 10; 13; 21; most ]))
            lens;
          cover "float32" (f.fraction_bits = 23);
          cover "float64" (f.fraction_bits = 52));
      (* Component i of Dirichlet(a) has mean a_i / s and variance a_i (s - a_i)
         / (s² (s + 1)), s the concentrations' sum, its values in [0, 1]:
         Bernstein's bound holds each mean, widened by three gamma fallbacks. *)
      prop ~count:2 "dirichlet's component i has mean a_i / s" keys (fun key ->
          List.iter
            (fun a ->
              let k = Array.length a in
              let rows = n / k in
              let conc =
                host_of Nx.float64 [| rows; k |]
                  (Array.concat (List.init rows (fun _ -> a)))
              in
              let xs = rows_of k (read (Rng.dirichlet ~key conc)) in
              let s = Array.fold_left ( +. ) 0. a in
              Array.iteri
                (fun i ai ->
                  let msg = Printf.sprintf "component %d of %d" i k in
                  let var = ai *. (s -. ai) /. (s *. s *. (s +. 1.)) in
                  bernstein ~msg ~slack:fallbacks ~var ~range:1. (ai /. s)
                    (Array.map (fun row -> row.(i)) xs))
                a)
            [
              [| 1.; 1.; 1. |];
              [| 0.3; 2.; 5. |];
              [| 0.05; 0.05 |];
              [| 40.; 2. |];
            ]);
      (* Dirichlet draw j is gamma draw j of the same key, divided by its row's
         sum: each logarithm is rounded, so each element lies within a few ulps
         of the logarithms' magnitudes of the ratio formed in float64 from the
         gamma draws. *)
      prop ~count:few "dirichlet is the gammas' row ratios"
        (Gen.pair keys
           (Gen.of_list
              ~pp:(fun ppf a ->
                Format.fprintf ppf "[%s]"
                  (String.concat "; "
                     (Array.to_list (Array.map string_of_float a))))
              [ [| 0.5; 0.5 |]; [| 0.3; 4.; 2. |]; [| 9.; 0.7; 1.; 1. |] ]))
        (fun (key, a) ->
          let k = Array.length a in
          let conc =
            host_of Nx.float64 [| n; k |]
              (Array.concat (List.init n (fun _ -> a)))
          in
          let g = rows_of k (read (Rng.gamma ~key conc)) in
          let d = rows_of k (read (Rng.dirichlet ~key conc)) in
          let worst = ref 0. in
          Array.iteri
            (fun r row ->
              let sum = Array.fold_left ( +. ) 0. row in
              let logs =
                Array.fold_left
                  (fun m x -> Float.max m (Float.abs (log x)))
                  0. row
              in
              Array.iteri
                (fun i gi ->
                  let want = gi /. sum and x = d.(r).(i) in
                  if not (x >= 0. && x <= 1. && Float.is_finite want) then
                    failf "row %d, element %d is %h, its gammas' ratio %h" r i x
                      want;
                  let bound =
                    (16. *. epsilon_float *. want *. (2. +. (2. *. logs)))
                    +. (4. *. (Float.succ want -. want))
                  in
                  worst := Float.max !worst (gap x want /. bound))
                row)
            g;
          at_most float_exact ~than:1. !worst);
      test "dirichlet of no component is empty, of one is 1" (fun () ->
          let k = Rng.key 401 in
          equal (array float_exact) [||]
            (read (Rng.dirichlet ~key:k (host_of Nx.float32 [| 3; 0 |] [||])));
          equal (array float_exact) [| 1.; 1. |]
            (read
               (Rng.dirichlet ~key:k
                  (host_of Nx.float32 [| 2; 1 |] [| 0.2; 7. |]))));
      cases
        "dirichlet refuses no axis, a concentration outside (0, inf) and limbs \
         outside their widths"
        ~id:(fun (name, _, _) -> name)
        [
          ( "no axis",
            (fun () -> Rng.dirichlet (host_of Nx.float64 [||] [| 1. |])),
            "Nx.Rng.dirichlet: " );
          ( "a zero concentration",
            (fun () ->
              Rng.dirichlet (host_of Nx.float64 [| 1; 2 |] [| 1.; 0. |])),
            "Nx.Rng.dirichlet: a at [0; 1] is 0, not in (0, inf)" );
          ( "limbs below 9 bits",
            (fun () ->
              Rng.dirichlet_width 8 (host_of Nx.float64 [| 1; 2 |] [| 1.; 2. |])),
            "Nx.Rng.dirichlet_width: " );
          ( "limbs past a row's own width",
            (fun () ->
              Rng.dirichlet_width 60
                (host_of Nx.float64 [| 1; 5 |] [| 1.; 2.; 3.; 4.; 5. |])),
            "Nx.Rng.dirichlet_width: " );
        ]
        (fun (_, f, want) ->
          starts_with ~prefix:want (message (fun () -> ignore (f ()))));
    ]

let categorical_group =
  group "categorical"
    [
      (* Each category's frequency lies within Bernstein's bound of its
         probability, the softmax of the logits as the dtype holds them, and a
         logit of -inf is never drawn. Nor is one more than (b + 1) ln 2 + ln
         ((b + 1) ln 2) below its row's largest: 26.0 at float32 and float16 (b
         = 32), 41.1 at float64 (b = 53), so -27 and -42 here. The noise's bound
         moves the others' chances by below e^-26. *)
      prop ~count:2 "categorical draws follow the softmax" keys (fun key ->
          List.iter
            (fun (F dt, cut) ->
              List.iter
                (fun axis ->
                  let logits =
                    [| 0.; log 2.; log 3.; Float.neg_infinity; -1.; cut |]
                  in
                  let k = Array.length logits in
                  let rows =
                    host_of dt [| n; k |]
                      (Array.concat (List.init n (fun _ -> logits)))
                  in
                  let rows = if axis = 0 then Nx.transpose rows else rows in
                  let axis = if axis = 0 then 0 else -1 in
                  let draws = read (Rng.categorical ~key ~axis rows) in
                  equal int n (Array.length draws);
                  let counts = Array.make k 0 in
                  Array.iter
                    (fun i ->
                      counts.(Int64.to_int i) <- counts.(Int64.to_int i) + 1)
                    draws;
                  let ws =
                    Array.mapi
                      (fun i l ->
                        if i = k - 1 then 0. else exp (A.Dtype.of_float dt l))
                      logits
                  in
                  let total = Array.fold_left ( +. ) 0. ws in
                  Array.iteri
                    (fun i w ->
                      let msg =
                        Printf.sprintf "%s, axis %d, logit %g" (A.Dtype.name dt)
                          axis logits.(i)
                      in
                      if w = 0. then equal ~msg int 0 counts.(i)
                      else
                        frequency ~msg ~slack:1e-6 ~p:(w /. total) counts.(i) n)
                    ws)
                [ 0; 1 ])
            [ (F Nx.float32, -27.); (F Nx.float64, -42.); (F Nx.float16, -27.) ]);
      (* Over 2^20 rows of float64 logits, each category's frequency lies within
         0.0038 of its chance, so logits scaled by 1.05, which move the largest
         chance by 0.0098, fail every run. *)
      prop ~count:1 "categorical's frequencies resolve logits 5% off" keys
        (fun key ->
          let logits = [| 0.; log 2.; log 3.; -1. |] in
          let k = Array.length logits and m = 1 lsl 20 in
          let rows =
            host_of Nx.float64 [| m; k |]
              (Array.concat (List.init m (fun _ -> logits)))
          in
          let counts = Array.make k 0 in
          Array.iter
            (fun i -> counts.(Int64.to_int i) <- counts.(Int64.to_int i) + 1)
            (read (Rng.categorical ~key rows));
          let ws = Array.map exp logits in
          let total = Array.fold_left ( +. ) 0. ws in
          Array.iteri
            (fun i w ->
              frequency
                ~msg:(Printf.sprintf "logit %g" logits.(i))
                ~slack:1e-6 ~p:(w /. total) counts.(i) m)
            ws);
      (* A refusal's message starts with the sampler's name; one of a logit, a
         parameter, also names its index and value. *)
      cases
        "categorical refuses an axis it lacks, an empty one and a row whose \
         largest logit is not finite"
        ~id:(fun (name, _, _) -> name)
        [
          ( "an axis it lacks",
            (fun () ->
              Rng.categorical ~axis:2
                (host_of Nx.float32 [| 2; 3 |] (Array.make 6 0.))),
            "Nx.Rng.categorical: " );
          ( "an empty axis",
            (fun () -> Rng.categorical (host_of Nx.float32 [| 2; 0 |] [||])),
            "Nx.Rng.categorical: " );
          ( "an infinite logit",
            (fun () ->
              let inf = Float.infinity in
              let logits = [| 0.; 1.; 0.; inf |] in
              Rng.categorical (host_of Nx.float32 [| 2; 2 |] logits)),
            "Nx.Rng.categorical: the largest logit at [1] is inf, not in \
             (-inf, inf)" );
          ( "a NaN logit",
            (fun () ->
              Rng.categorical
                (host_of Nx.float32 [| 1; 2 |] [| 0.; Float.nan |])),
            "Nx.Rng.categorical: the largest logit at [0] is nan, not in \
             (-inf, inf)" );
          ( "a row of -inf",
            (fun () ->
              Rng.categorical
                (host_of Nx.float32 [| 1; 2 |]
                   [| Float.neg_infinity; Float.neg_infinity |])),
            "Nx.Rng.categorical: the largest logit at [0] is -inf, not in \
             (-inf, inf)" );
        ]
        (fun (_, f, want) ->
          starts_with ~prefix:want (message (fun () -> ignore (f ()))));
    ]

let permutation_group =
  group "permutation"
    [
      prop "permutation is an ordering of 0 to n - 1"
        (Gen.pair keys
           (Gen.frequency
              [
                (1, Gen.constant ~pp:Format.pp_print_int 0);
                (3, Gen.int_range 1 70);
              ]))
        (fun (key, m) ->
          cover "none" (m = 0);
          let xs = read (Rng.permutation ~key m) in
          let sorted = Array.copy xs in
          Array.sort Int64.compare sorted;
          equal (array int64) (Array.init m Int64.of_int) sorted);
      (* Each of the 6 orderings of 3, over a batch of keys, within Bernstein's
         bound of 1/6. *)
      prop ~count:2 "permutation's orderings of 3 are equally likely" keys
        (fun key ->
          let xs = read (Rng.permutation ~key:(Rng.split_batch ~n key) 3) in
          let counts = Hashtbl.create 6 in
          for i = 0 to n - 1 do
            let o = (xs.(3 * i), xs.((3 * i) + 1)) in
            Hashtbl.replace counts o
              (1 + Option.value ~default:0 (Hashtbl.find_opt counts o))
          done;
          equal int 6 (Hashtbl.length counts);
          Hashtbl.iter (fun _ c -> frequency ~p:(1. /. 6.) c n) counts);
      test "permutation refuses a negative n" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Nx.Rng.permutation: ") (fun () ->
              Rng.permutation (-1)));
    ]

let permute_group =
  group "permute"
    [
      prop "permute is a bijection of [0, n)"
        ~examples:[ (Rng.key 0, 1); (Rng.key 0, 2); (Rng.key 0, 4) ]
        (Gen.pair keys small_ns)
        (fun (k, n) ->
          cover "one element" (n = 1);
          cover "two elements" (n = 2);
          cover "a power of two" (n > 2 && n land (n - 1) = 0);
          let xs = order k n in
          let sorted = Array.copy xs in
          Array.sort Int64.compare sorted;
          equal (array int64) (Array.init n Int64.of_int) sorted);
      prop "past int32, distinct elements have distinct images in [0, n)"
        (Gen.triple keys large_ns
           (Gen.array ~size:(Gen.int_range 1 64)
              (Gen.int64_range 0L Int64.max_int)))
        (fun (k, n, raw) ->
          let n64 = Int64.of_int n in
          let xs =
            Array.append
              [| 0L; Int64.pred n64 |]
              (Array.map (fun x -> Int64.rem x n64) raw)
          in
          let ys = read (Rng.permute ~key:k ~n (positions xs)) in
          Array.iter
            (fun y ->
              if y < 0L || y >= n64 then failf "image %Ld outside [0, %d)" y n)
            ys;
          let pairs = Array.map2 (fun x y -> (x, y)) xs ys in
          Array.iter
            (fun (x, y) ->
              Array.iter
                (fun (x', y') ->
                  if x = x' <> (y = y') then
                    failf "%Ld and %Ld have images %Ld and %Ld" x x' y y')
                pairs)
            pairs);
      prop "an element's image is its image in the whole order"
        (Gen.triple keys small_ns shapes) (fun (k, n, s) ->
          let all = order k n in
          let at =
            Array.init (numel s) (fun j -> Int64.of_int (j * 7919 mod n))
          in
          let i = host_of Nx.int64 s at in
          equal (array int64)
            (Array.map (fun x -> all.(Int64.to_int x)) at)
            (read (Rng.permute ~key:k ~n i)));
      prop "permute is the swap-or-not shuffle it states"
        (Gen.pair keys (Gen.int_range 1 64))
        (fun (k, n) -> equal (array int64) (swap_or_not k n) (order k n));
      test "a batch of keys gives each key's order, broadcast with i" (fun () ->
          let ks = Rng.split ~n:2 (Rng.key 5) in
          let batch =
            Rng.of_tensor
              (Nx.reshape [| 2; 1; 2 |]
                 (Rng.to_tensor (Rng.split_batch ~n:2 (Rng.key 5))))
          in
          let i = positions [| 0L; 7L; 4L |] in
          let y = Rng.permute ~key:batch ~n:9 i in
          equal (array int) [| 2; 3 |] (Nx.shape y);
          equal (array int64)
            (Array.concat
               (List.map
                  (fun k -> read (Rng.permute ~key:k ~n:9 i))
                  (Array.to_list ks)))
            (read y));
      prop "a placed permute lies where its elements lie and keeps its images"
        (Gen.pair keys small_ns) (fun (k, n) ->
          let i = Nx.arange Nx.int64 0 n 1 in
          let at = S2.split ~axis:0 in
          let y = Rng.permute ~key:(Rng.place S2.on k) ~n (Nx.place at i) in
          equal (placement ()) at (Nx.placement y);
          equal (array int64) (order k n) (read y));
      test "permute refuses an empty domain" (fun () ->
          equal string "Nx.Rng.permute: n is 0, not at least 1"
            (message (fun () ->
                 Rng.permute ~key:(Rng.key 1) ~n:0 (positions [||]))));
      prop "permute names its first element outside [0, n)" bad_params
        (fun (s, on_s2, (i, j)) ->
          cover "split" on_s2;
          let xs =
            Array.init (numel s) (fun x -> if x = i || x = j then 10L else 3L)
          in
          let x = host_of Nx.int64 s xs in
          let want =
            refusal "Nx.Rng.permute" "i" s (Int.min i j) "10" "[0, 10)"
          in
          equal string want (message (fun () -> Rng.permute ~n:10 x));
          if on_s2 then begin
            let y = Rng.permute ~n:10 (split x) in
            equal string want (message (fun () -> Nx.sync y))
          end);
      (* Each key's whole order at n = 10: the count of position x holding y,
         over 2^14 orders of distinct keys, within Bernstein's bound of 1/10
         each. A cell 39% off its 1/10 fails every run; a departure spread thin
         over many cells is seen less well than a χ² statistic would see it,
         whose tail no inequality here bounds. *)
      prop ~count:2 "permute's positions and images are independent" keys
        (fun k ->
          let n = 10 and count = 1 lsl 14 in
          let counts = Array.make (n * n) 0 in
          let add x y = counts.((x * n) + y) <- counts.((x * n) + y) + 1 in
          Array.iter (Array.iteri add) (orders k ~count n);
          Array.iteri
            (fun c hits ->
              let msg =
                Printf.sprintf "position %d, image %d" (c / n) (c mod n)
              in
              frequency ~msg ~p:0.1 hits count)
            counts);
      (* The images of positions 0 and 1, each pair of distinct values within
         Bernstein's bound of 1 / (n (n - 1)), over keys of their own: a pair at
         1.6 times its chance fails every run at n = 10, at 3.5 times at n =
         64. *)
      prop ~count:1 "permute's adjacent images are uniform pairs" keys (fun k ->
          List.iter
            (fun (n, count) ->
              let batch =
                Rng.of_tensor
                  (Nx.reshape [| count; 1; 2 |]
                     (Rng.to_tensor (Rng.split_batch ~n:count k)))
              in
              let xs =
                read (Rng.permute ~key:batch ~n (positions [| 0L; 1L |]))
              in
              let counts = Array.make (n * n) 0 in
              for c = 0 to count - 1 do
                let a = Int64.to_int xs.(2 * c) in
                let b = Int64.to_int xs.((2 * c) + 1) in
                if a = b then failf "positions 0 and 1 share the image %d" a;
                counts.((a * n) + b) <- counts.((a * n) + b) + 1
              done;
              let p = 1. /. Float.of_int (n * (n - 1)) in
              Array.iteri
                (fun c hits ->
                  if c / n <> c mod n then
                    let msg =
                      Printf.sprintf "n = %d, images %d, %d" n (c / n) (c mod n)
                    in
                    frequency ~msg ~p hits count)
                counts)
            [ (10, 1 lsl 16); (64, 1 lsl 18) ]);
      (* An order is even with probability 1/2: over 2^14 orders of 16, a share
         0.063 off fails every run. *)
      prop ~count:2 "half of permute's orders of 16 are even" keys (fun k ->
          let count = 1 lsl 14 in
          let even =
            Array.fold_left
              (fun c o ->
                let seen = Array.make 16 false and cycles = ref 0 in
                for x = 0 to 15 do
                  if not seen.(x) then begin
                    incr cycles;
                    let y = ref x in
                    while not seen.(!y) do
                      seen.(!y) <- true;
                      y := o.(!y)
                    done
                  end
                done;
                if (16 - !cycles) mod 2 = 0 then c + 1 else c)
              0 (orders k ~count 16)
          in
          frequency ~p:0.5 even count);
    ]

(* The scope *)

let scope =
  group "scope"
    [
      prop "keyless draws take the scope's keys in order" seeds (fun s ->
          let k = Rng.key s in
          let a, b =
            Rng.with_key k (fun () ->
                let a = read (Rng.bits [| 3 |]) in
                (a, read (Rng.bits [| 3 |])))
          in
          equal (array int32) (read (Rng.bits ~key:(Rng.fold_in k 0) [| 3 |])) a;
          equal (array int32) (read (Rng.bits ~key:(Rng.fold_in k 1) [| 3 |])) b);
      prop "a scope at a key draws as fold_in k n"
        (Gen.quad seeds roots scope_draws scope_shapes)
        (fun (seed, root, ss, s) ->
          cover "a host root" (root = Host_root);
          cover "a traced root" (root = Traced_root);
          cover "a device root" (root = Device_root);
          cover "no draw" (ss = []);
          cover "one draw" (List.length ss = 1);
          cover "several draws" (List.length ss > 1);
          cover "a zero-size draw" (ss <> [] && numel s = 0);
          let k = Rng.key seed in
          match root with
          | Host_root -> scoped_as_folded Nx.Host.on k ~traced:false ss s
          | Traced_root -> scoped_as_folded Nx.Host.on k ~traced:true ss s
          | Device_root ->
              scoped_as_folded S2.on (Rng.place S2.on k) ~traced:false ss s);
      prop
        "nested scopes: the inner replaces the outer, the outer resumes its \
         count"
        (Gen.quad seeds
           (Gen.pair Gen.bool Gen.bool)
           (Gen.pair draw_count draw_count)
           draw_count)
        (fun (seed, (traced_outer, traced_inner), (a, m), b) ->
          cover "a traced scope in a host one" (traced_inner && not traced_outer);
          cover "a host scope in a traced one" (traced_outer && not traced_inner);
          cover "the outer draws after the inner" (m > 0 && b > 0);
          let ko = Rng.key seed and ki = Rng.key (seed + 1) in
          let draw ?key () = read (Rng.normal ?key Nx.float32 [| 3 |]) in
          let draws n = List.init n (fun _ -> draw ()) in
          let folded k first n =
            List.init n (fun j -> draw ~key:(Rng.fold_in k (first + j)) ())
          in
          let want = (folded ko 0 a, folded ki 0 m, folded ko a b) in
          let got, _ =
            evaluating (fun i ->
                let root traced k = if traced then traced_key i k else k in
                Rng.with_key (root traced_outer ko) (fun () ->
                    let before = draws a in
                    let inner =
                      Rng.with_key (root traced_inner ki) (fun () -> draws m)
                    in
                    (before, inner, draws b)))
          in
          let l = list (array float_exact) in
          equal (triple l l l) want got);
      test "an inner scope replaces the outer for its extent" (fun () ->
          let k = Rng.key 201 and k' = Rng.key 202 in
          let inner, after =
            Rng.with_key k (fun () ->
                let inner =
                  Rng.with_key k' (fun () -> read (Rng.bits [| 2 |]))
                in
                (inner, read (Rng.bits [| 2 |])))
          in
          equal (array int32)
            (read (Rng.bits ~key:(Rng.fold_in k' 0) [| 2 |]))
            inner;
          equal (array int32)
            (read (Rng.bits ~key:(Rng.fold_in k 0) [| 2 |]))
            after);
      test "a scope is per fiber: a handler outside it draws unscoped"
        (fun () ->
          let k = Rng.key 214 in
          let first = read (Rng.bits ~key:(Rng.fold_in k 0) [| 2 |]) in
          let outside = ref [||] in
          let effc (type a) (e : a Effect.t) =
            match e with
            | Pause ->
                Some
                  (fun (kont : (a, _) Effect.Deep.continuation) ->
                    outside := read (Rng.bits [| 2 |]);
                    Effect.Deep.continue kont ())
            | _ -> None
          in
          let inside =
            Effect.Deep.match_with
              (fun () ->
                Rng.with_key k (fun () ->
                    Effect.perform Pause;
                    read (Rng.bits [| 2 |])))
              ()
              { retc = Fun.id; exnc = raise; effc }
          in
          equal ~msg:"the scope's first draw" (array int32) first inside;
          not_equal ~msg:"the handler's draw" (array int32) first !outside);
      test
        "a scope at a key on a set without kernels draws as fold_in k n, traced"
        (fun () ->
          let p = Bare.on in
          let k = Rng.place p (Rng.key 212) in
          Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun i ->
              let summary x =
                ( Nx.shape x,
                  Nx.Placement.equal p (Nx.placement x),
                  Option.is_some (Nx.Prim.payload i x) )
              in
              let draws =
                [
                  (fun key -> summary (Rng.bits_at p ?key [| 3 |]));
                  (fun key ->
                    summary (Rng.normal_at p ?key Nx.float32 [| 2; 2 |]));
                  (fun key -> summary (Rng.permutation_at p ?key 4));
                  (fun key ->
                    summary
                      (Rng.gamma ?key (Nx.full_at p Nx.float32 [| 3 |] 0.7)));
                ]
              in
              let scoped =
                Rng.with_key k (fun () -> List.map (fun d -> d None) draws)
              in
              let keyed =
                List.mapi (fun n d -> d (Some (Rng.fold_in k n))) draws
              in
              let t = list (triple (array int) bool bool) in
              equal ~msg:"as fold_in k n" t keyed scoped;
              equal ~msg:"traced, at the placement" t
                [
                  ([| 3 |], true, true);
                  ([| 2; 2 |], true, true);
                  ([| 4 |], true, true);
                  ([| 3 |], true, true);
                ]
                scoped));
      test "a scope at a traced key is traced" (fun () ->
          Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun i ->
              let k = Rng.key 206 in
              Rng.with_key k (fun () ->
                  is_some (Nx.Prim.payload i (Rng.bits [| 2 |])))));
      test "a scoped keyless draw under a tracing extent is traced" (fun () ->
          let k = Rng.key 205 in
          Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun i ->
              Rng.with_key k (fun () ->
                  is_some (Nx.Prim.payload i (Rng.bits [| 2 |])))));
      test "a draw refused for a dead operand takes no key from its scope"
        (fun () ->
          let k = Rng.key 301 in
          let next () = words (Rng.next_key ()) in
          List.iter
            (fun (name, (operands, make)) ->
              if operands > 0 then begin
                let draw = make ~dead:true in
                let after () =
                  raises_match ~msg:name (Exn.invalid_arg ~sub:" was donated")
                    (fun () -> draw None);
                  next ()
                in
                equal ~msg:name (array int32) (Rng.with_key k next)
                  (Rng.with_key k after)
              end)
            calls);
      (* A refusal names the function that raised it, and the place to write
         where the key lies elsewhere than the draw. *)
      cases "scope errors" ~id:fst
        [
          ( "a batch root",
            fun () ->
              let k = Rng.split_batch ~n:3 (Rng.key 207) in
              ( [ "Nx.Rng.with_key: " ],
                message (fun () -> Rng.with_key k ignore) ) );
          ( "a root whose interpretation returned",
            fun () ->
              let k =
                Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun _ ->
                    Rng.key 207)
              in
              ( [ "Nx.Rng.with_key: " ],
                message (fun () -> Rng.with_key k ignore) ) );
          ( "next_key in a traced scope",
            fun () ->
              ( [ "Nx.Rng.next_key: " ],
                Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun _ ->
                    Rng.with_key (Rng.key 208) (fun () ->
                        message (fun () -> Rng.next_key ()))) ) );
          ( "next_key in a scope at a device key",
            fun () ->
              let k = Rng.place S2.on (Rng.key 209) in
              ( [ "Nx.Rng.next_key: " ],
                message (fun () -> Rng.with_key k (fun () -> Rng.next_key ()))
              ) );
          ( "a host draw beside a device key",
            fun () ->
              let k = Rng.place S2.on (Rng.key 210) in
              ( [ "Nx.Rng.uniform: "; "Nx.Rng.place (Placement.on s) key" ],
                message (fun () ->
                    Rng.with_key k (fun () -> Rng.uniform Nx.float32 [| 2 |]))
              ) );
          ( "a draw on another set from a traced host key",
            fun () ->
              let k = Rng.key 213 in
              ( [ "Nx.Rng.uniform_at: "; "Nx.Rng.place (Placement.on s) key" ],
                fst
                  (evaluating (fun i ->
                       Rng.with_key (traced_key i k) (fun () ->
                           message (fun () ->
                               Rng.uniform_at S2.on Nx.float32 [| 2 |])))) ) );
          ( "a draw beside host parameters from a device key",
            fun () ->
              let k = Rng.place S2.on (Rng.key 211) in
              let a = host_of Nx.float32 [| 2 |] [| 1.; 2. |] in
              ( [ "Nx.Rng.gamma: "; "Nx.Rng.place (Placement.on s) key" ],
                message (fun () -> Rng.with_key k (fun () -> Rng.gamma a)) ) );
        ]
        (fun (_, check) ->
          let subs, got = check () in
          in_order ~subs got);
      test "next_key is the key the next draw takes" (fun () ->
          let k = Rng.key 203 in
          let key = Rng.with_key k (fun () -> words (Rng.next_key ())) in
          equal (array int32) (words (Rng.fold_in k 0)) key);
      test "a host key with bytes of its own roots a scope" (fun () ->
          let k = Rng.place Nx.Host.on (Rng.key 204) in
          let key = Rng.with_key k (fun () -> words (Rng.next_key ())) in
          equal (array int32) (words (Rng.fold_in k 0)) key);
      test "unscoped draws differ" (fun () ->
          let a = read (Rng.bits [| 4 |]) and b = read (Rng.bits [| 4 |]) in
          not_equal (array int32) a b);
      test
        "an unscoped keyless draw under a tracing extent leaves the domain's \
         generator usable" (fun () ->
          let run () =
            let traced =
              Nx.Prim.interpret ~name:"test.trace" Extent tracing (fun i ->
                  Option.is_some (Nx.Prim.payload i (Rng.bits [| 2 |])))
            in
            (traced, Array.length (read (Rng.bits [| 2 |])))
          in
          equal (pair bool int) (true, 2) (Domain.join (Domain.spawn run)));
    ]

let refusals =
  group "refusing"
    [
      test "every keyless draw raises naming the sampler and the scope"
        (fun () ->
          List.iter
            (fun (name, (_, make)) ->
              let by = "Nx.Rng." ^ name and draw = make ~dead:false in
              raises ~msg:by (refused by) (fun () ->
                  refusing (fun () -> draw None)))
            calls;
          raises (refused "Nx.Rng.next_key") (fun () ->
              refusing (fun () -> Rng.next_key ())));
      prop "a keyed draw gives the bits it gives outside" seeds (fun s ->
          let key = Rng.key s in
          let p = host_of Nx.float32 [| 3 |] [| 0.5; 2.; 9. |] in
          let draws () =
            ( read (Rng.bits ~key [| 3 |]),
              read (Rng.uniform ~key Nx.float32 [| 3 |]),
              read (Rng.gamma ~key p),
              read (Rng.permutation ~key 5) )
          in
          equal
            (quad (array int32) (array float_exact) (array float_exact)
               (array int64))
            (draws ()) (refusing draws));
      test "a scope inside gives its keys, and one around is refused" (fun () ->
          let k = Rng.key 402 in
          equal (array int32)
            (read (Rng.bits ~key:(Rng.fold_in k 0) [| 2 |]))
            (refusing (fun () ->
                 Rng.with_key k (fun () -> read (Rng.bits [| 2 |]))));
          raises (refused "Nx.Rng.bits") (fun () ->
              Rng.with_key k (fun () -> refusing (fun () -> Rng.bits [| 2 |]))));
      test "a domain started inside keeps its own scope" (fun () ->
          let bits () = Array.length (read (Rng.bits [| 2 |])) in
          equal int 2 (refusing (fun () -> Domain.join (Domain.spawn bits))));
      test "the function's result and exceptions pass through" (fun () ->
          equal int 3 (refusing (fun () -> 3));
          raises Exit (fun () -> refusing (fun () -> raise Exit)));
      test "an exception keeps the backtrace of its raise" (fun () ->
          let raise_exit () = raise (Sys.opaque_identity Exit) in
          equal ~msg:"refusing" string "test_rng.ml"
            (raised_in (fun () -> refusing raise_exit));
          equal ~msg:"with_key" string "test_rng.ml"
            (raised_in (fun () -> Rng.with_key (Rng.key 403) raise_exit)));
    ]

let () =
  exit
    (run "nx random"
       [
         known;
         goldens;
         on_a_set;
         bare_keys;
         keys_group;
         key_placement;
         ptree_group;
         split_group;
         fold_in_group;
         fold_in_tensor_group;
         samplers_group;
         placed_draws;
         checks;
         names;
         bits_group;
         uniform_group;
         normal_group;
         exponential_group;
         gumbel_group;
         randint_group;
         bernoulli_group;
         gamma_group;
         beta_group;
         von_mises_group;
         poisson_group;
         binomial_group;
         truncated_normal_group;
         dirichlet_group;
         categorical_group;
         permutation_group;
         permute_group;
         scope;
         refusals;
       ])
