(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Decimal steps and their exact multiples, powers, and the steps of time: the
   ends Scale rounds nice domains to and the candidates Ticks scores. *)

(* Powers of ten *)

(* [pow10s.(k + 323)] is the float nearest [10^k], for [k] in
   \[[-323];[308]\]. *)
let pow10s =
  Array.init 632 (fun i ->
      let k = i - 323 in
      Decimal.nearest 1 k (Float.pow 10. (Float.of_int k)))

let pow10 k =
  if k > 308 then Float.infinity else if k < -323 then 0. else pow10s.(k + 323)

(* [scale x k] is [x] multiplied by [10^k], or divided by [10^-k] if [k < 0], by
   the float nearest the power, or by [10^300] then the rest when that power is
   not a finite float. *)
let scale x k =
  if k >= 0 then
    if k <= 308 then x *. pow10 k else x *. pow10 300 *. pow10 (k - 300)
  else
    let n = -k in
    if n <= 308 then x /. pow10 n else x /. pow10 300 /. pow10 (n - 300)

(* Decimal steps *)

(* The step [m × 10^k], [m >= 1]. *)
type step = { m : int; k : int }

(* [nearest ~exact n k] is the float nearest [n × 10^k]. Where [n] and [10^|k|]
   are floats, one multiplication or division rounds once; elsewhere [exact n k
   approx] moves that approximation to the float the exact value rounds to, as
   {!Decimal.nearest} does. *)
let nearest ?(exact = Decimal.nearest) n k =
  let approx = scale (Float.of_int n) k in
  if Int.abs n <= 1 lsl 53 && Int.abs k <= 22 then approx else exact n k approx

(* Adding [0.] turns a negative multiple that underflows to [-0.] into [0.]. *)
let value ?exact s i = nearest ?exact (i * s.m) s.k +. 0.

(* [decompose t] is [(f, k)] with [t = f × 10^k] and [1 <= f < 10] for a
   positive finite [t]. *)
let decompose t =
  let k = Float.to_int (Float.floor (Float.log10 t)) in
  let f = scale t (-k) in
  if f >= 10. then (f /. 10., k + 1)
  else if f < 1. then (f *. 10., k - 1)
  else (f, k)

(* [target a b count] is the length of \[[a];[b]\], [a < b], over [count],
   decomposed. *)
let target a b count =
  let c = Float.of_int count in
  let l = b -. a in
  if Float.is_finite l then
    let t = l /. c in
    if t >= Float.min_float then decompose t
    else
      let f, k = decompose (l *. pow10 300 /. c) in
      (f, k - 300)
  else
    let f, k = decompose (((b /. 2.) -. (a /. 2.)) /. c) in
    let f = 2. *. f in
    if f >= 10. then (f /. 10., k + 1) else (f, k)

let sqrt50 = Float.sqrt 50.
let sqrt10 = Float.sqrt 10.
let sqrt2 = Float.sqrt 2.

(* [step a b count] is the step nearest by ratio to the length of \[[a];[b]\],
   [a < b], over [count]. *)
let step a b count =
  let f, k = target a b count in
  let m =
    if f >= sqrt50 then 10
    else if f >= sqrt10 then 5
    else if f >= sqrt2 then 2
    else 1
  in
  { m; k }

(* [index s x] is [x / (m × 10^k)], or infinite. *)
let index s x = scale x (-s.k) /. Float.of_int s.m

(* [gap x] is the distance from [|x|] to the float below it, the least subnormal
   at [0.]. *)
let gap x =
  let x = Float.abs x in
  if x = 0. then Float.succ 0. else x -. Float.pred x

(* [is_fine s a b] is [true] iff [s] is below a 16th of the gap at both [a] and
   [b]: the multiples are then finer than the floats around the ends. The
   comparison is of logarithms, so that a step below the floats does not
   underflow. A gap is a power of two, and [16 × m × 10^k] either equals one or
   differs from it by far more than the logarithms' error, since [k log2 10]
   stays away from integers. *)
let is_fine s a b =
  let w = Float.log10 (16. *. Float.of_int s.m) +. Float.of_int s.k in
  w < Float.log10 (gap a) && w < Float.log10 (gap b)

(* [collect f] is the floats [f push] pushes, consecutive duplicates once. *)
let collect f =
  let acc = ref [] in
  let push v =
    match !acc with w :: _ when Float.equal v w -> () | _ -> acc := v :: !acc
  in
  f push;
  Array.of_list (List.rev !acc)

(* [every_float a b] is the floats of \[[a];[b]\], increasing. *)
let every_float a b =
  let rec loop acc x =
    if x > b then List.rev acc else loop (x :: acc) (Float.succ x)
  in
  Array.of_list (loop [] a)

(* [floor_index ~value s x] and [ceil_index ~value s x] are the greatest index
   whose multiple of [s] is at most [x] and the least whose multiple is at least
   [x]. Past [2^53] the quotient is off by more than one.

   The loops end only if an index times [m <= 25] is an [int], or {!value} wraps
   round. An end [x] of a domain is at most [2^53] gaps, so where [s] is not
   fine its index is at most [2^57]. The index of the other end is as many
   multiples away as the domain holds, and [25 × 2^57] leaves room for [2^54]
   more below the greatest int. A nice domain and a density reference take a
   tenth of the domain as their step, and {!Ticks} tries a step only where it
   makes few ticks. *)
let floor_index ~value s x =
  let i = ref (Float.to_int (Float.floor (index s x))) in
  while value s !i > x do
    decr i
  done;
  while value s (!i + 1) <= x do
    incr i
  done;
  !i

let ceil_index ~value s x =
  let i = ref (Float.to_int (Float.ceil (index s x))) in
  while value s !i < x do
    incr i
  done;
  while value s (!i - 1) >= x do
    decr i
  done;
  !i

let exact_value s i = value s i

(* [multiples ~value ~skip ~offset s a b] is the distinct floats of the
   multiples of [s] in \[[a];[b]\] whose index is [offset] modulo [skip],
   [offset] in \[[0];[skip - 1]\], increasing, or every float of the domain if
   [s] is fine there. [value] computes multiples as {!value} does. *)
let multiples ?(value = exact_value) ?(skip = 1) ?(offset = 0) s a b =
  if is_fine s a b then every_float a b
  else
    let i0 = ceil_index ~value s a and i1 = floor_index ~value s b in
    let i = ref (i0 + ((((offset - i0) mod skip) + skip) mod skip)) in
    collect (fun push ->
        while !i <= i1 do
          push (value s !i);
          i := !i + skip
        done)

let floor_multiple s x = value s (floor_index ~value:exact_value s x)
let ceil_multiple s x = value s (ceil_index ~value:exact_value s x)

(* Powers *)

let is_integer_base b = Float.is_integer b && b >= 2. && b <= 16.

(* [power b i] is [b^i], the float nearest it in base 10. *)
let power b i = if b = 10. then pow10 i else Float.pow b (Float.of_int i)

(* [multiple b j i] is [j × b^i], computed as decimal multiples in base 10. *)
let multiple b j i =
  if j = 1 then power b i
  else if b = 10. then value { m = j; k = i } 1
  else Float.of_int j *. power b i

(* About ten values of a log scale's family span its domain. *)
let log_count = 10

(* [log_family base a b] is the multiples of the powers over fewer than ten
   powers in an integer base, and otherwise the powers at multiples of the step
   for a tenth of the exponents' span, the exponents widened by a step at each
   end so that values lie beyond [a] and [b]. *)
let log_family base a b =
  let lb = Float.log base in
  let ea = Float.log a /. lb and eb = Float.log b /. lb in
  let i0 = Float.to_int (Float.floor ea) - 1
  and i1 = Float.to_int (Float.ceil eb) + 1 in
  if is_integer_base base && eb -. ea < Float.of_int log_count then
    collect (fun push ->
        for i = i0 to i1 do
          for j = 1 to Float.to_int base - 1 do
            push (multiple base j i)
          done
        done)
  else
    let st = step ea eb log_count in
    let st = if st.k < 0 then { m = 1; k = 0 } else st in
    let w = Float.to_int (value st 1) in
    Array.map
      (fun e -> power base (Float.to_int e))
      (multiples st (Float.of_int (i0 - w)) (Float.of_int (i1 + w)))

(* [stride r] is the [r]th of 1, 2, 5, 10, 20, 50, …, from 0. *)
let stride r = [| 1; 2; 5 |].(r mod 3) * int_of_float (pow10 (r / 3))

(* Steps of time *)

(* How an interval of the table cuts the time line: a period in nanoseconds from
   local midnight, weeks from Monday, months or years by their indices. *)
type calendar = Fixed of int | Weeks of int | Months of int | Years of int

(* A step of time: an interval of the table, its duration in nanoseconds with
   months of 30 days and years of 365 days, the longest span between two of its
   boundaries, and its rank [i], from 1, among the [n] strides of its unit. *)
type time_step = {
  interval : Time.interval;
  calendar : calendar;
  duration : float;
  longest : float;
  i : int;
  n : int;
}

let ns_per_s = 1_000_000_000
let ns_per_day = 86_400 * ns_per_s

(* The table, finest first. *)
let time_steps =
  let day = Float.of_int ns_per_day in
  let unit strides make =
    let n = List.length strides in
    List.mapi
      (fun i k ->
        let interval, calendar, duration, longest = make k in
        { interval; calendar; duration; longest; i = i + 1; n })
      strides
  in
  let fixed ns k =
    let p = ns * k in
    (Time.nanoseconds p, Fixed p, Float.of_int p, Float.of_int p)
  in
  let decades make first last =
    List.concat_map
      (fun e ->
        let p = int_of_float (pow10 e) in
        unit [ 1; 2; 5 ] (fun k -> make (k * p)))
      (List.init (last - first + 1) (fun e -> first + e))
  in
  Array.of_list
    (List.concat
       [
         decades (fixed 1) 0 8;
         unit [ 1; 5; 15; 30 ] (fixed ns_per_s);
         unit [ 1; 5; 15; 30 ] (fixed (60 * ns_per_s));
         unit [ 1; 3; 6; 12 ] (fixed (3600 * ns_per_s));
         unit [ 1; 2 ] (fixed ns_per_day);
         unit [ 1; 2 ] (fun k ->
             let d = 7. *. day *. Float.of_int k in
             (Time.weeks k, Weeks k, d, d));
         unit [ 1; 3; 6 ] (fun k ->
             let k' = Float.of_int k in
             (Time.months k, Months k, 30. *. day *. k', 31. *. day *. k'));
         decades
           (fun k ->
             let k' = Float.of_int k in
             (Time.years k, Years k, 365. *. day *. k', 366. *. day *. k'))
           0 11;
       ])

let every st j =
  let rec is_round n =
    if n mod 10 = 0 then is_round (n / 10) else List.mem n [ 1; 2; 5; 25 ]
  in
  let minute = 60 * ns_per_s in
  let hour = 60 * minute in
  let divides p (unit, above) = p mod unit = 0 && above mod p = 0 in
  let multiples ok make k = if ok then `Multiples (make k) else `Uneven in
  let any_start ok = if ok then `Any_start else `Uneven in
  match st.calendar with
  | Fixed p when j * p < ns_per_s ->
      multiples (is_round (j * p)) Time.nanoseconds (j * p)
  | Fixed p when p >= ns_per_day -> any_start (j * p < 7 * ns_per_day)
  | Fixed p ->
      let units = [ (ns_per_s, minute); (minute, hour); (hour, ns_per_day) ] in
      multiples (List.exists (divides (j * p)) units) Time.nanoseconds (j * p)
  | Weeks k -> any_start (List.mem (j * k) [ 1; 2; 4 ])
  | Months k -> multiples (12 mod (j * k) = 0) Time.months (j * k)
  | Years k -> multiples (is_round (j * k)) Time.years (j * k)

(* [round_ns h l] is [h × 2^32 + l], [l] in \[[0];[2^32 - 1]\], rounded once to
   a float. *)
let round_ns h l =
  let neg = h < 0 in
  let mh, ml =
    if not neg then (h, l)
    else if l = 0 then (-h, 0)
    else (-h - 1, (1 lsl 32) - l)
  in
  let v =
    if mh < 1 lsl 21 then Float.of_int ((mh lsl 32) lor ml)
    else
      (* Keep 62 bits of the magnitude, the dropped ones as a sticky bit below
         the rounding position, and let the conversion round. *)
      let _, nb = Float.frexp (Float.of_int mh) in
      let s = Int.min 32 (62 - nb) in
      let m = (mh lsl s) lor (ml lsr (32 - s)) in
      let m = if ml land ((1 lsl (32 - s)) - 1) <> 0 then m lor 1 else m in
      Float.ldexp (Float.of_int m) (32 - s)
  in
  if neg then -.v else v

(* [ns_diff t a] is [t - a] in nanoseconds, rounded once to a float. Seconds are
   split into 32-bit halves so that every product fits an [int]. *)
let ns_diff (t : Time.t) (a : Time.t) =
  let hi s = Int64.to_int (Int64.shift_right s 32) in
  let lo s = Int64.to_int (Int64.logand s 0xFFFF_FFFFL) in
  let p = (hi t.sec - hi a.sec) * 1_000_000_000 in
  let q = ((lo t.sec - lo a.sec) * 1_000_000_000) + (t.nsec - a.nsec) in
  round_ns (p + (q asr 32)) (q land 0xFFFF_FFFF)

(* [nearest_time_step t] is the index of the step of time whose duration is
   nearest by ratio to [t > 0], the coarser of two equally near. *)
let nearest_time_step t =
  let best = ref 0 in
  let dist i = Float.abs (Float.log (time_steps.(i).duration /. t)) in
  for i = 1 to Array.length time_steps - 1 do
    (* Neighbouring durations multiply to no square, so no length is exactly as
       near to both. *)
    if dist i <= dist !best then best := i
  done;
  !best

(* [includes c c'] is [true] iff every boundary of [c] is one of [c'], at every
   offset. Week boundaries are Monday midnights, three days before a Thursday
   midnight, of which the epoch is one; months and years start at midnight. *)
let includes c c' =
  match (c, c') with
  | Fixed p, Fixed p' -> p mod p' = 0
  | Weeks k, Fixed p' ->
      7 * k * ns_per_day mod p' = 0 && 3 * ns_per_day mod p' = 0
  | (Months _ | Years _), Fixed p' -> ns_per_day mod p' = 0
  | Weeks k, Weeks k' | Months k, Months k' | Years k, Years k' -> k mod k' = 0
  | Years k, Months k' -> 12 * k mod k' = 0
  | Fixed _, (Weeks _ | Months _ | Years _)
  | Weeks _, (Months _ | Years _)
  | Months _, (Weeks _ | Years _)
  | Years _, Weeks _ ->
      false

(* [parts c c'] is the greatest number of spans of [c'] between two consecutive
   boundaries of [c], when [includes c c']. *)
let parts c c' =
  match (c, c') with
  | Fixed p, Fixed p' -> p / p'
  | Weeks k, Fixed p' -> 7 * k * ns_per_day / p'
  | Months k, Fixed p' -> 31 * k * ns_per_day / p'
  | Years k, Fixed p' -> 366 * k * ns_per_day / p'
  | Weeks k, Weeks k' | Months k, Months k' | Years k, Years k' -> k / k'
  | Years k, Months k' -> 12 * k / k'
  | Fixed _, (Weeks _ | Months _ | Years _)
  | Weeks _, (Months _ | Years _)
  | Months _, (Weeks _ | Years _)
  | Years _, Weeks _ ->
      0

(* [minor_step st] is the finest step whose boundaries include those of [st] and
   that cuts the span between two of them into two to seven parts, if any. *)
let minor_step st =
  let rec find i =
    if i >= Array.length time_steps then None
    else
      let st' = time_steps.(i) in
      let n = parts st.calendar st'.calendar in
      if includes st.calendar st'.calendar && n >= 2 && n <= 7 then Some st'
      else find (i + 1)
  in
  find 0
