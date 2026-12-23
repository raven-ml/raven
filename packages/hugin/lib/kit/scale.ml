(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_gg
open Hugin_float_text

type _ kind =
  | Quantitative : float kind
  | Temporal : Time.t kind
  | Categorical : string kind

type categories = Labels of string array | Indices of (int * string) array

type _ domain =
  | Floats : float * float -> float domain
  | Instants : Time.t * Time.t -> Time.t domain
  | Categories : categories -> string domain

(* The transform of a quantitative scale, a custom one with its functions. *)
type tf =
  | Linear
  | Log of float
  | Symlog of float
  | Pow of float
  | Custom of {
      name : string;
      forward : float -> float;
      inverse : float -> float;
    }

type steps = [ `Ticks | `At of float array ]

(* Each [option] field is a property, [None] when unset. Temporal and band
   scales have the transform [Linear], which they never read. *)
type 'd t = {
  kind : 'd kind;
  transform : tf;
  name : string option;
  domain : 'd domain option;
  nice : bool option;
  zero : bool option;
  clamp : bool option;
  reverse : bool option;
  steps : steps option;
  ticks : 'd array option;
  notation : Number.notation option;
  padding : float option;
  wrap : int option;
  tz_offset_s : int option;
  scheme : Scheme.t option;
  areas : (float * float) option;
  symbols : Symbol.t array option;
  dashes : Dash.t array option;
  unknown : Color.t option;
}

type property =
  | Name
  | Transform
  | Domain
  | Nice
  | Zero
  | Clamp
  | Reverse
  | Steps
  | Ticks
  | Notation
  | Padding
  | Wrap
  | Tz_offset_s
  | Scheme
  | Areas
  | Symbols
  | Dashes
  | Unknown

let err fn fmt =
  Format.kasprintf (fun s -> invalid_arg ("Scale." ^ fn ^ ": " ^ s)) fmt

let is_set = function Some true -> true | Some false | None -> false

(* Transforms *)

let symlog c x =
  let y = Float.abs x /. c in
  let v =
    if Float.is_finite y then Float.log1p y
    else Float.log (Float.abs x) -. Float.log c
  in
  Float.copy_sign v x

let symlog_inverse c v =
  let y = Float.expm1 (Float.abs v) in
  let x =
    if Float.is_finite y then c *. y else Float.exp (Float.abs v +. Float.log c)
  in
  Float.copy_sign x v

let pow e x = Float.copy_sign (Float.pow (Float.abs x) e) x

(* [pow_unit a b] is the [m] a power scale over \[[a];[b]\] divides by. *)
let pow_unit a b =
  let m = Float.max (Float.abs a) (Float.abs b) in
  if m = 0. then 1. else m

(* [missing tf x] is [true] iff [x] is missing for a quantitative scale of
   transform [tf]. *)
let missing tf x =
  (not (Float.is_finite x))
  ||
  match tf with
  | Log _ -> x <= 0.
  | Custom c -> not (Float.is_finite (c.forward x))
  | Linear | Symlog _ | Pow _ -> false

let missing_end tf a b = missing tf a || missing tf b

(* [forward tf a b] is the transform of a quantitative scale over \[[a];[b]\],
   and [backward tf a b] its inverse. For [Pow e] with [e < 1], the ratio [x /
   m] can leave the floats where its power doesn't. *)
let forward tf a b =
  match tf with
  | Linear -> Fun.id
  | Log base ->
      let lb = Float.log base in
      fun x -> Float.log x /. lb
  | Symlog c -> symlog c
  | Pow e ->
      let m = pow_unit a b in
      if e < 1. then
        let me = pow e m in
        fun x -> pow e x /. me
      else fun x -> pow e (x /. m)
  | Custom c -> c.forward

let backward tf a b =
  match tf with
  | Linear -> Fun.id
  | Log base ->
      let lb = Float.log base in
      fun v -> Float.exp (v *. lb)
  | Symlog c -> symlog_inverse c
  | Pow e ->
      let m = pow_unit a b in
      if e < 1. then
        let me = pow e m in
        fun v ->
          let y = pow (1. /. e) v in
          if Float.classify_float y = FP_normal then m *. y
          else pow (1. /. e) (v *. me)
      else fun v -> m *. pow (1. /. e) v
  | Custom c -> c.inverse

(* [between tf a b r] is the quantity as far from [a] towards [b] as [r] is from
   [0.] to [1.] in the metric of [tf]. *)
let between tf a b r =
  if r = 0. || Float.equal a b then a
  else if r = 1. then b
  else
    let t = forward tf a b in
    backward tf a b (((1. -. r) *. t a) +. (r *. t b))

let is_constant tf a b =
  let t = forward tf a b in
  Float.equal (t a) (t b)

(* Validation *)

let check_floats fn tf (a, b) =
  if not (Float.is_finite a && Float.is_finite b && a <= b) then
    err fn "domain (%a, %a) is not finite and ordered" Float_print.pp a
      Float_print.pp b;
  if missing_end tf a b then
    err fn "domain (%a, %a) has a missing end" Float_print.pp a Float_print.pp b

let check_categories fn = function
  | Labels l ->
      let seen = Hashtbl.create (Array.length l) in
      Array.iter
        (fun x ->
          if Hashtbl.mem seen x then err fn "label %S repeats" x;
          Hashtbl.add seen x ())
        l
  | Indices ix ->
      for k = 1 to Array.length ix - 1 do
        if fst ix.(k) <= fst ix.(k - 1) then
          err fn "indices are not strictly increasing"
      done

let copy_categories = function
  | Labels l -> Labels (Array.copy l)
  | Indices ix -> Indices (Array.copy ix)

let check_domain : type d. string -> tf -> d domain -> d domain =
 fun fn tf d ->
  match d with
  | Floats (a, b) ->
      check_floats fn tf (a, b);
      d
  | Instants (a, b) ->
      if Time.compare a b > 0 then err fn "domain ends are not ordered";
      d
  | Categories c ->
      check_categories fn c;
      Categories (copy_categories c)

let check_tz fn tz =
  if tz <= -86_400 || tz >= 86_400 then
    err fn "offset %d s not in ]-86400;86400[" tz

let check_areas fn (a0, a1) =
  if not (Float.is_finite a0 && Float.is_finite a1 && a0 >= 0. && a1 >= 0.) then
    err fn "areas (%a, %a) are not finite and not negative" Float_print.pp a0
      Float_print.pp a1

let copy_steps = function `Ticks -> `Ticks | `At vs -> `At (Array.copy vs)

let check_steps fn = function
  | `At vs when Array.exists Float.is_nan vs -> err fn "a step is NaN"
  | `At _ | `Ticks -> ()

(* Constructors *)

let make fn kind transform ?name ?domain ?nice ?zero ?clamp ?reverse ?steps
    ?ticks ?notation ?padding ?wrap ?tz_offset_s ?scheme ?areas ?symbols ?dashes
    ?unknown () =
  Option.iter (check_areas fn) areas;
  Option.iter (check_steps fn) steps;
  Option.iter
    (fun ss -> if Array.length ss = 0 then err fn "no symbols")
    symbols;
  Option.iter (fun ds -> if Array.length ds = 0 then err fn "no dashes") dashes;
  Option.iter (check_tz fn) tz_offset_s;
  Option.iter
    (fun p ->
      if not (p >= 0. && p <= 1.) then err fn "padding %a not in [0;1]" Float_print.pp p)
    padding;
  Option.iter (fun w -> if w < 1 then err fn "wrap %d below 1" w) wrap;
  let domain = Option.map (check_domain fn transform) domain in
  {
    kind;
    transform;
    name;
    domain;
    nice;
    zero;
    clamp;
    reverse;
    steps = Option.map copy_steps steps;
    ticks = Option.map Array.copy ticks;
    notation;
    padding;
    wrap;
    tz_offset_s;
    scheme;
    areas;
    symbols = Option.map Array.copy symbols;
    dashes = Option.map Array.copy dashes;
    unknown;
  }

let floats = Option.map (fun (a, b) -> Floats (a, b))

let linear ?name ?domain ?nice ?zero ?clamp ?reverse ?steps ?ticks ?notation
    ?scheme ?areas ?unknown () =
  make "linear" Quantitative Linear ?name ?domain:(floats domain) ?nice ?zero
    ?clamp ?reverse ?steps ?ticks ?notation ?scheme ?areas ?unknown ()

let log ?(base = 10.) ?name ?domain ?nice ?zero ?clamp ?reverse ?steps ?ticks
    ?notation ?scheme ?areas ?unknown () =
  if not (Float.is_finite base && base > 1.) then
    err "log" "base %a is not finite above 1" Float_print.pp base;
  make "log" Quantitative (Log base) ?name ?domain:(floats domain) ?nice ?zero
    ?clamp ?reverse ?steps ?ticks ?notation ?scheme ?areas ?unknown ()

let symlog ?(constant = 1.) ?name ?domain ?nice ?zero ?clamp ?reverse ?steps
    ?ticks ?notation ?scheme ?areas ?unknown () =
  if not (Float.is_finite constant && constant > 0.) then
    err "symlog" "constant %a is not finite and positive" Float_print.pp
      constant;
  make "symlog" Quantitative (Symlog constant) ?name ?domain:(floats domain)
    ?nice ?zero ?clamp ?reverse ?steps ?ticks ?notation ?scheme ?areas ?unknown
    ()

let pow ~exponent ?name ?domain ?nice ?zero ?clamp ?reverse ?steps ?ticks
    ?notation ?scheme ?areas ?unknown () =
  if not (Float.is_finite exponent && exponent > 0.) then
    err "pow" "exponent %a is not finite and positive" Float_print.pp
      exponent;
  make "pow" Quantitative (Pow exponent) ?name ?domain:(floats domain) ?nice
    ?zero ?clamp ?reverse ?steps ?ticks ?notation ?scheme ?areas ?unknown ()

let custom ~transform ~forward ~inverse ?name ?domain ?nice ?zero ?clamp
    ?reverse ?steps ?ticks ?notation ?scheme ?areas ?unknown () =
  make "custom" Quantitative
    (Custom { name = transform; forward; inverse })
    ?name ?domain:(floats domain) ?nice ?zero ?clamp ?reverse ?steps ?ticks
    ?notation ?scheme ?areas ?unknown ()

let time ?name ?domain ?nice ?clamp ?reverse ?tz_offset_s ?ticks ?scheme
    ?unknown () =
  make "time" Temporal Linear ?name
    ?domain:(Option.map (fun (a, b) -> Instants (a, b)) domain)
    ?nice ?clamp ?reverse ?tz_offset_s ?ticks ?scheme ?unknown ()

let band ?name ?domain ?padding ?reverse ?wrap ?ticks ?scheme ?symbols ?dashes
    ?unknown () =
  make "band" Categorical Linear ?name
    ?domain:(Option.map (fun c -> Categories c) domain)
    ?padding ?reverse ?wrap ?ticks ?scheme ?symbols ?dashes ?unknown ()

(* Properties *)

let kind s = s.kind

let equal_kind : type a b. a kind -> b kind -> (a, b) Type.eq option =
 fun k k' ->
  match (k, k') with
  | Quantitative, Quantitative -> Some Type.Equal
  | Temporal, Temporal -> Some Type.Equal
  | Categorical, Categorical -> Some Type.Equal
  | (Quantitative | Temporal | Categorical), _ -> None

let name s = s.name

let default_domain : type d. d t -> d domain =
 fun s ->
  match s.kind with
  | Quantitative -> (
      match s.transform with Log b -> Floats (1., b) | _ -> Floats (0., 1.))
  | Temporal -> Instants (Time.epoch, Time.add (Time.days 1) 1 Time.epoch)
  | Categorical -> Categories (Labels [||])

(* [domain_of s] is the domain of [s], categories not copied. *)
let domain_of s = match s.domain with None -> default_domain s | Some d -> d

let domain : type d. d t -> d domain =
 fun s ->
  match domain_of s with
  | Categories c -> Categories (copy_categories c)
  | d -> d

let padding s = Option.value ~default:0. s.padding

let names = function
  | Labels l -> l
  | Indices ix -> Array.map (fun (i, _) -> string_of_int i) ix

let band_count (s : string t) =
  match domain_of s with
  | Categories (Labels l) -> Array.length l
  | Categories (Indices ix) -> Array.length ix

let bandwidth s =
  let n = Float.of_int (band_count s) and p = padding s in
  if n = 0. then 0. else (1. -. p) /. (n +. p)

let length : type d. d t -> float =
 fun s ->
  match domain_of s with
  | Floats (a, b) ->
      let tf = s.transform in
      if missing_end tf a b then Float.nan
      else
        let t = forward tf a b in
        Float.abs (t b -. t a)
  | Instants (a, b) -> Steps.ns_diff b a /. 1e9
  | Categories _ ->
      let n = band_count s in
      if n = 0 then 0. else Float.of_int n +. padding s

let wrap s = s.wrap
let scheme s = s.scheme
let steps s = Option.map copy_steps s.steps
let ticks s = Option.map Array.copy s.ticks
let notation s = s.notation
let areas s = s.areas
let symbols s = Option.map Array.copy s.symbols
let dashes s = Option.map Array.copy s.dashes
let unknown s = s.unknown
let tz_offset_s s = Option.value ~default:0 s.tz_offset_s

(* Instants as floats *)

(* [ns_add a d] is [a] moved by the integer [d] nanoseconds, if representable.
   An [int] holds a quarter of the seconds between any two instants, and the
   remainder in nanoseconds is exact. *)
let ns_add a d =
  let s = Float.trunc (d /. 1e9) in
  if not (Float.abs s < 0x1p64) then None
  else
    let quarter = Float.trunc (s /. 4.) in
    let move i n t = Time.add i (Float.to_int n) t in
    match
      move (Time.seconds 4) quarter a
      |> move (Time.seconds 1) (s -. (4. *. quarter))
      |> move (Time.nanoseconds 1) (Float.fma (-.s) 1e9 d)
    with
    | t -> Some t
    | exception Invalid_argument _ -> None

(* Normalising and inverting *)

(* [clamp u] is [u] clamped into \[[0];[1]\], [-0.] made [0.]. *)
let clamp u = if u <= 0. then 0. else Float.min u 1.

let finish s =
  let reverse = is_set s.reverse and clamps = is_set s.clamp in
  fun u ->
    let u = if reverse then 1. -. u else u in
    if clamps then clamp u else u

let clamped s u = if is_set s.clamp then clamp u else u

let unfinish s u =
  let u = clamped s u in
  if is_set s.reverse then 1. -. u else u

(* [band_index c] maps the name of each category of [c] to its index. *)
let band_index c =
  let names = names c in
  let index = Hashtbl.create (Array.length names) in
  Array.iteri (fun i x -> Hashtbl.replace index x i) names;
  index

let normalize_index s =
  let finish = finish s in
  let k = band_count s in
  let n = Float.of_int k and p = padding s in
  fun i ->
    if i < 0 || i >= k then Float.nan
    else finish ((Float.of_int i +. ((1. +. p) /. 2.)) /. (n +. p))

let normalize : type d. d t -> d -> float =
 fun s ->
  let finish = finish s in
  match domain_of s with
  | Floats (a, b) ->
      let tf = s.transform in
      let t = forward tf a b in
      let ta = t a and tb = t b in
      if missing_end tf a b then fun _ -> Float.nan
      else if Float.equal ta tb then fun x ->
        if missing tf x then Float.nan else finish 0.5
      else
        (* A difference that overflows is halved first. The quotient is not
           finite if either does, as [w] is then nan. *)
        let w, half =
          let d = tb -. ta in
          if Float.is_finite d then (d, d /. 2.)
          else (Float.nan, (tb /. 2.) -. (ta /. 2.))
        in
        fun x ->
          if missing tf x then Float.nan
          else
            let tx = t x in
            let u = (tx -. ta) /. w in
            if Float.is_finite u then finish u
            else finish (((tx /. 2.) -. (ta /. 2.)) /. half)
  | Instants (a, b) ->
      if Time.equal a b then fun _ -> finish 0.5
      else
        let w = Steps.ns_diff b a in
        fun x -> finish (Steps.ns_diff x a /. w)
  | Categories c -> (
      let index = band_index c and at = normalize_index s in
      fun x ->
        match Hashtbl.find_opt index x with None -> Float.nan | Some i -> at i)

let invert_index s u =
  let n = band_count s and p = padding s in
  let span = Float.of_int n +. p in
  let inside =
    if p = 0. then 0. <= u && u <= 1.
    else
      (* Positive padding excludes both ends even if a margin rounds away. *)
      let margin = p /. (2. *. span) in
      0. < u && u < 1. && margin <= u && u <= 1. -. margin
  in
  if n = 0 || not inside then None
  else
    (* Round the step coordinate to a nearby edge. Compare in display space:
       subtracting [u] from 1 or scaling it can round a neighbour onto the edge.
       A tie goes to the earlier category in domain order. *)
    let k = Float.to_int ((u *. span) +. ((1. -. p) /. 2.)) in
    let edge = (Float.of_int k +. (p /. 2.)) /. span in
    let i =
      if is_set s.reverse then if u < edge then n - k else n - k - 1
      else if u <= edge then k - 1
      else k
    in
    (* Only one category touches an outer edge. *)
    Some (max 0 (min (n - 1) i))

let invert : type d. d t -> float -> d option =
 fun s u ->
  if not (Float.is_finite u) then None
  else
    match domain_of s with
    | Floats (a, b) ->
        let tf = s.transform in
        if missing_end tf a b then None
        else if is_constant tf a b then Some a
        else
          let x = between tf a b (unfinish s u) in
          if missing tf x then None else Some x
    | Instants (a, b) ->
        let u = unfinish s u in
        if Time.equal a b then Some a
        else
          (* From the nearer end, so that both ends invert exactly. *)
          let w = Steps.ns_diff b a in
          if u <= 0.5 then ns_add a (Float.round (u *. w))
          else ns_add b (-.Float.round ((1. -. u) *. w))
    | Categories c -> (
        match invert_index s u with
        | None -> None
        | Some i ->
            Some
              (match c with
              | Labels l -> l.(i)
              | Indices ix -> string_of_int (fst ix.(i))))

(* Specifications and fitting *)

(* [below b x] and [above b x] are the greatest power of [b] not above [x > 0]
   and the least not below it. A power that is [x] ends the walk: in a base next
   to [1] the powers of many exponents round to one float. *)
let below base x =
  let i = ref (Float.to_int (Float.floor (Float.log x /. Float.log base))) in
  while Steps.power base !i > x do
    decr i
  done;
  while Steps.power base !i < x && Steps.power base (!i + 1) <= x do
    incr i
  done;
  Steps.power base !i

let above base x =
  let i = ref (Float.to_int (Float.ceil (Float.log x /. Float.log base))) in
  while Steps.power base !i < x do
    incr i
  done;
  while Steps.power base !i > x && Steps.power base (!i - 1) >= x do
    decr i
  done;
  Steps.power base !i

(* [settle round ends] is [round] applied to [ends] until they stop changing, at
   most ten times. *)
let settle round ends =
  let rec loop n ends =
    let ends' = round ends in
    if n = 1 || ends' = ends then ends' else loop (n - 1) ends'
  in
  loop 10 ends

let nice_floats tf a b =
  let keep x x' = if missing tf x' then x else x' in
  match tf with
  | Linear | Pow _ | Custom _ ->
      let round (a, b) =
        let st = Steps.step a b 10 in
        (keep a (Steps.floor_multiple st a), keep b (Steps.ceil_multiple st b))
      in
      settle round (a, b)
  | Log base -> (keep a (below base a), keep b (above base b))
  | Symlog c ->
      let lower x =
        if x > c then Float.max c (below 10. x)
        else if x < -.c then -.above 10. (-.x)
        else if x >= c then c
        else if x >= 0. then 0.
        else -.c
      in
      let upper x = 0. -. lower (-.x) in
      (keep a (lower a), keep b (upper b))

let nice_instants tz a b =
  let keep x f =
    match f x with x' -> x' | exception Invalid_argument _ -> x
  in
  let round (a, b) =
    let tenth = Steps.ns_diff b a /. 10. in
    let i = Steps.time_steps.(Steps.nearest_time_step tenth).interval in
    (keep a (Time.floor ~tz_offset_s:tz i), keep b (Time.ceil ~tz_offset_s:tz i))
  in
  settle round (a, b)

(* Wilkinson's coverage floor: "We prefer to set a floor on coverage, say, .75,
   so that we will never automatically select a data range that fills less than
   3/4 of a scale" (The Grammar of Graphics, 2nd ed., p. 97). *)
let coverage_floor = 0.75

(* [covers d d'] is [true] iff a length [d] covers at least the floor of a
   length [d'], both given as halves so that neither overflows. *)
let covers d d' = d /. d' >= coverage_floor

(* [floored len d d'] is the domain [d'] that rounds [d] outward if [d] covers
   the floor of it, and [d] otherwise. [len x y] is half the length from [x] to
   [y]. *)
let floored len (a, b) (a', b') =
  if covers (len a b) (len a' b') then (a', b') else (a, b)

(* [half_length tf a' b'] is half the length from [x] to [y] in the metric of
   [tf] on a domain within \[[a'];[b']\]. *)
let half_length tf a' b' =
  let t = forward tf a' b' in
  fun x y -> (t y /. 2.) -. (t x /. 2.)

(* [log_floats base a b] rounds \[[a];[b]\] to whole powers of [base] if both
   pass the floor, and otherwise to the nearest values outward of its log
   family, or, if fewer than five of these lie in it, as a linear domain
   rounds. *)
let log_floats base a b =
  let tf = Log base in
  let len = half_length tf a b in
  let keep x x' = if missing tf x' then x else x' in
  let powers = nice_floats tf a b in
  if covers (len a b) (len (fst powers) (snd powers)) then powers
  else
    let vs = Steps.log_family base a b in
    let inside =
      Array.fold_left (fun n v -> if a <= v && v <= b then n + 1 else n) 0 vs
    in
    let ends =
      if 2 * inside < Steps.log_count then nice_floats Linear a b
      else
        let lo = Array.fold_left (fun m v -> if v <= a then v else m) a vs in
        let hi = Array.fold_right (fun v m -> if v >= b then v else m) vs b in
        (lo, hi)
    in
    floored len (a, b) (keep a (fst ends), keep b (snd ends))

(* [from_zero tf a b] is \[[a];[b]\] widened to [0.], or, on a log scale, by
   half a power of the base below [a]. *)
let from_zero tf a b =
  match tf with
  | Log base ->
      let a' = a /. Float.sqrt base in
      ((if missing tf a' then a else a'), b)
  | _ when missing tf 0. -> (a, b)
  | _ -> (Float.min a 0., Float.max b 0.)

let fit_domain : type d. d t -> d domain -> d domain =
 fun s d ->
  let nice = Option.value ~default:true s.nice in
  match check_domain "fit" s.transform d with
  | Floats (a, b) ->
      let tf = s.transform in
      let a, b = if is_set s.zero then from_zero tf a b else (a, b) in
      if nice && not (is_constant tf a b) then
        let a, b =
          match tf with
          | Log base -> log_floats base a b
          | Linear | Symlog _ | Pow _ | Custom _ ->
              let ((a', b') as ends) = nice_floats tf a b in
              floored (half_length tf a' b') (a, b) ends
        in
        Floats (a, b)
      else Floats (a, b)
  | Instants (a, b) ->
      if nice && not (Time.equal a b) then
        let ends = nice_instants (tz_offset_s s) a b in
        let len x y = Steps.ns_diff y x /. 2. in
        let a, b = floored len (a, b) ends in
        Instants (a, b)
      else Instants (a, b)
  | Categories c -> Categories c

let fit observed s =
  let domain =
    match (s.domain, observed) with
    | (Some _ as d), _ -> d
    | None, None -> Some (default_domain s)
    | None, Some d -> Some (fit_domain s d)
  in
  { s with domain; nice = None; zero = None }

let with_domain d s =
  { s with domain = Some (check_domain "with_domain" s.transform d) }

(* Properties *)

let equal_pair (a, b) (a', b') = Float.equal a a' && Float.equal b b'

let equal_transform tf tf' =
  match (tf, tf') with
  | Linear, Linear -> true
  | Log b, Log b' | Symlog b, Symlog b' | Pow b, Pow b' -> Float.equal b b'
  | Custom c, Custom c' ->
      String.equal c.name c'.name
      && c.forward == c'.forward && c.inverse == c'.inverse
  | (Linear | Log _ | Symlog _ | Pow _ | Custom _), _ -> false

let equal_categories c c' =
  match (c, c') with
  | Labels l, Labels l' ->
      Array.length l = Array.length l' && Array.for_all2 String.equal l l'
  | Indices ix, Indices ix' ->
      Array.length ix = Array.length ix'
      && Array.for_all2
           (fun (i, t) (i', t') -> i = i' && String.equal t t')
           ix ix'
  | (Labels _ | Indices _), _ -> false

let equal_domain : type d. d domain -> d domain -> bool =
 fun d d' ->
  match (d, d') with
  | Floats (a, b), Floats (a', b') -> equal_pair (a, b) (a', b')
  | Instants (a, b), Instants (a', b') -> Time.equal a a' && Time.equal b b'
  | Categories c, Categories c' -> equal_categories c c'

let equal_array eq a a' =
  Array.length a = Array.length a' && Array.for_all2 eq a a'

let equal_steps s s' =
  match (s, s') with
  | `Ticks, `Ticks -> true
  | `At vs, `At vs' -> equal_array Float.equal vs vs'
  | (`Ticks | `At _), _ -> false

(* [pp_float] formats the fewest significant digits that read back. *)
let pp_float = Float_print.pp_exact

let pp_transform ppf = function
  | Linear -> Format.pp_print_string ppf "linear"
  | Log b -> Format.fprintf ppf "log %a" pp_float b
  | Symlog c -> Format.fprintf ppf "symlog %a" pp_float c
  | Pow e -> Format.fprintf ppf "pow %a" pp_float e
  | Custom c -> Format.fprintf ppf "custom %s" c.name

let pp_categories ppf = function
  | Labels l ->
      Format.fprintf ppf "@[<1>(labels%a)@]"
        (fun ppf -> Array.iter (Format.fprintf ppf "@ %S"))
        l
  | Indices ix ->
      Format.fprintf ppf "@[<1>(indices%a)@]"
        (fun ppf ->
          Array.iter (fun (i, t) -> Format.fprintf ppf "@ (%d %S)" i t))
        ix

let pp_domain : type d. Format.formatter -> d domain -> unit =
 fun ppf -> function
  | Floats (a, b) -> Format.fprintf ppf "%a %a" pp_float a pp_float b
  | Instants (a, b) -> Format.fprintf ppf "%a %a" Time.pp a Time.pp b
  | Categories c -> pp_categories ppf c

let pp_values pp_value =
  Format.pp_print_array ~pp_sep:Format.pp_print_space pp_value

let pp_steps ppf = function
  | `Ticks -> Format.pp_print_string ppf "ticks"
  | `At vs -> pp_values pp_float ppf vs

let pp_pair ppf (a, b) = Format.fprintf ppf "%a %a" pp_float a pp_float b
let pp_string ppf = Format.fprintf ppf "%S"
let pp_dash ppf d = Format.fprintf ppf "@[<1>(%a)@]" Dash.pp d

(* A property: its value in a scale, if set, and how two values compare and one
   prints. *)
type 'd field =
  | Field :
      property
      * ('d t -> 'a option)
      * ('a -> 'a -> bool)
      * (Format.formatter -> 'a -> unit)
      -> 'd field

(* [fields kind] is every property of a scale of [kind], in the order of
   {!type-property}. *)
let fields : type d. d kind -> d field list =
 fun kind ->
  let (equal_value, pp_value) :
      (d -> d -> bool) * (Format.formatter -> d -> unit) =
    match kind with
    | Quantitative -> (Float.equal, pp_float)
    | Temporal -> (Time.equal, Time.pp)
    | Categorical -> (String.equal, pp_string)
  in
  let pp_bool = Format.pp_print_bool and pp_int = Format.pp_print_int in
  let notation : Number.notation -> Number.notation -> bool = ( = ) in
  [
    Field (Name, (fun s -> s.name), String.equal, pp_string);
    Field (Transform, (fun s -> Some s.transform), equal_transform, pp_transform);
    Field (Domain, (fun s -> s.domain), equal_domain, pp_domain);
    Field (Nice, (fun s -> s.nice), Bool.equal, pp_bool);
    Field (Zero, (fun s -> s.zero), Bool.equal, pp_bool);
    Field (Clamp, (fun s -> s.clamp), Bool.equal, pp_bool);
    Field (Reverse, (fun s -> s.reverse), Bool.equal, pp_bool);
    Field (Steps, (fun s -> s.steps), equal_steps, pp_steps);
    Field
      (Ticks, (fun s -> s.ticks), equal_array equal_value, pp_values pp_value);
    Field (Notation, (fun s -> s.notation), notation, Number.pp_notation);
    Field (Padding, (fun s -> s.padding), Float.equal, pp_float);
    Field (Wrap, (fun s -> s.wrap), Int.equal, pp_int);
    Field (Tz_offset_s, (fun s -> s.tz_offset_s), Int.equal, pp_int);
    Field (Scheme, (fun s -> s.scheme), Scheme.equal, Scheme.pp);
    Field (Areas, (fun s -> s.areas), equal_pair, pp_pair);
    Field
      ( Symbols,
        (fun s -> s.symbols),
        equal_array Symbol.equal,
        pp_values Symbol.pp );
    Field
      (Dashes, (fun s -> s.dashes), equal_array Dash.equal, pp_values pp_dash);
    Field (Unknown, (fun s -> s.unknown), Color.equal, Color.pp);
  ]

let sets p s =
  List.exists
    (fun (Field (p', get, _, _)) -> p' = p && Option.is_some (get s))
    (fields s.kind)

let equal s s' =
  List.for_all
    (fun (Field (_, get, equal, _)) -> Option.equal equal (get s) (get s'))
    (fields s.kind)

(* Merging *)

let first o o' = match o with Some _ -> o | None -> o'

let union s s' =
  {
    s with
    name = first s.name s'.name;
    domain = first s.domain s'.domain;
    nice = first s.nice s'.nice;
    zero = first s.zero s'.zero;
    clamp = first s.clamp s'.clamp;
    reverse = first s.reverse s'.reverse;
    steps = first s.steps s'.steps;
    ticks = first s.ticks s'.ticks;
    notation = first s.notation s'.notation;
    padding = first s.padding s'.padding;
    wrap = first s.wrap s'.wrap;
    tz_offset_s = first s.tz_offset_s s'.tz_offset_s;
    scheme = first s.scheme s'.scheme;
    areas = first s.areas s'.areas;
    symbols = first s.symbols s'.symbols;
    dashes = first s.dashes s'.dashes;
    unknown = first s.unknown s'.unknown;
  }

let merge s s' =
  let differs (Field (_, get, equal, _)) =
    match (get s, get s') with
    | Some v, Some v' -> not (equal v v')
    | None, _ | _, None -> false
  in
  match List.find_opt differs (fields s.kind) with
  | Some (Field (p, _, _, _)) -> Error p
  | None -> Ok (union s s')

(* A domain [i] sets was checked against the transform of [i]; of the
   constraints on domains, only missing ends depend on the transform. *)
let imply : type d. d t -> d t -> d t =
 fun i s ->
  let domain =
    match i.domain with
    | Some (Floats (a, b)) when missing_end s.transform a b -> None
    | d -> d
  in
  union s { i with name = None; domain }

(* Missing values *)

let missing s x =
  match s.transform with
  | Custom _ ->
      (* The transform is an OCaml function: [x] is read to the host. *)
      let xs = Nx.to_array (Nx.place Nx.Host.on x) in
      let m =
        Nx.create Nx.bool (Nx.shape x) (Array.map (missing s.transform) xs)
      in
      Nx.place (Nx.placement x) m
  | Log _ -> Nx.logical_not (Nx.logical_and (Nx.isfinite x) (Nx.greater_s x 0.))
  | Linear | Symlog _ | Pow _ -> Nx.logical_not (Nx.isfinite x)

(* Formatting *)

let property_name = function
  | Name -> "name"
  | Transform -> "transform"
  | Domain -> "domain"
  | Nice -> "nice"
  | Zero -> "zero"
  | Clamp -> "clamp"
  | Reverse -> "reverse"
  | Steps -> "steps"
  | Ticks -> "ticks"
  | Notation -> "notation"
  | Padding -> "padding"
  | Wrap -> "wrap"
  | Tz_offset_s -> "tz_offset_s"
  | Scheme -> "scheme"
  | Areas -> "areas"
  | Symbols -> "symbols"
  | Dashes -> "dashes"
  | Unknown -> "unknown"

let pp_property ppf p = Format.pp_print_string ppf (property_name p)

let pp (type d) ppf (s : d t) =
  let head =
    match s.kind with
    | Quantitative -> fun ppf -> pp_transform ppf s.transform
    | Temporal -> fun ppf -> Format.pp_print_string ppf "time"
    | Categorical -> fun ppf -> Format.pp_print_string ppf "band"
  in
  let field ppf (Field (p, get, _, pp_v) : d field) =
    match (p, get s) with
    | Transform, _ | _, None -> ()
    | _, Some v -> Format.fprintf ppf "@ @[<1>(%a %a)@]" pp_property p pp_v v
  in
  Format.fprintf ppf "@[<1>(%t%a)@]" head
    (Format.pp_print_list ~pp_sep:(fun _ () -> ()) field)
    (fields s.kind)

(* Defined last, so that the constructors above are those of [tf]. *)
type transform =
  | Linear
  | Log of float
  | Symlog of float
  | Pow of float
  | Custom of string

let transform s : transform =
  match s.transform with
  | Linear -> Linear
  | Log b -> Log b
  | Symlog c -> Symlog c
  | Pow e -> Pow e
  | Custom c -> Custom c.name

let unclamped s = { s with clamp = None }

let along s a b r =
  let tf = s.transform in
  if missing_end tf a b then Float.nan else between tf a b r
