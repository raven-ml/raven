(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_float_text

type tick = { position : float; label : string; context : string option }
type t = { major : tick list; minor : float list; note : string option }

let err fn fmt =
  Format.kasprintf (fun s -> invalid_arg ("Ticks." ^ fn ^ ": " ^ s)) fmt

let check_notation (type d) fn notation (s : d Scale.t) =
  match (notation, Scale.kind s) with
  | None, _ | Some _, Scale.Quantitative -> ()
  | Some _, (Scale.Temporal | Scale.Categorical) ->
      err fn "a notation labels quantitative scales only"

(* Quantities *)

let ten_thousand = Decimal.pow10 false 4

let is_grouped ds =
  Array.exists (fun d -> Decimal.compare_mag d ten_thousand >= 0) ds

let write locale ~group ?(trim = false) notation precision d =
  Number.write locale (Number.v ~group ~trim notation precision) d

(* [p ds] is the exponent of the greatest power of ten every decimal of [ds] is
   a multiple of, [0] if every one is zero, and [e ds] the exponent of their
   largest magnitude, [0] if every one is zero. *)
let p ds =
  Array.fold_left
    (fun p (d : Decimal.t) ->
      if Decimal.is_zero d then p
      else Some (Int.min d.exp (Option.value ~default:d.exp p)))
    None ds
  |> Option.value ~default:0

let e ds =
  Array.fold_left
    (fun e d ->
      if Decimal.is_zero d then e
      else
        Some (Int.max (Decimal.mag d) (Option.value ~default:(Decimal.mag d) e)))
    None ds
  |> Option.value ~default:0

(* [offset ds e p] is the offset of the distinct decimals [ds], in increasing or
   decreasing order, if any. *)
let offset ds e p =
  let n = Array.length ds in
  let positive =
    Array.for_all (fun (d : Decimal.t) -> not (Decimal.is_zero d || d.neg)) ds
  and negative = Array.for_all (fun (d : Decimal.t) -> d.neg) ds in
  if n < 2 || (not (positive || negative)) || e - p + 1 <= 7 then None
  else
    let lo, hi =
      if Decimal.compare ds.(0) ds.(n - 1) < 0 then (ds.(0), ds.(n - 1))
      else (ds.(n - 1), ds.(0))
    in
    let q = Decimal.mag (Decimal.sub hi lo) + 1 in
    let o = Decimal.round Toward_zero q (if positive then lo else hi) in
    if Decimal.is_zero o then None else Some o

(* [exactly locale ~group notation d] writes [d] with the fewest digits that
   write it exactly in [notation]. *)
let exactly locale ~group notation (d : Decimal.t) =
  let digits = Int.max 1 (String.length d.digits) in
  write locale ~group ~trim:true notation (Significant digits) d

(* [alone locale ~group d] is [exactly] in the notation of a number no other is
   written with. *)
let alone locale ~group d =
  let small = Decimal.pow10 false (-4) and large = Decimal.pow10 false 6 in
  let plain =
    Decimal.is_zero d
    || (Decimal.compare_mag d small >= 0 && Decimal.compare_mag d large < 0)
  in
  exactly locale ~group (if plain then Number.Plain else Exponent) d

let is_even ds =
  let gap i = Decimal.sub ds.(i + 1) ds.(i) in
  let rec from i =
    i + 1 >= Array.length ds
    || (Decimal.compare (gap i) (gap 0) = 0 && from (i + 1))
  in
  from 1

(* [quantities ~bent locale notation ds] is the labels and note of [ds], [bent]
   if their scale spaces equal steps unequally. *)
let quantities ~bent locale notation ds =
  let p = p ds in
  match notation with
  | Some (Number.Plain as n) ->
      let group = is_grouped ds in
      (Array.map (write locale ~group n (Decimals (Int.max 0 (-p)))) ds, None)
  | Some (Percent as n) ->
      let group = is_grouped (Array.map (Decimal.shift 2) ds) in
      let decimals = Number.Decimals (Int.max 0 (-p - 2)) in
      (Array.map (write locale ~group n decimals) ds, None)
  | Some ((Exponent | Si) as n) ->
      (Array.map (exactly locale ~group:false n) ds, None)
  | None when bent && (not (is_even ds)) && offset ds (e ds) p = None ->
      (Array.map (alone locale ~group:(is_grouped ds)) ds, None)
  | None ->
      let e0 = e ds in
      let o = offset ds e0 p in
      let ds =
        match o with
        | Some o -> Array.map (fun d -> Decimal.sub d o) ds
        | None -> ds
      in
      let e = match o with Some _ -> e ds | None -> e0 in
      let k = if e < -4 || e > 5 then 3 * Decimal.floor_div e 3 else 0 in
      let ds = Array.map (Decimal.shift (-k)) ds in
      let group = is_grouped ds in
      let labels =
        Array.map (write locale ~group Plain (Decimals (Int.max 0 (k - p)))) ds
      in
      let factor =
        if k = 0 then None else Some ("×10" ^ Number.superscript k)
      in
      let offset =
        Option.map
          (fun (o : Decimal.t) ->
            (if o.neg then Locale.minus locale else "+")
            ^ alone locale ~group:true (Decimal.abs o))
          o
      in
      let note =
        match (factor, offset) with
        | Some f, Some o -> Some (f ^ " " ^ o)
        | (Some _ as n), None | None, (Some _ as n) -> n
        | None, None -> None
      in
      (labels, note)

(* Logarithms *)

(* [log_parts b x] is [Some (n, i)] if [x > 0.] is [n × b^i] as the kit computes
   it, for [n] from [1] to [b - 1] in an integer base, [n = 1] otherwise. *)
let log_parts b x =
  let i0 = Float.to_int (Float.floor (Float.log x /. Float.log b)) in
  let nmax = if Steps.is_integer_base b then Float.to_int b - 1 else 1 in
  let rec find i n =
    if i > i0 + 1 then None
    else if n > nmax then find (i + 1) 1
    else if Float.equal (Steps.multiple b n i) x then Some (n, i)
    else find i (n + 1)
  in
  find (i0 - 1) 1

let is_signed_power x =
  x = 0.
  || match log_parts 10. (Float.abs x) with Some (1, _) -> true | _ -> false

let is_logarithms tf vs =
  match (tf : Scale.transform) with
  | Log b -> Array.for_all (fun x -> Option.is_some (log_parts b x)) vs
  | Symlog _ -> Array.for_all is_signed_power vs
  | Linear | Pow _ | Custom _ -> false

let logarithms ~shortest locale notation base vs =
  match notation with
  | Some n -> Array.map (fun x -> exactly locale ~group:false n (shortest x)) vs
  | None when base = 10. ->
      let ds = Array.map shortest vs in
      let in_range (d : Decimal.t) =
        Decimal.is_zero d
        || Decimal.compare_mag d (Decimal.pow10 false (-3)) >= 0
           && Decimal.compare_mag d ten_thousand <= 0
      in
      if Array.for_all in_range ds then
        let group = is_grouped ds in
        Array.map (exactly locale ~group Plain) ds
      else Array.map (exactly locale ~group:false Exponent) ds
  | None ->
      let b =
        if base = Float.exp 1. then "e"
        else exactly locale ~group:false Plain (shortest base)
      in
      Array.map
        (fun x ->
          match log_parts base x with
          | Some (1, i) -> b ^ Number.superscript i
          | Some (n, i) -> string_of_int n ^ "×" ^ b ^ Number.superscript i
          | None -> assert false)
        vs

(* Time *)

(* The coarsest unit whose starts include every instant labelled. *)
type part = Years | Months | Days | Minutes | Seconds | Fraction of int

let time_unit tz (ts : Time.t array) =
  let fields t = (Time.to_date_time ~tz_offset_s:tz t, t.Time.nsec) in
  let all p = Array.for_all (fun t -> p (fields t)) ts in
  if
    all (fun (((_, m, d), (hh, mm, ss)), ns) ->
        m = 1 && d = 1 && hh = 0 && mm = 0 && ss = 0 && ns = 0)
  then Years
  else if
    all (fun (((_, _, d), (hh, mm, ss)), ns) ->
        d = 1 && hh = 0 && mm = 0 && ss = 0 && ns = 0)
  then Months
  else if
    all (fun ((_, (hh, mm, ss)), ns) -> hh = 0 && mm = 0 && ss = 0 && ns = 0)
  then Days
  else if all (fun ((_, (_, _, ss)), ns) -> ss = 0 && ns = 0) then Minutes
  else if all (fun (_, ns) -> ns = 0) then Seconds
  else
    let rec digits n =
      if
        n = 9
        || all (fun (_, ns) -> ns mod Int.of_float (Steps.pow10 (9 - n)) = 0)
      then n
      else digits (n + 1)
    in
    Fraction (digits 1)

let year locale y =
  if y < 0 then Locale.minus locale ^ string_of_int (-y) else string_of_int y

let times locale tz ts =
  let unit = time_unit tz ts in
  let label t =
    let (y, m, d), (hh, mm, ss) = Time.to_date_time ~tz_offset_s:tz t in
    let month = Locale.month locale m in
    match unit with
    | Years -> (year locale y, None)
    | Months -> (month, Some (year locale y))
    | Days -> (string_of_int d, Some (month ^ " " ^ year locale y))
    | Minutes ->
        (Printf.sprintf "%02d:%02d" hh mm, Some (string_of_int d ^ " " ^ month))
    | Seconds ->
        (Printf.sprintf ":%02d" ss, Some (Printf.sprintf "%02d:%02d" hh mm))
    | Fraction n ->
        ( Locale.decimal locale
          ^ String.sub (Printf.sprintf "%09d" t.Time.nsec) 0 n,
          Some (Printf.sprintf "%02d:%02d:%02d" hh mm ss) )
  in
  let labels = Array.map label ts in
  Array.mapi
    (fun i (l, c) ->
      match c with
      | Some _ when i > 0 && Option.equal String.equal c (snd labels.(i - 1)) ->
          (l, None)
      | _ -> (l, c))
    labels

(* Labelling *)

(* [label ~shortest locale notation s vs] is the labels, contexts and note of
   the values [vs] of [s], in their order, [shortest] computing
   [Decimal.shortest]. *)
let label : type d.
    shortest:(float -> Decimal.t) ->
    Locale.t ->
    Number.notation option ->
    d Scale.t ->
    d array ->
    (string * string option) array * string option =
 fun ~shortest locale notation s vs ->
  match Scale.kind s with
  | Quantitative ->
      let tf = Scale.transform s in
      if is_logarithms tf vs then
        let base = match tf with Log b -> b | _ -> 10. in
        ( Array.map
            (fun l -> (l, None))
            (logarithms ~shortest locale notation base vs),
          None )
      else
        let bent =
          match tf with
          | Pow _ | Custom _ -> true
          | Linear | Log _ | Symlog _ -> false
        in
        let labels, note =
          quantities ~bent locale notation (Array.map shortest vs)
        in
        (Array.map (fun l -> (l, None)) labels, note)
  | Temporal -> (times locale (Scale.tz_offset_s s) vs, None)
  | Categorical ->
      let (Categories c) = Scale.domain s in
      let text =
        match c with
        | Labels _ -> Fun.id
        | Indices ix ->
            let texts = Hashtbl.create (Array.length ix) in
            Array.iter
              (fun (i, t) -> Hashtbl.replace texts (string_of_int i) t)
              ix;
            Hashtbl.find texts
      in
      (Array.map (fun v -> (text v, None)) vs, None)

(* [arrange s vs] is the values of [vs] in the domain of [s] and not missing for
   it, each once, with their positions, in increasing order of positions. *)
let arrange : type d. d Scale.t -> d array -> d array * float array =
 fun s vs ->
  let norm = Scale.normalize s in
  let ((inside, compare) : (d -> bool) * (d -> d -> int)) =
    match Scale.domain s with
    | Floats (a, b) -> ((fun v -> a <= v && v <= b), Float.compare)
    | Instants (a, b) ->
        ((fun v -> Time.compare a v <= 0 && Time.compare v b <= 0), Time.compare)
    | Categories _ -> ((fun _ -> true), String.compare)
  in
  let vs =
    List.filter
      (fun v -> inside v && not (Float.is_nan (norm v)))
      (Array.to_list vs)
  in
  let rec dedup = function
    | v :: (w :: _ as rest) ->
        if compare v w = 0 then dedup (v :: List.tl rest) else v :: dedup rest
    | l -> l
  in
  let vs = dedup (List.sort compare vs) in
  let placed =
    List.stable_sort
      (fun (_, p) (_, q) -> Float.compare p q)
      (List.map (fun v -> (v, norm v)) vs)
  in
  (Array.of_list (List.map fst placed), Array.of_list (List.map snd placed))

let ticks_of positions labels note minor =
  let major =
    List.init (Array.length positions) (fun i ->
        let label, context = labels.(i) in
        { position = positions.(i); label; context })
  in
  { major; minor; note }

let of_values ?(locale = Locale.default) ?notation s vs =
  check_notation "of_values" notation s;
  let vs, positions = arrange s vs in
  let labels, note = label ~shortest:Decimal.shortest locale notation s vs in
  ticks_of positions labels note []

(* Choosing *)

module Strings = Hashtbl.Make (String)
module Floats = Hashtbl.Make (Float)

(* Constructor and field order decide ties: family, skip, step preference,
   coarsest step first where it varies, then offset. Powers come before decimal
   steps, whose minor ticks crowd at the ends of a log or symlog axis. Round
   values are only compared with one another. *)
type order =
  | Powers of int * int
  | Signed_powers of int
  | Decimal of int * int * int * int
  | Calendar of int * int * int * int
  | Round of int

(* What an axis owes its reader before any score, best first: two labels, which
   give its scale, and the origin among them if the domain holds it; two labels;
   one. *)
type rank = Origin | Two | One

type 'd best = {
  rank : rank;
  score : float;
  n : int;
  key : order;
  positions : float array;
  labels : (string * string option) array;
  note : string option;
  minor : unit -> 'd array;
}

type 'd search = {
  s : 'd Scale.t;
  norm : 'd -> float;
  length : float;
  rho_t : float;
  rho_s : float; (* What the spacing alone aims for, no less than [rho_t]. *)
  most : float; (* No more ticks than this have labels apart. *)
  locale : Locale.t;
  notation : Number.notation option;
  extent : string -> float;
  shortest : float -> Decimal.t;
  value : Steps.step -> int -> float;
  origin : ('d -> bool) option;
  mutable best : 'd best option;
}

let tick_extent st (l, c) =
  match c with
  | None -> st.extent l
  | Some c -> Float.max (st.extent l) (st.extent c)

(* The most ticks an axis shows, however long: a reader takes in no more on one
   axis. The cap also bounds the search: without it, an axis of billions of
   points would make candidates of billions of ticks. *)
let most_ticks = 100.

(* The most ticks the density aims for. At half the cap, [ρt <= 49], and every
   candidate the cap discards, of at least [101] ticks over a span of at most
   [1], has [ρ >= 100 > 2 ρt] and a negative density: the cap only discards what
   the score rates as too dense. A target at the cap would favour any candidate
   of a hundred ticks, such as the odd multiples of [0.005] on \[[0];[1]\], over
   the multiples of [0.02]. *)
let most_aimed = most_ticks /. 2.

(* [beats st rank score n key] is [true] iff a candidate of [n] ticks, [rank],
   [score] and order [key] is better than the best so far. *)
let beats st rank score n key =
  match st.best with
  | None -> true
  | Some b ->
      let c = Stdlib.compare rank b.rank in
      c < 0
      || c = 0
         && (score > b.score
            || score = b.score
               && (n < b.n || (n = b.n && Stdlib.compare key b.key < 0)))

(* [can_beat st rank ub] is [true] iff a candidate of a rank at best [rank] and
   a score at most [ub] may be chosen. *)
let can_beat st rank ub =
  match st.best with
  | None -> true
  | Some b ->
      let c = Stdlib.compare rank b.rank in
      c < 0 || (c = 0 && ub >= b.score)

(* [density_bound st n] bounds the density of a candidate of at least [n] ticks,
   whose positions span at most [1]. *)
let density_bound st n =
  if n -. 1. > st.rho_t then 2. -. ((n -. 1.) /. st.rho_t) else 1.

(* The weights of simplicity, coverage and density in a score, after Talbot, Lin
   and Hanrahan. *)
let w_simplicity = 0.25
let w_coverage = 0.2
let w_density = 0.5
let score s c d = (w_simplicity *. s) +. (w_coverage *. c) +. (w_density *. d)

(* [worth st ~rank s_max n] is [true] iff a candidate of a rank at best [rank],
   a simplicity at most [s_max] and at least [n] ticks may be chosen: its
   coverage is at most [1]. *)
let worth st ?(rank = Origin) s_max n =
  n <= st.most && can_beat st rank (score s_max 1. (density_bound st n))

(* The skips of a family are [1] to [most_skip]. *)
let most_skip = 10

let overlaps st positions labels =
  let rec loop k =
    k + 1 < Array.length positions
    && ((positions.(k + 1) -. positions.(k)) *. st.length
        < (tick_extent st labels.(k) +. tick_extent st labels.(k + 1)) /. 2.
       || loop (k + 1))
  in
  loop 0

let sq x = x *. x

(* [increasing st vs] is the values [vs], increasing or decreasing, and their
   positions, both in increasing order of the positions. *)
let increasing st vs =
  let n = Array.length vs in
  let positions = Array.map st.norm vs in
  if n > 0 && positions.(0) > positions.(n - 1) then
    let rev a = Array.init n (fun i -> a.(n - 1 - i)) in
    (rev vs, rev positions)
  else (vs, positions)

(* [read labels] is how many ticks a reader's work on [labels] is worth: a
   context after the first counts as two, or the weeks that name each month
   again would be chosen over months. *)
let read labels =
  let count = Array.fold_left (fun k (_, c) -> k + Bool.to_int (c <> None)) in
  Array.length labels + (2 * Int.max 0 (count 0 labels - 1))

(* [consider st ~s_term ~key ~minor vs] scores the candidate of the distinct
   values [vs], increasing, and keeps it if it is the best so far. Labels are
   made and measured only for a candidate that would be. *)
let consider st ~s_term ~key ~minor vs =
  let n = Array.length vs in
  if n > 0 && Float.of_int n <= st.most then begin
    let vs, positions = increasing st vs in
    let p1 = positions.(0) and pn = positions.(n - 1) in
    let c = 1. -. (50. *. (sq (1. -. pn) +. sq p1)) in
    let rho k = if n = 1 then 1. else Float.of_int (k - 1) /. (pn -. p1) in
    let d = 2. -. Float.max (rho n /. st.rho_t) (st.rho_t /. rho n) in
    (* At least its score: contexts, known with the labels, only lower it. *)
    let bound = score s_term c d in
    let rank =
      match st.origin with
      | _ when n = 1 -> One
      | Some is_origin when not (Array.exists is_origin vs) -> Two
      | _ -> Origin
    in
    if beats st rank bound n key then
      let labels, note =
        label ~shortest:st.shortest st.locale st.notation st.s vs
      in
      let d = Float.min d (2. -. (rho (read labels) /. st.rho_s)) in
      let score = score s_term c d in
      if beats st rank score n key && not (overlaps st positions labels) then
        st.best <- Some { rank; score; n; key; positions; labels; note; minor }
  end

(* [residue i j] is [i] modulo [j > 0], in \[[0];[j - 1]\]. *)
let residue i j = ((i mod j) + j) mod j

(* Decimal steps: [q] of [Q] as a step [m × 10^(z + dk)] at the exponent [z],
   and the step of its minor ticks. *)
let q_steps = [| (1, 0); (5, 0); (2, 0); (25, -1) |]
let q_minor_steps = [| (2, -1); (1, 0); (5, -1); (5, -1) |]

(* [q_rank i] is the simplicity [q_steps.(i)] loses to the first. *)
let q_rank i = Float.of_int i /. Float.of_int (Array.length q_steps - 1)

(* [skips_to_q j i] is [true] iff [j] times the step [q_steps.(i)] is a step of
   [Q] at some power of ten: the skip [2] turns the step [0.1] into [0.2], a
   step of [Q], and the skip [3] into [0.3], which is not. *)
let skips_to_q j i =
  let rec mantissa n = if n mod 10 = 0 then mantissa (n / 10) else n in
  Array.exists (fun (m, _) -> m = mantissa (j * fst q_steps.(i))) q_steps

(* [decimal_steps st ~minor (a, b)] is the search of the decimal steps in two
   parts: a candidate of one tick, then every other. [minor s] is the minor
   ticks of a candidate whose steps have the parts [s]. *)
let decimal_steps st ~minor (a, b) =
  let mag = Float.max (Float.abs a) (Float.abs b) in
  let z_top = Float.to_int (Float.floor (Float.log10 mag)) + 2 in
  let half = (b /. 2.) -. (a /. 2.) in
  let ulp = mag -. Float.pred mag in
  let step (m, dk) z = { Steps.m; k = z + dk } in
  let simplicity i j = 1. -. q_rank i -. Float.of_int j in
  (* Every step holds zero. A skip that keeps it is a coarser step. *)
  let rank j = if j > 1 && a <= 0. && 0. <= b then Two else Origin in
  let candidate s j i z r =
    let vs = Steps.multiples ~value:st.value ~skip:j ~offset:r s a b in
    let minor () = minor (if j > 1 then s else step q_minor_steps.(i) z) in
    consider st ~s_term:(simplicity i j) ~key:(Decimal (j, i, -z, r)) ~minor vs
  in
  (* A lone tick: [j] beyond the multiples of the coarsest power of ten that has
     one in the domain. *)
  let rec seed z =
    let s = step q_steps.(0) z in
    match Steps.multiples ~value:st.value s a b with
    | [||] -> seed (z - 1)
    | vs ->
        let first = Float.to_int (Float.round (Steps.index s vs.(0))) in
        let j =
          Float.to_int (Float.round (Steps.index s vs.(Array.length vs - 1)))
          - first + 1
        in
        candidate s j 0 z (residue first j)
  in
  let rec descend j i z =
    let s = step q_steps.(i) z in
    (* A step wider than the largest magnitude can only give zero. Where zero is
       in the domain the seed already has it at the simplest step. *)
    if st.value s 1 > mag then descend j i (z - 1)
    else
      (* Rounding moves a multiple by at most half an ulp, so consecutive
         distinct ticks are at most [gap] apart. Allow a gap for the two ends
         and one for rounding the span. Divide before doubling: a full span can
         overflow and half a gap can underflow. *)
      let gap = ulp +. Float.succ (st.value s j) in
      let n_lb = (2. *. (half /. gap)) -. 2. in
      if
        worth st ~rank:(rank j) (simplicity i j) n_lb
        && not (Steps.is_fine s a b)
      then begin
        for r = 0 to j - 1 do
          candidate s j i z r
        done;
        descend j i (z - 1)
      end
  in
  let search () =
    for j = 1 to most_skip do
      for i = 0 to Array.length q_steps - 1 do
        if skips_to_q j i && worth st ~rank:(rank j) (simplicity i j) 0. then
          descend j i z_top
      done
    done
  in
  ((fun () -> seed z_top), search)

(* The steps between the exponents of labelled powers: each as [m], in a step [m
   × 10^z], and the step of its minor ticks in tenths of [10^z]. *)
let exponent_steps = [ (1, 2); (2, 5); (3, 10); (4, 10); (5, 10); (6, 10) ]

(* [exponent_stepped st ~width ~least ~key ~minor f] considers, for each step
   [k] of exponents up to [width], the candidate [f k] of at least [least k]
   ticks, with the minor ticks [minor k m] of the step [m], which divides [k]. A
   reader counts in any of these steps, so none is simpler than another. *)
let exponent_stepped st ~width ~least ~key ~minor f =
  let rec decades p =
    if p <= width then begin
      List.iter
        (fun (m, tenths) ->
          let k = m * p in
          if k <= width && worth st 0. (least k) then
            let minor () = minor k (Int.max 1 (tenths * p / 10)) in
            consider st ~s_term:0. ~key:(key k) ~minor (f k))
        exponent_steps;
      decades (10 * p)
    end
  in
  decades 1

(* [has_exponents base (a, b)] is [true] iff the exponents that [base] has in
   \[[a];[b]\] are floats: past [2^53], which only a base next to [1] reaches,
   [Float.pow] would take another. *)
let has_exponents base (a, b) =
  let exponent x = Float.abs (Float.log x /. Float.log base) in
  Float.max (exponent a) (exponent b) <= 0x1p53

let powers_family st base (a, b) =
  let lb = Float.log base in
  let e_lo = Float.to_int (Float.floor (Float.log a /. lb)) - 1
  and e_hi = Float.to_int (Float.ceil (Float.log b /. lb)) + 1 in
  (* [multiples ns k] is the [n × base^i] inside the domain for [n] in [ns] and
     the multiples [i] of [k]. *)
  let multiples ns k =
    Steps.collect (fun push ->
        for i = -(-e_lo / k) - 1 to (e_hi / k) + 1 do
          List.iter
            (fun n ->
              let x = Steps.multiple base n (i * k) in
              if a <= x && x <= b then push x)
            ns
        done)
  in
  let integer = Steps.is_integer_base base in
  let by =
    if integer then List.init (Float.to_int base - 2) (fun n -> n + 2) else []
  in
  (* At least [inside] consecutive powers lie in the domain, and a candidate
     whose least number of ticks already scores too low is not made. *)
  let inside =
    Float.floor (Float.log b /. lb) -. Float.ceil (Float.log a /. lb) -. 1.
  in
  let form i ns ~minor =
    let per = Float.of_int (List.length ns) in
    let s_term = -.Float.of_int i /. 2. in
    if worth st s_term (per *. (inside -. 1.)) then
      consider st ~s_term ~key:(Powers (i, 1)) ~minor (multiples ns 1)
  in
  if base = 10. then
    form 1 [ 1; 2; 5 ] ~minor:(fun () -> multiples [ 3; 4; 6; 7; 8; 9 ] 1);
  if by <> [] then form 2 (1 :: by) ~minor:(fun () -> [||]);
  exponent_stepped st
    ~width:(e_hi - e_lo + 1)
    ~least:(fun k -> Float.floor (inside /. Float.of_int k))
    ~key:(fun k -> Powers (0, k))
    ~minor:(fun k m -> if k = 1 then multiples by 1 else multiples [ 1 ] m)
    (multiples [ 1 ])

(* [signed_exponents c (a, b) sign] is the exponents [i], increasing, of the
   powers of ten of magnitude at least [c] whose values [sign × 10^i] lie in
   \[[a];[b]\]. *)
let signed_exponents c (a, b) sign =
  List.filter
    (fun i ->
      let p = Steps.pow10 i in
      p >= c && a <= sign *. p && sign *. p <= b)
    (List.init 632 (fun i -> i - 323))

(* [signed_powers (a, b) ~pos ~neg keep] is, increasing, the negated powers of
   the exponents [neg], [0.] if it lies in \[[a];[b]\], and the powers of the
   exponents [pos], of the exponents that [keep] keeps. *)
let signed_powers (a, b) ~pos ~neg keep =
  Array.of_list
    (List.concat
       [
         List.rev_map (fun i -> -.Steps.pow10 i) (List.filter keep neg);
         (if a <= 0. && 0. <= b then [ 0. ] else []);
         List.map Steps.pow10 (List.filter keep pos);
       ])

(* [signed_parts c (a, b)] is the powers that stand for the parts of a decimal
   step where these would all lie at the ends of the axis: about ten of a sign,
   evenly apart from the greatest down. *)
let signed_parts c (a, b) =
  let pos = signed_exponents c (a, b) 1. in
  let neg = signed_exponents c (a, b) (-1.) in
  let all = pos @ neg in
  let last = List.fold_left Int.max min_int all in
  let first = List.fold_left Int.min last all in
  let apart = 1 + ((last - first) / 10) in
  signed_powers (a, b) ~pos ~neg (fun i -> (last - i) mod apart = 0)

let signed_family st c (a, b) =
  let pos = signed_exponents c (a, b) 1. in
  let neg = signed_exponents c (a, b) (-1.) in
  let width =
    match List.sort Int.compare (pos @ neg) with
    | [] -> 1
    | first :: _ as l -> List.nth l (List.length l - 1) - first + 1
  in
  let powers keep = signed_powers (a, b) ~pos ~neg keep in
  exponent_stepped st ~width
    ~least:(fun _ -> 0.)
    ~key:(fun k -> Signed_powers k)
    ~minor:(fun _ m -> powers (fun i -> i mod m = 0))
    (* [c] ends the linear part around zero, too near zero for a label. *)
    (fun k -> powers (fun i -> i mod k = 0 && Steps.pow10 i > c))

(* [roundest st p q] is a value of \[[p];[q]\] and the step it is a multiple of:
   [0.], or else a multiple of the coarsest step of [1], [2] or [5] times a
   power of ten that has one, the nearer to the middle on the axis of the two
   that a step of [2] can have. *)
let roundest st p q =
  let mid = (st.norm p +. st.norm q) /. 2. in
  let off x = Float.abs (st.norm x -. mid) in
  let nearer x y = if off y < off x then y else x in
  let rec descend k = function
    | [] -> descend (k - 1) [ 5; 2; 1 ]
    | m :: ms -> (
        let step = { Steps.m; k } in
        match Steps.multiples ~value:st.value step p q with
        | [||] -> descend k ms
        | vs -> (Array.fold_left nearer vs.(0) vs, st.value step 1))
  in
  if p <= 0. && 0. <= q then (0., Float.infinity)
  else
    let mag = Float.max (Float.abs p) (Float.abs q) in
    descend (Float.to_int (Float.floor (Float.log10 mag)) + 1) [ 1 ]

(* A place on an axis: a tick at its value, or an end of the axis. *)
type place = Tick of float * float | End of float

(* [fill st gap l r vs] adds to the front of [vs] the ticks at values that go
   between the places [l] and [r], [gap] apart or more: the roundest there is
   room for, and those on each side of it. A reader reaches a value from the
   ticks beside it, so one that is not a step of its own away from either is
   left out, or ten where one side is an end, which has no label. *)
let rec fill st gap l r vs =
  let position = function Tick (u, _) | End u -> u in
  let u = position l and v = position r in
  let p = Float.max 0. (u +. gap) and q = Float.min 1. (v -. gap) in
  if p > q then vs
  else
    match (Scale.invert st.s p, Scale.invert st.s q) with
    | None, _ | _, None -> vs
    | Some p, Some q ->
        (* The inverse of a place on the axis can round to outside the
           domain. *)
        let (Floats (a, b)) = Scale.domain st.s in
        let inside x = Float.min b (Float.max a x) in
        let p = inside p and q = inside q in
        let x, step = roundest st (Float.min p q) (Float.max p q) in
        let w = st.norm x in
        let steps y = Float.abs (x -. y) /. step in
        let near =
          match (l, r) with
          | Tick (_, y), Tick (_, z) -> Float.min (steps y) (steps z) < 1.5
          | Tick (_, y), End _ | End _, Tick (_, y) -> steps y < 10.5
          | End _, End _ -> true
        in
        (* Half a gap is room for the rounding of [invert]. *)
        let has_room = u +. (gap /. 2.) <= w && w <= v -. (gap /. 2.) in
        if near && has_room then
          let x = Tick (w, x) in
          fill st gap l x (x :: fill st gap x r vs)
        else vs

(* [round_family st] considers round values, for numbers of gaps up to twice
   what the density aims for. Ticks take longer the more there are, so past [32]
   a number is a sixteenth more than the last: nearly the same number of gaps
   gives nearly the same ticks. *)
let round_family st =
  let values ticks =
    List.filter_map (function Tick (_, x) -> Some x | End _ -> None) ticks
    |> Array.of_list
  in
  let most = Float.to_int (2. *. st.rho_t) in
  let rec from n =
    if n <= most then begin
      let gap = 1. /. Float.of_int n in
      let first = End (-.gap) and last = End (1. +. gap) in
      let ticks = fill st gap first last [] in
      let rec parts l = function
        | [] -> fill st (gap /. 5.) l last []
        | r :: rest -> fill st (gap /. 5.) l r (parts r rest)
      in
      consider st ~s_term:0. ~key:(Round n)
        ~minor:(fun () -> values (parts first ticks))
        (values ticks);
      from (n + Int.max 1 (n / 16))
    end
  in
  from 1

(* [bare b] is the widest part of the axis without a tick of [b] between two
   ticks, and the widest beside an end. *)
let bare b =
  let ps = b.positions in
  let n = Array.length ps in
  let between = ref 0. in
  for i = 1 to n - 1 do
    between := Float.max !between (ps.(i) -. ps.(i - 1))
  done;
  (!between, Float.max ps.(0) (1. -. ps.(n - 1)))

(* [round_if_bare st] is the search of round values once even steps are
   searched. A reader counts in even steps, so these stay where every place is
   within a quarter of the axis of a tick, and where round values leave a part
   as wide without one. *)
let round_if_bare st =
  match st.best with
  | None -> ()
  | Some even ->
      let between, beside = bare even in
      if between >= 0.5 || beside >= 0.25 then (
        let round = { st with best = None } in
        round_family round;
        match round.best with
        | None -> ()
        | Some r ->
            let widest (between, beside) = Float.max between beside in
            let c = Stdlib.compare r.rank even.rank in
            if c < 0 || (c = 0 && widest (bare r) < widest (between, beside))
            then st.best <- round.best)

(* [calendar_family st tz (a, b)] considers ticks [j] times an interval of the
   table apart, where {!Steps.every} puts them. *)
let calendar_family st tz ((a : Time.t), (b : Time.t)) =
  let steps = Steps.time_steps in
  let count = Array.length steps in
  let length = Steps.ns_diff b a in
  let within interval = Time.range ~tz_offset_s:tz interval a b in
  let simplicity (e : Steps.time_step) j =
    1. -. (Float.of_int (e.i - 1) /. Float.of_int (e.n - 1)) -. Float.of_int j
  in
  let candidate j idx r vs =
    let e = steps.(idx) in
    let minor () =
      if j > 1 then within e.interval
      else
        match Steps.minor_step e with
        | Some m -> within m.interval
        | None -> [||]
    in
    consider st ~s_term:(simplicity e j)
      ~key:(Calendar (j, e.i, -idx, r))
      ~minor vs
  in
  (* A lone tick: the first boundary of the coarsest interval that has one,
     skipping as many as it has. *)
  let rec seed idx =
    match within steps.(idx).interval with
    | [||] -> seed (idx - 1)
    | vs -> candidate (Array.length vs) idx 0 [| vs.(0) |]
  in
  (* The candidates [j] times the interval [idx] apart, from each of its first
     [j] boundaries if any starts them or if [free]. *)
  let step ~free j idx =
    let e = steps.(idx) in
    let span = Float.of_int j *. e.longest in
    let n_lb = ((length -. (2. *. span)) /. span) +. 1. in
    if worth st (simplicity e j) n_lb then
      match Steps.every e j with
      | `Uneven -> ()
      | `Multiples interval when not free -> candidate j idx 0 (within interval)
      | `Multiples _ | `Any_start ->
          let vs = within e.interval in
          let n = Array.length vs in
          for r = 0 to Int.min j n - 1 do
            let from_r = Array.init ((n - r + j - 1) / j) in
            candidate j idx r (from_r (fun k -> vs.(r + (k * j))))
          done
  in
  let search ~free =
    for j = 1 to most_skip do
      for rank = 1 to 4 do
        for idx = count - 1 downto 0 do
          if steps.(idx).i = rank then step ~free j idx
        done
      done
    done
  in
  seed (count - 1);
  search ~free:false;
  (* A lone tick shows no scale: two do, even off the multiples. *)
  match st.best with
  | Some { rank = One; _ } -> search ~free:true
  | Some _ | None -> ()

(* Density references *)

(* About ten values of the scale's own family, whose labels set the density
   target of [choose]. *)
let reference_count = 10

(* The multiples of the decimal step for a tenth of \[[a];[b]\], the step a nice
   domain rounds to. *)
let decimal_reference a b = Steps.multiples (Steps.step a b reference_count) a b

(* The log family's values inside \[[a];[b]\], and the decimal reference if they
   are fewer than half of ten. *)
let log_reference base a b =
  let inside v = a <= v && v <= b in
  let vs =
    Steps.collect (fun push ->
        Array.iter
          (fun v -> if inside v then push v)
          (Steps.log_family base a b))
  in
  if 2 * Array.length vs < reference_count then decimal_reference a b else vs

(* The signed powers whose exponents are multiples of the least stride [k] that
   gives at most ten values, or of the one that gives the fewest; and the
   decimal reference if that gives fewer than two values. *)
let symlog_reference c a b =
  let pos = signed_exponents c (a, b) 1. in
  let neg = signed_exponents c (a, b) (-1.) in
  let zero = a <= 0. && 0. <= b in
  let span = List.fold_left (fun m i -> Int.max m (Int.abs i)) 0 (pos @ neg) in
  let size k =
    let n l = List.length (List.filter (fun i -> i mod k = 0) l) in
    (if zero then 1 else 0) + n pos + n neg
  in
  let rec stride r best =
    let k = Steps.stride r in
    let n = size k in
    if n <= reference_count then k
    else
      let best =
        match best with Some (_, m) when m <= n -> best | _ -> Some (k, n)
      in
      if k > span then fst (Option.get best) else stride (r + 1) best
  in
  let k = stride 0 None in
  let vs = signed_powers (a, b) ~pos ~neg (fun i -> i mod k = 0) in
  if Array.length vs < 2 then decimal_reference a b else vs

(* [strides st names] chooses the least stride of at most [most_ticks] ticks
   whose labels do not overlap. A reader cannot place a category between two
   labels, so a band axis labels as many categories as have room. *)
let strides st names =
  let n = Array.length names in
  let rec go r =
    let k = Steps.stride r in
    let count = (n + k - 1) / k in
    if Float.of_int count > most_ticks then go (r + 1)
    else
      let vs, positions =
        increasing st (Array.init count (fun i -> names.(i * k)))
      in
      let labels, note =
        label ~shortest:st.shortest st.locale st.notation st.s vs
      in
      if overlaps st positions labels then go (r + 1)
      else ticks_of positions labels note []
  in
  go 0

let choose (type d) ?(locale = Locale.default) ?notation ?(spacing = 0.) ~length
    ~measure (s : d Scale.t) : t =
  if not (Float.is_finite length && length > 0.) then
    err "choose" "length %a is not finite and positive" Float_print.pp length;
  if not (Float.is_finite spacing && spacing >= 0.) then
    err "choose" "spacing %a is not finite and non-negative" Float_print.pp
      spacing;
  check_notation "choose" notation s;
  let extents = Strings.create 64 in
  let extent l =
    match Strings.find_opt extents l with
    | Some e -> e
    | None ->
        let e = measure l in
        if not (Float.is_finite e && e > 0.) then
          err "choose" "the extent %a of %S is not finite and positive"
            Float_print.pp e l;
        Strings.add extents l e;
        e
  in
  (* The decimals and the exactly rounded multiples one search reads again and
     again. A multiple that one float operation rounds is cheaper to compute
     than to look up. *)
  let shortest =
    let table = Floats.create 64 in
    fun x ->
      match Floats.find_opt table x with
      | Some d -> d
      | None ->
          let d = Decimal.shortest x in
          Floats.add table x d;
          d
  in
  let value =
    let table = Hashtbl.create 64 in
    let exact n k approx =
      match Hashtbl.find_opt table (n, k) with
      | Some y -> y
      | None ->
          let y = Decimal.nearest n k approx in
          Hashtbl.add table (n, k) y;
          y
    in
    Steps.value ~exact
  in
  (* A label has a digit or is wider than one, so more ticks than fit with a
     digit each overlap. Without this bound an axis too short for two labels
     would have its search label every step of up to [most_ticks] ticks. *)
  let most =
    let digit d = extent (string_of_int d) in
    let least = List.fold_left Float.min infinity (List.init 10 digit) in
    if least > 0. then Float.min most_ticks (Float.floor (length /. least) +. 2.)
    else most_ticks
  in
  (* What a reader counts from, if the domain holds it: [0.], or [1.] on a log
     scale, which has no zero. *)
  let origin : (d -> bool) option =
    match Scale.domain s with
    | Floats (a, b) ->
        let o = match Scale.transform s with Log _ -> 1. | _ -> 0. in
        if a <= o && o <= b then Some (Float.equal o) else None
    | Instants _ | Categories _ -> None
  in
  let st =
    {
      s;
      norm = Scale.normalize s;
      length;
      rho_t = 1.;
      rho_s = 1.;
      most;
      locale;
      notation;
      extent;
      shortest;
      value;
      origin;
      best = None;
    }
  in
  let chosen st =
    match st.best with
    | None -> assert false
    | Some best ->
        let _, positions = arrange s (best.minor ()) in
        let minor =
          List.filter
            (fun p -> not (Array.exists (Float.equal p) best.positions))
            (Array.to_list positions)
        in
        ticks_of best.positions best.labels best.note
          (List.sort_uniq Float.compare minor)
  in
  (* [continuous a reference search] is the ticks of a continuous domain from
     [a]. The labels of the values [reference ()], those a nice domain rounds
     to, set the density target: [m] ticks of their mean extent fill half the
     axis, and [ρt] is the lesser of their [m - 1] intervals and the [length /
     spacing] intervals that fit at the spacing. *)
  let continuous a reference search =
    let u = st.norm a in
    if Float.is_nan u then ticks_of [||] [||] None []
    else if Float.equal u 0.5 then
      (* Only a constant domain normalises an end to [0.5]. *)
      let labels, note = label ~shortest locale notation s [| a |] in
      ticks_of [| 0.5 |] labels note []
    else
      (* Every reference holds a value of a domain that is not constant, so
         [mean] is a number. *)
      let reference, _ = arrange s (reference ()) in
      let labels, _ = label ~shortest locale notation s reference in
      let mean =
        Array.fold_left (fun m (l, _) -> m +. extent l) 0. labels
        /. Float.of_int (Array.length labels)
      in
      let m = Float.min (length /. (2. *. mean)) most_aimed in
      let rho_s = Float.max 1. (length /. spacing) in
      let rho_t = Float.max 1. (Float.min (m -. 1.) rho_s) in
      let st = { st with rho_t; rho_s } in
      search st;
      chosen st
  in
  match Scale.domain s with
  | Floats (a, b) ->
      let tf = Scale.transform s in
      let reference () =
        match tf with
        | Linear | Pow _ | Custom _ -> decimal_reference a b
        | Log base -> log_reference base a b
        | Symlog c -> symlog_reference c a b
      in
      continuous a reference (fun st ->
          (* A lone tick, then the powers, bound the decimal steps; the order
             keys keep ties as the order of candidates states. *)
          let minor part =
            match tf with
            | Symlog c when st.value part 1 > c -> signed_parts c (a, b)
            | Linear | Pow _ | Custom _ | Log _ | Symlog _ ->
                Steps.multiples ~value:st.value part a b
          in
          let seed, search = decimal_steps st ~minor (a, b) in
          seed ();
          (match tf with
          | Linear | Pow _ | Custom _ -> ()
          | Log base ->
              if has_exponents base (a, b) then powers_family st base (a, b)
          | Symlog c -> signed_family st c (a, b));
          search ();
          match tf with
          | Pow _ | Custom _ -> round_if_bare st
          | Linear | Log _ | Symlog _ -> ())
  | Instants (a, b) ->
      let tz = Scale.tz_offset_s s in
      (* The boundaries of the nice interval, or of the next finer one that has
         one in the domain: the finest has one in every domain that is not
         constant. *)
      let rec reference i () =
        let i' = Steps.time_steps.(i).interval in
        match Time.range ~tz_offset_s:tz i' a b with
        | [||] -> reference (i - 1) ()
        | vs -> vs
      in
      let tenth = Steps.ns_diff b a /. Float.of_int reference_count in
      continuous a
        (reference (Steps.nearest_time_step tenth))
        (fun st -> calendar_family st tz (a, b))
  | Categories (Labels names) -> strides st names
  | Categories (Indices ix) ->
      strides st (Array.map (fun (i, _) -> string_of_int i) ix)

(* Comparing and formatting *)

let equal_tick t t' =
  Float.equal t.position t'.position
  && String.equal t.label t'.label
  && Option.equal String.equal t.context t'.context

let equal t t' =
  List.equal equal_tick t.major t'.major
  && List.equal Float.equal t.minor t'.minor
  && Option.equal String.equal t.note t'.note

(* [pp_text] formats a string between quotes, its UTF-8 as it is. *)
let pp_text ppf s = Format.fprintf ppf "\"%s\"" s

let pp ppf t =
  let pp_tick ppf tk =
    Format.fprintf ppf "@[<1>(%a %a%a)@]" Float_print.pp tk.position pp_text
      tk.label
      (fun ppf -> Option.iter (Format.fprintf ppf "@ %a" pp_text))
      tk.context
  in
  let pp_minor ppf = function
    | [] -> ()
    | m ->
        Format.fprintf ppf "@ @[<1>(minor%a)@]"
          (fun ppf -> List.iter (Format.fprintf ppf "@ %a" Float_print.pp))
          m
  in
  Format.fprintf ppf "@[<1>(ticks%a%a%a)@]"
    (fun ppf -> List.iter (Format.fprintf ppf "@ %a" pp_tick))
    t.major pp_minor t.minor
    (fun ppf -> Option.iter (Format.fprintf ppf "@ @[<1>(note %a)@]" pp_text))
    t.note
