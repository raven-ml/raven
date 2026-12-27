(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Nx.attention under rune's transformations, drawn over dense and paged keys,
   lengths, grouped heads, and masks and scores that capture arrays: - the eager
   derivative past a row's length, against the mask that hides the same pairs; -
   Rune.jvp against central differences, and Rune.grad against them; - Rune.vmap
   against each lane eagerly, bit for bit: a vmapped axis is a lead axis of the
   one operation, and nx.cpu's rows are their own; - Rune.jit's results, as
   storage its kernels write; - Rune.jit against the eager kernel, each within
   nx.mli's bound of the exact result, rune.mli's constants for the compiled
   one, against a float64 reference at every dtype, a sum of zeros +0
   (Attentions), and over keys cut across two devices against one device; -
   Rune.grad compiled against eager, and forward mode against reverse mode,
   through the derivative's construct and its transpose. Each law draws float32,
   float64, and a float32 query accumulating in float64. A compiled law draws
   its cases on its examples' forms, which compile together, a form's program
   once a run. Values are finite: a NaN or an infinity at a hidden key gives the
   compiled and differentiated results NaN where eager's is finite, as nx.mli
   and rune.mli state. *)

open Windtrap
module T = Nx.Ptree
module Batch = Rune_support.Batch
module Attentions = Rune_support.Attentions

let numel = Array.fold_left ( * ) 1

(* A dtype's unit roundoff, [u] in the bounds below. *)
let unit_roundoff (type s) (dt : (float, s) Nx.dtype) =
  match dt with Float64 -> 0x1p-53 | _ -> 0x1p-24

(* A query's dtype and its accumulator's. *)
type dtypes = D : (float, 'a) Nx.dtype * (float, 'b) Nx.dtype -> dtypes

let dtypes_name (D (dt, acc)) =
  if Nx.Dtype.name dt = Nx.Dtype.name acc then Nx.Dtype.name dt
  else Nx.Dtype.name dt ^ " in " ^ Nx.Dtype.name acc

(* float32, float64, and a float32 query in a float64 accumulator. *)
let pairs =
  [
    D (Nx.float32, Nx.float32);
    D (Nx.float64, Nx.float64);
    D (Nx.float32, Nx.float64);
  ]

let is_float64 (D (dt, _)) = Nx.Dtype.name dt = "float64"

type mask = Unmasked | Causal | Captured

type case = {
  hk : int;
  groups : int;
  tq : int;
  tk : int;
  dk : int;
  dv : int;
  page : int option;  (** Paged by pages of this many keys. *)
  table : int array;  (** Two lead indices' entries in [[-1, 3]]. *)
  lengths : int array option;
  mask : mask;
  alibi : bool;
  seed : float;
}

let pp_case ppf c =
  Format.fprintf ppf
    "hk %d groups %d tq %d tk %d dk %d dv %d page %s table %s lengths %s mask \
     %s alibi %b seed %g"
    c.hk c.groups c.tq c.tk c.dk c.dv
    (match c.page with Some p -> string_of_int p | None -> "none")
    (String.concat "," (Array.to_list (Array.map string_of_int c.table)))
    (match c.lengths with
    | Some l -> String.concat "," (Array.to_list (Array.map string_of_int l))
    | None -> "none")
    (match c.mask with
    | Unmasked -> "none"
    | Causal -> "causal"
    | Captured -> "captured")
    c.alibi c.seed

let case =
  let open Gen in
  let* hk = int_range 1 2 in
  let* groups = int_range 1 2 in
  let* tq = int_range 1 4 in
  let* page =
    frequency [ (2, constant None); (1, map Option.some (int_range 1 3)) ]
  in
  let* blocks = int_range 1 4 in
  let tk = match page with Some p -> p * blocks | None -> blocks * 3 in
  let* table = array ~size:(constant (2 * blocks)) (int_range (-1) 3) in
  let* lengths =
    frequency
      [
        (1, constant None);
        (1, map Option.some (array ~size:(constant 2) (int_range 0 (tk + 1))));
      ]
  in
  let* mask = of_list [ Unmasked; Causal; Captured ] in
  let* alibi = bool in
  let* dk = int_range 1 4 in
  let* dv = int_range 1 3 in
  let+ seed = float_range 0. 10. in
  { hk; groups; tq; tk; dk; dv; page; table; lengths; mask; alibi; seed }

let draw dt c seed s =
  Nx.create dt s
    (Array.init (numel s) (fun k ->
         Float.sin ((Float.of_int k *. 2.3) +. seed +. c.seed)))

let hq c = c.hk * c.groups

(* [c]'s call on [q] of [lead] axes, its keys and values [k] and [v] and its
   captures drawn from [c], its table's and lengths' entries from the first
   [lead], accumulating in [acc]; with [starts], and over [table] read by [rows]
   where given. *)
let call (type a) (acc : (float, a) Nx.dtype) c ~lead ?starts ?table ?rows
    (q : (float, 's, Nx.host) Nx.t) k v =
  let dt = Nx.dtype q in
  let hq = hq c in
  let n = numel lead in
  let lengths =
    Option.map
      (fun l -> Nx.create Nx.int64 lead (Array.map Int64.of_int (Array.sub l 0 n)))
      c.lengths
  in
  let mask =
    match c.mask with
    | Unmasked -> None
    | Causal -> Some Nx.causal
    | Captured ->
        let m = Nx.greater_equal_s (draw dt c 7. [| hq; c.tq; c.tk |]) (-0.5) in
        Some (fun _ -> m)
  in
  let score =
    if not c.alibi then None
    else
      let slopes = Nx.abs (draw acc c 8. [| hq; 1; 1 |]) in
      Some
        (fun (p : Nx.host Nx.pair) s ->
          Nx.(Infix.(s - (cast acc (p.q - p.k) * slopes))))
  in
  let kv =
    match c.page with
    | None -> Nx.Dense { k; v }
    | Some p ->
        let table =
          match table with
          | Some t -> t
          | None ->
              let pages = c.tk / p in
              Nx.create Nx.int64
                (Array.append lead [| pages |])
                (Array.map Int64.of_int (Array.sub c.table 0 (n * pages)))
        in
        Nx.Paged { k; v; table; rows }
  in
  Nx.attention ?lengths ?starts ?mask ?score ~acc ~kv q

(* Keys and values for [lead]: dense ones of its axes, or pools of three
   pages. *)
let keys dt c lead =
  match c.page with
  | None ->
      ( draw dt c 2. (Array.append lead [| c.hk; c.tk; c.dk |]),
        draw dt c 3. (Array.append lead [| c.hk; c.tk; c.dv |]) )
  | Some p ->
      (draw dt c 2. [| 3; c.hk; p; c.dk |], draw dt c 3. [| 3; c.hk; p; c.dv |])

(* The sum of the bounds nx.mli states for two computations of [c] in
   [acc], to first order in its [u], of a query of [dt]: one with nx.cpu's [ε]
   (Nx_kernels_support.cpu) and its exp of 5u, and one with
   rune.mli's compiled [Nx.logsumexp],
   [(1.37 (tk - 1) + 2E + 1 + 3 ln tk) u + u |lse|] for [E = 9] ulps, and
   its exp of 9 ulps, 19u, in [w]. Values lie in [[-1, 1]], so a score is
   at most [a = |scale| dk] plus ALiBi's slopes times [tq + tk], [b], and
   [η] at most [(2 dk + 4) u a + 2u b]. *)
let tolerances dt acc c lse =
  let u = unit_roundoff acc and uq = unit_roundoff dt in
  let scale = 1. /. Float.sqrt (Float.of_int c.dk) in
  let a = scale *. Float.of_int c.dk in
  let b = a +. Float.of_int (c.tq + c.tk) in
  let eta = (Float.of_int ((2 * c.dk) + 4) *. u *. a) +. (2. *. u *. b) in
  let ln = Float.log (Float.of_int (max 1 c.tk)) in
  let kernel =
    (Option.get Nx_kernels_support.cpu.attention).epsilon
      (Nx_array.Dtype.Any acc) (max 1 c.tk) lse
  in
  let compiled =
    (((1.37 *. Float.of_int (c.tk - 1)) +. 19. +. (3. *. ln)) *. u)
    +. (u *. Float.abs lse)
  in
  let w ~exp eps = (2. *. eta) +. eps +. (((2. *. b) +. ln +. exp) *. u) in
  let gamma = Float.of_int (c.tk + 1) *. 2. *. u in
  (* Each [o], at most 1, rounds once into [dt]: [u{_q} |o|] each. *)
  ( (2. *. eta) +. kernel +. compiled,
    w ~exp:5. kernel +. w ~exp:19. compiled +. (2. *. gamma) +. (2. *. uq) )

(* A case that reaches every cover of each law on every run: paged, with lengths
   and a captured mask. And dense keys of two query rows and three keys under a
   captured mask and ALiBi, whose host kernel converts the differences [q - k],
   int64s of two 32-bit halves, to float32 side by side: LLVM 20's straight-line
   vectorizer narrowed the unsigned low halves to 8 bits, giving scores off by
   about [2^32] slopes. *)
let examples =
  [
    {
      hk = 1;
      groups = 1;
      tq = 2;
      tk = 3;
      dk = 1;
      dv = 2;
      page = None;
      table = [| 0; 0 |];
      lengths = None;
      mask = Captured;
      alibi = true;
      seed = 0.;
    };
    {
      hk = 1;
      groups = 2;
      tq = 2;
      tk = 6;
      dk = 3;
      dv = 2;
      page = Some 2;
      table = [| 0; 1; -1; 2; 3; 0 |];
      lengths = Some [| 3; 6 |];
      mask = Captured;
      alibi = true;
      seed = 1.5;
    };
  ]

(* Causal prefills a host computes in blocks of rows (attention.mli,
   blocks). *)
let blocked =
  [
    {
      hk = 2;
      groups = 1;
      tq = 200;
      tk = 200;
      dk = 4;
      dv = 3;
      page = None;
      table = [| 0; 0 |];
      lengths = None;
      mask = Causal;
      alibi = true;
      seed = 10.5;
    };
    {
      hk = 1;
      groups = 2;
      tq = 256;
      tk = 320;
      dk = 3;
      dv = 2;
      page = None;
      table = [| 0; 0 |];
      lengths = None;
      mask = Causal;
      alibi = false;
      seed = 11.5;
    };
  ]

(* The forms a law draws its cases on: [examples], then each mask, with ALiBi
   and without, over dense keys and over pages of one, two and three keys,
   decode rows and prefills of up to five, more rows than keys under a causal
   mask and a captured one, one and two key heads of one and two query heads
   each, one to four blocks of keys of one to four dimensions, values of one to
   three, lengths of no key, of every key and past them; then [blocked]. *)
let forms =
  examples
  @ [
      {
        hk = 2;
        groups = 1;
        tq = 4;
        tk = 12;
        dk = 4;
        dv = 3;
        page = None;
        table = [| 0; 0 |];
        lengths = Some [| 12; 5 |];
        mask = Causal;
        alibi = false;
        seed = 3.;
      };
      {
        hk = 2;
        groups = 2;
        tq = 1;
        tk = 9;
        dk = 1;
        dv = 1;
        page = Some 3;
        table = [| 2; -1; 0; 3; 1; 2 |];
        lengths = None;
        mask = Unmasked;
        alibi = true;
        seed = 6.;
      };
      {
        hk = 1;
        groups = 2;
        tq = 3;
        tk = 9;
        dk = 2;
        dv = 1;
        page = None;
        table = [| 0; 0 |];
        lengths = Some [| 0; 10 |];
        mask = Unmasked;
        alibi = false;
        seed = 4.;
      };
      {
        hk = 2;
        groups = 2;
        tq = 1;
        tk = 6;
        dk = 4;
        dv = 3;
        page = None;
        table = [| 0; 0 |];
        lengths = None;
        mask = Unmasked;
        alibi = true;
        seed = 5.;
      };
      {
        hk = 1;
        groups = 1;
        tq = 4;
        tk = 4;
        dk = 3;
        dv = 2;
        page = Some 1;
        table = [| 3; 0; -1; 1; 2; 1; 0; 3 |];
        lengths = Some [| 4; 2 |];
        mask = Unmasked;
        alibi = false;
        seed = 7.;
      };
      {
        hk = 2;
        groups = 1;
        tq = 3;
        tk = 6;
        dk = 1;
        dv = 3;
        page = None;
        table = [| 0; 0 |];
        lengths = Some [| 6; 0 |];
        mask = Causal;
        alibi = true;
        seed = 8.;
      };
      {
        hk = 1;
        groups = 2;
        tq = 1;
        tk = 2;
        dk = 2;
        dv = 1;
        page = Some 2;
        table = [| -1; 1 |];
        lengths = None;
        mask = Causal;
        alibi = false;
        seed = 9.;
      };
      {
        hk = 2;
        groups = 2;
        tq = 4;
        tk = 12;
        dk = 3;
        dv = 2;
        page = Some 3;
        table = [| 1; 3; -1; 0; 2; 2; 3; 0 |];
        lengths = Some [| 13; 7 |];
        mask = Causal;
        alibi = true;
        seed = 2.;
      };
      {
        hk = 2;
        groups = 2;
        tq = 2;
        tk = 12;
        dk = 4;
        dv = 1;
        page = None;
        table = [| 0; 0 |];
        lengths = Some [| 1; 12 |];
        mask = Captured;
        alibi = false;
        seed = 4.5;
      };
      {
        hk = 1;
        groups = 1;
        tq = 3;
        tk = 2;
        dk = 1;
        dv = 3;
        page = Some 1;
        table = [| 3; -1; 0; 2 |];
        lengths = Some [| 0; 2 |];
        mask = Captured;
        alibi = false;
        seed = 8.5;
      };
      {
        hk = 1;
        groups = 2;
        tq = 5;
        tk = 3;
        dk = 2;
        dv = 2;
        page = None;
        table = [| 0; 0 |];
        lengths = Some [| 3; 1 |];
        mask = Causal;
        alibi = false;
        seed = 9.5;
      };
    ]
  @ blocked

(* [forms] in each of [dts]. *)
let typed dts forms =
  List.concat_map (fun d -> List.map (fun c -> (d, c)) forms) dts

let pp_typed ppf (d, c) = Format.fprintf ppf "%s %a" (dtypes_name d) pp_case c

(* A case of [c]'s generator, in one of [dts]. *)
let any_of dts c = Gen.with_pp pp_typed (Gen.pair (Gen.of_list dts) c)

(* A case of the form, dtypes included, of one of [cases]: its values, table
   entries and lengths drawn anew. *)
let redrawn cases =
  let open Gen in
  let* d, c = of_list cases in
  let* seed = float_range 0. 10. in
  let* table =
    array ~size:(constant (Array.length c.table)) (int_range (-1) 3)
  in
  let+ lengths =
    match c.lengths with
    | None -> constant None
    | Some l ->
        map Option.some
          (array ~size:(constant (Array.length l)) (int_range 0 (c.tk + 1)))
  in
  (d, { c with seed; table; lengths })

type out = O | Lse

(* [c]'s call compiled over its query, the program holding its keys, values and
   captures, returning [o] or [lse] as [out] says: the program of a user who
   reads only that one. Rune.jit within the sum of eager's bound and the
   compiled call's ([tolerances]) of eager. *)
let law_jit_call out (D (dt, acc), c) =
  let lead = [| 2 |] in
  let k, v = keys dt c lead in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let f q = call acc c ~lead q k v in
  match out with
  | O -> Batch.call T.tensor q T.tensor (fun q -> fst (f q)) Nx.to_array
  | Lse -> Batch.call T.tensor q T.tensor (fun q -> snd (f q)) Nx.to_array

let law_jit (D (dt, acc), c) compiled =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  cover "a captured mask" (c.mask = Captured);
  let lead = [| 2 |] in
  let k, v = keys dt c lead in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let o, lse = call acc c ~lead q k v in
  let o = Nx.to_array o and lse = Nx.to_array lse in
  let o', lse' = compiled () in
  Array.iteri
    (fun i l ->
      if l = Float.neg_infinity then
        equal ~msg:"an empty row's lse" float_exact l lse'.(i)
      else begin
        let tl, to_ = tolerances dt acc c l in
        at_most ~msg:"lse" float_exact ~than:tl (Float.abs (l -. lse'.(i)));
        for d = 0 to c.dv - 1 do
          let j = (i * c.dv) + d in
          at_most ~msg:"o" float_exact ~than:to_ (Float.abs (o.(j) -. o'.(j)))
        done
      end)
    lse

let bits a = Array.map Int64.bits_of_float (Nx.to_array a)

(* Keys and values cut across two devices along their keys, Rune.jit against the
   eager call on one device, and the gradient of [Σ o] within 1e-3 relative of
   eager's: each part's coordinates are the whole's, so a causal or captured
   mask hides the same pairs. nx.mli's bound over parts doubles [η] and takes
   [ε] three times the parts' plus a Logsumexp of two: within four times the
   one-device sum of bounds. *)
module Two =
  (val Nx_support.devices [ Nx_support.memory 0; Nx_support.memory 1 ])

(* [c]'s call of [q], dense keys and values [k] and [v] of one lead axis of two
   indices, on any devices, and the loss [Σ o] of the query, keys and values. *)
let cut_call (type a) (acc : (float, a) Nx.dtype) c =
  let f (type d) (q : (float, _, d) Nx.t) k v =
    let lengths =
      Option.map
        (fun l ->
          Nx.place (Nx.beside q)
            (Nx.create Nx.int64 [| 2 |]
               (Array.map Int64.of_int (Array.sub l 0 2))))
        c.lengths
    in
    let mask = if c.mask = Causal then Some Nx.causal else None in
    Nx.attention ?lengths ?mask ~acc ~kv:(Nx.Dense { k; v }) q
  in
  let loss = function
    | [ q; k; v ] -> Nx.sum (fst (f q k v))
    | _ -> invalid_arg "loss"
  in
  (f, loss)

(* [c] cut: its query, keys and values placed over [Two], its keys and values
   split along the keys, and its call and loss. *)
let cut_parts dt acc c =
  let k, v = keys dt c [| 2 |] in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let split x = Nx.place (Nx.Placement.split ~axis:2 Two.v) x in
  let f, loss = cut_call acc c in
  ((Nx.place Two.on q, split k, split v), f, loss)

let host x = Nx.to_array (Nx.place Nx.Host.on x)

(* [c] cut, compiled over its parts: [o] and [lse]. *)
let law_cut_call (D (dt, acc), c) =
  let x, f, _ = cut_parts dt acc c in
  Batch.call
    T.(triple tensor tensor tensor)
    x
    T.(pair tensor tensor)
    (fun (q, k, v) -> f q k v)
    (fun (o, lse) -> (host o, host lse))

(* [c] cut, compiled over its parts: the gradient of [Σ o]. *)
let law_cut_grad_call (D (dt, acc), c) =
  let x, _, loss = cut_parts dt acc c in
  Batch.call
    T.(triple tensor tensor tensor)
    x
    T.(list tensor)
    (fun (q, k, v) -> Rune.grad T.(list tensor) loss [ q; k; v ])
    (List.map host)

(* [c] cut, eagerly on one device: its operands, call and loss. *)
let cut_eager dt acc c =
  let k, v = keys dt c [| 2 |] in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let f, loss = cut_call acc c in
  ([ q; k; v ], f q k v, loss)

let law_cut (D (dt, acc), c) compiled =
  let _, (o, lse), _ = cut_eager dt acc c in
  let o', lse' = compiled () in
  let o = Nx.to_array o and lse = Nx.to_array lse in
  Array.iteri
    (fun i l ->
      if l = Float.neg_infinity then
        equal ~msg:"an empty row's lse" float_exact l lse'.(i)
      else begin
        let tl, to_ = tolerances dt acc c l in
        at_most ~msg:"lse" float_exact ~than:(4. *. tl)
          (Float.abs (l -. lse'.(i)));
        for d = 0 to c.dv - 1 do
          let j = (i * c.dv) + d in
          at_most ~msg:"o" float_exact ~than:(4. *. to_)
            (Float.abs (o.(j) -. o'.(j)))
        done
      end)
    lse

(* The gradient of [Σ o], compiled over the parts, against eager's. *)
let law_cut_grad (D (dt, acc), c) compiled =
  let xs, _, loss = cut_eager dt acc c in
  let g = Rune.grad T.(list tensor) loss xs in
  List.iter2
    (fun g g' ->
      Array.iteri
        (fun i x ->
          at_most ~msg:"gradient" float_exact
            ~than:(1e-3 *. (1. +. Float.abs x))
            (Float.abs (x -. g'.(i))))
        (Nx.to_array g))
    g (compiled ())

(* The cut law's cases: two to each pair of dtypes, which differ in each of
   [cut_choices], then a prefill over two key heads and a decode row over one,
   which those six do not hold. *)
let cut_examples =
  let form ?lengths mask (hk, groups) (tq, tk) (dk, dv) seed =
    let page = None and table = [| 0; 0 |] and alibi = false in
    { hk; groups; tq; tk; dk; dv; page; table; lengths; mask; alibi; seed }
  in
  List.concat
    (List.map2
       (fun d -> List.map (fun c -> (d, c)))
       pairs
       [
         [
           form Causal (1, 1) (2, 6) (1, 2) 0.;
           form Unmasked (2, 2) (1, 8) (4, 1) 3. ~lengths:[| 0; 6 |];
           form Causal (2, 2) (3, 6) (1, 5) 8. ~lengths:[| 5; 2 |];
         ];
         [
           form Causal (2, 1) (1, 10) (2, 3) 7. ~lengths:[| 11; 4 |];
           form Unmasked (1, 2) (3, 32) (3, 2) 5.;
         ];
         [
           form Causal (1, 2) (4, 2) (2, 1) 10.5 ~lengths:[| 2; 1 |];
           form Unmasked (2, 1) (1, 4) (1, 1) 4.5;
           form Causal (1, 2) (1, 4) (2, 1) 9.;
         ];
       ])

let cut_choices =
  [
    ("causal", fun c -> c.mask = Causal);
    ("lengths", fun c -> c.lengths <> None);
    ("two key heads", fun c -> c.hk = 2);
    ("two query heads a key head", fun c -> c.groups = 2);
    ("a decode row", fun c -> c.tq = 1);
  ]

(* Each pair of dtypes meets each choice taken and not, and any two choices meet
   in their four ways. *)
let cut_covers cases =
  let some label holds = cover label (List.exists holds cases) in
  some "a key on each device" (fun (_, c) -> c.tk = 2);
  some "causal rows past the keys" (fun (_, c) ->
      c.mask = Causal && c.tq > c.tk);
  some "a length past the cut and one before it" (fun (_, c) ->
      match c.lengths with
      | Some l -> max l.(0) l.(1) > c.tk / 2 && min l.(0) l.(1) < c.tk / 2
      | None -> false);
  let ways =
    List.concat_map
      (fun (name, has) ->
        [ (name, has); ("not " ^ name, fun c -> not (has c)) ])
      cut_choices
  in
  List.iter
    (fun d ->
      let d = dtypes_name d in
      List.iter
        (fun (name, has) ->
          some (d ^ ", " ^ name) (fun (d', c) -> dtypes_name d' = d && has c))
        ways)
    pairs;
  (* A choice's two ways are neighbours in [ways]. *)
  List.iteri
    (fun i (name, has) ->
      List.iteri
        (fun j (name', has') ->
          if i / 2 < j / 2 then
            some (name ^ ", " ^ name') (fun (_, c) -> has c && has' c))
        ways)
    ways

(* Lanes of query rows over keys and values the lanes share. *)
let law_vmap (D (dt, acc), c) =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  cover "a captured mask" (c.mask = Captured);
  let k, v = keys dt c [||] in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let lane q = fst (call acc c ~lead:[||] q k v) in
  let each =
    Nx.stack ~axis:0 [ lane (Nx.get [ 0 ] q); lane (Nx.get [ 1 ] q) ]
  in
  equal ~msg:"o" (array int64) (bits each) (bits (Rune.vmap' lane q))

(* Lanes of pools of their own over one query: vmap reads them as one pool of
   every lane's pages, each lane's table entries renumbered into it and one out
   of range, -1 or past the pages, kept out of range. *)
let law_vmap_pools (D (dt, acc), c) =
  let page = Option.value c.page ~default:2 in
  let blocks = Array.length c.table / 2 in
  let table = Array.copy c.table in
  table.(0) <- -1;
  table.(blocks - 1) <- 3;
  let c =
    { c with page = Some page; tk = page * blocks; table; lengths = None }
  in
  cover "an entry out of range in a lane's table"
    (Array.exists (fun e -> e < 0 || e >= 3) (Array.sub c.table 0 blocks));
  let pools = draw dt c 2. [| 2; 3; c.hk; page; c.dk + c.dv |] in
  let q = draw dt c 1. [| hq c; c.tq; c.dk |] in
  let lane pool =
    let k = Nx.slice [ A; A; A; R (0, c.dk) ] pool in
    let v = Nx.slice [ A; A; A; R (c.dk, c.dk + c.dv) ] pool in
    fst (call acc c ~lead:[||] q k v)
  in
  let each =
    Nx.stack ~axis:0 [ lane (Nx.get [ 0 ] pools); lane (Nx.get [ 1 ] pools) ]
  in
  equal ~msg:"o" (array int64) (bits each) (bits (Rune.vmap' lane pools))

(* [<w, f'(q) t>] against central differences of step [h], within [tol (1 +
   |d|)]. A float32 [f], whose rounding over [h] dominates, takes [h = 1e-2] and
   [tol = 1e-2]. In float64, to first order in [u = 2{^-53}], the difference is
   within [e / h + h² F / 6] of the derivative, [e] bounding [f]'s computed
   error and [F] its third derivative: - [e]. Values lie in [[-1, 1]], [dk <=
   4], [tk <= 12], [tq <= 4] and ALiBi's slopes are at most 1, so [a = √dk <= 2]
   and [b <= a + 11]. nx.mli's bound has [η <= 12u a + 2u b <= 50u], [ε <= (22 +
   7 ln 12) u + u (b + ln 12) <= 55u] and [(2b + ln tk + 5) u <= 34u]: [w <=
   189u], and with [γ(13, 2u)] and [o]'s rounding each element of [o] is within
   [216u]. [f] sums at most 96 products by [|w| <= 1], each rounded, within
   [γ(95)]: with the rounding of [q + h t], [e <= 32000u <= 3.6e-12]. - [F].
   Along [t] each score moves by [g = scale t·k], [|g| <= √dk <= 2]. For a
   complex step [|σ| <= ρ = π / 8] the weights' terms turn by at most [π / 4],
   so their sum is at least [cos (π / 4)] of their moduli' and [|o| <= √2];
   Cauchy's estimate gives [|o'''| <= 3! √2 / ρ³ <= 140], and [F <= 96 · 140].
   At [h = 1e-5] that is [3.6e-7 + 2.3e-7]; [d]'s own error is of [e]'s order
   times the derivative's, far below: [tol = 1e-6], where float32's rounding of
   [o] alone, [2{^-24}] each, would give [0.6]. *)
let law_jvp (D (dt, acc), c) =
  let h, tol =
    if is_float64 (D (dt, acc)) then (1e-5, 1e-6) else (1e-2, 1e-2)
  in
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  let lead = [| 2 |] in
  let k, v = keys dt c lead in
  let q = draw dt c 1. [| 2; hq c; c.tq; c.dk |] in
  let t = draw dt c 9. (Nx.shape q) in
  let w = draw dt c 10. [| 2; hq c; c.tq; c.dv |] in
  let f q = Nx.sum (Nx.mul w (fst (call acc c ~lead q k v))) in
  let _, d = Rune.jvp' f q t in
  let at s = Nx.item [] (f (Nx.add q (Nx.mul_s t s))) in
  let fd = (at h -. at (-.h)) /. (2. *. h) in
  let d = Nx.item [] d in
  at_most ~msg:"directional derivative" float_exact
    ~than:(tol *. (1. +. Float.abs d))
    (Float.abs (d -. fd))

(* Rune.grad of a loss over attention against central differences, its
   query, keys and values float64. In float32, each cast down and
   accumulating in float32, within [2e-3] at a step of [1e-2], set by hand
   as rounding dominates. In float64 the difference is within
   [e / h + h² F / 6] of the derivative, as [law_jvp] derives, along
   check_grads' directions, of entries at most [2.1]:
   - [e]. [dk = 3], [tk = 7] and slopes of at most [0.4] give [a <= √3]
     and [b <= 4.2]: [η <= 26u], [ε <= 42u], [(2b + ln tk + 5) u <= 16u],
     [w <= 110u], each of the 80 elements of [o] within [127u], and the
     loss, with its products, its sum and the parameters' rounding, within
     [e <= 19000u <= 2.1e-12].
   - [F]. A score is [scale (q + σ t_q)·(k + σ t_k)], of slope at most
     [scale · 3 · 4.2 <= 7.3] and curvature at most [scale · 3 · 4.41
     <= 7.7]; at [|σ| <= ρ = 0.095] its terms turn by at most
     [0.76 < π / 4], a value is at most [1.2], so [|o| <= 1.2 / cos 0.76
     <= 1.67] and [|o'''| <= 3! · 1.67 / ρ³ <= 11700]: [F <= 80 · 11700].
   At [h = 2e-6] that is [1.05e-6 + 6.3e-7]: [tol = 2e-6], where float32's
   rounding of [o] alone, [2{^-24}] each, would give about [2.4]. Lengths
   [0] and [3], a row of no key and rows of fewer keys, only lower these
   bounds. *)
let grads (type s) (dt : (float, s) Nx.dtype) ~eps ~tol lens () =
  let w =
    Nx.create Nx.float64 [| 2; 4; 5; 2 |]
      (Array.init 80 (fun k -> Float.sin (Float.of_int k)))
  in
  let slopes = Nx.create dt [| 4; 1; 1 |] [| 0.1; 0.2; 0.3; 0.4 |] in
  let lengths = Nx.create Nx.int64 [| 2 |] lens in
  let loss = function
    | [ q; k; v ] ->
        let c x = Nx.cast dt x in
        let o, _ =
          Nx.attention ~lengths ~mask:Nx.causal
            ~score:(fun p s -> Nx.(Infix.(s - (cast dt (p.q - p.k) * slopes))))
            ~acc:dt
            ~kv:(Nx.Dense { k = c k; v = c v })
            (c q)
        in
        Nx.sum (Nx.mul w (Nx.cast Nx.float64 o))
    | _ -> invalid_arg "loss"
  in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 2.3) +. seed)))
  in
  let params = [ f [| 2; 4; 5; 3 |] 1.; f [| 2; 2; 7; 3 |] 2.; f [| 2; 2; 7; 2 |] 3. ] in
  equal ~msg:"gradient" (result unit string) (Ok ())
    (Rune.check_grads ~eps ~tol T.(list tensor) loss params)

(* [grads]'s loss, in float64, against its slopes as well: a float capture's
   cotangent. As [grads] derives, along directions of entries at most [2.1],
   a slope moves a score by at most [6 · 2.1] more, so [ρ = 0.035] and
   [|o'''| <= 3! · 1.67 / ρ³ <= 235000]: at [h = 2e-6] that is [1.05e-6 +
   1.3e-5], [tol = 2e-5]. *)
let capture_grads () =
  let w =
    Nx.create Nx.float64 [| 2; 4; 5; 2 |]
      (Array.init 80 (fun k -> Float.sin (Float.of_int k)))
  in
  let lengths = Nx.create Nx.int64 [| 2 |] [| 6L; 7L |] in
  let loss = function
    | [ q; k; v; slopes ] ->
        let o, _ =
          Nx.attention ~lengths ~mask:Nx.causal
            ~score:(fun p s ->
              Nx.(Infix.(s - (cast Nx.float64 (p.q - p.k) * slopes))))
            ~acc:Nx.float64
            ~kv:(Nx.Dense { k; v })
            q
        in
        Nx.sum (Nx.mul w o)
    | _ -> invalid_arg "loss"
  in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 2.3) +. seed)))
  in
  let slopes = Nx.create Nx.float64 [| 4; 1; 1 |] [| 0.1; 0.2; 0.3; 0.4 |] in
  let params =
    [ f [| 2; 4; 5; 3 |] 1.; f [| 2; 2; 7; 3 |] 2.; f [| 2; 2; 7; 2 |] 3.; slopes ]
  in
  equal ~msg:"gradient" (result unit string) (Ok ())
    (Rune.check_grads ~eps:2e-6 ~tol:2e-5 T.(list tensor) loss params)

(* The same law through a page table of three entries a lead index, of two
   keys a page, pages [0, 2, 0] and [1, -1, 2]: page 0 is read twice by the
   first lead index and page 2 by both, so each cotangent is a sum, and the
   entry [-1], out of range, hides its keys. In float64, [lse]'s cotangent
   non-zero. As [grads] derives, whose [e / h + h² F / 6] is [1.05e-6 + 6.2e-7]
   for [o], the 40 elements of [lse], of magnitude at most [4.4], add [8e-7]:
   [tol = 3e-6]. *)
let paged_grads () =
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 2.3) +. seed)))
  in
  let table = Nx.create Nx.int64 [| 2; 3 |] [| 0L; 2L; 0L; 1L; -1L; 2L |] in
  let w = f [| 2; 4; 5; 2 |] 5. and wl = f [| 2; 4; 5 |] 6. in
  let loss = function
    | [ q; k; v ] ->
        let o, lse =
          Nx.attention ~acc:Nx.float64
            ~kv:(Nx.Paged { k; v; table; rows = None })
            q
        in
        Nx.add (Nx.sum (Nx.mul w o)) (Nx.sum (Nx.mul wl lse))
    | _ -> invalid_arg "loss"
  in
  let params =
    [ f [| 2; 4; 5; 3 |] 1.; f [| 3; 2; 2; 3 |] 2.; f [| 3; 2; 2; 2 |] 3. ]
  in
  equal ~msg:"gradient" (result unit string) (Ok ())
    (Rune.check_grads ~eps:2e-6 ~tol:3e-6 T.(list tensor) loss params)

(* [c]'s query, keys, values and the slopes its score captures, in [acc], and a
   loss over its [o] and [lse] of them, [lse]'s cotangent non-zero. *)
let grad_loss (type a) (acc : (float, a) Nx.dtype) c =
  let lead = [| 2 |] in
  let k, v = keys acc c lead in
  let q = draw acc c 1. [| 2; hq c; c.tq; c.dk |] in
  let slopes = Nx.abs (draw acc c 8. [| hq c; 1; 1 |]) in
  let w = draw acc c 10. [| 2; hq c; c.tq; c.dv |] in
  let w2 = draw acc c 11. [| 2; hq c; c.tq |] in
  let n = numel lead in
  let lengths =
    Option.map
      (fun l -> Nx.create Nx.int64 lead (Array.map Int64.of_int (Array.sub l 0 n)))
      c.lengths
  in
  let mask =
    match c.mask with
    | Unmasked -> None
    | Causal -> Some Nx.causal
    | Captured ->
        let m = Nx.greater_equal_s (draw acc c 7. [| hq c; c.tq; c.tk |]) (-0.5) in
        Some (fun _ -> m)
  in
  let kv k v =
    match c.page with
    | None -> Nx.Dense { k; v }
    | Some p ->
        let pages = c.tk / p in
        let table = Array.map Int64.of_int (Array.sub c.table 0 (n * pages)) in
        Nx.Paged
          {
            k;
            v;
            table = Nx.create Nx.int64 (Array.append lead [| pages |]) table;
            rows = None;
          }
  in
  let loss = function
    | [ q; k; v; slopes ] ->
        let score (p : Nx.host Nx.pair) s =
          Nx.(Infix.(s - (cast acc (p.q - p.k) * slopes)))
        in
        let o, lse = Nx.attention ?lengths ?mask ~score ~acc ~kv:(kv k v) q in
        let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
        Nx.add (Nx.sum (Nx.mul w o)) (Nx.sum (Nx.mul w2 (finite lse)))
    | _ -> invalid_arg "loss"
  in
  ([ q; k; v; slopes ], loss)

let law_grad_call (D (_, acc), c) =
  let c = { c with alibi = true } in
  let xs, loss = grad_loss acc c in
  Batch.call
    T.(list tensor)
    xs
    T.(list tensor)
    (Rune.grad T.(list tensor) loss)
    (List.map Nx.to_array)

(* The gradient of [grad_loss] in the query, keys, values and slopes, by
   [Attention_linear] transposed: compiled against eager, and reverse mode
   against forward mode along a direction. Each computes the same sums of
   products of the pair loop in another order: in float64 within 1e-9 relative,
   in float32 within 1e-3, set by hand. *)
let law_grad ((D (_, acc) as d), c) compiled =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  let tol = if is_float64 d then 1e-9 else 1e-3 in
  let c = { c with alibi = true } in
  let xs, loss = grad_loss acc c in
  let g = Rune.grad T.(list tensor) loss xs in
  (* Eager forward against eager reverse first, so that a failure of the
     compiled comparison below lies on the compiled side. *)
  let ts =
    List.mapi (fun i x -> draw acc c (20. +. Float.of_int i) (Nx.shape x)) xs
  in
  let _, d = Rune.jvp T.(list tensor) T.tensor loss xs ts in
  let d = Nx.item [] d in
  let dot =
    List.fold_left2 (fun a g t -> a +. Nx.item [] (Nx.sum (Nx.mul g t))) 0. g ts
  in
  at_most ~msg:"forward against reverse" float_exact
    ~than:(tol *. (1. +. Float.abs dot))
    (Float.abs (d -. dot));
  List.iter2
    (fun (name, g) g' ->
      Array.iteri
        (fun i x ->
          at_most
            ~msg:(Printf.sprintf "compiled gradient in %s at %d" name i)
            float_exact
            ~than:(tol *. (1. +. Float.abs x))
            (Float.abs (x -. g'.(i))))
        (Nx.to_array g))
    (List.combine [ "q"; "k"; "v"; "slopes" ] g)
    (compiled ())

(* The positions of [grad_loss]'s operands in [subset], a mask of its four, and
   its operands [xs] with [ys] in their places. *)
let picked subset =
  List.filter (fun i -> subset land (1 lsl i) <> 0) [ 0; 1; 2; 3 ]

let whole picked xs ys =
  List.mapi
    (fun i x ->
      match List.find_index (Int.equal i) picked with
      | Some j -> List.nth ys j
      | None -> x)
    xs

let names = [| "q"; "k"; "v"; "slopes" |]
let over picked = String.concat " " (List.map (Array.get names) picked)

(* The gradient in some of [grad_loss]'s operands, the others captured, is the
   full gradient's entries at them, for each subset: the transpose computes no
   cotangent of a captured operand, and those it computes read what the full
   gradient's read, bit for bit. *)
let law_part (D (_, acc), c) =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  let c = { c with alibi = true } in
  let xs, loss = grad_loss acc c in
  let g = Array.of_list (Rune.grad T.(list tensor) loss xs) in
  for subset = 1 to 14 do
    let picked = picked subset in
    let g' =
      Rune.grad
        T.(list tensor)
        (fun ys -> loss (whole picked xs ys))
        (List.map (List.nth xs) picked)
    in
    List.iter2
      (fun i g' ->
        equal
          ~msg:(Printf.sprintf "%s's over %s" names.(i) (over picked))
          (array float_exact)
          (Nx.to_array g.(i))
          (Nx.to_array g'))
      picked g'
  done

(* The jvp in some of [grad_loss]'s operands, the others captured, is the full
   jvp along the same tangents and zeros at the others, for each subset: the
   derivative drops each term of a captured operand, which adds a zero to the
   full one's. So the two agree bit for bit, but for the sign of a zero. *)
let law_jvp_part (D (_, acc), c) =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  let c = { c with alibi = true } in
  let xs, loss = grad_loss acc c in
  let ts =
    List.mapi (fun i x -> draw acc c (20. +. Float.of_int i) (Nx.shape x)) xs
  in
  let unsigned x = Array.map (fun v -> v +. 0.) (Nx.to_array x) in
  for subset = 1 to 14 do
    let picked = picked subset in
    let at xs = List.map (List.nth xs) picked in
    let zeros = List.map Nx.zeros_like xs in
    let _, d =
      Rune.jvp T.(list tensor) T.tensor loss xs (whole picked zeros (at ts))
    in
    let _, d' =
      Rune.jvp
        T.(list tensor)
        T.tensor
        (fun ys -> loss (whole picked xs ys))
        (at xs) (at ts)
    in
    equal
      ~msg:("over " ^ over picked)
      (array float_exact) (unsigned d) (unsigned d')
  done

(* The eager derivative under lengths computes over groups of lead indices,
   those whose lengths round up to one power of two of keys, at most [tk], and
   puts their results back in the lead's order. Covered: groups that interleave,
   a group of one row among others, and a run of several rows of a group after
   its first row, whose results lie inside the group's rather than at their
   start. [lens] are clamped into [[0, tk]]. *)
let arrangements tk lens =
  let group l =
    let rec up c = if c >= l then c else up (2 * c) in
    if l = 0 then 0 else min tk (up 1)
  in
  let g = Array.map group lens in
  let n = Array.length g in
  let rows x = Array.fold_left (fun k y -> if y = x then k + 1 else k) 0 g in
  let first x =
    let rec go i = if g.(i) = x then i else go (i + 1) in
    go 0
  in
  (* Each maximal run of one group: its start and its rows. *)
  let rec runs i =
    if i = n then []
    else
      let rec stop j = if j < n && g.(j) = g.(i) then stop (j + 1) else j in
      let j = stop i in
      (i, j - i) :: runs j
  in
  let runs = runs 0 in
  let groups = List.sort_uniq compare (Array.to_list g) in
  cover "groups that interleave" (List.length runs > List.length groups);
  cover "a group of one row among others"
    (List.length groups > 1 && List.exists (fun x -> rows x = 1) groups);
  cover "a run of several rows after its group's first"
    (List.exists (fun (i, k) -> k > 1 && first g.(i) < i) runs)

(* Lengths hide the keys past each lead index's length as a mask of the same
   pairs does: the gradient in the query, keys, values and slopes and the
   tangent along a direction, with lengths, whose eager derivative computes over
   each lead index's keys, against the mask's, whose derivative computes the
   whole pair loop, over two lead axes. The same sums of products, without some
   zero terms and in another order: in float64 within 1e-9 relative, in float32
   within 1e-3, set by hand as in [law_grad]. *)
let law_lengths ((D (_, acc) as d), c) =
  let tol = if is_float64 d then 1e-9 else 1e-3 in
  let c = { c with page = None; alibi = true } in
  let lens = Option.value c.lengths ~default:[| 0; c.tk |] in
  let clamped = Array.map (fun l -> max 0 (min c.tk l)) lens in
  Array.iter
    (fun l ->
      cover "a row of no key" (l = 0);
      cover "a row of every key" (l = c.tk);
      cover "a row of some keys" (l > 0 && l < c.tk))
    clamped;
  arrangements c.tk clamped;
  let lead = [| 1; Array.length lens |] in
  let with_lead s = Array.append lead s in
  let k, v = keys acc c lead in
  let q = draw acc c 1. (with_lead [| hq c; c.tq; c.dk |]) in
  let slopes = Nx.abs (draw acc c 8. [| hq c; 1; 1 |]) in
  let w = draw acc c 10. (with_lead [| hq c; c.tq; c.dv |]) in
  let w2 = draw acc c 11. (with_lead [| hq c; c.tq |]) in
  let lengths = Nx.create Nx.int64 lead (Array.map Int64.of_int lens) in
  let len =
    Nx.create Nx.int64 (with_lead [| 1; 1; 1 |]) (Array.map Int64.of_int clamped)
  in
  let captured =
    Nx.greater_equal_s (draw acc c 7. [| hq c; c.tq; c.tk |]) (-0.5)
  in
  let mask =
    match c.mask with
    | Unmasked -> None
    | Causal -> Some Nx.causal
    | Captured -> Some (fun _ -> captured)
  in
  (* [mask] with the lengths' pairs hidden by a captured [len]. *)
  let hiding (p : Nx.host Nx.pair) =
    let within = Nx.less p.k len in
    match c.mask with
    | Unmasked -> within
    | Causal ->
        Nx.logical_and within
          (Nx.less_equal p.k (Nx.add p.q (Nx.sub_s len (Int64.of_int c.tq))))
    | Captured -> Nx.logical_and within captured
  in
  let loss ?lengths mask = function
    | [ q; k; v; slopes ] ->
        let score (p : Nx.host Nx.pair) s =
          Nx.(Infix.(s - (cast acc (p.q - p.k) * slopes)))
        in
        let o, lse =
          Nx.attention ?lengths ?mask ~score ~acc ~kv:(Nx.Dense { k; v }) q
        in
        let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
        Nx.add (Nx.sum (Nx.mul w o)) (Nx.sum (Nx.mul w2 (finite lse)))
    | _ -> invalid_arg "loss"
  in
  let cut = loss ~lengths mask and whole = loss (Some hiding) in
  let close msg a b =
    let a = Nx.to_array a and b = Nx.to_array b in
    Array.iteri
      (fun i x ->
        at_most ~msg float_exact
          ~than:(tol *. (1. +. Float.abs x))
          (Float.abs (x -. b.(i))))
      a
  in
  let xs = [ q; k; v; slopes ] in
  List.iter2 (close "gradient")
    (Rune.grad T.(list tensor) whole xs)
    (Rune.grad T.(list tensor) cut xs);
  let ts = List.mapi (fun i x -> draw acc c (20. +. Float.of_int i) (Nx.shape x)) xs in
  close "tangent"
    (snd (Rune.jvp T.(list tensor) T.tensor whole xs ts))
    (snd (Rune.jvp T.(list tensor) T.tensor cut xs ts))

(* Rows of no key, of some and of every key, under each mask, rows
   whose groups interleave, in runs of one row and of several within a
   larger group, and rows of one group below every key. *)
let length_examples =
  List.map
    (fun (mask, lengths) ->
      {
        hk = 1;
        groups = 2;
        tq = 3;
        tk = 9;
        dk = 2;
        dv = 2;
        page = None;
        table = [| 0; 0 |];
        lengths = Some lengths;
        mask;
        alibi = true;
        seed = 0.5;
      })
    [
      (Causal, [| 0; 9 |]);
      (Captured, [| 4; 10 |]);
      (Unmasked, [| 1; 0 |]);
      (Causal, [| 1; 9; 2; 9; 1; 9; 5; 9 |]);
      (Causal, [| 1; 1; 9; 1; 1; 9; 9; 2 |]);
      (Causal, [| 3; 4 |]);
    ]

(* Ten lead indices' lengths in [[0, tk + 1]], over dense keys of [tk]
   from 3 to 12. In one case each of [arrangements]' covers holds with a
   chance above 0.55 at each [tk] (measured over 10^5 draws), so the cases
   of a run all miss one with a chance below 10^-10. *)
let length_case =
  let open Gen in
  with_pp pp_case
    (let* c = case in
     let* tk = int_range 3 12 in
     let+ lengths = array ~size:(constant 10) (int_range 0 (tk + 1)) in
     { c with page = None; tk; lengths = Some lengths })

(* The most elements a result of an operation of [f ()] holds, a view's
   excepted: the largest array [f] stores. *)
let stored f =
  let most = ref 0 in
  let rule : type r. Nx.Prim.interpretation -> by:string -> r Nx.Prim.t -> r =
   fun _ ~by op ->
    let r = Nx.Prim.eval ~by op in
    (match op with
    | Move _ -> ()
    | _ ->
        Nx.Prim.iter_results
          (fun y -> most := max !most (numel (Nx.shape y)))
          op r);
    r
  in
  Nx.Prim.interpret ~name:"stored" Extent rule (fun _ -> ignore (f ()));
  !most

(* The eager derivative computes over each lead index's keys before its
   length: of 64 keys, lengths 3 and 0 leave it no array of the whole pair
   loop, in reverse mode and in forward mode. *)
let test_padded_work () =
  let lead = [| 2 |] and hq = 2 and tq = 4 and tk = 64 in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 1.3) +. seed)))
  in
  let lengths = Nx.create Nx.int64 lead [| 3L; 0L |] in
  let loss = function
    | [ q; k; v ] ->
        let o, _ =
          Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float64
            ~kv:(Nx.Dense { k; v }) q
        in
        Nx.sum o
    | _ -> invalid_arg "loss"
  in
  let xs = [ f [| 2; hq; tq; 3 |] 1.; f [| 2; 1; tk; 3 |] 2.; f [| 2; 1; tk; 2 |] 3. ] in
  let pairs = 2 * hq * tq * tk in
  less ~msg:"reverse mode" Testable.int ~than:pairs
    (stored (fun () -> Rune.grad T.(list tensor) loss xs));
  let ts = List.map Nx.ones_like xs in
  less ~msg:"forward mode" Testable.int ~than:pairs
    (stored (fun () -> Rune.jvp T.(list tensor) T.tensor loss xs ts))

module One = (val Nx.devices [ Nx_support.memory 0 ])

(* Under lengths of no key the eager gradient lies where its operands lie,
   on a set of its own, and is zero. *)
let test_no_key_placement () =
  let f s seed =
    Nx.place One.on
      (Nx.create Nx.float64 s
         (Array.init (numel s) (fun k ->
              Float.sin ((Float.of_int k *. 1.3) +. seed))))
  in
  let lengths = Nx.place One.on (Nx.create Nx.int64 [| 2 |] [| 0L; 0L |]) in
  let loss = function
    | [ q; k; v ] ->
        let o, _ =
          Nx.attention ~lengths ~acc:Nx.float64 ~kv:(Nx.Dense { k; v }) q
        in
        Nx.sum o
    | _ -> invalid_arg "loss"
  in
  let xs = [ f [| 2; 2; 3; 3 |] 1.; f [| 2; 1; 4; 3 |] 2.; f [| 2; 1; 4; 2 |] 3. ] in
  List.iter2
    (fun x g ->
      equal ~msg:"placement" (Nx_support.placement ()) (Nx.placement x)
        (Nx.placement g);
      equal ~msg:"gradient" (Testable.array float_exact)
        (Array.make (Nx.numel x) 0.) (Nx.to_array g))
    xs
    (Rune.grad T.(list tensor) loss xs)

(* A length acts as its clamp into [[0, tk]], int64's extremes included:
   the eager gradient under lengths [max_int] and [min_int] has the bits of
   the gradient under [tk] and [0]. *)
let test_length_extremes () =
  let tk = 4 in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 1.3) +. seed)))
  in
  let loss lengths = function
    | [ q; k; v ] ->
        let o, _ =
          Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float64
            ~kv:(Nx.Dense { k; v }) q
        in
        Nx.sum o
    | _ -> invalid_arg "loss"
  in
  let xs = [ f [| 2; 2; 3; 3 |] 1.; f [| 2; 1; tk; 3 |] 2.; f [| 2; 1; tk; 2 |] 3. ] in
  let grad lens =
    Rune.grad T.(list tensor) (loss (Nx.create Nx.int64 [| 2 |] lens)) xs
  in
  List.iter2
    (fun a b -> equal ~msg:"gradient" (Testable.array Testable.int64) (bits a) (bits b))
    (grad [| Int64.of_int tk; 0L |])
    (grad [| Int64.max_int; Int64.min_int |]);
  (* Compiled, lengths past int32's range clamp as they do eagerly: 2^32 + 1 is
     every key, not one. *)
  Rune_support.Compiled.here ();
  let jit lens =
    match xs with
    | [ q; k; v ] ->
        let f lengths q k v =
          fst
            (Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float64
               ~kv:(Nx.Dense { k; v })
               q)
        in
        bits
          (Rune.jit
             T.(tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
             f
             (Nx.create Nx.int64 [| 2 |] lens)
             q k v)
    | _ -> invalid_arg "jit"
  in
  let expect = jit [| Int64.of_int tk; 0L |] in
  List.iter
    (fun lens ->
      equal ~msg:"o compiled" (Testable.array Testable.int64) expect (jit lens))
    [
      [| Int64.max_int; Int64.min_int |];
      [| 4294967297L; -4294967295L |];
      [| Int64.of_int tk; 0L |];
    ]

(* Values and keys past a row's length are never read, by the derivative
   either: NaN there leaves every cotangent and tangent finite, eagerly and
   compiled, and the keys' and values' past each length zero. *)
let test_past_length () =
  Rune_support.Compiled.here ();
  let lead = [| 2 |] and tk = 8 and lens = [| 3; 5 |] in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k -> Float.sin ((Float.of_int k *. 1.7) +. seed)))
  in
  let poisoned s seed =
    let x = Nx.to_array (f s seed) in
    let per = numel (Array.sub s 1 3) and d = s.(3) in
    Array.iteri
      (fun i _ -> if i / per |> fun b -> i mod per / d mod tk >= lens.(b) then x.(i) <- Float.nan)
      x;
    Nx.create Nx.float64 s x
  in
  let lengths = Nx.create Nx.int64 lead (Array.map Int64.of_int lens) in
  let loss = function
    | [ q; k; v ] ->
        let o, lse =
          Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float64
            ~kv:(Nx.Dense { k; v }) q
        in
        let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
        Nx.add (Nx.sum o) (Nx.sum (finite lse))
    | _ -> invalid_arg "loss"
  in
  let xs =
    [ f [| 2; 2; 4; 3 |] 1.; poisoned [| 2; 1; tk; 3 |] 2.; poisoned [| 2; 1; tk; 2 |] 3. ]
  in
  let finite msg x =
    Array.iter
      (fun v -> equal ~msg Testable.bool true (Float.is_finite v))
      (Nx.to_array x)
  in
  List.iter (finite "eager gradient") (Rune.grad T.(list tensor) loss xs);
  List.iter (finite "compiled gradient")
    (Rune.jit T.(list tensor @-> returns (list tensor)) (Rune.grad T.(list tensor) loss) xs);
  let ts = List.map (fun x -> Nx.ones_like x) xs in
  finite "tangent" (snd (Rune.jvp T.(list tensor) T.tensor loss xs ts))

(* A tile of the derivative's kernels holds a whole number of steps of every
   core's [N] and [K], as either operand order names them: the kernels loop
   [tile / k] times, so a tile shorter than a step would run no product and
   leave each cotangent zero. CDNA 4's K of 32 is the case no machine here
   runs. *)
let tile_steps () =
  let open Tolk in
  let cores =
    List.concat
      Tc.
        [
          cuda_sm75;
          cuda_sm80;
          amd_rdna3;
          amd_rdna4;
          amd_cdna3;
          amd_cdna4;
          metal;
        ]
  in
  let check tc =
    let n, _, k = Tc.dims tc in
    List.iter
      (fun wide ->
        let t = Rune.attention_tile tc ~wide in
        at_least ~msg:"keys of a tile" Testable.int ~than:(if wide then 16 else 32) t;
        equal ~msg:"whole steps of N" Testable.int 0 (t mod n);
        equal ~msg:"whole steps of K" Testable.int 0 (t mod k))
      [ false; true ]
  in
  List.iter
    (fun tc ->
      check tc;
      check (Tc.transpose tc))
    cores

(* Starts and rows

   A start hides the keys before it as a length hides those past it, and a table
   read by rows is the table their rows gather. Each law draws a case of
   [case]'s over two lead indices with a start each. *)

(* A start of [tk] keys: int's extremes, before the keys, at a page's edges, at
   the last key, at [tk] and past it, and anywhere between. *)
let start_in ~page tk =
  let open Gen in
  frequency
    [
      (1, of_list [ min_int; max_int; -1; 0 ]);
      (1, of_list [ page - 1; page; page + 1 ]);
      (1, of_list [ tk - 1; tk; tk + 1 ]);
      (3, int_range 0 tk);
    ]

(* A case of [dts] with two starts, [start_in ~page tk]'s. *)
let with_starts dts =
  let open Gen in
  let* d, c = any_of dts case in
  let page = Option.value c.page ~default:1 in
  let+ starts = array ~size:(constant 2) (start_in ~page c.tk) in
  (d, c, starts)

let pp_starts ppf (d, c, s) =
  Format.fprintf ppf "%a starts %s" pp_typed (d, c)
    (String.concat "," (Array.to_list (Array.map string_of_int s)))

let lead2 = [| 2 |]
let starts_of s = Nx.create Nx.int64 lead2 (Array.map Int64.of_int s)

(* [c]'s inputs over two lead indices: its query, keys and values. *)
let operands dt c =
  let k, v = keys dt c lead2 in
  (draw dt c 1. [| 2; hq c; c.tq; c.dk |], k, v)

(* [f] of the query, keys and values compiled. *)
let compiled f q k v =
  Rune.jit
    T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
    f q k v

let same_bits msg a b = equal ~msg (array int64) (bits a) (bits b)

(* Each lead index's keys within its start and length, clamped into [[0,
   tk]]. *)
let range c starts b =
  let clamp x = max 0 (min c.tk x) in
  let len = match c.lengths with Some l -> clamp l.(b) | None -> c.tk in
  (clamp starts.(b), len)

(* [f], [c]'s call, compiled within the sum of eager's bound and the compiled
   call's ([tolerances]) of eager's. *)
let within dt acc c f =
  let q, k, v = operands dt c in
  let o, lse = f q k v in
  Rune_support.Compiled.here ();
  let o', lse' = compiled f q k v in
  let o = Nx.to_array o and o' = Nx.to_array o' in
  let lse' = Nx.to_array lse' in
  Array.iteri
    (fun i l ->
      let l' = lse'.(i) in
      if l = Float.neg_infinity then
        equal ~msg:"an empty row's lse" float_exact l l'
      else begin
        let tl, to_ = tolerances dt acc c l in
        at_most ~msg:"lse" float_exact ~than:tl (Float.abs (l -. l'));
        for d = 0 to c.dv - 1 do
          let j = (i * c.dv) + d in
          at_most ~msg:"o" float_exact ~than:to_ (Float.abs (o.(j) -. o'.(j)))
        done
      end)
    (Nx.to_array lse)

(* Law: the compiled call with starts is {!within} its bound. *)
let law_starts_jit (D (dt, acc), c, starts) =
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  cover "a start of min_int" (Array.mem min_int starts);
  cover "starts that hide no key" (Array.for_all (fun s -> s <= 0) starts);
  cover "a start within the keys"
    (Array.exists (fun s -> s > 0 && s < c.tk) starts);
  cover "a start past the length"
    (List.exists
       (fun b ->
         let s, l = range c starts b in
         s >= l)
       [ 0; 1 ]);
  within dt acc c (call acc c ~lead:lead2 ~starts:(starts_of starts))

(* A loss of [c]'s [o] and [lse], as [grad_loss]'s, and its gradient in the
   query, keys and values compiled. *)
let compiled_grad (type a) (acc : (float, a) Nx.dtype) c ~starts ?table q k v =
  let w = draw acc c 10. [| 2; hq c; c.tq; c.dv |] in
  let w2 = draw acc c 11. [| 2; hq c; c.tq |] in
  let loss = function
    | [ q; k; v ] ->
        let o, lse = call acc c ~lead:lead2 ~starts ?table q k v in
        let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
        Nx.add
          (Nx.sum (Nx.mul w (Nx.cast acc o)))
          (Nx.sum (Nx.mul w2 (finite lse)))
    | _ -> invalid_arg "loss"
  in
  Rune.jit
    T.(list tensor @-> returns (list tensor))
    (Rune.grad T.(list tensor) loss)
    [ q; k; v ]

(* A NaN, an infinity or a negative one, by position. *)
let nonfinite i =
  match i mod 3 with
  | 0 -> Float.nan
  | 1 -> Float.infinity
  | _ -> Float.neg_infinity

(* Table entries of a page that holds no key of its row's range: in the pools,
   the NaN page, past the pages, and int64's extremes. *)
let arbitrary = [| 0L; 1L; 2L; 3L; 4L; -1L; Int64.min_int; Int64.max_int |]

(* Law: keys and values outside each row's [[start, length)], NaN and
   infinities, and table entries of pages that hold no key of it, whatever they
   name, give the compiled call and its compiled gradient the bits of finite
   keys and values and [-1] entries there. Pools hold a fourth page of NaN,
   which no entry names but those arbitrary ones. A gradient adds a zero a key
   outside the range sends to the pool's page its entry names, which can turn a
   [-0] sum into [+0]: gradients compare but for the sign of a zero. *)
let law_outside (D (dt, acc), c, starts) =
  cover "paged" (c.page <> None);
  Rune_support.Compiled.here ();
  let inside b key =
    let s, l = range c starts b in
    s <= key && key < l
  in
  let q, k, v = operands dt c in
  let poison x =
    (* [x] of dense keys, [[2; hk; tk; d]], at each key outside its row's
       range. *)
    let s = Nx.shape x in
    let d = s.(3) and per = s.(1) * s.(2) * s.(3) in
    let a = Nx.to_array x in
    Array.iteri
      (fun i _ ->
        if not (inside (i / per) (i / d mod c.tk)) then a.(i) <- nonfinite i)
      a;
    Nx.create (Nx.dtype x) s a
  in
  let unsigned x =
    Array.map (fun v -> Int64.bits_of_float (v +. 0.)) (Nx.to_array x)
  in
  let check (f_clean, f_bad) (g_clean, g_bad) =
    let o, lse = f_clean () and o', lse' = f_bad () in
    same_bits "o" o o';
    same_bits "lse" lse lse';
    List.iter2
      (fun g g' ->
        equal ~msg:"gradient" (array int64) (unsigned g) (unsigned g'))
      (g_clean ()) (g_bad ())
  in
  let st = starts_of starts in
  match c.page with
  | None ->
      cover "a key outside a row's range"
        (List.exists
           (fun b ->
             List.exists (fun key -> not (inside b key)) (List.init c.tk Fun.id))
           [ 0; 1 ]);
      let k' = poison k and v' = poison v in
      let f k v () = compiled (call acc c ~lead:lead2 ~starts:st) q k v in
      let g k v () = compiled_grad acc c ~starts:st q k v in
      check (f k v, f k' v') (g k v, g k' v')
  | Some p ->
      let pages = c.tk / p in
      let nan_page x =
        Nx.concatenate ~axis:0
          [ x; Nx.full_like (Nx.slice [ R (0, 1) ] x) Float.nan ]
      in
      let k = nan_page k and v = nan_page v in
      (* Each entry of the case's table, [3] moved past the four pages, and
         whether its page holds a key of its row's range. *)
      let holds b j =
        List.exists (inside b) (List.init p (fun i -> (j * p) + i))
      in
      cover "a page that holds no key of its row's range"
        (List.exists
           (fun b ->
             List.exists (fun j -> not (holds b j)) (List.init pages Fun.id))
           [ 0; 1 ]);
      let table bad =
        Nx.create Nx.int64 [| 2; pages |]
          (Array.init (2 * pages) (fun i ->
               let b = i / pages and j = i mod pages in
               let e =
                 Int64.of_int (if c.table.(i) = 3 then 4 else c.table.(i))
               in
               if holds b j then e
               else if bad then
                 arbitrary.((i + int_of_float c.seed) mod Array.length arbitrary)
               else -1L))
      in
      let clean = table false and bad = table true in
      (* The pools' slots no row reads within its range, a key below a start in
         a page that holds the range among them, poisoned. *)
      let read e o =
        List.exists
          (fun b ->
            List.exists
              (fun j ->
                let i = (b * pages) + j in
                let e' = if c.table.(i) = 3 then 4 else c.table.(i) in
                e' = e && holds b j && inside b ((j * p) + o))
              (List.init pages Fun.id))
          [ 0; 1 ]
      in
      let poison_pool x =
        let s = Nx.shape x in
        let d = s.(3) and per = s.(1) * s.(2) * s.(3) in
        let a = Nx.to_array x in
        Array.iteri
          (fun i _ ->
            if not (read (i / per) (i / d mod p)) then a.(i) <- nonfinite i)
          a;
        Nx.create (Nx.dtype x) s a
      in
      cover "a slot below a start in a page holding the range"
        (List.exists
           (fun b ->
             let s, _ = range c starts b in
             List.exists
               (fun j -> holds b j && j * p < s)
               (List.init pages Fun.id))
           [ 0; 1 ]);
      let k' = poison_pool k and v' = poison_pool v in
      let f k v table () =
        compiled (call acc c ~lead:lead2 ~starts:st ~table) q k v
      in
      let g k v table () = compiled_grad acc c ~starts:st ~table q k v in
      check (f k v clean, f k' v' bad) (g k v clean, g k' v' bad)

(* The table [entries], [[n; pages]], as [rows] read it: row [b] is its row
   [rows.(b)], or [-1] throughout where [rows.(b)] is outside [[0, n)]. *)
let gathered ~n ~pages entries rows =
  Nx.create Nx.int64
    [| Array.length rows; pages |]
    (Array.init
       (Array.length rows * pages)
       (fun i ->
         let r = rows.(i / pages) in
         if r >= 0 && r < n then entries.((r * pages) + (i mod pages)) else -1L))

(* [c] paged: its pages, of two keys where dense, and its pool of three. *)
let paged c =
  let page = Option.value c.page ~default:2 in
  let blocks = Array.length c.table / 2 in
  { c with page = Some page; tk = page * blocks }

(* A case read by rows: a table of [n] rows, [0] to [3], of entries in [[-1,
   3]], and each lead index's row, repeated, out of range or an int's
   extreme. *)
let rows_case dts =
  let open Gen in
  let* d, c, starts = with_starts dts in
  let c = paged c in
  let pages = c.tk / Option.get c.page in
  let* n = int_range 0 3 in
  let* entries = array ~size:(constant (n * pages)) (int_range (-1) 3) in
  let row =
    if n = 0 then of_list [ -1; 0; min_int; max_int ]
    else
      frequency
        [ (3, int_range 0 (n - 1)); (1, of_list [ -1; n; min_int; max_int ]) ]
  in
  let* rows = array ~size:(constant 2) row in
  let+ with_start = bool in
  ( d,
    c,
    (if with_start then Some starts else None),
    (n, Array.map Int64.of_int entries, rows) )

let pp_rows ppf (d, c, starts, (n, _, rows)) =
  let ints a = String.concat "," (Array.to_list (Array.map string_of_int a)) in
  Format.fprintf ppf "%a starts %s n %d rows %s" pp_typed (d, c)
    (match starts with Some s -> ints s | None -> "none")
    n (ints rows)

(* Law: a table read by rows has the bits of the table they gather, and so does
   its gradient, eagerly. Compiled, the call is {!within} eager's bound: on a
   host the compiler orders a row's sum for the program that gathers the table
   apart. The compiled gradient adds the same products as the eager one in an
   order the compiler chooses, so it is that gradient within [law_grad]'s
   tolerances. *)
let law_rows ((D (dt, acc) as d), c, starts, (n, entries, rows)) =
  let pages = c.tk / Option.get c.page in
  cover "repeated rows" (rows.(0) = rows.(1));
  cover "a row outside the table" (Array.exists (fun r -> r < 0 || r >= n) rows);
  cover "an int's extreme"
    (Array.exists (fun r -> r = min_int || r = max_int) rows);
  cover "a table of no row" (n = 0);
  let q, k, v = operands dt c in
  let starts = Option.map starts_of starts in
  let by_rows =
    let table = Nx.create Nx.int64 [| n; pages |] entries in
    call acc c ~lead:lead2 ?starts ~table ~rows:(starts_of rows)
  in
  let picked =
    call acc c ~lead:lead2 ?starts ~table:(gathered ~n ~pages entries rows)
  in
  let both msg (o, lse) (o', lse') =
    same_bits (msg ^ " o") o o';
    same_bits (msg ^ " lse") lse lse'
  in
  both "eager" (picked q k v) (by_rows q k v);
  let w = draw acc c 10. [| 2; hq c; c.tq; c.dv |] in
  let grad f =
    let loss = function
      | [ q; k; v ] ->
          let o, lse = f q k v in
          let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
          Nx.add (Nx.sum (Nx.mul w (Nx.cast acc o))) (Nx.sum (finite lse))
      | _ -> invalid_arg "loss"
    in
    Rune.grad T.(list tensor) loss
  in
  let g = grad by_rows [ q; k; v ] in
  List.iter2 (same_bits "gradient") (grad picked [ q; k; v ]) g;
  within dt acc c by_rows;
  let tol = if is_float64 d then 1e-9 else 1e-3 in
  let close = array (float_rel ~rel:tol ~abs:tol) in
  List.iter2
    (fun g g' ->
      equal ~msg:"compiled gradient" close (Nx.to_array g) (Nx.to_array g'))
    g
    (Rune.jit
       T.(list tensor @-> returns (list tensor))
       (grad by_rows) [ q; k; v ])

(* Law: lanes of their own starts, rows and tables or pools, mapped by vmap, are
   each lane's call, bit for bit: vmap reads lanes' tables as one table of every
   lane's rows, and a row out of range stays out of range. *)
let law_vmap_rows (D (dt, acc), c, starts, (n, entries, rows)) =
  let pages = c.tk / Option.get c.page in
  let own_table = int_of_float c.seed mod 2 = 0 in
  let own_pools = int_of_float (c.seed *. 3.) mod 2 = 0 in
  cover "lanes' own tables" own_table;
  cover "lanes' own pools" own_pools;
  cover "a row outside the table" (Array.exists (fun r -> r < 0 || r >= n) rows);
  let q = draw dt c 1. [| hq c; c.tq; c.dk |] in
  let k, v = keys dt c lead2 in
  let k2, v2 = keys dt { c with seed = c.seed +. 0.5 } lead2 in
  let starts = Option.value starts ~default:[| 0; c.tk |] in
  let table i =
    Nx.create Nx.int64 [| n; pages |]
      (Array.map
         (fun e ->
           if i = 1 && e >= 0L then Int64.rem (Int64.add e 1L) 3L else e)
         entries)
  in
  let one x = Nx.create Nx.int64 [||] [| Int64.of_int x |] in
  let lane k v table r s =
    call acc c ~lead:[||] ~starts:s ~table ~rows:r q k v
  in
  let ks = [| k; k2 |] and vs = [| v; v2 |] in
  let each =
    List.map
      (fun i ->
        let k = if own_pools then ks.(i) else k
        and v = if own_pools then vs.(i) else v in
        let t = if own_table then table i else table 0 in
        lane k v t (one rows.(i)) (one starts.(i)))
      [ 0; 1 ]
  in
  let each_o = Nx.stack ~axis:0 (List.map fst each)
  and each_lse = Nx.stack ~axis:0 (List.map snd each) in
  let r = starts_of rows and s = starts_of starts in
  let tables = Nx.stack ~axis:0 [ table 0; table 1 ] in
  let mapped_o, mapped_lse =
    match (own_pools, own_table) with
    | true, true ->
        Rune.vmap
          T.(
            tensor @-> tensor @-> tensor @-> tensor @-> tensor
            @-> returns (pair tensor tensor))
          lane
          (Nx.stack [ k; k2 ])
          (Nx.stack [ v; v2 ])
          tables r s
    | true, false ->
        Rune.vmap
          T.(
            tensor @-> tensor @-> tensor @-> tensor
            @-> returns (pair tensor tensor))
          (fun k v r s -> lane k v (table 0) r s)
          (Nx.stack [ k; k2 ])
          (Nx.stack [ v; v2 ])
          r s
    | false, true ->
        Rune.vmap
          T.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
          (fun t r s -> lane k v t r s)
          tables r s
    | false, false ->
        Rune.vmap
          T.(tensor @-> tensor @-> returns (pair tensor tensor))
          (fun r s -> lane k v (table 0) r s)
          r s
  in
  same_bits "o" each_o mapped_o;
  same_bits "lse" each_lse mapped_lse

(* Rune.grad against central differences under starts and lengths, as [grads]
   derives: rows of fewer keys only lower its bounds. The keys' and values'
   gradients are exactly zero, of either sign, outside each row's [[start,
   length)]. *)
let start_grads (lens, starts) =
  let tk = 7 in
  let lengths = Nx.create Nx.int64 [| 2 |] lens in
  let starts_t = Nx.create Nx.int64 [| 2 |] starts in
  let w =
    Nx.create Nx.float64 [| 2; 4; 5; 2 |]
      (Array.init 80 (fun k -> Float.sin (Float.of_int k)))
  in
  let loss = function
    | [ q; k; v ] ->
        let o, _ =
          Nx.attention ~lengths ~starts:starts_t ~mask:Nx.causal ~acc:Nx.float64
            ~kv:(Nx.Dense { k; v })
            q
        in
        Nx.sum (Nx.mul w o)
    | _ -> invalid_arg "loss"
  in
  let f s seed =
    Nx.create Nx.float64 s
      (Array.init (numel s) (fun k ->
           Float.sin ((Float.of_int k *. 2.3) +. seed)))
  in
  let params =
    [ f [| 2; 4; 5; 3 |] 1.; f [| 2; 2; tk; 3 |] 2.; f [| 2; 2; tk; 2 |] 3. ]
  in
  equal ~msg:"gradient" (result unit string) (Ok ())
    (Rune.check_grads ~eps:2e-6 ~tol:2e-6 T.(list tensor) loss params);
  let clamp x = Int64.to_int (Int64.max 0L (Int64.min (Int64.of_int tk) x)) in
  let outside b key = key < clamp starts.(b) || key >= clamp lens.(b) in
  let zero_outside name g =
    let s = Nx.shape g in
    let per = s.(1) * s.(2) * s.(3) and d = s.(3) in
    Array.iteri
      (fun i x ->
        if outside (i / per) (i / d mod tk) then
          equal
            ~msg:(name ^ " outside the range")
            int64 0L
            (Int64.bits_of_float (x +. 0.)))
      (Nx.to_array g)
  in
  match Rune.grad T.(list tensor) loss params with
  | [ _; dk; dv ] ->
      zero_outside "dk" dk;
      zero_outside "dv" dv
  | _ -> invalid_arg "start_grads"

let start_grad_cases =
  [
    ([| 6L; 7L |], [| 2L; -1L |]);
    ([| 7L; 5L |], [| 3L; 5L |]);
    ([| 4L; 7L |], [| Int64.min_int; 6L |]);
  ]

let start_grad_id (lens, starts) =
  let ints a =
    String.concat "," (Array.to_list (Array.map Int64.to_string a))
  in
  Printf.sprintf "lengths %s starts %s" (ints lens) (ints starts)

(* Rows of no table row and zero lead indices: the compiled call and its
   gradient are the eager one's, empty. *)
let test_no_lead () =
  let c = paged (List.nth forms 1) in
  let pages = c.tk / Option.get c.page in
  let q = draw Nx.float32 c 1. [| 0; hq c; c.tq; c.dk |] in
  let k, v = keys Nx.float32 c [| 0 |] in
  let f =
    call Nx.float32 c ~lead:[| 0 |]
      ~starts:(Nx.create Nx.int64 [| 0 |] [||])
      ~table:(Nx.create Nx.int64 [| 0; pages |] [||])
      ~rows:(Nx.create Nx.int64 [| 0 |] [||])
  in
  let o, lse = f q k v and o', lse' = compiled f q k v in
  same_bits "o" o o';
  same_bits "lse" lse lse'

(* Examples that reach each cover of their laws on every run. *)
let f32 = D (Nx.float32, Nx.float32)
let f64 = D (Nx.float64, Nx.float64)
let dense_example = List.nth examples 0
let paged_example = List.nth examples 1

(* Starts at most [0]; pages of two of six keys, lengths [3] and [6]: a start
   past the first length and one within the keys; and starts within the first
   and the second block of keys of a causal prefill in blocks of rows. *)
let starts_examples =
  [
    (f32, paged_example, [| min_int; 0 |]);
    (f64, dense_example, [| -1; 0 |]);
    (f32, List.hd blocked, [| min_int; -1 |]);
    (f32, paged_example, [| 4; 2 |]);
    (f32, List.hd blocked, [| 70; 150 |]);
  ]

(* And starts within a page, below which its slots are poisoned. *)
let outside_examples =
  [
    (f32, dense_example, [| 1; 0 |]);
    (f64, paged_example, [| 4; 2 |]);
    (f32, paged_example, [| 1; 3 |]);
  ]

let rows_examples =
  [
    (f32, paged_example, None, (2, [| 0L; 1L; -1L; 2L; 1L; 0L |], [| 1; 1 |]));
    (f64, paged_example, Some [| 1; 0 |], (0, [||], [| max_int; -1 |]));
  ]

(* Heads of every size, in float32 and bfloat16. *)
let heads = Attentions.heads Nx.Dtype.[ Any Nx.float32; Any Nx.bfloat16 ]

let head_id (c : Attentions.t) =
  let (Nx.Dtype.Any dt) = c.dtype in
  Printf.sprintf "%s dk %d dv %d" (Nx.Dtype.name dt) c.dk c.dv

let wide = [ D (Nx.float32, Nx.float32); D (Nx.float64, Nx.float64) ]

(* Each compiled law's examples, its forms in each pair of dtypes, compile
   together, and its drawn cases on their forms. A law whose examples make a few
   dozen kernels in all compiles them as one program, which keeps every worker
   compiling to its end: on fudge 36 examples of 57 kernels took 2.3 s as one
   program and 2.8 s as three. *)
let pair_forms = typed pairs forms

(* [compiled law] is [law], skipped where the host compiles nothing before its
   batch's program is traced and lowered, which costs most of a compile.
   {!Batch} skips only once the compile fails: a program of 40 attention calls
   took past 60 s to get there on a slow host without Clang. *)
let compiled law c =
  Rune_support.Compiled.here ();
  law c

(* The jit law of each pair of dtypes, in a test of its own: each form compiles
   an attention kernel of its own in each pair, 100 to 1300 lines of C, and the
   39 kernels take over 4 s of one core to generate and compile, past a slow
   host's per-test limit. *)
let jit_laws =
  List.map
    (fun d ->
      let examples = typed [ d ] forms in
      let per = List.length examples in
      let law =
        compiled
          (Batch.apart ~per (law_jit_call O) (law_jit_call Lse) examples
             law_jit)
      in
      (d, examples, law))
    pairs

(* [each pp call check cases] is {!Batch.each} that prints a case before its
   check, so that a failure's output ends with the case at fault. *)
let each pp call check cases =
  let check c r =
    Format.printf "%a@." pp c;
    check c r
  in
  Batch.each call check cases

(* The cut law: its forms' calls compiled in one program and their gradients in
   another, which would else share the calls' intermediates. Drawn cases have
   the examples' forms, all of them at once, and run the examples' programs. *)
let law_cut =
  compiled (fun cases ->
      cut_covers cases;
      each pp_typed law_cut_call law_cut cases;
      each pp_typed law_cut_grad_call law_cut_grad cases)

let grad_examples = typed wide forms
let law_grad = compiled (Batch.law ~per:8 law_grad_call grad_examples law_grad)

(* What the float64 law's cases reach, all together. *)
let float64_covers (cases : Attentions.t list) =
  let dts =
    Nx.Dtype.[ Any Nx.float16; Any Nx.bfloat16; Any Nx.float32; Any Nx.float64 ]
  in
  let some label holds = cover label (List.exists holds cases) in
  (* Rows go in blocks from 128 on, over dense keys under a causal mask or a
     window (Attention.blocks). *)
  let in_blocks (c : Attentions.t) =
    c.page = None && c.tq >= 128 && (c.mask = Causal || c.mask = Window)
  in
  let pairs (c : Attentions.t) = c.tq > 0 && c.tk > 0 in
  List.iter
    (fun (Nx.Dtype.Any dt as dtype) ->
      let meets label holds =
        some
          (Nx.Dtype.name dt ^ ", " ^ label)
          (fun (c : Attentions.t) -> c.dtype = dtype && holds c)
      in
      meets "dense in one block" (fun c ->
          c.page = None && pairs c && not (in_blocks c));
      meets "rows in blocks" in_blocks;
      meets "paged" (fun c -> c.page <> None);
      meets "odd rows or keys" (fun c ->
          pairs c && c.dv > 0 && ((c.tq > 1 && c.tq mod 2 = 1) || c.tk mod 2 = 1));
      meets "sums of zeros" (fun c -> c.zeros))
    dts;
  List.iter
    (fun (label, mask) ->
      some label (fun (c : Attentions.t) -> c.mask = mask && pairs c))
    [
      ("no mask", Attentions.Unmasked);
      ("causal", Causal);
      ("a window", Window);
      ("documents", Documents);
      ("positions", Positions);
      ("a table of blocks", Blocks);
      ("a mask through floats", Opaque);
      ("spans", Spans);
      ("a reach", Reach);
    ];
  some "blocks of rows with lengths and starts" (fun c ->
      in_blocks c && c.lengths <> None && c.starts <> None);
  some "a decode row" (fun c -> c.tq = 1);
  some "odd rows and keys" (fun c -> c.tq > 1 && c.tq * c.tk mod 2 = 1);
  some "ALiBi" (fun c -> c.alibi);
  some "rising scores" (fun c -> c.rising);
  some "faint weights" (fun c -> c.faint);
  some "positive values" (fun c -> c.positive);
  some "NaN no row reads" (fun c -> c.nans);
  some "no row" (fun c -> c.tq = 0);
  some "no key" (fun c -> c.tk = 0);
  some "no column" (fun c -> c.dv = 0)

(* The law over the cases that tell a host's programs apart: those of a GPU's
   tiles, runs of keys and cores are test_jit_gpu's. *)
let float64_law =
  compiled (fun cases ->
      float64_covers cases;
      each Attentions.pp
        (Attentions.law_call (module Nx.Host))
        (Attentions.law_check ?composed:None ?wide:None)
        cases)

let composed_law =
  compiled
    (Batch.law ~per:16
       (Attentions.law_call (module Nx.Host))
       heads
       (Attentions.law_check ~composed:true ?wide:None))

(* Each dtype's gradient against central differences, under lengths that hold a
   row of no key or none. *)
let central =
  [
    (D (Nx.float32, Nx.float32), [| 6L; 7L |]);
    (D (Nx.float64, Nx.float64), [| 6L; 7L |]);
    (D (Nx.float32, Nx.float32), [| 0L; 3L |]);
    (D (Nx.float64, Nx.float64), [| 0L; 3L |]);
  ]

let central_id (d, lens) =
  if lens.(0) = 0L then dtypes_name d ^ ", a row of no key" else dtypes_name d

let central_grads ((D (dt, _) as d), lens) =
  if is_float64 d then grads dt ~eps:2e-6 ~tol:2e-6 lens ()
  else grads dt ~eps:1e-2 ~tol:2e-3 lens ()

(* Rows alone (nx.mli), compiled: another lane's start, row or table row, a row
   of NaN pages included, never changes a lane's bits. Lane 0 of three over the
   table [[3; 6]] while lane 1 changes. *)
let test_lanes_alone () =
  Rune_support.Compiled.here ();
  let sines s seed =
    Nx.create Nx.float32 s
      (Array.init (numel s) (fun k ->
           Float.sin ((Float.of_int k *. 0.37) +. seed)))
  in
  let pool seed d =
    Nx.concatenate ~axis:0
      [
        sines [| 8; 2; 25; d |] seed;
        Nx.full Nx.float32 [| 1; 2; 25; d |] Float.nan;
      ]
  in
  let k = pool 2. 8 and v = pool 3. 4 and q = sines [| 3; 4; 5; 8 |] 1. in
  let f starts rows table q k v =
    Nx.attention ~starts ~mask:Nx.causal ~acc:Nx.float32
      ~kv:(Nx.Paged { k; v; table; rows = Some rows })
      q
  in
  let jit =
    Rune.jit
      T.(
        tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
        @-> returns (pair tensor tensor))
      f
  in
  let lane0 starts rows table =
    let ints s a = Nx.create Nx.int64 s a in
    let o, lse =
      jit (ints [| 3 |] starts) (ints [| 3 |] rows)
        (ints [| 3; 6 |] table)
        q k v
    in
    (Array.sub (bits o) 0 80, Array.sub (bits lse) 0 20)
  in
  let table =
    [|
      3L; 0L; 7L; 1L; -1L; 2L; 6L; 4L; 5L; 0L; 1L; 2L; 2L; 3L; 4L; 5L; 6L; 7L;
    |]
  in
  let nans = Array.mapi (fun i x -> if i >= 6 && i < 12 then 8L else x) table in
  let o, lse = lane0 [| 30L; 0L; 0L |] [| 0L; 1L; 2L |] table in
  List.iter
    (fun (msg, starts, rows, table) ->
      let o', lse' = lane0 starts rows table in
      equal ~msg:(msg ^ ": o") (array int64) o o';
      equal ~msg:(msg ^ ": lse") (array int64) lse lse')
    [
      ("another start", [| 30L; 100L; 0L |], [| 0L; 1L; 2L |], table);
      ("another row", [| 30L; 0L; 0L |], [| 0L; 2L; 2L |], table);
      ("a row outside", [| 30L; 0L; 0L |], [| 0L; -1L; 2L |], table);
      ("a row of NaN pages", [| 30L; 0L; 0L |], [| 0L; 1L; 2L |], nans);
    ]

(* A compiled mask that captures a value computed over a broadcast: a test of
   one broadcast row, which repeats along the heads and the queries, and a sum
   of a row and a column, which repeats along the heads alone. Each gives the
   bits of the same mask passed stored whole, and eager's [o] within float32's
   bound for a mean of at most 9 terms: every score is 0, so each row's [o] is
   the mean of the values it sees. *)
let test_broadcast_capture () =
  Rune_support.Compiled.here ();
  let h = 2 and tq = 5 and tk = 9 and d = 4 in
  let f32 = Nx.float32 in
  let q = Nx.zeros f32 [| 1; h; tq; d |]
  and k = Nx.zeros f32 [| 1; h; tk; d |] in
  let v =
    Nx.create f32 [| 1; h; tk; d |]
      (Array.init (h * tk * d) (fun j -> Float.of_int ((j * 7 mod 9) - 4)))
  in
  (* Key 0 is seen from every row. *)
  let row =
    Nx.create f32 [| tk |] [| 9.; -1.; 2.; -3.; 0.; -0.; 4.; -5.; 1. |]
  in
  let column = Nx.create f32 [| tq; 1 |] [| 0.; 1.; -2.; 3.; -0. |] in
  let full = [| 1; h; tq; tk |] in
  let tested row =
    Nx.greater_equal_s (Nx.broadcast_to full (Nx.neg row)) (-1.)
  in
  let summed row =
    Nx.greater_equal_s
      (Nx.add (Nx.broadcast_to full row) (Nx.broadcast_to full column))
      0.
  in
  let attend m =
    fst (Nx.attention ~mask:(fun _ -> m) ~acc:f32 ~kv:(Nx.Dense { k; v }) q)
  in
  let s () = T.(tensor @-> returns tensor) in
  let stored = Rune.jit (s ()) attend in
  List.iter
    (fun (msg, mask) ->
      let o = Rune.jit (s ()) (fun row -> attend (mask row)) row in
      equal ~msg:(msg ^ ", stored") (array int64)
        (bits (stored (mask row)))
        (bits o);
      let eager = Nx.to_array (attend (mask row)) and o = Nx.to_array o in
      Array.iteri
        (fun j x ->
          at_most ~msg:(msg ^ ", eager") float_exact
            ~than:(9. *. 0x1p-24 *. (1. +. Float.abs x))
            (Float.abs (x -. o.(j))))
        eager)
    [ ("a tested row", tested); ("a row and a column summed", summed) ]

(* Each case of [cases] redrawn, for a law over all of them. *)
let all_redrawn pp redrawn cases =
  Gen.with_pp (Format.pp_print_list pp)
    (Batch.one_of_each (List.map (fun c -> redrawn [ c ]) cases))

let () =
  let case = Gen.with_pp pp_case case in
  exit
    (run "rune attention"
       [
         group "past a row's length"
           [
             test "the derivative reads no key or value there" test_past_length;
             test "the eager derivative stores no pair there" test_padded_work;
             test "lengths of no key keep the gradient where it lies"
               test_no_key_placement;
             test "a length acts as its clamp" test_length_extremes;
             prop
               ~examples:(typed wide length_examples)
               ~count:60 "lengths hide what a mask of their pairs hides"
               (any_of wide length_case) law_lengths;
           ];
         group "jvp by central differences"
           [
             prop ~examples:pair_forms ~count:180 "of a weighted sum of o"
               (any_of pairs case) law_jvp;
           ];
         group "gradients by central differences"
           [
             cases "of the query, keys and values" ~id:central_id central
               central_grads;
             test "of a float capture" capture_grads;
             test "through a page table" paged_grads;
           ];
         group "vmap is each lane, bit for bit"
           [
             prop ~examples:pair_forms ~count:180
               "over keys and values the lanes share" (any_of pairs case)
               law_vmap;
             prop ~examples:pair_forms ~count:180 "over lanes' own pools"
               (any_of pairs case) law_vmap_pools;
           ];
         group "results"
           [
             (* On the host lse is the scores' alone, whatever the values'
                columns. *)
             test
               "of values of no column are the full call's lse and gradient \
                bits" (fun () ->
                 Rune_support.Compiled.here ();
                 ignore
                   (Attentions.lse_only
                      (module Nx.Host)
                      ~bits:true ~rows:2 ~dims:110 (Nx.Dtype.Any Nx.float32)));
             test "returned twice are apart" (fun () ->
                 Rune_support.Compiled.here ();
                 Attentions.apart (module Nx.Host) (Nx.Dtype.Any Nx.float32));
             test "returned twice into two donated arguments are apart"
               (fun () ->
                 Rune_support.Compiled.here ();
                 Attentions.donated_twice
                   (module Nx.Host)
                   (Nx.Dtype.Any Nx.float32));
           ];
         group "jit within the bounds of eager"
           (List.map
              (fun (d, examples, law) ->
                prop ~examples ~count:12
                  ("over dense and paged keys, " ^ dtypes_name d)
                  (Gen.with_pp pp_typed (redrawn examples))
                  law)
              jit_laws
           @ [
               test "a mask capturing a value computed over a broadcast"
                 test_broadcast_capture;
             ]);
         group "jit within nx's bound of a float64 reference"
           [
             prop
               ~examples:[ Attentions.host_examples ]
               ~count:1 "every dtype"
               (all_redrawn Attentions.pp Attentions.redrawn
                  Attentions.host_examples)
               float64_law;
             cases "heads of 36 to 1024 dimensions, against the composition"
               ~id:head_id heads composed_law;
           ];
         group "jit over keys cut across two devices"
           [
             prop ~examples:[ cut_examples ] ~count:6
               "is within four times one device's bounds"
               (all_redrawn pp_typed redrawn cut_examples)
               law_cut;
           ];
         group "the eager gradient"
           [
             prop ~count:30 "in some operands is the full one's part"
               (any_of wide case) law_part;
           ];
         group "the gradient compiled"
           [
             cases "in some operands is the full one's part"
               ~id:(Format.asprintf "%a" Attentions.pp)
               Attentions.subset_examples (fun c ->
                 Rune_support.Compiled.here ();
                 Attentions.subsets_law (module Nx.Host) c);
           ];
         group "the eager jvp"
           [
             prop ~count:30 "in some operands is the full one's along zeros"
               (any_of wide case) law_jvp_part;
           ];
         group "the gradient compiled and in forward mode"
           [
             prop ~examples:grad_examples ~count:24 "is eager reverse mode's"
               (Gen.with_pp pp_typed (redrawn grad_examples))
               law_grad;
           ];
         group "the derivative's tiles"
           [ test "hold whole steps of each tensor core" tile_steps ];
         group "starts and rows"
           [
             prop ~examples:starts_examples ~count:12
               "compiled within the bounds of eager"
               (Gen.with_pp pp_starts (with_starts pairs))
               law_starts_jit;
             prop ~examples:outside_examples ~count:8
               "keys, values and pages outside the range reach nothing \
                compiled, nor its gradient"
               (Gen.with_pp pp_starts (with_starts pairs))
               law_outside;
             cases "the gradient by central differences, zero outside the range"
               ~id:start_grad_id start_grad_cases start_grads;
             prop ~examples:rows_examples ~count:6
               "rows have the bits of the table they gather, and compiled \
                are within eager's bounds"
               (Gen.with_pp pp_rows (rows_case pairs))
               law_rows;
             prop ~examples:rows_examples ~count:60
               "vmap over lanes' own starts, rows, tables and pools is each \
                lane"
               (Gen.with_pp pp_rows (rows_case pairs))
               law_vmap_rows;
             test "zero lead indices compile to eager's empty results"
               test_no_lead;
             test
               "another lane's start, row or table row never changes a lane's \
                bits compiled"
               test_lanes_alone;
           ];
       ])
