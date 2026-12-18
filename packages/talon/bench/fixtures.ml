(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Talon

let customers = 1500
let transactions = 40000
let keys = Nx.Rng.split ~n:15 (Nx.Rng.key 20240127)

(* [uniform k n] is [n] draws from [[0, 1)] of [keys.(k)]. *)
let uniform k n : float array =
  Nx.to_array (Nx.Rng.uniform ~key:keys.(k) Nx.float64 [| n |])

let normal k n : float array =
  Nx.to_array (Nx.Rng.normal ~key:keys.(k) Nx.float64 [| n |])

(* [ints k lo hi n] is [n] draws from [[lo, hi]] of [keys.(k)]. *)
let ints k lo hi n : int array =
  Array.map Int32.to_int
    (Nx.to_array
       (Nx.Rng.randint ~key:keys.(k)
          ~low:(Nx.full Nx.int32 [| n |] (Int32.of_int lo))
          (Nx.full Nx.int32 [| n |] (Int32.of_int (hi + 1)))))

let regions = [| "EMEA"; "AMER"; "APAC"; "LATAM" |]

(* Keep the dictionaries in the byte order of Kit.categorize. The draws index
   the original order of the choices. *)
let categorical choices =
  let dict = Array.copy choices in
  Array.sort String.compare dict;
  Type.categorical dict

let weighted k n choices =
  let pick u =
    let rec go i acc =
      let name, weight = choices.(i) in
      let acc = acc +. weight in
      if u < acc || i = Array.length choices - 1 then name else go (i + 1) acc
    in
    go 0 0.
  in
  Column.v (categorical (Array.map fst choices)) (Array.map pick (uniform k n))

let col n ty f = Column.v ty (Array.init n f)
let round scale x = Float.round (scale *. x) /. scale

(* Amounts follow a lognormal distribution with parameters 4 and 0.5, scaled by
   a seasonal factor in [0.85, 1.25). Round amounts and loyalty scores to two
   decimal places and discounts to three. *)
let generate () =
  let n = customers in
  let region = ints 0 0 3 n and loyalty = uniform 3 n in
  let buyers =
    Talon.v
      [
        ("customer_id", col n Type.int32 (fun i -> 1000 + i));
        ( "segment",
          weighted 1 n
            [|
              ("Enterprise", 0.25);
              ("Growth", 0.2);
              ("SMB", 0.3);
              ("Consumer", 0.25);
            |] );
        ("region", col n (categorical regions) (fun i -> regions.(region.(i))));
        ( "status",
          weighted 2 n
            [| ("active", 0.65); ("at_risk", 0.2); ("inactive", 0.15) |] );
        ( "loyalty_score",
          col n Type.float64 (fun i -> round 100. (20. +. (78. *. loyalty.(i))))
        );
        ("tenure_years", Column.v Type.int32 (ints 4 1 12 n));
      ]
  in
  let n = transactions in
  let customer = ints 5 0 (customers - 1) n in
  let quantity = ints 8 1 8 n and z = normal 9 n and season = uniform 10 n in
  let discount = uniform 11 n in
  let month = ints 13 1 12 n and day = ints 14 1 28 n in
  let amount i =
    round 100. (exp (4. +. (0.5 *. z.(i))) *. (0.85 +. (0.4 *. season.(i))))
  in
  let sales =
    Talon.v
      [
        ("transaction_id", col n Type.int32 (fun i -> i + 1));
        ("customer_id", col n Type.int32 (fun i -> 1000 + customer.(i)));
        ( "region",
          col n (categorical regions) (fun i -> regions.(region.(customer.(i))))
        );
        ( "category",
          weighted 6 n
            [|
              ("electronics", 0.2);
              ("grocery", 0.25);
              ("fashion", 0.15);
              ("home", 0.18);
              ("sports", 0.12);
              ("toys", 0.1);
            |] );
        ( "channel",
          weighted 7 n
            [|
              ("online", 0.45);
              ("retail", 0.35);
              ("mobile", 0.15);
              ("partner", 0.05);
            |] );
        ("amount", col n Type.float64 amount);
        ("quantity", Column.v Type.int32 quantity);
        ( "discount",
          col n Type.float64 (fun i -> round 1000. (0.25 *. discount.(i))) );
        ( "promo",
          weighted 12 n
            [|
              ("none", 0.55); ("coupon", 0.2); ("bundle", 0.15); ("loyalty", 0.1);
            |] );
        ( "event_date",
          col n Type.string (fun i ->
              Printf.sprintf "2024-%02d-%02d" month.(i) day.(i)) );
      ]
  in
  (buyers, sales)
