(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The index against exhaustive scoring at float64.

   The index scores at float32: a cosine of vectors of at most 6 floats of
   magnitude at most 2 lies within 1e-6 of its float64 value. Rows are drawn
   from few values, so that equal rows, zero rows and equal scores are
   frequent. *)

open Windtrap
module I = Minilm_unikernel.Index

let tol = 1e-6
let pairs r = List.map (fun (~id, ~score) -> (id, score)) r

(* The float64 cosine of [a] and [b], each norm at least 1e-12. *)
let cosine a b =
  let dot a b = Array.fold_left ( +. ) 0. (Array.map2 ( *. ) a b) in
  let norm a = Float.max (sqrt (dot a a)) 1e-12 in
  dot a b /. (norm a *. norm b)

let value = Gen.of_list [ -1.; 0.; 0.5; 1.; 2. ]
let vector dim = Gen.array ~size:(Gen.constant dim) value
let rows dim = Gen.array ~size:(Gen.int_range 0 12) (vector dim)

(* Rows [n; dim], a query, and k. *)
let case =
  let open Gen in
  let* dim = int_range 1 6 in
  let* rows = rows dim in
  let* q = vector dim in
  let+ k = int_range 0 15 in
  (rows, q, k)

let pp_case ppf (rows, q, k) =
  let v ppf a =
    Format.fprintf ppf "[%s]"
      (String.concat "; " (Array.to_list (Array.map string_of_float a)))
  in
  Format.fprintf ppf "rows %a@ query %a@ k %d"
    (Format.pp_print_list ~pp_sep:Format.pp_print_space v)
    (Array.to_list rows) v q k

let case = Gen.with_pp pp_case case

let matrix rows dim =
  Nx.create Nx.float32
    [| Array.length rows; dim |]
    (Array.concat (Array.to_list rows))

let exhaustive =
  prop "search agrees with exhaustive scoring" case (fun (rows, q, k) ->
      let dim = Array.length q and n = Array.length rows in
      let i = I.of_rows (matrix rows dim) in
      let got = pairs (I.search i ~k (Nx.create Nx.float32 [| dim |] q)) in
      let want = Array.map (cosine q) rows in
      cover "k past the rows" (k > n);
      cover "a zero row" (Array.exists (Array.for_all (( = ) 0.)) rows);
      equal int (min k n) (List.length got);
      List.iter (fun (id, s) -> equal (float tol) want.(id) s) got;
      (* Greatest first, the lower id first among equal scores. *)
      let rec ordered = function
        | (i, s) :: ((j, t) :: _ as rest) ->
            if s = t then less int ~than:j i else greater float_exact ~than:t s;
            ordered rest
        | _ -> ()
      in
      let rec tie = function
        | (_, s) :: ((_, t) :: _ as rest) -> s = t || tie rest
        | _ -> false
      in
      cover "equal scores" (tie got);
      ordered got;
      (* No row left out scores above the last one kept. *)
      match List.rev got with
      | [] -> ()
      | (_, last) :: _ ->
          Array.iteri
            (fun id s ->
              if not (List.mem_assoc id got) then
                at_most float_exact ~than:(last +. tol) s)
            want)

let add =
  let case =
    let open Gen in
    let* a, q, k = case in
    let+ b = rows (Array.length q) in
    (a, b, q, k)
  in
  let pp ppf (a, b, q, k) =
    Format.fprintf ppf "%a@ added at %d" pp_case
      (Array.append a b, q, k)
      (Array.length a)
  in
  let case = Gen.with_pp pp case in
  prop "adding rows is indexing them together" case (fun (a, b, q, k) ->
      let dim = Array.length q in
      let q = Nx.create Nx.float32 [| dim |] q in
      let added = I.add (I.of_rows (matrix a dim)) (matrix b dim) in
      let whole = I.of_rows (matrix (Array.append a b) dim) in
      equal int (Array.length a + Array.length b) (I.length added);
      equal
        (list (pair int float_exact))
        (pairs (I.search whole ~k q))
        (pairs (I.search added ~k q)))

let refuses =
  test "refuses misshapen values" (fun () ->
      let i = I.of_rows (Nx.zeros Nx.float32 [| 2; 3 |]) in
      equal int 3 (I.dim i);
      raises_match (Exn.invalid_arg ~sub:"[3]") (fun () ->
          I.of_rows (Nx.zeros Nx.float32 [| 3 |]));
      raises_match (Exn.invalid_arg ~sub:"[1; 4]") (fun () ->
          I.add i (Nx.zeros Nx.float32 [| 1; 4 |]));
      raises_match (Exn.invalid_arg ~sub:"k = -1") (fun () ->
          I.search i ~k:(-1) (Nx.zeros Nx.float32 [| 3 |]));
      raises_match (Exn.invalid_arg ~sub:"[1; 3]") (fun () ->
          I.search i ~k:1 (Nx.zeros Nx.float32 [| 1; 3 |])))

let () = exit (run "minilm-unikernel.index" [ exhaustive; add; refuses ])
