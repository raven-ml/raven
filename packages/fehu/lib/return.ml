(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let check_shapes fn named =
  match named with
  | [] -> ()
  | (n0, s0) :: rest ->
      if Array.length s0 = 0 then
        invalid_arg (Printf.sprintf "%s: %s has no time axis" fn n0);
      List.iter
        (fun (n, s) ->
          if s <> s0 then
            let pp s =
              "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"
            in
            invalid_arg
              (Printf.sprintf "%s: %s is %s, %s is %s" fn n (pp s) n0 (pp s0)))
        rest

(* True at row T - 1 alone, of [like]'s shape. *)
let final_row like =
  let n = Nx.ndim like in
  let pad = Array.init n (fun i -> if i = 0 then (0, 1) else (0, 0)) in
  let rest = Nx.slice [ Nx.R (0, Nx.dim 0 like - 1) ] like in
  Nx.pad pad true (Nx.full_like (Nx.cast Nx.bool rest) false)

(* G_t = b_t + a_t G_{t+1}, scanned from the last row back, with a new
   segment at each row where [ends] holds. A segment's end is selected, so
   nothing past it reaches the rows before. *)
let affine_reverse ~ends ~a ~b =
  let s = Nx.Ptree.(pair tensor (pair tensor tensor)) in
  let flip x = Nx.flip ~axes:[ 0 ] x in
  let combine (s1, (a1, b1)) (s2, (a2, b2)) =
    ( Nx.logical_or s1 s2,
      (Nx.where s2 a2 (Nx.mul a2 a1), Nx.where s2 b2 (Nx.add b2 (Nx.mul a2 b1)))
    )
  in
  let _, (_, g) = Nx.associative_scan s combine (flip ends, (flip a, flip b)) in
  flip g

(* At a cut we still bootstrap. At zero discount mask both factors before
   multiplying. Masking the product alone lets a non-finite next value reach the
   discount gradient through a zero cotangent. *)
let discounting ~gamma ~discount ~last =
  let terminal = Nx.equal_s discount 0. in
  let cut = Nx.logical_or last (final_row last) in
  let ends = Nx.logical_or cut terminal in
  let zero = Nx.zeros_like discount in
  let active x = Nx.where terminal zero x in
  let gamma_t = active (Nx.mul_s discount gamma) in
  let ahead x = Nx.mul gamma_t (active x) in
  (gamma_t, cut, ends, ahead)

let lambda ~gamma ~lambda ~reward ~discount ~last ~next_value =
  check_shapes "Fehu.Return.lambda"
    [
      ("reward", Nx.shape reward);
      ("discount", Nx.shape discount);
      ("last", Nx.shape last);
      ("next_value", Nx.shape next_value);
    ];
  if gamma = 0. then Nx.copy reward
  else
    let gamma_t, cut, ends, ahead = discounting ~gamma ~discount ~last in
    (* At λ = 0 every row stands alone. At λ = 1 only cuts bootstrap. *)
    let ends = if lambda = 0. then Nx.ones_like ends else ends in
    let carried =
      if lambda = 1. then Nx.zeros_like next_value
      else Nx.mul_s next_value (1. -. lambda)
    in
    let boot = Nx.where cut next_value carried in
    let b = Nx.add reward (ahead boot) in
    let a = Nx.where ends (Nx.zeros_like gamma_t) (Nx.mul_s gamma_t lambda) in
    affine_reverse ~ends ~a ~b

let vtrace ?(rho_max = 1.) ?(c_max = 1.) ~gamma ~reward ~discount ~last ~value
    ~next_value log_ratio =
  check_shapes "Fehu.Return.vtrace"
    [
      ("reward", Nx.shape reward);
      ("discount", Nx.shape discount);
      ("last", Nx.shape last);
      ("log_ratio", Nx.shape log_ratio);
      ("value", Nx.shape value);
      ("next_value", Nx.shape next_value);
    ];
  let ratio = Nx.exp log_ratio in
  let rho = Nx.minimum_s ratio rho_max in
  let error estimate = Nx.mul rho (Nx.sub estimate value) in
  if gamma = 0. then
    let advantages = error reward in
    (~targets:(Nx.add value advantages), ~advantages)
  else
    let gamma_t, cut, ends, ahead = discounting ~gamma ~discount ~last in
    let td x = error (Nx.add reward (ahead x)) in
    let c = Nx.minimum_s ratio c_max in
    let a = Nx.where ends (Nx.zeros_like gamma_t) (Nx.mul gamma_t c) in
    let targets = Nx.add value (affine_reverse ~ends ~a ~b:(td next_value)) in
    (* The final row is a cut, so the wrapped target is never used. *)
    let u = Nx.where cut next_value (Nx.roll ~axis:0 (-1) targets) in
    (~targets, ~advantages:(td u))
