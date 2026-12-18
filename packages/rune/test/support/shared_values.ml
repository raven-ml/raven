(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type form =
  | Twice
  | Signed
  | Square
  | Relu
  | Iterated
  | Positions
  | Position_rows

type t = { form : form; n : int; siblings : int; seed : int }

let forms = [ Twice; Signed; Square; Relu; Iterated; Positions; Position_rows ]
let sizes = [ 2; 3; 63; 64; 65; 360; 361; 4096 ]
let sibling_sizes = [ 100; 4096 ]
let rows = 4

let form_name = function
  | Twice -> "v + Σy and 2v"
  | Signed -> "v + Σy and a switch on v > 0"
  | Square -> "0.5 v² and its gradient"
  | Relu -> "maximum v 0 and its gradient"
  | Iterated -> "v + Σy and 2v in an iterate"
  | Positions -> "v of positions, v + Σy and 2v"
  | Position_rows -> "v of positions per row, v + Σy and 2v"

let pp ppf c =
  Format.fprintf ppf "%s, %d terms beside %d, seed %d" (form_name c.form) c.n
    c.siblings c.seed

let gen =
  Gen.(
    map
      (fun (form, n, siblings, seed) -> { form; n; siblings; seed })
      (quad (of_list forms) (of_list sizes) (of_list sibling_sizes)
         (int_range 0 1_000_000)))
  |> Gen.with_pp pp

let examples =
  List.concat_map
    (fun form ->
      [
        { form; n = 4096; siblings = 100; seed = 1 };
        { form; n = 64; siblings = 4096; seed = 2 };
      ])
    forms

(* [n] terms of magnitudes 1 to 2^60 whose exact sum is 0: pairs of opposite
   signs, and a 0 where [n] is odd, shuffled. *)
let terms ~seed n =
  let st = Random.State.make [| seed |] in
  let one () =
    let v = ldexp (1. +. Random.State.float st 1.) (Random.State.int st 61) in
    if Random.State.bool st then v else -.v
  in
  let half = Array.init (n / 2) (fun _ -> one ()) in
  let a =
    Array.concat [ half; Array.map Float.neg half; Array.make (n mod 2) 0. ]
  in
  for i = n - 1 downto 1 do
    let j = Random.State.int st (i + 1) in
    let t = a.(i) in
    a.(i) <- a.(j);
    a.(j) <- t
  done;
  a

(* Terms of many magnitudes and both signs computed from the positions of
   [shape] alone: [s q^4 + q / 1000], [q = 0.3711 i] and [s] alternating in sign
   along [i]. *)
let positions at shape =
  let total = Array.fold_left ( * ) 1 shape in
  let c x = Nx.scalar_at at Nx.float64 x in
  let i =
    Nx.cast Nx.float64 (Nx.reshape shape (Nx.arange_at at Nx.int32 0 total 1))
  in
  let q = Nx.mul i (c 0.3711) in
  let q2 = Nx.mul q q in
  let s = Nx.sub (c 1.) (Nx.mul (c 2.) (Nx.mod_ i (c 2.))) in
  Nx.add (Nx.mul s (Nx.mul q2 q2)) (Nx.mul q (c 1e-3))

(* Each form's function of the terms [x] and the zeros [y], as two results. *)
let functions (type d) (at : d Nx.Placement.t) =
  let c x = Nx.scalar_at at Nx.float64 x in
  let sibling v y = Nx.add v (Nx.sum y) in
  let twice v y = (sibling v y, Nx.mul v (c 2.)) in
  let gradient g x y =
    let a, dx = Rune.value_and_grad' g x in
    (sibling a y, Nx.get [ 0 ] dx)
  in
  function
  | Twice -> fun x y -> twice (Nx.sum x) y
  | Signed ->
      fun x y ->
        let v = Nx.sum x in
        let i = Nx.cast Nx.int32 (Nx.greater v (c 0.)) in
        ( sibling v y,
          Rune.switch Nx.Ptree.tensor i
            [ (fun () -> c (-1.)); (fun () -> c 1.) ] )
  | Square ->
      gradient (fun x ->
          let v = Nx.sum x in
          Nx.mul (Nx.mul v v) (c 0.5))
  | Relu -> gradient (fun x -> Nx.maximum (Nx.sum x) (c 0.))
  | Iterated ->
      fun x y ->
        let _, results =
          Rune.iterate
            Nx.Ptree.(pair tensor (pair tensor tensor))
            ~max:2
            ~until:(fun (k, _) -> Nx.greater k (c 1.5))
            (fun (k, _) -> (Nx.add k (c 1.), twice (Nx.sum x) y))
            (c 0., (c 0., c 0.))
        in
        results
  | Positions ->
      fun x y ->
        let n = (Nx.shape x).(0) in
        let a, b = twice (Nx.sum (positions at [| n |])) y in
        (Nx.add a (Nx.mul (Nx.get [ 0 ] x) (c 0.)), b)
  | Position_rows ->
      fun x y ->
        let n = (Nx.shape x).(0) in
        let a, b = twice (Nx.sum ~axes:[ 1 ] (positions at [| rows; n |])) y in
        (Nx.add a (Nx.mul (Nx.get [ 0 ] x) (c 0.)), b)

let items t =
  let t = Nx.place Nx.Host.on t in
  match Nx.shape t with
  | [||] -> [ Nx.item [] t ]
  | s -> List.init s.(0) (fun i -> Nx.item [ i ] t)

(* The relation of [c]'s results [a] and [b], bit for bit but for a zero's sign:
   [v + Σy] is [+0.] where [v] is [-0.]. *)
let holds c a b =
  let unsigned x = x +. 0. in
  let same ~msg l l' =
    equal ~msg (list float_exact) (List.map unsigned l) (List.map unsigned l')
  in
  let a = items a and b = items b in
  let msg = Format.asprintf "%a" pp c in
  match c.form with
  | Twice | Iterated | Positions | Position_rows ->
      same ~msg (List.map (fun a -> 2. *. a) a) b
  | Signed -> same ~msg (List.map (fun a -> if a > 0. then 1. else -1.) a) b
  | Square -> same ~msg (List.map (fun g -> g *. g *. 0.5) b) a
  | Relu ->
      let values =
        Format.asprintf "%s: value %h, gradient %h" msg (List.hd a) (List.hd b)
      in
      equal ~msg:values (list bool)
        (List.map (fun a -> a > 0.) a)
        (List.map (fun g -> g = 1.) b)

let law (module S : Nx.Devices) =
  let s = Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor tensor)) in
  let compiled =
    List.map (fun form -> (form, Compiled.jit s (functions S.on form))) forms
  in
  fun c ->
    Compiled.set S.v;
    List.iter (fun f -> cover (form_name f) (c.form = f)) forms;
    cover "at most 3 terms" (c.n <= 3);
    cover "63 to 65 terms" (c.n >= 63 && c.n <= 65);
    cover "360 or 361 terms" (c.n = 360 || c.n = 361);
    cover "4096 terms" (c.n = 4096);
    cover "beside 4096 terms" (c.siblings = 4096);
    let x =
      Nx.place S.on (Nx.create Nx.float64 [| c.n |] (terms ~seed:c.seed c.n))
    in
    let y = Nx.place S.on (Nx.zeros Nx.float64 [| c.siblings |]) in
    let a, b = (List.assoc c.form compiled) x y in
    holds c a b
