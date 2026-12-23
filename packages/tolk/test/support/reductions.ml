(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk
module O = Ops.O

let f32 = Dtype.Float32
let buffer slot n = Shape.param ~shape:[ Int n ] slot f32
let read slot n i = Ops.index (buffer slot n) [ i ]

(* A kernel's value: a load from a buffer that reads every loop open there but
   those listed, the sum of two, or a reduction that closes loops. The loops are
   those of one pool, named by their places in it, so that two reductions may
   close the same, one beside the other or, of the loops that a thread runs,
   inside it. *)
type value =
  | Load of int * int list
  | Both of value * value
  | Reduce of Op.t * int list * value

type kind = Trips | Threads | Lanes

(* The pool: three loops that a thread runs, a workgroup's threads, and
   lanes. *)
let kinds = [ Trips; Trips; Trips; Threads; Lanes ]
let kind l = List.nth kinds l

type t = {
  sizes : int list; (* of the pool's loops *)
  outputs : int; (* the lanes the kernel stores, each a value of its own *)
  value : value;
  seed : int; (* of what is loaded *)
}

let rec pp_value ppf = function
  | Load (b, []) -> Format.fprintf ppf "x%d" b
  | Load (b, but) ->
      let but = String.concat " " (List.map string_of_int but) in
      Format.fprintf ppf "(x%d but %s)" b but
  | Both (a, b) -> Format.fprintf ppf "(%a + %a)" pp_value a pp_value b
  | Reduce (op, loops, v) ->
      let loops = String.concat " " (List.map string_of_int loops) in
      Format.fprintf ppf "%s[%s](%a)" (Op.name op) loops pp_value v

let pp_drawn ppf d =
  let sizes = String.concat " " (List.map string_of_int d.sizes) in
  Format.fprintf ppf "loops of %s, %d outputs, seed %d: %a" sizes d.outputs
    d.seed pp_value d.value

let ops = Gen.of_list [ Op.Add; Op.Mul; Op.Max ]

(* A load in the loops [opened]. *)
let loads opened =
  let open Gen in
  let+ b = int_range 1 3
  and+ but = frequency [ (3, constant []); (1, subsequence opened) ] in
  Load (b, but)

let all = [ 0; 1; 2; 3; 4 ]

let rec values depth opened =
  let closed l = kind l = Trips || not (List.mem l opened) in
  let closed = List.filter closed all in
  if depth = 0 then loads opened
  else
    let both =
      Gen.map
        (fun (a, b) -> Both (a, b))
        (Gen.pair (values (depth - 1) opened) (values (depth - 1) opened))
    in
    Gen.frequency
      [ (2, loads opened); (1, both); (4, reductions depth opened closed) ]

and reductions depth opened closed =
  let open Gen in
  let* loops = such_that (( <> ) []) (subsequence closed) in
  let* loops = permutation loops in
  let* op = ops in
  let+ v = values (depth - 1) (loops @ opened) in
  Reduce (op, loops, v)

(* Two reductions of loop 1, one of which closes loop 2 too, in loop 0. *)
let sharing =
  Gen.map
    (fun (op, a, b) ->
      Reduce (op, [ 0 ], Both (Reduce (op, [ 1 ], a), Reduce (op, [ 1; 2 ], b))))
    (Gen.triple ops (loads [ 0; 1 ]) (loads [ 0; 1; 2 ]))

(* A reduction of loops 1 and 2, of two that each close one of them again and
   read the other. *)
let crossed =
  Gen.map
    (fun (op, a, b) ->
      let inner = Both (Reduce (op, [ 1 ], a), Reduce (op, [ 2 ], b)) in
      Reduce (op, [ 1; 2 ], Both (Load (3, []), inner)))
    (Gen.triple ops (loads [ 1; 2 ]) (loads [ 1; 2 ]))

(* A workgroup's reduction in loop 0, of a load that reads both. *)
let around_threads =
  Gen.map
    (fun (op, x) -> Reduce (op, [ 0 ], Reduce (op, [ 3 ], x)))
    (Gen.pair ops (loads []))

(* A sum of the products of a loop's trips, or of lanes. *)
let of_products =
  Gen.map
    (fun (l, x) -> Reduce (Op.Add, [ 0 ], Reduce (Op.Mul, [ l ], x)))
    (Gen.pair (Gen.of_list [ 1; 4 ]) (loads [ 0 ]))

(* A sum over loop 0. *)
let long_sums = Gen.map (fun x -> Reduce (Op.Add, [ 0 ], x)) (values 1 [ 0 ])

let rec exists f v =
  f v
  ||
  match v with
  | Load _ -> false
  | Both (a, b) -> exists f a || exists f b
  | Reduce (_, _, v) -> exists f v

let drawn =
  let open Gen in
  let first = of_list [ 1; 2; 3; 4; 8; 37; 40 ] and small = int_range 1 3 in
  (* Loop 0's size and the value: a sum of 300 trips is added in blocks
     ({!Chains.chain}). *)
  let first_and_value =
    frequency
      [
        (6, pair first (reductions 3 [] all));
        (1, pair first sharing);
        (1, pair first crossed);
        (1, pair first around_threads);
        (1, pair first of_products);
        (1, pair (constant 300) long_sums);
      ]
  in
  with_pp pp_drawn
    (let+ first, value = first_and_value
     and+ second = small
     and+ third = small
     and+ threads = of_list [ 2; 4 ]
     and+ lanes = of_list [ 2; 4 ]
     and+ outputs = of_list [ 1; 4 ]
     and+ seed = int_range 0 1000 in
     { sizes = [ first; second; third; threads; lanes ]; outputs; value; seed })

let around_a_group ~trips ~threads =
  let of_value value =
    { sizes = [ trips; 1; 1; threads; 1 ]; outputs = 1; value; seed = 0 }
  in
  Gen.with_pp pp_drawn (Gen.map of_value around_threads)

let size d l = List.nth d.sizes l

(* The place that a load reads among the elements of its buffer, of the trips
   [at] of the loops open there and the output's lane. *)
let elements d = List.fold_left ( * ) d.outputs d.sizes

let kernel d =
  let range l =
    let n = size d l in
    match kind l with
    | Trips -> Ops.range ~axis_type:Weak (Int n) [ l ]
    | Threads -> Ops.range ~axis_type:Local (Int n) [ l ]
    | Lanes -> Ops.range ~axis_type:Upcast (Int n) [ l ]
  in
  let ranges = List.map range all in
  let output = Ops.range ~axis_type:Upcast (Int d.outputs) [ 5 ] in
  let rec build opened = function
    | Load (b, but) ->
        let place at l =
          if List.mem l opened && not (List.mem l but) then
            O.((at * Ops.int (size d l)) + List.nth ranges l)
          else at
        in
        read b (elements d) (List.fold_left place output all)
    | Both (a, b) -> Ops.add (build opened a) (build opened b)
    | Reduce (op, loops, v) ->
        let v = build (loops @ opened) v in
        Ops.reduce v op (List.map (List.nth ranges) loops)
  in
  let out = Ops.index (buffer 0 d.outputs) [ output ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"test" ~opts_to_apply:[] ())
    [ Ops.end_ (Ops.store out (build [] d.value)) [ output ] ]

(* [n] values of both signs near 1, whose sums and products round at every step,
   and a few of zeros, infinities and NaN, again after 1009. *)
let drawn_values seed n : Dtype.value array =
  let state = Random.State.make [| seed |] in
  let special = [| -0.; 0.; Float.nan; Float.infinity; Float.neg_infinity |] in
  let draw _ =
    if Random.State.int state 256 = 0 then
      `Float special.(Random.State.int state (Array.length special))
    else
      let x = 1. +. Random.State.float state 0.25 in
      let x = if Random.State.bool state then x else -.x in
      `Float (Int32.float_of_bits (Int32.bits_of_float x))
  in
  let values = Array.init 1009 draw in
  Array.init n (fun i -> values.(i mod 1009))

let closes l v =
  exists (function Reduce (_, ls, _) -> List.mem l ls | _ -> false) v

(* Whether a reduction in [v], in the loops [opened], closes one of them. *)
let rec reopens opened = function
  | Load _ -> false
  | Both (a, b) -> reopens opened a || reopens opened b
  | Reduce (_, loops, v) ->
      List.exists (fun l -> List.mem l opened) loops
      || reopens (loops @ opened) v

let inputs d =
  List.map (fun b -> (b, drawn_values (d.seed + b) (elements d))) [ 1; 2; 3 ]

let stored ren d =
  let lines = Ops.src (Ops.nth (Codegen.linearize (kernel d) ren) 1) in
  let inputs = inputs d in
  let threads = if closes 3 d.value then size d 3 else 1 in
  let element (s : Toy.store) = (s.element, (s.value :> Dtype.const)) in
  Toy.run ~threads ~inputs lines
  |> List.map element
  |> List.sort_uniq Stdlib.compare

(* Shapes *)

(* The terms that a thread adds in a sum. *)
let terms d = function
  | Reduce (Op.Add, loops, _) ->
      let its = List.filter (fun l -> kind l <> Threads) loops in
      List.fold_left (fun n l -> n * size d l) 1 its
  | _ -> 0

let in_blocks d = exists (fun v -> terms d v > Chains.chain) d.value

(* Whether a sum's terms are products of lanes. A reduction over loops of one
   trip is what it reduces. *)
let fuses d =
  let rec is_product = function
    | Reduce (_, loops, v) when List.for_all (fun l -> size d l = 1) loops ->
        is_product v
    | Reduce (Op.Mul, loops, _) ->
        List.for_all (fun l -> kind l = Lanes || size d l = 1) loops
    | _ -> false
  in
  exists (function Reduce (Op.Add, _, v) -> is_product v | _ -> false) d.value

(* Whether [v] reads the loop [l] that is open around it. *)
let rec reads l = function
  | Load (_, but) -> not (List.mem l but)
  | Both (a, b) -> reads l a || reads l b
  | Reduce (_, loops, v) -> (not (List.mem l loops)) && reads l v

let repeats d =
  let is_one = function
    | Reduce (_, loops, v) ->
        List.exists (fun l -> size d l > 1 && not (reads l v)) loops
    | _ -> false
  in
  exists is_one d.value

let in_order d = not (in_blocks d || fuses d || repeats d)

let adds_a_product d =
  let is_one = function
    | Reduce (Op.Add, _, Reduce (Op.Mul, _, _)) -> true
    | _ -> false
  in
  exists is_one d.value

let cover_shapes d =
  let shares = function
    | Both (Reduce (_, [ l ], _), Reduce (_, (_ :: _ :: _ as ls), _)) ->
        List.mem l ls
    | _ -> false
  in
  let crosses = function
    | Reduce (_, loops, Both (_, Both (Reduce (_, l, _), Reduce (_, l', _)))) ->
        let closes_again l = List.exists (fun l -> List.mem l loops) l in
        l <> l' && closes_again l && closes_again l'
    | _ -> false
  in
  let around_a_group = function
    | Reduce (_, loops, v) ->
        List.exists (fun l -> kind l = Trips) loops && closes 3 v
    | _ -> false
  in
  cover "two reductions share a loop" (exists shares d.value);
  cover "a loop inside itself" (reopens [] d.value);
  cover "two loops, each inside the other" (exists crosses d.value);
  cover "a loop around a workgroup's" (exists around_a_group d.value);
  cover "a reduction of lanes" (closes 4 d.value);
  cover "a load that leaves a loop unread"
    (exists (function Load (_, _ :: _) -> true | _ -> false) d.value);
  cover "several outputs" (d.outputs > 1)

(* In turn *)

(* The output [lane] of [d]. *)
let output d inputs lane =
  let apply op a b = Ops.exec_alu op f32 [ a; b ] in
  let rec eval at = function
    | Load (b, but) ->
        let place n l =
          match List.assoc_opt l at with
          | Some trip when not (List.mem l but) -> (n * size d l) + trip
          | _ -> n
        in
        ((List.assoc b inputs).(List.fold_left place lane all)
          : Dtype.value
          :> Dtype.const)
    | Both (a, b) -> apply Op.Add (eval at a) (eval at b)
    | Reduce (op, loops, v) -> (
        (* A loop of one trip is none. *)
        let runs k l = kind l = k && size d l > 1 in
        let of_kind k = List.sort Int.compare (List.filter (runs k) loops) in
        let into start values = List.fold_left (apply op) start values in
        let from_identity values = into (Ops.identity_element op f32) values in
        let rec nest at f = function
          | [] -> [ f at ]
          | l :: rest ->
              List.concat_map
                (fun trip -> nest ((l, trip) :: at) f rest)
                (List.init (size d l) Fun.id)
        in
        let trip at =
          match nest at (fun at -> eval at v) (of_kind Lanes) with
          | first :: lanes -> into first lanes
          | [] -> assert false
        in
        let share at =
          match of_kind Trips with
          | [] -> trip at
          | trips -> from_identity (nest at trip trips)
        in
        match of_kind Threads with
        | [] -> share at
        | threads -> from_identity (nest at share threads))
  in
  eval [] d.value

let in_turn d =
  let inputs = inputs d in
  List.init d.outputs (fun lane -> (lane, output d inputs lane))
