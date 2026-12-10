(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Witness
module T = Nx.Ptree

type map = Raw | Halve | Negate | Shift | Chain | Square
type extra = Nothing | Raw_too | Other_input | Returned | Summed | Gradient

type t = {
  rows : int;
  parts : (int * int * map) list;
  extra : extra;
  pattern : float array;
}

let maps = [ Raw; Halve; Negate; Shift; Chain; Square ]
let extras = [ Nothing; Raw_too; Other_input; Returned; Summed; Gradient ]

let map_name = function
  | Raw -> "raw"
  | Halve -> "x * 0.5"
  | Negate -> "-x"
  | Shift -> "x + 1"
  | Chain -> "-(x * 0.5) + 1"
  | Square -> "x * x"

let extra_name = function
  | Nothing -> "nothing else"
  | Raw_too -> "the first part raw too"
  | Other_input -> "the first map times an input"
  | Returned -> "the product returned"
  | Summed -> "the first map summed against an input"
  | Gradient -> "the gradient"

let pp ppf c =
  Format.fprintf ppf "%d rows, parts [%s], %s, pattern [%s]" c.rows
    (String.concat "; "
       (List.map
          (fun (lo, hi, m) -> Printf.sprintf "%d-%d %s" lo hi (map_name m))
          c.parts))
    (extra_name c.extra)
    (String.concat "; "
       (Array.to_list (Array.map (Printf.sprintf "%h") c.pattern)))

let apply m x =
  match m with
  | Raw -> x
  | Halve -> Nx.mul_s x 0.5
  | Negate -> Nx.neg x
  | Shift -> Nx.add_s x 1.
  | Chain -> Nx.add_s (Nx.neg (Nx.mul_s x 0.5)) 1.
  | Square -> Nx.mul x x

let terms = 3
let part d (lo, hi, m) = apply m (Nx.slice [ R (lo, hi) ] d)

(* The first [n] elements of [y]. *)
let first y n = Nx.slice [ R (0, n) ] y

let outputs c (w, x, y) =
  let d = Nx.matmul w x in
  let ps = List.map (part d) c.parts in
  match (c.extra, c.parts, ps) with
  | Raw_too, (lo, hi, _) :: _, _ -> ps @ [ Nx.slice [ R (lo, hi) ] d ]
  | Other_input, (lo, hi, _) :: _, p :: rest ->
      Nx.mul p (first y (hi - lo)) :: rest
  | Summed, (lo, hi, _) :: _, p :: rest ->
      Nx.reshape [| 1 |] (Nx.sum (Nx.mul p (first y (hi - lo)))) :: rest
  | Returned, _, _ -> ps @ [ d ]
  | _ -> ps

let loss c w x =
  let d = Nx.matmul w x in
  List.fold_left
    (fun acc p -> Nx.add acc (Nx.sum (part d p)))
    (Nx.zeros_like (Nx.sum d))
    c.parts

let operands c =
  let n = Array.length c.pattern in
  let at k shape =
    let size = Array.fold_left ( * ) 1 shape in
    Nx.create Nx.float32 shape
      (Array.init size (fun i -> c.pattern.((i + k) mod n)))
  in
  (at 0 [| c.rows; terms |], at 1 [| terms |], at 2 [| c.rows |])

(* Generators *)

let dyadic = [ -2.; -1.; -0.5; 0.5; 1.; 2.; 3.; 0.25 ]
let special = [ 0.; -0.; Float.infinity; Float.neg_infinity; Float.nan ]

let gen =
  let open Gen in
  (let* rows = int_range 1 9 in
   let* cuts = list ~size:(int_range 0 6) (int_range 0 rows) in
   (* Consecutive cuts bound a part, every other run a gap. *)
   let rec runs = function a :: b :: rest -> (a, b) :: runs rest | _ -> [] in
   let bounds = runs (List.sort compare cuts) in
   let+ ms = list ~size:(constant (List.length bounds)) (of_list maps)
   and+ extra = of_list extras
   and+ pattern =
     array ~size:(int_range 1 7)
       (frequency [ (3, of_list dyadic); (1, of_list special) ])
   in
   let parts = List.map2 (fun (lo, hi) m -> (lo, hi, m)) bounds ms in
   { rows; parts; extra; pattern })
  |> with_pp pp

let examples =
  let pattern = [| 1.; -0.; Float.nan; Float.infinity; 0.5; -2.; 3. |] in
  List.concat_map
    (fun extra ->
      [
        {
          rows = 8;
          parts = [ (0, 3, Halve); (3, 3, Negate); (4, 8, Chain) ];
          extra;
          pattern;
        };
        {
          rows = 8;
          parts = [ (0, 2, Shift); (2, 5, Raw); (6, 8, Square) ];
          extra;
          pattern;
        };
      ])
    extras

(* Laws *)

let law (module S : Nx.Devices) c =
  Compiled.set S.v;
  let holds p = Array.exists p c.pattern in
  let mapped = List.filter (fun (_, _, m) -> m <> Raw) c.parts in
  List.iter
    (fun m ->
      cover
        ("a part " ^ map_name m)
        (List.exists (fun (_, _, m') -> m = m') c.parts))
    maps;
  List.iter (fun e -> cover (extra_name e) (c.extra = e && mapped <> [])) extras;
  cover "a gradient that reads a part"
    (c.extra = Gradient
    && List.exists (fun (lo, hi, m) -> m = Square && lo < hi) c.parts);
  cover "an empty part" (List.exists (fun (lo, hi, _) -> lo = hi) c.parts);
  cover "two mapped parts" (List.compare_length_with mapped 2 >= 0);
  cover "a NaN" (holds Float.is_nan);
  cover "an infinity" (holds (fun v -> Float.abs v = Float.infinity));
  let w, x, y = operands c in
  let on v = Nx.place S.on v in
  match c.extra with
  | Gradient ->
      let g (w, x) = Rune.grad' (loss c w) x in
      let compiled =
        Compiled.jit T.(pair tensor tensor @-> returns tensor) g (on w, on x)
      in
      equal bits_t (bits (g (w, x))) (bits compiled)
  | _ ->
      let compiled =
        Compiled.jit
          T.(triple tensor tensor tensor @-> returns (list tensor))
          (outputs c)
          (on w, on x, on y)
      in
      equal (list bits_t)
        (List.map bits (outputs c (w, x, y)))
        (List.map bits compiled)

let divided (module S : Nx.Devices) =
  Compiled.set S.v;
  (* [d] is [w]'s first column: 1, 2, the least int32 and 4, then zeros. Each
     map, computed outside its rows, divides by zero or the least int32 by
     -1. *)
  let column = [| 1l; 2l; Int32.min_int; 4l; 0l; 0l; 0l; 0l |] in
  let w =
    Nx.create Nx.int32 [| 8; 2 |]
      (Array.init 16 (fun i -> if i mod 2 = 0 then column.(i / 2) else 0l))
  in
  let x = Nx.create Nx.int32 [| 2 |] [| 1l; 0l |] in
  let f (w, x) =
    let d = Nx.matmul w x in
    let top = Nx.rdiv_s 100l (Nx.slice [ R (0, 4) ] d) in
    [ top; Nx.div_s (Nx.slice [ R (4, 8) ] d) (-1l) ]
  in
  let compiled =
    Compiled.jit
      T.(pair tensor tensor @-> returns (list tensor))
      f
      (Nx.place S.on w, Nx.place S.on x)
  in
  equal (list codes_t) (List.map codes (f (w, x))) (List.map codes compiled)
