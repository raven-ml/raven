(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module A = Hvel.Algebra

let f64 = Nx.float64
let vec xs = Nx.create f64 [| List.length xs |] (Array.of_list xs)
let row basis xs = A.read basis (vec xs)
let floats x = Nx.to_array (Nx.cast f64 x)

(* Equal numbers, where [0.] is [-0.] and a NaN is equal to nothing. *)
let exactly = array (float Float.min_float)
let near eps = array (float eps)
let axes = A.[ [ E 1 ]; [ E 2 ]; [ E 3 ] ]
let plane = axes @ A.[ [ Infinity ] ]
let sphere = plane @ A.[ [ Origin ] ]

let line =
  A.
    [
      [ E 2; E 3 ];
      [ E 3; E 1 ];
      [ E 1; E 2 ];
      [ E 1; Infinity ];
      [ E 2; Infinity ];
      [ E 3; Infinity ];
    ]

(* The algebras the products are checked in, by their basis vectors. *)
let conformal = A.[ E 1; E 2; E 3; Infinity; Origin ]
let spacetime = A.[ E (-1); E 1; E 2; E 3 ]
let mixed = A.[ E 7; Infinity; E (-3); Origin ]

let algebras =
  [ ("conformal", conformal); ("spacetime", spacetime); ("mixed", mixed) ]

let same_matrix a b = equal exactly (floats a) (floats b)

(* [table gs f] is [f a b] over every pair of blades of [gs], as coefficients on
   the blades: the axes are [a], [b] and the result's. *)
let table gs f =
  let all = A.blades gs in
  let eye = Nx.eye f64 (List.length all) in
  let a = A.read all (Nx.unsqueeze ~axes:[ 1 ] eye) and b = A.read all eye in
  Dense.of_numbers gs all (A.write all (f a b))

let products =
  let cases name check =
    cases name ~id:fst algebras (fun (_, gs) -> check gs)
  in
  let matrices gs = Nx.stack (List.map (Dense.blade gs) (A.blades gs)) in
  [
    cases "the geometric product is the product of matrices" (fun gs ->
        let m = matrices gs in
        same_matrix
          (Nx.matmul (Nx.unsqueeze ~axes:[ 1 ] m) m)
          (table gs A.( * )));
    cases "so it is where the coefficients are floats" (fun gs ->
        let all = A.blades gs in
        let one = A.of_number (Nx.scalar f64 1.) in
        let product a b = A.(write all (one * (blade a * blade b))) in
        let rows =
          List.map (fun a -> Nx.stack (List.map (product a) all)) all
        in
        let m = matrices gs in
        same_matrix
          (Nx.matmul (Nx.unsqueeze ~axes:[ 1 ] m) m)
          (Dense.of_numbers gs all (Nx.stack rows)));
    cases "the outer product is the antisymmetric product" (fun gs ->
        let outer a b = Dense.(outer gs a (List.length b, blade gs b)) in
        let all = A.blades gs in
        let rows = List.map (fun a -> Nx.stack (List.map (outer a) all)) all in
        same_matrix (Nx.stack rows) (table gs A.wedge));
    cases "reverse reverses the vectors of a blade" (fun gs ->
        let reversed b = Dense.blade gs (List.rev b) in
        let all = A.blades gs in
        let a = A.reverse (A.read all (Nx.eye f64 (List.length all))) in
        same_matrix
          (Nx.stack (List.map reversed all))
          (Dense.of_numbers gs all (A.write all a)));
    cases "grade keeps the blades of that many vectors" (fun gs ->
        let all = A.blades gs in
        let a = A.read all (Nx.ones f64 [| List.length all |]) in
        for k = -1 to List.length gs + 1 do
          let kept b = if List.length b = k then 1. else 0. in
          equal exactly
            (Array.of_list (List.map kept all))
            (floats (A.write all (A.grade k a)))
        done);
  ]

(* Drawn elements *)

(* A blade as a list whose order gives its sign, some blades of an algebra so
   written, and an integer for each. *)
let pp_vector ppf = function
  | A.E i -> Format.fprintf ppf "E (%d)" i
  | A.Infinity -> Format.pp_print_string ppf "Infinity"
  | A.Origin -> Format.pp_print_string ppf "Origin"

let pp_list pp ppf l =
  let pp_sep ppf () = Format.pp_print_string ppf "; " in
  Format.fprintf ppf "[%a]" (Format.pp_print_list ~pp_sep pp) l

let pp_basis = pp_list (pp_list pp_vector)

let basis_of blades =
  let open Gen in
  let* chosen = subsequence blades in
  let* chosen = permutation chosen in
  let blade b rest =
    let+ b = permutation b and+ rest = rest in
    b :: rest
  in
  let+ basis = List.fold_right blade chosen (constant []) in
  if basis = [] then [ [] ] else basis

let element_of blades =
  let open Gen in
  with_pp
    (fun ppf (basis, xs) ->
      Format.fprintf ppf "%a on %a"
        (pp_list Format.pp_print_float)
        (Array.to_list xs) pp_basis basis)
    (let* basis = basis_of blades in
     let n = List.length basis in
     let+ xs = array ~size:(constant n) (int_range (-8) 8) in
     (basis, Array.map Float.of_int xs))

let all = A.blades conformal
let of_drawn (basis, xs) = A.read basis (Nx.create f64 [| Array.length xs |] xs)

(* An element is compared by its numbers on every blade. *)
let numbers a = floats (A.write all a)
let element = Testable.contramap numbers exactly
let any = element_of all
let of_grade k = element_of (List.filter (fun b -> List.length b = k) all)

let laws =
  [
    prop "the geometric product is associative" (Gen.triple any any any)
      (fun (a, b, c) ->
        Law.associative element A.( * ) (of_drawn a, of_drawn b, of_drawn c));
    prop "the outer product is associative" (Gen.triple any any any)
      (fun (a, b, c) ->
        Law.associative element A.wedge (of_drawn a, of_drawn b, of_drawn c));
    prop "products distribute over sums" (Gen.triple any any any)
      (fun (a, b, c) ->
        let abc = (of_drawn a, of_drawn b, of_drawn c) in
        Law.distributive element A.( * ) ~over:A.( + ) abc;
        Law.distributive element A.( * ) ~over:A.( - ) abc;
        Law.distributive element A.wedge ~over:A.( + ) abc);
    prop "a - b is a + (-b)" (Gen.pair any any) (fun (a, b) ->
        let a = of_drawn a and b = of_drawn b in
        equal element A.(a + -b) A.(a - b));
    prop "reverse (a * b) is reverse b * reverse a" (Gen.pair any any)
      (fun (a, b) ->
        let a = of_drawn a and b = of_drawn b in
        equal element A.(reverse b * reverse a) (A.reverse A.(a * b)));
    prop "a vector's square is its squared length" (element_of axes)
      (fun ((_, xs) as v) ->
        let v = of_drawn v in
        let length2 = Array.fold_left (fun s x -> s +. (x *. x)) 0. xs in
        let zero = A.(v - v) in
        equal element A.(zero + of_float length2) A.(v * v));
    prop "sandwich is m * x * reverse m on the grades of x" (Gen.pair any any)
      (fun (m, ((basis, _) as x)) ->
        let grades = List.sort_uniq Int.compare (List.map List.length basis) in
        cover "one grade" (List.length grades = 1);
        cover "several grades" (List.length grades > 1);
        let m = of_drawn m and x = of_drawn x in
        let whole = A.(m * x * reverse m) in
        let kept = List.map (fun k -> A.grade k whole) grades in
        equal element
          (List.fold_left A.( + ) (A.of_float 0.) kept)
          (A.sandwich m x));
    prop "a product of vectors keeps the grade of what it moves"
      Gen.(triple (of_grade 1) (of_grade 1) (bind (int_range 0 5) of_grade))
      (fun (p, q, x) ->
        let m = A.(of_drawn p * of_drawn q) and x = of_drawn x in
        equal element A.(m * x * reverse m) (A.sandwich m x);
        equal element
          (A.sandwich (of_drawn p) (A.sandwich (of_drawn q) x))
          (A.sandwich m x));
  ]

(* Tensors *)

(* A float of any kind, special ones included. *)
let any_numbers basis =
  Gen.array ~size:(Gen.constant (List.length basis)) Gen.any_float

let tensors =
  [
    prop "write basis inverts read basis exactly"
      Gen.(
        with_pp
          (fun ppf (b, xs) ->
            Format.fprintf ppf "%a on %a"
              (pp_list (fun ppf -> Format.fprintf ppf "%h"))
              (Array.to_list xs) pp_basis b)
          (let* basis = basis_of all in
           let+ xs = any_numbers basis in
           (basis, xs)))
      (fun (basis, xs) ->
        cover "a NaN" (Array.exists Float.is_nan xs);
        cover "a blade out of order"
          (List.exists (fun b -> not (List.mem b all)) basis);
        equal (array float_exact) xs
          (floats (A.write basis (of_drawn (basis, xs)))));
    test "exchanging two vectors changes the sign" (fun () ->
        let a = row [ [ A.E 1; A.E 2; A.Infinity ] ] [ 3. ] in
        equal exactly [| -3. |]
          (floats (A.write [ [ A.E 2; A.E 1; A.Infinity ] ] a));
        equal exactly [| 3. |]
          (floats (A.write [ [ A.E 2; A.Infinity; A.E 1 ] ] a)));
    test "a blade is an outer product" (fun () ->
        let one = A.of_number (Nx.scalar f64 1.) in
        let same msg a b = equal ~msg element A.(one * a) A.(one * b) in
        let null = A.(blade [ Infinity ] * blade [ Origin ]) in
        same "no vector" (A.of_float 1.) (A.blade []);
        same "both null vectors"
          A.(null + of_float 1.)
          (A.blade A.[ Infinity; Origin ]);
        same "and another"
          A.(blade [ E 1 ] * (null + of_float 1.))
          (A.blade A.[ E 1; Infinity; Origin ]);
        same "at right angles"
          A.(blade [ E 2 ] * blade [ E 1 ])
          (A.blade A.[ E 2; E 1 ]));
    test "write gives zero to a blade the element lacks" (fun () ->
        let a = row axes [ 1.; 2.; 3. ] in
        equal exactly [| 0.; 1.; 2.; 3.; 0. |]
          (floats (A.write ([ [] ] @ axes @ [ [ A.Origin ] ]) a)));
    test "blades lists by grade, then in the order given" (fun () ->
        let blade = Testable.structural ~pp:(pp_list pp_vector) in
        equal (list blade)
          A.
            [
              [];
              [ Origin ];
              [ E 2 ];
              [ E 1 ];
              [ Origin; E 2 ];
              [ Origin; E 1 ];
              [ E 2; E 1 ];
              [ Origin; E 2; E 1 ];
            ]
          (A.blades A.[ Origin; E 2; E 1 ]);
        equal (list blade) [ [] ] (A.blades []));
    test "to_number inverts of_number" (fun () ->
        let x = Nx.create f64 [| 2; 2 |] [| 1.; -0.; Float.nan; infinity |] in
        let y = A.to_number (A.of_number x) in
        equal (array int) [| 2; 2 |] (Nx.shape y);
        equal (array float_exact) (floats x) (floats y));
    test "a donated tensor is read whole" (fun () ->
        let x = vec [ 1.; 2.; 3. ] in
        equal exactly [| 1.; 2.; 3. |]
          (floats (A.write axes (A.read axes (Nx.donate x)))));
    test "one basis serves two dtypes" (fun () ->
        let twice x = A.(write axes (of_float 2. * read axes x)) in
        equal exactly [| 2.; 4.; 6. |] (floats (twice (vec [ 1.; 2.; 3. ])));
        equal exactly [| 2.; 4.; 6. |]
          (floats (twice (Nx.cast Nx.float16 (vec [ 1.; 2.; 3. ])))));
  ]

(* What vanishes *)

let vanishing =
  let nan_plane = row plane [ 0.; 0.; 1.; Float.nan ] in
  [
    test "a part that is zero by construction hides a NaN" (fun () ->
        equal exactly [| 0.; 0.; 1. |]
          (floats
             (A.write
                (List.map (fun v -> v @ [ A.Infinity ]) axes)
                A.(wedge nan_plane (blade [ Infinity ]))));
        let p = row plane [ 1.; 2.; 3.; 4. ] in
        equal exactly [| 1.; 2.; 3.; 4. |]
          (floats (A.write plane A.(p + (of_float 0. * nan_plane)))));
    test "floats that cancel leave no part" (fun () ->
        let one = A.of_number (Nx.scalar f64 1.) in
        let a = A.(blade [ E 1 ] + blade [ E 2 ] - blade [ E 1 ]) in
        equal exactly [| 1. |] (floats (A.write [ [ A.E 2 ] ] A.(one * a))));
    test "floats are computed in float64" (fun () ->
        let x = A.of_number (Nx.scalar Nx.float32 3.) in
        equal exactly [| 3. |]
          (floats A.(to_number (of_float 1e-60 * (of_float 1e60 * x)))));
    test "a float that rounding keeps from zero keeps its part" (fun () ->
        let c = cos (Float.pi /. 2.) in
        let a =
          A.(of_number (Nx.scalar f64 1.) + (of_float c * blade [ E 1 ]))
        in
        raises_match (Exn.invalid_arg ~sub:"e1") (fun () -> A.to_number a);
        equal (array float_exact) [| c |]
          (floats (A.write [ [ A.E 1 ] ] (A.grade 1 a))));
    test "tensors that cancel leave a part of zeros" (fun () ->
        let v = row axes [ 1.; 2.; 3. ] in
        raises_match (Exn.invalid_arg ~sub:"e1^e2, e1^e3, e2^e3") (fun () ->
            A.to_number A.(v * v));
        equal exactly [| 14. |] (floats (A.to_number (A.grade 0 A.(v * v)))));
    test "a dropped part keeps its batch and its dtype" (fun () ->
        let many = A.read plane (Nx.ones Nx.float32 [| 3; 4 |]) in
        let a = A.write axes (A.grade 2 many) in
        equal (array int) [| 3; 3 |] (Nx.shape a);
        equal exactly (Array.make 9 0.) (floats a);
        equal exactly (Array.make 3 0.)
          (floats (A.to_number A.(of_float 0. * many))));
  ]

(* Batches *)

let shape_of f s t =
  let x = A.read axes (Nx.ones f64 (Array.append s [| 3 |])) in
  let y = A.read axes (Nx.ones f64 (Array.append t [| 3 |])) in
  Nx.shape (f x y)

let operations =
  A.
    [
      ("( * )", ( * ));
      ("( + )", ( + ));
      ("( - )", ( - ));
      ("wedge", wedge);
      ("sandwich", sandwich);
    ]

let batches =
  [
    cases "batches broadcast"
      ~id:(fun (s, t, _) ->
        Format.asprintf "%a and %a" Nx.pp_shape s Nx.pp_shape t)
      [
        ([||], [||], [||]);
        ([| 0 |], [||], [| 0 |]);
        ([| 0 |], [| 1 |], [| 0 |]);
        ([| 4 |], [||], [| 4 |]);
        ([| 2; 1 |], [| 3 |], [| 2; 3 |]);
        ([| 2; 0; 1 |], [| 5 |], [| 2; 0; 5 |]);
      ]
      (fun (s, t, batch) ->
        let write f a b = A.write all (f a b) in
        List.iter
          (fun (msg, f) ->
            equal ~msg (array int)
              (Array.append batch [| 32 |])
              (shape_of (write f) s t))
          operations;
        equal ~msg:"to_number" (array int) batch
          (shape_of (fun a b -> A.to_number (A.grade 0 A.(a * b))) s t);
        equal ~msg:"exp" (array int) (Array.append s [| 32 |])
          (shape_of
             (fun a _ -> A.(write all (exp (wedge a (blade [ Infinity ])))))
             s t));
    prop "a batch is computed object by object" (Gen.pair any any)
      (fun ((a, xs), (b, ys)) ->
        let several xs =
          Nx.stack
            (List.map
               (fun c -> Nx.mul_s (vec (Array.to_list xs)) c)
               [ 1.; -2.; 3. ])
        in
        let f x y = A.(write all (sandwich (read a x) (read b y))) in
        let xs = several xs and ys = several ys in
        let each i = floats (f (Nx.get [ i ] xs) (Nx.get [ i ] ys)) in
        equal exactly (Array.concat (List.init 3 each)) (floats (f xs ys)));
    cases "batches that do not broadcast raise, naming the function" ~id:fst
      operations (fun (name, f) ->
        raises_match
          (Exn.invalid_arg
             ~sub:
               ("Hvel.Algebra." ^ name
              ^ ": batches [2] and [3] do not broadcast"))
          (fun () -> shape_of (fun a b -> A.write all (f a b)) [| 2 |] [| 3 |]));
  ]

(* Refusals *)

let refusals =
  let x3 = Nx.ones f64 [| 3 |] in
  let v = A.read axes x3 in
  let twist b = A.(read [ b ] (Nx.ones f64 [| 1 |])) in
  let refuse name sub f = (name, sub, fun () -> ignore (f ())) in
  [
    cases "a misuse raises and names itself"
      ~id:(fun (name, _, _) -> name)
      [
        refuse "read, a wrong last axis" "Algebra.read: a basis of 4 blades"
          (fun () -> A.read plane x3);
        refuse "read, no axis" "Algebra.read: a basis of 3 blades" (fun () ->
            A.read axes (Nx.scalar f64 1.));
        refuse "read, an empty basis" "Algebra.read: the basis is empty"
          (fun () -> A.read [] (Nx.ones f64 [| 0 |]));
        refuse "write, an empty basis" "Algebra.write: the basis is empty"
          (fun () -> A.write [] v);
        refuse "a blade twice"
          "Algebra.read: the basis holds one blade twice, as e1^e2 and e2^e1"
          (fun () ->
            A.read A.[ [ E 1; E 2 ]; [ E 2; E 1 ] ] (Nx.ones f64 [| 2 |]));
        refuse "blade, a vector twice"
          "Algebra.blade: e(-1)^e1^e(-1) holds e(-1) twice" (fun () ->
            A.blade A.[ E (-1); E 1; E (-1) ]);
        refuse "blades, a vector twice" "Algebra.blades: e1^e2^e1 holds e1"
          (fun () -> A.blades A.[ E 1; E 2; E 1 ]);
        refuse "read, a zero blade" "Algebra.read: e2^e2 holds e2 twice"
          (fun () -> A.read A.[ [ E 1 ]; [ E 2; E 2 ]; [ E 3 ] ] x3);
        refuse "blade, E 0" "Algebra.blade: e1^e0 holds E 0" (fun () ->
            A.blade A.[ E 1; E 0 ]);
        refuse "write, E 0" "Algebra.write: e0 holds E 0" (fun () ->
            A.write [ [ A.E 0 ] ] v);
        refuse "write, parts outside the basis"
          "Algebra.write: the basis lacks e2, e3" (fun () ->
            A.write [ [ A.E 1 ] ] v);
        refuse "write, floats alone" "Algebra.write: the element is made of"
          (fun () -> A.write axes (A.blade [ A.E 1 ]));
        refuse "to_number, another grade" "Algebra.to_number" (fun () ->
            A.to_number v);
        refuse "to_number, floats alone" "Algebra.to_number: the element is"
          (fun () -> A.to_number (A.of_float 2.));
        refuse "exp, a number" "Algebra.exp: an exponent has no part on 1"
          (fun () -> A.exp (twist []));
        refuse "exp, a vector" "Algebra.exp: an exponent has no part on e1"
          (fun () -> A.exp (twist [ A.E 1 ]));
        refuse "exp, the origin" "no part on e1^origin" (fun () ->
            A.exp (twist A.[ E 1; Origin ]));
        refuse "exp, the null pair" "no part on infinity^origin" (fun () ->
            A.exp (twist A.[ Infinity; Origin ]));
        refuse "exp, a negative square" "no part on e(-1)^e1" (fun () ->
            A.exp (twist A.[ E 1; E (-1) ]));
        refuse "exp, a negative square and infinity" "no part on e(-1)^infinity"
          (fun () -> A.exp (twist A.[ E (-1); Infinity ]));
        refuse "exp, two planes" "Algebra.exp: an exponent turns in one plane"
          (fun () -> A.exp A.(twist [ E 1; E 2 ] + twist [ E 3; E 4 ]));
        refuse "exp, a turn of floats alone"
          "Algebra.exp: the element is made of floats" (fun () ->
            A.exp (A.blade A.[ E 1; E 2 ]));
        refuse "exp, a shift of floats alone"
          "Algebra.exp: the element is made of floats" (fun () ->
            A.exp (A.blade A.[ E 1; Infinity ]));
      ]
      (fun (_, sub, f) -> raises_match (Exn.invalid_arg ~sub) f);
  ]

(* The exponential *)

(* The power series of [exp a], by the geometric product. *)
let series a =
  let rec go n term sum =
    if n > 60 then sum
    else
      let term = A.(of_float (1. /. Float.of_int n) * (term * a)) in
      go (n + 1) term A.(sum + term)
  in
  go 1 (A.of_float 1.) (A.of_float 1.)

(* An angular velocity of length [angle] along a drawn axis, then a velocity. *)
let twist_of angle ((x, y, z), (u, v, w)) =
  let c = angle /. Float.sqrt ((x *. x) +. (y *. y) +. (z *. z)) in
  [ c *. x; c *. y; c *. z; u; v; w ]

let velocities =
  let open Gen in
  let coordinate = float_range (-2.) 2. in
  let vector = triple coordinate coordinate coordinate in
  pair
    (such_that
       (fun (x, y, z) -> Float.abs x +. Float.abs y +. Float.abs z > 0.1)
       vector)
    vector

(* The motion after following a twist for one unit of time, and the exponent it
   is the exponential of. *)
let half v = A.(of_float (-0.5) * v)
let motion v = A.exp (half v)

(* Where the series ends, half an angle squared is 0.05. *)
let angles =
  [ 0.; 1e-9; 1e-4; 1e-2; 0.44; 0.447; 0.448; 0.45; 1.; Float.pi; 6.3; 9. ]

let point =
  Nx.stack [ vec [ 0.; 0.; 0. ]; vec [ 1.; 0.; 0. ]; vec [ 1.; 2.; 3. ] ]

(* The point [x] is [x + |x|² / 2 infinity + origin]. *)
let of_point x =
  let half = A.of_number (Nx.mul_s (Nx.vecdot x x) 0.5) in
  A.(read axes x + (half * blade [ Infinity ]) + blade [ Origin ])

let moved m x =
  Nx.slice [ Nx.A; Nx.R (0, 3) ] (A.write sphere (A.sandwich m (of_point x)))

let exponential =
  let floats_at x = floats (A.write all x) in
  [
    cases "exp is its power series" ~id:string_of_float angles (fun angle ->
        List.iter
          (fun axes ->
            let a = half (row line (twist_of angle axes)) in
            equal (near 1e-12) (floats_at (series a)) (floats_at (A.exp a)))
          [
            ((1., 0., 0.), (0., 0., 0.));
            ((0., 0., 1.), (1., 2., 3.));
            ((1., -2., 0.5), (0.3, 1., -2.));
          ]);
    prop "exp of a drawn exponent is its power series"
      Gen.(pair (one_of [ float_range 0. 0.4; float_range 0.4 10. ]) velocities)
      (fun (angle, v) ->
        cover ~share:0.3 "in the series' range" (angle < 0.4);
        let a = half (row line (twist_of angle v)) in
        equal (near 1e-10) (floats_at (series a)) (floats_at (A.exp a)));
    prop "exp a * exp a is exp (2 a)"
      Gen.(pair (one_of [ float_range 0. 0.2; float_range 0.2 5. ]) velocities)
      (fun (angle, v) ->
        cover ~share:0.3 "in the series' range" (angle < 0.2);
        let a = row line (twist_of angle v) in
        equal (near 1e-10)
          (floats_at (A.exp A.(of_float 2. * a)))
          (floats_at A.(exp a * exp a)));
    test "the quarter turn of the textbooks" (fun () ->
        let angle = A.of_number (Nx.scalar f64 (Float.pi /. 4.)) in
        let turn = A.(exp (-(angle * blade [ E 1; E 2 ]))) in
        let r = Float.sqrt 0.5 in
        equal (near 1e-15) [| r; -.r |]
          (floats (A.write [ []; A.[ E 1; E 2 ] ] turn));
        equal (near 1e-15) [| 0.; 1.; 0. |]
          (floats (moved turn (Nx.stack [ vec [ 1.; 0.; 0. ] ]))));
    test "exp in the plane, and of turns that share a vector" (fun () ->
        let one = A.of_number (Nx.scalar f64 1.) in
        let four = A.blades A.[ E 1; E 2; E 3; E 4; Infinity ] in
        List.iter
          (fun a ->
            let a = A.(one * a) in
            equal (near 1e-12)
              (floats (A.write four (series a)))
              (floats (A.write four (A.exp a))))
          A.
            [
              blade [ E 1; E 2 ] + blade [ E 2; Infinity ];
              blade [ E 1; E 2 ]
              + (of_float 0.5 * blade [ E 1; E 3 ])
              - blade [ E 1; E 4 ]
              + blade [ E 4; Infinity ];
            ]);
    test "floats among tensors are computed as tensors" (fun () ->
        let shift = row line [ 0.; 0.; 0.; 0.3; 1.; -2. ] in
        List.iter
          (fun angle ->
            let turn = A.(of_float angle * blade [ E 1; E 2 ]) in
            equal (near 1e-14)
              (floats_at (A.exp (row line [ 0.; 0.; angle; 0.3; 1.; -2. ])))
              (floats_at A.(exp (turn + shift))))
          angles);
    test "a turn is counterclockwise and a shift is along its velocity"
      (fun () ->
        let quarter = row [ A.[ E 1; E 2 ] ] [ Float.pi /. 2. ] in
        equal (near 1e-12)
          [| 0.; 0.; 0.; 0.; 1.; 0.; -2.; 1.; 3. |]
          (floats (moved (motion quarter) point));
        let shift = row line [ 0.; 0.; 0.; 4.; 5.; -6. ] in
        equal exactly
          [| 4.; 5.; -6.; 5.; 5.; -6.; 5.; 7.; -3. |]
          (floats (moved (motion shift) point)));
    test "a line is the twist that turns about it" (fun () ->
        (* Half a turn about the line through (1, 0, 0) along z, whose moment is
           (1, 0, 0) × (0, 0, 1) = (0, -1, 0). *)
        let axis = row line [ 0.; 0.; 1.; 0.; -1.; 0. ] in
        equal (near 1e-12)
          [| 2.; 0.; 0.; 1.; 0.; 0.; 1.; -2.; 3. |]
          (floats (moved (motion A.(of_float Float.pi * axis)) point)));
  ]

(* The mirror of the module's preamble, on lists of blades *)

let mirror p l =
  let p = A.read plane p and l = A.read line l in
  A.(write line (-sandwich p l))

(* The same images, computed on vectors: [x - 2 (n · x - k) n]. *)
let reflect (n, k) x =
  let along = Nx.sub_s (Nx.vecdot n x) k in
  Nx.sub x (Nx.mul (Nx.mul_s along 2.) n)

let directions =
  Gen.of_list
    [
      [ 1.; 0.; 0. ];
      [ 0.; 0.; -1. ];
      [ 0.6; 0.; -0.8 ];
      [ 2. /. 7.; -3. /. 7.; 6. /. 7. ];
    ]

let places =
  let coordinate = Gen.map Float.of_int (Gen.int_range (-5) 5) in
  Gen.(
    map (fun (x, y, z) -> [ x; y; z ]) (triple coordinate coordinate coordinate))

let plane_of (n, k) = A.read plane (Nx.concatenate ~axis:0 [ n; vec [ k ] ])

(* The line from [a] to [b]: its direction, then its moment. *)
let line_from a b =
  let d = Nx.sub b a in
  Nx.concatenate ~axis:0 [ d; Nx.cross a d ]

let mirrors =
  [
    prop "the opposite of sandwich is the image of each kind"
      Gen.(quad directions directions places places)
      (fun (n, m, a, b) ->
        let n = vec n and m = vec m and a = vec a and b = vec b in
        let k = 2.5 in
        let image basis x = A.(write basis (-sandwich (plane_of (n, k)) x)) in
        let a' = reflect (n, k) a and b' = reflect (n, k) b in
        equal ~msg:"a point" (near 1e-12)
          (floats (A.write sphere (of_point a')))
          (floats (image sphere (of_point a)));
        (* A minus sign less, and its inside would be out. *)
        let ball c = Hvel.Sphere.make ~center:c ~radius:(Nx.scalar f64 2.) in
        equal ~msg:"a sphere" (near 1e-12)
          (floats (ball a'))
          (floats (image sphere (A.of_sphere (ball a))));
        equal ~msg:"a line" (near 1e-12)
          (floats (line_from a' b'))
          (floats (image line (A.read line (line_from a b))));
        (* The plane through [a] across [m], whose image is through [a'] across
           the image of [m]. *)
        let through n x =
          Nx.concatenate ~axis:0 [ n; Nx.unsqueeze ~axes:[ 0 ] (Nx.vecdot n x) ]
        in
        equal ~msg:"a plane" (near 1e-12)
          (floats (through (reflect (n, 0.) m) a'))
          (floats (image plane (A.read plane (through m a)))));
    test "without the minus sign" (fun () ->
        let open Hvel in
        (* In the floor, the point (1, 0, 2) goes to (1, 0, -2). *)
        let floor = A.of_plane (vec [ 0.; 0.; 1.; 0. ]) in
        let p = (1., 0., 2.) and p' = (1., 0., -2.) in
        let up = (0., 0., 1.) and down = (0., 0., -1.) in
        let slanted = (1., 0., 1.) and slanted' = (1., 0., -1.) in
        let bare x = A.sandwich floor x in
        let opposite n = Space.(-1. *: n) in
        Space.same ~msg:"a line is reversed" 1e-15
          (Space.line p' (opposite slanted'))
          (A.to_line (bare (A.of_line (Space.line p slanted))));
        Space.same ~msg:"a plane's normal is" 1e-15
          (Space.plane p' (opposite slanted'))
          (A.to_plane (bare (A.of_plane (Space.plane p slanted))));
        let ball = A.to_sphere (bare (A.of_sphere (Space.sphere p 1.))) in
        Space.check ~msg:"a sphere's inside is its outside" 1e-15 [| 1. |]
          (Sphere.signed_distance ball (Space.of_v p'));
        Space.same ~msg:"a circle has the image of its normal" 1e-15
          (Space.circle p' down 1.)
          (A.to_circle (bare (A.of_circle (Space.circle p up 1.)))));
    test "to_line refuses the whole product" (fun () ->
        let p = A.of_plane (vec [ 0.; 0.; 1.; 2. ]) in
        let l = A.of_line (vec [ 1.; 0.; 0.; 0.; 0.; 0. ]) in
        raises_match (Exn.invalid_arg ~sub:"the basis lacks") (fun () ->
            ignore A.(to_line (-(p * l * p)))));
    cases "a mirrored line runs along the image of its direction"
      ~id:(fun (name, _, _, _) -> name)
      [
        (* The plane, the line's direction and moment, the image's. *)
        ( "across the plane z = 2, through (1, 0, 0)",
          [ 0.; 0.; 1.; 2. ],
          [ 0.; 0.; 1.; 0.; -1.; 0. ],
          [ 0.; 0.; -1.; 0.; 1.; 0. ] );
        ( "in the plane z = 0",
          [ 0.; 0.; 1.; 0. ],
          [ 1.; 0.; 0.; 0.; 0.; -5. ],
          [ 1.; 0.; 0.; 0.; 0.; -5. ] );
        (* The x axis goes to the line along x through (0, 0, 4). *)
        ( "beside the plane z = 2",
          [ 0.; 0.; 1.; 2. ],
          [ 1.; 0.; 0.; 0.; 0.; 0. ],
          [ 1.; 0.; 0.; 0.; 4.; 0. ] );
      ]
      (fun (_, p, l, image) ->
        equal exactly (Array.of_list image) (floats (mirror (vec p) (vec l))));
  ]

(* Planes *)

let planes =
  [
    test "two mirrors make a motion" (fun () ->
        (* Across z = 0, then across z = 1.5, is a shift by 3 along z. *)
        let first = row plane [ 0.; 0.; 1.; 0. ] in
        let second = row plane [ 0.; 0.; 1.; 1.5 ] in
        equal exactly
          [| 0.; 0.; 3.; 1.; 0.; 3.; 1.; 2.; 6. |]
          (floats (moved A.(second * first) point)));
    test "the outer product of two planes is the line in which they meet"
      (fun () ->
        (* x = 1 and y = 2 meet in the line through (1, 2, 0) along z. The
           second plane's normal has length 3, and the line's numbers have it
           too. *)
        let p = row plane [ 1.; 0.; 0.; 1. ] in
        let q = row plane [ 0.; 3.; 0.; 6. ] in
        equal exactly
          [| 0.; 0.; 3.; 6.; -3.; 0. |]
          (floats (A.write line (A.wedge p q))));
    test "the outer product of parallel planes is their distance" (fun () ->
        let p = row plane [ 0.; 0.; 1.; -1. ] in
        let q = row plane [ 0.; 0.; 1.; 2. ] in
        equal exactly
          [| 0.; 0.; 0.; 0.; 0.; 3. |]
          (floats (A.write line (A.wedge p q)));
        equal exactly
          [| 0.; 0.; 0.; 0.; 0.; -3. |]
          (floats (A.write line (A.wedge q p))));
    test "a point and a plane give the signed distance" (fun () ->
        let p = row plane [ 0.; 0.; 1.; 2. ] in
        equal exactly [| -2.; -2.; 1. |]
          (floats (A.to_number (A.grade 0 A.(of_point point * p)))));
  ]

(* Transformations *)

(* A formula through every operation: a twist moves a plane and a line, and a
   point is measured against the plane. *)
let formula x =
  let batch = List.init (Nx.ndim x - 1) (fun _ -> Nx.A) in
  let part a b basis = A.read basis (Nx.slice (batch @ [ Nx.R (a, b) ]) x) in
  let m = motion (part 0 6 line) in
  let p = A.sandwich m (part 6 10 plane) in
  let l = A.sandwich (A.reverse m) (part 10 16 line) in
  let q = part 16 19 axes in
  Nx.concatenate ~axis:(-1)
    [
      A.write line A.(l - wedge p q);
      A.write [ [] ] (A.grade 0 A.(p * q * of_float 3.));
    ]

let loss x = Nx.sum ~axes:[ -1 ] (Nx.sin (formula x))

let input angle =
  let twist = twist_of angle ((1., -2., 0.5), (0.3, 1., -2.)) in
  vec
    (twist @ [ 0.5; -0.3; 1.1; 0.7 ]
    @ [ 0.2; 0.9; -0.4; 1.; -1.; 0.6 ]
    @ [ 0.1; -0.8; 0.3 ])

(* Central differences along each number, computed as a batch. *)
let differences f x =
  let n = Nx.numel x and h = 1e-5 in
  let step = Nx.mul_s (Nx.eye f64 n) h in
  Nx.div_s (Nx.sub (f (Nx.add x step)) (f (Nx.sub x step))) (2. *. h)

let exp_loss x = Nx.sum (Nx.sin (A.write all (motion (A.read line x))))

let transformations =
  let at = cases ~id:string_of_float in
  [
    at "grad is the limit of differences" angles (fun angle ->
        let x = input angle in
        equal (near 1e-8)
          (floats (differences loss x))
          (floats (Rune.grad' loss x)));
    test "exp's second derivatives are right where its series ends" (fun () ->
        (* The exponential of [t e12 + e3^infinity], whose terms commute, is
           [(cos t + sin t e12) (1 + e3^infinity)]. Its series ends at a [t²] of
           0.05, where five terms would leave 9e-14 of the value and 1e-10 of
           the second derivative. *)
        let f t =
          A.(
            write
              [
                []; [ E 1; E 2 ]; [ E 3; Infinity ]; [ E 1; E 2; E 3; Infinity ];
              ]
              (exp
                 ((of_number t * blade [ E 1; E 2 ]) + blade [ E 3; Infinity ])))
        in
        let derivative f t = snd (Rune.jvp' f t (Nx.ones_like t)) in
        List.iter
          (fun t ->
            let c = cos t and s = sin t and x = Nx.scalar f64 t in
            let value = [| c; s; c; s |] in
            equal ~msg:"value" (near 1e-15) value (floats (f x));
            equal ~msg:"first" (near 1e-14) [| -.s; c; -.s; c |]
              (floats (derivative f x));
            equal ~msg:"second" (near 1e-13)
              (Array.map Float.neg value)
              (floats (derivative (derivative f) x)))
          [ 0.; 1e-9; 1e-3; 0.1; 0.2236; 0.2237; 0.3; 1.; 3. ]);
    at "forward mode is the limit of differences" angles (fun angle ->
        let x = input angle and v = Nx.sin (input 1.) in
        let along t = formula (Nx.add x (Nx.mul_s v t)) in
        let y, dy = Rune.jvp' formula x v in
        let h = 1e-5 in
        equal (near 1e-14) (floats (formula x)) (floats y);
        equal (near 1e-8)
          (floats (Nx.div_s (Nx.sub (along h) (along (-.h))) (2. *. h)))
          (floats dy));
    at "second derivatives, reverse over reverse and forward over reverse"
      angles (fun angle ->
        let x = input angle and v = Nx.sin (input 1.) in
        let grad = Rune.grad' loss in
        let along t = grad (Nx.add x (Nx.mul_s v t)) in
        let h = 1e-5 in
        let _, forward = Rune.jvp' grad x v in
        let reverse = Rune.grad' (fun x -> Nx.vecdot (grad x) v) x in
        equal ~msg:"differences" (near 1e-6)
          (floats (Nx.div_s (Nx.sub (along h) (along (-.h))) (2. *. h)))
          (floats forward);
        equal ~msg:"reverse" (near 1e-11) (floats forward) (floats reverse));
    at "vmap of grad is the grad of each" [ 0.; 1. ] (fun angle ->
        let xs = [ input angle; Nx.mul_s (input 1.) 0.5 ] in
        equal (near 1e-13)
          (floats (Nx.stack (List.map (Rune.grad' loss) xs)))
          (floats (Rune.vmap' (Rune.grad' loss) (Nx.stack xs))));
    test "vmap over one operand holds the other" (fun () ->
        let floor = vec [ 0.; 0.6; 0.8; 2. ] in
        let lines =
          Nx.stack
            [ vec [ 0.; 0.; 1.; 0.; -1.; 0. ]; vec [ 1.; 0.; 2.; 3.; 1.; 0. ] ]
        in
        equal (near 1e-15)
          (floats (mirror floor lines))
          (floats (Rune.vmap' (mirror floor) lines));
        let read = A.read plane floor in
        equal (near 1e-15)
          (floats (A.write line (A.sandwich read (A.read line lines))))
          (floats
             (Rune.vmap'
                (fun l -> A.write line (A.sandwich read (A.read line l)))
                lines)));
    at "vmap is the batch" [ 0.; 1. ] (fun angle ->
        let xs = Nx.stack [ input angle; Nx.mul_s (input 1.) 0.5 ] in
        equal (near 1e-14)
          (floats (formula xs))
          (floats (Rune.vmap' formula xs)));
    at "a compiled formula gives its numbers and derivatives" [ 0.; 1. ]
      (fun angle ->
        Compiled.here ();
        let xs = Nx.stack [ input angle; Nx.mul_s (input 1.) 0.5 ] in
        equal (near 1e-13) (floats (formula xs)) (floats (Rune.jit' formula xs));
        let grad = Rune.grad' (fun x -> Nx.sum (loss x)) in
        equal (near 1e-13) (floats (grad xs)) (floats (Rune.jit' grad xs)));
    test "an element is used in several formulas" (fun () ->
        Compiled.here ();
        let floor = row plane [ 0.; 0.; 1.; 2. ] in
        let height x = A.to_number (A.grade 0 A.(floor * of_point x)) in
        equal exactly [| -2.; -2.; 1. |] (floats (Rune.jit' height point));
        equal exactly [| -2.; -2.; 1. |] (floats (height point)));
    at "exp's float32 derivative is right to its rounding"
      [ 0.; 1e-4; 1e-2; 0.44; 0.45; 3. ] (fun angle ->
        let x = twist_of angle ((1., -2., 0.5), (0.3, 1., -2.)) in
        let x = Nx.cast Nx.float32 (vec x) in
        equal (near 1e-6)
          (floats (Rune.grad' exp_loss (Nx.cast f64 x)))
          (floats (Rune.grad' exp_loss x)));
    at "exp's derivative is finite at a great angle" [ 1e4; 1e9 ] (fun angle ->
        let x = vec (twist_of angle ((1., -2., 0.5), (0.3, 1., -2.))) in
        let g = floats (Rune.grad' exp_loss (Nx.cast Nx.float32 x)) in
        equal (list bool)
          (List.init 6 (fun _ -> true))
          (List.map Float.is_finite (Array.to_list g)));
  ]

(* Devices *)

(* Two devices whose work this process computes. *)
module Two =
  (val Nx.devices
         (List.map
            (fun name -> Result.get_ok (Rig.software name))
            [ "hvel-0"; "hvel-1" ]))

let lies at x =
  let text p = Format.asprintf "%a" Nx.Placement.pp p in
  equal string (text at) (text (Nx.placement x))

let devices =
  let second =
    Nx.Placement.device Two.v (List.nth (Nx.Devices.to_list Two.v) 1)
  in
  let xs = Nx.stack (List.map input [ 0.; 0.3; 1.; 3. ]) in
  [
    cases "a result lies where its operands do" ~id:fst
      [
        ("whole on two devices", Two.on);
        ("on one of two", second);
        ("a batch cut across two", Two.split ~axis:0);
      ]
      (fun (_, at) ->
        let y = formula (Nx.place at xs) in
        lies at y;
        equal (near 1e-15) (floats (formula xs)) (floats y);
        (* A formula that adds a float's part to the tensors'. *)
        let points = Nx.slice [ Nx.A; Nx.R (0, 3) ] xs in
        let y = A.write sphere (of_point (Nx.place at points)) in
        lies at y;
        equal (near 1e-15)
          (floats (A.write sphere (of_point points)))
          (floats y));
    cases "a result whose parts vanish lies on its operands' devices" ~id:fst
      [ ("whole on two devices", Two.on); ("on one of two", second) ]
      (fun (_, at) ->
        let x = Nx.place at (Nx.slice [ Nx.A; Nx.R (0, 3) ] xs) in
        let y = A.(write axes (of_float 0. * read axes x)) in
        lies at y;
        equal exactly (Array.make 12 0.) (floats y));
  ]

(* Printing *)

let printing =
  let print a = Format.asprintf "%a" A.pp a in
  [
    test "pp prints a sum" (fun () ->
        let v = row axes [ -1.; 0.1; 2. ] in
        let lines =
          A.
            [
              print v;
              print (of_float 1.5 - (v * blade [ Infinity ]));
              print (of_float 0.);
              print (-blade [ E 2; E (-1) ] - blade [ Infinity; Origin ]);
              print (read axes (Nx.ones f64 [| 2; 5; 3 |]) + of_float 1.);
            ]
        in
        expect (String.concat "\n" lines)
        @@ __POS_OF__
             {|
      -e1 + 0.1 e2 + 2 e3
      1.5 + e1^infinity - 0.1 e2^infinity - 2 e3^infinity
      0
      e(-1)^e2 - infinity^origin
      1 + [2; 5] e1 + [2; 5] e2 + [2; 5] e3
      |});
    test "pp prints a traced tensor as its shape" (fun () ->
        Compiled.here ();
        let printed = ref "" in
        let f x =
          printed := print (A.read [ [ A.E 1 ] ] x);
          x
        in
        ignore (Rune.jit' f (vec [ 1. ]));
        equal string "[] e1" !printed);
  ]

(* Kinds *)

let bases =
  [
    test "the bases are the blades of the kinds" (fun () ->
        let is name expected basis =
          equal ~msg:name bool true (basis = expected)
        in
        is "vector" axes A.vector_basis;
        is "line" line A.line_basis;
        is "plane" plane A.plane_basis;
        is "sphere" sphere A.sphere_basis;
        let pairs = List.filter (fun b -> List.length b = 2) in
        is "circle" (pairs (A.blades conformal)) A.circle_basis;
        let m = Hvel.Motion.exp (vec [ 0.3; -0.4; 0.7; 1.; 2.; -1. ]) in
        equal exactly (floats m)
          (floats (A.write A.motion_basis (A.of_motion m))));
  ]

let conversions =
  let open Hvel in
  let element ?msg eps a b =
    let numbers x = A.write (A.blades conformal) x in
    Space.same ?msg eps (numbers a) (numbers b)
  in
  let p = (1., -2., 3.) and n = (2., 1., -2.) in
  let one basis x = A.read basis (vec x) in
  [
    test "a point, a plane and a sphere are vectors" (fun () ->
        element 0.
          (one sphere [ 1.; -2.; 3.; 7.; 1. ])
          (A.of_point (Space.of_v p));
        element 0.
          (one plane (Space.plane_numbers p n))
          (A.of_plane (Space.plane p n));
        element 0.
          (one sphere (Space.sphere_numbers p 2.))
          (A.of_sphere (Space.sphere p 2.));
        element ~msg:"a plane among the spheres" 0.
          A.(-of_plane (Space.plane p n))
          (A.of_sphere (Sphere.of_plane (Space.plane p n))));
    test "a plane as a sphere, by to_sphere and by to_number" (fun () ->
        let p = Space.plane (0., 0., 1.) (0., 0., 1.) in
        let x = vec [ 5.; 6.; 3. ] in
        let distance a = Sphere.signed_distance (A.to_sphere a) x in
        Space.same 0. (Sphere.of_plane p) (A.to_sphere A.(-of_plane p));
        Space.check 0. [| 2. |] (distance A.(-of_plane p));
        Space.check 0. [| -2. |] (distance (A.of_plane p));
        Space.check 0. [| 2. |]
          A.(to_number (grade 0 (of_point x * of_plane p)));
        Space.check 0. [| -2. |]
          (Sphere.inner_product (Sphere.of_point x) (Sphere.of_plane p)));
    test "a line and a circle are products of two" (fun () ->
        element 0.
          (one line (Space.line_numbers p n))
          (A.of_line (Space.line p n));
        element 1e-14
          A.(wedge (of_plane (Space.plane p n)) (of_sphere (Space.sphere p 2.)))
          (A.of_circle (Space.circle p n 2.)));
    test "a motion is an exponential, and a product of mirrors" (fun () ->
        let v = vec [ 0.3; -1.; 0.5; 1.; 2.; 3. ] in
        element 1e-15
          A.(exp (of_float (-0.5) * of_line v))
          (A.of_motion (Motion.exp v));
        (* Across x = 0, then across the plane at 45 degrees: a quarter turn. *)
        let first = Space.plane (0., 0., 0.) (1., 0., 0.) in
        let second = Space.plane (0., 0., 0.) (1., 1., 0.) in
        Space.same 1e-15
          (Motion.of_quaternion_wxyz (vec [ 1.; 0.; 0.; 1. ]))
          A.(to_motion (of_plane second * of_plane first)));
    test "to_k writes what of_k reads, at the scale of its kind" (fun () ->
        let each msg of_k to_k ~sign x =
          Space.same ~msg 1e-13 x (to_k (of_k x));
          let scaled c = to_k A.(of_float c * of_k x) in
          Space.same ~msg:(msg ^ ", times 3") 1e-13 x (scaled 3.);
          Space.same ~msg:(msg ^ ", times -3") 1e-13 (Nx.mul_s x sign)
            (scaled (-3.))
        in
        let m = Space.motion { axis = n; angle = 1.; shift = p } in
        each "motion" A.of_motion A.to_motion ~sign:(-1.) m;
        each "line" A.of_line A.to_line ~sign:(-1.) (Space.line p n);
        each "plane" A.of_plane A.to_plane ~sign:(-1.) (Space.plane p n);
        each "circle" A.of_circle A.to_circle ~sign:(-1.) (Space.circle p n 2.);
        each "point" A.of_point A.to_point ~sign:1. (Space.of_v p);
        let s = Nx.mul_s (Space.sphere p 2.) 3. in
        Space.same ~msg:"sphere" 0. s (A.to_sphere (A.of_sphere s)));
    test "meetings are outer products" (fun () ->
        let q = Space.plane (0., 1., 0.) (0., 1., 1.) in
        let p = Space.plane p n in
        let ~line, .. = Plane.meet p q in
        Space.same 1e-14 line A.(to_line (wedge (of_plane p) (of_plane q)));
        let s = Space.sphere (0., 0., 0.) 2. in
        let t = Space.sphere (1., 1., 0.) 1.5 in
        let ~circle, .. = Sphere.meet s t in
        Space.same 1e-14 circle
          A.(to_circle (wedge (of_sphere s) (of_sphere t))));
    cases "a conversion that divides by zero has no finite number" ~id:fst
      [
        ("to_line", fun zero -> A.(to_line (zero * blade [ E 1; E 2 ])));
        ("to_plane", fun zero -> A.(to_plane (zero * blade [ E 1 ])));
        ("to_motion", fun zero -> A.(to_motion (zero * of_float 1.)));
        ("to_point", fun zero -> A.(to_point (zero * blade [ Origin ])));
        ("to_circle", fun zero -> A.(to_circle (zero * blade [ E 1; Origin ])));
      ]
      (fun (_, f) ->
        let zero = A.of_number (Nx.scalar f64 0.) in
        let finite = Array.exists Float.is_finite (floats (f zero)) in
        equal bool false finite);
    cases "a conversion raises in its own name"
      ~id:(fun (name, _, _) -> name)
      [
        ( "of_line",
          "Hvel.Algebra.of_line: a line has 6 numbers on its last axis, got [3]",
          fun () -> ignore (A.of_line (Space.of_v p)) );
        ( "of_point",
          "Hvel.Algebra.of_point: a point has 3 numbers on its last axis, got \
           [2; 4]",
          fun () -> ignore (A.of_point (Nx.ones f64 [| 2; 4 |])) );
        ( "to_line, a plane",
          "Hvel.Algebra.to_line: the basis lacks",
          fun () -> ignore (A.to_line (A.of_plane (Space.plane p n))) );
        ( "to_plane, a sphere",
          "Hvel.Algebra.to_plane: the basis lacks",
          fun () -> ignore (A.to_plane (A.of_sphere (Space.sphere p 1.))) );
        ( "to_motion, floats alone",
          "Hvel.Algebra.to_motion: the element is made of",
          fun () -> ignore (A.to_motion (A.of_float 1.)) );
      ]
      (fun (_, sub, f) -> raises_match (Exn.invalid_arg ~sub) f);
  ]

(* The products and maps that a program writes for itself. The parameters are
   small and the points near the origin, where these formulas keep their
   digits. *)

let i () = A.(blade [ E 1; E 2; E 3; Infinity; Origin ])
let inner a b = A.to_number (A.grade 0 A.(a * b))

let scaling s =
  let s = A.of_number s in
  A.(s + of_float 1. - ((s - of_float 1.) * blade [ Infinity; Origin ]))

(* Scaled by [d] from the point [o]. *)
let scaled_from o d x =
  let m = A.of_motion (Hvel.Motion.of_translation o) in
  A.(sandwich m (sandwich d (sandwich (reverse m) x)))

let transversion a = A.(of_float 1. - (read axes a * blade [ Origin ]))

(* The points of a pair, in the order it was made. *)
let pair_points a =
  let e = A.grade 1 A.(blade [ Infinity ] * a) in
  let h = A.of_number (Nx.sqrt (A.to_number (A.grade 0 A.(a * a)))) in
  A.(to_point (grade 1 ((a - h) * e)), to_point (grade 1 ((a + h) * e)))

(* [x / |x|²], [a] added, and inverted again. *)
let transverted a x =
  let open Space in
  let invert x = 1. /. dot x x *: x in
  invert (invert x +: a)

let x_axis = (1., 0., 0.)
let y_axis = (0., 1., 0.)

let recipes =
  let open Hvel in
  let near_origin =
    let x = Gen.float_range (-1.5) 1.5 in
    Gen.triple x x x
  in
  [
    prop "the dual of a dual's opposite is the element" any (fun a ->
        let a = of_drawn a in
        equal element a A.(a * -i () * i ());
        equal element A.(of_float (-1.) * a) A.(a * i () * i ()));
    test "the dual of three points is their circle" (fun () ->
        (* Counterclockwise on the circle of radius 2 around (0, 0, 1). *)
        let p = vec [ 2.; 0.; 1. ] and q = vec [ 0.; 2.; 1. ] in
        let r = vec [ -2.; 0.; 1. ] in
        let outer = A.(wedge (of_point p) (wedge (of_point q) (of_point r))) in
        Space.same 1e-14
          (Space.circle (0., 0., 1.) (0., 0., 1.) 2.)
          (A.to_circle A.(outer * -i ())));
    prop "the dual of three points is Circle.through"
      (Gen.triple Space.place Space.place Space.place) (fun (p, q, r) ->
        assume Space.(length (cross (q -: p) (r -: p)) > 0.5);
        let p = Space.of_v p and q = Space.of_v q and r = Space.of_v r in
        let outer = A.(wedge (of_point p) (wedge (of_point q) (of_point r))) in
        Space.same 1e-9 (Circle.through p q r) (A.to_circle A.(outer * -i ())));
    test "the inner product of a point and an object" (fun () ->
        let ring = A.of_circle (Space.circle (0., 0., 1.) (0., 0., 1.) 2.) in
        let sphere_of x = A.(to_sphere (grade 1 (of_point x * ring))) in
        Space.check 1e-15 (Array.make 5 0.) (sphere_of (vec [ 0.; 2.; 1. ]));
        (* At (0, 0, 2), the ball less 3/2 of the plane, since the point is 1
           over the plane and has (4 - 1) / 2 with the ball. *)
        Space.check 1e-15
          [| 0.; 0.; -0.5; -3.; 1. |]
          (sphere_of (vec [ 0.; 0.; 2. ])));
    test "the inner product of a plane and an object" (fun () ->
        (* The planes [z = 1] and [x = 0]. *)
        let level = A.of_plane (vec [ 0.; 0.; 1.; 1. ]) in
        let upright = A.of_plane (vec [ 1.; 0.; 0.; 0. ]) in
        let with_ p a = A.(write sphere (grade 1 (p * a))) in
        let zero = Array.make 5 0. in
        (* The line through (2, 0, 0) along z, which is x = 2 and y = 0. *)
        let line = A.of_line (Space.line (2., 0., 0.) (0., 0., 1.)) in
        Space.check 0. zero (with_ level line);
        (* It is parallel to [x = 0], with whose normal [x = 2] has 1. *)
        Space.check 0. [| 0.; 1.; 0.; 0.; 0. |] (with_ upright line);
        (* A circle whose axis lies in [x = 0], and one whose axis does not. *)
        let ring x = A.of_circle (Space.circle (x, 0., 1.) (0., 0., 1.) 2.) in
        Space.check 0. zero (with_ upright (ring 0.));
        (* -(x of the center) times the circle's plane. *)
        Space.check 0. [| 0.; 0.; -3.; -3.; 0. |] (with_ upright (ring 3.)));
    test "the outer product of a plane and what lies on it" (fun () ->
        let vectors = A.[ E 1; E 2; E 3; Infinity; Origin ] in
        let of_three =
          List.filter (fun b -> List.length b = 3) (A.blades vectors)
        in
        let level = A.of_plane (vec [ 0.; 0.; 1.; 1. ]) in
        let with_ a = A.(write of_three (wedge level a)) in
        let zero = Array.make 10 0. in
        let line z = A.of_line (Space.line (2., 0., z) (1., 0., 0.)) in
        let ring z = A.of_circle (Space.circle (3., 0., z) (0., 0., 1.) 2.) in
        Space.check 0. zero (with_ (line 1.));
        Space.check 0. zero (with_ (ring 1.));
        let most a = Nx.item [] (Nx.max (Nx.abs (with_ a))) in
        greater float_exact ~than:0.5 (most (line 2.));
        greater float_exact ~than:0.5 (most (ring 2.)));
    prop "it is a sphere through the point and the circle"
      (Gen.quad Space.place Space.direction Space.size Space.place)
      (fun (c, n, r, x) ->
        let x', _, _ = Space.unit n in
        let ball =
          A.(grade 1 (of_point (Space.of_v x) * of_circle (Space.circle c n r)))
        in
        let on, on' =
          let open Space in
          let across =
            cross n (if Float.abs x' < 0.8 then x_axis else y_axis)
          in
          let side = unit across in
          (c +: (r *: side), c +: (r *: unit (cross n side)))
        in
        List.iter
          (fun p ->
            Space.check 1e-10 [| 0. |] (inner (A.of_point (Space.of_v p)) ball))
          [ x; on; on' ]);
    test "the rate of a point, a plane and a line" (fun () ->
        (* A turn about the z axis by 1 radian per second, rising by 3. *)
        let v = A.of_line (vec [ 0.; 0.; 1.; 0.; 0.; 3. ]) in
        let rate k x = A.(grade k (x * v)) in
        let x = A.of_point (vec [ 1.; 0.; 0. ]) in
        (* (0, 1, 3), and its product with the point, which is 0. *)
        Space.check 0. [| 0.; 1.; 3.; 0.; 0. |] (A.write sphere (rate 1 x));
        (* The plane x = 2, whose normal turns to y. *)
        let p = A.of_plane (vec [ 1.; 0.; 0.; 2. ]) in
        Space.check 0. [| 0.; 1.; 0.; 0. |] (A.write plane (rate 1 p));
        (* The x axis turns to y. Its moment (0, 0, 3) × (1, 0, 0) grows. *)
        let l = A.of_line (vec [ 1.; 0.; 0.; 0.; 0.; 0. ]) in
        Space.check 0. [| 0.; 1.; 0.; 0.; 3.; 0. |] (A.write line (rate 2 l)));
    prop "the rate is the derivative of the moved object"
      Gen.(
        triple velocities
          (triple Space.place Space.direction Space.size)
          (int_range 0 2))
      (fun (((x, y, z), (u, v, w)), (p, n, r), which) ->
        let v = vec [ x; y; z; u; v; w ] in
        let k, basis, x =
          match which with
          | 0 -> (1, sphere, A.of_sphere (Space.sphere p r))
          | 1 -> (2, line, A.of_line (Space.line p n))
          | _ ->
              ( 2,
                List.filter (fun b -> List.length b = 2) all,
                A.of_circle (Space.circle p n r) )
        in
        cover "a sphere" (which = 0);
        cover "a line" (which = 1);
        cover "a circle" (which = 2);
        let moved t =
          let m = Motion.exp (Nx.mul v (Nx.unsqueeze ~axes:[ 0 ] t)) in
          A.write basis (A.sandwich (A.of_motion m) x)
        in
        let _, rate = Rune.jvp' moved (Space.scalar 0.) (Space.scalar 1.) in
        Space.same 1e-11 rate (A.write basis A.(grade k (x * of_line v))));
    test "a scaling" (fun () ->
        let double = scaling (Space.scalar 2.) in
        let scaled x = A.sandwich double x in
        Space.check 1e-15 [| 2.; -4.; 6. |]
          (A.to_point (scaled (A.of_point (vec [ 1.; -2.; 3. ]))));
        let ball =
          A.to_sphere (scaled (A.of_sphere (Space.sphere (1., 0., 0.) 3.)))
        in
        Space.check 1e-15 [| 2.; 0.; 0. |] (Sphere.center ball);
        Space.check 1e-14 [| 6. |] (Sphere.radius ball);
        Space.check 1e-15 [| 0.; 0.; 1.; 10. |]
          (A.to_plane (scaled (A.of_plane (vec [ 0.; 0.; 1.; 5. ]))));
        (* From (1, 1, 1), which stays. *)
        let from = scaled_from (vec [ 1.; 1.; 1. ]) double in
        let at x = A.to_point (from (A.of_point (vec x))) in
        Space.check 1e-15 [| 1.; 1.; 1. |] (at [ 1.; 1.; 1. ]);
        Space.check 1e-15 [| 3.; 1.; -1. |] (at [ 2.; 1.; 0. ]));
    prop "a scaling from any point, of each kind"
      Gen.(
        quad (float_range 0.2 5.)
          (pair near_origin near_origin)
          Space.direction Space.size)
      (fun (s, (o, p), n, r) ->
        let d = scaling (Space.scalar s) in
        let scaled x = scaled_from (Space.of_v o) d x in
        let q = Space.(o +: (s *: (p -: o))) in
        Space.same ~msg:"a line" 1e-10 (Space.line q n)
          (A.to_line (scaled (A.of_line (Space.line p n))));
        Space.same ~msg:"a point" 1e-10 (Space.of_v q)
          (A.to_point (scaled (A.of_point (Space.of_v p))));
        Space.same ~msg:"a plane" 1e-10 (Space.plane q n)
          (A.to_plane (scaled (A.of_plane (Space.plane p n))));
        Space.same ~msg:"a circle" 1e-9
          (Space.circle q n (s *. r))
          (A.to_circle (scaled (A.of_circle (Space.circle p n r))));
        let ball = A.to_sphere (scaled (A.of_sphere (Space.sphere p r))) in
        Space.same ~msg:"a sphere's center" 1e-10 (Space.of_v q)
          (Sphere.center ball);
        Space.check ~msg:"a sphere's radius and inside" 1e-9
          [| -.(s *. r) |]
          (Sphere.signed_distance ball (Space.of_v q)));
    test "a transversion" (fun () ->
        let along = transversion (vec [ 1.; 0.; 0. ]) in
        let at x = A.to_point (A.sandwich along (A.of_point (vec x))) in
        (* 1 inverts to 1, moves to 2 and inverts to 1/2. *)
        Space.check 1e-15 [| 0.5; 0.; 0. |] (at [ 1.; 0.; 0. ]);
        (* (0, 1/2, 0) inverts to (0, 2, 0), moves to (1, 2, 0). *)
        Space.check 1e-15 [| 0.2; 0.4; 0. |] (at [ 0.; 0.5; 0. ]);
        Space.check 1e-15 [| 0.; 0.; 0. |] (at [ 0.; 0.; 0. ]);
        (* The y axis goes to the circle through 0, (1/5, 2/5) and (1/2, 1/2)
           around (1/2, 0). *)
        let axis = A.of_line (vec [ 0.; 1.; 0.; 0.; 0.; 0. ]) in
        let c = A.to_circle (A.sandwich along axis) in
        Space.check 1e-14 [| 0.5; 0.; 0. |] (Circle.center c);
        Space.check 1e-14 [| 0.5 |] (Circle.radius c);
        (* The unit sphere goes through (-1, 0, 0), which goes to infinity. *)
        let unit_sphere = A.of_sphere (Space.sphere (0., 0., 0.) 1.) in
        let image = A.to_sphere (A.sandwich along unit_sphere) in
        Space.check 1e-15 [| 0. |] (Nx.slice [ Nx.I 4 ] image));
    test "a transversion of circles through its pole" (fun () ->
        (* Both go through (-1, 0, 0), and their images are lines. *)
        let along = transversion (vec [ 1.; 0.; 0. ]) in
        let radius center r =
          let c = Space.circle center (0., 0., 1.) r in
          let image = A.to_circle (A.sandwich along (A.of_circle c)) in
          Float.abs (Nx.item [] (Circle.radius image))
        in
        let large r = Float.is_nan r || r > 1e6 in
        equal bool true (large (radius (0., 0., 0.) 1.));
        equal bool true (large (radius (0.3, 0.1, 0.) (Float.sqrt 1.7))));
    prop "a transversion inverts, adds and inverts"
      (Gen.quad near_origin near_origin Space.direction Space.size)
      (fun (a, x, n, r) ->
        assume (Space.length x > 0.1);
        assume Space.(length (x +: (dot x x *: a)) > 0.1);
        let along = transversion (Space.of_v a) in
        Space.same 1e-9
          (Space.of_v (transverted a x))
          (A.to_point (A.sandwich along (A.of_point (Space.of_v x))));
        (* A point stays on what holds it. *)
        let ball = A.of_sphere (Space.sphere Space.(x -: (r *: unit n)) r) in
        Space.check 1e-9 [| 0. |]
          (inner
             (A.sandwich along (A.of_point (Space.of_v x)))
             (A.sandwich along ball)));
    test "a point pair" (fun () ->
        let p = vec [ 1.; 0.; 0. ] and q = vec [ 0.; 2.; -1. ] in
        let pair = A.(wedge (of_point p) (of_point q)) in
        let first, second = pair_points pair in
        Space.same 1e-14 p first;
        Space.same 1e-14 q second;
        let outer x =
          A.write (A.blades conformal) (A.wedge (A.of_point x) pair)
        in
        Space.check 0. (Array.make 32 0.) (outer p);
        Space.check 0. (Array.make 32 0.) (outer q);
        greater float_exact ~than:0.1
          (Nx.item [] (Nx.max (Nx.abs (outer (vec [ 0.; 0.; 0. ]))))));
    prop "a point pair holds its points in order"
      (Gen.pair near_origin near_origin) (fun (p, q) ->
        assume Space.(length (p -: q) > 0.2);
        let first, second =
          pair_points
            A.(wedge (of_point (Space.of_v p)) (of_point (Space.of_v q)))
        in
        Space.same 1e-10 (Space.of_v p) first;
        Space.same 1e-10 (Space.of_v q) second);
  ]

(* Numbers and parts of an element *)

let refuses f name =
  match f () with
  | _ -> fail (name ^ " raises nothing")
  | exception Invalid_argument m ->
      let prefix = "Hvel.Algebra." ^ name ^ ": " in
      equal ~msg:m bool true (String.starts_with ~prefix m)

let parts =
  let ball = [ 1.; 2.; 3.; 5.; 1. ] in
  [
    test "inner and norm2" (fun () ->
        let s = row sphere ball and t = row sphere [ 0.; 1.; 0.; 2.; 3. ] in
        equal exactly [| -15. |] (floats (A.inner s t));
        same_matrix (inner s t) (A.inner s t);
        equal exactly [| 4. |] (floats (A.norm2 s));
        let turn = A.blade [ A.E 1; A.E 2 ] in
        let turn = A.(of_number (vec [ 3. ]) * turn) in
        equal exactly [| -9. |] (floats (A.inner turn turn));
        equal exactly [| 9. |] (floats (A.norm2 turn)));
    test "coefficient and without" (fun () ->
        let s = row sphere ball in
        equal exactly [| 2. |] (floats (A.coefficient [ E 2 ] s));
        equal exactly [| 0. |] (floats (A.coefficient [ E 1; E 2 ] s));
        let turn = row [ [ E 1; E 2 ] ] [ 7. ] in
        equal exactly [| -7. |] (floats (A.coefficient [ E 2; E 1 ] turn));
        equal exactly [| 1.; 2.; 3.; 5. |]
          (floats (A.write plane (A.without [ [ Origin ] ] s))));
    test "where has the parts of both, over the batch of all three" (fun () ->
        let c = Nx.create Nx.bool [| 3 |] [| true; false; true |] in
        let a = row [ [ E 1 ] ] [ 1. ] and b = row [ [ E 2 ] ] [ 2. ] in
        let x = A.write [ [ E 1 ]; [ E 2 ] ] (A.where c a b) in
        equal (array int) [| 3; 2 |] (Nx.shape x);
        equal exactly [| 1.; 0.; 0.; 2.; 1.; 0. |] (floats x);
        let batch = A.of_number (Nx.zeros f64 [| 2; 1 |]) in
        equal (array int) [| 2; 3 |]
          (Nx.shape (A.to_number (A.where c batch batch))));
    test "they refuse floats alone, and shapes that do not broadcast" (fun () ->
        let one = A.of_float 1. in
        refuses (fun () -> A.inner one one) "inner";
        refuses (fun () -> A.norm2 one) "norm2";
        refuses (fun () -> A.coefficient [] one) "coefficient";
        refuses (fun () -> A.coefficient [ E 1; E 1 ] one) "coefficient";
        refuses (fun () -> A.write axes (A.without [] one)) "without";
        let c = Nx.create Nx.bool [| 2 |] [| true; false |] in
        refuses (fun () -> A.to_number (A.where c one one)) "where";
        let three = A.of_number (Nx.zeros f64 [| 3 |]) in
        refuses (fun () -> A.to_number (A.where c three three)) "where");
  ]

let matrices =
  let motion =
    Hvel.Motion.exp
      (Nx.create f64 [| 2; 6 |]
         [| 0.3; -0.4; 0.7; 1.; 2.; -1.; 0.; 0.; 0.; 3.; 0.; 1. |])
  in
  (* A turned vector is what the image of a plane has besides its offset. *)
  let flat = A.without [ [ Infinity ] ] in
  [
    cases "its product with numbers is the map of the element"
      ~id:(fun (name, _, _) -> name)
      [
        ("vector", A.vector_basis, flat);
        ("line", A.line_basis, Fun.id);
        ("plane", A.plane_basis, Fun.id);
        ("sphere", A.sphere_basis, Fun.id);
        ("circle", A.circle_basis, Fun.id);
      ]
      (fun (_, basis, part) ->
        let moved m x = part (A.sandwich (A.of_motion m) x) in
        let n = List.length basis in
        let x =
          Nx.init f64 [| n |] (fun i -> 1. +. (0.5 *. float_of_int i.(0)))
        in
        let matrix m = A.matrix basis (moved m) in
        let table = matrix motion in
        equal (array int) [| 2; n; n |] (Nx.shape table);
        let expected = A.write basis (moved motion (A.read basis x)) in
        equal (near 1e-13) (floats expected) (floats (Nx.matmul table x));
        equal (near 1e-13) (floats table) (floats (Rune.jit' matrix motion)));
    test "a column of floats, and a map that leaves the basis" (fun () ->
        let f x = A.(x + (of_number (inner x (row axes [ 1.; 0.; 0. ])) * x)) in
        equal exactly
          [| 2.; 0.; 0.; 0.; 1.; 0.; 0.; 0.; 1. |]
          (floats (A.matrix axes f));
        refuses (fun () -> A.matrix axes Fun.id) "matrix";
        refuses
          (fun () ->
            A.matrix axes (fun x -> A.wedge x (row [ [ E 4 ] ] [ 1. ])))
          "matrix");
  ]

let () =
  exit
    (run "hvel algebra"
       [
         group "products" products;
         group "laws" laws;
         group "tensors" tensors;
         group "vanishing" vanishing;
         group "batches" batches;
         group "refusals" refusals;
         group "exp" exponential;
         group "mirrors" mirrors;
         group "planes" planes;
         group "transformations" transformations;
         group "devices" devices;
         group "printing" printing;
         group "bases" bases;
         group "conversions" conversions;
         group "recipes" recipes;
         group "parts" parts;
         group "matrix" matrices;
       ])
