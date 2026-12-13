(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.scan: the OCaml fold of its step, bit for bit, every NaN read as one,
   eagerly, under forward mode, reverse mode and maps, and compiled where the
   step's functions are exact; traced at the call, so reads and keyless draws in
   a step raise naming the loop. *)

open Windtrap
open Rune_support
open Witness
open Expr
module T = Nx.Ptree
module D = Nx.Dtype
module Total = Rune.Total

let invalid ~sub f = raises_match (Exn.invalid_arg ~sub) f
let f32 = Nx.float32
let v xs = Nx.create f32 [| Array.length xs |] xs
let t = Nx.Ptree.tensor

(* The fold of [step] over the rows of [xs]. *)
let fold step ~init xs =
  let n = (Nx.shape xs).(0) in
  let rec go i c ys =
    if i = n then (c, List.rev ys)
    else
      let c, y = step c (Nx.get [ i ] xs) in
      go (i + 1) c (y :: ys)
  in
  go 0 init []

(* Bits, but for zeros' signs, and with [nan] NaNs the second value has: a
   loop's derivative holds a tangent or cotangent of a carry at every step, a
   zero where a step gives none, whose products are zeros of either sign, and
   NaNs with an infinite partial derivative, where the steps written out have no
   term; and it sums a row's contributions as stacked rows, where the steps
   written out add each row's slice padded with [+0.]. *)
let lenient ~nan =
  let zero x = x = 0L || x = Int64.min_int in
  Testable.make ~pp:(Testable.pp bits_t) ~equal:(fun (s, a) (s', b) ->
      s = s'
      && Array.length a = Array.length b
      && Array.for_all2
           (fun x y ->
             x = y || (nan && y = Int64.minus_one) || (zero x && zero y))
           a b)

(* Host leaves in every view: a carry of shape [s], [n] rows, the step's next
   carry [g] and output [h] of the carry [X] and the row [Y], and tangents of
   the carry and the rows. *)
type case =
  | Case :
      (float, 's) Nx.dtype * int array * int * Operand.t array * Expr.t * Expr.t
      -> case

let cases =
  let open Gen in
  (let* s = Operand.shape in
   let* n = of_list [ 0; 1; 2; 5 ] in
   let rank = Array.length s in
   let* g = gen ~rank and+ h = gen ~rank in
   let rows = Array.append [| n |] s in
   let* c = Operand.draw s and+ xs = Operand.draw rows in
   let* tc = Operand.draw s and+ txs = Operand.draw rows in
   let+ (D.Any dt) = of_list [ D.Any Nx.float32; Any Nx.float64 ] in
   match D.kind dt with
   | Float -> Case (dt, s, n, [| c; xs; tc; txs |], g, h)
   | _ -> assert false)
  |> with_pp (fun ppf (Case (dt, s, n, o, g, h)) ->
      Format.fprintf ppf "%a %a, %d rows, carry %a, xs %a: carry %a, output %a"
        Nx.pp_dtype dt Operand.pp_shape s n Operand.pp_view o.(0).view
        Operand.pp_view o.(1).view pp g pp h)

let covers (Case (_, s, n, o, _, _)) =
  let any p = p o.(0).Operand.view || p o.(1).Operand.view in
  cover "no row" (n = 0);
  cover "several rows" (n > 1);
  cover "a zero-size row" (Operand.numel s = 0);
  cover "a view operand" (any (( <> ) Operand.Plain));
  cover "an offset view"
    (any (function Operand.Offset _ -> true | _ -> false));
  cover "a permuted view" (any (( = ) Operand.Permuted))

(* The case's leaves, the step of [g] and [h], its fold and its scan, each of
   [(init, xs)]. The step is traced at the call, so with no row the fold still
   applies it once and its errors raise. *)
let leaves (type s) (dt : (float, s) Nx.dtype) s n (o : Operand.t array) =
  let rows = Array.append [| n |] s in
  let make k sh = Operand.make dt sh o.(k) in
  ((make 0 s, make 1 rows), (make 2 s, make 3 rows))

let loops (type s d) (dt : (float, s) Nx.dtype) s n g h =
  let step (c : (float, s, d) Nx.t) x =
    (Nx.broadcast_to s (eval c x g), Nx.broadcast_to s (eval c x h))
  in
  let folded (c, xs) =
    if n = 0 then ignore (step c (Nx.zeros_at (Nx.placement c) dt s));
    let c, ys = fold step ~init:c xs in
    let rows = Array.append [| n |] s in
    (c, if n = 0 then Nx.zeros_at (Nx.placement c) dt rows else Nx.stack ys)
  in
  (folded, fun (c, xs) -> Rune.scan' step ~init:c xs)

let pair_bits (a, b) = (bits a, bits b)
let pp2 = Testable.pair bits_t bits_t

let law (Case (dt, s, n, o, g, h) as case) =
  covers case;
  let x, _ = leaves dt s n o in
  let folded, scanned = loops dt s n g h in
  let expected = outcome (fun () -> pair_bits (folded x)) in
  cover "a refused step" (match expected with Raised _ -> true | _ -> false);
  let scanned =
    outcome (fun () ->
        let c, ys = scanned x in
        equal (array int) (Array.append [| n |] s) (Nx.shape ys);
        pair_bits (c, ys))
  in
  equal (outcome_t pp2) expected scanned

(* [f ()], covering that a call of a loop of [rows] rows compiled: no call it
   made was evaluated. *)
let compiled ~rows f =
  Compiled.here ();
  let before = Rune.evaluations () in
  let r = f () in
  cover "compiled"
    (rows > 0
    && (match r with Raised _ -> false | _ -> true)
    && Rune.evaluations () = before);
  r

(* Derivatives and a map of a scan over host leaves in every view: forward mode,
   reverse mode and two lanes of the carry, against the fold's, eagerly. *)
let law_derived (Case (dt, s, n, o, g, h) as case) =
  covers case;
  let x, tx = leaves dt s n o in
  let p = T.(pair tensor tensor) in
  let folded, scanned = loops dt s n g h in
  let pair_bits' (y, t) = (pair_bits y, pair_bits t) in
  let jvp f = outcome (fun () -> pair_bits' (Rune.jvp p p f x tx)) in
  let expected = jvp folded in
  cover "a refused step" (match expected with Raised _ -> true | _ -> false);
  (* A carry whose step reads nothing keeps a zero tangent where the fold's has
     none. *)
  let l = if constant g then lenient ~nan:true else bits_t in
  let tj = outcome_t (Testable.pair pp2 (Testable.pair l l)) in
  equal ~msg:"jvp" tj expected (jvp scanned);
  let objective f x =
    let c, ys = f x in
    Nx.add (Nx.sum c) (Nx.sum ys)
  in
  let grad f = outcome (fun () -> pair_bits (Rune.grad p (objective f) x)) in
  (* The carry's cotangent is a zero where the step reads no carry. *)
  let l = lenient ~nan:(not (reads_x g || reads_x h)) in
  equal ~msg:"grad" (outcome_t (Testable.pair l l)) (grad folded) (grad scanned);
  let init, xs = x in
  let flat f c =
    let c, ys = f (c, xs) in
    Nx.concatenate ~axis:0 [ Nx.reshape [| -1 |] c; Nx.reshape [| -1 |] ys ]
  in
  let per_lane =
    outcome (fun () ->
        bits (Nx.stack [ flat folded init; flat folded (Nx.neg init) ]))
  in
  equal ~msg:"vmap" (outcome_t bits_t) per_lane
    (outcome (fun () ->
         bits (Rune.vmap' (flat scanned) (Nx.stack [ init; Nx.neg init ]))))

(* Compiled over host leaves

   The compiled laws draw one of a few programs, each compiled once, at the
   first case that draws it, and the elements of its leaves: a program is a
   dtype, a row shape, a number of rows, each leaf's view and the step's
   expressions. Each program runs first as an example, so every run compiles
   each and reaches the covers its forms hold. *)

type 's ft = (float, 's, Nx.host) Nx.t

(* Each of [gens], in order. *)
let rec all = function
  | [] -> Gen.constant []
  | g :: gens ->
      let open Gen in
      let* x = g in
      let+ xs = all gens in
      x :: xs

type form =
  | Form : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      views : Operand.view array;
          (** Of the carry, the rows and their tangents. *)
      g : Expr.t;
      h : Expr.t;
      scan : ('s ft -> 's ft -> 's ft * 's ft) Lazy.t;
          (** The scan of the step's functions made exact. *)
      jvp :
        ('s ft -> 's ft -> 's ft -> 's ft -> ('s ft * 's ft) * ('s ft * 's ft))
        Lazy.t;
          (** jvp of the scan, its functions made exact and unsummed. *)
    }
      -> form

let form (type s) (dt : (float, s) Nx.dtype) s n views g h =
  let p = T.(pair tensor tensor) in
  let scan =
    lazy
      (let _, scanned = loops dt s n (exact g) (exact h) in
       Rune.jit
         T.(tensor @-> tensor @-> returns (pair tensor tensor))
         (fun c xs -> scanned (c, xs)))
  in
  let jvp =
    lazy
      (let _, scanned =
         loops dt s n (unsummed (exact g)) (unsummed (exact h))
       in
       Rune.jit
         T.(tensor @-> tensor @-> tensor @-> tensor @-> returns (pair p p))
         (fun c xs tc txs -> Rune.jvp p p scanned (c, xs) (tc, txs)))
  in
  Form { dt; s; n; views = Array.of_list views; g; h; scan; jvp }

let forms =
  let f32 = Nx.float32 and f64 = Nx.float64 in
  let open Operand in
  [|
    form f32 [| 2 |] 0
      [ Plain; Plain; Plain; Plain ]
      (Bin (Add, X, Un (Sqrt, Un (Abs, Y))))
      (Bin (Mul, X, Un (Recip, Y)));
    form f64 [||] 1
      [ Offset 2; Plain; Plain; Flipped ]
      (Bin (Maximum, X, Un (Neg, Y)))
      (Un (Abs, Un (Sin, X)));
    form f32 [| 2; 3 |] 2
      [ Permuted; Flipped; Plain; Strided ]
      (Bin (Sub, Y, Un (Square, X)))
      (Un (Flip 1, Bin (Minimum, X, Un (Exp, Un (Mean 0, Y)))));
    form f64 [| 0; 2 |] 5
      [ Plain; Broadcast; Plain; Plain ]
      (Bin (Add, X, Un (Log, Y)))
      (Un (Neg, Un (Tanh, Y)));
    form f32 [| 3 |] 5
      [ Strided; Offset 1; Flipped; Plain ]
      (Bin (Where_less, X, Bin (Div, Y, K (F 2.))))
      (Un (Cumsum 0, Bin (Add, X, Un (Sigmoid, Y))));
    (* Past one kernel block. *)
    form f64 [| 2; 300 |] 2
      [ Plain; Plain; Plain; Plain ]
      (Bin (Mul, X, Bin (Pow, Y, K (F 2.))))
      (Un (Max 1, Un (Sum 1, Bin (Add, X, Y))));
    (* A carry whose step reads nothing. *)
    form f32 [| 2 |] 2
      [ Plain; Permuted; Plain; Plain ]
      (K (F 0.5))
      (Bin (Add, X, Y));
  |]

let form_shapes (Form f) =
  let rows = Array.append [| f.n |] f.s in
  [| f.s; rows; f.s; rows |]

let pp_form_case ppf (i, (o : Operand.t array)) =
  let (Form f) = forms.(i) in
  Format.fprintf ppf "%a %a, %d rows, carry %a, xs %a: carry %a, output %a"
    Nx.pp_dtype f.dt Operand.pp_shape f.s f.n Operand.pp_view o.(0).view
    Operand.pp_view o.(1).view pp f.g pp f.h

let form_cases =
  let open Gen in
  (let* i = int_range 0 (Array.length forms - 1) in
   let (Form f) = forms.(i) in
   let shapes = form_shapes forms.(i) in
   let+ o =
     map Array.of_list
       (all (List.init 4 (fun k -> Operand.draw_as f.views.(k) shapes.(k))))
   in
   (i, o))
  |> with_pp pp_form_case

(* Each program at the pool's elements in turn. *)
let form_examples =
  List.init (Array.length forms) (fun i ->
      let (Form f) = forms.(i) in
      let shapes = form_shapes forms.(i) in
      ( i,
        Array.init 4 (fun k ->
            Operand.of_pool f.views.(k) shapes.(k) (i + (5 * k))) ))

(* Compiled, a scan whose step's functions are exact gives the fold's bits,
   whatever its rows' layout. *)
let law_compiled (i, o) =
  let (Form f) = forms.(i) in
  covers (Case (f.dt, f.s, f.n, o, f.g, f.h));
  let (c, xs), _ = leaves f.dt f.s f.n o in
  let folded, _ = loops f.dt f.s f.n (exact f.g) (exact f.h) in
  equal (outcome_t pp2)
    (outcome (fun () -> pair_bits (folded (c, xs))))
    (compiled ~rows:f.n (fun () ->
         outcome (fun () -> pair_bits (Lazy.force f.scan c xs))))

(* Compiled, forward mode gives the fold's bits where the step's functions are
   exact and sum no terms along an axis. *)
let law_derived_compiled (i, o) =
  let (Form f) = forms.(i) in
  covers (Case (f.dt, f.s, f.n, o, f.g, f.h));
  let (c, xs), (tc, txs) = leaves f.dt f.s f.n o in
  let p = T.(pair tensor tensor) in
  let folded, _ =
    loops f.dt f.s f.n (unsummed (exact f.g)) (unsummed (exact f.h))
  in
  let pair_bits' (y, t) = (pair_bits y, pair_bits t) in
  let l = if constant f.g then lenient ~nan:true else bits_t in
  let tj = outcome_t (Testable.pair pp2 (Testable.pair l l)) in
  equal tj
    (outcome (fun () -> pair_bits' (Rune.jvp p p folded (c, xs) (tc, txs))))
    (compiled ~rows:f.n (fun () ->
         outcome (fun () -> pair_bits' (Lazy.force f.jvp c xs tc txs))))

(* Every dtype, through the functions every dtype has. *)
type any_case =
  | Any_case :
      ('v, 's) Nx.dtype
      * int array
      * int
      * Operand.t
      * Operand.t
      * Expr.t
      * Expr.t
      -> any_case

let any_cases =
  let open Gen in
  (let* s = Operand.shape in
   let* n = of_list [ 0; 1; 3 ] in
   let rank = Array.length s in
   let* g = gen ~rank and+ h = gen ~rank in
   let* c = Operand.draw s and+ xs = Operand.draw (Array.append [| n |] s) in
   let+ (D.Any dt) = of_list D.all in
   Any_case (dt, s, n, c, xs, generic g, generic h))
  |> with_pp (fun ppf (Any_case (dt, s, n, _, _, g, h)) ->
      Format.fprintf ppf "%a %a, %d rows: carry %a, output %a" Nx.pp_dtype dt
        Operand.pp_shape s n pp g pp h)

let law_any (Any_case (dt, s, n, co, xso, g, h)) =
  let rows = Array.append [| n |] s in
  let init = Operand.make dt s co and xs = Operand.make dt rows xso in
  cover "no row" (n = 0);
  cover "a complex dtype" (D.is Complex dt);
  cover "an integer dtype"
    (match D.kind dt with Signed | Unsigned -> true | _ -> false);
  let step c x =
    (Nx.broadcast_to s (eval_any c x g), Nx.broadcast_to s (eval_any c x h))
  in
  let expected =
    outcome (fun () ->
        if n = 0 then ignore (step init (Nx.zeros dt s));
        let c, ys = fold step ~init xs in
        (codes c, List.map codes ys))
  in
  let scanned =
    outcome (fun () ->
        let c, ys = Rune.scan' step ~init xs in
        equal ~msg:"outputs' shape" (array int) rows (Nx.shape ys);
        (codes c, List.init n (fun i -> codes (Nx.get [ i ] ys))))
  in
  equal
    (outcome_t (Testable.pair codes_t (Testable.list codes_t)))
    expected scanned

(* Tracing *)

let xs3 () = Nx.create f32 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |]

let test_runs_once () =
  List.iter
    (fun n ->
      let calls = ref 0 in
      let step c x =
        incr calls;
        (Nx.add c x, Nx.mul c x)
      in
      ignore (Rune.scan' step ~init:(v [| 0.; 0. |]) (Nx.zeros f32 [| n; 2 |]));
      equal ~msg:(Printf.sprintf "%d rows" n) int 1 !calls)
    [ 0; 1; 7 ]

let test_read () =
  invalid ~sub:"Nx.item: the value is traced by Rune.scan" (fun () ->
      Rune.scan t t Nx.Ptree.unit
        (fun c x -> if Nx.item [ 0 ] x > 0. then (Nx.add c x, ()) else (c, ()))
        ~init:(v [| 0.; 0. |])
        (xs3 ()));
  invalid ~sub:"Nx.item: the value is traced by Rune.iterate" (fun () ->
      Rune.iterate' ~max:3
        ~until:(fun x -> Nx.less x (Nx.scalar f32 (Nx.item [ 0 ] x)))
        Nx.neg (v [| 1. |]));
  (* A captured value a differentiation tracks reads its primal in a step, the
     same at every step, and raises in remat, which stages the read. *)
  let step a c r =
    if Nx.item [] a > 1. then (Nx.add c (Nx.mul r a), c) else (c, c)
  in
  let sum a =
    fst (Rune.scan' (step a) ~init:(Nx.scalar f32 0.) (Nx.ones f32 [| 3 |]))
  in
  let two = Nx.scalar f32 2. and one = Nx.scalar f32 1. in
  equal ~msg:"jvp" float_exact 3. (Nx.item [] (snd (Rune.jvp' sum two one)));
  equal ~msg:"grad" float_exact 3. (Nx.item [] (Rune.grad' sum two));
  let count a =
    Rune.iterate' ~max:4
      ~until:(fun c -> Nx.greater c (Nx.scalar f32 (Nx.item [] a)))
      (fun c -> if Nx.item [] a > 1. then Nx.add c a else c)
      (Nx.scalar f32 0.)
  in
  equal ~msg:"iterate" float_exact 2.
    (Nx.item [] (snd (Rune.jvp' count two one)));
  invalid ~sub:"Nx.item: the value is traced by Rune.jvp'" (fun () ->
      Rune.jvp'
        (fun a ->
          Rune.remat
            Nx.Ptree.(tensor @-> returns tensor)
            (fun x -> if Nx.item [] a > 1. then Nx.mul x a else x)
            one)
        two one)

let test_keyless () =
  invalid ~sub:"no key inside Rune.scan" (fun () ->
      Rune.scan'
        (fun c x -> (Nx.add c (Nx.Rng.uniform f32 [| 2 |]), x))
        ~init:(v [| 0.; 0. |])
        (xs3 ()));
  (* Even with no row, the step is traced. *)
  invalid ~sub:"no key inside Rune.scan" (fun () ->
      Rune.scan'
        (fun c x -> (Nx.add c (Nx.Rng.uniform f32 [| 2 |]), x))
        ~init:(v [| 0.; 0. |])
        (Nx.zeros f32 [| 0; 2 |]));
  invalid ~sub:"no key inside Rune.iterate" (fun () ->
      Rune.iterate' ~max:3
        ~until:(fun x -> Nx.less (Nx.Rng.uniform f32 [||]) x)
        Nx.neg (v [| 1. |]));
  (* A scope around the loop does not reach its step, eagerly or compiled. *)
  let k = Nx.Rng.key 4 in
  invalid ~sub:"no key inside Rune.scan" (fun () ->
      Nx.Rng.with_key k (fun () ->
          Rune.scan'
            (fun c x -> (Nx.add c (Nx.Rng.uniform f32 [| 2 |]), x))
            ~init:(v [| 0.; 0. |])
            (xs3 ())));
  invalid ~sub:"no key inside Rune.scan" (fun () ->
      Rune.jit
        T.(Nx.Rng.ptree @-> tensor @-> returns tensor)
        (fun k xs ->
          Nx.Rng.with_key k (fun () ->
              fst
                (Rune.scan'
                   (fun c x -> (Nx.add c (Nx.Rng.uniform f32 [| 2 |]), x))
                   ~init:(v [| 0.; 0. |])
                   xs)))
        k (xs3 ()))

(* A step draws from a key in its rows: the draws are the fold's. *)
let test_keyed () =
  let keys = Nx.Rng.split_batch ~n:4 (Nx.Rng.key 3) in
  let step c k =
    let d = Nx.Rng.normal ~key:(Nx.Rng.of_tensor k) f32 [| 2 |] in
    (Nx.add c d, d)
  in
  let init = v [| 0.; 0. |] in
  let c, ys = Rune.scan' step ~init (Nx.Rng.to_tensor keys) in
  let c', ys' = fold step ~init (Nx.Rng.to_tensor keys) in
  equal bits_t (bits c') (bits c);
  equal bits_t (bits (Nx.stack ys')) (bits ys)

(* Scopes in steps *)

(* A step's keyless draws, exact so that a compiled step draws eager's bits:
   [Scaled] scales the carry by a uniform draw and adds another, [Counted]
   adds an integer draw. *)
type step_draw = Scaled | Counted

let step_draws =
  Gen.list ~size:(Gen.int_range 0 3)
    (Gen.of_list
       ~pp:(fun ppf d ->
         Format.pp_print_string ppf
           (match d with Scaled -> "scaled" | Counted -> "counted"))
       [ Scaled; Counted ])

let drawn draws c =
  List.fold_left
    (fun c -> function
      | Scaled ->
          Nx.add
            (Nx.mul c (Nx.Rng.uniform f32 [| 2 |]))
            (Nx.Rng.uniform f32 [| 2 |])
      | Counted ->
          Nx.add c
            (Nx.cast f32 (Nx.Rng.randint (Nx.full Nx.int32 [| 2 |] 5l))))
    c draws

(* [n] steps of [draws], step [i] in a scope at [fold_in_tensor k i], [i] a
   row of [arange]. *)
let scoped_scan k draws c0 n =
  Rune.scan T.tensor T.tensor T.tensor
    (fun c i ->
      Nx.Rng.with_key (Nx.Rng.fold_in_tensor k i) (fun () ->
          let c = drawn draws c in
          (c, c)))
    ~init:c0 (Nx.arange Nx.int64 0 n 1)

(* The fold written out: step [i] in a scope at [fold_in k i]. *)
let scoped_fold k draws c0 n =
  let rec go i c ys =
    if i = n then (c, List.rev ys)
    else
      let c = Nx.Rng.with_key (Nx.Rng.fold_in k i) (fun () -> drawn draws c) in
      go (i + 1) c (c :: ys)
  in
  go 0 c0 []

let scope_cases = Gen.triple Gen.int step_draws (Gen.int_range 0 3)

(* The scan of [draws] over [n] steps of the key [k], against its fold: its
   carry, outputs and gradient, through [scan] and [grad]. *)
let scoped_agree ~scan ~grad k draws c0 n =
  cover "no step" (n = 0);
  cover "several steps" (n > 1);
  cover "several draws a step" (List.length draws > 1);
  let c, ys = scan k c0 in
  let c', ys' = scoped_fold k draws c0 n in
  equal ~msg:"carry" bits_t (bits c') (bits c);
  equal ~msg:"outputs" (list bits_t) (List.map bits ys')
    (List.init n (fun i -> bits (Nx.get [ i ] ys)));
  let loss c0 = Nx.sum (fst (scoped_fold k draws c0 n)) in
  equal ~msg:"gradient" (lenient ~nan:false)
    (bits (Rune.grad' loss c0))
    (bits (grad k c0))

let scoped_grad draws n k c0 =
  Rune.grad' (fun c0 -> Nx.sum (fst (scoped_scan k draws c0 n))) c0

let law_scoped (seed, draws, n) =
  let k = Nx.Rng.key seed and c0 = v [| 0.5; -2. |] in
  scoped_agree
    ~scan:(fun k c0 -> scoped_scan k draws c0 n)
    ~grad:(scoped_grad draws n) k draws c0 n

(* Compiled, the law draws a seed for one of a few steps' draws and numbers of
   steps, each compiled once. *)
type f32 = (float, Nx.float32_elt, Nx.host) Nx.t

type scoped_form = {
  draws : step_draw list;
  steps : int;
  scan : (Nx.host Nx.Rng.key -> f32 -> f32 * f32) Lazy.t;
  grad : (Nx.host Nx.Rng.key -> f32 -> f32) Lazy.t;
}

let scoped_form draws steps =
  let scan =
    lazy
      (Rune.jit
         T.(Nx.Rng.ptree @-> tensor @-> returns (pair tensor tensor))
         (fun k c0 -> scoped_scan k draws c0 steps))
  and grad =
    lazy
      (Rune.jit
         T.(Nx.Rng.ptree @-> tensor @-> returns tensor)
         (scoped_grad draws steps))
  in
  { draws; steps; scan; grad }

let scoped_forms =
  [|
    scoped_form [] 0;
    scoped_form [ Scaled ] 1;
    scoped_form [ Counted; Scaled ] 3;
    scoped_form [ Scaled; Counted; Scaled ] 2;
    scoped_form [ Counted ] 3;
  |]

let scoped_form_cases =
  Gen.(pair (int_range 0 (Array.length scoped_forms - 1)) int)
  |> Gen.with_pp (fun ppf (i, seed) ->
      let f = scoped_forms.(i) in
      Format.fprintf ppf "seed %d, %d steps of [%s]" seed f.steps
        (String.concat "; "
           (List.map
              (function Scaled -> "scaled" | Counted -> "counted")
              f.draws)))

let law_scoped_compiled (i, seed) =
  Compiled.here ();
  let f = scoped_forms.(i) in
  let k = Nx.Rng.key seed and c0 = v [| 0.5; -2. |] in
  scoped_agree
    ~scan:(fun k c0 -> Lazy.force f.scan k c0)
    ~grad:(fun k c0 -> Lazy.force f.grad k c0)
    k f.draws c0 f.steps

let test_carry_refused () =
  invalid
    ~sub:
      "Rune.scan': the root: shape [1] in the carry the step returned, [2] in \
       the carry it received" (fun () ->
      Rune.scan'
        (fun c x -> (Nx.sum ~keepdims:true c, x))
        ~init:(v [| 0.; 0. |])
        (xs3 ()));
  invalid
    ~sub:
      "Rune.scan: the root: length 2 in the carry the step returned, length 1 \
       in the carry it received" (fun () ->
      Rune.scan (Nx.Ptree.list t) t Nx.Ptree.unit
        (fun c x -> (x :: c, ()))
        ~init:[ v [| 0.; 0. |] ]
        (xs3 ()))

let test_xs_refused () =
  invalid ~sub:"Rune.scan: xs has no leaf" (fun () ->
      Rune.scan t Nx.Ptree.unit Nx.Ptree.unit
        (fun c () -> (c, ()))
        ~init:(v [| 0. |]) ());
  invalid ~sub:"Rune.scan': xs: the root is 0-d" (fun () ->
      Rune.scan' (fun c x -> (c, x)) ~init:(v [| 0. |]) (Nx.scalar f32 1.));
  invalid ~sub:"Rune.scan: xs: 1: 3 rows, 0: 2" (fun () ->
      Rune.scan t
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.unit
        (fun c _ -> (c, ()))
        ~init:(v [| 0. |])
        (Nx.zeros f32 [| 2 |], Nx.zeros f32 [| 3 |]))

(* A step captures an array, and a scan nested in a step captures the outer
   step's carry: both are the folds'. *)
let test_nested () =
  let w = v [| 0.5; -2. |] in
  let inner c x = (Nx.add (Nx.mul c w) x, c) in
  let outer c x =
    let c', ys =
      Rune.scan' (fun d y -> inner (Nx.add d c) y) ~init:c (Nx.stack [ x; x ])
    in
    (Nx.sub c' (Nx.sum ~axes:[ 0 ] ys), c')
  in
  let outer_fold c x =
    let c', ys =
      fold (fun d y -> inner (Nx.add d c) y) ~init:c (Nx.stack [ x; x ])
    in
    (Nx.sub c' (Nx.sum ~axes:[ 0 ] (Nx.stack ys)), c')
  in
  let init = v [| 1.; -0. |] in
  let c, ys = Rune.scan' outer ~init (xs3 ()) in
  let c', ys' = fold outer_fold ~init (xs3 ()) in
  equal bits_t (bits c') (bits c);
  equal bits_t (bits (Nx.stack ys')) (bits ys)

(* Constructs in steps *)

let test_detach () =
  let x = v [| 1.; -0. |] in
  let c, _ =
    Rune.scan' (fun c x -> (Nx.add (Rune.detach c) x, c)) ~init:x (xs3 ())
  in
  equal bits_t (bits (v [| 10.; 12. |])) (bits c)

(* With no map around, lanes and lane_index raise in a step, whatever it
   computes and with no row. *)
let test_no_map () =
  let a = Rune.axis () in
  let no_lanes = "Rune.lanes: no map named by the axis is around the call" in
  let no_index =
    "Rune.lane_index: no map named by the axis is around the call"
  in
  List.iter
    (fun n ->
      invalid ~sub:no_lanes (fun () ->
          Rune.scan'
            (fun c x -> (c, Rune.lanes a x))
            ~init:(v [| 0.; 0. |])
            (Nx.zeros f32 [| n; 2 |]));
      invalid ~sub:no_index (fun () ->
          Rune.scan'
            (fun c x -> (Nx.add c (Nx.cast f32 (Rune.lane_index a c)), x))
            ~init:(v [| 0.; 0. |])
            (Nx.zeros f32 [| n; 2 |])))
    [ 0; 2 ]

let zero () = Nx.scalar f32 (-0.)

(* Each addition a step makes counts once per step taken, a constant's too,
   chained in step order from the collect's running value. *)
let test_in_loops () =
  let t = Total.make () in
  let xs = xs3 () in
  let step c x =
    Total.add t (Nx.sum x);
    Total.add t (Nx.scalar f32 1.);
    (Nx.add c x, ())
  in
  let scanned () =
    Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit step
      ~init:(v [| 0.; 0. |])
  in
  let folded xs () = ignore (fold step ~init:(v [| 0.; 0. |]) xs) in
  let total f = snd (Total.collect t ~init:(zero ()) f) in
  equal bits_t
    (bits (total (folded xs)))
    (bits (total (fun () -> scanned () xs)));
  (* No row: the total keeps its zero's bits. *)
  equal bits_t
    (bits (zero ()))
    (bits (total (fun () -> scanned () (Nx.zeros f32 [| 0; 2 |]))));
  (* Two additions of a step to one total chain in the order they are made: the
     sum is not the sum of each one's sum. *)
  let big c _ =
    Total.add t (Nx.scalar f32 12.);
    Total.add t (Nx.scalar f32 1e8);
    (c, ())
  in
  let three = Nx.zeros f32 [| 3; 1 |] in
  equal bits_t
    (bits (Nx.scalar f32 300000064.))
    (bits
       (total (fun () ->
            Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit big
              ~init:(v [| 0. |]) three)));
  (* The chain starts from the collect's running total: after 1e8, three 12s are
     added in turn, each rounded, as the fold adds them. *)
  let after =
    total (fun () ->
        Total.add t (Nx.scalar f32 1e8);
        Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit
          (fun c _ ->
            Total.add t (Nx.scalar f32 12.);
            (c, ()))
          ~init:(v [| 0. |]) three)
  in
  let twelve = Nx.scalar f32 12. in
  equal bits_t
    (bits
       Nx.(
         add (add (add (add (zero ()) (scalar f32 1e8)) twelve) twelve) twelve))
    (bits after);
  (* Per trip of an iterate, and per test of its stop. *)
  let trips =
    total (fun () ->
        Rune.iterate' ~max:10
          ~until:(fun x ->
            Total.add t (Nx.scalar f32 100.);
            Nx.less (Nx.max x) (Nx.scalar f32 1.))
          (fun x ->
            Total.add t (Nx.scalar f32 1.);
            Nx.mul x (Nx.scalar f32 0.5))
          (v [| 5. |]))
  in
  equal bits_t (bits (Nx.scalar f32 403.)) (bits trips)

(* The pool's values at float32. *)
let pool = Array.map (Operand.value f32) Operand.pool

(* The additions of a scan's steps, to two totals, collected around the scan and
   around the OCaml fold: the same totals, where the zero is 0 or -0. *)
let total_cases =
  let open Gen in
  let value = map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)) in
  let adds = list ~size:(int_range 0 3) (pair bool value) in
  triple (of_list [ 0; 1; 3 ]) (of_list [ 0.; -0. ]) adds
  |> with_pp (fun ppf (n, z, adds) ->
      Format.fprintf ppf "%d rows, zero %h: %s" n z
        (String.concat " "
           (List.map
              (fun (u, c) -> Printf.sprintf "%s%h" (if u then "u" else "t") c)
              adds)))

let law_totals (n, z, adds) =
  cover "no row" (n = 0);
  cover "two additions to one total" (List.length adds >= 2);
  cover "an addition before the loop" (List.exists fst adds);
  let t = Total.make () and u = Total.make () in
  let step c x =
    List.iter
      (fun (to_u, k) ->
        Total.add (if to_u then u else t) (Nx.mul (Nx.sum x) (Nx.scalar f32 k)))
      adds;
    (Nx.add c x, ())
  in
  let xs =
    Nx.create f32 [| n; 2 |]
      (Array.init (2 * n) (fun i -> pool.(i mod Array.length pool)))
  in
  let init = v [| 0.; 0. |] in
  let totals f =
    let ((), a), b =
      Total.collect t ~init:(Nx.scalar f32 z) (fun () ->
          Total.collect u ~init:(Nx.scalar f32 z) f)
    in
    (bits a, bits b)
  in
  (* [u]'s additions are made once before the loop too, so its chain starts from
     a running total that is not its zero. *)
  let before () =
    List.iter
      (fun (to_u, k) -> if to_u then Total.add u (Nx.scalar f32 (k *. 1e7)))
      adds
  in
  let eager =
    totals (fun () ->
        before ();
        ignore (fold step ~init xs))
  in
  let scanned =
    totals (fun () ->
        before ();
        ignore
          (Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit step ~init xs))
  in
  equal (pair bits_t bits_t) eager scanned

(* A scope inside a step sums the step's own additions. *)
let test_scopes_inside () =
  let t = Total.make () in
  let step c x =
    let (), s =
      Total.collect t ~init:(Nx.scalar f32 0.) (fun () ->
          Total.add t (Nx.sum x))
    in
    (Nx.add c s, s)
  in
  let c, ys =
    Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.tensor step
      ~init:(Nx.scalar f32 0.) (xs3 ())
  in
  equal bits_t (bits (Nx.scalar f32 21.)) (bits c);
  equal bits_t (bits (v [| 3.; 7.; 11. |])) (bits ys)

(* Under transformations *)

module Two = (val Nx.devices [ Nx_support.memory 0; Nx_support.memory 1 ])

type where = Whole | Dev of int

let pp_where ppf = function
  | Whole -> Format.pp_print_string ppf "both devices"
  | Dev k -> Format.fprintf ppf "device %d" k

(* A leaf of shape [s]: a host operand's values placed on a device, or whole on
   both a formula, [a + i b] at the element [i] in C order, [a] and [b] the
   operand's first values. *)
let put (type s) w (dt : (float, s) Nx.dtype) shape o : (float, s, Two.d) Nx.t =
  match w with
  | Dev k ->
      Nx.place
        (Nx.Placement.device Two.v (Nx_support.memory k))
        (Operand.make dt shape o)
  | Whole ->
      let at j =
        if j < Array.length o.values then Operand.value dt o.values.(j) else 1.
      in
      let here = Nx.Placement.on Two.v in
      let n = Float.of_int (Operand.numel shape) in
      let i = Nx.reshape shape (Nx.arange_f_at here dt 0. n 1.) in
      Nx.add (Nx.full_at here dt shape (at 0)) (Nx.mul_s i (at 1))

(* A law's draw: dtype, row shape, rows, the step's three expressions, the
   operands of [c0], [c1], [xs], [w] and their tangents, and where each leaf
   lies. *)
type rule =
  | Case : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      g : Expr.t;
      k : Expr.t;
      h : Expr.t;
      ops : Operand.t array;
      tans : Operand.t array;
      at : where array;
          (** Of [c0], [c1], [xs] and [w]; a tangent lies at its array's. *)
      free : bool;  (** Whether [c1'] reads [c0] only where [k] reads [Y]. *)
    }
      -> rule

let pp_case ppf (Case c) =
  Format.fprintf ppf "%s; " (if c.free then "c1' as k" else "c1' + c0 w");
  Format.fprintf ppf
    "%a %a, %d rows: c0' %a, c1' %a, y %a; c0 %a, c1 %a, xs %a, w %a"
    Nx.pp_dtype c.dt Operand.pp_shape c.s c.n pp c.g pp c.k pp c.h pp_where
    c.at.(0) pp_where c.at.(1) pp_where c.at.(2) pp_where c.at.(3)

(* An operand of [-0.] at every element, in a case of its own: a drawn operand's
   [-0.], one value in 40, reaches the second orders' leaves in about one case
   in 12. *)
let negative_zeros s =
  let zero (o : Operand.t) =
    { o with values = Array.map (fun _ -> Operand.F (-0.)) o.values }
  in
  Gen.map zero (Operand.draw s)

let rule_cases =
  let open Gen in
  (let* s = Operand.shape in
   let* n = of_list [ 0; 1; 2; 5 ] in
   let rank = Array.length s in
   let* g = gen ~rank and+ k = gen ~rank and+ h = gen ~rank in
   let rows = Array.append [| n |] s in
   let* c0 = frequency [ (2, Operand.draw s); (1, negative_zeros s) ]
   and+ c1 = Operand.draw s
   and+ xs = Operand.draw rows in
   let* w = Operand.draw s in
   let* t0 = Operand.draw s
   and+ tx = Operand.draw rows
   and+ tw = Operand.draw s in
   (* One device of the set's two per case: values on two devices meet only
      where the program places one beside the other. *)
   let* d = int_range 0 1 in
   let where = frequency [ (1, constant Whole); (1, constant (Dev d)) ] in
   let* at = array ~size:(constant 4) where in
   let* free = bool in
   let+ (D.Any dt) = of_list [ D.Any Nx.float32; Any Nx.float64 ] in
   match D.kind dt with
   | Float ->
       Case
         {
           dt;
           s;
           n;
           g;
           k;
           h;
           free;
           ops = [| c0; c1; xs; w |];
           tans = [| t0; tx; tw |];
           at;
         }
   | _ -> assert false)
  |> with_pp pp_case

(* The law's functions of [(c0, xs, w)]: the scan, and the fold of the same step
   from the carry [(c0, c1)], each returning the final carry and the outputs.
   [c1'] reads [c0], so that [c1] gains what [c0] has after a step. [nested]
   scans the step over its row twice inside the step, summing the outputs. *)
let functions (type s) ?(nested = false) ~free (dt : (float, s) Nx.dtype) s n g
    k h (c1 : (float, s, Two.d) Nx.t) =
  let b = Nx.broadcast_to s in
  let step w (c0, c1) x =
    let c0' = b (eval c0 x g) in
    let c0w = Nx.mul c0 w in
    let c1' =
      if free then b (eval c1 c0w k) else b (Nx.add (eval c1 c0w k) c0w)
    in
    ((c0', c1'), b (eval c1 x h))
  in
  let cs = T.(pair tensor tensor) in
  let inner ~scan w c x =
    if not nested then step w c x
    else
      let two = Nx.stack [ x; x ] in
      let c, ys =
        if scan then Rune.scan cs T.tensor T.tensor (step w) ~init:c two
        else
          (* A copy of [w] per step, whose cotangent sums the inner steps'
             before the outer loop adds it, in the order rune.mli states for
             the scan. *)
          let w = Nx.copy w in
          let c, ys = fold (step w) ~init:c two in
          (c, Nx.stack ys)
      in
      (c, Nx.sum ~axes:[ 0 ] ys)
  in
  let scanned (c0, (xs, w)) =
    let (c0, c1), ys =
      Rune.scan cs T.tensor T.tensor (inner ~scan:true w) ~init:(c0, c1) xs
    in
    (c0, (c1, ys))
  in
  let step w = inner ~scan:false w in
  let folded c1 (c0, (xs, w)) =
    (* The step is traced at the call, so with no row its errors raise. *)
    let here = Nx.Placement.without_leading_axis (Nx.placement xs) in
    ignore (step w (c0, c1) (Nx.zeros_at here dt s));
    let (c0, c1), ys = fold (step w) ~init:(c0, c1) xs in
    let rows = Array.append [| n |] s in
    let ys =
      if n = 0 then Nx.zeros_at (Nx.placement xs) dt rows
      else Nx.stack ~axis:0 ys
    in
    (c0, (c1, ys))
  in
  (scanned, folded c1, folded)

(* Outcomes, where two failures of operands on two devices are alike whichever
   operation meets them first: a backward pass orders its operations otherwise
   than the fold's. *)
let mixed m =
  let key = "place one beside the other" in
  let n = String.length key and l = String.length m in
  let rec go i = i + n <= l && (String.sub m i n = key || go (i + 1)) in
  go 0

let outcome_t' t =
  Testable.make
    ~pp:(Testable.pp (outcome_t t))
    ~equal:(fun a b ->
      match (a, b) with
      | Raised a, Raised b -> String.equal a b || (mixed a && mixed b)
      | _ -> Testable.equal (outcome_t t) a b)

let triple () = T.(pair tensor (pair tensor tensor))
let t3 = Testable.triple bits_t bits_t bits_t
let bits3 (a, (b, c)) = (bits a, bits b, bits c)

(* The leaves [c0], [c1], [xs], [w] of a case, where it puts them. *)
let operands (type s) (dt : (float, s) Nx.dtype) s n ops at :
    (float, s, Two.d) Nx.t array =
  let rows = Array.append [| n |] s in
  [|
    put at.(0) dt s ops.(0);
    put at.(1) dt s ops.(1);
    put at.(2) dt rows ops.(2);
    put at.(3) dt s ops.(3);
  |]

(* Whether [c1] gains what [c0] has after a step. *)
let gains (Case c) = (not c.free) || reads_y c.k

(* Whether a step leaves [c0] or [c1] unread: the reversed loop's carry then
   holds a zero cotangent where the fold has none. *)
let unread (Case c) =
  (not (reads_x c.k || reads_x c.h))
  || (c.free && not (reads_x c.g || reads_y c.k))

let rule_covers (Case c) =
  cover "no row" (c.n = 0);
  cover "several rows" (c.n > 1);
  cover "a placed leaf" (Array.exists (fun w -> w <> Whole) c.at);
  cover "the second device" (Array.exists (fun w -> w = Dev 1) c.at);
  cover "a leaf on both devices" (Array.exists (fun w -> w = Whole) c.at)

(* The tangents of [c0], [xs] and [w], each at its array's placement. *)
let tangents (type s) (dt : (float, s) Nx.dtype) s n (tans : Operand.t array)
    at =
  let rows = Array.append [| n |] s in
  let tan k j sh = put at.(j) dt sh tans.(k) in
  (tan 0 0 s, (tan 1 2 rows, tan 2 3 s))

(* The laws' compiled calls *)

(* A compiled law's leaves lie on device 0, and its programs, each compiled
   once, are fixed: it covers their rows. *)
let covers_at ~compiled (Case c as case) =
  if not compiled then rule_covers case
  else begin
    cover "no row" (c.n = 0);
    cover "several rows" (c.n > 1)
  end

let refused ~compiled expected =
  if not compiled then
    cover "a refused step" (match expected with Raised _ -> true | _ -> false)

type 's dt = (float, 's, Two.d) Nx.t
type 's three = 's dt * ('s dt * 's dt)

(* A rule case's compiled calls of [c0], [xs], [w] and [c1], and the tangents of
   the first three: jit of jvp and of grad, and the scan compiled, made from its
   dtype, shape, rows, expressions and [free] alone. *)
type 's calls = {
  jit_jvp :
    's dt ->
    's dt ->
    's dt ->
    's dt ->
    's dt ->
    's dt ->
    's dt ->
    's three * 's three;
  jit_grad : 's dt -> 's dt -> 's dt -> 's dt -> 's three;
  jitted : 's dt -> 's dt -> 's dt -> 's dt -> 's three;
}

let fst3 (a, _, _) = a

let rule_calls (type s) ~free (dt : (float, s) Nx.dtype) s n g k h : s calls =
  let scanned c1 = fst3 (functions ~free dt s n g k h c1) in
  let objective f p =
    let a, (b, y) = f p in
    Nx.add (Nx.add (Nx.sum a) (Nx.sum b)) (Nx.sum y)
  in
  let a7 =
    T.(
      tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
      @-> returns
            (pair
               (pair tensor (pair tensor tensor))
               (pair tensor (pair tensor tensor))))
  and a4 =
    T.(
      tensor @-> tensor @-> tensor @-> tensor
      @-> returns (pair tensor (pair tensor tensor)))
  in
  {
    jit_jvp =
      Rune.jit a7 (fun c0 xs w c1 t0 tx tw ->
          Rune.jvp (triple ()) (triple ()) (scanned c1)
            (c0, (xs, w))
            (t0, (tx, tw)));
    jit_grad =
      Rune.jit a4 (fun c0 xs w c1 ->
          Rune.grad (triple ()) (objective (scanned c1)) (c0, (xs, w)));
    jitted = Rune.jit a4 (fun c0 xs w c1 -> scanned c1 (c0, (xs, w)));
  }

(* A compiled loop gives the fold's bits where its step's functions are exact
   (Rune.jit's classes) and sum no terms along an axis. The compiled laws draw
   one of a few rule programs, each compiled once, and the elements of its
   operands and tangents, all on device 0. *)
type rule_form =
  | Rule_form : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      g : Expr.t;
      k : Expr.t;
      h : Expr.t;
      free : bool;
      views : Operand.view array;  (** Of [c0], [c1], [xs], [w]. *)
      tviews : Operand.view array;  (** Of the tangents. *)
      calls : 's calls Lazy.t;
      example : (Operand.t array * Operand.t array) option;
          (** Its example's operands and tangents; the pool's if none. *)
    }
      -> rule_form

let rule_form ?example (type s) (dt : (float, s) Nx.dtype) s n ~free g k h views
    tviews =
  let x e = unsummed (exact e) in
  let g = x g and k = x k and h = x h in
  let calls = lazy (rule_calls ~free dt s n g k h) in
  Rule_form
    {
      dt;
      s;
      n;
      g;
      k;
      h;
      free;
      views = Array.of_list views;
      tviews = Array.of_list tviews;
      calls;
      example;
    }

let rule_forms =
  let f32 = Nx.float32 and f64 = Nx.float64 in
  let open Operand in
  let plain values =
    { view = Plain; values = Array.map (fun v -> F v) values }
  in
  [|
    rule_form f32 [| 2 |] 2 ~free:false
      (Bin (Add, X, Un (Sqrt, Un (Abs, Y))))
      (Bin (Mul, X, Un (Recip, Y)))
      (Bin (Sub, X, Un (Square, Y)))
      [ Plain; Flipped; Plain; Strided ]
      [ Plain; Plain; Plain ];
    rule_form f64 [||] 0 ~free:true
      (Un (Neg, Un (Sin, X)))
      Y
      (Bin (Minimum, X, Un (Exp, X)))
      [ Plain; Plain; Plain; Plain ]
      [ Plain; Plain; Plain ];
    (* [c1]'s step reads no [c0]: it gains no tangent. *)
    rule_form f32 [| 2; 3 |] 5 ~free:true
      (Bin (Maximum, X, Un (Abs, Y)))
      (Un (Neg, Un (Tanh, X)))
      (Bin (Mul, X, Un (Log, X)))
      [ Permuted; Plain; Broadcast; Plain ]
      [ Plain; Flipped; Plain ];
    rule_form f64 [| 3 |] 1 ~free:false
      (Bin (Where_less, X, Y))
      (Bin (Div, X, K (F 2.)))
      (Un (Flip 0, Un (Sigmoid, X)))
      [ Offset 1; Plain; Plain; Flipped ]
      [ Plain; Plain; Offset 2 ];
    rule_form f32 [| 0; 2 |] 2 ~free:false
      (Un (Sum 1, X))
      (Bin (Pow, Y, K (F 2.)))
      (Un (Max 1, Y))
      [ Plain; Plain; Plain; Plain ]
      [ Plain; Plain; Plain ];
    (* A step whose [c0] reads nothing. *)
    rule_form f64 [| 2; 2 |] 2 ~free:true (K (F 0.5))
      (Bin (Add, X, Un (Mean 1, Y)))
      Y
      [ Plain; Strided; Plain; Plain ]
      [ Plain; Plain; Plain ];
    (* A case whose compiled transpose tolk declines to link, so that the call
       evaluates over its arguments, a cotangent of every set among them. *)
    rule_form f32 [| 2 |] 1 ~free:false Y
      (Un (Neg, Y))
      (Un
         ( Cumsum 0,
           Bin
             ( Add,
               Bin
                 ( Add,
                   Y,
                   Bin (Add, Bin (Mul, X, K (F 0.)), Bin (Add, Y, K (F 0.))) ),
               Un (Cumsum 0, Un (Neg, Bin (Add, Y, X))) ) ))
      [ Plain; Plain; Plain; Plain ]
      [ Plain; Plain; Plain ]
      ~example:
        ( [|
            plain [| 0.5; -1. |];
            plain [| 2.; 1. |];
            plain [| 0.25; 3. |];
            plain [| 1.5; -2. |];
          |],
          [| plain [| 1.; 1. |]; plain [| 1.; 1. |]; plain [| 1.; 1. |] |] );
  |]

let rule_shapes (Rule_form f) =
  let rows = Array.append [| f.n |] f.s in
  ([| f.s; f.s; rows; f.s |], [| f.s; rows; f.s |])

(* The rule case of a form and its operands and tangents, all on device 0. *)
let rule_case (Rule_form f) ops tans =
  Case
    {
      dt = f.dt;
      s = f.s;
      n = f.n;
      g = f.g;
      k = f.k;
      h = f.h;
      ops;
      tans;
      at = Array.make 4 (Dev 0);
      free = f.free;
    }

let pp_rule_form_case ppf (i, ops, tans) =
  pp_case ppf (rule_case rule_forms.(i) ops tans)

let rule_form_cases =
  let open Gen in
  (let* i = int_range 0 (Array.length rule_forms - 1) in
   let (Rule_form f) = rule_forms.(i) in
   let os, ts = rule_shapes rule_forms.(i) in
   let draw views shapes =
     map Array.of_list
       (all
          (List.init (Array.length views) (fun k ->
               Operand.draw_as views.(k) shapes.(k))))
   in
   let+ ops = draw f.views os and+ tans = draw f.tviews ts in
   (i, ops, tans))
  |> with_pp pp_rule_form_case

let rule_form_examples =
  List.init (Array.length rule_forms) (fun i ->
      let (Rule_form f) = rule_forms.(i) in
      match f.example with
      | Some (ops, tans) -> (i, ops, tans)
      | None ->
          let os, ts = rule_shapes rule_forms.(i) in
          let of_pool views shapes start =
            Array.init (Array.length views) (fun k ->
                Operand.of_pool views.(k) shapes.(k) (start + (5 * k)))
          in
          (i, of_pool f.views os i, of_pool f.tviews ts (i + 3)))

let law_jvp_at (type s) ?(calls : s calls option) (dt : (float, s) Nx.dtype) s n
    g k h ~free ops tans at =
  let case = Case { dt; s; n; g; k; h; ops; tans; at; free } in
  covers_at ~compiled:(Option.is_some calls) case;
  let o = operands dt s n ops at in
  let c0 = o.(0) and c1 = o.(1) and xs = o.(2) and w = o.(3) in
  let t = tangents dt s n tans at in
  let scanned, folded, from = functions ~free dt s n g k h c1 in
  let jvp f = Rune.jvp (triple ()) (triple ()) f (c0, (xs, w)) t in
  let both (y, t) = (bits3 y, bits3 t) in
  (* Where [c1] gains a tangent at the first step, the scan's starts from a
     zero: the fold's is a zero from the start. *)
  cover "a carry with no tangent" (not (gains case));
  let expected =
    let p = T.(pair tensor (pair tensor (pair tensor tensor))) in
    outcome (fun () ->
        if not (gains case) then both (jvp folded)
        else
          let y, (_, t) =
            Rune.jvp p p
              (fun (c1, x) -> (c1, from c1 x))
              (c1, (c0, (xs, w)))
              (Nx.full_at (Nx.placement c1) dt s (-0.), t)
          in
          both (snd y, t))
  in
  refused ~compiled:(Option.is_some calls) expected;
  (* A carry whose step reads nothing keeps a zero tangent where the fold's has
     none. *)
  let l = if constant g then lenient ~nan:true else bits_t in
  let tt = outcome_t' (Testable.pair t3 (Testable.triple l l l)) in
  equal ~msg:"eager" tt expected (outcome (fun () -> both (jvp scanned)));
  match calls with
  | None -> ()
  | Some calls ->
      let t0, (tx, tw) = t in
      equal ~msg:"jit of jvp" tt expected
        (compiled ~rows:n (fun () ->
             outcome (fun () -> both (calls.jit_jvp c0 xs w c1 t0 tx tw))));
      equal ~msg:"jvp of jit" tt expected
        (compiled ~rows:n (fun () ->
             outcome (fun () ->
                 both
                   (Rune.jvp (triple ()) (triple ())
                      (fun (a, (b, c)) -> calls.jitted a b c c1)
                      (c0, (xs, w))
                      t))))

let law_jvp (Case c) =
  law_jvp_at c.dt c.s c.n c.g c.k c.h ~free:c.free c.ops c.tans c.at

let law_jvp_compiled (i, ops, tans) =
  let (Rule_form f) = rule_forms.(i) in
  law_jvp_at ~calls:(Lazy.force f.calls) f.dt f.s f.n f.g f.k f.h ~free:f.free
    ops tans (Array.make 4 (Dev 0))

let law_grad_at (type s) ?(calls : s calls option) (dt : (float, s) Nx.dtype) s
    n g k h ~free ops tans at =
  let case = Case { dt; s; n; g; k; h; ops; tans; at; free } in
  covers_at ~compiled:(Option.is_some calls) case;
  let o = operands dt s n ops at in
  let c0 = o.(0) and c1 = o.(1) and xs = o.(2) and w = o.(3) in
  let scanned, folded, _ = functions ~free dt s n g k h c1 in
  let objective f p =
    let a, (b, y) = f p in
    Nx.add (Nx.add (Nx.sum a) (Nx.sum b)) (Nx.sum y)
  in
  let grad f =
    outcome (fun () ->
        bits3 (Rune.grad (triple ()) (objective f) (c0, (xs, w))))
  in
  let expected = grad folded in
  refused ~compiled:(Option.is_some calls) expected;
  (* [c1]'s cotangent is a zero where the step reads no [c1]. *)
  let l = lenient ~nan:(unread case) in
  let tt = outcome_t' (Testable.triple l l l) in
  equal ~msg:"eager" tt expected (grad scanned);
  match calls with
  | None -> ()
  | Some calls ->
      equal ~msg:"jit of grad" tt expected
        (compiled ~rows:n (fun () ->
             outcome (fun () -> bits3 (calls.jit_grad c0 xs w c1))));
      equal ~msg:"grad of jit" tt expected
        (compiled ~rows:n (fun () ->
             grad (fun (a, (b, c)) -> calls.jitted a b c c1)))

let law_grad (Case c) =
  law_grad_at c.dt c.s c.n c.g c.k c.h ~free:c.free c.ops c.tans c.at

let law_grad_compiled (i, ops, tans) =
  let (Rule_form f) = rule_forms.(i) in
  law_grad_at ~calls:(Lazy.force f.calls) f.dt f.s f.n f.g f.k f.h ~free:f.free
    ops tans (Array.make 4 (Dev 0))

(* Maps: one of [c0], [xs] and [w] has lanes, the others are captured. *)
type mapped = Carry | Rows | Capture

let pp_mapped ppf m =
  Format.pp_print_string ppf
    (match m with Carry -> "carry" | Rows -> "rows" | Capture -> "capture")

let map_cases =
  Gen.(
    pair rule_cases (pair (of_list [ Carry; Rows; Capture ]) (of_list [ 1; 3 ])))
  |> Gen.with_pp (fun ppf (c, (m, l)) ->
      Format.fprintf ppf "%a, %d lanes of the %a" pp_case c l pp_mapped m)

(* The function of the mapped operand [v] a map applies: the scan's outputs,
   flattened, of [v] in [m]'s place. *)
let mapped_at scanned m (c0, xs, w) v =
  let flat p =
    let a, (b, y) = scanned p in
    Nx.concatenate ~axis:0
      [ Nx.reshape [| -1 |] a; Nx.reshape [| -1 |] b; Nx.reshape [| -1 |] y ]
  in
  match m with
  | Carry -> flat (v, (xs, w))
  | Rows -> flat (c0, (v, w))
  | Capture -> flat (c0, (xs, v))

(* A map form's compiled calls of the lanes [batch], [c0], [xs], [w] and [c1]:
   jit of vmap, and the function a map applies, compiled. *)
type 's map_calls = {
  jit_vmap : 's dt -> 's dt -> 's dt -> 's dt -> 's dt -> 's dt;
  at_jitted : 's dt -> 's dt -> 's dt -> 's dt -> 's dt -> 's dt;
}

type map_form =
  | Map_form : {
      rule : int;  (** Its rule form's position. *)
      m : mapped;
      lanes : int;
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      g : Expr.t;
      k : Expr.t;
      h : Expr.t;
      free : bool;
      calls : 's map_calls Lazy.t;
    }
      -> map_form

let map_form rule m lanes =
  let (Rule_form f) = rule_forms.(rule) in
  let s5 =
    T.(tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
  in
  let calls =
    lazy
      (let at v c0 xs w c1 =
         let scanned, _, _ =
           functions ~free:f.free f.dt f.s f.n f.g f.k f.h c1
         in
         mapped_at scanned m (c0, xs, w) v
       in
       {
         jit_vmap =
           Rune.jit s5 (fun batch c0 xs w c1 ->
               Rune.vmap' (fun v -> at v c0 xs w c1) batch);
         at_jitted = Rune.jit s5 at;
       })
  in
  Map_form
    {
      rule;
      m;
      lanes;
      dt = f.dt;
      s = f.s;
      n = f.n;
      g = f.g;
      k = f.k;
      h = f.h;
      free = f.free;
      calls;
    }

let map_forms =
  [|
    map_form 0 Carry 3;
    map_form 1 Rows 1;
    map_form 2 Capture 3;
    map_form 3 Carry 1;
    map_form 4 Rows 3;
    map_form 5 Capture 1;
  |]

let law_vmap_at (type s) ?(calls : s map_calls option)
    (dt : (float, s) Nx.dtype) s n g k h ~free ops tans at (m, lanes) =
  let case = Case { dt; s; n; g; k; h; ops; tans; at; free } in
  covers_at ~compiled:(Option.is_some calls) case;
  cover "lanes in the carry" (m = Carry);
  let o = operands dt s n ops at in
  let c0 = o.(0) and c1 = o.(1) and xs = o.(2) and w = o.(3) in
  let scanned, folded, _ = functions ~free dt s n g k h c1 in
  (* Lane [l] scales the mapped operand by [l + 1]. *)
  let pick = function Carry -> c0 | Rows -> xs | Capture -> w in
  let x = pick m in
  let batch =
    Nx.stack ~axis:0
      (List.init lanes (fun l -> Nx.mul_s x (Float.of_int (l + 1))))
  in
  let one_by_one f =
    Nx.stack ~axis:0
      (List.init lanes (fun l -> mapped_at f m (c0, xs, w) (Nx.get [ l ] batch)))
  in
  let expected = outcome (fun () -> bits (one_by_one folded)) in
  refused ~compiled:(Option.is_some calls) expected;
  let tt = outcome_t' bits_t in
  equal ~msg:"eager" tt expected
    (outcome (fun () ->
         bits (Rune.vmap' (mapped_at scanned m (c0, xs, w)) batch)));
  match calls with
  | None -> ()
  | Some calls ->
      equal ~msg:"jit of vmap" tt expected
        (compiled ~rows:n (fun () ->
             outcome (fun () -> bits (calls.jit_vmap batch c0 xs w c1))));
      equal ~msg:"vmap of jit" tt expected
        (compiled ~rows:n (fun () ->
             outcome (fun () ->
                 bits (Rune.vmap' (fun v -> calls.at_jitted v c0 xs w c1) batch))))

let law_vmap (Case c, m) =
  law_vmap_at c.dt c.s c.n c.g c.k c.h ~free:c.free c.ops c.tans c.at m

let map_form_cases =
  let open Gen in
  (let* j = int_range 0 (Array.length map_forms - 1) in
   let (Map_form mf) = map_forms.(j) in
   let (Rule_form f) = rule_forms.(mf.rule) in
   let os, ts = rule_shapes rule_forms.(mf.rule) in
   let draw views shapes =
     map Array.of_list
       (all
          (List.init (Array.length views) (fun k ->
               Operand.draw_as views.(k) shapes.(k))))
   in
   let+ ops = draw f.views os and+ tans = draw f.tviews ts in
   (j, ops, tans))
  |> with_pp (fun ppf (j, ops, tans) ->
      let (Map_form mf) = map_forms.(j) in
      Format.fprintf ppf "%a, %d lanes of the %a" pp_rule_form_case
        (mf.rule, ops, tans) mf.lanes pp_mapped mf.m)

let map_form_examples =
  List.init (Array.length map_forms) (fun j ->
      let (Map_form mf) = map_forms.(j) in
      let _, ops, tans = List.nth rule_form_examples mf.rule in
      (j, ops, tans))

let law_vmap_compiled (j, ops, tans) =
  let (Map_form f) = map_forms.(j) in
  law_vmap_at ~calls:(Lazy.force f.calls) f.dt f.s f.n f.g f.k f.h ~free:f.free
    ops tans (Array.make 4 (Dev 0)) (f.m, f.lanes)

(* Compositions: a scan whose step scans, under jvp, grad and a map, and second
   orders through a scan. Their zeros are a loop's wherever a step reads no
   carry, so values compare leniently. *)
(* [v] within [-2, 2], a NaN as [0.5]. *)
let moderate : Operand.value -> float = function
  | Least -> -2.
  | Greatest -> 2.
  | F v | C (v, _) ->
      if Float.is_nan v then 0.5 else Float.min 2. (Float.max (-2.) v)

(* [e] with every partial derivative finite at finite operands: exp, sqrt, log,
   reciprocal, division and power replaced by smooth functions, a constant
   within [-2, 2]. *)
let rec smoothed : Expr.t -> Expr.t = function
  | (X | Y) as e -> e
  | K v -> K (F (moderate v))
  | Un (Exp, e) -> Un (Sin, smoothed e)
  | Un (Sqrt, e) -> Un (Tanh, smoothed e)
  | Un ((Log | Recip), e) -> Un (Neg, smoothed e)
  | Un (u, e) -> Un (u, smoothed e)
  | Bin ((Div | Pow), e, e') -> Bin (Mul, smoothed e, smoothed e')
  | Bin (b, e, e') -> Bin (b, smoothed e, smoothed e')

(* An operand's values within [-2, 2], a NaN as [0.5]. *)
let moderated o =
  {
    o with
    Operand.values =
      Array.map (fun v -> Operand.F (moderate v)) o.Operand.values;
  }

(* The majorant of a {!smoothed} [e]: over operands [t >= |x|], its value and
   its partial derivatives of the first two orders are non-negative and at least
   the sums of magnitudes of the terms rune's rules compute [e]'s with at [x].
   Negation and [abs] keep their operand, a difference and the selections become
   sums, and a running maximum a sum. Sin, whose rules read cos and sin, each at
   most 1, becomes [1 + t + t^2 / 2]. Tanh's tangent is [(t + t y) (1 - y)],
   terms of at most [4 |t|], its second order at most [16 |t|], and sigmoid's
   composition is within the same: both become [1 + 4 t + 8 t^2]. *)
let quadratic a b t =
  Bin
    ( Add,
      K (F 1.),
      Bin (Add, Bin (Mul, K (F a), t), Bin (Mul, K (F b), Un (Square, t))) )

let rec majorant : Expr.t -> Expr.t = function
  | (X | Y) as e -> e
  | K v -> K (F (Float.abs (moderate v)))
  | Un ((Neg | Abs), e) -> majorant e
  | Un (Sin, e) -> quadratic 1. 0.5 (majorant e)
  | Un ((Tanh | Sigmoid), e) -> quadratic 4. 8. (majorant e)
  | Un (Max a, e) -> Un (Sum a, majorant e)
  | Un (((Square | Cumsum _ | Flip _ | Sum _ | Mean _) as u), e) ->
      Un (u, majorant e)
  | Bin ((Sub | Maximum | Minimum | Where_less | Add), e, e') ->
      Bin (Add, majorant e, majorant e')
  | Bin (Mul, e, e') -> Bin (Mul, majorant e, majorant e')
  | Un ((Exp | Sqrt | Log | Recip), _) | Bin ((Div | Pow), _, _) ->
      invalid_arg "majorant: not smoothed"

let law_compose (Case c as case) =
  rule_covers case;
  let o = operands c.dt c.s c.n c.ops c.at in
  let c0 = o.(0) and c1 = o.(1) and xs = o.(2) and w = o.(3) in
  let x = (c0, (xs, w)) in
  let rows = Array.append [| c.n |] c.s in
  let t = tangents c.dt c.s c.n c.tans c.at in
  let p = triple () in
  let objective f p =
    let a, (b, y) = f p in
    Nx.add (Nx.add (Nx.sum a) (Nx.sum b)) (Nx.sum y)
  in
  let check msg cmp (scanned, folded) g =
    equal ~msg
      (outcome_t' (Testable.triple cmp cmp cmp))
      (outcome (fun () -> bits3 (g folded)))
      (outcome (fun () -> bits3 (g scanned)))
  in
  let nested_s, nested_f, nested_from =
    functions ~nested:true ~free:c.free c.dt c.s c.n c.g c.k c.h c1
  in
  let nested = (nested_s, nested_f) in
  let ps, pf, _ = functions ~free:c.free c.dt c.s c.n c.g c.k c.h c1 in
  let plain = (ps, pf) in
  (* jvp of a scan whose step scans, against its fold's from a zero tangent of
     [c1] where it gains one, as [law_jvp]. *)
  let jl = if constant c.g then lenient ~nan:true else bits_t in
  let reference =
    outcome (fun () ->
        if not (gains case) then bits3 (snd (Rune.jvp p p nested_f x t))
        else
          let q = T.(pair tensor (pair tensor (pair tensor tensor))) in
          let _, (_, t) =
            Rune.jvp q q
              (fun (c1, x) -> (c1, nested_from c1 x))
              (c1, x)
              (Nx.full_at (Nx.placement c1) c.dt c.s (-0.), t)
          in
          bits3 t)
  in
  equal ~msg:"jvp of a nested scan"
    (outcome_t' (Testable.triple jl jl jl))
    reference
    (outcome (fun () -> bits3 (snd (Rune.jvp p p nested_s x t))));
  let l = lenient ~nan:(unread case) in
  check "grad of a nested scan" l nested (fun f -> Rune.grad p (objective f) x);
  let lanes f =
    let batch = Nx.stack [ c0; Nx.neg c0 ] in
    let y =
      Rune.vmap'
        (fun c0 ->
          let a, (b, y) = f (c0, (xs, w)) in
          Nx.concatenate ~axis:0
            [
              Nx.reshape [| -1 |] a;
              Nx.reshape [| -1 |] b;
              Nx.reshape [| -1 |] y;
            ])
        batch
    in
    (y, (y, y))
  in
  check "vmap of a nested scan" bits_t nested lanes;
  let sq f x =
    let a, (b, y) = Rune.grad (triple ()) (objective f) x in
    Nx.add
      (Nx.add (Nx.sum (Nx.mul a a)) (Nx.sum (Nx.mul b b)))
      (Nx.sum (Nx.mul y y))
  in
  (* Second orders over the case's functions smoothed and operands within [-2,
     2], at float64. The scan and the fold compute the same forward values and
     first-order cotangents, then a second derivation linear in them whose sums
     they associate differently: the loops' captures, and reductions nx
     associates by the shape it reads. Such a value is a sum of terms, each a
     product of factors both compute alike, and each within γ(R) of exact
     barring underflow, R the roundings on its path; so the two are within
     [2γ(R) Σ|terms|], and [(1 + γ(R))] more for the factors' own roundings. The
     same derivation over {!majorant} functions and the operands' and tangents'
     magnitudes gives at least Σ|terms| per element. R counts the roundings of a
     path: through the derivation's four passes, each of [n + 2] steps of 3
     operations per expression node and per term of a reduction, broadcast or
     sum. At float32 the majorant's growth through a carry leaves the bound past
     the values, so second orders run at float64 only. *)
  let f64 = Nx.float64 in
  let o2 = operands f64 c.s c.n (Array.map moderated c.ops) c.at in
  let x2 = (o2.(0), (o2.(2), o2.(3))) in
  let t2 =
    let m k j sh = put c.at.(j) f64 sh (moderated c.tans.(k)) in
    (m 0 0 c.s, (m 1 2 rows, m 2 3 c.s))
  in
  let s2, f2, _ =
    functions ~free:c.free f64 c.s c.n (smoothed c.g) (smoothed c.k)
      (smoothed c.h) o2.(1)
  in
  let mag x = Nx.abs x in
  let xm = (mag o2.(0), (mag o2.(2), mag o2.(3))) in
  let tm = (mag (fst t2), (mag (fst (snd t2)), mag (snd (snd t2)))) in
  let _, fm, _ =
    let m e = majorant (smoothed e) in
    functions ~free:c.free f64 c.s c.n (m c.g) (m c.k) (m c.h) (mag o2.(1))
  in
  let roundings =
    let rec count (e : Expr.t) =
      match e with
      | X | Y | K _ -> (0, 0)
      | Un (u, e) ->
          let n, r = count e in
          let r' =
            match u with Cumsum _ | Sum _ | Max _ | Mean _ -> 1 | _ -> 0
          in
          (n + 1, r + r')
      | Bin (_, e, e') ->
          let n, r = count e and n', r' = count e' in
          (n + n' + 1, r + r')
    in
    let nodes, reductions =
      List.fold_left
        (fun (n, r) e ->
          let n', r' = count e in
          (n + n', r + r'))
        (6, 4) [ c.g; c.k; c.h ]
    in
    let terms = max 2 (max c.n (Operand.numel c.s)) in
    Float.of_int (4 * (c.n + 2) * 3 * (nodes + (reductions * terms)))
  in
  let gamma =
    let ru = roundings *. 0x1p-53 in
    if ru >= 1. then Float.infinity else ru /. (1. -. ru)
  in
  (* Within [2γ(R)] of the bound [(a', b', c')]'s value at each element. *)
  let summed (a', b', c') =
    let near (s, x) (s', y) (_, m) =
      let ok = ref (s = s') in
      Array.iteri
        (fun i x ->
          let x = Int64.float_of_bits x and y = Int64.float_of_bits y.(i) in
          let m = Int64.float_of_bits m.(i) in
          let tol = 2. *. gamma *. (1. +. gamma) *. m in
          ok := !ok && (x = y || Float.abs (x -. y) <= tol))
        x;
      !ok
    in
    Testable.make ~pp:(Testable.pp t3) ~equal:(fun (a, b, c) (a2, b2, c2) ->
        near a a2 a' && near b b2 b' && near c c2 c')
  in
  (* Where the fold's second derivative is finite: an infinity there meets a
     zero the loop holds, as at first order. *)
  let finite (_, a) =
    Array.for_all (fun x -> Float.is_finite (Int64.float_of_bits x)) a
  in
  (* The bound holds barring underflow, which reaches values the law cannot see:
     a case is left out where one it sees, the fold's outputs, first-order
     cotangents or second orders, lies below [2^-900] but for a zero. *)
  let clear (_, a) =
    Array.for_all
      (fun x ->
        let v = Float.abs (Int64.float_of_bits x) in
        v = 0. || v >= 0x1p-900)
      a
  in
  let seen =
    outcome (fun () ->
        let a, (b, c) = f2 x2
        and d, (e, f) = Rune.grad (triple ()) (objective f2) x2 in
        List.map bits [ a; b; c; d; e; f ])
  in
  let near_underflow =
    match seen with
    | Value vs -> not (List.for_all clear vs)
    | Raised _ -> false
  in
  (* The second orders reach the functions whose second derivatives take either
     sign, and negative values and [-0.] among the operands. *)
  let reaches msg =
    let rec has p (e : Expr.t) =
      p e
      ||
      match e with
      | X | Y | K _ -> false
      | Un (_, e) -> has p e
      | Bin (_, e, e') -> has p e || has p e'
    in
    let fs = [ smoothed c.g; smoothed c.k; smoothed c.h ] in
    let through label u =
      cover
        (msg ^ " through " ^ label)
        (List.exists (has (function Un (v, _) -> v = u | _ -> false)) fs)
    in
    through "sin" Sin;
    through "tanh" Tanh;
    through "sigmoid" Sigmoid;
    through "abs" Abs;
    let leaves =
      let a, (b, c') = x2 and t, (t', t'') = t2 in
      List.concat_map
        (fun x -> Array.to_list (Array.map Int64.float_of_bits (snd (bits x))))
        [ a; b; c'; o2.(1); t; t'; t'' ]
    in
    cover
      (msg ^ " of a negative operand")
      (List.exists (fun v -> v < 0.) leaves);
    cover
      (msg ^ " of a -0. operand")
      (List.exists (fun v -> v = 0. && Float.sign_bit v) leaves)
  in
  (* [second msg fold scan bound] compares [scan] with [fold] within [bound]'s
     per element, where both [fold] and [bound] are finite. *)
  let second msg fold scan bound =
    let expected = outcome (fun () -> bits3 (fold ())) in
    match (expected, outcome (fun () -> bits3 (bound ()))) with
    | Value ((a, b, c) as e), Value ((a', b', c') as m)
      when List.for_all finite [ a; b; c; a'; b'; c' ]
           && List.for_all clear [ a; b; c ]
           && not near_underflow ->
        cover ("a bounded " ^ msg) true;
        reaches msg;
        equal ~msg
          (outcome_t' (summed m))
          (Value e)
          (outcome (fun () -> bits3 (scan ())))
    | _ -> cover ("a bounded " ^ msg) false
  in
  let gg f x () = Rune.grad (triple ()) (sq f) x in
  second "grad of grad" (gg f2 x2) (gg s2 x2) (gg fm xm);
  let jg f x t () =
    let q = triple () in
    snd (Rune.jvp q q (Rune.grad q (objective f)) x t)
  in
  second "jvp of grad" (jg f2 x2 t2) (jg s2 x2 t2) (jg fm xm tm);
  let per_lane f =
    let batch = Nx.stack [ c0; Nx.mul_s c0 2. ] in
    let g =
      Rune.vmap' (fun c0 -> fst (Rune.grad p (objective f) (c0, (xs, w)))) batch
    in
    (g, (g, g))
  in
  check "vmap of grad" l plain per_lane

(* Compiled loops at the edges a program's loops meet *)

let on0 x = Nx.place (Nx.Placement.device Two.v (Nx_support.memory 0)) x

(* [f x] compiled, with no call evaluated, against [f x] eagerly. *)
let compiles ~msg f x =
  let expected = bits (f x) in
  let before = Rune.evaluations () in
  let got = bits (Rune.jit' f x) in
  Compiled.here ();
  equal ~msg:(msg ^ ": no call evaluated") int before (Rune.evaluations ());
  equal ~msg bits_t expected got

(* A scan of [no] rows whose step scans [ni] rows, the inner step reading the
   outer carry. Small dyadic values keep every sum exact in any order. *)
let nested xs =
  let outer c r =
    let inner d q = (Nx.add (Nx.add d (Nx.mul_s c 0.5)) q, Nx.neg d) in
    let c', ys = Rune.scan' inner ~init:c r in
    (c', Nx.sum ~axes:[ 0 ] ys)
  in
  let init = Nx.mul_s (Nx.get [ 0; 0 ] xs) 0.5 in
  let c, ys = Rune.scan' outer ~init xs in
  Nx.concatenate ~axis:0 [ c; Nx.reshape [| -1 |] ys ]

let test_nested_compiled () =
  Compiled.here ();
  List.iter
    (fun (no, ni) ->
      let msg = Printf.sprintf "%d rows of %d" no ni in
      let k = no * ni * 2 in
      let xs =
        on0
          (Nx.create f32 [| no; ni; 2 |]
             (Array.init k (fun i -> [| 0.5; -1.; 2.; 1. |].(i mod 4))))
      in
      compiles ~msg nested xs;
      compiles ~msg:(msg ^ ", grad")
        (Rune.grad' (fun x -> Nx.sum (nested x)))
        xs;
      equal ~msg:(msg ^ ", grad of jit") bits_t
        (bits (Rune.grad' (fun x -> Nx.sum (nested x)) xs))
        (bits (Rune.grad' (fun x -> Nx.sum (Rune.jit' nested x)) xs));
      compiles ~msg:(msg ^ ", vmap") (Rune.vmap' nested)
        (Nx.stack [ xs; Nx.neg xs ]))
    [ (1, 1); (1, 3); (3, 1); (3, 4) ]

(* Eight scans in a chain of twenty rows each, each step reading the result
   of the scan before it: compiled, each runs once, where running every scan
   before it again in each of its trips takes time exponential in the chain's
   length. Integers keep every value exact. *)
let chained x =
  let rows = Nx.broadcast_to [| 20; 4 |] x in
  let link y _ =
    fst (Rune.scan' ~init:y (fun c q -> (Nx.add (Nx.add c q) y, c)) rows)
  in
  List.fold_left link x (List.init 8 Fun.id)

let test_chained () =
  Compiled.here ();
  let x = on0 (Nx.create Nx.float64 [| 4 |] [| 1.; -2.; 0.; 3. |]) in
  compiles ~msg:"chain" chained x;
  compiles ~msg:"chain, grad" (Rune.grad' (fun x -> Nx.sum (chained x))) x

(* Three carries that rotate, each step adding its row to the one that wraps. *)
let test_cycle () =
  Compiled.here ();
  let ts = T.(pair tensor (pair tensor tensor)) in
  let f xs =
    let a, (b, c) =
      fst
        (Rune.scan ts T.tensor T.unit
           (fun (a, (b, c)) r -> ((b, (c, Nx.add a r)), ()))
           ~init:(Nx.get [ 0 ] xs, (Nx.get [ 1 ] xs, Nx.get [ 2 ] xs))
           xs)
    in
    Nx.concatenate ~axis:0 [ a; b; c ]
  in
  compiles ~msg:"rotated" f
    (on0 (Nx.create f32 [| 5; 2 |] (Array.init 10 Float.of_int)))

(* Rows the step's program computes from constants: [8] int32 rows of 1 to 8 sum
   to 36; [8; 5] float32 rows of [0, 40). *)
let test_constant_rows () =
  Compiled.here ();
  let sum_rows (type v s) (dt : (v, s) Nx.dtype) shape x =
    let rows =
      Nx.place (Nx.placement x) (Nx.arange dt 1 (Operand.numel shape + 1) 1)
    in
    let c, _ =
      Rune.scan'
        (fun c r -> (Nx.add c (Nx.sum r), c))
        ~init:x (Nx.reshape shape rows)
    in
    c
  in
  let x = on0 (Nx.scalar Nx.int32 0l) in
  let c = Rune.jit' (sum_rows Nx.int32 [| 8 |]) x in
  equal ~msg:"int32 rows" (array int32) [| 36l |] (Nx.to_array c);
  compiles ~msg:"[8; 5] rows" (sum_rows f32 [| 8; 5 |]) (on0 (Nx.scalar f32 0.))

(* A step whose output is a constant, or has no element, over 300 rows. *)
let test_constant_outputs () =
  Compiled.here ();
  let xs = on0 (Nx.create f32 [| 300; 2 |] (Array.init 600 Float.of_int)) in
  let scan_with out xs =
    let c, ys =
      Rune.scan' (fun c r -> (Nx.add c r, out c)) ~init:(Nx.get [ 0 ] xs) xs
    in
    Nx.concatenate ~axis:0 [ c; Nx.reshape [| -1 |] ys ]
  in
  compiles ~msg:"a constant output"
    (scan_with (fun c -> Nx.zeros_at (Nx.placement c) f32 [||]))
    xs;
  compiles ~msg:"an empty output"
    (scan_with (fun c -> Nx.zeros_at (Nx.placement c) f32 [| 0 |]))
    xs

(* A step that takes its carry's elements at constant indices. *)
let test_constant_take () =
  Compiled.here ();
  let f xs =
    fst
      (Rune.scan'
         (fun c r ->
           let i =
             Nx.place (Nx.placement c)
               (Nx.create Nx.int64 [| 3 |] [| 2L; 0L; 1L |])
           in
           (Nx.add (Nx.take ~axis:0 i c) r, c))
         ~init:(Nx.get [ 0 ] xs) xs)
  in
  compiles ~msg:"take" f
    (on0 (Nx.create f32 [| 4; 3 |] (Array.init 12 Float.of_int)))

(* A scan whose next carry is the carry plus the gradient of a stack read by
   regions, or a descent over the stack, gives eager's bits compiled: where
   the regions leave rows of the carry, one of them [-0.], where they
   overlap, and where each row's gradient reads another row of the carry. *)
let test_stacked_carry () =
  Compiled.here ();
  let w =
    on0 (Nx.create f32 [| 4; 2 |] [| 0.5; -1.; 2.; 0.25; -0.5; 1.; 3.; -2. |])
  in
  let xs = on0 (Nx.create f32 [| 3; 2 |] [| 1.; -2.; 0.5; 3.; -1.; 2. |]) in
  let carry =
    on0 (Nx.create f32 [| 4; 2 |] [| 1.; 1.; -0.; -0.; 1.; 1.; -0.; 5. |])
  in
  let term r x = Nx.sum (Nx.mul r x) in
  let rows w x =
    Nx.add (term (Nx.get [ 0 ] w) x) (term (Nx.get [ 2 ] w) (Nx.mul x x))
  in
  let spans w x =
    let span lo hi = Nx.slice [ R (lo, hi) ] w in
    Nx.add (term (span 0 2) x) (term (span 1 3) (Nx.mul x x))
  in
  let across w x = term (Nx.mul (Nx.get [ 0 ] w) (Nx.get [ 2 ] w)) x in
  let summed loss xs =
    fst
      (Rune.scan'
         (fun c x -> (Nx.add c (Rune.grad' (fun w -> loss w x) w), Nx.sum x))
         ~init:carry xs)
  in
  let descent loss xs =
    fst
      (Rune.scan'
         (fun w x -> (Nx.sub w (Rune.grad' (fun w -> loss w x) w), Nx.sum x))
         ~init:w xs)
  in
  compiles ~msg:"rows that leave rows of the carry" (summed rows) xs;
  compiles ~msg:"spans that overlap" (summed spans) xs;
  compiles ~msg:"a descent whose rows read each other" (descent across) xs;
  compiles ~msg:"a descent over rows" (descent rows) xs

(* A carry with no element beside rows with elements: compiled, and its gradient
   mapped over no lane. *)
let test_empty_carry () =
  Compiled.here ();
  let f xs =
    let c, ys =
      Rune.scan'
        (fun c r -> (Nx.neg c, Nx.add r r))
        ~init:(Nx.zeros_at (Nx.placement xs) f32 [| 0 |])
        xs
    in
    Nx.concatenate ~axis:0 [ c; Nx.reshape [| -1 |] ys ]
  in
  let xs = on0 (Nx.create f32 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |]) in
  compiles ~msg:"an empty carry" f xs;
  let lanes = on0 (Nx.zeros f32 [| 0; 3; 2 |]) in
  let g = Rune.vmap' (Rune.grad' (fun x -> Nx.sum (f x))) in
  equal ~msg:"vmap of grad over no lane" (array int) [| 0; 3; 2 |]
    (Nx.shape (g lanes));
  equal ~msg:"compiled" (array int) [| 0; 3; 2 |] (Nx.shape (Rune.jit' g lanes))

(* Interface *)

(* The scan is one loop of the program, its step's program once whatever the
   number of rows. Compiled, the step is traced once, at the jit's trace, and a
   second call traces nothing, is not evaluated, the compiler declining nothing
   the program holds, and runs no eager kernel. *)
module C = Nx_support.Counting
module Count = (val Nx.devices ~kernels:(module C) [ Nx_support.memory 0 ])

let count (type d) (x : (float, Nx.float32_elt, d) Nx.t) = Nx.place Count.on x

(* The occurrences of [word] in [s]. *)
let occurrences word s =
  let n = String.length word and k = ref 0 in
  for i = 0 to String.length s - n do
    if String.sub s i n = word then incr k
  done;
  !k

let test_staged () =
  Compiled.here ();
  let traces = ref 0 in
  let step c r =
    incr traces;
    (Nx.add c (Nx.mul c r), Nx.mul_s c 2.)
  in
  let rows n =
    count (Nx.reshape [| n; 2 |] (Nx.linspace f32 (-0.01) 0.01 (2 * n)))
  in
  let xs = rows 100 in
  let init = count (v [| 0.5; -0. |]) in
  let f init xs = Rune.scan' step ~init xs in
  let printed xs =
    Format.asprintf "%a" Rune.pp_program
      (Rune.program
         T.(pair tensor tensor)
         T.(pair tensor tensor)
         (fun (a, b) -> f a b)
         (init, xs))
  in
  let short = printed (rows 3) and long = printed xs in
  equal ~msg:"one scan" int 1 (occurrences "scan" long);
  equal ~msg:"its step once" int (occurrences "Map" short)
    (occurrences "Map" long);
  let g = Rune.jit T.(tensor @-> tensor @-> returns (pair tensor tensor)) f in
  traces := 0;
  ignore (g init xs);
  equal ~msg:"one trace" int 1 !traces;
  traces := 0;
  let calls = Rune.evaluations () in
  C.reset ();
  let c, ys = g init xs in
  equal ~msg:"no retrace" int 0 !traces;
  Compiled.here ();
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - calls);
  equal ~msg:"no eager kernel" int 0 (C.calls ());
  let c', ys' = f init xs in
  equal ~msg:"carry" bits_t (bits c') (bits c);
  equal ~msg:"outputs" bits_t (bits ys') (bits ys)

(* A compiled call in a step stays a call, which computes on each row the bits
   it computes on that row outside the loop, over rows in every view and a
   capture. Its function adds to a row a sum of 4096 products by the row's
   sum, whose terms a compiled call and nx.cpu combine in other orders, so
   that its compiled bits differ from eager's. *)
type call =
  | Call : {
      dt : (float, 's) Nx.dtype;
      plain : (float, 's, Nx.host) Nx.t -> (float, 's, Nx.host) Nx.t;
      jitted : (float, 's, Nx.host) Nx.t -> (float, 's, Nx.host) Nx.t;
      s : int array;
      n : int;
      xs : Operand.t;
      c : Operand.t;
    }
      -> call

let spread (type s) (dt : (float, s) Nx.dtype) =
  let v = Nx.cast dt (Nx.square (Nx.linspace Nx.float64 0.1 1.7 4096)) in
  fun (x : (float, s, Nx.host) Nx.t) -> Nx.add x (Nx.sum (Nx.mul v (Nx.sum x)))

let spread32 = spread Nx.float32
let spread64 = spread Nx.float64
let jitted32 = Rune.jit' spread32
let jitted64 = Rune.jit' spread64

(* The law's programs: float64 or float32, a row shape, a number of rows, and
   the views of the rows and the capture, each compiled once; the cases draw the
   elements. Each program runs first as an example. *)
let call_forms =
  let open Operand in
  [|
    (false, [| 2 |], 2, Plain, Plain);
    (true, [| 3; 2 |], 1, Flipped, Strided);
    (false, [| 0; 2 |], 5, Plain, Plain);
    (true, [||], 5, Strided, Plain);
    (* Past one kernel block. *)
    (true, [| 2; 200 |], 2, Broadcast, Flipped);
    (false, [| 2; 3; 2 |], 1, Permuted, Offset 1);
  |]

(* Float64's call where [wide], float32's otherwise. *)
let call_of ~wide s n xs c : call =
  if wide then
    Call { dt = Nx.float64; plain = spread64; jitted = jitted64; s; n; xs; c }
  else
    Call { dt = Nx.float32; plain = spread32; jitted = jitted32; s; n; xs; c }

let call_cases =
  let open Gen in
  (let* i = int_range 0 (Array.length call_forms - 1) in
   let wide, s, n, xv, cv = call_forms.(i) in
   let+ xs = Operand.draw_as xv (Array.append [| n |] s)
   and+ c = Operand.draw_as cv s in
   call_of ~wide s n xs c)
  |> with_pp (fun ppf (Call c) ->
      Format.fprintf ppf "%a %a, %d rows in %a" Nx.pp_dtype c.dt
        Operand.pp_shape c.s c.n Operand.pp_view c.xs.view)

let call_examples =
  List.init (Array.length call_forms) (fun i ->
      let wide, s, n, xv, cv = call_forms.(i) in
      call_of ~wide s n
        (Operand.of_pool xv (Array.append [| n |] s) (2 * i))
        (Operand.of_pool cv s (i + 11)))

let law_call (Call c) =
  cover "a view" (c.xs.view <> Operand.Plain);
  cover "a zero-size row" (Operand.numel c.s = 0);
  let xs = Operand.make c.dt (Array.append [| c.n |] c.s) c.xs in
  let w = Operand.make c.dt c.s c.c in
  (* Each call reads the carry or the row, so that it computes in the step. *)
  let step c' r =
    let y = c.jitted (Nx.maximum c' r) in
    (y, Nx.add y (c.jitted (Nx.maximum w r)))
  in
  let rows = List.init c.n (fun i -> Nx.get [ i ] xs) in
  Compiled.here ();
  cover "a row the call computes apart from eager"
    (List.exists (fun r -> bits (c.jitted r) <> bits (c.plain r)) rows);
  let init = Nx.zeros c.dt c.s in
  let folded, ys = fold step ~init xs in
  let scanned, ys' = Rune.scan' step ~init xs in
  equal ~msg:"carry" bits_t (bits folded) (bits scanned);
  equal ~msg:"outputs" bits_t (bits (Nx.stack ys)) (bits ys')

(* Constants and placements *)

let host x = Nx.place Nx.Host.on x

(* Row 0 of the outputs is the constant [init], the others are placed. *)
let test_constant_row () =
  let c, ys =
    Rune.scan t t t
      (fun c x -> (Nx.add c x, c))
      ~init:(Nx.scalar f32 0.)
      (host (v [| 1.; 2.; 3. |]))
  in
  equal bits_t (bits (Nx.scalar f32 6.)) (bits c);
  equal bits_t (bits (v [| 0.; 1.; 3. |])) (bits ys)

(* A constant addition, then a placed one, to one total in a step. *)
let test_constant_addition () =
  let u = Total.make () in
  let (), total =
    Total.collect u ~init:(Nx.scalar f32 0.) (fun () ->
        ignore
          (Rune.scan t t Nx.Ptree.unit
             (fun c x ->
               Total.add u (Nx.scalar f32 1.);
               Total.add u (Nx.sum x);
               (c, ()))
             ~init:(Nx.scalar f32 0.)
             (host (v [| 1.; 2.; 3. |]))))
  in
  equal bits_t (bits (Nx.scalar f32 9.)) (bits total)

(* Leaves that swap devices of one set bind as traced: one trace. *)
let test_swap () =
  let on k x = Nx.place (Nx.Placement.device Two.v (Nx_support.memory k)) x in
  let traces = ref 0 in
  let (a, b), _ =
    Rune.scan (Nx.Ptree.pair t t) t t
      (fun (a, b) x ->
        incr traces;
        ((b, a), x))
      ~init:(on 0 (Nx.scalar f32 1.), on 1 (Nx.scalar f32 2.))
      (on 0 (v [| 0. |]))
  in
  equal ~msg:"traces" int 1 !traces;
  equal bits_t (bits (Nx.scalar f32 2.)) (bits a);
  equal bits_t (bits (Nx.scalar f32 1.)) (bits b)

let f64 = Nx.float64
let vec xs = Nx.create f64 [| Array.length xs |] xs
let floats = Testable.array Testable.float_exact
let pair = T.(pair tensor tensor)

(* [a' = 2a], [b' = a] from [b = 0], a constant: [b] gains a tangent, lanes and
   a cotangent after the first step, and after three [b = 4 a0]. *)
let doubling x =
  let (_, b), () =
    Rune.scan pair T.tensor T.unit
      (fun (a, _) _ -> ((Nx.mul_s a 2., a), ()))
      ~init:(x, Nx.zeros f64 [| 2 |])
      (Nx.zeros f64 [| 3; 1 |])
  in
  b

let test_gains () =
  let x = vec [| 1.; -2. |] and t = vec [| 0.5; 3. |] in
  let y, dy = Rune.jvp' doubling x t in
  equal ~msg:"primal" floats [| 4.; -8. |] (Nx.to_array y);
  equal ~msg:"tangent" floats [| 2.; 12. |] (Nx.to_array dy);
  equal ~msg:"gradient" floats [| 4.; 4. |]
    (Nx.to_array (Rune.grad' (fun x -> Nx.sum (doubling x)) x));
  let xs = Nx.create f64 [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  equal ~msg:"lanes" floats [| 4.; 8.; 12.; 16. |]
    (Nx.to_array (Rune.vmap' doubling xs))

(* A loop's additions under a transformation are the fold's, from the collect's
   running total; inside a map, each lane's. *)
let test_totals () =
  let t = Total.make () in
  let xs = Nx.create f64 [| 3; 2 |] [| 1e16; 3.; 1.; 5.; 1.; 7. |] in
  let step c x =
    Total.add t (Nx.sum x);
    (Nx.mul c x, ())
  in
  let scanned c =
    Total.add t (Nx.scalar f64 1.);
    Nx.sum (fst (Rune.scan T.tensor T.tensor T.unit step ~init:c xs))
  in
  let folded c =
    Total.add t (Nx.scalar f64 1.);
    Nx.sum (fst (fold step ~init:c xs))
  in
  let total f = snd (Total.collect t ~init:(Nx.scalar f64 0.) f) in
  let c = vec [| 0.5; 2. |] in
  let check msg g =
    equal ~msg bits_t
      (bits (total (fun () -> ignore (g folded))))
      (bits (total (fun () -> ignore (g scanned))))
  in
  check "eager" (fun f -> f c);
  check "jvp" (fun f -> Rune.jvp' f c c);
  check "grad" (fun f -> Rune.grad' f c);
  (* A collect inside a map: each lane's total, chained from its own running
     value. *)
  let lanes f =
    Rune.vmap'
      (fun c ->
        snd
          (Total.collect t ~init:(Nx.scalar f64 0.) (fun () ->
               Total.add t (Nx.sum c);
               ignore (f c))))
      (Nx.create f64 [| 2; 2 |] [| 1e16; 1.; -1e16; 2. |])
  in
  equal ~msg:"inside a map" bits_t (bits (lanes folded)) (bits (lanes scanned))

(* A total inside a differentiated function has the derivative of the additions
   a loop makes, as of those written out; one outside it receives their primals,
   from an iterate too. *)
let test_totals_inside () =
  let t = Total.make () in
  let xs = Nx.create f64 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let step x c r =
    Total.add t (Nx.sum (Nx.mul x r));
    (Nx.add c r, ())
  in
  let inside loop x =
    snd
      (Total.collect t ~init:(Nx.scalar f64 0.) (fun () ->
           Total.add t (Nx.sum (Nx.sin x));
           ignore (loop x)))
  in
  let scanned x = Rune.scan T.tensor T.tensor T.unit (step x) ~init:x xs in
  let folded x = fold (step x) ~init:x xs in
  let x = vec [| 0.5; -1. |] and v = vec [| 1.; 2. |] in
  equal ~msg:"grad" bits_t
    (bits (Rune.grad' (inside folded) x))
    (bits (Rune.grad' (inside scanned) x));
  equal ~msg:"jvp" bits_t
    (bits (snd (Rune.jvp' (inside folded) x v)))
    (bits (snd (Rune.jvp' (inside scanned) x v)));
  let remat x =
    Rune.remat
      T.(tensor @-> returns tensor)
      (fun x ->
        Total.add t (Nx.sum (Nx.mul x x));
        x)
      x
  in
  let written x =
    Total.add t (Nx.sum (Nx.mul x x));
    x
  in
  equal ~msg:"grad of a remat" bits_t
    (bits (Rune.grad' (inside written) x))
    (bits (Rune.grad' (inside remat) x));
  (* An iterate's chain reaches a collect outside the differentiation as its
     primal. *)
  let iterated x =
    Rune.iterate' ~max:5
      ~until:(fun c -> Nx.greater (Nx.max c) (Nx.scalar f64 4.))
      (fun c ->
        Total.add t (Nx.sum c);
        Nx.mul_s c 2.)
      x
  in
  let (), total =
    Total.collect t ~init:(Nx.scalar f64 0.) (fun () ->
        ignore (Rune.jvp' iterated (vec [| 1. |]) (vec [| 1. |])))
  in
  equal ~msg:"an iterate under jvp" bits_t
    (bits (Nx.scalar f64 7.))
    (bits total)

(* A scan whose step runs an iterate over a tracked value is differentiated and
   mapped as its fold. *)
let test_iterate_in_step () =
  let xs = Nx.create f64 [| 2; 1 |] [| 3.; 0.25 |] in
  let step c r =
    let c =
      Rune.iterate' ~max:10
        ~until:(fun c -> Nx.less (Nx.max c) (Nx.scalar f64 1.))
        (fun c -> Nx.mul_s c 0.5)
        (Nx.add c r)
    in
    (c, ())
  in
  let scanned x = fst (Rune.scan T.tensor T.tensor T.unit step ~init:x xs) in
  let folded x = fst (fold step ~init:x xs) in
  let x = vec [| 0.5 |] in
  equal ~msg:"jvp" bits_t
    (bits (snd (Rune.jvp' folded x x)))
    (bits (snd (Rune.jvp' scanned x x)));
  equal ~msg:"grad" bits_t
    (bits (Rune.grad' (fun x -> Nx.sum (folded x)) x))
    (bits (Rune.grad' (fun x -> Nx.sum (scanned x)) x));
  (* Under a map, an iterate whose stop the lanes share: three halvings. *)
  let step c r =
    let c, _ =
      Rune.iterate
        T.(pair tensor tensor)
        ~max:10
        ~until:(fun (_, k) -> Nx.greater_equal k (Nx.scalar f64 3.))
        (fun (c, k) -> (Nx.mul_s c 0.5, Nx.add_s k 1.))
        (Nx.add c r, Nx.scalar f64 0.)
    in
    (c, ())
  in
  let scanned x = fst (Rune.scan T.tensor T.tensor T.unit step ~init:x xs) in
  let folded x = fst (fold step ~init:x xs) in
  let lanes = Nx.create f64 [| 2; 1 |] [| 0.5; 2. |] in
  equal ~msg:"vmap" bits_t
    (bits
       (Nx.stack [ folded (Nx.get [ 0 ] lanes); folded (Nx.get [ 1 ] lanes) ]))
    (bits (Rune.vmap' scanned lanes))

(* Carries in storage *)

(* How a step computes a carry's next value from the carry [c], its partner
   [o] of the same dtype and shape, and the step's boolean [p], through
   movements and selections alone, which a compiled call computes exactly at
   every dtype. A nested loop's or branch's result reads [o], so that two
   carries whose next values each read the other form a cycle through it. *)
type next =
  | Partner  (** [o]. *)
  | Flipped  (** [c] reversed: the carry read elsewhere than its own index. *)
  | Flipped_partner  (** [o] reversed. *)
  | Scanned of int
      (** A scan of [k] rows from [c], its step [where m o (flip d)] for a row
          [m] of a fixed mask. *)
  | Iterated of int
      (** An iterate of [t] steps from [c], each [where m o (flip d)]. *)
  | Branched  (** [cond p (fun () -> o) (fun () -> flip c)]. *)
  | Scattered  (** [c] with its first row set to [o]'s last. *)

let pp_next ppf = function
  | Partner -> Format.pp_print_string ppf "partner"
  | Flipped -> Format.pp_print_string ppf "flipped"
  | Flipped_partner -> Format.pp_print_string ppf "flipped partner"
  | Scanned k -> Format.fprintf ppf "scan of %d rows" k
  | Iterated t -> Format.fprintf ppf "iterate of %d steps" t
  | Branched -> Format.pp_print_string ppf "cond"
  | Scattered -> Format.pp_print_string ppf "scatter"

let reads_partner = function Flipped -> false | _ -> true

(* A pair of carries of one dtype and shape, their nexts and first values. *)
type pair =
  | Pair : {
      dt : ('v, 's) Nx.dtype;
      s : int array;
      nexts : next * next;
      firsts : Operand.t * Operand.t;  (** Two lanes of each. *)
    }
      -> pair

let pp_pair ppf (Pair c) =
  let a, b = c.nexts in
  Format.fprintf ppf "%a %a: %a, %a" Nx.pp_dtype c.dt Operand.pp_shape c.s
    pp_next a pp_next b

(* Two pairs over [n] steps of a scan, or of an iterate that counts them,
   mapped over two lanes or not. *)
type carries = {
  pairs : pair * pair;
  n : int;
  iterate : bool;
  lanes : bool;
  ps : bool array;  (** Each step's boolean, a lane's after the other's. *)
}

let pp_carries ppf c =
  Format.fprintf ppf "%d steps of a%s%s, %a; %a" c.n
    (if c.iterate then "n iterate" else " scan")
    (if c.lanes then " over two lanes" else "")
    pp_pair (fst c.pairs) pp_pair (snd c.pairs)

let mask s = Nx.init Nx.bool s (fun i -> Array.fold_left ( + ) 0 i mod 2 = 0)

let next_of (type v s) next p (c : (v, s, Nx.host) Nx.t) o =
  let s = Nx.shape c in
  let flip x = Nx.flip ~axes:[ 0 ] x in
  match next with
  | Partner -> o
  | Flipped -> flip c
  | Flipped_partner -> flip o
  | Scanned k ->
      fst
        (Rune.scan T.tensor T.tensor T.unit
           (fun d m -> (Nx.where m o (flip d), ()))
           ~init:c
           (mask (Array.append [| k |] s)))
  | Iterated t ->
      let m = mask s in
      fst
        (Rune.iterate
           T.(pair tensor tensor)
           ~max:(t + 1)
           ~until:(fun (_, i) -> Nx.greater_equal_s i (Int32.of_int t))
           (fun (d, i) -> (Nx.where m o (flip d), Nx.add_s i 1l))
           (c, Nx.scalar Nx.int32 0l))
  | Branched -> Rune.cond T.tensor p (fun () -> o) (fun () -> flip c)
  | Scattered ->
      let row = Array.append [| 1 |] (Array.sub s 1 (Array.length s - 1)) in
      Nx.scatter ~axis:0 (Nx.zeros Nx.int64 row)
        (Nx.slice [ Nx.R (s.(0) - 1, s.(0)) ] o)
        c

let two_pairs () = T.(pair (pair tensor tensor) (pair tensor tensor))

let covers_pair (Pair c) =
  let a, b = c.nexts in
  let through what k =
    let one n m = k n && reads_partner m in
    cover ("a cycle through " ^ what) (one a b || one b a)
  in
  through "a nested scan" (function Scanned k -> k > 0 | _ -> false);
  through "a nested iterate" (function Iterated t -> t > 0 | _ -> false);
  through "a cond" (( = ) Branched);
  through "a scatter" (( = ) Scattered);
  cover "a scatter that takes its carry's storage"
    ((a = Scattered && b = Flipped) || (b = Scattered && a = Flipped));
  cover "a carry read elsewhere" (a = Flipped || b = Flipped);
  cover "a zero-size carry" (Operand.numel c.s = 0)

(* The loop of [n] steps over two pairs of these dtypes, shapes and nexts: a
   check of the compiled loop against eager at the pairs' first values and the
   steps' booleans, compiled at its first call. *)
let agree (type v s w r) ~n ~iterate ~lanes
    ((dx : (v, s) Nx.dtype), sx, x_nexts) ((dy : (w, r) Nx.dtype), sy, y_nexts)
    =
  let na, nb = x_nexts and nc, ne = y_nexts in
  let step p ((a, b), (d, e)) =
    ((next_of na p a b, next_of nb p b a), (next_of nc p d e, next_of ne p e d))
  in
  let run (init, (ps, q)) =
    if not iterate then
      Rune.scan (two_pairs ()) T.tensor T.tensor
        (fun cr p ->
          let cr = step p cr in
          (cr, fst (fst cr)))
        ~init ps
    else
      let cr, _ =
        Rune.iterate
          T.(pair (two_pairs ()) tensor)
          ~max:n
          ~until:(fun (_, i) -> Nx.greater_equal_s i (Int32.of_int n))
          (fun (cr, i) ->
            let even = Nx.equal_s (Nx.mod_s i 2l) 0l in
            (step (Nx.where q (Nx.logical_not even) even) cr, Nx.add_s i 1l))
          (init, Nx.scalar Nx.int32 0l)
      in
      (cr, fst (fst cr))
  in
  let sg =
    T.(
      pair (two_pairs ()) (pair tensor tensor)
      @-> returns (pair (two_pairs ()) tensor))
  in
  let jitted =
    lazy (if lanes then Rune.jit sg (Rune.vmap sg run) else Rune.jit sg run)
  in
  fun (fx : Operand.t * Operand.t) (fy : Operand.t * Operand.t) ps ->
    let made dt s k = Operand.make dt (Array.append [| 2 |] s) k in
    let ab = (made dx sx (fst fx), made dx sx (snd fx)) in
    let de = (made dy sy (fst fy), made dy sy (snd fy)) in
    let lanes_ps = Nx.create Nx.bool [| 2; n |] ps in
    let qs = Nx.create Nx.bool [| 2 |] [| false; true |] in
    let lane l =
      let g x = Nx.get [ l ] x in
      let (a, b), (d, e) = (ab, de) in
      (((g a, g b), (g d, g e)), (g lanes_ps, g qs))
    in
    let all (((a, b), (d, e)), ys) =
      [ codes a; codes b; codes d; codes e; codes ys ]
    in
    let stacked (((a, b), (d, e)), ys) (((a', b'), (d', e')), ys') =
      let s u v = Nx.stack [ u; v ] in
      (((s a a', s b b'), (s d d', s e e')), s ys ys')
    in
    let expected, got =
      if not lanes then
        ( outcome (fun () -> all (run (lane 0))),
          compiled ~rows:n (fun () ->
              outcome (fun () -> all (Lazy.force jitted (lane 0)))) )
      else
        ( outcome (fun () -> all (stacked (run (lane 0)) (run (lane 1)))),
          compiled ~rows:n (fun () ->
              outcome (fun () ->
                  all (Lazy.force jitted ((ab, de), (lanes_ps, qs))))) )
    in
    equal (outcome_t (Testable.list codes_t)) expected got

(* The law's programs: two pairs of carries, a loop and its steps, and the views
   the first values are made in. Each program is compiled once, at the first
   case that draws it; the cases draw a program, the first values and the steps'
   booleans. Between them the programs hold every dtype and reach each cover of
   the law, and each runs first as an example. *)
type carries_form = {
  spec : carries;  (** Its first values and booleans unused. *)
  views : Operand.view array;  (** Of each pair's first values. *)
  check : Operand.t * Operand.t -> Operand.t * Operand.t -> bool array -> unit;
}

let carries_form ~n ~iterate ~lanes (D.Any dx, sx, x_nexts, vx)
    (D.Any dy, sy, y_nexts, vy) =
  let none = { Operand.view = Plain; values = [||] } in
  let pair dt s nexts = Pair { dt; s; nexts; firsts = (none, none) } in
  let spec =
    {
      pairs = (pair dx sx x_nexts, pair dy sy y_nexts);
      n;
      iterate;
      lanes;
      ps = [||];
    }
  in
  let check = agree ~n ~iterate ~lanes (dx, sx, x_nexts) (dy, sy, y_nexts) in
  { spec; views = [| fst vx; snd vx; fst vy; snd vy |]; check }

let carries_forms =
  let open Operand in
  let form = carries_form in
  [|
    form ~n:3 ~iterate:false ~lanes:true
      (D.Any Nx.float64, [| 3 |], (Scanned 2, Partner), (Plain, Flipped))
      (D.Any Nx.int32, [| 2; 3 |], (Branched, Flipped), (Strided, Plain));
    form ~n:3 ~iterate:true ~lanes:true
      (D.Any Nx.float32, [| 1 |], (Iterated 2, Flipped_partner), (Plain, Plain))
      (D.Any Nx.uint8, [| 5; 1 |], (Scattered, Flipped), (Broadcast, Plain));
    form ~n:1 ~iterate:false ~lanes:false
      (D.Any Nx.float16, [| 0 |], (Flipped, Partner), (Plain, Plain))
      (D.Any Nx.int64, [| 3 |], (Branched, Scattered), (Plain, Offset 1));
    form ~n:3 ~iterate:true ~lanes:false
      (D.Any Nx.bfloat16, [| 2; 3 |], (Scattered, Branched), (Permuted, Plain))
      (D.Any Nx.complex64, [| 1 |], (Partner, Iterated 0), (Plain, Flipped));
    form ~n:0 ~iterate:false ~lanes:true
      (D.Any Nx.float8_e4m3fn, [| 3 |], (Branched, Branched), (Plain, Plain))
      (D.Any Nx.bool, [| 2; 3 |], (Scanned 0, Flipped_partner), (Plain, Strided));
    form ~n:3 ~iterate:false ~lanes:true
      (D.Any Nx.float8_e5m2, [| 5; 1 |], (Partner, Partner), (Flipped, Plain))
      (D.Any Nx.uint64, [| 0 |], (Flipped, Iterated 2), (Plain, Plain));
    form ~n:3 ~iterate:true ~lanes:true
      (D.Any Nx.float4_e2m1fn, [| 2; 3 |], (Scanned 2, Flipped), (Plain, Plain))
      (D.Any Nx.int16, [| 1 |], (Branched, Partner), (Plain, Plain));
    form ~n:1 ~iterate:true ~lanes:true
      (D.Any Nx.uint32, [| 3 |], (Iterated 0, Scattered), (Plain, Permuted))
      (D.Any Nx.uint16, [| 2; 3 |], (Flipped_partner, Branched), (Plain, Plain));
    form ~n:3 ~iterate:false ~lanes:false
      (D.Any Nx.int8, [| 1 |], (Scanned 2, Scanned 2), (Plain, Plain))
      (D.Any Nx.int4, [| 5; 1 |], (Scattered, Flipped), (Plain, Flipped));
    form ~n:3 ~iterate:false ~lanes:true
      (D.Any Nx.uint4, [| 0 |], (Branched, Flipped), (Plain, Plain))
      (D.Any Nx.complex128, [| 3 |], (Iterated 2, Partner), (Offset 2, Plain));
    form ~n:0 ~iterate:true ~lanes:true
      (D.Any Nx.bit, [| 2; 3 |], (Partner, Branched), (Plain, Plain))
      (D.Any Nx.float64, [| 5; 1 |], (Scattered, Iterated 2), (Plain, Strided));
  |]

(* Each case runs its loop eagerly, through nested loops of every dtype, which
   costs most of the law's time once the programs are compiled. *)
let carries_count = 50

(* A case: a program, its pairs' first values, two lanes each, and the steps'
   booleans, a lane's after the other's. *)
let carries_case i (f1, f2, f3, f4) ps =
  let f = carries_forms.(i) in
  let with_firsts (Pair p) firsts = Pair { p with firsts } in
  let x, y = f.spec.pairs in
  { f.spec with pairs = (with_firsts x (f1, f2), with_firsts y (f3, f4)); ps }

let lanes_of (Pair p) = Array.append [| 2 |] p.s

let carries_gen =
  let open Gen in
  (let* i = int_range 0 (Array.length carries_forms - 1) in
   let f = carries_forms.(i) in
   let x, y = f.spec.pairs in
   let* f1 = Operand.draw_as f.views.(0) (lanes_of x)
   and+ f2 = Operand.draw_as f.views.(1) (lanes_of x)
   and+ f3 = Operand.draw_as f.views.(2) (lanes_of y)
   and+ f4 = Operand.draw_as f.views.(3) (lanes_of y) in
   let+ ps = array ~size:(constant (2 * f.spec.n)) bool in
   (i, carries_case i (f1, f2, f3, f4) ps))
  |> with_pp (fun ppf (_, c) -> pp_carries ppf c)

(* Each program at the pool's elements in turn, its lanes' booleans alternating
   from opposite starts, so that both branches are taken and the lanes take
   different ones. *)
let carries_examples =
  List.init (Array.length carries_forms) (fun i ->
      let f = carries_forms.(i) in
      let x, y = f.spec.pairs in
      let at k p = Operand.of_pool f.views.(k) (lanes_of p) (i + (7 * k)) in
      let n = f.spec.n in
      let ps = Array.init (2 * n) (fun j -> j mod n mod 2 = j / n) in
      (i, carries_case i (at 0 x, at 1 x, at 2 y, at 3 y) ps))

(* Compiled, two pairs of carries whose next values read each other, through
   nested loops, branches and scatters, give eager's bits at every dtype, under
   a map too, whose lanes take different branches. *)
let law_carries (i, c) =
  let (Pair x) = fst c.pairs in
  let (Pair y) = snd c.pairs in
  covers_pair (fst c.pairs);
  covers_pair (snd c.pairs);
  let branched (Pair p) = fst p.nexts = Branched || snd p.nexts = Branched in
  let branches = branched (fst c.pairs) || branched (snd c.pairs) in
  let ps = Array.sub c.ps 0 c.n and ps' = Array.sub c.ps c.n c.n in
  let both a = Array.mem true a && Array.mem false a in
  cover "both branches taken"
    (branches && if c.iterate then c.n >= 2 else both ps);
  cover "lanes taking different branches"
    (branches && c.lanes && c.n > 0 && (c.iterate || ps <> ps'));
  cover "two dtypes"
    (Format.asprintf "%a" Nx.pp_dtype x.dt
    <> Format.asprintf "%a" Nx.pp_dtype y.dt);
  cover "an iterate" c.iterate;
  carries_forms.(i).check x.firsts y.firsts c.ps

(* Memory *)

(* The bytes [keep] holds after a run, beyond those an uncounted run left; what
   it kept is dropped before the next measurement. *)
let held_after kept keep =
  let held = Memory.held keep in
  ignore (Sys.opaque_identity !kept);
  kept := [];
  held

(* Reverse mode keeps per step the loads of the tangent's maps, stacked, but
   reads a row or a capture where it lies. *)
let test_residuals () =
  let n = 1024 and rows = 8 in
  let f32 = Nx.float32 in
  let x = Nx.place Memory.On.on (Nx.ones f32 [| n |]) in
  let w = Nx.place Memory.On.on (Nx.full f32 [| n |] 0.5) in
  let xs = Nx.place Memory.On.on (Nx.full f32 [| rows; n |] 0.25) in
  let kept = ref [] in
  let held step =
    held_after kept (fun () ->
        kept :=
          Rune.vjp'
            (fun c -> fst (Rune.scan T.tensor T.tensor T.unit step ~init:c xs))
            x
          :: !kept)
  in
  let bytes k = 4 * n * k in
  (* The result, and each step's carry, which the sine's tangent reads. *)
  equal ~msg:"a step's carry" int
    (bytes (1 + rows))
    (held (fun c _ -> (Nx.sin c, ())));
  equal ~msg:"a capture" int (bytes 1) (held (fun c _ -> (Nx.mul c w, ())));
  equal ~msg:"a row" int (bytes 1) (held (fun c r -> (Nx.mul c r, ())));
  (* Held to the end, so that no measurement sees them collected. *)
  ignore (Sys.opaque_identity (x, w, xs))

(* Reverse mode keeps a value the tangent reads through movements or bitcasts at
   the fewest bytes they pass through: a row or a capture where it lies, a value
   the step computes once, a row of it alone where the step reads nothing else
   of it, and the value itself where the pieces read of it take as many bytes or
   more. *)
let test_moved_residuals () =
  let m = 32 and rows = 8 in
  let x = Nx.place Memory.On.on (Nx.ones f32 [| m; m |]) in
  let w = Nx.place Memory.On.on (Nx.full f32 [| m; m |] 0.5) in
  let xs = Nx.place Memory.On.on (Nx.full f32 [| rows; m; m |] 0.25) in
  let kept = ref [] in
  let held step =
    held_after kept (fun () ->
        kept :=
          Rune.vjp'
            (fun c -> fst (Rune.scan T.tensor T.tensor T.unit step ~init:c xs))
            x
          :: !kept)
  in
  (* The bytes of [k] carries and [e] more elements. *)
  let bytes ?(e = 0) k = 4 * ((m * m * k) + e) in
  (* The result alone. *)
  equal ~msg:"a transpose of a row" int (bytes 1)
    (held (fun c r -> (Nx.mul c (Nx.transpose r), ())));
  equal ~msg:"two reshapes of a capture" int (bytes 1)
    (held (fun c _ ->
         (Nx.mul c (Nx.reshape [| m; m |] (Nx.reshape [| m * m |] w)), ())));
  (* The result and each step's square of its row. *)
  equal ~msg:"a value and its transpose" int
    (bytes (1 + rows))
    (held (fun c r ->
         let s = Nx.mul r r in
         (Nx.add (Nx.mul c s) (Nx.mul c (Nx.transpose s)), ())));
  (* The result and each step's sums, [m] elements. *)
  equal ~msg:"a broadcast of a value" int
    (bytes ~e:(rows * m) 1)
    (held (fun c r ->
         (Nx.mul c (Nx.sum ~axes:[ 1 ] ~keepdims:true (Nx.mul r r)), ())));
  (* The result and each step's first row of its square, [m] elements. *)
  equal ~msg:"a row of a value" int
    (bytes ~e:(rows * m) 1)
    (held (fun c r -> (Nx.mul c (Nx.slice [ Nx.R (0, 1) ] (Nx.mul r r)), ())));
  (* The result and each step's square, which a bitcast there and back reads. *)
  equal ~msg:"a value and a bitcast of it" int
    (bytes (1 + rows))
    (held (fun c r ->
         let s = Nx.mul r r in
         let b = Nx.bitcast f32 (Nx.bitcast Nx.int32 s) in
         (Nx.add (Nx.mul c s) (Nx.mul c b), ())));
  (* The result and each step's square, which the slice reads. *)
  equal ~msg:"a value and a row of it" int
    (bytes (1 + rows))
    (held (fun c r ->
         let s = Nx.mul r r in
         (Nx.add (Nx.mul c s) (Nx.mul c (Nx.slice [ Nx.R (0, 1) ] s)), ())));
  let part a b v = Nx.slice [ Nx.R (a, b) ] v in
  (* The result and each step's square, as its rows 0 to 23 and 8 to 31 would
     take more bytes. *)
  equal ~msg:"two overlapping slices of a value" int
    (bytes (1 + rows))
    (held (fun c r ->
         let s = Nx.mul r r in
         let top = Nx.mul (part 0 24 c) (part 0 24 s)
         and bottom = Nx.mul (part 8 32 c) (part 8 32 s) in
         ( Nx.add
             (Nx.pad [| (0, 8); (0, 0) |] 0. top)
             (Nx.pad [| (8, 0); (0, 0) |] 0. bottom),
           () )));
  (* The result and each step's top half of its square, which a row of the half
     is read through. *)
  equal ~msg:"a half of a value and a row of the half" int
    (bytes ~e:(rows * m * m / 2) 1)
    (held (fun c r ->
         let h = part 0 16 (Nx.mul r r) in
         ( Nx.concatenate ~axis:0
             [
               Nx.mul (part 0 16 c) h;
               Nx.mul (part 16 17 c) (part 0 1 h);
               part 17 32 c;
             ],
           () )));
  (* A scan in the step reads each row of a value the step computes through
     movements: the outer scan keeps what it reads of the value, at the fewest
     bytes. *)
  let columns a b v = Nx.slice [ Nx.A; Nx.R (a, b) ] v in
  equal ~msg:"a scan in the step reading a half of each row of a value" int
    (bytes ~e:(rows * m * m / 2) 1)
    (held (fun c r ->
         let half c row =
           let h = Nx.broadcast_to [| m; 16 |] (part 0 16 row) in
           ( Nx.concatenate ~axis:1
               [ Nx.mul (columns 0 16 c) h; columns 16 32 c ],
             () )
         in
         (fst (Rune.scan T.tensor T.tensor T.unit half ~init:c (Nx.mul r r)), ())));
  ignore (Sys.opaque_identity (x, w, xs))

(* A step whose carry [c] of shape [m; m] is multiplied by a value moved to that
   shape, and whose output is that value squared, so that the tangent reads the
   value both moved and as it is. The value is a row, a capture, a product of
   the two the step computes, or a second carry the step negates. *)
type base = Row | Capture | Computed | Carry

let bases = [ Row; Capture; Computed; Carry ]

let pp_base ppf b =
  Format.pp_print_string ppf
    (match b with
    | Row -> "a row"
    | Capture -> "a capture"
    | Computed -> "a computed value"
    | Carry -> "a carry")

let moved_step m mv base w (c, d) r =
  let v =
    match base with
    | Row -> r
    | Capture -> w
    | Computed -> Nx.mul r w
    | Carry -> d
  in
  ((Nx.mul c (Movements.apply m mv v), Nx.neg d), Nx.mul v v)

let moved_objective f p =
  let (c, d), ys = f p in
  Nx.add (Nx.add (Nx.sum c) (Nx.sum d)) (Nx.sum ys)

(* The scan and its fold, of [((c0, d0), (xs, w))]. *)
let moved_loops m mv base =
  let p = T.(pair (pair tensor tensor) (pair tensor tensor)) in
  let scanned ((c, d), (xs, w)) =
    Rune.scan
      T.(pair tensor tensor)
      T.tensor T.tensor (moved_step m mv base w) ~init:(c, d) xs
  in
  let folded ((c, d), (xs, w)) =
    let n = (Nx.shape xs).(0) in
    let (c, d), ys = fold (moved_step m mv base w) ~init:(c, d) xs in
    let ys =
      if n = 0 then Nx.zeros f32 (Array.append [| 0 |] (Movements.source m mv))
      else Nx.stack ys
    in
    ((c, d), ys)
  in
  (p, scanned, folded)

(* One compiled gradient per movement and base, at [m = 3] and 3 rows. *)
let moved_m = 3
and moved_rows = 3

let moved_jits =
  List.concat_map
    (fun mv ->
      List.map
        (fun b ->
          let p, scanned, _ = moved_loops moved_m mv b in
          ( (mv, b),
            lazy
              (Rune.jit
                 T.(p @-> returns p)
                 (Rune.grad p (moved_objective scanned))) ))
        bases)
    Movements.all

type moved_case = {
  mv : Movements.t;
  base : base;
  m : int;
  n : int;
  operands : float array array;  (** Of [c0], [d0], [xs] and [w]. *)
}

let moved_shapes { mv; m; n; _ } =
  let s = Movements.source m mv in
  [ [| m; m |]; s; Array.append [| n |] s; s ]

let moved_case_gen ~m ~n mv base =
  let open Gen in
  let shapes = moved_shapes { mv; base; m; n; operands = [||] } in
  let+ operands =
    all
      (List.map
         (fun s ->
           array
             ~size:(Gen.constant (Operand.numel s))
             (of_list Movements.elements))
         shapes)
  in
  { mv; base; m; n; operands = Array.of_list operands }

let pp_moved_case ppf c =
  Format.fprintf ppf "%a of %a, m %d, %d rows" Movements.pp c.mv pp_base c.base
    c.m c.n

let moved_cases =
  let open Gen in
  (let* mv = of_list Movements.all and+ base = of_list bases in
   let* m = of_list [ 0; 1; 3 ] and+ n = of_list [ 0; 1; 3 ] in
   moved_case_gen ~m ~n mv base)
  |> with_pp pp_moved_case

let moved_compiled_cases =
  let open Gen in
  (let* mv = of_list Movements.all and+ base = of_list bases in
   moved_case_gen ~m:moved_m ~n:moved_rows mv base)
  |> with_pp pp_moved_case

(* Each movement and each base at least once: a row's and a stack's moved by
   rows, a capture's whole, and a carry's. *)
let moved_examples =
  List.mapi
    (fun i (mv, base) ->
      let c = { mv; base; m = moved_m; n = moved_rows; operands = [||] } in
      let operands =
        Array.of_list
          (List.mapi
             (fun k s ->
               Array.init (Operand.numel s) (fun j ->
                   List.nth Movements.elements
                     ((i + (3 * k) + j) mod List.length Movements.elements)))
             (moved_shapes c))
      in
      { c with operands })
    [
      (Movements.Transpose, Computed);
      (Reshape, Row);
      (Slice, Capture);
      (Flip, Carry);
      (Broadcast, Row);
      (Chained, Computed);
      (Bitcast, Capture);
    ]

let moved_covers c =
  List.iter
    (fun mv -> cover (Format.asprintf "%a" Movements.pp mv) (c.mv = mv))
    Movements.all;
  List.iter (fun b -> cover (Format.asprintf "%a" pp_base b) (c.base = b)) bases

(* [c]'s arguments, its loops, and the bits of a gradient. *)
let moved_parts c =
  let leaf k s = Nx.create f32 s c.operands.(k) in
  let shapes = Array.of_list (moved_shapes c) in
  let x =
    ( (leaf 0 shapes.(0), leaf 1 shapes.(1)),
      (leaf 2 shapes.(2), leaf 3 shapes.(3)) )
  in
  let p, scanned, folded = moved_loops c.m c.mv c.base in
  let bits4 ((a, b), (e, f)) = [ bits a; bits b; bits e; bits f ] in
  let grad f = outcome (fun () -> bits4 (Rune.grad p (moved_objective f) x)) in
  (x, scanned, folded, bits4, grad)

let moved_t = outcome_t (list (lenient ~nan:false))

(* The gradient of a scan whose step reads values through movements is its
   fold's. *)
let law_moved c =
  moved_covers c;
  cover "no row" (c.n = 0);
  cover "an empty value" (c.m = 0);
  let _, scanned, folded, _, grad = moved_parts c in
  equal moved_t (grad folded) (grad scanned)

(* Compiled, it is still the fold's. *)
let law_moved_compiled c =
  moved_covers c;
  let x, _, folded, bits4, grad = moved_parts c in
  let g = List.assoc (c.mv, c.base) moved_jits in
  equal moved_t (grad folded)
    (compiled ~rows:c.n (fun () -> outcome (fun () -> bits4 (Lazy.force g x))))

(* The scan reading moved values in other constructs: its step switching on an
   index row, the scan in a scan's step, in a switch in a scan's step, and its
   gradient under vmap. *)
type around = Switched | Nested | In_switch | Mapped

let arounds = [ Switched; Nested; In_switch; Mapped ]

let pp_around ppf a =
  Format.pp_print_string ppf
    (match a with
    | Switched -> "its step switching on its row"
    | Nested -> "in a scan"
    | In_switch -> "in a switch in a scan's step"
    | Mapped -> "under vmap")

(* [c]'s scan in [a], or with [~loops:false] every loop and switch written out,
   as a function of [((c0, d0), (xs, w))]. Branch 0 of a switch negates the
   carries. Under vmap, the scan alone. *)
let around a ~loops c =
  let out = T.(pair (pair tensor tensor) tensor) in
  let switch i branches =
    if loops then Rune.switch out i branches
    else List.nth branches (Int32.to_int (Nx.item [] i)) ()
  in
  let _, scanned, folded = moved_loops c.m c.mv c.base in
  let plain = if loops then scanned else folded in
  let rows step ~init xs =
    if loops then
      Rune.scan T.(pair tensor tensor) T.tensor T.tensor step ~init xs
    else
      let cd, ys = fold step ~init xs in
      (cd, Nx.stack ys)
  in
  (* The scan within a step, its outputs summed. *)
  let inner w xs cd =
    let cd, ys = plain (cd, (xs, w)) in
    (cd, Nx.sum ys)
  in
  let negated (c, d) y = ((Nx.neg c, Nx.neg d), y) in
  match a with
  | Mapped -> plain
  | Nested ->
      fun (cd, (xs, w)) ->
        rows (fun cd _ -> inner w xs cd) ~init:cd (Nx.zeros f32 [| 2 |])
  | In_switch ->
      fun (cd, (xs, w)) ->
        rows
          (fun cd i ->
            switch (Nx.cast Nx.int32 i)
              [
                (fun () -> negated cd (Nx.sum (fst cd)));
                (fun () -> inner w xs cd);
              ])
          ~init:cd
          (Nx.create f32 [| 2 |] [| 1.; 0. |])
  | Switched ->
      fun (cd, (xs, w)) ->
        let n = (Nx.shape xs).(0) in
        let is =
          Nx.create Nx.int32 [| n |]
            (Array.init n (fun k -> Int32.of_int ((k + 1) mod 2)))
        in
        let either cd (r, i) =
          switch i
            [
              (fun () -> negated cd (Nx.mul r r));
              (fun () -> moved_step c.m c.mv c.base w cd r);
            ]
        in
        if loops then
          Rune.scan
            T.(pair tensor tensor)
            T.(pair tensor tensor)
            T.tensor either ~init:cd (xs, is)
        else
          let rec go k cd ys =
            if k = n then (cd, ys)
            else
              let cd, y = either cd (Nx.get [ k ] xs, Nx.get [ k ] is) in
              go (k + 1) cd (y :: ys)
          in
          let cd, ys = go 0 cd [] in
          let row = Array.append [| 0 |] (Movements.source c.m c.mv) in
          (cd, if n = 0 then Nx.zeros f32 row else Nx.stack (List.rev ys))

(* The gradient of the scan in each construct is the loops' written out. *)
let law_around (a, c) =
  moved_covers c;
  List.iter (fun b -> cover (Format.asprintf "%a" pp_around b) (a = b)) arounds;
  cover "a NaN" (Array.exists (Array.exists Float.is_nan) c.operands);
  cover "an infinity"
    (Array.exists
       (Array.exists (fun x -> Float.abs x = Float.infinity))
       c.operands);
  let x, _, _, _, grad = moved_parts c in
  let scanned = around a ~loops:true c and folded = around a ~loops:false c in
  match a with
  | Switched | Nested | In_switch ->
      let g = grad scanned in
      cover "a gradient" (match g with Value _ -> true | Raised _ -> false);
      equal moved_t (grad folded) g
  | Mapped ->
      let p = T.(pair (pair tensor tensor) (pair tensor tensor)) in
      let flat ((a, b), (e, f)) =
        Nx.concatenate ~axis:0 (List.map (Nx.reshape [| -1 |]) [ a; b; e; f ])
      in
      let (c0, d0), rest = x in
      let lane f c0 = flat (Rune.grad p (moved_objective f) ((c0, d0), rest)) in
      let lanes = [ c0; Nx.neg c0 ] in
      equal moved_t
        (outcome (fun () -> [ bits (Nx.stack (List.map (lane folded) lanes)) ]))
        (outcome (fun () ->
             [ bits (Rune.vmap' (lane scanned) (Nx.stack lanes)) ]))

let around_cases =
  let open Gen in
  (let* a = of_list arounds
   and+ mv = of_list Movements.all
   and+ base = of_list bases in
   let* m = of_list [ 0; 1; 3 ] and+ n = of_list [ 0; 1; 3 ] in
   let+ c = moved_case_gen ~m ~n mv base in
   (a, c))
  |> with_pp (fun ppf (a, c) ->
      Format.fprintf ppf "%a, %a" pp_moved_case c pp_around a)

(* A compiled scan over a stack of weights that is a transposed view, an
   argument of the program, reads each row where it lies: the program holds
   its carry, its result and a step's hidden values, and no copy of the
   stack. *)
let test_strided_rows () =
  Compiled.here ();
  let layers = 8 and dim = 32 and batch = 256 in
  let hidden = 8 * dim in
  let stack r c =
    Nx.matrix_transpose
      (Nx.mul_s (Nx.Rng.normal ~key:(Nx.Rng.key r) f32 [| layers; c; r |]) 0.05)
  in
  let ws = (stack dim hidden, stack hidden dim) in
  let a = Nx.ones f32 [| batch; dim |] in
  let step c (w1, w2) =
    let h = Nx.matmul c w1 in
    (Nx.add c (Nx.matmul (Nx.maximum h (Nx.zeros_like h)) w2), ())
  in
  let f (w1s, w2s) a =
    fst (Rune.scan T.tensor T.(pair tensor tensor) T.unit step ~init:(Nx.sin a)
           (w1s, w2s))
  in
  let settled () =
    for _ = 1 to 4 do
      Gc.full_major ();
      ignore (Rig.Buffer.create Rig.host 0);
      Rig.free_cache Rig.host
    done;
    Rig.allocated Rig.host
  in
  let measure () =
    let g = Rune.jit T.(pair tensor tensor @-> tensor @-> returns tensor) f in
    let before = settled () and calls = Rune.evaluations () in
    let r = g ws a in
    let held = settled () - before in
    Compiled.here ();
    equal ~msg:"evaluated calls" int 0 (Rune.evaluations () - calls);
    equal ~msg:"the result"
      (array (float_rel ~rel:1e-5 ~abs:1e-6))
      (Nx.to_array (Nx.flatten (f ws a)))
      (Nx.to_array (Nx.flatten r));
    ignore (Sys.opaque_identity (g, r));
    held
  in
  ignore (measure ());
  let held = measure () in
  let row = 4 * batch * dim and stacks = 2 * 4 * layers * dim * hidden in
  less
    ~msg:(Printf.sprintf "%d bytes, the stacks %d" held stacks)
    int ~than:((4 * row) + (4 * batch * hidden)) held

(* A scan whose carry sums the gradient of each row's loss in the weights
   holds one gradient: the loop updates the carry in place and the result
   takes the carry's memory. Beside it the program holds a step's product and
   its loss. On the host what the first call holds is its footprint. *)
let test_summed_gradients () =
  Compiled.here ();
  let dim = 256 and rows = 16 in
  let w = Nx.mul_s (Nx.Rng.normal ~key:(Nx.Rng.key 1) f32 [| dim; dim |]) 0.01 in
  let loss w x =
    let y = Nx.matmul x w in
    Nx.sum (Nx.mul y y)
  in
  let s = T.(pair tensor tensor @-> returns (pair tensor tensor)) in
  let f (w, xs) =
    let step (l, sum) x =
      let v, g = Rune.value_and_grad T.tensor (fun w -> loss w x) w in
      ((Nx.add l v, Nx.add sum g), ())
    in
    fst
      (Rune.scan T.(pair tensor tensor) T.tensor T.unit step
         ~init:(Nx.scalar f32 0., Nx.zeros_like w)
         xs)
  in
  let settled () =
    for _ = 1 to 4 do
      Gc.full_major ();
      ignore (Rig.Buffer.create Rig.host 0);
      Rig.free_cache Rig.host
    done;
    Rig.allocated Rig.host
  in
  let gradient = Rig.allocation Rig.host (4 * dim * dim) in
  List.iter
    (fun k ->
      let xs = Nx.Rng.normal ~key:(Nx.Rng.key 2) f32 [| k; rows; dim |] in
      ignore (Rune.jit s f (w, xs));
      let g = Rune.jit s f in
      let before = settled () in
      let r = g (w, xs) in
      let held = settled () - before in
      let l, sum = f (w, xs) in
      equal
        ~msg:(Printf.sprintf "%d rows: the loss" k)
        (float_rel ~rel:1e-5 ~abs:0.)
        (Nx.item [] l) (Nx.item [] (fst r));
      equal
        ~msg:(Printf.sprintf "%d rows: the gradient" k)
        (array (float_rel ~rel:1e-5 ~abs:1e-5))
        (Nx.to_array (Nx.flatten sum))
        (Nx.to_array (Nx.flatten (snd r)));
      ignore (Sys.opaque_identity (g, r));
      let on_host (r, _) = Rig.equal r Rig.host in
      Compiled.here ();
      equal
        ~msg:(Printf.sprintf "%d rows: the footprint" k)
        int held
        (snd (List.find on_host (Rune.footprint s f (w, xs))));
      less
        ~msg:(Printf.sprintf "%d rows: %d bytes, a gradient %d" k held gradient)
        int
        ~than:(gradient + (4 * rows * dim) + 1024)
        held)
    [ 1; 2; 4 ]

(* A step that adds into its carry a stack of rows it computes adds each row
   into its region of the carry's storage: beside the carry it holds no
   storage of the carry's size. *)
let test_stacked_rows () =
  let rows = 8 and dim = 4096 and trips = 4 in
  let s = T.(pair tensor tensor @-> returns tensor) in
  let f (c, xs) =
    let row x i = Nx.mul_s (Nx.sin x) (Float.of_int (i + 1)) in
    let step c x =
      (Nx.add c (Nx.stack (List.init rows (row x))), Nx.sum x)
    in
    fst (Rune.scan' step ~init:c xs)
  in
  let c = Nx.zeros f32 [| rows; dim |] in
  let xs = Nx.Rng.normal ~key:(Nx.Rng.key 3) f32 [| trips; dim |] in
  let on_host (r, _) = Rig.equal r Rig.host in
  Compiled.here ();
  let held = snd (List.find on_host (Rune.footprint s f (c, xs))) in
  let carry = 4 * rows * dim in
  less
    ~msg:(Printf.sprintf "%d bytes, a carry %d" held carry)
    int ~than:(2 * carry) held

(* A step that reads its row of a strided stack, which it reads in place at
   the trip's index, in a scan of its own over the row and through a view the
   inner step captures: each inner call is passed the outer trip's index. *)
let test_strided_row_nested () =
  Compiled.here ();
  let xs =
    Nx.matrix_transpose (Nx.create f32 [| 3; 2; 4 |] (Array.init 24 Float.of_int))
  in
  let f xs =
    fst
      (Rune.scan'
         (fun c row ->
           let c', _ =
             Rune.scan'
               (fun d q -> (Nx.add d (Nx.mul q (Nx.get [ 1 ] row)), d))
               ~init:c row
           in
           (c', c))
         ~init:(Nx.zeros f32 [| 2 |]) xs)
  in
  equal ~msg:"compiled" bits_t (bits (f xs)) (bits (Rune.jit' f xs))

(* Two contributions of [-0.], through a capture and a carry, sum to [-0.]. *)
let test_signs () =
  let w = vec [| -0.; 1. |] in
  let g =
    Rune.grad'
      (fun w ->
        Nx.sum
          (fst
             (Rune.scan T.tensor T.tensor T.unit
                (fun c r -> (Nx.mul c (Nx.mul w r), ()))
                ~init:w
                (Nx.create f64 [| 1; 2 |] [| 1.; -0. |]))))
      w
  in
  (* [w r w] at row [1; -0]: [2 w r]: [-0.] and [-0.]. *)
  equal bits_t (bits (vec [| -0.; -0. |])) (bits g)

let () =
  exit
    (run "rune scan"
       [
         group "a step"
           [
             test "the step runs once per call" test_runs_once;
             test "a step traces once under a jit" test_staged;
             test "a read raises naming the loop" test_read;
             test "a keyless draw raises naming the loop" test_keyless;
             test "a carry that changes raises" test_carry_refused;
           ];
         group "transformations"
           [
             prop "derivatives and maps over views are the fold's" cases
               law_derived;
             prop "jvp of scan is jvp of its fold" rule_cases law_jvp;
             prop "grad of scan is grad of its fold" rule_cases law_grad;
             prop "vmap of scan is the fold per lane" map_cases law_vmap;
             prop "compositions are the fold's" rule_cases law_compose;
             test "a carry that gains a tangent and lanes" test_gains;
             test "additions under transformations" test_totals;
             test "a total inside a differentiation" test_totals_inside;
             test "a step that runs an iterate" test_iterate_in_step;
             test "two negative zeros sum to a negative zero" test_signs;
           ];
         group "what reverse mode keeps"
           [
             test "a step's carry, but no row or capture" test_residuals;
             test "a moved value is kept at its fewest bytes"
               test_moved_residuals;
             prop "grad over moved values is the fold's" moved_cases law_moved;
             prop ~examples:moved_examples
               "jit of grad over moved values is the fold's"
               moved_compiled_cases law_moved_compiled;
             prop "grad over moved values in other constructs is the loops'"
               around_cases law_around;
             test "a strided stack is read in place" test_strided_rows;
             test "a strided row read in a nested scan" test_strided_row_nested;
             test "a carry that sums gradients holds one gradient"
               test_summed_gradients;
             test "a carry that sums a stack of rows holds no other"
               test_stacked_rows;
           ];
         group "draws"
           [
             test "a keyed draw is the fold's" test_keyed;
             prop
               "a step's scope at fold_in_tensor k i is the fold with with_key \
                (fold_in k i)"
               scope_cases law_scoped;
             prop
               ~examples:
                 (List.init (Array.length scoped_forms) (fun i -> (i, i)))
               "compiled, a step's scope at fold_in_tensor k i is the fold \
                with with_key (fold_in k i)"
               scoped_form_cases law_scoped_compiled;
           ];
         Windtrap.cases
           "a scan searched with beam 2 draws as it does unsearched"
           ~id:(function `Forward -> "forward" | `Reverse -> "reverse")
           [ `Forward; `Reverse ]
           (fun dir ->
             Compiled.here ();
             Searched_scans.draws dir (module Nx.Host));
         group "scan"
           [
             prop "a scan is its fold" cases law;
             prop "a scan is its fold at every dtype" any_cases law_any;
             test "rows without a leading axis raise" test_xs_refused;
             test "captures and nested scans" test_nested;
             test "detach in a step" test_detach;
             test "lanes and lane_index raise with no map" test_no_map;
             test "a loop counts each step's additions" test_in_loops;
             prop "a scan adds what its fold adds" total_cases law_totals;
             test "a scope inside a step" test_scopes_inside;
           ];
         group "compiled"
           [
             prop ~examples:form_examples
               "a scan of exact functions is its fold" form_cases law_compiled;
             prop ~examples:form_examples
               "jit of jvp over views is the fold's, of exact functions"
               form_cases law_derived_compiled;
             prop ~examples:rule_form_examples
               "jvp is the fold's, jit of jvp and jvp of jit" rule_form_cases
               law_jvp_compiled;
             prop ~examples:rule_form_examples
               "grad is the fold's, jit of grad and grad of jit" rule_form_cases
               law_grad_compiled;
             prop ~examples:map_form_examples
               "vmap is the fold per lane, jit of vmap and vmap of jit"
               map_form_cases law_vmap_compiled;
             test "nested scans of one row or more" test_nested_compiled;
             test "scans in a chain each run once" test_chained;
             test "carries in a cycle" test_cycle;
             prop ~count:carries_count ~examples:carries_examples
               "carries through nested loops, branches and scatters" carries_gen
               law_carries;
             test "rows computed from constants" test_constant_rows;
             test "constant and empty outputs" test_constant_outputs;
             test "a take at constant indices" test_constant_take;
             test "an empty carry beside rows" test_empty_carry;
             test "a carry summing a stack's gradient" test_stacked_carry;
             prop ~examples:call_examples
               "a compiled call in a step computes its own bits" call_cases
               law_call;
           ];
         group "constants and placements"
           [
             test "a constant first row" test_constant_row;
             test "a constant addition before a placed one"
               test_constant_addition;
             test "leaves that swap devices of one set" test_swap;
           ];
       ])
