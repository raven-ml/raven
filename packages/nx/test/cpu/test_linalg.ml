(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.cpu's factorisations and triangular solves, as nx_cpu.mli states them, by
   the promise each group holds: each result against its defining relation
   within its bound, by residuals computed in double-double, on operands well
   and badly conditioned, below the least normal number and near the largest, at
   orders past its reductions' crossovers and on matrices its algorithms find
   hard; the Upper factor's bits; the same bits under every layout of the same
   values, in a batch and on one thread as on the job's; a solve into its
   operand; and no byte read or written past an operand or a result. *)

open Windtrap
open Nx_array_gen
module A = Nx_array
module D = Nx_array.Dtype
module M = Nx_array.Move
module Support = Nx_kernels_support
open Linalg_cases
open Linalg_laws

(* nx_cpu.mli's bounds. *)
let bounds =
  {
    cholesky = (fun n -> n + 1);
    lu = (fun k -> 2 * k);
    solve = (fun n -> 2 * n);
    alone = (fun ~e dt k -> epsilon ~underflow:Support.Gradual ~e dt k);
    positive = false;
  }

(* Failures and reads *)

(* A solve of as many right-hand sides as rows, into a destination
   identical to its triangle or to its right-hand sides, gives the bits a
   fresh destination receives. *)
let law_solve_aliased (b : Support.backend) c =
  let module K = (val b.kernels) in
  let c = { c with r = c.n } in
  let ops = solve_operands c in
  let into k =
    let (A.Any a) = ops.(0) in
    let dt = A.dtype a in
    let a = A.copy a and rhs = A.copy (A.expect dt ops.(1)) in
    let dst = if k = 0 then a else rhs in
    match K.solve_triangular c.triangle ~adjoint:c.adjoint
            ~unit_diagonal:c.unit_diagonal ~dst a rhs with
    | A.Done -> Some (bits (A.Any dst))
    | A.Declined -> None
    | e -> failf "the kernels answered %a" pp_answer e
  in
  match run b (solve c) ops with
  | Some y ->
      List.iter
        (fun (msg, k) ->
          Option.iter (equal ~msg same_bits (bits y.(0))) (into k))
        [ ("into the triangle", 0); ("into the right-hand sides", 1) ]
  | None -> ()

(* nx.cpu *)

(* The bits of a result, a position's as its value's. *)
let result_bits (A.Any x as r) =
  match A.dtype x with
  | D.Int64 -> Array.map float_of_int (int64s r)
  | _ -> bits r

(* [o] repeated along [c]'s batch. *)
let repeated c (A.Any x) =
  let s = Iarray.append (Iarray.of_array c.batch) (L.shape (A.layout x)) in
  A.Any (A.copy (Option.get (A.move (M.Broadcast s) x)))

(* [c] with a batch of at least as many matrices as the host has cores,
   along one axis or two by its seed: nx.cpu then computes each matrix
   on one thread. *)
let wide c =
  let t = Domain.recommended_domain_count () in
  let batch = if c.seed mod 2 = 0 then [| t |] else [| 2; (t + 1) / 2 |] in
  { c with batch }

(* The routines with work of their own on a matrix's threads, besides their
   products, each with its name and operands of [c]'s matrix: solves' units,
   LU's steps, eigh's and svd's matrix-vector products and their merges'
   roots. *)
let with_units c =
  let _, lu = lu_operand c in
  let _, _, s = svd_operand c in
  [
    ("cholesky", Cholesky Lower, [| cholesky_operand c |]);
    ("solve", solve c, solve_operands c);
    ("lu", Lu, [| lu |]);
    ("eigh", Eigh true, [| eigh_operand c |]);
    ("svd", Svd (Some (factors c)), [| s |]);
    ("svd's values", Svd None, [| s |]);
  ]

(* Every routine, each with its name and operands of [c]'s matrix. *)
let every_routine c =
  let _, lu = lu_operand c in
  with_units c
  @ [ ("qr", Qr (factors c), [| lu |]); ("eig", Eig true, [| eig_operand c |]) ]

(* nx.cpu computes the [routines] of [c]'s matrix alone, on the call's threads,
   and of copies of it in a wide batch, one a thread: every result of every
   matrix of the batch has the bits of the matrix's alone. *)
let threads_agree (b : Support.backend) routines c =
  let c = wide c in
  let k = count c in
  let one = { c with batch = [||] } in
  let agree msg y z =
    Array.iteri
      (fun j z ->
        let v = result_bits y.(j) and want = result_bits z in
        let n = Array.length want in
        for i = 0 to k - 1 do
          let msg = Printf.sprintf "%s's result %d, matrix %d" msg j i in
          equal ~msg same_bits want (Array.sub v (i * n) n)
        done)
      z
  in
  List.iter
    (fun (msg, r, ops) ->
      match (run b r (Array.map (repeated c) ops), run b r ops) with
      | Some y, Some z -> agree msg y z
      | _ -> failf "nx.cpu declined %s at %a" msg pp_dtype c.dt)
    (routines one)

(* nx.cpu computes the [routines] of [c]'s matrix on the call's threads and on
   one thread: every result has the one thread's bits. *)
let one_thread_agrees (b : Support.backend) routines c =
  List.iter
    (fun (msg, r, ops) ->
      match (run b r ops, Nx_cpu.one_thread (fun () -> run b r ops)) with
      | Some y, Some z ->
          Array.iteri
            (fun j z ->
              let msg = Printf.sprintf "%s's result %d" msg j in
              equal ~msg same_bits (result_bits z) (result_bits y.(j)))
            z
      | _ -> failf "nx.cpu declined %s at %a" msg pp_dtype c.dt)
    (routines c)

(* A plain contiguous case of [dt], of order [n] and [r] right-hand sides. *)
let fixed dt n r =
  {
    dt;
    batch = [||];
    n;
    r;
    triangle = Lower;
    adjoint = false;
    unit_diagonal = false;
    seed = 7;
    how = Contiguous;
    scale = Plain;
  }

(* nx.cpu computes every routine at [dt], and a matrix of order 65, past a
   block of 64, alone gives the bits it has in a batch. *)
let test_cpu_threads b dt = threads_agree b every_routine (fixed dt 65 3)

(* A matrix of order 256 and 160 right-hand sides, of the routines whose work on
   a matrix's threads goes beyond their products, gives the bits of one thread,
   which one_thread computes: a batch of a matrix a thread would grow the test's
   work with the host's cores. Where jobs run on one thread, nothing runs on
   several. *)
let test_cpu_units b dt =
  if Nx_cpu.most_threads () = 1 then skip ~reason:"one thread" ();
  one_thread_agrees b with_units (fixed dt 256 160)

let routine_name = function
  | Cholesky _ -> "cholesky"
  | Lu -> "lu"
  | Qr Reduced -> "qr reduced"
  | Qr Complete -> "qr complete"
  | Eigh true -> "eigh"
  | Eigh false -> "eigh's values"
  | Svd None -> "svd's values"
  | Svd (Some Reduced) -> "svd reduced"
  | Svd (Some Complete) -> "svd complete"
  | Eig true -> "eig"
  | Eig false -> "eig's values"
  | Solve _ -> "solve_triangular"

(* Guard pages *)

(* Cases of orders about a vector's tail and a block's, a few matrices at
   most, their operands through any layout. *)
let guard_cases =
  Gen.pair
    (Gen.with_pp pp_case
       (let open Gen in
        let* c = case in
        let* n =
          of_list ~pp:Format.pp_print_int
            [ 0; 1; 2; 3; 5; 8; 9; 17; 26; 33; 63; 64; 65 ]
        in
        let* batch = array ~size:(int_range 0 1) (int_range 1 2) in
        let+ how =
          of_list ~pp:pp_how
            [ Contiguous; Transposed; Stepped; Padded; Reversed ]
        in
        { c with n; batch; how }))
    Elements.sides

(* Each routine gives the same bits with its operands, through the case's
   layout, and its results against an inaccessible page. *)
let law_guards (b : Support.backend) (c, side) =
  cover "a column-reversed operand at the page after"
    (c.how = Reversed && side = Support.After);
  cover "a stepped operand at the page after"
    (c.how = Stepped && side = Support.After);
  cover "a transposed operand at the page before"
    (c.how = Transposed && side = Support.Before);
  cover "a block's order or past" (c.n >= 64);
  let lay = laid_out c.how in
  let _, lu_x = lu_operand c in
  let _, _, svd_x = svd_operand c in
  let routines =
    [
      (Cholesky c.triangle, [| cholesky_operand c |]);
      (Lu, [| lu_x |]);
      (Qr (factors c), [| lu_x |]);
      (Eigh (c.seed mod 2 = 0), [| eigh_operand c |]);
      (Svd (if c.seed mod 3 = 0 then None else Some (factors c)), [| svd_x |]);
      (Eig (c.seed mod 2 = 1), [| eig_operand c |]);
      (solve c, solve_operands c);
    ]
  in
  List.iter
    (fun (r, ops) ->
      let ops = Array.map lay ops in
      let want = Option.get (run b r ops) in
      Elements.with_guards side (fun guard place ->
          match run ~alloc:place b r (Array.map guard ops) with
          | None -> failf "%s declined on guarded memory" (routine_name r)
          | Some got ->
              Array.iteri
                (fun i w ->
                  equal ~msg:(routine_name r) same_bits (result_bits w)
                    (result_bits got.(i)))
                want))
    routines

(* [law_layouts], and qr's bits through the case's layout, which it leaves
   out. *)
let law_layouts_qr (b : Support.backend) c =
  law_layouts b c;
  let _, x = lu_operand c in
  let qr ops = run b (Qr (factors c)) ops in
  match (qr [| x |], qr [| laid_out c.how x |]) with
  | Some y, Some z ->
      equal ~msg:"qr's q" same_bits (bits y.(0)) (bits z.(0));
      equal ~msg:"qr's r" same_bits (bits y.(1)) (bits z.(1))
  | _ -> fail "nx.cpu declined a qr"

(* A layout whose rows lie further apart than their elements: [law_layouts]
   draws it in about one case in six. *)
let gapped_example = { (fixed D.(Any Float64) 8 3) with how = Padded }

(* One case of each layout and side the guard law covers, and one past a block
   of 64. *)
let guard_examples =
  let c how n = { (fixed D.(Any Float32) n 3) with how } in
  Support.
    [
      (c Reversed 17, After);
      (c Stepped 17, After);
      (c Transposed 17, Before);
      (c Contiguous 65, Before);
    ]

(* The suite *)

let dtype_name = Format.asprintf "%a" pp_dtype

(* What nx_cpu.mli's Matrices section states, under one target table, in its
   order. *)
(* Below every crossover to the two-stage reduction, the values of a call
   without vectors are those of the one with them, bit for bit. *)
let test_values_alone (b : Support.backend) n =
  let same what x routine =
    match (run b (routine true) [| x |], run b (routine false) [| x |]) with
    | Some y, Some y' -> equal ~msg:what same_bits (bits y.(0)) (bits y'.(0))
    | _ -> fail "the kernels decline it"
  in
  List.iter
    (fun dt ->
      let c = fixed dt n (n + 3) in
      let _, _, x = svd_operand c in
      same "eigh" (eigh_operand c) (fun v -> Eigh v);
      same "svd" x (fun v -> Svd (if v then Some Nx_kernel.Reduced else None)))
    D.[ Any Float32; Any Float64; Any Complex64; Any Complex128 ]

let cpu (b : Support.backend) =
  let run f x = b.around (fun () -> f x) in
  let test name f = test name (fun () -> b.around (f b)) in
  let cases name f =
    cases name ~id:dtype_name dtypes (fun dt -> b.around (fun () -> f b dt))
  in
  group b.name
    [
      group "matrices"
        [
          prop ~count:100 ~examples:guard_examples
            "reads and writes no byte past its operands and results, whatever \
             pages lie beside them"
            guard_cases
            (run (law_guards b));
          prop ~examples:[ gapped_example ]
            "bits are the same whatever the layout" case
            (run (law_layouts_qr b));
          cases
            "bits are the same whatever the threads, every routine at every \
             dtype"
            test_cpu_threads;
          cases "bits are the same whatever the threads a matrix's units run on"
            test_cpu_units;
        ];
      group "cholesky"
        [
          prop
            ~examples:(List.map (fun dt -> fixed dt 272 0) dtypes)
            "the factor is within γ(n + 1)" case
            (run (law_cholesky bounds b));
          prop "the Upper factor is the Lower one's conjugate transpose" case
            (run (law_upper b));
        ];
      group "lu"
        [
          prop "the factors are within γ(2k)" case (run (law_lu bounds b));
          test
            "the factors of a pivot whose reciprocal is subnormal are within \
             their bound"
            (test_huge_pivot bounds);
        ];
      group "qr"
        [ prop "the factors are within γ(k(2m + 10))" case (run (law_qr b)) ];
      group "solve_triangular"
        [
          prop "a solve is within γ(2n)" case (run (law_solve bounds b));
          prop "a solve into its operand gives a fresh destination's bits" case
            (run (law_solve_aliased b));
        ];
      group "eigh"
        [
          prop "the results are within γ(16n)" case (run (law_eigh bounds b));
          prop "the eigenvalues are within γ(16n) ‖a‖₂" case
            (run (law_eigh_spectrum b));
          test "the eigenvalues at large orders are within their bound"
            test_eigh_large;
          test
            "the eigenvalues through the two-stage reduction are within their \
             bound"
            test_eigh_two_stage;
          test
            "the eigenvalues of a secular equation with a root beside its pole \
             are within their bound"
            test_eigh_secular;
        ];
      group "svd"
        [
          prop "the results are within γ(16 max (m, n) + 100)" case
            (run (law_svd bounds b));
          prop
            "the results on parts at the least subnormal, below the least \
             normal and near 1 are within their bound"
            spread
            (run (law_svd_spread bounds b));
          test
            "the results on a row whose rest is below the least normal number \
             over u are within their bound"
            test_svd_tiny_rows;
          test
            "the results on a row whose rest is the least subnormal are within \
             their bound"
            (test_svd_spread_row bounds);
          cases
            "the results on matrices of rank 10 at 2^400 over rows of the \
             least subnormal are within their bound"
            (test_svd_deficient bounds);
          cases
            "the results on 16384 matrices of order 2 are within their bound"
            (test_svd_pairs bounds);
          cases
            "the results on matrices of order 2 whose rotations traded two \
             states are within their bound"
            (test_svd_cycles bounds);
          test
            "the vectors on a bidiagonal whose merges deflate are within their \
             bound"
            test_svd_deflation;
          prop "the values are within γ(16 max (m, n) + 100) ‖a‖₂" case
            (run (law_svd_spectrum b));
          test "the values at large orders are within their bound"
            test_svd_large;
          test
            "the values through the two-stage reduction are within their bound"
            test_svd_two_stage;
        ];
      Windtrap.cases
        "the values of eigh and svd without vectors have the bits of those \
         with them"
        ~id:string_of_int
        [ 1; 2; 25; 26; 60; 127 ]
        (test_values_alone b);
      group "eig"
        [
          prop ~examples:[ real_pair ] "the results are within γ(16n)" case
            (run (law_eig bounds b));
          test "the results on a graded cycle are within their bound"
            test_eig_graded_cycle;
          test
            "the results on a subnormal matrix with a complex pair are within \
             their bound"
            test_eig_subnormal_pair;
          prop ~examples:[ twice_i; stalls_x86 ]
            "the eigenvalues of a normal matrix are within γ(16n) ‖a‖_F" case
            (run (law_eig_spectrum b));
          test
            "the eigenvalues of two rotation blocks coupled by 2^-43 are \
             within their bound"
            test_eig_stalled;
          test "the eigenvalues of a graded matrix are balanced"
            test_eig_balanced;
          test
            "the eigenvalues of a matrix spanning the exponent range are \
             balanced before it is scaled"
            test_eig_extremes;
          test "the eigenvalues of Wilkinson's matrices are eigh's"
            test_wilkinson;
        ];
      group "scaled matrices"
        [
          test
            "eigh's, qr's and svd's results on matrices scaled below the least \
             normal number and near the largest are within their bounds"
            (test_scaled bounds);
        ];
    ]

(* The test hooks that no law's assertion holds, run once *)

(* An svd of a float64 matrix of order 200 with its vectors, through the
   two-stage reduction: one Back step for u and one for vh. *)
let test_two_back_steps () =
  if Nx_cpu.most_threads () = 1 then skip ~reason:"one thread" ();
  Nx_cpu.with_two_stage 128 (fun () ->
      let c = fixed D.(Any Float64) 200 200 in
      let _, _, s = svd_operand c in
      let was = Nx_cpu.two_stage_splits Nx_cpu.Back in
      ignore
        (Option.get (run Support.cpu (Svd (Some Nx_kernel.Reduced)) [| s |]));
      equal int (was + 2) (Nx_cpu.two_stage_splits Nx_cpu.Back))

let test_one_thread () =
  equal int ~msg:"under one_thread" 1 (Nx_cpu.one_thread Nx_cpu.most_threads);
  equal int ~msg:"after a nested one_thread returns" 1
    (Nx_cpu.one_thread (fun () ->
         Nx_cpu.one_thread ignore;
         Nx_cpu.most_threads ()))

let hooks =
  group "test hooks"
    [
      test "two_stage_splits counts an svd with vectors' two Back steps"
        test_two_back_steps;
      test "most_threads is 1 under one_thread, nested ones included"
        test_one_thread;
    ]

(* The references' division *)

(* A float32 number: a sign, an exponent from below the least subnormal's
   to past the largest finite's, a mantissa; under [tiny], below 2^-102,
   where nx_kinds.h's Fdiv scales a dividend both of whose parts lie. *)
let float32 ~tiny =
  let open Gen in
  let* e = if tiny then int_range (-150) (-103) else int_range (-150) 128 in
  let* m = int_range 0 0x7FFFFF in
  let+ negative = bool in
  let x = Float.ldexp (1. +. Float.ldexp (float_of_int m) (-23)) e in
  Int32.float_of_bits (Int32.bits_of_float (if negative then -.x else x))

let complex ~tiny =
  let open Gen in
  let* re = float32 ~tiny in
  let+ im = float32 ~tiny in
  { Complex.re; im }

let quotients =
  let pp ppf ((x : Complex.t), (d : Complex.t)) =
    Format.fprintf ppf "(%h, %h) / (%h, %h)" x.re x.im d.re d.im
  in
  Gen.with_pp pp
    (let open Gen in
     let* tiny = bool in
     let* x = complex ~tiny in
     let+ d = complex ~tiny:false in
     (x, d))

(* The bit references' complex division, at gradual underflow, gives
   nx.cpu's Fdiv's bits, any NaN as one. A divisor of no imaginary part
   is left out: there the references divide each part by its real part,
   as a routine divides by Cholesky's real diagonal. *)
let law_divd ((x : Complex.t), (d : Complex.t)) =
  assume (d.im <> 0.);
  cover "a dividend below 2^-102 in both parts"
    (Float.abs x.re < 0x1p-102 && Float.abs x.im < 0x1p-102);
  cover "a divisor whose imaginary part is the larger"
    (Float.abs d.im > Float.abs d.re);
  let bits32 f =
    if Float.is_nan f then 0x7FC00000
    else Int32.to_int (Int32.bits_of_float f) land 0xFFFFFFFF
  in
  let ar = arith ~underflow:Support.Gradual D.(Any Complex64) in
  let got = (divd ar [| x |] d).(0) in
  let want =
    Nx_kinds_support.c64 "fdiv" (Array.map bits32 [| x.re; x.im; d.re; d.im |])
  in
  let canonical b = bits32 (Int32.float_of_bits (Int32.of_int b)) in
  equal (pair int int)
    (canonical want.(0), canonical want.(1))
    (bits32 got.re, bits32 got.im)

let () =
  exit
    (Windtrap.run "nx_cpu.linalg"
       (List.map cpu Support.cpus
       @ [
           hooks;
           prop "the bit references' complex division is Fdiv's" quotients
             law_divd;
         ]))
