(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.metal's spectral routines, as nx_metal.mli states them, on the machine's
   Metal GPU 0, skipping without one: each result against its defining relation
   within nx.metal's bound, on the suite's cases; the bits of a matrix the same
   however its steps split into launches and whatever its batch; a matrix past
   an iteration's limit NaN alone; an operand's results those of a′, its
   subnormal elements zeros of their sign; calls in a loop holding one call's
   workspace; the plans of large calls within a launch's budget. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module Support = Nx_kernels_support
module Plan = Nx_metal.Plan
module K = Nx_metal.Kernels

let declared = Nx_metal_support.declared

open Linalg_cases
open Linalg_laws

(* nx_metal.mli's bounds: ν(k) = k 2^-126. *)
let bounds =
  {
    cholesky = (fun n -> n + 1);
    lu = (fun k -> k + 2);
    solve = (fun n -> n + 2);
    alone = (fun ~e dt k -> epsilon ~underflow:Support.Flush ~e dt k);
    positive = true;
  }

let metal = Nx_metal_support.backend
let floats = D.[ Any Float32; Any Complex64 ]
let pp_dt = Format.asprintf "%a" pp_dtype

(* The demand that a law's cases take each of [floats]. *)
let cover_dtype dt = List.iter (fun d -> cover (pp_dt d) (d = dt)) floats

let on f c =
  let b = metal () in
  b.around (fun () -> f b c)

(* Calls *)

(* [r]'s answer on [x], and its results on nx.metal's device, of the dtypes and
   shapes [run] gives them. *)
let call (b : Support.backend) r (A.Any x) =
  let module Kn = (val b.kernels) in
  let module Shape = Nx_kernel.Shape in
  let x = Support.on b x in
  let dt = A.dtype x in
  let shape = Iarray.to_array (L.shape (A.layout x)) in
  let make d s = A.create b.device d (Iarray.of_array s) in
  let ok = Result.get_ok in
  match r with
  | Eigh vectors ->
      let sw, sv = ok (Shape.eigh shape) in
      let w = make D.Float32 sw in
      if vectors then
        let v = make dt sv in
        (Kn.eigh ~w ~v x, [| A.Any w; A.Any v |])
      else (Kn.eigh ~w x, [| A.Any w |])
  | Svd None ->
      let ss, _, _ = ok (Shape.svd Reduced shape) in
      let s = make D.Float32 ss in
      (Kn.svd ~s x, [| A.Any s |])
  | Svd (Some f) ->
      let ss, su, sv = ok (Shape.svd f shape) in
      let s = make D.Float32 ss and u = make dt su and vh = make dt sv in
      (Kn.svd ~s ~vectors:(~u, ~vh) x, [| A.Any s; A.Any u; A.Any vh |])
  | Eig vectors ->
      let sw, sv = ok (Shape.eigh shape) in
      let w = make D.Complex64 sw in
      if vectors then
        let v = make D.Complex64 sv in
        (Kn.eig ~w ~v x, [| A.Any w; A.Any v |])
      else (Kn.eig ~w x, [| A.Any w |])
  | Cholesky _ | Lu | Qr _ | Solve _ -> invalid_arg "call: not spectral"

(* The results' bits of [r] on [x], which nx.metal computes. *)
let results b r x =
  match call b r x with
  | A.Done, ys -> Array.map bits ys
  | got, _ -> failf "the call answered %a" pp_answer got

(* The results' bits of eig with [v] on [x], which nx.metal computes, and each
   matrix's counts of the stops that ended its multishift QR's launches, of the
   kinds [ends] names, through the planner's destination for tests. *)
let ends =
  [|
    "its allowance";
    "its epoch's windows";
    "an early deflation";
    "a sweep's end";
    "its double-shift sweeps' cap";
    "the iteration's end";
    "a full log";
  |]

let eig_ends (b : Support.backend) (A.Any x) =
  let x = Support.on b x in
  let shape = Iarray.to_array (L.shape (A.layout x)) in
  let sw, sv = Result.get_ok (Nx_kernel.Shape.eigh shape) in
  let make d s = A.Any (A.create b.device d (Iarray.of_array s)) in
  let batch = Array.sub shape 0 (Array.length shape - 2) in
  let nb = Array.fold_left ( * ) 1 batch in
  let counts =
    A.create b.device D.Int32 (Iarray.of_array [| nb; Array.length ends |])
  in
  let written = [| make D.Complex64 sw; make D.Complex64 sv; A.Any counts |] in
  let facts =
    Nx_metal.Operands.v ~dsts:(Iarray.of_array written)
      (Iarray.of_array [| Nx_kernel.Plain x |])
  in
  match Nx_metal.Spectral.eig ~gpu:(Nx_metal.gpu b.device) facts with
  | Ok (Some p) ->
      equal ~msg:"eig's answer" answer A.Done
        (Nx_metal.call b.device ~written:(Iarray.of_array written)
           ~read:(Iarray.of_array [| A.Any x |])
           p);
      ( Array.map bits (Array.sub written 0 2),
        Array.map Int32.to_int (A.to_array (Support.host counts)) )
  | Ok None | Error _ -> failf "eig planned no call"

let numbers a =
  Array.fold_left (fun k x -> if Float.is_nan x then k else k + 1) 0 a

(* NaN's bits are not stated: any NaN reads as one. *)
let one_nan a = Array.map (fun x -> if Float.is_nan x then Float.nan else x) a

let same_results ~msg want got =
  Array.iteri
    (fun k w ->
      equal
        ~msg:(Printf.sprintf "%s: result %d" msg k)
        same_bits (one_nan w)
        (one_nan got.(k)))
    want

(* [f ()] and the counts of each of [ks]' launches it planned. *)
let launches_of ks f =
  let y, traced = Plan.traced f in
  let count k =
    List.length (List.filter (fun (t : Plan.traced) -> t.kernel = k) traced)
  in
  (y, List.map count ks)

(* [f ()] and the count of [k]'s launches it planned. *)
let launches k f =
  let y, counts = launches_of [ k ] f in
  (y, List.hd counts)

(* [f ()] under the limits [~sweeps], [~steps], [~qr], [~passes] and [~secular],
   the initial ones restored after. *)
let limited ?(sweeps = 60) ?(steps = max_int) ?(qr = 30) ?(passes = 256)
    ?(secular = 30) f =
  Fun.protect
    ~finally:(fun () ->
      Nx_metal.bound_iterations ~sweeps:60 ~steps:max_int ~qr:30 ~passes:256
        ~secular:30)
    (fun () ->
      Nx_metal.bound_iterations ~sweeps ~steps ~qr ~passes ~secular;
      f ())

(* Budgets from one launch's 50 ms down, each a third of the last. *)
let budgets = List.init 12 (fun i -> Plan.budget /. (3. ** float_of_int i))

(* At each budget down to the first at which [r] on [x] declines, it gives the
   bits it gives at the default, the first. Those bits, and the launches of [k],
   or of every kernel without [k], it planned at the default and the most it
   planned at any budget. *)
let check_splits ~msg b ?k r x =
  let want = ref [||] and first = ref 0 and most = ref 0 in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      let rec go = function
        | [] -> ()
        | s :: rest -> (
            Plan.bound_budget s;
            let (got, ys), n =
              match k with
              | Some k -> launches k (fun () -> call b r x)
              | None ->
                  let y, traced = Plan.traced (fun () -> call b r x) in
                  (y, List.length traced)
            in
            match got with
            | A.Declined when s < Plan.budget -> ()
            | A.Done ->
                let got = Array.map bits ys in
                if s = Plan.budget then begin
                  want := got;
                  first := n
                end
                else
                  same_results
                    ~msg:(Printf.sprintf "%s at a budget of %g s" msg s)
                    !want got;
                most := max !most n;
                go rest
            | got -> failf "%s: the call answered %a" msg pp_answer got)
      in
      go budgets);
  (!want, !first, !most)

(* Bounds *)

(* Of singular's a past Jacobi's extents, of 33 to 80 rows or columns and as
   many or fewer of the other, the values alone are |σ|'s within svd_bound max
   |σ|, and svd's relations hold, reduced or complete. *)
let law_svd_past_jacobi (b : Support.backend) c =
  let dt = if is_complex c.dt then D.Any Complex64 else D.Any Float32 in
  let big = 33 + (c.n mod 48) in
  let small =
    match c.seed mod 3 with
    | 0 -> big
    | 1 -> 33 + (c.r mod (big - 32))
    | _ -> 1 + (c.r mod 32)
  in
  let m, n = if c.seed / 3 mod 2 = 0 then (big, small) else (small, big) in
  let f = factors c in
  cover "a square matrix" (m = n);
  cover "Q R first, Jacobi" (big > small && small <= 32);
  cover "Q R first of a tall matrix, divide and conquer" (m > n && n > 32);
  cover "Q R first of a wide matrix, divide and conquer" (n > m && m > 32);
  cover "complete factors past 32" (small > 32 && big > small && f = Complete);
  let r = Random.State.make [| c.seed |] in
  let draw = [| repeating; clustered; graded |].(c.seed / 6 mod 3) in
  let sigma = Array.init small (draw r) in
  let x = singular dt ~m ~n r sigma in
  check_singular b ~vectors:Unchecked dt ~m ~n x sigma;
  Option.iter
    (fun y ->
      let uc, vr = svd_columns f ~m ~n in
      check_svd ~underflow:b.underflow dt ~e:0 ~count:1 ~m ~n ~uc ~vr (values x)
        (values y.(0))
        (values y.(1))
        (values y.(2)))
    (run b (Svd (Some f)) [| x |])

(* svd of orders 40 and 70, and of a tall and a wide matrix, whose reduction
   meets columns and rows of zeros, or of parts whose squares are below the
   least normal number, and whose Golub-Kahan matrix has many values at or near
   0, whose vectors' halves may vanish: the zero matrix, one of rank 8, values
   graded from 1 to 1e-30, two clusters, and half the values below 1e-6. The
   residual then rests on the halves' QR taking its columns in descending order
   of σ: in ascending order it is 1e7 u at rank 8. *)
let test_svd_deficient_past_jacobi dt =
  let b = metal () in
  let r = Random.State.make [| 26 |] in
  let relations ~m ~n x f =
    Option.iter
      (fun y ->
        let uc, vr = svd_columns f ~m ~n in
        check_svd ~underflow:b.underflow dt ~e:0 ~count:1 ~m ~n ~uc ~vr
          (values x)
          (values y.(0))
          (values y.(1))
          (values y.(2)))
      (run b (Svd (Some f)) [| x |])
  in
  b.around (fun () ->
      List.iter
        (fun (m, n) ->
          let k = Int.min m n in
          let part i = float_of_int i /. float_of_int (k - 1) in
          List.iter
            (fun value ->
              let sigma = Array.init k value in
              let x = singular dt ~m ~n r sigma in
              check_singular b ~vectors:Unchecked dt ~m ~n x sigma;
              List.iter (relations ~m ~n x) [ Nx_kernel.Reduced; Complete ])
            [
              Fun.const 0.;
              (fun i -> if i < 8 then 1. /. float_of_int (i + 1) else 0.);
              (fun i -> 10. ** (-30. *. part i));
              (fun i -> if 2 * i < k then 1. else 1e-3);
              (fun i -> if 2 * i < k then 1. else 1e-6 *. part i);
            ])
        [ (40, 40); (70, 70); (75, 40); (40, 75) ])

(* svd past the products' blocks of 128 columns finds known values, its vectors'
   relations on sampled elements: an order past one block, a tall and a wide
   matrix past two. *)
let test_svd_blocks dt =
  let b = metal () in
  let r = Random.State.make [| 27 |] in
  b.around (fun () ->
      List.iter
        (fun (m, n, draw) ->
          let sigma = Array.init (Int.min m n) (draw r) in
          check_singular b ~vectors:(Sampled 64) dt ~m ~n
            (singular dt ~m ~n r sigma)
            sigma)
        [ (161, 161, graded); (300, 257, clustered); (129, 300, repeating) ])

let alone f x =
  let b = metal () in
  b.around (fun () -> f b x)

let test_svd_small () =
  let b = metal () in
  b.around (fun () ->
      test_svd_tiny_rows b ();
      test_svd_spread_row bounds b ())

(* svd of two matrices at shapes from 1 to 32 rows and columns, whose Jacobi
   groups hold from one matrix to a group's threads of them. *)
let test_svd_shapes dt =
  let b = metal () in
  let sizes = [ 1; 2; 3; 5; 8; 13; 26; 31; 32 ] in
  let check m n =
    let r = Random.State.make [| m; n |] in
    let v = Array.init (2 * m * n) (fun _ -> draw r dt) in
    let x = of_values dt [| 2; m; n |] v in
    match (run b (Svd (Some Reduced)) [| x |], run b (Svd None) [| x |]) with
    | Some y, Some y' ->
        let k = min m n and s = values y.(0) in
        check_svd ~underflow:b.underflow dt ~e:0 ~count:2 ~m ~n ~uc:k ~vr:k v s
          (values y.(1))
          (values y.(2));
        check_values bounds dt ~e:0 ~count:2 ~m ~n v s (values y'.(0))
    | _ -> failf "svd of %d x %d declined" m n
  in
  b.around (fun () -> List.iter (fun m -> List.iter (check m) sizes) sizes)

(* svd by Jacobi at every order from 1 to 32, square, tall and wide, reduced and
   complete: a batch of four matrices, one of a third of the full rank, one
   graded from 1 to 2^-60, one of two clusters and one drawn, which converge in
   different sweeps in one group or several. *)
let test_jacobi_orders dt =
  let b = metal () in
  let check m n =
    let r = Random.State.make [| m; n; 1 |] in
    let k = Int.min m n in
    let known sigma = values (singular dt ~m ~n r (Array.init k sigma)) in
    let v =
      Array.concat
        [
          known (fun i -> if 3 * i < k then 1. +. float_of_int i else 0.);
          known (graded r);
          known (clustered r);
          Array.init (m * n) (fun _ -> draw r dt);
        ]
    in
    let x = of_values dt [| 4; m; n |] v in
    List.iter
      (fun f ->
        match run b (Svd (Some f)) [| x |] with
        | None -> failf "svd of %d x %d declined" m n
        | Some y ->
            let uc, vr = svd_columns f ~m ~n in
            check_svd ~underflow:b.underflow dt ~e:0 ~count:4 ~m ~n ~uc ~vr
              (values x)
              (values y.(0))
              (values y.(1))
              (values y.(2)))
      [ Nx_kernel.Reduced; Complete ]
  in
  b.around (fun () ->
      for k = 1 to 32 do
        check k k;
        if k < 32 then begin
          check 32 k;
          check k 32
        end
      done)

let bounds_laws () =
  group "each result meets its relation within its bound"
    [
      prop "eigh within γ(16n)" case (on (law_eigh bounds));
      prop "eigh finds a known spectrum" case (on law_eigh_spectrum);
      prop "svd within γ(16 max (m, n) + 100)" case (on (law_svd bounds));
      prop "svd finds a known spectrum" case (on law_svd_spectrum);
      prop "svd past 32 within its bound" case (on law_svd_past_jacobi);
      cases "svd of deficient, graded and clustered matrices" ~id:pp_dt floats
        test_svd_deficient_past_jacobi;
      cases "svd past the products' blocks" ~id:pp_dt floats test_svd_blocks;
      prop
        "svd of parts at the least subnormal, below the least normal and near 1"
        spread
        (on (law_svd_spread bounds));
      test
        "svd of a row whose rest is below the least normal number over u, or \
         the least subnormal"
        test_svd_small;
      cases "svd at every small shape that shares a group" ~id:pp_dt floats
        test_svd_shapes;
      cases "svd at every order Jacobi takes, deficient and graded" ~id:pp_dt
        floats test_jacobi_orders;
      cases
        "svd of matrices of rank 10 at 2^50 over rows of the least subnormal"
        ~id:pp_dt floats
        (alone (test_svd_deficient bounds));
      cases "svd of 16384 matrices of order 2" ~id:pp_dt floats
        (alone (test_svd_pairs bounds));
      prop ~examples:[ real_pair ] "eig within γ(16n)" case
        (on (law_eig bounds));
      prop "eig finds a known spectrum" case (on law_eig_spectrum);
    ]

(* Splitting *)

(* Batches of more of Jacobi's groups than a launch at a small budget holds. *)
let test_jacobi_splits dt =
  let b = metal () in
  let r = Random.State.make [| 5 |] and cx = is_complex dt in
  b.around (fun () ->
      let n = 5 and count = 600 in
      let x =
        of_values dt [| count; n; n |]
          (Array.concat (List.init count (fun _ -> hermitian r dt n)))
      in
      let k = if cx then K.Sp_eigh_jacobi_c64 else K.Sp_eigh_jacobi_f32 in
      let _, _, most = check_splits ~msg:"eigh" b ~k (Eigh true) x in
      greater ~msg:"eigh's launches at the least budget" int ~than:1 most;
      let m = 6 and n = 4 in
      let x =
        of_values dt [| count; m; n |]
          (Array.init (count * m * n) (fun _ -> draw r dt))
      in
      let k = if cx then K.Sp_svd_jacobi_c64 else K.Sp_svd_jacobi_f32 in
      let _, _, most = check_splits ~msg:"svd" b ~k (Svd (Some Reduced)) x in
      greater ~msg:"svd's launches at the least budget" int ~than:1 most)

(* The cyclic permutation of order [n], each row i's one element at column i + 1
   modulo n: the standard shifts stall on it, so that the exceptional ones
   run. *)
let cyclic n =
  Array.init (n * n) (fun p ->
      if p mod n = ((p / n) + 1) mod n then Complex.one else Complex.zero)

(* eig's QR in slices of at most 1, 3 and 7 sweeps, each a launch, gives the
   bits of one slice of all of them, on dense matrices and cyclic permutations,
   at the initial limit and at 10 sweeps in all, which some of them pass; and
   slices a small budget makes give them too. Past order 75, a dense matrix's
   small blocks in slices of 1 and 7 sweeps, launches of which end at that cap,
   give the bits of the library's launches. *)
let test_eig_slices dt =
  let b = metal () in
  let r = Random.State.make [| 7 |] in
  let k = if is_complex dt then K.Sp_eig_qr_c64 else K.Sp_eig_qr_f32 in
  let dense n = Array.init (n * n) (fun _ -> draw r dt) in
  b.around (fun () ->
      let mats =
        List.concat_map
          (fun n -> [ (n, cyclic n); (n, dense n) ])
          [ 3; 4; 5; 8 ]
      in
      let failed = ref 0 and converged = ref 0 in
      List.iter
        (fun qr ->
          let limit = qr * 10 in
          List.iter
            (fun (n, v) ->
              let x = of_values dt [| n; n |] v in
              let want, one =
                limited ~qr (fun () ->
                    launches k (fun () -> results b (Eig false) x))
              in
              equal ~msg:"slices of all the sweeps" int 1 one;
              if Array.exists Float.is_nan want.(0) then incr failed
              else incr converged;
              List.iter
                (fun slice ->
                  let got, sliced =
                    limited ~qr ~steps:slice (fun () ->
                        launches k (fun () -> results b (Eig false) x))
                  in
                  let msg =
                    Printf.sprintf "order %d, limit %d, slices of %d" n limit
                      slice
                  in
                  equal ~msg:(msg ^ ": launches") int
                    ((limit + slice - 1) / slice)
                    sliced;
                  same_results ~msg want got)
                [ 1; 3; 7 ])
            mats)
        [ 30; 1 ];
      greater ~msg:"matrices past the limit" int ~than:0 !failed;
      greater ~msg:"matrices that converge" int ~than:0 !converged;
      let _, _, most =
        check_splits ~msg:"order 8" b ~k (Eig false)
          (of_values dt [| 8; 8 |] (dense 8))
      in
      greater ~msg:"slices at the least budget" int ~than:1 most;
      let n = 80 in
      let x = of_values dt [| n; n |] (dense n) in
      let want, _ = eig_ends b x in
      equal ~msg:"order 80 converges" int
        (Array.length want.(0))
        (numbers want.(0));
      List.iter
        (fun slice ->
          let msg = Printf.sprintf "order %d, slices of %d" n slice in
          let got, counts = limited ~steps:slice (fun () -> eig_ends b x) in
          greater
            ~msg:(msg ^ ": launches ended at " ^ ends.(4))
            int ~than:0 counts.(4);
          same_results ~msg want got)
        [ 1; 7 ])

(* G T G⁻¹ of order [n], T tridiagonal of ones (times 1 + i on complex [dt]) and
   G = diag 2^(s i): balancing scales it in passes that grow with [s], 1 at s =
   1 and 8 at s = 5 and n = 8 by LAPACK's xGEBAL. *)
let ramped dt n ~s =
  let one =
    if is_complex dt then { Complex.re = 1.; im = 1. } else Complex.one
  in
  Array.init (n * n) (fun p ->
      let i = p / n and j = p mod n in
      if abs (i - j) > 1 then Complex.zero
      else
        let x = Float.ldexp 1. (s * (i - j)) in
        Complex.mul one { Complex.re = x; im = 0. })

(* P u Pᵀ of the order-[n] matrix [u], P a permutation by [r]. *)
let permuted r n u =
  let p = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Random.State.int r (i + 1) in
    let x = p.(i) in
    p.(i) <- p.(j);
    p.(j) <- x
  done;
  Array.init (n * n) (fun q -> u.((p.(q / n) * n) + p.(q mod n)))

(* P u Pᵀ of order [n], u upper triangular but for a dense block in rows and
   columns [3, n − 4] and P a permutation by [r]: balancing isolates rows from
   the bottom, then columns from the top, before it scales the block. *)
let isolating r dt n =
  permuted r n
    (Array.init (n * n) (fun p ->
         let i = p / n and j = p mod n in
         let block = i >= 3 && j >= 3 && i <= n - 4 && j <= n - 4 in
         if i <= j || block then draw r dt else Complex.zero))

(* P t Pᵀ of order [n], t triangular, upper where [upper], and P a permutation
   by [r]: isolation's worst case, which ends with no block left to scale. *)
let triangle r dt n ~upper =
  permuted r n
    (Array.init (n * n) (fun p ->
         let i = p / n and j = p mod n in
         if if upper then i <= j else i >= j then draw r dt else Complex.zero))

(* Balancing's isolation and scaling, each launch at most 1, 2 and 3 of their
   steps, give the bits of a launch of all of them, in as many launches as their
   steps need: on matrices that isolate rows and columns, on permuted triangles,
   which isolate every index, and on one whose scaling takes 8 passes. *)
let test_balance_splits dt =
  let b = metal () in
  let r = Random.State.make [| 9 |] and cx = is_complex dt in
  let iso = if cx then K.Sp_eig_iso_c64 else K.Sp_eig_iso_f32 in
  let rows = if cx then K.Sp_eig_rows_c64 else K.Sp_eig_rows_f32 in
  let n = 12 and passes = 10 in
  let mats =
    [
      ("isolating", isolating r dt n);
      ("isolating", isolating r dt n);
      ("upper triangle", triangle r dt n ~upper:true);
      ("lower triangle", triangle r dt n ~upper:false);
      ("slow", ramped dt n ~s:5);
    ]
  in
  b.around (fun () ->
      List.iter
        (fun (name, v) ->
          let x = of_values dt [| n; n |] v in
          let want = limited ~passes (fun () -> results b (Eig false) x) in
          List.iter
            (fun steps ->
              let got, counts =
                limited ~steps ~passes (fun () ->
                    launches_of [ iso; rows ] (fun () ->
                        results b (Eig false) x))
              in
              let isos = List.nth counts 0 and scales = List.nth counts 1 in
              let msg = Printf.sprintf "%s, %d steps a launch: %s" name steps in
              let each total = (total + steps - 1) / steps in
              equal
                ~msg:(msg "isolation's launches")
                int
                (2 * each (n + 1))
                isos;
              equal ~msg:(msg "scaling's launches") int
                (each (passes * (n + 1)))
                scales;
              same_results ~msg:(msg "bits") want got)
            [ 1; 2; 3 ])
        mats)

(* eigh past 32, its reduction's panels, divide and conquer's merges and the
   back-transformation, gives the bits of the default budget at budgets that
   split its steps into more launches: matrices of order 70, two full panels and
   part of a third, merged at two levels, with the vectors and without, more of
   them than a launch's groups at a small budget hold. *)
let test_eigh_splits dt =
  let b = metal () in
  let r = Random.State.make [| 14 |] in
  let n = 70 and count = 300 in
  let x =
    of_values dt [| count; n; n |]
      (Array.concat (List.init count (fun _ -> hermitian r dt n)))
  in
  b.around (fun () ->
      List.iter
        (fun (rt, name) ->
          let want, first, most = check_splits ~msg:name b rt x in
          Array.iteri
            (fun k y ->
              equal
                ~msg:(Printf.sprintf "%s: result %d's numbers" name k)
                int (Array.length y) (numbers y))
            want;
          greater
            ~msg:(name ^ ": launches at the least budget")
            int ~than:first most)
        [ (Eigh true, "eigh"); (Eigh false, "eigh's values") ])

(* svd's bidiagonal reduction gives the bits of the default budget at budgets
   that split its steps into more launches, among them some that start inside a
   matrix, whose ticket then counts its blocks over two launches: 300 matrices
   of order 70, two full panels and part of a third, of up to 3 blocks a
   step. *)
let test_bidiagonal_splits dt =
  let b = metal () in
  let r = Random.State.make [| 25 |] in
  let n = 70 and count = 300 in
  let x =
    of_values dt [| count; n; n |]
      (Array.init (count * n * n) (fun _ -> draw r dt))
  in
  let col, row =
    if is_complex dt then K.(Sp_bd_col_c64, Sp_bd_row_c64)
    else K.(Sp_bd_col_f32, Sp_bd_row_f32)
  in
  (* Whether a launch's first unit is a block past its matrix's first. *)
  let inside (t : Plan.traced) =
    let word i = Int64.to_int (Bytes.get_int64_le t.words (8 * i)) in
    let from =
      word K.sp_bd_col_j0 + word K.sp_bd_col_i + Bool.to_int (t.kernel = row)
    in
    let blocks = ((n + 31) / 32) - (from / 32) in
    word K.sp_bd_col_first mod blocks <> 0
  in
  b.around (fun () ->
      let _, first, most = check_splits ~msg:"svd's values" b (Svd None) x in
      greater ~msg:"launches at the least budget" int ~than:first most;
      Fun.protect
        ~finally:(fun () -> Plan.bound_budget Plan.budget)
        (fun () ->
          Plan.bound_budget (Plan.budget /. 81.);
          let _, traced = Plan.traced (fun () -> results b (Svd None) x) in
          List.iter
            (fun (k, name) ->
              let starts (t : Plan.traced) = t.kernel = k && inside t in
              greater
                ~msg:(name ^ " launches that start inside a matrix")
                int ~than:0
                (List.length (List.filter starts traced)))
            [ (col, "column"); (row, "row") ]))

(* svd's vectors past 32, of a batch of tall matrices with complete factors,
   give the bits of the default budget at budgets that split their steps. *)
let test_vector_splits dt =
  let b = metal () in
  let r = Random.State.make [| 28 |] in
  let m = 70 and n = 40 and count = 40 in
  let x =
    of_values dt [| count; m; n |]
      (Array.init (count * m * n) (fun _ -> draw r dt))
  in
  b.around (fun () ->
      let _, first, most =
        check_splits ~msg:"svd's vectors" b (Svd (Some Complete)) x
      in
      greater ~msg:"launches at the least budget" int ~than:first most)

(* Bisection, each launch at most 7, 50 and 300 of its steps, gives the bits of
   a launch of all of them, in as many launches as a value's 128 halvings of a
   test and a Sturm count each, and its last test, need: svd's values of two 40
   x 33 matrices, a Golub-Kahan matrix of order 66 each. *)
let test_bisect_splits dt =
  let b = metal () in
  let r = Random.State.make [| 10 |] in
  let m = 40 and n = 33 in
  let x =
    of_values dt [| 2; m; n |] (Array.init (2 * m * n) (fun _ -> draw r dt))
  in
  b.around (fun () ->
      let want = results b (Svd None) x in
      List.iter
        (fun steps ->
          let got, count =
            limited ~steps (fun () ->
                launches K.Sp_tri_bisect (fun () -> results b (Svd None) x))
          in
          let msg = Printf.sprintf "%d steps a launch: %s" steps in
          let total = (128 * ((2 * n) + 1)) + 1 in
          equal ~msg:(msg "launches") int ((total + steps - 1) / steps) count;
          same_results ~msg:(msg "bits") want got)
        [ 7; 50; 300 ])

(* Divide and conquer's roots, each launch at most 1, 2 and 3 of a root's steps,
   give the bits of one launch of them all, in as many launches as a root's
   start and 30 secular steps need, at each of order 70's two merge levels,
   beside the weights' and the vectors' launch. *)
let test_secular_splits dt =
  let b = metal () in
  let r = Random.State.make [| 15 |] in
  let n = 70 and count = 2 in
  let x =
    of_values dt [| count; n; n |]
      (Array.concat (List.init count (fun _ -> hermitian r dt n)))
  in
  b.around (fun () ->
      let want = results b (Eigh true) x in
      List.iter
        (fun steps ->
          let got, launched =
            limited ~steps (fun () ->
                launches K.Sp_dc_secular (fun () -> results b (Eigh true) x))
          in
          let msg = Printf.sprintf "%d steps a launch: %s" steps in
          let roots = (31 + steps - 1) / steps in
          equal ~msg:(msg "launches") int (2 * (roots + 2)) launched;
          same_results ~msg:(msg "bits") want got)
        [ 1; 2; 3 ])

(* Deflation's decisions, each launch at most 1, 2 and 3 of a merge's steps,
   give the bits of one launch of them all, in as many launches as a merge's
   values and its end need: 64 and 70 at order 70's two merge levels. *)
let test_deflate_splits dt =
  let b = metal () in
  let r = Random.State.make [| 23 |] in
  let n = 70 and count = 2 in
  let x =
    of_values dt [| count; n; n |]
      (Array.concat (List.init count (fun _ -> hermitian r dt n)))
  in
  b.around (fun () ->
      let want = results b (Eigh true) x in
      List.iter
        (fun steps ->
          let got, launched =
            limited ~steps (fun () ->
                launches K.Sp_dc_deflate (fun () -> results b (Eigh true) x))
          in
          let msg = Printf.sprintf "%d steps a launch: %s" steps in
          let rounds total = (total + steps - 1) / steps in
          equal ~msg:(msg "launches") int (rounds 65 + rounds 71) launched;
          same_results ~msg:(msg "bits") want got)
        [ 1; 2; 3 ])

(* A merge's product launches whole merges where they fit the budget, else rows
   of the merge's tiles, else tiles of a row. eigh of order 840 at a 27th of the
   budget takes each shape, its tiles of 64 rows and roots at merge level l
   numbering ⌈min(32 · 2^l, 840) / 64⌉ a side, with the bits of the call at the
   whole budget. *)
let test_product_shapes dt =
  let b = metal () in
  let r = Random.State.make [| 24 |] in
  let n = 840 in
  let x = of_values dt [| 1; n; n |] (hermitian r dt n) in
  let word (t : Plan.traced) i =
    Int64.to_int (Bytes.get_int64_le t.words (8 * i))
  in
  let shape (t : Plan.traced) =
    let tiles = (Int.min (32 lsl word t K.sp_merge_lev) n + 63) / 64 in
    match t.groups with
    | x, y, _ when x = tiles && y = tiles -> "merges"
    | x, _, 1 when x = tiles -> "rows of tiles"
    | _, 1, 1 -> "tiles of a row"
    | x, y, z -> Printf.sprintf "%d x %d x %d of %d tiles" x y z tiles
  in
  b.around (fun () ->
      limited ~sweeps:12 (fun () ->
          let want = results b (Eigh true) x in
          let got, traced =
            Fun.protect
              ~finally:(fun () -> Plan.bound_budget Plan.budget)
              (fun () ->
                Plan.bound_budget (Plan.budget /. 27.);
                Plan.traced (fun () -> results b (Eigh true) x))
          in
          let shapes =
            List.sort_uniq compare
              (List.filter_map
                 (fun (t : Plan.traced) ->
                   if t.kernel = K.Sp_dc_product then Some (shape t) else None)
                 traced)
          in
          equal (list string)
            [ "merges"; "rows of tiles"; "tiles of a row" ]
            shapes;
          same_results ~msg:"bits" want got))

let splitting () =
  group "no bit follows how a step splits into launches"
    [
      cases "eigh's steps" ~id:pp_dt floats test_eigh_splits;
      cases "divide and conquer's roots" ~id:pp_dt floats test_secular_splits;
      cases "deflation's decisions" ~id:pp_dt floats test_deflate_splits;
      cases "a merge's product" ~id:pp_dt floats test_product_shapes;
      cases "bisection's steps" ~id:pp_dt floats test_bisect_splits;
      cases "balancing's steps" ~id:pp_dt floats test_balance_splits;
      cases "Jacobi's groups" ~id:pp_dt floats test_jacobi_splits;
      cases "svd's bidiagonal steps" ~id:pp_dt floats test_bidiagonal_splits;
      cases "svd's vectors past 32" ~id:pp_dt floats test_vector_splits;
      cases "eig's QR slices" ~id:pp_dt floats test_eig_slices;
    ]

(* Layouts *)

(* A batch of two matrices through each layout, transposed, stepped, padded and
   reversed, gives the bits of its C-contiguous copy: eigh and svd by Jacobi,
   svd by a QR first, svd past 32 and eig's values. *)
let test_layouts dt =
  let b = metal () in
  let r = Random.State.make [| 13 |] in
  let dense m n =
    of_values dt [| 2; m; n |] (Array.init (2 * m * n) (fun _ -> draw r dt))
  in
  let hermitians n =
    of_values dt [| 2; n; n |]
      (Array.concat [ hermitian r dt n; hermitian r dt n ])
  in
  b.around (fun () ->
      List.iter
        (fun (name, rt, x) ->
          let want = results b rt x in
          List.iter
            (fun how ->
              let msg = Format.asprintf "%s, %a" name pp_how how in
              same_results ~msg want (results b rt (laid_out how x)))
            [ Transposed; Stepped; Padded; Reversed ])
        [
          ("eigh", Eigh true, hermitians 6);
          ("svd by Jacobi", Svd (Some Reduced), dense 7 5);
          ("svd of a tall matrix", Svd (Some Complete), dense 40 5);
          ("svd of a wide matrix", Svd (Some Complete), dense 5 40);
          ("svd's values", Svd None, dense 40 35);
          ("svd past 32", Svd (Some Reduced), dense 40 35);
          ("eig's values", Eig false, dense 6 6);
        ])

let layouts () =
  group "layouts"
    [
      cases "a strided operand gives its copy's bits" ~id:pp_dt floats
        test_layouts;
    ]

(* Limits *)

(* Of [good], [bad] and [good] again, the one past the limit is NaN in every
   result, the others the bits [good] has alone. *)
let check_limit ?m b r ~dt ~n ~bad ~good =
  let m = Option.value m ~default:n in
  let alone = results b r (of_values dt [| m; n |] good) in
  let three = of_values dt [| 3; m; n |] (Array.concat [ good; bad; good ]) in
  Array.iteri
    (fun k y ->
      let per = Array.length alone.(k) in
      let part i = Array.sub y (i * per) per in
      let msg = Printf.sprintf "result %d of %s" k in
      equal ~msg:(msg "the first") same_bits alone.(k) (part 0);
      equal ~msg:(msg "the last") same_bits alone.(k) (part 2);
      equal
        ~msg:(msg "the one past the limit, numbers")
        int 0
        (numbers (part 1)))
    (results b r three)

(* One sweep of Jacobi, at order 8, on R of a 40 x 8 matrix and in divide and
   conquer's leaves of 32 at order 40: a diagonal matrix converges in it, a
   dense one does not. One step of a root of divide and conquer's secular
   equation, for eigh at order 40 and svd at 80: a diagonal matrix deflates
   every value and solves none, a dense one's roots do not converge in it. 10 QR
   sweeps in all: an upper triangular matrix deflates without one, the cyclic
   permutation of order 8 does not converge in them. *)
let test_limits dt =
  let b = metal () in
  let r = Random.State.make [| 8 |] in
  let n = 8 and leaves = 40 in
  let diagonal ?m n =
    let m = Option.value m ~default:n in
    Array.init (m * n) (fun p ->
        if p / n = p mod n then
          { Complex.re = float_of_int (n - (p / n)); im = 0. }
        else Complex.zero)
  in
  let dense () = Array.init (n * n) (fun _ -> draw r dt) in
  b.around (fun () ->
      limited ~sweeps:1 (fun () ->
          List.iter
            (fun k ->
              check_limit b k ~dt ~n ~bad:(hermitian r dt n) ~good:(diagonal n))
            [ Eigh true; Eigh false ];
          check_limit b (Eigh true) ~dt ~n:leaves ~bad:(hermitian r dt leaves)
            ~good:(diagonal leaves);
          List.iter
            (fun k -> check_limit b k ~dt ~n ~bad:(dense ()) ~good:(diagonal n))
            [ Svd (Some Reduced); Svd None ];
          let m = leaves in
          List.iter
            (fun k ->
              check_limit ~m b k ~dt ~n
                ~bad:(Array.init (m * n) (fun _ -> draw r dt))
                ~good:(diagonal ~m n))
            [ Svd (Some Reduced); Svd (Some Complete); Svd None ]);
      limited ~secular:1 (fun () ->
          check_limit b (Eigh true) ~dt ~n:leaves ~bad:(hermitian r dt leaves)
            ~good:(diagonal leaves);
          let n = 80 in
          List.iter
            (fun k ->
              check_limit b k ~dt ~n
                ~bad:(Array.init (n * n) (fun _ -> draw r dt))
                ~good:(diagonal n))
            [ Svd (Some Reduced); Svd (Some Complete) ]);
      limited ~qr:1 (fun () ->
          let upper =
            Array.mapi
              (fun p z -> if p / n <= p mod n then z else Complex.zero)
              (dense ())
          in
          check_limit b (Eig false) ~dt ~n ~bad:(cyclic n) ~good:upper))

(* Balancing stops at its pass limit. At 1, 2 and 3 passes, a matrix that needs
   8 still gets values, all numbers, of which some bits differ from the default
   limit's; one that needs 1 keeps the default's bits; and at 8 passes and more
   both keep them. *)
let test_passes dt =
  let b = metal () in
  let n = 8 in
  let slow = of_values dt [| n; n |] (ramped dt n ~s:5) in
  let quick = of_values dt [| n; n |] (ramped dt n ~s:1) in
  b.around (fun () ->
      let want_slow = results b (Eig false) slow in
      let want_quick = results b (Eig false) quick in
      let differ = ref 0 in
      List.iter
        (fun passes ->
          let msg = Printf.sprintf "at %d passes: %s" passes in
          let got_slow, got_quick =
            limited ~passes (fun () ->
                (results b (Eig false) slow, results b (Eig false) quick))
          in
          equal ~msg:(msg "the quick one") same_bits want_quick.(0)
            got_quick.(0);
          equal
            ~msg:(msg "the slow one's numbers")
            int
            (Array.length got_slow.(0))
            (numbers got_slow.(0));
          if passes >= 8 then
            equal ~msg:(msg "the slow one") same_bits want_slow.(0) got_slow.(0)
          else
            let b = Array.map Int64.bits_of_float in
            if b got_slow.(0) <> b want_slow.(0) then incr differ)
        [ 1; 2; 3; 8; 9 ];
      greater ~msg:"limits that change the slow one's bits" int ~than:0 !differ)

(* eig's values of order 340, past where its balancing ran as one launch, find a
   known spectrum, under 4 max(10, h) QR sweeps in all and 16 passes of
   balancing to keep the call's worst case short. *)
let test_past_balancing dt =
  let b = metal () in
  let c =
    {
      dt;
      batch = [||];
      n = 340;
      r = 0;
      triangle = Lower;
      adjoint = false;
      unit_diagonal = false;
      seed = 11;
      how = Contiguous;
      scale = Plain;
    }
  in
  b.around (fun () ->
      limited ~qr:4 ~passes:16 (fun () -> law_eig_spectrum ~vectors:false b c))

(* eigh's values of order 512 and svd's of a 256 x 256 matrix, past where a
   bisection ran as one launch, find a known spectrum. *)
let test_past_bisection dt =
  let b = metal () in
  let r = Random.State.make [| 12 |] in
  let m = 256 and n = 256 in
  let sigma = Array.init n (graded r) in
  let l = Array.init 512 (graded r) in
  b.around (fun () ->
      check_spectrum b ~vectors:Unchecked dt ~k:200
        ~u:(reflector_draws r dt 512) l;
      check_singular b ~vectors:Unchecked dt ~m ~n
        (singular dt ~m ~n r sigma)
        sigma)

(* eigh of order 129 with its vectors, at a budget of a 27th of a launch's,
   where a root's 30 secular steps in one launch pass it from order 78, meets
   its relations. Jacobi, which runs its leaves of 32 in one launch, is held to
   12 sweeps, in which they converge, to fit that budget. *)
let test_past_secular dt =
  let b = metal () in
  let c =
    {
      dt;
      batch = [||];
      n = 129;
      r = 0;
      triangle = Lower;
      adjoint = false;
      unit_diagonal = false;
      seed = 16;
      how = Contiguous;
      scale = Plain;
    }
  in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 27.);
      limited ~sweeps:12 (fun () -> b.around (fun () -> law_eigh bounds b c)))

(* eigh of order 512 finds a known spectrum, its vectors' relations on sampled
   elements, at a budget of a 27th of a launch's, where a group's deflation of a
   merge passes it from order 433 and one launch of a merge's product tiles from
   order 321. Jacobi is held to 12 sweeps, as above. *)
let test_past_deflation dt =
  let b = metal () in
  let r = Random.State.make [| 17 |] in
  let n = 512 in
  let l = Array.init n (graded r) in
  let u = reflector_draws r dt n in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 27.);
      limited ~sweeps:12 (fun () ->
          b.around (fun () ->
              check_spectrum b ~vectors:(Sampled 64) dt ~k:200 ~u l)))

(* eigh's values of order 840 find a known spectrum at a budget of a 27th of a
   launch's, where staging a matrix for its reduction in one group passes it
   from order 811 at float32 and 782 at complex64. *)
let test_past_stage dt =
  let b = metal () in
  let r = Random.State.make [| 18 |] in
  let n = 840 in
  let l = Array.init n (graded r) in
  let u = reflector_draws r dt n in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 27.);
      b.around (fun () -> check_spectrum b ~vectors:Unchecked dt ~k:8 ~u l))

(* eigh of order 1,900 finds a known spectrum, its vectors' relations on sampled
   elements, at a budget of a 9th of a launch's, where a group's sort of a merge
   passes it from order 1,811. Jacobi is held to 12 sweeps, as above. *)
let test_past_sort dt =
  let b = metal () in
  let r = Random.State.make [| 19 |] in
  let n = 1900 in
  let l = Array.init n (graded r) in
  let u = reflector_draws r dt n in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 9.);
      limited ~sweeps:12 (fun () ->
          b.around (fun () ->
              check_spectrum b ~vectors:(Sampled 64) dt ~k:8 ~u l)))

(* eigh of order 840 finds a known spectrum, its vectors' relations on sampled
   elements, at a budget of a 27th of a launch's, where a thread's decisions of
   a merge's deflation pass it from order 710. Jacobi is held to 12 sweeps, as
   above. *)
let test_past_decisions dt =
  let b = metal () in
  let r = Random.State.make [| 21 |] in
  let n = 840 in
  let l = Array.init n (graded r) in
  let u = reflector_draws r dt n in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 27.);
      limited ~sweeps:12 (fun () ->
          b.around (fun () ->
              check_spectrum b ~vectors:(Sampled 64) dt ~k:8 ~u l)))

(* svd's values of a 500 x 700 matrix find known singular values at a budget of
   a 100th of a launch's, where staging a matrix for its reduction in one group
   passes it from [m n] 343,553 at float32 and 313,537 at complex64. *)
let test_past_bd_stage dt =
  let b = metal () in
  let r = Random.State.make [| 20 |] in
  let m = 500 and n = 700 in
  let sigma = Array.init m (graded r) in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (Plan.budget /. 100.);
      b.around (fun () ->
          check_singular b ~vectors:Unchecked dt ~m ~n
            (singular dt ~m ~n r sigma)
            sigma))

(* Subnormal elements *)

(* [v] with the elements at [at] below 2^-126 in magnitude, of both signs, in a
   real or, on complex dtypes by [r], an imaginary part. *)
let sprinkle r dt v ~at =
  let tiny () =
    let sign = if Random.State.bool r then 1. else -1. in
    Float.ldexp sign (-127 - Random.State.int r 20)
  in
  let v = Array.copy v in
  List.iter
    (fun p ->
      let (z : Complex.t) = v.(p) in
      v.(p) <-
        (if is_complex dt && Random.State.bool r then { z with im = tiny () }
         else { z with re = tiny () }))
    at;
  v

(* [v] with each part below 2^-126 in magnitude a zero of its sign. *)
let flush v =
  let f x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x in
  Array.map (fun (z : Complex.t) -> { Complex.re = f z.re; im = f z.im }) v

let check_flushed b r dt shape v =
  same_results ~msg:"a and a′"
    (results b r (of_values dt shape (flush v)))
    (results b r (of_values dt shape v))

let test_subnormal dt =
  let b = metal () in
  let r = Random.State.make [| 9 |] in
  let dense k = Array.init k (fun _ -> draw r dt) in
  b.around (fun () ->
      let n = 6 in
      let h =
        sprinkle r dt (hermitian r dt n) ~at:[ n; (2 * n) + 2; (3 * n) + 1 ]
      in
      List.iter
        (fun rt -> check_flushed b rt dt [| n; n |] h)
        [ Eigh true; Eigh false ];
      let m = 7 and k = 5 in
      let g = sprinkle r dt (dense (m * k)) ~at:[ 0; 9; 20 ] in
      List.iter
        (fun rt -> check_flushed b rt dt [| m; k |] g)
        [ Svd (Some Reduced); Svd None ];
      let m = 40 and k = 5 in
      let g = sprinkle r dt (dense (m * k)) ~at:[ 0; 9; 188 ] in
      check_flushed b (Svd (Some Reduced)) dt [| m; k |] g;
      let m = 40 and k = 35 in
      let g = sprinkle r dt (dense (m * k)) ~at:[ 0; 41; 700 ] in
      List.iter
        (fun rt -> check_flushed b rt dt [| m; k |] g)
        [ Svd (Some Reduced); Svd None ];
      (* A row whose one element off the diagonal is subnormal, which balancing
         isolates on a′. *)
      let row = 2 in
      let e =
        Array.mapi
          (fun p z -> if p / n = row && p mod n <> row then Complex.zero else z)
          (dense (n * n))
      in
      let e = sprinkle r dt e ~at:[ (row * n) + 4; 7 ] in
      check_flushed b (Eig false) dt [| n; n |] e)

(* a = 2^-124 m, normal, of a real matrix m with a pair whose imaginary parts,
   scaled, lie below 2^-126: w holds ±2^-126, the positive first. *)
let test_flushed_pair () =
  let b = metal () in
  b.around (fun () ->
      let n = 3 and m = [| -1.; 3.; 1.; 3.; 1.; 1.; 1.; -1.; 2. |] in
      let re x = { Complex.re = Float.ldexp x (-124); im = 0. } in
      let x = of_values (D.Any D.Float32) [| n; n |] (Array.map re m) in
      let w = (results b (Eig false) x).(0) in
      let ims =
        List.filteri (fun i x -> i mod 2 = 1 && x <> 0.) (Array.to_list w)
      in
      equal ~msg:"the pair's imaginary parts" (list float_exact)
        [ 0x1p-126; -0x1p-126 ] ims)

let limits_and_reads () =
  group "limits and subnormal elements"
    [
      cases "a matrix past a limit is NaN alone" ~id:pp_dt floats test_limits;
      cases "balancing stops at its pass limit" ~id:pp_dt floats test_passes;
      cases "eig computes past balancing's old limit" ~id:pp_dt floats
        test_past_balancing;
      cases "eigh's and svd's values compute past bisection's old limit"
        ~id:pp_dt floats test_past_bisection;
      cases "eigh's vectors compute past the secular roots' old limit" ~id:pp_dt
        floats test_past_secular;
      cases
        "eigh's vectors compute past deflation's and the product's old limits"
        ~id:pp_dt floats test_past_deflation;
      cases "eigh's values compute past the stage's old limit" ~id:pp_dt floats
        test_past_stage;
      cases "eigh's vectors compute past the sort's old limit" ~id:pp_dt floats
        test_past_sort;
      cases "eigh's vectors compute past the decisions' old limit" ~id:pp_dt
        floats test_past_decisions;
      cases "svd's values compute past the stage's old limit" ~id:pp_dt floats
        test_past_bd_stage;
      cases "results are a′'s bit for bit" ~id:pp_dt floats test_subnormal;
      test "eig's flushed pair is ±2^-126" test_flushed_pair;
    ]

(* eig *)

(* [f ()] under eig's multishift limits [~sweeps], [~shifts], [~epoch],
   [~allowance] and [~window], the initial ones restored after. *)
let schur ?(sweeps = 20) ?(shifts = 11) ?epoch ?allowance ?(window = 2) f =
  Fun.protect
    ~finally:(fun () -> Nx_metal.bound_schur ~sweeps:20 ~shifts:11 ~window:2 ())
    (fun () ->
      Nx_metal.bound_schur ?epoch ?allowance ~sweeps ~shifts ~window ();
      f ())

(* A case of one matrix of order [n]. *)
let one dt ~n ~seed =
  {
    dt;
    batch = [||];
    n;
    r = 0;
    triangle = Lower;
    adjoint = false;
    unit_diagonal = false;
    seed;
    how = Contiguous;
    scale = Plain;
  }

(* Matrices of order n, row-major, of the classes on which the multishift QR
   takes its paths: dense ones; a random upper Hessenberg one; a companion
   matrix; Grcar's; a Jordan block, and the cyclic permutation, each under small
   noise, whose shifts stall and so take the exceptional ones; rank 8; and
   graded by 10^±3 on both sides. The Jordan block's superdiagonal is drawn from
   [1, 2): of ones, its rows would balance to ratios of norms within the noise
   of a power of 2, which balanced rejects. [classes] holds all but the last:
   upper Hessenberg with zero subdiagonal elements in rows n / 4 and n / 4 + 1,
   which balancing and the Hessenberg reduction keep, so that the QR meets a
   block of row n / 4 alone. *)
type cls =
  | Dense
  | Hessenberg
  | Companion
  | Grcar
  | Jordan
  | Cyclic_noise
  | Low_rank
  | Graded
  | Split

let classes =
  [
    Dense; Hessenberg; Companion; Grcar; Jordan; Cyclic_noise; Low_rank; Graded;
  ]

let cls_name = function
  | Dense -> "dense"
  | Hessenberg -> "Hessenberg"
  | Companion -> "companion"
  | Grcar -> "Grcar"
  | Jordan -> "Jordan"
  | Cyclic_noise -> "cyclic with noise"
  | Low_rank -> "low rank"
  | Graded -> "graded"
  | Split -> "Hessenberg split around a row"

let pp_cls ppf c = Format.pp_print_string ppf (cls_name c)
let real x = { Complex.re = x; im = 0. }

let of_class r dt n cls =
  let cx = Complex.add and sc s (z : Complex.t) = Complex.mul (real s) z in
  let noise e = Array.init (n * n) (fun _ -> sc e (draw r dt)) in
  let at f = Array.init (n * n) (fun p -> f (p / n) (p mod n)) in
  match cls with
  | Dense -> Array.init (n * n) (fun _ -> draw r dt)
  | Hessenberg ->
      at (fun i j ->
          if j >= i - 1 then real (Random.State.float r 1.) else Complex.zero)
  | Companion ->
      let top = Array.init n (fun _ -> draw r dt) in
      at (fun i j ->
          if i = 0 then top.(j)
          else if j = i - 1 then Complex.one
          else Complex.zero)
  | Grcar ->
      at (fun i j ->
          if j = i - 1 then real (-1.)
          else if j >= i && j <= i + 3 then Complex.one
          else Complex.zero)
  | Jordan ->
      let e = noise 1e-3 in
      at (fun i j ->
          if j = i + 1 then
            cx (real (1. +. Random.State.float r 1.)) e.((i * n) + j)
          else e.((i * n) + j))
  | Cyclic_noise ->
      let e = noise 0x1p-23 in
      Array.mapi (fun p z -> cx z e.(p)) (cyclic n)
  | Low_rank ->
      let u = Array.init (n * 8) (fun _ -> draw r dt)
      and v = Array.init (8 * n) (fun _ -> draw r dt) in
      at (fun i j ->
          let s = ref Complex.zero in
          for k = 0 to 7 do
            s := cx !s (Complex.mul u.((i * 8) + k) v.((k * n) + j))
          done;
          !s)
  | Graded ->
      let d i =
        10. ** (-3. +. (6. *. float_of_int i /. float_of_int (n - 1)))
      in
      at (fun i j -> sc (d i *. d j) (draw r dt))
  | Split ->
      let k = n / 4 in
      at (fun i j ->
          if j >= i - 1 && not (j = i - 1 && (i = k || i = k + 1)) then
            real (Random.State.float r 1.)
          else Complex.zero)

(* [a], of order [n], balanced as nx.metal's balancing judges it, in double:
   each row and column i scaled by 2^±1 while their 2-norms, the diagonal
   included, are more than a factor of 2 apart, until none is. Such a matrix
   balances with D = I, so that check_eig's bounds, which read [a] itself, are
   nx_metal.mli's. None where a row ends within 0.1% of the factor, where
   float32 rounding, within 10^-5 of a norm at these orders, could decide
   otherwise. *)
let balanced n (a : Complex.t array) =
  let a = Array.copy a in
  let norms i =
    let c = ref 0. and r = ref 0. in
    for p = 0 to n - 1 do
      c := !c +. Complex.norm2 a.((p * n) + i);
      r := !r +. Complex.norm2 a.((i * n) + p)
    done;
    (sqrt !c, sqrt !r)
  in
  let scale i f =
    for p = 0 to n - 1 do
      a.((i * n) + p) <- Complex.mul (real (1. /. f)) a.((i * n) + p);
      a.((p * n) + i) <- Complex.mul (real f) a.((p * n) + i)
    done
  in
  let changed = ref true and passes = ref 0 in
  while !changed do
    changed := false;
    incr passes;
    if !passes > 1000 then failf "balanced: no convergence";
    for i = 0 to n - 1 do
      let c, r = norms i in
      if c > 0. && r > 0. then
        if c < r /. 2. then (
          scale i 2.;
          changed := true)
        else if c /. 2. >= r then (
          scale i 0.5;
          changed := true)
    done
  done;
  let near i =
    let c, r = norms i in
    c > 0. && r > 0. && (c < r /. 2. *. 1.001 || c /. 2. *. 1.001 >= r)
  in
  if List.exists near (List.init n Fun.id) then None else Some a

(* A matrix of class [cls] and order [n] from [r], balanced, drawn again while
   it balances within 0.1% of the factor. *)
let balanced_of r dt n cls =
  let rec draw tries =
    if tries = 0 then
      failf "no %s matrix of order %d balances clear of the factor"
        (cls_name cls) n;
    match balanced n (of_class r dt n cls) with
    | Some a -> a
    | None -> draw (tries - 1)
  in
  draw 16

(* [x]'s w and v, which nx.metal computes. *)
let eig_of b x =
  match run b (Eig true) [| x |] with
  | Some y -> (values y.(0), values y.(1))
  | None -> failf "eig declined"

(* eig's [w] and [v] of the [n] x [n] matrix [x], balanced: check_eig's
   relations and, on real x, check_real's. *)
let check_eig_of (b : Support.backend) dt ~n x w v =
  check_eig ~underflow:b.underflow ~positive:true dt ~e:0 ~count:1 ~n (values x)
    w v;
  if not (is_complex dt) then check_real ~msg:"with vectors" ~count:1 ~n w v

(* eig with v on [n] x [n] matrix [a], balanced, as check_eig_of checks it. *)
let check_eig_on b dt ~n a =
  let x = of_values dt [| n; n |] a in
  let w, v = eig_of b x in
  check_eig_of b dt ~n x w v

(* The complex numbers of parts as bits gives them. *)
let of_bits p =
  Array.init
    (Array.length p / 2)
    (fun i -> { Complex.re = p.(2 * i); im = p.((2 * i) + 1) })

(* A matrix: its dtype, class, order and seed. *)
let pp_drawn ppf (~dt, ~cls, ~n, ~seed) =
  Format.fprintf ppf "%a %a of order %d, seed %d" pp_dtype dt pp_cls cls n seed

let drawn orders =
  Gen.with_pp pp_drawn
    (let open Gen in
     let* dt = of_list ~pp:pp_dtype floats in
     let* cls = of_list ~pp:pp_cls classes in
     let* n = orders in
     let+ seed = int_range 0 1_000_000 in
     (~dt, ~cls, ~n, ~seed))

(* Each class, balanced, meets eig's relations, drawn past 75 where the
   multishift QR iterates; the named examples take each class at order 80, the
   dtypes in turn. *)
let law_eig_class (~dt, ~cls, ~n, ~seed) =
  cover "past 75" (n > 75);
  cover_dtype dt;
  List.iter (fun c -> cover (cls_name c) (cls = c)) classes;
  let b = metal () in
  let r = Random.State.make [| seed |] in
  b.around (fun () -> check_eig_on b dt ~n (balanced_of r dt n cls))

let class_examples =
  List.mapi
    (fun i cls -> (~dt:(List.nth floats (i mod 2)), ~cls, ~n:80, ~seed:101))
    classes

(* The cyclic permutation of each order around the multishift QR's 75 and past
   it, which no standard shift moves: its eigenvalues are the n-th roots of
   unity, each found within γ(16n) √n + ν(16n), and eig's results meet their
   relations. *)
let test_eig_cyclic dt =
  let b = metal () in
  b.around (fun () ->
      List.iter
        (fun n ->
          let a = cyclic n in
          check_eig_on b dt ~n a;
          let w, _ = eig_of b (of_values dt [| n; n |] a) in
          let bound =
            (eig_bound dt n *. sqrt (float_of_int n))
            +. eig_term ~underflow:b.underflow ~e:0 dt n
          in
          let worst = { ratio = 0.; where = "" } in
          Array.iteri
            (fun j z ->
              let near = ref infinity in
              for k = 0 to n - 1 do
                let t = 2. *. Float.pi *. float_of_int k /. float_of_int n in
                let root = { Complex.re = cos t; im = sin t } in
                near := Float.min !near (Complex.norm (Complex.sub z root))
              done;
              worse worst ~bound ~residual:!near (fun () ->
                  Printf.sprintf "order %d: eigenvalue %d" n j))
            w;
          check_worst worst)
        [ 75; 76; 96; 130 ])

(* One matrix of order 1 to 3, or of an order on each side of 75, where the
   multishift QR takes over from the double-shift one. *)
let orders_case =
  Gen.with_pp pp_case
    (let open Gen in
     let* dt = of_list ~pp:pp_dtype floats in
     let* n = of_list ~pp:Format.pp_print_int [ 1; 2; 3; 75; 76; 77 ] in
     let+ seed = int_range 0 1_000_000 in
     one dt ~n ~seed)

let law_eig_orders b c =
  law_eig bounds b c;
  law_eig_spectrum b c

(* An early deflation's window Schur stopped before any bulge position leaves
   every window undeflatable, and the Schur form of the rows the shifts then
   come from gives none, so each sweep takes the trailing 2 x 2 block's: the
   sweeps alone converge, and eig's results still meet their relations. *)
let test_eig_window dt =
  let b = metal () in
  b.around (fun () ->
      schur ~window:0 (fun () ->
          List.iter
            (fun n ->
              let r = Random.State.make [| 22; n |] in
              check_eig_on b dt ~n (balanced_of r dt n Dense);
              law_eig_spectrum b (one dt ~n ~seed:n))
            [ 80; 120 ]))

(* Under the same window cap every sweep has 2 shifts, so with v each of its
   windows logs an entry: on a dense matrix of order 300 at float32, a sweep's
   128 entries take 256 shifts, fewer than an epoch of 17 windows' 272, and a
   full log ends launches. At complex64 a launch's allowance, its bytes charged
   at a core's share of the bandwidth, ends it first. No bit follows: the
   results, which converge, are those of the library's epoch. *)
let test_eig_full_log dt =
  let b = metal () in
  let n = 300 in
  let x =
    of_values dt [| n; n |] (of_class (Random.State.make [| 31 |]) dt n Dense)
  in
  b.around (fun () ->
      let want, _ = schur ~window:0 (fun () -> eig_ends b x) in
      let got, counts = schur ~window:0 ~epoch:17 (fun () -> eig_ends b x) in
      let msg = pp_dt dt ^ ", epochs of 17" in
      equal
        ~msg:(msg ^ ": eigenvalues that are numbers")
        int (2 * n)
        (numbers want.(0));
      greater
        ~msg:(msg ^ ": launches ended at " ^ ends.(6))
        int ~than:0 counts.(6);
      same_results ~msg want got)

(* Matrices on which the multishift QR runs: dense, cyclic with noise and one
   that deflates early. *)
let schur_inputs r dt =
  [
    (96, of_class r dt 96 Dense);
    (130, of_class r dt 130 Cyclic_noise);
    (160, of_class r dt 160 Jordan);
    (256, of_class r dt 256 Dense);
  ]

(* A matrix of a class; an epoch of 1 window to its order over 16, or the
   library's; and an allowance of a launch: twice its largest step (what any
   share below that gives), a share of the library's, or all of it. *)
let pp_cut ppf (m, epoch, allowance) =
  Format.fprintf ppf "%a, epochs of %s, allowance %g" pp_drawn m
    (match epoch with Some e -> string_of_int e | None -> "the library's")
    allowance

let allowances = [ 1e-9; 0.05; 0.25; 1. ]

let cut_case =
  Gen.with_pp pp_cut
    (let open Gen in
     let* ((~dt:_, ~cls:_, ~n, ~seed:_) as m) = drawn (int_range 96 256) in
     let* e = int_range 0 (n / 16) in
     let+ allowance = of_list ~pp:Format.pp_print_float allowances in
     (m, (if e = 0 then None else Some e), allowance))

(* An epoch of any length and any allowance give the library's bits: a launch
   ends at its allowance, at its windows' cap, after an early deflation and at a
   sweep's end, and no bit follows where. The named examples take, at each
   dtype, epochs of 1 and the most windows on a dense matrix of order 96, the
   least allowance on a matrix of rank 8, whose early deflations deflate enough
   to skip their sweeps, and a quarter of the library's allowance on a matrix of
   order 160 split around a row, whose QR starts a block of one row; each
   matrix's library bits are computed once. A call here uses at most 3% of its
   reserved launches, since the limits are 10 to 15 times the worst run counted;
   test_eig_tight lowers them. *)
let library_bits = Hashtbl.create 8

let law_eig_cut (((~dt, ~cls, ~n, ~seed) as m), epoch, allowance) =
  cover "one window an epoch" (epoch = Some 1);
  cover "the most windows an epoch" (epoch = Some (n / 16));
  cover "twice the largest step a launch" (allowance < 0.01);
  cover "part of the library's allowance" (allowance > 0.01 && allowance < 1.);
  cover "a block of one row" (cls = Split);
  cover_dtype dt;
  let b = metal () in
  let x =
    of_values dt [| n; n |] (of_class (Random.State.make [| seed |]) dt n cls)
  in
  b.around (fun () ->
      let want =
        match Hashtbl.find_opt library_bits m with
        | Some w -> w
        | None ->
            let w = results b (Eig true) x in
            Hashtbl.replace library_bits m w;
            w
      in
      let got, counts = schur ?epoch ~allowance (fun () -> eig_ends b x) in
      List.iter
        (fun k -> cover ("a launch ended at " ^ ends.(k)) (counts.(k) > 0))
        [ 0; 1; 2; 3 ];
      same_results
        ~msg:(Format.asprintf "%a" pp_cut (m, epoch, allowance))
        want got)

let cut_examples =
  List.concat_map
    (fun dt ->
      let m cls n = (~dt, ~cls, ~n, ~seed:23) in
      [
        (m Dense 96, Some 1, 1.);
        (m Dense 96, Some 6, 1.);
        (m Low_rank 96, None, List.hd allowances);
        (m Split 160, None, 0.25);
      ])
    floats

(* Under limits of [~sweeps:1 ~shifts:1], a twentieth and an eleventh of the
   library's, these matrices still converge and their reservation is tight: at
   the least allowance and the library's, each ends its iteration within its
   launches with the library's bits, and the cyclic permutation with noise uses
   at least an eighth of its launches (a quarter at float32, about a sixth at
   complex64). *)
let test_eig_tight dt =
  let b = metal () in
  let k = if is_complex dt then K.Sp_eig_qr_c64 else K.Sp_eig_qr_f32 in
  b.around (fun () ->
      List.iter
        (fun (cls, n) ->
          let x =
            of_values dt [| n; n |]
              (of_class (Random.State.make [| 23 |]) dt n cls)
          in
          let want = results b (Eig true) x in
          List.iter
            (fun allowance ->
              let msg =
                Format.asprintf "%a, allowance %g" pp_drawn
                  (~dt, ~cls, ~n, ~seed:23) allowance
              in
              let (got, counts), reserved =
                schur ~sweeps:1 ~shifts:1 ~allowance (fun () ->
                    launches k (fun () -> eig_ends b x))
              in
              equal
                ~msg:(msg ^ ": launches ended at " ^ ends.(5))
                int 1 counts.(5);
              if cls = Cyclic_noise && allowance = 1. then
                greater
                  ~msg:(msg ^ ": eight times the launches used")
                  int ~than:(reserved - 1)
                  (8 * Array.fold_left ( + ) 0 counts);
              same_results ~msg want got)
            [ 1e-9; 1. ])
        [ (Dense, 96); (Cyclic_noise, 130); (Split, 160) ])

(* At each budget a launch is given, down to the first at which the call
   declines, with epochs of 1, 2 and the library's windows, eig gives the bits
   of the full budget's launches: a launch ends at each kind of the group's
   steps and mid-strip of the GPU's, and no bit follows where. Some budgets
   split the call into more launches. *)
let test_eig_cuts dt =
  let b = metal () in
  let r = Random.State.make [| 24 |] in
  b.around (fun () ->
      List.iter
        (fun (n, a) ->
          let x = of_values dt [| n; n |] a in
          List.iter
            (fun epoch ->
              let msg =
                Printf.sprintf "order %d, epochs of %s" n
                  (match epoch with
                  | Some e -> string_of_int e
                  | None -> "the library's")
              in
              let _, first, most =
                schur ?epoch (fun () -> check_splits ~msg b (Eig true) x)
              in
              greater
                ~msg:(msg ^ ": launches at the least budget")
                int ~than:first most)
            [ Some 1; Some 2; None ])
        (List.filter (fun (n, _) -> n <= 130) (schur_inputs r dt)))

(* [r] on [a] of order [n] gives the bits it gives alone in each place of a
   batch of three beside [other]. *)
let check_batch b r dt ~n a other =
  let alone = results b r (of_values dt [| n; n |] a) in
  List.iteri
    (fun at three ->
      let y = results b r (of_values dt [| 3; n; n |] (Array.concat three)) in
      Array.iteri
        (fun k want ->
          let per = Array.length want in
          equal
            ~msg:(Printf.sprintf "order %d, place %d, result %d" n at k)
            same_bits (one_nan want)
            (one_nan (Array.sub y.(k) (at * per) per)))
        alone)
    [ [ a; other; other ]; [ other; a; other ]; [ other; other; a ] ]

(* A matrix's results are its own in each place of a batch of three. *)
let test_eig_batch dt =
  let b = metal () in
  let r = Random.State.make [| 25 |] in
  b.around (fun () ->
      List.iter
        (fun (n, a) -> check_batch b (Eig true) dt ~n a (of_class r dt n Dense))
        (List.filter (fun (n, _) -> n <= 160) (schur_inputs r dt)))

(* Batches of matrices out of phase with each other: each place's class drawn
   from those whose QRs take different courses (one that deflates at its first
   early deflations, one whose shifts stall, a dense one, one split around a
   row, a Jordan block), each with its own seed. *)
let phases = [ Low_rank; Cyclic_noise; Dense; Split; Jordan ]

let pp_mixed ppf (~dt, ~n, ~places) =
  Format.fprintf ppf "%a, order %d, a batch of %d: %a" pp_dtype dt n
    (Array.length places)
    (Format.pp_print_list
       ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
       (fun ppf (cls, seed) -> Format.fprintf ppf "%a %d" pp_cls cls seed))
    (Array.to_list places)

let mixed_case =
  Gen.with_pp pp_mixed
    (let open Gen in
     let* dt = of_list ~pp:pp_dtype floats in
     let* n = int_range 76 128 in
     let* nb = of_list ~pp:Format.pp_print_int [ 2; 3; 7; 8 ] in
     let+ places =
       array ~size:(constant nb)
         (pair (of_list ~pp:pp_cls phases) (int_range 0 1_000_000))
     in
     (~dt, ~n, ~places))

(* Each matrix of a batch whose QRs stop at different units, at different
   launches, gives the bits it gives alone. The named examples take a batch of
   33 at float32, each class in turn, and of 2 at complex64; each matrix's bits
   alone are computed once. *)
let alone_bits = Hashtbl.create 64

let law_eig_mixed ((~dt, ~n, ~places) as c) =
  let nb = Array.length places in
  cover "a batch of 2" (nb = 2);
  cover "a batch of 8 or more" (nb >= 8);
  cover "a batch past 32" (nb > 32);
  List.iter
    (fun c -> cover (cls_name c) (Array.exists (fun (k, _) -> k = c) places))
    phases;
  cover "neighbours of other classes"
    (Array.exists (fun (cls, _) -> cls <> fst places.(0)) places);
  cover_dtype dt;
  let b = metal () in
  let mats =
    Array.map
      (fun (cls, seed) -> of_class (Random.State.make [| seed |]) dt n cls)
      places
  in
  let all = Array.concat (Array.to_list mats) in
  b.around (fun () ->
      let y = results b (Eig true) (of_values dt [| nb; n; n |] all) in
      Array.iteri
        (fun at a ->
          let key = (dt, n, places.(at)) in
          let alone =
            match Hashtbl.find_opt alone_bits key with
            | Some w -> w
            | None ->
                let w = results b (Eig true) (of_values dt [| n; n |] a) in
                Hashtbl.replace alone_bits key w;
                w
          in
          Array.iteri
            (fun k want ->
              let per = Array.length want in
              equal
                ~msg:(Format.asprintf "%a: place %d, result %d" pp_mixed c at k)
                same_bits (one_nan want)
                (one_nan (Array.sub y.(k) (at * per) per)))
            alone)
        mats)

let mixed_examples =
  let mixed dt nb =
    let places = Array.init nb (fun i -> (List.nth phases (i mod 5), 40 + i)) in
    (~dt, ~n:80, ~places)
  in
  [ mixed (D.Any D.Float32) 33; mixed (D.Any D.Complex64) 2 ]

(* One matrix of order 2 to 130, or a batch of three dense ones, across the
   Hessenberg reduction's panels of 32 of its n − 1 columns. *)
let panel_case =
  Gen.with_pp pp_case
    (let open Gen in
     let* dt = of_list ~pp:pp_dtype floats in
     let* n = int_range 2 130 in
     let* batch =
       of_list
         ~pp:(fun ppf b -> Format.fprintf ppf "%d" (Array.length b))
         [ [||]; [| 3 |] ]
     in
     let+ seed = int_range 0 1_000_000 in
     { (one dt ~n ~seed) with batch })

(* eig's values find a known spectrum, and in a batch each matrix's are its own.
   The named examples take a batch of order 66, two panels and a last of one
   column, at float32, and one panel of order 32 at complex64. *)
let law_eig_panels c =
  let n = c.n and panels = (c.n - 1 + 31) / 32 in
  cover "one panel" (panels <= 1);
  cover "several panels" (panels > 1);
  cover "a last panel of one column" (panels > 1 && (n - 1) mod 32 = 1);
  cover "a batch of several panels" (panels > 1 && c.batch <> [||]);
  cover_dtype c.dt;
  let b = metal () in
  b.around (fun () ->
      if c.batch = [||] then law_eig_spectrum ~vectors:false b c
      else
        let r = Random.State.make [| c.seed |] in
        check_batch b (Eig false) c.dt ~n (of_class r c.dt n Dense)
          (of_class r c.dt n Dense))

let panel_examples =
  [
    { (one (D.Any D.Float32) ~n:66 ~seed:66) with batch = [| 3 |] };
    one (D.Any D.Complex64) ~n:32 ~seed:32;
  ]

(* A matrix of order 50 whose balancing isolates two rows at each end, P [T₁ X
   Y; 0 B Z; 0 0 T₂] Pᵀ with T₁ and T₂ upper triangular of two rows, B = H M H
   for H a reflector and M diagonal on a grid of eighths, and P a permutation: a
   panel spans isolated columns and the block between them. eig's values are
   T₁'s, T₂'s and M's diagonals, M's within g ‖a‖_F + h since B is normal, and
   its results meet their relations, since a normal B balances with D = I. *)
let test_eig_isolated dt =
  let b = metal () in
  let n = 50 and ends = 2 in
  let r = Random.State.make [| 27 |] in
  let real_dt = not (is_complex dt) in
  let grid () =
    let g () = Float.round (8. *. (Random.State.float r 2. -. 1.)) /. 8. in
    { Complex.re = g (); im = (if real_dt then 0. else g ()) }
  in
  let m = n - (2 * ends) in
  let d = Array.init m (fun _ -> grid ()) in
  let u = Array.init m (fun _ -> Random.State.float r 2. -. 1.) in
  let uu = Array.fold_left (fun s x -> s +. (x *. x)) 0. u in
  let h i j = (if i = j then 1. else 0.) -. (2. *. u.(i) *. u.(j) /. uu) in
  let bm i j =
    let s = ref Complex.zero in
    for k = 0 to m - 1 do
      s := Complex.add !s (Complex.mul (real (h i k *. h k j)) d.(k))
    done;
    !s
  in
  let big = Array.make (n * n) Complex.zero in
  for i = 0 to n - 1 do
    for j = i to n - 1 do
      let inner i = i >= ends && i < n - ends in
      big.((i * n) + j) <-
        (if inner i && inner j then bm (i - ends) (j - ends)
         else if i = j then grid ()
         else draw r dt)
    done
  done;
  for i = ends to n - ends - 1 do
    for j = ends to i - 1 do
      big.((i * n) + j) <- bm (i - ends) (j - ends)
    done
  done;
  let p = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Random.State.int r (i + 1) in
    let t = p.(i) in
    p.(i) <- p.(j);
    p.(j) <- t
  done;
  let a = Array.make (n * n) Complex.zero in
  Array.iteri (fun q z -> a.((p.(q / n) * n) + p.(q mod n)) <- z) big;
  let spectrum =
    Array.append d
      (Array.init (2 * ends) (fun k ->
           let i = if k < ends then k else n - (2 * ends) + k in
           big.((i * n) + i)))
  in
  let norm = sqrt (Array.fold_left (fun s z -> s +. Complex.norm2 z) 0. a) in
  let bound =
    (eig_bound dt n *. norm) +. eig_term ~underflow:b.underflow ~e:0 dt n
  in
  b.around (fun () ->
      let x = of_values dt [| n; n |] a in
      (match run b (Eig false) [| x |] with
      | None -> failf "eig declined"
      | Some y ->
          let worst = { ratio = 0.; where = "" } in
          Array.iteri
            (fun j z ->
              let near =
                Array.fold_left
                  (fun m y -> Float.min m (Complex.norm (Complex.sub z y)))
                  infinity spectrum
              in
              worse worst ~bound ~residual:near (fun () ->
                  Printf.sprintf "eigenvalue %d" j))
            (values y.(0));
          check_worst worst);
      check_eig_on b dt ~n a)

(* No multishift sweep, or no shift, allowed: a dense matrix of order 96 is NaN
   in every result, beside an upper triangular one that deflates without a
   sweep, whose results are its own; at the initial limits both converge. *)
let test_eig_limits dt =
  let b = metal () in
  let r = Random.State.make [| 26 |] in
  let n = 96 in
  let dense = of_class r dt n Dense in
  let upper =
    Array.mapi
      (fun p z -> if p / n <= p mod n then z else Complex.zero)
      (of_class r dt n Dense)
  in
  b.around (fun () ->
      let all = results b (Eig true) (of_values dt [| n; n |] dense) in
      Array.iteri
        (fun k y ->
          equal
            ~msg:(Printf.sprintf "result %d at the limits" k)
            int (Array.length y) (numbers y))
        all;
      List.iter
        (fun (sweeps, shifts) ->
          schur ~sweeps ~shifts (fun () ->
              List.iter
                (fun rt -> check_limit b rt ~dt ~n ~bad:dense ~good:upper)
                [ Eig true; Eig false ]))
        [ (0, 11); (20, 0) ])

(* An MD5 of [y]'s float32 words. *)
let digest y =
  let buf = Buffer.create (4 * Array.length y) in
  Array.iter (fun x -> Buffer.add_int32_le buf (Int32.bits_of_float x)) y;
  Digest.to_hex (Digest.string (Buffer.contents buf))

(* eig with v's bits, as baselines: a change to where the multishift QR applies
   its updates leaves them. Each result's float32 words as an MD5, of a dense
   matrix of order 96 and a cyclic one with noise of order 130 at the library's
   limits, and of the latter at epochs of one window and the least allowance,
   where an epoch spans launches. *)
let test_eig_baselines () =
  let b = metal () in
  b.around (fun () ->
      List.iter
        (fun dt ->
          List.iter
            (fun (cls, n, cut) ->
              let a = of_class (Random.State.make [| 23 |]) dt n cls in
              let x = of_values dt [| n; n |] a in
              let run () = results b (Eig true) x in
              let y =
                if cut then schur ~epoch:1 ~allowance:1e-9 run else run ()
              in
              let name =
                Printf.sprintf "%s %s %d%s" (pp_dt dt) (cls_name cls) n
                  (if cut then ", cut" else "")
              in
              Printf.printf "%s: w %s\n%s: v %s\n" name
                (digest y.(0))
                name
                (digest y.(1)))
            [
              (Dense, 96, false);
              (Cyclic_noise, 130, false);
              (Cyclic_noise, 130, true);
            ])
        floats);
  expect (output ())
  @@ __POS_OF__
       {|
    float32 dense 96: w 3f8ff81f73626f6ccf8a3d8450577582
    float32 dense 96: v d28be7fa1bd01701b3520410a7183b94
    float32 cyclic with noise 130: w 3d8294e7cac8f3c95fb26a4a3be60a11
    float32 cyclic with noise 130: v a815d1f9e905954323343cbf2a6543bb
    float32 cyclic with noise 130, cut: w 3d8294e7cac8f3c95fb26a4a3be60a11
    float32 cyclic with noise 130, cut: v a815d1f9e905954323343cbf2a6543bb
    complex64 dense 96: w 98315da8ed456ee010ab5d20255a215f
    complex64 dense 96: v 4ee856e78b0b2c12c47d6186737d4ed7
    complex64 cyclic with noise 130: w 638f2bba8e5ea1b2d49b90f1f8676feb
    complex64 cyclic with noise 130: v 16016f1db5c44d098cab64d060ef2ef9
    complex64 cyclic with noise 130, cut: w 638f2bba8e5ea1b2d49b90f1f8676feb
    complex64 cyclic with noise 130, cut: v 16016f1db5c44d098cab64d060ef2ef9
  |}

(* A small block deflating beneath a large one: an upper Hessenberg matrix of
   order 140, its entries in [0, 1), split at row 100 and balanced. The QR first
   meets the 40 rows below the split, which the double-shift QR finishes,
   updating the rows above them in their columns, then the 100 rows above the
   split, which the multishift QR iterates on, updating the columns to their
   right. With v, its results meet eig's relations, and at epochs of one window,
   the least allowance and one double-shift sweep a launch they keep the bits of
   the library's limits, which are a baseline; launches end at the small block's
   sweeps and after the large one's early deflations, so both blocks ran. *)
let test_eig_block_change () =
  let b = metal () in
  let n = 140 and split = 100 in
  let r = Random.State.make [| 29 |] in
  let hessenberg () =
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n in
        if j >= i - 1 && not (i = split && j = split - 1) then
          real (Random.State.float r 1.)
        else Complex.zero)
  in
  let rec draw tries =
    if tries = 0 then failf "no split matrix balances clear of the factor";
    match balanced n (hessenberg ()) with
    | Some a -> a
    | None -> draw (tries - 1)
  in
  let a = draw 16 in
  b.around (fun () ->
      List.iter
        (fun dt ->
          let x = of_values dt [| n; n |] a in
          check_eig_on b dt ~n a;
          let want = results b (Eig true) x in
          let msg = pp_dt dt ^ ", epochs of 1 and the least allowance" in
          let got, counts =
            limited ~steps:1 (fun () ->
                schur ~epoch:1 ~allowance:1e-9 (fun () -> eig_ends b x))
          in
          (* Only a block of at most 75 rows runs double-shift sweeps, and only
             a larger one early deflations. *)
          greater
            ~msg:(msg ^ ": launches ended at " ^ ends.(4))
            int ~than:0 counts.(4);
          greater
            ~msg:(msg ^ ": launches ended after " ^ ends.(2))
            int ~than:0 counts.(2);
          same_results ~msg want got;
          Printf.printf "%s: w %s\n%s: v %s\n" (pp_dt dt)
            (digest want.(0))
            (pp_dt dt)
            (digest want.(1)))
        floats);
  expect (output ())
  @@ __POS_OF__
       {|
    float32: w 79596a244538985f578cb3d1f7671c01
    float32: v 1fe2428daa08ad279170b9e8142a5fe7
    complex64: w 1d5cc909664bc2ae8280a20b7daa8136
    complex64: v c808a3c967aea52d31471b2091f246dd
  |}

let eig_schur () =
  group "eig's multishift QR"
    [
      prop "each class meets its relations" ~count:2 ~examples:class_examples
        (drawn (Gen.int_range 76 160))
        law_eig_class;
      cases "the cyclic permutation finds the roots of unity" ~id:pp_dt floats
        test_eig_cyclic;
      prop "orders 1 to 3 and around 75" ~count:36 orders_case
        (on law_eig_orders);
      cases "undeflatable windows" ~id:pp_dt floats test_eig_window;
      cases "a full log ends a launch" ~id:pp_dt [ D.Any D.Float32 ]
        test_eig_full_log;
      prop "no bit follows a launch's epoch or allowance" ~count:2
        ~examples:cut_examples cut_case law_eig_cut;
      cases "no bit follows where a launch ends" ~id:pp_dt floats test_eig_cuts;
      cases "a tight reservation holds" ~id:pp_dt floats test_eig_tight;
      cases "no bit follows a matrix's place in its batch" ~id:pp_dt floats
        test_eig_batch;
      prop "no bit follows the phases of a matrix's batch" ~count:1
        ~examples:mixed_examples mixed_case law_eig_mixed;
      prop "values across Hessenberg's panels" ~count:4 ~examples:panel_examples
        panel_case law_eig_panels;
      cases "a panel across isolated rows" ~id:pp_dt floats test_eig_isolated;
      cases "a matrix past a limit is NaN alone" ~id:pp_dt floats
        test_eig_limits;
      test "the bits of eig with v" test_eig_baselines;
      test "a small block deflating beneath a large one" test_eig_block_change;
    ]

(* Tall columns *)

(* An m x n matrix whose column j, or row j where it is wide, is nonzero only on
   the rows, or columns, ≡ j modulo min(m, n), each entry [scale j] times a
   uniform draw: its columns are orthogonal, so its singular values are their
   norms, found in float64 from the entries rounded to float32's. *)
let orthogonal r dt ~m ~n ~scale =
  let k = min m n and cx = is_complex dt in
  let round x = Int32.float_of_bits (Int32.bits_of_float x) in
  let norms = Array.make k 0. in
  let a =
    Array.init (m * n) (fun p ->
        let i = p / n and j = p mod n in
        let line, along = if m >= n then (j, i) else (i, j) in
        if along mod k <> line then Complex.zero
        else begin
          let s = scale line in
          let re = round (s *. uniform r)
          and im = if cx then round (s *. uniform r) else 0. in
          let x = { Complex.re; im } in
          norms.(line) <- norms.(line) +. Complex.norm2 x;
          x
        end)
  in
  (of_values dt [| m; n |] a, Array.map Float.sqrt norms)

(* A column of [m] rows whose parts lie in [0.75, 1) 2^110, whose sum of squares
   overflows: the matrix and its norm, found in float64 from the parts rounded
   to float32's. *)
let large r dt m =
  let round x = Int32.float_of_bits (Int32.bits_of_float x) in
  let part () = round (Float.ldexp (0.875 +. (0.125 *. uniform r)) 110) in
  let cx = is_complex dt in
  let a =
    Array.init m (fun _ ->
        let re = part () in
        { Complex.re; im = (if cx then part () else 0.) })
  in
  let sum = Array.fold_left (fun s x -> s +. Complex.norm2 x) 0. a in
  (of_values dt [| m; 1 |] a, [| Float.sqrt sum |])

(* svd of tall and wide matrices of up to 200,000 rows or columns against their
   orthogonal columns' norms, and of a dense one against its known values, with
   the vectors' relations on sampled elements: columns whose squares underflow,
   a zero column, a zero matrix, a column whose sum of squares overflows; and a
   NaN in the last row makes every result NaN. *)
let test_tall_values dt =
  let b = metal () in
  let r = Random.State.make [| 21 |] in
  let one = Fun.const 1. in
  let scaled col s j = if j = col then s else 1. in
  let check ~m ~n (x, sigma) =
    check_singular b ~vectors:(Sampled 64) dt ~m ~n x sigma
  in
  b.around (fun () ->
      check ~m:200_003 ~n:3 (orthogonal r dt ~m:200_003 ~n:3 ~scale:one);
      check ~m:4 ~n:131_079 (orthogonal r dt ~m:4 ~n:131_079 ~scale:one);
      let m = 70_001 in
      let sigma = Array.init 32 (graded r) in
      check ~m ~n:32 (singular dt ~m ~n:32 r sigma, sigma);
      List.iter
        (fun scale -> check ~m ~n:3 (orthogonal r dt ~m ~n:3 ~scale))
        [ scaled 1 1e-19; scaled 1 1e-36; scaled 2 0.; Fun.const 0. ];
      check ~m ~n:1 (large r dt m);
      let v = values (fst (orthogonal r dt ~m ~n:3 ~scale:one)) in
      v.((m * 3) - 1) <- { Complex.re = Float.nan; im = 0. };
      Array.iteri
        (fun i y ->
          equal ~msg:(Printf.sprintf "a NaN's result %d" i) int 0 (numbers y))
        (results b (Svd (Some Reduced)) (of_values dt [| m; 3 |] v)))

(* svd of tall matrices gives the bits they give alone at each budget down to a
   3^11th of a launch's, at batch positions 0 and 2, with the vectors and
   without. *)
let test_tall_splits dt =
  let b = metal () in
  let r = Random.State.make [| 22 |] in
  let m = 100_001 in
  let x, _ = orthogonal r dt ~m ~n:2 ~scale:(Fun.const 1.) in
  let y, _ =
    orthogonal r dt ~m ~n:2 ~scale:(fun j -> if j = 1 then 1e-19 else 1.)
  in
  let batch =
    of_values dt [| 3; m; 2 |] (Array.concat [ values x; values y; values x ])
  in
  let check rt =
    let alone = results b rt x and other = results b rt y in
    let all = results b rt batch in
    let at i =
      Array.map
        (fun a ->
          let per = Array.length a / 3 in
          Array.sub a (i * per) per)
        all
    in
    same_results ~msg:"position 0" alone (at 0);
    same_results ~msg:"position 1" other (at 1);
    same_results ~msg:"position 2" alone (at 2);
    let _, first, most = check_splits ~msg:"the batch" b rt batch in
    greater ~msg:"launches at the least budget" int ~than:first most
  in
  b.around (fun () -> List.iter check [ Svd None; Svd (Some Reduced) ])

(* svd's planning of [nb] m x n matrices at [dt], with the vectors [f] asks for,
   on facts alone: no GPU, no buffer. *)
let svd_planned ?f ?(nb = 1) dt m n =
  let facts buffer dt shape =
    {
      Nx_metal.Operands.dtype = dt;
      layout = L.contiguous (Iarray.of_array shape);
      buffer;
      skew = 0;
      residue = 0;
      pad = None;
    }
  in
  let vectors =
    Option.map
      (fun f ->
        let uc, vr = svd_columns f ~m ~n in
        (facts 2 dt [| nb; m; uc |], facts 3 dt [| nb; vr; n |]))
      f
  in
  Nx_metal.Spectral.svd_of_facts ~gpu:declared
    ~s:(facts 0 (D.Any D.Float32) [| nb; Int.min m n |])
    ?vectors
    (facts 1 dt [| nb; m; n |])

(* The plan of {!svd_planned}, and its call's name. *)
let svd_plan ?f ?nb (D.Any d as dt) m n =
  let msg = Printf.sprintf "%s %d x %d" (D.name d) m n in
  match svd_planned ?f ?nb dt m n with
  | Error a -> failf "%s: %a" msg pp_answer a
  | Ok None -> failf "%s: no plan" msg
  | Ok (Some p) -> (msg, p)

(* Each launch of the plan [p] keeps within the budget. *)
let within_budget (what, (p : Plan.t)) =
  Array.iter
    (fun (l : Plan.launch) ->
      at_most ~msg:(what ^ ", a launch") float_exact ~than:Plan.budget
        (Plan.seconds ~gpu:declared ~threads:(K.threads l.kernel)
           ~groups:l.groups ~resident:l.resident l.cost))
    (Plan.unroll p.runs)

(* svd plans for tall float32 and complex64 matrices of 2^33 bytes, whose
   workspace fills a 32 GiB device, and the values' for matrices nearly square,
   whose QR's last panel has few rows and columns: no step of a column declines
   below memory, and each launch keeps within the budget. *)
let test_tall_plans () =
  List.iter
    (fun (nb, dt, m, n, f) -> within_budget (svd_plan ?f ~nb dt m n))
    (List.concat_map
       (fun (D.Any d as dt) ->
         let tall (k, f) = (1, dt, (1 lsl 33) / (D.bytes d 1 * k), k, f) in
         let near (nb, m, n) = (nb, dt, m, n, None) in
         List.map tall
           [
             (1, None);
             (4, None);
             (32, None);
             (256, None);
             (1, Some Nx_kernel.Reduced);
             (4, Some Reduced);
             (32, Some Reduced);
             (256, Some Reduced);
           ]
         @ List.map near
             [
               (1, 1666, 1665);
               (1, 2409, 2408);
               (3, 2409, 2408);
               (1, 2408, 2409);
               (1, 5001, 5000);
               (1, 10001, 10000);
             ])
       floats)

(* svd plans up to the orders nx_metal.mli states and declines past them, each
   launch of its plans within the budget. *)
let test_svd_orders () =
  List.iter
    (fun dt ->
      List.iter
        (fun (f, below, past) ->
          within_budget (svd_plan ?f dt below below);
          match svd_planned ?f dt past past with
          | Error A.Declined -> ()
          | Error a -> failf "order %d: %a" past pp_answer a
          | Ok _ -> failf "order %d: a plan" past)
        [ (Some Nx_kernel.Reduced, 14_400, 14_600); (None, 52_900, 53_500) ])
    floats

let tall () =
  group "tall columns"
    [
      cases "svd finds a tall or wide matrix's values and vectors" ~id:pp_dt
        floats test_tall_values;
      cases "no bit follows a tall column's launches" ~id:pp_dt floats
        test_tall_splits;
      test "svd of tall and wide matrices of more than 32 columns" (fun () ->
          alone test_svd_tall ());
      test "svd plans below memory" test_tall_plans;
      test "svd plans to the orders the interface states" test_svd_orders;
    ]

(* Memory *)

(* The workspace bytes nx_metal.mli states for eig of one matrix of order [n] at
   [t] bytes an element, with or without [vectors]: [n² + 97 n + 1,024] elements
   for [w] alone, and with [v] at most [3 n² + 97 n + 1,024] up to order 512 and
   [n² + 1,604 n + 1,024] past it, [4 n] floats, [n] ints, 148 bytes, a scratch,
   the largest of [4 n] bytes, past order 75 [min(8 n², 4,096 + 2{^17} t)]
   bytes, and [4 (b + 1) ⌈n / 127⌉] bytes and past order 127 [128 (b + 1)]
   elements more, [b = min(n, 512)], for its products at most [641 n +
   1,171,456] elements, and alignment at most 512 bytes. *)
let eig_workspace ~t ~vectors n =
  let bw = Int.min n 512 in
  let scratch =
    List.fold_left Int.max (4 * n)
      [
        (if n > 75 then Int.min (8 * n * n) (4096 + (131_072 * t)) else 0);
        ((4 * (bw + 1) * ((n + 126) / 127))
        + if n > 127 then 128 * (bw + 1) * t else 0);
      ]
  in
  let products = (641 * n) + 1_171_456 in
  let elements =
    if not vectors then (n * n) + (97 * n) + 1_024
    else if n <= 512 then (3 * n * n) + (97 * n) + 1_024
    else (n * n) + (1_604 * n) + 1_024
  in
  (t * (elements + products)) + (4 * 5 * n) + 148 + scratch + 512

(* eigh's plans take at most the workspace nx_metal.mli states past order 32:
   [n² + 62 n] elements, [3 n] floats, [6 n] ints and 32 bytes a matrix for [w]
   alone; with [v], [2 n² + 1,840 n] elements, [3 n² + 82 n] floats, [8 n] ints
   and 24 bytes; and for alignment 512 bytes a matrix and 2 KiB a call. *)
let test_eigh_planned_workspace () =
  let check (D.Any d as dt) ~vectors ~nb n =
    let host d s = A.Any (A.create Rig.host d (Iarray.of_array s)) in
    let x = A.create Rig.host d (Iarray.of_array [| nb; n; n |]) in
    let w = host D.Float32 [| nb; n |] in
    let dsts = if vectors then [| w; host d [| nb; n; n |] |] else [| w |] in
    let facts =
      Nx_metal.Operands.v ~dsts:(Iarray.of_array dsts)
        (Iarray.of_array [| Nx_kernel.Plain x |])
    in
    let elements, words, bytes =
      if vectors then ((2 * n * n) + (1_840 * n), (3 * n * n) + (90 * n), 24)
      else ((n * n) + (62 * n), 9 * n, 32)
    in
    let per = (D.bytes d 1 * elements) + (4 * words) + bytes + 512 in
    let msg =
      Printf.sprintf "%d of %s, order %d%s" nb (pp_dt dt) n
        (if vectors then ", with v" else "")
    in
    match Nx_metal.Spectral.eigh ~gpu:declared facts with
    | Ok (Some p) ->
        let fresh =
          Array.fold_left
            (fun m s -> match s with Plan.Fresh k -> m + k | _ -> m)
            0 p.slots
        in
        at_most ~msg int ~than:((nb * per) + 2048) (p.workspace + fresh)
    | Ok None | Error _ -> failf "%s: no plan" msg
  in
  List.iter
    (fun dt ->
      List.iter
        (fun n ->
          List.iter
            (fun vectors ->
              check dt ~vectors ~nb:1 n;
              check dt ~vectors ~nb:3 n)
            [ false; true ])
        [ 33; 64; 130; 256; 512; 1026; 1282; 2048; 2914 ])
    floats

(* The workspace bytes nx_metal.mli states for svd of one m x n matrix of more
   than 32 rows or columns at [t] bytes an element, with the vectors [f] asks
   for or without: with [M = max(m, n)], [k = min(m, n)] and [b = min(k, 128)],
   for [s] alone [k² + 102 k + 128] elements, [7 k] floats, [6 k] ints and 36
   bytes, and where [M > k] [M k + 2 M + k + b (2 M + 4 k)] elements more; with
   the vectors, [c] the columns of the factor of [M] rows, [k (3 M + 2 c + 4 k +
   2) + 2 M] elements, [k] floats and 36 bytes where [k <= 32], and past it [14
   k² + 190 k + 8,192] floats beside [s]'s elements, and where [M > k] [M k + 2
   M + k + b (2 M + 4 k + 2 c)] elements more; for its products' sums at most
   [64 b min(c, 1,024)] elements where [M > k], [c = k] for [s] alone; alignment
   is left to the caller. *)
let svd_workspace ~t ?f m n =
  let mm = Int.max m n and k = Int.min m n in
  let b = Int.min k 128 in
  let c = match f with Some Nx_kernel.Complete -> mm | _ -> k in
  let sums = if mm > k then 64 * b * Int.min c 1_024 else 0 in
  let past ~c ~floats =
    let first =
      if mm > k then
        (mm * k) + (2 * mm) + k + (b * ((2 * mm) + (4 * k) + (2 * c)))
      else 0
    in
    (t * ((k * k) + (102 * k) + 128 + first + sums)) + (4 * floats) + 36
  in
  match f with
  | None -> past ~c:0 ~floats:(13 * k)
  | Some _ when k > 32 -> past ~c ~floats:((14 * k * k) + (190 * k) + 8_192)
  | Some _ ->
      (t * ((k * ((3 * mm) + (2 * c) + (4 * k) + 2)) + (2 * mm) + sums))
      + (4 * k) + 36

(* svd's plans take at most the workspace the interface states, at every path:
   without a QR and with one, of one block and of many, up to 2^30 rows but for
   complete factors, which have m² elements. *)
let test_svd_planned_workspace () =
  let check dt m n f nb =
    let (D.Any d) = dt in
    let what, p = svd_plan ?f ~nb dt m n in
    let fresh =
      Array.fold_left
        (fun m s -> match s with Plan.Fresh k -> m + k | _ -> m)
        0 p.slots
    in
    at_most
      ~msg:(Printf.sprintf "%d of %s" nb what)
      int
      ~than:((nb * (svd_workspace ~t:(D.bytes d 1) ?f m n + 512)) + 2048)
      (p.workspace + fresh)
  in
  let shapes =
    [
      (33, 1);
      (8, 40);
      (3000, 32);
      (33, 33);
      (129, 129);
      (300, 300);
      (1000, 1000);
      (40, 70);
      (1000, 200);
      (65536, 64);
      (2049, 2048);
      (20_000, 1100);
      (1 lsl 30, 1);
      (4_000_000, 4);
      (3_000_000, 33);
    ]
  in
  List.iter
    (fun dt ->
      List.iter
        (fun (m, n) ->
          List.iter
            (fun f ->
              if f <> Some Nx_kernel.Complete || m <= 65536 then begin
                check dt m n f 1;
                check dt m n f 3
              end)
            [ None; Some Nx_kernel.Reduced; Some Complete ])
        shapes)
    floats

(* eigh past 32 takes [n² + 62 n] elements, [3 n] floats, [6 n] ints and 32
   bytes a matrix for [w] alone, and [2 n² + 1,840 n] elements, [3 n² + 82 n]
   floats, [8 n] ints and 24 bytes with [v], alignment at most 512 bytes a
   matrix and 2 KiB a call; an [a] that is not C-contiguous [m n] elements more
   a matrix, for its copy; svd past 32 and eig as [svd_workspace] and
   [eig_workspace], and alignment at most 512 bytes a matrix and 2 KiB a
   call. *)
let test_memory () =
  let b = metal () in
  let module Kn = (val b.kernels) in
  let wait x = Rig.Buffer.wait (A.buffer x) Read_write in
  let make d s = A.create b.device d (Iarray.of_array s) in
  b.around (fun () ->
      let nb = 2 and m = 70 and k = 40 in
      let a = make D.Float32 [| nb; m; k |]
      and s = make D.Float32 [| nb; k |] in
      let per = svd_workspace ~t:4 m k + 512 in
      Kernels_cases.loop_held b
        ~bound:((nb * per) + 2048)
        (fun () ->
          equal answer A.Done (Kn.svd ~s a);
          wait s);
      let at =
        Option.get
          (A.move
             (Nx_array.Move.Permute (Iarray.of_array [| 0; 2; 1 |]))
             (make D.Float32 [| nb; k; m |]))
      in
      Kernels_cases.loop_held b
        ~bound:((nb * (per + (4 * m * k))) + 2048)
        (fun () ->
          equal answer A.Done (Kn.svd ~s at);
          wait s);
      let nb = 2 and n = 40 in
      let a = make D.Float32 [| nb; n; n |]
      and w = make D.Float32 [| nb; n |]
      and v = make D.Float32 [| nb; n; n |] in
      let per = (4 * ((n * n) + (71 * n))) + 32 + 512 in
      Kernels_cases.loop_held b
        ~bound:((nb * per) + 2048)
        (fun () ->
          equal answer A.Done (Kn.eigh ~w a);
          wait w);
      let per = (4 * ((5 * n * n) + (885 * n))) + 24 + 512 in
      Kernels_cases.loop_held b
        ~bound:((nb * per) + 2048)
        (fun () ->
          equal answer A.Done (Kn.eigh ~w ~v a);
          wait v);
      List.iter
        (fun (n, nb) ->
          let a = make D.Float32 [| nb; n; n |]
          and w = make D.Complex64 [| nb; n |]
          and v = make D.Complex64 [| nb; n; n |] in
          let alone = eig_workspace ~t:4 ~vectors:false n
          and with_v = eig_workspace ~t:4 ~vectors:true n in
          Kernels_cases.loop_held b
            ~bound:((nb * alone) + 2048)
            (fun () ->
              equal answer A.Done (Kn.eig ~w a);
              wait w);
          Kernels_cases.loop_held b
            ~bound:((nb * with_v) + 2048)
            (fun () ->
              equal answer A.Done (Kn.eig ~w ~v a);
              wait v))
        [ (16, 3); (80, 3); (520, 1) ])

(* eig's vectors *)

(* The plan of eig of one [n] x [n] matrix at [dt], with v unless
   [~vectors:false], on the host's facts: no GPU; None where it declines. *)
let eig_plans ?(vectors = true) (D.Any dt) n =
  let host d s = A.Any (A.create Rig.host d (Iarray.of_array s)) in
  let x = A.create Rig.host dt (Iarray.of_array [| n; n |]) in
  let w = host D.Complex64 [| n |] in
  let dsts =
    if vectors then [| w; host D.Complex64 [| n; n |] |] else [| w |]
  in
  let facts =
    Nx_metal.Operands.v ~dsts:(Iarray.of_array dsts)
      (Iarray.of_array [| Nx_kernel.Plain x |])
  in
  match Nx_metal.Spectral.eig ~gpu:declared facts with
  | Ok (Some p) -> Some p
  | Ok None | Error _ -> None

(* Under the least limits, so that plans stay small; no decline moves. *)
let least f = schur ~sweeps:0 ~shifts:0 (fun () -> limited ~qr:0 f)

(* eig's values of one matrix plan, without a device, at every order to 3,200 at
   float32 and 1,650 at complex64, below the orders nx_metal.mli states: no
   step's launches pass the budget, the Hessenberg reduction's panels among
   them. Under the least limits, so that plans stay small; test_eig_whole_plans
   checks that whole calls decline past the stated orders. *)
let eig_orders =
  let pp ppf (D.Any d, n) = Format.fprintf ppf "%s %d x %d" (D.name d) n n in
  Gen.with_pp pp
    (Gen.frequency
       [
         (1, Gen.map (fun n -> (D.Any D.Float32, n)) (Gen.int_range 1 3200));
         (1, Gen.map (fun n -> (D.Any D.Complex64, n)) (Gen.int_range 1 1650));
       ])

let law_eig_plans (D.Any d, n) =
  let host (D.Any d) s = A.Any (A.create Rig.host d (Iarray.of_array s)) in
  let a = A.create Rig.host d (Iarray.of_list [ n; n ]) in
  cover "past order 1000" (n > 1000);
  match
    least (fun () ->
        Nx_metal.Spectral.eig ~gpu:declared
          (Nx_metal.Operands.v
             ~dsts:(Iarray.of_list [ host (D.Any D.Complex64) [| n |] ])
             (Iarray.of_list [ Nx_kernel.Plain a ])))
  with
  | Ok (Some _) -> ()
  | Ok None -> fail "no plan"
  | Error a -> failf "%a" pp_answer a

(* eig with v of order 800 at float32 and 600 at complex64, seven and five
   blocks of rows of the back substitution and two of 512 columns, past the
   orders at which a thread a column once declined. The matrix is upper
   triangular, of distinct diagonal values on a grid of 1/64 and entries in ±1
   above, and on reals 2 x 2 blocks [α 1/2; −1/2 α] at rows 287-288, across the
   boundary of the blocks of columns, and 401-402: balancing isolates the rows
   outside 287 to 402, and the QR, every other subdiagonal zero, leaves the
   blocks at their rows. Its eigenvalues are the diagonal's and α ± i/2, w is
   read off the diagonal, each pair's at its rows, and sorted, the k-th value of
   w is within g max|λ| + h of the k-th of them, under half their spacing. Each
   of 64 columns of v spread over the blocks, and the pairs', has norm within g
   of 1 and ‖a v_j − w_j v_j‖₂ <= (g ‖a‖_F + h) ‖v_j‖₂, computed in double,
   whose rounding is far below g at these orders. *)
let test_eig_wide dt =
  let b = metal () in
  let n = if is_complex dt then 600 else 800 in
  let r = Random.State.make [| 5 |] in
  let real_dt = not (is_complex dt) in
  let pairs = if real_dt then [ n - 513; 401 ] else [] in
  let a = Array.make (n * n) Complex.zero in
  let want = ref [] in
  let i = ref 0 in
  while !i < n do
    let diag = real (float_of_int (!i - (n / 2)) /. 64.) in
    if List.mem !i pairs then begin
      a.((!i * n) + !i) <- diag;
      a.((!i * n) + !i + 1) <- real 0.5;
      a.(((!i + 1) * n) + !i) <- real (-0.5);
      a.(((!i + 1) * n) + !i + 1) <- diag;
      want := { diag with im = 0.5 } :: { diag with im = -0.5 } :: !want;
      i := !i + 2
    end
    else begin
      a.((!i * n) + !i) <- diag;
      want := diag :: !want;
      incr i
    end
  done;
  for i = 0 to n - 1 do
    for j = i + 1 to n - 1 do
      if a.((i * n) + j) = Complex.zero then a.((i * n) + j) <- draw r dt
    done
  done;
  let norm = sqrt (Array.fold_left (fun s z -> s +. Complex.norm2 z) 0. a) in
  let g = eig_bound dt n in
  let h = eig_term ~underflow:b.underflow ~e:0 dt n in
  let bound = (g *. norm) +. h in
  let largest =
    List.fold_left (fun m y -> Float.max m (Complex.norm y)) 0. !want
  in
  (* By 64 re rounded, then im: [want]'s real parts are multiples of 1/64 and w
     lies within 4.8e-3 of them, so both sort alike. *)
  let sorted l =
    let key z = (Float.round (z.Complex.re *. 64.), z.Complex.im) in
    List.sort (fun y z -> compare (key y) (key z)) l
  in
  b.around (fun () ->
      let w, v = eig_of b (of_values dt [| n; n |] a) in
      let worst = { ratio = 0.; where = "" } in
      List.iteri
        (fun k (z, y) ->
          worse worst
            ~bound:((g *. largest) +. h)
            ~residual:(Complex.norm (Complex.sub z y))
            (fun () -> Printf.sprintf "eigenvalue %d" k))
        (List.combine (sorted (Array.to_list w)) (sorted !want));
      List.iter
        (fun p ->
          let at im = { (a.((p * n) + p)) with im } in
          List.iter
            (fun (j, y) ->
              worse worst
                ~bound:((g *. largest) +. h)
                ~residual:(Complex.norm (Complex.sub w.(j) y))
                (fun () -> Printf.sprintf "w_%d, of the pair at %d" j p))
            [ (p, at 0.5); (p + 1, at (-0.5)) ])
        pairs;
      let pair = List.concat_map (fun p -> [ p; p + 1 ]) pairs in
      let columns = List.init 64 (fun k -> k * n / 64) @ pair in
      List.iter
        (fun j ->
          let vj i = v.((i * n) + j) in
          let len = ref 0. and res = ref 0. in
          for i = 0 to n - 1 do
            len := !len +. Complex.norm2 (vj i);
            let s = ref (Complex.neg (Complex.mul w.(j) (vj i))) in
            for p = Int.max 0 (i - 1) to n - 1 do
              s := Complex.add !s (Complex.mul a.((i * n) + p) (vj p))
            done;
            res := !res +. Complex.norm2 !s
          done;
          worse worst ~bound:g
            ~residual:(Float.abs (sqrt !len -. 1.))
            (fun () -> Printf.sprintf "‖v_%d‖ - 1" j);
          worse worst
            ~bound:(bound *. sqrt !len)
            ~residual:(sqrt !res)
            (fun () -> Printf.sprintf "a v_%d - w_%d v_%d" j j j))
        columns;
      check_worst worst)

(* An upper triangular matrix of order [n] of ones on its diagonal and entries
   in ±100 above it, with on reals 2 x 2 blocks [1 1/2; −1/2 1] at rows [pairs]:
   balancing isolates every row but the blocks', the QR leaves it as its Schur
   form, and the back substitution divides by about ulp at each row of an equal
   value, so that its scalings fire in every block. *)
let defective dt n ~pairs =
  let r = Random.State.make [| n |] in
  let real_dt = not (is_complex dt) in
  let a = Array.make (n * n) Complex.zero in
  for i = 0 to n - 1 do
    a.((i * n) + i) <- Complex.one;
    for j = i + 1 to n - 1 do
      let z = draw r dt in
      a.((i * n) + j) <- Complex.mul { re = 100.; im = 0. } z
    done
  done;
  if real_dt then
    List.iter
      (fun p ->
        a.((p * n) + p + 1) <- { re = 0.5; im = 0. };
        a.(((p + 1) * n) + p) <- { re = -0.5; im = 0. })
      pairs;
  a

(* The back substitution's blocks: rows [127 r, 127 (r + 1)) of block r, run
   from its last row up in rounds of the limit's [steps] rows. *)
let block_rows = 127
let block_of k = k / block_rows
let block_end ~n k = Int.min n ((block_of k + 1) * block_rows)

(* Whether row [k], a step's lower row, opens a round of [steps] rows. *)
let opens ~n ~steps k = (block_end ~n k - 1 - k) mod steps = 0

(* The row at which column [c] of the defective matrix [a] passes the
   substitution's bignum unscaled, xTREVC3's [(1 - ulp) / (tiny n / ulp)] at
   float32, each row dividing by the eigenvalue's perturbation [ulp]: the row at
   or below which a guard fires. None where no row does, or where the walk meets
   a 2 x 2 block's row of [pairs] first. *)
let passes_at a ~n ~pairs c =
  let ulp = 0x1p-22 in
  let bignum = (1. -. ulp) /. (0x1p-126 *. float_of_int n /. ulp) in
  let in_pair k = List.exists (fun p -> k = p || k = p + 1) pairs in
  let x = Array.make n Complex.zero in
  x.(c) <- Complex.one;
  let rec go k =
    if k < 0 || in_pair k then None
    else begin
      let s = ref Complex.zero in
      for m = k + 1 to c do
        s := Complex.add !s (Complex.mul a.((k * n) + m) x.(m))
      done;
      x.(k) <- Complex.div (Complex.neg !s) { re = ulp; im = 0. };
      if Complex.norm x.(k) > bignum then Some k else go (k - 1)
    end
  in
  if in_pair c then None else go (c - 1)

(* A case of the slices law: a dtype, an order, the upper rows of the 2 x 2
   blocks on reals, and the rows a launch of the substitution runs. *)
let pp_slices ppf (~dt, ~n, ~pairs, ~steps) =
  Format.fprintf ppf "%a of order %d, 2 x 2 blocks at [%s], rounds of %d"
    pp_dtype dt n
    (String.concat "; " (List.map string_of_int pairs))
    steps

(* Rows three apart or more, so that no two blocks touch. *)
let apart rows =
  List.fold_left
    (fun acc p -> match acc with q :: _ when p - q < 3 -> acc | _ -> p :: acc)
    []
    (List.sort_uniq compare rows)
  |> List.rev

let slices_case =
  Gen.with_pp pp_slices
    (let open Gen in
     let* dt = of_list ~pp:pp_dtype floats in
     let* n = of_list ~pp:Format.pp_print_int [ 80; 130; 300 ] in
     let* steps = of_list ~pp:Format.pp_print_int [ 1; 3; 7 ] in
     let+ pairs = list ~size:(int_range 0 3) (int_range 1 (n - 3)) in
     (~dt, ~n, ~pairs:(apart pairs), ~steps))

(* The defective matrix's covers: its 2 x 2 blocks against the blocks and
   rounds, and where its guards fire, each a column's row at which it passes
   bignum within the block of its first row. *)
let slices_covers (~dt, ~n, ~pairs, ~steps) a =
  let pairs = if is_complex dt then [] else pairs in
  cover_dtype dt;
  let within p = block_of p = block_of (p + 1) in
  cover "a 2 x 2 block split across rounds in a block"
    (List.exists (fun p -> within p && opens ~n ~steps p) pairs);
  cover "a 2 x 2 block split across blocks, its lower row a block's first"
    (List.exists (fun p -> (p + 1) mod block_rows = 0) pairs);
  cover "a pair whose row above opens a round"
    (List.exists
       (fun p ->
         p > 0 && block_of (p - 1) = block_of p && opens ~n ~steps (p - 1))
       pairs);
  let fired =
    List.filter_map
      (fun c ->
        match passes_at a ~n ~pairs c with
        | Some k when block_of k = block_of (c - 1) -> Some (c, k)
        | _ -> None)
      (List.init (n - 1) (fun c -> c + 1))
  in
  cover "a guard above the bottom block"
    (List.exists (fun (_, k) -> block_of k < block_of (n - 1)) fired);
  cover "a guard in a resumed round"
    (List.exists
       (fun (c, k) ->
         (block_end ~n k - 1 - k) / steps <> (block_end ~n k - c) / steps)
       fired)

(* With the substitution in rounds of 1, 3 and 7 rows, eig with v on the
   defective matrix gives the library's bits, and the library's run meets eig's
   relations: no bit follows where a round or a block's launch ends. The named
   examples take order 130, two blocks, in rounds of 1 at each dtype: at float32
   an interior 2 x 2 block, split across rounds, whose row above opens a round,
   and one whose lower row is a block's first (127); guards that fire above the
   bottom block and in a resumed round. Each matrix's library bits are computed
   once. *)
let slices_bits = Hashtbl.create 8

let law_eig_slices ((~dt, ~n, ~pairs, ~steps) as c) =
  let pairs = if is_complex dt then [] else pairs in
  let a = defective dt n ~pairs in
  slices_covers c a;
  let b = metal () in
  let x = of_values dt [| n; n |] a in
  b.around (fun () ->
      let want =
        match Hashtbl.find_opt slices_bits (dt, n, pairs) with
        | Some w -> w
        | None ->
            let w, _ = eig_ends b x in
            check_eig_of b dt ~n x (of_bits w.(0)) (of_bits w.(1));
            Hashtbl.replace slices_bits (dt, n, pairs) w;
            w
      in
      let kb =
        if is_complex dt then K.Sp_eig_block_c64 else K.Sp_eig_block_f32
      in
      let (got, _), sliced =
        limited ~steps (fun () -> launches kb (fun () -> eig_ends b x))
      in
      let msg = Format.asprintf "%a" pp_slices c in
      greater
        ~msg:(msg ^ ": launches past one a block")
        int
        ~than:(block_of (n - 1) + 1)
        sliced;
      same_results ~msg want got)

let slices_examples =
  List.map (fun dt -> (~dt, ~n:130, ~pairs:[ 40; 126 ], ~steps:1)) floats

(* eig's planned workspace, the device's workspace or the fresh buffer of its
   peak (plan.mli's finish), within the bytes the mli states for one matrix and
   a call's 2 KiB of alignment, at orders 2,048 and 4,100, w alone and with v.
   Past order about 1,450 an n² term in the products' sums would pass the bound,
   where test_memory's orders stay under its constant. Planning alone, no
   GPU. *)
let test_eig_planned_workspace () =
  List.iter
    (fun (name, dt, t) ->
      List.iter
        (fun (n, vectors) ->
          let msg = Printf.sprintf "%s %d, v %b" name n vectors in
          match least (fun () -> eig_plans ~vectors dt n) with
          | None -> failf "%s: declined" msg
          | Some p ->
              let fresh =
                Array.fold_left
                  (fun m s -> match s with Plan.Fresh k -> m + k | _ -> m)
                  0 p.slots
              in
              at_most ~msg int
                ~than:(eig_workspace ~t ~vectors n + 2048)
                (p.workspace + fresh))
        [ (2048, false); (2048, true); (4100, false); (4100, true) ])
    [ ("float32", D.Any D.Float32, 4); ("complex64", D.Any D.Complex64, 8) ]

(* Planned on the host's facts past a thread's back substitution, eig with v:
   each launch's estimate lies within the budget, so its bytes within what the
   budget moves at the bandwidth; and the substitution packs its units, each
   launch but a block's last holding more than the budget less one unit's share,
   so that its launches number at most its blocks and its estimates over that.
   Its blocks are, for each block of 512 columns from the right, those of 127
   rows from the bottom up to the block's last column. *)
let test_eig_vector_plans () =
  let line (name, dt, n) =
    let kb =
      match dt with
      | D.Any D.Complex64 -> K.Sp_eig_block_c64
      | _ -> K.Sp_eig_block_f32
    in
    let p =
      match least (fun () -> eig_plans dt n) with
      | Some p -> p
      | None -> failf "%s eig of order %d declined" name n
    in
    let launches = Plan.unroll p.runs in
    let est (l : Plan.launch) cost =
      Plan.seconds ~gpu:declared ~threads:(K.threads l.kernel) ~groups:l.groups
        ~resident:l.resident cost
    in
    let budget = Plan.allowed () in
    let bw = Int.min n 512 in
    let blocks = ref 0 in
    for j = 0 to ((n + bw - 1) / bw) - 1 do
      blocks := !blocks + ((n - (j * bw) + 126) / 127)
    done;
    let blocks = !blocks in
    let total = ref 0. and unit = ref 0. and count = ref 0 in
    Array.iter
      (fun (l : Plan.launch) ->
        let msg = Printf.sprintf "%s %d: a launch" name n in
        at_most ~msg float_exact ~than:budget (est l l.cost);
        if l.kernel = kb then begin
          let g, _, _ = l.groups in
          let more =
            {
              l.cost with
              bytes = l.cost.bytes / g * (g + 1);
              ops = l.cost.ops / g * (g + 1);
            }
          in
          incr count;
          total := !total +. est l l.cost;
          unit :=
            Float.max !unit
              (est { l with groups = (g + 1, 1, 1) } more -. est l l.cost)
        end)
      launches;
    at_most
      ~msg:(Printf.sprintf "%s %d: the substitution's launches" name n)
      int
      ~than:(blocks + int_of_float (Float.ceil (!total /. (budget -. !unit))))
      !count;
    Printf.printf "%s %d: %d launches, %d substituting\n" name n
      (Array.length launches) !count
  in
  List.iter line
    [
      ("float32", D.Any D.Float32, 800);
      ("float32", D.Any D.Float32, 6000);
      ("complex64", D.Any D.Complex64, 400);
      ("complex64", D.Any D.Complex64, 4100);
    ];
  expect (output ())
  @@ __POS_OF__
       {|
    float32 800: 3702 launches, 10 substituting
    float32 6000: 55062 launches, 319 substituting
    complex64 400: 1910 launches, 4 substituting
    complex64 4100: 37138 launches, 273 substituting
  |}

(* The orders nx_metal.mli states eig declines past: its name, dtype, whether
   with v, and the order. *)
let stated =
  [
    ("float32", D.Any D.Float32, false, 35900);
    ("complex64", D.Any D.Complex64, false, 35900);
    ("float32", D.Any D.Float32, true, 35900);
    ("complex64", D.Any D.Complex64, true, 25200);
  ]

(* eig's whole calls, with no buffer, decline at 1.03 of each order the mli
   states, w alone and with v, under the least limits, which change only how
   many launches the QR reserves. A call below a stated order plans millions of
   launches, seconds and over a GB of them; law_eig_plans covers smaller
   orders. *)
let test_eig_whole_plans () =
  let facts buffer dt shape =
    {
      Nx_metal.Operands.dtype = dt;
      layout = L.contiguous (Iarray.of_array shape);
      buffer;
      skew = 0;
      residue = 0;
      pad = None;
    }
  in
  let c64 = D.Any D.Complex64 in
  List.iter
    (fun (name, dt, vectors, order) ->
      let n = order * 103 / 100 in
      let v = if vectors then Some (facts 2 c64 [| n; n |]) else None in
      let msg =
        Printf.sprintf "%s of order %d%s" name n
          (if vectors then " with v" else "")
      in
      match
        least (fun () ->
            Nx_metal.Spectral.eig_of_facts ~gpu:declared
              ~w:(facts 0 c64 [| n |]) ?v
              (facts 1 dt [| n; n |]))
      with
      | Error a -> equal ~msg answer A.Declined a
      | Ok _ -> failf "%s: plans" msg)
    stated

(* eig's last step, run alone on a workspace of two matrices of order 4 at
   complex64 that did not fail: the first's Z X has column 0 all NaN, a column
   no finite operand is known to give, and the identity's other columns. A
   launch over the first matrix's columns makes column 0 NaN and writes nothing
   of the second matrix, whose v holds -1 - i. The workspace's words are
   sp_eig.h's eig_of. *)
let test_eig_finish_nan () =
  let b = metal () in
  let n = 4 and tnb = K.sp_tnb in
  let nn = n * n in
  (* In 4-byte words, at complex64: H, which holds Z X; at order 4 a scratch of
     n² elements; τ, Y, V and T; the reals and the words; then X. *)
  let xs = 0 in
  let scale = (4 * nn) + (2 * n) + (4 * n * tnb) + (2 * tnb * tnb) in
  let ok = scale + (5 * n) in
  let x = (((ok + 4 + K.sp_eig_state) * 4) + 15) / 16 * 16 in
  let per = (x + (8 * nn) + 255) / 256 * 256 in
  let ws = Array.make (per / 4) 0l in
  let word = Int32.bits_of_float in
  for i = 0 to n - 1 do
    ws.(scale + i) <- word 1.;
    for j = 0 to n - 1 do
      let re = if j = 0 then Float.nan else if i = j then 1. else 0. in
      ws.(xs + (2 * ((i * n) + j))) <- word re;
      ws.(xs + (2 * ((i * n) + j)) + 1) <- word (if j = 0 then re else 0.)
    done
  done;
  ws.(ok) <- 1l;
  ws.(ok + 3) <- Int32.of_int (n - 1);
  b.around (fun () ->
      let v =
        Support.on b
          (A.of_array D.Complex64
             (Iarray.of_array [| 2; n; n |])
             (Array.make (2 * nn) { Complex.re = -1.; im = -1. }))
      in
      let wsp =
        Support.on b (A.of_array D.Int32 (Iarray.of_array [| per / 4 |]) ws)
      in
      let p = Plan.make ~gpu:(Nx_metal.gpu b.device) in
      let k = K.Sp_eig_finish in
      let w = Plan.words k in
      List.iter
        (fun (i, x) -> Plan.set w i x)
        [
          (K.sp_eig_n, n);
          (K.sp_eig_parts, 2);
          (K.sp_eig_per, per);
          (K.sp_eig_first, 0);
          (K.sp_eig_count, n);
        ];
      Plan.launch p k ~groups:(n, 1, 1)
        ~shared:(2 * K.sp_half * 4)
        ~cost:
          {
            Plan.bytes = 16 * nn;
            lone = 0;
            lones = 0;
            ops = n * K.sp_half * 1000;
            chain = 1000;
          }
        w
        [|
          { Plan.word = K.sp_eig_v; slot = Plan.slot p 0; write = true };
          { Plan.word = K.sp_eig_ws; slot = Plan.slot p 1; write = false };
        |];
      equal ~msg:"the finish's answer" answer A.Done
        (Nx_metal.call b.device ~written:[| A.Any v |] ~read:[| A.Any wsp |]
           (Plan.finish p));
      let got = bits (A.Any v) in
      equal ~msg:"column 0's real parts" (array float_exact)
        (Array.make n Float.nan)
        (Array.init n (fun i -> got.(2 * i * n)));
      equal ~msg:"the second matrix's v" (array float_exact)
        (Array.make (2 * nn) (-1.))
        (Array.sub got (2 * nn) (2 * nn)))

(* eig at complex64 with v given as a itself gives the bits of the call whose v
   is its own, as the interface states, for a batch of two matrices at an order
   the double-shift QR iterates and one past 75, where the multishift QR
   does. *)
let test_eig_shared_v () =
  let b = metal () in
  let module Kn = (val b.kernels) in
  let r = Random.State.make [| 31 |] in
  let el _ =
    let u () = Random.State.float r 2. -. 1. in
    { Complex.re = u (); im = u () }
  in
  let nb = 2 in
  List.iter
    (fun n ->
      let a =
        A.of_array D.Complex64
          (Iarray.of_array [| nb; n; n |])
          (Array.init (nb * n * n) el)
      in
      b.around (fun () ->
          let msg s = Printf.sprintf "order %d: %s" n s in
          let want = results b (Eig true) (A.Any a) in
          let x = Support.on b a in
          let w = A.create b.device D.Complex64 (Iarray.of_array [| nb; n |]) in
          equal ~msg:(msg "eig's answer") answer A.Done (Kn.eig ~w ~v:x x);
          equal ~msg:(msg "w") same_bits want.(0) (bits (A.Any w));
          equal ~msg:(msg "v") same_bits want.(1) (bits (A.Any x))))
    [ 40; 100 ]

let eig_vectors () =
  group "eig's vectors"
    [
      test "v over a's memory gives its own v's bits" test_eig_shared_v;
      cases "across the back substitution's blocks" ~id:pp_dt floats
        test_eig_wide;
      prop "no bit follows where a round of the substitution ends" ~count:1
        ~examples:slices_examples slices_case law_eig_slices;
      test "a column of NaN stays in its matrix" test_eig_finish_nan;
      test "plans pack the substitution's launches" test_eig_vector_plans;
      test "plans take the workspace the interface states"
        test_eig_planned_workspace;
      test "declines past the orders the interface states" test_eig_whole_plans;
    ]

let rest () =
  group "memory and plans"
    [
      test "calls in a loop hold one call's workspace" test_memory;
      test "eigh's plans take the workspace the interface states"
        test_eigh_planned_workspace;
      test "svd's plans take the workspace the interface states"
        test_svd_planned_workspace;
      prop ~count:30 "eig's values plan below the stated orders" eig_orders
        law_eig_plans;
    ]

let () =
  exit
    (Windtrap.run "nx.metal spectral routines"
       [
         bounds_laws ();
         splitting ();
         layouts ();
         limits_and_reads ();
         eig_schur ();
         tall ();
         eig_vectors ();
         rest ();
       ])
