(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Cold compiles, and first calls over a warm disk cache.

   Each sample runs this executable again as [--cold case] over an empty disk
   cache, so a sample is a fresh process's whole first call of a compiled
   function: tracing, lowering, tolk's passes and the kernel compiler, and the
   process's start, on a GPU that another process holds open. A warm process
   cannot hold this cost: tolk's disk cache serves a program after its first
   compile. A case takes three samples. The cases are those whose compile time
   rune's lowering, tolk's vectors, a library's stores of its intermediates or
   the number of devices a program spans decide. The [cuda/] cases run on CUDA's
   first GPU, whose driver also loads each binary, the [amd/] cases on AMD's
   first GPU, through Linux's amdgpu driver, and the [metal/] cases on the Mac's
   GPU, whose pipelines Metal builds: each is left out without its GPU.

   A [warm/] case's sample is a later process's first call: the case's setup
   compiles it into a disk cache, which each sample's process reads the compiled
   function back from, whole. tolk's own [warm] rows read schedules and programs
   back one by one.

   [--hold GPU] opens a vendor's first GPU, says so on its output and keeps it
   open until its input ends.

   [--cold ID] runs one case's first call and prints its milliseconds over the
   disk cache [CACHEDB], then the CPU milliseconds of the processes it ran: a
   host case runs none where tolk writes its code, and Clang elsewhere, so under
   [PARALLEL=1], where they follow one another, their ratio is Clang's share of
   the call. A cold sample runs it at an empty path and [PARALLEL=1], or the
   default [PARALLEL] for a case whose kernels compile at once, and a warm one
   over its setup's cache. *)

let f64 = Nx.float64

(* [n] host float64 values in [[lo, hi)]. *)
let input ?(n = 1024) lo hi =
  Nx.place Nx.Host.on
    (Nx.add_s (Nx.mul_s (Nx.Rng.uniform f64 [| n |]) (hi -. lo)) lo)

let compile f x = ignore (Sys.opaque_identity (Rune.jit' f x))

(* [n] host complex128 values whose parts lie in [[lo, hi)]. *)
let complex_input ?(n = 1024) lo hi =
  Nx.complex Nx.complex128 ~re:(input ~n lo hi) ~im:(input ~n lo hi)

(* A synthetic program of [ops] operations shaped as a special function:
   regions selected by [where] over a parameter and a variable that broadcast
   against each other, each region a chain whose intermediates fan out into
   two uses. A region is [region_ops] operations: its selection, its clamp,
   [region_steps] steps of four operations and the select. A compile time that
   grows faster than the program shows from about 4k operations (rune's
   workload). *)
let region_ops = 64
let region_steps = 14

let shaped ops a x =
  let result = ref (Nx.zeros_like x) in
  for r = 0 to (ops / region_ops) - 1 do
    let lo = Float.of_int r /. 8. in
    let inside =
      Nx.logical_and (Nx.greater_equal_s x lo) (Nx.less_s x (lo +. 0.125))
    in
    let xr = Nx.where inside x (Nx.full_like x (lo +. 0.0625)) in
    let t = ref xr and s = ref (Nx.broadcast_to (Nx.shape x) a) in
    for k = 1 to region_steps do
      t := Nx.add (Nx.mul !t xr) !s;
      s := Nx.sub_s (Nx.mul !s !t) (Float.of_int k)
    done;
    result := Nx.where inside !t !result
  done;
  !result

(* A dense solve of 32 float64 equations: an LU factorization with partial
   pivoting and two triangular solves, each a loop of one step per row. *)
let solve () =
  let m = 32 in
  let a =
    Nx.place Nx.Host.on
      (Nx.add
         (Nx.Rng.uniform f64 [| m; m |])
         (Nx.mul_s (Nx.eye f64 m) (Float.of_int m)))
  in
  let b = input ~n:m 0. 1. in
  compile (fun a -> Nx.solve a b) a

(* The eigendecomposition of 64 symmetric float32 matrices of 8 x 8: 56 rounds
   of Jacobi rotations, held in a loop. *)
let eigh () =
  let a = Nx.Rng.uniform Nx.float32 [| 64; 8; 8 |] in
  let a = Nx.place Nx.Host.on (Nx.add a (Nx.matrix_transpose a)) in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(tensor @-> returns (pair tensor tensor))
          (fun a -> Nx.eigh Nx.float32 a)
          a))

(* The eigendecomposition of one symmetric float64 matrix of 32 x 32: its
   largest magnitude folds 32 lanes into a chain of maxima in a loop of 32
   trips, which LLVM 22's and 23's loop idiom recognition did not finish. *)
let eigh_32 () =
  let a = Nx.Rng.uniform f64 [| 32; 32 |] in
  let a = Nx.place Nx.Host.on (Nx.add a (Nx.matrix_transpose a)) in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(tensor @-> returns (pair tensor tensor))
          (fun a -> Nx.eigh f64 a)
          a))

(* A tridiagonal solve of 100 float64 equations by Thomas's elimination as
   three associative scans: of 2 x 2 matrices as four arrays, for the pivots,
   then of affine maps as pairs, for the eliminated and the substituted
   values. A level is read at two or three positions: inlined whole, the
   levels made one kernel that grew some 3 times per level, and tolk stores
   one once its copies are many. *)
let tridiagonal () =
  let n = 100 in
  let matrix (a00, a01, a10, a11) (b00, b01, b10, b11) =
    let open Nx in
    let p00 = add (mul b00 a00) (mul b01 a10)
    and p01 = add (mul b00 a01) (mul b01 a11)
    and p10 = add (mul b10 a00) (mul b11 a10)
    and p11 = add (mul b10 a01) (mul b11 a11) in
    let s =
      maximum (maximum (abs p00) (abs p01)) (maximum (abs p10) (abs p11))
    in
    let s = where (equal s (zeros_like s)) (ones_like s) s in
    (div p00 s, div p01 s, div p10 s, div p11 s)
  in
  let affine (a1, b1) (a2, b2) = Nx.(mul a1 a2, add (mul a2 b1) b2) in
  let pair = Nx.Ptree.(pair tensor tensor) in
  let quad = Nx.Ptree.(quad tensor tensor tensor tensor) in
  let shift_down v =
    let first = Nx.slice [ Nx.R (0, 1) ] v in
    let rest = Nx.slice [ Nx.R (0, n - 1) ] v in
    Nx.concatenate ~axis:0 [ Nx.zeros_like first; rest ]
  in
  let sub = input ~n (-1.) 0. and sup = input ~n (-1.) 0. in
  let r = input ~n 0. 1. in
  let solve diag =
    let _, p01, _, p11 =
      Nx.associative_scan quad matrix
        (Nx.zeros_like diag, sup, Nx.neg sub, diag)
    in
    let ratio = Nx.div p01 p11 in
    let den = Nx.sub diag (Nx.mul sub (shift_down ratio)) in
    let _, d =
      Nx.associative_scan pair affine (Nx.neg (Nx.div sub den), Nx.div r den)
    in
    let flip v = Nx.flip ~axes:[ 0 ] v in
    let _, x = Nx.associative_scan pair affine (flip (Nx.neg ratio), flip d) in
    flip x
  in
  compile solve (input ~n 3. 4.)

(* A sampler's start and first steps on a model of 8 groups (eight schools): a
   location, a log scale and 8 effects, under normal and half-Cauchy priors.
   Each of 8 chains starts at the first of 100 uniform candidates whose log
   density is finite, which a check requires of one, with the last candidate's
   terms as its data, then takes 10 gradient steps, each checking each term
   finite. The checks' first failures are read by their data and the failed
   flag, and carried by the loop with their data, as a sampler's first call
   compiles them. *)
let schools () =
  let y = Nx.create f64 [| 8 |] [| 28.; 8.; -3.; 7.; -1.; 1.; 18.; 12. |] in
  let sigma =
    Nx.create f64 [| 8 |] [| 15.; 10.; 16.; 11.; 9.; 11.; 10.; 18. |]
  in
  let normal x m s =
    Nx.add_s (Nx.mul_s (Nx.square (Nx.div_s (Nx.sub_s x m) s)) (-0.5))
      (-.Float.log s)
  in
  (* Of rows [mu; log tau; eta_1 .. eta_8], one density each. *)
  let log_density q =
    let mu = Nx.slice [ Nx.A; Nx.R (0, 1) ] q in
    let log_tau = Nx.slice [ Nx.A; Nx.R (1, 2) ] q in
    let eta = Nx.slice [ Nx.A; Nx.R (2, 10) ] q in
    let tau = Nx.exp log_tau in
    let theta = Nx.add mu (Nx.mul tau eta) in
    let z = Nx.div (Nx.sub y theta) sigma in
    let cauchy = Nx.neg (Nx.log (Nx.add_s (Nx.square (Nx.div_s tau 5.)) 1.)) in
    let terms =
      [
        normal mu 0. 5.;
        Nx.add cauchy log_tau;
        normal eta 0. 1.;
        Nx.sub (Nx.mul_s (Nx.square z) (-0.5)) (Nx.log sigma);
      ]
    in
    List.map (Nx.sum ~axes:[ 1 ]) terms
  in
  let sum ts = List.fold_left Nx.add (List.hd ts) (List.tl ts) in
  let start k =
    let u = Nx.Rng.uniform_at Nx.Host.on ~key:k f64 [| 100; 10 |] in
    let cands = Nx.mul_s (Nx.sub_s u 0.5) 4. in
    let finite = Nx.isfinite (sum (log_density cands)) in
    let last = List.map (Nx.slice [ Nx.I 99 ]) (log_density cands) in
    Nx.check
      Nx.Ptree.(list tensor)
      (Nx.any finite) last
      (fun _ _ -> Failure "no finite start");
    Nx.take ~axis:0 (Nx.argmax (Nx.cast Nx.int32 finite)) cands
  in
  let step q _ =
    let terms = log_density q in
    let lp = sum terms in
    List.iter
      (fun t ->
        Nx.check
          Nx.Ptree.(pair tensor tensor)
          (Nx.isfinite t) (t, lp)
          (fun _ _ -> Failure "a step left the support"))
      terms;
    let g = Rune.grad' (fun q -> Nx.sum (sum (log_density q))) q in
    (Nx.add q (Nx.mul_s g 0.01), lp)
  in
  let sample k =
    let k = Nx.Rng.of_tensor k in
    let q =
      Rune.vmap
        Nx.Ptree.(Nx.Rng.ptree @-> returns tensor)
        start
        (Nx.Rng.split_batch ~n:8 k)
    in
    let q, lps = Rune.scan' step ~init:q (Nx.zeros f64 [| 10; 1 |]) in
    Nx.add (Nx.sum q) (Nx.sum lps)
  in
  compile sample (Nx.Rng.to_tensor (Nx.Rng.key 0))

(* A scan of 20 steps whose step checks each of its 48 values finite, with the
   value and the step's sum as data: a loop that carries each check's first
   failure and data, as a sampler's step carries its sites' checks. *)
let checked_scan () =
  let n = 48 in
  let step x _ =
    let y = Nx.add (Nx.mul_s x 0.5) (Nx.recip (Nx.add_s (Nx.square x) 1.)) in
    let total = Nx.sum y in
    for i = 0 to n - 1 do
      let v = Nx.slice [ Nx.I i ] y in
      Nx.check
        Nx.Ptree.(pair tensor tensor)
        (Nx.isfinite v) (v, total)
        (fun _ _ -> Failure "a value left the reals")
    done;
    (y, total)
  in
  let run x =
    let y, totals = Rune.scan' step ~init:x (Nx.zeros f64 [| 20; 1 |]) in
    Nx.add (Nx.sum y) (Nx.sum totals)
  in
  compile run (input ~n 0. 1.)

(* 256 pieces of [e^x] over 16 values each, put end to end: a launch of 256
   kernels, no two the same since each adds a number of its own. *)
let pieces () =
  let piece x i =
    Nx.exp
      (Nx.add_s (Nx.slice [ Nx.R (16 * i, 16 * (i + 1)) ] x) (Float.of_int i))
  in
  compile
    (fun x -> Nx.concatenate ~axis:0 (List.init 256 (piece x)))
    (input ~n:4096 0. 1.)

(* [shaped 4096] of a 2-element state padded to 3: the pad masks the state's
   axis, which the host upcasts whole, so each operation is of 3 lanes, a
   vector of the state's loads and the pad. *)
let shaped_padded () =
  compile
    (fun x -> shaped 4096 (Nx.scalar f64 0.5) (Nx.pad [| (0, 1) |] 0.5 x))
    (input ~n:2 0. 1.)

(* For each of 5 points and 5 widths, the sum over 16 nodes of one of two series
   of 25 terms, picked by the sign of its argument, as an average over a cell
   takes one of two expansions. The selection reads data, so it folds in no
   lane: written out whole, the 5 by 5 outputs and the 16 nodes are 400 copies
   of both series. *)
let selected_sums () =
  let nodes = Nx.reshape [| 16; 1; 1 |] (input ~n:16 (-1.) 1.) in
  let widths = Nx.reshape [| 5; 1 |] (input ~n:5 0.1 1.) in
  let series c x =
    let term s k = Nx.add_s (Nx.mul s x) (c /. Float.of_int k) in
    List.fold_left term x (List.init 25 succ)
  in
  let sums points =
    let x = Nx.add points (Nx.mul widths nodes) in
    Nx.sum ~axes:[ 0 ]
      (Nx.where (Nx.less_s x 0.) (series 1. x) (series (-2.) x))
  in
  compile sums (input ~n:5 (-1.) 1.)

(* A map over 3 lanes of a loop on 4 by 3 float8 values, whose step selects
   between two polynomials of the values, one of them flipped: lane [i] steps
   [trips.(i)] times, so the lanes stop apart and each step keeps a stopped
   lane's values by a selection on its flag. The host upcasts the 3 by 4 by 3
   values whole, 36 lanes, and rune computes each float8 operation in float32
   between a decode and an encode. A lane's flag, broadcast across its 12
   values, left every operation after its selection lane by lane: 0.7 MB of C,
   and a first call of 3.2-7.2 s against 0.5-1.0 s. *)
let held_lanes_fp8 () =
  let x =
    Nx.place Nx.Host.on
      (Nx.cast Nx.float8_e4m3fn
         (Nx.add_s
            (Nx.mul_s (Nx.Rng.uniform Nx.float32 [| 3; 4; 3 |]) 3.)
            (-1.5)))
  in
  let trips =
    Nx.place Nx.Host.on (Nx.create Nx.int32 [| 3 |] [| 0l; 2l; 1l |])
  in
  let carry = Nx.Ptree.(pair tensor tensor) in
  let one = Nx.scalar Nx.int32 1l in
  let step (x, k) =
    let open Nx in
    let a = flip ~axes:[ 1 ] (sub (square (sub_s x 3.)) (square (mul x x))) in
    let b = mul (maximum (mul x x) (abs x)) (sub (maximum x (neg x)) x) in
    (where (less a b) (mul a b) (sub a b), add k one)
  in
  let iterated (x, t) =
    fst
      (Rune.iterate carry ~max:2
         ~until:(fun (_, k) -> Nx.greater_equal k t)
         step
         (x, Nx.scalar Nx.int32 0l))
  in
  let signature = Nx.Ptree.(carry @-> returns tensor) in
  ignore
    (Sys.opaque_identity
       (Rune.jit signature (Rune.vmap signature iterated) (x, trips)))

(* A chain of 4 float32 incomplete betas of 4 values, each link's point the
   last link's value, under shapes read from memory. The host upcasts the 4
   values whole, so each operation is a vector of 4 lanes over loads of the
   whole buffers. Its selections share their conditions on the shapes with
   every link. *)
let betainc_chain () =
  let f32 n lo hi =
    Nx.place Nx.Host.on
      (Nx.add_s (Nx.mul_s (Nx.Rng.uniform Nx.float32 [| n |]) (hi -. lo)) lo)
  in
  let a = f32 4 0.5 3.5 and b = f32 4 0.5 3.5 in
  let chain x =
    let y = ref x in
    for _ = 1 to 4 do
      y := Nx.betainc a b !y
    done;
    !y
  in
  compile chain (f32 4 0. 1.)

(* The gradient of a sum of 1021 float32 beta quantiles in their shapes and
   probabilities, as rune's special-function suite compiles it: one scalar loop
   kernel of 0.9 MB of C, past the length from which Clang compiles without its
   loop vectorizer, whose time grows faster than the loop. *)
let betaincinv_grad_f32 () =
  let f32 n lo hi =
    Nx.place Nx.Host.on
      (Nx.add_s (Nx.mul_s (Nx.Rng.uniform Nx.float32 [| n |]) (hi -. lo)) lo)
  in
  let n = 1021 in
  let a = f32 n 0.5 3.5 and b = f32 n 0.5 3.5 and p = f32 n 0.01 0.99 in
  let s = Nx.Ptree.(pair (pair tensor tensor) tensor) in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(s @-> returns s)
          (Rune.grad s (fun ((a, b), p) -> Nx.sum (Nx.betaincinv a b p)))
          ((a, b), p)))

(* The gradient of the float64 beta quantile of 4 values in its shapes and
   its probability: the guess and the Halley steps, which no derivative
   passes, each an incomplete beta whose regions every value computes, and
   the last step with its derivative. *)
let betaincinv_grad () =
  let s = Nx.Ptree.(pair (pair tensor tensor) tensor) in
  let grad = Rune.grad s (fun ((a, b), p) -> Nx.sum (Nx.betaincinv a b p)) in
  let a = input ~n:4 0.5 30. and b = input ~n:4 0.5 30. in
  ignore
    (Sys.opaque_identity
       (Rune.jit Nx.Ptree.(s @-> returns s) grad ((a, b), input ~n:4 0.01 0.99)))

(* A normal draw of 1024 values of [dt] from a key argument: a Box-Muller
   transform, whose cosine and sine read an angle its bits bound below 2 pi. *)
let normal dt () =
  let draw k = Nx.Rng.normal ~key:(Nx.Rng.of_tensor k) dt [| 1024 |] in
  compile draw (Nx.Rng.to_tensor (Nx.Rng.key 0))

(* 1024 float64 values offset by the beta quantile of fixed parameters: a Newton
   solve whose steps each evaluate an incomplete beta's series, all of
   constants. *)
let betaincinv_constant () =
  let c = Nx.scalar_like in
  compile
    (fun x -> Nx.sub x (Nx.betaincinv (c x 2.) (c x 3.) (c x 0.25)))
    (input 0. 1.)

(* 1024 float32 binomial counts of 100 trials from a key argument: inversion
   below a mean of 10 and transformed rejection above, both in one program. *)
let binomial () =
  let draw (k, p) =
    Nx.Rng.binomial ~key:(Nx.Rng.of_tensor k)
      (Nx.full_like (Nx.cast Nx.int32 p) 100l)
      p
  in
  let p = Nx.cast Nx.float32 (input 0. 1.) in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(pair tensor tensor @-> returns tensor)
          draw
          (Nx.Rng.to_tensor (Nx.Rng.key 0), p)))

(* A double-word sum of 10^6 float64 numbers, both words returned: a tree of
   20 levels of double-word additions, which nx.wide cuts into programs of a
   few levels each. *)
let wide_sum () =
  let sum x =
    let s = Nx_wide.sum (Nx_wide.v x) in
    (Nx_wide.hi s, Nx_wide.lo s)
  in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(tensor @-> returns (pair tensor tensor))
          sum
          (input ~n:1_000_000 0. 1.)))

(* A data-parallel step of a two-layer perceptron, its batch of 64 cut across
   16 software devices of one set and its weights whole on each: the loss's
   gradient sums across the devices before the update. Each device computes
   its own kernels, which compile once, for the first device: the first
   call's cost past one device's is each device's share of the trace. *)
let data_parallel () =
  let devices =
    List.init 16 (fun i ->
        Result.get_ok (Rig.software (Printf.sprintf "bench-dp-%d" i)))
  in
  let module S = (val Nx.devices devices) in
  let make shape seed =
    let n = Array.fold_left ( * ) 1 shape in
    Nx.create Nx.float32 shape
      (Array.init n (fun j -> sin (Float.of_int ((seed * 7919) + j)) *. 0.3))
  in
  let step (x, (w1, w2)) =
    let loss (w1, w2) =
      let y = Nx.matmul (Nx.tanh (Nx.matmul x w1)) w2 in
      Nx.mean (Nx.mul y y)
    in
    let g1, g2 = Rune.grad Nx.Ptree.(pair tensor tensor) loss (w1, w2) in
    (Nx.sub w1 (Nx.mul_s g1 0.1), Nx.sub w2 (Nx.mul_s g2 0.1))
  in
  let x = Nx.place (S.split ~axis:0) (make [| 64; 64 |] 3) in
  let w1 = Nx.place S.on (make [| 64; 128 |] 1) in
  let w = (w1, Nx.place S.on (make [| 128; 16 |] 2)) in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(
            pair tensor (pair tensor tensor) @-> returns (pair tensor tensor))
          step (x, w)))

(* A fold, a running maximum's positions, a gather and an [Add] scatter over
   an axis of 64 rows cut across 16 software devices of one set. Each computes
   by partials, each device over its tile, whose start each device's call
   binds, as it binds the start where a device stores its part of a closing:
   each device's kernels are the first device's programs. *)
let partials () =
  let devices =
    List.init 16 (fun i ->
        let name = Printf.sprintf "bench-partials-%d" i in
        Result.get_ok (Rig.software name))
  in
  let module S = (val Nx.devices devices) in
  let cut = Nx.Placement.split ~axis:0 S.v and on = Nx.Placement.on S.v in
  let rows = 64 and width = 16 in
  let positions bound shape =
    let n = Array.fold_left ( * ) 1 shape in
    Nx.create Nx.int64 shape
      (Array.init n (fun j -> Int64.of_int (j * 5 mod bound)))
  in
  let x =
    Nx.place cut
      (Nx.create Nx.float32 [| rows; width |]
         (Array.init (rows * width) (fun j -> sin (Float.of_int j))))
  in
  let along = Nx.place on (positions rows [| 3; width |]) in
  let at = Nx.place cut (positions rows [| rows; width |]) in
  let into = Nx.place on (Nx.zeros Nx.float32 [| rows; width |]) in
  let f x =
    let first = Nx.cast Nx.float32 (Nx.argmax ~axis:0 x) in
    let peaks = snd (Rune.jvp' (Nx.cummax ~axis:0) x x) in
    let taken = Nx.take_along_axis ~axis:0 along peaks in
    let added = Nx.scatter ~combine:Add ~axis:0 at x into in
    Nx.add
      (Nx.add first (Nx.sum ~axes:[ 0 ] added))
      (Nx.sum ~axes:[ 0 ] taken)
  in
  compile f x

(* Dirichlet draws of a float16 [256; 8] cut along its rows across two software
   devices, which read their pieces of the host value where they lie, 8 bytes
   apart: each of the devices' kernels, a gamma sampler among them, is one
   program for both. *)
let dirichlet_cut () =
  let devices =
    List.init 2 (fun i ->
        Result.get_ok (Rig.software (Printf.sprintf "bench-cut-%d" i)))
  in
  let module S = (val Nx.devices devices) in
  let a = Nx.add_s (Nx.Rng.uniform Nx.float32 [| 256; 8 |]) 0.5 in
  let a = Nx.place (S.split ~axis:1) (Nx.cast Nx.float16 a) in
  let draw k a = Nx.Rng.dirichlet ~key:k a in
  ignore
    (Sys.opaque_identity
       (Rune.jit
          Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
          draw
          (Nx.Rng.place S.on (Nx.Rng.key 0))
          a))

(* A product of 2880 float32 values by a bfloat16 matrix of 2880 by 512,
   widened to float32, as gpt-oss-20b projects its keys and values at a decode
   step: one kernel whose conversion's lanes, from loads gathered across the
   matrix's rows, set Clang's work. *)
let vecmat_bf16 () =
  let w = Nx.cast Nx.bfloat16 (Nx.Rng.uniform Nx.float32 [| 2880; 512 |]) in
  let w = Nx.place Nx.Host.on w in
  let x = Nx.place Nx.Host.on (Nx.Rng.uniform Nx.float32 [| 1; 2880 |]) in
  compile (fun x -> Nx.matmul x (Nx.cast Nx.float32 w)) x

(* The gradient in [w] of 256 rows of 16 float32 values by the 16 by 16
   matrix of [w] each row's id names, of 8: a contraction of each group's
   rows, read at positions its ids hold, whose host kernel's lanes, put
   together from many loaded rows, set Clang's work. *)
let segments_grad () =
  let rows = 256 and k = 16 and groups = 8 in
  let ids =
    Nx.place Nx.Host.on
      (Nx.create Nx.int64 [| rows |]
         (Array.init rows (fun r -> Int64.of_int (r mod groups))))
  in
  let x = Nx.place Nx.Host.on (Nx.Rng.uniform Nx.float32 [| rows; k |]) in
  let y = Nx.place Nx.Host.on (Nx.Rng.uniform Nx.float32 [| rows; k |]) in
  let w = Nx.place Nx.Host.on (Nx.Rng.uniform Nx.float32 [| groups; k; k |]) in
  compile
    (Rune.grad' (fun w -> Nx.sum (Nx.mul (Nx.matmul_segments ids x w) y)))
    w

(* Eight nested float64 sines of 1024 values on CUDA's first GPU: one kernel of
   some thousand lines, whose binary the GPU's driver loads. *)
let cuda_sines () =
  match Rig_gpus.open_ "CUDA" with
  | Error e -> failwith e
  | Ok gpu ->
      let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
      let x = Nx.place D.on (Nx.linspace f64 (-10.) 10. 1024) in
      compile
        (fun x -> List.fold_left (fun x _ -> Nx.sin x) x (List.init 8 Fun.id))
        x

(* 1024 float32 binomial counts on CUDA's first GPU: one kernel of some 20000
   operations, which NVRTC compiles, whose lanes would spill out of a thread's
   registers. *)
let cuda_binomial () =
  match Rig_gpus.open_ "CUDA" with
  | Error e -> failwith e
  | Ok gpu ->
      let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
      let draw (k, p) =
        Nx.Rng.binomial ~key:(Nx.Rng.of_tensor k)
          (Nx.full_like (Nx.cast Nx.int32 p) 100l)
          p
      in
      let p = Nx.place D.on (Nx.cast Nx.float32 (input 0. 1.))
      and k = Nx.place D.on (Nx.Rng.to_tensor (Nx.Rng.key 0)) in
      ignore
        (Sys.opaque_identity
           (Rune.jit
              Nx.Ptree.(pair tensor tensor @-> returns tensor)
              draw (k, p)))

(* Dirichlet draws of 4096 rows of 8 float32 concentrations on CUDA's first
   GPU: a gamma sampler of some 90 KB of source, which a kernel that reduces
   its rows would hold 8 times over. *)
let cuda_dirichlet () =
  match Rig_gpus.open_ "CUDA" with
  | Error e -> failwith e
  | Ok gpu ->
      let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
      let a = Nx.place D.on (Nx.full Nx.float32 [| 4096; 8 |] 2.) in
      ignore
        (Sys.opaque_identity
           (Rune.jit
              Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
              (fun key a -> Nx.Rng.dirichlet ~key a)
              (Nx.Rng.place D.on (Nx.Rng.key 3))
              a))

(* A gradient step of a two-layer perceptron of 64 rows of 256 float32
   values, normalized between its layers, under a softmax cross-entropy, on
   AMD's first GPU: its forward and backward passes are some 15 kernels, each
   compiled by comgr, which sets the first call's cost. *)
let amd_step () =
  match Rig_gpus.open_ "AMD" with
  | Error e -> failwith e
  | Ok gpu ->
      let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
      let host shape = Nx.sub_s (Nx.Rng.uniform Nx.float32 shape) 0.5 in
      let f32 shape = Nx.place D.on (host shape) in
      let x = f32 [| 64; 256 |] in
      let target = Nx.place D.on (Nx.abs (host [| 64; 16 |])) in
      let loss (w1, w2) =
        let h = Nx.matmul x w1 in
        let mu = Nx.mean ~axes:[ 1 ] ~keepdims:true h in
        let d = Nx.sub h mu in
        let var = Nx.mean ~axes:[ 1 ] ~keepdims:true (Nx.square d) in
        let a = Nx.tanh (Nx.mul d (Nx.rsqrt (Nx.add_s var 1e-5))) in
        let logp = Nx.log_softmax ~axes:[ 1 ] (Nx.matmul a w2) in
        Nx.neg (Nx.mean (Nx.sum ~axes:[ 1 ] (Nx.mul target logp)))
      in
      let step (w1, w2) =
        let g1, g2 = Rune.grad Nx.Ptree.(pair tensor tensor) loss (w1, w2) in
        (Nx.sub w1 (Nx.mul_s g1 0.1), Nx.sub w2 (Nx.mul_s g2 0.1))
      in
      let w = Nx.Ptree.(pair tensor tensor) in
      ignore
        (Sys.opaque_identity
           (Rune.jit
              Nx.Ptree.(w @-> returns w)
              step
              (f32 [| 256; 128 |], f32 [| 128; 16 |])))

(* 32 sums of sines on the Mac's GPU, each of rows of 64 float32 values, of 1 to
   32 rows, scaled by the row group's index. Metal builds their pipelines in its
   own processes, several at once, and keeps them in its own cache, on the
   machine's disk. *)
let metal_sums () =
  match Rig_gpus.open_ "METAL" with
  | Error e -> failwith e
  | Ok gpu ->
      let module D = (val Nx.devices [ gpu ] : Nx.Devices) in
      let k = 32 in
      let xs =
        List.init k (fun i ->
            Nx.place D.on (Nx.Rng.uniform Nx.float32 [| i + 1; 64 |]))
      in
      let sums xs =
        List.mapi
          (fun i x -> Nx.sum ~axes:[ 1 ] (Nx.sin (Nx.mul_s x (Float.of_int i))))
          xs
      in
      ignore
        (Sys.opaque_identity
           (Rune.jit Nx.Ptree.(list tensor @-> returns (list tensor)) sums xs))

(* The gradient in its input of 16 layers whose weights it captures, drawn by
   each process from its id: a later process's call reads back the schedules a
   function over other weights kept, each weight bound as a buffer it holds. A
   layer centres its rows, then takes the softmax of their product. *)
let captured_layers () =
  let draw shape = Nx.place Nx.Host.on (Nx.Rng.normal Nx.float32 shape) in
  let layers =
    Nx.Rng.with_key (Nx.Rng.key (Unix.getpid ())) @@ fun () ->
    List.init 16 (fun _ -> (draw [| 128; 128 |], draw [| 128 |]))
  in
  let forward x =
    List.fold_left
      (fun h (w, b) ->
        let centred = Nx.sub h (Nx.mean ~axes:[ 1 ] ~keepdims:true h) in
        Nx.softmax ~axes:[ 1 ] (Nx.add (Nx.matmul centred w) b))
      x layers
  in
  compile (Rune.grad' (fun x -> Nx.sum (forward x))) (draw [| 16; 128 |])

let pendulum () =
  let steps x =
    let theta = ref x and v = ref (Nx.zeros_like x) in
    for _ = 1 to 200 do
      v := Nx.sub !v (Nx.mul_s (Nx.sin !theta) 0.01);
      theta := Nx.add !theta (Nx.mul_s !v 0.01)
    done;
    !theta
  in
  compile steps (input ~n:64 0.1 0.9)

let cases =
  [
    ("linalg/solve-32", `Cold, solve);
    ("linalg/eigh-f64-32x32", `Cold, eigh_32);
    (* A float64 sine of an unbounded angle, reduced by the bits of 1/(2pi) at
       its exponent: its lowering's size. *)
    ("trig/sin", `Cold, fun () -> compile Nx.sin (input (-10.) 10.));
    (* Eight nested sines: one elementwise kernel whose host lanes, a vector of
       64 bytes, set Clang's work. *)
    ( "trig/sin-nested-8",
      `Cold,
      fun () ->
        compile
          (fun x -> List.fold_left (fun x _ -> Nx.sin x) x (List.init 8 Fun.id))
          (input (-10.) 10.) );
    (* A complex128 power, z^z: nx's complex logarithm and exponential with
       their special values as selections, the phase's large reduction among
       them. *)
    ( "complex/pow-c128",
      `Cold,
      fun () -> compile (fun z -> Nx.pow z z) (complex_input (-4.) 4.) );
    ("scan/tridiagonal-100", `Cold, tridiagonal);
    ("model/schools-start", `Both, schools);
    ("capture/grad-16-layers", `Warm, captured_layers);
    ("scan/checks-48", `Warm, checked_scan);
    ("linalg/eigh-8x8", `Warm, eigh);
    (* The scan at the default [PARALLEL]: its host kernels lowered, rendered
       and compiled together. *)
    ("parallel/checks-48", `Parallel, checked_scan);
    ("parallel/pieces-256", `Parallel, pieces);
    ("rng/normal-f64", `Cold, normal f64);
    ("rng/normal-f32", `Cold, normal Nx.float32);
    ("rng/binomial-f32", `Cold, binomial);
    ( "shaped-4k",
      `Cold,
      fun () -> compile (shaped 4096 (Nx.scalar f64 0.5)) (input 0. 1.) );
    ("shaped-4k-3-lanes", `Cold, shaped_padded);
    ("lanes/held-fp8-36", `Cold, held_lanes_fp8);
    ("lanes/selected-sums-5x5", `Cold, selected_sums);
    ("special/betainc-chain-f32", `Cold, betainc_chain);
    ("special/betaincinv-grad-f32", `Cold, betaincinv_grad_f32);
    ("special/betaincinv-grad-f64", `Cold, betaincinv_grad);
    ("special/betaincinv-constant", `Cold, betaincinv_constant);
    ("wide/sum-1e6", `Cold, wide_sum);
    (* A pendulum of 200 fixed steps written as an OCaml loop: one elementwise
       kernel of 3.6 MB of C, which the host writes as several functions, since
       Clang's time on one function grows faster than the function. *)
    ("long/pendulum-200", `Cold, pendulum);
    ("products/vecmat-bf16", `Cold, vecmat_bf16);
    ("products/segments-grad", `Cold, segments_grad);
    ("devices/dp-step-16", `Cold, data_parallel);
    ("devices/partials-16", `Cold, partials);
    ("devices/dirichlet-f16-2", `Cold, dirichlet_cut);
    ("cuda/sin-nested-8", `Both, cuda_sines);
    ("cuda/binomial-f32", `Cold, cuda_binomial);
    ("cuda/dirichlet-f32-4Kx8", `Cold, cuda_dirichlet);
    ("amd/mlp-step", `Cold, amd_step);
    (* The same kernels in every process, whose pipelines Metal's cache holds
       after the first: timed warm only. *)
    ("metal/sums-32-cached", `Warm, metal_sums);
  ]

let vendors = [ "cuda"; "amd"; "metal" ]

(* Whether the first GPU of [gpu], one of [vendors], opens, asked of a forked
   child: the fresh processes that time a case open it as that child did. *)
let opens gpu = Result.is_ok (Rig_gpus.opens gpu)

(* The vendor of the GPU that the case [id] runs on, if it runs on one. *)
let gpu_of id =
  match String.split_first ~sep:"/" id with
  | Some (gpu, _) when List.mem gpu vendors -> Some gpu
  | _ -> None

let rec remove path =
  if Sys.is_directory path then (
    Array.iter (fun f -> remove (Filename.concat path f)) (Sys.readdir path);
    Sys.rmdir path)
  else Sys.remove path

(* A fresh process's first call of [id] over the disk cache in [dir], with the
   variables [env] set. The GPU driver's own cache of the code it translates is
   off, so that a warm call's binaries come from the disk cache alone, as they
   do where the driver's cache misses. *)
let first_call ?(env = [||]) dir id =
  let exe = Sys.executable_name in
  let env =
    Array.concat
      [
        [|
          "CACHEDB=" ^ Filename.concat dir "cache.db";
          "CUDA_CACHE_DISABLE=1";
        |];
        env;
        Unix.environment ();
      ]
  in
  let null = Unix.openfile Filename.null [ Unix.O_WRONLY ] 0 in
  Fun.protect ~finally:(fun () -> Unix.close null) @@ fun () ->
  let pid =
    Unix.create_process_env exe [| exe; "--cold"; id |] env Unix.stdin null
      Unix.stderr
  in
  match snd (Unix.waitpid [] pid) with
  | Unix.WEXITED 0 -> ()
  | _ -> failwith ("bench_compile: the first call of " ^ id ^ " failed")

let temp_dir () = Filename.temp_dir "bench-compile" ""

(* A GPU that no process holds takes longer to open, by 110 ms or more on an RTX
   5000 Ada. A user's first call pays it where nothing else has the GPU open.
   These rows leave it out: they are here to show what a change does to
   compiling, and who else uses the GPU would move them. So a process holds the
   GPU of a case while its samples are taken. Held or not, a GPU left alone for
   a minute takes its first process 100 ms longer, so each case takes its own
   hold. *)
let hold gpu =
  let exe = Sys.executable_name in
  let holder = Unix.open_process_args exe [| exe; "--hold"; gpu |] in
  match input_line (fst holder) with
  | _ -> holder
  | exception End_of_file ->
      ignore (Unix.close_process holder);
      failwith ("bench_compile: no process could hold the GPU of " ^ gpu)

let release holder = ignore (Unix.close_process holder)

(* One sample: a fresh process compiling [id] over an empty disk cache. *)
let cold ?(parallel = false) id =
  let env = if parallel then [||] else [| "PARALLEL=1" |] in
  let setup () = Option.map hold (gpu_of id) in
  Thumper.bench_with_setup id ~setup ~teardown:(Option.iter release) (fun _ ->
      let dir = temp_dir () in
      Fun.protect
        ~finally:(fun () -> remove dir)
        (fun () -> first_call ~env dir id))

(* Prime the disk cache once per trial. Thumper only tears down a setup that
   returned. *)
let warm id =
  let teardown (dir, holder) =
    remove dir;
    Option.iter release holder
  in
  let setup () =
    let holder = Option.map hold (gpu_of id) in
    let primed = (temp_dir (), holder) in
    match first_call (fst primed) id with
    | () -> primed
    | exception e ->
        teardown primed;
        raise e
  in
  Thumper.bench_with_setup ("warm/" ^ id) ~setup ~teardown (fun (dir, _) ->
      first_call dir id)

let rows cases =
  let add (id, mode, _) (first, cached) =
    match mode with
    | `Cold -> (cold id :: first, cached)
    | `Parallel -> (cold ~parallel:true id :: first, cached)
    | `Warm -> (first, warm id :: cached)
    | `Both -> (cold id :: first, warm id :: cached)
  in
  let first, cached = List.fold_right add cases ([], []) in
  first @ cached

let config =
  Thumper.Config.(
    default |> samples 3 |> warmup 0. |> deadline 300.
    |> metrics [ Thumper.Metric.wall_time ])

let () =
  match Array.to_list Sys.argv with
  | [ _; "--hold"; gpu ] -> (
      match Rig_gpus.open_ gpu with
      | Ok _ -> (
          print_endline "open";
          try ignore (read_line ()) with End_of_file -> ())
      | Error why ->
          prerr_endline ("bench_compile: " ^ why);
          exit 2)
  | [ _; "--cold"; id ] -> (
      match List.find_opt (fun (name, _, _) -> name = id) cases with
      | Some (_, _, f) ->
          let t0 = Unix.gettimeofday () in
          Nx.Rng.with_key (Nx.Rng.key 42) f;
          let wall = Unix.gettimeofday () -. t0 in
          let children = Unix.times () in
          Printf.printf "%.3f %.3f\n" (wall *. 1000.)
            ((children.tms_cutime +. children.tms_cstime) *. 1000.)
      | None ->
          prerr_endline ("bench_compile: no case " ^ id);
          exit 2)
  | _ ->
      let gpus = List.filter opens vendors in
      let runs (id, _, _) =
        Option.for_all (fun gpu -> List.mem gpu gpus) (gpu_of id)
      in
      Thumper.run "compile" ~config
        ~budgets:[ Thumper.Budget.no_slower_than 0.05 ]
        (rows (List.filter runs cases))
      |> exit
