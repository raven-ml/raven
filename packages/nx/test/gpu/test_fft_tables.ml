(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The GPUs' Fourier tables on the host: roots against the host's sin and cos
   where the double's error leaves the rounding no doubt, roots whose values
   are known, the chirp and the kernels against sums of the host's roots, and
   Rader's logarithms against powers of the primitive root; arguments past
   the stated bounds refused. *)

open Windtrap
module T = Nx_gpu.Fft_tables

(* The [size] bytes from [at] as an integer, in the host's byte order. *)
let word (b : T.bigbytes) at size =
  let v = ref 0L in
  for k = 0 to size - 1 do
    let i = if Sys.big_endian then k else size - 1 - k in
    v := Int64.(logor (shift_left !v 8) (of_int (Bigarray.Array1.get b (at + i))))
  done;
  !v

(* Number [i] of a table. *)
let entry ~f64 (b : T.bigbytes) i =
  let size = if f64 then 8 else 4 in
  let part at =
    let v = word b at size in
    if f64 then Int64.float_of_bits v
    else Int32.float_of_bits (Int64.to_int32 v)
  in
  (part (2 * size * i), part ((2 * size * i) + size))

let f32 x = Int32.float_of_bits (Int32.bits_of_float x)

(* The float32 every double in [lo, hi] rounds to, if one. *)
let settled lo hi =
  let a = f32 (Float.pred lo) and b = f32 (Float.succ hi) in
  if Float.equal a b then Some a else None

(* cos and -sin of 2π k / l from the host, with a bound on their error: the
   angle's three roundings, 3 · 2^-53 of 2π, and 4 ulps of the result. *)
let libm l k =
  let t = 2. *. Float.pi *. (Float.of_int k /. Float.of_int l) in
  let slack v =
    (Float.ldexp 3. (-53) *. 2. *. Float.pi)
    +. (4. *. Float.epsilon *. Float.abs v)
  in
  let c = cos t and s = -.sin t in
  ((c, slack c), (s, slack s))

type rcase = { l : int; start : int; step : int; count : int }

let pp_rcase ppf c =
  Format.fprintf ppf "roots %d ~start:%d ~step:%d ~count:%d" c.l c.start c.step
    c.count

(* Lengths up to the bound, 2^51, a quarter of them past 2^50; starts at
   an octant's ends or anywhere, half of them some turns past l; none to 8
   roots. *)
let rcase =
  let open Gen in
  with_pp pp_rcase
    (let* bits = frequency [ (3, int_range 0 49); (1, constant 50) ] in
     let* l = int_range (1 lsl bits) ((1 lsl (bits + 1)) - 1) in
     let* octant = int_range 0 7 in
     let* any = int_range 0 (l - 1) in
     let* at_end = bool in
     let* turns = frequency [ (1, constant 0); (1, int_range 1 7) ] in
     let* step_turns = frequency [ (1, constant 0); (1, int_range 1 7) ] in
     let* step = int_range 0 (Int.min l 1_000_000) in
     let+ count = int_range 0 8 in
     let start = (if at_end then octant * l / 8 else any) + (turns * l) in
     { l; start; step = step + (step_turns * l); count })

let law_libm c =
  let b = T.roots ~f64:false c.l ~start:c.start ~step:c.step ~count:c.count in
  equal int (8 * c.count) (Bigarray.Array1.dim b);
  cover "an octant's end" (8 * c.start mod c.l = 0);
  cover "an order past 2^50" (c.l > 1 lsl 50);
  cover "a start past l" (c.start >= c.l);
  cover "a step past l" (c.step >= c.l);
  cover "no roots" (c.count = 0);
  let checked = ref 0 in
  let check name (v, e) got =
    match settled (v -. e) (v +. e) with
    | Some f ->
        incr checked;
        equal ~msg:name float_exact f got
    | None -> ()
  in
  for i = 0 to c.count - 1 do
    let k = (c.start + (i * c.step)) mod c.l in
    let re, im = entry ~f64:false b i in
    let lre, lim = libm c.l k in
    check (Printf.sprintf "re of w_%d^%d" c.l k) lre re;
    check (Printf.sprintf "im of w_%d^%d" c.l k) lim im
  done;
  cover ~share:0.9 "a part the host decides" (c.count = 0 || !checked > 0)

(* A float64 table's root within the host's error and its own half ulp of
   the host's. *)
let law_f64 c =
  let b = T.roots ~f64:true c.l ~start:c.start ~step:c.step ~count:c.count in
  equal int (16 * c.count) (Bigarray.Array1.dim b);
  for i = 0 to c.count - 1 do
    let k = (c.start + (i * c.step)) mod c.l in
    let re, im = entry ~f64:true b i in
    let check name (v, e) got =
      at_most ~msg:name float_exact
        ~than:(e +. Float.ldexp 1. (-53))
        (Float.abs (got -. v))
    in
    let lre, lim = libm c.l k in
    check "re" lre re;
    check "im" lim im
  done

(* Roots whose values are known, in both widths. A zero's sign is not
   stated. *)

let known =
  let h = Float.sqrt 0.5 in
  [
    ("w_8^0", 8, 0, (1., 0.));
    ("w_8^2", 8, 2, (0., -1.));
    ("w_8^4", 8, 4, (-1., 0.));
    ("w_8^6", 8, 6, (0., 1.));
    ("w_8^1", 8, 1, (h, -.h));
    ("w_8^5", 8, 5, (-.h, h));
    ("w_2^32^2^30", 1 lsl 32, 1 lsl 30, (0., -1.));
  ]

let test_known (name, l, k, (re, im)) =
  (* x +. 0. is x with a zero's sign cleared. *)
  let unsigned (x, y) = (x +. 0., y +. 0.) in
  List.iter
    (fun f64 ->
      let round = if f64 then Fun.id else f32 in
      let got = entry ~f64 (T.roots ~f64 l ~start:k ~step:1 ~count:1) 0 in
      equal ~msg:name
        (pair float_exact float_exact)
        (round re, round im) (unsigned got))
    [ false; true ]

(* The chirp and the kernels against sums in doubles *)

(* w_l^k from the host's cos and sin. *)
let host l k =
  let (c, _), (s, _) = libm l k in
  (c, s)

let cmul (a, b) (c, d) = ((a *. c) -. (b *. d), (a *. d) +. (b *. c))
let cadd (a, b) (c, d) = (a +. c, b +. d)

(* A float64 table's numbers against the test's own, within [err]. *)
let near ~err name b want =
  equal ~msg:(name ^ " length") int (16 * Array.length want)
    (Bigarray.Array1.dim b);
  Array.iteri
    (fun i (wr, wi) ->
      let re, im = entry ~f64:true b i in
      let msg = Printf.sprintf "%s %d" name i in
      at_most ~msg float_exact ~than:err (Float.abs (re -. wr));
      at_most ~msg float_exact ~than:err (Float.abs (im -. wi)))
    want

(* [(1 / m) Σ_j b_j w_m^(jk)] for every k, from the host's roots: each of
   the m terms errs by under 2^-46 with its root and its product, and their
   mean by no more than they do, with the sum's roundings under 2^-40 at
   these lengths. *)
let dft b =
  let m = Array.length b in
  Array.init m (fun k ->
      let acc = ref (0., 0.) in
      Array.iteri (fun j x -> acc := cadd !acc (cmul x (host m (j * k mod m)))) b;
      let re, im = !acc in
      (re /. Float.of_int m, im /. Float.of_int m))

let sum_err = Float.ldexp 1. (-40)

(* c_j = w_2n^(j² mod 2n), within the host's error. *)
let law_chirp n =
  let want = Array.init n (fun j -> host (2 * n) (j * j mod (2 * n))) in
  near ~err:(Float.ldexp 1. (-47)) "chirp" (T.chirp ~f64:true n) want

let smooth m =
  let rec strip m p = if m mod p = 0 then strip (m / p) p else m in
  List.fold_left strip m [ 2; 3; 5; 7 ] = 1

type bcase = { n : int; m : int }

let pp_bcase ppf c = Format.fprintf ppf "bluestein ~n:%d ~m:%d" c.n c.m

(* m from 2 n - 2, the least the .mli admits, to 4 n; the least smooth one
   half the time. *)
let bcase =
  let open Gen in
  with_pp pp_bcase
    (let* n = int_range 2 48 in
     let ms = List.filter smooth (List.init ((2 * n) + 3) (fun i -> (2 * n) - 2 + i)) in
     let* least = bool in
     let+ m = of_list ms in
     { n; m = (if least then List.hd ms else m) })

let law_bluestein c =
  cover "m = 2 n - 2" (c.m = (2 * c.n) - 2);
  let conj (re, im) = (re, -.im) in
  let b = Array.make c.m (0., 0.) in
  for j = 0 to c.n - 1 do
    let w = conj (host (2 * c.n) (j * j mod (2 * c.n))) in
    b.(j) <- w;
    if j > 0 then b.(c.m - j) <- w
  done;
  near ~err:sum_err "kernel" (T.bluestein ~f64:true ~n:c.n ~m:c.m) (dft b)

(* Rader's tables: the kernel against its sum, the logarithms against powers
   of the least primitive root. *)

let primitive_root n =
  let order g =
    let rec go x s = if x = 1 then s else go (x * g mod n) (s + 1) in
    go g 1
  in
  let rec find g = if order g = n - 1 then g else find (g + 1) in
  find 2

let test_rader n =
  let kernel, logs = T.rader ~f64:true n in
  let m = n - 1 and g = primitive_root n in
  (* g^-s = g^(m - s) *)
  let pow = Array.make m 1 in
  for s = 1 to m - 1 do
    pow.(s) <- pow.(s - 1) * g mod n
  done;
  near ~err:sum_err "kernel" kernel
    (dft (Array.init m (fun s -> host n pow.((m - s) mod m))));
  equal ~msg:"logs" int (4 * n) (Bigarray.Array1.dim logs);
  let at i = Int64.to_int (word logs (4 * i) 4) in
  equal ~msg:"entry 0" int 0 (at 0);
  Array.iteri
    (fun s p -> equal ~msg:(Printf.sprintf "log of %d^%d" g s) int s (at p))
    pow

(* Arguments past the bounds each function states. *)

let refused =
  let roots l start step count () =
    T.roots ~f64:true l ~start ~step ~count
  in
  [
    ("a count of 2^51", roots 8 0 0 (1 lsl 51));
    ("roots of order 0", roots 0 0 1 1);
    ("roots of order 2^51", roots (1 lsl 51) 0 1 1);
    ("a negative start", roots 8 (-1) 1 1);
    ("a negative step", roots 8 0 (-1) 1);
    ("a negative count", roots 8 0 1 (-1));
    ("a last root past max_int", roots 8 0 (1 lsl 61) 8);
    ("a chirp of no points", fun () -> T.chirp ~f64:true 0);
    ("a chirp of 2^50 points", fun () -> T.chirp ~f64:true (1 lsl 50));
    ("Bluestein for 1 point", fun () -> T.bluestein ~f64:true ~n:1 ~m:2);
    ("Bluestein below 2 n - 2", fun () -> T.bluestein ~f64:true ~n:11 ~m:18);
    ("Bluestein at m with 11", fun () -> T.bluestein ~f64:true ~n:11 ~m:22);
    ("Bluestein at 2^51", fun () -> T.bluestein ~f64:true ~n:11 ~m:(1 lsl 51));
    ("Rader for 9", fun () -> fst (T.rader ~f64:true 9));
    ("Rader for 23, m with 11", fun () -> fst (T.rader ~f64:true 23));
    ("Rader for 1", fun () -> fst (T.rader ~f64:true 1));
  ]

let test_refused (_, f) = raises_match (Exn.invalid_arg ~sub:"Fft_tables") f

(* Arguments at the bounds: the roots of the same indices taken mod l. *)
let accepted =
  let at l start step count = (l, start, step, count) in
  [
    ("a start of max_int", at 8 max_int 0 1);
    ("a last index of max_int", at 8 0 (max_int / 7) 8);
    ("an order of 2^51 - 1", at ((1 lsl 51) - 1) ((1 lsl 51) - 2) 1 1);
  ]

let test_accepted (_, (l, start, step, count)) =
  let reduced =
    T.roots ~f64:true l ~start:(start mod l) ~step:(step mod l) ~count
  in
  let b = T.roots ~f64:true l ~start ~step ~count in
  for i = 0 to count - 1 do
    equal ~msg:(Printf.sprintf "root %d" i)
      (pair float_exact float_exact)
      (entry ~f64:true reduced i) (entry ~f64:true b i)
  done

let () =
  exit
    (run "Nx_gpu.Fft_tables"
       [
         group "roots"
           [
             prop "a float32 root is the host's where its error decides" rcase
               law_libm;
             prop "a float64 root is within the host's error" rcase law_f64;
             cases "known roots" ~id:(fun (name, _, _, _) -> name) known
               test_known;
           ];
         group "convolutions"
           [
             prop "the chirp is the host's roots" Gen.(int_range 1 5000)
               law_chirp;
             prop "Bluestein's kernel is its sum" bcase law_bluestein;
             cases "Rader's tables" ~id:string_of_int
               [ 3; 5; 7; 11; 13; 29; 31; 43; 2017 ]
               test_rader;
           ];
         group "bounds"
           [
             cases "refused" ~id:(fun (name, _) -> name) refused test_refused;
             cases "accepted" ~id:(fun (name, _) -> name) accepted test_accepted;
           ];
       ])
