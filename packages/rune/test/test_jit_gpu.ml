(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.jit on this machine's first GPU: a scatter and an assembly of any pieces
   give the host's eager values, a scatter keeps the bits of each element no
   update lands on, a Set scatter of rows gives eager's bits and a numbering of
   repeated keys eager's counts, as do searches and a numbering of keys under 64
   bits, a cast between float32 and a 16-bit float gives eager's bits at every
   code and tie, as does a cast of an integer to a float at the ties of every
   exponent and to bfloat16 at every integer of 16 bits and every int32's low 24
   bits, as do a selection of a widened float and a zero and an extreme by a
   constant, a product of narrow floats or of MXFP4 weights holds its bound, a
   Q8_0 product gives eager's bits on each side of a tensor core's tile, an
   MXFP4 product of bfloat16 rows decodes each code at each scale byte exactly,
   a routed product of MXFP4 or bfloat16 experts of exact sums gives eager's
   bits per row and in blocks of 48 and 64 rows, as does a routed pair whose
   second product reads computed rows, with biases or without, and a routed
   product of computed rows holds its bound, a routed product of float32 rows
   over a Q4_K or MXFP4 stack gives the gathered products' bits in blocks of
   each size, a narrow float's fma rounds once, a call's check raises at the
   next wait, so the call returns while its work runs, a key split there has the
   host's words, and a program over the GPU and a software device, devices of
   two targets, compiles to eager's values with replicas equal bit for bit, a
   running operation of a prefix is the prefix of its result, attention holds
   its bound against a float64 reference and gives +0 for a sum of zeros, paged
   keys and values give dense ones' bits, a sum of a contraction's result holds
   its bound, a float64 sum that two results read gives both the same bits, a
   long sum and a weight gradient hold the blocked bound, a kind compiled to
   nx's sequence, a function nx composes from kinds and a draw of Nx.Rng give
   eager's bits on an NVIDIA GPU, as does a draw cast to float32 that two
   operations read, which returned adds its result alone, and exp holds its
   bound in ulps of the correctly rounded result on one that flushes subnormals,
   a range gather and its gradient compile to eager's bits, and an argmax or
   argmin over a length 16 does not divide gives nx's position, a sum and a
   product their exact values, a reduction that reads the element it replaces
   eager's value, and a first k of a sort gives eager's values and positions bit
   for bit. A call in float64 on a GPU whose kernels lack it, of a set without
   kernels, raises at the call. It skips without a GPU, or without the compiler
   the GPU's kernels need. *)

open Windtrap
open Rune_support
open Witness

let gpu =
  lazy
    (match Rig_gpus.first () with
    | Error _ -> None
    | Ok d -> Some (d, Nx.devices [ d ]))

(* A compile error that names a header the machine lacks is the machine's: the
   test skips. Half floats' kernels read headers no other kernel does. *)
let compiles (module S : Nx.Devices) =
  let neg (Nx.Dtype.Any dt) =
    let x = Nx.cast dt (Nx.create Nx.float32 [| 2 |] [| 1.; 2. |]) in
    ignore (Rune.jit' Nx.neg (Nx.place S.on x))
  in
  List.iter
    (fun d ->
      match neg d with
      | () -> ()
      | exception Tolk.Renderer.Compiler.Compile_error m
        when String.includes ~affix:"cannot open source file" m ->
          skip ~reason:("a header is missing, set CUDA_PATH: " ^ m) ())
    Nx.Dtype.[ Any Nx.float32; Any Nx.float16; Any Nx.bfloat16 ]

(* Whether the first GPU's kernels compile, checked once a process: a skip it
   raises is raised again at each force. *)
let compiled =
  lazy
    (match Lazy.force gpu with
    | None -> skip ~reason:"no GPU" ()
    | Some (d, s) -> (
        match Tolk_engine.renderer d with
        | exception Failure why -> skip ~reason:why ()
        | _ -> compiles s))

(* The first GPU, skipping where its renderer cannot be made: without its
   compiler's library, each compiled call raises. *)
let on_gpu () =
  Lazy.force compiled;
  Option.get (Lazy.force gpu)

(* A GPU that compiles a program may have no eager kernels. *)
let with_kernels d =
  [ (module Nx_cuda : Nx_kernel.S); (module Nx_amd); (module Nx_metal) ]
  |> List.find_opt (fun (module K : Nx_kernel.S) -> K.computes_on d)
  |> Option.map (fun kernels -> Nx.devices ~kernels [ d ])

(* Whether the kernels of [d] have float64, which Metal's lack. *)
let has_float64 d =
  List.exists (Tolk.Dtype.equal Tolk.Dtype.Float64)
    (Tolk.Renderer.supported_dtypes (Tolk_engine.renderer d))

(* rune.mli, Evaluated programs: the compiler declines a kernel in a data type
   its device's kernels lack, and on a set without kernels the call raises
   [Invalid_argument] naming the type and the device. On a GPU whose kernels
   lack float64, a float64 map, a float64 sum, maps of float32 values through
   float64 and float32 attention accumulated in float64 so raise. The laws below discard their float64
   cases there. *)
let declines_float64 () =
  let d, (module S : Nx.Devices) = on_gpu () in
  if has_float64 d then skip ~reason:"the GPU's kernels have float64" ();
  if Nx.Devices.has_kernels S.v then
    skip ~reason:"the GPU's set has kernels, which evaluate a declined call" ();
  let sub = Printf.sprintf "on %s, whose kernels have no f64" (Rig.name d) in
  let declined msg f = raises_match ~msg (Exn.invalid_arg ~sub) f in
  let x = Nx.place S.on (Nx.ones Nx.float64 [| 4 |]) in
  declined "a map" (fun () -> Rune.jit' (fun x -> Nx.mul x x) x);
  declined "a sum" (fun () -> Rune.jit' (fun x -> Nx.sum x) x);
  let x32 = Nx.place S.on (Nx.ones Nx.float32 [| 4 |]) in
  let through_f64 x =
    let w = Nx.cast Nx.float64 x in
    let wide = Nx.broadcast_to [| 3; 4 |] w in
    (Nx.cast Nx.float32 (Nx.sin w), Nx.cast Nx.float32 (Nx.exp wide))
  in
  let two = Nx.Ptree.(tensor @-> returns (pair tensor tensor)) in
  declined "maps through float64 of float32 values" (fun () ->
      Rune.jit two through_f64 x32);
  let q = Nx.place S.on (Nx.ones Nx.float32 [| 1; 2; 8; 4 |]) in
  let attend q =
    fst (Nx.attention ~acc:Nx.float64 ~kv:(Dense { k = q; v = q }) q)
  in
  declined "attention accumulated in float64" (fun () -> Rune.jit' attend q)

(* Whether [d] flushes float32's subnormals to zero, as rune.mli's Numerics
   says Metal does. *)
let flushes d =
  String.equal (Tolk_engine.target d).Tolk.Helpers.Target.device "METAL"

(* A view of an array on the GPU that starts off 16 bytes, one float into it, is
   read where it lies: a scatter's updates and a sort's operand give the host's
   eager bits, and attention over such queries the host's eager values within
   [1e-5]. *)
let views_off_16 () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let values = Array.init 17 (fun i -> Float.of_int (i * 5 mod 7) /. 4.) in
  let x = Nx.create Nx.float32 [| 17 |] values in
  let view x n = Nx.slice [ Nx.R (1, 1 + n) ] x in
  let gpu x = Nx.place S.on x and host y = Nx.place Nx.Host.on y in
  let p = Nx.create Nx.int64 [| 4 |] [| 7L; 0L; 3L; 5L |] in
  let into = Nx.zeros Nx.float32 [| 8 |] in
  let three () = Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor) in
  let scatter p u into = Nx.scatter ~axis:0 p u into in
  equal ~msg:"a scatter" bits_t
    (bits (scatter p (view x 4) into))
    (bits
       (host (Rune.jit (three ()) scatter (gpu p) (view (gpu x) 4) (gpu into))));
  let sort u = fst (Nx.sort u) in
  equal ~msg:"a sort" bits_t
    (bits (sort (view x 8)))
    (bits (host (Rune.jit' sort (view (gpu x) 8))));
  let k = Nx.create Nx.float32 [| 1; 1; 4; 4 |] (Array.init 16 Float.of_int) in
  let attend q k v =
    fst
      (Nx.attention ~acc:Nx.float32
         ~kv:(Nx.Dense { k; v })
         (Nx.reshape [| 1; 1; 4; 4 |] q))
  in
  let eager = Nx.to_array (attend (view x 16) k k) in
  let compiled =
    Nx.to_array
      (host (Rune.jit (three ()) attend (view (gpu x) 16) (gpu k) (gpu k)))
  in
  Array.iteri
    (fun i e ->
      at_most ~msg:"attention" error ~than:1e-5 (Float.abs (compiled.(i) -. e)))
    eager

(* The scatter law on the GPU. A float64 case is discarded where the GPU's
   kernels lack float64, since no compiled call computes it there. *)
let law c =
  let d, s = on_gpu () in
  let (Nx.Dtype.Any dt) = c.Scatters.dtype in
  if Nx.Dtype.equal dt Nx.float64 then assume (has_float64 d);
  Scatters.law ~flushes:(flushes d) s c

(* [law ~batched s] on the GPU, made at the first case: the cases of [batched]
   compile several to a program. *)
let batched (law : ?batched:'a list -> (module Nx.Devices) -> 'a -> unit)
    batched =
  let law = lazy (law ~batched (snd (on_gpu ()))) in
  fun c -> Lazy.force law c

(* The integer cast law on the GPU over cases compiled as one program, a case
   into float64 or complex128 left out where its kernels lack float64. *)
let int_casts cs =
  let d, s = on_gpu () in
  Int_casts.laws s
    (List.filter (fun c -> has_float64 d || not (Int_casts.dst64 c)) cs)

(* The integer arithmetic law on the GPU over cases compiled as one program. *)
let wraps cs = Wraps.laws (snd (on_gpu ())) cs
let unreached = batched Unreached.law Unreached.cases

(* A numbering of 4096 keys of 5 values, compiled on the GPU, gives eager's ids,
   first rows, counts and count: each count adds about 800 ones at one entry. *)
let repeated_keys () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let key i = Int32.of_int (i.(0) * 7 mod 5) in
  let x = Nx.init Nx.int32 [| 4096 |] key in
  let f x =
    let g = Nx.unique ~size:8 x in
    Nx.concatenate ~axis:0
      [ g.ids; g.first; g.counts; Nx.reshape [| 1 |] g.count ]
  in
  let y = Nx.place Nx.Host.on (Rune.jit' f (Nx.place S.on x)) in
  equal codes_t (codes (f x)) (codes y)

(* Dtypes of keys narrower than 64 bits. *)
let short_keys =
  Nx.Dtype.
    [
      Any Nx.float32;
      Any Nx.float16;
      Any Nx.bfloat16;
      Any Nx.float8_e4m3fn;
      Any Nx.float8_e5m2;
      Any Nx.float4_e2m1fn;
      Any Nx.int32;
      Any Nx.uint32;
      Any Nx.int16;
      Any Nx.uint16;
      Any Nx.int8;
      Any Nx.uint8;
      Any Nx.bool;
    ]

(* Searches and a numbering of keys of [dt], compiled on the GPU, give eager's
   counts: keys cast from NaN, zeros of either sign, infinities and ones for a
   float, from small integers of either sign otherwise. A float's keys compute
   in no wider float, so on a GPU whose kernels lack float64 too. *)
let short_key (Nx.Dtype.Any dt) =
  let _, (module S : Nx.Devices) = on_gpu () in
  let made fs is =
    if Nx.Dtype.is Float dt then Nx.cast dt (Nx.create Nx.float32 [| 8 |] fs)
    else Nx.cast dt (Nx.create Nx.int32 [| 8 |] is)
  in
  let s =
    made
      [| neg_infinity; -1.; -0.; 0.; 1.; 1.; infinity; nan |]
      [| -2l; -1l; 0l; 0l; 1l; 1l; 3l; 5l |]
  and v =
    made
      [| nan; -0.; 0.; 1.; infinity; neg_infinity; -1.; -.nan |]
      [| 5l; 0l; -1l; 1l; 4l; -2l; 0l; 3l |]
  in
  let f s v =
    let g = Nx.unique ~size:8 v in
    Nx.concatenate ~axis:0
      [
        Nx.searchsorted ~side:`Left s v;
        Nx.searchsorted ~side:`Right s v;
        Nx.searchsorted_along_axis ~axis:0 ~side:`Left s v;
        g.ids;
        g.counts;
      ]
  in
  let fn = Nx.Ptree.(tensor @-> tensor @-> returns tensor) in
  let on x = Nx.place S.on x in
  let y = Nx.place Nx.Host.on (Rune.jit fn f (on s) (on v)) in
  equal codes_t (codes (f s v)) (codes y)

(* The law of Set scatters of rows on the GPU, a float64 case discarded where
   its kernels lack float64. *)
let row_set c =
  let d, s = on_gpu () in
  assume (c.Row_sets.dtype <> Nx.Dtype.Any Nx.float64 || has_float64 d);
  Row_sets.law (Tolk_engine.renderer d) s c
let casts16 dt () = Casts16.law (snd (on_gpu ())) dt

(* A maximum and a minimum by a constant give eager's bits on the GPU, over no
   subnormal where it flushes float32's, float64 left out where its kernels lack
   it. *)
let extremes_by_constants (Extremes.Float_type dt as t) =
  let d, s = on_gpu () in
  if Nx.Dtype.Any dt <> Nx.Dtype.Any Nx.float64 || has_float64 d then
    Extremes.by_constants ~subnormals:(not (flushes d)) s t

(* The widened selections law on the GPU, a case through float64 left out where
   its kernels lack float64. *)
let widened_zeros cs =
  let d, s = on_gpu () in
  Widened_zeros.laws ~float64:(has_float64 d) s cs

(* The law of a sum two results read on the GPU, its functions compiled once for
   the suite. It skips where the GPU's kernels lack float64. *)
let shared_value =
  lazy
    (let d, s = on_gpu () in
     if not (has_float64 d) then
       skip ~reason:"the GPU's kernels lack float64" ();
     Shared_values.law s)

let shared_value c = (Lazy.force shared_value) c

(* A sum of a weighted contraction's result, with products past those a
   compiled reduction fuses over, holds the contraction's and the sum's bound
   [γ(n) Σ |w| |a| |b|] against a float64 reference, for the [n] floating
   additions and products a term takes: fewer than 65600, so [4e-3]. *)
let sum_of_contraction () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let draw i s = Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s in
  let a = draw 1 [| 256; 64 |] and b = draw 2 [| 64; 256 |] in
  let w = draw 3 [| 256; 256 |] in
  let p = Nx.Pattern.v "i j, j k -> i k | j" in
  let f (type s d) (acc : (float, s) Nx.dtype) (w : (float, s, d) Nx.t) a b =
    Nx.sum (Nx.mul w (Nx.contract acc p a b))
  in
  let compiled =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
      (f Nx.float32)
      (Nx.place S.on w) (Nx.place S.on a) (Nx.place S.on b)
  in
  let f64 x = Nx.cast Nx.float64 x in
  let exact = Nx.item [] (f Nx.float64 (f64 w) (f64 a) (f64 b)) in
  let mass =
    Nx.item []
      (Nx.sum
         (Nx.mul (Nx.abs (f64 w))
            (Nx.contract Nx.float64 p (Nx.abs (f64 a)) (Nx.abs (f64 b)))))
  in
  at_most ~msg:"the sum" error ~than:(4e-3 *. mass)
    (Float.abs (Nx.item [] (Nx.place Nx.Host.on compiled) -. exact))

(* A sum over a broadcast of a contraction's result holds the result, which
   tolk stores before the broadcast, and never the broadcast: 256 KiB against
   64 MiB here, which at a user's sizes would not fit the device. The bound
   leaves room for the kernels and the arguments' copies. *)
let sum_of_broadcast () =
  let gpu, (module S : Nx.Devices) = on_gpu () in
  let draw i s = Nx.place S.on (Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s) in
  let a = draw 1 [| 256; 64 |] and b = draw 2 [| 64; 256 |] in
  let p = Nx.Pattern.v "i j, j k -> i k | j" in
  let f a b =
    Nx.sum (Nx.broadcast_to [| 256; 256; 256 |] (Nx.contract Nx.float32 p a b))
  in
  let run () =
    Nx.sync (Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) f a b)
  in
  run ();
  let (), peak, _ = Memory.peak gpu run in
  at_most ~msg:"the bytes the call holds" Testable.int ~than:(16 * 1024 * 1024)
    peak

(* A long float32 sum and a weight gradient over 16384 rows hold the blocked
   bound, [γ(β(n)) Σ|x|], [β(n) = ⌈5 min(n, 256) / 4⌉ + ⌈n / 128⌉], against
   float64. The terms make a single running sum lose half an ulp each: [1],
   then [1.5] ulps of [1] at every fourth position, which one running sum near
   [1] rounds to [2] ulps. *)
let blocked_sums () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let n = 16384 and c = 64 in
  let t i = if i = 0 then 1. else if i mod 4 = 0 then 1.5 *. 0x1p-23 else 0. in
  let exact = ref 0. in
  for i = 0 to n - 1 do
    exact := !exact +. t i
  done;
  let u = 0x1p-24 and b = ((5 * 256) + 3) / 4 + ((n + 127) / 128) in
  let bound = Float.of_int b *. u /. (1. -. (Float.of_int b *. u)) *. !exact in
  let x = Nx.place S.on (Nx.init Nx.float32 [| n; c |] (fun i -> t i.(0))) in
  let dy = Nx.place S.on (Nx.ones Nx.float32 [| n; c |]) in
  let p = Nx.Pattern.v "n i, n o -> i o | n" in
  let host y = Nx.to_array (Nx.place Nx.Host.on y) in
  let sum = host (Rune.jit' (fun x -> Nx.sum ~axes:[ 0 ] x) x) in
  let dw =
    host
      (Rune.jit
         Nx.Ptree.(tensor @-> tensor @-> returns tensor)
         (fun x dy -> Nx.contract Nx.float32 p x dy)
         x dy)
  in
  let within msg y = at_most ~msg error ~than:bound (Float.abs (y -. !exact)) in
  Array.iter (within "the sum") sum;
  Array.iter (within "the weight gradient") dw

(* Forward mode of a loss over attention, whose tangent sums the pair loop's
   contractions (8 heads, 64 rows, 128 keys of 64 dimensions) and is summed
   again: compiled in float32 against the host's float64 within [1e-2]
   relative, set by hand as rounding dominates. *)
let attention_jvp () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let draw i s = Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s in
  let q = draw 1 [| 1; 8; 64; 64 |] and w = draw 2 [| 1; 8; 64; 64 |] in
  let k = draw 3 [| 1; 8; 128; 64 |] and v = draw 4 [| 1; 8; 128; 64 |] in
  let tq = draw 5 (Nx.shape q) and tk = draw 6 (Nx.shape k) in
  let tv = draw 7 (Nx.shape v) in
  let jvp (type a d) (acc : (float, a) Nx.dtype) (w : (float, a, d) Nx.t) xs ts =
    let s = Nx.Ptree.(list tensor) in
    let loss = function
      | [ q; k; v ] ->
          let o, _ = Nx.attention ~acc ~kv:(Nx.Dense { k; v }) q in
          Nx.sum (Nx.mul w o)
      | _ -> invalid_arg "loss"
    in
    snd (Rune.jvp s Nx.Ptree.tensor loss xs ts)
  in
  let on x = Nx.place S.on x and f64 x = Nx.cast Nx.float64 x in
  let compiled =
    Rune.jit
      Nx.Ptree.(list tensor @-> list tensor @-> returns tensor)
      (jvp Nx.float32 (on w))
      [ on q; on k; on v ] [ on tq; on tk; on tv ]
  in
  let exact =
    Nx.item []
      (jvp Nx.float64 (f64 w) [ f64 q; f64 k; f64 v ] [ f64 tq; f64 tk; f64 tv ])
  in
  at_most ~msg:"the tangent" error
    ~than:(1e-2 *. (1. +. Float.abs exact))
    (Float.abs (Nx.item [] (Nx.place Nx.Host.on compiled) -. exact))

(* [y] as a reduction of at least [2{^21}] terms, more than a compiled
   reduction runs inside the loop of another, from operands of these shapes:
   a contraction of [256 x 64 x 256] products, or a sum of [256 x 256 x 64]
   elements along the last axis. *)
type reduction = {
  operands : int array list;
  reduce :
    'd.
    (float, Nx.float32_elt, 'd) Nx.t list -> (float, Nx.float32_elt, 'd) Nx.t;
}

let reductions =
  [
    ( "a contraction",
      {
        operands = [ [| 256; 64 |]; [| 64; 256 |] ];
        reduce =
          (function
          | [ a; b ] ->
              Nx.contract Nx.float32 (Nx.Pattern.v "i j, j k -> i k | j") a b
          | _ -> invalid_arg "a contraction");
      } );
    ( "a sum",
      {
        operands = [ [| 256; 256; 64 |] ];
        reduce =
          (function [ z ] -> Nx.sum ~axes:[ 2 ] z | _ -> invalid_arg "a sum");
      } );
  ]

(* A reduction that a program returns and another reduction reads gives the
   reduction and its sum within [1e-5] of each compiled apart, relative to their
   magnitudes. *)
let returned { operands; reduce } () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let draw i s =
    Nx.place S.on (Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s)
  in
  let zs = List.mapi (fun i s -> draw (i + 2) s) operands in
  let zs_t = Nx.Ptree.(list tensor) in
  let host x = Nx.place Nx.Host.on x in
  let summed () =
    Rune.jit Nx.Ptree.(zs_t @-> returns tensor) (fun zs -> Nx.sum (reduce zs)) zs
  in
  let both () =
    Rune.jit
      Nx.Ptree.(zs_t @-> returns (pair tensor tensor))
      (fun zs ->
        let y = reduce zs in
        (y, Nx.sum y))
      zs
  in
  let y, total = both () in
  let alone = host (Rune.jit Nx.Ptree.(zs_t @-> returns tensor) reduce zs) in
  let off a b =
    Nx.item [] (Nx.max (Nx.abs (Nx.sub a b)))
    /. Float.max 1. (Nx.item [] (Nx.max (Nx.abs b)))
  in
  at_most ~msg:"the reduction" error ~than:1e-5 (off (host y) alone);
  at_most ~msg:"its sum" error ~than:1e-5 (off (host total) (host (summed ())))

(* Each element of [c] plus a reduction of its row of [a] that reads it. Five
   rows of 40 whole numbers: threads share a row's sum, and three steps stay
   whole, under 2{^24}. *)
let add_reduced a c =
  let own = Nx.unsqueeze ~axes:[ 1 ] c in
  Nx.add c (Nx.sum ~axes:[ 1 ] (Nx.maximum a own))

(* An element computed in its own storage from a reduction that reads it, as a
   loop's carry and a donated argument are, is eager's. *)
let reduced_in_place run =
  let _, (module S : Nx.Devices) = on_gpu () in
  let a =
    Nx.create Nx.float32 [| 5; 40 |]
      (Array.init 200 (fun i -> Float.of_int (i * 7 mod 11)))
  in
  let c = Nx.create Nx.float32 [| 5 |] [| 1.; 2.; 3.; 4.; 5. |] in
  let thrice step c = step (step (step c)) in
  let gpu_a = Nx.place S.on a and gpu_c = Nx.place S.on c in
  let compiled =
    match run with
    | `Loop ->
        let rows = Nx.broadcast_to [| 3; 5; 40 |] gpu_a in
        let step c a = (add_reduced a c, ()) in
        let loop init =
          fst Nx.Ptree.(Rune.scan tensor tensor unit step ~init rows)
        in
        Rune.jit' loop gpu_c
    | `Donated ->
        let step = Rune.jit' (add_reduced gpu_a) in
        thrice (fun c -> step (Nx.donate c)) gpu_c
  in
  equal bits_t
    (bits (thrice (add_reduced a) c))
    (bits (Nx.place Nx.Host.on compiled))

(* Whether a case computes in float64, which Metal's kernels lack. *)
let of_float64 (c : Attentions.t) = c.dtype = Nx.Dtype.Any Nx.float64

let attention_dtypes =
  Nx.Dtype.[ Any Nx.float16; Any Nx.bfloat16; Any Nx.float32; Any Nx.float64 ]

(* Heads of every size, on the FFMA micro-tile in float32 and float64 and on
   the target's tensor core in bfloat16, forward and gradient: the gradient's
   kernels are attention's own to 160 dimensions on FFMA and to 352 on CUDA's
   core. Each is paired with whether it accumulates in float64. *)
let heads =
  List.map
    (fun (c : Attentions.t) -> (c, of_float64 c))
    (Attentions.heads
       Nx.Dtype.[ Any Nx.float32; Any Nx.float64; Any Nx.bfloat16 ])

(* The heads of a narrow dtype that the FFMA kernels take, accumulated in
   float64. *)
let narrow_heads =
  List.filter_map
    (fun ((c : Attentions.t), wide) ->
      if (not wide) && c.dk <= 160 && c.dv <= 160 then Some (c, true) else None)
    heads

(* Keys or values whose gradient CUDA's core sums in blocks of columns: two to
   four of them, a last one whose columns pass the head's, either side alone,
   and the keys' over values of no column. *)
let blocked =
  let c = List.hd (Attentions.heads [ Nx.Dtype.Any Nx.bfloat16 ]) in
  List.concat_map
    (fun dtype ->
      List.map
        (fun (dk, dv) -> ({ c with Attentions.dtype; dk; dv }, false))
        [ (250, 250); (304, 304); (350, 350); (320, 36); (36, 440); (320, 0) ])
    Nx.Dtype.[ Any Nx.bfloat16; Any Nx.float16 ]

(* float32 keys of one chunk of dimensions, unmasked, over 128 batches of 2
   heads of 128 rows, which run each row's tiles in one workgroup, and
   [wide] where accumulated in float64: the calls whose copy of [Q] tolk
   placed once before the FFMA kernel's tiles' loop, which then read the
   values' block as [Q] from the second tile on. *)
let one_chunk =
  let c = List.hd (Attentions.heads [ Nx.Dtype.Any Nx.float32 ]) in
  List.concat_map
    (fun d ->
      List.map
        (fun wide ->
          ( { c with lead = 128; hq = 2; hk = 2; tq = 128; tk = 128; dk = d; dv = d;
              mask = Unmasked; lengths = None },
            wide ))
        [ false; true ])
    [ 36; 64 ]

let head_id ((c : Attentions.t), wide) =
  let (Nx.Dtype.Any dt) = c.dtype in
  Printf.sprintf "%s dk %d dv %d%s" (Nx.Dtype.name dt) c.dk c.dv
    (if wide then " in float64" else "")

(* The forms each attention law draws its cases on, in two sets, each of which
   reaches every cover of each law. The first is prompts and decode steps, and a
   GPU kernel's shape whose keys and values both pass 64 dimensions. The second
   is a GPU kernel's other shapes, then a case of each [tq] and each [tk] that
   {!Attentions.gen} draws, over which each of its other choices is made. A
   drawn case is a form with its data drawn anew, and compiles to the form's
   kernels. *)
let examples, edges =
  let wide, shapes =
    List.partition
      (fun (c : Attentions.t) -> c.dk > 64 && c.dv > 64)
      (Attentions.kernel_examples attention_dtypes)
  in
  ( Attentions.examples attention_dtypes @ wide,
    shapes @ Attentions.edge_examples attention_dtypes )

(* The gradient law's examples: the forward's, and its bfloat16 prefill
   with lse's cotangent alone. *)
let grad_examples = examples @ [ { (List.nth examples 1) with seed = 1 } ]

(* The forms of dense keys, which the jvp law takes. *)
let dense = List.filter (fun (c : Attentions.t) -> Option.is_none c.page)

(* The jvp law's examples: the gradient's, and the prefill with a tangent of
   each operand, as its seed gives. *)
let jvp_examples =
  dense (grad_examples @ [ { (List.nth examples 1) with seed = 4 } ])

(* The forms vmap maps: dense keys, no lengths or starts, two lead indices or
   more, and no mask that captures an array along the lead axes. *)
let mappable =
  List.map (fun (c : Attentions.t) ->
      let mask = if c.mask = Spans then Attentions.Positions else c.mask in
      {
        c with
        page = None;
        lengths = None;
        starts = None;
        lead = max 2 c.lead;
        mask;
      })

(* The mapped gradient's examples: the gradient's but those of pages or of a
   [Spans] mask, whose point mapping drops, mapped. Mapping drops the lengths and
   starts that tell some apart, and of those then alike but for their dtype one
   is taken, of a dtype every GPU has where there is one: the unmapped law takes
   the others' dtypes, and the edges each dtype mapped. *)
let mapped_examples =
  let alike (c : Attentions.t) (c' : Attentions.t) =
    { c with dtype = c'.dtype } = c'
  in
  let rec distinct = function
    | [] -> []
    | c :: cs when List.exists (alike c) cs -> distinct cs
    | c :: cs -> c :: distinct cs
  in
  let wide, narrow =
    List.partition of_float64
      (mappable
         (List.filter
            (fun (c : Attentions.t) -> c.mask <> Attentions.Spans)
            (dense grad_examples)))
  in
  distinct (wide @ narrow)

(* The paged law's forms: its examples, then the cases over which
   {!Paged_attentions.gen}'s other choices are each made, in float16, the dtype
   the examples leave out. *)
let paged_forms =
  Paged_attentions.examples
  @ List.map
      (fun (c : Paged_attentions.t) ->
        { c with dtype = Nx.Dtype.Any Nx.float16 })
      Paged_attentions.choices

(* The forms of a law compiled in one program, so that the compiler's processes
   run together: one form's compile is one long kernel, which one process
   compiles. *)
let per = 16

(* The compiled call of a case ['c], read as ['r], on any set. *)
type ('c, 'r) call = {
  call : 'd. (module Nx.Devices with type d = 'd) -> 'c -> ('r, 'd) Batch.call;
}

(* {!Batch.law} on the GPU of [forms], [per] a program. A case of [float64] is
   discarded where the GPU's kernels lack float64, and shares no program with
   the others. *)
let batched ~float64 { call } check forms =
  let law forms =
    lazy
      (let _, (module S : Nx.Devices) = on_gpu () in
       Batch.law ~per (call (module S)) forms check)
  in
  let wide, narrow = List.partition float64 forms in
  let wide = law wide and narrow = law narrow in
  fun c ->
    let d, _ = on_gpu () in
    if float64 c then begin
      assume (has_float64 d);
      Lazy.force wide c
    end
    else Lazy.force narrow c

(* The law of paged attention against dense on the GPU. *)
let paged_attention =
  let law =
    lazy
      (let _, (module S : Nx.Devices) = on_gpu () in
       let call paged = Paged_attentions.law_call ~paged (module S) in
       Batch.apart ~per (call true) (call false) paged_forms
         Paged_attentions.law_check)
  in
  fun c -> Lazy.force law c

(* The attention laws on the GPU, and the forward one's and the gradient's
   against the composition. *)
let attention =
  batched ~float64:of_float64
    { call = (fun s c -> Attentions.law_call s c) }
    (Attentions.law_check ?composed:None ?wide:None)

let attention_grad ~vmap =
  batched ~float64:of_float64
    { call = (fun s c -> Attentions.grad_call s ~vmap c) }
    (Attentions.grad_check ?composed:None ?wide:None ~vmap)

let jvp_law =
  batched ~float64:of_float64
    { call = (fun s c -> Attentions.jvp_call s c) }
    (Attentions.jvp_check ?composed:None ?wide:None)

(* The law [name] over a law's examples and over its edges, a test each: a law's
   forms take a minute of processor time to compile, past a loaded machine's
   per-test limit. *)
let attention_laws name law ~examples ~edges =
  List.map
    (fun (set, forms) ->
      prop ~count:2 ~examples:forms
        (Printf.sprintf "%s, over %s" name set)
        (Gen.with_pp Attentions.pp (Attentions.redrawn forms))
        (law forms))
    [ ("prompts and decode steps", examples); ("the tiles' edges", edges) ]

(* The cases of each dtype in a test of its own, as {!attention_laws} are. *)
let by_dtype name law cases =
  List.filter_map
    (fun (Nx.Dtype.Any dt as dtype) ->
      let is_of ((c : Attentions.t), _) = c.dtype = dtype in
      match List.filter is_of cases with
      | [] -> None
      | cases ->
          Some
            (Windtrap.cases
               (Printf.sprintf "%s, at %s" name (Nx.Dtype.name dt))
               ~id:head_id cases (law cases)))
    attention_dtypes

let heads_law forms =
  batched ~float64:snd
    { call = (fun s (c, wide) -> Attentions.law_call ~wide s c) }
    (fun (c, wide) -> Attentions.law_check ~composed:true ~wide c)
    forms

let heads_grad forms =
  batched ~float64:snd
    { call = (fun s (c, wide) -> Attentions.grad_call ~wide s ~vmap:false c) }
    (fun (c, wide) -> Attentions.grad_check ~composed:true ~wide ~vmap:false c)
    forms

(* The prefix law on the GPU, a float64 case discarded where its kernels lack
   float64. *)
let prefixes (Prefixes.Case { dt; _ } as c) =
  let d, s = on_gpu () in
  if Nx.Dtype.equal dt Nx.float64 then assume (has_float64 d);
  Prefixes.law s c

(* The assembly law on the GPU over cases compiled as one program, a float64 or
   complex128 case left out where its kernels lack float64. *)
let assembly cs =
  let wide c =
    let (Nx.Dtype.Any dt) = Assemblies.dtype c in
    (Nx.Dtype.bits dt = 64 && Nx.Dtype.is Float dt)
    || Nx.Dtype.equal dt Nx.complex128
  in
  let d, s = on_gpu () in
  Assemblies.laws s (List.filter (fun c -> has_float64 d || not (wide c)) cs)

(* The position of a vector's greatest element, compiled, at lengths 16 does
   not divide: under 32768 one reduction, above it one that scheduling splits
   in two, 32896 into 128 runs of 257 and gpt-oss's 201088 into 128 of 1571.
   Every value is exact in bfloat16, the greatest negative in some cases. The
   position is nx.mli's: the first greatest, the first NaN where there is
   one, [+0.] above [-0.]; argmin's of the negated values is the same. *)
type peak = First | Last | Tie | Nan | Zeros | Flat | Negative | Infinite

let peak_name = function
  | First -> "first"
  | Last -> "last"
  | Tie -> "a tie"
  | Nan -> "NaN"
  | Zeros -> "-0 and +0"
  | Flat -> "all equal"
  | Negative -> "negative"
  | Infinite -> "all -inf"

type extreme = Extreme : int * (float, 's) Nx.dtype * peak -> extreme

let extremes =
  List.concat_map
    (fun n ->
      List.concat_map
        (fun peak ->
          [ Extreme (n, Nx.float32, peak); Extreme (n, Nx.bfloat16, peak) ])
        [ First; Last; Tie; Nan; Zeros; Flat; Negative; Infinite ])
    [ 33; 47; 1571; 4099; 128 * 257; 51866; 65537; 151936; 201088 ]

(* The values of [peak] at length [n], below 0 but those it sets, and the
   position of their greatest. *)
let peak_values n peak =
  let a =
    Array.init n (fun i -> -.Float.of_int ((i * 31 mod 97) + 1) /. 128.)
  in
  let position =
    match peak with
    | First ->
        a.(0) <- 1.;
        0
    | Last ->
        a.(n - 1) <- 1.;
        n - 1
    | Tie ->
        a.(n / 3) <- 1.;
        a.(n - 1) <- 1.;
        n / 3
    | Nan ->
        a.(n / 2) <- 1.;
        a.(n - 2) <- Float.nan;
        a.(n - 1) <- Float.nan;
        n - 2
    | Zeros ->
        Array.fill a 0 n (-0.);
        a.(n - 1) <- 0.;
        n - 1
    | Flat ->
        Array.fill a 0 n 0.5;
        0
    | Negative ->
        a.(n - 1) <- -1. /. 256.;
        n - 1
    | Infinite ->
        Array.fill a 0 n Float.neg_infinity;
        0
  in
  (a, position)

let argmax_extreme (Extreme (n, dt, peak)) =
  let _, (module S) = on_gpu () in
  let a, position = peak_values n peak in
  let x = Nx.cast dt (Nx.create Nx.float32 [| n |] a) in
  let x = Nx.place S.on x in
  let greatest = Rune.jit' (Nx.argmax ~axis:0) x in
  equal ~msg:"argmax" Testable.int64 (Int64.of_int position)
    (Nx.item [] greatest);
  (* Negated, the least is where the greatest was: [-0.] below [+0.]. *)
  let least = Rune.jit' (fun x -> Nx.argmin ~axis:0 (Nx.neg x)) x in
  equal ~msg:"argmin of the negation" Testable.int64 (Int64.of_int position)
    (Nx.item [] least)

(* A float32 sum and product over the same lengths, every term exact: [n]
   ones sum to [n], and ones with a [-1.] last multiply to [-1.]. *)
let folds n =
  let _, (module S) = on_gpu () in
  let ones = Nx.place S.on (Nx.ones Nx.float32 [| n |]) in
  let signed =
    Nx.place S.on
      (Nx.init Nx.float32 [| n |] (fun i -> if i.(0) = n - 1 then -1. else 1.))
  in
  let sum = Rune.jit' (Nx.sum ~axes:[ 0 ]) ones in
  equal ~msg:"sum" Testable.float_exact (Float.of_int n) (Nx.item [] sum);
  let prod = Rune.jit' (Nx.prod ~axes:[ 0 ]) signed in
  equal ~msg:"product" Testable.float_exact (-1.) (Nx.item [] prod)

(* Top k

   A first [k] of a sort keeps keys of at most 32 bits by one of three paths:
   ranking every key where [k] exceeds 2 or the rounds' steps and the whole
   array's [n (n + k)] comparisons are within the GPU's budget, [2^16] times its
   units, else [k] rounds where [k] is at most the network's [s(s+1)/2] compare
   steps for [n <= 2^s], else the network, as wider keys always do. The examples
   reach each path, at slices of up to 40 keys and enough rows to pass the
   budget. *)

type top = {
  t_dt : Nx.Dtype.any;
  t_shape : int array;
  t_axis : int;
  t_k : int;
  t_operand : Operand.t;
}

let pp_top ppf c =
  let (Nx.Dtype.Any dt) = c.t_dt in
  Format.fprintf ppf "%s %a axis %d k %d %a [%a]" (Nx.Dtype.name dt)
    Operand.pp_shape c.t_shape c.t_axis c.t_k Operand.pp_view c.t_operand.view
    (Format.pp_print_seq
       ~pp_sep:(fun ppf () -> Format.pp_print_char ppf ' ')
       Operand.pp_value)
    (Array.to_seq c.t_operand.values)

let wide_keys = Nx.Dtype.[ Any Nx.float64; Any Nx.int64; Any Nx.complex64 ]

(* The first GPU's budget of comparisons, the host's where there is none. *)
let budget =
  lazy
    (let units =
       match Lazy.force gpu with
       | None -> 0
       | Some (d, _) -> (
           match Tolk_engine.renderer d with
           | r -> r.Tolk.Renderer.units
           | exception Failure _ -> 0)
     in
     (1 lsl 16) * max 1 units)

let rec bit_length n = if n = 0 then 0 else 1 + bit_length (n lsr 1)

(* The network's compare steps over [n] keys. *)
let steps n =
  let s = bit_length (n - 1) in
  s * (s + 1) / 2

type path = Trivial | Selection | Rounds | Past_steps | Wide

let path c =
  let n = c.t_shape.(c.t_axis) and size = Operand.numel c.t_shape in
  if c.t_k = 0 || n <= 1 || size = 0 then Trivial
  else if List.mem c.t_dt wide_keys then Wide
  else
    let rounds = c.t_k <= steps n in
    if (c.t_k > 2 || not rounds) && size * (n + c.t_k) <= Lazy.force budget
    then Selection
    else if rounds then Rounds
    else Past_steps

(* The elements past which a drawn operand's values come from a seed. *)
let drawn_elements = 4096

(* Plain operands cycling through the pool, whose specials then repeat in a
   slice, and one in each other view: each path, gpt-oss's router at one and 512
   rows among them, rounds down to a slice's last key, the edges of [k] and of
   the shape, and each dtype. Past the selection, the rows pass the budget of
   every target of at most 122 units, sm_89's 100 among them. *)
let top_examples =
  let example ?(view = Operand.Plain) d s axis k =
    {
      t_dt = d;
      t_shape = s;
      t_axis = axis;
      t_k = k;
      t_operand = Operand.of_pool view s 0;
    }
  in
  Nx.Dtype.
    [
      example (Any Nx.float32) [| 1; 32 |] 1 4;
      example (Any Nx.float32) [| 512; 32 |] 1 4;
      example (Any Nx.bfloat16) [| 4; 20; 60 |] 1 3;
      example (Any Nx.int8) [| 70; 10 |] 1 10;
      (* 40000 rows of a first 10 of 10 make 8·10^6 comparisons: k = n by
         rounds. *)
      example (Any Nx.int8) [| 40000; 10 |] 1 10;
      example (Any Nx.int32) [| 8; 32 |] 1 16;
      example (Any Nx.float64) [| 3; 9 |] 1 3;
      example (Any Nx.complex64) [| 6; 2 |] 0 2;
      example (Any Nx.float16) [| 3; 5 |] 1 0;
      example (Any Nx.bfloat16) [| 2; 17 |] 1 17;
      example (Any Nx.int8) [| 4; 1 |] 1 1;
      example (Any Nx.float32) [| 0; 5 |] 1 2;
      example (Any Nx.uint32) [| 3; 17; 4 |] 1 5;
      example ~view:Flipped (Any Nx.float8_e4m3fn) [| 3 |] 0 2;
      example ~view:Strided (Any Nx.uint16) [| 2; 13; 3 |] 1 13;
      example ~view:Broadcast (Any Nx.bool) [| 4; 2 |] 0 1;
      example ~view:(Offset 1) (Any Nx.float32) [| 2; 0 |] 1 0;
      example ~view:Permuted (Any Nx.int64) [| 2; 17; 2 |] 1 9;
      example ~view:(Offset 3) (Any Nx.complex64) [| 17; 3 |] 0 17;
      (* A first 21 of 33, the rounds' 21 steps, over 4487 columns: 8.0·10^6
         comparisons. *)
      example ~view:Permuted (Any Nx.float16) [| 33; 4487 |] 0 21;
      (* A first 1 of 40 by rounds over 4876 rows, broadcast from one. *)
      example ~view:Broadcast (Any Nx.bfloat16) [| 4876; 40 |] 1 1;
      (* A first 16 of 17, one past the rounds' 15 steps, over 2 by 7127
         rows. *)
      example ~view:Flipped (Any Nx.uint16) [| 2; 17; 7127 |] 1 16;
      (* A first 32 of 32 by the network over 3905 rows. *)
      example ~view:Strided (Any Nx.int32) [| 3905; 32 |] 1 32;
    ]

(* A case of an example's form, its values drawn anew: it compiles to the
   example's program. *)
let top_gen =
  let open Gen in
  let* c = of_list top_examples in
  let view = c.t_operand.view and s = c.t_shape in
  let+ o =
    if Operand.numel s > drawn_elements then Operand.seeded view s
    else Operand.draw_as view s
  in
  { c with t_operand = o }

(* [raw x] is [x]'s codes, a float's and a complex number's parts read as
   unsigned integers of their width, so that a NaN's sign and payload count. *)
let raw (type v s) (x : (v, s, Nx.host) Nx.t) =
  let dt = Nx.dtype x in
  let width =
    match Nx.Dtype.kind dt with
    | Complex -> Nx.Dtype.bits dt / 2
    | Float -> Nx.Dtype.bits dt
    | Signed | Unsigned | Boolean -> 0
  in
  match width with
  | 0 -> codes x
  | 8 -> codes (Nx.bitcast Nx.uint8 x)
  | 16 -> codes (Nx.bitcast Nx.uint16 x)
  | 32 -> codes (Nx.bitcast Nx.uint32 x)
  | _ -> codes (Nx.bitcast Nx.uint64 x)

(* Whether [a] and [b] hold the same codes, which {!raw} reads, as one
   comparison on the host: {!raw}'s text is made only for a failing check. *)
let same (type v s) (a : (v, s, Nx.host) Nx.t) (b : (v, s, Nx.host) Nx.t) =
  let width =
    match Nx.Dtype.kind (Nx.dtype a) with
    | Complex -> Nx.Dtype.bits (Nx.dtype a) / 2
    | Float -> Nx.Dtype.bits (Nx.dtype a)
    | Signed | Unsigned | Boolean -> 0
  in
  let equal x y = Nx.to_array (Nx.array_equal x y) = [| true |] in
  match width with
  | 0 -> equal a b
  | 8 -> equal (Nx.bitcast Nx.uint8 a) (Nx.bitcast Nx.uint8 b)
  | 16 -> equal (Nx.bitcast Nx.uint16 a) (Nx.bitcast Nx.uint16 b)
  | 32 -> equal (Nx.bitcast Nx.uint32 a) (Nx.bitcast Nx.uint32 b)
  | _ -> equal (Nx.bitcast Nx.uint64 a) (Nx.bitcast Nx.uint64 b)

(* Whether two elements of a slice of [x] along [axis] are equal in the sort
   order: two neighbours of its sorted keys. A complex number's are not looked
   for. *)
let ties (type v s) (x : (v, s, Nx.host) Nx.t) axis =
  let n = (Nx.shape x).(axis) in
  match Nx.Dtype.kind (Nx.dtype x) with
  | Complex -> false
  | (Float | Signed | Unsigned | Boolean) when n < 2 -> false
  | Float | Signed | Unsigned | Boolean ->
      let keys, _ = Nx.sort ~axis (Nx.order_key Nx.uint64 x) in
      let along r = Nx.slice (List.init axis (fun _ -> Nx.A) @ [ r ]) keys in
      let next = along (R (1, n)) and key = along (R (0, n - 1)) in
      Nx.to_array (Nx.any (Nx.equal next key)) = [| true |]

(* [specials x] is whether [x] holds a NaN, both zeros, an infinity, and an
   integer's least or greatest value. *)
let specials (type v s) (x : (v, s, Nx.host) Nx.t) =
  let dt = Nx.dtype x in
  let xs = Nx.to_array x in
  let has p = Array.exists p xs in
  match Nx.Dtype.kind dt with
  | Float ->
      let zero negative v = v = 0. && Float.sign_bit v = negative in
      ( has Float.is_nan,
        has (zero true) && has (zero false),
        has (fun v -> Float.abs v = Float.infinity),
        false )
  | Signed | Unsigned ->
      let least = Operand.value dt Operand.Least
      and greatest = Operand.value dt Operand.Greatest in
      (false, false, false, has (fun v -> v = least || v = greatest))
  | Complex | Boolean -> (false, false, false, false)

(* [Nx.top_k] compiled on the GPU gives eager's values and positions, bit for
   bit. A float64 case is discarded where the GPU's kernels lack float64. *)
let top_k c =
  let d, (module S) = on_gpu () in
  let (Nx.Dtype.Any dt) = c.t_dt in
  let path = path c and n = c.t_shape.(c.t_axis) in
  let x = Operand.make dt c.t_shape c.t_operand in
  let nan, zeros, infinite, extreme = specials x in
  cover "a first k by selection" (path = Selection);
  cover "a first k by rounds" (path = Rounds);
  cover "k = n by rounds" (path = Rounds && c.t_k = n);
  cover "a first k past the rounds' steps by the network" (path = Past_steps);
  cover "a first k of 64-bit or complex keys by the network" (path = Wide);
  cover "k = 0" (c.t_k = 0);
  cover "k = n" (c.t_k = n && n > 1);
  cover "n = 1" (n = 1);
  cover "zero rows" (n > 0 && Operand.numel c.t_shape = 0);
  cover "a middle axis"
    (c.t_axis > 0 && c.t_axis < Array.length c.t_shape - 1);
  cover "a view" (c.t_operand.view <> Plain);
  cover "equal elements" (ties x c.t_axis);
  cover "NaN" nan;
  cover "-0 and +0" zeros;
  cover "an infinity" infinite;
  cover "an integer's least or greatest" extreme;
  if c.t_dt = Nx.Dtype.Any Nx.float64 then assume (has_float64 d);
  let f x = Nx.top_k ~k:c.t_k ~axis:c.t_axis x in
  let values, positions = f x in
  let values', positions' =
    Rune.jit
      Nx.Ptree.(tensor @-> returns (pair tensor tensor))
      f (Nx.place S.on x)
  in
  let positions' = Nx.place Nx.Host.on positions'
  and values' = Nx.place Nx.Host.on values' in
  if not (same positions positions') then
    equal ~msg:"positions" codes_t (codes positions) (codes positions');
  if not (same values values') then
    equal ~msg:"values" codes_t (raw values) (raw values')

(* Nx.nan_to_num compiled on the GPU gives the host's eager bits at each float
   dtype the GPU's kernels have and at complex64: NaN to 0, the infinities to
   the dtype's ends, a signed zero kept, and a float32 subnormal where the GPU
   keeps subnormals. *)
let test_nan_to_num () =
  let d, (module S) = on_gpu () in
  let tiny = if flushes d then 0.25 else 0x1p-140 in
  let xs = [| Float.nan; infinity; -.infinity; -0.; tiny; 1.5; -3. |] in
  let at (type v s) (dt : (v, s) Nx.dtype) (x : (v, s, Nx.host) Nx.t) =
    let f x = Nx.nan_to_num ~posinf:2. x in
    let y = Rune.jit' f (Nx.place S.on x) in
    equal ~msg:(Nx.Dtype.name dt) codes_t
      (codes (f x))
      (codes (Nx.place Nx.Host.on y))
  in
  let floats (type s) (dt : (float, s) Nx.dtype) =
    at dt (Nx.cast dt (Nx.create Nx.float64 [| 7 |] xs))
  in
  floats Nx.float32;
  floats Nx.float16;
  floats Nx.bfloat16;
  if has_float64 d then floats Nx.float64;
  let part = Nx.create Nx.float32 [| 7 |] in
  let ys = Array.init 7 (fun i -> xs.((i + 3) mod 7)) in
  at Nx.complex64 (Nx.complex Nx.complex64 ~re:(part xs) ~im:(part ys))

(* A stack of 64 rows of 64, each computed on the GPU, compiles to the host's
   eager bits. Doubling is exact, a [-0.] kept. *)
let test_stack () =
  let _, (module S) = on_gpu () in
  let row i =
    Nx.create Nx.float32 [| 64 |]
      (Array.init 64 (fun j ->
           if i = 5 && j = 7 then -0. else sin (Float.of_int ((i * 64) + j))))
  in
  let rows = List.init 64 row in
  let bits x = Nx.to_array (Nx.bitcast Nx.int32 (Nx.place Nx.Host.on x)) in
  let doubled rows = Nx.stack (List.map (fun r -> Nx.mul_s r 2.) rows) in
  let f = Rune.jit Nx.Ptree.(list tensor @-> returns tensor) doubled in
  let before = Rune.evaluations () in
  let y = f (List.map (Nx.place S.on) rows) in
  equal ~msg:"compiled" Testable.int 0 (Rune.evaluations () - before);
  equal (Testable.array Testable.int32) (bits (doubled rows)) (bits y)

(* A compiled [Nx.eigh] on the GPU, which runs every sweep, of a batch of 6 x 6
   float32 matrices that converge apart: a diagonal matrix, which needs no
   sweep, one with NaN in its lower triangle, and uniform and graded ones,
   which need several. The values lie within the bound rune.mli states of the
   host's eager ones, [γ(16 (R + n)) ‖a‖_F] with [R] 8 sweeps of 5 rounds, and
   eager's own [γ(16 n) ‖a‖_F]; the
   failing matrix's alone are NaN, and [‖vᵀ v - I‖_F] is within
   [γ(16 (R + n) (1 + √n))], to the check's own float64 rounding. *)
let test_eigh () =
  let _, (module S) = on_gpu () in
  let n = 6 in
  let entry k i j =
    let i, j = (max i j, min i j) in
    let s = sin (float_of_int ((k * 7919) + (i * n) + j + 1)) in
    match k with
    | 0 -> if i = j then s else 0.
    | 1 -> if i = 2 && j = 1 then Float.nan else s
    | 2 -> s
    | _ -> if i = j then 10. ** float_of_int (-i) else 1e-3 *. s
  in
  let a =
    Nx.create Nx.float32 [| 4; n; n |]
      (Array.init (4 * n * n) (fun e ->
           entry (e / (n * n)) (e / n mod n) (e mod n)))
  in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> returns (pair tensor tensor))
      (Nx.eigh Nx.float32)
  in
  let before = Rune.evaluations () in
  let w, v = f (Nx.place S.on a) in
  equal ~msg:"compiled" Testable.int 0 (Rune.evaluations () - before);
  let host x = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
  let w = host w and v = host v in
  let eager = Nx.to_array (Nx.cast Nx.float64 (Nx.eigvalsh Nx.float32 a)) in
  let gamma_at u k = k *. u /. (1. -. (k *. u)) in
  let gamma = gamma_at (ldexp 1. (-24))
  and gamma64 = gamma_at (ldexp 1. (-53)) in
  let rounds = 40. and nf = float_of_int n in
  for k = 0 to 3 do
    let norm = ref 0. in
    for i = 0 to n - 1 do
      for j = 0 to n - 1 do
        let x = entry k i j in
        if not (Float.is_nan x) then norm := !norm +. (x *. x)
      done
    done;
    let tol =
      (gamma (16. *. (rounds +. nf)) +. gamma (16. *. nf)) *. sqrt !norm
    in
    let g = gamma (16. *. (rounds +. nf) *. (1. +. sqrt nf)) in
    let orthogonality = ref 0. in
    for i = 0 to n - 1 do
      for j = 0 to n - 1 do
        let s = ref (if i = j then -1. else 0.) in
        for l = 0 to n - 1 do
          let at r c = v.((((k * n) + r) * n) + c) in
          s := !s +. (at l i *. at l j)
        done;
        orthogonality := !orthogonality +. (!s *. !s)
      done
    done;
    for i = 0 to n - 1 do
      let e = (k * n) + i in
      if k = 1 then equal ~msg:"NaN" Testable.bool true (Float.is_nan w.(e))
      else
        below
          ~msg:(fun () -> Printf.sprintf "matrix %d, value %d" k i)
          ~than:(tol +. Float.min_float)
          (Float.abs (w.(e) -. eager.(e)))
    done;
    if k <> 1 then
      below
        ~msg:(fun () -> Printf.sprintf "matrix %d: vᵀ v = I" k)
        ~than:(g +. gamma64 (nf +. 2.))
        (sqrt !orthogonality)
  done

(* A range gather compiles on the GPU, as a gather at its runs' positions,
   to the host's eager bits, and so does its gradient: runs that straddle
   the source's ends, an empty run, overlapping runs, and a start near
   int64's greatest after an end near its least, which reads the axis only
   modulo 2^64. *)
let test_ranges () =
  let _, (module S) = on_gpu () in
  let runs a = Nx.create Nx.int64 [| 2; 4 |] a in
  let starts =
    runs [| -2L; 10L; 10L; 45L; Int64.sub Int64.max_int 1L; 3L; 0L; 0L |]
  and ends =
    runs [| 5L; 5L; 12L; 20L; Int64.add Int64.min_int 2L; 9L; 9L; 15L |]
  in
  let x =
    Nx.create Nx.float32 [| 2; 50; 3 |]
      (Array.init 300 (fun i -> Float.of_int ((i * 7 mod 23) - 11)))
  in
  let w = Nx.create Nx.float32 [| 2; 18; 3 |] (Array.init 108 Float.of_int) in
  let gather (starts, ends) x =
    Nx.Prim.eval ~by:"test" (Gather_ranges { size = 18; starts; ends; x })
  in
  let loss runs w x = Nx.sum (Nx.mul w (gather runs x)) in
  let on v = Nx.place S.on v in
  let placed = (on starts, on ends) in
  let bits y = Nx.to_array (Nx.bitcast Nx.int32 (Nx.place Nx.Host.on y)) in
  let ints = Testable.array Testable.int32 in
  let before = Rune.evaluations () in
  let y = Rune.jit' (gather placed) (on x) in
  let g = Rune.jit' (Rune.grad' (loss placed (on w))) (on x) in
  equal ~msg:"compiled" Testable.int 0 (Rune.evaluations () - before);
  equal ~msg:"gather" ints (bits (gather (starts, ends) x)) (bits y);
  equal ~msg:"gradient" ints
    (bits (Rune.grad' (loss (starts, ends) w) x))
    (bits g)

exception Big of int array * float

(* A step whose work is in flight when the call returns. An iterate's stop is
   read on the host each trip, so the work that stays in flight is the work
   after it: [products] products of [n; n] matrices, after a check of the first
   one, which fails at [0; 0]. They are 4.4 TFLOP: at least 68 ms at the RTX
   5000 Ada's float32 peak of 65 TFLOPS, tens of milliseconds on any current
   GPU, while the host reads the timeline microseconds after the call's last
   submit, so the GPU cannot finish them before the read. Each product by
   [w], whose elements are [1/n], keeps the values [n], exactly. *)
let n = 4096
let products = 32

let test_deferred () =
  let d, (module S) = on_gpu () in
  let step x =
    let x =
      Rune.iterate' ~max:4
        ~until:(fun x -> Nx.greater (Nx.sum x) (Nx.scalar_like (Nx.sum x) 0.))
        (fun x -> Nx.add x (Nx.scalar_like x 1.))
        x
    in
    let y = Nx.matmul x x in
    Nx.check Nx.Ptree.tensor
      (Nx.less y (Nx.scalar_like y (float_of_int n /. 2.)))
      y
      (fun i v -> Big (i, Nx.item [] v));
    let w = Nx.div x (Nx.scalar_like x (float_of_int n)) in
    let h = ref y in
    for _ = 1 to products do
      h := Nx.matmul !h w
    done;
    !h
  in
  let x = Nx.place S.on (Nx.zeros Nx.float32 [| n; n |]) in
  let g = Rune.jit' step in
  let before = Rune.evaluations () in
  (* The first call compiles. *)
  (try Nx.sync (g x) with Big _ -> ());
  let y = g x in
  let signaled = Rig.signaled d and submitted = Rig.submitted d in
  equal ~msg:"compiled" Testable.int 0 (Rune.evaluations () - before);
  less ~msg:"the call returned before its work completed" Testable.int
    ~than:submitted signaled;
  raises ~msg:"the next wait raises the check"
    (Big ([| 0; 0 |], float_of_int n))
    (fun () -> Nx.sync y)

(* Memory of a split program

   A chain of [chain] products of [chain_n] by [chain_n] float32 matrices on
   the GPU, in a program split by an argument on a software device. A product
   reads the one before it, so at most two products live at once beside the
   arguments and the result, and the call holds no more: its plan places
   the products in that much memory. The call returns while its products
   run, 17 GFLOP each, at least 2 ms in all at the RTX 5000 Ada's float32
   peak. The GPU reuses memory a call returns only once the work on it is
   done, so at the call's return it holds, beside what it held before, at
   most the result and the two products. *)
let chain = 8
let chain_n = 2048

let test_split_memory () =
  let gpu, _ = on_gpu () in
  let mem = Result.get_ok (Rig.software "rune-jit-gpu-chain") in
  Compiled.here ~on:mem ();
  let (module S) = Nx.devices [ gpu; mem ] in
  let on_gpu = Nx.Placement.device S.v gpu
  and on_mem = Nx.Placement.device S.v mem in
  let x = Nx.place on_gpu (Nx.full Nx.float32 [| chain_n; chain_n |] 1.) in
  let w =
    Nx.place on_gpu
      (Nx.full Nx.float32 [| chain_n; chain_n |] (1. /. float_of_int chain_n))
  in
  let z = Nx.place on_mem (Nx.full Nx.float32 [| 4 |] 1.) in
  let f (x, (w, z)) =
    let y = ref x in
    for _ = 1 to chain do
      y := Nx.matmul !y w
    done;
    (!y, Nx.mul_s z 2.)
  in
  let g =
    Rune.jit
      Nx.Ptree.(pair tensor (pair tensor tensor) @-> returns (pair tensor tensor))
      f
  in
  (* The first call compiles. *)
  Nx.sync (fst (g (x, (w, z))));
  let before = Memory.settled gpu in
  let evaluated = Rune.evaluations () in
  let y, _ = g (x, (w, z)) in
  let held = Rig.allocated gpu - before in
  let signaled = Rig.signaled gpu and submitted = Rig.submitted gpu in
  equal ~msg:"compiled" int 0 (Rune.evaluations () - evaluated);
  less ~msg:"the call returned before its work completed" int ~than:submitted
    signaled;
  let product = chain_n * chain_n * 4 in
  at_most int ~msg:"the result and two products" ~than:(3 * product) held;
  equal ~msg:"the result" float_exact 1. (Nx.item [ 0; 0 ] (Nx.place Nx.Host.on y))

(* A detour

   A function of host values that computes on the GPU's set, which has no
   kernels, and returns to the host compiles and gives the host's arithmetic. *)

let detour () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let x = Nx.create Nx.float32 [| 3 |] [| 1.5; -2.; 3.25 |] in
  let f x =
    let y = Nx.place S.on x in
    Nx.place Nx.Host.on (Nx.add (Nx.mul y y) y)
  in
  let before = Rune.evaluations () in
  let y = Rune.jit' f x in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal bits_t (bits (Nx.add (Nx.mul x x) x)) (bits y)

(* A detour that adds on the host compiles where rig links host code, and the
   compiler declines it where rig links none, as on ppc64le; {!detour}, whose
   host only holds values, compiles on each. *)
let host_step () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let x = Nx.create Nx.float32 [| 3 |] [| 1.5; -2.; 3.25 |] in
  let f x =
    let y = Nx.place S.on x in
    Nx.add (Nx.place Nx.Host.on (Nx.mul y y)) x
  in
  if Rig.Image.links Rig.host then begin
    Compiled.here ();
    let before = Rune.evaluations () in
    let y = Rune.jit' f x in
    equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
    equal bits_t (bits (Nx.add (Nx.mul x x) x)) (bits y)
  end
  else
    raises_match (Exn.invalid_arg ~sub:"where rig links no host code")
      (fun () -> Rune.footprint Nx.Ptree.(tensor @-> returns tensor) f x)

(* A reshape on the host of the value the GPU computes on compiles on every
   host, as {!detour} does: a view makes no kernel, so nothing runs on the host
   where rig links no host code for it. *)
let host_view () =
  let _, (module S : Nx.Devices) = on_gpu () in
  let x = Nx.create Nx.float32 [| 2; 3 |] [| 1.5; -2.; 3.25; 0.5; 4.; -1. |] in
  let f x =
    let y = Nx.place S.on (Nx.reshape [| 3; 2 |] x) in
    Nx.place Nx.Host.on (Nx.add (Nx.mul y y) y)
  in
  let before = Rune.evaluations () in
  let y = Rune.jit' f x in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  let x = Nx.reshape [| 3; 2 |] x in
  equal bits_t (bits (Nx.add (Nx.mul x x) x)) (bits y)

(* A sum on a software device beside the GPU compiles where rig links host code
   for it. Where it links none, as on ppc64le, the compiler declines the program
   and its set has no kernels to evaluate it, so the call raises naming the
   decline. *)
let software_sum () =
  let gpu, _ = on_gpu () in
  let mem = Result.get_ok (Rig.software "rune-jit-gpu-sum") in
  let (module S) = Nx.devices [ gpu; mem ] in
  let x =
    Nx.place
      (Nx.Placement.device S.v mem)
      (Nx.create Nx.float32 [| 3 |] [| 1.5; -2.; 3.25 |])
  in
  let f x = Nx.add x x in
  if Rig.Image.links mem then begin
    Compiled.here ~on:mem ();
    let before = Rune.evaluations () in
    ignore (Rune.jit' f x);
    equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before)
  end
  else
    raises_match (Exn.invalid_arg ~sub:"the compiler declines this program")
      (fun () -> Rune.jit' f x)

(* Several targets

   A program over the GPU beside a software device compiles, each device running
   kernels of its own target, and gives the placements the same function gives
   eagerly over two software devices, an exact function's bits and another's
   values within rune.mli's classes. The devices of the first device's
   architecture compute a value whole on several devices and the others
   receive copies, so its replicas are equal bit for bit, whichever device
   comes first. *)

let f32 = Nx.float32

(* A placement: whole on each device, cut along an axis, whole on the [k]th
   device, or, over a 2 x 2 mesh, cut along axis [0] over its first axis and
   whole along its second, or along both, axis [0] over the mesh's first axis
   or its second. *)
type cut = On | Split of int | Dev of int | Rows | Grid of bool

(* A set, and the mesh over it where it has four devices. *)
type 'd set = { s : 'd Nx.Devices.t; mesh : 'd Nx.Mesh.t option }

let set_of (type d) (s : d Nx.Devices.t) =
  let mesh =
    if List.length (Nx.Devices.to_list s) = 4 then
      Some (Nx.Mesh.v s [ ("x", 2); ("y", 2) ])
    else None
  in
  { s; mesh }

let at set = function
  | On -> Nx.Placement.on set.s
  | Split axis -> Nx.Placement.split ~axis set.s
  | Dev k -> Nx.Placement.device set.s (List.nth (Nx.Devices.to_list set.s) k)
  | Rows -> Nx.Placement.mesh (Option.get set.mesh) [ (0, [ "x" ]) ]
  | Grid a ->
      let x, y = if a then ("x", "y") else ("y", "x") in
      Nx.Placement.mesh (Option.get set.mesh) [ (0, [ x ]); (1, [ y ]) ]

(* A value of [shape] on the host, of elements in [-1, 1] that depend on [seed]
   and their index. *)
let value ?(seed = 0) shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun i -> sin (float_of_int ((seed * 7919) + i + 1))))

let host x = Nx.place Nx.Host.on x
let placement () = Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal

(* [γ(k)] at [float32]. *)
let gamma k =
  let u = ldexp 1. (-24) in
  let k = float_of_int k in
  k *. u /. (1. -. (k *. u))

(* [γ(k, 2u)] at [float32], a contraction's bound ({!Nx.contract}). *)
let product k =
  let v = ldexp 1. (-23) in
  let k = float_of_int k in
  k *. v /. (1. -. (k *. v))

(* [jit] within [bound] of [eager] elementwise, NaN where it is NaN. *)
let within ~bound eager jit =
  let e = Nx.to_array (Nx.cast Nx.float64 (host eager)) in
  let j = Nx.to_array (Nx.cast Nx.float64 (host jit)) in
  let b = Nx.to_array (Nx.cast Nx.float64 (host bound)) in
  Array.iteri
    (fun i ei ->
      if Float.is_nan ei then equal ~msg:"NaN" bool true (Float.is_nan j.(i))
      else
        below
          ~msg:(fun () -> Printf.sprintf "distance at %d" i)
          ~than:(b.(i) +. Float.min_float)
          (Float.abs (j.(i) -. ei)))
    e

(* A function of two values, its arguments on the host with their placements,
   its result's placement, and how its compiled result compares with eager's:
   [close x y eager jit]. *)
type case = {
  name : string;
  f : 'd. (float, Nx.float32_elt, 'd) Nx.t -> (float, Nx.float32_elt, 'd) Nx.t ->
      (float, Nx.float32_elt, 'd) Nx.t;
  x : (float, Nx.float32_elt, Nx.host) Nx.t * cut;
  y : (float, Nx.float32_elt, Nx.host) Nx.t * cut;
  result : cut;
  close :
    (float, Nx.float32_elt, Nx.host) Nx.t ->
    (float, Nx.float32_elt, Nx.host) Nx.t ->
    (float, Nx.float32_elt, Nx.host) Nx.t ->
    (float, Nx.float32_elt, Nx.host) Nx.t ->
    unit;
}

let exact _ _ e j = equal bits_t (bits e) (bits j)

(* A value whose magnitudes span twenty binades, so that two orders of
   addition round apart. *)
let spread shape =
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create f32 shape
    (Array.init n (fun i -> ldexp (sin (float_of_int (i + 1))) (i * 7 mod 20)))

let mass x = Nx.abs (Nx.cast Nx.float64 x)

(* [tanh (3 x)]: on the GPU and eagerly each within 18 ulps of the correctly
   rounded result, an ulp at most [2 u] of it, so within [72 u] of each other,
   relatively, and [73 u] of eager's result. *)
let tanh x = Nx.tanh (Nx.mul_s x 3.)
let tanh_err = 73. *. ldexp 1. (-24)

let cases =
  let add_to carry row = (Nx.add carry row, Nx.zeros_like row) in
  let row_of xs = Nx.zeros_like (Nx.sum ~axes:[ 0 ] xs) in
  let stops_at limit x =
    Rune.iterate' ~max:3
      ~until:(fun c -> Nx.greater_equal_s (Nx.sum c) limit)
      (Nx.add x) (Nx.zeros_like x)
  in
  [
    {
      name = "elementwise over a cut and a whole value";
      f = (fun x y -> Nx.maximum (Nx.mul x y) (Nx.sub x (Nx.neg y)));
      x = (value [| 8; 3 |], Split 0);
      y = (value ~seed:1 [| 8; 3 |], On);
      result = Split 0;
      close = exact;
    };
    {
      name = "elementwise over whole values";
      f = (fun x y -> Nx.maximum (Nx.mul x y) (Nx.sub x (Nx.neg y)));
      x = (value [| 8; 3 |], On);
      y = (value ~seed:1 [| 8; 3 |], On);
      result = On;
      close = exact;
    };
    {
      name = "a tanh of a whole value";
      f = (fun x _ -> tanh x);
      x = (value [| 1024 |], On);
      y = (value ~seed:1 [| 1 |], On);
      result = On;
      close = (fun _ _ e j -> within ~bound:(Nx.mul_s (mass e) tanh_err) e j);
    };
    {
      name = "a sum over the cut axis";
      f = (fun x _ -> Nx.sum ~axes:[ 0 ] x);
      x = (spread [| 9; 7 |], Split 0);
      y = (value ~seed:1 [| 1 |], On);
      result = On;
      close =
        (fun x _ e j ->
          within ~bound:(Nx.mul_s (Nx.sum ~axes:[ 0 ] (mass x)) (2. *. gamma 9))
            e j);
    };
    {
      name = "a matrix product cut along its contracted axis";
      f = Nx.matmul;
      x = (value [| 5; 6 |], Split 1);
      y = (value ~seed:1 [| 6; 3 |], Split 0);
      result = On;
      close =
        (fun x y e j ->
          within
            ~bound:(Nx.mul_s (Nx.matmul (mass x) (mass y)) (2. *. product 7))
            e j);
    };
    {
      name = "a scan over cut rows whose first value the program makes";
      f = (fun xs _ -> fst (Rune.scan' add_to ~init:(row_of xs) xs));
      x = (value [| 3; 8 |], Split 1);
      y = (value ~seed:1 [| 1 |], On);
      result = Split 0;
      close = exact;
    };
    {
      name = "a scan's outputs the program makes, on a device apart";
      f = (fun _ xs -> snd (Rune.scan' add_to ~init:(row_of xs) xs));
      x = (value ~seed:1 [| 1 |], Dev 0);
      y = (value [| 3; 8 |], Dev 1);
      result = Dev 1;
      close = exact;
    };
    {
      name = "a scan of no rows over cut rows";
      f = (fun xs _ -> fst (Rune.scan' add_to ~init:(row_of xs) xs));
      x = (value [| 0; 8 |], Split 1);
      y = (value ~seed:1 [| 1 |], On);
      result = Split 0;
      close = exact;
    };
    {
      name = "an iterate over a cut value whose first value the program makes";
      f = (fun x _ -> stops_at 16. x);
      x = (Nx.ones f32 [| 8 |], Split 0);
      y = (value ~seed:1 [| 1 |], On);
      result = Split 0;
      close = exact;
    };
    {
      name = "an iterate of no steps on a device apart";
      f = (fun _ y -> stops_at (-1.) y);
      x = (value ~seed:1 [| 1 |], Dev 0);
      y = (Nx.ones f32 [| 8 |], Dev 1);
      result = Dev 1;
      close = exact;
    };
    {
      (* As test_jit_devices.ml's gradient: [g = xᵀ (1 - t²)] for
         [t = tanh (x w)]. *)
      name = "the gradient of a loss over a cut batch";
      f = (fun x w -> Rune.grad' (fun w -> Nx.sum (Nx.tanh (Nx.matmul x w))) w);
      x = (value [| 6; 4 |], Split 0);
      y = (value ~seed:1 [| 4; 3 |], On);
      result = On;
      close =
        (fun x w e j ->
          let ax = mass x and u = ldexp 1. (-24) in
          let term =
            Nx.add_s
              (Nx.mul_s (Nx.matmul ax (mass w)) (2. *. product 5))
              ((38. *. u) +. product 7)
          in
          let bound = Nx.mul_s (Nx.matmul (Nx.transpose ax) term) 2. in
          within ~bound e j);
    };
  ]

(* Each device's piece of [y], on the host, and its window. *)
let pieces y =
  let s = Nx.Placement.devices (Nx.placement y) in
  let windows = Nx.Prim.pieces (Nx.placement y) (Nx.shape y) in
  Array.mapi
    (fun j a -> (bits (host (Nx.Repr.of_array s a)), snd windows.(j)))
    (Iarray.to_array (Nx.Repr.shards ~by:"test" y))

(* Over a 2 x 2 mesh: a value cut along its first axis over the mesh's first
   axis, which its second repeats, so that each window lies on two devices and
   each fold over that axis closes in two groups. *)
let mesh_cases =
  (* The terms [t] of a sum or a cumulative sum of [n] of [tanh (3 x)]: within
     [(73 u + 2 γ(n)) Σ|t|] of eager's. *)
  let folded fold n x _ e j =
    let terms = Nx.abs (Nx.cast Nx.float64 (tanh x)) in
    within ~bound:(Nx.mul_s (fold terms) (tanh_err +. (2. *. gamma n))) e j
  in
  [
    {
      name = "a tanh of rows";
      f = (fun x _ -> tanh x);
      x = (value [| 256; 4 |], Rows);
      y = (value ~seed:1 [| 1 |], On);
      result = Rows;
      close = (fun _ _ e j -> within ~bound:(Nx.mul_s (mass e) tanh_err) e j);
    };
    {
      name = "a sum over the rows";
      f = (fun x _ -> Nx.sum ~axes:[ 0 ] (tanh x));
      x = (value [| 64; 7 |], Rows);
      y = (value ~seed:1 [| 1 |], On);
      result = On;
      close = folded (Nx.sum ~axes:[ 0 ]) 64;
    };
    {
      (* The positions of the column extremes, distinct values, as floats. *)
      name = "the positions of the extremes over the rows";
      f = (fun x _ -> Nx.cast f32 (Nx.argmax ~axis:0 (Nx.mul_s x 3.)));
      x = (value [| 64; 5 |], Rows);
      y = (value ~seed:1 [| 1 |], On);
      result = On;
      close = exact;
    };
    {
      name = "a cumulative sum along the rows";
      f = (fun x _ -> Nx.cumsum ~axis:0 (tanh x));
      x = (value [| 64; 3 |], Rows);
      y = (value ~seed:1 [| 1 |], On);
      result = Rows;
      close = folded (Nx.cumsum ~axis:0) 64;
    };
  ]

(* [c] compiled over [mixed] against [c] applied eagerly over [memory]. Devices
   that hold one window of the result hold one piece, bit for bit. *)
let check (type d e) (mixed : d set) (memory : e set) c =
  let (x, cx), (y, cy) = (c.x, c.y) in
  let eager = c.f (Nx.place (at memory cx) x) (Nx.place (at memory cy) y) in
  equal ~msg:"eager's placement" (placement ()) (at memory c.result)
    (Nx.placement eager);
  let f = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) c.f in
  let before = Rune.evaluations () in
  let jit = f (Nx.place (at mixed cx) x) (Nx.place (at mixed cy) y) in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  equal ~msg:"placement" (placement ()) (at mixed c.result) (Nx.placement jit);
  c.close x y (host eager) (host jit);
  let ps = pieces jit
  and devices = Array.of_list (Nx.Devices.to_list mixed.s) in
  Array.iteri
    (fun j (b, w) ->
      match Array.find_index (fun (_, w') -> w' = w) ps with
      | Some i when i < j ->
          equal
            ~msg:("the replica on " ^ Rig.name devices.(j))
            bits_t (fst ps.(i)) b
      | _ -> ())
    ps

(* A software device, skipping the running test where rig links no host code for
   it: a program that computes there declines, and the GPU's set has no kernels
   to evaluate it. *)
let memory k =
  let m = Result.get_ok (Rig.software ("rune-jit-gpu-" ^ k)) in
  Compiled.here ~on:m ();
  m

(* The sets the laws run over: the GPU and software devices, in an order that
   puts the GPU at [first], and as many software devices. *)
let sets =
  Hashtbl.create 4

let mixed_sets ~devices ~first =
  let gpu, _ = on_gpu () in
  match Hashtbl.find_opt sets (devices, first) with
  | Some s -> s
  | None ->
      let ms = List.init devices (fun k -> memory (string_of_int k)) in
      let others = List.tl ms in
      let mixed =
        List.filteri (fun k _ -> k < first) others
        @ [ gpu ]
        @ List.filteri (fun k _ -> k >= first) others
      in
      let s = (Nx.devices mixed, Nx.devices ms) in
      Hashtbl.replace sets (devices, first) s;
      s

let over ~devices ~first c () =
  let mixed, eager = mixed_sets ~devices ~first in
  let (module S : Nx.Devices) = mixed and (module M : Nx.Devices) = eager in
  check (set_of S.v) (set_of M.v) c

(* A law over a set of a GPU beside a software device, or over the set's
   software devices alone. *)
type law = { law : 'd. 'd set -> unit }

(* [l] over the GPU beside a software device, the GPU first and second. *)
let on_mixed { law } =
  List.iter
    (fun first ->
      let mixed, _ = mixed_sets ~devices:2 ~first in
      let (module S : Nx.Devices) = mixed in
      law (set_of S.v))
    [ 0; 1 ]

let no_call_evaluated f =
  let before = Rune.evaluations () in
  let r = f () in
  equal ~msg:"no call evaluated" int 0 (Rune.evaluations () - before);
  r

(* Pieces of a cut argument on devices of two targets keep their own starts.
   Over the GPU beside a software device, a value of 6 floats cut in two puts a
   copy on the GPU, which starts on 16 bytes, and a view 12 bytes into the host
   value on the software device. Donated, the GPU's piece lends its memory to
   the result, so the first call allocates nothing there. *)
let two_targets_lend () =
  let gpu, _ = on_gpu () in
  let mixed, _ = mixed_sets ~devices:2 ~first:0 in
  let (module S : Nx.Devices) = mixed in
  let x =
    Nx.place (S.split ~axis:0)
      (Nx.create Nx.float32 [| 6 |] (Array.init 6 Float.of_int))
  in
  let bytes =
    Rune.footprint
      Nx.Ptree.(tensor @-> returns tensor)
      (fun x -> Nx.mul_s x 2.)
      (Nx.donate x)
  in
  let on_gpu =
    List.fold_left
      (fun n (d, b) -> if Rig.equal d gpu then n + b else n)
      0 bytes
  in
  equal ~msg:"bytes on the GPU" int 0 on_gpu

(* An emission over a GPU beside a software device compiles and is offered once,
   with eager's bits. *)
let emission set =
  let x = value [| 4 |] in
  let p = Rune.Probe.make Nx.Ptree.tensor in
  let f x =
    Rune.Probe.emit p (Nx.mul x x);
    Nx.add x x
  in
  let placed = Nx.place (at set (Split 0)) x in
  let r, offers =
    no_call_evaluated (fun () ->
        Rune.Probe.collect p (fun () -> Rune.jit' f placed))
  in
  (match r with
  | Ok y -> equal bits_t (bits (Nx.add x x)) (bits (host y))
  | Error (e, bt) -> Printexc.raise_with_backtrace e bt);
  match offers with
  | [ o ] ->
      (* An offer holds its emits as rows. *)
      equal bits_t (bits (Nx.stack ~axis:0 [ Nx.mul x x ])) (bits (host o))
  | _ -> failf "%d offers" (List.length offers)

(* Constructs compiled over a GPU beside software devices give what the same
   function gives eagerly over software devices of the same number. *)

type 'a agrees = { agree : 'd. 'd set -> jit:bool -> 'a }

let agreeing ?(devices = 2) { agree } t =
  List.iter
    (fun first ->
      let mixed, eager = mixed_sets ~devices ~first in
      let (module S : Nx.Devices) = mixed
      and (module M : Nx.Devices) = eager in
      equal t (agree (set_of M.v) ~jit:false) (agree (set_of S.v) ~jit:true))
    [ 0; 1 ]

let codes_text y = bits (host y)

let compiled_or_eager ~jit f x y =
  let s = Nx.Ptree.(tensor @-> tensor @-> returns tensor) in
  if jit then no_call_evaluated (fun () -> Rune.jit s f x y) else f x y

(* The outcome of [f]: its bits at a wait, or a failure at the wait. *)
let waited f =
  match f () with
  | y -> ( match host y with h -> Ok (bits h) | exception Failure s -> Error s)
  | exception Failure s -> Error s

let outcome_t = Testable.(result bits_t string)

(* A check fails as eagerly, its flags and data wherever they lie. *)
let check_fails ?devices ~flags ~data shape falses () =
  agreeing ?devices
    {
      agree =
        (fun set ~jit ->
          let n = Array.fold_left ( * ) 1 shape in
          let ok =
            Nx.place (at set flags)
              (Nx.create Nx.bool shape
                 (Array.init n (fun i -> not (List.mem i falses))))
          in
          let d = Nx.place (at set data) (value shape) in
          let fail idx v =
            let i =
              String.concat "," (Array.to_list (Array.map string_of_int idx))
            in
            Failure (Printf.sprintf "%s: %h" i (Nx.item [] (host v)))
          in
          let f ok d =
            Nx.check Nx.Ptree.tensor ok d fail;
            Nx.add d d
          in
          waited (fun () -> compiled_or_eager ~jit f ok d));
    }
    outcome_t

(* Exact functions' values under custom rules and remats, and their additions
   to a total, as eagerly. *)
let eight set =
  let x = Nx.create f32 [| 8 |] (Array.init 8 Float.of_int) in
  Nx.place (at set (Split 0)) x

let customs set ~jit =
  let x = eight set in
  let square =
    Rune.custom_vjp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
        (Nx.mul x x, fun ct -> Nx.mul_s (Nx.donate ct) 3.))
  in
  let s = Nx.Ptree.(tensor @-> returns tensor) in
  let g x _ = Nx.add (Rune.remat s square x) x in
  let d x _ =
    Rune.grad' (fun x -> Nx.sum (Rune.remat s square x)) x
  in
  (codes_text (compiled_or_eager ~jit g x x),
   codes_text (compiled_or_eager ~jit d x x))

let total set ~jit =
  let x = eight set in
  let t = Rune.Total.make () in
  let f x =
    Rune.Total.add t (Nx.mul x x);
    x
  in
  let a, e =
    Rune.Total.collect t ~init:(Nx.zeros_like x) (fun () ->
        if jit then no_call_evaluated (fun () -> Rune.jit' f x) else f x)
  in
  (codes_text a, codes_text e)

(* A switch compiles over a GPU beside software devices: its index on any
   device or whole on each, its branch's value and placement as eagerly
   over software devices, an index out of range failing at a wait. *)
let waited_any f =
  match f () with
  | y -> (
      match host y with
      | h -> Ok (bits h)
      | exception (Failure s | Invalid_argument s) -> Error s)
  | exception (Failure s | Invalid_argument s) -> Error s

let switch_agrees ?devices ~cut:c ~index:ic ~taken shape () =
  agreeing ?devices
    {
      agree =
        (fun set ~jit ->
          let x = Nx.place (at set c) (value shape) in
          let i = Nx.place (at set ic) (Nx.scalar Nx.int32 taken) in
          let f i x =
            Rune.switch Nx.Ptree.tensor i
              [ (fun () -> Nx.neg x); (fun () -> Nx.mul_s x 2.) ]
          in
          waited_any (fun () -> compiled_or_eager ~jit f i x));
    }
    outcome_t

(* A scan holding a switch and a nested switch agree with eager. *)
let switch_scan set ~jit =
  let start = Nx.create f32 [| 6 |] (Array.init 6 Float.of_int) in
  let x = Nx.place (at set (Split 0)) start in
  let xs = Nx.place (at set (Split 1)) (value ~seed:1 [| 3; 6 |]) in
  let i0 = Nx.place (at set On) (Nx.scalar Nx.int32 1l) in
  let step (i, c) r =
    let c' =
      Rune.switch Nx.Ptree.tensor i
        [ (fun () -> Nx.add c r); (fun () -> Nx.mul c r) ]
    in
    ((Nx.sub (Nx.scalar_like i 1l) i, c'), c')
  in
  let f x xs =
    let (_, c), ys =
      Rune.scan Nx.Ptree.(pair tensor tensor) Nx.Ptree.tensor
        Nx.Ptree.tensor step ~init:(i0, x) xs
    in
    Nx.add c (Rune.switch Nx.Ptree.tensor i0
                [ (fun () -> Nx.sum ys ~axes:[ 0 ]); (fun () -> c) ])
  in
  (codes_text (compiled_or_eager ~jit f x xs), ())

(* A declined program over a GPU beside a software device raises at the call,
   naming the decline. *)
let declined set =
  let xs = Nx.place (at set (Split 0)) (value [| 3; 2 |]) in
  let f xs =
    let init = Nx.sum ~axes:[ 0 ] xs in
    fst (Rune.scan' (fun c x -> (Nx.add c x, x)) ~init xs)
  in
  raises_match
    (Exn.invalid_arg ~sub:"the compiler declines this program")
    (fun () -> Rune.jit' f xs)

(* [split k]'s second key under jit at the GPU's set. A GPU set has no
   kernels, so a key there derives only in a program. *)
type second =
  | Second : 'd Nx.Placement.t * ('d Nx.Rng.key -> 'd Nx.Rng.key) -> second

let second =
  lazy
    (let _, (module S) = on_gpu () in
     Second
       ( S.on,
         Rune.jit
           Nx.Ptree.(Nx.Rng.ptree @-> returns Nx.Rng.ptree)
           (fun k -> (Nx.Rng.split k).(1)) ))

let words k = Nx.to_array (Nx.Rng.to_tensor (Nx.Rng.place Nx.Host.on k))

let law_split seed =
  let (Second (p, f)) = Lazy.force second in
  let k = Nx.Rng.key seed in
  equal
    (Testable.array Testable.int32)
    (words (Nx.Rng.split k).(1))
    (words (f (Nx.Rng.place p k)))

(* Matrix units

   A compiled contraction of bfloat16 or float16 operands into float32 holds
   {!Nx.contract}'s bound, [γ(K + 1, 2u) (|init| + Σ|a||b|)], on the matrix
   units the compiler takes for it too. Each row is [c] then [K - 1] equal
   terms [t] against ones, with [t] just under [2^j 2u c] for [j] from [1] to
   [13], up to float16's unit in the last place at [c], and just under one and
   two of float32's. A unit whose sum keeps float32's width errs by less than
   one of its units per addition, so it meets the bound even where it
   truncates, as the rows with [t] near [u c] press it to. A narrower sum, or
   one that drops a term, loses about [t] per addition from [j = 1], twice the
   bound or more: a float16 accumulator errs by 2 to 1700 times it on these
   rows. *)

let units_k = 2880

(* The terms of each row, as multiples of [u c]: fifteen, and the first again,
   so that the rows fill a tensor core's tile of sixteen, which takes no
   product of fifteen rows. *)
let unit_terms =
  let terms =
    (255. /. 256.) :: (255. /. 128.)
    :: List.init 13 (fun j -> 255. /. 256. *. ldexp 1. (j + 2))
  in
  terms @ [ List.hd terms ]

let unit_case (type b) (dt : (float, b) Nx.dtype) c () =
  let _, (module S) = on_gpu () in
  let u = ldexp 1. (-24) in
  let ts = Array.of_list (List.map (fun m -> m *. u *. c) unit_terms) in
  let rows = Array.length ts and cols = 64 in
  let a =
    Nx.init Nx.float32 [| rows; units_k |] (fun i ->
        if i.(1) = 0 then c else ts.(i.(0)))
  in
  equal ~msg:"the terms are exact in the operands' dtype"
    (Testable.array float_exact) (Nx.to_array a)
    (Nx.to_array (Nx.cast Nx.float32 (Nx.cast dt a)));
  let a = Nx.place S.on (Nx.cast dt a) in
  let b = Nx.place S.on (Nx.ones dt [| units_k; cols |]) in
  let p = Nx.Pattern.v "i j, j k -> i k | j" in
  let f a b = Nx.contract Nx.float32 p a b in
  let jit = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) f a b in
  let n = float_of_int (units_k + 1) and v = 2. *. u in
  let g = n *. v /. (1. -. (n *. v)) in
  Array.iteri
    (fun i y ->
      let t = ts.(i / cols) in
      let exact = c +. (float_of_int (units_k - 1) *. t) in
      below
        ~msg:(fun () ->
          Printf.sprintf "row %d, terms %h, column %d" (i / cols) t (i mod cols))
        ~than:(g *. exact)
        (Float.abs (y -. exact)))
    (Nx.to_array (host jit))

let unit_cases =
  [
    test "bfloat16 into float32" (unit_case Nx.bfloat16 1.);
    test "float16 into float32" (unit_case Nx.float16 2048.);
  ]

(* A product of narrow floats: a [m; k] by [k; n] Nx.matmul compiled on the
   GPU, against the product of the same values computed on the host in
   float64, whose own error is 2^-29 of the bound's. {!Nx.contract}'s bound
   for [k] products summed at float32 is [γ(k + 1, 2u) Σ|a b|]; the result
   then rounds once into its dtype, by a relative [u] of that dtype or, below
   its least normal, half its least subnormal. A GPU's tensor cores take
   extents that 16 divides and refuse the others. *)

type narrow = Narrow : (float, 's) Nx.dtype * float * float -> narrow

let narrows =
  [
    Narrow (Nx.float16, 0x1p-11, 0x1p-25);
    Narrow (Nx.bfloat16, 0x1p-8, 0x1p-134);
  ]

let pp_product ppf (Narrow (dt, _, _), (m, k, n), seed) =
  Format.fprintf ppf "%a [%d; %d] by [%d; %d], seed %d" Nx.Dtype.pp dt m k k n
    seed

let products_gen =
  let extent = Gen.of_list [ 0; 1; 7; 16; 17; 32; 48 ] in
  let tiled = Gen.of_list [ 16; 32; 48 ] in
  let shape =
    Gen.frequency
      [
        (1, Gen.triple extent extent extent); (1, Gen.triple tiled tiled tiled);
      ]
  in
  Gen.with_pp pp_product
    (Gen.triple (Gen.of_list narrows) shape (Gen.int_range 0 1_000_000))

(* Float32 products on a GPU's registers: extents of 64 and 128 on both output
   axes hold a thread's outputs 8 by 8 on a target that states no compute
   units, 4 by 4 on one whose units they leave short of threads, and unroll
   a sum of 52 by 4 either way; a sum of 13 is not unrolled. Blocked, 40
   columns of 256 rows leave 5 runs of 8 outputs, which the threads take
   padded; 40 rows of 512 columns leave 5 runs of rows, and a workgroup of
   16 threads. Each is an example, so that no draw leaves one out. *)
let blocked_products = [ (64, 52, 128); (128, 13, 64) ]

let padded_products = [ (256, 13, 40); (40, 13, 512) ]

let float32_products_gen =
  let outputs = Gen.of_list [ 1; 13; 64; 128 ] in
  let blocked = Gen.of_list [ 64; 128 ] in
  let shape =
    Gen.frequency
      [
        (1, Gen.triple outputs (Gen.of_list [ 1; 13; 64 ]) outputs);
        (2, Gen.triple blocked (Gen.of_list [ 13; 52 ]) blocked);
        (1, Gen.of_list padded_products);
      ]
  in
  Gen.with_pp pp_product
    (Gen.triple
       (Gen.constant (Narrow (Nx.float32, 0x1p-24, 0x1p-149)))
       shape (Gen.int_range 0 1_000_000))

let within_bound (Narrow (dt, u, tiny), (m, k, n), seed) =
  let _, (module S) = on_gpu () in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.cast dt (Nx.sub_s (Nx.mul_s x 4.) 2.)
  in
  let a = draw seed [| m; k |] and b = draw (seed + 1) [| k; n |] in
  let before = Rune.evaluations () in
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      Nx.matmul (Nx.place S.on a) (Nx.place S.on b)
  in
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before);
  let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
  let a = Nx.cast Nx.float64 a and b = Nx.cast Nx.float64 b in
  let exact = Nx.to_array (Nx.matmul a b) in
  let mass = Nx.to_array (Nx.matmul (Nx.abs a) (Nx.abs b)) in
  Array.iteri
    (fun i z ->
      let e = product (k + 1) *. mass.(i) in
      let bound = e +. (u *. (Float.abs z +. e)) +. tiny in
      below
        ~msg:(fun () ->
          Printf.sprintf "[%d; %d], exactly %h" (i / n) (i mod n) z)
        ~than:bound
        (Float.abs (y.(i) -. z)))
    exact

let product_law ((_, (m, k, n), _) as c) =
  cover "extents that 16 divides"
    (m > 0 && k > 0 && n > 0 && m mod 16 = 0 && k mod 16 = 0 && n mod 16 = 0);
  within_bound c

let float32_law ((_, (m, k, n), _) as c) =
  let blocked = m mod 64 = 0 && n mod 64 = 0 && m > 0 && n > 0 in
  cover "outputs that 64 divides, a sum that 4 divides" (blocked && k = 52);
  cover "outputs that 64 divides, a sum of 13" (blocked && k = 13);
  cover "columns padded to the blocked threads" ((m, k, n) = (256, 13, 40));
  cover "rows that leave a blocked workgroup 16 threads"
    ((m, k, n) = (40, 13, 512));
  within_bound c

(* A padded blocked product with a bias of each column, which its kernel adds
   to each output: within the bound of a sum of [k + 1] terms. 4096 rows by
   440 columns leave 28160 blocked threads, two workgroups of 128 on each of
   sm_89's 100 units. *)
let test_padded_bias () =
  let _, (module S) = on_gpu () in
  let m = 4096 and k = 52 and n = 440 in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.sub_s (Nx.mul_s x 4.) 2.
  in
  let a = draw 1 [| m; k |] and b = draw 2 [| k; n |] and c = draw 3 [| n |] in
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun a b c -> Nx.add (Nx.matmul a b) c)
      (Nx.place S.on a) (Nx.place S.on b) (Nx.place S.on c)
  in
  let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
  let d x = Nx.cast Nx.float64 x in
  let exact = Nx.to_array (Nx.add (Nx.matmul (d a) (d b)) (d c)) in
  let mass =
    Nx.to_array
      (Nx.add (Nx.matmul (Nx.abs (d a)) (Nx.abs (d b))) (Nx.abs (d c)))
  in
  let u = 0x1p-24 in
  Array.iteri
    (fun i z ->
      let e = product (k + 2) *. mass.(i) in
      below
        ~msg:(fun () -> Printf.sprintf "[%d; %d]" (i / n) (i mod n))
        ~than:(e +. (u *. (Float.abs z +. e)))
        (Float.abs (y.(i) -. z)))
    exact

(* A product by the transpose of a matrix stored [n; k], [outputs; inputs]
   as a checkpoint stores a linear layer's: both operands lie along the
   reduce, which the kernel splits between pairs of threads, adding their
   partials through shared memory, and its 440 columns pad to the threads
   across them. Within the bound of a sum of [k + 1] terms. *)
let test_transposed_product () =
  let _, (module S) = on_gpu () in
  let m = 4096 and k = 440 and n = 440 in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.sub_s (Nx.mul_s x 4.) 2.
  in
  let a = draw 1 [| m; k |] and w = draw 2 [| n; k |] in
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun a w -> Nx.matmul a (Nx.matrix_transpose w))
      (Nx.place S.on a) (Nx.place S.on w)
  in
  let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
  let d x = Nx.cast Nx.float64 x in
  let b = Nx.matrix_transpose (d w) in
  let exact = Nx.to_array (Nx.matmul (d a) b) in
  let mass = Nx.to_array (Nx.matmul (Nx.abs (d a)) (Nx.abs b)) in
  let u = 0x1p-24 in
  Array.iteri
    (fun i z ->
      let e = product (k + 1) *. mass.(i) in
      below
        ~msg:(fun () -> Printf.sprintf "[%d; %d]" (i / n) (i mod n))
        ~than:(e +. (u *. (Float.abs z +. e)))
        (Float.abs (y.(i) -. z)))
    exact

(* Sixteen products of [1] by [1; t; ...; t], [t = 255 2^-31] just under
   float32's [u], every value a bfloat16: rows of ones by columns of these
   terms, [32; 16] by [16; 32], extents a core takes. A sum that keeps
   float32's width rounds each addition of [t] to [1] at most to its unit in
   the last place, within [Nx.contract]'s bound. *)
let test_sixteen_terms () =
  let _, (module S) = on_gpu () in
  let k = 16 and n = 32 and t = 255. *. ldexp 1. (-31) in
  let a = Nx.ones Nx.bfloat16 [| n; k |] in
  let b =
    Nx.cast Nx.bfloat16
      (Nx.init Nx.float32 [| k; n |] (fun i -> if i.(0) = 0 then 1. else t))
  in
  equal ~msg:"the terms are bfloat16s" float_exact t
    (Nx.item [ 1; 0 ] (Nx.cast Nx.float32 b));
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (Nx.contract Nx.float32 (Nx.Pattern.v "i j, j k -> i k | j"))
      (Nx.place S.on a) (Nx.place S.on b)
  in
  let exact = 1. +. (float_of_int (k - 1) *. t) in
  Array.iteri
    (fun i y ->
      below
        ~msg:(fun () -> Printf.sprintf "[%d; %d]" (i / n) (i mod n))
        ~than:(product (k + 1) *. exact)
        (Float.abs (y -. exact)))
    (Nx.to_array (host y))

(* A dense attention layer's step, as an Earth-observation encoder trains it:
   projections into 4 heads, scores with a bias of each key and the bounds of
   the keys each query sees, none of which reads the heads, dropped
   probabilities, and the heads merged and projected. Its gradient is the
   host's eager one within float32's rounding: the upcasts of the scores' 64
   pixels by 4 heads by 256 queries by 256 keys take the 4 heads whole. *)
let dense_grad (module S : Nx.Devices) ~jit =
  let r = 64 and t = 256 and heads = 4 and dm = 64 in
  let draw i s = Nx.place S.on (Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s) in
  let x = draw 1 [| r; t; dm |] in
  let w i = draw i [| dm; dm |] in
  let bias = draw 6 [| r; t |] in
  let start = Nx.place S.on (Nx.zeros Nx.int32 [| r; t |]) in
  let stop =
    Nx.place S.on (Nx.full Nx.int32 [| r; t |] (Int32.of_int (t - 1)))
  in
  let keep =
    Nx.place S.on
      (Nx.cast Nx.float32
         (Nx.greater_s
            (Nx.Rng.uniform ~key:(Nx.Rng.key 7) Nx.float32 [| r; heads; t; t |])
            0.1))
  in
  let col =
    Nx.place S.on (Nx.reshape [| 1; 1; 1; t |] (Nx.arange Nx.int32 0 t 1))
  in
  let split w x =
    Nx.swapaxes 1 2 (Nx.reshape [| r; t; heads; dm / heads |] (Nx.matmul x w))
  in
  let loss (x, (wq, wk, wv, wo)) =
    let q = split wq x and k = split wk x and v = split wv x in
    let s =
      Nx.contract Nx.float32 (Nx.Pattern.v "r h q d, r h k d -> r h q k | d") q k
    in
    let s = Nx.add (Nx.mul_s s 0.25) (Nx.reshape [| r; 1; 1; t |] bias) in
    let bound b = Nx.reshape [| r; 1; t; 1 |] b in
    let visible =
      Nx.logical_and (Nx.greater_equal col (bound start)) (Nx.less col (bound stop))
    in
    let p = Nx.mul (Nx.softmax ~where:visible s) keep in
    let o =
      Nx.contract Nx.float32 (Nx.Pattern.v "r h q k, r h k d -> r h q d | k") p v
    in
    Nx.sum (Nx.matmul (Nx.reshape [| r; t; dm |] (Nx.swapaxes 1 2 o)) wo)
  in
  let w4 = Nx.Ptree.(quad tensor tensor tensor tensor) in
  let p = Nx.Ptree.(pair tensor w4) in
  let g = Rune.grad p loss in
  let g = if jit then Rune.jit Nx.Ptree.(p @-> returns p) g else g in
  let gx, (gq, _, _, _) = g (x, (w 2, w 3, w 4, w 5)) in
  (Nx.to_array (host gx), Nx.to_array (host gq))

let test_dense_grad () =
  let _, s = on_gpu () in
  let gx, gq = dense_grad s ~jit:true in
  let ex, eq = dense_grad (module Nx.Host) ~jit:false in
  let close name a e =
    let m = Array.fold_left (fun m v -> Float.max m (Float.abs v)) 0. e in
    let d = ref 0. in
    Array.iteri (fun i v -> d := Float.max !d (Float.abs (v -. e.(i)))) a;
    less ~msg:name error ~than:(1e-4 *. m) !d
  in
  close "x" gx ex;
  close "wq" gq eq

(* A scan whose step casts its float32 weights to bfloat16, as a training
   step of bfloat16 products does: the loop stores them once, narrow, and the
   products widen them where they read them, which keeps every value. [s]
   rows of [m] by [k] inputs, weights of [k] by [k], drawn on the host in
   [-1, 1). *)
let narrowed_case = (3, 32, 48)

let narrowed_inputs () =
  let s, m, k = narrowed_case in
  let draw seed shape =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 shape in
    Nx.sub_s (Nx.mul_s x 2.) 1.
  in
  (draw 1 [| k; k |], draw 2 [| s; m; k |])

let bf16_product x w =
  Nx.contract Nx.bfloat16
    (Nx.Pattern.v "n i, i o -> n o | i")
    (Nx.cast Nx.bfloat16 x) (Nx.cast Nx.bfloat16 w)

(* A step adding to [c] the gradient in [w] of two layers that share it, so
   that the forward pass and the input's gradient both read it. *)
let weights_step w c x =
  let loss w =
    let h = Nx.cast Nx.float32 (bf16_product x w) in
    Nx.sum (Nx.cast Nx.float32 (bf16_product h w))
  in
  let l, g = Rune.value_and_grad' loss w in
  (Nx.add c g, l)

(* Unoptimised, each kernel sums in order, so the scan's result is that of
   its steps compiled one at a time, where no loop stores the weights. *)
let test_narrowed_exact () =
  let _, (module S) = on_gpu () in
  let w, xs = narrowed_inputs () in
  let s, _, k = narrowed_case in
  let on x = Nx.place S.on x in
  let scan =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor tensor))
      (fun w xs -> Rune.scan' (weights_step w) ~init:(Nx.zeros_like w) xs)
  in
  let step =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns (pair tensor tensor))
      weights_step
  in
  Tolk.Setting.context [ B (Tolk.Setting.noopt, true) ] (fun () ->
      let c, ls = scan (on w) (on xs) in
      let c', ls' =
        List.fold_left
          (fun (c, ls) i ->
            let c, l = step (on w) c (on (Nx.get [ i ] xs)) in
            (c, host l :: ls))
          (on (Nx.zeros Nx.float32 [| k; k |]), [])
          (List.init s Fun.id)
      in
      equal ~msg:"the gradients" bits_t (bits (host c')) (bits (host c));
      equal ~msg:"the losses" bits_t
        (bits (Nx.stack (List.rev ls')))
        (bits (host ls)))

(* The K of [d]'s tensor core of bfloat16 products summed in float32. *)
let bfloat16_core_k d =
  let takes (c : Tolk.Tc.t) =
    Tolk.Dtype.(equal c.Tolk.Tc.dtype_in Bfloat16 && equal c.dtype_out Float32)
  in
  let cores = (Tolk_engine.renderer d).Tolk.Renderer.tensor_cores in
  match List.find_opt takes cores with
  | None -> skip ~reason:"no bfloat16 tensor core" ()
  | Some c ->
      let _, _, k = Tolk.Tc.dims c in
      k

(* A sum a tensor core pads computes the bits of its operands with zeros
   appended after their producers: [contract (f x) w] summed over 436 terms,
   which the core pads to [k'], the next multiple of its K (448 for CUDA's
   m16n8k16, 440 for Metal's 8 by 8 by 8), against the same contraction over
   [concat [f x; 0]] and [concat [w; 0]] of [k'] terms, which it takes as they
   are. [f x = bfloat16 (2 log x + 1)] is [-inf] at [0], so a padded step that
   multiplied [f 0] by [0] would sum a NaN. *)
let test_padded_appended () =
  let d, (module S) = on_gpu () in
  let rows, k, n = (256, 436, 440) in
  let core_k = bfloat16_core_k d in
  let k' = (k + core_k - 1) / core_k * core_k in
  if k' = k then skip ~reason:"the core's K divides 436" ();
  let p = Nx.Pattern.v "n i, i o -> n o | i" in
  let x = Nx.add_s (Nx.abs (value ~seed:1 [| rows; k |])) 0.5
  and w = Nx.cast Nx.bfloat16 (value ~seed:2 [| k; n |]) in
  let za = Nx.zeros Nx.bfloat16 [| rows; k' - k |]
  and zb = Nx.zeros Nx.bfloat16 [| k' - k; n |] in
  let f x = Nx.cast Nx.bfloat16 (Nx.add_s (Nx.mul_s (Nx.log x) 2.) 1.) in
  let on x = Nx.place S.on x in
  let padded =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun x w -> Nx.contract Nx.float32 p (f x) w)
  in
  let appended =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
      (fun x w za zb ->
        Nx.contract Nx.float32 p
          (Nx.concatenate ~axis:1 [ f x; za ])
          (Nx.concatenate ~axis:0 [ w; zb ]))
  in
  let y = host (padded (on x) (on w)) in
  equal ~msg:"finite" Testable.bool false
    (Nx.item [] (Nx.any (Nx.isnan y)));
  equal bits_t (bits (host (appended (on x) (on w) (on za) (on zb)))) (bits y)

(* A product whose N is one tile of the core, 8 columns on CUDA, computes
   eager's bits: the staged core's pad of N has no axis to pad there and
   leaves the core unstaged. So does one whose M and N the staged tile pads:
   110 rows, 7 of CUDA's tiles of 16, to 8, and 440 columns, 55 tiles of 8,
   to 56, and the same product's transpose, whose N alone pads. Its values
   are halves, so that every product and partial sum is exact in float32,
   in any order: [[128; 64] by [64; 8]] in bfloat16 and float16, 93 rows by
   16 by 8 with the output transposed, and 110 by 64 by 440 and 440 by 64 by
   110. *)
let test_one_tile_of_n () =
  let _, (module S) = on_gpu () in
  let st = Random.State.make [| 11 |] in
  let halves shape =
    let n = Array.fold_left ( * ) 1 shape in
    Nx.create f32 shape
      (Array.init n (fun _ -> Float.of_int (Random.State.int st 17 - 8) /. 2.))
  in
  let on x = Nx.place S.on x in
  let case (Nx.Dtype.Any dt) pattern (m, k, n) =
    let p = Nx.Pattern.v pattern in
    let a = Nx.cast dt (halves [| m; k |])
    and w = Nx.cast dt (halves [| k; n |]) in
    let prod a w = Nx.contract f32 p a w in
    let f = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) prod in
    equal
      ~msg:(Printf.sprintf "%s %d by %d by %d" pattern m k n)
      bits_t
      (bits (prod a w))
      (bits (host (f (on a) (on w))))
  in
  case (Any Nx.bfloat16) "n i, i o -> n o | i" (128, 64, 8);
  case (Any Nx.float16) "n i, i o -> n o | i" (128, 64, 8);
  case (Any Nx.bfloat16) "n i, i o -> o n | i" (93, 16, 8);
  case (Any Nx.bfloat16) "n i, i o -> n o | i" (110, 64, 440);
  case (Any Nx.bfloat16) "n i, i o -> n o | i" (440, 64, 110)

(* Optimised, the scan's sum of its steps' products is within the bound of a
   sum of all their terms, in any order: tensor cores take the narrow
   weights. *)
let test_narrowed_bound () =
  let _, (module S) = on_gpu () in
  let w, xs = narrowed_inputs () in
  let s, _, k = narrowed_case in
  let step w c x =
    let p = Nx.Pattern.v "n i, i o -> n o | i" in
    let y =
      Nx.contract Nx.float32 p (Nx.cast Nx.bfloat16 x) (Nx.cast Nx.bfloat16 w)
    in
    (Nx.add c y, Nx.sum y)
  in
  let summed w xs =
    fst (Rune.scan' (step w) ~init:(Nx.zeros_like (Nx.get [ 0 ] xs)) xs)
  in
  let c =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      summed (Nx.place S.on w) (Nx.place S.on xs)
  in
  (* The steps' inputs summed in float64 first: their sum's rounding is far
     below the bound. *)
  let f x = Nx.cast Nx.float64 (Nx.cast Nx.bfloat16 x) in
  let rows g = Nx.sum ~axes:[ 0 ] (g (f xs)) in
  let exact = Nx.to_array (Nx.matmul (rows Fun.id) (f w)) in
  let mass = Nx.to_array (Nx.matmul (rows Nx.abs) (Nx.abs (f w))) in
  let c = Nx.to_array (Nx.cast Nx.float64 (host c)) in
  Array.iteri
    (fun i z ->
      below
        ~msg:(fun () -> string_of_int i)
        ~than:(product ((s * k) + 1) *. mass.(i))
        (Float.abs (c.(i) -. z)))
    exact

(* A projection of 16 by 256 rows into attention's 4 heads of 110, its output
   laid out by head: the upcasts take the heads whole and the width, which the
   same operands read, takes their second upcast, padded to its threads.
   Within the bound of a sum of [k] terms. *)
let test_heads_projection () =
  let _, (module S) = on_gpu () in
  let b = 16 and t = 256 and k = 52 and h = 4 and d = 110 in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.sub_s (Nx.mul_s x 4.) 2.
  in
  let x = draw 1 [| b; t; k |] and w = draw 2 [| k; h; d |] in
  let heads = Nx.Pattern.v "b t k, k h d -> b h t d | k" in
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (Nx.contract Nx.float32 heads)
      (Nx.place S.on x) (Nx.place S.on w)
  in
  let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
  let f x = Nx.cast Nx.float64 x in
  let exact = Nx.to_array (Nx.contract Nx.float64 heads (f x) (f w)) in
  let mass =
    Nx.to_array (Nx.contract Nx.float64 heads (Nx.abs (f x)) (Nx.abs (f w)))
  in
  let u = 0x1p-24 in
  Array.iteri
    (fun i z ->
      let e = product (k + 1) *. mass.(i) in
      below
        ~msg:(fun () -> string_of_int i)
        ~than:(e +. (u *. (Float.abs z +. e)))
        (Float.abs (y.(i) -. z)))
    exact

(* A projection of whisper's 1500 frames into 20 heads of 64, its weights
   stored [outputs; inputs] and its output laid out by head, plus a bias: the
   upcast by 4 leaves 375 runs of the frames, which pad to 376 to take their
   second upcast, and staged, to the staged tile's 128 rows. Within the bound
   of a sum of [k + 1] terms. *)
let test_padded_frames () =
  let _, (module S) = on_gpu () in
  let t = 1500 and k = 64 and h = 20 and d = 64 in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.sub_s (Nx.mul_s x 4.) 2.
  in
  let x = draw 1 [| t; k |] and w = draw 2 [| h; d; k |] in
  let c = draw 3 [| h; 1; d |] in
  let heads = Nx.Pattern.v "t k, h d k -> h t d | k" in
  let y =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun x w c -> Nx.contract Nx.float32 ~init:c heads x w)
      (Nx.place S.on x) (Nx.place S.on w) (Nx.place S.on c)
  in
  let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
  let f x = Nx.cast Nx.float64 x in
  let exact =
    Nx.to_array (Nx.contract Nx.float64 ~init:(f c) heads (f x) (f w))
  in
  let mass =
    Nx.to_array
      (Nx.contract Nx.float64 ~init:(Nx.abs (f c)) heads (Nx.abs (f x))
         (Nx.abs (f w)))
  in
  let u = 0x1p-24 in
  Array.iteri
    (fun i z ->
      let e = product (k + 2) *. mass.(i) in
      below
        ~msg:(fun () -> string_of_int i)
        ~than:(e +. (u *. (Float.abs z +. e)))
        (Float.abs (y.(i) -. z)))
    exact

(* A batch's projections into heads, and their merge, as kaun's
   [Attention.split] and [Attention.merge] lay them out, [[b; h; n; d]],
   over tokens that leave no padding-free blocked layout: 4 does not divide
   858, and 580's 145 runs of 4 are odd. The batch and the tokens are two
   axes of the kernel, which pads the tokens. Within the bound of a sum of
   [k + 1] terms. *)
let test_padded_tokens () =
  let _, (module S) = on_gpu () in
  let h = 4 and d = 64 in
  let draw seed s =
    let x = Nx.Rng.uniform ~key:(Nx.Rng.key seed) Nx.float32 s in
    Nx.sub_s (Nx.mul_s x 4.) 2.
  in
  let f x = Nx.cast Nx.float64 x in
  let u = 0x1p-24 in
  let check ~k pattern x w c =
    let y =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
        (fun x w c -> Nx.contract Nx.float32 ~init:c pattern x w)
        (Nx.place S.on x) (Nx.place S.on w) (Nx.place S.on c)
    in
    let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
    let exact =
      Nx.to_array (Nx.contract Nx.float64 ~init:(f c) pattern (f x) (f w))
    in
    let mass =
      Nx.to_array
        (Nx.contract Nx.float64 ~init:(Nx.abs (f c)) pattern (Nx.abs (f x))
           (Nx.abs (f w)))
    in
    Array.iteri
      (fun i z ->
        let e = product (k + 2) *. mass.(i) in
        below
          ~msg:(fun () -> string_of_int i)
          ~than:(e +. (u *. (Float.abs z +. e)))
          (Float.abs (y.(i) -. z)))
      exact
  in
  let split = Nx.Pattern.v "b n k, h d k -> b h n d | k" in
  let merge = Nx.Pattern.v "b h n d, o h d -> b n o | h d" in
  List.iter
    (fun n ->
      check ~k:64 split (draw 1 [| 16; n; 64 |]) (draw 2 [| h; d; 64 |])
        (draw 3 [| h; 1; d |]))
    [ 858; 580 ];
  check ~k:(h * d) merge
    (draw 4 [| 16; h; 858; d |])
    (draw 5 [| h * d; h; d |])
    (draw 6 [| h * d |])

(* A routed expert at a prompt of 12 tokens: each token goes through the
   experts its logits rank first, 4 of 32, as gpt-oss-20b's do, each expert
   an MXFP4 projection up, a nonlinearity and an MXFP4 projection down. 48
   positions over 32 segments are each a block of their own. [Nx.top_k] gives
   every id in range, so every position reads its token's own row. The
   result holds its bound against the host's eager one. *)
let experts = 32
and per_token = 4
and tokens = 12
and width = 512
and hidden = 1024

(* Each expert's [outputs; inputs] matrix of random MXFP4 codes, at scales of
   one, on the GPU. *)
let experts_matrix (type d) (on : d Nx.Placement.t) ~key ~outputs ~inputs =
  let codes =
    Nx.reshape
      [| experts; outputs; inputs / 2 |]
      (Nx.bitcast Nx.uint8
         (Nx.Rng.bits ~key:(Nx.Rng.key key) [| experts; outputs; inputs / 8 |]))
  in
  let scales =
    Nx.copy (Nx.full Nx.uint8 [| experts; outputs; inputs / 32 |] 127)
  in
  Nx_quant.place on (Nx_quant.mxfp4 ~scales codes)

(* The routed expert of [up] and [down]. *)
let routed up down logits x =
  let expert owners rows =
    let apply w x = Nx_quant.apply (Nx_quant.take ~axis:0 owners w) x in
    apply down (Nx.abs (apply up rows))
  in
  let _, ids = Nx.top_k ~k:per_token logits in
  Nx.map_segments ~segments:experts ids expert (Nx.unsqueeze ~axes:[ -2 ] x)

let test_routed_prompt () =
  let _, (module S) = on_gpu () in
  let up = experts_matrix Nx.Host.on ~key:1 ~outputs:hidden ~inputs:width in
  let down = experts_matrix Nx.Host.on ~key:2 ~outputs:width ~inputs:hidden in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (routed (Nx_quant.place S.on up) (Nx_quant.place S.on down))
  in
  (* Distinct logits in each row: 13 is prime to 32. *)
  let logits =
    Nx.init Nx.float32 [| tokens; experts |] (fun i ->
        float_of_int (((i.(0) * 7) + (i.(1) * 13)) mod experts))
  in
  let x = Nx.copy (Nx.full Nx.float32 [| tokens; width |] 0.5) in
  let eager = Nx.to_array (routed up down logits x) in
  let y = Nx.to_array (host (f (Nx.place S.on logits) (Nx.place S.on x))) in
  (* The sums run in another order: each element within 1e-4 of the largest
     result, some 1.6 times float32's bound on a sum of 1024 terms. *)
  let largest = Array.fold_left (fun m v -> Float.max m (Float.abs v)) 0. eager in
  less ~msg:"the largest result" float_exact ~than:largest 0.;
  Array.iteri
    (fun i e ->
      below
        ~msg:(fun () -> Printf.sprintf "element %d" i)
        ~than:(1e-4 *. largest)
        (Float.abs (y.(i) -. e)))
    eager

(* A routed product at a prompt of [tokens]: each token's row of [x] goes to
   4 of 32 experts, as gpt-oss-20b's do, each expert a matrix of
   [routed_outputs] by [routed_inputs] of MXFP4 codes or of bfloat16. Every
   product and sum is exact in float32: [x]'s elements are multiples of 1/2 up
   to 4 in magnitude, an MXFP4 weight's values multiples of 1/2 up to 6 times
   2^-1, 1 or 2 and a bfloat16 weight's multiples of 1/2 up to 6, so a sum of
   64 products is a multiple of 1/8 of at most 3072 in magnitude, 2^15
   eighths, in any association. Compiled, the product so gives eager's bits
   however its rows are routed into blocks. A GPU without a bfloat16 tensor
   core whose fewest rows past streaming are 48 skips. *)
type weights = Mxfp4 | Bfloat16
type routed = { weights : weights; tokens : int; seed : int }

let weights_name = function Mxfp4 -> "MXFP4" | Bfloat16 -> "bfloat16"

let pp_routed ppf c =
  Format.fprintf ppf "%s, %d tokens, seed %d" (weights_name c.weights) c.tokens
    c.seed

let routed_inputs = 64
let routed_outputs = 256

(* The fewest rows a tensor core of [ren] takes of a routed product of
   [routed_inputs] by [outputs], {!routed_outputs} by default, its slices
   asked as stored, as Rune.Lower_reduce.contract asks of MXFP4's too. *)
let routed_core ?(outputs = routed_outputs) ren =
  Tolk.Heuristic.core_rows ren ~decoded:(false, false)
    ~dtype_in:Tolk.Dtype.Bfloat16
    ~dtype_out:Tolk.Dtype.Float32 ~outputs ~block:routed_inputs

(* The rows of a block of [n] streamed rows over [g] groups, as
   Rune.Lower_reduce.contract states them off the host: [1] for each row reading
   its own matrix. *)
let stream_block ~n ~g =
  if n < g then 1 else if n < 5 * g then 4 else if n < 32 * g then 8 else 16

(* The rows of a block of a routed product's [n] rows over [g] groups on [ren],
   as Rune.Lower_reduce.contract states them: [1] for each row reading its own
   slice. *)
let routed_block ?outputs ren ~n ~g =
  if n < g then 1
  else
    match routed_core ?outputs ren with
    | Some c -> if 3 * n < c * g then c else max c 64
    | None -> stream_block ~n ~g

(* Whether a kernel took a tensor core. *)
let on_core (k : Tolk.Compile.kernel) =
  List.exists (function Tolk.Opt.Tc _ -> true | _ -> false) k.opts

(* The routed product [c] compiled on the GPU, eagerly, and the kernels its
   compiled call built. Each token's 4 experts are distinct: the first of a
   shuffle of the 32. *)
let routed_run c =
  let d, (module S) = on_gpu () in
  if routed_core (Tolk_engine.renderer d) <> Some 48 then
    skip ~reason:"no bfloat16 tensor core takes blocks from 48 rows" ();
  let st = Random.State.make [| c.seed |] in
  let draws n f = Array.init n (fun _ -> f ()) in
  let halves n lo hi =
    Nx.create Nx.float32 n
      (draws (Array.fold_left ( * ) 1 n) (fun () ->
           Float.of_int (lo + Random.State.int st (hi - lo + 1)) /. 2.))
  in
  let x =
    Nx.cast Nx.bfloat16 (halves [| c.tokens; 1; routed_inputs |] (-8) 8)
  in
  let ids =
    Array.concat
      (List.init c.tokens (fun _ ->
           let order = Array.init experts Fun.id in
           for i = experts - 1 downto 1 do
             let j = Random.State.int st (i + 1) in
             let t = order.(i) in
             order.(i) <- order.(j);
             order.(j) <- t
           done;
           Array.map Int64.of_int (Array.sub order 0 per_token)))
  in
  let ids = Nx.create Nx.int64 [| c.tokens; per_token |] ids in
  let compiled f w =
    Tolk.Compile.kernels (fun () ->
        host
          (Rune.jit
             Nx.Ptree.(tensor @-> tensor @-> returns tensor)
             (f w) (Nx.place S.on ids) (Nx.place S.on x)))
  in
  match c.weights with
  | Mxfp4 ->
      let codes =
        Nx.create Nx.uint8
          [| experts; routed_outputs; routed_inputs / 2 |]
          (draws (experts * routed_outputs * routed_inputs / 2) (fun () ->
               Random.State.int st 256))
      in
      let scales =
        Nx.create Nx.uint8
          [| experts; routed_outputs; routed_inputs / 32 |]
          (draws (experts * routed_outputs * routed_inputs / 32) (fun () ->
               126 + Random.State.int st 3))
      in
      let w = Nx_quant.mxfp4 ~scales codes in
      let product w ids x = Nx_quant.apply_experts ~ids w x in
      let y, kernels = compiled product (Nx_quant.place S.on w) in
      (product w ids x, y, kernels)
  | Bfloat16 ->
      let w =
        Nx.cast Nx.bfloat16
          (halves [| experts; routed_inputs; routed_outputs |] (-12) 12)
      in
      let product w ids x = Nx.matmul_segments ids x w in
      let y, kernels = compiled product (Nx.place S.on w) in
      (product w ids x, y, kernels)

let routed_law c =
  let eager, y, kernels = routed_run c in
  let d, _ = on_gpu () in
  let block =
    routed_block (Tolk_engine.renderer d) ~n:(c.tokens * per_token)
      ~g:experts
  in
  List.iter
    (fun w -> cover (weights_name w) (c.weights = w))
    [ Mxfp4; Bfloat16 ];
  List.iter
    (fun b -> cover (Printf.sprintf "blocks of %d" b) (block = b))
    [ 1; 48; 64 ];
  cover "a product on a tensor core" (List.exists on_core kernels);
  equal bits_t (bits eager) (bits y)

(* The examples reach each edge of the form and the block from both sides:
   at 1 row an expert, 7 and 8 tokens, and at 16 rows, 127 and 128 tokens,
   for MXFP4 and bfloat16 alike. *)
let routed_examples =
  List.mapi
    (fun seed (weights, tokens) -> { weights; tokens; seed })
    [
      (Mxfp4, 7); (Mxfp4, 8); (Mxfp4, 12); (Mxfp4, 64); (Mxfp4, 127);
      (Mxfp4, 128); (Bfloat16, 7); (Bfloat16, 8); (Bfloat16, 127);
      (Bfloat16, 128);
    ]

let routed_gen =
  let open Gen in
  let+ weights = of_list [ Mxfp4; Bfloat16 ]
  and+ tokens = int_range 1 160
  and+ seed = int_range 0 1_000_000 in
  { weights; tokens; seed }

(* Routed pairs

   A mixture of experts' block at a prompt of [tokens]: each position's row of
   [x] through its expert's gate and up projection of [routed_inputs] by twice
   [pair_half], the expert's bias, gathered by [Nx.take], added to the product
   where [bias] is [Added] or given as its [init] where it is [Joined], the gate
   half cut off at 0 and 4, times the linear half cut off at -4 and 4 plus 1,
   then the expert's down projection of [pair_half] by [pair_outputs], with its
   bias as the first's. The down projection's rows are so computed, in the
   positions' order. [crowd] positions name the first expert, more than its
   block's rows where [crowd] exceeds them, one position names no expert, and
   the last expert has no position.

   Every sum is exact in float32: [x]'s elements and the biases' are multiples
   of 1/2 up to 4 in magnitude and a weight's values multiples of 1/4 up to 12,
   so a gate or up sum of 64 products is a multiple of 1/8 below 2^12, as is its
   bfloat16 rounding with its bias added, and its sum with its bias; the gate
   cut off is at most 4 and the linear half plus 1 at most 5, so their bfloat16
   product is a multiple of 1/64 of at most 20, and a down sum of 64 products a
   multiple of 1/256 below 2^14, as is its sum with its bias. Every other
   function the block applies is exact (rune.mli's Numerics). Compiled, the
   block so gives eager's bits however its rows are routed into blocks, and
   whether or not a block's slots of no position are written. *)
type bias = Unbiased | Added | Joined

let bias_name = function
  | Unbiased -> "unbiased"
  | Added -> "bias added"
  | Joined -> "bias as init"

type pair = { routed : routed; bias : bias; crowd : int }

let pp_pair ppf p =
  Format.fprintf ppf "%a, %s, %d positions of the first expert" pp_routed
    p.routed (bias_name p.bias) p.crowd

let pair_half = routed_inputs
let pair_outputs = 64

(* [n] experts' ids drawn from [st]: [crowd] of them, at random positions,
   name the first expert, one names none, past the last or before the first,
   and the others are drawn among the experts but the first and the last.
   [crowd] is below [n]. *)
let crowded_ids st ~n ~crowd =
  let ids = Array.init n (fun _ -> 1 + Random.State.int st (experts - 2)) in
  let order = Array.init n Fun.id in
  for i = n - 1 downto 1 do
    let j = Random.State.int st (i + 1) in
    let t = order.(i) in
    order.(i) <- order.(j);
    order.(j) <- t
  done;
  ids.(order.(0)) <- (if Random.State.bool st then experts else -1);
  for i = 1 to crowd do
    ids.(order.(i)) <- 0
  done;
  Array.map Int64.of_int ids

(* A routed product from an [init], if any. *)
type 'd product = {
  apply :
    ?init:'d Nx.bfloat16_t ->
    'd Nx.int64_t ->
    'd Nx.bfloat16_t ->
    'd Nx.bfloat16_t;
}

(* The block of the projections [up] and [down], their biases [up_b] and
   [down_b] added or joined as [bias] says. *)
let pair_block ~bias up down up_b down_b ids x =
  let biased p b x =
    match bias with
    | Unbiased -> p.apply ids x
    | Added -> Nx.add (p.apply ids x) (Nx.take ~axis:0 ids b)
    | Joined -> p.apply ~init:(Nx.take ~axis:0 ids b) ids x
  in
  let h = biased up up_b x in
  let half i =
    Nx.slice [ Nx.A; Nx.A; Nx.R (i * pair_half, (i + 1) * pair_half) ] h
  in
  let gate = Nx.clamp ~min:0. ~max:4. (half 0)
  and linear = Nx.clamp ~min:(-4.) ~max:4. (half 1) in
  biased down down_b (Nx.mul gate (Nx.add_s linear 1.))

(* The block [p] eagerly, compiled on the GPU, and the kernels its compiled
   call built. A GPU whose core does not take both projections from 48 rows
   skips. *)
let pair_run p =
  let c = p.routed in
  let d, (module S) = on_gpu () in
  let ren = Tolk_engine.renderer d in
  if
    List.exists
      (fun outputs -> routed_core ~outputs ren <> Some 48)
      [ 2 * pair_half; pair_outputs ]
  then skip ~reason:"no bfloat16 tensor core takes blocks from 48 rows" ();
  let st = Random.State.make [| c.seed |] in
  let draws n f = Array.init n (fun _ -> f ()) in
  let halves n lo hi =
    Nx.create Nx.float32 n
      (draws (Array.fold_left ( * ) 1 n) (fun () ->
           Float.of_int (lo + Random.State.int st (hi - lo + 1)) /. 2.))
  in
  let x =
    Nx.cast Nx.bfloat16 (halves [| c.tokens; 1; routed_inputs |] (-8) 8)
  in
  let n = c.tokens * per_token in
  let ids =
    Nx.create Nx.int64 [| c.tokens; per_token |]
      (crowded_ids st ~n ~crowd:p.crowd)
  in
  let bias outputs = Nx.cast Nx.bfloat16 (halves [| experts; outputs |] (-8) 8) in
  let up_b = bias (2 * pair_half) and down_b = bias pair_outputs in
  let compiled f =
    Tolk.Compile.kernels (fun () ->
        host
          (Rune.jit
             Nx.Ptree.(tensor @-> tensor @-> returns tensor)
             f (Nx.place S.on ids) (Nx.place S.on x)))
  in
  let up_b' = Nx.place S.on up_b and down_b' = Nx.place S.on down_b in
  match c.weights with
  | Mxfp4 ->
      let matrix ~inputs ~outputs =
        let codes =
          Nx.create Nx.uint8
            [| experts; outputs; inputs / 2 |]
            (draws (experts * outputs * inputs / 2) (fun () ->
                 Random.State.int st 256))
        in
        let scales =
          Nx.create Nx.uint8
            [| experts; outputs; inputs / 32 |]
            (draws (experts * outputs * inputs / 32) (fun () ->
                 126 + Random.State.int st 3))
        in
        Nx_quant.mxfp4 ~scales codes
      in
      let up = matrix ~inputs:routed_inputs ~outputs:(2 * pair_half) in
      let down = matrix ~inputs:pair_half ~outputs:pair_outputs in
      let block up down =
        let product w =
          { apply = (fun ?init ids x -> Nx_quant.apply_experts ?init ~ids w x) }
        in
        pair_block ~bias:p.bias (product up) (product down)
      in
      let y, kernels =
        compiled
          (block (Nx_quant.place S.on up) (Nx_quant.place S.on down) up_b'
             down_b')
      in
      (block up down up_b down_b ids x, y, kernels)
  | Bfloat16 ->
      let matrix ~inputs ~outputs =
        Nx.cast Nx.bfloat16 (halves [| experts; inputs; outputs |] (-12) 12)
      in
      let up = matrix ~inputs:routed_inputs ~outputs:(2 * pair_half) in
      let down = matrix ~inputs:pair_half ~outputs:pair_outputs in
      let block up down =
        let product w =
          { apply = (fun ?init ids x -> Nx.matmul_segments ?init ids x w) }
        in
        pair_block ~bias:p.bias (product up) (product down)
      in
      let y, kernels =
        compiled (block (Nx.place S.on up) (Nx.place S.on down) up_b' down_b')
      in
      (block up down up_b down_b ids x, y, kernels)

let pair_law p =
  let c = p.routed in
  let eager, y, kernels = pair_run p in
  let d, _ = on_gpu () in
  let block =
    routed_block (Tolk_engine.renderer d) ~n:(c.tokens * per_token)
      ~g:experts
  in
  List.iter
    (fun w -> cover (weights_name w) (c.weights = w))
    [ Mxfp4; Bfloat16 ];
  List.iter
    (fun b -> cover (Printf.sprintf "blocks of %d" b) (block = b))
    [ 1; 48; 64 ];
  List.iter
    (fun b -> cover (bias_name b) (p.bias = b))
    [ Unbiased; Added; Joined ];
  cover "an expert past its block" (block > 1 && p.crowd > block);
  cover "a product on a tensor core" (List.exists on_core kernels);
  equal bits_t (bits eager) (bits y)

(* Each block kind from both sides, at each bias, MXFP4 and bfloat16 alike: at 7
   tokens, a row a slice, at 8 and 127, blocks of 48, and at 128, of 64. The
   first expert takes a block's rows and one more where the positions hold
   them. *)
let pair_examples =
  List.concat_map
    (fun bias ->
      List.mapi
        (fun seed (weights, tokens, crowd) ->
          { routed = { weights; tokens; seed }; bias; crowd })
        [
          (Mxfp4, 7, 14); (Mxfp4, 8, 16); (Mxfp4, 127, 49);
          (Mxfp4, 128, 65); (Bfloat16, 7, 14); (Bfloat16, 8, 16);
          (Bfloat16, 127, 49); (Bfloat16, 128, 65);
        ])
    [ Unbiased; Added; Joined ]

let pair_gen =
  let open Gen in
  let+ routed = routed_gen
  and+ bias = of_list [ Unbiased; Added; Joined ]
  and+ share = int_range 0 100 in
  { routed; bias; crowd = ((routed.tokens * per_token) - 1) * share / 100 }

(* A routed product whose rows compute, at values of every precision: each
   position's row is [h] cut off at 0 times [l] plus 1, [h] and [l] bfloat16
   draws in [\[-1, 1)], through its expert's matrix of random MXFP4 codes or
   of bfloat16 draws, the first expert crowded as {!pair_examples}' are. The
   rows are exact (rune.mli's Numerics), so the compiled product reads
   eager's rows, and each of its elements is within Nx.contract's bound of
   their exact product, computed at float64 from eager's rows: the float32
   sum's [γ(β(k)) Σ|a||w|], the float64 reference's own [γ(β(k), 2{^-53})
   Σ|a||w|], half a bfloat16 ulp at the sum and a subnormal step. *)
let computed_law c =
  let d, (module S) = on_gpu () in
  let ren = Tolk_engine.renderer d in
  if routed_core ren <> Some 48 then
    skip ~reason:"no bfloat16 tensor core takes blocks from 48 rows" ();
  let st = Random.State.make [| c.seed |] in
  let n = c.tokens * per_token in
  let block = routed_block ren ~n ~g:experts in
  let crowd = if block > 1 then min (n - 1) (block + 1) else n / 2 in
  let uniform s =
    let count = Array.fold_left ( * ) 1 s in
    Nx.cast Nx.bfloat16
      (Nx.create Nx.float32 s
         (Array.init count (fun _ -> Random.State.float st 2. -. 1.)))
  in
  let h = uniform [| c.tokens; per_token; routed_inputs |] in
  let l = uniform [| c.tokens; per_token; routed_inputs |] in
  let ids =
    Nx.create Nx.int64 [| c.tokens; per_token |] (crowded_ids st ~n ~crowd)
  in
  let rows h l = Nx.mul (Nx.clamp ~min:0. h) (Nx.add_s l 1.) in
  let compiled product =
    Tolk.Compile.kernels (fun () ->
        host
          (Rune.jit
             Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
             (fun ids h l -> product ids (rows h l))
             (Nx.place S.on ids) (Nx.place S.on h) (Nx.place S.on l)))
  in
  let y, kernels, values =
    match c.weights with
    | Mxfp4 ->
        let codes =
          Nx.create Nx.uint8
            [| experts; routed_outputs; routed_inputs / 2 |]
            (Array.init (experts * routed_outputs * routed_inputs / 2)
               (fun _ -> Random.State.int st 256))
        in
        let scales =
          Nx.create Nx.uint8
            [| experts; routed_outputs; routed_inputs / 32 |]
            (Array.init (experts * routed_outputs * routed_inputs / 32)
               (fun _ -> 124 + Random.State.int st 7))
        in
        let w = Nx_quant.mxfp4 ~scales codes in
        let w' = Nx_quant.place S.on w in
        let y, kernels =
          compiled (fun ids a -> Nx_quant.apply_experts ~ids w' a)
        in
        (y, kernels, Nx.matrix_transpose (Nx_quant.dequant Nx.float64 w))
    | Bfloat16 ->
        let w = uniform [| experts; routed_inputs; routed_outputs |] in
        let w' = Nx.place S.on w in
        let y, kernels = compiled (fun ids a -> Nx.matmul_segments ids a w') in
        (y, kernels, Nx.cast Nx.float64 w)
  in
  let a = Nx.cast Nx.float64 (rows h l) in
  let exact = Nx.matmul_segments ids a values in
  let mass = Nx.matmul_segments ids (Nx.abs a) (Nx.abs values) in
  let format = Nx.Dtype.float_format Nx.bfloat16 in
  (* [β(k)], Nx_kernel's error bounds' count for [k] terms. *)
  let k = routed_inputs in
  let beta = ((5 * min k 256) + 3) / 4 + ((k + 127) / 128) in
  let reference = float_of_int beta *. 0x1p-53 in
  let sum = Nx.mul_s mass (gamma beta +. (reference /. (1. -. reference))) in
  let bound =
    Nx.add sum
      (Nx.add_s
         (Nx.mul_s (Nx.add (Nx.abs exact) sum) (format.epsilon /. 2.))
         (format.min_normal *. format.epsilon))
  in
  List.iter
    (fun w -> cover (weights_name w) (c.weights = w))
    [ Mxfp4; Bfloat16 ];
  List.iter
    (fun b -> cover (Printf.sprintf "blocks of %d" b) (block = b))
    [ 1; 48; 64 ];
  cover "a product on a tensor core" (List.exists on_core kernels);
  let y = Nx.to_array (Nx.cast Nx.float64 y) in
  let exact = Nx.to_array exact and bound = Nx.to_array bound in
  Array.iteri
    (fun i e ->
      below
        ~msg:(fun () -> Printf.sprintf "element %d" i)
        ~than:bound.(i)
        (Float.abs (y.(i) -. e)))
    exact

(* Each block kind from both sides, as {!pair_examples}. *)
let computed_examples =
  List.mapi
    (fun seed (weights, tokens) -> { weights; tokens; seed })
    [
      (Mxfp4, 7); (Mxfp4, 8); (Mxfp4, 127); (Mxfp4, 128);
      (Bfloat16, 7); (Bfloat16, 8); (Bfloat16, 127); (Bfloat16, 128);
    ]

(* Quantised products

   [Nx_quant.apply] by one row of [x], as a decode step multiplies each
   projection, by 24, which a Q8_0 matrix's partial form takes on a tensor
   core, and by 512, as a prompt does: compiled on the GPU, eagerly and
   compiled on the host, each within {!Nx.contract}'s bound of the float64
   reference product (Quants.reference). *)

type quant = { format : Quants.format; m : int; seed : int }

let quant_k = 512

let pp_quant ppf c =
  Format.fprintf ppf "%s by %d rows, seed %d" (Quants.name c.format) c.m c.seed

let quant_gen =
  let open Gen in
  (let+ format = of_list Quants.formats
   and+ m = of_list [ 1; 24; 512 ]
   and+ seed = int_range 0 1000 in
   { format; m; seed })
  |> with_pp pp_quant

let quant_examples =
  List.concat_map
    (fun format -> List.map (fun m -> { format; m; seed = 3 }) [ 1; 24; 512 ])
    Quants.formats

let quant_law c =
  let _, (module S) = on_gpu () in
  cover (Printf.sprintf "%s by %d rows" (Quants.name c.format) c.m) true;
  let blocks = quant_k / Quants.block_values c.format in
  let w = Quants.weight c.format ~rows:64 ~blocks in
  let x = value ~seed:c.seed [| c.m; quant_k |] in
  let exact, side = Quants.reference x w in
  let near msg y =
    let e = Nx.to_array exact and y = Nx.to_array (host y) in
    let b = Nx.to_array side in
    Array.iteri
      (fun i e ->
        below
          ~msg:(fun () -> Printf.sprintf "%s at %d" msg i)
          ~than:(b.(i) +. Float.min_float)
          (Float.abs (y.(i) -. e)))
      e
  in
  let compiled w x = Rune.jit' (Nx_quant.apply w) x in
  near "eager" (Nx_quant.apply w x);
  near "compiled on the GPU"
    (compiled (Nx_quant.place S.on w) (Nx.place S.on x));
  Compiled.here ();
  near "compiled on the host" (compiled w x)

(* A Q4_K weight by 64 bfloat16 rows, which share its matrix: the product is two
   sums, the quants about their sub-blocks' centres as int8 codes and the rows'
   sums by the remainders. Compiled on the GPU, one kernel sums on a tensor
   core, and the result is within three times {!Nx.contract}'s bound of the
   float64 reference product, as eager is. *)
let q4_k_shared_rows () =
  let _, (module S) = on_gpu () in
  let w = Quants.weight Quants.Q4_K ~rows:256 ~blocks:2 in
  let x = Nx.cast Nx.bfloat16 (value ~seed:9 [| 64; 512 |]) in
  let exact, side = Quants.reference x w in
  let near msg y =
    let e = Nx.to_array exact and b = Nx.to_array side in
    let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
    Array.iteri
      (fun i e ->
        below
          ~msg:(fun () -> Printf.sprintf "%s at %d" msg i)
          ~than:((3. *. b.(i)) +. Float.min_float)
          (Float.abs (y.(i) -. e)))
      e
  in
  near "eager" (Nx_quant.apply w x);
  let y, kernels =
    Tolk.Compile.kernels (fun () ->
        host
          (Rune.jit' (Nx_quant.apply (Nx_quant.place S.on w)) (Nx.place S.on x)))
  in
  equal ~msg:"kernels on a tensor core" int 1
    (List.length (List.filter on_core kernels));
  near "compiled" y

(* A Q4_K weight by one bfloat16 row, and a Q4_K stack of 16 experts by 4 rows,
   one out of range, as a decode step multiplies its projections and its routed
   experts: compiled on the GPU each is one kernel, which forms the values as it
   sums them and reads the blocks where they lie, within {!Nx.contract}'s bound
   of the float64 reference product, as eager is. The routed product is so
   compiled on a set with kernels and on the host too: traced, it reads the
   whole stack, its ids and rows arguments or captured, where a call computed
   now gathers the experts its ids name. *)
let q4_k_one_row () =
  let d, (module S) = on_gpu () in
  let e = 16 and n = 64 in
  let blocks =
    match Quants.weight Quants.Q4_K ~rows:(e * n) ~blocks:2 with
    | Nx_quant.Blocks { format = Q4_K; blocks } -> blocks
    | _ -> assert false
  in
  let dense = Nx_quant.blocks Q4_K blocks in
  let stack =
    Nx_quant.blocks Q4_K (Nx.reshape [| e; n; Nx.dim 1 blocks |] blocks)
  in
  let x = Nx.cast Nx.bfloat16 (value ~seed:7 [| 4; 512 |]) in
  let id = [| 3L; 16L; 0L; 11L |] in
  let ids = Nx.create Nx.int64 [| 4 |] id in
  let near msg (exact, side) y =
    let e = Nx.to_array exact and b = Nx.to_array side in
    let y = Nx.to_array (Nx.cast Nx.float64 (host y)) in
    Array.iteri
      (fun i e ->
        below
          ~msg:(fun () -> Printf.sprintf "%s at %d" msg i)
          ~than:(b.(i) +. Float.min_float)
          (Float.abs (y.(i) -. e)))
      e
  in
  let row i t = Nx.slice [ Nx.R (i, i + 1) ] t in
  let one_kernel msg f =
    let y, kernels = Tolk.Compile.kernels (fun () -> host (f ())) in
    equal ~msg int 1 (List.length kernels);
    y
  in
  let on t = Nx.place S.on t in
  let reference = Quants.reference (row 0 x) dense in
  near "eager, one row" reference (Nx_quant.apply dense (row 0 x));
  near "compiled, one row" reference
    (one_kernel "one row's kernels" (fun () ->
         Rune.jit' (Nx_quant.apply (Nx_quant.place S.on dense)) (on (row 0 x))));
  let routed msg y =
    Array.iteri
      (fun i g ->
        if g < 0L || g >= Int64.of_int e then
          equal
            ~msg:(msg ^ ", a row out of range")
            bits_t
            (bits (Nx.zeros Nx.bfloat16 [| 1; n |]))
            (bits (row i y))
        else
          let matrix =
            Nx_quant.blocks Q4_K
              (Nx.slice
                 [ Nx.I (Int64.to_int g) ]
                 (Nx.reshape [| e; n; Nx.dim 1 blocks |] blocks))
          in
          near msg (Quants.reference (row i x) matrix) (row i y))
      id
  in
  routed "eager, routed" (Nx_quant.apply_experts ~ids stack x);
  let placed = Nx_quant.place S.on stack in
  routed "compiled, routed"
    (one_kernel "the routed rows' kernels" (fun () ->
         Rune.jit
           Nx.Ptree.(tensor @-> tensor @-> returns tensor)
           (fun ids x -> Nx_quant.apply_experts ~ids placed x)
           (on ids) (on x)));
  (* Traced, the product reads the whole stack on a set with kernels too, where
     a call computed now gathers the experts its ids name. *)
  let at_most_kernels msg f =
    let y, kernels = Tolk.Compile.kernels (fun () -> host (f ())) in
    at_most ~msg int ~than:1 (List.length kernels);
    y
  in
  let routed_jit (module K : Nx.Devices) =
    let placed = Nx_quant.place K.on stack and on t = Nx.place K.on t in
    at_most_kernels "the routed rows' kernels" (fun () ->
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> returns tensor)
          (fun ids x -> Nx_quant.apply_experts ~ids placed x)
          (on ids) (on x))
  in
  (* The ids and rows captured, no argument of the compiled call, which stages
     the product all the same. *)
  let captured (module K : Nx.Devices) =
    let placed = Nx_quant.place K.on stack and on t = Nx.place K.on t in
    let ids = on ids and x = on x in
    at_most_kernels "the captured routed rows' kernels" (fun () ->
        Rune.jit'
          (fun init -> Nx_quant.apply_experts ~init ~ids placed x)
          (on (Nx.zeros Nx.bfloat16 [| 4; n |])))
  in
  Option.iter
    (fun set ->
      routed "compiled, routed, on a set with kernels" (routed_jit set);
      routed "compiled, routed, captured, on a set with kernels" (captured set))
    (with_kernels d);
  Compiled.here ();
  routed "compiled, routed, on the host" (routed_jit (module Nx.Host))

(* Streamed routed products

   [Nx_quant.apply_experts] of [rows] float32 rows, one expert each, over a
   stack of [stream_experts] Q4_K or MXFP4 matrices of [stream_outputs] by
   [stream_k]; with [top] of 2 each input is read by two rows, as a model's
   tokens are, its ids two columns. No tensor core takes float32 rows, so the
   rows stream in blocks of 4 below 5 rows an expert, 8 below 32 and 16 from 32,
   or each reads its own matrix below one row an expert
   (Rune.Lower_reduce.contract). The routing spreads the rows over every expert,
   gives one expert every row, or leaves half the experts empty.

   Every sum is exact in float32: [x]'s elements are multiples of 1/2 up to 4 in
   magnitude; a Q4_K weight, its [d] and [dmin] [2^-4], is [q d sc - dmin m], a
   multiple of [2^-4] below 64, and an MXFP4 weight a multiple of 1/4 up to 12;
   a sum of 256 products is a multiple of [2^-5] below [2^16], so in any
   association. Compiled on the GPU, the product so gives the bits of each row's
   product by its expert's decoded matrix, gathered, however its rows are routed
   into blocks. *)
type routing = Spread | Hot | Half

type stream = {
  format : Quants.format;
  rows : int;
  top : int;
  routing : routing;
  seed : int;
}

let routing_name = function
  | Spread -> "spread"
  | Hot -> "one expert takes every row"
  | Half -> "half the experts empty"

let pp_stream ppf c =
  Format.fprintf ppf "%s, %d rows, %d an input, %s, seed %d"
    (Quants.name c.format) c.rows c.top (routing_name c.routing) c.seed

let stream_experts = 8
let stream_outputs = 32
let stream_k = 256

(* The stack of [c]: Q4_K blocks whose [d] and [dmin] are [2^-4], their scales
   and quants drawn, or MXFP4 codes drawn with scales of [2^-1] to [2]. *)
let stream_stack st c =
  let draws n f = Array.init n (fun _ -> f ()) in
  let g = stream_experts and n = stream_outputs and k = stream_k in
  match c.format with
  | Quants.Q4_K ->
      let size = Quants.block_bytes Q4_K in
      let half_d = [| 0x00; 0x2c |] in
      let bytes =
        draws (g * n * (k / 256) * size) (fun () -> Random.State.int st 256)
      in
      Array.iteri
        (fun i _ ->
          let o = i mod size in
          if o < 4 then bytes.(i) <- half_d.(o mod 2))
        bytes;
      Nx_quant.blocks Q4_K (Nx.create Nx.uint8 [| g; n; k / 256 * size |] bytes)
  | Quants.Mxfp4 ->
      let codes =
        Nx.create Nx.uint8
          [| g; n; k / 2 |]
          (draws (g * n * k / 2) (fun () -> Random.State.int st 256))
      in
      let scales =
        Nx.create Nx.uint8
          [| g; n; k / 32 |]
          (draws (g * n * k / 32) (fun () -> 126 + Random.State.int st 3))
      in
      Nx_quant.mxfp4 ~scales codes
  | f -> invalid_arg ("stream_stack: " ^ Quants.name f)

let stream_law c =
  let _, (module S) = on_gpu () in
  let st = Random.State.make [| c.seed |] in
  let g = stream_experts in
  let w = stream_stack st c in
  let inputs = c.rows / c.top in
  let x =
    Nx.create Nx.float32 [| inputs; 1; stream_k |]
      (Array.init (inputs * stream_k) (fun _ ->
           Float.of_int (Random.State.int st 17 - 8) /. 2.))
  in
  let expert _ =
    match c.routing with
    | Spread -> Random.State.int st g
    | Hot -> 0
    | Half -> Random.State.int st (g / 2)
  in
  let ids =
    Nx.create Nx.int64 [| inputs; c.top |]
      (Array.init c.rows (fun r -> Int64.of_int (expert r)))
  in
  let block = stream_block ~n:c.rows ~g in
  List.iter
    (fun b -> cover (Printf.sprintf "blocks of %d" b) (block = b))
    [ 1; 4; 8; 16 ];
  List.iter
    (fun f -> cover (Quants.name f) (c.format = f))
    [ Quants.Q4_K; Quants.Mxfp4 ];
  cover "one expert takes every row, in blocks" (c.routing = Hot && block > 1);
  cover "an input read by two rows, in blocks" (c.top = 2 && block > 1);
  cover "an empty expert, in blocks" (c.routing <> Spread && block > 1);
  (* Each row's product by its expert's matrix, decoded and gathered. *)
  let gathered =
    let flat = Nx.reshape [| c.rows |] ids in
    let m = Nx_quant.dequant Nx.float32 (Nx_quant.take ~axis:0 flat w) in
    let rows =
      Nx.reshape [| c.rows; 1; stream_k |] (Nx.repeat ~axis:1 c.top x)
    in
    Nx.reshape
      [| inputs; c.top; stream_outputs |]
      (Nx.matmul rows (Nx.swapaxes 1 2 m))
  in
  let y =
    host
      (Rune.jit
         Nx.Ptree.(tensor @-> tensor @-> returns tensor)
         (fun ids x -> Nx_quant.apply_experts ~ids (Nx_quant.place S.on w) x)
         (Nx.place S.on ids) (Nx.place S.on x))
  in
  equal bits_t (bits gathered) (bits y)

(* A routed product's decoded stack

   [Nx_quant.apply_experts] of 512 float32 rows over a Q4_K stack of 64 experts
   of 256 by 1024, its blocks an argument of the compiled call, 8 rows an
   expert. Decoded at float32 the stack takes 64 MiB, its blocks 9 MiB: each
   element enters the products of its expert's blocks of rows alone, so the call
   forms each as it sums it and stores no decoded stack. After an uncounted call
   of 8 rows, a program of its own, and a fixed number of collections, the call
   of 512 rows takes less than half the stack's decoded bytes, counted once its
   result is waited for, while its intermediates are still held. *)
let routed_stack_memory () =
  let gpu, (module S : Nx.Devices) = on_gpu () in
  let g = 64 and n = 256 and k = 1024 and rows = 512 in
  let st = Random.State.make [| 5 |] in
  let blocks =
    Nx.create Nx.uint8
      [| g; n; k / 256 * Quants.block_bytes Q4_K |]
      (Array.init
         (g * n * (k / 256) * Quants.block_bytes Q4_K)
         (fun _ -> Random.State.int st 256))
  in
  let ids =
    Nx.create Nx.int64 [| rows |]
      (Array.init rows (fun r -> Int64.of_int (r * 37 mod g)))
  in
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 4) Nx.float32 [| rows; k |] in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
      (fun blocks ids x ->
        Nx_quant.apply_experts ~ids (Nx_quant.blocks Q4_K blocks) x)
  in
  let blocks = Nx.place S.on blocks
  and ids = Nx.place S.on ids
  and x = Nx.place S.on x in
  let first t = Nx.slice [ Nx.R (0, 8) ] t in
  Nx.sync (f blocks (first ids) (first x));
  let before = Memory.settled gpu in
  let y = f blocks ids x in
  Nx.sync y;
  let held = Rig.allocated gpu - before in
  ignore (Sys.opaque_identity (y, blocks, ids, x));
  let decoded = g * n * k * 4 in
  less ~msg:"the bytes the call holds" int ~than:(decoded / 2) held

(* The examples reach each block's size from both sides of its edge, each format
   at each size of block, each routing in blocks, inputs two rows read, and no
   row. *)
let stream_examples =
  List.mapi
    (fun seed (format, rows, top, routing) ->
      { format; rows; top; routing; seed })
    Quants.
      [
        (Q4_K, 0, 1, Spread);
        (Q4_K, 7, 1, Spread);
        (Q4_K, 8, 2, Hot);
        (Q4_K, 39, 1, Spread);
        (Q4_K, 40, 2, Half);
        (Q4_K, 255, 1, Spread);
        (Q4_K, 256, 1, Hot);
        (Mxfp4, 7, 1, Spread);
        (Mxfp4, 39, 1, Hot);
        (Mxfp4, 40, 1, Spread);
        (Mxfp4, 255, 1, Half);
        (Mxfp4, 256, 2, Spread);
        (Mxfp4, 300, 2, Hot);
      ]

let stream_gen =
  let open Gen in
  (let* rows = of_list [ 0; 7; 8; 39; 40; 255; 256; 300 ] in
   let+ format = of_list Quants.[ Q4_K; Mxfp4 ]
   and+ top = if rows mod 2 = 0 then of_list [ 1; 2 ] else constant 1
   and+ routing = of_list [ Spread; Hot; Half ]
   and+ seed = int_range 0 1_000_000 in
   { format; rows; top; routing; seed })
  |> with_pp pp_stream

(* A Value scale on the first operand, batch axes and both of a Prim Contract in
   the partial form, within the contraction's bound of eager's. *)
let partial_side_a () =
  let _, (module S) = on_gpu () in
  let n = 64 and m = 64 and blocks = 8 and c = 32 in
  let s = [| 2; n; blocks; c |] in
  let codes =
    Nx.cast Nx.int8
      (Nx.mul_s (Nx.sub_s (Nx.Rng.uniform Nx.float32 s) 0.5) 200.)
  in
  let scale =
    Nx.cast Nx.float16
      (Nx.add_s (Nx.mul_s (Nx.Rng.uniform Nx.float32 [| 2; n; blocks; 1 |]) 1.9) 0.1)
  in
  let x = Nx.cast Nx.bfloat16 (Nx.Rng.uniform Nx.float32 [| 2; m; blocks; c |]) in
  let contract ~acc codes scale x =
    Nx.Prim.eval ~by:"partial_side_a"
      (Contract
         {
           batch = Iarray.of_list [ (0, 0) ];
           contracting = Iarray.of_list [ (2, 2); (3, 3) ];
           acc = Nx.Dtype.Any acc;
           out = acc;
           a = codes;
           b = x;
           init = None;
           a_scale = Some (Value scale);
           b_scale = None;
           segments = None;
           sum = false;
         })
  in
  let f c d x = contract ~acc:Nx.float32 c d x in
  let y =
    host
      (Rune.jit
         Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
         f (Nx.place S.on codes) (Nx.place S.on scale) (Nx.place S.on x))
  in
  let r = f codes scale x in
  equal ~msg:"shape" (array int) [| 2; n; m |] (Nx.shape y);
  let sum =
    contract ~acc:Nx.float64 (Nx.abs (Nx.cast Nx.float64 codes))
      (Nx.abs (Nx.cast Nx.float64 scale))
      (Nx.abs (Nx.cast Nx.float64 x))
  in
  let products = float_of_int (blocks * c) in
  let u = 0x1p-24 in
  let gamma = (((2. *. products) +. 2.) *. u) /. (1. -. (((2. *. products) +. 2.) *. u)) in
  let y = Nx.to_array y and r = Nx.to_array r and sum = Nx.to_array sum in
  Array.iteri
    (fun i e ->
      below
        ~msg:(fun () -> Printf.sprintf "at %d" i)
        ~than:((2. *. gamma *. sum.(i)) +. Float.min_float)
        (Float.abs (e -. r.(i))))
    y

(* A contraction over two axes whose operand does not read the outer one, its
   co-operand computed: the core's trips are the inner axis, its operand's
   tile is re-copied at each trip of the outer axis, and each output is
   within the contraction's bound of eager's. *)
let core_under_a_reduce () =
  let _, (module S) = on_gpu () in
  let m = 64 and h = 4 and k = 64 and n = 64 in
  let a =
    Nx.broadcast_to [| m; h; k |]
      (Nx.cast Nx.bfloat16 (Nx.Rng.uniform Nx.float32 [| m; 1; k |]))
  in
  let b = Nx.cast Nx.bfloat16 (Nx.Rng.uniform Nx.float32 [| h; n; k |]) in
  let scale = Nx.Rng.uniform Nx.float32 [| h; 1; 1 |] in
  let p = Nx.Pattern.v "i h k, h j k -> i j | h k" in
  let f a b s =
    Nx.contract Nx.float32 p a
      (Nx.cast Nx.bfloat16 (Nx.mul (Nx.cast Nx.float32 b) s))
  in
  let y =
    host
      (Rune.jit
         Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor)
         f (Nx.place S.on a) (Nx.place S.on b) (Nx.place S.on scale))
  in
  let r = f a b scale in
  let sum =
    Nx.contract Nx.float64 p (Nx.abs (Nx.cast Nx.float64 a))
      (Nx.abs (Nx.cast Nx.float64 (Nx.cast Nx.bfloat16 (Nx.mul (Nx.cast Nx.float32 b) scale))))
  in
  let products = float_of_int (h * k) in
  let u = 0x1p-24 in
  let gamma = (((2. *. products) +. 2.) *. u) /. (1. -. (((2. *. products) +. 2.) *. u)) in
  let y = Nx.to_array y and r = Nx.to_array r and sum = Nx.to_array sum in
  Array.iteri
    (fun i e ->
      below
        ~msg:(fun () -> Printf.sprintf "at %d" i)
        ~than:((2. *. gamma *. sum.(i)) +. Float.min_float)
        (Float.abs (e -. r.(i))))
    y

(* A Q8_0 product of 512 rows on the GPU multiplies each block's partial sum by
   its scale ({!Tolk.Heuristic.core_fits}): a NaN scale makes every output that
   reads its block NaN, and a weight of no blocks sums no term. *)

let q8_0_block = 34

let q8_0_blocks rows blocks scale =
  let bytes = rows * blocks * q8_0_block in
  let b =
    Array.init bytes (fun i ->
        if i mod q8_0_block = 0 then fst scale
        else if i mod q8_0_block = 1 then snd scale
        else (i mod 200) + 1)
  in
  Nx_quant.blocks Q8_0 (Nx.create Nx.uint8 [| rows; blocks * q8_0_block |] b)

let q8_0_special =
  let unit_scale = (0x00, 0x3c) in
  let nan_scale = (0x00, 0x7e) in
  [
    test "a NaN scale reaches exactly the outputs that read its block, the \
          others eager's bits"
      (fun () ->
        let _, (module S) = on_gpu () in
        let rows = 64 and blocks = 16 in
        (* Scales of 1/2, 1, 2 and 4 that vary along the rows and the blocks,
           NaN at row 0's block 0 and row 5's block 3; codes from -4 to 4 that
           vary along a row and a block, against integers from -2 to 2 that
           vary along a row and a column. Each sum is exact, so an output read
           with another layout of the codes, the scales or the rows differs
           from eager's. *)
        let nan_block r b = (r = 0 && b = 0) || (r = 5 && b = 3) in
        let high = [| 0x38; 0x3c; 0x40; 0x44 |] in
        let bytes =
          Array.init (rows * blocks * q8_0_block) (fun i ->
              let blk = i / q8_0_block in
              let r = blk / blocks and b = blk mod blocks in
              match i mod q8_0_block with
              | 0 -> if nan_block r b then fst nan_scale else 0x00
              | 1 ->
                  if nan_block r b then snd nan_scale
                  else high.(((r * 3) + b) mod 4)
              | _ -> ((((i * 7) + (blk * 3)) mod 9) - 4) land 0xff)
        in
        let w =
          Nx_quant.blocks Q8_0
            (Nx.create Nx.uint8 [| rows; blocks * q8_0_block |] bytes)
        in
        let k = 32 * blocks in
        let x =
          Nx.cast Nx.bfloat16
            (Nx.init Nx.float32 [| 512; k |] (fun ix ->
                 Float.of_int ((((ix.(0) * 2) + (ix.(1) * 3)) mod 5) - 2)))
        in
        let y =
          Nx.to_array
            (host
               (Rune.jit'
                  (Nx_quant.apply (Nx_quant.place S.on w))
                  (Nx.place S.on x)))
        and e = Nx.to_array (Nx_quant.apply w x) in
        Array.iteri
          (fun i v ->
            let o = i mod rows in
            let want = if o = 0 || o = 5 then Float.nan else e.(i) in
            equal ~msg:(Printf.sprintf "output %d" i) float_exact want v)
          y);
    test "a weight of no blocks sums no term" (fun () ->
        let _, (module S) = on_gpu () in
        let w = q8_0_blocks 64 0 unit_scale in
        let x = Nx.full Nx.bfloat16 [| 512; 0 |] 1.0 in
        let y =
          host
            (Rune.jit'
               (Nx_quant.apply (Nx_quant.place S.on w))
               (Nx.place S.on x))
        in
        equal ~msg:"shape" (array int) [| 512; 64 |] (Nx.shape y);
        Array.iter (fun v -> equal ~msg:"+0" float_exact 0. v) (Nx.to_array y));
  ]

(* A Q8_0 product of [rows] bfloat16 rows by 256 outputs over 16 blocks, at row
   counts on each side of a tensor core's tile, which the program takes where
   its tile holds the rows ({!Tolk.Heuristic.core_fits}). Each sum is exact, so
   the product gives eager's bits in either form. *)
let q8_0_rows_core rows =
  let _, (module S) = on_gpu () in
  let outputs = 256 and blocks = 16 in
  let high = [| 0x38; 0x3c; 0x40 |] in
  let bytes =
    Array.init
      (outputs * blocks * q8_0_block)
      (fun i ->
        let blk = i / q8_0_block in
        match i mod q8_0_block with
        | 0 -> 0x00
        | 1 -> high.(blk mod 3)
        | _ -> ((((i * 7) + (blk * 3)) mod 9) - 4) land 0xff)
  in
  let w =
    Nx_quant.blocks Q8_0
      (Nx.create Nx.uint8 [| outputs; blocks * q8_0_block |] bytes)
  in
  let x =
    Nx.cast Nx.bfloat16
      (Nx.init Nx.float32
         [| rows; 32 * blocks |]
         (fun ix -> Float.of_int ((((ix.(0) * 2) + (ix.(1) * 3)) mod 5) - 2)))
  in
  let y =
    host (Rune.jit' (Nx_quant.apply (Nx_quant.place S.on w)) (Nx.place S.on x))
  in
  equal ~msg:"eager's bits" bits_t (bits (Nx_quant.apply w x)) (bits y)

(* A float32 product of [rows] rows by a bfloat16 matrix of 64 outputs over 512
   inputs, read where it lies, at the row counts of a decode step and of a
   prompt: eager, compiled on the GPU and compiled on the host, each holds the
   bound of the product over its values (Quants.reference). *)
let float_rows rows =
  let _, (module S) = on_gpu () in
  let values = Nx.cast Nx.bfloat16 (value ~seed:5 [| 64; quant_k |]) in
  let x = value ~seed:rows [| rows; quant_k |] in
  let w = Nx_quant.float values in
  let exact, side = Quants.reference x w in
  let near msg y =
    let y = Nx.to_array (host y) and b = Nx.to_array side in
    Array.iteri
      (fun i e ->
        below
          ~msg:(fun () -> Printf.sprintf "%s at %d" msg i)
          ~than:(b.(i) +. Float.min_float)
          (Float.abs (y.(i) -. e)))
      (Nx.to_array exact)
  in
  let compiled w x = Rune.jit' (Nx_quant.apply w) x in
  near "eager" (Nx_quant.apply w x);
  near "compiled on the GPU"
    (compiled (Nx_quant.place S.on w) (Nx.place S.on x));
  Compiled.here ();
  near "compiled on the host" (compiled w x)

let q8_0_rows =
  Windtrap.cases
    "a Q8_0 product of bfloat16 rows on each side of a tensor core's tile \
     gives eager's bits"
    ~id:(Printf.sprintf "%d rows")
    [ 7; 8; 12; 13; 14; 16; 17; 24; 32; 33; 64 ]
    q8_0_rows_core

(* Exp on a GPU that flushes float32's subnormals, where rune.mli states no
   kind exact: within 9 ulps at float32 where the result is normal, and every
   float16 and bfloat16 code within one ulp where it is normal, against
   libm's float64 exp rounded once (Exps). On an NVIDIA GPU the kinds law
   below holds exp exact. *)
let flushing () =
  let d, s = on_gpu () in
  if not (flushes d) then skip ~reason:"the GPU keeps float32's subnormals" ();
  s

let exp_law codes = Exps.law (flushing ()) ~ulps:9 ~flushes:true codes
let exp16 dt () = Exps.law16 (flushing ()) ~flushes:true dt

(* Softmax within rune.mli's row for it (Softmaxes), [E] {!Nx.exp}'s 2 ulps
   on an NVIDIA GPU, which rune.mli states faithful, and 9 on one that
   flushes float32's subnormals, where a sum may keep one running sum.
   Log_softmax too on an NVIDIA GPU, [L] {!Nx.log}'s 2 ulps: rune.mli states
   no [log] bound where float32's subnormals flush. rune.mli states no [exp]
   bound on AMD's, so the law skips them. *)
let softmax_on = lazy (Softmaxes.law (snd (on_gpu ())))

let softmax_law c =
  let d, _ = on_gpu () in
  let device = (Tolk_engine.target d).Tolk.Helpers.Target.device in
  let f64 = has_float64 d and law = Lazy.force softmax_on in
  if flushes d then law ~f64 ~chain:true ~exp_ulps:9 c
  else if String.equal device "CUDA" || String.equal device "NV" then
    law ~f64 ~chain:true ~exp_ulps:2 ~log_ulps:2 c
  else skip ~reason:("rune.mli states no exp bound on " ^ device) ()

(* Kinds compiled to nx's own sequence give eager's bits on an NVIDIA GPU
   (Kinds), a float64 element checked where its kernels have float64:
   rune.mli states them exact there, measured. AMD's are unmeasured and
   Metal flushes float32's subnormals, so the law skips both. *)
let keeps () =
  let d, s = on_gpu () in
  let device = (Tolk_engine.target d).Tolk.Helpers.Target.device in
  if not (String.equal device "CUDA" || String.equal device "NV") then
    skip ~reason:("rune.mli states no exact kind on " ^ device) ();
  (has_float64 d, s)

(* [k]'s law on an NVIDIA GPU, its float32 elements checked unless [f32] is
   [false] and its float64 ones unless [f64] is, where the kernels have float64:
   one compiled function per dtype for every case of a test. *)
let kind_law ?f32 ?(f64 = true) k =
  let law =
    lazy
      (let has, s = keeps () in
       Kinds.law ?f32 s ~f64:(f64 && has) k)
  in
  fun c -> Lazy.force law c

let ported k =
  let name = Kinds.name k in
  [
    prop ~count:12
      ~examples:[ Kinds.example k ]
      (name ^ " gives eager's bits")
      (Kinds.gen k) (kind_law k);
    test (name ^ " of every narrow float gives eager's bits") (fun () ->
        List.iter (Kinds.narrow (snd (keeps ())) k) Kinds.narrows);
    test (name ^ " of a constant gives eager's bits") (fun () ->
        let f64, s = keeps () in
        Kinds.folded s ~f64 k);
  ]

(* exp and log of an operand the program clamps by selections on float
   comparisons, whose bounds tolk's range analysis reads: the compiled kind
   still gives eager's bits. *)
let clamped_law k =
  prop ~count:12
    ~examples:[ Kinds.example k ]
    (Kinds.name k ^ " gives eager's bits")
    (Kinds.gen k) (kind_law k)

let clamped = Kinds.[ clamped_exp; clamped_log ]

(* Complex kinds of nx's sequence give eager's bits on an NVIDIA GPU, a
   complex128 element checked where its kernels have float64, as the float
   kinds above. *)
let complex_ported k =
  let name = Kinds.name k in
  [
    prop ~count:12
      ~examples:[ Kinds.example k ]
      (name ^ " gives eager's bits")
      (Kinds.gen k) (kind_law k);
    test (name ^ " of a constant gives eager's bits") (fun () ->
        let f64, s = keeps () in
        Kinds.folded s ~f64 k);
  ]

(* At float64 binomial's kernel took 130 s to compile and betaincinv's 76 s, so
   they and their like compile at float32 alone here: test_draws and
   test_composed hold their float64 programs compiled against eager on the host,
   and the kinds above the GPU's float64 arithmetic. *)
let float32_only = [ "binomial"; "betaincinv"; "logit_betaincinv" ]

(* Functions nx composes from kinds and exact operations give eager's bits on
   an NVIDIA GPU, as the kinds above, each float type a test of its own. *)
let composed_law k =
  let name = Kinds.name k in
  [
    prop ~count:12
      ~examples:[ Kinds.example k ]
      (name ^ " at float32 gives eager's bits")
      (Kinds.gen ~f64:false k) (kind_law ~f64:false k);
  ]
  @
  if List.mem name float32_only then []
  else
    [
      prop ~count:12
        ~examples:[ Kinds.example k ]
        (name ^ " at float64 gives eager's bits")
        (Kinds.gen ~f32:false k)
        (let law = kind_law ~f32:false k in
         fun c ->
           if not (fst (keeps ())) then
             skip ~reason:"the GPU's kernels have no float64" ();
           law c);
    ]

let composed =
  Kinds.
    [
      asinh;
      acosh;
      atanh;
      rsqrt;
      hypot;
      erfc;
      erfinv;
      ndtr;
      log_ndtr;
      ndtri;
      lgamma;
      digamma;
      lbeta;
      gammainc;
      gammaincc;
      gammaincinv;
      betainc;
      betaincc;
      betaincinv;
      logit_ndtr;
      logit_ndtri;
      logit_gammainc;
      logit_gammaincinv;
      logit_betainc;
      logit_betaincinv;
      i0e;
      i1e;
    ]

(* Nx.Rng's draws compiled on an NVIDIA GPU give the host's eager draws from
   the same key, bit for bit (Draws), a float64 draw where the GPU's kernels
   have float64. Each float type a sampler draws at is a test of its own, at
   the zero-size shape and the block, one kernel each; the host's suite draws
   the narrow floats, one element and one long row. *)
let draws k =
  let module R = Nx_rng_support in
  let shapes = R.[ Zero; Block ] in
  let at d = List.mem d (R.dtypes k) in
  (* The draws at [dtype], compiled once for every case of a test. *)
  let law dtype =
    let law = lazy (Draws.law (snd (keeps ())) ~dtypes:[ dtype ] ~shapes k) in
    fun c -> Lazy.force law c
  in
  (if not (at R.Float32) then []
   else
     [
       prop ~count:4
         (R.name k ^ " at float32 compiles to eager's draws")
         (R.gen k) (law R.Float32);
     ])
  @
  if (not (at R.Float64)) || List.mem (R.name k) float32_only then []
  else
    [
      prop ~count:4
        (R.name k ^ " at float64 compiles to eager's draws")
        (R.gen k)
        (let law = law R.Float64 in
         fun c ->
           if not (fst (keeps ())) then
             skip ~reason:"the GPU's kernels have no float64" ();
           law c);
    ]

(* Off the host, a Bernoulli draw cast to float32 that two operations read, as a
   dropout mask is read by a product and a sum, gives eager's bits. *)
let mask_read_twice () =
  let _, s = on_gpu () in
  equal ~msg:"eager's bits" Testable.bool true (Draws.mask_agrees s)

(* That draw returned beside the result adds its result alone to the footprint
   on the GPU: no draw is stored, the product and the sum computing it. *)
let mask_returned how =
  let d, s = on_gpu () in
  Draws.mask_returned s d how

(* That draw passed to a construct that reads it as a value takes no more memory
   than an argument passed in its place and the draw stored once, for the
   construct, a byte an element. *)
let mask_passed () =
  let d, s = on_gpu () in
  Draws.mask_passed s d

(* dirichlet's rows above take one limb, so its carries and reassembly compile
   on the GPU through Nx.Rng.dirichlet_width: rows of 8 and one row of 1025 at
   limbs of 9 and 21 bits take 2 to 8 limbs, float32 4 and 2, 5 and 2, float64 7
   and 3, 8 and 4. Each gives the host's eager draw at its width, bit for bit,
   each width one compiled function for every case. *)
let limbs_at (module S : Nx.Devices) (type s) (dt : (float, s) Nx.dtype) =
  let compiled =
    List.map
      (fun w ->
        ( w,
          Rune.jit
            Nx.Ptree.(Nx.Rng.ptree @-> tensor @-> returns tensor)
            (fun key a -> Nx.Rng.dirichlet_width w ~key a) ))
      [ 9; 21 ]
  in
  fun seed ->
    List.iter
      (fun (shape, w) ->
        let st = Random.State.make [| seed; w |] in
        let n = Array.fold_left ( * ) 1 shape in
        let a =
          Nx.create dt shape
            (Array.init n (fun _ -> Float.exp (Random.State.float st 8. -. 6.)))
        in
        let key = Nx.Rng.key seed in
        let host = Nx.Rng.dirichlet_width w ~key a in
        let gpu =
          (List.assoc w compiled) (Nx.Rng.place S.on key) (Nx.place S.on a)
        in
        let bits x =
          Array.map Int64.bits_of_float
            (Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)))
        in
        equal
          ~msg:(Printf.sprintf "%s %d bits" (Nx.Dtype.name dt) w)
          (array int64) (bits host) (bits gpu))
      [
        ([| 4; 8 |], 9);
        ([| 4; 8 |], 21);
        ([| 1; 1025 |], 9);
        ([| 1; 1025 |], 21);
      ]

let narrow_limbs =
  let f32 = lazy (limbs_at (snd (keeps ())) Nx.float32)
  and f64 = lazy (limbs_at (snd (keeps ())) Nx.float64) in
  [
    prop ~count:3
      "dirichlet at float32 with 2 to 5 limbs compiles to eager's draws" Gen.int
      (fun seed -> Lazy.force f32 seed);
    prop ~count:3
      "dirichlet at float64 with 3 to 8 limbs compiles to eager's draws"
      Gen.int (fun seed ->
        if not (fst (keeps ())) then
          skip ~reason:"the GPU's kernels have no float64" ();
        Lazy.force f64 seed);
  ]

let complex_kinds =
  Kinds.
    [
      cmul; cdiv; crecip; csqrt; csign; clog; clog2; cexp; cexp2; cpow; csinh;
      ccosh; ctanh; csin; ccos; ctan; casin; cacos; catan; casinh; cacosh;
      catanh;
    ]

(* Multiply-adds of narrow floats: fma at a float narrower than float32,
   compiled on the GPU, is its exact value rounded once, as Exact's integers
   round it. Where the GPU flushes float32's subnormals, rune.mli lets an
   element differ whose operand, product or exact value is one. *)

type fma_dtype = Fma : (float, 's) Nx.dtype -> fma_dtype

let fma_dtypes =
  Nx.Dtype.
    [
      Fma Float16; Fma Bfloat16; Fma Float8_e4m3fn; Fma Float8_e5m2;
      Fma Float4_e2m1fn;
    ]

let narrow_fma (Fma dt, seed) =
  let d, (module S : Nx.Devices) = on_gpu () in
  let f = Exact.format dt in
  let a, b, c = Kernels_cases.Narrow_fma.operands f seed in
  let subnormal x = x <> 0. && Float.abs x < 0x1p-126 in
  let kept i =
    not
      (flushes d
      && List.exists subnormal
           [ a.(i); b.(i); c.(i); a.(i) *. b.(i); Exact.exact_fma a.(i) b.(i) c.(i) ])
  in
  let keep xs = Array.of_list (List.filteri (fun i _ -> kept i) (Array.to_list xs)) in
  let a = keep a and b = keep b and c = keep c in
  let v x = Nx.place S.on (Nx.create dt [| Array.length x |] x) in
  let fma =
    Rune.jit Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor) Nx.fma
  in
  let y = Nx.place Nx.Host.on (fma (v a) (v b) (v c)) in
  let got = Nx.to_array (Nx.cast Nx.float64 y) in
  equal (list string) [] (Kernels_cases.Narrow_fma.misses f a b c got)

(* Rows assembled with other pieces

   A row computed where it is read, stored as a piece of storage that other
   kernels store pieces of: a softmax of 4 rows of 2048 above the exponentials
   of 4 more, and a cache of 8 rows of 2048 with a row's RMS norm appended. They
   compile, and give eager's values within 1e-6 of the largest. *)
type assembly = Softmax_exp | Appended

let assemble piece a b =
  match piece with
  | Softmax_exp -> Nx.concatenate ~axis:0 [ Nx.softmax ~axes:[ 1 ] a; Nx.exp b ]
  | Appended -> Nx.concatenate ~axis:0 [ a; Nx.rms_norm ~eps:1e-6 b ]

let assembled =
  let d = 2048 in
  let draw i s = Nx.Rng.normal ~key:(Nx.Rng.key i) Nx.float32 s in
  Windtrap.cases "a row stored as a piece among others gives eager's values"
    ~id:(fun (name, _, _, _) -> name)
    [
      ("softmax above exponentials", Softmax_exp, [| 4; d |], [| 4; d |]);
      ("norm appended to a cache", Appended, [| 8; d |], [| 1; d |]);
    ]
    (fun (_, piece, sa, sb) ->
      let _, (module S : Nx.Devices) = on_gpu () in
      let a = draw 1 sa and b = draw 2 sb in
      let eager = Nx.to_array (assemble piece a b) in
      let jit =
        Rune.jit
          Nx.Ptree.(tensor @-> tensor @-> returns tensor)
          (assemble piece) (Nx.place S.on a) (Nx.place S.on b)
      in
      let scale =
        Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. eager
      in
      equal
        (Testable.array (Testable.float (1e-6 *. scale)))
        eager
        (Nx.to_array (Nx.place Nx.Host.on jit)))

(* A softmax of the top [k] of [n] values widened from bfloat16, as a router
   weighs its experts: the row reads the widened values through the stored
   indices, on one thread at 8 and on 32 at 128. It gives eager's weights within
   1e-6 and eager's indices. *)
let weigh_top (k, n) =
  let _, (module S : Nx.Devices) = on_gpu () in
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 3) Nx.bfloat16 [| 2; n |] in
  let route x =
    let top, ids = Nx.top_k ~k (Nx.cast Nx.float32 x) in
    (Nx.softmax ~axes:[ 1 ] top, ids)
  in
  let weights, ids = route x in
  let jit_weights, jit_ids =
    Rune.jit
      Nx.Ptree.(tensor @-> returns (pair tensor tensor))
      route (Nx.place S.on x)
  in
  equal
    (Testable.array (Testable.float 1e-6))
    (Nx.to_array weights)
    (Nx.to_array (Nx.place Nx.Host.on jit_weights));
  equal
    (Testable.array Testable.int64)
    (Nx.to_array ids)
    (Nx.to_array (Nx.place Nx.Host.on jit_ids))

let () =
  exit
    (run "Rune.jit on a GPU"
       [
         group "the first row of a batch, whatever the other rows hold"
           (Nx_rows_support.tests ~count:10
              { compile = Compiled.jit }
              (fun () -> snd (on_gpu ())));
         group "parts stored mapped"
           [
             prop ~count:1 ~examples:Epilogues.examples
               "a product read in parts through maps compiles to eager's bits"
               Epilogues.gen (fun c -> Epilogues.law (snd (on_gpu ())) c);
             test
               "parts that divide integers outside their rows give eager's \
                values" (fun () -> Epilogues.divided (snd (on_gpu ())));
           ];
         group "declines"
           [
             test
               "a call in float64 where the GPU's kernels lack it raises at \
                the call, naming float64"
               declines_float64;
           ];
         group "scatters"
           [
             prop ~count:4 ~examples:Scatters.examples
               "a scatter compiles to eager's values"
               (Gen.with_pp Scatters.pp Scatters.gen)
               law;
             Windtrap.cases ~id:(Format.asprintf "%a" Unreached.pp)
               "a scatter keeps the bits of each element no update lands on"
               Unreached.cases unreached;
             test "a numbering of repeated keys compiles to eager's counts"
               repeated_keys;
             Windtrap.cases
               ~id:(fun (Nx.Dtype.Any dt) -> Nx.Dtype.name dt)
               "searches and a numbering of keys under 64 bits compile to \
                eager's"
               short_keys short_key;
             prop ~count:8 ~examples:Row_sets.examples
               "a Set scatter of rows compiles to eager's bits"
               (Gen.with_pp Row_sets.pp Row_sets.gen)
               row_set;
             test
               "a scatter, a sort and attention read a view off 16 bytes where \
                it lies"
               views_off_16;
           ];
         group "integers"
           [
             prop ~count:3
               ~examples:(Batch.chunks 45 Wraps.examples)
               "integer arithmetic at its type's edges gives eager's values"
               (Batch.drawn 8 (Gen.with_pp Wraps.pp Wraps.gen))
               wraps;
             prop ~count:3
               ~examples:(Batch.chunks 16 Int_casts.examples)
               "an integer cast to a float gives eager's bits"
               (Batch.drawn 8 (Gen.with_pp Int_casts.pp Int_casts.gen))
               int_casts;
             Windtrap.cases
               ~id:(fun (Nx.Dtype.Any dt) -> Nx.Dtype.name dt)
               "every integer of 16 bits and the ties of wider ones cast to \
                bfloat16 give eager's bits"
               Int_casts.to_bf16_sources
               (fun src -> Int_casts.to_bf16 (snd (on_gpu ())) src);
           ];
         test "a long sum and a weight gradient hold the blocked bound"
           blocked_sums;
         test "a loop's carry takes a donated argument's memory" (fun () ->
             Donations.carry (snd (on_gpu ())));
         Windtrap.cases
           "a reduction that reads the element it replaces gives eager's value"
           ~id:(function `Loop -> "a loop's carry" | `Donated -> "donated")
           [ `Loop; `Donated ] reduced_in_place;
         Windtrap.cases
           "a scan searched with beam 2 draws as it does unsearched"
           ~id:(function `Forward -> "forward" | `Reverse -> "reverse")
           [ `Forward; `Reverse ]
           (fun dir -> Searched_scans.draws dir (snd (on_gpu ())));
         Donations.programs ~count:5
           "two programs called in turn on one donated cache keep it in place"
           (fun () -> snd (on_gpu ()));
         group "running operations"
           [
             prop ~count:4 ~examples:Prefixes.examples
               "a running operation's prefix is the prefix of its result"
               (Gen.with_pp Prefixes.pp Prefixes.gen)
               prefixes;
           ];
         Windtrap.cases
           "an argmax or argmin over a length 16 does not divide is nx's \
            position"
           ~id:(fun (Extreme (n, dt, peak)) ->
             Printf.sprintf "%d %s, %s" n (Nx.Dtype.name dt) (peak_name peak))
           extremes argmax_extreme;
         Windtrap.cases
           "a sum and a product over a length 16 does not divide are exact"
           ~id:string_of_int
           [ 33; 47; 1571; 4099; 128 * 257; 51866; 65537; 151936; 201088 ]
           folds;
         group "top k"
           [
             prop ~count:24 ~examples:top_examples
               "a first k compiles to eager's values and positions"
               (Gen.with_pp pp_top top_gen)
               top_k;
           ];
         group "assemblies"
           [
             test "a stack of computed rows compiles to eager's bits"
               test_stack;
             test "a range gather and its gradient compile to eager's bits"
               test_ranges;
             prop ~count:1
               ~examples:(Batch.chunks 8 Assemblies.examples)
               "an assembly compiles to eager's bits"
               (Batch.drawn 8 (Gen.with_pp Assemblies.pp Assemblies.gen))
               assembly;
             test "a stack of loops' four-bit rows of sixteen gives eager's"
               (fun () -> Assemblies.packed_rows (snd (on_gpu ())));
           ];
         group "kinds"
           (List.concat_map ported
              Kinds.
                [
                  sin; cos; tan; log; log2; log1p; exp; exp2; expm1; sinh; cosh;
                  tanh; asin; acos; atan; atan2; erf; pow; mod_;
                ]);
         group "clamped operands" (List.map clamped_law clamped);
         test "nan_to_num compiles to eager's bits" test_nan_to_num;
         group "complex kinds" (List.concat_map complex_ported complex_kinds);
         group "composed functions" (List.concat_map composed_law composed);
         group "draws"
           (List.concat_map draws Nx_rng_support.samplers
           @ narrow_limbs
           @ [
               test "a draw two operations read gives eager's bits"
                 mask_read_twice;
               Windtrap.cases
                 "that draw returned adds its result alone"
                 ~id:(function
                   | Draws.Directly -> "directly"
                   | Reshaped -> "through a reshape"
                   | Copied -> "through a copy")
                 [ Draws.Directly; Reshaped; Copied ]
                 mask_returned;
               test "that draw passed to a construct is stored once for it"
                 mask_passed;
             ]);
         group "exp"
           [
             prop ~count:24 "exp within 9 ulps at float32 where it flushes"
               Exps.gen exp_law;
             test "exp of every float16 code within one ulp where it flushes"
               (exp16 Nx.float16);
             test "exp of every bfloat16 code within one ulp where it flushes"
               (exp16 Nx.bfloat16);
           ];
         group "softmax"
           [
             prop ~examples:Softmaxes.examples
               "softmax and log_softmax within rune.mli's bounds" Softmaxes.gen
               softmax_law;
           ];
         group "rows"
           [
             prop ~count:4 ~examples:Rows.examples
               "a row's reductions and what reads them compile to eager's \
                values" (Gen.with_pp Rows.pp Rows.gen) (fun c ->
                 let d, s = on_gpu () in
                 let (Rows.F dt) = c.Rows.dtype in
                 assume (has_float64 d || not (Nx.Dtype.equal dt Nx.float64));
                 Rows.law s c);
             assembled;
             Windtrap.cases
               ~id:(fun (k, n) -> Printf.sprintf "top %d of %d" k n)
               "a softmax of the top values widened gives eager's weights and \
                indices"
               [ (8, 256); (128, 4096) ]
               weigh_top;
           ];
         group "multiply-adds"
           [
             Windtrap.cases "fma rounds once at floats narrower than float32"
               ~id:(fun (Fma dt, _) -> Nx.Dtype.name dt)
               (List.map (fun n -> (n, 1)) fma_dtypes)
               narrow_fma;
           ];
         group "16-bit casts"
           [
             test "float16 gives eager's bits" (casts16 Nx.float16);
             test "bfloat16 gives eager's bits" (casts16 Nx.bfloat16);
             prop ~count:16
               ~examples:(Batch.chunks 8 Widened_zeros.examples)
               "a selection of a zero and a widened float or a product of them \
                gives eager's bits"
               (Batch.drawn 8 Widened_zeros.gen)
               widened_zeros;
           ];
         Windtrap.cases "an extreme by a constant gives eager's bits"
           ~id:(Format.asprintf "%a" Extremes.pp)
           Extremes.
             [
               Float_type Nx.float16;
               Float_type Nx.bfloat16;
               Float_type Nx.float32;
               Float_type Nx.float64;
             ]
           extremes_by_constants;
         group "products"
           [
             prop ~count:24
               "a float16 or bfloat16 matmul is within its bound of the exact \
                product"
               products_gen product_law;
             prop ~count:24
               ~examples:
                 (List.map
                    (fun s -> (Narrow (Nx.float32, 0x1p-24, 0x1p-149), s, 7))
                    (blocked_products @ padded_products))
               "a float32 matmul is within its bound of the exact product"
               float32_products_gen float32_law;
             test "sixteen terms under float32's unit hold the bound"
               test_sixteen_terms;
             test
               "a blocked product padded to its threads, plus a bias, is \
                within its bound"
               test_padded_bias;
             test
               "a product by a transposed matrix, its reduce split between \
                threads, is within its bound"
               test_transposed_product;
             test
               "a projection into heads, blocked over their width, is within \
                its bound"
               test_heads_projection;
             test
               "a projection of 1500 frames into heads, its frames padded, \
                plus a bias, is within its bound"
               test_padded_frames;
             test
               "a batch's projections into heads, and their merge, its \
                tokens padded, plus a bias, are within their bound"
               test_padded_tokens;
             test
               "a dense attention step's gradient is the host's within \
                float32's rounding"
               test_dense_grad;
             test
               "a sum a tensor core pads computes the bits of its operands \
                with zeros appended"
               test_padded_appended;
             test
               "a product whose N is one tile of the core, or whose M and N \
                the staged tile pads, gives eager's bits"
               test_one_tile_of_n;
             test
               "a scan whose step narrows its weights computes, unoptimised, \
                its steps' bits"
               test_narrowed_exact;
             test
               "a scan whose step narrows its weights is within the bound of \
                its products"
               test_narrowed_bound;
             Windtrap.cases
               "an MXFP4 product is within its bound of the exact one"
               ~id:(Format.asprintf "%a" Mxfp4_products.pp)
               Mxfp4_products.cases
               (let law =
                  lazy
                    (let d, s = on_gpu () in
                     Mxfp4_products.law ~flushes:(flushes d)
                       ~batched:Mxfp4_products.cases s)
                in
                fun c -> Lazy.force law c);
             Windtrap.cases
               "an MXFP4 product of bfloat16 rows decodes each code at each \
                scale exactly"
               ~id:(Format.asprintf "%a" Mxfp4_products.pp_decode)
               Mxfp4_products.decodes
               (fun c ->
                 let d, s = on_gpu () in
                 Mxfp4_products.decode_law ~flushes:(flushes d) s c);
             test "an MXFP4 dequant decodes each code at each scale exactly"
               (fun () ->
                 let d, s = on_gpu () in
                 Mxfp4_products.dequant_law ~flushes:(flushes d) s ());
             test "a routed MXFP4 expert of 12 tokens holds its bound"
               test_routed_prompt;
             prop ~count:4 ~examples:routed_examples
               "a routed product of exact sums gives eager's bits"
               (Gen.with_pp pp_routed routed_gen)
               routed_law;
             prop ~count:2 ~examples:pair_examples
               "a routed pair of exact sums gives eager's bits, its biases \
                added, joined as init or absent"
               (Gen.with_pp pp_pair pair_gen)
               pair_law;
             prop ~count:2 ~examples:computed_examples
               "a routed product of computed rows holds its bound"
               (Gen.with_pp pp_routed routed_gen)
               computed_law;
           ];
         (* Each form compiles programs of its own shapes. The forms reach every
            cover, each mask and each dtype, on every run, and each choice of
            the generators of shapes; two draws a set of forms take the forms'
            kernels. *)
         group "attention"
           (attention_laws "jit holds nx's bound against a float64 reference"
              attention ~examples ~edges
           @ attention_laws
               "its compiled gradient holds rune's bound against a float64 \
                reference"
               (attention_grad ~vmap:false)
               ~examples:grad_examples ~edges
           @ attention_laws
               "its gradient mapped by vmap holds rune's bound against a \
                float64 reference"
               (attention_grad ~vmap:true)
               ~examples:mapped_examples ~edges:(mappable edges)
           @ attention_laws
               "its compiled jvp holds a bound composed as the gradient's \
                against a float64 reference"
               jvp_law ~examples:jvp_examples ~edges:(dense edges)
           @ by_dtype
               "heads of 36 to 1024 dimensions hold nx's bound against the \
                composition"
               heads_law heads
           @ by_dtype
               "the gradient of heads of 36 to 1024 dimensions holds rune's \
                bound against the composition's"
               heads_grad heads
           @ by_dtype
               "the gradient of heads summed in blocks of columns holds rune's \
                bound against the composition's"
               heads_grad blocked
           @ [
             (* float32 on the FFMA micro-tile; the narrow floats on the
                target's tensor core where it has one that chains, else on
                the micro-tile too. *)
             Windtrap.cases "a sum of zeros is +0 at rows of one run of keys"
               ~id:(fun (Nx.Dtype.Any dt) -> Nx.Dtype.name dt)
               Nx.Dtype.[ Any Nx.float32; Any Nx.bfloat16; Any Nx.float16 ]
               (fun dt -> Attentions.zero_sums (snd (on_gpu ())) dt);
             Windtrap.cases
               "float32 keys of one chunk, unmasked, over several tiles a \
                workgroup hold nx's bound against the composition"
               ~id:head_id one_chunk (heads_law one_chunk);
             Windtrap.cases
               "the gradient in some operands is the full one's part"
               ~id:(Format.asprintf "%a" Attentions.pp)
               Attentions.subset_examples (fun c ->
                 Attentions.subsets_law (snd (on_gpu ())) c);
             (* float32 and bfloat16 accumulated in float64, on the FFMA
                kernels: their operands are not in the accumulator's
                dtype. *)
             Windtrap.cases
               "the gradient of heads of 36 to 160 dimensions accumulated in \
                float64 holds rune's bound against the composition's"
               ~id:head_id narrow_heads
               (let law = heads_grad narrow_heads in
                fun c ->
                  if not (has_float64 (fst (on_gpu ()))) then
                    skip ~reason:"the GPU's kernels lack float64" ();
                  law c);
             Windtrap.cases
               "the gradient of float32 keys of one chunk, unmasked, over \
                several tiles a workgroup holds rune's bound against the \
                composition's"
               ~id:head_id one_chunk (heads_grad one_chunk);
             Windtrap.cases "results are the storage the kernels wrote"
               ~id:(fun (Nx.Dtype.Any dt) -> Nx.Dtype.name dt)
               Nx.Dtype.[ Any Nx.float32; Any Nx.bfloat16 ]
               (fun dt ->
                 Attentions.uncopied (snd (on_gpu ()))
                   ~grad:(dt = Nx.Dtype.Any Nx.bfloat16)
                   dt);
             Windtrap.cases
               "a gradient of 129 to 352 dimensions compiles only kernels of \
                attention's own"
               ~id:string_of_int [ 129; 160; 256; 352 ]
               (fun dims ->
                 let d, s = on_gpu () in
                 (* 352 take the registers of a target that states their
                    count. *)
                 assume
                   (dims <= 256
                   || Option.is_some (Tolk_engine.renderer d).thread_registers);
                 Attentions.uncopied ~dims s ~grad:true
                   (Nx.Dtype.Any Nx.bfloat16));
             (* The full call's bits where it takes the lse-only call's
                tiles, and rune's bound elsewhere. Its values share
                workgroup memory with its keys: Metal's 32 KB hold tiles of
                32 keys at 160 dimensions, one block of 160, and 32 at 110,
                where the lse-only call's hold 64. *)
             Windtrap.cases
               "an lse-only call's gradient compiles attention's kernels \
                alone, and the full call's bits where it takes its tiles"
               ~id:string_of_int [ 110; 160 ]
               (fun dims ->
                 let d, s = on_gpu () in
                 let dt = Nx.Dtype.Any Nx.bfloat16 in
                 let r = Tolk_engine.renderer d in
                 let shape = [| 176; 4; 256; dims |] in
                 let bits = Attentions.same_tiles r dt ~q:shape ~k:shape in
                 let ks = Attentions.lse_only s ~bits ~rows:176 ~dims dt in
                 if not bits then
                   Attentions.lse_only_bound s r dt ~rows:176 ~dims;
                 let own = String.starts_with ~prefix:"attention" in
                 equal ~msg:"other kernels"
                   Testable.(list string)
                   []
                   (List.filter (fun n -> not (own n)) ks));
             (* At 64 dimensions of keys over 128 columns, where the target
                copies one tile at a time, the full call's tiles hold 16 and the
                lse-only call's 32: its gradient's bits may differ, and both
                hold rune's bound. *)
             Windtrap.cases
               "an lse-only call where the full call's tiles differ holds \
                rune's bound"
               ~id:head_id
               (List.concat_map
                  (fun (c : Attentions.t) ->
                    if c.dk = 64 && c.dv = 0 then
                      List.map
                        (fun dv ->
                          ( { c with dtype = Nx.Dtype.Any Nx.bfloat16; dv },
                            false ))
                        [ 128; 0 ]
                    else [])
                  grad_examples)
               (fun (c, _) ->
                 Attentions.grad_law ~composed:true (snd (on_gpu ()))
                   ~vmap:false c);
             (* The heads' shapes, their mask and lengths, at values of no
                column. *)
             test "an lse-only call at the heads' shapes holds rune's bound"
               (fun () ->
                 let c = List.hd (Attentions.heads [ Nx.Dtype.Any Nx.bfloat16 ]) in
                 Attentions.grad_law ~composed:true (snd (on_gpu ()))
                   ~vmap:false
                   { c with Attentions.dk = 64; dv = 0 });
             test "results returned twice are apart" (fun () ->
                 Attentions.apart (snd (on_gpu ())) (Nx.Dtype.Any Nx.bfloat16));
             Windtrap.cases
               "a gradient whose operands start off 16 bytes holds the bits of \
                one whose do"
               ~id:(fun (Nx.Dtype.Any dt, dims) ->
                 Printf.sprintf "%s, %d columns" (Nx.Dtype.name dt) dims)
               (List.concat_map
                  (fun dt -> [ (dt, 8); (dt, 33) ])
                  Nx.Dtype.[ Any Nx.bfloat16; Any Nx.float32 ])
               (fun (dt, dims) ->
                 Attentions.unaligned ~dims (snd (on_gpu ())) dt);
             test "results are written into a donated argument they do not read"
               (fun () ->
                 Attentions.donated (snd (on_gpu ()))
                   (Nx.Dtype.Any Nx.bfloat16));
             test "results stacked are written by their kernels" (fun () ->
                 Attentions.stacked (snd (on_gpu ()))
                   (Nx.Dtype.Any Nx.bfloat16));
             test "results stacked along a last axis keep their bits"
               (fun () ->
                 Attentions.stacked ~axis:4 (snd (on_gpu ()))
                   (Nx.Dtype.Any Nx.bfloat16));
             test "results returned twice into two donated arguments are apart"
               (fun () ->
                 Attentions.donated_twice (snd (on_gpu ()))
                   (Nx.Dtype.Any Nx.bfloat16));
             test "forward mode of a summed loss holds its bound" attention_jvp;
             prop ~count:4 ~examples:paged_forms
               "paged keys and values give dense ones' bits"
               (Gen.with_pp Paged_attentions.pp
                  (Paged_attentions.redrawn paged_forms))
               paged_attention;
           ]);
         group "a reduction another reads"
           [
             test "holds its bound" sum_of_contraction;
             test "over a broadcast stores no broadcast" sum_of_broadcast;
             test "a routed product over a Q4_K stack stores no decoded stack"
               routed_stack_memory;
             Windtrap.cases "returned too gives each value as compiled apart"
               ~id:(fun (r, _) -> r)
               reductions
               (fun (_, r) -> returned r ());
             prop ~count:40 ~examples:Shared_values.examples
               "a sum two results read is one value" Shared_values.gen
               shared_value;
           ];
         group "linear algebra"
           [
             test "eigh of matrices that converge apart holds its bound"
               test_eigh;
           ];
         group "checks"
           [
             test "a call's check raises at the next wait, not at the call"
               test_deferred;
           ];
         group "memory"
           [
             test
               "a split program holds at its return at most its result and \
                its plan"
               test_split_memory;
           ];
         group "a detour"
           [
             test "onto the GPU's set and back" detour;
             test "an addition on the host" host_step;
             test "a reshape on the host" host_view;
             test "a sum on a software device" software_sum;
           ];
         group "switches"
           [
             test "over a cut value, the index whole on each"
               (switch_agrees ~cut:(Split 0) ~index:On ~taken:1l [| 8 |]);
             test "the index on the first device"
               (switch_agrees ~cut:(Split 0) ~index:(Dev 0) ~taken:0l [| 8 |]);
             test "the index on another device"
               (switch_agrees ~cut:(Split 0) ~index:(Dev 1) ~taken:1l [| 8 |]);
             test "a value on one device apart"
               (switch_agrees ~cut:(Dev 1) ~index:(Dev 0) ~taken:1l [| 8 |]);
             test "an empty value"
               (switch_agrees ~cut:(Split 0) ~index:On ~taken:0l [| 0 |]);
             test "an index out of range"
               (switch_agrees ~cut:(Split 0) ~index:On ~taken:7l [| 8 |]);
             test "a mesh"
               (switch_agrees ~devices:4 ~cut:(Grid true) ~index:(Dev 3)
                  ~taken:1l [| 4; 4 |]);
           ];
         group "emissions and declines over several devices"
           [
             test "an emission compiles, offered once" (fun () ->
                 on_mixed { law = emission });
             test "a declined program raises at the call, named" (fun () ->
                 on_mixed { law = declined });
           ];
         group "checks"
           [
             test "a first false on another device, data cut alike"
               (check_fails ~flags:(Split 0) ~data:(Split 0) [| 8 |] [ 6 ]);
             test "data on one device, a flag on the other"
               (check_fails ~flags:(Split 0) ~data:(Dev 1) [| 6 |] [ 1 ]);
             test "data whole on each device"
               (check_fails ~flags:(Split 0) ~data:On [| 6 |] [ 4 ]);
             test "passing"
               (check_fails ~flags:(Split 0) ~data:(Split 0) [| 6 |] []);
             test "a mesh, first false in C order in another tile"
               (check_fails ~devices:4 ~flags:(Grid true) ~data:(Grid true)
                  [| 4; 4 |] [ 3; 4; 10 ]);
             test "a mesh in the other axis order, data apart"
               (check_fails ~devices:4 ~flags:(Grid false) ~data:(Grid true)
                  [| 4; 4 |] [ 7 ]);
             test "a mesh, data on one device"
               (check_fails ~devices:4 ~flags:(Grid true) ~data:(Dev 2)
                  [| 4; 4 |] [ 7 ]);
           ];
         group "custom rules, remats and totals"
           [
             test "a custom rule, a remat and a gradient" (fun () ->
                 agreeing { agree = customs }
                   (Testable.pair bits_t bits_t));
             test "a switch inside a scan's step and nested" (fun () ->
                 agreeing { agree = switch_scan }
                   (Testable.pair bits_t Testable.unit));
             test "additions to a total" (fun () ->
                 agreeing { agree = total } (Testable.pair bits_t bits_t));
           ];
         group "a GPU beside a software device"
           (List.map
              (fun c -> test c.name (over ~devices:2 ~first:0 c))
              cases);
         group "a software device beside a GPU"
           (List.map
              (fun c -> test c.name (over ~devices:2 ~first:1 c))
              cases);
         group "pieces over two targets"
           [
             test "pieces on devices of two targets keep their own starts"
               two_targets_lend;
           ];
         group "a mesh of a GPU first and three software devices"
           (List.map
              (fun c -> test c.name (over ~devices:4 ~first:0 c))
              mesh_cases);
         group "a mesh of a software device, a GPU and two software devices"
           (List.map
              (fun c -> test c.name (over ~devices:4 ~first:1 c))
              mesh_cases);
         group "a contraction on matrix units holds its bound" unit_cases;
         group "quantised products"
           ([
              prop ~count:10 ~examples:quant_examples
                "one row, 24 and 512 rows hold the bound, eager and compiled"
                quant_gen quant_law;
            ]
           @ q8_0_special
           @ [
               q8_0_rows;
               Windtrap.cases
                 "a float32 product by a bfloat16 matrix holds the bound, \
                  eager and compiled"
                 ~id:(Printf.sprintf "%d rows") [ 1; 7; 33; 512 ] float_rows;
               test
                 "a Q4_K weight by one row and a Q4_K stack by fewer rows than \
                  experts are one kernel each and hold the bound"
                 q4_k_one_row;
               prop ~count:2 ~examples:stream_examples
                 "a routed product of float32 rows over a Q4_K or MXFP4 stack \
                  gives the gathered products' bits on both sides of each size \
                  of block's edge"
                 stream_gen stream_law;
               test
                 "a Q4_K weight by 64 bfloat16 rows sums on a tensor core and \
                  holds three times the bound"
                 q4_k_shared_rows;
               test "a Value scale on the first operand in the partial form"
                 partial_side_a;
               test
                 "a contraction over two axes, its co-operand computed, holds \
                  its bound"
                 core_under_a_reduce;
             ]);
         group "keys"
           [
             prop ~count:20
               ~examples:[ 0; -1; max_int; min_int ]
               "a key split under jit has the eager split's words" Gen.int
               law_split;
           ];
       ])
