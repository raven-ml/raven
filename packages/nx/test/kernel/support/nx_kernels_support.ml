(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module P = Nx_kernel.Prog

type op0 = Fill of string | Iota of int

type kind =
  | K0 of op0
  | K1 of Nx_kernel.Prog.op1
  | K2 of Nx_kernel.Prog.op2
  | K3 of Nx_kernel.Prog.op3

type attention = {
  factor : Nx_array.Dtype.any -> Nx_array.Dtype.any -> int -> float;
  epsilon : Nx_array.Dtype.any -> int -> float -> float;
  zero_weights : Nx_array.Dtype.any -> int -> float;
  rounds_weights : bool;
  float64 : bool;
}

type axis = Complex | R2c_last | C2r_last
type sums = Blocks | Running

type underflow = Gradual | Flush

type backend = {
  name : string;
  kernels : (module Nx_kernel.S);
  device : Rig.t;
  computes : kind -> Nx_array.Dtype.any -> bool;
  arith : Nx_array.Dtype.any -> bool;
  around : 'a. (unit -> 'a) -> 'a;
  attention : attention option;
  lane_order : bool;
  transform_factor : axis -> int -> float;
  scan_order : bool;
  contract_sums : sums;
  underflow : underflow;
}

let contract_beta b n =
  match b.contract_sums with
  | Blocks -> (((5 * min n 256) + 3) / 4) + ((n + 127) / 128)
  | Running -> (2 * n) + 1

(* nx_cpu.mli's and nx_cuda.mli's promise: every kind at every dtype of its
   domain. *)
let every_kind _ _ = true

(* nx_cpu.mli's attention. Its error factor is [γ(k + 1)] in the
   accumulator, its [ε] is
   [e{^λu} (11n + 11 + ln t) u' + (e{^λu} - 1) ln t + u' |lse|], [n] the
   blocks of 64 keys and [λ] [3] in float32 and [5] in float64. Where every
   output is [0], its weights are exact: [exp (+0)] is [1] and [log 1] is
   [+0] (Nx_kernel.Prog's special values), [l] sums [tk] ones exactly, [α]
   is [1], and the division by a power of two is exact. It keeps its
   weights in the accumulator. *)
let cpu_attention =
  let unit acc =
    if acc = Nx_array.Dtype.Any Float32 then 0x1p-24 else 0x1p-53
  in
  let factor _ acc k =
    let u = unit acc and k = Float.of_int (k + 1) in
    k *. u /. (1. -. (k *. u))
  in
  let epsilon acc t lse =
    let u = unit acc in
    let u' = u /. (1. -. u) and ln = Float.log (Float.of_int t) in
    let lambda = if u = 0x1p-24 then 3. else 5. in
    let grow = Float.exp (lambda *. u) in
    (grow *. (Float.of_int ((11 * ((t + 63) / 64)) + 11) +. ln) *. u')
    +. ((grow -. 1.) *. ln)
    +. (u' *. Float.abs lse)
  in
  {
    factor;
    epsilon;
    zero_weights = (fun _ _ -> 0.);
    rounds_weights = false;
    float64 = true;
  }

(* nx_cuda.mli's attention. With [p(k) = ⌈k / 256⌉ - 1], at least the
   merges of the parts a row of [k] keys spans, its error factor is
   [γ(k + 1 + p(k))], and [γ(k + 2⌈k/8⌉ + p(k))] for float16 and bfloat16
   queries, keys and values, which the matrix units may sum; its [ε] is
   [e{^λu} (13 (n + 2p(t)) + 9 + ln t) u' + (e{^λu} - 1) ln t + u' |lse|],
   nx_cuda.mli's own: its products chain over each part's keys. Where
   every output is [0], its weights are exact, as nx.cpu's are, and a
   merge of parts multiplies by [exp (+0)]: [1]. It may apply weights
   through a rounding to the values' dtype. *)
let cuda_attention =
  let unit acc =
    if acc = Nx_array.Dtype.Any Float32 then 0x1p-24 else 0x1p-53
  in
  let parts t = Int.max 0 (((t + 255) / 256) - 1) in
  let factor q acc k =
    let u = unit acc in
    let units =
      match q with
      | Nx_array.Dtype.Any (Float16 | Bfloat16) ->
          k + (2 * ((k + 7) / 8)) + parts k
      | _ -> k + 1 + parts k
    in
    let k = Float.of_int units in
    k *. u /. (1. -. (k *. u))
  in
  let epsilon acc t lse =
    let u = unit acc in
    let u' = u /. (1. -. u) and ln = Float.log (Float.of_int t) in
    let lambda = if u = 0x1p-24 then 3. else 5. in
    let grow = Float.exp (lambda *. u) in
    let n = ((t + 63) / 64) + (2 * parts t) in
    (grow *. (Float.of_int ((13 * n) + 9) +. ln) *. u')
    +. ((grow -. 1.) *. ln)
    +. (u' *. Float.abs lse)
  in
  {
    factor;
    epsilon;
    zero_weights = (fun _ _ -> 0.);
    rounds_weights = true;
    float64 = true;
  }

(* nx_metal.mli's attention, in float32 alone. With [p(k) = ⌈k / 64⌉ - 1],
   at least the merges of the parts a row of [k] keys spans, its error
   factor is [γ(k + 1 + p(k))] and its [ε] nx.cpu's with [n + 2p(t)]
   blocks; a call of one part has nx.cpu's bits. Where every output is
   [0], its weights are exact, as nx.cpu's are, and a merge multiplies by
   [exp (+0)]: [1]. It keeps its weights in float32. *)
let metal_attention =
  let u = 0x1p-24 in
  let parts t = Int.max 0 (((t + 63) / 64) - 1) in
  let factor _ _ k =
    let k = Float.of_int (k + 1 + parts k) in
    k *. u /. (1. -. (k *. u))
  in
  let epsilon _ t lse =
    let u' = u /. (1. -. u) and ln = Float.log (Float.of_int t) in
    let grow = Float.exp (3. *. u) in
    let n = ((t + 63) / 64) + (2 * parts t) in
    (grow *. (Float.of_int ((13 * n) + 9) +. ln) *. u')
    +. ((grow -. 1.) *. ln)
    +. (u' *. Float.abs lse)
  in
  {
    factor;
    epsilon;
    zero_weights = (fun _ _ -> 0.);
    rounds_weights = false;
    float64 = false;
  }

(* The prime factors of [n], least first. *)
let rec prime_factors n d =
  if n <= 1 then []
  else if d * d > n then [ n ]
  else if n mod d = 0 then d :: prime_factors (n / d) d
  else prime_factors n (d + 1)

let pow2_above n =
  let rec go p = if p >= n then p else go (2 * p) in
  go 1

(* nx_cpu.mli's transforms: e(n) = 8 Σ p^(3/2) + 8 over n's prime factors,
   or 6 e(m) + 26 for Bluestein's convolution of m points, the least power
   of two at least 2n - 2, where a prime factor exceeds 250; a real line of
   even n >= 512 through n / 2 complex points, e(n/2) + 8. *)
let cpu_transform =
  let rec e n =
    let ps = prime_factors n 2 in
    if List.exists (fun p -> p > 250) ps then
      (6. *. e (pow2_above ((2 * n) - 2))) +. 26.
    else List.fold_left (fun s p -> s +. (8. *. (Float.of_int p ** 1.5))) 8. ps
  in
  fun axis n ->
    match axis with
    | (R2c_last | C2r_last) when n mod 2 = 0 && n >= 512 -> e (n / 2) +. 8.
    | _ -> e n

(* nx_cuda.mli's transforms: e(n) = 5.35 log₂ n for a 7-smooth n and
   91 log₂ n + 236 for another; along a real last axis of even n,
   e(n/2) + 11 (r2c) or e(n/2) + 20 (c2r). *)
let cuda_transform =
  let e n =
    let log2 = Float.log2 (Float.of_int (Int.max n 1)) in
    if List.for_all (fun p -> p <= 7) (prime_factors n 2) then 5.35 *. log2
    else (91. *. log2) +. 236.
  in
  fun axis n ->
    match axis with
    | R2c_last when n mod 2 = 0 -> e (n / 2) +. 11.
    | C2r_last when n mod 2 = 0 -> e (n / 2) +. 20.
    | _ -> e n

let under target =
  {
    name = "cpu/" ^ target;
    kernels = (module Nx_cpu);
    device = Rig.host;
    computes = every_kind;
    arith = (fun _ -> true);
    around = (fun f -> Nx_cpu.with_target target f);
    attention = Some cpu_attention;
    lane_order = true;
    transform_factor = cpu_transform;
    scan_order = true;
    contract_sums = Blocks;
    underflow = Gradual;
  }

let cpus = List.map under Nx_cpu.targets

(* The best table, which nx.cpu runs from the start: the last. *)
let cpu = under (List.nth Nx_cpu.targets (List.length Nx_cpu.targets - 1))

(* nx.cuda on GPU 0 of the machine's NVIDIA GPUs, opened by each rig driver
   that reaches it: CUDA's library, and NVIDIA's kernel driver through rig.nv.
   nx_cuda.mli states it computes every kind at every dtype. *)
let nvidia ~name open_ =
  match open_ () with
  | Error _ -> []
  | Ok d when not (Nx_cuda.computes_on d) -> []
  | Ok d ->
      [
        {
          name;
          kernels = (module Nx_cuda);
          device = d;
          computes = every_kind;
          arith = (fun _ -> true);
                around = (fun f -> f ());
          attention = Some cuda_attention;
          lane_order = true;
          transform_factor = cuda_transform;
          scan_order = false;
          contract_sums = Blocks;
          underflow = Gradual;
        };
      ]

(* Devices *)

(* The buffer's bytes up to the end of [a]'s span move whole, so that [a]'s
   layout, offset and gaps included, reads the copy as it read the source:
   a stepped view stays stepped on the device. *)
let on b a =
  if Rig.equal (Nx_array.device a) b.device then a
  else
    let dt = Nx_array.dtype a and l = Nx_array.layout a in
    let _, hi = Nx_array.Layout.span l in
    let n = Nx_array.Dtype.bytes dt hi in
    let bytes =
      Nx_array.v Nx_array.Dtype.Uint8
        (Nx_array.Layout.v ~strides:[| 1 |] [| n |])
        (Nx_array.buffer a)
    in
    let moved = Nx_array.to_device b.device bytes in
    Nx_array.v dt l (Nx_array.buffer moved)

let gapped l =
  let lo, hi = Nx_array.Layout.span l in
  let reached = ref 1 in
  for i = 0 to Nx_array.Layout.rank l - 1 do
    if Nx_array.Layout.stride l i <> 0 then
      reached := !reached * Iarray.get (Nx_array.Layout.shape l) i
  done;
  Nx_array.Layout.numel l > 0 && (lo > 0 || hi - lo > !reached)

let host a =
  if Rig.equal (Nx_array.device a) Rig.host then a
  else Nx_array.to_device Rig.host a

(* Opened at the first call, so that an executable that links this module
   but runs no nx.cuda group, such as nx.cpu's suites, which need not hold
   the GPU's lock, opens no GPU. A GPU that does not open is absent, as on
   a machine without one or with its device nodes hidden. *)
let gpus =
  lazy
    (let cuda () = Rig.open_ { (Rig_cuda.gpu 0) with name = "CUDA:0" } in
     if Sys.getenv_opt "NX_KERNELS" = Some "cpu" then []
     else nvidia ~name:"cuda" cuda)

let gpus () = Lazy.force gpus
let backends () = cpu :: gpus ()

let nv =
  lazy
    (let nv () = Rig.open_ { (Rig_nv_nvidia.gpu 0) with name = "NV:0" } in
     match gpus () with
     | [] -> None
     | _ :: _ -> List.nth_opt (nvidia ~name:"cuda/nv" nv) 0)

let nv () = Lazy.force nv

(* nx_amd.mli's transforms: nx_cuda.mli's bound. *)
let amd_transform = cuda_transform

(* nx.amd on GPU 0 of the machine's AMD GPUs, through Linux's amdgpu
   driver, opened at the first call. nx_amd.mli states it computes every
   kind at every dtype, its reductions in nx.cpu's lane order and its scans
   in nx.cpu's chunks, and every transform; it declines every attention. *)
let amd =
  lazy
    (     if Sys.getenv_opt "NX_KERNELS" = Some "cpu" then None
     else
       match Rig.open_ (Rig_amd_amdgpu.gpu 0) with
       | Error _ -> None
       | Ok d when not (Nx_amd.computes_on d) -> None
       | Ok d ->
           Some
             {
               name = "amd";
               kernels = (module Nx_amd);
               device = d;
               computes = (fun _ _ -> true);
               arith = (fun _ -> true);
               around = (fun f -> f ());
               attention = None;
               lane_order = true;
               transform_factor = amd_transform;
               scan_order = true;
               contract_sums = Running;
               underflow = Gradual;
             })

let amd () = Lazy.force amd

(* nx_metal.mli's transforms, those of lines 7-smooth, Rader's or Bluestein's
   of m up to 2^20: e(n) = 5.35 log₂ n for a 7-smooth n, 91 log₂ n + 236 for
   another, and along an r2c's or c2r's last axis of even n, e(n/2) + 11 or
   + 20. *)
let metal_transform axis n =
  let module Fft = Nx_metal.Fft in
  let e n =
    let log2 = Float.log2 (Float.of_int (Int.max n 1)) in
    if List.for_all (fun p -> p <= 7) (prime_factors n 2) then 5.35 *. log2
    else (91. *. log2) +. 236.
  in
  let halved =
    match axis with
    | R2c_last | C2r_last -> n mod 2 = 0
    | Complex -> false
  in
  let line = if halved then n / 2 else n in
  (if n < 0 then invalid_arg "nx.metal computes no other transform");
  (if line > 0 then
     match (Fft.line line ~real:halved).how with
     | Bluestein m when m > Fft.bluestein_most ->
         invalid_arg "nx.metal computes no other transform"
     | Smooth | Rader | Bluestein _ -> ());
  match axis with
  | R2c_last when halved -> e (n / 2) +. 11.
  | C2r_last when halved -> e (n / 2) +. 20.
  | Complex | R2c_last | C2r_last -> e n

(* nx.metal on the machine's Metal GPU 0, opened at the first call.
   nx_metal.mli states it computes every kind at every dtype, but those
   that compute on a float64 or complex128 value: it moves their bits, by
   a Copy, a Bitcast, a Fill or a Where, and casts between dtypes it
   computes on. Its reductions and scans associate as nx.cpu's do. It
   declines a float64 attention and every transform but the complex64 c2c,
   and the float32 r2c and c2r, of axes whose lines run 7-smooth, Rader's or
   Bluestein's of m up to 2^20, bounded as nx.amd's. Its bound adds c n 2^-126
   for flushed subnormals, which the laws' values in [-1, 1] leave far below
   the first term, so the first alone is a stricter check. *)
let metal =
  lazy
    (let arith : Nx_array.Dtype.any -> bool = function
       | Any (Float64 | Complex128) -> false
       | Any _ -> true
     in
     let moves k dt =
       match k with
       | K1 (Copy | Bitcast) | K0 (Fill _) | K3 Where -> true
       | K0 (Iota _) | K1 _ | K2 _ | K3 _ -> arith dt
     in
     if Sys.getenv_opt "NX_KERNELS" = Some "cpu" then None
     else
       match Rig.open_ (Rig_metal.gpu 0) with
       | Error _ -> None
       | Ok d when not (Nx_metal.computes_on d) -> None
       | Ok d ->
           Some
             {
               name = "metal";
               kernels = (module Nx_metal);
               device = d;
               computes = moves;
               arith;
               around = (fun f -> f ());
               attention = Some metal_attention;
               lane_order = true;
               transform_factor = metal_transform;
               scan_order = true;
               contract_sums = Running;
               underflow = Flush;
             })

let metal () = Lazy.force metal

let for_gpu d =
  List.find_opt
    (fun (module K : Nx_kernel.S) -> K.computes_on d)
    [ (module Nx_cuda); (module Nx_amd); (module Nx_metal) ]

(* Backends a suite declares *)

type declared = { label : string; opened : backend option Lazy.t }

external apple : unit -> bool = "nx_kernels_support_apple"

(* Whether the suite may run on a GPU at all: the one fact, beside the operating
   system, that declaring a group may read, since it reads no device. *)
let gpu_kernels = Sys.getenv_opt "NX_KERNELS" <> Some "cpu"
let declare b = { label = b.name; opened = Lazy.from_val (Some b) }
let later label open_ = Some { label; opened = lazy (open_ ()) }

let declared_cuda =
  if gpu_kernels && not (apple ()) then
    later "cuda" (fun () -> List.nth_opt (gpus ()) 0)
  else None

let declared_nv =
  if gpu_kernels && Sys.unix && not (apple ()) then later "cuda/nv" nv else None

let declared_amd =
  if gpu_kernels && Sys.unix && not (apple ()) then later "amd" amd else None

let declared_metal =
  if gpu_kernels && apple () then later "metal" metal else None

let opened d =
  match Lazy.force d.opened with
  | Some b -> b
  | None -> Windtrap.skip ~reason:(d.label ^ " does not open here") ()

(* Elements as bits *)

let elements (Nx_array.Any x) =
  let module A = Nx_array in
  let module D = Nx_array.Dtype in
  let bytes (type v s) (c : (v, s) A.t) =
    match A.dtype c with
    | D.Bit -> Array.map (fun b -> if b then "\001" else "\000") (A.to_array c)
    | dt when D.bits dt = 4 ->
        Array.map
          (fun v -> String.make 1 (Char.chr v))
          (A.to_array (Option.get (A.bitcast D.Uint4 c)))
    | dt ->
        let w = D.bits dt / 8 in
        let b = A.to_array (Option.get (A.bitcast D.Uint8 c)) in
        Array.init
          (Array.length b / w)
          (fun i -> String.init w (fun j -> Char.chr b.((w * i) + j)))
  in
  bytes (A.copy (host x))

(* Whether [x] and [y], of one dtype and shape, hold the same elements bit
   for bit: their C-contiguous bytes, or a sub-byte array's elements one by
   one. *)
let same_bytes (Nx_array.Any x) (Nx_array.Any y) =
  let module A = Nx_array in
  if A.Dtype.bits (A.dtype x) < 8 then elements (A.Any x) = elements (A.Any y)
  else
    let x = A.copy (host x) and y = A.copy (host y) in
    Rig.Buffer.read (A.buffer x) Bigarray.char (fun a ->
        Rig.Buffer.read (A.buffer y) Bigarray.char (fun b -> a = b))

(* Guard pages *)

type side = Before | After

external guarded_bytes :
  bool ->
  int ->
  int ->
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  * nativeint
  * int = "nx_kernels_support_guarded"

external unguard : nativeint -> int -> unit = "nx_kernels_support_unguard"

let guarded side dt l =
  let lo, hi = Nx_array.Layout.span l in
  let first = lo * Nx_array.Dtype.bits dt / 8 in
  let bytes = Nx_array.Dtype.bytes dt hi in
  let ba, base, total = guarded_bytes (side = After) first bytes in
  Bigarray.Array1.fill (Bigarray.Array1.sub ba first (bytes - first)) '\000';
  let a = Nx_array.v dt l (Rig.Buffer.of_bigarray ba) in
  (a, fun () -> unguard base total)

let guard side x =
  let dt = Nx_array.dtype x and l = Nx_array.layout x in
  let g, free = guarded side dt l in
  let lo, hi = Nx_array.Layout.span l in
  let first = lo * Nx_array.Dtype.bits dt / 8 in
  let bytes a =
    Nx_array.v Nx_array.Dtype.Uint8
      (Nx_array.Layout.v ~offset:first ~strides:[| 1 |]
         [| Nx_array.Dtype.bytes dt hi - first |])
      (Nx_array.buffer a)
  in
  Nx_array.transfer ~src:(bytes x) ~dst:(bytes g);
  (g, free)

(* One-node maps *)

let map (module K : Nx_kernel.S) ~ins n ~dst loads =
  K.map (P.of_node ~ins n) ~dsts:[| Nx_array.Any dst |] loads

let map0 k op ~dst =
  let dt = Nx_array.Dtype.Any (Nx_array.dtype dst) in
  let n = match op with Fill b -> P.Const (dt, b) | Iota i -> P.Coord i in
  map k ~ins:[||] n ~dst [||]

let map1 k op ~dst x =
  let y = Nx_array.Dtype.Any (Nx_array.dtype dst) in
  map k
    ~ins:[| Nx_array.Dtype.Any (Nx_array.dtype x) |]
    (Op1 (op, y, 0)) ~dst [| Nx_kernel.Plain x |]

let map2 k op ~dst x y =
  let d = Nx_array.Dtype.Any (Nx_array.dtype x) in
  map k ~ins:[| d; d |] (Op2 (op, 0, 1)) ~dst [| Nx_kernel.Plain x; Plain y |]

let map3 k op ~dst c x y =
  let d = Nx_array.Dtype.Any (Nx_array.dtype x) in
  map k
    ~ins:[| Nx_array.Dtype.Any (Nx_array.dtype c); d; d |]
    (Op3 (op, 0, 1, 2)) ~dst [| Nx_kernel.Plain c; Plain x; Plain y |]

(* Device memory *)

let settled d =
  for _ = 1 to 4 do
    Gc.full_major ();
    Rig.free_cache d
  done;
  Rig.allocated d

let loop_bytes d n f =
  f ();
  let before = settled d in
  Array.init n (fun _ ->
      f ();
      Rig.allocated d - before)

(* Address space *)

external cap_memory : int -> bool = "nx_kernels_support_cap_memory"

(* Orders of a contraction's sum *)

(* The stub reads flat doubles, which a float array is only under a compiler
   built with flat float arrays, and a Float.Array.t under every one. *)
external ordered_into :
  Float.Array.t array ->
  Float.Array.t array ->
  Float.Array.t ->
  int ->
  Float.Array.t ->
  unit = "nx_kernels_support_ordered"
[@@noalloc]

let flat = Float.Array.map_from_array Fun.id

(* Float arrays by physical identity. *)
module Same = Hashtbl.Make (struct
  type t = float array

  let equal = ( == )
  let hash = Hashtbl.hash
end)

(* [flat] of each array of [xs], each array that several hold flattened once: a
   contraction's outputs share the factors of a row of a and of a column of b.
   Flattened per output, 257 × 260 outputs of depth 1030 took 1.1 GB. *)
let flat_shared xs =
  let seen = Same.create 64 in
  Array.map
    (fun x ->
      match Same.find_opt seen x with
      | Some f -> f
      | None ->
          let f = flat x in
          Same.add seen x f;
          f)
    xs

let ordered ~chain ~f32 ~init a b =
  let flags = (if f32 then 1 else 0) lor if chain then 2 else 0 in
  let init = flat (Option.value init ~default:[||]) in
  let sums = Float.Array.make (Array.length a) 0. in
  ordered_into (flat_shared a) (flat_shared b) init flags sums;
  Float.Array.map_to_array Fun.id sums
