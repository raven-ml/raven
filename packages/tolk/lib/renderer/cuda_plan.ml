(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

(* sm_89's facts are an RTX 5000 Ada's: its 100 SMs, and a copy's least trip
   from memory, 0.32 us, times one SM's peak fill, 44 GB/s, which is 14080 bytes
   (a microbenchmark of one-stage cp.async copies of 16 bytes on a small grid,
   and of one workgroup's copies a trip; DRAM 533 GB/s). Sustaining 90% of a
   peak takes "about 1.3x" the bytes in flight of minimum latency times peak
   throughput (Volkov, "Understanding Latency Hiding on GPUs",
   UCB/EECS-2016-143, Sec. 6, printed p. 84): 18304. Other parts are unmeasured
   and keep 0. *)
let sm89_units = 100
let sm89_in_flight = 18304

(* sm_89's L2 is that of the part its facts were measured on, fudge's RTX 5000
   Ada: 64 MiB, its CUDA's cudaDevAttrL2CacheSize. Other sm_89 parts hold other
   caches and take the same programs ({!Renderer.t.l2}). *)
let sm89_l2 = 64 * 1024 * 1024

(* The registers the heuristic lets a thread's values hold
   ({!Renderer.t.thread_registers}): a thread holds at most 255 32-bit registers
   on every compute capability ("Maximum number of 32-bit registers per thread",
   the CUDA guide's technical specifications), and past it ptxas spills.
   Measured on sm_89, every kernel ptxas compiled without spilling counted at
   most 261, every spilling one 416 or more (D503). *)
let thread_registers = 255

let capability (target : Helpers.Target.t) =
  let refuse () =
    invalid_arg (Printf.sprintf "%S has no compute capability" target.arch)
  in
  match String.length target.arch with
  | n when n < 3 -> refuse ()
  | n -> (
      match Setting.parse_int (String.sub target.arch 3 (n - 3)) with
      | Some v -> v
      | None -> refuse ())

(* Whether [u] is [+0], or a vector of them: the zero bits a copy that ignores
   its source writes. *)
let is_zero u =
  let zero c =
    (is Op.Const c || (is Op.Cast c && is Op.Const (nth c 0)))
    &&
    match value c with
    | `Int z -> Bigint.(equal z zero)
    | `Float f -> f = 0. && not (Float.sign_bit f)
    | _ -> false
  in
  zero u || (is Op.Stack u && List.for_all zero (src u))

let async_bytes u =
  match (op u, src u) with
  | Op.Store, [ bidx; var ]
    when addrspace bidx = Some Dtype.Local && is Op.Load var ->
      let from = nth var 0 in
      let bytes = Shape.max_numel bidx * Dtype.itemsize (dtype bidx) in
      let zero_or_ungated =
        match src var with
        | [ _ ] -> true
        | [ _; alt; _ ] -> is_zero alt
        | _ -> false
      in
      if
        addrspace from = Some Dtype.Global
        && Shape.max_numel from = Shape.max_numel bidx
        && List.mem bytes [ 8; 16 ]
        && zero_or_ungated
      then Some bytes
      else None
  | _ -> None

let renderer ~name ~async_copy ~launch_members ?(types = Fun.const true)
    ?(cores = Fun.const true) ?seeds ~extra_matcher ~code_for_op ~render ?isa
    ~compiler (target : Helpers.Target.t) =
  let tensor_cores = List.filter cores (Tc.cuda target.arch) in
  let ver = capability target in
  let native dt =
    types dt
    && ((not (Dtype.equal dt Dtype.Float16)) || ver >= 53)
    && ((not (Dtype.equal dt Dtype.Bfloat16)) || ver >= 80)
    && ((not (Dtype.mem dt Dtype.fp8_ocp)) || ver >= 89)
    && not (Dtype.mem dt Dtype.fp8_fnuz)
  in
  (* __hfma "Performs half fused multiply-add in round-to-nearest-even mode ...
     rounding the result once", and likewise of nv_bfloat16 (cuda_fp16.h,
     cuda_bf16.h, CUDA 13.4), where the capability has the type. *)
  let fma dt =
    Dtype.mem dt Dtype.[ Float32; Float64 ]
    || (Dtype.equal dt Dtype.Float16 && ver >= 53)
    || (Dtype.equal dt Dtype.Bfloat16 && ver >= 80)
  in
  let units, in_flight, l2 =
    if ver = 89 then (sm89_units, sm89_in_flight, sm89_l2) else (0, 0, 0)
  in
  (* NVRTC compiles without --ftz, and PTX's float multiplies keep subnormals
     ("By default, subnormal numbers are supported", PTX ISA §9.7.4.4, of half
     precision and bfloat16 too). On an RTX 5000 Ada, gpt-oss-20b's MXFP4 gate
     and up product at 512 tokens took 831 us with its codes decoded through the
     subnormal [2^-127], 888 with a select that avoids it. *)
  let full_rate_subnormals = true in
  (* A block holds at most 1024 threads ("Maximum number of threads per block",
     the CUDA guide's compute capabilities). *)
  let local_threads_max = 1024 in
  Renderer.v ~name ~half8:true ~byte_words:true ~thread_registers
    ~full_rate_subnormals ~launch_members ~launch_args:512
    ~global_max:[ 2147483647; 65535; 65535 ]
    ~local_max:[ 1024; 1024; 64 ] ~local_threads_max ~shared_max:49152
    ~async_copy ~tensor_cores ~units ~in_flight ~l2 ?seeds ~extra_matcher
    ~code_for_op ~native ~fma ~render ?isa ~compiler target
