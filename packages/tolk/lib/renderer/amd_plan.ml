(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let fp8s = function
  | "gfx942" -> Dtype.fp8_fnuz
  | "gfx950" | "gfx1200" | "gfx1201" -> Dtype.fp8_ocp
  | _ -> []

let renderer ~name ?thread_registers ?launch_members ?seeds ~extra_matcher
    ~code_for_op ~render ?isa ~compiler (target : Helpers.Target.t) =
  let arch = target.arch in
  let native dt = (not (Dtype.mem dt Dtype.fp8s)) || Dtype.mem dt (fp8s arch) in
  (* V_FMA_F16 is on every GPU here: "D = S0 * S1 + S2", fused (RDNA4 ISA). *)
  let fma dt = Dtype.mem dt Dtype.[ Float16; Float32; Float64 ] in
  (* A wave holds 64 threads on gfx9 and 32 from gfx10, which HIP compiles for
     by default ("AMD devices return 64 for gfx9 and 32 for gfx10 and above",
     HIP's [warpSize]). *)
  let simd_threads =
    if String.starts_with ~prefix:"gfx9" arch then 64 else 32
  in
  (* A workgroup holds at most 1024 threads ("Maximum number of threads per
     block", HIP's hardware features). *)
  let local_threads_max = 1024 in
  (* Only gfx12 needs the launch's limit, though gfx11 reports the same. *)
  let global_max = [ 2147483647; 65535; 65535 ] in
  Renderer.v ~name ~half8:true ~shared_max:65536 ~local_threads_max
    ~simd_threads ?thread_registers ~global_max
    ~global_prod_max:[ 0xFFFFFFFF; 0xFFFFFFFF; 0xFFFFFFFF ]
    ?launch_members ~staging:Waited ~tensor_cores:(Tc.amd arch) ?seeds
    ~extra_matcher ~code_for_op ~native ~fma ~render ?isa ~compiler target
