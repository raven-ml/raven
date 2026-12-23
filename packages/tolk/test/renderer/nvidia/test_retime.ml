(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kernels of NVIDIA's compiler, settled again, on a GPU: they leave the same
   bits. Between them they have every class of time, and what tolk's own lists
   have none of: calls, float64 divisions, registers that a warp shares. *)

open Windtrap
open Tolk
open On_gpu

let source =
  {|#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __noinline__ float steps(float x, int n) {
  while (n-- > 0 && x < 1e6f) x = x * 1.5f + 1.0f;
  return x;
}

extern "C" __global__ void scalars(unsigned *out, const unsigned *in, int n) {
  __shared__ unsigned shared[32];
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned a = in[t], b = in[t ^ 1], c = 0;
  shared[threadIdx.x] = a;
  __syncthreads();
  for (int i = 0; i < (n & 15); i++)
    c = c * 31 + shared[(threadIdx.x + i) % blockDim.x] + (a ^ i) ^ b << 3;
  unsigned long long wide = (unsigned long long)a * b + c;
  wide = wide / (b | 1) + (wide << (a & 15)) + wide % ((a & 1023) + 3);
  float x = (a & 0xffff) * 0.25f + 1.0f, y = (b & 0xfff) + 0.5f;
  float f = __fsqrt_rn(x) + __frcp_rn(y) + sinf(x) * exp2f(-y) +
            steps(y, a & 7) + fmodf(x, y);
  double d = (double)a / (b | 1) + sqrt((double)x);
  d = d * d - fma(d, (double)y, (double)f);
  __half h = __half(x) * __half(y) + __half(0.5f);
  h = h < __half(3.0f) ? h + __half(1.0f) : __hisnan(h) ? __half(2.0f) : h * h;
  __half2 hh = __hfma2(__half2(h, __half(x)), __half2(__half(y), h), __half2(h, h));
  __nv_bfloat16 bf = __nv_bfloat16(x) + __nv_bfloat16(f);
  out += 16 * t;
  *(unsigned long long *)out = wide;
  *(double *)(out + 2) = d;
  *(double *)(out + 4) = d > (double)c ? d : (double)c;
  out[6] = c;
  *(float *)(out + 7) = f;
  out[8] = *(unsigned short *)&h;
  out[9] = *(unsigned *)&hh;
  out[10] = *(unsigned short *)&bf;
  *(float *)(out + 11) = c & 2 ? __half2float(h) * 2.0f : (int)d;
}

extern "C" __global__ void products(float *out, const unsigned *in, int n) {
  __shared__ __align__(16) unsigned shared[128];
  unsigned t = threadIdx.x, *p = shared + 4 * t, a[4], b[2];
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"((unsigned)__cvta_generic_to_shared(p)), "l"(in + 4 * t));
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;");
  __syncthreads();
  for (int i = 0; i < 4; i++) a[i] = p[i] & 0x3fff3fff;
  b[0] = a[1] ^ 0x1010;
  b[1] = a[2] ^ 0x80000000;
  float c[4] = {1, 2, 3, 4};
  for (int i = 0; i < 3; i++) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[3]), "r"(b[0]));
  }
  for (int i = 0; i < 4; i++) out[4 * t + i] = c[i] * 0.5f;
}

extern "C" __global__ void remainders(unsigned *out, const unsigned *in, int n) {
  int five = n % 5 + (((n % 5 != 0) & (n < 0)) ? 5 : 0);
  long long odd = 4ll * n | 1;
  long long twenty = odd % 20 + (((odd % 20 != 0) & (n < 0)) ? 20 : 0);
  out[0] = in[five] * in[twenty];
}

extern "C" __global__ void quotients(double *out, const unsigned *in, int n) {
  int rest = (n & 7) + 3;
  double total = 0;
  for (int i = 0; i < rest; i++) total += in[rest + i] / 3.0;
  out[0] = total;
  out[1] = (float)(in[1] & 255) / (float)(in[rest] & 255);
}
|}

(* Each kernel with its blocks and the threads of one. *)
let kernels =
  [
    ("scalars", (3, 32));
    ("products", (1, 32));
    ("remainders", (1, 1));
    ("quotients", (1, 1));
  ]

(* The threads, and the most words that one reads and writes. *)
let count = 96
let words = 16

let compile d =
  let arch = Printf.sprintf "sm_%d" (sm_of d) in
  match Compiler_cuda.nvrtc ~ptx:false arch with
  | c -> Renderer.Compiler.compile c source
  | exception Failure reason -> skip ~reason ()

let settled code =
  let code = Retime.code code in
  Retime.check code;
  code

(* What the instructions of [cubin] do with their registers, by name. *)
let uses cubin =
  let found = ref [] in
  let add code =
    let words, _ = Retime.words code in
    let of_word { Ptxas.touched = { reads; writes; _ }; _ } =
      List.iter (fun (_, u) -> found := u :: !found) (reads @ writes)
    in
    Array.iter of_word words;
    code
  in
  ignore (Retime.cubin add cubin);
  List.sort_uniq compare (List.map Ptxas.use_name !found)

let timed =
  [
    "alu";
    "fma";
    "wide";
    "half";
    "half_alu";
    "half_f32";
    "product 8";
    "product 16";
    "double";
    "late";
    "memory";
    "flag of alu";
    "flag of fma";
    "flag of half_alu";
    "flag of double";
    "flag of late";
    "guard";
    "barrier";
    "commit";
  ]

let same_bits device =
  let d = lazy (device ()) in
  let cubins =
    lazy
      (let d = Lazy.force d in
       let theirs = compile d in
       let reached = uses theirs in
       equal (list string) timed
         (List.filter (fun u -> List.mem u reached) timed);
       let load cubin =
         let load (name, _) =
           (name, Gpu_launch.load d cubin ~name ~listing:(name ^ " of NVRTC's"))
         in
         let loaded = List.map load kernels in
         fun name -> List.assoc name loaded
       in
       (load theirs, load (Retime.cubin settled theirs)))
  in
  let word =
    Gen.(frequency [ (3, int_range 0 0xffff_ffff); (1, int_range 0 99) ])
  in
  prop ~count:20 "a compiler's kernels, settled again, leave the same bits"
    Gen.(
      pair
        (int_range (-0x8000_0000) 0x7fff_ffff)
        (array ~size:(constant (4 * count)) word))
    (fun (n, given) ->
      let d = Lazy.force d and theirs, ours = Lazy.force cubins in
      let given =
        let b = Bytes.create (4 * Array.length given) in
        let set k x = Bytes.set_int32_le b (4 * k) (Int32.of_int x) in
        Array.iteri set given;
        buffer d (Bytes.unsafe_to_string b)
      in
      let params = String.sub (word64 (Int64.of_int n)) 0 4 in
      let left (blocks, threads) k =
        let out = buffer d (String.make (4 * words * count) '\xff') in
        List.hd (launch k ~blocks ~threads ~params ~outs:[ out ] [ given ])
      in
      let agree (name, grid) =
        equal ~msg:name string (left grid (theirs name)) (left grid (ours name))
      in
      List.iter agree kernels)

let () =
  exit @@ run "Nvidia's times" (on_each (fun device -> [ same_bits device ]))
