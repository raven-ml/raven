# tolk D88 golden=cda428506bc8de57644ddb1d9825c19a
typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
__device__ __forceinline__ float tg_opaque(float z) { asm("" : "+f"(z)); return z; }
__device__ __forceinline__ double tg_opaque(double z) { asm("" : "+d"(z)); return z; }
extern "C" __global__ void __launch_bounds__(4) E_4_4(float* data0_16, float* data1_16, bool* data2_16) {
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = (lidx0<<2);
  bool val0 = (*(data2_16+(alu0+1)));
  bool val1 = (*(data2_16+(alu0+2)));
  bool val2 = (*(data2_16+(alu0+3)));
  bool val3 = (*(data2_16+alu0));
  float4 val4 = (*((float4*)((data1_16+alu0))));
  *((float4*)((data0_16+alu0))) = make_float4(((float)(((val4.x!=tg_opaque(0.0f))&val3))),((float)(((val4.y!=tg_opaque(0.0f))&val0))),((float)(((val4.z!=tg_opaque(0.0f))&val1))),((float)(((val4.w!=tg_opaque(0.0f))&val2))));
}
