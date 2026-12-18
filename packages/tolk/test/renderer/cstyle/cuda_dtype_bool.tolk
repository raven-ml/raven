# tolk D88 golden=469f29ea60f4cb0d8726061d99475f33
typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
__device__ __forceinline__ float tg_opaque(float z) { asm("" : "+f"(z)); return z; }
__device__ __forceinline__ double tg_opaque(double z) { asm("" : "+d"(z)); return z; }
extern "C" __global__ void __launch_bounds__(4) E_4_4(float* data0_16, float* data1_16, unsigned char* data2_16) {
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((float4*)((data1_16+alu0))));
  unsigned char val1 = (*(data2_16+alu0));
  unsigned char val2 = (*(data2_16+(alu0+1)));
  unsigned char val3 = (*(data2_16+(alu0+2)));
  unsigned char val4 = (*(data2_16+(alu0+3)));
  *((float4*)((data0_16+alu0))) = make_float4(((float)(((val0.x!=tg_opaque(0.0f))&(val1!=((unsigned char)(0u)))))),((float)(((val0.y!=tg_opaque(0.0f))&(val2!=((unsigned char)(0u)))))),((float)(((val0.z!=tg_opaque(0.0f))&(val3!=((unsigned char)(0u)))))),((float)(((val0.w!=tg_opaque(0.0f))&(val4!=((unsigned char)(0u)))))));
}
