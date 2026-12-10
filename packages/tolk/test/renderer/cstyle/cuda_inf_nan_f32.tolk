# tolk D27 D88 D342 golden=77495956cea89efdf21c21f8b740a472
typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
__device__ __forceinline__ float tg_opaque(float z) { asm("" : "+f"(z)); return z; }
__device__ __forceinline__ double tg_opaque(double z) { asm("" : "+d"(z)); return z; }
extern "C" __global__ void __launch_bounds__(4) E_4_4(float* data0_16, float* data1_16) {
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((float4*)((data1_16+alu0))));
  float alu1 = ((val0.x<-1.0f)?tg_bitcast<float>((uint)(0x7fc00000u)):val0.x);
  float alu2 = ((tg_opaque(0.0f)<val0.x)?val0.x:((float)(INFINITY)));
  float alu3 = ((val0.x<1.0f)?((float)(-INFINITY)):val0.x);
  float alu4 = ((val0.y<-1.0f)?tg_bitcast<float>((uint)(0x7fc00000u)):val0.y);
  float alu5 = ((tg_opaque(0.0f)<val0.y)?val0.y:((float)(INFINITY)));
  float alu6 = ((val0.y<1.0f)?((float)(-INFINITY)):val0.y);
  float alu7 = ((val0.z<-1.0f)?tg_bitcast<float>((uint)(0x7fc00000u)):val0.z);
  float alu8 = ((tg_opaque(0.0f)<val0.z)?val0.z:((float)(INFINITY)));
  float alu9 = ((val0.z<1.0f)?((float)(-INFINITY)):val0.z);
  float alu10 = ((val0.w<-1.0f)?tg_bitcast<float>((uint)(0x7fc00000u)):val0.w);
  float alu11 = ((tg_opaque(0.0f)<val0.w)?val0.w:((float)(INFINITY)));
  float alu12 = ((val0.w<1.0f)?((float)(-INFINITY)):val0.w);
  *((float4*)((data0_16+alu0))) = make_float4((alu2+alu1+alu3),(alu5+alu4+alu6),(alu8+alu7+alu9),(alu11+alu10+alu12));
}
