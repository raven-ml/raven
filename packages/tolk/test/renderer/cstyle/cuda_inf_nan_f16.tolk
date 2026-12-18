# tolk D27 D342 golden=fb0e4398f24100b46804edce765abb8a
typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
#include <cuda_fp16.h>
struct __align__(8) half4 { half x, y, z, w; }; __device__ half4 make_half4(half x, half y, half z, half w) { half4 r={x, y, z, w}; return r; }
extern "C" __global__ void __launch_bounds__(4) E_4_4(half* data0_16, half* data1_16) {
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = (lidx0<<2);
  half4 val0 = (*((half4*)((data1_16+alu0))));
  half alu1 = ((((half)(0.0f))<val0.x)?val0.x:((half)(INFINITY)));
  half alu2 = ((val0.x<((half)(-1.0f)))?tg_bitcast<half>((unsigned short)(0x7e00u)):val0.x);
  half alu3 = ((val0.x<((half)(1.0f)))?((half)(-INFINITY)):val0.x);
  half alu4 = ((((half)(0.0f))<val0.y)?val0.y:((half)(INFINITY)));
  half alu5 = ((val0.y<((half)(-1.0f)))?tg_bitcast<half>((unsigned short)(0x7e00u)):val0.y);
  half alu6 = ((val0.y<((half)(1.0f)))?((half)(-INFINITY)):val0.y);
  half alu7 = ((((half)(0.0f))<val0.z)?val0.z:((half)(INFINITY)));
  half alu8 = ((val0.z<((half)(-1.0f)))?tg_bitcast<half>((unsigned short)(0x7e00u)):val0.z);
  half alu9 = ((val0.z<((half)(1.0f)))?((half)(-INFINITY)):val0.z);
  half alu10 = ((((half)(0.0f))<val0.w)?val0.w:((half)(INFINITY)));
  half alu11 = ((val0.w<((half)(-1.0f)))?tg_bitcast<half>((unsigned short)(0x7e00u)):val0.w);
  half alu12 = ((val0.w<((half)(1.0f)))?((half)(-INFINITY)):val0.w);
  *((half4*)((data0_16+alu0))) = make_half4((alu1+alu2+alu3),(alu4+alu5+alu6),(alu7+alu8+alu9),(alu10+alu11+alu12));
}
