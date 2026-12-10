# tolk D27 D88 D342 golden=1f69fb4a515f2ba42f7d8cb77b4b46ee
typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
__device__ __forceinline__ float tg_opaque(float z) { asm("" : "+f"(z)); return z; }
__device__ __forceinline__ double tg_opaque(double z) { asm("" : "+d"(z)); return z; }
extern "C" __global__ void __launch_bounds__(4) E_4_4(double* data0_16, double* data1_16) {
  int lidx0 = threadIdx.x; /* 4 */
  int alu0 = (lidx0<<2);
  int alu1 = (alu0+1);
  double val0 = (*(data1_16+alu1));
  int alu2 = (alu0+2);
  double val1 = (*(data1_16+alu2));
  int alu3 = (alu0+3);
  double val2 = (*(data1_16+alu3));
  double val3 = (*(data1_16+alu0));
  double alu4 = ((val0<-1.0)?tg_bitcast<double>((unsigned long)(0x7ff8000000000000ul)):val0);
  double alu5 = ((tg_opaque(0.0)<val0)?val0:((double)(INFINITY)));
  double alu6 = ((val0<1.0)?((double)(-INFINITY)):val0);
  double alu7 = ((val1<-1.0)?tg_bitcast<double>((unsigned long)(0x7ff8000000000000ul)):val1);
  double alu8 = ((tg_opaque(0.0)<val1)?val1:((double)(INFINITY)));
  double alu9 = ((val1<1.0)?((double)(-INFINITY)):val1);
  double alu10 = ((val2<-1.0)?tg_bitcast<double>((unsigned long)(0x7ff8000000000000ul)):val2);
  double alu11 = ((tg_opaque(0.0)<val2)?val2:((double)(INFINITY)));
  double alu12 = ((val2<1.0)?((double)(-INFINITY)):val2);
  double alu13 = ((val3<-1.0)?tg_bitcast<double>((unsigned long)(0x7ff8000000000000ul)):val3);
  double alu14 = ((tg_opaque(0.0)<val3)?val3:((double)(INFINITY)));
  double alu15 = ((val3<1.0)?((double)(-INFINITY)):val3);
  *(data0_16+alu1) = (alu5+alu4+alu6);
  *(data0_16+alu2) = (alu8+alu7+alu9);
  *(data0_16+alu3) = (alu11+alu10+alu12);
  *(data0_16+alu0) = (alu14+alu13+alu15);
}
