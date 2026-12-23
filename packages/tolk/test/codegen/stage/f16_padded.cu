typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
#include <cuda_fp16.h>
__device__ __forceinline__ void tg_cp_async(void *d, const void *s, int ignore) { asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0; cp.async.cg.shared.global [%0], [%1], 16, p; }" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s), "r"(ignore) : "memory"); }
struct __align__(16) half8 { half x, y, z, w, a, b, c, d; }; __device__ half8 make_half8(half x, half y, half z, half w, half a, half b, half c, half d) { half8 r={x, y, z, w, a, b, c, d}; return r; }
struct __align__(8) half4 { half x, y, z, w; }; __device__ half4 make_half4(half x, half y, half z, half w) { half4 r={x, y, z, w}; return r; }
__device__ float4 __WMMA_8_16_16_f16_f32(half8 a, half4 b, float4 c){
  int *a_pk = (int *)(&a), *b_pk = (int *)(&b), *c_pk = (int *)(&c);
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      "{%0, %1, %2, %3}, {%4, %5, %6, %7},"
      "{%8, %9}, {%0, %1, %2, %3};"
    : "+r"(c_pk[0]), "+r"(c_pk[1]), "+r"(c_pk[2]), "+r"(c_pk[3])
    : "r"(a_pk[0]), "r"(a_pk[1]), "r"(a_pk[2]), "r"(a_pk[3]), "r"(b_pk[0]), "r"(b_pk[1]));
  return c;
}
extern "C" __global__ void __launch_bounds__(128) r_2_4_2_2_32_2_2_2_2_2(float* data0_3968, half* data1_3472, half* data2_3584) {
  float buf0[4];
  __shared__ __align__(16) half buf1[2048];
  __shared__ __align__(16) half buf2[1024];
  int gidx0 = blockIdx.x; /* 4 */
  int lidx0 = threadIdx.x; /* 32 */
  int lidx1 = threadIdx.y; /* 2 */
  int lidx2 = threadIdx.z; /* 2 */
  int alu0 = ((lidx2<1)?1:0);
  int alu1 = (lidx1<<8);
  int alu2 = (lidx0>>1);
  int alu3 = (lidx0>>3);
  int alu4 = (lidx0&1);
  int alu5 = ((alu2<<4)+alu1+(((alu3&1)^alu4)<<3));
  int alu6 = (lidx1<<10);
  int alu7 = (gidx0<<4);
  int alu8 = ((alu2<<6)+alu6+((alu4<<3)+alu7));
  for (int Lidx5 = 0; Lidx5 < alu0; Lidx5++) {
    half8 val0 = (*((half8*)((data2_3584+alu8))));
    tg_cp_async(((half8*)((buf2+alu5))), ((half8*)((data2_3584+alu8))), 0);
  }
  int gidx1 = blockIdx.y; /* 2 */
  half8 cast0 = make_half8(((half)(0.0f)),((half)(0.0f)),((half)(0.0f)),((half)(0.0f)),((half)(0.0f)),((half)(0.0f)),((half)(0.0f)),((half)(0.0f)));
  int alu11 = (lidx0>>2);
  int alu12 = (lidx0&3);
  int alu13 = ((lidx1*448)+(lidx2*896)+(alu11*56)+((alu12<<3)+(gidx1*1792)));
  int alu14 = ((gidx1<<5)+alu11);
  bool alu15 = ((alu14+(lidx2<<4)+(lidx1<<3))<62);
  half8 val1 = (alu15?*((half8*)((data1_3472+alu13))):cast0);
  int alu16 = (alu11<<5);
  int alu17 = (alu1+(lidx2<<9)+alu16+((alu3^alu12)<<3));
  tg_cp_async(((half8*)((buf1+alu17))), ((half8*)((data1_3472+alu13))), !(alu15));
  asm volatile("cp.async.wait_all;" ::: "memory"); __syncthreads();
  int alu20 = (alu16+(lidx1<<9));
  int alu21 = (alu12<<1);
  int alu22 = (lidx1<<4);
  *(buf0+0) = 0.0f;
  *(buf0+1) = 0.0f;
  *(buf0+2) = 0.0f;
  *(buf0+3) = 0.0f;
  for (int Lidx3 = 0; Lidx3 < 2; Lidx3++) {
    bool alu27 = (Lidx3<1);
    for (int Lidx6 = 0; Lidx6 < alu0; Lidx6++) {
      half8 val2 = ((alu27&((alu22+alu2)<24))?*((half8*)((data2_3584+(alu8+2048)))):cast0);
      tg_cp_async(((half8*)((buf2+(alu5+(Lidx3*-512)+512)))), ((half8*)((data2_3584+(alu8+2048)))), !((alu27&((alu22+alu2)<24))));
    }
    half8 val3 = ((alu27&(alu12<3)&alu15)?*((half8*)((data1_3472+(alu13+32)))):cast0);
    int alu30 = ((((alu2&1)^lidx2)<<3)+(alu12<<5)+alu11+(Lidx3<<9));
    tg_cp_async(((half8*)((buf1+(alu17+(Lidx3*-1024)+1024)))), ((half8*)((data1_3472+(alu13+32)))), !((alu27&(alu12<3)&alu15)));
    half val4 = (*(buf2+(alu30+128)));
    half val5 = (*(buf2+(alu30+144)));
    half val6 = (*(buf2+(alu30+16)));
    half val7 = (*(buf2+(alu30+256)));
    half val8 = (*(buf2+(alu30+272)));
    half val9 = (*(buf2+(alu30+384)));
    half val10 = (*(buf2+(alu30+400)));
    half val11 = (*(buf2+alu30));
    int alu32 = (Lidx3<<10);
    int alu33 = (alu20+(alu3<<3)+alu21+alu32);
    half2 val12 = (*((half2*)((buf1+(alu33+256)))));
    int alu34 = (alu20+((alu3^1)<<3)+alu21+alu32);
    half2 val13 = (*((half2*)((buf1+(alu34+256)))));
    int alu35 = (alu20+((alu3^2)<<3)+alu21+alu32);
    half2 val14 = (*((half2*)((buf1+(alu35+256)))));
    int alu36 = (alu20+((alu3^3)<<3)+alu21+alu32);
    half2 val15 = (*((half2*)((buf1+(alu36+256)))));
    half2 val16 = (*((half2*)((buf1+alu33))));
    half2 val17 = (*((half2*)((buf1+alu34))));
    half2 val18 = (*((half2*)((buf1+alu35))));
    half2 val19 = (*((half2*)((buf1+alu36))));
    float4 wmma0 = __WMMA_8_16_16_f16_f32(make_half8(val16.x,val16.y,val12.x,val12.y,val17.x,val17.y,val13.x,val13.y), make_half4(val11,val6,val4,val5), make_float4((*(buf0+0)),(*(buf0+1)),(*(buf0+2)),(*(buf0+3))));
    float4 wmma1 = __WMMA_8_16_16_f16_f32(make_half8(val18.x,val18.y,val14.x,val14.y,val19.x,val19.y,val15.x,val15.y), make_half4(val7,val8,val9,val10), wmma0);
    *(buf0+0) = wmma1.x;
    *(buf0+1) = wmma1.y;
    *(buf0+2) = wmma1.z;
    *(buf0+3) = wmma1.w;
    asm volatile("cp.async.wait_all;" ::: "memory"); __syncthreads();
  }
  int alu43 = (((alu14+alu22)<54)?1:0);
  int alu44 = ((alu11<<6)+(gidx1<<11)+alu6+(alu21+alu7+(lidx2<<3)));
  for (int Lidx4 = 0; Lidx4 < alu43; Lidx4++) {
    *((float2*)((data0_3968+(alu44+512)))) = make_float2((*(buf0+2)),(*(buf0+3)));
  }
  *((float2*)((data0_3968+alu44))) = make_float2((*(buf0+0)),(*(buf0+1)));
}