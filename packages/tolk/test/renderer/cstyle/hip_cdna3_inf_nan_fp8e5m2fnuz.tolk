# tolk D27 D88 D342 golden=b792523dc2d32f2f0cb1007dfcfd0aad
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
typedef long unsigned int size_t;
typedef unsigned char hip_bf8;
typedef unsigned char hip_fp8;
static inline __attribute__((device)) unsigned char f32_to_fp8(float v, int is_bf8) {
  v = (((*(unsigned*)&v)&0x7F800000)!=0x7F800000)?__builtin_amdgcn_fmed3f(v,is_bf8?57344.0f:240.0f,is_bf8?-57344.0f:-240.0f) : v;
  return (unsigned char)(is_bf8?__builtin_amdgcn_cvt_pk_bf8_f32(v,v,0,false):__builtin_amdgcn_cvt_pk_fp8_f32(v,v,0,false));
}
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
typedef hip_bf8 hip_bf84 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) hip_bf84 make_hip_bf84(hip_bf8 x, hip_bf8 y, hip_bf8 z, hip_bf8 w) { return { x, y, z, w }; }
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(hip_bf8* data0_16, hip_bf8* data1_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  hip_bf84 val0 = (*((hip_bf84*)((data1_16+alu0))));
  float cast0 = __builtin_amdgcn_cvt_f32_bf8((unsigned int)val0.x, 0);
  float cast1 = __builtin_amdgcn_cvt_f32_bf8((unsigned int)val0.y, 0);
  float cast2 = __builtin_amdgcn_cvt_f32_bf8((unsigned int)val0.z, 0);
  float cast3 = __builtin_amdgcn_cvt_f32_bf8((unsigned int)val0.w, 0);
  hip_bf8 alu1 = ((cast0<-1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.x);
  hip_bf8 alu2 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast0)?val0.x:__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)));
  hip_bf8 alu3 = ((cast1<-1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.y);
  hip_bf8 alu4 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast1)?val0.y:__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)));
  hip_bf8 alu5 = ((cast2<-1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.z);
  hip_bf8 alu6 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast2)?val0.z:__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)));
  hip_bf8 alu7 = ((cast3<-1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.w);
  hip_bf8 alu8 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast3)?val0.w:__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)));
  hip_bf8 alu9 = ((cast0<1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.x);
  hip_bf8 alu10 = ((cast1<1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.y);
  hip_bf8 alu11 = ((cast2<1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.z);
  hip_bf8 alu12 = ((cast3<1.0f)?__builtin_bit_cast(hip_bf8, (unsigned char)(0x80u)):val0.w);
  *((hip_bf84*)((data0_16+alu0))) = make_hip_bf84(f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu2, 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu1, 0)), 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu9, 0)), 1),f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu4, 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu3, 0)), 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu10, 0)), 1),f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu6, 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu5, 0)), 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu11, 0)), 1),f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu8, 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu7, 0)), 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)alu12, 0)), 1));
}
