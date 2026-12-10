# tolk D27 D88 D342 golden=1d591f4f2348bf69786b018045a16efc
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, float* data1_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((float4*)((data1_16+alu0))));
  float alu1 = ((val0.x<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0.x);
  float alu2 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<val0.x)?val0.x:((float)(INFINITY)));
  float alu3 = ((val0.x<1.0f)?((float)(-INFINITY)):val0.x);
  float alu4 = ((val0.y<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0.y);
  float alu5 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<val0.y)?val0.y:((float)(INFINITY)));
  float alu6 = ((val0.y<1.0f)?((float)(-INFINITY)):val0.y);
  float alu7 = ((val0.z<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0.z);
  float alu8 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<val0.z)?val0.z:((float)(INFINITY)));
  float alu9 = ((val0.z<1.0f)?((float)(-INFINITY)):val0.z);
  float alu10 = ((val0.w<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0.w);
  float alu11 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<val0.w)?val0.w:((float)(INFINITY)));
  float alu12 = ((val0.w<1.0f)?((float)(-INFINITY)):val0.w);
  *((float4*)((data0_16+alu0))) = make_float4((alu2+alu1+alu3),(alu5+alu4+alu6),(alu8+alu7+alu9),(alu11+alu10+alu12));
}
