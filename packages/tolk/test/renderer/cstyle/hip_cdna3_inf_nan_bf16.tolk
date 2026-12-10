# tolk D27 D88 D261 D342 golden=2e6ba7e9182664c3d1ee3e15f54329a8
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(__bf16* data0_16, __bf16* data1_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  int alu1 = (alu0+1);
  __bf16 val0 = (*(data1_16+alu1));
  int alu2 = (alu0+2);
  __bf16 val1 = (*(data1_16+alu2));
  int alu3 = (alu0+3);
  __bf16 val2 = (*(data1_16+alu3));
  __bf16 val3 = (*(data1_16+alu0));
  float cast0 = ((float)(val0));
  __bf16 alu4 = ((cast0<-1.0f)?__builtin_bit_cast(__bf16, (unsigned short)(0x7fc0u)):val0);
  __bf16 alu5 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast0)?val0:((__bf16)(INFINITY)));
  __bf16 alu6 = ((cast0<1.0f)?((__bf16)(-INFINITY)):val0);
  float cast1 = ((float)(val1));
  __bf16 alu7 = ((cast1<-1.0f)?__builtin_bit_cast(__bf16, (unsigned short)(0x7fc0u)):val1);
  __bf16 alu8 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast1)?val1:((__bf16)(INFINITY)));
  __bf16 alu9 = ((cast1<1.0f)?((__bf16)(-INFINITY)):val1);
  float cast2 = ((float)(val2));
  __bf16 alu10 = ((cast2<-1.0f)?__builtin_bit_cast(__bf16, (unsigned short)(0x7fc0u)):val2);
  __bf16 alu11 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast2)?val2:((__bf16)(INFINITY)));
  __bf16 alu12 = ((cast2<1.0f)?((__bf16)(-INFINITY)):val2);
  float cast3 = ((float)(val3));
  __bf16 alu13 = ((cast3<-1.0f)?__builtin_bit_cast(__bf16, (unsigned short)(0x7fc0u)):val3);
  __bf16 alu14 = ((({float z = 0.0f; __asm__("" : "+v"(z)); z;})<cast3)?val3:((__bf16)(INFINITY)));
  __bf16 alu15 = ((cast3<1.0f)?((__bf16)(-INFINITY)):val3);
  *(data0_16+alu1) = ((__bf16)((((float)(((__bf16)((((float)(alu5))+((float)(alu4)))))))+((float)(alu6)))));
  *(data0_16+alu2) = ((__bf16)((((float)(((__bf16)((((float)(alu8))+((float)(alu7)))))))+((float)(alu9)))));
  *(data0_16+alu3) = ((__bf16)((((float)(((__bf16)((((float)(alu11))+((float)(alu10)))))))+((float)(alu12)))));
  *(data0_16+alu0) = ((__bf16)((((float)(((__bf16)((((float)(alu14))+((float)(alu13)))))))+((float)(alu15)))));
}
