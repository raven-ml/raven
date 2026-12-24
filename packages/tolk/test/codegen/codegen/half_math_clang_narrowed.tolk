# tolk D126 D141 golden=060ce5b7bcc7d62ccee3d2b98be719f2
typedef __fp16 __fp168 __attribute__((aligned(2),ext_vector_type(8)));
typedef __fp16 __fp1616 __attribute__((aligned(2),ext_vector_type(16)));
typedef float float16 __attribute__((aligned(4),ext_vector_type(16)));
typedef int int16 __attribute__((aligned(4),ext_vector_type(16)));
typedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
#if !__has_builtin(__builtin_elementwise_sqrt)
#define __builtin_elementwise_sqrt tolk_lanes_sqrt
static inline __attribute__((overloadable, always_inline)) __fp1616 tolk_lanes_sqrt(__fp1616 a) { return (__fp1616){__builtin_sqrtf(a[0]), __builtin_sqrtf(a[1]), __builtin_sqrtf(a[2]), __builtin_sqrtf(a[3]), __builtin_sqrtf(a[4]), __builtin_sqrtf(a[5]), __builtin_sqrtf(a[6]), __builtin_sqrtf(a[7]), __builtin_sqrtf(a[8]), __builtin_sqrtf(a[9]), __builtin_sqrtf(a[10]), __builtin_sqrtf(a[11]), __builtin_sqrtf(a[12]), __builtin_sqrtf(a[13]), __builtin_sqrtf(a[14]), __builtin_sqrtf(a[15])}; }
#endif
#if !__has_builtin(__builtin_elementwise_fma)
#define __builtin_elementwise_fma tolk_lanes_fma
static inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }
#endif
__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  __fp168 val2 = (*((__fp168*)((((__fp16*)(val1))+0))));
  __fp168 val3 = (*((__fp168*)((((__fp16*)(val1))+8))));
  unsigned long val4 = (*(((unsigned long*)(args_24))+2));
  __fp168 val5 = (*((__fp168*)((((__fp16*)(val4))+0))));
  __fp168 val6 = (*((__fp168*)((((__fp16*)(val4))+8))));
  float16 cast0 = __builtin_convertvector(((__fp1616)__builtin_shufflevector(val2, val3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)), float16);
  int16 alu0 = (cast0!=cast0);
  float16 alu1 = ((cast0!=((float)(-__builtin_inff())))?cast0:0.0f);
  float16 alu2 = (alu0?0.0f:alu1);
  float16 alu3 = ((cast0!=((float)(__builtin_inff())))?alu2:0.0f);
  float16 alu4 = ((alu3<0.0f)?((float16)(-0.5f)):0.5f);
  int16 cast1 = __builtin_convertvector((alu3+alu4), int16);
  float16 cast2 = __builtin_convertvector(cast1, float16);
  float16 alu5 = (alu3-cast2);
  int16 alu6 = (cast1>>1);
  unsigned_int16 cast3 = __builtin_convertvector((alu6+127), unsigned_int16);
  int16 cast4 = __builtin_convertvector((cast3<<23u), int16);
  unsigned_int16 cast5 = __builtin_convertvector(cast1, unsigned_int16);
  unsigned_int16 cast6 = __builtin_convertvector(alu6, unsigned_int16);
  int16 cast7 = __builtin_convertvector((cast5-cast6), int16);
  unsigned_int16 cast8 = __builtin_convertvector(cast7, unsigned_int16);
  int16 cast9 = __builtin_convertvector((cast8+127u), int16);
  unsigned_int16 cast10 = __builtin_convertvector(cast9, unsigned_int16);
  int16 cast11 = __builtin_convertvector((cast10<<23u), int16);
  float16 alu7 = ((~((cast0<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float16)(0.00015359208919107914f)), alu5, ((float16)(0.0013392627006396651f))), alu5, ((float16)(0.009618384763598442f))), alu5, ((float16)(0.055503472685813904f))), alu5, ((float16)(0.24022644758224487f))), alu5, ((float16)(0.6931471824645996f))), alu5, ((float16)(1.0f)))*((float16)((int16)(cast4)))*((float16)((int16)(cast11)))));
  float16 alu8 = ((cast0<-150.0f)?0.0f:alu7);
  float16 alu9 = (alu0?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu8);
  __fp1616 cast12 = __builtin_convertvector(alu9, __fp1616);
  float16 cast13 = __builtin_convertvector((cast12+__builtin_elementwise_sqrt(((__fp1616)__builtin_shufflevector(val5, val6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)))), float16);
  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(cast13, cast13, 0, 1, 2, 3));
  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(cast13, cast13, 4, 5, 6, 7));
  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(cast13, cast13, 8, 9, 10, 11));
  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(cast13, cast13, 12, 13, 14, 15));
}

