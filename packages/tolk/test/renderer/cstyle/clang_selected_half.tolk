# tolk D151 D342 golden=fe5e923c02f9f5f46bbf97f1a78005eb

__attribute__((min_vector_width(512))) void selected_half(__fp16* restrict data0_2, __fp16* restrict data1_1, float* restrict data2_1, unsigned char* restrict data3_1, __fp16* restrict data4_2) {
  unsigned char val0 = (*(data3_1+0));
  float val1 = (*(data2_1+0));
  __fp16 val2 = (*(data1_1+0));
  __fp16 val3 = __builtin_bit_cast(__fp16, (unsigned short)(((val0!=((unsigned char)(0u)))?__builtin_bit_cast(unsigned short, (__fp16)(*(data4_2+1))):__builtin_bit_cast(unsigned short, (__fp16)(((__fp16)(0.0f)))))));
  __fp16 alu0 = __builtin_bit_cast(__fp16, (unsigned short)(((val0==((unsigned char)(0u)))?__builtin_bit_cast(unsigned short, (__fp16)(((__fp16)(val1)))):__builtin_bit_cast(unsigned short, (__fp16)(val2)))));
  *(data0_2+0) = alu0;
  *(data0_2+1) = val3;
}

