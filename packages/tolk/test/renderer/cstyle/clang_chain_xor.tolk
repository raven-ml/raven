# tolk D151 golden=7ba021f84a73983b798a86f8015ccf90

__attribute__((min_vector_width(512))) void E(unsigned char* restrict data0_1, unsigned char* restrict data1_1, unsigned char* restrict data2_1, unsigned char* restrict data3_1, unsigned char* restrict data4_1, unsigned char* restrict data5_1, unsigned char* restrict data6_1) {
  unsigned char val0 = (*(data1_1+0));
  unsigned char val1 = (*(data2_1+0));
  unsigned char val2 = (*(data3_1+0));
  unsigned char val3 = (*(data4_1+0));
  unsigned char val4 = (*(data5_1+0));
  unsigned char val5 = (*(data6_1+0));
  *(data0_1+0) = ((unsigned char)(((val0!=((unsigned char)(0u)))^(val1!=((unsigned char)(0u)))^(val2!=((unsigned char)(0u)))^(val3!=((unsigned char)(0u)))^(val4!=((unsigned char)(0u)))^(val5!=((unsigned char)(0u))))));
}

