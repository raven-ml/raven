# tolk D141 D151 golden=a01857bc3e00edd9f945a8b79e352f4b
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, unsigned char* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    unsigned char val1 = (*(data2_16+alu0));
    unsigned char val2 = (*(data2_16+(alu0+1)));
    unsigned char val3 = (*(data2_16+(alu0+2)));
    unsigned char val4 = (*(data2_16+(alu0+3)));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((val0[0]!=0.0f)&(val1!=((unsigned char)(0u)))))),((float)(((val0[1]!=0.0f)&(val2!=((unsigned char)(0u)))))),((float)(((val0[2]!=0.0f)&(val3!=((unsigned char)(0u)))))),((float)(((val0[3]!=0.0f)&(val4!=((unsigned char)(0u))))))};
  }
}

