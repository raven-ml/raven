# tolk D141 D151 golden=ad4fa41f2598c6267308e8f127b0a32c
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, signed char* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    signed char val1 = (*(data2_16+alu0));
    signed char val2 = (*(data2_16+(alu0+1)));
    signed char val3 = (*(data2_16+(alu0+2)));
    signed char val4 = (*(data2_16+(alu0+3)));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((signed char)((((signed char)((((signed char)(val0[0]))+val1)))*((signed char)(3))))))),((float)(((signed char)((((signed char)((((signed char)(val0[1]))+val2)))*((signed char)(3))))))),((float)(((signed char)((((signed char)((((signed char)(val0[2]))+val3)))*((signed char)(3))))))),((float)(((signed char)((((signed char)((((signed char)(val0[3]))+val4)))*((signed char)(3)))))))};
  }
}

