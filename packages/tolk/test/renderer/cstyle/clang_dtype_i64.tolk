# tolk D141 D151 golden=c0a6bf58015bb9314e3c93e0982ff6fa
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, long* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    long val1 = (*(data2_16+alu0));
    long val2 = (*(data2_16+(alu0+1)));
    long val3 = (*(data2_16+(alu0+2)));
    long val4 = (*(data2_16+(alu0+3)));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((((long)(val0[0]))+val1)*3l))),((float)(((((long)(val0[1]))+val2)*3l))),((float)(((((long)(val0[2]))+val3)*3l))),((float)(((((long)(val0[3]))+val4)*3l)))};
  }
}

