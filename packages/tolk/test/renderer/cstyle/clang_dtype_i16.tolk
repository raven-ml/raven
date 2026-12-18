# tolk D141 D151 golden=6cbc8aaa0cf9ccb196edbea0536902ca
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, short* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    short val1 = (*(data2_16+alu0));
    short val2 = (*(data2_16+(alu0+1)));
    short val3 = (*(data2_16+(alu0+2)));
    short val4 = (*(data2_16+(alu0+3)));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((short)((((short)((((short)(val0[0]))+val1)))*((short)(3))))))),((float)(((short)((((short)((((short)(val0[1]))+val2)))*((short)(3))))))),((float)(((short)((((short)((((short)(val0[2]))+val3)))*((short)(3))))))),((float)(((short)((((short)((((short)(val0[3]))+val4)))*((short)(3)))))))};
  }
}

