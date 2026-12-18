# tolk D141 D151 D342 golden=962fd6ef862a80cbb86e93f0613e0b5d
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, unsigned short* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    unsigned short val1 = (*(data2_16+alu0));
    unsigned short val2 = (*(data2_16+(alu0+1)));
    unsigned short val3 = (*(data2_16+(alu0+2)));
    unsigned short val4 = (*(data2_16+(alu0+3)));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((unsigned short)((((unsigned int)(((unsigned short)((((unsigned int)(((unsigned short)(val0[0]))))+((unsigned int)(val1)))))))*3u))))),((float)(((unsigned short)((((unsigned int)(((unsigned short)((((unsigned int)(((unsigned short)(val0[1]))))+((unsigned int)(val2)))))))*3u))))),((float)(((unsigned short)((((unsigned int)(((unsigned short)((((unsigned int)(((unsigned short)(val0[2]))))+((unsigned int)(val3)))))))*3u))))),((float)(((unsigned short)((((unsigned int)(((unsigned short)((((unsigned int)(((unsigned short)(val0[3]))))+((unsigned int)(val4)))))))*3u)))))};
  }
}

