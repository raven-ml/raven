# tolk D151 golden=2672475502cc8ccb4cd1db7d6b076b1a
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, float* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    float4 val1 = (*((float4*)((data2_16+alu0))));
    _Bool alu1 = (val0[0]<val1[0]);
    float alu2 = (alu1?val1[0]:val0[0]);
    float alu3 = (alu1?val0[0]:alu2);
    _Bool alu4 = (val0[1]<val1[1]);
    float alu5 = (alu4?val1[1]:val0[1]);
    float alu6 = (alu4?val0[1]:alu5);
    _Bool alu7 = (val0[2]<val1[2]);
    float alu8 = (alu7?val1[2]:val0[2]);
    float alu9 = (alu7?val0[2]:alu8);
    _Bool alu10 = (val0[3]<val1[3]);
    float alu11 = (alu10?val1[3]:val0[3]);
    float alu12 = (alu10?val0[3]:alu11);
    *((float4*)((data0_16+alu0))) = (float4){alu3,alu6,alu9,alu12};
  }
}

