# tolk D141 D151 D342 golden=aaa15bc7a379b5b6448db16f673983bd
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
typedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, unsigned int* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    unsigned_int4 val1 = (*((unsigned_int4*)((data2_16+alu0))));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((((unsigned int)(val0[0]))+val1[0])*3u))),((float)(((((unsigned int)(val0[1]))+val1[1])*3u))),((float)(((((unsigned int)(val0[2]))+val1[2])*3u))),((float)(((((unsigned int)(val0[3]))+val1[3])*3u)))};
  }
}

