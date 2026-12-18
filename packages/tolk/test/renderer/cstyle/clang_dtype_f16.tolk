# tolk D141 D151 golden=9ae016498614a9fdefd509df554e1d5e
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
typedef __fp16 __fp164 __attribute__((aligned(2),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, __fp16* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    __fp164 val1 = (*((__fp164*)((data2_16+alu0))));
    *((float4*)((data0_16+alu0))) = (float4){((float)(((__fp16)((((__fp16)((((__fp16)(val0[0]))+val1[0])))*((__fp16)(3.0f))))))),((float)(((__fp16)((((__fp16)((((__fp16)(val0[1]))+val1[1])))*((__fp16)(3.0f))))))),((float)(((__fp16)((((__fp16)((((__fp16)(val0[2]))+val1[2])))*((__fp16)(3.0f))))))),((float)(((__fp16)((((__fp16)((((__fp16)(val0[3]))+val1[3])))*((__fp16)(3.0f)))))))};
  }
}

