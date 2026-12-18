# tolk D151 golden=a808422a9f5cfe087e7dcf5ceb971a16
typedef float float2 __attribute__((aligned(4),ext_vector_type(2)));
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_14) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float val0 = ((0<Lidx0)?*(data1_14+(alu0+-1)):0.0f);
    float2 val1 = (*((float2*)((data1_14+alu0))));
    float val2 = ((Lidx0<3)?*(data1_14+(alu0+2)):0.0f);
    *((float4*)((data0_16+alu0))) = (float4){(val0+1.0f),(val1[0]+1.0f),(val1[1]+1.0f),(val2+1.0f)};
  }
}

