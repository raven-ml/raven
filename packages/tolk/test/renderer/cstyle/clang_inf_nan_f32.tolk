# tolk D27 D151 D342 golden=46c876c5833d4c0cfc7a3423b53b1963
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    float alu1 = ((0.0f<val0[0])?val0[0]:((float)(__builtin_inff())));
    float alu2 = ((val0[0]<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0[0]);
    float alu3 = ((val0[0]<1.0f)?((float)(-__builtin_inff())):val0[0]);
    float alu4 = ((0.0f<val0[1])?val0[1]:((float)(__builtin_inff())));
    float alu5 = ((val0[1]<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0[1]);
    float alu6 = ((val0[1]<1.0f)?((float)(-__builtin_inff())):val0[1]);
    float alu7 = ((0.0f<val0[2])?val0[2]:((float)(__builtin_inff())));
    float alu8 = ((val0[2]<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0[2]);
    float alu9 = ((val0[2]<1.0f)?((float)(-__builtin_inff())):val0[2]);
    float alu10 = ((0.0f<val0[3])?val0[3]:((float)(__builtin_inff())));
    float alu11 = ((val0[3]<-1.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):val0[3]);
    float alu12 = ((val0[3]<1.0f)?((float)(-__builtin_inff())):val0[3]);
    *((float4*)((data0_16+alu0))) = (float4){(alu1+alu2+alu3),(alu4+alu5+alu6),(alu7+alu8+alu9),(alu10+alu11+alu12)};
  }
}

