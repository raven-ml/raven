# tolk D141 golden=3baada36ab4f3a1006df3b1a9f3dd8e0
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
typedef __fp16 __fp168 __attribute__((aligned(2),ext_vector_type(8)));
typedef float float32 __attribute__((aligned(4),ext_vector_type(32)));
typedef __fp16 __fp1632 __attribute__((aligned(2),ext_vector_type(32)));
__attribute__((min_vector_width(512))) void r_256_8_16_2_256(unsigned char* restrict args_40) {
  float buf0[32];
  unsigned long val0 = (*(((unsigned long*)(args_40))+0));
  int val1 = (*(((int*)(args_40))+6));
  int val2 = (*(((int*)(args_40))+7));
  unsigned long val3 = (*(((unsigned long*)(args_40))+1));
  unsigned long val4 = (*(((unsigned long*)(args_40))+2));
  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};
  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {
    int alu0 = (val1+Lidx1);
    int alu1 = (alu0<<8);
    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {
      int alu2 = (Lidx2<<5);
      *((float4*)((buf0+0))) = cast0;
      *((float4*)((buf0+4))) = cast0;
      *((float4*)((buf0+8))) = cast0;
      *((float4*)((buf0+12))) = cast0;
      *((float4*)((buf0+16))) = cast0;
      *((float4*)((buf0+20))) = cast0;
      *((float4*)((buf0+24))) = cast0;
      *((float4*)((buf0+28))) = cast0;
      for (int Lidx0 = 0; Lidx0 < 256; Lidx0++) {
        float4 val5 = (*((float4*)((buf0+0))));
        float4 val6 = (*((float4*)((buf0+4))));
        float4 val7 = (*((float4*)((buf0+8))));
        float4 val8 = (*((float4*)((buf0+12))));
        float4 val9 = (*((float4*)((buf0+16))));
        float4 val10 = (*((float4*)((buf0+20))));
        float4 val11 = (*((float4*)((buf0+24))));
        float4 val12 = (*((float4*)((buf0+28))));
        __fp16 val13 = (*(((__fp16*)(val3))+(alu1+Lidx0)));
        int alu11 = ((Lidx0<<8)+alu2);
        __fp168 val14 = (*((__fp168*)((((__fp16*)(val4))+alu11))));
        __fp168 val15 = (*((__fp168*)((((__fp16*)(val4))+(alu11+8)))));
        __fp168 val16 = (*((__fp168*)((((__fp16*)(val4))+(alu11+16)))));
        __fp168 val17 = (*((__fp168*)((((__fp16*)(val4))+(alu11+24)))));
        float32 cast1 = __builtin_convertvector(((__fp1632){val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13,val13}*(__fp1632){val14[0],val14[1],val14[2],val14[3],val14[4],val14[5],val14[6],val14[7],val15[0],val15[1],val15[2],val15[3],val15[4],val15[5],val15[6],val15[7],val16[0],val16[1],val16[2],val16[3],val16[4],val16[5],val16[6],val16[7],val17[0],val17[1],val17[2],val17[3],val17[4],val17[5],val17[6],val17[7]}), float32);
        float32 alu12 = ((float32){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]}+cast1);
        *((float4*)((buf0+0))) = ((float4)__builtin_shufflevector(alu12, alu12, 0, 1, 2, 3));
        *((float4*)((buf0+4))) = ((float4)__builtin_shufflevector(alu12, alu12, 4, 5, 6, 7));
        *((float4*)((buf0+8))) = ((float4)__builtin_shufflevector(alu12, alu12, 8, 9, 10, 11));
        *((float4*)((buf0+12))) = ((float4)__builtin_shufflevector(alu12, alu12, 12, 13, 14, 15));
        *((float4*)((buf0+16))) = ((float4)__builtin_shufflevector(alu12, alu12, 16, 17, 18, 19));
        *((float4*)((buf0+20))) = ((float4)__builtin_shufflevector(alu12, alu12, 20, 21, 22, 23));
        *((float4*)((buf0+24))) = ((float4)__builtin_shufflevector(alu12, alu12, 24, 25, 26, 27));
        *((float4*)((buf0+28))) = ((float4)__builtin_shufflevector(alu12, alu12, 28, 29, 30, 31));
      }
      float4 val18 = (*((float4*)((buf0+0))));
      float4 val19 = (*((float4*)((buf0+4))));
      float4 val20 = (*((float4*)((buf0+8))));
      float4 val21 = (*((float4*)((buf0+12))));
      float4 val22 = (*((float4*)((buf0+16))));
      float4 val23 = (*((float4*)((buf0+20))));
      float4 val24 = (*((float4*)((buf0+24))));
      float4 val25 = (*((float4*)((buf0+28))));
      int alu22 = (alu1+alu2);
      __fp1632 cast2 = __builtin_convertvector((float32){val18[0],val18[1],val18[2],val18[3],val19[0],val19[1],val19[2],val19[3],val20[0],val20[1],val20[2],val20[3],val21[0],val21[1],val21[2],val21[3],val22[0],val22[1],val22[2],val22[3],val23[0],val23[1],val23[2],val23[3],val24[0],val24[1],val24[2],val24[3],val25[0],val25[1],val25[2],val25[3]}, __fp1632);
      *((__fp168*)((((__fp16*)(val0))+alu22))) = ((__fp168)__builtin_shufflevector(cast2, cast2, 0, 1, 2, 3, 4, 5, 6, 7));
      *((__fp168*)((((__fp16*)(val0))+(alu22+8)))) = ((__fp168)__builtin_shufflevector(cast2, cast2, 8, 9, 10, 11, 12, 13, 14, 15));
      *((__fp168*)((((__fp16*)(val0))+(alu22+16)))) = ((__fp168)__builtin_shufflevector(cast2, cast2, 16, 17, 18, 19, 20, 21, 22, 23));
      *((__fp168*)((((__fp16*)(val0))+(alu22+24)))) = ((__fp168)__builtin_shufflevector(cast2, cast2, 24, 25, 26, 27, 28, 29, 30, 31));
    }
  }
}

