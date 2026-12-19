# tolk D17 D141 golden=039a1eb5f7a92b5c114a44996b597461
typedef signed char signed_char16 __attribute__((aligned(1),ext_vector_type(16)));
typedef signed char signed_char64 __attribute__((aligned(1),ext_vector_type(64)));
__attribute__((min_vector_width(512))) void E_16_4(unsigned char* restrict args_24) {
  unsigned long val0 = (*(((unsigned long*)(args_24))+0));
  unsigned long val1 = (*(((unsigned long*)(args_24))+1));
  signed_char16 val2 = (*((signed_char16*)((((signed char*)(val1))+0))));
  signed_char16 val3 = (*((signed_char16*)((((signed char*)(val1))+16))));
  signed_char16 val4 = (*((signed_char16*)((((signed char*)(val1))+32))));
  signed_char16 val5 = (*((signed_char16*)((((signed char*)(val1))+48))));
  unsigned long val6 = (*(((unsigned long*)(args_24))+2));
  signed_char16 val7 = (*((signed_char16*)((((signed char*)(val6))+0))));
  signed_char16 val8 = (*((signed_char16*)((((signed char*)(val6))+16))));
  signed_char16 val9 = (*((signed_char16*)((((signed char*)(val6))+32))));
  signed_char16 val10 = (*((signed_char16*)((((signed char*)(val6))+48))));
  signed_char64 alu0 = (((signed_char64){val2[0],val2[1],val2[2],val2[3],val2[4],val2[5],val2[6],val2[7],val2[8],val2[9],val2[10],val2[11],val2[12],val2[13],val2[14],val2[15],val3[0],val3[1],val3[2],val3[3],val3[4],val3[5],val3[6],val3[7],val3[8],val3[9],val3[10],val3[11],val3[12],val3[13],val3[14],val3[15],val4[0],val4[1],val4[2],val4[3],val4[4],val4[5],val4[6],val4[7],val4[8],val4[9],val4[10],val4[11],val4[12],val4[13],val4[14],val4[15],val5[0],val5[1],val5[2],val5[3],val5[4],val5[5],val5[6],val5[7],val5[8],val5[9],val5[10],val5[11],val5[12],val5[13],val5[14],val5[15]}+(signed_char64){val7[0],val7[1],val7[2],val7[3],val7[4],val7[5],val7[6],val7[7],val7[8],val7[9],val7[10],val7[11],val7[12],val7[13],val7[14],val7[15],val8[0],val8[1],val8[2],val8[3],val8[4],val8[5],val8[6],val8[7],val8[8],val8[9],val8[10],val8[11],val8[12],val8[13],val8[14],val8[15],val9[0],val9[1],val9[2],val9[3],val9[4],val9[5],val9[6],val9[7],val9[8],val9[9],val9[10],val9[11],val9[12],val9[13],val9[14],val9[15],val10[0],val10[1],val10[2],val10[3],val10[4],val10[5],val10[6],val10[7],val10[8],val10[9],val10[10],val10[11],val10[12],val10[13],val10[14],val10[15]})*((signed char)(3)));
  *((signed_char16*)((((signed char*)(val0))+0))) = ((signed_char16)__builtin_shufflevector(alu0, alu0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
  *((signed_char16*)((((signed char*)(val0))+16))) = ((signed_char16)__builtin_shufflevector(alu0, alu0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31));
  *((signed_char16*)((((signed char*)(val0))+32))) = ((signed_char16)__builtin_shufflevector(alu0, alu0, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47));
  *((signed_char16*)((((signed char*)(val0))+48))) = ((signed_char16)__builtin_shufflevector(alu0, alu0, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63));
}

