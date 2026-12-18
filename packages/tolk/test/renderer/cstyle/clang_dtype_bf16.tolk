# tolk D141 D151 D342 golden=74a12d4939a479a954f7397997cfcd1a
typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(float* restrict data0_16, float* restrict data1_16, unsigned short* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    float4 val0 = (*((float4*)((data1_16+alu0))));
    unsigned short val1 = (*(data2_16+alu0));
    unsigned short val2 = (*(data2_16+(alu0+1)));
    unsigned short val3 = (*(data2_16+(alu0+2)));
    unsigned short val4 = (*(data2_16+(alu0+3)));
    unsigned int cast0 = __builtin_bit_cast(unsigned int, (float)(val0[0]));
    unsigned int alu1 = (((cast0&65535u)!=0u)?(cast0|65536u):cast0);
    unsigned int alu2 = ((((-cast0)&2139095040u)!=0u)?(cast0+((cast0>>16u)&1u)+32767u):alu1);
    unsigned int cast1 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu2>>16u)))))<<16u)))+__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (unsigned short)(val1))))<<16u))))));
    unsigned int alu3 = (((cast1&65535u)!=0u)?(cast1|65536u):cast1);
    unsigned int alu4 = ((((-cast1)&2139095040u)!=0u)?(cast1+((cast1>>16u)&1u)+32767u):alu3);
    unsigned int cast2 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu4>>16u)))))<<16u)))*3.0f)));
    unsigned int alu5 = (((cast2&65535u)!=0u)?(cast2|65536u):cast2);
    unsigned int alu6 = ((((-cast2)&2139095040u)!=0u)?(cast2+((cast2>>16u)&1u)+32767u):alu5);
    unsigned int cast3 = __builtin_bit_cast(unsigned int, (float)(val0[1]));
    unsigned int alu7 = (((cast3&65535u)!=0u)?(cast3|65536u):cast3);
    unsigned int alu8 = ((((-cast3)&2139095040u)!=0u)?(cast3+((cast3>>16u)&1u)+32767u):alu7);
    unsigned int cast4 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu8>>16u)))))<<16u)))+__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (unsigned short)(val2))))<<16u))))));
    unsigned int alu9 = (((cast4&65535u)!=0u)?(cast4|65536u):cast4);
    unsigned int alu10 = ((((-cast4)&2139095040u)!=0u)?(cast4+((cast4>>16u)&1u)+32767u):alu9);
    unsigned int cast5 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu10>>16u)))))<<16u)))*3.0f)));
    unsigned int alu11 = (((cast5&65535u)!=0u)?(cast5|65536u):cast5);
    unsigned int alu12 = ((((-cast5)&2139095040u)!=0u)?(cast5+((cast5>>16u)&1u)+32767u):alu11);
    unsigned int cast6 = __builtin_bit_cast(unsigned int, (float)(val0[2]));
    unsigned int alu13 = (((cast6&65535u)!=0u)?(cast6|65536u):cast6);
    unsigned int alu14 = ((((-cast6)&2139095040u)!=0u)?(cast6+((cast6>>16u)&1u)+32767u):alu13);
    unsigned int cast7 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu14>>16u)))))<<16u)))+__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (unsigned short)(val3))))<<16u))))));
    unsigned int alu15 = (((cast7&65535u)!=0u)?(cast7|65536u):cast7);
    unsigned int alu16 = ((((-cast7)&2139095040u)!=0u)?(cast7+((cast7>>16u)&1u)+32767u):alu15);
    unsigned int cast8 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu16>>16u)))))<<16u)))*3.0f)));
    unsigned int alu17 = (((cast8&65535u)!=0u)?(cast8|65536u):cast8);
    unsigned int alu18 = ((((-cast8)&2139095040u)!=0u)?(cast8+((cast8>>16u)&1u)+32767u):alu17);
    unsigned int cast9 = __builtin_bit_cast(unsigned int, (float)(val0[3]));
    unsigned int alu19 = (((cast9&65535u)!=0u)?(cast9|65536u):cast9);
    unsigned int alu20 = ((((-cast9)&2139095040u)!=0u)?(cast9+((cast9>>16u)&1u)+32767u):alu19);
    unsigned int cast10 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu20>>16u)))))<<16u)))+__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (unsigned short)(val4))))<<16u))))));
    unsigned int alu21 = (((cast10&65535u)!=0u)?(cast10|65536u):cast10);
    unsigned int alu22 = ((((-cast10)&2139095040u)!=0u)?(cast10+((cast10>>16u)&1u)+32767u):alu21);
    unsigned int cast11 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu22>>16u)))))<<16u)))*3.0f)));
    unsigned int alu23 = (((cast11&65535u)!=0u)?(cast11|65536u):cast11);
    unsigned int alu24 = ((((-cast11)&2139095040u)!=0u)?(cast11+((cast11>>16u)&1u)+32767u):alu23);
    *((float4*)((data0_16+alu0))) = (float4){__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu6>>16u)))))<<16u))),__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu12>>16u)))))<<16u))),__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu18>>16u)))))<<16u))),__builtin_bit_cast(float, (unsigned int)((((unsigned int)(((unsigned short)((alu24>>16u)))))<<16u)))};
  }
}

