# tolk D141 D151 D342 golden=b97c592c2856e4152e812081df92a614

__attribute__((min_vector_width(512))) void r_256_4(unsigned char* restrict data0_1, unsigned char* restrict data1_1024, unsigned char* restrict data2_1024) {
  unsigned char buf0[1];
  *(buf0+0) = ((unsigned char)(0u));
  for (int Lidx0 = 0; Lidx0 < 256; Lidx0++) {
    unsigned char val0 = (*(buf0+0));
    int alu1 = (Lidx0<<2);
    unsigned char val1 = (*(data1_1024+alu1));
    unsigned char val2 = (*(data2_1024+alu1));
    int alu2 = (alu1+1);
    unsigned char val3 = (*(data1_1024+alu2));
    unsigned char val4 = (*(data2_1024+alu2));
    int alu3 = (alu1+2);
    unsigned char val5 = (*(data1_1024+alu3));
    unsigned char val6 = (*(data2_1024+alu3));
    int alu4 = (alu1+3);
    unsigned char val7 = (*(data1_1024+alu4));
    unsigned char val8 = (*(data2_1024+alu4));
    unsigned char cast0 = ((unsigned char)((((unsigned int)(val1))+((unsigned int)(val2)))));
    unsigned char cast1 = ((unsigned char)((((unsigned int)(val3))+((unsigned int)(val4)))));
    unsigned char alu5 = ((cast0<cast1)?cast1:cast0);
    unsigned char cast2 = ((unsigned char)((((unsigned int)(val5))+((unsigned int)(val6)))));
    unsigned char alu6 = ((alu5<cast2)?cast2:alu5);
    unsigned char cast3 = ((unsigned char)((((unsigned int)(val7))+((unsigned int)(val8)))));
    unsigned char alu7 = ((alu6<cast3)?cast3:alu6);
    unsigned char alu8 = ((val0<alu7)?alu7:val0);
    *(buf0+0) = alu8;
  }
  *(data0_1+0) = (*(buf0+0));
}

