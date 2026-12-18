# tolk D141 D151 golden=7b60254edd8e735e3ecc6850796bf984
typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));
__attribute__((min_vector_width(512))) void E_4_4(int* restrict data0_16, int* restrict data1_16, int* restrict data2_16) {
  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {
    int alu0 = (Lidx0<<2);
    int4 val0 = (*((int4*)((data1_16+alu0))));
    int4 val1 = (*((int4*)((data2_16+alu0))));
    int alu1 = (val0[0]%7);
    _Bool alu2 = (val0[0]<0);
    _Bool alu3 = ((alu1!=0)&alu2);
    int alu4 = (alu3?7:0);
    _Bool alu5 = (val1[0]==0);
    int alu6 = (alu5?1:val1[0]);
    int alu7 = (alu5?0:((val0[0]/alu6)-((int)((((val0[0]%alu6)!=0)&(alu2!=(alu6<0)))))));
    int alu8 = (val0[1]%7);
    _Bool alu9 = (val0[1]<0);
    _Bool alu10 = ((alu8!=0)&alu9);
    int alu11 = (alu10?7:0);
    _Bool alu12 = (val1[1]==0);
    int alu13 = (alu12?1:val1[1]);
    int alu14 = (alu12?0:((val0[1]/alu13)-((int)((((val0[1]%alu13)!=0)&(alu9!=(alu13<0)))))));
    int alu15 = (val0[2]%7);
    _Bool alu16 = (val0[2]<0);
    _Bool alu17 = ((alu15!=0)&alu16);
    int alu18 = (alu17?7:0);
    _Bool alu19 = (val1[2]==0);
    int alu20 = (alu19?1:val1[2]);
    int alu21 = (alu19?0:((val0[2]/alu20)-((int)((((val0[2]%alu20)!=0)&(alu16!=(alu20<0)))))));
    int alu22 = (val0[3]%7);
    _Bool alu23 = (val0[3]<0);
    _Bool alu24 = ((alu22!=0)&alu23);
    int alu25 = (alu24?7:0);
    _Bool alu26 = (val1[3]==0);
    int alu27 = (alu26?1:val1[3]);
    int alu28 = (alu26?0:((val0[3]/alu27)-((int)((((val0[3]%alu27)!=0)&(alu23!=(alu27<0)))))));
    *((int4*)((data0_16+alu0))) = (int4){(((val0[0]/7)-((int)(alu3)))+(alu1+alu4)+alu7),(((val0[1]/7)-((int)(alu10)))+(alu8+alu11)+alu14),(((val0[2]/7)-((int)(alu17)))+(alu15+alu18)+alu21),(((val0[3]/7)-((int)(alu24)))+(alu22+alu25)+alu28)};
  }
}

