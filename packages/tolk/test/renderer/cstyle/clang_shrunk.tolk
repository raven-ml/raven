# tolk D151 golden=19c3ad4e468a9f57af234733f807a1ad

__attribute__((min_vector_width(512))) void E_28p12A429(float* restrict data0_256, const int data1_, float* restrict data2_256) {
  for (int Lidx0 = 0; Lidx0 < (data1_<<2); Lidx0++) {
    float val0 = (*(data2_256+Lidx0));
    *(data0_256+Lidx0) = (val0+1.0f);
  }
}

