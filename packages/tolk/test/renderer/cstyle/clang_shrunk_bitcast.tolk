# tolk D151 golden=77ed26ceb67b33fe0ad3458415af851b

__attribute__((min_vector_width(512))) void shrunk_bitcast(unsigned long* restrict data0_1, unsigned int* restrict data1_4) {
  unsigned long val0 = (*(((unsigned long*)((data1_4+1)))+0));
  *(data0_1+0) = val0;
}

