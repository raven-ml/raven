# tolk D151 golden=64128f155869b6bc03cd6eea674da313

__attribute__((min_vector_width(512))) void packed(signed char* restrict data0_4) {
  unsigned int val0 = (*(((unsigned int*)(data0_4))+0));
  *(data0_4+0) = (val0&4294967040u);
}

