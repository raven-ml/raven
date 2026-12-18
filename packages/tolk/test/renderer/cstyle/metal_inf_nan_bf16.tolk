# tolk D27 D88 D342 golden=e3988c952a95bfe5c489ac359378d588
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device bfloat* data0_16, device bfloat* data1_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  bfloat val0 = (*(data1_16+alu0));
  int alu1 = (alu0+1);
  bfloat val1 = (*(data1_16+alu1));
  int alu2 = (alu0+2);
  bfloat val2 = (*(data1_16+alu2));
  int alu3 = (alu0+3);
  bfloat val3 = (*(data1_16+alu3));
  bfloat alu4 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val0)?val0:((bfloat)(INFINITY)));
  bfloat alu5 = ((val0<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val0);
  bfloat alu6 = ((val0<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val0);
  bfloat alu7 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val1)?val1:((bfloat)(INFINITY)));
  bfloat alu8 = ((val1<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val1);
  bfloat alu9 = ((val1<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val1);
  bfloat alu10 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val2)?val2:((bfloat)(INFINITY)));
  bfloat alu11 = ((val2<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val2);
  bfloat alu12 = ((val2<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val2);
  bfloat alu13 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val3)?val3:((bfloat)(INFINITY)));
  bfloat alu14 = ((val3<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val3);
  bfloat alu15 = ((val3<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val3);
  *(data0_16+alu0) = (alu4+alu5+alu6);
  *(data0_16+alu1) = (alu7+alu8+alu9);
  *(data0_16+alu2) = (alu10+alu11+alu12);
  *(data0_16+alu3) = (alu13+alu14+alu15);
}
