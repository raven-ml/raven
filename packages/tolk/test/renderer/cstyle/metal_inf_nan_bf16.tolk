# tolk D27 D88 D342 golden=1653454f2608aec80a12b957bb4e3364
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device bfloat* data0_16, device bfloat* data1_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  int alu1 = (alu0+1);
  bfloat val0 = (*(data1_16+alu1));
  int alu2 = (alu0+2);
  bfloat val1 = (*(data1_16+alu2));
  int alu3 = (alu0+3);
  bfloat val2 = (*(data1_16+alu3));
  bfloat val3 = (*(data1_16+alu0));
  bfloat alu4 = ((val0<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val0);
  bfloat alu5 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val0)?val0:((bfloat)(INFINITY)));
  bfloat alu6 = ((val0<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val0);
  bfloat alu7 = ((val1<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val1);
  bfloat alu8 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val1)?val1:((bfloat)(INFINITY)));
  bfloat alu9 = ((val1<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val1);
  bfloat alu10 = ((val2<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val2);
  bfloat alu11 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val2)?val2:((bfloat)(INFINITY)));
  bfloat alu12 = ((val2<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val2);
  bfloat alu13 = ((val3<({volatile bfloat z = ((bfloat)(-1.0f)); z;}))?as_type<bfloat>((unsigned short)(0x7fc0u)):val3);
  bfloat alu14 = ((({volatile bfloat z = ((bfloat)(0.0f)); z;})<val3)?val3:((bfloat)(INFINITY)));
  bfloat alu15 = ((val3<({volatile bfloat z = ((bfloat)(1.0f)); z;}))?((bfloat)(-INFINITY)):val3);
  *(data0_16+alu1) = (alu5+alu4+alu6);
  *(data0_16+alu2) = (alu8+alu7+alu9);
  *(data0_16+alu3) = (alu11+alu10+alu12);
  *(data0_16+alu0) = (alu14+alu13+alu15);
}
