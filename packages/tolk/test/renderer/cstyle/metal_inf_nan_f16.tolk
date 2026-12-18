# tolk D27 D88 D342 golden=dd5f6f339d047f16c7d760ed0c8f7803
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device half* data0_16, device half* data1_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  half4 val0 = (*((device half4*)((data1_16+alu0))));
  half alu1 = ((({volatile half z = ((half)(0.0f)); z;})<val0.x)?val0.x:((half)(INFINITY)));
  half alu2 = ((val0.x<({volatile half z = ((half)(-1.0f)); z;}))?as_type<half>((unsigned short)(0x7e00u)):val0.x);
  half alu3 = ((val0.x<({volatile half z = ((half)(1.0f)); z;}))?((half)(-INFINITY)):val0.x);
  half alu4 = ((({volatile half z = ((half)(0.0f)); z;})<val0.y)?val0.y:((half)(INFINITY)));
  half alu5 = ((val0.y<({volatile half z = ((half)(-1.0f)); z;}))?as_type<half>((unsigned short)(0x7e00u)):val0.y);
  half alu6 = ((val0.y<({volatile half z = ((half)(1.0f)); z;}))?((half)(-INFINITY)):val0.y);
  half alu7 = ((({volatile half z = ((half)(0.0f)); z;})<val0.z)?val0.z:((half)(INFINITY)));
  half alu8 = ((val0.z<({volatile half z = ((half)(-1.0f)); z;}))?as_type<half>((unsigned short)(0x7e00u)):val0.z);
  half alu9 = ((val0.z<({volatile half z = ((half)(1.0f)); z;}))?((half)(-INFINITY)):val0.z);
  half alu10 = ((({volatile half z = ((half)(0.0f)); z;})<val0.w)?val0.w:((half)(INFINITY)));
  half alu11 = ((val0.w<({volatile half z = ((half)(-1.0f)); z;}))?as_type<half>((unsigned short)(0x7e00u)):val0.w);
  half alu12 = ((val0.w<({volatile half z = ((half)(1.0f)); z;}))?((half)(-INFINITY)):val0.w);
  *((device half4*)((data0_16+alu0))) = half4((alu1+alu2+alu3),(alu4+alu5+alu6),(alu7+alu8+alu9),(alu10+alu11+alu12));
}
