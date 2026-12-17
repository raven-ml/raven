# tolk D27 D88 D342 golden=70e1fbd9d6f1294d8df1be6179b8498f
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device float* data0_16, device float* data1_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((device float4*)((data1_16+alu0))));
  float alu1 = ((val0.x<({volatile float z = -1.0f; z;}))?as_type<float>((uint)(0x7fc00000u)):val0.x);
  float alu2 = ((({volatile float z = 0.0f; z;})<val0.x)?val0.x:((float)(INFINITY)));
  float alu3 = ((val0.x<({volatile float z = 1.0f; z;}))?((float)(-INFINITY)):val0.x);
  float alu4 = ((val0.y<({volatile float z = -1.0f; z;}))?as_type<float>((uint)(0x7fc00000u)):val0.y);
  float alu5 = ((({volatile float z = 0.0f; z;})<val0.y)?val0.y:((float)(INFINITY)));
  float alu6 = ((val0.y<({volatile float z = 1.0f; z;}))?((float)(-INFINITY)):val0.y);
  float alu7 = ((val0.z<({volatile float z = -1.0f; z;}))?as_type<float>((uint)(0x7fc00000u)):val0.z);
  float alu8 = ((({volatile float z = 0.0f; z;})<val0.z)?val0.z:((float)(INFINITY)));
  float alu9 = ((val0.z<({volatile float z = 1.0f; z;}))?((float)(-INFINITY)):val0.z);
  float alu10 = ((val0.w<({volatile float z = -1.0f; z;}))?as_type<float>((uint)(0x7fc00000u)):val0.w);
  float alu11 = ((({volatile float z = 0.0f; z;})<val0.w)?val0.w:((float)(INFINITY)));
  float alu12 = ((val0.w<({volatile float z = 1.0f; z;}))?((float)(-INFINITY)):val0.w);
  *((device float4*)((data0_16+alu0))) = float4((alu2+alu1+alu3),(alu5+alu4+alu6),(alu8+alu7+alu9),(alu11+alu10+alu12));
}
