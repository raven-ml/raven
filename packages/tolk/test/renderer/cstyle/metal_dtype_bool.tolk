# tolk D88 golden=5b2fe4b6062b8fb3a58bea11c05f42be
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device float* data0_16, device float* data1_16, device bool* data2_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  bool val0 = (*(data2_16+(alu0+1)));
  bool val1 = (*(data2_16+(alu0+2)));
  bool val2 = (*(data2_16+(alu0+3)));
  bool val3 = (*(data2_16+alu0));
  float4 val4 = (*((device float4*)((data1_16+alu0))));
  *((device float4*)((data0_16+alu0))) = float4(((float)(((val4.x!=({volatile float z = 0.0f; z;}))&val3))),((float)(((val4.y!=({volatile float z = 0.0f; z;}))&val0))),((float)(((val4.z!=({volatile float z = 0.0f; z;}))&val1))),((float)(((val4.w!=({volatile float z = 0.0f; z;}))&val2))));
}
