# tolk D88 golden=b8a8ebeff1036c4b666d7d57142690f2
#include <metal_stdlib>
using namespace metal;
kernel void E_4_4(device float* data0_16, device float* data1_16, device unsigned char* data2_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {
  int lidx0 = lid.x; /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((device float4*)((data1_16+alu0))));
  unsigned char val1 = (*(data2_16+alu0));
  unsigned char val2 = (*(data2_16+(alu0+1)));
  unsigned char val3 = (*(data2_16+(alu0+2)));
  unsigned char val4 = (*(data2_16+(alu0+3)));
  *((device float4*)((data0_16+alu0))) = float4(((float)(((val0.x!=({volatile float z = 0.0f; z;}))&(val1!=((unsigned char)(0u)))))),((float)(((val0.y!=({volatile float z = 0.0f; z;}))&(val2!=((unsigned char)(0u)))))),((float)(((val0.z!=({volatile float z = 0.0f; z;}))&(val3!=((unsigned char)(0u)))))),((float)(((val0.w!=({volatile float z = 0.0f; z;}))&(val4!=((unsigned char)(0u)))))));
}
