# tolk D88 golden=6741069aca57ddeeb669461bf4ac0c73
typedef long unsigned int size_t;
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, float* data1_16, bool* data2_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  bool val0 = (*(data2_16+(alu0+1)));
  bool val1 = (*(data2_16+(alu0+2)));
  bool val2 = (*(data2_16+(alu0+3)));
  bool val3 = (*(data2_16+alu0));
  float4 val4 = (*((float4*)((data1_16+alu0))));
  *((float4*)((data0_16+alu0))) = make_float4(((float)(((val4.x!=({float z = 0.0f; __asm__("" : "+v"(z)); z;}))&val3))),((float)(((val4.y!=({float z = 0.0f; __asm__("" : "+v"(z)); z;}))&val0))),((float)(((val4.z!=({float z = 0.0f; __asm__("" : "+v"(z)); z;}))&val1))),((float)(((val4.w!=({float z = 0.0f; __asm__("" : "+v"(z)); z;}))&val2))));
}
