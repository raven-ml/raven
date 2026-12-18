# tolk D508 golden=fb30c299b27244d50c4247f1e0776f5f
typedef long unsigned int size_t;
typedef unsigned char hip_bf8;
typedef unsigned char hip_fp8;
static inline __attribute__((device)) unsigned char f32_to_fp8(float v, int is_bf8) {
  v = v!=v ? v : is_bf8?(__builtin_fabsf(v)>=61440.0f?__builtin_copysignf(__builtin_inff(),v):__builtin_amdgcn_fmed3f(v,57344.0f,-57344.0f)) : __builtin_amdgcn_fmed3f(v,448.0f,-448.0f);
  return (unsigned char)(is_bf8?__builtin_amdgcn_cvt_pk_bf8_f32(v,v,0,false):__builtin_amdgcn_cvt_pk_fp8_f32(v,v,0,false));
}
extern "C" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);
extern "C" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);
typedef float float4 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
typedef hip_bf8 hip_bf84 __attribute__((ext_vector_type(4)));
static inline __attribute__((device)) hip_bf84 make_hip_bf84(hip_bf8 x, hip_bf8 y, hip_bf8 z, hip_bf8 w) { return { x, y, z, w }; }
extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, float* data1_16, hip_bf8* data2_16) {
  int lidx0 = __ockl_get_local_id(0); /* 4 */
  int alu0 = (lidx0<<2);
  float4 val0 = (*((float4*)((data1_16+alu0))));
  hip_bf84 val1 = (*((hip_bf84*)((data2_16+alu0))));
  *((float4*)((data0_16+alu0))) = make_float4(__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8(val0.x, 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)val1.x, 0)), 1), 0)*3.0f), 1), 0),__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8(val0.y, 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)val1.y, 0)), 1), 0)*3.0f), 1), 0),__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8(val0.z, 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)val1.z, 0)), 1), 0)*3.0f), 1), 0),__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8((__builtin_amdgcn_cvt_f32_bf8((unsigned int)f32_to_fp8(val0.w, 1), 0)+__builtin_amdgcn_cvt_f32_bf8((unsigned int)val1.w, 0)), 1), 0)*3.0f), 1), 0));
}
