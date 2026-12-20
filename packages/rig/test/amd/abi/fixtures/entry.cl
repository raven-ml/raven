/* Kernels that start as a wave of rig's own machine code does: the suite writes
   each one's code around the same needs and reads the same kernel back. They
   read each index of a thread and of its workgroup. */

#define GROUPS(n) __attribute__((amdgpu_flat_work_group_size(1, n)))

#define INDEX                                                                  \
  (__builtin_amdgcn_workitem_id_x() + 10 * __builtin_amdgcn_workitem_id_y() +  \
   100 * __builtin_amdgcn_workitem_id_z() +                                    \
   1000 * __builtin_amdgcn_workgroup_id_x() +                                  \
   10000 * __builtin_amdgcn_workgroup_id_y() +                                 \
   100000 * __builtin_amdgcn_workgroup_id_z())

kernel void GROUPS(1024) plain(global uint *out, uint a, ulong b) {
  out[INDEX] = a + (uint)b;
}

/* 256 bytes of LDS and 1024 of scratch. */
kernel void GROUPS(1024) segments(global uint *out, char c) {
  local uint tile[64];
  volatile private uint own[256];
  uint i = INDEX;
  own[i % 256] = i;
  tile[i % 64] = c;
  __builtin_amdgcn_s_barrier();
  out[i] = tile[(i + 1) % 64] + own[(i + 1) % 256];
}

/* Every vector register that 448 threads of a compute unit may have. */
kernel void GROUPS(448) pressed(global uint *out) {
  __asm__ volatile("" ::: "v215");
  out[INDEX] = 1;
}
