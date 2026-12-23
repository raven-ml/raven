# tolk D25 D89 D735 golden=370bb31c2aaa9a1d741a1ffe1a37151f
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [6, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 9]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SPECIAL dtypes.i32 [15] "lidx0"
22 Ops.INDEX dtypes.f32 [20, 21]
23 Ops.CONST dtypes.weakint [] 4096
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.CONST dtypes.weakint [] 6
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SHL dtypes.i32 [3, 26]
28 Ops.ADD dtypes.i32 [27, 21]
29 Ops.CONST dtypes.weakint [] 48
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [28, 30]
32 Ops.INDEX dtypes.f32 [24, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.CONST dtypes.weakfloat [] 2.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.CONST dtypes.weakint [] 32
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [28, 37]
39 Ops.INDEX dtypes.f32 [24, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.i32 [28, 15]
42 Ops.INDEX dtypes.f32 [24, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [24, 28]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.MUL dtypes.f32 [45, 35]
47 Ops.MULACC dtypes.f32 [43, 35, 46]
48 Ops.MULACC dtypes.f32 [40, 35, 47]
49 Ops.MULACC dtypes.f32 [33, 35, 48]
50 Ops.STORE dtypes.void [22, 49]
51 Ops.BARRIER dtypes.void [50]
52 Ops.AFTER dtypes.f32 [20, 51]
53 Ops.INDEX dtypes.f32 [52, 16]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [19, 54]
56 Ops.STORE dtypes.void [18, 55]
57 Ops.END dtypes.void [56, 16]
58 Ops.AFTER dtypes.f32 [6, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPEQ dtypes.bool [21, 9]
62 Ops.STORE dtypes.void [4, 60, 61]
63 Ops.SINK dtypes.void [62] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
64 Ops.STORE dtypes.void [4, 60]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=16640), optimized=True)
66 Ops.IF dtypes.void [61, 4]
67 Ops.ENDIF dtypes.void [66]
68 Ops.LINEAR dtypes.void [0, 1, 23, 24, 5, 6, 14, 20, 2, 3, 15, 21, 25, 26, 27, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 7, 8, 9, 10, 11, 12, 22, 34, 35, 46, 47, 48, 49, 50, 51, 52, 13, 16, 17, 18, 19, 53, 54, 55, 56, 57, 58, 59, 60, 4, 61, 66, 64, 67, 65]
69 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val0 = (*(data1_4096+(alu0+48)));\n  float val1 = (*(data1_4096+(alu0+32)));\n  float val2 = (*(data1_4096+(alu0+16)));\n  float val3 = (*(data1_4096+alu0));\n  *(buf1+lidx0) = __builtin_fmaf(val0,2.0f,__builtin_fmaf(val1,2.0f,__builtin_fmaf(val2,2.0f,(val3*2.0f))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val4 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  if ((lidx0==0)) {\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
70 Ops.PROGRAM dtypes.void [65, 68, 69] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %24), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
71 Ops.SINK dtypes.void [63, 70]

