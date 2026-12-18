# tolk D89 golden=9038ec2bc36a170beaa4c3c81b29876d
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.SPECIAL dtypes.i32 [15] "lidx0"
18 Ops.AFTER dtypes.f32 [16, 17, 3]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.STORE dtypes.void [19, 12]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [16, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 9]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.SHL dtypes.i32 [23, 22]
29 Ops.ADD dtypes.i32 [28, 17]
30 Ops.ADD dtypes.i32 [29, 3]
31 Ops.CONST dtypes.weakint [] -63
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [30, 32]
34 Ops.INDEX dtypes.f32 [27, 33]
35 Ops.CONST dtypes.weakint [] 62
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.CMPLT dtypes.bool [36, 30]
38 Ops.LOAD dtypes.f32 [34, 12, 37]
39 Ops.ADD dtypes.f32 [26, 38]
40 Ops.STORE dtypes.void [25, 39]
41 Ops.END dtypes.void [40, 23]
42 Ops.AFTER dtypes.i32 [15, 41]
43 Ops.RANGE dtypes.i32 [42] (AxisType.WEAK, 102)
44 Ops.AFTER dtypes.f32 [6, 13, 43]
45 Ops.INDEX dtypes.f32 [44, 9]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
48 Ops.INDEX dtypes.f32 [47, 17]
49 Ops.AFTER dtypes.f32 [16, 41]
50 Ops.INDEX dtypes.f32 [49, 9]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.STORE dtypes.void [48, 51]
53 Ops.BARRIER dtypes.void [52]
54 Ops.AFTER dtypes.f32 [47, 53]
55 Ops.INDEX dtypes.f32 [54, 43]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.ADD dtypes.f32 [46, 56]
58 Ops.STORE dtypes.void [45, 57]
59 Ops.END dtypes.void [58, 43]
60 Ops.AFTER dtypes.f32 [6, 59]
61 Ops.INDEX dtypes.f32 [60, 9]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.CMPEQ dtypes.bool [17, 9]
64 Ops.STORE dtypes.void [4, 62, 63]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
66 Ops.STORE dtypes.void [4, 62]
67 Ops.SINK dtypes.void [66] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=25600, lds=90112, mem=512), optimized=True)
68 Ops.IF dtypes.void [63, 4]
69 Ops.ENDIF dtypes.void [68]
70 Ops.LINEAR dtypes.void [0, 1, 27, 5, 6, 16, 14, 47, 2, 3, 8, 9, 11, 12, 15, 17, 18, 19, 21, 22, 31, 32, 35, 36, 20, 23, 24, 25, 26, 28, 29, 30, 33, 34, 37, 38, 39, 40, 41, 49, 50, 51, 7, 10, 42, 48, 52, 53, 54, 13, 43, 44, 45, 46, 55, 56, 57, 58, 59, 60, 61, 62, 4, 63, 68, 66, 69, 67]
71 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_64) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu1 = ((Lidx0<<4)+lidx0+gidx0);\n    float val0 = ((62<alu1)?*(data1_64+(alu1+-63)):0.0f);\n    *(buf1+0) = ((*(buf1+0))+val0);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val1 = (*(buf2+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  if ((lidx0==0)) {\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
72 Ops.PROGRAM dtypes.void [67, 70, 71] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %27), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
73 Ops.SINK dtypes.void [65, 72]

