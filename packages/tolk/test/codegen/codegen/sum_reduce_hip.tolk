# tolk D89 golden=370afd938872175bc223fc020d0fb434
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 0)
18 Ops.AFTER dtypes.f32 [12, 16, 17]
19 Ops.INDEX dtypes.f32 [18, 3]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 256
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.CONST dtypes.weakint [] 4
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [17, 24]
26 Ops.ADD dtypes.i32 [25, 13]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [20, 28]
30 Ops.STORE dtypes.void [19, 29]
31 Ops.END dtypes.void [30, 17]
32 Ops.AFTER dtypes.i32 [11, 31]
33 Ops.RANGE dtypes.i32 [32] (AxisType.WEAK, 101)
34 Ops.AFTER dtypes.f32 [5, 9, 33]
35 Ops.INDEX dtypes.f32 [34, 3]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
38 Ops.INDEX dtypes.f32 [37, 13]
39 Ops.AFTER dtypes.f32 [12, 31]
40 Ops.INDEX dtypes.f32 [39, 3]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.STORE dtypes.void [38, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [37, 43]
45 Ops.INDEX dtypes.f32 [44, 33]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.ADD dtypes.f32 [36, 46]
48 Ops.STORE dtypes.void [35, 47]
49 Ops.END dtypes.void [48, 33]
50 Ops.AFTER dtypes.f32 [5, 49]
51 Ops.INDEX dtypes.f32 [50, 3]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CMPEQ dtypes.bool [13, 3]
54 Ops.STORE dtypes.void [4, 52, 53]
55 Ops.SINK dtypes.void [54] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
56 Ops.STORE dtypes.void [4, 52]
57 Ops.SINK dtypes.void [56] KernelInfo(name="sum_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
58 Ops.IF dtypes.void [53, 4]
59 Ops.ENDIF dtypes.void [58]
60 Ops.LINEAR dtypes.void [21, 22, 0, 1, 5, 12, 10, 37, 2, 3, 7, 8, 11, 13, 14, 15, 23, 24, 16, 17, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31, 39, 40, 41, 6, 32, 38, 42, 43, 44, 9, 33, 34, 35, 36, 45, 46, 47, 48, 49, 50, 51, 52, 4, 53, 58, 56, 59, 57]
61 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) sum_reduce(float* data0_256, float* data1_1) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val0 = (*(data0_256+((Lidx0<<4)+lidx0)));\n    *(buf1+0) = ((*(buf1+0))+val0);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val1 = (*(buf2+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val1);\n  }\n  if ((lidx0==0)) {\n    *(data1_1+0) = (*(buf0+0));\n  }\n}"
62 Ops.PROGRAM dtypes.void [57, 60, 61] ProgramInfo(local_size=(16, 1, 1), params=(%22, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
63 Ops.SINK dtypes.void [55, 62]

