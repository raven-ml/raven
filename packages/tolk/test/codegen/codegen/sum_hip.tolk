# tolk D89 D735 golden=8ac45d06100eb4ee2ffa029a3e27f1ae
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
29 Ops.INDEX dtypes.f32 [24, 28]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.ADD dtypes.i32 [28, 15]
32 Ops.INDEX dtypes.f32 [24, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.ADD dtypes.f32 [30, 33]
35 Ops.CONST dtypes.weakint [] 32
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [28, 36]
38 Ops.INDEX dtypes.f32 [24, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.ADD dtypes.f32 [34, 39]
41 Ops.CONST dtypes.weakint [] 48
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.ADD dtypes.i32 [28, 42]
44 Ops.INDEX dtypes.f32 [24, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.ADD dtypes.f32 [40, 45]
47 Ops.STORE dtypes.void [22, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [20, 48]
50 Ops.INDEX dtypes.f32 [49, 16]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [19, 51]
53 Ops.STORE dtypes.void [18, 52]
54 Ops.END dtypes.void [53, 16]
55 Ops.AFTER dtypes.f32 [6, 54]
56 Ops.INDEX dtypes.f32 [55, 9]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.CMPEQ dtypes.bool [21, 9]
59 Ops.STORE dtypes.void [4, 57, 58]
60 Ops.SINK dtypes.void [59] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
61 Ops.STORE dtypes.void [4, 57]
62 Ops.SINK dtypes.void [61] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20480, lds=90112, mem=16640), optimized=True)
63 Ops.IF dtypes.void [58, 4]
64 Ops.ENDIF dtypes.void [63]
65 Ops.LINEAR dtypes.void [0, 1, 23, 24, 5, 6, 14, 20, 2, 3, 15, 21, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 37, 38, 39, 41, 42, 43, 44, 45, 7, 8, 9, 10, 11, 12, 22, 34, 40, 46, 47, 48, 49, 13, 16, 17, 18, 19, 50, 51, 52, 53, 54, 55, 56, 57, 4, 58, 63, 61, 64, 62]
66 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val0 = (*(data1_4096+alu0));\n  float val1 = (*(data1_4096+(alu0+16)));\n  float val2 = (*(data1_4096+(alu0+32)));\n  float val3 = (*(data1_4096+(alu0+48)));\n  *(buf1+lidx0) = (val0+val1+val2+val3);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val4 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  if ((lidx0==0)) {\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
67 Ops.PROGRAM dtypes.void [62, 65, 66] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %24), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
68 Ops.SINK dtypes.void [60, 67]

