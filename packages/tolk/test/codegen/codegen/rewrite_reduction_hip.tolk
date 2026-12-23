# tolk D25 D89 D563 D735 golden=370bb31c2aaa9a1d741a1ffe1a37151f
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.CONST dtypes.weakint [] 4096
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=1, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 6
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.CONST dtypes.weakint [] 48
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [23, 25]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CONST dtypes.weakfloat [] 2.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.CONST dtypes.weakint [] 32
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [23, 32]
34 Ops.INDEX dtypes.f32 [19, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.ADD dtypes.i32 [23, 3]
37 Ops.INDEX dtypes.f32 [19, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.INDEX dtypes.f32 [19, 23]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.MUL dtypes.f32 [40, 30]
42 Ops.MULACC dtypes.f32 [38, 30, 41]
43 Ops.MULACC dtypes.f32 [35, 30, 42]
44 Ops.MULACC dtypes.f32 [28, 30, 43]
45 Ops.STORE dtypes.void [17, 44]
46 Ops.BARRIER dtypes.void [45]
47 Ops.AFTER dtypes.i32 [15, 7, 4, 46]
48 Ops.RANGE dtypes.i32 [47] (AxisType.LOOP, 103)
49 Ops.AFTER dtypes.f32 [10, 7, 48]
50 Ops.INDEX dtypes.f32 [49, 12]
51 Ops.CONST dtypes.weakfloat [] 0.0
52 Ops.CAST dtypes.f32 [51] dtypes.f32
53 Ops.STORE dtypes.void [50, 52]
54 Ops.AFTER dtypes.i32 [3, 48]
55 Ops.AFTER dtypes.i32 [54, 48]
56 Ops.RANGE dtypes.i32 [55] (AxisType.WEAK, 102)
57 Ops.AFTER dtypes.f32 [10, 53, 56]
58 Ops.INDEX dtypes.f32 [57, 12]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.AFTER dtypes.f32 [16, 46]
61 Ops.INDEX dtypes.f32 [60, 56]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.ADD dtypes.f32 [59, 62]
64 Ops.STORE dtypes.void [58, 63]
65 Ops.END dtypes.void [64, 56]
66 Ops.AFTER dtypes.f32 [10, 65]
67 Ops.INDEX dtypes.f32 [66, 12]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.STORE dtypes.void [8, 68]
70 Ops.END dtypes.void [69, 48]
71 Ops.SINK dtypes.void [70] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
72 Ops.IF dtypes.void [13]
73 Ops.ENDIF dtypes.void [72]
74 Ops.SINK dtypes.void [73] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=16640), optimized=True)
75 Ops.AFTER dtypes.i32 [12, 72]
76 Ops.AFTER dtypes.f32 [10, 7, 75]
77 Ops.INDEX dtypes.f32 [76, 12]
78 Ops.AFTER dtypes.i32 [3, 75]
79 Ops.AFTER dtypes.i32 [78, 75]
80 Ops.STORE dtypes.void [77, 52]
81 Ops.RANGE dtypes.i32 [79] (AxisType.WEAK, 102)
82 Ops.AFTER dtypes.f32 [10, 80, 81]
83 Ops.INDEX dtypes.f32 [82, 12]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.INDEX dtypes.f32 [60, 81]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.ADD dtypes.f32 [84, 86]
88 Ops.STORE dtypes.void [83, 87]
89 Ops.END dtypes.void [88, 81]
90 Ops.AFTER dtypes.f32 [10, 89]
91 Ops.INDEX dtypes.f32 [90, 12]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.STORE dtypes.void [8, 92]
94 Ops.LINEAR dtypes.void [0, 1, 18, 19, 9, 10, 2, 16, 3, 4, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 5, 8, 11, 12, 13, 17, 29, 30, 41, 42, 43, 44, 45, 46, 51, 52, 60, 11, 12, 72, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 73, 74]
95 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val0 = (*(data1_4096+(alu0+48)));\n  float val1 = (*(data1_4096+(alu0+32)));\n  float val2 = (*(data1_4096+(alu0+16)));\n  float val3 = (*(data1_4096+alu0));\n  *(buf1+lidx0) = __builtin_fmaf(val0,2.0f,__builtin_fmaf(val1,2.0f,__builtin_fmaf(val2,2.0f,(val3*2.0f))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val4 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
96 Ops.PROGRAM dtypes.void [74, 94, 95] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
97 Ops.SINK dtypes.void [71, 96]

