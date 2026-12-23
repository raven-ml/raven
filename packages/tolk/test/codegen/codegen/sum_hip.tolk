# tolk D89 D563 D735 golden=8ac45d06100eb4ee2ffa029a3e27f1ae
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
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.i32 [23, 3]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [25, 28]
30 Ops.CONST dtypes.weakint [] 32
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [23, 31]
33 Ops.INDEX dtypes.f32 [19, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.f32 [29, 34]
36 Ops.CONST dtypes.weakint [] 48
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [23, 37]
39 Ops.INDEX dtypes.f32 [19, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.f32 [35, 40]
42 Ops.STORE dtypes.void [17, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.i32 [15, 7, 4, 43]
45 Ops.RANGE dtypes.i32 [44] (AxisType.LOOP, 103)
46 Ops.AFTER dtypes.f32 [10, 7, 45]
47 Ops.INDEX dtypes.f32 [46, 12]
48 Ops.CONST dtypes.weakfloat [] 0.0
49 Ops.CAST dtypes.f32 [48] dtypes.f32
50 Ops.STORE dtypes.void [47, 49]
51 Ops.AFTER dtypes.i32 [3, 45]
52 Ops.AFTER dtypes.i32 [51, 45]
53 Ops.RANGE dtypes.i32 [52] (AxisType.WEAK, 102)
54 Ops.AFTER dtypes.f32 [10, 50, 53]
55 Ops.INDEX dtypes.f32 [54, 12]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.AFTER dtypes.f32 [16, 43]
58 Ops.INDEX dtypes.f32 [57, 53]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.ADD dtypes.f32 [56, 59]
61 Ops.STORE dtypes.void [55, 60]
62 Ops.END dtypes.void [61, 53]
63 Ops.AFTER dtypes.f32 [10, 62]
64 Ops.INDEX dtypes.f32 [63, 12]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.STORE dtypes.void [8, 65]
67 Ops.END dtypes.void [66, 45]
68 Ops.SINK dtypes.void [67] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
69 Ops.IF dtypes.void [13]
70 Ops.ENDIF dtypes.void [69]
71 Ops.SINK dtypes.void [70] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20480, lds=90112, mem=16640), optimized=True)
72 Ops.AFTER dtypes.i32 [12, 69]
73 Ops.AFTER dtypes.f32 [10, 7, 72]
74 Ops.INDEX dtypes.f32 [73, 12]
75 Ops.AFTER dtypes.i32 [3, 72]
76 Ops.AFTER dtypes.i32 [75, 72]
77 Ops.STORE dtypes.void [74, 49]
78 Ops.RANGE dtypes.i32 [76] (AxisType.WEAK, 102)
79 Ops.AFTER dtypes.f32 [10, 77, 78]
80 Ops.INDEX dtypes.f32 [79, 12]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.INDEX dtypes.f32 [57, 78]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.ADD dtypes.f32 [81, 83]
85 Ops.STORE dtypes.void [80, 84]
86 Ops.END dtypes.void [85, 78]
87 Ops.AFTER dtypes.f32 [10, 86]
88 Ops.INDEX dtypes.f32 [87, 12]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.STORE dtypes.void [8, 89]
91 Ops.LINEAR dtypes.void [0, 1, 18, 19, 9, 10, 2, 16, 3, 4, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 5, 8, 11, 12, 13, 17, 29, 35, 41, 42, 43, 48, 49, 57, 11, 12, 69, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 70, 71]
92 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val0 = (*(data1_4096+alu0));\n  float val1 = (*(data1_4096+(alu0+16)));\n  float val2 = (*(data1_4096+(alu0+32)));\n  float val3 = (*(data1_4096+(alu0+48)));\n  *(buf1+lidx0) = (val0+val1+val2+val3);\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val4 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val4);\n    }\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
93 Ops.PROGRAM dtypes.void [71, 91, 92] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %19), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
94 Ops.SINK dtypes.void [68, 93]

