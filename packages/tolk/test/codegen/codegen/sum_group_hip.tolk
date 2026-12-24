# tolk D563 golden=8ac45d06100eb4ee2ffa029a3e27f1ae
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
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
19 Ops.AFTER dtypes.f32 [18, 4, 7]
20 Ops.INDEX dtypes.f32 [19, 12]
21 Ops.CONST dtypes.weakfloat [] 0.0
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.STORE dtypes.void [20, 22]
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0)
27 Ops.AFTER dtypes.f32 [18, 23, 26]
28 Ops.INDEX dtypes.f32 [27, 12]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 4096
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 2
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [4, 33]
35 Ops.ADD dtypes.i32 [34, 26]
36 Ops.CONST dtypes.weakint [] 6
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [7, 37]
39 Ops.ADD dtypes.i32 [35, 38]
40 Ops.INDEX dtypes.f32 [31, 39]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.ADD dtypes.f32 [29, 41]
43 Ops.STORE dtypes.void [28, 42]
44 Ops.END dtypes.void [43, 26]
45 Ops.AFTER dtypes.f32 [18, 44]
46 Ops.INDEX dtypes.f32 [45, 12]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.STORE dtypes.void [17, 47]
49 Ops.BARRIER dtypes.void [48]
50 Ops.AFTER dtypes.i32 [15, 7, 4, 49]
51 Ops.AFTER dtypes.i32 [50, 44]
52 Ops.RANGE dtypes.i32 [51] (AxisType.LOOP, 103)
53 Ops.AFTER dtypes.f32 [10, 7, 52]
54 Ops.INDEX dtypes.f32 [53, 12]
55 Ops.STORE dtypes.void [54, 22]
56 Ops.AFTER dtypes.i32 [3, 52]
57 Ops.AFTER dtypes.i32 [56, 52]
58 Ops.RANGE dtypes.i32 [57] (AxisType.WEAK, 102)
59 Ops.AFTER dtypes.f32 [10, 55, 58]
60 Ops.INDEX dtypes.f32 [59, 12]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.AFTER dtypes.f32 [16, 49]
63 Ops.INDEX dtypes.f32 [62, 58]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.ADD dtypes.f32 [61, 64]
66 Ops.STORE dtypes.void [60, 65]
67 Ops.END dtypes.void [66, 58]
68 Ops.AFTER dtypes.f32 [10, 67]
69 Ops.INDEX dtypes.f32 [68, 12]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.STORE dtypes.void [8, 70]
72 Ops.END dtypes.void [71, 52]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL, True)),), optimized=True)
74 Ops.IF dtypes.void [13]
75 Ops.ENDIF dtypes.void [74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL, True)),), estimates=Estimates(ops=21504, lds=90112, mem=16640), optimized=True)
77 Ops.AFTER dtypes.i32 [12, 74]
78 Ops.AFTER dtypes.f32 [10, 7, 77]
79 Ops.INDEX dtypes.f32 [78, 12]
80 Ops.AFTER dtypes.i32 [3, 77]
81 Ops.AFTER dtypes.i32 [80, 77]
82 Ops.STORE dtypes.void [79, 22]
83 Ops.RANGE dtypes.i32 [81] (AxisType.WEAK, 102)
84 Ops.AFTER dtypes.f32 [10, 82, 83]
85 Ops.INDEX dtypes.f32 [84, 12]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.INDEX dtypes.f32 [62, 83]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.ADD dtypes.f32 [86, 88]
90 Ops.STORE dtypes.void [85, 89]
91 Ops.END dtypes.void [90, 83]
92 Ops.AFTER dtypes.f32 [10, 91]
93 Ops.INDEX dtypes.f32 [92, 12]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.STORE dtypes.void [8, 94]
96 Ops.LINEAR dtypes.void [0, 1, 30, 31, 9, 10, 18, 2, 16, 3, 4, 6, 7, 11, 12, 19, 20, 21, 22, 24, 25, 32, 33, 34, 36, 37, 38, 23, 26, 27, 28, 29, 35, 39, 40, 41, 42, 43, 44, 45, 46, 47, 5, 8, 13, 17, 48, 49, 62, 11, 12, 74, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 75, 76]
97 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_64_16_4(float* data0_64, float* data1_4096) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[16];\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val0 = (*(data1_4096+((lidx0<<2)+Lidx0+(gidx0<<6))));\n    *(buf1+0) = ((*(buf1+0))+val0);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val1 = (*(buf2+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val1);\n    }\n    *(data0_64+gidx0) = (*(buf0+0));\n  }\n}"
98 Ops.PROGRAM dtypes.void [76, 96, 97] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %31), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
99 Ops.SINK dtypes.void [73, 98]

