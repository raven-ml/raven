# tolk D563 golden=4e5e2c8e880828852f096358b62a9256
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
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
21 Ops.CONST dtypes.weakfloat [] -inf
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.STORE dtypes.void [20, 22]
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 0)
27 Ops.AFTER dtypes.f32 [18, 23, 26]
28 Ops.INDEX dtypes.f32 [27, 12]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 1024
31 Ops.PARAM dtypes.f32 [30] ParamArg(slot=1, dtype=dtypes.f32)
32 Ops.CONST dtypes.weakint [] 5
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.SHL dtypes.i32 [4, 33]
35 Ops.SHL dtypes.i32 [26, 3]
36 Ops.ADD dtypes.i32 [34, 35]
37 Ops.ADD dtypes.i32 [36, 7]
38 Ops.INDEX dtypes.f32 [31, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [29, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 29]
42 Ops.STORE dtypes.void [28, 41]
43 Ops.END dtypes.void [42, 26]
44 Ops.AFTER dtypes.f32 [18, 43]
45 Ops.INDEX dtypes.f32 [44, 12]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.STORE dtypes.void [17, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.i32 [15, 7, 4, 48]
50 Ops.AFTER dtypes.i32 [49, 43]
51 Ops.RANGE dtypes.i32 [50] (AxisType.LOOP, 103)
52 Ops.AFTER dtypes.f32 [10, 7, 51]
53 Ops.INDEX dtypes.f32 [52, 12]
54 Ops.STORE dtypes.void [53, 22]
55 Ops.AFTER dtypes.i32 [3, 51]
56 Ops.AFTER dtypes.i32 [55, 51]
57 Ops.RANGE dtypes.i32 [56] (AxisType.WEAK, 102)
58 Ops.AFTER dtypes.f32 [10, 54, 57]
59 Ops.INDEX dtypes.f32 [58, 12]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.AFTER dtypes.f32 [16, 48]
62 Ops.INDEX dtypes.f32 [61, 57]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.CMPLT dtypes.bool [60, 63]
65 Ops.WHERE dtypes.f32 [64, 63, 60]
66 Ops.STORE dtypes.void [59, 65]
67 Ops.END dtypes.void [66, 57]
68 Ops.AFTER dtypes.f32 [10, 67]
69 Ops.INDEX dtypes.f32 [68, 12]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.STORE dtypes.void [8, 70]
72 Ops.END dtypes.void [71, 51]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_32_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)),), optimized=True)
74 Ops.IF dtypes.void [13]
75 Ops.ENDIF dtypes.void [74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="r_32_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)),), estimates=Estimates(ops=6400, lds=14336, mem=4224), optimized=True)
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
87 Ops.INDEX dtypes.f32 [61, 83]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.CMPLT dtypes.bool [86, 88]
90 Ops.WHERE dtypes.f32 [89, 88, 86]
91 Ops.STORE dtypes.void [85, 90]
92 Ops.END dtypes.void [91, 83]
93 Ops.AFTER dtypes.f32 [10, 92]
94 Ops.INDEX dtypes.f32 [93, 12]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.STORE dtypes.void [8, 95]
97 Ops.LINEAR dtypes.void [0, 1, 30, 31, 9, 10, 18, 2, 16, 3, 4, 6, 7, 11, 12, 19, 20, 21, 22, 24, 25, 32, 33, 34, 23, 26, 27, 28, 29, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 5, 8, 13, 17, 47, 48, 61, 11, 12, 74, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 75, 76]
98 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_32_8_4(float* data0_32, float* data1_1024) {\n  float buf0[1];\n  float buf1[1];\n  __attribute__((shared, aligned(16)))float buf2[8];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int gidx0 = __ockl_get_group_id(0); /* 32 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val0 = (*(buf1+0));\n    float val1 = (*(data1_1024+((lidx0<<5)+(Lidx0<<8)+gidx0)));\n    float alu1 = ((val0<val1)?val1:val0);\n    *(buf1+0) = alu1;\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if ((lidx0==0)) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n      float val2 = (*(buf0+0));\n      float val3 = (*(buf2+Lidx102));\n      float alu8 = ((val2<val3)?val3:val2);\n      *(buf0+0) = alu8;\n    }\n    *(data0_32+gidx0) = (*(buf0+0));\n  }\n}"
99 Ops.PROGRAM dtypes.void [76, 97, 98] ProgramInfo(global_size=(32, 1, 1), local_size=(8, 1, 1), params=(%1, %31), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
100 Ops.SINK dtypes.void [73, 99]

