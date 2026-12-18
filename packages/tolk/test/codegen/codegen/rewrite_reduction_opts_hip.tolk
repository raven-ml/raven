# tolk D25 D89 golden=4028e16e329aeaa0a4de63b58db3186a
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [2, 8, 10]
12 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.AFTER dtypes.f32 [12, 5]
14 Ops.CONST dtypes.weakint [] 0
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [13, 15]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.STORE dtypes.void [16, 18]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [13, 21]
23 Ops.STORE dtypes.void [22, 18]
24 Ops.INDEX dtypes.f32 [13, 7]
25 Ops.STORE dtypes.void [24, 18]
26 Ops.CONST dtypes.weakint [] 3
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.INDEX dtypes.f32 [13, 27]
29 Ops.STORE dtypes.void [28, 18]
30 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 0)
31 Ops.AFTER dtypes.f32 [12, 19, 23, 25, 29, 30]
32 Ops.INDEX dtypes.f32 [31, 15]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.CONST dtypes.weakint [] 4096
35 Ops.PARAM dtypes.f32 [34] ParamArg(slot=1, dtype=dtypes.f32)
36 Ops.CONST dtypes.weakint [] 8
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [5, 37]
39 Ops.SHL dtypes.i32 [30, 7]
40 Ops.ADD dtypes.i32 [38, 39]
41 Ops.SHRINK dtypes.f32 [35, 40, 10]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.INDEX dtypes.f32 [42, 27]
44 Ops.CONST dtypes.weakfloat [] 2.0
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.INDEX dtypes.f32 [42, 7]
47 Ops.INDEX dtypes.f32 [42, 21]
48 Ops.INDEX dtypes.f32 [42, 15]
49 Ops.MUL dtypes.f32 [48, 45]
50 Ops.MULACC dtypes.f32 [47, 45, 49]
51 Ops.MULACC dtypes.f32 [46, 45, 50]
52 Ops.MULACC dtypes.f32 [43, 45, 51]
53 Ops.ADD dtypes.f32 [33, 52]
54 Ops.STORE dtypes.void [32, 53]
55 Ops.INDEX dtypes.f32 [31, 21]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.CAST dtypes.i32 [1] dtypes.i32
58 Ops.ADD dtypes.i32 [40, 57]
59 Ops.SHRINK dtypes.f32 [35, 58, 10]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.INDEX dtypes.f32 [60, 27]
62 Ops.INDEX dtypes.f32 [60, 7]
63 Ops.INDEX dtypes.f32 [60, 21]
64 Ops.INDEX dtypes.f32 [60, 15]
65 Ops.MUL dtypes.f32 [64, 45]
66 Ops.MULACC dtypes.f32 [63, 45, 65]
67 Ops.MULACC dtypes.f32 [62, 45, 66]
68 Ops.MULACC dtypes.f32 [61, 45, 67]
69 Ops.ADD dtypes.f32 [56, 68]
70 Ops.STORE dtypes.void [55, 69]
71 Ops.INDEX dtypes.f32 [31, 7]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CONST dtypes.weakint [] 128
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.ADD dtypes.i32 [40, 74]
76 Ops.SHRINK dtypes.f32 [35, 75, 10]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [77, 27]
79 Ops.INDEX dtypes.f32 [77, 7]
80 Ops.INDEX dtypes.f32 [77, 21]
81 Ops.INDEX dtypes.f32 [77, 15]
82 Ops.MUL dtypes.f32 [81, 45]
83 Ops.MULACC dtypes.f32 [80, 45, 82]
84 Ops.MULACC dtypes.f32 [79, 45, 83]
85 Ops.MULACC dtypes.f32 [78, 45, 84]
86 Ops.ADD dtypes.f32 [72, 85]
87 Ops.STORE dtypes.void [71, 86]
88 Ops.INDEX dtypes.f32 [31, 27]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.CONST dtypes.weakint [] 192
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [40, 91]
93 Ops.SHRINK dtypes.f32 [35, 92, 10]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.INDEX dtypes.f32 [94, 27]
96 Ops.INDEX dtypes.f32 [94, 7]
97 Ops.INDEX dtypes.f32 [94, 21]
98 Ops.INDEX dtypes.f32 [94, 15]
99 Ops.MUL dtypes.f32 [98, 45]
100 Ops.MULACC dtypes.f32 [97, 45, 99]
101 Ops.MULACC dtypes.f32 [96, 45, 100]
102 Ops.MULACC dtypes.f32 [95, 45, 101]
103 Ops.ADD dtypes.f32 [89, 102]
104 Ops.STORE dtypes.void [88, 103]
105 Ops.AFTER dtypes.void [0, 54, 70, 87, 104]
106 Ops.END dtypes.void [105, 30]
107 Ops.AFTER dtypes.f32 [12, 106]
108 Ops.INDEX dtypes.f32 [107, 15]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [107, 21]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.INDEX dtypes.f32 [107, 7]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.INDEX dtypes.f32 [107, 27]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.STACK dtypes.f32 [109, 111, 113, 115]
117 Ops.STORE dtypes.void [11, 116]
118 Ops.AFTER dtypes.void [0, 117]
119 Ops.SINK dtypes.void [118] KernelInfo(name="r_16_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), optimized=True)
120 Ops.SINK dtypes.void [118] KernelInfo(name="r_16_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=8192, lds=16640, mem=16640), optimized=True)
121 Ops.LINEAR dtypes.void [1, 2, 34, 35, 9, 12, 0, 3, 4, 5, 6, 7, 10, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 26, 27, 28, 36, 37, 38, 44, 45, 57, 73, 74, 90, 91, 19, 23, 25, 29, 30, 31, 32, 33, 39, 40, 41, 42, 55, 56, 58, 59, 60, 71, 72, 75, 76, 77, 88, 89, 92, 93, 94, 43, 46, 47, 48, 49, 50, 51, 52, 53, 61, 62, 63, 64, 65, 66, 67, 68, 69, 78, 79, 80, 81, 82, 83, 84, 85, 86, 95, 96, 97, 98, 99, 100, 101, 102, 103, 54, 70, 87, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 8, 11, 116, 117, 118, 120]
122 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) r_16_4_16_4(float* data0_64, float* data1_4096) {\n  float buf0[4];\n  int gidx0 = __ockl_get_group_id(0); /* 16 */\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu4 = ((gidx0<<8)+(Lidx0<<2));\n    float4 val0 = (*((float4*)((data1_4096+alu4))));\n    float4 val1 = (*((float4*)((data1_4096+(alu4+64)))));\n    float4 val2 = (*((float4*)((data1_4096+(alu4+128)))));\n    float4 val3 = (*((float4*)((data1_4096+(alu4+192)))));\n    *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(val0.w,2.0f,__builtin_fmaf(val0.z,2.0f,__builtin_fmaf(val0.y,2.0f,(val0.x*2.0f)))));\n    *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(val1.w,2.0f,__builtin_fmaf(val1.z,2.0f,__builtin_fmaf(val1.y,2.0f,(val1.x*2.0f)))));\n    *(buf0+2) = ((*(buf0+2))+__builtin_fmaf(val2.w,2.0f,__builtin_fmaf(val2.z,2.0f,__builtin_fmaf(val2.y,2.0f,(val2.x*2.0f)))));\n    *(buf0+3) = ((*(buf0+3))+__builtin_fmaf(val3.w,2.0f,__builtin_fmaf(val3.z,2.0f,__builtin_fmaf(val3.y,2.0f,(val3.x*2.0f)))));\n  }\n  *((float4*)((data0_64+(gidx0<<2)))) = make_float4((*(buf0+0)),(*(buf0+1)),(*(buf0+2)),(*(buf0+3)));\n}"
123 Ops.PROGRAM dtypes.void [120, 121, 122] ProgramInfo(global_size=(16, 1, 1), params=(%2, %35), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
124 Ops.SINK dtypes.void [119, 123]

