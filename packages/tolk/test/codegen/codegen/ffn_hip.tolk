# tolk D89 golden=b56c601e17781b69e9e9d6df65d80207
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.CONST dtypes.weakint [] 2
13 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
14 Ops.AFTER dtypes.f32 [13, 5, 9]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.CONST dtypes.weakfloat [] 0.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [17, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [14, 22]
24 Ops.STORE dtypes.void [23, 19]
25 Ops.CONST dtypes.weakint [] 64
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.RANGE dtypes.i32 [26] (AxisType.WEAK, 105)
28 Ops.AFTER dtypes.f32 [13, 20, 24, 27]
29 Ops.INDEX dtypes.f32 [28, 16]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.CONST dtypes.weakint [] 1024
32 Ops.BUFFER dtypes.f32 [31] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
33 Ops.CONST dtypes.weakint [] 7
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.SHL dtypes.i32 [9, 34]
36 Ops.SPECIAL dtypes.i32 [26] "lidx1"
37 Ops.SHL dtypes.i32 [36, 22]
38 Ops.ADD dtypes.i32 [35, 37]
39 Ops.CAST dtypes.i32 [12] dtypes.i32
40 Ops.SHRINK dtypes.f32 [32, 38, 39]
41 Ops.PARAM dtypes.f32 [25] ParamArg(slot=1, dtype=dtypes.f32)
42 Ops.INDEX dtypes.f32 [41, 36]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.CONST dtypes.weakint [] 8192
45 Ops.PARAM dtypes.f32 [44] ParamArg(slot=2, dtype=dtypes.f32)
46 Ops.SHL dtypes.i32 [36, 34]
47 Ops.ADD dtypes.i32 [10, 46]
48 Ops.INDEX dtypes.f32 [45, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.MUL dtypes.f32 [43, 49]
51 Ops.ADD dtypes.i32 [47, 4]
52 Ops.INDEX dtypes.f32 [45, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.MUL dtypes.f32 [43, 53]
55 Ops.STACK dtypes.f32 [50, 54]
56 Ops.STORE dtypes.void [40, 55]
57 Ops.AFTER dtypes.void [0, 56]
58 Ops.BARRIER dtypes.void [57]
59 Ops.AFTER dtypes.f32 [32, 58]
60 Ops.SHL dtypes.i32 [27, 22]
61 Ops.ADD dtypes.i32 [35, 60]
62 Ops.SHRINK dtypes.f32 [59, 61, 39]
63 Ops.LOAD dtypes.f32 [62]
64 Ops.INDEX dtypes.f32 [63, 16]
65 Ops.ADD dtypes.f32 [30, 64]
66 Ops.STORE dtypes.void [29, 65]
67 Ops.INDEX dtypes.f32 [28, 22]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [63, 22]
70 Ops.ADD dtypes.f32 [68, 69]
71 Ops.STORE dtypes.void [67, 70]
72 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
73 Ops.AFTER dtypes.f32 [72, 5, 9]
74 Ops.INDEX dtypes.f32 [73, 16]
75 Ops.STORE dtypes.void [74, 19]
76 Ops.INDEX dtypes.f32 [73, 22]
77 Ops.STORE dtypes.void [76, 19]
78 Ops.AFTER dtypes.f32 [72, 75, 77, 27]
79 Ops.INDEX dtypes.f32 [78, 16]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.BUFFER dtypes.f32 [31] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
82 Ops.SHRINK dtypes.f32 [81, 38, 39]
83 Ops.PARAM dtypes.f32 [44] ParamArg(slot=3, dtype=dtypes.f32)
84 Ops.INDEX dtypes.f32 [83, 47]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.MUL dtypes.f32 [43, 85]
87 Ops.INDEX dtypes.f32 [83, 51]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.MUL dtypes.f32 [43, 88]
90 Ops.STACK dtypes.f32 [86, 89]
91 Ops.STORE dtypes.void [82, 90]
92 Ops.AFTER dtypes.void [0, 91]
93 Ops.BARRIER dtypes.void [92]
94 Ops.AFTER dtypes.f32 [81, 93]
95 Ops.SHRINK dtypes.f32 [94, 61, 39]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [96, 16]
98 Ops.ADD dtypes.f32 [80, 97]
99 Ops.STORE dtypes.void [79, 98]
100 Ops.INDEX dtypes.f32 [78, 22]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.INDEX dtypes.f32 [96, 22]
103 Ops.ADD dtypes.f32 [101, 102]
104 Ops.STORE dtypes.void [100, 103]
105 Ops.AFTER dtypes.void [0, 66, 71, 99, 104]
106 Ops.END dtypes.void [105, 27]
107 Ops.AFTER dtypes.f32 [13, 106]
108 Ops.INDEX dtypes.f32 [107, 16]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.CONST dtypes.weakfloat [] 1.0
111 Ops.CAST dtypes.f32 [110] dtypes.f32
112 Ops.CONST dtypes.weakfloat [] -1.4426950216293335
113 Ops.CAST dtypes.f32 [112] dtypes.f32
114 Ops.MUL dtypes.f32 [109, 113]
115 Ops.EXP2 dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [111, 115]
117 Ops.RECIP dtypes.f32 [116]
118 Ops.MUL dtypes.f32 [109, 117]
119 Ops.AFTER dtypes.f32 [72, 106]
120 Ops.INDEX dtypes.f32 [119, 16]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.MUL dtypes.f32 [118, 121]
123 Ops.CMPEQ dtypes.bool [36, 16]
124 Ops.STORE dtypes.void [11, 122, 123]
125 Ops.ADD dtypes.i32 [10, 4]
126 Ops.INDEX dtypes.f32 [2, 125]
127 Ops.INDEX dtypes.f32 [107, 22]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.MUL dtypes.f32 [128, 113]
130 Ops.EXP2 dtypes.f32 [129]
131 Ops.ADD dtypes.f32 [111, 130]
132 Ops.RECIP dtypes.f32 [131]
133 Ops.MUL dtypes.f32 [128, 132]
134 Ops.INDEX dtypes.f32 [119, 22]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.MUL dtypes.f32 [133, 135]
137 Ops.STORE dtypes.void [126, 136, 123]
138 Ops.AFTER dtypes.void [0, 124, 137]
139 Ops.SINK dtypes.void [138] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), optimized=True)
140 Ops.STORE dtypes.void [11, 122]
141 Ops.STORE dtypes.void [126, 136]
142 Ops.AFTER dtypes.void [0, 140, 141]
143 Ops.SINK dtypes.void [142] KernelInfo(name="r_8_8_64_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(64, AxisType.LOCAL))), estimates=Estimates(ops=1118208, lds=4358400, mem=66304), optimized=True)
144 Ops.IF dtypes.void [123, 11]
145 Ops.ENDIF dtypes.void [144]
146 Ops.IF dtypes.void [123, 126]
147 Ops.ENDIF dtypes.void [146]
148 Ops.LINEAR dtypes.void [1, 2, 25, 41, 44, 45, 83, 12, 13, 72, 31, 32, 81, 26, 36, 42, 43, 3, 4, 5, 6, 7, 8, 9, 10, 33, 34, 46, 47, 48, 49, 51, 52, 53, 84, 85, 87, 88, 0, 14, 15, 16, 17, 18, 19, 21, 22, 23, 35, 37, 38, 39, 40, 50, 54, 55, 56, 57, 58, 59, 73, 74, 76, 82, 86, 89, 90, 91, 92, 93, 94, 20, 24, 75, 77, 27, 28, 29, 30, 60, 61, 62, 63, 67, 68, 78, 79, 80, 95, 96, 100, 101, 64, 65, 69, 70, 97, 98, 102, 103, 66, 71, 99, 104, 105, 106, 107, 108, 109, 119, 120, 121, 127, 128, 134, 135, 11, 110, 111, 112, 113, 114, 115, 116, 117, 118, 122, 123, 125, 126, 129, 130, 131, 132, 133, 136, 144, 140, 145, 146, 141, 147, 142, 143]
149 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 512))) r_8_8_64_2(float* data0_128, float* data1_64, float* data2_8192, float* data3_8192) {\n  float buf0[2];\n  float buf1[2];\n  __attribute__((shared, aligned(16)))float buf2[1024];\n  __attribute__((shared, aligned(16)))float buf3[1024];\n  int lidx1 = __ockl_get_local_id(1); /* 64 */\n  float val0 = (*(data1_64+lidx1));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val1 = (*(data2_8192+alu1));\n  int alu2 = (alu1+8);\n  float val2 = (*(data2_8192+alu2));\n  float val3 = (*(data3_8192+alu1));\n  float val4 = (*(data3_8192+alu2));\n  int alu3 = (lidx0<<7);\n  int alu4 = (alu3+(lidx1<<1));\n  *((float2*)((buf2+alu4))) = make_float2((val0*val1),(val0*val2));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *((float2*)((buf3+alu4))) = make_float2((val0*val3),(val0*val4));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 64; Lidx105++) {\n    int alu13 = (alu3+(Lidx105<<1));\n    float2 val5 = (*((float2*)((buf2+alu13))));\n    float2 val6 = (*((float2*)((buf3+alu13))));\n    *(buf0+0) = ((*(buf0+0))+val5.x);\n    *(buf0+1) = ((*(buf0+1))+val5.y);\n    *(buf1+0) = ((*(buf1+0))+val6.x);\n    *(buf1+1) = ((*(buf1+1))+val6.y);\n  }\n  float val7 = (*(buf0+0));\n  float val8 = (*(buf0+1));\n  bool alu19 = (lidx1==0);\n  if (alu19) {\n    *(data0_128+alu0) = (val7*(1/(1.0f+__ocml_exp2_f32((val7*-1.4426950216293335f))))*(*(buf1+0)));\n  }\n  if (alu19) {\n    *(data0_128+(alu0+8)) = (val8*(1/(1.0f+__ocml_exp2_f32((val8*-1.4426950216293335f))))*(*(buf1+1)));\n  }\n}"
150 Ops.PROGRAM dtypes.void [143, 148, 149] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 64, 1), params=(%2, %41, %45, %83), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
151 Ops.SINK dtypes.void [139, 150]

