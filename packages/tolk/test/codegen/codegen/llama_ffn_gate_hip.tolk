# tolk D89 D563
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.AFTER dtypes.f32 [2, 5]
7 Ops.CONST dtypes.weakint [] 2
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SPECIAL dtypes.i32 [8] "gidx0"
10 Ops.SHL dtypes.i32 [9, 8]
11 Ops.CONST dtypes.weakint [] 4
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.SHRINK dtypes.f32 [6, 10, 12]
14 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.CMPEQ dtypes.bool [5, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.WHERE dtypes.i32 [17, 19, 16]
21 Ops.CONST dtypes.weakint [] 64
22 Ops.BUFFER dtypes.f32 [21] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
23 Ops.CONST dtypes.weakint [] 3
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [5, 24]
26 Ops.SHRINK dtypes.f32 [22, 25, 12]
27 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 5]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.PARAM dtypes.f32 [7] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.SHRINK dtypes.f32 [30, 16, 8]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.INDEX dtypes.f32 [32, 16]
34 Ops.RECIP dtypes.f32 [33]
35 Ops.MUL dtypes.f32 [29, 34]
36 Ops.PARAM dtypes.f32 [3] ParamArg(slot=3, dtype=dtypes.f32)
37 Ops.INDEX dtypes.f32 [36, 5]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.MUL dtypes.f32 [35, 38]
40 Ops.PARAM dtypes.f32 [21] ParamArg(slot=4, dtype=dtypes.f32)
41 Ops.CONST dtypes.weakint [] 5
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.SHL dtypes.i32 [9, 42]
44 Ops.ADD dtypes.i32 [43, 5]
45 Ops.INDEX dtypes.f32 [40, 44]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.MUL dtypes.f32 [39, 46]
48 Ops.ADD dtypes.i32 [5, 4]
49 Ops.INDEX dtypes.f32 [27, 48]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.INDEX dtypes.f32 [32, 19]
52 Ops.RECIP dtypes.f32 [51]
53 Ops.MUL dtypes.f32 [50, 52]
54 Ops.MUL dtypes.f32 [53, 38]
55 Ops.MUL dtypes.f32 [54, 46]
56 Ops.ADD dtypes.i32 [44, 4]
57 Ops.INDEX dtypes.f32 [40, 56]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.MUL dtypes.f32 [39, 58]
60 Ops.MUL dtypes.f32 [54, 58]
61 Ops.STACK dtypes.f32 [47, 55, 59, 60]
62 Ops.STORE dtypes.void [26, 61]
63 Ops.ADD dtypes.i32 [25, 12]
64 Ops.SHRINK dtypes.f32 [22, 63, 12]
65 Ops.CAST dtypes.i32 [1] dtypes.i32
66 Ops.ADD dtypes.i32 [44, 65]
67 Ops.INDEX dtypes.f32 [40, 66]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [39, 68]
70 Ops.MUL dtypes.f32 [54, 68]
71 Ops.CONST dtypes.weakint [] 24
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.ADD dtypes.i32 [44, 72]
74 Ops.INDEX dtypes.f32 [40, 73]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.MUL dtypes.f32 [39, 75]
77 Ops.MUL dtypes.f32 [54, 75]
78 Ops.STACK dtypes.f32 [69, 70, 76, 77]
79 Ops.STORE dtypes.void [64, 78]
80 Ops.AFTER dtypes.void [0, 62, 79]
81 Ops.BARRIER dtypes.void [80]
82 Ops.AFTER dtypes.i32 [20, 9, 5, 81]
83 Ops.RANGE dtypes.i32 [82] (AxisType.LOOP, 105)
84 Ops.AFTER dtypes.f32 [14, 9, 83]
85 Ops.INDEX dtypes.f32 [84, 16]
86 Ops.CONST dtypes.weakfloat [] 0.0
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.STORE dtypes.void [85, 87]
89 Ops.INDEX dtypes.f32 [84, 19]
90 Ops.STORE dtypes.void [89, 87]
91 Ops.INDEX dtypes.f32 [84, 8]
92 Ops.STORE dtypes.void [91, 87]
93 Ops.INDEX dtypes.f32 [84, 24]
94 Ops.STORE dtypes.void [93, 87]
95 Ops.INDEX dtypes.f32 [84, 12]
96 Ops.STORE dtypes.void [95, 87]
97 Ops.INDEX dtypes.f32 [84, 42]
98 Ops.STORE dtypes.void [97, 87]
99 Ops.CONST dtypes.weakint [] 6
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.INDEX dtypes.f32 [84, 100]
102 Ops.STORE dtypes.void [101, 87]
103 Ops.CONST dtypes.weakint [] 7
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.INDEX dtypes.f32 [84, 104]
106 Ops.STORE dtypes.void [105, 87]
107 Ops.AFTER dtypes.i32 [4, 83]
108 Ops.AFTER dtypes.i32 [107, 83]
109 Ops.RANGE dtypes.i32 [108] (AxisType.WEAK, 104)
110 Ops.AFTER dtypes.f32 [14, 88, 90, 92, 94, 96, 98, 102, 106, 109]
111 Ops.INDEX dtypes.f32 [110, 16]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.AFTER dtypes.f32 [22, 81]
114 Ops.SHL dtypes.i32 [109, 24]
115 Ops.SHRINK dtypes.f32 [113, 114, 12]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [116, 16]
118 Ops.ADD dtypes.f32 [112, 117]
119 Ops.STORE dtypes.void [111, 118]
120 Ops.INDEX dtypes.f32 [110, 19]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.INDEX dtypes.f32 [116, 19]
123 Ops.ADD dtypes.f32 [121, 122]
124 Ops.STORE dtypes.void [120, 123]
125 Ops.INDEX dtypes.f32 [110, 8]
126 Ops.LOAD dtypes.f32 [125]
127 Ops.INDEX dtypes.f32 [116, 8]
128 Ops.ADD dtypes.f32 [126, 127]
129 Ops.STORE dtypes.void [125, 128]
130 Ops.INDEX dtypes.f32 [110, 24]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.INDEX dtypes.f32 [116, 24]
133 Ops.ADD dtypes.f32 [131, 132]
134 Ops.STORE dtypes.void [130, 133]
135 Ops.INDEX dtypes.f32 [110, 12]
136 Ops.LOAD dtypes.f32 [135]
137 Ops.ADD dtypes.i32 [114, 12]
138 Ops.SHRINK dtypes.f32 [113, 137, 12]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.INDEX dtypes.f32 [139, 16]
141 Ops.ADD dtypes.f32 [136, 140]
142 Ops.STORE dtypes.void [135, 141]
143 Ops.INDEX dtypes.f32 [110, 42]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.INDEX dtypes.f32 [139, 19]
146 Ops.ADD dtypes.f32 [144, 145]
147 Ops.STORE dtypes.void [143, 146]
148 Ops.INDEX dtypes.f32 [110, 100]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.INDEX dtypes.f32 [139, 8]
151 Ops.ADD dtypes.f32 [149, 150]
152 Ops.STORE dtypes.void [148, 151]
153 Ops.INDEX dtypes.f32 [110, 104]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.INDEX dtypes.f32 [139, 24]
156 Ops.ADD dtypes.f32 [154, 155]
157 Ops.STORE dtypes.void [153, 156]
158 Ops.AFTER dtypes.void [0, 119, 124, 129, 134, 142, 147, 152, 157]
159 Ops.END dtypes.void [158, 109]
160 Ops.AFTER dtypes.f32 [14, 159]
161 Ops.INDEX dtypes.f32 [160, 16]
162 Ops.LOAD dtypes.f32 [161]
163 Ops.INDEX dtypes.f32 [160, 8]
164 Ops.LOAD dtypes.f32 [163]
165 Ops.INDEX dtypes.f32 [160, 12]
166 Ops.LOAD dtypes.f32 [165]
167 Ops.INDEX dtypes.f32 [160, 100]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.STACK dtypes.f32 [162, 164, 166, 168]
170 Ops.STORE dtypes.void [13, 169]
171 Ops.ADD dtypes.i32 [10, 4]
172 Ops.SHRINK dtypes.f32 [6, 171, 12]
173 Ops.INDEX dtypes.f32 [160, 19]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.INDEX dtypes.f32 [160, 24]
176 Ops.LOAD dtypes.f32 [175]
177 Ops.INDEX dtypes.f32 [160, 42]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.INDEX dtypes.f32 [160, 104]
180 Ops.LOAD dtypes.f32 [179]
181 Ops.STACK dtypes.f32 [174, 176, 178, 180]
182 Ops.STORE dtypes.void [172, 181]
183 Ops.AFTER dtypes.void [0, 170, 182]
184 Ops.END dtypes.void [183, 83]
185 Ops.AFTER dtypes.void [0, 184, 184]
186 Ops.SINK dtypes.void [185] KernelInfo(name="r_2_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
187 Ops.SINK dtypes.void [185] KernelInfo(name="r_2_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=1280, lds=5568, mem=424), optimized=True)
188 Ops.LINEAR dtypes.void [1, 2, 27, 7, 30, 3, 36, 21, 40, 14, 22, 4, 5, 28, 29, 8, 15, 16, 31, 32, 37, 38, 9, 41, 42, 43, 44, 45, 46, 48, 49, 50, 56, 57, 58, 65, 66, 67, 68, 71, 72, 73, 74, 75, 0, 6, 10, 11, 12, 13, 17, 18, 19, 20, 23, 24, 25, 26, 33, 34, 35, 39, 47, 51, 52, 53, 54, 55, 59, 60, 61, 63, 64, 69, 70, 76, 77, 78, 62, 79, 80, 81, 82, 86, 87, 99, 100, 103, 104, 113, 171, 172, 83, 84, 85, 89, 91, 93, 95, 97, 101, 105, 107, 108, 88, 90, 92, 94, 96, 98, 102, 106, 109, 110, 111, 112, 114, 115, 116, 120, 121, 125, 126, 130, 131, 135, 136, 137, 138, 139, 143, 144, 148, 149, 153, 154, 117, 118, 122, 123, 127, 128, 132, 133, 140, 141, 145, 146, 150, 151, 155, 156, 119, 124, 129, 134, 142, 147, 152, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 173, 174, 175, 176, 177, 178, 179, 180, 169, 181, 170, 182, 183, 184, 185, 187]
189 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_2_8_2_4(float* data0_16, float* data1_16, float* data2_2, float* data3_8, float* data4_64) {\n  float buf0[8];\n  __attribute__((shared, aligned(16)))float buf1[64];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  float val0 = (*(data1_16+lidx0));\n  float2 val1 = (*((float2*)((data2_2+0))));\n  float val2 = (*(data3_8+lidx0));\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  float val3 = (*(data4_64+alu0));\n  float val4 = (*(data1_16+(lidx0+8)));\n  float val5 = (*(data4_64+(alu0+8)));\n  float val6 = (*(data4_64+(alu0+16)));\n  float val7 = (*(data4_64+(alu0+24)));\n  int alu1 = (gidx0<<2);\n  int alu2 = ((lidx0==0)?1:0);\n  int alu3 = (lidx0<<3);\n  float alu4 = (val0*(1/val1.x)*val2);\n  float alu5 = (val4*(1/val1.y)*val2);\n  *((float4*)((buf1+alu3))) = make_float4((alu4*val3),(alu5*val3),(alu4*val5),(alu5*val5));\n  *((float4*)((buf1+(alu3+4)))) = make_float4((alu4*val6),(alu5*val6),(alu4*val7),(alu5*val7));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  for (int Lidx105 = 0; Lidx105 < alu2; Lidx105++) {\n    *(buf0+0) = 0.0f;\n    *(buf0+1) = 0.0f;\n    *(buf0+2) = 0.0f;\n    *(buf0+3) = 0.0f;\n    *(buf0+4) = 0.0f;\n    *(buf0+5) = 0.0f;\n    *(buf0+6) = 0.0f;\n    *(buf0+7) = 0.0f;\n    for (int Lidx104 = 0; Lidx104 < 8; Lidx104++) {\n      int alu17 = (Lidx104<<3);\n      float4 val8 = (*((float4*)((buf1+alu17))));\n      float4 val9 = (*((float4*)((buf1+(alu17+4)))));\n      *(buf0+0) = ((*(buf0+0))+val8.x);\n      *(buf0+1) = ((*(buf0+1))+val8.y);\n      *(buf0+2) = ((*(buf0+2))+val8.z);\n      *(buf0+3) = ((*(buf0+3))+val8.w);\n      *(buf0+4) = ((*(buf0+4))+val9.x);\n      *(buf0+5) = ((*(buf0+5))+val9.y);\n      *(buf0+6) = ((*(buf0+6))+val9.z);\n      *(buf0+7) = ((*(buf0+7))+val9.w);\n    }\n    *((float4*)((data0_16+alu1))) = make_float4((*(buf0+0)),(*(buf0+2)),(*(buf0+4)),(*(buf0+6)));\n    *((float4*)((data0_16+(alu1+8)))) = make_float4((*(buf0+1)),(*(buf0+3)),(*(buf0+5)),(*(buf0+7)));\n  }\n}"
190 Ops.PROGRAM dtypes.void [187, 188, 189] ProgramInfo(global_size=(2, 1, 1), local_size=(8, 1, 1), params=(%2, %27, %30, %36, %40), globals=(0, 1, 2, 3, 4), outs=(0,), ins=(1, 2, 3, 4), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
191 Ops.SINK dtypes.void [186, 190]

