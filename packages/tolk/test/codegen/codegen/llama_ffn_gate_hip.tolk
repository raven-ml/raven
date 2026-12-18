# tolk D89
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.SHL dtypes.i32 [5, 4]
7 Ops.CONST dtypes.weakint [] 4
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHRINK dtypes.f32 [2, 6, 8]
10 Ops.CONST dtypes.weakint [] 8
11 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
12 Ops.AFTER dtypes.f32 [11, 5]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.INDEX dtypes.f32 [12, 14]
16 Ops.CONST dtypes.weakfloat [] 0.0
17 Ops.CAST dtypes.f32 [16] dtypes.f32
18 Ops.STORE dtypes.void [15, 17]
19 Ops.CONST dtypes.weakint [] 1
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.INDEX dtypes.f32 [12, 20]
22 Ops.STORE dtypes.void [21, 17]
23 Ops.INDEX dtypes.f32 [12, 4]
24 Ops.STORE dtypes.void [23, 17]
25 Ops.CONST dtypes.weakint [] 3
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.INDEX dtypes.f32 [12, 26]
28 Ops.STORE dtypes.void [27, 17]
29 Ops.INDEX dtypes.f32 [12, 8]
30 Ops.STORE dtypes.void [29, 17]
31 Ops.CONST dtypes.weakint [] 5
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.INDEX dtypes.f32 [12, 32]
34 Ops.STORE dtypes.void [33, 17]
35 Ops.CONST dtypes.weakint [] 6
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.f32 [12, 36]
38 Ops.STORE dtypes.void [37, 17]
39 Ops.CONST dtypes.weakint [] 7
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.INDEX dtypes.f32 [12, 40]
42 Ops.STORE dtypes.void [41, 17]
43 Ops.CAST dtypes.i32 [10] dtypes.i32
44 Ops.RANGE dtypes.i32 [43] (AxisType.WEAK, 104)
45 Ops.AFTER dtypes.f32 [11, 18, 22, 24, 28, 30, 34, 38, 42, 44]
46 Ops.INDEX dtypes.f32 [45, 14]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.CONST dtypes.weakint [] 64
49 Ops.BUFFER dtypes.f32 [48] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
50 Ops.SPECIAL dtypes.i32 [43] "lidx0"
51 Ops.SHL dtypes.i32 [50, 26]
52 Ops.SHRINK dtypes.f32 [49, 51, 8]
53 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
54 Ops.INDEX dtypes.f32 [53, 50]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.PARAM dtypes.f32 [3] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.SHRINK dtypes.f32 [56, 14, 4]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.INDEX dtypes.f32 [58, 14]
60 Ops.RECIP dtypes.f32 [59]
61 Ops.MUL dtypes.f32 [55, 60]
62 Ops.PARAM dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 50]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.MUL dtypes.f32 [61, 64]
66 Ops.PARAM dtypes.f32 [48] ParamArg(slot=4, dtype=dtypes.f32)
67 Ops.SHL dtypes.i32 [5, 32]
68 Ops.ADD dtypes.i32 [67, 50]
69 Ops.INDEX dtypes.f32 [66, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.MUL dtypes.f32 [65, 70]
72 Ops.ADD dtypes.i32 [50, 43]
73 Ops.INDEX dtypes.f32 [53, 72]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.INDEX dtypes.f32 [58, 20]
76 Ops.RECIP dtypes.f32 [75]
77 Ops.MUL dtypes.f32 [74, 76]
78 Ops.MUL dtypes.f32 [77, 64]
79 Ops.MUL dtypes.f32 [78, 70]
80 Ops.ADD dtypes.i32 [68, 43]
81 Ops.INDEX dtypes.f32 [66, 80]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.MUL dtypes.f32 [65, 82]
84 Ops.MUL dtypes.f32 [78, 82]
85 Ops.STACK dtypes.f32 [71, 79, 83, 84]
86 Ops.STORE dtypes.void [52, 85]
87 Ops.ADD dtypes.i32 [51, 8]
88 Ops.SHRINK dtypes.f32 [49, 87, 8]
89 Ops.CAST dtypes.i32 [1] dtypes.i32
90 Ops.ADD dtypes.i32 [68, 89]
91 Ops.INDEX dtypes.f32 [66, 90]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.MUL dtypes.f32 [65, 92]
94 Ops.MUL dtypes.f32 [78, 92]
95 Ops.CONST dtypes.weakint [] 24
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [68, 96]
98 Ops.INDEX dtypes.f32 [66, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.MUL dtypes.f32 [65, 99]
101 Ops.MUL dtypes.f32 [78, 99]
102 Ops.STACK dtypes.f32 [93, 94, 100, 101]
103 Ops.STORE dtypes.void [88, 102]
104 Ops.AFTER dtypes.void [0, 86, 103]
105 Ops.BARRIER dtypes.void [104]
106 Ops.AFTER dtypes.f32 [49, 105]
107 Ops.SHL dtypes.i32 [44, 26]
108 Ops.SHRINK dtypes.f32 [106, 107, 8]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [109, 14]
111 Ops.ADD dtypes.f32 [47, 110]
112 Ops.STORE dtypes.void [46, 111]
113 Ops.INDEX dtypes.f32 [45, 20]
114 Ops.LOAD dtypes.f32 [113]
115 Ops.INDEX dtypes.f32 [109, 20]
116 Ops.ADD dtypes.f32 [114, 115]
117 Ops.STORE dtypes.void [113, 116]
118 Ops.INDEX dtypes.f32 [45, 4]
119 Ops.LOAD dtypes.f32 [118]
120 Ops.INDEX dtypes.f32 [109, 4]
121 Ops.ADD dtypes.f32 [119, 120]
122 Ops.STORE dtypes.void [118, 121]
123 Ops.INDEX dtypes.f32 [45, 26]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.INDEX dtypes.f32 [109, 26]
126 Ops.ADD dtypes.f32 [124, 125]
127 Ops.STORE dtypes.void [123, 126]
128 Ops.INDEX dtypes.f32 [45, 8]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.ADD dtypes.i32 [107, 8]
131 Ops.SHRINK dtypes.f32 [106, 130, 8]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.INDEX dtypes.f32 [132, 14]
134 Ops.ADD dtypes.f32 [129, 133]
135 Ops.STORE dtypes.void [128, 134]
136 Ops.INDEX dtypes.f32 [45, 32]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.INDEX dtypes.f32 [132, 20]
139 Ops.ADD dtypes.f32 [137, 138]
140 Ops.STORE dtypes.void [136, 139]
141 Ops.INDEX dtypes.f32 [45, 36]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.INDEX dtypes.f32 [132, 4]
144 Ops.ADD dtypes.f32 [142, 143]
145 Ops.STORE dtypes.void [141, 144]
146 Ops.INDEX dtypes.f32 [45, 40]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.INDEX dtypes.f32 [132, 26]
149 Ops.ADD dtypes.f32 [147, 148]
150 Ops.STORE dtypes.void [146, 149]
151 Ops.AFTER dtypes.void [0, 112, 117, 122, 127, 135, 140, 145, 150]
152 Ops.END dtypes.void [151, 44]
153 Ops.AFTER dtypes.f32 [11, 152]
154 Ops.INDEX dtypes.f32 [153, 14]
155 Ops.LOAD dtypes.f32 [154]
156 Ops.INDEX dtypes.f32 [153, 4]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.INDEX dtypes.f32 [153, 8]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.INDEX dtypes.f32 [153, 36]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.STACK dtypes.f32 [155, 157, 159, 161]
163 Ops.CMPEQ dtypes.bool [50, 14]
164 Ops.STORE dtypes.void [9, 162, 163]
165 Ops.ADD dtypes.i32 [6, 43]
166 Ops.SHRINK dtypes.f32 [2, 165, 8]
167 Ops.INDEX dtypes.f32 [153, 20]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.INDEX dtypes.f32 [153, 26]
170 Ops.LOAD dtypes.f32 [169]
171 Ops.INDEX dtypes.f32 [153, 32]
172 Ops.LOAD dtypes.f32 [171]
173 Ops.INDEX dtypes.f32 [153, 40]
174 Ops.LOAD dtypes.f32 [173]
175 Ops.STACK dtypes.f32 [168, 170, 172, 174]
176 Ops.STORE dtypes.void [166, 175, 163]
177 Ops.AFTER dtypes.void [0, 164, 176]
178 Ops.SINK dtypes.void [177] KernelInfo(name="r_2_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
179 Ops.STORE dtypes.void [9, 162]
180 Ops.STORE dtypes.void [166, 175]
181 Ops.AFTER dtypes.void [0, 179, 180]
182 Ops.SINK dtypes.void [181] KernelInfo(name="r_2_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=1264, lds=5568, mem=424), optimized=True)
183 Ops.IF dtypes.void [163, 9]
184 Ops.ENDIF dtypes.void [183]
185 Ops.IF dtypes.void [163, 166]
186 Ops.ENDIF dtypes.void [185]
187 Ops.LINEAR dtypes.void [1, 2, 53, 3, 56, 10, 62, 48, 66, 11, 49, 43, 50, 54, 55, 4, 13, 14, 57, 58, 63, 64, 5, 31, 32, 67, 68, 69, 70, 72, 73, 74, 80, 81, 82, 89, 90, 91, 92, 95, 96, 97, 98, 99, 0, 7, 8, 12, 15, 16, 17, 19, 20, 21, 23, 25, 26, 27, 29, 33, 35, 36, 37, 39, 40, 41, 51, 52, 59, 60, 61, 65, 71, 75, 76, 77, 78, 79, 83, 84, 85, 87, 88, 93, 94, 100, 101, 102, 86, 103, 104, 105, 106, 18, 22, 24, 28, 30, 34, 38, 42, 44, 45, 46, 47, 107, 108, 109, 113, 114, 118, 119, 123, 124, 128, 129, 130, 131, 132, 136, 137, 141, 142, 146, 147, 110, 111, 115, 116, 120, 121, 125, 126, 133, 134, 138, 139, 143, 144, 148, 149, 112, 117, 122, 127, 135, 140, 145, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 167, 168, 169, 170, 171, 172, 173, 174, 6, 9, 162, 163, 165, 166, 175, 183, 179, 184, 185, 180, 186, 181, 182]
188 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_2_8_2_4(float* data0_16, float* data1_16, float* data2_2, float* data3_8, float* data4_64) {\n  float buf0[8];\n  __attribute__((shared, aligned(16)))float buf1[64];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  float val0 = (*(data1_16+lidx0));\n  float2 val1 = (*((float2*)((data2_2+0))));\n  float val2 = (*(data3_8+lidx0));\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  float val3 = (*(data4_64+alu0));\n  float val4 = (*(data1_16+(lidx0+8)));\n  float val5 = (*(data4_64+(alu0+8)));\n  float val6 = (*(data4_64+(alu0+16)));\n  float val7 = (*(data4_64+(alu0+24)));\n  int alu1 = (lidx0<<3);\n  float alu2 = (val0*(1/val1.x)*val2);\n  float alu3 = (val4*(1/val1.y)*val2);\n  *((float4*)((buf1+alu1))) = make_float4((alu2*val3),(alu3*val3),(alu2*val5),(alu3*val5));\n  *((float4*)((buf1+(alu1+4)))) = make_float4((alu2*val6),(alu3*val6),(alu2*val7),(alu3*val7));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 8; Lidx104++) {\n    int alu15 = (Lidx104<<3);\n    float4 val8 = (*((float4*)((buf1+alu15))));\n    float4 val9 = (*((float4*)((buf1+(alu15+4)))));\n    *(buf0+0) = ((*(buf0+0))+val8.x);\n    *(buf0+1) = ((*(buf0+1))+val8.y);\n    *(buf0+2) = ((*(buf0+2))+val8.z);\n    *(buf0+3) = ((*(buf0+3))+val8.w);\n    *(buf0+4) = ((*(buf0+4))+val9.x);\n    *(buf0+5) = ((*(buf0+5))+val9.y);\n    *(buf0+6) = ((*(buf0+6))+val9.z);\n    *(buf0+7) = ((*(buf0+7))+val9.w);\n  }\n  int alu25 = (gidx0<<2);\n  bool alu26 = (lidx0==0);\n  if (alu26) {\n    *((float4*)((data0_16+alu25))) = make_float4((*(buf0+0)),(*(buf0+2)),(*(buf0+4)),(*(buf0+6)));\n  }\n  if (alu26) {\n    *((float4*)((data0_16+(alu25+8)))) = make_float4((*(buf0+1)),(*(buf0+3)),(*(buf0+5)),(*(buf0+7)));\n  }\n}"
189 Ops.PROGRAM dtypes.void [182, 187, 188] ProgramInfo(global_size=(2, 1, 1), local_size=(8, 1, 1), params=(%2, %53, %56, %62, %66), globals=(0, 1, 2, 3, 4), outs=(0,), ins=(1, 2, 3, 4), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
190 Ops.SINK dtypes.void [178, 189]

