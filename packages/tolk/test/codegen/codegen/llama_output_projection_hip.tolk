# tolk D89
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [2, 8, 10]
12 Ops.BUFFER dtypes.f32 [3] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
30 Ops.INDEX dtypes.f32 [13, 10]
31 Ops.STORE dtypes.void [30, 18]
32 Ops.CONST dtypes.weakint [] 5
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.INDEX dtypes.f32 [13, 33]
35 Ops.STORE dtypes.void [34, 18]
36 Ops.CONST dtypes.weakint [] 6
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.f32 [13, 37]
39 Ops.STORE dtypes.void [38, 18]
40 Ops.CONST dtypes.weakint [] 7
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.INDEX dtypes.f32 [13, 41]
43 Ops.STORE dtypes.void [42, 18]
44 Ops.RANGE dtypes.i32 [4] (AxisType.WEAK, 104)
45 Ops.AFTER dtypes.f32 [12, 19, 23, 25, 29, 31, 35, 39, 43, 44]
46 Ops.INDEX dtypes.f32 [45, 15]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
49 Ops.SPECIAL dtypes.i32 [4] "lidx0"
50 Ops.SHL dtypes.i32 [49, 27]
51 Ops.SHRINK dtypes.f32 [48, 50, 10]
52 Ops.CONST dtypes.weakint [] 16
53 Ops.PARAM dtypes.f32 [52] ParamArg(slot=1, dtype=dtypes.f32)
54 Ops.INDEX dtypes.f32 [53, 49]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.CONST dtypes.weakint [] 256
57 Ops.PARAM dtypes.f32 [56] ParamArg(slot=2, dtype=dtypes.f32)
58 Ops.SHL dtypes.i32 [5, 33]
59 Ops.ADD dtypes.i32 [58, 49]
60 Ops.INDEX dtypes.f32 [57, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.MUL dtypes.f32 [55, 61]
63 Ops.ADD dtypes.i32 [49, 4]
64 Ops.INDEX dtypes.f32 [53, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.MUL dtypes.f32 [65, 61]
67 Ops.ADD dtypes.i32 [59, 4]
68 Ops.INDEX dtypes.f32 [57, 67]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.MUL dtypes.f32 [55, 69]
71 Ops.MUL dtypes.f32 [65, 69]
72 Ops.STACK dtypes.f32 [62, 66, 70, 71]
73 Ops.STORE dtypes.void [51, 72]
74 Ops.ADD dtypes.i32 [50, 10]
75 Ops.SHRINK dtypes.f32 [48, 74, 10]
76 Ops.CAST dtypes.i32 [52] dtypes.i32
77 Ops.ADD dtypes.i32 [59, 76]
78 Ops.INDEX dtypes.f32 [57, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.MUL dtypes.f32 [55, 79]
81 Ops.MUL dtypes.f32 [65, 79]
82 Ops.CONST dtypes.weakint [] 24
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.ADD dtypes.i32 [59, 83]
85 Ops.INDEX dtypes.f32 [57, 84]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.MUL dtypes.f32 [55, 86]
88 Ops.MUL dtypes.f32 [65, 86]
89 Ops.STACK dtypes.f32 [80, 81, 87, 88]
90 Ops.STORE dtypes.void [75, 89]
91 Ops.AFTER dtypes.void [0, 73, 90]
92 Ops.BARRIER dtypes.void [91]
93 Ops.AFTER dtypes.f32 [48, 92]
94 Ops.SHL dtypes.i32 [44, 27]
95 Ops.SHRINK dtypes.f32 [93, 94, 10]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.INDEX dtypes.f32 [96, 15]
98 Ops.ADD dtypes.f32 [47, 97]
99 Ops.STORE dtypes.void [46, 98]
100 Ops.INDEX dtypes.f32 [45, 21]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.INDEX dtypes.f32 [96, 21]
103 Ops.ADD dtypes.f32 [101, 102]
104 Ops.STORE dtypes.void [100, 103]
105 Ops.INDEX dtypes.f32 [45, 7]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.INDEX dtypes.f32 [96, 7]
108 Ops.ADD dtypes.f32 [106, 107]
109 Ops.STORE dtypes.void [105, 108]
110 Ops.INDEX dtypes.f32 [45, 27]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.INDEX dtypes.f32 [96, 27]
113 Ops.ADD dtypes.f32 [111, 112]
114 Ops.STORE dtypes.void [110, 113]
115 Ops.INDEX dtypes.f32 [45, 10]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.ADD dtypes.i32 [94, 10]
118 Ops.SHRINK dtypes.f32 [93, 117, 10]
119 Ops.LOAD dtypes.f32 [118]
120 Ops.INDEX dtypes.f32 [119, 15]
121 Ops.ADD dtypes.f32 [116, 120]
122 Ops.STORE dtypes.void [115, 121]
123 Ops.INDEX dtypes.f32 [45, 33]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.INDEX dtypes.f32 [119, 21]
126 Ops.ADD dtypes.f32 [124, 125]
127 Ops.STORE dtypes.void [123, 126]
128 Ops.INDEX dtypes.f32 [45, 37]
129 Ops.LOAD dtypes.f32 [128]
130 Ops.INDEX dtypes.f32 [119, 7]
131 Ops.ADD dtypes.f32 [129, 130]
132 Ops.STORE dtypes.void [128, 131]
133 Ops.INDEX dtypes.f32 [45, 41]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.INDEX dtypes.f32 [119, 27]
136 Ops.ADD dtypes.f32 [134, 135]
137 Ops.STORE dtypes.void [133, 136]
138 Ops.AFTER dtypes.void [0, 99, 104, 109, 114, 122, 127, 132, 137]
139 Ops.END dtypes.void [138, 44]
140 Ops.AFTER dtypes.f32 [12, 139]
141 Ops.INDEX dtypes.f32 [140, 15]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.INDEX dtypes.f32 [140, 7]
144 Ops.LOAD dtypes.f32 [143]
145 Ops.INDEX dtypes.f32 [140, 10]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.INDEX dtypes.f32 [140, 37]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.STACK dtypes.f32 [142, 144, 146, 148]
150 Ops.CMPEQ dtypes.bool [49, 15]
151 Ops.STORE dtypes.void [11, 149, 150]
152 Ops.CONST dtypes.weakint [] 32
153 Ops.CAST dtypes.i32 [152] dtypes.i32
154 Ops.ADD dtypes.i32 [8, 153]
155 Ops.SHRINK dtypes.f32 [2, 154, 10]
156 Ops.INDEX dtypes.f32 [140, 21]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.INDEX dtypes.f32 [140, 27]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.INDEX dtypes.f32 [140, 33]
161 Ops.LOAD dtypes.f32 [160]
162 Ops.INDEX dtypes.f32 [140, 41]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.STACK dtypes.f32 [157, 159, 161, 163]
165 Ops.STORE dtypes.void [155, 164, 150]
166 Ops.AFTER dtypes.void [0, 151, 165]
167 Ops.SINK dtypes.void [166] KernelInfo(name="r_8_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
168 Ops.STORE dtypes.void [11, 149]
169 Ops.STORE dtypes.void [155, 164]
170 Ops.AFTER dtypes.void [0, 168, 169]
171 Ops.SINK dtypes.void [170] KernelInfo(name="r_8_8_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=2, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=4672, lds=21792, mem=1344), optimized=True)
172 Ops.IF dtypes.void [150, 11]
173 Ops.ENDIF dtypes.void [172]
174 Ops.IF dtypes.void [150, 155]
175 Ops.ENDIF dtypes.void [174]
176 Ops.LINEAR dtypes.void [1, 2, 52, 53, 56, 57, 3, 12, 48, 4, 49, 54, 55, 5, 32, 33, 58, 59, 60, 61, 63, 64, 65, 67, 68, 69, 76, 77, 78, 79, 82, 83, 84, 85, 86, 0, 6, 7, 9, 10, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 26, 27, 28, 30, 34, 36, 37, 38, 40, 41, 42, 50, 51, 62, 66, 70, 71, 72, 74, 75, 80, 81, 87, 88, 89, 73, 90, 91, 92, 93, 19, 23, 25, 29, 31, 35, 39, 43, 44, 45, 46, 47, 94, 95, 96, 100, 101, 105, 106, 110, 111, 115, 116, 117, 118, 119, 123, 124, 128, 129, 133, 134, 97, 98, 102, 103, 107, 108, 112, 113, 120, 121, 125, 126, 130, 131, 135, 136, 99, 104, 109, 114, 122, 127, 132, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 156, 157, 158, 159, 160, 161, 162, 163, 8, 11, 149, 150, 152, 153, 154, 155, 164, 172, 168, 173, 174, 169, 175, 170, 171]
177 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) r_8_8_2_4(float* data0_64, float* data1_16, float* data2_256) {\n  float buf0[8];\n  __attribute__((shared, aligned(16)))float buf1[64];\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  float val0 = (*(data1_16+lidx0));\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  float val1 = (*(data2_256+alu0));\n  float val2 = (*(data1_16+(lidx0+8)));\n  float val3 = (*(data2_256+(alu0+8)));\n  float val4 = (*(data2_256+(alu0+16)));\n  float val5 = (*(data2_256+(alu0+24)));\n  int alu1 = (lidx0<<3);\n  *((float4*)((buf1+alu1))) = make_float4((val0*val1),(val2*val1),(val0*val3),(val2*val3));\n  *((float4*)((buf1+(alu1+4)))) = make_float4((val0*val4),(val2*val4),(val0*val5),(val2*val5));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 8; Lidx104++) {\n    int alu13 = (Lidx104<<3);\n    float4 val6 = (*((float4*)((buf1+alu13))));\n    float4 val7 = (*((float4*)((buf1+(alu13+4)))));\n    *(buf0+0) = ((*(buf0+0))+val6.x);\n    *(buf0+1) = ((*(buf0+1))+val6.y);\n    *(buf0+2) = ((*(buf0+2))+val6.z);\n    *(buf0+3) = ((*(buf0+3))+val6.w);\n    *(buf0+4) = ((*(buf0+4))+val7.x);\n    *(buf0+5) = ((*(buf0+5))+val7.y);\n    *(buf0+6) = ((*(buf0+6))+val7.z);\n    *(buf0+7) = ((*(buf0+7))+val7.w);\n  }\n  int alu23 = (gidx0<<2);\n  bool alu24 = (lidx0==0);\n  if (alu24) {\n    *((float4*)((data0_64+alu23))) = make_float4((*(buf0+0)),(*(buf0+2)),(*(buf0+4)),(*(buf0+6)));\n  }\n  if (alu24) {\n    *((float4*)((data0_64+(alu23+32)))) = make_float4((*(buf0+1)),(*(buf0+3)),(*(buf0+5)),(*(buf0+7)));\n  }\n}"
178 Ops.PROGRAM dtypes.void [171, 176, 177] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 1, 1), params=(%2, %53, %57), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
179 Ops.SINK dtypes.void [167, 178]

