# tolk D25 D88 D89 golden=30083dea18e1988ead769214f09927bc
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [7] "lidx1"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.BUFFER dtypes.f32 [6] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.AFTER dtypes.f32 [14, 5, 9]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.STORE dtypes.void [18, 13]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [15, 21]
23 Ops.STORE dtypes.void [22, 13]
24 Ops.CONST dtypes.weakint [] 2
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.f32 [15, 25]
27 Ops.STORE dtypes.void [26, 13]
28 Ops.CONST dtypes.weakint [] 3
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [15, 29]
31 Ops.STORE dtypes.void [30, 13]
32 Ops.BUFFER dtypes.f32 [6] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.SPECIAL dtypes.i32 [4] "lidx0"
34 Ops.AFTER dtypes.f32 [32, 33, 5, 9]
35 Ops.INDEX dtypes.f32 [34, 17]
36 Ops.STORE dtypes.void [35, 13]
37 Ops.INDEX dtypes.f32 [34, 21]
38 Ops.STORE dtypes.void [37, 13]
39 Ops.INDEX dtypes.f32 [34, 25]
40 Ops.STORE dtypes.void [39, 13]
41 Ops.INDEX dtypes.f32 [34, 29]
42 Ops.STORE dtypes.void [41, 13]
43 Ops.CONST dtypes.weakint [] 16
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 0)
46 Ops.AFTER dtypes.f32 [32, 36, 38, 40, 42, 45]
47 Ops.INDEX dtypes.f32 [46, 17]
48 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.SHL dtypes.i32 [45, 29]
50 Ops.ADD dtypes.i32 [49, 33]
51 Ops.INDEX dtypes.f32 [48, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 16384
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=2, dtype=dtypes.f32)
55 Ops.CONST dtypes.weakint [] 7
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.SHL dtypes.i32 [33, 56]
58 Ops.CONST dtypes.weakint [] 10
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.SHL dtypes.i32 [45, 59]
61 Ops.ADD dtypes.i32 [57, 60]
62 Ops.ADD dtypes.i32 [10, 61]
63 Ops.INDEX dtypes.f32 [54, 62]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.LOAD dtypes.f32 [47]
66 Ops.MULACC dtypes.f32 [52, 64, 65]
67 Ops.STORE dtypes.void [47, 66]
68 Ops.INDEX dtypes.f32 [46, 21]
69 Ops.ADD dtypes.i32 [62, 7]
70 Ops.INDEX dtypes.f32 [54, 69]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.LOAD dtypes.f32 [68]
73 Ops.MULACC dtypes.f32 [52, 71, 72]
74 Ops.STORE dtypes.void [68, 73]
75 Ops.INDEX dtypes.f32 [46, 25]
76 Ops.ADD dtypes.i32 [62, 4]
77 Ops.INDEX dtypes.f32 [54, 76]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.LOAD dtypes.f32 [75]
80 Ops.MULACC dtypes.f32 [52, 78, 79]
81 Ops.STORE dtypes.void [75, 80]
82 Ops.INDEX dtypes.f32 [46, 29]
83 Ops.CONST dtypes.weakint [] 12
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.ADD dtypes.i32 [62, 84]
86 Ops.INDEX dtypes.f32 [54, 85]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.LOAD dtypes.f32 [82]
89 Ops.MULACC dtypes.f32 [52, 87, 88]
90 Ops.STORE dtypes.void [82, 89]
91 Ops.AFTER dtypes.void [0, 67, 74, 81, 90]
92 Ops.END dtypes.void [91, 45]
93 Ops.AFTER dtypes.i32 [4, 92]
94 Ops.RANGE dtypes.i32 [93] (AxisType.WEAK, 102)
95 Ops.AFTER dtypes.f32 [14, 19, 23, 27, 31, 94]
96 Ops.INDEX dtypes.f32 [95, 17]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.BUFFER dtypes.f32 [1] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
99 Ops.SHL dtypes.i32 [33, 25]
100 Ops.CONST dtypes.weakint [] 5
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.SHL dtypes.i32 [9, 101]
103 Ops.ADD dtypes.i32 [99, 102]
104 Ops.SHRINK dtypes.f32 [98, 103, 7]
105 Ops.AFTER dtypes.f32 [32, 92]
106 Ops.INDEX dtypes.f32 [105, 17]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.INDEX dtypes.f32 [105, 21]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.INDEX dtypes.f32 [105, 25]
111 Ops.LOAD dtypes.f32 [110]
112 Ops.INDEX dtypes.f32 [105, 29]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.STACK dtypes.f32 [107, 109, 111, 113]
115 Ops.STORE dtypes.void [104, 114]
116 Ops.AFTER dtypes.void [0, 115]
117 Ops.BARRIER dtypes.void [116]
118 Ops.AFTER dtypes.f32 [98, 117]
119 Ops.SHL dtypes.i32 [94, 25]
120 Ops.ADD dtypes.i32 [102, 119]
121 Ops.SHRINK dtypes.f32 [118, 120, 7]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.INDEX dtypes.f32 [122, 17]
124 Ops.ADD dtypes.f32 [97, 123]
125 Ops.STORE dtypes.void [96, 124]
126 Ops.INDEX dtypes.f32 [95, 21]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.INDEX dtypes.f32 [122, 21]
129 Ops.ADD dtypes.f32 [127, 128]
130 Ops.STORE dtypes.void [126, 129]
131 Ops.INDEX dtypes.f32 [95, 25]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.INDEX dtypes.f32 [122, 25]
134 Ops.ADD dtypes.f32 [132, 133]
135 Ops.STORE dtypes.void [131, 134]
136 Ops.INDEX dtypes.f32 [95, 29]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.INDEX dtypes.f32 [122, 29]
139 Ops.ADD dtypes.f32 [137, 138]
140 Ops.STORE dtypes.void [136, 139]
141 Ops.AFTER dtypes.void [0, 125, 130, 135, 140]
142 Ops.END dtypes.void [141, 94]
143 Ops.AFTER dtypes.f32 [14, 142]
144 Ops.INDEX dtypes.f32 [143, 17]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.CMPLT dtypes.bool [13, 145]
147 Ops.WHERE dtypes.f32 [146, 145, 13]
148 Ops.CMPEQ dtypes.bool [33, 17]
149 Ops.STORE dtypes.void [11, 147, 148]
150 Ops.ADD dtypes.i32 [10, 7]
151 Ops.INDEX dtypes.f32 [2, 150]
152 Ops.INDEX dtypes.f32 [143, 21]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.CMPLT dtypes.bool [13, 153]
155 Ops.WHERE dtypes.f32 [154, 153, 13]
156 Ops.STORE dtypes.void [151, 155, 148]
157 Ops.ADD dtypes.i32 [10, 4]
158 Ops.INDEX dtypes.f32 [2, 157]
159 Ops.INDEX dtypes.f32 [143, 25]
160 Ops.LOAD dtypes.f32 [159]
161 Ops.CMPLT dtypes.bool [13, 160]
162 Ops.WHERE dtypes.f32 [161, 160, 13]
163 Ops.STORE dtypes.void [158, 162, 148]
164 Ops.ADD dtypes.i32 [10, 84]
165 Ops.INDEX dtypes.f32 [2, 164]
166 Ops.INDEX dtypes.f32 [143, 29]
167 Ops.LOAD dtypes.f32 [166]
168 Ops.CMPLT dtypes.bool [13, 167]
169 Ops.WHERE dtypes.f32 [168, 167, 13]
170 Ops.STORE dtypes.void [165, 169, 148]
171 Ops.AFTER dtypes.void [0, 149, 156, 163, 170]
172 Ops.SINK dtypes.void [171] KernelInfo(name="r_8_8_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
173 Ops.STORE dtypes.void [11, 147]
174 Ops.STORE dtypes.void [151, 155]
175 Ops.STORE dtypes.void [158, 162]
176 Ops.STORE dtypes.void [165, 169]
177 Ops.AFTER dtypes.void [0, 173, 174, 175, 176]
178 Ops.SINK dtypes.void [177] KernelInfo(name="r_8_8_4_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=43264, lds=122880, mem=66560), optimized=True)
179 Ops.IF dtypes.void [148, 11]
180 Ops.ENDIF dtypes.void [179]
181 Ops.IF dtypes.void [148, 151]
182 Ops.ENDIF dtypes.void [181]
183 Ops.IF dtypes.void [148, 158]
184 Ops.ENDIF dtypes.void [183]
185 Ops.IF dtypes.void [148, 165]
186 Ops.ENDIF dtypes.void [185]
187 Ops.LINEAR dtypes.void [1, 2, 48, 53, 54, 6, 14, 32, 98, 0, 3, 4, 5, 7, 8, 9, 10, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29, 33, 34, 35, 37, 39, 41, 43, 44, 55, 56, 57, 58, 59, 83, 84, 36, 38, 40, 42, 45, 49, 50, 51, 52, 60, 61, 62, 63, 64, 46, 47, 65, 69, 70, 71, 68, 72, 76, 77, 78, 75, 79, 85, 86, 87, 82, 88, 66, 73, 80, 89, 67, 74, 81, 90, 91, 92, 105, 106, 107, 108, 109, 110, 111, 112, 113, 15, 18, 22, 26, 30, 93, 99, 100, 101, 102, 103, 104, 114, 115, 116, 117, 118, 19, 23, 27, 31, 94, 95, 96, 97, 119, 120, 121, 122, 126, 127, 131, 132, 136, 137, 123, 124, 128, 129, 133, 134, 138, 139, 125, 130, 135, 140, 141, 142, 143, 144, 145, 152, 153, 159, 160, 166, 167, 11, 146, 147, 148, 150, 151, 154, 155, 157, 158, 161, 162, 164, 165, 168, 169, 179, 173, 180, 181, 174, 182, 183, 175, 184, 185, 176, 186, 177, 178]
188 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_8_8_4_4_16(float* data0_128, float* data1_128, float* data2_16384) {\n  float buf0[4];\n  float buf1[4];\n  __attribute__((shared, aligned(16)))float buf2[128];\n  int gidx0 = __ockl_get_group_id(0); /* 8 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = ((gidx0<<4)+lidx1);\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  *(buf1+0) = 0.0f;\n  *(buf1+1) = 0.0f;\n  *(buf1+2) = 0.0f;\n  *(buf1+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    float val0 = (*(data1_128+((Lidx0<<3)+lidx0)));\n    int alu5 = (alu0+((lidx0<<7)+(Lidx0<<10)));\n    float val1 = (*(data2_16384+alu5));\n    float val2 = (*(data2_16384+(alu5+4)));\n    float val3 = (*(data2_16384+(alu5+8)));\n    float val4 = (*(data2_16384+(alu5+12)));\n    *(buf1+0) = __builtin_fmaf(val0,val1,(*(buf1+0)));\n    *(buf1+1) = __builtin_fmaf(val0,val2,(*(buf1+1)));\n    *(buf1+2) = __builtin_fmaf(val0,val3,(*(buf1+2)));\n    *(buf1+3) = __builtin_fmaf(val0,val4,(*(buf1+3)));\n  }\n  int alu11 = (lidx1<<5);\n  *((float4*)((buf2+((lidx0<<2)+alu11)))) = make_float4((*(buf1+0)),(*(buf1+1)),(*(buf1+2)),(*(buf1+3)));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 8; Lidx102++) {\n    float4 val5 = (*((float4*)((buf2+(alu11+(Lidx102<<2))))));\n    *(buf0+0) = ((*(buf0+0))+val5.x);\n    *(buf0+1) = ((*(buf0+1))+val5.y);\n    *(buf0+2) = ((*(buf0+2))+val5.z);\n    *(buf0+3) = ((*(buf0+3))+val5.w);\n  }\n  float val6 = (*(buf0+0));\n  float val7 = (*(buf0+1));\n  float val8 = (*(buf0+2));\n  float val9 = (*(buf0+3));\n  float alu23 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val6)?val6:0.0f);\n  bool alu24 = (lidx0==0);\n  float alu25 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val7)?val7:0.0f);\n  float alu26 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val8)?val8:0.0f);\n  float alu27 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val9)?val9:0.0f);\n  if (alu24) {\n    *(data0_128+alu0) = alu23;\n  }\n  if (alu24) {\n    *(data0_128+(alu0+4)) = alu25;\n  }\n  if (alu24) {\n    *(data0_128+(alu0+8)) = alu26;\n  }\n  if (alu24) {\n    *(data0_128+(alu0+12)) = alu27;\n  }\n}"
189 Ops.PROGRAM dtypes.void [178, 187, 188] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 4, 1), params=(%2, %48, %54), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
190 Ops.SINK dtypes.void [172, 189]

