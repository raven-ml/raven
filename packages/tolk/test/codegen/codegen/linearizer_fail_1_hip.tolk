# tolk D25 D89 D563 golden=2f1fe3003566d852b55292b0956e52a3
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 32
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
14 Ops.CONST dtypes.weakint [] 4
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SPECIAL dtypes.i32 [15] "lidx1"
17 Ops.CMPEQ dtypes.bool [16, 12]
18 Ops.AND dtypes.bool [13, 17]
19 Ops.CAST dtypes.i32 [9] dtypes.i32
20 Ops.WHERE dtypes.i32 [18, 19, 12]
21 Ops.CONST dtypes.weakint [] 128
22 Ops.BUFFER dtypes.f32 [21] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
23 Ops.CONST dtypes.weakint [] 5
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [16, 24]
26 Ops.ADD dtypes.i32 [25, 4]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.CONST dtypes.weakint [] 163840
29 Ops.PARAM dtypes.f32 [28] ParamArg(slot=1, dtype=dtypes.f32)
30 Ops.CONST dtypes.weakint [] 2560
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.MUL dtypes.i32 [7, 31]
33 Ops.ADD dtypes.i32 [26, 32]
34 Ops.CONST dtypes.weakint [] 2432
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.ADD dtypes.i32 [33, 35]
37 Ops.INDEX dtypes.f32 [29, 36]
38 Ops.LOAD dtypes.f32 [37]
39 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
40 Ops.INDEX dtypes.f32 [39, 7]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.SUB dtypes.f32 [38, 41]
43 Ops.CONST dtypes.weakint [] 2304
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [33, 44]
46 Ops.INDEX dtypes.f32 [29, 45]
47 Ops.LOAD dtypes.f32 [46]
48 Ops.SUB dtypes.f32 [47, 41]
49 Ops.CONST dtypes.weakint [] 2176
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.ADD dtypes.i32 [33, 50]
52 Ops.INDEX dtypes.f32 [29, 51]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.SUB dtypes.f32 [53, 41]
55 Ops.CONST dtypes.weakint [] 2048
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.ADD dtypes.i32 [33, 56]
58 Ops.INDEX dtypes.f32 [29, 57]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.SUB dtypes.f32 [59, 41]
61 Ops.CONST dtypes.weakint [] 1920
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.ADD dtypes.i32 [33, 62]
64 Ops.INDEX dtypes.f32 [29, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.SUB dtypes.f32 [65, 41]
67 Ops.CONST dtypes.weakint [] 1792
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.ADD dtypes.i32 [33, 68]
70 Ops.INDEX dtypes.f32 [29, 69]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.SUB dtypes.f32 [71, 41]
73 Ops.CONST dtypes.weakint [] 1664
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.ADD dtypes.i32 [33, 74]
76 Ops.INDEX dtypes.f32 [29, 75]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.SUB dtypes.f32 [77, 41]
79 Ops.CONST dtypes.weakint [] 1536
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.ADD dtypes.i32 [33, 80]
82 Ops.INDEX dtypes.f32 [29, 81]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.SUB dtypes.f32 [83, 41]
85 Ops.CONST dtypes.weakint [] 1408
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.ADD dtypes.i32 [33, 86]
88 Ops.INDEX dtypes.f32 [29, 87]
89 Ops.LOAD dtypes.f32 [88]
90 Ops.SUB dtypes.f32 [89, 41]
91 Ops.CONST dtypes.weakint [] 1280
92 Ops.CAST dtypes.i32 [91] dtypes.i32
93 Ops.ADD dtypes.i32 [33, 92]
94 Ops.INDEX dtypes.f32 [29, 93]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.SUB dtypes.f32 [95, 41]
97 Ops.CONST dtypes.weakint [] 1152
98 Ops.CAST dtypes.i32 [97] dtypes.i32
99 Ops.ADD dtypes.i32 [33, 98]
100 Ops.INDEX dtypes.f32 [29, 99]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.SUB dtypes.f32 [101, 41]
103 Ops.CONST dtypes.weakint [] 1024
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.ADD dtypes.i32 [33, 104]
106 Ops.INDEX dtypes.f32 [29, 105]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.SUB dtypes.f32 [107, 41]
109 Ops.CONST dtypes.weakint [] 896
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [33, 110]
112 Ops.INDEX dtypes.f32 [29, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.SUB dtypes.f32 [113, 41]
115 Ops.CONST dtypes.weakint [] 768
116 Ops.CAST dtypes.i32 [115] dtypes.i32
117 Ops.ADD dtypes.i32 [33, 116]
118 Ops.INDEX dtypes.f32 [29, 117]
119 Ops.LOAD dtypes.f32 [118]
120 Ops.SUB dtypes.f32 [119, 41]
121 Ops.CONST dtypes.weakint [] 640
122 Ops.CAST dtypes.i32 [121] dtypes.i32
123 Ops.ADD dtypes.i32 [33, 122]
124 Ops.INDEX dtypes.f32 [29, 123]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.SUB dtypes.f32 [125, 41]
127 Ops.CONST dtypes.weakint [] 512
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.ADD dtypes.i32 [33, 128]
130 Ops.INDEX dtypes.f32 [29, 129]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.SUB dtypes.f32 [131, 41]
133 Ops.CONST dtypes.weakint [] 384
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.ADD dtypes.i32 [33, 134]
136 Ops.INDEX dtypes.f32 [29, 135]
137 Ops.LOAD dtypes.f32 [136]
138 Ops.SUB dtypes.f32 [137, 41]
139 Ops.CONST dtypes.weakint [] 256
140 Ops.CAST dtypes.i32 [139] dtypes.i32
141 Ops.ADD dtypes.i32 [33, 140]
142 Ops.INDEX dtypes.f32 [29, 141]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.SUB dtypes.f32 [143, 41]
145 Ops.CAST dtypes.i32 [21] dtypes.i32
146 Ops.ADD dtypes.i32 [33, 145]
147 Ops.INDEX dtypes.f32 [29, 146]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.SUB dtypes.f32 [148, 41]
150 Ops.INDEX dtypes.f32 [29, 33]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.SUB dtypes.f32 [151, 41]
153 Ops.MUL dtypes.f32 [152, 152]
154 Ops.MULACC dtypes.f32 [149, 149, 153]
155 Ops.MULACC dtypes.f32 [144, 144, 154]
156 Ops.MULACC dtypes.f32 [138, 138, 155]
157 Ops.MULACC dtypes.f32 [132, 132, 156]
158 Ops.MULACC dtypes.f32 [126, 126, 157]
159 Ops.MULACC dtypes.f32 [120, 120, 158]
160 Ops.MULACC dtypes.f32 [114, 114, 159]
161 Ops.MULACC dtypes.f32 [108, 108, 160]
162 Ops.MULACC dtypes.f32 [102, 102, 161]
163 Ops.MULACC dtypes.f32 [96, 96, 162]
164 Ops.MULACC dtypes.f32 [90, 90, 163]
165 Ops.MULACC dtypes.f32 [84, 84, 164]
166 Ops.MULACC dtypes.f32 [78, 78, 165]
167 Ops.MULACC dtypes.f32 [72, 72, 166]
168 Ops.MULACC dtypes.f32 [66, 66, 167]
169 Ops.MULACC dtypes.f32 [60, 60, 168]
170 Ops.MULACC dtypes.f32 [54, 54, 169]
171 Ops.MULACC dtypes.f32 [48, 48, 170]
172 Ops.MULACC dtypes.f32 [42, 42, 171]
173 Ops.STORE dtypes.void [27, 172]
174 Ops.BARRIER dtypes.void [173]
175 Ops.AFTER dtypes.i32 [20, 7, 4, 16, 174]
176 Ops.RANGE dtypes.i32 [175] (AxisType.LOOP, 104)
177 Ops.AFTER dtypes.f32 [10, 7, 176]
178 Ops.INDEX dtypes.f32 [177, 12]
179 Ops.CONST dtypes.weakfloat [] 0.0
180 Ops.CAST dtypes.f32 [179] dtypes.f32
181 Ops.STORE dtypes.void [178, 180]
182 Ops.AFTER dtypes.i32 [15, 176]
183 Ops.AFTER dtypes.i32 [3, 176]
184 Ops.AFTER dtypes.i32 [183, 176]
185 Ops.RANGE dtypes.i32 [184] (AxisType.WEAK, 102)
186 Ops.AFTER dtypes.i32 [182, 185]
187 Ops.RANGE dtypes.i32 [186] (AxisType.WEAK, 103)
188 Ops.AFTER dtypes.f32 [10, 181, 187, 185]
189 Ops.INDEX dtypes.f32 [188, 12]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.AFTER dtypes.f32 [22, 174]
192 Ops.SHL dtypes.i32 [187, 24]
193 Ops.ADD dtypes.i32 [192, 185]
194 Ops.INDEX dtypes.f32 [191, 193]
195 Ops.LOAD dtypes.f32 [194]
196 Ops.ADD dtypes.f32 [190, 195]
197 Ops.STORE dtypes.void [189, 196]
198 Ops.END dtypes.void [197, 187]
199 Ops.END dtypes.void [198, 185]
200 Ops.AFTER dtypes.f32 [10, 199]
201 Ops.INDEX dtypes.f32 [200, 12]
202 Ops.LOAD dtypes.f32 [201]
203 Ops.CONST dtypes.weakfloat [] 0.0003906250058207661
204 Ops.CAST dtypes.f32 [203] dtypes.f32
205 Ops.MUL dtypes.f32 [202, 204]
206 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
207 Ops.CAST dtypes.f32 [206] dtypes.f32
208 Ops.ADD dtypes.f32 [205, 207]
209 Ops.SQRT dtypes.f32 [208]
210 Ops.RECIP dtypes.f32 [209]
211 Ops.STORE dtypes.void [8, 210]
212 Ops.END dtypes.void [211, 176]
213 Ops.SINK dtypes.void [212] KernelInfo(name="r_64_32_4_20", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(20, AxisType.UPCAST))), optimized=True)
214 Ops.IF dtypes.void [18]
215 Ops.ENDIF dtypes.void [214]
216 Ops.SINK dtypes.void [215] KernelInfo(name="r_64_32_4_20", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(20, AxisType.UPCAST))), estimates=Estimates(ops=1589248, lds=4947968, mem=655872), optimized=True)
217 Ops.AFTER dtypes.i32 [12, 214]
218 Ops.AFTER dtypes.f32 [10, 7, 217]
219 Ops.INDEX dtypes.f32 [218, 12]
220 Ops.AFTER dtypes.i32 [15, 217]
221 Ops.AFTER dtypes.i32 [3, 217]
222 Ops.AFTER dtypes.i32 [221, 217]
223 Ops.STORE dtypes.void [219, 180]
224 Ops.RANGE dtypes.i32 [222] (AxisType.WEAK, 102)
225 Ops.AFTER dtypes.i32 [220, 224]
226 Ops.RANGE dtypes.i32 [225] (AxisType.WEAK, 103)
227 Ops.AFTER dtypes.f32 [10, 223, 226, 224]
228 Ops.INDEX dtypes.f32 [227, 12]
229 Ops.LOAD dtypes.f32 [228]
230 Ops.SHL dtypes.i32 [226, 24]
231 Ops.ADD dtypes.i32 [230, 224]
232 Ops.INDEX dtypes.f32 [191, 231]
233 Ops.LOAD dtypes.f32 [232]
234 Ops.ADD dtypes.f32 [229, 233]
235 Ops.STORE dtypes.void [228, 234]
236 Ops.END dtypes.void [235, 226]
237 Ops.END dtypes.void [236, 224]
238 Ops.AFTER dtypes.f32 [10, 237]
239 Ops.INDEX dtypes.f32 [238, 12]
240 Ops.LOAD dtypes.f32 [239]
241 Ops.MUL dtypes.f32 [240, 204]
242 Ops.ADD dtypes.f32 [241, 207]
243 Ops.SQRT dtypes.f32 [242]
244 Ops.RECIP dtypes.f32 [243]
245 Ops.STORE dtypes.void [8, 244]
246 Ops.LINEAR dtypes.void [0, 1, 28, 29, 39, 9, 10, 21, 22, 2, 3, 4, 6, 7, 14, 15, 16, 23, 24, 25, 26, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 43, 44, 45, 46, 47, 49, 50, 51, 52, 53, 55, 56, 57, 58, 59, 61, 62, 63, 64, 65, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 79, 80, 81, 82, 83, 85, 86, 87, 88, 89, 91, 92, 93, 94, 95, 97, 98, 99, 100, 101, 103, 104, 105, 106, 107, 109, 110, 111, 112, 113, 115, 116, 117, 118, 119, 121, 122, 123, 124, 125, 127, 128, 129, 130, 131, 133, 134, 135, 136, 137, 139, 140, 141, 142, 143, 145, 146, 147, 148, 150, 151, 5, 8, 11, 12, 13, 17, 18, 27, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 102, 108, 114, 120, 126, 132, 138, 144, 149, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 179, 180, 191, 203, 204, 206, 207, 11, 12, 214, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 215, 216]
247 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, const)) float __ocml_sqrt_f32(float);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) r_64_32_4_20(float* data0_64, float* data1_163840, float* data2_64) {\n  float buf0[1];\n  __attribute__((shared, aligned(16)))float buf1[128];\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int gidx0 = __ockl_get_group_id(0); /* 64 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = ((lidx1<<5)+lidx0);\n  int alu1 = (alu0+(gidx0*2560));\n  float val0 = (*(data1_163840+(alu1+2432)));\n  float val1 = (*(data2_64+gidx0));\n  float val2 = (*(data1_163840+(alu1+2304)));\n  float val3 = (*(data1_163840+(alu1+2176)));\n  float val4 = (*(data1_163840+(alu1+2048)));\n  float val5 = (*(data1_163840+(alu1+1920)));\n  float val6 = (*(data1_163840+(alu1+1792)));\n  float val7 = (*(data1_163840+(alu1+1664)));\n  float val8 = (*(data1_163840+(alu1+1536)));\n  float val9 = (*(data1_163840+(alu1+1408)));\n  float val10 = (*(data1_163840+(alu1+1280)));\n  float val11 = (*(data1_163840+(alu1+1152)));\n  float val12 = (*(data1_163840+(alu1+1024)));\n  float val13 = (*(data1_163840+(alu1+896)));\n  float val14 = (*(data1_163840+(alu1+768)));\n  float val15 = (*(data1_163840+(alu1+640)));\n  float val16 = (*(data1_163840+(alu1+512)));\n  float val17 = (*(data1_163840+(alu1+384)));\n  float val18 = (*(data1_163840+(alu1+256)));\n  float val19 = (*(data1_163840+(alu1+128)));\n  float val20 = (*(data1_163840+alu1));\n  float alu2 = (val0-val1);\n  float alu3 = (val2-val1);\n  float alu4 = (val3-val1);\n  float alu5 = (val4-val1);\n  float alu6 = (val5-val1);\n  float alu7 = (val6-val1);\n  float alu8 = (val7-val1);\n  float alu9 = (val8-val1);\n  float alu10 = (val9-val1);\n  float alu11 = (val10-val1);\n  float alu12 = (val11-val1);\n  float alu13 = (val12-val1);\n  float alu14 = (val13-val1);\n  float alu15 = (val14-val1);\n  float alu16 = (val15-val1);\n  float alu17 = (val16-val1);\n  float alu18 = (val17-val1);\n  float alu19 = (val18-val1);\n  float alu20 = (val19-val1);\n  float alu21 = (val20-val1);\n  *(buf1+alu0) = __builtin_fmaf(alu2,alu2,__builtin_fmaf(alu3,alu3,__builtin_fmaf(alu4,alu4,__builtin_fmaf(alu5,alu5,__builtin_fmaf(alu6,alu6,__builtin_fmaf(alu7,alu7,__builtin_fmaf(alu8,alu8,__builtin_fmaf(alu9,alu9,__builtin_fmaf(alu10,alu10,__builtin_fmaf(alu11,alu11,__builtin_fmaf(alu12,alu12,__builtin_fmaf(alu13,alu13,__builtin_fmaf(alu14,alu14,__builtin_fmaf(alu15,alu15,__builtin_fmaf(alu16,alu16,__builtin_fmaf(alu17,alu17,__builtin_fmaf(alu18,alu18,__builtin_fmaf(alu19,alu19,__builtin_fmaf(alu20,alu20,(alu21*alu21))))))))))))))))))));\n  __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  if (((lidx0==0)&(lidx1==0))) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 32; Lidx102++) {\n      for (int Lidx103 = 0; Lidx103 < 4; Lidx103++) {\n        float val21 = (*(buf1+((Lidx103<<5)+Lidx102)));\n        *(buf0+0) = ((*(buf0+0))+val21);\n      }\n    }\n    *(data0_64+gidx0) = (1/__ocml_sqrt_f32((((*(buf0+0))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}"
248 Ops.PROGRAM dtypes.void [216, 246, 247] ProgramInfo(global_size=(64, 1, 1), local_size=(32, 4, 1), params=(%1, %29, %39), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
249 Ops.SINK dtypes.void [213, 248]

