# tolk D25 D89 D563 D728 golden=1ad2df4651216c2e2f76bd87c57c5c1c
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
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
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
22 Ops.BUFFER dtypes.f32 [21] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
23 Ops.CONST dtypes.weakint [] 5
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [16, 24]
26 Ops.ADD dtypes.i32 [25, 4]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
29 Ops.AFTER dtypes.f32 [28, 16, 4, 7]
30 Ops.INDEX dtypes.f32 [29, 12]
31 Ops.CONST dtypes.weakfloat [] 0.0
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.STORE dtypes.void [30, 32]
34 Ops.CONST dtypes.weakint [] 2
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.RANGE dtypes.i32 [35] (AxisType.WEAK, 0, 0, 0)
37 Ops.AFTER dtypes.f32 [28, 33, 36]
38 Ops.INDEX dtypes.f32 [37, 12]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CONST dtypes.weakint [] 163840
41 Ops.PARAM dtypes.f32 [40] ParamArg(slot=1, dtype=dtypes.f32)
42 Ops.CONST dtypes.weakint [] 1280
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.MUL dtypes.i32 [36, 43]
45 Ops.ADD dtypes.i32 [25, 44]
46 Ops.ADD dtypes.i32 [45, 4]
47 Ops.CONST dtypes.weakint [] 2560
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.MUL dtypes.i32 [7, 48]
50 Ops.ADD dtypes.i32 [46, 49]
51 Ops.CONST dtypes.weakint [] 1152
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [50, 52]
54 Ops.INDEX dtypes.f32 [41, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.INDEX dtypes.f32 [56, 7]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.SUB dtypes.f32 [55, 58]
60 Ops.CONST dtypes.weakint [] 1024
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.ADD dtypes.i32 [50, 61]
63 Ops.INDEX dtypes.f32 [41, 62]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.SUB dtypes.f32 [64, 58]
66 Ops.CONST dtypes.weakint [] 896
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.ADD dtypes.i32 [50, 67]
69 Ops.INDEX dtypes.f32 [41, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.SUB dtypes.f32 [70, 58]
72 Ops.CONST dtypes.weakint [] 768
73 Ops.CAST dtypes.i32 [72] dtypes.i32
74 Ops.ADD dtypes.i32 [50, 73]
75 Ops.INDEX dtypes.f32 [41, 74]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.SUB dtypes.f32 [76, 58]
78 Ops.CONST dtypes.weakint [] 640
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.ADD dtypes.i32 [50, 79]
81 Ops.INDEX dtypes.f32 [41, 80]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.SUB dtypes.f32 [82, 58]
84 Ops.CONST dtypes.weakint [] 512
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.ADD dtypes.i32 [50, 85]
87 Ops.INDEX dtypes.f32 [41, 86]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.SUB dtypes.f32 [88, 58]
90 Ops.CONST dtypes.weakint [] 384
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [50, 91]
93 Ops.INDEX dtypes.f32 [41, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.SUB dtypes.f32 [94, 58]
96 Ops.CONST dtypes.weakint [] 256
97 Ops.CAST dtypes.i32 [96] dtypes.i32
98 Ops.ADD dtypes.i32 [50, 97]
99 Ops.INDEX dtypes.f32 [41, 98]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.SUB dtypes.f32 [100, 58]
102 Ops.CAST dtypes.i32 [21] dtypes.i32
103 Ops.ADD dtypes.i32 [50, 102]
104 Ops.INDEX dtypes.f32 [41, 103]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.SUB dtypes.f32 [105, 58]
107 Ops.INDEX dtypes.f32 [41, 50]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.SUB dtypes.f32 [108, 58]
110 Ops.MUL dtypes.f32 [109, 109]
111 Ops.MULACC dtypes.f32 [106, 106, 110]
112 Ops.MULACC dtypes.f32 [101, 101, 111]
113 Ops.MULACC dtypes.f32 [95, 95, 112]
114 Ops.MULACC dtypes.f32 [89, 89, 113]
115 Ops.MULACC dtypes.f32 [83, 83, 114]
116 Ops.MULACC dtypes.f32 [77, 77, 115]
117 Ops.MULACC dtypes.f32 [71, 71, 116]
118 Ops.MULACC dtypes.f32 [65, 65, 117]
119 Ops.MULACC dtypes.f32 [59, 59, 118]
120 Ops.ADD dtypes.f32 [39, 119]
121 Ops.STORE dtypes.void [38, 120]
122 Ops.END dtypes.void [121, 36]
123 Ops.AFTER dtypes.f32 [28, 122]
124 Ops.INDEX dtypes.f32 [123, 12]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.STORE dtypes.void [27, 125]
127 Ops.BARRIER dtypes.void [126]
128 Ops.AFTER dtypes.i32 [20, 7, 4, 16, 127]
129 Ops.AFTER dtypes.i32 [128, 122]
130 Ops.RANGE dtypes.i32 [129] (AxisType.LOOP, 104)
131 Ops.AFTER dtypes.f32 [10, 7, 130]
132 Ops.INDEX dtypes.f32 [131, 12]
133 Ops.STORE dtypes.void [132, 32]
134 Ops.AFTER dtypes.i32 [15, 130]
135 Ops.AFTER dtypes.i32 [3, 130]
136 Ops.AFTER dtypes.i32 [135, 130]
137 Ops.RANGE dtypes.i32 [136] (AxisType.WEAK, 102)
138 Ops.AFTER dtypes.i32 [134, 137]
139 Ops.RANGE dtypes.i32 [138] (AxisType.WEAK, 103)
140 Ops.AFTER dtypes.f32 [10, 133, 139, 137]
141 Ops.INDEX dtypes.f32 [140, 12]
142 Ops.LOAD dtypes.f32 [141]
143 Ops.AFTER dtypes.f32 [22, 127]
144 Ops.SHL dtypes.i32 [139, 24]
145 Ops.ADD dtypes.i32 [144, 137]
146 Ops.INDEX dtypes.f32 [143, 145]
147 Ops.LOAD dtypes.f32 [146]
148 Ops.ADD dtypes.f32 [142, 147]
149 Ops.STORE dtypes.void [141, 148]
150 Ops.END dtypes.void [149, 139]
151 Ops.END dtypes.void [150, 137]
152 Ops.AFTER dtypes.f32 [10, 151]
153 Ops.INDEX dtypes.f32 [152, 12]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.CONST dtypes.weakfloat [] 0.0003906250058207661
156 Ops.CAST dtypes.f32 [155] dtypes.f32
157 Ops.MUL dtypes.f32 [154, 156]
158 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
159 Ops.CAST dtypes.f32 [158] dtypes.f32
160 Ops.ADD dtypes.f32 [157, 159]
161 Ops.SQRT dtypes.f32 [160]
162 Ops.RECIP dtypes.f32 [161]
163 Ops.STORE dtypes.void [8, 162]
164 Ops.END dtypes.void [163, 130]
165 Ops.SINK dtypes.void [164] KernelInfo(name="r_64_32_4_2_10", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(10, AxisType.UPCAST))), optimized=True)
166 Ops.CONST dtypes.weakint [] 24
167 Ops.PARAM dtypes.u8 [166] ParamArg(slot=0, dtype=dtypes.u8, name="args")
168 Ops.BITCAST dtypes.u64 [167] dtypes.u64
169 Ops.INDEX dtypes.u64 [168, 12]
170 Ops.LOAD dtypes.u64 [169]
171 Ops.REFPARAM dtypes.f32 [0, 170] ParamArg(slot=0, dtype=dtypes.f32)
172 Ops.AFTER dtypes.f32 [171, 4]
173 Ops.INDEX dtypes.f32 [172, 7]
174 Ops.INDEX dtypes.u64 [168, 19]
175 Ops.LOAD dtypes.u64 [174]
176 Ops.REFPARAM dtypes.f32 [40, 175] ParamArg(slot=1, dtype=dtypes.f32)
177 Ops.INDEX dtypes.f32 [176, 53]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.INDEX dtypes.u64 [168, 35]
180 Ops.LOAD dtypes.u64 [179]
181 Ops.REFPARAM dtypes.f32 [0, 180] ParamArg(slot=2, dtype=dtypes.f32)
182 Ops.INDEX dtypes.f32 [181, 7]
183 Ops.LOAD dtypes.f32 [182]
184 Ops.SUB dtypes.f32 [178, 183]
185 Ops.INDEX dtypes.f32 [176, 62]
186 Ops.LOAD dtypes.f32 [185]
187 Ops.SUB dtypes.f32 [186, 183]
188 Ops.INDEX dtypes.f32 [176, 68]
189 Ops.LOAD dtypes.f32 [188]
190 Ops.SUB dtypes.f32 [189, 183]
191 Ops.INDEX dtypes.f32 [176, 74]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.SUB dtypes.f32 [192, 183]
194 Ops.INDEX dtypes.f32 [176, 80]
195 Ops.LOAD dtypes.f32 [194]
196 Ops.SUB dtypes.f32 [195, 183]
197 Ops.INDEX dtypes.f32 [176, 86]
198 Ops.LOAD dtypes.f32 [197]
199 Ops.SUB dtypes.f32 [198, 183]
200 Ops.INDEX dtypes.f32 [176, 92]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.SUB dtypes.f32 [201, 183]
203 Ops.INDEX dtypes.f32 [176, 98]
204 Ops.LOAD dtypes.f32 [203]
205 Ops.SUB dtypes.f32 [204, 183]
206 Ops.INDEX dtypes.f32 [176, 103]
207 Ops.LOAD dtypes.f32 [206]
208 Ops.SUB dtypes.f32 [207, 183]
209 Ops.INDEX dtypes.f32 [176, 50]
210 Ops.LOAD dtypes.f32 [209]
211 Ops.SUB dtypes.f32 [210, 183]
212 Ops.MUL dtypes.f32 [211, 211]
213 Ops.MULACC dtypes.f32 [208, 208, 212]
214 Ops.MULACC dtypes.f32 [205, 205, 213]
215 Ops.MULACC dtypes.f32 [202, 202, 214]
216 Ops.MULACC dtypes.f32 [199, 199, 215]
217 Ops.MULACC dtypes.f32 [196, 196, 216]
218 Ops.MULACC dtypes.f32 [193, 193, 217]
219 Ops.MULACC dtypes.f32 [190, 190, 218]
220 Ops.MULACC dtypes.f32 [187, 187, 219]
221 Ops.MULACC dtypes.f32 [184, 184, 220]
222 Ops.ADD dtypes.f32 [39, 221]
223 Ops.STORE dtypes.void [38, 222]
224 Ops.END dtypes.void [223, 36]
225 Ops.AFTER dtypes.f32 [28, 224]
226 Ops.INDEX dtypes.f32 [225, 12]
227 Ops.LOAD dtypes.f32 [226]
228 Ops.STORE dtypes.void [27, 227]
229 Ops.BARRIER dtypes.void [228]
230 Ops.AFTER dtypes.i32 [20, 7, 4, 16, 229]
231 Ops.AFTER dtypes.i32 [230, 224]
232 Ops.RANGE dtypes.i32 [231] (AxisType.LOOP, 104)
233 Ops.AFTER dtypes.f32 [10, 7, 232]
234 Ops.INDEX dtypes.f32 [233, 12]
235 Ops.STORE dtypes.void [234, 32]
236 Ops.AFTER dtypes.i32 [15, 232]
237 Ops.AFTER dtypes.i32 [3, 232]
238 Ops.AFTER dtypes.i32 [237, 232]
239 Ops.RANGE dtypes.i32 [238] (AxisType.WEAK, 102)
240 Ops.AFTER dtypes.i32 [236, 239]
241 Ops.RANGE dtypes.i32 [240] (AxisType.WEAK, 103)
242 Ops.AFTER dtypes.f32 [10, 235, 241, 239]
243 Ops.INDEX dtypes.f32 [242, 12]
244 Ops.LOAD dtypes.f32 [243]
245 Ops.AFTER dtypes.f32 [22, 229]
246 Ops.SHL dtypes.i32 [241, 24]
247 Ops.ADD dtypes.i32 [246, 239]
248 Ops.INDEX dtypes.f32 [245, 247]
249 Ops.LOAD dtypes.f32 [248]
250 Ops.ADD dtypes.f32 [244, 249]
251 Ops.STORE dtypes.void [243, 250]
252 Ops.END dtypes.void [251, 241]
253 Ops.END dtypes.void [252, 239]
254 Ops.AFTER dtypes.f32 [10, 253]
255 Ops.INDEX dtypes.f32 [254, 12]
256 Ops.LOAD dtypes.f32 [255]
257 Ops.MUL dtypes.f32 [256, 156]
258 Ops.ADD dtypes.f32 [257, 159]
259 Ops.SQRT dtypes.f32 [258]
260 Ops.RECIP dtypes.f32 [259]
261 Ops.STORE dtypes.void [173, 260]
262 Ops.END dtypes.void [261, 232]
263 Ops.SINK dtypes.void [262] KernelInfo(name="r_64_32_4_2_10", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(10, AxisType.UPCAST))), estimates=Estimates(ops=1605632, lds=4915456, mem=655872), optimized=True)
264 Ops.LINEAR dtypes.void [166, 167, 9, 10, 28, 21, 22, 168, 19, 174, 175, 34, 35, 179, 180, 0, 6, 7, 181, 182, 183, 11, 12, 2, 3, 4, 14, 15, 16, 23, 24, 25, 29, 30, 31, 32, 40, 176, 42, 43, 47, 48, 49, 51, 52, 60, 61, 66, 67, 72, 73, 78, 79, 84, 85, 90, 91, 96, 97, 102, 33, 36, 37, 38, 39, 44, 45, 46, 50, 53, 177, 178, 62, 185, 186, 68, 188, 189, 74, 191, 192, 80, 194, 195, 86, 197, 198, 92, 200, 201, 98, 203, 204, 103, 206, 207, 209, 210, 184, 187, 190, 193, 196, 199, 202, 205, 208, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 169, 170, 225, 226, 227, 171, 172, 173, 13, 17, 18, 20, 26, 27, 228, 229, 230, 231, 245, 155, 156, 158, 159, 232, 233, 234, 236, 237, 238, 235, 239, 240, 241, 242, 243, 244, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263]
265 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_32_4_2_10(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[128];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 64 */\n  float val2 = (*(((device float*)(val1))+gidx0));\n  int lidx0 = lid.x; /* 32 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = (lidx1<<5);\n  *(buf1+0) = 0.0f;\n  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 2; Lidx0_0_0++) {\n    int alu2 = (alu0+(Lidx0_0_0*1280)+lidx0+(gidx0*2560));\n    float val3 = (*(((device float*)(val0))+(alu2+1152)));\n    float val4 = (*(((device float*)(val0))+(alu2+1024)));\n    float val5 = (*(((device float*)(val0))+(alu2+896)));\n    float val6 = (*(((device float*)(val0))+(alu2+768)));\n    float val7 = (*(((device float*)(val0))+(alu2+640)));\n    float val8 = (*(((device float*)(val0))+(alu2+512)));\n    float val9 = (*(((device float*)(val0))+(alu2+384)));\n    float val10 = (*(((device float*)(val0))+(alu2+256)));\n    float val11 = (*(((device float*)(val0))+(alu2+128)));\n    float val12 = (*(((device float*)(val0))+alu2));\n    float alu3 = (val3-val2);\n    float alu4 = (val4-val2);\n    float alu5 = (val5-val2);\n    float alu6 = (val6-val2);\n    float alu7 = (val7-val2);\n    float alu8 = (val8-val2);\n    float alu9 = (val9-val2);\n    float alu10 = (val10-val2);\n    float alu11 = (val11-val2);\n    float alu12 = (val12-val2);\n    *(buf1+0) = ((*(buf1+0))+fma(alu3,alu3,fma(alu4,alu4,fma(alu5,alu5,fma(alu6,alu6,fma(alu7,alu7,fma(alu8,alu8,fma(alu9,alu9,fma(alu10,alu10,fma(alu11,alu11,(alu12*alu12)))))))))));\n  }\n  unsigned long val13 = (*(((device unsigned long*)(args_24))+0));\n  int alu15 = (((lidx0==0)&(lidx1==0))?1:0);\n  *(buf2+(alu0+lidx0)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx104 = 0; Lidx104 < alu15; Lidx104++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 32; Lidx102++) {\n      for (int Lidx103 = 0; Lidx103 < 4; Lidx103++) {\n        float val14 = (*(buf2+((Lidx103<<5)+Lidx102)));\n        *(buf0+0) = ((*(buf0+0))+val14);\n      }\n    }\n    *(((device float*)(val13))+gidx0) = (1/sqrt((((*(buf0+0))*0.0003906250058207661f)+9.999999747378752e-06f)));\n  }\n}"
266 Ops.PROGRAM dtypes.void [263, 264, 265] ProgramInfo(global_size=(64, 1, 1), local_size=(32, 4, 1), params=(%1, %41, %56), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
267 Ops.SINK dtypes.void [165, 266]

