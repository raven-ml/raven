# tolk D89 D480 D735 golden=9b7e198960e7709d0e06218dd79623ac
0 Ops.CONST dtypes.weakint [] 768
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [3] "lidx0"
9 Ops.ADD dtypes.i32 [7, 8]
10 Ops.CONST dtypes.weakint [] 3
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SPECIAL dtypes.i32 [11] "gidx1"
13 Ops.CONST dtypes.weakint [] 8
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHL dtypes.i32 [12, 14]
16 Ops.ADD dtypes.i32 [9, 15]
17 Ops.INDEX dtypes.f32 [1, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
20 Ops.AFTER dtypes.f32 [19, 12, 4, 8]
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [20, 22]
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.CAST dtypes.f32 [24] dtypes.f32
26 Ops.STORE dtypes.void [23, 25]
27 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
28 Ops.SPECIAL dtypes.i32 [3] "lidx1"
29 Ops.AFTER dtypes.f32 [27, 28, 12, 4, 8]
30 Ops.INDEX dtypes.f32 [29, 22]
31 Ops.STORE dtypes.void [30, 25]
32 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
33 Ops.AFTER dtypes.f32 [27, 31, 32]
34 Ops.INDEX dtypes.f32 [33, 22]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
37 Ops.AFTER dtypes.f32 [36, 28, 32, 12, 4, 8]
38 Ops.INDEX dtypes.f32 [37, 22]
39 Ops.STORE dtypes.void [38, 25]
40 Ops.AFTER dtypes.i32 [6, 32]
41 Ops.RANGE dtypes.i32 [40] (AxisType.WEAK, 0, 256)
42 Ops.AFTER dtypes.i32 [14, 41]
43 Ops.RANGE dtypes.i32 [42] (AxisType.WEAK, 1)
44 Ops.AFTER dtypes.f32 [36, 39, 43, 41]
45 Ops.INDEX dtypes.f32 [44, 22]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CONST dtypes.weakint [] 196608
48 Ops.PARAM dtypes.f32 [47] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.CONST dtypes.weakint [] 192
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.MUL dtypes.i32 [32, 50]
52 Ops.CONST dtypes.weakint [] 48
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.MUL dtypes.i32 [41, 53]
55 Ops.ADD dtypes.i32 [51, 54]
56 Ops.MUL dtypes.i32 [28, 11]
57 Ops.ADD dtypes.i32 [55, 56]
58 Ops.ADD dtypes.i32 [57, 12]
59 Ops.CONST dtypes.weakint [] 24576
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.MUL dtypes.i32 [43, 60]
62 Ops.ADD dtypes.i32 [58, 61]
63 Ops.INDEX dtypes.f32 [48, 62]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.CONST dtypes.weakint [] 16777216
66 Ops.PARAM dtypes.f32 [65] ParamArg(slot=2, dtype=dtypes.f32)
67 Ops.CONST dtypes.weakint [] 11
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.SHL dtypes.i32 [43, 68]
70 Ops.ADD dtypes.i32 [9, 69]
71 Ops.CONST dtypes.weakint [] 20
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.SHL dtypes.i32 [32, 72]
74 Ops.CONST dtypes.weakint [] 18
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.SHL dtypes.i32 [41, 75]
77 Ops.ADD dtypes.i32 [73, 76]
78 Ops.CONST dtypes.weakint [] 14
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.SHL dtypes.i32 [28, 79]
81 Ops.ADD dtypes.i32 [77, 80]
82 Ops.ADD dtypes.i32 [70, 81]
83 Ops.INDEX dtypes.f32 [66, 82]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.ADD dtypes.f32 [64, 84]
86 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.MUL dtypes.f32 [85, 87]
89 Ops.EXP2 dtypes.f32 [88]
90 Ops.CONST dtypes.weakint [] 3072
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.ADD dtypes.i32 [62, 91]
93 Ops.INDEX dtypes.f32 [48, 92]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.CONST dtypes.weakint [] 256
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [82, 96]
98 Ops.INDEX dtypes.f32 [66, 97]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [94, 99]
101 Ops.MUL dtypes.f32 [100, 87]
102 Ops.EXP2 dtypes.f32 [101]
103 Ops.ADD dtypes.f32 [89, 102]
104 Ops.CONST dtypes.weakint [] 6144
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.ADD dtypes.i32 [62, 105]
107 Ops.INDEX dtypes.f32 [48, 106]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.CONST dtypes.weakint [] 512
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [82, 110]
112 Ops.INDEX dtypes.f32 [66, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.ADD dtypes.f32 [108, 113]
115 Ops.MUL dtypes.f32 [114, 87]
116 Ops.EXP2 dtypes.f32 [115]
117 Ops.ADD dtypes.f32 [103, 116]
118 Ops.CONST dtypes.weakint [] 9216
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.ADD dtypes.i32 [62, 119]
121 Ops.INDEX dtypes.f32 [48, 120]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.CAST dtypes.i32 [0] dtypes.i32
124 Ops.ADD dtypes.i32 [82, 123]
125 Ops.INDEX dtypes.f32 [66, 124]
126 Ops.LOAD dtypes.f32 [125]
127 Ops.ADD dtypes.f32 [122, 126]
128 Ops.MUL dtypes.f32 [127, 87]
129 Ops.EXP2 dtypes.f32 [128]
130 Ops.ADD dtypes.f32 [117, 129]
131 Ops.CONST dtypes.weakint [] 12288
132 Ops.CAST dtypes.i32 [131] dtypes.i32
133 Ops.ADD dtypes.i32 [62, 132]
134 Ops.INDEX dtypes.f32 [48, 133]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.CONST dtypes.weakint [] 1024
137 Ops.CAST dtypes.i32 [136] dtypes.i32
138 Ops.ADD dtypes.i32 [82, 137]
139 Ops.INDEX dtypes.f32 [66, 138]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.ADD dtypes.f32 [135, 140]
142 Ops.MUL dtypes.f32 [141, 87]
143 Ops.EXP2 dtypes.f32 [142]
144 Ops.ADD dtypes.f32 [130, 143]
145 Ops.CONST dtypes.weakint [] 15360
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.ADD dtypes.i32 [62, 146]
148 Ops.INDEX dtypes.f32 [48, 147]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.CONST dtypes.weakint [] 1280
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [82, 151]
153 Ops.INDEX dtypes.f32 [66, 152]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.ADD dtypes.f32 [149, 154]
156 Ops.MUL dtypes.f32 [155, 87]
157 Ops.EXP2 dtypes.f32 [156]
158 Ops.ADD dtypes.f32 [144, 157]
159 Ops.CONST dtypes.weakint [] 18432
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.ADD dtypes.i32 [62, 160]
162 Ops.INDEX dtypes.f32 [48, 161]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.CONST dtypes.weakint [] 1536
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [82, 165]
167 Ops.INDEX dtypes.f32 [66, 166]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.ADD dtypes.f32 [163, 168]
170 Ops.MUL dtypes.f32 [169, 87]
171 Ops.EXP2 dtypes.f32 [170]
172 Ops.ADD dtypes.f32 [158, 171]
173 Ops.CONST dtypes.weakint [] 21504
174 Ops.CAST dtypes.i32 [173] dtypes.i32
175 Ops.ADD dtypes.i32 [62, 174]
176 Ops.INDEX dtypes.f32 [48, 175]
177 Ops.LOAD dtypes.f32 [176]
178 Ops.CONST dtypes.weakint [] 1792
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.ADD dtypes.i32 [82, 179]
181 Ops.INDEX dtypes.f32 [66, 180]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.ADD dtypes.f32 [177, 182]
184 Ops.MUL dtypes.f32 [183, 87]
185 Ops.EXP2 dtypes.f32 [184]
186 Ops.ADD dtypes.f32 [172, 185]
187 Ops.ADD dtypes.f32 [46, 186]
188 Ops.STORE dtypes.void [45, 187]
189 Ops.END dtypes.void [188, 43]
190 Ops.END dtypes.void [189, 41]
191 Ops.AFTER dtypes.f32 [36, 190]
192 Ops.INDEX dtypes.f32 [191, 22]
193 Ops.LOAD dtypes.f32 [192]
194 Ops.ADD dtypes.f32 [35, 193]
195 Ops.STORE dtypes.void [34, 194]
196 Ops.END dtypes.void [195, 32]
197 Ops.AFTER dtypes.i32 [3, 196]
198 Ops.RANGE dtypes.i32 [197] (AxisType.WEAK, 105)
199 Ops.AFTER dtypes.f32 [19, 26, 198]
200 Ops.INDEX dtypes.f32 [199, 22]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.BUFFER dtypes.f32 [95] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
203 Ops.SHL dtypes.i32 [8, 6]
204 Ops.ADD dtypes.i32 [203, 28]
205 Ops.INDEX dtypes.f32 [202, 204]
206 Ops.AFTER dtypes.f32 [27, 196]
207 Ops.INDEX dtypes.f32 [206, 22]
208 Ops.LOAD dtypes.f32 [207]
209 Ops.STORE dtypes.void [205, 208]
210 Ops.BARRIER dtypes.void [209]
211 Ops.AFTER dtypes.f32 [202, 210]
212 Ops.ADD dtypes.i32 [203, 198]
213 Ops.INDEX dtypes.f32 [211, 212]
214 Ops.LOAD dtypes.f32 [213]
215 Ops.ADD dtypes.f32 [201, 214]
216 Ops.STORE dtypes.void [200, 215]
217 Ops.END dtypes.void [216, 198]
218 Ops.AFTER dtypes.f32 [19, 217]
219 Ops.INDEX dtypes.f32 [218, 22]
220 Ops.LOAD dtypes.f32 [219]
221 Ops.CMPEQ dtypes.bool [28, 22]
222 Ops.STORE dtypes.void [17, 220, 221]
223 Ops.SINK dtypes.void [222] KernelInfo(name="r_3_16_16_16_64_8_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(8, AxisType.UPCAST))), optimized=True)
224 Ops.CONST dtypes.weakint [] 24
225 Ops.PARAM dtypes.u8 [224] ParamArg(slot=0, dtype=dtypes.u8, name="args")
226 Ops.BITCAST dtypes.u64 [225] dtypes.u64
227 Ops.INDEX dtypes.u64 [226, 22]
228 Ops.LOAD dtypes.u64 [227]
229 Ops.REFPARAM dtypes.f32 [0, 228] ParamArg(slot=0, dtype=dtypes.f32)
230 Ops.INDEX dtypes.f32 [229, 16]
231 Ops.CAST dtypes.i32 [18] dtypes.i32
232 Ops.INDEX dtypes.u64 [226, 231]
233 Ops.LOAD dtypes.u64 [232]
234 Ops.REFPARAM dtypes.f32 [47, 233] ParamArg(slot=1, dtype=dtypes.f32)
235 Ops.INDEX dtypes.f32 [234, 62]
236 Ops.LOAD dtypes.f32 [235]
237 Ops.CONST dtypes.weakint [] 2
238 Ops.CAST dtypes.i32 [237] dtypes.i32
239 Ops.INDEX dtypes.u64 [226, 238]
240 Ops.LOAD dtypes.u64 [239]
241 Ops.REFPARAM dtypes.f32 [65, 240] ParamArg(slot=2, dtype=dtypes.f32)
242 Ops.INDEX dtypes.f32 [241, 82]
243 Ops.LOAD dtypes.f32 [242]
244 Ops.ADD dtypes.f32 [236, 243]
245 Ops.MUL dtypes.f32 [244, 87]
246 Ops.EXP2 dtypes.f32 [245]
247 Ops.INDEX dtypes.f32 [234, 92]
248 Ops.LOAD dtypes.f32 [247]
249 Ops.INDEX dtypes.f32 [241, 97]
250 Ops.LOAD dtypes.f32 [249]
251 Ops.ADD dtypes.f32 [248, 250]
252 Ops.MUL dtypes.f32 [251, 87]
253 Ops.EXP2 dtypes.f32 [252]
254 Ops.ADD dtypes.f32 [246, 253]
255 Ops.INDEX dtypes.f32 [234, 106]
256 Ops.LOAD dtypes.f32 [255]
257 Ops.INDEX dtypes.f32 [241, 111]
258 Ops.LOAD dtypes.f32 [257]
259 Ops.ADD dtypes.f32 [256, 258]
260 Ops.MUL dtypes.f32 [259, 87]
261 Ops.EXP2 dtypes.f32 [260]
262 Ops.ADD dtypes.f32 [254, 261]
263 Ops.INDEX dtypes.f32 [234, 120]
264 Ops.LOAD dtypes.f32 [263]
265 Ops.INDEX dtypes.f32 [241, 124]
266 Ops.LOAD dtypes.f32 [265]
267 Ops.ADD dtypes.f32 [264, 266]
268 Ops.MUL dtypes.f32 [267, 87]
269 Ops.EXP2 dtypes.f32 [268]
270 Ops.ADD dtypes.f32 [262, 269]
271 Ops.INDEX dtypes.f32 [234, 133]
272 Ops.LOAD dtypes.f32 [271]
273 Ops.INDEX dtypes.f32 [241, 138]
274 Ops.LOAD dtypes.f32 [273]
275 Ops.ADD dtypes.f32 [272, 274]
276 Ops.MUL dtypes.f32 [275, 87]
277 Ops.EXP2 dtypes.f32 [276]
278 Ops.ADD dtypes.f32 [270, 277]
279 Ops.INDEX dtypes.f32 [234, 147]
280 Ops.LOAD dtypes.f32 [279]
281 Ops.INDEX dtypes.f32 [241, 152]
282 Ops.LOAD dtypes.f32 [281]
283 Ops.ADD dtypes.f32 [280, 282]
284 Ops.MUL dtypes.f32 [283, 87]
285 Ops.EXP2 dtypes.f32 [284]
286 Ops.ADD dtypes.f32 [278, 285]
287 Ops.INDEX dtypes.f32 [234, 161]
288 Ops.LOAD dtypes.f32 [287]
289 Ops.INDEX dtypes.f32 [241, 166]
290 Ops.LOAD dtypes.f32 [289]
291 Ops.ADD dtypes.f32 [288, 290]
292 Ops.MUL dtypes.f32 [291, 87]
293 Ops.EXP2 dtypes.f32 [292]
294 Ops.ADD dtypes.f32 [286, 293]
295 Ops.INDEX dtypes.f32 [234, 175]
296 Ops.LOAD dtypes.f32 [295]
297 Ops.INDEX dtypes.f32 [241, 180]
298 Ops.LOAD dtypes.f32 [297]
299 Ops.ADD dtypes.f32 [296, 298]
300 Ops.MUL dtypes.f32 [299, 87]
301 Ops.EXP2 dtypes.f32 [300]
302 Ops.ADD dtypes.f32 [294, 301]
303 Ops.ADD dtypes.f32 [46, 302]
304 Ops.STORE dtypes.void [45, 303]
305 Ops.END dtypes.void [304, 43]
306 Ops.END dtypes.void [305, 41]
307 Ops.AFTER dtypes.f32 [36, 306]
308 Ops.INDEX dtypes.f32 [307, 22]
309 Ops.LOAD dtypes.f32 [308]
310 Ops.ADD dtypes.f32 [35, 309]
311 Ops.STORE dtypes.void [34, 310]
312 Ops.END dtypes.void [311, 32]
313 Ops.AFTER dtypes.i32 [3, 312]
314 Ops.RANGE dtypes.i32 [313] (AxisType.WEAK, 105)
315 Ops.AFTER dtypes.f32 [19, 26, 314]
316 Ops.INDEX dtypes.f32 [315, 22]
317 Ops.LOAD dtypes.f32 [316]
318 Ops.AFTER dtypes.f32 [27, 312]
319 Ops.INDEX dtypes.f32 [318, 22]
320 Ops.LOAD dtypes.f32 [319]
321 Ops.STORE dtypes.void [205, 320]
322 Ops.BARRIER dtypes.void [321]
323 Ops.AFTER dtypes.f32 [202, 322]
324 Ops.ADD dtypes.i32 [203, 314]
325 Ops.INDEX dtypes.f32 [323, 324]
326 Ops.LOAD dtypes.f32 [325]
327 Ops.ADD dtypes.f32 [317, 326]
328 Ops.STORE dtypes.void [316, 327]
329 Ops.END dtypes.void [328, 314]
330 Ops.AFTER dtypes.f32 [19, 329]
331 Ops.INDEX dtypes.f32 [330, 22]
332 Ops.LOAD dtypes.f32 [331]
333 Ops.STORE dtypes.void [230, 332]
334 Ops.SINK dtypes.void [333] KernelInfo(name="r_3_16_16_16_64_8_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(8, AxisType.UPCAST))), estimates=Estimates(ops=201732096, lds=403537920, mem=67898368), optimized=True)
335 Ops.IF dtypes.void [221, 230]
336 Ops.ENDIF dtypes.void [335]
337 Ops.LINEAR dtypes.void [224, 225, 18, 19, 27, 36, 95, 202, 226, 231, 232, 233, 237, 238, 239, 240, 0, 21, 22, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24, 25, 28, 29, 30, 47, 234, 49, 50, 52, 53, 56, 59, 60, 65, 241, 67, 68, 71, 72, 74, 75, 78, 79, 80, 86, 87, 90, 91, 96, 104, 105, 109, 110, 118, 119, 123, 131, 132, 136, 137, 145, 146, 150, 151, 159, 160, 164, 165, 173, 174, 178, 179, 31, 32, 37, 38, 40, 51, 73, 39, 41, 42, 54, 55, 57, 58, 76, 77, 81, 43, 44, 45, 46, 61, 62, 235, 236, 69, 70, 82, 242, 243, 92, 247, 248, 97, 249, 250, 106, 255, 256, 111, 257, 258, 120, 263, 264, 124, 265, 266, 133, 271, 272, 138, 273, 274, 147, 279, 280, 152, 281, 282, 161, 287, 288, 166, 289, 290, 175, 295, 296, 180, 297, 298, 244, 245, 246, 251, 252, 253, 254, 259, 260, 261, 262, 267, 268, 269, 270, 275, 276, 277, 278, 283, 284, 285, 286, 291, 292, 293, 294, 299, 300, 301, 302, 303, 304, 305, 306, 33, 34, 35, 307, 308, 309, 310, 311, 312, 318, 319, 320, 20, 23, 313, 203, 204, 205, 321, 322, 323, 26, 314, 315, 316, 317, 324, 325, 326, 327, 328, 329, 227, 228, 330, 331, 332, 229, 15, 16, 230, 221, 335, 333, 336, 334]
338 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_3_16_16_16_64_8_8(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  threadgroup __attribute__((aligned(16))) float buf3[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 16 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int gidx1 = gid.y; /* 3 */\n  int lidx1 = lid.y; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx0_256 = 0; Lidx0_256 < 4; Lidx0_256++) {\n      for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {\n        int alu3 = ((Lidx0*192)+(Lidx0_256*48)+(lidx1*3)+gidx1+(Lidx1*24576));\n        float val2 = (*(((device float*)(val0))+alu3));\n        int alu4 = (alu0+(Lidx1<<11)+((Lidx0<<20)+(Lidx0_256<<18)+(lidx1<<14)));\n        float val3 = (*(((device float*)(val1))+alu4));\n        float val4 = (*(((device float*)(val0))+(alu3+3072)));\n        float val5 = (*(((device float*)(val1))+(alu4+256)));\n        float val6 = (*(((device float*)(val0))+(alu3+6144)));\n        float val7 = (*(((device float*)(val1))+(alu4+512)));\n        float val8 = (*(((device float*)(val0))+(alu3+9216)));\n        float val9 = (*(((device float*)(val1))+(alu4+768)));\n        float val10 = (*(((device float*)(val0))+(alu3+12288)));\n        float val11 = (*(((device float*)(val1))+(alu4+1024)));\n        float val12 = (*(((device float*)(val0))+(alu3+15360)));\n        float val13 = (*(((device float*)(val1))+(alu4+1280)));\n        float val14 = (*(((device float*)(val0))+(alu3+18432)));\n        float val15 = (*(((device float*)(val1))+(alu4+1536)));\n        float val16 = (*(((device float*)(val0))+(alu3+21504)));\n        float val17 = (*(((device float*)(val1))+(alu4+1792)));\n        *(buf2+0) = ((*(buf2+0))+(exp2(((val2+val3)*1.4426950216293335f))+exp2(((val4+val5)*1.4426950216293335f))+exp2(((val6+val7)*1.4426950216293335f))+exp2(((val8+val9)*1.4426950216293335f))+exp2(((val10+val11)*1.4426950216293335f))+exp2(((val12+val13)*1.4426950216293335f))+exp2(((val14+val15)*1.4426950216293335f))+exp2(((val16+val17)*1.4426950216293335f))));\n      }\n    }\n    *(buf1+0) = ((*(buf1+0))+(*(buf2+0)));\n  }\n  int alu10 = (lidx0<<4);\n  *(buf3+(alu10+lidx1)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx105 = 0; Lidx105 < 16; Lidx105++) {\n    float val18 = (*(buf3+(alu10+Lidx105)));\n    *(buf0+0) = ((*(buf0+0))+val18);\n  }\n  unsigned long val19 = (*(((device unsigned long*)(args_24))+0));\n  if ((lidx1==0)) {\n    *(((device float*)(val19))+(alu0+(gidx1<<8))) = (*(buf0+0));\n  }\n}"
339 Ops.PROGRAM dtypes.void [334, 337, 338] ProgramInfo(global_size=(16, 3, 1), local_size=(16, 16, 1), params=(%1, %48, %66), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
340 Ops.SINK dtypes.void [223, 339]

