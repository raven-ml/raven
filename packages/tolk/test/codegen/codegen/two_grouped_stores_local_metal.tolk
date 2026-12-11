# tolk D89 golden=39537cf3c4dd7149201a2a9d84646546
0 Ops.CONST dtypes.weakint [] 1024
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.SPECIAL dtypes.i32 [6] "lidx1"
9 Ops.SHL dtypes.i32 [8, 3]
10 Ops.ADD dtypes.i32 [7, 9]
11 Ops.SPECIAL dtypes.i32 [6] "lidx0"
12 Ops.ADD dtypes.i32 [10, 11]
13 Ops.CONST dtypes.weakint [] 32
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SPECIAL dtypes.i32 [14] "gidx1"
16 Ops.CONST dtypes.weakint [] 5
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.SHL dtypes.i32 [15, 17]
19 Ops.ADD dtypes.i32 [12, 18]
20 Ops.INDEX dtypes.f32 [1, 19]
21 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 19]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.CONST dtypes.weakint [] 1
25 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
26 Ops.STACK dtypes.void []
27 Ops.AFTER dtypes.f32 [25, 15]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.CONST dtypes.weakfloat [] -inf
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.STORE dtypes.void [30, 32]
34 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
35 Ops.AFTER dtypes.f32 [34, 11, 15]
36 Ops.INDEX dtypes.f32 [35, 29]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.CONST dtypes.weakint [] 8
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
43 Ops.AFTER dtypes.f32 [42, 15]
44 Ops.INDEX dtypes.f32 [43, 29]
45 Ops.STORE dtypes.void [44, 32]
46 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
47 Ops.AFTER dtypes.f32 [46, 8, 11, 15]
48 Ops.INDEX dtypes.f32 [47, 29]
49 Ops.STORE dtypes.void [48, 32]
50 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
51 Ops.AFTER dtypes.f32 [50, 11, 15]
52 Ops.INDEX dtypes.f32 [51, 29]
53 Ops.STORE dtypes.void [52, 32]
54 Ops.RANGE dtypes.i32 [41] (AxisType.WEAK, 0)
55 Ops.AFTER dtypes.f32 [50, 53, 54]
56 Ops.INDEX dtypes.f32 [55, 29]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.SHL dtypes.i32 [54, 3]
59 Ops.ADD dtypes.i32 [58, 11]
60 Ops.ADD dtypes.i32 [59, 18]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.CMPLT dtypes.bool [57, 62]
64 Ops.WHERE dtypes.f32 [63, 62, 57]
65 Ops.STORE dtypes.void [56, 64]
66 Ops.END dtypes.void [65, 54]
67 Ops.AFTER dtypes.i32 [3, 66]
68 Ops.RANGE dtypes.i32 [67] (AxisType.WEAK, 1)
69 Ops.AFTER dtypes.f32 [46, 49, 68]
70 Ops.INDEX dtypes.f32 [69, 29]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.SHL dtypes.i32 [68, 6]
73 Ops.ADD dtypes.i32 [9, 72]
74 Ops.ADD dtypes.i32 [73, 11]
75 Ops.ADD dtypes.i32 [74, 18]
76 Ops.INDEX dtypes.f32 [21, 75]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.CMPLT dtypes.bool [71, 77]
79 Ops.WHERE dtypes.f32 [78, 77, 71]
80 Ops.STORE dtypes.void [70, 79]
81 Ops.END dtypes.void [80, 68]
82 Ops.AFTER dtypes.i32 [6, 81]
83 Ops.RANGE dtypes.i32 [82] (AxisType.WEAK, 106)
84 Ops.AFTER dtypes.i32 [6, 83]
85 Ops.RANGE dtypes.i32 [84] (AxisType.WEAK, 107)
86 Ops.AFTER dtypes.f32 [42, 45, 83, 85]
87 Ops.INDEX dtypes.f32 [86, 29]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.CONST dtypes.weakint [] 16
90 Ops.ALLOC dtypes.f32 [89] ParamArg(slot=6, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
91 Ops.ADD dtypes.i32 [9, 11]
92 Ops.INDEX dtypes.f32 [90, 91]
93 Ops.AFTER dtypes.f32 [46, 81]
94 Ops.INDEX dtypes.f32 [93, 29]
95 Ops.LOAD dtypes.f32 [94]
96 Ops.STORE dtypes.void [92, 95]
97 Ops.BARRIER dtypes.void [96]
98 Ops.AFTER dtypes.f32 [90, 97]
99 Ops.SHL dtypes.i32 [83, 3]
100 Ops.ADD dtypes.i32 [99, 85]
101 Ops.INDEX dtypes.f32 [98, 100]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.CMPLT dtypes.bool [88, 102]
104 Ops.WHERE dtypes.f32 [103, 102, 88]
105 Ops.STORE dtypes.void [87, 104]
106 Ops.END dtypes.void [105, 85]
107 Ops.END dtypes.void [106, 83]
108 Ops.AFTER dtypes.i32 [41, 107]
109 Ops.RANGE dtypes.i32 [108] (AxisType.WEAK, 2)
110 Ops.AFTER dtypes.f32 [34, 39, 109]
111 Ops.INDEX dtypes.f32 [110, 29]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.SHL dtypes.i32 [109, 3]
114 Ops.ADD dtypes.i32 [113, 11]
115 Ops.ADD dtypes.i32 [114, 18]
116 Ops.INDEX dtypes.f32 [21, 115]
117 Ops.LOAD dtypes.f32 [116]
118 Ops.AFTER dtypes.f32 [42, 107]
119 Ops.INDEX dtypes.f32 [118, 29]
120 Ops.LOAD dtypes.f32 [119]
121 Ops.SUB dtypes.f32 [117, 120]
122 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
123 Ops.CAST dtypes.f32 [122] dtypes.f32
124 Ops.MUL dtypes.f32 [121, 123]
125 Ops.EXP2 dtypes.f32 [124]
126 Ops.ADD dtypes.f32 [112, 125]
127 Ops.STORE dtypes.void [111, 126]
128 Ops.END dtypes.void [127, 109]
129 Ops.AFTER dtypes.i32 [6, 128]
130 Ops.RANGE dtypes.i32 [129] (AxisType.WEAK, 105)
131 Ops.AFTER dtypes.f32 [25, 33, 130]
132 Ops.INDEX dtypes.f32 [131, 29]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=8, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
135 Ops.INDEX dtypes.f32 [134, 11]
136 Ops.AFTER dtypes.f32 [50, 66]
137 Ops.INDEX dtypes.f32 [136, 29]
138 Ops.LOAD dtypes.f32 [137]
139 Ops.STORE dtypes.void [135, 138]
140 Ops.BARRIER dtypes.void [139]
141 Ops.AFTER dtypes.f32 [134, 140]
142 Ops.INDEX dtypes.f32 [141, 130]
143 Ops.LOAD dtypes.f32 [142]
144 Ops.CMPLT dtypes.bool [133, 143]
145 Ops.WHERE dtypes.f32 [144, 143, 133]
146 Ops.STORE dtypes.void [132, 145]
147 Ops.ALLOC dtypes.f32 [24] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
148 Ops.AFTER dtypes.f32 [147, 15]
149 Ops.INDEX dtypes.f32 [148, 29]
150 Ops.STORE dtypes.void [149, 38]
151 Ops.AFTER dtypes.f32 [147, 150, 130]
152 Ops.INDEX dtypes.f32 [151, 29]
153 Ops.LOAD dtypes.f32 [152]
154 Ops.ALLOC dtypes.f32 [5] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
155 Ops.INDEX dtypes.f32 [154, 11]
156 Ops.AFTER dtypes.f32 [34, 128]
157 Ops.INDEX dtypes.f32 [156, 29]
158 Ops.LOAD dtypes.f32 [157]
159 Ops.STORE dtypes.void [155, 158]
160 Ops.BARRIER dtypes.void [159]
161 Ops.AFTER dtypes.f32 [154, 160]
162 Ops.INDEX dtypes.f32 [161, 130]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.ADD dtypes.f32 [153, 163]
165 Ops.STORE dtypes.void [152, 164]
166 Ops.AFTER dtypes.void [26, 146, 165]
167 Ops.END dtypes.void [166, 130]
168 Ops.AFTER dtypes.f32 [25, 167]
169 Ops.INDEX dtypes.f32 [168, 29]
170 Ops.LOAD dtypes.f32 [169]
171 Ops.SUB dtypes.f32 [23, 170]
172 Ops.MUL dtypes.f32 [171, 123]
173 Ops.EXP2 dtypes.f32 [172]
174 Ops.AFTER dtypes.f32 [147, 167]
175 Ops.INDEX dtypes.f32 [174, 29]
176 Ops.LOAD dtypes.f32 [175]
177 Ops.RECIP dtypes.f32 [176]
178 Ops.MUL dtypes.f32 [173, 177]
179 Ops.STORE dtypes.void [20, 178]
180 Ops.SINK dtypes.void [179] KernelInfo(name="r_32_2_4_4_8_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL))), optimized=True)
181 Ops.PARAM dtypes.u8 [89] ParamArg(slot=0, dtype=dtypes.u8, name="args")
182 Ops.BITCAST dtypes.u64 [181] dtypes.u64
183 Ops.INDEX dtypes.u64 [182, 29]
184 Ops.LOAD dtypes.u64 [183]
185 Ops.REFPARAM dtypes.f32 [0, 184] ParamArg(slot=0, dtype=dtypes.f32)
186 Ops.INDEX dtypes.f32 [185, 19]
187 Ops.CAST dtypes.i32 [24] dtypes.i32
188 Ops.INDEX dtypes.u64 [182, 187]
189 Ops.LOAD dtypes.u64 [188]
190 Ops.REFPARAM dtypes.f32 [0, 189] ParamArg(slot=1, dtype=dtypes.f32)
191 Ops.INDEX dtypes.f32 [190, 19]
192 Ops.LOAD dtypes.f32 [191]
193 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
194 Ops.AFTER dtypes.f32 [193, 15]
195 Ops.INDEX dtypes.f32 [194, 29]
196 Ops.STORE dtypes.void [195, 32]
197 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
198 Ops.AFTER dtypes.f32 [197, 11, 15]
199 Ops.INDEX dtypes.f32 [198, 29]
200 Ops.STORE dtypes.void [199, 38]
201 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
202 Ops.AFTER dtypes.f32 [201, 15]
203 Ops.INDEX dtypes.f32 [202, 29]
204 Ops.STORE dtypes.void [203, 32]
205 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
206 Ops.AFTER dtypes.f32 [205, 8, 11, 15]
207 Ops.INDEX dtypes.f32 [206, 29]
208 Ops.STORE dtypes.void [207, 32]
209 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
210 Ops.AFTER dtypes.f32 [209, 11, 15]
211 Ops.INDEX dtypes.f32 [210, 29]
212 Ops.STORE dtypes.void [211, 32]
213 Ops.AFTER dtypes.f32 [209, 212, 54]
214 Ops.INDEX dtypes.f32 [213, 29]
215 Ops.LOAD dtypes.f32 [214]
216 Ops.INDEX dtypes.f32 [190, 60]
217 Ops.LOAD dtypes.f32 [216]
218 Ops.CMPLT dtypes.bool [215, 217]
219 Ops.WHERE dtypes.f32 [218, 217, 215]
220 Ops.STORE dtypes.void [214, 219]
221 Ops.END dtypes.void [220, 54]
222 Ops.AFTER dtypes.i32 [3, 221]
223 Ops.RANGE dtypes.i32 [222] (AxisType.WEAK, 1)
224 Ops.AFTER dtypes.f32 [205, 208, 223]
225 Ops.INDEX dtypes.f32 [224, 29]
226 Ops.LOAD dtypes.f32 [225]
227 Ops.SHL dtypes.i32 [223, 6]
228 Ops.ADD dtypes.i32 [9, 227]
229 Ops.ADD dtypes.i32 [228, 11]
230 Ops.ADD dtypes.i32 [229, 18]
231 Ops.INDEX dtypes.f32 [190, 230]
232 Ops.LOAD dtypes.f32 [231]
233 Ops.CMPLT dtypes.bool [226, 232]
234 Ops.WHERE dtypes.f32 [233, 232, 226]
235 Ops.STORE dtypes.void [225, 234]
236 Ops.END dtypes.void [235, 223]
237 Ops.AFTER dtypes.i32 [6, 236]
238 Ops.RANGE dtypes.i32 [237] (AxisType.WEAK, 106)
239 Ops.AFTER dtypes.i32 [6, 238]
240 Ops.RANGE dtypes.i32 [239] (AxisType.WEAK, 107)
241 Ops.AFTER dtypes.f32 [201, 204, 238, 240]
242 Ops.INDEX dtypes.f32 [241, 29]
243 Ops.LOAD dtypes.f32 [242]
244 Ops.BUFFER dtypes.f32 [89] ParamArg(slot=6, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
245 Ops.INDEX dtypes.f32 [244, 91]
246 Ops.AFTER dtypes.f32 [205, 236]
247 Ops.INDEX dtypes.f32 [246, 29]
248 Ops.LOAD dtypes.f32 [247]
249 Ops.STORE dtypes.void [245, 248]
250 Ops.BARRIER dtypes.void [249]
251 Ops.AFTER dtypes.f32 [244, 250]
252 Ops.SHL dtypes.i32 [238, 3]
253 Ops.ADD dtypes.i32 [252, 240]
254 Ops.INDEX dtypes.f32 [251, 253]
255 Ops.LOAD dtypes.f32 [254]
256 Ops.CMPLT dtypes.bool [243, 255]
257 Ops.WHERE dtypes.f32 [256, 255, 243]
258 Ops.STORE dtypes.void [242, 257]
259 Ops.END dtypes.void [258, 240]
260 Ops.END dtypes.void [259, 238]
261 Ops.AFTER dtypes.i32 [41, 260]
262 Ops.RANGE dtypes.i32 [261] (AxisType.WEAK, 2)
263 Ops.AFTER dtypes.f32 [197, 200, 262]
264 Ops.INDEX dtypes.f32 [263, 29]
265 Ops.LOAD dtypes.f32 [264]
266 Ops.SHL dtypes.i32 [262, 3]
267 Ops.ADD dtypes.i32 [266, 11]
268 Ops.ADD dtypes.i32 [267, 18]
269 Ops.INDEX dtypes.f32 [190, 268]
270 Ops.LOAD dtypes.f32 [269]
271 Ops.AFTER dtypes.f32 [201, 260]
272 Ops.INDEX dtypes.f32 [271, 29]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.SUB dtypes.f32 [270, 273]
275 Ops.MUL dtypes.f32 [274, 123]
276 Ops.EXP2 dtypes.f32 [275]
277 Ops.ADD dtypes.f32 [265, 276]
278 Ops.STORE dtypes.void [264, 277]
279 Ops.END dtypes.void [278, 262]
280 Ops.AFTER dtypes.i32 [6, 279]
281 Ops.RANGE dtypes.i32 [280] (AxisType.WEAK, 105)
282 Ops.AFTER dtypes.f32 [193, 196, 281]
283 Ops.INDEX dtypes.f32 [282, 29]
284 Ops.LOAD dtypes.f32 [283]
285 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=8, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
286 Ops.INDEX dtypes.f32 [285, 11]
287 Ops.AFTER dtypes.f32 [209, 221]
288 Ops.INDEX dtypes.f32 [287, 29]
289 Ops.LOAD dtypes.f32 [288]
290 Ops.STORE dtypes.void [286, 289]
291 Ops.BARRIER dtypes.void [290]
292 Ops.AFTER dtypes.f32 [285, 291]
293 Ops.INDEX dtypes.f32 [292, 281]
294 Ops.LOAD dtypes.f32 [293]
295 Ops.CMPLT dtypes.bool [284, 294]
296 Ops.WHERE dtypes.f32 [295, 294, 284]
297 Ops.STORE dtypes.void [283, 296]
298 Ops.BUFFER dtypes.f32 [24] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
299 Ops.AFTER dtypes.f32 [298, 15]
300 Ops.INDEX dtypes.f32 [299, 29]
301 Ops.STORE dtypes.void [300, 38]
302 Ops.AFTER dtypes.f32 [298, 301, 281]
303 Ops.INDEX dtypes.f32 [302, 29]
304 Ops.LOAD dtypes.f32 [303]
305 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
306 Ops.INDEX dtypes.f32 [305, 11]
307 Ops.AFTER dtypes.f32 [197, 279]
308 Ops.INDEX dtypes.f32 [307, 29]
309 Ops.LOAD dtypes.f32 [308]
310 Ops.STORE dtypes.void [306, 309]
311 Ops.BARRIER dtypes.void [310]
312 Ops.AFTER dtypes.f32 [305, 311]
313 Ops.INDEX dtypes.f32 [312, 281]
314 Ops.LOAD dtypes.f32 [313]
315 Ops.ADD dtypes.f32 [304, 314]
316 Ops.STORE dtypes.void [303, 315]
317 Ops.AFTER dtypes.void [26, 297, 316]
318 Ops.END dtypes.void [317, 281]
319 Ops.AFTER dtypes.f32 [193, 318]
320 Ops.INDEX dtypes.f32 [319, 29]
321 Ops.LOAD dtypes.f32 [320]
322 Ops.SUB dtypes.f32 [192, 321]
323 Ops.MUL dtypes.f32 [322, 123]
324 Ops.EXP2 dtypes.f32 [323]
325 Ops.AFTER dtypes.f32 [298, 318]
326 Ops.INDEX dtypes.f32 [325, 29]
327 Ops.LOAD dtypes.f32 [326]
328 Ops.RECIP dtypes.f32 [327]
329 Ops.MUL dtypes.f32 [324, 328]
330 Ops.STORE dtypes.void [186, 329]
331 Ops.SINK dtypes.void [330] KernelInfo(name="r_32_2_4_4_8_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=2, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=48128, lds=88064, mem=8192), optimized=True)
332 Ops.LINEAR dtypes.void [89, 181, 24, 205, 201, 197, 298, 209, 193, 244, 5, 305, 285, 187, 182, 188, 189, 13, 14, 15, 6, 11, 0, 190, 210, 28, 29, 211, 31, 32, 2, 3, 16, 17, 40, 41, 18, 212, 54, 58, 59, 60, 216, 217, 213, 214, 215, 218, 219, 220, 221, 8, 222, 206, 207, 9, 208, 223, 227, 228, 229, 230, 231, 232, 224, 225, 226, 233, 234, 235, 236, 246, 247, 248, 237, 202, 91, 245, 249, 250, 251, 203, 204, 238, 239, 252, 240, 241, 242, 243, 253, 254, 255, 256, 257, 258, 259, 260, 271, 272, 273, 261, 198, 199, 37, 38, 122, 123, 200, 262, 266, 267, 268, 269, 270, 263, 264, 265, 274, 275, 276, 277, 278, 279, 307, 308, 309, 287, 288, 289, 280, 299, 194, 306, 310, 311, 312, 286, 290, 291, 292, 26, 300, 195, 301, 196, 281, 302, 303, 304, 282, 283, 284, 313, 314, 293, 294, 315, 295, 296, 316, 297, 317, 318, 183, 184, 4, 7, 10, 12, 19, 191, 192, 325, 326, 327, 319, 320, 321, 185, 186, 322, 323, 324, 328, 329, 330, 331]
333 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_2_4_4_8_2_8(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  float buf3[1];\n  float buf4[1];\n  float buf5[1];\n  threadgroup __attribute__((aligned(16))) float buf6[16];\n  threadgroup __attribute__((aligned(16))) float buf7[4];\n  threadgroup __attribute__((aligned(16))) float buf8[4];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx1 = gid.y; /* 32 */\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (gidx1<<5);\n  *(buf4+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    float val1 = (*(((device float*)(val0))+((Lidx0<<2)+lidx0+alu0)));\n    float val2 = (*(buf4+0));\n    float alu2 = ((val2<val1)?val1:val2);\n    *(buf4+0) = alu2;\n  }\n  int lidx1 = lid.y; /* 4 */\n  int alu5 = (lidx1<<2);\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx1 = 0; Lidx1 < 2; Lidx1++) {\n    float val3 = (*(((device float*)(val0))+(alu5+(Lidx1<<4)+lidx0+alu0)));\n    float val4 = (*(buf0+0));\n    float alu7 = ((val4<val3)?val3:val4);\n    *(buf0+0) = alu7;\n  }\n  *(buf6+(alu5+lidx0)) = (*(buf0+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx106 = 0; Lidx106 < 4; Lidx106++) {\n    for (int Lidx107 = 0; Lidx107 < 4; Lidx107++) {\n      float val5 = (*(buf1+0));\n      float val6 = (*(buf6+((Lidx106<<2)+Lidx107)));\n      float alu13 = ((val5<val6)?val6:val5);\n      *(buf1+0) = alu13;\n    }\n  }\n  *(buf2+0) = 0.0f;\n  for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n    float val7 = (*(((device float*)(val0))+((Lidx2<<2)+lidx0+alu0)));\n    *(buf2+0) = ((*(buf2+0))+exp2(((val7-(*(buf1+0)))*1.4426950216293335f)));\n  }\n  *(buf7+lidx0) = (*(buf2+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf8+lidx0) = (*(buf4+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf3+0) = 0.0f;\n  *(buf5+0) = ((float)(-INFINITY));\n  for (int Lidx105 = 0; Lidx105 < 4; Lidx105++) {\n    float val8 = (*(buf5+0));\n    float val9 = (*(buf7+Lidx105));\n    float val10 = (*(buf8+Lidx105));\n    float alu26 = ((val8<val10)?val10:val8);\n    *(buf3+0) = ((*(buf3+0))+val9);\n    *(buf5+0) = alu26;\n  }\n  unsigned long val11 = (*(((device unsigned long*)(args_16))+0));\n  int gidx0 = gid.x; /* 2 */\n  int alu30 = ((gidx0<<4)+alu5+lidx0+alu0);\n  float val12 = (*(((device float*)(val0))+alu30));\n  *(((device float*)(val11))+alu30) = (exp2(((val12-(*(buf5+0)))*1.4426950216293335f))*(1/(*(buf3+0))));\n}"
334 Ops.PROGRAM dtypes.void [331, 332, 333] ProgramInfo(global_size=(2, 32, 1), local_size=(4, 4, 1), params=(%1, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
335 Ops.SINK dtypes.void [180, 334]

