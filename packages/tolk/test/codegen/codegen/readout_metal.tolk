# tolk D89 D480 D563 D735 golden=9b7e198960e7709d0e06218dd79623ac
0 Ops.CONST dtypes.weakint [] 768
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx1"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.SPECIAL dtypes.i32 [3] "gidx0"
7 Ops.CONST dtypes.weakint [] 4
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHL dtypes.i32 [6, 8]
10 Ops.SPECIAL dtypes.i32 [3] "lidx0"
11 Ops.ADD dtypes.i32 [9, 10]
12 Ops.CONST dtypes.weakint [] 3
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "gidx1"
15 Ops.CONST dtypes.weakint [] 8
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [11, 17]
19 Ops.INDEX dtypes.f32 [5, 18]
20 Ops.CONST dtypes.weakint [] 1
21 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
22 Ops.CONST dtypes.weakint [] 0
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.CMPEQ dtypes.bool [4, 23]
25 Ops.CAST dtypes.i32 [20] dtypes.i32
26 Ops.WHERE dtypes.i32 [24, 25, 23]
27 Ops.CONST dtypes.weakint [] 256
28 Ops.BUFFER dtypes.f32 [27] ParamArg(slot=7, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
29 Ops.SHL dtypes.i32 [10, 8]
30 Ops.ADD dtypes.i32 [29, 4]
31 Ops.INDEX dtypes.f32 [28, 30]
32 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=4, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 4, 14, 6, 10]
34 Ops.INDEX dtypes.f32 [33, 23]
35 Ops.CONST dtypes.weakfloat [] 0.0
36 Ops.CAST dtypes.f32 [35] dtypes.f32
37 Ops.STORE dtypes.void [34, 36]
38 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
39 Ops.AFTER dtypes.f32 [32, 37, 38]
40 Ops.INDEX dtypes.f32 [39, 23]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.BUFFER dtypes.f32 [20] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.REG)
43 Ops.AFTER dtypes.f32 [42, 4, 38, 14, 6, 10]
44 Ops.INDEX dtypes.f32 [43, 23]
45 Ops.STORE dtypes.void [44, 36]
46 Ops.AFTER dtypes.i32 [8, 38]
47 Ops.RANGE dtypes.i32 [46] (AxisType.WEAK, 0, 256)
48 Ops.AFTER dtypes.i32 [16, 47]
49 Ops.RANGE dtypes.i32 [48] (AxisType.WEAK, 1)
50 Ops.AFTER dtypes.f32 [42, 45, 49, 47]
51 Ops.INDEX dtypes.f32 [50, 23]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.CONST dtypes.weakint [] 196608
54 Ops.PARAM dtypes.f32 [53] ParamArg(slot=1, dtype=dtypes.f32)
55 Ops.CONST dtypes.weakint [] 192
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.MUL dtypes.i32 [38, 56]
58 Ops.CONST dtypes.weakint [] 48
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.MUL dtypes.i32 [47, 59]
61 Ops.ADD dtypes.i32 [57, 60]
62 Ops.MUL dtypes.i32 [4, 13]
63 Ops.ADD dtypes.i32 [61, 62]
64 Ops.ADD dtypes.i32 [63, 14]
65 Ops.CONST dtypes.weakint [] 24576
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.MUL dtypes.i32 [49, 66]
68 Ops.ADD dtypes.i32 [64, 67]
69 Ops.INDEX dtypes.f32 [54, 68]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CONST dtypes.weakint [] 16777216
72 Ops.PARAM dtypes.f32 [71] ParamArg(slot=2, dtype=dtypes.f32)
73 Ops.CONST dtypes.weakint [] 11
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.SHL dtypes.i32 [49, 74]
76 Ops.ADD dtypes.i32 [11, 75]
77 Ops.CONST dtypes.weakint [] 20
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.SHL dtypes.i32 [38, 78]
80 Ops.CONST dtypes.weakint [] 18
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.SHL dtypes.i32 [47, 81]
83 Ops.ADD dtypes.i32 [79, 82]
84 Ops.CONST dtypes.weakint [] 14
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.SHL dtypes.i32 [4, 85]
87 Ops.ADD dtypes.i32 [83, 86]
88 Ops.ADD dtypes.i32 [76, 87]
89 Ops.INDEX dtypes.f32 [72, 88]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.ADD dtypes.f32 [70, 90]
92 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
93 Ops.CAST dtypes.f32 [92] dtypes.f32
94 Ops.MUL dtypes.f32 [91, 93]
95 Ops.EXP2 dtypes.f32 [94]
96 Ops.CONST dtypes.weakint [] 3072
97 Ops.CAST dtypes.i32 [96] dtypes.i32
98 Ops.ADD dtypes.i32 [68, 97]
99 Ops.INDEX dtypes.f32 [54, 98]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.CAST dtypes.i32 [27] dtypes.i32
102 Ops.ADD dtypes.i32 [88, 101]
103 Ops.INDEX dtypes.f32 [72, 102]
104 Ops.LOAD dtypes.f32 [103]
105 Ops.ADD dtypes.f32 [100, 104]
106 Ops.MUL dtypes.f32 [105, 93]
107 Ops.EXP2 dtypes.f32 [106]
108 Ops.ADD dtypes.f32 [95, 107]
109 Ops.CONST dtypes.weakint [] 6144
110 Ops.CAST dtypes.i32 [109] dtypes.i32
111 Ops.ADD dtypes.i32 [68, 110]
112 Ops.INDEX dtypes.f32 [54, 111]
113 Ops.LOAD dtypes.f32 [112]
114 Ops.CONST dtypes.weakint [] 512
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.ADD dtypes.i32 [88, 115]
117 Ops.INDEX dtypes.f32 [72, 116]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.f32 [113, 118]
120 Ops.MUL dtypes.f32 [119, 93]
121 Ops.EXP2 dtypes.f32 [120]
122 Ops.ADD dtypes.f32 [108, 121]
123 Ops.CONST dtypes.weakint [] 9216
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.ADD dtypes.i32 [68, 124]
126 Ops.INDEX dtypes.f32 [54, 125]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.CAST dtypes.i32 [0] dtypes.i32
129 Ops.ADD dtypes.i32 [88, 128]
130 Ops.INDEX dtypes.f32 [72, 129]
131 Ops.LOAD dtypes.f32 [130]
132 Ops.ADD dtypes.f32 [127, 131]
133 Ops.MUL dtypes.f32 [132, 93]
134 Ops.EXP2 dtypes.f32 [133]
135 Ops.ADD dtypes.f32 [122, 134]
136 Ops.CONST dtypes.weakint [] 12288
137 Ops.CAST dtypes.i32 [136] dtypes.i32
138 Ops.ADD dtypes.i32 [68, 137]
139 Ops.INDEX dtypes.f32 [54, 138]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.CONST dtypes.weakint [] 1024
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [88, 142]
144 Ops.INDEX dtypes.f32 [72, 143]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.ADD dtypes.f32 [140, 145]
147 Ops.MUL dtypes.f32 [146, 93]
148 Ops.EXP2 dtypes.f32 [147]
149 Ops.ADD dtypes.f32 [135, 148]
150 Ops.CONST dtypes.weakint [] 15360
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [68, 151]
153 Ops.INDEX dtypes.f32 [54, 152]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.CONST dtypes.weakint [] 1280
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [88, 156]
158 Ops.INDEX dtypes.f32 [72, 157]
159 Ops.LOAD dtypes.f32 [158]
160 Ops.ADD dtypes.f32 [154, 159]
161 Ops.MUL dtypes.f32 [160, 93]
162 Ops.EXP2 dtypes.f32 [161]
163 Ops.ADD dtypes.f32 [149, 162]
164 Ops.CONST dtypes.weakint [] 18432
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [68, 165]
167 Ops.INDEX dtypes.f32 [54, 166]
168 Ops.LOAD dtypes.f32 [167]
169 Ops.CONST dtypes.weakint [] 1536
170 Ops.CAST dtypes.i32 [169] dtypes.i32
171 Ops.ADD dtypes.i32 [88, 170]
172 Ops.INDEX dtypes.f32 [72, 171]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.ADD dtypes.f32 [168, 173]
175 Ops.MUL dtypes.f32 [174, 93]
176 Ops.EXP2 dtypes.f32 [175]
177 Ops.ADD dtypes.f32 [163, 176]
178 Ops.CONST dtypes.weakint [] 21504
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.ADD dtypes.i32 [68, 179]
181 Ops.INDEX dtypes.f32 [54, 180]
182 Ops.LOAD dtypes.f32 [181]
183 Ops.CONST dtypes.weakint [] 1792
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.ADD dtypes.i32 [88, 184]
186 Ops.INDEX dtypes.f32 [72, 185]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.ADD dtypes.f32 [182, 187]
189 Ops.MUL dtypes.f32 [188, 93]
190 Ops.EXP2 dtypes.f32 [189]
191 Ops.ADD dtypes.f32 [177, 190]
192 Ops.ADD dtypes.f32 [52, 191]
193 Ops.STORE dtypes.void [51, 192]
194 Ops.END dtypes.void [193, 49]
195 Ops.END dtypes.void [194, 47]
196 Ops.AFTER dtypes.f32 [42, 195]
197 Ops.INDEX dtypes.f32 [196, 23]
198 Ops.LOAD dtypes.f32 [197]
199 Ops.ADD dtypes.f32 [41, 198]
200 Ops.STORE dtypes.void [40, 199]
201 Ops.END dtypes.void [200, 38]
202 Ops.AFTER dtypes.f32 [32, 201]
203 Ops.INDEX dtypes.f32 [202, 23]
204 Ops.LOAD dtypes.f32 [203]
205 Ops.STORE dtypes.void [31, 204]
206 Ops.BARRIER dtypes.void [205]
207 Ops.AFTER dtypes.i32 [26, 6, 14, 10, 4, 206]
208 Ops.AFTER dtypes.i32 [207, 201]
209 Ops.RANGE dtypes.i32 [208] (AxisType.LOOP, 106)
210 Ops.AFTER dtypes.f32 [21, 14, 6, 10, 209]
211 Ops.INDEX dtypes.f32 [210, 23]
212 Ops.STORE dtypes.void [211, 36]
213 Ops.AFTER dtypes.i32 [3, 209]
214 Ops.AFTER dtypes.i32 [213, 209]
215 Ops.RANGE dtypes.i32 [214] (AxisType.WEAK, 105)
216 Ops.AFTER dtypes.f32 [21, 212, 215]
217 Ops.INDEX dtypes.f32 [216, 23]
218 Ops.LOAD dtypes.f32 [217]
219 Ops.AFTER dtypes.f32 [28, 206]
220 Ops.ADD dtypes.i32 [29, 215]
221 Ops.INDEX dtypes.f32 [219, 220]
222 Ops.LOAD dtypes.f32 [221]
223 Ops.ADD dtypes.f32 [218, 222]
224 Ops.STORE dtypes.void [217, 223]
225 Ops.END dtypes.void [224, 215]
226 Ops.AFTER dtypes.f32 [21, 225]
227 Ops.INDEX dtypes.f32 [226, 23]
228 Ops.LOAD dtypes.f32 [227]
229 Ops.STORE dtypes.void [19, 228]
230 Ops.END dtypes.void [229, 209]
231 Ops.SINK dtypes.void [230] KernelInfo(name="r_3_16_16_16_64_8_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(8, AxisType.UPCAST))), optimized=True)
232 Ops.CONST dtypes.weakint [] 24
233 Ops.PARAM dtypes.u8 [232] ParamArg(slot=0, dtype=dtypes.u8, name="args")
234 Ops.BITCAST dtypes.u64 [233] dtypes.u64
235 Ops.INDEX dtypes.u64 [234, 23]
236 Ops.LOAD dtypes.u64 [235]
237 Ops.REFPARAM dtypes.f32 [0, 236] ParamArg(slot=0, dtype=dtypes.f32)
238 Ops.AFTER dtypes.f32 [237, 4]
239 Ops.INDEX dtypes.f32 [238, 18]
240 Ops.INDEX dtypes.u64 [234, 25]
241 Ops.LOAD dtypes.u64 [240]
242 Ops.REFPARAM dtypes.f32 [53, 241] ParamArg(slot=1, dtype=dtypes.f32)
243 Ops.INDEX dtypes.f32 [242, 68]
244 Ops.LOAD dtypes.f32 [243]
245 Ops.CONST dtypes.weakint [] 2
246 Ops.CAST dtypes.i32 [245] dtypes.i32
247 Ops.INDEX dtypes.u64 [234, 246]
248 Ops.LOAD dtypes.u64 [247]
249 Ops.REFPARAM dtypes.f32 [71, 248] ParamArg(slot=2, dtype=dtypes.f32)
250 Ops.INDEX dtypes.f32 [249, 88]
251 Ops.LOAD dtypes.f32 [250]
252 Ops.ADD dtypes.f32 [244, 251]
253 Ops.MUL dtypes.f32 [252, 93]
254 Ops.EXP2 dtypes.f32 [253]
255 Ops.INDEX dtypes.f32 [242, 98]
256 Ops.LOAD dtypes.f32 [255]
257 Ops.INDEX dtypes.f32 [249, 102]
258 Ops.LOAD dtypes.f32 [257]
259 Ops.ADD dtypes.f32 [256, 258]
260 Ops.MUL dtypes.f32 [259, 93]
261 Ops.EXP2 dtypes.f32 [260]
262 Ops.ADD dtypes.f32 [254, 261]
263 Ops.INDEX dtypes.f32 [242, 111]
264 Ops.LOAD dtypes.f32 [263]
265 Ops.INDEX dtypes.f32 [249, 116]
266 Ops.LOAD dtypes.f32 [265]
267 Ops.ADD dtypes.f32 [264, 266]
268 Ops.MUL dtypes.f32 [267, 93]
269 Ops.EXP2 dtypes.f32 [268]
270 Ops.ADD dtypes.f32 [262, 269]
271 Ops.INDEX dtypes.f32 [242, 125]
272 Ops.LOAD dtypes.f32 [271]
273 Ops.INDEX dtypes.f32 [249, 129]
274 Ops.LOAD dtypes.f32 [273]
275 Ops.ADD dtypes.f32 [272, 274]
276 Ops.MUL dtypes.f32 [275, 93]
277 Ops.EXP2 dtypes.f32 [276]
278 Ops.ADD dtypes.f32 [270, 277]
279 Ops.INDEX dtypes.f32 [242, 138]
280 Ops.LOAD dtypes.f32 [279]
281 Ops.INDEX dtypes.f32 [249, 143]
282 Ops.LOAD dtypes.f32 [281]
283 Ops.ADD dtypes.f32 [280, 282]
284 Ops.MUL dtypes.f32 [283, 93]
285 Ops.EXP2 dtypes.f32 [284]
286 Ops.ADD dtypes.f32 [278, 285]
287 Ops.INDEX dtypes.f32 [242, 152]
288 Ops.LOAD dtypes.f32 [287]
289 Ops.INDEX dtypes.f32 [249, 157]
290 Ops.LOAD dtypes.f32 [289]
291 Ops.ADD dtypes.f32 [288, 290]
292 Ops.MUL dtypes.f32 [291, 93]
293 Ops.EXP2 dtypes.f32 [292]
294 Ops.ADD dtypes.f32 [286, 293]
295 Ops.INDEX dtypes.f32 [242, 166]
296 Ops.LOAD dtypes.f32 [295]
297 Ops.INDEX dtypes.f32 [249, 171]
298 Ops.LOAD dtypes.f32 [297]
299 Ops.ADD dtypes.f32 [296, 298]
300 Ops.MUL dtypes.f32 [299, 93]
301 Ops.EXP2 dtypes.f32 [300]
302 Ops.ADD dtypes.f32 [294, 301]
303 Ops.INDEX dtypes.f32 [242, 180]
304 Ops.LOAD dtypes.f32 [303]
305 Ops.INDEX dtypes.f32 [249, 185]
306 Ops.LOAD dtypes.f32 [305]
307 Ops.ADD dtypes.f32 [304, 306]
308 Ops.MUL dtypes.f32 [307, 93]
309 Ops.EXP2 dtypes.f32 [308]
310 Ops.ADD dtypes.f32 [302, 309]
311 Ops.ADD dtypes.f32 [52, 310]
312 Ops.STORE dtypes.void [51, 311]
313 Ops.END dtypes.void [312, 49]
314 Ops.END dtypes.void [313, 47]
315 Ops.AFTER dtypes.f32 [42, 314]
316 Ops.INDEX dtypes.f32 [315, 23]
317 Ops.LOAD dtypes.f32 [316]
318 Ops.ADD dtypes.f32 [41, 317]
319 Ops.STORE dtypes.void [40, 318]
320 Ops.END dtypes.void [319, 38]
321 Ops.AFTER dtypes.f32 [32, 320]
322 Ops.INDEX dtypes.f32 [321, 23]
323 Ops.LOAD dtypes.f32 [322]
324 Ops.STORE dtypes.void [31, 323]
325 Ops.BARRIER dtypes.void [324]
326 Ops.AFTER dtypes.i32 [26, 6, 14, 10, 4, 325]
327 Ops.AFTER dtypes.i32 [326, 320]
328 Ops.RANGE dtypes.i32 [327] (AxisType.LOOP, 106)
329 Ops.AFTER dtypes.f32 [21, 14, 6, 10, 328]
330 Ops.INDEX dtypes.f32 [329, 23]
331 Ops.STORE dtypes.void [330, 36]
332 Ops.AFTER dtypes.i32 [3, 328]
333 Ops.AFTER dtypes.i32 [332, 328]
334 Ops.RANGE dtypes.i32 [333] (AxisType.WEAK, 105)
335 Ops.AFTER dtypes.f32 [21, 331, 334]
336 Ops.INDEX dtypes.f32 [335, 23]
337 Ops.LOAD dtypes.f32 [336]
338 Ops.AFTER dtypes.f32 [28, 325]
339 Ops.ADD dtypes.i32 [29, 334]
340 Ops.INDEX dtypes.f32 [338, 339]
341 Ops.LOAD dtypes.f32 [340]
342 Ops.ADD dtypes.f32 [337, 341]
343 Ops.STORE dtypes.void [336, 342]
344 Ops.END dtypes.void [343, 334]
345 Ops.AFTER dtypes.f32 [21, 344]
346 Ops.INDEX dtypes.f32 [345, 23]
347 Ops.LOAD dtypes.f32 [346]
348 Ops.STORE dtypes.void [239, 347]
349 Ops.END dtypes.void [348, 328]
350 Ops.SINK dtypes.void [349] KernelInfo(name="r_3_16_16_16_64_8_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=5, arg=(8, AxisType.UPCAST))), estimates=Estimates(ops=201744384, lds=403537920, mem=67898368), optimized=True)
351 Ops.LINEAR dtypes.void [232, 233, 20, 21, 32, 42, 27, 28, 234, 25, 240, 241, 245, 246, 247, 248, 0, 22, 23, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 33, 34, 35, 36, 53, 242, 55, 56, 58, 59, 62, 65, 66, 71, 249, 73, 74, 77, 78, 80, 81, 84, 85, 86, 92, 93, 96, 97, 101, 109, 110, 114, 115, 123, 124, 128, 136, 137, 141, 142, 150, 151, 155, 156, 164, 165, 169, 170, 178, 179, 183, 184, 37, 38, 43, 44, 46, 57, 79, 45, 47, 48, 60, 61, 63, 64, 82, 83, 87, 49, 50, 51, 52, 67, 68, 243, 244, 75, 76, 88, 250, 251, 98, 255, 256, 102, 257, 258, 111, 263, 264, 116, 265, 266, 125, 271, 272, 129, 273, 274, 138, 279, 280, 143, 281, 282, 152, 287, 288, 157, 289, 290, 166, 295, 296, 171, 297, 298, 180, 303, 304, 185, 305, 306, 252, 253, 254, 259, 260, 261, 262, 267, 268, 269, 270, 275, 276, 277, 278, 283, 284, 285, 286, 291, 292, 293, 294, 299, 300, 301, 302, 307, 308, 309, 310, 311, 312, 313, 314, 39, 40, 41, 315, 316, 317, 318, 319, 320, 235, 236, 321, 322, 323, 237, 238, 17, 18, 239, 24, 26, 29, 30, 31, 324, 325, 326, 327, 338, 328, 329, 330, 332, 333, 331, 334, 335, 336, 337, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350]
352 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_3_16_16_16_64_8_8(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  float buf2[1];\n  threadgroup __attribute__((aligned(16))) float buf3[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int lidx1 = lid.y; /* 16 */\n  int gidx0 = gid.x; /* 16 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int gidx1 = gid.y; /* 3 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    *(buf2+0) = 0.0f;\n    for (int Lidx0_256 = 0; Lidx0_256 < 4; Lidx0_256++) {\n      for (int Lidx1 = 0; Lidx1 < 8; Lidx1++) {\n        int alu3 = ((Lidx0*192)+(Lidx0_256*48)+(lidx1*3)+gidx1+(Lidx1*24576));\n        float val2 = (*(((device float*)(val0))+alu3));\n        int alu4 = (alu0+(Lidx1<<11)+((Lidx0<<20)+(Lidx0_256<<18)+(lidx1<<14)));\n        float val3 = (*(((device float*)(val1))+alu4));\n        float val4 = (*(((device float*)(val0))+(alu3+3072)));\n        float val5 = (*(((device float*)(val1))+(alu4+256)));\n        float val6 = (*(((device float*)(val0))+(alu3+6144)));\n        float val7 = (*(((device float*)(val1))+(alu4+512)));\n        float val8 = (*(((device float*)(val0))+(alu3+9216)));\n        float val9 = (*(((device float*)(val1))+(alu4+768)));\n        float val10 = (*(((device float*)(val0))+(alu3+12288)));\n        float val11 = (*(((device float*)(val1))+(alu4+1024)));\n        float val12 = (*(((device float*)(val0))+(alu3+15360)));\n        float val13 = (*(((device float*)(val1))+(alu4+1280)));\n        float val14 = (*(((device float*)(val0))+(alu3+18432)));\n        float val15 = (*(((device float*)(val1))+(alu4+1536)));\n        float val16 = (*(((device float*)(val0))+(alu3+21504)));\n        float val17 = (*(((device float*)(val1))+(alu4+1792)));\n        *(buf2+0) = ((*(buf2+0))+(exp2(((val2+val3)*1.4426950216293335f))+exp2(((val4+val5)*1.4426950216293335f))+exp2(((val6+val7)*1.4426950216293335f))+exp2(((val8+val9)*1.4426950216293335f))+exp2(((val10+val11)*1.4426950216293335f))+exp2(((val12+val13)*1.4426950216293335f))+exp2(((val14+val15)*1.4426950216293335f))+exp2(((val16+val17)*1.4426950216293335f))));\n      }\n    }\n    *(buf1+0) = ((*(buf1+0))+(*(buf2+0)));\n  }\n  unsigned long val18 = (*(((device unsigned long*)(args_24))+0));\n  int alu10 = ((lidx1==0)?1:0);\n  int alu11 = (lidx0<<4);\n  *(buf3+(alu11+lidx1)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx106 = 0; Lidx106 < alu10; Lidx106++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx105 = 0; Lidx105 < 16; Lidx105++) {\n      float val19 = (*(buf3+(alu11+Lidx105)));\n      *(buf0+0) = ((*(buf0+0))+val19);\n    }\n    *(((device float*)(val18))+(alu0+(gidx1<<8))) = (*(buf0+0));\n  }\n}"
353 Ops.PROGRAM dtypes.void [350, 351, 352] ProgramInfo(global_size=(16, 3, 1), local_size=(16, 16, 1), params=(%1, %54, %72), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
354 Ops.SINK dtypes.void [231, 353]

