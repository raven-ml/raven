# tolk D141 D151 D342 golden=e8f0d9e311252ab120fc23fc3dfd83d8
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
8 Ops.SHRINK dtypes.f32 [7, 3, 5]
9 Ops.LOAD dtypes.f32 [8]
10 Ops.INDEX dtypes.f32 [9, 3]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.f32 [9, 12]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [9, 15]
17 Ops.CONST dtypes.weakint [] 3
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [9, 18]
20 Ops.SHRINK dtypes.f32 [7, 5, 5]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.INDEX dtypes.f32 [21, 3]
23 Ops.INDEX dtypes.f32 [21, 12]
24 Ops.INDEX dtypes.f32 [21, 15]
25 Ops.INDEX dtypes.f32 [21, 18]
26 Ops.CONST dtypes.weakint [] 8
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHRINK dtypes.f32 [7, 27, 5]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [29, 3]
31 Ops.INDEX dtypes.f32 [29, 12]
32 Ops.INDEX dtypes.f32 [29, 15]
33 Ops.INDEX dtypes.f32 [29, 18]
34 Ops.CONST dtypes.weakint [] 12
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.SHRINK dtypes.f32 [7, 35, 5]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.INDEX dtypes.f32 [37, 3]
39 Ops.INDEX dtypes.f32 [37, 12]
40 Ops.INDEX dtypes.f32 [37, 15]
41 Ops.INDEX dtypes.f32 [37, 18]
42 Ops.STACK dtypes.f32 [10, 13, 16, 19, 22, 23, 24, 25, 30, 31, 32, 33, 38, 39, 40, 41]
43 Ops.CONST dtypes.weakfloat [] 0.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.CMPEQ dtypes.bool [42, 44]
46 Ops.CONST dtypes.weakfloat [] 1.0
47 Ops.CAST dtypes.f32 [46] dtypes.f32
48 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.SHRINK dtypes.f32 [48, 3, 5]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.INDEX dtypes.f32 [50, 3]
52 Ops.INDEX dtypes.f32 [50, 12]
53 Ops.INDEX dtypes.f32 [50, 15]
54 Ops.INDEX dtypes.f32 [50, 18]
55 Ops.SHRINK dtypes.f32 [48, 5, 5]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.INDEX dtypes.f32 [56, 3]
58 Ops.INDEX dtypes.f32 [56, 12]
59 Ops.INDEX dtypes.f32 [56, 15]
60 Ops.INDEX dtypes.f32 [56, 18]
61 Ops.SHRINK dtypes.f32 [48, 27, 5]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 3]
64 Ops.INDEX dtypes.f32 [62, 12]
65 Ops.INDEX dtypes.f32 [62, 15]
66 Ops.INDEX dtypes.f32 [62, 18]
67 Ops.SHRINK dtypes.f32 [48, 35, 5]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.INDEX dtypes.f32 [68, 12]
71 Ops.INDEX dtypes.f32 [68, 15]
72 Ops.INDEX dtypes.f32 [68, 18]
73 Ops.STACK dtypes.f32 [51, 52, 53, 54, 57, 58, 59, 60, 63, 64, 65, 66, 69, 70, 71, 72]
74 Ops.CMPLT dtypes.bool [73, 44]
75 Ops.CAST dtypes.i32 [42] dtypes.i32
76 Ops.CAST dtypes.f32 [75] dtypes.f32
77 Ops.CMPEQ dtypes.bool [42, 76]
78 Ops.CMPLT dtypes.bool [42, 44]
79 Ops.NEG dtypes.f32 [42]
80 Ops.WHERE dtypes.f32 [78, 79, 42]
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.AND dtypes.i32 [81, 12]
83 Ops.CMPEQ dtypes.bool [82, 3]
84 Ops.NEG dtypes.f32 [73]
85 Ops.WHERE dtypes.f32 [74, 84, 73]
86 Ops.CMPNE dtypes.bool [85, 85]
87 Ops.CONST dtypes.weakfloat [] nan
88 Ops.CAST dtypes.f32 [87] dtypes.f32
89 Ops.CONST dtypes.weakfloat [] -0.0
90 Ops.CAST dtypes.f32 [89] dtypes.f32
91 Ops.CMPLT dtypes.bool [85, 90]
92 Ops.FDIV dtypes.f32 [47, 85]
93 Ops.CONST dtypes.weakfloat [] -inf
94 Ops.CAST dtypes.f32 [93] dtypes.f32
95 Ops.CMPNE dtypes.bool [92, 94]
96 Ops.CMPNE dtypes.bool [85, 44]
97 Ops.CONST dtypes.weakfloat [] inf
98 Ops.CAST dtypes.f32 [97] dtypes.f32
99 Ops.CMPNE dtypes.bool [85, 98]
100 Ops.CONST dtypes.weakfloat [] 1.1754943508222875e-38
101 Ops.CAST dtypes.f32 [100] dtypes.f32
102 Ops.CMPLT dtypes.bool [85, 101]
103 Ops.CONST dtypes.weakfloat [] 1.8446744073709552e+19
104 Ops.CAST dtypes.f32 [103] dtypes.f32
105 Ops.MUL dtypes.f32 [85, 104]
106 Ops.WHERE dtypes.f32 [102, 105, 85]
107 Ops.BITCAST dtypes.i32 [106] dtypes.i32
108 Ops.CAST dtypes.u32 [107] dtypes.u32
109 Ops.CONST dtypes.weakfloat [] 1.4142135381698608
110 Ops.CAST dtypes.f32 [109] dtypes.f32
111 Ops.MUL dtypes.f32 [106, 110]
112 Ops.BITCAST dtypes.i32 [111] dtypes.i32
113 Ops.CONST dtypes.weakint [] 23
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.SHR dtypes.i32 [112, 114]
116 Ops.CONST dtypes.weakint [] 255
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.AND dtypes.i32 [115, 117]
119 Ops.CONST dtypes.weakint [] -127
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.ADD dtypes.i32 [118, 120]
122 Ops.CAST dtypes.f32 [121] dtypes.f32
123 Ops.NEG dtypes.f32 [122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.CAST dtypes.u32 [124] dtypes.u32
126 Ops.CAST dtypes.u32 [113] dtypes.u32
127 Ops.SHL dtypes.u32 [125, 126]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.CAST dtypes.u32 [128] dtypes.u32
130 Ops.ADD dtypes.u32 [108, 129]
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.BITCAST dtypes.f32 [131] dtypes.f32
133 Ops.CONST dtypes.weakfloat [] -1.0
134 Ops.CAST dtypes.f32 [133] dtypes.f32
135 Ops.ADD dtypes.f32 [132, 134]
136 Ops.CONST dtypes.weakfloat [] 0.5
137 Ops.CAST dtypes.f32 [136] dtypes.f32
138 Ops.MUL dtypes.f32 [137, 135]
139 Ops.MUL dtypes.f32 [138, 135]
140 Ops.SUB dtypes.f32 [135, 139]
141 Ops.BITCAST dtypes.u32 [140] dtypes.u32
142 Ops.CONST dtypes.weakint [] 4294963200
143 Ops.CAST dtypes.u32 [142] dtypes.u32
144 Ops.AND dtypes.u32 [141, 143]
145 Ops.BITCAST dtypes.f32 [144] dtypes.f32
146 Ops.SUB dtypes.f32 [135, 145]
147 Ops.SUB dtypes.f32 [146, 139]
148 Ops.CONST dtypes.weakfloat [] 2.0
149 Ops.CAST dtypes.f32 [148] dtypes.f32
150 Ops.ADD dtypes.f32 [149, 135]
151 Ops.FDIV dtypes.f32 [47, 150]
152 Ops.MUL dtypes.f32 [135, 151]
153 Ops.MUL dtypes.f32 [152, 152]
154 Ops.CONST dtypes.weakfloat [] 0.24279078841209412
155 Ops.CAST dtypes.f32 [154] dtypes.f32
156 Ops.MUL dtypes.f32 [155, 153]
157 Ops.CONST dtypes.weakfloat [] 0.2849878668785095
158 Ops.CAST dtypes.f32 [157] dtypes.f32
159 Ops.ADD dtypes.f32 [156, 158]
160 Ops.MUL dtypes.f32 [159, 153]
161 Ops.CONST dtypes.weakfloat [] 0.40000972151756287
162 Ops.CAST dtypes.f32 [161] dtypes.f32
163 Ops.ADD dtypes.f32 [160, 162]
164 Ops.MUL dtypes.f32 [163, 153]
165 Ops.CONST dtypes.weakfloat [] 0.6666666269302368
166 Ops.CAST dtypes.f32 [165] dtypes.f32
167 Ops.ADD dtypes.f32 [164, 166]
168 Ops.MUL dtypes.f32 [153, 167]
169 Ops.ADD dtypes.f32 [139, 168]
170 Ops.MUL dtypes.f32 [152, 169]
171 Ops.ADD dtypes.f32 [147, 170]
172 Ops.ADD dtypes.f32 [171, 145]
173 Ops.CONST dtypes.weakfloat [] -0.00017605285393074155
174 Ops.CAST dtypes.f32 [173] dtypes.f32
175 Ops.MUL dtypes.f32 [172, 174]
176 Ops.CONST dtypes.weakfloat [] 1.44287109375
177 Ops.CAST dtypes.f32 [176] dtypes.f32
178 Ops.MUL dtypes.f32 [171, 177]
179 Ops.ADD dtypes.f32 [175, 178]
180 Ops.CONST dtypes.weakfloat [] -64.0
181 Ops.CAST dtypes.f32 [180] dtypes.f32
182 Ops.ADD dtypes.f32 [122, 181]
183 Ops.WHERE dtypes.f32 [102, 182, 122]
184 Ops.MUL dtypes.f32 [145, 177]
185 Ops.ADD dtypes.f32 [183, 184]
186 Ops.SUB dtypes.f32 [183, 185]
187 Ops.ADD dtypes.f32 [186, 184]
188 Ops.ADD dtypes.f32 [179, 187]
189 Ops.ADD dtypes.f32 [188, 185]
190 Ops.WHERE dtypes.f32 [99, 189, 98]
191 Ops.WHERE dtypes.f32 [96, 190, 94]
192 Ops.WHERE dtypes.f32 [95, 191, 94]
193 Ops.WHERE dtypes.f32 [91, 88, 192]
194 Ops.WHERE dtypes.f32 [86, 88, 193]
195 Ops.MUL dtypes.f32 [194, 42]
196 Ops.CMPNE dtypes.bool [195, 195]
197 Ops.CONST dtypes.weakfloat [] -150.0
198 Ops.CAST dtypes.f32 [197] dtypes.f32
199 Ops.CMPLT dtypes.bool [195, 198]
200 Ops.CONST dtypes.weakfloat [] 128.0
201 Ops.CAST dtypes.f32 [200] dtypes.f32
202 Ops.CMPLT dtypes.bool [195, 201]
203 Ops.CONST dtypes.bool [] False
204 Ops.CAST dtypes.bool [203] dtypes.bool
205 Ops.CMPEQ dtypes.bool [202, 204]
206 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
207 Ops.CAST dtypes.f32 [206] dtypes.f32
208 Ops.CMPNE dtypes.bool [195, 98]
209 Ops.CMPNE dtypes.bool [195, 94]
210 Ops.WHERE dtypes.f32 [209, 195, 44]
211 Ops.WHERE dtypes.f32 [196, 44, 210]
212 Ops.WHERE dtypes.f32 [208, 211, 44]
213 Ops.CMPLT dtypes.bool [212, 44]
214 Ops.CONST dtypes.weakfloat [] -0.5
215 Ops.CAST dtypes.f32 [214] dtypes.f32
216 Ops.WHERE dtypes.f32 [213, 215, 137]
217 Ops.ADD dtypes.f32 [212, 216]
218 Ops.CAST dtypes.i32 [217] dtypes.i32
219 Ops.CAST dtypes.f32 [218] dtypes.f32
220 Ops.SUB dtypes.f32 [212, 219]
221 Ops.MUL dtypes.f32 [207, 220]
222 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
223 Ops.CAST dtypes.f32 [222] dtypes.f32
224 Ops.ADD dtypes.f32 [221, 223]
225 Ops.MUL dtypes.f32 [224, 220]
226 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
227 Ops.CAST dtypes.f32 [226] dtypes.f32
228 Ops.ADD dtypes.f32 [225, 227]
229 Ops.MUL dtypes.f32 [228, 220]
230 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.ADD dtypes.f32 [229, 231]
233 Ops.MUL dtypes.f32 [232, 220]
234 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
235 Ops.CAST dtypes.f32 [234] dtypes.f32
236 Ops.ADD dtypes.f32 [233, 235]
237 Ops.MUL dtypes.f32 [236, 220]
238 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
239 Ops.CAST dtypes.f32 [238] dtypes.f32
240 Ops.ADD dtypes.f32 [237, 239]
241 Ops.MUL dtypes.f32 [240, 220]
242 Ops.ADD dtypes.f32 [241, 47]
243 Ops.SHR dtypes.i32 [218, 12]
244 Ops.CONST dtypes.weakint [] 127
245 Ops.CAST dtypes.i32 [244] dtypes.i32
246 Ops.ADD dtypes.i32 [243, 245]
247 Ops.CAST dtypes.u32 [246] dtypes.u32
248 Ops.SHL dtypes.u32 [247, 126]
249 Ops.CAST dtypes.i32 [248] dtypes.i32
250 Ops.BITCAST dtypes.f32 [249] dtypes.f32
251 Ops.MUL dtypes.f32 [242, 250]
252 Ops.CAST dtypes.u32 [218] dtypes.u32
253 Ops.CAST dtypes.u32 [243] dtypes.u32
254 Ops.SUB dtypes.u32 [252, 253]
255 Ops.CAST dtypes.i32 [254] dtypes.i32
256 Ops.CAST dtypes.u32 [255] dtypes.u32
257 Ops.CAST dtypes.u32 [244] dtypes.u32
258 Ops.ADD dtypes.u32 [256, 257]
259 Ops.CAST dtypes.i32 [258] dtypes.i32
260 Ops.CAST dtypes.u32 [259] dtypes.u32
261 Ops.SHL dtypes.u32 [260, 126]
262 Ops.CAST dtypes.i32 [261] dtypes.i32
263 Ops.BITCAST dtypes.f32 [262] dtypes.f32
264 Ops.MUL dtypes.f32 [251, 263]
265 Ops.WHERE dtypes.f32 [205, 98, 264]
266 Ops.WHERE dtypes.f32 [199, 44, 265]
267 Ops.WHERE dtypes.f32 [196, 88, 266]
268 Ops.NEG dtypes.f32 [267]
269 Ops.WHERE dtypes.f32 [83, 267, 268]
270 Ops.CMPEQ dtypes.bool [73, 94]
271 Ops.WHERE dtypes.f32 [270, 267, 88]
272 Ops.WHERE dtypes.f32 [77, 269, 271]
273 Ops.WHERE dtypes.f32 [74, 272, 267]
274 Ops.WHERE dtypes.f32 [45, 47, 273]
275 Ops.INDEX dtypes.f32 [274, 3]
276 Ops.INDEX dtypes.f32 [274, 12]
277 Ops.INDEX dtypes.f32 [274, 15]
278 Ops.INDEX dtypes.f32 [274, 18]
279 Ops.STACK dtypes.f32 [275, 276, 277, 278]
280 Ops.STORE dtypes.void [6, 279]
281 Ops.SHRINK dtypes.f32 [1, 5, 5]
282 Ops.INDEX dtypes.f32 [274, 5]
283 Ops.CONST dtypes.weakint [] 5
284 Ops.CAST dtypes.i32 [283] dtypes.i32
285 Ops.INDEX dtypes.f32 [274, 284]
286 Ops.CONST dtypes.weakint [] 6
287 Ops.CAST dtypes.i32 [286] dtypes.i32
288 Ops.INDEX dtypes.f32 [274, 287]
289 Ops.CONST dtypes.weakint [] 7
290 Ops.CAST dtypes.i32 [289] dtypes.i32
291 Ops.INDEX dtypes.f32 [274, 290]
292 Ops.STACK dtypes.f32 [282, 285, 288, 291]
293 Ops.STORE dtypes.void [281, 292]
294 Ops.SHRINK dtypes.f32 [1, 27, 5]
295 Ops.INDEX dtypes.f32 [274, 27]
296 Ops.CONST dtypes.weakint [] 9
297 Ops.CAST dtypes.i32 [296] dtypes.i32
298 Ops.INDEX dtypes.f32 [274, 297]
299 Ops.CONST dtypes.weakint [] 10
300 Ops.CAST dtypes.i32 [299] dtypes.i32
301 Ops.INDEX dtypes.f32 [274, 300]
302 Ops.CONST dtypes.weakint [] 11
303 Ops.CAST dtypes.i32 [302] dtypes.i32
304 Ops.INDEX dtypes.f32 [274, 303]
305 Ops.STACK dtypes.f32 [295, 298, 301, 304]
306 Ops.STORE dtypes.void [294, 305]
307 Ops.SHRINK dtypes.f32 [1, 35, 5]
308 Ops.INDEX dtypes.f32 [274, 35]
309 Ops.CONST dtypes.weakint [] 13
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.INDEX dtypes.f32 [274, 310]
312 Ops.CONST dtypes.weakint [] 14
313 Ops.CAST dtypes.i32 [312] dtypes.i32
314 Ops.INDEX dtypes.f32 [274, 313]
315 Ops.CONST dtypes.weakint [] 15
316 Ops.CAST dtypes.i32 [315] dtypes.i32
317 Ops.INDEX dtypes.f32 [274, 316]
318 Ops.STACK dtypes.f32 [308, 311, 314, 317]
319 Ops.STORE dtypes.void [307, 318]
320 Ops.SINK dtypes.void [280, 280, 280, 280, 293, 293, 293, 293, 306, 306, 306, 306, 319, 319, 319, 319] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
321 Ops.CONST dtypes.weakint [] 24
322 Ops.PARAM dtypes.u8 [321] ParamArg(slot=0, dtype=dtypes.u8, name="args")
323 Ops.BITCAST dtypes.u64 [322] dtypes.u64
324 Ops.INDEX dtypes.u64 [323, 3]
325 Ops.LOAD dtypes.u64 [324]
326 Ops.REFPARAM dtypes.f32 [0, 325] ParamArg(slot=0, dtype=dtypes.f32)
327 Ops.SHRINK dtypes.f32 [326, 3, 5]
328 Ops.INDEX dtypes.u64 [323, 15]
329 Ops.LOAD dtypes.u64 [328]
330 Ops.REFPARAM dtypes.f32 [0, 329] ParamArg(slot=2, dtype=dtypes.f32)
331 Ops.SHRINK dtypes.f32 [330, 3, 5]
332 Ops.LOAD dtypes.f32 [331]
333 Ops.INDEX dtypes.f32 [332, 3]
334 Ops.INDEX dtypes.f32 [332, 12]
335 Ops.INDEX dtypes.f32 [332, 15]
336 Ops.INDEX dtypes.f32 [332, 18]
337 Ops.SHRINK dtypes.f32 [330, 5, 5]
338 Ops.LOAD dtypes.f32 [337]
339 Ops.INDEX dtypes.f32 [338, 3]
340 Ops.INDEX dtypes.f32 [338, 12]
341 Ops.INDEX dtypes.f32 [338, 15]
342 Ops.INDEX dtypes.f32 [338, 18]
343 Ops.SHRINK dtypes.f32 [330, 27, 5]
344 Ops.LOAD dtypes.f32 [343]
345 Ops.INDEX dtypes.f32 [344, 3]
346 Ops.INDEX dtypes.f32 [344, 12]
347 Ops.INDEX dtypes.f32 [344, 15]
348 Ops.INDEX dtypes.f32 [344, 18]
349 Ops.SHRINK dtypes.f32 [330, 35, 5]
350 Ops.LOAD dtypes.f32 [349]
351 Ops.INDEX dtypes.f32 [350, 3]
352 Ops.INDEX dtypes.f32 [350, 12]
353 Ops.INDEX dtypes.f32 [350, 15]
354 Ops.INDEX dtypes.f32 [350, 18]
355 Ops.STACK dtypes.f32 [333, 334, 335, 336, 339, 340, 341, 342, 345, 346, 347, 348, 351, 352, 353, 354]
356 Ops.CMPEQ dtypes.bool [355, 44]
357 Ops.INDEX dtypes.u64 [323, 12]
358 Ops.LOAD dtypes.u64 [357]
359 Ops.REFPARAM dtypes.f32 [0, 358] ParamArg(slot=1, dtype=dtypes.f32)
360 Ops.SHRINK dtypes.f32 [359, 3, 5]
361 Ops.LOAD dtypes.f32 [360]
362 Ops.INDEX dtypes.f32 [361, 3]
363 Ops.INDEX dtypes.f32 [361, 12]
364 Ops.INDEX dtypes.f32 [361, 15]
365 Ops.INDEX dtypes.f32 [361, 18]
366 Ops.SHRINK dtypes.f32 [359, 5, 5]
367 Ops.LOAD dtypes.f32 [366]
368 Ops.INDEX dtypes.f32 [367, 3]
369 Ops.INDEX dtypes.f32 [367, 12]
370 Ops.INDEX dtypes.f32 [367, 15]
371 Ops.INDEX dtypes.f32 [367, 18]
372 Ops.SHRINK dtypes.f32 [359, 27, 5]
373 Ops.LOAD dtypes.f32 [372]
374 Ops.INDEX dtypes.f32 [373, 3]
375 Ops.INDEX dtypes.f32 [373, 12]
376 Ops.INDEX dtypes.f32 [373, 15]
377 Ops.INDEX dtypes.f32 [373, 18]
378 Ops.SHRINK dtypes.f32 [359, 35, 5]
379 Ops.LOAD dtypes.f32 [378]
380 Ops.INDEX dtypes.f32 [379, 3]
381 Ops.INDEX dtypes.f32 [379, 12]
382 Ops.INDEX dtypes.f32 [379, 15]
383 Ops.INDEX dtypes.f32 [379, 18]
384 Ops.STACK dtypes.f32 [362, 363, 364, 365, 368, 369, 370, 371, 374, 375, 376, 377, 380, 381, 382, 383]
385 Ops.CMPLT dtypes.bool [384, 44]
386 Ops.CAST dtypes.i32 [355] dtypes.i32
387 Ops.CAST dtypes.f32 [386] dtypes.f32
388 Ops.CMPEQ dtypes.bool [355, 387]
389 Ops.CMPLT dtypes.bool [355, 44]
390 Ops.NEG dtypes.f32 [355]
391 Ops.WHERE dtypes.f32 [389, 390, 355]
392 Ops.CAST dtypes.i32 [391] dtypes.i32
393 Ops.AND dtypes.i32 [392, 12]
394 Ops.CMPEQ dtypes.bool [393, 3]
395 Ops.NEG dtypes.f32 [384]
396 Ops.WHERE dtypes.f32 [385, 395, 384]
397 Ops.CMPNE dtypes.bool [396, 396]
398 Ops.CMPLT dtypes.bool [396, 90]
399 Ops.FDIV dtypes.f32 [47, 396]
400 Ops.CMPNE dtypes.bool [399, 94]
401 Ops.CMPNE dtypes.bool [396, 44]
402 Ops.CMPNE dtypes.bool [396, 98]
403 Ops.CMPLT dtypes.bool [396, 101]
404 Ops.MUL dtypes.f32 [396, 104]
405 Ops.WHERE dtypes.f32 [403, 404, 396]
406 Ops.BITCAST dtypes.i32 [405] dtypes.i32
407 Ops.CAST dtypes.u32 [406] dtypes.u32
408 Ops.MUL dtypes.f32 [405, 110]
409 Ops.BITCAST dtypes.i32 [408] dtypes.i32
410 Ops.SHR dtypes.i32 [409, 114]
411 Ops.AND dtypes.i32 [410, 117]
412 Ops.ADD dtypes.i32 [411, 120]
413 Ops.CAST dtypes.f32 [412] dtypes.f32
414 Ops.NEG dtypes.f32 [413]
415 Ops.CAST dtypes.i32 [414] dtypes.i32
416 Ops.CAST dtypes.u32 [415] dtypes.u32
417 Ops.SHL dtypes.u32 [416, 126]
418 Ops.CAST dtypes.i32 [417] dtypes.i32
419 Ops.CAST dtypes.u32 [418] dtypes.u32
420 Ops.ADD dtypes.u32 [407, 419]
421 Ops.CAST dtypes.i32 [420] dtypes.i32
422 Ops.BITCAST dtypes.f32 [421] dtypes.f32
423 Ops.ADD dtypes.f32 [422, 134]
424 Ops.MUL dtypes.f32 [137, 423]
425 Ops.MUL dtypes.f32 [424, 423]
426 Ops.SUB dtypes.f32 [423, 425]
427 Ops.BITCAST dtypes.u32 [426] dtypes.u32
428 Ops.AND dtypes.u32 [427, 143]
429 Ops.BITCAST dtypes.f32 [428] dtypes.f32
430 Ops.SUB dtypes.f32 [423, 429]
431 Ops.SUB dtypes.f32 [430, 425]
432 Ops.ADD dtypes.f32 [149, 423]
433 Ops.FDIV dtypes.f32 [47, 432]
434 Ops.MUL dtypes.f32 [423, 433]
435 Ops.MUL dtypes.f32 [434, 434]
436 Ops.MUL dtypes.f32 [155, 435]
437 Ops.ADD dtypes.f32 [436, 158]
438 Ops.MUL dtypes.f32 [437, 435]
439 Ops.ADD dtypes.f32 [438, 162]
440 Ops.MUL dtypes.f32 [439, 435]
441 Ops.ADD dtypes.f32 [440, 166]
442 Ops.MUL dtypes.f32 [435, 441]
443 Ops.ADD dtypes.f32 [425, 442]
444 Ops.MUL dtypes.f32 [434, 443]
445 Ops.ADD dtypes.f32 [431, 444]
446 Ops.ADD dtypes.f32 [445, 429]
447 Ops.MUL dtypes.f32 [446, 174]
448 Ops.MUL dtypes.f32 [445, 177]
449 Ops.ADD dtypes.f32 [447, 448]
450 Ops.ADD dtypes.f32 [413, 181]
451 Ops.WHERE dtypes.f32 [403, 450, 413]
452 Ops.MUL dtypes.f32 [429, 177]
453 Ops.ADD dtypes.f32 [451, 452]
454 Ops.SUB dtypes.f32 [451, 453]
455 Ops.ADD dtypes.f32 [454, 452]
456 Ops.ADD dtypes.f32 [449, 455]
457 Ops.ADD dtypes.f32 [456, 453]
458 Ops.WHERE dtypes.f32 [402, 457, 98]
459 Ops.WHERE dtypes.f32 [401, 458, 94]
460 Ops.WHERE dtypes.f32 [400, 459, 94]
461 Ops.WHERE dtypes.f32 [398, 88, 460]
462 Ops.WHERE dtypes.f32 [397, 88, 461]
463 Ops.MUL dtypes.f32 [462, 355]
464 Ops.CMPNE dtypes.bool [463, 463]
465 Ops.CMPLT dtypes.bool [463, 198]
466 Ops.CMPLT dtypes.bool [463, 201]
467 Ops.CMPEQ dtypes.bool [466, 204]
468 Ops.CMPNE dtypes.bool [463, 98]
469 Ops.CMPNE dtypes.bool [463, 94]
470 Ops.WHERE dtypes.f32 [469, 463, 44]
471 Ops.WHERE dtypes.f32 [464, 44, 470]
472 Ops.WHERE dtypes.f32 [468, 471, 44]
473 Ops.CMPLT dtypes.bool [472, 44]
474 Ops.WHERE dtypes.f32 [473, 215, 137]
475 Ops.ADD dtypes.f32 [472, 474]
476 Ops.CAST dtypes.i32 [475] dtypes.i32
477 Ops.CAST dtypes.f32 [476] dtypes.f32
478 Ops.SUB dtypes.f32 [472, 477]
479 Ops.MUL dtypes.f32 [207, 478]
480 Ops.ADD dtypes.f32 [479, 223]
481 Ops.MUL dtypes.f32 [480, 478]
482 Ops.ADD dtypes.f32 [481, 227]
483 Ops.MUL dtypes.f32 [482, 478]
484 Ops.ADD dtypes.f32 [483, 231]
485 Ops.MUL dtypes.f32 [484, 478]
486 Ops.ADD dtypes.f32 [485, 235]
487 Ops.MUL dtypes.f32 [486, 478]
488 Ops.ADD dtypes.f32 [487, 239]
489 Ops.MUL dtypes.f32 [488, 478]
490 Ops.ADD dtypes.f32 [489, 47]
491 Ops.SHR dtypes.i32 [476, 12]
492 Ops.ADD dtypes.i32 [491, 245]
493 Ops.CAST dtypes.u32 [492] dtypes.u32
494 Ops.SHL dtypes.u32 [493, 126]
495 Ops.CAST dtypes.i32 [494] dtypes.i32
496 Ops.BITCAST dtypes.f32 [495] dtypes.f32
497 Ops.MUL dtypes.f32 [490, 496]
498 Ops.CAST dtypes.u32 [476] dtypes.u32
499 Ops.CAST dtypes.u32 [491] dtypes.u32
500 Ops.SUB dtypes.u32 [498, 499]
501 Ops.CAST dtypes.i32 [500] dtypes.i32
502 Ops.CAST dtypes.u32 [501] dtypes.u32
503 Ops.ADD dtypes.u32 [502, 257]
504 Ops.CAST dtypes.i32 [503] dtypes.i32
505 Ops.CAST dtypes.u32 [504] dtypes.u32
506 Ops.SHL dtypes.u32 [505, 126]
507 Ops.CAST dtypes.i32 [506] dtypes.i32
508 Ops.BITCAST dtypes.f32 [507] dtypes.f32
509 Ops.MUL dtypes.f32 [497, 508]
510 Ops.WHERE dtypes.f32 [467, 98, 509]
511 Ops.WHERE dtypes.f32 [465, 44, 510]
512 Ops.WHERE dtypes.f32 [464, 88, 511]
513 Ops.NEG dtypes.f32 [512]
514 Ops.WHERE dtypes.f32 [394, 512, 513]
515 Ops.CMPEQ dtypes.bool [384, 94]
516 Ops.WHERE dtypes.f32 [515, 512, 88]
517 Ops.WHERE dtypes.f32 [388, 514, 516]
518 Ops.WHERE dtypes.f32 [385, 517, 512]
519 Ops.WHERE dtypes.f32 [356, 47, 518]
520 Ops.INDEX dtypes.f32 [519, 3]
521 Ops.INDEX dtypes.f32 [519, 12]
522 Ops.INDEX dtypes.f32 [519, 15]
523 Ops.INDEX dtypes.f32 [519, 18]
524 Ops.STACK dtypes.f32 [520, 521, 522, 523]
525 Ops.STORE dtypes.void [327, 524]
526 Ops.SHRINK dtypes.f32 [326, 5, 5]
527 Ops.INDEX dtypes.f32 [519, 5]
528 Ops.INDEX dtypes.f32 [519, 284]
529 Ops.INDEX dtypes.f32 [519, 287]
530 Ops.INDEX dtypes.f32 [519, 290]
531 Ops.STACK dtypes.f32 [527, 528, 529, 530]
532 Ops.STORE dtypes.void [526, 531]
533 Ops.SHRINK dtypes.f32 [326, 27, 5]
534 Ops.INDEX dtypes.f32 [519, 27]
535 Ops.INDEX dtypes.f32 [519, 297]
536 Ops.INDEX dtypes.f32 [519, 300]
537 Ops.INDEX dtypes.f32 [519, 303]
538 Ops.STACK dtypes.f32 [534, 535, 536, 537]
539 Ops.STORE dtypes.void [533, 538]
540 Ops.SHRINK dtypes.f32 [326, 35, 5]
541 Ops.INDEX dtypes.f32 [519, 35]
542 Ops.INDEX dtypes.f32 [519, 310]
543 Ops.INDEX dtypes.f32 [519, 313]
544 Ops.INDEX dtypes.f32 [519, 316]
545 Ops.STACK dtypes.f32 [541, 542, 543, 544]
546 Ops.STORE dtypes.void [540, 545]
547 Ops.SINK dtypes.void [525, 525, 525, 525, 532, 532, 532, 532, 539, 539, 539, 539, 546, 546, 546, 546] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=1728, lds=192, mem=192), optimized=True)
548 Ops.LINEAR dtypes.void [321, 322, 323, 2, 3, 324, 325, 14, 15, 328, 329, 0, 4, 5, 330, 331, 332, 337, 338, 26, 27, 343, 344, 34, 35, 349, 350, 11, 12, 357, 358, 359, 360, 361, 366, 367, 372, 373, 378, 379, 326, 327, 333, 334, 335, 17, 18, 336, 339, 340, 341, 342, 345, 346, 347, 348, 351, 352, 353, 354, 355, 43, 44, 356, 46, 47, 362, 363, 364, 365, 368, 369, 370, 371, 374, 375, 376, 377, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 87, 88, 89, 90, 398, 399, 93, 94, 400, 401, 97, 98, 402, 100, 101, 403, 103, 104, 404, 405, 406, 407, 109, 110, 408, 409, 113, 114, 410, 116, 117, 411, 119, 120, 412, 413, 414, 415, 416, 126, 417, 418, 419, 420, 421, 422, 133, 134, 423, 136, 137, 424, 425, 426, 427, 142, 143, 428, 429, 430, 431, 148, 149, 432, 433, 434, 435, 154, 155, 436, 157, 158, 437, 438, 161, 162, 439, 440, 165, 166, 441, 442, 443, 444, 445, 446, 173, 174, 447, 176, 177, 448, 449, 180, 181, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 197, 198, 465, 200, 201, 466, 203, 204, 467, 206, 207, 468, 469, 470, 471, 472, 473, 214, 215, 474, 475, 476, 477, 478, 479, 222, 223, 480, 481, 226, 227, 482, 483, 230, 231, 484, 485, 234, 235, 486, 487, 238, 239, 488, 489, 490, 491, 244, 245, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 257, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 526, 527, 283, 284, 528, 286, 287, 529, 289, 290, 530, 531, 533, 534, 296, 297, 535, 299, 300, 536, 302, 303, 537, 538, 540, 541, 309, 310, 542, 312, 313, 543, 315, 316, 544, 545, 525, 532, 539, 546, 547]
549 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+2));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+1));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 cast0 = (float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]};\n  float16 cast1 = (float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]};\n  int16 alu0 = (cast1<0.0f);\n  int16 cast2 = __builtin_convertvector(cast0, int16);\n  float16 cast3 = __builtin_convertvector(cast2, float16);\n  float16 alu1 = ((cast0<0.0f)?(-cast0):cast0);\n  int16 cast4 = __builtin_convertvector(alu1, int16);\n  float16 alu2 = (alu0?(-cast1):cast1);\n  int16 alu3 = (alu2<1.1754943508222875e-38f);\n  float16 alu4 = (alu3?(alu2*1.8446744073709552e+19f):alu2);\n  unsigned_int16 cast5 = __builtin_convertvector(((int16)((float16)(alu4))), unsigned_int16);\n  float16 cast6 = __builtin_convertvector((((((int16)((float16)((alu4*1.4142135381698608f))))>>23)&255)+-127), float16);\n  int16 cast7 = __builtin_convertvector((-cast6), int16);\n  unsigned_int16 cast8 = __builtin_convertvector(cast7, unsigned_int16);\n  int16 cast9 = __builtin_convertvector((cast8<<23u), int16);\n  unsigned_int16 cast10 = __builtin_convertvector(cast9, unsigned_int16);\n  int16 cast11 = __builtin_convertvector((cast5+cast10), int16);\n  float16 alu5 = (((float16)((int16)(cast11)))+-1.0f);\n  float16 alu6 = (0.5f*alu5*alu5);\n  float16 cast12 = ((float16)((unsigned_int16)((((unsigned_int16)((float16)((alu5-alu6))))&4294963200u))));\n  float16 alu7 = (alu5*(1.0f/(2.0f+alu5)));\n  float16 alu8 = (alu7*alu7);\n  float16 alu9 = (((alu5-cast12)-alu6)+(alu7*(alu6+(alu8*((((((0.24279078841209412f*alu8)+0.2849878668785095f)*alu8)+0.40000972151756287f)*alu8)+0.6666666269302368f)))));\n  float16 alu10 = (alu3?(cast6+-64.0f):cast6);\n  float16 alu11 = (cast12*1.44287109375f);\n  float16 alu12 = (alu10+alu11);\n  float16 alu13 = ((alu2!=((float)(__builtin_inff())))?(((alu9+cast12)*-0.00017605285393074155f)+(alu9*1.44287109375f)+((alu10-alu12)+alu11)+alu12):((float)(__builtin_inff())));\n  float16 alu14 = ((alu2!=0.0f)?alu13:((float)(-__builtin_inff())));\n  float16 alu15 = (((1.0f/alu2)!=((float)(-__builtin_inff())))?alu14:((float)(-__builtin_inff())));\n  float16 alu16 = ((alu2<-0.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu15);\n  float16 alu17 = ((alu2!=alu2)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu16);\n  float16 alu18 = (alu17*cast0);\n  int16 alu19 = (alu18!=alu18);\n  float16 alu20 = ((alu18!=((float)(-__builtin_inff())))?alu18:0.0f);\n  float16 alu21 = (alu19?0.0f:alu20);\n  float16 alu22 = ((alu18!=((float)(__builtin_inff())))?alu21:0.0f);\n  float16 alu23 = ((alu22<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast13 = __builtin_convertvector((alu22+alu23), int16);\n  float16 cast14 = __builtin_convertvector(cast13, float16);\n  float16 alu24 = (alu22-cast14);\n  int16 alu25 = (cast13>>1);\n  unsigned_int16 cast15 = __builtin_convertvector((alu25+127), unsigned_int16);\n  int16 cast16 = __builtin_convertvector((cast15<<23u), int16);\n  unsigned_int16 cast17 = __builtin_convertvector(cast13, unsigned_int16);\n  unsigned_int16 cast18 = __builtin_convertvector(alu25, unsigned_int16);\n  int16 cast19 = __builtin_convertvector((cast17-cast18), int16);\n  unsigned_int16 cast20 = __builtin_convertvector(cast19, unsigned_int16);\n  int16 cast21 = __builtin_convertvector((cast20+127u), int16);\n  unsigned_int16 cast22 = __builtin_convertvector(cast21, unsigned_int16);\n  int16 cast23 = __builtin_convertvector((cast22<<23u), int16);\n  float16 alu26 = ((~((alu18<128.0f)^0))?((float)(__builtin_inff())):(((((((((((((0.00015359208919107914f*alu24)+0.0013392627006396651f)*alu24)+0.009618384763598442f)*alu24)+0.055503472685813904f)*alu24)+0.24022644758224487f)*alu24)+0.6931471824645996f)*alu24)+1.0f)*((float16)((int16)(cast16)))*((float16)((int16)(cast23)))));\n  float16 alu27 = ((alu18<-150.0f)?0.0f:alu26);\n  float16 alu28 = (alu19?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu27);\n  float16 alu29 = (((cast4&1)==0)?alu28:(-alu28));\n  float16 alu30 = ((cast1==((float)(-__builtin_inff())))?alu28:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu31 = ((cast0==cast3)?alu29:alu30);\n  float16 alu32 = (alu0?alu31:alu28);\n  float16 alu33 = ((cast0==0.0f)?1.0f:alu32);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu33, alu33, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu33, alu33, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu33, alu33, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu33, alu33, 12, 13, 14, 15));\n}\n"
550 Ops.PROGRAM dtypes.void [547, 548, 549] ProgramInfo(params=(%1, %48, %7), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
551 Ops.SINK dtypes.void [320, 550]

