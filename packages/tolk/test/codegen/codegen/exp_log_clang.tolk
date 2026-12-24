# tolk D126 D141 D151 D743 golden=0454f85f28212524ceb860e134fef2ef
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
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
43 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.MUL dtypes.f32 [42, 44]
46 Ops.CMPNE dtypes.bool [45, 45]
47 Ops.CONST dtypes.weakfloat [] nan
48 Ops.CAST dtypes.f32 [47] dtypes.f32
49 Ops.CONST dtypes.weakfloat [] -150.0
50 Ops.CAST dtypes.f32 [49] dtypes.f32
51 Ops.CMPLT dtypes.bool [45, 50]
52 Ops.CONST dtypes.weakfloat [] 0.0
53 Ops.CAST dtypes.f32 [52] dtypes.f32
54 Ops.CONST dtypes.weakfloat [] 128.0
55 Ops.CAST dtypes.f32 [54] dtypes.f32
56 Ops.CMPLT dtypes.bool [45, 55]
57 Ops.CONST dtypes.bool [] False
58 Ops.CAST dtypes.bool [57] dtypes.bool
59 Ops.CMPEQ dtypes.bool [56, 58]
60 Ops.CONST dtypes.weakfloat [] inf
61 Ops.CAST dtypes.f32 [60] dtypes.f32
62 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
63 Ops.CAST dtypes.f32 [62] dtypes.f32
64 Ops.CMPNE dtypes.bool [45, 61]
65 Ops.CONST dtypes.weakfloat [] -inf
66 Ops.CAST dtypes.f32 [65] dtypes.f32
67 Ops.CMPNE dtypes.bool [45, 66]
68 Ops.WHERE dtypes.f32 [67, 45, 53]
69 Ops.WHERE dtypes.f32 [46, 53, 68]
70 Ops.WHERE dtypes.f32 [64, 69, 53]
71 Ops.CMPLT dtypes.bool [70, 53]
72 Ops.CONST dtypes.weakfloat [] -0.5
73 Ops.CAST dtypes.f32 [72] dtypes.f32
74 Ops.CONST dtypes.weakfloat [] 0.5
75 Ops.CAST dtypes.f32 [74] dtypes.f32
76 Ops.WHERE dtypes.f32 [71, 73, 75]
77 Ops.ADD dtypes.f32 [70, 76]
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.CAST dtypes.f32 [78] dtypes.f32
80 Ops.SUB dtypes.f32 [70, 79]
81 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
82 Ops.CAST dtypes.f32 [81] dtypes.f32
83 Ops.MULACC dtypes.f32 [63, 80, 82]
84 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
85 Ops.CAST dtypes.f32 [84] dtypes.f32
86 Ops.MULACC dtypes.f32 [83, 80, 85]
87 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
88 Ops.CAST dtypes.f32 [87] dtypes.f32
89 Ops.MULACC dtypes.f32 [86, 80, 88]
90 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
91 Ops.CAST dtypes.f32 [90] dtypes.f32
92 Ops.MULACC dtypes.f32 [89, 80, 91]
93 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
94 Ops.CAST dtypes.f32 [93] dtypes.f32
95 Ops.MULACC dtypes.f32 [92, 80, 94]
96 Ops.CONST dtypes.weakfloat [] 1.0
97 Ops.CAST dtypes.f32 [96] dtypes.f32
98 Ops.MULACC dtypes.f32 [95, 80, 97]
99 Ops.SHR dtypes.i32 [78, 12]
100 Ops.CONST dtypes.weakint [] 127
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.ADD dtypes.i32 [99, 101]
103 Ops.CAST dtypes.u32 [102] dtypes.u32
104 Ops.CONST dtypes.weakint [] 23
105 Ops.CAST dtypes.u32 [104] dtypes.u32
106 Ops.SHL dtypes.u32 [103, 105]
107 Ops.CAST dtypes.i32 [106] dtypes.i32
108 Ops.BITCAST dtypes.f32 [107] dtypes.f32
109 Ops.MUL dtypes.f32 [98, 108]
110 Ops.CAST dtypes.u32 [78] dtypes.u32
111 Ops.CAST dtypes.u32 [99] dtypes.u32
112 Ops.SUB dtypes.u32 [110, 111]
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.CAST dtypes.u32 [113] dtypes.u32
115 Ops.CAST dtypes.u32 [100] dtypes.u32
116 Ops.ADD dtypes.u32 [114, 115]
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.CAST dtypes.u32 [117] dtypes.u32
119 Ops.SHL dtypes.u32 [118, 105]
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.BITCAST dtypes.f32 [120] dtypes.f32
122 Ops.MUL dtypes.f32 [109, 121]
123 Ops.WHERE dtypes.f32 [59, 61, 122]
124 Ops.WHERE dtypes.f32 [51, 53, 123]
125 Ops.WHERE dtypes.f32 [46, 48, 124]
126 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
127 Ops.SHRINK dtypes.f32 [126, 3, 5]
128 Ops.LOAD dtypes.f32 [127]
129 Ops.INDEX dtypes.f32 [128, 3]
130 Ops.INDEX dtypes.f32 [128, 12]
131 Ops.INDEX dtypes.f32 [128, 15]
132 Ops.INDEX dtypes.f32 [128, 18]
133 Ops.SHRINK dtypes.f32 [126, 5, 5]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.INDEX dtypes.f32 [134, 3]
136 Ops.INDEX dtypes.f32 [134, 12]
137 Ops.INDEX dtypes.f32 [134, 15]
138 Ops.INDEX dtypes.f32 [134, 18]
139 Ops.SHRINK dtypes.f32 [126, 27, 5]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.INDEX dtypes.f32 [140, 3]
142 Ops.INDEX dtypes.f32 [140, 12]
143 Ops.INDEX dtypes.f32 [140, 15]
144 Ops.INDEX dtypes.f32 [140, 18]
145 Ops.SHRINK dtypes.f32 [126, 35, 5]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.INDEX dtypes.f32 [146, 3]
148 Ops.INDEX dtypes.f32 [146, 12]
149 Ops.INDEX dtypes.f32 [146, 15]
150 Ops.INDEX dtypes.f32 [146, 18]
151 Ops.STACK dtypes.f32 [129, 130, 131, 132, 135, 136, 137, 138, 141, 142, 143, 144, 147, 148, 149, 150]
152 Ops.CMPNE dtypes.bool [151, 151]
153 Ops.CONST dtypes.weakfloat [] -0.0
154 Ops.CAST dtypes.f32 [153] dtypes.f32
155 Ops.CMPLT dtypes.bool [151, 154]
156 Ops.FDIV dtypes.f32 [97, 151]
157 Ops.CMPNE dtypes.bool [156, 66]
158 Ops.CMPNE dtypes.bool [151, 53]
159 Ops.CMPNE dtypes.bool [151, 61]
160 Ops.CONST dtypes.weakfloat [] 1.1754943508222875e-38
161 Ops.CAST dtypes.f32 [160] dtypes.f32
162 Ops.CMPLT dtypes.bool [151, 161]
163 Ops.CONST dtypes.weakfloat [] 1.8446744073709552e+19
164 Ops.CAST dtypes.f32 [163] dtypes.f32
165 Ops.MUL dtypes.f32 [151, 164]
166 Ops.WHERE dtypes.f32 [162, 165, 151]
167 Ops.BITCAST dtypes.i32 [166] dtypes.i32
168 Ops.CAST dtypes.u32 [167] dtypes.u32
169 Ops.CONST dtypes.weakfloat [] 1.4142135381698608
170 Ops.CAST dtypes.f32 [169] dtypes.f32
171 Ops.MUL dtypes.f32 [166, 170]
172 Ops.BITCAST dtypes.i32 [171] dtypes.i32
173 Ops.CAST dtypes.i32 [104] dtypes.i32
174 Ops.SHR dtypes.i32 [172, 173]
175 Ops.CONST dtypes.weakint [] 255
176 Ops.CAST dtypes.i32 [175] dtypes.i32
177 Ops.AND dtypes.i32 [174, 176]
178 Ops.CONST dtypes.weakint [] -127
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.ADD dtypes.i32 [177, 179]
181 Ops.CAST dtypes.f32 [180] dtypes.f32
182 Ops.NEG dtypes.f32 [181]
183 Ops.CAST dtypes.i32 [182] dtypes.i32
184 Ops.CAST dtypes.u32 [183] dtypes.u32
185 Ops.SHL dtypes.u32 [184, 105]
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.CAST dtypes.u32 [186] dtypes.u32
188 Ops.ADD dtypes.u32 [168, 187]
189 Ops.CAST dtypes.i32 [188] dtypes.i32
190 Ops.BITCAST dtypes.f32 [189] dtypes.f32
191 Ops.CONST dtypes.weakfloat [] -1.0
192 Ops.CAST dtypes.f32 [191] dtypes.f32
193 Ops.ADD dtypes.f32 [190, 192]
194 Ops.MUL dtypes.f32 [75, 193]
195 Ops.MUL dtypes.f32 [194, 193]
196 Ops.SUB dtypes.f32 [193, 195]
197 Ops.BITCAST dtypes.u32 [196] dtypes.u32
198 Ops.CONST dtypes.weakint [] 4294963200
199 Ops.CAST dtypes.u32 [198] dtypes.u32
200 Ops.AND dtypes.u32 [197, 199]
201 Ops.BITCAST dtypes.f32 [200] dtypes.f32
202 Ops.SUB dtypes.f32 [193, 201]
203 Ops.SUB dtypes.f32 [202, 195]
204 Ops.CONST dtypes.weakfloat [] 2.0
205 Ops.CAST dtypes.f32 [204] dtypes.f32
206 Ops.ADD dtypes.f32 [205, 193]
207 Ops.FDIV dtypes.f32 [97, 206]
208 Ops.MUL dtypes.f32 [193, 207]
209 Ops.MUL dtypes.f32 [208, 208]
210 Ops.CONST dtypes.weakfloat [] 0.24279078841209412
211 Ops.CAST dtypes.f32 [210] dtypes.f32
212 Ops.MUL dtypes.f32 [211, 209]
213 Ops.CONST dtypes.weakfloat [] 0.2849878668785095
214 Ops.CAST dtypes.f32 [213] dtypes.f32
215 Ops.ADD dtypes.f32 [212, 214]
216 Ops.MUL dtypes.f32 [215, 209]
217 Ops.CONST dtypes.weakfloat [] 0.40000972151756287
218 Ops.CAST dtypes.f32 [217] dtypes.f32
219 Ops.ADD dtypes.f32 [216, 218]
220 Ops.MUL dtypes.f32 [219, 209]
221 Ops.CONST dtypes.weakfloat [] 0.6666666269302368
222 Ops.CAST dtypes.f32 [221] dtypes.f32
223 Ops.ADD dtypes.f32 [220, 222]
224 Ops.MUL dtypes.f32 [209, 223]
225 Ops.ADD dtypes.f32 [195, 224]
226 Ops.MUL dtypes.f32 [208, 225]
227 Ops.ADD dtypes.f32 [203, 226]
228 Ops.ADD dtypes.f32 [227, 201]
229 Ops.CONST dtypes.weakfloat [] -0.00017605285393074155
230 Ops.CAST dtypes.f32 [229] dtypes.f32
231 Ops.MUL dtypes.f32 [228, 230]
232 Ops.CONST dtypes.weakfloat [] 1.44287109375
233 Ops.CAST dtypes.f32 [232] dtypes.f32
234 Ops.MUL dtypes.f32 [227, 233]
235 Ops.ADD dtypes.f32 [231, 234]
236 Ops.CONST dtypes.weakfloat [] -64.0
237 Ops.CAST dtypes.f32 [236] dtypes.f32
238 Ops.ADD dtypes.f32 [181, 237]
239 Ops.WHERE dtypes.f32 [162, 238, 181]
240 Ops.MUL dtypes.f32 [201, 233]
241 Ops.ADD dtypes.f32 [239, 240]
242 Ops.SUB dtypes.f32 [239, 241]
243 Ops.ADD dtypes.f32 [242, 240]
244 Ops.ADD dtypes.f32 [235, 243]
245 Ops.ADD dtypes.f32 [244, 241]
246 Ops.WHERE dtypes.f32 [159, 245, 61]
247 Ops.WHERE dtypes.f32 [158, 246, 66]
248 Ops.WHERE dtypes.f32 [157, 247, 66]
249 Ops.WHERE dtypes.f32 [155, 48, 248]
250 Ops.WHERE dtypes.f32 [152, 48, 249]
251 Ops.MUL dtypes.f32 [250, 94]
252 Ops.ADD dtypes.f32 [125, 251]
253 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
254 Ops.SHRINK dtypes.f32 [253, 3, 5]
255 Ops.LOAD dtypes.f32 [254]
256 Ops.INDEX dtypes.f32 [255, 3]
257 Ops.INDEX dtypes.f32 [255, 12]
258 Ops.INDEX dtypes.f32 [255, 15]
259 Ops.INDEX dtypes.f32 [255, 18]
260 Ops.SHRINK dtypes.f32 [253, 5, 5]
261 Ops.LOAD dtypes.f32 [260]
262 Ops.INDEX dtypes.f32 [261, 3]
263 Ops.INDEX dtypes.f32 [261, 12]
264 Ops.INDEX dtypes.f32 [261, 15]
265 Ops.INDEX dtypes.f32 [261, 18]
266 Ops.SHRINK dtypes.f32 [253, 27, 5]
267 Ops.LOAD dtypes.f32 [266]
268 Ops.INDEX dtypes.f32 [267, 3]
269 Ops.INDEX dtypes.f32 [267, 12]
270 Ops.INDEX dtypes.f32 [267, 15]
271 Ops.INDEX dtypes.f32 [267, 18]
272 Ops.SHRINK dtypes.f32 [253, 35, 5]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.INDEX dtypes.f32 [273, 3]
275 Ops.INDEX dtypes.f32 [273, 12]
276 Ops.INDEX dtypes.f32 [273, 15]
277 Ops.INDEX dtypes.f32 [273, 18]
278 Ops.STACK dtypes.f32 [256, 257, 258, 259, 262, 263, 264, 265, 268, 269, 270, 271, 274, 275, 276, 277]
279 Ops.CMPNE dtypes.bool [278, 61]
280 Ops.CMPNE dtypes.bool [278, 278]
281 Ops.CMPNE dtypes.bool [278, 66]
282 Ops.WHERE dtypes.f32 [281, 278, 53]
283 Ops.WHERE dtypes.f32 [280, 53, 282]
284 Ops.WHERE dtypes.f32 [279, 283, 53]
285 Ops.CMPNE dtypes.bool [284, 53]
286 Ops.CMPLT dtypes.bool [284, 53]
287 Ops.WHERE dtypes.f32 [286, 192, 97]
288 Ops.MUL dtypes.f32 [284, 287]
289 Ops.CONST dtypes.weakfloat [] 30.0
290 Ops.CAST dtypes.f32 [289] dtypes.f32
291 Ops.CMPLT dtypes.bool [288, 290]
292 Ops.CONST dtypes.weakfloat [] 0.6366197466850281
293 Ops.CAST dtypes.f32 [292] dtypes.f32
294 Ops.MUL dtypes.f32 [288, 293]
295 Ops.CMPLT dtypes.bool [294, 53]
296 Ops.WHERE dtypes.f32 [295, 73, 75]
297 Ops.ADD dtypes.f32 [294, 296]
298 Ops.CAST dtypes.i32 [297] dtypes.i32
299 Ops.BITCAST dtypes.u32 [288] dtypes.u32
300 Ops.CONST dtypes.weakint [] 2155872255
301 Ops.CAST dtypes.u32 [300] dtypes.u32
302 Ops.AND dtypes.u32 [299, 301]
303 Ops.CONST dtypes.weakint [] 1056964608
304 Ops.CAST dtypes.u32 [303] dtypes.u32
305 Ops.OR dtypes.u32 [302, 304]
306 Ops.BITCAST dtypes.f32 [305] dtypes.f32
307 Ops.CONST dtypes.weakfloat [] 16777216.0
308 Ops.CAST dtypes.f32 [307] dtypes.f32
309 Ops.MUL dtypes.f32 [306, 308]
310 Ops.CAST dtypes.u64 [309] dtypes.u64
311 Ops.CONST dtypes.weakint [] 4294967295
312 Ops.CAST dtypes.u64 [311] dtypes.u64
313 Ops.AND dtypes.u64 [310, 312]
314 Ops.SHR dtypes.u32 [299, 105]
315 Ops.CAST dtypes.u32 [175] dtypes.u32
316 Ops.AND dtypes.u32 [314, 315]
317 Ops.CONST dtypes.weakint [] 4294967170
318 Ops.CAST dtypes.u32 [317] dtypes.u32
319 Ops.ADD dtypes.u32 [316, 318]
320 Ops.CAST dtypes.i32 [319] dtypes.i32
321 Ops.CAST dtypes.u32 [320] dtypes.u32
322 Ops.CONST dtypes.weakint [] 104
323 Ops.CAST dtypes.u32 [322] dtypes.u32
324 Ops.ADD dtypes.u32 [321, 323]
325 Ops.CAST dtypes.i32 [324] dtypes.i32
326 Ops.CMPLT dtypes.bool [325, 3]
327 Ops.WHERE dtypes.i32 [326, 3, 325]
328 Ops.CONST dtypes.weakint [] 5
329 Ops.CAST dtypes.i32 [328] dtypes.i32
330 Ops.SHR dtypes.i32 [327, 329]
331 Ops.AND dtypes.i32 [330, 12]
332 Ops.CMPNE dtypes.bool [331, 3]
333 Ops.AND dtypes.i32 [330, 15]
334 Ops.CMPNE dtypes.bool [333, 3]
335 Ops.AND dtypes.i32 [330, 5]
336 Ops.CMPNE dtypes.bool [335, 3]
337 Ops.CONST dtypes.weakint [] 2102212464
338 Ops.CAST dtypes.u64 [337] dtypes.u64
339 Ops.CAST dtypes.u64 [2] dtypes.u64
340 Ops.WHERE dtypes.u64 [336, 338, 339]
341 Ops.CONST dtypes.weakint [] 2475754826
342 Ops.CAST dtypes.u64 [341] dtypes.u64
343 Ops.WHERE dtypes.u64 [336, 342, 339]
344 Ops.WHERE dtypes.u64 [334, 340, 343]
345 Ops.CONST dtypes.weakint [] 2131351028
346 Ops.CAST dtypes.u64 [345] dtypes.u64
347 Ops.WHERE dtypes.u64 [336, 346, 339]
348 Ops.CONST dtypes.weakint [] 683565275
349 Ops.CAST dtypes.u64 [348] dtypes.u64
350 Ops.WHERE dtypes.u64 [336, 349, 339]
351 Ops.WHERE dtypes.u64 [334, 347, 350]
352 Ops.WHERE dtypes.u64 [332, 344, 351]
353 Ops.CONST dtypes.weakint [] 31
354 Ops.CAST dtypes.i32 [353] dtypes.i32
355 Ops.AND dtypes.i32 [327, 354]
356 Ops.CAST dtypes.u64 [355] dtypes.u64
357 Ops.SHL dtypes.u64 [352, 356]
358 Ops.CONST dtypes.weakint [] 920167782
359 Ops.CAST dtypes.u64 [358] dtypes.u64
360 Ops.WHERE dtypes.u64 [336, 359, 349]
361 Ops.WHERE dtypes.u64 [334, 360, 347]
362 Ops.WHERE dtypes.u64 [332, 361, 344]
363 Ops.CONST dtypes.weakint [] 32
364 Ops.CAST dtypes.u64 [363] dtypes.u64
365 Ops.SUB dtypes.u64 [364, 356]
366 Ops.SHR dtypes.u64 [362, 365]
367 Ops.OR dtypes.u64 [357, 366]
368 Ops.AND dtypes.u64 [367, 312]
369 Ops.MUL dtypes.u64 [313, 368]
370 Ops.AND dtypes.u64 [369, 312]
371 Ops.SHL dtypes.u64 [362, 356]
372 Ops.CONST dtypes.weakint [] 1326507024
373 Ops.CAST dtypes.u64 [372] dtypes.u64
374 Ops.WHERE dtypes.u64 [336, 373, 342]
375 Ops.WHERE dtypes.u64 [334, 374, 340]
376 Ops.WHERE dtypes.u64 [332, 375, 361]
377 Ops.SHR dtypes.u64 [376, 365]
378 Ops.OR dtypes.u64 [371, 377]
379 Ops.AND dtypes.u64 [378, 312]
380 Ops.MUL dtypes.u64 [313, 379]
381 Ops.SHR dtypes.u64 [380, 364]
382 Ops.ADD dtypes.u64 [370, 381]
383 Ops.AND dtypes.u64 [380, 312]
384 Ops.SHL dtypes.u64 [376, 356]
385 Ops.CONST dtypes.weakint [] 2140428522
386 Ops.CAST dtypes.u64 [385] dtypes.u64
387 Ops.WHERE dtypes.u64 [336, 386, 346]
388 Ops.WHERE dtypes.u64 [334, 387, 360]
389 Ops.WHERE dtypes.u64 [332, 388, 375]
390 Ops.SHR dtypes.u64 [389, 365]
391 Ops.OR dtypes.u64 [384, 390]
392 Ops.AND dtypes.u64 [391, 312]
393 Ops.MUL dtypes.u64 [313, 392]
394 Ops.SHR dtypes.u64 [393, 364]
395 Ops.ADD dtypes.u64 [383, 394]
396 Ops.AND dtypes.u64 [393, 312]
397 Ops.SHL dtypes.u64 [389, 356]
398 Ops.CONST dtypes.weakint [] 4155437400
399 Ops.CAST dtypes.u64 [398] dtypes.u64
400 Ops.WHERE dtypes.u64 [336, 399, 338]
401 Ops.WHERE dtypes.u64 [334, 400, 374]
402 Ops.WHERE dtypes.u64 [332, 401, 388]
403 Ops.SHR dtypes.u64 [402, 365]
404 Ops.OR dtypes.u64 [397, 403]
405 Ops.AND dtypes.u64 [404, 312]
406 Ops.MUL dtypes.u64 [313, 405]
407 Ops.SHR dtypes.u64 [406, 364]
408 Ops.ADD dtypes.u64 [396, 407]
409 Ops.AND dtypes.u64 [406, 312]
410 Ops.SHL dtypes.u64 [402, 356]
411 Ops.CONST dtypes.weakint [] 1841896334
412 Ops.CAST dtypes.u64 [411] dtypes.u64
413 Ops.WHERE dtypes.u64 [336, 412, 359]
414 Ops.WHERE dtypes.u64 [334, 413, 387]
415 Ops.WHERE dtypes.u64 [332, 414, 401]
416 Ops.SHR dtypes.u64 [415, 365]
417 Ops.OR dtypes.u64 [410, 416]
418 Ops.AND dtypes.u64 [417, 312]
419 Ops.MUL dtypes.u64 [313, 418]
420 Ops.SHR dtypes.u64 [419, 364]
421 Ops.ADD dtypes.u64 [409, 420]
422 Ops.AND dtypes.u64 [419, 312]
423 Ops.SHL dtypes.u64 [415, 356]
424 Ops.CONST dtypes.weakint [] 2425582776
425 Ops.CAST dtypes.u64 [424] dtypes.u64
426 Ops.WHERE dtypes.u64 [336, 425, 373]
427 Ops.WHERE dtypes.u64 [334, 426, 400]
428 Ops.WHERE dtypes.u64 [332, 427, 414]
429 Ops.SHR dtypes.u64 [428, 365]
430 Ops.OR dtypes.u64 [423, 429]
431 Ops.AND dtypes.u64 [430, 312]
432 Ops.MUL dtypes.u64 [313, 431]
433 Ops.SHR dtypes.u64 [432, 364]
434 Ops.ADD dtypes.u64 [422, 433]
435 Ops.AND dtypes.u64 [432, 312]
436 Ops.SHL dtypes.u64 [428, 356]
437 Ops.CONST dtypes.weakint [] 26364858
438 Ops.CAST dtypes.u64 [437] dtypes.u64
439 Ops.WHERE dtypes.u64 [336, 438, 386]
440 Ops.WHERE dtypes.u64 [334, 439, 413]
441 Ops.WHERE dtypes.u64 [332, 440, 427]
442 Ops.SHR dtypes.u64 [441, 365]
443 Ops.OR dtypes.u64 [436, 442]
444 Ops.AND dtypes.u64 [443, 312]
445 Ops.MUL dtypes.u64 [313, 444]
446 Ops.SHR dtypes.u64 [445, 364]
447 Ops.ADD dtypes.u64 [435, 446]
448 Ops.ADD dtypes.u64 [447, 339]
449 Ops.SHR dtypes.u64 [448, 364]
450 Ops.ADD dtypes.u64 [434, 449]
451 Ops.SHR dtypes.u64 [450, 364]
452 Ops.ADD dtypes.u64 [421, 451]
453 Ops.SHR dtypes.u64 [452, 364]
454 Ops.ADD dtypes.u64 [408, 453]
455 Ops.SHR dtypes.u64 [454, 364]
456 Ops.ADD dtypes.u64 [395, 455]
457 Ops.SHR dtypes.u64 [456, 364]
458 Ops.ADD dtypes.u64 [382, 457]
459 Ops.SHL dtypes.u64 [458, 364]
460 Ops.AND dtypes.u64 [456, 312]
461 Ops.OR dtypes.u64 [459, 460]
462 Ops.CONST dtypes.weakint [] 62
463 Ops.CAST dtypes.u64 [462] dtypes.u64
464 Ops.SHR dtypes.u64 [461, 463]
465 Ops.CONST dtypes.weakint [] 61
466 Ops.CAST dtypes.u64 [465] dtypes.u64
467 Ops.SHR dtypes.u64 [461, 466]
468 Ops.CAST dtypes.u64 [11] dtypes.u64
469 Ops.AND dtypes.u64 [467, 468]
470 Ops.ADD dtypes.u64 [464, 469]
471 Ops.CAST dtypes.i32 [470] dtypes.i32
472 Ops.WHERE dtypes.i32 [291, 298, 471]
473 Ops.AND dtypes.i32 [472, 15]
474 Ops.CMPNE dtypes.bool [473, 3]
475 Ops.AND dtypes.i32 [472, 12]
476 Ops.CMPNE dtypes.bool [475, 3]
477 Ops.CAST dtypes.f32 [298] dtypes.f32
478 Ops.CONST dtypes.weakfloat [] -0.00048351287841796875
479 Ops.CAST dtypes.f32 [478] dtypes.f32
480 Ops.MUL dtypes.f32 [477, 479]
481 Ops.CONST dtypes.weakfloat [] -1.5703125
482 Ops.CAST dtypes.f32 [481] dtypes.f32
483 Ops.MUL dtypes.f32 [477, 482]
484 Ops.ADD dtypes.f32 [483, 288]
485 Ops.ADD dtypes.f32 [480, 484]
486 Ops.CONST dtypes.weakfloat [] -3.1385570764541626e-07
487 Ops.CAST dtypes.f32 [486] dtypes.f32
488 Ops.MUL dtypes.f32 [477, 487]
489 Ops.ADD dtypes.f32 [485, 488]
490 Ops.SUB dtypes.f32 [489, 485]
491 Ops.SUB dtypes.f32 [488, 490]
492 Ops.CONST dtypes.weakfloat [] -6.07710062827671e-11
493 Ops.CAST dtypes.f32 [492] dtypes.f32
494 Ops.MUL dtypes.f32 [477, 493]
495 Ops.ADD dtypes.f32 [491, 494]
496 Ops.ADD dtypes.f32 [489, 495]
497 Ops.CONST dtypes.weakint [] 4611686018427387903
498 Ops.CAST dtypes.u64 [497] dtypes.u64
499 Ops.AND dtypes.u64 [461, 498]
500 Ops.CAST dtypes.i64 [499] dtypes.i64
501 Ops.CAST dtypes.i64 [469] dtypes.i64
502 Ops.CAST dtypes.i64 [462] dtypes.i64
503 Ops.SHL dtypes.i64 [501, 502]
504 Ops.SUB dtypes.i64 [500, 503]
505 Ops.CONST dtypes.weakint [] 42
506 Ops.CAST dtypes.i64 [505] dtypes.i64
507 Ops.SHR dtypes.i64 [504, 506]
508 Ops.CAST dtypes.f32 [507] dtypes.f32
509 Ops.CONST dtypes.weakfloat [] 4398046511104.0
510 Ops.CAST dtypes.f32 [509] dtypes.f32
511 Ops.MUL dtypes.f32 [508, 510]
512 Ops.CONST dtypes.weakint [] 21
513 Ops.CAST dtypes.i64 [512] dtypes.i64
514 Ops.SHR dtypes.i64 [504, 513]
515 Ops.CONST dtypes.weakint [] 2097151
516 Ops.CAST dtypes.i64 [515] dtypes.i64
517 Ops.AND dtypes.i64 [514, 516]
518 Ops.CAST dtypes.f32 [517] dtypes.f32
519 Ops.CONST dtypes.weakfloat [] 2097152.0
520 Ops.CAST dtypes.f32 [519] dtypes.f32
521 Ops.MUL dtypes.f32 [518, 520]
522 Ops.ADD dtypes.f32 [511, 521]
523 Ops.AND dtypes.i64 [504, 516]
524 Ops.CAST dtypes.f32 [523] dtypes.f32
525 Ops.ADD dtypes.f32 [522, 524]
526 Ops.SHL dtypes.u64 [454, 364]
527 Ops.AND dtypes.u64 [452, 312]
528 Ops.OR dtypes.u64 [526, 527]
529 Ops.CONST dtypes.weakint [] 43
530 Ops.CAST dtypes.u64 [529] dtypes.u64
531 Ops.SHR dtypes.u64 [528, 530]
532 Ops.CAST dtypes.f32 [531] dtypes.f32
533 Ops.CONST dtypes.weakfloat [] 1.1368683772161603e-13
534 Ops.CAST dtypes.f32 [533] dtypes.f32
535 Ops.MUL dtypes.f32 [532, 534]
536 Ops.ADD dtypes.f32 [525, 535]
537 Ops.CONST dtypes.weakfloat [] 3.4061216748705226e-19
538 Ops.CAST dtypes.f32 [537] dtypes.f32
539 Ops.MUL dtypes.f32 [536, 538]
540 Ops.CONST dtypes.weakfloat [] 4097.0
541 Ops.CAST dtypes.f32 [540] dtypes.f32
542 Ops.MUL dtypes.f32 [536, 541]
543 Ops.SUB dtypes.f32 [542, 536]
544 Ops.SUB dtypes.f32 [542, 543]
545 Ops.CONST dtypes.weakfloat [] 3.406131239146355e-19
546 Ops.CAST dtypes.f32 [545] dtypes.f32
547 Ops.MUL dtypes.f32 [544, 546]
548 Ops.SUB dtypes.f32 [547, 539]
549 Ops.CONST dtypes.weakfloat [] -9.564275832644382e-25
550 Ops.CAST dtypes.f32 [549] dtypes.f32
551 Ops.MUL dtypes.f32 [544, 550]
552 Ops.ADD dtypes.f32 [548, 551]
553 Ops.SUB dtypes.f32 [536, 544]
554 Ops.MUL dtypes.f32 [553, 546]
555 Ops.ADD dtypes.f32 [552, 554]
556 Ops.MUL dtypes.f32 [553, 550]
557 Ops.ADD dtypes.f32 [555, 556]
558 Ops.CONST dtypes.weakfloat [] -9.478396428567739e-27
559 Ops.CAST dtypes.f32 [558] dtypes.f32
560 Ops.MUL dtypes.f32 [536, 559]
561 Ops.ADD dtypes.f32 [557, 560]
562 Ops.SUB dtypes.f32 [522, 511]
563 Ops.SUB dtypes.f32 [521, 562]
564 Ops.ADD dtypes.f32 [53, 563]
565 Ops.SUB dtypes.f32 [525, 522]
566 Ops.SUB dtypes.f32 [524, 565]
567 Ops.ADD dtypes.f32 [564, 566]
568 Ops.SUB dtypes.f32 [536, 525]
569 Ops.SUB dtypes.f32 [535, 568]
570 Ops.ADD dtypes.f32 [567, 569]
571 Ops.MUL dtypes.f32 [570, 538]
572 Ops.ADD dtypes.f32 [561, 571]
573 Ops.ADD dtypes.f32 [539, 572]
574 Ops.WHERE dtypes.f32 [291, 496, 573]
575 Ops.MUL dtypes.f32 [574, 574]
576 Ops.MUL dtypes.f32 [75, 575]
577 Ops.SUB dtypes.f32 [97, 576]
578 Ops.SUB dtypes.f32 [97, 577]
579 Ops.SUB dtypes.f32 [578, 576]
580 Ops.MUL dtypes.f32 [575, 575]
581 Ops.CONST dtypes.weakfloat [] -2.7557314297155244e-07
582 Ops.CAST dtypes.f32 [581] dtypes.f32
583 Ops.MUL dtypes.f32 [582, 575]
584 Ops.CONST dtypes.weakfloat [] 2.4801587642286904e-05
585 Ops.CAST dtypes.f32 [584] dtypes.f32
586 Ops.ADD dtypes.f32 [583, 585]
587 Ops.MUL dtypes.f32 [586, 575]
588 Ops.CONST dtypes.weakfloat [] -0.0013888889225199819
589 Ops.CAST dtypes.f32 [588] dtypes.f32
590 Ops.ADD dtypes.f32 [587, 589]
591 Ops.MUL dtypes.f32 [590, 575]
592 Ops.CONST dtypes.weakfloat [] 0.0416666679084301
593 Ops.CAST dtypes.f32 [592] dtypes.f32
594 Ops.ADD dtypes.f32 [591, 593]
595 Ops.MUL dtypes.f32 [580, 594]
596 Ops.SUB dtypes.f32 [496, 489]
597 Ops.SUB dtypes.f32 [495, 596]
598 Ops.SUB dtypes.f32 [573, 539]
599 Ops.SUB dtypes.f32 [572, 598]
600 Ops.WHERE dtypes.f32 [291, 597, 599]
601 Ops.MUL dtypes.f32 [574, 600]
602 Ops.SUB dtypes.f32 [595, 601]
603 Ops.ADD dtypes.f32 [579, 602]
604 Ops.ADD dtypes.f32 [577, 603]
605 Ops.MUL dtypes.f32 [75, 600]
606 Ops.MUL dtypes.f32 [575, 574]
607 Ops.CONST dtypes.weakfloat [] 2.7557314297155244e-06
608 Ops.CAST dtypes.f32 [607] dtypes.f32
609 Ops.MUL dtypes.f32 [608, 575]
610 Ops.CONST dtypes.weakfloat [] -0.00019841270113829523
611 Ops.CAST dtypes.f32 [610] dtypes.f32
612 Ops.ADD dtypes.f32 [609, 611]
613 Ops.MUL dtypes.f32 [612, 575]
614 Ops.CONST dtypes.weakfloat [] 0.008333333767950535
615 Ops.CAST dtypes.f32 [614] dtypes.f32
616 Ops.ADD dtypes.f32 [613, 615]
617 Ops.MUL dtypes.f32 [606, 616]
618 Ops.SUB dtypes.f32 [605, 617]
619 Ops.MUL dtypes.f32 [575, 618]
620 Ops.SUB dtypes.f32 [619, 600]
621 Ops.CONST dtypes.weakfloat [] -0.1666666716337204
622 Ops.CAST dtypes.f32 [621] dtypes.f32
623 Ops.MUL dtypes.f32 [606, 622]
624 Ops.SUB dtypes.f32 [620, 623]
625 Ops.SUB dtypes.f32 [574, 624]
626 Ops.WHERE dtypes.f32 [476, 604, 625]
627 Ops.MUL dtypes.f32 [626, 287]
628 Ops.NEG dtypes.f32 [627]
629 Ops.WHERE dtypes.f32 [474, 628, 627]
630 Ops.WHERE dtypes.f32 [285, 629, 284]
631 Ops.WHERE dtypes.f32 [281, 630, 48]
632 Ops.WHERE dtypes.f32 [280, 48, 631]
633 Ops.WHERE dtypes.f32 [279, 632, 48]
634 Ops.ADD dtypes.f32 [252, 633]
635 Ops.INDEX dtypes.f32 [634, 3]
636 Ops.INDEX dtypes.f32 [634, 12]
637 Ops.INDEX dtypes.f32 [634, 15]
638 Ops.INDEX dtypes.f32 [634, 18]
639 Ops.STACK dtypes.f32 [635, 636, 637, 638]
640 Ops.STORE dtypes.void [6, 639]
641 Ops.SHRINK dtypes.f32 [1, 5, 5]
642 Ops.INDEX dtypes.f32 [634, 5]
643 Ops.INDEX dtypes.f32 [634, 329]
644 Ops.CONST dtypes.weakint [] 6
645 Ops.CAST dtypes.i32 [644] dtypes.i32
646 Ops.INDEX dtypes.f32 [634, 645]
647 Ops.CONST dtypes.weakint [] 7
648 Ops.CAST dtypes.i32 [647] dtypes.i32
649 Ops.INDEX dtypes.f32 [634, 648]
650 Ops.STACK dtypes.f32 [642, 643, 646, 649]
651 Ops.STORE dtypes.void [641, 650]
652 Ops.SHRINK dtypes.f32 [1, 27, 5]
653 Ops.INDEX dtypes.f32 [634, 27]
654 Ops.CONST dtypes.weakint [] 9
655 Ops.CAST dtypes.i32 [654] dtypes.i32
656 Ops.INDEX dtypes.f32 [634, 655]
657 Ops.CONST dtypes.weakint [] 10
658 Ops.CAST dtypes.i32 [657] dtypes.i32
659 Ops.INDEX dtypes.f32 [634, 658]
660 Ops.CONST dtypes.weakint [] 11
661 Ops.CAST dtypes.i32 [660] dtypes.i32
662 Ops.INDEX dtypes.f32 [634, 661]
663 Ops.STACK dtypes.f32 [653, 656, 659, 662]
664 Ops.STORE dtypes.void [652, 663]
665 Ops.SHRINK dtypes.f32 [1, 35, 5]
666 Ops.INDEX dtypes.f32 [634, 35]
667 Ops.CONST dtypes.weakint [] 13
668 Ops.CAST dtypes.i32 [667] dtypes.i32
669 Ops.INDEX dtypes.f32 [634, 668]
670 Ops.CONST dtypes.weakint [] 14
671 Ops.CAST dtypes.i32 [670] dtypes.i32
672 Ops.INDEX dtypes.f32 [634, 671]
673 Ops.CONST dtypes.weakint [] 15
674 Ops.CAST dtypes.i32 [673] dtypes.i32
675 Ops.INDEX dtypes.f32 [634, 674]
676 Ops.STACK dtypes.f32 [666, 669, 672, 675]
677 Ops.STORE dtypes.void [665, 676]
678 Ops.SINK dtypes.void [640, 640, 640, 640, 651, 651, 651, 651, 664, 664, 664, 664, 677, 677, 677, 677] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
679 Ops.PARAM dtypes.u8 [363] ParamArg(slot=0, dtype=dtypes.u8, name="args")
680 Ops.BITCAST dtypes.u64 [679] dtypes.u64
681 Ops.INDEX dtypes.u64 [680, 3]
682 Ops.LOAD dtypes.u64 [681]
683 Ops.REFPARAM dtypes.f32 [0, 682] ParamArg(slot=0, dtype=dtypes.f32)
684 Ops.SHRINK dtypes.f32 [683, 3, 5]
685 Ops.INDEX dtypes.u64 [680, 12]
686 Ops.LOAD dtypes.u64 [685]
687 Ops.REFPARAM dtypes.f32 [0, 686] ParamArg(slot=1, dtype=dtypes.f32)
688 Ops.SHRINK dtypes.f32 [687, 3, 5]
689 Ops.LOAD dtypes.f32 [688]
690 Ops.INDEX dtypes.f32 [689, 3]
691 Ops.INDEX dtypes.f32 [689, 12]
692 Ops.INDEX dtypes.f32 [689, 15]
693 Ops.INDEX dtypes.f32 [689, 18]
694 Ops.SHRINK dtypes.f32 [687, 5, 5]
695 Ops.LOAD dtypes.f32 [694]
696 Ops.INDEX dtypes.f32 [695, 3]
697 Ops.INDEX dtypes.f32 [695, 12]
698 Ops.INDEX dtypes.f32 [695, 15]
699 Ops.INDEX dtypes.f32 [695, 18]
700 Ops.SHRINK dtypes.f32 [687, 27, 5]
701 Ops.LOAD dtypes.f32 [700]
702 Ops.INDEX dtypes.f32 [701, 3]
703 Ops.INDEX dtypes.f32 [701, 12]
704 Ops.INDEX dtypes.f32 [701, 15]
705 Ops.INDEX dtypes.f32 [701, 18]
706 Ops.SHRINK dtypes.f32 [687, 35, 5]
707 Ops.LOAD dtypes.f32 [706]
708 Ops.INDEX dtypes.f32 [707, 3]
709 Ops.INDEX dtypes.f32 [707, 12]
710 Ops.INDEX dtypes.f32 [707, 15]
711 Ops.INDEX dtypes.f32 [707, 18]
712 Ops.STACK dtypes.f32 [690, 691, 692, 693, 696, 697, 698, 699, 702, 703, 704, 705, 708, 709, 710, 711]
713 Ops.MUL dtypes.f32 [712, 44]
714 Ops.CMPNE dtypes.bool [713, 713]
715 Ops.CMPLT dtypes.bool [713, 50]
716 Ops.CMPLT dtypes.bool [713, 55]
717 Ops.CMPEQ dtypes.bool [716, 58]
718 Ops.CMPNE dtypes.bool [713, 61]
719 Ops.CMPNE dtypes.bool [713, 66]
720 Ops.WHERE dtypes.f32 [719, 713, 53]
721 Ops.WHERE dtypes.f32 [714, 53, 720]
722 Ops.WHERE dtypes.f32 [718, 721, 53]
723 Ops.CMPLT dtypes.bool [722, 53]
724 Ops.WHERE dtypes.f32 [723, 73, 75]
725 Ops.ADD dtypes.f32 [722, 724]
726 Ops.CAST dtypes.i32 [725] dtypes.i32
727 Ops.CAST dtypes.f32 [726] dtypes.f32
728 Ops.SUB dtypes.f32 [722, 727]
729 Ops.MULACC dtypes.f32 [63, 728, 82]
730 Ops.MULACC dtypes.f32 [729, 728, 85]
731 Ops.MULACC dtypes.f32 [730, 728, 88]
732 Ops.MULACC dtypes.f32 [731, 728, 91]
733 Ops.MULACC dtypes.f32 [732, 728, 94]
734 Ops.MULACC dtypes.f32 [733, 728, 97]
735 Ops.SHR dtypes.i32 [726, 12]
736 Ops.ADD dtypes.i32 [735, 101]
737 Ops.CAST dtypes.u32 [736] dtypes.u32
738 Ops.SHL dtypes.u32 [737, 105]
739 Ops.CAST dtypes.i32 [738] dtypes.i32
740 Ops.BITCAST dtypes.f32 [739] dtypes.f32
741 Ops.MUL dtypes.f32 [734, 740]
742 Ops.CAST dtypes.u32 [726] dtypes.u32
743 Ops.CAST dtypes.u32 [735] dtypes.u32
744 Ops.SUB dtypes.u32 [742, 743]
745 Ops.CAST dtypes.i32 [744] dtypes.i32
746 Ops.CAST dtypes.u32 [745] dtypes.u32
747 Ops.ADD dtypes.u32 [746, 115]
748 Ops.CAST dtypes.i32 [747] dtypes.i32
749 Ops.CAST dtypes.u32 [748] dtypes.u32
750 Ops.SHL dtypes.u32 [749, 105]
751 Ops.CAST dtypes.i32 [750] dtypes.i32
752 Ops.BITCAST dtypes.f32 [751] dtypes.f32
753 Ops.MUL dtypes.f32 [741, 752]
754 Ops.WHERE dtypes.f32 [717, 61, 753]
755 Ops.WHERE dtypes.f32 [715, 53, 754]
756 Ops.WHERE dtypes.f32 [714, 48, 755]
757 Ops.INDEX dtypes.u64 [680, 15]
758 Ops.LOAD dtypes.u64 [757]
759 Ops.REFPARAM dtypes.f32 [0, 758] ParamArg(slot=2, dtype=dtypes.f32)
760 Ops.SHRINK dtypes.f32 [759, 3, 5]
761 Ops.LOAD dtypes.f32 [760]
762 Ops.INDEX dtypes.f32 [761, 3]
763 Ops.INDEX dtypes.f32 [761, 12]
764 Ops.INDEX dtypes.f32 [761, 15]
765 Ops.INDEX dtypes.f32 [761, 18]
766 Ops.SHRINK dtypes.f32 [759, 5, 5]
767 Ops.LOAD dtypes.f32 [766]
768 Ops.INDEX dtypes.f32 [767, 3]
769 Ops.INDEX dtypes.f32 [767, 12]
770 Ops.INDEX dtypes.f32 [767, 15]
771 Ops.INDEX dtypes.f32 [767, 18]
772 Ops.SHRINK dtypes.f32 [759, 27, 5]
773 Ops.LOAD dtypes.f32 [772]
774 Ops.INDEX dtypes.f32 [773, 3]
775 Ops.INDEX dtypes.f32 [773, 12]
776 Ops.INDEX dtypes.f32 [773, 15]
777 Ops.INDEX dtypes.f32 [773, 18]
778 Ops.SHRINK dtypes.f32 [759, 35, 5]
779 Ops.LOAD dtypes.f32 [778]
780 Ops.INDEX dtypes.f32 [779, 3]
781 Ops.INDEX dtypes.f32 [779, 12]
782 Ops.INDEX dtypes.f32 [779, 15]
783 Ops.INDEX dtypes.f32 [779, 18]
784 Ops.STACK dtypes.f32 [762, 763, 764, 765, 768, 769, 770, 771, 774, 775, 776, 777, 780, 781, 782, 783]
785 Ops.CMPNE dtypes.bool [784, 784]
786 Ops.CMPLT dtypes.bool [784, 154]
787 Ops.FDIV dtypes.f32 [97, 784]
788 Ops.CMPNE dtypes.bool [787, 66]
789 Ops.CMPNE dtypes.bool [784, 53]
790 Ops.CMPNE dtypes.bool [784, 61]
791 Ops.CMPLT dtypes.bool [784, 161]
792 Ops.MUL dtypes.f32 [784, 164]
793 Ops.WHERE dtypes.f32 [791, 792, 784]
794 Ops.BITCAST dtypes.i32 [793] dtypes.i32
795 Ops.CAST dtypes.u32 [794] dtypes.u32
796 Ops.MUL dtypes.f32 [793, 170]
797 Ops.BITCAST dtypes.i32 [796] dtypes.i32
798 Ops.SHR dtypes.i32 [797, 173]
799 Ops.AND dtypes.i32 [798, 176]
800 Ops.ADD dtypes.i32 [799, 179]
801 Ops.CAST dtypes.f32 [800] dtypes.f32
802 Ops.NEG dtypes.f32 [801]
803 Ops.CAST dtypes.i32 [802] dtypes.i32
804 Ops.CAST dtypes.u32 [803] dtypes.u32
805 Ops.SHL dtypes.u32 [804, 105]
806 Ops.CAST dtypes.i32 [805] dtypes.i32
807 Ops.CAST dtypes.u32 [806] dtypes.u32
808 Ops.ADD dtypes.u32 [795, 807]
809 Ops.CAST dtypes.i32 [808] dtypes.i32
810 Ops.BITCAST dtypes.f32 [809] dtypes.f32
811 Ops.ADD dtypes.f32 [810, 192]
812 Ops.MUL dtypes.f32 [75, 811]
813 Ops.MUL dtypes.f32 [812, 811]
814 Ops.SUB dtypes.f32 [811, 813]
815 Ops.BITCAST dtypes.u32 [814] dtypes.u32
816 Ops.AND dtypes.u32 [815, 199]
817 Ops.BITCAST dtypes.f32 [816] dtypes.f32
818 Ops.SUB dtypes.f32 [811, 817]
819 Ops.SUB dtypes.f32 [818, 813]
820 Ops.ADD dtypes.f32 [205, 811]
821 Ops.FDIV dtypes.f32 [97, 820]
822 Ops.MUL dtypes.f32 [811, 821]
823 Ops.MUL dtypes.f32 [822, 822]
824 Ops.MUL dtypes.f32 [211, 823]
825 Ops.ADD dtypes.f32 [824, 214]
826 Ops.MUL dtypes.f32 [825, 823]
827 Ops.ADD dtypes.f32 [826, 218]
828 Ops.MUL dtypes.f32 [827, 823]
829 Ops.ADD dtypes.f32 [828, 222]
830 Ops.MUL dtypes.f32 [823, 829]
831 Ops.ADD dtypes.f32 [813, 830]
832 Ops.MUL dtypes.f32 [822, 831]
833 Ops.ADD dtypes.f32 [819, 832]
834 Ops.ADD dtypes.f32 [833, 817]
835 Ops.MUL dtypes.f32 [834, 230]
836 Ops.MUL dtypes.f32 [833, 233]
837 Ops.ADD dtypes.f32 [835, 836]
838 Ops.ADD dtypes.f32 [801, 237]
839 Ops.WHERE dtypes.f32 [791, 838, 801]
840 Ops.MUL dtypes.f32 [817, 233]
841 Ops.ADD dtypes.f32 [839, 840]
842 Ops.SUB dtypes.f32 [839, 841]
843 Ops.ADD dtypes.f32 [842, 840]
844 Ops.ADD dtypes.f32 [837, 843]
845 Ops.ADD dtypes.f32 [844, 841]
846 Ops.WHERE dtypes.f32 [790, 845, 61]
847 Ops.WHERE dtypes.f32 [789, 846, 66]
848 Ops.WHERE dtypes.f32 [788, 847, 66]
849 Ops.WHERE dtypes.f32 [786, 48, 848]
850 Ops.WHERE dtypes.f32 [785, 48, 849]
851 Ops.MUL dtypes.f32 [850, 94]
852 Ops.ADD dtypes.f32 [756, 851]
853 Ops.INDEX dtypes.u64 [680, 18]
854 Ops.LOAD dtypes.u64 [853]
855 Ops.REFPARAM dtypes.f32 [0, 854] ParamArg(slot=3, dtype=dtypes.f32)
856 Ops.SHRINK dtypes.f32 [855, 3, 5]
857 Ops.LOAD dtypes.f32 [856]
858 Ops.INDEX dtypes.f32 [857, 3]
859 Ops.INDEX dtypes.f32 [857, 12]
860 Ops.INDEX dtypes.f32 [857, 15]
861 Ops.INDEX dtypes.f32 [857, 18]
862 Ops.SHRINK dtypes.f32 [855, 5, 5]
863 Ops.LOAD dtypes.f32 [862]
864 Ops.INDEX dtypes.f32 [863, 3]
865 Ops.INDEX dtypes.f32 [863, 12]
866 Ops.INDEX dtypes.f32 [863, 15]
867 Ops.INDEX dtypes.f32 [863, 18]
868 Ops.SHRINK dtypes.f32 [855, 27, 5]
869 Ops.LOAD dtypes.f32 [868]
870 Ops.INDEX dtypes.f32 [869, 3]
871 Ops.INDEX dtypes.f32 [869, 12]
872 Ops.INDEX dtypes.f32 [869, 15]
873 Ops.INDEX dtypes.f32 [869, 18]
874 Ops.SHRINK dtypes.f32 [855, 35, 5]
875 Ops.LOAD dtypes.f32 [874]
876 Ops.INDEX dtypes.f32 [875, 3]
877 Ops.INDEX dtypes.f32 [875, 12]
878 Ops.INDEX dtypes.f32 [875, 15]
879 Ops.INDEX dtypes.f32 [875, 18]
880 Ops.STACK dtypes.f32 [858, 859, 860, 861, 864, 865, 866, 867, 870, 871, 872, 873, 876, 877, 878, 879]
881 Ops.CMPNE dtypes.bool [880, 61]
882 Ops.CMPNE dtypes.bool [880, 880]
883 Ops.CMPNE dtypes.bool [880, 66]
884 Ops.WHERE dtypes.f32 [883, 880, 53]
885 Ops.WHERE dtypes.f32 [882, 53, 884]
886 Ops.WHERE dtypes.f32 [881, 885, 53]
887 Ops.CMPNE dtypes.bool [886, 53]
888 Ops.CMPLT dtypes.bool [886, 53]
889 Ops.WHERE dtypes.f32 [888, 192, 97]
890 Ops.MUL dtypes.f32 [886, 889]
891 Ops.CMPLT dtypes.bool [890, 290]
892 Ops.MUL dtypes.f32 [890, 293]
893 Ops.CMPLT dtypes.bool [892, 53]
894 Ops.WHERE dtypes.f32 [893, 73, 75]
895 Ops.ADD dtypes.f32 [892, 894]
896 Ops.CAST dtypes.i32 [895] dtypes.i32
897 Ops.BITCAST dtypes.u32 [890] dtypes.u32
898 Ops.AND dtypes.u32 [897, 301]
899 Ops.OR dtypes.u32 [898, 304]
900 Ops.BITCAST dtypes.f32 [899] dtypes.f32
901 Ops.MUL dtypes.f32 [900, 308]
902 Ops.CAST dtypes.u64 [901] dtypes.u64
903 Ops.AND dtypes.u64 [902, 312]
904 Ops.SHR dtypes.u32 [897, 105]
905 Ops.AND dtypes.u32 [904, 315]
906 Ops.ADD dtypes.u32 [905, 318]
907 Ops.CAST dtypes.i32 [906] dtypes.i32
908 Ops.CAST dtypes.u32 [907] dtypes.u32
909 Ops.ADD dtypes.u32 [908, 323]
910 Ops.CAST dtypes.i32 [909] dtypes.i32
911 Ops.CMPLT dtypes.bool [910, 3]
912 Ops.WHERE dtypes.i32 [911, 3, 910]
913 Ops.SHR dtypes.i32 [912, 329]
914 Ops.AND dtypes.i32 [913, 12]
915 Ops.CMPNE dtypes.bool [914, 3]
916 Ops.AND dtypes.i32 [913, 15]
917 Ops.CMPNE dtypes.bool [916, 3]
918 Ops.AND dtypes.i32 [913, 5]
919 Ops.CMPNE dtypes.bool [918, 3]
920 Ops.WHERE dtypes.u64 [919, 338, 339]
921 Ops.WHERE dtypes.u64 [919, 342, 339]
922 Ops.WHERE dtypes.u64 [917, 920, 921]
923 Ops.WHERE dtypes.u64 [919, 346, 339]
924 Ops.WHERE dtypes.u64 [919, 349, 339]
925 Ops.WHERE dtypes.u64 [917, 923, 924]
926 Ops.WHERE dtypes.u64 [915, 922, 925]
927 Ops.AND dtypes.i32 [912, 354]
928 Ops.CAST dtypes.u64 [927] dtypes.u64
929 Ops.SHL dtypes.u64 [926, 928]
930 Ops.WHERE dtypes.u64 [919, 359, 349]
931 Ops.WHERE dtypes.u64 [917, 930, 923]
932 Ops.WHERE dtypes.u64 [915, 931, 922]
933 Ops.SUB dtypes.u64 [364, 928]
934 Ops.SHR dtypes.u64 [932, 933]
935 Ops.OR dtypes.u64 [929, 934]
936 Ops.AND dtypes.u64 [935, 312]
937 Ops.MUL dtypes.u64 [903, 936]
938 Ops.AND dtypes.u64 [937, 312]
939 Ops.SHL dtypes.u64 [932, 928]
940 Ops.WHERE dtypes.u64 [919, 373, 342]
941 Ops.WHERE dtypes.u64 [917, 940, 920]
942 Ops.WHERE dtypes.u64 [915, 941, 931]
943 Ops.SHR dtypes.u64 [942, 933]
944 Ops.OR dtypes.u64 [939, 943]
945 Ops.AND dtypes.u64 [944, 312]
946 Ops.MUL dtypes.u64 [903, 945]
947 Ops.SHR dtypes.u64 [946, 364]
948 Ops.ADD dtypes.u64 [938, 947]
949 Ops.AND dtypes.u64 [946, 312]
950 Ops.SHL dtypes.u64 [942, 928]
951 Ops.WHERE dtypes.u64 [919, 386, 346]
952 Ops.WHERE dtypes.u64 [917, 951, 930]
953 Ops.WHERE dtypes.u64 [915, 952, 941]
954 Ops.SHR dtypes.u64 [953, 933]
955 Ops.OR dtypes.u64 [950, 954]
956 Ops.AND dtypes.u64 [955, 312]
957 Ops.MUL dtypes.u64 [903, 956]
958 Ops.SHR dtypes.u64 [957, 364]
959 Ops.ADD dtypes.u64 [949, 958]
960 Ops.AND dtypes.u64 [957, 312]
961 Ops.SHL dtypes.u64 [953, 928]
962 Ops.WHERE dtypes.u64 [919, 399, 338]
963 Ops.WHERE dtypes.u64 [917, 962, 940]
964 Ops.WHERE dtypes.u64 [915, 963, 952]
965 Ops.SHR dtypes.u64 [964, 933]
966 Ops.OR dtypes.u64 [961, 965]
967 Ops.AND dtypes.u64 [966, 312]
968 Ops.MUL dtypes.u64 [903, 967]
969 Ops.SHR dtypes.u64 [968, 364]
970 Ops.ADD dtypes.u64 [960, 969]
971 Ops.AND dtypes.u64 [968, 312]
972 Ops.SHL dtypes.u64 [964, 928]
973 Ops.WHERE dtypes.u64 [919, 412, 359]
974 Ops.WHERE dtypes.u64 [917, 973, 951]
975 Ops.WHERE dtypes.u64 [915, 974, 963]
976 Ops.SHR dtypes.u64 [975, 933]
977 Ops.OR dtypes.u64 [972, 976]
978 Ops.AND dtypes.u64 [977, 312]
979 Ops.MUL dtypes.u64 [903, 978]
980 Ops.SHR dtypes.u64 [979, 364]
981 Ops.ADD dtypes.u64 [971, 980]
982 Ops.AND dtypes.u64 [979, 312]
983 Ops.SHL dtypes.u64 [975, 928]
984 Ops.WHERE dtypes.u64 [919, 425, 373]
985 Ops.WHERE dtypes.u64 [917, 984, 962]
986 Ops.WHERE dtypes.u64 [915, 985, 974]
987 Ops.SHR dtypes.u64 [986, 933]
988 Ops.OR dtypes.u64 [983, 987]
989 Ops.AND dtypes.u64 [988, 312]
990 Ops.MUL dtypes.u64 [903, 989]
991 Ops.SHR dtypes.u64 [990, 364]
992 Ops.ADD dtypes.u64 [982, 991]
993 Ops.AND dtypes.u64 [990, 312]
994 Ops.SHL dtypes.u64 [986, 928]
995 Ops.WHERE dtypes.u64 [919, 438, 386]
996 Ops.WHERE dtypes.u64 [917, 995, 973]
997 Ops.WHERE dtypes.u64 [915, 996, 985]
998 Ops.SHR dtypes.u64 [997, 933]
999 Ops.OR dtypes.u64 [994, 998]
1000 Ops.AND dtypes.u64 [999, 312]
1001 Ops.MUL dtypes.u64 [903, 1000]
1002 Ops.SHR dtypes.u64 [1001, 364]
1003 Ops.ADD dtypes.u64 [993, 1002]
1004 Ops.ADD dtypes.u64 [1003, 339]
1005 Ops.SHR dtypes.u64 [1004, 364]
1006 Ops.ADD dtypes.u64 [992, 1005]
1007 Ops.SHR dtypes.u64 [1006, 364]
1008 Ops.ADD dtypes.u64 [981, 1007]
1009 Ops.SHR dtypes.u64 [1008, 364]
1010 Ops.ADD dtypes.u64 [970, 1009]
1011 Ops.SHR dtypes.u64 [1010, 364]
1012 Ops.ADD dtypes.u64 [959, 1011]
1013 Ops.SHR dtypes.u64 [1012, 364]
1014 Ops.ADD dtypes.u64 [948, 1013]
1015 Ops.SHL dtypes.u64 [1014, 364]
1016 Ops.AND dtypes.u64 [1012, 312]
1017 Ops.OR dtypes.u64 [1015, 1016]
1018 Ops.SHR dtypes.u64 [1017, 463]
1019 Ops.SHR dtypes.u64 [1017, 466]
1020 Ops.AND dtypes.u64 [1019, 468]
1021 Ops.ADD dtypes.u64 [1018, 1020]
1022 Ops.CAST dtypes.i32 [1021] dtypes.i32
1023 Ops.WHERE dtypes.i32 [891, 896, 1022]
1024 Ops.AND dtypes.i32 [1023, 15]
1025 Ops.CMPNE dtypes.bool [1024, 3]
1026 Ops.AND dtypes.i32 [1023, 12]
1027 Ops.CMPNE dtypes.bool [1026, 3]
1028 Ops.CAST dtypes.f32 [896] dtypes.f32
1029 Ops.MUL dtypes.f32 [1028, 479]
1030 Ops.MUL dtypes.f32 [1028, 482]
1031 Ops.ADD dtypes.f32 [1030, 890]
1032 Ops.ADD dtypes.f32 [1029, 1031]
1033 Ops.MUL dtypes.f32 [1028, 487]
1034 Ops.ADD dtypes.f32 [1032, 1033]
1035 Ops.SUB dtypes.f32 [1034, 1032]
1036 Ops.SUB dtypes.f32 [1033, 1035]
1037 Ops.MUL dtypes.f32 [1028, 493]
1038 Ops.ADD dtypes.f32 [1036, 1037]
1039 Ops.ADD dtypes.f32 [1034, 1038]
1040 Ops.AND dtypes.u64 [1017, 498]
1041 Ops.CAST dtypes.i64 [1040] dtypes.i64
1042 Ops.CAST dtypes.i64 [1020] dtypes.i64
1043 Ops.SHL dtypes.i64 [1042, 502]
1044 Ops.SUB dtypes.i64 [1041, 1043]
1045 Ops.SHR dtypes.i64 [1044, 506]
1046 Ops.CAST dtypes.f32 [1045] dtypes.f32
1047 Ops.MUL dtypes.f32 [1046, 510]
1048 Ops.SHR dtypes.i64 [1044, 513]
1049 Ops.AND dtypes.i64 [1048, 516]
1050 Ops.CAST dtypes.f32 [1049] dtypes.f32
1051 Ops.MUL dtypes.f32 [1050, 520]
1052 Ops.ADD dtypes.f32 [1047, 1051]
1053 Ops.AND dtypes.i64 [1044, 516]
1054 Ops.CAST dtypes.f32 [1053] dtypes.f32
1055 Ops.ADD dtypes.f32 [1052, 1054]
1056 Ops.SHL dtypes.u64 [1010, 364]
1057 Ops.AND dtypes.u64 [1008, 312]
1058 Ops.OR dtypes.u64 [1056, 1057]
1059 Ops.SHR dtypes.u64 [1058, 530]
1060 Ops.CAST dtypes.f32 [1059] dtypes.f32
1061 Ops.MUL dtypes.f32 [1060, 534]
1062 Ops.ADD dtypes.f32 [1055, 1061]
1063 Ops.MUL dtypes.f32 [1062, 538]
1064 Ops.MUL dtypes.f32 [1062, 541]
1065 Ops.SUB dtypes.f32 [1064, 1062]
1066 Ops.SUB dtypes.f32 [1064, 1065]
1067 Ops.MUL dtypes.f32 [1066, 546]
1068 Ops.SUB dtypes.f32 [1067, 1063]
1069 Ops.MUL dtypes.f32 [1066, 550]
1070 Ops.ADD dtypes.f32 [1068, 1069]
1071 Ops.SUB dtypes.f32 [1062, 1066]
1072 Ops.MUL dtypes.f32 [1071, 546]
1073 Ops.ADD dtypes.f32 [1070, 1072]
1074 Ops.MUL dtypes.f32 [1071, 550]
1075 Ops.ADD dtypes.f32 [1073, 1074]
1076 Ops.MUL dtypes.f32 [1062, 559]
1077 Ops.ADD dtypes.f32 [1075, 1076]
1078 Ops.SUB dtypes.f32 [1052, 1047]
1079 Ops.SUB dtypes.f32 [1051, 1078]
1080 Ops.ADD dtypes.f32 [53, 1079]
1081 Ops.SUB dtypes.f32 [1055, 1052]
1082 Ops.SUB dtypes.f32 [1054, 1081]
1083 Ops.ADD dtypes.f32 [1080, 1082]
1084 Ops.SUB dtypes.f32 [1062, 1055]
1085 Ops.SUB dtypes.f32 [1061, 1084]
1086 Ops.ADD dtypes.f32 [1083, 1085]
1087 Ops.MUL dtypes.f32 [1086, 538]
1088 Ops.ADD dtypes.f32 [1077, 1087]
1089 Ops.ADD dtypes.f32 [1063, 1088]
1090 Ops.WHERE dtypes.f32 [891, 1039, 1089]
1091 Ops.MUL dtypes.f32 [1090, 1090]
1092 Ops.MUL dtypes.f32 [75, 1091]
1093 Ops.SUB dtypes.f32 [97, 1092]
1094 Ops.SUB dtypes.f32 [97, 1093]
1095 Ops.SUB dtypes.f32 [1094, 1092]
1096 Ops.MUL dtypes.f32 [1091, 1091]
1097 Ops.MUL dtypes.f32 [582, 1091]
1098 Ops.ADD dtypes.f32 [1097, 585]
1099 Ops.MUL dtypes.f32 [1098, 1091]
1100 Ops.ADD dtypes.f32 [1099, 589]
1101 Ops.MUL dtypes.f32 [1100, 1091]
1102 Ops.ADD dtypes.f32 [1101, 593]
1103 Ops.MUL dtypes.f32 [1096, 1102]
1104 Ops.SUB dtypes.f32 [1039, 1034]
1105 Ops.SUB dtypes.f32 [1038, 1104]
1106 Ops.SUB dtypes.f32 [1089, 1063]
1107 Ops.SUB dtypes.f32 [1088, 1106]
1108 Ops.WHERE dtypes.f32 [891, 1105, 1107]
1109 Ops.MUL dtypes.f32 [1090, 1108]
1110 Ops.SUB dtypes.f32 [1103, 1109]
1111 Ops.ADD dtypes.f32 [1095, 1110]
1112 Ops.ADD dtypes.f32 [1093, 1111]
1113 Ops.MUL dtypes.f32 [75, 1108]
1114 Ops.MUL dtypes.f32 [1091, 1090]
1115 Ops.MUL dtypes.f32 [608, 1091]
1116 Ops.ADD dtypes.f32 [1115, 611]
1117 Ops.MUL dtypes.f32 [1116, 1091]
1118 Ops.ADD dtypes.f32 [1117, 615]
1119 Ops.MUL dtypes.f32 [1114, 1118]
1120 Ops.SUB dtypes.f32 [1113, 1119]
1121 Ops.MUL dtypes.f32 [1091, 1120]
1122 Ops.SUB dtypes.f32 [1121, 1108]
1123 Ops.MUL dtypes.f32 [1114, 622]
1124 Ops.SUB dtypes.f32 [1122, 1123]
1125 Ops.SUB dtypes.f32 [1090, 1124]
1126 Ops.WHERE dtypes.f32 [1027, 1112, 1125]
1127 Ops.MUL dtypes.f32 [1126, 889]
1128 Ops.NEG dtypes.f32 [1127]
1129 Ops.WHERE dtypes.f32 [1025, 1128, 1127]
1130 Ops.WHERE dtypes.f32 [887, 1129, 886]
1131 Ops.WHERE dtypes.f32 [883, 1130, 48]
1132 Ops.WHERE dtypes.f32 [882, 48, 1131]
1133 Ops.WHERE dtypes.f32 [881, 1132, 48]
1134 Ops.ADD dtypes.f32 [852, 1133]
1135 Ops.INDEX dtypes.f32 [1134, 3]
1136 Ops.INDEX dtypes.f32 [1134, 12]
1137 Ops.INDEX dtypes.f32 [1134, 15]
1138 Ops.INDEX dtypes.f32 [1134, 18]
1139 Ops.STACK dtypes.f32 [1135, 1136, 1137, 1138]
1140 Ops.STORE dtypes.void [684, 1139]
1141 Ops.SHRINK dtypes.f32 [683, 5, 5]
1142 Ops.INDEX dtypes.f32 [1134, 5]
1143 Ops.INDEX dtypes.f32 [1134, 329]
1144 Ops.INDEX dtypes.f32 [1134, 645]
1145 Ops.INDEX dtypes.f32 [1134, 648]
1146 Ops.STACK dtypes.f32 [1142, 1143, 1144, 1145]
1147 Ops.STORE dtypes.void [1141, 1146]
1148 Ops.SHRINK dtypes.f32 [683, 27, 5]
1149 Ops.INDEX dtypes.f32 [1134, 27]
1150 Ops.INDEX dtypes.f32 [1134, 655]
1151 Ops.INDEX dtypes.f32 [1134, 658]
1152 Ops.INDEX dtypes.f32 [1134, 661]
1153 Ops.STACK dtypes.f32 [1149, 1150, 1151, 1152]
1154 Ops.STORE dtypes.void [1148, 1153]
1155 Ops.SHRINK dtypes.f32 [683, 35, 5]
1156 Ops.INDEX dtypes.f32 [1134, 35]
1157 Ops.INDEX dtypes.f32 [1134, 668]
1158 Ops.INDEX dtypes.f32 [1134, 671]
1159 Ops.INDEX dtypes.f32 [1134, 674]
1160 Ops.STACK dtypes.f32 [1156, 1157, 1158, 1159]
1161 Ops.STORE dtypes.void [1155, 1160]
1162 Ops.SINK dtypes.void [1140, 1140, 1140, 1140, 1147, 1147, 1147, 1147, 1154, 1154, 1154, 1154, 1161, 1161, 1161, 1161] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=5296, lds=256, mem=256), optimized=True)
1163 Ops.LINEAR dtypes.void [363, 679, 680, 2, 3, 681, 682, 11, 12, 685, 686, 0, 4, 5, 687, 688, 689, 694, 695, 26, 27, 700, 701, 34, 35, 706, 707, 14, 15, 757, 758, 759, 760, 761, 766, 767, 772, 773, 778, 779, 17, 18, 853, 854, 855, 856, 857, 862, 863, 868, 869, 874, 875, 683, 684, 690, 691, 692, 693, 696, 697, 698, 699, 702, 703, 704, 705, 708, 709, 710, 711, 712, 43, 44, 713, 714, 47, 48, 49, 50, 715, 52, 53, 54, 55, 716, 57, 58, 717, 60, 61, 62, 63, 718, 65, 66, 719, 720, 721, 722, 723, 72, 73, 74, 75, 724, 725, 726, 727, 728, 81, 82, 729, 84, 85, 730, 87, 88, 731, 90, 91, 732, 93, 94, 733, 96, 97, 734, 735, 100, 101, 736, 737, 104, 105, 738, 739, 740, 741, 742, 743, 744, 745, 746, 115, 747, 748, 749, 750, 751, 752, 753, 754, 755, 756, 762, 763, 764, 765, 768, 769, 770, 771, 774, 775, 776, 777, 780, 781, 782, 783, 784, 785, 153, 154, 786, 787, 788, 789, 790, 160, 161, 791, 163, 164, 792, 793, 794, 795, 169, 170, 796, 797, 173, 798, 175, 176, 799, 178, 179, 800, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810, 191, 192, 811, 812, 813, 814, 815, 198, 199, 816, 817, 818, 819, 204, 205, 820, 821, 822, 823, 210, 211, 824, 213, 214, 825, 826, 217, 218, 827, 828, 221, 222, 829, 830, 831, 832, 833, 834, 229, 230, 835, 232, 233, 836, 837, 236, 237, 838, 839, 840, 841, 842, 843, 844, 845, 846, 847, 848, 849, 850, 851, 852, 858, 859, 860, 861, 864, 865, 866, 867, 870, 871, 872, 873, 876, 877, 878, 879, 880, 881, 882, 883, 884, 885, 886, 887, 888, 889, 890, 289, 290, 891, 292, 293, 892, 893, 894, 895, 896, 897, 300, 301, 898, 303, 304, 899, 900, 307, 308, 901, 902, 311, 312, 903, 904, 315, 905, 317, 318, 906, 907, 908, 322, 323, 909, 910, 911, 912, 328, 329, 913, 914, 915, 916, 917, 918, 919, 337, 338, 339, 920, 341, 342, 921, 922, 345, 346, 923, 348, 349, 924, 925, 926, 353, 354, 927, 928, 929, 358, 359, 930, 931, 932, 364, 933, 934, 935, 936, 937, 938, 939, 372, 373, 940, 941, 942, 943, 944, 945, 946, 947, 948, 949, 950, 385, 386, 951, 952, 953, 954, 955, 956, 957, 958, 959, 960, 961, 398, 399, 962, 963, 964, 965, 966, 967, 968, 969, 970, 971, 972, 411, 412, 973, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 424, 425, 984, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 437, 438, 995, 996, 997, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 462, 463, 1018, 465, 466, 1019, 468, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 478, 479, 1029, 481, 482, 1030, 1031, 1032, 486, 487, 1033, 1034, 1035, 1036, 492, 493, 1037, 1038, 1039, 497, 498, 1040, 1041, 1042, 502, 1043, 1044, 505, 506, 1045, 1046, 509, 510, 1047, 512, 513, 1048, 515, 516, 1049, 1050, 519, 520, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1058, 529, 530, 1059, 1060, 533, 534, 1061, 1062, 537, 538, 1063, 540, 541, 1064, 1065, 1066, 545, 546, 1067, 1068, 549, 550, 1069, 1070, 1071, 1072, 1073, 1074, 1075, 558, 559, 1076, 1077, 1078, 1079, 1080, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 1088, 1089, 1090, 1091, 1092, 1093, 1094, 1095, 1096, 581, 582, 1097, 584, 585, 1098, 1099, 588, 589, 1100, 1101, 592, 593, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112, 1113, 1114, 607, 608, 1115, 610, 611, 1116, 1117, 614, 615, 1118, 1119, 1120, 1121, 1122, 621, 622, 1123, 1124, 1125, 1126, 1127, 1128, 1129, 1130, 1131, 1132, 1133, 1134, 1135, 1136, 1137, 1138, 1139, 1141, 1142, 1143, 644, 645, 1144, 647, 648, 1145, 1146, 1148, 1149, 654, 655, 1150, 657, 658, 1151, 660, 661, 1152, 1153, 1155, 1156, 667, 668, 1157, 670, 671, 1158, 673, 674, 1159, 1160, 1140, 1147, 1154, 1161, 1162]
1164 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned long unsigned_long16 __attribute__((aligned(8),ext_vector_type(16)));\ntypedef long long16 __attribute__((aligned(8),ext_vector_type(16)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_32))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  unsigned long val11 = (*(((unsigned long*)(args_32))+3));\n  float4 val12 = (*((float4*)((((float*)(val11))+0))));\n  float4 val13 = (*((float4*)((((float*)(val11))+4))));\n  float4 val14 = (*((float4*)((((float*)(val11))+8))));\n  float4 val15 = (*((float4*)((((float*)(val11))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*1.4426950216293335f);\n  int16 alu1 = (alu0!=alu0);\n  float16 alu2 = ((alu0!=((float)(-__builtin_inff())))?alu0:0.0f);\n  float16 alu3 = (alu1?0.0f:alu2);\n  float16 alu4 = ((alu0!=((float)(__builtin_inff())))?alu3:0.0f);\n  float16 alu5 = ((alu4<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast0 = __builtin_convertvector((alu4+alu5), int16);\n  float16 cast1 = __builtin_convertvector(cast0, float16);\n  float16 alu6 = (alu4-cast1);\n  int16 alu7 = (cast0>>1);\n  unsigned_int16 cast2 = __builtin_convertvector((alu7+127), unsigned_int16);\n  int16 cast3 = __builtin_convertvector((cast2<<23u), int16);\n  unsigned_int16 cast4 = __builtin_convertvector(cast0, unsigned_int16);\n  unsigned_int16 cast5 = __builtin_convertvector(alu7, unsigned_int16);\n  int16 cast6 = __builtin_convertvector((cast4-cast5), int16);\n  unsigned_int16 cast7 = __builtin_convertvector(cast6, unsigned_int16);\n  int16 cast8 = __builtin_convertvector((cast7+127u), int16);\n  unsigned_int16 cast9 = __builtin_convertvector(cast8, unsigned_int16);\n  int16 cast10 = __builtin_convertvector((cast9<<23u), int16);\n  float16 alu8 = ((~((alu0<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float16)(0.00015359208919107914f)), alu6, ((float16)(0.0013392627006396651f))), alu6, ((float16)(0.009618384763598442f))), alu6, ((float16)(0.055503472685813904f))), alu6, ((float16)(0.24022644758224487f))), alu6, ((float16)(0.6931471824645996f))), alu6, ((float16)(1.0f)))*((float16)((int16)(cast3)))*((float16)((int16)(cast10)))));\n  float16 alu9 = ((alu0<-150.0f)?0.0f:alu8);\n  float16 alu10 = (alu1?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu9);\n  float16 cast11 = (float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]};\n  int16 alu11 = (cast11<1.1754943508222875e-38f);\n  float16 alu12 = (alu11?(cast11*1.8446744073709552e+19f):cast11);\n  unsigned_int16 cast12 = __builtin_convertvector(((int16)((float16)(alu12))), unsigned_int16);\n  float16 cast13 = __builtin_convertvector((((((int16)((float16)((alu12*1.4142135381698608f))))>>23)&255)+-127), float16);\n  int16 cast14 = __builtin_convertvector((-cast13), int16);\n  unsigned_int16 cast15 = __builtin_convertvector(cast14, unsigned_int16);\n  int16 cast16 = __builtin_convertvector((cast15<<23u), int16);\n  unsigned_int16 cast17 = __builtin_convertvector(cast16, unsigned_int16);\n  int16 cast18 = __builtin_convertvector((cast12+cast17), int16);\n  float16 alu13 = (((float16)((int16)(cast18)))+-1.0f);\n  float16 alu14 = (0.5f*alu13*alu13);\n  float16 cast19 = ((float16)((unsigned_int16)((((unsigned_int16)((float16)((alu13-alu14))))&4294963200u))));\n  float16 alu15 = (alu13*(1.0f/(2.0f+alu13)));\n  float16 alu16 = (alu15*alu15);\n  float16 alu17 = (((alu13-cast19)-alu14)+(alu15*(alu14+(alu16*((((((0.24279078841209412f*alu16)+0.2849878668785095f)*alu16)+0.40000972151756287f)*alu16)+0.6666666269302368f)))));\n  float16 alu18 = (alu11?(cast13+-64.0f):cast13);\n  float16 alu19 = (cast19*1.44287109375f);\n  float16 alu20 = (alu18+alu19);\n  float16 alu21 = ((cast11!=((float)(__builtin_inff())))?(((alu17+cast19)*-0.00017605285393074155f)+(alu17*1.44287109375f)+((alu18-alu20)+alu19)+alu20):((float)(__builtin_inff())));\n  float16 alu22 = ((cast11!=0.0f)?alu21:((float)(-__builtin_inff())));\n  float16 alu23 = (((1.0f/cast11)!=((float)(-__builtin_inff())))?alu22:((float)(-__builtin_inff())));\n  float16 alu24 = ((cast11<-0.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu23);\n  float16 alu25 = ((cast11!=cast11)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu24);\n  float16 cast20 = (float16){val12[0],val12[1],val12[2],val12[3],val13[0],val13[1],val13[2],val13[3],val14[0],val14[1],val14[2],val14[3],val15[0],val15[1],val15[2],val15[3]};\n  int16 alu26 = (cast20!=((float)(__builtin_inff())));\n  int16 alu27 = (cast20!=cast20);\n  int16 alu28 = (cast20!=((float)(-__builtin_inff())));\n  float16 alu29 = (alu28?cast20:0.0f);\n  float16 alu30 = (alu27?0.0f:alu29);\n  float16 alu31 = (alu26?alu30:0.0f);\n  float16 alu32 = ((alu31<0.0f)?((float16)(-1.0f)):1.0f);\n  float16 alu33 = (alu31*alu32);\n  int16 alu34 = (alu33<30.0f);\n  float16 alu35 = (alu33*0.6366197466850281f);\n  float16 alu36 = ((alu35<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast21 = __builtin_convertvector((alu35+alu36), int16);\n  unsigned_int16 cast22 = ((unsigned_int16)((float16)(alu33)));\n  unsigned_long16 cast23 = __builtin_convertvector((((float16)((unsigned_int16)(((cast22&2155872255u)|1056964608u))))*16777216.0f), unsigned_long16);\n  unsigned_long16 alu37 = (cast23&4294967295ul);\n  int16 cast24 = __builtin_convertvector((((cast22>>23u)&255u)+4294967170u), int16);\n  unsigned_int16 cast25 = __builtin_convertvector(cast24, unsigned_int16);\n  int16 cast26 = __builtin_convertvector((cast25+104u), int16);\n  int16 alu38 = ((cast26<0)?0:cast26);\n  int16 alu39 = (alu38>>5);\n  int16 alu40 = ((alu39&1)!=0);\n  int16 alu41 = ((alu39&2)!=0);\n  int16 alu42 = ((alu39&4)!=0);\n  unsigned_long16 alu43 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2102212464ul)):0ul);\n  unsigned_long16 alu44 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2475754826ul)):0ul);\n  unsigned_long16 alu45 = (__builtin_convertvector(alu41, long16)?alu43:alu44);\n  unsigned_long16 alu46 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2131351028ul)):0ul);\n  unsigned_long16 alu47 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(683565275ul)):0ul);\n  unsigned_long16 alu48 = (__builtin_convertvector(alu41, long16)?alu46:alu47);\n  unsigned_long16 alu49 = (__builtin_convertvector(alu40, long16)?alu45:alu48);\n  unsigned_long16 cast27 = __builtin_convertvector((alu38&31), unsigned_long16);\n  unsigned_long16 alu50 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(920167782ul)):683565275ul);\n  unsigned_long16 alu51 = (__builtin_convertvector(alu41, long16)?alu50:alu46);\n  unsigned_long16 alu52 = (__builtin_convertvector(alu40, long16)?alu51:alu45);\n  unsigned_long16 alu53 = (32ul-cast27);\n  unsigned_long16 alu54 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1326507024ul)):2475754826ul);\n  unsigned_long16 alu55 = (__builtin_convertvector(alu41, long16)?alu54:alu43);\n  unsigned_long16 alu56 = (__builtin_convertvector(alu40, long16)?alu55:alu51);\n  unsigned_long16 alu57 = (alu37*(((alu52<<cast27)|(alu56>>alu53))&4294967295ul));\n  unsigned_long16 alu58 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2140428522ul)):2131351028ul);\n  unsigned_long16 alu59 = (__builtin_convertvector(alu41, long16)?alu58:alu50);\n  unsigned_long16 alu60 = (__builtin_convertvector(alu40, long16)?alu59:alu55);\n  unsigned_long16 alu61 = (alu37*(((alu56<<cast27)|(alu60>>alu53))&4294967295ul));\n  unsigned_long16 alu62 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(4155437400ul)):2102212464ul);\n  unsigned_long16 alu63 = (__builtin_convertvector(alu41, long16)?alu62:alu54);\n  unsigned_long16 alu64 = (__builtin_convertvector(alu40, long16)?alu63:alu59);\n  unsigned_long16 alu65 = (alu37*(((alu60<<cast27)|(alu64>>alu53))&4294967295ul));\n  unsigned_long16 alu66 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1841896334ul)):920167782ul);\n  unsigned_long16 alu67 = (__builtin_convertvector(alu41, long16)?alu66:alu58);\n  unsigned_long16 alu68 = (__builtin_convertvector(alu40, long16)?alu67:alu63);\n  unsigned_long16 alu69 = (alu37*(((alu64<<cast27)|(alu68>>alu53))&4294967295ul));\n  unsigned_long16 alu70 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2425582776ul)):1326507024ul);\n  unsigned_long16 alu71 = (__builtin_convertvector(alu41, long16)?alu70:alu62);\n  unsigned_long16 alu72 = (__builtin_convertvector(alu40, long16)?alu71:alu67);\n  unsigned_long16 alu73 = (alu37*(((alu68<<cast27)|(alu72>>alu53))&4294967295ul));\n  unsigned_long16 alu74 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(26364858ul)):2140428522ul);\n  unsigned_long16 alu75 = (__builtin_convertvector(alu41, long16)?alu74:alu66);\n  unsigned_long16 alu76 = (__builtin_convertvector(alu40, long16)?alu75:alu71);\n  unsigned_long16 alu77 = ((alu65&4294967295ul)+(alu69>>32ul)+(((alu69&4294967295ul)+(alu73>>32ul)+(((alu73&4294967295ul)+((alu37*(((alu72<<cast27)|(alu76>>alu53))&4294967295ul))>>32ul)+0ul)>>32ul))>>32ul));\n  unsigned_long16 alu78 = ((alu61&4294967295ul)+(alu65>>32ul)+(alu77>>32ul));\n  unsigned_long16 alu79 = ((alu57&4294967295ul)+(alu61>>32ul)+(alu78>>32ul));\n  unsigned_long16 alu80 = (((((alu37*(((alu49<<cast27)|(alu52>>alu53))&4294967295ul))&4294967295ul)+(alu57>>32ul)+(alu79>>32ul))<<32ul)|(alu79&4294967295ul));\n  unsigned_long16 alu81 = ((alu80>>61ul)&1ul);\n  int16 cast28 = __builtin_convertvector(((alu80>>62ul)+alu81), int16);\n  int16 alu82 = (alu34?cast21:cast28);\n  float16 cast29 = __builtin_convertvector(cast21, float16);\n  float16 alu83 = ((cast29*-0.00048351287841796875f)+((cast29*-1.5703125f)+alu33));\n  float16 alu84 = (cast29*-3.1385570764541626e-07f);\n  float16 alu85 = (alu83+alu84);\n  float16 alu86 = ((alu84-(alu85-alu83))+(cast29*-6.07710062827671e-11f));\n  float16 alu87 = (alu85+alu86);\n  long16 cast30 = __builtin_convertvector((alu80&4611686018427387903ul), long16);\n  long16 cast31 = __builtin_convertvector(alu81, long16);\n  long16 alu88 = (cast30-(cast31<<62l));\n  float16 cast32 = __builtin_convertvector((alu88>>42l), float16);\n  float16 alu89 = (cast32*4398046511104.0f);\n  float16 cast33 = __builtin_convertvector(((alu88>>21l)&2097151l), float16);\n  float16 alu90 = (cast33*2097152.0f);\n  float16 alu91 = (alu89+alu90);\n  float16 cast34 = __builtin_convertvector((alu88&2097151l), float16);\n  float16 alu92 = (alu91+cast34);\n  float16 cast35 = __builtin_convertvector((((alu78<<32ul)|(alu77&4294967295ul))>>43ul), float16);\n  float16 alu93 = (cast35*1.1368683772161603e-13f);\n  float16 alu94 = (alu92+alu93);\n  float16 alu95 = (alu94*3.4061216748705226e-19f);\n  float16 alu96 = (alu94*4097.0f);\n  float16 alu97 = (alu96-(alu96-alu94));\n  float16 alu98 = (alu94-alu97);\n  float16 alu99 = (((alu97*3.406131239146355e-19f)-alu95)+(alu97*-9.564275832644382e-25f)+(alu98*3.406131239146355e-19f)+(alu98*-9.564275832644382e-25f)+(alu94*-9.478396428567739e-27f)+((0.0f+(alu90-(alu91-alu89))+(cast34-(alu92-alu91))+(alu93-(alu94-alu92)))*3.4061216748705226e-19f));\n  float16 alu100 = (alu95+alu99);\n  float16 alu101 = (alu34?alu87:alu100);\n  float16 alu102 = (alu101*alu101);\n  float16 alu103 = (0.5f*alu102);\n  float16 alu104 = (1.0f-alu103);\n  float16 alu105 = (alu34?(alu86-(alu87-alu85)):(alu99-(alu100-alu95)));\n  float16 alu106 = (alu102*alu101);\n  float16 alu107 = (((alu82&1)!=0)?(alu104+(((1.0f-alu104)-alu103)+((alu102*alu102*((((((-2.7557314297155244e-07f*alu102)+2.4801587642286904e-05f)*alu102)+-0.0013888889225199819f)*alu102)+0.0416666679084301f))-(alu101*alu105)))):(alu101-(((alu102*((0.5f*alu105)-(alu106*((((2.7557314297155244e-06f*alu102)+-0.00019841270113829523f)*alu102)+0.008333333767950535f))))-alu105)-(alu106*-0.1666666716337204f))));\n  float16 alu108 = (alu107*alu32);\n  float16 alu109 = (((alu82&2)!=0)?(-alu108):alu108);\n  float16 alu110 = ((alu31!=0.0f)?alu109:alu31);\n  float16 alu111 = (alu28?alu110:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu112 = (alu27?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu111);\n  float16 alu113 = (alu26?alu112:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu114 = (alu10+(alu25*0.6931471824645996f)+alu113);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu114, alu114, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu114, alu114, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu114, alu114, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu114, alu114, 12, 13, 14, 15));\n}\n"
1165 Ops.PROGRAM dtypes.void [1162, 1163, 1164] ProgramInfo(params=(%1, %7, %126, %253), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
1166 Ops.SINK dtypes.void [678, 1165]

