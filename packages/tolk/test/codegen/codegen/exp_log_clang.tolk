# tolk D141 D151 D743 golden=0454f85f28212524ceb860e134fef2ef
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
81 Ops.MUL dtypes.f32 [63, 80]
82 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
83 Ops.CAST dtypes.f32 [82] dtypes.f32
84 Ops.ADD dtypes.f32 [81, 83]
85 Ops.MUL dtypes.f32 [84, 80]
86 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
87 Ops.CAST dtypes.f32 [86] dtypes.f32
88 Ops.ADD dtypes.f32 [85, 87]
89 Ops.MUL dtypes.f32 [88, 80]
90 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
91 Ops.CAST dtypes.f32 [90] dtypes.f32
92 Ops.ADD dtypes.f32 [89, 91]
93 Ops.MUL dtypes.f32 [92, 80]
94 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
95 Ops.CAST dtypes.f32 [94] dtypes.f32
96 Ops.ADD dtypes.f32 [93, 95]
97 Ops.MUL dtypes.f32 [96, 80]
98 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
99 Ops.CAST dtypes.f32 [98] dtypes.f32
100 Ops.ADD dtypes.f32 [97, 99]
101 Ops.MUL dtypes.f32 [100, 80]
102 Ops.CONST dtypes.weakfloat [] 1.0
103 Ops.CAST dtypes.f32 [102] dtypes.f32
104 Ops.ADD dtypes.f32 [101, 103]
105 Ops.SHR dtypes.i32 [78, 12]
106 Ops.CONST dtypes.weakint [] 127
107 Ops.CAST dtypes.i32 [106] dtypes.i32
108 Ops.ADD dtypes.i32 [105, 107]
109 Ops.CAST dtypes.u32 [108] dtypes.u32
110 Ops.CONST dtypes.weakint [] 23
111 Ops.CAST dtypes.u32 [110] dtypes.u32
112 Ops.SHL dtypes.u32 [109, 111]
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.BITCAST dtypes.f32 [113] dtypes.f32
115 Ops.MUL dtypes.f32 [104, 114]
116 Ops.CAST dtypes.u32 [78] dtypes.u32
117 Ops.CAST dtypes.u32 [105] dtypes.u32
118 Ops.SUB dtypes.u32 [116, 117]
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.CAST dtypes.u32 [119] dtypes.u32
121 Ops.CAST dtypes.u32 [106] dtypes.u32
122 Ops.ADD dtypes.u32 [120, 121]
123 Ops.CAST dtypes.i32 [122] dtypes.i32
124 Ops.CAST dtypes.u32 [123] dtypes.u32
125 Ops.SHL dtypes.u32 [124, 111]
126 Ops.CAST dtypes.i32 [125] dtypes.i32
127 Ops.BITCAST dtypes.f32 [126] dtypes.f32
128 Ops.MUL dtypes.f32 [115, 127]
129 Ops.WHERE dtypes.f32 [59, 61, 128]
130 Ops.WHERE dtypes.f32 [51, 53, 129]
131 Ops.WHERE dtypes.f32 [46, 48, 130]
132 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
133 Ops.SHRINK dtypes.f32 [132, 3, 5]
134 Ops.LOAD dtypes.f32 [133]
135 Ops.INDEX dtypes.f32 [134, 3]
136 Ops.INDEX dtypes.f32 [134, 12]
137 Ops.INDEX dtypes.f32 [134, 15]
138 Ops.INDEX dtypes.f32 [134, 18]
139 Ops.SHRINK dtypes.f32 [132, 5, 5]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.INDEX dtypes.f32 [140, 3]
142 Ops.INDEX dtypes.f32 [140, 12]
143 Ops.INDEX dtypes.f32 [140, 15]
144 Ops.INDEX dtypes.f32 [140, 18]
145 Ops.SHRINK dtypes.f32 [132, 27, 5]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.INDEX dtypes.f32 [146, 3]
148 Ops.INDEX dtypes.f32 [146, 12]
149 Ops.INDEX dtypes.f32 [146, 15]
150 Ops.INDEX dtypes.f32 [146, 18]
151 Ops.SHRINK dtypes.f32 [132, 35, 5]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.INDEX dtypes.f32 [152, 3]
154 Ops.INDEX dtypes.f32 [152, 12]
155 Ops.INDEX dtypes.f32 [152, 15]
156 Ops.INDEX dtypes.f32 [152, 18]
157 Ops.STACK dtypes.f32 [135, 136, 137, 138, 141, 142, 143, 144, 147, 148, 149, 150, 153, 154, 155, 156]
158 Ops.CMPNE dtypes.bool [157, 157]
159 Ops.CONST dtypes.weakfloat [] -0.0
160 Ops.CAST dtypes.f32 [159] dtypes.f32
161 Ops.CMPLT dtypes.bool [157, 160]
162 Ops.FDIV dtypes.f32 [103, 157]
163 Ops.CMPNE dtypes.bool [162, 66]
164 Ops.CMPNE dtypes.bool [157, 53]
165 Ops.CMPNE dtypes.bool [157, 61]
166 Ops.CONST dtypes.weakfloat [] 1.1754943508222875e-38
167 Ops.CAST dtypes.f32 [166] dtypes.f32
168 Ops.CMPLT dtypes.bool [157, 167]
169 Ops.CONST dtypes.weakfloat [] 1.8446744073709552e+19
170 Ops.CAST dtypes.f32 [169] dtypes.f32
171 Ops.MUL dtypes.f32 [157, 170]
172 Ops.WHERE dtypes.f32 [168, 171, 157]
173 Ops.BITCAST dtypes.i32 [172] dtypes.i32
174 Ops.CAST dtypes.u32 [173] dtypes.u32
175 Ops.CONST dtypes.weakfloat [] 1.4142135381698608
176 Ops.CAST dtypes.f32 [175] dtypes.f32
177 Ops.MUL dtypes.f32 [172, 176]
178 Ops.BITCAST dtypes.i32 [177] dtypes.i32
179 Ops.CAST dtypes.i32 [110] dtypes.i32
180 Ops.SHR dtypes.i32 [178, 179]
181 Ops.CONST dtypes.weakint [] 255
182 Ops.CAST dtypes.i32 [181] dtypes.i32
183 Ops.AND dtypes.i32 [180, 182]
184 Ops.CONST dtypes.weakint [] -127
185 Ops.CAST dtypes.i32 [184] dtypes.i32
186 Ops.ADD dtypes.i32 [183, 185]
187 Ops.CAST dtypes.f32 [186] dtypes.f32
188 Ops.NEG dtypes.f32 [187]
189 Ops.CAST dtypes.i32 [188] dtypes.i32
190 Ops.CAST dtypes.u32 [189] dtypes.u32
191 Ops.SHL dtypes.u32 [190, 111]
192 Ops.CAST dtypes.i32 [191] dtypes.i32
193 Ops.CAST dtypes.u32 [192] dtypes.u32
194 Ops.ADD dtypes.u32 [174, 193]
195 Ops.CAST dtypes.i32 [194] dtypes.i32
196 Ops.BITCAST dtypes.f32 [195] dtypes.f32
197 Ops.CONST dtypes.weakfloat [] -1.0
198 Ops.CAST dtypes.f32 [197] dtypes.f32
199 Ops.ADD dtypes.f32 [196, 198]
200 Ops.MUL dtypes.f32 [75, 199]
201 Ops.MUL dtypes.f32 [200, 199]
202 Ops.SUB dtypes.f32 [199, 201]
203 Ops.BITCAST dtypes.u32 [202] dtypes.u32
204 Ops.CONST dtypes.weakint [] 4294963200
205 Ops.CAST dtypes.u32 [204] dtypes.u32
206 Ops.AND dtypes.u32 [203, 205]
207 Ops.BITCAST dtypes.f32 [206] dtypes.f32
208 Ops.SUB dtypes.f32 [199, 207]
209 Ops.SUB dtypes.f32 [208, 201]
210 Ops.CONST dtypes.weakfloat [] 2.0
211 Ops.CAST dtypes.f32 [210] dtypes.f32
212 Ops.ADD dtypes.f32 [211, 199]
213 Ops.FDIV dtypes.f32 [103, 212]
214 Ops.MUL dtypes.f32 [199, 213]
215 Ops.MUL dtypes.f32 [214, 214]
216 Ops.CONST dtypes.weakfloat [] 0.24279078841209412
217 Ops.CAST dtypes.f32 [216] dtypes.f32
218 Ops.MUL dtypes.f32 [217, 215]
219 Ops.CONST dtypes.weakfloat [] 0.2849878668785095
220 Ops.CAST dtypes.f32 [219] dtypes.f32
221 Ops.ADD dtypes.f32 [218, 220]
222 Ops.MUL dtypes.f32 [221, 215]
223 Ops.CONST dtypes.weakfloat [] 0.40000972151756287
224 Ops.CAST dtypes.f32 [223] dtypes.f32
225 Ops.ADD dtypes.f32 [222, 224]
226 Ops.MUL dtypes.f32 [225, 215]
227 Ops.CONST dtypes.weakfloat [] 0.6666666269302368
228 Ops.CAST dtypes.f32 [227] dtypes.f32
229 Ops.ADD dtypes.f32 [226, 228]
230 Ops.MUL dtypes.f32 [215, 229]
231 Ops.ADD dtypes.f32 [201, 230]
232 Ops.MUL dtypes.f32 [214, 231]
233 Ops.ADD dtypes.f32 [209, 232]
234 Ops.ADD dtypes.f32 [233, 207]
235 Ops.CONST dtypes.weakfloat [] -0.00017605285393074155
236 Ops.CAST dtypes.f32 [235] dtypes.f32
237 Ops.MUL dtypes.f32 [234, 236]
238 Ops.CONST dtypes.weakfloat [] 1.44287109375
239 Ops.CAST dtypes.f32 [238] dtypes.f32
240 Ops.MUL dtypes.f32 [233, 239]
241 Ops.ADD dtypes.f32 [237, 240]
242 Ops.CONST dtypes.weakfloat [] -64.0
243 Ops.CAST dtypes.f32 [242] dtypes.f32
244 Ops.ADD dtypes.f32 [187, 243]
245 Ops.WHERE dtypes.f32 [168, 244, 187]
246 Ops.MUL dtypes.f32 [207, 239]
247 Ops.ADD dtypes.f32 [245, 246]
248 Ops.SUB dtypes.f32 [245, 247]
249 Ops.ADD dtypes.f32 [248, 246]
250 Ops.ADD dtypes.f32 [241, 249]
251 Ops.ADD dtypes.f32 [250, 247]
252 Ops.WHERE dtypes.f32 [165, 251, 61]
253 Ops.WHERE dtypes.f32 [164, 252, 66]
254 Ops.WHERE dtypes.f32 [163, 253, 66]
255 Ops.WHERE dtypes.f32 [161, 48, 254]
256 Ops.WHERE dtypes.f32 [158, 48, 255]
257 Ops.MUL dtypes.f32 [256, 99]
258 Ops.ADD dtypes.f32 [131, 257]
259 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
260 Ops.SHRINK dtypes.f32 [259, 3, 5]
261 Ops.LOAD dtypes.f32 [260]
262 Ops.INDEX dtypes.f32 [261, 3]
263 Ops.INDEX dtypes.f32 [261, 12]
264 Ops.INDEX dtypes.f32 [261, 15]
265 Ops.INDEX dtypes.f32 [261, 18]
266 Ops.SHRINK dtypes.f32 [259, 5, 5]
267 Ops.LOAD dtypes.f32 [266]
268 Ops.INDEX dtypes.f32 [267, 3]
269 Ops.INDEX dtypes.f32 [267, 12]
270 Ops.INDEX dtypes.f32 [267, 15]
271 Ops.INDEX dtypes.f32 [267, 18]
272 Ops.SHRINK dtypes.f32 [259, 27, 5]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.INDEX dtypes.f32 [273, 3]
275 Ops.INDEX dtypes.f32 [273, 12]
276 Ops.INDEX dtypes.f32 [273, 15]
277 Ops.INDEX dtypes.f32 [273, 18]
278 Ops.SHRINK dtypes.f32 [259, 35, 5]
279 Ops.LOAD dtypes.f32 [278]
280 Ops.INDEX dtypes.f32 [279, 3]
281 Ops.INDEX dtypes.f32 [279, 12]
282 Ops.INDEX dtypes.f32 [279, 15]
283 Ops.INDEX dtypes.f32 [279, 18]
284 Ops.STACK dtypes.f32 [262, 263, 264, 265, 268, 269, 270, 271, 274, 275, 276, 277, 280, 281, 282, 283]
285 Ops.CMPNE dtypes.bool [284, 61]
286 Ops.CMPNE dtypes.bool [284, 284]
287 Ops.CMPNE dtypes.bool [284, 66]
288 Ops.WHERE dtypes.f32 [287, 284, 53]
289 Ops.WHERE dtypes.f32 [286, 53, 288]
290 Ops.WHERE dtypes.f32 [285, 289, 53]
291 Ops.CMPNE dtypes.bool [290, 53]
292 Ops.CMPLT dtypes.bool [290, 53]
293 Ops.WHERE dtypes.f32 [292, 198, 103]
294 Ops.MUL dtypes.f32 [290, 293]
295 Ops.CONST dtypes.weakfloat [] 30.0
296 Ops.CAST dtypes.f32 [295] dtypes.f32
297 Ops.CMPLT dtypes.bool [294, 296]
298 Ops.CONST dtypes.weakfloat [] 0.6366197466850281
299 Ops.CAST dtypes.f32 [298] dtypes.f32
300 Ops.MUL dtypes.f32 [294, 299]
301 Ops.CMPLT dtypes.bool [300, 53]
302 Ops.WHERE dtypes.f32 [301, 73, 75]
303 Ops.ADD dtypes.f32 [300, 302]
304 Ops.CAST dtypes.i32 [303] dtypes.i32
305 Ops.BITCAST dtypes.u32 [294] dtypes.u32
306 Ops.CONST dtypes.weakint [] 2155872255
307 Ops.CAST dtypes.u32 [306] dtypes.u32
308 Ops.AND dtypes.u32 [305, 307]
309 Ops.CONST dtypes.weakint [] 1056964608
310 Ops.CAST dtypes.u32 [309] dtypes.u32
311 Ops.OR dtypes.u32 [308, 310]
312 Ops.BITCAST dtypes.f32 [311] dtypes.f32
313 Ops.CONST dtypes.weakfloat [] 16777216.0
314 Ops.CAST dtypes.f32 [313] dtypes.f32
315 Ops.MUL dtypes.f32 [312, 314]
316 Ops.CAST dtypes.u64 [315] dtypes.u64
317 Ops.CONST dtypes.weakint [] 4294967295
318 Ops.CAST dtypes.u64 [317] dtypes.u64
319 Ops.AND dtypes.u64 [316, 318]
320 Ops.SHR dtypes.u32 [305, 111]
321 Ops.CAST dtypes.u32 [181] dtypes.u32
322 Ops.AND dtypes.u32 [320, 321]
323 Ops.CONST dtypes.weakint [] 4294967170
324 Ops.CAST dtypes.u32 [323] dtypes.u32
325 Ops.ADD dtypes.u32 [322, 324]
326 Ops.CAST dtypes.i32 [325] dtypes.i32
327 Ops.CAST dtypes.u32 [326] dtypes.u32
328 Ops.CONST dtypes.weakint [] 104
329 Ops.CAST dtypes.u32 [328] dtypes.u32
330 Ops.ADD dtypes.u32 [327, 329]
331 Ops.CAST dtypes.i32 [330] dtypes.i32
332 Ops.CMPLT dtypes.bool [331, 3]
333 Ops.WHERE dtypes.i32 [332, 3, 331]
334 Ops.CONST dtypes.weakint [] 5
335 Ops.CAST dtypes.i32 [334] dtypes.i32
336 Ops.SHR dtypes.i32 [333, 335]
337 Ops.AND dtypes.i32 [336, 12]
338 Ops.CMPNE dtypes.bool [337, 3]
339 Ops.AND dtypes.i32 [336, 15]
340 Ops.CMPNE dtypes.bool [339, 3]
341 Ops.AND dtypes.i32 [336, 5]
342 Ops.CMPNE dtypes.bool [341, 3]
343 Ops.CONST dtypes.weakint [] 2102212464
344 Ops.CAST dtypes.u64 [343] dtypes.u64
345 Ops.CAST dtypes.u64 [2] dtypes.u64
346 Ops.WHERE dtypes.u64 [342, 344, 345]
347 Ops.CONST dtypes.weakint [] 2475754826
348 Ops.CAST dtypes.u64 [347] dtypes.u64
349 Ops.WHERE dtypes.u64 [342, 348, 345]
350 Ops.WHERE dtypes.u64 [340, 346, 349]
351 Ops.CONST dtypes.weakint [] 2131351028
352 Ops.CAST dtypes.u64 [351] dtypes.u64
353 Ops.WHERE dtypes.u64 [342, 352, 345]
354 Ops.CONST dtypes.weakint [] 683565275
355 Ops.CAST dtypes.u64 [354] dtypes.u64
356 Ops.WHERE dtypes.u64 [342, 355, 345]
357 Ops.WHERE dtypes.u64 [340, 353, 356]
358 Ops.WHERE dtypes.u64 [338, 350, 357]
359 Ops.CONST dtypes.weakint [] 31
360 Ops.CAST dtypes.i32 [359] dtypes.i32
361 Ops.AND dtypes.i32 [333, 360]
362 Ops.CAST dtypes.u64 [361] dtypes.u64
363 Ops.SHL dtypes.u64 [358, 362]
364 Ops.CONST dtypes.weakint [] 920167782
365 Ops.CAST dtypes.u64 [364] dtypes.u64
366 Ops.WHERE dtypes.u64 [342, 365, 355]
367 Ops.WHERE dtypes.u64 [340, 366, 353]
368 Ops.WHERE dtypes.u64 [338, 367, 350]
369 Ops.CONST dtypes.weakint [] 32
370 Ops.CAST dtypes.u64 [369] dtypes.u64
371 Ops.SUB dtypes.u64 [370, 362]
372 Ops.SHR dtypes.u64 [368, 371]
373 Ops.OR dtypes.u64 [363, 372]
374 Ops.AND dtypes.u64 [373, 318]
375 Ops.MUL dtypes.u64 [319, 374]
376 Ops.AND dtypes.u64 [375, 318]
377 Ops.SHL dtypes.u64 [368, 362]
378 Ops.CONST dtypes.weakint [] 1326507024
379 Ops.CAST dtypes.u64 [378] dtypes.u64
380 Ops.WHERE dtypes.u64 [342, 379, 348]
381 Ops.WHERE dtypes.u64 [340, 380, 346]
382 Ops.WHERE dtypes.u64 [338, 381, 367]
383 Ops.SHR dtypes.u64 [382, 371]
384 Ops.OR dtypes.u64 [377, 383]
385 Ops.AND dtypes.u64 [384, 318]
386 Ops.MUL dtypes.u64 [319, 385]
387 Ops.SHR dtypes.u64 [386, 370]
388 Ops.ADD dtypes.u64 [376, 387]
389 Ops.AND dtypes.u64 [386, 318]
390 Ops.SHL dtypes.u64 [382, 362]
391 Ops.CONST dtypes.weakint [] 2140428522
392 Ops.CAST dtypes.u64 [391] dtypes.u64
393 Ops.WHERE dtypes.u64 [342, 392, 352]
394 Ops.WHERE dtypes.u64 [340, 393, 366]
395 Ops.WHERE dtypes.u64 [338, 394, 381]
396 Ops.SHR dtypes.u64 [395, 371]
397 Ops.OR dtypes.u64 [390, 396]
398 Ops.AND dtypes.u64 [397, 318]
399 Ops.MUL dtypes.u64 [319, 398]
400 Ops.SHR dtypes.u64 [399, 370]
401 Ops.ADD dtypes.u64 [389, 400]
402 Ops.AND dtypes.u64 [399, 318]
403 Ops.SHL dtypes.u64 [395, 362]
404 Ops.CONST dtypes.weakint [] 4155437400
405 Ops.CAST dtypes.u64 [404] dtypes.u64
406 Ops.WHERE dtypes.u64 [342, 405, 344]
407 Ops.WHERE dtypes.u64 [340, 406, 380]
408 Ops.WHERE dtypes.u64 [338, 407, 394]
409 Ops.SHR dtypes.u64 [408, 371]
410 Ops.OR dtypes.u64 [403, 409]
411 Ops.AND dtypes.u64 [410, 318]
412 Ops.MUL dtypes.u64 [319, 411]
413 Ops.SHR dtypes.u64 [412, 370]
414 Ops.ADD dtypes.u64 [402, 413]
415 Ops.AND dtypes.u64 [412, 318]
416 Ops.SHL dtypes.u64 [408, 362]
417 Ops.CONST dtypes.weakint [] 1841896334
418 Ops.CAST dtypes.u64 [417] dtypes.u64
419 Ops.WHERE dtypes.u64 [342, 418, 365]
420 Ops.WHERE dtypes.u64 [340, 419, 393]
421 Ops.WHERE dtypes.u64 [338, 420, 407]
422 Ops.SHR dtypes.u64 [421, 371]
423 Ops.OR dtypes.u64 [416, 422]
424 Ops.AND dtypes.u64 [423, 318]
425 Ops.MUL dtypes.u64 [319, 424]
426 Ops.SHR dtypes.u64 [425, 370]
427 Ops.ADD dtypes.u64 [415, 426]
428 Ops.AND dtypes.u64 [425, 318]
429 Ops.SHL dtypes.u64 [421, 362]
430 Ops.CONST dtypes.weakint [] 2425582776
431 Ops.CAST dtypes.u64 [430] dtypes.u64
432 Ops.WHERE dtypes.u64 [342, 431, 379]
433 Ops.WHERE dtypes.u64 [340, 432, 406]
434 Ops.WHERE dtypes.u64 [338, 433, 420]
435 Ops.SHR dtypes.u64 [434, 371]
436 Ops.OR dtypes.u64 [429, 435]
437 Ops.AND dtypes.u64 [436, 318]
438 Ops.MUL dtypes.u64 [319, 437]
439 Ops.SHR dtypes.u64 [438, 370]
440 Ops.ADD dtypes.u64 [428, 439]
441 Ops.AND dtypes.u64 [438, 318]
442 Ops.SHL dtypes.u64 [434, 362]
443 Ops.CONST dtypes.weakint [] 26364858
444 Ops.CAST dtypes.u64 [443] dtypes.u64
445 Ops.WHERE dtypes.u64 [342, 444, 392]
446 Ops.WHERE dtypes.u64 [340, 445, 419]
447 Ops.WHERE dtypes.u64 [338, 446, 433]
448 Ops.SHR dtypes.u64 [447, 371]
449 Ops.OR dtypes.u64 [442, 448]
450 Ops.AND dtypes.u64 [449, 318]
451 Ops.MUL dtypes.u64 [319, 450]
452 Ops.SHR dtypes.u64 [451, 370]
453 Ops.ADD dtypes.u64 [441, 452]
454 Ops.ADD dtypes.u64 [453, 345]
455 Ops.SHR dtypes.u64 [454, 370]
456 Ops.ADD dtypes.u64 [440, 455]
457 Ops.SHR dtypes.u64 [456, 370]
458 Ops.ADD dtypes.u64 [427, 457]
459 Ops.SHR dtypes.u64 [458, 370]
460 Ops.ADD dtypes.u64 [414, 459]
461 Ops.SHR dtypes.u64 [460, 370]
462 Ops.ADD dtypes.u64 [401, 461]
463 Ops.SHR dtypes.u64 [462, 370]
464 Ops.ADD dtypes.u64 [388, 463]
465 Ops.SHL dtypes.u64 [464, 370]
466 Ops.AND dtypes.u64 [462, 318]
467 Ops.OR dtypes.u64 [465, 466]
468 Ops.CONST dtypes.weakint [] 62
469 Ops.CAST dtypes.u64 [468] dtypes.u64
470 Ops.SHR dtypes.u64 [467, 469]
471 Ops.CONST dtypes.weakint [] 61
472 Ops.CAST dtypes.u64 [471] dtypes.u64
473 Ops.SHR dtypes.u64 [467, 472]
474 Ops.CAST dtypes.u64 [11] dtypes.u64
475 Ops.AND dtypes.u64 [473, 474]
476 Ops.ADD dtypes.u64 [470, 475]
477 Ops.CAST dtypes.i32 [476] dtypes.i32
478 Ops.WHERE dtypes.i32 [297, 304, 477]
479 Ops.AND dtypes.i32 [478, 15]
480 Ops.CMPNE dtypes.bool [479, 3]
481 Ops.AND dtypes.i32 [478, 12]
482 Ops.CMPNE dtypes.bool [481, 3]
483 Ops.CAST dtypes.f32 [304] dtypes.f32
484 Ops.CONST dtypes.weakfloat [] -0.00048351287841796875
485 Ops.CAST dtypes.f32 [484] dtypes.f32
486 Ops.MUL dtypes.f32 [483, 485]
487 Ops.CONST dtypes.weakfloat [] -1.5703125
488 Ops.CAST dtypes.f32 [487] dtypes.f32
489 Ops.MUL dtypes.f32 [483, 488]
490 Ops.ADD dtypes.f32 [489, 294]
491 Ops.ADD dtypes.f32 [486, 490]
492 Ops.CONST dtypes.weakfloat [] -3.1385570764541626e-07
493 Ops.CAST dtypes.f32 [492] dtypes.f32
494 Ops.MUL dtypes.f32 [483, 493]
495 Ops.ADD dtypes.f32 [491, 494]
496 Ops.SUB dtypes.f32 [495, 491]
497 Ops.SUB dtypes.f32 [494, 496]
498 Ops.CONST dtypes.weakfloat [] -6.07710062827671e-11
499 Ops.CAST dtypes.f32 [498] dtypes.f32
500 Ops.MUL dtypes.f32 [483, 499]
501 Ops.ADD dtypes.f32 [497, 500]
502 Ops.ADD dtypes.f32 [495, 501]
503 Ops.CONST dtypes.weakint [] 4611686018427387903
504 Ops.CAST dtypes.u64 [503] dtypes.u64
505 Ops.AND dtypes.u64 [467, 504]
506 Ops.CAST dtypes.i64 [505] dtypes.i64
507 Ops.CAST dtypes.i64 [475] dtypes.i64
508 Ops.CAST dtypes.i64 [468] dtypes.i64
509 Ops.SHL dtypes.i64 [507, 508]
510 Ops.SUB dtypes.i64 [506, 509]
511 Ops.CONST dtypes.weakint [] 42
512 Ops.CAST dtypes.i64 [511] dtypes.i64
513 Ops.SHR dtypes.i64 [510, 512]
514 Ops.CAST dtypes.f32 [513] dtypes.f32
515 Ops.CONST dtypes.weakfloat [] 4398046511104.0
516 Ops.CAST dtypes.f32 [515] dtypes.f32
517 Ops.MUL dtypes.f32 [514, 516]
518 Ops.CONST dtypes.weakint [] 21
519 Ops.CAST dtypes.i64 [518] dtypes.i64
520 Ops.SHR dtypes.i64 [510, 519]
521 Ops.CONST dtypes.weakint [] 2097151
522 Ops.CAST dtypes.i64 [521] dtypes.i64
523 Ops.AND dtypes.i64 [520, 522]
524 Ops.CAST dtypes.f32 [523] dtypes.f32
525 Ops.CONST dtypes.weakfloat [] 2097152.0
526 Ops.CAST dtypes.f32 [525] dtypes.f32
527 Ops.MUL dtypes.f32 [524, 526]
528 Ops.ADD dtypes.f32 [517, 527]
529 Ops.AND dtypes.i64 [510, 522]
530 Ops.CAST dtypes.f32 [529] dtypes.f32
531 Ops.ADD dtypes.f32 [528, 530]
532 Ops.SHL dtypes.u64 [460, 370]
533 Ops.AND dtypes.u64 [458, 318]
534 Ops.OR dtypes.u64 [532, 533]
535 Ops.CONST dtypes.weakint [] 43
536 Ops.CAST dtypes.u64 [535] dtypes.u64
537 Ops.SHR dtypes.u64 [534, 536]
538 Ops.CAST dtypes.f32 [537] dtypes.f32
539 Ops.CONST dtypes.weakfloat [] 1.1368683772161603e-13
540 Ops.CAST dtypes.f32 [539] dtypes.f32
541 Ops.MUL dtypes.f32 [538, 540]
542 Ops.ADD dtypes.f32 [531, 541]
543 Ops.CONST dtypes.weakfloat [] 3.4061216748705226e-19
544 Ops.CAST dtypes.f32 [543] dtypes.f32
545 Ops.MUL dtypes.f32 [542, 544]
546 Ops.CONST dtypes.weakfloat [] 4097.0
547 Ops.CAST dtypes.f32 [546] dtypes.f32
548 Ops.MUL dtypes.f32 [542, 547]
549 Ops.SUB dtypes.f32 [548, 542]
550 Ops.SUB dtypes.f32 [548, 549]
551 Ops.CONST dtypes.weakfloat [] 3.406131239146355e-19
552 Ops.CAST dtypes.f32 [551] dtypes.f32
553 Ops.MUL dtypes.f32 [550, 552]
554 Ops.SUB dtypes.f32 [553, 545]
555 Ops.CONST dtypes.weakfloat [] -9.564275832644382e-25
556 Ops.CAST dtypes.f32 [555] dtypes.f32
557 Ops.MUL dtypes.f32 [550, 556]
558 Ops.ADD dtypes.f32 [554, 557]
559 Ops.SUB dtypes.f32 [542, 550]
560 Ops.MUL dtypes.f32 [559, 552]
561 Ops.ADD dtypes.f32 [558, 560]
562 Ops.MUL dtypes.f32 [559, 556]
563 Ops.ADD dtypes.f32 [561, 562]
564 Ops.CONST dtypes.weakfloat [] -9.478396428567739e-27
565 Ops.CAST dtypes.f32 [564] dtypes.f32
566 Ops.MUL dtypes.f32 [542, 565]
567 Ops.ADD dtypes.f32 [563, 566]
568 Ops.SUB dtypes.f32 [528, 517]
569 Ops.SUB dtypes.f32 [527, 568]
570 Ops.ADD dtypes.f32 [53, 569]
571 Ops.SUB dtypes.f32 [531, 528]
572 Ops.SUB dtypes.f32 [530, 571]
573 Ops.ADD dtypes.f32 [570, 572]
574 Ops.SUB dtypes.f32 [542, 531]
575 Ops.SUB dtypes.f32 [541, 574]
576 Ops.ADD dtypes.f32 [573, 575]
577 Ops.MUL dtypes.f32 [576, 544]
578 Ops.ADD dtypes.f32 [567, 577]
579 Ops.ADD dtypes.f32 [545, 578]
580 Ops.WHERE dtypes.f32 [297, 502, 579]
581 Ops.MUL dtypes.f32 [580, 580]
582 Ops.MUL dtypes.f32 [75, 581]
583 Ops.SUB dtypes.f32 [103, 582]
584 Ops.SUB dtypes.f32 [103, 583]
585 Ops.SUB dtypes.f32 [584, 582]
586 Ops.MUL dtypes.f32 [581, 581]
587 Ops.CONST dtypes.weakfloat [] -2.7557314297155244e-07
588 Ops.CAST dtypes.f32 [587] dtypes.f32
589 Ops.MUL dtypes.f32 [588, 581]
590 Ops.CONST dtypes.weakfloat [] 2.4801587642286904e-05
591 Ops.CAST dtypes.f32 [590] dtypes.f32
592 Ops.ADD dtypes.f32 [589, 591]
593 Ops.MUL dtypes.f32 [592, 581]
594 Ops.CONST dtypes.weakfloat [] -0.0013888889225199819
595 Ops.CAST dtypes.f32 [594] dtypes.f32
596 Ops.ADD dtypes.f32 [593, 595]
597 Ops.MUL dtypes.f32 [596, 581]
598 Ops.CONST dtypes.weakfloat [] 0.0416666679084301
599 Ops.CAST dtypes.f32 [598] dtypes.f32
600 Ops.ADD dtypes.f32 [597, 599]
601 Ops.MUL dtypes.f32 [586, 600]
602 Ops.SUB dtypes.f32 [502, 495]
603 Ops.SUB dtypes.f32 [501, 602]
604 Ops.SUB dtypes.f32 [579, 545]
605 Ops.SUB dtypes.f32 [578, 604]
606 Ops.WHERE dtypes.f32 [297, 603, 605]
607 Ops.MUL dtypes.f32 [580, 606]
608 Ops.SUB dtypes.f32 [601, 607]
609 Ops.ADD dtypes.f32 [585, 608]
610 Ops.ADD dtypes.f32 [583, 609]
611 Ops.MUL dtypes.f32 [75, 606]
612 Ops.MUL dtypes.f32 [581, 580]
613 Ops.CONST dtypes.weakfloat [] 2.7557314297155244e-06
614 Ops.CAST dtypes.f32 [613] dtypes.f32
615 Ops.MUL dtypes.f32 [614, 581]
616 Ops.CONST dtypes.weakfloat [] -0.00019841270113829523
617 Ops.CAST dtypes.f32 [616] dtypes.f32
618 Ops.ADD dtypes.f32 [615, 617]
619 Ops.MUL dtypes.f32 [618, 581]
620 Ops.CONST dtypes.weakfloat [] 0.008333333767950535
621 Ops.CAST dtypes.f32 [620] dtypes.f32
622 Ops.ADD dtypes.f32 [619, 621]
623 Ops.MUL dtypes.f32 [612, 622]
624 Ops.SUB dtypes.f32 [611, 623]
625 Ops.MUL dtypes.f32 [581, 624]
626 Ops.SUB dtypes.f32 [625, 606]
627 Ops.CONST dtypes.weakfloat [] -0.1666666716337204
628 Ops.CAST dtypes.f32 [627] dtypes.f32
629 Ops.MUL dtypes.f32 [612, 628]
630 Ops.SUB dtypes.f32 [626, 629]
631 Ops.SUB dtypes.f32 [580, 630]
632 Ops.WHERE dtypes.f32 [482, 610, 631]
633 Ops.MUL dtypes.f32 [632, 293]
634 Ops.NEG dtypes.f32 [633]
635 Ops.WHERE dtypes.f32 [480, 634, 633]
636 Ops.WHERE dtypes.f32 [291, 635, 290]
637 Ops.WHERE dtypes.f32 [287, 636, 48]
638 Ops.WHERE dtypes.f32 [286, 48, 637]
639 Ops.WHERE dtypes.f32 [285, 638, 48]
640 Ops.ADD dtypes.f32 [258, 639]
641 Ops.INDEX dtypes.f32 [640, 3]
642 Ops.INDEX dtypes.f32 [640, 12]
643 Ops.INDEX dtypes.f32 [640, 15]
644 Ops.INDEX dtypes.f32 [640, 18]
645 Ops.STACK dtypes.f32 [641, 642, 643, 644]
646 Ops.STORE dtypes.void [6, 645]
647 Ops.SHRINK dtypes.f32 [1, 5, 5]
648 Ops.INDEX dtypes.f32 [640, 5]
649 Ops.INDEX dtypes.f32 [640, 335]
650 Ops.CONST dtypes.weakint [] 6
651 Ops.CAST dtypes.i32 [650] dtypes.i32
652 Ops.INDEX dtypes.f32 [640, 651]
653 Ops.CONST dtypes.weakint [] 7
654 Ops.CAST dtypes.i32 [653] dtypes.i32
655 Ops.INDEX dtypes.f32 [640, 654]
656 Ops.STACK dtypes.f32 [648, 649, 652, 655]
657 Ops.STORE dtypes.void [647, 656]
658 Ops.SHRINK dtypes.f32 [1, 27, 5]
659 Ops.INDEX dtypes.f32 [640, 27]
660 Ops.CONST dtypes.weakint [] 9
661 Ops.CAST dtypes.i32 [660] dtypes.i32
662 Ops.INDEX dtypes.f32 [640, 661]
663 Ops.CONST dtypes.weakint [] 10
664 Ops.CAST dtypes.i32 [663] dtypes.i32
665 Ops.INDEX dtypes.f32 [640, 664]
666 Ops.CONST dtypes.weakint [] 11
667 Ops.CAST dtypes.i32 [666] dtypes.i32
668 Ops.INDEX dtypes.f32 [640, 667]
669 Ops.STACK dtypes.f32 [659, 662, 665, 668]
670 Ops.STORE dtypes.void [658, 669]
671 Ops.SHRINK dtypes.f32 [1, 35, 5]
672 Ops.INDEX dtypes.f32 [640, 35]
673 Ops.CONST dtypes.weakint [] 13
674 Ops.CAST dtypes.i32 [673] dtypes.i32
675 Ops.INDEX dtypes.f32 [640, 674]
676 Ops.CONST dtypes.weakint [] 14
677 Ops.CAST dtypes.i32 [676] dtypes.i32
678 Ops.INDEX dtypes.f32 [640, 677]
679 Ops.CONST dtypes.weakint [] 15
680 Ops.CAST dtypes.i32 [679] dtypes.i32
681 Ops.INDEX dtypes.f32 [640, 680]
682 Ops.STACK dtypes.f32 [672, 675, 678, 681]
683 Ops.STORE dtypes.void [671, 682]
684 Ops.SINK dtypes.void [646, 646, 646, 646, 657, 657, 657, 657, 670, 670, 670, 670, 683, 683, 683, 683] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
685 Ops.PARAM dtypes.u8 [369] ParamArg(slot=0, dtype=dtypes.u8, name="args")
686 Ops.BITCAST dtypes.u64 [685] dtypes.u64
687 Ops.INDEX dtypes.u64 [686, 3]
688 Ops.LOAD dtypes.u64 [687]
689 Ops.REFPARAM dtypes.f32 [0, 688] ParamArg(slot=0, dtype=dtypes.f32)
690 Ops.SHRINK dtypes.f32 [689, 3, 5]
691 Ops.INDEX dtypes.u64 [686, 12]
692 Ops.LOAD dtypes.u64 [691]
693 Ops.REFPARAM dtypes.f32 [0, 692] ParamArg(slot=1, dtype=dtypes.f32)
694 Ops.SHRINK dtypes.f32 [693, 3, 5]
695 Ops.LOAD dtypes.f32 [694]
696 Ops.INDEX dtypes.f32 [695, 3]
697 Ops.INDEX dtypes.f32 [695, 12]
698 Ops.INDEX dtypes.f32 [695, 15]
699 Ops.INDEX dtypes.f32 [695, 18]
700 Ops.SHRINK dtypes.f32 [693, 5, 5]
701 Ops.LOAD dtypes.f32 [700]
702 Ops.INDEX dtypes.f32 [701, 3]
703 Ops.INDEX dtypes.f32 [701, 12]
704 Ops.INDEX dtypes.f32 [701, 15]
705 Ops.INDEX dtypes.f32 [701, 18]
706 Ops.SHRINK dtypes.f32 [693, 27, 5]
707 Ops.LOAD dtypes.f32 [706]
708 Ops.INDEX dtypes.f32 [707, 3]
709 Ops.INDEX dtypes.f32 [707, 12]
710 Ops.INDEX dtypes.f32 [707, 15]
711 Ops.INDEX dtypes.f32 [707, 18]
712 Ops.SHRINK dtypes.f32 [693, 35, 5]
713 Ops.LOAD dtypes.f32 [712]
714 Ops.INDEX dtypes.f32 [713, 3]
715 Ops.INDEX dtypes.f32 [713, 12]
716 Ops.INDEX dtypes.f32 [713, 15]
717 Ops.INDEX dtypes.f32 [713, 18]
718 Ops.STACK dtypes.f32 [696, 697, 698, 699, 702, 703, 704, 705, 708, 709, 710, 711, 714, 715, 716, 717]
719 Ops.MUL dtypes.f32 [718, 44]
720 Ops.CMPNE dtypes.bool [719, 719]
721 Ops.CMPLT dtypes.bool [719, 50]
722 Ops.CMPLT dtypes.bool [719, 55]
723 Ops.CMPEQ dtypes.bool [722, 58]
724 Ops.CMPNE dtypes.bool [719, 61]
725 Ops.CMPNE dtypes.bool [719, 66]
726 Ops.WHERE dtypes.f32 [725, 719, 53]
727 Ops.WHERE dtypes.f32 [720, 53, 726]
728 Ops.WHERE dtypes.f32 [724, 727, 53]
729 Ops.CMPLT dtypes.bool [728, 53]
730 Ops.WHERE dtypes.f32 [729, 73, 75]
731 Ops.ADD dtypes.f32 [728, 730]
732 Ops.CAST dtypes.i32 [731] dtypes.i32
733 Ops.CAST dtypes.f32 [732] dtypes.f32
734 Ops.SUB dtypes.f32 [728, 733]
735 Ops.MUL dtypes.f32 [63, 734]
736 Ops.ADD dtypes.f32 [735, 83]
737 Ops.MUL dtypes.f32 [736, 734]
738 Ops.ADD dtypes.f32 [737, 87]
739 Ops.MUL dtypes.f32 [738, 734]
740 Ops.ADD dtypes.f32 [739, 91]
741 Ops.MUL dtypes.f32 [740, 734]
742 Ops.ADD dtypes.f32 [741, 95]
743 Ops.MUL dtypes.f32 [742, 734]
744 Ops.ADD dtypes.f32 [743, 99]
745 Ops.MUL dtypes.f32 [744, 734]
746 Ops.ADD dtypes.f32 [745, 103]
747 Ops.SHR dtypes.i32 [732, 12]
748 Ops.ADD dtypes.i32 [747, 107]
749 Ops.CAST dtypes.u32 [748] dtypes.u32
750 Ops.SHL dtypes.u32 [749, 111]
751 Ops.CAST dtypes.i32 [750] dtypes.i32
752 Ops.BITCAST dtypes.f32 [751] dtypes.f32
753 Ops.MUL dtypes.f32 [746, 752]
754 Ops.CAST dtypes.u32 [732] dtypes.u32
755 Ops.CAST dtypes.u32 [747] dtypes.u32
756 Ops.SUB dtypes.u32 [754, 755]
757 Ops.CAST dtypes.i32 [756] dtypes.i32
758 Ops.CAST dtypes.u32 [757] dtypes.u32
759 Ops.ADD dtypes.u32 [758, 121]
760 Ops.CAST dtypes.i32 [759] dtypes.i32
761 Ops.CAST dtypes.u32 [760] dtypes.u32
762 Ops.SHL dtypes.u32 [761, 111]
763 Ops.CAST dtypes.i32 [762] dtypes.i32
764 Ops.BITCAST dtypes.f32 [763] dtypes.f32
765 Ops.MUL dtypes.f32 [753, 764]
766 Ops.WHERE dtypes.f32 [723, 61, 765]
767 Ops.WHERE dtypes.f32 [721, 53, 766]
768 Ops.WHERE dtypes.f32 [720, 48, 767]
769 Ops.INDEX dtypes.u64 [686, 15]
770 Ops.LOAD dtypes.u64 [769]
771 Ops.REFPARAM dtypes.f32 [0, 770] ParamArg(slot=2, dtype=dtypes.f32)
772 Ops.SHRINK dtypes.f32 [771, 3, 5]
773 Ops.LOAD dtypes.f32 [772]
774 Ops.INDEX dtypes.f32 [773, 3]
775 Ops.INDEX dtypes.f32 [773, 12]
776 Ops.INDEX dtypes.f32 [773, 15]
777 Ops.INDEX dtypes.f32 [773, 18]
778 Ops.SHRINK dtypes.f32 [771, 5, 5]
779 Ops.LOAD dtypes.f32 [778]
780 Ops.INDEX dtypes.f32 [779, 3]
781 Ops.INDEX dtypes.f32 [779, 12]
782 Ops.INDEX dtypes.f32 [779, 15]
783 Ops.INDEX dtypes.f32 [779, 18]
784 Ops.SHRINK dtypes.f32 [771, 27, 5]
785 Ops.LOAD dtypes.f32 [784]
786 Ops.INDEX dtypes.f32 [785, 3]
787 Ops.INDEX dtypes.f32 [785, 12]
788 Ops.INDEX dtypes.f32 [785, 15]
789 Ops.INDEX dtypes.f32 [785, 18]
790 Ops.SHRINK dtypes.f32 [771, 35, 5]
791 Ops.LOAD dtypes.f32 [790]
792 Ops.INDEX dtypes.f32 [791, 3]
793 Ops.INDEX dtypes.f32 [791, 12]
794 Ops.INDEX dtypes.f32 [791, 15]
795 Ops.INDEX dtypes.f32 [791, 18]
796 Ops.STACK dtypes.f32 [774, 775, 776, 777, 780, 781, 782, 783, 786, 787, 788, 789, 792, 793, 794, 795]
797 Ops.CMPNE dtypes.bool [796, 796]
798 Ops.CMPLT dtypes.bool [796, 160]
799 Ops.FDIV dtypes.f32 [103, 796]
800 Ops.CMPNE dtypes.bool [799, 66]
801 Ops.CMPNE dtypes.bool [796, 53]
802 Ops.CMPNE dtypes.bool [796, 61]
803 Ops.CMPLT dtypes.bool [796, 167]
804 Ops.MUL dtypes.f32 [796, 170]
805 Ops.WHERE dtypes.f32 [803, 804, 796]
806 Ops.BITCAST dtypes.i32 [805] dtypes.i32
807 Ops.CAST dtypes.u32 [806] dtypes.u32
808 Ops.MUL dtypes.f32 [805, 176]
809 Ops.BITCAST dtypes.i32 [808] dtypes.i32
810 Ops.SHR dtypes.i32 [809, 179]
811 Ops.AND dtypes.i32 [810, 182]
812 Ops.ADD dtypes.i32 [811, 185]
813 Ops.CAST dtypes.f32 [812] dtypes.f32
814 Ops.NEG dtypes.f32 [813]
815 Ops.CAST dtypes.i32 [814] dtypes.i32
816 Ops.CAST dtypes.u32 [815] dtypes.u32
817 Ops.SHL dtypes.u32 [816, 111]
818 Ops.CAST dtypes.i32 [817] dtypes.i32
819 Ops.CAST dtypes.u32 [818] dtypes.u32
820 Ops.ADD dtypes.u32 [807, 819]
821 Ops.CAST dtypes.i32 [820] dtypes.i32
822 Ops.BITCAST dtypes.f32 [821] dtypes.f32
823 Ops.ADD dtypes.f32 [822, 198]
824 Ops.MUL dtypes.f32 [75, 823]
825 Ops.MUL dtypes.f32 [824, 823]
826 Ops.SUB dtypes.f32 [823, 825]
827 Ops.BITCAST dtypes.u32 [826] dtypes.u32
828 Ops.AND dtypes.u32 [827, 205]
829 Ops.BITCAST dtypes.f32 [828] dtypes.f32
830 Ops.SUB dtypes.f32 [823, 829]
831 Ops.SUB dtypes.f32 [830, 825]
832 Ops.ADD dtypes.f32 [211, 823]
833 Ops.FDIV dtypes.f32 [103, 832]
834 Ops.MUL dtypes.f32 [823, 833]
835 Ops.MUL dtypes.f32 [834, 834]
836 Ops.MUL dtypes.f32 [217, 835]
837 Ops.ADD dtypes.f32 [836, 220]
838 Ops.MUL dtypes.f32 [837, 835]
839 Ops.ADD dtypes.f32 [838, 224]
840 Ops.MUL dtypes.f32 [839, 835]
841 Ops.ADD dtypes.f32 [840, 228]
842 Ops.MUL dtypes.f32 [835, 841]
843 Ops.ADD dtypes.f32 [825, 842]
844 Ops.MUL dtypes.f32 [834, 843]
845 Ops.ADD dtypes.f32 [831, 844]
846 Ops.ADD dtypes.f32 [845, 829]
847 Ops.MUL dtypes.f32 [846, 236]
848 Ops.MUL dtypes.f32 [845, 239]
849 Ops.ADD dtypes.f32 [847, 848]
850 Ops.ADD dtypes.f32 [813, 243]
851 Ops.WHERE dtypes.f32 [803, 850, 813]
852 Ops.MUL dtypes.f32 [829, 239]
853 Ops.ADD dtypes.f32 [851, 852]
854 Ops.SUB dtypes.f32 [851, 853]
855 Ops.ADD dtypes.f32 [854, 852]
856 Ops.ADD dtypes.f32 [849, 855]
857 Ops.ADD dtypes.f32 [856, 853]
858 Ops.WHERE dtypes.f32 [802, 857, 61]
859 Ops.WHERE dtypes.f32 [801, 858, 66]
860 Ops.WHERE dtypes.f32 [800, 859, 66]
861 Ops.WHERE dtypes.f32 [798, 48, 860]
862 Ops.WHERE dtypes.f32 [797, 48, 861]
863 Ops.MUL dtypes.f32 [862, 99]
864 Ops.ADD dtypes.f32 [768, 863]
865 Ops.INDEX dtypes.u64 [686, 18]
866 Ops.LOAD dtypes.u64 [865]
867 Ops.REFPARAM dtypes.f32 [0, 866] ParamArg(slot=3, dtype=dtypes.f32)
868 Ops.SHRINK dtypes.f32 [867, 3, 5]
869 Ops.LOAD dtypes.f32 [868]
870 Ops.INDEX dtypes.f32 [869, 3]
871 Ops.INDEX dtypes.f32 [869, 12]
872 Ops.INDEX dtypes.f32 [869, 15]
873 Ops.INDEX dtypes.f32 [869, 18]
874 Ops.SHRINK dtypes.f32 [867, 5, 5]
875 Ops.LOAD dtypes.f32 [874]
876 Ops.INDEX dtypes.f32 [875, 3]
877 Ops.INDEX dtypes.f32 [875, 12]
878 Ops.INDEX dtypes.f32 [875, 15]
879 Ops.INDEX dtypes.f32 [875, 18]
880 Ops.SHRINK dtypes.f32 [867, 27, 5]
881 Ops.LOAD dtypes.f32 [880]
882 Ops.INDEX dtypes.f32 [881, 3]
883 Ops.INDEX dtypes.f32 [881, 12]
884 Ops.INDEX dtypes.f32 [881, 15]
885 Ops.INDEX dtypes.f32 [881, 18]
886 Ops.SHRINK dtypes.f32 [867, 35, 5]
887 Ops.LOAD dtypes.f32 [886]
888 Ops.INDEX dtypes.f32 [887, 3]
889 Ops.INDEX dtypes.f32 [887, 12]
890 Ops.INDEX dtypes.f32 [887, 15]
891 Ops.INDEX dtypes.f32 [887, 18]
892 Ops.STACK dtypes.f32 [870, 871, 872, 873, 876, 877, 878, 879, 882, 883, 884, 885, 888, 889, 890, 891]
893 Ops.CMPNE dtypes.bool [892, 61]
894 Ops.CMPNE dtypes.bool [892, 892]
895 Ops.CMPNE dtypes.bool [892, 66]
896 Ops.WHERE dtypes.f32 [895, 892, 53]
897 Ops.WHERE dtypes.f32 [894, 53, 896]
898 Ops.WHERE dtypes.f32 [893, 897, 53]
899 Ops.CMPNE dtypes.bool [898, 53]
900 Ops.CMPLT dtypes.bool [898, 53]
901 Ops.WHERE dtypes.f32 [900, 198, 103]
902 Ops.MUL dtypes.f32 [898, 901]
903 Ops.CMPLT dtypes.bool [902, 296]
904 Ops.MUL dtypes.f32 [902, 299]
905 Ops.CMPLT dtypes.bool [904, 53]
906 Ops.WHERE dtypes.f32 [905, 73, 75]
907 Ops.ADD dtypes.f32 [904, 906]
908 Ops.CAST dtypes.i32 [907] dtypes.i32
909 Ops.BITCAST dtypes.u32 [902] dtypes.u32
910 Ops.AND dtypes.u32 [909, 307]
911 Ops.OR dtypes.u32 [910, 310]
912 Ops.BITCAST dtypes.f32 [911] dtypes.f32
913 Ops.MUL dtypes.f32 [912, 314]
914 Ops.CAST dtypes.u64 [913] dtypes.u64
915 Ops.AND dtypes.u64 [914, 318]
916 Ops.SHR dtypes.u32 [909, 111]
917 Ops.AND dtypes.u32 [916, 321]
918 Ops.ADD dtypes.u32 [917, 324]
919 Ops.CAST dtypes.i32 [918] dtypes.i32
920 Ops.CAST dtypes.u32 [919] dtypes.u32
921 Ops.ADD dtypes.u32 [920, 329]
922 Ops.CAST dtypes.i32 [921] dtypes.i32
923 Ops.CMPLT dtypes.bool [922, 3]
924 Ops.WHERE dtypes.i32 [923, 3, 922]
925 Ops.SHR dtypes.i32 [924, 335]
926 Ops.AND dtypes.i32 [925, 12]
927 Ops.CMPNE dtypes.bool [926, 3]
928 Ops.AND dtypes.i32 [925, 15]
929 Ops.CMPNE dtypes.bool [928, 3]
930 Ops.AND dtypes.i32 [925, 5]
931 Ops.CMPNE dtypes.bool [930, 3]
932 Ops.WHERE dtypes.u64 [931, 344, 345]
933 Ops.WHERE dtypes.u64 [931, 348, 345]
934 Ops.WHERE dtypes.u64 [929, 932, 933]
935 Ops.WHERE dtypes.u64 [931, 352, 345]
936 Ops.WHERE dtypes.u64 [931, 355, 345]
937 Ops.WHERE dtypes.u64 [929, 935, 936]
938 Ops.WHERE dtypes.u64 [927, 934, 937]
939 Ops.AND dtypes.i32 [924, 360]
940 Ops.CAST dtypes.u64 [939] dtypes.u64
941 Ops.SHL dtypes.u64 [938, 940]
942 Ops.WHERE dtypes.u64 [931, 365, 355]
943 Ops.WHERE dtypes.u64 [929, 942, 935]
944 Ops.WHERE dtypes.u64 [927, 943, 934]
945 Ops.SUB dtypes.u64 [370, 940]
946 Ops.SHR dtypes.u64 [944, 945]
947 Ops.OR dtypes.u64 [941, 946]
948 Ops.AND dtypes.u64 [947, 318]
949 Ops.MUL dtypes.u64 [915, 948]
950 Ops.AND dtypes.u64 [949, 318]
951 Ops.SHL dtypes.u64 [944, 940]
952 Ops.WHERE dtypes.u64 [931, 379, 348]
953 Ops.WHERE dtypes.u64 [929, 952, 932]
954 Ops.WHERE dtypes.u64 [927, 953, 943]
955 Ops.SHR dtypes.u64 [954, 945]
956 Ops.OR dtypes.u64 [951, 955]
957 Ops.AND dtypes.u64 [956, 318]
958 Ops.MUL dtypes.u64 [915, 957]
959 Ops.SHR dtypes.u64 [958, 370]
960 Ops.ADD dtypes.u64 [950, 959]
961 Ops.AND dtypes.u64 [958, 318]
962 Ops.SHL dtypes.u64 [954, 940]
963 Ops.WHERE dtypes.u64 [931, 392, 352]
964 Ops.WHERE dtypes.u64 [929, 963, 942]
965 Ops.WHERE dtypes.u64 [927, 964, 953]
966 Ops.SHR dtypes.u64 [965, 945]
967 Ops.OR dtypes.u64 [962, 966]
968 Ops.AND dtypes.u64 [967, 318]
969 Ops.MUL dtypes.u64 [915, 968]
970 Ops.SHR dtypes.u64 [969, 370]
971 Ops.ADD dtypes.u64 [961, 970]
972 Ops.AND dtypes.u64 [969, 318]
973 Ops.SHL dtypes.u64 [965, 940]
974 Ops.WHERE dtypes.u64 [931, 405, 344]
975 Ops.WHERE dtypes.u64 [929, 974, 952]
976 Ops.WHERE dtypes.u64 [927, 975, 964]
977 Ops.SHR dtypes.u64 [976, 945]
978 Ops.OR dtypes.u64 [973, 977]
979 Ops.AND dtypes.u64 [978, 318]
980 Ops.MUL dtypes.u64 [915, 979]
981 Ops.SHR dtypes.u64 [980, 370]
982 Ops.ADD dtypes.u64 [972, 981]
983 Ops.AND dtypes.u64 [980, 318]
984 Ops.SHL dtypes.u64 [976, 940]
985 Ops.WHERE dtypes.u64 [931, 418, 365]
986 Ops.WHERE dtypes.u64 [929, 985, 963]
987 Ops.WHERE dtypes.u64 [927, 986, 975]
988 Ops.SHR dtypes.u64 [987, 945]
989 Ops.OR dtypes.u64 [984, 988]
990 Ops.AND dtypes.u64 [989, 318]
991 Ops.MUL dtypes.u64 [915, 990]
992 Ops.SHR dtypes.u64 [991, 370]
993 Ops.ADD dtypes.u64 [983, 992]
994 Ops.AND dtypes.u64 [991, 318]
995 Ops.SHL dtypes.u64 [987, 940]
996 Ops.WHERE dtypes.u64 [931, 431, 379]
997 Ops.WHERE dtypes.u64 [929, 996, 974]
998 Ops.WHERE dtypes.u64 [927, 997, 986]
999 Ops.SHR dtypes.u64 [998, 945]
1000 Ops.OR dtypes.u64 [995, 999]
1001 Ops.AND dtypes.u64 [1000, 318]
1002 Ops.MUL dtypes.u64 [915, 1001]
1003 Ops.SHR dtypes.u64 [1002, 370]
1004 Ops.ADD dtypes.u64 [994, 1003]
1005 Ops.AND dtypes.u64 [1002, 318]
1006 Ops.SHL dtypes.u64 [998, 940]
1007 Ops.WHERE dtypes.u64 [931, 444, 392]
1008 Ops.WHERE dtypes.u64 [929, 1007, 985]
1009 Ops.WHERE dtypes.u64 [927, 1008, 997]
1010 Ops.SHR dtypes.u64 [1009, 945]
1011 Ops.OR dtypes.u64 [1006, 1010]
1012 Ops.AND dtypes.u64 [1011, 318]
1013 Ops.MUL dtypes.u64 [915, 1012]
1014 Ops.SHR dtypes.u64 [1013, 370]
1015 Ops.ADD dtypes.u64 [1005, 1014]
1016 Ops.ADD dtypes.u64 [1015, 345]
1017 Ops.SHR dtypes.u64 [1016, 370]
1018 Ops.ADD dtypes.u64 [1004, 1017]
1019 Ops.SHR dtypes.u64 [1018, 370]
1020 Ops.ADD dtypes.u64 [993, 1019]
1021 Ops.SHR dtypes.u64 [1020, 370]
1022 Ops.ADD dtypes.u64 [982, 1021]
1023 Ops.SHR dtypes.u64 [1022, 370]
1024 Ops.ADD dtypes.u64 [971, 1023]
1025 Ops.SHR dtypes.u64 [1024, 370]
1026 Ops.ADD dtypes.u64 [960, 1025]
1027 Ops.SHL dtypes.u64 [1026, 370]
1028 Ops.AND dtypes.u64 [1024, 318]
1029 Ops.OR dtypes.u64 [1027, 1028]
1030 Ops.SHR dtypes.u64 [1029, 469]
1031 Ops.SHR dtypes.u64 [1029, 472]
1032 Ops.AND dtypes.u64 [1031, 474]
1033 Ops.ADD dtypes.u64 [1030, 1032]
1034 Ops.CAST dtypes.i32 [1033] dtypes.i32
1035 Ops.WHERE dtypes.i32 [903, 908, 1034]
1036 Ops.AND dtypes.i32 [1035, 15]
1037 Ops.CMPNE dtypes.bool [1036, 3]
1038 Ops.AND dtypes.i32 [1035, 12]
1039 Ops.CMPNE dtypes.bool [1038, 3]
1040 Ops.CAST dtypes.f32 [908] dtypes.f32
1041 Ops.MUL dtypes.f32 [1040, 485]
1042 Ops.MUL dtypes.f32 [1040, 488]
1043 Ops.ADD dtypes.f32 [1042, 902]
1044 Ops.ADD dtypes.f32 [1041, 1043]
1045 Ops.MUL dtypes.f32 [1040, 493]
1046 Ops.ADD dtypes.f32 [1044, 1045]
1047 Ops.SUB dtypes.f32 [1046, 1044]
1048 Ops.SUB dtypes.f32 [1045, 1047]
1049 Ops.MUL dtypes.f32 [1040, 499]
1050 Ops.ADD dtypes.f32 [1048, 1049]
1051 Ops.ADD dtypes.f32 [1046, 1050]
1052 Ops.AND dtypes.u64 [1029, 504]
1053 Ops.CAST dtypes.i64 [1052] dtypes.i64
1054 Ops.CAST dtypes.i64 [1032] dtypes.i64
1055 Ops.SHL dtypes.i64 [1054, 508]
1056 Ops.SUB dtypes.i64 [1053, 1055]
1057 Ops.SHR dtypes.i64 [1056, 512]
1058 Ops.CAST dtypes.f32 [1057] dtypes.f32
1059 Ops.MUL dtypes.f32 [1058, 516]
1060 Ops.SHR dtypes.i64 [1056, 519]
1061 Ops.AND dtypes.i64 [1060, 522]
1062 Ops.CAST dtypes.f32 [1061] dtypes.f32
1063 Ops.MUL dtypes.f32 [1062, 526]
1064 Ops.ADD dtypes.f32 [1059, 1063]
1065 Ops.AND dtypes.i64 [1056, 522]
1066 Ops.CAST dtypes.f32 [1065] dtypes.f32
1067 Ops.ADD dtypes.f32 [1064, 1066]
1068 Ops.SHL dtypes.u64 [1022, 370]
1069 Ops.AND dtypes.u64 [1020, 318]
1070 Ops.OR dtypes.u64 [1068, 1069]
1071 Ops.SHR dtypes.u64 [1070, 536]
1072 Ops.CAST dtypes.f32 [1071] dtypes.f32
1073 Ops.MUL dtypes.f32 [1072, 540]
1074 Ops.ADD dtypes.f32 [1067, 1073]
1075 Ops.MUL dtypes.f32 [1074, 544]
1076 Ops.MUL dtypes.f32 [1074, 547]
1077 Ops.SUB dtypes.f32 [1076, 1074]
1078 Ops.SUB dtypes.f32 [1076, 1077]
1079 Ops.MUL dtypes.f32 [1078, 552]
1080 Ops.SUB dtypes.f32 [1079, 1075]
1081 Ops.MUL dtypes.f32 [1078, 556]
1082 Ops.ADD dtypes.f32 [1080, 1081]
1083 Ops.SUB dtypes.f32 [1074, 1078]
1084 Ops.MUL dtypes.f32 [1083, 552]
1085 Ops.ADD dtypes.f32 [1082, 1084]
1086 Ops.MUL dtypes.f32 [1083, 556]
1087 Ops.ADD dtypes.f32 [1085, 1086]
1088 Ops.MUL dtypes.f32 [1074, 565]
1089 Ops.ADD dtypes.f32 [1087, 1088]
1090 Ops.SUB dtypes.f32 [1064, 1059]
1091 Ops.SUB dtypes.f32 [1063, 1090]
1092 Ops.ADD dtypes.f32 [53, 1091]
1093 Ops.SUB dtypes.f32 [1067, 1064]
1094 Ops.SUB dtypes.f32 [1066, 1093]
1095 Ops.ADD dtypes.f32 [1092, 1094]
1096 Ops.SUB dtypes.f32 [1074, 1067]
1097 Ops.SUB dtypes.f32 [1073, 1096]
1098 Ops.ADD dtypes.f32 [1095, 1097]
1099 Ops.MUL dtypes.f32 [1098, 544]
1100 Ops.ADD dtypes.f32 [1089, 1099]
1101 Ops.ADD dtypes.f32 [1075, 1100]
1102 Ops.WHERE dtypes.f32 [903, 1051, 1101]
1103 Ops.MUL dtypes.f32 [1102, 1102]
1104 Ops.MUL dtypes.f32 [75, 1103]
1105 Ops.SUB dtypes.f32 [103, 1104]
1106 Ops.SUB dtypes.f32 [103, 1105]
1107 Ops.SUB dtypes.f32 [1106, 1104]
1108 Ops.MUL dtypes.f32 [1103, 1103]
1109 Ops.MUL dtypes.f32 [588, 1103]
1110 Ops.ADD dtypes.f32 [1109, 591]
1111 Ops.MUL dtypes.f32 [1110, 1103]
1112 Ops.ADD dtypes.f32 [1111, 595]
1113 Ops.MUL dtypes.f32 [1112, 1103]
1114 Ops.ADD dtypes.f32 [1113, 599]
1115 Ops.MUL dtypes.f32 [1108, 1114]
1116 Ops.SUB dtypes.f32 [1051, 1046]
1117 Ops.SUB dtypes.f32 [1050, 1116]
1118 Ops.SUB dtypes.f32 [1101, 1075]
1119 Ops.SUB dtypes.f32 [1100, 1118]
1120 Ops.WHERE dtypes.f32 [903, 1117, 1119]
1121 Ops.MUL dtypes.f32 [1102, 1120]
1122 Ops.SUB dtypes.f32 [1115, 1121]
1123 Ops.ADD dtypes.f32 [1107, 1122]
1124 Ops.ADD dtypes.f32 [1105, 1123]
1125 Ops.MUL dtypes.f32 [75, 1120]
1126 Ops.MUL dtypes.f32 [1103, 1102]
1127 Ops.MUL dtypes.f32 [614, 1103]
1128 Ops.ADD dtypes.f32 [1127, 617]
1129 Ops.MUL dtypes.f32 [1128, 1103]
1130 Ops.ADD dtypes.f32 [1129, 621]
1131 Ops.MUL dtypes.f32 [1126, 1130]
1132 Ops.SUB dtypes.f32 [1125, 1131]
1133 Ops.MUL dtypes.f32 [1103, 1132]
1134 Ops.SUB dtypes.f32 [1133, 1120]
1135 Ops.MUL dtypes.f32 [1126, 628]
1136 Ops.SUB dtypes.f32 [1134, 1135]
1137 Ops.SUB dtypes.f32 [1102, 1136]
1138 Ops.WHERE dtypes.f32 [1039, 1124, 1137]
1139 Ops.MUL dtypes.f32 [1138, 901]
1140 Ops.NEG dtypes.f32 [1139]
1141 Ops.WHERE dtypes.f32 [1037, 1140, 1139]
1142 Ops.WHERE dtypes.f32 [899, 1141, 898]
1143 Ops.WHERE dtypes.f32 [895, 1142, 48]
1144 Ops.WHERE dtypes.f32 [894, 48, 1143]
1145 Ops.WHERE dtypes.f32 [893, 1144, 48]
1146 Ops.ADD dtypes.f32 [864, 1145]
1147 Ops.INDEX dtypes.f32 [1146, 3]
1148 Ops.INDEX dtypes.f32 [1146, 12]
1149 Ops.INDEX dtypes.f32 [1146, 15]
1150 Ops.INDEX dtypes.f32 [1146, 18]
1151 Ops.STACK dtypes.f32 [1147, 1148, 1149, 1150]
1152 Ops.STORE dtypes.void [690, 1151]
1153 Ops.SHRINK dtypes.f32 [689, 5, 5]
1154 Ops.INDEX dtypes.f32 [1146, 5]
1155 Ops.INDEX dtypes.f32 [1146, 335]
1156 Ops.INDEX dtypes.f32 [1146, 651]
1157 Ops.INDEX dtypes.f32 [1146, 654]
1158 Ops.STACK dtypes.f32 [1154, 1155, 1156, 1157]
1159 Ops.STORE dtypes.void [1153, 1158]
1160 Ops.SHRINK dtypes.f32 [689, 27, 5]
1161 Ops.INDEX dtypes.f32 [1146, 27]
1162 Ops.INDEX dtypes.f32 [1146, 661]
1163 Ops.INDEX dtypes.f32 [1146, 664]
1164 Ops.INDEX dtypes.f32 [1146, 667]
1165 Ops.STACK dtypes.f32 [1161, 1162, 1163, 1164]
1166 Ops.STORE dtypes.void [1160, 1165]
1167 Ops.SHRINK dtypes.f32 [689, 35, 5]
1168 Ops.INDEX dtypes.f32 [1146, 35]
1169 Ops.INDEX dtypes.f32 [1146, 674]
1170 Ops.INDEX dtypes.f32 [1146, 677]
1171 Ops.INDEX dtypes.f32 [1146, 680]
1172 Ops.STACK dtypes.f32 [1168, 1169, 1170, 1171]
1173 Ops.STORE dtypes.void [1167, 1172]
1174 Ops.SINK dtypes.void [1152, 1152, 1152, 1152, 1159, 1159, 1159, 1159, 1166, 1166, 1166, 1166, 1173, 1173, 1173, 1173] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=5296, lds=256, mem=256), optimized=True)
1175 Ops.LINEAR dtypes.void [369, 685, 686, 2, 3, 687, 688, 11, 12, 691, 692, 0, 4, 5, 693, 694, 695, 700, 701, 26, 27, 706, 707, 34, 35, 712, 713, 14, 15, 769, 770, 771, 772, 773, 778, 779, 784, 785, 790, 791, 17, 18, 865, 866, 867, 868, 869, 874, 875, 880, 881, 886, 887, 689, 690, 696, 697, 698, 699, 702, 703, 704, 705, 708, 709, 710, 711, 714, 715, 716, 717, 718, 43, 44, 719, 720, 47, 48, 49, 50, 721, 52, 53, 54, 55, 722, 57, 58, 723, 60, 61, 62, 63, 724, 65, 66, 725, 726, 727, 728, 729, 72, 73, 74, 75, 730, 731, 732, 733, 734, 735, 82, 83, 736, 737, 86, 87, 738, 739, 90, 91, 740, 741, 94, 95, 742, 743, 98, 99, 744, 745, 102, 103, 746, 747, 106, 107, 748, 749, 110, 111, 750, 751, 752, 753, 754, 755, 756, 757, 758, 121, 759, 760, 761, 762, 763, 764, 765, 766, 767, 768, 774, 775, 776, 777, 780, 781, 782, 783, 786, 787, 788, 789, 792, 793, 794, 795, 796, 797, 159, 160, 798, 799, 800, 801, 802, 166, 167, 803, 169, 170, 804, 805, 806, 807, 175, 176, 808, 809, 179, 810, 181, 182, 811, 184, 185, 812, 813, 814, 815, 816, 817, 818, 819, 820, 821, 822, 197, 198, 823, 824, 825, 826, 827, 204, 205, 828, 829, 830, 831, 210, 211, 832, 833, 834, 835, 216, 217, 836, 219, 220, 837, 838, 223, 224, 839, 840, 227, 228, 841, 842, 843, 844, 845, 846, 235, 236, 847, 238, 239, 848, 849, 242, 243, 850, 851, 852, 853, 854, 855, 856, 857, 858, 859, 860, 861, 862, 863, 864, 870, 871, 872, 873, 876, 877, 878, 879, 882, 883, 884, 885, 888, 889, 890, 891, 892, 893, 894, 895, 896, 897, 898, 899, 900, 901, 902, 295, 296, 903, 298, 299, 904, 905, 906, 907, 908, 909, 306, 307, 910, 309, 310, 911, 912, 313, 314, 913, 914, 317, 318, 915, 916, 321, 917, 323, 324, 918, 919, 920, 328, 329, 921, 922, 923, 924, 334, 335, 925, 926, 927, 928, 929, 930, 931, 343, 344, 345, 932, 347, 348, 933, 934, 351, 352, 935, 354, 355, 936, 937, 938, 359, 360, 939, 940, 941, 364, 365, 942, 943, 944, 370, 945, 946, 947, 948, 949, 950, 951, 378, 379, 952, 953, 954, 955, 956, 957, 958, 959, 960, 961, 962, 391, 392, 963, 964, 965, 966, 967, 968, 969, 970, 971, 972, 973, 404, 405, 974, 975, 976, 977, 978, 979, 980, 981, 982, 983, 984, 417, 418, 985, 986, 987, 988, 989, 990, 991, 992, 993, 994, 995, 430, 431, 996, 997, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 443, 444, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 468, 469, 1030, 471, 472, 1031, 474, 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039, 1040, 484, 485, 1041, 487, 488, 1042, 1043, 1044, 492, 493, 1045, 1046, 1047, 1048, 498, 499, 1049, 1050, 1051, 503, 504, 1052, 1053, 1054, 508, 1055, 1056, 511, 512, 1057, 1058, 515, 516, 1059, 518, 519, 1060, 521, 522, 1061, 1062, 525, 526, 1063, 1064, 1065, 1066, 1067, 1068, 1069, 1070, 535, 536, 1071, 1072, 539, 540, 1073, 1074, 543, 544, 1075, 546, 547, 1076, 1077, 1078, 551, 552, 1079, 1080, 555, 556, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 564, 565, 1088, 1089, 1090, 1091, 1092, 1093, 1094, 1095, 1096, 1097, 1098, 1099, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 587, 588, 1109, 590, 591, 1110, 1111, 594, 595, 1112, 1113, 598, 599, 1114, 1115, 1116, 1117, 1118, 1119, 1120, 1121, 1122, 1123, 1124, 1125, 1126, 613, 614, 1127, 616, 617, 1128, 1129, 620, 621, 1130, 1131, 1132, 1133, 1134, 627, 628, 1135, 1136, 1137, 1138, 1139, 1140, 1141, 1142, 1143, 1144, 1145, 1146, 1147, 1148, 1149, 1150, 1151, 1153, 1154, 1155, 650, 651, 1156, 653, 654, 1157, 1158, 1160, 1161, 660, 661, 1162, 663, 664, 1163, 666, 667, 1164, 1165, 1167, 1168, 673, 674, 1169, 676, 677, 1170, 679, 680, 1171, 1172, 1152, 1159, 1166, 1173, 1174]
1176 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned long unsigned_long16 __attribute__((aligned(8),ext_vector_type(16)));\ntypedef long long16 __attribute__((aligned(8),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_32))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  unsigned long val11 = (*(((unsigned long*)(args_32))+3));\n  float4 val12 = (*((float4*)((((float*)(val11))+0))));\n  float4 val13 = (*((float4*)((((float*)(val11))+4))));\n  float4 val14 = (*((float4*)((((float*)(val11))+8))));\n  float4 val15 = (*((float4*)((((float*)(val11))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*1.4426950216293335f);\n  int16 alu1 = (alu0!=alu0);\n  float16 alu2 = ((alu0!=((float)(-__builtin_inff())))?alu0:0.0f);\n  float16 alu3 = (alu1?0.0f:alu2);\n  float16 alu4 = ((alu0!=((float)(__builtin_inff())))?alu3:0.0f);\n  float16 alu5 = ((alu4<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast0 = __builtin_convertvector((alu4+alu5), int16);\n  float16 cast1 = __builtin_convertvector(cast0, float16);\n  float16 alu6 = (alu4-cast1);\n  int16 alu7 = (cast0>>1);\n  unsigned_int16 cast2 = __builtin_convertvector((alu7+127), unsigned_int16);\n  int16 cast3 = __builtin_convertvector((cast2<<23u), int16);\n  unsigned_int16 cast4 = __builtin_convertvector(cast0, unsigned_int16);\n  unsigned_int16 cast5 = __builtin_convertvector(alu7, unsigned_int16);\n  int16 cast6 = __builtin_convertvector((cast4-cast5), int16);\n  unsigned_int16 cast7 = __builtin_convertvector(cast6, unsigned_int16);\n  int16 cast8 = __builtin_convertvector((cast7+127u), int16);\n  unsigned_int16 cast9 = __builtin_convertvector(cast8, unsigned_int16);\n  int16 cast10 = __builtin_convertvector((cast9<<23u), int16);\n  float16 alu8 = ((~((alu0<128.0f)^0))?((float)(__builtin_inff())):(((((((((((((0.00015359208919107914f*alu6)+0.0013392627006396651f)*alu6)+0.009618384763598442f)*alu6)+0.055503472685813904f)*alu6)+0.24022644758224487f)*alu6)+0.6931471824645996f)*alu6)+1.0f)*((float16)((int16)(cast3)))*((float16)((int16)(cast10)))));\n  float16 alu9 = ((alu0<-150.0f)?0.0f:alu8);\n  float16 alu10 = (alu1?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu9);\n  float16 cast11 = (float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]};\n  int16 alu11 = (cast11<1.1754943508222875e-38f);\n  float16 alu12 = (alu11?(cast11*1.8446744073709552e+19f):cast11);\n  unsigned_int16 cast12 = __builtin_convertvector(((int16)((float16)(alu12))), unsigned_int16);\n  float16 cast13 = __builtin_convertvector((((((int16)((float16)((alu12*1.4142135381698608f))))>>23)&255)+-127), float16);\n  int16 cast14 = __builtin_convertvector((-cast13), int16);\n  unsigned_int16 cast15 = __builtin_convertvector(cast14, unsigned_int16);\n  int16 cast16 = __builtin_convertvector((cast15<<23u), int16);\n  unsigned_int16 cast17 = __builtin_convertvector(cast16, unsigned_int16);\n  int16 cast18 = __builtin_convertvector((cast12+cast17), int16);\n  float16 alu13 = (((float16)((int16)(cast18)))+-1.0f);\n  float16 alu14 = (0.5f*alu13*alu13);\n  float16 cast19 = ((float16)((unsigned_int16)((((unsigned_int16)((float16)((alu13-alu14))))&4294963200u))));\n  float16 alu15 = (alu13*(1.0f/(2.0f+alu13)));\n  float16 alu16 = (alu15*alu15);\n  float16 alu17 = (((alu13-cast19)-alu14)+(alu15*(alu14+(alu16*((((((0.24279078841209412f*alu16)+0.2849878668785095f)*alu16)+0.40000972151756287f)*alu16)+0.6666666269302368f)))));\n  float16 alu18 = (alu11?(cast13+-64.0f):cast13);\n  float16 alu19 = (cast19*1.44287109375f);\n  float16 alu20 = (alu18+alu19);\n  float16 alu21 = ((cast11!=((float)(__builtin_inff())))?(((alu17+cast19)*-0.00017605285393074155f)+(alu17*1.44287109375f)+((alu18-alu20)+alu19)+alu20):((float)(__builtin_inff())));\n  float16 alu22 = ((cast11!=0.0f)?alu21:((float)(-__builtin_inff())));\n  float16 alu23 = (((1.0f/cast11)!=((float)(-__builtin_inff())))?alu22:((float)(-__builtin_inff())));\n  float16 alu24 = ((cast11<-0.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu23);\n  float16 alu25 = ((cast11!=cast11)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu24);\n  float16 cast20 = (float16){val12[0],val12[1],val12[2],val12[3],val13[0],val13[1],val13[2],val13[3],val14[0],val14[1],val14[2],val14[3],val15[0],val15[1],val15[2],val15[3]};\n  int16 alu26 = (cast20!=((float)(__builtin_inff())));\n  int16 alu27 = (cast20!=cast20);\n  int16 alu28 = (cast20!=((float)(-__builtin_inff())));\n  float16 alu29 = (alu28?cast20:0.0f);\n  float16 alu30 = (alu27?0.0f:alu29);\n  float16 alu31 = (alu26?alu30:0.0f);\n  float16 alu32 = ((alu31<0.0f)?((float16)(-1.0f)):1.0f);\n  float16 alu33 = (alu31*alu32);\n  int16 alu34 = (alu33<30.0f);\n  float16 alu35 = (alu33*0.6366197466850281f);\n  float16 alu36 = ((alu35<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast21 = __builtin_convertvector((alu35+alu36), int16);\n  unsigned_int16 cast22 = ((unsigned_int16)((float16)(alu33)));\n  unsigned_long16 cast23 = __builtin_convertvector((((float16)((unsigned_int16)(((cast22&2155872255u)|1056964608u))))*16777216.0f), unsigned_long16);\n  unsigned_long16 alu37 = (cast23&4294967295ul);\n  int16 cast24 = __builtin_convertvector((((cast22>>23u)&255u)+4294967170u), int16);\n  unsigned_int16 cast25 = __builtin_convertvector(cast24, unsigned_int16);\n  int16 cast26 = __builtin_convertvector((cast25+104u), int16);\n  int16 alu38 = ((cast26<0)?0:cast26);\n  int16 alu39 = (alu38>>5);\n  int16 alu40 = ((alu39&1)!=0);\n  int16 alu41 = ((alu39&2)!=0);\n  int16 alu42 = ((alu39&4)!=0);\n  unsigned_long16 alu43 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2102212464ul)):0ul);\n  unsigned_long16 alu44 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2475754826ul)):0ul);\n  unsigned_long16 alu45 = (__builtin_convertvector(alu41, long16)?alu43:alu44);\n  unsigned_long16 alu46 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2131351028ul)):0ul);\n  unsigned_long16 alu47 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(683565275ul)):0ul);\n  unsigned_long16 alu48 = (__builtin_convertvector(alu41, long16)?alu46:alu47);\n  unsigned_long16 alu49 = (__builtin_convertvector(alu40, long16)?alu45:alu48);\n  unsigned_long16 cast27 = __builtin_convertvector((alu38&31), unsigned_long16);\n  unsigned_long16 alu50 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(920167782ul)):683565275ul);\n  unsigned_long16 alu51 = (__builtin_convertvector(alu41, long16)?alu50:alu46);\n  unsigned_long16 alu52 = (__builtin_convertvector(alu40, long16)?alu51:alu45);\n  unsigned_long16 alu53 = (32ul-cast27);\n  unsigned_long16 alu54 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1326507024ul)):2475754826ul);\n  unsigned_long16 alu55 = (__builtin_convertvector(alu41, long16)?alu54:alu43);\n  unsigned_long16 alu56 = (__builtin_convertvector(alu40, long16)?alu55:alu51);\n  unsigned_long16 alu57 = (alu37*(((alu52<<cast27)|(alu56>>alu53))&4294967295ul));\n  unsigned_long16 alu58 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2140428522ul)):2131351028ul);\n  unsigned_long16 alu59 = (__builtin_convertvector(alu41, long16)?alu58:alu50);\n  unsigned_long16 alu60 = (__builtin_convertvector(alu40, long16)?alu59:alu55);\n  unsigned_long16 alu61 = (alu37*(((alu56<<cast27)|(alu60>>alu53))&4294967295ul));\n  unsigned_long16 alu62 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(4155437400ul)):2102212464ul);\n  unsigned_long16 alu63 = (__builtin_convertvector(alu41, long16)?alu62:alu54);\n  unsigned_long16 alu64 = (__builtin_convertvector(alu40, long16)?alu63:alu59);\n  unsigned_long16 alu65 = (alu37*(((alu60<<cast27)|(alu64>>alu53))&4294967295ul));\n  unsigned_long16 alu66 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1841896334ul)):920167782ul);\n  unsigned_long16 alu67 = (__builtin_convertvector(alu41, long16)?alu66:alu58);\n  unsigned_long16 alu68 = (__builtin_convertvector(alu40, long16)?alu67:alu63);\n  unsigned_long16 alu69 = (alu37*(((alu64<<cast27)|(alu68>>alu53))&4294967295ul));\n  unsigned_long16 alu70 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2425582776ul)):1326507024ul);\n  unsigned_long16 alu71 = (__builtin_convertvector(alu41, long16)?alu70:alu62);\n  unsigned_long16 alu72 = (__builtin_convertvector(alu40, long16)?alu71:alu67);\n  unsigned_long16 alu73 = (alu37*(((alu68<<cast27)|(alu72>>alu53))&4294967295ul));\n  unsigned_long16 alu74 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(26364858ul)):2140428522ul);\n  unsigned_long16 alu75 = (__builtin_convertvector(alu41, long16)?alu74:alu66);\n  unsigned_long16 alu76 = (__builtin_convertvector(alu40, long16)?alu75:alu71);\n  unsigned_long16 alu77 = ((alu65&4294967295ul)+(alu69>>32ul)+(((alu69&4294967295ul)+(alu73>>32ul)+(((alu73&4294967295ul)+((alu37*(((alu72<<cast27)|(alu76>>alu53))&4294967295ul))>>32ul)+0ul)>>32ul))>>32ul));\n  unsigned_long16 alu78 = ((alu61&4294967295ul)+(alu65>>32ul)+(alu77>>32ul));\n  unsigned_long16 alu79 = ((alu57&4294967295ul)+(alu61>>32ul)+(alu78>>32ul));\n  unsigned_long16 alu80 = (((((alu37*(((alu49<<cast27)|(alu52>>alu53))&4294967295ul))&4294967295ul)+(alu57>>32ul)+(alu79>>32ul))<<32ul)|(alu79&4294967295ul));\n  unsigned_long16 alu81 = ((alu80>>61ul)&1ul);\n  int16 cast28 = __builtin_convertvector(((alu80>>62ul)+alu81), int16);\n  int16 alu82 = (alu34?cast21:cast28);\n  float16 cast29 = __builtin_convertvector(cast21, float16);\n  float16 alu83 = ((cast29*-0.00048351287841796875f)+((cast29*-1.5703125f)+alu33));\n  float16 alu84 = (cast29*-3.1385570764541626e-07f);\n  float16 alu85 = (alu83+alu84);\n  float16 alu86 = ((alu84-(alu85-alu83))+(cast29*-6.07710062827671e-11f));\n  float16 alu87 = (alu85+alu86);\n  long16 cast30 = __builtin_convertvector((alu80&4611686018427387903ul), long16);\n  long16 cast31 = __builtin_convertvector(alu81, long16);\n  long16 alu88 = (cast30-(cast31<<62l));\n  float16 cast32 = __builtin_convertvector((alu88>>42l), float16);\n  float16 alu89 = (cast32*4398046511104.0f);\n  float16 cast33 = __builtin_convertvector(((alu88>>21l)&2097151l), float16);\n  float16 alu90 = (cast33*2097152.0f);\n  float16 alu91 = (alu89+alu90);\n  float16 cast34 = __builtin_convertvector((alu88&2097151l), float16);\n  float16 alu92 = (alu91+cast34);\n  float16 cast35 = __builtin_convertvector((((alu78<<32ul)|(alu77&4294967295ul))>>43ul), float16);\n  float16 alu93 = (cast35*1.1368683772161603e-13f);\n  float16 alu94 = (alu92+alu93);\n  float16 alu95 = (alu94*3.4061216748705226e-19f);\n  float16 alu96 = (alu94*4097.0f);\n  float16 alu97 = (alu96-(alu96-alu94));\n  float16 alu98 = (alu94-alu97);\n  float16 alu99 = (((alu97*3.406131239146355e-19f)-alu95)+(alu97*-9.564275832644382e-25f)+(alu98*3.406131239146355e-19f)+(alu98*-9.564275832644382e-25f)+(alu94*-9.478396428567739e-27f)+((0.0f+(alu90-(alu91-alu89))+(cast34-(alu92-alu91))+(alu93-(alu94-alu92)))*3.4061216748705226e-19f));\n  float16 alu100 = (alu95+alu99);\n  float16 alu101 = (alu34?alu87:alu100);\n  float16 alu102 = (alu101*alu101);\n  float16 alu103 = (0.5f*alu102);\n  float16 alu104 = (1.0f-alu103);\n  float16 alu105 = (alu34?(alu86-(alu87-alu85)):(alu99-(alu100-alu95)));\n  float16 alu106 = (alu102*alu101);\n  float16 alu107 = (((alu82&1)!=0)?(alu104+(((1.0f-alu104)-alu103)+((alu102*alu102*((((((-2.7557314297155244e-07f*alu102)+2.4801587642286904e-05f)*alu102)+-0.0013888889225199819f)*alu102)+0.0416666679084301f))-(alu101*alu105)))):(alu101-(((alu102*((0.5f*alu105)-(alu106*((((2.7557314297155244e-06f*alu102)+-0.00019841270113829523f)*alu102)+0.008333333767950535f))))-alu105)-(alu106*-0.1666666716337204f))));\n  float16 alu108 = (alu107*alu32);\n  float16 alu109 = (((alu82&2)!=0)?(-alu108):alu108);\n  float16 alu110 = ((alu31!=0.0f)?alu109:alu31);\n  float16 alu111 = (alu28?alu110:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu112 = (alu27?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu111);\n  float16 alu113 = (alu26?alu112:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu114 = (alu10+(alu25*0.6931471824645996f)+alu113);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu114, alu114, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu114, alu114, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu114, alu114, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu114, alu114, 12, 13, 14, 15));\n}\n"
1177 Ops.PROGRAM dtypes.void [1174, 1175, 1176] ProgramInfo(params=(%1, %7, %132, %259), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
1178 Ops.SINK dtypes.void [684, 1177]

