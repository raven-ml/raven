# tolk D141 D151 golden=0454f85f28212524ceb860e134fef2ef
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
465 Ops.AND dtypes.u64 [464, 318]
466 Ops.SHL dtypes.u64 [465, 370]
467 Ops.AND dtypes.u64 [462, 318]
468 Ops.OR dtypes.u64 [466, 467]
469 Ops.CONST dtypes.weakint [] 62
470 Ops.CAST dtypes.u64 [469] dtypes.u64
471 Ops.SHR dtypes.u64 [468, 470]
472 Ops.CONST dtypes.weakint [] 61
473 Ops.CAST dtypes.u64 [472] dtypes.u64
474 Ops.SHR dtypes.u64 [468, 473]
475 Ops.CAST dtypes.u64 [11] dtypes.u64
476 Ops.AND dtypes.u64 [474, 475]
477 Ops.ADD dtypes.u64 [471, 476]
478 Ops.CAST dtypes.i32 [477] dtypes.i32
479 Ops.WHERE dtypes.i32 [297, 304, 478]
480 Ops.AND dtypes.i32 [479, 15]
481 Ops.CMPNE dtypes.bool [480, 3]
482 Ops.AND dtypes.i32 [479, 12]
483 Ops.CMPNE dtypes.bool [482, 3]
484 Ops.CAST dtypes.f32 [304] dtypes.f32
485 Ops.CONST dtypes.weakfloat [] -0.00048351287841796875
486 Ops.CAST dtypes.f32 [485] dtypes.f32
487 Ops.MUL dtypes.f32 [484, 486]
488 Ops.CONST dtypes.weakfloat [] -1.5703125
489 Ops.CAST dtypes.f32 [488] dtypes.f32
490 Ops.MUL dtypes.f32 [484, 489]
491 Ops.ADD dtypes.f32 [490, 294]
492 Ops.ADD dtypes.f32 [487, 491]
493 Ops.CONST dtypes.weakfloat [] -3.1385570764541626e-07
494 Ops.CAST dtypes.f32 [493] dtypes.f32
495 Ops.MUL dtypes.f32 [484, 494]
496 Ops.ADD dtypes.f32 [492, 495]
497 Ops.SUB dtypes.f32 [496, 492]
498 Ops.SUB dtypes.f32 [495, 497]
499 Ops.CONST dtypes.weakfloat [] -6.07710062827671e-11
500 Ops.CAST dtypes.f32 [499] dtypes.f32
501 Ops.MUL dtypes.f32 [484, 500]
502 Ops.ADD dtypes.f32 [498, 501]
503 Ops.ADD dtypes.f32 [496, 502]
504 Ops.CONST dtypes.weakint [] 4611686018427387903
505 Ops.CAST dtypes.u64 [504] dtypes.u64
506 Ops.AND dtypes.u64 [468, 505]
507 Ops.CAST dtypes.i64 [506] dtypes.i64
508 Ops.CAST dtypes.i64 [476] dtypes.i64
509 Ops.CAST dtypes.i64 [469] dtypes.i64
510 Ops.SHL dtypes.i64 [508, 509]
511 Ops.SUB dtypes.i64 [507, 510]
512 Ops.CONST dtypes.weakint [] 42
513 Ops.CAST dtypes.i64 [512] dtypes.i64
514 Ops.SHR dtypes.i64 [511, 513]
515 Ops.CAST dtypes.f32 [514] dtypes.f32
516 Ops.CONST dtypes.weakfloat [] 4398046511104.0
517 Ops.CAST dtypes.f32 [516] dtypes.f32
518 Ops.MUL dtypes.f32 [515, 517]
519 Ops.CONST dtypes.weakint [] 21
520 Ops.CAST dtypes.i64 [519] dtypes.i64
521 Ops.SHR dtypes.i64 [511, 520]
522 Ops.CONST dtypes.weakint [] 2097151
523 Ops.CAST dtypes.i64 [522] dtypes.i64
524 Ops.AND dtypes.i64 [521, 523]
525 Ops.CAST dtypes.f32 [524] dtypes.f32
526 Ops.CONST dtypes.weakfloat [] 2097152.0
527 Ops.CAST dtypes.f32 [526] dtypes.f32
528 Ops.MUL dtypes.f32 [525, 527]
529 Ops.ADD dtypes.f32 [518, 528]
530 Ops.AND dtypes.i64 [511, 523]
531 Ops.CAST dtypes.f32 [530] dtypes.f32
532 Ops.ADD dtypes.f32 [529, 531]
533 Ops.AND dtypes.u64 [460, 318]
534 Ops.SHL dtypes.u64 [533, 370]
535 Ops.AND dtypes.u64 [458, 318]
536 Ops.OR dtypes.u64 [534, 535]
537 Ops.CONST dtypes.weakint [] 43
538 Ops.CAST dtypes.u64 [537] dtypes.u64
539 Ops.SHR dtypes.u64 [536, 538]
540 Ops.CAST dtypes.f32 [539] dtypes.f32
541 Ops.CONST dtypes.weakfloat [] 1.1368683772161603e-13
542 Ops.CAST dtypes.f32 [541] dtypes.f32
543 Ops.MUL dtypes.f32 [540, 542]
544 Ops.ADD dtypes.f32 [532, 543]
545 Ops.CONST dtypes.weakfloat [] 3.4061216748705226e-19
546 Ops.CAST dtypes.f32 [545] dtypes.f32
547 Ops.MUL dtypes.f32 [544, 546]
548 Ops.CONST dtypes.weakfloat [] 4097.0
549 Ops.CAST dtypes.f32 [548] dtypes.f32
550 Ops.MUL dtypes.f32 [544, 549]
551 Ops.SUB dtypes.f32 [550, 544]
552 Ops.SUB dtypes.f32 [550, 551]
553 Ops.CONST dtypes.weakfloat [] 3.406131239146355e-19
554 Ops.CAST dtypes.f32 [553] dtypes.f32
555 Ops.MUL dtypes.f32 [552, 554]
556 Ops.SUB dtypes.f32 [555, 547]
557 Ops.CONST dtypes.weakfloat [] -9.564275832644382e-25
558 Ops.CAST dtypes.f32 [557] dtypes.f32
559 Ops.MUL dtypes.f32 [552, 558]
560 Ops.ADD dtypes.f32 [556, 559]
561 Ops.SUB dtypes.f32 [544, 552]
562 Ops.MUL dtypes.f32 [561, 554]
563 Ops.ADD dtypes.f32 [560, 562]
564 Ops.MUL dtypes.f32 [561, 558]
565 Ops.ADD dtypes.f32 [563, 564]
566 Ops.CONST dtypes.weakfloat [] -9.478396428567739e-27
567 Ops.CAST dtypes.f32 [566] dtypes.f32
568 Ops.MUL dtypes.f32 [544, 567]
569 Ops.ADD dtypes.f32 [565, 568]
570 Ops.SUB dtypes.f32 [529, 518]
571 Ops.SUB dtypes.f32 [528, 570]
572 Ops.ADD dtypes.f32 [53, 571]
573 Ops.SUB dtypes.f32 [532, 529]
574 Ops.SUB dtypes.f32 [531, 573]
575 Ops.ADD dtypes.f32 [572, 574]
576 Ops.SUB dtypes.f32 [544, 532]
577 Ops.SUB dtypes.f32 [543, 576]
578 Ops.ADD dtypes.f32 [575, 577]
579 Ops.MUL dtypes.f32 [578, 546]
580 Ops.ADD dtypes.f32 [569, 579]
581 Ops.ADD dtypes.f32 [547, 580]
582 Ops.WHERE dtypes.f32 [297, 503, 581]
583 Ops.MUL dtypes.f32 [582, 582]
584 Ops.MUL dtypes.f32 [75, 583]
585 Ops.SUB dtypes.f32 [103, 584]
586 Ops.SUB dtypes.f32 [103, 585]
587 Ops.SUB dtypes.f32 [586, 584]
588 Ops.MUL dtypes.f32 [583, 583]
589 Ops.CONST dtypes.weakfloat [] -2.7557314297155244e-07
590 Ops.CAST dtypes.f32 [589] dtypes.f32
591 Ops.MUL dtypes.f32 [590, 583]
592 Ops.CONST dtypes.weakfloat [] 2.4801587642286904e-05
593 Ops.CAST dtypes.f32 [592] dtypes.f32
594 Ops.ADD dtypes.f32 [591, 593]
595 Ops.MUL dtypes.f32 [594, 583]
596 Ops.CONST dtypes.weakfloat [] -0.0013888889225199819
597 Ops.CAST dtypes.f32 [596] dtypes.f32
598 Ops.ADD dtypes.f32 [595, 597]
599 Ops.MUL dtypes.f32 [598, 583]
600 Ops.CONST dtypes.weakfloat [] 0.0416666679084301
601 Ops.CAST dtypes.f32 [600] dtypes.f32
602 Ops.ADD dtypes.f32 [599, 601]
603 Ops.MUL dtypes.f32 [588, 602]
604 Ops.SUB dtypes.f32 [503, 496]
605 Ops.SUB dtypes.f32 [502, 604]
606 Ops.SUB dtypes.f32 [581, 547]
607 Ops.SUB dtypes.f32 [580, 606]
608 Ops.WHERE dtypes.f32 [297, 605, 607]
609 Ops.MUL dtypes.f32 [582, 608]
610 Ops.SUB dtypes.f32 [603, 609]
611 Ops.ADD dtypes.f32 [587, 610]
612 Ops.ADD dtypes.f32 [585, 611]
613 Ops.MUL dtypes.f32 [75, 608]
614 Ops.MUL dtypes.f32 [583, 582]
615 Ops.CONST dtypes.weakfloat [] 2.7557314297155244e-06
616 Ops.CAST dtypes.f32 [615] dtypes.f32
617 Ops.MUL dtypes.f32 [616, 583]
618 Ops.CONST dtypes.weakfloat [] -0.00019841270113829523
619 Ops.CAST dtypes.f32 [618] dtypes.f32
620 Ops.ADD dtypes.f32 [617, 619]
621 Ops.MUL dtypes.f32 [620, 583]
622 Ops.CONST dtypes.weakfloat [] 0.008333333767950535
623 Ops.CAST dtypes.f32 [622] dtypes.f32
624 Ops.ADD dtypes.f32 [621, 623]
625 Ops.MUL dtypes.f32 [614, 624]
626 Ops.SUB dtypes.f32 [613, 625]
627 Ops.MUL dtypes.f32 [583, 626]
628 Ops.SUB dtypes.f32 [627, 608]
629 Ops.CONST dtypes.weakfloat [] -0.1666666716337204
630 Ops.CAST dtypes.f32 [629] dtypes.f32
631 Ops.MUL dtypes.f32 [614, 630]
632 Ops.SUB dtypes.f32 [628, 631]
633 Ops.SUB dtypes.f32 [582, 632]
634 Ops.WHERE dtypes.f32 [483, 612, 633]
635 Ops.MUL dtypes.f32 [634, 293]
636 Ops.NEG dtypes.f32 [635]
637 Ops.WHERE dtypes.f32 [481, 636, 635]
638 Ops.WHERE dtypes.f32 [291, 637, 290]
639 Ops.WHERE dtypes.f32 [287, 638, 48]
640 Ops.WHERE dtypes.f32 [286, 48, 639]
641 Ops.WHERE dtypes.f32 [285, 640, 48]
642 Ops.ADD dtypes.f32 [258, 641]
643 Ops.INDEX dtypes.f32 [642, 3]
644 Ops.INDEX dtypes.f32 [642, 12]
645 Ops.INDEX dtypes.f32 [642, 15]
646 Ops.INDEX dtypes.f32 [642, 18]
647 Ops.STACK dtypes.f32 [643, 644, 645, 646]
648 Ops.STORE dtypes.void [6, 647]
649 Ops.SHRINK dtypes.f32 [1, 5, 5]
650 Ops.INDEX dtypes.f32 [642, 5]
651 Ops.INDEX dtypes.f32 [642, 335]
652 Ops.CONST dtypes.weakint [] 6
653 Ops.CAST dtypes.i32 [652] dtypes.i32
654 Ops.INDEX dtypes.f32 [642, 653]
655 Ops.CONST dtypes.weakint [] 7
656 Ops.CAST dtypes.i32 [655] dtypes.i32
657 Ops.INDEX dtypes.f32 [642, 656]
658 Ops.STACK dtypes.f32 [650, 651, 654, 657]
659 Ops.STORE dtypes.void [649, 658]
660 Ops.SHRINK dtypes.f32 [1, 27, 5]
661 Ops.INDEX dtypes.f32 [642, 27]
662 Ops.CONST dtypes.weakint [] 9
663 Ops.CAST dtypes.i32 [662] dtypes.i32
664 Ops.INDEX dtypes.f32 [642, 663]
665 Ops.CONST dtypes.weakint [] 10
666 Ops.CAST dtypes.i32 [665] dtypes.i32
667 Ops.INDEX dtypes.f32 [642, 666]
668 Ops.CONST dtypes.weakint [] 11
669 Ops.CAST dtypes.i32 [668] dtypes.i32
670 Ops.INDEX dtypes.f32 [642, 669]
671 Ops.STACK dtypes.f32 [661, 664, 667, 670]
672 Ops.STORE dtypes.void [660, 671]
673 Ops.SHRINK dtypes.f32 [1, 35, 5]
674 Ops.INDEX dtypes.f32 [642, 35]
675 Ops.CONST dtypes.weakint [] 13
676 Ops.CAST dtypes.i32 [675] dtypes.i32
677 Ops.INDEX dtypes.f32 [642, 676]
678 Ops.CONST dtypes.weakint [] 14
679 Ops.CAST dtypes.i32 [678] dtypes.i32
680 Ops.INDEX dtypes.f32 [642, 679]
681 Ops.CONST dtypes.weakint [] 15
682 Ops.CAST dtypes.i32 [681] dtypes.i32
683 Ops.INDEX dtypes.f32 [642, 682]
684 Ops.STACK dtypes.f32 [674, 677, 680, 683]
685 Ops.STORE dtypes.void [673, 684]
686 Ops.SINK dtypes.void [648, 648, 648, 648, 659, 659, 659, 659, 672, 672, 672, 672, 685, 685, 685, 685] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
687 Ops.PARAM dtypes.u8 [369] ParamArg(slot=0, dtype=dtypes.u8, name="args")
688 Ops.BITCAST dtypes.u64 [687] dtypes.u64
689 Ops.INDEX dtypes.u64 [688, 3]
690 Ops.LOAD dtypes.u64 [689]
691 Ops.REFPARAM dtypes.f32 [0, 690] ParamArg(slot=0, dtype=dtypes.f32)
692 Ops.SHRINK dtypes.f32 [691, 3, 5]
693 Ops.INDEX dtypes.u64 [688, 12]
694 Ops.LOAD dtypes.u64 [693]
695 Ops.REFPARAM dtypes.f32 [0, 694] ParamArg(slot=1, dtype=dtypes.f32)
696 Ops.SHRINK dtypes.f32 [695, 3, 5]
697 Ops.LOAD dtypes.f32 [696]
698 Ops.INDEX dtypes.f32 [697, 3]
699 Ops.INDEX dtypes.f32 [697, 12]
700 Ops.INDEX dtypes.f32 [697, 15]
701 Ops.INDEX dtypes.f32 [697, 18]
702 Ops.SHRINK dtypes.f32 [695, 5, 5]
703 Ops.LOAD dtypes.f32 [702]
704 Ops.INDEX dtypes.f32 [703, 3]
705 Ops.INDEX dtypes.f32 [703, 12]
706 Ops.INDEX dtypes.f32 [703, 15]
707 Ops.INDEX dtypes.f32 [703, 18]
708 Ops.SHRINK dtypes.f32 [695, 27, 5]
709 Ops.LOAD dtypes.f32 [708]
710 Ops.INDEX dtypes.f32 [709, 3]
711 Ops.INDEX dtypes.f32 [709, 12]
712 Ops.INDEX dtypes.f32 [709, 15]
713 Ops.INDEX dtypes.f32 [709, 18]
714 Ops.SHRINK dtypes.f32 [695, 35, 5]
715 Ops.LOAD dtypes.f32 [714]
716 Ops.INDEX dtypes.f32 [715, 3]
717 Ops.INDEX dtypes.f32 [715, 12]
718 Ops.INDEX dtypes.f32 [715, 15]
719 Ops.INDEX dtypes.f32 [715, 18]
720 Ops.STACK dtypes.f32 [698, 699, 700, 701, 704, 705, 706, 707, 710, 711, 712, 713, 716, 717, 718, 719]
721 Ops.MUL dtypes.f32 [720, 44]
722 Ops.CMPNE dtypes.bool [721, 721]
723 Ops.CMPLT dtypes.bool [721, 50]
724 Ops.CMPLT dtypes.bool [721, 55]
725 Ops.CMPEQ dtypes.bool [724, 58]
726 Ops.CMPNE dtypes.bool [721, 61]
727 Ops.CMPNE dtypes.bool [721, 66]
728 Ops.WHERE dtypes.f32 [727, 721, 53]
729 Ops.WHERE dtypes.f32 [722, 53, 728]
730 Ops.WHERE dtypes.f32 [726, 729, 53]
731 Ops.CMPLT dtypes.bool [730, 53]
732 Ops.WHERE dtypes.f32 [731, 73, 75]
733 Ops.ADD dtypes.f32 [730, 732]
734 Ops.CAST dtypes.i32 [733] dtypes.i32
735 Ops.CAST dtypes.f32 [734] dtypes.f32
736 Ops.SUB dtypes.f32 [730, 735]
737 Ops.MUL dtypes.f32 [63, 736]
738 Ops.ADD dtypes.f32 [737, 83]
739 Ops.MUL dtypes.f32 [738, 736]
740 Ops.ADD dtypes.f32 [739, 87]
741 Ops.MUL dtypes.f32 [740, 736]
742 Ops.ADD dtypes.f32 [741, 91]
743 Ops.MUL dtypes.f32 [742, 736]
744 Ops.ADD dtypes.f32 [743, 95]
745 Ops.MUL dtypes.f32 [744, 736]
746 Ops.ADD dtypes.f32 [745, 99]
747 Ops.MUL dtypes.f32 [746, 736]
748 Ops.ADD dtypes.f32 [747, 103]
749 Ops.SHR dtypes.i32 [734, 12]
750 Ops.ADD dtypes.i32 [749, 107]
751 Ops.CAST dtypes.u32 [750] dtypes.u32
752 Ops.SHL dtypes.u32 [751, 111]
753 Ops.CAST dtypes.i32 [752] dtypes.i32
754 Ops.BITCAST dtypes.f32 [753] dtypes.f32
755 Ops.MUL dtypes.f32 [748, 754]
756 Ops.CAST dtypes.u32 [734] dtypes.u32
757 Ops.CAST dtypes.u32 [749] dtypes.u32
758 Ops.SUB dtypes.u32 [756, 757]
759 Ops.CAST dtypes.i32 [758] dtypes.i32
760 Ops.CAST dtypes.u32 [759] dtypes.u32
761 Ops.ADD dtypes.u32 [760, 121]
762 Ops.CAST dtypes.i32 [761] dtypes.i32
763 Ops.CAST dtypes.u32 [762] dtypes.u32
764 Ops.SHL dtypes.u32 [763, 111]
765 Ops.CAST dtypes.i32 [764] dtypes.i32
766 Ops.BITCAST dtypes.f32 [765] dtypes.f32
767 Ops.MUL dtypes.f32 [755, 766]
768 Ops.WHERE dtypes.f32 [725, 61, 767]
769 Ops.WHERE dtypes.f32 [723, 53, 768]
770 Ops.WHERE dtypes.f32 [722, 48, 769]
771 Ops.INDEX dtypes.u64 [688, 15]
772 Ops.LOAD dtypes.u64 [771]
773 Ops.REFPARAM dtypes.f32 [0, 772] ParamArg(slot=2, dtype=dtypes.f32)
774 Ops.SHRINK dtypes.f32 [773, 3, 5]
775 Ops.LOAD dtypes.f32 [774]
776 Ops.INDEX dtypes.f32 [775, 3]
777 Ops.INDEX dtypes.f32 [775, 12]
778 Ops.INDEX dtypes.f32 [775, 15]
779 Ops.INDEX dtypes.f32 [775, 18]
780 Ops.SHRINK dtypes.f32 [773, 5, 5]
781 Ops.LOAD dtypes.f32 [780]
782 Ops.INDEX dtypes.f32 [781, 3]
783 Ops.INDEX dtypes.f32 [781, 12]
784 Ops.INDEX dtypes.f32 [781, 15]
785 Ops.INDEX dtypes.f32 [781, 18]
786 Ops.SHRINK dtypes.f32 [773, 27, 5]
787 Ops.LOAD dtypes.f32 [786]
788 Ops.INDEX dtypes.f32 [787, 3]
789 Ops.INDEX dtypes.f32 [787, 12]
790 Ops.INDEX dtypes.f32 [787, 15]
791 Ops.INDEX dtypes.f32 [787, 18]
792 Ops.SHRINK dtypes.f32 [773, 35, 5]
793 Ops.LOAD dtypes.f32 [792]
794 Ops.INDEX dtypes.f32 [793, 3]
795 Ops.INDEX dtypes.f32 [793, 12]
796 Ops.INDEX dtypes.f32 [793, 15]
797 Ops.INDEX dtypes.f32 [793, 18]
798 Ops.STACK dtypes.f32 [776, 777, 778, 779, 782, 783, 784, 785, 788, 789, 790, 791, 794, 795, 796, 797]
799 Ops.CMPNE dtypes.bool [798, 798]
800 Ops.CMPLT dtypes.bool [798, 160]
801 Ops.FDIV dtypes.f32 [103, 798]
802 Ops.CMPNE dtypes.bool [801, 66]
803 Ops.CMPNE dtypes.bool [798, 53]
804 Ops.CMPNE dtypes.bool [798, 61]
805 Ops.CMPLT dtypes.bool [798, 167]
806 Ops.MUL dtypes.f32 [798, 170]
807 Ops.WHERE dtypes.f32 [805, 806, 798]
808 Ops.BITCAST dtypes.i32 [807] dtypes.i32
809 Ops.CAST dtypes.u32 [808] dtypes.u32
810 Ops.MUL dtypes.f32 [807, 176]
811 Ops.BITCAST dtypes.i32 [810] dtypes.i32
812 Ops.SHR dtypes.i32 [811, 179]
813 Ops.AND dtypes.i32 [812, 182]
814 Ops.ADD dtypes.i32 [813, 185]
815 Ops.CAST dtypes.f32 [814] dtypes.f32
816 Ops.NEG dtypes.f32 [815]
817 Ops.CAST dtypes.i32 [816] dtypes.i32
818 Ops.CAST dtypes.u32 [817] dtypes.u32
819 Ops.SHL dtypes.u32 [818, 111]
820 Ops.CAST dtypes.i32 [819] dtypes.i32
821 Ops.CAST dtypes.u32 [820] dtypes.u32
822 Ops.ADD dtypes.u32 [809, 821]
823 Ops.CAST dtypes.i32 [822] dtypes.i32
824 Ops.BITCAST dtypes.f32 [823] dtypes.f32
825 Ops.ADD dtypes.f32 [824, 198]
826 Ops.MUL dtypes.f32 [75, 825]
827 Ops.MUL dtypes.f32 [826, 825]
828 Ops.SUB dtypes.f32 [825, 827]
829 Ops.BITCAST dtypes.u32 [828] dtypes.u32
830 Ops.AND dtypes.u32 [829, 205]
831 Ops.BITCAST dtypes.f32 [830] dtypes.f32
832 Ops.SUB dtypes.f32 [825, 831]
833 Ops.SUB dtypes.f32 [832, 827]
834 Ops.ADD dtypes.f32 [211, 825]
835 Ops.FDIV dtypes.f32 [103, 834]
836 Ops.MUL dtypes.f32 [825, 835]
837 Ops.MUL dtypes.f32 [836, 836]
838 Ops.MUL dtypes.f32 [217, 837]
839 Ops.ADD dtypes.f32 [838, 220]
840 Ops.MUL dtypes.f32 [839, 837]
841 Ops.ADD dtypes.f32 [840, 224]
842 Ops.MUL dtypes.f32 [841, 837]
843 Ops.ADD dtypes.f32 [842, 228]
844 Ops.MUL dtypes.f32 [837, 843]
845 Ops.ADD dtypes.f32 [827, 844]
846 Ops.MUL dtypes.f32 [836, 845]
847 Ops.ADD dtypes.f32 [833, 846]
848 Ops.ADD dtypes.f32 [847, 831]
849 Ops.MUL dtypes.f32 [848, 236]
850 Ops.MUL dtypes.f32 [847, 239]
851 Ops.ADD dtypes.f32 [849, 850]
852 Ops.ADD dtypes.f32 [815, 243]
853 Ops.WHERE dtypes.f32 [805, 852, 815]
854 Ops.MUL dtypes.f32 [831, 239]
855 Ops.ADD dtypes.f32 [853, 854]
856 Ops.SUB dtypes.f32 [853, 855]
857 Ops.ADD dtypes.f32 [856, 854]
858 Ops.ADD dtypes.f32 [851, 857]
859 Ops.ADD dtypes.f32 [858, 855]
860 Ops.WHERE dtypes.f32 [804, 859, 61]
861 Ops.WHERE dtypes.f32 [803, 860, 66]
862 Ops.WHERE dtypes.f32 [802, 861, 66]
863 Ops.WHERE dtypes.f32 [800, 48, 862]
864 Ops.WHERE dtypes.f32 [799, 48, 863]
865 Ops.MUL dtypes.f32 [864, 99]
866 Ops.ADD dtypes.f32 [770, 865]
867 Ops.INDEX dtypes.u64 [688, 18]
868 Ops.LOAD dtypes.u64 [867]
869 Ops.REFPARAM dtypes.f32 [0, 868] ParamArg(slot=3, dtype=dtypes.f32)
870 Ops.SHRINK dtypes.f32 [869, 3, 5]
871 Ops.LOAD dtypes.f32 [870]
872 Ops.INDEX dtypes.f32 [871, 3]
873 Ops.INDEX dtypes.f32 [871, 12]
874 Ops.INDEX dtypes.f32 [871, 15]
875 Ops.INDEX dtypes.f32 [871, 18]
876 Ops.SHRINK dtypes.f32 [869, 5, 5]
877 Ops.LOAD dtypes.f32 [876]
878 Ops.INDEX dtypes.f32 [877, 3]
879 Ops.INDEX dtypes.f32 [877, 12]
880 Ops.INDEX dtypes.f32 [877, 15]
881 Ops.INDEX dtypes.f32 [877, 18]
882 Ops.SHRINK dtypes.f32 [869, 27, 5]
883 Ops.LOAD dtypes.f32 [882]
884 Ops.INDEX dtypes.f32 [883, 3]
885 Ops.INDEX dtypes.f32 [883, 12]
886 Ops.INDEX dtypes.f32 [883, 15]
887 Ops.INDEX dtypes.f32 [883, 18]
888 Ops.SHRINK dtypes.f32 [869, 35, 5]
889 Ops.LOAD dtypes.f32 [888]
890 Ops.INDEX dtypes.f32 [889, 3]
891 Ops.INDEX dtypes.f32 [889, 12]
892 Ops.INDEX dtypes.f32 [889, 15]
893 Ops.INDEX dtypes.f32 [889, 18]
894 Ops.STACK dtypes.f32 [872, 873, 874, 875, 878, 879, 880, 881, 884, 885, 886, 887, 890, 891, 892, 893]
895 Ops.CMPNE dtypes.bool [894, 61]
896 Ops.CMPNE dtypes.bool [894, 894]
897 Ops.CMPNE dtypes.bool [894, 66]
898 Ops.WHERE dtypes.f32 [897, 894, 53]
899 Ops.WHERE dtypes.f32 [896, 53, 898]
900 Ops.WHERE dtypes.f32 [895, 899, 53]
901 Ops.CMPNE dtypes.bool [900, 53]
902 Ops.CMPLT dtypes.bool [900, 53]
903 Ops.WHERE dtypes.f32 [902, 198, 103]
904 Ops.MUL dtypes.f32 [900, 903]
905 Ops.CMPLT dtypes.bool [904, 296]
906 Ops.MUL dtypes.f32 [904, 299]
907 Ops.CMPLT dtypes.bool [906, 53]
908 Ops.WHERE dtypes.f32 [907, 73, 75]
909 Ops.ADD dtypes.f32 [906, 908]
910 Ops.CAST dtypes.i32 [909] dtypes.i32
911 Ops.BITCAST dtypes.u32 [904] dtypes.u32
912 Ops.AND dtypes.u32 [911, 307]
913 Ops.OR dtypes.u32 [912, 310]
914 Ops.BITCAST dtypes.f32 [913] dtypes.f32
915 Ops.MUL dtypes.f32 [914, 314]
916 Ops.CAST dtypes.u64 [915] dtypes.u64
917 Ops.AND dtypes.u64 [916, 318]
918 Ops.SHR dtypes.u32 [911, 111]
919 Ops.AND dtypes.u32 [918, 321]
920 Ops.ADD dtypes.u32 [919, 324]
921 Ops.CAST dtypes.i32 [920] dtypes.i32
922 Ops.CAST dtypes.u32 [921] dtypes.u32
923 Ops.ADD dtypes.u32 [922, 329]
924 Ops.CAST dtypes.i32 [923] dtypes.i32
925 Ops.CMPLT dtypes.bool [924, 3]
926 Ops.WHERE dtypes.i32 [925, 3, 924]
927 Ops.SHR dtypes.i32 [926, 335]
928 Ops.AND dtypes.i32 [927, 12]
929 Ops.CMPNE dtypes.bool [928, 3]
930 Ops.AND dtypes.i32 [927, 15]
931 Ops.CMPNE dtypes.bool [930, 3]
932 Ops.AND dtypes.i32 [927, 5]
933 Ops.CMPNE dtypes.bool [932, 3]
934 Ops.WHERE dtypes.u64 [933, 344, 345]
935 Ops.WHERE dtypes.u64 [933, 348, 345]
936 Ops.WHERE dtypes.u64 [931, 934, 935]
937 Ops.WHERE dtypes.u64 [933, 352, 345]
938 Ops.WHERE dtypes.u64 [933, 355, 345]
939 Ops.WHERE dtypes.u64 [931, 937, 938]
940 Ops.WHERE dtypes.u64 [929, 936, 939]
941 Ops.AND dtypes.i32 [926, 360]
942 Ops.CAST dtypes.u64 [941] dtypes.u64
943 Ops.SHL dtypes.u64 [940, 942]
944 Ops.WHERE dtypes.u64 [933, 365, 355]
945 Ops.WHERE dtypes.u64 [931, 944, 937]
946 Ops.WHERE dtypes.u64 [929, 945, 936]
947 Ops.SUB dtypes.u64 [370, 942]
948 Ops.SHR dtypes.u64 [946, 947]
949 Ops.OR dtypes.u64 [943, 948]
950 Ops.AND dtypes.u64 [949, 318]
951 Ops.MUL dtypes.u64 [917, 950]
952 Ops.AND dtypes.u64 [951, 318]
953 Ops.SHL dtypes.u64 [946, 942]
954 Ops.WHERE dtypes.u64 [933, 379, 348]
955 Ops.WHERE dtypes.u64 [931, 954, 934]
956 Ops.WHERE dtypes.u64 [929, 955, 945]
957 Ops.SHR dtypes.u64 [956, 947]
958 Ops.OR dtypes.u64 [953, 957]
959 Ops.AND dtypes.u64 [958, 318]
960 Ops.MUL dtypes.u64 [917, 959]
961 Ops.SHR dtypes.u64 [960, 370]
962 Ops.ADD dtypes.u64 [952, 961]
963 Ops.AND dtypes.u64 [960, 318]
964 Ops.SHL dtypes.u64 [956, 942]
965 Ops.WHERE dtypes.u64 [933, 392, 352]
966 Ops.WHERE dtypes.u64 [931, 965, 944]
967 Ops.WHERE dtypes.u64 [929, 966, 955]
968 Ops.SHR dtypes.u64 [967, 947]
969 Ops.OR dtypes.u64 [964, 968]
970 Ops.AND dtypes.u64 [969, 318]
971 Ops.MUL dtypes.u64 [917, 970]
972 Ops.SHR dtypes.u64 [971, 370]
973 Ops.ADD dtypes.u64 [963, 972]
974 Ops.AND dtypes.u64 [971, 318]
975 Ops.SHL dtypes.u64 [967, 942]
976 Ops.WHERE dtypes.u64 [933, 405, 344]
977 Ops.WHERE dtypes.u64 [931, 976, 954]
978 Ops.WHERE dtypes.u64 [929, 977, 966]
979 Ops.SHR dtypes.u64 [978, 947]
980 Ops.OR dtypes.u64 [975, 979]
981 Ops.AND dtypes.u64 [980, 318]
982 Ops.MUL dtypes.u64 [917, 981]
983 Ops.SHR dtypes.u64 [982, 370]
984 Ops.ADD dtypes.u64 [974, 983]
985 Ops.AND dtypes.u64 [982, 318]
986 Ops.SHL dtypes.u64 [978, 942]
987 Ops.WHERE dtypes.u64 [933, 418, 365]
988 Ops.WHERE dtypes.u64 [931, 987, 965]
989 Ops.WHERE dtypes.u64 [929, 988, 977]
990 Ops.SHR dtypes.u64 [989, 947]
991 Ops.OR dtypes.u64 [986, 990]
992 Ops.AND dtypes.u64 [991, 318]
993 Ops.MUL dtypes.u64 [917, 992]
994 Ops.SHR dtypes.u64 [993, 370]
995 Ops.ADD dtypes.u64 [985, 994]
996 Ops.AND dtypes.u64 [993, 318]
997 Ops.SHL dtypes.u64 [989, 942]
998 Ops.WHERE dtypes.u64 [933, 431, 379]
999 Ops.WHERE dtypes.u64 [931, 998, 976]
1000 Ops.WHERE dtypes.u64 [929, 999, 988]
1001 Ops.SHR dtypes.u64 [1000, 947]
1002 Ops.OR dtypes.u64 [997, 1001]
1003 Ops.AND dtypes.u64 [1002, 318]
1004 Ops.MUL dtypes.u64 [917, 1003]
1005 Ops.SHR dtypes.u64 [1004, 370]
1006 Ops.ADD dtypes.u64 [996, 1005]
1007 Ops.AND dtypes.u64 [1004, 318]
1008 Ops.SHL dtypes.u64 [1000, 942]
1009 Ops.WHERE dtypes.u64 [933, 444, 392]
1010 Ops.WHERE dtypes.u64 [931, 1009, 987]
1011 Ops.WHERE dtypes.u64 [929, 1010, 999]
1012 Ops.SHR dtypes.u64 [1011, 947]
1013 Ops.OR dtypes.u64 [1008, 1012]
1014 Ops.AND dtypes.u64 [1013, 318]
1015 Ops.MUL dtypes.u64 [917, 1014]
1016 Ops.SHR dtypes.u64 [1015, 370]
1017 Ops.ADD dtypes.u64 [1007, 1016]
1018 Ops.ADD dtypes.u64 [1017, 345]
1019 Ops.SHR dtypes.u64 [1018, 370]
1020 Ops.ADD dtypes.u64 [1006, 1019]
1021 Ops.SHR dtypes.u64 [1020, 370]
1022 Ops.ADD dtypes.u64 [995, 1021]
1023 Ops.SHR dtypes.u64 [1022, 370]
1024 Ops.ADD dtypes.u64 [984, 1023]
1025 Ops.SHR dtypes.u64 [1024, 370]
1026 Ops.ADD dtypes.u64 [973, 1025]
1027 Ops.SHR dtypes.u64 [1026, 370]
1028 Ops.ADD dtypes.u64 [962, 1027]
1029 Ops.AND dtypes.u64 [1028, 318]
1030 Ops.SHL dtypes.u64 [1029, 370]
1031 Ops.AND dtypes.u64 [1026, 318]
1032 Ops.OR dtypes.u64 [1030, 1031]
1033 Ops.SHR dtypes.u64 [1032, 470]
1034 Ops.SHR dtypes.u64 [1032, 473]
1035 Ops.AND dtypes.u64 [1034, 475]
1036 Ops.ADD dtypes.u64 [1033, 1035]
1037 Ops.CAST dtypes.i32 [1036] dtypes.i32
1038 Ops.WHERE dtypes.i32 [905, 910, 1037]
1039 Ops.AND dtypes.i32 [1038, 15]
1040 Ops.CMPNE dtypes.bool [1039, 3]
1041 Ops.AND dtypes.i32 [1038, 12]
1042 Ops.CMPNE dtypes.bool [1041, 3]
1043 Ops.CAST dtypes.f32 [910] dtypes.f32
1044 Ops.MUL dtypes.f32 [1043, 486]
1045 Ops.MUL dtypes.f32 [1043, 489]
1046 Ops.ADD dtypes.f32 [1045, 904]
1047 Ops.ADD dtypes.f32 [1044, 1046]
1048 Ops.MUL dtypes.f32 [1043, 494]
1049 Ops.ADD dtypes.f32 [1047, 1048]
1050 Ops.SUB dtypes.f32 [1049, 1047]
1051 Ops.SUB dtypes.f32 [1048, 1050]
1052 Ops.MUL dtypes.f32 [1043, 500]
1053 Ops.ADD dtypes.f32 [1051, 1052]
1054 Ops.ADD dtypes.f32 [1049, 1053]
1055 Ops.AND dtypes.u64 [1032, 505]
1056 Ops.CAST dtypes.i64 [1055] dtypes.i64
1057 Ops.CAST dtypes.i64 [1035] dtypes.i64
1058 Ops.SHL dtypes.i64 [1057, 509]
1059 Ops.SUB dtypes.i64 [1056, 1058]
1060 Ops.SHR dtypes.i64 [1059, 513]
1061 Ops.CAST dtypes.f32 [1060] dtypes.f32
1062 Ops.MUL dtypes.f32 [1061, 517]
1063 Ops.SHR dtypes.i64 [1059, 520]
1064 Ops.AND dtypes.i64 [1063, 523]
1065 Ops.CAST dtypes.f32 [1064] dtypes.f32
1066 Ops.MUL dtypes.f32 [1065, 527]
1067 Ops.ADD dtypes.f32 [1062, 1066]
1068 Ops.AND dtypes.i64 [1059, 523]
1069 Ops.CAST dtypes.f32 [1068] dtypes.f32
1070 Ops.ADD dtypes.f32 [1067, 1069]
1071 Ops.AND dtypes.u64 [1024, 318]
1072 Ops.SHL dtypes.u64 [1071, 370]
1073 Ops.AND dtypes.u64 [1022, 318]
1074 Ops.OR dtypes.u64 [1072, 1073]
1075 Ops.SHR dtypes.u64 [1074, 538]
1076 Ops.CAST dtypes.f32 [1075] dtypes.f32
1077 Ops.MUL dtypes.f32 [1076, 542]
1078 Ops.ADD dtypes.f32 [1070, 1077]
1079 Ops.MUL dtypes.f32 [1078, 546]
1080 Ops.MUL dtypes.f32 [1078, 549]
1081 Ops.SUB dtypes.f32 [1080, 1078]
1082 Ops.SUB dtypes.f32 [1080, 1081]
1083 Ops.MUL dtypes.f32 [1082, 554]
1084 Ops.SUB dtypes.f32 [1083, 1079]
1085 Ops.MUL dtypes.f32 [1082, 558]
1086 Ops.ADD dtypes.f32 [1084, 1085]
1087 Ops.SUB dtypes.f32 [1078, 1082]
1088 Ops.MUL dtypes.f32 [1087, 554]
1089 Ops.ADD dtypes.f32 [1086, 1088]
1090 Ops.MUL dtypes.f32 [1087, 558]
1091 Ops.ADD dtypes.f32 [1089, 1090]
1092 Ops.MUL dtypes.f32 [1078, 567]
1093 Ops.ADD dtypes.f32 [1091, 1092]
1094 Ops.SUB dtypes.f32 [1067, 1062]
1095 Ops.SUB dtypes.f32 [1066, 1094]
1096 Ops.ADD dtypes.f32 [53, 1095]
1097 Ops.SUB dtypes.f32 [1070, 1067]
1098 Ops.SUB dtypes.f32 [1069, 1097]
1099 Ops.ADD dtypes.f32 [1096, 1098]
1100 Ops.SUB dtypes.f32 [1078, 1070]
1101 Ops.SUB dtypes.f32 [1077, 1100]
1102 Ops.ADD dtypes.f32 [1099, 1101]
1103 Ops.MUL dtypes.f32 [1102, 546]
1104 Ops.ADD dtypes.f32 [1093, 1103]
1105 Ops.ADD dtypes.f32 [1079, 1104]
1106 Ops.WHERE dtypes.f32 [905, 1054, 1105]
1107 Ops.MUL dtypes.f32 [1106, 1106]
1108 Ops.MUL dtypes.f32 [75, 1107]
1109 Ops.SUB dtypes.f32 [103, 1108]
1110 Ops.SUB dtypes.f32 [103, 1109]
1111 Ops.SUB dtypes.f32 [1110, 1108]
1112 Ops.MUL dtypes.f32 [1107, 1107]
1113 Ops.MUL dtypes.f32 [590, 1107]
1114 Ops.ADD dtypes.f32 [1113, 593]
1115 Ops.MUL dtypes.f32 [1114, 1107]
1116 Ops.ADD dtypes.f32 [1115, 597]
1117 Ops.MUL dtypes.f32 [1116, 1107]
1118 Ops.ADD dtypes.f32 [1117, 601]
1119 Ops.MUL dtypes.f32 [1112, 1118]
1120 Ops.SUB dtypes.f32 [1054, 1049]
1121 Ops.SUB dtypes.f32 [1053, 1120]
1122 Ops.SUB dtypes.f32 [1105, 1079]
1123 Ops.SUB dtypes.f32 [1104, 1122]
1124 Ops.WHERE dtypes.f32 [905, 1121, 1123]
1125 Ops.MUL dtypes.f32 [1106, 1124]
1126 Ops.SUB dtypes.f32 [1119, 1125]
1127 Ops.ADD dtypes.f32 [1111, 1126]
1128 Ops.ADD dtypes.f32 [1109, 1127]
1129 Ops.MUL dtypes.f32 [75, 1124]
1130 Ops.MUL dtypes.f32 [1107, 1106]
1131 Ops.MUL dtypes.f32 [616, 1107]
1132 Ops.ADD dtypes.f32 [1131, 619]
1133 Ops.MUL dtypes.f32 [1132, 1107]
1134 Ops.ADD dtypes.f32 [1133, 623]
1135 Ops.MUL dtypes.f32 [1130, 1134]
1136 Ops.SUB dtypes.f32 [1129, 1135]
1137 Ops.MUL dtypes.f32 [1107, 1136]
1138 Ops.SUB dtypes.f32 [1137, 1124]
1139 Ops.MUL dtypes.f32 [1130, 630]
1140 Ops.SUB dtypes.f32 [1138, 1139]
1141 Ops.SUB dtypes.f32 [1106, 1140]
1142 Ops.WHERE dtypes.f32 [1042, 1128, 1141]
1143 Ops.MUL dtypes.f32 [1142, 903]
1144 Ops.NEG dtypes.f32 [1143]
1145 Ops.WHERE dtypes.f32 [1040, 1144, 1143]
1146 Ops.WHERE dtypes.f32 [901, 1145, 900]
1147 Ops.WHERE dtypes.f32 [897, 1146, 48]
1148 Ops.WHERE dtypes.f32 [896, 48, 1147]
1149 Ops.WHERE dtypes.f32 [895, 1148, 48]
1150 Ops.ADD dtypes.f32 [866, 1149]
1151 Ops.INDEX dtypes.f32 [1150, 3]
1152 Ops.INDEX dtypes.f32 [1150, 12]
1153 Ops.INDEX dtypes.f32 [1150, 15]
1154 Ops.INDEX dtypes.f32 [1150, 18]
1155 Ops.STACK dtypes.f32 [1151, 1152, 1153, 1154]
1156 Ops.STORE dtypes.void [692, 1155]
1157 Ops.SHRINK dtypes.f32 [691, 5, 5]
1158 Ops.INDEX dtypes.f32 [1150, 5]
1159 Ops.INDEX dtypes.f32 [1150, 335]
1160 Ops.INDEX dtypes.f32 [1150, 653]
1161 Ops.INDEX dtypes.f32 [1150, 656]
1162 Ops.STACK dtypes.f32 [1158, 1159, 1160, 1161]
1163 Ops.STORE dtypes.void [1157, 1162]
1164 Ops.SHRINK dtypes.f32 [691, 27, 5]
1165 Ops.INDEX dtypes.f32 [1150, 27]
1166 Ops.INDEX dtypes.f32 [1150, 663]
1167 Ops.INDEX dtypes.f32 [1150, 666]
1168 Ops.INDEX dtypes.f32 [1150, 669]
1169 Ops.STACK dtypes.f32 [1165, 1166, 1167, 1168]
1170 Ops.STORE dtypes.void [1164, 1169]
1171 Ops.SHRINK dtypes.f32 [691, 35, 5]
1172 Ops.INDEX dtypes.f32 [1150, 35]
1173 Ops.INDEX dtypes.f32 [1150, 676]
1174 Ops.INDEX dtypes.f32 [1150, 679]
1175 Ops.INDEX dtypes.f32 [1150, 682]
1176 Ops.STACK dtypes.f32 [1172, 1173, 1174, 1175]
1177 Ops.STORE dtypes.void [1171, 1176]
1178 Ops.SINK dtypes.void [1156, 1156, 1156, 1156, 1163, 1163, 1163, 1163, 1170, 1170, 1170, 1170, 1177, 1177, 1177, 1177] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=5328, lds=256, mem=256), optimized=True)
1179 Ops.LINEAR dtypes.void [369, 687, 688, 2, 3, 689, 690, 11, 12, 693, 694, 0, 4, 5, 695, 696, 697, 702, 703, 26, 27, 708, 709, 34, 35, 714, 715, 14, 15, 771, 772, 773, 774, 775, 780, 781, 786, 787, 792, 793, 17, 18, 867, 868, 869, 870, 871, 876, 877, 882, 883, 888, 889, 691, 692, 698, 699, 700, 701, 704, 705, 706, 707, 710, 711, 712, 713, 716, 717, 718, 719, 720, 43, 44, 721, 722, 47, 48, 49, 50, 723, 52, 53, 54, 55, 724, 57, 58, 725, 60, 61, 62, 63, 726, 65, 66, 727, 728, 729, 730, 731, 72, 73, 74, 75, 732, 733, 734, 735, 736, 737, 82, 83, 738, 739, 86, 87, 740, 741, 90, 91, 742, 743, 94, 95, 744, 745, 98, 99, 746, 747, 102, 103, 748, 749, 106, 107, 750, 751, 110, 111, 752, 753, 754, 755, 756, 757, 758, 759, 760, 121, 761, 762, 763, 764, 765, 766, 767, 768, 769, 770, 776, 777, 778, 779, 782, 783, 784, 785, 788, 789, 790, 791, 794, 795, 796, 797, 798, 799, 159, 160, 800, 801, 802, 803, 804, 166, 167, 805, 169, 170, 806, 807, 808, 809, 175, 176, 810, 811, 179, 812, 181, 182, 813, 184, 185, 814, 815, 816, 817, 818, 819, 820, 821, 822, 823, 824, 197, 198, 825, 826, 827, 828, 829, 204, 205, 830, 831, 832, 833, 210, 211, 834, 835, 836, 837, 216, 217, 838, 219, 220, 839, 840, 223, 224, 841, 842, 227, 228, 843, 844, 845, 846, 847, 848, 235, 236, 849, 238, 239, 850, 851, 242, 243, 852, 853, 854, 855, 856, 857, 858, 859, 860, 861, 862, 863, 864, 865, 866, 872, 873, 874, 875, 878, 879, 880, 881, 884, 885, 886, 887, 890, 891, 892, 893, 894, 895, 896, 897, 898, 899, 900, 901, 902, 903, 904, 295, 296, 905, 298, 299, 906, 907, 908, 909, 910, 911, 306, 307, 912, 309, 310, 913, 914, 313, 314, 915, 916, 317, 318, 917, 918, 321, 919, 323, 324, 920, 921, 922, 328, 329, 923, 924, 925, 926, 334, 335, 927, 928, 929, 930, 931, 932, 933, 343, 344, 345, 934, 347, 348, 935, 936, 351, 352, 937, 354, 355, 938, 939, 940, 359, 360, 941, 942, 943, 364, 365, 944, 945, 946, 370, 947, 948, 949, 950, 951, 952, 953, 378, 379, 954, 955, 956, 957, 958, 959, 960, 961, 962, 963, 964, 391, 392, 965, 966, 967, 968, 969, 970, 971, 972, 973, 974, 975, 404, 405, 976, 977, 978, 979, 980, 981, 982, 983, 984, 985, 986, 417, 418, 987, 988, 989, 990, 991, 992, 993, 994, 995, 996, 997, 430, 431, 998, 999, 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 443, 444, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 469, 470, 1033, 472, 473, 1034, 475, 1035, 1036, 1037, 1038, 1039, 1040, 1041, 1042, 1043, 485, 486, 1044, 488, 489, 1045, 1046, 1047, 493, 494, 1048, 1049, 1050, 1051, 499, 500, 1052, 1053, 1054, 504, 505, 1055, 1056, 1057, 509, 1058, 1059, 512, 513, 1060, 1061, 516, 517, 1062, 519, 520, 1063, 522, 523, 1064, 1065, 526, 527, 1066, 1067, 1068, 1069, 1070, 1071, 1072, 1073, 1074, 537, 538, 1075, 1076, 541, 542, 1077, 1078, 545, 546, 1079, 548, 549, 1080, 1081, 1082, 553, 554, 1083, 1084, 557, 558, 1085, 1086, 1087, 1088, 1089, 1090, 1091, 566, 567, 1092, 1093, 1094, 1095, 1096, 1097, 1098, 1099, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112, 589, 590, 1113, 592, 593, 1114, 1115, 596, 597, 1116, 1117, 600, 601, 1118, 1119, 1120, 1121, 1122, 1123, 1124, 1125, 1126, 1127, 1128, 1129, 1130, 615, 616, 1131, 618, 619, 1132, 1133, 622, 623, 1134, 1135, 1136, 1137, 1138, 629, 630, 1139, 1140, 1141, 1142, 1143, 1144, 1145, 1146, 1147, 1148, 1149, 1150, 1151, 1152, 1153, 1154, 1155, 1157, 1158, 1159, 652, 653, 1160, 655, 656, 1161, 1162, 1164, 1165, 662, 663, 1166, 665, 666, 1167, 668, 669, 1168, 1169, 1171, 1172, 675, 676, 1173, 678, 679, 1174, 681, 682, 1175, 1176, 1156, 1163, 1170, 1177, 1178]
1180 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned long unsigned_long16 __attribute__((aligned(8),ext_vector_type(16)));\ntypedef long long16 __attribute__((aligned(8),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+1));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_32))+2));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  unsigned long val11 = (*(((unsigned long*)(args_32))+3));\n  float4 val12 = (*((float4*)((((float*)(val11))+0))));\n  float4 val13 = (*((float4*)((((float*)(val11))+4))));\n  float4 val14 = (*((float4*)((((float*)(val11))+8))));\n  float4 val15 = (*((float4*)((((float*)(val11))+12))));\n  float16 alu0 = ((float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]}*1.4426950216293335f);\n  int16 alu1 = (alu0!=alu0);\n  float16 alu2 = ((alu0!=((float)(-__builtin_inff())))?alu0:0.0f);\n  float16 alu3 = (alu1?0.0f:alu2);\n  float16 alu4 = ((alu0!=((float)(__builtin_inff())))?alu3:0.0f);\n  float16 alu5 = ((alu4<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast0 = __builtin_convertvector((alu4+alu5), int16);\n  float16 cast1 = __builtin_convertvector(cast0, float16);\n  float16 alu6 = (alu4-cast1);\n  int16 alu7 = (cast0>>1);\n  unsigned_int16 cast2 = __builtin_convertvector((alu7+127), unsigned_int16);\n  int16 cast3 = __builtin_convertvector((cast2<<23u), int16);\n  unsigned_int16 cast4 = __builtin_convertvector(cast0, unsigned_int16);\n  unsigned_int16 cast5 = __builtin_convertvector(alu7, unsigned_int16);\n  int16 cast6 = __builtin_convertvector((cast4-cast5), int16);\n  unsigned_int16 cast7 = __builtin_convertvector(cast6, unsigned_int16);\n  int16 cast8 = __builtin_convertvector((cast7+127u), int16);\n  unsigned_int16 cast9 = __builtin_convertvector(cast8, unsigned_int16);\n  int16 cast10 = __builtin_convertvector((cast9<<23u), int16);\n  float16 alu8 = ((~((alu0<128.0f)^0))?((float)(__builtin_inff())):(((((((((((((0.00015359208919107914f*alu6)+0.0013392627006396651f)*alu6)+0.009618384763598442f)*alu6)+0.055503472685813904f)*alu6)+0.24022644758224487f)*alu6)+0.6931471824645996f)*alu6)+1.0f)*((float16)((int16)(cast3)))*((float16)((int16)(cast10)))));\n  float16 alu9 = ((alu0<-150.0f)?0.0f:alu8);\n  float16 alu10 = (alu1?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu9);\n  float16 cast11 = (float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]};\n  int16 alu11 = (cast11<1.1754943508222875e-38f);\n  float16 alu12 = (alu11?(cast11*1.8446744073709552e+19f):cast11);\n  unsigned_int16 cast12 = __builtin_convertvector(((int16)((float16)(alu12))), unsigned_int16);\n  float16 cast13 = __builtin_convertvector((((((int16)((float16)((alu12*1.4142135381698608f))))>>23)&255)+-127), float16);\n  int16 cast14 = __builtin_convertvector((-cast13), int16);\n  unsigned_int16 cast15 = __builtin_convertvector(cast14, unsigned_int16);\n  int16 cast16 = __builtin_convertvector((cast15<<23u), int16);\n  unsigned_int16 cast17 = __builtin_convertvector(cast16, unsigned_int16);\n  int16 cast18 = __builtin_convertvector((cast12+cast17), int16);\n  float16 alu13 = (((float16)((int16)(cast18)))+-1.0f);\n  float16 alu14 = (0.5f*alu13*alu13);\n  float16 cast19 = ((float16)((unsigned_int16)((((unsigned_int16)((float16)((alu13-alu14))))&4294963200u))));\n  float16 alu15 = (alu13*(1.0f/(2.0f+alu13)));\n  float16 alu16 = (alu15*alu15);\n  float16 alu17 = (((alu13-cast19)-alu14)+(alu15*(alu14+(alu16*((((((0.24279078841209412f*alu16)+0.2849878668785095f)*alu16)+0.40000972151756287f)*alu16)+0.6666666269302368f)))));\n  float16 alu18 = (alu11?(cast13+-64.0f):cast13);\n  float16 alu19 = (cast19*1.44287109375f);\n  float16 alu20 = (alu18+alu19);\n  float16 alu21 = ((cast11!=((float)(__builtin_inff())))?(((alu17+cast19)*-0.00017605285393074155f)+(alu17*1.44287109375f)+((alu18-alu20)+alu19)+alu20):((float)(__builtin_inff())));\n  float16 alu22 = ((cast11!=0.0f)?alu21:((float)(-__builtin_inff())));\n  float16 alu23 = (((1.0f/cast11)!=((float)(-__builtin_inff())))?alu22:((float)(-__builtin_inff())));\n  float16 alu24 = ((cast11<-0.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu23);\n  float16 alu25 = ((cast11!=cast11)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu24);\n  float16 cast20 = (float16){val12[0],val12[1],val12[2],val12[3],val13[0],val13[1],val13[2],val13[3],val14[0],val14[1],val14[2],val14[3],val15[0],val15[1],val15[2],val15[3]};\n  int16 alu26 = (cast20!=((float)(__builtin_inff())));\n  int16 alu27 = (cast20!=cast20);\n  int16 alu28 = (cast20!=((float)(-__builtin_inff())));\n  float16 alu29 = (alu28?cast20:0.0f);\n  float16 alu30 = (alu27?0.0f:alu29);\n  float16 alu31 = (alu26?alu30:0.0f);\n  float16 alu32 = ((alu31<0.0f)?((float16)(-1.0f)):1.0f);\n  float16 alu33 = (alu31*alu32);\n  int16 alu34 = (alu33<30.0f);\n  float16 alu35 = (alu33*0.6366197466850281f);\n  float16 alu36 = ((alu35<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast21 = __builtin_convertvector((alu35+alu36), int16);\n  unsigned_int16 cast22 = ((unsigned_int16)((float16)(alu33)));\n  unsigned_long16 cast23 = __builtin_convertvector((((float16)((unsigned_int16)(((cast22&2155872255u)|1056964608u))))*16777216.0f), unsigned_long16);\n  unsigned_long16 alu37 = (cast23&4294967295ul);\n  int16 cast24 = __builtin_convertvector((((cast22>>23u)&255u)+4294967170u), int16);\n  unsigned_int16 cast25 = __builtin_convertvector(cast24, unsigned_int16);\n  int16 cast26 = __builtin_convertvector((cast25+104u), int16);\n  int16 alu38 = ((cast26<0)?0:cast26);\n  int16 alu39 = (alu38>>5);\n  int16 alu40 = ((alu39&1)!=0);\n  int16 alu41 = ((alu39&2)!=0);\n  int16 alu42 = ((alu39&4)!=0);\n  unsigned_long16 alu43 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2102212464ul)):0ul);\n  unsigned_long16 alu44 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2475754826ul)):0ul);\n  unsigned_long16 alu45 = (__builtin_convertvector(alu41, long16)?alu43:alu44);\n  unsigned_long16 alu46 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2131351028ul)):0ul);\n  unsigned_long16 alu47 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(683565275ul)):0ul);\n  unsigned_long16 alu48 = (__builtin_convertvector(alu41, long16)?alu46:alu47);\n  unsigned_long16 alu49 = (__builtin_convertvector(alu40, long16)?alu45:alu48);\n  unsigned_long16 cast27 = __builtin_convertvector((alu38&31), unsigned_long16);\n  unsigned_long16 alu50 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(920167782ul)):683565275ul);\n  unsigned_long16 alu51 = (__builtin_convertvector(alu41, long16)?alu50:alu46);\n  unsigned_long16 alu52 = (__builtin_convertvector(alu40, long16)?alu51:alu45);\n  unsigned_long16 alu53 = (32ul-cast27);\n  unsigned_long16 alu54 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1326507024ul)):2475754826ul);\n  unsigned_long16 alu55 = (__builtin_convertvector(alu41, long16)?alu54:alu43);\n  unsigned_long16 alu56 = (__builtin_convertvector(alu40, long16)?alu55:alu51);\n  unsigned_long16 alu57 = (alu37*(((alu52<<cast27)|(alu56>>alu53))&4294967295ul));\n  unsigned_long16 alu58 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2140428522ul)):2131351028ul);\n  unsigned_long16 alu59 = (__builtin_convertvector(alu41, long16)?alu58:alu50);\n  unsigned_long16 alu60 = (__builtin_convertvector(alu40, long16)?alu59:alu55);\n  unsigned_long16 alu61 = (alu37*(((alu56<<cast27)|(alu60>>alu53))&4294967295ul));\n  unsigned_long16 alu62 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(4155437400ul)):2102212464ul);\n  unsigned_long16 alu63 = (__builtin_convertvector(alu41, long16)?alu62:alu54);\n  unsigned_long16 alu64 = (__builtin_convertvector(alu40, long16)?alu63:alu59);\n  unsigned_long16 alu65 = (alu37*(((alu60<<cast27)|(alu64>>alu53))&4294967295ul));\n  unsigned_long16 alu66 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(1841896334ul)):920167782ul);\n  unsigned_long16 alu67 = (__builtin_convertvector(alu41, long16)?alu66:alu58);\n  unsigned_long16 alu68 = (__builtin_convertvector(alu40, long16)?alu67:alu63);\n  unsigned_long16 alu69 = (alu37*(((alu64<<cast27)|(alu68>>alu53))&4294967295ul));\n  unsigned_long16 alu70 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(2425582776ul)):1326507024ul);\n  unsigned_long16 alu71 = (__builtin_convertvector(alu41, long16)?alu70:alu62);\n  unsigned_long16 alu72 = (__builtin_convertvector(alu40, long16)?alu71:alu67);\n  unsigned_long16 alu73 = (alu37*(((alu68<<cast27)|(alu72>>alu53))&4294967295ul));\n  unsigned_long16 alu74 = (__builtin_convertvector(alu42, long16)?((unsigned_long16)(26364858ul)):2140428522ul);\n  unsigned_long16 alu75 = (__builtin_convertvector(alu41, long16)?alu74:alu66);\n  unsigned_long16 alu76 = (__builtin_convertvector(alu40, long16)?alu75:alu71);\n  unsigned_long16 alu77 = ((alu65&4294967295ul)+(alu69>>32ul)+(((alu69&4294967295ul)+(alu73>>32ul)+(((alu73&4294967295ul)+((alu37*(((alu72<<cast27)|(alu76>>alu53))&4294967295ul))>>32ul)+0ul)>>32ul))>>32ul));\n  unsigned_long16 alu78 = ((alu61&4294967295ul)+(alu65>>32ul)+(alu77>>32ul));\n  unsigned_long16 alu79 = ((alu57&4294967295ul)+(alu61>>32ul)+(alu78>>32ul));\n  unsigned_long16 alu80 = ((((((alu37*(((alu49<<cast27)|(alu52>>alu53))&4294967295ul))&4294967295ul)+(alu57>>32ul)+(alu79>>32ul))&4294967295ul)<<32ul)|(alu79&4294967295ul));\n  unsigned_long16 alu81 = ((alu80>>61ul)&1ul);\n  int16 cast28 = __builtin_convertvector(((alu80>>62ul)+alu81), int16);\n  int16 alu82 = (alu34?cast21:cast28);\n  float16 cast29 = __builtin_convertvector(cast21, float16);\n  float16 alu83 = ((cast29*-0.00048351287841796875f)+((cast29*-1.5703125f)+alu33));\n  float16 alu84 = (cast29*-3.1385570764541626e-07f);\n  float16 alu85 = (alu83+alu84);\n  float16 alu86 = ((alu84-(alu85-alu83))+(cast29*-6.07710062827671e-11f));\n  float16 alu87 = (alu85+alu86);\n  long16 cast30 = __builtin_convertvector((alu80&4611686018427387903ul), long16);\n  long16 cast31 = __builtin_convertvector(alu81, long16);\n  long16 alu88 = (cast30-(cast31<<62l));\n  float16 cast32 = __builtin_convertvector((alu88>>42l), float16);\n  float16 alu89 = (cast32*4398046511104.0f);\n  float16 cast33 = __builtin_convertvector(((alu88>>21l)&2097151l), float16);\n  float16 alu90 = (cast33*2097152.0f);\n  float16 alu91 = (alu89+alu90);\n  float16 cast34 = __builtin_convertvector((alu88&2097151l), float16);\n  float16 alu92 = (alu91+cast34);\n  float16 cast35 = __builtin_convertvector(((((alu78&4294967295ul)<<32ul)|(alu77&4294967295ul))>>43ul), float16);\n  float16 alu93 = (cast35*1.1368683772161603e-13f);\n  float16 alu94 = (alu92+alu93);\n  float16 alu95 = (alu94*3.4061216748705226e-19f);\n  float16 alu96 = (alu94*4097.0f);\n  float16 alu97 = (alu96-(alu96-alu94));\n  float16 alu98 = (alu94-alu97);\n  float16 alu99 = (((alu97*3.406131239146355e-19f)-alu95)+(alu97*-9.564275832644382e-25f)+(alu98*3.406131239146355e-19f)+(alu98*-9.564275832644382e-25f)+(alu94*-9.478396428567739e-27f)+((0.0f+(alu90-(alu91-alu89))+(cast34-(alu92-alu91))+(alu93-(alu94-alu92)))*3.4061216748705226e-19f));\n  float16 alu100 = (alu95+alu99);\n  float16 alu101 = (alu34?alu87:alu100);\n  float16 alu102 = (alu101*alu101);\n  float16 alu103 = (0.5f*alu102);\n  float16 alu104 = (1.0f-alu103);\n  float16 alu105 = (alu34?(alu86-(alu87-alu85)):(alu99-(alu100-alu95)));\n  float16 alu106 = (alu102*alu101);\n  float16 alu107 = (((alu82&1)!=0)?(alu104+(((1.0f-alu104)-alu103)+((alu102*alu102*((((((-2.7557314297155244e-07f*alu102)+2.4801587642286904e-05f)*alu102)+-0.0013888889225199819f)*alu102)+0.0416666679084301f))-(alu101*alu105)))):(alu101-(((alu102*((0.5f*alu105)-(alu106*((((2.7557314297155244e-06f*alu102)+-0.00019841270113829523f)*alu102)+0.008333333767950535f))))-alu105)-(alu106*-0.1666666716337204f))));\n  float16 alu108 = (alu107*alu32);\n  float16 alu109 = (((alu82&2)!=0)?(-alu108):alu108);\n  float16 alu110 = ((alu31!=0.0f)?alu109:alu31);\n  float16 alu111 = (alu28?alu110:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu112 = (alu27?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu111);\n  float16 alu113 = (alu26?alu112:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu114 = (alu10+(alu25*0.6931471824645996f)+alu113);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu114, alu114, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu114, alu114, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu114, alu114, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu114, alu114, 12, 13, 14, 15));\n}\n"
1181 Ops.PROGRAM dtypes.void [1178, 1179, 1180] ProgramInfo(params=(%1, %7, %132, %259), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
1182 Ops.SINK dtypes.void [686, 1181]

