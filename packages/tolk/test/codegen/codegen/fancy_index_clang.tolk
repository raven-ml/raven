# tolk D151 D342 D527 golden=ec69dbbb39265ff16c06524a543a0b47
0 Ops.CONST dtypes.weakint [] 6
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.CONST dtypes.weakint [] 95040
8 Ops.PARAM dtypes.f32 [7] ParamArg(slot=3, dtype=dtypes.f32)
9 Ops.CONST dtypes.weakint [] -1
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.CONST dtypes.weakint [] 3
12 Ops.PARAM dtypes.i32 [11] ParamArg(slot=1, dtype=dtypes.i32)
13 Ops.CONST dtypes.weakint [] 2
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHRINK dtypes.i32 [12, 3, 14]
16 Ops.LOAD dtypes.i32 [15]
17 Ops.INDEX dtypes.i32 [16, 3]
18 Ops.CMPLT dtypes.bool [17, 3]
19 Ops.CAST dtypes.u32 [17] dtypes.u32
20 Ops.CONST dtypes.weakint [] 9
21 Ops.CAST dtypes.u32 [20] dtypes.u32
22 Ops.ADD dtypes.u32 [19, 21]
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.WHERE dtypes.i32 [18, 23, 17]
25 Ops.CMPLT dtypes.bool [10, 24]
26 Ops.CAST dtypes.i32 [20] dtypes.i32
27 Ops.CMPLT dtypes.bool [24, 26]
28 Ops.AND dtypes.bool [25, 27]
29 Ops.PARAM dtypes.i32 [13] ParamArg(slot=2, dtype=dtypes.i32)
30 Ops.SHRINK dtypes.i32 [29, 3, 14]
31 Ops.LOAD dtypes.i32 [30]
32 Ops.INDEX dtypes.i32 [31, 3]
33 Ops.CMPLT dtypes.bool [32, 3]
34 Ops.CAST dtypes.u32 [32] dtypes.u32
35 Ops.CONST dtypes.weakint [] 11
36 Ops.CAST dtypes.u32 [35] dtypes.u32
37 Ops.ADD dtypes.u32 [34, 36]
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.WHERE dtypes.i32 [33, 38, 32]
40 Ops.CMPLT dtypes.bool [10, 39]
41 Ops.CAST dtypes.i32 [35] dtypes.i32
42 Ops.CMPLT dtypes.bool [39, 41]
43 Ops.AND dtypes.bool [40, 42]
44 Ops.AND dtypes.bool [28, 43]
45 Ops.CAST dtypes.u32 [24] dtypes.u32
46 Ops.MUL dtypes.u32 [45, 36]
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CAST dtypes.u32 [47] dtypes.u32
49 Ops.CAST dtypes.u32 [39] dtypes.u32
50 Ops.ADD dtypes.u32 [48, 49]
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.WHERE dtypes.i32 [44, 51, 3]
53 Ops.CMPLT dtypes.bool [52, 3]
54 Ops.CAST dtypes.u32 [52] dtypes.u32
55 Ops.CONST dtypes.weakint [] 99
56 Ops.CAST dtypes.u32 [55] dtypes.u32
57 Ops.ADD dtypes.u32 [54, 56]
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.WHERE dtypes.i32 [53, 58, 52]
60 Ops.TRUNCDIV dtypes.i32 [59, 41]
61 Ops.TRUNCMOD dtypes.i32 [59, 41]
62 Ops.CMPNE dtypes.bool [61, 3]
63 Ops.CMPLT dtypes.bool [59, 3]
64 Ops.AND dtypes.bool [62, 63]
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.SUB dtypes.i32 [60, 65]
67 Ops.CAST dtypes.u32 [66] dtypes.u32
68 Ops.CONST dtypes.weakint [] 1320
69 Ops.CAST dtypes.u32 [68] dtypes.u32
70 Ops.MUL dtypes.u32 [67, 69]
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.CAST dtypes.u32 [71] dtypes.u32
73 Ops.WHERE dtypes.i32 [64, 41, 3]
74 Ops.ADD dtypes.i32 [61, 73]
75 Ops.CONST dtypes.weakint [] 12
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.MUL dtypes.i32 [74, 76]
78 Ops.CAST dtypes.u32 [77] dtypes.u32
79 Ops.ADD dtypes.u32 [72, 78]
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.CONST dtypes.weakint [] 12146
83 Ops.CAST dtypes.u32 [82] dtypes.u32
84 Ops.ADD dtypes.u32 [81, 83]
85 Ops.CAST dtypes.i32 [84] dtypes.i32
86 Ops.INDEX dtypes.f32 [8, 85]
87 Ops.CONST dtypes.weakfloat [] 0.0
88 Ops.CAST dtypes.f32 [87] dtypes.f32
89 Ops.AND dtypes.bool [25, 40]
90 Ops.AND dtypes.bool [89, 27]
91 Ops.AND dtypes.bool [90, 42]
92 Ops.CMPLT dtypes.bool [10, 59]
93 Ops.AND dtypes.bool [91, 92]
94 Ops.CAST dtypes.i32 [55] dtypes.i32
95 Ops.CMPLT dtypes.bool [59, 94]
96 Ops.AND dtypes.bool [93, 95]
97 Ops.LOAD dtypes.f32 [86, 88, 96]
98 Ops.CONST dtypes.weakint [] 1
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.INDEX dtypes.i32 [31, 99]
101 Ops.CMPLT dtypes.bool [100, 3]
102 Ops.CAST dtypes.u32 [100] dtypes.u32
103 Ops.ADD dtypes.u32 [102, 36]
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.WHERE dtypes.i32 [101, 104, 100]
106 Ops.CMPLT dtypes.bool [10, 105]
107 Ops.CMPLT dtypes.bool [105, 41]
108 Ops.AND dtypes.bool [106, 107]
109 Ops.AND dtypes.bool [28, 108]
110 Ops.CAST dtypes.u32 [105] dtypes.u32
111 Ops.ADD dtypes.u32 [48, 110]
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.WHERE dtypes.i32 [109, 112, 3]
114 Ops.CMPLT dtypes.bool [113, 3]
115 Ops.CAST dtypes.u32 [113] dtypes.u32
116 Ops.ADD dtypes.u32 [115, 56]
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.WHERE dtypes.i32 [114, 117, 113]
119 Ops.TRUNCDIV dtypes.i32 [118, 41]
120 Ops.TRUNCMOD dtypes.i32 [118, 41]
121 Ops.CMPNE dtypes.bool [120, 3]
122 Ops.CMPLT dtypes.bool [118, 3]
123 Ops.AND dtypes.bool [121, 122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.SUB dtypes.i32 [119, 124]
126 Ops.CAST dtypes.u32 [125] dtypes.u32
127 Ops.MUL dtypes.u32 [126, 69]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.CAST dtypes.u32 [128] dtypes.u32
130 Ops.WHERE dtypes.i32 [123, 41, 3]
131 Ops.ADD dtypes.i32 [120, 130]
132 Ops.MUL dtypes.i32 [131, 76]
133 Ops.CAST dtypes.u32 [132] dtypes.u32
134 Ops.ADD dtypes.u32 [129, 133]
135 Ops.CAST dtypes.i32 [134] dtypes.i32
136 Ops.CAST dtypes.u32 [135] dtypes.u32
137 Ops.ADD dtypes.u32 [136, 83]
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.INDEX dtypes.f32 [8, 138]
140 Ops.AND dtypes.bool [25, 106]
141 Ops.AND dtypes.bool [140, 27]
142 Ops.AND dtypes.bool [141, 107]
143 Ops.CMPLT dtypes.bool [10, 118]
144 Ops.AND dtypes.bool [142, 143]
145 Ops.CMPLT dtypes.bool [118, 94]
146 Ops.AND dtypes.bool [144, 145]
147 Ops.LOAD dtypes.f32 [139, 88, 146]
148 Ops.INDEX dtypes.i32 [16, 99]
149 Ops.CMPLT dtypes.bool [148, 3]
150 Ops.CAST dtypes.u32 [148] dtypes.u32
151 Ops.ADD dtypes.u32 [150, 21]
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.WHERE dtypes.i32 [149, 152, 148]
154 Ops.CMPLT dtypes.bool [10, 153]
155 Ops.CMPLT dtypes.bool [153, 26]
156 Ops.AND dtypes.bool [154, 155]
157 Ops.AND dtypes.bool [156, 43]
158 Ops.CAST dtypes.u32 [153] dtypes.u32
159 Ops.MUL dtypes.u32 [158, 36]
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.CAST dtypes.u32 [160] dtypes.u32
162 Ops.ADD dtypes.u32 [161, 49]
163 Ops.CAST dtypes.i32 [162] dtypes.i32
164 Ops.WHERE dtypes.i32 [157, 163, 3]
165 Ops.CMPLT dtypes.bool [164, 3]
166 Ops.CAST dtypes.u32 [164] dtypes.u32
167 Ops.ADD dtypes.u32 [166, 56]
168 Ops.CAST dtypes.i32 [167] dtypes.i32
169 Ops.WHERE dtypes.i32 [165, 168, 164]
170 Ops.TRUNCDIV dtypes.i32 [169, 41]
171 Ops.TRUNCMOD dtypes.i32 [169, 41]
172 Ops.CMPNE dtypes.bool [171, 3]
173 Ops.CMPLT dtypes.bool [169, 3]
174 Ops.AND dtypes.bool [172, 173]
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.SUB dtypes.i32 [170, 175]
177 Ops.CAST dtypes.u32 [176] dtypes.u32
178 Ops.MUL dtypes.u32 [177, 69]
179 Ops.CAST dtypes.i32 [178] dtypes.i32
180 Ops.CAST dtypes.u32 [179] dtypes.u32
181 Ops.WHERE dtypes.i32 [174, 41, 3]
182 Ops.ADD dtypes.i32 [171, 181]
183 Ops.MUL dtypes.i32 [182, 76]
184 Ops.CAST dtypes.u32 [183] dtypes.u32
185 Ops.ADD dtypes.u32 [180, 184]
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.CAST dtypes.u32 [186] dtypes.u32
188 Ops.ADD dtypes.u32 [187, 83]
189 Ops.CAST dtypes.i32 [188] dtypes.i32
190 Ops.INDEX dtypes.f32 [8, 189]
191 Ops.AND dtypes.bool [154, 40]
192 Ops.AND dtypes.bool [191, 155]
193 Ops.AND dtypes.bool [192, 42]
194 Ops.CMPLT dtypes.bool [10, 169]
195 Ops.AND dtypes.bool [193, 194]
196 Ops.CMPLT dtypes.bool [169, 94]
197 Ops.AND dtypes.bool [195, 196]
198 Ops.LOAD dtypes.f32 [190, 88, 197]
199 Ops.AND dtypes.bool [156, 108]
200 Ops.ADD dtypes.u32 [161, 110]
201 Ops.CAST dtypes.i32 [200] dtypes.i32
202 Ops.WHERE dtypes.i32 [199, 201, 3]
203 Ops.CMPLT dtypes.bool [202, 3]
204 Ops.CAST dtypes.u32 [202] dtypes.u32
205 Ops.ADD dtypes.u32 [204, 56]
206 Ops.CAST dtypes.i32 [205] dtypes.i32
207 Ops.WHERE dtypes.i32 [203, 206, 202]
208 Ops.TRUNCDIV dtypes.i32 [207, 41]
209 Ops.TRUNCMOD dtypes.i32 [207, 41]
210 Ops.CMPNE dtypes.bool [209, 3]
211 Ops.CMPLT dtypes.bool [207, 3]
212 Ops.AND dtypes.bool [210, 211]
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.SUB dtypes.i32 [208, 213]
215 Ops.CAST dtypes.u32 [214] dtypes.u32
216 Ops.MUL dtypes.u32 [215, 69]
217 Ops.CAST dtypes.i32 [216] dtypes.i32
218 Ops.CAST dtypes.u32 [217] dtypes.u32
219 Ops.WHERE dtypes.i32 [212, 41, 3]
220 Ops.ADD dtypes.i32 [209, 219]
221 Ops.MUL dtypes.i32 [220, 76]
222 Ops.CAST dtypes.u32 [221] dtypes.u32
223 Ops.ADD dtypes.u32 [218, 222]
224 Ops.CAST dtypes.i32 [223] dtypes.i32
225 Ops.CAST dtypes.u32 [224] dtypes.u32
226 Ops.ADD dtypes.u32 [225, 83]
227 Ops.CAST dtypes.i32 [226] dtypes.i32
228 Ops.INDEX dtypes.f32 [8, 227]
229 Ops.AND dtypes.bool [154, 106]
230 Ops.AND dtypes.bool [229, 155]
231 Ops.AND dtypes.bool [230, 107]
232 Ops.CMPLT dtypes.bool [10, 207]
233 Ops.AND dtypes.bool [231, 232]
234 Ops.CMPLT dtypes.bool [207, 94]
235 Ops.AND dtypes.bool [233, 234]
236 Ops.LOAD dtypes.f32 [228, 88, 235]
237 Ops.STACK dtypes.f32 [97, 147, 198, 236]
238 Ops.STORE dtypes.void [6, 237]
239 Ops.SHRINK dtypes.f32 [1, 5, 14]
240 Ops.INDEX dtypes.i32 [12, 14]
241 Ops.LOAD dtypes.i32 [240]
242 Ops.CMPLT dtypes.bool [241, 3]
243 Ops.CAST dtypes.u32 [241] dtypes.u32
244 Ops.ADD dtypes.u32 [243, 21]
245 Ops.CAST dtypes.i32 [244] dtypes.i32
246 Ops.WHERE dtypes.i32 [242, 245, 241]
247 Ops.CMPLT dtypes.bool [10, 246]
248 Ops.CMPLT dtypes.bool [246, 26]
249 Ops.AND dtypes.bool [247, 248]
250 Ops.AND dtypes.bool [249, 43]
251 Ops.CAST dtypes.u32 [246] dtypes.u32
252 Ops.MUL dtypes.u32 [251, 36]
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.CAST dtypes.u32 [253] dtypes.u32
255 Ops.ADD dtypes.u32 [254, 49]
256 Ops.CAST dtypes.i32 [255] dtypes.i32
257 Ops.WHERE dtypes.i32 [250, 256, 3]
258 Ops.CMPLT dtypes.bool [257, 3]
259 Ops.CAST dtypes.u32 [257] dtypes.u32
260 Ops.ADD dtypes.u32 [259, 56]
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.WHERE dtypes.i32 [258, 261, 257]
263 Ops.TRUNCDIV dtypes.i32 [262, 41]
264 Ops.TRUNCMOD dtypes.i32 [262, 41]
265 Ops.CMPNE dtypes.bool [264, 3]
266 Ops.CMPLT dtypes.bool [262, 3]
267 Ops.AND dtypes.bool [265, 266]
268 Ops.CAST dtypes.i32 [267] dtypes.i32
269 Ops.SUB dtypes.i32 [263, 268]
270 Ops.CAST dtypes.u32 [269] dtypes.u32
271 Ops.MUL dtypes.u32 [270, 69]
272 Ops.CAST dtypes.i32 [271] dtypes.i32
273 Ops.CAST dtypes.u32 [272] dtypes.u32
274 Ops.WHERE dtypes.i32 [267, 41, 3]
275 Ops.ADD dtypes.i32 [264, 274]
276 Ops.MUL dtypes.i32 [275, 76]
277 Ops.CAST dtypes.u32 [276] dtypes.u32
278 Ops.ADD dtypes.u32 [273, 277]
279 Ops.CAST dtypes.i32 [278] dtypes.i32
280 Ops.CAST dtypes.u32 [279] dtypes.u32
281 Ops.ADD dtypes.u32 [280, 83]
282 Ops.CAST dtypes.i32 [281] dtypes.i32
283 Ops.INDEX dtypes.f32 [8, 282]
284 Ops.AND dtypes.bool [247, 40]
285 Ops.AND dtypes.bool [284, 248]
286 Ops.AND dtypes.bool [285, 42]
287 Ops.CMPLT dtypes.bool [10, 262]
288 Ops.AND dtypes.bool [286, 287]
289 Ops.CMPLT dtypes.bool [262, 94]
290 Ops.AND dtypes.bool [288, 289]
291 Ops.LOAD dtypes.f32 [283, 88, 290]
292 Ops.AND dtypes.bool [249, 108]
293 Ops.ADD dtypes.u32 [254, 110]
294 Ops.CAST dtypes.i32 [293] dtypes.i32
295 Ops.WHERE dtypes.i32 [292, 294, 3]
296 Ops.CMPLT dtypes.bool [295, 3]
297 Ops.CAST dtypes.u32 [295] dtypes.u32
298 Ops.ADD dtypes.u32 [297, 56]
299 Ops.CAST dtypes.i32 [298] dtypes.i32
300 Ops.WHERE dtypes.i32 [296, 299, 295]
301 Ops.TRUNCDIV dtypes.i32 [300, 41]
302 Ops.TRUNCMOD dtypes.i32 [300, 41]
303 Ops.CMPNE dtypes.bool [302, 3]
304 Ops.CMPLT dtypes.bool [300, 3]
305 Ops.AND dtypes.bool [303, 304]
306 Ops.CAST dtypes.i32 [305] dtypes.i32
307 Ops.SUB dtypes.i32 [301, 306]
308 Ops.CAST dtypes.u32 [307] dtypes.u32
309 Ops.MUL dtypes.u32 [308, 69]
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.CAST dtypes.u32 [310] dtypes.u32
312 Ops.WHERE dtypes.i32 [305, 41, 3]
313 Ops.ADD dtypes.i32 [302, 312]
314 Ops.MUL dtypes.i32 [313, 76]
315 Ops.CAST dtypes.u32 [314] dtypes.u32
316 Ops.ADD dtypes.u32 [311, 315]
317 Ops.CAST dtypes.i32 [316] dtypes.i32
318 Ops.CAST dtypes.u32 [317] dtypes.u32
319 Ops.ADD dtypes.u32 [318, 83]
320 Ops.CAST dtypes.i32 [319] dtypes.i32
321 Ops.INDEX dtypes.f32 [8, 320]
322 Ops.AND dtypes.bool [247, 106]
323 Ops.AND dtypes.bool [322, 248]
324 Ops.AND dtypes.bool [323, 107]
325 Ops.CMPLT dtypes.bool [10, 300]
326 Ops.AND dtypes.bool [324, 325]
327 Ops.CMPLT dtypes.bool [300, 94]
328 Ops.AND dtypes.bool [326, 327]
329 Ops.LOAD dtypes.f32 [321, 88, 328]
330 Ops.STACK dtypes.f32 [291, 329]
331 Ops.STORE dtypes.void [239, 330]
332 Ops.SINK dtypes.void [238, 238, 238, 238, 331, 331] KernelInfo(name="E_2_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST))), optimized=True)
333 Ops.CONST dtypes.weakint [] 32
334 Ops.PARAM dtypes.u8 [333] ParamArg(slot=0, dtype=dtypes.u8, name="args")
335 Ops.BITCAST dtypes.u64 [334] dtypes.u64
336 Ops.INDEX dtypes.u64 [335, 3]
337 Ops.LOAD dtypes.u64 [336]
338 Ops.REFPARAM dtypes.f32 [0, 337] ParamArg(slot=0, dtype=dtypes.f32)
339 Ops.SHRINK dtypes.f32 [338, 3, 5]
340 Ops.CAST dtypes.i32 [11] dtypes.i32
341 Ops.INDEX dtypes.u64 [335, 340]
342 Ops.LOAD dtypes.u64 [341]
343 Ops.REFPARAM dtypes.f32 [7, 342] ParamArg(slot=3, dtype=dtypes.f32)
344 Ops.INDEX dtypes.u64 [335, 99]
345 Ops.LOAD dtypes.u64 [344]
346 Ops.REFPARAM dtypes.i32 [11, 345] ParamArg(slot=1, dtype=dtypes.i32)
347 Ops.SHRINK dtypes.i32 [346, 3, 14]
348 Ops.LOAD dtypes.i32 [347]
349 Ops.INDEX dtypes.i32 [348, 3]
350 Ops.CMPLT dtypes.bool [349, 3]
351 Ops.CAST dtypes.u32 [349] dtypes.u32
352 Ops.ADD dtypes.u32 [351, 21]
353 Ops.CAST dtypes.i32 [352] dtypes.i32
354 Ops.WHERE dtypes.i32 [350, 353, 349]
355 Ops.CMPLT dtypes.bool [10, 354]
356 Ops.CMPLT dtypes.bool [354, 26]
357 Ops.AND dtypes.bool [355, 356]
358 Ops.INDEX dtypes.u64 [335, 14]
359 Ops.LOAD dtypes.u64 [358]
360 Ops.REFPARAM dtypes.i32 [13, 359] ParamArg(slot=2, dtype=dtypes.i32)
361 Ops.SHRINK dtypes.i32 [360, 3, 14]
362 Ops.LOAD dtypes.i32 [361]
363 Ops.INDEX dtypes.i32 [362, 3]
364 Ops.CMPLT dtypes.bool [363, 3]
365 Ops.CAST dtypes.u32 [363] dtypes.u32
366 Ops.ADD dtypes.u32 [365, 36]
367 Ops.CAST dtypes.i32 [366] dtypes.i32
368 Ops.WHERE dtypes.i32 [364, 367, 363]
369 Ops.CMPLT dtypes.bool [10, 368]
370 Ops.CMPLT dtypes.bool [368, 41]
371 Ops.AND dtypes.bool [369, 370]
372 Ops.AND dtypes.bool [357, 371]
373 Ops.CAST dtypes.u32 [354] dtypes.u32
374 Ops.MUL dtypes.u32 [373, 36]
375 Ops.CAST dtypes.i32 [374] dtypes.i32
376 Ops.CAST dtypes.u32 [375] dtypes.u32
377 Ops.CAST dtypes.u32 [368] dtypes.u32
378 Ops.ADD dtypes.u32 [376, 377]
379 Ops.CAST dtypes.i32 [378] dtypes.i32
380 Ops.WHERE dtypes.i32 [372, 379, 3]
381 Ops.CMPLT dtypes.bool [380, 3]
382 Ops.CAST dtypes.u32 [380] dtypes.u32
383 Ops.ADD dtypes.u32 [382, 56]
384 Ops.CAST dtypes.i32 [383] dtypes.i32
385 Ops.WHERE dtypes.i32 [381, 384, 380]
386 Ops.TRUNCDIV dtypes.i32 [385, 41]
387 Ops.TRUNCMOD dtypes.i32 [385, 41]
388 Ops.CMPNE dtypes.bool [387, 3]
389 Ops.CMPLT dtypes.bool [385, 3]
390 Ops.AND dtypes.bool [388, 389]
391 Ops.CAST dtypes.i32 [390] dtypes.i32
392 Ops.SUB dtypes.i32 [386, 391]
393 Ops.CAST dtypes.u32 [392] dtypes.u32
394 Ops.MUL dtypes.u32 [393, 69]
395 Ops.CAST dtypes.i32 [394] dtypes.i32
396 Ops.CAST dtypes.u32 [395] dtypes.u32
397 Ops.WHERE dtypes.i32 [390, 41, 3]
398 Ops.ADD dtypes.i32 [387, 397]
399 Ops.MUL dtypes.i32 [398, 76]
400 Ops.CAST dtypes.u32 [399] dtypes.u32
401 Ops.ADD dtypes.u32 [396, 400]
402 Ops.CAST dtypes.i32 [401] dtypes.i32
403 Ops.CAST dtypes.u32 [402] dtypes.u32
404 Ops.ADD dtypes.u32 [403, 83]
405 Ops.CAST dtypes.i32 [404] dtypes.i32
406 Ops.INDEX dtypes.f32 [343, 405]
407 Ops.AND dtypes.bool [355, 369]
408 Ops.AND dtypes.bool [407, 356]
409 Ops.AND dtypes.bool [408, 370]
410 Ops.CMPLT dtypes.bool [10, 385]
411 Ops.AND dtypes.bool [409, 410]
412 Ops.CMPLT dtypes.bool [385, 94]
413 Ops.AND dtypes.bool [411, 412]
414 Ops.LOAD dtypes.f32 [406, 88, 413]
415 Ops.INDEX dtypes.i32 [362, 99]
416 Ops.CMPLT dtypes.bool [415, 3]
417 Ops.CAST dtypes.u32 [415] dtypes.u32
418 Ops.ADD dtypes.u32 [417, 36]
419 Ops.CAST dtypes.i32 [418] dtypes.i32
420 Ops.WHERE dtypes.i32 [416, 419, 415]
421 Ops.CMPLT dtypes.bool [10, 420]
422 Ops.CMPLT dtypes.bool [420, 41]
423 Ops.AND dtypes.bool [421, 422]
424 Ops.AND dtypes.bool [357, 423]
425 Ops.CAST dtypes.u32 [420] dtypes.u32
426 Ops.ADD dtypes.u32 [376, 425]
427 Ops.CAST dtypes.i32 [426] dtypes.i32
428 Ops.WHERE dtypes.i32 [424, 427, 3]
429 Ops.CMPLT dtypes.bool [428, 3]
430 Ops.CAST dtypes.u32 [428] dtypes.u32
431 Ops.ADD dtypes.u32 [430, 56]
432 Ops.CAST dtypes.i32 [431] dtypes.i32
433 Ops.WHERE dtypes.i32 [429, 432, 428]
434 Ops.TRUNCDIV dtypes.i32 [433, 41]
435 Ops.TRUNCMOD dtypes.i32 [433, 41]
436 Ops.CMPNE dtypes.bool [435, 3]
437 Ops.CMPLT dtypes.bool [433, 3]
438 Ops.AND dtypes.bool [436, 437]
439 Ops.CAST dtypes.i32 [438] dtypes.i32
440 Ops.SUB dtypes.i32 [434, 439]
441 Ops.CAST dtypes.u32 [440] dtypes.u32
442 Ops.MUL dtypes.u32 [441, 69]
443 Ops.CAST dtypes.i32 [442] dtypes.i32
444 Ops.CAST dtypes.u32 [443] dtypes.u32
445 Ops.WHERE dtypes.i32 [438, 41, 3]
446 Ops.ADD dtypes.i32 [435, 445]
447 Ops.MUL dtypes.i32 [446, 76]
448 Ops.CAST dtypes.u32 [447] dtypes.u32
449 Ops.ADD dtypes.u32 [444, 448]
450 Ops.CAST dtypes.i32 [449] dtypes.i32
451 Ops.CAST dtypes.u32 [450] dtypes.u32
452 Ops.ADD dtypes.u32 [451, 83]
453 Ops.CAST dtypes.i32 [452] dtypes.i32
454 Ops.INDEX dtypes.f32 [343, 453]
455 Ops.AND dtypes.bool [355, 421]
456 Ops.AND dtypes.bool [455, 356]
457 Ops.AND dtypes.bool [456, 422]
458 Ops.CMPLT dtypes.bool [10, 433]
459 Ops.AND dtypes.bool [457, 458]
460 Ops.CMPLT dtypes.bool [433, 94]
461 Ops.AND dtypes.bool [459, 460]
462 Ops.LOAD dtypes.f32 [454, 88, 461]
463 Ops.INDEX dtypes.i32 [348, 99]
464 Ops.CMPLT dtypes.bool [463, 3]
465 Ops.CAST dtypes.u32 [463] dtypes.u32
466 Ops.ADD dtypes.u32 [465, 21]
467 Ops.CAST dtypes.i32 [466] dtypes.i32
468 Ops.WHERE dtypes.i32 [464, 467, 463]
469 Ops.CMPLT dtypes.bool [10, 468]
470 Ops.CMPLT dtypes.bool [468, 26]
471 Ops.AND dtypes.bool [469, 470]
472 Ops.AND dtypes.bool [471, 371]
473 Ops.CAST dtypes.u32 [468] dtypes.u32
474 Ops.MUL dtypes.u32 [473, 36]
475 Ops.CAST dtypes.i32 [474] dtypes.i32
476 Ops.CAST dtypes.u32 [475] dtypes.u32
477 Ops.ADD dtypes.u32 [476, 377]
478 Ops.CAST dtypes.i32 [477] dtypes.i32
479 Ops.WHERE dtypes.i32 [472, 478, 3]
480 Ops.CMPLT dtypes.bool [479, 3]
481 Ops.CAST dtypes.u32 [479] dtypes.u32
482 Ops.ADD dtypes.u32 [481, 56]
483 Ops.CAST dtypes.i32 [482] dtypes.i32
484 Ops.WHERE dtypes.i32 [480, 483, 479]
485 Ops.TRUNCDIV dtypes.i32 [484, 41]
486 Ops.TRUNCMOD dtypes.i32 [484, 41]
487 Ops.CMPNE dtypes.bool [486, 3]
488 Ops.CMPLT dtypes.bool [484, 3]
489 Ops.AND dtypes.bool [487, 488]
490 Ops.CAST dtypes.i32 [489] dtypes.i32
491 Ops.SUB dtypes.i32 [485, 490]
492 Ops.CAST dtypes.u32 [491] dtypes.u32
493 Ops.MUL dtypes.u32 [492, 69]
494 Ops.CAST dtypes.i32 [493] dtypes.i32
495 Ops.CAST dtypes.u32 [494] dtypes.u32
496 Ops.WHERE dtypes.i32 [489, 41, 3]
497 Ops.ADD dtypes.i32 [486, 496]
498 Ops.MUL dtypes.i32 [497, 76]
499 Ops.CAST dtypes.u32 [498] dtypes.u32
500 Ops.ADD dtypes.u32 [495, 499]
501 Ops.CAST dtypes.i32 [500] dtypes.i32
502 Ops.CAST dtypes.u32 [501] dtypes.u32
503 Ops.ADD dtypes.u32 [502, 83]
504 Ops.CAST dtypes.i32 [503] dtypes.i32
505 Ops.INDEX dtypes.f32 [343, 504]
506 Ops.AND dtypes.bool [469, 369]
507 Ops.AND dtypes.bool [506, 470]
508 Ops.AND dtypes.bool [507, 370]
509 Ops.CMPLT dtypes.bool [10, 484]
510 Ops.AND dtypes.bool [508, 509]
511 Ops.CMPLT dtypes.bool [484, 94]
512 Ops.AND dtypes.bool [510, 511]
513 Ops.LOAD dtypes.f32 [505, 88, 512]
514 Ops.AND dtypes.bool [471, 423]
515 Ops.ADD dtypes.u32 [476, 425]
516 Ops.CAST dtypes.i32 [515] dtypes.i32
517 Ops.WHERE dtypes.i32 [514, 516, 3]
518 Ops.CMPLT dtypes.bool [517, 3]
519 Ops.CAST dtypes.u32 [517] dtypes.u32
520 Ops.ADD dtypes.u32 [519, 56]
521 Ops.CAST dtypes.i32 [520] dtypes.i32
522 Ops.WHERE dtypes.i32 [518, 521, 517]
523 Ops.TRUNCDIV dtypes.i32 [522, 41]
524 Ops.TRUNCMOD dtypes.i32 [522, 41]
525 Ops.CMPNE dtypes.bool [524, 3]
526 Ops.CMPLT dtypes.bool [522, 3]
527 Ops.AND dtypes.bool [525, 526]
528 Ops.CAST dtypes.i32 [527] dtypes.i32
529 Ops.SUB dtypes.i32 [523, 528]
530 Ops.CAST dtypes.u32 [529] dtypes.u32
531 Ops.MUL dtypes.u32 [530, 69]
532 Ops.CAST dtypes.i32 [531] dtypes.i32
533 Ops.CAST dtypes.u32 [532] dtypes.u32
534 Ops.WHERE dtypes.i32 [527, 41, 3]
535 Ops.ADD dtypes.i32 [524, 534]
536 Ops.MUL dtypes.i32 [535, 76]
537 Ops.CAST dtypes.u32 [536] dtypes.u32
538 Ops.ADD dtypes.u32 [533, 537]
539 Ops.CAST dtypes.i32 [538] dtypes.i32
540 Ops.CAST dtypes.u32 [539] dtypes.u32
541 Ops.ADD dtypes.u32 [540, 83]
542 Ops.CAST dtypes.i32 [541] dtypes.i32
543 Ops.INDEX dtypes.f32 [343, 542]
544 Ops.AND dtypes.bool [469, 421]
545 Ops.AND dtypes.bool [544, 470]
546 Ops.AND dtypes.bool [545, 422]
547 Ops.CMPLT dtypes.bool [10, 522]
548 Ops.AND dtypes.bool [546, 547]
549 Ops.CMPLT dtypes.bool [522, 94]
550 Ops.AND dtypes.bool [548, 549]
551 Ops.LOAD dtypes.f32 [543, 88, 550]
552 Ops.STACK dtypes.f32 [414, 462, 513, 551]
553 Ops.STORE dtypes.void [339, 552]
554 Ops.SHRINK dtypes.f32 [338, 5, 14]
555 Ops.INDEX dtypes.i32 [346, 14]
556 Ops.LOAD dtypes.i32 [555]
557 Ops.CMPLT dtypes.bool [556, 3]
558 Ops.CAST dtypes.u32 [556] dtypes.u32
559 Ops.ADD dtypes.u32 [558, 21]
560 Ops.CAST dtypes.i32 [559] dtypes.i32
561 Ops.WHERE dtypes.i32 [557, 560, 556]
562 Ops.CMPLT dtypes.bool [10, 561]
563 Ops.CMPLT dtypes.bool [561, 26]
564 Ops.AND dtypes.bool [562, 563]
565 Ops.AND dtypes.bool [564, 371]
566 Ops.CAST dtypes.u32 [561] dtypes.u32
567 Ops.MUL dtypes.u32 [566, 36]
568 Ops.CAST dtypes.i32 [567] dtypes.i32
569 Ops.CAST dtypes.u32 [568] dtypes.u32
570 Ops.ADD dtypes.u32 [569, 377]
571 Ops.CAST dtypes.i32 [570] dtypes.i32
572 Ops.WHERE dtypes.i32 [565, 571, 3]
573 Ops.CMPLT dtypes.bool [572, 3]
574 Ops.CAST dtypes.u32 [572] dtypes.u32
575 Ops.ADD dtypes.u32 [574, 56]
576 Ops.CAST dtypes.i32 [575] dtypes.i32
577 Ops.WHERE dtypes.i32 [573, 576, 572]
578 Ops.TRUNCDIV dtypes.i32 [577, 41]
579 Ops.TRUNCMOD dtypes.i32 [577, 41]
580 Ops.CMPNE dtypes.bool [579, 3]
581 Ops.CMPLT dtypes.bool [577, 3]
582 Ops.AND dtypes.bool [580, 581]
583 Ops.CAST dtypes.i32 [582] dtypes.i32
584 Ops.SUB dtypes.i32 [578, 583]
585 Ops.CAST dtypes.u32 [584] dtypes.u32
586 Ops.MUL dtypes.u32 [585, 69]
587 Ops.CAST dtypes.i32 [586] dtypes.i32
588 Ops.CAST dtypes.u32 [587] dtypes.u32
589 Ops.WHERE dtypes.i32 [582, 41, 3]
590 Ops.ADD dtypes.i32 [579, 589]
591 Ops.MUL dtypes.i32 [590, 76]
592 Ops.CAST dtypes.u32 [591] dtypes.u32
593 Ops.ADD dtypes.u32 [588, 592]
594 Ops.CAST dtypes.i32 [593] dtypes.i32
595 Ops.CAST dtypes.u32 [594] dtypes.u32
596 Ops.ADD dtypes.u32 [595, 83]
597 Ops.CAST dtypes.i32 [596] dtypes.i32
598 Ops.INDEX dtypes.f32 [343, 597]
599 Ops.AND dtypes.bool [562, 369]
600 Ops.AND dtypes.bool [599, 563]
601 Ops.AND dtypes.bool [600, 370]
602 Ops.CMPLT dtypes.bool [10, 577]
603 Ops.AND dtypes.bool [601, 602]
604 Ops.CMPLT dtypes.bool [577, 94]
605 Ops.AND dtypes.bool [603, 604]
606 Ops.LOAD dtypes.f32 [598, 88, 605]
607 Ops.AND dtypes.bool [564, 423]
608 Ops.ADD dtypes.u32 [569, 425]
609 Ops.CAST dtypes.i32 [608] dtypes.i32
610 Ops.WHERE dtypes.i32 [607, 609, 3]
611 Ops.CMPLT dtypes.bool [610, 3]
612 Ops.CAST dtypes.u32 [610] dtypes.u32
613 Ops.ADD dtypes.u32 [612, 56]
614 Ops.CAST dtypes.i32 [613] dtypes.i32
615 Ops.WHERE dtypes.i32 [611, 614, 610]
616 Ops.TRUNCDIV dtypes.i32 [615, 41]
617 Ops.TRUNCMOD dtypes.i32 [615, 41]
618 Ops.CMPNE dtypes.bool [617, 3]
619 Ops.CMPLT dtypes.bool [615, 3]
620 Ops.AND dtypes.bool [618, 619]
621 Ops.CAST dtypes.i32 [620] dtypes.i32
622 Ops.SUB dtypes.i32 [616, 621]
623 Ops.CAST dtypes.u32 [622] dtypes.u32
624 Ops.MUL dtypes.u32 [623, 69]
625 Ops.CAST dtypes.i32 [624] dtypes.i32
626 Ops.CAST dtypes.u32 [625] dtypes.u32
627 Ops.WHERE dtypes.i32 [620, 41, 3]
628 Ops.ADD dtypes.i32 [617, 627]
629 Ops.MUL dtypes.i32 [628, 76]
630 Ops.CAST dtypes.u32 [629] dtypes.u32
631 Ops.ADD dtypes.u32 [626, 630]
632 Ops.CAST dtypes.i32 [631] dtypes.i32
633 Ops.CAST dtypes.u32 [632] dtypes.u32
634 Ops.ADD dtypes.u32 [633, 83]
635 Ops.CAST dtypes.i32 [634] dtypes.i32
636 Ops.INDEX dtypes.f32 [343, 635]
637 Ops.AND dtypes.bool [562, 421]
638 Ops.AND dtypes.bool [637, 563]
639 Ops.AND dtypes.bool [638, 422]
640 Ops.CMPLT dtypes.bool [10, 615]
641 Ops.AND dtypes.bool [639, 640]
642 Ops.CMPLT dtypes.bool [615, 94]
643 Ops.AND dtypes.bool [641, 642]
644 Ops.LOAD dtypes.f32 [636, 88, 643]
645 Ops.STACK dtypes.f32 [606, 644]
646 Ops.STORE dtypes.void [554, 645]
647 Ops.SINK dtypes.void [553, 553, 553, 553, 646, 646] KernelInfo(name="E_2_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=42, lds=68, mem=68), optimized=True)
648 Ops.LINEAR dtypes.void [333, 334, 335, 2, 3, 336, 337, 11, 340, 341, 342, 98, 99, 344, 345, 346, 13, 14, 347, 348, 358, 359, 360, 361, 362, 7, 343, 9, 10, 349, 350, 351, 20, 21, 352, 353, 354, 355, 26, 356, 357, 363, 364, 365, 35, 36, 366, 367, 368, 369, 41, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 55, 56, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 68, 69, 394, 395, 396, 397, 398, 75, 76, 399, 400, 401, 402, 403, 82, 83, 404, 405, 406, 87, 88, 407, 408, 409, 410, 411, 94, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 0, 338, 4, 5, 339, 552, 554, 645, 553, 646, 647]
649 Ops.SOURCE dtypes.void [] "typedef int int2 __attribute__((aligned(4),ext_vector_type(2)));\ntypedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float2 __attribute__((aligned(4),ext_vector_type(2)));\n__attribute__((min_vector_width(512))) void E_2_3(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_32))+3));\n  unsigned long val2 = (*(((unsigned long*)(args_32))+1));\n  int2 val3 = (*((int2*)((((int*)(val2))+0))));\n  unsigned long val4 = (*(((unsigned long*)(args_32))+2));\n  int2 val5 = (*((int2*)((((int*)(val4))+0))));\n  int alu0 = ((val3[0]<0)?((int)((((unsigned int)(val3[0]))+9u))):val3[0]);\n  _Bool alu1 = (-1<alu0);\n  _Bool alu2 = (alu0<9);\n  _Bool alu3 = (alu1&alu2);\n  int alu4 = ((val5[0]<0)?((int)((((unsigned int)(val5[0]))+11u))):val5[0]);\n  _Bool alu5 = (-1<alu4);\n  _Bool alu6 = (alu4<11);\n  _Bool alu7 = (alu5&alu6);\n  unsigned int cast0 = ((unsigned int)(((int)((((unsigned int)(alu0))*11u)))));\n  unsigned int cast1 = ((unsigned int)(alu4));\n  int alu8 = ((alu3&alu7)?((int)((cast0+cast1))):0);\n  int alu9 = ((alu8<0)?((int)((((unsigned int)(alu8))+99u))):alu8);\n  int alu10 = (alu9%11);\n  _Bool alu11 = ((alu10!=0)&(alu9<0));\n  int alu12 = (alu11?11:0);\n  float val6 = ((alu1&alu5&alu2&alu6&(-1<alu9)&(alu9<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu9/11)-((int)(alu11)))))*1320u)))))+((unsigned int)(((alu10+alu12)*12))))))))+12146u)))):0.0f);\n  int alu13 = ((val5[1]<0)?((int)((((unsigned int)(val5[1]))+11u))):val5[1]);\n  _Bool alu14 = (-1<alu13);\n  _Bool alu15 = (alu13<11);\n  _Bool alu16 = (alu14&alu15);\n  unsigned int cast2 = ((unsigned int)(alu13));\n  int alu17 = ((alu3&alu16)?((int)((cast0+cast2))):0);\n  int alu18 = ((alu17<0)?((int)((((unsigned int)(alu17))+99u))):alu17);\n  int alu19 = (alu18%11);\n  _Bool alu20 = ((alu19!=0)&(alu18<0));\n  int alu21 = (alu20?11:0);\n  float val7 = ((alu1&alu14&alu2&alu15&(-1<alu18)&(alu18<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu18/11)-((int)(alu20)))))*1320u)))))+((unsigned int)(((alu19+alu21)*12))))))))+12146u)))):0.0f);\n  int alu22 = ((val3[1]<0)?((int)((((unsigned int)(val3[1]))+9u))):val3[1]);\n  _Bool alu23 = (-1<alu22);\n  _Bool alu24 = (alu22<9);\n  _Bool alu25 = (alu23&alu24);\n  unsigned int cast3 = ((unsigned int)(((int)((((unsigned int)(alu22))*11u)))));\n  int alu26 = ((alu25&alu7)?((int)((cast3+cast1))):0);\n  int alu27 = ((alu26<0)?((int)((((unsigned int)(alu26))+99u))):alu26);\n  int alu28 = (alu27%11);\n  _Bool alu29 = ((alu28!=0)&(alu27<0));\n  int alu30 = (alu29?11:0);\n  float val8 = ((alu23&alu5&alu24&alu6&(-1<alu27)&(alu27<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu27/11)-((int)(alu29)))))*1320u)))))+((unsigned int)(((alu28+alu30)*12))))))))+12146u)))):0.0f);\n  int alu31 = ((alu25&alu16)?((int)((cast3+cast2))):0);\n  int alu32 = ((alu31<0)?((int)((((unsigned int)(alu31))+99u))):alu31);\n  int alu33 = (alu32%11);\n  _Bool alu34 = ((alu33!=0)&(alu32<0));\n  int alu35 = (alu34?11:0);\n  float val9 = ((alu23&alu14&alu24&alu15&(-1<alu32)&(alu32<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu32/11)-((int)(alu34)))))*1320u)))))+((unsigned int)(((alu33+alu35)*12))))))))+12146u)))):0.0f);\n  int val10 = (*(((int*)(val2))+2));\n  int alu36 = ((val10<0)?((int)((((unsigned int)(val10))+9u))):val10);\n  _Bool alu37 = (-1<alu36);\n  _Bool alu38 = (alu36<9);\n  _Bool alu39 = (alu37&alu38);\n  unsigned int cast4 = ((unsigned int)(((int)((((unsigned int)(alu36))*11u)))));\n  int alu40 = ((alu39&alu7)?((int)((cast4+cast1))):0);\n  int alu41 = ((alu40<0)?((int)((((unsigned int)(alu40))+99u))):alu40);\n  int alu42 = (alu41%11);\n  _Bool alu43 = ((alu42!=0)&(alu41<0));\n  int alu44 = (alu43?11:0);\n  float val11 = ((alu37&alu5&alu38&alu6&(-1<alu41)&(alu41<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu41/11)-((int)(alu43)))))*1320u)))))+((unsigned int)(((alu42+alu44)*12))))))))+12146u)))):0.0f);\n  int alu45 = ((alu39&alu16)?((int)((cast4+cast2))):0);\n  int alu46 = ((alu45<0)?((int)((((unsigned int)(alu45))+99u))):alu45);\n  int alu47 = (alu46%11);\n  _Bool alu48 = ((alu47!=0)&(alu46<0));\n  int alu49 = (alu48?11:0);\n  float val12 = ((alu37&alu14&alu38&alu15&(-1<alu46)&(alu46<99))?*(((float*)(val1))+((int)((((unsigned int)(((int)((((unsigned int)(((int)((((unsigned int)(((alu46/11)-((int)(alu48)))))*1320u)))))+((unsigned int)(((alu47+alu49)*12))))))))+12146u)))):0.0f);\n  *((float4*)((((float*)(val0))+0))) = (float4){val6,val7,val8,val9};\n  *((float2*)((((float*)(val0))+4))) = (float2){val11,val12};\n}\n"
650 Ops.PROGRAM dtypes.void [647, 648, 649] ProgramInfo(params=(%1, %12, %29, %8), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
651 Ops.SINK dtypes.void [332, 650]

