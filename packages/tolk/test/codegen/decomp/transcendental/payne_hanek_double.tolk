# tolk D31 D126 D413 golden=b9fec216c21fe6dadfeec016a5033ef8
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.f64 [0] ParamArg(slot=0, dtype=dtypes.f64)
2 Ops.BITCAST dtypes.u64 [1] dtypes.u64
3 Ops.CONST dtypes.weakint [] 4503599627370495
4 Ops.AND dtypes.u64 [2, 3]
5 Ops.CONST dtypes.weakint [] 4602678819172646912
6 Ops.OR dtypes.u64 [4, 5]
7 Ops.BITCAST dtypes.f64 [6] dtypes.f64
8 Ops.CONST dtypes.weakfloat [] 9007199254740992.0
9 Ops.MUL dtypes.f64 [7, 8]
10 Ops.CAST dtypes.u64 [9] dtypes.u64
11 Ops.CONST dtypes.weakint [] 4294967295
12 Ops.AND dtypes.u64 [10, 11]
13 Ops.CONST dtypes.weakint [] 4503599627370496
14 Ops.DIV dtypes.u64 [2, 13]
15 Ops.CONST dtypes.weakint [] 2047
16 Ops.AND dtypes.u64 [14, 15]
17 Ops.CONST dtypes.weakint [] 1023
18 Ops.CONST dtypes.weakint [] -1
19 Ops.MUL dtypes.weakint [17, 18]
20 Ops.ADD dtypes.u64 [16, 19]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.ADD dtypes.u64 [20, 21]
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.CONST dtypes.weakint [] 75
25 Ops.ADD dtypes.i32 [23, 24]
26 Ops.CONST dtypes.weakint [] 0
27 Ops.MAX dtypes.i32 [25, 26]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.DIV dtypes.i32 [27, 28]
30 Ops.AND dtypes.i32 [29, 21]
31 Ops.CMPEQ dtypes.bool [30, 26]
32 Ops.CONST dtypes.bool [] False
33 Ops.CMPEQ dtypes.bool [31, 32]
34 Ops.CONST dtypes.weakint [] 2
35 Ops.AND dtypes.i32 [29, 34]
36 Ops.CMPEQ dtypes.bool [35, 26]
37 Ops.CMPEQ dtypes.bool [36, 32]
38 Ops.CONST dtypes.weakint [] 4
39 Ops.AND dtypes.i32 [29, 38]
40 Ops.CMPEQ dtypes.bool [39, 26]
41 Ops.CMPEQ dtypes.bool [40, 32]
42 Ops.CONST dtypes.weakint [] 8
43 Ops.AND dtypes.i32 [29, 42]
44 Ops.CMPEQ dtypes.bool [43, 26]
45 Ops.CMPEQ dtypes.bool [44, 32]
46 Ops.CONST dtypes.weakint [] 16
47 Ops.AND dtypes.i32 [29, 46]
48 Ops.CMPEQ dtypes.bool [47, 26]
49 Ops.CMPEQ dtypes.bool [48, 32]
50 Ops.AND dtypes.i32 [29, 28]
51 Ops.CMPEQ dtypes.bool [50, 26]
52 Ops.CMPEQ dtypes.bool [51, 32]
53 Ops.CAST dtypes.u64 [26] dtypes.u64
54 Ops.CONST dtypes.weakint [] 3388129901
55 Ops.CAST dtypes.u64 [54] dtypes.u64
56 Ops.WHERE dtypes.u64 [52, 53, 55]
57 Ops.CONST dtypes.weakint [] 2188665991
58 Ops.CAST dtypes.u64 [57] dtypes.u64
59 Ops.WHERE dtypes.u64 [52, 53, 58]
60 Ops.WHERE dtypes.u64 [49, 56, 59]
61 Ops.CONST dtypes.weakint [] 1624559229
62 Ops.CAST dtypes.u64 [61] dtypes.u64
63 Ops.WHERE dtypes.u64 [52, 53, 62]
64 Ops.CONST dtypes.weakint [] 1206081346
65 Ops.CAST dtypes.u64 [64] dtypes.u64
66 Ops.CONST dtypes.weakint [] 2102212464
67 Ops.CAST dtypes.u64 [66] dtypes.u64
68 Ops.WHERE dtypes.u64 [52, 65, 67]
69 Ops.WHERE dtypes.u64 [49, 63, 68]
70 Ops.WHERE dtypes.u64 [45, 60, 69]
71 Ops.CONST dtypes.weakint [] 4152452611
72 Ops.CAST dtypes.u64 [71] dtypes.u64
73 Ops.WHERE dtypes.u64 [52, 53, 72]
74 Ops.CONST dtypes.weakint [] 649923975
75 Ops.CAST dtypes.u64 [74] dtypes.u64
76 Ops.CONST dtypes.weakint [] 4155437400
77 Ops.CAST dtypes.u64 [76] dtypes.u64
78 Ops.WHERE dtypes.u64 [52, 75, 77]
79 Ops.WHERE dtypes.u64 [49, 73, 78]
80 Ops.CONST dtypes.weakint [] 1269748001
81 Ops.CAST dtypes.u64 [80] dtypes.u64
82 Ops.WHERE dtypes.u64 [52, 53, 81]
83 Ops.CONST dtypes.weakint [] 4210654302
84 Ops.CAST dtypes.u64 [83] dtypes.u64
85 Ops.WHERE dtypes.u64 [52, 84, 53]
86 Ops.WHERE dtypes.u64 [49, 82, 85]
87 Ops.WHERE dtypes.u64 [45, 79, 86]
88 Ops.WHERE dtypes.u64 [41, 70, 87]
89 Ops.CONST dtypes.weakint [] 3598883655
90 Ops.CAST dtypes.u64 [89] dtypes.u64
91 Ops.WHERE dtypes.u64 [52, 53, 90]
92 Ops.CONST dtypes.weakint [] 2425582776
93 Ops.CAST dtypes.u64 [92] dtypes.u64
94 Ops.WHERE dtypes.u64 [52, 53, 93]
95 Ops.WHERE dtypes.u64 [49, 91, 94]
96 Ops.CONST dtypes.weakint [] 2904022928
97 Ops.CAST dtypes.u64 [96] dtypes.u64
98 Ops.WHERE dtypes.u64 [52, 53, 97]
99 Ops.CONST dtypes.weakint [] 3801392314
100 Ops.CAST dtypes.u64 [99] dtypes.u64
101 Ops.CONST dtypes.weakint [] 2475754826
102 Ops.CAST dtypes.u64 [101] dtypes.u64
103 Ops.WHERE dtypes.u64 [52, 100, 102]
104 Ops.WHERE dtypes.u64 [49, 98, 103]
105 Ops.WHERE dtypes.u64 [45, 95, 104]
106 Ops.CONST dtypes.weakint [] 4018031118
107 Ops.CAST dtypes.u64 [106] dtypes.u64
108 Ops.WHERE dtypes.u64 [52, 53, 107]
109 Ops.CONST dtypes.weakint [] 3206470378
110 Ops.CAST dtypes.u64 [109] dtypes.u64
111 Ops.CONST dtypes.weakint [] 1326507024
112 Ops.CAST dtypes.u64 [111] dtypes.u64
113 Ops.WHERE dtypes.u64 [52, 110, 112]
114 Ops.WHERE dtypes.u64 [49, 108, 113]
115 Ops.CONST dtypes.weakint [] 743074255
116 Ops.CAST dtypes.u64 [115] dtypes.u64
117 Ops.WHERE dtypes.u64 [52, 53, 116]
118 Ops.CONST dtypes.weakint [] 2811755147
119 Ops.CAST dtypes.u64 [118] dtypes.u64
120 Ops.WHERE dtypes.u64 [52, 119, 53]
121 Ops.WHERE dtypes.u64 [49, 117, 120]
122 Ops.WHERE dtypes.u64 [45, 114, 121]
123 Ops.WHERE dtypes.u64 [41, 105, 122]
124 Ops.WHERE dtypes.u64 [37, 88, 123]
125 Ops.CONST dtypes.weakint [] 3679297459
126 Ops.CAST dtypes.u64 [125] dtypes.u64
127 Ops.WHERE dtypes.u64 [52, 53, 126]
128 Ops.CONST dtypes.weakint [] 26364858
129 Ops.CAST dtypes.u64 [128] dtypes.u64
130 Ops.WHERE dtypes.u64 [52, 53, 129]
131 Ops.WHERE dtypes.u64 [49, 127, 130]
132 Ops.CONST dtypes.weakint [] 1315206542
133 Ops.CAST dtypes.u64 [132] dtypes.u64
134 Ops.WHERE dtypes.u64 [52, 53, 133]
135 Ops.CONST dtypes.weakint [] 2600392684
136 Ops.CAST dtypes.u64 [135] dtypes.u64
137 Ops.CONST dtypes.weakint [] 2131351028
138 Ops.CAST dtypes.u64 [137] dtypes.u64
139 Ops.WHERE dtypes.u64 [52, 136, 138]
140 Ops.WHERE dtypes.u64 [49, 134, 139]
141 Ops.WHERE dtypes.u64 [45, 131, 140]
142 Ops.CONST dtypes.weakint [] 3355321855
143 Ops.CAST dtypes.u64 [142] dtypes.u64
144 Ops.WHERE dtypes.u64 [52, 53, 143]
145 Ops.CONST dtypes.weakint [] 4231261960
146 Ops.CAST dtypes.u64 [145] dtypes.u64
147 Ops.CONST dtypes.weakint [] 2140428522
148 Ops.CAST dtypes.u64 [147] dtypes.u64
149 Ops.WHERE dtypes.u64 [52, 146, 148]
150 Ops.WHERE dtypes.u64 [49, 144, 149]
151 Ops.CONST dtypes.weakint [] 3122695549
152 Ops.CAST dtypes.u64 [151] dtypes.u64
153 Ops.WHERE dtypes.u64 [52, 53, 152]
154 Ops.CONST dtypes.weakint [] 1565126321
155 Ops.CAST dtypes.u64 [154] dtypes.u64
156 Ops.WHERE dtypes.u64 [52, 155, 53]
157 Ops.WHERE dtypes.u64 [49, 153, 156]
158 Ops.WHERE dtypes.u64 [45, 150, 157]
159 Ops.WHERE dtypes.u64 [41, 141, 158]
160 Ops.CONST dtypes.weakint [] 4224435298
161 Ops.CAST dtypes.u64 [160] dtypes.u64
162 Ops.WHERE dtypes.u64 [52, 53, 161]
163 Ops.CONST dtypes.weakint [] 1786307672
164 Ops.CAST dtypes.u64 [163] dtypes.u64
165 Ops.CONST dtypes.weakint [] 1841896334
166 Ops.CAST dtypes.u64 [165] dtypes.u64
167 Ops.WHERE dtypes.u64 [52, 164, 166]
168 Ops.WHERE dtypes.u64 [49, 162, 167]
169 Ops.CONST dtypes.weakint [] 979835913
170 Ops.CAST dtypes.u64 [169] dtypes.u64
171 Ops.WHERE dtypes.u64 [52, 53, 170]
172 Ops.CONST dtypes.weakint [] 3477196413
173 Ops.CAST dtypes.u64 [172] dtypes.u64
174 Ops.CONST dtypes.weakint [] 683565275
175 Ops.CAST dtypes.u64 [174] dtypes.u64
176 Ops.WHERE dtypes.u64 [52, 173, 175]
177 Ops.WHERE dtypes.u64 [49, 171, 176]
178 Ops.WHERE dtypes.u64 [45, 168, 177]
179 Ops.CONST dtypes.weakint [] 656480226
180 Ops.CAST dtypes.u64 [179] dtypes.u64
181 Ops.WHERE dtypes.u64 [52, 53, 180]
182 Ops.CONST dtypes.weakint [] 360762385
183 Ops.CAST dtypes.u64 [182] dtypes.u64
184 Ops.CONST dtypes.weakint [] 920167782
185 Ops.CAST dtypes.u64 [184] dtypes.u64
186 Ops.WHERE dtypes.u64 [52, 183, 185]
187 Ops.WHERE dtypes.u64 [49, 181, 186]
188 Ops.CONST dtypes.weakint [] 1065843399
189 Ops.CAST dtypes.u64 [188] dtypes.u64
190 Ops.WHERE dtypes.u64 [52, 53, 189]
191 Ops.CONST dtypes.weakint [] 3553726425
192 Ops.CAST dtypes.u64 [191] dtypes.u64
193 Ops.WHERE dtypes.u64 [52, 192, 53]
194 Ops.WHERE dtypes.u64 [49, 190, 193]
195 Ops.WHERE dtypes.u64 [45, 187, 194]
196 Ops.WHERE dtypes.u64 [41, 178, 195]
197 Ops.WHERE dtypes.u64 [37, 159, 196]
198 Ops.WHERE dtypes.u64 [33, 124, 197]
199 Ops.CONST dtypes.weakint [] 31
200 Ops.AND dtypes.i32 [27, 199]
201 Ops.CAST dtypes.u64 [200] dtypes.u64
202 Ops.SHL dtypes.u64 [198, 201]
203 Ops.WHERE dtypes.u64 [52, 53, 192]
204 Ops.WHERE dtypes.u64 [49, 203, 190]
205 Ops.WHERE dtypes.u64 [45, 204, 187]
206 Ops.WHERE dtypes.u64 [41, 205, 178]
207 Ops.WHERE dtypes.u64 [37, 206, 159]
208 Ops.WHERE dtypes.u64 [33, 207, 124]
209 Ops.CONST dtypes.weakint [] 18446744073709551615
210 Ops.MUL dtypes.u64 [201, 209]
211 Ops.ADD dtypes.u64 [28, 210]
212 Ops.SHR dtypes.u64 [208, 211]
213 Ops.OR dtypes.u64 [202, 212]
214 Ops.AND dtypes.u64 [213, 11]
215 Ops.MUL dtypes.u64 [12, 214]
216 Ops.AND dtypes.u64 [215, 11]
217 Ops.SHL dtypes.u64 [208, 201]
218 Ops.WHERE dtypes.u64 [52, 53, 119]
219 Ops.WHERE dtypes.u64 [49, 218, 117]
220 Ops.WHERE dtypes.u64 [45, 219, 114]
221 Ops.WHERE dtypes.u64 [41, 220, 105]
222 Ops.WHERE dtypes.u64 [37, 221, 88]
223 Ops.WHERE dtypes.u64 [33, 222, 207]
224 Ops.SHR dtypes.u64 [223, 211]
225 Ops.OR dtypes.u64 [217, 224]
226 Ops.AND dtypes.u64 [225, 11]
227 Ops.MUL dtypes.u64 [12, 226]
228 Ops.CONST dtypes.weakint [] 4294967296
229 Ops.DIV dtypes.u64 [227, 228]
230 Ops.ADD dtypes.u64 [216, 229]
231 Ops.DIV dtypes.u64 [10, 228]
232 Ops.MUL dtypes.u64 [231, 226]
233 Ops.AND dtypes.u64 [232, 11]
234 Ops.ADD dtypes.u64 [230, 233]
235 Ops.SHL dtypes.u64 [223, 201]
236 Ops.WHERE dtypes.u64 [52, 53, 155]
237 Ops.WHERE dtypes.u64 [49, 236, 153]
238 Ops.WHERE dtypes.u64 [45, 237, 150]
239 Ops.WHERE dtypes.u64 [41, 238, 141]
240 Ops.WHERE dtypes.u64 [37, 239, 206]
241 Ops.WHERE dtypes.u64 [33, 240, 222]
242 Ops.SHR dtypes.u64 [241, 211]
243 Ops.OR dtypes.u64 [235, 242]
244 Ops.AND dtypes.u64 [243, 11]
245 Ops.MUL dtypes.u64 [231, 244]
246 Ops.DIV dtypes.u64 [245, 228]
247 Ops.ADD dtypes.u64 [234, 246]
248 Ops.AND dtypes.u64 [227, 11]
249 Ops.MUL dtypes.u64 [12, 244]
250 Ops.DIV dtypes.u64 [249, 228]
251 Ops.ADD dtypes.u64 [248, 250]
252 Ops.AND dtypes.u64 [245, 11]
253 Ops.ADD dtypes.u64 [251, 252]
254 Ops.SHL dtypes.u64 [241, 201]
255 Ops.WHERE dtypes.u64 [52, 53, 84]
256 Ops.WHERE dtypes.u64 [49, 255, 82]
257 Ops.WHERE dtypes.u64 [45, 256, 79]
258 Ops.WHERE dtypes.u64 [41, 257, 70]
259 Ops.WHERE dtypes.u64 [37, 258, 221]
260 Ops.WHERE dtypes.u64 [33, 259, 240]
261 Ops.SHR dtypes.u64 [260, 211]
262 Ops.OR dtypes.u64 [254, 261]
263 Ops.AND dtypes.u64 [262, 11]
264 Ops.MUL dtypes.u64 [231, 263]
265 Ops.DIV dtypes.u64 [264, 228]
266 Ops.ADD dtypes.u64 [253, 265]
267 Ops.AND dtypes.u64 [249, 11]
268 Ops.MUL dtypes.u64 [12, 263]
269 Ops.DIV dtypes.u64 [268, 228]
270 Ops.ADD dtypes.u64 [267, 269]
271 Ops.AND dtypes.u64 [264, 11]
272 Ops.ADD dtypes.u64 [270, 271]
273 Ops.SHL dtypes.u64 [260, 201]
274 Ops.WHERE dtypes.u64 [52, 53, 173]
275 Ops.WHERE dtypes.u64 [49, 274, 171]
276 Ops.WHERE dtypes.u64 [45, 275, 168]
277 Ops.WHERE dtypes.u64 [41, 276, 205]
278 Ops.WHERE dtypes.u64 [37, 277, 239]
279 Ops.WHERE dtypes.u64 [33, 278, 259]
280 Ops.SHR dtypes.u64 [279, 211]
281 Ops.OR dtypes.u64 [273, 280]
282 Ops.AND dtypes.u64 [281, 11]
283 Ops.MUL dtypes.u64 [231, 282]
284 Ops.DIV dtypes.u64 [283, 228]
285 Ops.ADD dtypes.u64 [272, 284]
286 Ops.AND dtypes.u64 [268, 11]
287 Ops.MUL dtypes.u64 [12, 282]
288 Ops.DIV dtypes.u64 [287, 228]
289 Ops.ADD dtypes.u64 [286, 288]
290 Ops.AND dtypes.u64 [283, 11]
291 Ops.ADD dtypes.u64 [289, 290]
292 Ops.SHL dtypes.u64 [279, 201]
293 Ops.WHERE dtypes.u64 [52, 53, 100]
294 Ops.WHERE dtypes.u64 [49, 293, 98]
295 Ops.WHERE dtypes.u64 [45, 294, 95]
296 Ops.WHERE dtypes.u64 [41, 295, 220]
297 Ops.WHERE dtypes.u64 [37, 296, 258]
298 Ops.WHERE dtypes.u64 [33, 297, 278]
299 Ops.SHR dtypes.u64 [298, 211]
300 Ops.OR dtypes.u64 [292, 299]
301 Ops.AND dtypes.u64 [300, 11]
302 Ops.MUL dtypes.u64 [231, 301]
303 Ops.DIV dtypes.u64 [302, 228]
304 Ops.ADD dtypes.u64 [291, 303]
305 Ops.AND dtypes.u64 [287, 11]
306 Ops.MUL dtypes.u64 [12, 301]
307 Ops.DIV dtypes.u64 [306, 228]
308 Ops.ADD dtypes.u64 [305, 307]
309 Ops.AND dtypes.u64 [302, 11]
310 Ops.ADD dtypes.u64 [308, 309]
311 Ops.SHL dtypes.u64 [298, 201]
312 Ops.WHERE dtypes.u64 [52, 53, 136]
313 Ops.WHERE dtypes.u64 [49, 312, 134]
314 Ops.WHERE dtypes.u64 [45, 313, 131]
315 Ops.WHERE dtypes.u64 [41, 314, 238]
316 Ops.WHERE dtypes.u64 [37, 315, 277]
317 Ops.WHERE dtypes.u64 [33, 316, 297]
318 Ops.SHR dtypes.u64 [317, 211]
319 Ops.OR dtypes.u64 [311, 318]
320 Ops.AND dtypes.u64 [319, 11]
321 Ops.MUL dtypes.u64 [231, 320]
322 Ops.DIV dtypes.u64 [321, 228]
323 Ops.ADD dtypes.u64 [310, 322]
324 Ops.AND dtypes.u64 [306, 11]
325 Ops.MUL dtypes.u64 [12, 320]
326 Ops.DIV dtypes.u64 [325, 228]
327 Ops.ADD dtypes.u64 [324, 326]
328 Ops.AND dtypes.u64 [321, 11]
329 Ops.ADD dtypes.u64 [327, 328]
330 Ops.SHL dtypes.u64 [317, 201]
331 Ops.WHERE dtypes.u64 [52, 53, 65]
332 Ops.WHERE dtypes.u64 [49, 331, 63]
333 Ops.WHERE dtypes.u64 [45, 332, 60]
334 Ops.WHERE dtypes.u64 [41, 333, 257]
335 Ops.WHERE dtypes.u64 [37, 334, 296]
336 Ops.WHERE dtypes.u64 [33, 335, 316]
337 Ops.SHR dtypes.u64 [336, 211]
338 Ops.OR dtypes.u64 [330, 337]
339 Ops.AND dtypes.u64 [338, 11]
340 Ops.MUL dtypes.u64 [231, 339]
341 Ops.DIV dtypes.u64 [340, 228]
342 Ops.ADD dtypes.u64 [329, 341]
343 Ops.AND dtypes.u64 [325, 11]
344 Ops.MUL dtypes.u64 [12, 339]
345 Ops.DIV dtypes.u64 [344, 228]
346 Ops.ADD dtypes.u64 [343, 345]
347 Ops.AND dtypes.u64 [340, 11]
348 Ops.ADD dtypes.u64 [346, 347]
349 Ops.DIV dtypes.u64 [348, 228]
350 Ops.ADD dtypes.u64 [342, 349]
351 Ops.DIV dtypes.u64 [350, 228]
352 Ops.ADD dtypes.u64 [323, 351]
353 Ops.DIV dtypes.u64 [352, 228]
354 Ops.ADD dtypes.u64 [304, 353]
355 Ops.DIV dtypes.u64 [354, 228]
356 Ops.ADD dtypes.u64 [285, 355]
357 Ops.DIV dtypes.u64 [356, 228]
358 Ops.ADD dtypes.u64 [266, 357]
359 Ops.DIV dtypes.u64 [358, 228]
360 Ops.ADD dtypes.u64 [247, 359]
361 Ops.AND dtypes.u64 [360, 11]
362 Ops.MUL dtypes.u64 [361, 228]
363 Ops.AND dtypes.u64 [358, 11]
364 Ops.OR dtypes.u64 [362, 363]
365 Ops.CONST dtypes.weakint [] 4611686018427387903
366 Ops.AND dtypes.u64 [364, 365]
367 Ops.CAST dtypes.i64 [366] dtypes.i64
368 Ops.CONST dtypes.weakint [] 2305843009213693952
369 Ops.DIV dtypes.u64 [364, 368]
370 Ops.AND dtypes.u64 [369, 21]
371 Ops.CAST dtypes.i64 [370] dtypes.i64
372 Ops.CONST dtypes.weakint [] 4611686018427387904
373 Ops.MUL dtypes.i64 [371, 372]
374 Ops.MUL dtypes.i64 [373, 18]
375 Ops.ADD dtypes.i64 [367, 374]
376 Ops.DIV dtypes.i64 [375, 228]
377 Ops.CAST dtypes.f64 [376] dtypes.f64
378 Ops.CONST dtypes.weakfloat [] 4294967296.0
379 Ops.MUL dtypes.f64 [377, 378]
380 Ops.AND dtypes.i64 [375, 11]
381 Ops.CAST dtypes.f64 [380] dtypes.f64
382 Ops.CONST dtypes.weakfloat [] 1.0
383 Ops.MUL dtypes.f64 [381, 382]
384 Ops.ADD dtypes.f64 [379, 383]
385 Ops.AND dtypes.u64 [356, 11]
386 Ops.MUL dtypes.u64 [385, 228]
387 Ops.AND dtypes.u64 [354, 11]
388 Ops.OR dtypes.u64 [386, 387]
389 Ops.CONST dtypes.weakint [] 2048
390 Ops.DIV dtypes.u64 [388, 389]
391 Ops.CAST dtypes.f64 [390] dtypes.f64
392 Ops.CONST dtypes.weakfloat [] 1.1102230246251565e-16
393 Ops.MUL dtypes.f64 [391, 392]
394 Ops.ADD dtypes.f64 [384, 393]
395 Ops.CONST dtypes.weakfloat [] 3.4061215800865545e-19
396 Ops.MUL dtypes.f64 [394, 395]
397 Ops.CONST dtypes.weakfloat [] 134217729.0
398 Ops.MUL dtypes.f64 [394, 397]
399 Ops.CONST dtypes.weakfloat [] -1.0
400 Ops.MUL dtypes.f64 [394, 399]
401 Ops.ADD dtypes.f64 [398, 400]
402 Ops.MUL dtypes.f64 [401, 399]
403 Ops.ADD dtypes.f64 [398, 402]
404 Ops.CONST dtypes.weakfloat [] 3.406121610247037e-19
405 Ops.MUL dtypes.f64 [403, 404]
406 Ops.MUL dtypes.f64 [396, 399]
407 Ops.ADD dtypes.f64 [405, 406]
408 Ops.CONST dtypes.weakfloat [] -3.016048278183199e-27
409 Ops.MUL dtypes.f64 [403, 408]
410 Ops.ADD dtypes.f64 [407, 409]
411 Ops.MUL dtypes.f64 [403, 399]
412 Ops.ADD dtypes.f64 [394, 411]
413 Ops.MUL dtypes.f64 [412, 404]
414 Ops.ADD dtypes.f64 [410, 413]
415 Ops.MUL dtypes.f64 [412, 408]
416 Ops.ADD dtypes.f64 [414, 415]
417 Ops.CONST dtypes.weakfloat [] 1.3277647201629795e-35
418 Ops.MUL dtypes.f64 [394, 417]
419 Ops.ADD dtypes.f64 [416, 418]
420 Ops.CONST dtypes.weakfloat [] 0.0
421 Ops.CAST dtypes.f64 [420] dtypes.f64
422 Ops.MUL dtypes.f64 [379, 399]
423 Ops.ADD dtypes.f64 [384, 422]
424 Ops.MUL dtypes.f64 [423, 399]
425 Ops.ADD dtypes.f64 [383, 424]
426 Ops.ADD dtypes.f64 [421, 425]
427 Ops.MUL dtypes.f64 [384, 399]
428 Ops.ADD dtypes.f64 [394, 427]
429 Ops.MUL dtypes.f64 [428, 399]
430 Ops.ADD dtypes.f64 [393, 429]
431 Ops.ADD dtypes.f64 [426, 430]
432 Ops.MUL dtypes.f64 [431, 395]
433 Ops.ADD dtypes.f64 [419, 432]
434 Ops.ADD dtypes.f64 [396, 433]
435 Ops.DIV dtypes.u64 [364, 372]
436 Ops.ADD dtypes.u64 [435, 370]
437 Ops.CAST dtypes.i32 [436] dtypes.i32
438 Ops.SINK dtypes.void [434, 437]

