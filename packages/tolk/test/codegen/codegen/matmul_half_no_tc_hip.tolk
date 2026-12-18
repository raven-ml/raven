# tolk D89 D486 golden=4a3feb4d2f85eac72b7f75490beb30e0
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 11
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 8
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx1"
12 Ops.SHL dtypes.i32 [11, 10]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SPECIAL dtypes.i32 [15] "lidx0"
17 Ops.SHL dtypes.i32 [16, 4]
18 Ops.ADD dtypes.i32 [13, 17]
19 Ops.CONST dtypes.weakint [] 4
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.SHRINK dtypes.f16 [2, 18, 20]
22 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
23 Ops.AFTER dtypes.f32 [22, 5, 11, 16]
24 Ops.CONST dtypes.weakint [] 0
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.CONST dtypes.weakfloat [] 0.0
28 Ops.CAST dtypes.f32 [27] dtypes.f32
29 Ops.STORE dtypes.void [26, 28]
30 Ops.CONST dtypes.weakint [] 1
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.f32 [23, 31]
33 Ops.STORE dtypes.void [32, 28]
34 Ops.INDEX dtypes.f32 [23, 4]
35 Ops.STORE dtypes.void [34, 28]
36 Ops.CONST dtypes.weakint [] 3
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.INDEX dtypes.f32 [23, 37]
39 Ops.STORE dtypes.void [38, 28]
40 Ops.INDEX dtypes.f32 [23, 20]
41 Ops.STORE dtypes.void [40, 28]
42 Ops.CONST dtypes.weakint [] 5
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [23, 43]
45 Ops.STORE dtypes.void [44, 28]
46 Ops.CONST dtypes.weakint [] 6
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.INDEX dtypes.f32 [23, 47]
49 Ops.STORE dtypes.void [48, 28]
50 Ops.CONST dtypes.weakint [] 7
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.INDEX dtypes.f32 [23, 51]
53 Ops.STORE dtypes.void [52, 28]
54 Ops.INDEX dtypes.f32 [23, 10]
55 Ops.STORE dtypes.void [54, 28]
56 Ops.CONST dtypes.weakint [] 9
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.INDEX dtypes.f32 [23, 57]
59 Ops.STORE dtypes.void [58, 28]
60 Ops.CONST dtypes.weakint [] 10
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.INDEX dtypes.f32 [23, 61]
63 Ops.STORE dtypes.void [62, 28]
64 Ops.INDEX dtypes.f32 [23, 7]
65 Ops.STORE dtypes.void [64, 28]
66 Ops.CONST dtypes.weakint [] 12
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.INDEX dtypes.f32 [23, 67]
69 Ops.STORE dtypes.void [68, 28]
70 Ops.CONST dtypes.weakint [] 13
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.INDEX dtypes.f32 [23, 71]
73 Ops.STORE dtypes.void [72, 28]
74 Ops.CONST dtypes.weakint [] 14
75 Ops.CAST dtypes.i32 [74] dtypes.i32
76 Ops.INDEX dtypes.f32 [23, 75]
77 Ops.STORE dtypes.void [76, 28]
78 Ops.CONST dtypes.weakint [] 15
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.INDEX dtypes.f32 [23, 79]
81 Ops.STORE dtypes.void [80, 28]
82 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 0)
83 Ops.AFTER dtypes.f32 [22, 29, 33, 35, 39, 41, 45, 49, 53, 55, 59, 63, 65, 69, 73, 77, 81, 82]
84 Ops.INDEX dtypes.f32 [83, 25]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
87 Ops.SHL dtypes.i32 [82, 4]
88 Ops.ADD dtypes.i32 [13, 87]
89 Ops.SHRINK dtypes.f16 [86, 88, 20]
90 Ops.LOAD dtypes.f16 [89]
91 Ops.INDEX dtypes.f16 [90, 25]
92 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
93 Ops.SHL dtypes.i32 [82, 10]
94 Ops.ADD dtypes.i32 [17, 93]
95 Ops.SHRINK dtypes.f16 [92, 94, 20]
96 Ops.LOAD dtypes.f16 [95]
97 Ops.INDEX dtypes.f16 [96, 25]
98 Ops.MUL dtypes.f16 [91, 97]
99 Ops.CAST dtypes.f32 [98] dtypes.f32
100 Ops.INDEX dtypes.f16 [90, 31]
101 Ops.CONST dtypes.weakint [] 64
102 Ops.CAST dtypes.i32 [101] dtypes.i32
103 Ops.ADD dtypes.i32 [94, 102]
104 Ops.SHRINK dtypes.f16 [92, 103, 20]
105 Ops.LOAD dtypes.f16 [104]
106 Ops.INDEX dtypes.f16 [105, 25]
107 Ops.MUL dtypes.f16 [100, 106]
108 Ops.CAST dtypes.f32 [107] dtypes.f32
109 Ops.ADD dtypes.f32 [99, 108]
110 Ops.INDEX dtypes.f16 [90, 4]
111 Ops.CONST dtypes.weakint [] 128
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.ADD dtypes.i32 [94, 112]
114 Ops.SHRINK dtypes.f16 [92, 113, 20]
115 Ops.LOAD dtypes.f16 [114]
116 Ops.INDEX dtypes.f16 [115, 25]
117 Ops.MUL dtypes.f16 [110, 116]
118 Ops.CAST dtypes.f32 [117] dtypes.f32
119 Ops.ADD dtypes.f32 [109, 118]
120 Ops.INDEX dtypes.f16 [90, 37]
121 Ops.CONST dtypes.weakint [] 192
122 Ops.CAST dtypes.i32 [121] dtypes.i32
123 Ops.ADD dtypes.i32 [94, 122]
124 Ops.SHRINK dtypes.f16 [92, 123, 20]
125 Ops.LOAD dtypes.f16 [124]
126 Ops.INDEX dtypes.f16 [125, 25]
127 Ops.MUL dtypes.f16 [120, 126]
128 Ops.CAST dtypes.f32 [127] dtypes.f32
129 Ops.ADD dtypes.f32 [119, 128]
130 Ops.ADD dtypes.f32 [85, 129]
131 Ops.STORE dtypes.void [84, 130]
132 Ops.INDEX dtypes.f32 [83, 31]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.INDEX dtypes.f16 [96, 31]
135 Ops.MUL dtypes.f16 [91, 134]
136 Ops.CAST dtypes.f32 [135] dtypes.f32
137 Ops.INDEX dtypes.f16 [105, 31]
138 Ops.MUL dtypes.f16 [100, 137]
139 Ops.CAST dtypes.f32 [138] dtypes.f32
140 Ops.ADD dtypes.f32 [136, 139]
141 Ops.INDEX dtypes.f16 [115, 31]
142 Ops.MUL dtypes.f16 [110, 141]
143 Ops.CAST dtypes.f32 [142] dtypes.f32
144 Ops.ADD dtypes.f32 [140, 143]
145 Ops.INDEX dtypes.f16 [125, 31]
146 Ops.MUL dtypes.f16 [120, 145]
147 Ops.CAST dtypes.f32 [146] dtypes.f32
148 Ops.ADD dtypes.f32 [144, 147]
149 Ops.ADD dtypes.f32 [133, 148]
150 Ops.STORE dtypes.void [132, 149]
151 Ops.INDEX dtypes.f32 [83, 4]
152 Ops.LOAD dtypes.f32 [151]
153 Ops.INDEX dtypes.f16 [96, 4]
154 Ops.MUL dtypes.f16 [91, 153]
155 Ops.CAST dtypes.f32 [154] dtypes.f32
156 Ops.INDEX dtypes.f16 [105, 4]
157 Ops.MUL dtypes.f16 [100, 156]
158 Ops.CAST dtypes.f32 [157] dtypes.f32
159 Ops.ADD dtypes.f32 [155, 158]
160 Ops.INDEX dtypes.f16 [115, 4]
161 Ops.MUL dtypes.f16 [110, 160]
162 Ops.CAST dtypes.f32 [161] dtypes.f32
163 Ops.ADD dtypes.f32 [159, 162]
164 Ops.INDEX dtypes.f16 [125, 4]
165 Ops.MUL dtypes.f16 [120, 164]
166 Ops.CAST dtypes.f32 [165] dtypes.f32
167 Ops.ADD dtypes.f32 [163, 166]
168 Ops.ADD dtypes.f32 [152, 167]
169 Ops.STORE dtypes.void [151, 168]
170 Ops.INDEX dtypes.f32 [83, 37]
171 Ops.LOAD dtypes.f32 [170]
172 Ops.INDEX dtypes.f16 [96, 37]
173 Ops.MUL dtypes.f16 [91, 172]
174 Ops.CAST dtypes.f32 [173] dtypes.f32
175 Ops.INDEX dtypes.f16 [105, 37]
176 Ops.MUL dtypes.f16 [100, 175]
177 Ops.CAST dtypes.f32 [176] dtypes.f32
178 Ops.ADD dtypes.f32 [174, 177]
179 Ops.INDEX dtypes.f16 [115, 37]
180 Ops.MUL dtypes.f16 [110, 179]
181 Ops.CAST dtypes.f32 [180] dtypes.f32
182 Ops.ADD dtypes.f32 [178, 181]
183 Ops.INDEX dtypes.f16 [125, 37]
184 Ops.MUL dtypes.f16 [120, 183]
185 Ops.CAST dtypes.f32 [184] dtypes.f32
186 Ops.ADD dtypes.f32 [182, 185]
187 Ops.ADD dtypes.f32 [171, 186]
188 Ops.STORE dtypes.void [170, 187]
189 Ops.INDEX dtypes.f32 [83, 20]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.ADD dtypes.i32 [88, 102]
192 Ops.SHRINK dtypes.f16 [86, 191, 20]
193 Ops.LOAD dtypes.f16 [192]
194 Ops.INDEX dtypes.f16 [193, 25]
195 Ops.MUL dtypes.f16 [194, 97]
196 Ops.CAST dtypes.f32 [195] dtypes.f32
197 Ops.INDEX dtypes.f16 [193, 31]
198 Ops.MUL dtypes.f16 [197, 106]
199 Ops.CAST dtypes.f32 [198] dtypes.f32
200 Ops.ADD dtypes.f32 [196, 199]
201 Ops.INDEX dtypes.f16 [193, 4]
202 Ops.MUL dtypes.f16 [201, 116]
203 Ops.CAST dtypes.f32 [202] dtypes.f32
204 Ops.ADD dtypes.f32 [200, 203]
205 Ops.INDEX dtypes.f16 [193, 37]
206 Ops.MUL dtypes.f16 [205, 126]
207 Ops.CAST dtypes.f32 [206] dtypes.f32
208 Ops.ADD dtypes.f32 [204, 207]
209 Ops.ADD dtypes.f32 [190, 208]
210 Ops.STORE dtypes.void [189, 209]
211 Ops.INDEX dtypes.f32 [83, 43]
212 Ops.LOAD dtypes.f32 [211]
213 Ops.MUL dtypes.f16 [194, 134]
214 Ops.CAST dtypes.f32 [213] dtypes.f32
215 Ops.MUL dtypes.f16 [197, 137]
216 Ops.CAST dtypes.f32 [215] dtypes.f32
217 Ops.ADD dtypes.f32 [214, 216]
218 Ops.MUL dtypes.f16 [201, 141]
219 Ops.CAST dtypes.f32 [218] dtypes.f32
220 Ops.ADD dtypes.f32 [217, 219]
221 Ops.MUL dtypes.f16 [205, 145]
222 Ops.CAST dtypes.f32 [221] dtypes.f32
223 Ops.ADD dtypes.f32 [220, 222]
224 Ops.ADD dtypes.f32 [212, 223]
225 Ops.STORE dtypes.void [211, 224]
226 Ops.INDEX dtypes.f32 [83, 47]
227 Ops.LOAD dtypes.f32 [226]
228 Ops.MUL dtypes.f16 [194, 153]
229 Ops.CAST dtypes.f32 [228] dtypes.f32
230 Ops.MUL dtypes.f16 [197, 156]
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.ADD dtypes.f32 [229, 231]
233 Ops.MUL dtypes.f16 [201, 160]
234 Ops.CAST dtypes.f32 [233] dtypes.f32
235 Ops.ADD dtypes.f32 [232, 234]
236 Ops.MUL dtypes.f16 [205, 164]
237 Ops.CAST dtypes.f32 [236] dtypes.f32
238 Ops.ADD dtypes.f32 [235, 237]
239 Ops.ADD dtypes.f32 [227, 238]
240 Ops.STORE dtypes.void [226, 239]
241 Ops.INDEX dtypes.f32 [83, 51]
242 Ops.LOAD dtypes.f32 [241]
243 Ops.MUL dtypes.f16 [194, 172]
244 Ops.CAST dtypes.f32 [243] dtypes.f32
245 Ops.MUL dtypes.f16 [197, 175]
246 Ops.CAST dtypes.f32 [245] dtypes.f32
247 Ops.ADD dtypes.f32 [244, 246]
248 Ops.MUL dtypes.f16 [201, 179]
249 Ops.CAST dtypes.f32 [248] dtypes.f32
250 Ops.ADD dtypes.f32 [247, 249]
251 Ops.MUL dtypes.f16 [205, 183]
252 Ops.CAST dtypes.f32 [251] dtypes.f32
253 Ops.ADD dtypes.f32 [250, 252]
254 Ops.ADD dtypes.f32 [242, 253]
255 Ops.STORE dtypes.void [241, 254]
256 Ops.INDEX dtypes.f32 [83, 10]
257 Ops.LOAD dtypes.f32 [256]
258 Ops.ADD dtypes.i32 [88, 112]
259 Ops.SHRINK dtypes.f16 [86, 258, 20]
260 Ops.LOAD dtypes.f16 [259]
261 Ops.INDEX dtypes.f16 [260, 25]
262 Ops.MUL dtypes.f16 [261, 97]
263 Ops.CAST dtypes.f32 [262] dtypes.f32
264 Ops.INDEX dtypes.f16 [260, 31]
265 Ops.MUL dtypes.f16 [264, 106]
266 Ops.CAST dtypes.f32 [265] dtypes.f32
267 Ops.ADD dtypes.f32 [263, 266]
268 Ops.INDEX dtypes.f16 [260, 4]
269 Ops.MUL dtypes.f16 [268, 116]
270 Ops.CAST dtypes.f32 [269] dtypes.f32
271 Ops.ADD dtypes.f32 [267, 270]
272 Ops.INDEX dtypes.f16 [260, 37]
273 Ops.MUL dtypes.f16 [272, 126]
274 Ops.CAST dtypes.f32 [273] dtypes.f32
275 Ops.ADD dtypes.f32 [271, 274]
276 Ops.ADD dtypes.f32 [257, 275]
277 Ops.STORE dtypes.void [256, 276]
278 Ops.INDEX dtypes.f32 [83, 57]
279 Ops.LOAD dtypes.f32 [278]
280 Ops.MUL dtypes.f16 [261, 134]
281 Ops.CAST dtypes.f32 [280] dtypes.f32
282 Ops.MUL dtypes.f16 [264, 137]
283 Ops.CAST dtypes.f32 [282] dtypes.f32
284 Ops.ADD dtypes.f32 [281, 283]
285 Ops.MUL dtypes.f16 [268, 141]
286 Ops.CAST dtypes.f32 [285] dtypes.f32
287 Ops.ADD dtypes.f32 [284, 286]
288 Ops.MUL dtypes.f16 [272, 145]
289 Ops.CAST dtypes.f32 [288] dtypes.f32
290 Ops.ADD dtypes.f32 [287, 289]
291 Ops.ADD dtypes.f32 [279, 290]
292 Ops.STORE dtypes.void [278, 291]
293 Ops.INDEX dtypes.f32 [83, 61]
294 Ops.LOAD dtypes.f32 [293]
295 Ops.MUL dtypes.f16 [261, 153]
296 Ops.CAST dtypes.f32 [295] dtypes.f32
297 Ops.MUL dtypes.f16 [264, 156]
298 Ops.CAST dtypes.f32 [297] dtypes.f32
299 Ops.ADD dtypes.f32 [296, 298]
300 Ops.MUL dtypes.f16 [268, 160]
301 Ops.CAST dtypes.f32 [300] dtypes.f32
302 Ops.ADD dtypes.f32 [299, 301]
303 Ops.MUL dtypes.f16 [272, 164]
304 Ops.CAST dtypes.f32 [303] dtypes.f32
305 Ops.ADD dtypes.f32 [302, 304]
306 Ops.ADD dtypes.f32 [294, 305]
307 Ops.STORE dtypes.void [293, 306]
308 Ops.INDEX dtypes.f32 [83, 7]
309 Ops.LOAD dtypes.f32 [308]
310 Ops.MUL dtypes.f16 [261, 172]
311 Ops.CAST dtypes.f32 [310] dtypes.f32
312 Ops.MUL dtypes.f16 [264, 175]
313 Ops.CAST dtypes.f32 [312] dtypes.f32
314 Ops.ADD dtypes.f32 [311, 313]
315 Ops.MUL dtypes.f16 [268, 179]
316 Ops.CAST dtypes.f32 [315] dtypes.f32
317 Ops.ADD dtypes.f32 [314, 316]
318 Ops.MUL dtypes.f16 [272, 183]
319 Ops.CAST dtypes.f32 [318] dtypes.f32
320 Ops.ADD dtypes.f32 [317, 319]
321 Ops.ADD dtypes.f32 [309, 320]
322 Ops.STORE dtypes.void [308, 321]
323 Ops.INDEX dtypes.f32 [83, 67]
324 Ops.LOAD dtypes.f32 [323]
325 Ops.ADD dtypes.i32 [88, 122]
326 Ops.SHRINK dtypes.f16 [86, 325, 20]
327 Ops.LOAD dtypes.f16 [326]
328 Ops.INDEX dtypes.f16 [327, 25]
329 Ops.MUL dtypes.f16 [328, 97]
330 Ops.CAST dtypes.f32 [329] dtypes.f32
331 Ops.INDEX dtypes.f16 [327, 31]
332 Ops.MUL dtypes.f16 [331, 106]
333 Ops.CAST dtypes.f32 [332] dtypes.f32
334 Ops.ADD dtypes.f32 [330, 333]
335 Ops.INDEX dtypes.f16 [327, 4]
336 Ops.MUL dtypes.f16 [335, 116]
337 Ops.CAST dtypes.f32 [336] dtypes.f32
338 Ops.ADD dtypes.f32 [334, 337]
339 Ops.INDEX dtypes.f16 [327, 37]
340 Ops.MUL dtypes.f16 [339, 126]
341 Ops.CAST dtypes.f32 [340] dtypes.f32
342 Ops.ADD dtypes.f32 [338, 341]
343 Ops.ADD dtypes.f32 [324, 342]
344 Ops.STORE dtypes.void [323, 343]
345 Ops.INDEX dtypes.f32 [83, 71]
346 Ops.LOAD dtypes.f32 [345]
347 Ops.MUL dtypes.f16 [328, 134]
348 Ops.CAST dtypes.f32 [347] dtypes.f32
349 Ops.MUL dtypes.f16 [331, 137]
350 Ops.CAST dtypes.f32 [349] dtypes.f32
351 Ops.ADD dtypes.f32 [348, 350]
352 Ops.MUL dtypes.f16 [335, 141]
353 Ops.CAST dtypes.f32 [352] dtypes.f32
354 Ops.ADD dtypes.f32 [351, 353]
355 Ops.MUL dtypes.f16 [339, 145]
356 Ops.CAST dtypes.f32 [355] dtypes.f32
357 Ops.ADD dtypes.f32 [354, 356]
358 Ops.ADD dtypes.f32 [346, 357]
359 Ops.STORE dtypes.void [345, 358]
360 Ops.INDEX dtypes.f32 [83, 75]
361 Ops.LOAD dtypes.f32 [360]
362 Ops.MUL dtypes.f16 [328, 153]
363 Ops.CAST dtypes.f32 [362] dtypes.f32
364 Ops.MUL dtypes.f16 [331, 156]
365 Ops.CAST dtypes.f32 [364] dtypes.f32
366 Ops.ADD dtypes.f32 [363, 365]
367 Ops.MUL dtypes.f16 [335, 160]
368 Ops.CAST dtypes.f32 [367] dtypes.f32
369 Ops.ADD dtypes.f32 [366, 368]
370 Ops.MUL dtypes.f16 [339, 164]
371 Ops.CAST dtypes.f32 [370] dtypes.f32
372 Ops.ADD dtypes.f32 [369, 371]
373 Ops.ADD dtypes.f32 [361, 372]
374 Ops.STORE dtypes.void [360, 373]
375 Ops.INDEX dtypes.f32 [83, 79]
376 Ops.LOAD dtypes.f32 [375]
377 Ops.MUL dtypes.f16 [328, 172]
378 Ops.CAST dtypes.f32 [377] dtypes.f32
379 Ops.MUL dtypes.f16 [331, 175]
380 Ops.CAST dtypes.f32 [379] dtypes.f32
381 Ops.ADD dtypes.f32 [378, 380]
382 Ops.MUL dtypes.f16 [335, 179]
383 Ops.CAST dtypes.f32 [382] dtypes.f32
384 Ops.ADD dtypes.f32 [381, 383]
385 Ops.MUL dtypes.f16 [339, 183]
386 Ops.CAST dtypes.f32 [385] dtypes.f32
387 Ops.ADD dtypes.f32 [384, 386]
388 Ops.ADD dtypes.f32 [376, 387]
389 Ops.STORE dtypes.void [375, 388]
390 Ops.AFTER dtypes.void [0, 131, 150, 169, 188, 210, 225, 240, 255, 277, 292, 307, 322, 344, 359, 374, 389]
391 Ops.END dtypes.void [390, 82]
392 Ops.AFTER dtypes.f32 [22, 391]
393 Ops.INDEX dtypes.f32 [392, 25]
394 Ops.LOAD dtypes.f32 [393]
395 Ops.CAST dtypes.f16 [394] dtypes.f16
396 Ops.INDEX dtypes.f32 [392, 31]
397 Ops.LOAD dtypes.f32 [396]
398 Ops.CAST dtypes.f16 [397] dtypes.f16
399 Ops.INDEX dtypes.f32 [392, 4]
400 Ops.LOAD dtypes.f32 [399]
401 Ops.CAST dtypes.f16 [400] dtypes.f16
402 Ops.INDEX dtypes.f32 [392, 37]
403 Ops.LOAD dtypes.f32 [402]
404 Ops.CAST dtypes.f16 [403] dtypes.f16
405 Ops.STACK dtypes.f16 [395, 398, 401, 404]
406 Ops.STORE dtypes.void [21, 405]
407 Ops.ADD dtypes.i32 [18, 102]
408 Ops.SHRINK dtypes.f16 [2, 407, 20]
409 Ops.INDEX dtypes.f32 [392, 20]
410 Ops.LOAD dtypes.f32 [409]
411 Ops.CAST dtypes.f16 [410] dtypes.f16
412 Ops.INDEX dtypes.f32 [392, 43]
413 Ops.LOAD dtypes.f32 [412]
414 Ops.CAST dtypes.f16 [413] dtypes.f16
415 Ops.INDEX dtypes.f32 [392, 47]
416 Ops.LOAD dtypes.f32 [415]
417 Ops.CAST dtypes.f16 [416] dtypes.f16
418 Ops.INDEX dtypes.f32 [392, 51]
419 Ops.LOAD dtypes.f32 [418]
420 Ops.CAST dtypes.f16 [419] dtypes.f16
421 Ops.STACK dtypes.f16 [411, 414, 417, 420]
422 Ops.STORE dtypes.void [408, 421]
423 Ops.ADD dtypes.i32 [18, 112]
424 Ops.SHRINK dtypes.f16 [2, 423, 20]
425 Ops.INDEX dtypes.f32 [392, 10]
426 Ops.LOAD dtypes.f32 [425]
427 Ops.CAST dtypes.f16 [426] dtypes.f16
428 Ops.INDEX dtypes.f32 [392, 57]
429 Ops.LOAD dtypes.f32 [428]
430 Ops.CAST dtypes.f16 [429] dtypes.f16
431 Ops.INDEX dtypes.f32 [392, 61]
432 Ops.LOAD dtypes.f32 [431]
433 Ops.CAST dtypes.f16 [432] dtypes.f16
434 Ops.INDEX dtypes.f32 [392, 7]
435 Ops.LOAD dtypes.f32 [434]
436 Ops.CAST dtypes.f16 [435] dtypes.f16
437 Ops.STACK dtypes.f16 [427, 430, 433, 436]
438 Ops.STORE dtypes.void [424, 437]
439 Ops.ADD dtypes.i32 [18, 122]
440 Ops.SHRINK dtypes.f16 [2, 439, 20]
441 Ops.INDEX dtypes.f32 [392, 67]
442 Ops.LOAD dtypes.f32 [441]
443 Ops.CAST dtypes.f16 [442] dtypes.f16
444 Ops.INDEX dtypes.f32 [392, 71]
445 Ops.LOAD dtypes.f32 [444]
446 Ops.CAST dtypes.f16 [445] dtypes.f16
447 Ops.INDEX dtypes.f32 [392, 75]
448 Ops.LOAD dtypes.f32 [447]
449 Ops.CAST dtypes.f16 [448] dtypes.f16
450 Ops.INDEX dtypes.f32 [392, 79]
451 Ops.LOAD dtypes.f32 [450]
452 Ops.CAST dtypes.f16 [451] dtypes.f16
453 Ops.STACK dtypes.f16 [443, 446, 449, 452]
454 Ops.STORE dtypes.void [440, 453]
455 Ops.AFTER dtypes.void [0, 406, 422, 438, 454]
456 Ops.SINK dtypes.void [455] KernelInfo(name="r_2_16_8_4_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
457 Ops.SINK dtypes.void [455] KernelInfo(name="r_2_16_8_4_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=524288, lds=270336, mem=24576), optimized=True)
458 Ops.LINEAR dtypes.void [1, 2, 86, 92, 14, 22, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 20, 23, 24, 25, 26, 27, 28, 30, 31, 32, 34, 36, 37, 38, 40, 42, 43, 44, 46, 47, 48, 50, 51, 52, 54, 56, 57, 58, 60, 61, 62, 64, 66, 67, 68, 70, 71, 72, 74, 75, 76, 78, 79, 80, 101, 102, 111, 112, 121, 122, 29, 33, 35, 39, 41, 45, 49, 53, 55, 59, 63, 65, 69, 73, 77, 81, 82, 83, 84, 85, 87, 88, 89, 90, 93, 94, 95, 96, 103, 104, 105, 113, 114, 115, 123, 124, 125, 132, 133, 151, 152, 170, 171, 189, 190, 191, 192, 193, 211, 212, 226, 227, 241, 242, 256, 257, 258, 259, 260, 278, 279, 293, 294, 308, 309, 323, 324, 325, 326, 327, 345, 346, 360, 361, 375, 376, 91, 97, 98, 99, 100, 106, 107, 108, 109, 110, 116, 117, 118, 119, 120, 126, 127, 128, 129, 130, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 131, 150, 169, 188, 210, 225, 240, 255, 277, 292, 307, 322, 344, 359, 374, 389, 390, 391, 392, 393, 394, 396, 397, 399, 400, 402, 403, 409, 410, 412, 413, 415, 416, 418, 419, 425, 426, 428, 429, 431, 432, 434, 435, 441, 442, 444, 445, 447, 448, 450, 451, 18, 21, 395, 398, 401, 404, 405, 407, 408, 411, 414, 417, 420, 421, 423, 424, 427, 430, 433, 436, 437, 439, 440, 443, 446, 449, 452, 453, 406, 422, 438, 454, 455, 457]
459 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\n#define half _Float16\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef half half4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) half4 make_half4(half x, half y, half z, half w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) r_2_16_8_4_4_16_4(half* data0_4096, half* data1_4096, half* data2_4096) {\n  float buf0[16];\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx1 = __ockl_get_local_id(1); /* 8 */\n  int alu0 = ((gidx0<<11)+(lidx1<<8));\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu1 = (lidx0<<2);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  *(buf0+8) = 0.0f;\n  *(buf0+9) = 0.0f;\n  *(buf0+10) = 0.0f;\n  *(buf0+11) = 0.0f;\n  *(buf0+12) = 0.0f;\n  *(buf0+13) = 0.0f;\n  *(buf0+14) = 0.0f;\n  *(buf0+15) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu18 = (alu0+(Lidx0<<2));\n    half4 val0 = (*((half4*)((data1_4096+alu18))));\n    int alu19 = (alu1+(Lidx0<<8));\n    half4 val1 = (*((half4*)((data2_4096+alu19))));\n    half4 val2 = (*((half4*)((data2_4096+(alu19+64)))));\n    half4 val3 = (*((half4*)((data2_4096+(alu19+128)))));\n    half4 val4 = (*((half4*)((data2_4096+(alu19+192)))));\n    half4 val5 = (*((half4*)((data1_4096+(alu18+64)))));\n    half4 val6 = (*((half4*)((data1_4096+(alu18+128)))));\n    half4 val7 = (*((half4*)((data1_4096+(alu18+192)))));\n    *(buf0+0) = ((*(buf0+0))+(((float)((val0.x*val1.x)))+((float)((val0.y*val2.x)))+((float)((val0.z*val3.x)))+((float)((val0.w*val4.x)))));\n    *(buf0+1) = ((*(buf0+1))+(((float)((val0.x*val1.y)))+((float)((val0.y*val2.y)))+((float)((val0.z*val3.y)))+((float)((val0.w*val4.y)))));\n    *(buf0+2) = ((*(buf0+2))+(((float)((val0.x*val1.z)))+((float)((val0.y*val2.z)))+((float)((val0.z*val3.z)))+((float)((val0.w*val4.z)))));\n    *(buf0+3) = ((*(buf0+3))+(((float)((val0.x*val1.w)))+((float)((val0.y*val2.w)))+((float)((val0.z*val3.w)))+((float)((val0.w*val4.w)))));\n    *(buf0+4) = ((*(buf0+4))+(((float)((val5.x*val1.x)))+((float)((val5.y*val2.x)))+((float)((val5.z*val3.x)))+((float)((val5.w*val4.x)))));\n    *(buf0+5) = ((*(buf0+5))+(((float)((val5.x*val1.y)))+((float)((val5.y*val2.y)))+((float)((val5.z*val3.y)))+((float)((val5.w*val4.y)))));\n    *(buf0+6) = ((*(buf0+6))+(((float)((val5.x*val1.z)))+((float)((val5.y*val2.z)))+((float)((val5.z*val3.z)))+((float)((val5.w*val4.z)))));\n    *(buf0+7) = ((*(buf0+7))+(((float)((val5.x*val1.w)))+((float)((val5.y*val2.w)))+((float)((val5.z*val3.w)))+((float)((val5.w*val4.w)))));\n    *(buf0+8) = ((*(buf0+8))+(((float)((val6.x*val1.x)))+((float)((val6.y*val2.x)))+((float)((val6.z*val3.x)))+((float)((val6.w*val4.x)))));\n    *(buf0+9) = ((*(buf0+9))+(((float)((val6.x*val1.y)))+((float)((val6.y*val2.y)))+((float)((val6.z*val3.y)))+((float)((val6.w*val4.y)))));\n    *(buf0+10) = ((*(buf0+10))+(((float)((val6.x*val1.z)))+((float)((val6.y*val2.z)))+((float)((val6.z*val3.z)))+((float)((val6.w*val4.z)))));\n    *(buf0+11) = ((*(buf0+11))+(((float)((val6.x*val1.w)))+((float)((val6.y*val2.w)))+((float)((val6.z*val3.w)))+((float)((val6.w*val4.w)))));\n    *(buf0+12) = ((*(buf0+12))+(((float)((val7.x*val1.x)))+((float)((val7.y*val2.x)))+((float)((val7.z*val3.x)))+((float)((val7.w*val4.x)))));\n    *(buf0+13) = ((*(buf0+13))+(((float)((val7.x*val1.y)))+((float)((val7.y*val2.y)))+((float)((val7.z*val3.y)))+((float)((val7.w*val4.y)))));\n    *(buf0+14) = ((*(buf0+14))+(((float)((val7.x*val1.z)))+((float)((val7.y*val2.z)))+((float)((val7.z*val3.z)))+((float)((val7.w*val4.z)))));\n    *(buf0+15) = ((*(buf0+15))+(((float)((val7.x*val1.w)))+((float)((val7.y*val2.w)))+((float)((val7.z*val3.w)))+((float)((val7.w*val4.w)))));\n  }\n  int alu37 = (alu0+alu1);\n  *((half4*)((data0_4096+alu37))) = make_half4(((half)((*(buf0+0)))),((half)((*(buf0+1)))),((half)((*(buf0+2)))),((half)((*(buf0+3)))));\n  *((half4*)((data0_4096+(alu37+64)))) = make_half4(((half)((*(buf0+4)))),((half)((*(buf0+5)))),((half)((*(buf0+6)))),((half)((*(buf0+7)))));\n  *((half4*)((data0_4096+(alu37+128)))) = make_half4(((half)((*(buf0+8)))),((half)((*(buf0+9)))),((half)((*(buf0+10)))),((half)((*(buf0+11)))));\n  *((half4*)((data0_4096+(alu37+192)))) = make_half4(((half)((*(buf0+12)))),((half)((*(buf0+13)))),((half)((*(buf0+14)))),((half)((*(buf0+15)))));\n}"
460 Ops.PROGRAM dtypes.void [457, 458, 459] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 8, 1), params=(%2, %86, %92), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
461 Ops.SINK dtypes.void [456, 460]

