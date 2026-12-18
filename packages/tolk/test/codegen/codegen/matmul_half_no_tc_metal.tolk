# tolk D89 D486 golden=e26ea4ca362060e7ecab5eef0b9bf56f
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
457 Ops.CONST dtypes.weakint [] 24
458 Ops.PARAM dtypes.u8 [457] ParamArg(slot=0, dtype=dtypes.u8, name="args")
459 Ops.BITCAST dtypes.u64 [458] dtypes.u64
460 Ops.INDEX dtypes.u64 [459, 25]
461 Ops.LOAD dtypes.u64 [460]
462 Ops.REFPARAM dtypes.f16 [1, 461] ParamArg(slot=0, dtype=dtypes.f16)
463 Ops.SHRINK dtypes.f16 [462, 18, 20]
464 Ops.INDEX dtypes.u64 [459, 31]
465 Ops.LOAD dtypes.u64 [464]
466 Ops.REFPARAM dtypes.f16 [1, 465] ParamArg(slot=1, dtype=dtypes.f16)
467 Ops.SHRINK dtypes.f16 [466, 88, 20]
468 Ops.LOAD dtypes.f16 [467]
469 Ops.INDEX dtypes.f16 [468, 25]
470 Ops.INDEX dtypes.u64 [459, 4]
471 Ops.LOAD dtypes.u64 [470]
472 Ops.REFPARAM dtypes.f16 [1, 471] ParamArg(slot=2, dtype=dtypes.f16)
473 Ops.SHRINK dtypes.f16 [472, 94, 20]
474 Ops.LOAD dtypes.f16 [473]
475 Ops.INDEX dtypes.f16 [474, 25]
476 Ops.MUL dtypes.f16 [469, 475]
477 Ops.CAST dtypes.f32 [476] dtypes.f32
478 Ops.INDEX dtypes.f16 [468, 31]
479 Ops.SHRINK dtypes.f16 [472, 103, 20]
480 Ops.LOAD dtypes.f16 [479]
481 Ops.INDEX dtypes.f16 [480, 25]
482 Ops.MUL dtypes.f16 [478, 481]
483 Ops.CAST dtypes.f32 [482] dtypes.f32
484 Ops.ADD dtypes.f32 [477, 483]
485 Ops.INDEX dtypes.f16 [468, 4]
486 Ops.SHRINK dtypes.f16 [472, 113, 20]
487 Ops.LOAD dtypes.f16 [486]
488 Ops.INDEX dtypes.f16 [487, 25]
489 Ops.MUL dtypes.f16 [485, 488]
490 Ops.CAST dtypes.f32 [489] dtypes.f32
491 Ops.ADD dtypes.f32 [484, 490]
492 Ops.INDEX dtypes.f16 [468, 37]
493 Ops.SHRINK dtypes.f16 [472, 123, 20]
494 Ops.LOAD dtypes.f16 [493]
495 Ops.INDEX dtypes.f16 [494, 25]
496 Ops.MUL dtypes.f16 [492, 495]
497 Ops.CAST dtypes.f32 [496] dtypes.f32
498 Ops.ADD dtypes.f32 [491, 497]
499 Ops.ADD dtypes.f32 [85, 498]
500 Ops.STORE dtypes.void [84, 499]
501 Ops.INDEX dtypes.f16 [474, 31]
502 Ops.MUL dtypes.f16 [469, 501]
503 Ops.CAST dtypes.f32 [502] dtypes.f32
504 Ops.INDEX dtypes.f16 [480, 31]
505 Ops.MUL dtypes.f16 [478, 504]
506 Ops.CAST dtypes.f32 [505] dtypes.f32
507 Ops.ADD dtypes.f32 [503, 506]
508 Ops.INDEX dtypes.f16 [487, 31]
509 Ops.MUL dtypes.f16 [485, 508]
510 Ops.CAST dtypes.f32 [509] dtypes.f32
511 Ops.ADD dtypes.f32 [507, 510]
512 Ops.INDEX dtypes.f16 [494, 31]
513 Ops.MUL dtypes.f16 [492, 512]
514 Ops.CAST dtypes.f32 [513] dtypes.f32
515 Ops.ADD dtypes.f32 [511, 514]
516 Ops.ADD dtypes.f32 [133, 515]
517 Ops.STORE dtypes.void [132, 516]
518 Ops.INDEX dtypes.f16 [474, 4]
519 Ops.MUL dtypes.f16 [469, 518]
520 Ops.CAST dtypes.f32 [519] dtypes.f32
521 Ops.INDEX dtypes.f16 [480, 4]
522 Ops.MUL dtypes.f16 [478, 521]
523 Ops.CAST dtypes.f32 [522] dtypes.f32
524 Ops.ADD dtypes.f32 [520, 523]
525 Ops.INDEX dtypes.f16 [487, 4]
526 Ops.MUL dtypes.f16 [485, 525]
527 Ops.CAST dtypes.f32 [526] dtypes.f32
528 Ops.ADD dtypes.f32 [524, 527]
529 Ops.INDEX dtypes.f16 [494, 4]
530 Ops.MUL dtypes.f16 [492, 529]
531 Ops.CAST dtypes.f32 [530] dtypes.f32
532 Ops.ADD dtypes.f32 [528, 531]
533 Ops.ADD dtypes.f32 [152, 532]
534 Ops.STORE dtypes.void [151, 533]
535 Ops.INDEX dtypes.f16 [474, 37]
536 Ops.MUL dtypes.f16 [469, 535]
537 Ops.CAST dtypes.f32 [536] dtypes.f32
538 Ops.INDEX dtypes.f16 [480, 37]
539 Ops.MUL dtypes.f16 [478, 538]
540 Ops.CAST dtypes.f32 [539] dtypes.f32
541 Ops.ADD dtypes.f32 [537, 540]
542 Ops.INDEX dtypes.f16 [487, 37]
543 Ops.MUL dtypes.f16 [485, 542]
544 Ops.CAST dtypes.f32 [543] dtypes.f32
545 Ops.ADD dtypes.f32 [541, 544]
546 Ops.INDEX dtypes.f16 [494, 37]
547 Ops.MUL dtypes.f16 [492, 546]
548 Ops.CAST dtypes.f32 [547] dtypes.f32
549 Ops.ADD dtypes.f32 [545, 548]
550 Ops.ADD dtypes.f32 [171, 549]
551 Ops.STORE dtypes.void [170, 550]
552 Ops.SHRINK dtypes.f16 [466, 191, 20]
553 Ops.LOAD dtypes.f16 [552]
554 Ops.INDEX dtypes.f16 [553, 25]
555 Ops.MUL dtypes.f16 [554, 475]
556 Ops.CAST dtypes.f32 [555] dtypes.f32
557 Ops.INDEX dtypes.f16 [553, 31]
558 Ops.MUL dtypes.f16 [557, 481]
559 Ops.CAST dtypes.f32 [558] dtypes.f32
560 Ops.ADD dtypes.f32 [556, 559]
561 Ops.INDEX dtypes.f16 [553, 4]
562 Ops.MUL dtypes.f16 [561, 488]
563 Ops.CAST dtypes.f32 [562] dtypes.f32
564 Ops.ADD dtypes.f32 [560, 563]
565 Ops.INDEX dtypes.f16 [553, 37]
566 Ops.MUL dtypes.f16 [565, 495]
567 Ops.CAST dtypes.f32 [566] dtypes.f32
568 Ops.ADD dtypes.f32 [564, 567]
569 Ops.ADD dtypes.f32 [190, 568]
570 Ops.STORE dtypes.void [189, 569]
571 Ops.MUL dtypes.f16 [554, 501]
572 Ops.CAST dtypes.f32 [571] dtypes.f32
573 Ops.MUL dtypes.f16 [557, 504]
574 Ops.CAST dtypes.f32 [573] dtypes.f32
575 Ops.ADD dtypes.f32 [572, 574]
576 Ops.MUL dtypes.f16 [561, 508]
577 Ops.CAST dtypes.f32 [576] dtypes.f32
578 Ops.ADD dtypes.f32 [575, 577]
579 Ops.MUL dtypes.f16 [565, 512]
580 Ops.CAST dtypes.f32 [579] dtypes.f32
581 Ops.ADD dtypes.f32 [578, 580]
582 Ops.ADD dtypes.f32 [212, 581]
583 Ops.STORE dtypes.void [211, 582]
584 Ops.MUL dtypes.f16 [554, 518]
585 Ops.CAST dtypes.f32 [584] dtypes.f32
586 Ops.MUL dtypes.f16 [557, 521]
587 Ops.CAST dtypes.f32 [586] dtypes.f32
588 Ops.ADD dtypes.f32 [585, 587]
589 Ops.MUL dtypes.f16 [561, 525]
590 Ops.CAST dtypes.f32 [589] dtypes.f32
591 Ops.ADD dtypes.f32 [588, 590]
592 Ops.MUL dtypes.f16 [565, 529]
593 Ops.CAST dtypes.f32 [592] dtypes.f32
594 Ops.ADD dtypes.f32 [591, 593]
595 Ops.ADD dtypes.f32 [227, 594]
596 Ops.STORE dtypes.void [226, 595]
597 Ops.MUL dtypes.f16 [554, 535]
598 Ops.CAST dtypes.f32 [597] dtypes.f32
599 Ops.MUL dtypes.f16 [557, 538]
600 Ops.CAST dtypes.f32 [599] dtypes.f32
601 Ops.ADD dtypes.f32 [598, 600]
602 Ops.MUL dtypes.f16 [561, 542]
603 Ops.CAST dtypes.f32 [602] dtypes.f32
604 Ops.ADD dtypes.f32 [601, 603]
605 Ops.MUL dtypes.f16 [565, 546]
606 Ops.CAST dtypes.f32 [605] dtypes.f32
607 Ops.ADD dtypes.f32 [604, 606]
608 Ops.ADD dtypes.f32 [242, 607]
609 Ops.STORE dtypes.void [241, 608]
610 Ops.SHRINK dtypes.f16 [466, 258, 20]
611 Ops.LOAD dtypes.f16 [610]
612 Ops.INDEX dtypes.f16 [611, 25]
613 Ops.MUL dtypes.f16 [612, 475]
614 Ops.CAST dtypes.f32 [613] dtypes.f32
615 Ops.INDEX dtypes.f16 [611, 31]
616 Ops.MUL dtypes.f16 [615, 481]
617 Ops.CAST dtypes.f32 [616] dtypes.f32
618 Ops.ADD dtypes.f32 [614, 617]
619 Ops.INDEX dtypes.f16 [611, 4]
620 Ops.MUL dtypes.f16 [619, 488]
621 Ops.CAST dtypes.f32 [620] dtypes.f32
622 Ops.ADD dtypes.f32 [618, 621]
623 Ops.INDEX dtypes.f16 [611, 37]
624 Ops.MUL dtypes.f16 [623, 495]
625 Ops.CAST dtypes.f32 [624] dtypes.f32
626 Ops.ADD dtypes.f32 [622, 625]
627 Ops.ADD dtypes.f32 [257, 626]
628 Ops.STORE dtypes.void [256, 627]
629 Ops.MUL dtypes.f16 [612, 501]
630 Ops.CAST dtypes.f32 [629] dtypes.f32
631 Ops.MUL dtypes.f16 [615, 504]
632 Ops.CAST dtypes.f32 [631] dtypes.f32
633 Ops.ADD dtypes.f32 [630, 632]
634 Ops.MUL dtypes.f16 [619, 508]
635 Ops.CAST dtypes.f32 [634] dtypes.f32
636 Ops.ADD dtypes.f32 [633, 635]
637 Ops.MUL dtypes.f16 [623, 512]
638 Ops.CAST dtypes.f32 [637] dtypes.f32
639 Ops.ADD dtypes.f32 [636, 638]
640 Ops.ADD dtypes.f32 [279, 639]
641 Ops.STORE dtypes.void [278, 640]
642 Ops.MUL dtypes.f16 [612, 518]
643 Ops.CAST dtypes.f32 [642] dtypes.f32
644 Ops.MUL dtypes.f16 [615, 521]
645 Ops.CAST dtypes.f32 [644] dtypes.f32
646 Ops.ADD dtypes.f32 [643, 645]
647 Ops.MUL dtypes.f16 [619, 525]
648 Ops.CAST dtypes.f32 [647] dtypes.f32
649 Ops.ADD dtypes.f32 [646, 648]
650 Ops.MUL dtypes.f16 [623, 529]
651 Ops.CAST dtypes.f32 [650] dtypes.f32
652 Ops.ADD dtypes.f32 [649, 651]
653 Ops.ADD dtypes.f32 [294, 652]
654 Ops.STORE dtypes.void [293, 653]
655 Ops.MUL dtypes.f16 [612, 535]
656 Ops.CAST dtypes.f32 [655] dtypes.f32
657 Ops.MUL dtypes.f16 [615, 538]
658 Ops.CAST dtypes.f32 [657] dtypes.f32
659 Ops.ADD dtypes.f32 [656, 658]
660 Ops.MUL dtypes.f16 [619, 542]
661 Ops.CAST dtypes.f32 [660] dtypes.f32
662 Ops.ADD dtypes.f32 [659, 661]
663 Ops.MUL dtypes.f16 [623, 546]
664 Ops.CAST dtypes.f32 [663] dtypes.f32
665 Ops.ADD dtypes.f32 [662, 664]
666 Ops.ADD dtypes.f32 [309, 665]
667 Ops.STORE dtypes.void [308, 666]
668 Ops.SHRINK dtypes.f16 [466, 325, 20]
669 Ops.LOAD dtypes.f16 [668]
670 Ops.INDEX dtypes.f16 [669, 25]
671 Ops.MUL dtypes.f16 [670, 475]
672 Ops.CAST dtypes.f32 [671] dtypes.f32
673 Ops.INDEX dtypes.f16 [669, 31]
674 Ops.MUL dtypes.f16 [673, 481]
675 Ops.CAST dtypes.f32 [674] dtypes.f32
676 Ops.ADD dtypes.f32 [672, 675]
677 Ops.INDEX dtypes.f16 [669, 4]
678 Ops.MUL dtypes.f16 [677, 488]
679 Ops.CAST dtypes.f32 [678] dtypes.f32
680 Ops.ADD dtypes.f32 [676, 679]
681 Ops.INDEX dtypes.f16 [669, 37]
682 Ops.MUL dtypes.f16 [681, 495]
683 Ops.CAST dtypes.f32 [682] dtypes.f32
684 Ops.ADD dtypes.f32 [680, 683]
685 Ops.ADD dtypes.f32 [324, 684]
686 Ops.STORE dtypes.void [323, 685]
687 Ops.MUL dtypes.f16 [670, 501]
688 Ops.CAST dtypes.f32 [687] dtypes.f32
689 Ops.MUL dtypes.f16 [673, 504]
690 Ops.CAST dtypes.f32 [689] dtypes.f32
691 Ops.ADD dtypes.f32 [688, 690]
692 Ops.MUL dtypes.f16 [677, 508]
693 Ops.CAST dtypes.f32 [692] dtypes.f32
694 Ops.ADD dtypes.f32 [691, 693]
695 Ops.MUL dtypes.f16 [681, 512]
696 Ops.CAST dtypes.f32 [695] dtypes.f32
697 Ops.ADD dtypes.f32 [694, 696]
698 Ops.ADD dtypes.f32 [346, 697]
699 Ops.STORE dtypes.void [345, 698]
700 Ops.MUL dtypes.f16 [670, 518]
701 Ops.CAST dtypes.f32 [700] dtypes.f32
702 Ops.MUL dtypes.f16 [673, 521]
703 Ops.CAST dtypes.f32 [702] dtypes.f32
704 Ops.ADD dtypes.f32 [701, 703]
705 Ops.MUL dtypes.f16 [677, 525]
706 Ops.CAST dtypes.f32 [705] dtypes.f32
707 Ops.ADD dtypes.f32 [704, 706]
708 Ops.MUL dtypes.f16 [681, 529]
709 Ops.CAST dtypes.f32 [708] dtypes.f32
710 Ops.ADD dtypes.f32 [707, 709]
711 Ops.ADD dtypes.f32 [361, 710]
712 Ops.STORE dtypes.void [360, 711]
713 Ops.MUL dtypes.f16 [670, 535]
714 Ops.CAST dtypes.f32 [713] dtypes.f32
715 Ops.MUL dtypes.f16 [673, 538]
716 Ops.CAST dtypes.f32 [715] dtypes.f32
717 Ops.ADD dtypes.f32 [714, 716]
718 Ops.MUL dtypes.f16 [677, 542]
719 Ops.CAST dtypes.f32 [718] dtypes.f32
720 Ops.ADD dtypes.f32 [717, 719]
721 Ops.MUL dtypes.f16 [681, 546]
722 Ops.CAST dtypes.f32 [721] dtypes.f32
723 Ops.ADD dtypes.f32 [720, 722]
724 Ops.ADD dtypes.f32 [376, 723]
725 Ops.STORE dtypes.void [375, 724]
726 Ops.AFTER dtypes.void [0, 500, 517, 534, 551, 570, 583, 596, 609, 628, 641, 654, 667, 686, 699, 712, 725]
727 Ops.END dtypes.void [726, 82]
728 Ops.AFTER dtypes.f32 [22, 727]
729 Ops.INDEX dtypes.f32 [728, 25]
730 Ops.LOAD dtypes.f32 [729]
731 Ops.CAST dtypes.f16 [730] dtypes.f16
732 Ops.INDEX dtypes.f32 [728, 31]
733 Ops.LOAD dtypes.f32 [732]
734 Ops.CAST dtypes.f16 [733] dtypes.f16
735 Ops.INDEX dtypes.f32 [728, 4]
736 Ops.LOAD dtypes.f32 [735]
737 Ops.CAST dtypes.f16 [736] dtypes.f16
738 Ops.INDEX dtypes.f32 [728, 37]
739 Ops.LOAD dtypes.f32 [738]
740 Ops.CAST dtypes.f16 [739] dtypes.f16
741 Ops.STACK dtypes.f16 [731, 734, 737, 740]
742 Ops.STORE dtypes.void [463, 741]
743 Ops.SHRINK dtypes.f16 [462, 407, 20]
744 Ops.INDEX dtypes.f32 [728, 20]
745 Ops.LOAD dtypes.f32 [744]
746 Ops.CAST dtypes.f16 [745] dtypes.f16
747 Ops.INDEX dtypes.f32 [728, 43]
748 Ops.LOAD dtypes.f32 [747]
749 Ops.CAST dtypes.f16 [748] dtypes.f16
750 Ops.INDEX dtypes.f32 [728, 47]
751 Ops.LOAD dtypes.f32 [750]
752 Ops.CAST dtypes.f16 [751] dtypes.f16
753 Ops.INDEX dtypes.f32 [728, 51]
754 Ops.LOAD dtypes.f32 [753]
755 Ops.CAST dtypes.f16 [754] dtypes.f16
756 Ops.STACK dtypes.f16 [746, 749, 752, 755]
757 Ops.STORE dtypes.void [743, 756]
758 Ops.SHRINK dtypes.f16 [462, 423, 20]
759 Ops.INDEX dtypes.f32 [728, 10]
760 Ops.LOAD dtypes.f32 [759]
761 Ops.CAST dtypes.f16 [760] dtypes.f16
762 Ops.INDEX dtypes.f32 [728, 57]
763 Ops.LOAD dtypes.f32 [762]
764 Ops.CAST dtypes.f16 [763] dtypes.f16
765 Ops.INDEX dtypes.f32 [728, 61]
766 Ops.LOAD dtypes.f32 [765]
767 Ops.CAST dtypes.f16 [766] dtypes.f16
768 Ops.INDEX dtypes.f32 [728, 7]
769 Ops.LOAD dtypes.f32 [768]
770 Ops.CAST dtypes.f16 [769] dtypes.f16
771 Ops.STACK dtypes.f16 [761, 764, 767, 770]
772 Ops.STORE dtypes.void [758, 771]
773 Ops.SHRINK dtypes.f16 [462, 439, 20]
774 Ops.INDEX dtypes.f32 [728, 67]
775 Ops.LOAD dtypes.f32 [774]
776 Ops.CAST dtypes.f16 [775] dtypes.f16
777 Ops.INDEX dtypes.f32 [728, 71]
778 Ops.LOAD dtypes.f32 [777]
779 Ops.CAST dtypes.f16 [778] dtypes.f16
780 Ops.INDEX dtypes.f32 [728, 75]
781 Ops.LOAD dtypes.f32 [780]
782 Ops.CAST dtypes.f16 [781] dtypes.f16
783 Ops.INDEX dtypes.f32 [728, 79]
784 Ops.LOAD dtypes.f32 [783]
785 Ops.CAST dtypes.f16 [784] dtypes.f16
786 Ops.STACK dtypes.f16 [776, 779, 782, 785]
787 Ops.STORE dtypes.void [773, 786]
788 Ops.AFTER dtypes.void [0, 742, 757, 772, 787]
789 Ops.SINK dtypes.void [788] KernelInfo(name="r_2_16_8_4_4_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=524288, lds=270336, mem=24576), optimized=True)
790 Ops.LINEAR dtypes.void [457, 458, 14, 22, 459, 30, 31, 464, 465, 3, 4, 470, 471, 0, 1, 24, 25, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 20, 23, 26, 27, 28, 32, 34, 36, 37, 38, 40, 42, 43, 44, 46, 47, 48, 50, 51, 52, 54, 56, 57, 58, 60, 61, 62, 64, 66, 67, 68, 70, 71, 72, 74, 75, 76, 78, 79, 80, 466, 472, 101, 102, 111, 112, 121, 122, 29, 33, 35, 39, 41, 45, 49, 53, 55, 59, 63, 65, 69, 73, 77, 81, 82, 83, 84, 85, 87, 88, 467, 468, 93, 94, 473, 474, 103, 479, 480, 113, 486, 487, 123, 493, 494, 132, 133, 151, 152, 170, 171, 189, 190, 191, 552, 553, 211, 212, 226, 227, 241, 242, 256, 257, 258, 610, 611, 278, 279, 293, 294, 308, 309, 323, 324, 325, 668, 669, 345, 346, 360, 361, 375, 376, 469, 475, 476, 477, 478, 481, 482, 483, 484, 485, 488, 489, 490, 491, 492, 495, 496, 497, 498, 499, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 535, 536, 537, 538, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 642, 643, 644, 645, 646, 647, 648, 649, 650, 651, 652, 653, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 685, 687, 688, 689, 690, 691, 692, 693, 694, 695, 696, 697, 698, 700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 713, 714, 715, 716, 717, 718, 719, 720, 721, 722, 723, 724, 500, 517, 534, 551, 570, 583, 596, 609, 628, 641, 654, 667, 686, 699, 712, 725, 726, 727, 460, 461, 728, 729, 730, 732, 733, 735, 736, 738, 739, 744, 745, 747, 748, 750, 751, 753, 754, 759, 760, 762, 763, 765, 766, 768, 769, 774, 775, 777, 778, 780, 781, 783, 784, 462, 18, 463, 731, 734, 737, 740, 741, 407, 743, 746, 749, 752, 755, 756, 423, 758, 761, 764, 767, 770, 771, 439, 773, 776, 779, 782, 785, 786, 742, 757, 772, 787, 788, 789]
791 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_16_8_4_4_16_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 2 */\n  int lidx1 = lid.y; /* 8 */\n  int alu0 = ((gidx0<<11)+(lidx1<<8));\n  int lidx0 = lid.x; /* 16 */\n  int alu1 = (lidx0<<2);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  *(buf0+8) = 0.0f;\n  *(buf0+9) = 0.0f;\n  *(buf0+10) = 0.0f;\n  *(buf0+11) = 0.0f;\n  *(buf0+12) = 0.0f;\n  *(buf0+13) = 0.0f;\n  *(buf0+14) = 0.0f;\n  *(buf0+15) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu18 = (alu0+(Lidx0<<2));\n    half4 val2 = (*((device half4*)((((device half*)(val0))+alu18))));\n    int alu19 = (alu1+(Lidx0<<8));\n    half4 val3 = (*((device half4*)((((device half*)(val1))+alu19))));\n    half4 val4 = (*((device half4*)((((device half*)(val1))+(alu19+64)))));\n    half4 val5 = (*((device half4*)((((device half*)(val1))+(alu19+128)))));\n    half4 val6 = (*((device half4*)((((device half*)(val1))+(alu19+192)))));\n    half4 val7 = (*((device half4*)((((device half*)(val0))+(alu18+64)))));\n    half4 val8 = (*((device half4*)((((device half*)(val0))+(alu18+128)))));\n    half4 val9 = (*((device half4*)((((device half*)(val0))+(alu18+192)))));\n    *(buf0+0) = ((*(buf0+0))+(((float)((val2.x*val3.x)))+((float)((val2.y*val4.x)))+((float)((val2.z*val5.x)))+((float)((val2.w*val6.x)))));\n    *(buf0+1) = ((*(buf0+1))+(((float)((val2.x*val3.y)))+((float)((val2.y*val4.y)))+((float)((val2.z*val5.y)))+((float)((val2.w*val6.y)))));\n    *(buf0+2) = ((*(buf0+2))+(((float)((val2.x*val3.z)))+((float)((val2.y*val4.z)))+((float)((val2.z*val5.z)))+((float)((val2.w*val6.z)))));\n    *(buf0+3) = ((*(buf0+3))+(((float)((val2.x*val3.w)))+((float)((val2.y*val4.w)))+((float)((val2.z*val5.w)))+((float)((val2.w*val6.w)))));\n    *(buf0+4) = ((*(buf0+4))+(((float)((val7.x*val3.x)))+((float)((val7.y*val4.x)))+((float)((val7.z*val5.x)))+((float)((val7.w*val6.x)))));\n    *(buf0+5) = ((*(buf0+5))+(((float)((val7.x*val3.y)))+((float)((val7.y*val4.y)))+((float)((val7.z*val5.y)))+((float)((val7.w*val6.y)))));\n    *(buf0+6) = ((*(buf0+6))+(((float)((val7.x*val3.z)))+((float)((val7.y*val4.z)))+((float)((val7.z*val5.z)))+((float)((val7.w*val6.z)))));\n    *(buf0+7) = ((*(buf0+7))+(((float)((val7.x*val3.w)))+((float)((val7.y*val4.w)))+((float)((val7.z*val5.w)))+((float)((val7.w*val6.w)))));\n    *(buf0+8) = ((*(buf0+8))+(((float)((val8.x*val3.x)))+((float)((val8.y*val4.x)))+((float)((val8.z*val5.x)))+((float)((val8.w*val6.x)))));\n    *(buf0+9) = ((*(buf0+9))+(((float)((val8.x*val3.y)))+((float)((val8.y*val4.y)))+((float)((val8.z*val5.y)))+((float)((val8.w*val6.y)))));\n    *(buf0+10) = ((*(buf0+10))+(((float)((val8.x*val3.z)))+((float)((val8.y*val4.z)))+((float)((val8.z*val5.z)))+((float)((val8.w*val6.z)))));\n    *(buf0+11) = ((*(buf0+11))+(((float)((val8.x*val3.w)))+((float)((val8.y*val4.w)))+((float)((val8.z*val5.w)))+((float)((val8.w*val6.w)))));\n    *(buf0+12) = ((*(buf0+12))+(((float)((val9.x*val3.x)))+((float)((val9.y*val4.x)))+((float)((val9.z*val5.x)))+((float)((val9.w*val6.x)))));\n    *(buf0+13) = ((*(buf0+13))+(((float)((val9.x*val3.y)))+((float)((val9.y*val4.y)))+((float)((val9.z*val5.y)))+((float)((val9.w*val6.y)))));\n    *(buf0+14) = ((*(buf0+14))+(((float)((val9.x*val3.z)))+((float)((val9.y*val4.z)))+((float)((val9.z*val5.z)))+((float)((val9.w*val6.z)))));\n    *(buf0+15) = ((*(buf0+15))+(((float)((val9.x*val3.w)))+((float)((val9.y*val4.w)))+((float)((val9.z*val5.w)))+((float)((val9.w*val6.w)))));\n  }\n  unsigned long val10 = (*(((device unsigned long*)(args_24))+0));\n  int alu37 = (alu0+alu1);\n  *((device half4*)((((device half*)(val10))+alu37))) = half4(((half)((*(buf0+0)))),((half)((*(buf0+1)))),((half)((*(buf0+2)))),((half)((*(buf0+3)))));\n  *((device half4*)((((device half*)(val10))+(alu37+64)))) = half4(((half)((*(buf0+4)))),((half)((*(buf0+5)))),((half)((*(buf0+6)))),((half)((*(buf0+7)))));\n  *((device half4*)((((device half*)(val10))+(alu37+128)))) = half4(((half)((*(buf0+8)))),((half)((*(buf0+9)))),((half)((*(buf0+10)))),((half)((*(buf0+11)))));\n  *((device half4*)((((device half*)(val10))+(alu37+192)))) = half4(((half)((*(buf0+12)))),((half)((*(buf0+13)))),((half)((*(buf0+14)))),((half)((*(buf0+15)))));\n}"
792 Ops.PROGRAM dtypes.void [789, 790, 791] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 8, 1), params=(%2, %86, %92), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
793 Ops.SINK dtypes.void [456, 792]

