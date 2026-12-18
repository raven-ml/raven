# tolk D89 golden=ff1848dd16b8088bcc2516dccb4b627c
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 6
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.SPECIAL dtypes.i32 [7] "gidx1"
13 Ops.CONST dtypes.weakint [] 10
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.SHL dtypes.i32 [12, 14]
16 Ops.ADD dtypes.i32 [11, 15]
17 Ops.SPECIAL dtypes.i32 [7] "gidx0"
18 Ops.SHL dtypes.i32 [17, 7]
19 Ops.CONST dtypes.weakint [] 15
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.AND dtypes.i32 [5, 20]
22 Ops.ADD dtypes.i32 [18, 21]
23 Ops.ADD dtypes.i32 [16, 22]
24 Ops.INDEX dtypes.f16 [2, 23]
25 Ops.CONST dtypes.weakint [] 8
26 Ops.BUFFER dtypes.f32 [25] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
27 Ops.AFTER dtypes.f32 [26, 12, 5, 17]
28 Ops.CONST dtypes.weakint [] 0
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [27, 29]
31 Ops.CONST dtypes.weakfloat [] 0.0
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.STORE dtypes.void [30, 32]
34 Ops.CONST dtypes.weakint [] 1
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.f32 [27, 35]
37 Ops.STORE dtypes.void [36, 32]
38 Ops.CONST dtypes.weakint [] 2
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [27, 39]
41 Ops.STORE dtypes.void [40, 32]
42 Ops.CONST dtypes.weakint [] 3
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.INDEX dtypes.f32 [27, 43]
45 Ops.STORE dtypes.void [44, 32]
46 Ops.INDEX dtypes.f32 [27, 7]
47 Ops.STORE dtypes.void [46, 32]
48 Ops.CONST dtypes.weakint [] 5
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.INDEX dtypes.f32 [27, 49]
51 Ops.STORE dtypes.void [50, 32]
52 Ops.INDEX dtypes.f32 [27, 10]
53 Ops.STORE dtypes.void [52, 32]
54 Ops.CONST dtypes.weakint [] 7
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.INDEX dtypes.f32 [27, 55]
57 Ops.STORE dtypes.void [56, 32]
58 Ops.RANGE dtypes.i32 [7] (AxisType.WEAK, 0)
59 Ops.AFTER dtypes.f32 [26, 33, 37, 41, 45, 47, 51, 53, 57, 58]
60 Ops.INDEX dtypes.f32 [59, 29]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
63 Ops.SHL dtypes.i32 [58, 7]
64 Ops.ADD dtypes.i32 [16, 63]
65 Ops.SHRINK dtypes.f16 [62, 64, 7]
66 Ops.LOAD dtypes.f16 [65]
67 Ops.INDEX dtypes.f16 [66, 29]
68 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
69 Ops.SHL dtypes.i32 [58, 14]
70 Ops.ADD dtypes.i32 [22, 69]
71 Ops.INDEX dtypes.f16 [68, 70]
72 Ops.LOAD dtypes.f16 [71]
73 Ops.MUL dtypes.f16 [67, 72]
74 Ops.CAST dtypes.f32 [73] dtypes.f32
75 Ops.INDEX dtypes.f16 [66, 35]
76 Ops.CONST dtypes.weakint [] 64
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.ADD dtypes.i32 [70, 77]
79 Ops.INDEX dtypes.f16 [68, 78]
80 Ops.LOAD dtypes.f16 [79]
81 Ops.MUL dtypes.f16 [75, 80]
82 Ops.CAST dtypes.f32 [81] dtypes.f32
83 Ops.ADD dtypes.f32 [74, 82]
84 Ops.INDEX dtypes.f16 [66, 39]
85 Ops.CONST dtypes.weakint [] 128
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.ADD dtypes.i32 [70, 86]
88 Ops.INDEX dtypes.f16 [68, 87]
89 Ops.LOAD dtypes.f16 [88]
90 Ops.MUL dtypes.f16 [84, 89]
91 Ops.CAST dtypes.f32 [90] dtypes.f32
92 Ops.ADD dtypes.f32 [83, 91]
93 Ops.INDEX dtypes.f16 [66, 43]
94 Ops.CONST dtypes.weakint [] 192
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.ADD dtypes.i32 [70, 95]
97 Ops.INDEX dtypes.f16 [68, 96]
98 Ops.LOAD dtypes.f16 [97]
99 Ops.MUL dtypes.f16 [93, 98]
100 Ops.CAST dtypes.f32 [99] dtypes.f32
101 Ops.ADD dtypes.f32 [92, 100]
102 Ops.ADD dtypes.i32 [64, 7]
103 Ops.SHRINK dtypes.f16 [62, 102, 7]
104 Ops.LOAD dtypes.f16 [103]
105 Ops.INDEX dtypes.f16 [104, 29]
106 Ops.CONST dtypes.weakint [] 256
107 Ops.CAST dtypes.i32 [106] dtypes.i32
108 Ops.ADD dtypes.i32 [70, 107]
109 Ops.INDEX dtypes.f16 [68, 108]
110 Ops.LOAD dtypes.f16 [109]
111 Ops.MUL dtypes.f16 [105, 110]
112 Ops.CAST dtypes.f32 [111] dtypes.f32
113 Ops.ADD dtypes.f32 [101, 112]
114 Ops.INDEX dtypes.f16 [104, 35]
115 Ops.CONST dtypes.weakint [] 320
116 Ops.CAST dtypes.i32 [115] dtypes.i32
117 Ops.ADD dtypes.i32 [70, 116]
118 Ops.INDEX dtypes.f16 [68, 117]
119 Ops.LOAD dtypes.f16 [118]
120 Ops.MUL dtypes.f16 [114, 119]
121 Ops.CAST dtypes.f32 [120] dtypes.f32
122 Ops.ADD dtypes.f32 [113, 121]
123 Ops.INDEX dtypes.f16 [104, 39]
124 Ops.CONST dtypes.weakint [] 384
125 Ops.CAST dtypes.i32 [124] dtypes.i32
126 Ops.ADD dtypes.i32 [70, 125]
127 Ops.INDEX dtypes.f16 [68, 126]
128 Ops.LOAD dtypes.f16 [127]
129 Ops.MUL dtypes.f16 [123, 128]
130 Ops.CAST dtypes.f32 [129] dtypes.f32
131 Ops.ADD dtypes.f32 [122, 130]
132 Ops.INDEX dtypes.f16 [104, 43]
133 Ops.CONST dtypes.weakint [] 448
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.ADD dtypes.i32 [70, 134]
136 Ops.INDEX dtypes.f16 [68, 135]
137 Ops.LOAD dtypes.f16 [136]
138 Ops.MUL dtypes.f16 [132, 137]
139 Ops.CAST dtypes.f32 [138] dtypes.f32
140 Ops.ADD dtypes.f32 [131, 139]
141 Ops.CAST dtypes.i32 [25] dtypes.i32
142 Ops.ADD dtypes.i32 [64, 141]
143 Ops.SHRINK dtypes.f16 [62, 142, 7]
144 Ops.LOAD dtypes.f16 [143]
145 Ops.INDEX dtypes.f16 [144, 29]
146 Ops.CONST dtypes.weakint [] 512
147 Ops.CAST dtypes.i32 [146] dtypes.i32
148 Ops.ADD dtypes.i32 [70, 147]
149 Ops.INDEX dtypes.f16 [68, 148]
150 Ops.LOAD dtypes.f16 [149]
151 Ops.MUL dtypes.f16 [145, 150]
152 Ops.CAST dtypes.f32 [151] dtypes.f32
153 Ops.ADD dtypes.f32 [140, 152]
154 Ops.INDEX dtypes.f16 [144, 35]
155 Ops.CONST dtypes.weakint [] 576
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [70, 156]
158 Ops.INDEX dtypes.f16 [68, 157]
159 Ops.LOAD dtypes.f16 [158]
160 Ops.MUL dtypes.f16 [154, 159]
161 Ops.CAST dtypes.f32 [160] dtypes.f32
162 Ops.ADD dtypes.f32 [153, 161]
163 Ops.INDEX dtypes.f16 [144, 39]
164 Ops.CONST dtypes.weakint [] 640
165 Ops.CAST dtypes.i32 [164] dtypes.i32
166 Ops.ADD dtypes.i32 [70, 165]
167 Ops.INDEX dtypes.f16 [68, 166]
168 Ops.LOAD dtypes.f16 [167]
169 Ops.MUL dtypes.f16 [163, 168]
170 Ops.CAST dtypes.f32 [169] dtypes.f32
171 Ops.ADD dtypes.f32 [162, 170]
172 Ops.INDEX dtypes.f16 [144, 43]
173 Ops.CONST dtypes.weakint [] 704
174 Ops.CAST dtypes.i32 [173] dtypes.i32
175 Ops.ADD dtypes.i32 [70, 174]
176 Ops.INDEX dtypes.f16 [68, 175]
177 Ops.LOAD dtypes.f16 [176]
178 Ops.MUL dtypes.f16 [172, 177]
179 Ops.CAST dtypes.f32 [178] dtypes.f32
180 Ops.ADD dtypes.f32 [171, 179]
181 Ops.CONST dtypes.weakint [] 12
182 Ops.CAST dtypes.i32 [181] dtypes.i32
183 Ops.ADD dtypes.i32 [64, 182]
184 Ops.SHRINK dtypes.f16 [62, 183, 7]
185 Ops.LOAD dtypes.f16 [184]
186 Ops.INDEX dtypes.f16 [185, 29]
187 Ops.CONST dtypes.weakint [] 768
188 Ops.CAST dtypes.i32 [187] dtypes.i32
189 Ops.ADD dtypes.i32 [70, 188]
190 Ops.INDEX dtypes.f16 [68, 189]
191 Ops.LOAD dtypes.f16 [190]
192 Ops.MUL dtypes.f16 [186, 191]
193 Ops.CAST dtypes.f32 [192] dtypes.f32
194 Ops.ADD dtypes.f32 [180, 193]
195 Ops.INDEX dtypes.f16 [185, 35]
196 Ops.CONST dtypes.weakint [] 832
197 Ops.CAST dtypes.i32 [196] dtypes.i32
198 Ops.ADD dtypes.i32 [70, 197]
199 Ops.INDEX dtypes.f16 [68, 198]
200 Ops.LOAD dtypes.f16 [199]
201 Ops.MUL dtypes.f16 [195, 200]
202 Ops.CAST dtypes.f32 [201] dtypes.f32
203 Ops.ADD dtypes.f32 [194, 202]
204 Ops.INDEX dtypes.f16 [185, 39]
205 Ops.CONST dtypes.weakint [] 896
206 Ops.CAST dtypes.i32 [205] dtypes.i32
207 Ops.ADD dtypes.i32 [70, 206]
208 Ops.INDEX dtypes.f16 [68, 207]
209 Ops.LOAD dtypes.f16 [208]
210 Ops.MUL dtypes.f16 [204, 209]
211 Ops.CAST dtypes.f32 [210] dtypes.f32
212 Ops.ADD dtypes.f32 [203, 211]
213 Ops.INDEX dtypes.f16 [185, 43]
214 Ops.CONST dtypes.weakint [] 960
215 Ops.CAST dtypes.i32 [214] dtypes.i32
216 Ops.ADD dtypes.i32 [70, 215]
217 Ops.INDEX dtypes.f16 [68, 216]
218 Ops.LOAD dtypes.f16 [217]
219 Ops.MUL dtypes.f16 [213, 218]
220 Ops.CAST dtypes.f32 [219] dtypes.f32
221 Ops.ADD dtypes.f32 [212, 220]
222 Ops.ADD dtypes.f32 [61, 221]
223 Ops.STORE dtypes.void [60, 222]
224 Ops.INDEX dtypes.f32 [59, 35]
225 Ops.LOAD dtypes.f32 [224]
226 Ops.ADD dtypes.i32 [64, 86]
227 Ops.SHRINK dtypes.f16 [62, 226, 7]
228 Ops.LOAD dtypes.f16 [227]
229 Ops.INDEX dtypes.f16 [228, 29]
230 Ops.MUL dtypes.f16 [229, 72]
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.INDEX dtypes.f16 [228, 35]
233 Ops.MUL dtypes.f16 [232, 80]
234 Ops.CAST dtypes.f32 [233] dtypes.f32
235 Ops.ADD dtypes.f32 [231, 234]
236 Ops.INDEX dtypes.f16 [228, 39]
237 Ops.MUL dtypes.f16 [236, 89]
238 Ops.CAST dtypes.f32 [237] dtypes.f32
239 Ops.ADD dtypes.f32 [235, 238]
240 Ops.INDEX dtypes.f16 [228, 43]
241 Ops.MUL dtypes.f16 [240, 98]
242 Ops.CAST dtypes.f32 [241] dtypes.f32
243 Ops.ADD dtypes.f32 [239, 242]
244 Ops.CONST dtypes.weakint [] 132
245 Ops.CAST dtypes.i32 [244] dtypes.i32
246 Ops.ADD dtypes.i32 [64, 245]
247 Ops.SHRINK dtypes.f16 [62, 246, 7]
248 Ops.LOAD dtypes.f16 [247]
249 Ops.INDEX dtypes.f16 [248, 29]
250 Ops.MUL dtypes.f16 [249, 110]
251 Ops.CAST dtypes.f32 [250] dtypes.f32
252 Ops.ADD dtypes.f32 [243, 251]
253 Ops.INDEX dtypes.f16 [248, 35]
254 Ops.MUL dtypes.f16 [253, 119]
255 Ops.CAST dtypes.f32 [254] dtypes.f32
256 Ops.ADD dtypes.f32 [252, 255]
257 Ops.INDEX dtypes.f16 [248, 39]
258 Ops.MUL dtypes.f16 [257, 128]
259 Ops.CAST dtypes.f32 [258] dtypes.f32
260 Ops.ADD dtypes.f32 [256, 259]
261 Ops.INDEX dtypes.f16 [248, 43]
262 Ops.MUL dtypes.f16 [261, 137]
263 Ops.CAST dtypes.f32 [262] dtypes.f32
264 Ops.ADD dtypes.f32 [260, 263]
265 Ops.CONST dtypes.weakint [] 136
266 Ops.CAST dtypes.i32 [265] dtypes.i32
267 Ops.ADD dtypes.i32 [64, 266]
268 Ops.SHRINK dtypes.f16 [62, 267, 7]
269 Ops.LOAD dtypes.f16 [268]
270 Ops.INDEX dtypes.f16 [269, 29]
271 Ops.MUL dtypes.f16 [270, 150]
272 Ops.CAST dtypes.f32 [271] dtypes.f32
273 Ops.ADD dtypes.f32 [264, 272]
274 Ops.INDEX dtypes.f16 [269, 35]
275 Ops.MUL dtypes.f16 [274, 159]
276 Ops.CAST dtypes.f32 [275] dtypes.f32
277 Ops.ADD dtypes.f32 [273, 276]
278 Ops.INDEX dtypes.f16 [269, 39]
279 Ops.MUL dtypes.f16 [278, 168]
280 Ops.CAST dtypes.f32 [279] dtypes.f32
281 Ops.ADD dtypes.f32 [277, 280]
282 Ops.INDEX dtypes.f16 [269, 43]
283 Ops.MUL dtypes.f16 [282, 177]
284 Ops.CAST dtypes.f32 [283] dtypes.f32
285 Ops.ADD dtypes.f32 [281, 284]
286 Ops.CONST dtypes.weakint [] 140
287 Ops.CAST dtypes.i32 [286] dtypes.i32
288 Ops.ADD dtypes.i32 [64, 287]
289 Ops.SHRINK dtypes.f16 [62, 288, 7]
290 Ops.LOAD dtypes.f16 [289]
291 Ops.INDEX dtypes.f16 [290, 29]
292 Ops.MUL dtypes.f16 [291, 191]
293 Ops.CAST dtypes.f32 [292] dtypes.f32
294 Ops.ADD dtypes.f32 [285, 293]
295 Ops.INDEX dtypes.f16 [290, 35]
296 Ops.MUL dtypes.f16 [295, 200]
297 Ops.CAST dtypes.f32 [296] dtypes.f32
298 Ops.ADD dtypes.f32 [294, 297]
299 Ops.INDEX dtypes.f16 [290, 39]
300 Ops.MUL dtypes.f16 [299, 209]
301 Ops.CAST dtypes.f32 [300] dtypes.f32
302 Ops.ADD dtypes.f32 [298, 301]
303 Ops.INDEX dtypes.f16 [290, 43]
304 Ops.MUL dtypes.f16 [303, 218]
305 Ops.CAST dtypes.f32 [304] dtypes.f32
306 Ops.ADD dtypes.f32 [302, 305]
307 Ops.ADD dtypes.f32 [225, 306]
308 Ops.STORE dtypes.void [224, 307]
309 Ops.INDEX dtypes.f32 [59, 39]
310 Ops.LOAD dtypes.f32 [309]
311 Ops.ADD dtypes.i32 [64, 107]
312 Ops.SHRINK dtypes.f16 [62, 311, 7]
313 Ops.LOAD dtypes.f16 [312]
314 Ops.INDEX dtypes.f16 [313, 29]
315 Ops.MUL dtypes.f16 [314, 72]
316 Ops.CAST dtypes.f32 [315] dtypes.f32
317 Ops.INDEX dtypes.f16 [313, 35]
318 Ops.MUL dtypes.f16 [317, 80]
319 Ops.CAST dtypes.f32 [318] dtypes.f32
320 Ops.ADD dtypes.f32 [316, 319]
321 Ops.INDEX dtypes.f16 [313, 39]
322 Ops.MUL dtypes.f16 [321, 89]
323 Ops.CAST dtypes.f32 [322] dtypes.f32
324 Ops.ADD dtypes.f32 [320, 323]
325 Ops.INDEX dtypes.f16 [313, 43]
326 Ops.MUL dtypes.f16 [325, 98]
327 Ops.CAST dtypes.f32 [326] dtypes.f32
328 Ops.ADD dtypes.f32 [324, 327]
329 Ops.CONST dtypes.weakint [] 260
330 Ops.CAST dtypes.i32 [329] dtypes.i32
331 Ops.ADD dtypes.i32 [64, 330]
332 Ops.SHRINK dtypes.f16 [62, 331, 7]
333 Ops.LOAD dtypes.f16 [332]
334 Ops.INDEX dtypes.f16 [333, 29]
335 Ops.MUL dtypes.f16 [334, 110]
336 Ops.CAST dtypes.f32 [335] dtypes.f32
337 Ops.ADD dtypes.f32 [328, 336]
338 Ops.INDEX dtypes.f16 [333, 35]
339 Ops.MUL dtypes.f16 [338, 119]
340 Ops.CAST dtypes.f32 [339] dtypes.f32
341 Ops.ADD dtypes.f32 [337, 340]
342 Ops.INDEX dtypes.f16 [333, 39]
343 Ops.MUL dtypes.f16 [342, 128]
344 Ops.CAST dtypes.f32 [343] dtypes.f32
345 Ops.ADD dtypes.f32 [341, 344]
346 Ops.INDEX dtypes.f16 [333, 43]
347 Ops.MUL dtypes.f16 [346, 137]
348 Ops.CAST dtypes.f32 [347] dtypes.f32
349 Ops.ADD dtypes.f32 [345, 348]
350 Ops.CONST dtypes.weakint [] 264
351 Ops.CAST dtypes.i32 [350] dtypes.i32
352 Ops.ADD dtypes.i32 [64, 351]
353 Ops.SHRINK dtypes.f16 [62, 352, 7]
354 Ops.LOAD dtypes.f16 [353]
355 Ops.INDEX dtypes.f16 [354, 29]
356 Ops.MUL dtypes.f16 [355, 150]
357 Ops.CAST dtypes.f32 [356] dtypes.f32
358 Ops.ADD dtypes.f32 [349, 357]
359 Ops.INDEX dtypes.f16 [354, 35]
360 Ops.MUL dtypes.f16 [359, 159]
361 Ops.CAST dtypes.f32 [360] dtypes.f32
362 Ops.ADD dtypes.f32 [358, 361]
363 Ops.INDEX dtypes.f16 [354, 39]
364 Ops.MUL dtypes.f16 [363, 168]
365 Ops.CAST dtypes.f32 [364] dtypes.f32
366 Ops.ADD dtypes.f32 [362, 365]
367 Ops.INDEX dtypes.f16 [354, 43]
368 Ops.MUL dtypes.f16 [367, 177]
369 Ops.CAST dtypes.f32 [368] dtypes.f32
370 Ops.ADD dtypes.f32 [366, 369]
371 Ops.CONST dtypes.weakint [] 268
372 Ops.CAST dtypes.i32 [371] dtypes.i32
373 Ops.ADD dtypes.i32 [64, 372]
374 Ops.SHRINK dtypes.f16 [62, 373, 7]
375 Ops.LOAD dtypes.f16 [374]
376 Ops.INDEX dtypes.f16 [375, 29]
377 Ops.MUL dtypes.f16 [376, 191]
378 Ops.CAST dtypes.f32 [377] dtypes.f32
379 Ops.ADD dtypes.f32 [370, 378]
380 Ops.INDEX dtypes.f16 [375, 35]
381 Ops.MUL dtypes.f16 [380, 200]
382 Ops.CAST dtypes.f32 [381] dtypes.f32
383 Ops.ADD dtypes.f32 [379, 382]
384 Ops.INDEX dtypes.f16 [375, 39]
385 Ops.MUL dtypes.f16 [384, 209]
386 Ops.CAST dtypes.f32 [385] dtypes.f32
387 Ops.ADD dtypes.f32 [383, 386]
388 Ops.INDEX dtypes.f16 [375, 43]
389 Ops.MUL dtypes.f16 [388, 218]
390 Ops.CAST dtypes.f32 [389] dtypes.f32
391 Ops.ADD dtypes.f32 [387, 390]
392 Ops.ADD dtypes.f32 [310, 391]
393 Ops.STORE dtypes.void [309, 392]
394 Ops.INDEX dtypes.f32 [59, 43]
395 Ops.LOAD dtypes.f32 [394]
396 Ops.ADD dtypes.i32 [64, 125]
397 Ops.SHRINK dtypes.f16 [62, 396, 7]
398 Ops.LOAD dtypes.f16 [397]
399 Ops.INDEX dtypes.f16 [398, 29]
400 Ops.MUL dtypes.f16 [399, 72]
401 Ops.CAST dtypes.f32 [400] dtypes.f32
402 Ops.INDEX dtypes.f16 [398, 35]
403 Ops.MUL dtypes.f16 [402, 80]
404 Ops.CAST dtypes.f32 [403] dtypes.f32
405 Ops.ADD dtypes.f32 [401, 404]
406 Ops.INDEX dtypes.f16 [398, 39]
407 Ops.MUL dtypes.f16 [406, 89]
408 Ops.CAST dtypes.f32 [407] dtypes.f32
409 Ops.ADD dtypes.f32 [405, 408]
410 Ops.INDEX dtypes.f16 [398, 43]
411 Ops.MUL dtypes.f16 [410, 98]
412 Ops.CAST dtypes.f32 [411] dtypes.f32
413 Ops.ADD dtypes.f32 [409, 412]
414 Ops.CONST dtypes.weakint [] 388
415 Ops.CAST dtypes.i32 [414] dtypes.i32
416 Ops.ADD dtypes.i32 [64, 415]
417 Ops.SHRINK dtypes.f16 [62, 416, 7]
418 Ops.LOAD dtypes.f16 [417]
419 Ops.INDEX dtypes.f16 [418, 29]
420 Ops.MUL dtypes.f16 [419, 110]
421 Ops.CAST dtypes.f32 [420] dtypes.f32
422 Ops.ADD dtypes.f32 [413, 421]
423 Ops.INDEX dtypes.f16 [418, 35]
424 Ops.MUL dtypes.f16 [423, 119]
425 Ops.CAST dtypes.f32 [424] dtypes.f32
426 Ops.ADD dtypes.f32 [422, 425]
427 Ops.INDEX dtypes.f16 [418, 39]
428 Ops.MUL dtypes.f16 [427, 128]
429 Ops.CAST dtypes.f32 [428] dtypes.f32
430 Ops.ADD dtypes.f32 [426, 429]
431 Ops.INDEX dtypes.f16 [418, 43]
432 Ops.MUL dtypes.f16 [431, 137]
433 Ops.CAST dtypes.f32 [432] dtypes.f32
434 Ops.ADD dtypes.f32 [430, 433]
435 Ops.CONST dtypes.weakint [] 392
436 Ops.CAST dtypes.i32 [435] dtypes.i32
437 Ops.ADD dtypes.i32 [64, 436]
438 Ops.SHRINK dtypes.f16 [62, 437, 7]
439 Ops.LOAD dtypes.f16 [438]
440 Ops.INDEX dtypes.f16 [439, 29]
441 Ops.MUL dtypes.f16 [440, 150]
442 Ops.CAST dtypes.f32 [441] dtypes.f32
443 Ops.ADD dtypes.f32 [434, 442]
444 Ops.INDEX dtypes.f16 [439, 35]
445 Ops.MUL dtypes.f16 [444, 159]
446 Ops.CAST dtypes.f32 [445] dtypes.f32
447 Ops.ADD dtypes.f32 [443, 446]
448 Ops.INDEX dtypes.f16 [439, 39]
449 Ops.MUL dtypes.f16 [448, 168]
450 Ops.CAST dtypes.f32 [449] dtypes.f32
451 Ops.ADD dtypes.f32 [447, 450]
452 Ops.INDEX dtypes.f16 [439, 43]
453 Ops.MUL dtypes.f16 [452, 177]
454 Ops.CAST dtypes.f32 [453] dtypes.f32
455 Ops.ADD dtypes.f32 [451, 454]
456 Ops.CONST dtypes.weakint [] 396
457 Ops.CAST dtypes.i32 [456] dtypes.i32
458 Ops.ADD dtypes.i32 [64, 457]
459 Ops.SHRINK dtypes.f16 [62, 458, 7]
460 Ops.LOAD dtypes.f16 [459]
461 Ops.INDEX dtypes.f16 [460, 29]
462 Ops.MUL dtypes.f16 [461, 191]
463 Ops.CAST dtypes.f32 [462] dtypes.f32
464 Ops.ADD dtypes.f32 [455, 463]
465 Ops.INDEX dtypes.f16 [460, 35]
466 Ops.MUL dtypes.f16 [465, 200]
467 Ops.CAST dtypes.f32 [466] dtypes.f32
468 Ops.ADD dtypes.f32 [464, 467]
469 Ops.INDEX dtypes.f16 [460, 39]
470 Ops.MUL dtypes.f16 [469, 209]
471 Ops.CAST dtypes.f32 [470] dtypes.f32
472 Ops.ADD dtypes.f32 [468, 471]
473 Ops.INDEX dtypes.f16 [460, 43]
474 Ops.MUL dtypes.f16 [473, 218]
475 Ops.CAST dtypes.f32 [474] dtypes.f32
476 Ops.ADD dtypes.f32 [472, 475]
477 Ops.ADD dtypes.f32 [395, 476]
478 Ops.STORE dtypes.void [394, 477]
479 Ops.INDEX dtypes.f32 [59, 7]
480 Ops.LOAD dtypes.f32 [479]
481 Ops.ADD dtypes.i32 [64, 147]
482 Ops.SHRINK dtypes.f16 [62, 481, 7]
483 Ops.LOAD dtypes.f16 [482]
484 Ops.INDEX dtypes.f16 [483, 29]
485 Ops.MUL dtypes.f16 [484, 72]
486 Ops.CAST dtypes.f32 [485] dtypes.f32
487 Ops.INDEX dtypes.f16 [483, 35]
488 Ops.MUL dtypes.f16 [487, 80]
489 Ops.CAST dtypes.f32 [488] dtypes.f32
490 Ops.ADD dtypes.f32 [486, 489]
491 Ops.INDEX dtypes.f16 [483, 39]
492 Ops.MUL dtypes.f16 [491, 89]
493 Ops.CAST dtypes.f32 [492] dtypes.f32
494 Ops.ADD dtypes.f32 [490, 493]
495 Ops.INDEX dtypes.f16 [483, 43]
496 Ops.MUL dtypes.f16 [495, 98]
497 Ops.CAST dtypes.f32 [496] dtypes.f32
498 Ops.ADD dtypes.f32 [494, 497]
499 Ops.CONST dtypes.weakint [] 516
500 Ops.CAST dtypes.i32 [499] dtypes.i32
501 Ops.ADD dtypes.i32 [64, 500]
502 Ops.SHRINK dtypes.f16 [62, 501, 7]
503 Ops.LOAD dtypes.f16 [502]
504 Ops.INDEX dtypes.f16 [503, 29]
505 Ops.MUL dtypes.f16 [504, 110]
506 Ops.CAST dtypes.f32 [505] dtypes.f32
507 Ops.ADD dtypes.f32 [498, 506]
508 Ops.INDEX dtypes.f16 [503, 35]
509 Ops.MUL dtypes.f16 [508, 119]
510 Ops.CAST dtypes.f32 [509] dtypes.f32
511 Ops.ADD dtypes.f32 [507, 510]
512 Ops.INDEX dtypes.f16 [503, 39]
513 Ops.MUL dtypes.f16 [512, 128]
514 Ops.CAST dtypes.f32 [513] dtypes.f32
515 Ops.ADD dtypes.f32 [511, 514]
516 Ops.INDEX dtypes.f16 [503, 43]
517 Ops.MUL dtypes.f16 [516, 137]
518 Ops.CAST dtypes.f32 [517] dtypes.f32
519 Ops.ADD dtypes.f32 [515, 518]
520 Ops.CONST dtypes.weakint [] 520
521 Ops.CAST dtypes.i32 [520] dtypes.i32
522 Ops.ADD dtypes.i32 [64, 521]
523 Ops.SHRINK dtypes.f16 [62, 522, 7]
524 Ops.LOAD dtypes.f16 [523]
525 Ops.INDEX dtypes.f16 [524, 29]
526 Ops.MUL dtypes.f16 [525, 150]
527 Ops.CAST dtypes.f32 [526] dtypes.f32
528 Ops.ADD dtypes.f32 [519, 527]
529 Ops.INDEX dtypes.f16 [524, 35]
530 Ops.MUL dtypes.f16 [529, 159]
531 Ops.CAST dtypes.f32 [530] dtypes.f32
532 Ops.ADD dtypes.f32 [528, 531]
533 Ops.INDEX dtypes.f16 [524, 39]
534 Ops.MUL dtypes.f16 [533, 168]
535 Ops.CAST dtypes.f32 [534] dtypes.f32
536 Ops.ADD dtypes.f32 [532, 535]
537 Ops.INDEX dtypes.f16 [524, 43]
538 Ops.MUL dtypes.f16 [537, 177]
539 Ops.CAST dtypes.f32 [538] dtypes.f32
540 Ops.ADD dtypes.f32 [536, 539]
541 Ops.CONST dtypes.weakint [] 524
542 Ops.CAST dtypes.i32 [541] dtypes.i32
543 Ops.ADD dtypes.i32 [64, 542]
544 Ops.SHRINK dtypes.f16 [62, 543, 7]
545 Ops.LOAD dtypes.f16 [544]
546 Ops.INDEX dtypes.f16 [545, 29]
547 Ops.MUL dtypes.f16 [546, 191]
548 Ops.CAST dtypes.f32 [547] dtypes.f32
549 Ops.ADD dtypes.f32 [540, 548]
550 Ops.INDEX dtypes.f16 [545, 35]
551 Ops.MUL dtypes.f16 [550, 200]
552 Ops.CAST dtypes.f32 [551] dtypes.f32
553 Ops.ADD dtypes.f32 [549, 552]
554 Ops.INDEX dtypes.f16 [545, 39]
555 Ops.MUL dtypes.f16 [554, 209]
556 Ops.CAST dtypes.f32 [555] dtypes.f32
557 Ops.ADD dtypes.f32 [553, 556]
558 Ops.INDEX dtypes.f16 [545, 43]
559 Ops.MUL dtypes.f16 [558, 218]
560 Ops.CAST dtypes.f32 [559] dtypes.f32
561 Ops.ADD dtypes.f32 [557, 560]
562 Ops.ADD dtypes.f32 [480, 561]
563 Ops.STORE dtypes.void [479, 562]
564 Ops.INDEX dtypes.f32 [59, 49]
565 Ops.LOAD dtypes.f32 [564]
566 Ops.ADD dtypes.i32 [64, 165]
567 Ops.SHRINK dtypes.f16 [62, 566, 7]
568 Ops.LOAD dtypes.f16 [567]
569 Ops.INDEX dtypes.f16 [568, 29]
570 Ops.MUL dtypes.f16 [569, 72]
571 Ops.CAST dtypes.f32 [570] dtypes.f32
572 Ops.INDEX dtypes.f16 [568, 35]
573 Ops.MUL dtypes.f16 [572, 80]
574 Ops.CAST dtypes.f32 [573] dtypes.f32
575 Ops.ADD dtypes.f32 [571, 574]
576 Ops.INDEX dtypes.f16 [568, 39]
577 Ops.MUL dtypes.f16 [576, 89]
578 Ops.CAST dtypes.f32 [577] dtypes.f32
579 Ops.ADD dtypes.f32 [575, 578]
580 Ops.INDEX dtypes.f16 [568, 43]
581 Ops.MUL dtypes.f16 [580, 98]
582 Ops.CAST dtypes.f32 [581] dtypes.f32
583 Ops.ADD dtypes.f32 [579, 582]
584 Ops.CONST dtypes.weakint [] 644
585 Ops.CAST dtypes.i32 [584] dtypes.i32
586 Ops.ADD dtypes.i32 [64, 585]
587 Ops.SHRINK dtypes.f16 [62, 586, 7]
588 Ops.LOAD dtypes.f16 [587]
589 Ops.INDEX dtypes.f16 [588, 29]
590 Ops.MUL dtypes.f16 [589, 110]
591 Ops.CAST dtypes.f32 [590] dtypes.f32
592 Ops.ADD dtypes.f32 [583, 591]
593 Ops.INDEX dtypes.f16 [588, 35]
594 Ops.MUL dtypes.f16 [593, 119]
595 Ops.CAST dtypes.f32 [594] dtypes.f32
596 Ops.ADD dtypes.f32 [592, 595]
597 Ops.INDEX dtypes.f16 [588, 39]
598 Ops.MUL dtypes.f16 [597, 128]
599 Ops.CAST dtypes.f32 [598] dtypes.f32
600 Ops.ADD dtypes.f32 [596, 599]
601 Ops.INDEX dtypes.f16 [588, 43]
602 Ops.MUL dtypes.f16 [601, 137]
603 Ops.CAST dtypes.f32 [602] dtypes.f32
604 Ops.ADD dtypes.f32 [600, 603]
605 Ops.CONST dtypes.weakint [] 648
606 Ops.CAST dtypes.i32 [605] dtypes.i32
607 Ops.ADD dtypes.i32 [64, 606]
608 Ops.SHRINK dtypes.f16 [62, 607, 7]
609 Ops.LOAD dtypes.f16 [608]
610 Ops.INDEX dtypes.f16 [609, 29]
611 Ops.MUL dtypes.f16 [610, 150]
612 Ops.CAST dtypes.f32 [611] dtypes.f32
613 Ops.ADD dtypes.f32 [604, 612]
614 Ops.INDEX dtypes.f16 [609, 35]
615 Ops.MUL dtypes.f16 [614, 159]
616 Ops.CAST dtypes.f32 [615] dtypes.f32
617 Ops.ADD dtypes.f32 [613, 616]
618 Ops.INDEX dtypes.f16 [609, 39]
619 Ops.MUL dtypes.f16 [618, 168]
620 Ops.CAST dtypes.f32 [619] dtypes.f32
621 Ops.ADD dtypes.f32 [617, 620]
622 Ops.INDEX dtypes.f16 [609, 43]
623 Ops.MUL dtypes.f16 [622, 177]
624 Ops.CAST dtypes.f32 [623] dtypes.f32
625 Ops.ADD dtypes.f32 [621, 624]
626 Ops.CONST dtypes.weakint [] 652
627 Ops.CAST dtypes.i32 [626] dtypes.i32
628 Ops.ADD dtypes.i32 [64, 627]
629 Ops.SHRINK dtypes.f16 [62, 628, 7]
630 Ops.LOAD dtypes.f16 [629]
631 Ops.INDEX dtypes.f16 [630, 29]
632 Ops.MUL dtypes.f16 [631, 191]
633 Ops.CAST dtypes.f32 [632] dtypes.f32
634 Ops.ADD dtypes.f32 [625, 633]
635 Ops.INDEX dtypes.f16 [630, 35]
636 Ops.MUL dtypes.f16 [635, 200]
637 Ops.CAST dtypes.f32 [636] dtypes.f32
638 Ops.ADD dtypes.f32 [634, 637]
639 Ops.INDEX dtypes.f16 [630, 39]
640 Ops.MUL dtypes.f16 [639, 209]
641 Ops.CAST dtypes.f32 [640] dtypes.f32
642 Ops.ADD dtypes.f32 [638, 641]
643 Ops.INDEX dtypes.f16 [630, 43]
644 Ops.MUL dtypes.f16 [643, 218]
645 Ops.CAST dtypes.f32 [644] dtypes.f32
646 Ops.ADD dtypes.f32 [642, 645]
647 Ops.ADD dtypes.f32 [565, 646]
648 Ops.STORE dtypes.void [564, 647]
649 Ops.INDEX dtypes.f32 [59, 10]
650 Ops.LOAD dtypes.f32 [649]
651 Ops.ADD dtypes.i32 [64, 188]
652 Ops.SHRINK dtypes.f16 [62, 651, 7]
653 Ops.LOAD dtypes.f16 [652]
654 Ops.INDEX dtypes.f16 [653, 29]
655 Ops.MUL dtypes.f16 [654, 72]
656 Ops.CAST dtypes.f32 [655] dtypes.f32
657 Ops.INDEX dtypes.f16 [653, 35]
658 Ops.MUL dtypes.f16 [657, 80]
659 Ops.CAST dtypes.f32 [658] dtypes.f32
660 Ops.ADD dtypes.f32 [656, 659]
661 Ops.INDEX dtypes.f16 [653, 39]
662 Ops.MUL dtypes.f16 [661, 89]
663 Ops.CAST dtypes.f32 [662] dtypes.f32
664 Ops.ADD dtypes.f32 [660, 663]
665 Ops.INDEX dtypes.f16 [653, 43]
666 Ops.MUL dtypes.f16 [665, 98]
667 Ops.CAST dtypes.f32 [666] dtypes.f32
668 Ops.ADD dtypes.f32 [664, 667]
669 Ops.CONST dtypes.weakint [] 772
670 Ops.CAST dtypes.i32 [669] dtypes.i32
671 Ops.ADD dtypes.i32 [64, 670]
672 Ops.SHRINK dtypes.f16 [62, 671, 7]
673 Ops.LOAD dtypes.f16 [672]
674 Ops.INDEX dtypes.f16 [673, 29]
675 Ops.MUL dtypes.f16 [674, 110]
676 Ops.CAST dtypes.f32 [675] dtypes.f32
677 Ops.ADD dtypes.f32 [668, 676]
678 Ops.INDEX dtypes.f16 [673, 35]
679 Ops.MUL dtypes.f16 [678, 119]
680 Ops.CAST dtypes.f32 [679] dtypes.f32
681 Ops.ADD dtypes.f32 [677, 680]
682 Ops.INDEX dtypes.f16 [673, 39]
683 Ops.MUL dtypes.f16 [682, 128]
684 Ops.CAST dtypes.f32 [683] dtypes.f32
685 Ops.ADD dtypes.f32 [681, 684]
686 Ops.INDEX dtypes.f16 [673, 43]
687 Ops.MUL dtypes.f16 [686, 137]
688 Ops.CAST dtypes.f32 [687] dtypes.f32
689 Ops.ADD dtypes.f32 [685, 688]
690 Ops.CONST dtypes.weakint [] 776
691 Ops.CAST dtypes.i32 [690] dtypes.i32
692 Ops.ADD dtypes.i32 [64, 691]
693 Ops.SHRINK dtypes.f16 [62, 692, 7]
694 Ops.LOAD dtypes.f16 [693]
695 Ops.INDEX dtypes.f16 [694, 29]
696 Ops.MUL dtypes.f16 [695, 150]
697 Ops.CAST dtypes.f32 [696] dtypes.f32
698 Ops.ADD dtypes.f32 [689, 697]
699 Ops.INDEX dtypes.f16 [694, 35]
700 Ops.MUL dtypes.f16 [699, 159]
701 Ops.CAST dtypes.f32 [700] dtypes.f32
702 Ops.ADD dtypes.f32 [698, 701]
703 Ops.INDEX dtypes.f16 [694, 39]
704 Ops.MUL dtypes.f16 [703, 168]
705 Ops.CAST dtypes.f32 [704] dtypes.f32
706 Ops.ADD dtypes.f32 [702, 705]
707 Ops.INDEX dtypes.f16 [694, 43]
708 Ops.MUL dtypes.f16 [707, 177]
709 Ops.CAST dtypes.f32 [708] dtypes.f32
710 Ops.ADD dtypes.f32 [706, 709]
711 Ops.CONST dtypes.weakint [] 780
712 Ops.CAST dtypes.i32 [711] dtypes.i32
713 Ops.ADD dtypes.i32 [64, 712]
714 Ops.SHRINK dtypes.f16 [62, 713, 7]
715 Ops.LOAD dtypes.f16 [714]
716 Ops.INDEX dtypes.f16 [715, 29]
717 Ops.MUL dtypes.f16 [716, 191]
718 Ops.CAST dtypes.f32 [717] dtypes.f32
719 Ops.ADD dtypes.f32 [710, 718]
720 Ops.INDEX dtypes.f16 [715, 35]
721 Ops.MUL dtypes.f16 [720, 200]
722 Ops.CAST dtypes.f32 [721] dtypes.f32
723 Ops.ADD dtypes.f32 [719, 722]
724 Ops.INDEX dtypes.f16 [715, 39]
725 Ops.MUL dtypes.f16 [724, 209]
726 Ops.CAST dtypes.f32 [725] dtypes.f32
727 Ops.ADD dtypes.f32 [723, 726]
728 Ops.INDEX dtypes.f16 [715, 43]
729 Ops.MUL dtypes.f16 [728, 218]
730 Ops.CAST dtypes.f32 [729] dtypes.f32
731 Ops.ADD dtypes.f32 [727, 730]
732 Ops.ADD dtypes.f32 [650, 731]
733 Ops.STORE dtypes.void [649, 732]
734 Ops.INDEX dtypes.f32 [59, 55]
735 Ops.LOAD dtypes.f32 [734]
736 Ops.ADD dtypes.i32 [64, 206]
737 Ops.SHRINK dtypes.f16 [62, 736, 7]
738 Ops.LOAD dtypes.f16 [737]
739 Ops.INDEX dtypes.f16 [738, 29]
740 Ops.MUL dtypes.f16 [739, 72]
741 Ops.CAST dtypes.f32 [740] dtypes.f32
742 Ops.INDEX dtypes.f16 [738, 35]
743 Ops.MUL dtypes.f16 [742, 80]
744 Ops.CAST dtypes.f32 [743] dtypes.f32
745 Ops.ADD dtypes.f32 [741, 744]
746 Ops.INDEX dtypes.f16 [738, 39]
747 Ops.MUL dtypes.f16 [746, 89]
748 Ops.CAST dtypes.f32 [747] dtypes.f32
749 Ops.ADD dtypes.f32 [745, 748]
750 Ops.INDEX dtypes.f16 [738, 43]
751 Ops.MUL dtypes.f16 [750, 98]
752 Ops.CAST dtypes.f32 [751] dtypes.f32
753 Ops.ADD dtypes.f32 [749, 752]
754 Ops.CONST dtypes.weakint [] 900
755 Ops.CAST dtypes.i32 [754] dtypes.i32
756 Ops.ADD dtypes.i32 [64, 755]
757 Ops.SHRINK dtypes.f16 [62, 756, 7]
758 Ops.LOAD dtypes.f16 [757]
759 Ops.INDEX dtypes.f16 [758, 29]
760 Ops.MUL dtypes.f16 [759, 110]
761 Ops.CAST dtypes.f32 [760] dtypes.f32
762 Ops.ADD dtypes.f32 [753, 761]
763 Ops.INDEX dtypes.f16 [758, 35]
764 Ops.MUL dtypes.f16 [763, 119]
765 Ops.CAST dtypes.f32 [764] dtypes.f32
766 Ops.ADD dtypes.f32 [762, 765]
767 Ops.INDEX dtypes.f16 [758, 39]
768 Ops.MUL dtypes.f16 [767, 128]
769 Ops.CAST dtypes.f32 [768] dtypes.f32
770 Ops.ADD dtypes.f32 [766, 769]
771 Ops.INDEX dtypes.f16 [758, 43]
772 Ops.MUL dtypes.f16 [771, 137]
773 Ops.CAST dtypes.f32 [772] dtypes.f32
774 Ops.ADD dtypes.f32 [770, 773]
775 Ops.CONST dtypes.weakint [] 904
776 Ops.CAST dtypes.i32 [775] dtypes.i32
777 Ops.ADD dtypes.i32 [64, 776]
778 Ops.SHRINK dtypes.f16 [62, 777, 7]
779 Ops.LOAD dtypes.f16 [778]
780 Ops.INDEX dtypes.f16 [779, 29]
781 Ops.MUL dtypes.f16 [780, 150]
782 Ops.CAST dtypes.f32 [781] dtypes.f32
783 Ops.ADD dtypes.f32 [774, 782]
784 Ops.INDEX dtypes.f16 [779, 35]
785 Ops.MUL dtypes.f16 [784, 159]
786 Ops.CAST dtypes.f32 [785] dtypes.f32
787 Ops.ADD dtypes.f32 [783, 786]
788 Ops.INDEX dtypes.f16 [779, 39]
789 Ops.MUL dtypes.f16 [788, 168]
790 Ops.CAST dtypes.f32 [789] dtypes.f32
791 Ops.ADD dtypes.f32 [787, 790]
792 Ops.INDEX dtypes.f16 [779, 43]
793 Ops.MUL dtypes.f16 [792, 177]
794 Ops.CAST dtypes.f32 [793] dtypes.f32
795 Ops.ADD dtypes.f32 [791, 794]
796 Ops.CONST dtypes.weakint [] 908
797 Ops.CAST dtypes.i32 [796] dtypes.i32
798 Ops.ADD dtypes.i32 [64, 797]
799 Ops.SHRINK dtypes.f16 [62, 798, 7]
800 Ops.LOAD dtypes.f16 [799]
801 Ops.INDEX dtypes.f16 [800, 29]
802 Ops.MUL dtypes.f16 [801, 191]
803 Ops.CAST dtypes.f32 [802] dtypes.f32
804 Ops.ADD dtypes.f32 [795, 803]
805 Ops.INDEX dtypes.f16 [800, 35]
806 Ops.MUL dtypes.f16 [805, 200]
807 Ops.CAST dtypes.f32 [806] dtypes.f32
808 Ops.ADD dtypes.f32 [804, 807]
809 Ops.INDEX dtypes.f16 [800, 39]
810 Ops.MUL dtypes.f16 [809, 209]
811 Ops.CAST dtypes.f32 [810] dtypes.f32
812 Ops.ADD dtypes.f32 [808, 811]
813 Ops.INDEX dtypes.f16 [800, 43]
814 Ops.MUL dtypes.f16 [813, 218]
815 Ops.CAST dtypes.f32 [814] dtypes.f32
816 Ops.ADD dtypes.f32 [812, 815]
817 Ops.ADD dtypes.f32 [735, 816]
818 Ops.STORE dtypes.void [734, 817]
819 Ops.AFTER dtypes.void [0, 223, 308, 393, 478, 563, 648, 733, 818]
820 Ops.END dtypes.void [819, 58]
821 Ops.AFTER dtypes.f32 [26, 820]
822 Ops.INDEX dtypes.f32 [821, 29]
823 Ops.LOAD dtypes.f32 [822]
824 Ops.CAST dtypes.f16 [823] dtypes.f16
825 Ops.STORE dtypes.void [24, 824]
826 Ops.ADD dtypes.i32 [23, 86]
827 Ops.INDEX dtypes.f16 [2, 826]
828 Ops.INDEX dtypes.f32 [821, 35]
829 Ops.LOAD dtypes.f32 [828]
830 Ops.CAST dtypes.f16 [829] dtypes.f16
831 Ops.STORE dtypes.void [827, 830]
832 Ops.ADD dtypes.i32 [23, 107]
833 Ops.INDEX dtypes.f16 [2, 832]
834 Ops.INDEX dtypes.f32 [821, 39]
835 Ops.LOAD dtypes.f32 [834]
836 Ops.CAST dtypes.f16 [835] dtypes.f16
837 Ops.STORE dtypes.void [833, 836]
838 Ops.ADD dtypes.i32 [23, 125]
839 Ops.INDEX dtypes.f16 [2, 838]
840 Ops.INDEX dtypes.f32 [821, 43]
841 Ops.LOAD dtypes.f32 [840]
842 Ops.CAST dtypes.f16 [841] dtypes.f16
843 Ops.STORE dtypes.void [839, 842]
844 Ops.ADD dtypes.i32 [23, 147]
845 Ops.INDEX dtypes.f16 [2, 844]
846 Ops.INDEX dtypes.f32 [821, 7]
847 Ops.LOAD dtypes.f32 [846]
848 Ops.CAST dtypes.f16 [847] dtypes.f16
849 Ops.STORE dtypes.void [845, 848]
850 Ops.ADD dtypes.i32 [23, 165]
851 Ops.INDEX dtypes.f16 [2, 850]
852 Ops.INDEX dtypes.f32 [821, 49]
853 Ops.LOAD dtypes.f32 [852]
854 Ops.CAST dtypes.f16 [853] dtypes.f16
855 Ops.STORE dtypes.void [851, 854]
856 Ops.ADD dtypes.i32 [23, 188]
857 Ops.INDEX dtypes.f16 [2, 856]
858 Ops.INDEX dtypes.f32 [821, 10]
859 Ops.LOAD dtypes.f32 [858]
860 Ops.CAST dtypes.f16 [859] dtypes.f16
861 Ops.STORE dtypes.void [857, 860]
862 Ops.ADD dtypes.i32 [23, 206]
863 Ops.INDEX dtypes.f16 [2, 862]
864 Ops.INDEX dtypes.f32 [821, 55]
865 Ops.LOAD dtypes.f32 [864]
866 Ops.CAST dtypes.f16 [865] dtypes.f16
867 Ops.STORE dtypes.void [863, 866]
868 Ops.AFTER dtypes.void [0, 825, 831, 837, 843, 849, 855, 861, 867]
869 Ops.SINK dtypes.void [868] KernelInfo(name="r_4_4_32_2_2_2_4_2_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), optimized=True)
870 Ops.SINK dtypes.void [868] KernelInfo(name="r_4_4_32_2_2_2_4_2_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), estimates=Estimates(ops=524288, lds=598016, mem=24576), optimized=True)
871 Ops.LINEAR dtypes.void [1, 2, 62, 68, 25, 26, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 44, 46, 48, 49, 50, 52, 54, 55, 56, 76, 77, 85, 86, 94, 95, 106, 107, 115, 116, 124, 125, 133, 134, 141, 146, 147, 155, 156, 164, 165, 173, 174, 181, 182, 187, 188, 196, 197, 205, 206, 214, 215, 244, 245, 265, 266, 286, 287, 329, 330, 350, 351, 371, 372, 414, 415, 435, 436, 456, 457, 499, 500, 520, 521, 541, 542, 584, 585, 605, 606, 626, 627, 669, 670, 690, 691, 711, 712, 754, 755, 775, 776, 796, 797, 33, 37, 41, 45, 47, 51, 53, 57, 58, 59, 60, 61, 63, 64, 65, 66, 69, 70, 71, 72, 78, 79, 80, 87, 88, 89, 96, 97, 98, 102, 103, 104, 108, 109, 110, 117, 118, 119, 126, 127, 128, 135, 136, 137, 142, 143, 144, 148, 149, 150, 157, 158, 159, 166, 167, 168, 175, 176, 177, 183, 184, 185, 189, 190, 191, 198, 199, 200, 207, 208, 209, 216, 217, 218, 224, 225, 226, 227, 228, 246, 247, 248, 267, 268, 269, 288, 289, 290, 309, 310, 311, 312, 313, 331, 332, 333, 352, 353, 354, 373, 374, 375, 394, 395, 396, 397, 398, 416, 417, 418, 437, 438, 439, 458, 459, 460, 479, 480, 481, 482, 483, 501, 502, 503, 522, 523, 524, 543, 544, 545, 564, 565, 566, 567, 568, 586, 587, 588, 607, 608, 609, 628, 629, 630, 649, 650, 651, 652, 653, 671, 672, 673, 692, 693, 694, 713, 714, 715, 734, 735, 736, 737, 738, 756, 757, 758, 777, 778, 779, 798, 799, 800, 67, 73, 74, 75, 81, 82, 83, 84, 90, 91, 92, 93, 99, 100, 101, 105, 111, 112, 113, 114, 120, 121, 122, 123, 129, 130, 131, 132, 138, 139, 140, 145, 151, 152, 153, 154, 160, 161, 162, 163, 169, 170, 171, 172, 178, 179, 180, 186, 192, 193, 194, 195, 201, 202, 203, 204, 210, 211, 212, 213, 219, 220, 221, 222, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 538, 539, 540, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 664, 665, 666, 667, 668, 674, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 685, 686, 687, 688, 689, 695, 696, 697, 698, 699, 700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 716, 717, 718, 719, 720, 721, 722, 723, 724, 725, 726, 727, 728, 729, 730, 731, 732, 739, 740, 741, 742, 743, 744, 745, 746, 747, 748, 749, 750, 751, 752, 753, 759, 760, 761, 762, 763, 764, 765, 766, 767, 768, 769, 770, 771, 772, 773, 774, 780, 781, 782, 783, 784, 785, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810, 811, 812, 813, 814, 815, 816, 817, 223, 308, 393, 478, 563, 648, 733, 818, 819, 820, 821, 822, 823, 828, 829, 834, 835, 840, 841, 846, 847, 852, 853, 858, 859, 864, 865, 23, 24, 824, 826, 827, 830, 832, 833, 836, 838, 839, 842, 844, 845, 848, 850, 851, 854, 856, 857, 860, 862, 863, 866, 825, 831, 837, 843, 849, 855, 861, 867, 868, 870]
872 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\n#define half _Float16\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef half half4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) half4 make_half4(half x, half y, half z, half w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) r_4_4_32_2_2_2_4_2_2_2_2(half* data0_4096, half* data1_4096, half* data2_4096) {\n  float buf0[8];\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int gidx1 = __ockl_get_group_id(1); /* 4 */\n  int alu0 = (((lidx0>>4)<<6)+(gidx1<<10));\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu1 = ((gidx0<<4)+(lidx0&15));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu10 = (alu0+(Lidx0<<4));\n    half4 val0 = (*((half4*)((data1_4096+alu10))));\n    int alu11 = (alu1+(Lidx0<<10));\n    half val1 = (*(data2_4096+alu11));\n    half val2 = (*(data2_4096+(alu11+64)));\n    half val3 = (*(data2_4096+(alu11+128)));\n    half val4 = (*(data2_4096+(alu11+192)));\n    half4 val5 = (*((half4*)((data1_4096+(alu10+4)))));\n    half val6 = (*(data2_4096+(alu11+256)));\n    half val7 = (*(data2_4096+(alu11+320)));\n    half val8 = (*(data2_4096+(alu11+384)));\n    half val9 = (*(data2_4096+(alu11+448)));\n    half4 val10 = (*((half4*)((data1_4096+(alu10+8)))));\n    half val11 = (*(data2_4096+(alu11+512)));\n    half val12 = (*(data2_4096+(alu11+576)));\n    half val13 = (*(data2_4096+(alu11+640)));\n    half val14 = (*(data2_4096+(alu11+704)));\n    half4 val15 = (*((half4*)((data1_4096+(alu10+12)))));\n    half val16 = (*(data2_4096+(alu11+768)));\n    half val17 = (*(data2_4096+(alu11+832)));\n    half val18 = (*(data2_4096+(alu11+896)));\n    half val19 = (*(data2_4096+(alu11+960)));\n    half4 val20 = (*((half4*)((data1_4096+(alu10+128)))));\n    half4 val21 = (*((half4*)((data1_4096+(alu10+132)))));\n    half4 val22 = (*((half4*)((data1_4096+(alu10+136)))));\n    half4 val23 = (*((half4*)((data1_4096+(alu10+140)))));\n    half4 val24 = (*((half4*)((data1_4096+(alu10+256)))));\n    half4 val25 = (*((half4*)((data1_4096+(alu10+260)))));\n    half4 val26 = (*((half4*)((data1_4096+(alu10+264)))));\n    half4 val27 = (*((half4*)((data1_4096+(alu10+268)))));\n    half4 val28 = (*((half4*)((data1_4096+(alu10+384)))));\n    half4 val29 = (*((half4*)((data1_4096+(alu10+388)))));\n    half4 val30 = (*((half4*)((data1_4096+(alu10+392)))));\n    half4 val31 = (*((half4*)((data1_4096+(alu10+396)))));\n    half4 val32 = (*((half4*)((data1_4096+(alu10+512)))));\n    half4 val33 = (*((half4*)((data1_4096+(alu10+516)))));\n    half4 val34 = (*((half4*)((data1_4096+(alu10+520)))));\n    half4 val35 = (*((half4*)((data1_4096+(alu10+524)))));\n    half4 val36 = (*((half4*)((data1_4096+(alu10+640)))));\n    half4 val37 = (*((half4*)((data1_4096+(alu10+644)))));\n    half4 val38 = (*((half4*)((data1_4096+(alu10+648)))));\n    half4 val39 = (*((half4*)((data1_4096+(alu10+652)))));\n    half4 val40 = (*((half4*)((data1_4096+(alu10+768)))));\n    half4 val41 = (*((half4*)((data1_4096+(alu10+772)))));\n    half4 val42 = (*((half4*)((data1_4096+(alu10+776)))));\n    half4 val43 = (*((half4*)((data1_4096+(alu10+780)))));\n    half4 val44 = (*((half4*)((data1_4096+(alu10+896)))));\n    half4 val45 = (*((half4*)((data1_4096+(alu10+900)))));\n    half4 val46 = (*((half4*)((data1_4096+(alu10+904)))));\n    half4 val47 = (*((half4*)((data1_4096+(alu10+908)))));\n    *(buf0+0) = ((*(buf0+0))+(((float)((val0.x*val1)))+((float)((val0.y*val2)))+((float)((val0.z*val3)))+((float)((val0.w*val4)))+((float)((val5.x*val6)))+((float)((val5.y*val7)))+((float)((val5.z*val8)))+((float)((val5.w*val9)))+((float)((val10.x*val11)))+((float)((val10.y*val12)))+((float)((val10.z*val13)))+((float)((val10.w*val14)))+((float)((val15.x*val16)))+((float)((val15.y*val17)))+((float)((val15.z*val18)))+((float)((val15.w*val19)))));\n    *(buf0+1) = ((*(buf0+1))+(((float)((val20.x*val1)))+((float)((val20.y*val2)))+((float)((val20.z*val3)))+((float)((val20.w*val4)))+((float)((val21.x*val6)))+((float)((val21.y*val7)))+((float)((val21.z*val8)))+((float)((val21.w*val9)))+((float)((val22.x*val11)))+((float)((val22.y*val12)))+((float)((val22.z*val13)))+((float)((val22.w*val14)))+((float)((val23.x*val16)))+((float)((val23.y*val17)))+((float)((val23.z*val18)))+((float)((val23.w*val19)))));\n    *(buf0+2) = ((*(buf0+2))+(((float)((val24.x*val1)))+((float)((val24.y*val2)))+((float)((val24.z*val3)))+((float)((val24.w*val4)))+((float)((val25.x*val6)))+((float)((val25.y*val7)))+((float)((val25.z*val8)))+((float)((val25.w*val9)))+((float)((val26.x*val11)))+((float)((val26.y*val12)))+((float)((val26.z*val13)))+((float)((val26.w*val14)))+((float)((val27.x*val16)))+((float)((val27.y*val17)))+((float)((val27.z*val18)))+((float)((val27.w*val19)))));\n    *(buf0+3) = ((*(buf0+3))+(((float)((val28.x*val1)))+((float)((val28.y*val2)))+((float)((val28.z*val3)))+((float)((val28.w*val4)))+((float)((val29.x*val6)))+((float)((val29.y*val7)))+((float)((val29.z*val8)))+((float)((val29.w*val9)))+((float)((val30.x*val11)))+((float)((val30.y*val12)))+((float)((val30.z*val13)))+((float)((val30.w*val14)))+((float)((val31.x*val16)))+((float)((val31.y*val17)))+((float)((val31.z*val18)))+((float)((val31.w*val19)))));\n    *(buf0+4) = ((*(buf0+4))+(((float)((val32.x*val1)))+((float)((val32.y*val2)))+((float)((val32.z*val3)))+((float)((val32.w*val4)))+((float)((val33.x*val6)))+((float)((val33.y*val7)))+((float)((val33.z*val8)))+((float)((val33.w*val9)))+((float)((val34.x*val11)))+((float)((val34.y*val12)))+((float)((val34.z*val13)))+((float)((val34.w*val14)))+((float)((val35.x*val16)))+((float)((val35.y*val17)))+((float)((val35.z*val18)))+((float)((val35.w*val19)))));\n    *(buf0+5) = ((*(buf0+5))+(((float)((val36.x*val1)))+((float)((val36.y*val2)))+((float)((val36.z*val3)))+((float)((val36.w*val4)))+((float)((val37.x*val6)))+((float)((val37.y*val7)))+((float)((val37.z*val8)))+((float)((val37.w*val9)))+((float)((val38.x*val11)))+((float)((val38.y*val12)))+((float)((val38.z*val13)))+((float)((val38.w*val14)))+((float)((val39.x*val16)))+((float)((val39.y*val17)))+((float)((val39.z*val18)))+((float)((val39.w*val19)))));\n    *(buf0+6) = ((*(buf0+6))+(((float)((val40.x*val1)))+((float)((val40.y*val2)))+((float)((val40.z*val3)))+((float)((val40.w*val4)))+((float)((val41.x*val6)))+((float)((val41.y*val7)))+((float)((val41.z*val8)))+((float)((val41.w*val9)))+((float)((val42.x*val11)))+((float)((val42.y*val12)))+((float)((val42.z*val13)))+((float)((val42.w*val14)))+((float)((val43.x*val16)))+((float)((val43.y*val17)))+((float)((val43.z*val18)))+((float)((val43.w*val19)))));\n    *(buf0+7) = ((*(buf0+7))+(((float)((val44.x*val1)))+((float)((val44.y*val2)))+((float)((val44.z*val3)))+((float)((val44.w*val4)))+((float)((val45.x*val6)))+((float)((val45.y*val7)))+((float)((val45.z*val8)))+((float)((val45.w*val9)))+((float)((val46.x*val11)))+((float)((val46.y*val12)))+((float)((val46.z*val13)))+((float)((val46.w*val14)))+((float)((val47.x*val16)))+((float)((val47.y*val17)))+((float)((val47.z*val18)))+((float)((val47.w*val19)))));\n  }\n  int alu21 = (alu0+alu1);\n  *(data0_4096+alu21) = ((half)((*(buf0+0))));\n  *(data0_4096+(alu21+128)) = ((half)((*(buf0+1))));\n  *(data0_4096+(alu21+256)) = ((half)((*(buf0+2))));\n  *(data0_4096+(alu21+384)) = ((half)((*(buf0+3))));\n  *(data0_4096+(alu21+512)) = ((half)((*(buf0+4))));\n  *(data0_4096+(alu21+640)) = ((half)((*(buf0+5))));\n  *(data0_4096+(alu21+768)) = ((half)((*(buf0+6))));\n  *(data0_4096+(alu21+896)) = ((half)((*(buf0+7))));\n}"
873 Ops.PROGRAM dtypes.void [870, 871, 872] ProgramInfo(global_size=(4, 4, 1), local_size=(32, 1, 1), params=(%2, %62, %68), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
874 Ops.SINK dtypes.void [869, 873]

