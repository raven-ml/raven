# tolk D89 golden=1ce5f9fd280a968518e91c8bd631c122
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.f16 [1] ParamArg(slot=0, dtype=dtypes.f16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 6
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 4
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "gidx1"
15 Ops.CONST dtypes.weakint [] 10
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [11, 17]
19 Ops.CONST dtypes.weakint [] 3
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.AND dtypes.i32 [5, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [21, 23]
25 Ops.CONST dtypes.weakint [] 8
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SPECIAL dtypes.i32 [26] "gidx0"
28 Ops.SHL dtypes.i32 [27, 20]
29 Ops.ADD dtypes.i32 [24, 28]
30 Ops.ADD dtypes.i32 [18, 29]
31 Ops.SHRINK dtypes.f16 [2, 30, 7]
32 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 5, 14, 27]
34 Ops.CONST dtypes.weakint [] 0
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.f32 [33, 35]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.INDEX dtypes.f32 [33, 23]
41 Ops.STORE dtypes.void [40, 38]
42 Ops.INDEX dtypes.f32 [33, 7]
43 Ops.STORE dtypes.void [42, 38]
44 Ops.INDEX dtypes.f32 [33, 20]
45 Ops.STORE dtypes.void [44, 38]
46 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 0)
47 Ops.AFTER dtypes.f32 [32, 39, 41, 43, 45, 46]
48 Ops.INDEX dtypes.f32 [47, 35]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.PARAM dtypes.f16 [1] ParamArg(slot=1, dtype=dtypes.f16)
51 Ops.SHL dtypes.i32 [46, 13]
52 Ops.ADD dtypes.i32 [18, 51]
53 Ops.SHRINK dtypes.f16 [50, 52, 13]
54 Ops.LOAD dtypes.f16 [53]
55 Ops.INDEX dtypes.f16 [54, 35]
56 Ops.PARAM dtypes.f16 [1] ParamArg(slot=2, dtype=dtypes.f16)
57 Ops.SHL dtypes.i32 [46, 16]
58 Ops.ADD dtypes.i32 [29, 57]
59 Ops.SHRINK dtypes.f16 [56, 58, 7]
60 Ops.LOAD dtypes.f16 [59]
61 Ops.INDEX dtypes.f16 [60, 35]
62 Ops.MUL dtypes.f16 [55, 61]
63 Ops.CAST dtypes.f32 [62] dtypes.f32
64 Ops.INDEX dtypes.f16 [54, 23]
65 Ops.CONST dtypes.weakint [] 64
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.ADD dtypes.i32 [58, 66]
68 Ops.SHRINK dtypes.f16 [56, 67, 7]
69 Ops.LOAD dtypes.f16 [68]
70 Ops.INDEX dtypes.f16 [69, 35]
71 Ops.MUL dtypes.f16 [64, 70]
72 Ops.CAST dtypes.f32 [71] dtypes.f32
73 Ops.ADD dtypes.f32 [63, 72]
74 Ops.INDEX dtypes.f16 [54, 7]
75 Ops.CONST dtypes.weakint [] 128
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.ADD dtypes.i32 [58, 76]
78 Ops.SHRINK dtypes.f16 [56, 77, 7]
79 Ops.LOAD dtypes.f16 [78]
80 Ops.INDEX dtypes.f16 [79, 35]
81 Ops.MUL dtypes.f16 [74, 80]
82 Ops.CAST dtypes.f32 [81] dtypes.f32
83 Ops.ADD dtypes.f32 [73, 82]
84 Ops.INDEX dtypes.f16 [54, 20]
85 Ops.CONST dtypes.weakint [] 192
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.ADD dtypes.i32 [58, 86]
88 Ops.SHRINK dtypes.f16 [56, 87, 7]
89 Ops.LOAD dtypes.f16 [88]
90 Ops.INDEX dtypes.f16 [89, 35]
91 Ops.MUL dtypes.f16 [84, 90]
92 Ops.CAST dtypes.f32 [91] dtypes.f32
93 Ops.ADD dtypes.f32 [83, 92]
94 Ops.ADD dtypes.i32 [52, 13]
95 Ops.SHRINK dtypes.f16 [50, 94, 13]
96 Ops.LOAD dtypes.f16 [95]
97 Ops.INDEX dtypes.f16 [96, 35]
98 Ops.CONST dtypes.weakint [] 256
99 Ops.CAST dtypes.i32 [98] dtypes.i32
100 Ops.ADD dtypes.i32 [58, 99]
101 Ops.SHRINK dtypes.f16 [56, 100, 7]
102 Ops.LOAD dtypes.f16 [101]
103 Ops.INDEX dtypes.f16 [102, 35]
104 Ops.MUL dtypes.f16 [97, 103]
105 Ops.CAST dtypes.f32 [104] dtypes.f32
106 Ops.ADD dtypes.f32 [93, 105]
107 Ops.INDEX dtypes.f16 [96, 23]
108 Ops.CONST dtypes.weakint [] 320
109 Ops.CAST dtypes.i32 [108] dtypes.i32
110 Ops.ADD dtypes.i32 [58, 109]
111 Ops.SHRINK dtypes.f16 [56, 110, 7]
112 Ops.LOAD dtypes.f16 [111]
113 Ops.INDEX dtypes.f16 [112, 35]
114 Ops.MUL dtypes.f16 [107, 113]
115 Ops.CAST dtypes.f32 [114] dtypes.f32
116 Ops.ADD dtypes.f32 [106, 115]
117 Ops.INDEX dtypes.f16 [96, 7]
118 Ops.CONST dtypes.weakint [] 384
119 Ops.CAST dtypes.i32 [118] dtypes.i32
120 Ops.ADD dtypes.i32 [58, 119]
121 Ops.SHRINK dtypes.f16 [56, 120, 7]
122 Ops.LOAD dtypes.f16 [121]
123 Ops.INDEX dtypes.f16 [122, 35]
124 Ops.MUL dtypes.f16 [117, 123]
125 Ops.CAST dtypes.f32 [124] dtypes.f32
126 Ops.ADD dtypes.f32 [116, 125]
127 Ops.INDEX dtypes.f16 [96, 20]
128 Ops.CONST dtypes.weakint [] 448
129 Ops.CAST dtypes.i32 [128] dtypes.i32
130 Ops.ADD dtypes.i32 [58, 129]
131 Ops.SHRINK dtypes.f16 [56, 130, 7]
132 Ops.LOAD dtypes.f16 [131]
133 Ops.INDEX dtypes.f16 [132, 35]
134 Ops.MUL dtypes.f16 [127, 133]
135 Ops.CAST dtypes.f32 [134] dtypes.f32
136 Ops.ADD dtypes.f32 [126, 135]
137 Ops.ADD dtypes.i32 [52, 26]
138 Ops.SHRINK dtypes.f16 [50, 137, 13]
139 Ops.LOAD dtypes.f16 [138]
140 Ops.INDEX dtypes.f16 [139, 35]
141 Ops.CONST dtypes.weakint [] 512
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [58, 142]
144 Ops.SHRINK dtypes.f16 [56, 143, 7]
145 Ops.LOAD dtypes.f16 [144]
146 Ops.INDEX dtypes.f16 [145, 35]
147 Ops.MUL dtypes.f16 [140, 146]
148 Ops.CAST dtypes.f32 [147] dtypes.f32
149 Ops.ADD dtypes.f32 [136, 148]
150 Ops.INDEX dtypes.f16 [139, 23]
151 Ops.CONST dtypes.weakint [] 576
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.ADD dtypes.i32 [58, 152]
154 Ops.SHRINK dtypes.f16 [56, 153, 7]
155 Ops.LOAD dtypes.f16 [154]
156 Ops.INDEX dtypes.f16 [155, 35]
157 Ops.MUL dtypes.f16 [150, 156]
158 Ops.CAST dtypes.f32 [157] dtypes.f32
159 Ops.ADD dtypes.f32 [149, 158]
160 Ops.INDEX dtypes.f16 [139, 7]
161 Ops.CONST dtypes.weakint [] 640
162 Ops.CAST dtypes.i32 [161] dtypes.i32
163 Ops.ADD dtypes.i32 [58, 162]
164 Ops.SHRINK dtypes.f16 [56, 163, 7]
165 Ops.LOAD dtypes.f16 [164]
166 Ops.INDEX dtypes.f16 [165, 35]
167 Ops.MUL dtypes.f16 [160, 166]
168 Ops.CAST dtypes.f32 [167] dtypes.f32
169 Ops.ADD dtypes.f32 [159, 168]
170 Ops.INDEX dtypes.f16 [139, 20]
171 Ops.CONST dtypes.weakint [] 704
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.ADD dtypes.i32 [58, 172]
174 Ops.SHRINK dtypes.f16 [56, 173, 7]
175 Ops.LOAD dtypes.f16 [174]
176 Ops.INDEX dtypes.f16 [175, 35]
177 Ops.MUL dtypes.f16 [170, 176]
178 Ops.CAST dtypes.f32 [177] dtypes.f32
179 Ops.ADD dtypes.f32 [169, 178]
180 Ops.CONST dtypes.weakint [] 12
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.ADD dtypes.i32 [52, 181]
183 Ops.SHRINK dtypes.f16 [50, 182, 13]
184 Ops.LOAD dtypes.f16 [183]
185 Ops.INDEX dtypes.f16 [184, 35]
186 Ops.CONST dtypes.weakint [] 768
187 Ops.CAST dtypes.i32 [186] dtypes.i32
188 Ops.ADD dtypes.i32 [58, 187]
189 Ops.SHRINK dtypes.f16 [56, 188, 7]
190 Ops.LOAD dtypes.f16 [189]
191 Ops.INDEX dtypes.f16 [190, 35]
192 Ops.MUL dtypes.f16 [185, 191]
193 Ops.CAST dtypes.f32 [192] dtypes.f32
194 Ops.ADD dtypes.f32 [179, 193]
195 Ops.INDEX dtypes.f16 [184, 23]
196 Ops.CONST dtypes.weakint [] 832
197 Ops.CAST dtypes.i32 [196] dtypes.i32
198 Ops.ADD dtypes.i32 [58, 197]
199 Ops.SHRINK dtypes.f16 [56, 198, 7]
200 Ops.LOAD dtypes.f16 [199]
201 Ops.INDEX dtypes.f16 [200, 35]
202 Ops.MUL dtypes.f16 [195, 201]
203 Ops.CAST dtypes.f32 [202] dtypes.f32
204 Ops.ADD dtypes.f32 [194, 203]
205 Ops.INDEX dtypes.f16 [184, 7]
206 Ops.CONST dtypes.weakint [] 896
207 Ops.CAST dtypes.i32 [206] dtypes.i32
208 Ops.ADD dtypes.i32 [58, 207]
209 Ops.SHRINK dtypes.f16 [56, 208, 7]
210 Ops.LOAD dtypes.f16 [209]
211 Ops.INDEX dtypes.f16 [210, 35]
212 Ops.MUL dtypes.f16 [205, 211]
213 Ops.CAST dtypes.f32 [212] dtypes.f32
214 Ops.ADD dtypes.f32 [204, 213]
215 Ops.INDEX dtypes.f16 [184, 20]
216 Ops.CONST dtypes.weakint [] 960
217 Ops.CAST dtypes.i32 [216] dtypes.i32
218 Ops.ADD dtypes.i32 [58, 217]
219 Ops.SHRINK dtypes.f16 [56, 218, 7]
220 Ops.LOAD dtypes.f16 [219]
221 Ops.INDEX dtypes.f16 [220, 35]
222 Ops.MUL dtypes.f16 [215, 221]
223 Ops.CAST dtypes.f32 [222] dtypes.f32
224 Ops.ADD dtypes.f32 [214, 223]
225 Ops.ADD dtypes.f32 [49, 224]
226 Ops.STORE dtypes.void [48, 225]
227 Ops.INDEX dtypes.f32 [47, 23]
228 Ops.LOAD dtypes.f32 [227]
229 Ops.INDEX dtypes.f16 [60, 23]
230 Ops.MUL dtypes.f16 [55, 229]
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.INDEX dtypes.f16 [69, 23]
233 Ops.MUL dtypes.f16 [64, 232]
234 Ops.CAST dtypes.f32 [233] dtypes.f32
235 Ops.ADD dtypes.f32 [231, 234]
236 Ops.INDEX dtypes.f16 [79, 23]
237 Ops.MUL dtypes.f16 [74, 236]
238 Ops.CAST dtypes.f32 [237] dtypes.f32
239 Ops.ADD dtypes.f32 [235, 238]
240 Ops.INDEX dtypes.f16 [89, 23]
241 Ops.MUL dtypes.f16 [84, 240]
242 Ops.CAST dtypes.f32 [241] dtypes.f32
243 Ops.ADD dtypes.f32 [239, 242]
244 Ops.INDEX dtypes.f16 [102, 23]
245 Ops.MUL dtypes.f16 [97, 244]
246 Ops.CAST dtypes.f32 [245] dtypes.f32
247 Ops.ADD dtypes.f32 [243, 246]
248 Ops.INDEX dtypes.f16 [112, 23]
249 Ops.MUL dtypes.f16 [107, 248]
250 Ops.CAST dtypes.f32 [249] dtypes.f32
251 Ops.ADD dtypes.f32 [247, 250]
252 Ops.INDEX dtypes.f16 [122, 23]
253 Ops.MUL dtypes.f16 [117, 252]
254 Ops.CAST dtypes.f32 [253] dtypes.f32
255 Ops.ADD dtypes.f32 [251, 254]
256 Ops.INDEX dtypes.f16 [132, 23]
257 Ops.MUL dtypes.f16 [127, 256]
258 Ops.CAST dtypes.f32 [257] dtypes.f32
259 Ops.ADD dtypes.f32 [255, 258]
260 Ops.INDEX dtypes.f16 [145, 23]
261 Ops.MUL dtypes.f16 [140, 260]
262 Ops.CAST dtypes.f32 [261] dtypes.f32
263 Ops.ADD dtypes.f32 [259, 262]
264 Ops.INDEX dtypes.f16 [155, 23]
265 Ops.MUL dtypes.f16 [150, 264]
266 Ops.CAST dtypes.f32 [265] dtypes.f32
267 Ops.ADD dtypes.f32 [263, 266]
268 Ops.INDEX dtypes.f16 [165, 23]
269 Ops.MUL dtypes.f16 [160, 268]
270 Ops.CAST dtypes.f32 [269] dtypes.f32
271 Ops.ADD dtypes.f32 [267, 270]
272 Ops.INDEX dtypes.f16 [175, 23]
273 Ops.MUL dtypes.f16 [170, 272]
274 Ops.CAST dtypes.f32 [273] dtypes.f32
275 Ops.ADD dtypes.f32 [271, 274]
276 Ops.INDEX dtypes.f16 [190, 23]
277 Ops.MUL dtypes.f16 [185, 276]
278 Ops.CAST dtypes.f32 [277] dtypes.f32
279 Ops.ADD dtypes.f32 [275, 278]
280 Ops.INDEX dtypes.f16 [200, 23]
281 Ops.MUL dtypes.f16 [195, 280]
282 Ops.CAST dtypes.f32 [281] dtypes.f32
283 Ops.ADD dtypes.f32 [279, 282]
284 Ops.INDEX dtypes.f16 [210, 23]
285 Ops.MUL dtypes.f16 [205, 284]
286 Ops.CAST dtypes.f32 [285] dtypes.f32
287 Ops.ADD dtypes.f32 [283, 286]
288 Ops.INDEX dtypes.f16 [220, 23]
289 Ops.MUL dtypes.f16 [215, 288]
290 Ops.CAST dtypes.f32 [289] dtypes.f32
291 Ops.ADD dtypes.f32 [287, 290]
292 Ops.ADD dtypes.f32 [228, 291]
293 Ops.STORE dtypes.void [227, 292]
294 Ops.INDEX dtypes.f32 [47, 7]
295 Ops.LOAD dtypes.f32 [294]
296 Ops.ADD dtypes.i32 [52, 142]
297 Ops.SHRINK dtypes.f16 [50, 296, 13]
298 Ops.LOAD dtypes.f16 [297]
299 Ops.INDEX dtypes.f16 [298, 35]
300 Ops.MUL dtypes.f16 [299, 61]
301 Ops.CAST dtypes.f32 [300] dtypes.f32
302 Ops.INDEX dtypes.f16 [298, 23]
303 Ops.MUL dtypes.f16 [302, 70]
304 Ops.CAST dtypes.f32 [303] dtypes.f32
305 Ops.ADD dtypes.f32 [301, 304]
306 Ops.INDEX dtypes.f16 [298, 7]
307 Ops.MUL dtypes.f16 [306, 80]
308 Ops.CAST dtypes.f32 [307] dtypes.f32
309 Ops.ADD dtypes.f32 [305, 308]
310 Ops.INDEX dtypes.f16 [298, 20]
311 Ops.MUL dtypes.f16 [310, 90]
312 Ops.CAST dtypes.f32 [311] dtypes.f32
313 Ops.ADD dtypes.f32 [309, 312]
314 Ops.CONST dtypes.weakint [] 516
315 Ops.CAST dtypes.i32 [314] dtypes.i32
316 Ops.ADD dtypes.i32 [52, 315]
317 Ops.SHRINK dtypes.f16 [50, 316, 13]
318 Ops.LOAD dtypes.f16 [317]
319 Ops.INDEX dtypes.f16 [318, 35]
320 Ops.MUL dtypes.f16 [319, 103]
321 Ops.CAST dtypes.f32 [320] dtypes.f32
322 Ops.ADD dtypes.f32 [313, 321]
323 Ops.INDEX dtypes.f16 [318, 23]
324 Ops.MUL dtypes.f16 [323, 113]
325 Ops.CAST dtypes.f32 [324] dtypes.f32
326 Ops.ADD dtypes.f32 [322, 325]
327 Ops.INDEX dtypes.f16 [318, 7]
328 Ops.MUL dtypes.f16 [327, 123]
329 Ops.CAST dtypes.f32 [328] dtypes.f32
330 Ops.ADD dtypes.f32 [326, 329]
331 Ops.INDEX dtypes.f16 [318, 20]
332 Ops.MUL dtypes.f16 [331, 133]
333 Ops.CAST dtypes.f32 [332] dtypes.f32
334 Ops.ADD dtypes.f32 [330, 333]
335 Ops.CONST dtypes.weakint [] 520
336 Ops.CAST dtypes.i32 [335] dtypes.i32
337 Ops.ADD dtypes.i32 [52, 336]
338 Ops.SHRINK dtypes.f16 [50, 337, 13]
339 Ops.LOAD dtypes.f16 [338]
340 Ops.INDEX dtypes.f16 [339, 35]
341 Ops.MUL dtypes.f16 [340, 146]
342 Ops.CAST dtypes.f32 [341] dtypes.f32
343 Ops.ADD dtypes.f32 [334, 342]
344 Ops.INDEX dtypes.f16 [339, 23]
345 Ops.MUL dtypes.f16 [344, 156]
346 Ops.CAST dtypes.f32 [345] dtypes.f32
347 Ops.ADD dtypes.f32 [343, 346]
348 Ops.INDEX dtypes.f16 [339, 7]
349 Ops.MUL dtypes.f16 [348, 166]
350 Ops.CAST dtypes.f32 [349] dtypes.f32
351 Ops.ADD dtypes.f32 [347, 350]
352 Ops.INDEX dtypes.f16 [339, 20]
353 Ops.MUL dtypes.f16 [352, 176]
354 Ops.CAST dtypes.f32 [353] dtypes.f32
355 Ops.ADD dtypes.f32 [351, 354]
356 Ops.CONST dtypes.weakint [] 524
357 Ops.CAST dtypes.i32 [356] dtypes.i32
358 Ops.ADD dtypes.i32 [52, 357]
359 Ops.SHRINK dtypes.f16 [50, 358, 13]
360 Ops.LOAD dtypes.f16 [359]
361 Ops.INDEX dtypes.f16 [360, 35]
362 Ops.MUL dtypes.f16 [361, 191]
363 Ops.CAST dtypes.f32 [362] dtypes.f32
364 Ops.ADD dtypes.f32 [355, 363]
365 Ops.INDEX dtypes.f16 [360, 23]
366 Ops.MUL dtypes.f16 [365, 201]
367 Ops.CAST dtypes.f32 [366] dtypes.f32
368 Ops.ADD dtypes.f32 [364, 367]
369 Ops.INDEX dtypes.f16 [360, 7]
370 Ops.MUL dtypes.f16 [369, 211]
371 Ops.CAST dtypes.f32 [370] dtypes.f32
372 Ops.ADD dtypes.f32 [368, 371]
373 Ops.INDEX dtypes.f16 [360, 20]
374 Ops.MUL dtypes.f16 [373, 221]
375 Ops.CAST dtypes.f32 [374] dtypes.f32
376 Ops.ADD dtypes.f32 [372, 375]
377 Ops.ADD dtypes.f32 [295, 376]
378 Ops.STORE dtypes.void [294, 377]
379 Ops.INDEX dtypes.f32 [47, 20]
380 Ops.LOAD dtypes.f32 [379]
381 Ops.MUL dtypes.f16 [299, 229]
382 Ops.CAST dtypes.f32 [381] dtypes.f32
383 Ops.MUL dtypes.f16 [302, 232]
384 Ops.CAST dtypes.f32 [383] dtypes.f32
385 Ops.ADD dtypes.f32 [382, 384]
386 Ops.MUL dtypes.f16 [306, 236]
387 Ops.CAST dtypes.f32 [386] dtypes.f32
388 Ops.ADD dtypes.f32 [385, 387]
389 Ops.MUL dtypes.f16 [310, 240]
390 Ops.CAST dtypes.f32 [389] dtypes.f32
391 Ops.ADD dtypes.f32 [388, 390]
392 Ops.MUL dtypes.f16 [319, 244]
393 Ops.CAST dtypes.f32 [392] dtypes.f32
394 Ops.ADD dtypes.f32 [391, 393]
395 Ops.MUL dtypes.f16 [323, 248]
396 Ops.CAST dtypes.f32 [395] dtypes.f32
397 Ops.ADD dtypes.f32 [394, 396]
398 Ops.MUL dtypes.f16 [327, 252]
399 Ops.CAST dtypes.f32 [398] dtypes.f32
400 Ops.ADD dtypes.f32 [397, 399]
401 Ops.MUL dtypes.f16 [331, 256]
402 Ops.CAST dtypes.f32 [401] dtypes.f32
403 Ops.ADD dtypes.f32 [400, 402]
404 Ops.MUL dtypes.f16 [340, 260]
405 Ops.CAST dtypes.f32 [404] dtypes.f32
406 Ops.ADD dtypes.f32 [403, 405]
407 Ops.MUL dtypes.f16 [344, 264]
408 Ops.CAST dtypes.f32 [407] dtypes.f32
409 Ops.ADD dtypes.f32 [406, 408]
410 Ops.MUL dtypes.f16 [348, 268]
411 Ops.CAST dtypes.f32 [410] dtypes.f32
412 Ops.ADD dtypes.f32 [409, 411]
413 Ops.MUL dtypes.f16 [352, 272]
414 Ops.CAST dtypes.f32 [413] dtypes.f32
415 Ops.ADD dtypes.f32 [412, 414]
416 Ops.MUL dtypes.f16 [361, 276]
417 Ops.CAST dtypes.f32 [416] dtypes.f32
418 Ops.ADD dtypes.f32 [415, 417]
419 Ops.MUL dtypes.f16 [365, 280]
420 Ops.CAST dtypes.f32 [419] dtypes.f32
421 Ops.ADD dtypes.f32 [418, 420]
422 Ops.MUL dtypes.f16 [369, 284]
423 Ops.CAST dtypes.f32 [422] dtypes.f32
424 Ops.ADD dtypes.f32 [421, 423]
425 Ops.MUL dtypes.f16 [373, 288]
426 Ops.CAST dtypes.f32 [425] dtypes.f32
427 Ops.ADD dtypes.f32 [424, 426]
428 Ops.ADD dtypes.f32 [380, 427]
429 Ops.STORE dtypes.void [379, 428]
430 Ops.AFTER dtypes.void [0, 226, 293, 378, 429]
431 Ops.END dtypes.void [430, 46]
432 Ops.AFTER dtypes.f32 [32, 431]
433 Ops.INDEX dtypes.f32 [432, 35]
434 Ops.LOAD dtypes.f32 [433]
435 Ops.CAST dtypes.f16 [434] dtypes.f16
436 Ops.INDEX dtypes.f32 [432, 23]
437 Ops.LOAD dtypes.f32 [436]
438 Ops.CAST dtypes.f16 [437] dtypes.f16
439 Ops.STACK dtypes.f16 [435, 438]
440 Ops.STORE dtypes.void [31, 439]
441 Ops.ADD dtypes.i32 [30, 142]
442 Ops.SHRINK dtypes.f16 [2, 441, 7]
443 Ops.INDEX dtypes.f32 [432, 7]
444 Ops.LOAD dtypes.f32 [443]
445 Ops.CAST dtypes.f16 [444] dtypes.f16
446 Ops.INDEX dtypes.f32 [432, 20]
447 Ops.LOAD dtypes.f32 [446]
448 Ops.CAST dtypes.f16 [447] dtypes.f16
449 Ops.STACK dtypes.f16 [445, 448]
450 Ops.STORE dtypes.void [442, 449]
451 Ops.AFTER dtypes.void [0, 440, 450]
452 Ops.SINK dtypes.void [451] KernelInfo(name="r_4_8_32_2_2_4_2_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), optimized=True)
453 Ops.SINK dtypes.void [451] KernelInfo(name="r_4_8_32_2_2_4_2_2_2_2", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 2)),), estimates=Estimates(ops=524288, lds=532480, mem=24576), optimized=True)
454 Ops.LINEAR dtypes.void [1, 2, 50, 56, 12, 32, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 33, 34, 35, 36, 37, 38, 40, 42, 44, 65, 66, 75, 76, 85, 86, 98, 99, 108, 109, 118, 119, 128, 129, 141, 142, 151, 152, 161, 162, 171, 172, 180, 181, 186, 187, 196, 197, 206, 207, 216, 217, 314, 315, 335, 336, 356, 357, 39, 41, 43, 45, 46, 47, 48, 49, 51, 52, 53, 54, 57, 58, 59, 60, 67, 68, 69, 77, 78, 79, 87, 88, 89, 94, 95, 96, 100, 101, 102, 110, 111, 112, 120, 121, 122, 130, 131, 132, 137, 138, 139, 143, 144, 145, 153, 154, 155, 163, 164, 165, 173, 174, 175, 182, 183, 184, 188, 189, 190, 198, 199, 200, 208, 209, 210, 218, 219, 220, 227, 228, 294, 295, 296, 297, 298, 316, 317, 318, 337, 338, 339, 358, 359, 360, 379, 380, 55, 61, 62, 63, 64, 70, 71, 72, 73, 74, 80, 81, 82, 83, 84, 90, 91, 92, 93, 97, 103, 104, 105, 106, 107, 113, 114, 115, 116, 117, 123, 124, 125, 126, 127, 133, 134, 135, 136, 140, 146, 147, 148, 149, 150, 156, 157, 158, 159, 160, 166, 167, 168, 169, 170, 176, 177, 178, 179, 185, 191, 192, 193, 194, 195, 201, 202, 203, 204, 205, 211, 212, 213, 214, 215, 221, 222, 223, 224, 225, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 226, 293, 378, 429, 430, 431, 432, 433, 434, 436, 437, 443, 444, 446, 447, 30, 31, 435, 438, 439, 441, 442, 445, 448, 449, 440, 450, 451, 453]
455 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\n#include <cuda_fp16.h>\nstruct __align__(8) half4 { half x, y, z, w; }; __device__ half4 make_half4(half x, half y, half z, half w) { half4 r={x, y, z, w}; return r; }\nextern \"C\" __global__ void __launch_bounds__(32) r_4_8_32_2_2_4_2_2_2_2(half* data0_4096, half* data1_4096, half* data2_4096) {\n  float buf0[4];\n  int lidx0 = threadIdx.x; /* 32 */\n  int gidx1 = blockIdx.y; /* 4 */\n  int alu0 = (((lidx0>>2)<<6)+(gidx1<<10));\n  int gidx0 = blockIdx.x; /* 8 */\n  int alu1 = (((lidx0&3)<<1)+(gidx0<<3));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu6 = (alu0+(Lidx0<<4));\n    half4 val0 = (*((half4*)((data1_4096+alu6))));\n    int alu7 = (alu1+(Lidx0<<10));\n    half2 val1 = (*((half2*)((data2_4096+alu7))));\n    half2 val2 = (*((half2*)((data2_4096+(alu7+64)))));\n    half2 val3 = (*((half2*)((data2_4096+(alu7+128)))));\n    half2 val4 = (*((half2*)((data2_4096+(alu7+192)))));\n    half4 val5 = (*((half4*)((data1_4096+(alu6+4)))));\n    half2 val6 = (*((half2*)((data2_4096+(alu7+256)))));\n    half2 val7 = (*((half2*)((data2_4096+(alu7+320)))));\n    half2 val8 = (*((half2*)((data2_4096+(alu7+384)))));\n    half2 val9 = (*((half2*)((data2_4096+(alu7+448)))));\n    half4 val10 = (*((half4*)((data1_4096+(alu6+8)))));\n    half2 val11 = (*((half2*)((data2_4096+(alu7+512)))));\n    half2 val12 = (*((half2*)((data2_4096+(alu7+576)))));\n    half2 val13 = (*((half2*)((data2_4096+(alu7+640)))));\n    half2 val14 = (*((half2*)((data2_4096+(alu7+704)))));\n    half4 val15 = (*((half4*)((data1_4096+(alu6+12)))));\n    half2 val16 = (*((half2*)((data2_4096+(alu7+768)))));\n    half2 val17 = (*((half2*)((data2_4096+(alu7+832)))));\n    half2 val18 = (*((half2*)((data2_4096+(alu7+896)))));\n    half2 val19 = (*((half2*)((data2_4096+(alu7+960)))));\n    half4 val20 = (*((half4*)((data1_4096+(alu6+512)))));\n    half4 val21 = (*((half4*)((data1_4096+(alu6+516)))));\n    half4 val22 = (*((half4*)((data1_4096+(alu6+520)))));\n    half4 val23 = (*((half4*)((data1_4096+(alu6+524)))));\n    *(buf0+0) = ((*(buf0+0))+(((float)((val0.x*val1.x)))+((float)((val0.y*val2.x)))+((float)((val0.z*val3.x)))+((float)((val0.w*val4.x)))+((float)((val5.x*val6.x)))+((float)((val5.y*val7.x)))+((float)((val5.z*val8.x)))+((float)((val5.w*val9.x)))+((float)((val10.x*val11.x)))+((float)((val10.y*val12.x)))+((float)((val10.z*val13.x)))+((float)((val10.w*val14.x)))+((float)((val15.x*val16.x)))+((float)((val15.y*val17.x)))+((float)((val15.z*val18.x)))+((float)((val15.w*val19.x)))));\n    *(buf0+1) = ((*(buf0+1))+(((float)((val0.x*val1.y)))+((float)((val0.y*val2.y)))+((float)((val0.z*val3.y)))+((float)((val0.w*val4.y)))+((float)((val5.x*val6.y)))+((float)((val5.y*val7.y)))+((float)((val5.z*val8.y)))+((float)((val5.w*val9.y)))+((float)((val10.x*val11.y)))+((float)((val10.y*val12.y)))+((float)((val10.z*val13.y)))+((float)((val10.w*val14.y)))+((float)((val15.x*val16.y)))+((float)((val15.y*val17.y)))+((float)((val15.z*val18.y)))+((float)((val15.w*val19.y)))));\n    *(buf0+2) = ((*(buf0+2))+(((float)((val20.x*val1.x)))+((float)((val20.y*val2.x)))+((float)((val20.z*val3.x)))+((float)((val20.w*val4.x)))+((float)((val21.x*val6.x)))+((float)((val21.y*val7.x)))+((float)((val21.z*val8.x)))+((float)((val21.w*val9.x)))+((float)((val22.x*val11.x)))+((float)((val22.y*val12.x)))+((float)((val22.z*val13.x)))+((float)((val22.w*val14.x)))+((float)((val23.x*val16.x)))+((float)((val23.y*val17.x)))+((float)((val23.z*val18.x)))+((float)((val23.w*val19.x)))));\n    *(buf0+3) = ((*(buf0+3))+(((float)((val20.x*val1.y)))+((float)((val20.y*val2.y)))+((float)((val20.z*val3.y)))+((float)((val20.w*val4.y)))+((float)((val21.x*val6.y)))+((float)((val21.y*val7.y)))+((float)((val21.z*val8.y)))+((float)((val21.w*val9.y)))+((float)((val22.x*val11.y)))+((float)((val22.y*val12.y)))+((float)((val22.z*val13.y)))+((float)((val22.w*val14.y)))+((float)((val23.x*val16.y)))+((float)((val23.y*val17.y)))+((float)((val23.z*val18.y)))+((float)((val23.w*val19.y)))));\n  }\n  int alu13 = (alu0+alu1);\n  *((half2*)((data0_4096+alu13))) = make_half2(((half)((*(buf0+0)))),((half)((*(buf0+1)))));\n  *((half2*)((data0_4096+(alu13+512)))) = make_half2(((half)((*(buf0+2)))),((half)((*(buf0+3)))));\n}"
456 Ops.PROGRAM dtypes.void [453, 454, 455] ProgramInfo(global_size=(8, 4, 1), local_size=(32, 1, 1), params=(%2, %50, %56), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
457 Ops.SINK dtypes.void [452, 456]

