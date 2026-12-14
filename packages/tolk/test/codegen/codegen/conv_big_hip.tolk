# tolk D25 D89 D486 D501 golden=0138ed8b0c9fb13e2a3f27a0229ae116
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 57600
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 6
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 1
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 12
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.MUL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 4
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "lidx0"
15 Ops.CONST dtypes.weakint [] 3
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.MUL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [11, 17]
19 Ops.AND dtypes.i32 [5, 7]
20 Ops.CONST dtypes.weakint [] 480
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.MUL dtypes.i32 [19, 21]
23 Ops.CONST dtypes.weakint [] 16
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SPECIAL dtypes.i32 [24] "lidx1"
26 Ops.CONST dtypes.weakint [] 30
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.MUL dtypes.i32 [25, 27]
29 Ops.ADD dtypes.i32 [22, 28]
30 Ops.ADD dtypes.i32 [18, 29]
31 Ops.SPECIAL dtypes.i32 [13] "gidx1"
32 Ops.CONST dtypes.weakint [] 7200
33 Ops.CAST dtypes.i32 [32] dtypes.i32
34 Ops.MUL dtypes.i32 [31, 33]
35 Ops.CONST dtypes.weakint [] 2
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.SPECIAL dtypes.i32 [36] "lidx2"
38 Ops.CONST dtypes.weakint [] 3600
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.MUL dtypes.i32 [37, 39]
41 Ops.ADD dtypes.i32 [34, 40]
42 Ops.ADD dtypes.i32 [30, 41]
43 Ops.SPECIAL dtypes.i32 [36] "gidx2"
44 Ops.CONST dtypes.weakint [] 28800
45 Ops.CAST dtypes.i32 [44] dtypes.i32
46 Ops.MUL dtypes.i32 [43, 45]
47 Ops.ADD dtypes.i32 [42, 46]
48 Ops.INDEX dtypes.f32 [2, 47]
49 Ops.ALLOC dtypes.f32 [9] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
50 Ops.AFTER dtypes.f32 [49, 5, 25, 14, 43, 31, 37]
51 Ops.CONST dtypes.weakint [] 0
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.INDEX dtypes.f32 [50, 52]
54 Ops.CONST dtypes.weakfloat [] 0.0
55 Ops.CAST dtypes.f32 [54] dtypes.f32
56 Ops.STORE dtypes.void [53, 55]
57 Ops.INDEX dtypes.f32 [50, 7]
58 Ops.STORE dtypes.void [57, 55]
59 Ops.INDEX dtypes.f32 [50, 36]
60 Ops.STORE dtypes.void [59, 55]
61 Ops.INDEX dtypes.f32 [50, 16]
62 Ops.STORE dtypes.void [61, 55]
63 Ops.INDEX dtypes.f32 [50, 13]
64 Ops.STORE dtypes.void [63, 55]
65 Ops.CONST dtypes.weakint [] 5
66 Ops.CAST dtypes.i32 [65] dtypes.i32
67 Ops.INDEX dtypes.f32 [50, 66]
68 Ops.STORE dtypes.void [67, 55]
69 Ops.INDEX dtypes.f32 [50, 4]
70 Ops.STORE dtypes.void [69, 55]
71 Ops.CONST dtypes.weakint [] 7
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.INDEX dtypes.f32 [50, 72]
74 Ops.STORE dtypes.void [73, 55]
75 Ops.CONST dtypes.weakint [] 8
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.INDEX dtypes.f32 [50, 76]
78 Ops.STORE dtypes.void [77, 55]
79 Ops.CONST dtypes.weakint [] 9
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.INDEX dtypes.f32 [50, 80]
82 Ops.STORE dtypes.void [81, 55]
83 Ops.CONST dtypes.weakint [] 10
84 Ops.CAST dtypes.i32 [83] dtypes.i32
85 Ops.INDEX dtypes.f32 [50, 84]
86 Ops.STORE dtypes.void [85, 55]
87 Ops.CONST dtypes.weakint [] 11
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.INDEX dtypes.f32 [50, 88]
90 Ops.STORE dtypes.void [89, 55]
91 Ops.RANGE dtypes.i32 [24] (AxisType.WEAK, 0)
92 Ops.AFTER dtypes.f32 [49, 56, 58, 60, 62, 64, 68, 70, 74, 78, 82, 86, 90, 91]
93 Ops.INDEX dtypes.f32 [92, 52]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.CONST dtypes.weakint [] 32768
96 Ops.PARAM dtypes.f32 [95] ParamArg(slot=1, dtype=dtypes.f32)
97 Ops.SHL dtypes.i32 [19, 80]
98 Ops.SHL dtypes.i32 [25, 66]
99 Ops.ADD dtypes.i32 [97, 98]
100 Ops.ADD dtypes.i32 [18, 99]
101 Ops.SHL dtypes.i32 [91, 84]
102 Ops.ADD dtypes.i32 [100, 101]
103 Ops.CONST dtypes.weakint [] 14
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.SHL dtypes.i32 [43, 104]
106 Ops.ADD dtypes.i32 [102, 105]
107 Ops.CONST dtypes.weakint [] 66
108 Ops.CAST dtypes.i32 [107] dtypes.i32
109 Ops.ADD dtypes.i32 [106, 108]
110 Ops.INDEX dtypes.f32 [96, 109]
111 Ops.SHL dtypes.i32 [19, 13]
112 Ops.ADD dtypes.i32 [111, 25]
113 Ops.CMPLT dtypes.bool [112, 27]
114 Ops.SHL dtypes.i32 [8, 36]
115 Ops.ADD dtypes.i32 [114, 14]
116 Ops.CMPLT dtypes.bool [115, 84]
117 Ops.AND dtypes.bool [113, 116]
118 Ops.LOAD dtypes.f32 [110, 55, 117]
119 Ops.CONST dtypes.weakint [] 4608
120 Ops.PARAM dtypes.f32 [119] ParamArg(slot=2, dtype=dtypes.f32)
121 Ops.CONST dtypes.weakint [] 1152
122 Ops.CAST dtypes.i32 [121] dtypes.i32
123 Ops.MUL dtypes.i32 [31, 122]
124 Ops.CONST dtypes.weakint [] 576
125 Ops.CAST dtypes.i32 [124] dtypes.i32
126 Ops.MUL dtypes.i32 [37, 125]
127 Ops.ADD dtypes.i32 [123, 126]
128 Ops.MUL dtypes.i32 [91, 80]
129 Ops.ADD dtypes.i32 [127, 128]
130 Ops.ADD dtypes.i32 [129, 76]
131 Ops.INDEX dtypes.f32 [120, 130]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.CONST dtypes.weakint [] 65
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.ADD dtypes.i32 [106, 134]
136 Ops.INDEX dtypes.f32 [96, 135]
137 Ops.LOAD dtypes.f32 [136, 55, 117]
138 Ops.ADD dtypes.i32 [129, 72]
139 Ops.INDEX dtypes.f32 [120, 138]
140 Ops.LOAD dtypes.f32 [139]
141 Ops.CONST dtypes.weakint [] 64
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [106, 142]
144 Ops.INDEX dtypes.f32 [96, 143]
145 Ops.LOAD dtypes.f32 [144, 55, 117]
146 Ops.ADD dtypes.i32 [129, 4]
147 Ops.INDEX dtypes.f32 [120, 146]
148 Ops.LOAD dtypes.f32 [147]
149 Ops.CONST dtypes.weakint [] 34
150 Ops.CAST dtypes.i32 [149] dtypes.i32
151 Ops.ADD dtypes.i32 [106, 150]
152 Ops.INDEX dtypes.f32 [96, 151]
153 Ops.LOAD dtypes.f32 [152, 55, 117]
154 Ops.ADD dtypes.i32 [129, 66]
155 Ops.INDEX dtypes.f32 [120, 154]
156 Ops.LOAD dtypes.f32 [155]
157 Ops.CONST dtypes.weakint [] 33
158 Ops.CAST dtypes.i32 [157] dtypes.i32
159 Ops.ADD dtypes.i32 [106, 158]
160 Ops.INDEX dtypes.f32 [96, 159]
161 Ops.LOAD dtypes.f32 [160, 55, 117]
162 Ops.ADD dtypes.i32 [129, 13]
163 Ops.INDEX dtypes.f32 [120, 162]
164 Ops.LOAD dtypes.f32 [163]
165 Ops.CONST dtypes.weakint [] 32
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.ADD dtypes.i32 [106, 166]
168 Ops.INDEX dtypes.f32 [96, 167]
169 Ops.LOAD dtypes.f32 [168, 55, 117]
170 Ops.ADD dtypes.i32 [129, 16]
171 Ops.INDEX dtypes.f32 [120, 170]
172 Ops.LOAD dtypes.f32 [171]
173 Ops.ADD dtypes.i32 [106, 36]
174 Ops.INDEX dtypes.f32 [96, 173]
175 Ops.LOAD dtypes.f32 [174, 55, 117]
176 Ops.ADD dtypes.i32 [129, 36]
177 Ops.INDEX dtypes.f32 [120, 176]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.ADD dtypes.i32 [106, 7]
180 Ops.INDEX dtypes.f32 [96, 179]
181 Ops.LOAD dtypes.f32 [180, 55, 117]
182 Ops.ADD dtypes.i32 [129, 7]
183 Ops.INDEX dtypes.f32 [120, 182]
184 Ops.LOAD dtypes.f32 [183]
185 Ops.INDEX dtypes.f32 [96, 106]
186 Ops.LOAD dtypes.f32 [185, 55, 117]
187 Ops.INDEX dtypes.f32 [120, 129]
188 Ops.LOAD dtypes.f32 [187]
189 Ops.MUL dtypes.f32 [186, 188]
190 Ops.MULACC dtypes.f32 [181, 184, 189]
191 Ops.MULACC dtypes.f32 [175, 178, 190]
192 Ops.MULACC dtypes.f32 [169, 172, 191]
193 Ops.MULACC dtypes.f32 [161, 164, 192]
194 Ops.MULACC dtypes.f32 [153, 156, 193]
195 Ops.MULACC dtypes.f32 [145, 148, 194]
196 Ops.MULACC dtypes.f32 [137, 140, 195]
197 Ops.MULACC dtypes.f32 [118, 132, 196]
198 Ops.ADD dtypes.f32 [94, 197]
199 Ops.STORE dtypes.void [93, 198]
200 Ops.INDEX dtypes.f32 [92, 7]
201 Ops.LOAD dtypes.f32 [200]
202 Ops.CONST dtypes.weakint [] 152
203 Ops.CAST dtypes.i32 [202] dtypes.i32
204 Ops.ADD dtypes.i32 [129, 203]
205 Ops.INDEX dtypes.f32 [120, 204]
206 Ops.LOAD dtypes.f32 [205]
207 Ops.CONST dtypes.weakint [] 151
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.ADD dtypes.i32 [129, 208]
210 Ops.INDEX dtypes.f32 [120, 209]
211 Ops.LOAD dtypes.f32 [210]
212 Ops.CONST dtypes.weakint [] 150
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.ADD dtypes.i32 [129, 213]
215 Ops.INDEX dtypes.f32 [120, 214]
216 Ops.LOAD dtypes.f32 [215]
217 Ops.CONST dtypes.weakint [] 149
218 Ops.CAST dtypes.i32 [217] dtypes.i32
219 Ops.ADD dtypes.i32 [129, 218]
220 Ops.INDEX dtypes.f32 [120, 219]
221 Ops.LOAD dtypes.f32 [220]
222 Ops.CONST dtypes.weakint [] 148
223 Ops.CAST dtypes.i32 [222] dtypes.i32
224 Ops.ADD dtypes.i32 [129, 223]
225 Ops.INDEX dtypes.f32 [120, 224]
226 Ops.LOAD dtypes.f32 [225]
227 Ops.CONST dtypes.weakint [] 147
228 Ops.CAST dtypes.i32 [227] dtypes.i32
229 Ops.ADD dtypes.i32 [129, 228]
230 Ops.INDEX dtypes.f32 [120, 229]
231 Ops.LOAD dtypes.f32 [230]
232 Ops.CONST dtypes.weakint [] 146
233 Ops.CAST dtypes.i32 [232] dtypes.i32
234 Ops.ADD dtypes.i32 [129, 233]
235 Ops.INDEX dtypes.f32 [120, 234]
236 Ops.LOAD dtypes.f32 [235]
237 Ops.CONST dtypes.weakint [] 145
238 Ops.CAST dtypes.i32 [237] dtypes.i32
239 Ops.ADD dtypes.i32 [129, 238]
240 Ops.INDEX dtypes.f32 [120, 239]
241 Ops.LOAD dtypes.f32 [240]
242 Ops.CONST dtypes.weakint [] 144
243 Ops.CAST dtypes.i32 [242] dtypes.i32
244 Ops.ADD dtypes.i32 [129, 243]
245 Ops.INDEX dtypes.f32 [120, 244]
246 Ops.LOAD dtypes.f32 [245]
247 Ops.MUL dtypes.f32 [186, 246]
248 Ops.MULACC dtypes.f32 [181, 241, 247]
249 Ops.MULACC dtypes.f32 [175, 236, 248]
250 Ops.MULACC dtypes.f32 [169, 231, 249]
251 Ops.MULACC dtypes.f32 [161, 226, 250]
252 Ops.MULACC dtypes.f32 [153, 221, 251]
253 Ops.MULACC dtypes.f32 [145, 216, 252]
254 Ops.MULACC dtypes.f32 [137, 211, 253]
255 Ops.MULACC dtypes.f32 [118, 206, 254]
256 Ops.ADD dtypes.f32 [201, 255]
257 Ops.STORE dtypes.void [200, 256]
258 Ops.INDEX dtypes.f32 [92, 36]
259 Ops.LOAD dtypes.f32 [258]
260 Ops.CONST dtypes.weakint [] 296
261 Ops.CAST dtypes.i32 [260] dtypes.i32
262 Ops.ADD dtypes.i32 [129, 261]
263 Ops.INDEX dtypes.f32 [120, 262]
264 Ops.LOAD dtypes.f32 [263]
265 Ops.CONST dtypes.weakint [] 295
266 Ops.CAST dtypes.i32 [265] dtypes.i32
267 Ops.ADD dtypes.i32 [129, 266]
268 Ops.INDEX dtypes.f32 [120, 267]
269 Ops.LOAD dtypes.f32 [268]
270 Ops.CONST dtypes.weakint [] 294
271 Ops.CAST dtypes.i32 [270] dtypes.i32
272 Ops.ADD dtypes.i32 [129, 271]
273 Ops.INDEX dtypes.f32 [120, 272]
274 Ops.LOAD dtypes.f32 [273]
275 Ops.CONST dtypes.weakint [] 293
276 Ops.CAST dtypes.i32 [275] dtypes.i32
277 Ops.ADD dtypes.i32 [129, 276]
278 Ops.INDEX dtypes.f32 [120, 277]
279 Ops.LOAD dtypes.f32 [278]
280 Ops.CONST dtypes.weakint [] 292
281 Ops.CAST dtypes.i32 [280] dtypes.i32
282 Ops.ADD dtypes.i32 [129, 281]
283 Ops.INDEX dtypes.f32 [120, 282]
284 Ops.LOAD dtypes.f32 [283]
285 Ops.CONST dtypes.weakint [] 291
286 Ops.CAST dtypes.i32 [285] dtypes.i32
287 Ops.ADD dtypes.i32 [129, 286]
288 Ops.INDEX dtypes.f32 [120, 287]
289 Ops.LOAD dtypes.f32 [288]
290 Ops.CONST dtypes.weakint [] 290
291 Ops.CAST dtypes.i32 [290] dtypes.i32
292 Ops.ADD dtypes.i32 [129, 291]
293 Ops.INDEX dtypes.f32 [120, 292]
294 Ops.LOAD dtypes.f32 [293]
295 Ops.CONST dtypes.weakint [] 289
296 Ops.CAST dtypes.i32 [295] dtypes.i32
297 Ops.ADD dtypes.i32 [129, 296]
298 Ops.INDEX dtypes.f32 [120, 297]
299 Ops.LOAD dtypes.f32 [298]
300 Ops.CONST dtypes.weakint [] 288
301 Ops.CAST dtypes.i32 [300] dtypes.i32
302 Ops.ADD dtypes.i32 [129, 301]
303 Ops.INDEX dtypes.f32 [120, 302]
304 Ops.LOAD dtypes.f32 [303]
305 Ops.MUL dtypes.f32 [186, 304]
306 Ops.MULACC dtypes.f32 [181, 299, 305]
307 Ops.MULACC dtypes.f32 [175, 294, 306]
308 Ops.MULACC dtypes.f32 [169, 289, 307]
309 Ops.MULACC dtypes.f32 [161, 284, 308]
310 Ops.MULACC dtypes.f32 [153, 279, 309]
311 Ops.MULACC dtypes.f32 [145, 274, 310]
312 Ops.MULACC dtypes.f32 [137, 269, 311]
313 Ops.MULACC dtypes.f32 [118, 264, 312]
314 Ops.ADD dtypes.f32 [259, 313]
315 Ops.STORE dtypes.void [258, 314]
316 Ops.INDEX dtypes.f32 [92, 16]
317 Ops.LOAD dtypes.f32 [316]
318 Ops.CONST dtypes.weakint [] 440
319 Ops.CAST dtypes.i32 [318] dtypes.i32
320 Ops.ADD dtypes.i32 [129, 319]
321 Ops.INDEX dtypes.f32 [120, 320]
322 Ops.LOAD dtypes.f32 [321]
323 Ops.CONST dtypes.weakint [] 439
324 Ops.CAST dtypes.i32 [323] dtypes.i32
325 Ops.ADD dtypes.i32 [129, 324]
326 Ops.INDEX dtypes.f32 [120, 325]
327 Ops.LOAD dtypes.f32 [326]
328 Ops.CONST dtypes.weakint [] 438
329 Ops.CAST dtypes.i32 [328] dtypes.i32
330 Ops.ADD dtypes.i32 [129, 329]
331 Ops.INDEX dtypes.f32 [120, 330]
332 Ops.LOAD dtypes.f32 [331]
333 Ops.CONST dtypes.weakint [] 437
334 Ops.CAST dtypes.i32 [333] dtypes.i32
335 Ops.ADD dtypes.i32 [129, 334]
336 Ops.INDEX dtypes.f32 [120, 335]
337 Ops.LOAD dtypes.f32 [336]
338 Ops.CONST dtypes.weakint [] 436
339 Ops.CAST dtypes.i32 [338] dtypes.i32
340 Ops.ADD dtypes.i32 [129, 339]
341 Ops.INDEX dtypes.f32 [120, 340]
342 Ops.LOAD dtypes.f32 [341]
343 Ops.CONST dtypes.weakint [] 435
344 Ops.CAST dtypes.i32 [343] dtypes.i32
345 Ops.ADD dtypes.i32 [129, 344]
346 Ops.INDEX dtypes.f32 [120, 345]
347 Ops.LOAD dtypes.f32 [346]
348 Ops.CONST dtypes.weakint [] 434
349 Ops.CAST dtypes.i32 [348] dtypes.i32
350 Ops.ADD dtypes.i32 [129, 349]
351 Ops.INDEX dtypes.f32 [120, 350]
352 Ops.LOAD dtypes.f32 [351]
353 Ops.CONST dtypes.weakint [] 433
354 Ops.CAST dtypes.i32 [353] dtypes.i32
355 Ops.ADD dtypes.i32 [129, 354]
356 Ops.INDEX dtypes.f32 [120, 355]
357 Ops.LOAD dtypes.f32 [356]
358 Ops.CONST dtypes.weakint [] 432
359 Ops.CAST dtypes.i32 [358] dtypes.i32
360 Ops.ADD dtypes.i32 [129, 359]
361 Ops.INDEX dtypes.f32 [120, 360]
362 Ops.LOAD dtypes.f32 [361]
363 Ops.MUL dtypes.f32 [186, 362]
364 Ops.MULACC dtypes.f32 [181, 357, 363]
365 Ops.MULACC dtypes.f32 [175, 352, 364]
366 Ops.MULACC dtypes.f32 [169, 347, 365]
367 Ops.MULACC dtypes.f32 [161, 342, 366]
368 Ops.MULACC dtypes.f32 [153, 337, 367]
369 Ops.MULACC dtypes.f32 [145, 332, 368]
370 Ops.MULACC dtypes.f32 [137, 327, 369]
371 Ops.MULACC dtypes.f32 [118, 322, 370]
372 Ops.ADD dtypes.f32 [317, 371]
373 Ops.STORE dtypes.void [316, 372]
374 Ops.INDEX dtypes.f32 [92, 13]
375 Ops.LOAD dtypes.f32 [374]
376 Ops.CONST dtypes.weakint [] 67
377 Ops.CAST dtypes.i32 [376] dtypes.i32
378 Ops.ADD dtypes.i32 [106, 377]
379 Ops.INDEX dtypes.f32 [96, 378]
380 Ops.LOAD dtypes.f32 [379, 55, 117]
381 Ops.CONST dtypes.weakint [] 35
382 Ops.CAST dtypes.i32 [381] dtypes.i32
383 Ops.ADD dtypes.i32 [106, 382]
384 Ops.INDEX dtypes.f32 [96, 383]
385 Ops.LOAD dtypes.f32 [384, 55, 117]
386 Ops.ADD dtypes.i32 [106, 16]
387 Ops.INDEX dtypes.f32 [96, 386]
388 Ops.LOAD dtypes.f32 [387, 55, 117]
389 Ops.MUL dtypes.f32 [181, 188]
390 Ops.MULACC dtypes.f32 [175, 184, 389]
391 Ops.MULACC dtypes.f32 [388, 178, 390]
392 Ops.MULACC dtypes.f32 [161, 172, 391]
393 Ops.MULACC dtypes.f32 [153, 164, 392]
394 Ops.MULACC dtypes.f32 [385, 156, 393]
395 Ops.MULACC dtypes.f32 [137, 148, 394]
396 Ops.MULACC dtypes.f32 [118, 140, 395]
397 Ops.MULACC dtypes.f32 [380, 132, 396]
398 Ops.ADD dtypes.f32 [375, 397]
399 Ops.STORE dtypes.void [374, 398]
400 Ops.INDEX dtypes.f32 [92, 66]
401 Ops.LOAD dtypes.f32 [400]
402 Ops.MUL dtypes.f32 [181, 246]
403 Ops.MULACC dtypes.f32 [175, 241, 402]
404 Ops.MULACC dtypes.f32 [388, 236, 403]
405 Ops.MULACC dtypes.f32 [161, 231, 404]
406 Ops.MULACC dtypes.f32 [153, 226, 405]
407 Ops.MULACC dtypes.f32 [385, 221, 406]
408 Ops.MULACC dtypes.f32 [137, 216, 407]
409 Ops.MULACC dtypes.f32 [118, 211, 408]
410 Ops.MULACC dtypes.f32 [380, 206, 409]
411 Ops.ADD dtypes.f32 [401, 410]
412 Ops.STORE dtypes.void [400, 411]
413 Ops.INDEX dtypes.f32 [92, 4]
414 Ops.LOAD dtypes.f32 [413]
415 Ops.MUL dtypes.f32 [181, 304]
416 Ops.MULACC dtypes.f32 [175, 299, 415]
417 Ops.MULACC dtypes.f32 [388, 294, 416]
418 Ops.MULACC dtypes.f32 [161, 289, 417]
419 Ops.MULACC dtypes.f32 [153, 284, 418]
420 Ops.MULACC dtypes.f32 [385, 279, 419]
421 Ops.MULACC dtypes.f32 [137, 274, 420]
422 Ops.MULACC dtypes.f32 [118, 269, 421]
423 Ops.MULACC dtypes.f32 [380, 264, 422]
424 Ops.ADD dtypes.f32 [414, 423]
425 Ops.STORE dtypes.void [413, 424]
426 Ops.INDEX dtypes.f32 [92, 72]
427 Ops.LOAD dtypes.f32 [426]
428 Ops.MUL dtypes.f32 [181, 362]
429 Ops.MULACC dtypes.f32 [175, 357, 428]
430 Ops.MULACC dtypes.f32 [388, 352, 429]
431 Ops.MULACC dtypes.f32 [161, 347, 430]
432 Ops.MULACC dtypes.f32 [153, 342, 431]
433 Ops.MULACC dtypes.f32 [385, 337, 432]
434 Ops.MULACC dtypes.f32 [137, 332, 433]
435 Ops.MULACC dtypes.f32 [118, 327, 434]
436 Ops.MULACC dtypes.f32 [380, 322, 435]
437 Ops.ADD dtypes.f32 [427, 436]
438 Ops.STORE dtypes.void [426, 437]
439 Ops.INDEX dtypes.f32 [92, 76]
440 Ops.LOAD dtypes.f32 [439]
441 Ops.CONST dtypes.weakint [] 68
442 Ops.CAST dtypes.i32 [441] dtypes.i32
443 Ops.ADD dtypes.i32 [106, 442]
444 Ops.INDEX dtypes.f32 [96, 443]
445 Ops.LOAD dtypes.f32 [444, 55, 117]
446 Ops.CONST dtypes.weakint [] 36
447 Ops.CAST dtypes.i32 [446] dtypes.i32
448 Ops.ADD dtypes.i32 [106, 447]
449 Ops.INDEX dtypes.f32 [96, 448]
450 Ops.LOAD dtypes.f32 [449, 55, 117]
451 Ops.ADD dtypes.i32 [106, 13]
452 Ops.INDEX dtypes.f32 [96, 451]
453 Ops.LOAD dtypes.f32 [452, 55, 117]
454 Ops.MUL dtypes.f32 [175, 188]
455 Ops.MULACC dtypes.f32 [388, 184, 454]
456 Ops.MULACC dtypes.f32 [453, 178, 455]
457 Ops.MULACC dtypes.f32 [153, 172, 456]
458 Ops.MULACC dtypes.f32 [385, 164, 457]
459 Ops.MULACC dtypes.f32 [450, 156, 458]
460 Ops.MULACC dtypes.f32 [118, 148, 459]
461 Ops.MULACC dtypes.f32 [380, 140, 460]
462 Ops.MULACC dtypes.f32 [445, 132, 461]
463 Ops.ADD dtypes.f32 [440, 462]
464 Ops.STORE dtypes.void [439, 463]
465 Ops.INDEX dtypes.f32 [92, 80]
466 Ops.LOAD dtypes.f32 [465]
467 Ops.MUL dtypes.f32 [175, 246]
468 Ops.MULACC dtypes.f32 [388, 241, 467]
469 Ops.MULACC dtypes.f32 [453, 236, 468]
470 Ops.MULACC dtypes.f32 [153, 231, 469]
471 Ops.MULACC dtypes.f32 [385, 226, 470]
472 Ops.MULACC dtypes.f32 [450, 221, 471]
473 Ops.MULACC dtypes.f32 [118, 216, 472]
474 Ops.MULACC dtypes.f32 [380, 211, 473]
475 Ops.MULACC dtypes.f32 [445, 206, 474]
476 Ops.ADD dtypes.f32 [466, 475]
477 Ops.STORE dtypes.void [465, 476]
478 Ops.INDEX dtypes.f32 [92, 84]
479 Ops.LOAD dtypes.f32 [478]
480 Ops.MUL dtypes.f32 [175, 304]
481 Ops.MULACC dtypes.f32 [388, 299, 480]
482 Ops.MULACC dtypes.f32 [453, 294, 481]
483 Ops.MULACC dtypes.f32 [153, 289, 482]
484 Ops.MULACC dtypes.f32 [385, 284, 483]
485 Ops.MULACC dtypes.f32 [450, 279, 484]
486 Ops.MULACC dtypes.f32 [118, 274, 485]
487 Ops.MULACC dtypes.f32 [380, 269, 486]
488 Ops.MULACC dtypes.f32 [445, 264, 487]
489 Ops.ADD dtypes.f32 [479, 488]
490 Ops.STORE dtypes.void [478, 489]
491 Ops.INDEX dtypes.f32 [92, 88]
492 Ops.LOAD dtypes.f32 [491]
493 Ops.MUL dtypes.f32 [175, 362]
494 Ops.MULACC dtypes.f32 [388, 357, 493]
495 Ops.MULACC dtypes.f32 [453, 352, 494]
496 Ops.MULACC dtypes.f32 [153, 347, 495]
497 Ops.MULACC dtypes.f32 [385, 342, 496]
498 Ops.MULACC dtypes.f32 [450, 337, 497]
499 Ops.MULACC dtypes.f32 [118, 332, 498]
500 Ops.MULACC dtypes.f32 [380, 327, 499]
501 Ops.MULACC dtypes.f32 [445, 322, 500]
502 Ops.ADD dtypes.f32 [492, 501]
503 Ops.STORE dtypes.void [491, 502]
504 Ops.AFTER dtypes.void [0, 199, 257, 315, 373, 399, 412, 425, 438, 464, 477, 490, 503]
505 Ops.END dtypes.void [504, 91]
506 Ops.AFTER dtypes.f32 [49, 505]
507 Ops.INDEX dtypes.f32 [506, 52]
508 Ops.LOAD dtypes.f32 [507]
509 Ops.STORE dtypes.void [48, 508, 117]
510 Ops.CONST dtypes.weakint [] 900
511 Ops.CAST dtypes.i32 [510] dtypes.i32
512 Ops.ADD dtypes.i32 [47, 511]
513 Ops.INDEX dtypes.f32 [2, 512]
514 Ops.INDEX dtypes.f32 [506, 7]
515 Ops.LOAD dtypes.f32 [514]
516 Ops.STORE dtypes.void [513, 515, 117]
517 Ops.CONST dtypes.weakint [] 1800
518 Ops.CAST dtypes.i32 [517] dtypes.i32
519 Ops.ADD dtypes.i32 [47, 518]
520 Ops.INDEX dtypes.f32 [2, 519]
521 Ops.INDEX dtypes.f32 [506, 36]
522 Ops.LOAD dtypes.f32 [521]
523 Ops.STORE dtypes.void [520, 522, 117]
524 Ops.CONST dtypes.weakint [] 2700
525 Ops.CAST dtypes.i32 [524] dtypes.i32
526 Ops.ADD dtypes.i32 [47, 525]
527 Ops.INDEX dtypes.f32 [2, 526]
528 Ops.INDEX dtypes.f32 [506, 16]
529 Ops.LOAD dtypes.f32 [528]
530 Ops.STORE dtypes.void [527, 529, 117]
531 Ops.ADD dtypes.i32 [47, 7]
532 Ops.INDEX dtypes.f32 [2, 531]
533 Ops.INDEX dtypes.f32 [506, 13]
534 Ops.LOAD dtypes.f32 [533]
535 Ops.STORE dtypes.void [532, 534, 117]
536 Ops.CONST dtypes.weakint [] 901
537 Ops.CAST dtypes.i32 [536] dtypes.i32
538 Ops.ADD dtypes.i32 [47, 537]
539 Ops.INDEX dtypes.f32 [2, 538]
540 Ops.INDEX dtypes.f32 [506, 66]
541 Ops.LOAD dtypes.f32 [540]
542 Ops.STORE dtypes.void [539, 541, 117]
543 Ops.CONST dtypes.weakint [] 1801
544 Ops.CAST dtypes.i32 [543] dtypes.i32
545 Ops.ADD dtypes.i32 [47, 544]
546 Ops.INDEX dtypes.f32 [2, 545]
547 Ops.INDEX dtypes.f32 [506, 4]
548 Ops.LOAD dtypes.f32 [547]
549 Ops.STORE dtypes.void [546, 548, 117]
550 Ops.CONST dtypes.weakint [] 2701
551 Ops.CAST dtypes.i32 [550] dtypes.i32
552 Ops.ADD dtypes.i32 [47, 551]
553 Ops.INDEX dtypes.f32 [2, 552]
554 Ops.INDEX dtypes.f32 [506, 72]
555 Ops.LOAD dtypes.f32 [554]
556 Ops.STORE dtypes.void [553, 555, 117]
557 Ops.ADD dtypes.i32 [47, 36]
558 Ops.INDEX dtypes.f32 [2, 557]
559 Ops.INDEX dtypes.f32 [506, 76]
560 Ops.LOAD dtypes.f32 [559]
561 Ops.STORE dtypes.void [558, 560, 117]
562 Ops.CONST dtypes.weakint [] 902
563 Ops.CAST dtypes.i32 [562] dtypes.i32
564 Ops.ADD dtypes.i32 [47, 563]
565 Ops.INDEX dtypes.f32 [2, 564]
566 Ops.INDEX dtypes.f32 [506, 80]
567 Ops.LOAD dtypes.f32 [566]
568 Ops.STORE dtypes.void [565, 567, 117]
569 Ops.CONST dtypes.weakint [] 1802
570 Ops.CAST dtypes.i32 [569] dtypes.i32
571 Ops.ADD dtypes.i32 [47, 570]
572 Ops.INDEX dtypes.f32 [2, 571]
573 Ops.INDEX dtypes.f32 [506, 84]
574 Ops.LOAD dtypes.f32 [573]
575 Ops.STORE dtypes.void [572, 574, 117]
576 Ops.CONST dtypes.weakint [] 2702
577 Ops.CAST dtypes.i32 [576] dtypes.i32
578 Ops.ADD dtypes.i32 [47, 577]
579 Ops.INDEX dtypes.f32 [2, 578]
580 Ops.INDEX dtypes.f32 [506, 88]
581 Ops.LOAD dtypes.f32 [580]
582 Ops.STORE dtypes.void [579, 581, 117]
583 Ops.AFTER dtypes.void [0, 509, 516, 523, 530, 535, 542, 549, 556, 561, 568, 575, 582]
584 Ops.SINK dtypes.void [583] KernelInfo(name="r_2_4_2_3_4_16_2_3_4_16_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=3, arg=4), Opt(op=OptOps.SPLIT, axis=3, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=2, arg=16), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL))), optimized=True)
585 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=0, dtype=dtypes.f32, addrspace=AddrSpace.REG)
586 Ops.AFTER dtypes.f32 [585, 5, 25, 14, 43, 31, 37]
587 Ops.INDEX dtypes.f32 [586, 52]
588 Ops.STORE dtypes.void [587, 55]
589 Ops.INDEX dtypes.f32 [586, 7]
590 Ops.STORE dtypes.void [589, 55]
591 Ops.INDEX dtypes.f32 [586, 36]
592 Ops.STORE dtypes.void [591, 55]
593 Ops.INDEX dtypes.f32 [586, 16]
594 Ops.STORE dtypes.void [593, 55]
595 Ops.INDEX dtypes.f32 [586, 13]
596 Ops.STORE dtypes.void [595, 55]
597 Ops.INDEX dtypes.f32 [586, 66]
598 Ops.STORE dtypes.void [597, 55]
599 Ops.INDEX dtypes.f32 [586, 4]
600 Ops.STORE dtypes.void [599, 55]
601 Ops.INDEX dtypes.f32 [586, 72]
602 Ops.STORE dtypes.void [601, 55]
603 Ops.INDEX dtypes.f32 [586, 76]
604 Ops.STORE dtypes.void [603, 55]
605 Ops.INDEX dtypes.f32 [586, 80]
606 Ops.STORE dtypes.void [605, 55]
607 Ops.INDEX dtypes.f32 [586, 84]
608 Ops.STORE dtypes.void [607, 55]
609 Ops.INDEX dtypes.f32 [586, 88]
610 Ops.STORE dtypes.void [609, 55]
611 Ops.AFTER dtypes.f32 [585, 588, 590, 592, 594, 596, 598, 600, 602, 604, 606, 608, 610, 91]
612 Ops.INDEX dtypes.f32 [611, 52]
613 Ops.LOAD dtypes.f32 [612]
614 Ops.ADD dtypes.f32 [613, 197]
615 Ops.STORE dtypes.void [612, 614]
616 Ops.INDEX dtypes.f32 [611, 7]
617 Ops.LOAD dtypes.f32 [616]
618 Ops.ADD dtypes.f32 [617, 255]
619 Ops.STORE dtypes.void [616, 618]
620 Ops.INDEX dtypes.f32 [611, 36]
621 Ops.LOAD dtypes.f32 [620]
622 Ops.ADD dtypes.f32 [621, 313]
623 Ops.STORE dtypes.void [620, 622]
624 Ops.INDEX dtypes.f32 [611, 16]
625 Ops.LOAD dtypes.f32 [624]
626 Ops.ADD dtypes.f32 [625, 371]
627 Ops.STORE dtypes.void [624, 626]
628 Ops.INDEX dtypes.f32 [611, 13]
629 Ops.LOAD dtypes.f32 [628]
630 Ops.ADD dtypes.f32 [629, 397]
631 Ops.STORE dtypes.void [628, 630]
632 Ops.INDEX dtypes.f32 [611, 66]
633 Ops.LOAD dtypes.f32 [632]
634 Ops.ADD dtypes.f32 [633, 410]
635 Ops.STORE dtypes.void [632, 634]
636 Ops.INDEX dtypes.f32 [611, 4]
637 Ops.LOAD dtypes.f32 [636]
638 Ops.ADD dtypes.f32 [637, 423]
639 Ops.STORE dtypes.void [636, 638]
640 Ops.INDEX dtypes.f32 [611, 72]
641 Ops.LOAD dtypes.f32 [640]
642 Ops.ADD dtypes.f32 [641, 436]
643 Ops.STORE dtypes.void [640, 642]
644 Ops.INDEX dtypes.f32 [611, 76]
645 Ops.LOAD dtypes.f32 [644]
646 Ops.ADD dtypes.f32 [645, 462]
647 Ops.STORE dtypes.void [644, 646]
648 Ops.INDEX dtypes.f32 [611, 80]
649 Ops.LOAD dtypes.f32 [648]
650 Ops.ADD dtypes.f32 [649, 475]
651 Ops.STORE dtypes.void [648, 650]
652 Ops.INDEX dtypes.f32 [611, 84]
653 Ops.LOAD dtypes.f32 [652]
654 Ops.ADD dtypes.f32 [653, 488]
655 Ops.STORE dtypes.void [652, 654]
656 Ops.INDEX dtypes.f32 [611, 88]
657 Ops.LOAD dtypes.f32 [656]
658 Ops.ADD dtypes.f32 [657, 501]
659 Ops.STORE dtypes.void [656, 658]
660 Ops.AFTER dtypes.void [0, 615, 619, 623, 627, 631, 635, 639, 643, 647, 651, 655, 659]
661 Ops.END dtypes.void [660, 91]
662 Ops.AFTER dtypes.f32 [585, 661]
663 Ops.INDEX dtypes.f32 [662, 52]
664 Ops.LOAD dtypes.f32 [663]
665 Ops.STORE dtypes.void [48, 664]
666 Ops.INDEX dtypes.f32 [662, 7]
667 Ops.LOAD dtypes.f32 [666]
668 Ops.STORE dtypes.void [513, 667]
669 Ops.INDEX dtypes.f32 [662, 36]
670 Ops.LOAD dtypes.f32 [669]
671 Ops.STORE dtypes.void [520, 670]
672 Ops.INDEX dtypes.f32 [662, 16]
673 Ops.LOAD dtypes.f32 [672]
674 Ops.STORE dtypes.void [527, 673]
675 Ops.INDEX dtypes.f32 [662, 13]
676 Ops.LOAD dtypes.f32 [675]
677 Ops.STORE dtypes.void [532, 676]
678 Ops.INDEX dtypes.f32 [662, 66]
679 Ops.LOAD dtypes.f32 [678]
680 Ops.STORE dtypes.void [539, 679]
681 Ops.INDEX dtypes.f32 [662, 4]
682 Ops.LOAD dtypes.f32 [681]
683 Ops.STORE dtypes.void [546, 682]
684 Ops.INDEX dtypes.f32 [662, 72]
685 Ops.LOAD dtypes.f32 [684]
686 Ops.STORE dtypes.void [553, 685]
687 Ops.INDEX dtypes.f32 [662, 76]
688 Ops.LOAD dtypes.f32 [687]
689 Ops.STORE dtypes.void [558, 688]
690 Ops.INDEX dtypes.f32 [662, 80]
691 Ops.LOAD dtypes.f32 [690]
692 Ops.STORE dtypes.void [565, 691]
693 Ops.INDEX dtypes.f32 [662, 84]
694 Ops.LOAD dtypes.f32 [693]
695 Ops.STORE dtypes.void [572, 694]
696 Ops.INDEX dtypes.f32 [662, 88]
697 Ops.LOAD dtypes.f32 [696]
698 Ops.STORE dtypes.void [579, 697]
699 Ops.AFTER dtypes.void [0, 665, 668, 671, 674, 677, 680, 683, 686, 689, 692, 695, 698]
700 Ops.SINK dtypes.void [699] KernelInfo(name="r_2_4_2_3_4_16_2_3_4_16_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=3, arg=4), Opt(op=OptOps.SPLIT, axis=3, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=2, arg=16), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL))), estimates=Estimates(ops=21276672, lds=20348928, mem=379904), optimized=True)
701 Ops.IF dtypes.void [117, 532]
702 Ops.ENDIF dtypes.void [701]
703 Ops.IF dtypes.void [117, 520]
704 Ops.ENDIF dtypes.void [703]
705 Ops.IF dtypes.void [117, 546]
706 Ops.ENDIF dtypes.void [705]
707 Ops.IF dtypes.void [117, 572]
708 Ops.ENDIF dtypes.void [707]
709 Ops.IF dtypes.void [117, 558]
710 Ops.ENDIF dtypes.void [709]
711 Ops.IF dtypes.void [117, 527]
712 Ops.ENDIF dtypes.void [711]
713 Ops.IF dtypes.void [117, 553]
714 Ops.ENDIF dtypes.void [713]
715 Ops.IF dtypes.void [117, 579]
716 Ops.ENDIF dtypes.void [715]
717 Ops.IF dtypes.void [117, 513]
718 Ops.ENDIF dtypes.void [717]
719 Ops.IF dtypes.void [117, 539]
720 Ops.ENDIF dtypes.void [719]
721 Ops.IF dtypes.void [117, 565]
722 Ops.ENDIF dtypes.void [721]
723 Ops.IF dtypes.void [117, 48]
724 Ops.ENDIF dtypes.void [723]
725 Ops.LINEAR dtypes.void [1, 2, 95, 96, 119, 120, 9, 585, 3, 4, 5, 12, 13, 31, 35, 36, 43, 14, 23, 24, 25, 37, 586, 0, 51, 52, 587, 6, 7, 589, 83, 84, 607, 87, 88, 609, 591, 15, 16, 593, 595, 65, 66, 597, 599, 71, 72, 601, 75, 76, 603, 79, 80, 605, 54, 55, 121, 122, 10, 103, 104, 242, 243, 237, 238, 232, 233, 227, 228, 222, 223, 217, 218, 212, 213, 207, 208, 202, 203, 300, 301, 295, 296, 290, 291, 285, 286, 280, 281, 275, 276, 270, 271, 265, 266, 260, 261, 26, 27, 165, 166, 157, 158, 149, 150, 381, 382, 446, 447, 358, 359, 353, 354, 348, 349, 343, 344, 338, 339, 333, 334, 328, 329, 323, 324, 318, 319, 124, 125, 141, 142, 133, 134, 107, 108, 376, 377, 441, 442, 17, 8, 11, 18, 98, 19, 97, 99, 100, 123, 126, 127, 114, 115, 111, 112, 105, 116, 113, 117, 588, 590, 608, 610, 592, 594, 596, 598, 600, 602, 604, 606, 91, 101, 102, 106, 179, 180, 181, 173, 174, 175, 386, 387, 388, 167, 168, 169, 159, 160, 161, 151, 152, 153, 383, 384, 385, 448, 449, 450, 451, 452, 453, 143, 144, 145, 135, 136, 137, 109, 110, 118, 378, 379, 380, 443, 444, 445, 185, 186, 128, 129, 182, 183, 184, 244, 245, 246, 239, 240, 241, 234, 235, 236, 229, 230, 231, 224, 225, 226, 219, 220, 221, 214, 215, 216, 209, 210, 211, 204, 205, 206, 176, 177, 178, 302, 303, 304, 297, 298, 299, 292, 293, 294, 287, 288, 289, 282, 283, 284, 277, 278, 279, 272, 273, 274, 267, 268, 269, 262, 263, 264, 170, 171, 172, 162, 163, 164, 360, 361, 362, 355, 356, 357, 350, 351, 352, 345, 346, 347, 340, 341, 342, 335, 336, 337, 330, 331, 332, 325, 326, 327, 320, 321, 322, 154, 155, 156, 146, 147, 148, 138, 139, 140, 130, 131, 132, 187, 188, 611, 612, 613, 616, 617, 652, 653, 656, 657, 620, 621, 624, 625, 628, 629, 632, 633, 636, 637, 640, 641, 644, 645, 648, 649, 189, 190, 191, 192, 193, 194, 195, 196, 197, 614, 247, 248, 249, 250, 251, 252, 253, 254, 255, 618, 480, 481, 482, 483, 484, 485, 486, 487, 488, 654, 493, 494, 495, 496, 497, 498, 499, 500, 501, 658, 305, 306, 307, 308, 309, 310, 311, 312, 313, 622, 363, 364, 365, 366, 367, 368, 369, 370, 371, 626, 389, 390, 391, 392, 393, 394, 395, 396, 397, 630, 402, 403, 404, 405, 406, 407, 408, 409, 410, 634, 415, 416, 417, 418, 419, 420, 421, 422, 423, 638, 428, 429, 430, 431, 432, 433, 434, 435, 436, 642, 454, 455, 456, 457, 458, 459, 460, 461, 462, 646, 467, 468, 469, 470, 471, 472, 473, 474, 475, 650, 615, 619, 655, 659, 623, 627, 631, 635, 639, 643, 647, 651, 660, 661, 662, 663, 664, 666, 667, 693, 694, 696, 697, 669, 670, 672, 673, 675, 676, 678, 679, 681, 682, 684, 685, 687, 688, 690, 691, 44, 45, 38, 39, 20, 21, 32, 33, 28, 22, 29, 30, 34, 40, 41, 42, 46, 47, 531, 532, 517, 518, 519, 520, 543, 544, 545, 546, 569, 570, 571, 572, 557, 558, 524, 525, 526, 527, 550, 551, 552, 553, 576, 577, 578, 579, 510, 511, 512, 513, 536, 537, 538, 539, 562, 563, 564, 565, 48, 701, 677, 702, 703, 671, 704, 705, 683, 706, 707, 695, 708, 709, 689, 710, 711, 674, 712, 713, 686, 714, 715, 698, 716, 717, 668, 718, 719, 680, 720, 721, 692, 722, 723, 665, 724, 699, 700]
726 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) r_2_4_2_3_4_16_2_3_4_16_3_3(float* data0_57600, float* data1_32768, float* data2_4608) {\n  float buf0[12];\n  int gidx0 = __ockl_get_group_id(0); /* 6 */\n  int gidx1 = __ockl_get_group_id(1); /* 4 */\n  int gidx2 = __ockl_get_group_id(2); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  int lidx2 = __ockl_get_local_id(2); /* 2 */\n  int alu0 = (gidx0>>1);\n  int alu1 = ((alu0*12)+(lidx0*3));\n  int alu2 = (gidx0&1);\n  bool alu3 = ((((alu2<<4)+lidx1)<30)&(((alu0<<2)+lidx0)<10));\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+10) = 0.0f;\n  *(buf0+11) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  *(buf0+4) = 0.0f;\n  *(buf0+5) = 0.0f;\n  *(buf0+6) = 0.0f;\n  *(buf0+7) = 0.0f;\n  *(buf0+8) = 0.0f;\n  *(buf0+9) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    int alu16 = (alu1+((alu2<<9)+(lidx1<<5))+(Lidx0<<10)+(gidx2<<14));\n    float val0 = (alu3?*(data1_32768+(alu16+1)):0.0f);\n    float val1 = (alu3?*(data1_32768+(alu16+2)):0.0f);\n    float val2 = (alu3?*(data1_32768+(alu16+3)):0.0f);\n    float val3 = (alu3?*(data1_32768+(alu16+32)):0.0f);\n    float val4 = (alu3?*(data1_32768+(alu16+33)):0.0f);\n    float val5 = (alu3?*(data1_32768+(alu16+34)):0.0f);\n    float val6 = (alu3?*(data1_32768+(alu16+35)):0.0f);\n    float val7 = (alu3?*(data1_32768+(alu16+36)):0.0f);\n    float val8 = (alu3?*(data1_32768+(alu16+4)):0.0f);\n    float val9 = (alu3?*(data1_32768+(alu16+64)):0.0f);\n    float val10 = (alu3?*(data1_32768+(alu16+65)):0.0f);\n    float val11 = (alu3?*(data1_32768+(alu16+66)):0.0f);\n    float val12 = (alu3?*(data1_32768+(alu16+67)):0.0f);\n    float val13 = (alu3?*(data1_32768+(alu16+68)):0.0f);\n    float val14 = (alu3?*(data1_32768+alu16):0.0f);\n    int alu17 = ((gidx1*1152)+(lidx2*576)+(Lidx0*9));\n    float val15 = (*(data2_4608+(alu17+1)));\n    float val16 = (*(data2_4608+(alu17+144)));\n    float val17 = (*(data2_4608+(alu17+145)));\n    float val18 = (*(data2_4608+(alu17+146)));\n    float val19 = (*(data2_4608+(alu17+147)));\n    float val20 = (*(data2_4608+(alu17+148)));\n    float val21 = (*(data2_4608+(alu17+149)));\n    float val22 = (*(data2_4608+(alu17+150)));\n    float val23 = (*(data2_4608+(alu17+151)));\n    float val24 = (*(data2_4608+(alu17+152)));\n    float val25 = (*(data2_4608+(alu17+2)));\n    float val26 = (*(data2_4608+(alu17+288)));\n    float val27 = (*(data2_4608+(alu17+289)));\n    float val28 = (*(data2_4608+(alu17+290)));\n    float val29 = (*(data2_4608+(alu17+291)));\n    float val30 = (*(data2_4608+(alu17+292)));\n    float val31 = (*(data2_4608+(alu17+293)));\n    float val32 = (*(data2_4608+(alu17+294)));\n    float val33 = (*(data2_4608+(alu17+295)));\n    float val34 = (*(data2_4608+(alu17+296)));\n    float val35 = (*(data2_4608+(alu17+3)));\n    float val36 = (*(data2_4608+(alu17+4)));\n    float val37 = (*(data2_4608+(alu17+432)));\n    float val38 = (*(data2_4608+(alu17+433)));\n    float val39 = (*(data2_4608+(alu17+434)));\n    float val40 = (*(data2_4608+(alu17+435)));\n    float val41 = (*(data2_4608+(alu17+436)));\n    float val42 = (*(data2_4608+(alu17+437)));\n    float val43 = (*(data2_4608+(alu17+438)));\n    float val44 = (*(data2_4608+(alu17+439)));\n    float val45 = (*(data2_4608+(alu17+440)));\n    float val46 = (*(data2_4608+(alu17+5)));\n    float val47 = (*(data2_4608+(alu17+6)));\n    float val48 = (*(data2_4608+(alu17+7)));\n    float val49 = (*(data2_4608+(alu17+8)));\n    float val50 = (*(data2_4608+alu17));\n    *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(val11,val49,__builtin_fmaf(val10,val48,__builtin_fmaf(val9,val47,__builtin_fmaf(val5,val46,__builtin_fmaf(val4,val36,__builtin_fmaf(val3,val35,__builtin_fmaf(val1,val25,__builtin_fmaf(val0,val15,(val14*val50))))))))));\n    *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(val11,val24,__builtin_fmaf(val10,val23,__builtin_fmaf(val9,val22,__builtin_fmaf(val5,val21,__builtin_fmaf(val4,val20,__builtin_fmaf(val3,val19,__builtin_fmaf(val1,val18,__builtin_fmaf(val0,val17,(val14*val16))))))))));\n    *(buf0+10) = ((*(buf0+10))+__builtin_fmaf(val13,val34,__builtin_fmaf(val12,val33,__builtin_fmaf(val11,val32,__builtin_fmaf(val7,val31,__builtin_fmaf(val6,val30,__builtin_fmaf(val5,val29,__builtin_fmaf(val8,val28,__builtin_fmaf(val2,val27,(val1*val26))))))))));\n    *(buf0+11) = ((*(buf0+11))+__builtin_fmaf(val13,val45,__builtin_fmaf(val12,val44,__builtin_fmaf(val11,val43,__builtin_fmaf(val7,val42,__builtin_fmaf(val6,val41,__builtin_fmaf(val5,val40,__builtin_fmaf(val8,val39,__builtin_fmaf(val2,val38,(val1*val37))))))))));\n    *(buf0+2) = ((*(buf0+2))+__builtin_fmaf(val11,val34,__builtin_fmaf(val10,val33,__builtin_fmaf(val9,val32,__builtin_fmaf(val5,val31,__builtin_fmaf(val4,val30,__builtin_fmaf(val3,val29,__builtin_fmaf(val1,val28,__builtin_fmaf(val0,val27,(val14*val26))))))))));\n    *(buf0+3) = ((*(buf0+3))+__builtin_fmaf(val11,val45,__builtin_fmaf(val10,val44,__builtin_fmaf(val9,val43,__builtin_fmaf(val5,val42,__builtin_fmaf(val4,val41,__builtin_fmaf(val3,val40,__builtin_fmaf(val1,val39,__builtin_fmaf(val0,val38,(val14*val37))))))))));\n    *(buf0+4) = ((*(buf0+4))+__builtin_fmaf(val12,val49,__builtin_fmaf(val11,val48,__builtin_fmaf(val10,val47,__builtin_fmaf(val6,val46,__builtin_fmaf(val5,val36,__builtin_fmaf(val4,val35,__builtin_fmaf(val2,val25,__builtin_fmaf(val1,val15,(val0*val50))))))))));\n    *(buf0+5) = ((*(buf0+5))+__builtin_fmaf(val12,val24,__builtin_fmaf(val11,val23,__builtin_fmaf(val10,val22,__builtin_fmaf(val6,val21,__builtin_fmaf(val5,val20,__builtin_fmaf(val4,val19,__builtin_fmaf(val2,val18,__builtin_fmaf(val1,val17,(val0*val16))))))))));\n    *(buf0+6) = ((*(buf0+6))+__builtin_fmaf(val12,val34,__builtin_fmaf(val11,val33,__builtin_fmaf(val10,val32,__builtin_fmaf(val6,val31,__builtin_fmaf(val5,val30,__builtin_fmaf(val4,val29,__builtin_fmaf(val2,val28,__builtin_fmaf(val1,val27,(val0*val26))))))))));\n    *(buf0+7) = ((*(buf0+7))+__builtin_fmaf(val12,val45,__builtin_fmaf(val11,val44,__builtin_fmaf(val10,val43,__builtin_fmaf(val6,val42,__builtin_fmaf(val5,val41,__builtin_fmaf(val4,val40,__builtin_fmaf(val2,val39,__builtin_fmaf(val1,val38,(val0*val37))))))))));\n    *(buf0+8) = ((*(buf0+8))+__builtin_fmaf(val13,val49,__builtin_fmaf(val12,val48,__builtin_fmaf(val11,val47,__builtin_fmaf(val7,val46,__builtin_fmaf(val6,val36,__builtin_fmaf(val5,val35,__builtin_fmaf(val8,val25,__builtin_fmaf(val2,val15,(val1*val50))))))))));\n    *(buf0+9) = ((*(buf0+9))+__builtin_fmaf(val13,val24,__builtin_fmaf(val12,val23,__builtin_fmaf(val11,val22,__builtin_fmaf(val7,val21,__builtin_fmaf(val6,val20,__builtin_fmaf(val5,val19,__builtin_fmaf(val8,val18,__builtin_fmaf(val2,val17,(val1*val16))))))))));\n  }\n  int alu31 = (alu1+((alu2*480)+(lidx1*30))+((gidx1*7200)+(lidx2*3600))+(gidx2*28800));\n  if (alu3) {\n    *(data0_57600+(alu31+1)) = (*(buf0+4));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+1800)) = (*(buf0+2));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+1801)) = (*(buf0+6));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+1802)) = (*(buf0+10));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+2)) = (*(buf0+8));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+2700)) = (*(buf0+3));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+2701)) = (*(buf0+7));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+2702)) = (*(buf0+11));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+900)) = (*(buf0+1));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+901)) = (*(buf0+5));\n  }\n  if (alu3) {\n    *(data0_57600+(alu31+902)) = (*(buf0+9));\n  }\n  if (alu3) {\n    *(data0_57600+alu31) = (*(buf0+0));\n  }\n}"
727 Ops.PROGRAM dtypes.void [700, 725, 726] ProgramInfo(global_size=(6, 4, 2), local_size=(4, 16, 2), params=(%2, %96, %120), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
728 Ops.SINK dtypes.void [584, 727]

