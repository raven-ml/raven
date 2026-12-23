# tolk D25 D89 D486 D501 D563 golden=200f02fb3b50ddbb79a7711e815b660c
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
49 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
50 Ops.SHL dtypes.i32 [8, 36]
51 Ops.ADD dtypes.i32 [50, 14]
52 Ops.CONST dtypes.weakint [] 10
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.CMPLT dtypes.bool [51, 53]
55 Ops.CONST dtypes.weakint [] 0
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.WHERE dtypes.i32 [54, 7, 56]
58 Ops.AFTER dtypes.i32 [57, 5, 31, 43, 14]
59 Ops.RANGE dtypes.i32 [58] (AxisType.LOOP, 3)
60 Ops.SHL dtypes.i32 [19, 13]
61 Ops.ADD dtypes.i32 [60, 25]
62 Ops.CMPLT dtypes.bool [61, 27]
63 Ops.WHERE dtypes.i32 [62, 7, 56]
64 Ops.AFTER dtypes.i32 [63, 5, 31, 43, 14, 25, 59]
65 Ops.AFTER dtypes.i32 [64, 59]
66 Ops.RANGE dtypes.i32 [65] (AxisType.LOOP, 4)
67 Ops.AFTER dtypes.f32 [49, 5, 25, 14, 43, 31, 37, 59, 66]
68 Ops.INDEX dtypes.f32 [67, 56]
69 Ops.CONST dtypes.weakfloat [] 0.0
70 Ops.CAST dtypes.f32 [69] dtypes.f32
71 Ops.STORE dtypes.void [68, 70]
72 Ops.INDEX dtypes.f32 [67, 7]
73 Ops.STORE dtypes.void [72, 70]
74 Ops.INDEX dtypes.f32 [67, 36]
75 Ops.STORE dtypes.void [74, 70]
76 Ops.INDEX dtypes.f32 [67, 16]
77 Ops.STORE dtypes.void [76, 70]
78 Ops.INDEX dtypes.f32 [67, 13]
79 Ops.STORE dtypes.void [78, 70]
80 Ops.CONST dtypes.weakint [] 5
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.INDEX dtypes.f32 [67, 81]
83 Ops.STORE dtypes.void [82, 70]
84 Ops.INDEX dtypes.f32 [67, 4]
85 Ops.STORE dtypes.void [84, 70]
86 Ops.CONST dtypes.weakint [] 7
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.INDEX dtypes.f32 [67, 87]
89 Ops.STORE dtypes.void [88, 70]
90 Ops.CONST dtypes.weakint [] 8
91 Ops.CAST dtypes.i32 [90] dtypes.i32
92 Ops.INDEX dtypes.f32 [67, 91]
93 Ops.STORE dtypes.void [92, 70]
94 Ops.CONST dtypes.weakint [] 9
95 Ops.CAST dtypes.i32 [94] dtypes.i32
96 Ops.INDEX dtypes.f32 [67, 95]
97 Ops.STORE dtypes.void [96, 70]
98 Ops.INDEX dtypes.f32 [67, 53]
99 Ops.STORE dtypes.void [98, 70]
100 Ops.CONST dtypes.weakint [] 11
101 Ops.CAST dtypes.i32 [100] dtypes.i32
102 Ops.INDEX dtypes.f32 [67, 101]
103 Ops.STORE dtypes.void [102, 70]
104 Ops.AFTER dtypes.i32 [24, 59]
105 Ops.AFTER dtypes.i32 [104, 66]
106 Ops.AFTER dtypes.i32 [105, 66]
107 Ops.RANGE dtypes.i32 [106] (AxisType.WEAK, 0)
108 Ops.AFTER dtypes.f32 [49, 71, 73, 75, 77, 79, 83, 85, 89, 93, 97, 99, 103, 107]
109 Ops.INDEX dtypes.f32 [108, 56]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.CONST dtypes.weakint [] 32768
112 Ops.PARAM dtypes.f32 [111] ParamArg(slot=1, dtype=dtypes.f32)
113 Ops.SHL dtypes.i32 [19, 95]
114 Ops.SHL dtypes.i32 [25, 81]
115 Ops.ADD dtypes.i32 [113, 114]
116 Ops.ADD dtypes.i32 [18, 115]
117 Ops.SHL dtypes.i32 [107, 53]
118 Ops.ADD dtypes.i32 [116, 117]
119 Ops.CONST dtypes.weakint [] 14
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.SHL dtypes.i32 [43, 120]
122 Ops.ADD dtypes.i32 [118, 121]
123 Ops.CONST dtypes.weakint [] 66
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.ADD dtypes.i32 [122, 124]
126 Ops.INDEX dtypes.f32 [112, 125]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.CONST dtypes.weakint [] 4608
129 Ops.PARAM dtypes.f32 [128] ParamArg(slot=2, dtype=dtypes.f32)
130 Ops.CONST dtypes.weakint [] 1152
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.MUL dtypes.i32 [31, 131]
133 Ops.CONST dtypes.weakint [] 576
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.MUL dtypes.i32 [37, 134]
136 Ops.ADD dtypes.i32 [132, 135]
137 Ops.MUL dtypes.i32 [107, 95]
138 Ops.ADD dtypes.i32 [136, 137]
139 Ops.ADD dtypes.i32 [138, 91]
140 Ops.INDEX dtypes.f32 [129, 139]
141 Ops.LOAD dtypes.f32 [140]
142 Ops.CONST dtypes.weakint [] 65
143 Ops.CAST dtypes.i32 [142] dtypes.i32
144 Ops.ADD dtypes.i32 [122, 143]
145 Ops.INDEX dtypes.f32 [112, 144]
146 Ops.LOAD dtypes.f32 [145]
147 Ops.ADD dtypes.i32 [138, 87]
148 Ops.INDEX dtypes.f32 [129, 147]
149 Ops.LOAD dtypes.f32 [148]
150 Ops.CONST dtypes.weakint [] 64
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [122, 151]
153 Ops.INDEX dtypes.f32 [112, 152]
154 Ops.LOAD dtypes.f32 [153]
155 Ops.ADD dtypes.i32 [138, 4]
156 Ops.INDEX dtypes.f32 [129, 155]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.CONST dtypes.weakint [] 34
159 Ops.CAST dtypes.i32 [158] dtypes.i32
160 Ops.ADD dtypes.i32 [122, 159]
161 Ops.INDEX dtypes.f32 [112, 160]
162 Ops.LOAD dtypes.f32 [161]
163 Ops.ADD dtypes.i32 [138, 81]
164 Ops.INDEX dtypes.f32 [129, 163]
165 Ops.LOAD dtypes.f32 [164]
166 Ops.CONST dtypes.weakint [] 33
167 Ops.CAST dtypes.i32 [166] dtypes.i32
168 Ops.ADD dtypes.i32 [122, 167]
169 Ops.INDEX dtypes.f32 [112, 168]
170 Ops.LOAD dtypes.f32 [169]
171 Ops.ADD dtypes.i32 [138, 13]
172 Ops.INDEX dtypes.f32 [129, 171]
173 Ops.LOAD dtypes.f32 [172]
174 Ops.CONST dtypes.weakint [] 32
175 Ops.CAST dtypes.i32 [174] dtypes.i32
176 Ops.ADD dtypes.i32 [122, 175]
177 Ops.INDEX dtypes.f32 [112, 176]
178 Ops.LOAD dtypes.f32 [177]
179 Ops.ADD dtypes.i32 [138, 16]
180 Ops.INDEX dtypes.f32 [129, 179]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.ADD dtypes.i32 [122, 36]
183 Ops.INDEX dtypes.f32 [112, 182]
184 Ops.LOAD dtypes.f32 [183]
185 Ops.ADD dtypes.i32 [138, 36]
186 Ops.INDEX dtypes.f32 [129, 185]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.ADD dtypes.i32 [122, 7]
189 Ops.INDEX dtypes.f32 [112, 188]
190 Ops.LOAD dtypes.f32 [189]
191 Ops.ADD dtypes.i32 [138, 7]
192 Ops.INDEX dtypes.f32 [129, 191]
193 Ops.LOAD dtypes.f32 [192]
194 Ops.INDEX dtypes.f32 [112, 122]
195 Ops.LOAD dtypes.f32 [194]
196 Ops.INDEX dtypes.f32 [129, 138]
197 Ops.LOAD dtypes.f32 [196]
198 Ops.MUL dtypes.f32 [195, 197]
199 Ops.MULACC dtypes.f32 [190, 193, 198]
200 Ops.MULACC dtypes.f32 [184, 187, 199]
201 Ops.MULACC dtypes.f32 [178, 181, 200]
202 Ops.MULACC dtypes.f32 [170, 173, 201]
203 Ops.MULACC dtypes.f32 [162, 165, 202]
204 Ops.MULACC dtypes.f32 [154, 157, 203]
205 Ops.MULACC dtypes.f32 [146, 149, 204]
206 Ops.MULACC dtypes.f32 [127, 141, 205]
207 Ops.ADD dtypes.f32 [110, 206]
208 Ops.STORE dtypes.void [109, 207]
209 Ops.INDEX dtypes.f32 [108, 7]
210 Ops.LOAD dtypes.f32 [209]
211 Ops.CONST dtypes.weakint [] 152
212 Ops.CAST dtypes.i32 [211] dtypes.i32
213 Ops.ADD dtypes.i32 [138, 212]
214 Ops.INDEX dtypes.f32 [129, 213]
215 Ops.LOAD dtypes.f32 [214]
216 Ops.CONST dtypes.weakint [] 151
217 Ops.CAST dtypes.i32 [216] dtypes.i32
218 Ops.ADD dtypes.i32 [138, 217]
219 Ops.INDEX dtypes.f32 [129, 218]
220 Ops.LOAD dtypes.f32 [219]
221 Ops.CONST dtypes.weakint [] 150
222 Ops.CAST dtypes.i32 [221] dtypes.i32
223 Ops.ADD dtypes.i32 [138, 222]
224 Ops.INDEX dtypes.f32 [129, 223]
225 Ops.LOAD dtypes.f32 [224]
226 Ops.CONST dtypes.weakint [] 149
227 Ops.CAST dtypes.i32 [226] dtypes.i32
228 Ops.ADD dtypes.i32 [138, 227]
229 Ops.INDEX dtypes.f32 [129, 228]
230 Ops.LOAD dtypes.f32 [229]
231 Ops.CONST dtypes.weakint [] 148
232 Ops.CAST dtypes.i32 [231] dtypes.i32
233 Ops.ADD dtypes.i32 [138, 232]
234 Ops.INDEX dtypes.f32 [129, 233]
235 Ops.LOAD dtypes.f32 [234]
236 Ops.CONST dtypes.weakint [] 147
237 Ops.CAST dtypes.i32 [236] dtypes.i32
238 Ops.ADD dtypes.i32 [138, 237]
239 Ops.INDEX dtypes.f32 [129, 238]
240 Ops.LOAD dtypes.f32 [239]
241 Ops.CONST dtypes.weakint [] 146
242 Ops.CAST dtypes.i32 [241] dtypes.i32
243 Ops.ADD dtypes.i32 [138, 242]
244 Ops.INDEX dtypes.f32 [129, 243]
245 Ops.LOAD dtypes.f32 [244]
246 Ops.CONST dtypes.weakint [] 145
247 Ops.CAST dtypes.i32 [246] dtypes.i32
248 Ops.ADD dtypes.i32 [138, 247]
249 Ops.INDEX dtypes.f32 [129, 248]
250 Ops.LOAD dtypes.f32 [249]
251 Ops.CONST dtypes.weakint [] 144
252 Ops.CAST dtypes.i32 [251] dtypes.i32
253 Ops.ADD dtypes.i32 [138, 252]
254 Ops.INDEX dtypes.f32 [129, 253]
255 Ops.LOAD dtypes.f32 [254]
256 Ops.MUL dtypes.f32 [195, 255]
257 Ops.MULACC dtypes.f32 [190, 250, 256]
258 Ops.MULACC dtypes.f32 [184, 245, 257]
259 Ops.MULACC dtypes.f32 [178, 240, 258]
260 Ops.MULACC dtypes.f32 [170, 235, 259]
261 Ops.MULACC dtypes.f32 [162, 230, 260]
262 Ops.MULACC dtypes.f32 [154, 225, 261]
263 Ops.MULACC dtypes.f32 [146, 220, 262]
264 Ops.MULACC dtypes.f32 [127, 215, 263]
265 Ops.ADD dtypes.f32 [210, 264]
266 Ops.STORE dtypes.void [209, 265]
267 Ops.INDEX dtypes.f32 [108, 36]
268 Ops.LOAD dtypes.f32 [267]
269 Ops.CONST dtypes.weakint [] 296
270 Ops.CAST dtypes.i32 [269] dtypes.i32
271 Ops.ADD dtypes.i32 [138, 270]
272 Ops.INDEX dtypes.f32 [129, 271]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.CONST dtypes.weakint [] 295
275 Ops.CAST dtypes.i32 [274] dtypes.i32
276 Ops.ADD dtypes.i32 [138, 275]
277 Ops.INDEX dtypes.f32 [129, 276]
278 Ops.LOAD dtypes.f32 [277]
279 Ops.CONST dtypes.weakint [] 294
280 Ops.CAST dtypes.i32 [279] dtypes.i32
281 Ops.ADD dtypes.i32 [138, 280]
282 Ops.INDEX dtypes.f32 [129, 281]
283 Ops.LOAD dtypes.f32 [282]
284 Ops.CONST dtypes.weakint [] 293
285 Ops.CAST dtypes.i32 [284] dtypes.i32
286 Ops.ADD dtypes.i32 [138, 285]
287 Ops.INDEX dtypes.f32 [129, 286]
288 Ops.LOAD dtypes.f32 [287]
289 Ops.CONST dtypes.weakint [] 292
290 Ops.CAST dtypes.i32 [289] dtypes.i32
291 Ops.ADD dtypes.i32 [138, 290]
292 Ops.INDEX dtypes.f32 [129, 291]
293 Ops.LOAD dtypes.f32 [292]
294 Ops.CONST dtypes.weakint [] 291
295 Ops.CAST dtypes.i32 [294] dtypes.i32
296 Ops.ADD dtypes.i32 [138, 295]
297 Ops.INDEX dtypes.f32 [129, 296]
298 Ops.LOAD dtypes.f32 [297]
299 Ops.CONST dtypes.weakint [] 290
300 Ops.CAST dtypes.i32 [299] dtypes.i32
301 Ops.ADD dtypes.i32 [138, 300]
302 Ops.INDEX dtypes.f32 [129, 301]
303 Ops.LOAD dtypes.f32 [302]
304 Ops.CONST dtypes.weakint [] 289
305 Ops.CAST dtypes.i32 [304] dtypes.i32
306 Ops.ADD dtypes.i32 [138, 305]
307 Ops.INDEX dtypes.f32 [129, 306]
308 Ops.LOAD dtypes.f32 [307]
309 Ops.CONST dtypes.weakint [] 288
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.ADD dtypes.i32 [138, 310]
312 Ops.INDEX dtypes.f32 [129, 311]
313 Ops.LOAD dtypes.f32 [312]
314 Ops.MUL dtypes.f32 [195, 313]
315 Ops.MULACC dtypes.f32 [190, 308, 314]
316 Ops.MULACC dtypes.f32 [184, 303, 315]
317 Ops.MULACC dtypes.f32 [178, 298, 316]
318 Ops.MULACC dtypes.f32 [170, 293, 317]
319 Ops.MULACC dtypes.f32 [162, 288, 318]
320 Ops.MULACC dtypes.f32 [154, 283, 319]
321 Ops.MULACC dtypes.f32 [146, 278, 320]
322 Ops.MULACC dtypes.f32 [127, 273, 321]
323 Ops.ADD dtypes.f32 [268, 322]
324 Ops.STORE dtypes.void [267, 323]
325 Ops.INDEX dtypes.f32 [108, 16]
326 Ops.LOAD dtypes.f32 [325]
327 Ops.CONST dtypes.weakint [] 440
328 Ops.CAST dtypes.i32 [327] dtypes.i32
329 Ops.ADD dtypes.i32 [138, 328]
330 Ops.INDEX dtypes.f32 [129, 329]
331 Ops.LOAD dtypes.f32 [330]
332 Ops.CONST dtypes.weakint [] 439
333 Ops.CAST dtypes.i32 [332] dtypes.i32
334 Ops.ADD dtypes.i32 [138, 333]
335 Ops.INDEX dtypes.f32 [129, 334]
336 Ops.LOAD dtypes.f32 [335]
337 Ops.CONST dtypes.weakint [] 438
338 Ops.CAST dtypes.i32 [337] dtypes.i32
339 Ops.ADD dtypes.i32 [138, 338]
340 Ops.INDEX dtypes.f32 [129, 339]
341 Ops.LOAD dtypes.f32 [340]
342 Ops.CONST dtypes.weakint [] 437
343 Ops.CAST dtypes.i32 [342] dtypes.i32
344 Ops.ADD dtypes.i32 [138, 343]
345 Ops.INDEX dtypes.f32 [129, 344]
346 Ops.LOAD dtypes.f32 [345]
347 Ops.CONST dtypes.weakint [] 436
348 Ops.CAST dtypes.i32 [347] dtypes.i32
349 Ops.ADD dtypes.i32 [138, 348]
350 Ops.INDEX dtypes.f32 [129, 349]
351 Ops.LOAD dtypes.f32 [350]
352 Ops.CONST dtypes.weakint [] 435
353 Ops.CAST dtypes.i32 [352] dtypes.i32
354 Ops.ADD dtypes.i32 [138, 353]
355 Ops.INDEX dtypes.f32 [129, 354]
356 Ops.LOAD dtypes.f32 [355]
357 Ops.CONST dtypes.weakint [] 434
358 Ops.CAST dtypes.i32 [357] dtypes.i32
359 Ops.ADD dtypes.i32 [138, 358]
360 Ops.INDEX dtypes.f32 [129, 359]
361 Ops.LOAD dtypes.f32 [360]
362 Ops.CONST dtypes.weakint [] 433
363 Ops.CAST dtypes.i32 [362] dtypes.i32
364 Ops.ADD dtypes.i32 [138, 363]
365 Ops.INDEX dtypes.f32 [129, 364]
366 Ops.LOAD dtypes.f32 [365]
367 Ops.CONST dtypes.weakint [] 432
368 Ops.CAST dtypes.i32 [367] dtypes.i32
369 Ops.ADD dtypes.i32 [138, 368]
370 Ops.INDEX dtypes.f32 [129, 369]
371 Ops.LOAD dtypes.f32 [370]
372 Ops.MUL dtypes.f32 [195, 371]
373 Ops.MULACC dtypes.f32 [190, 366, 372]
374 Ops.MULACC dtypes.f32 [184, 361, 373]
375 Ops.MULACC dtypes.f32 [178, 356, 374]
376 Ops.MULACC dtypes.f32 [170, 351, 375]
377 Ops.MULACC dtypes.f32 [162, 346, 376]
378 Ops.MULACC dtypes.f32 [154, 341, 377]
379 Ops.MULACC dtypes.f32 [146, 336, 378]
380 Ops.MULACC dtypes.f32 [127, 331, 379]
381 Ops.ADD dtypes.f32 [326, 380]
382 Ops.STORE dtypes.void [325, 381]
383 Ops.INDEX dtypes.f32 [108, 13]
384 Ops.LOAD dtypes.f32 [383]
385 Ops.CONST dtypes.weakint [] 67
386 Ops.CAST dtypes.i32 [385] dtypes.i32
387 Ops.ADD dtypes.i32 [122, 386]
388 Ops.INDEX dtypes.f32 [112, 387]
389 Ops.LOAD dtypes.f32 [388]
390 Ops.CONST dtypes.weakint [] 35
391 Ops.CAST dtypes.i32 [390] dtypes.i32
392 Ops.ADD dtypes.i32 [122, 391]
393 Ops.INDEX dtypes.f32 [112, 392]
394 Ops.LOAD dtypes.f32 [393]
395 Ops.ADD dtypes.i32 [122, 16]
396 Ops.INDEX dtypes.f32 [112, 395]
397 Ops.LOAD dtypes.f32 [396]
398 Ops.MUL dtypes.f32 [190, 197]
399 Ops.MULACC dtypes.f32 [184, 193, 398]
400 Ops.MULACC dtypes.f32 [397, 187, 399]
401 Ops.MULACC dtypes.f32 [170, 181, 400]
402 Ops.MULACC dtypes.f32 [162, 173, 401]
403 Ops.MULACC dtypes.f32 [394, 165, 402]
404 Ops.MULACC dtypes.f32 [146, 157, 403]
405 Ops.MULACC dtypes.f32 [127, 149, 404]
406 Ops.MULACC dtypes.f32 [389, 141, 405]
407 Ops.ADD dtypes.f32 [384, 406]
408 Ops.STORE dtypes.void [383, 407]
409 Ops.INDEX dtypes.f32 [108, 81]
410 Ops.LOAD dtypes.f32 [409]
411 Ops.MUL dtypes.f32 [190, 255]
412 Ops.MULACC dtypes.f32 [184, 250, 411]
413 Ops.MULACC dtypes.f32 [397, 245, 412]
414 Ops.MULACC dtypes.f32 [170, 240, 413]
415 Ops.MULACC dtypes.f32 [162, 235, 414]
416 Ops.MULACC dtypes.f32 [394, 230, 415]
417 Ops.MULACC dtypes.f32 [146, 225, 416]
418 Ops.MULACC dtypes.f32 [127, 220, 417]
419 Ops.MULACC dtypes.f32 [389, 215, 418]
420 Ops.ADD dtypes.f32 [410, 419]
421 Ops.STORE dtypes.void [409, 420]
422 Ops.INDEX dtypes.f32 [108, 4]
423 Ops.LOAD dtypes.f32 [422]
424 Ops.MUL dtypes.f32 [190, 313]
425 Ops.MULACC dtypes.f32 [184, 308, 424]
426 Ops.MULACC dtypes.f32 [397, 303, 425]
427 Ops.MULACC dtypes.f32 [170, 298, 426]
428 Ops.MULACC dtypes.f32 [162, 293, 427]
429 Ops.MULACC dtypes.f32 [394, 288, 428]
430 Ops.MULACC dtypes.f32 [146, 283, 429]
431 Ops.MULACC dtypes.f32 [127, 278, 430]
432 Ops.MULACC dtypes.f32 [389, 273, 431]
433 Ops.ADD dtypes.f32 [423, 432]
434 Ops.STORE dtypes.void [422, 433]
435 Ops.INDEX dtypes.f32 [108, 87]
436 Ops.LOAD dtypes.f32 [435]
437 Ops.MUL dtypes.f32 [190, 371]
438 Ops.MULACC dtypes.f32 [184, 366, 437]
439 Ops.MULACC dtypes.f32 [397, 361, 438]
440 Ops.MULACC dtypes.f32 [170, 356, 439]
441 Ops.MULACC dtypes.f32 [162, 351, 440]
442 Ops.MULACC dtypes.f32 [394, 346, 441]
443 Ops.MULACC dtypes.f32 [146, 341, 442]
444 Ops.MULACC dtypes.f32 [127, 336, 443]
445 Ops.MULACC dtypes.f32 [389, 331, 444]
446 Ops.ADD dtypes.f32 [436, 445]
447 Ops.STORE dtypes.void [435, 446]
448 Ops.INDEX dtypes.f32 [108, 91]
449 Ops.LOAD dtypes.f32 [448]
450 Ops.CONST dtypes.weakint [] 68
451 Ops.CAST dtypes.i32 [450] dtypes.i32
452 Ops.ADD dtypes.i32 [122, 451]
453 Ops.INDEX dtypes.f32 [112, 452]
454 Ops.LOAD dtypes.f32 [453]
455 Ops.CONST dtypes.weakint [] 36
456 Ops.CAST dtypes.i32 [455] dtypes.i32
457 Ops.ADD dtypes.i32 [122, 456]
458 Ops.INDEX dtypes.f32 [112, 457]
459 Ops.LOAD dtypes.f32 [458]
460 Ops.ADD dtypes.i32 [122, 13]
461 Ops.INDEX dtypes.f32 [112, 460]
462 Ops.LOAD dtypes.f32 [461]
463 Ops.MUL dtypes.f32 [184, 197]
464 Ops.MULACC dtypes.f32 [397, 193, 463]
465 Ops.MULACC dtypes.f32 [462, 187, 464]
466 Ops.MULACC dtypes.f32 [162, 181, 465]
467 Ops.MULACC dtypes.f32 [394, 173, 466]
468 Ops.MULACC dtypes.f32 [459, 165, 467]
469 Ops.MULACC dtypes.f32 [127, 157, 468]
470 Ops.MULACC dtypes.f32 [389, 149, 469]
471 Ops.MULACC dtypes.f32 [454, 141, 470]
472 Ops.ADD dtypes.f32 [449, 471]
473 Ops.STORE dtypes.void [448, 472]
474 Ops.INDEX dtypes.f32 [108, 95]
475 Ops.LOAD dtypes.f32 [474]
476 Ops.MUL dtypes.f32 [184, 255]
477 Ops.MULACC dtypes.f32 [397, 250, 476]
478 Ops.MULACC dtypes.f32 [462, 245, 477]
479 Ops.MULACC dtypes.f32 [162, 240, 478]
480 Ops.MULACC dtypes.f32 [394, 235, 479]
481 Ops.MULACC dtypes.f32 [459, 230, 480]
482 Ops.MULACC dtypes.f32 [127, 225, 481]
483 Ops.MULACC dtypes.f32 [389, 220, 482]
484 Ops.MULACC dtypes.f32 [454, 215, 483]
485 Ops.ADD dtypes.f32 [475, 484]
486 Ops.STORE dtypes.void [474, 485]
487 Ops.INDEX dtypes.f32 [108, 53]
488 Ops.LOAD dtypes.f32 [487]
489 Ops.MUL dtypes.f32 [184, 313]
490 Ops.MULACC dtypes.f32 [397, 308, 489]
491 Ops.MULACC dtypes.f32 [462, 303, 490]
492 Ops.MULACC dtypes.f32 [162, 298, 491]
493 Ops.MULACC dtypes.f32 [394, 293, 492]
494 Ops.MULACC dtypes.f32 [459, 288, 493]
495 Ops.MULACC dtypes.f32 [127, 283, 494]
496 Ops.MULACC dtypes.f32 [389, 278, 495]
497 Ops.MULACC dtypes.f32 [454, 273, 496]
498 Ops.ADD dtypes.f32 [488, 497]
499 Ops.STORE dtypes.void [487, 498]
500 Ops.INDEX dtypes.f32 [108, 101]
501 Ops.LOAD dtypes.f32 [500]
502 Ops.MUL dtypes.f32 [184, 371]
503 Ops.MULACC dtypes.f32 [397, 366, 502]
504 Ops.MULACC dtypes.f32 [462, 361, 503]
505 Ops.MULACC dtypes.f32 [162, 356, 504]
506 Ops.MULACC dtypes.f32 [394, 351, 505]
507 Ops.MULACC dtypes.f32 [459, 346, 506]
508 Ops.MULACC dtypes.f32 [127, 341, 507]
509 Ops.MULACC dtypes.f32 [389, 336, 508]
510 Ops.MULACC dtypes.f32 [454, 331, 509]
511 Ops.ADD dtypes.f32 [501, 510]
512 Ops.STORE dtypes.void [500, 511]
513 Ops.AFTER dtypes.void [0, 208, 266, 324, 382, 408, 421, 434, 447, 473, 486, 499, 512]
514 Ops.END dtypes.void [513, 107]
515 Ops.AFTER dtypes.f32 [49, 514]
516 Ops.INDEX dtypes.f32 [515, 56]
517 Ops.LOAD dtypes.f32 [516]
518 Ops.STORE dtypes.void [48, 517]
519 Ops.CONST dtypes.weakint [] 900
520 Ops.CAST dtypes.i32 [519] dtypes.i32
521 Ops.ADD dtypes.i32 [47, 520]
522 Ops.INDEX dtypes.f32 [2, 521]
523 Ops.INDEX dtypes.f32 [515, 7]
524 Ops.LOAD dtypes.f32 [523]
525 Ops.STORE dtypes.void [522, 524]
526 Ops.CONST dtypes.weakint [] 1800
527 Ops.CAST dtypes.i32 [526] dtypes.i32
528 Ops.ADD dtypes.i32 [47, 527]
529 Ops.INDEX dtypes.f32 [2, 528]
530 Ops.INDEX dtypes.f32 [515, 36]
531 Ops.LOAD dtypes.f32 [530]
532 Ops.STORE dtypes.void [529, 531]
533 Ops.CONST dtypes.weakint [] 2700
534 Ops.CAST dtypes.i32 [533] dtypes.i32
535 Ops.ADD dtypes.i32 [47, 534]
536 Ops.INDEX dtypes.f32 [2, 535]
537 Ops.INDEX dtypes.f32 [515, 16]
538 Ops.LOAD dtypes.f32 [537]
539 Ops.STORE dtypes.void [536, 538]
540 Ops.ADD dtypes.i32 [47, 7]
541 Ops.INDEX dtypes.f32 [2, 540]
542 Ops.INDEX dtypes.f32 [515, 13]
543 Ops.LOAD dtypes.f32 [542]
544 Ops.STORE dtypes.void [541, 543]
545 Ops.CONST dtypes.weakint [] 901
546 Ops.CAST dtypes.i32 [545] dtypes.i32
547 Ops.ADD dtypes.i32 [47, 546]
548 Ops.INDEX dtypes.f32 [2, 547]
549 Ops.INDEX dtypes.f32 [515, 81]
550 Ops.LOAD dtypes.f32 [549]
551 Ops.STORE dtypes.void [548, 550]
552 Ops.CONST dtypes.weakint [] 1801
553 Ops.CAST dtypes.i32 [552] dtypes.i32
554 Ops.ADD dtypes.i32 [47, 553]
555 Ops.INDEX dtypes.f32 [2, 554]
556 Ops.INDEX dtypes.f32 [515, 4]
557 Ops.LOAD dtypes.f32 [556]
558 Ops.STORE dtypes.void [555, 557]
559 Ops.CONST dtypes.weakint [] 2701
560 Ops.CAST dtypes.i32 [559] dtypes.i32
561 Ops.ADD dtypes.i32 [47, 560]
562 Ops.INDEX dtypes.f32 [2, 561]
563 Ops.INDEX dtypes.f32 [515, 87]
564 Ops.LOAD dtypes.f32 [563]
565 Ops.STORE dtypes.void [562, 564]
566 Ops.ADD dtypes.i32 [47, 36]
567 Ops.INDEX dtypes.f32 [2, 566]
568 Ops.INDEX dtypes.f32 [515, 91]
569 Ops.LOAD dtypes.f32 [568]
570 Ops.STORE dtypes.void [567, 569]
571 Ops.CONST dtypes.weakint [] 902
572 Ops.CAST dtypes.i32 [571] dtypes.i32
573 Ops.ADD dtypes.i32 [47, 572]
574 Ops.INDEX dtypes.f32 [2, 573]
575 Ops.INDEX dtypes.f32 [515, 95]
576 Ops.LOAD dtypes.f32 [575]
577 Ops.STORE dtypes.void [574, 576]
578 Ops.CONST dtypes.weakint [] 1802
579 Ops.CAST dtypes.i32 [578] dtypes.i32
580 Ops.ADD dtypes.i32 [47, 579]
581 Ops.INDEX dtypes.f32 [2, 580]
582 Ops.INDEX dtypes.f32 [515, 53]
583 Ops.LOAD dtypes.f32 [582]
584 Ops.STORE dtypes.void [581, 583]
585 Ops.CONST dtypes.weakint [] 2702
586 Ops.CAST dtypes.i32 [585] dtypes.i32
587 Ops.ADD dtypes.i32 [47, 586]
588 Ops.INDEX dtypes.f32 [2, 587]
589 Ops.INDEX dtypes.f32 [515, 101]
590 Ops.LOAD dtypes.f32 [589]
591 Ops.STORE dtypes.void [588, 590]
592 Ops.AFTER dtypes.void [0, 518, 525, 532, 539, 544, 551, 558, 565, 570, 577, 584, 591]
593 Ops.END dtypes.void [592, 66]
594 Ops.END dtypes.void [593, 59]
595 Ops.SINK dtypes.void [594] KernelInfo(name="r_2_4_2_3_4_16_2_3_4_16_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=3, arg=4), Opt(op=OptOps.SPLIT, axis=3, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=2, arg=16), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL))), optimized=True)
596 Ops.SINK dtypes.void [594] KernelInfo(name="r_2_4_2_3_4_16_2_3_4_16_3_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=3, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=8, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=7, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=3, arg=4), Opt(op=OptOps.SPLIT, axis=3, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=2, arg=16), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL))), estimates=Estimates(ops=21282816, lds=20348928, mem=379904), optimized=True)
597 Ops.LINEAR dtypes.void [1, 2, 111, 112, 128, 129, 9, 49, 0, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62, 63, 69, 70, 80, 81, 86, 87, 90, 91, 94, 95, 100, 101, 113, 114, 115, 116, 119, 120, 121, 123, 124, 130, 131, 132, 133, 134, 135, 136, 142, 143, 150, 151, 158, 159, 166, 167, 174, 175, 211, 212, 216, 217, 221, 222, 226, 227, 231, 232, 236, 237, 241, 242, 246, 247, 251, 252, 269, 270, 274, 275, 279, 280, 284, 285, 289, 290, 294, 295, 299, 300, 304, 305, 309, 310, 327, 328, 332, 333, 337, 338, 342, 343, 347, 348, 352, 353, 357, 358, 362, 363, 367, 368, 385, 386, 390, 391, 450, 451, 455, 456, 519, 520, 521, 522, 526, 527, 528, 529, 533, 534, 535, 536, 540, 541, 545, 546, 547, 548, 552, 553, 554, 555, 559, 560, 561, 562, 566, 567, 571, 572, 573, 574, 578, 579, 580, 581, 585, 586, 587, 588, 59, 64, 65, 104, 66, 67, 68, 72, 74, 76, 78, 82, 84, 88, 92, 96, 98, 102, 105, 106, 71, 73, 75, 77, 79, 83, 85, 89, 93, 97, 99, 103, 107, 108, 109, 110, 117, 118, 122, 125, 126, 127, 137, 138, 139, 140, 141, 144, 145, 146, 147, 148, 149, 152, 153, 154, 155, 156, 157, 160, 161, 162, 163, 164, 165, 168, 169, 170, 171, 172, 173, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 209, 210, 213, 214, 215, 218, 219, 220, 223, 224, 225, 228, 229, 230, 233, 234, 235, 238, 239, 240, 243, 244, 245, 248, 249, 250, 253, 254, 255, 267, 268, 271, 272, 273, 276, 277, 278, 281, 282, 283, 286, 287, 288, 291, 292, 293, 296, 297, 298, 301, 302, 303, 306, 307, 308, 311, 312, 313, 325, 326, 329, 330, 331, 334, 335, 336, 339, 340, 341, 344, 345, 346, 349, 350, 351, 354, 355, 356, 359, 360, 361, 364, 365, 366, 369, 370, 371, 383, 384, 387, 388, 389, 392, 393, 394, 395, 396, 397, 409, 410, 422, 423, 435, 436, 448, 449, 452, 453, 454, 457, 458, 459, 460, 461, 462, 474, 475, 487, 488, 500, 501, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 208, 266, 324, 382, 408, 421, 434, 447, 473, 486, 499, 512, 513, 514, 515, 516, 517, 523, 524, 530, 531, 537, 538, 542, 543, 549, 550, 556, 557, 563, 564, 568, 569, 575, 576, 582, 583, 589, 590, 518, 525, 532, 539, 544, 551, 558, 565, 570, 577, 584, 591, 592, 593, 594, 596]
598 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) r_2_4_2_3_4_16_2_3_4_16_3_3(float* data0_57600, float* data1_32768, float* data2_4608) {\n  float buf0[12];\n  int gidx0 = __ockl_get_group_id(0); /* 6 */\n  int alu0 = (gidx0>>1);\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu1 = ((alu0*12)+(lidx0*3));\n  int alu2 = (gidx0&1);\n  int lidx1 = __ockl_get_local_id(1); /* 16 */\n  int gidx1 = __ockl_get_group_id(1); /* 4 */\n  int lidx2 = __ockl_get_local_id(2); /* 2 */\n  int gidx2 = __ockl_get_group_id(2); /* 2 */\n  int alu3 = (alu1+((alu2*480)+(lidx1*30))+((gidx1*7200)+(lidx2*3600))+(gidx2*28800));\n  int alu4 = ((((alu0<<2)+lidx0)<10)?1:0);\n  int alu5 = ((((alu2<<4)+lidx1)<30)?1:0);\n  for (int Lidx3 = 0; Lidx3 < alu4; Lidx3++) {\n    for (int Lidx4 = 0; Lidx4 < alu5; Lidx4++) {\n      *(buf0+0) = 0.0f;\n      *(buf0+1) = 0.0f;\n      *(buf0+2) = 0.0f;\n      *(buf0+3) = 0.0f;\n      *(buf0+4) = 0.0f;\n      *(buf0+5) = 0.0f;\n      *(buf0+6) = 0.0f;\n      *(buf0+7) = 0.0f;\n      *(buf0+8) = 0.0f;\n      *(buf0+9) = 0.0f;\n      *(buf0+10) = 0.0f;\n      *(buf0+11) = 0.0f;\n      for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n        int alu18 = (alu1+((alu2<<9)+(lidx1<<5))+(Lidx0<<10)+(gidx2<<14));\n        float val0 = (*(data1_32768+(alu18+66)));\n        int alu19 = ((gidx1*1152)+(lidx2*576)+(Lidx0*9));\n        float val1 = (*(data2_4608+(alu19+8)));\n        float val2 = (*(data1_32768+(alu18+65)));\n        float val3 = (*(data2_4608+(alu19+7)));\n        float val4 = (*(data1_32768+(alu18+64)));\n        float val5 = (*(data2_4608+(alu19+6)));\n        float val6 = (*(data1_32768+(alu18+34)));\n        float val7 = (*(data2_4608+(alu19+5)));\n        float val8 = (*(data1_32768+(alu18+33)));\n        float val9 = (*(data2_4608+(alu19+4)));\n        float val10 = (*(data1_32768+(alu18+32)));\n        float val11 = (*(data2_4608+(alu19+3)));\n        float val12 = (*(data1_32768+(alu18+2)));\n        float val13 = (*(data2_4608+(alu19+2)));\n        float val14 = (*(data1_32768+(alu18+1)));\n        float val15 = (*(data2_4608+(alu19+1)));\n        float val16 = (*(data1_32768+alu18));\n        float val17 = (*(data2_4608+alu19));\n        float val18 = (*(data2_4608+(alu19+152)));\n        float val19 = (*(data2_4608+(alu19+151)));\n        float val20 = (*(data2_4608+(alu19+150)));\n        float val21 = (*(data2_4608+(alu19+149)));\n        float val22 = (*(data2_4608+(alu19+148)));\n        float val23 = (*(data2_4608+(alu19+147)));\n        float val24 = (*(data2_4608+(alu19+146)));\n        float val25 = (*(data2_4608+(alu19+145)));\n        float val26 = (*(data2_4608+(alu19+144)));\n        float val27 = (*(data2_4608+(alu19+296)));\n        float val28 = (*(data2_4608+(alu19+295)));\n        float val29 = (*(data2_4608+(alu19+294)));\n        float val30 = (*(data2_4608+(alu19+293)));\n        float val31 = (*(data2_4608+(alu19+292)));\n        float val32 = (*(data2_4608+(alu19+291)));\n        float val33 = (*(data2_4608+(alu19+290)));\n        float val34 = (*(data2_4608+(alu19+289)));\n        float val35 = (*(data2_4608+(alu19+288)));\n        float val36 = (*(data2_4608+(alu19+440)));\n        float val37 = (*(data2_4608+(alu19+439)));\n        float val38 = (*(data2_4608+(alu19+438)));\n        float val39 = (*(data2_4608+(alu19+437)));\n        float val40 = (*(data2_4608+(alu19+436)));\n        float val41 = (*(data2_4608+(alu19+435)));\n        float val42 = (*(data2_4608+(alu19+434)));\n        float val43 = (*(data2_4608+(alu19+433)));\n        float val44 = (*(data2_4608+(alu19+432)));\n        float val45 = (*(data1_32768+(alu18+67)));\n        float val46 = (*(data1_32768+(alu18+35)));\n        float val47 = (*(data1_32768+(alu18+3)));\n        float val48 = (*(data1_32768+(alu18+68)));\n        float val49 = (*(data1_32768+(alu18+36)));\n        float val50 = (*(data1_32768+(alu18+4)));\n        *(buf0+0) = ((*(buf0+0))+__builtin_fmaf(val0,val1,__builtin_fmaf(val2,val3,__builtin_fmaf(val4,val5,__builtin_fmaf(val6,val7,__builtin_fmaf(val8,val9,__builtin_fmaf(val10,val11,__builtin_fmaf(val12,val13,__builtin_fmaf(val14,val15,(val16*val17))))))))));\n        *(buf0+1) = ((*(buf0+1))+__builtin_fmaf(val0,val18,__builtin_fmaf(val2,val19,__builtin_fmaf(val4,val20,__builtin_fmaf(val6,val21,__builtin_fmaf(val8,val22,__builtin_fmaf(val10,val23,__builtin_fmaf(val12,val24,__builtin_fmaf(val14,val25,(val16*val26))))))))));\n        *(buf0+2) = ((*(buf0+2))+__builtin_fmaf(val0,val27,__builtin_fmaf(val2,val28,__builtin_fmaf(val4,val29,__builtin_fmaf(val6,val30,__builtin_fmaf(val8,val31,__builtin_fmaf(val10,val32,__builtin_fmaf(val12,val33,__builtin_fmaf(val14,val34,(val16*val35))))))))));\n        *(buf0+3) = ((*(buf0+3))+__builtin_fmaf(val0,val36,__builtin_fmaf(val2,val37,__builtin_fmaf(val4,val38,__builtin_fmaf(val6,val39,__builtin_fmaf(val8,val40,__builtin_fmaf(val10,val41,__builtin_fmaf(val12,val42,__builtin_fmaf(val14,val43,(val16*val44))))))))));\n        *(buf0+4) = ((*(buf0+4))+__builtin_fmaf(val45,val1,__builtin_fmaf(val0,val3,__builtin_fmaf(val2,val5,__builtin_fmaf(val46,val7,__builtin_fmaf(val6,val9,__builtin_fmaf(val8,val11,__builtin_fmaf(val47,val13,__builtin_fmaf(val12,val15,(val14*val17))))))))));\n        *(buf0+5) = ((*(buf0+5))+__builtin_fmaf(val45,val18,__builtin_fmaf(val0,val19,__builtin_fmaf(val2,val20,__builtin_fmaf(val46,val21,__builtin_fmaf(val6,val22,__builtin_fmaf(val8,val23,__builtin_fmaf(val47,val24,__builtin_fmaf(val12,val25,(val14*val26))))))))));\n        *(buf0+6) = ((*(buf0+6))+__builtin_fmaf(val45,val27,__builtin_fmaf(val0,val28,__builtin_fmaf(val2,val29,__builtin_fmaf(val46,val30,__builtin_fmaf(val6,val31,__builtin_fmaf(val8,val32,__builtin_fmaf(val47,val33,__builtin_fmaf(val12,val34,(val14*val35))))))))));\n        *(buf0+7) = ((*(buf0+7))+__builtin_fmaf(val45,val36,__builtin_fmaf(val0,val37,__builtin_fmaf(val2,val38,__builtin_fmaf(val46,val39,__builtin_fmaf(val6,val40,__builtin_fmaf(val8,val41,__builtin_fmaf(val47,val42,__builtin_fmaf(val12,val43,(val14*val44))))))))));\n        *(buf0+8) = ((*(buf0+8))+__builtin_fmaf(val48,val1,__builtin_fmaf(val45,val3,__builtin_fmaf(val0,val5,__builtin_fmaf(val49,val7,__builtin_fmaf(val46,val9,__builtin_fmaf(val6,val11,__builtin_fmaf(val50,val13,__builtin_fmaf(val47,val15,(val12*val17))))))))));\n        *(buf0+9) = ((*(buf0+9))+__builtin_fmaf(val48,val18,__builtin_fmaf(val45,val19,__builtin_fmaf(val0,val20,__builtin_fmaf(val49,val21,__builtin_fmaf(val46,val22,__builtin_fmaf(val6,val23,__builtin_fmaf(val50,val24,__builtin_fmaf(val47,val25,(val12*val26))))))))));\n        *(buf0+10) = ((*(buf0+10))+__builtin_fmaf(val48,val27,__builtin_fmaf(val45,val28,__builtin_fmaf(val0,val29,__builtin_fmaf(val49,val30,__builtin_fmaf(val46,val31,__builtin_fmaf(val6,val32,__builtin_fmaf(val50,val33,__builtin_fmaf(val47,val34,(val12*val35))))))))));\n        *(buf0+11) = ((*(buf0+11))+__builtin_fmaf(val48,val36,__builtin_fmaf(val45,val37,__builtin_fmaf(val0,val38,__builtin_fmaf(val49,val39,__builtin_fmaf(val46,val40,__builtin_fmaf(val6,val41,__builtin_fmaf(val50,val42,__builtin_fmaf(val47,val43,(val12*val44))))))))));\n      }\n      *(data0_57600+alu3) = (*(buf0+0));\n      *(data0_57600+(alu3+900)) = (*(buf0+1));\n      *(data0_57600+(alu3+1800)) = (*(buf0+2));\n      *(data0_57600+(alu3+2700)) = (*(buf0+3));\n      *(data0_57600+(alu3+1)) = (*(buf0+4));\n      *(data0_57600+(alu3+901)) = (*(buf0+5));\n      *(data0_57600+(alu3+1801)) = (*(buf0+6));\n      *(data0_57600+(alu3+2701)) = (*(buf0+7));\n      *(data0_57600+(alu3+2)) = (*(buf0+8));\n      *(data0_57600+(alu3+902)) = (*(buf0+9));\n      *(data0_57600+(alu3+1802)) = (*(buf0+10));\n      *(data0_57600+(alu3+2702)) = (*(buf0+11));\n    }\n  }\n}"
599 Ops.PROGRAM dtypes.void [596, 597, 598] ProgramInfo(global_size=(6, 4, 2), local_size=(4, 16, 2), params=(%2, %112, %129), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
600 Ops.SINK dtypes.void [595, 599]

