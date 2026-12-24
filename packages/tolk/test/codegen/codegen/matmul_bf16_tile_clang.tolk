# tolk D25 D80 D141 D151 D430 golden=f023bcf7aee86022e45388ef70a62793
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=0, dtype=dtypes.bf16)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 64), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 64), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 6
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.CONST dtypes.weakint [] 2
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.AFTER dtypes.i32 [12, 6]
14 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 2)
15 Ops.CONST dtypes.weakint [] 5
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [10, 17]
19 Ops.CONST dtypes.weakint [] 8
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.SHRINK dtypes.bf16 [2, 18, 20]
22 Ops.CONST dtypes.weakint [] 32
23 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
24 Ops.AFTER dtypes.f32 [23, 7, 14]
25 Ops.CONST dtypes.weakint [] 0
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.CONST dtypes.weakint [] 4
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHRINK dtypes.f32 [24, 26, 28]
30 Ops.CONST dtypes.weakfloat [] 0.0
31 Ops.CAST dtypes.f32 [30] dtypes.f32
32 Ops.STACK dtypes.f32 [31, 31, 31, 31]
33 Ops.STORE dtypes.void [29, 32]
34 Ops.SHRINK dtypes.f32 [24, 28, 28]
35 Ops.STORE dtypes.void [34, 32]
36 Ops.SHRINK dtypes.f32 [24, 20, 28]
37 Ops.STORE dtypes.void [36, 32]
38 Ops.CONST dtypes.weakint [] 12
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.SHRINK dtypes.f32 [24, 39, 28]
41 Ops.STORE dtypes.void [40, 32]
42 Ops.CONST dtypes.weakint [] 16
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.SHRINK dtypes.f32 [24, 43, 28]
45 Ops.STORE dtypes.void [44, 32]
46 Ops.CONST dtypes.weakint [] 20
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.SHRINK dtypes.f32 [24, 47, 28]
49 Ops.STORE dtypes.void [48, 32]
50 Ops.CONST dtypes.weakint [] 24
51 Ops.CAST dtypes.i32 [50] dtypes.i32
52 Ops.SHRINK dtypes.f32 [24, 51, 28]
53 Ops.STORE dtypes.void [52, 32]
54 Ops.CONST dtypes.weakint [] 28
55 Ops.CAST dtypes.i32 [54] dtypes.i32
56 Ops.SHRINK dtypes.f32 [24, 55, 28]
57 Ops.STORE dtypes.void [56, 32]
58 Ops.AFTER dtypes.i32 [43, 14]
59 Ops.RANGE dtypes.i32 [58] (AxisType.WEAK, 0)
60 Ops.AFTER dtypes.f32 [23, 33, 35, 37, 41, 45, 49, 53, 57, 59]
61 Ops.SHRINK dtypes.f32 [60, 26, 28]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 26]
64 Ops.CONST dtypes.weakint [] 1
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.INDEX dtypes.f32 [62, 65]
67 Ops.INDEX dtypes.f32 [62, 12]
68 Ops.CONST dtypes.weakint [] 3
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.INDEX dtypes.f32 [62, 69]
71 Ops.SHRINK dtypes.f32 [60, 28, 28]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.INDEX dtypes.f32 [72, 26]
74 Ops.INDEX dtypes.f32 [72, 65]
75 Ops.INDEX dtypes.f32 [72, 12]
76 Ops.INDEX dtypes.f32 [72, 69]
77 Ops.SHRINK dtypes.f32 [60, 20, 28]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.INDEX dtypes.f32 [78, 26]
80 Ops.INDEX dtypes.f32 [78, 65]
81 Ops.INDEX dtypes.f32 [78, 12]
82 Ops.INDEX dtypes.f32 [78, 69]
83 Ops.SHRINK dtypes.f32 [60, 39, 28]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.INDEX dtypes.f32 [84, 26]
86 Ops.INDEX dtypes.f32 [84, 65]
87 Ops.INDEX dtypes.f32 [84, 12]
88 Ops.INDEX dtypes.f32 [84, 69]
89 Ops.STACK dtypes.f32 [63, 66, 67, 70, 73, 74, 75, 76, 79, 80, 81, 82, 85, 86, 87, 88]
90 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=1, dtype=dtypes.bf16)
91 Ops.SHL dtypes.i32 [59, 12]
92 Ops.ADD dtypes.i32 [91, 10]
93 Ops.INDEX dtypes.bf16 [90, 92]
94 Ops.LOAD dtypes.bf16 [93]
95 Ops.ADD dtypes.i32 [92, 65]
96 Ops.INDEX dtypes.bf16 [90, 95]
97 Ops.LOAD dtypes.bf16 [96]
98 Ops.ADD dtypes.i32 [92, 12]
99 Ops.INDEX dtypes.bf16 [90, 98]
100 Ops.LOAD dtypes.bf16 [99]
101 Ops.ADD dtypes.i32 [92, 69]
102 Ops.INDEX dtypes.bf16 [90, 101]
103 Ops.LOAD dtypes.bf16 [102]
104 Ops.STACK dtypes.bf16 [94, 97, 100, 103]
105 Ops.BITCAST dtypes.u16 [104] dtypes.u16
106 Ops.CAST dtypes.u32 [105] dtypes.u32
107 Ops.CAST dtypes.u32 [42] dtypes.u32
108 Ops.SHL dtypes.u32 [106, 107]
109 Ops.BITCAST dtypes.f32 [108] dtypes.f32
110 Ops.INDEX dtypes.f32 [109, 69]
111 Ops.STACK dtypes.f32 [110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110, 110]
112 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=2, dtype=dtypes.bf16)
113 Ops.SHL dtypes.i32 [59, 20]
114 Ops.ADD dtypes.i32 [113, 17]
115 Ops.CONST dtypes.weakint [] 192
116 Ops.CAST dtypes.i32 [115] dtypes.i32
117 Ops.ADD dtypes.i32 [114, 116]
118 Ops.INDEX dtypes.bf16 [112, 117]
119 Ops.LOAD dtypes.bf16 [118]
120 Ops.CONST dtypes.weakint [] 193
121 Ops.CAST dtypes.i32 [120] dtypes.i32
122 Ops.ADD dtypes.i32 [114, 121]
123 Ops.INDEX dtypes.bf16 [112, 122]
124 Ops.LOAD dtypes.bf16 [123]
125 Ops.CONST dtypes.weakint [] 194
126 Ops.CAST dtypes.i32 [125] dtypes.i32
127 Ops.ADD dtypes.i32 [114, 126]
128 Ops.INDEX dtypes.bf16 [112, 127]
129 Ops.LOAD dtypes.bf16 [128]
130 Ops.CONST dtypes.weakint [] 195
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.ADD dtypes.i32 [114, 131]
133 Ops.INDEX dtypes.bf16 [112, 132]
134 Ops.LOAD dtypes.bf16 [133]
135 Ops.CONST dtypes.weakint [] 196
136 Ops.CAST dtypes.i32 [135] dtypes.i32
137 Ops.ADD dtypes.i32 [114, 136]
138 Ops.INDEX dtypes.bf16 [112, 137]
139 Ops.LOAD dtypes.bf16 [138]
140 Ops.CONST dtypes.weakint [] 197
141 Ops.CAST dtypes.i32 [140] dtypes.i32
142 Ops.ADD dtypes.i32 [114, 141]
143 Ops.INDEX dtypes.bf16 [112, 142]
144 Ops.LOAD dtypes.bf16 [143]
145 Ops.CONST dtypes.weakint [] 198
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.ADD dtypes.i32 [114, 146]
148 Ops.INDEX dtypes.bf16 [112, 147]
149 Ops.LOAD dtypes.bf16 [148]
150 Ops.CONST dtypes.weakint [] 199
151 Ops.CAST dtypes.i32 [150] dtypes.i32
152 Ops.ADD dtypes.i32 [114, 151]
153 Ops.INDEX dtypes.bf16 [112, 152]
154 Ops.LOAD dtypes.bf16 [153]
155 Ops.CONST dtypes.weakint [] 200
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.ADD dtypes.i32 [114, 156]
158 Ops.INDEX dtypes.bf16 [112, 157]
159 Ops.LOAD dtypes.bf16 [158]
160 Ops.CONST dtypes.weakint [] 201
161 Ops.CAST dtypes.i32 [160] dtypes.i32
162 Ops.ADD dtypes.i32 [114, 161]
163 Ops.INDEX dtypes.bf16 [112, 162]
164 Ops.LOAD dtypes.bf16 [163]
165 Ops.CONST dtypes.weakint [] 202
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.ADD dtypes.i32 [114, 166]
168 Ops.INDEX dtypes.bf16 [112, 167]
169 Ops.LOAD dtypes.bf16 [168]
170 Ops.CONST dtypes.weakint [] 203
171 Ops.CAST dtypes.i32 [170] dtypes.i32
172 Ops.ADD dtypes.i32 [114, 171]
173 Ops.INDEX dtypes.bf16 [112, 172]
174 Ops.LOAD dtypes.bf16 [173]
175 Ops.CONST dtypes.weakint [] 204
176 Ops.CAST dtypes.i32 [175] dtypes.i32
177 Ops.ADD dtypes.i32 [114, 176]
178 Ops.INDEX dtypes.bf16 [112, 177]
179 Ops.LOAD dtypes.bf16 [178]
180 Ops.CONST dtypes.weakint [] 205
181 Ops.CAST dtypes.i32 [180] dtypes.i32
182 Ops.ADD dtypes.i32 [114, 181]
183 Ops.INDEX dtypes.bf16 [112, 182]
184 Ops.LOAD dtypes.bf16 [183]
185 Ops.CONST dtypes.weakint [] 206
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.ADD dtypes.i32 [114, 186]
188 Ops.INDEX dtypes.bf16 [112, 187]
189 Ops.LOAD dtypes.bf16 [188]
190 Ops.CONST dtypes.weakint [] 207
191 Ops.CAST dtypes.i32 [190] dtypes.i32
192 Ops.ADD dtypes.i32 [114, 191]
193 Ops.INDEX dtypes.bf16 [112, 192]
194 Ops.LOAD dtypes.bf16 [193]
195 Ops.STACK dtypes.bf16 [119, 124, 129, 134, 139, 144, 149, 154, 159, 164, 169, 174, 179, 184, 189, 194]
196 Ops.BITCAST dtypes.u16 [195] dtypes.u16
197 Ops.CAST dtypes.u32 [196] dtypes.u32
198 Ops.SHL dtypes.u32 [197, 107]
199 Ops.BITCAST dtypes.f32 [198] dtypes.f32
200 Ops.INDEX dtypes.f32 [109, 12]
201 Ops.STACK dtypes.f32 [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200]
202 Ops.CONST dtypes.weakint [] 128
203 Ops.CAST dtypes.i32 [202] dtypes.i32
204 Ops.ADD dtypes.i32 [114, 203]
205 Ops.INDEX dtypes.bf16 [112, 204]
206 Ops.LOAD dtypes.bf16 [205]
207 Ops.CONST dtypes.weakint [] 129
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.ADD dtypes.i32 [114, 208]
210 Ops.INDEX dtypes.bf16 [112, 209]
211 Ops.LOAD dtypes.bf16 [210]
212 Ops.CONST dtypes.weakint [] 130
213 Ops.CAST dtypes.i32 [212] dtypes.i32
214 Ops.ADD dtypes.i32 [114, 213]
215 Ops.INDEX dtypes.bf16 [112, 214]
216 Ops.LOAD dtypes.bf16 [215]
217 Ops.CONST dtypes.weakint [] 131
218 Ops.CAST dtypes.i32 [217] dtypes.i32
219 Ops.ADD dtypes.i32 [114, 218]
220 Ops.INDEX dtypes.bf16 [112, 219]
221 Ops.LOAD dtypes.bf16 [220]
222 Ops.CONST dtypes.weakint [] 132
223 Ops.CAST dtypes.i32 [222] dtypes.i32
224 Ops.ADD dtypes.i32 [114, 223]
225 Ops.INDEX dtypes.bf16 [112, 224]
226 Ops.LOAD dtypes.bf16 [225]
227 Ops.CONST dtypes.weakint [] 133
228 Ops.CAST dtypes.i32 [227] dtypes.i32
229 Ops.ADD dtypes.i32 [114, 228]
230 Ops.INDEX dtypes.bf16 [112, 229]
231 Ops.LOAD dtypes.bf16 [230]
232 Ops.CONST dtypes.weakint [] 134
233 Ops.CAST dtypes.i32 [232] dtypes.i32
234 Ops.ADD dtypes.i32 [114, 233]
235 Ops.INDEX dtypes.bf16 [112, 234]
236 Ops.LOAD dtypes.bf16 [235]
237 Ops.CONST dtypes.weakint [] 135
238 Ops.CAST dtypes.i32 [237] dtypes.i32
239 Ops.ADD dtypes.i32 [114, 238]
240 Ops.INDEX dtypes.bf16 [112, 239]
241 Ops.LOAD dtypes.bf16 [240]
242 Ops.CONST dtypes.weakint [] 136
243 Ops.CAST dtypes.i32 [242] dtypes.i32
244 Ops.ADD dtypes.i32 [114, 243]
245 Ops.INDEX dtypes.bf16 [112, 244]
246 Ops.LOAD dtypes.bf16 [245]
247 Ops.CONST dtypes.weakint [] 137
248 Ops.CAST dtypes.i32 [247] dtypes.i32
249 Ops.ADD dtypes.i32 [114, 248]
250 Ops.INDEX dtypes.bf16 [112, 249]
251 Ops.LOAD dtypes.bf16 [250]
252 Ops.CONST dtypes.weakint [] 138
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.ADD dtypes.i32 [114, 253]
255 Ops.INDEX dtypes.bf16 [112, 254]
256 Ops.LOAD dtypes.bf16 [255]
257 Ops.CONST dtypes.weakint [] 139
258 Ops.CAST dtypes.i32 [257] dtypes.i32
259 Ops.ADD dtypes.i32 [114, 258]
260 Ops.INDEX dtypes.bf16 [112, 259]
261 Ops.LOAD dtypes.bf16 [260]
262 Ops.CONST dtypes.weakint [] 140
263 Ops.CAST dtypes.i32 [262] dtypes.i32
264 Ops.ADD dtypes.i32 [114, 263]
265 Ops.INDEX dtypes.bf16 [112, 264]
266 Ops.LOAD dtypes.bf16 [265]
267 Ops.CONST dtypes.weakint [] 141
268 Ops.CAST dtypes.i32 [267] dtypes.i32
269 Ops.ADD dtypes.i32 [114, 268]
270 Ops.INDEX dtypes.bf16 [112, 269]
271 Ops.LOAD dtypes.bf16 [270]
272 Ops.CONST dtypes.weakint [] 142
273 Ops.CAST dtypes.i32 [272] dtypes.i32
274 Ops.ADD dtypes.i32 [114, 273]
275 Ops.INDEX dtypes.bf16 [112, 274]
276 Ops.LOAD dtypes.bf16 [275]
277 Ops.CONST dtypes.weakint [] 143
278 Ops.CAST dtypes.i32 [277] dtypes.i32
279 Ops.ADD dtypes.i32 [114, 278]
280 Ops.INDEX dtypes.bf16 [112, 279]
281 Ops.LOAD dtypes.bf16 [280]
282 Ops.STACK dtypes.bf16 [206, 211, 216, 221, 226, 231, 236, 241, 246, 251, 256, 261, 266, 271, 276, 281]
283 Ops.BITCAST dtypes.u16 [282] dtypes.u16
284 Ops.CAST dtypes.u32 [283] dtypes.u32
285 Ops.SHL dtypes.u32 [284, 107]
286 Ops.BITCAST dtypes.f32 [285] dtypes.f32
287 Ops.INDEX dtypes.f32 [109, 65]
288 Ops.STACK dtypes.f32 [287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287, 287]
289 Ops.CONST dtypes.weakint [] 64
290 Ops.CAST dtypes.i32 [289] dtypes.i32
291 Ops.ADD dtypes.i32 [114, 290]
292 Ops.INDEX dtypes.bf16 [112, 291]
293 Ops.LOAD dtypes.bf16 [292]
294 Ops.CONST dtypes.weakint [] 65
295 Ops.CAST dtypes.i32 [294] dtypes.i32
296 Ops.ADD dtypes.i32 [114, 295]
297 Ops.INDEX dtypes.bf16 [112, 296]
298 Ops.LOAD dtypes.bf16 [297]
299 Ops.CONST dtypes.weakint [] 66
300 Ops.CAST dtypes.i32 [299] dtypes.i32
301 Ops.ADD dtypes.i32 [114, 300]
302 Ops.INDEX dtypes.bf16 [112, 301]
303 Ops.LOAD dtypes.bf16 [302]
304 Ops.CONST dtypes.weakint [] 67
305 Ops.CAST dtypes.i32 [304] dtypes.i32
306 Ops.ADD dtypes.i32 [114, 305]
307 Ops.INDEX dtypes.bf16 [112, 306]
308 Ops.LOAD dtypes.bf16 [307]
309 Ops.CONST dtypes.weakint [] 68
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.ADD dtypes.i32 [114, 310]
312 Ops.INDEX dtypes.bf16 [112, 311]
313 Ops.LOAD dtypes.bf16 [312]
314 Ops.CONST dtypes.weakint [] 69
315 Ops.CAST dtypes.i32 [314] dtypes.i32
316 Ops.ADD dtypes.i32 [114, 315]
317 Ops.INDEX dtypes.bf16 [112, 316]
318 Ops.LOAD dtypes.bf16 [317]
319 Ops.CONST dtypes.weakint [] 70
320 Ops.CAST dtypes.i32 [319] dtypes.i32
321 Ops.ADD dtypes.i32 [114, 320]
322 Ops.INDEX dtypes.bf16 [112, 321]
323 Ops.LOAD dtypes.bf16 [322]
324 Ops.CONST dtypes.weakint [] 71
325 Ops.CAST dtypes.i32 [324] dtypes.i32
326 Ops.ADD dtypes.i32 [114, 325]
327 Ops.INDEX dtypes.bf16 [112, 326]
328 Ops.LOAD dtypes.bf16 [327]
329 Ops.CONST dtypes.weakint [] 72
330 Ops.CAST dtypes.i32 [329] dtypes.i32
331 Ops.ADD dtypes.i32 [114, 330]
332 Ops.INDEX dtypes.bf16 [112, 331]
333 Ops.LOAD dtypes.bf16 [332]
334 Ops.CONST dtypes.weakint [] 73
335 Ops.CAST dtypes.i32 [334] dtypes.i32
336 Ops.ADD dtypes.i32 [114, 335]
337 Ops.INDEX dtypes.bf16 [112, 336]
338 Ops.LOAD dtypes.bf16 [337]
339 Ops.CONST dtypes.weakint [] 74
340 Ops.CAST dtypes.i32 [339] dtypes.i32
341 Ops.ADD dtypes.i32 [114, 340]
342 Ops.INDEX dtypes.bf16 [112, 341]
343 Ops.LOAD dtypes.bf16 [342]
344 Ops.CONST dtypes.weakint [] 75
345 Ops.CAST dtypes.i32 [344] dtypes.i32
346 Ops.ADD dtypes.i32 [114, 345]
347 Ops.INDEX dtypes.bf16 [112, 346]
348 Ops.LOAD dtypes.bf16 [347]
349 Ops.CONST dtypes.weakint [] 76
350 Ops.CAST dtypes.i32 [349] dtypes.i32
351 Ops.ADD dtypes.i32 [114, 350]
352 Ops.INDEX dtypes.bf16 [112, 351]
353 Ops.LOAD dtypes.bf16 [352]
354 Ops.CONST dtypes.weakint [] 77
355 Ops.CAST dtypes.i32 [354] dtypes.i32
356 Ops.ADD dtypes.i32 [114, 355]
357 Ops.INDEX dtypes.bf16 [112, 356]
358 Ops.LOAD dtypes.bf16 [357]
359 Ops.CONST dtypes.weakint [] 78
360 Ops.CAST dtypes.i32 [359] dtypes.i32
361 Ops.ADD dtypes.i32 [114, 360]
362 Ops.INDEX dtypes.bf16 [112, 361]
363 Ops.LOAD dtypes.bf16 [362]
364 Ops.CONST dtypes.weakint [] 79
365 Ops.CAST dtypes.i32 [364] dtypes.i32
366 Ops.ADD dtypes.i32 [114, 365]
367 Ops.INDEX dtypes.bf16 [112, 366]
368 Ops.LOAD dtypes.bf16 [367]
369 Ops.STACK dtypes.bf16 [293, 298, 303, 308, 313, 318, 323, 328, 333, 338, 343, 348, 353, 358, 363, 368]
370 Ops.BITCAST dtypes.u16 [369] dtypes.u16
371 Ops.CAST dtypes.u32 [370] dtypes.u32
372 Ops.SHL dtypes.u32 [371, 107]
373 Ops.BITCAST dtypes.f32 [372] dtypes.f32
374 Ops.INDEX dtypes.f32 [109, 26]
375 Ops.STACK dtypes.f32 [374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374, 374]
376 Ops.INDEX dtypes.bf16 [112, 114]
377 Ops.LOAD dtypes.bf16 [376]
378 Ops.ADD dtypes.i32 [114, 65]
379 Ops.INDEX dtypes.bf16 [112, 378]
380 Ops.LOAD dtypes.bf16 [379]
381 Ops.ADD dtypes.i32 [114, 12]
382 Ops.INDEX dtypes.bf16 [112, 381]
383 Ops.LOAD dtypes.bf16 [382]
384 Ops.ADD dtypes.i32 [114, 69]
385 Ops.INDEX dtypes.bf16 [112, 384]
386 Ops.LOAD dtypes.bf16 [385]
387 Ops.ADD dtypes.i32 [114, 28]
388 Ops.INDEX dtypes.bf16 [112, 387]
389 Ops.LOAD dtypes.bf16 [388]
390 Ops.ADD dtypes.i32 [114, 16]
391 Ops.INDEX dtypes.bf16 [112, 390]
392 Ops.LOAD dtypes.bf16 [391]
393 Ops.ADD dtypes.i32 [114, 9]
394 Ops.INDEX dtypes.bf16 [112, 393]
395 Ops.LOAD dtypes.bf16 [394]
396 Ops.CONST dtypes.weakint [] 7
397 Ops.CAST dtypes.i32 [396] dtypes.i32
398 Ops.ADD dtypes.i32 [114, 397]
399 Ops.INDEX dtypes.bf16 [112, 398]
400 Ops.LOAD dtypes.bf16 [399]
401 Ops.ADD dtypes.i32 [114, 20]
402 Ops.INDEX dtypes.bf16 [112, 401]
403 Ops.LOAD dtypes.bf16 [402]
404 Ops.CONST dtypes.weakint [] 9
405 Ops.CAST dtypes.i32 [404] dtypes.i32
406 Ops.ADD dtypes.i32 [114, 405]
407 Ops.INDEX dtypes.bf16 [112, 406]
408 Ops.LOAD dtypes.bf16 [407]
409 Ops.CONST dtypes.weakint [] 10
410 Ops.CAST dtypes.i32 [409] dtypes.i32
411 Ops.ADD dtypes.i32 [114, 410]
412 Ops.INDEX dtypes.bf16 [112, 411]
413 Ops.LOAD dtypes.bf16 [412]
414 Ops.CONST dtypes.weakint [] 11
415 Ops.CAST dtypes.i32 [414] dtypes.i32
416 Ops.ADD dtypes.i32 [114, 415]
417 Ops.INDEX dtypes.bf16 [112, 416]
418 Ops.LOAD dtypes.bf16 [417]
419 Ops.ADD dtypes.i32 [114, 39]
420 Ops.INDEX dtypes.bf16 [112, 419]
421 Ops.LOAD dtypes.bf16 [420]
422 Ops.CONST dtypes.weakint [] 13
423 Ops.CAST dtypes.i32 [422] dtypes.i32
424 Ops.ADD dtypes.i32 [114, 423]
425 Ops.INDEX dtypes.bf16 [112, 424]
426 Ops.LOAD dtypes.bf16 [425]
427 Ops.CONST dtypes.weakint [] 14
428 Ops.CAST dtypes.i32 [427] dtypes.i32
429 Ops.ADD dtypes.i32 [114, 428]
430 Ops.INDEX dtypes.bf16 [112, 429]
431 Ops.LOAD dtypes.bf16 [430]
432 Ops.CONST dtypes.weakint [] 15
433 Ops.CAST dtypes.i32 [432] dtypes.i32
434 Ops.ADD dtypes.i32 [114, 433]
435 Ops.INDEX dtypes.bf16 [112, 434]
436 Ops.LOAD dtypes.bf16 [435]
437 Ops.STACK dtypes.bf16 [377, 380, 383, 386, 389, 392, 395, 400, 403, 408, 413, 418, 421, 426, 431, 436]
438 Ops.BITCAST dtypes.u16 [437] dtypes.u16
439 Ops.CAST dtypes.u32 [438] dtypes.u32
440 Ops.SHL dtypes.u32 [439, 107]
441 Ops.BITCAST dtypes.f32 [440] dtypes.f32
442 Ops.MUL dtypes.f32 [375, 441]
443 Ops.MULACC dtypes.f32 [288, 373, 442]
444 Ops.MULACC dtypes.f32 [201, 286, 443]
445 Ops.MULACC dtypes.f32 [111, 199, 444]
446 Ops.ADD dtypes.f32 [89, 445]
447 Ops.INDEX dtypes.f32 [446, 26]
448 Ops.INDEX dtypes.f32 [446, 65]
449 Ops.INDEX dtypes.f32 [446, 12]
450 Ops.INDEX dtypes.f32 [446, 69]
451 Ops.STACK dtypes.f32 [447, 448, 449, 450]
452 Ops.STORE dtypes.void [61, 451]
453 Ops.INDEX dtypes.f32 [446, 28]
454 Ops.INDEX dtypes.f32 [446, 16]
455 Ops.INDEX dtypes.f32 [446, 9]
456 Ops.INDEX dtypes.f32 [446, 397]
457 Ops.STACK dtypes.f32 [453, 454, 455, 456]
458 Ops.STORE dtypes.void [71, 457]
459 Ops.INDEX dtypes.f32 [446, 20]
460 Ops.INDEX dtypes.f32 [446, 405]
461 Ops.INDEX dtypes.f32 [446, 410]
462 Ops.INDEX dtypes.f32 [446, 415]
463 Ops.STACK dtypes.f32 [459, 460, 461, 462]
464 Ops.STORE dtypes.void [77, 463]
465 Ops.INDEX dtypes.f32 [446, 39]
466 Ops.INDEX dtypes.f32 [446, 423]
467 Ops.INDEX dtypes.f32 [446, 428]
468 Ops.INDEX dtypes.f32 [446, 433]
469 Ops.STACK dtypes.f32 [465, 466, 467, 468]
470 Ops.STORE dtypes.void [83, 469]
471 Ops.SHRINK dtypes.f32 [60, 43, 28]
472 Ops.LOAD dtypes.f32 [471]
473 Ops.INDEX dtypes.f32 [472, 26]
474 Ops.INDEX dtypes.f32 [472, 65]
475 Ops.INDEX dtypes.f32 [472, 12]
476 Ops.INDEX dtypes.f32 [472, 69]
477 Ops.SHRINK dtypes.f32 [60, 47, 28]
478 Ops.LOAD dtypes.f32 [477]
479 Ops.INDEX dtypes.f32 [478, 26]
480 Ops.INDEX dtypes.f32 [478, 65]
481 Ops.INDEX dtypes.f32 [478, 12]
482 Ops.INDEX dtypes.f32 [478, 69]
483 Ops.SHRINK dtypes.f32 [60, 51, 28]
484 Ops.LOAD dtypes.f32 [483]
485 Ops.INDEX dtypes.f32 [484, 26]
486 Ops.INDEX dtypes.f32 [484, 65]
487 Ops.INDEX dtypes.f32 [484, 12]
488 Ops.INDEX dtypes.f32 [484, 69]
489 Ops.SHRINK dtypes.f32 [60, 55, 28]
490 Ops.LOAD dtypes.f32 [489]
491 Ops.INDEX dtypes.f32 [490, 26]
492 Ops.INDEX dtypes.f32 [490, 65]
493 Ops.INDEX dtypes.f32 [490, 12]
494 Ops.INDEX dtypes.f32 [490, 69]
495 Ops.STACK dtypes.f32 [473, 474, 475, 476, 479, 480, 481, 482, 485, 486, 487, 488, 491, 492, 493, 494]
496 Ops.CONST dtypes.weakint [] 208
497 Ops.CAST dtypes.i32 [496] dtypes.i32
498 Ops.ADD dtypes.i32 [114, 497]
499 Ops.INDEX dtypes.bf16 [112, 498]
500 Ops.LOAD dtypes.bf16 [499]
501 Ops.CONST dtypes.weakint [] 209
502 Ops.CAST dtypes.i32 [501] dtypes.i32
503 Ops.ADD dtypes.i32 [114, 502]
504 Ops.INDEX dtypes.bf16 [112, 503]
505 Ops.LOAD dtypes.bf16 [504]
506 Ops.CONST dtypes.weakint [] 210
507 Ops.CAST dtypes.i32 [506] dtypes.i32
508 Ops.ADD dtypes.i32 [114, 507]
509 Ops.INDEX dtypes.bf16 [112, 508]
510 Ops.LOAD dtypes.bf16 [509]
511 Ops.CONST dtypes.weakint [] 211
512 Ops.CAST dtypes.i32 [511] dtypes.i32
513 Ops.ADD dtypes.i32 [114, 512]
514 Ops.INDEX dtypes.bf16 [112, 513]
515 Ops.LOAD dtypes.bf16 [514]
516 Ops.CONST dtypes.weakint [] 212
517 Ops.CAST dtypes.i32 [516] dtypes.i32
518 Ops.ADD dtypes.i32 [114, 517]
519 Ops.INDEX dtypes.bf16 [112, 518]
520 Ops.LOAD dtypes.bf16 [519]
521 Ops.CONST dtypes.weakint [] 213
522 Ops.CAST dtypes.i32 [521] dtypes.i32
523 Ops.ADD dtypes.i32 [114, 522]
524 Ops.INDEX dtypes.bf16 [112, 523]
525 Ops.LOAD dtypes.bf16 [524]
526 Ops.CONST dtypes.weakint [] 214
527 Ops.CAST dtypes.i32 [526] dtypes.i32
528 Ops.ADD dtypes.i32 [114, 527]
529 Ops.INDEX dtypes.bf16 [112, 528]
530 Ops.LOAD dtypes.bf16 [529]
531 Ops.CONST dtypes.weakint [] 215
532 Ops.CAST dtypes.i32 [531] dtypes.i32
533 Ops.ADD dtypes.i32 [114, 532]
534 Ops.INDEX dtypes.bf16 [112, 533]
535 Ops.LOAD dtypes.bf16 [534]
536 Ops.CONST dtypes.weakint [] 216
537 Ops.CAST dtypes.i32 [536] dtypes.i32
538 Ops.ADD dtypes.i32 [114, 537]
539 Ops.INDEX dtypes.bf16 [112, 538]
540 Ops.LOAD dtypes.bf16 [539]
541 Ops.CONST dtypes.weakint [] 217
542 Ops.CAST dtypes.i32 [541] dtypes.i32
543 Ops.ADD dtypes.i32 [114, 542]
544 Ops.INDEX dtypes.bf16 [112, 543]
545 Ops.LOAD dtypes.bf16 [544]
546 Ops.CONST dtypes.weakint [] 218
547 Ops.CAST dtypes.i32 [546] dtypes.i32
548 Ops.ADD dtypes.i32 [114, 547]
549 Ops.INDEX dtypes.bf16 [112, 548]
550 Ops.LOAD dtypes.bf16 [549]
551 Ops.CONST dtypes.weakint [] 219
552 Ops.CAST dtypes.i32 [551] dtypes.i32
553 Ops.ADD dtypes.i32 [114, 552]
554 Ops.INDEX dtypes.bf16 [112, 553]
555 Ops.LOAD dtypes.bf16 [554]
556 Ops.CONST dtypes.weakint [] 220
557 Ops.CAST dtypes.i32 [556] dtypes.i32
558 Ops.ADD dtypes.i32 [114, 557]
559 Ops.INDEX dtypes.bf16 [112, 558]
560 Ops.LOAD dtypes.bf16 [559]
561 Ops.CONST dtypes.weakint [] 221
562 Ops.CAST dtypes.i32 [561] dtypes.i32
563 Ops.ADD dtypes.i32 [114, 562]
564 Ops.INDEX dtypes.bf16 [112, 563]
565 Ops.LOAD dtypes.bf16 [564]
566 Ops.CONST dtypes.weakint [] 222
567 Ops.CAST dtypes.i32 [566] dtypes.i32
568 Ops.ADD dtypes.i32 [114, 567]
569 Ops.INDEX dtypes.bf16 [112, 568]
570 Ops.LOAD dtypes.bf16 [569]
571 Ops.CONST dtypes.weakint [] 223
572 Ops.CAST dtypes.i32 [571] dtypes.i32
573 Ops.ADD dtypes.i32 [114, 572]
574 Ops.INDEX dtypes.bf16 [112, 573]
575 Ops.LOAD dtypes.bf16 [574]
576 Ops.STACK dtypes.bf16 [500, 505, 510, 515, 520, 525, 530, 535, 540, 545, 550, 555, 560, 565, 570, 575]
577 Ops.BITCAST dtypes.u16 [576] dtypes.u16
578 Ops.CAST dtypes.u32 [577] dtypes.u32
579 Ops.SHL dtypes.u32 [578, 107]
580 Ops.BITCAST dtypes.f32 [579] dtypes.f32
581 Ops.CONST dtypes.weakint [] 144
582 Ops.CAST dtypes.i32 [581] dtypes.i32
583 Ops.ADD dtypes.i32 [114, 582]
584 Ops.INDEX dtypes.bf16 [112, 583]
585 Ops.LOAD dtypes.bf16 [584]
586 Ops.CONST dtypes.weakint [] 145
587 Ops.CAST dtypes.i32 [586] dtypes.i32
588 Ops.ADD dtypes.i32 [114, 587]
589 Ops.INDEX dtypes.bf16 [112, 588]
590 Ops.LOAD dtypes.bf16 [589]
591 Ops.CONST dtypes.weakint [] 146
592 Ops.CAST dtypes.i32 [591] dtypes.i32
593 Ops.ADD dtypes.i32 [114, 592]
594 Ops.INDEX dtypes.bf16 [112, 593]
595 Ops.LOAD dtypes.bf16 [594]
596 Ops.CONST dtypes.weakint [] 147
597 Ops.CAST dtypes.i32 [596] dtypes.i32
598 Ops.ADD dtypes.i32 [114, 597]
599 Ops.INDEX dtypes.bf16 [112, 598]
600 Ops.LOAD dtypes.bf16 [599]
601 Ops.CONST dtypes.weakint [] 148
602 Ops.CAST dtypes.i32 [601] dtypes.i32
603 Ops.ADD dtypes.i32 [114, 602]
604 Ops.INDEX dtypes.bf16 [112, 603]
605 Ops.LOAD dtypes.bf16 [604]
606 Ops.CONST dtypes.weakint [] 149
607 Ops.CAST dtypes.i32 [606] dtypes.i32
608 Ops.ADD dtypes.i32 [114, 607]
609 Ops.INDEX dtypes.bf16 [112, 608]
610 Ops.LOAD dtypes.bf16 [609]
611 Ops.CONST dtypes.weakint [] 150
612 Ops.CAST dtypes.i32 [611] dtypes.i32
613 Ops.ADD dtypes.i32 [114, 612]
614 Ops.INDEX dtypes.bf16 [112, 613]
615 Ops.LOAD dtypes.bf16 [614]
616 Ops.CONST dtypes.weakint [] 151
617 Ops.CAST dtypes.i32 [616] dtypes.i32
618 Ops.ADD dtypes.i32 [114, 617]
619 Ops.INDEX dtypes.bf16 [112, 618]
620 Ops.LOAD dtypes.bf16 [619]
621 Ops.CONST dtypes.weakint [] 152
622 Ops.CAST dtypes.i32 [621] dtypes.i32
623 Ops.ADD dtypes.i32 [114, 622]
624 Ops.INDEX dtypes.bf16 [112, 623]
625 Ops.LOAD dtypes.bf16 [624]
626 Ops.CONST dtypes.weakint [] 153
627 Ops.CAST dtypes.i32 [626] dtypes.i32
628 Ops.ADD dtypes.i32 [114, 627]
629 Ops.INDEX dtypes.bf16 [112, 628]
630 Ops.LOAD dtypes.bf16 [629]
631 Ops.CONST dtypes.weakint [] 154
632 Ops.CAST dtypes.i32 [631] dtypes.i32
633 Ops.ADD dtypes.i32 [114, 632]
634 Ops.INDEX dtypes.bf16 [112, 633]
635 Ops.LOAD dtypes.bf16 [634]
636 Ops.CONST dtypes.weakint [] 155
637 Ops.CAST dtypes.i32 [636] dtypes.i32
638 Ops.ADD dtypes.i32 [114, 637]
639 Ops.INDEX dtypes.bf16 [112, 638]
640 Ops.LOAD dtypes.bf16 [639]
641 Ops.CONST dtypes.weakint [] 156
642 Ops.CAST dtypes.i32 [641] dtypes.i32
643 Ops.ADD dtypes.i32 [114, 642]
644 Ops.INDEX dtypes.bf16 [112, 643]
645 Ops.LOAD dtypes.bf16 [644]
646 Ops.CONST dtypes.weakint [] 157
647 Ops.CAST dtypes.i32 [646] dtypes.i32
648 Ops.ADD dtypes.i32 [114, 647]
649 Ops.INDEX dtypes.bf16 [112, 648]
650 Ops.LOAD dtypes.bf16 [649]
651 Ops.CONST dtypes.weakint [] 158
652 Ops.CAST dtypes.i32 [651] dtypes.i32
653 Ops.ADD dtypes.i32 [114, 652]
654 Ops.INDEX dtypes.bf16 [112, 653]
655 Ops.LOAD dtypes.bf16 [654]
656 Ops.CONST dtypes.weakint [] 159
657 Ops.CAST dtypes.i32 [656] dtypes.i32
658 Ops.ADD dtypes.i32 [114, 657]
659 Ops.INDEX dtypes.bf16 [112, 658]
660 Ops.LOAD dtypes.bf16 [659]
661 Ops.STACK dtypes.bf16 [585, 590, 595, 600, 605, 610, 615, 620, 625, 630, 635, 640, 645, 650, 655, 660]
662 Ops.BITCAST dtypes.u16 [661] dtypes.u16
663 Ops.CAST dtypes.u32 [662] dtypes.u32
664 Ops.SHL dtypes.u32 [663, 107]
665 Ops.BITCAST dtypes.f32 [664] dtypes.f32
666 Ops.CONST dtypes.weakint [] 80
667 Ops.CAST dtypes.i32 [666] dtypes.i32
668 Ops.ADD dtypes.i32 [114, 667]
669 Ops.INDEX dtypes.bf16 [112, 668]
670 Ops.LOAD dtypes.bf16 [669]
671 Ops.CONST dtypes.weakint [] 81
672 Ops.CAST dtypes.i32 [671] dtypes.i32
673 Ops.ADD dtypes.i32 [114, 672]
674 Ops.INDEX dtypes.bf16 [112, 673]
675 Ops.LOAD dtypes.bf16 [674]
676 Ops.CONST dtypes.weakint [] 82
677 Ops.CAST dtypes.i32 [676] dtypes.i32
678 Ops.ADD dtypes.i32 [114, 677]
679 Ops.INDEX dtypes.bf16 [112, 678]
680 Ops.LOAD dtypes.bf16 [679]
681 Ops.CONST dtypes.weakint [] 83
682 Ops.CAST dtypes.i32 [681] dtypes.i32
683 Ops.ADD dtypes.i32 [114, 682]
684 Ops.INDEX dtypes.bf16 [112, 683]
685 Ops.LOAD dtypes.bf16 [684]
686 Ops.CONST dtypes.weakint [] 84
687 Ops.CAST dtypes.i32 [686] dtypes.i32
688 Ops.ADD dtypes.i32 [114, 687]
689 Ops.INDEX dtypes.bf16 [112, 688]
690 Ops.LOAD dtypes.bf16 [689]
691 Ops.CONST dtypes.weakint [] 85
692 Ops.CAST dtypes.i32 [691] dtypes.i32
693 Ops.ADD dtypes.i32 [114, 692]
694 Ops.INDEX dtypes.bf16 [112, 693]
695 Ops.LOAD dtypes.bf16 [694]
696 Ops.CONST dtypes.weakint [] 86
697 Ops.CAST dtypes.i32 [696] dtypes.i32
698 Ops.ADD dtypes.i32 [114, 697]
699 Ops.INDEX dtypes.bf16 [112, 698]
700 Ops.LOAD dtypes.bf16 [699]
701 Ops.CONST dtypes.weakint [] 87
702 Ops.CAST dtypes.i32 [701] dtypes.i32
703 Ops.ADD dtypes.i32 [114, 702]
704 Ops.INDEX dtypes.bf16 [112, 703]
705 Ops.LOAD dtypes.bf16 [704]
706 Ops.CONST dtypes.weakint [] 88
707 Ops.CAST dtypes.i32 [706] dtypes.i32
708 Ops.ADD dtypes.i32 [114, 707]
709 Ops.INDEX dtypes.bf16 [112, 708]
710 Ops.LOAD dtypes.bf16 [709]
711 Ops.CONST dtypes.weakint [] 89
712 Ops.CAST dtypes.i32 [711] dtypes.i32
713 Ops.ADD dtypes.i32 [114, 712]
714 Ops.INDEX dtypes.bf16 [112, 713]
715 Ops.LOAD dtypes.bf16 [714]
716 Ops.CONST dtypes.weakint [] 90
717 Ops.CAST dtypes.i32 [716] dtypes.i32
718 Ops.ADD dtypes.i32 [114, 717]
719 Ops.INDEX dtypes.bf16 [112, 718]
720 Ops.LOAD dtypes.bf16 [719]
721 Ops.CONST dtypes.weakint [] 91
722 Ops.CAST dtypes.i32 [721] dtypes.i32
723 Ops.ADD dtypes.i32 [114, 722]
724 Ops.INDEX dtypes.bf16 [112, 723]
725 Ops.LOAD dtypes.bf16 [724]
726 Ops.CONST dtypes.weakint [] 92
727 Ops.CAST dtypes.i32 [726] dtypes.i32
728 Ops.ADD dtypes.i32 [114, 727]
729 Ops.INDEX dtypes.bf16 [112, 728]
730 Ops.LOAD dtypes.bf16 [729]
731 Ops.CONST dtypes.weakint [] 93
732 Ops.CAST dtypes.i32 [731] dtypes.i32
733 Ops.ADD dtypes.i32 [114, 732]
734 Ops.INDEX dtypes.bf16 [112, 733]
735 Ops.LOAD dtypes.bf16 [734]
736 Ops.CONST dtypes.weakint [] 94
737 Ops.CAST dtypes.i32 [736] dtypes.i32
738 Ops.ADD dtypes.i32 [114, 737]
739 Ops.INDEX dtypes.bf16 [112, 738]
740 Ops.LOAD dtypes.bf16 [739]
741 Ops.CONST dtypes.weakint [] 95
742 Ops.CAST dtypes.i32 [741] dtypes.i32
743 Ops.ADD dtypes.i32 [114, 742]
744 Ops.INDEX dtypes.bf16 [112, 743]
745 Ops.LOAD dtypes.bf16 [744]
746 Ops.STACK dtypes.bf16 [670, 675, 680, 685, 690, 695, 700, 705, 710, 715, 720, 725, 730, 735, 740, 745]
747 Ops.BITCAST dtypes.u16 [746] dtypes.u16
748 Ops.CAST dtypes.u32 [747] dtypes.u32
749 Ops.SHL dtypes.u32 [748, 107]
750 Ops.BITCAST dtypes.f32 [749] dtypes.f32
751 Ops.ADD dtypes.i32 [114, 43]
752 Ops.INDEX dtypes.bf16 [112, 751]
753 Ops.LOAD dtypes.bf16 [752]
754 Ops.CONST dtypes.weakint [] 17
755 Ops.CAST dtypes.i32 [754] dtypes.i32
756 Ops.ADD dtypes.i32 [114, 755]
757 Ops.INDEX dtypes.bf16 [112, 756]
758 Ops.LOAD dtypes.bf16 [757]
759 Ops.CONST dtypes.weakint [] 18
760 Ops.CAST dtypes.i32 [759] dtypes.i32
761 Ops.ADD dtypes.i32 [114, 760]
762 Ops.INDEX dtypes.bf16 [112, 761]
763 Ops.LOAD dtypes.bf16 [762]
764 Ops.CONST dtypes.weakint [] 19
765 Ops.CAST dtypes.i32 [764] dtypes.i32
766 Ops.ADD dtypes.i32 [114, 765]
767 Ops.INDEX dtypes.bf16 [112, 766]
768 Ops.LOAD dtypes.bf16 [767]
769 Ops.ADD dtypes.i32 [114, 47]
770 Ops.INDEX dtypes.bf16 [112, 769]
771 Ops.LOAD dtypes.bf16 [770]
772 Ops.CONST dtypes.weakint [] 21
773 Ops.CAST dtypes.i32 [772] dtypes.i32
774 Ops.ADD dtypes.i32 [114, 773]
775 Ops.INDEX dtypes.bf16 [112, 774]
776 Ops.LOAD dtypes.bf16 [775]
777 Ops.CONST dtypes.weakint [] 22
778 Ops.CAST dtypes.i32 [777] dtypes.i32
779 Ops.ADD dtypes.i32 [114, 778]
780 Ops.INDEX dtypes.bf16 [112, 779]
781 Ops.LOAD dtypes.bf16 [780]
782 Ops.CONST dtypes.weakint [] 23
783 Ops.CAST dtypes.i32 [782] dtypes.i32
784 Ops.ADD dtypes.i32 [114, 783]
785 Ops.INDEX dtypes.bf16 [112, 784]
786 Ops.LOAD dtypes.bf16 [785]
787 Ops.ADD dtypes.i32 [114, 51]
788 Ops.INDEX dtypes.bf16 [112, 787]
789 Ops.LOAD dtypes.bf16 [788]
790 Ops.CONST dtypes.weakint [] 25
791 Ops.CAST dtypes.i32 [790] dtypes.i32
792 Ops.ADD dtypes.i32 [114, 791]
793 Ops.INDEX dtypes.bf16 [112, 792]
794 Ops.LOAD dtypes.bf16 [793]
795 Ops.CONST dtypes.weakint [] 26
796 Ops.CAST dtypes.i32 [795] dtypes.i32
797 Ops.ADD dtypes.i32 [114, 796]
798 Ops.INDEX dtypes.bf16 [112, 797]
799 Ops.LOAD dtypes.bf16 [798]
800 Ops.CONST dtypes.weakint [] 27
801 Ops.CAST dtypes.i32 [800] dtypes.i32
802 Ops.ADD dtypes.i32 [114, 801]
803 Ops.INDEX dtypes.bf16 [112, 802]
804 Ops.LOAD dtypes.bf16 [803]
805 Ops.ADD dtypes.i32 [114, 55]
806 Ops.INDEX dtypes.bf16 [112, 805]
807 Ops.LOAD dtypes.bf16 [806]
808 Ops.CONST dtypes.weakint [] 29
809 Ops.CAST dtypes.i32 [808] dtypes.i32
810 Ops.ADD dtypes.i32 [114, 809]
811 Ops.INDEX dtypes.bf16 [112, 810]
812 Ops.LOAD dtypes.bf16 [811]
813 Ops.CONST dtypes.weakint [] 30
814 Ops.CAST dtypes.i32 [813] dtypes.i32
815 Ops.ADD dtypes.i32 [114, 814]
816 Ops.INDEX dtypes.bf16 [112, 815]
817 Ops.LOAD dtypes.bf16 [816]
818 Ops.CONST dtypes.weakint [] 31
819 Ops.CAST dtypes.i32 [818] dtypes.i32
820 Ops.ADD dtypes.i32 [114, 819]
821 Ops.INDEX dtypes.bf16 [112, 820]
822 Ops.LOAD dtypes.bf16 [821]
823 Ops.STACK dtypes.bf16 [753, 758, 763, 768, 771, 776, 781, 786, 789, 794, 799, 804, 807, 812, 817, 822]
824 Ops.BITCAST dtypes.u16 [823] dtypes.u16
825 Ops.CAST dtypes.u32 [824] dtypes.u32
826 Ops.SHL dtypes.u32 [825, 107]
827 Ops.BITCAST dtypes.f32 [826] dtypes.f32
828 Ops.MUL dtypes.f32 [375, 827]
829 Ops.MULACC dtypes.f32 [288, 750, 828]
830 Ops.MULACC dtypes.f32 [201, 665, 829]
831 Ops.MULACC dtypes.f32 [111, 580, 830]
832 Ops.ADD dtypes.f32 [495, 831]
833 Ops.INDEX dtypes.f32 [832, 26]
834 Ops.INDEX dtypes.f32 [832, 65]
835 Ops.INDEX dtypes.f32 [832, 12]
836 Ops.INDEX dtypes.f32 [832, 69]
837 Ops.STACK dtypes.f32 [833, 834, 835, 836]
838 Ops.STORE dtypes.void [471, 837]
839 Ops.INDEX dtypes.f32 [832, 28]
840 Ops.INDEX dtypes.f32 [832, 16]
841 Ops.INDEX dtypes.f32 [832, 9]
842 Ops.INDEX dtypes.f32 [832, 397]
843 Ops.STACK dtypes.f32 [839, 840, 841, 842]
844 Ops.STORE dtypes.void [477, 843]
845 Ops.INDEX dtypes.f32 [832, 20]
846 Ops.INDEX dtypes.f32 [832, 405]
847 Ops.INDEX dtypes.f32 [832, 410]
848 Ops.INDEX dtypes.f32 [832, 415]
849 Ops.STACK dtypes.f32 [845, 846, 847, 848]
850 Ops.STORE dtypes.void [483, 849]
851 Ops.INDEX dtypes.f32 [832, 39]
852 Ops.INDEX dtypes.f32 [832, 423]
853 Ops.INDEX dtypes.f32 [832, 428]
854 Ops.INDEX dtypes.f32 [832, 433]
855 Ops.STACK dtypes.f32 [851, 852, 853, 854]
856 Ops.STORE dtypes.void [489, 855]
857 Ops.AFTER dtypes.void [0, 452, 458, 464, 470, 838, 844, 850, 856]
858 Ops.END dtypes.void [857, 59]
859 Ops.AFTER dtypes.f32 [23, 858]
860 Ops.SHRINK dtypes.f32 [859, 26, 28]
861 Ops.LOAD dtypes.f32 [860]
862 Ops.INDEX dtypes.f32 [861, 26]
863 Ops.INDEX dtypes.f32 [861, 65]
864 Ops.INDEX dtypes.f32 [861, 12]
865 Ops.INDEX dtypes.f32 [861, 69]
866 Ops.SHRINK dtypes.f32 [859, 28, 28]
867 Ops.LOAD dtypes.f32 [866]
868 Ops.INDEX dtypes.f32 [867, 26]
869 Ops.INDEX dtypes.f32 [867, 65]
870 Ops.INDEX dtypes.f32 [867, 12]
871 Ops.INDEX dtypes.f32 [867, 69]
872 Ops.SHRINK dtypes.f32 [859, 20, 28]
873 Ops.LOAD dtypes.f32 [872]
874 Ops.INDEX dtypes.f32 [873, 26]
875 Ops.INDEX dtypes.f32 [873, 65]
876 Ops.INDEX dtypes.f32 [873, 12]
877 Ops.INDEX dtypes.f32 [873, 69]
878 Ops.SHRINK dtypes.f32 [859, 39, 28]
879 Ops.LOAD dtypes.f32 [878]
880 Ops.INDEX dtypes.f32 [879, 26]
881 Ops.INDEX dtypes.f32 [879, 65]
882 Ops.INDEX dtypes.f32 [879, 12]
883 Ops.INDEX dtypes.f32 [879, 69]
884 Ops.SHRINK dtypes.f32 [859, 43, 28]
885 Ops.LOAD dtypes.f32 [884]
886 Ops.INDEX dtypes.f32 [885, 26]
887 Ops.INDEX dtypes.f32 [885, 65]
888 Ops.INDEX dtypes.f32 [885, 12]
889 Ops.INDEX dtypes.f32 [885, 69]
890 Ops.SHRINK dtypes.f32 [859, 47, 28]
891 Ops.LOAD dtypes.f32 [890]
892 Ops.INDEX dtypes.f32 [891, 26]
893 Ops.INDEX dtypes.f32 [891, 65]
894 Ops.INDEX dtypes.f32 [891, 12]
895 Ops.INDEX dtypes.f32 [891, 69]
896 Ops.SHRINK dtypes.f32 [859, 51, 28]
897 Ops.LOAD dtypes.f32 [896]
898 Ops.INDEX dtypes.f32 [897, 26]
899 Ops.INDEX dtypes.f32 [897, 65]
900 Ops.INDEX dtypes.f32 [897, 12]
901 Ops.INDEX dtypes.f32 [897, 69]
902 Ops.SHRINK dtypes.f32 [859, 55, 28]
903 Ops.LOAD dtypes.f32 [902]
904 Ops.INDEX dtypes.f32 [903, 26]
905 Ops.INDEX dtypes.f32 [903, 65]
906 Ops.INDEX dtypes.f32 [903, 12]
907 Ops.INDEX dtypes.f32 [903, 69]
908 Ops.STACK dtypes.f32 [862, 863, 864, 865, 868, 869, 870, 871, 874, 875, 876, 877, 880, 881, 882, 883, 886, 887, 888, 889, 892, 893, 894, 895, 898, 899, 900, 901, 904, 905, 906, 907]
909 Ops.CMPNE dtypes.bool [908, 908]
910 Ops.BITCAST dtypes.u32 [908] dtypes.u32
911 Ops.CONST dtypes.weakint [] 4194304
912 Ops.CAST dtypes.u32 [911] dtypes.u32
913 Ops.OR dtypes.u32 [910, 912]
914 Ops.SHR dtypes.u32 [910, 107]
915 Ops.CAST dtypes.u32 [64] dtypes.u32
916 Ops.AND dtypes.u32 [914, 915]
917 Ops.ADD dtypes.u32 [910, 916]
918 Ops.CONST dtypes.weakint [] 32767
919 Ops.CAST dtypes.u32 [918] dtypes.u32
920 Ops.ADD dtypes.u32 [917, 919]
921 Ops.WHERE dtypes.u32 [909, 913, 920]
922 Ops.SHR dtypes.u32 [921, 107]
923 Ops.CAST dtypes.u16 [922] dtypes.u16
924 Ops.BITCAST dtypes.bf16 [923] dtypes.bf16
925 Ops.INDEX dtypes.bf16 [924, 26]
926 Ops.INDEX dtypes.bf16 [924, 65]
927 Ops.INDEX dtypes.bf16 [924, 12]
928 Ops.INDEX dtypes.bf16 [924, 69]
929 Ops.INDEX dtypes.bf16 [924, 28]
930 Ops.INDEX dtypes.bf16 [924, 16]
931 Ops.INDEX dtypes.bf16 [924, 9]
932 Ops.INDEX dtypes.bf16 [924, 397]
933 Ops.STACK dtypes.bf16 [925, 926, 927, 928, 929, 930, 931, 932]
934 Ops.STORE dtypes.void [21, 933]
935 Ops.ADD dtypes.i32 [18, 20]
936 Ops.SHRINK dtypes.bf16 [2, 935, 20]
937 Ops.INDEX dtypes.bf16 [924, 20]
938 Ops.INDEX dtypes.bf16 [924, 405]
939 Ops.INDEX dtypes.bf16 [924, 410]
940 Ops.INDEX dtypes.bf16 [924, 415]
941 Ops.INDEX dtypes.bf16 [924, 39]
942 Ops.INDEX dtypes.bf16 [924, 423]
943 Ops.INDEX dtypes.bf16 [924, 428]
944 Ops.INDEX dtypes.bf16 [924, 433]
945 Ops.STACK dtypes.bf16 [937, 938, 939, 940, 941, 942, 943, 944]
946 Ops.STORE dtypes.void [936, 945]
947 Ops.ADD dtypes.i32 [18, 43]
948 Ops.SHRINK dtypes.bf16 [2, 947, 20]
949 Ops.INDEX dtypes.bf16 [924, 43]
950 Ops.INDEX dtypes.bf16 [924, 755]
951 Ops.INDEX dtypes.bf16 [924, 760]
952 Ops.INDEX dtypes.bf16 [924, 765]
953 Ops.INDEX dtypes.bf16 [924, 47]
954 Ops.INDEX dtypes.bf16 [924, 773]
955 Ops.INDEX dtypes.bf16 [924, 778]
956 Ops.INDEX dtypes.bf16 [924, 783]
957 Ops.STACK dtypes.bf16 [949, 950, 951, 952, 953, 954, 955, 956]
958 Ops.STORE dtypes.void [948, 957]
959 Ops.ADD dtypes.i32 [18, 51]
960 Ops.SHRINK dtypes.bf16 [2, 959, 20]
961 Ops.INDEX dtypes.bf16 [924, 51]
962 Ops.INDEX dtypes.bf16 [924, 791]
963 Ops.INDEX dtypes.bf16 [924, 796]
964 Ops.INDEX dtypes.bf16 [924, 801]
965 Ops.INDEX dtypes.bf16 [924, 55]
966 Ops.INDEX dtypes.bf16 [924, 809]
967 Ops.INDEX dtypes.bf16 [924, 814]
968 Ops.INDEX dtypes.bf16 [924, 819]
969 Ops.STACK dtypes.bf16 [961, 962, 963, 964, 965, 966, 967, 968]
970 Ops.STORE dtypes.void [960, 969]
971 Ops.AFTER dtypes.void [0, 934, 946, 958, 970]
972 Ops.END dtypes.void [971, 14]
973 Ops.END dtypes.void [972, 6]
974 Ops.SINK dtypes.void [973] KernelInfo(name="r_64_2_16_2_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST))), optimized=True, split=(64, 3, 4))
975 Ops.CONST dtypes.weakint [] 40
976 Ops.PARAM dtypes.u8 [975] ParamArg(slot=0, dtype=dtypes.u8, name="args")
977 Ops.BITCAST dtypes.u64 [976] dtypes.u64
978 Ops.INDEX dtypes.u64 [977, 26]
979 Ops.LOAD dtypes.u64 [978]
980 Ops.REFPARAM dtypes.bf16 [1, 979] ParamArg(slot=0, dtype=dtypes.bf16)
981 Ops.BITCAST dtypes.i32 [976] dtypes.i32
982 Ops.INDEX dtypes.i32 [981, 9]
983 Ops.LOAD dtypes.i32 [982]
984 Ops.INDEX dtypes.i32 [981, 397]
985 Ops.LOAD dtypes.i32 [984]
986 Ops.SUB dtypes.i32 [985, 983]
987 Ops.RANGE dtypes.i32 [986] (AxisType.WEAK, 1)
988 Ops.ADD dtypes.i32 [983, 987]
989 Ops.SHL dtypes.i32 [988, 9]
990 Ops.AFTER dtypes.i32 [12, 987]
991 Ops.RANGE dtypes.i32 [990] (AxisType.WEAK, 2)
992 Ops.SHL dtypes.i32 [991, 16]
993 Ops.ADD dtypes.i32 [989, 992]
994 Ops.SHRINK dtypes.bf16 [980, 993, 20]
995 Ops.AFTER dtypes.f32 [23, 988, 991]
996 Ops.SHRINK dtypes.f32 [995, 26, 28]
997 Ops.STORE dtypes.void [996, 32]
998 Ops.SHRINK dtypes.f32 [995, 28, 28]
999 Ops.STORE dtypes.void [998, 32]
1000 Ops.SHRINK dtypes.f32 [995, 20, 28]
1001 Ops.STORE dtypes.void [1000, 32]
1002 Ops.SHRINK dtypes.f32 [995, 39, 28]
1003 Ops.STORE dtypes.void [1002, 32]
1004 Ops.SHRINK dtypes.f32 [995, 43, 28]
1005 Ops.STORE dtypes.void [1004, 32]
1006 Ops.SHRINK dtypes.f32 [995, 47, 28]
1007 Ops.STORE dtypes.void [1006, 32]
1008 Ops.SHRINK dtypes.f32 [995, 51, 28]
1009 Ops.STORE dtypes.void [1008, 32]
1010 Ops.SHRINK dtypes.f32 [995, 55, 28]
1011 Ops.STORE dtypes.void [1010, 32]
1012 Ops.AFTER dtypes.i32 [43, 991]
1013 Ops.RANGE dtypes.i32 [1012] (AxisType.WEAK, 0)
1014 Ops.AFTER dtypes.f32 [23, 997, 999, 1001, 1003, 1005, 1007, 1009, 1011, 1013]
1015 Ops.SHRINK dtypes.f32 [1014, 26, 28]
1016 Ops.LOAD dtypes.f32 [1015]
1017 Ops.INDEX dtypes.f32 [1016, 26]
1018 Ops.INDEX dtypes.f32 [1016, 65]
1019 Ops.INDEX dtypes.f32 [1016, 12]
1020 Ops.INDEX dtypes.f32 [1016, 69]
1021 Ops.SHRINK dtypes.f32 [1014, 28, 28]
1022 Ops.LOAD dtypes.f32 [1021]
1023 Ops.INDEX dtypes.f32 [1022, 26]
1024 Ops.INDEX dtypes.f32 [1022, 65]
1025 Ops.INDEX dtypes.f32 [1022, 12]
1026 Ops.INDEX dtypes.f32 [1022, 69]
1027 Ops.SHRINK dtypes.f32 [1014, 20, 28]
1028 Ops.LOAD dtypes.f32 [1027]
1029 Ops.INDEX dtypes.f32 [1028, 26]
1030 Ops.INDEX dtypes.f32 [1028, 65]
1031 Ops.INDEX dtypes.f32 [1028, 12]
1032 Ops.INDEX dtypes.f32 [1028, 69]
1033 Ops.SHRINK dtypes.f32 [1014, 39, 28]
1034 Ops.LOAD dtypes.f32 [1033]
1035 Ops.INDEX dtypes.f32 [1034, 26]
1036 Ops.INDEX dtypes.f32 [1034, 65]
1037 Ops.INDEX dtypes.f32 [1034, 12]
1038 Ops.INDEX dtypes.f32 [1034, 69]
1039 Ops.STACK dtypes.f32 [1017, 1018, 1019, 1020, 1023, 1024, 1025, 1026, 1029, 1030, 1031, 1032, 1035, 1036, 1037, 1038]
1040 Ops.INDEX dtypes.u64 [977, 65]
1041 Ops.LOAD dtypes.u64 [1040]
1042 Ops.REFPARAM dtypes.bf16 [1, 1041] ParamArg(slot=1, dtype=dtypes.bf16)
1043 Ops.SHL dtypes.i32 [1013, 12]
1044 Ops.ADD dtypes.i32 [1043, 989]
1045 Ops.INDEX dtypes.bf16 [1042, 1044]
1046 Ops.LOAD dtypes.bf16 [1045]
1047 Ops.ADD dtypes.i32 [1044, 65]
1048 Ops.INDEX dtypes.bf16 [1042, 1047]
1049 Ops.LOAD dtypes.bf16 [1048]
1050 Ops.ADD dtypes.i32 [1044, 12]
1051 Ops.INDEX dtypes.bf16 [1042, 1050]
1052 Ops.LOAD dtypes.bf16 [1051]
1053 Ops.ADD dtypes.i32 [1044, 69]
1054 Ops.INDEX dtypes.bf16 [1042, 1053]
1055 Ops.LOAD dtypes.bf16 [1054]
1056 Ops.STACK dtypes.bf16 [1046, 1049, 1052, 1055]
1057 Ops.BITCAST dtypes.u16 [1056] dtypes.u16
1058 Ops.CAST dtypes.u32 [1057] dtypes.u32
1059 Ops.SHL dtypes.u32 [1058, 107]
1060 Ops.BITCAST dtypes.f32 [1059] dtypes.f32
1061 Ops.INDEX dtypes.f32 [1060, 69]
1062 Ops.STACK dtypes.f32 [1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061, 1061]
1063 Ops.INDEX dtypes.u64 [977, 12]
1064 Ops.LOAD dtypes.u64 [1063]
1065 Ops.REFPARAM dtypes.bf16 [1, 1064] ParamArg(slot=2, dtype=dtypes.bf16)
1066 Ops.SHL dtypes.i32 [1013, 20]
1067 Ops.ADD dtypes.i32 [1066, 992]
1068 Ops.ADD dtypes.i32 [1067, 116]
1069 Ops.INDEX dtypes.bf16 [1065, 1068]
1070 Ops.LOAD dtypes.bf16 [1069]
1071 Ops.ADD dtypes.i32 [1067, 121]
1072 Ops.INDEX dtypes.bf16 [1065, 1071]
1073 Ops.LOAD dtypes.bf16 [1072]
1074 Ops.ADD dtypes.i32 [1067, 126]
1075 Ops.INDEX dtypes.bf16 [1065, 1074]
1076 Ops.LOAD dtypes.bf16 [1075]
1077 Ops.ADD dtypes.i32 [1067, 131]
1078 Ops.INDEX dtypes.bf16 [1065, 1077]
1079 Ops.LOAD dtypes.bf16 [1078]
1080 Ops.ADD dtypes.i32 [1067, 136]
1081 Ops.INDEX dtypes.bf16 [1065, 1080]
1082 Ops.LOAD dtypes.bf16 [1081]
1083 Ops.ADD dtypes.i32 [1067, 141]
1084 Ops.INDEX dtypes.bf16 [1065, 1083]
1085 Ops.LOAD dtypes.bf16 [1084]
1086 Ops.ADD dtypes.i32 [1067, 146]
1087 Ops.INDEX dtypes.bf16 [1065, 1086]
1088 Ops.LOAD dtypes.bf16 [1087]
1089 Ops.ADD dtypes.i32 [1067, 151]
1090 Ops.INDEX dtypes.bf16 [1065, 1089]
1091 Ops.LOAD dtypes.bf16 [1090]
1092 Ops.ADD dtypes.i32 [1067, 156]
1093 Ops.INDEX dtypes.bf16 [1065, 1092]
1094 Ops.LOAD dtypes.bf16 [1093]
1095 Ops.ADD dtypes.i32 [1067, 161]
1096 Ops.INDEX dtypes.bf16 [1065, 1095]
1097 Ops.LOAD dtypes.bf16 [1096]
1098 Ops.ADD dtypes.i32 [1067, 166]
1099 Ops.INDEX dtypes.bf16 [1065, 1098]
1100 Ops.LOAD dtypes.bf16 [1099]
1101 Ops.ADD dtypes.i32 [1067, 171]
1102 Ops.INDEX dtypes.bf16 [1065, 1101]
1103 Ops.LOAD dtypes.bf16 [1102]
1104 Ops.ADD dtypes.i32 [1067, 176]
1105 Ops.INDEX dtypes.bf16 [1065, 1104]
1106 Ops.LOAD dtypes.bf16 [1105]
1107 Ops.ADD dtypes.i32 [1067, 181]
1108 Ops.INDEX dtypes.bf16 [1065, 1107]
1109 Ops.LOAD dtypes.bf16 [1108]
1110 Ops.ADD dtypes.i32 [1067, 186]
1111 Ops.INDEX dtypes.bf16 [1065, 1110]
1112 Ops.LOAD dtypes.bf16 [1111]
1113 Ops.ADD dtypes.i32 [1067, 191]
1114 Ops.INDEX dtypes.bf16 [1065, 1113]
1115 Ops.LOAD dtypes.bf16 [1114]
1116 Ops.STACK dtypes.bf16 [1070, 1073, 1076, 1079, 1082, 1085, 1088, 1091, 1094, 1097, 1100, 1103, 1106, 1109, 1112, 1115]
1117 Ops.BITCAST dtypes.u16 [1116] dtypes.u16
1118 Ops.CAST dtypes.u32 [1117] dtypes.u32
1119 Ops.SHL dtypes.u32 [1118, 107]
1120 Ops.BITCAST dtypes.f32 [1119] dtypes.f32
1121 Ops.INDEX dtypes.f32 [1060, 12]
1122 Ops.STACK dtypes.f32 [1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121, 1121]
1123 Ops.ADD dtypes.i32 [1067, 203]
1124 Ops.INDEX dtypes.bf16 [1065, 1123]
1125 Ops.LOAD dtypes.bf16 [1124]
1126 Ops.ADD dtypes.i32 [1067, 208]
1127 Ops.INDEX dtypes.bf16 [1065, 1126]
1128 Ops.LOAD dtypes.bf16 [1127]
1129 Ops.ADD dtypes.i32 [1067, 213]
1130 Ops.INDEX dtypes.bf16 [1065, 1129]
1131 Ops.LOAD dtypes.bf16 [1130]
1132 Ops.ADD dtypes.i32 [1067, 218]
1133 Ops.INDEX dtypes.bf16 [1065, 1132]
1134 Ops.LOAD dtypes.bf16 [1133]
1135 Ops.ADD dtypes.i32 [1067, 223]
1136 Ops.INDEX dtypes.bf16 [1065, 1135]
1137 Ops.LOAD dtypes.bf16 [1136]
1138 Ops.ADD dtypes.i32 [1067, 228]
1139 Ops.INDEX dtypes.bf16 [1065, 1138]
1140 Ops.LOAD dtypes.bf16 [1139]
1141 Ops.ADD dtypes.i32 [1067, 233]
1142 Ops.INDEX dtypes.bf16 [1065, 1141]
1143 Ops.LOAD dtypes.bf16 [1142]
1144 Ops.ADD dtypes.i32 [1067, 238]
1145 Ops.INDEX dtypes.bf16 [1065, 1144]
1146 Ops.LOAD dtypes.bf16 [1145]
1147 Ops.ADD dtypes.i32 [1067, 243]
1148 Ops.INDEX dtypes.bf16 [1065, 1147]
1149 Ops.LOAD dtypes.bf16 [1148]
1150 Ops.ADD dtypes.i32 [1067, 248]
1151 Ops.INDEX dtypes.bf16 [1065, 1150]
1152 Ops.LOAD dtypes.bf16 [1151]
1153 Ops.ADD dtypes.i32 [1067, 253]
1154 Ops.INDEX dtypes.bf16 [1065, 1153]
1155 Ops.LOAD dtypes.bf16 [1154]
1156 Ops.ADD dtypes.i32 [1067, 258]
1157 Ops.INDEX dtypes.bf16 [1065, 1156]
1158 Ops.LOAD dtypes.bf16 [1157]
1159 Ops.ADD dtypes.i32 [1067, 263]
1160 Ops.INDEX dtypes.bf16 [1065, 1159]
1161 Ops.LOAD dtypes.bf16 [1160]
1162 Ops.ADD dtypes.i32 [1067, 268]
1163 Ops.INDEX dtypes.bf16 [1065, 1162]
1164 Ops.LOAD dtypes.bf16 [1163]
1165 Ops.ADD dtypes.i32 [1067, 273]
1166 Ops.INDEX dtypes.bf16 [1065, 1165]
1167 Ops.LOAD dtypes.bf16 [1166]
1168 Ops.ADD dtypes.i32 [1067, 278]
1169 Ops.INDEX dtypes.bf16 [1065, 1168]
1170 Ops.LOAD dtypes.bf16 [1169]
1171 Ops.STACK dtypes.bf16 [1125, 1128, 1131, 1134, 1137, 1140, 1143, 1146, 1149, 1152, 1155, 1158, 1161, 1164, 1167, 1170]
1172 Ops.BITCAST dtypes.u16 [1171] dtypes.u16
1173 Ops.CAST dtypes.u32 [1172] dtypes.u32
1174 Ops.SHL dtypes.u32 [1173, 107]
1175 Ops.BITCAST dtypes.f32 [1174] dtypes.f32
1176 Ops.INDEX dtypes.f32 [1060, 65]
1177 Ops.STACK dtypes.f32 [1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176, 1176]
1178 Ops.ADD dtypes.i32 [1067, 290]
1179 Ops.INDEX dtypes.bf16 [1065, 1178]
1180 Ops.LOAD dtypes.bf16 [1179]
1181 Ops.ADD dtypes.i32 [1067, 295]
1182 Ops.INDEX dtypes.bf16 [1065, 1181]
1183 Ops.LOAD dtypes.bf16 [1182]
1184 Ops.ADD dtypes.i32 [1067, 300]
1185 Ops.INDEX dtypes.bf16 [1065, 1184]
1186 Ops.LOAD dtypes.bf16 [1185]
1187 Ops.ADD dtypes.i32 [1067, 305]
1188 Ops.INDEX dtypes.bf16 [1065, 1187]
1189 Ops.LOAD dtypes.bf16 [1188]
1190 Ops.ADD dtypes.i32 [1067, 310]
1191 Ops.INDEX dtypes.bf16 [1065, 1190]
1192 Ops.LOAD dtypes.bf16 [1191]
1193 Ops.ADD dtypes.i32 [1067, 315]
1194 Ops.INDEX dtypes.bf16 [1065, 1193]
1195 Ops.LOAD dtypes.bf16 [1194]
1196 Ops.ADD dtypes.i32 [1067, 320]
1197 Ops.INDEX dtypes.bf16 [1065, 1196]
1198 Ops.LOAD dtypes.bf16 [1197]
1199 Ops.ADD dtypes.i32 [1067, 325]
1200 Ops.INDEX dtypes.bf16 [1065, 1199]
1201 Ops.LOAD dtypes.bf16 [1200]
1202 Ops.ADD dtypes.i32 [1067, 330]
1203 Ops.INDEX dtypes.bf16 [1065, 1202]
1204 Ops.LOAD dtypes.bf16 [1203]
1205 Ops.ADD dtypes.i32 [1067, 335]
1206 Ops.INDEX dtypes.bf16 [1065, 1205]
1207 Ops.LOAD dtypes.bf16 [1206]
1208 Ops.ADD dtypes.i32 [1067, 340]
1209 Ops.INDEX dtypes.bf16 [1065, 1208]
1210 Ops.LOAD dtypes.bf16 [1209]
1211 Ops.ADD dtypes.i32 [1067, 345]
1212 Ops.INDEX dtypes.bf16 [1065, 1211]
1213 Ops.LOAD dtypes.bf16 [1212]
1214 Ops.ADD dtypes.i32 [1067, 350]
1215 Ops.INDEX dtypes.bf16 [1065, 1214]
1216 Ops.LOAD dtypes.bf16 [1215]
1217 Ops.ADD dtypes.i32 [1067, 355]
1218 Ops.INDEX dtypes.bf16 [1065, 1217]
1219 Ops.LOAD dtypes.bf16 [1218]
1220 Ops.ADD dtypes.i32 [1067, 360]
1221 Ops.INDEX dtypes.bf16 [1065, 1220]
1222 Ops.LOAD dtypes.bf16 [1221]
1223 Ops.ADD dtypes.i32 [1067, 365]
1224 Ops.INDEX dtypes.bf16 [1065, 1223]
1225 Ops.LOAD dtypes.bf16 [1224]
1226 Ops.STACK dtypes.bf16 [1180, 1183, 1186, 1189, 1192, 1195, 1198, 1201, 1204, 1207, 1210, 1213, 1216, 1219, 1222, 1225]
1227 Ops.BITCAST dtypes.u16 [1226] dtypes.u16
1228 Ops.CAST dtypes.u32 [1227] dtypes.u32
1229 Ops.SHL dtypes.u32 [1228, 107]
1230 Ops.BITCAST dtypes.f32 [1229] dtypes.f32
1231 Ops.INDEX dtypes.f32 [1060, 26]
1232 Ops.STACK dtypes.f32 [1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231, 1231]
1233 Ops.INDEX dtypes.bf16 [1065, 1067]
1234 Ops.LOAD dtypes.bf16 [1233]
1235 Ops.ADD dtypes.i32 [1067, 65]
1236 Ops.INDEX dtypes.bf16 [1065, 1235]
1237 Ops.LOAD dtypes.bf16 [1236]
1238 Ops.ADD dtypes.i32 [1067, 12]
1239 Ops.INDEX dtypes.bf16 [1065, 1238]
1240 Ops.LOAD dtypes.bf16 [1239]
1241 Ops.ADD dtypes.i32 [1067, 69]
1242 Ops.INDEX dtypes.bf16 [1065, 1241]
1243 Ops.LOAD dtypes.bf16 [1242]
1244 Ops.ADD dtypes.i32 [1067, 28]
1245 Ops.INDEX dtypes.bf16 [1065, 1244]
1246 Ops.LOAD dtypes.bf16 [1245]
1247 Ops.ADD dtypes.i32 [1067, 16]
1248 Ops.INDEX dtypes.bf16 [1065, 1247]
1249 Ops.LOAD dtypes.bf16 [1248]
1250 Ops.ADD dtypes.i32 [1067, 9]
1251 Ops.INDEX dtypes.bf16 [1065, 1250]
1252 Ops.LOAD dtypes.bf16 [1251]
1253 Ops.ADD dtypes.i32 [1067, 397]
1254 Ops.INDEX dtypes.bf16 [1065, 1253]
1255 Ops.LOAD dtypes.bf16 [1254]
1256 Ops.ADD dtypes.i32 [1067, 20]
1257 Ops.INDEX dtypes.bf16 [1065, 1256]
1258 Ops.LOAD dtypes.bf16 [1257]
1259 Ops.ADD dtypes.i32 [1067, 405]
1260 Ops.INDEX dtypes.bf16 [1065, 1259]
1261 Ops.LOAD dtypes.bf16 [1260]
1262 Ops.ADD dtypes.i32 [1067, 410]
1263 Ops.INDEX dtypes.bf16 [1065, 1262]
1264 Ops.LOAD dtypes.bf16 [1263]
1265 Ops.ADD dtypes.i32 [1067, 415]
1266 Ops.INDEX dtypes.bf16 [1065, 1265]
1267 Ops.LOAD dtypes.bf16 [1266]
1268 Ops.ADD dtypes.i32 [1067, 39]
1269 Ops.INDEX dtypes.bf16 [1065, 1268]
1270 Ops.LOAD dtypes.bf16 [1269]
1271 Ops.ADD dtypes.i32 [1067, 423]
1272 Ops.INDEX dtypes.bf16 [1065, 1271]
1273 Ops.LOAD dtypes.bf16 [1272]
1274 Ops.ADD dtypes.i32 [1067, 428]
1275 Ops.INDEX dtypes.bf16 [1065, 1274]
1276 Ops.LOAD dtypes.bf16 [1275]
1277 Ops.ADD dtypes.i32 [1067, 433]
1278 Ops.INDEX dtypes.bf16 [1065, 1277]
1279 Ops.LOAD dtypes.bf16 [1278]
1280 Ops.STACK dtypes.bf16 [1234, 1237, 1240, 1243, 1246, 1249, 1252, 1255, 1258, 1261, 1264, 1267, 1270, 1273, 1276, 1279]
1281 Ops.BITCAST dtypes.u16 [1280] dtypes.u16
1282 Ops.CAST dtypes.u32 [1281] dtypes.u32
1283 Ops.SHL dtypes.u32 [1282, 107]
1284 Ops.BITCAST dtypes.f32 [1283] dtypes.f32
1285 Ops.MUL dtypes.f32 [1232, 1284]
1286 Ops.MULACC dtypes.f32 [1177, 1230, 1285]
1287 Ops.MULACC dtypes.f32 [1122, 1175, 1286]
1288 Ops.MULACC dtypes.f32 [1062, 1120, 1287]
1289 Ops.ADD dtypes.f32 [1039, 1288]
1290 Ops.INDEX dtypes.f32 [1289, 26]
1291 Ops.INDEX dtypes.f32 [1289, 65]
1292 Ops.INDEX dtypes.f32 [1289, 12]
1293 Ops.INDEX dtypes.f32 [1289, 69]
1294 Ops.STACK dtypes.f32 [1290, 1291, 1292, 1293]
1295 Ops.STORE dtypes.void [1015, 1294]
1296 Ops.INDEX dtypes.f32 [1289, 28]
1297 Ops.INDEX dtypes.f32 [1289, 16]
1298 Ops.INDEX dtypes.f32 [1289, 9]
1299 Ops.INDEX dtypes.f32 [1289, 397]
1300 Ops.STACK dtypes.f32 [1296, 1297, 1298, 1299]
1301 Ops.STORE dtypes.void [1021, 1300]
1302 Ops.INDEX dtypes.f32 [1289, 20]
1303 Ops.INDEX dtypes.f32 [1289, 405]
1304 Ops.INDEX dtypes.f32 [1289, 410]
1305 Ops.INDEX dtypes.f32 [1289, 415]
1306 Ops.STACK dtypes.f32 [1302, 1303, 1304, 1305]
1307 Ops.STORE dtypes.void [1027, 1306]
1308 Ops.INDEX dtypes.f32 [1289, 39]
1309 Ops.INDEX dtypes.f32 [1289, 423]
1310 Ops.INDEX dtypes.f32 [1289, 428]
1311 Ops.INDEX dtypes.f32 [1289, 433]
1312 Ops.STACK dtypes.f32 [1308, 1309, 1310, 1311]
1313 Ops.STORE dtypes.void [1033, 1312]
1314 Ops.SHRINK dtypes.f32 [1014, 43, 28]
1315 Ops.LOAD dtypes.f32 [1314]
1316 Ops.INDEX dtypes.f32 [1315, 26]
1317 Ops.INDEX dtypes.f32 [1315, 65]
1318 Ops.INDEX dtypes.f32 [1315, 12]
1319 Ops.INDEX dtypes.f32 [1315, 69]
1320 Ops.SHRINK dtypes.f32 [1014, 47, 28]
1321 Ops.LOAD dtypes.f32 [1320]
1322 Ops.INDEX dtypes.f32 [1321, 26]
1323 Ops.INDEX dtypes.f32 [1321, 65]
1324 Ops.INDEX dtypes.f32 [1321, 12]
1325 Ops.INDEX dtypes.f32 [1321, 69]
1326 Ops.SHRINK dtypes.f32 [1014, 51, 28]
1327 Ops.LOAD dtypes.f32 [1326]
1328 Ops.INDEX dtypes.f32 [1327, 26]
1329 Ops.INDEX dtypes.f32 [1327, 65]
1330 Ops.INDEX dtypes.f32 [1327, 12]
1331 Ops.INDEX dtypes.f32 [1327, 69]
1332 Ops.SHRINK dtypes.f32 [1014, 55, 28]
1333 Ops.LOAD dtypes.f32 [1332]
1334 Ops.INDEX dtypes.f32 [1333, 26]
1335 Ops.INDEX dtypes.f32 [1333, 65]
1336 Ops.INDEX dtypes.f32 [1333, 12]
1337 Ops.INDEX dtypes.f32 [1333, 69]
1338 Ops.STACK dtypes.f32 [1316, 1317, 1318, 1319, 1322, 1323, 1324, 1325, 1328, 1329, 1330, 1331, 1334, 1335, 1336, 1337]
1339 Ops.ADD dtypes.i32 [1067, 497]
1340 Ops.INDEX dtypes.bf16 [1065, 1339]
1341 Ops.LOAD dtypes.bf16 [1340]
1342 Ops.ADD dtypes.i32 [1067, 502]
1343 Ops.INDEX dtypes.bf16 [1065, 1342]
1344 Ops.LOAD dtypes.bf16 [1343]
1345 Ops.ADD dtypes.i32 [1067, 507]
1346 Ops.INDEX dtypes.bf16 [1065, 1345]
1347 Ops.LOAD dtypes.bf16 [1346]
1348 Ops.ADD dtypes.i32 [1067, 512]
1349 Ops.INDEX dtypes.bf16 [1065, 1348]
1350 Ops.LOAD dtypes.bf16 [1349]
1351 Ops.ADD dtypes.i32 [1067, 517]
1352 Ops.INDEX dtypes.bf16 [1065, 1351]
1353 Ops.LOAD dtypes.bf16 [1352]
1354 Ops.ADD dtypes.i32 [1067, 522]
1355 Ops.INDEX dtypes.bf16 [1065, 1354]
1356 Ops.LOAD dtypes.bf16 [1355]
1357 Ops.ADD dtypes.i32 [1067, 527]
1358 Ops.INDEX dtypes.bf16 [1065, 1357]
1359 Ops.LOAD dtypes.bf16 [1358]
1360 Ops.ADD dtypes.i32 [1067, 532]
1361 Ops.INDEX dtypes.bf16 [1065, 1360]
1362 Ops.LOAD dtypes.bf16 [1361]
1363 Ops.ADD dtypes.i32 [1067, 537]
1364 Ops.INDEX dtypes.bf16 [1065, 1363]
1365 Ops.LOAD dtypes.bf16 [1364]
1366 Ops.ADD dtypes.i32 [1067, 542]
1367 Ops.INDEX dtypes.bf16 [1065, 1366]
1368 Ops.LOAD dtypes.bf16 [1367]
1369 Ops.ADD dtypes.i32 [1067, 547]
1370 Ops.INDEX dtypes.bf16 [1065, 1369]
1371 Ops.LOAD dtypes.bf16 [1370]
1372 Ops.ADD dtypes.i32 [1067, 552]
1373 Ops.INDEX dtypes.bf16 [1065, 1372]
1374 Ops.LOAD dtypes.bf16 [1373]
1375 Ops.ADD dtypes.i32 [1067, 557]
1376 Ops.INDEX dtypes.bf16 [1065, 1375]
1377 Ops.LOAD dtypes.bf16 [1376]
1378 Ops.ADD dtypes.i32 [1067, 562]
1379 Ops.INDEX dtypes.bf16 [1065, 1378]
1380 Ops.LOAD dtypes.bf16 [1379]
1381 Ops.ADD dtypes.i32 [1067, 567]
1382 Ops.INDEX dtypes.bf16 [1065, 1381]
1383 Ops.LOAD dtypes.bf16 [1382]
1384 Ops.ADD dtypes.i32 [1067, 572]
1385 Ops.INDEX dtypes.bf16 [1065, 1384]
1386 Ops.LOAD dtypes.bf16 [1385]
1387 Ops.STACK dtypes.bf16 [1341, 1344, 1347, 1350, 1353, 1356, 1359, 1362, 1365, 1368, 1371, 1374, 1377, 1380, 1383, 1386]
1388 Ops.BITCAST dtypes.u16 [1387] dtypes.u16
1389 Ops.CAST dtypes.u32 [1388] dtypes.u32
1390 Ops.SHL dtypes.u32 [1389, 107]
1391 Ops.BITCAST dtypes.f32 [1390] dtypes.f32
1392 Ops.ADD dtypes.i32 [1067, 582]
1393 Ops.INDEX dtypes.bf16 [1065, 1392]
1394 Ops.LOAD dtypes.bf16 [1393]
1395 Ops.ADD dtypes.i32 [1067, 587]
1396 Ops.INDEX dtypes.bf16 [1065, 1395]
1397 Ops.LOAD dtypes.bf16 [1396]
1398 Ops.ADD dtypes.i32 [1067, 592]
1399 Ops.INDEX dtypes.bf16 [1065, 1398]
1400 Ops.LOAD dtypes.bf16 [1399]
1401 Ops.ADD dtypes.i32 [1067, 597]
1402 Ops.INDEX dtypes.bf16 [1065, 1401]
1403 Ops.LOAD dtypes.bf16 [1402]
1404 Ops.ADD dtypes.i32 [1067, 602]
1405 Ops.INDEX dtypes.bf16 [1065, 1404]
1406 Ops.LOAD dtypes.bf16 [1405]
1407 Ops.ADD dtypes.i32 [1067, 607]
1408 Ops.INDEX dtypes.bf16 [1065, 1407]
1409 Ops.LOAD dtypes.bf16 [1408]
1410 Ops.ADD dtypes.i32 [1067, 612]
1411 Ops.INDEX dtypes.bf16 [1065, 1410]
1412 Ops.LOAD dtypes.bf16 [1411]
1413 Ops.ADD dtypes.i32 [1067, 617]
1414 Ops.INDEX dtypes.bf16 [1065, 1413]
1415 Ops.LOAD dtypes.bf16 [1414]
1416 Ops.ADD dtypes.i32 [1067, 622]
1417 Ops.INDEX dtypes.bf16 [1065, 1416]
1418 Ops.LOAD dtypes.bf16 [1417]
1419 Ops.ADD dtypes.i32 [1067, 627]
1420 Ops.INDEX dtypes.bf16 [1065, 1419]
1421 Ops.LOAD dtypes.bf16 [1420]
1422 Ops.ADD dtypes.i32 [1067, 632]
1423 Ops.INDEX dtypes.bf16 [1065, 1422]
1424 Ops.LOAD dtypes.bf16 [1423]
1425 Ops.ADD dtypes.i32 [1067, 637]
1426 Ops.INDEX dtypes.bf16 [1065, 1425]
1427 Ops.LOAD dtypes.bf16 [1426]
1428 Ops.ADD dtypes.i32 [1067, 642]
1429 Ops.INDEX dtypes.bf16 [1065, 1428]
1430 Ops.LOAD dtypes.bf16 [1429]
1431 Ops.ADD dtypes.i32 [1067, 647]
1432 Ops.INDEX dtypes.bf16 [1065, 1431]
1433 Ops.LOAD dtypes.bf16 [1432]
1434 Ops.ADD dtypes.i32 [1067, 652]
1435 Ops.INDEX dtypes.bf16 [1065, 1434]
1436 Ops.LOAD dtypes.bf16 [1435]
1437 Ops.ADD dtypes.i32 [1067, 657]
1438 Ops.INDEX dtypes.bf16 [1065, 1437]
1439 Ops.LOAD dtypes.bf16 [1438]
1440 Ops.STACK dtypes.bf16 [1394, 1397, 1400, 1403, 1406, 1409, 1412, 1415, 1418, 1421, 1424, 1427, 1430, 1433, 1436, 1439]
1441 Ops.BITCAST dtypes.u16 [1440] dtypes.u16
1442 Ops.CAST dtypes.u32 [1441] dtypes.u32
1443 Ops.SHL dtypes.u32 [1442, 107]
1444 Ops.BITCAST dtypes.f32 [1443] dtypes.f32
1445 Ops.ADD dtypes.i32 [1067, 667]
1446 Ops.INDEX dtypes.bf16 [1065, 1445]
1447 Ops.LOAD dtypes.bf16 [1446]
1448 Ops.ADD dtypes.i32 [1067, 672]
1449 Ops.INDEX dtypes.bf16 [1065, 1448]
1450 Ops.LOAD dtypes.bf16 [1449]
1451 Ops.ADD dtypes.i32 [1067, 677]
1452 Ops.INDEX dtypes.bf16 [1065, 1451]
1453 Ops.LOAD dtypes.bf16 [1452]
1454 Ops.ADD dtypes.i32 [1067, 682]
1455 Ops.INDEX dtypes.bf16 [1065, 1454]
1456 Ops.LOAD dtypes.bf16 [1455]
1457 Ops.ADD dtypes.i32 [1067, 687]
1458 Ops.INDEX dtypes.bf16 [1065, 1457]
1459 Ops.LOAD dtypes.bf16 [1458]
1460 Ops.ADD dtypes.i32 [1067, 692]
1461 Ops.INDEX dtypes.bf16 [1065, 1460]
1462 Ops.LOAD dtypes.bf16 [1461]
1463 Ops.ADD dtypes.i32 [1067, 697]
1464 Ops.INDEX dtypes.bf16 [1065, 1463]
1465 Ops.LOAD dtypes.bf16 [1464]
1466 Ops.ADD dtypes.i32 [1067, 702]
1467 Ops.INDEX dtypes.bf16 [1065, 1466]
1468 Ops.LOAD dtypes.bf16 [1467]
1469 Ops.ADD dtypes.i32 [1067, 707]
1470 Ops.INDEX dtypes.bf16 [1065, 1469]
1471 Ops.LOAD dtypes.bf16 [1470]
1472 Ops.ADD dtypes.i32 [1067, 712]
1473 Ops.INDEX dtypes.bf16 [1065, 1472]
1474 Ops.LOAD dtypes.bf16 [1473]
1475 Ops.ADD dtypes.i32 [1067, 717]
1476 Ops.INDEX dtypes.bf16 [1065, 1475]
1477 Ops.LOAD dtypes.bf16 [1476]
1478 Ops.ADD dtypes.i32 [1067, 722]
1479 Ops.INDEX dtypes.bf16 [1065, 1478]
1480 Ops.LOAD dtypes.bf16 [1479]
1481 Ops.ADD dtypes.i32 [1067, 727]
1482 Ops.INDEX dtypes.bf16 [1065, 1481]
1483 Ops.LOAD dtypes.bf16 [1482]
1484 Ops.ADD dtypes.i32 [1067, 732]
1485 Ops.INDEX dtypes.bf16 [1065, 1484]
1486 Ops.LOAD dtypes.bf16 [1485]
1487 Ops.ADD dtypes.i32 [1067, 737]
1488 Ops.INDEX dtypes.bf16 [1065, 1487]
1489 Ops.LOAD dtypes.bf16 [1488]
1490 Ops.ADD dtypes.i32 [1067, 742]
1491 Ops.INDEX dtypes.bf16 [1065, 1490]
1492 Ops.LOAD dtypes.bf16 [1491]
1493 Ops.STACK dtypes.bf16 [1447, 1450, 1453, 1456, 1459, 1462, 1465, 1468, 1471, 1474, 1477, 1480, 1483, 1486, 1489, 1492]
1494 Ops.BITCAST dtypes.u16 [1493] dtypes.u16
1495 Ops.CAST dtypes.u32 [1494] dtypes.u32
1496 Ops.SHL dtypes.u32 [1495, 107]
1497 Ops.BITCAST dtypes.f32 [1496] dtypes.f32
1498 Ops.ADD dtypes.i32 [1067, 43]
1499 Ops.INDEX dtypes.bf16 [1065, 1498]
1500 Ops.LOAD dtypes.bf16 [1499]
1501 Ops.ADD dtypes.i32 [1067, 755]
1502 Ops.INDEX dtypes.bf16 [1065, 1501]
1503 Ops.LOAD dtypes.bf16 [1502]
1504 Ops.ADD dtypes.i32 [1067, 760]
1505 Ops.INDEX dtypes.bf16 [1065, 1504]
1506 Ops.LOAD dtypes.bf16 [1505]
1507 Ops.ADD dtypes.i32 [1067, 765]
1508 Ops.INDEX dtypes.bf16 [1065, 1507]
1509 Ops.LOAD dtypes.bf16 [1508]
1510 Ops.ADD dtypes.i32 [1067, 47]
1511 Ops.INDEX dtypes.bf16 [1065, 1510]
1512 Ops.LOAD dtypes.bf16 [1511]
1513 Ops.ADD dtypes.i32 [1067, 773]
1514 Ops.INDEX dtypes.bf16 [1065, 1513]
1515 Ops.LOAD dtypes.bf16 [1514]
1516 Ops.ADD dtypes.i32 [1067, 778]
1517 Ops.INDEX dtypes.bf16 [1065, 1516]
1518 Ops.LOAD dtypes.bf16 [1517]
1519 Ops.ADD dtypes.i32 [1067, 783]
1520 Ops.INDEX dtypes.bf16 [1065, 1519]
1521 Ops.LOAD dtypes.bf16 [1520]
1522 Ops.ADD dtypes.i32 [1067, 51]
1523 Ops.INDEX dtypes.bf16 [1065, 1522]
1524 Ops.LOAD dtypes.bf16 [1523]
1525 Ops.ADD dtypes.i32 [1067, 791]
1526 Ops.INDEX dtypes.bf16 [1065, 1525]
1527 Ops.LOAD dtypes.bf16 [1526]
1528 Ops.ADD dtypes.i32 [1067, 796]
1529 Ops.INDEX dtypes.bf16 [1065, 1528]
1530 Ops.LOAD dtypes.bf16 [1529]
1531 Ops.ADD dtypes.i32 [1067, 801]
1532 Ops.INDEX dtypes.bf16 [1065, 1531]
1533 Ops.LOAD dtypes.bf16 [1532]
1534 Ops.ADD dtypes.i32 [1067, 55]
1535 Ops.INDEX dtypes.bf16 [1065, 1534]
1536 Ops.LOAD dtypes.bf16 [1535]
1537 Ops.ADD dtypes.i32 [1067, 809]
1538 Ops.INDEX dtypes.bf16 [1065, 1537]
1539 Ops.LOAD dtypes.bf16 [1538]
1540 Ops.ADD dtypes.i32 [1067, 814]
1541 Ops.INDEX dtypes.bf16 [1065, 1540]
1542 Ops.LOAD dtypes.bf16 [1541]
1543 Ops.ADD dtypes.i32 [1067, 819]
1544 Ops.INDEX dtypes.bf16 [1065, 1543]
1545 Ops.LOAD dtypes.bf16 [1544]
1546 Ops.STACK dtypes.bf16 [1500, 1503, 1506, 1509, 1512, 1515, 1518, 1521, 1524, 1527, 1530, 1533, 1536, 1539, 1542, 1545]
1547 Ops.BITCAST dtypes.u16 [1546] dtypes.u16
1548 Ops.CAST dtypes.u32 [1547] dtypes.u32
1549 Ops.SHL dtypes.u32 [1548, 107]
1550 Ops.BITCAST dtypes.f32 [1549] dtypes.f32
1551 Ops.MUL dtypes.f32 [1232, 1550]
1552 Ops.MULACC dtypes.f32 [1177, 1497, 1551]
1553 Ops.MULACC dtypes.f32 [1122, 1444, 1552]
1554 Ops.MULACC dtypes.f32 [1062, 1391, 1553]
1555 Ops.ADD dtypes.f32 [1338, 1554]
1556 Ops.INDEX dtypes.f32 [1555, 26]
1557 Ops.INDEX dtypes.f32 [1555, 65]
1558 Ops.INDEX dtypes.f32 [1555, 12]
1559 Ops.INDEX dtypes.f32 [1555, 69]
1560 Ops.STACK dtypes.f32 [1556, 1557, 1558, 1559]
1561 Ops.STORE dtypes.void [1314, 1560]
1562 Ops.INDEX dtypes.f32 [1555, 28]
1563 Ops.INDEX dtypes.f32 [1555, 16]
1564 Ops.INDEX dtypes.f32 [1555, 9]
1565 Ops.INDEX dtypes.f32 [1555, 397]
1566 Ops.STACK dtypes.f32 [1562, 1563, 1564, 1565]
1567 Ops.STORE dtypes.void [1320, 1566]
1568 Ops.INDEX dtypes.f32 [1555, 20]
1569 Ops.INDEX dtypes.f32 [1555, 405]
1570 Ops.INDEX dtypes.f32 [1555, 410]
1571 Ops.INDEX dtypes.f32 [1555, 415]
1572 Ops.STACK dtypes.f32 [1568, 1569, 1570, 1571]
1573 Ops.STORE dtypes.void [1326, 1572]
1574 Ops.INDEX dtypes.f32 [1555, 39]
1575 Ops.INDEX dtypes.f32 [1555, 423]
1576 Ops.INDEX dtypes.f32 [1555, 428]
1577 Ops.INDEX dtypes.f32 [1555, 433]
1578 Ops.STACK dtypes.f32 [1574, 1575, 1576, 1577]
1579 Ops.STORE dtypes.void [1332, 1578]
1580 Ops.AFTER dtypes.void [0, 1295, 1301, 1307, 1313, 1561, 1567, 1573, 1579]
1581 Ops.END dtypes.void [1580, 1013]
1582 Ops.AFTER dtypes.f32 [23, 1581]
1583 Ops.SHRINK dtypes.f32 [1582, 26, 28]
1584 Ops.LOAD dtypes.f32 [1583]
1585 Ops.INDEX dtypes.f32 [1584, 26]
1586 Ops.INDEX dtypes.f32 [1584, 65]
1587 Ops.INDEX dtypes.f32 [1584, 12]
1588 Ops.INDEX dtypes.f32 [1584, 69]
1589 Ops.SHRINK dtypes.f32 [1582, 28, 28]
1590 Ops.LOAD dtypes.f32 [1589]
1591 Ops.INDEX dtypes.f32 [1590, 26]
1592 Ops.INDEX dtypes.f32 [1590, 65]
1593 Ops.INDEX dtypes.f32 [1590, 12]
1594 Ops.INDEX dtypes.f32 [1590, 69]
1595 Ops.SHRINK dtypes.f32 [1582, 20, 28]
1596 Ops.LOAD dtypes.f32 [1595]
1597 Ops.INDEX dtypes.f32 [1596, 26]
1598 Ops.INDEX dtypes.f32 [1596, 65]
1599 Ops.INDEX dtypes.f32 [1596, 12]
1600 Ops.INDEX dtypes.f32 [1596, 69]
1601 Ops.SHRINK dtypes.f32 [1582, 39, 28]
1602 Ops.LOAD dtypes.f32 [1601]
1603 Ops.INDEX dtypes.f32 [1602, 26]
1604 Ops.INDEX dtypes.f32 [1602, 65]
1605 Ops.INDEX dtypes.f32 [1602, 12]
1606 Ops.INDEX dtypes.f32 [1602, 69]
1607 Ops.SHRINK dtypes.f32 [1582, 43, 28]
1608 Ops.LOAD dtypes.f32 [1607]
1609 Ops.INDEX dtypes.f32 [1608, 26]
1610 Ops.INDEX dtypes.f32 [1608, 65]
1611 Ops.INDEX dtypes.f32 [1608, 12]
1612 Ops.INDEX dtypes.f32 [1608, 69]
1613 Ops.SHRINK dtypes.f32 [1582, 47, 28]
1614 Ops.LOAD dtypes.f32 [1613]
1615 Ops.INDEX dtypes.f32 [1614, 26]
1616 Ops.INDEX dtypes.f32 [1614, 65]
1617 Ops.INDEX dtypes.f32 [1614, 12]
1618 Ops.INDEX dtypes.f32 [1614, 69]
1619 Ops.SHRINK dtypes.f32 [1582, 51, 28]
1620 Ops.LOAD dtypes.f32 [1619]
1621 Ops.INDEX dtypes.f32 [1620, 26]
1622 Ops.INDEX dtypes.f32 [1620, 65]
1623 Ops.INDEX dtypes.f32 [1620, 12]
1624 Ops.INDEX dtypes.f32 [1620, 69]
1625 Ops.SHRINK dtypes.f32 [1582, 55, 28]
1626 Ops.LOAD dtypes.f32 [1625]
1627 Ops.INDEX dtypes.f32 [1626, 26]
1628 Ops.INDEX dtypes.f32 [1626, 65]
1629 Ops.INDEX dtypes.f32 [1626, 12]
1630 Ops.INDEX dtypes.f32 [1626, 69]
1631 Ops.STACK dtypes.f32 [1585, 1586, 1587, 1588, 1591, 1592, 1593, 1594, 1597, 1598, 1599, 1600, 1603, 1604, 1605, 1606, 1609, 1610, 1611, 1612, 1615, 1616, 1617, 1618, 1621, 1622, 1623, 1624, 1627, 1628, 1629, 1630]
1632 Ops.CMPNE dtypes.bool [1631, 1631]
1633 Ops.BITCAST dtypes.u32 [1631] dtypes.u32
1634 Ops.OR dtypes.u32 [1633, 912]
1635 Ops.SHR dtypes.u32 [1633, 107]
1636 Ops.AND dtypes.u32 [1635, 915]
1637 Ops.ADD dtypes.u32 [1633, 1636]
1638 Ops.ADD dtypes.u32 [1637, 919]
1639 Ops.WHERE dtypes.u32 [1632, 1634, 1638]
1640 Ops.SHR dtypes.u32 [1639, 107]
1641 Ops.CAST dtypes.u16 [1640] dtypes.u16
1642 Ops.BITCAST dtypes.bf16 [1641] dtypes.bf16
1643 Ops.INDEX dtypes.bf16 [1642, 26]
1644 Ops.INDEX dtypes.bf16 [1642, 65]
1645 Ops.INDEX dtypes.bf16 [1642, 12]
1646 Ops.INDEX dtypes.bf16 [1642, 69]
1647 Ops.INDEX dtypes.bf16 [1642, 28]
1648 Ops.INDEX dtypes.bf16 [1642, 16]
1649 Ops.INDEX dtypes.bf16 [1642, 9]
1650 Ops.INDEX dtypes.bf16 [1642, 397]
1651 Ops.STACK dtypes.bf16 [1643, 1644, 1645, 1646, 1647, 1648, 1649, 1650]
1652 Ops.STORE dtypes.void [994, 1651]
1653 Ops.ADD dtypes.i32 [993, 20]
1654 Ops.SHRINK dtypes.bf16 [980, 1653, 20]
1655 Ops.INDEX dtypes.bf16 [1642, 20]
1656 Ops.INDEX dtypes.bf16 [1642, 405]
1657 Ops.INDEX dtypes.bf16 [1642, 410]
1658 Ops.INDEX dtypes.bf16 [1642, 415]
1659 Ops.INDEX dtypes.bf16 [1642, 39]
1660 Ops.INDEX dtypes.bf16 [1642, 423]
1661 Ops.INDEX dtypes.bf16 [1642, 428]
1662 Ops.INDEX dtypes.bf16 [1642, 433]
1663 Ops.STACK dtypes.bf16 [1655, 1656, 1657, 1658, 1659, 1660, 1661, 1662]
1664 Ops.STORE dtypes.void [1654, 1663]
1665 Ops.ADD dtypes.i32 [993, 43]
1666 Ops.SHRINK dtypes.bf16 [980, 1665, 20]
1667 Ops.INDEX dtypes.bf16 [1642, 43]
1668 Ops.INDEX dtypes.bf16 [1642, 755]
1669 Ops.INDEX dtypes.bf16 [1642, 760]
1670 Ops.INDEX dtypes.bf16 [1642, 765]
1671 Ops.INDEX dtypes.bf16 [1642, 47]
1672 Ops.INDEX dtypes.bf16 [1642, 773]
1673 Ops.INDEX dtypes.bf16 [1642, 778]
1674 Ops.INDEX dtypes.bf16 [1642, 783]
1675 Ops.STACK dtypes.bf16 [1667, 1668, 1669, 1670, 1671, 1672, 1673, 1674]
1676 Ops.STORE dtypes.void [1666, 1675]
1677 Ops.ADD dtypes.i32 [993, 51]
1678 Ops.SHRINK dtypes.bf16 [980, 1677, 20]
1679 Ops.INDEX dtypes.bf16 [1642, 51]
1680 Ops.INDEX dtypes.bf16 [1642, 791]
1681 Ops.INDEX dtypes.bf16 [1642, 796]
1682 Ops.INDEX dtypes.bf16 [1642, 801]
1683 Ops.INDEX dtypes.bf16 [1642, 55]
1684 Ops.INDEX dtypes.bf16 [1642, 809]
1685 Ops.INDEX dtypes.bf16 [1642, 814]
1686 Ops.INDEX dtypes.bf16 [1642, 819]
1687 Ops.STACK dtypes.bf16 [1679, 1680, 1681, 1682, 1683, 1684, 1685, 1686]
1688 Ops.STORE dtypes.void [1678, 1687]
1689 Ops.AFTER dtypes.void [0, 1652, 1664, 1676, 1688]
1690 Ops.END dtypes.void [1689, 991]
1691 Ops.END dtypes.void [1690, 987]
1692 Ops.SINK dtypes.void [1691] KernelInfo(name="r_64_2_16_2_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=4, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=827392, lds=548864, mem=24576), optimized=True, split=(64, 3, 4))
1693 Ops.LINEAR dtypes.void [975, 976, 22, 23, 977, 25, 26, 978, 979, 981, 8, 9, 982, 983, 396, 397, 984, 985, 64, 65, 1040, 1041, 11, 12, 1063, 1064, 0, 1, 980, 986, 15, 16, 19, 20, 27, 28, 30, 31, 32, 38, 39, 42, 43, 46, 47, 50, 51, 54, 55, 68, 69, 1042, 107, 1065, 115, 116, 120, 121, 125, 126, 130, 131, 135, 136, 140, 141, 145, 146, 150, 151, 155, 156, 160, 161, 165, 166, 170, 171, 175, 176, 180, 181, 185, 186, 190, 191, 202, 203, 207, 208, 212, 213, 217, 218, 222, 223, 227, 228, 232, 233, 237, 238, 242, 243, 247, 248, 252, 253, 257, 258, 262, 263, 267, 268, 272, 273, 277, 278, 289, 290, 294, 295, 299, 300, 304, 305, 309, 310, 314, 315, 319, 320, 324, 325, 329, 330, 334, 335, 339, 340, 344, 345, 349, 350, 354, 355, 359, 360, 364, 365, 404, 405, 409, 410, 414, 415, 422, 423, 427, 428, 432, 433, 496, 497, 501, 502, 506, 507, 511, 512, 516, 517, 521, 522, 526, 527, 531, 532, 536, 537, 541, 542, 546, 547, 551, 552, 556, 557, 561, 562, 566, 567, 571, 572, 581, 582, 586, 587, 591, 592, 596, 597, 601, 602, 606, 607, 611, 612, 616, 617, 621, 622, 626, 627, 631, 632, 636, 637, 641, 642, 646, 647, 651, 652, 656, 657, 666, 667, 671, 672, 676, 677, 681, 682, 686, 687, 691, 692, 696, 697, 701, 702, 706, 707, 711, 712, 716, 717, 721, 722, 726, 727, 731, 732, 736, 737, 741, 742, 754, 755, 759, 760, 764, 765, 772, 773, 777, 778, 782, 783, 790, 791, 795, 796, 800, 801, 808, 809, 813, 814, 818, 819, 911, 912, 915, 918, 919, 987, 988, 989, 990, 991, 992, 995, 996, 998, 1000, 1002, 1004, 1006, 1008, 1010, 1012, 997, 999, 1001, 1003, 1005, 1007, 1009, 1011, 1013, 1014, 1015, 1016, 1021, 1022, 1027, 1028, 1033, 1034, 1043, 1044, 1045, 1046, 1047, 1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1066, 1067, 1068, 1069, 1070, 1071, 1072, 1073, 1074, 1075, 1076, 1077, 1078, 1079, 1080, 1081, 1082, 1083, 1084, 1085, 1086, 1087, 1088, 1089, 1090, 1091, 1092, 1093, 1094, 1095, 1096, 1097, 1098, 1099, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112, 1113, 1114, 1115, 1123, 1124, 1125, 1126, 1127, 1128, 1129, 1130, 1131, 1132, 1133, 1134, 1135, 1136, 1137, 1138, 1139, 1140, 1141, 1142, 1143, 1144, 1145, 1146, 1147, 1148, 1149, 1150, 1151, 1152, 1153, 1154, 1155, 1156, 1157, 1158, 1159, 1160, 1161, 1162, 1163, 1164, 1165, 1166, 1167, 1168, 1169, 1170, 1178, 1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186, 1187, 1188, 1189, 1190, 1191, 1192, 1193, 1194, 1195, 1196, 1197, 1198, 1199, 1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211, 1212, 1213, 1214, 1215, 1216, 1217, 1218, 1219, 1220, 1221, 1222, 1223, 1224, 1225, 1233, 1234, 1235, 1236, 1237, 1238, 1239, 1240, 1241, 1242, 1243, 1244, 1245, 1246, 1247, 1248, 1249, 1250, 1251, 1252, 1253, 1254, 1255, 1256, 1257, 1258, 1259, 1260, 1261, 1262, 1263, 1264, 1265, 1266, 1267, 1268, 1269, 1270, 1271, 1272, 1273, 1274, 1275, 1276, 1277, 1278, 1279, 1314, 1315, 1320, 1321, 1326, 1327, 1332, 1333, 1339, 1340, 1341, 1342, 1343, 1344, 1345, 1346, 1347, 1348, 1349, 1350, 1351, 1352, 1353, 1354, 1355, 1356, 1357, 1358, 1359, 1360, 1361, 1362, 1363, 1364, 1365, 1366, 1367, 1368, 1369, 1370, 1371, 1372, 1373, 1374, 1375, 1376, 1377, 1378, 1379, 1380, 1381, 1382, 1383, 1384, 1385, 1386, 1392, 1393, 1394, 1395, 1396, 1397, 1398, 1399, 1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415, 1416, 1417, 1418, 1419, 1420, 1421, 1422, 1423, 1424, 1425, 1426, 1427, 1428, 1429, 1430, 1431, 1432, 1433, 1434, 1435, 1436, 1437, 1438, 1439, 1445, 1446, 1447, 1448, 1449, 1450, 1451, 1452, 1453, 1454, 1455, 1456, 1457, 1458, 1459, 1460, 1461, 1462, 1463, 1464, 1465, 1466, 1467, 1468, 1469, 1470, 1471, 1472, 1473, 1474, 1475, 1476, 1477, 1478, 1479, 1480, 1481, 1482, 1483, 1484, 1485, 1486, 1487, 1488, 1489, 1490, 1491, 1492, 1498, 1499, 1500, 1501, 1502, 1503, 1504, 1505, 1506, 1507, 1508, 1509, 1510, 1511, 1512, 1513, 1514, 1515, 1516, 1517, 1518, 1519, 1520, 1521, 1522, 1523, 1524, 1525, 1526, 1527, 1528, 1529, 1530, 1531, 1532, 1533, 1534, 1535, 1536, 1537, 1538, 1539, 1540, 1541, 1542, 1543, 1544, 1545, 1017, 1018, 1019, 1020, 1023, 1024, 1025, 1026, 1029, 1030, 1031, 1032, 1035, 1036, 1037, 1038, 1039, 1056, 1057, 1058, 1059, 1060, 1061, 1062, 1116, 1117, 1118, 1119, 1120, 1121, 1122, 1171, 1172, 1173, 1174, 1175, 1176, 1177, 1226, 1227, 1228, 1229, 1230, 1231, 1232, 1280, 1281, 1282, 1283, 1284, 1285, 1286, 1287, 1288, 1289, 1290, 1291, 1292, 1293, 1294, 1296, 1297, 1298, 1299, 1300, 1302, 1303, 1304, 1305, 1306, 1308, 1309, 1310, 1311, 1312, 1316, 1317, 1318, 1319, 1322, 1323, 1324, 1325, 1328, 1329, 1330, 1331, 1334, 1335, 1336, 1337, 1338, 1387, 1388, 1389, 1390, 1391, 1440, 1441, 1442, 1443, 1444, 1493, 1494, 1495, 1496, 1497, 1546, 1547, 1548, 1549, 1550, 1551, 1552, 1553, 1554, 1555, 1556, 1557, 1558, 1559, 1560, 1562, 1563, 1564, 1565, 1566, 1568, 1569, 1570, 1571, 1572, 1574, 1575, 1576, 1577, 1578, 1295, 1301, 1307, 1313, 1561, 1567, 1573, 1579, 1580, 1581, 1582, 1583, 1584, 1589, 1590, 1595, 1596, 1601, 1602, 1607, 1608, 1613, 1614, 1619, 1620, 1625, 1626, 993, 994, 1585, 1586, 1587, 1588, 1591, 1592, 1593, 1594, 1597, 1598, 1599, 1600, 1603, 1604, 1605, 1606, 1609, 1610, 1611, 1612, 1615, 1616, 1617, 1618, 1621, 1622, 1623, 1624, 1627, 1628, 1629, 1630, 1631, 1632, 1633, 1634, 1635, 1636, 1637, 1638, 1639, 1640, 1641, 1642, 1643, 1644, 1645, 1646, 1647, 1648, 1649, 1650, 1651, 1653, 1654, 1655, 1656, 1657, 1658, 1659, 1660, 1661, 1662, 1663, 1665, 1666, 1667, 1668, 1669, 1670, 1671, 1672, 1673, 1674, 1675, 1677, 1678, 1679, 1680, 1681, 1682, 1683, 1684, 1685, 1686, 1687, 1652, 1664, 1676, 1688, 1689, 1690, 1691, 1692]
1694 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned short unsigned_short4 __attribute__((aligned(2),ext_vector_type(4)));\ntypedef unsigned short unsigned_short4 __attribute__((aligned(2),ext_vector_type(4)));\ntypedef unsigned int unsigned_int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef unsigned short unsigned_short16 __attribute__((aligned(2),ext_vector_type(16)));\ntypedef unsigned short unsigned_short16 __attribute__((aligned(2),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef float float32 __attribute__((aligned(4),ext_vector_type(32)));\ntypedef int int32 __attribute__((aligned(4),ext_vector_type(32)));\ntypedef unsigned int unsigned_int32 __attribute__((aligned(4),ext_vector_type(32)));\ntypedef unsigned short unsigned_short32 __attribute__((aligned(2),ext_vector_type(32)));\ntypedef unsigned short unsigned_short32 __attribute__((aligned(2),ext_vector_type(32)));\ntypedef unsigned short unsigned_short8 __attribute__((aligned(2),ext_vector_type(8)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }\n#endif\n__attribute__((min_vector_width(512))) void r_64_2_16_2_16_4(unsigned char* restrict args_40) {\n  float buf0[32];\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  float4 cast0 = (float4){0.0f,0.0f,0.0f,0.0f};\n  for (int Lidx1 = 0; Lidx1 < (val2-val1); Lidx1++) {\n    int alu0 = (val1+Lidx1);\n    int alu1 = (alu0<<6);\n    for (int Lidx2 = 0; Lidx2 < 2; Lidx2++) {\n      int alu2 = (Lidx2<<5);\n      *((float4*)((buf0+0))) = cast0;\n      *((float4*)((buf0+4))) = cast0;\n      *((float4*)((buf0+8))) = cast0;\n      *((float4*)((buf0+12))) = cast0;\n      *((float4*)((buf0+16))) = cast0;\n      *((float4*)((buf0+20))) = cast0;\n      *((float4*)((buf0+24))) = cast0;\n      *((float4*)((buf0+28))) = cast0;\n      for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n        float4 val5 = (*((float4*)((buf0+0))));\n        float4 val6 = (*((float4*)((buf0+4))));\n        float4 val7 = (*((float4*)((buf0+8))));\n        float4 val8 = (*((float4*)((buf0+12))));\n        int alu11 = ((Lidx0<<2)+alu1);\n        unsigned short val9 = (*(((unsigned short*)(val3))+alu11));\n        unsigned short val10 = (*(((unsigned short*)(val3))+(alu11+1)));\n        unsigned short val11 = (*(((unsigned short*)(val3))+(alu11+2)));\n        unsigned short val12 = (*(((unsigned short*)(val3))+(alu11+3)));\n        int alu12 = ((Lidx0<<8)+alu2);\n        unsigned short val13 = (*(((unsigned short*)(val4))+(alu12+192)));\n        unsigned short val14 = (*(((unsigned short*)(val4))+(alu12+193)));\n        unsigned short val15 = (*(((unsigned short*)(val4))+(alu12+194)));\n        unsigned short val16 = (*(((unsigned short*)(val4))+(alu12+195)));\n        unsigned short val17 = (*(((unsigned short*)(val4))+(alu12+196)));\n        unsigned short val18 = (*(((unsigned short*)(val4))+(alu12+197)));\n        unsigned short val19 = (*(((unsigned short*)(val4))+(alu12+198)));\n        unsigned short val20 = (*(((unsigned short*)(val4))+(alu12+199)));\n        unsigned short val21 = (*(((unsigned short*)(val4))+(alu12+200)));\n        unsigned short val22 = (*(((unsigned short*)(val4))+(alu12+201)));\n        unsigned short val23 = (*(((unsigned short*)(val4))+(alu12+202)));\n        unsigned short val24 = (*(((unsigned short*)(val4))+(alu12+203)));\n        unsigned short val25 = (*(((unsigned short*)(val4))+(alu12+204)));\n        unsigned short val26 = (*(((unsigned short*)(val4))+(alu12+205)));\n        unsigned short val27 = (*(((unsigned short*)(val4))+(alu12+206)));\n        unsigned short val28 = (*(((unsigned short*)(val4))+(alu12+207)));\n        unsigned short val29 = (*(((unsigned short*)(val4))+(alu12+128)));\n        unsigned short val30 = (*(((unsigned short*)(val4))+(alu12+129)));\n        unsigned short val31 = (*(((unsigned short*)(val4))+(alu12+130)));\n        unsigned short val32 = (*(((unsigned short*)(val4))+(alu12+131)));\n        unsigned short val33 = (*(((unsigned short*)(val4))+(alu12+132)));\n        unsigned short val34 = (*(((unsigned short*)(val4))+(alu12+133)));\n        unsigned short val35 = (*(((unsigned short*)(val4))+(alu12+134)));\n        unsigned short val36 = (*(((unsigned short*)(val4))+(alu12+135)));\n        unsigned short val37 = (*(((unsigned short*)(val4))+(alu12+136)));\n        unsigned short val38 = (*(((unsigned short*)(val4))+(alu12+137)));\n        unsigned short val39 = (*(((unsigned short*)(val4))+(alu12+138)));\n        unsigned short val40 = (*(((unsigned short*)(val4))+(alu12+139)));\n        unsigned short val41 = (*(((unsigned short*)(val4))+(alu12+140)));\n        unsigned short val42 = (*(((unsigned short*)(val4))+(alu12+141)));\n        unsigned short val43 = (*(((unsigned short*)(val4))+(alu12+142)));\n        unsigned short val44 = (*(((unsigned short*)(val4))+(alu12+143)));\n        unsigned short val45 = (*(((unsigned short*)(val4))+(alu12+64)));\n        unsigned short val46 = (*(((unsigned short*)(val4))+(alu12+65)));\n        unsigned short val47 = (*(((unsigned short*)(val4))+(alu12+66)));\n        unsigned short val48 = (*(((unsigned short*)(val4))+(alu12+67)));\n        unsigned short val49 = (*(((unsigned short*)(val4))+(alu12+68)));\n        unsigned short val50 = (*(((unsigned short*)(val4))+(alu12+69)));\n        unsigned short val51 = (*(((unsigned short*)(val4))+(alu12+70)));\n        unsigned short val52 = (*(((unsigned short*)(val4))+(alu12+71)));\n        unsigned short val53 = (*(((unsigned short*)(val4))+(alu12+72)));\n        unsigned short val54 = (*(((unsigned short*)(val4))+(alu12+73)));\n        unsigned short val55 = (*(((unsigned short*)(val4))+(alu12+74)));\n        unsigned short val56 = (*(((unsigned short*)(val4))+(alu12+75)));\n        unsigned short val57 = (*(((unsigned short*)(val4))+(alu12+76)));\n        unsigned short val58 = (*(((unsigned short*)(val4))+(alu12+77)));\n        unsigned short val59 = (*(((unsigned short*)(val4))+(alu12+78)));\n        unsigned short val60 = (*(((unsigned short*)(val4))+(alu12+79)));\n        unsigned short val61 = (*(((unsigned short*)(val4))+alu12));\n        unsigned short val62 = (*(((unsigned short*)(val4))+(alu12+1)));\n        unsigned short val63 = (*(((unsigned short*)(val4))+(alu12+2)));\n        unsigned short val64 = (*(((unsigned short*)(val4))+(alu12+3)));\n        unsigned short val65 = (*(((unsigned short*)(val4))+(alu12+4)));\n        unsigned short val66 = (*(((unsigned short*)(val4))+(alu12+5)));\n        unsigned short val67 = (*(((unsigned short*)(val4))+(alu12+6)));\n        unsigned short val68 = (*(((unsigned short*)(val4))+(alu12+7)));\n        unsigned short val69 = (*(((unsigned short*)(val4))+(alu12+8)));\n        unsigned short val70 = (*(((unsigned short*)(val4))+(alu12+9)));\n        unsigned short val71 = (*(((unsigned short*)(val4))+(alu12+10)));\n        unsigned short val72 = (*(((unsigned short*)(val4))+(alu12+11)));\n        unsigned short val73 = (*(((unsigned short*)(val4))+(alu12+12)));\n        unsigned short val74 = (*(((unsigned short*)(val4))+(alu12+13)));\n        unsigned short val75 = (*(((unsigned short*)(val4))+(alu12+14)));\n        unsigned short val76 = (*(((unsigned short*)(val4))+(alu12+15)));\n        float4 val77 = (*((float4*)((buf0+16))));\n        float4 val78 = (*((float4*)((buf0+20))));\n        float4 val79 = (*((float4*)((buf0+24))));\n        float4 val80 = (*((float4*)((buf0+28))));\n        unsigned short val81 = (*(((unsigned short*)(val4))+(alu12+208)));\n        unsigned short val82 = (*(((unsigned short*)(val4))+(alu12+209)));\n        unsigned short val83 = (*(((unsigned short*)(val4))+(alu12+210)));\n        unsigned short val84 = (*(((unsigned short*)(val4))+(alu12+211)));\n        unsigned short val85 = (*(((unsigned short*)(val4))+(alu12+212)));\n        unsigned short val86 = (*(((unsigned short*)(val4))+(alu12+213)));\n        unsigned short val87 = (*(((unsigned short*)(val4))+(alu12+214)));\n        unsigned short val88 = (*(((unsigned short*)(val4))+(alu12+215)));\n        unsigned short val89 = (*(((unsigned short*)(val4))+(alu12+216)));\n        unsigned short val90 = (*(((unsigned short*)(val4))+(alu12+217)));\n        unsigned short val91 = (*(((unsigned short*)(val4))+(alu12+218)));\n        unsigned short val92 = (*(((unsigned short*)(val4))+(alu12+219)));\n        unsigned short val93 = (*(((unsigned short*)(val4))+(alu12+220)));\n        unsigned short val94 = (*(((unsigned short*)(val4))+(alu12+221)));\n        unsigned short val95 = (*(((unsigned short*)(val4))+(alu12+222)));\n        unsigned short val96 = (*(((unsigned short*)(val4))+(alu12+223)));\n        unsigned short val97 = (*(((unsigned short*)(val4))+(alu12+144)));\n        unsigned short val98 = (*(((unsigned short*)(val4))+(alu12+145)));\n        unsigned short val99 = (*(((unsigned short*)(val4))+(alu12+146)));\n        unsigned short val100 = (*(((unsigned short*)(val4))+(alu12+147)));\n        unsigned short val101 = (*(((unsigned short*)(val4))+(alu12+148)));\n        unsigned short val102 = (*(((unsigned short*)(val4))+(alu12+149)));\n        unsigned short val103 = (*(((unsigned short*)(val4))+(alu12+150)));\n        unsigned short val104 = (*(((unsigned short*)(val4))+(alu12+151)));\n        unsigned short val105 = (*(((unsigned short*)(val4))+(alu12+152)));\n        unsigned short val106 = (*(((unsigned short*)(val4))+(alu12+153)));\n        unsigned short val107 = (*(((unsigned short*)(val4))+(alu12+154)));\n        unsigned short val108 = (*(((unsigned short*)(val4))+(alu12+155)));\n        unsigned short val109 = (*(((unsigned short*)(val4))+(alu12+156)));\n        unsigned short val110 = (*(((unsigned short*)(val4))+(alu12+157)));\n        unsigned short val111 = (*(((unsigned short*)(val4))+(alu12+158)));\n        unsigned short val112 = (*(((unsigned short*)(val4))+(alu12+159)));\n        unsigned short val113 = (*(((unsigned short*)(val4))+(alu12+80)));\n        unsigned short val114 = (*(((unsigned short*)(val4))+(alu12+81)));\n        unsigned short val115 = (*(((unsigned short*)(val4))+(alu12+82)));\n        unsigned short val116 = (*(((unsigned short*)(val4))+(alu12+83)));\n        unsigned short val117 = (*(((unsigned short*)(val4))+(alu12+84)));\n        unsigned short val118 = (*(((unsigned short*)(val4))+(alu12+85)));\n        unsigned short val119 = (*(((unsigned short*)(val4))+(alu12+86)));\n        unsigned short val120 = (*(((unsigned short*)(val4))+(alu12+87)));\n        unsigned short val121 = (*(((unsigned short*)(val4))+(alu12+88)));\n        unsigned short val122 = (*(((unsigned short*)(val4))+(alu12+89)));\n        unsigned short val123 = (*(((unsigned short*)(val4))+(alu12+90)));\n        unsigned short val124 = (*(((unsigned short*)(val4))+(alu12+91)));\n        unsigned short val125 = (*(((unsigned short*)(val4))+(alu12+92)));\n        unsigned short val126 = (*(((unsigned short*)(val4))+(alu12+93)));\n        unsigned short val127 = (*(((unsigned short*)(val4))+(alu12+94)));\n        unsigned short val128 = (*(((unsigned short*)(val4))+(alu12+95)));\n        unsigned short val129 = (*(((unsigned short*)(val4))+(alu12+16)));\n        unsigned short val130 = (*(((unsigned short*)(val4))+(alu12+17)));\n        unsigned short val131 = (*(((unsigned short*)(val4))+(alu12+18)));\n        unsigned short val132 = (*(((unsigned short*)(val4))+(alu12+19)));\n        unsigned short val133 = (*(((unsigned short*)(val4))+(alu12+20)));\n        unsigned short val134 = (*(((unsigned short*)(val4))+(alu12+21)));\n        unsigned short val135 = (*(((unsigned short*)(val4))+(alu12+22)));\n        unsigned short val136 = (*(((unsigned short*)(val4))+(alu12+23)));\n        unsigned short val137 = (*(((unsigned short*)(val4))+(alu12+24)));\n        unsigned short val138 = (*(((unsigned short*)(val4))+(alu12+25)));\n        unsigned short val139 = (*(((unsigned short*)(val4))+(alu12+26)));\n        unsigned short val140 = (*(((unsigned short*)(val4))+(alu12+27)));\n        unsigned short val141 = (*(((unsigned short*)(val4))+(alu12+28)));\n        unsigned short val142 = (*(((unsigned short*)(val4))+(alu12+29)));\n        unsigned short val143 = (*(((unsigned short*)(val4))+(alu12+30)));\n        unsigned short val144 = (*(((unsigned short*)(val4))+(alu12+31)));\n        unsigned_int4 cast1 = __builtin_convertvector(((unsigned_short4)((unsigned_short4)((unsigned_short4){val9,val10,val11,val12}))), unsigned_int4);\n        float4 cast2 = ((float4)((unsigned_int4)((cast1<<16u))));\n        float16 cast3 = ((float16)__builtin_shufflevector(cast2, cast2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3));\n        unsigned_int16 cast4 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val13,val14,val15,val16,val17,val18,val19,val20,val21,val22,val23,val24,val25,val26,val27,val28}))), unsigned_int16);\n        float16 cast5 = ((float16)__builtin_shufflevector(cast2, cast2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2));\n        unsigned_int16 cast6 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val29,val30,val31,val32,val33,val34,val35,val36,val37,val38,val39,val40,val41,val42,val43,val44}))), unsigned_int16);\n        float16 cast7 = ((float16)__builtin_shufflevector(cast2, cast2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1));\n        unsigned_int16 cast8 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val45,val46,val47,val48,val49,val50,val51,val52,val53,val54,val55,val56,val57,val58,val59,val60}))), unsigned_int16);\n        float16 cast9 = ((float16)__builtin_shufflevector(cast2, cast2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));\n        unsigned_int16 cast10 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val61,val62,val63,val64,val65,val66,val67,val68,val69,val70,val71,val72,val73,val74,val75,val76}))), unsigned_int16);\n        float16 alu13 = ((float16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]}+__builtin_elementwise_fma(cast3, ((float16)((unsigned_int16)((cast4<<16u)))), __builtin_elementwise_fma(cast5, ((float16)((unsigned_int16)((cast6<<16u)))), __builtin_elementwise_fma(cast7, ((float16)((unsigned_int16)((cast8<<16u)))), (cast9*((float16)((unsigned_int16)((cast10<<16u)))))))));\n        unsigned_int16 cast11 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val81,val82,val83,val84,val85,val86,val87,val88,val89,val90,val91,val92,val93,val94,val95,val96}))), unsigned_int16);\n        unsigned_int16 cast12 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val97,val98,val99,val100,val101,val102,val103,val104,val105,val106,val107,val108,val109,val110,val111,val112}))), unsigned_int16);\n        unsigned_int16 cast13 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val113,val114,val115,val116,val117,val118,val119,val120,val121,val122,val123,val124,val125,val126,val127,val128}))), unsigned_int16);\n        unsigned_int16 cast14 = __builtin_convertvector(((unsigned_short16)((unsigned_short16)((unsigned_short16){val129,val130,val131,val132,val133,val134,val135,val136,val137,val138,val139,val140,val141,val142,val143,val144}))), unsigned_int16);\n        float16 alu14 = ((float16){val77[0],val77[1],val77[2],val77[3],val78[0],val78[1],val78[2],val78[3],val79[0],val79[1],val79[2],val79[3],val80[0],val80[1],val80[2],val80[3]}+__builtin_elementwise_fma(cast3, ((float16)((unsigned_int16)((cast11<<16u)))), __builtin_elementwise_fma(cast5, ((float16)((unsigned_int16)((cast12<<16u)))), __builtin_elementwise_fma(cast7, ((float16)((unsigned_int16)((cast13<<16u)))), (cast9*((float16)((unsigned_int16)((cast14<<16u)))))))));\n        *((float4*)((buf0+0))) = ((float4)__builtin_shufflevector(alu13, alu13, 0, 1, 2, 3));\n        *((float4*)((buf0+4))) = ((float4)__builtin_shufflevector(alu13, alu13, 4, 5, 6, 7));\n        *((float4*)((buf0+8))) = ((float4)__builtin_shufflevector(alu13, alu13, 8, 9, 10, 11));\n        *((float4*)((buf0+12))) = ((float4)__builtin_shufflevector(alu13, alu13, 12, 13, 14, 15));\n        *((float4*)((buf0+16))) = ((float4)__builtin_shufflevector(alu14, alu14, 0, 1, 2, 3));\n        *((float4*)((buf0+20))) = ((float4)__builtin_shufflevector(alu14, alu14, 4, 5, 6, 7));\n        *((float4*)((buf0+24))) = ((float4)__builtin_shufflevector(alu14, alu14, 8, 9, 10, 11));\n        *((float4*)((buf0+28))) = ((float4)__builtin_shufflevector(alu14, alu14, 12, 13, 14, 15));\n      }\n      float4 val145 = (*((float4*)((buf0+0))));\n      float4 val146 = (*((float4*)((buf0+4))));\n      float4 val147 = (*((float4*)((buf0+8))));\n      float4 val148 = (*((float4*)((buf0+12))));\n      float4 val149 = (*((float4*)((buf0+16))));\n      float4 val150 = (*((float4*)((buf0+20))));\n      float4 val151 = (*((float4*)((buf0+24))));\n      float4 val152 = (*((float4*)((buf0+28))));\n      int alu24 = (alu1+alu2);\n      float32 cast15 = (float32){val145[0],val145[1],val145[2],val145[3],val146[0],val146[1],val146[2],val146[3],val147[0],val147[1],val147[2],val147[3],val148[0],val148[1],val148[2],val148[3],val149[0],val149[1],val149[2],val149[3],val150[0],val150[1],val150[2],val150[3],val151[0],val151[1],val151[2],val151[3],val152[0],val152[1],val152[2],val152[3]};\n      unsigned_int32 cast16 = ((unsigned_int32)((float32)(cast15)));\n      unsigned_int32 alu25 = ((cast15!=cast15)?(cast16|4194304u):(cast16+((cast16>>16u)&1u)+32767u));\n      unsigned_short32 cast17 = __builtin_convertvector((alu25>>16u), unsigned_short32);\n      unsigned_short32 cast18 = ((unsigned_short32)((unsigned_short32)(cast17)));\n      *((unsigned_short8*)((((unsigned short*)(val0))+alu24))) = ((unsigned_short8)__builtin_shufflevector(cast18, cast18, 0, 1, 2, 3, 4, 5, 6, 7));\n      *((unsigned_short8*)((((unsigned short*)(val0))+(alu24+8)))) = ((unsigned_short8)__builtin_shufflevector(cast18, cast18, 8, 9, 10, 11, 12, 13, 14, 15));\n      *((unsigned_short8*)((((unsigned short*)(val0))+(alu24+16)))) = ((unsigned_short8)__builtin_shufflevector(cast18, cast18, 16, 17, 18, 19, 20, 21, 22, 23));\n      *((unsigned_short8*)((((unsigned short*)(val0))+(alu24+24)))) = ((unsigned_short8)__builtin_shufflevector(cast18, cast18, 24, 25, 26, 27, 28, 29, 30, 31));\n    }\n  }\n}\n"
1695 Ops.PROGRAM dtypes.void [1692, 1693, 1694] ProgramInfo(global_size=(64, 1, 1), params=(%2, %90, %112, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
1696 Ops.SINK dtypes.void [974, 1695]

