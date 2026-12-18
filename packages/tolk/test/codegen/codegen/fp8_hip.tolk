# tolk D9 golden=d390adaee6e9002598112cf6fe105cf5
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.INDEX dtypes.u8 [2, 8]
10 Ops.PARAM dtypes.u8 [1] ParamArg(slot=1, dtype=dtypes.u8)
11 Ops.INDEX dtypes.u8 [10, 8]
12 Ops.LOAD dtypes.u8 [11]
13 Ops.CONST dtypes.weakint [] 128
14 Ops.CAST dtypes.u8 [13] dtypes.u8
15 Ops.AND dtypes.u8 [12, 14]
16 Ops.CAST dtypes.u32 [15] dtypes.u32
17 Ops.CONST dtypes.weakint [] 24
18 Ops.CAST dtypes.u32 [17] dtypes.u32
19 Ops.SHL dtypes.u32 [16, 18]
20 Ops.CONST dtypes.weakint [] 127
21 Ops.CAST dtypes.u8 [20] dtypes.u8
22 Ops.AND dtypes.u8 [12, 21]
23 Ops.CAST dtypes.u32 [22] dtypes.u32
24 Ops.CAST dtypes.u32 [20] dtypes.u32
25 Ops.CMPEQ dtypes.bool [23, 24]
26 Ops.CONST dtypes.weakint [] 20
27 Ops.CAST dtypes.u32 [26] dtypes.u32
28 Ops.SHL dtypes.u32 [23, 27]
29 Ops.CONST dtypes.weakint [] 2139095040
30 Ops.CAST dtypes.u32 [29] dtypes.u32
31 Ops.OR dtypes.u32 [28, 30]
32 Ops.CONST dtypes.weakint [] 3
33 Ops.CAST dtypes.u32 [32] dtypes.u32
34 Ops.SHR dtypes.u32 [23, 33]
35 Ops.CONST dtypes.weakint [] 0
36 Ops.CAST dtypes.u32 [35] dtypes.u32
37 Ops.CMPEQ dtypes.bool [34, 36]
38 Ops.CMPEQ dtypes.bool [23, 36]
39 Ops.CAST dtypes.f32 [23] dtypes.f32
40 Ops.BITCAST dtypes.u32 [39] dtypes.u32
41 Ops.CONST dtypes.weakint [] 4219469824
42 Ops.CAST dtypes.u32 [41] dtypes.u32
43 Ops.ADD dtypes.u32 [40, 42]
44 Ops.WHERE dtypes.u32 [38, 36, 43]
45 Ops.CONST dtypes.weakint [] 1006632960
46 Ops.CAST dtypes.u32 [45] dtypes.u32
47 Ops.ADD dtypes.u32 [28, 46]
48 Ops.WHERE dtypes.u32 [37, 44, 47]
49 Ops.WHERE dtypes.u32 [25, 31, 48]
50 Ops.OR dtypes.u32 [19, 49]
51 Ops.BITCAST dtypes.f32 [50] dtypes.f32
52 Ops.CONST dtypes.weakint [] 1
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.ADD dtypes.i32 [8, 53]
55 Ops.INDEX dtypes.u8 [10, 54]
56 Ops.LOAD dtypes.u8 [55]
57 Ops.AND dtypes.u8 [56, 14]
58 Ops.CAST dtypes.u32 [57] dtypes.u32
59 Ops.SHL dtypes.u32 [58, 18]
60 Ops.AND dtypes.u8 [56, 21]
61 Ops.CAST dtypes.u32 [60] dtypes.u32
62 Ops.CMPEQ dtypes.bool [61, 24]
63 Ops.SHL dtypes.u32 [61, 27]
64 Ops.OR dtypes.u32 [63, 30]
65 Ops.SHR dtypes.u32 [61, 33]
66 Ops.CMPEQ dtypes.bool [65, 36]
67 Ops.CMPEQ dtypes.bool [61, 36]
68 Ops.CAST dtypes.f32 [61] dtypes.f32
69 Ops.BITCAST dtypes.u32 [68] dtypes.u32
70 Ops.ADD dtypes.u32 [69, 42]
71 Ops.WHERE dtypes.u32 [67, 36, 70]
72 Ops.ADD dtypes.u32 [63, 46]
73 Ops.WHERE dtypes.u32 [66, 71, 72]
74 Ops.WHERE dtypes.u32 [62, 64, 73]
75 Ops.OR dtypes.u32 [59, 74]
76 Ops.BITCAST dtypes.f32 [75] dtypes.f32
77 Ops.ADD dtypes.i32 [8, 7]
78 Ops.INDEX dtypes.u8 [10, 77]
79 Ops.LOAD dtypes.u8 [78]
80 Ops.AND dtypes.u8 [79, 14]
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.SHL dtypes.u32 [81, 18]
83 Ops.AND dtypes.u8 [79, 21]
84 Ops.CAST dtypes.u32 [83] dtypes.u32
85 Ops.CMPEQ dtypes.bool [84, 24]
86 Ops.SHL dtypes.u32 [84, 27]
87 Ops.OR dtypes.u32 [86, 30]
88 Ops.SHR dtypes.u32 [84, 33]
89 Ops.CMPEQ dtypes.bool [88, 36]
90 Ops.CMPEQ dtypes.bool [84, 36]
91 Ops.CAST dtypes.f32 [84] dtypes.f32
92 Ops.BITCAST dtypes.u32 [91] dtypes.u32
93 Ops.ADD dtypes.u32 [92, 42]
94 Ops.WHERE dtypes.u32 [90, 36, 93]
95 Ops.ADD dtypes.u32 [86, 46]
96 Ops.WHERE dtypes.u32 [89, 94, 95]
97 Ops.WHERE dtypes.u32 [85, 87, 96]
98 Ops.OR dtypes.u32 [82, 97]
99 Ops.BITCAST dtypes.f32 [98] dtypes.f32
100 Ops.CAST dtypes.i32 [32] dtypes.i32
101 Ops.ADD dtypes.i32 [8, 100]
102 Ops.INDEX dtypes.u8 [10, 101]
103 Ops.LOAD dtypes.u8 [102]
104 Ops.AND dtypes.u8 [103, 14]
105 Ops.CAST dtypes.u32 [104] dtypes.u32
106 Ops.SHL dtypes.u32 [105, 18]
107 Ops.AND dtypes.u8 [103, 21]
108 Ops.CAST dtypes.u32 [107] dtypes.u32
109 Ops.CMPEQ dtypes.bool [108, 24]
110 Ops.SHL dtypes.u32 [108, 27]
111 Ops.OR dtypes.u32 [110, 30]
112 Ops.SHR dtypes.u32 [108, 33]
113 Ops.CMPEQ dtypes.bool [112, 36]
114 Ops.CMPEQ dtypes.bool [108, 36]
115 Ops.CAST dtypes.f32 [108] dtypes.f32
116 Ops.BITCAST dtypes.u32 [115] dtypes.u32
117 Ops.ADD dtypes.u32 [116, 42]
118 Ops.WHERE dtypes.u32 [114, 36, 117]
119 Ops.ADD dtypes.u32 [110, 46]
120 Ops.WHERE dtypes.u32 [113, 118, 119]
121 Ops.WHERE dtypes.u32 [109, 111, 120]
122 Ops.OR dtypes.u32 [106, 121]
123 Ops.BITCAST dtypes.f32 [122] dtypes.f32
124 Ops.STACK dtypes.f32 [51, 76, 99, 123]
125 Ops.CAST dtypes.i32 [35] dtypes.i32
126 Ops.INDEX dtypes.f32 [124, 125]
127 Ops.CONST dtypes.weakfloat [] 2.0
128 Ops.CAST dtypes.f32 [127] dtypes.f32
129 Ops.MUL dtypes.f32 [126, 128]
130 Ops.BITCAST dtypes.u32 [129] dtypes.u32
131 Ops.SHR dtypes.u32 [130, 18]
132 Ops.CAST dtypes.u32 [13] dtypes.u32
133 Ops.AND dtypes.u32 [131, 132]
134 Ops.CONST dtypes.weakint [] 2147483647
135 Ops.CAST dtypes.u32 [134] dtypes.u32
136 Ops.AND dtypes.u32 [130, 135]
137 Ops.CMPLT dtypes.bool [30, 136]
138 Ops.CMPEQ dtypes.bool [136, 30]
139 Ops.CONST dtypes.weakint [] 126
140 Ops.CAST dtypes.u32 [139] dtypes.u32
141 Ops.CONST dtypes.weakint [] 23
142 Ops.CAST dtypes.u32 [141] dtypes.u32
143 Ops.SHR dtypes.u32 [130, 142]
144 Ops.CONST dtypes.weakint [] 255
145 Ops.CAST dtypes.u32 [144] dtypes.u32
146 Ops.AND dtypes.u32 [143, 145]
147 Ops.CONST dtypes.weakint [] 121
148 Ops.CAST dtypes.u32 [147] dtypes.u32
149 Ops.CMPLT dtypes.bool [146, 148]
150 Ops.CONST dtypes.weakint [] 8388607
151 Ops.CAST dtypes.u32 [150] dtypes.u32
152 Ops.AND dtypes.u32 [130, 151]
153 Ops.CONST dtypes.weakint [] 8388608
154 Ops.CAST dtypes.u32 [153] dtypes.u32
155 Ops.OR dtypes.u32 [152, 154]
156 Ops.CONST dtypes.weakint [] 141
157 Ops.CAST dtypes.u32 [156] dtypes.u32
158 Ops.SUB dtypes.u32 [157, 146]
159 Ops.CONST dtypes.weakint [] 25
160 Ops.CAST dtypes.u32 [159] dtypes.u32
161 Ops.CMPLT dtypes.bool [158, 160]
162 Ops.WHERE dtypes.u32 [161, 158, 160]
163 Ops.CAST dtypes.u32 [52] dtypes.u32
164 Ops.WHERE dtypes.u32 [149, 162, 163]
165 Ops.SHR dtypes.u32 [155, 164]
166 Ops.CONST dtypes.weakint [] 4294967295
167 Ops.CAST dtypes.u32 [166] dtypes.u32
168 Ops.ADD dtypes.u32 [164, 167]
169 Ops.CONST dtypes.weakint [] 32
170 Ops.CAST dtypes.u32 [169] dtypes.u32
171 Ops.CMPLT dtypes.bool [168, 170]
172 Ops.CONST dtypes.weakint [] 31
173 Ops.CAST dtypes.u32 [172] dtypes.u32
174 Ops.AND dtypes.u32 [168, 173]
175 Ops.SHR dtypes.u32 [155, 174]
176 Ops.WHERE dtypes.u32 [171, 175, 36]
177 Ops.AND dtypes.u32 [176, 163]
178 Ops.SHL dtypes.u32 [163, 174]
179 Ops.WHERE dtypes.u32 [171, 178, 36]
180 Ops.ADD dtypes.u32 [179, 167]
181 Ops.AND dtypes.u32 [155, 180]
182 Ops.CMPNE dtypes.bool [181, 36]
183 Ops.CAST dtypes.u32 [182] dtypes.u32
184 Ops.AND dtypes.u32 [165, 163]
185 Ops.OR dtypes.u32 [183, 184]
186 Ops.AND dtypes.u32 [177, 185]
187 Ops.ADD dtypes.u32 [165, 186]
188 Ops.SHR dtypes.u32 [136, 27]
189 Ops.CONST dtypes.weakint [] 19
190 Ops.CAST dtypes.u32 [189] dtypes.u32
191 Ops.SHR dtypes.u32 [136, 190]
192 Ops.AND dtypes.u32 [191, 163]
193 Ops.CONST dtypes.weakint [] 524287
194 Ops.CAST dtypes.u32 [193] dtypes.u32
195 Ops.AND dtypes.u32 [130, 194]
196 Ops.CMPNE dtypes.bool [195, 36]
197 Ops.CAST dtypes.u32 [196] dtypes.u32
198 Ops.AND dtypes.u32 [188, 163]
199 Ops.OR dtypes.u32 [197, 198]
200 Ops.AND dtypes.u32 [192, 199]
201 Ops.ADD dtypes.u32 [188, 200]
202 Ops.CONST dtypes.weakint [] 4294966336
203 Ops.CAST dtypes.u32 [202] dtypes.u32
204 Ops.ADD dtypes.u32 [201, 203]
205 Ops.XOR dtypes.u32 [204, 167]
206 Ops.CONST dtypes.weakint [] 4294967169
207 Ops.CAST dtypes.u32 [206] dtypes.u32
208 Ops.CMPLT dtypes.bool [205, 207]
209 Ops.WHERE dtypes.u32 [208, 207, 205]
210 Ops.XOR dtypes.u32 [209, 167]
211 Ops.WHERE dtypes.u32 [149, 187, 210]
212 Ops.WHERE dtypes.u32 [138, 140, 211]
213 Ops.WHERE dtypes.u32 [137, 24, 212]
214 Ops.OR dtypes.u32 [133, 213]
215 Ops.CAST dtypes.u8 [214] dtypes.u8
216 Ops.AND dtypes.u8 [215, 14]
217 Ops.CAST dtypes.u32 [216] dtypes.u32
218 Ops.SHL dtypes.u32 [217, 18]
219 Ops.AND dtypes.u8 [215, 21]
220 Ops.CAST dtypes.u32 [219] dtypes.u32
221 Ops.CMPEQ dtypes.bool [220, 24]
222 Ops.SHL dtypes.u32 [220, 27]
223 Ops.OR dtypes.u32 [222, 30]
224 Ops.SHR dtypes.u32 [220, 33]
225 Ops.CMPEQ dtypes.bool [224, 36]
226 Ops.CMPEQ dtypes.bool [220, 36]
227 Ops.CAST dtypes.f32 [220] dtypes.f32
228 Ops.BITCAST dtypes.u32 [227] dtypes.u32
229 Ops.ADD dtypes.u32 [228, 42]
230 Ops.WHERE dtypes.u32 [226, 36, 229]
231 Ops.ADD dtypes.u32 [222, 46]
232 Ops.WHERE dtypes.u32 [225, 230, 231]
233 Ops.WHERE dtypes.u32 [221, 223, 232]
234 Ops.OR dtypes.u32 [218, 233]
235 Ops.SHR dtypes.u32 [234, 18]
236 Ops.AND dtypes.u32 [235, 132]
237 Ops.AND dtypes.u32 [234, 135]
238 Ops.CMPLT dtypes.bool [30, 237]
239 Ops.CMPEQ dtypes.bool [237, 30]
240 Ops.SHR dtypes.u32 [234, 142]
241 Ops.AND dtypes.u32 [240, 145]
242 Ops.CMPLT dtypes.bool [241, 148]
243 Ops.AND dtypes.u32 [234, 151]
244 Ops.OR dtypes.u32 [243, 154]
245 Ops.SUB dtypes.u32 [157, 241]
246 Ops.CMPLT dtypes.bool [245, 160]
247 Ops.WHERE dtypes.u32 [246, 245, 160]
248 Ops.WHERE dtypes.u32 [242, 247, 163]
249 Ops.SHR dtypes.u32 [244, 248]
250 Ops.ADD dtypes.u32 [248, 167]
251 Ops.CMPLT dtypes.bool [250, 170]
252 Ops.AND dtypes.u32 [250, 173]
253 Ops.SHR dtypes.u32 [244, 252]
254 Ops.WHERE dtypes.u32 [251, 253, 36]
255 Ops.AND dtypes.u32 [254, 163]
256 Ops.SHL dtypes.u32 [163, 252]
257 Ops.WHERE dtypes.u32 [251, 256, 36]
258 Ops.ADD dtypes.u32 [257, 167]
259 Ops.AND dtypes.u32 [244, 258]
260 Ops.CMPNE dtypes.bool [259, 36]
261 Ops.CAST dtypes.u32 [260] dtypes.u32
262 Ops.AND dtypes.u32 [249, 163]
263 Ops.OR dtypes.u32 [261, 262]
264 Ops.AND dtypes.u32 [255, 263]
265 Ops.ADD dtypes.u32 [249, 264]
266 Ops.SHR dtypes.u32 [237, 27]
267 Ops.SHR dtypes.u32 [237, 190]
268 Ops.AND dtypes.u32 [267, 163]
269 Ops.AND dtypes.u32 [234, 194]
270 Ops.CMPNE dtypes.bool [269, 36]
271 Ops.CAST dtypes.u32 [270] dtypes.u32
272 Ops.AND dtypes.u32 [266, 163]
273 Ops.OR dtypes.u32 [271, 272]
274 Ops.AND dtypes.u32 [268, 273]
275 Ops.ADD dtypes.u32 [266, 274]
276 Ops.ADD dtypes.u32 [275, 203]
277 Ops.XOR dtypes.u32 [276, 167]
278 Ops.CMPLT dtypes.bool [277, 207]
279 Ops.WHERE dtypes.u32 [278, 207, 277]
280 Ops.XOR dtypes.u32 [279, 167]
281 Ops.WHERE dtypes.u32 [242, 265, 280]
282 Ops.WHERE dtypes.u32 [239, 140, 281]
283 Ops.WHERE dtypes.u32 [238, 24, 282]
284 Ops.OR dtypes.u32 [236, 283]
285 Ops.CAST dtypes.u8 [284] dtypes.u8
286 Ops.STORE dtypes.void [9, 285]
287 Ops.INDEX dtypes.u8 [2, 54]
288 Ops.INDEX dtypes.f32 [124, 53]
289 Ops.MUL dtypes.f32 [288, 128]
290 Ops.BITCAST dtypes.u32 [289] dtypes.u32
291 Ops.SHR dtypes.u32 [290, 18]
292 Ops.AND dtypes.u32 [291, 132]
293 Ops.AND dtypes.u32 [290, 135]
294 Ops.CMPLT dtypes.bool [30, 293]
295 Ops.CMPEQ dtypes.bool [293, 30]
296 Ops.SHR dtypes.u32 [290, 142]
297 Ops.AND dtypes.u32 [296, 145]
298 Ops.CMPLT dtypes.bool [297, 148]
299 Ops.AND dtypes.u32 [290, 151]
300 Ops.OR dtypes.u32 [299, 154]
301 Ops.SUB dtypes.u32 [157, 297]
302 Ops.CMPLT dtypes.bool [301, 160]
303 Ops.WHERE dtypes.u32 [302, 301, 160]
304 Ops.WHERE dtypes.u32 [298, 303, 163]
305 Ops.SHR dtypes.u32 [300, 304]
306 Ops.ADD dtypes.u32 [304, 167]
307 Ops.CMPLT dtypes.bool [306, 170]
308 Ops.AND dtypes.u32 [306, 173]
309 Ops.SHR dtypes.u32 [300, 308]
310 Ops.WHERE dtypes.u32 [307, 309, 36]
311 Ops.AND dtypes.u32 [310, 163]
312 Ops.SHL dtypes.u32 [163, 308]
313 Ops.WHERE dtypes.u32 [307, 312, 36]
314 Ops.ADD dtypes.u32 [313, 167]
315 Ops.AND dtypes.u32 [300, 314]
316 Ops.CMPNE dtypes.bool [315, 36]
317 Ops.CAST dtypes.u32 [316] dtypes.u32
318 Ops.AND dtypes.u32 [305, 163]
319 Ops.OR dtypes.u32 [317, 318]
320 Ops.AND dtypes.u32 [311, 319]
321 Ops.ADD dtypes.u32 [305, 320]
322 Ops.SHR dtypes.u32 [293, 27]
323 Ops.SHR dtypes.u32 [293, 190]
324 Ops.AND dtypes.u32 [323, 163]
325 Ops.AND dtypes.u32 [290, 194]
326 Ops.CMPNE dtypes.bool [325, 36]
327 Ops.CAST dtypes.u32 [326] dtypes.u32
328 Ops.AND dtypes.u32 [322, 163]
329 Ops.OR dtypes.u32 [327, 328]
330 Ops.AND dtypes.u32 [324, 329]
331 Ops.ADD dtypes.u32 [322, 330]
332 Ops.ADD dtypes.u32 [331, 203]
333 Ops.XOR dtypes.u32 [332, 167]
334 Ops.CMPLT dtypes.bool [333, 207]
335 Ops.WHERE dtypes.u32 [334, 207, 333]
336 Ops.XOR dtypes.u32 [335, 167]
337 Ops.WHERE dtypes.u32 [298, 321, 336]
338 Ops.WHERE dtypes.u32 [295, 140, 337]
339 Ops.WHERE dtypes.u32 [294, 24, 338]
340 Ops.OR dtypes.u32 [292, 339]
341 Ops.CAST dtypes.u8 [340] dtypes.u8
342 Ops.AND dtypes.u8 [341, 14]
343 Ops.CAST dtypes.u32 [342] dtypes.u32
344 Ops.SHL dtypes.u32 [343, 18]
345 Ops.AND dtypes.u8 [341, 21]
346 Ops.CAST dtypes.u32 [345] dtypes.u32
347 Ops.CMPEQ dtypes.bool [346, 24]
348 Ops.SHL dtypes.u32 [346, 27]
349 Ops.OR dtypes.u32 [348, 30]
350 Ops.SHR dtypes.u32 [346, 33]
351 Ops.CMPEQ dtypes.bool [350, 36]
352 Ops.CMPEQ dtypes.bool [346, 36]
353 Ops.CAST dtypes.f32 [346] dtypes.f32
354 Ops.BITCAST dtypes.u32 [353] dtypes.u32
355 Ops.ADD dtypes.u32 [354, 42]
356 Ops.WHERE dtypes.u32 [352, 36, 355]
357 Ops.ADD dtypes.u32 [348, 46]
358 Ops.WHERE dtypes.u32 [351, 356, 357]
359 Ops.WHERE dtypes.u32 [347, 349, 358]
360 Ops.OR dtypes.u32 [344, 359]
361 Ops.SHR dtypes.u32 [360, 18]
362 Ops.AND dtypes.u32 [361, 132]
363 Ops.AND dtypes.u32 [360, 135]
364 Ops.CMPLT dtypes.bool [30, 363]
365 Ops.CMPEQ dtypes.bool [363, 30]
366 Ops.SHR dtypes.u32 [360, 142]
367 Ops.AND dtypes.u32 [366, 145]
368 Ops.CMPLT dtypes.bool [367, 148]
369 Ops.AND dtypes.u32 [360, 151]
370 Ops.OR dtypes.u32 [369, 154]
371 Ops.SUB dtypes.u32 [157, 367]
372 Ops.CMPLT dtypes.bool [371, 160]
373 Ops.WHERE dtypes.u32 [372, 371, 160]
374 Ops.WHERE dtypes.u32 [368, 373, 163]
375 Ops.SHR dtypes.u32 [370, 374]
376 Ops.ADD dtypes.u32 [374, 167]
377 Ops.CMPLT dtypes.bool [376, 170]
378 Ops.AND dtypes.u32 [376, 173]
379 Ops.SHR dtypes.u32 [370, 378]
380 Ops.WHERE dtypes.u32 [377, 379, 36]
381 Ops.AND dtypes.u32 [380, 163]
382 Ops.SHL dtypes.u32 [163, 378]
383 Ops.WHERE dtypes.u32 [377, 382, 36]
384 Ops.ADD dtypes.u32 [383, 167]
385 Ops.AND dtypes.u32 [370, 384]
386 Ops.CMPNE dtypes.bool [385, 36]
387 Ops.CAST dtypes.u32 [386] dtypes.u32
388 Ops.AND dtypes.u32 [375, 163]
389 Ops.OR dtypes.u32 [387, 388]
390 Ops.AND dtypes.u32 [381, 389]
391 Ops.ADD dtypes.u32 [375, 390]
392 Ops.SHR dtypes.u32 [363, 27]
393 Ops.SHR dtypes.u32 [363, 190]
394 Ops.AND dtypes.u32 [393, 163]
395 Ops.AND dtypes.u32 [360, 194]
396 Ops.CMPNE dtypes.bool [395, 36]
397 Ops.CAST dtypes.u32 [396] dtypes.u32
398 Ops.AND dtypes.u32 [392, 163]
399 Ops.OR dtypes.u32 [397, 398]
400 Ops.AND dtypes.u32 [394, 399]
401 Ops.ADD dtypes.u32 [392, 400]
402 Ops.ADD dtypes.u32 [401, 203]
403 Ops.XOR dtypes.u32 [402, 167]
404 Ops.CMPLT dtypes.bool [403, 207]
405 Ops.WHERE dtypes.u32 [404, 207, 403]
406 Ops.XOR dtypes.u32 [405, 167]
407 Ops.WHERE dtypes.u32 [368, 391, 406]
408 Ops.WHERE dtypes.u32 [365, 140, 407]
409 Ops.WHERE dtypes.u32 [364, 24, 408]
410 Ops.OR dtypes.u32 [362, 409]
411 Ops.CAST dtypes.u8 [410] dtypes.u8
412 Ops.STORE dtypes.void [287, 411]
413 Ops.INDEX dtypes.u8 [2, 77]
414 Ops.INDEX dtypes.f32 [124, 7]
415 Ops.MUL dtypes.f32 [414, 128]
416 Ops.BITCAST dtypes.u32 [415] dtypes.u32
417 Ops.SHR dtypes.u32 [416, 18]
418 Ops.AND dtypes.u32 [417, 132]
419 Ops.AND dtypes.u32 [416, 135]
420 Ops.CMPLT dtypes.bool [30, 419]
421 Ops.CMPEQ dtypes.bool [419, 30]
422 Ops.SHR dtypes.u32 [416, 142]
423 Ops.AND dtypes.u32 [422, 145]
424 Ops.CMPLT dtypes.bool [423, 148]
425 Ops.AND dtypes.u32 [416, 151]
426 Ops.OR dtypes.u32 [425, 154]
427 Ops.SUB dtypes.u32 [157, 423]
428 Ops.CMPLT dtypes.bool [427, 160]
429 Ops.WHERE dtypes.u32 [428, 427, 160]
430 Ops.WHERE dtypes.u32 [424, 429, 163]
431 Ops.SHR dtypes.u32 [426, 430]
432 Ops.ADD dtypes.u32 [430, 167]
433 Ops.CMPLT dtypes.bool [432, 170]
434 Ops.AND dtypes.u32 [432, 173]
435 Ops.SHR dtypes.u32 [426, 434]
436 Ops.WHERE dtypes.u32 [433, 435, 36]
437 Ops.AND dtypes.u32 [436, 163]
438 Ops.SHL dtypes.u32 [163, 434]
439 Ops.WHERE dtypes.u32 [433, 438, 36]
440 Ops.ADD dtypes.u32 [439, 167]
441 Ops.AND dtypes.u32 [426, 440]
442 Ops.CMPNE dtypes.bool [441, 36]
443 Ops.CAST dtypes.u32 [442] dtypes.u32
444 Ops.AND dtypes.u32 [431, 163]
445 Ops.OR dtypes.u32 [443, 444]
446 Ops.AND dtypes.u32 [437, 445]
447 Ops.ADD dtypes.u32 [431, 446]
448 Ops.SHR dtypes.u32 [419, 27]
449 Ops.SHR dtypes.u32 [419, 190]
450 Ops.AND dtypes.u32 [449, 163]
451 Ops.AND dtypes.u32 [416, 194]
452 Ops.CMPNE dtypes.bool [451, 36]
453 Ops.CAST dtypes.u32 [452] dtypes.u32
454 Ops.AND dtypes.u32 [448, 163]
455 Ops.OR dtypes.u32 [453, 454]
456 Ops.AND dtypes.u32 [450, 455]
457 Ops.ADD dtypes.u32 [448, 456]
458 Ops.ADD dtypes.u32 [457, 203]
459 Ops.XOR dtypes.u32 [458, 167]
460 Ops.CMPLT dtypes.bool [459, 207]
461 Ops.WHERE dtypes.u32 [460, 207, 459]
462 Ops.XOR dtypes.u32 [461, 167]
463 Ops.WHERE dtypes.u32 [424, 447, 462]
464 Ops.WHERE dtypes.u32 [421, 140, 463]
465 Ops.WHERE dtypes.u32 [420, 24, 464]
466 Ops.OR dtypes.u32 [418, 465]
467 Ops.CAST dtypes.u8 [466] dtypes.u8
468 Ops.AND dtypes.u8 [467, 14]
469 Ops.CAST dtypes.u32 [468] dtypes.u32
470 Ops.SHL dtypes.u32 [469, 18]
471 Ops.AND dtypes.u8 [467, 21]
472 Ops.CAST dtypes.u32 [471] dtypes.u32
473 Ops.CMPEQ dtypes.bool [472, 24]
474 Ops.SHL dtypes.u32 [472, 27]
475 Ops.OR dtypes.u32 [474, 30]
476 Ops.SHR dtypes.u32 [472, 33]
477 Ops.CMPEQ dtypes.bool [476, 36]
478 Ops.CMPEQ dtypes.bool [472, 36]
479 Ops.CAST dtypes.f32 [472] dtypes.f32
480 Ops.BITCAST dtypes.u32 [479] dtypes.u32
481 Ops.ADD dtypes.u32 [480, 42]
482 Ops.WHERE dtypes.u32 [478, 36, 481]
483 Ops.ADD dtypes.u32 [474, 46]
484 Ops.WHERE dtypes.u32 [477, 482, 483]
485 Ops.WHERE dtypes.u32 [473, 475, 484]
486 Ops.OR dtypes.u32 [470, 485]
487 Ops.SHR dtypes.u32 [486, 18]
488 Ops.AND dtypes.u32 [487, 132]
489 Ops.AND dtypes.u32 [486, 135]
490 Ops.CMPLT dtypes.bool [30, 489]
491 Ops.CMPEQ dtypes.bool [489, 30]
492 Ops.SHR dtypes.u32 [486, 142]
493 Ops.AND dtypes.u32 [492, 145]
494 Ops.CMPLT dtypes.bool [493, 148]
495 Ops.AND dtypes.u32 [486, 151]
496 Ops.OR dtypes.u32 [495, 154]
497 Ops.SUB dtypes.u32 [157, 493]
498 Ops.CMPLT dtypes.bool [497, 160]
499 Ops.WHERE dtypes.u32 [498, 497, 160]
500 Ops.WHERE dtypes.u32 [494, 499, 163]
501 Ops.SHR dtypes.u32 [496, 500]
502 Ops.ADD dtypes.u32 [500, 167]
503 Ops.CMPLT dtypes.bool [502, 170]
504 Ops.AND dtypes.u32 [502, 173]
505 Ops.SHR dtypes.u32 [496, 504]
506 Ops.WHERE dtypes.u32 [503, 505, 36]
507 Ops.AND dtypes.u32 [506, 163]
508 Ops.SHL dtypes.u32 [163, 504]
509 Ops.WHERE dtypes.u32 [503, 508, 36]
510 Ops.ADD dtypes.u32 [509, 167]
511 Ops.AND dtypes.u32 [496, 510]
512 Ops.CMPNE dtypes.bool [511, 36]
513 Ops.CAST dtypes.u32 [512] dtypes.u32
514 Ops.AND dtypes.u32 [501, 163]
515 Ops.OR dtypes.u32 [513, 514]
516 Ops.AND dtypes.u32 [507, 515]
517 Ops.ADD dtypes.u32 [501, 516]
518 Ops.SHR dtypes.u32 [489, 27]
519 Ops.SHR dtypes.u32 [489, 190]
520 Ops.AND dtypes.u32 [519, 163]
521 Ops.AND dtypes.u32 [486, 194]
522 Ops.CMPNE dtypes.bool [521, 36]
523 Ops.CAST dtypes.u32 [522] dtypes.u32
524 Ops.AND dtypes.u32 [518, 163]
525 Ops.OR dtypes.u32 [523, 524]
526 Ops.AND dtypes.u32 [520, 525]
527 Ops.ADD dtypes.u32 [518, 526]
528 Ops.ADD dtypes.u32 [527, 203]
529 Ops.XOR dtypes.u32 [528, 167]
530 Ops.CMPLT dtypes.bool [529, 207]
531 Ops.WHERE dtypes.u32 [530, 207, 529]
532 Ops.XOR dtypes.u32 [531, 167]
533 Ops.WHERE dtypes.u32 [494, 517, 532]
534 Ops.WHERE dtypes.u32 [491, 140, 533]
535 Ops.WHERE dtypes.u32 [490, 24, 534]
536 Ops.OR dtypes.u32 [488, 535]
537 Ops.CAST dtypes.u8 [536] dtypes.u8
538 Ops.STORE dtypes.void [413, 537]
539 Ops.INDEX dtypes.u8 [2, 101]
540 Ops.INDEX dtypes.f32 [124, 100]
541 Ops.MUL dtypes.f32 [540, 128]
542 Ops.BITCAST dtypes.u32 [541] dtypes.u32
543 Ops.SHR dtypes.u32 [542, 18]
544 Ops.AND dtypes.u32 [543, 132]
545 Ops.AND dtypes.u32 [542, 135]
546 Ops.CMPLT dtypes.bool [30, 545]
547 Ops.CMPEQ dtypes.bool [545, 30]
548 Ops.SHR dtypes.u32 [542, 142]
549 Ops.AND dtypes.u32 [548, 145]
550 Ops.CMPLT dtypes.bool [549, 148]
551 Ops.AND dtypes.u32 [542, 151]
552 Ops.OR dtypes.u32 [551, 154]
553 Ops.SUB dtypes.u32 [157, 549]
554 Ops.CMPLT dtypes.bool [553, 160]
555 Ops.WHERE dtypes.u32 [554, 553, 160]
556 Ops.WHERE dtypes.u32 [550, 555, 163]
557 Ops.SHR dtypes.u32 [552, 556]
558 Ops.ADD dtypes.u32 [556, 167]
559 Ops.CMPLT dtypes.bool [558, 170]
560 Ops.AND dtypes.u32 [558, 173]
561 Ops.SHR dtypes.u32 [552, 560]
562 Ops.WHERE dtypes.u32 [559, 561, 36]
563 Ops.AND dtypes.u32 [562, 163]
564 Ops.SHL dtypes.u32 [163, 560]
565 Ops.WHERE dtypes.u32 [559, 564, 36]
566 Ops.ADD dtypes.u32 [565, 167]
567 Ops.AND dtypes.u32 [552, 566]
568 Ops.CMPNE dtypes.bool [567, 36]
569 Ops.CAST dtypes.u32 [568] dtypes.u32
570 Ops.AND dtypes.u32 [557, 163]
571 Ops.OR dtypes.u32 [569, 570]
572 Ops.AND dtypes.u32 [563, 571]
573 Ops.ADD dtypes.u32 [557, 572]
574 Ops.SHR dtypes.u32 [545, 27]
575 Ops.SHR dtypes.u32 [545, 190]
576 Ops.AND dtypes.u32 [575, 163]
577 Ops.AND dtypes.u32 [542, 194]
578 Ops.CMPNE dtypes.bool [577, 36]
579 Ops.CAST dtypes.u32 [578] dtypes.u32
580 Ops.AND dtypes.u32 [574, 163]
581 Ops.OR dtypes.u32 [579, 580]
582 Ops.AND dtypes.u32 [576, 581]
583 Ops.ADD dtypes.u32 [574, 582]
584 Ops.ADD dtypes.u32 [583, 203]
585 Ops.XOR dtypes.u32 [584, 167]
586 Ops.CMPLT dtypes.bool [585, 207]
587 Ops.WHERE dtypes.u32 [586, 207, 585]
588 Ops.XOR dtypes.u32 [587, 167]
589 Ops.WHERE dtypes.u32 [550, 573, 588]
590 Ops.WHERE dtypes.u32 [547, 140, 589]
591 Ops.WHERE dtypes.u32 [546, 24, 590]
592 Ops.OR dtypes.u32 [544, 591]
593 Ops.CAST dtypes.u8 [592] dtypes.u8
594 Ops.AND dtypes.u8 [593, 14]
595 Ops.CAST dtypes.u32 [594] dtypes.u32
596 Ops.SHL dtypes.u32 [595, 18]
597 Ops.AND dtypes.u8 [593, 21]
598 Ops.CAST dtypes.u32 [597] dtypes.u32
599 Ops.CMPEQ dtypes.bool [598, 24]
600 Ops.SHL dtypes.u32 [598, 27]
601 Ops.OR dtypes.u32 [600, 30]
602 Ops.SHR dtypes.u32 [598, 33]
603 Ops.CMPEQ dtypes.bool [602, 36]
604 Ops.CMPEQ dtypes.bool [598, 36]
605 Ops.CAST dtypes.f32 [598] dtypes.f32
606 Ops.BITCAST dtypes.u32 [605] dtypes.u32
607 Ops.ADD dtypes.u32 [606, 42]
608 Ops.WHERE dtypes.u32 [604, 36, 607]
609 Ops.ADD dtypes.u32 [600, 46]
610 Ops.WHERE dtypes.u32 [603, 608, 609]
611 Ops.WHERE dtypes.u32 [599, 601, 610]
612 Ops.OR dtypes.u32 [596, 611]
613 Ops.SHR dtypes.u32 [612, 18]
614 Ops.AND dtypes.u32 [613, 132]
615 Ops.AND dtypes.u32 [612, 135]
616 Ops.CMPLT dtypes.bool [30, 615]
617 Ops.CMPEQ dtypes.bool [615, 30]
618 Ops.SHR dtypes.u32 [612, 142]
619 Ops.AND dtypes.u32 [618, 145]
620 Ops.CMPLT dtypes.bool [619, 148]
621 Ops.AND dtypes.u32 [612, 151]
622 Ops.OR dtypes.u32 [621, 154]
623 Ops.SUB dtypes.u32 [157, 619]
624 Ops.CMPLT dtypes.bool [623, 160]
625 Ops.WHERE dtypes.u32 [624, 623, 160]
626 Ops.WHERE dtypes.u32 [620, 625, 163]
627 Ops.SHR dtypes.u32 [622, 626]
628 Ops.ADD dtypes.u32 [626, 167]
629 Ops.CMPLT dtypes.bool [628, 170]
630 Ops.AND dtypes.u32 [628, 173]
631 Ops.SHR dtypes.u32 [622, 630]
632 Ops.WHERE dtypes.u32 [629, 631, 36]
633 Ops.AND dtypes.u32 [632, 163]
634 Ops.SHL dtypes.u32 [163, 630]
635 Ops.WHERE dtypes.u32 [629, 634, 36]
636 Ops.ADD dtypes.u32 [635, 167]
637 Ops.AND dtypes.u32 [622, 636]
638 Ops.CMPNE dtypes.bool [637, 36]
639 Ops.CAST dtypes.u32 [638] dtypes.u32
640 Ops.AND dtypes.u32 [627, 163]
641 Ops.OR dtypes.u32 [639, 640]
642 Ops.AND dtypes.u32 [633, 641]
643 Ops.ADD dtypes.u32 [627, 642]
644 Ops.SHR dtypes.u32 [615, 27]
645 Ops.SHR dtypes.u32 [615, 190]
646 Ops.AND dtypes.u32 [645, 163]
647 Ops.AND dtypes.u32 [612, 194]
648 Ops.CMPNE dtypes.bool [647, 36]
649 Ops.CAST dtypes.u32 [648] dtypes.u32
650 Ops.AND dtypes.u32 [644, 163]
651 Ops.OR dtypes.u32 [649, 650]
652 Ops.AND dtypes.u32 [646, 651]
653 Ops.ADD dtypes.u32 [644, 652]
654 Ops.ADD dtypes.u32 [653, 203]
655 Ops.XOR dtypes.u32 [654, 167]
656 Ops.CMPLT dtypes.bool [655, 207]
657 Ops.WHERE dtypes.u32 [656, 207, 655]
658 Ops.XOR dtypes.u32 [657, 167]
659 Ops.WHERE dtypes.u32 [620, 643, 658]
660 Ops.WHERE dtypes.u32 [617, 140, 659]
661 Ops.WHERE dtypes.u32 [616, 24, 660]
662 Ops.OR dtypes.u32 [614, 661]
663 Ops.CAST dtypes.u8 [662] dtypes.u8
664 Ops.STORE dtypes.void [539, 663]
665 Ops.AFTER dtypes.void [0, 286, 412, 538, 664]
666 Ops.AFTER dtypes.void [0, 665]
667 Ops.SINK dtypes.void [666] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
668 Ops.SINK dtypes.void [666] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=2032, lds=32, mem=32), optimized=True)
669 Ops.LINEAR dtypes.void [1, 2, 10, 3, 4, 5, 6, 7, 8, 11, 12, 52, 53, 54, 55, 56, 77, 78, 79, 32, 100, 101, 102, 103, 0, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516, 517, 518, 519, 520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534, 535, 536, 537, 539, 540, 541, 542, 543, 544, 545, 546, 547, 548, 549, 550, 551, 552, 553, 554, 555, 556, 557, 558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587, 588, 589, 590, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620, 621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634, 635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 648, 649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662, 663, 286, 412, 538, 664, 665, 666, 668]
670 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(unsigned char* data0_16, unsigned char* data1_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  unsigned char val0 = (*(data1_16+alu0));\n  int alu1 = (alu0+1);\n  unsigned char val1 = (*(data1_16+alu1));\n  int alu2 = (alu0+2);\n  unsigned char val2 = (*(data1_16+alu2));\n  int alu3 = (alu0+3);\n  unsigned char val3 = (*(data1_16+alu3));\n  unsigned int cast0 = ((unsigned int)((val0&((unsigned char)(127u)))));\n  unsigned int alu4 = (cast0<<20u);\n  unsigned int alu5 = ((cast0==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast0))))+4219469824u));\n  unsigned int alu6 = (((cast0>>3u)==0u)?alu5:(alu4+1006632960u));\n  unsigned int alu7 = ((cast0==127u)?(alu4|2139095040u):alu6);\n  unsigned int cast1 = ((unsigned int)((val1&((unsigned char)(127u)))));\n  unsigned int alu8 = (cast1<<20u);\n  unsigned int alu9 = ((cast1==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast1))))+4219469824u));\n  unsigned int alu10 = (((cast1>>3u)==0u)?alu9:(alu8+1006632960u));\n  unsigned int alu11 = ((cast1==127u)?(alu8|2139095040u):alu10);\n  unsigned int cast2 = ((unsigned int)((val2&((unsigned char)(127u)))));\n  unsigned int alu12 = (cast2<<20u);\n  unsigned int alu13 = ((cast2==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast2))))+4219469824u));\n  unsigned int alu14 = (((cast2>>3u)==0u)?alu13:(alu12+1006632960u));\n  unsigned int alu15 = ((cast2==127u)?(alu12|2139095040u):alu14);\n  unsigned int cast3 = ((unsigned int)((val3&((unsigned char)(127u)))));\n  unsigned int alu16 = (cast3<<20u);\n  unsigned int alu17 = ((cast3==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast3))))+4219469824u));\n  unsigned int alu18 = (((cast3>>3u)==0u)?alu17:(alu16+1006632960u));\n  unsigned int alu19 = ((cast3==127u)?(alu16|2139095040u):alu18);\n  float4 cast4 = make_float4(__builtin_bit_cast(float, (unsigned int)(((((unsigned int)((val0&((unsigned char)(128u)))))<<24u)|alu7))),__builtin_bit_cast(float, (unsigned int)(((((unsigned int)((val1&((unsigned char)(128u)))))<<24u)|alu11))),__builtin_bit_cast(float, (unsigned int)(((((unsigned int)((val2&((unsigned char)(128u)))))<<24u)|alu15))),__builtin_bit_cast(float, (unsigned int)(((((unsigned int)((val3&((unsigned char)(128u)))))<<24u)|alu19))));\n  unsigned int cast5 = __builtin_bit_cast(unsigned int, (float)((cast4.x*2.0f)));\n  unsigned int alu20 = (cast5&2147483647u);\n  unsigned int alu21 = ((cast5>>23u)&255u);\n  bool alu22 = (alu21<121u);\n  unsigned int alu23 = ((cast5&8388607u)|8388608u);\n  unsigned int alu24 = (141u-alu21);\n  unsigned int alu25 = ((alu24<25u)?alu24:25u);\n  unsigned int alu26 = (alu22?alu25:1u);\n  unsigned int alu27 = (alu23>>alu26);\n  unsigned int alu28 = (alu26+4294967295u);\n  bool alu29 = (alu28<32u);\n  unsigned int alu30 = (alu28&31u);\n  unsigned int alu31 = (alu29?(alu23>>alu30):0u);\n  unsigned int alu32 = (alu29?(1u<<alu30):0u);\n  unsigned int alu33 = (alu20>>20u);\n  unsigned int alu34 = ((alu33+((alu20>>19u)&1u&(((unsigned int)(((cast5&524287u)!=0u)))|(alu33&1u)))+4294966336u)^4294967295u);\n  unsigned int alu35 = ((alu34<4294967169u)?4294967169u:alu34);\n  unsigned int alu36 = (alu22?(alu27+(alu31&1u&(((unsigned int)(((alu23&(alu32+4294967295u))!=0u)))|(alu27&1u)))):(alu35^4294967295u));\n  unsigned int alu37 = ((alu20==2139095040u)?126u:alu36);\n  unsigned int alu38 = ((2139095040u<alu20)?127u:alu37);\n  unsigned char cast6 = ((unsigned char)((((cast5>>24u)&128u)|alu38)));\n  unsigned int cast7 = ((unsigned int)((cast6&((unsigned char)(127u)))));\n  unsigned int alu39 = (cast7<<20u);\n  unsigned int alu40 = ((cast7==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast7))))+4219469824u));\n  unsigned int alu41 = (((cast7>>3u)==0u)?alu40:(alu39+1006632960u));\n  unsigned int alu42 = ((cast7==127u)?(alu39|2139095040u):alu41);\n  unsigned int alu43 = ((((unsigned int)((cast6&((unsigned char)(128u)))))<<24u)|alu42);\n  unsigned int alu44 = (alu43&2147483647u);\n  unsigned int alu45 = ((alu43>>23u)&255u);\n  bool alu46 = (alu45<121u);\n  unsigned int alu47 = ((alu43&8388607u)|8388608u);\n  unsigned int alu48 = (141u-alu45);\n  unsigned int alu49 = ((alu48<25u)?alu48:25u);\n  unsigned int alu50 = (alu46?alu49:1u);\n  unsigned int alu51 = (alu47>>alu50);\n  unsigned int alu52 = (alu50+4294967295u);\n  bool alu53 = (alu52<32u);\n  unsigned int alu54 = (alu52&31u);\n  unsigned int alu55 = (alu53?(alu47>>alu54):0u);\n  unsigned int alu56 = (alu53?(1u<<alu54):0u);\n  unsigned int alu57 = (alu44>>20u);\n  unsigned int alu58 = ((alu57+((alu44>>19u)&1u&(((unsigned int)(((alu43&524287u)!=0u)))|(alu57&1u)))+4294966336u)^4294967295u);\n  unsigned int alu59 = ((alu58<4294967169u)?4294967169u:alu58);\n  unsigned int alu60 = (alu46?(alu51+(alu55&1u&(((unsigned int)(((alu47&(alu56+4294967295u))!=0u)))|(alu51&1u)))):(alu59^4294967295u));\n  unsigned int alu61 = ((alu44==2139095040u)?126u:alu60);\n  unsigned int alu62 = ((2139095040u<alu44)?127u:alu61);\n  unsigned int cast8 = __builtin_bit_cast(unsigned int, (float)((cast4.y*2.0f)));\n  unsigned int alu63 = (cast8&2147483647u);\n  unsigned int alu64 = ((cast8>>23u)&255u);\n  bool alu65 = (alu64<121u);\n  unsigned int alu66 = ((cast8&8388607u)|8388608u);\n  unsigned int alu67 = (141u-alu64);\n  unsigned int alu68 = ((alu67<25u)?alu67:25u);\n  unsigned int alu69 = (alu65?alu68:1u);\n  unsigned int alu70 = (alu66>>alu69);\n  unsigned int alu71 = (alu69+4294967295u);\n  bool alu72 = (alu71<32u);\n  unsigned int alu73 = (alu71&31u);\n  unsigned int alu74 = (alu72?(alu66>>alu73):0u);\n  unsigned int alu75 = (alu72?(1u<<alu73):0u);\n  unsigned int alu76 = (alu63>>20u);\n  unsigned int alu77 = ((alu76+((alu63>>19u)&1u&(((unsigned int)(((cast8&524287u)!=0u)))|(alu76&1u)))+4294966336u)^4294967295u);\n  unsigned int alu78 = ((alu77<4294967169u)?4294967169u:alu77);\n  unsigned int alu79 = (alu65?(alu70+(alu74&1u&(((unsigned int)(((alu66&(alu75+4294967295u))!=0u)))|(alu70&1u)))):(alu78^4294967295u));\n  unsigned int alu80 = ((alu63==2139095040u)?126u:alu79);\n  unsigned int alu81 = ((2139095040u<alu63)?127u:alu80);\n  unsigned char cast9 = ((unsigned char)((((cast8>>24u)&128u)|alu81)));\n  unsigned int cast10 = ((unsigned int)((cast9&((unsigned char)(127u)))));\n  unsigned int alu82 = (cast10<<20u);\n  unsigned int alu83 = ((cast10==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast10))))+4219469824u));\n  unsigned int alu84 = (((cast10>>3u)==0u)?alu83:(alu82+1006632960u));\n  unsigned int alu85 = ((cast10==127u)?(alu82|2139095040u):alu84);\n  unsigned int alu86 = ((((unsigned int)((cast9&((unsigned char)(128u)))))<<24u)|alu85);\n  unsigned int alu87 = (alu86&2147483647u);\n  unsigned int alu88 = ((alu86>>23u)&255u);\n  bool alu89 = (alu88<121u);\n  unsigned int alu90 = ((alu86&8388607u)|8388608u);\n  unsigned int alu91 = (141u-alu88);\n  unsigned int alu92 = ((alu91<25u)?alu91:25u);\n  unsigned int alu93 = (alu89?alu92:1u);\n  unsigned int alu94 = (alu90>>alu93);\n  unsigned int alu95 = (alu93+4294967295u);\n  bool alu96 = (alu95<32u);\n  unsigned int alu97 = (alu95&31u);\n  unsigned int alu98 = (alu96?(alu90>>alu97):0u);\n  unsigned int alu99 = (alu96?(1u<<alu97):0u);\n  unsigned int alu100 = (alu87>>20u);\n  unsigned int alu101 = ((alu100+((alu87>>19u)&1u&(((unsigned int)(((alu86&524287u)!=0u)))|(alu100&1u)))+4294966336u)^4294967295u);\n  unsigned int alu102 = ((alu101<4294967169u)?4294967169u:alu101);\n  unsigned int alu103 = (alu89?(alu94+(alu98&1u&(((unsigned int)(((alu90&(alu99+4294967295u))!=0u)))|(alu94&1u)))):(alu102^4294967295u));\n  unsigned int alu104 = ((alu87==2139095040u)?126u:alu103);\n  unsigned int alu105 = ((2139095040u<alu87)?127u:alu104);\n  unsigned int cast11 = __builtin_bit_cast(unsigned int, (float)((cast4.z*2.0f)));\n  unsigned int alu106 = (cast11&2147483647u);\n  unsigned int alu107 = ((cast11>>23u)&255u);\n  bool alu108 = (alu107<121u);\n  unsigned int alu109 = ((cast11&8388607u)|8388608u);\n  unsigned int alu110 = (141u-alu107);\n  unsigned int alu111 = ((alu110<25u)?alu110:25u);\n  unsigned int alu112 = (alu108?alu111:1u);\n  unsigned int alu113 = (alu109>>alu112);\n  unsigned int alu114 = (alu112+4294967295u);\n  bool alu115 = (alu114<32u);\n  unsigned int alu116 = (alu114&31u);\n  unsigned int alu117 = (alu115?(alu109>>alu116):0u);\n  unsigned int alu118 = (alu115?(1u<<alu116):0u);\n  unsigned int alu119 = (alu106>>20u);\n  unsigned int alu120 = ((alu119+((alu106>>19u)&1u&(((unsigned int)(((cast11&524287u)!=0u)))|(alu119&1u)))+4294966336u)^4294967295u);\n  unsigned int alu121 = ((alu120<4294967169u)?4294967169u:alu120);\n  unsigned int alu122 = (alu108?(alu113+(alu117&1u&(((unsigned int)(((alu109&(alu118+4294967295u))!=0u)))|(alu113&1u)))):(alu121^4294967295u));\n  unsigned int alu123 = ((alu106==2139095040u)?126u:alu122);\n  unsigned int alu124 = ((2139095040u<alu106)?127u:alu123);\n  unsigned char cast12 = ((unsigned char)((((cast11>>24u)&128u)|alu124)));\n  unsigned int cast13 = ((unsigned int)((cast12&((unsigned char)(127u)))));\n  unsigned int alu125 = (cast13<<20u);\n  unsigned int alu126 = ((cast13==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast13))))+4219469824u));\n  unsigned int alu127 = (((cast13>>3u)==0u)?alu126:(alu125+1006632960u));\n  unsigned int alu128 = ((cast13==127u)?(alu125|2139095040u):alu127);\n  unsigned int alu129 = ((((unsigned int)((cast12&((unsigned char)(128u)))))<<24u)|alu128);\n  unsigned int alu130 = (alu129&2147483647u);\n  unsigned int alu131 = ((alu129>>23u)&255u);\n  bool alu132 = (alu131<121u);\n  unsigned int alu133 = ((alu129&8388607u)|8388608u);\n  unsigned int alu134 = (141u-alu131);\n  unsigned int alu135 = ((alu134<25u)?alu134:25u);\n  unsigned int alu136 = (alu132?alu135:1u);\n  unsigned int alu137 = (alu133>>alu136);\n  unsigned int alu138 = (alu136+4294967295u);\n  bool alu139 = (alu138<32u);\n  unsigned int alu140 = (alu138&31u);\n  unsigned int alu141 = (alu139?(alu133>>alu140):0u);\n  unsigned int alu142 = (alu139?(1u<<alu140):0u);\n  unsigned int alu143 = (alu130>>20u);\n  unsigned int alu144 = ((alu143+((alu130>>19u)&1u&(((unsigned int)(((alu129&524287u)!=0u)))|(alu143&1u)))+4294966336u)^4294967295u);\n  unsigned int alu145 = ((alu144<4294967169u)?4294967169u:alu144);\n  unsigned int alu146 = (alu132?(alu137+(alu141&1u&(((unsigned int)(((alu133&(alu142+4294967295u))!=0u)))|(alu137&1u)))):(alu145^4294967295u));\n  unsigned int alu147 = ((alu130==2139095040u)?126u:alu146);\n  unsigned int alu148 = ((2139095040u<alu130)?127u:alu147);\n  unsigned int cast14 = __builtin_bit_cast(unsigned int, (float)((cast4.w*2.0f)));\n  unsigned int alu149 = (cast14&2147483647u);\n  unsigned int alu150 = ((cast14>>23u)&255u);\n  bool alu151 = (alu150<121u);\n  unsigned int alu152 = ((cast14&8388607u)|8388608u);\n  unsigned int alu153 = (141u-alu150);\n  unsigned int alu154 = ((alu153<25u)?alu153:25u);\n  unsigned int alu155 = (alu151?alu154:1u);\n  unsigned int alu156 = (alu152>>alu155);\n  unsigned int alu157 = (alu155+4294967295u);\n  bool alu158 = (alu157<32u);\n  unsigned int alu159 = (alu157&31u);\n  unsigned int alu160 = (alu158?(alu152>>alu159):0u);\n  unsigned int alu161 = (alu158?(1u<<alu159):0u);\n  unsigned int alu162 = (alu149>>20u);\n  unsigned int alu163 = ((alu162+((alu149>>19u)&1u&(((unsigned int)(((cast14&524287u)!=0u)))|(alu162&1u)))+4294966336u)^4294967295u);\n  unsigned int alu164 = ((alu163<4294967169u)?4294967169u:alu163);\n  unsigned int alu165 = (alu151?(alu156+(alu160&1u&(((unsigned int)(((alu152&(alu161+4294967295u))!=0u)))|(alu156&1u)))):(alu164^4294967295u));\n  unsigned int alu166 = ((alu149==2139095040u)?126u:alu165);\n  unsigned int alu167 = ((2139095040u<alu149)?127u:alu166);\n  unsigned char cast15 = ((unsigned char)((((cast14>>24u)&128u)|alu167)));\n  unsigned int cast16 = ((unsigned int)((cast15&((unsigned char)(127u)))));\n  unsigned int alu168 = (cast16<<20u);\n  unsigned int alu169 = ((cast16==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast16))))+4219469824u));\n  unsigned int alu170 = (((cast16>>3u)==0u)?alu169:(alu168+1006632960u));\n  unsigned int alu171 = ((cast16==127u)?(alu168|2139095040u):alu170);\n  unsigned int alu172 = ((((unsigned int)((cast15&((unsigned char)(128u)))))<<24u)|alu171);\n  unsigned int alu173 = (alu172&2147483647u);\n  unsigned int alu174 = ((alu172>>23u)&255u);\n  bool alu175 = (alu174<121u);\n  unsigned int alu176 = ((alu172&8388607u)|8388608u);\n  unsigned int alu177 = (141u-alu174);\n  unsigned int alu178 = ((alu177<25u)?alu177:25u);\n  unsigned int alu179 = (alu175?alu178:1u);\n  unsigned int alu180 = (alu176>>alu179);\n  unsigned int alu181 = (alu179+4294967295u);\n  bool alu182 = (alu181<32u);\n  unsigned int alu183 = (alu181&31u);\n  unsigned int alu184 = (alu182?(alu176>>alu183):0u);\n  unsigned int alu185 = (alu182?(1u<<alu183):0u);\n  unsigned int alu186 = (alu173>>20u);\n  unsigned int alu187 = ((alu186+((alu173>>19u)&1u&(((unsigned int)(((alu172&524287u)!=0u)))|(alu186&1u)))+4294966336u)^4294967295u);\n  unsigned int alu188 = ((alu187<4294967169u)?4294967169u:alu187);\n  unsigned int alu189 = (alu175?(alu180+(alu184&1u&(((unsigned int)(((alu176&(alu185+4294967295u))!=0u)))|(alu180&1u)))):(alu188^4294967295u));\n  unsigned int alu190 = ((alu173==2139095040u)?126u:alu189);\n  unsigned int alu191 = ((2139095040u<alu173)?127u:alu190);\n  *(data0_16+alu0) = ((unsigned char)((((alu43>>24u)&128u)|alu62)));\n  *(data0_16+alu1) = ((unsigned char)((((alu86>>24u)&128u)|alu105)));\n  *(data0_16+alu2) = ((unsigned char)((((alu129>>24u)&128u)|alu148)));\n  *(data0_16+alu3) = ((unsigned char)((((alu172>>24u)&128u)|alu191)));\n}"
671 Ops.PROGRAM dtypes.void [668, 669, 670] ProgramInfo(local_size=(4, 1, 1), params=(%2, %10), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
672 Ops.SINK dtypes.void [667, 671]

