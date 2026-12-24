# tolk D126 D141 D151 D342 golden=e8f0d9e311252ab120fc23fc3dfd83d8
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CONST dtypes.weakint [] 4
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.SHRINK dtypes.f32 [1, 3, 5]
7 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
8 Ops.SHRINK dtypes.f32 [7, 3, 5]
9 Ops.LOAD dtypes.f32 [8]
10 Ops.INDEX dtypes.f32 [9, 3]
11 Ops.CONST dtypes.weakint [] 1
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.INDEX dtypes.f32 [9, 12]
14 Ops.CONST dtypes.weakint [] 2
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.INDEX dtypes.f32 [9, 15]
17 Ops.CONST dtypes.weakint [] 3
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [9, 18]
20 Ops.SHRINK dtypes.f32 [7, 5, 5]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.INDEX dtypes.f32 [21, 3]
23 Ops.INDEX dtypes.f32 [21, 12]
24 Ops.INDEX dtypes.f32 [21, 15]
25 Ops.INDEX dtypes.f32 [21, 18]
26 Ops.CONST dtypes.weakint [] 8
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHRINK dtypes.f32 [7, 27, 5]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [29, 3]
31 Ops.INDEX dtypes.f32 [29, 12]
32 Ops.INDEX dtypes.f32 [29, 15]
33 Ops.INDEX dtypes.f32 [29, 18]
34 Ops.CONST dtypes.weakint [] 12
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.SHRINK dtypes.f32 [7, 35, 5]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.INDEX dtypes.f32 [37, 3]
39 Ops.INDEX dtypes.f32 [37, 12]
40 Ops.INDEX dtypes.f32 [37, 15]
41 Ops.INDEX dtypes.f32 [37, 18]
42 Ops.STACK dtypes.f32 [10, 13, 16, 19, 22, 23, 24, 25, 30, 31, 32, 33, 38, 39, 40, 41]
43 Ops.CONST dtypes.weakfloat [] 0.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.CMPEQ dtypes.bool [42, 44]
46 Ops.CONST dtypes.weakfloat [] 1.0
47 Ops.CAST dtypes.f32 [46] dtypes.f32
48 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
49 Ops.SHRINK dtypes.f32 [48, 3, 5]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.INDEX dtypes.f32 [50, 3]
52 Ops.INDEX dtypes.f32 [50, 12]
53 Ops.INDEX dtypes.f32 [50, 15]
54 Ops.INDEX dtypes.f32 [50, 18]
55 Ops.SHRINK dtypes.f32 [48, 5, 5]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.INDEX dtypes.f32 [56, 3]
58 Ops.INDEX dtypes.f32 [56, 12]
59 Ops.INDEX dtypes.f32 [56, 15]
60 Ops.INDEX dtypes.f32 [56, 18]
61 Ops.SHRINK dtypes.f32 [48, 27, 5]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 3]
64 Ops.INDEX dtypes.f32 [62, 12]
65 Ops.INDEX dtypes.f32 [62, 15]
66 Ops.INDEX dtypes.f32 [62, 18]
67 Ops.SHRINK dtypes.f32 [48, 35, 5]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.INDEX dtypes.f32 [68, 12]
71 Ops.INDEX dtypes.f32 [68, 15]
72 Ops.INDEX dtypes.f32 [68, 18]
73 Ops.STACK dtypes.f32 [51, 52, 53, 54, 57, 58, 59, 60, 63, 64, 65, 66, 69, 70, 71, 72]
74 Ops.CMPLT dtypes.bool [73, 44]
75 Ops.CAST dtypes.i32 [42] dtypes.i32
76 Ops.CAST dtypes.f32 [75] dtypes.f32
77 Ops.CMPEQ dtypes.bool [42, 76]
78 Ops.CMPLT dtypes.bool [42, 44]
79 Ops.NEG dtypes.f32 [42]
80 Ops.WHERE dtypes.f32 [78, 79, 42]
81 Ops.CAST dtypes.i32 [80] dtypes.i32
82 Ops.AND dtypes.i32 [81, 12]
83 Ops.CMPEQ dtypes.bool [82, 3]
84 Ops.NEG dtypes.f32 [73]
85 Ops.WHERE dtypes.f32 [74, 84, 73]
86 Ops.CMPNE dtypes.bool [85, 85]
87 Ops.CONST dtypes.weakfloat [] nan
88 Ops.CAST dtypes.f32 [87] dtypes.f32
89 Ops.CONST dtypes.weakfloat [] -0.0
90 Ops.CAST dtypes.f32 [89] dtypes.f32
91 Ops.CMPLT dtypes.bool [85, 90]
92 Ops.FDIV dtypes.f32 [47, 85]
93 Ops.CONST dtypes.weakfloat [] -inf
94 Ops.CAST dtypes.f32 [93] dtypes.f32
95 Ops.CMPNE dtypes.bool [92, 94]
96 Ops.CMPNE dtypes.bool [85, 44]
97 Ops.CONST dtypes.weakfloat [] inf
98 Ops.CAST dtypes.f32 [97] dtypes.f32
99 Ops.CMPNE dtypes.bool [85, 98]
100 Ops.CONST dtypes.weakfloat [] 1.1754943508222875e-38
101 Ops.CAST dtypes.f32 [100] dtypes.f32
102 Ops.CMPLT dtypes.bool [85, 101]
103 Ops.CONST dtypes.weakfloat [] 1.8446744073709552e+19
104 Ops.CAST dtypes.f32 [103] dtypes.f32
105 Ops.MUL dtypes.f32 [85, 104]
106 Ops.WHERE dtypes.f32 [102, 105, 85]
107 Ops.BITCAST dtypes.i32 [106] dtypes.i32
108 Ops.CAST dtypes.u32 [107] dtypes.u32
109 Ops.CONST dtypes.weakfloat [] 1.4142135381698608
110 Ops.CAST dtypes.f32 [109] dtypes.f32
111 Ops.MUL dtypes.f32 [106, 110]
112 Ops.BITCAST dtypes.i32 [111] dtypes.i32
113 Ops.CONST dtypes.weakint [] 23
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.SHR dtypes.i32 [112, 114]
116 Ops.CONST dtypes.weakint [] 255
117 Ops.CAST dtypes.i32 [116] dtypes.i32
118 Ops.AND dtypes.i32 [115, 117]
119 Ops.CONST dtypes.weakint [] -127
120 Ops.CAST dtypes.i32 [119] dtypes.i32
121 Ops.ADD dtypes.i32 [118, 120]
122 Ops.CAST dtypes.f32 [121] dtypes.f32
123 Ops.NEG dtypes.f32 [122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.CAST dtypes.u32 [124] dtypes.u32
126 Ops.CAST dtypes.u32 [113] dtypes.u32
127 Ops.SHL dtypes.u32 [125, 126]
128 Ops.CAST dtypes.i32 [127] dtypes.i32
129 Ops.CAST dtypes.u32 [128] dtypes.u32
130 Ops.ADD dtypes.u32 [108, 129]
131 Ops.CAST dtypes.i32 [130] dtypes.i32
132 Ops.BITCAST dtypes.f32 [131] dtypes.f32
133 Ops.CONST dtypes.weakfloat [] -1.0
134 Ops.CAST dtypes.f32 [133] dtypes.f32
135 Ops.ADD dtypes.f32 [132, 134]
136 Ops.CONST dtypes.weakfloat [] 0.5
137 Ops.CAST dtypes.f32 [136] dtypes.f32
138 Ops.MUL dtypes.f32 [137, 135]
139 Ops.MUL dtypes.f32 [138, 135]
140 Ops.SUB dtypes.f32 [135, 139]
141 Ops.BITCAST dtypes.u32 [140] dtypes.u32
142 Ops.CONST dtypes.weakint [] 4294963200
143 Ops.CAST dtypes.u32 [142] dtypes.u32
144 Ops.AND dtypes.u32 [141, 143]
145 Ops.BITCAST dtypes.f32 [144] dtypes.f32
146 Ops.SUB dtypes.f32 [135, 145]
147 Ops.SUB dtypes.f32 [146, 139]
148 Ops.CONST dtypes.weakfloat [] 2.0
149 Ops.CAST dtypes.f32 [148] dtypes.f32
150 Ops.ADD dtypes.f32 [149, 135]
151 Ops.FDIV dtypes.f32 [47, 150]
152 Ops.MUL dtypes.f32 [135, 151]
153 Ops.MUL dtypes.f32 [152, 152]
154 Ops.CONST dtypes.weakfloat [] 0.24279078841209412
155 Ops.CAST dtypes.f32 [154] dtypes.f32
156 Ops.MUL dtypes.f32 [155, 153]
157 Ops.CONST dtypes.weakfloat [] 0.2849878668785095
158 Ops.CAST dtypes.f32 [157] dtypes.f32
159 Ops.ADD dtypes.f32 [156, 158]
160 Ops.MUL dtypes.f32 [159, 153]
161 Ops.CONST dtypes.weakfloat [] 0.40000972151756287
162 Ops.CAST dtypes.f32 [161] dtypes.f32
163 Ops.ADD dtypes.f32 [160, 162]
164 Ops.MUL dtypes.f32 [163, 153]
165 Ops.CONST dtypes.weakfloat [] 0.6666666269302368
166 Ops.CAST dtypes.f32 [165] dtypes.f32
167 Ops.ADD dtypes.f32 [164, 166]
168 Ops.MUL dtypes.f32 [153, 167]
169 Ops.ADD dtypes.f32 [139, 168]
170 Ops.MUL dtypes.f32 [152, 169]
171 Ops.ADD dtypes.f32 [147, 170]
172 Ops.ADD dtypes.f32 [171, 145]
173 Ops.CONST dtypes.weakfloat [] -0.00017605285393074155
174 Ops.CAST dtypes.f32 [173] dtypes.f32
175 Ops.MUL dtypes.f32 [172, 174]
176 Ops.CONST dtypes.weakfloat [] 1.44287109375
177 Ops.CAST dtypes.f32 [176] dtypes.f32
178 Ops.MUL dtypes.f32 [171, 177]
179 Ops.ADD dtypes.f32 [175, 178]
180 Ops.CONST dtypes.weakfloat [] -64.0
181 Ops.CAST dtypes.f32 [180] dtypes.f32
182 Ops.ADD dtypes.f32 [122, 181]
183 Ops.WHERE dtypes.f32 [102, 182, 122]
184 Ops.MUL dtypes.f32 [145, 177]
185 Ops.ADD dtypes.f32 [183, 184]
186 Ops.SUB dtypes.f32 [183, 185]
187 Ops.ADD dtypes.f32 [186, 184]
188 Ops.ADD dtypes.f32 [179, 187]
189 Ops.ADD dtypes.f32 [188, 185]
190 Ops.WHERE dtypes.f32 [99, 189, 98]
191 Ops.WHERE dtypes.f32 [96, 190, 94]
192 Ops.WHERE dtypes.f32 [95, 191, 94]
193 Ops.WHERE dtypes.f32 [91, 88, 192]
194 Ops.WHERE dtypes.f32 [86, 88, 193]
195 Ops.MUL dtypes.f32 [194, 42]
196 Ops.CMPNE dtypes.bool [195, 195]
197 Ops.CONST dtypes.weakfloat [] -150.0
198 Ops.CAST dtypes.f32 [197] dtypes.f32
199 Ops.CMPLT dtypes.bool [195, 198]
200 Ops.CONST dtypes.weakfloat [] 128.0
201 Ops.CAST dtypes.f32 [200] dtypes.f32
202 Ops.CMPLT dtypes.bool [195, 201]
203 Ops.CONST dtypes.bool [] False
204 Ops.CAST dtypes.bool [203] dtypes.bool
205 Ops.CMPEQ dtypes.bool [202, 204]
206 Ops.CONST dtypes.weakfloat [] 0.00015359208919107914
207 Ops.CAST dtypes.f32 [206] dtypes.f32
208 Ops.CMPNE dtypes.bool [195, 98]
209 Ops.CMPNE dtypes.bool [195, 94]
210 Ops.WHERE dtypes.f32 [209, 195, 44]
211 Ops.WHERE dtypes.f32 [196, 44, 210]
212 Ops.WHERE dtypes.f32 [208, 211, 44]
213 Ops.CMPLT dtypes.bool [212, 44]
214 Ops.CONST dtypes.weakfloat [] -0.5
215 Ops.CAST dtypes.f32 [214] dtypes.f32
216 Ops.WHERE dtypes.f32 [213, 215, 137]
217 Ops.ADD dtypes.f32 [212, 216]
218 Ops.CAST dtypes.i32 [217] dtypes.i32
219 Ops.CAST dtypes.f32 [218] dtypes.f32
220 Ops.SUB dtypes.f32 [212, 219]
221 Ops.CONST dtypes.weakfloat [] 0.0013392627006396651
222 Ops.CAST dtypes.f32 [221] dtypes.f32
223 Ops.MULACC dtypes.f32 [207, 220, 222]
224 Ops.CONST dtypes.weakfloat [] 0.009618384763598442
225 Ops.CAST dtypes.f32 [224] dtypes.f32
226 Ops.MULACC dtypes.f32 [223, 220, 225]
227 Ops.CONST dtypes.weakfloat [] 0.055503472685813904
228 Ops.CAST dtypes.f32 [227] dtypes.f32
229 Ops.MULACC dtypes.f32 [226, 220, 228]
230 Ops.CONST dtypes.weakfloat [] 0.24022644758224487
231 Ops.CAST dtypes.f32 [230] dtypes.f32
232 Ops.MULACC dtypes.f32 [229, 220, 231]
233 Ops.CONST dtypes.weakfloat [] 0.6931471824645996
234 Ops.CAST dtypes.f32 [233] dtypes.f32
235 Ops.MULACC dtypes.f32 [232, 220, 234]
236 Ops.MULACC dtypes.f32 [235, 220, 47]
237 Ops.SHR dtypes.i32 [218, 12]
238 Ops.CONST dtypes.weakint [] 127
239 Ops.CAST dtypes.i32 [238] dtypes.i32
240 Ops.ADD dtypes.i32 [237, 239]
241 Ops.CAST dtypes.u32 [240] dtypes.u32
242 Ops.SHL dtypes.u32 [241, 126]
243 Ops.CAST dtypes.i32 [242] dtypes.i32
244 Ops.BITCAST dtypes.f32 [243] dtypes.f32
245 Ops.MUL dtypes.f32 [236, 244]
246 Ops.CAST dtypes.u32 [218] dtypes.u32
247 Ops.CAST dtypes.u32 [237] dtypes.u32
248 Ops.SUB dtypes.u32 [246, 247]
249 Ops.CAST dtypes.i32 [248] dtypes.i32
250 Ops.CAST dtypes.u32 [249] dtypes.u32
251 Ops.CAST dtypes.u32 [238] dtypes.u32
252 Ops.ADD dtypes.u32 [250, 251]
253 Ops.CAST dtypes.i32 [252] dtypes.i32
254 Ops.CAST dtypes.u32 [253] dtypes.u32
255 Ops.SHL dtypes.u32 [254, 126]
256 Ops.CAST dtypes.i32 [255] dtypes.i32
257 Ops.BITCAST dtypes.f32 [256] dtypes.f32
258 Ops.MUL dtypes.f32 [245, 257]
259 Ops.WHERE dtypes.f32 [205, 98, 258]
260 Ops.WHERE dtypes.f32 [199, 44, 259]
261 Ops.WHERE dtypes.f32 [196, 88, 260]
262 Ops.NEG dtypes.f32 [261]
263 Ops.WHERE dtypes.f32 [83, 261, 262]
264 Ops.CMPEQ dtypes.bool [73, 94]
265 Ops.WHERE dtypes.f32 [264, 261, 88]
266 Ops.WHERE dtypes.f32 [77, 263, 265]
267 Ops.WHERE dtypes.f32 [74, 266, 261]
268 Ops.WHERE dtypes.f32 [45, 47, 267]
269 Ops.INDEX dtypes.f32 [268, 3]
270 Ops.INDEX dtypes.f32 [268, 12]
271 Ops.INDEX dtypes.f32 [268, 15]
272 Ops.INDEX dtypes.f32 [268, 18]
273 Ops.STACK dtypes.f32 [269, 270, 271, 272]
274 Ops.STORE dtypes.void [6, 273]
275 Ops.SHRINK dtypes.f32 [1, 5, 5]
276 Ops.INDEX dtypes.f32 [268, 5]
277 Ops.CONST dtypes.weakint [] 5
278 Ops.CAST dtypes.i32 [277] dtypes.i32
279 Ops.INDEX dtypes.f32 [268, 278]
280 Ops.CONST dtypes.weakint [] 6
281 Ops.CAST dtypes.i32 [280] dtypes.i32
282 Ops.INDEX dtypes.f32 [268, 281]
283 Ops.CONST dtypes.weakint [] 7
284 Ops.CAST dtypes.i32 [283] dtypes.i32
285 Ops.INDEX dtypes.f32 [268, 284]
286 Ops.STACK dtypes.f32 [276, 279, 282, 285]
287 Ops.STORE dtypes.void [275, 286]
288 Ops.SHRINK dtypes.f32 [1, 27, 5]
289 Ops.INDEX dtypes.f32 [268, 27]
290 Ops.CONST dtypes.weakint [] 9
291 Ops.CAST dtypes.i32 [290] dtypes.i32
292 Ops.INDEX dtypes.f32 [268, 291]
293 Ops.CONST dtypes.weakint [] 10
294 Ops.CAST dtypes.i32 [293] dtypes.i32
295 Ops.INDEX dtypes.f32 [268, 294]
296 Ops.CONST dtypes.weakint [] 11
297 Ops.CAST dtypes.i32 [296] dtypes.i32
298 Ops.INDEX dtypes.f32 [268, 297]
299 Ops.STACK dtypes.f32 [289, 292, 295, 298]
300 Ops.STORE dtypes.void [288, 299]
301 Ops.SHRINK dtypes.f32 [1, 35, 5]
302 Ops.INDEX dtypes.f32 [268, 35]
303 Ops.CONST dtypes.weakint [] 13
304 Ops.CAST dtypes.i32 [303] dtypes.i32
305 Ops.INDEX dtypes.f32 [268, 304]
306 Ops.CONST dtypes.weakint [] 14
307 Ops.CAST dtypes.i32 [306] dtypes.i32
308 Ops.INDEX dtypes.f32 [268, 307]
309 Ops.CONST dtypes.weakint [] 15
310 Ops.CAST dtypes.i32 [309] dtypes.i32
311 Ops.INDEX dtypes.f32 [268, 310]
312 Ops.STACK dtypes.f32 [302, 305, 308, 311]
313 Ops.STORE dtypes.void [301, 312]
314 Ops.SINK dtypes.void [274, 274, 274, 274, 287, 287, 287, 287, 300, 300, 300, 300, 313, 313, 313, 313] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True)
315 Ops.CONST dtypes.weakint [] 24
316 Ops.PARAM dtypes.u8 [315] ParamArg(slot=0, dtype=dtypes.u8, name="args")
317 Ops.BITCAST dtypes.u64 [316] dtypes.u64
318 Ops.INDEX dtypes.u64 [317, 3]
319 Ops.LOAD dtypes.u64 [318]
320 Ops.REFPARAM dtypes.f32 [0, 319] ParamArg(slot=0, dtype=dtypes.f32)
321 Ops.SHRINK dtypes.f32 [320, 3, 5]
322 Ops.INDEX dtypes.u64 [317, 15]
323 Ops.LOAD dtypes.u64 [322]
324 Ops.REFPARAM dtypes.f32 [0, 323] ParamArg(slot=2, dtype=dtypes.f32)
325 Ops.SHRINK dtypes.f32 [324, 3, 5]
326 Ops.LOAD dtypes.f32 [325]
327 Ops.INDEX dtypes.f32 [326, 3]
328 Ops.INDEX dtypes.f32 [326, 12]
329 Ops.INDEX dtypes.f32 [326, 15]
330 Ops.INDEX dtypes.f32 [326, 18]
331 Ops.SHRINK dtypes.f32 [324, 5, 5]
332 Ops.LOAD dtypes.f32 [331]
333 Ops.INDEX dtypes.f32 [332, 3]
334 Ops.INDEX dtypes.f32 [332, 12]
335 Ops.INDEX dtypes.f32 [332, 15]
336 Ops.INDEX dtypes.f32 [332, 18]
337 Ops.SHRINK dtypes.f32 [324, 27, 5]
338 Ops.LOAD dtypes.f32 [337]
339 Ops.INDEX dtypes.f32 [338, 3]
340 Ops.INDEX dtypes.f32 [338, 12]
341 Ops.INDEX dtypes.f32 [338, 15]
342 Ops.INDEX dtypes.f32 [338, 18]
343 Ops.SHRINK dtypes.f32 [324, 35, 5]
344 Ops.LOAD dtypes.f32 [343]
345 Ops.INDEX dtypes.f32 [344, 3]
346 Ops.INDEX dtypes.f32 [344, 12]
347 Ops.INDEX dtypes.f32 [344, 15]
348 Ops.INDEX dtypes.f32 [344, 18]
349 Ops.STACK dtypes.f32 [327, 328, 329, 330, 333, 334, 335, 336, 339, 340, 341, 342, 345, 346, 347, 348]
350 Ops.CMPEQ dtypes.bool [349, 44]
351 Ops.INDEX dtypes.u64 [317, 12]
352 Ops.LOAD dtypes.u64 [351]
353 Ops.REFPARAM dtypes.f32 [0, 352] ParamArg(slot=1, dtype=dtypes.f32)
354 Ops.SHRINK dtypes.f32 [353, 3, 5]
355 Ops.LOAD dtypes.f32 [354]
356 Ops.INDEX dtypes.f32 [355, 3]
357 Ops.INDEX dtypes.f32 [355, 12]
358 Ops.INDEX dtypes.f32 [355, 15]
359 Ops.INDEX dtypes.f32 [355, 18]
360 Ops.SHRINK dtypes.f32 [353, 5, 5]
361 Ops.LOAD dtypes.f32 [360]
362 Ops.INDEX dtypes.f32 [361, 3]
363 Ops.INDEX dtypes.f32 [361, 12]
364 Ops.INDEX dtypes.f32 [361, 15]
365 Ops.INDEX dtypes.f32 [361, 18]
366 Ops.SHRINK dtypes.f32 [353, 27, 5]
367 Ops.LOAD dtypes.f32 [366]
368 Ops.INDEX dtypes.f32 [367, 3]
369 Ops.INDEX dtypes.f32 [367, 12]
370 Ops.INDEX dtypes.f32 [367, 15]
371 Ops.INDEX dtypes.f32 [367, 18]
372 Ops.SHRINK dtypes.f32 [353, 35, 5]
373 Ops.LOAD dtypes.f32 [372]
374 Ops.INDEX dtypes.f32 [373, 3]
375 Ops.INDEX dtypes.f32 [373, 12]
376 Ops.INDEX dtypes.f32 [373, 15]
377 Ops.INDEX dtypes.f32 [373, 18]
378 Ops.STACK dtypes.f32 [356, 357, 358, 359, 362, 363, 364, 365, 368, 369, 370, 371, 374, 375, 376, 377]
379 Ops.CMPLT dtypes.bool [378, 44]
380 Ops.CAST dtypes.i32 [349] dtypes.i32
381 Ops.CAST dtypes.f32 [380] dtypes.f32
382 Ops.CMPEQ dtypes.bool [349, 381]
383 Ops.CMPLT dtypes.bool [349, 44]
384 Ops.NEG dtypes.f32 [349]
385 Ops.WHERE dtypes.f32 [383, 384, 349]
386 Ops.CAST dtypes.i32 [385] dtypes.i32
387 Ops.AND dtypes.i32 [386, 12]
388 Ops.CMPEQ dtypes.bool [387, 3]
389 Ops.NEG dtypes.f32 [378]
390 Ops.WHERE dtypes.f32 [379, 389, 378]
391 Ops.CMPNE dtypes.bool [390, 390]
392 Ops.CMPLT dtypes.bool [390, 90]
393 Ops.FDIV dtypes.f32 [47, 390]
394 Ops.CMPNE dtypes.bool [393, 94]
395 Ops.CMPNE dtypes.bool [390, 44]
396 Ops.CMPNE dtypes.bool [390, 98]
397 Ops.CMPLT dtypes.bool [390, 101]
398 Ops.MUL dtypes.f32 [390, 104]
399 Ops.WHERE dtypes.f32 [397, 398, 390]
400 Ops.BITCAST dtypes.i32 [399] dtypes.i32
401 Ops.CAST dtypes.u32 [400] dtypes.u32
402 Ops.MUL dtypes.f32 [399, 110]
403 Ops.BITCAST dtypes.i32 [402] dtypes.i32
404 Ops.SHR dtypes.i32 [403, 114]
405 Ops.AND dtypes.i32 [404, 117]
406 Ops.ADD dtypes.i32 [405, 120]
407 Ops.CAST dtypes.f32 [406] dtypes.f32
408 Ops.NEG dtypes.f32 [407]
409 Ops.CAST dtypes.i32 [408] dtypes.i32
410 Ops.CAST dtypes.u32 [409] dtypes.u32
411 Ops.SHL dtypes.u32 [410, 126]
412 Ops.CAST dtypes.i32 [411] dtypes.i32
413 Ops.CAST dtypes.u32 [412] dtypes.u32
414 Ops.ADD dtypes.u32 [401, 413]
415 Ops.CAST dtypes.i32 [414] dtypes.i32
416 Ops.BITCAST dtypes.f32 [415] dtypes.f32
417 Ops.ADD dtypes.f32 [416, 134]
418 Ops.MUL dtypes.f32 [137, 417]
419 Ops.MUL dtypes.f32 [418, 417]
420 Ops.SUB dtypes.f32 [417, 419]
421 Ops.BITCAST dtypes.u32 [420] dtypes.u32
422 Ops.AND dtypes.u32 [421, 143]
423 Ops.BITCAST dtypes.f32 [422] dtypes.f32
424 Ops.SUB dtypes.f32 [417, 423]
425 Ops.SUB dtypes.f32 [424, 419]
426 Ops.ADD dtypes.f32 [149, 417]
427 Ops.FDIV dtypes.f32 [47, 426]
428 Ops.MUL dtypes.f32 [417, 427]
429 Ops.MUL dtypes.f32 [428, 428]
430 Ops.MUL dtypes.f32 [155, 429]
431 Ops.ADD dtypes.f32 [430, 158]
432 Ops.MUL dtypes.f32 [431, 429]
433 Ops.ADD dtypes.f32 [432, 162]
434 Ops.MUL dtypes.f32 [433, 429]
435 Ops.ADD dtypes.f32 [434, 166]
436 Ops.MUL dtypes.f32 [429, 435]
437 Ops.ADD dtypes.f32 [419, 436]
438 Ops.MUL dtypes.f32 [428, 437]
439 Ops.ADD dtypes.f32 [425, 438]
440 Ops.ADD dtypes.f32 [439, 423]
441 Ops.MUL dtypes.f32 [440, 174]
442 Ops.MUL dtypes.f32 [439, 177]
443 Ops.ADD dtypes.f32 [441, 442]
444 Ops.ADD dtypes.f32 [407, 181]
445 Ops.WHERE dtypes.f32 [397, 444, 407]
446 Ops.MUL dtypes.f32 [423, 177]
447 Ops.ADD dtypes.f32 [445, 446]
448 Ops.SUB dtypes.f32 [445, 447]
449 Ops.ADD dtypes.f32 [448, 446]
450 Ops.ADD dtypes.f32 [443, 449]
451 Ops.ADD dtypes.f32 [450, 447]
452 Ops.WHERE dtypes.f32 [396, 451, 98]
453 Ops.WHERE dtypes.f32 [395, 452, 94]
454 Ops.WHERE dtypes.f32 [394, 453, 94]
455 Ops.WHERE dtypes.f32 [392, 88, 454]
456 Ops.WHERE dtypes.f32 [391, 88, 455]
457 Ops.MUL dtypes.f32 [456, 349]
458 Ops.CMPNE dtypes.bool [457, 457]
459 Ops.CMPLT dtypes.bool [457, 198]
460 Ops.CMPLT dtypes.bool [457, 201]
461 Ops.CMPEQ dtypes.bool [460, 204]
462 Ops.CMPNE dtypes.bool [457, 98]
463 Ops.CMPNE dtypes.bool [457, 94]
464 Ops.WHERE dtypes.f32 [463, 457, 44]
465 Ops.WHERE dtypes.f32 [458, 44, 464]
466 Ops.WHERE dtypes.f32 [462, 465, 44]
467 Ops.CMPLT dtypes.bool [466, 44]
468 Ops.WHERE dtypes.f32 [467, 215, 137]
469 Ops.ADD dtypes.f32 [466, 468]
470 Ops.CAST dtypes.i32 [469] dtypes.i32
471 Ops.CAST dtypes.f32 [470] dtypes.f32
472 Ops.SUB dtypes.f32 [466, 471]
473 Ops.MULACC dtypes.f32 [207, 472, 222]
474 Ops.MULACC dtypes.f32 [473, 472, 225]
475 Ops.MULACC dtypes.f32 [474, 472, 228]
476 Ops.MULACC dtypes.f32 [475, 472, 231]
477 Ops.MULACC dtypes.f32 [476, 472, 234]
478 Ops.MULACC dtypes.f32 [477, 472, 47]
479 Ops.SHR dtypes.i32 [470, 12]
480 Ops.ADD dtypes.i32 [479, 239]
481 Ops.CAST dtypes.u32 [480] dtypes.u32
482 Ops.SHL dtypes.u32 [481, 126]
483 Ops.CAST dtypes.i32 [482] dtypes.i32
484 Ops.BITCAST dtypes.f32 [483] dtypes.f32
485 Ops.MUL dtypes.f32 [478, 484]
486 Ops.CAST dtypes.u32 [470] dtypes.u32
487 Ops.CAST dtypes.u32 [479] dtypes.u32
488 Ops.SUB dtypes.u32 [486, 487]
489 Ops.CAST dtypes.i32 [488] dtypes.i32
490 Ops.CAST dtypes.u32 [489] dtypes.u32
491 Ops.ADD dtypes.u32 [490, 251]
492 Ops.CAST dtypes.i32 [491] dtypes.i32
493 Ops.CAST dtypes.u32 [492] dtypes.u32
494 Ops.SHL dtypes.u32 [493, 126]
495 Ops.CAST dtypes.i32 [494] dtypes.i32
496 Ops.BITCAST dtypes.f32 [495] dtypes.f32
497 Ops.MUL dtypes.f32 [485, 496]
498 Ops.WHERE dtypes.f32 [461, 98, 497]
499 Ops.WHERE dtypes.f32 [459, 44, 498]
500 Ops.WHERE dtypes.f32 [458, 88, 499]
501 Ops.NEG dtypes.f32 [500]
502 Ops.WHERE dtypes.f32 [388, 500, 501]
503 Ops.CMPEQ dtypes.bool [378, 94]
504 Ops.WHERE dtypes.f32 [503, 500, 88]
505 Ops.WHERE dtypes.f32 [382, 502, 504]
506 Ops.WHERE dtypes.f32 [379, 505, 500]
507 Ops.WHERE dtypes.f32 [350, 47, 506]
508 Ops.INDEX dtypes.f32 [507, 3]
509 Ops.INDEX dtypes.f32 [507, 12]
510 Ops.INDEX dtypes.f32 [507, 15]
511 Ops.INDEX dtypes.f32 [507, 18]
512 Ops.STACK dtypes.f32 [508, 509, 510, 511]
513 Ops.STORE dtypes.void [321, 512]
514 Ops.SHRINK dtypes.f32 [320, 5, 5]
515 Ops.INDEX dtypes.f32 [507, 5]
516 Ops.INDEX dtypes.f32 [507, 278]
517 Ops.INDEX dtypes.f32 [507, 281]
518 Ops.INDEX dtypes.f32 [507, 284]
519 Ops.STACK dtypes.f32 [515, 516, 517, 518]
520 Ops.STORE dtypes.void [514, 519]
521 Ops.SHRINK dtypes.f32 [320, 27, 5]
522 Ops.INDEX dtypes.f32 [507, 27]
523 Ops.INDEX dtypes.f32 [507, 291]
524 Ops.INDEX dtypes.f32 [507, 294]
525 Ops.INDEX dtypes.f32 [507, 297]
526 Ops.STACK dtypes.f32 [522, 523, 524, 525]
527 Ops.STORE dtypes.void [521, 526]
528 Ops.SHRINK dtypes.f32 [320, 35, 5]
529 Ops.INDEX dtypes.f32 [507, 35]
530 Ops.INDEX dtypes.f32 [507, 304]
531 Ops.INDEX dtypes.f32 [507, 307]
532 Ops.INDEX dtypes.f32 [507, 310]
533 Ops.STACK dtypes.f32 [529, 530, 531, 532]
534 Ops.STORE dtypes.void [528, 533]
535 Ops.SINK dtypes.void [513, 513, 513, 513, 520, 520, 520, 520, 527, 527, 527, 527, 534, 534, 534, 534] KernelInfo(name="E_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=1728, lds=192, mem=192), optimized=True)
536 Ops.LINEAR dtypes.void [315, 316, 317, 2, 3, 318, 319, 14, 15, 322, 323, 0, 4, 5, 324, 325, 326, 331, 332, 26, 27, 337, 338, 34, 35, 343, 344, 11, 12, 351, 352, 353, 354, 355, 360, 361, 366, 367, 372, 373, 320, 321, 327, 328, 329, 17, 18, 330, 333, 334, 335, 336, 339, 340, 341, 342, 345, 346, 347, 348, 349, 43, 44, 350, 46, 47, 356, 357, 358, 359, 362, 363, 364, 365, 368, 369, 370, 371, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 87, 88, 89, 90, 392, 393, 93, 94, 394, 395, 97, 98, 396, 100, 101, 397, 103, 104, 398, 399, 400, 401, 109, 110, 402, 403, 113, 114, 404, 116, 117, 405, 119, 120, 406, 407, 408, 409, 410, 126, 411, 412, 413, 414, 415, 416, 133, 134, 417, 136, 137, 418, 419, 420, 421, 142, 143, 422, 423, 424, 425, 148, 149, 426, 427, 428, 429, 154, 155, 430, 157, 158, 431, 432, 161, 162, 433, 434, 165, 166, 435, 436, 437, 438, 439, 440, 173, 174, 441, 176, 177, 442, 443, 180, 181, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 197, 198, 459, 200, 201, 460, 203, 204, 461, 206, 207, 462, 463, 464, 465, 466, 467, 214, 215, 468, 469, 470, 471, 472, 221, 222, 473, 224, 225, 474, 227, 228, 475, 230, 231, 476, 233, 234, 477, 478, 479, 238, 239, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 251, 491, 492, 493, 494, 495, 496, 497, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 514, 515, 277, 278, 516, 280, 281, 517, 283, 284, 518, 519, 521, 522, 290, 291, 523, 293, 294, 524, 296, 297, 525, 526, 528, 529, 303, 304, 530, 306, 307, 531, 309, 310, 532, 533, 513, 520, 527, 534, 535]
537 Ops.SOURCE dtypes.void [] "typedef float float4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef float float16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\n#if !__has_builtin(__builtin_elementwise_fma)\n#define __builtin_elementwise_fma tolk_lanes_fma\nstatic inline __attribute__((overloadable, always_inline)) float16 tolk_lanes_fma(float16 a, float16 b, float16 c) { return (float16){__builtin_fmaf(a[0], b[0], c[0]), __builtin_fmaf(a[1], b[1], c[1]), __builtin_fmaf(a[2], b[2], c[2]), __builtin_fmaf(a[3], b[3], c[3]), __builtin_fmaf(a[4], b[4], c[4]), __builtin_fmaf(a[5], b[5], c[5]), __builtin_fmaf(a[6], b[6], c[6]), __builtin_fmaf(a[7], b[7], c[7]), __builtin_fmaf(a[8], b[8], c[8]), __builtin_fmaf(a[9], b[9], c[9]), __builtin_fmaf(a[10], b[10], c[10]), __builtin_fmaf(a[11], b[11], c[11]), __builtin_fmaf(a[12], b[12], c[12]), __builtin_fmaf(a[13], b[13], c[13]), __builtin_fmaf(a[14], b[14], c[14]), __builtin_fmaf(a[15], b[15], c[15])}; }\n#endif\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_24) {\n  unsigned long val0 = (*(((unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((unsigned long*)(args_24))+2));\n  float4 val2 = (*((float4*)((((float*)(val1))+0))));\n  float4 val3 = (*((float4*)((((float*)(val1))+4))));\n  float4 val4 = (*((float4*)((((float*)(val1))+8))));\n  float4 val5 = (*((float4*)((((float*)(val1))+12))));\n  unsigned long val6 = (*(((unsigned long*)(args_24))+1));\n  float4 val7 = (*((float4*)((((float*)(val6))+0))));\n  float4 val8 = (*((float4*)((((float*)(val6))+4))));\n  float4 val9 = (*((float4*)((((float*)(val6))+8))));\n  float4 val10 = (*((float4*)((((float*)(val6))+12))));\n  float16 cast0 = (float16){val2[0],val2[1],val2[2],val2[3],val3[0],val3[1],val3[2],val3[3],val4[0],val4[1],val4[2],val4[3],val5[0],val5[1],val5[2],val5[3]};\n  float16 cast1 = (float16){val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3],val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3]};\n  int16 alu0 = (cast1<0.0f);\n  int16 cast2 = __builtin_convertvector(cast0, int16);\n  float16 cast3 = __builtin_convertvector(cast2, float16);\n  float16 alu1 = ((cast0<0.0f)?(-cast0):cast0);\n  int16 cast4 = __builtin_convertvector(alu1, int16);\n  float16 alu2 = (alu0?(-cast1):cast1);\n  int16 alu3 = (alu2<1.1754943508222875e-38f);\n  float16 alu4 = (alu3?(alu2*1.8446744073709552e+19f):alu2);\n  unsigned_int16 cast5 = __builtin_convertvector(((int16)((float16)(alu4))), unsigned_int16);\n  float16 cast6 = __builtin_convertvector((((((int16)((float16)((alu4*1.4142135381698608f))))>>23)&255)+-127), float16);\n  int16 cast7 = __builtin_convertvector((-cast6), int16);\n  unsigned_int16 cast8 = __builtin_convertvector(cast7, unsigned_int16);\n  int16 cast9 = __builtin_convertvector((cast8<<23u), int16);\n  unsigned_int16 cast10 = __builtin_convertvector(cast9, unsigned_int16);\n  int16 cast11 = __builtin_convertvector((cast5+cast10), int16);\n  float16 alu5 = (((float16)((int16)(cast11)))+-1.0f);\n  float16 alu6 = (0.5f*alu5*alu5);\n  float16 cast12 = ((float16)((unsigned_int16)((((unsigned_int16)((float16)((alu5-alu6))))&4294963200u))));\n  float16 alu7 = (alu5*(1.0f/(2.0f+alu5)));\n  float16 alu8 = (alu7*alu7);\n  float16 alu9 = (((alu5-cast12)-alu6)+(alu7*(alu6+(alu8*((((((0.24279078841209412f*alu8)+0.2849878668785095f)*alu8)+0.40000972151756287f)*alu8)+0.6666666269302368f)))));\n  float16 alu10 = (alu3?(cast6+-64.0f):cast6);\n  float16 alu11 = (cast12*1.44287109375f);\n  float16 alu12 = (alu10+alu11);\n  float16 alu13 = ((alu2!=((float)(__builtin_inff())))?(((alu9+cast12)*-0.00017605285393074155f)+(alu9*1.44287109375f)+((alu10-alu12)+alu11)+alu12):((float)(__builtin_inff())));\n  float16 alu14 = ((alu2!=0.0f)?alu13:((float)(-__builtin_inff())));\n  float16 alu15 = (((1.0f/alu2)!=((float)(-__builtin_inff())))?alu14:((float)(-__builtin_inff())));\n  float16 alu16 = ((alu2<-0.0f)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu15);\n  float16 alu17 = ((alu2!=alu2)?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu16);\n  float16 alu18 = (alu17*cast0);\n  int16 alu19 = (alu18!=alu18);\n  float16 alu20 = ((alu18!=((float)(-__builtin_inff())))?alu18:0.0f);\n  float16 alu21 = (alu19?0.0f:alu20);\n  float16 alu22 = ((alu18!=((float)(__builtin_inff())))?alu21:0.0f);\n  float16 alu23 = ((alu22<0.0f)?((float16)(-0.5f)):0.5f);\n  int16 cast13 = __builtin_convertvector((alu22+alu23), int16);\n  float16 cast14 = __builtin_convertvector(cast13, float16);\n  float16 alu24 = (alu22-cast14);\n  int16 alu25 = (cast13>>1);\n  unsigned_int16 cast15 = __builtin_convertvector((alu25+127), unsigned_int16);\n  int16 cast16 = __builtin_convertvector((cast15<<23u), int16);\n  unsigned_int16 cast17 = __builtin_convertvector(cast13, unsigned_int16);\n  unsigned_int16 cast18 = __builtin_convertvector(alu25, unsigned_int16);\n  int16 cast19 = __builtin_convertvector((cast17-cast18), int16);\n  unsigned_int16 cast20 = __builtin_convertvector(cast19, unsigned_int16);\n  int16 cast21 = __builtin_convertvector((cast20+127u), int16);\n  unsigned_int16 cast22 = __builtin_convertvector(cast21, unsigned_int16);\n  int16 cast23 = __builtin_convertvector((cast22<<23u), int16);\n  float16 alu26 = ((~((alu18<128.0f)^0))?((float)(__builtin_inff())):(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(((float16)(0.00015359208919107914f)), alu24, ((float16)(0.0013392627006396651f))), alu24, ((float16)(0.009618384763598442f))), alu24, ((float16)(0.055503472685813904f))), alu24, ((float16)(0.24022644758224487f))), alu24, ((float16)(0.6931471824645996f))), alu24, ((float16)(1.0f)))*((float16)((int16)(cast16)))*((float16)((int16)(cast23)))));\n  float16 alu27 = ((alu18<-150.0f)?0.0f:alu26);\n  float16 alu28 = (alu19?__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)):alu27);\n  float16 alu29 = (((cast4&1)==0)?alu28:(-alu28));\n  float16 alu30 = ((cast1==((float)(-__builtin_inff())))?alu28:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float16 alu31 = ((cast0==cast3)?alu29:alu30);\n  float16 alu32 = (alu0?alu31:alu28);\n  float16 alu33 = ((cast0==0.0f)?1.0f:alu32);\n  *((float4*)((((float*)(val0))+0))) = ((float4)__builtin_shufflevector(alu33, alu33, 0, 1, 2, 3));\n  *((float4*)((((float*)(val0))+4))) = ((float4)__builtin_shufflevector(alu33, alu33, 4, 5, 6, 7));\n  *((float4*)((((float*)(val0))+8))) = ((float4)__builtin_shufflevector(alu33, alu33, 8, 9, 10, 11));\n  *((float4*)((((float*)(val0))+12))) = ((float4)__builtin_shufflevector(alu33, alu33, 12, 13, 14, 15));\n}\n"
538 Ops.PROGRAM dtypes.void [535, 536, 537] ProgramInfo(params=(%1, %48, %7), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
539 Ops.SINK dtypes.void [314, 538]

