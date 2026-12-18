# tolk D80 D151 golden=355dbed8f4c640f7050d90a08cb70c95
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8)
2 Ops.STACK dtypes.void []
3 Ops.PARAM dtypes.i32 [2] ParamArg(slot=2, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 16), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.INDEX dtypes.u8 [1, 7]
9 Ops.PARAM dtypes.u8 [0] ParamArg(slot=1, dtype=dtypes.u8)
10 Ops.INDEX dtypes.u8 [9, 7]
11 Ops.LOAD dtypes.u8 [10]
12 Ops.CONST dtypes.weakint [] 128
13 Ops.CAST dtypes.u8 [12] dtypes.u8
14 Ops.AND dtypes.u8 [11, 13]
15 Ops.CAST dtypes.u32 [14] dtypes.u32
16 Ops.CONST dtypes.weakint [] 24
17 Ops.CAST dtypes.u32 [16] dtypes.u32
18 Ops.SHL dtypes.u32 [15, 17]
19 Ops.CONST dtypes.weakint [] 127
20 Ops.CAST dtypes.u8 [19] dtypes.u8
21 Ops.AND dtypes.u8 [11, 20]
22 Ops.CAST dtypes.u32 [21] dtypes.u32
23 Ops.CAST dtypes.u32 [19] dtypes.u32
24 Ops.CMPEQ dtypes.bool [22, 23]
25 Ops.CONST dtypes.weakint [] 20
26 Ops.CAST dtypes.u32 [25] dtypes.u32
27 Ops.SHL dtypes.u32 [22, 26]
28 Ops.CONST dtypes.weakint [] 2139095040
29 Ops.CAST dtypes.u32 [28] dtypes.u32
30 Ops.OR dtypes.u32 [27, 29]
31 Ops.CONST dtypes.weakint [] 3
32 Ops.CAST dtypes.u32 [31] dtypes.u32
33 Ops.SHR dtypes.u32 [22, 32]
34 Ops.CONST dtypes.weakint [] 0
35 Ops.CAST dtypes.u32 [34] dtypes.u32
36 Ops.CMPEQ dtypes.bool [33, 35]
37 Ops.CMPEQ dtypes.bool [22, 35]
38 Ops.CAST dtypes.f32 [22] dtypes.f32
39 Ops.BITCAST dtypes.u32 [38] dtypes.u32
40 Ops.CONST dtypes.weakint [] 4219469824
41 Ops.CAST dtypes.u32 [40] dtypes.u32
42 Ops.ADD dtypes.u32 [39, 41]
43 Ops.WHERE dtypes.u32 [37, 35, 42]
44 Ops.CONST dtypes.weakint [] 1006632960
45 Ops.CAST dtypes.u32 [44] dtypes.u32
46 Ops.ADD dtypes.u32 [27, 45]
47 Ops.WHERE dtypes.u32 [36, 43, 46]
48 Ops.WHERE dtypes.u32 [24, 30, 47]
49 Ops.OR dtypes.u32 [18, 48]
50 Ops.BITCAST dtypes.f32 [49] dtypes.f32
51 Ops.CONST dtypes.weakfloat [] 2.0
52 Ops.CAST dtypes.f32 [51] dtypes.f32
53 Ops.MUL dtypes.f32 [50, 52]
54 Ops.BITCAST dtypes.u32 [53] dtypes.u32
55 Ops.SHR dtypes.u32 [54, 17]
56 Ops.CAST dtypes.u32 [12] dtypes.u32
57 Ops.AND dtypes.u32 [55, 56]
58 Ops.CONST dtypes.weakint [] 2147483647
59 Ops.CAST dtypes.u32 [58] dtypes.u32
60 Ops.AND dtypes.u32 [54, 59]
61 Ops.CMPLT dtypes.bool [29, 60]
62 Ops.CMPEQ dtypes.bool [60, 29]
63 Ops.CONST dtypes.weakint [] 126
64 Ops.CAST dtypes.u32 [63] dtypes.u32
65 Ops.CONST dtypes.weakint [] 23
66 Ops.CAST dtypes.u32 [65] dtypes.u32
67 Ops.SHR dtypes.u32 [54, 66]
68 Ops.CONST dtypes.weakint [] 255
69 Ops.CAST dtypes.u32 [68] dtypes.u32
70 Ops.AND dtypes.u32 [67, 69]
71 Ops.CONST dtypes.weakint [] 121
72 Ops.CAST dtypes.u32 [71] dtypes.u32
73 Ops.CMPLT dtypes.bool [70, 72]
74 Ops.CONST dtypes.weakint [] 8388607
75 Ops.CAST dtypes.u32 [74] dtypes.u32
76 Ops.AND dtypes.u32 [54, 75]
77 Ops.CONST dtypes.weakint [] 8388608
78 Ops.CAST dtypes.u32 [77] dtypes.u32
79 Ops.OR dtypes.u32 [76, 78]
80 Ops.CONST dtypes.weakint [] 141
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.SUB dtypes.u32 [81, 70]
83 Ops.CONST dtypes.weakint [] 25
84 Ops.CAST dtypes.u32 [83] dtypes.u32
85 Ops.CMPLT dtypes.bool [82, 84]
86 Ops.WHERE dtypes.u32 [85, 82, 84]
87 Ops.CONST dtypes.weakint [] 1
88 Ops.CAST dtypes.u32 [87] dtypes.u32
89 Ops.WHERE dtypes.u32 [73, 86, 88]
90 Ops.SHR dtypes.u32 [79, 89]
91 Ops.CONST dtypes.weakint [] 4294967295
92 Ops.CAST dtypes.u32 [91] dtypes.u32
93 Ops.ADD dtypes.u32 [89, 92]
94 Ops.CONST dtypes.weakint [] 32
95 Ops.CAST dtypes.u32 [94] dtypes.u32
96 Ops.CMPLT dtypes.bool [93, 95]
97 Ops.CONST dtypes.weakint [] 31
98 Ops.CAST dtypes.u32 [97] dtypes.u32
99 Ops.AND dtypes.u32 [93, 98]
100 Ops.SHR dtypes.u32 [79, 99]
101 Ops.WHERE dtypes.u32 [96, 100, 35]
102 Ops.AND dtypes.u32 [101, 88]
103 Ops.SHL dtypes.u32 [88, 99]
104 Ops.WHERE dtypes.u32 [96, 103, 35]
105 Ops.ADD dtypes.u32 [104, 92]
106 Ops.AND dtypes.u32 [79, 105]
107 Ops.CMPNE dtypes.bool [106, 35]
108 Ops.CAST dtypes.u32 [107] dtypes.u32
109 Ops.AND dtypes.u32 [90, 88]
110 Ops.OR dtypes.u32 [108, 109]
111 Ops.AND dtypes.u32 [102, 110]
112 Ops.ADD dtypes.u32 [90, 111]
113 Ops.SHR dtypes.u32 [60, 26]
114 Ops.CONST dtypes.weakint [] 19
115 Ops.CAST dtypes.u32 [114] dtypes.u32
116 Ops.SHR dtypes.u32 [60, 115]
117 Ops.AND dtypes.u32 [116, 88]
118 Ops.CONST dtypes.weakint [] 524287
119 Ops.CAST dtypes.u32 [118] dtypes.u32
120 Ops.AND dtypes.u32 [54, 119]
121 Ops.CMPNE dtypes.bool [120, 35]
122 Ops.CAST dtypes.u32 [121] dtypes.u32
123 Ops.AND dtypes.u32 [113, 88]
124 Ops.OR dtypes.u32 [122, 123]
125 Ops.AND dtypes.u32 [117, 124]
126 Ops.ADD dtypes.u32 [113, 125]
127 Ops.CONST dtypes.weakint [] 4294966336
128 Ops.CAST dtypes.u32 [127] dtypes.u32
129 Ops.ADD dtypes.u32 [126, 128]
130 Ops.XOR dtypes.u32 [129, 92]
131 Ops.CONST dtypes.weakint [] 4294967169
132 Ops.CAST dtypes.u32 [131] dtypes.u32
133 Ops.CMPLT dtypes.bool [130, 132]
134 Ops.WHERE dtypes.u32 [133, 132, 130]
135 Ops.XOR dtypes.u32 [134, 92]
136 Ops.WHERE dtypes.u32 [73, 112, 135]
137 Ops.WHERE dtypes.u32 [62, 64, 136]
138 Ops.WHERE dtypes.u32 [61, 23, 137]
139 Ops.OR dtypes.u32 [57, 138]
140 Ops.CAST dtypes.u8 [139] dtypes.u8
141 Ops.AND dtypes.u8 [140, 13]
142 Ops.CAST dtypes.u32 [141] dtypes.u32
143 Ops.SHL dtypes.u32 [142, 17]
144 Ops.AND dtypes.u8 [140, 20]
145 Ops.CAST dtypes.u32 [144] dtypes.u32
146 Ops.CMPEQ dtypes.bool [145, 23]
147 Ops.SHL dtypes.u32 [145, 26]
148 Ops.OR dtypes.u32 [147, 29]
149 Ops.SHR dtypes.u32 [145, 32]
150 Ops.CMPEQ dtypes.bool [149, 35]
151 Ops.CMPEQ dtypes.bool [145, 35]
152 Ops.CAST dtypes.f32 [145] dtypes.f32
153 Ops.BITCAST dtypes.u32 [152] dtypes.u32
154 Ops.ADD dtypes.u32 [153, 41]
155 Ops.WHERE dtypes.u32 [151, 35, 154]
156 Ops.ADD dtypes.u32 [147, 45]
157 Ops.WHERE dtypes.u32 [150, 155, 156]
158 Ops.WHERE dtypes.u32 [146, 148, 157]
159 Ops.OR dtypes.u32 [143, 158]
160 Ops.SHR dtypes.u32 [159, 17]
161 Ops.AND dtypes.u32 [160, 56]
162 Ops.AND dtypes.u32 [159, 59]
163 Ops.CMPLT dtypes.bool [29, 162]
164 Ops.CMPEQ dtypes.bool [162, 29]
165 Ops.SHR dtypes.u32 [159, 66]
166 Ops.AND dtypes.u32 [165, 69]
167 Ops.CMPLT dtypes.bool [166, 72]
168 Ops.AND dtypes.u32 [159, 75]
169 Ops.OR dtypes.u32 [168, 78]
170 Ops.SUB dtypes.u32 [81, 166]
171 Ops.CMPLT dtypes.bool [170, 84]
172 Ops.WHERE dtypes.u32 [171, 170, 84]
173 Ops.WHERE dtypes.u32 [167, 172, 88]
174 Ops.SHR dtypes.u32 [169, 173]
175 Ops.ADD dtypes.u32 [173, 92]
176 Ops.CMPLT dtypes.bool [175, 95]
177 Ops.AND dtypes.u32 [175, 98]
178 Ops.SHR dtypes.u32 [169, 177]
179 Ops.WHERE dtypes.u32 [176, 178, 35]
180 Ops.AND dtypes.u32 [179, 88]
181 Ops.SHL dtypes.u32 [88, 177]
182 Ops.WHERE dtypes.u32 [176, 181, 35]
183 Ops.ADD dtypes.u32 [182, 92]
184 Ops.AND dtypes.u32 [169, 183]
185 Ops.CMPNE dtypes.bool [184, 35]
186 Ops.CAST dtypes.u32 [185] dtypes.u32
187 Ops.AND dtypes.u32 [174, 88]
188 Ops.OR dtypes.u32 [186, 187]
189 Ops.AND dtypes.u32 [180, 188]
190 Ops.ADD dtypes.u32 [174, 189]
191 Ops.SHR dtypes.u32 [162, 26]
192 Ops.SHR dtypes.u32 [162, 115]
193 Ops.AND dtypes.u32 [192, 88]
194 Ops.AND dtypes.u32 [159, 119]
195 Ops.CMPNE dtypes.bool [194, 35]
196 Ops.CAST dtypes.u32 [195] dtypes.u32
197 Ops.AND dtypes.u32 [191, 88]
198 Ops.OR dtypes.u32 [196, 197]
199 Ops.AND dtypes.u32 [193, 198]
200 Ops.ADD dtypes.u32 [191, 199]
201 Ops.ADD dtypes.u32 [200, 128]
202 Ops.XOR dtypes.u32 [201, 92]
203 Ops.CMPLT dtypes.bool [202, 132]
204 Ops.WHERE dtypes.u32 [203, 132, 202]
205 Ops.XOR dtypes.u32 [204, 92]
206 Ops.WHERE dtypes.u32 [167, 190, 205]
207 Ops.WHERE dtypes.u32 [164, 64, 206]
208 Ops.WHERE dtypes.u32 [163, 23, 207]
209 Ops.OR dtypes.u32 [161, 208]
210 Ops.CAST dtypes.u8 [209] dtypes.u8
211 Ops.STORE dtypes.void [8, 210]
212 Ops.END dtypes.void [211, 6]
213 Ops.SINK dtypes.void [212] KernelInfo(name="E_16", optimized=True, split=(16, 2, 3))
214 Ops.PARAM dtypes.u8 [94] ParamArg(slot=0, dtype=dtypes.u8, name="args")
215 Ops.BITCAST dtypes.u64 [214] dtypes.u64
216 Ops.CAST dtypes.i32 [34] dtypes.i32
217 Ops.INDEX dtypes.u64 [215, 216]
218 Ops.LOAD dtypes.u64 [217]
219 Ops.REFPARAM dtypes.u8 [0, 218] ParamArg(slot=0, dtype=dtypes.u8)
220 Ops.BITCAST dtypes.i32 [214] dtypes.i32
221 Ops.CONST dtypes.weakint [] 4
222 Ops.CAST dtypes.i32 [221] dtypes.i32
223 Ops.INDEX dtypes.i32 [220, 222]
224 Ops.LOAD dtypes.i32 [223]
225 Ops.CONST dtypes.weakint [] 5
226 Ops.CAST dtypes.i32 [225] dtypes.i32
227 Ops.INDEX dtypes.i32 [220, 226]
228 Ops.LOAD dtypes.i32 [227]
229 Ops.SUB dtypes.i32 [228, 224]
230 Ops.RANGE dtypes.i32 [229] (AxisType.WEAK, 0)
231 Ops.ADD dtypes.i32 [224, 230]
232 Ops.INDEX dtypes.u8 [219, 231]
233 Ops.CAST dtypes.i32 [87] dtypes.i32
234 Ops.INDEX dtypes.u64 [215, 233]
235 Ops.LOAD dtypes.u64 [234]
236 Ops.REFPARAM dtypes.u8 [0, 235] ParamArg(slot=1, dtype=dtypes.u8)
237 Ops.INDEX dtypes.u8 [236, 231]
238 Ops.LOAD dtypes.u8 [237]
239 Ops.AND dtypes.u8 [238, 13]
240 Ops.CAST dtypes.u32 [239] dtypes.u32
241 Ops.SHL dtypes.u32 [240, 17]
242 Ops.AND dtypes.u8 [238, 20]
243 Ops.CAST dtypes.u32 [242] dtypes.u32
244 Ops.CMPEQ dtypes.bool [243, 23]
245 Ops.SHL dtypes.u32 [243, 26]
246 Ops.OR dtypes.u32 [245, 29]
247 Ops.SHR dtypes.u32 [243, 32]
248 Ops.CMPEQ dtypes.bool [247, 35]
249 Ops.CMPEQ dtypes.bool [243, 35]
250 Ops.CAST dtypes.f32 [243] dtypes.f32
251 Ops.BITCAST dtypes.u32 [250] dtypes.u32
252 Ops.ADD dtypes.u32 [251, 41]
253 Ops.WHERE dtypes.u32 [249, 35, 252]
254 Ops.ADD dtypes.u32 [245, 45]
255 Ops.WHERE dtypes.u32 [248, 253, 254]
256 Ops.WHERE dtypes.u32 [244, 246, 255]
257 Ops.OR dtypes.u32 [241, 256]
258 Ops.BITCAST dtypes.f32 [257] dtypes.f32
259 Ops.MUL dtypes.f32 [258, 52]
260 Ops.BITCAST dtypes.u32 [259] dtypes.u32
261 Ops.SHR dtypes.u32 [260, 17]
262 Ops.AND dtypes.u32 [261, 56]
263 Ops.AND dtypes.u32 [260, 59]
264 Ops.CMPLT dtypes.bool [29, 263]
265 Ops.CMPEQ dtypes.bool [263, 29]
266 Ops.SHR dtypes.u32 [260, 66]
267 Ops.AND dtypes.u32 [266, 69]
268 Ops.CMPLT dtypes.bool [267, 72]
269 Ops.AND dtypes.u32 [260, 75]
270 Ops.OR dtypes.u32 [269, 78]
271 Ops.SUB dtypes.u32 [81, 267]
272 Ops.CMPLT dtypes.bool [271, 84]
273 Ops.WHERE dtypes.u32 [272, 271, 84]
274 Ops.WHERE dtypes.u32 [268, 273, 88]
275 Ops.SHR dtypes.u32 [270, 274]
276 Ops.ADD dtypes.u32 [274, 92]
277 Ops.CMPLT dtypes.bool [276, 95]
278 Ops.AND dtypes.u32 [276, 98]
279 Ops.SHR dtypes.u32 [270, 278]
280 Ops.WHERE dtypes.u32 [277, 279, 35]
281 Ops.AND dtypes.u32 [280, 88]
282 Ops.SHL dtypes.u32 [88, 278]
283 Ops.WHERE dtypes.u32 [277, 282, 35]
284 Ops.ADD dtypes.u32 [283, 92]
285 Ops.AND dtypes.u32 [270, 284]
286 Ops.CMPNE dtypes.bool [285, 35]
287 Ops.CAST dtypes.u32 [286] dtypes.u32
288 Ops.AND dtypes.u32 [275, 88]
289 Ops.OR dtypes.u32 [287, 288]
290 Ops.AND dtypes.u32 [281, 289]
291 Ops.ADD dtypes.u32 [275, 290]
292 Ops.SHR dtypes.u32 [263, 26]
293 Ops.SHR dtypes.u32 [263, 115]
294 Ops.AND dtypes.u32 [293, 88]
295 Ops.AND dtypes.u32 [260, 119]
296 Ops.CMPNE dtypes.bool [295, 35]
297 Ops.CAST dtypes.u32 [296] dtypes.u32
298 Ops.AND dtypes.u32 [292, 88]
299 Ops.OR dtypes.u32 [297, 298]
300 Ops.AND dtypes.u32 [294, 299]
301 Ops.ADD dtypes.u32 [292, 300]
302 Ops.ADD dtypes.u32 [301, 128]
303 Ops.XOR dtypes.u32 [302, 92]
304 Ops.CMPLT dtypes.bool [303, 132]
305 Ops.WHERE dtypes.u32 [304, 132, 303]
306 Ops.XOR dtypes.u32 [305, 92]
307 Ops.WHERE dtypes.u32 [268, 291, 306]
308 Ops.WHERE dtypes.u32 [265, 64, 307]
309 Ops.WHERE dtypes.u32 [264, 23, 308]
310 Ops.OR dtypes.u32 [262, 309]
311 Ops.CAST dtypes.u8 [310] dtypes.u8
312 Ops.AND dtypes.u8 [311, 13]
313 Ops.CAST dtypes.u32 [312] dtypes.u32
314 Ops.SHL dtypes.u32 [313, 17]
315 Ops.AND dtypes.u8 [311, 20]
316 Ops.CAST dtypes.u32 [315] dtypes.u32
317 Ops.CMPEQ dtypes.bool [316, 23]
318 Ops.SHL dtypes.u32 [316, 26]
319 Ops.OR dtypes.u32 [318, 29]
320 Ops.SHR dtypes.u32 [316, 32]
321 Ops.CMPEQ dtypes.bool [320, 35]
322 Ops.CMPEQ dtypes.bool [316, 35]
323 Ops.CAST dtypes.f32 [316] dtypes.f32
324 Ops.BITCAST dtypes.u32 [323] dtypes.u32
325 Ops.ADD dtypes.u32 [324, 41]
326 Ops.WHERE dtypes.u32 [322, 35, 325]
327 Ops.ADD dtypes.u32 [318, 45]
328 Ops.WHERE dtypes.u32 [321, 326, 327]
329 Ops.WHERE dtypes.u32 [317, 319, 328]
330 Ops.OR dtypes.u32 [314, 329]
331 Ops.SHR dtypes.u32 [330, 17]
332 Ops.AND dtypes.u32 [331, 56]
333 Ops.AND dtypes.u32 [330, 59]
334 Ops.CMPLT dtypes.bool [29, 333]
335 Ops.CMPEQ dtypes.bool [333, 29]
336 Ops.SHR dtypes.u32 [330, 66]
337 Ops.AND dtypes.u32 [336, 69]
338 Ops.CMPLT dtypes.bool [337, 72]
339 Ops.AND dtypes.u32 [330, 75]
340 Ops.OR dtypes.u32 [339, 78]
341 Ops.SUB dtypes.u32 [81, 337]
342 Ops.CMPLT dtypes.bool [341, 84]
343 Ops.WHERE dtypes.u32 [342, 341, 84]
344 Ops.WHERE dtypes.u32 [338, 343, 88]
345 Ops.SHR dtypes.u32 [340, 344]
346 Ops.ADD dtypes.u32 [344, 92]
347 Ops.CMPLT dtypes.bool [346, 95]
348 Ops.AND dtypes.u32 [346, 98]
349 Ops.SHR dtypes.u32 [340, 348]
350 Ops.WHERE dtypes.u32 [347, 349, 35]
351 Ops.AND dtypes.u32 [350, 88]
352 Ops.SHL dtypes.u32 [88, 348]
353 Ops.WHERE dtypes.u32 [347, 352, 35]
354 Ops.ADD dtypes.u32 [353, 92]
355 Ops.AND dtypes.u32 [340, 354]
356 Ops.CMPNE dtypes.bool [355, 35]
357 Ops.CAST dtypes.u32 [356] dtypes.u32
358 Ops.AND dtypes.u32 [345, 88]
359 Ops.OR dtypes.u32 [357, 358]
360 Ops.AND dtypes.u32 [351, 359]
361 Ops.ADD dtypes.u32 [345, 360]
362 Ops.SHR dtypes.u32 [333, 26]
363 Ops.SHR dtypes.u32 [333, 115]
364 Ops.AND dtypes.u32 [363, 88]
365 Ops.AND dtypes.u32 [330, 119]
366 Ops.CMPNE dtypes.bool [365, 35]
367 Ops.CAST dtypes.u32 [366] dtypes.u32
368 Ops.AND dtypes.u32 [362, 88]
369 Ops.OR dtypes.u32 [367, 368]
370 Ops.AND dtypes.u32 [364, 369]
371 Ops.ADD dtypes.u32 [362, 370]
372 Ops.ADD dtypes.u32 [371, 128]
373 Ops.XOR dtypes.u32 [372, 92]
374 Ops.CMPLT dtypes.bool [373, 132]
375 Ops.WHERE dtypes.u32 [374, 132, 373]
376 Ops.XOR dtypes.u32 [375, 92]
377 Ops.WHERE dtypes.u32 [338, 361, 376]
378 Ops.WHERE dtypes.u32 [335, 64, 377]
379 Ops.WHERE dtypes.u32 [334, 23, 378]
380 Ops.OR dtypes.u32 [332, 379]
381 Ops.CAST dtypes.u8 [380] dtypes.u8
382 Ops.STORE dtypes.void [232, 381]
383 Ops.END dtypes.void [382, 230]
384 Ops.SINK dtypes.void [383] KernelInfo(name="E_16", estimates=Estimates(ops=2032, lds=32, mem=32), optimized=True, split=(16, 2, 3))
385 Ops.LINEAR dtypes.void [94, 214, 215, 34, 216, 217, 218, 220, 221, 222, 223, 224, 225, 226, 227, 228, 87, 233, 234, 235, 0, 219, 229, 236, 12, 13, 16, 17, 19, 20, 23, 25, 26, 28, 29, 31, 32, 35, 40, 41, 44, 45, 51, 52, 56, 58, 59, 63, 64, 65, 66, 68, 69, 71, 72, 74, 75, 77, 78, 80, 81, 83, 84, 88, 91, 92, 95, 97, 98, 114, 115, 118, 119, 127, 128, 131, 132, 230, 231, 237, 238, 232, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384]
386 Ops.SOURCE dtypes.void [] "\n__attribute__((min_vector_width(512))) void E_16(unsigned char* restrict args_32) {\n  unsigned long val0 = (*(((unsigned long*)(args_32))+0));\n  int val1 = (*(((int*)(args_32))+4));\n  int val2 = (*(((int*)(args_32))+5));\n  unsigned long val3 = (*(((unsigned long*)(args_32))+1));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = (val1+Lidx0);\n    unsigned char val4 = (*(((unsigned char*)(val3))+alu0));\n    unsigned int cast0 = ((unsigned int)((val4&((unsigned char)(127u)))));\n    unsigned int alu1 = (cast0<<20u);\n    unsigned int alu2 = ((cast0==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast0))))+4219469824u));\n    unsigned int alu3 = (((cast0>>3u)==0u)?alu2:(alu1+1006632960u));\n    unsigned int alu4 = ((cast0==127u)?(alu1|2139095040u):alu3);\n    unsigned int cast1 = __builtin_bit_cast(unsigned int, (float)((__builtin_bit_cast(float, (unsigned int)(((((unsigned int)((val4&((unsigned char)(128u)))))<<24u)|alu4)))*2.0f)));\n    unsigned int alu5 = (cast1&2147483647u);\n    unsigned int alu6 = ((cast1>>23u)&255u);\n    _Bool alu7 = (alu6<121u);\n    unsigned int alu8 = ((cast1&8388607u)|8388608u);\n    unsigned int alu9 = (141u-alu6);\n    unsigned int alu10 = ((alu9<25u)?alu9:25u);\n    unsigned int alu11 = (alu7?alu10:1u);\n    unsigned int alu12 = (alu8>>alu11);\n    unsigned int alu13 = (alu11+4294967295u);\n    _Bool alu14 = (alu13<32u);\n    unsigned int alu15 = (alu13&31u);\n    unsigned int alu16 = (alu14?(alu8>>alu15):0u);\n    unsigned int alu17 = (alu14?(1u<<alu15):0u);\n    unsigned int alu18 = (alu5>>20u);\n    unsigned int alu19 = ((alu18+((alu5>>19u)&1u&(((unsigned int)(((cast1&524287u)!=0u)))|(alu18&1u)))+4294966336u)^4294967295u);\n    unsigned int alu20 = ((alu19<4294967169u)?4294967169u:alu19);\n    unsigned int alu21 = (alu7?(alu12+(alu16&1u&(((unsigned int)(((alu8&(alu17+4294967295u))!=0u)))|(alu12&1u)))):(alu20^4294967295u));\n    unsigned int alu22 = ((alu5==2139095040u)?126u:alu21);\n    unsigned int alu23 = ((2139095040u<alu5)?127u:alu22);\n    unsigned char cast2 = ((unsigned char)((((cast1>>24u)&128u)|alu23)));\n    unsigned int cast3 = ((unsigned int)((cast2&((unsigned char)(127u)))));\n    unsigned int alu24 = (cast3<<20u);\n    unsigned int alu25 = ((cast3==0u)?0u:(__builtin_bit_cast(unsigned int, (float)(((float)(cast3))))+4219469824u));\n    unsigned int alu26 = (((cast3>>3u)==0u)?alu25:(alu24+1006632960u));\n    unsigned int alu27 = ((cast3==127u)?(alu24|2139095040u):alu26);\n    unsigned int alu28 = ((((unsigned int)((cast2&((unsigned char)(128u)))))<<24u)|alu27);\n    unsigned int alu29 = (alu28&2147483647u);\n    unsigned int alu30 = ((alu28>>23u)&255u);\n    _Bool alu31 = (alu30<121u);\n    unsigned int alu32 = ((alu28&8388607u)|8388608u);\n    unsigned int alu33 = (141u-alu30);\n    unsigned int alu34 = ((alu33<25u)?alu33:25u);\n    unsigned int alu35 = (alu31?alu34:1u);\n    unsigned int alu36 = (alu32>>alu35);\n    unsigned int alu37 = (alu35+4294967295u);\n    _Bool alu38 = (alu37<32u);\n    unsigned int alu39 = (alu37&31u);\n    unsigned int alu40 = (alu38?(alu32>>alu39):0u);\n    unsigned int alu41 = (alu38?(1u<<alu39):0u);\n    unsigned int alu42 = (alu29>>20u);\n    unsigned int alu43 = ((alu42+((alu29>>19u)&1u&(((unsigned int)(((alu28&524287u)!=0u)))|(alu42&1u)))+4294966336u)^4294967295u);\n    unsigned int alu44 = ((alu43<4294967169u)?4294967169u:alu43);\n    unsigned int alu45 = (alu31?(alu36+(alu40&1u&(((unsigned int)(((alu32&(alu41+4294967295u))!=0u)))|(alu36&1u)))):(alu44^4294967295u));\n    unsigned int alu46 = ((alu29==2139095040u)?126u:alu45);\n    unsigned int alu47 = ((2139095040u<alu29)?127u:alu46);\n    *(((unsigned char*)(val0))+alu0) = ((unsigned char)((((alu28>>24u)&128u)|alu47)));\n  }\n}\n"
387 Ops.PROGRAM dtypes.void [384, 385, 386] ProgramInfo(global_size=(16, 1, 1), params=(%1, %9, %3, %4), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
388 Ops.SINK dtypes.void [213, 387]

