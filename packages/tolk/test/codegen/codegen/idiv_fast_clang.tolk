# tolk D80 D141 D151 D571 golden=7a61e8aebaaf803de5d12cf9e754eaf7
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 64
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.PARAM dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_lo", addrspace=AddrSpace.ALU)
4 Ops.PARAM dtypes.i32 [0] ParamArg(slot=4, dtype=dtypes.i32, vmin_vmax=(0, 4), name="block_hi", addrspace=AddrSpace.ALU)
5 Ops.SUB dtypes.i32 [4, 3]
6 Ops.RANGE dtypes.i32 [5] (AxisType.WEAK, 0)
7 Ops.ADD dtypes.i32 [3, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SHL dtypes.i32 [7, 9]
11 Ops.SHRINK dtypes.i32 [2, 10, 9]
12 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
13 Ops.SHRINK dtypes.i32 [12, 10, 9]
14 Ops.LOAD dtypes.i32 [13]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.i32 [14, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.i32 [14, 19]
21 Ops.CONST dtypes.weakint [] 2
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.i32 [14, 22]
24 Ops.CONST dtypes.weakint [] 3
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.INDEX dtypes.i32 [14, 25]
27 Ops.ADD dtypes.i32 [10, 9]
28 Ops.SHRINK dtypes.i32 [12, 27, 9]
29 Ops.LOAD dtypes.i32 [28]
30 Ops.INDEX dtypes.i32 [29, 16]
31 Ops.INDEX dtypes.i32 [29, 19]
32 Ops.INDEX dtypes.i32 [29, 22]
33 Ops.INDEX dtypes.i32 [29, 25]
34 Ops.CONST dtypes.weakint [] 8
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.ADD dtypes.i32 [10, 35]
37 Ops.SHRINK dtypes.i32 [12, 36, 9]
38 Ops.LOAD dtypes.i32 [37]
39 Ops.INDEX dtypes.i32 [38, 16]
40 Ops.INDEX dtypes.i32 [38, 19]
41 Ops.INDEX dtypes.i32 [38, 22]
42 Ops.INDEX dtypes.i32 [38, 25]
43 Ops.CONST dtypes.weakint [] 12
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [10, 44]
46 Ops.SHRINK dtypes.i32 [12, 45, 9]
47 Ops.LOAD dtypes.i32 [46]
48 Ops.INDEX dtypes.i32 [47, 16]
49 Ops.INDEX dtypes.i32 [47, 19]
50 Ops.INDEX dtypes.i32 [47, 22]
51 Ops.INDEX dtypes.i32 [47, 25]
52 Ops.STACK dtypes.i32 [17, 20, 23, 26, 30, 31, 32, 33, 39, 40, 41, 42, 48, 49, 50, 51]
53 Ops.CONST dtypes.weakint [] 31
54 Ops.CAST dtypes.i32 [53] dtypes.i32
55 Ops.SHR dtypes.i32 [52, 54]
56 Ops.XOR dtypes.i32 [52, 55]
57 Ops.CAST dtypes.u32 [56] dtypes.u32
58 Ops.CAST dtypes.u32 [55] dtypes.u32
59 Ops.SUB dtypes.u32 [57, 58]
60 Ops.CAST dtypes.i32 [59] dtypes.i32
61 Ops.CAST dtypes.u32 [60] dtypes.u32
62 Ops.CAST dtypes.u64 [61] dtypes.u64
63 Ops.CONST dtypes.weakint [] 2454267027
64 Ops.CAST dtypes.u64 [63] dtypes.u64
65 Ops.MUL dtypes.u64 [62, 64]
66 Ops.CONST dtypes.weakint [] 34
67 Ops.CAST dtypes.u64 [66] dtypes.u64
68 Ops.SHR dtypes.u64 [65, 67]
69 Ops.CAST dtypes.u32 [68] dtypes.u32
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.XOR dtypes.i32 [70, 55]
72 Ops.CAST dtypes.u32 [71] dtypes.u32
73 Ops.SUB dtypes.u32 [72, 58]
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.CAST dtypes.u32 [74] dtypes.u32
76 Ops.CAST dtypes.u32 [52] dtypes.u32
77 Ops.CONST dtypes.weakint [] 4294967289
78 Ops.CAST dtypes.u32 [77] dtypes.u32
79 Ops.MUL dtypes.u32 [75, 78]
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.CAST dtypes.u32 [80] dtypes.u32
82 Ops.ADD dtypes.u32 [76, 81]
83 Ops.CAST dtypes.i32 [82] dtypes.i32
84 Ops.CMPNE dtypes.bool [83, 16]
85 Ops.CMPLT dtypes.bool [52, 16]
86 Ops.AND dtypes.bool [84, 85]
87 Ops.CAST dtypes.i32 [86] dtypes.i32
88 Ops.CAST dtypes.u32 [87] dtypes.u32
89 Ops.SUB dtypes.u32 [75, 88]
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.CAST dtypes.u32 [90] dtypes.u32
92 Ops.PARAM dtypes.i32 [1] ParamArg(slot=2, dtype=dtypes.i32)
93 Ops.SHRINK dtypes.i32 [92, 10, 9]
94 Ops.LOAD dtypes.i32 [93]
95 Ops.INDEX dtypes.i32 [94, 16]
96 Ops.INDEX dtypes.i32 [94, 19]
97 Ops.INDEX dtypes.i32 [94, 22]
98 Ops.INDEX dtypes.i32 [94, 25]
99 Ops.SHRINK dtypes.i32 [92, 27, 9]
100 Ops.LOAD dtypes.i32 [99]
101 Ops.INDEX dtypes.i32 [100, 16]
102 Ops.INDEX dtypes.i32 [100, 19]
103 Ops.INDEX dtypes.i32 [100, 22]
104 Ops.INDEX dtypes.i32 [100, 25]
105 Ops.SHRINK dtypes.i32 [92, 36, 9]
106 Ops.LOAD dtypes.i32 [105]
107 Ops.INDEX dtypes.i32 [106, 16]
108 Ops.INDEX dtypes.i32 [106, 19]
109 Ops.INDEX dtypes.i32 [106, 22]
110 Ops.INDEX dtypes.i32 [106, 25]
111 Ops.SHRINK dtypes.i32 [92, 45, 9]
112 Ops.LOAD dtypes.i32 [111]
113 Ops.INDEX dtypes.i32 [112, 16]
114 Ops.INDEX dtypes.i32 [112, 19]
115 Ops.INDEX dtypes.i32 [112, 22]
116 Ops.INDEX dtypes.i32 [112, 25]
117 Ops.STACK dtypes.i32 [95, 96, 97, 98, 101, 102, 103, 104, 107, 108, 109, 110, 113, 114, 115, 116]
118 Ops.CAST dtypes.u32 [117] dtypes.u32
119 Ops.SHR dtypes.i32 [117, 54]
120 Ops.XOR dtypes.i32 [117, 119]
121 Ops.CAST dtypes.u32 [120] dtypes.u32
122 Ops.CAST dtypes.u32 [119] dtypes.u32
123 Ops.SUB dtypes.u32 [121, 122]
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.CAST dtypes.u32 [124] dtypes.u32
126 Ops.CAST dtypes.u64 [125] dtypes.u64
127 Ops.CONST dtypes.weakint [] 1717986919
128 Ops.CAST dtypes.u64 [127] dtypes.u64
129 Ops.MUL dtypes.u64 [126, 128]
130 Ops.CONST dtypes.weakint [] 33
131 Ops.CAST dtypes.u64 [130] dtypes.u64
132 Ops.SHR dtypes.u64 [129, 131]
133 Ops.CAST dtypes.u32 [132] dtypes.u32
134 Ops.CAST dtypes.i32 [133] dtypes.i32
135 Ops.XOR dtypes.i32 [134, 119]
136 Ops.CAST dtypes.u32 [135] dtypes.u32
137 Ops.SUB dtypes.u32 [136, 122]
138 Ops.CAST dtypes.i32 [137] dtypes.i32
139 Ops.CAST dtypes.u32 [138] dtypes.u32
140 Ops.CONST dtypes.weakint [] 4294967291
141 Ops.CAST dtypes.u32 [140] dtypes.u32
142 Ops.MUL dtypes.u32 [139, 141]
143 Ops.CAST dtypes.i32 [142] dtypes.i32
144 Ops.CAST dtypes.u32 [143] dtypes.u32
145 Ops.ADD dtypes.u32 [118, 144]
146 Ops.CAST dtypes.i32 [145] dtypes.i32
147 Ops.CAST dtypes.u32 [146] dtypes.u32
148 Ops.CMPNE dtypes.bool [146, 16]
149 Ops.CMPLT dtypes.bool [117, 16]
150 Ops.AND dtypes.bool [148, 149]
151 Ops.CONST dtypes.weakint [] 5
152 Ops.CAST dtypes.i32 [151] dtypes.i32
153 Ops.WHERE dtypes.i32 [150, 152, 16]
154 Ops.CAST dtypes.u32 [153] dtypes.u32
155 Ops.ADD dtypes.u32 [147, 154]
156 Ops.CAST dtypes.i32 [155] dtypes.i32
157 Ops.CAST dtypes.u32 [156] dtypes.u32
158 Ops.ADD dtypes.u32 [91, 157]
159 Ops.CAST dtypes.i32 [158] dtypes.i32
160 Ops.INDEX dtypes.i32 [159, 16]
161 Ops.INDEX dtypes.i32 [159, 19]
162 Ops.INDEX dtypes.i32 [159, 22]
163 Ops.INDEX dtypes.i32 [159, 25]
164 Ops.STACK dtypes.i32 [160, 161, 162, 163]
165 Ops.STORE dtypes.void [11, 164]
166 Ops.SHRINK dtypes.i32 [2, 27, 9]
167 Ops.INDEX dtypes.i32 [159, 9]
168 Ops.INDEX dtypes.i32 [159, 152]
169 Ops.CONST dtypes.weakint [] 6
170 Ops.CAST dtypes.i32 [169] dtypes.i32
171 Ops.INDEX dtypes.i32 [159, 170]
172 Ops.CONST dtypes.weakint [] 7
173 Ops.CAST dtypes.i32 [172] dtypes.i32
174 Ops.INDEX dtypes.i32 [159, 173]
175 Ops.STACK dtypes.i32 [167, 168, 171, 174]
176 Ops.STORE dtypes.void [166, 175]
177 Ops.SHRINK dtypes.i32 [2, 36, 9]
178 Ops.INDEX dtypes.i32 [159, 35]
179 Ops.CONST dtypes.weakint [] 9
180 Ops.CAST dtypes.i32 [179] dtypes.i32
181 Ops.INDEX dtypes.i32 [159, 180]
182 Ops.CONST dtypes.weakint [] 10
183 Ops.CAST dtypes.i32 [182] dtypes.i32
184 Ops.INDEX dtypes.i32 [159, 183]
185 Ops.CONST dtypes.weakint [] 11
186 Ops.CAST dtypes.i32 [185] dtypes.i32
187 Ops.INDEX dtypes.i32 [159, 186]
188 Ops.STACK dtypes.i32 [178, 181, 184, 187]
189 Ops.STORE dtypes.void [177, 188]
190 Ops.SHRINK dtypes.i32 [2, 45, 9]
191 Ops.INDEX dtypes.i32 [159, 44]
192 Ops.CONST dtypes.weakint [] 13
193 Ops.CAST dtypes.i32 [192] dtypes.i32
194 Ops.INDEX dtypes.i32 [159, 193]
195 Ops.CONST dtypes.weakint [] 14
196 Ops.CAST dtypes.i32 [195] dtypes.i32
197 Ops.INDEX dtypes.i32 [159, 196]
198 Ops.CONST dtypes.weakint [] 15
199 Ops.CAST dtypes.i32 [198] dtypes.i32
200 Ops.INDEX dtypes.i32 [159, 199]
201 Ops.STACK dtypes.i32 [191, 194, 197, 200]
202 Ops.STORE dtypes.void [190, 201]
203 Ops.AFTER dtypes.void [0, 165, 176, 189, 202]
204 Ops.END dtypes.void [203, 6]
205 Ops.SINK dtypes.void [204] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), optimized=True, split=(4, 3, 4))
206 Ops.CONST dtypes.weakint [] 40
207 Ops.PARAM dtypes.u8 [206] ParamArg(slot=0, dtype=dtypes.u8, name="args")
208 Ops.BITCAST dtypes.u64 [207] dtypes.u64
209 Ops.INDEX dtypes.u64 [208, 16]
210 Ops.LOAD dtypes.u64 [209]
211 Ops.REFPARAM dtypes.i32 [1, 210] ParamArg(slot=0, dtype=dtypes.i32)
212 Ops.BITCAST dtypes.i32 [207] dtypes.i32
213 Ops.INDEX dtypes.i32 [212, 170]
214 Ops.LOAD dtypes.i32 [213]
215 Ops.INDEX dtypes.i32 [212, 173]
216 Ops.LOAD dtypes.i32 [215]
217 Ops.SUB dtypes.i32 [216, 214]
218 Ops.RANGE dtypes.i32 [217] (AxisType.WEAK, 0)
219 Ops.ADD dtypes.i32 [214, 218]
220 Ops.SHL dtypes.i32 [219, 9]
221 Ops.SHRINK dtypes.i32 [211, 220, 9]
222 Ops.INDEX dtypes.u64 [208, 19]
223 Ops.LOAD dtypes.u64 [222]
224 Ops.REFPARAM dtypes.i32 [1, 223] ParamArg(slot=1, dtype=dtypes.i32)
225 Ops.SHRINK dtypes.i32 [224, 220, 9]
226 Ops.LOAD dtypes.i32 [225]
227 Ops.INDEX dtypes.i32 [226, 16]
228 Ops.INDEX dtypes.i32 [226, 19]
229 Ops.INDEX dtypes.i32 [226, 22]
230 Ops.INDEX dtypes.i32 [226, 25]
231 Ops.ADD dtypes.i32 [220, 9]
232 Ops.SHRINK dtypes.i32 [224, 231, 9]
233 Ops.LOAD dtypes.i32 [232]
234 Ops.INDEX dtypes.i32 [233, 16]
235 Ops.INDEX dtypes.i32 [233, 19]
236 Ops.INDEX dtypes.i32 [233, 22]
237 Ops.INDEX dtypes.i32 [233, 25]
238 Ops.ADD dtypes.i32 [220, 35]
239 Ops.SHRINK dtypes.i32 [224, 238, 9]
240 Ops.LOAD dtypes.i32 [239]
241 Ops.INDEX dtypes.i32 [240, 16]
242 Ops.INDEX dtypes.i32 [240, 19]
243 Ops.INDEX dtypes.i32 [240, 22]
244 Ops.INDEX dtypes.i32 [240, 25]
245 Ops.ADD dtypes.i32 [220, 44]
246 Ops.SHRINK dtypes.i32 [224, 245, 9]
247 Ops.LOAD dtypes.i32 [246]
248 Ops.INDEX dtypes.i32 [247, 16]
249 Ops.INDEX dtypes.i32 [247, 19]
250 Ops.INDEX dtypes.i32 [247, 22]
251 Ops.INDEX dtypes.i32 [247, 25]
252 Ops.STACK dtypes.i32 [227, 228, 229, 230, 234, 235, 236, 237, 241, 242, 243, 244, 248, 249, 250, 251]
253 Ops.SHR dtypes.i32 [252, 54]
254 Ops.XOR dtypes.i32 [252, 253]
255 Ops.CAST dtypes.u32 [254] dtypes.u32
256 Ops.CAST dtypes.u32 [253] dtypes.u32
257 Ops.SUB dtypes.u32 [255, 256]
258 Ops.CAST dtypes.i32 [257] dtypes.i32
259 Ops.CAST dtypes.u32 [258] dtypes.u32
260 Ops.CAST dtypes.u64 [259] dtypes.u64
261 Ops.MUL dtypes.u64 [260, 64]
262 Ops.SHR dtypes.u64 [261, 67]
263 Ops.CAST dtypes.u32 [262] dtypes.u32
264 Ops.CAST dtypes.i32 [263] dtypes.i32
265 Ops.XOR dtypes.i32 [264, 253]
266 Ops.CAST dtypes.u32 [265] dtypes.u32
267 Ops.SUB dtypes.u32 [266, 256]
268 Ops.CAST dtypes.i32 [267] dtypes.i32
269 Ops.CAST dtypes.u32 [268] dtypes.u32
270 Ops.CAST dtypes.u32 [252] dtypes.u32
271 Ops.MUL dtypes.u32 [269, 78]
272 Ops.CAST dtypes.i32 [271] dtypes.i32
273 Ops.CAST dtypes.u32 [272] dtypes.u32
274 Ops.ADD dtypes.u32 [270, 273]
275 Ops.CAST dtypes.i32 [274] dtypes.i32
276 Ops.CMPNE dtypes.bool [275, 16]
277 Ops.CMPLT dtypes.bool [252, 16]
278 Ops.AND dtypes.bool [276, 277]
279 Ops.CAST dtypes.i32 [278] dtypes.i32
280 Ops.CAST dtypes.u32 [279] dtypes.u32
281 Ops.SUB dtypes.u32 [269, 280]
282 Ops.CAST dtypes.i32 [281] dtypes.i32
283 Ops.CAST dtypes.u32 [282] dtypes.u32
284 Ops.INDEX dtypes.u64 [208, 22]
285 Ops.LOAD dtypes.u64 [284]
286 Ops.REFPARAM dtypes.i32 [1, 285] ParamArg(slot=2, dtype=dtypes.i32)
287 Ops.SHRINK dtypes.i32 [286, 220, 9]
288 Ops.LOAD dtypes.i32 [287]
289 Ops.INDEX dtypes.i32 [288, 16]
290 Ops.INDEX dtypes.i32 [288, 19]
291 Ops.INDEX dtypes.i32 [288, 22]
292 Ops.INDEX dtypes.i32 [288, 25]
293 Ops.SHRINK dtypes.i32 [286, 231, 9]
294 Ops.LOAD dtypes.i32 [293]
295 Ops.INDEX dtypes.i32 [294, 16]
296 Ops.INDEX dtypes.i32 [294, 19]
297 Ops.INDEX dtypes.i32 [294, 22]
298 Ops.INDEX dtypes.i32 [294, 25]
299 Ops.SHRINK dtypes.i32 [286, 238, 9]
300 Ops.LOAD dtypes.i32 [299]
301 Ops.INDEX dtypes.i32 [300, 16]
302 Ops.INDEX dtypes.i32 [300, 19]
303 Ops.INDEX dtypes.i32 [300, 22]
304 Ops.INDEX dtypes.i32 [300, 25]
305 Ops.SHRINK dtypes.i32 [286, 245, 9]
306 Ops.LOAD dtypes.i32 [305]
307 Ops.INDEX dtypes.i32 [306, 16]
308 Ops.INDEX dtypes.i32 [306, 19]
309 Ops.INDEX dtypes.i32 [306, 22]
310 Ops.INDEX dtypes.i32 [306, 25]
311 Ops.STACK dtypes.i32 [289, 290, 291, 292, 295, 296, 297, 298, 301, 302, 303, 304, 307, 308, 309, 310]
312 Ops.CAST dtypes.u32 [311] dtypes.u32
313 Ops.SHR dtypes.i32 [311, 54]
314 Ops.XOR dtypes.i32 [311, 313]
315 Ops.CAST dtypes.u32 [314] dtypes.u32
316 Ops.CAST dtypes.u32 [313] dtypes.u32
317 Ops.SUB dtypes.u32 [315, 316]
318 Ops.CAST dtypes.i32 [317] dtypes.i32
319 Ops.CAST dtypes.u32 [318] dtypes.u32
320 Ops.CAST dtypes.u64 [319] dtypes.u64
321 Ops.MUL dtypes.u64 [320, 128]
322 Ops.SHR dtypes.u64 [321, 131]
323 Ops.CAST dtypes.u32 [322] dtypes.u32
324 Ops.CAST dtypes.i32 [323] dtypes.i32
325 Ops.XOR dtypes.i32 [324, 313]
326 Ops.CAST dtypes.u32 [325] dtypes.u32
327 Ops.SUB dtypes.u32 [326, 316]
328 Ops.CAST dtypes.i32 [327] dtypes.i32
329 Ops.CAST dtypes.u32 [328] dtypes.u32
330 Ops.MUL dtypes.u32 [329, 141]
331 Ops.CAST dtypes.i32 [330] dtypes.i32
332 Ops.CAST dtypes.u32 [331] dtypes.u32
333 Ops.ADD dtypes.u32 [312, 332]
334 Ops.CAST dtypes.i32 [333] dtypes.i32
335 Ops.CAST dtypes.u32 [334] dtypes.u32
336 Ops.CMPNE dtypes.bool [334, 16]
337 Ops.CMPLT dtypes.bool [311, 16]
338 Ops.AND dtypes.bool [336, 337]
339 Ops.WHERE dtypes.i32 [338, 152, 16]
340 Ops.CAST dtypes.u32 [339] dtypes.u32
341 Ops.ADD dtypes.u32 [335, 340]
342 Ops.CAST dtypes.i32 [341] dtypes.i32
343 Ops.CAST dtypes.u32 [342] dtypes.u32
344 Ops.ADD dtypes.u32 [283, 343]
345 Ops.CAST dtypes.i32 [344] dtypes.i32
346 Ops.INDEX dtypes.i32 [345, 16]
347 Ops.INDEX dtypes.i32 [345, 19]
348 Ops.INDEX dtypes.i32 [345, 22]
349 Ops.INDEX dtypes.i32 [345, 25]
350 Ops.STACK dtypes.i32 [346, 347, 348, 349]
351 Ops.STORE dtypes.void [221, 350]
352 Ops.SHRINK dtypes.i32 [211, 231, 9]
353 Ops.INDEX dtypes.i32 [345, 9]
354 Ops.INDEX dtypes.i32 [345, 152]
355 Ops.INDEX dtypes.i32 [345, 170]
356 Ops.INDEX dtypes.i32 [345, 173]
357 Ops.STACK dtypes.i32 [353, 354, 355, 356]
358 Ops.STORE dtypes.void [352, 357]
359 Ops.SHRINK dtypes.i32 [211, 238, 9]
360 Ops.INDEX dtypes.i32 [345, 35]
361 Ops.INDEX dtypes.i32 [345, 180]
362 Ops.INDEX dtypes.i32 [345, 183]
363 Ops.INDEX dtypes.i32 [345, 186]
364 Ops.STACK dtypes.i32 [360, 361, 362, 363]
365 Ops.STORE dtypes.void [359, 364]
366 Ops.SHRINK dtypes.i32 [211, 245, 9]
367 Ops.INDEX dtypes.i32 [345, 44]
368 Ops.INDEX dtypes.i32 [345, 193]
369 Ops.INDEX dtypes.i32 [345, 196]
370 Ops.INDEX dtypes.i32 [345, 199]
371 Ops.STACK dtypes.i32 [367, 368, 369, 370]
372 Ops.STORE dtypes.void [366, 371]
373 Ops.AFTER dtypes.void [0, 351, 358, 365, 372]
374 Ops.END dtypes.void [373, 218]
375 Ops.SINK dtypes.void [374] KernelInfo(name="E_4_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.UPCAST)),), estimates=Estimates(ops=1792, lds=768, mem=768), optimized=True, split=(4, 3, 4))
376 Ops.LINEAR dtypes.void [206, 207, 208, 15, 16, 209, 210, 212, 169, 170, 213, 214, 172, 173, 215, 216, 18, 19, 222, 223, 21, 22, 284, 285, 0, 1, 211, 217, 8, 9, 224, 24, 25, 34, 35, 43, 44, 53, 54, 63, 64, 66, 67, 77, 78, 286, 127, 128, 130, 131, 140, 141, 151, 152, 179, 180, 182, 183, 185, 186, 192, 193, 195, 196, 198, 199, 218, 219, 220, 225, 226, 231, 232, 233, 238, 239, 240, 245, 246, 247, 287, 288, 293, 294, 299, 300, 305, 306, 221, 227, 228, 229, 230, 234, 235, 236, 237, 241, 242, 243, 244, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 289, 290, 291, 292, 295, 296, 297, 298, 301, 302, 303, 304, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 352, 353, 354, 355, 356, 357, 359, 360, 361, 362, 363, 364, 366, 367, 368, 369, 370, 371, 351, 358, 365, 372, 373, 374, 375]
377 Ops.SOURCE dtypes.void [] "typedef int int4 __attribute__((aligned(4),ext_vector_type(4)));\ntypedef int int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned int unsigned_int16 __attribute__((aligned(4),ext_vector_type(16)));\ntypedef unsigned long unsigned_long16 __attribute__((aligned(8),ext_vector_type(16)));\n__attribute__((min_vector_width(512))) void E_4_16(unsigned char* restrict args_40) {\n  unsigned long val0 = (*(((unsigned long*)(args_40))+0));\n  int val1 = (*(((int*)(args_40))+6));\n  int val2 = (*(((int*)(args_40))+7));\n  unsigned long val3 = (*(((unsigned long*)(args_40))+1));\n  unsigned long val4 = (*(((unsigned long*)(args_40))+2));\n  for (int Lidx0 = 0; Lidx0 < (val2-val1); Lidx0++) {\n    int alu0 = ((val1+Lidx0)<<4);\n    int4 val5 = (*((int4*)((((int*)(val3))+alu0))));\n    int alu1 = (alu0+4);\n    int4 val6 = (*((int4*)((((int*)(val3))+alu1))));\n    int alu2 = (alu0+8);\n    int4 val7 = (*((int4*)((((int*)(val3))+alu2))));\n    int alu3 = (alu0+12);\n    int4 val8 = (*((int4*)((((int*)(val3))+alu3))));\n    int4 val9 = (*((int4*)((((int*)(val4))+alu0))));\n    int4 val10 = (*((int4*)((((int*)(val4))+alu1))));\n    int4 val11 = (*((int4*)((((int*)(val4))+alu2))));\n    int4 val12 = (*((int4*)((((int*)(val4))+alu3))));\n    int16 cast0 = (int16){val5[0],val5[1],val5[2],val5[3],val6[0],val6[1],val6[2],val6[3],val7[0],val7[1],val7[2],val7[3],val8[0],val8[1],val8[2],val8[3]};\n    int16 alu4 = (cast0>>31);\n    unsigned_int16 cast1 = __builtin_convertvector((cast0^alu4), unsigned_int16);\n    unsigned_int16 cast2 = __builtin_convertvector(alu4, unsigned_int16);\n    int16 cast3 = __builtin_convertvector((cast1-cast2), int16);\n    unsigned_int16 cast4 = __builtin_convertvector(cast3, unsigned_int16);\n    unsigned_long16 cast5 = __builtin_convertvector(cast4, unsigned_long16);\n    unsigned_int16 cast6 = __builtin_convertvector(((cast5*2454267027ul)>>34ul), unsigned_int16);\n    int16 cast7 = __builtin_convertvector(cast6, int16);\n    unsigned_int16 cast8 = __builtin_convertvector((cast7^alu4), unsigned_int16);\n    int16 cast9 = __builtin_convertvector((cast8-cast2), int16);\n    unsigned_int16 cast10 = __builtin_convertvector(cast9, unsigned_int16);\n    unsigned_int16 cast11 = __builtin_convertvector(cast0, unsigned_int16);\n    int16 cast12 = __builtin_convertvector((cast10*4294967289u), int16);\n    unsigned_int16 cast13 = __builtin_convertvector(cast12, unsigned_int16);\n    int16 cast14 = __builtin_convertvector((cast11+cast13), int16);\n    int16 cast15 = __builtin_convertvector((((cast14!=0)&(cast0<0))&1), int16);\n    unsigned_int16 cast16 = __builtin_convertvector(cast15, unsigned_int16);\n    int16 cast17 = __builtin_convertvector((cast10-cast16), int16);\n    unsigned_int16 cast18 = __builtin_convertvector(cast17, unsigned_int16);\n    int16 cast19 = (int16){val9[0],val9[1],val9[2],val9[3],val10[0],val10[1],val10[2],val10[3],val11[0],val11[1],val11[2],val11[3],val12[0],val12[1],val12[2],val12[3]};\n    unsigned_int16 cast20 = __builtin_convertvector(cast19, unsigned_int16);\n    int16 alu5 = (cast19>>31);\n    unsigned_int16 cast21 = __builtin_convertvector((cast19^alu5), unsigned_int16);\n    unsigned_int16 cast22 = __builtin_convertvector(alu5, unsigned_int16);\n    int16 cast23 = __builtin_convertvector((cast21-cast22), int16);\n    unsigned_int16 cast24 = __builtin_convertvector(cast23, unsigned_int16);\n    unsigned_long16 cast25 = __builtin_convertvector(cast24, unsigned_long16);\n    unsigned_int16 cast26 = __builtin_convertvector(((cast25*1717986919ul)>>33ul), unsigned_int16);\n    int16 cast27 = __builtin_convertvector(cast26, int16);\n    unsigned_int16 cast28 = __builtin_convertvector((cast27^alu5), unsigned_int16);\n    int16 cast29 = __builtin_convertvector((cast28-cast22), int16);\n    unsigned_int16 cast30 = __builtin_convertvector(cast29, unsigned_int16);\n    int16 cast31 = __builtin_convertvector((cast30*4294967291u), int16);\n    unsigned_int16 cast32 = __builtin_convertvector(cast31, unsigned_int16);\n    int16 cast33 = __builtin_convertvector((cast20+cast32), int16);\n    unsigned_int16 cast34 = __builtin_convertvector(cast33, unsigned_int16);\n    int16 alu6 = (((cast33!=0)&(cast19<0))?((int16)(5)):0);\n    unsigned_int16 cast35 = __builtin_convertvector(alu6, unsigned_int16);\n    int16 cast36 = __builtin_convertvector((cast34+cast35), int16);\n    unsigned_int16 cast37 = __builtin_convertvector(cast36, unsigned_int16);\n    int16 cast38 = __builtin_convertvector((cast18+cast37), int16);\n    *((int4*)((((int*)(val0))+alu0))) = ((int4)__builtin_shufflevector(cast38, cast38, 0, 1, 2, 3));\n    *((int4*)((((int*)(val0))+alu1))) = ((int4)__builtin_shufflevector(cast38, cast38, 4, 5, 6, 7));\n    *((int4*)((((int*)(val0))+alu2))) = ((int4)__builtin_shufflevector(cast38, cast38, 8, 9, 10, 11));\n    *((int4*)((((int*)(val0))+alu3))) = ((int4)__builtin_shufflevector(cast38, cast38, 12, 13, 14, 15));\n  }\n}\n"
378 Ops.PROGRAM dtypes.void [375, 376, 377] ProgramInfo(global_size=(4, 1, 1), params=(%2, %12, %92, %3, %4), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CPU", renderer="CLANG", arch="x86_64,x86-64"))
379 Ops.SINK dtypes.void [205, 378]

