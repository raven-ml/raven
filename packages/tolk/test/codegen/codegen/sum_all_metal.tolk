# tolk D89 D487 D563 D735 golden=5f73ad4eb589bd01eb14a05dd8cedb3f
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 32
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
16 Ops.AFTER dtypes.f32 [15, 4]
17 Ops.INDEX dtypes.f32 [16, 7]
18 Ops.CONST dtypes.weakfloat [] 0.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [17, 19]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [15, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 7]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 4096
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.CONST dtypes.weakint [] 10
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [23, 30]
32 Ops.ADD dtypes.i32 [31, 4]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.ADD dtypes.i32 [32, 3]
36 Ops.INDEX dtypes.f32 [28, 35]
37 Ops.LOAD dtypes.f32 [36]
38 Ops.ADD dtypes.f32 [34, 37]
39 Ops.CONST dtypes.weakint [] 64
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [32, 40]
42 Ops.INDEX dtypes.f32 [28, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.ADD dtypes.f32 [38, 43]
45 Ops.CONST dtypes.weakint [] 96
46 Ops.CAST dtypes.i32 [45] dtypes.i32
47 Ops.ADD dtypes.i32 [32, 46]
48 Ops.INDEX dtypes.f32 [28, 47]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.ADD dtypes.f32 [44, 49]
51 Ops.CONST dtypes.weakint [] 128
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [32, 52]
54 Ops.INDEX dtypes.f32 [28, 53]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.ADD dtypes.f32 [50, 55]
57 Ops.CONST dtypes.weakint [] 160
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [32, 58]
60 Ops.INDEX dtypes.f32 [28, 59]
61 Ops.LOAD dtypes.f32 [60]
62 Ops.ADD dtypes.f32 [56, 61]
63 Ops.CONST dtypes.weakint [] 192
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [32, 64]
66 Ops.INDEX dtypes.f32 [28, 65]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.ADD dtypes.f32 [62, 67]
69 Ops.CONST dtypes.weakint [] 224
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [32, 70]
72 Ops.INDEX dtypes.f32 [28, 71]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.ADD dtypes.f32 [68, 73]
75 Ops.CONST dtypes.weakint [] 256
76 Ops.CAST dtypes.i32 [75] dtypes.i32
77 Ops.ADD dtypes.i32 [32, 76]
78 Ops.INDEX dtypes.f32 [28, 77]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.ADD dtypes.f32 [74, 79]
81 Ops.CONST dtypes.weakint [] 288
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [32, 82]
84 Ops.INDEX dtypes.f32 [28, 83]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.ADD dtypes.f32 [80, 85]
87 Ops.CONST dtypes.weakint [] 320
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [32, 88]
90 Ops.INDEX dtypes.f32 [28, 89]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [86, 91]
93 Ops.CONST dtypes.weakint [] 352
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.ADD dtypes.i32 [32, 94]
96 Ops.INDEX dtypes.f32 [28, 95]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.ADD dtypes.f32 [92, 97]
99 Ops.CONST dtypes.weakint [] 384
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.ADD dtypes.i32 [32, 100]
102 Ops.INDEX dtypes.f32 [28, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.ADD dtypes.f32 [98, 103]
105 Ops.CONST dtypes.weakint [] 416
106 Ops.CAST dtypes.i32 [105] dtypes.i32
107 Ops.ADD dtypes.i32 [32, 106]
108 Ops.INDEX dtypes.f32 [28, 107]
109 Ops.LOAD dtypes.f32 [108]
110 Ops.ADD dtypes.f32 [104, 109]
111 Ops.CONST dtypes.weakint [] 448
112 Ops.CAST dtypes.i32 [111] dtypes.i32
113 Ops.ADD dtypes.i32 [32, 112]
114 Ops.INDEX dtypes.f32 [28, 113]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.ADD dtypes.f32 [110, 115]
117 Ops.CONST dtypes.weakint [] 480
118 Ops.CAST dtypes.i32 [117] dtypes.i32
119 Ops.ADD dtypes.i32 [32, 118]
120 Ops.INDEX dtypes.f32 [28, 119]
121 Ops.LOAD dtypes.f32 [120]
122 Ops.ADD dtypes.f32 [116, 121]
123 Ops.CONST dtypes.weakint [] 512
124 Ops.CAST dtypes.i32 [123] dtypes.i32
125 Ops.ADD dtypes.i32 [32, 124]
126 Ops.INDEX dtypes.f32 [28, 125]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.ADD dtypes.f32 [122, 127]
129 Ops.CONST dtypes.weakint [] 544
130 Ops.CAST dtypes.i32 [129] dtypes.i32
131 Ops.ADD dtypes.i32 [32, 130]
132 Ops.INDEX dtypes.f32 [28, 131]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.ADD dtypes.f32 [128, 133]
135 Ops.CONST dtypes.weakint [] 576
136 Ops.CAST dtypes.i32 [135] dtypes.i32
137 Ops.ADD dtypes.i32 [32, 136]
138 Ops.INDEX dtypes.f32 [28, 137]
139 Ops.LOAD dtypes.f32 [138]
140 Ops.ADD dtypes.f32 [134, 139]
141 Ops.CONST dtypes.weakint [] 608
142 Ops.CAST dtypes.i32 [141] dtypes.i32
143 Ops.ADD dtypes.i32 [32, 142]
144 Ops.INDEX dtypes.f32 [28, 143]
145 Ops.LOAD dtypes.f32 [144]
146 Ops.ADD dtypes.f32 [140, 145]
147 Ops.CONST dtypes.weakint [] 640
148 Ops.CAST dtypes.i32 [147] dtypes.i32
149 Ops.ADD dtypes.i32 [32, 148]
150 Ops.INDEX dtypes.f32 [28, 149]
151 Ops.LOAD dtypes.f32 [150]
152 Ops.ADD dtypes.f32 [146, 151]
153 Ops.CONST dtypes.weakint [] 672
154 Ops.CAST dtypes.i32 [153] dtypes.i32
155 Ops.ADD dtypes.i32 [32, 154]
156 Ops.INDEX dtypes.f32 [28, 155]
157 Ops.LOAD dtypes.f32 [156]
158 Ops.ADD dtypes.f32 [152, 157]
159 Ops.CONST dtypes.weakint [] 704
160 Ops.CAST dtypes.i32 [159] dtypes.i32
161 Ops.ADD dtypes.i32 [32, 160]
162 Ops.INDEX dtypes.f32 [28, 161]
163 Ops.LOAD dtypes.f32 [162]
164 Ops.ADD dtypes.f32 [158, 163]
165 Ops.CONST dtypes.weakint [] 736
166 Ops.CAST dtypes.i32 [165] dtypes.i32
167 Ops.ADD dtypes.i32 [32, 166]
168 Ops.INDEX dtypes.f32 [28, 167]
169 Ops.LOAD dtypes.f32 [168]
170 Ops.ADD dtypes.f32 [164, 169]
171 Ops.CONST dtypes.weakint [] 768
172 Ops.CAST dtypes.i32 [171] dtypes.i32
173 Ops.ADD dtypes.i32 [32, 172]
174 Ops.INDEX dtypes.f32 [28, 173]
175 Ops.LOAD dtypes.f32 [174]
176 Ops.ADD dtypes.f32 [170, 175]
177 Ops.CONST dtypes.weakint [] 800
178 Ops.CAST dtypes.i32 [177] dtypes.i32
179 Ops.ADD dtypes.i32 [32, 178]
180 Ops.INDEX dtypes.f32 [28, 179]
181 Ops.LOAD dtypes.f32 [180]
182 Ops.ADD dtypes.f32 [176, 181]
183 Ops.CONST dtypes.weakint [] 832
184 Ops.CAST dtypes.i32 [183] dtypes.i32
185 Ops.ADD dtypes.i32 [32, 184]
186 Ops.INDEX dtypes.f32 [28, 185]
187 Ops.LOAD dtypes.f32 [186]
188 Ops.ADD dtypes.f32 [182, 187]
189 Ops.CONST dtypes.weakint [] 864
190 Ops.CAST dtypes.i32 [189] dtypes.i32
191 Ops.ADD dtypes.i32 [32, 190]
192 Ops.INDEX dtypes.f32 [28, 191]
193 Ops.LOAD dtypes.f32 [192]
194 Ops.ADD dtypes.f32 [188, 193]
195 Ops.CONST dtypes.weakint [] 896
196 Ops.CAST dtypes.i32 [195] dtypes.i32
197 Ops.ADD dtypes.i32 [32, 196]
198 Ops.INDEX dtypes.f32 [28, 197]
199 Ops.LOAD dtypes.f32 [198]
200 Ops.ADD dtypes.f32 [194, 199]
201 Ops.CONST dtypes.weakint [] 928
202 Ops.CAST dtypes.i32 [201] dtypes.i32
203 Ops.ADD dtypes.i32 [32, 202]
204 Ops.INDEX dtypes.f32 [28, 203]
205 Ops.LOAD dtypes.f32 [204]
206 Ops.ADD dtypes.f32 [200, 205]
207 Ops.CONST dtypes.weakint [] 960
208 Ops.CAST dtypes.i32 [207] dtypes.i32
209 Ops.ADD dtypes.i32 [32, 208]
210 Ops.INDEX dtypes.f32 [28, 209]
211 Ops.LOAD dtypes.f32 [210]
212 Ops.ADD dtypes.f32 [206, 211]
213 Ops.CONST dtypes.weakint [] 992
214 Ops.CAST dtypes.i32 [213] dtypes.i32
215 Ops.ADD dtypes.i32 [32, 214]
216 Ops.INDEX dtypes.f32 [28, 215]
217 Ops.LOAD dtypes.f32 [216]
218 Ops.ADD dtypes.f32 [212, 217]
219 Ops.ADD dtypes.f32 [26, 218]
220 Ops.STORE dtypes.void [25, 219]
221 Ops.END dtypes.void [220, 23]
222 Ops.AFTER dtypes.f32 [15, 221]
223 Ops.INDEX dtypes.f32 [222, 7]
224 Ops.LOAD dtypes.f32 [223]
225 Ops.STORE dtypes.void [14, 224]
226 Ops.BARRIER dtypes.void [225]
227 Ops.AFTER dtypes.i32 [12, 4, 226]
228 Ops.AFTER dtypes.i32 [227, 221]
229 Ops.RANGE dtypes.i32 [228] (AxisType.LOOP, 102)
230 Ops.AFTER dtypes.f32 [9, 229]
231 Ops.INDEX dtypes.f32 [230, 7]
232 Ops.STORE dtypes.void [231, 19]
233 Ops.AFTER dtypes.i32 [3, 229]
234 Ops.AFTER dtypes.i32 [233, 229]
235 Ops.RANGE dtypes.i32 [234] (AxisType.WEAK, 101)
236 Ops.AFTER dtypes.f32 [9, 232, 235]
237 Ops.INDEX dtypes.f32 [236, 7]
238 Ops.LOAD dtypes.f32 [237]
239 Ops.AFTER dtypes.f32 [13, 226]
240 Ops.INDEX dtypes.f32 [239, 235]
241 Ops.LOAD dtypes.f32 [240]
242 Ops.ADD dtypes.f32 [238, 241]
243 Ops.STORE dtypes.void [237, 242]
244 Ops.END dtypes.void [243, 235]
245 Ops.AFTER dtypes.f32 [9, 244]
246 Ops.INDEX dtypes.f32 [245, 7]
247 Ops.LOAD dtypes.f32 [246]
248 Ops.STORE dtypes.void [8, 247]
249 Ops.END dtypes.void [248, 229]
250 Ops.SINK dtypes.void [249] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), optimized=True)
251 Ops.IF dtypes.void [10]
252 Ops.ENDIF dtypes.void [251]
253 Ops.SINK dtypes.void [252] KernelInfo(name="r_32_4_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(32, AxisType.UPCAST))), estimates=Estimates(ops=5152, lds=20736, mem=16388), optimized=True)
254 Ops.CONST dtypes.weakint [] 16
255 Ops.PARAM dtypes.u8 [254] ParamArg(slot=0, dtype=dtypes.u8, name="args")
256 Ops.BITCAST dtypes.u64 [255] dtypes.u64
257 Ops.INDEX dtypes.u64 [256, 11]
258 Ops.LOAD dtypes.u64 [257]
259 Ops.REFPARAM dtypes.f32 [27, 258] ParamArg(slot=1, dtype=dtypes.f32)
260 Ops.INDEX dtypes.f32 [259, 32]
261 Ops.LOAD dtypes.f32 [260]
262 Ops.INDEX dtypes.f32 [259, 35]
263 Ops.LOAD dtypes.f32 [262]
264 Ops.INDEX dtypes.f32 [259, 41]
265 Ops.LOAD dtypes.f32 [264]
266 Ops.INDEX dtypes.f32 [259, 47]
267 Ops.LOAD dtypes.f32 [266]
268 Ops.INDEX dtypes.f32 [259, 53]
269 Ops.LOAD dtypes.f32 [268]
270 Ops.INDEX dtypes.f32 [259, 59]
271 Ops.LOAD dtypes.f32 [270]
272 Ops.INDEX dtypes.f32 [259, 65]
273 Ops.LOAD dtypes.f32 [272]
274 Ops.INDEX dtypes.f32 [259, 71]
275 Ops.LOAD dtypes.f32 [274]
276 Ops.INDEX dtypes.f32 [259, 77]
277 Ops.LOAD dtypes.f32 [276]
278 Ops.INDEX dtypes.f32 [259, 83]
279 Ops.LOAD dtypes.f32 [278]
280 Ops.INDEX dtypes.f32 [259, 89]
281 Ops.LOAD dtypes.f32 [280]
282 Ops.INDEX dtypes.f32 [259, 95]
283 Ops.LOAD dtypes.f32 [282]
284 Ops.INDEX dtypes.f32 [259, 101]
285 Ops.LOAD dtypes.f32 [284]
286 Ops.INDEX dtypes.f32 [259, 107]
287 Ops.LOAD dtypes.f32 [286]
288 Ops.INDEX dtypes.f32 [259, 113]
289 Ops.LOAD dtypes.f32 [288]
290 Ops.INDEX dtypes.f32 [259, 119]
291 Ops.LOAD dtypes.f32 [290]
292 Ops.INDEX dtypes.f32 [259, 125]
293 Ops.LOAD dtypes.f32 [292]
294 Ops.INDEX dtypes.f32 [259, 131]
295 Ops.LOAD dtypes.f32 [294]
296 Ops.INDEX dtypes.f32 [259, 137]
297 Ops.LOAD dtypes.f32 [296]
298 Ops.INDEX dtypes.f32 [259, 143]
299 Ops.LOAD dtypes.f32 [298]
300 Ops.INDEX dtypes.f32 [259, 149]
301 Ops.LOAD dtypes.f32 [300]
302 Ops.INDEX dtypes.f32 [259, 155]
303 Ops.LOAD dtypes.f32 [302]
304 Ops.INDEX dtypes.f32 [259, 161]
305 Ops.LOAD dtypes.f32 [304]
306 Ops.INDEX dtypes.f32 [259, 167]
307 Ops.LOAD dtypes.f32 [306]
308 Ops.INDEX dtypes.f32 [259, 173]
309 Ops.LOAD dtypes.f32 [308]
310 Ops.INDEX dtypes.f32 [259, 179]
311 Ops.LOAD dtypes.f32 [310]
312 Ops.INDEX dtypes.f32 [259, 185]
313 Ops.LOAD dtypes.f32 [312]
314 Ops.INDEX dtypes.f32 [259, 191]
315 Ops.LOAD dtypes.f32 [314]
316 Ops.INDEX dtypes.f32 [259, 197]
317 Ops.LOAD dtypes.f32 [316]
318 Ops.INDEX dtypes.f32 [259, 203]
319 Ops.LOAD dtypes.f32 [318]
320 Ops.INDEX dtypes.f32 [259, 209]
321 Ops.LOAD dtypes.f32 [320]
322 Ops.INDEX dtypes.f32 [259, 215]
323 Ops.LOAD dtypes.f32 [322]
324 Ops.ADD dtypes.f32 [261, 263]
325 Ops.ADD dtypes.f32 [324, 265]
326 Ops.ADD dtypes.f32 [325, 267]
327 Ops.ADD dtypes.f32 [326, 269]
328 Ops.ADD dtypes.f32 [327, 271]
329 Ops.ADD dtypes.f32 [328, 273]
330 Ops.ADD dtypes.f32 [329, 275]
331 Ops.ADD dtypes.f32 [330, 277]
332 Ops.ADD dtypes.f32 [331, 279]
333 Ops.ADD dtypes.f32 [332, 281]
334 Ops.ADD dtypes.f32 [333, 283]
335 Ops.ADD dtypes.f32 [334, 285]
336 Ops.ADD dtypes.f32 [335, 287]
337 Ops.ADD dtypes.f32 [336, 289]
338 Ops.ADD dtypes.f32 [337, 291]
339 Ops.ADD dtypes.f32 [338, 293]
340 Ops.ADD dtypes.f32 [339, 295]
341 Ops.ADD dtypes.f32 [340, 297]
342 Ops.ADD dtypes.f32 [341, 299]
343 Ops.ADD dtypes.f32 [342, 301]
344 Ops.ADD dtypes.f32 [343, 303]
345 Ops.ADD dtypes.f32 [344, 305]
346 Ops.ADD dtypes.f32 [345, 307]
347 Ops.ADD dtypes.f32 [346, 309]
348 Ops.ADD dtypes.f32 [347, 311]
349 Ops.ADD dtypes.f32 [348, 313]
350 Ops.ADD dtypes.f32 [349, 315]
351 Ops.ADD dtypes.f32 [350, 317]
352 Ops.ADD dtypes.f32 [351, 319]
353 Ops.ADD dtypes.f32 [352, 321]
354 Ops.ADD dtypes.f32 [353, 323]
355 Ops.ADD dtypes.f32 [26, 354]
356 Ops.STORE dtypes.void [25, 355]
357 Ops.END dtypes.void [356, 23]
358 Ops.INDEX dtypes.u64 [256, 7]
359 Ops.LOAD dtypes.u64 [358]
360 Ops.AFTER dtypes.f32 [15, 357]
361 Ops.INDEX dtypes.f32 [360, 7]
362 Ops.LOAD dtypes.f32 [361]
363 Ops.REFPARAM dtypes.f32 [0, 359] ParamArg(slot=0, dtype=dtypes.f32)
364 Ops.AFTER dtypes.f32 [363, 4]
365 Ops.INDEX dtypes.f32 [364, 7]
366 Ops.STORE dtypes.void [14, 362]
367 Ops.BARRIER dtypes.void [366]
368 Ops.AFTER dtypes.f32 [13, 367]
369 Ops.AFTER dtypes.i32 [7, 251]
370 Ops.AFTER dtypes.f32 [9, 369]
371 Ops.INDEX dtypes.f32 [370, 7]
372 Ops.AFTER dtypes.i32 [3, 369]
373 Ops.AFTER dtypes.i32 [372, 369]
374 Ops.STORE dtypes.void [371, 19]
375 Ops.RANGE dtypes.i32 [373] (AxisType.WEAK, 101)
376 Ops.AFTER dtypes.f32 [9, 374, 375]
377 Ops.INDEX dtypes.f32 [376, 7]
378 Ops.LOAD dtypes.f32 [377]
379 Ops.INDEX dtypes.f32 [368, 375]
380 Ops.LOAD dtypes.f32 [379]
381 Ops.ADD dtypes.f32 [378, 380]
382 Ops.STORE dtypes.void [377, 381]
383 Ops.END dtypes.void [382, 375]
384 Ops.AFTER dtypes.f32 [9, 383]
385 Ops.INDEX dtypes.f32 [384, 7]
386 Ops.LOAD dtypes.f32 [385]
387 Ops.STORE dtypes.void [365, 386]
388 Ops.LINEAR dtypes.void [254, 255, 0, 9, 15, 2, 13, 256, 11, 257, 258, 6, 7, 3, 4, 16, 17, 18, 19, 21, 22, 27, 259, 29, 30, 39, 40, 45, 46, 51, 52, 57, 58, 63, 64, 69, 70, 75, 76, 81, 82, 87, 88, 93, 94, 99, 100, 105, 106, 111, 112, 117, 118, 123, 124, 129, 130, 135, 136, 141, 142, 147, 148, 153, 154, 159, 160, 165, 166, 171, 172, 177, 178, 183, 184, 189, 190, 195, 196, 201, 202, 207, 208, 213, 214, 20, 23, 24, 25, 26, 31, 32, 260, 261, 35, 262, 263, 41, 264, 265, 47, 266, 267, 53, 268, 269, 59, 270, 271, 65, 272, 273, 71, 274, 275, 77, 276, 277, 83, 278, 279, 89, 280, 281, 95, 282, 283, 101, 284, 285, 107, 286, 287, 113, 288, 289, 119, 290, 291, 125, 292, 293, 131, 294, 295, 137, 296, 297, 143, 298, 299, 149, 300, 301, 155, 302, 303, 161, 304, 305, 167, 306, 307, 173, 308, 309, 179, 310, 311, 185, 312, 313, 191, 314, 315, 197, 316, 317, 203, 318, 319, 209, 320, 321, 215, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 10, 14, 366, 367, 368, 6, 7, 251, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 252, 253]
389 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_4_32(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[32];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 32 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu1 = ((Lidx0<<10)+lidx0);\n    float val1 = (*(((device float*)(val0))+alu1));\n    float val2 = (*(((device float*)(val0))+(alu1+32)));\n    float val3 = (*(((device float*)(val0))+(alu1+64)));\n    float val4 = (*(((device float*)(val0))+(alu1+96)));\n    float val5 = (*(((device float*)(val0))+(alu1+128)));\n    float val6 = (*(((device float*)(val0))+(alu1+160)));\n    float val7 = (*(((device float*)(val0))+(alu1+192)));\n    float val8 = (*(((device float*)(val0))+(alu1+224)));\n    float val9 = (*(((device float*)(val0))+(alu1+256)));\n    float val10 = (*(((device float*)(val0))+(alu1+288)));\n    float val11 = (*(((device float*)(val0))+(alu1+320)));\n    float val12 = (*(((device float*)(val0))+(alu1+352)));\n    float val13 = (*(((device float*)(val0))+(alu1+384)));\n    float val14 = (*(((device float*)(val0))+(alu1+416)));\n    float val15 = (*(((device float*)(val0))+(alu1+448)));\n    float val16 = (*(((device float*)(val0))+(alu1+480)));\n    float val17 = (*(((device float*)(val0))+(alu1+512)));\n    float val18 = (*(((device float*)(val0))+(alu1+544)));\n    float val19 = (*(((device float*)(val0))+(alu1+576)));\n    float val20 = (*(((device float*)(val0))+(alu1+608)));\n    float val21 = (*(((device float*)(val0))+(alu1+640)));\n    float val22 = (*(((device float*)(val0))+(alu1+672)));\n    float val23 = (*(((device float*)(val0))+(alu1+704)));\n    float val24 = (*(((device float*)(val0))+(alu1+736)));\n    float val25 = (*(((device float*)(val0))+(alu1+768)));\n    float val26 = (*(((device float*)(val0))+(alu1+800)));\n    float val27 = (*(((device float*)(val0))+(alu1+832)));\n    float val28 = (*(((device float*)(val0))+(alu1+864)));\n    float val29 = (*(((device float*)(val0))+(alu1+896)));\n    float val30 = (*(((device float*)(val0))+(alu1+928)));\n    float val31 = (*(((device float*)(val0))+(alu1+960)));\n    float val32 = (*(((device float*)(val0))+(alu1+992)));\n    *(buf1+0) = ((*(buf1+0))+(val1+val2+val3+val4+val5+val6+val7+val8+val9+val10+val11+val12+val13+val14+val15+val16+val17+val18+val19+val20+val21+val22+val23+val24+val25+val26+val27+val28+val29+val30+val31+val32));\n  }\n  unsigned long val33 = (*(((device unsigned long*)(args_16))+0));\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if ((lidx0==0)) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx101 = 0; Lidx101 < 32; Lidx101++) {\n      float val34 = (*(buf2+Lidx101));\n      *(buf0+0) = ((*(buf0+0))+val34);\n    }\n    *(((device float*)(val33))+0) = (*(buf0+0));\n  }\n}"
390 Ops.PROGRAM dtypes.void [253, 388, 389] ProgramInfo(local_size=(32, 1, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
391 Ops.SINK dtypes.void [250, 390]

